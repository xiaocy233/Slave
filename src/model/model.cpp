#include "model.hpp"
#include "ple_set_directory.hpp"
#include "ple_windows.hpp"
#include "dflash_affine.hpp"
#include "dense_planes.hpp"
#include "backend/cuda/linear/dense.hpp"
#include "backend/cuda/moe/gpu_moe.hpp"
#include <algorithm>
#include "ggml-cpu.h"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#endif
#ifdef QWENEDGE_HAS_CUDA
#include "backend/cuda/dflash.hpp"
#include <future>
extern "C" { GGML_BACKEND_API void qwenedge_cuda_prepare_prefill_blas(ggml_backend_t, int, int, int); }
#endif
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <cstdio>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <memoryapi.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#endif
#include <unistd.h>
#endif

namespace qwenedge::native {
size_t expert_pack_budget() {
    uint64_t available = 0;
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status))
        available = status.ullAvailPhys;
#else
    std::ifstream mem("/proc/meminfo");
    std::string line;
    while (std::getline(mem, line)) {
        if (!line.starts_with("MemAvailable:"))
            continue;
        unsigned long long kib = 0;
        if (std::sscanf(line.c_str(), "MemAvailable: %llu", &kib) == 1)
            available = kib * 1024;
        break;
    }
    auto cap = [&](const char *limit, const char *used) {
        uint64_t n = 0, u = 0;
        if (std::ifstream(limit) >> n && std::ifstream(used) >> u && n < (uint64_t(1) << 60))
            available = std::min<uint64_t>(available, n > u ? n - u : 0);
    };
    cap("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current");
    cap("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes");
#endif
    return size_t(std::min<uint64_t>(available - available / 4, SIZE_MAX));
}
void discard_mapped_pages(const Tensor &tensor) {
    const size_t bytes = ggml_nbytes(&tensor);
#ifdef _WIN32
    // An unlocked file view is removed from the working set but remains mapped.
    VirtualUnlock(tensor.data, bytes);
#else
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0)
        return;
    const auto first = reinterpret_cast<uintptr_t>(tensor.data);
    const auto begin = (first + page - 1) / page * page, end = (first + bytes) / page * page;
    if (end > begin)
        madvise(reinterpret_cast<void *>(begin), end - begin, MADV_DONTNEED);
#endif
}
class Mapping {
  public:
    void *base = nullptr;
    size_t size = 0;
#ifdef __APPLE__
#ifdef F_RDADVISEV
    int hint_fd = -1;
    void release_hint_fd() {
        if (hint_fd >= 0) close(hint_fd);
        hint_fd = -1;
    }
#endif
    void advise(const char *start, size_t bytes, int advice) const {
        const size_t offset = start - static_cast<const char *>(base);
        const size_t page = getpagesize();
        const size_t begin = offset / page * page;
        const size_t end = std::min(size, (offset + bytes + page - 1) / page * page);
        madvise(static_cast<char *>(base) + begin, end - begin, advice);
    }
#endif
    const std::string path;
    explicit Mapping(const std::string &filename) : path(filename) {
        auto name = std::filesystem::path(std::u8string(path.begin(), path.end()));
        auto n = std::filesystem::file_size(name);
        if (n < 24 || n > std::numeric_limits<size_t>::max())
            throw std::runtime_error("Invalid GGUF size");
        size = size_t(n);
#ifdef _WIN32
        HANDLE f = CreateFileW(name.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f != INVALID_HANDLE_VALUE) {
            HANDLE view = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
            CloseHandle(f);
            if (view) {
                base = MapViewOfFile(view, FILE_MAP_READ, 0, 0, 0);
                CloseHandle(view);
            }
        }
#else
        int fd = open(name.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            base = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
#if defined(__APPLE__) && defined(F_RDADVISEV)
            if (base != MAP_FAILED) hint_fd = fd;
            else close(fd);
#else
            close(fd);
#endif
            if (base == MAP_FAILED)
                base = nullptr;
        }
#endif
        if (!base)
            throw std::runtime_error("Could not map " + path);
    }
    ~Mapping() {
#ifdef _WIN32
        if (base) UnmapViewOfFile(base);
#else
#if defined(__APPLE__) && defined(F_RDADVISEV)
        release_hint_fd();
#endif
        munmap(base, size);
#endif
    }
};
Part::~Part() = default;
std::string shard_path(const std::string &first, int index, int count) {
    if (count == 1)
        return first;
    if (count < 1 || count > 99999 || index < 1 || index > count)
        throw std::runtime_error("Invalid GGUF shard count or index");
    auto suffix = [count](int part) {
        char text[32];
        std::snprintf(text, sizeof text, "-%05d-of-%05d.gguf", part, count);
        return std::string(text);
    };
    auto initial = suffix(1);
    if (!first.ends_with(initial))
        throw std::runtime_error("Open the first GGUF shard");
    return first.substr(0, first.size() - initial.size()) + suffix(index);
}
Part::Part(const std::string &path) {
    file = std::make_unique<Mapping>(path);
    ggml_context *ctx = nullptr;
    header.reset(gguf_init_from_file(path.c_str(), {true, &ctx}));
    directory.reset(ctx);
    if (!header || !directory)
        throw std::runtime_error("Invalid GGUF tensor directory");
#if defined(__APPLE__) && defined(F_RDADVISEV)
    if (!ggml_get_tensor(directory.get(), "per_layer_token_embd.weight"))
        file->release_hint_fd();
#endif
}
#ifdef __APPLE__
class PleRowCache {
  public:
    static constexpr size_t row_bytes = 72;
    static constexpr size_t io_workers = 24;
    static constexpr size_t page_align = 16384;
    static constexpr size_t max_coalesce_bytes = 65536;
    struct Set {
        uint32_t tags[4];
        uint8_t clock;
        uint8_t pad[3];
        uint8_t data[4][row_bytes];
    };
    static_assert(sizeof(Set) == 308);
    struct MissItem {
        int row;
        uint32_t dst_idx;
        uint32_t set_idx;
    };
    struct PageJob {
        size_t off_4k;
        uint32_t len_4k;
        uint32_t first_miss;
        uint32_t count;
    };

    Set *sets = nullptr;
    PleSetDirectory directory;
    uint32_t num_sets = 0;
    size_t byte_size = 0;
    bool direct_io = false;
    size_t file_offset = 0;
    std::array<int, io_workers> fds;

    std::mutex io_call_mtx;
    std::mutex pool_mtx;
    std::condition_variable cv_start, cv_done;
    std::vector<std::thread> workers;
    std::vector<uint8_t *> worker_bufs;
    bool pool_started = false;
    bool pool_stop = false;
    uint64_t batch_gen = 0;
    size_t active_workers = 0;
    std::atomic<size_t> next_job{0};
    const PageJob *cur_jobs = nullptr;
    size_t cur_job_count = 0;
    const MissItem *cur_misses = nullptr;
    uint8_t *cur_out = nullptr;
    const uint8_t *cur_base = nullptr;

    explicit PleRowCache(size_t budget_bytes, const std::string &ple_path, size_t table_off, bool compact)
        : direct_io(!ple_path.empty()), file_offset(table_off) {
        fds.fill(-1);
        size_t count = budget_bytes / sizeof(Set);
        if (count < 4096)
            return;
        if (count > UINT32_MAX)
            count = UINT32_MAX;
        byte_size = count * sizeof(Set);
        void *p = mmap(nullptr, byte_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) {
            byte_size = 0;
            return;
        }
        sets = static_cast<Set *>(p);
        num_sets = uint32_t(count);
        if (direct_io) {
            for (int &fd : fds) {
                fd = open(ple_path.c_str(), O_RDONLY | O_CLOEXEC);
#ifdef F_NOCACHE
                if (fd >= 0) fcntl(fd, F_NOCACHE, 1);
#endif
            }
            if (fds[0] < 0) direct_io = false;
            else {
                // A random first batch can fault most pages of the sparse
                // mapping. Only the direct SSD reader uses dense placement.
                // A failed directory allocation keeps the original layout.
                if (compact) directory = PleSetDirectory(num_sets);
                ensure_pool();
            }
        }
    }
    void ensure_pool() {
        if (pool_started) return;
        pool_started = true;
        worker_bufs.resize(io_workers, nullptr);
        workers.reserve(io_workers);
        for (size_t tid = 0; tid < io_workers; ++tid) {
            void *p = nullptr;
            if (posix_memalign(&p, 16384, max_coalesce_bytes) == 0) {
                worker_bufs[tid] = static_cast<uint8_t *>(p);
                std::memset(p, 0, max_coalesce_bytes);
            }
            workers.emplace_back([this, tid] { worker_loop(tid); });
        }
    }
    void worker_loop(size_t tid) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        uint8_t *bounce = worker_bufs[tid];
        const int fd = fds[tid] >= 0 ? fds[tid] : fds[0];
        uint64_t seen_gen = 0;
        std::unique_lock<std::mutex> lk(pool_mtx);
        for (;;) {
            cv_start.wait(lk, [&] { return pool_stop || batch_gen != seen_gen; });
            if (pool_stop) return;
            seen_gen = batch_gen;
            lk.unlock();

            // Keep at least two waves of claims available to the pool. The old
            // 16-job claim above 48 reads used only 4--8 of 24 workers for
            // a tree's 64--128 independent SSD pages. Large prefill batches
            // retain their amortized 16-job claim.
            const size_t step = std::clamp(cur_job_count / (2 * io_workers), size_t(1), size_t(16));
            for (;;) {
                const size_t j0 = next_job.fetch_add(step, std::memory_order_relaxed);
                if (j0 >= cur_job_count) break;
                const size_t j_end = std::min(j0 + step, cur_job_count);
                for (size_t j = j0; j < j_end; ++j) {
                    const PageJob &job = cur_jobs[j];

                    const ssize_t got = bounce ? pread(fd, bounce, job.len_4k, off_t(job.off_4k)) : -1;

                    for (uint32_t k = 0; k < job.count; ++k) {
                        const MissItem &m = cur_misses[job.first_miss + k];
                        const size_t byte_off = file_offset + size_t(m.row) * row_bytes;
                        const size_t rel = byte_off - job.off_4k;
                        uint8_t *dst_row = cur_out + size_t(m.dst_idx) * row_bytes;
                        if (got >= 0 && rel + row_bytes <= size_t(got)) {
                            std::memcpy(dst_row, bounce + rel, row_bytes);
                        } else {
                            std::memcpy(dst_row, cur_base + size_t(m.row) * row_bytes, row_bytes);
                        }
                    }
                }
            }

            lk.lock();
            if (--active_workers == 0)
                cv_done.notify_one();
        }
    }
    void run_jobs(const PageJob *jobs, size_t n_jobs, const MissItem *misses, uint8_t *out, const uint8_t *base) {

        ensure_pool();
        std::unique_lock<std::mutex> lk(pool_mtx);
        cur_jobs = jobs;
        cur_job_count = n_jobs;
        cur_misses = misses;
        cur_out = out;
        cur_base = base;
        next_job.store(0, std::memory_order_relaxed);
        active_workers = io_workers;
        ++batch_gen;
        cv_start.notify_all();
        cv_done.wait(lk, [&] { return active_workers == 0; });
    }
    ~PleRowCache() {
        if (pool_started) {
            {
                std::lock_guard<std::mutex> lk(pool_mtx);
                pool_stop = true;
            }
            cv_start.notify_all();
            for (auto &t : workers)
                if (t.joinable()) t.join();
            for (uint8_t *p : worker_bufs)
                std::free(p);
        }
        for (int fd : fds)
            if (fd >= 0) close(fd);
        if (sets)
            munmap(sets, byte_size);
    }
    static inline uint32_t index_for(uint32_t row, uint32_t n) {
        uint32_t h = row * 2654435761u;
        h ^= h >> 16;
        return uint32_t((uint64_t(h) * n) >> 32);
    }
};

static void submit_ple_radvise(const Weights &w, const Tensor &table, std::span<int> rows) {
#ifdef F_RDADVISEV
    if (rows.empty())
        return;
    const Part *owner = &w;
    for (const auto &part : w.parts) {
        if (part->host.get() == table.buffer) {
            owner = part.get();
            break;
        }
    }
    if (owner->host.get() != table.buffer || owner->file->hint_fd < 0)
        return;
    const size_t page = getpagesize();
    const size_t offset = static_cast<const char *>(table.data) - static_cast<const char *>(owner->file->base);
    std::sort(rows.begin(), rows.end());
    std::array<radvisory, READ_ADVISE_RANGES_MAX> ranges;
    unsigned count = 0;
    auto submit = [&] {
        radvisoryv batch{0, count, ranges.data()};
        count = 0;
        return fcntl(owner->file->hint_fd, F_RDADVISEV, &batch) == 0;
    };
    for (int row : rows) {
        const size_t start = offset + size_t(row) * table.nb[1];
        const size_t first = start / page * page;
        const size_t end = std::min(owner->file->size, (start + table.nb[1] + page - 1) / page * page);
        if (count) {
            auto &last = ranges[count - 1];
            if (first <= size_t(last.ra_offset) + last.ra_count && end - last.ra_offset <= INT32_MAX) {
                last.ra_count = int(end - last.ra_offset);
                continue;
            }
        }
        if (count == ranges.size() && !submit()) return;
        if (end - first > INT32_MAX) return;
        ranges[count++] = {off_t(first), int(end - first)};
    }
    if (count) submit();
#else
    (void)w;
    (void)table;
    (void)rows;
#endif
}

void Weights::prefetch_rows(const Tensor &table, std::vector<int> rows) const {
    submit_ple_radvise(*this, table, rows);
}

void Weights::advise_ple_uncached(const Tensor &table, std::span<const int> rows) const {
    if (rows.empty())
        return;
    if (ple_cache && ple_cache->direct_io) {
        if (rows.size() <= 64) {
            uint8_t scratch[64 * PleRowCache::row_bytes];
            gather_ple_rows(table, rows, scratch);
        } else {
            std::vector<uint8_t> scratch(rows.size() * PleRowCache::row_bytes);
            gather_ple_rows(table, rows, scratch.data());
        }
        return;
    }
    int small_miss[128];
    std::vector<int> large_miss;
    int *miss = rows.size() <= 128 ? small_miss : (large_miss.resize(rows.size()), large_miss.data());
    size_t miss_count = 0;
    if (ple_cache && ple_cache->sets && table.type == GGML_TYPE_IQ4_NL &&
        table.nb[1] == PleRowCache::row_bytes) {
        const auto *sets = ple_cache->sets;
        const uint32_t nsets = ple_cache->num_sets;
        for (size_t j = 0; j < rows.size(); ++j) {
            const uint32_t r = uint32_t(rows[j]);
            const uint32_t tag = r + 1;
            const auto &set = sets[PleRowCache::index_for(r, nsets)];
            if (set.tags[0] == tag || set.tags[1] == tag || set.tags[2] == tag || set.tags[3] == tag)
                continue;
            miss[miss_count++] = rows[j];
        }
    } else {
        std::copy(rows.begin(), rows.end(), miss);
        miss_count = rows.size();
    }
    if (miss_count)
        submit_ple_radvise(*this, table, {miss, miss_count});
}

bool Weights::gather_ple_rows(const Tensor &table, std::span<const int> rows, void *dst) const {
    if (!ple_cache || !ple_cache->sets || table.type != GGML_TYPE_IQ4_NL ||
        table.nb[1] != PleRowCache::row_bytes || !ggml_is_contiguous(&table))
        return false;

    std::lock_guard<std::mutex> call_lk(ple_cache->io_call_mtx);

    auto *out = static_cast<uint8_t *>(dst);
    const auto *base = static_cast<const uint8_t *>(table.data);
    auto *sets = ple_cache->sets;
    const uint32_t nsets = ple_cache->num_sets;

    using Miss = PleRowCache::MissItem;
    Miss small_miss[128];
    std::vector<Miss> large_miss;
    Miss *misses = rows.size() <= 128 ? small_miss : (large_miss.resize(rows.size()), large_miss.data());
    size_t miss_count = 0;

    // Select once per batch. Use direct lookup when no directory was allocated.
    auto probe = [&]<bool compact>() {
        for (size_t j = 0; j < rows.size(); ++j) {
            if (j + 8 < rows.size()) {
                uint32_t ps = PleRowCache::index_for(uint32_t(rows[j + 8]), nsets);
                if constexpr (compact) {
                    ps = ple_cache->directory.lookup(ps);
                    if (ps != UINT32_MAX) __builtin_prefetch(&sets[ps], 0, 3);
                } else {
                    __builtin_prefetch(&sets[ps], 0, 3);
                }
            }
            const uint32_t r = uint32_t(rows[j]);
            const uint32_t tag = r + 1;
            uint32_t sidx = PleRowCache::index_for(r, nsets);
            if constexpr (compact) sidx = ple_cache->directory.resolve(sidx);
            const auto &set = sets[sidx];
            if (set.tags[0] == tag) { std::memcpy(out + j * PleRowCache::row_bytes, set.data[0], PleRowCache::row_bytes); continue; }
            if (set.tags[1] == tag) { std::memcpy(out + j * PleRowCache::row_bytes, set.data[1], PleRowCache::row_bytes); continue; }
            if (set.tags[2] == tag) { std::memcpy(out + j * PleRowCache::row_bytes, set.data[2], PleRowCache::row_bytes); continue; }
            if (set.tags[3] == tag) { std::memcpy(out + j * PleRowCache::row_bytes, set.data[3], PleRowCache::row_bytes); continue; }
            misses[miss_count++] = {rows[j], uint32_t(j), sidx};
        }
    };
    if (ple_cache->directory) probe.template operator()<true>();
    else probe.template operator()<false>();
    if (!miss_count)
        return true;

    if (ple_cache->direct_io) {
        const auto &fds = ple_cache->fds;
        const size_t table_off = ple_cache->file_offset;
        if (miss_count > 1) {
            std::sort(misses, misses + miss_count, [](const Miss &a, const Miss &b) {
                return a.row != b.row ? a.row < b.row : a.dst_idx < b.dst_idx;
            });
        }
        PleRowCache::PageJob small_jobs[128];
        std::vector<PleRowCache::PageJob> large_jobs;
        PleRowCache::PageJob *jobs = miss_count <= 128 ? small_jobs : (large_jobs.resize(miss_count), large_jobs.data());
        size_t job_count = 0;
        for (size_t m = 0; m < miss_count;) {
            const size_t byte0 = table_off + size_t(misses[m].row) * PleRowCache::row_bytes;
            const size_t off0 = byte0 & ~size_t(PleRowCache::page_align - 1);
            size_t end_off = (byte0 + PleRowCache::row_bytes + PleRowCache::page_align - 1) &
                             ~size_t(PleRowCache::page_align - 1);
            size_t end_m = m + 1;
            while (end_m < miss_count) {
                const size_t b = table_off + size_t(misses[end_m].row) * PleRowCache::row_bytes;
                const size_t next_end = (b + PleRowCache::row_bytes + PleRowCache::page_align - 1) &
                                        ~size_t(PleRowCache::page_align - 1);
                // Deduplicate same-page hits and coalesce contiguous 16 KiB pages up to 64 KiB.
                if (b <= end_off && (next_end - off0) <= PleRowCache::max_coalesce_bytes) {
                    end_off = std::max(end_off, next_end);
                    ++end_m;
                } else {
                    break;
                }
            }
            jobs[job_count++] = {off0, uint32_t(end_off - off0), uint32_t(m), uint32_t(end_m - m)};
            m = end_m;
        }

        if (job_count >= 2) {
            ple_cache->run_jobs(jobs, job_count, misses, out, base);
        } else {
            struct AlignedPleBuf {
                uint8_t *ptr = nullptr;
                AlignedPleBuf() {
                    void *p = nullptr;
                    if (posix_memalign(&p, 16384, PleRowCache::max_coalesce_bytes) == 0) {
                        ptr = static_cast<uint8_t *>(p);
                        std::memset(ptr, 0, PleRowCache::max_coalesce_bytes);
                    }
                }
                ~AlignedPleBuf() { std::free(ptr); }
            };
            static thread_local AlignedPleBuf bounce;
            for (size_t j = 0; j < job_count; ++j) {
                const auto &job = jobs[j];
                const int fd = fds[j % fds.size()] >= 0 ? fds[j % fds.size()] : fds[0];

                const ssize_t got = bounce.ptr ? pread(fd, bounce.ptr, job.len_4k, off_t(job.off_4k)) : -1;

                for (uint32_t k = 0; k < job.count; ++k) {
                    const auto &item = misses[job.first_miss + k];
                    const size_t byte_off = table_off + size_t(item.row) * PleRowCache::row_bytes;
                    const size_t rel = byte_off - job.off_4k;
                    uint8_t *dst_row = out + size_t(item.dst_idx) * PleRowCache::row_bytes;
                    if (got >= 0 && rel + PleRowCache::row_bytes <= size_t(got)) {
                        std::memcpy(dst_row, bounce.ptr + rel, PleRowCache::row_bytes);
                    } else {
                        std::memcpy(dst_row, base + size_t(item.row) * PleRowCache::row_bytes, PleRowCache::row_bytes);
                    }
                }
            }
        }
        for (size_t m = 0; m < miss_count; ++m) {
            const auto &item = misses[m];
            const uint8_t *src = out + size_t(item.dst_idx) * PleRowCache::row_bytes;
            auto &set = sets[item.set_idx];
            const uint32_t tag = uint32_t(item.row) + 1;
            if (set.tags[0] != tag && set.tags[1] != tag && set.tags[2] != tag && set.tags[3] != tag) {
                const uint8_t way = set.clock & 3;
                set.clock = (way + 1) & 3;
                set.tags[way] = tag;
                std::memcpy(set.data[way], src, PleRowCache::row_bytes);
            }
        }
        return true;
    }

    if (miss_count >= 2) {
        int small_rows[128];
        std::vector<int> large_rows;
        int *mrows = miss_count <= 128 ? small_rows : (large_rows.resize(miss_count), large_rows.data());
        for (size_t m = 0; m < miss_count; ++m)
            mrows[m] = misses[m].row;
        submit_ple_radvise(*this, table, {mrows, miss_count});
    }
    for (size_t m = 0; m < miss_count; ++m)
        __builtin_prefetch(base + size_t(misses[m].row) * PleRowCache::row_bytes, 0, 0);

    for (size_t m = 0; m < miss_count; ++m) {
        const auto &item = misses[m];
        const uint8_t *src = base + size_t(item.row) * PleRowCache::row_bytes;
        std::memcpy(out + size_t(item.dst_idx) * PleRowCache::row_bytes, src, PleRowCache::row_bytes);
        auto &set = sets[item.set_idx];
        const uint32_t tag = uint32_t(item.row) + 1;
        if (set.tags[0] != tag && set.tags[1] != tag && set.tags[2] != tag && set.tags[3] != tag) {
            const uint8_t way = set.clock & 3;
            set.clock = (way + 1) & 3;
            set.tags[way] = tag;
            std::memcpy(set.data[way], src, PleRowCache::row_bytes);
        }
    }
    return true;
}
#endif
Weights::Weights(const std::string &path)
    : Part(path),
      architecture(architecture_for(text("general.architecture"),
                                    gguf_find_key(header.get(), "dflash.selector_rank") >= 0)),
      dimensions(*this) {
    const int shards = number("split.count", 1);
    if (shards < 1 || shards > 99999 || number("split.no", 0) != 0)
        throw std::runtime_error("Open the first GGUF shard");
    for (int i = 1; i < shards; ++i) {
        auto part = std::make_unique<Part>(shard_path(path, i + 1, shards));
        auto *h = part->header.get();
        auto key = gguf_find_key(h, "split.no");
        if (key < 0 || gguf_get_kv_type(h, key) != GGUF_TYPE_UINT16 || gguf_get_val_u16(h, key) != i)
            throw std::runtime_error("Inconsistent GGUF shard numbering");
        parts.push_back(std::move(part));
    }
}
Weights::Weights(const std::string &path, Devices &dev, int gpu_layers, bool cpu_experts, bool draft)
    : Weights(path) {
    place_tensors(dev, gpu_layers, cpu_experts, draft);
}
void Weights::place_tensors(Devices &dev, int gpu_layers, bool cpu_experts, bool draft,
                            EmbeddedMtp embedded_mtp, [[maybe_unused]] bool compact_ple) {
    const bool skip_mtp = !draft && embedded_mtp == EmbeddedMtp::Skip;
    const int layers = skip_mtp ? dimensions.target_blocks() : dimensions.blocks;
    size_t skipped_tensors = 0;
    skipped_mtp_bytes = 0;
    int mtp_slots = 0;
#ifdef QWENEDGE_HAS_CUDA
    if (dev.gpu && !skip_mtp && architecture.graph == BlockGraph::HyperConnection && dimensions.mtp_blocks == 1) {
        const auto mtp_gate_name = layer_name(dimensions.target_blocks(), "ffn_gate_exps.weight");
        Tensor *mtp_gate = ggml_get_tensor(directory.get(), mtp_gate_name.c_str());
        for (const auto &part : parts) {
            if (!mtp_gate) mtp_gate = ggml_get_tensor(part->directory.get(), mtp_gate_name.c_str());
        }
        if (mtp_gate && mtp_gate->type == GGML_TYPE_I8 && dimensions.experts > 0 && dimensions.experts <= 512 &&
            dimensions.used > 0 && dimensions.used <= 16) {
            // Releasable/resizable NVFP4 MTP expert cache: starts compact (<=256 slots) so target experts
            // are never starved during setup, releases to 0 during prefill, and expands up to full residency for decode.
            mtp_slots = std::min(dimensions.experts, 256);
        } else if (cpu_experts && !draft && dimensions.experts == 256 && dimensions.used == 8) {
            size_t available = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(dev.fast()), &available, &total);
            if (total > 0 && total <= (size_t(10) << 30))
                mtp_slots = 256;
        }
    }
#endif
    const int first = draft && !architecture.feature_draft() ? dimensions.target_blocks() : 0;
    const int stored_layers = layers - first;
    int64_t tensor_count = gguf_get_n_tensors(header.get());
    for (const auto &part : parts) tensor_count += gguf_get_n_tensors(part->header.get());
    if (stored_layers > tensor_count)
        throw std::runtime_error("GGUF tensor directory cannot cover the declared layers");
    if (gpu_layers < 0) gpu_layers = layers;
    bool group = dev.gpu && gpu_layers >= layers && architecture.group_projections();
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    group = group || (dev.gpu && gpu_layers >= layers && architecture.graph == BlockGraph::HyperConnection);
#endif
#if !defined(QWENEDGE_HAS_CUDA) && !defined(QWENEDGE_HAS_METAL)
    group = group && !cpu_experts;
#elif defined(QWENEDGE_HAS_METAL)
    if (architecture.graph != BlockGraph::HyperConnection)
        group = group && !cpu_experts;
#endif
#ifdef QWENEDGE_HAS_CUDA
    std::future<void> blas;
    if (group && !draft && architecture.graph == BlockGraph::Hybrid) {
        auto *router = ggml_get_tensor(directory.get(), "blk.0.ffn_gate_inp.weight");
        auto *alpha = ggml_get_tensor(directory.get(), "blk.0.ssm_alpha.weight");
        if (router && alpha && router->type == GGML_TYPE_F32 && alpha->type == GGML_TYPE_F32 &&
            ggml_is_matrix(router) && ggml_is_matrix(alpha) && router->ne[0] == dimensions.hidden &&
            router->ne[1] == dimensions.experts && alpha->ne[0] == router->ne[0] &&
            alpha->ne[1] > 0 && alpha->ne[1] <= INT32_MAX) {
            try {
                blas = std::async(std::launch::async, [backend = dev.fast(), router, alpha] {
                    qwenedge_cuda_prepare_prefill_blas(backend, int(router->ne[0]), int(alpha->ne[1]), int(router->ne[1]));
                });
            } catch (const std::system_error &) {
                // The regular forward pass initializes the handle if threads are exhausted.
            }
        }
    }
#endif
    if (group)
        projection_views = arena((size_t(stored_layers) * 7 + 1) * ggml_tensor_overhead());
#if defined(QWENEDGE_HAS_CUDA) || defined(QWENEDGE_HAS_METAL)
    const bool separate_head = gguf_find_tensor(header.get(), "output.weight") >= 0 ||
        std::any_of(parts.begin(), parts.end(), [](const auto &p) {
            return gguf_find_tensor(p->header.get(), "output.weight") >= 0;
        });
#endif
    std::vector<std::pair<Tensor *, const uint32_t *>> compressible_routers;
    bool deferred_codebooks = false;
#ifdef QWENEDGE_HAS_CUDA
    bool keep_token_embd_gpu = false;
    if (dev.gpu && !draft && cpu_experts && separate_head && architecture.graph == BlockGraph::HyperConnection) {
        size_t avail_vram = 0, total_vram = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(dev.fast()), &avail_vram, &total_vram);
        size_t model_gpu_bytes = 0;
        auto sum_part = [&](Part &p) {
            for (int64_t i = 0; i < gguf_get_n_tensors(p.header.get()); ++i) {
                std::string nm = gguf_get_tensor_name(p.header.get(), i);
                if (nm == "per_layer_token_embd.weight") continue;
                if (auto *t = ggml_get_tensor(p.directory.get(), nm.c_str()))
                    model_gpu_bytes += ggml_nbytes(t);
            }
        };
        for (auto &p : parts) sum_part(*p);
        if (parts.empty()) {
            for (int64_t i = 0; i < gguf_get_n_tensors(header.get()); ++i) {
                std::string nm = gguf_get_tensor_name(header.get(), i);
                if (nm == "per_layer_token_embd.weight") continue;
                if (auto *t = ggml_get_tensor(directory.get(), nm.c_str()))
                    model_gpu_bytes += ggml_nbytes(t);
            }
        }
        // Only keep token_embd on GPU if all dense + routed weights fit comfortably (>= 4 GiB headroom).
        if (avail_vram > (size_t(4) << 30) && model_gpu_bytes < avail_vram - (size_t(4) << 30))
            keep_token_embd_gpu = true;
    }
    const bool cuda_affine_draft = dev.gpu && gpu_layers >= layers && architecture.dflash2();
    const auto cuda_affine_source = [](const Tensor *t) {
        return t && t->type == GGML_TYPE_BF16 && ggml_is_matrix(t) && ggml_is_contiguous(t) &&
               t->ne[1] >= 32 && t->ne[0] % 64 == 0;
    };
#endif
#ifdef QWENEDGE_HAS_METAL
    std::vector<Tensor *> plane_matrices;
    const bool dense_planes_available = dev.gpu && !architecture.dflash2() && sm_device_has_dflash_mpp();
    // Drop original device projections only when the replacement kernels exist.
    // Other source formats and partial GPU placement retain their normal weights.
    const bool affine_draft = dev.gpu && gpu_layers >= layers && architecture.dflash2() &&
                              sm_device_has_dflash_affine();
    const auto affine_source = [](const Tensor *t) {
        return t && t->type == GGML_TYPE_BF16 && ggml_is_matrix(t) && ggml_is_contiguous(t) &&
               t->ne[1] >= 32 && t->ne[0] % 64 == 0;
    };
#endif
    auto bind = [&](Part &part) {
        auto &file = part.file;
        auto &header = part.header;
        auto &host = part.host;

        if (!gguf_get_n_tensors(header.get()))
            return;
        host.reset(ggml_backend_cpu_buffer_from_ptr(file->base, file->size));
        if (!host)
            throw std::bad_alloc();
        ggml_backend_buffer_set_usage(host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto offset = gguf_get_data_offset(header.get());
        const int main_layers = dimensions.target_blocks();
        auto buft = ggml_backend_get_default_buffer_type(dev.fast());
        const size_t alignment = ggml_backend_buft_get_alignment(buft);
        struct Upload {
            Tensor *tensor;
            const char *data;
            size_t offset;
        };
        std::vector<Upload> uploads;
        size_t bytes = 0;
        for (int64_t i = 0; i < gguf_get_n_tensors(header.get()); ++i) {
            std::string name = gguf_get_tensor_name(header.get(), i);
            auto *t = ggml_get_tensor(part.directory.get(), name.c_str());
            if (!t)
                throw std::runtime_error("Invalid tensor " + name);
            auto rel = gguf_get_tensor_offset(header.get(), i);
            if (offset > file->size || rel > file->size - offset ||
                ggml_nbytes(t) > file->size - offset - rel)
                throw std::runtime_error("Truncated tensor " + name);
            auto *data = static_cast<char *>(file->base) + offset + rel;
            int layer = layers;
            std::string_view suffix;
            if (name.starts_with("blk.")) {
                auto [e, err] = std::from_chars(name.data() + 4, name.data() + name.size(), layer);
                if (err != std::errc{} || e == name.data() + name.size() || *e != '.' || layer < 0 ||
                    layer >= dimensions.blocks)
                    throw std::runtime_error("Invalid layer tensor " + name);
                suffix = std::string_view(e + 1, name.data() + name.size() - (e + 1));
                // Validate the directory, but never bind or upload unused MTP weights.
                if (skip_mtp && layer >= main_layers) {
                    skipped_mtp_bytes += ggml_nbytes(t);
                    ++skipped_tensors;
                    continue;
                }
            }
            if (!by_name.emplace(name, t).second)
                throw std::runtime_error("Duplicate tensor " + name);
            const bool is_routed = architecture.routed && architecture.routed->contains(suffix);
            // Only target layers have CPU jobs. The trained MTP head uses DraftExpertCache when mtp_slots > 0.
            bool host_expert = is_routed && ((cpu_experts && layer < main_layers) || (mtp_slots && layer == main_layers));
            bool gpu = dev.gpu && gpu_layers > 0 && layer >= layers - gpu_layers && !host_expert;
#ifdef QWENEDGE_HAS_METAL
            if (gpu && !draft && skip_mtp && separate_head && name=="token_embd.weight" &&
                architecture.graph==BlockGraph::HyperConnection) {
                gpu=false;
                host_token_embedding=t;
                host_token_embedding_bytes=ggml_nbytes(t);
                file->advise(data,ggml_nbytes(t),MADV_RANDOM);
                std::fprintf(stderr,"Token embedding: %zu bytes host-mapped; upload original selected rows\n",host_token_embedding_bytes);
            }
            const bool plane_head=name=="output.weight";
            const bool plane_qkv=suffix=="attn_qkv_gate.weight";
            const bool plane_attn=suffix=="ssm_out.weight" || suffix=="attn_output.weight" || suffix=="attn_q.weight";
            const bool plane_hc=t->type==GGML_TYPE_Q8_0 &&
                t->ne[0]==256 && t->ne[1]==8192 &&
                (suffix=="hc_attn_up.weight" || suffix=="hc_ffn_up.weight" || name=="output_hc_up.weight");
            const bool plane_hc_down=t->type==GGML_TYPE_Q8_0 &&
                t->ne[0]==8192 && (suffix=="hc_attn_down_inject.weight" || suffix=="hc_ffn_down_inject.weight" || name=="output_hc_down.weight");
            if (gpu && dense_planes_available && (plane_head || plane_qkv || plane_attn || plane_hc || plane_hc_down) &&
                (t->type==GGML_TYPE_Q6_K || t->type==GGML_TYPE_Q8_0) && t->ne[0]%256==0) {
                gpu=false;
                dense_plane_host_bytes+=ggml_nbytes(t);
                plane_matrices.push_back(t);
            }
            // Proposal and context injection both consume AF4 projections.
            // Quantize host-backed BF16 sources below, without uploading a
            // second device copy, then discard their unused mapped pages.
            if (gpu && affine_draft && affine_source(t) &&
                (suffix=="ffn_gate.weight" || suffix=="ffn_up.weight" || suffix=="ffn_down.weight" ||
                 suffix=="attn_output.weight" || suffix=="attention_conv.weight" ||
                 suffix=="mlp_conv.weight" || name=="selector.weight" ||
                 name=="fc.weight" || suffix=="attn_q.weight" ||
                 suffix=="attn_k.weight" || suffix=="attn_v.weight")) {
                gpu=false;
                dflash_affine_host_bytes+=ggml_nbytes(t);
            }
#endif
#if defined(QWENEDGE_HAS_CUDA) || (defined(QWENEDGE_HAS_METAL) && defined(__aarch64__))
#ifdef QWENEDGE_HAS_CUDA
            const bool compress_router_ok = gpu;
            const bool router_width_ok = (t->ne[0] == 2048 || t->ne[0] == 2560);
#else
            const bool compress_router_ok = gpu;
            const bool router_width_ok = (t->ne[0] == 2048);
#endif
            if (compress_router_ok && architecture.graph == BlockGraph::HyperConnection &&
                t->type == GGML_TYPE_F32 && router_width_ok &&
                (suffix == "ffn_gate_inp.weight" || suffix == "ffn_gate_inp_shexp.weight")) {
                const auto *bits = reinterpret_cast<const uint32_t *>(data);
                if (std::all_of(bits, bits + ggml_nelements(t), [](uint32_t value) { return !(value & 0xffffu); })) {
                    compressible_routers.emplace_back(t, bits);
                    gpu = false;
                }
            }
#endif
#ifdef QWENEDGE_HAS_CUDA
            if (gpu && architecture.dflash2() &&
                (name == "selector.predecessor" || name == "selector.successor" ||
                 name == "selector_predecessor.weight" || name == "selector_successor.weight")) {
                // Decide after target/draft state and graph workspaces are known.
                // Keeping these separate also makes promotion transactional.
                deferred_codebooks = true;
                gpu = false;
            }
            if (gpu && cuda_affine_draft && cuda_affine_source(t) &&
                (suffix == "ffn_gate.weight" || suffix == "ffn_up.weight" || suffix == "ffn_down.weight" ||
                 suffix == "attn_output.weight" || suffix == "attention_conv.weight" ||
                 suffix == "mlp_conv.weight" || suffix == "attn_conv_proj.weight" ||
                 suffix == "ffn_conv_proj.weight" || name == "selector.weight" ||
                 name == "selector_hidden.weight" || name == "fc.weight" ||
                 suffix == "attn_q.weight" || suffix == "attn_k.weight" || suffix == "attn_v.weight")) {
                gpu = false;
                dflash_affine_host_bytes += ggml_nbytes(t);
            }
            if (gpu && !draft && cpu_experts && !keep_token_embd_gpu && name == "token_embd.weight" && separate_head &&
                architecture.graph == BlockGraph::HyperConnection) {
                // Register a distinct virtual view. Page rounding on the main
                // view could pin only the first bytes of an adjacent GGUF
                // tensor, which CUDA disallows in subsequent host copies.
                auto view = std::make_unique<Mapping>(file->path);
                mapped_embedding = map_token_embedding(t, static_cast<char *>(view->base) + offset + rel);
                if (mapped_embedding) {
                    embedding_file_view = std::move(view);
                    gpu = false;
                }
            }
#endif
            if (name == "per_layer_token_embd.weight") {
                gpu = false;
#ifdef __APPLE__
                file->advise(data, ggml_nbytes(t), MADV_RANDOM);
#endif
            }
            if (draft && !architecture.feature_draft() && (layer < main_layers || layer == layers))
                continue;
            if (gpu) {
                auto size = ggml_backend_buft_get_alloc_size(buft, t);
                if (size > SIZE_MAX - bytes || SIZE_MAX - bytes - size < alignment)
                    throw std::runtime_error("Weights exceed address space");
                bytes = (bytes + alignment - 1) / alignment * alignment;
                uploads.push_back({t, data, bytes});
                bytes += size;
            } else if (ggml_backend_tensor_alloc(host.get(), t, data) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("Could not bind " + name);
        }
        // Place projections that consume the same activation in consecutive device rows.
        // Individual GGUF tensors and their original representations remain usable by prefill.
        std::vector<std::pair<Tensor *, Tensor *>> aliases;
        if (group) {
            static constexpr std::array<std::array<const char *, 3>, 6> groups{{
                {"attn_qkv.weight", "attn_gate.weight", nullptr},
                {"attn_q.weight", "attn_k.weight", "attn_v.weight"},
                {"ssm_alpha.weight", "ssm_beta.weight", nullptr},
                {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", nullptr},
                {"ffn_gate.weight", "ffn_up.weight", nullptr},
                {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", nullptr},
            }};
            std::unordered_map<const Tensor *, Upload *> location;
            for (auto &up : uploads)
                location.emplace(up.tensor, &up);
            std::vector<Upload *> order;
            for (int l = first; l < layers; ++l) {
                const auto prefix = "blk." + std::to_string(l) + ".";
                for (const auto &names : groups) {
                    std::array<Upload *, 3> members{};
                    int count = 0;
                    int64_t rows = 0;
                    for (const char *name : names) {
                        if (!name) break;
                        auto *m = find(prefix + name);
                        if (!m || !location.contains(m) || !ggml_is_matrix(m) || !ggml_is_contiguous(m) ||
                            (count && (m->type != members[0]->tensor->type || m->ne[0] != members[0]->tensor->ne[0])) ||
                            ggml_nbytes(m) % alignment || ggml_backend_buft_get_alloc_size(buft, m) != ggml_nbytes(m)) {
                            count = 0;
                            break;
                        }
                        members[count++] = location.at(m);
                        rows += m->ne[1];
                    }
                    if (count < 2) continue;
#ifdef QWENEDGE_HAS_METAL
                    // A joined projection may alias mapped GGUF rows only when
                    // those rows are adjacent in the file and in projection order.
                    if (rows % 16 != 0)
                        continue;
                    bool adjacent = true;
                    for (int j = 1; j < count; ++j)
                        adjacent &=
                            members[j]->data == members[j - 1]->data + ggml_nbytes(members[j - 1]->tensor);
                    if (!adjacent)
                        continue;
#endif
                    auto *first = members[0]->tensor;
                    if (first->type == GGML_TYPE_I8 && !architecture.dflash2()) continue;
#ifdef QWENEDGE_HAS_CUDA
                    if ((architecture.dflash2() ||
                         (architecture.graph == BlockGraph::HyperConnection && l >= main_layers)) &&
                        count == 3 && std::string_view(names[0]) == "attn_q.weight" &&
                        first->type == GGML_TYPE_Q8_0) {
                        // Keep Q standalone and merge [K, V] into one disjoint tensor shared by both projections &
                        // kv_projections so in-place INT8 repacking never aliases across Q and KV (prevents NaN in MtpSeed!).
                        auto *key = members[1]->tensor, *value = members[2]->tensor;
                        auto *kv = ggml_new_tensor_2d(projection_views.get(), key->type, key->ne[0], key->ne[1] + value->ne[1]);
                        if (ggml_backend_buft_get_alloc_size(buft, kv) == ggml_nbytes(kv)) {
                            ggml_format_name(kv, "%s.kv", key->name);
                            aliases.emplace_back(kv, key);
                            projections.emplace(key, ProjectionSlice{kv, 0});
                            projections.emplace(value, ProjectionSlice{kv, key->ne[1]});
                            kv_projections.emplace(key, ProjectionSlice{kv, 0});
                            kv_projections.emplace(value, ProjectionSlice{kv, key->ne[1]});
                            for (int j = 1; j < count; ++j) order.push_back(members[j]);
                            continue;
                        }
                    }
#endif
                    auto *joint = ggml_new_tensor_2d(projection_views.get(), first->type, first->ne[0], rows);
                    if (ggml_backend_buft_get_alloc_size(buft, joint) != ggml_nbytes(joint)) continue;
                    ggml_format_name(joint, "%s.joined", first->name);
                    aliases.emplace_back(joint, first);
                    if ((architecture.feature_draft() || architecture.graph == BlockGraph::HyperConnection) &&
                        count == 3 && std::string_view(names[0]) == "attn_q.weight") {
                        auto *key = members[1]->tensor, *value = members[2]->tensor;
                        auto *kv = ggml_new_tensor_2d(projection_views.get(), key->type, key->ne[0], key->ne[1] + value->ne[1]);
                        if (ggml_backend_buft_get_alloc_size(buft, kv) == ggml_nbytes(kv)) {
                            ggml_format_name(kv, "%s.kv", key->name);
                            aliases.emplace_back(kv, key);
                            kv_projections.emplace(key, ProjectionSlice{kv, 0});
                            kv_projections.emplace(value, ProjectionSlice{kv, key->ne[1]});
                        }
                    }
                    int64_t start = 0;
                    for (int j = 0; j < count; ++j) {
                        auto *m = members[j];
                        projections.emplace(m->tensor, ProjectionSlice{joint, start});
                        start += m->tensor->ne[1];
                        order.push_back(m);
                    }
                }
            }
            for (auto &up : uploads)
                if (!projections.contains(up.tensor)) order.push_back(&up);
            bytes = 0;
            for (auto *up : order) {
                bytes = (bytes + alignment - 1) / alignment * alignment;
                up->offset = bytes;
                bytes += ggml_backend_buft_get_alloc_size(buft, up->tensor);
            }
        }
        if (bytes) {
#ifdef QWENEDGE_HAS_METAL
            // Register only selected GGUF spans. Registering the gap between
            // two layers would pin their CPU experts in the Metal residency set.
            std::sort(uploads.begin(), uploads.end(),
                      [](const Upload &a, const Upload &b) { return a.data < b.data; });
            const size_t padding = gguf_get_alignment(header.get());
            const size_t span_limit = std::min<size_t>(size_t(1) << 30, ggml_backend_buft_get_max_size(buft));
            std::unordered_map<Tensor *, size_t> joint_bytes;
            for (auto [joint, first] : aliases)
                joint_bytes[first] = std::max(joint_bytes[first], ggml_nbytes(joint));
            for (size_t begin = 0; begin < uploads.size();) {
                size_t last = begin, largest = 0;
                const char *end = uploads[begin].data;
                const char *joint_end = end;
                while (last < uploads.size() && size_t(uploads[last].data - end) < padding) {
                    auto &entry = uploads[last];
                    // Keep indirect kernel-buffer offsets within 32 bits. Never
                    // split the constituent tensors of a joined projection.
                    if (last > begin && entry.data >= joint_end &&
                        size_t(entry.data - uploads[begin].data) + ggml_nbytes(entry.tensor) > span_limit)
                        break;
                    ++last;
                    joint_end = std::max(joint_end, entry.data + joint_bytes[entry.tensor]);
                    auto bytes = ggml_nbytes(entry.tensor);
                    largest = std::max({largest, bytes, joint_bytes[entry.tensor]});
                    end = entry.data + bytes;
                }
                if (largest > ggml_backend_buft_get_max_size(buft))
                    throw std::runtime_error("A GGUF tensor exceeds the Metal device buffer limit");
                auto *base = const_cast<char *>(uploads[begin].data);
                auto &buffer = part.device_buffers.emplace_back(ggml_backend_dev_buffer_from_host_ptr(
                    ggml_backend_get_device(dev.fast()), base, end - base, largest));
                if (!buffer)
                    throw std::runtime_error("Cannot map GGUF weights into Metal");
                ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                for (; begin < last; ++begin) {
                    auto &entry = uploads[begin];
                    if (ggml_backend_tensor_alloc(buffer.get(), entry.tensor,
                                                  const_cast<char *>(entry.data)) != GGML_STATUS_SUCCESS)
                        throw std::runtime_error("Cannot bind mapped Metal weight");
                }
            }
#else
            auto &device_buffer =
                part.device_buffers.emplace_back(ggml_backend_buft_alloc_buffer(buft, bytes));
            if (!device_buffer)
                throw std::runtime_error("Insufficient device memory for packed weights");
            ggml_backend_buffer_set_usage(device_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            auto *base = static_cast<char *>(ggml_backend_buffer_get_base(device_buffer.get()));
            for (auto &entry : uploads) {
                if (ggml_backend_tensor_alloc(device_buffer.get(), entry.tensor, base + entry.offset) !=
                    GGML_STATUS_SUCCESS)
                    throw std::runtime_error("Could not bind packed device weight");
                ggml_backend_tensor_set(entry.tensor, entry.data, 0, ggml_nbytes(entry.tensor));
            }
#endif
            for (auto [joint, first] : aliases) {
                if (ggml_backend_tensor_alloc(first->buffer, joint, first->data) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("Could not bind joined projections");
            }
        }
    };
    bind(*this);
    for (auto &part : parts)
        bind(*part);
    if (architecture.hc_mean_capture) {
        auto alias = [&](const std::string &src, const std::string &dst) {
            if (auto *t = find(src); t && !find(dst)) by_name.emplace(dst, t);
        };
        alias("selector_hidden.weight", "selector.weight");
        alias("selector_predecessor.weight", "selector.predecessor");
        alias("selector_successor.weight", "selector.successor");
        for (int i = 0; i < layers; ++i) {
            alias(layer_name(i, "attn_conv_base"), layer_name(i, "attention_conv.base_kernel"));
            alias(layer_name(i, "attn_conv_proj.weight"), layer_name(i, "attention_conv.weight"));
            alias(layer_name(i, "ffn_conv_base"), layer_name(i, "mlp_conv.base_kernel"));
            alias(layer_name(i, "ffn_conv_proj.weight"), layer_name(i, "mlp_conv.weight"));
        }
    }
#ifdef QWENEDGE_HAS_CUDA
    if (deferred_codebooks) {
        auto *pred = get("selector.predecessor"), *succ = get("selector.successor");
        mapped_dflash_codebooks = map_dflash_codebooks(pred, succ);
    }
#endif
    if (!parts.empty() && size_t(number("split.tensors.count")) != by_name.size() + skipped_tensors)
        throw std::runtime_error("Incomplete sharded GGUF");
    if (skipped_tensors)
        std::fprintf(stderr, "Skipped embedded MTP: tensors=%zu bytes=%zu\n",
                     skipped_tensors, skipped_mtp_bytes);
    resident_backbone = dev.gpu && !cpu_experts && !draft && gpu_layers >= layers;
#ifdef __APPLE__
    if (!draft && !ple_cache) {
        if (auto *ple = find("per_layer_token_embd.weight");
            ple && ple->type == GGML_TYPE_IQ4_NL && ple->nb[1] == PleRowCache::row_bytes &&
            ple->buffer && ggml_backend_buffer_is_host(ple->buffer)) {
            uint64_t memsize = 0;
            size_t len = sizeof(memsize);
            if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0 && memsize > 0) {
                const size_t dev_bytes = device_weight_bytes();
                const size_t reserve = dev_bytes + (size_t(6) << 30) + (size_t(512) << 20);
                size_t budget = 0;
                if (memsize > reserve) {
                    const size_t cap_bytes = (memsize <= (size_t(28) << 30))
                                                 ? (size_t(384) << 20)
                                                 : ((size_t(1) << 30) + (size_t(256) << 20));
                    budget = std::min<size_t>(memsize - reserve, cap_bytes);
                } else if (memsize >= (size_t(12) << 30)) {
                    budget = (memsize <= (size_t(28) << 30)) ? (size_t(64) << 20) : (size_t(256) << 20);
                }
                if (budget) {
                    auto src = tensor_source(*ple);
                    auto cache = std::make_unique<PleRowCache>(budget, src.path, src.offset, compact_ple);
                    if (cache->sets) {
                        if (cache->direct_io)
                            discard_mapped_pages(*ple);
                        ple_cache = std::move(cache);
                    }
                }
            }
        }
    }
#endif
#if defined(QWENEDGE_HAS_CUDA) || (defined(QWENEDGE_HAS_METAL) && defined(__aarch64__))
    if (!compressible_routers.empty()) {
#ifdef QWENEDGE_HAS_CUDA
        constexpr ggml_type router_wtype = GGML_TYPE_I16;
#else
        constexpr ggml_type router_wtype = GGML_TYPE_BF16;
#endif
        auto buft = ggml_backend_get_default_buffer_type(dev.fast());
        const size_t align = ggml_backend_buft_get_alignment(buft);
        std::unordered_map<Tensor *, const uint32_t *> router_src(compressible_routers.begin(), compressible_routers.end());
        router_word_views = arena((compressible_routers.size() + size_t(layers) + 1) * ggml_tensor_overhead());
        struct RouterAlloc {
            Tensor *joint = nullptr, *first = nullptr, *second = nullptr;
            const uint32_t *first_data = nullptr, *second_data = nullptr;
            size_t offset = 0;
        };
        std::vector<RouterAlloc> allocs;
        std::unordered_set<Tensor *> paired;
        size_t router_bytes = 0;
        if (group) {
            for (int l = first; l < layers; ++l) {
                const auto prefix = "blk." + std::to_string(l) + ".";
                auto *g = find(prefix + "ffn_gate_inp.weight");
                auto *s = find(prefix + "ffn_gate_inp_shexp.weight");
                if (!g || !s || !router_src.contains(g) || !router_src.contains(s)) continue;
                const int64_t g_rows = g->ne[1], s_rows = s->ne[1], r_width = g->ne[0];
                if ((r_width != 2048 && r_width != 2560) || s->ne[0] != r_width || g_rows < 1 || s_rows < 1) continue;
                const size_t first_bytes = size_t(r_width) * size_t(g_rows) * sizeof(uint16_t);
                if (first_bytes % align != 0) continue;
                auto *joint = ggml_new_tensor_2d(router_word_views.get(), router_wtype, r_width, g_rows + s_rows);
                auto *gw = ggml_new_tensor_2d(router_word_views.get(), router_wtype, r_width, g_rows);
                auto *sw = ggml_new_tensor_2d(router_word_views.get(), router_wtype, r_width, s_rows);
                router_bytes = (router_bytes + align - 1) / align * align;
                allocs.push_back({joint, gw, sw, router_src.at(g), router_src.at(s), router_bytes});
                router_bytes += ggml_backend_buft_get_alloc_size(buft, joint);
                router_words.emplace(g, gw);
                router_words.emplace(s, sw);
                router_words.emplace(joint, joint);
                projections.emplace(g, ProjectionSlice{joint, 0});
                projections.emplace(s, ProjectionSlice{joint, g_rows});
                paired.insert(g);
                paired.insert(s);
            }
        }
        for (const auto &[raw, data] : compressible_routers) {
            if (paired.contains(raw)) continue;
            auto *tw = ggml_new_tensor_2d(router_word_views.get(), router_wtype, raw->ne[0], raw->ne[1]);
            router_bytes = (router_bytes + align - 1) / align * align;
            allocs.push_back({nullptr, tw, nullptr, data, nullptr, router_bytes});
            router_bytes += ggml_backend_buft_get_alloc_size(buft, tw);
            router_words.emplace(raw, tw);
        }
        router_word_buffer.reset(ggml_backend_buft_alloc_buffer(buft, router_bytes));
        if (!router_word_buffer) throw std::bad_alloc();
        ggml_backend_buffer_set_usage(router_word_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto *rbase = static_cast<char *>(ggml_backend_buffer_get_base(router_word_buffer.get()));
        std::vector<uint16_t> words;
        auto upload_words = [&](Tensor *dst, const uint32_t *src_bits, char *addr) {
            if (ggml_backend_tensor_alloc(router_word_buffer.get(), dst, addr) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("Could not bind compressed router tensor");
            words.resize(ggml_nelements(dst));
            std::transform(src_bits, src_bits + words.size(), words.begin(), [](uint32_t x) { return uint16_t(x >> 16); });
            ggml_backend_tensor_set(dst, words.data(), 0, words.size() * sizeof(uint16_t));
        };
        for (const auto &a : allocs) {
            char *addr = rbase + a.offset;
            upload_words(a.first, a.first_data, addr);
            if (a.second) {
                upload_words(a.second, a.second_data, addr + ggml_nbytes(a.first));
                if (ggml_backend_tensor_alloc(router_word_buffer.get(), a.joint, addr) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("Could not bind joined compressed router tensor");
            }
        }
    }
#endif
#ifdef QWENEDGE_HAS_METAL
    if (!plane_matrices.empty()) {
        dense_plane_views=arena((plane_matrices.size()+1)*ggml_tensor_overhead());
        for(auto *weight:plane_matrices) {
            auto *plane=ggml_new_tensor_1d(dense_plane_views.get(),GGML_TYPE_I8,
                dense_planes::size(weight->type,weight->ne[0],weight->ne[1]));
            ggml_format_name(plane,"%s.planes",weight->name);
            dense_plane_weights.emplace(weight,plane);
        }
        dense_plane_buffer.reset(ggml_backend_alloc_ctx_tensors(dense_plane_views.get(),dev.fast()));
        if(!dense_plane_buffer)throw std::bad_alloc();
        ggml_backend_buffer_set_usage(dense_plane_buffer.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for(auto *weight:plane_matrices) {
            auto packed=dense_planes::pack(weight->data,weight->type,weight->ne[0],weight->ne[1]);
            ggml_backend_tensor_set(dense_plane_weights.at(weight),packed.data(),0,packed.size());
            discard_mapped_pages(*weight);
        }
        std::fprintf(stderr,"Lossless dense planes: %zu matrices, native %zu replaced by %zu device bytes\n",
            plane_matrices.size(),dense_plane_host_bytes,ggml_backend_buffer_get_size(dense_plane_buffer.get()));
    }
    if (affine_draft) {
        if (group) {
            // Preserve the same fused gate/up projection shape after its BF16
            // source leaves the Metal residency set. This alias is never an
            // execution weight: the proposal graph substitutes its AF4 planes.
            for (int i=0;i<layers;++i) {
                auto *g=find(layer_name(i,"ffn_gate.weight")), *u=find(layer_name(i,"ffn_up.weight"));
                if (!g || !u || g->type!=GGML_TYPE_BF16 || u->type!=g->type ||
                    !g->buffer || !ggml_backend_buffer_is_host(g->buffer) || g->buffer!=u->buffer ||
                    g->ne[0]!=u->ne[0] || static_cast<char *>(g->data)+ggml_nbytes(g)!=u->data) continue;
                auto *joint=ggml_new_tensor_2d(projection_views.get(),g->type,g->ne[0],g->ne[1]+u->ne[1]);
                ggml_format_name(joint,"%s.joined",g->name);
                if (ggml_backend_tensor_alloc(g->buffer,joint,g->data)!=GGML_STATUS_SUCCESS)
                    throw std::runtime_error("Cannot bind host DFlash gate/up source");
                projections.emplace(g,ProjectionSlice{joint,0});
                projections.emplace(u,ProjectionSlice{joint,g->ne[1]});
            }
        }
        if (group) {
            // Preserve the exact joined QKV/KV shapes without retaining a
            // second BF16 device copy after both consumers select AF4.
            for(int i=0;i<layers;++i){
                auto*q=get(layer_name(i,"attn_q.weight")),*k=get(layer_name(i,"attn_k.weight")),*v=get(layer_name(i,"attn_v.weight"));
                if(q->buffer!=k->buffer || k->buffer!=v->buffer || !ggml_backend_buffer_is_host(q->buffer) ||
                   q->type!=GGML_TYPE_BF16 || k->type!=q->type || v->type!=q->type ||
                   q->ne[0]!=k->ne[0] || k->ne[0]!=v->ne[0] ||
                   static_cast<char*>(q->data)+ggml_nbytes(q)!=k->data ||
                   static_cast<char*>(k->data)+ggml_nbytes(k)!=v->data)
                    continue; // Nonadjacent or other-format sources project separately.
                auto*joint=ggml_new_tensor_2d(projection_views.get(),q->type,q->ne[0],q->ne[1]+k->ne[1]+v->ne[1]);
                auto*kv=ggml_new_tensor_2d(projection_views.get(),q->type,q->ne[0],k->ne[1]+v->ne[1]);
                ggml_format_name(joint,"%s.joined",q->name);ggml_format_name(kv,"%s.kv",k->name);
                if(ggml_backend_tensor_alloc(q->buffer,joint,q->data)!=GGML_STATUS_SUCCESS ||
                   ggml_backend_tensor_alloc(k->buffer,kv,k->data)!=GGML_STATUS_SUCCESS)
                    throw std::runtime_error("Cannot bind host DFlash QKV source");
                projections.emplace(q,ProjectionSlice{joint,0});projections.emplace(k,ProjectionSlice{joint,q->ne[1]});
                projections.emplace(v,ProjectionSlice{joint,q->ne[1]+k->ne[1]});
                kv_projections.emplace(k,ProjectionSlice{kv,0});kv_projections.emplace(v,ProjectionSlice{kv,k->ne[1]});
            }
        }
        // BF16 sources remain host-readable; fc/KV and proposal QKV all use AF4.
        std::vector<Tensor *> matrices;
        for (const auto &[name, raw] : by_name) {
            if (!(name.starts_with("blk.") || name == "selector.weight") ||
                !affine_source(raw) || !raw->buffer) continue;
            auto *w = raw;
            if (auto it=projections.find(raw); it!=projections.end()) w=it->second.matrix;
            if (std::find(matrices.begin(),matrices.end(),w)==matrices.end()) matrices.push_back(w);
        }
        // Context and proposal projections use the same quantization format.
        // Q8/F16 sources continue to use their original representation.
        auto add = [&](Tensor *w) {
            if (affine_source(w) && std::find(matrices.begin(), matrices.end(), w) == matrices.end())
                matrices.push_back(w);
        };
        add(get("fc.weight"));
        for (int i = 0; i < layers; ++i) for (const char *name : {"attn_k.weight", "attn_v.weight"}) {
            auto *w = get(layer_name(i, name));
            if (auto it = kv_projections.find(w); it != kv_projections.end()) w = it->second.matrix;
            add(w);
        }
        dflash_affine_views=arena((matrices.size()+1)*ggml_tensor_overhead());
        for (auto *w:matrices) {
            auto *p=ggml_new_tensor_1d(dflash_affine_views.get(),GGML_TYPE_I8,dflash_affine::size(w->ne[0],w->ne[1]));
            ggml_set_name(p,w->name);
            dflash_affine_weights.emplace(w,p);
        }
        dflash_affine_buffer.reset(ggml_backend_alloc_ctx_tensors(dflash_affine_views.get(),dev.fast()));
        if (!dflash_affine_buffer) throw std::bad_alloc();
        ggml_backend_buffer_set_usage(dflash_affine_buffer.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto *w:matrices) {
            std::vector<ggml_bf16_t> source(ggml_nelements(w));
            ggml_backend_tensor_get(w,source.data(),0,source.size()*2);
            auto packed=dflash_affine::pack(source.data(),w->ne[0],w->ne[1]);
            ggml_backend_tensor_set(dflash_affine_weights.at(w),packed.data(),0,packed.size());
        }
        std::fprintf(stderr,"DFlash AF4G64: %zu projections, %zu additional device bytes (included in budget)\n",
                     matrices.size(),ggml_backend_buffer_get_size(dflash_affine_buffer.get()));
        for (auto *w:matrices) if (ggml_backend_buffer_is_host(w->buffer)) discard_mapped_pages(*w);
        std::fprintf(stderr,"DFlash AF4G64: skipped %zu unused BF16 device bytes\n", dflash_affine_host_bytes);
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    if (cuda_affine_draft && dflash_affine_host_bytes > 0) {
        if (group) {
            for (int i = 0; i < layers; ++i) {
                auto *g = find(layer_name(i, "ffn_gate.weight")), *u = find(layer_name(i, "ffn_up.weight"));
                if (!g || !u || g->type != GGML_TYPE_BF16 || u->type != g->type ||
                    !g->buffer || !ggml_backend_buffer_is_host(g->buffer) || g->buffer != u->buffer ||
                    g->ne[0] != u->ne[0] || static_cast<char *>(g->data) + ggml_nbytes(g) != u->data) continue;
                auto *joint = ggml_new_tensor_2d(projection_views.get(), g->type, g->ne[0], g->ne[1] + u->ne[1]);
                ggml_format_name(joint, "%s.joined", g->name);
                if (ggml_backend_tensor_alloc(g->buffer, joint, g->data) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("Cannot bind host CUDA DFlash gate/up source");
                projections.emplace(g, ProjectionSlice{joint, 0});
                projections.emplace(u, ProjectionSlice{joint, g->ne[1]});
            }
            for (int i = 0; i < layers; ++i) {
                auto *q = get(layer_name(i, "attn_q.weight")), *k = get(layer_name(i, "attn_k.weight")),
                     *v = get(layer_name(i, "attn_v.weight"));
                if (q->buffer != k->buffer || k->buffer != v->buffer || !ggml_backend_buffer_is_host(q->buffer) ||
                    q->type != GGML_TYPE_BF16 || k->type != q->type || v->type != q->type ||
                    q->ne[0] != k->ne[0] || k->ne[0] != v->ne[0] ||
                    static_cast<char *>(q->data) + ggml_nbytes(q) != k->data ||
                    static_cast<char *>(k->data) + ggml_nbytes(k) != v->data) continue;
                auto *joint = ggml_new_tensor_2d(projection_views.get(), q->type, q->ne[0], q->ne[1] + k->ne[1] + v->ne[1]);
                auto *kv = ggml_new_tensor_2d(projection_views.get(), q->type, q->ne[0], k->ne[1] + v->ne[1]);
                ggml_format_name(joint, "%s.joined", q->name);
                ggml_format_name(kv, "%s.kv", k->name);
                if (ggml_backend_tensor_alloc(q->buffer, joint, q->data) != GGML_STATUS_SUCCESS ||
                    ggml_backend_tensor_alloc(k->buffer, kv, k->data) != GGML_STATUS_SUCCESS)
                    throw std::runtime_error("Cannot bind host CUDA DFlash QKV source");
                projections.emplace(q, ProjectionSlice{joint, 0});
                projections.emplace(k, ProjectionSlice{joint, q->ne[1]});
                projections.emplace(v, ProjectionSlice{joint, q->ne[1] + k->ne[1]});
                kv_projections.emplace(k, ProjectionSlice{kv, 0});
                kv_projections.emplace(v, ProjectionSlice{kv, k->ne[1]});
            }
        }
        std::vector<Tensor *> matrices;
        auto add = [&](Tensor *w) {
            if (cuda_affine_source(w) && w->buffer && ggml_backend_buffer_is_host(w->buffer) &&
                std::find(matrices.begin(), matrices.end(), w) == matrices.end())
                matrices.push_back(w);
        };
        for (const auto &[name, raw] : by_name) {
            if (name == "selector.predecessor" || name == "selector.successor" ||
                name == "selector_predecessor.weight" || name == "selector_successor.weight") continue;
            if (!cuda_affine_source(raw) || !raw->buffer || !ggml_backend_buffer_is_host(raw->buffer)) continue;
            auto *w = raw;
            if (auto it = projections.find(raw); it != projections.end()) w = it->second.matrix;
            add(w);
        }
        add(get("fc.weight"));
        for (int i = 0; i < layers; ++i)
            for (const char *nm : {"attn_k.weight", "attn_v.weight"}) {
                auto *w = get(layer_name(i, nm));
                if (auto it = kv_projections.find(w); it != kv_projections.end()) w = it->second.matrix;
                add(w);
            }
        dflash_affine_views = arena((matrices.size() + 1) * ggml_tensor_overhead());
        for (auto *w : matrices) {
            auto *p = ggml_new_tensor_2d(dflash_affine_views.get(), GGML_TYPE_I8,
                                         int64_t(dflash_affine::cuda_row_bytes(size_t(w->ne[0]))), w->ne[1]);
            ggml_set_name(p, w->name);
            dflash_affine_weights.emplace(w, p);
        }
        dflash_affine_buffer.reset(ggml_backend_alloc_ctx_tensors(dflash_affine_views.get(), dev.fast()));
        if (!dflash_affine_buffer) throw std::bad_alloc();
        ggml_backend_buffer_set_usage(dflash_affine_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::vector<std::vector<uint8_t>> packed_all(matrices.size());
        {
            std::atomic<size_t> next_m{0};
            const unsigned nth = std::min<unsigned>(16u, std::max<unsigned>(1u, unsigned(matrices.size())));
            std::vector<std::thread> workers;
            workers.reserve(nth);
            for (unsigned t = 0; t < nth; ++t) {
                workers.emplace_back([&] {
                    for (;;) {
                        const size_t idx = next_m.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= matrices.size()) break;
                        auto *w = matrices[idx];
                        packed_all[idx] = dflash_affine::pack_cuda(
                            static_cast<const ggml_bf16_t *>(w->data), size_t(w->ne[0]), size_t(w->ne[1]));
                    }
                });
            }
            for (auto &th : workers) th.join();
        }
        for (size_t idx = 0; idx < matrices.size(); ++idx) {
            auto *w = matrices[idx];
            ggml_backend_tensor_set(dflash_affine_weights.at(w), packed_all[idx].data(), 0, packed_all[idx].size());
            discard_mapped_pages(*w);
        }
        std::fprintf(stderr, "CUDA DFlash AF4G64: %zu projections, %zu MiB BF16 -> %zu MiB AF4G64\n",
                     matrices.size(), dflash_affine_host_bytes >> 20,
                     ggml_backend_buffer_get_size(dflash_affine_buffer.get()) >> 20);
    }
    if (mtp_slots) mtp_cache = make_draft_expert_cache(*this, dev.fast(), mtp_slots);
    if (blas.valid()) blas.get();
    if (dev.gpu && !draft && (architecture.graph == BlockGraph::Hybrid ||
        architecture.graph == BlockGraph::HyperConnection))
        canonical_q6 = supports_dense_q6();
    if (resident_backbone && architecture.graph == BlockGraph::Hybrid) {
        gpu_moe = prepare_gpu_moe(*this, layers);
    }
#endif
}
class PleWarmer {
    std::atomic<bool> stop{false};
    std::atomic<bool> complete{false};
    std::thread worker;
  public:
    PleWarmer(const void *base, size_t bytes) {
        if (!base || bytes == 0) return;
        worker = std::thread([this, base, bytes] {
#ifdef _WIN32
            SYSTEM_INFO si{};
            GetSystemInfo(&si);
            const uintptr_t page = si.dwPageSize ? si.dwPageSize : 4096;
            const uintptr_t start = reinterpret_cast<uintptr_t>(base) & ~(page - 1);
            const uintptr_t end = (reinterpret_cast<uintptr_t>(base) + bytes + page - 1) & ~(page - 1);
            constexpr size_t chunk = 256ull << 20;
            bool all_done = true;
            for (uintptr_t cur = start; cur < end; cur += chunk) {
                if (stop.load(std::memory_order_relaxed) || expert_pack_budget() < (3ull << 30)) {
                    all_done = false;
                    break;
                }
                const size_t len = std::min<size_t>(chunk, end - cur);
                WIN32_MEMORY_RANGE_ENTRY entry{reinterpret_cast<void *>(cur), len};
                PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0);
            }
            if (all_done) complete.store(true, std::memory_order_release);
#elif defined(POSIX_MADV_WILLNEED)
            const long ps = sysconf(_SC_PAGESIZE);
            if (ps > 0) {
                const uintptr_t page = uintptr_t(ps);
                const uintptr_t start = reinterpret_cast<uintptr_t>(base) & ~(page - 1);
                const uintptr_t end = (reinterpret_cast<uintptr_t>(base) + bytes + page - 1) & ~(page - 1);
                posix_madvise(reinterpret_cast<void *>(start), end - start, POSIX_MADV_WILLNEED);
                // Populate process PTEs in parallel when ample host RAM is available
                // to eliminate minor page faults during latency-critical PLE decode lookups.
                if (expert_pack_budget() > bytes + (4ull << 30)) {
                    const size_t total_pages = (end - start) / page;
                    const unsigned hw = std::thread::hardware_concurrency();
                    const unsigned nthreads = std::min<unsigned>(32u, std::max<unsigned>(1u, hw / 2));
                    std::atomic<uint64_t> sink{0};
                    std::vector<std::thread> touchers;
                    touchers.reserve(nthreads);
                    for (unsigned t = 0; t < nthreads; ++t) {
                        const size_t p0 = (total_pages * t) / nthreads;
                        const size_t p1 = (total_pages * (t + 1)) / nthreads;
                        touchers.emplace_back([this, start, page, p0, p1, &sink] {
                            uint64_t acc = 0;
                            const auto *ptr = reinterpret_cast<const volatile uint8_t *>(start);
                            for (size_t p = p0; p < p1; ++p) {
                                if ((p & 1023u) == 0 && stop.load(std::memory_order_relaxed)) return;
                                acc += ptr[p * page];
                            }
                            sink.fetch_add(acc, std::memory_order_relaxed);
                        });
                    }
                    for (auto &th : touchers) th.join();
                    if (!stop.load(std::memory_order_relaxed))
                        complete.store(true, std::memory_order_release);
                }
            }
#endif
        });
    }
    bool done() const { return complete.load(std::memory_order_acquire); }
    void wait() {
        if (worker.joinable()) worker.join();
    }
    ~PleWarmer() {
        stop.store(true, std::memory_order_relaxed);
        if (worker.joinable()) worker.join();
    }
};
void Weights::warm_host_ple() {
#ifdef _WIN32
    if (windows_ple || windows_ple_pool) return;
#endif
    if (ple_warmer) return;
    auto *ple = find("per_layer_token_embd.weight");
    if (!ple || !ple->buffer || !ggml_backend_buffer_is_host(ple->buffer)) return;
#ifdef _WIN32
    const auto exclusive_ple = [&](const Part &part) {
        return part.file && part.file->base && part.host.get() == ple->buffer &&
               gguf_get_n_tensors(part.header.get()) == 1 && ggml_get_first_tensor(part.directory.get()) == ple;
    };
    bool exclusive = exclusive_ple(*this);
    for (const auto &part : parts) exclusive = exclusive || exclusive_ple(*part);
    const size_t row_cache_bytes = size_t(131072) * ple->nb[1];
    // Sparse row reads benefit from dropping an exclusive large mapped shard
    // even when the whole table could nominally fit in available system RAM.
    if (exclusive && ple->type == GGML_TYPE_IQ4_NL && ggml_is_contiguous(ple) &&
        ggml_nbytes(ple) > 4 * row_cache_bytes && row_cache_bytes <= expert_pack_budget()) {
        const auto source = tensor_source(*ple);
        if (!source.path.empty()) {
            const size_t cache_bytes = size_t(4) * 131072 * ple->nb[1];
            if (std::thread::hardware_concurrency() >= 4 && cache_bytes <= expert_pack_budget() / 4) {
                windows_ple_pool = std::make_unique<WindowsPlePool>(source.path, source.offset, ple->ne[1], ple->nb[1]);
            } else {
                windows_ple = std::make_unique<WindowsPleReader>(source.path, source.offset, ple->ne[1], ple->nb[1]);
            }
            // Keeping the file mapped increases unbuffered read latency.
            // Only detach shards whose sole tensor is PLE.
            auto detach = [&](Part &part) {
                if (!part.file || !part.file->base || part.host.get() != ple->buffer ||
                    gguf_get_n_tensors(part.header.get()) != 1 ||
                    ggml_get_first_tensor(part.directory.get()) != ple) return false;
                void *base = part.file->base;
                if (!UnmapViewOfFile(base)) throw std::runtime_error("Cannot detach direct PLE mapping");
                part.file->base = nullptr;
                part.host.reset();
                ple->buffer = nullptr;
                ple->data = nullptr;
                return true;
            };
            bool detached = detach(*this);
            for (auto &part : parts) if (!detached) detached = detach(*part);
            return;
        }
        // Unsupported storage uses the mapped reader below.
    }
#endif
    const size_t bytes = ggml_nbytes(ple);
    if (bytes < (128ull << 20) || expert_pack_budget() < (3ull << 30)) return;
    ple_warmer = std::make_unique<PleWarmer>(ple->data, bytes);
}
void Weights::wait_host_ple() {
    if (ple_warmer) ple_warmer->wait();
}
bool Weights::is_ple_warm() const {
    return ple_warmer && ple_warmer->done();
}
#ifdef _WIN32
bool Weights::windows_ple_missing(std::span<const int> rows) const {
    if (windows_ple_pool) return windows_ple_pool->missing(rows);
    return windows_ple && windows_ple->missing(rows);
}
bool Weights::gather_windows_ple(const Tensor &table, std::span<const int> rows, void *dst) const {
    if ((!windows_ple && !windows_ple_pool) || &table != find("per_layer_token_embd.weight")) return false;
    if (windows_ple_pool) windows_ple_pool->gather(rows, dst);
    else windows_ple->gather(rows, dst);
    return true;
}
#endif
Weights::~Weights() {
    ple_warmer.reset();
}
size_t Weights::embedded_mtp_weight_bytes() const {
    size_t bytes = 0;
    const auto count = [&](const Part &part) {
        for (int64_t i = 0; i < gguf_get_n_tensors(part.header.get()); ++i) {
            const std::string_view name = gguf_get_tensor_name(part.header.get(), i);
            if (!name.starts_with("blk.")) continue;
            int layer = -1;
            auto [end, error] = std::from_chars(name.data() + 4, name.data() + name.size(), layer);
            if (error == std::errc{} && end < name.data() + name.size() && *end == '.' &&
                layer >= dimensions.target_blocks() && layer < dimensions.blocks)
                bytes += gguf_get_tensor_size(part.header.get(), i);
        }
    };
    count(*this);
    for (const auto &part : parts) count(*part);
    return bytes;
}
size_t Weights::device_weight_bytes() const {
    // PLE gathers a handful of CPU-mapped rows per token, even with all layers on GPU.
    auto bytes = [](const Part &part) {
        auto *table = ggml_get_tensor(part.directory.get(), "per_layer_token_embd.weight");
        size_t host = table ? ggml_nbytes(table) : 0;
        if (host > part.file->size) throw std::runtime_error("Truncated PLE embedding table");
        return part.file->size - host;
    };
    size_t size = bytes(*this);
    for (const auto &part : parts)
        size += bytes(*part);
    if (dflash_affine_buffer) size += ggml_backend_buffer_get_size(dflash_affine_buffer.get());
    if (dense_plane_buffer) size += ggml_backend_buffer_get_size(dense_plane_buffer.get());
    return size - std::min(size, skipped_mtp_bytes + dflash_affine_host_bytes + dense_plane_host_bytes + host_token_embedding_bytes);
}
size_t Weights::allocated_device_bytes() const {
    auto buffers_size = [](const Part &part) {
        size_t bytes = 0;
        for (const auto &buffer : part.device_buffers)
            bytes += ggml_backend_buffer_get_size(buffer.get());
        return bytes;
    };
    size_t bytes = buffers_size(*this);
    for (const auto &part : parts)
        bytes += buffers_size(*part);
    if (dense_plane_buffer) bytes += ggml_backend_buffer_get_size(dense_plane_buffer.get());
    if (router_word_buffer) bytes += ggml_backend_buffer_get_size(router_word_buffer.get());
    if (dflash_codebook_buffer) bytes += ggml_backend_buffer_get_size(dflash_codebook_buffer.get());
    if (dflash_affine_buffer) bytes += ggml_backend_buffer_get_size(dflash_affine_buffer.get());
#ifdef QWENEDGE_HAS_CUDA
    if (mtp_cache) bytes += mtp_cache->allocated_device_bytes();
#endif
    return bytes;
}
size_t Weights::dflash_codebook_device_bytes(Devices &dev) const {
    if (!dev.gpu || !mapped_dflash_codebooks) return 0;
    auto buft = ggml_backend_get_default_buffer_type(dev.fast());
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t first = ggml_backend_buft_get_alloc_size(buft, get("selector.predecessor"));
    const size_t second = ggml_backend_buft_get_alloc_size(buft, get("selector.successor"));
    if (first > SIZE_MAX - alignment || (first + alignment - 1) / alignment * alignment > SIZE_MAX - second)
        throw std::overflow_error("DFlash codebooks exceed address space");
    return (first + alignment - 1) / alignment * alignment + second;
}
bool Weights::place_dflash_codebooks_on_device(Devices &dev) {
    const size_t bytes = dflash_codebook_device_bytes(dev);
    if (!bytes) return false;
    auto buft = ggml_backend_get_default_buffer_type(dev.fast());
    Buffer buffer(ggml_backend_buft_alloc_buffer(buft, bytes));
    if (!buffer) return false; // Another process can consume memory after planning.
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    auto views = arena(2 * ggml_tensor_overhead());
    auto *pred = get("selector.predecessor"), *succ = get("selector.successor");
    auto *device_pred = ggml_dup_tensor(views.get(), pred);
    auto *device_succ = ggml_dup_tensor(views.get(), succ);
    ggml_set_name(device_pred, "selector.predecessor");
    ggml_set_name(device_succ, "selector.successor");
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t first = ggml_backend_buft_get_alloc_size(buft, pred);
    const size_t offset = (first + alignment - 1) / alignment * alignment;
    auto *base = static_cast<char *>(ggml_backend_buffer_get_base(buffer.get()));
    if (ggml_backend_tensor_alloc(buffer.get(), device_pred, base) != GGML_STATUS_SUCCESS ||
        ggml_backend_tensor_alloc(buffer.get(), device_succ, base + offset) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("Cannot bind DFlash device codebooks");
    ggml_backend_tensor_set(device_pred, pred->data, 0, ggml_nbytes(pred));
    ggml_backend_tensor_set(device_succ, succ->data, 0, ggml_nbytes(succ));
    ggml_backend_synchronize(dev.fast());
    by_name.at("selector.predecessor") = device_pred;
    by_name.at("selector.successor") = device_succ;
    dflash_codebook_views = std::move(views);
    dflash_codebook_buffer = std::move(buffer);
    mapped_dflash_codebooks.reset();
    return true;
}
Weights::TensorSource Weights::tensor_source(const Tensor &t) const {
    auto check = [&](const Part &part) -> TensorSource {
        if (!part.file || !part.file->base) return {};
        const auto *base = static_cast<const char *>(part.file->base);
        const auto *ptr = static_cast<const char *>(t.data);
        if (ptr >= base && size_t(ptr - base) + ggml_nbytes(&t) <= part.file->size)
            return {part.file->path, size_t(ptr - base)};
        return {};
    };
    if (auto src = check(*this); !src.path.empty()) return src;
    for (const auto &part : parts)
        if (auto src = check(*part); !src.path.empty()) return src;
    return {};
}
Tensor *Weights::output_weight() const {
    if (auto *output = find("output.weight"))
        return output;
    return get("token_embd.weight");
}
std::string Weights::layer_name(int i, const char *tensor) {
    return "blk." + std::to_string(i) + "." + tensor;
}
Tensor *Weights::find(const std::string &name) const {
    auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : it->second;
}
Tensor *Weights::get(const std::string &name) const {
    auto *t = find(name);
    if (!t)
        throw std::runtime_error("Missing tensor " + name);
    return t;
}
int Weights::dflash_vocab_size() const {
    const int v = number(architecture.key("vocab_size"), -1);
    if (v > 0) return v;
    if (auto *p = find("selector.predecessor")) return int(p->ne[1]);
    throw std::runtime_error("Missing DFlash vocabulary size");
}
int Weights::number(const std::string &k, int def) const {
    auto *h = header.get();
    auto i = gguf_find_key(h, k.c_str());
    if (i < 0)
        return def;
    if (gguf_get_kv_type(h, i) == GGUF_TYPE_BOOL)
        return gguf_get_val_bool(h, i) ? 1 : 0;
    if (gguf_get_kv_type(h, i) == GGUF_TYPE_UINT16)
        return int(gguf_get_val_u16(h, i));
    if (gguf_get_kv_type(h, i) == GGUF_TYPE_INT32)
        return gguf_get_val_i32(h, i);
    if (gguf_get_kv_type(h, i) != GGUF_TYPE_UINT32 || gguf_get_val_u32(h, i) > uint32_t(INT32_MAX))
        throw std::runtime_error("Invalid integer " + k);
    return int(gguf_get_val_u32(h, i));
}
float Weights::real(const std::string &k, float def) const {
    auto *h = header.get();
    auto i = gguf_find_key(h, k.c_str());
    if (i < 0)
        return def;
    if (gguf_get_kv_type(h, i) != GGUF_TYPE_FLOAT32)
        throw std::runtime_error("Invalid float " + k);
    return gguf_get_val_f32(h, i);
}
std::string Weights::text(const std::string &k) const {
    auto *h = header.get();
    auto i = gguf_find_key(h, k.c_str());
    return i >= 0 && gguf_get_kv_type(h, i) == GGUF_TYPE_STRING ? gguf_get_val_str(h, i) : "";
}
std::vector<int> Weights::integers(const std::string &k) const {
    auto *h = header.get();
    auto i = gguf_find_key(h, k.c_str());
    if (i < 0)
        return {};
    if (gguf_get_kv_type(h, i) != GGUF_TYPE_ARRAY)
        throw std::runtime_error("Expected array " + k);
    std::vector<int> v(gguf_get_arr_n(h, i));
    auto p = gguf_get_arr_data(h, i);
    for (size_t j = 0; j < v.size(); ++j)
        switch (gguf_get_arr_type(h, i)) {
        case GGUF_TYPE_UINT32:
            v[j] = static_cast<const uint32_t *>(p)[j];
            break;
        case GGUF_TYPE_INT32:
            v[j] = static_cast<const int32_t *>(p)[j];
            break;
        case GGUF_TYPE_UINT64:
            if (static_cast<const uint64_t *>(p)[j] > INT32_MAX)
                throw std::runtime_error("Array value too large");
            v[j] = int(static_cast<const uint64_t *>(p)[j]);
            break;
        case GGUF_TYPE_BOOL:
            v[j] = static_cast<const uint8_t *>(p)[j] != 0;
            break;
        default:
            throw std::runtime_error("Invalid array " + k);
        }
    return v;
}
std::vector<uint64_t> Weights::longs(const std::string &k) const {
    auto *h = header.get();
    auto i = gguf_find_key(h, k.c_str());
    if (i < 0 || gguf_get_kv_type(h, i) != GGUF_TYPE_ARRAY)
        throw std::runtime_error("Missing array " + k);
    if (gguf_get_arr_type(h, i) == GGUF_TYPE_UINT64 || gguf_get_arr_type(h, i) == GGUF_TYPE_INT64) {
        std::vector<uint64_t> result(gguf_get_arr_n(h, i));
        std::memcpy(result.data(), gguf_get_arr_data(h, i), result.size() * sizeof(uint64_t));
        return result;
    }
    auto v = integers(k);
    return {v.begin(), v.end()};
}
} // namespace qwenedge::native
