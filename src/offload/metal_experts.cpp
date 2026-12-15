#include "model/expert_planes.hpp"
#include "slot_recycler.hpp"
#include "experts.hpp"
#include "backend/cpu/cpu_pool.hpp"
#include "backend/cpu/packed_q8_k.hpp"
#include "backend/metal/dispatch.h"
#include "backend/metal/expert_jobs.h"
#include "backend/metal/expert_miss_grid.hpp"
#include "backend/metal/operators.hpp"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mutex>
#include <numeric>
#include <pthread/qos.h>
#include <sys/mman.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <thread>
#include <unistd.h>

namespace qwenedge::native {
size_t metal_host_reclaimable_bytes(size_t page) {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const auto host = mach_host_self();
    const auto status = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (status != KERN_SUCCESS) return SIZE_MAX;

    // Disjoint XNU physical page sets:
    // - free_count: immediately free physical pages
    // - external_page_count: clean/file-backed UBC & mmap pages (evictable without swap)
    // - purgeable_count: volatile anonymous pages (subset of internal_page_count)
    // - non_purgeable_anon / 2: conservative 2:1 WKdm RAM compressor credit on idle desktop anonymous pages
    const size_t clean_pages = size_t(vm.free_count) + size_t(vm.external_page_count) + size_t(vm.purgeable_count);
    const size_t non_purgeable_anon =
        vm.internal_page_count > vm.purgeable_count ? (size_t(vm.internal_page_count) - size_t(vm.purgeable_count)) : 0;
    const size_t raw_reclaimable = page * (clean_pages + non_purgeable_anon / 2);
    // Reserve 512 MiB on unified RAM for host PleRowCache (384 MiB) + kernel/stack headroom.
    constexpr size_t host_headroom = size_t{512} << 20;
    return raw_reclaimable > host_headroom ? (raw_reclaimable - host_headroom) : 0;
}

namespace {

bool dedup_rows(int rows) {
    return rows >= 1 && rows <= 8;
}
// GPU hit descriptors and CPU miss descriptors must not share the boundary
// cache line. Partial groups otherwise place the CPU table inside the last
// 128-byte line written/read by the GPU hit stage (5 rows: byte 480).
static int expert_job_storage_rows(int rows) {
    return (rows + 3) / 4 * 4;
}
bool direct_rows(int rows) {
    return rows >= 1 && rows <= 8;
}

bool zero_spill_type(ggml_type t) {
    switch (t) {
    case GGML_TYPE_IQ2_S:
    case GGML_TYPE_IQ3_XXS:
    case GGML_TYPE_IQ3_S:
    case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K:
    case GGML_TYPE_Q6_K:
        return true;
    default:
        return false;
    }
}

class ShardFiles {
    static constexpr int fds_per_shard = 16;
    static constexpr size_t io_align = 4096;
    struct Entry {
        std::string path;
        std::array<int, fds_per_shard> fds;
    };
    std::vector<Entry> shards;
    std::atomic<uint32_t> rr{0};
    std::atomic<bool> direct_decode{false};

  public:
    ShardFiles() = default;
    ShardFiles(const ShardFiles &) = delete;
    void decode_io(bool enabled) { direct_decode.store(enabled, std::memory_order_relaxed); }
    ~ShardFiles() {
        for (auto &s : shards)
            for (int fd : s.fds)
                if (fd >= 0) close(fd);
    }
    int register_path(const std::string &path) {
        if (path.empty()) return -1;
        for (size_t i = 0; i < shards.size(); ++i)
            if (shards[i].path == path) return int(i);
        Entry e{path, {}};
        e.fds.fill(-1);
        for (int k = 0; k < fds_per_shard; ++k) {
            int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
#ifdef F_NOCACHE
                fcntl(fd, F_NOCACHE, 1);
#endif
                e.fds[k] = fd;
            }
        }
        if (e.fds[0] < 0) return -1;
        shards.push_back(std::move(e));
        return int(shards.size() - 1);
    }
    static bool pread_full(int fd, char *buf, size_t len, size_t off) {
        size_t done = 0;
        while (done < len) {
            ssize_t n = pread(fd, buf + done, len - done, off_t(off + done));
            if (n > 0) {
                done += size_t(n);
            } else if (n == 0 || errno != EINTR) {
                return false;
            }
        }
        return true;
    }

    bool read(int shard, size_t offset, void *dst, size_t bytes) {
        if (bytes == 0) return true;
        if (shard < 0 || size_t(shard) >= shards.size()) return false;

        const auto &fds = shards[shard].fds;
        const int slot = int(rr.fetch_add(1, std::memory_order_relaxed) % fds_per_shard);
        const int fd = fds[slot] >= 0 ? fds[slot] : fds[0];
        auto *out = static_cast<char *>(dst);
        // Retain unaligned direct reads as an inactive alternative. Decode
        // uses system-page-aligned I/O, with a bounce buffer when required.
        constexpr bool direct_read = false;
        const bool decoded=direct_decode.load(std::memory_order_relaxed);
        const size_t alignment=decoded?size_t(getpagesize()):io_align;
        if (direct_read && decoded)
            return pread_full(fd, out, bytes, offset);
        const size_t off_rem = offset & (alignment - 1);

        // Fast direct zero-copy read when offset, length, and destination are already 4K-aligned.
        if (off_rem == 0 && (bytes & (alignment - 1)) == 0 &&
            (reinterpret_cast<uintptr_t>(out) & (alignment - 1)) == 0) {
            return pread_full(fd, out, bytes, offset);
        }

        // Single-expert and ColdSpan reads: persistent per-thread 4K-aligned scratch
        // guarantees 1 NVMe pread syscall under F_NOCACHE (3x lower IOPS than head/body/tail splitting).
        struct AlignedTlsBuf {
            char *ptr = nullptr;
            size_t cap = 0;
            ~AlignedTlsBuf() { std::free(ptr); }
            char *ensure(size_t need) {
                if (need <= cap) return ptr;
                size_t next_cap = std::max(need, std::max<size_t>(64 * io_align, cap * 2));
                next_cap = (next_cap + io_align - 1) & ~(io_align - 1);
                void * mem = nullptr;
                if (posix_memalign(&mem, std::max(size_t(getpagesize()),io_align), next_cap) != 0 || !mem) return nullptr;
                std::free(ptr);
                ptr = static_cast<char *>(mem);
                cap = next_cap;
                return ptr;
            }
        };
        thread_local AlignedTlsBuf tls;

        const size_t aligned_off = offset - off_rem;
        const size_t aligned_len = (off_rem + bytes + alignment - 1) & ~(alignment - 1);
        if (char * bounce = tls.ensure(aligned_len)) {
            if (pread_full(fd, bounce, aligned_len, aligned_off)) {
                std::memcpy(out, bounce + off_rem, bytes);
                return true;
            }
        }
        return pread_full(fd, out, bytes, offset);
    }
};

struct Matrix {
    Tensor *weight = nullptr, *resident = nullptr;
    Buffer mapped;
    const ggml_type_traits_cpu *traits = nullptr;
    ggml_from_float_t quantize = nullptr;
    int shard = -1;
    size_t file_offset = 0;
    bool plane_storage=false;
    int native_shard=-1;

    void bind(const Weights &m, ShardFiles &files, Tensor *w, ggml_context *c, int slots, bool plane_layout) {
        weight = w;
        resident = (c && slots) ? expert_planes::mark(ggml_new_tensor_3d(c, w->type, w->ne[0], w->ne[1], slots), plane_layout) : nullptr;
        traits = ggml_get_type_traits_cpu(w->type);
        if (!traits->vec_dot || !ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float)
            throw std::runtime_error("Unsupported CPU expert type " + std::string(ggml_type_name(w->type)));
        quantize = traits->vec_dot_type == GGML_TYPE_Q8_K
                       ? quantize_q8_k_exact
                       : ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float;
        auto src = m.tensor_source(*w);
        plane_storage=plane_layout;
        std::string path=src.path;
        if(plane_storage){
            if(w->ne[0]%256||w->ne[1]%64)throw std::runtime_error("Unsupported expert plane dimensions");
            struct stat st{};if(stat(src.path.c_str(),&st))throw std::runtime_error("Cannot stat expert source");
            path=expert_planes::cache_path(src.path).string();
            int fd=open(path.c_str(),O_RDONLY|O_CLOEXEC);expert_planes::CacheHeader got{},want=expert_planes::header(st);
            ssize_t n=fd>=0?pread(fd,&got,sizeof(got),0):-1;if(fd>=0)close(fd);
            if(n!=sizeof(got)||std::memcmp(&got,&want,sizeof(got)))throw std::runtime_error("Missing/stale expert plane cache: "+path);
        }
        shard = files.register_path(path);
        native_shard=plane_storage?files.register_path(src.path):shard;
        if(plane_storage&&shard<0)throw std::runtime_error("Cannot open expert plane cache: "+path);
        file_offset = src.offset;
    }
    void map_prefix(ggml_backend_t gpu) {
        size_t bytes = ggml_nbytes(resident);
        mapped.reset(
            ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(gpu), weight->data, bytes, bytes));
        if (!mapped || ggml_backend_tensor_alloc(mapped.get(), resident, weight->data) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Cannot map resident GGUF expert prefix into Metal");
        ggml_backend_buffer_set_usage(mapped.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    void read_expert(ShardFiles &files, int expert, void *dst, bool cpu_native=false) const {
        const size_t stride = weight->nb[2];
        if (!files.read(cpu_native?native_shard:shard, file_offset + size_t(expert) * stride, dst, stride)) {
            if(plane_storage&&!cpu_native)throw std::runtime_error("Failed reading expert plane cache");
            std::memcpy(dst, static_cast<const char *>(weight->data) + size_t(expert) * stride, stride);
        }
    }
    void load_slot(ShardFiles &files, int expert, int slot) {
        const size_t stride = weight->nb[2];
        char *dst = static_cast<char *>(resident->data) + size_t(slot) * stride;
        read_expert(files, expert, dst);
    }
    float dot_buf(const char *expert_base, int row, const void *input) const {
        float result;
        traits->vec_dot(int(weight->ne[0]), &result, 0, expert_base + size_t(row) * weight->nb[1], 0, input, 0, 1);
        return result;
    }
};

struct Transfer {
    int expert;
    int slot;
};

struct SlotOwner {
    int16_t layer = -1;
    int16_t expert = -1;
};

// Reserve CPU address space once; only the active prefix is a Metal resource.
// Growing the prefix preserves the pages instead of copying every cached expert.
struct PoolMapping {
    void *data = nullptr;
    size_t reserved = 0, active = 0;
    PoolMapping() = default;
    PoolMapping(const PoolMapping &) = delete;
    PoolMapping &operator=(const PoolMapping &) = delete;
    ~PoolMapping() {
        if (!data) return;
        mach_vm_deallocate(mach_task_self(), reinterpret_cast<mach_vm_address_t>(data), reserved);
    }
    static size_t aligned(size_t n) {
        const size_t page = size_t(getpagesize());
        return (n + page - 1) & ~(page - 1);
    }
    void reserve(size_t bytes) {
        reserved = aligned(bytes);
        mach_vm_address_t address = 0;
        if (mach_vm_allocate(mach_task_self(), &address, reserved, VM_FLAGS_ANYWHERE) != KERN_SUCCESS)
            throw std::bad_alloc();
        data = reinterpret_cast<void *>(address);
    }
    bool adopt(const void *source, size_t bytes, size_t capacity) {

        // Preserve the existing resident pages at a larger reserved address
        // range. Unlike resizing by memcpy, remap(copy=false) adds no physical
        // copy; the old Metal buffer may then release its original mapping.
        if (data || reinterpret_cast<uintptr_t>(source) % getpagesize()) return false;
        reserve(capacity);
        auto address = reinterpret_cast<mach_vm_address_t>(data);
        vm_prot_t current = VM_PROT_NONE, maximum = VM_PROT_NONE;
        const auto result = mach_vm_remap(mach_task_self(), &address, aligned(bytes), 0,
            VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(),
            reinterpret_cast<mach_vm_address_t>(source), false, &current, &maximum, VM_INHERIT_NONE);
        if (result != KERN_SUCCESS) {
            mach_vm_deallocate(mach_task_self(), reinterpret_cast<mach_vm_address_t>(data), reserved);
            data = nullptr; reserved = active = 0;
            return false;
        }
        active = aligned(bytes);
        return true;
    }
    Buffer view(ggml_backend_t gpu, Tensor *tensor) {

        const size_t bytes = aligned(ggml_nbytes(tensor));
        if (!data || bytes > reserved) throw std::runtime_error("Expert pool mapping capacity exceeded");
        if (bytes < active) {
            // Old Metal view has been released and all GPU work synchronized.
            // Replace unused pages with a fresh anonymous mapping: no deferred
            // reclaim or hidden resident tail outside the reported Metal budget.
            void *tail = static_cast<char *>(data) + bytes;
            auto address = reinterpret_cast<mach_vm_address_t>(tail);
            if (mach_vm_allocate(mach_task_self(), &address, active - bytes,
                                 VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE) != KERN_SUCCESS)
                throw std::runtime_error("Cannot release unused expert pool VM pages");
        }
        Buffer buffer(ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(gpu), data, bytes, bytes));
        if (!buffer || ggml_backend_tensor_alloc(buffer.get(), tensor, data) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("Cannot map active Metal expert pool");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        active = bytes;
        return buffer;
    }
};

struct SlotPool {
    std::unique_ptr<SlotRecycler> recycling;
    uint64_t recycle_serial=1;
    int slots_count = 0;
    int max_slots = 0;
    std::vector<int> member_layers;
    // Declared before buffers so mappings outlive all three Metal views.
    PoolMapping gate_mapping, up_mapping, down_mapping;
    Arena gate_arena, up_arena, down_arena;
    Buffer gate_buf, up_buf, down_buf;
    Tensor *gate_res = nullptr, *up_res = nullptr, *down_res = nullptr;
    std::vector<SlotOwner> owners;
};

static inline bool has_slot(const int *list, int n, int slot) {
    for (int i = 0; i < n; ++i)
        if (list[i] == slot) return true;
    return false;
}

struct ColdSpan {
    int first_expert;
    int first_slot;
    int count;
};

struct Layer {
    SlotPool *pool_ref = nullptr;
    int index = 0;
    int slots_count = 0;
    int owned_slots = 0;
    int dyn_ord = -1;
    int staging_slots = 0;
    bool dynamic_cache = false;
    bool supports_zero_spill = false;
    Arena arena_ctx;
    Buffer resident_buf;
    Matrix gate, up, down;
    Tensor *staging_gate = nullptr, *staging_up = nullptr, *staging_down = nullptr;
    std::vector<int> cold_rank;
    std::vector<ColdSpan> cold_spans;
    int *gpu_lookup = nullptr;
    std::vector<int> slots, lookup;
    std::vector<uint32_t> prefill_hits;
    std::vector<int> frequency, last_use, last_routed;
    std::vector<int> scratch_victims;
    std::vector<Transfer> demand_transfers, prefetch_transfers;
    int epoch = 0;
    std::mutex prefetch_mtx;
    std::condition_variable prefetch_cv;
    bool prefetch_busy = false;
    sm_expert_job job{};

    bool is_prefetch_busy() {
        std::lock_guard lock(prefetch_mtx);
        return prefetch_busy;
    }

    void wait_prefetch() {
        if (!dynamic_cache) return;
        std::unique_lock lock(prefetch_mtx);
        prefetch_cv.wait(lock, [this] { return !prefetch_busy; });
    }

    void sync_gpu_lookup() {
        if (!gpu_lookup) return;
        std::fill_n(gpu_lookup, 1024, -1);
        if (slots_count > 0)
            std::copy(lookup.begin(), lookup.end(), gpu_lookup);
    }

    void finish_prefetch_gpu_map() {
        wait_prefetch();
        if (!prefetch_transfers.empty()) {
            if (gpu_lookup) {
                for (const auto &tr : prefetch_transfers)
                    if (lookup[tr.expert] == tr.slot)
                        gpu_lookup[tr.expert] = tr.slot;
            }
            prefetch_transfers.clear();
        }
    }

    void finish_demand_gpu_map() {
        if (!demand_transfers.empty()) {
            if (gpu_lookup) {
                for (const auto &tr : demand_transfers)
                    if (lookup[tr.expert] == tr.slot)
                        gpu_lookup[tr.expert] = tr.slot;
            }
            demand_transfers.clear();
        }
    }

    void plan_cache(const int *ids, int map_rows, int credit_rows, int top, int total, bool predict,
                    int prefetch_limit, int cpu_cap, std::vector<Transfer> &transfers,
                    const int *pinned_list = nullptr, int n_pinned = 0) {
        transfers.clear();
        if (!dynamic_cache || map_rows <= 0 || !slots_count || slots_count >= total)
            return;

        int votes[1024]{};
        int credit[1024]{};
        int first[1024];
        const int count = map_rows * top;
        const int credit_count = std::min(map_rows, credit_rows) * top;
        std::fill_n(first, total, count);
        for (int j = 0; j < count; ++j) {
            const int e = ids[j];
            if (e < 0 || e >= total)
                throw std::runtime_error("Invalid Metal expert route: plan_cache layer=" + std::to_string(index) + " id=" + std::to_string(e) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(map_rows));
            if (votes[e] == 0) first[e] = j;
            ++votes[e];
            if (j < credit_count) ++credit[e];
        }

        if (!predict) {
            ++epoch;
            if (epoch > 1 && ((epoch - 1) & 7) == 0) {
                for (int e = 0; e < total; ++e)
                    frequency[e] >>= 1;
            }
        }

        const int cur_epoch = epoch + (predict ? 1 : 0);
        const bool protect_prev = predict && epoch > 0;

        int victims[1024];
        int num_victims = 0;
        int cold_victims = 0;
        for (int e = 0; e < total; ++e) {
            const int s = lookup[e];
            if (!votes[e] && s >= 0 && !has_slot(pinned_list, n_pinned, s) &&
                !(protect_prev && last_use[e] >= epoch)) {
                victims[num_victims++] = e;
                if (frequency[e] == 0 && last_use[e] == 0)
                    ++cold_victims;
            }
        }

        const int outlier_cap = map_rows <= 8 ? cpu_cap : 0;
        int skip_outliers = (cold_victims > 0 && !predict) ? 0 : outlier_cap;
        int seen_outliers = 0;

        int misses[1024];
        int num_misses = 0;
        for (int e = 0; e < total; ++e) {
            const int used = votes[e];
            if (!used || lookup[e] >= 0) continue;
            const bool recent = last_routed[e] > 0 && last_routed[e] == cur_epoch - 1;
            if (predict && cpu_cap == 0) {
                const int rank = first[e] % top;
                if (!(used >= 2 || rank < 3 || (recent && rank < 4)))
                    continue;
            }
            const bool high_rank_pred = predict && (first[e] % top) < 3;
            const bool candidate = skip_outliers > 0 && used == 1 && !recent && !high_rank_pred;
            if (candidate && seen_outliers < skip_outliers) {
                ++seen_outliers;
                continue;
            }
            misses[num_misses++] = e;
        }

        int loads = std::min(num_victims, predict ? std::min(num_misses, prefetch_limit) : num_misses);
        if (loads > 0) {
            std::partial_sort(misses, misses + loads, misses + num_misses, [&](int a, int b) {
                if (votes[a] != votes[b]) return votes[a] > votes[b];
                if (predict) {
                    const int ra = first[a] % top, rb = first[b] % top;
                    if (ra != rb) return ra < rb;
                }
                return first[a] < first[b];
            });
            std::partial_sort(victims, victims + loads, victims + num_victims, [&](int a, int b) {
                if (frequency[a] != frequency[b]) return frequency[a] < frequency[b];
                if (last_use[a] != last_use[b]) return last_use[a] < last_use[b];
                return lookup[a] < lookup[b];
            });

            transfers.reserve(loads);
            for (int k = 0; k < loads; ++k) {
                const int src = misses[k], old = victims[k], dst = lookup[old];
                lookup[old] = -1;
                if (gpu_lookup) gpu_lookup[old] = -1;
                lookup[src] = dst;
                slots[dst] = src;
                if (credit[src] > 0 || predict)
                    last_use[src] = epoch;
                transfers.push_back({src, dst});
            }
        }

        if (!predict) {
            for (int e = 0; e < total; ++e) {
                if (!credit[e]) continue;
                if (lookup[e] >= 0) {
                    frequency[e] += credit[e];
                    last_use[e] = epoch;
                }
                last_routed[e] = epoch;
            }
        }
    }
};

void require_gpu(Tensor *, int, int, void *) { GGML_ABORT("Expert dispatch requires Metal"); }

Tensor *dispatch(ggml_context *c, Layer &layer, qwenedge_metal_op op, ggml_type type, int width, int rows,
                 Tensor **sources, int count, int hidden, int top, int flag = 0) {
    auto *t = ggml_custom_4d(c, type, width, rows, 1, 1, sources, count, require_gpu, 1, nullptr);
    t->op_params[6] = op;
    t->op_params[7] = hidden;
    t->op_params[8] = top;
    t->op_params[9] = flag;
    auto *job = &layer.job;
    std::memcpy(t->op_params + 10, &job, sizeof(job));
    t->op_params[14] = QWENEDGE_METAL_TAG;
    return t;
}

class PrefetchWorker {
    ShardFiles &files;
    CpuPool io_pool;
    std::thread worker;
    std::mutex mtx;
    std::condition_variable cv;
    Layer *pending_layer = nullptr;
    std::atomic<bool> active{false};
    bool stopping = false;

    struct CopyCtx {
        ShardFiles &files;
        Layer &layer;
    };
    static void copy_matrix(void *opaque, size_t task) {
        auto &ctx = *static_cast<CopyCtx *>(opaque);
        auto &l = ctx.layer;
        const auto &tr = l.prefetch_transfers[task / 3];
        const int part = int(task % 3);
        Matrix *m = (part == 0) ? &l.gate : (part == 1) ? &l.up : &l.down;
        m->load_slot(ctx.files, tr.expert, tr.slot);
    }
    void loop() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::unique_lock lock(mtx);
        for (;;) {
            cv.wait(lock, [this] { return pending_layer != nullptr || stopping; });
            if (stopping && !pending_layer) return;
            Layer *l = pending_layer;
            pending_layer = nullptr;
            active.store(true, std::memory_order_relaxed);
            lock.unlock();

            CopyCtx ctx{files, *l};
            io_pool.run(l->prefetch_transfers.size() * 3, copy_matrix, &ctx);
            {
                std::lock_guard plock(l->prefetch_mtx);
                if (l->gpu_lookup) {
                    std::atomic_thread_fence(std::memory_order_release);
                    for (const auto &tr : l->prefetch_transfers)
                        l->gpu_lookup[tr.expert] = tr.slot;
                    std::atomic_thread_fence(std::memory_order_release);
                }
                l->prefetch_busy = false;
            }
            l->prefetch_cv.notify_all();
            lock.lock();
            active.store(false, std::memory_order_relaxed);
        }
    }

  public:
    explicit PrefetchWorker(ShardFiles &f) : files(f), io_pool(6, 0) {
        // The loop locks mtx and reads the queue flags. Start it only after
        // every member has been initialized (worker is declared before mtx).
        worker = std::thread([this] { loop(); });
    }
    ~PrefetchWorker() {
        {
            std::lock_guard lock(mtx);
            stopping = true;
        }
        cv.notify_one();
        if (worker.joinable()) worker.join();
    }
    bool is_idle() {
        if (active.load(std::memory_order_relaxed)) return false;
        std::lock_guard lock(mtx);
        return pending_layer == nullptr && !active.load(std::memory_order_relaxed);
    }
    void submit(Layer &l) {
        if (l.prefetch_transfers.empty()) return;
        {
            std::unique_lock lock(mtx);
            if (pending_layer) {
                // Wait if an earlier prefetch has not yet been picked up.
                Layer *prev = pending_layer;
                lock.unlock();
                prev->wait_prefetch();
                lock.lock();
            }
            {
                std::lock_guard plock(l.prefetch_mtx);
                l.prefetch_busy = true;
            }
            pending_layer = &l;
        }
        cv.notify_one();
    }
};

using ExpertMatrices = std::array<Tensor *, 3>;

size_t aligned_bytes(size_t n, size_t alignment) {
    return (n + alignment - 1) / alignment * alignment;
}

// Use the same tensor and backend alignment rules when pricing and binding a bank.
struct BankLayout {
    int slots;
    std::array<size_t, 3> offsets{};
    size_t bytes = 0;
    BankLayout(ggml_backend_buffer_type_t buft, const ExpertMatrices &weights, int count, bool pad = true) {
        constexpr int slot_alignment = 32; // grouped Metal matmul layout
        slots = pad ? std::min<int>(weights.front()->ne[2], aligned_bytes(count, slot_alignment)) : count;
        auto align = ggml_backend_buft_get_alignment(buft);
        if (pad) align = std::max<size_t>(256, align);
        for (size_t i = 0; i < weights.size(); ++i) {
            offsets[i] = bytes;
            auto t = *weights[i];
            t.ne[2] = slots;
            t.nb[3] = t.nb[2] * slots;
            bytes += aligned_bytes(ggml_backend_buft_get_alloc_size(buft, &t), align);
        }
    }
};

struct MetalSlotLayout {
    std::vector<int> slots;
    std::vector<std::vector<int>> pools;
    ExpertAllocation bytes;
};

MetalSlotLayout slot_layout(const std::vector<ExpertMatrices> &weights, int cap, int pin_layers,
                           bool movable, bool staging, ggml_backend_buffer_type_t buft, size_t page) {
    const int n_layers = int(weights.size()), total = int(weights.front().front()->ne[2]);
    const bool use_pools = !movable && pin_layers >= 0 && cap > 0 && cap < total;
    MetalSlotLayout layout;
    auto &init_slots = layout.slots;
    init_slots.assign(n_layers, cap);
    std::fill_n(init_slots.begin(), std::max(pin_layers, 0), total);

    std::array<size_t, 2> banks{};
    size_t ordinal = 0;
    int pool_slots = 0;
    for (int i = 0; i < n_layers; ++i) {
        const int slots = init_slots[i];
        if (staging && slots < total) {
            auto &bank = banks[ordinal++ % banks.size()];
            // A pooled layer may lend up to 48 of its slots during decode.
            // Price that cold set too: a subsequent prefill must not lose its
            // staged path merely because the same pool has different owners.
            const int guaranteed = use_pools ? std::min(slots, std::max(64, slots - 48)) : slots;
            bank = std::max(bank, BankLayout(buft, weights[i], total - guaranteed).bytes);
        }
        if (!slots) continue;
        if (use_pools && slots < total) {
            // Shader slot indices and the shared pool scheduling group bound each matrix.
            constexpr int max_pool_slots = 1024, group_layers = 4;
            const bool compatible = !layout.pools.empty() && layout.pools.back().back() == i - 1 &&
                layout.pools.back().front() / group_layers == i / group_layers &&
                pool_slots + slots <= max_pool_slots &&
                std::equal(weights[i].begin(), weights[i].end(), weights[i - 1].begin(),
                           [](auto *w, auto *prev) { return w->type == prev->type && w->nb[2] == prev->nb[2]; });
            if (!compatible) {
                layout.pools.emplace_back();
                pool_slots = 0;
            }
            layout.pools.back().push_back(i);
            pool_slots += slots;
        } else if (!movable && cap == total) {
            for (auto *w : weights[i]) {
                const size_t offset = reinterpret_cast<uintptr_t>(w->data) % page;
                layout.bytes.resident += aligned_bytes(offset + ggml_nbytes(w), page);
            }
        } else {
            layout.bytes.resident += aligned_bytes(BankLayout(buft, weights[i], slots, false).bytes, page);
        }
    }
    for (const auto &group : layout.pools) {
        int slots = 0;
        for (int i : group) slots += init_slots[i];
        for (auto *w : weights[group.front()])
            layout.bytes.resident += aligned_bytes(size_t(slots) * w->nb[2], page);
    }
    for (auto bytes : banks) layout.bytes.staging += aligned_bytes(bytes, page);
    return layout;
}

size_t metal_available(ggml_backend_t gpu, size_t page) {
    size_t available = 0, total = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(gpu), &available, &total);
    const size_t host_available = metal_host_reclaimable_bytes(page);
    if (host_available != SIZE_MAX) {
        ggml_log_callback log;
        void *user;
        ggml_log_get(&log, &user);
        if (log) {
            char line[224];
            std::snprintf(line, sizeof(line),
                          "Metal memory working_set=%zu device_available=%zu host_reclaimable=%zu (bytes)\n",
                          total, available, host_available);
            log(GGML_LOG_LEVEL_INFO, line, user);
        }
        available = std::min(available, host_available);
    }
    return available;
}

class MetalExperts final : public Experts {
    int hidden, inner, top, total, cap;
    int pin_layers, prefetch_budget, cpu_cap, cpu_threads;
    int workspace_rows = 0;
    int base_cap = 0;
    bool manual_slots = false, seed_decode_chunk = false;
    bool plane_layout = false, host_miss_grid = false;
    size_t prefill_graph_bytes = size_t{640} << 20;
    size_t decode_graph_bytes = size_t{640} << 20;
    size_t startup_proven_limit = 0;
    int warm_layer_cursor = 0;
    bool pool_resize_failed = false;
    ExpertBudget saved_budget{};
    ggml_backend_t saved_gpu = nullptr;
    ShardFiles shard_files;
    std::unique_ptr<void, decltype(&sm_storage_free)> storage{nullptr, sm_storage_free};
    CpuPool pool;
    std::unique_ptr<PrefetchWorker> prefetcher;
    std::vector<std::unique_ptr<Layer>> layers;
    std::vector<std::unique_ptr<SlotPool>> slot_pools;
    uint64_t cpu_jobs = 0, gpu_jobs = 0;
    std::exception_ptr failure;

    struct AsyncPleCtx {
        const Weights *model = nullptr;
        const Tensor *table = nullptr;
        void *dst = nullptr;
        const int *rows = nullptr;
        size_t count = 0;
        void *storage = nullptr;
        uint64_t sequence = 0;
    };
    struct AsyncPleWarmCtx {
        const Weights *model = nullptr;
        const Tensor *table = nullptr;
        const int *rows = nullptr;
        size_t count = 0;
    };
    dispatch_queue_t ple_queue = nullptr;
    dispatch_group_t ple_group = nullptr;
    std::vector<int> async_ple_rows, async_warm_rows;
    AsyncPleCtx async_ple_ctx{};
    AsyncPleWarmCtx async_warm_ctx{};
    mutable std::atomic<bool> async_ple_pending{false};
    mutable std::atomic<bool> async_warm_pending{false};

    static void run_async_ple(void *opaque) {
        const auto &ctx = *static_cast<const AsyncPleCtx *>(opaque);

        std::span<const int> rspan(ctx.rows, ctx.count);
        if (!ctx.model->gather_ple_rows(*ctx.table, rspan, ctx.dst)) {
            const auto *base = static_cast<const char *>(ctx.table->data);
            auto *out = static_cast<char *>(ctx.dst);
            const size_t stride = ctx.table->nb[1];
            for (size_t j = 0; j < ctx.count; ++j)
                std::memcpy(out + j * stride, base + size_t(rspan[j]) * stride, stride);
        }
        sm_storage_signal_ple(ctx.storage, ctx.sequence);
    }
    static void run_async_ple_warm(void *opaque) {
        const auto &ctx = *static_cast<const AsyncPleWarmCtx *>(opaque);
        ctx.model->advise_ple_uncached(*ctx.table, {ctx.rows, ctx.count});
    }
    void wait_async_ple() const {
        const bool p1 = async_ple_pending.exchange(false, std::memory_order_acq_rel);
        const bool p2 = async_warm_pending.exchange(false, std::memory_order_acq_rel);
        if (p1 || p2)
            dispatch_group_wait(ple_group, DISPATCH_TIME_FOREVER);
    }

    std::thread coordinator;
    mutable std::mutex coord_mtx;
    mutable std::condition_variable coord_cv;
    volatile bool round_active = false;
    bool stopping = false;

    // Multi-bank (2 or opportunistic 3-bank) GPU cold-expert prefill staging (zero CPU vec_dot fallback)
    static constexpr int kDualMinChunkRows = metal_min_staged_rows;
    static constexpr int kStagingBanks = 2;
    size_t staging_limit = SIZE_MAX;
    struct StageReq {
        int dyn_ord;
        uint64_t gen;
    };
    Arena staging_arena;
    Buffer staging_buf[kStagingBanks];
    std::vector<int> dual_dyn_layers;
    bool dual_allocated = false;
    bool dual_chunk_active = false;
    uint64_t dual_chunk_gen = 0;
    int last_stage_ord = -1, stage_repeat = 0, group_chunks = 1;
    std::thread stage_thread;
    mutable std::mutex stage_mtx;
    std::condition_variable stage_cv;
    std::condition_variable stage_done_cv;
    std::deque<StageReq> stage_queue;
    bool stage_busy = false;
    bool stage_stopping = false;
    int bank_ready_ord[kStagingBanks]{-1, -1};
    uint64_t bank_ready_gen[kStagingBanks]{0, 0};
    std::exception_ptr stage_failure;

    // In grouped SSD prefill the final chunk still reads both banks of
    // weights (resident and staged). Record the suffix here and promote
    // only when the *next* layer allows reuse of this staging bank.
    static constexpr int kSeedExperts = 256, kSeedRows = 256;
    struct PendingSeed {
        Layer *layer = nullptr;
        std::array<uint32_t, kSeedExperts> hits{};
    };
    PendingSeed pending_seed[kStagingBanks];

    void finish_seed(int bank) {
        auto &pending = pending_seed[bank];
        if (!pending.layer) return;
        auto &l = *pending.layer;
        const auto &hits = pending.hits;
        int hot[kSeedExperts], cold[kSeedExperts], nh = 0, nc = 0;
        for (int e = 0; e < kSeedExperts; ++e) {
            if (l.lookup[e] >= 0) hot[nh++] = e;
            else if (hits[e] && l.cold_rank[e] >= 0) cold[nc++] = e;
        }
        auto higher = [&](int a, int b) {
            return hits[a] != hits[b] ? hits[a] > hits[b] : a < b;
        };
        std::sort(hot, hot + nh, [&](int a, int b) { return higher(b, a); });
        std::sort(cold, cold + nc, higher);
        int count = 0;
        while (count < std::min(nc, nh) && hits[cold[count]] > hits[hot[count]]) ++count;
        if (count) {
            // The pool is shared across layers. Replace only this layer's
            // own slots. Leave the lookup unchanged until all three matrices
            // of every selected expert are ready.
            struct Batch {
                Layer &layer;
                const int *hot, *cold;
                Tensor *dst[3], *src[3];
            } batch{l, hot, cold, {l.gate.resident, l.up.resident, l.down.resident},
                    {l.staging_gate, l.staging_up, l.staging_down}};
            pool.run(size_t(count) * 3, [](void *raw, size_t task) {
                const auto &b = *static_cast<Batch *>(raw);
                const int dest = b.layer.lookup[b.hot[task / 3]];
                const int source = b.layer.cold_rank[b.cold[task / 3]];
                auto *dst = b.dst[task % 3], *src = b.src[task % 3];
                std::memcpy(static_cast<char *>(dst->data) + dst->nb[2] * dest,
                            static_cast<const char *>(src->data) + src->nb[2] * source, dst->nb[2]);
            }, &batch);
            for (int i = 0; i < count; ++i) {
                const int slot = l.lookup[hot[i]];
                l.lookup[hot[i]] = -1;
                l.lookup[cold[i]] = slot;
                l.pool_ref->owners[slot] = {int16_t(l.index), int16_t(cold[i])};
            }
        }
        pending.layer = nullptr;
    }

    struct ColdSpanLoadCtx {
        MetalExperts &self;
        Layer &layer;
    };
    static void load_cold_span_task(void *opaque, size_t task) {
        auto &ctx = *static_cast<ColdSpanLoadCtx *>(opaque);
        auto &self = ctx.self;
        auto &l = ctx.layer;
        const auto &sp = l.cold_spans[task / 3];
        const int part = int(task % 3);
        const Matrix &mat = (part == 0) ? l.gate : (part == 1) ? l.up : l.down;
        Tensor *st = (part == 0) ? l.staging_gate : (part == 1) ? l.staging_up : l.staging_down;
        const size_t stride = mat.weight->nb[2];
        const size_t bytes = size_t(sp.count) * stride;
        char *dst = static_cast<char *>(st->data) + size_t(sp.first_slot) * stride;
        if (!self.shard_files.read(mat.shard, mat.file_offset + size_t(sp.first_expert) * stride, dst, bytes)) {
            if(mat.plane_storage)throw std::runtime_error("Failed reading cold expert plane span");
            std::memcpy(dst, static_cast<const char *>(mat.weight->data) + size_t(sp.first_expert) * stride, bytes);
        }
    }
    void enqueue_stage_load(int dyn_ord, uint64_t gen) {
        if (dyn_ord < 0 || dyn_ord >= int(dual_dyn_layers.size()))
            return;
        {
            std::lock_guard lk(stage_mtx);
            stage_queue.push_back({dyn_ord, gen});
        }
        stage_cv.notify_one();
    }
    void wait_stage_idle() {
        std::unique_lock lk(stage_mtx);
        stage_done_cv.wait(lk, [this] { return stage_queue.empty() && !stage_busy; });
        lk.unlock();
        // The last banks have no subsequent load. The completed graph has
        // released them by now. Drain before freeing storage or a short tail.
        for (int b = 0; b < kStagingBanks; ++b) finish_seed(b);
    }
    void stage_loop() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::unique_lock lk(stage_mtx);
        for (;;) {
            stage_cv.wait(lk, [this] { return !stage_queue.empty() || stage_stopping; });
            if (stage_stopping && stage_queue.empty())
                return;
            StageReq req = stage_queue.front();
            stage_queue.pop_front();
            stage_busy = true;
            lk.unlock();

            try {
                Layer &l = *layers[dual_dyn_layers[req.dyn_ord]];
                finish_seed(req.dyn_ord % kStagingBanks);
                if (!l.cold_spans.empty()) {
                    ColdSpanLoadCtx cctx{*this, l};
                    pool.run(l.cold_spans.size() * 3, load_cold_span_task, &cctx);
                }
            } catch (...) {
                std::lock_guard el(stage_mtx);
                if (!stage_failure) stage_failure = std::current_exception();
            }

            lk.lock();
            const int bank = req.dyn_ord % kStagingBanks;
            bank_ready_ord[bank] = req.dyn_ord;
            bank_ready_gen[bank] = req.gen;
            stage_busy = false;
            stage_done_cv.notify_all();
        }
    }

    // CPU cold outlier workspace
    static constexpr int max_scratch_experts = 16;
    size_t gate_expert_bytes = 0, up_expert_bytes = 0, down_expert_bytes = 0, total_expert_bytes = 0;
    size_t x_stride = 0, mid_stride = 0;
    std::vector<char> expert_scratch;
    std::vector<char> cpu_x, cpu_qmid;
    std::vector<float> cpu_mid, cpu_partial;
    std::vector<int> cold_jobs, expert_group_map;

    struct ColdGroup {
        int expert;
        int first_idx;
        int count;
    };
    std::vector<ColdGroup> groups;
    std::vector<int> group_jobs;

    static size_t storage_bytes_for(int rows, int hidden, int top) {
        const size_t slot_floats = size_t(rows) * (2 * size_t(hidden) + 3 * size_t(top)) + 16;
        const size_t slot_bytes = (slot_floats * sizeof(float) + 255) & ~size_t(255);
        const size_t num_slots = (slot_bytes * 4 > (size_t(32) << 20)) ? 2 : 4;
        return slot_bytes * num_slots;
    }

    char *scratch_gate(int slot) { return expert_scratch.data() + size_t(slot) * total_expert_bytes; }
    char *scratch_up(int slot) { return scratch_gate(slot) + gate_expert_bytes; }
    char *scratch_down(int slot) { return scratch_up(slot) + up_expert_bytes; }

    struct DemandLoadCtx {
        ShardFiles &files;
        Layer &layer;
    };
    static void load_demand_matrix(void *opaque, size_t task) {
        auto &ctx = *static_cast<DemandLoadCtx *>(opaque);
        auto &l = ctx.layer;
        const auto &tr = l.demand_transfers[task / 3];
        const int part = int(task % 3);
        Matrix *m = (part == 0) ? &l.gate : (part == 1) ? &l.up : &l.down;
        m->load_slot(ctx.files, tr.expert, tr.slot);
    }

    struct ScratchLoadCtx {
        MetalExperts &self;
        Layer &layer;
        int group_offset;
    };
    static void load_scratch_matrix(void *opaque, size_t task) {
        auto &ctx = *static_cast<ScratchLoadCtx *>(opaque);
        auto &self = ctx.self;
        auto &l = ctx.layer;
        const int local = int(task / 3);
        const int expert = self.groups[ctx.group_offset + local].expert;
        const int part = int(task % 3);
        char *dst = (part == 0) ? self.scratch_gate(local)
                  : (part == 1) ? self.scratch_up(local)
                                : self.scratch_down(local);
        Matrix *m = (part == 0) ? &l.gate : (part == 1) ? &l.up : &l.down;
        m->read_expert(self.shard_files, expert, dst, true);
    }

    struct TileWorkCtx {
        MetalExperts &self;
        Layer &layer;
        const float *weights;
        int group_offset;
        int group_count;
        int tiles;
        bool down_phase;
    };
    static void compute_tile(void *opaque, size_t index) {
        auto &ctx = *static_cast<TileWorkCtx *>(opaque);
        auto &self = ctx.self;
        auto &l = ctx.layer;
        const int local = int(index / ctx.tiles);
        const int tile = int(index % ctx.tiles);
        const auto &grp = self.groups[ctx.group_offset + local];

        if (!ctx.down_phase) {
            const auto qtype = l.down.traits->vec_dot_type;
            const int block = int(ggml_blck_size(qtype));
            const int blocks = self.inner / block;
            const int begin = (blocks * tile / ctx.tiles) * block;
            const int end = (blocks * (tile + 1) / ctx.tiles) * block;
            if (begin >= end) return;
            const char *g_base = self.scratch_gate(local);
            const char *u_base = self.scratch_up(local);
            for (int r = begin; r < end; ++r) {
                for (int t = 0; t < grp.count; ++t) {
                    const int job = self.group_jobs[grp.first_idx + t];
                    const void *x = self.cpu_x.data() + size_t(job / self.top) * self.x_stride;
                    const float gv = l.gate.dot_buf(g_base, r, x);
                    const float uv = l.up.dot_buf(u_base, r, x);
                    self.cpu_mid[size_t(job) * self.inner + r] = (gv / (1.f + std::exp(-gv))) * uv;
                }
            }
            for (int t = 0; t < grp.count; ++t) {
                const int job = self.group_jobs[grp.first_idx + t];
                char *qdst = self.cpu_qmid.data() + size_t(job) * self.mid_stride + ggml_row_size(qtype, begin);
                l.down.quantize(self.cpu_mid.data() + size_t(job) * self.inner + begin, qdst, end - begin);
            }
            return;
        }

        const int begin = self.hidden * tile / ctx.tiles;
        const int end = self.hidden * (tile + 1) / ctx.tiles;
        if (begin >= end) return;
        const char *d_base = self.scratch_down(local);
        for (int r = begin; r < end; ++r) {
            for (int t = 0; t < grp.count; ++t) {
                const int job = self.group_jobs[grp.first_idx + t];
                const void *qm = self.cpu_qmid.data() + size_t(job) * self.mid_stride;
                const float w = ctx.weights[job];
                self.cpu_partial[size_t(job) * self.hidden + r] = l.down.dot_buf(d_base, r, qm) * w;
            }
        }
    }

    struct QuantRowsCtx {
        MetalExperts &self;
        Layer &layer;
        const float *x;
        const int *row_list;
    };
    static void quantize_input_row(void *opaque, size_t idx) {
        auto &ctx = *static_cast<QuantRowsCtx *>(opaque);
        const int r = ctx.row_list[idx];
        ctx.layer.gate.quantize(ctx.x + size_t(r) * ctx.self.hidden,
                                ctx.self.cpu_x.data() + size_t(r) * ctx.self.x_stride,
                                ctx.self.hidden);
    }

    struct DeferredStats {
        int count = 0;
        int experts[64];
        int credits[64];
    };

    void apply_deferred_stats(Layer &l, const DeferredStats &ds) {
        for (int i = 0; i < ds.count; ++i) {
            const int e = ds.experts[i];
            if (l.lookup[e] >= 0) {
                l.frequency[e] += ds.credits[i];
                l.last_use[e] = l.epoch;
            }
            l.last_routed[e] = l.epoch;
        }
    }

    void plan_layer_cache(Layer &l, const int *ids, int map_rows, int credit_rows, bool predict,
                          int prefetch_limit, std::vector<Transfer> &transfers,
                          const int *pinned_list = nullptr, int n_pinned = 0, int forbid_layer = -1,
                          DeferredStats *deferred = nullptr) {

        if (!l.pool_ref) {
            l.plan_cache(ids, map_rows, credit_rows, top, total, predict, prefetch_limit, cpu_cap,
                         transfers, pinned_list, n_pinned);
            return;
        }
        transfers.clear();
        if (deferred) deferred->count = 0;
        if (!l.dynamic_cache || map_rows <= 0)
            return;
        SlotPool &sp = *l.pool_ref;

        int votes[1024]{};
        int credit[1024]{};
        int first[1024];
        int touched[1024];
        int n_touched = 0;
        int raw_misses = 0;
        const int count = map_rows * top;
        const int credit_count = std::min(map_rows, credit_rows) * top;
        for (int j = 0; j < count; ++j) {
            const int e = ids[j];
            if (e < 0 || e >= total)
                throw std::runtime_error("Invalid Metal expert route: pool_plan layer=" + std::to_string(l.index) + " id=" + std::to_string(e) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(map_rows));
            if (votes[e] == 0) {
                first[e] = j;
                touched[n_touched++] = e;
                if (l.lookup[e] < 0)
                    ++raw_misses;
            }
            ++votes[e];
            // Weight row 0 (verified anchor) strongly; avoid giving sticky LFU immunity to
            // single-vote misses appearing only on unverified tail draft rows (r >= 2).
            if (j < credit_count) {
                if (j < top) credit[e] += 2;
                else if (j < 2 * top || l.lookup[e] >= 0) ++credit[e];
            }
        }
        for (int ti = 0; ti < n_touched; ++ti) {
            const int e = touched[ti];
            if (votes[e] >= 2 && credit[e] == 0 && first[e] < credit_count)
                credit[e] = votes[e];
        }
        std::sort(touched, touched + n_touched);

        if (!predict) {
            ++l.epoch;
            if (l.epoch > 1 && ((l.epoch - 1) & 7) == 0) {
                for (int e = 0; e < total; ++e)
                    l.frequency[e] >>= 1;
            }
        }

        auto record_stats = [&]() {
            if (predict) return;
            if (deferred && n_touched <= 64) {
                int out_n = 0;
                for (int ti = 0; ti < n_touched; ++ti) {
                    const int e = touched[ti];
                    if (!credit[e]) continue;
                    deferred->experts[out_n] = e;
                    deferred->credits[out_n] = credit[e];
                    ++out_n;
                }
                deferred->count = out_n;
                return;
            }
            for (int ti = 0; ti < n_touched; ++ti) {
                const int e = touched[ti];
                if (!credit[e]) continue;
                if (l.lookup[e] >= 0) {
                    l.frequency[e] += credit[e];
                    l.last_use[e] = l.epoch;
                }
                l.last_routed[e] = l.epoch;
            }
        };

        if (sp.recycling && map_rows<=8 && cpu_cap==0) {
            auto &arc=*sp.recycling;
            const uint64_t serial=++sp.recycle_serial;
            // Touch all hits first: no demand in this batch may evict a row
            // that another route of the same GPU dispatch is still reading.
            for(int ti=0;ti<n_touched;++ti){const int e=touched[ti];const int slot=l.lookup[e];
                if(slot>=0){
                    const auto tracked=arc.find((uint64_t(l.index)<<32)|uint32_t(e));
                    if(!tracked || *tracked!=uint32_t(slot))throw std::runtime_error("Expert ARC mapping mismatch: layer="+
                        std::to_string(l.index)+" expert="+std::to_string(e)+" actual="+std::to_string(slot)+
                        " tracked="+std::to_string(tracked?int(*tracked):-1)+" predict="+std::to_string(predict));
                    arc.touch(slot,serial,predict);
                }
            }
            for(int p=0;p<n_pinned;++p)if(pinned_list[p]>=0)arc.touch(pinned_list[p],serial,true);
            // Prefetch readers can still be writing slots of another member
            // of this pool. Protect their entire pending transfer lists.
            for(int li:sp.member_layers)for(const auto&tr:layers[li]->prefetch_transfers)
                arc.touch(tr.slot,serial,true);
            std::vector<int> missing;
            for(int ti=0;ti<n_touched;++ti){const int e=touched[ti];if(l.lookup[e]>=0)continue;
                const int rank=first[e]%top;
                const bool recent=l.last_routed[e]>0 && l.last_routed[e]==l.epoch;
                if(predict && !(votes[e]>=2 || rank<3 || (recent&&rank<4)))continue;
                missing.push_back(e);
            }
            if(predict){
                std::sort(missing.begin(),missing.end(),[&](int a,int b){
                    if(votes[a]!=votes[b])return votes[a]>votes[b];
                    if(first[a]%top!=first[b]%top)return first[a]%top<first[b]%top;
                    return first[a]<first[b];});
                missing.resize(std::min(missing.size(),size_t(std::max(0,prefetch_limit))));
            }
            for(int e:missing){
                // Preserve the cold staging allocation contract on a later
                // Prefill. These pins change no recency/frequency ordering.
                for(int slot=0;slot<sp.slots_count;++slot){const auto owner=sp.owners[slot];if(owner.layer<0)continue;
                    const auto&ol=*layers[owner.layer];
                    const bool floor=owner.layer!=l.index && ol.owned_slots<=std::max(64,ol.slots_count-48);
                    const bool previous=predict && owner.layer==l.index && l.epoch>0 && ol.last_use[owner.expert]>=l.epoch;
                    if(floor || owner.layer==forbid_layer || previous)arc.touch(slot,serial,true);
                }
                // A one-layer pool can have every slot protected by its
                // previous routes. Speculative prefetch may simply skip it.
                bool available=false;
                for(int slot=0;slot<sp.slots_count;++slot)
                    available|=sp.owners[slot].layer<0 || !arc.pinned(slot,serial);
                if(!available && predict)break;
                const int dst=int(arc.claim((uint64_t(l.index)<<32)|uint32_t(e),serial,predict));
                const auto old=sp.owners[dst];
                if(old.layer>=0){auto&ol=*layers[old.layer];ol.lookup[old.expert]=-1;
                    if(ol.gpu_lookup)ol.gpu_lookup[old.expert]=-1;--ol.owned_slots;}
                sp.owners[dst]={int16_t(l.index),int16_t(e)};l.lookup[e]=dst;++l.owned_slots;
                if(credit[e]>0 || predict)l.last_use[e]=l.epoch;
                transfers.push_back({e,dst});
            }
            record_stats();
            return;
        }

        // Fast path: 100% L1 cache hit! Skip scanning sp.owners completely!
        if (raw_misses == 0) {
            record_stats();
            return;
        }

        const int cur_epoch = l.epoch + (predict ? 1 : 0);
        const bool protect_prev = predict && l.epoch > 0;
        const bool allow_cross = (map_rows <= 8);

        l.scratch_victims.clear();
        int cold_victims = 0;
        int free_claimed = 0;
        for (int s = 0; s < sp.slots_count; ++s) {
            if (has_slot(pinned_list, n_pinned, s))
                continue;
            const SlotOwner ow = sp.owners[s];
            if (ow.layer < 0) {
                if (!allow_cross && l.owned_slots + free_claimed >= l.slots_count)
                    continue;
                ++free_claimed;
                l.scratch_victims.push_back(s);
                ++cold_victims;
                continue;
            }
            if (ow.layer == l.index) {
                const int e = ow.expert;
                if (!votes[e] && !(protect_prev && l.last_use[e] >= l.epoch)) {
                    l.scratch_victims.push_back(s);
                    if (l.frequency[e] == 0 && l.last_use[e] == 0)
                        ++cold_victims;
                }
                continue;
            }
            if (!allow_cross || ow.layer == forbid_layer)
                continue;
            const Layer &other = *layers[ow.layer];
            const int min_floor = std::max(64, other.slots_count - 48);
            if (other.owned_slots <= min_floor)
                continue;
            const int e = ow.expert;
            if (other.frequency[e] >= 2 || (other.last_use[e] > 0 && (other.epoch - other.last_use[e]) < 8))
                continue;
            if (predict && (other.frequency[e] > 0 || other.last_use[e] > 0))
                continue;
            l.scratch_victims.push_back(s);
            if (other.frequency[e] == 0 && other.last_use[e] == 0)
                ++cold_victims;
        }

        const int outlier_cap = map_rows <= 8 ? cpu_cap : 0;
        const int skip_outliers = (cold_victims > 0 && !predict) ? 0 : outlier_cap;
        int seen_outliers = 0;

        int misses[1024];
        int num_misses = 0;
        for (int ti = 0; ti < n_touched; ++ti) {
            const int e = touched[ti];
            const int used = votes[e];
            if (!used || l.lookup[e] >= 0) continue;
            const bool recent = l.last_routed[e] > 0 && l.last_routed[e] == cur_epoch - 1;
            if (predict && cpu_cap == 0) {
                const int rank = first[e] % top;
                if (!(used >= 2 || rank < 3 || (recent && rank < 4)))
                    continue;
            }
            const bool high_rank_pred = predict && (first[e] % top) < 3;
            const bool candidate = skip_outliers > 0 && used == 1 && !recent && !high_rank_pred;
            if (candidate && seen_outliers < skip_outliers) {
                ++seen_outliers;
                continue;
            }
            misses[num_misses++] = e;
        }

        const int num_victims = int(l.scratch_victims.size());
        const int loads = std::min(num_victims, predict ? std::min(num_misses, prefetch_limit) : num_misses);
        if (loads > 0) {
            std::partial_sort(misses, misses + loads, misses + num_misses, [&](int a, int b) {
                if (votes[a] != votes[b]) return votes[a] > votes[b];
                if (predict) {
                    const int ra = first[a] % top, rb = first[b] % top;
                    if (ra != rb) return ra < rb;
                }
                return first[a] < first[b];
            });
            auto slot_rank = [&](int s, int &freq, int &age) {
                const SlotOwner ow = sp.owners[s];
                if (ow.layer < 0) {
                    freq = -1;
                    age = INT_MAX;
                    return;
                }
                const Layer &ol = *layers[ow.layer];
                freq = ol.frequency[ow.expert];
                age = ol.last_use[ow.expert] == 0 ? (INT_MAX / 2) : (ol.epoch - ol.last_use[ow.expert]);
            };
            std::partial_sort(l.scratch_victims.begin(), l.scratch_victims.begin() + loads,
                              l.scratch_victims.end(), [&](int sa, int sb) {
                                  int fa, aa, fb, ab;
                                  slot_rank(sa, fa, aa);
                                  slot_rank(sb, fb, ab);
                                  if (fa != fb) return fa < fb;
                                  if (aa != ab) return aa > ab;
                                  return sa < sb;
                              });

            transfers.reserve(loads);
            for (int k = 0; k < loads; ++k) {
                const int src = misses[k];
                const int dst = l.scratch_victims[k];
                const SlotOwner old = sp.owners[dst];
                if (old.layer >= 0) {
                    auto &ol = *layers[old.layer];
                    ol.lookup[old.expert] = -1;
                    if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
                    --ol.owned_slots;
                }
                sp.owners[dst] = {int16_t(l.index), int16_t(src)};
                l.lookup[src] = dst;
                ++l.owned_slots;
                if (credit[src] > 0 || predict)
                    l.last_use[src] = l.epoch;
                transfers.push_back({src, dst});
            }
        }

        record_stats();
    }

    Layer *plan_next_prefetch(Layer &l, const int *pred_ids, int live, int max_loads = 2) {
        if (!prefetcher || live <= 0 || max_loads <= 0 || l.index + 1 >= int(layers.size())) return nullptr;

        Layer &next = *layers[l.index + 1];
        if (!next.dynamic_cache || prefetch_budget <= 0) return nullptr;
        next.finish_prefetch_gpu_map();
        const int eff_limit = std::min(prefetch_budget, max_loads);
        plan_layer_cache(next, pred_ids, live, live, /*predict=*/true, eff_limit,
                         next.prefetch_transfers, nullptr, 0, /*forbid_layer=*/l.index);
        return next.prefetch_transfers.empty() ? nullptr : &next;
    }

    void trigger_next_prefetch(Layer &l, const int *pred_ids, int live, int max_loads = 2) {
        if (Layer *next = plan_next_prefetch(l, pred_ids, live, max_loads))
            prefetcher->submit(*next);
    }

    static void pack_dedup_job(int &num_unique, int *unique_slots, uint32_t *unique_masks,
                               int slot, int r, int k, int rows) {
        // Eight-row jobs retain the four-token register footprint. The key
        // packs an expert slot and a group of four tokens; each expert's
        // weights are read at most once per group, not once per token.
        if (rows > 4) slot = 2 * slot + r / 4;
        r %= 4;
        int idx = -1;
        for (int u = 0; u < num_unique; ++u) {
            if (unique_slots[u] == slot) {
                idx = u;
                break;
            }
        }
        if (idx < 0) {
            idx = num_unique++;
            unique_slots[idx] = slot;
            unique_masks[idx] = 0xffffffffu;
        }
        reinterpret_cast<uint8_t *>(&unique_masks[idx])[r] = uint8_t(k);
    }
    static void flush_dedup_jobs(int *jobs_out, int cap_jobs, int num_unique, const int *unique_slots,
                                 const uint32_t *unique_masks) {
        for (int u = 0; u < num_unique; ++u) {
            jobs_out[2 * u + 0] = unique_slots[u];
            jobs_out[2 * u + 1] = static_cast<int>(unique_masks[u]);
        }
        for (int u = num_unique; u < cap_jobs; ++u) {
            jobs_out[2 * u + 0] = -1;
            jobs_out[2 * u + 1] = -1;
        }
    }

    void handle_job(const sm_dispatched_job &dj) {

        auto &l = *static_cast<Layer *>(dj.layer);
        const int rows = dj.rows;
        const int live = std::clamp(dj.live, 0, rows);
        const bool direct_mode = (dj.flags & 1) != 0;
        const bool two_stage = (dj.flags & 4) != 0;
        const bool gpu_stage1 = (dj.flags & 8) != 0;
        const bool need_done = !direct_mode && !(direct_rows(rows) && cpu_cap == 0 && l.slots_count >= rows * top);
        const int active_map_rows = direct_mode ? rows : live;
        const size_t tokens = size_t(rows) * hidden;
        const size_t assignments = size_t(rows) * top;
        const float *x = dj.work_buf;
        const int *ids = reinterpret_cast<const int *>(dj.work_buf + tokens);
        const float *weights = dj.work_buf + tokens + assignments;
        const int *pred_ids = reinterpret_cast<const int *>(dj.work_buf + tokens + 2 * assignments);
        int *cpu_flag = reinterpret_cast<int *>(dj.work_buf + tokens + 3 * assignments);
        float *cpu_sum = dj.work_buf + tokens + 3 * assignments + 4;

        if (two_stage) {
            const int max_deferred_misses = rows * 8;
            bool stage1_hit[64];
            int raw_stage1_misses = 0;
            const int n_assign = active_map_rows * 8;
            for (int j = 0; j < n_assign; ++j) {
                const int id = ids[j];
                if (id < 0 || id >= total) {
                    throw std::runtime_error("Invalid Metal expert route: two_stage layer=" + std::to_string(l.index) + " id=" + std::to_string(id) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(rows) + " seq=" + std::to_string(dj.seq));
                }
                stage1_hit[j] = gpu_stage1 ? (dj.routed_out[j] >= 0) : (l.gpu_lookup[id] >= 0);
                if (!stage1_hit[j])
                    ++raw_stage1_misses;
            }

            bool pref_in_flight = false;
            {
                std::lock_guard plock(l.prefetch_mtx);
                pref_in_flight = l.prefetch_busy;
            }
            int in_flight_ids[32];
            int n_in_flight = 0;
            if (pref_in_flight) {
                for (const auto &tr : l.prefetch_transfers)
                    if (n_in_flight < 32) in_flight_ids[n_in_flight++] = tr.slot;
            } else if (!l.prefetch_transfers.empty()) {
                l.finish_prefetch_gpu_map();
            }

            DeferredStats dstats{};
            plan_layer_cache(l, ids, active_map_rows, live, /*predict=*/false,
                             prefetch_budget, l.demand_transfers,
                             n_in_flight ? in_flight_ids : nullptr, n_in_flight, -1, &dstats);

            int miss_slots[64];
            uint32_t miss_masks[64];
            int num_miss = 0;
            if (raw_stage1_misses > 0) {
                for (int r = 0; r < active_map_rows; ++r) {
                    for (int k = 0; k < 8; ++k) {
                        const int j = r * 8 + k;
                        if (stage1_hit[j]) continue;
                        const int slot = l.lookup[ids[j]];
                        dj.routed_out[j] = slot;
                        if (slot >= 0)
                            pack_dedup_job(num_miss, miss_slots, miss_masks, slot, r, k, rows);
                    }
                }
            }
            int *out = dj.routed_out + 3 * expert_job_storage_rows(rows) * 8;
            if (dj.flags & MetalMissGrid::flag)
                MetalMissGrid::pack(out, rows, hidden, inner, num_miss, miss_slots, miss_masks);
            else
                flush_dedup_jobs(out, max_deferred_misses, num_miss, miss_slots, miss_masks);
            gpu_jobs += size_t(live) * top;
            if (dstats.count > 0)
                apply_deferred_stats(l, dstats);

            Layer *deferred_pref = nullptr;
            if (!pref_in_flight && l.demand_transfers.empty()) {
                bool launched = false;
                if (dj.pred_mode) {
                    if (Layer *nx = plan_next_prefetch(l, pred_ids, live, 2)) {
                        prefetcher->submit(*nx);
                        launched = true;
                    }
                }
                if (!launched && l.index + 2 < int(layers.size()))
                    warm_hot_layer_async(2, /*free_only=*/true, l.index + 2);
            } else {
                if (!l.demand_transfers.empty()) {
                    DemandLoadCtx dctx{shard_files, l};
                    pool.run(l.demand_transfers.size() * 3, load_demand_matrix, &dctx);
                    l.finish_demand_gpu_map();
                }
                if (pref_in_flight) {
                    l.finish_prefetch_gpu_map();
                }
                if (dj.pred_mode)
                    deferred_pref = plan_next_prefetch(l, pred_ids, live, 2);
            }

            sm_storage_signal_done(storage.get(), dj.seq);
            if (deferred_pref)
                prefetcher->submit(*deferred_pref);
            return;
        }

        if (gpu_stage1) {
            gpu_jobs += size_t(live) * top;
            if (dj.pred_mode)
                trigger_next_prefetch(l, pred_ids, live, 2);

            if (need_done)
                sm_storage_signal_done(storage.get(), dj.seq);
            return;
        }

        const bool gpu_cold = (dj.flags & 32) != 0 && l.dyn_ord >= 0 && l.staging_gate != nullptr;
        if (gpu_cold) {
            const int next_ord = l.dyn_ord + kStagingBanks - 1;
            bool first = true, last = true;
            if (group_chunks > 1) {
                first = l.dyn_ord != last_stage_ord;
                last_stage_ord = l.dyn_ord;
                stage_repeat = first ? 1 : stage_repeat + 1;
                last = stage_repeat == group_chunks;
            }
            if (first && l.dyn_ord >= 1 && next_ord < int(dual_dyn_layers.size()))
                enqueue_stage_load(next_ord, dual_chunk_gen);

            const int bank = l.dyn_ord % kStagingBanks;
            auto wait_bank_ready = [&]() {
                std::unique_lock slk(stage_mtx);
                stage_done_cv.wait(slk, [this, bank, ord = l.dyn_ord, gen = dual_chunk_gen] {
                    return (bank_ready_ord[bank] == ord && bank_ready_gen[bank] == gen) ||
                           stage_failure != nullptr;
                });
                if (stage_failure)
                    std::rethrow_exception(stage_failure);
            };

            const bool seed = seed_decode_chunk && last && l.dynamic_cache && l.pool_ref &&
                              l.slots_count > 0 && rows >= kDualMinChunkRows;
            const bool recent_seed = seed && group_chunks > 1 && total == kSeedExperts &&
                                     top == 8 && cpu_cap == 0 && live >= kSeedRows;
            if (seed && !recent_seed) {
                bool used_in_chunk[1024]{};
                for (int r = 0; r < active_map_rows; ++r) {
                    for (int k = 0; k < top; ++k) {
                        const int id = ids[r * top + k];
                        if (id < 0 || id >= total)
                            throw std::runtime_error("Invalid Metal expert route: seed layer=" + std::to_string(l.index) + " id=" + std::to_string(id) + " rows=" + std::to_string(rows));
                        used_in_chunk[id] = true;
                        if (r < live)
                            ++l.prefill_hits[id];
                    }
                }
                wait_bank_ready();

                SlotPool &sp = *l.pool_ref;
                struct ResCand { int slot; int expert; uint32_t hits; };
                struct ColdCand { int expert; int cold_slot; uint32_t hits; };
                ResCand res_cands[1024];
                ColdCand cold_cands[1024];
                int n_res = 0, n_cold = 0;
                for (int s = 0; s < sp.slots_count && n_res < 1024; ++s) {
                    if (sp.owners[s].layer == l.index) {
                        const int e = sp.owners[s].expert;
                        if (e >= 0 && e < total)
                            res_cands[n_res++] = {s, e, l.prefill_hits[e]};
                    }
                }
                for (int e = 0; e < total && n_cold < 1024; ++e) {
                    if (l.lookup[e] < 0 && l.cold_rank[e] >= 0 && l.prefill_hits[e] > 0)
                        cold_cands[n_cold++] = {e, l.cold_rank[e], l.prefill_hits[e]};
                }
                std::sort(res_cands, res_cands + n_res, [](const ResCand &a, const ResCand &b) {
                    if (a.hits != b.hits) return a.hits < b.hits;
                    return a.expert > b.expert;
                });
                std::sort(cold_cands, cold_cands + n_cold, [](const ColdCand &a, const ColdCand &b) {
                    if (a.hits != b.hits) return a.hits > b.hits;
                    return a.expert < b.expert;
                });

                struct SwapPair { int res_slot; int res_exp; int cold_exp; int cold_slot; };
                SwapPair two_way[20];
                SwapPair one_way[48];
                int n_two = 0, n_one = 0;
                const int max_pairs = std::min({n_res, n_cold, 64});
                for (int k = 0; k < max_pairs; ++k) {
                    if (cold_cands[k].hits <= res_cands[k].hits + 2)
                        break;
                    const int rs = res_cands[k].slot;
                    const int re = res_cands[k].expert;
                    const int ce = cold_cands[k].expert;
                    const int cs = cold_cands[k].cold_slot;
                    if (!used_in_chunk[re]) {
                        if (n_one < 48)
                            one_way[n_one++] = {rs, re, ce, cs};
                    } else if (n_two < 20 && cold_cands[k].hits > res_cands[k].hits * 2 + 8) {
                        two_way[n_two++] = {rs, re, ce, cs};
                        sp.owners[rs] = {int16_t(l.index), int16_t(ce)};
                        l.lookup[re] = -1;
                        l.lookup[ce] = rs;
                        l.cold_rank[re] = cs;
                        l.cold_rank[ce] = -1;
                    }
                }
                if (n_two > 0) {
                    const SwapPair *sw_ptr = two_way;
                    Layer *lp = &l;
                    dispatch_apply(size_t(n_two) * 3,
                                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t task) {
                        const SwapPair &sw = sw_ptr[task / 3];
                        const int part = int(task % 3);
                        Tensor *rt = (part == 0) ? lp->gate.resident : (part == 1) ? lp->up.resident : lp->down.resident;
                        Tensor *st = (part == 0) ? lp->staging_gate  : (part == 1) ? lp->staging_up  : lp->staging_down;
                        const size_t stride = rt->nb[2];
                        char *rp = static_cast<char *>(rt->data) + size_t(sw.res_slot) * stride;
                        char *sp_data = static_cast<char *>(st->data) + size_t(sw.cold_slot) * stride;
                        alignas(64) char tmp[4096];
                        for (size_t off = 0; off < stride; off += sizeof(tmp)) {
                            const size_t n = std::min(sizeof(tmp), stride - off);
                            std::memcpy(tmp, rp + off, n);
                            std::memcpy(rp + off, sp_data + off, n);
                            std::memcpy(sp_data + off, tmp, n);
                        }
                    });
                }

                int *cold_routed_out = dj.routed_out + size_t(rows) * top;
                for (int r = 0; r < rows; ++r) {
                    if (r >= active_map_rows) {
                        for (int k = 0; k < top; ++k) {
                            dj.routed_out[r * top + k] = -1;
                            cold_routed_out[r * top + k] = -1;
                        }
                        continue;
                    }
                    for (int k = 0; k < top; ++k) {
                        const int j = r * top + k;
                        const int id = ids[j];
                        const int slot = l.slots_count ? l.lookup[id] : -1;
                        dj.routed_out[j] = slot;
                        cold_routed_out[j] = (slot >= 0 || r >= live) ? -1 : l.cold_rank[id];
                    }
                }
                cpu_flag[0] = 0;
                gpu_jobs += size_t(live) * top;
                sm_storage_signal_ready(storage.get(), dj.seq);

                // Overlap 1-way memcpy of unused resident slots behind GPU resident mul_mat_id execution!
                if (n_one > 0) {
                    const SwapPair *ow_ptr = one_way;
                    Layer *lp = &l;
                    dispatch_apply(size_t(n_one) * 3,
                                   dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t task) {
                        const SwapPair &sw = ow_ptr[task / 3];
                        const int part = int(task % 3);
                        Tensor *rt = (part == 0) ? lp->gate.resident : (part == 1) ? lp->up.resident : lp->down.resident;
                        Tensor *st = (part == 0) ? lp->staging_gate  : (part == 1) ? lp->staging_up  : lp->staging_down;
                        const size_t stride = rt->nb[2];
                        char *rp = static_cast<char *>(rt->data) + size_t(sw.res_slot) * stride;
                        const char *sp_data = static_cast<const char *>(st->data) + size_t(sw.cold_slot) * stride;
                        std::memcpy(rp, sp_data, stride);
                    });
                    for (int k = 0; k < n_one; ++k) {
                        const auto &sw = one_way[k];
                        sp.owners[sw.res_slot] = {int16_t(l.index), int16_t(sw.cold_exp)};
                        l.lookup[sw.res_exp] = -1;
                        l.lookup[sw.cold_exp] = sw.res_slot;
                    }
                }

                sm_storage_signal_done(storage.get(), dj.seq);
                return;
            }

            int *cold_routed_out = dj.routed_out + size_t(rows) * top;
            for (int r = 0; r < rows; ++r) {
                if (r >= active_map_rows) {
                    for (int k = 0; k < top; ++k) {
                        dj.routed_out[r * top + k] = -1;
                        cold_routed_out[r * top + k] = -1;
                    }
                    continue;
                }
                for (int k = 0; k < top; ++k) {
                    const int j = r * top + k;
                    const int id = ids[j];
                    if (id < 0 || id >= total)
                        throw std::runtime_error("Invalid Metal expert route: cold layer=" + std::to_string(l.index) + " id=" + std::to_string(id) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(rows));
                    if (l.dynamic_cache && r < live && rows >= kDualMinChunkRows)
                        ++l.prefill_hits[id];
                    const int slot = l.slots_count ? l.lookup[id] : -1;
                    dj.routed_out[j] = slot;
                    cold_routed_out[j] = (slot >= 0 || r >= live) ? -1 : l.cold_rank[id];
                }
            }
            cpu_flag[0] = 0;
            gpu_jobs += size_t(live) * top;

            if (recent_seed) {
                // The worker has finished the previous seed for this bank.
                // All live IDs were checked above. Consume the work buffer
                // before releasing it back to the GPU.
                wait_bank_ready();
                auto &pending = pending_seed[bank];
                if (pending.layer) throw std::runtime_error("Metal expert seed bank still in use");
                pending.hits.fill(0);
                for (int j = (live - kSeedRows) * top; j < live * top; ++j) ++pending.hits[ids[j]];
                pending.layer = &l;
                sm_storage_signal_ready(storage.get(), dj.seq);
            } else {
                sm_storage_signal_ready(storage.get(), dj.seq);
                wait_bank_ready();
            }
            sm_storage_signal_done(storage.get(), dj.seq);
            return;
        }

        l.finish_prefetch_gpu_map();
        if (l.dynamic_cache && active_map_rows > 0) {
            plan_layer_cache(l, ids, active_map_rows, live, /*predict=*/false,
                             prefetch_budget, l.demand_transfers);
            if (!l.demand_transfers.empty()) {
                DemandLoadCtx dctx{shard_files, l};
                pool.run(l.demand_transfers.size() * 3, load_demand_matrix, &dctx);
                l.finish_demand_gpu_map();
            }
        }

        // Populate resident slots and count CPU misses.
        cold_jobs.clear();
        std::vector<int> rows_to_quantize;
        for (int r = 0; r < rows; ++r) {
            if (r >= active_map_rows) {
                for (int k = 0; k < top; ++k)
                    dj.routed_out[r * top + k] = -1;
                continue;
            }
            bool row_has_cold = false;
            for (int k = 0; k < top; ++k) {
                const int j = r * top + k;
                const int id = ids[j];
                if (id < 0 || id >= total)
                    throw std::runtime_error("Invalid Metal expert route: dispatch layer=" + std::to_string(l.index) + " id=" + std::to_string(id) + " assignment=" + std::to_string(j) + " rows=" + std::to_string(rows));
                if (seed_decode_chunk && l.dynamic_cache && r < live && rows >= kDualMinChunkRows)
                    ++l.prefill_hits[id];
                const int slot = l.slots_count ? l.lookup[id] : -1;
                dj.routed_out[j] = slot;
                if (slot < 0 && r < live) {
                    cold_jobs.push_back(j);
                    row_has_cold = true;
                }
            }
            if (row_has_cold)
                rows_to_quantize.push_back(r);
        }

        // Build groups of four tokens when the zero-spill path is active.
        if (l.slots_count > 0 && dedup_rows(rows) && top == 8 && l.supports_zero_spill) {
            int unique_slots[64];
            uint32_t unique_masks[64];
            int num_unique = 0;
            for (int r = 0; r < active_map_rows; ++r) {
                for (int k = 0; k < 8; ++k) {
                    const int slot = dj.routed_out[r * 8 + k];
                    if (slot >= 0)
                        pack_dedup_job(num_unique, unique_slots, unique_masks, slot, r, k, rows);
                }
            }
            flush_dedup_jobs(dj.routed_out + rows * 8, rows * 8, num_unique, unique_slots, unique_masks);
        }

        cpu_jobs += cold_jobs.size();
        gpu_jobs += size_t(live) * top - cold_jobs.size();

        if (cold_jobs.empty()) {
            cpu_flag[0] = 0;

            sm_storage_signal_ready(storage.get(), dj.seq);
            if (dj.pred_mode)
                trigger_next_prefetch(l, pred_ids, live, 2);
            if (need_done) {

                sm_storage_signal_done(storage.get(), dj.seq);
            }
            return;
        }

        // Let GPU start resident sm_gate_up + sm_down_exps immediately!

        sm_storage_signal_ready(storage.get(), dj.seq);

        // Start async NVMe prefetch for layer i + 1 before running CPU outlier compute!
        if (dj.pred_mode)
            trigger_next_prefetch(l, pred_ids, live);

        // Quantize input rows needed by cold experts.
        if (rows_to_quantize.size() == 1) {
            const int r = rows_to_quantize[0];
            l.gate.quantize(x + size_t(r) * hidden, cpu_x.data() + size_t(r) * x_stride, hidden);
        } else if (!rows_to_quantize.empty()) {
            QuantRowsCtx qctx{*this, l, x, rows_to_quantize.data()};
            pool.run(rows_to_quantize.size(), quantize_input_row, &qctx);
        }

        // Group cold jobs by unique expert ID so each cold expert is read from SSD once!
        std::fill(expert_group_map.begin(), expert_group_map.end(), -1);
        groups.clear();
        for (int job : cold_jobs) {
            const int e = ids[job];
            int &g = expert_group_map[e];
            if (g < 0) {
                g = int(groups.size());
                groups.push_back({e, 0, 0});
            }
            ++groups[g].count;
        }
        group_jobs.resize(cold_jobs.size());
        int cursor = 0;
        for (auto &grp : groups) {
            grp.first_idx = cursor;
            cursor += grp.count;
            grp.count = 0;
        }
        for (int job : cold_jobs) {
            auto &grp = groups[expert_group_map[ids[job]]];
            group_jobs[grp.first_idx + grp.count++] = job;
        }
        std::sort(groups.begin(), groups.end(),
                  [](const ColdGroup &a, const ColdGroup &b) { return a.count > b.count; });

        const int total_groups = int(groups.size());
        const int block_sz = int(ggml_blck_size(l.down.traits->vec_dot_type));
        const int max_gate_tiles = std::max(1, inner / block_sz);

        for (int offset = 0; offset < total_groups; offset += max_scratch_experts) {
            const int chunk = std::min(max_scratch_experts, total_groups - offset);
            ScratchLoadCtx lctx{*this, l, offset};
            pool.run(size_t(chunk) * 3, load_scratch_matrix, &lctx);

            const int gate_tiles = chunk <= cpu_threads / 2
                                       ? std::min(max_gate_tiles, std::max(1, cpu_threads / chunk))
                                       : 1;
            TileWorkCtx gctx{*this, l, weights, offset, chunk, gate_tiles, /*down_phase=*/false};
            pool.run(size_t(chunk) * gate_tiles, compute_tile, &gctx);

            const int down_tiles = chunk <= cpu_threads
                                       ? std::min(8, std::max(1, (cpu_threads + chunk - 1) / chunk))
                                       : 1;
            TileWorkCtx dctx{*this, l, weights, offset, chunk, down_tiles, /*down_phase=*/true};
            pool.run(size_t(chunk) * down_tiles, compute_tile, &dctx);
        }

        std::fill_n(cpu_sum, size_t(live) * hidden, 0.f);
        for (int job : cold_jobs) {
            float *dst = cpu_sum + size_t(job / top) * hidden;
            const float *src = cpu_partial.data() + size_t(job) * hidden;
            for (int col = 0; col < hidden; ++col)
                dst[col] += src[col];
        }
        cpu_flag[0] = 1;

        sm_storage_signal_done(storage.get(), dj.seq);
    }

    void coord_loop() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::unique_lock lock(coord_mtx);
        for (;;) {
            coord_cv.wait(lock, [this] { return round_active || stopping; });
            if (stopping && !round_active) return;
            lock.unlock();

            sm_dispatched_job dj{};
            while (sm_storage_next_job(storage.get(), &dj, &round_active)) {
                try {
                    handle_job(dj);
                } catch (...) {
                    if (!failure) failure = std::current_exception();
                    if (dj.flags & MetalMissGrid::flag) {
                        // The submitted command still has to drain. No
                        // indirect dispatch may use an uninitialized grid.
                        auto *out = dj.routed_out + 3 * expert_job_storage_rows(dj.rows) * 8;
                        MetalMissGrid::pack(out, dj.rows, hidden, inner, 0, nullptr, nullptr);
                    }
                    wait_async_ple();
                    sm_storage_disarm_ple(storage.get());
                    sm_storage_signal_ready(storage.get(), dj.seq);
                    sm_storage_signal_done(storage.get(), dj.seq);
                }
            }
            lock.lock();
        }
    }

  public:
    ExpertWorkspace measure_layout(const std::vector<ExpertMatrices> &weights, const MetalSlotLayout &layout,
                                   bool movable, bool staging, const MeasureExpertGraphs &measure) {
        auto buft = ggml_backend_get_default_buffer_type(saved_gpu);
        Buffer marker(ggml_backend_buft_alloc_buffer(buft, 0));
        if (!marker) throw std::bad_alloc();
        ggml_backend_buffer_set_usage(marker.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        auto descriptors = arena(weights.size() * 6 * ggml_tensor_overhead());
        // The scheduler inspects placement and strides only. Never execute these tensors.
        auto descriptor = [&](Tensor *weight, int count) -> Tensor * {
            if (!count) return nullptr;
            auto *t = expert_planes::mark(ggml_new_tensor_3d(descriptors.get(), weight->type, weight->ne[0], weight->ne[1], count), plane_layout);
            t->buffer = marker.get();
            t->data = weight->data;
            return t;
        };
        auto pooled = layout.slots;
        for (const auto &group : layout.pools) {
            int size = 0;
            for (int i : group) size += layout.slots[i];
            for (int i : group) pooled[i] = size;
        }
        dual_chunk_active = staging;
        for (size_t i = 0; i < weights.size(); ++i) {
            auto &l = *layers.emplace_back(std::make_unique<Layer>());
            l.index = int(i);
            l.slots_count = layout.slots[i];
            l.dynamic_cache = !movable && l.slots_count > 0 && l.slots_count < total;
            l.supports_zero_spill = weights[i][0]->type == weights[i][1]->type &&
                zero_spill_type(weights[i][0]->type) && zero_spill_type(weights[i][2]->type) &&
                hidden % 256 == 0 && inner % 256 == 0;
            l.job = {&l, storage.get(), l.index, INT_MAX};
            l.gate.resident = descriptor(weights[i][0], pooled[i]);
            l.up.resident = descriptor(weights[i][1], pooled[i]);
            l.down.resident = descriptor(weights[i][2], pooled[i]);
            if (staging && l.slots_count < total) {
                const int cold = BankLayout(buft, weights[i], total - l.slots_count).slots;
                l.dyn_ord = l.index;
                l.staging_gate = descriptor(weights[i][0], cold);
                l.staging_up = descriptor(weights[i][1], cold);
                l.staging_down = descriptor(weights[i][2], cold);
            }
        }
        auto graphs = measure(*this);
        layers.clear();
        dual_chunk_active = false;
        return graphs;
    }

    MetalExperts(const Weights &m, ggml_backend_t gpu, int slots, int threads, int max_rows,
                 bool movable, int prefetch, int cpu_max, bool staging, const MeasureExpertGraphs &measure,
                 const ExpertBudget &budget, bool build_miss_grid)
        : hidden(m.dimensions.hidden),
          inner(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[1])),
          top(m.dimensions.used), total(m.dimensions.experts), cap(slots),
          pin_layers(!movable && slots != 0 ? 0 : -1), prefetch_budget(prefetch), cpu_cap(cpu_max),
          cpu_threads(std::max(1, threads)), saved_gpu(gpu),
          pool(std::max(12, threads), threads >= 4 ? 65536 : 0) {
        const int n_layers = m.dimensions.target_blocks();
        manual_slots = slots >= 0;
        host_miss_grid = build_miss_grid;
        saved_budget = budget;
        if (cap < -1 || cap > total)
            throw std::invalid_argument("Invalid Metal resident expert configuration");

        const auto &names = *m.architecture.routed;
        std::vector<ExpertMatrices> weights;
        for (int i = 0; i < n_layers; ++i)
            weights.push_back({m.get(m.layer_name(i, names.gate)), m.get(m.layer_name(i, names.up)),
                               m.get(m.layer_name(i, names.down))});
        // Use one consistent layout for all pool and staging tensors. Unsupported
        // formats, shapes or devices retain the native expert path.
        plane_layout = top == 8 && hidden % 256 == 0 && inner % 256 == 0 &&
            sm_device_has_mpp_k4() && std::all_of(weights.begin(), weights.end(), [](const auto &w) {
                return w[0]->type == w[1]->type && expert_planes::supported(w[0]) &&
                       expert_planes::supported(w[1]) && expert_planes::supported(w[2]);
            });
        auto buft = ggml_backend_get_default_buffer_type(gpu);
        const size_t page = getpagesize();
        if (cap < 0) {
            for (const auto &w : weights) {
                x_stride = std::max(x_stride, ggml_row_size(ggml_get_type_traits_cpu(w[0]->type)->vec_dot_type, hidden));
                mid_stride = std::max(mid_stride, ggml_row_size(ggml_get_type_traits_cpu(w[2]->type)->vec_dot_type, inner));
            }
            reserve_rows(max_rows);
            auto select = [&](int n, int pin, bool stage) {
                return slot_layout(weights, n, pin, movable, stage, buft, page);
            };
            size_t free_now, device_total;
            ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free_now, &device_total);
            const size_t committed = budget.committed(free_now);
            const size_t remaining = budget.limit - std::min(budget.limit, committed);
            const size_t available = budget.user_specified ? remaining : std::min(remaining, metal_available(gpu, page));
            startup_proven_limit = budget.user_specified ? budget.limit : std::min(budget.limit, add_bytes(committed, available));
            if (!movable && n_layers > 1) pin_layers = 1;
            auto cost = [&](int n) { return select(n, pin_layers, staging).bytes; };
            cap = largest_expert_capacity(total, available, {}, cost);
            // Start with the weight-only ceiling. Re-measure the graph at the chosen
            // geometry before committing memory (pooled matrix shapes affect GGML scratch).
            for (;;) {
                if (cap <= 0 && pin_layers == 1) {
                    pin_layers = 0;
                    cap = largest_expert_capacity(total - 1, available, {}, cost);
                    continue;
                }
                if (cap < 0) {
                    if (!staging) throw std::runtime_error("Insufficient memory for the Metal inference workspace");
                    cap = 0;
                    staging = false;
                }
                auto candidate = select(cap, pin_layers, staging);
                auto graphs = measure_layout(weights, candidate, movable, staging, measure);
                if (expert_allocation_fits(available, graphs, candidate.bytes)) {
                    if (graphs.prefill) prefill_graph_bytes = graphs.prefill;
                    if (graphs.decode) decode_graph_bytes = graphs.decode;
                    staging_limit = candidate.bytes.staging;
                    log_expert_budget("Metal", cap, available, candidate.bytes, graphs);
                    break;
                }
                // Only state and context growth are invariant across layouts. A different
                // cold bank or pool shape can change the graph allocator's workspace.
                graphs.short_prefill = graphs.prefill = graphs.decode = 0;
                cap = largest_expert_capacity(cap - 1, available, graphs, cost);
            }
        }
        base_cap = cap;
        if (cap == 0 || cap == total) pin_layers = -1;
        const auto layout = slot_layout(weights, cap, pin_layers, movable, staging, buft, page);
        const bool use_pools = !layout.pools.empty();
        const auto &init_slots = layout.slots;
        ggml_log_callback logger;
        void *user;
        ggml_log_get(&logger, &user);
        if (logger) {
            char line[192];
            std::snprintf(line, sizeof(line), "Metal resident routed experts: %d/%d slots per layer "
                          "(%s, pin=%d, prefetch=%d, cpu_cap=%d)\n", cap, total,
                          use_pools ? "dynamic pooled LFU+prefetch" : (movable ? "mutable" : "GGUF mapped"),
                          std::max(0, pin_layers), prefetch, cpu_cap);
            logger(GGML_LOG_LEVEL_INFO, line, user);
        }

        if (plane_layout) {
            std::vector<std::string> prepared;
            for (const auto &layer : weights) for (const auto *weight : layer) {
                const auto source = m.tensor_source(*weight).path;
                if (std::find(prepared.begin(), prepared.end(), source) != prepared.end()) continue;
                expert_planes::prepare_cache(source);
                prepared.push_back(source);
            }
        }

        for (int i = 0; i < n_layers; ++i) {
            auto &l = *layers.emplace_back(std::make_unique<Layer>());
            l.index = i;
            l.slots_count = init_slots[i];
            l.owned_slots = l.slots_count;
            l.dynamic_cache = (pin_layers >= 0 && l.slots_count > 0 && l.slots_count < total);
            const bool pooled_layer = use_pools && l.dynamic_cache;
            if (!pooled_layer)
                l.arena_ctx = arena(8 * ggml_tensor_overhead());

            ggml_context *bind_ctx = pooled_layer ? nullptr : l.arena_ctx.get();
            l.gate.bind(m, shard_files, m.get(m.layer_name(i, names.gate)), bind_ctx, l.slots_count, plane_layout);
            l.up.bind(m, shard_files, m.get(m.layer_name(i, names.up)), bind_ctx, l.slots_count, plane_layout);
            l.down.bind(m, shard_files, m.get(m.layer_name(i, names.down)), bind_ctx, l.slots_count, plane_layout);

            auto *g = l.gate.weight, *u = l.up.weight, *d = l.down.weight;
            if (g->ne[0] != hidden || d->ne[1] != hidden || g->ne[1] != inner || d->ne[0] != inner ||
                !ggml_are_same_shape(g, u) || g->ne[2] != total || d->ne[2] != total ||
                l.gate.traits->vec_dot_type != l.up.traits->vec_dot_type)
                throw std::runtime_error("Incompatible routed expert dimensions or quantization");

            l.supports_zero_spill = g->type == u->type && zero_spill_type(g->type) && zero_spill_type(d->type) &&
                                    hidden % 256 == 0 && inner % 256 == 0;
            if (!pooled_layer) {
                const bool static_prefix = l.slots_count > 0 && !movable && !plane_layout && (pin_layers < 0 || cap == total);
                if (static_prefix) {
                    for (auto *w : {&l.gate, &l.up, &l.down})
                        w->map_prefix(gpu);
                } else if (l.slots_count > 0) {
                    l.resident_buf.reset(ggml_backend_alloc_ctx_tensors(l.arena_ctx.get(), gpu));
                    if (!l.resident_buf)
                        throw std::runtime_error("Cannot allocate resident Metal expert slots");
                    ggml_backend_buffer_set_usage(l.resident_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    for (auto *w : {&l.gate, &l.up, &l.down}) {
                        if(w->plane_storage)for(int slot=0;slot<l.slots_count;++slot)w->load_slot(shard_files,slot,slot);
                        else ggml_backend_tensor_set(w->resident, w->weight->data, 0,
                                                size_t(l.slots_count) * w->weight->nb[2]);
                        discard_mapped_pages(*w->weight);
                    }
                } else {
                    for (auto *w : {&l.gate, &l.up, &l.down})
                        discard_mapped_pages(*w->weight);
                }

                l.slots.resize(l.slots_count);
                std::iota(l.slots.begin(), l.slots.end(), 0);
                l.lookup.assign(total, -1);
                std::iota(l.lookup.begin(), l.lookup.begin() + l.slots_count, 0);
            }

            if (l.dynamic_cache) {
                l.prefill_hits.assign(total, 0);
                l.frequency.assign(total, 0);
                l.last_use.assign(total, 0);
                l.last_routed.assign(total, 0);
            }

            gate_expert_bytes = std::max(gate_expert_bytes, g->nb[2]);
            up_expert_bytes = std::max(up_expert_bytes, u->nb[2]);
            down_expert_bytes = std::max(down_expert_bytes, d->nb[2]);
            x_stride = std::max(x_stride, ggml_row_size(l.gate.traits->vec_dot_type, hidden));
            mid_stride = std::max(mid_stride, ggml_row_size(l.down.traits->vec_dot_type, inner));
        }

        if (use_pools) {
            for (const auto &members : layout.pools) {
                auto &sp = *slot_pools.emplace_back(std::make_unique<SlotPool>());
                sp.member_layers = members;
                for (int li : members) sp.slots_count += init_slots[li];
                const auto &l0 = *layers[members.front()];
                sp.max_slots = sp.slots_count;
                auto alloc_pool_mat = [&](Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w) {
                    ar = arena(4 * ggml_tensor_overhead());
                    res = expert_planes::mark(ggml_new_tensor_3d(ar.get(), w->type, w->ne[0], w->ne[1], sp.slots_count), plane_layout);
                    buf.reset(ggml_backend_alloc_ctx_tensors(ar.get(), gpu));
                    if (!buf)
                        throw std::runtime_error("Cannot allocate pooled Metal expert slots");
                    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                };
                alloc_pool_mat(sp.gate_arena, sp.gate_buf, sp.gate_res, l0.gate.weight);
                alloc_pool_mat(sp.up_arena, sp.up_buf, sp.up_res, l0.up.weight);
                alloc_pool_mat(sp.down_arena, sp.down_buf, sp.down_res, l0.down.weight);
                sp.owners.assign(sp.slots_count, {-1, -1});

                int cursor = 0;
                for (int li : sp.member_layers) {
                    auto &ml = *layers[li];
                    ml.pool_ref = &sp;
                    ml.gate.resident = sp.gate_res;
                    ml.up.resident = sp.up_res;
                    ml.down.resident = sp.down_res;
                    ml.scratch_victims.reserve(sp.slots_count + 64);

                    for(auto*mat:{&ml.gate,&ml.up,&ml.down}){
                        if(mat->plane_storage)for(int e=0;e<ml.slots_count;++e)mat->load_slot(shard_files,e,cursor+e);
                        else ggml_backend_tensor_set(mat->resident,mat->weight->data,size_t(cursor)*mat->weight->nb[2],size_t(ml.slots_count)*mat->weight->nb[2]);
                    }
                    discard_mapped_pages(*ml.gate.weight);
                    discard_mapped_pages(*ml.up.weight);
                    discard_mapped_pages(*ml.down.weight);

                    ml.lookup.assign(total, -1);
                    for (int e = 0; e < ml.slots_count; ++e) {
                        const int ps = cursor + e;
                        sp.owners[ps] = {int16_t(li), int16_t(e)};
                        ml.lookup[e] = ps;
                    }
                    cursor += ml.slots_count;
                }
            }
        }

        total_expert_bytes = ((gate_expert_bytes + up_expert_bytes + down_expert_bytes) + 63) & ~size_t(63);
        expert_scratch.resize(size_t(max_scratch_experts) * total_expert_bytes);
        expert_group_map.assign(total, -1);

        dispatch_queue_attr_t qattr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        ple_queue = dispatch_queue_create("qwenedge.metal.ple", qattr);
        ple_group = dispatch_group_create();

        reserve_rows(max_rows);
        for (auto &l : layers) {
            l->job = {l.get(), storage.get(), l->index, INT_MAX};
            l->gpu_lookup = sm_storage_layer_map(storage.get(), l->index);
            l->sync_gpu_lookup();
        }

        if (pin_layers >= 0 && prefetch_budget > 0)
            prefetcher = std::make_unique<PrefetchWorker>(shard_files);
        stage_thread = std::thread([this] { stage_loop(); });
        coordinator = std::thread([this] { coord_loop(); });
    }

    ~MetalExperts() override {
        {
            std::lock_guard lock(coord_mtx);
            stopping = true;
            round_active = false;
        }
        coord_cv.notify_one();
        if (coordinator.joinable()) coordinator.join();
        {
            std::lock_guard slk(stage_mtx);
            stage_stopping = true;
        }
        stage_cv.notify_one();
        if (stage_thread.joinable()) stage_thread.join();
        wait_async_ple();
        if (ple_group) dispatch_release(ple_group);
        if (ple_queue) dispatch_release(ple_queue);
        for (auto &l : layers) l->wait_prefetch();
        prefetcher.reset();
    }

    void reserve_rows(int rows, bool trim = false) override {
        if (rows <= 0) rows = 16;
        if (storage && (rows == workspace_rows || (!trim && rows < workspace_rows)))
            return;
        const size_t bytes = storage_bytes_for(rows, hidden, top);
        if (!storage) {
            storage.reset(sm_storage_create(bytes));
            if (!storage) throw std::bad_alloc();
            for (auto &l : layers) l->job.storage = storage.get();
        } else {
            if (!sm_storage_resize(storage.get(), bytes))
                throw std::bad_alloc();
        }
        const size_t max_jobs = size_t(rows) * top;
        cpu_x.resize(size_t(rows) * x_stride);
        cpu_mid.resize(max_jobs * inner);
        cpu_qmid.resize(max_jobs * mid_stride);
        cpu_partial.resize(max_jobs * hidden);
        cold_jobs.reserve(max_jobs);
        groups.reserve(total);
        group_jobs.reserve(max_jobs);
        workspace_rows = rows;
    }

    void begin_prefill(int total_new_rows) override {
        for(auto&sp:slot_pools)sp->recycling.reset();
        end_prefill();
        for (auto &l : layers) std::fill(l->prefill_hits.begin(), l->prefill_hits.end(), 0);
        if (total_new_rows < kDualMinChunkRows || !saved_gpu || !staging_limit)
            return;
        for (auto &l : layers)
            l->finish_prefetch_gpu_map();

        dual_dyn_layers.clear();
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = *layers[i];
            l.dyn_ord = -1;
            l.staging_slots = 0;
            l.staging_gate = l.staging_up = l.staging_down = nullptr;
            l.cold_rank.assign(total, -1);
            l.cold_spans.clear();

            int rank = 0;
            for (int e = 0; e < total; ++e) {
                const int s = l.slots_count ? l.lookup[e] : -1;
                if (s < 0) {
                    l.cold_rank[e] = rank;
                    if (!l.cold_spans.empty() &&
                        e == l.cold_spans.back().first_expert + l.cold_spans.back().count &&
                        l.cold_spans.back().count < 12) {
                        ++l.cold_spans.back().count;
                    } else {
                        l.cold_spans.push_back({e, rank, 1});
                    }
                    ++rank;
                }
            }
            if (rank > 0) {
                l.dyn_ord = int(dual_dyn_layers.size());
                l.staging_slots = rank;
                dual_dyn_layers.push_back(int(i));
            }
        }
        if (dual_dyn_layers.empty())
            return;

        auto *buft = ggml_backend_dev_buffer_type(ggml_backend_get_device(saved_gpu));
        staging_arena = arena(dual_dyn_layers.size() * 4 * ggml_tensor_overhead());
        size_t bank2_bytes[2]{};
        std::vector<std::array<size_t, 3>> offs;
        for (size_t k = 0; k < dual_dyn_layers.size(); ++k) {
            auto &l = *layers[dual_dyn_layers[k]];
            const ExpertMatrices weights{l.gate.weight, l.up.weight, l.down.weight};
            BankLayout bank(buft, weights, l.staging_slots);
            offs.push_back(bank.offsets);
            auto tensor = [&](Tensor *w) {
                return expert_planes::mark(ggml_new_tensor_3d(staging_arena.get(), w->type, w->ne[0], w->ne[1], bank.slots), plane_layout);
            };
            l.staging_gate = tensor(weights[0]);
            l.staging_up = tensor(weights[1]);
            l.staging_down = tensor(weights[2]);
            bank2_bytes[k % 2] = std::max(bank2_bytes[k % 2], bank.bytes);
        }
        const size_t page = getpagesize();
        const size_t total2 = aligned_bytes(bank2_bytes[0], page) + aligned_bytes(bank2_bytes[1], page);
        // Borrowing between layers can change the cold set on a later append.
        if (total2 > staging_limit) {
            size_t free_now=0, device_total=0;
            ggml_backend_dev_memory(ggml_backend_get_device(saved_gpu), &free_now, &device_total);
            const size_t committed=saved_budget.committed(free_now);
            const size_t remaining=saved_budget.limit-std::min(saved_budget.limit,committed);
            const size_t required=add_bytes(add_bytes(total2,prefill_graph_bytes),size_t{192}<<20);
            if(required>remaining) {
                std::fprintf(stderr,"Metal prefill staging disabled: need=%zu initial=%zu remaining=%zu graph=%zu (bytes)\n",
                             total2,staging_limit,remaining,prefill_graph_bytes);
                end_prefill();
                return;
            }
            std::fprintf(stderr,"Metal prefill staging resized within budget: initial=%zu actual=%zu remaining=%zu (bytes)\n",
                         staging_limit,total2,remaining);
        }

        const size_t *chosen_bytes = bank2_bytes;
        for (int b = 0; b < kStagingBanks; ++b) {
            if (!chosen_bytes[b]) continue;
            staging_buf[b].reset(ggml_backend_buft_alloc_buffer(buft, chosen_bytes[b]));
            if (!staging_buf[b]) {
                end_prefill();
                return;
            }
            ggml_backend_buffer_set_usage(staging_buf[b].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        for (size_t k = 0; k < dual_dyn_layers.size(); ++k) {
            auto &l = *layers[dual_dyn_layers[k]];
            const int b = int(k % size_t(kStagingBanks));
            char *base = static_cast<char *>(ggml_backend_buffer_get_base(staging_buf[b].get()));
            if (ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_gate, base + offs[k][0]) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_up,   base + offs[k][1]) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_down, base + offs[k][2]) != GGML_STATUS_SUCCESS) {
                end_prefill();
                return;
            }
        }
        dual_allocated = true;
    }

    void begin_prefill_chunk(int chunk_rows, bool seed_decode_cache) override {
        const bool after_seed = seed_decode_chunk && group_chunks > 1;
        last_stage_ord = -1;
        group_chunks = 1;
        seed_decode_chunk = seed_decode_cache;
        wait_stage_idle();
        if (after_seed) {
            // A final tail shorter than the staging threshold can use the
            // direct GPU lookup before end_prefill() publishes it.
            for (auto &l : layers) if (l->dynamic_cache) l->sync_gpu_lookup();
        }
        {
            std::lock_guard slk(stage_mtx);
            stage_failure = {};
            for (int b = 0; b < kStagingBanks; ++b)
                bank_ready_ord[b] = -1;
        }
        if (!dual_allocated || chunk_rows < kDualMinChunkRows) {
            dual_chunk_active = false;
            return;
        }
        dual_chunk_active = true;
        ++dual_chunk_gen;
        for (int b = 0; b < kStagingBanks && b < int(dual_dyn_layers.size()); ++b)
            enqueue_stage_load(b, dual_chunk_gen);
    }

    void begin_prefill_group(int rows, int chunks, bool seed) override {
        begin_prefill_chunk(rows, seed);
        group_chunks = chunks;
    }
    bool can_skip_prefix_routes(int i) const override {
        // No other layer will reuse this bank during the group. Keep all
        // routes when the last chunk is responsible for Decode seeding.
        return !seed_decode_chunk && group_chunks > 1 && stable_group_slots(i) &&
               layers.at(i)->dyn_ord + 1 == int(dual_dyn_layers.size());
    }
    bool stable_group_slots(int i) const override {
        // For this layout the last chunk records a pending seed instead of
        // swapping the weights out from under the earlier chunks.
        const auto &l = *layers.at(i);
        return plane_layout && total == kSeedExperts && top == 8 && !cpu_cap &&
               dual_chunk_active && l.dynamic_cache && l.dyn_ord >= 0 && l.staging_gate;
    }
    void end_prefill() override {
        seed_decode_chunk = false;
        wait_stage_idle();
        dual_chunk_active = false;
        dual_allocated = false;
        warm_layer_cursor = 0;
        for (auto &l : layers) {
            l->dyn_ord = -1;
            l->staging_slots = 0;
            l->staging_gate = l->staging_up = l->staging_down = nullptr;
            // Transfer observed prompt expert heat to already-resident slots (zero I/O!)
            // so hot document experts are protected from eviction while untouched cold slots
            // (prefill_hits == 0, freq == 0, last_use == 0) remain first-choice victims.
            if (l->dynamic_cache) {
                if (!l->prefill_hits.empty()) {
                    const int use_epoch = std::max(1, l->epoch);
                    for (int e = 0; e < total; ++e) {
                        if (l->lookup[e] >= 0 && l->prefill_hits[e] > 0) {
                            const int heat = int(std::min<uint32_t>(12, (l->prefill_hits[e] + 3) / 4));
                            l->frequency[e] = std::max(l->frequency[e], heat);
                            l->last_use[e] = std::max(l->last_use[e], use_epoch);
                        }
                    }
                }
                l->sync_gpu_lookup();
            }
        }
        pool.run(kStagingBanks, [](void *opaque, size_t b) {
            static_cast<MetalExperts *>(opaque)->staging_buf[b].reset();
        }, this);
        staging_arena.reset();
    }

    void parallel_copy_bytes(void *dst, const void *src, size_t bytes) {
        if (!bytes) return;
        constexpr size_t min_chunk = size_t{256} << 10;
        const size_t n_tasks = std::min<size_t>(12, (bytes + min_chunk - 1) / min_chunk);
        if (n_tasks <= 1) {
            std::memcpy(dst, src, bytes);
            return;
        }
        struct CopySliceCtx {
            char *d;
            const char *s;
            size_t total;
            size_t parts;
        } cctx{static_cast<char *>(dst), static_cast<const char *>(src), bytes, n_tasks};
        pool.run(n_tasks, [](void *opaque, size_t idx) {
            const auto &c = *static_cast<const CopySliceCtx *>(opaque);
            const size_t page_sz = 16384;
            size_t b = (c.total * idx / c.parts) & ~(page_sz - 1);
            size_t e = (idx + 1 == c.parts) ? c.total : ((c.total * (idx + 1) / c.parts) & ~(page_sz - 1));
            if (idx == 0) b = 0;
            if (e > b) std::memcpy(c.d + b, c.s + b, e - b);
        }, &cctx);
    }

    static void prepare_pool_remap(PoolMapping *mapping, Tensor *res, const Tensor *w, int new_s) {
        if (mapping && !mapping->data && res && new_s > res->ne[2])
            mapping->adopt(res->data, ggml_nbytes(res), size_t(1024) * w->nb[2]);
    }

    void resize_pool_matrix(Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w, int new_s, int copy_s,
                            PoolMapping *mapping = nullptr) {
        const size_t bytes = size_t(copy_s) * w->nb[2];
        auto next_arena = arena(4 * ggml_tensor_overhead());
        auto *next = expert_planes::mark(ggml_new_tensor_3d(next_arena.get(), w->type, w->ne[0], w->ne[1], new_s), plane_layout);

        prepare_pool_remap(mapping, res, w, new_s);
        if (mapping && mapping->data) {

            buf.reset();

            buf = mapping->view(saved_gpu, next);
            ar = std::move(next_arena);
            res = next;
            return;
        }

        // Allocate the new ~75-110 MiB pool matrix directly while the old buffer is live,
        // and fault/copy pages across 12 CPU threads in parallel.
        Buffer direct_buf(ggml_backend_alloc_ctx_tensors(next_arena.get(), saved_gpu));
        if (direct_buf) {
            ggml_backend_buffer_set_usage(direct_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            parallel_copy_bytes(next->data, res->data, bytes);
            buf = std::move(direct_buf);
            ar = std::move(next_arena);
            res = next;
            return;
        }

        // Tight-memory fallback: stage through anonymous mmap if direct allocation could not coexist.
        auto unmap = [bytes](void *p) { munmap(p, bytes); };
        std::unique_ptr<void, decltype(unmap)> copy(nullptr, unmap);
        if (bytes) {
            void *ptr = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (ptr == MAP_FAILED) throw std::bad_alloc();
            copy.reset(ptr);
            std::memcpy(ptr, res->data, bytes);
        }
        buf.reset();
        buf.reset(ggml_backend_alloc_ctx_tensors(next_arena.get(), saved_gpu));
        if (!buf) throw std::runtime_error("Cannot resize Metal expert pool");
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (bytes) std::memcpy(next->data, copy.get(), bytes);
        ar = std::move(next_arena);
        res = next;
    }

    bool expand_for_decode(size_t extra_state_bytes = 0) override {
        for(auto&sp:slot_pools)sp->recycling.reset();

        if (manual_slots || slot_pools.empty() || !saved_gpu || cap <= 0 || cap >= total)
            return false;
        for (auto &l : layers)
            l->finish_prefetch_gpu_map();

        size_t cur_pool_bytes = 0;
        size_t per_slot_all_pools = 0;
        size_t max_cap = size_t(total);
        for (const auto &sp_ptr : slot_pools) {
            const auto &sp = *sp_ptr;
            if (sp.gate_buf) cur_pool_bytes += ggml_backend_buffer_get_size(sp.gate_buf.get());
            if (sp.up_buf)   cur_pool_bytes += ggml_backend_buffer_get_size(sp.up_buf.get());
            if (sp.down_buf) cur_pool_bytes += ggml_backend_buffer_get_size(sp.down_buf.get());
            const auto &l0 = *layers[sp.member_layers.front()];
            const size_t sb = l0.gate.weight->nb[2] + l0.up.weight->nb[2] + l0.down.weight->nb[2];
            per_slot_all_pools += sp.member_layers.size() * sb;
            max_cap = std::min(max_cap, size_t{1024} / sp.member_layers.size());
        }
        if (!per_slot_all_pools) return false;

        ggml_backend_synchronize(saved_gpu);
        const size_t page = getpagesize();
        size_t free_now = 0, device_total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(saved_gpu), &free_now, &device_total);
        const size_t committed_total = saved_budget.committed(free_now);
        const size_t committed_non_pool = committed_total > cur_pool_bytes ? (committed_total - cur_pool_bytes) : 0;
        const size_t limit_rem = saved_budget.limit > committed_non_pool ? (saved_budget.limit - committed_non_pool) : 0;

        size_t avail = limit_rem;
        if (!saved_budget.user_specified) {
            // XNU reaps freed Prefill/staging IOGPU pages asynchronously, so querying vm.free_count
            // immediately after end_prefill() transiently under-counts the ~1.25 GiB just released.
            // Keep extra host daemon headroom on <=18 GiB unified-memory machines to avoid swap growth.
            size_t decode_ceiling = saved_budget.limit;
            if (startup_proven_limit) {
                if (saved_budget.physical <= (size_t{18} << 30)) {
                    constexpr size_t small_mac_cushion = size_t{384} << 20;
                    decode_ceiling = startup_proven_limit > small_mac_cushion
                                         ? (startup_proven_limit - small_mac_cushion)
                                         : startup_proven_limit;
                } else {
                    decode_ceiling = std::min(saved_budget.limit, add_bytes(startup_proven_limit, size_t{256} << 20));
                }
            }
            const size_t proven_rem = decode_ceiling > committed_non_pool ? (decode_ceiling - committed_non_pool) : 0;
            avail = std::min(limit_rem, startup_proven_limit
                                            ? proven_rem
                                            : add_bytes(metal_available(saved_gpu, page), cur_pool_bytes));
        }

        // Reserve decode plans + future KV growth + 128 MiB allocator alignment cushion
        const size_t reserve_decode = add_bytes(add_bytes(decode_graph_bytes, extra_state_bytes), size_t{128} << 20);
        if (avail <= reserve_decode) return false;
        const size_t pool_budget = avail - reserve_decode;

        const int target_cap = int(std::min(max_cap, pool_budget / per_slot_all_pools));
        // Hysteresis: only reallocate when gaining at least +6 slots/layer.
        if (target_cap < cap + 6) return false;

        // A failed partial resize invalidates tensor bindings. Only a fully rebound pool may serve another round.
        pool_resize_failed = true;

        struct PoolResizeJob {
            SlotPool *sp;
            int part;
            const Tensor *w;
            int new_s;
            int old_s;
            bool done;
        };
        std::vector<PoolResizeJob> jobs;
        jobs.reserve(slot_pools.size() * 3);
        for (auto &sp_ptr : slot_pools) {
            auto &sp = *sp_ptr;
            const int n_mem = int(sp.member_layers.size());
            const int old_s = sp.slots_count;
            const int new_s = std::min(1024, n_mem * target_cap);
            if (new_s <= old_s) continue;
            const auto &l0 = *layers[sp.member_layers.front()];
            jobs.push_back({&sp, 0, l0.gate.weight, new_s, old_s, false});
            jobs.push_back({&sp, 1, l0.up.weight,   new_s, old_s, false});
            jobs.push_back({&sp, 2, l0.down.weight, new_s, old_s, false});
        }

        // Process 2 pool matrices per wave (<= 550 MiB transient overlap -> zero swap pressure on 16 GiB Macs),
        // while using all 12 CPU threads to fault/copy pages across the pair and release old buffers in parallel.
        for (size_t base = 0; base < jobs.size(); base += 2) {
            const size_t batch = std::min<size_t>(2, jobs.size() - base);
            Arena next_arenas[2];
            Buffer direct_bufs[2];
            Tensor *next_tensors[2]{};
            size_t copy_bytes[2]{};
            const void *src_ptrs[2]{};

            struct AllocPairCtx {
                MetalExperts *self;
                PoolResizeJob *slice;
                Arena *arenas;
                Buffer *bufs;
                Tensor **tensors;
                size_t *bytes;
                const void **srcs;
            } actx{this, jobs.data() + base, next_arenas, direct_bufs, next_tensors, copy_bytes, src_ptrs};

            pool.run(batch, [](void *opaque, size_t idx) {
                auto &ac = *static_cast<AllocPairCtx *>(opaque);
                auto &jb = ac.slice[idx];

                SlotPool &sp = *jb.sp;
                PoolMapping &mapping = jb.part == 0 ? sp.gate_mapping : jb.part == 1 ? sp.up_mapping : sp.down_mapping;
                Tensor *current = jb.part == 0 ? sp.gate_res : jb.part == 1 ? sp.up_res : sp.down_res;
                prepare_pool_remap(&mapping, current, jb.w, jb.new_s);
                if (mapping.data) {
                    Arena &ar = jb.part == 0 ? sp.gate_arena : jb.part == 1 ? sp.up_arena : sp.down_arena;
                    Buffer &buf = jb.part == 0 ? sp.gate_buf : jb.part == 1 ? sp.up_buf : sp.down_buf;
                    Tensor *&res = jb.part == 0 ? sp.gate_res : jb.part == 1 ? sp.up_res : sp.down_res;
                    ac.self->resize_pool_matrix(ar, buf, res, jb.w, jb.new_s, jb.old_s, &mapping);
                    jb.done = true;
                    return;
                }
                Tensor *res = (jb.part == 0) ? sp.gate_res : (jb.part == 1) ? sp.up_res : sp.down_res;
                ac.bytes[idx] = size_t(jb.old_s) * jb.w->nb[2];
                ac.srcs[idx] = res->data;
                ac.arenas[idx] = arena(4 * ggml_tensor_overhead());
                ac.tensors[idx] = expert_planes::mark(ggml_new_tensor_3d(ac.arenas[idx].get(), jb.w->type, jb.w->ne[0], jb.w->ne[1], jb.new_s), ac.self->plane_layout);
                ac.bufs[idx].reset(ggml_backend_alloc_ctx_tensors(ac.arenas[idx].get(), ac.self->saved_gpu));
                if (ac.bufs[idx])
                    ggml_backend_buffer_set_usage(ac.bufs[idx].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }, &actx);

            constexpr size_t slices_per_mat = 6;
            struct CopyPairCtx {
                size_t batch;
                Buffer *bufs;
                Tensor **tensors;
                const void **srcs;
                size_t *bytes;
            } cpctx{batch, direct_bufs, next_tensors, src_ptrs, copy_bytes};

            pool.run(batch * slices_per_mat, [](void *opaque, size_t task) {
                const auto &cc = *static_cast<const CopyPairCtx *>(opaque);
                const size_t m = task / slices_per_mat;
                const size_t s = task % slices_per_mat;
                if (!cc.bufs[m] || !cc.bytes[m]) return;
                constexpr size_t page_sz = 16384;
                size_t b = (cc.bytes[m] * s / slices_per_mat) & ~(page_sz - 1);
                size_t e = (s + 1 == slices_per_mat) ? cc.bytes[m]
                                                     : ((cc.bytes[m] * (s + 1) / slices_per_mat) & ~(page_sz - 1));
                if (s == 0) b = 0;
                if (e > b)
                    std::memcpy(static_cast<char *>(cc.tensors[m]->data) + b,
                                static_cast<const char *>(cc.srcs[m]) + b, e - b);
            }, &cpctx);

            pool.run(batch, [](void *opaque, size_t idx) {
                auto &ac = *static_cast<AllocPairCtx *>(opaque);
                if (!ac.bufs[idx]) return;
                auto &jb = ac.slice[idx];
                SlotPool &sp = *jb.sp;
                Arena &ar   = (jb.part == 0) ? sp.gate_arena : (jb.part == 1) ? sp.up_arena : sp.down_arena;
                Buffer &buf = (jb.part == 0) ? sp.gate_buf   : (jb.part == 1) ? sp.up_buf   : sp.down_buf;
                Tensor *&res = (jb.part == 0) ? sp.gate_res  : (jb.part == 1) ? sp.up_res   : sp.down_res;
                buf = std::move(ac.bufs[idx]);
                ar = std::move(ac.arenas[idx]);
                res = ac.tensors[idx];
                jb.done = true;
            }, &actx);
        }

        // Serial mmap fallback for any matrix that could not coexist during parallel batch allocation.
        for (auto &jb : jobs) {
            if (jb.done) continue;
            SlotPool &sp = *jb.sp;
            if (jb.part == 0)
                resize_pool_matrix(sp.gate_arena, sp.gate_buf, sp.gate_res, jb.w, jb.new_s, jb.old_s, &sp.gate_mapping);
            else if (jb.part == 1)
                resize_pool_matrix(sp.up_arena,   sp.up_buf,   sp.up_res,   jb.w, jb.new_s, jb.old_s, &sp.up_mapping);
            else
                resize_pool_matrix(sp.down_arena, sp.down_buf, sp.down_res, jb.w, jb.new_s, jb.old_s, &sp.down_mapping);
            jb.done = true;
        }

        for (auto &sp_ptr : slot_pools) {
            auto &sp = *sp_ptr;
            const int n_mem = int(sp.member_layers.size());
            const int old_s = sp.slots_count;
            const int new_s = std::min(1024, n_mem * target_cap); // 1024 is shader/pool slot index ceiling
            if (new_s <= old_s) continue;

            sp.slots_count = new_s;
            sp.max_slots = std::max(sp.max_slots, new_s);
            sp.owners.resize(new_s, {-1, -1});

            const int per_layer_quota = new_s / n_mem;
            for (int li : sp.member_layers) {
                auto &ml = *layers[li];
                ml.slots_count = per_layer_quota;
                ml.gate.resident = sp.gate_res;
                ml.up.resident   = sp.up_res;
                ml.down.resident = sp.down_res;
                ml.scratch_victims.reserve(size_t(new_s) + 64);
            }
        }

        for (auto &l : layers)
            if (l->dynamic_cache)
                l->sync_gpu_lookup();

        pool_resize_failed = false;
        ggml_log_callback logger;
        void *user;
        ggml_log_get(&logger, &user);
        if (logger) {
            char line[96];
            std::snprintf(line, sizeof(line), "Metal decode slots=%d (prefill=%d)\n", target_cap, base_cap);
            logger(GGML_LOG_LEVEL_INFO, line, user);
        }
        cap = target_cap;
        return true;
    }

    bool shrink_for_prefill() override {

        if (pool_resize_failed) throw std::runtime_error("Metal expert pool resize failed; recreate the session");
        if (manual_slots || base_cap <= 0 || cap <= base_cap || slot_pools.empty()) return false;
        pool_resize_failed = true;
        const bool resized = pause_for_prefill(cap - base_cap) > base_cap;
        pool_resize_failed = false;
        return resized;
    }

    int pause_for_prefill(int trim_slots) override {
        for(auto&sp:slot_pools)sp->recycling.reset();
        const int floor = manual_slots ? 32 : base_cap;
        if (cap <= floor || trim_slots <= 0) return 0;
        const int next_cap = std::max(floor, cap - trim_slots);
        if (next_cap >= cap) return 0;
        const int saved = cap;
        if (!slot_pools.empty()) {
            ggml_backend_synchronize(saved_gpu);
            const int delta_per_layer = cap - next_cap;
            for (auto &sp_ptr : slot_pools) {
                auto &sp = *sp_ptr;
                for (int li : sp.member_layers)
                    layers[li]->finish_prefetch_gpu_map();
                const int min_pool = int(sp.member_layers.size()) * floor;
                const int new_slots = std::max(min_pool, sp.slots_count - int(sp.member_layers.size()) * delta_per_layer);
                if (new_slots >= sp.slots_count) continue;
                // Preserve each layer's share before keeping additional hot
                // experts. Cutting the physical tail can discard most of one
                // layer after cross-layer borrowing and inflate its cold bank.
                std::vector<int> ranked;
                for (int s = 0; s < sp.slots_count; ++s)
                    if (sp.owners[s].layer >= 0) ranked.push_back(s);
                std::sort(ranked.begin(), ranked.end(), [&](int a, int b) {
                    const auto oa = sp.owners[a], ob = sp.owners[b];
                    const auto &la = *layers[oa.layer], &lb = *layers[ob.layer];
                    if (la.frequency[oa.expert] != lb.frequency[ob.expert])
                        return la.frequency[oa.expert] > lb.frequency[ob.expert];
                    if (la.last_use[oa.expert] != lb.last_use[ob.expert])
                        return la.last_use[oa.expert] > lb.last_use[ob.expert];
                    return a < b;
                });
                std::vector<uint8_t> keep(sp.slots_count, 0);
                std::vector<int> per_layer(layers.size(), 0);
                int kept = 0;
                const int share = new_slots / int(sp.member_layers.size());
                for (int s : ranked) {
                    const int li = sp.owners[s].layer;
                    if (per_layer[li] >= share) continue;
                    keep[s] = 1; ++per_layer[li]; ++kept;
                }
                for (int s : ranked) {
                    if (kept >= new_slots) break;
                    if (!keep[s]) { keep[s] = 1; ++kept; }
                }
                for (int s = 0; s < sp.slots_count; ++s) {
                    const auto ow = sp.owners[s];
                    if (ow.layer < 0 || keep[s]) continue;
                    auto &l = *layers[ow.layer];
                    l.lookup[ow.expert] = -1;
                    --l.owned_slots;
                    sp.owners[s] = {-1, -1};
                }
                int hole = 0;
                for (int s = new_slots; s < sp.slots_count; ++s) {
                    if (!keep[s]) continue;
                    while (hole < new_slots && sp.owners[hole].layer >= 0) ++hole;
                    if (hole == new_slots) throw std::runtime_error("Invalid expert pool compaction");
                    const auto ow = sp.owners[s];
                    for (auto *matrix : {sp.gate_res, sp.up_res, sp.down_res}) {
                        auto *data = static_cast<char *>(matrix->data);
                        std::memcpy(data + size_t(hole) * matrix->nb[2],
                                    data + size_t(s) * matrix->nb[2], matrix->nb[2]);
                    }
                    sp.owners[hole] = ow;
                    sp.owners[s] = {-1, -1};
                    layers[ow.layer]->lookup[ow.expert] = hole;
                }
                for (int s = new_slots; s < sp.slots_count; ++s) {
                    const SlotOwner ow = sp.owners[s];
                    if (ow.layer >= 0) {
                        auto &ol = *layers[ow.layer];
                        ol.lookup[ow.expert] = -1;
                        --ol.owned_slots;
                    }
                }
                const auto &l0 = *layers[sp.member_layers[0]];
                resize_pool_matrix(sp.gate_arena, sp.gate_buf, sp.gate_res, l0.gate.weight, new_slots, new_slots, &sp.gate_mapping);
                resize_pool_matrix(sp.up_arena, sp.up_buf, sp.up_res, l0.up.weight, new_slots, new_slots, &sp.up_mapping);
                resize_pool_matrix(sp.down_arena, sp.down_buf, sp.down_res, l0.down.weight, new_slots, new_slots, &sp.down_mapping);
                sp.slots_count = new_slots;
                sp.owners.resize(new_slots);
                for (int li : sp.member_layers) {
                    auto &ml = *layers[li];
                    ml.slots_count = new_slots / int(sp.member_layers.size());
                    ml.gate.resident = sp.gate_res;
                    ml.up.resident = sp.up_res;
                    ml.down.resident = sp.down_res;
                    ml.sync_gpu_lookup();
                }
            }
            cap = next_cap;
            return saved;
        }
        for (auto &l : layers) {
            l->finish_prefetch_gpu_map();
            if (!l->dynamic_cache) continue;
            for (int s = next_cap; s < l->slots_count; ++s) {
                int old = l->slots[s];
                if (old >= 0) l->lookup[old] = -1;
            }
            const size_t gb = size_t(next_cap) * l->gate.weight->nb[2];
            const size_t ub = size_t(next_cap) * l->up.weight->nb[2];
            const size_t db = size_t(next_cap) * l->down.weight->nb[2];
            std::vector<char> sg(gb), su(ub), sd(db);
            std::memcpy(sg.data(), l->gate.resident->data, gb);
            std::memcpy(su.data(), l->up.resident->data, ub);
            std::memcpy(sd.data(), l->down.resident->data, db);
            l->resident_buf.reset();
            l->slots_count = next_cap;
            l->slots.resize(next_cap);
            l->arena_ctx = arena(8 * ggml_tensor_overhead());
            l->gate.resident = expert_planes::mark(ggml_new_tensor_3d(l->arena_ctx.get(), l->gate.weight->type,
                                                  l->gate.weight->ne[0], l->gate.weight->ne[1], next_cap), plane_layout);
            l->up.resident = expert_planes::mark(ggml_new_tensor_3d(l->arena_ctx.get(), l->up.weight->type,
                                                l->up.weight->ne[0], l->up.weight->ne[1], next_cap), plane_layout);
            l->down.resident = expert_planes::mark(ggml_new_tensor_3d(l->arena_ctx.get(), l->down.weight->type,
                                                  l->down.weight->ne[0], l->down.weight->ne[1], next_cap), plane_layout);
            l->resident_buf.reset(ggml_backend_alloc_ctx_tensors(l->arena_ctx.get(), saved_gpu));
            if (!l->resident_buf)
                throw std::runtime_error("Cannot reallocate trimmed Metal expert slots");
            ggml_backend_buffer_set_usage(l->resident_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            std::memcpy(l->gate.resident->data, sg.data(), gb);
            std::memcpy(l->up.resident->data, su.data(), ub);
            std::memcpy(l->down.resident->data, sd.data(), db);
            l->sync_gpu_lookup();
        }
        cap = next_cap;
        return saved;
    }

    void resume_after_prefill(int saved_slots, ggml_backend_t gpu) override {
        for(auto&sp:slot_pools)sp->recycling.reset();
        if (saved_slots <= cap) return;
        if (!slot_pools.empty()) {
            size_t free_ws = 0, total_ws = 0, cur_bytes = 0, max_bytes = 0;
            for (auto &sp_ptr : slot_pools) {
                auto &sp = *sp_ptr;
                for (int li : sp.member_layers)
                    layers[li]->finish_prefetch_gpu_map();
                const auto &l0 = *layers[sp.member_layers[0]];
                const size_t sb = l0.gate.weight->nb[2] + l0.up.weight->nb[2] + l0.down.weight->nb[2];
                cur_bytes += size_t(sp.slots_count) * sb;
                max_bytes += size_t(sp.max_slots) * sb;
            }
            ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free_ws, &total_ws);
            const size_t avail_for_l1 = free_ws + cur_bytes;
            if (!max_bytes || avail_for_l1 <= (size_t(384) << 20)) return;
            const size_t budget = avail_for_l1 - (size_t(384) << 20);
            const double scale = std::min(1.0, double(budget) / double(max_bytes));
            size_t total_restored_slots = 0, total_dyn_layers = 0;
            for (auto &sp_ptr : slot_pools) {
                auto &sp = *sp_ptr;
                const int keep = sp.slots_count;
                const int target_s = std::clamp(int(std::floor(sp.max_slots * scale)), keep, sp.max_slots);
                total_restored_slots += size_t(target_s);
                total_dyn_layers += sp.member_layers.size();
                if (target_s <= keep) continue;
                const auto &l0 = *layers[sp.member_layers[0]];
                resize_pool_matrix(sp.gate_arena, sp.gate_buf, sp.gate_res, l0.gate.weight, target_s, keep, &sp.gate_mapping);
                resize_pool_matrix(sp.up_arena, sp.up_buf, sp.up_res, l0.up.weight, target_s, keep, &sp.up_mapping);
                resize_pool_matrix(sp.down_arena, sp.down_buf, sp.down_res, l0.down.weight, target_s, keep, &sp.down_mapping);
                sp.slots_count = target_s;
                sp.owners.resize(target_s, {-1, -1});
                const int avg_l = std::max(32, target_s / int(sp.member_layers.size()));
                for (int li : sp.member_layers) {
                    auto &ml = *layers[li];
                    ml.slots_count = avg_l;
                    ml.gate.resident = sp.gate_res;
                    ml.up.resident = sp.up_res;
                    ml.down.resident = sp.down_res;
                    ml.sync_gpu_lookup();
                }
            }
            if (total_dyn_layers)
                cap = std::max(cap, int(total_restored_slots / total_dyn_layers));
            return;
        }
        size_t free_ws = 0, total_ws = 0, unpinned_per_slot = 0;
        for (auto &l : layers) {
            l->finish_prefetch_gpu_map();
            if (!l->dynamic_cache) continue;
            unpinned_per_slot += l->gate.weight->nb[2] + l->up.weight->nb[2] + l->down.weight->nb[2];
        }
        ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free_ws, &total_ws);
        int target_cap = saved_slots;
        const size_t avail_for_l1 = free_ws + size_t(cap) * unpinned_per_slot;
        if (unpinned_per_slot && avail_for_l1 > (size_t(384) << 20)) {
            int max_fit = int((avail_for_l1 - (size_t(384) << 20)) / unpinned_per_slot);
            target_cap = std::clamp(std::min(saved_slots, max_fit), 32, total);
        }
        if (target_cap <= cap) return;

        std::vector<char> sg, su, sd;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = *layers[i];
            if (!l.dynamic_cache) continue;
            const int keep = std::min(target_cap, l.slots_count);
            const size_t gs = l.gate.weight->nb[2], us = l.up.weight->nb[2], ds = l.down.weight->nb[2];
            sg.resize(size_t(keep) * gs);
            su.resize(size_t(keep) * us);
            sd.resize(size_t(keep) * ds);
            std::memcpy(sg.data(), l.gate.resident->data, sg.size());
            std::memcpy(su.data(), l.up.resident->data, su.size());
            std::memcpy(sd.data(), l.down.resident->data, sd.size());

            auto prev_slots = l.slots;
            l.resident_buf.reset();

            l.slots_count = target_cap;
            l.slots.assign(target_cap, -1);
            l.lookup.assign(total, -1);
            for (int s = 0; s < keep; ++s) {
                int e = prev_slots[s];
                l.slots[s] = e;
                if (e >= 0) l.lookup[e] = s;
            }

            l.arena_ctx = arena(8 * ggml_tensor_overhead());
            l.gate.resident = expert_planes::mark(ggml_new_tensor_3d(l.arena_ctx.get(), l.gate.weight->type,
                                                 l.gate.weight->ne[0], l.gate.weight->ne[1], target_cap), plane_layout);
            l.up.resident = expert_planes::mark(ggml_new_tensor_3d(l.arena_ctx.get(), l.up.weight->type,
                                               l.up.weight->ne[0], l.up.weight->ne[1], target_cap), plane_layout);
            l.down.resident = expert_planes::mark(ggml_new_tensor_3d(l.arena_ctx.get(), l.down.weight->type,
                                                 l.down.weight->ne[0], l.down.weight->ne[1], target_cap), plane_layout);
            l.resident_buf.reset(ggml_backend_alloc_ctx_tensors(l.arena_ctx.get(), gpu));
            if (!l.resident_buf)
                throw std::runtime_error("Cannot restore Metal expert slots after prefill");
            ggml_backend_buffer_set_usage(l.resident_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            std::memcpy(l.gate.resident->data, sg.data(), sg.size());
            std::memcpy(l.up.resident->data, su.data(), su.size());
            std::memcpy(l.down.resident->data, sd.data(), sd.size());

            int fill_e = 0;
            for (int s = keep; s < target_cap; ++s) {
                while (fill_e < total && l.lookup[fill_e] >= 0)
                    ++fill_e;
                if (fill_e < total) {
                    l.slots[s] = fill_e;
                    l.lookup[fill_e] = s;
                    l.gate.load_slot(shard_files, fill_e, s);
                    l.up.load_slot(shard_files, fill_e, s);
                    l.down.load_slot(shard_files, fill_e, s);
                    ++fill_e;
                }
            }
            l.sync_gpu_lookup();
        }
        cap = target_cap;
    }

    bool submit_async_ple_warm(const Weights &m, const Tensor &table, std::span<const int> rows) override {
        if (!ple_queue || !ple_group || layers.empty() || rows.empty())
            return false;
        wait_async_ple();
        async_warm_rows.assign(rows.begin(), rows.end());
        async_warm_ctx = {&m, &table, async_warm_rows.data(), async_warm_rows.size()};
        async_warm_pending.store(true, std::memory_order_release);
        dispatch_group_async_f(ple_group, ple_queue, &async_warm_ctx, run_async_ple_warm);
        return true;
    }

    bool submit_async_ple(const Weights &m, const Tensor &table, std::span<const int> rows,
                          Tensor *ple_in) override {
        if (!ple_queue || !ple_group || layers.empty() || !ple_in || !ple_in->data || rows.empty() || !storage)
            return false;
        wait_async_ple();
        async_ple_rows.assign(rows.begin(), rows.end());
        const uint64_t seq = sm_storage_arm_ple(storage.get(), ple_in->data);
        if (!seq) return false;
        async_ple_ctx = {&m, &table, ple_in->data, async_ple_rows.data(), async_ple_rows.size(), storage.get(), seq};
        async_ple_pending.store(true, std::memory_order_release);

        dispatch_group_async_f(ple_group, ple_queue, &async_ple_ctx, run_async_ple);
        return true;
    }

    void prepare() override {
        failure = {};
        {
            std::lock_guard lock(coord_mtx);
            round_active = true;
        }
        coord_cv.notify_one();
    }

    bool predicts(int i) const override {
        return prefetch_budget > 0 && i >= 0 && i < int(layers.size()) && layers[i]->dynamic_cache;
    }

    bool ranks_predictions(int rows) const override {
        return total == 256 && top == 8 && rows <= 8;
    }

    bool supports_shared_join(int rows) const override {
        return rows >= 1;
    }

    bool supports_direct_routed(int i, int rows) const override {
        if (i < 0 || i >= int(layers.size())) return false;
        const auto &l = *layers[i];
        return (l.dynamic_cache || l.slots_count == total) && cpu_cap == 0 && direct_rows(rows) &&
               top == 8 && l.supports_zero_spill && l.slots_count >= rows * top;
    }

    Tensor *begin(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights) override {
        return begin_predicted(c, i, x, ids, weights, nullptr, nullptr, nullptr);
    }

    Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights,
                            Tensor *prediction, Tensor *, Tensor *) override {
        auto &l = *layers.at(i);
        const int rows = int(x->ne[1]);
        const bool dedup_gpu = l.slots_count > 0 && dedup_rows(rows) && top == 8 && l.supports_zero_spill;
        const bool direct = supports_direct_routed(i, rows);
        const bool two_stage = direct && dedup_gpu && l.dynamic_cache;
        const bool gpu_stage1 = direct && top == 8 && (two_stage || !l.dynamic_cache);
        const bool pack_dedup = gpu_stage1 && dedup_gpu;
        const bool gpu_cold = dual_chunk_active && rows >= kDualMinChunkRows &&
                              l.dyn_ord >= 0 && l.staging_gate != nullptr;
        // Sizing plans have resident descriptors but no source weights.
        const bool host_grid = host_miss_grid && two_stage && plane_layout &&
                               l.gate.resident && l.down.resident &&
                               l.gate.resident->ne[1] == inner && l.down.resident->ne[1] == hidden;
        const int flags = (direct ? 1 : 0) | (two_stage ? 4 : 0) | (gpu_stage1 ? 8 : 0) |
                          (pack_dedup ? 16 : 0) | (gpu_cold ? 32 : 0) | (host_grid ? MetalMissGrid::flag : 0);
        if (prediction && !(prediction->type == GGML_TYPE_F32 && prediction->nb[0] == sizeof(float) &&
                            prediction->nb[1] % sizeof(float) == 0) &&
            !ggml_is_contiguous(prediction)) {
            prediction = ggml_cont(c, prediction);
        }
        Tensor *inputs[]{x, ids, weights, prediction};
        const int nargs = prediction ? 4 : 3;
        const int out_rows = host_grid ? 3 * expert_job_storage_rows(rows) + (MetalMissGrid::words(rows) + 7) / 8 :
            two_stage ? 5 * expert_job_storage_rows(rows) : (dedup_gpu ? (3 * rows) : (gpu_cold ? (2 * rows) : rows));
        return dispatch(c, l, SM_EXPERT_BEGIN, GGML_TYPE_I32, top, out_rows,
                        inputs, nargs, hidden, top, flags);
    }

    Tensor *direct_routed(ggml_context *c, ggml_backend_sched_t sched, ggml_backend_t gpu,
                          ggml_cgraph *graph, Tensor *routed, Tensor *weights,
                          Tensor *shared_down, Tensor *shared_gate, Tensor *&scratch) override {
        sm_expert_job *job;
        std::memcpy(&job, routed->op_params + 10, sizeof(job));
        auto &l = *static_cast<Layer *>(job->layer);
        auto *x = routed->src[0];
        const int rows = int(x->ne[1]);
        if (!ggml_is_contiguous(x)) return nullptr;
        if(expert_planes::marked(l.gate.resident)){
            if(auto *mixed=metal_hc_expert_half(c,x)) x=mixed;
            if(x->ne[1]<8)x=ggml_pad(c,x,0,8-x->ne[1],0,0);
            if(x->type!=GGML_TYPE_F16)x=ggml_cast(c,x,GGML_TYPE_F16);
        }

        const bool gpu_stage1 = (routed->op_params[9] & 8) != 0;
        if (!gpu_stage1) {
            Tensor *ready_inputs[]{routed, shared_down, shared_gate};
            auto *ready = dispatch(c, l, SM_EXPERT_READY, GGML_TYPE_I32, 1, 1, ready_inputs,
                                   shared_gate ? 3 : 2, hidden, top);
            ggml_backend_sched_set_tensor_backend(sched, ready, gpu);
            ggml_build_forward_expand(graph, ready);
        }

        auto *slots_2d = routed->ne[1] == rows
                             ? routed
                             : ggml_view_2d(c, routed, top, rows, top * sizeof(int), 0);
        if (dedup_rows(rows) && (routed->op_params[9] & 4)) {
            const int jobs = rows * top;
            auto *hit_jobs_2d = ggml_view_2d(c, routed, 2, jobs, 2 * sizeof(int), jobs * sizeof(int));
            const auto offset = 3 * expert_job_storage_rows(rows) * top * sizeof(int);
            auto *miss_jobs_2d = (routed->op_params[9] & MetalMissGrid::flag)
                ? ggml_view_2d(c, routed, 4, jobs + MetalMissGrid::grids, 4 * sizeof(int), offset)
                : ggml_view_2d(c, routed, 2, jobs, 2 * sizeof(int), offset);
            auto *mid1 = metal_gate_up(c, l.gate.resident, l.up.resident, x, slots_2d, nullptr, hit_jobs_2d);
            if (!mid1) return nullptr;
            ggml_backend_sched_set_tensor_backend(sched, mid1, gpu);
            auto *down1 = metal_down_exps(c, l.down.resident, mid1, hit_jobs_2d, true, &scratch);
            if (!down1) return nullptr;
            ggml_backend_sched_set_tensor_backend(sched, down1, gpu);
            ggml_build_forward_expand(graph, down1);

            Tensor *done_inputs[4]{down1, routed, nullptr, nullptr};
            int n_done = 2;
            if (gpu_stage1) {
                if (shared_down) done_inputs[n_done++] = shared_down;
                if (shared_gate) done_inputs[n_done++] = shared_gate;
            }
            // A GPU-published SSD route and its completion share one sequence.
            // The keepalive may start once the host can see that route.
            const bool ordered = gpu_stage1 && (routed->op_params[9] & MetalMissGrid::flag);
            auto *done_wait = dispatch(c, l, SM_EXPERT_DONE, GGML_TYPE_I32, 1, 1, done_inputs, n_done,
                                       hidden, top, int(ordered));
            ggml_backend_sched_set_tensor_backend(sched, done_wait, gpu);
            ggml_build_forward_expand(graph, done_wait);

            auto *mid2 = metal_gate_up_inplace(c, mid1, l.gate.resident, l.up.resident, x, slots_2d, miss_jobs_2d,
                                               done_wait);
            if (!mid2) return nullptr;
            ggml_backend_sched_set_tensor_backend(sched, mid2, gpu);
            auto *down2 = metal_down_exps_inplace(c, down1, l.down.resident, mid2, miss_jobs_2d, &scratch);
            if (!down2) return nullptr;
            ggml_backend_sched_set_tensor_backend(sched, down2, gpu);
            return metal_expert_sum(c, down2, weights, shared_down, nullptr);
        }

        Tensor *jobs_2d = (dedup_rows(rows) && routed->ne[1] == 3 * rows)
                              ? ggml_view_2d(c, routed, 2, rows * top, 2 * sizeof(int), rows * top * sizeof(int))
                              : nullptr;
        auto *mid = metal_gate_up(c, l.gate.resident, l.up.resident, x, slots_2d, nullptr, jobs_2d);
        if (!mid) return nullptr;
        ggml_backend_sched_set_tensor_backend(sched, mid, gpu);
        auto *down = metal_down_exps(c, l.down.resident, mid, jobs_2d ? jobs_2d : slots_2d, jobs_2d != nullptr);
        if (!down) return nullptr;
        ggml_backend_sched_set_tensor_backend(sched, down, gpu);
        return metal_expert_sum(c, down, weights, shared_down, nullptr);
    }

    Tensor *finish_gated(ggml_context *c, Tensor *routed, Tensor *shared_down, Tensor *shared_gate,
                         Tensor *, Tensor **prefill_scratch) override {
        sm_expert_job *job;
        std::memcpy(&job, routed->op_params + 10, sizeof(job));
        auto &l = *static_cast<Layer *>(job->layer);
        auto *x = routed->src[0];
        const int rows = int(x->ne[1]);

        if (shared_gate && (shared_gate->type != GGML_TYPE_F32 || shared_gate->ne[0] != 1 ||
                            shared_gate->ne[1] != rows || shared_gate->nb[0] != sizeof(float))) {
            shared_down = ggml_mul(c, shared_down, ggml_sigmoid(c, ggml_is_contiguous(shared_gate)
                                                                       ? shared_gate
                                                                       : ggml_cont(c, shared_gate)));
            shared_gate = nullptr;
        }
        if (!ggml_is_contiguous(shared_down))
            shared_down = ggml_cont(c, shared_down);

        const bool gpu_cold = (routed->op_params[9] & 32) != 0 && l.staging_gate != nullptr;
        const bool full_pinned = !gpu_cold && l.slots_count == total;
        const bool plane_prefill=expert_planes::marked(l.gate.resident)&&expert_planes::marked(l.down.resident);
        if (prefill_scratch && rows >= (plane_prefill?1:256) && top == 8 && l.supports_zero_spill &&
            (gpu_cold || full_pinned || plane_prefill) && sm_device_has_mpp_k4()) {
            auto *done_routed = ggml_custom_inplace(c, routed, nullptr, 0, require_gpu, 1, nullptr);
            done_routed->src[0] = routed;
            done_routed->src[1] = shared_down;
            done_routed->src[2] = shared_gate;
            done_routed->op_params[6] = plane_prefill&&!gpu_cold&&!full_pinned ? SM_EXPERT_READY : SM_EXPERT_DONE;
            done_routed->op_params[7] = hidden;
            done_routed->op_params[8] = top;
            auto *job_ptr = &l.job;
            std::memcpy(done_routed->op_params + 10, &job_ptr, sizeof(job_ptr));
            done_routed->op_params[14] = QWENEDGE_METAL_TAG;

            if (auto *mpp_out = metal_moe_prefill(
                    c, *prefill_scratch, x, routed->src[1], routed->src[2],
                    l.slots_count ? l.gate.resident : nullptr,
                    l.slots_count ? l.up.resident   : nullptr,
                    l.slots_count ? l.down.resident : nullptr,
                    shared_down, shared_gate, done_routed,
                    gpu_cold ? l.staging_gate : nullptr,
                    gpu_cold ? l.staging_up   : nullptr,
                    gpu_cold ? l.staging_down : nullptr,
                    gpu_cold ? 2 : 1)) {
                if(plane_prefill&&!gpu_cold&&!full_pinned){
                    Tensor *inputs[]{routed,mpp_out};
                    return dispatch(c,l,SM_EXPERT_END,GGML_TYPE_F32,hidden,rows,inputs,2,hidden,top,2);
                }
                return mpp_out;
            }
        }
        if(plane_prefill)
            throw std::runtime_error("No supported expert plane execution path for this graph");
        auto make_cold_ready = [&](Tensor *dep0, Tensor *dep1) {
            auto *cold_view = ggml_view_2d(c, routed, top, rows, top * sizeof(int),
                                           size_t(rows) * top * sizeof(int));
            auto *cr = ggml_custom_inplace(c, cold_view, nullptr, 0, require_gpu, 1, nullptr);
            cr->src[0] = cold_view;
            cr->src[1] = dep0;
            cr->src[2] = dep1;
            cr->op_params[6] = SM_EXPERT_DONE;
            cr->op_params[7] = hidden;
            cr->op_params[8] = top;
            auto *job_ptr = &l.job;
            std::memcpy(cr->op_params + 10, &job_ptr, sizeof(job_ptr));
            cr->op_params[14] = QWENEDGE_METAL_TAG;
            return cr;
        };

        if (!l.slots_count) {
            if (gpu_cold) {
                auto *in = ggml_reshape_3d(c, x, hidden, 1, rows);
                auto *cold_ready = make_cold_ready(shared_down, nullptr);
                auto *gc = ggml_mul_mat_id(c, l.staging_gate, in, cold_ready);
                auto *uc = ggml_mul_mat_id(c, l.staging_up, in, cold_ready);
                auto *down_cold = ggml_mul_mat_id(c, l.staging_down, ggml_swiglu_split(c, gc, uc), cold_ready);
                if (shared_gate) {
                    Tensor *inputs[]{routed, shared_down, shared_gate, down_cold};
                    return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, inputs,
                                    4, hidden, top, /*flags=*/4);
                }
                Tensor *inputs[]{routed, shared_down, down_cold};
                return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, inputs,
                                3, hidden, top, /*flags=*/4);
            }
            Tensor *inputs[]{routed, shared_down, shared_gate};
            return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, inputs,
                            shared_gate ? 3 : 2, hidden, top, /*flags=*/2);
        }

        Tensor *ready_inputs[]{routed, shared_down, shared_gate};
        auto *ready = dispatch(c, l, SM_EXPERT_READY, GGML_TYPE_I32, 1, 1, ready_inputs,
                               shared_gate ? 3 : 2, hidden, top);

        auto *slots_2d = routed->ne[1] == rows
                             ? routed
                             : ggml_view_2d(c, routed, top, rows, top * sizeof(int), 0);
        Tensor *down = nullptr;
        if (direct_rows(rows) && top == 8 && l.supports_zero_spill && ggml_is_contiguous(x)) {
            Tensor *jobs_2d = (dedup_rows(rows) && routed->ne[1] == 3 * rows)
                                  ? ggml_view_2d(c, routed, 2, rows * top, 2 * sizeof(int), rows * top * sizeof(int))
                                  : nullptr;
            if (auto *mid = metal_gate_up(c, l.gate.resident, l.up.resident, x, slots_2d, nullptr, jobs_2d))
                down = metal_down_exps(c, l.down.resident, mid, jobs_2d ? jobs_2d : slots_2d, jobs_2d != nullptr);
        }
        if (!down) {
            auto *in = ggml_reshape_3d(c, x, hidden, 1, rows);
            auto *gate_out = ggml_mul_mat_id(c, l.gate.resident, in, slots_2d);
            auto *up_out = ggml_mul_mat_id(c, l.up.resident, in, slots_2d);
            down = ggml_mul_mat_id(c, l.down.resident, ggml_swiglu_split(c, gate_out, up_out), slots_2d);
        }

        if (gpu_cold) {
            auto *in = ggml_reshape_3d(c, x, hidden, 1, rows);
            auto *cold_ready = make_cold_ready(down, ready);
            auto *gc = ggml_mul_mat_id(c, l.staging_gate, in, cold_ready);
            auto *uc = ggml_mul_mat_id(c, l.staging_up, in, cold_ready);
            auto *down_cold = ggml_mul_mat_id(c, l.staging_down, ggml_swiglu_split(c, gc, uc), cold_ready);
            if (shared_gate) {
                Tensor *end_inputs[]{ready, down, routed, shared_down, shared_gate, down_cold};
                return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, end_inputs,
                                6, hidden, top, 1 | 4);
            }
            Tensor *end_inputs[]{ready, down, routed, shared_down, down_cold};
            return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, end_inputs,
                            5, hidden, top, 1 | 4);
        }

        const bool need_done = !(direct_rows(rows) && cpu_cap == 0 && l.slots_count >= rows * top);
        Tensor *end_inputs[]{ready, down, routed, shared_down, shared_gate};
        return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, end_inputs,
                        shared_gate ? 5 : 4, hidden, top, 1 | (need_done ? 2 : 0));
    }

    Tensor *finish(ggml_context *c, Tensor *routed, Tensor *shared) override {
        return finish_gated(c, routed, shared, nullptr, nullptr, nullptr);
    }

    int resident_slots() const override { return cap; }
    void decode_io(bool enabled) override {
        shard_files.decode_io(enabled);
        if(enabled && cpu_cap==0){
            for(auto&l:layers)l->finish_prefetch_gpu_map();
            for(auto&ptr:slot_pools){auto&sp=*ptr;sp.recycle_serial=1;
                sp.recycling=std::make_unique<SlotRecycler>(sp.slots_count);
                for(int slot=0;slot<sp.slots_count;++slot){const auto owner=sp.owners[slot];
                    const uint64_t key=owner.layer<0?UINT64_MAX-uint64_t(slot):(uint64_t(owner.layer)<<32)|uint32_t(owner.expert);
                    if(sp.recycling->claim(key,1,true)!=uint32_t(slot))throw std::runtime_error("Expert ARC initialization order");
                }
                for(int slot=0;slot<sp.slots_count;++slot)if(sp.owners[slot].layer<0)sp.recycling->free(slot);
            }
        }else for(auto&sp:slot_pools)sp->recycling.reset();
    }
    void live_rows(int n) override {
        for (auto &l : layers)
            l->job.live = n;
    }

    void check() const override {
        wait_async_ple();
        {
            std::lock_guard lock(coord_mtx);
            const_cast<MetalExperts *>(this)->round_active = false;
        }
        for (const auto &l : layers)
            if (l->dynamic_cache && !l->prefetch_transfers.empty())
                l->finish_prefetch_gpu_map();
        if (failure)
            std::rethrow_exception(failure);
    }

    void stats(qwenedge_result &r) const override {
        r.cpu_assignments = cpu_jobs;
        r.gpu_assignments = gpu_jobs;
    }

    void warm_hot_layer_async(int max_vic = 5, bool free_only = false, int min_layer = 0) {
        if (!prefetcher || slot_pools.empty()) return;
        if (free_only && !prefetcher->is_idle()) return;
        const int n_layers = int(layers.size());
        const int start_cursor = min_layer > 0 ? min_layer : warm_layer_cursor;
        const int max_steps = min_layer > 0 ? (n_layers - min_layer) : n_layers;
        for (int step = 0; step < max_steps; ++step) {
            const int li = (start_cursor + step) % n_layers;
            auto &l = *layers[li];
            if (!l.dynamic_cache || !l.pool_ref || l.prefill_hits.empty()) continue;
            if (free_only && l.is_prefetch_busy()) continue;
            l.finish_prefetch_gpu_map();
            SlotPool &sp = *l.pool_ref;

            // Collect free {-1, -1} slots first, then (when !free_only) this layer's own dead-cold slots.
            int victims[8];
            int n_vic = 0;
            const int cap_vic = std::min(8, max_vic);
            for (int s = 0; s < sp.slots_count && n_vic < cap_vic; ++s) {
                if (sp.owners[s].layer < 0)
                    victims[n_vic++] = s;
            }
            if (!free_only) {
                for (int s = 0; s < sp.slots_count && n_vic < cap_vic; ++s) {
                    if (sp.owners[s].layer == li) {
                        const int oe = sp.owners[s].expert;
                        if (oe >= 0 && l.frequency[oe] == 0 && l.last_use[oe] == 0 && l.prefill_hits[oe] == 0)
                            victims[n_vic++] = s;
                    }
                }
            }
            if (n_vic == 0) continue;

            // Pick top non-resident prompt-hot experts for layer li.
            int cands[256];
            int n_cand = 0;
            for (int e = 0; e < total && n_cand < 256; ++e) {
                if (l.lookup[e] < 0 && l.prefill_hits[e] >= 2)
                    cands[n_cand++] = e;
            }
            if (n_cand == 0) continue;

            const int k_load = std::min(n_vic, n_cand);
            std::partial_sort(cands, cands + k_load, cands + n_cand, [&](int a, int b) {
                if (l.prefill_hits[a] != l.prefill_hits[b]) return l.prefill_hits[a] > l.prefill_hits[b];
                return a < b;
            });

            l.prefetch_transfers.clear();
            const int use_epoch = std::max(1, l.epoch);
            for (int k = 0; k < k_load; ++k) {
                const int dst = victims[k];
                const int src = cands[k];
                const SlotOwner old = sp.owners[dst];
                // Prompt-hot read-ahead claims an explicit cold slot outside
                // plan_layer_cache. Keep its ARC identity in the same update.
                if(sp.recycling){
                    sp.recycling->assign(dst,(uint64_t(li)<<32)|uint32_t(src),++sp.recycle_serial,true);
                }
                if (old.layer >= 0) {
                    auto &ol = *layers[old.layer];
                    ol.lookup[old.expert] = -1;
                    if (ol.gpu_lookup) ol.gpu_lookup[old.expert] = -1;
                    --ol.owned_slots;
                }
                sp.owners[dst] = {int16_t(li), int16_t(src)};
                l.lookup[src] = dst;
                ++l.owned_slots;
                l.frequency[src] = int(std::min<uint32_t>(8, (l.prefill_hits[src] + 3) / 4));
                l.last_use[src] = use_epoch;
                l.prefetch_transfers.push_back({src, dst});
            }
            if (min_layer == 0)
                warm_layer_cursor = (li + 1) % n_layers;
            prefetcher->submit(l);
            return;
        }
    }

    void place(const qwenedge_callbacks &cb, int round) override {
        if (!cb.place) {
            if (round >= 1) warm_hot_layer_async();
            return;
        }
        if (!cap || !slot_pools.empty())
            return;
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &l = *layers[i];
            l.finish_prefetch_gpu_map();
            if (!l.slots_count) continue;
            auto next = l.slots;
            cb.place(cb.user, round, int(i), next.data(), next.size());
            if (next == l.slots)
                continue;
            std::vector<int> lookup(total, -1);
            for (int slot = 0; slot < l.slots_count; ++slot) {
                int id = next[slot];
                if (id == -1) continue;
                if (id < 0 || id >= total || lookup[id] >= 0)
                    throw std::runtime_error("Invalid expert slot assignment");
                lookup[id] = slot;
            }
            for (int j = 0; j < l.slots_count; ++j)
                if (next[j] >= 0 && next[j] != l.slots[j])
                    for (auto *m : {&l.gate, &l.up, &l.down})
                        m->load_slot(shard_files, next[j], j);
            l.slots.swap(next);
            l.lookup.swap(lookup);
            l.sync_gpu_lookup();
        }
    }
};

} // namespace

std::unique_ptr<Experts> make_metal_experts(const Weights &m, ggml_backend_t gpu, int cap, int threads,
                                            int rows, bool movable, int prefetch, int cpu_cap,
                                            bool staging, const MeasureExpertGraphs &measure, const ExpertBudget &budget,
                                            bool build_miss_grid) {
    return std::make_unique<MetalExperts>(m, gpu, cap, threads, rows, movable, prefetch, cpu_cap, staging, measure, budget, build_miss_grid);
}

} // namespace qwenedge::native
