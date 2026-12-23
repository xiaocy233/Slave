#pragma once
#include "../nvme_fence.hpp"
#include "model/expert_planes.hpp"
#include "../slot_recycler.hpp"
#include "../experts.hpp"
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
#include <sys/uio.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <thread>
#include <unistd.h>

namespace qwenedge::native::metal {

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

    bool read_aligned_v3(int shard, size_t offset, void *d0, size_t l0, void *d1, size_t l1, void *d2, size_t l2) {
        if (shard < 0 || size_t(shard) >= shards.size()) return false;
        const auto &fds = shards[shard].fds;
        const int slot = int(rr.fetch_add(1, std::memory_order_relaxed) % fds_per_shard);
        const int fd = fds[slot] >= 0 ? fds[slot] : fds[0];
        struct iovec iov[3] = {{d0, l0}, {d1, l1}, {d2, l2}};
        size_t total = l0 + l1 + l2;
        size_t done = 0;
        while (done < total) {
            int start = 0;
            size_t rem = done;
            while (start < 3 && rem >= iov[start].iov_len) {
                rem -= iov[start].iov_len;
                ++start;
            }
            struct iovec cur[3];
            int cnt = 0;
            for (int k = start; k < 3; ++k) {
                cur[cnt].iov_base = static_cast<char *>(iov[k].iov_base) + (k == start ? rem : 0);
                cur[cnt].iov_len  = iov[k].iov_len - (k == start ? rem : 0);
                ++cnt;
            }
            ssize_t n = preadv(fd, cur, cnt, off_t(offset + done));
            if (n > 0) done += size_t(n);
            else if (n == 0 || errno != EINTR) return false;
        }
        return true;
    }

    bool read_aligned(int shard, size_t offset, void *dst, size_t bytes) {
        if (bytes == 0) return true;
        if (shard < 0 || size_t(shard) >= shards.size()) return false;
        const auto &fds = shards[shard].fds;
        const int slot = int(rr.fetch_add(1, std::memory_order_relaxed) % fds_per_shard);
        const int fd = fds[slot] >= 0 ? fds[slot] : fds[0];
        return pread_full(fd, static_cast<char *>(dst), bytes, offset);
    }
    const std::string &path_of(int shard) const { return shards.at(size_t(shard)).path; }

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

struct Layer;

struct SlotOwner {
    int16_t layer = -1;
    int16_t expert = -1;
};

struct Transfer {
    int expert;
    int slot;
    bool aborted = false;
    SlotOwner prev_owner{-1, -1};
    Layer *prev_layer_ptr = nullptr;
    uint8_t prev_prob = 0;
    int prev_prob_epoch = 0;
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
    std::array<uint8_t, 4096> slot_prob{};
    std::array<int, 4096> slot_prob_epoch{};
    std::array<std::atomic<uint8_t>, 4096> slot_inflight{};
    std::array<std::atomic<uint8_t>, 4096> slot_urgent{};
    std::array<float, 4096> slot_belady0{};
    std::array<float, 4096> slot_belady1{};
    std::array<uint64_t, 4096> slot_belady_tag{};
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
    uint32_t belady_ver = 1;
    int dyn_ord = -1;
    int staging_slots = 0;
    bool dynamic_cache = false;
    bool supports_zero_spill = false;
    Arena arena_ctx;
    Buffer resident_buf;
    Matrix gate, up, down;
    int v2_shard = -1;
    uint64_t v2_offset = 0, v2_stride = 0;
    uint32_t v2_gate_bytes = 0, v2_up_bytes = 0, v2_down_bytes = 0;
    Tensor *staging_gate = nullptr, *staging_up = nullptr, *staging_down = nullptr;
    std::vector<int> cold_rank;
    std::vector<ColdSpan> cold_spans;
    int *gpu_lookup = nullptr;
    std::vector<int> slots, lookup;
    std::vector<uint32_t> prefill_hits;
    std::vector<int> frequency, last_use, last_routed;
    std::vector<float> lrfu_score, lrfu_slow, lrfu_prior;
    bool lrfu_seeded = false;
    std::vector<int> scratch_victims;
    std::vector<Transfer> demand_transfers, prefetch_transfers;
    int epoch = 0;
    int pa_last_exps[4]{};
    int pa_last_cnt = 0;
    int pa_suppressed = 0;
    float pa_ema_hits = 0.0f;
    float pa_ema_sent = 0.0f;
    std::mutex prefetch_mtx;
    std::condition_variable prefetch_cv;
    bool prefetch_busy = false;
    std::atomic<bool> prefetch_busy_fast{false};
    sm_expert_job job{};

    void load_expert_v2_part6(ShardFiles &files, int expert, int slot, int part) const {
        char *dsts[3] = {
            static_cast<char *>(gate.resident->data) + size_t(slot) * v2_gate_bytes,
            static_cast<char *>(up.resident->data)   + size_t(slot) * v2_up_bytes,
            static_cast<char *>(down.resident->data) + size_t(slot) * v2_down_bytes
        };
        const size_t lens[3] = { v2_gate_bytes, v2_up_bytes, v2_down_bytes };
        const size_t offs[3] = {
            v2_offset + size_t(expert) * v2_stride,
            v2_offset + size_t(expert) * v2_stride + v2_gate_bytes,
            v2_offset + size_t(expert) * v2_stride + v2_gate_bytes + v2_up_bytes
        };
        const int mat = part / 2;
        const int sub = part & 1;
        const size_t h = (lens[mat] / 2) & ~size_t(4095);
        const size_t len = (sub == 0) ? h : (lens[mat] - h);
        const size_t sub_off = (sub == 1) ? h : 0;
        char *dst = dsts[mat] + sub_off;
        if (((len | reinterpret_cast<uintptr_t>(dst)) & 4095u) == 0) {
            if (files.read_aligned(v2_shard, offs[mat] + sub_off, dst, len)) return;
        }
        if (part == 0) load_expert_v2(files, expert, slot);
    }

    void load_expert_v2(ShardFiles &files, int expert, int slot) const {
        char *g_dst = static_cast<char *>(gate.resident->data) + size_t(slot) * v2_gate_bytes;
        char *u_dst = static_cast<char *>(up.resident->data)   + size_t(slot) * v2_up_bytes;
        char *d_dst = static_cast<char *>(down.resident->data) + size_t(slot) * v2_down_bytes;
        const size_t off = v2_offset + size_t(expert) * v2_stride;
        if (((v2_gate_bytes | v2_up_bytes | v2_down_bytes) & 4095u) == 0 &&
            ((reinterpret_cast<uintptr_t>(g_dst) | reinterpret_cast<uintptr_t>(u_dst) | reinterpret_cast<uintptr_t>(d_dst)) & 4095u) == 0) {
            if (files.read_aligned_v3(v2_shard, off, g_dst, v2_gate_bytes, u_dst, v2_up_bytes, d_dst, v2_down_bytes))
                return;
        }
        struct AlignedV2Buf {
            char *ptr = nullptr;
            size_t cap = 0;
            ~AlignedV2Buf() { std::free(ptr); }
            char *ensure(size_t need) {
                if (need <= cap) return ptr;
                void *p = nullptr;
                const size_t ncap = (need + 16383) & ~size_t(16383);
                if (posix_memalign(&p, 16384, ncap) != 0) throw std::bad_alloc();
                std::free(ptr);
                ptr = static_cast<char *>(p);
                cap = ncap;
                return ptr;
            }
        };
        thread_local AlignedV2Buf tls;
        char *buf = tls.ensure(v2_stride);
        if (!files.read_aligned(v2_shard, off, buf, v2_stride))
            throw std::runtime_error("Failed reading expert plane v2 cache");
        std::memcpy(g_dst, buf, v2_gate_bytes);
        std::memcpy(u_dst, buf + v2_gate_bytes, v2_up_bytes);
        std::memcpy(d_dst, buf + v2_gate_bytes + v2_up_bytes, v2_down_bytes);
    }

    void load_expert_v2_part(ShardFiles &files, int expert, int slot, int part) const {
        char *dst = (part == 0) ? (static_cast<char *>(gate.resident->data) + size_t(slot) * v2_gate_bytes)
                  : (part == 1) ? (static_cast<char *>(up.resident->data)   + size_t(slot) * v2_up_bytes)
                                : (static_cast<char *>(down.resident->data) + size_t(slot) * v2_down_bytes);
        const size_t len = (part == 0) ? v2_gate_bytes : (part == 1) ? v2_up_bytes : v2_down_bytes;
        const size_t part_off = (part == 0) ? 0 : (part == 1) ? v2_gate_bytes : (v2_gate_bytes + v2_up_bytes);
        const size_t off = v2_offset + size_t(expert) * v2_stride + part_off;
        if ((len & 4095u) == 0 && (reinterpret_cast<uintptr_t>(dst) & 4095u) == 0) {
            if (files.read_aligned(v2_shard, off, dst, len)) return;
        }
        struct AlignedPartBuf {
            char *ptr = nullptr;
            size_t cap = 0;
            ~AlignedPartBuf() { std::free(ptr); }
            char *ensure(size_t need) {
                if (need <= cap) return ptr;
                void *p = nullptr;
                const size_t ncap = (need + 16383) & ~size_t(16383);
                if (posix_memalign(&p, 16384, ncap) != 0) throw std::bad_alloc();
                std::free(ptr);
                ptr = static_cast<char *>(p);
                cap = ncap;
                return ptr;
            }
        };
        thread_local AlignedPartBuf tls;
        const size_t aligned_len = (len + 4095u) & ~size_t(4095u);
        char *buf = tls.ensure(aligned_len);
        if (!files.read_aligned(v2_shard, off, buf, aligned_len))
            throw std::runtime_error("Failed reading expert plane v2 part");
        std::memcpy(dst, buf, len);
    }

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
            for (const auto &tr : prefetch_transfers) {
                if (tr.aborted) {
                    if (lookup[tr.expert] == tr.slot) lookup[tr.expert] = -1;
                    if (gpu_lookup && gpu_lookup[tr.expert] == tr.slot) gpu_lookup[tr.expert] = -1;
                    if (pool_ref && tr.slot >= 0 && tr.slot < pool_ref->slots_count) {
                        auto &ow = pool_ref->owners[tr.slot];
                        if (ow.layer == index && ow.expert == tr.expert) {
                            --owned_slots;
                            ++belady_ver;
                            if (tr.prev_layer_ptr && tr.prev_owner.layer >= 0 && tr.prev_owner.expert >= 0 &&
                                tr.prev_layer_ptr->lookup[tr.prev_owner.expert] < 0) {
                                ow = tr.prev_owner;
                                pool_ref->slot_prob[tr.slot] = tr.prev_prob;
                                pool_ref->slot_prob_epoch[tr.slot] = tr.prev_prob_epoch;
                                pool_ref->slot_belady_tag[tr.slot] = 0;
                                tr.prev_layer_ptr->lookup[tr.prev_owner.expert] = tr.slot;
                                if (tr.prev_layer_ptr->gpu_lookup)
                                    tr.prev_layer_ptr->gpu_lookup[tr.prev_owner.expert] = tr.slot;
                                ++tr.prev_layer_ptr->owned_slots;
                                ++tr.prev_layer_ptr->belady_ver;
                            } else {
                                ow = {-1, -1};
                                pool_ref->slot_prob[tr.slot] = 0;
                                pool_ref->slot_prob_epoch[tr.slot] = 0;
                                pool_ref->slot_belady_tag[tr.slot] = 0;
                            }
                        }
                    }
                } else if (gpu_lookup && lookup[tr.expert] == tr.slot) {
                    gpu_lookup[tr.expert] = tr.slot;
                }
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

class PrefetchWorker {
    ShardFiles &files;
    CpuPool io_pool;
    std::thread worker;
    std::mutex mtx;
    std::condition_variable cv;
    Layer *pending_layer = nullptr;
    std::vector<Layer *> pending_batch;
    std::atomic<bool> active{false};
    std::atomic<bool> cancel_batch{false};
    bool stopping = false;

    struct BatchTask {
        Layer *layer;
        size_t tr_idx;
    };
    struct BatchCtx {
        ShardFiles &files;
        const BatchTask *items;
    };
    static void copy_batch_item(void *opaque, size_t task) {
        auto &ctx = *static_cast<BatchCtx *>(opaque);
        const auto &it = ctx.items[task];
        Layer &l = *it.layer;
        const auto &tr = l.prefetch_transfers[it.tr_idx];
        if (l.v2_shard >= 0) {
            l.load_expert_v2(ctx.files, tr.expert, tr.slot);
        } else {
            l.gate.load_slot(ctx.files, tr.expert, tr.slot);
            l.up.load_slot(ctx.files, tr.expert, tr.slot);
            l.down.load_slot(ctx.files, tr.expert, tr.slot);
        }
        if (l.gpu_lookup) {
            __atomic_store_n(&l.gpu_lookup[tr.expert], tr.slot, __ATOMIC_RELEASE);
        }
    }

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
    static void copy_expert_v2(void *opaque, size_t task) {
        auto &ctx = *static_cast<CopyCtx *>(opaque);
        const auto &tr = ctx.layer.prefetch_transfers[task];
        ctx.layer.load_expert_v2(ctx.files, tr.expert, tr.slot);
        if (ctx.layer.gpu_lookup) {
            __atomic_store_n(&ctx.layer.gpu_lookup[tr.expert], tr.slot, __ATOMIC_RELEASE);
        }
    }
    static void complete_layer_prefetch(Layer &l) {
        {
            std::lock_guard plock(l.prefetch_mtx);
            for (const auto &tr : l.prefetch_transfers) {
                if (!tr.aborted && l.gpu_lookup) {
                    __atomic_store_n(&l.gpu_lookup[tr.expert], tr.slot, __ATOMIC_RELEASE);
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            l.prefetch_busy = false;
            l.prefetch_busy_fast.store(false, std::memory_order_release);
        }
        l.prefetch_cv.notify_all();
    }
    void loop() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        std::unique_lock lock(mtx);
        for (;;) {
            cv.wait(lock, [this] { return pending_layer != nullptr || !pending_batch.empty() || stopping; });
            if (stopping && !pending_layer && pending_batch.empty()) return;
            Layer *l = pending_layer;
            pending_layer = nullptr;
            std::vector<Layer *> batch;
            if (!l && !pending_batch.empty()) batch.swap(pending_batch);
            active.store(true, std::memory_order_relaxed);
            lock.unlock();

            if (l) {
                if (l->v2_shard >= 0) {
                    const size_t ntr = l->prefetch_transfers.size();
                    if (ntr >= 2 && nvme_urgent_active().load(std::memory_order_acquire) == 0) {
                        CopyCtx ctx{files, *l};
                        io_pool.run(ntr, copy_expert_v2, &ctx);
                    } else for (size_t ti = 0; ti < ntr; ++ti) {
                        if (ti > 0 && nvme_urgent_active().load(std::memory_order_acquire) > 0) {
                            for (size_t r = ti; r < ntr; ++r) l->prefetch_transfers[r].aborted = true;
                            break;
                        }
                        const auto &tr = l->prefetch_transfers[ti];
                        l->load_expert_v2(files, tr.expert, tr.slot);
                        if (l->gpu_lookup) {
                            __atomic_store_n(&l->gpu_lookup[tr.expert], tr.slot, __ATOMIC_RELEASE);
                        }
                    }
                } else {
                    CopyCtx ctx{files, *l};
                    if (l->v2_shard >= 0)
                        io_pool.run(l->prefetch_transfers.size(), copy_expert_v2, &ctx);
                    else
                        io_pool.run(l->prefetch_transfers.size() * 3, copy_matrix, &ctx);
                }
                complete_layer_prefetch(*l);
            } else if (!batch.empty()) {
                std::vector<BatchTask> tasks;
                for (Layer *bl : batch)
                    for (size_t ti = 0; ti < bl->prefetch_transfers.size(); ++ti)
                        tasks.push_back({bl, ti});
                size_t done = 0;
                constexpr size_t kWave = 4;
                while (done < tasks.size()) {
                    if (cancel_batch.load(std::memory_order_acquire) ||
                        nvme_urgent_active().load(std::memory_order_acquire) > 0) {
                        for (size_t r = done; r < tasks.size(); ++r)
                            tasks[r].layer->prefetch_transfers[tasks[r].tr_idx].aborted = true;
                        break;
                    }
                    const size_t cnt = std::min(kWave, tasks.size() - done);
                    BatchCtx bctx{files, tasks.data() + done};
                    io_pool.run(cnt, copy_batch_item, &bctx);
                    done += cnt;
                }
                for (Layer *bl : batch)
                    complete_layer_prefetch(*bl);
            }
            lock.lock();
            active.store(false, std::memory_order_relaxed);
        }
    }

  public:
    explicit PrefetchWorker(ShardFiles &f) : files(f), io_pool(6, 0) {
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
        return pending_layer == nullptr && pending_batch.empty() && !active.load(std::memory_order_relaxed);
    }
    bool can_submit() {
        std::lock_guard lock(mtx);
        return pending_layer == nullptr;
    }
    void abort_batch() {
        cancel_batch.store(true, std::memory_order_release);
    }
    bool submit_batch(std::vector<Layer *> batch) {
        if (batch.empty()) return false;
        {
            std::lock_guard lock(mtx);
            if (pending_layer != nullptr || !pending_batch.empty() || active.load(std::memory_order_relaxed))
                return false;
            cancel_batch.store(false, std::memory_order_release);
            for (Layer *l : batch) {
                std::lock_guard plock(l->prefetch_mtx);
                l->prefetch_busy = true;
                l->prefetch_busy_fast.store(true, std::memory_order_release);
            }
            pending_batch = std::move(batch);
        }
        cv.notify_one();
        return true;
    }
    void submit(Layer &l) {
        if (l.prefetch_transfers.empty()) return;
        cancel_batch.store(true, std::memory_order_release);
        {
            std::unique_lock lock(mtx);
            if (pending_layer) {
                Layer *prev = pending_layer;
                lock.unlock();
                prev->wait_prefetch();
                lock.lock();
            }
            {
                std::lock_guard plock(l.prefetch_mtx);
                l.prefetch_busy = true;
                l.prefetch_busy_fast.store(true, std::memory_order_release);
            }
            pending_layer = &l;
        }
        cv.notify_one();
    }
};

} // namespace qwenedge::native::metal
