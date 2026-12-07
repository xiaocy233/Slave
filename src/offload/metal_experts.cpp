#include "experts.hpp"
#include "backend/cpu/cpu_pool.hpp"
#include "backend/cpu/packed_q8_k.hpp"
#include "backend/metal/dispatch.h"
#include "backend/metal/expert_jobs.h"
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
#include <sys/sysctl.h>
#include <thread>
#include <unistd.h>

namespace slave::native {
namespace {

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
    struct AlignedBounce {
        char *ptr = nullptr;
        size_t cap = 0;
        ~AlignedBounce() { std::free(ptr); }
        char *ensure(size_t need) {
            if (need <= cap) return ptr;
            void *next = nullptr;
            if (posix_memalign(&next, io_align, need) != 0) return nullptr;
            std::free(ptr);
            ptr = static_cast<char *>(next);
            cap = need;
            return ptr;
        }
    };
    std::vector<Entry> shards;
    std::atomic<uint32_t> rr{0};

  public:
    ShardFiles() = default;
    ShardFiles(const ShardFiles &) = delete;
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
    bool read(int shard, size_t offset, void *dst, size_t bytes) {
        if (shard < 0 || size_t(shard) >= shards.size()) return false;
        const auto &fds = shards[shard].fds;
        int slot = int(rr.fetch_add(1, std::memory_order_relaxed) % fds_per_shard);
        int fd = fds[slot] >= 0 ? fds[slot] : fds[0];

        if (((offset | bytes | uintptr_t(dst)) & (io_align - 1)) != 0) {
            const size_t aligned_off = offset & ~(io_align - 1);
            const size_t head = offset - aligned_off;
            const size_t aligned_len = (head + bytes + io_align - 1) & ~(io_align - 1);
            thread_local AlignedBounce bounce;
            if (char *buf = bounce.ensure(aligned_len)) {
                size_t done = 0;
                while (done < aligned_len) {
                    ssize_t n = pread(fd, buf + done, aligned_len - done, off_t(aligned_off + done));
                    if (n > 0) {
                        done += size_t(n);
                    } else if (n == 0 || errno != EINTR) {
                        break;
                    }
                }
                if (done >= head + bytes) {
                    std::memcpy(dst, buf + head, bytes);
                    return true;
                }
            }
        }

        auto *out = static_cast<char *>(dst);
        size_t done = 0;
        while (done < bytes) {
            ssize_t n = pread(fd, out + done, bytes - done, off_t(offset + done));
            if (n > 0) {
                done += size_t(n);
            } else if (n == 0) {
                return false;
            } else if (errno != EINTR) {
                return false;
            }
        }
        return true;
    }
};

struct Matrix {
    Tensor *weight = nullptr, *resident = nullptr;
    Buffer mapped;
    const ggml_type_traits_cpu *traits = nullptr;
    ggml_from_float_t quantize = nullptr;
    int shard = -1;
    size_t file_offset = 0;

    void bind(const Weights &m, ShardFiles &files, Tensor *w, ggml_context *c, int slots) {
        weight = w;
        resident = (c && slots) ? ggml_new_tensor_3d(c, w->type, w->ne[0], w->ne[1], slots) : nullptr;
        traits = ggml_get_type_traits_cpu(w->type);
        if (!traits->vec_dot || !ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float)
            throw std::runtime_error("Unsupported CPU expert type " + std::string(ggml_type_name(w->type)));
        quantize = traits->vec_dot_type == GGML_TYPE_Q8_K
                       ? quantize_q8_k_exact
                       : ggml_get_type_traits_cpu(traits->vec_dot_type)->from_float;
        auto src = m.tensor_source(*w);
        shard = files.register_path(src.path);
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
    void read_expert(ShardFiles &files, int expert, void *dst) const {
        const size_t stride = weight->nb[2];
        if (!files.read(shard, file_offset + size_t(expert) * stride, dst, stride))
            std::memcpy(dst, static_cast<const char *>(weight->data) + size_t(expert) * stride, stride);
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

struct SlotPool {
    int slots_count = 0;
    int max_slots = 0;
    std::vector<int> member_layers;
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
    std::vector<int> frequency, last_use, last_routed;
    std::vector<int> scratch_victims;
    std::vector<Transfer> demand_transfers, prefetch_transfers;
    int epoch = 0;
    std::mutex prefetch_mtx;
    std::condition_variable prefetch_cv;
    bool prefetch_busy = false;
    sm_expert_job job{};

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
                throw std::runtime_error("Invalid Metal expert route");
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

Tensor *dispatch(ggml_context *c, Layer &layer, slave_metal_op op, ggml_type type, int width, int rows,
                 Tensor **sources, int count, int hidden, int top, int flag = 0) {
    auto *t = ggml_custom_4d(c, type, width, rows, 1, 1, sources, count, require_gpu, 1, nullptr);
    t->op_params[6] = op;
    t->op_params[7] = hidden;
    t->op_params[8] = top;
    t->op_params[9] = flag;
    auto *job = &layer.job;
    std::memcpy(t->op_params + 10, &job, sizeof(job));
    t->op_params[14] = SLAVE_METAL_TAG;
    return t;
}

class PrefetchWorker {
    ShardFiles &files;
    CpuPool io_pool;
    std::thread worker;
    std::mutex mtx;
    std::condition_variable cv;
    Layer *pending_layer = nullptr;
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
            lock.unlock();

            CopyCtx ctx{files, *l};
            io_pool.run(l->prefetch_transfers.size() * 3, copy_matrix, &ctx);
            {
                std::lock_guard plock(l->prefetch_mtx);
                l->prefetch_busy = false;
            }
            l->prefetch_cv.notify_all();
            lock.lock();
        }
    }

  public:
    explicit PrefetchWorker(ShardFiles &f) : files(f), io_pool(6, 65536), worker([this] { loop(); }) {}
    ~PrefetchWorker() {
        {
            std::lock_guard lock(mtx);
            stopping = true;
        }
        cv.notify_one();
        if (worker.joinable()) worker.join();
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

class MetalExperts final : public Experts {
    int hidden, inner, top, total, cap;
    int pin_layers, prefetch_budget, cpu_cap, cpu_threads;
    int workspace_rows = 0;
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

    // Ping-pong double-buffered GPU cold-expert prefill staging (zero CPU vec_dot fallback)
    static constexpr int kDualMinChunkRows = 64;
    struct StageReq {
        int dyn_ord;
        uint64_t gen;
    };
    Arena staging_arena;
    Buffer staging_buf[2];
    std::vector<int> dual_dyn_layers;
    bool dual_allocated = false;
    bool dual_chunk_active = false;
    uint64_t dual_chunk_gen = 0;
    std::thread stage_thread;
    mutable std::mutex stage_mtx;
    std::condition_variable stage_cv;
    std::condition_variable stage_done_cv;
    std::deque<StageReq> stage_queue;
    bool stage_busy = false;
    bool stage_stopping = false;
    int bank_ready_ord[2]{-1, -1};
    uint64_t bank_ready_gen[2]{0, 0};
    std::exception_ptr stage_failure;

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
        if (!self.shard_files.read(mat.shard, mat.file_offset + size_t(sp.first_expert) * stride, dst, bytes))
            std::memcpy(dst, static_cast<const char *>(mat.weight->data) + size_t(sp.first_expert) * stride, bytes);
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
                if (!l.cold_spans.empty()) {
                    ColdSpanLoadCtx cctx{*this, l};
                    pool.run(l.cold_spans.size() * 3, load_cold_span_task, &cctx);
                }
            } catch (...) {
                std::lock_guard el(stage_mtx);
                if (!stage_failure) stage_failure = std::current_exception();
            }

            lk.lock();
            bank_ready_ord[req.dyn_ord & 1] = req.dyn_ord;
            bank_ready_gen[req.dyn_ord & 1] = req.gen;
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
        m->read_expert(self.shard_files, expert, dst);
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
                throw std::runtime_error("Invalid Metal expert route");
            if (votes[e] == 0) {
                first[e] = j;
                touched[n_touched++] = e;
                if (l.lookup[e] < 0)
                    ++raw_misses;
            }
            ++votes[e];
            if (j < credit_count) ++credit[e];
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
                               int slot, int r, int k) {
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
        const bool need_done = (l.index == 0 && direct_mode) ||
                               (!direct_mode && !(rows <= 4 && cpu_cap == 0 && l.slots_count >= rows * top));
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
            static constexpr int max_deferred_misses = 32;
            bool stage1_hit[32];
            int raw_stage1_misses = 0;
            const int n_assign = active_map_rows * 8;
            for (int j = 0; j < n_assign; ++j) {
                const int id = ids[j];
                if (id < 0 || id >= total)
                    throw std::runtime_error("Invalid Metal expert route");
                stage1_hit[j] = (l.gpu_lookup[id] >= 0);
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

            int miss_slots[32];
            uint32_t miss_masks[32];
            int num_miss = 0;
            if (raw_stage1_misses > 0) {
                for (int r = 0; r < active_map_rows; ++r) {
                    for (int k = 0; k < 8; ++k) {
                        const int j = r * 8 + k;
                        if (stage1_hit[j]) continue;
                        const int slot = l.lookup[ids[j]];
                        if (slot >= 0)
                            pack_dedup_job(num_miss, miss_slots, miss_masks, slot, r, k);
                    }
                }
            }
            flush_dedup_jobs(dj.routed_out + 96, max_deferred_misses, num_miss, miss_slots, miss_masks);
            gpu_jobs += size_t(live) * top;
            if (dstats.count > 0)
                apply_deferred_stats(l, dstats);

            Layer *deferred_pref = nullptr;
            if (!pref_in_flight && l.demand_transfers.empty()) {
                if (dj.pred_mode)
                    trigger_next_prefetch(l, pred_ids, live, 2);
            } else {
                if (!l.demand_transfers.empty()) {
                    DemandLoadCtx dctx{shard_files, l};
                    pool.run(l.demand_transfers.size() * 3, load_demand_matrix, &dctx);
                    l.finish_demand_gpu_map();
                }
                if (pref_in_flight)
                    l.finish_prefetch_gpu_map();
                if (dj.pred_mode)
                    deferred_pref = plan_next_prefetch(l, pred_ids, live, 2);
            }

            if (l.index == 0)
                wait_async_ple();
            sm_storage_signal_done(storage.get(), dj.seq);
            if (deferred_pref)
                prefetcher->submit(*deferred_pref);
            return;
        }

        if (gpu_stage1) {
            gpu_jobs += size_t(live) * top;
            if (dj.pred_mode)
                trigger_next_prefetch(l, pred_ids, live, 2);
            if (l.index == 0)
                wait_async_ple();
            if (need_done)
                sm_storage_signal_done(storage.get(), dj.seq);
            return;
        }

        const bool gpu_cold = (dj.flags & 32) != 0 && l.dyn_ord >= 0 && l.staging_gate != nullptr;
        if (gpu_cold) {
            if (l.dyn_ord >= 1 && l.dyn_ord + 1 < int(dual_dyn_layers.size()))
                enqueue_stage_load(l.dyn_ord + 1, dual_chunk_gen);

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
                        throw std::runtime_error("Invalid Metal expert route");
                    const int slot = l.slots_count ? l.lookup[id] : -1;
                    dj.routed_out[j] = slot;
                    cold_routed_out[j] = (slot >= 0 || r >= live) ? -1 : l.cold_rank[id];
                }
            }
            cpu_flag[0] = 0;
            gpu_jobs += size_t(live) * top;
            if (l.index == 0)
                wait_async_ple();
            sm_storage_signal_ready(storage.get(), dj.seq);

            const int bank = l.dyn_ord & 1;
            {
                std::unique_lock slk(stage_mtx);
                stage_done_cv.wait(slk, [this, bank, ord = l.dyn_ord, gen = dual_chunk_gen] {
                    return (bank_ready_ord[bank] == ord && bank_ready_gen[bank] == gen) ||
                           stage_failure != nullptr;
                });
                if (stage_failure)
                    std::rethrow_exception(stage_failure);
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
                    throw std::runtime_error("Invalid Metal expert route");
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

        // Build 4-token deduplicated GPU job descriptors when zero-spill path is active.
        if (l.slots_count > 0 && rows == 4 && top == 8 && l.supports_zero_spill) {
            int unique_slots[32];
            uint32_t unique_masks[32];
            int num_unique = 0;
            for (int r = 0; r < active_map_rows; ++r) {
                for (int k = 0; k < 8; ++k) {
                    const int slot = dj.routed_out[r * 8 + k];
                    if (slot >= 0)
                        pack_dedup_job(num_unique, unique_slots, unique_masks, slot, r, k);
                }
            }
            flush_dedup_jobs(dj.routed_out + 32, 32, num_unique, unique_slots, unique_masks);
        }

        cpu_jobs += cold_jobs.size();
        gpu_jobs += size_t(live) * top - cold_jobs.size();

        if (cold_jobs.empty()) {
            cpu_flag[0] = 0;
            if (l.index == 0 && !need_done)
                wait_async_ple();
            sm_storage_signal_ready(storage.get(), dj.seq);
            if (dj.pred_mode)
                trigger_next_prefetch(l, pred_ids, live, 2);
            if (need_done) {
                if (l.index == 0)
                    wait_async_ple();
                sm_storage_signal_done(storage.get(), dj.seq);
            }
            return;
        }

        // Let GPU start resident sm_gate_up + sm_down_exps immediately!
        if (l.index == 0 && !need_done)
            wait_async_ple();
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
        if (l.index == 0)
            wait_async_ple();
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
                    wait_async_ple();
                    sm_storage_signal_ready(storage.get(), dj.seq);
                    sm_storage_signal_done(storage.get(), dj.seq);
                }
            }
            lock.lock();
        }
    }

  public:
    MetalExperts(const Weights &m, ggml_backend_t gpu, int slots, int threads, int max_rows,
                 bool movable, int pin, int prefetch, int cpu_max)
        : hidden(m.dimensions.hidden),
          inner(int(m.get(m.layer_name(0, m.architecture.routed->gate))->ne[1])),
          top(m.dimensions.used), total(m.dimensions.experts), cap(slots),
          pin_layers(pin), prefetch_budget(prefetch), cpu_cap(cpu_max),
          cpu_threads(std::max(1, threads)), saved_gpu(gpu),
          pool(std::max(12, threads), threads >= 4 ? 65536 : 0) {
        const int n_layers = m.dimensions.target_blocks();
        if (cap < 0 || cap > total || pin_layers > n_layers)
            throw std::invalid_argument("Invalid Metal resident expert configuration");

        const auto &names = *m.architecture.routed;
        const bool use_pools = !movable && pin_layers >= 0 && cap > 0 && cap < total;

        std::vector<size_t> slot_bytes(n_layers, 0);
        std::vector<int> init_slots(n_layers, 0);
        std::vector<int> dyn_layers;
        for (int i = 0; i < n_layers; ++i) {
            slot_bytes[i] = m.get(m.layer_name(i, names.gate))->nb[2] +
                            m.get(m.layer_name(i, names.up))->nb[2] +
                            m.get(m.layer_name(i, names.down))->nb[2];
            init_slots[i] = (pin_layers >= 0 && i < pin_layers) ? total : cap;
            if (pin_layers >= 0 && init_slots[i] > 0 && init_slots[i] < total)
                dyn_layers.push_back(i);
        }

        if (use_pools && dyn_layers.size() >= 24 && cap >= 64 && cap <= total - 12) {
            size_t budget_bytes = 0;
            for (int li : dyn_layers)
                budget_bytes += size_t(cap) * slot_bytes[li];
            // Boost initial lexical layers (1..3) and final deep layers; fund from ultra-sparse early-mid layers (4..11).
            for (int li : dyn_layers) {
                if (li >= 4 && li < 12)
                    init_slots[li] = std::max(32, cap - 18);
            }
            size_t used_bytes = 0;
            for (int li : dyn_layers)
                used_bytes += size_t(init_slots[li]) * slot_bytes[li];
            for (int pass_e = 0; pass_e < 6; ++pass_e) {
                for (int li : dyn_layers) {
                    if (li >= 4) break;
                    if (init_slots[li] < total && used_bytes + slot_bytes[li] <= budget_bytes) {
                        ++init_slots[li];
                        used_bytes += slot_bytes[li];
                    }
                }
            }
            const size_t n_dyn = dyn_layers.size();
            const size_t q_deep = (6 * n_dyn) / 10;
            const size_t q_tail = n_dyn >= 4 ? n_dyn - 4 : q_deep;
            for (int pass_t = 0; pass_t < 8; ++pass_t) {
                for (size_t k = q_tail; k < n_dyn; ++k) {
                    const int li = dyn_layers[k];
                    if (init_slots[li] < total && used_bytes + slot_bytes[li] <= budget_bytes) {
                        ++init_slots[li];
                        used_bytes += slot_bytes[li];
                    }
                }
            }
            bool added = true;
            while (added) {
                added = false;
                for (size_t k = q_deep; k < n_dyn; ++k) {
                    const int li = dyn_layers[k];
                    if (init_slots[li] < total && used_bytes + slot_bytes[li] <= budget_bytes) {
                        ++init_slots[li];
                        used_bytes += slot_bytes[li];
                        added = true;
                    }
                }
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
            l.gate.bind(m, shard_files, m.get(m.layer_name(i, names.gate)), bind_ctx, l.slots_count);
            l.up.bind(m, shard_files, m.get(m.layer_name(i, names.up)), bind_ctx, l.slots_count);
            l.down.bind(m, shard_files, m.get(m.layer_name(i, names.down)), bind_ctx, l.slots_count);

            auto *g = l.gate.weight, *u = l.up.weight, *d = l.down.weight;
            if (g->ne[0] != hidden || d->ne[1] != hidden || g->ne[1] != inner || d->ne[0] != inner ||
                !ggml_are_same_shape(g, u) || g->ne[2] != total || d->ne[2] != total ||
                l.gate.traits->vec_dot_type != l.up.traits->vec_dot_type)
                throw std::runtime_error("Incompatible routed expert dimensions or quantization");

            l.supports_zero_spill = g->type == u->type && zero_spill_type(g->type) && zero_spill_type(d->type) &&
                                    hidden % 256 == 0 && inner % 256 == 0;

            if (!pooled_layer) {
                const bool static_prefix = l.slots_count > 0 && !movable && (pin_layers < 0 || cap == total);
                if (static_prefix) {
                    for (auto *w : {&l.gate, &l.up, &l.down})
                        w->map_prefix(gpu);
                } else if (l.slots_count > 0) {
                    l.resident_buf.reset(ggml_backend_alloc_ctx_tensors(l.arena_ctx.get(), gpu));
                    if (!l.resident_buf)
                        throw std::runtime_error("Cannot allocate resident Metal expert slots");
                    ggml_backend_buffer_set_usage(l.resident_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    for (auto *w : {&l.gate, &l.up, &l.down}) {
                        ggml_backend_tensor_set(w->resident, w->weight->data, 0,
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

        if (use_pools && !dyn_layers.empty()) {
            static constexpr int max_pool_slots = 1024;
            size_t idx = 0;
            while (idx < dyn_layers.size()) {
                auto &sp = *slot_pools.emplace_back(std::make_unique<SlotPool>());
                const int first_li = dyn_layers[idx];
                const int group_id = first_li / 4;
                const auto &l0 = *layers[first_li];
                while (idx < dyn_layers.size()) {
                    const int li = dyn_layers[idx];
                    if (!sp.member_layers.empty() &&
                        (li != sp.member_layers.back() + 1 || (li / 4) != group_id))
                        break;
                    const auto &cand = *layers[li];
                    if (!sp.member_layers.empty() && sp.slots_count + cand.slots_count > max_pool_slots)
                        break;
                    if (cand.gate.weight->type != l0.gate.weight->type ||
                        cand.up.weight->type != l0.up.weight->type ||
                        cand.down.weight->type != l0.down.weight->type ||
                        cand.gate.weight->nb[2] != l0.gate.weight->nb[2] ||
                        cand.up.weight->nb[2] != l0.up.weight->nb[2] ||
                        cand.down.weight->nb[2] != l0.down.weight->nb[2])
                        break;
                    sp.member_layers.push_back(li);
                    sp.slots_count += cand.slots_count;
                    ++idx;
                }
                sp.max_slots = sp.slots_count;
                auto alloc_pool_mat = [&](Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w) {
                    ar = arena(4 * ggml_tensor_overhead());
                    res = ggml_new_tensor_3d(ar.get(), w->type, w->ne[0], w->ne[1], sp.slots_count);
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

                    const size_t gs = ml.gate.weight->nb[2];
                    const size_t us = ml.up.weight->nb[2];
                    const size_t ds = ml.down.weight->nb[2];
                    ggml_backend_tensor_set(sp.gate_res, ml.gate.weight->data, size_t(cursor) * gs,
                                            size_t(ml.slots_count) * gs);
                    ggml_backend_tensor_set(sp.up_res, ml.up.weight->data, size_t(cursor) * us,
                                            size_t(ml.slots_count) * us);
                    ggml_backend_tensor_set(sp.down_res, ml.down.weight->data, size_t(cursor) * ds,
                                            size_t(ml.slots_count) * ds);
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
        ple_queue = dispatch_queue_create("slave.metal.ple", qattr);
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
        end_prefill();
        if (total_new_rows < kDualMinChunkRows || !saved_gpu)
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
                        l.cold_spans.back().count < 8) {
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
        const size_t align = std::max<size_t>(256, ggml_backend_buft_get_alignment(buft));
        auto align_up = [align](size_t v) { return (v + align - 1) & ~(align - 1); };

        staging_arena = arena(dual_dyn_layers.size() * 4 * ggml_tensor_overhead());
        size_t bank_bytes[2]{0, 0};
        struct Offsets { size_t g, u, d; };
        std::vector<Offsets> offs(dual_dyn_layers.size());
        for (size_t k = 0; k < dual_dyn_layers.size(); ++k) {
            auto &l = *layers[dual_dyn_layers[k]];
            const int padded_slots = std::min(total, ((l.staging_slots + 31) / 32) * 32);
            l.staging_gate = ggml_new_tensor_3d(staging_arena.get(), l.gate.weight->type,
                                                l.gate.weight->ne[0], l.gate.weight->ne[1], padded_slots);
            l.staging_up   = ggml_new_tensor_3d(staging_arena.get(), l.up.weight->type,
                                                l.up.weight->ne[0], l.up.weight->ne[1], padded_slots);
            l.staging_down = ggml_new_tensor_3d(staging_arena.get(), l.down.weight->type,
                                                l.down.weight->ne[0], l.down.weight->ne[1], padded_slots);
            const size_t og = 0;
            const size_t ou = align_up(og + ggml_backend_buft_get_alloc_size(buft, l.staging_gate));
            const size_t od = align_up(ou + ggml_backend_buft_get_alloc_size(buft, l.staging_up));
            const size_t end = align_up(od + ggml_backend_buft_get_alloc_size(buft, l.staging_down));
            offs[k] = {og, ou, od};
            bank_bytes[k & 1] = std::max(bank_bytes[k & 1], end);
        }

        for (int b = 0; b < 2; ++b) {
            if (!bank_bytes[b]) continue;
            staging_buf[b].reset(ggml_backend_buft_alloc_buffer(buft, bank_bytes[b]));
            if (!staging_buf[b]) {
                end_prefill();
                return;
            }
            ggml_backend_buffer_set_usage(staging_buf[b].get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        for (size_t k = 0; k < dual_dyn_layers.size(); ++k) {
            auto &l = *layers[dual_dyn_layers[k]];
            const int b = int(k & 1);
            char *base = static_cast<char *>(ggml_backend_buffer_get_base(staging_buf[b].get()));
            if (ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_gate, base + offs[k].g) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_up,   base + offs[k].u) != GGML_STATUS_SUCCESS ||
                ggml_backend_tensor_alloc(staging_buf[b].get(), l.staging_down, base + offs[k].d) != GGML_STATUS_SUCCESS) {
                end_prefill();
                return;
            }
        }
        dual_allocated = true;
    }

    void begin_prefill_chunk(int chunk_rows, bool) override {
        wait_stage_idle();
        {
            std::lock_guard slk(stage_mtx);
            stage_failure = {};
            bank_ready_ord[0] = bank_ready_ord[1] = -1;
        }
        if (!dual_allocated || chunk_rows < kDualMinChunkRows) {
            dual_chunk_active = false;
            return;
        }
        dual_chunk_active = true;
        ++dual_chunk_gen;
        enqueue_stage_load(0, dual_chunk_gen);
        if (dual_dyn_layers.size() > 1)
            enqueue_stage_load(1, dual_chunk_gen);
    }

    void end_prefill() override {
        wait_stage_idle();
        dual_chunk_active = false;
        dual_allocated = false;
        for (auto &l : layers) {
            l->dyn_ord = -1;
            l->staging_slots = 0;
            l->staging_gate = l->staging_up = l->staging_down = nullptr;
        }
        staging_buf[0].reset();
        staging_buf[1].reset();
        staging_arena.reset();
    }

    int pause_for_prefill(int trim_slots) override {
        if (cap <= 32 || trim_slots <= 0) return 0;
        const int next_cap = std::max(32, cap - trim_slots);
        if (next_cap >= cap) return 0;
        const int saved = cap;
        if (!slot_pools.empty()) {
            const int delta_per_layer = cap - next_cap;
            auto resize_mat = [&](Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w, int new_s, int copy_s) {
                const size_t cb = size_t(copy_s) * w->nb[2];
                void *tmp = cb ? mmap(nullptr, cb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) : nullptr;
                if (cb && tmp == MAP_FAILED)
                    throw std::bad_alloc();
                if (cb) std::memcpy(tmp, res->data, cb);
                buf.reset();
                ar = arena(4 * ggml_tensor_overhead());
                res = ggml_new_tensor_3d(ar.get(), w->type, w->ne[0], w->ne[1], new_s);
                buf.reset(ggml_backend_alloc_ctx_tensors(ar.get(), saved_gpu));
                if (!buf) {
                    if (cb) munmap(tmp, cb);
                    throw std::runtime_error("Cannot reallocate trimmed Metal expert pool");
                }
                ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                if (cb) {
                    std::memcpy(res->data, tmp, cb);
                    munmap(tmp, cb);
                }
            };
            for (auto &sp_ptr : slot_pools) {
                auto &sp = *sp_ptr;
                for (int li : sp.member_layers)
                    layers[li]->finish_prefetch_gpu_map();
                const int min_pool = int(sp.member_layers.size()) * 32;
                const int new_slots = std::max(min_pool, sp.slots_count - int(sp.member_layers.size()) * delta_per_layer);
                if (new_slots >= sp.slots_count) continue;
                for (int s = new_slots; s < sp.slots_count; ++s) {
                    const SlotOwner ow = sp.owners[s];
                    if (ow.layer >= 0) {
                        auto &ol = *layers[ow.layer];
                        ol.lookup[ow.expert] = -1;
                        --ol.owned_slots;
                    }
                }
                const auto &l0 = *layers[sp.member_layers[0]];
                resize_mat(sp.gate_arena, sp.gate_buf, sp.gate_res, l0.gate.weight, new_slots, new_slots);
                resize_mat(sp.up_arena, sp.up_buf, sp.up_res, l0.up.weight, new_slots, new_slots);
                resize_mat(sp.down_arena, sp.down_buf, sp.down_res, l0.down.weight, new_slots, new_slots);
                sp.slots_count = new_slots;
                sp.owners.resize(new_slots);
                for (int li : sp.member_layers) {
                    auto &ml = *layers[li];
                    ml.slots_count = std::max(32, ml.slots_count - delta_per_layer);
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
            l->gate.resident = ggml_new_tensor_3d(l->arena_ctx.get(), l->gate.weight->type,
                                                  l->gate.weight->ne[0], l->gate.weight->ne[1], next_cap);
            l->up.resident = ggml_new_tensor_3d(l->arena_ctx.get(), l->up.weight->type,
                                                l->up.weight->ne[0], l->up.weight->ne[1], next_cap);
            l->down.resident = ggml_new_tensor_3d(l->arena_ctx.get(), l->down.weight->type,
                                                  l->down.weight->ne[0], l->down.weight->ne[1], next_cap);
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
            auto resize_mat = [&](Arena &ar, Buffer &buf, Tensor *&res, const Tensor *w, int new_s, int copy_s) {
                const size_t cb = size_t(copy_s) * w->nb[2];
                void *tmp = cb ? mmap(nullptr, cb, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0) : nullptr;
                if (cb && tmp == MAP_FAILED)
                    throw std::bad_alloc();
                if (cb) std::memcpy(tmp, res->data, cb);
                buf.reset();
                ar = arena(4 * ggml_tensor_overhead());
                res = ggml_new_tensor_3d(ar.get(), w->type, w->ne[0], w->ne[1], new_s);
                buf.reset(ggml_backend_alloc_ctx_tensors(ar.get(), gpu));
                if (!buf) {
                    if (cb) munmap(tmp, cb);
                    throw std::runtime_error("Cannot restore Metal expert pool after prefill");
                }
                ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                if (cb) {
                    std::memcpy(res->data, tmp, cb);
                    munmap(tmp, cb);
                }
            };
            size_t total_restored_slots = 0, total_dyn_layers = 0;
            for (auto &sp_ptr : slot_pools) {
                auto &sp = *sp_ptr;
                const int keep = sp.slots_count;
                const int target_s = std::clamp(int(std::floor(sp.max_slots * scale)), keep, sp.max_slots);
                total_restored_slots += size_t(target_s);
                total_dyn_layers += sp.member_layers.size();
                if (target_s <= keep) continue;
                const auto &l0 = *layers[sp.member_layers[0]];
                resize_mat(sp.gate_arena, sp.gate_buf, sp.gate_res, l0.gate.weight, target_s, keep);
                resize_mat(sp.up_arena, sp.up_buf, sp.up_res, l0.up.weight, target_s, keep);
                resize_mat(sp.down_arena, sp.down_buf, sp.down_res, l0.down.weight, target_s, keep);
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
            l.gate.resident = ggml_new_tensor_3d(l.arena_ctx.get(), l.gate.weight->type,
                                                 l.gate.weight->ne[0], l.gate.weight->ne[1], target_cap);
            l.up.resident = ggml_new_tensor_3d(l.arena_ctx.get(), l.up.weight->type,
                                               l.up.weight->ne[0], l.up.weight->ne[1], target_cap);
            l.down.resident = ggml_new_tensor_3d(l.arena_ctx.get(), l.down.weight->type,
                                                 l.down.weight->ne[0], l.down.weight->ne[1], target_cap);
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
        if (!ple_queue || !ple_group || layers.empty() || !ple_in || !ple_in->data || rows.empty())
            return false;
        wait_async_ple();
        async_ple_rows.assign(rows.begin(), rows.end());
        async_ple_ctx = {&m, &table, ple_in->data, async_ple_rows.data(), async_ple_rows.size()};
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
        return (l.dynamic_cache || l.slots_count == total) && cpu_cap == 0 && rows >= 1 && rows <= 4 &&
               top == 8 && l.supports_zero_spill && l.slots_count >= rows * top;
    }

    Tensor *begin(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights) override {
        return begin_predicted(c, i, x, ids, weights, nullptr, nullptr, nullptr);
    }

    Tensor *begin_predicted(ggml_context *c, int i, Tensor *x, Tensor *ids, Tensor *weights,
                            Tensor *prediction, Tensor *, Tensor *) override {
        auto &l = *layers.at(i);
        const int rows = int(x->ne[1]);
        const bool dedup_gpu = l.slots_count > 0 && rows == 4 && top == 8 && l.supports_zero_spill;
        const bool direct = supports_direct_routed(i, rows);
        const bool two_stage = direct && dedup_gpu && l.dynamic_cache;
        const bool gpu_stage1 = direct && rows <= 4 && top == 8 && (two_stage || !l.dynamic_cache);
        const bool pack_dedup = gpu_stage1 && dedup_gpu;
        const bool gpu_cold = dual_chunk_active && rows >= kDualMinChunkRows &&
                              l.dyn_ord >= 0 && l.staging_gate != nullptr;
        const int flags = (direct ? 1 : 0) | (two_stage ? 4 : 0) | (gpu_stage1 ? 8 : 0) |
                          (pack_dedup ? 16 : 0) | (gpu_cold ? 32 : 0);
        if (prediction && !(prediction->type == GGML_TYPE_F32 && prediction->nb[0] == sizeof(float) &&
                            prediction->nb[1] % sizeof(float) == 0) &&
            !ggml_is_contiguous(prediction)) {
            prediction = ggml_cont(c, prediction);
        }
        Tensor *inputs[]{x, ids, weights, prediction};
        const int nargs = prediction ? 4 : 3;
        const int out_rows = two_stage ? (rows + 16) : (dedup_gpu ? (rows + 8) : (gpu_cold ? (2 * rows) : rows));
        return dispatch(c, l, SM_EXPERT_BEGIN, GGML_TYPE_I32, top, out_rows,
                        inputs, nargs, hidden, top, flags);
    }

    Tensor *direct_routed(ggml_context *c, ggml_backend_sched_t sched, ggml_backend_t gpu,
                          ggml_cgraph *graph, Tensor *routed, Tensor *weights,
                          Tensor *shared_down, Tensor *shared_gate) override {
        sm_expert_job *job;
        std::memcpy(&job, routed->op_params + 10, sizeof(job));
        auto &l = *static_cast<Layer *>(job->layer);
        auto *x = routed->src[0];
        const int rows = int(x->ne[1]);
        if (!ggml_is_contiguous(x)) return nullptr;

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
        if (rows == 4 && routed->ne[1] == rows + 16) {
            auto *hit_jobs_2d = ggml_view_2d(c, routed, 2, 32, 2 * sizeof(int), 32 * sizeof(int));
            auto *miss_jobs_2d = ggml_view_2d(c, routed, 2, 32, 2 * sizeof(int), 96 * sizeof(int));
            auto *mid1 = metal_gate_up(c, l.gate.resident, l.up.resident, x, slots_2d, nullptr, hit_jobs_2d);
            if (!mid1) return nullptr;
            ggml_backend_sched_set_tensor_backend(sched, mid1, gpu);
            auto *down1 = metal_down_exps(c, l.down.resident, mid1, hit_jobs_2d, true);
            if (!down1) return nullptr;
            ggml_backend_sched_set_tensor_backend(sched, down1, gpu);
            ggml_build_forward_expand(graph, down1);

            Tensor *done_inputs[4]{down1, routed, nullptr, nullptr};
            int n_done = 2;
            if (gpu_stage1) {
                if (shared_down) done_inputs[n_done++] = shared_down;
                if (shared_gate) done_inputs[n_done++] = shared_gate;
            }
            auto *done_wait = dispatch(c, l, SM_EXPERT_DONE, GGML_TYPE_I32, 1, 1, done_inputs, n_done, hidden, top);
            ggml_backend_sched_set_tensor_backend(sched, done_wait, gpu);
            ggml_build_forward_expand(graph, done_wait);

            auto *mid2 = metal_gate_up_inplace(c, mid1, l.gate.resident, l.up.resident, x, slots_2d, miss_jobs_2d,
                                               done_wait);
            if (!mid2) return nullptr;
            ggml_backend_sched_set_tensor_backend(sched, mid2, gpu);
            auto *down2 = metal_down_exps_inplace(c, down1, l.down.resident, mid2, miss_jobs_2d);
            if (!down2) return nullptr;
            ggml_backend_sched_set_tensor_backend(sched, down2, gpu);
            return metal_expert_sum(c, down2, weights, shared_down, nullptr);
        }

        Tensor *jobs_2d = (rows == 4 && routed->ne[1] == rows + 8)
                              ? ggml_view_2d(c, routed, 2, 32, 2 * sizeof(int), 32 * sizeof(int))
                              : nullptr;
        auto *mid = metal_gate_up(c, l.gate.resident, l.up.resident, x, slots_2d, nullptr, jobs_2d);
        if (!mid) return nullptr;
        ggml_backend_sched_set_tensor_backend(sched, mid, gpu);
        auto *down = metal_down_exps(c, l.down.resident, mid, jobs_2d ? jobs_2d : slots_2d, jobs_2d != nullptr);
        if (!down) return nullptr;
        ggml_backend_sched_set_tensor_backend(sched, down, gpu);
        if (l.index == 0) {
            ggml_build_forward_expand(graph, down);
            Tensor *done_inputs[4]{down, routed, nullptr, nullptr};
            int n_done = 2;
            if (gpu_stage1) {
                if (shared_down) done_inputs[n_done++] = shared_down;
                if (shared_gate) done_inputs[n_done++] = shared_gate;
            }
            auto *done_wait = dispatch(c, l, SM_EXPERT_DONE, GGML_TYPE_I32, 1, 1, done_inputs, n_done, hidden, top);
            ggml_backend_sched_set_tensor_backend(sched, done_wait, gpu);
            ggml_build_forward_expand(graph, done_wait);
        }
        return metal_expert_sum(c, down, weights, shared_down, nullptr);
    }

    Tensor *finish_gated(ggml_context *c, Tensor *routed, Tensor *shared_down, Tensor *shared_gate,
                         Tensor *) override {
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
            cr->op_params[14] = SLAVE_METAL_TAG;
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
        if (rows >= 1 && rows <= 4 && top == 8 && l.supports_zero_spill && ggml_is_contiguous(x)) {
            Tensor *jobs_2d = (rows == 4 && routed->ne[1] == rows + 8)
                                  ? ggml_view_2d(c, routed, 2, 32, 2 * sizeof(int), 32 * sizeof(int))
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

        const bool need_done = !(rows <= 4 && cpu_cap == 0 && l.slots_count >= rows * top);
        Tensor *end_inputs[]{ready, down, routed, shared_down, shared_gate};
        return dispatch(c, l, SM_EXPERT_END, GGML_TYPE_F32, hidden, rows, end_inputs,
                        shared_gate ? 5 : 4, hidden, top, 1 | (need_done ? 2 : 0));
    }

    Tensor *finish(ggml_context *c, Tensor *routed, Tensor *shared) override {
        return finish_gated(c, routed, shared, nullptr, nullptr);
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

    void stats(slave_result &r) const override {
        r.cpu_assignments = cpu_jobs;
        r.gpu_assignments = gpu_jobs;
    }

    void place(const slave_callbacks &cb, int round) override {
        if (!cb.place || !cap || !slot_pools.empty())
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
                                            int rows, bool movable, int pin_layers, int prefetch, int cpu_cap,
                                            int context_tokens) {
    const int n_layers = m.dimensions.target_blocks();
    const int total_experts = m.dimensions.experts;

    size_t free_ws = 0, total_ws = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free_ws, &total_ws);
    uint64_t memsize = 0;
    size_t mlen = sizeof(memsize);
    sysctlbyname("hw.memsize", &memsize, &mlen, nullptr, 0);

    // Enable dynamic hot-expert caching + cross-layer prefetch automatically
    // when Metal splits routed experts without a custom placement callback.
    // Pin Layer 0 when workspace allows so Layer 0 has zero SSD misses and
    // uncontended NVMe bandwidth for overlapped PLE + Layer 1 prefetch.
    if (pin_layers < 0 && !movable && cap != 0)
        pin_layers = (cap < 0 && n_layers >= 16 && free_ws > (size_t(4) << 30)) ? 1 : 0;
    if (pin_layers > n_layers)
        pin_layers = n_layers;

    const auto &names = *m.architecture.routed;
    size_t pinned_bytes = 0, unpinned_per_slot = 0;
    const int first_unpinned = std::max(0, pin_layers);
    for (int i = 0; i < n_layers; ++i) {
        size_t slot_b = 0;
        for (auto *name : {names.gate, names.up, names.down})
            slot_b += m.get(m.layer_name(i, name))->nb[2];
        if (i < first_unpinned)
            pinned_bytes += slot_b * size_t(total_experts);
        else
            unpinned_per_slot += slot_b;
    }

    if (cap < 0) {
        cap = std::min(16, total_experts);
        if (unpinned_per_slot && total_ws) {
            const size_t kv_gdn_reserve =
                (size_t(384) << 20) + size_t(std::max(0, context_tokens)) * (size_t(32) << 10);
            const size_t prefill_ws_reserve =
                size_t(std::max(rows, 256)) * (size_t(320) << 10) + (size_t(448) << 20);
            const size_t ws_reserve = kv_gdn_reserve + prefill_ws_reserve;
            size_t budget = free_ws > ws_reserve ? free_ws - ws_reserve : 0;
            const size_t os_reserve = memsize <= (size_t(28) << 30)
                                          ? std::max<size_t>(size_t(7680) << 20, size_t(memsize) / 3)
                                          : (size_t(5120) << 20);
            if (memsize > os_reserve) {
                const size_t used_ws = total_ws > free_ws ? total_ws - free_ws : 0;
                const size_t max_metal = size_t(memsize) - os_reserve;
                const size_t avail_after_backbone = max_metal > used_ws ? max_metal - used_ws : 0;
                const size_t ram_budget = avail_after_backbone > ws_reserve ? avail_after_backbone - ws_reserve : 0;
                budget = std::min(budget, ram_budget);
            }
            budget = budget > pinned_bytes ? budget - pinned_bytes : 0;
            const int max_auto_cap =
                (memsize > 0 && memsize <= (size_t(28) << 30)) ? std::max(32, total_experts - 80) : total_experts;
            cap = int(std::min<size_t>(size_t(max_auto_cap), budget / unpinned_per_slot));
            cap = std::max(cap, std::min(32, total_experts));
        } else if (first_unpinned >= n_layers) {
            cap = total_experts;
        }
    }

    if ((cap == 0 && pin_layers == 0) || (cap == total_experts && !movable))
        pin_layers = -1;

    ggml_log_callback logger;
    void *user;
    ggml_log_get(&logger, &user);
    if (logger) {
        char line[192];
        const bool pooled = !movable && pin_layers >= 0 && cap > 0 && cap < total_experts;
        const char *mode = pooled ? "dynamic pooled LFU+prefetch"
                                  : ((pin_layers >= 0 && cap < total_experts)
                                         ? "dynamic LFU+prefetch"
                                         : (movable ? "mutable" : "GGUF mapped"));
        std::snprintf(line, sizeof(line),
                      "Metal resident routed experts: %d/%d slots per layer (%s, pin=%d, prefetch=%d, cpu_cap=%d)\n",
                      cap, total_experts, mode, std::max(0, pin_layers), prefetch, cpu_cap);
        logger(GGML_LOG_LEVEL_INFO, line, user);
    }
    return std::make_unique<MetalExperts>(m, gpu, cap, threads, rows, movable, pin_layers, prefetch, cpu_cap);
}

} // namespace slave::native
