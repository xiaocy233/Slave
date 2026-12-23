#include "runtime/performance_policy.hpp"
#include "plan.hpp"
#include "runner.hpp"
#ifdef QWENEDGE_HAS_METAL
#include "backend/metal/dispatch.h"
#include "backend/metal/operators.hpp"
#include "spec_ops.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <thread>
#ifdef QWENEDGE_HAS_CUDA
#include "ggml-cuda.h"
#include "backend/cuda/dispatch.hpp"
#include "backend/cuda/round.hpp"
#include "backend/cuda/tree.hpp"
#include "backend/cuda/prefill_ops.hpp"
#include "backend/cuda/linear/dense.hpp"
#include <atomic>
#include <chrono>
#if defined(_M_X64) || defined(__x86_64__)
#include <immintrin.h>
#endif
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <memoryapi.h>
#endif

namespace qwenedge::native {

static void hash_ple_rows(const Shape &s, int pos, std::span<const int> tokens,
                          std::vector<int> &history, std::span<int> rows) {
    std::copy(tokens.begin(), tokens.end(), history.begin() + pos);
    for (int t = 0; t < int(tokens.size()); ++t) {
        uint64_t mixed = uint64_t(tokens[t]) * s.multipliers[0];
        bool cut = false;
        for (int j = 1; j < s.ngram; ++j) {
            int back = pos + t - j, prev = back < 0 ? s.eos : history[back];
            cut = cut || prev == s.eos;
            mixed ^= uint64_t(cut ? s.eos : prev) * s.multipliers[j];
            for (int g = 0; g < s.per_gram; ++g) {
                int h = (j - 1) * s.per_gram + g;
                rows[t * s.offsets.size() + h] = int(s.offsets[h] + mixed % s.moduli[h]);
            }
        }
    }
}
static void prefetch_ple_pages(const char *base, size_t stride, std::span<const int> rows) {
#ifdef _WIN32
    if (rows.empty() || stride == 0) return;
    constexpr size_t batch = 256;
    WIN32_MEMORY_RANGE_ENTRY entries[batch];
    for (size_t start = 0; start < rows.size(); start += batch) {
        const size_t n = std::min<size_t>(batch, rows.size() - start);
        for (size_t k = 0; k < n; ++k) {
            entries[k].VirtualAddress = const_cast<char *>(base + size_t(rows[start + k]) * stride);
            entries[k].NumberOfBytes = stride;
        }
        PrefetchVirtualMemory(GetCurrentProcess(), n, entries, 0);
    }
#else
    (void)base;
    (void)stride;
    (void)rows;
#endif
}
static void read_ple_rows(Tensor *table, std::span<const int> rows, float *dst, bool packed = false, bool warm = false) {

    if (!warm) prefetch_ple_pages(static_cast<const char *>(table->data), table->nb[1], rows);
    const auto width = size_t(table->ne[0]);
    const size_t stride = table->nb[1];
    const auto *base = static_cast<const char *>(table->data);
    if (packed && rows.size() >= 1024) {
        const size_t max_t = rows.size() >= 16384 ? 16 : 8;
        const size_t n_threads = std::min<size_t>(max_t, std::max<size_t>(1, std::thread::hardware_concurrency() / 4));
        if (n_threads > 1) {
            std::vector<std::thread> workers;
            workers.reserve(n_threads - 1);
            auto worker = [&](size_t begin, size_t end) {
                char *out = reinterpret_cast<char *>(dst);
                for (size_t j = begin; j < end; ++j) {
#if defined(__GNUC__) || defined(__clang__)
                    if (j + 8 < end) __builtin_prefetch(base + size_t(rows[j + 8]) * stride, 0, 0);
#endif
                    std::memcpy(out + j * stride, base + size_t(rows[j]) * stride, stride);
                }
            };
            const size_t chunk = (rows.size() + n_threads - 1) / n_threads;
            for (size_t t = 1; t < n_threads; ++t) {
                const size_t b = t * chunk;
                if (b >= rows.size()) break;
                workers.emplace_back(worker, b, std::min(rows.size(), b + chunk));
            }
            worker(0, std::min(rows.size(), chunk));
            for (auto &w : workers) w.join();
            return;
        }
    }
    auto decode = ggml_get_type_traits(table->type)->to_float;
    for (size_t j = 0; j < rows.size(); ++j) {
        const auto *src = base + size_t(rows[j]) * stride;
        if (packed) std::memcpy(reinterpret_cast<char *>(dst) + j * stride, src, stride);
        else decode(src, dst + j * width, width);
    }
}
#ifdef QWENEDGE_HAS_CUDA
static void post_tree_ple(PleGraphLookup &, std::vector<int> &);
#endif
void Plan::hash(int pos, std::span<const int> tokens, const std::function<void()> &after_signal) {
    auto &rows = ple_indices;
    rows.resize(tokens.size() * s.moduli.size());
    if (!tree_verification) hash_ple_rows(s, pos, tokens, mem.token_history, rows);
    else {
        // PLE hashes follow parents, never adjacent physical siblings.
        for (int t = 0; t < int(tokens.size()); ++t) {
            uint64_t mixed = uint64_t(tokens[t]) * s.multipliers[0];
            bool cut = false;
            int ancestor = t, back = pos;
            for (int j = 1; j < s.ngram; ++j) {
                if (ancestor >= 0) {
                    const auto parent = mem.tree_result.rows[ancestor].parent;
                    ancestor = parent == QWENEDGE_DFLASH_TREE_ROOT ? -1 : int(parent);
                }
                const int prev = ancestor >= 0 ? tokens[ancestor] : (--back < 0 ? s.eos : mem.token_history[back]);
                cut = cut || prev == s.eos;
                mixed ^= uint64_t(cut ? s.eos : prev) * s.multipliers[j];
                for (int g = 0; g < s.per_gram; ++g) {
                    int h = (j - 1) * s.per_gram + g;
                    rows[t * s.offsets.size() + h] = int(s.offsets[h] + mixed % s.moduli[h]);
                }
            }
        }
    }
#ifdef QWENEDGE_HAS_CUDA
    if (tree_verification && ple_graph_lookup) {
        post_tree_ple(*ple_graph_lookup, rows);
        if (after_signal) after_signal();
        return;
    }
#endif
    if (!ple_input) {
#ifdef __APPLE__
        model.prefetch_rows(*ple_table, rows);
#endif
        ggml_backend_tensor_set(hash_rows, rows.data(), 0, rows.size() * sizeof(int));
        return;
    }
    const auto bytes = ggml_nbytes(ple_input);
    const bool packed = (ple_input->type == GGML_TYPE_IQ4_NL || ple_input->type == GGML_TYPE_Q8_0);
#ifdef QWENEDGE_HAS_CUDA
    if (pass == Pass::Prefill && use_ple_staging && mem.cuda_prefetched_ple.table) {
        auto &batch = mem.cuda_prefetched_ple;
        const bool match = packed && batch.table == ple_table && batch.bytes == bytes && batch.rows == rows &&
                           batch.slot >= 0 && batch.slot < 2 && mem.ple_staging[batch.slot] &&
                           mem.ple_staging_bytes[batch.slot] >= bytes;
        batch.table = nullptr;
        if (match) {
            mem.ple_staging_slot = batch.slot;
            void *prefetched_dst = ggml_backend_buffer_get_base(mem.ple_staging[batch.slot].get());
            ggml_backend_tensor_set_async(devices.fast(), ple_input, prefetched_dst, 0, bytes);
            if (after_signal) after_signal();
            return;
        }
    }
    const bool staged = use_ple_staging && mem.ple_staging[mem.ple_staging_slot] &&
                        mem.ple_staging_bytes[mem.ple_staging_slot] >= bytes;
    if (!staged && ple_values.size() * sizeof(float) < bytes)
        ple_values.resize((bytes + sizeof(float) - 1) / sizeof(float));
    auto *dst = staged ? static_cast<float *>(ggml_backend_buffer_get_base(mem.ple_staging[mem.ple_staging_slot].get()))
                       : ple_values.data();
#else
    const bool staged = bool(ple_staging);
    auto *dst = staged ? static_cast<float *>(ggml_backend_buffer_get_base(ple_staging.get())) : ple_values.data();
#endif
#ifdef _WIN32
    if (packed && model.gather_windows_ple(*ple_table, rows, dst)) {
        if (staged) ggml_backend_tensor_set_async(devices.fast(), ple_input, dst, 0, bytes);
        else ggml_backend_tensor_set(ple_input, dst, 0, bytes);
        if (after_signal) after_signal();
        return;
    }
#endif
#ifdef __APPLE__
#ifdef QWENEDGE_HAS_METAL
    // Runner joined the lookahead task before running this plan. Compare
    // the actual n-gram rows (including the preceding history), not just
    // the token count. Upload the packed bytes before starting the next job.
    if (pass == Pass::Prefill && mem.prefetched_ple.table) {
        auto &batch = mem.prefetched_ple;
        const bool match = packed && !staged && batch.table == ple_table &&
                           batch.data.size() == bytes && batch.rows == rows;
        batch.table = nullptr;
        if (match) {
            ggml_backend_tensor_set(ple_input, batch.data.data(), 0, bytes);
            if (after_signal) after_signal();
            return;
        }
    }
    if (packed && pass == Pass::Verify && split && s.ple_layer > 0 &&
        split->submit_async_ple(model, *ple_table, rows, ple_input)) {
        if (after_signal) after_signal();
        return;
    }
#endif
    if (packed && model.gather_ple_rows(*ple_table, rows, dst)) {
        if (staged) ggml_backend_tensor_set_async(devices.fast(), ple_input, dst, 0, bytes);
        else ggml_backend_tensor_set(ple_input, dst, 0, bytes);
        if (after_signal) after_signal();
        return;
    }
    model.prefetch_rows(*ple_table, rows);
#endif
    read_ple_rows(ple_table, rows, dst, packed, model.is_ple_warm());
    if (staged) ggml_backend_tensor_set_async(devices.fast(), ple_input, dst, 0, bytes);
    else ggml_backend_tensor_set(ple_input, dst, 0, bytes);
    if (after_signal) after_signal();
}
void Runner::advise_ple(int pos, std::span<const int> tokens) {
#if defined(__APPLE__) || defined(_WIN32)
    if (shape.ple_layer < 0 || shape.ple_layer >= shape.layers || memory.token_history.empty() || tokens.empty())
        return;
    auto *table = model.find("per_layer_token_embd.weight");
#ifdef _WIN32
    if (tokens.size() > 8 ||
        !table || !model.has_windows_ple() || table->type != GGML_TYPE_IQ4_NL)
        return;
#else
    if (!table || !table->buffer || !ggml_backend_buffer_is_host(table->buffer))
        return;
#endif
    const size_t total = tokens.size() * shape.moduli.size();
    int small_rows[128];
    std::vector<int> large_rows;
    int *rows = total <= 128 ? small_rows : (large_rows.resize(total), large_rows.data());
    for (int t = 0; t < int(tokens.size()); ++t) {
        uint64_t mixed = uint64_t(tokens[t]) * shape.multipliers[0];
        bool cut = false;
        for (int j = 1; j < shape.ngram; ++j) {
            int back = pos + t - j;
            int prev = back < 0 ? shape.eos : (back < pos ? memory.token_history[back] : tokens[back - pos]);
            cut = cut || prev == shape.eos;
            mixed ^= uint64_t(cut ? shape.eos : prev) * shape.multipliers[j];
            for (int g = 0; g < shape.per_gram; ++g) {
                int h = (j - 1) * shape.per_gram + g;
                rows[t * shape.offsets.size() + h] = int(shape.offsets[h] + mixed % shape.moduli[h]);
            }
        }
    }
#ifdef QWENEDGE_HAS_METAL
    if (split && total <= 128 && split->submit_async_ple_warm(model, *table, {rows, total}))
        return;
#endif
    wait_ple_prefetch();
#if defined(__APPLE__) && defined(QWENEDGE_HAS_METAL)
    // The direct reader already gathers every requested row while warming
    // the row cache. Keep that result for this runner's next group.
    if (memory.metal_batch.active() && tokens.size() >= 256 &&
        table->type == GGML_TYPE_IQ4_NL && ggml_is_contiguous(table)) {
        auto &batch = memory.prefetched_ple;
        batch.table = nullptr;
        batch.rows.assign(rows, rows + total);
        ple_prefetch_future = std::async(std::launch::async, [m = &model, table, &batch] {
            batch.data.resize(batch.rows.size() * table->nb[1]);
            if (m->gather_ple_rows(*table, batch.rows, batch.data.data()))
                batch.table = table;
            else
                m->advise_ple_uncached(*table, batch.rows);
        });
        return;
    }
#endif
#ifdef _WIN32
    // A cached row has no I/O to overlap; avoid a thread and duplicate gathers.
    if (!model.windows_ple_missing({rows, total})) return;
#endif
    std::vector<int> rows_copy(rows, rows + total);
    ple_prefetch_future = std::async(std::launch::async, [m = &model, table, r = std::move(rows_copy)] {
#ifdef _WIN32
        std::vector<unsigned char> staging(r.size() * table->nb[1]);
        if (!m->gather_windows_ple(*table, r, staging.data()))
            throw std::runtime_error("PLE draft prefetch reader became unavailable");
#else
        m->advise_ple_uncached(*table, r);
#endif
    });
#elif defined(QWENEDGE_HAS_CUDA)
    if (!devices.gpu || shape.ple_layer < 0 || shape.ple_layer >= shape.layers ||
        memory.token_history.empty() || tokens.size() < 256)
        return;
    auto *table = model.find("per_layer_token_embd.weight");
    if (!table || (table->type != GGML_TYPE_IQ4_NL && table->type != GGML_TYPE_Q8_0) ||
        !table->buffer || !ggml_backend_buffer_is_host(table->buffer) || !ggml_is_contiguous(table))
        return;
    wait_ple_prefetch();
    const size_t total = tokens.size() * shape.moduli.size();
    const size_t bytes = total * table->nb[1];
    const int next_slot = memory.ple_staging_slot ^ 1;
    if (!memory.ple_staging[next_slot] || memory.ple_staging_bytes[next_slot] < bytes)
        return;
    // Snapshot preceding ngram history + tokens so the worker never reads memory.token_history concurrently.
    const int ctx_back = std::min(pos, std::max(0, shape.ngram));
    std::vector<int> prefix(ctx_back);
    for (int k = 0; k < ctx_back; ++k) prefix[k] = memory.token_history[pos - ctx_back + k];
    std::vector<int> toks(tokens.begin(), tokens.end());
    auto &batch = memory.cuda_prefetched_ple;
    batch.table = nullptr;
    batch.slot = next_slot;
    batch.bytes = bytes;
    float *dst = static_cast<float *>(ggml_backend_buffer_get_base(memory.ple_staging[next_slot].get()));
    const Shape sh = shape;
    const bool warm = model.is_ple_warm();
    ple_prefetch_future = std::async(
        std::launch::async,
        [table, dst, warm, sh, ctx_back, prefix = std::move(prefix), toks = std::move(toks), &batch]() {
            batch.rows.resize(toks.size() * sh.moduli.size());
            for (int t = 0; t < int(toks.size()); ++t) {
                uint64_t mixed = uint64_t(toks[t]) * sh.multipliers[0];
                bool cut = false;
                for (int j = 1; j < sh.ngram; ++j) {
                    const int rel = t - j;
                    int prev = sh.eos;
                    if (rel >= 0) prev = toks[rel];
                    else if (ctx_back + rel >= 0) prev = prefix[ctx_back + rel];
                    cut = cut || prev == sh.eos;
                    mixed ^= uint64_t(cut ? sh.eos : prev) * sh.multipliers[j];
                    for (int g = 0; g < sh.per_gram; ++g) {
                        const int h = (j - 1) * sh.per_gram + g;
                        batch.rows[t * sh.offsets.size() + h] = int(sh.offsets[h] + mixed % sh.moduli[h]);
                    }
                }
            }
            read_ple_rows(table, batch.rows, dst, true, warm);
            batch.table = table;
        });
#else
    (void)pos;
    (void)tokens;
#endif
}
void Runner::queue_ple_prefetch(int pos, std::span<const int> tokens) {
    next_ple_pos = pos;
    next_ple_tokens.assign(tokens.begin(), tokens.end());
}
void Runner::wait_ple_prefetch() {
    if (ple_prefetch_future.valid()) {
        ple_prefetch_future.get();
    }
}
#ifdef QWENEDGE_HAS_CUDA
struct PleGraphLookup {
    const Shape &shape;
    const Weights *owner = nullptr;
    Tensor *table;
    std::vector<int> &history;
    int tokens;
    std::vector<int> rows;
    void *host_alloc = nullptr;
    PleMailbox *host_box = nullptr;
    PleMailbox *dev_box = nullptr;
    char *host_rows = nullptr;
    const void *dev_rows = nullptr;
    uint32_t expected_seq = 0;
    bool tree_rows = false;

    static void check(cudaError_t status) {
        if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
    PleGraphLookup(const Shape &s, const Weights *w, Tensor *weight, std::vector<int> &past, int count)
        : shape(s), owner(w), table(weight), history(past), tokens(count), rows(count * s.moduli.size()) {
        if (count < 1 || count > 16)
            throw std::invalid_argument("Unsupported PLE mailbox token count");
        const size_t header_bytes = (sizeof(PleMailbox) + 127) & ~size_t(127);
        const size_t payload_bytes = rows.size() * table->nb[1];
        const size_t need_bytes = header_bytes + payload_bytes;
        void *dev_raw = nullptr;
        {
            std::lock_guard<std::mutex> lock(pinned_pool_mu());
            auto &pool = pinned_pool();
            for (size_t idx = 0; idx < pool.size(); ++idx) {
                if (pool[idx].bytes >= need_bytes) {
                    host_alloc = pool[idx].host;
                    dev_raw    = pool[idx].dev;
                    alloc_bytes = pool[idx].bytes;
                    pool.erase(pool.begin() + ptrdiff_t(idx));
                    break;
                }
            }
        }
        if (!host_alloc) {
            check(cudaHostAlloc(&host_alloc, need_bytes, cudaHostAllocMapped));
            check(cudaHostGetDevicePointer(&dev_raw, host_alloc, 0));
            alloc_bytes = need_bytes;
        }
        auto *dev_base = static_cast<char *>(dev_raw);
        std::memset(host_alloc, 0, need_bytes);
        host_box = static_cast<PleMailbox *>(host_alloc);
        dev_box = reinterpret_cast<PleMailbox *>(dev_base);
        host_rows = static_cast<char *>(host_alloc) + header_bytes;
        dev_rows = dev_base + header_bytes;
    }
    size_t alloc_bytes = 0;
    struct PinnedBuf { void *host; void *dev; size_t bytes; };
    static std::mutex &pinned_pool_mu() { static std::mutex m; return m; }
    static std::vector<PinnedBuf> &pinned_pool() { static std::vector<PinnedBuf> v; return v; }
    ~PleGraphLookup() {
        if (host_alloc) {
            std::lock_guard<std::mutex> lock(pinned_pool_mu());
            auto &pool = pinned_pool();
            if (pool.size() < 8) {
                pool.push_back({host_alloc, static_cast<void *>(dev_box), alloc_bytes});
            } else {
                cudaFreeHost(host_alloc);
            }
        }
    }
};
// The host already has the physical tree and its ancestor hashes. Publish
// the request before launching verification so disk reads can overlap the
// graph launch and the layers preceding PLE. Each plan owns one mailbox.
static bool try_build_ple_hash_params(const Shape &s, PleHashParams &hp) {
    if (s.ngram < 2 || s.ngram > PleHashParams::kMaxNgram || s.per_gram <= 0 ||
        s.offsets.empty() || s.offsets.size() > PleHashParams::kMaxHeads ||
        s.multipliers.size() < size_t(s.ngram) || s.moduli.size() != s.offsets.size())
        return false;
    hp.ngram = s.ngram;
    hp.per_gram = s.per_gram;
    hp.n_heads = int(s.offsets.size());
    hp.eos = s.eos;
    for (int j = 0; j < s.ngram; ++j) hp.multipliers[j] = s.multipliers[j];
    for (int h = 0; h < hp.n_heads; ++h) {
        hp.offsets[h] = s.offsets[h];
        hp.moduli[h] = s.moduli[h];
    }
    return true;
}
Tensor *Plan::publish_ple_lookup() {
    if (devices.gpu && pass == Pass::Verify && draft_ids && control && !mem.host_buffer && n <= 16 &&
        s.ple_layer > 0) {
        auto *chk_table = model.get("per_layer_token_embd.weight");
        PleHashParams hp_chk;
        if (ple_prev && !tree_verification &&
            (chk_table->type == GGML_TYPE_IQ4_NL || chk_table->type == GGML_TYPE_Q8_0) &&
            chk_table->buffer && ggml_backend_buffer_is_host(chk_table->buffer) &&
            ggml_is_contiguous(chk_table) && chk_table->nb[1] <= 576 &&
            try_build_ple_hash_params(s, hp_chk) &&
            ple_direct_register_cuda(chk_table->data, ggml_nbytes(chk_table)) != nullptr) {
            return nullptr;
        }
        auto *table = model.get("per_layer_token_embd.weight");
        if ((table->type == GGML_TYPE_IQ4_NL || table->type == GGML_TYPE_Q8_0) && table->buffer &&
            ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table)) {
            ple_graph_lookup = std::make_shared<PleGraphLookup>(s, &model, table, mem.token_history, n);
            auto *ple_pending = ple_mailbox_publish(c, ids, positions, ple_graph_lookup->dev_box);
            ggml_backend_sched_set_tensor_backend(sched, ple_pending, devices.fast());
            expand(ple_pending);
            return ple_pending;
        }
    }
    return nullptr;
}

static void post_tree_ple(PleGraphLookup &p, std::vector<int> &rows) {
    p.rows.swap(rows);
    p.tree_rows = true;
    std::atomic_ref<uint32_t>(p.host_box->published).store(p.expected_seq + 1, std::memory_order_release);
}
bool ple_needs_async_service(const PleGraphLookup &p) {
    return p.tree_rows || p.expected_seq < 4;
}
void service_ple_lookup(PleGraphLookup &p) {
    if (p.host_box->timed_out)
        throw std::runtime_error("PLE mailbox timed out");
    const uint32_t target = ++p.expected_seq;
    std::atomic_ref<uint32_t> published(p.host_box->published);
    std::atomic_ref<uint32_t> completed(p.host_box->completed);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    unsigned spins = 0;
    while (published.load(std::memory_order_acquire) != target) {
        if ((++spins & 1023u) == 0 && std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("Timed out waiting for GPU PLE token publication");
#if defined(_M_X64) || defined(__x86_64__)
        _mm_pause();
#endif
    }
    if (!p.tree_rows) {
        const int pos = p.host_box->pos;
        const int count = std::clamp(int(p.host_box->count), 1, p.tokens);
        hash_ple_rows(p.shape, pos, {p.host_box->tokens, size_t(count)}, p.history, p.rows);
    }
#ifdef _WIN32
    if (p.owner && p.owner->gather_windows_ple(*p.table, p.rows, p.host_rows)) {
        completed.store(target, std::memory_order_release);
        return;
    }
#endif
    const auto *base = static_cast<const char *>(p.table->data);
    const size_t stride = p.table->nb[1];
    if (!p.owner || !p.owner->is_ple_warm())
        prefetch_ple_pages(base, stride, p.rows);
#if defined(_M_X64) || defined(__x86_64__)
    for (size_t j = 0; j < p.rows.size(); ++j) {
        const char *src = base + size_t(p.rows[j]) * stride;
        _mm_prefetch(src, _MM_HINT_T0);
        _mm_prefetch(src + 64, _MM_HINT_T0);
    }
#endif
    for (size_t j = 0; j < p.rows.size(); ++j)
        std::memcpy(p.host_rows + j * stride, base + size_t(p.rows[j]) * stride, stride);
    completed.store(target, std::memory_order_release);
}
void check_ple_lookup(const PleGraphLookup &p) {
    if (p.host_box->timed_out)
        throw std::runtime_error("GPU timed out waiting for PLE mailbox rows");
}
#endif
Tensor *Plan::ple_embedding(Tensor *dependency, Tensor *published) {
    auto *table = ple_table = model.get("per_layer_token_embd.weight");
    bool direct_host = false;
#ifdef _WIN32
    direct_host = model.has_windows_ple();
#endif
    for (size_t h = 0; h < s.offsets.size(); ++h) {
        if (s.offsets[h] > uint64_t(table->ne[1]) || s.moduli[h] > uint64_t(table->ne[1]) - s.offsets[h] ||
            s.offsets[h] + s.moduli[h] > uint64_t(INT32_MAX))
            throw std::runtime_error("Invalid PLE row range");
    }
    Tensor *selected;
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && (table->type == GGML_TYPE_IQ4_NL || table->type == GGML_TYPE_Q8_0) &&
        (direct_host || (table->buffer && ggml_backend_buffer_is_host(table->buffer))) && ggml_is_contiguous(table)) {
        const bool host_tree = tree_verification && direct_host && s.ple_layer > 0 && dependency;
        PleHashParams hp_direct;
        const PleDevMap *dev_map = nullptr;
        if (pass == Pass::Verify && ple_prev && !tree_verification && !direct_host && !mem.host_buffer && n <= 16 &&
            table->nb[1] <= 576 && try_build_ple_hash_params(s, hp_direct)) {
            dev_map = ple_direct_register_cuda(table->data, ggml_nbytes(table));
        }
        if (dev_map) {
            selected = ple_direct_gather_cuda(c, ids, ple_prev, dependency, dev_map, hp_direct,
                                              int(table->ne[0]), int(table->nb[1]), n, table->type);
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        } else if (pass == Pass::Verify && (draft_ids || host_tree) && control && !mem.host_buffer && n <= 16) {
            if (host_tree) {
                ple_graph_lookup = std::make_shared<PleGraphLookup>(s, &model, table, mem.token_history, n);
                published = control;
            } else if (!published) {
                ple_graph_lookup = std::make_shared<PleGraphLookup>(s, &model, table, mem.token_history, n);
                published = ple_mailbox_publish(c, ids, positions, ple_graph_lookup->dev_box);
                ggml_backend_sched_set_tensor_backend(sched, published, devices.fast());
                expand(published);
            }
            selected = ple_mailbox_unpack_iq4(c, published, dependency, ple_graph_lookup->dev_box,
                                              ple_graph_lookup->dev_rows, int(table->ne[0]),
                                              n * int(s.offsets.size()), table->type);
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        } else {
            ple_input = input(table->type, int(table->ne[0]), n * int(s.offsets.size()));
            ggml_backend_sched_set_tensor_backend(sched, ple_input, devices.fast());
            const size_t need = ggml_nbytes(ple_input);
            if (mem.ple_staging_bytes[0] < need) {
                mem.ple_staging[0].reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), need));
                mem.ple_staging_bytes[0] = mem.ple_staging[0] ? need : 0;
            }
            if (pass == Pass::Prefill && n >= 256 && mem.ple_staging[0] && mem.ple_staging_bytes[1] < need) {
                mem.ple_staging[1].reset(ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), need));
                mem.ple_staging_bytes[1] = mem.ple_staging[1] ? need : 0;
            }
            use_ple_staging = (mem.ple_staging[0] != nullptr);
            if (!use_ple_staging) ple_values.resize((need + sizeof(float) - 1) / sizeof(float));
            selected = unpack_ple_rows(c, ple_input);
            ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
        }
    } else
#endif
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && table->type == GGML_TYPE_IQ4_NL && table->buffer &&
        ggml_backend_buffer_is_host(table->buffer) && ggml_is_contiguous(table)) {
        ple_input = input(GGML_TYPE_IQ4_NL, int(table->ne[0]), n * int(s.offsets.size()));
        ggml_backend_sched_set_tensor_backend(sched, ple_input, devices.fast());
        ple_values.resize((ggml_nbytes(ple_input) + sizeof(float) - 1) / sizeof(float));
        selected = metal_ple_iq4(c, ple_input, dependency);
        ggml_backend_sched_set_tensor_backend(sched, selected, devices.fast());
    } else
#endif
    {
        hash_rows = input(GGML_TYPE_I32, n * int(s.offsets.size()));
        selected = ggml_get_rows(c, table, hash_rows);
        ggml_backend_sched_set_tensor_backend(sched, selected, devices.cpu.get());
    }
    return ggml_reshape_2d(c, selected, table->ne[0] * s.offsets.size(), n);
}
Tensor *Plan::ple(int i, Tensor *x, Tensor *emb) {
    auto gamma = [&](const char *key) { return ggml_reshape_2d(c, weight(i, key), s.hidden, s.hc); };
    auto *key = ggml_reshape_3d(c, project(i, "ple_key.weight", emb), s.hidden, s.hc, n);
    auto *val_raw = project(i, "ple_value.weight", emb);
    int channels = s.hidden * s.hc;
    Tensor *gated = nullptr, *normed = nullptr;
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && !mem.host_buffer && x->type == GGML_TYPE_F32 && key->type == GGML_TYPE_F32 &&
        val_raw->type == GGML_TYPE_F32 && (s.hidden % 4) == 0 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(key) && ggml_is_contiguous(val_raw)) {
        auto *gq = gamma("ple_norm_query.weight");
        auto *gk = gamma("ple_norm_key.weight");
        auto *gc = gamma("ple_norm_conv.weight");
        if (gq->type == GGML_TYPE_F32 && gk->type == GGML_TYPE_F32 && gc->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(gq) && ggml_is_contiguous(gk) && ggml_is_contiguous(gc)) {
            ple_gate_norm_cuda(c, x, key, val_raw, gq, gk, gc, s.eps, gated, normed);
            ggml_backend_sched_set_tensor_backend(sched, gated->view_src, devices.fast());
        }
    }
#endif
    if (!gated) {
        auto *q = norm(x, gamma("ple_norm_query.weight"));
        auto *score =
            ggml_scale(c, ggml_sum_rows(c, ggml_mul(c, norm(key, gamma("ple_norm_key.weight")), q)),
                       1.f / std::sqrt(float(s.hidden)));
        auto *magnitude = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, score), 1e-6f, INFINITY));
        auto *gate = ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, score), magnitude));
        auto *v = ggml_repeat_4d(c, ggml_reshape_3d(c, val_raw, s.hidden, 1, n),
                                 s.hidden, s.hc, n, 1);
        gated = ggml_mul(c, v, gate);
        normed = norm(gated, gamma("ple_norm_conv.weight"));
    }
    auto *kernel = weight(i, "ple_conv1d.weight");
    int h = (int(kernel->ne[0]) - 1) * s.ngram;
    auto *state = mem.layers[i].ple;
    int slots = pass == Pass::Prefill ? 1 : std::min(n, mem.slots);
#ifdef QWENEDGE_HAS_METAL
    if (devices.gpu && !mem.host_buffer && h <= 24 &&
        kernel->type == GGML_TYPE_F16 && kernel->ne[0] == 4 && kernel->ne[1] == channels &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(normed) && ggml_is_contiguous(gated) &&
        ggml_is_contiguous(x)) {
        auto *out = metal_ple_conv(c, normed, state, snapshot_index(), kernel, gated, x, s.ngram, slots, tree_rows);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
#ifdef QWENEDGE_HAS_CUDA
    const bool cuda_ple_tap = (kernel->type == GGML_TYPE_F16 || kernel->type == GGML_TYPE_BF16 || kernel->type == GGML_TYPE_F32);
    if (devices.gpu && !mem.host_buffer && n <= 8 && h + n <= 24 &&
        cuda_ple_tap && kernel->ne[0] == 4 && kernel->ne[1] == channels &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(normed) && ggml_is_contiguous(gated) &&
        ggml_is_contiguous(x)) {
        auto *out = ple_state_convolution(c, normed, state, snapshot_index(), kernel, gated, x, s.ngram, slots, tree_rows);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (devices.gpu && !mem.host_buffer && !tree_verification && n > 8 && n >= h + slots - 1 &&
        (channels % 4) == 0 && cuda_ple_tap && kernel->ne[0] == 4 && kernel->ne[1] == channels &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(normed) && ggml_is_contiguous(gated) &&
        ggml_is_contiguous(x)) {
        auto *out = ple_prefill_convolution(c, normed, state, snapshot_index(), kernel, gated, x, s.ngram, slots);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
    if (tree_verification) throw std::runtime_error("CUDA tree requires supported PLE convolution geometry");
#endif
    auto *fresh = ggml_transpose(c, ggml_reshape_2d(c, normed, channels, n));
    auto *previous = ggml_reshape_2d(c, ggml_get_rows(c, state, snapshot_index()), h, channels);
    auto *padded = ggml_concat(c, previous, fresh, 0);
    for (int j = 0; j < slots; ++j) {
        auto *src = ggml_view_2d(c, padded, h, channels, padded->nb[1], (n - j) * sizeof(float));
        auto *dst = ggml_view_2d(c, state, h, channels, h * sizeof(float), j * state->nb[1]);
        expand(ggml_cpy(c, src, dst));
    }
#ifdef QWENEDGE_HAS_CUDA
    if (devices.gpu && cuda_ple_tap && kernel->ne[0] == 4 && kernel->ne[1] == channels &&
        ggml_is_contiguous(kernel) && ggml_is_contiguous(padded) && ggml_is_contiguous(gated) && ggml_is_contiguous(x)) {
        auto *out = ple_convolution(c, padded, kernel, gated, x);
        ggml_backend_sched_set_tensor_backend(sched, out, devices.fast());
        return out;
    }
#endif
    Tensor *conv = nullptr;
    for (int j = 0; j < kernel->ne[0]; ++j) {
        auto *shifted = ggml_view_2d(c, padded, n, channels, padded->nb[1], j * s.ngram * sizeof(float));
        auto *tap = ggml_cont(c, ggml_view_2d(c, kernel, 1, channels, kernel->nb[1], j * kernel->nb[0]));
        tap = ggml_reshape_1d(c, tap, channels);
        if (tap->type != GGML_TYPE_F32)
            tap = ggml_cast(c, tap, GGML_TYPE_F32);
        auto *term = ggml_mul(c, ggml_cont(c, ggml_transpose(c, shifted)), tap);
        conv = conv ? ggml_add(c, conv, term) : term;
    }
    return ggml_add(c, x, ggml_add(c, gated, ggml_reshape_3d(c, ggml_silu(c, conv), s.hidden, s.hc, n)));
}

} // namespace qwenedge::native
