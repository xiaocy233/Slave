#include "gpu_moe.hpp"
#include "backend/cuda/dispatch.hpp"
#include "offload/registered_weights.hpp"
#include <array>
#include <cstring>

namespace qwenedge::native {
namespace {
constexpr int kMaxDraftExperts = 512;
constexpr int kMaxDraftTop = 16;

struct DraftPlacement {
    int map[kMaxDraftExperts], owner[kMaxDraftExperts], copy_count;
    int source[kMaxDraftTop], destination[kMaxDraftTop];
    unsigned touched[kMaxDraftExperts], clock;
};
// Mark all hits before picking a victim so the current routes stay resident.
__global__ void place_draft_routes(DraftPlacement *p, const int *ids, int *mapped, int slots, int n_experts, int top_k) {
    const int lane = threadIdx.x;
    if (p->clock == ~0u) {
        for (int j = lane; j < n_experts; j += 32) p->touched[j] = 0;
        __syncwarp();
        if (!lane) p->clock = 0;
        __syncwarp();
    }
    if (!lane) { ++p->clock; p->copy_count = 0; }
    __syncwarp();
    if (lane < top_k) {
        const int slot = p->map[ids[lane]];
        if (slot >= 0) p->touched[slot] = p->clock;
    }
    __syncwarp();
    for (int i = 0; i < top_k; ++i) {
        const int expert = ids[i];
        int slot = p->map[expert];
        if (slot < 0) {
            unsigned long long best = ~0ull;
            for (int j = lane; j < slots; j += 32) {
                if (p->touched[j] == p->clock) continue;
                const unsigned age = min(p->clock - p->touched[j], 0xffffu);
                const unsigned rank = p->owner[j] < 0 ? 0u : 1u + (0xffffu - age);
                const auto candidate = (static_cast<unsigned long long>(rank) << 32) | unsigned(j);
                best = min(best, candidate);
            }
            for (int d = 16; d; d >>= 1) best = min(best, __shfl_xor_sync(0xffffffffu, best, d));
            slot = int(unsigned(best));
            if (!lane) {
                if (p->owner[slot] >= 0) p->map[p->owner[slot]] = -1;
                p->owner[slot] = expert;
                p->map[expert] = slot;
                p->touched[slot] = p->clock;
                const int job = p->copy_count++;
                p->source[job] = expert;
                p->destination[job] = slot;
            }
        }
        if (!lane) mapped[i] = slot;
        __syncwarp();
    }
}
struct DraftBank { const uint4 *source; uint4 *dest; size_t stride; };
__global__ void fill_draft_routes(const DraftPlacement *p, DraftBank gate, DraftBank up, DraftBank down) {
    const auto bank = blockIdx.y == 0 ? gate : blockIdx.y == 1 ? up : down;
    for (int j = 0; j < p->copy_count; ++j) {
        const auto *source = bank.source + p->source[j] * bank.stride;
        auto *dest = bank.dest + p->destination[j] * bank.stride;
        for (size_t k = blockIdx.x * blockDim.x + threadIdx.x; k < bank.stride; k += blockDim.x * gridDim.x)
            dest[k] = source[k];
    }
}
void draft_check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(std::string("MTP expert cache: ") + cudaGetErrorString(status));
}
struct CachedDraft final : DraftExpertCache {
    Arena arena_;
    Buffer buffer;
    RegisteredWeights registered;
    std::array<Tensor *, 3> weights{};
    std::array<Tensor *, 3> original{};
    ggml_backend_t backend = nullptr;
    std::array<void *, 3> staging{};
    std::array<DraftBank, 3> banks{};
    DraftPlacement *state = nullptr;
    int slots = 0;
    int n_experts = 0;
    int top_k = 0;
    bool host_pinned = false;
    ~CachedDraft() override {
        if (state) cudaFree(state);
        for (void *p : staging) if (p) cudaFreeHost(p);
    }
    void ensure_dynamic_backing() {
        if (host_pinned) return;
        std::vector<std::pair<const void *, size_t>> regions;
        for (auto *t : original) regions.emplace_back(t->data, ggml_nbytes(t));
        registered.pin(regions);
        for (size_t i = 0; i < original.size(); ++i) {
            const auto [data, bytes] = regions[i];
            const void *src = registered.alias(data, bytes);
            if (!src) {
                draft_check(cudaHostAlloc(&staging[i], bytes, cudaHostAllocMapped));
                std::memcpy(staging[i], data, bytes);
                void *device = nullptr;
                draft_check(cudaHostGetDevicePointer(&device, staging[i], 0));
                src = device;
            }
            banks[i].source = static_cast<const uint4 *>(src);
            banks[i].stride = original[i]->nb[2] / 16;
        }
        if (!state) draft_check(cudaMalloc(&state, sizeof(DraftPlacement)));
        host_pinned = true;
    }
    int capacity() const override { return slots; }
    int max_capacity() const override { return n_experts; }
    size_t expert_bytes() const override {
        return original[0]->nb[2] + original[1]->nb[2] + original[2]->nb[2];
    }
    size_t allocated_device_bytes() const override {
        return releasable_bytes() + (state ? sizeof(*state) : 0);
    }
    size_t releasable_bytes() const override { return buffer ? ggml_backend_buffer_get_size(buffer.get()) : 0; }
    void resize(int requested) override {
        if (requested == slots) return;
        if (requested != 0 && (requested < top_k || requested > n_experts))
            throw std::invalid_argument("Invalid MTP cache size");
        buffer.reset();
        arena_.reset();
        weights.fill(nullptr);
        for (auto &bank : banks) bank.dest = nullptr;
        slots = 0;
        if (!requested) return;
        if (requested < n_experts) ensure_dynamic_backing();
        arena_ = arena(3 * ggml_tensor_overhead());
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto *t = original[i];
            weights[i] = ggml_new_tensor_3d(arena_.get(), t->type, t->ne[0], t->ne[1], requested);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(arena_.get(), backend));
        if (!buffer) throw std::bad_alloc();
        for (size_t i = 0; i < weights.size(); ++i) {
            banks[i].dest = static_cast<uint4 *>(weights[i]->data);
            if (requested == n_experts) {
                const void *host = staging[i] ? staging[i] : original[i]->data;
                ggml_backend_tensor_set(weights[i], host, 0, ggml_nbytes(weights[i]));
            }
        }
        if (requested < n_experts) {
            DraftPlacement initial{};
            std::memset(initial.map, -1, sizeof(initial.map));
            std::memset(initial.owner, -1, sizeof(initial.owner));
            draft_check(cudaMemcpy(state, &initial, sizeof(initial), cudaMemcpyHostToDevice));
        }
        slots = requested;
    }
    Tensor *gather(ggml_context *c, Tensor *ids, Tensor *&gate, Tensor *&up, Tensor *&down) override {
        if (!slots) throw std::logic_error("MTP experts are not allocated");
        gate = weights[0]; up = weights[1]; down = weights[2];
        if (slots == n_experts) return ids;
        auto *out = ggml_custom_4d(c, GGML_TYPE_I32, top_k, 1, 1, 1, &ids, 1,
            [](Tensor *, int, int, void *) { GGML_ABORT("MTP expert cache requires CUDA"); }, 1, nullptr);
        qwenedge_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *opaque) {
            auto &cache = *static_cast<CachedDraft *>(opaque);
            place_draft_routes<<<1, 32, 0, stream>>>(cache.state, static_cast<const int *>(t->src[0]->data),
                                                     static_cast<int *>(t->data), cache.slots,
                                                     cache.n_experts, cache.top_k);
            fill_draft_routes<<<dim3(16, 3), 128, 0, stream>>>(cache.state, cache.banks[0], cache.banks[1], cache.banks[2]);
            draft_check(cudaPeekAtLastError());
        }, this, /*capturable=*/true);
        return out;
    }
};
}
std::shared_ptr<DraftExpertCache> make_draft_expert_cache(Weights &w, ggml_backend_t gpu, int slots) {
    auto cache = std::make_shared<CachedDraft>();
    cache->backend = gpu;
    const auto &names = *w.architecture.routed;
    const int layer = w.dimensions.target_blocks();
    const int n_experts = w.dimensions.experts;
    const int top_k = w.dimensions.used;
    if (n_experts < 1 || n_experts > kMaxDraftExperts || top_k < 1 || top_k > kMaxDraftTop)
        throw std::invalid_argument("Unsupported MTP expert count or top_k");
    std::array<Tensor *, 3> raw{w.get(w.layer_name(layer, names.gate)), w.get(w.layer_name(layer, names.up)),
                                w.get(w.layer_name(layer, names.down))};
    for (auto *t : raw) {
        if (!ggml_backend_buffer_is_host(t->buffer) || t->ne[2] != n_experts || !ggml_is_contiguous(t) || t->nb[2] % 16)
            throw std::invalid_argument("Unsupported MTP expert cache layout");
    }
    cache->n_experts = n_experts;
    cache->top_k = top_k;
    cache->original = raw;
    cache->resize(std::min(slots, n_experts));
    return cache;
}
} // namespace qwenedge::native
