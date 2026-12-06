#include "gpu_moe.hpp"
#include "runtime/env.hpp"
#include "backend/cuda/dispatch.hpp"
#include "offload/registered_weights.hpp"
#include <array>
#include <cstring>

namespace slave::native {
namespace {
struct DraftPlacement {
    int map[256], owner[256], copy_count, source[8], destination[8];
    unsigned touched[256], frequency[256], clock;
};
// Mark all hits before picking a victim so the current eight routes stay resident.
__global__ void place_draft_routes(DraftPlacement *p, const int *ids, int *mapped, int slots, unsigned decay) {
    const int lane = threadIdx.x;
    if (p->clock == ~0u) {
        for (int j=lane; j<256; j+=32) p->touched[j] = 0;
        __syncwarp();
        if (!lane) p->clock = 0;
        __syncwarp();
    }
    if (!lane) { ++p->clock; p->copy_count = 0; }
    __syncwarp();
    if (decay && !(p->clock & decay)) {
        for (int j=lane; j<256; j+=32) p->frequency[j] >>= 1;
        __syncwarp();
    }
    if (lane < 8) {
        if (decay) ++p->frequency[ids[lane]];
        const int slot = p->map[ids[lane]];
        if (slot >= 0) p->touched[slot] = p->clock;
    }
    __syncwarp();
    for (int i = 0; i < 8; ++i) {
        const int expert = ids[i];
        int slot = p->map[expert];
        if (slot < 0) {
            unsigned long long best = ~0ull;
            for (int j = lane; j < slots; j += 32) {
                if (p->touched[j] == p->clock) continue;
                const unsigned age = min(p->clock - p->touched[j], 0xffffu);
                const unsigned freq = decay && p->owner[j] >= 0 ? min(p->frequency[p->owner[j]],0xffffu) : 0u;
                const unsigned rank = p->owner[j] < 0 ? 0u : 1u + (freq << 16) + (0xffffu - age);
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
__global__ void fill_draft_routes(const DraftPlacement *p, DraftBank gate, DraftBank up, DraftBank down, int first) {
    const int type = first + blockIdx.y;
    const auto bank = type == 0 ? gate : type == 1 ? up : down;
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
    unsigned decay = 0;
    cudaStream_t loader = nullptr;
    cudaEvent_t starts = nullptr, filled = nullptr;
    ~CachedDraft() override {
        if (loader) cudaStreamDestroy(loader);
        if (starts) cudaEventDestroy(starts);
        if (filled) cudaEventDestroy(filled);
        if (state) cudaFree(state);
        for (void *p : staging) if (p) cudaFreeHost(p);
    }
    int capacity() const override { return slots; }
    void resize(int requested) override {
        if (requested == slots) return;
        if (requested != 0 && (requested < 8 || requested > 256))
            throw std::invalid_argument("Invalid MTP cache size");
        buffer.reset();
        arena_.reset();
        weights.fill(nullptr);
        for (auto &bank : banks) bank.dest = nullptr;
        slots = 0;
        if (!requested) return;
        arena_ = arena(3 * ggml_tensor_overhead());
        for (size_t i=0; i<weights.size(); ++i) {
            const auto *t = original[i];
            weights[i] = ggml_new_tensor_3d(arena_.get(), t->type, t->ne[0], t->ne[1], requested);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(arena_.get(), backend));
        if (!buffer) throw std::bad_alloc();
        for (size_t i=0; i<weights.size(); ++i) {
            banks[i].dest = static_cast<uint4 *>(weights[i]->data);
            if (requested == 256) {
                const void *host = staging[i] ? staging[i] : original[i]->data;
                ggml_backend_tensor_set(weights[i], host, 0, ggml_nbytes(weights[i]));
            }
        }
        if (requested < 256) {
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
        if (slots == 256) return ids;
        auto *out = ggml_custom_4d(c, GGML_TYPE_I32, 8, 1, 1, 1, &ids, 1,
            [](Tensor *, int, int, void *) { GGML_ABORT("MTP expert cache requires CUDA"); }, 1, nullptr);
        slave_cuda_attach(out, [](Tensor *t, cudaStream_t stream, void *opaque) {
            auto &cache = *static_cast<CachedDraft *>(opaque);
            place_draft_routes<<<1,32,0,stream>>>(cache.state, static_cast<const int *>(t->src[0]->data),
                                                  static_cast<int *>(t->data), cache.slots, cache.decay);
            if (cache.loader) {
                draft_check(cudaEventRecord(cache.starts,stream));
                draft_check(cudaStreamWaitEvent(cache.loader, cache.starts,0));
                fill_draft_routes<<<dim3(8,1),128,0,cache.loader>>>(cache.state,cache.banks[0],cache.banks[1],cache.banks[2],2);
                draft_check(cudaEventRecord(cache.filled,cache.loader));
            }
            fill_draft_routes<<<dim3(8,cache.loader ? 2 : 3),128,0,stream>>>(cache.state, cache.banks[0], cache.banks[1], cache.banks[2],0);
            draft_check(cudaPeekAtLastError());
        }, this);
        return out;
    }
    Tensor *down_ids(ggml_context *c, Tensor *ids, Tensor *mid) override {
        if (!loader || slots == 256) return ids;
        Tensor *inputs[]{ids,mid};
        auto *out = ggml_custom_4d(c,GGML_TYPE_I32,8,1,1,1,inputs,2,
            [](Tensor *,int,int,void *) { GGML_ABORT("MTP expert cache requires CUDA"); },1,nullptr);
        slave_cuda_attach(out,[](Tensor *t,cudaStream_t stream,void *opaque) {
            auto &cache = *static_cast<CachedDraft *>(opaque);
            draft_check(cudaStreamWaitEvent(stream,cache.filled,0));
            draft_check(cudaMemcpyAsync(t->data,t->src[0]->data,8*sizeof(int),cudaMemcpyDeviceToDevice,stream));
        },this);
        return out;
    }
};
}
std::shared_ptr<DraftExpertCache> make_draft_expert_cache(Weights &w, ggml_backend_t gpu, int slots) {
    auto cache = std::make_shared<CachedDraft>();
    cache->backend = gpu;
    if (const char *period = std::getenv("SLAVE_Q4_MTP_FREQUENCY")) {
        const int n = std::atoi(period);
        if (n >= 2 && n <= 4096 && !(n & (n-1))) cache->decay = n-1;
    }
    if (env_flag("SLAVE_Q4_MTP_OVERLAP") && !env_flag("SLAVE_Q4_MTP_EXPERT")) {
        draft_check(cudaStreamCreateWithFlags(&cache->loader,cudaStreamNonBlocking));
        draft_check(cudaEventCreateWithFlags(&cache->starts,cudaEventDisableTiming));
        draft_check(cudaEventCreateWithFlags(&cache->filled,cudaEventDisableTiming));
    }
    const auto &names = *w.architecture.routed;
    const int layer = w.dimensions.target_blocks();
    std::array<Tensor *,3> raw{w.get(w.layer_name(layer, names.gate)), w.get(w.layer_name(layer, names.up)),
                               w.get(w.layer_name(layer, names.down))};
    cache->original = raw;
    std::vector<std::pair<const void *,size_t>> regions;
    for (size_t i = 0; i < raw.size(); ++i) {
        auto *t = raw[i];
        if (!ggml_backend_buffer_is_host(t->buffer) || t->ne[2] != 256 || !ggml_is_contiguous(t) || t->nb[2] % 16)
            throw std::invalid_argument("Unsupported MTP expert cache layout");
        regions.emplace_back(t->data, ggml_nbytes(t));
    }
    cache->registered.pin(regions);
    for (size_t i = 0; i < raw.size(); ++i) {
        const auto [data, bytes] = regions[i];
        const void *src = cache->registered.alias(data,bytes);
        if (!src) {
            draft_check(cudaHostAlloc(&cache->staging[i], bytes, cudaHostAllocMapped));
            std::memcpy(cache->staging[i], data, bytes);
            void *device = nullptr;
            draft_check(cudaHostGetDevicePointer(&device, cache->staging[i], 0));
            src = device;
        }
        cache->banks[i] = {static_cast<const uint4 *>(src), nullptr, raw[i]->nb[2]/16};
    }
    DraftPlacement initial{};
    draft_check(cudaMalloc(&cache->state, sizeof(initial)));
    cache->resize(slots);
    return cache;
}
} // namespace slave::native
