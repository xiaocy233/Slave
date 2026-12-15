#include "gpu_moe.hpp"
#include "backend/cuda/dispatch.hpp"
#include "iq_moe.h"
#include <string>

namespace qwenedge::native {
namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Resident CUDA experts: ") + cudaGetErrorString(status));
}
struct ResidentExperts final : GpuMoe {
    std::vector<IqExpertWeights> layers;
    explicit ResidentExperts(int n) : layers(n) {}

    static void misplaced(Tensor *, int, int, void *) {
        throw std::runtime_error("Resident CUDA experts were assigned to the CPU");
    }
    static void launch(Tensor *dst, cudaStream_t stream, void *ctx) {
        const auto &moe = *static_cast<const IqExpertWeights *>(ctx);
        const int n = int(dst->src[0]->ne[1]);
        float *y = static_cast<float *>(dst->data);
        size_t count = size_t(n) * dst->src[0]->ne[0];
        check(run_iq_experts(moe, static_cast<const float *>(dst->src[0]->data),
                             static_cast<const int *>(dst->src[1]->data),
                             static_cast<const float *>(dst->src[2]->data), n, y, y + count,
                             ggml_nbytes(dst) - count * sizeof(float), stream,
                             dst->op_params[6] ? static_cast<const int *>(dst->src[3]->data) : nullptr,
                             dst->op_params[7] ? dst->src[3 + dst->op_params[6]]->data : nullptr));
    }
    Tensor *routed(ggml_context *c, ggml_backend_sched_t sched, ggml_backend_t dev, int i, Tensor *x,
                   Tensor *ids, Tensor *weights, Tensor *active_rows, Tensor *q8) const override {
        if (i < 0 || size_t(i) >= layers.size() || !layers[i].up || ids->ne[0] != IqExpertKernel::top ||
            x->ne[0] != IqExpertKernel::hidden ||
            x->ne[1] < 1 || x->ne[1] > IqExpertKernel::max_rows)
            return nullptr;
        const int64_t k = x->ne[0], n = x->ne[1];
        const size_t scratch = iq_expert_scratch_bytes(int(n));
        auto cont = [&](Tensor *t) { return ggml_is_contiguous(t) ? t : ggml_cont(c, t); };
        Tensor *args[] = {cont(x), cont(ids), cont(weights), active_rows ? active_rows : q8, q8};
        auto *node =
            ggml_custom_4d(c, GGML_TYPE_F32, k * n + (scratch + 3) / 4, 1, 1, 1, args,
                           3 + int(active_rows != nullptr) + int(q8 != nullptr), misplaced, 1, nullptr);
        node->op_params[6] = active_rows != nullptr;
        node->op_params[7] = q8 != nullptr;
        qwenedge_cuda_attach(node, launch, const_cast<IqExpertWeights *>(&layers[i]));
        ggml_set_name(node, "routed_iq_experts");
        ggml_backend_sched_set_tensor_backend(sched, node, dev);
        return ggml_view_2d(c, node, k, n, k * sizeof(float), 0);
    }
};
} // namespace

std::unique_ptr<GpuMoe> prepare_gpu_moe(const Weights &w, int layers) {
    if (!w.architecture.routed) return {};
    const auto &names = *w.architecture.routed;
    auto out = std::make_unique<ResidentExperts>(layers);
    bool active = false;
    for (int i = 0; i < layers; i++) {
        Tensor *src[] = {w.find(w.layer_name(i, names.gate)), w.find(w.layer_name(i, names.up)),
                         w.find(w.layer_name(i, names.down))};
        if (!src[0] || !src[1] || !src[2] || src[0]->type != GGML_TYPE_IQ2_S ||
            src[1]->type != GGML_TYPE_IQ2_S ||
            (src[2]->type != GGML_TYPE_IQ3_S && src[2]->type != GGML_TYPE_IQ4_XS))
            continue;
        int k = int(src[0]->ne[0]), m = int(src[0]->ne[1]), e = int(src[0]->ne[2]);
        if (!IqExpertKernel::supports_weights(k, m, w.dimensions.used) || e != w.dimensions.experts || !ggml_are_same_shape(src[0], src[1]) || src[2]->ne[0] != m ||
            src[2]->ne[1] != k || src[2]->ne[2] != e)
            continue;
        bool resident = true;
        for (auto *t : src)
            resident &= t->buffer && !ggml_backend_buffer_is_host(t->buffer) && ggml_is_contiguous(t);
        if (!resident)
            continue;
        out->layers[i] = {src[0]->data, src[1]->data, src[2]->data, src[2]->type == GGML_TYPE_IQ4_XS};
        active = true;
    }
    if (!active)
        return {};
    return out;
}
} // namespace qwenedge::native
