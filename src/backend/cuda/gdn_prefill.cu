#include "dispatch.hpp"
#include "gdn_prefill.hpp"
#include "gdn_prefill_kernel.hpp"
#include <cstring>

namespace qwenedge::native {
namespace {
void invalid_backend(ggml_tensor *, int, int, void *) { GGML_ABORT("GDN prefill requires CUDA"); }
GdnPrefillInput inputs(const ggml_tensor *t) {
    auto fp = [](const ggml_tensor *x) { return static_cast<const float *>(x->data); };
    float eps;
    std::memcpy(&eps, t->op_params + 6, sizeof eps);
    return {fp(t->src[0]),
            fp(t->src[1]),
            fp(t->src[2]),
            static_cast<const int *>(t->src[3]->data),
            fp(t->src[4]),
            fp(t->src[5]),
            fp(t->src[6]),
            fp(t->src[7]),
            int(t->src[0]->ne[1]),
            int(t->src[4]->ne[0]),
            int(t->src[0]->nb[1] / 4),
            int(t->src[2]->nb[1] / 4),
            int(t->src[4]->nb[1] / 4),
            int(t->src[5]->nb[1] / 4),
            eps};
}
void launch_prepare(ggml_tensor *t, cudaStream_t stream, void *) {
    gdn_prefill_prepare_cuda(inputs(t), t->data, stream);
}
void launch_finish(ggml_tensor *t, cudaStream_t stream, void *) {
    const auto in = inputs(t->src[0]);
    const size_t output = size_t(in.rows) * in.heads * 128, state = size_t(in.heads) * 128 * 128;
    auto *out = static_cast<float *>(t->data);
    gdn_prefill_finish_cuda(in, static_cast<const float *>(t->src[1]->data),
                            static_cast<const float *>(t->src[2]->data), int(t->src[2]->nb[1] / 4),
                            static_cast<const float *>(t->src[3]->data), t->src[0]->data, out, out + output,
                            out + output + state, t->op_params[7] != 0, stream);
}
} // namespace
ggml_tensor *gdn_prefill_prepare(ggml_context *c, ggml_tensor *qkv, ggml_tensor *conv, ggml_tensor *history,
                                 ggml_tensor *back, ggml_tensor *alpha, ggml_tensor *beta, ggml_tensor *bias,
                                 ggml_tensor *decay, float eps) {
    const int rows = int(qkv->ne[1]), heads = int(alpha->ne[0]), channels = (32 + heads) * 128;
    GGML_ASSERT(rows > 0 && (heads == 32 || heads == 48) && qkv->ne[0] == channels);
    for (auto *t : {qkv, conv, history, alpha, beta, bias, decay})
        GGML_ASSERT(t->type == GGML_TYPE_F32 && t->nb[0] == 4);
    GGML_ASSERT(ggml_is_contiguous(conv) && conv->ne[0] == 4 && conv->ne[1] == channels);
    GGML_ASSERT(history->ne[0] == 3 * channels && back->type == GGML_TYPE_I32 && ggml_nelements(back) == 1);
    GGML_ASSERT(alpha->ne[1] == rows && ggml_are_same_shape(alpha, beta));
    GGML_ASSERT(ggml_nelements(bias) == heads && ggml_nelements(decay) == heads);
    ggml_tensor *args[]{qkv, conv, history, back, alpha, beta, bias, decay};
    auto *t = ggml_custom_4d(c, GGML_TYPE_I8, gdn_prefill_workspace_bytes(rows, heads), 1, 1, 1, args, 8,
                             invalid_backend, 1, nullptr);
    std::memcpy(t->op_params + 6, &eps, sizeof eps);
    ggml_set_name(t, "gdn_prefill_prepare");
    qwenedge_cuda_attach(t, launch_prepare, nullptr);
    return t;
}
ggml_tensor *gdn_prefill_finish(ggml_context *c, ggml_tensor *prepared, ggml_tensor *initial, ggml_tensor *gate,
                                ggml_tensor *norm, float eps, bool sigmoid, ggml_tensor **next_state,
                                ggml_tensor **next_history) {
    const int rows = int(prepared->src[0]->ne[1]), heads = int(prepared->src[4]->ne[0]), channels = (32 + heads) * 128;
    const int64_t output = int64_t(rows) * heads * 128, state = int64_t(heads) * 128 * 128, history = 3 * channels;
    GGML_ASSERT(initial->type == GGML_TYPE_F32 && ggml_is_contiguous(initial) && ggml_nelements(initial) == state);
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && gate->nb[0] == 4 && gate->ne[0] == 128 * heads && gate->ne[1] == rows);
    GGML_ASSERT(norm->type == GGML_TYPE_F32 && ggml_is_contiguous(norm) && ggml_nelements(norm) == 128);
    ggml_tensor *args[]{prepared, initial, gate, norm};
    auto *t = ggml_custom_4d(c, GGML_TYPE_F32, output + state + history, 1, 1, 1, args, 4, invalid_backend, 1, nullptr);
    std::memcpy(t->op_params + 6, &eps, sizeof eps);
    t->op_params[7] = sigmoid;
    ggml_set_name(t, "gdn_prefill_recurrence_norm");
    qwenedge_cuda_attach(t, launch_finish, nullptr);
    *next_state = ggml_view_1d(c, t, state, output * sizeof(float));
    *next_history = ggml_view_1d(c, t, history, (output + state) * sizeof(float));
    return ggml_view_2d(c, t, heads * 128, rows, heads * 128 * sizeof(float), 0);
}
} // namespace qwenedge::native
