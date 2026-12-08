#pragma once
#include "ggml.h"

// The first six op parameters belong to ggml_custom_4d's CPU ABI.
enum slave_metal_op {
    SM_MASK,
    SM_PREFIX,
    SM_TOP_TILES,
    SM_TOP_REDUCE,
    SM_EXPERT_BEGIN,
    SM_EXPERT_END,
    SM_LIVE_IDS,
    SM_EXPERT_SUM,
    SM_CONV4,
    SM_GATE_NORM,
    SM_ADD_NORM,
    SM_FEATURES,
    SM_MTP_RERANK,
    SM_GDN128,
    SM_GDN_RESTORE,
    SM_HC_COMBINE,
    SM_PLE_IQ4,
    SM_PLE_CONV,
    SM_QSA_MASK,
    SM_SELECT_TILES,
    SM_MTP_SUBSET,
    SM_ROUTE_TOP8,
    SM_HC_ACTIVATE,
    SM_HC_COMBINE_NORM,
    SM_HC_Q8_MIX,
    SM_EXPERT_HC_COMBINE,
    SM_QSA_WRITE_RING,
    SM_QSA_POOL_KEYS,
    SM_QSA_SELECT_CELLS,
    SM_QSA_SPARSE_ATTN,
    SM_QSA_UPDATE_INDEX,
    SM_QSA_RELU_SUM,
    SM_QSA_SPARSE_ATTN_SPLITK,
    SM_QSA_SPARSE_ATTN_REDUCE,
    SM_GDN_CHUNK128,
    SM_GATE_UP,
    SM_DOWN_EXPS,
    SM_EXPERT_READY,
    SM_EXPERT_DONE
};
#define SLAVE_METAL_TAG 0x534d544c
static inline bool slave_metal_handles(const struct ggml_tensor *t) {
    return t->op == GGML_OP_CUSTOM && t->op_params[14] == SLAVE_METAL_TAG;
}
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_metal_encoder;
struct ggml_metal_buffer_id;
void slave_metal_encode(struct ggml_metal_encoder *, const struct ggml_tensor *,
                        const struct ggml_metal_buffer_id *);
#ifdef __cplusplus
}
#endif
