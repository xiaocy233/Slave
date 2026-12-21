#pragma once
#include "ggml.h"

// The first six op parameters belong to ggml_custom_4d's CPU ABI.
enum qwenedge_metal_op {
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
    SM_EXPERT_DONE,
    SM_MOE_GU_PREFILL,
    SM_MOE_DN_PREFILL,
    SM_DENSE_GEMM,
    SM_QSA_SELECTED_MASK,
    SM_DFLASH_CONV,
    SM_DFLASH_POSITIONS,
    SM_DFLASH_GATHER_KV,
    SM_DFLASH_MASK,
    SM_DFLASH_CANDIDATES,
    SM_DFLASH_SELECT,
    SM_DFLASH_TREE,
    SM_TREE_MASK,
    SM_TREE_COMMIT,
    SM_TREE_INDEX_SCORES,
    SM_TREE_CELLS,
    SM_DFLASH_PACK_BF16,
    SM_DFLASH_PROJECT_BF16,
    SM_DFLASH_RING_ATTN,
    SM_DFLASH_PROJECT_AF4,
    SM_DENSE_PROJECT_PLANES,
    SM_EXPERT_MERGE_JOBS,
    SM_GDN_TREE_GATE,
    SM_HC_PLANES_MIX,
    SM_QSA_CACHE_Q8,
    SM_ROUTER_BF16_F32,
    SM_TREE_COMMIT_BATCH,
    SM_GDN_TREE_CONV_GATE,
    SM_DFLASH_FEATURE_PACK,
    SM_QSA_DENSE_CELLS,
    SM_QSA_ATTN_Q8,
    SM_KV_PUBLISH,
    SM_KV_READY,
    SM_SSD_QSA_SCORES,
    SM_SSD_QSA_TILED,
    SM_SSD_UNPACK_PLANES,
    SM_EXPERT_PREATTN,
    SM_KV_PREF_PUBLISH
};
#define QWENEDGE_METAL_TAG 0x534d544c
#define QWENEDGE_EXPERT_PLANE_TAG 0x53504c31
static inline bool sm_expert_plane_tensor(const struct ggml_tensor*t){return t && t->op_params[15]==QWENEDGE_EXPERT_PLANE_TAG;}
static inline bool qwenedge_metal_handles(const struct ggml_tensor *t) {
    return t->op == GGML_OP_CUSTOM && t->op_params[14] == QWENEDGE_METAL_TAG;
}
#ifdef __cplusplus
extern "C" {
#endif
struct ggml_metal_encoder;
struct ggml_metal_buffer_id;
struct sm_kv_events;
struct sm_kv_events *sm_kv_create(void);
void sm_kv_free(struct sm_kv_events *);
void sm_kv_begin(struct sm_kv_events *, uint32_t layers, bool sparse_verify);
bool sm_kv_published(struct sm_kv_events *, uint32_t layer);
bool sm_kv_published_now(struct sm_kv_events *, uint32_t layer);
bool sm_kv_pref_published(struct sm_kv_events *, uint32_t layer);
void sm_kv_ready(struct sm_kv_events *, uint32_t layer);
void qwenedge_metal_encode(struct ggml_metal_encoder *, const struct ggml_tensor *,
                        const struct ggml_metal_buffer_id *);
bool sm_device_has_mpp(void);
bool sm_device_has_ssd_hc_half(void);
bool sm_device_has_ssd_qsa(void);
bool sm_device_has_ssd_gate(void);
bool sm_device_has_ssd_gate_bf16(void);
bool sm_device_has_ssd_verify(void);
bool sm_device_has_ssd_linear(void);
bool sm_device_has_ssd_flash(void);
bool sm_device_has_qsa_group(void);
bool sm_device_has_mpp_k4(void);
bool sm_device_has_dflash_mpp(void);
bool sm_device_has_dflash_affine(void);
bool sm_device_has_dflash_ring(void);
unsigned sm_dflash_selector_shards(void);
#ifdef __cplusplus
}

struct SmMoePrefillOffsets {
    uint32_t rows, top, n_expert, hidden, inner;
    uint32_t n_ent, n_blocks, max_tiles, max_rows;
    size_t off_hs, off_pos, off_sw, off_tiles, off_meta, off_eloc, plan_hs_bytes;
    size_t off_xs, off_stok, off_bcnt, off_boff, off_eoff, gu_scratch_bytes;
    size_t off_ye, dn_scratch_bytes, max_scratch_bytes;

    static inline size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

    inline void init(uint32_t r, uint32_t t, uint32_t ne, uint32_t h, uint32_t in) {
        rows = r; top = t; n_expert = ne; hidden = h; inner = in;
        n_ent = r * t;
        n_blocks = (n_ent + 255u) / 256u;
        max_tiles = (n_ent + 15u) / 16u + ne;
        // Allow full matrix-tile reads at the final padded expert.
        max_rows = max_tiles * 16u + 112u;

        size_t cur = 0;
        off_hs    = cur; cur += align256(size_t(max_rows) * inner * sizeof(uint16_t));
        off_pos   = cur; cur += align256(size_t(n_ent) * sizeof(int32_t));
        off_sw    = cur; cur += align256(size_t(max_rows) * sizeof(float));
        off_tiles = cur; cur += align256(size_t(max_tiles) * 2 * sizeof(int32_t));
        off_meta  = cur; cur += 256;
        off_eloc  = cur; cur += align256(size_t(ne) * sizeof(int32_t));
        plan_hs_bytes = cur;

        size_t sc = 0;
        off_xs    = sc; sc += align256(size_t(max_rows) * hidden * sizeof(uint16_t));
        off_stok  = sc; sc += align256(size_t(max_rows) * sizeof(int32_t));
        off_bcnt  = sc; sc += align256(size_t(n_blocks) * ne * sizeof(uint32_t));
        off_boff  = sc; sc += align256(size_t(n_blocks) * ne * sizeof(uint32_t));
        off_eoff  = sc; sc += align256(size_t(ne) * sizeof(uint32_t));
        gu_scratch_bytes = sc;

        off_ye = 0;
        dn_scratch_bytes = align256(size_t(max_rows) * hidden * sizeof(uint16_t));
        max_scratch_bytes = gu_scratch_bytes > dn_scratch_bytes ? gu_scratch_bytes : dn_scratch_bytes;
    }
};

struct SmDenseGemmOffsets {
    size_t off_xh, off_wh, scratch_bytes;
    static inline size_t align256(size_t x) { return (x + 255) & ~size_t(255); }
    inline void init(uint32_t M, uint32_t N, uint32_t K) {
        off_xh = 0;
        off_wh = align256(size_t(M) * K * sizeof(uint16_t));
        scratch_bytes = off_wh + align256(size_t(N) * K * sizeof(uint16_t));
    }
};

struct SmSsdVerifyOffsets {
    size_t probabilities, scales, bytes;
    explicit SmSsdVerifyOffsets(const ggml_tensor *partial) {
        const auto *q = partial->src[0], *ids = partial->src[3];
        const size_t scores = size_t(q->ne[1]) * q->ne[2] * ids->ne[0];
        probabilities = SmDenseGemmOffsets::align256(scores * sizeof(float));
        scales = probabilities + SmDenseGemmOffsets::align256(scores * sizeof(uint16_t));
        bytes = scales + SmDenseGemmOffsets::align256(scores / 32 * sizeof(float));
    }
};

struct SmDFlashRingOffsets {
    static constexpr size_t output_bytes = 8 * 2048 * sizeof(float);
    static constexpr size_t queries = output_bytes;
    static constexpr size_t keys = queries + 8 * 2048 * sizeof(uint16_t);
    static constexpr size_t values = keys + 8 * 256 * sizeof(uint16_t);
    static constexpr size_t partials = values + 8 * 256 * sizeof(uint16_t);
    static constexpr size_t bytes = partials + 4 * 4 * (32 * 128 + 2 * 32) * sizeof(float);
};

struct SmQsaGroupOffsets {
    uint32_t groups, list_stride;
    size_t off_queries, scratch_bytes;
    void init(uint32_t rows, uint32_t window, uint32_t heads, uint32_t query_group = 2) {
        groups = (rows + query_group - 1) / query_group;
        list_stride = 1 + 2 * ((window + 3) / 4);
        off_queries = SmDenseGemmOffsets::align256(size_t(groups) * list_stride * sizeof(uint32_t));
        scratch_bytes = off_queries + SmDenseGemmOffsets::align256(size_t(groups) * heads * query_group * 8 * 256 * sizeof(uint16_t));
    }
};
#endif

#ifdef __cplusplus
#endif
