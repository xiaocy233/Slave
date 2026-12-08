#import <Metal/Metal.h>
#include "ggml-metal-device.h"
#include "dispatch.h"
#include "replay.h"
#include "slave-metal-shader.h"
#include <mutex>
#include <unordered_map>

extern "C" void *slave_metal_native_encoder(ggml_metal_encoder_t);
static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, int op) {
    static id<MTLComputePipelineState> states[SM_GATE_UP];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      NSError *error = nil;
      id<MTLLibrary> library = [device newLibraryWithSource:@(slave_shader) options:nil error:&error];
      if (!library)
          GGML_ABORT("%s", error.localizedDescription.UTF8String);
      NSArray *names = @[
          @"sm_mask", @"sm_prefix", @"sm_top_tiles", @"sm_top_reduce", @"sm_expert_begin", @"sm_expert_end",
          @"sm_live_ids", @"sm_expert_sum", @"sm_conv4", @"sm_gate_norm", @"sm_add_norm", @"sm_features",
          @"sm_mtp_rerank", @"sm_gdn128", @"sm_gdn_restore", @"sm_hc_combine",
          @"sm_ple_iq4_nl", @"sm_ple_conv", @"sm_qsa_mask",
          @"sm_select_tiles", @"sm_mtp_subset_q6k", @"sm_route_top8", @"sm_hc_activate", @"sm_hc_combine_norm",
          @"sm_hc_q8_mix", @"sm_expert_hc_combine",
          @"sm_qsa_write_ring", @"sm_qsa_pool_keys", @"sm_qsa_select_cells", @"sm_qsa_sparse_attn",
          @"sm_qsa_update_index", @"sm_qsa_relu_sum", @"sm_qsa_sparse_attn_splitk", @"sm_qsa_sparse_attn_reduce",
          @"sm_gdn_chunk128"
      ];
      for (NSUInteger i = 0; i < names.count; ++i) {
          id<MTLFunction> function = [library newFunctionWithName:names[i]];
          states[i] = sm_make_pipeline(device, function, &error);
          [function release];
          if (!states[i])
              GGML_ABORT("%s", error.localizedDescription.UTF8String);
      }
      [library release];
    });
    return states[op];
}
static void encode_expert(ggml_metal_encoder_t, const ggml_tensor *, const ggml_metal_buffer_id *);
static void maybe_encode_ple_wait(ggml_metal_encoder_t, const void *);
extern "C" void slave_metal_encode(ggml_metal_encoder_t encoder, const ggml_tensor *t,
                                   const ggml_metal_buffer_id *b) {
    if (t->op_params[6] == SM_EXPERT_BEGIN || t->op_params[6] == SM_EXPERT_READY ||
        t->op_params[6] == SM_EXPERT_DONE || t->op_params[6] == SM_EXPERT_END) {
        if (!sm_record_expert(t, b))
            encode_expert(encoder, t, b);
        return;
    }
    int op = t->op_params[6];
    if (op == SM_PLE_IQ4 && !sm_plan_record_only())
        maybe_encode_ple_wait(encoder, t->src[0]->data);
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)slave_metal_native_encoder(encoder);
    [enc setComputePipelineState:pipeline(enc.device, op)];
    if (op == SM_GDN_RESTORE) {
        uint32_t args[] = {uint32_t(t->ne[0] / (128 * 128)), uint32_t(t->op_params[7])};
        for (int i = 0; i < 3; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(32, args[0], 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    if (op == SM_GDN128 || op == SM_GDN_CHUNK128) {
        const auto *q = t->src[0], *k = t->src[1], *v = t->src[2];
        uint32_t args[] = {uint32_t(q->ne[1]), uint32_t(v->ne[1]), uint32_t(v->ne[2]),
                           uint32_t(q->nb[2] / 16), uint32_t(k->nb[2] / 16),
                           uint32_t(t->src[3]->nb[1] / 4), uint32_t(t->src[4]->nb[1] / 4),
                           uint32_t(v->nb[2] / 4), uint32_t(t->op_params[7])};
        for (int i = 0; i < 10; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:10];
        const bool chunked = op == SM_GDN_CHUNK128;
        [enc dispatchThreadgroups:MTLSizeMake(chunked ? 8 : 32, args[1], 1)
            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
        return;
    }
    if (op == SM_MTP_RERANK) {
        auto *head = t->src[1];
        uint32_t args[] = {uint32_t(head->ne[0]), uint32_t(head->ne[1]), uint32_t(t->op_params[7])};
        for (int i = 0; i < 4; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:4];
        const NSUInteger tiles = t->ne[0] / 3;
        [enc dispatchThreadgroups:MTLSizeMake((tiles + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_FEATURES) {
        uint32_t count = t->op_params[7], args[10] = {(uint32_t)t->src[0]->ne[0], count};
        for (int i = 0; i <= 8; ++i) {
            auto buf = b[i <= count ? i : 1];
            [enc setBuffer:(id<MTLBuffer>)buf.metal offset:buf.offs atIndex:i];
            if (i && i <= count)
                args[i + 1] = t->src[i - 1]->nb[1] / 4;
        }
        [enc setBytes:args length:sizeof(args) atIndex:9];
        [enc dispatchThreads:MTLSizeMake(args[0], count, t->ne[1])
            threadsPerThreadgroup:MTLSizeMake(MIN(256, args[0]), 1, 1)];
        return;
    }
    if (op == SM_PLE_IQ4) {
        uint32_t args[4] = {uint32_t(t->ne[0]), uint32_t(t->ne[1]), 0, 0};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        NSUInteger threads_x = NSUInteger(t->ne[0] / 2);
        [enc dispatchThreads:MTLSizeMake(threads_x, t->ne[1], 1)
            threadsPerThreadgroup:MTLSizeMake(MIN(256, threads_x), 1, 1)];
        return;
    }
    if (op == SM_PLE_CONV) {
        uint32_t channels = uint32_t(t->ne[0] * t->ne[1]);
        uint32_t args[4] = {channels, uint32_t(t->ne[2]), uint32_t(t->op_params[7]), uint32_t(t->op_params[8])};
        for (int i = 0; i < 7; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:7];
        [enc dispatchThreads:MTLSizeMake(channels, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN(256, channels), 1, 1)];
        return;
    }
    if (op == SM_QSA_MASK || op == SM_QSA_SELECT_CELLS) {
        uint32_t args[5] = {uint32_t(t->ne[0]), uint32_t(t->src[0]->ne[0]),
                            uint32_t(t->src[0]->nb[1] / sizeof(float)), uint32_t(t->op_params[7]),
                            uint32_t(t->op_params[8])};
        for (int i = 0; i < 3; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(t->ne[1], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (op == SM_QSA_WRITE_RING) {
        uint32_t args[4] = {uint32_t(t->src[0]->ne[0]), uint32_t(t->src[0]->ne[1]),
                            uint32_t(t->src[1]->ne[1]), uint32_t(t->src[0]->nb[1] / sizeof(float))};
        for (int i = 0; i < 4; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(args[1], 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }
    if (op == SM_QSA_POOL_KEYS) {
        uint32_t n_tokens = uint32_t(t->op_params[7]), ratio = uint32_t(t->op_params[8]);
        uint32_t args[8] = {uint32_t(t->src[0]->ne[0]), n_tokens, uint32_t(t->src[0]->ne[1]),
                            uint32_t(t->src[1]->ne[1]), ratio, uint32_t(t->op_params[9]),
                            uint32_t(t->op_params[10]), uint32_t(t->op_params[11])};
        for (int i = 0; i < 5; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:5];
        NSUInteger n_blocks = (n_tokens / MAX(1u, ratio)) + 2;
        [enc dispatchThreadgroups:MTLSizeMake(n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }
    if (op == SM_QSA_UPDATE_INDEX) {
        uint32_t n_tokens = uint32_t(t->op_params[7]), ratio = uint32_t(t->op_params[8]);
        uint32_t args[9] = {uint32_t(t->src[0]->ne[0]), n_tokens, uint32_t(t->src[1]->ne[1]),
                            uint32_t(t->src[2]->ne[1]), ratio, uint32_t(t->op_params[9]),
                            uint32_t(t->op_params[10]), uint32_t(t->op_params[11]),
                            uint32_t(t->src[0]->nb[1] / sizeof(float))};
        for (int i = 0; i < 6; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return;
    }
    if (op == SM_QSA_RELU_SUM) {
        uint32_t groups = uint32_t(t->op_params[7]), heads = uint32_t(t->op_params[8]), rows = uint32_t(t->op_params[9]);
        uint32_t stride = uint32_t(t->src[0]->nb[1] / sizeof(float));
        uint32_t args[4] = {groups, heads, rows, stride};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        NSUInteger gx = (groups + 3) / 4;
        [enc dispatchThreads:MTLSizeMake(gx, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, MAX((NSUInteger)1, gx)), 1, 1)];
        return;
    }
    if (op == SM_QSA_SPARSE_ATTN_SPLITK) {
        const auto *q = t->src[0], *k = t->src[1], *v = t->src[2], *sel = t->src[3];
        uint32_t kv_heads = uint32_t(k->ne[1]);
        uint32_t gqa = uint32_t(q->ne[1] / MAX(1, k->ne[1]));
        uint32_t n_rows = uint32_t(t->ne[2]);
        uint32_t num_splits = uint32_t(t->op_params[8]);
        uint32_t args[12] = {n_rows, uint32_t(sel->ne[0]),
                             uint32_t(q->nb[1] / sizeof(float)), uint32_t(q->nb[2] / sizeof(float)),
                             uint32_t(k->nb[1] / sizeof(uint16_t)), uint32_t(k->nb[2] / sizeof(uint16_t)),
                             uint32_t(v->nb[1] / sizeof(uint16_t)), uint32_t(v->nb[2] / sizeof(uint16_t)),
                             uint32_t(t->op_params[7]), kv_heads, gqa, num_splits};
        for (int i = 0; i < 5; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, n_rows, num_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_QSA_SPARSE_ATTN_REDUCE) {
        uint32_t n_heads = uint32_t(t->ne[1]), n_rows = uint32_t(t->ne[2]);
        uint32_t num_splits = uint32_t(t->op_params[7]);
        uint32_t args[4] = {n_heads, n_rows, num_splits, 0};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_heads, n_rows, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_QSA_SPARSE_ATTN) {
        const auto *q = t->src[0], *k = t->src[1], *v = t->src[2], *sel = t->src[3];
        uint32_t kv_heads = uint32_t(k->ne[1]);
        uint32_t gqa = uint32_t(q->ne[1] / MAX(1, k->ne[1]));
        uint32_t args[11] = {uint32_t(t->ne[2]), uint32_t(sel->ne[0]),
                             uint32_t(q->nb[1] / sizeof(float)), uint32_t(q->nb[2] / sizeof(float)),
                             uint32_t(k->nb[1] / sizeof(uint16_t)), uint32_t(k->nb[2] / sizeof(uint16_t)),
                             uint32_t(v->nb[1] / sizeof(uint16_t)), uint32_t(v->nb[2] / sizeof(uint16_t)),
                             uint32_t(t->op_params[7]), kv_heads, gqa};
        for (int i = 0; i < 5; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, t->ne[2], 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_SELECT_TILES) {
        uint32_t n_tiles = uint32_t(t->op_params[7]);
        uint32_t args[4] = {n_tiles, uint32_t(t->op_params[8]), uint32_t(t->ne[0]), 0};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_tiles + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        return;
    }
    if (op == SM_MTP_SUBSET) {
        uint32_t args[4] = {uint32_t(t->src[0]->ne[0]), uint32_t(t->src[0]->ne[1]),
                            uint32_t(t->src[2]->ne[0]), 0};
        for (int i = 0; i < 4; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:4];
        NSUInteger groups = NSUInteger(t->ne[0] / 3);
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_HC_ACTIVATE) {
        uint32_t rank = uint32_t(t->op_params[7]), hc = uint32_t(t->op_params[8]);
        uint32_t rows = uint32_t(t->op_params[9]), has_inj = uint32_t(t->op_params[10]);
        uint32_t stride = uint32_t(t->src[0]->nb[1] / sizeof(float));
        uint32_t args[5] = {rank, hc, rows, stride, has_inj};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        NSUInteger cols = rank + (has_inj ? hc : 0);
        [enc dispatchThreads:MTLSizeMake(cols, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(MIN(256, cols), 1, 1)];
        return;
    }
    if (op == SM_HC_COMBINE_NORM) {
        uint32_t hidden = uint32_t(t->op_params[7]), hc = uint32_t(t->op_params[8]), rows = uint32_t(t->op_params[9]);
        uint32_t inj_stride = uint32_t(t->src[2]->nb[1] / sizeof(float));
        uint32_t br_stride = uint32_t(t->src[1]->nb[1] / sizeof(float));
        uint32_t eps_bits = uint32_t(t->op_params[10]);
        uint32_t args[6] = {hidden, hc, rows, inj_stride, br_stride, eps_bits};
        for (int i = 0; i < 5; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:5];
        NSUInteger gx = (rows > 8 && hidden == 2048 && hc == 4) ? 1 : hc;
        [enc dispatchThreadgroups:MTLSizeMake(gx, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (op == SM_HC_Q8_MIX) {
        uint32_t rows = uint32_t(t->ne[1]);
        uint32_t lo_stride = uint32_t(t->src[1]->nb[1] / sizeof(float));
        uint32_t args[4] = {rows, lo_stride, 0, 0};
        for (int i = 0; i < 4; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_EXPERT_HC_COMBINE) {
        uint32_t rows = uint32_t(t->op_params[7]);
        uint32_t has_norm = uint32_t(t->op_params[8]);
        uint32_t eps_bits = uint32_t(t->op_params[9]);
        uint32_t w_stride = uint32_t(t->src[2]->nb[1] / sizeof(float));
        uint32_t sg_stride = uint32_t(t->src[4]->nb[1] / sizeof(float));
        uint32_t inj_stride = uint32_t(t->src[5]->nb[1] / sizeof(float));
        uint32_t args[6] = {rows, w_stride, sg_stride, inj_stride, has_norm, eps_bits};
        for (int i = 0; i < 8; ++i) {
            auto buf = (i < 7 || has_norm) && b[i].metal ? b[i] : b[0];
            [enc setBuffer:(id<MTLBuffer>)buf.metal offset:buf.offs atIndex:i];
        }
        [enc setBytes:args length:sizeof(args) atIndex:8];
        NSUInteger gx = rows > 8 ? 1 : 4;
        [enc dispatchThreadgroups:MTLSizeMake(gx, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (op == SM_ROUTE_TOP8) {
        uint32_t rows = uint32_t(t->src[0]->ne[1]);
        uint32_t stride = uint32_t(t->src[0]->nb[1] / sizeof(float));
        uint32_t dedup = uint32_t(t->ne[0] > int64_t(16 * rows));
        NSUInteger sgs_per_tg = dedup ? rows : MIN((NSUInteger)8, (NSUInteger)rows);
        NSUInteger n_tgs = dedup ? 1 : ((rows + sgs_per_tg - 1) / sgs_per_tg);
        uint32_t args[4] = {rows, stride, dedup, uint32_t(sgs_per_tg)};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(sgs_per_tg * 32, 1, 1)];
        return;
    }
    if (op >= SM_LIVE_IDS) {
        uint32_t args[5]{};
        int count = 0;
        MTLSize grid = MTLSizeMake(t->ne[0], t->ne[1], 1), group = MTLSizeMake(MIN(256, t->ne[0]), 1, 1);
        if (op == SM_HC_COMBINE) {
            count = 4;
            args[0] = t->ne[0];
            args[1] = t->ne[1];
            args[2] = t->src[2]->nb[1] / sizeof(float);
            args[3] = t->src[1]->nb[1] / sizeof(float);
            grid = MTLSizeMake(t->ne[0], t->ne[2], 1);
        } else if (op == SM_LIVE_IDS) {
            count = 3;
            args[0] = t->ne[0];
            args[1] = t->src[0]->nb[1] / 4;
        } else if (op == SM_EXPERT_SUM) {
            count = 5;
            args[0] = t->ne[0];
            args[1] = t->src[0]->ne[1];
            args[2] = t->src[1]->nb[1] / 4;
            args[3] = t->src[3] != nullptr;
        } else if (op == SM_CONV4) {
            auto *x = t->src[0];
            count = 5;
            args[0] = x->ne[0];
            args[1] = x->ne[1];
            args[2] = x->nb[1] / 4;
            args[3] = t->op_params[7] > 0 ? uint32_t(t->op_params[7]) : uint32_t(x->ne[1]);
            grid = MTLSizeMake(x->ne[0], 1, 1);
        } else if (op == SM_ADD_NORM) {
            count = 4;
            args[0] = t->src[0]->ne[0];
            args[1] = t->src[0]->ne[1];
            args[2] = t->op_params[7];
        } else {
            count = 4;
            args[0] = t->ne[0];
            args[1] = t->ne[1];
            args[2] = t->src[1]->nb[2] / 4;
            args[3] = t->op_params[7];
            args[4] = t->op_params[8];
        }
        for (int i = 0; i < count; ++i) {
            auto buf = b[i].metal ? b[i] : b[0];
            [enc setBuffer:(id<MTLBuffer>)buf.metal offset:buf.offs atIndex:i];
        }
        [enc setBytes:args length:sizeof(args) atIndex:count];
        if (op == SM_ADD_NORM)
            [enc dispatchThreadgroups:MTLSizeMake(args[1], 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        else if (op == SM_GATE_NORM)
            [enc dispatchThreadgroups:MTLSizeMake(t->ne[1], t->ne[2], 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        else
            [enc dispatchThreads:grid threadsPerThreadgroup:group];
        return;
    }
    [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
    const uint32_t *a = (const uint32_t *)(t->op_params + 7);
    [enc setBytes:a length:4 * sizeof(uint32_t) atIndex:2];
    if (op == SM_TOP_TILES || op == SM_TOP_REDUCE) {
        NSUInteger rows = op == SM_TOP_TILES ? t->ne[1] : a[1];
        [enc dispatchThreadgroups:MTLSizeMake(op == SM_TOP_TILES ? a[2] : rows, op == SM_TOP_TILES ? rows : 1,
                                              1)
            threadsPerThreadgroup:MTLSizeMake(op == SM_TOP_REDUCE ? 256 : 32, 1, 1)];
    } else {
        [enc dispatchThreads:MTLSizeMake(t->ne[0], t->ne[1], 1)
            threadsPerThreadgroup:MTLSizeMake(MIN(t->ne[0], 256), 1, 1)];
    }
}

#include "expert_jobs.h"
#include <atomic>
#include <cstring>
#include <thread>
extern "C" void slave_metal_event(ggml_metal_encoder_t, id<MTLSharedEvent>, uint64_t, bool);
struct ExpertStorage {
    static constexpr size_t ring_cap = 256;
    static constexpr size_t max_layers = 128;
    static constexpr size_t map_stride = 1024;
    id<MTLDevice> device = nil;
    id<MTLBuffer> buffer = nil;
    id<MTLBuffer> map_buffer = nil;
    id<MTLSharedEvent> pub_event = nil;
    id<MTLSharedEvent> ready_event = nil;
    id<MTLSharedEvent> done_event = nil;
    id<MTLSharedEvent> ple_event = nil;
    const void *ple_destination = nullptr;
    size_t slot_bytes = 0;
    uint32_t num_slots = 4;
    uint64_t next_seq = 0;
    uint64_t consume_seq = 0;
    uint64_t ple_next_seq = 0;
    std::atomic<uint64_t> ple_armed_seq{0};
    alignas(64) std::atomic<uint64_t> enqueued_seq{0};
    sm_dispatched_job ring[ring_cap]{};
    uint64_t layer_seq[128]{};
    size_t layer_offs[128]{};
};
static void configure_storage_slots(ExpertStorage *s, size_t total_bytes) {
    // Use 4 ring slots normally, or 2 ring slots for large prefill workspaces.
    s->num_slots = total_bytes > (size_t(32) << 20) ? 2 : 4;
    s->slot_bytes = (total_bytes / s->num_slots) & ~size_t(255);
}
extern "C" void *sm_storage_create(size_t bytes) {
    @autoreleasepool {
        auto *s = new ExpertStorage{};
        s->device = MTLCreateSystemDefaultDevice();
        if (!s->device) {
            delete s;
            return nullptr;
        }
        s->buffer = [s->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        const size_t map_bytes = ExpertStorage::max_layers * ExpertStorage::map_stride * sizeof(int);
        s->map_buffer = [s->device newBufferWithLength:map_bytes options:MTLResourceStorageModeShared];
        s->pub_event = [s->device newSharedEvent];
        s->ready_event = [s->device newSharedEvent];
        s->done_event = [s->device newSharedEvent];
        s->ple_event = [s->device newSharedEvent];
        if (!s->buffer || !s->map_buffer || !s->pub_event || !s->ready_event || !s->done_event || !s->ple_event) {
            sm_storage_free(s);
            return nullptr;
        }
        std::memset(s->map_buffer.contents, 0xff, map_bytes);
        configure_storage_slots(s, bytes);
        return s;
    }
}
extern "C" bool sm_storage_resize(void *ptr, size_t bytes) {
    @autoreleasepool {
        auto *s = static_cast<ExpertStorage *>(ptr);
        if (!s || !s->device) return false;
        id<MTLBuffer> next = [s->device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!next) return false;
        [s->buffer release];
        s->buffer = next;
        configure_storage_slots(s, bytes);
        return true;
    }
}
// GGML may encode multiple sessions concurrently. Match the wait to its actual input buffer.
static std::mutex ple_mutex;
static std::unordered_map<const void *, ExpertStorage *> pending_ple;
static void maybe_encode_ple_wait(ggml_metal_encoder_t encoder, const void *input) {
    std::lock_guard lock(ple_mutex);
    auto it = pending_ple.find(input);
    if (it == pending_ple.end()) return;
    auto *s = it->second;
    slave_metal_event(encoder, s->ple_event, s->ple_armed_seq.load(std::memory_order_acquire), false);
    pending_ple.erase(it);
    s->ple_destination = nullptr;
}
extern "C" uint64_t sm_storage_arm_ple(void *ptr, const void *input) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    if (!s || !s->ple_event || !input) return 0;
    std::lock_guard lock(ple_mutex);
    if (s->ple_destination) pending_ple.erase(s->ple_destination);
    const uint64_t seq = ++s->ple_next_seq;
    s->ple_armed_seq.store(seq, std::memory_order_release);
    pending_ple[input] = s;
    s->ple_destination = input;
    return seq;
}
extern "C" void sm_storage_disarm_ple(void *ptr) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    std::lock_guard lock(ple_mutex);
    if (s && s->ple_destination) {
        pending_ple.erase(s->ple_destination);
        s->ple_destination = nullptr;
    }
}
extern "C" void sm_storage_signal_ple(void *ptr, uint64_t seq) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    if (!s || !s->ple_event || !seq) return;
    std::atomic_thread_fence(std::memory_order_release);
    s->ple_event.signaledValue = seq;
}
extern "C" void sm_storage_free(void *ptr) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    if (s) {
        sm_storage_disarm_ple(s);
        [s->ple_event release];
        [s->done_event release];
        [s->ready_event release];
        [s->pub_event release];
        [s->map_buffer release];
        [s->buffer release];
        [s->device release];
        delete s;
    }
}
extern "C" int *sm_storage_layer_map(void *ptr, int layer_idx) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    if (!s || !s->map_buffer) return nullptr;
    return static_cast<int *>(s->map_buffer.contents) +
           size_t(layer_idx & (ExpertStorage::max_layers - 1)) * ExpertStorage::map_stride;
}
extern "C" bool sm_storage_next_job(void *ptr, sm_dispatched_job *out, const volatile bool *active) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    const uint64_t want = s->consume_seq + 1;
    unsigned spins = 0;
    while (*active || s->enqueued_seq.load(std::memory_order_acquire) >= want) {
        const bool enqueued = s->enqueued_seq.load(std::memory_order_acquire) >= want;
        if (enqueued && (spins & 63u) == 0 && s->pub_event.signaledValue >= want) {
            *out = s->ring[want & (ExpertStorage::ring_cap - 1)];
            s->consume_seq = want;
            return true;
        }
        if (++spins < 6000000) {
#if defined(__aarch64__) || defined(_M_ARM64)
            for (int p = 0; p < 8; ++p)
                asm volatile("yield" ::: "memory");
#endif
        } else if ((spins & 1023u) == 0 && enqueued) {
            @autoreleasepool {
                [s->pub_event waitUntilSignaledValue:want timeoutMS:1];
            }
        } else {
            std::this_thread::yield();
        }
    }
    return false;
}
extern "C" void sm_storage_signal_ready(void *ptr, uint64_t seq) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    std::atomic_thread_fence(std::memory_order_release);
    s->ready_event.signaledValue = seq;
}
extern "C" void sm_storage_signal_done(void *ptr, uint64_t seq) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    std::atomic_thread_fence(std::memory_order_release);
    s->done_event.signaledValue = seq;
}

static void encode_expert(ggml_metal_encoder_t encoder, const ggml_tensor *t, const ggml_metal_buffer_id *b) {
    sm_expert_job *job;
    memcpy(&job, t->op_params + 10, sizeof(job));
    auto *s = static_cast<ExpertStorage *>(job->storage);
    const int op = t->op_params[6];
    const int idx = job->index & 127;

    if (op == SM_EXPERT_READY) {
        slave_metal_event(encoder, s->ready_event, s->layer_seq[idx], false);
        return;
    }
    if (op == SM_EXPERT_DONE) {
        slave_metal_event(encoder, s->done_event, s->layer_seq[idx], false);
        return;
    }

    const uint32_t width = uint32_t(t->op_params[7]), top = uint32_t(t->op_params[8]);
    if (op == SM_EXPERT_BEGIN) {
        const uint32_t rows = uint32_t(t->src[0]->ne[1]);
        const int live = MIN(int(rows), job->live);
        const uint64_t seq = ++s->next_seq;
        const size_t work_offs = size_t(seq % s->num_slots) * s->slot_bytes;
        s->layer_seq[idx] = seq;
        s->layer_offs[idx] = work_offs;

        int pred_mode = 0;
        uint32_t pstride = 0;
        if (t->src[3]) {
            pred_mode = t->src[3]->type == GGML_TYPE_F32 ? 1 : 2;
            pstride = uint32_t(t->src[3]->nb[1] / 4);
        }

        id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)slave_metal_native_encoder(encoder);
        [enc setComputePipelineState:pipeline(enc.device, SM_EXPERT_BEGIN)];
        [enc setBuffer:s->buffer offset:work_offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:3];
        auto pbuf = b[4].metal ? b[4] : b[1];
        [enc setBuffer:(id<MTLBuffer>)pbuf.metal offset:pbuf.offs atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:5];
        [enc setBuffer:s->map_buffer offset:size_t(idx) * ExpertStorage::map_stride * sizeof(int) atIndex:6];
        const bool direct_skip = (t->op_params[9] & 1) != 0;
        const bool gpu_cold = (t->op_params[9] & 32) != 0;
        const uint32_t skip_x = direct_skip ? 1u : (gpu_cold ? 2u : 0u);
        const bool gpu_stage1 = (t->op_params[9] & 8) != 0;
        const bool pack_dedup = (t->op_params[9] & 16) != 0;
        const uint32_t map_rows = direct_skip ? rows : uint32_t(live);
        uint32_t args[] = {width, top, rows, uint32_t(live),
                           uint32_t(t->src[0]->nb[1] / 4), uint32_t(t->src[1]->nb[1] / 4),
                           uint32_t(t->src[2]->nb[1] / 4), pstride, uint32_t(pred_mode),
                           skip_x, uint32_t(gpu_stage1), uint32_t(pack_dedup), map_rows};
        [enc setBytes:args length:sizeof(args) atIndex:7];
        if (gpu_stage1) {
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(skip_x ? 1 : (width + 255) / 256, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(skip_x ? 32 : 256, 1, 1)];
        }

        auto *routed_ptr = reinterpret_cast<int *>(static_cast<char *>(((id<MTLBuffer>)b[0].metal).contents) + b[0].offs);
        auto *work_ptr = reinterpret_cast<float *>(static_cast<char *>(s->buffer.contents) + work_offs);
        s->ring[seq & (ExpertStorage::ring_cap - 1)] = {job->layer, routed_ptr, work_ptr, int(rows), live,
                                                        pred_mode, t->op_params[9], seq};
        s->enqueued_seq.store(seq, std::memory_order_release);
        slave_metal_event(encoder, s->pub_event, seq, true);
        return;
    }

    // SM_EXPERT_END
    const uint64_t seq = s->layer_seq[idx];
    const size_t work_offs = s->layer_offs[idx];
    const uint32_t rows = uint32_t(t->ne[1]);
    const int live = MIN(int(rows), job->live);
    const bool has_res = (t->op_params[9] & 1) != 0;
    const bool wait_done = (t->op_params[9] & 2) != 0;
    const bool has_cold = (t->op_params[9] & 4) != 0;
    const int base_s = has_res ? 3 : 1;
    const ggml_tensor *s_down_t = t->src[base_s];
    const bool has_gate = has_cold ? (t->src[base_s + 2] != nullptr) : (t->src[base_s + 1] != nullptr);
    const ggml_tensor *s_gate_t = has_gate ? t->src[base_s + 1] : nullptr;

    if (wait_done)
        slave_metal_event(encoder, s->done_event, seq, false);
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)slave_metal_native_encoder(encoder);
    [enc setComputePipelineState:pipeline(enc.device, SM_EXPERT_END)];
    auto rbuf = b[has_res ? 3 : 1];
    auto dbuf = has_res ? b[2] : b[0];
    auto sbuf = b[base_s + 1];
    auto gbuf = has_gate ? b[base_s + 2] : b[0];
    auto cbuf = has_cold ? b[base_s + (has_gate ? 3 : 2)] : b[0];
    [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
    [enc setBuffer:(id<MTLBuffer>)rbuf.metal offset:rbuf.offs atIndex:1];
    [enc setBuffer:(id<MTLBuffer>)dbuf.metal offset:dbuf.offs atIndex:2];
    [enc setBuffer:(id<MTLBuffer>)sbuf.metal offset:sbuf.offs atIndex:3];
    [enc setBuffer:(id<MTLBuffer>)gbuf.metal offset:gbuf.offs atIndex:4];
    [enc setBuffer:s->buffer offset:work_offs atIndex:5];
    [enc setBuffer:(id<MTLBuffer>)cbuf.metal offset:cbuf.offs atIndex:6];
    uint32_t args[] = {width, top, rows, uint32_t(live),
                       uint32_t(s_down_t->nb[1] / 4), has_gate ? uint32_t(s_gate_t->nb[1] / 4) : 0u,
                       uint32_t(has_res), uint32_t(has_gate), uint32_t(has_cold)};
    [enc setBytes:args length:sizeof(args) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake((width + 255) / 256, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
