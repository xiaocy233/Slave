#import <Metal/Metal.h>
#include "ggml-metal-device.h"
#include "dispatch.h"
#include "replay.h"
#include "slave-metal-shader.h"
#include "slave-dflash-shader.h"
#include "slave-metal-mpp-shader.h"
#include <mutex>
#include <unordered_map>

extern "C" void *slave_metal_native_encoder(ggml_metal_encoder_t);
static id<MTLComputePipelineState> g_conv4_prefill_pso = nil;
static id<MTLComputePipelineState> g_conv4_save_pso = nil;
static id<MTLComputePipelineState> g_conv4_norm_pso = nil, g_gate_norm_half_pso = nil;

static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, int op) {
    static id<MTLComputePipelineState> states[SM_DFLASH_SELECT + 1];
    if (op >= SM_DFLASH_CONV && op <= SM_DFLASH_SELECT) {
      static dispatch_once_t dflash_once;
      dispatch_once(&dflash_once, ^{
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(slave_dflash_shader) options:nil error:&error];
        if (!library) GGML_ABORT("%s", error.localizedDescription.UTF8String);
      NSArray *dflash_names = @[@"sm_dflash_conv", @"sm_dflash_positions", @"sm_dflash_gather_kv",
          @"sm_dflash_mask", @"sm_dflash_candidates", @"sm_dflash_select"];
      for (NSUInteger i = 0; i < dflash_names.count; ++i) {
          id<MTLFunction> fn = [library newFunctionWithName:dflash_names[i]];
          states[SM_DFLASH_CONV + i] = sm_make_pipeline(device, fn, &error);
          [fn release];
          if (!states[SM_DFLASH_CONV + i]) GGML_ABORT("%s", error.localizedDescription.UTF8String);
      }
        [library release];
      });
      return states[op];
    }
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
      {
          id<MTLFunction> fn_pre = [library newFunctionWithName:@"sm_conv4_prefill"];
          id<MTLFunction> fn_sav = [library newFunctionWithName:@"sm_conv4_save"];
          g_conv4_prefill_pso = sm_make_pipeline(device, fn_pre, &error);
          g_conv4_save_pso = sm_make_pipeline(device, fn_sav, &error);
          [fn_pre release];
          [fn_sav release];
          if (!g_conv4_prefill_pso || !g_conv4_save_pso)
              GGML_ABORT("%s", error.localizedDescription.UTF8String);
          id<MTLFunction> fn_norm = [library newFunctionWithName:@"sm_conv4_norm_prefill"];
          id<MTLFunction> fn_half = [library newFunctionWithName:@"sm_gate_norm_half"];
          g_conv4_norm_pso = sm_make_pipeline(device, fn_norm, &error);
          g_gate_norm_half_pso = sm_make_pipeline(device, fn_half, &error);
          [fn_norm release];[fn_half release];
          if (!g_conv4_norm_pso || !g_gate_norm_half_pso) GGML_ABORT("%s", error.localizedDescription.UTF8String);
      }
      {
          id<MTLFunction> fn = [library newFunctionWithName:@"sm_qsa_selected_mask"];
          states[SM_QSA_SELECTED_MASK] = sm_make_pipeline(device, fn, &error);
          [fn release];
          if (!states[SM_QSA_SELECTED_MASK]) GGML_ABORT("%s", error.localizedDescription.UTF8String);
      }
      [library release];
    });
    return states[op];
}

struct MppPipelines {
    bool supported = false;
    bool coop_k4 = false;
    id<MTLComputePipelineState> gdn_prepare = nil, gdn_recur = nil;
    id<MTLComputePipelineState> qsa_flash = nil;
    id<MTLComputePipelineState> qsa_group_lists = nil, qsa_group_queries = nil, qsa_group_attention = nil;
    id<MTLComputePipelineState> qsa_group_quantize = nil;
    id<MTLComputePipelineState> qsa_int8_wide = nil;
    id<MTLComputePipelineState> act_f16 = nil;
    id<MTLComputePipelineState> dq_q8_0 = nil;
    id<MTLComputePipelineState> dq_q4_K = nil;
    id<MTLComputePipelineState> dq_q5_K = nil;
    id<MTLComputePipelineState> dq_q6_K = nil;
    id<MTLComputePipelineState> gemm_64_64 = nil;
    id<MTLComputePipelineState> gemm_128_64 = nil;
    id<MTLComputePipelineState> gemm_64_128 = nil;
    id<MTLComputePipelineState> gemm_64_32 = nil;
    id<MTLComputePipelineState> gemm_tail = nil;
    id<MTLComputePipelineState> dense_hc_narrow = nil;
    id<MTLComputePipelineState> moe_clear = nil;
    id<MTLComputePipelineState> moe_hist = nil;
    id<MTLComputePipelineState> moe_scan6 = nil;
    id<MTLComputePipelineState> moe_place = nil;
    id<MTLComputePipelineState> moe_gather = nil;
    id<MTLComputePipelineState> moe_combine = nil;
    id<MTLComputePipelineState> moe_gu6[GGML_TYPE_COUNT]{};
    id<MTLComputePipelineState> moe_down6[GGML_TYPE_COUNT]{};
};

static const MppPipelines &mpp_state(id<MTLDevice> dev_hint = nil) {
    static MppPipelines m;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      @autoreleasepool {
          id<MTLDevice> device = dev_hint ? [dev_hint retain] : MTLCreateSystemDefaultDevice();
          if (!device) return;
          if (![device supportsFamily:(MTLGPUFamily)5002]) {
              [device release];
              return;
          }
          MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
          opts.languageVersion = (MTLLanguageVersion)(4 << 16);
          opts.preprocessorMacros = @{
              @"GGML_METAL_HAS_BF16" : @"1",
              @"GGML_METAL_HAS_TENSOR" : @"1",
              @"GGML_METAL_EMBED_LIBRARY" : @"1",
          };
          NSError *err = nil;
          id<MTLLibrary> lib = [device newLibraryWithSource:@(slave_mpp_shader) options:opts error:&err];
          [opts release];
          if (!lib) {
              fprintf(stderr, "Metal MPP shader compilation failed: %s\n", err.localizedDescription.UTF8String);
              [device release];
              return;
          }

          auto make_pso = [&](NSString *name, MTLFunctionConstantValues *fcv = nil) -> id<MTLComputePipelineState> {
              NSError *e = nil;
              id<MTLFunction> fn = fcv ? [lib newFunctionWithName:name constantValues:fcv error:&e]
                                       : [lib newFunctionWithName:name];
              if (!fn) {
                  fprintf(stderr, "Metal MPP function %s unavailable: %s\n", name.UTF8String,
                          e.localizedDescription.UTF8String);
                  return nil;
              }
              id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&e];
              if (!pso) fprintf(stderr, "Metal MPP pipeline %s failed: %s\n", name.UTF8String,
                                e.localizedDescription.UTF8String);
              [fn release];
              return pso;
          };

          // Probe every right-input cooperative tensor layout used below.
          bool k4_ok = true;
          {
              id<MTLCommandQueue> q = [device newCommandQueue];
              id<MTLBuffer> pbuf = [device newBufferWithLength:32 * 128 * 4 * sizeof(int)
                                                       options:MTLResourceStorageModeShared];
              NSArray<NSString *> *probes = @[
                  @"sm_coop_layout_16_64_32", @"sm_coop_layout_16_32_32", @"sm_coop_layout_16_16_32",
                  @"sm_coop_layout_32_16_32", @"sm_coop_layout_32_32_32"
              ];
              if (!q || !pbuf) {
                  k4_ok = false;
              } else {
                  for (NSString *pname in probes) {
                      id<MTLComputePipelineState> pso = make_pso(pname);
                      if (!pso) { k4_ok = false; break; }
                      std::memset(pbuf.contents, 0, pbuf.length);
                      id<MTLCommandBuffer> cb = [q commandBuffer];
                      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                      [enc setComputePipelineState:pso];
                      [enc setBuffer:pbuf offset:0 atIndex:0];
                      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                      [enc endEncoding];
                      [cb commit];
                      [cb waitUntilCompleted];
                      [pso release];
                      if (cb.status != MTLCommandBufferStatusCompleted) { k4_ok = false; break; }
                      const int *out = static_cast<const int *>(pbuf.contents);
                      for (int l = 0; l < 32 && k4_ok; ++l) {
                          const int *ql = out + l * 128 * 4;
                          const int cap = ql[2];
                          if (cap < 8 || (cap & 7) != 0 || cap > 128) { k4_ok = false; break; }
                          for (int i = 0; i + 3 < cap && k4_ok; i += 4) {
                              for (int j = 1; j < 4; ++j) {
                                  if (ql[(i + j) * 4] != ql[i * 4] + j || ql[(i + j) * 4 + 1] != ql[i * 4 + 1]) {
                                      k4_ok = false;
                                      break;
                                  }
                              }
                          }
                          for (int i = 0; i < cap / 2 && k4_ok; i += 4) {
                              if (ql[(i + cap / 2) * 4] != ql[i * 4] + 16 ||
                                  ql[(i + cap / 2) * 4 + 1] != ql[i * 4 + 1] ||
                                  (ql[i * 4] & 31) >= 16) {
                                  k4_ok = false;
                                  break;
                              }
                          }
                      }
                  }
              }
              [pbuf release];
              [q release];
          }

          MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
          BOOL fc_k4 = k4_ok ? YES : NO;
          [fcv setConstantValue:&fc_k4 type:MTLDataTypeBool atIndex:0];
          m.qsa_flash   = make_pso(@"sm_qsa_flash_mpp", fcv);
          m.qsa_group_lists = make_pso(@"sm_qsa_group_lists_2");
          m.qsa_group_queries = make_pso(@"sm_qsa_group_queries_2");
          m.qsa_group_attention = make_pso(@"sm_qsa_group_attention_2");
          m.qsa_group_quantize = make_pso(@"sm_qsa_group_quantize");
          m.qsa_int8_wide = make_pso(@"sm_qsa_group_attention_int8_2_wide");
          [fcv release];

          m.act_f16     = make_pso(@"sm_act_f16");
          m.dq_q8_0     = make_pso(@"sm_dq_f16_q8_0");
          m.dq_q4_K     = make_pso(@"sm_dq_f16_q4_K");
          m.dq_q5_K     = make_pso(@"sm_dq_f16_q5_K");
          m.dq_q6_K     = make_pso(@"sm_dq_f16_q6_K");
          m.gemm_64_64  = make_pso(@"sm_gemm_f16_64_64_4");
          m.gemm_128_64 = make_pso(@"sm_gemm_f16_128_64_4");
          m.gemm_64_128 = make_pso(@"sm_gemm_f16_64_128_4");
          m.gemm_64_32  = make_pso(@"sm_gemm_f16_64_32_4");
          m.gemm_tail = make_pso(@"sm_gemm_f16_tail");
          m.dense_hc_narrow = make_pso(@"sm_dense_hc_narrow");
          m.gdn_prepare = make_pso(@"sm_gdn_pipeline_prepare");
          m.gdn_recur = make_pso(@"sm_gdn_pipeline_recur");

          bool all_ok = m.qsa_flash && m.act_f16 && m.dq_q8_0 && m.dq_q4_K && m.dq_q5_K && m.dq_q6_K &&
                        m.gemm_64_64 && m.gemm_128_64 && m.gemm_64_128 && m.gemm_64_32 && m.dense_hc_narrow && m.gemm_tail && m.gdn_prepare && m.gdn_recur;

          if (all_ok && k4_ok) {
              m.moe_clear   = make_pso(@"sm_moe_clear");
              m.moe_hist    = make_pso(@"sm_moe_hist");
              m.moe_scan6   = make_pso(@"sm_moe_scan6");
              m.moe_place   = make_pso(@"sm_moe_place");
              m.moe_gather  = make_pso(@"sm_moe_gather");
              m.moe_combine = make_pso(@"sm_moe_combine");
              struct FmtMap { ggml_type t; NSString *s; };
              const FmtMap fmts[] = {
                  {GGML_TYPE_Q8_0,    @"q8_0"},
                  {GGML_TYPE_Q4_K,    @"q4_K"},
                  {GGML_TYPE_Q5_K,    @"q5_K"},
                  {GGML_TYPE_Q6_K,    @"q6_K"},
                  {GGML_TYPE_IQ3_XXS, @"iq3_xxs"},
                  {GGML_TYPE_IQ4_NL,  @"iq4_nl"},
                  {GGML_TYPE_IQ3_S,   @"iq3_s"},
                  {GGML_TYPE_IQ2_S,   @"iq2_s"},
                  {GGML_TYPE_IQ4_XS,  @"iq4_xs"},
              };
              bool moe_ok = m.moe_clear && m.moe_hist && m.moe_scan6 && m.moe_place && m.moe_gather && m.moe_combine;
              for (const auto &f : fmts) {
                  m.moe_gu6[f.t]   = make_pso([NSString stringWithFormat:@"sm_moe_gu_prefetch_%@", f.s]);
                  m.moe_down6[f.t] = make_pso([NSString stringWithFormat:@"sm_moe_dn_prefetch_%@", f.s]);
                  if (!m.moe_gu6[f.t] || !m.moe_down6[f.t]) moe_ok = false;
              }
              m.coop_k4 = moe_ok;
          }

          m.supported = all_ok;
          [lib release];
          [device release];
      }
    });
    return m;
}

extern "C" bool sm_device_has_mpp(void) {
    return mpp_state().supported;
}
extern "C" bool sm_device_has_mpp_k4(void) {
    const auto &m = mpp_state();
    return m.supported && m.coop_k4;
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

    if (op >= SM_DFLASH_CONV && op <= SM_DFLASH_SELECT) {
        [enc setComputePipelineState:pipeline(enc.device, op)];
        const int sources = op == SM_DFLASH_CONV ? 4 : op == SM_DFLASH_SELECT ? 5 :
            op == SM_DFLASH_GATHER_KV ? 3 : 1;
        for (int i = 0; i <= sources; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        uint32_t a[5]{};
        uint32_t cols = uint32_t(t->ne[0]), rows = uint32_t(t->ne[1]);
        if (op == SM_DFLASH_CONV) { a[0]=cols; a[1]=rows; a[2]=t->op_params[7]; }
        if (op == SM_DFLASH_POSITIONS) { a[0]=cols; a[1]=t->op_params[7]; }
        if (op == SM_DFLASH_GATHER_KV) {
            a[0]=cols; a[1]=rows; a[2]=uint32_t(t->src[0]->ne[1]);
            a[3]=uint32_t(t->src[1]->ne[1]); a[4]=t->op_params[7];
        }
        if (op == SM_DFLASH_MASK) { a[0]=cols; a[1]=rows; a[2]=t->op_params[7]; a[3]=t->op_params[15]; }
        if (op == SM_DFLASH_CANDIDATES) {
            a[0]=t->op_params[7]; a[1]=rows; a[2]=cols/32; a[3]=uint32_t(t->src[0]->nb[1]/sizeof(float));
        }
        if (op == SM_DFLASH_SELECT) {
            a[0]=uint32_t(t->src[1]->ne[1]); a[1]=t->op_params[7]; a[2]=uint32_t(t->src[0]->ne[0]/32); a[3]=t->op_params[15];
        }
        [enc setBytes:a length:sizeof(a) atIndex:sources+1];
        if (op == SM_DFLASH_CANDIDATES || op == SM_DFLASH_SELECT)
            [enc dispatchThreadgroups:MTLSizeMake(op == SM_DFLASH_SELECT ? 1 : a[2], op == SM_DFLASH_SELECT ? 1 : rows, 1)
                threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        else [enc dispatchThreads:MTLSizeMake(cols,rows,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }

    if (op == SM_DENSE_GEMM) {
        const auto &m = mpp_state(enc.device);
        const auto *w = t->src[0], *x = t->src[1];
        const uint32_t M = uint32_t(t->op_params[7]);
        const uint32_t N = uint32_t(t->op_params[8]);
        const uint32_t K = uint32_t(t->op_params[9]);
        SmDenseGemmOffsets lay;
        lay.init(M, N, K);
        id<MTLBuffer> y_buf  = (id<MTLBuffer>)b[0].metal;
        const size_t  y_off  = b[0].offs;
        id<MTLBuffer> sc_buf = (id<MTLBuffer>)b[3].metal;
        const size_t  sc_off = b[3].offs;

        const bool input_half = x->type == GGML_TYPE_F16;
        if (!input_half) {
        struct { uint32_t K, M, x_stride, pad; } act_args = {K, M, uint32_t(x->nb[1] / sizeof(float)), 0u};
        [enc setComputePipelineState:m.act_f16];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:0];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_xh) atIndex:1];
        [enc setBytes:&act_args length:sizeof(act_args) atIndex:2];
        const NSUInteger k4 = K / 4;
        [enc dispatchThreads:MTLSizeMake(k4, M, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, k4), 1, 1)];
        }

        id<MTLComputePipelineState> dq_pso = nil;
        switch (w->type) {
        case GGML_TYPE_Q8_0: dq_pso = m.dq_q8_0; break;
        case GGML_TYPE_Q4_K: dq_pso = m.dq_q4_K; break;
        case GGML_TYPE_Q5_K: dq_pso = m.dq_q5_K; break;
        case GGML_TYPE_Q6_K: dq_pso = m.dq_q6_K; break;
        default: GGML_ABORT("Unsupported SM_DENSE_GEMM type");
        }
        struct { uint32_t K, N, row_bytes, pad; } dq_args = {K, N, uint32_t(w->nb[1]), 0u};
        [enc setComputePipelineState:dq_pso];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_wh) atIndex:1];
        [enc setBytes:&dq_args length:sizeof(dq_args) atIndex:2];
        const NSUInteger k16 = K / 16;
        [enc dispatchThreads:MTLSizeMake(k16, N, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)64, k16), 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        uint32_t tm = 64, tn = 64;
        id<MTLComputePipelineState> gemm_pso = m.gemm_64_64;
        if (N <= 64) {
            tm = 64; tn = 32; gemm_pso = m.gemm_64_32;
        } else if (N >= 6144 || (N <= 512 && K >= 4096)) {
            tm = 128; tn = 64; gemm_pso = m.gemm_128_64;
        } else if (K >= 4096 && N >= 2048) {
            tm = 64; tn = 128; gemm_pso = m.gemm_64_128;
        }
        struct { int32_t M, N, K, pad; } g_args = {int32_t(M), int32_t(N), int32_t(K), t->op_params[11]};
        if (N % 64 > 0 && N % 64 <= 8 && K >= 4096 && m.gemm_tail) {
            tm = 128; tn = 64; gemm_pso = m.gemm_tail;
        }
        const bool hc_mix = t->op_params[10] == 1;
        if (hc_mix) {
            tm = 32; tn = 16; gemm_pso = m.dense_hc_narrow;
        }
        [enc setComputePipelineState:gemm_pso];
        [enc setBuffer:input_half ? (id<MTLBuffer>)b[2].metal : sc_buf
                 offset:input_half ? b[2].offs : (sc_off + lay.off_xh) atIndex:0];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_wh) atIndex:1];
        [enc setBuffer:y_buf  offset:y_off                 atIndex:2];
        [enc setBytes:&g_args length:sizeof(g_args) atIndex:3];
        if (hc_mix) [enc setBuffer:(id<MTLBuffer>)b[4].metal offset:b[4].offs atIndex:4];
        if (hc_mix) {
            const auto &gamma = b[t->op_params[11] ? 5 : 4];
            const auto &rms = b[t->op_params[11] ? 6 : 4];
            [enc setBuffer:(id<MTLBuffer>)gamma.metal offset:gamma.offs atIndex:5];
            [enc setBuffer:(id<MTLBuffer>)rms.metal offset:rms.offs atIndex:6];
        }
        [enc dispatchThreadgroups:MTLSizeMake(((hc_mix ? N / 4 : N) + tn - 1) / tn, (M + tm - 1) / tm, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (op == SM_MOE_GU_PREFILL) {
        const auto &m = mpp_state(enc.device);
        const uint32_t rows = uint32_t(t->op_params[7]);
        const uint32_t top = uint32_t(t->op_params[8]);
        const uint32_t hidden = uint32_t(t->op_params[9]);
        const uint32_t inner = uint32_t(t->op_params[10]);
        const uint32_t loc_mode = uint32_t(t->op_params[11]);
        SmMoePrefillOffsets lay;
        lay.init(rows, top, 256u, hidden, inner);

        id<MTLBuffer> ph_buf = (id<MTLBuffer>)b[0].metal;
        const size_t  ph_off = b[0].offs;
        id<MTLBuffer> sc_buf = (id<MTLBuffer>)b[4].metal;
        const size_t  sc_off = b[4].offs;
        struct {
            uint32_t n_ent, topk, n_expert, ms, n_blocks, gu_gx, dn_gx, max_rows, loc_mode;
        } pargs = {lay.n_ent, lay.top, 256u, 4u, lay.n_blocks,
                   inner / 64u, hidden / 128u, lay.max_rows, loc_mode};

        [enc setComputePipelineState:m.moe_clear];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_stok) atIndex:0];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_eloc) atIndex:1];
        [enc setBytes:&pargs length:sizeof(pargs) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(MAX((NSUInteger)lay.max_rows, (NSUInteger)256), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:m.moe_hist];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:0];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_bcnt) atIndex:1];
        [enc setBytes:&pargs length:sizeof(pargs) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay.n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        [enc setComputePipelineState:m.moe_scan6];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_bcnt)  atIndex:0];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_boff)  atIndex:1];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_eoff)  atIndex:2];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_tiles) atIndex:3];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_meta)  atIndex:4];
        [enc setBytes:&pargs length:sizeof(pargs) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const auto rbuf = (loc_mode >= 1 && b[9].metal) ? b[9] : b[2];
        [enc setComputePipelineState:m.moe_place];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)rbuf.metal offset:rbuf.offs atIndex:2];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_boff) atIndex:3];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_eoff) atIndex:4];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_stok) atIndex:5];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_sw)   atIndex:6];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_pos)  atIndex:7];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_eloc) atIndex:8];
        [enc setBytes:&pargs length:sizeof(pargs) atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(lay.n_blocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        struct { uint32_t n_embd, x_stride; } gargs = {hidden, uint32_t(t->src[0]->nb[1] / sizeof(float))};
        [enc setComputePipelineState:m.moe_gather];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_stok) atIndex:1];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_xs)   atIndex:2];
        [enc setBytes:&gargs length:sizeof(gargs) atIndex:3];
        [enc dispatchThreadgroupsWithIndirectBuffer:ph_buf
                               indirectBufferOffset:(ph_off + lay.off_meta + 128)
                              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const auto *rg_t = t->src[4], *ru_t = t->src[5], *sg_t = t->src[6], *su_t = t->src[7];
        struct {
            uint64_t res_g_stride, res_u_stride, stg_g_stride, stg_u_stride;
            uint32_t gu_row, n_embd, n_ff, pad;
        } gu_args = {uint64_t(rg_t->nb[2]), uint64_t(ru_t->nb[2]), uint64_t(sg_t->nb[2]), uint64_t(su_t->nb[2]),
                     uint32_t(rg_t->nb[1]), hidden, inner, 0u};
        [enc setComputePipelineState:m.moe_gu6[rg_t->type]];
        [enc setBuffer:(id<MTLBuffer>)b[5].metal offset:b[5].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[6].metal offset:b[6].offs atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)b[7].metal offset:b[7].offs atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)b[8].metal offset:b[8].offs atIndex:3];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_xs)    atIndex:4];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_hs)    atIndex:5];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_tiles) atIndex:6];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_eloc)  atIndex:7];
        [enc setBytes:&gu_args length:sizeof(gu_args) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:ph_buf
                               indirectBufferOffset:(ph_off + lay.off_meta + 0)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (op == SM_MOE_DN_PREFILL) {
        const auto &m = mpp_state(enc.device);
        const uint32_t rows = uint32_t(t->op_params[7]);
        const uint32_t top = uint32_t(t->op_params[8]);
        const uint32_t hidden = uint32_t(t->op_params[9]);
        const uint32_t inner = uint32_t(t->op_params[10]);
        const uint32_t has_gate = uint32_t(t->op_params[11]);
        SmMoePrefillOffsets lay;
        lay.init(rows, top, 256u, hidden, inner);

        id<MTLBuffer> out_buf = (id<MTLBuffer>)b[0].metal;
        const size_t  out_off = b[0].offs;
        id<MTLBuffer> ph_buf  = (id<MTLBuffer>)b[1].metal;
        const size_t  ph_off  = b[1].offs;
        id<MTLBuffer> sc_buf  = (id<MTLBuffer>)b[2].metal;
        const size_t  sc_off  = b[2].offs;

        const auto *rd_t = t->src[2], *sd_t = t->src[3];
        struct {
            uint64_t res_d_stride, stg_d_stride;
            uint32_t d_row, n_embd, n_ff, pad;
        } dn_args = {uint64_t(rd_t->nb[2]), uint64_t(sd_t->nb[2]), uint32_t(rd_t->nb[1]), hidden, inner, 0u};
        [enc setComputePipelineState:m.moe_down6[rd_t->type]];
        [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[4].metal offset:b[4].offs atIndex:1];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_hs)    atIndex:2];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_ye)    atIndex:3];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_tiles) atIndex:4];
        [enc setBuffer:ph_buf offset:(ph_off + lay.off_eloc)  atIndex:5];
        [enc setBytes:&dn_args length:sizeof(dn_args) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:ph_buf
                               indirectBufferOffset:(ph_off + lay.off_meta + 64)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const auto *s_down_t = t->src[4], *s_gate_t = has_gate ? t->src[5] : nullptr;
        const auto gbuf = (has_gate && b[6].metal) ? b[6] : b[5];
        struct {
            uint32_t rows, n_embd, topk, sstride, gstride, has_gate;
        } cargs = {rows, hidden, top, uint32_t(s_down_t->nb[1] / sizeof(float)),
                   has_gate ? uint32_t(s_gate_t->nb[1] / sizeof(float)) : 0u, has_gate};
        [enc setComputePipelineState:m.moe_combine];
        [enc setBuffer:sc_buf  offset:(sc_off + lay.off_ye) atIndex:0];
        [enc setBuffer:ph_buf  offset:(ph_off + lay.off_pos) atIndex:1];
        [enc setBuffer:ph_buf  offset:(ph_off + lay.off_sw)  atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)b[5].metal offset:b[5].offs atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)gbuf.metal offset:gbuf.offs atIndex:4];
        [enc setBuffer:out_buf offset:out_off                atIndex:5];
        [enc setBytes:&cargs length:sizeof(cargs) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(hidden, rows, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    [enc setComputePipelineState:pipeline(enc.device, op)];
    if (op == SM_QSA_SELECTED_MASK) {
        uint32_t args[] = {uint32_t(t->ne[1]), uint32_t(t->ne[0]), uint32_t(t->src[0]->ne[0]), 0};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(t->ne[1],1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        return;
    }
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
        if (op == SM_GDN_CHUNK128 && t->op_params[8]) {
            const auto &m = mpp_state(enc.device);
            [enc setComputePipelineState:m.gdn_prepare];
            [enc setBuffer:(id<MTLBuffer>)b[10].metal offset:b[10].offs atIndex:0];
            const int inputs[] = {1,2,4,5,6,7};
            for (int i=0;i<6;++i) [enc setBuffer:(id<MTLBuffer>)b[inputs[i]].metal offset:b[inputs[i]].offs atIndex:i+1];
            [enc setBytes:args length:sizeof(args) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((args[2]+15)/16,args[1],1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:m.gdn_recur];
            [enc setBuffer:(id<MTLBuffer>)b[10].metal offset:b[10].offs atIndex:11];
        }
        for (int i = 0; i < 10; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:10];
        const bool chunked = op == SM_GDN_CHUNK128;
        [enc dispatchThreadgroups:MTLSizeMake(chunked ? 4 : 32, args[1], 1)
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
        if (t->op_params[8] && !sm_plan_record_only()) {
            const auto &m = mpp_state(enc.device);
            if (m.qsa_group_lists && m.qsa_group_queries && m.qsa_group_attention) {
                const uint32_t rows = uint32_t(t->ne[2]), window = uint32_t(k->ne[2]);
                const bool quantized = t->op_params[9] && m.qsa_group_quantize && m.qsa_int8_wide;
                constexpr uint32_t query_group = 2;
                SmQsaGroupOffsets lay; lay.init(rows, window, kv_heads, t->op_params[9], query_group);
                uint32_t args[] = {rows, uint32_t(sel->ne[0]), uint32_t(q->nb[1]/4), uint32_t(q->nb[2]/4),
                    uint32_t(k->nb[1]/2), uint32_t(k->nb[2]/2), uint32_t(v->nb[1]/2), uint32_t(v->nb[2]/2),
                    uint32_t(t->op_params[7]), kv_heads, gqa, window, lay.list_stride};
                auto scratch = (id<MTLBuffer>)b[5].metal; const size_t off = b[5].offs;
                if (quantized) {
                    [enc setComputePipelineState:m.qsa_group_quantize];
                    [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:0];
                    [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:1];
                    [enc setBuffer:scratch offset:off+lay.off_k atIndex:2];
                    [enc setBuffer:scratch offset:off+lay.off_v atIndex:3];
                    [enc setBuffer:scratch offset:off+lay.off_scales atIndex:4];
                    [enc setBytes:args length:sizeof(args) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(window,kv_heads,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                }
                [enc setComputePipelineState:m.qsa_group_lists];
                [enc setBuffer:(id<MTLBuffer>)b[4].metal offset:b[4].offs atIndex:0];
                [enc setBuffer:scratch offset:off atIndex:1];[enc setBytes:args length:sizeof(args) atIndex:2];
                [enc setThreadgroupMemoryLength:((window+3)/4)*4 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(lay.groups,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc setThreadgroupMemoryLength:0 atIndex:0];
                [enc setComputePipelineState:m.qsa_group_queries];
                [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
                [enc setBuffer:scratch offset:off+lay.off_queries atIndex:1];
                [enc dispatchThreads:MTLSizeMake(query_group*512,lay.groups*kv_heads,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:quantized ? m.qsa_int8_wide : m.qsa_group_attention];
                [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
                [enc setBuffer:scratch offset:off+lay.off_queries atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:2];
                [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:3];
                if (quantized) {
                    [enc setBuffer:scratch offset:off+lay.off_k atIndex:2];
                    [enc setBuffer:scratch offset:off+lay.off_v atIndex:3];
                }
                [enc setBuffer:scratch offset:off+(quantized ? lay.off_scales : 0) atIndex:6];
                [enc setBuffer:scratch offset:off atIndex:4];[enc setBytes:args length:sizeof(args) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(kv_heads,lay.groups,1) threadsPerThreadgroup:MTLSizeMake(quantized ? 256 : query_group*32,1,1)];
                return;
            }
        }
        if (t->ne[2] > 8 && q->ne[0] == 256 && gqa <= 16 && !sm_plan_record_only()) {
            const auto &m = mpp_state(enc.device);
            if (m.supported && m.qsa_flash)
                [enc setComputePipelineState:m.qsa_flash];
        }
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
        uint32_t args[8] = {hidden, hc, rows, inj_stride, br_stride, eps_bits, 0u,
                            uint32_t(t->op_params[11])};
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
            uint32_t slots = t->op_params[7] > 0 ? uint32_t(t->op_params[7]) : uint32_t(x->ne[1]);
            if (slots == 1 && x->ne[1] >= 32 && !sm_plan_record_only()) {
                uint32_t cargs[6] = {uint32_t(x->ne[0]), uint32_t(x->ne[1]), uint32_t(x->nb[1] / 4), slots,
                                    uint32_t(t->op_params[8]), uint32_t(t->op_params[9])};
                [enc setComputePipelineState:cargs[4] ? g_conv4_norm_pso : g_conv4_prefill_pso];
                for (int i = 0; i < 5; ++i)
                    [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
                [enc setBytes:cargs length:sizeof(cargs) atIndex:5];
                if (cargs[4])
                    [enc dispatchThreadgroups:MTLSizeMake(cargs[0] / 128, cargs[1], 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                else [enc dispatchThreads:MTLSizeMake(cargs[0], cargs[1], 1)
                    threadsPerThreadgroup:MTLSizeMake(MIN(256u, cargs[0]), 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:g_conv4_save_pso];
                [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
                [enc setBytes:cargs length:sizeof(cargs) atIndex:2];
                [enc dispatchThreads:MTLSizeMake(cargs[0], 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(MIN(256u, cargs[0]), 1, 1)];
                return;
            }
            count = 5;
            args[0] = x->ne[0];
            args[1] = x->ne[1];
            args[2] = x->nb[1] / 4;
            args[3] = slots;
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
        else if (op == SM_GATE_NORM) {
            if (t->type == GGML_TYPE_F16) [enc setComputePipelineState:g_gate_norm_half_pso];
            [enc dispatchThreadgroups:MTLSizeMake(t->ne[1], t->ne[2], 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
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
