#import <Metal/Metal.h>
#include <IOKit/IOKitLib.h>
#include "ggml-metal-device.h"
#include "dispatch.h"
#include "ggml-backend.h"
#include "replay.h"
#include "qwenedge-metal-shader.h"
#include "qwenedge-dflash-shader.h"
#include "qwenedge-dflash-tree-shader.h"
#include "../../graph/dflash_tree.hpp"
#include "qwenedge-metal-mpp-shader.h"
#include "qwenedge-ssd-qsa.h"
#include "qwenedge-ssd-moe.h"
#include "qwenedge-ssd-verify.h"
#include "qwenedge-ssd-linear.h"
#include "qwenedge-ssd-flash.h"
#include "qwenedge-tree-forward.h"
#include <mutex>
#include <unordered_map>
#include <vector>
#include <string>
#include <cmath>

extern "C" void *qwenedge_metal_native_encoder(ggml_metal_encoder_t);

static id<MTLComputePipelineState> g_conv4_prefill_pso = nil;
static id<MTLComputePipelineState> g_qsa_dense_cells_pso = nil, g_qsa_attn_q8_pso = nil;
static id<MTLComputePipelineState> g_qsa8_pso = nil,g_qsa_packed_reduce_pso=nil,g_gdn_tape_pso=nil,g_gdn_tape_pipeline_pso=nil,g_gdn_conv_gate_pso=nil,g_qsa_cache_q8_pso=nil;
static id<MTLComputePipelineState> g_conv4_save_pso = nil;
static id<MTLComputePipelineState> g_conv4_norm_pso = nil, g_gate_norm_half_pso = nil;
static id<MTLComputePipelineState> g_conv4_tree_norm_pso = nil;
static id<MTLComputePipelineState> g_conv4_verify_norm_pso = nil;
static id<MTLComputePipelineState> g_gate_norm_bf16_pso = nil;
static id<MTLComputePipelineState> g_gdn_pair_pso = nil;
static id<MTLComputePipelineState> g_conv4_tree_pso = nil, g_ple_tree_pso = nil, g_expert_preattn_pso = nil;

static id<MTLComputePipelineState> tree_pipeline(id<MTLDevice> device, int stage) {
    static id<MTLComputePipelineState> states[9];
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(qwenedge_dflash_tree_shader) options:nil error:&error];
        if (!library) GGML_ABORT("%s", error.localizedDescription.UTF8String);
        NSArray *names = @[@"draft_select_top16_sharded", @"draft_select_edges", @"draft_select_tree", @"sm_tree_mask", @"sm_tree_commit", @"sm_tree_index_scores", @"sm_tree_cells", @"sm_tree_commit_batch", @"draft_select_top16_sharded_tiles"];
        for (NSUInteger i = 0; i < names.count; ++i) {
            id<MTLFunction> fn = [library newFunctionWithName:names[i]];
            states[i] = sm_make_pipeline(device, fn, &error);
            [fn release];
            if (!states[i]) GGML_ABORT("%s", error.localizedDescription.UTF8String);
        }
        [library release];
    });
    return states[stage];
}

static id<MTLComputePipelineState> g_dflash_cand_tiles_pso = nil;
static id<MTLComputePipelineState> pipeline(id<MTLDevice> device, int op) {
    static id<MTLComputePipelineState> states[SM_DFLASH_SELECT + 1];
    if (op >= SM_DFLASH_CONV && op <= SM_DFLASH_SELECT) {
      static dispatch_once_t dflash_once;
      dispatch_once(&dflash_once, ^{
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:@(qwenedge_dflash_shader) options:nil error:&error];
        if (!library) GGML_ABORT("%s", error.localizedDescription.UTF8String);
      NSArray *dflash_names = @[@"sm_dflash_conv", @"sm_dflash_positions", @"sm_dflash_gather_kv",
          @"sm_dflash_mask", @"sm_dflash_candidates", @"sm_dflash_select"];
      for (NSUInteger i = 0; i < dflash_names.count; ++i) {
          id<MTLFunction> fn = [library newFunctionWithName:dflash_names[i]];
          states[SM_DFLASH_CONV + i] = sm_make_pipeline(device, fn, &error);
          [fn release];
          if (!states[SM_DFLASH_CONV + i]) GGML_ABORT("%s", error.localizedDescription.UTF8String);
      }
        id<MTLFunction> tfn = [library newFunctionWithName:@"sm_dflash_candidates_tiles"];
        g_dflash_cand_tiles_pso = tfn ? sm_make_pipeline(device, tfn, &error) : nil;
        [tfn release];
        [library release];
      });
      return states[op];
    }
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      NSError *error = nil;
      id<MTLLibrary> library = [device newLibraryWithSource:@(qwenedge_shader) options:nil error:&error];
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
          id<MTLFunction> fpa = [library newFunctionWithName:@"sm_expert_preattn"];
          g_expert_preattn_pso = sm_make_pipeline(device, fpa, &error); [fpa release];
          if (!g_expert_preattn_pso) GGML_ABORT("%s", error.localizedDescription.UTF8String);
          id<MTLFunction> fq = [library newFunctionWithName:@"sm_qsa_sparse_attn_splitk8"];
          g_qsa8_pso=sm_make_pipeline(device,fq,&error);[fq release];
          if(!g_qsa8_pso) GGML_ABORT("%s",error.localizedDescription.UTF8String);
          id<MTLFunction> fqr=[library newFunctionWithName:@"sm_qsa_sparse_attn_reduce_packed"];
          g_qsa_packed_reduce_pso=sm_make_pipeline(device,fqr,&error);[fqr release];
          if(!g_qsa_packed_reduce_pso) GGML_ABORT("%s",error.localizedDescription.UTF8String);
          id<MTLFunction> ft = [library newFunctionWithName:@"sm_conv4_tree"];
          // Alternative tree kernels remain in round.metal; production uses TAPE.
          id<MTLFunction> ftt=[library newFunctionWithName:@"sm_gdn_tree_tape128"];
          g_gdn_tape_pso=sm_make_pipeline(device,ftt,&error);[ftt release];
          if(!g_gdn_tape_pso) GGML_ABORT("%s",error.localizedDescription.UTF8String);
          id<MTLFunction> ftp=[library newFunctionWithName:@"sm_gdn_tree_tape_gate_pipeline128"];
          g_gdn_tape_pipeline_pso=sm_make_pipeline(device,ftp,&error);[ftp release];
          if(!g_gdn_tape_pipeline_pso) GGML_ABORT("%s",error.localizedDescription.UTF8String);
          id<MTLFunction> fcg=[library newFunctionWithName:@"sm_gdn_tree_conv_gate128"];
          g_gdn_conv_gate_pso=sm_make_pipeline(device,fcg,&error);[fcg release];
          if(!g_gdn_conv_gate_pso) GGML_ABORT("%s",error.localizedDescription.UTF8String);
          id<MTLFunction> fq8=[library newFunctionWithName:@"sm_qsa_cache_q8"];
          g_qsa_cache_q8_pso=sm_make_pipeline(device,fq8,&error);[fq8 release];
          if(!g_qsa_cache_q8_pso)GGML_ABORT("%s",error.localizedDescription.UTF8String);
          id<MTLFunction> dense=[library newFunctionWithName:@"sm_qsa_dense_cells"];
          g_qsa_dense_cells_pso=sm_make_pipeline(device,dense,&error);[dense release];
          id<MTLFunction> attention=[library newFunctionWithName:@"sm_qsa_attn_q8"];
          g_qsa_attn_q8_pso=sm_make_pipeline(device,attention,&error);[attention release];
          if(!g_qsa_dense_cells_pso || !g_qsa_attn_q8_pso) GGML_ABORT("%s",error.localizedDescription.UTF8String);
          id<MTLFunction> fp = [library newFunctionWithName:@"sm_ple_tree"];
          g_conv4_tree_pso = sm_make_pipeline(device, ft, &error);
          id<MTLFunction> ftn=[library newFunctionWithName:@"sm_conv4_tree_norm"];
          g_conv4_tree_norm_pso=sm_make_pipeline(device,ftn,&error);[ftn release];
          g_ple_tree_pso = sm_make_pipeline(device, fp, &error);
          [ft release]; [fp release];
          if (!g_conv4_tree_norm_pso || !g_conv4_tree_pso || !g_ple_tree_pso) GGML_ABORT("%s", error.localizedDescription.UTF8String);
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
    id<MTLComputePipelineState> gdn_prepare = nil, gdn_recur = nil, ssd_gdn_recur = nil;
    id<MTLComputePipelineState> qsa_flash = nil;
    id<MTLComputePipelineState> qsa_group_lists = nil, qsa_group_queries = nil, qsa_group_attention = nil;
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
    id<MTLComputePipelineState> dflash_pack_bf16 = nil, dflash_project_bf16 = nil, dflash_project_af4 = nil, dflash_project_af4_m64 = nil, dflash_feature_pack = nil;
    id<MTLComputePipelineState> router_bf16_f32 = nil;
    id<MTLComputePipelineState> project_q6_planes=nil, project_q8_planes=nil, project_q6_planes_tiles=nil, project_q8_planes_tiles=nil, project_q8_column=nil, project_q8_planes_k4=nil,project_planes_reduce4=nil, hc_planes_mix=nil, unpack_q6_planes=nil, unpack_q8_planes=nil;
    id<MTLComputePipelineState> dflash_ring_pack = nil, dflash_ring_split = nil, dflash_ring_reduce = nil;
    id<MTLComputePipelineState> qsa_decode_lists8=nil, qsa_decode_queries8=nil;
    id<MTLComputePipelineState> qsa_decode_group8=nil, qsa_decode_group8q8_packed=nil;
    id<MTLComputePipelineState> moe_clear = nil;
    id<MTLComputePipelineState> moe_hist = nil;
    id<MTLComputePipelineState> moe_scan6 = nil;
    id<MTLComputePipelineState> moe_place = nil;
    id<MTLComputePipelineState> moe_gather = nil;
    id<MTLComputePipelineState> moe_combine = nil;
    id<MTLComputePipelineState> moe_gu6[GGML_TYPE_COUNT]{};
    id<MTLComputePipelineState> moe_down6[GGML_TYPE_COUNT]{};
    id<MTLComputePipelineState> plane_gate_direct[GGML_TYPE_COUNT]={},plane_down_direct[GGML_TYPE_COUNT]={};
    id<MTLComputePipelineState> plane_gate_pair[GGML_TYPE_COUNT]{},plane_down_pair[GGML_TYPE_COUNT]{};
    id<MTLComputePipelineState> plane_gate_column_pair[GGML_TYPE_COUNT]{},plane_down_column_pair[GGML_TYPE_COUNT]{};
    id<MTLComputePipelineState> plane_gate_direct_staged[GGML_TYPE_COUNT]={},plane_down_direct_staged[GGML_TYPE_COUNT]={};
    id<MTLComputePipelineState> plane_gate[GGML_TYPE_COUNT]{},plane_down[GGML_TYPE_COUNT]{},plane_pack_down=nil,plane_merge_jobs=nil,plane_compact_jobs=nil;
    id<MTLComputePipelineState> plane_gate_merged[GGML_TYPE_COUNT]{},plane_down_merged[GGML_TYPE_COUNT]{};
    id<MTLComputePipelineState> plane_gate_column[GGML_TYPE_COUNT]{},plane_down_column[GGML_TYPE_COUNT]{};
    id<MTLComputePipelineState> plane_gate_staged[GGML_TYPE_COUNT]{},plane_down_staged[GGML_TYPE_COUNT]{};
    id<MTLComputePipelineState> plane_gu_prefill[GGML_TYPE_COUNT]{},plane_dn_prefill[GGML_TYPE_COUNT]{};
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
          id<MTLLibrary> lib = [device newLibraryWithSource:@(qwenedge_mpp_shader) options:opts error:&err];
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
          m.dflash_pack_bf16 = make_pso(@"sm_dflash_pack_bf16");
          m.dflash_project_bf16 = make_pso(@"sm_dflash_project_bf16");
          m.router_bf16_f32 = make_pso(@"sm_router_bf16_f32");
          m.dflash_project_af4 = make_pso(@"sm_dflash_project_af4");
          m.dflash_project_af4_m64 = make_pso(@"sm_dflash_project_af4_m64");
          m.dflash_feature_pack = make_pso(@"sm_dflash_feature_pack");
          m.hc_planes_mix=make_pso(@"sm_hc_planes_mix");
          m.project_q6_planes=make_pso(@"sm_project_q6_planes");m.project_q8_planes=make_pso(@"sm_project_q8_planes");
          m.project_q6_planes_tiles=make_pso(@"sm_project_q6_planes_tiles");m.project_q8_planes_tiles=make_pso(@"sm_project_q8_planes_tiles");
          m.project_q8_column=make_pso(@"sm_project_q8_column");m.project_q8_planes_k4=make_pso(@"sm_project_q8_planes_k4");m.project_planes_reduce4=make_pso(@"sm_project_planes_reduce4");
          m.unpack_q6_planes=make_pso(@"sm_unpack_q6_planes");m.unpack_q8_planes=make_pso(@"sm_unpack_q8_planes");
          m.dflash_ring_pack = make_pso(@"sm_dflash_ring_pack");
          m.dflash_ring_split = make_pso(@"sm_dflash_ring_split");
          m.dflash_ring_reduce = make_pso(@"sm_dflash_ring_reduce");
          m.qsa_decode_lists8=make_pso(@"sm_qsa_decode_lists8");
          m.qsa_decode_queries8=make_pso(@"sm_qsa_decode_queries8");
          m.qsa_decode_group8=make_pso(@"sm_qsa_decode_group8");
          m.qsa_decode_group8q8_packed=make_pso(@"sm_qsa_decode_group8q8_packed");
          m.gdn_prepare = make_pso(@"sm_gdn_pipeline_prepare");
          m.gdn_recur = make_pso(@"sm_gdn_pipeline_recur");
          m.ssd_gdn_recur = make_pso(@"sm_ssd_gdn_recur");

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
                  if(f.t==GGML_TYPE_IQ3_XXS||f.t==GGML_TYPE_IQ3_S||f.t==GGML_TYPE_IQ2_S||f.t==GGML_TYPE_IQ4_XS||f.t==GGML_TYPE_Q4_K||f.t==GGML_TYPE_Q5_K){
                    m.plane_gate[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_gate_%@",f.s]);
                    m.plane_down[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_down_%@",f.s]);
                    if(!m.plane_pack_down)m.plane_pack_down=make_pso(@"sm_expert_planes_pack_down");
                    if(!m.plane_merge_jobs)m.plane_merge_jobs=make_pso(@"sm_expert_merge_jobs");
                    if(!m.plane_compact_jobs)m.plane_compact_jobs=make_pso(@"sm_expert_compact_jobs");
                    m.plane_gate_merged[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_gate_merged_%@",f.s]);
                    m.plane_down_merged[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_down_merged_%@",f.s]);
                    m.plane_gate_direct[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_gate_direct_%@",f.s]);
                    m.plane_down_direct[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_down_direct_%@",f.s]);
                    m.plane_gate_direct_staged[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_gate_direct_staged_%@",f.s]);
                    m.plane_down_direct_staged[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_down_direct_staged_%@",f.s]);
                    m.plane_gate_pair[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_gate_pair_%@",f.s]);
                    m.plane_down_pair[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_down_pair_%@",f.s]);
                    m.plane_gate_column_pair[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_gate_column_pair_%@",f.s]);
                    m.plane_down_column_pair[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_down_column_pair_%@",f.s]);
                    m.plane_gate_column[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_gate_column_%@",f.s]);
                    m.plane_down_column[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_down_column_%@",f.s]);
                    m.plane_gate_staged[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_gate_staged_%@",f.s]);
                    m.plane_down_staged[f.t]=make_pso([NSString stringWithFormat:@"sm_expert_planes_down_staged_%@",f.s]);
                    m.plane_gu_prefill[f.t]=make_pso([NSString stringWithFormat:@"sm_moe_gu_planes_%@",f.s]);
                    m.plane_dn_prefill[f.t]=make_pso([NSString stringWithFormat:@"sm_moe_dn_planes_%@",f.s]);
                  }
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

// Compile only on the SSD path. The resident MPP library and startup
// remain independent of the streaming index kernels.
extern "C" bool sm_device_has_ssd_linear(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            NSError *error = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:@(qwenedge_ssd_linear) options:nil error:&error];
            auto make = [&](NSString *name, NSUInteger threads) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                NSError *err = nil;
                id<MTLComputePipelineState> state = fn ? sm_make_pipeline(device, fn, &err) : nil;
                [fn release];
                if (state && (state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < threads)) {
                    [state release];
                    return nil;
                }
                return state;
            };
            g_conv4_verify_norm_pso = make(@"sm_conv4_norm_verify", 32);
            g_gate_norm_bf16_pso = make(@"sm_gate_norm_bf16", 32);
            g_gdn_pair_pso = make(@"sm_gdn128_pair", 128);
            [lib release];
            [device release];
        }
    });
    return g_conv4_verify_norm_pso && g_gate_norm_bf16_pso && g_gdn_pair_pso;
}

static id<MTLComputePipelineState> ssd_forward_pipeline(id<MTLDevice> device) {
    static id<MTLComputePipelineState> result = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:@(qwenedge_tree_forward) options:nil error:&err];
        id<MTLFunction> fn = [lib newFunctionWithName:@"sm_gdn128"];
        if (fn) result = sm_make_pipeline(device, fn, &err);
        [fn release];
        [lib release];
        if (!result) GGML_ABORT("Metal SSD tree verification: %s", err.localizedDescription.UTF8String);
    });
    return result;
}
static id<MTLComputePipelineState> ssd_draft_pipeline(id<MTLDevice> device, int op, bool tiled = false) {
    static id<MTLComputePipelineState> candidates = nil, candidates_tiles = nil, select = nil, gather = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *err = nil;
        auto src = [@"#define SM_SSD_DRAFT\n" stringByAppendingString:@(qwenedge_dflash_shader)];
        auto lib = [device newLibraryWithSource:src options:nil error:&err];
        auto make = [&](NSString *name) -> id<MTLComputePipelineState> {
            auto fn = [lib newFunctionWithName:name];
            NSError *error = nil;
            auto pso = fn ? sm_make_pipeline(device, fn, &error) : nil;
            [fn release];
            return pso;
        };
        candidates = make(@"sm_dflash_candidates");
        candidates_tiles = make(@"sm_dflash_candidates_tiles");
        select = make(@"sm_dflash_select");
        gather = make(@"sm_df_gather4");
        [lib release];
    });
    if (op == SM_DFLASH_GATHER_KV)
        return gather.maxTotalThreadsPerThreadgroup >= 256 ? gather : nil;
    if (candidates.threadExecutionWidth != 32 || select.threadExecutionWidth != 32 ||
        select.maxTotalThreadsPerThreadgroup < 512) return nil;
    return op == SM_DFLASH_SELECT ? select : (tiled ? candidates_tiles : candidates);
}
static id<MTLComputePipelineState> ssd_scatter, ssd_combine;
static bool ssd_moe_transfer(id<MTLDevice> device) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSError *err = nil;
        auto lib = [device newLibraryWithSource:@(qwenedge_ssd_moe) options:nil error:&err];
        auto make = [&](NSString *name) -> id<MTLComputePipelineState> {
            auto fn = [lib newFunctionWithName:name];
            NSError *error = nil;
            auto pso = fn ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
            [fn release];
            return pso;
        };
        ssd_scatter = make(@"sm_ssd_moe_scatter");
        ssd_combine = make(@"sm_ssd_moe_combine");
        [lib release];
    });
    return ssd_scatter && ssd_combine;
}
static id<MTLComputePipelineState> ssd_scores, ssd_scores_128, ssd_select, ssd_select_prefill, ssd_select_wide, ssd_select_wide_f16, ssd_gate_act;
static id<MTLComputePipelineState> ssd_gate_bf16;
extern "C" bool sm_device_has_ssd_qsa(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = (MTLLanguageVersion)(4 << 16);
            NSError *err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:@(qwenedge_ssd_qsa) options:opts error:&err];
            id<MTLFunction> fn = [lib newFunctionWithName:@"sm_ssd_qsa_scores"];
            if (fn) ssd_scores = [device newComputePipelineStateWithFunction:fn error:&err];
            id<MTLFunction> fn128 = [lib newFunctionWithName:@"sm_ssd_qsa_scores_128"];
            if (fn128) ssd_scores_128 = [device newComputePipelineStateWithFunction:fn128 error:&err];
            [fn128 release];
            id<MTLFunction> select = [lib newFunctionWithName:@"sm_ssd_qsa_select"];
            if (select) ssd_select = [device newComputePipelineStateWithFunction:select error:&err];
            if (!ssd_scores || !ssd_select)
                fprintf(stderr, "Metal SSD index fallback: %s\n", err.localizedDescription.UTF8String);
            id<MTLFunction> prefill = [lib newFunctionWithName:@"sm_ssd_qsa_select_prefill"];
            if (prefill) ssd_select_prefill = [device newComputePipelineStateWithFunction:prefill error:&err];
            [prefill release];
            id<MTLFunction> wide = [lib newFunctionWithName:@"sm_ssd_qsa_select_wide"];
            if (wide) {
                auto pso = [device newComputePipelineStateWithFunction:wide error:&err];
                if (pso.threadExecutionWidth == 32 && pso.maxTotalThreadsPerThreadgroup >= 1024)
                    ssd_select_wide = pso;
                else
                    [pso release];
            }
            [wide release];
            id<MTLFunction> wide_f16 = [lib newFunctionWithName:@"sm_ssd_qsa_select_wide_f16"];
            if (wide_f16) {
                auto pso = [device newComputePipelineStateWithFunction:wide_f16 error:&err];
                if (pso.threadExecutionWidth == 32 && pso.maxTotalThreadsPerThreadgroup >= 1024)
                    ssd_select_wide_f16 = pso;
                else
                    [pso release];
            }
            [wide_f16 release];
            id<MTLFunction> gate = [lib newFunctionWithName:@"sm_ssd_gate_act"];
            if (gate) ssd_gate_act = [device newComputePipelineStateWithFunction:gate error:&err];
            [gate release];
            id<MTLFunction> bf = [lib newFunctionWithName:@"sm_ssd_gate_bf16"];
            if (bf) ssd_gate_bf16 = [device newComputePipelineStateWithFunction:bf error:&err];
            [bf release];
            [select release];
            [fn release];
            [lib release];
            [opts release];
            [device release];
        }
    });
    return ssd_scores && ssd_select && ssd_select_prefill;
}
extern "C" bool sm_device_has_ssd_gate(void) {
    return sm_device_has_ssd_qsa() && ssd_gate_act;
}
extern "C" bool sm_device_has_ssd_gate_bf16(void) {
    return sm_device_has_ssd_qsa() && ssd_gate_bf16;
}
// MPP cooperative tensors have a device-dependent register mapping. Only
// select half4 loads after checking every lane of the row-major V operand.
static bool ssd_value_layout(id<MTLDevice> dev, id<MTLLibrary> lib) {
    id<MTLFunction> fn = [lib newFunctionWithName:@"sm_coop_layout_16_64_32"];
    if (!fn) return false;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:nullptr];
    [fn release];
    if (!pso) return false;
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    id<MTLBuffer> buf = [dev newBufferWithLength:32 * 128 * 4 * sizeof(int) options:MTLResourceStorageModeShared];
    bool ok = false;
    if (queue && buf) {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ok = cb.status == MTLCommandBufferStatusCompleted;
        for (int lane = 0; ok && lane < 32; ++lane) {
            const int *p = static_cast<const int *>(buf.contents) + lane * 128 * 4;
            ok = p[2] == 64;
            for (int i = 0; ok && i < 64; i += 4) {
                const int *base = p + i * 4;
                ok = unsigned(base[0]) < 64 && !(base[0] & 3) && unsigned(base[1]) < 32;
                for (int j = 1; ok && j < 4; ++j)
                    ok = base[j*4] == base[0]+j && base[j*4+1] == base[1];
            }
        }
    }
    [buf release];
    [queue release];
    [pso release];
    return ok;
}
static id<MTLComputePipelineState> ssd_flash, ssd_flash_q8, ssd_hc_half;
extern "C" bool sm_device_has_ssd_flash(void) {
    if (!sm_device_has_mpp_k4()) return false;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
            opts.languageVersion = (MTLLanguageVersion)(4 << 16);
            NSError *err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:@(qwenedge_ssd_flash) options:opts error:&err];
            if (lib) {
                id<MTLFunction> hc = [lib newFunctionWithName:@"sm_ssd_hc_half"];
                if (hc) ssd_hc_half = [device newComputePipelineStateWithFunction:hc error:&err];
                [hc release];
            }
            if (lib && ssd_value_layout(device, lib)) {
                MTLFunctionConstantValues *fc = [[MTLFunctionConstantValues alloc] init];
                BOOL k4 = YES;
                [fc setConstantValue:&k4 type:MTLDataTypeBool atIndex:0];
                id<MTLFunction> fn = [lib newFunctionWithName:@"sm_qsa_flash_mpp" constantValues:fc error:&err];
                if (fn) ssd_flash = [device newComputePipelineStateWithFunction:fn error:&err];
                [fn release];
                id<MTLFunction> fnq8 = [lib newFunctionWithName:@"sm_qsa_flash_mpp_q8" constantValues:fc error:&err];
                if (fnq8) ssd_flash_q8 = [device newComputePipelineStateWithFunction:fnq8 error:&err];
                [fnq8 release];
                [fc release];
            }
            if (err) fprintf(stderr, "Metal SSD flash fallback: %s\n", err.localizedDescription.UTF8String);
            [lib release];
            [opts release];
            [device release];
        }
    });
    return ssd_flash != nil;
}
static id<MTLComputePipelineState> ssd_dots, ssd_probs, ssd_values, ssd_dots_q8, ssd_values_q8;
extern "C" bool sm_device_has_ssd_verify(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            NSError *err = nil;
            id<MTLLibrary> lib = [device newLibraryWithSource:@(qwenedge_ssd_verify) options:nil error:&err];
            auto make = [&](NSString *name) {
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                id<MTLComputePipelineState> pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : nil;
                [fn release];
                return pso;
            };
            ssd_dots = make(@"sm_ssd_dots");
            ssd_probs = make(@"sm_ssd_probs");
            ssd_values = make(@"sm_ssd_values");
            ssd_dots_q8 = make(@"sm_ssd_dots_q8");
            ssd_values_q8 = make(@"sm_ssd_values_q8");
            if (!ssd_dots || !ssd_probs || !ssd_values)
                fprintf(stderr, "Metal SSD verify fallback: %s\n", err.localizedDescription.UTF8String);
            [lib release];
            [device release];
        }
    });
    return ssd_dots && ssd_probs && ssd_values;
}
extern "C" bool sm_device_has_mpp(void) {
    return mpp_state().supported;
}
extern "C" bool sm_device_has_ssd_hc_half(void) {
    sm_device_has_ssd_flash();
    return ssd_hc_half != nil;
}
extern "C" bool sm_device_has_mpp_k4(void) {
    const auto &m = mpp_state();
    return m.supported && m.coop_k4;
}
extern "C" bool sm_device_has_qsa_group(void) {
    const auto &m = mpp_state();
    return m.qsa_group_lists && m.qsa_group_queries && m.qsa_group_attention && m.qsa_int8_wide &&
           m.qsa_decode_lists8 && m.qsa_decode_queries8 && m.qsa_decode_group8 && m.qsa_decode_group8q8_packed;
}
extern "C" bool sm_device_has_dflash_mpp(void) {
    const auto &m = mpp_state();
    return m.dflash_pack_bf16 && m.dflash_project_bf16;
}
extern "C" bool sm_device_has_dflash_affine(void) {
    const auto &m = mpp_state();
    return m.dflash_pack_bf16 && m.dflash_project_af4 && m.dflash_project_af4_m64 && m.dflash_feature_pack;
}
extern "C" bool sm_device_has_dflash_ring(void) {
    const auto &m = mpp_state();
    return m.dflash_ring_pack && m.dflash_ring_split && m.dflash_ring_reduce;
}
extern "C" unsigned sm_dflash_selector_shards(void) {
    static const unsigned shards = [] {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        uint32_t cores = 0;
        const auto read = [&](io_registry_entry_t entry) {
            if (!entry) return false;
            CFTypeRef value = IORegistryEntryCreateCFProperty(entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
            if (value) {
                int64_t number = 0;
                if (CFGetTypeID(value) == CFNumberGetTypeID() &&
                    CFNumberGetValue(static_cast<CFNumberRef>(value), kCFNumberSInt64Type, &number) &&
                    number > 0 && number <= 4096) cores = uint32_t(number);
                CFRelease(value);
            }
            return cores != 0;
        };
        io_registry_entry_t entry = device ? IOServiceGetMatchingService(kIOMainPortDefault,
                                                     IORegistryEntryIDMatching(device.registryID)) : 0;
        for (int depth = 0; entry && depth < 4 && !read(entry); ++depth) {
            io_registry_entry_t parent = 0;
            if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) != KERN_SUCCESS) parent = 0;
            IOObjectRelease(entry); entry = parent;
        }
        if (entry) IOObjectRelease(entry);
        if (!cores) {
            entry = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
            if (entry) { read(entry); IOObjectRelease(entry); }
        }
        [device release];
        return qwenedge::native::dflash_selector_shards(cores);
    }();
    return shards;
}
// The two timelines are private to one SSD store. Only advance the base
// between completed graphs so cached nodes never observe a stale signal.
struct sm_kv_events {
    id<MTLSharedEvent> published, ready, pref_published;
    uint64_t base = 0, next = 0;
    id<MTLComputePipelineState> wait_pipeline = nil;
    id<MTLBuffer> released = nil;
    bool awake = false;
};
extern "C" sm_kv_events *sm_kv_create() {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        auto *e = new sm_kv_events{[device newSharedEvent], [device newSharedEvent], [device newSharedEvent]};
        // Reuse the coherence-tested expert wait kernel. Each SSD store
        // has its own release counter and independent event sequence.
        e->wait_pipeline = sm_hoststep_wait_pipeline(device);
        if (e->wait_pipeline) {
            e->released = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            if (e->released) memset(e->released.contents, 0, e->released.length);
        }
        [device release];
        if (e->ready && e->published && e->pref_published) return e;
        sm_kv_free(e);
        return nullptr;
    }
}
extern "C" void sm_kv_free(sm_kv_events *e) {
    if (!e) return;
    [e->released release];
    [e->pref_published release];
    [e->ready release];
    [e->published release];
    delete e;
}
extern "C" void sm_kv_begin(sm_kv_events *e, uint32_t layers, bool sparse_verify) {
    e->base = e->next;
    e->next += layers;
    e->awake = sparse_verify && e->released;
}
extern "C" bool sm_kv_published(sm_kv_events *e, uint32_t layer) {
    @autoreleasepool {
        const auto value = e->base + layer + 1;
        if (e->awake) {
            // On sparse verification a blocking wakeup consumes part of
            // the short overlap with QKV. Poll for one bounded interval.
            // A timeout never authorizes access to the GPU selection list.
            const auto start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            while (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start < 5'000'000) {
                if (e->published.signaledValue >= value) return true;
            }
        }
        return e->published.signaledValue >= value ||
               [e->published waitUntilSignaledValue:value timeoutMS:2];
    }
}
extern "C" bool sm_kv_published_now(sm_kv_events *e, uint32_t layer) {
    return e->published.signaledValue >= e->base + layer + 1;
}
extern "C" bool sm_kv_pref_published(sm_kv_events *e, uint32_t layer) {
    return e->pref_published.signaledValue >= e->base + layer + 1;
}
extern "C" void sm_kv_ready(sm_kv_events *e, uint32_t layer) {
    @autoreleasepool {
        const uint64_t val = e->base + layer + 1;
        if (e->released) {
            __atomic_store_n(reinterpret_cast<uint32_t *>(e->released.contents), uint32_t(val), __ATOMIC_RELEASE);
        }
        e->ready.signaledValue = val;
        if (e->awake) sm_hoststep_signal(e->ready);
    }
}
static void encode_expert(ggml_metal_encoder_t, const ggml_tensor *, const ggml_metal_buffer_id *);
static void maybe_encode_ple_wait(ggml_metal_encoder_t, const void *);
extern "C" void qwenedge_metal_encode(ggml_metal_encoder_t encoder, const ggml_tensor *t,
                                   const ggml_metal_buffer_id *b) {
    if (t->op_params[6] == SM_KV_PREF_PUBLISH) {
        sm_kv_events *e;
        memcpy(&e, t->op_params + 10, sizeof(e));
        qwenedge_metal_event(encoder, e->pref_published, e->base + uint32_t(t->op_params[7]) + 1, true);
        return;
    }
    if (t->op_params[6] == SM_KV_PUBLISH || t->op_params[6] == SM_KV_READY) {
        sm_kv_events *e;
        memcpy(&e, t->op_params + 10, sizeof(e));
        const bool publish = t->op_params[6] == SM_KV_PUBLISH;
        // KV map and payload must be visible even when the bounded spin
        // expires. Submission remains gated by the worker's ready event.
        if (!publish && e->awake) {
            sm_expert_event_wait(encoder, e->ready, e->base + uint32_t(t->op_params[7]) + 1,
                                 e->wait_pipeline, e->released, 0, e->published);
            return;
        }
        qwenedge_metal_event(encoder, publish ? e->published : e->ready,
                          e->base + uint32_t(t->op_params[7]) + 1, publish);
        return;
    }
    if (t->op_params[6] == SM_EXPERT_BEGIN || t->op_params[6] == SM_EXPERT_PREATTN ||
        t->op_params[6] == SM_EXPERT_READY || t->op_params[6] == SM_EXPERT_DONE ||
        t->op_params[6] == SM_EXPERT_END) {
        if (!sm_record_expert(t, b))
            encode_expert(encoder, t, b);
        return;
    }
    int op = t->op_params[6];
    if (op == SM_PLE_IQ4 && !sm_plan_record_only())
        maybe_encode_ple_wait(encoder, t->src[0]->data);
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)qwenedge_metal_native_encoder(encoder);

    if (op == SM_SSD_QSA_TILED) {
        // The same kernels and score tile as the expanded graph. Selection
        // writes straight to its final range, avoiding a tree of concatenations.
        const uint32_t tile = t->op_params[7], blocks = uint32_t(t->src[0]->ne[1]);
        const auto &scores = b[4];
        const size_t cmax_offs = scores.offs + size_t(blocks) * size_t(tile) * sizeof(uint16_t);
        // Large Prefill batches already expose enough parallel rows at
        // short windows. Use the wide selector only on long score rows.
        const bool wide = ssd_select_wide_f16 && blocks >= 32768;
        for (uint32_t start = 0; start < t->ne[1]; start += tile) {
            const uint32_t rows = MIN(tile, uint32_t(t->ne[1]) - start);
            const uint32_t size[] = {blocks, rows, 1u, 0u};
            const uint32_t sel_args[] = {blocks, 1u};
            const size_t pos = b[3].offs + start * sizeof(int32_t);
            if (start) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:(ssd_scores_128 && rows >= 32) ? ssd_scores_128 : ssd_scores];
            [enc setBuffer:(id<MTLBuffer>)scores.metal offset:scores.offs atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs + start * 4 * t->src[1]->nb[1] atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:pos atIndex:3];
            [enc setBytes:size length:16 atIndex:4];
            [enc setBuffer:(id<MTLBuffer>)scores.metal offset:cmax_offs atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(blocks/64, (rows+63)/64, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:wide ? ssd_select_wide_f16 : ssd_select_prefill];
            [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs + start * t->nb[1] atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)scores.metal offset:scores.offs atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:pos atIndex:2];
            [enc setBytes:sel_args length:sizeof(sel_args) atIndex:3];
            [enc setBuffer:(id<MTLBuffer>)scores.metal offset:cmax_offs atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(wide ? 1024 : 256, 1, 1)];
        }
        return;
    }
    if (op == SM_QSA_SELECT_CELLS && t->op_params[9]) {
        const bool from_ssd = t->src[0]->op == GGML_OP_CUSTOM &&
                              t->src[0]->op_params[6] == SM_SSD_QSA_SCORES &&
                              t->src[0]->op_params[8] != 0;
        const bool from_relu = t->src[0]->op == GGML_OP_CUSTOM &&
                               t->src[0]->op_params[6] == SM_QSA_RELU_SUM &&
                               t->src[0]->op_params[10] != 0;
        const bool has_cmax = from_ssd || from_relu;
        const uint32_t stride = has_cmax ? uint32_t(t->src[0]->op_params[7]) : uint32_t(t->src[0]->ne[0]);
        const uint32_t sel_args[] = {stride, uint32_t(has_cmax)};
        const bool is_f16 = t->src[0]->type == GGML_TYPE_F16;
        const bool wide = (is_f16 ? ssd_select_wide_f16 : ssd_select_wide) && stride >= (is_f16 ? 32768u : 16384u);
        const size_t elem_sz = is_f16 ? sizeof(uint16_t) : sizeof(float);
        const size_t cmax_offs = b[1].offs + size_t(stride) * size_t(t->ne[1]) * elem_sz;
        [enc setComputePipelineState:is_f16 ? (wide ? ssd_select_wide_f16 : ssd_select_prefill)
                                            : (wide ? ssd_select_wide : ssd_select)];
        for (int i = 0; i < 3; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:sel_args length:sizeof(sel_args) atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:has_cmax ? cmax_offs : b[1].offs atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(t->ne[1], 1, 1) threadsPerThreadgroup:MTLSizeMake(wide ? 1024 : 256, 1, 1)];
        return;
    }
    if (op == SM_SSD_QSA_SCORES) {
        const uint32_t blocks = t->op_params[7] ? uint32_t(t->op_params[7]) : uint32_t(t->ne[0]);
        const uint32_t has_cmax = uint32_t(t->op_params[8]);
        const uint32_t size[] = {blocks, uint32_t(t->ne[1]), has_cmax, 0u};
        const size_t cmax_offs = b[0].offs + size_t(blocks) * size_t(t->ne[1]) * sizeof(uint16_t);
        [enc setComputePipelineState:ssd_scores];
        for (int i = 0; i <= 3; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:size length:16 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:has_cmax ? cmax_offs : b[0].offs atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(blocks/64, (size[1]+63)/64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_QSA_DENSE_CELLS) {
        (void)pipeline(enc.device, SM_GDN128);
        [enc setComputePipelineState:g_qsa_dense_cells_pso];
        for (int i=0;i<3;++i) [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        const uint32_t args[]={uint32_t(t->ne[0]),uint32_t(t->ne[1]),uint32_t(t->op_params[7]),uint32_t(t->op_params[8])};
        [enc setBytes:args length:sizeof(args) atIndex:3];
        [enc dispatchThreads:MTLSizeMake(t->ne[0],t->ne[1],1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }
    if (op == SM_QSA_ATTN_Q8) {
        (void)pipeline(enc.device, SM_GDN128);
        [enc setComputePipelineState:g_qsa_attn_q8_pso];
        const auto *q=t->src[0], *k=t->src[1], *v=t->src[2];
        const uint32_t args[]={uint32_t(t->ne[2]),uint32_t(t->src[3]->ne[0]),uint32_t(q->nb[1]/4),uint32_t(q->nb[2]/4),
            uint32_t(k->nb[1]),uint32_t(k->nb[2]),uint32_t(v->nb[1]),uint32_t(v->nb[2]),
            uint32_t(t->op_params[7]),uint32_t(k->ne[1]),uint32_t(q->ne[1]/k->ne[1]),uint32_t(k->ne[2])};
        for(int i=0;i<5;++i) [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBuffer:(id<MTLBuffer>)b[6].metal offset:b[6].offs atIndex:5];
        [enc setBytes:args length:sizeof(args) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(t->ne[1],t->ne[2],1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        return;
    }
    if(op==SM_QSA_CACHE_Q8){
        (void)pipeline(enc.device,SM_GDN128);
        [enc setComputePipelineState:g_qsa_cache_q8_pso];
        const auto*k=t->src[0],*v=t->src[1];
        const uint32_t a[]={uint32_t(k->ne[1]),uint32_t(t->src[3]->ne[1]),uint32_t(k->nb[1]/4),uint32_t(k->nb[2]/4),
            uint32_t(v->nb[1]/4),uint32_t(v->nb[2]/4),uint32_t(t->src[3]->nb[1]),uint32_t(t->src[4]->nb[1])};
        for(int i=0;i<7;++i)[enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:a length:sizeof(a) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(t->src[2]->ne[0],k->ne[1],1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        return;
    }
    if(op==SM_GDN_TREE_CONV_GATE){
        (void)pipeline(enc.device,SM_GDN128);
        [enc setComputePipelineState:g_gdn_conv_gate_pso];
        const uint32_t hk=t->op_params[8],hv=t->ne[1],stride=t->src[0]->nb[1]/4,ch=128*(2*hk+hv);
        const uint32_t a[]={hk,hv,uint32_t(t->ne[2]),stride/4,stride/4,
            uint32_t(t->src[1]->nb[1]/4),uint32_t(t->src[1]->nb[1]/4),stride,
            uint32_t(t->op_params[7]),0,stride,uint32_t(t->op_params[9]),uint32_t(t->op_params[10])};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        for(int i=1;i<=3;++i)[enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:i];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs+hv*4 atIndex:4];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:5];
        for(int i=4;i<=7;++i)[enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i+2];
        [enc setBytes:a length:sizeof(a) atIndex:10];
        [enc setBuffer:(id<MTLBuffer>)b[8].metal offset:b[8].offs atIndex:11];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs+ch*4 atIndex:12];
        [enc setBuffer:(id<MTLBuffer>)b[10].metal offset:b[10].offs atIndex:13];
        [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:14];
        [enc setBuffer:(id<MTLBuffer>)b[9].metal offset:b[9].offs atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(1,hv,1) threadsPerThreadgroup:MTLSizeMake(32,8,1)];
        return;
    }
    if(op==SM_GDN_TREE_GATE){
        (void)pipeline(enc.device,SM_GDN128); // initialize the fused round pipelines
        [enc setComputePipelineState:g_gdn_tape_pipeline_pso];
        const uint32_t hk=t->op_params[8],hv=t->ne[1],stride=t->src[0]->nb[1]/4;
        const uint32_t a[]={hk,hv,uint32_t(t->ne[2]),stride/4,stride/4,
            uint32_t(t->src[1]->nb[1]/4),uint32_t(t->src[2]->nb[1]/4),stride,
            uint32_t(t->op_params[7]),0,uint32_t(t->src[8]->nb[2]/4),
            uint32_t(t->op_params[9]),uint32_t(t->op_params[10])};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        for(int i=0;i<3;++i)
            [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs+size_t(i)*hk*128*4 atIndex:i+1];
        for(int i=2;i<=7;++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i+2];
        [enc setBytes:a length:sizeof(a) atIndex:10];
        for(int i=8;i<=10;++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i+3];
        [enc dispatchThreadgroups:MTLSizeMake(1,hv,1) threadsPerThreadgroup:MTLSizeMake(32,8,1)];
        return;
    }
    if(op==SM_EXPERT_MERGE_JOBS){
        const auto&m=mpp_state(enc.device);const bool compact=t->op_params[8];
        const uint32_t count=t->src[0]->ne[1];
        [enc setComputePipelineState:compact?m.plane_compact_jobs:m.plane_merge_jobs];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:1];
        if(compact){
            const uint32_t a[]={count,uint32_t(t->op_params[7]),uint32_t((t->op_params[10]+31)/32),
                uint32_t((t->op_params[9]+63)/64),uint32_t((t->op_params[10]+255)/256),uint32_t(t->op_params[11])};
            [enc setBytes:a length:sizeof(a) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }else{
            [enc setBytes:&count length:sizeof(count) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        return;
    }
    if((op==SM_GATE_UP||op==SM_DOWN_EXPS)&&t->op_params[8]){
        const bool gate=op==SM_GATE_UP;const auto&m=mpp_state(enc.device);
        const auto*w=t->src[gate?2:1];const uint32_t K=t->src[0]->ne[0],N=t->ne[0],rows=t->ne[2];
        const bool grouped=t->op_params[11];
        uint32_t a[]={K,N,rows,rows*8,uint32_t(w->nb[2]),uint32_t(t->op_params[7]),
            uint32_t(gate?t->src[0]->ne[1]>=8:grouped||t->src[4]!=nullptr),uint32_t(t->op_params[9]),uint32_t(grouped),0};
        const auto*jobs=t->src[gate?4:2];
        const bool host_grid = t->op_params[9] && t->op_params[12];
        const bool indirect=host_grid || (t->op_params[9]&&jobs->op==GGML_OP_CUSTOM&&jobs->op_params[6]==SM_EXPERT_MERGE_JOBS&&jobs->op_params[8]);
        const bool partitioned=host_grid || (indirect && jobs->op_params[11]);
        const auto&job_buffer=b[gate?5:3];
        const NSUInteger grid_offset=job_buffer.offs+size_t(rows)*8*4*sizeof(int);
        auto pso=t->op_params[9]?(gate?m.plane_gate_merged[w->type]:m.plane_down_merged[w->type]):(gate?m.plane_gate[w->type]:m.plane_down[w->type]);GGML_ASSERT(pso);
        if(!gate&&a[6]&&!grouped){
            [enc setComputePipelineState:m.plane_pack_down];
            [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)b[5].metal offset:b[5].offs atIndex:2];
            [enc setBytes:a length:sizeof(a) atIndex:3];
            if(indirect)[enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)job_buffer.metal indirectBufferOffset:grid_offset+32 threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            else [enc dispatchThreadgroups:MTLSizeMake((K+255)/256,rows*8,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        auto column_pso=gate?m.plane_gate_column[w->type]:m.plane_down_column[w->type];
        auto staged_pso=gate?m.plane_gate_staged[w->type]:m.plane_down_staged[w->type];
        // Real-weight alternating timings support the split down projections
        // and IQ3_S gate; IQ3_XXS/IQ4_XS gate retained their original kernel.
        if(t->op_params[9]&&a[6]&&m.plane_gate_direct[w->type]){
            pso=gate?m.plane_gate_direct[w->type]:m.plane_down_direct[w->type];
            staged_pso=gate?m.plane_gate_direct_staged[w->type]:m.plane_down_direct_staged[w->type];
        }
        const bool measured_shape=!gate || w->type==GGML_TYPE_IQ3_S;
        const bool separate=measured_shape && indirect && grouped && column_pso && staged_pso;
        if(t->op_params[9]&&a[6]&&m.plane_gate_pair[w->type]){
            pso=gate?m.plane_gate_pair[w->type]:m.plane_down_pair[w->type];
            column_pso=gate?m.plane_gate_column_pair[w->type]:m.plane_down_column_pair[w->type];
        }
        [enc setComputePipelineState:separate?column_pso:pso];
        const int sources[]={0,1,gate?3:2,gate?4:2,gate?5:3};
        for(int i=0;i<5;++i)[enc setBuffer:(id<MTLBuffer>)b[sources[i]].metal offset:b[sources[i]].offs atIndex:i];
        [enc setBytes:a length:sizeof(a) atIndex:5];
        const int packed=(!gate&&a[6]&&!grouped)?5:1;
        [enc setBuffer:(id<MTLBuffer>)b[packed].metal offset:b[packed].offs atIndex:6];
        if(indirect)[enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)job_buffer.metal indirectBufferOffset:grid_offset+(separate&&partitioned?(gate?48:64):(gate?0:16)) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        else [enc dispatchThreadgroups:MTLSizeMake(gate?(N+31)/32:(N+63)/64,rows*8,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        if(separate){
            // The two kernels write disjoint expert jobs; the following graph
            // dependency provides the consumer barrier.
            [enc setComputePipelineState:staged_pso];
            a[9]=partitioned;[enc setBytes:a length:sizeof(a) atIndex:5];
            [enc dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)job_buffer.metal indirectBufferOffset:grid_offset+(partitioned?(gate?80:96):(gate?0:16)) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        }
        return;
    }
    if (op == SM_DFLASH_RING_ATTN) {
        const auto &m = mpp_state(enc.device);
        const uint32_t a[]{uint32_t(t->src[3]->ne[1]),uint32_t(t->src[3]->ne[0]),1,
            uint32_t(SmDFlashRingOffsets::queries),uint32_t(SmDFlashRingOffsets::keys),
            uint32_t(SmDFlashRingOffsets::values),uint32_t(SmDFlashRingOffsets::partials),
            uint32_t(t->src[2]->nb[1] / sizeof(float))};
        const auto bind = [&](int index, int source) {
            [enc setBuffer:(id<MTLBuffer>)b[source].metal offset:b[source].offs atIndex:index];
        };
        [enc setComputePipelineState:m.dflash_ring_pack];
        bind(0,0);bind(1,1);bind(2,2);bind(3,3);
        [enc setBytes:a length:sizeof(a) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(8*2048,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:m.dflash_ring_split];
        bind(0,0);bind(1,4);bind(2,5);bind(3,6);
        [enc setBytes:a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(4,4,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:m.dflash_ring_reduce];
        bind(0,0);[enc setBytes:a length:sizeof(a) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(4,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }

    if(op==SM_DFLASH_FEATURE_PACK){
        const auto&m=mpp_state(enc.device);
        const uint32_t count=t->op_params[7];
        uint32_t a[12]={uint32_t(t->src[0]->ne[0]),count,uint32_t(t->op_params[8]),uint32_t(t->op_params[9])};
        [enc setComputePipelineState:m.dflash_feature_pack];
        for(int i=0;i<=8;++i){
            auto buf=b[i<=count?i:1];
            [enc setBuffer:(id<MTLBuffer>)buf.metal offset:buf.offs atIndex:i];
            if(i&&i<=count)a[3+i]=t->src[i-1]->nb[1]/4;
        }
        const auto idx=b[a[3]?count+1:1];
        [enc setBuffer:(id<MTLBuffer>)idx.metal offset:idx.offs atIndex:9];
        [enc setBytes:a length:sizeof(a) atIndex:10];
        [enc dispatchThreads:MTLSizeMake(a[0],count,t->ne[1]) threadsPerThreadgroup:MTLSizeMake(MIN(256,a[0]),1,1)];
        return;
    }
    if (op == SM_DFLASH_PACK_BF16) {
        const auto *x = t->src[0];
        const auto *gate = t->src[1];
        const uint32_t a[]{uint32_t(x->ne[0]), uint32_t(x->ne[1]), uint32_t(x->nb[1] / sizeof(float)),
                           gate ? uint32_t(gate->nb[2] / sizeof(float)) : uint32_t(t->ne[1])};
        [enc setComputePipelineState:gate ? ssd_gate_bf16 : mpp_state(enc.device).dflash_pack_bf16];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:1];
        [enc setBytes:a length:sizeof(a) atIndex:2];
        if (gate) [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:3];
        [enc dispatchThreads:MTLSizeMake(gate ? a[0] / 4 : a[0], t->ne[1], 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if(op==SM_HC_PLANES_MIX){
        const auto&m=mpp_state(enc.device);const uint32_t a[]={uint32_t(t->op_params[8]||t->op_params[12]?t->op_params[7]:t->ne[1]),uint32_t(t->op_params[8]),uint32_t(t->op_params[12]?t->op_params[13]:0)};
        [enc setComputePipelineState:m.hc_planes_mix];
        const int order[]={2,1,0,3};
        for(int i=0;i<4;++i)[enc setBuffer:(id<MTLBuffer>)b[order[i]].metal offset:b[order[i]].offs atIndex:i];
        [enc setBytes:a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(64,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }
    if (op==SM_DENSE_PROJECT_PLANES) {
        const auto &m=mpp_state(enc.device);
        const bool hc_epilogue=t->op_params[11]!=0;
        uint32_t a[]={uint32_t(t->src[1]->ne[0]),uint32_t(hc_epilogue?260:t->ne[0]),
                      uint32_t(hc_epilogue?(t->op_params[11]&65535):t->ne[1]),
                      uint32_t(t->op_params[8]),uint32_t(t->op_params[9]),uint32_t(hc_epilogue),
                      uint32_t(t->op_params[11]>>16),uint32_t(hc_epilogue&&t->op_params[12]?t->op_params[13]:0)};
        const bool tiled=t->op_params[10]==2 && t->src[2]!=nullptr;
        const bool split=t->op_params[10]==4;
        const bool column=!tiled && a[2]<=2 && t->op_params[7]==GGML_TYPE_Q8_0 &&
            ((a[0]==4096&&a[1]==2048)||(a[0]==2048&&a[1]==8192));
        [enc setComputePipelineState:tiled?(t->op_params[7]==GGML_TYPE_Q6_K?m.project_q6_planes_tiles:m.project_q8_planes_tiles)
            :column?m.project_q8_column:split?m.project_q8_planes_k4:(t->op_params[7]==GGML_TYPE_Q6_K?m.project_q6_planes:m.project_q8_planes)];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        auto out=split?b[3]:b[0];
        [enc setBuffer:(id<MTLBuffer>)out.metal offset:out.offs atIndex:2];
        [enc setBytes:a length:sizeof(a) atIndex:3];
        if (!column) {
            auto tbuf = tiled ? b[3] : b[1];
            [enc setBuffer:(id<MTLBuffer>)tbuf.metal offset:tbuf.offs atIndex:4];
        }
        [enc dispatchThreadgroups:MTLSizeMake((a[1]+31)/32,(a[2]+15)/16,split?4:1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        if(split){
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:m.project_planes_reduce4];
            [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:0];
            [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:1];
            const uint32_t reduce[]={a[1]*a[2],uint32_t(hc_epilogue),a[2],uint32_t(t->op_params[11]>>16),uint32_t(hc_epilogue&&t->op_params[12]?t->op_params[13]:0)};
            [enc setBytes:reduce length:sizeof(reduce) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(reduce[0],1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        return;
    }
    if (op == SM_ROUTER_BF16_F32) {
        const auto &m=mpp_state(enc.device);
        const uint32_t a[]={uint32_t(t->src[0]->ne[0]),uint32_t(t->ne[0]),uint32_t(t->ne[1]),uint32_t(t->src[1]->nb[1]/4)};
        [enc setComputePipelineState:m.router_bf16_f32];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:2];
        [enc setBytes:a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((a[1]+7)/8,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }
    if (op == SM_DFLASH_PROJECT_BF16 || op == SM_DFLASH_PROJECT_AF4) {
        const auto &m = mpp_state(enc.device);
        const uint32_t a[]{uint32_t(t->src[1]->ne[0]), uint32_t(t->ne[0]), uint32_t(t->ne[1])};
        const bool context=op==SM_DFLASH_PROJECT_AF4 && t->op_params[7]==64;
        auto projection = context ? m.dflash_project_af4_m64 :
                          op == SM_DFLASH_PROJECT_AF4 ? m.dflash_project_af4 : m.dflash_project_bf16;
        if (!projection) GGML_ABORT("Requested DFlash projection kernel is unavailable");
        [enc setComputePipelineState:projection];
        [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:2];
        [enc setBytes:a length:sizeof(a) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((a[1] + 31) / 32, context ? (a[2]+63)/64 : op==SM_DFLASH_PROJECT_AF4 ? (a[2]+15)/16 : 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }

    if (op == SM_TREE_INDEX_SCORES) {
        [enc setComputePipelineState:tree_pipeline(enc.device, 5)];
        for (int i=0; i<8; ++i) [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        uint32_t a[]={uint32_t(t->ne[0]),uint32_t(t->src[1]->ne[1]),uint32_t(t->src[3]->ne[1]),
            uint32_t(t->op_params[7]),uint32_t(t->op_params[8]),uint32_t(t->op_params[9]),uint32_t(t->op_params[10]),
            uint32_t(t->src[1]->nb[1]/4),uint32_t(t->src[1]->nb[2]/4),uint32_t(t->src[2]->nb[1]/4)};
        [enc setBytes:a length:sizeof(a) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(t->ne[1],1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        return;
    }
    if (op == SM_TREE_CELLS) {
        [enc setComputePipelineState:tree_pipeline(enc.device, 6)];
        for (int i=0; i<4; ++i) [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        uint32_t a[]={uint32_t(t->ne[0]),uint32_t(t->ne[1])};
        [enc setBytes:a length:sizeof(a) atIndex:4];
        [enc dispatchThreads:MTLSizeMake(t->ne[0],t->ne[1],1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }
    if (op == SM_TREE_COMMIT_BATCH) {
        [enc setComputePipelineState:tree_pipeline(enc.device, 7)];
        for(int i=0;i<4;++i)[enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc dispatchThreadgroups:MTLSizeMake(t->src[2]->ne[1],1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }
    if (op == SM_TREE_MASK || op == SM_TREE_COMMIT) {
        [enc setComputePipelineState:tree_pipeline(enc.device, op == SM_TREE_MASK ? 3 : 4)];
        for (int i=0; i<3; ++i) [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        if (op == SM_TREE_MASK) {
            auto base = t->src[2] ? b[3] : b[0];
            [enc setBuffer:(id<MTLBuffer>)base.metal offset:base.offs atIndex:3];
            uint32_t a[]={uint32_t(t->ne[0]),uint32_t(t->ne[1]),uint32_t(t->op_params[7]),uint32_t(t->src[2]!=nullptr)};
            [enc setBytes:a length:sizeof(a) atIndex:4];
            [enc dispatchThreads:MTLSizeMake(t->ne[0],t->ne[1],1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        } else {
            uint32_t a[]={uint32_t(t->op_params[7]),uint32_t(t->op_params[8]),uint32_t(t->op_params[9]),uint32_t(t->op_params[10]),uint32_t(t->src[0]->type==GGML_TYPE_I8?2:t->src[0]->type==GGML_TYPE_F16)};
            [enc setBytes:a length:sizeof(a) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(a[1],1,1) threadsPerThreadgroup:MTLSizeMake(MIN(256u,a[1]),1,1)];
        }
        return;
    }
    if (op == SM_DFLASH_TREE) {
        using namespace qwenedge::native;
        const DFlashTreeWorkspace w;
        const auto bind = [&](int index, int source, size_t offset = 0) {
            [enc setBuffer:(id<MTLBuffer>)b[source].metal offset:b[source].offs + offset atIndex:index];
        };
        // The draft head omits the anchor. Dispatch only its actual rows.
        const NSUInteger positions = NSUInteger(t->src[0]->ne[1]);
        const bool tiled_tree = t->src[5] != nullptr && t->op_params[13] == 256;
        [enc setComputePipelineState:tree_pipeline(enc.device, tiled_tree ? 8 : 0)];
        bind(0, 1); bind(1, 0, w.partial_ids); bind(2, 0, w.partial_values);
        bind(3, 5, offsetof(DFlashTreeRequest, selector));
        if (tiled_tree) bind(4, 6);
        [enc dispatchThreadgroups:MTLSizeMake(positions * t->op_params[7], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:tree_pipeline(enc.device, 1)];
        bind(0, 0, w.partial_ids); bind(1, 0, w.partial_values);
        bind(2, 0, offsetof(DFlashTreeResult, candidates)); bind(3, 0, w.unary);
        bind(4, 2); bind(5, 3); bind(6, 4); bind(7, 5, offsetof(DFlashTreeRequest, selector));
        [enc dispatchThreadgroups:MTLSizeMake(positions, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:tree_pipeline(enc.device, 2)];
        bind(0, 0, offsetof(DFlashTreeResult, candidates)); bind(1, 0, w.unary); bind(2, 0, w.partial_values);
        bind(3, 5, offsetof(DFlashTreeRequest, chain)); bind(4, 5, offsetof(DFlashTreeRequest, chain_rates));
        bind(5, 0, offsetof(DFlashTreeResult, tree_tokens)); bind(6, 0, offsetof(DFlashTreeResult, tree_rows));
        bind(7, 0, offsetof(DFlashTreeResult, scores)); bind(8, 0, offsetof(DFlashTreeResult, size));
        bind(9, 0, offsetof(DFlashTreeResult, caps));
        bind(10, 5, offsetof(DFlashTreeRequest, tree));
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }

    if (op >= SM_DFLASH_CONV && op <= SM_DFLASH_SELECT) {
        const bool tiled_cand = op == SM_DFLASH_CANDIDATES && t->src[1] != nullptr && t->op_params[13] == 256;
        const bool selector = (op == SM_DFLASH_CANDIDATES || op == SM_DFLASH_SELECT) && t->op_params[12];
        const bool vector_gather = op == SM_DFLASH_GATHER_KV && t->op_params[12] &&
            t->ne[0] == 256 && t->src[0]->ne[1] == 2048 &&
            !(b[0].offs % 8 || b[1].offs % 8 || b[2].offs % 16);
        auto parallel = selector || vector_gather ? ssd_draft_pipeline(enc.device, op, tiled_cand) : nil;
        if (tiled_cand && !parallel) (void)pipeline(enc.device, op);
        [enc setComputePipelineState:parallel ?: (tiled_cand ? g_dflash_cand_tiles_pso : pipeline(enc.device, op))];
        const int sources = op == SM_DFLASH_CONV ? 4 : op == SM_DFLASH_SELECT ? 5 :
            op == SM_DFLASH_GATHER_KV ? 3 : tiled_cand ? 2 : 1;
        for (int i = 0; i <= sources; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        uint32_t a[6]{};
        uint32_t cols = uint32_t(t->ne[0]), rows = uint32_t(t->ne[1]);
        if (op == SM_DFLASH_CONV) { a[0]=cols; a[1]=rows; a[2]=t->op_params[7]; }
        if (op == SM_DFLASH_POSITIONS) { a[0]=cols; a[1]=t->op_params[7]; }
        if (op == SM_DFLASH_GATHER_KV) {
            a[0]=cols; a[1]=rows; a[2]=uint32_t(t->src[0]->ne[1]);
            a[3]=uint32_t(t->src[1]->ne[1]); a[4]=t->op_params[7];
        }
        if (op == SM_DFLASH_MASK) { a[0]=cols; a[1]=rows; a[2]=t->op_params[7]; a[3]=t->op_params[15]; }
        if (op == SM_DFLASH_CANDIDATES) {
            a[0]=t->op_params[7]; a[1]=rows; a[2]=t->op_params[8]; a[3]=t->op_params[9];
            a[4]=t->op_params[10]; a[5]=t->op_params[11];
        }
        if (op == SM_DFLASH_SELECT) {
            a[0]=uint32_t(t->src[1]->ne[1]); a[1]=t->op_params[7]; a[2]=uint32_t(t->src[0]->ne[0]/32); a[3]=t->op_params[15];
        }
        [enc setBytes:a length:sizeof(a) atIndex:sources+1];
        if (op == SM_DFLASH_CANDIDATES || op == SM_DFLASH_SELECT)
            [enc dispatchThreadgroups:MTLSizeMake(op == SM_DFLASH_SELECT ? 1 : a[2], op == SM_DFLASH_SELECT ? 1 : rows, 1)
                threadsPerThreadgroup:MTLSizeMake(parallel && op == SM_DFLASH_SELECT ? 512 : 32,1,1)];
        else if (vector_gather && parallel)
            [enc dispatchThreads:MTLSizeMake(cols/4, rows, 1) threadsPerThreadgroup:MTLSizeMake(64, 4, 1)];
        else [enc dispatchThreads:MTLSizeMake(cols,rows,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        return;
    }

    if (op == SM_SSD_UNPACK_PLANES) {
        const auto &m = mpp_state(enc.device);
        const uint32_t K = uint32_t(t->ne[0]), N = uint32_t(t->ne[1]);
        const uint32_t args[] = {K, N, N, 0};
        GGML_ASSERT(t->op_params[7] == GGML_TYPE_Q6_K || t->op_params[7] == GGML_TYPE_Q8_0);
        [enc setComputePipelineState:t->op_params[7] == GGML_TYPE_Q6_K ? m.unpack_q6_planes : m.unpack_q8_planes];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(K / 8, N, 1) threadsPerThreadgroup:MTLSizeMake(MIN(64u, K / 8), 1, 1)];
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
            const bool gated = t->op_params[10] == 2;
            const uint32_t act_args[] = {K, M, uint32_t(x->nb[1] / sizeof(float)),
                                        gated ? uint32_t(t->src[3]->nb[2] / sizeof(float)) : 0u};
            [enc setComputePipelineState:gated ? ssd_gate_act : m.act_f16];
            [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:0];
            [enc setBuffer:sc_buf offset:(sc_off + lay.off_xh) atIndex:1];
            [enc setBytes:act_args length:sizeof(act_args) atIndex:2];
            if (gated) [enc setBuffer:(id<MTLBuffer>)b[4].metal offset:b[4].offs atIndex:3];
            const NSUInteger k4 = K / 4;
            [enc dispatchThreads:MTLSizeMake(k4, M, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)256, k4), 1, 1)];
        }

        const bool unpacked = w->type == GGML_TYPE_F16;
        if (!unpacked) {
            id<MTLComputePipelineState> dq_pso = nil;
            const bool planar=t->op_params[12]>0;
            const auto weight_type=planar ? ggml_type(t->op_params[12]-1) : w->type;
            switch (weight_type) {
            case GGML_TYPE_Q8_0: dq_pso = m.dq_q8_0; break;
            case GGML_TYPE_Q4_K: dq_pso = m.dq_q4_K; break;
            case GGML_TYPE_Q5_K: dq_pso = m.dq_q5_K; break;
            case GGML_TYPE_Q6_K: dq_pso = m.dq_q6_K; break;
            default: GGML_ABORT("Unsupported SM_DENSE_GEMM type");
            }
            if(planar) dq_pso=weight_type==GGML_TYPE_Q6_K?m.unpack_q6_planes:m.unpack_q8_planes;
            struct { uint32_t K, N, row_bytes, pad; } dq_args = {K, N,
                planar?uint32_t(t->op_params[13]):uint32_t(w->nb[1]), planar?uint32_t(t->op_params[15]):0u};
            [enc setComputePipelineState:dq_pso];
            [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
            [enc setBuffer:sc_buf offset:(sc_off + lay.off_wh) atIndex:1];
            [enc setBytes:&dq_args length:sizeof(dq_args) atIndex:2];
            const NSUInteger k16 = planar ? K / 8 : K / 16;
            [enc dispatchThreads:MTLSizeMake(k16, N, 1) threadsPerThreadgroup:MTLSizeMake(MIN((NSUInteger)64, k16), 1, 1)];
        }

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
            tm = 32; tn = 16; gemm_pso = t->type == GGML_TYPE_F16 ? ssd_hc_half : m.dense_hc_narrow;
        }
        [enc setComputePipelineState:gemm_pso];
        [enc setBuffer:input_half ? (id<MTLBuffer>)b[2].metal : sc_buf
                 offset:input_half ? b[2].offs : (sc_off + lay.off_xh) atIndex:0];
        [enc setBuffer:unpacked ? (id<MTLBuffer>)b[1].metal : sc_buf
                 offset:unpacked ? b[1].offs : (sc_off + lay.off_wh) atIndex:1];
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
        const bool scatter = t->op_params[12] && ssd_moe_transfer(enc.device);
        [enc setComputePipelineState:scatter ? ssd_scatter : m.moe_gather];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_stok) atIndex:1];
        [enc setBuffer:sc_buf offset:(sc_off + lay.off_xs)   atIndex:2];
        if (scatter) {
            const uint32_t args[] = {hidden, gargs.x_stride, rows, lay.max_rows};
            [enc setBytes:args length:sizeof(args) atIndex:3];
            [enc setBuffer:ph_buf offset:(ph_off + lay.off_pos) atIndex:4];
        } else {
            [enc setBytes:&gargs length:sizeof(gargs) atIndex:3];
        }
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
        [enc setComputePipelineState:sm_expert_plane_tensor(rg_t)?m.plane_gu_prefill[rg_t->type]:m.moe_gu6[rg_t->type]];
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
        [enc setComputePipelineState:sm_expert_plane_tensor(rd_t)?m.plane_dn_prefill[rd_t->type]:m.moe_down6[rd_t->type]];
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
        const bool vectorize = t->op_params[12] && ssd_moe_transfer(enc.device);
        [enc setComputePipelineState:vectorize ? ssd_combine : m.moe_combine];
        [enc setBuffer:sc_buf  offset:(sc_off + lay.off_ye) atIndex:0];
        [enc setBuffer:ph_buf  offset:(ph_off + lay.off_pos) atIndex:1];
        [enc setBuffer:ph_buf  offset:(ph_off + lay.off_sw)  atIndex:2];
        [enc setBuffer:(id<MTLBuffer>)b[5].metal offset:b[5].offs atIndex:3];
        [enc setBuffer:(id<MTLBuffer>)gbuf.metal offset:gbuf.offs atIndex:4];
        [enc setBuffer:out_buf offset:out_off                atIndex:5];
        [enc setBytes:&cargs length:sizeof(cargs) atIndex:6];
        [enc dispatchThreads:MTLSizeMake(vectorize ? hidden / 4 : hidden, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
        const bool tree_forward = op == SM_GDN128 && t->src[9] && t->op_params[10];
        const bool tree_tape = op == SM_GDN128 && t->src[9] && !tree_forward;
        if (tree_tape || tree_forward) {
            [enc setComputePipelineState:tree_forward ? ssd_forward_pipeline(enc.device) : g_gdn_tape_pso];
            [enc setBuffer:(id<MTLBuffer>)b[10].metal offset:b[10].offs atIndex:11];
        }
        const auto *q = t->src[0], *k = t->src[1], *v = t->src[2];
        uint32_t args[] = {uint32_t(q->ne[1]), uint32_t(v->ne[1]), uint32_t(v->ne[2]),
                           uint32_t(q->nb[2] / 16), uint32_t(k->nb[2] / 16),
                           uint32_t(t->src[3]->nb[1] / 4), uint32_t(t->src[4]->nb[1] / 4),
                           uint32_t(v->nb[2] / 4), uint32_t(t->op_params[7]),
                           uint32_t(op == SM_GDN_CHUNK128 && t->op_params[9])};
        // Prefill uses different row/lane partitions. Fold raw pending tapes
        // with the row-wise decoder before either Prefill implementation.
        if(args[9]){
                const uint32_t restore[]={args[1],args[8]};
                [enc setComputePipelineState:pipeline(enc.device,SM_GDN_RESTORE)];
                [enc setBuffer:(id<MTLBuffer>)b[8].metal offset:b[8].offs atIndex:0];
                [enc setBuffer:(id<MTLBuffer>)b[8].metal offset:b[8].offs atIndex:1];
                [enc setBuffer:(id<MTLBuffer>)b[9].metal offset:b[9].offs atIndex:2];
                [enc setBytes:restore length:sizeof(restore) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32,args[1],1) threadsPerThreadgroup:MTLSizeMake(32,4,1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [enc setComputePipelineState:pipeline(enc.device,SM_GDN_CHUNK128)];
        }
        bool narrow_recur = false;
        if (op == SM_GDN_CHUNK128 && t->op_params[8]) {
            const auto &m = mpp_state(enc.device);
            [enc setComputePipelineState:m.gdn_prepare];
            [enc setBuffer:(id<MTLBuffer>)b[10].metal offset:b[10].offs atIndex:0];
            const int inputs[] = {1,2,4,5,6,7};
            for (int i=0;i<6;++i) [enc setBuffer:(id<MTLBuffer>)b[inputs[i]].metal offset:b[inputs[i]].offs atIndex:i+1];
            [enc setBytes:args length:sizeof(args) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((args[2]+15)/16,args[1],1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            narrow_recur = t->op_params[11] && m.ssd_gdn_recur;
            [enc setComputePipelineState:narrow_recur ? m.ssd_gdn_recur : m.gdn_recur];
            [enc setBuffer:(id<MTLBuffer>)b[10].metal offset:b[10].offs atIndex:11];
        }
        for (int i = 0; i < 10; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:10];
        const bool chunked = op == SM_GDN_CHUNK128;
        const bool paired = !chunked && t->op_params[11] && !t->src[9] && args[8] && g_gdn_pair_pso;
        if (paired) [enc setComputePipelineState:g_gdn_pair_pso];
        const uint32_t groups = tree_tape ? 1 : narrow_recur ? 8 : chunked ? 4 : paired ? 16 : 32;
        [enc dispatchThreadgroups:MTLSizeMake(groups, args[1], 1)
            threadsPerThreadgroup:MTLSizeMake(32, tree_tape ? 8 : narrow_recur ? 2 : 4, 1)];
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
        if (t->src[6]) {
            [enc setComputePipelineState:g_ple_tree_pso];
            [enc setBuffer:(id<MTLBuffer>)b[7].metal offset:b[7].offs atIndex:8];
        }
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
        uint32_t n_chunks_out = uint32_t(t->op_params[10]);
        uint32_t args[5] = {groups, heads, rows, stride, n_chunks_out};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        [enc setBytes:args length:sizeof(args) atIndex:2];
        NSUInteger n_chunks = (groups + 63u) / 64u;
        [enc dispatchThreadgroups:MTLSizeMake((n_chunks + 15u) / 16u, rows, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return;
    }
    if (op == SM_QSA_SPARSE_ATTN_SPLITK) {
        const auto *q = t->src[0], *k = t->src[1], *v = t->src[2], *sel = t->src[3];
        uint32_t kv_heads = uint32_t(k->ne[1]);
        uint32_t gqa = uint32_t(q->ne[1] / MAX(1, k->ne[1]));
        uint32_t n_rows = uint32_t(t->ne[2]);
        uint32_t num_splits = uint32_t(t->op_params[8]);
        if(t->op_params[9]){
            const bool mapped_list = t->op_params[12] != 0;
            const auto&m=mpp_state(enc.device);SmQsaGroupOffsets lay;lay.init(n_rows, mapped_list ? 64 : k->ne[2], kv_heads, 8);
            const bool quantized = t->op_params[10] != 0;
            const uint32_t unit = quantized ? 1 : 2;
            uint32_t ca[]={n_rows,uint32_t(sel->ne[0]),uint32_t(q->nb[1]/4),uint32_t(q->nb[2]/4),
                uint32_t(k->nb[1]/unit),uint32_t(k->nb[2]/unit),uint32_t(v->nb[1]/unit),uint32_t(v->nb[2]/unit),
                uint32_t(t->op_params[7]),kv_heads,gqa,uint32_t(k->ne[2]),lay.list_stride,num_splits};
            auto scratch=(id<MTLBuffer>)b[5].metal;size_t off=b[5].offs;
            if (!mapped_list) {
                [enc setComputePipelineState:m.qsa_decode_lists8];
                [enc setBuffer:(id<MTLBuffer>)b[4].metal offset:b[4].offs atIndex:0];[enc setBuffer:scratch offset:off atIndex:1];
                [enc setBytes:ca length:sizeof(ca) atIndex:2];[enc setThreadgroupMemoryLength:((ca[11]+3)/4)*4 atIndex:0];
                [enc dispatchThreadgroups:MTLSizeMake(lay.groups,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc setThreadgroupMemoryLength:0 atIndex:0];
            }
            [enc setComputePipelineState:m.qsa_decode_queries8];
            [enc setBytes:ca length:sizeof(ca) atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:0];[enc setBuffer:scratch offset:off+lay.off_queries atIndex:1];
            [enc dispatchThreads:MTLSizeMake(8*512,lay.groups*kv_heads,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:quantized ? m.qsa_decode_group8q8_packed : m.qsa_decode_group8];
            for(int i=0;i<4;++i)[enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
            [enc setBuffer:scratch offset:off+lay.off_queries atIndex:1];
            if (mapped_list) [enc setBuffer:(id<MTLBuffer>)b[4].metal offset:b[4].offs atIndex:4];
            else [enc setBuffer:scratch offset:off atIndex:4];
            if(quantized)[enc setBuffer:(id<MTLBuffer>)b[6].metal offset:b[6].offs atIndex:6];
            else [enc setBuffer:scratch offset:off atIndex:6];[enc setBytes:ca length:sizeof(ca) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kv_heads,lay.groups,num_splits) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            return;
        }
        const bool quantized = t->op_params[10] != 0;
        const uint32_t unit = quantized ? 1 : 2;
        if(gqa==8 && !quantized) [enc setComputePipelineState:g_qsa8_pso];
        uint32_t args[12] = {n_rows, uint32_t(sel->ne[0]),
                             uint32_t(q->nb[1] / sizeof(float)), uint32_t(q->nb[2] / sizeof(float)),
                             uint32_t(k->nb[1] / unit), uint32_t(k->nb[2] / unit),
                             uint32_t(v->nb[1] / unit), uint32_t(v->nb[2] / unit),
                             uint32_t(t->op_params[7]), kv_heads, gqa, num_splits};
        if (t->op_params[13]) {
            const SmSsdVerifyOffsets lay(t);
            id<MTLBuffer> scratch = (id<MTLBuffer>)b[5].metal;
            const size_t dots = b[5].offs, probs = dots + lay.probabilities, scales = dots + lay.scales;
            [enc setComputePipelineState:quantized ? ssd_dots_q8 : ssd_dots];
            [enc setBuffer:scratch offset:dots atIndex:0];
            for (int i = 1; i < 5; ++i)
                [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
            [enc setBytes:args length:sizeof(args) atIndex:5];
            if (quantized)
                [enc setBuffer:(id<MTLBuffer>)b[6].metal offset:b[6].offs atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(kv_heads, n_rows, args[1] / 32)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:ssd_probs];
            [enc setBuffer:scratch offset:probs atIndex:1];
            [enc setBuffer:scratch offset:scales atIndex:2];
            [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(kv_heads, n_rows, num_splits)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:quantized ? ssd_values_q8 : ssd_values];
            [enc setBuffer:scratch offset:probs atIndex:0];
            [enc setBuffer:scratch offset:scales atIndex:1];
            [enc setBuffer:(id<MTLBuffer>)b[3].metal offset:b[3].offs atIndex:2];
            if (quantized)
                [enc setBuffer:(id<MTLBuffer>)b[6].metal offset:b[6].offs atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(kv_heads * 2, n_rows, num_splits)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        for (int i = 0; i < 5; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, n_rows, num_splits)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_QSA_SPARSE_ATTN_REDUCE) {
        if(t->op_params[8])[enc setComputePipelineState:g_qsa_packed_reduce_pso];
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
        if (t->op_params[8]) {
            const auto &m = mpp_state(enc.device);
            if (m.qsa_group_lists && m.qsa_group_queries && m.qsa_group_attention) {
                const uint32_t rows = uint32_t(t->ne[2]), window = uint32_t(k->ne[2]);
                const bool quantized = t->op_params[9] != 0;
                GGML_ASSERT(!quantized || (k->type == GGML_TYPE_I8 && t->src[5]));
                constexpr uint32_t query_group = 2;
                SmQsaGroupOffsets lay; lay.init(rows, window, kv_heads, query_group);
                const uint32_t unit = quantized ? 1 : 2;
                uint32_t args[] = {rows, uint32_t(sel->ne[0]), uint32_t(q->nb[1]/4), uint32_t(q->nb[2]/4),
                    uint32_t(k->nb[1]/unit), uint32_t(k->nb[2]/unit), uint32_t(v->nb[1]/unit), uint32_t(v->nb[2]/unit),
                    uint32_t(t->op_params[7]), kv_heads, gqa, window, lay.list_stride};
                auto scratch = (id<MTLBuffer>)b[5].metal; const size_t off = b[5].offs;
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
                if (quantized) [enc setBuffer:(id<MTLBuffer>)b[6].metal offset:b[6].offs atIndex:6];
                else [enc setBuffer:scratch offset:off atIndex:6];
                [enc setBuffer:scratch offset:off atIndex:4];[enc setBytes:args length:sizeof(args) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(kv_heads,lay.groups,1) threadsPerThreadgroup:MTLSizeMake(quantized ? 256 : query_group*32,1,1)];
                return;
            }
        }
        const bool quantized = t->op_params[10] != 0;
        const uint32_t unit = quantized ? 1 : 2;
        if (quantized) {
            GGML_ASSERT(t->op_params[11] && ssd_flash_q8);
            [enc setComputePipelineState:ssd_flash_q8];
        } else if (t->ne[2] > 8 && q->ne[0] == 256 && gqa <= 16 && !sm_plan_record_only()) {
            const auto &m = mpp_state(enc.device);
            if (m.supported && m.qsa_flash)
                [enc setComputePipelineState:t->op_params[11] ? ssd_flash : m.qsa_flash];
        }
        uint32_t args[11] = {uint32_t(t->ne[2]), uint32_t(sel->ne[0]),
                             uint32_t(q->nb[1] / sizeof(float)), uint32_t(q->nb[2] / sizeof(float)),
                             uint32_t(k->nb[1] / unit), uint32_t(k->nb[2] / unit),
                             uint32_t(v->nb[1] / unit), uint32_t(v->nb[2] / unit),
                             uint32_t(t->op_params[7]), kv_heads, gqa};
        for (int i = 0; i < 5; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:args length:sizeof(args) atIndex:5];
        if (quantized)
            [enc setBuffer:(id<MTLBuffer>)b[6].metal offset:b[6].offs atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(kv_heads, t->ne[2], 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return;
    }
    if (op == SM_SELECT_TILES) {
        uint32_t n_tiles = uint32_t(t->op_params[7]);
        uint32_t flags = uint32_t(t->op_params[9]);
        uint32_t args[4] = {n_tiles, uint32_t(t->op_params[8]), uint32_t(t->ne[0]), flags};
        [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        if (t->src[1])
            [enc setBuffer:(id<MTLBuffer>)b[2].metal offset:b[2].offs atIndex:2];
        else
            [enc setBuffer:(id<MTLBuffer>)b[0].metal offset:b[0].offs atIndex:2];
        [enc setBytes:args length:sizeof(args) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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
        uint32_t args[6] = {rank, hc, rows, stride, has_inj,uint32_t(t->op_params[12]?t->op_params[13]:0)};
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
        uint32_t args[9] = {hidden, hc, rows, inj_stride, br_stride, eps_bits, 0u,
                            uint32_t(t->op_params[11]),uint32_t(t->op_params[12]?t->op_params[13]:0)};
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
        uint32_t args[7] = {rows, w_stride, sg_stride, inj_stride, has_norm, eps_bits,uint32_t(t->op_params[12]?t->op_params[13]:0)};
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
    if (op == SM_GATE_NORM && t->type == GGML_TYPE_BF16) {
        const auto *x = t->src[0];
        const uint32_t a[] = {uint32_t(x->ne[0]), uint32_t(x->ne[1]), uint32_t(t->src[1]->nb[2] / 4),
                              uint32_t(t->op_params[7]), uint32_t(t->op_params[8]), uint32_t(x->ne[2])};
        [enc setComputePipelineState:g_gate_norm_bf16_pso];
        for (int i = 0; i < 4; ++i)
            [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
        [enc setBytes:a length:sizeof(a) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(a[1],16,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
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
            if(t->src[4] && t->op_params[8]){
                auto*x=t->src[0];
                uint32_t ca[]={uint32_t(x->ne[0]),uint32_t(x->ne[1]),uint32_t(x->nb[1]/4),uint32_t(t->op_params[7]),uint32_t(t->op_params[8]),uint32_t(t->op_params[9]),uint32_t(t->op_params[10])};
                [enc setComputePipelineState:g_conv4_tree_norm_pso];
                for(int i=0;i<5;++i)[enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
                [enc setBytes:ca length:sizeof(ca) atIndex:5];
                [enc setBuffer:(id<MTLBuffer>)b[5].metal offset:b[5].offs atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(ca[0]/128,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                return;
            }
            if (t->src[4]) {
                [enc setComputePipelineState:g_conv4_tree_pso];
                [enc setBuffer:(id<MTLBuffer>)b[5].metal offset:b[5].offs atIndex:6];
            }
            auto *x = t->src[0];
            uint32_t slots = t->op_params[7] > 0 ? uint32_t(t->op_params[7]) : uint32_t(x->ne[1]);
            if (!t->src[4] && t->op_params[8] && slots == x->ne[1] && slots <= 8) {
                const uint32_t a[] = {uint32_t(x->ne[0]), slots, uint32_t(x->nb[1] / 4), slots,
                                      uint32_t(t->op_params[8]), uint32_t(t->op_params[9])};
                [enc setComputePipelineState:g_conv4_verify_norm_pso];
                for (int i = 0; i < 5; ++i)
                    [enc setBuffer:(id<MTLBuffer>)b[i].metal offset:b[i].offs atIndex:i];
                [enc setBytes:a length:sizeof(a) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(a[0] / 128, 1, 1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                return;
            }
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
            args[3] = t->src[4] ? uint32_t(t->op_params[10]) : slots;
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
extern "C" void qwenedge_metal_event(ggml_metal_encoder_t, id<MTLSharedEvent>, uint64_t, bool);
struct ExpertStorage {
    static constexpr size_t ring_cap = 256;
    static constexpr size_t max_layers = 128;
    static constexpr size_t map_stride = 1024;
    id<MTLDevice> device = nil;
    id<MTLBuffer> buffer = nil;
    id<MTLBuffer> map_buffer = nil;
    id<MTLBuffer> preattn_buffer = nil;
    id<MTLSharedEvent> pub_event = nil;
    id<MTLSharedEvent> ready_event = nil;
    id<MTLSharedEvent> done_event = nil;
    id<MTLSharedEvent> ple_event = nil;
    id<MTLComputePipelineState> host_wait_pipeline = nil;
    id<MTLBuffer> release_counters = nil;
    int layer_rows[128]{};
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
        s->preattn_buffer = [s->device newBufferWithLength:ExpertStorage::max_layers * 512 options:MTLResourceStorageModeShared];
        s->pub_event = [s->device newSharedEvent];
        s->ready_event = [s->device newSharedEvent];
        s->done_event = [s->device newSharedEvent];
        s->ple_event = [s->device newSharedEvent];
        s->host_wait_pipeline = sm_hoststep_wait_pipeline(s->device);
        if (s->host_wait_pipeline) {
            s->release_counters = [s->device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            if (s->release_counters) std::memset(s->release_counters.contents,0,4096);
        }
        if (!s->buffer || !s->map_buffer || !s->preattn_buffer || !s->pub_event || !s->ready_event || !s->done_event || !s->ple_event) {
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
    qwenedge_metal_event(encoder, s->ple_event, s->ple_armed_seq.load(std::memory_order_acquire), false);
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
        [s->release_counters release];
        [s->ple_event release];
        [s->done_event release];
        [s->ready_event release];
        [s->pub_event release];
        [s->preattn_buffer release];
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
    if (s->release_counters) {
        __atomic_store_n(reinterpret_cast<uint32_t *>(s->release_counters.contents), uint32_t(seq), __ATOMIC_RELEASE);
    }
    s->ready_event.signaledValue = seq;

    sm_hoststep_signal(s->ready_event);
}
extern "C" void sm_storage_signal_done(void *ptr, uint64_t seq) {
    auto *s = static_cast<ExpertStorage *>(ptr);
    std::atomic_thread_fence(std::memory_order_release);
    if (s->release_counters) {
        __atomic_store_n(reinterpret_cast<uint32_t *>(static_cast<char *>(s->release_counters.contents) + 128), uint32_t(seq), __ATOMIC_RELEASE);
    }
    s->done_event.signaledValue = seq;

    sm_hoststep_signal(s->done_event);
}

static void encode_expert(ggml_metal_encoder_t encoder, const ggml_tensor *t, const ggml_metal_buffer_id *b) {
    sm_expert_job *job;
    memcpy(&job, t->op_params + 10, sizeof(job));
    auto *s = static_cast<ExpertStorage *>(job->storage);
    const int op = t->op_params[6];
    const int idx = job->index & 127;

    if (op == SM_EXPERT_READY) {
        if (s->layer_rows[idx]<=8) sm_expert_event_wait(encoder,s->ready_event,s->layer_seq[idx],s->host_wait_pipeline,s->release_counters,0,nil);
        else qwenedge_metal_event(encoder, s->ready_event, s->layer_seq[idx], false);
        return;
    }
    if (op == SM_EXPERT_DONE) {
        if (s->layer_rows[idx]<=8)
            sm_expert_event_wait(encoder, s->done_event, s->layer_seq[idx], s->host_wait_pipeline,
                                 s->release_counters, 128, t->op_params[9] ? s->pub_event : nil);
        else qwenedge_metal_event(encoder, s->done_event, s->layer_seq[idx], false);
        return;
    }

    if (op == SM_EXPERT_PREATTN) {
        const uint32_t rows = uint32_t(t->src[0]->ne[1]);
        const int live = MIN(int(rows), job->live);
        const uint64_t seq = ++s->next_seq;
        const size_t pa_offs = size_t(idx) * 512;
        id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)qwenedge_metal_native_encoder(encoder);
        (void)pipeline(enc.device, SM_EXPERT_BEGIN);
        [enc setComputePipelineState:g_expert_preattn_pso];
        [enc setBuffer:s->preattn_buffer offset:pa_offs atIndex:0];
        [enc setBuffer:(id<MTLBuffer>)b[1].metal offset:b[1].offs atIndex:1];
        uint32_t args[] = {uint32_t(live), uint32_t(t->src[0]->nb[1] / 4)};
        [enc setBytes:args length:sizeof(args) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(live > 4 ? 256 : 128, 1, 1)];
        auto *pa_ptr = reinterpret_cast<float *>(static_cast<char *>(s->preattn_buffer.contents) + pa_offs);
        s->ring[seq & (ExpertStorage::ring_cap - 1)] = {job->layer, nullptr, pa_ptr, int(rows), live, 1, t->op_params[9], seq};
        s->enqueued_seq.store(seq, std::memory_order_release);
        qwenedge_metal_event(encoder, s->pub_event, seq, true);
        return;
    }

    const uint32_t width = uint32_t(t->op_params[7]), top = uint32_t(t->op_params[8]);
    if (op == SM_EXPERT_BEGIN) {
        const uint32_t rows = uint32_t(t->src[0]->ne[1]);
        const int live = MIN(int(rows), job->live);
        const uint64_t seq = ++s->next_seq;
        const size_t work_offs = size_t(seq % s->num_slots) * s->slot_bytes;
        s->layer_seq[idx] = seq;
        s->layer_rows[idx] = rows;
        s->layer_offs[idx] = work_offs;

        int pred_mode = 0;
        uint32_t pstride = 0;
        if (t->src[3]) {
            pred_mode = t->src[3]->type == GGML_TYPE_F32 ? 1 : 2;
            pstride = uint32_t(t->src[3]->nb[1] / 4);
        }

        id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)qwenedge_metal_native_encoder(encoder);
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
                threadsPerThreadgroup:MTLSizeMake(rows > 4 ? 256 : 128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(skip_x ? 1 : (width + 255) / 256, rows, 1)
                threadsPerThreadgroup:MTLSizeMake(skip_x ? 32 : 256, 1, 1)];
        }

        auto *routed_ptr = reinterpret_cast<int *>(static_cast<char *>(((id<MTLBuffer>)b[0].metal).contents) + b[0].offs);
        auto *work_ptr = reinterpret_cast<float *>(static_cast<char *>(s->buffer.contents) + work_offs);
        s->ring[seq & (ExpertStorage::ring_cap - 1)] = {job->layer, routed_ptr, work_ptr, int(rows), live,
                                                        pred_mode, t->op_params[9], seq};
        s->enqueued_seq.store(seq, std::memory_order_release);

        qwenedge_metal_event(encoder, s->pub_event, seq, true);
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

    if (wait_done) {
        if (rows<=8) sm_expert_event_wait(encoder,s->done_event,seq,s->host_wait_pipeline,s->release_counters,128,nil);
        else qwenedge_metal_event(encoder, s->done_event, seq, false);
    }
    id<MTLComputeCommandEncoder> enc = (id<MTLComputeCommandEncoder>)qwenedge_metal_native_encoder(encoder);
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
