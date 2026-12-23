#include "graph/dflash_tree_abi.h"
#pragma once
// Persistent Single-Wave 512-Thread TMA Fused GDN Decode Megakernel (#3-v4):
//   - Rec CTAs placed at b = 0..hv-1 so they launch FIRST on free SMs during pre-GDN
//     hc_fused tail and pre-load state_bank + Records replay + conv_bank + W_ba
//     100% BEFORE pdl_wait() (zero qkv tiles on rec CTAs!).
//   - Non-rec CTAs (b = hv..G-1) stream W_qkvz via TMA cp.async.bulk (L2::evict_first)
//     with register-resident X, then immediately TMA-prefetch W_out into SMEM!
//   - Zero-shuffle col-lane GDN recurrence runs hidden behind z_proj; fused gate_norm128_i8
//     writes y_i8 directly from registers; SplitK=16 SMEM out_proj completes in ~1.8 us!
//   - Cross-GPU generic: sm_89 (RTX 4090) & sm_120 (RTX 5090 / PRO 5000).

#include "pdl.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>

namespace qwenedge::native::gdn_mid {

inline size_t gdn_align256(size_t n) { return (n + 255u) & ~size_t(255u); }
inline void gdn_i8_weight_ptrs(const void *base, int N, int K, const int8_t *&w_i8, const float *&w_sc) {
    const auto *p = static_cast<const uint8_t *>(base);
    w_i8 = reinterpret_cast<const int8_t *>(p);
    w_sc = reinterpret_cast<const float *>(p + gdn_align256(size_t(N) * size_t(K)));
}
inline void gdn_i8_blk64_act_ptrs(void *base, int M, int K, int8_t *&x_i8, __half *&x_blk_sc) {
    auto *p = static_cast<uint8_t *>(base);
    x_i8 = reinterpret_cast<int8_t *>(p);
    x_blk_sc = reinterpret_cast<__half *>(p + gdn_align256(size_t(M) * size_t(K)));
}

constexpr int kMaxTiles = 1024;
constexpr int kMaxSyncLayers = 64;
constexpr int kDynSmemBytes = 100352; // 98 KiB
constexpr int kOffRed       = 81920;  // 80 KiB
constexpr int kOffPerm      = 98304;  // 96 KiB
constexpr int kOffRec       = 66560;  // 65 KiB (after padded 128x129 state tile = 66048 B)
constexpr int kOutSmemRow   = 4096;   // 16 x 4096 B = 64 KiB W_out in SMEM

struct alignas(64) GdnMidSync {
    uint32_t gen;
    uint32_t done_ctas;
    uint32_t c_norm_max;
    uint32_t c_rec;
    uint32_t row_max[8];
    uint32_t pad[4];
    uint32_t flg[kMaxTiles];
};

struct GdnMidWorkspace {
    GdnMidSync *sync = nullptr;
    float      *qkvz_buf[2] = {};
    int8_t     *y_i8_buf[2] = {};
    float      *y_sc_buf[2] = {};
    float      *tree_state_buf = nullptr;
    int         max_tree_hv = 0;
    int         max_qkvz = 0;
    int         max_kout = 0;
    int         sm_count = 0;
    int         arch_major = 0;
    int         device   = -1;
    bool        smem_set = false;
};

__device__ __forceinline__ unsigned smem_u32(const void *p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t *bar, uint32_t count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count) : "memory");
#endif
}

__device__ __forceinline__ void mbar_fence_init() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t *bar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait(uint64_t *bar, uint32_t ph) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{\n.reg .pred done;\nwait_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
        "@done bra end_%=;\nbra wait_%=;\nend_%=:\n}\n"
        :: "r"(smem_u32(bar)), "r"(ph), "r"(0x989680u) : "memory");
#endif
}

__device__ __forceinline__ void bulk_w2s(void *dst, const void *src, uint32_t bytes, uint64_t *bar) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
        :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol) : "memory");
#endif
}

__device__ __forceinline__ void pfence_async() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ uint32_t ld_acq_u32(const uint32_t *p) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
    v = *reinterpret_cast<const volatile uint32_t *>(p);
#endif
    return v;
}

__device__ __forceinline__ void st_rel_u32(uint32_t *p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile uint32_t *>(p) = v;
#endif
}

__device__ __forceinline__ void pf_l2_line(const void *p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#endif
}

__device__ __forceinline__ void bar_sync_half(int half) {
    if (half == 0) asm volatile("bar.sync 1, 256;" ::: "memory");
    else           asm volatile("bar.sync 2, 256;" ::: "memory");
}

__device__ __forceinline__ void bar_sync_rank(int rank) {
    if (rank == 0)      asm volatile("bar.sync 8, 128;" ::: "memory");
    else if (rank == 1) asm volatile("bar.sync 9, 128;" ::: "memory");
    else if (rank == 2) asm volatile("bar.sync 10, 128;" ::: "memory");
    else                asm volatile("bar.sync 11, 128;" ::: "memory");
}

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

struct PermTail {
    uint64_t bar_p1[2];
    uint64_t bar_out;
    uint64_t pad0;
};

struct RecSmem {
    float  q[8][128];        // 4,096 B
    float  k[8][128];        // 4,096 B
    float  v[8][128];        // 4,096 B (in-place -> attn!)
    float  red_kv[4][4][32]; // 2,048 B
    float  red_o[4][4][32];  // 2,048 B
    float  rk_tmp[128];      //   512 B
    float  sum_q[8][4];      //   128 B
    float  sum_k[8][4];      //   128 B
    float2 gates[8];         //    64 B
    float  ba_red[8][2][16]; // 1,024 B
    DFlashTreeRow tree[8];   //    64 B
    uint8_t save_mask[8];    //     8 B
};

static_assert(kOffRec + sizeof(RecSmem) <= kOffPerm, "RecSmem overflow");
static_assert(kOffRed + 8192 <= kOffPerm, "Red overlap");
static_assert(kOffPerm + sizeof(PermTail) <= kDynSmemBytes, "PermTail overflow");

struct GdnMidArgs {
    const int8_t  *w_qkv_i8;
    const float   *w_qkv_sc;
    const int8_t  *w_z_i8;
    const float   *w_z_sc;
    const void    *w_beta;
    const float   *w_beta_sc;
    const void    *w_alpha;
    const float   *w_alpha_sc;
    const int8_t  *w_out_i8;
    const float   *w_out_sc;
    const float   *x_f32;
    const int8_t  *x_i8;
    const __half  *x_blk_sc;
    const float   *conv_w;
    float         *conv_bank;
    const int32_t *conv_back;
    const float   *bias;
    const float   *decay;
    const float   *norm_w;
    float         *state_bank;
    const int     *state_back;
    const int     *active_rows;
    const DFlashTreeRow *tree_rows;
    float         *tree_state_buf;
    float         *qkvz_buf;
    int8_t        *y_i8_buf;
    float         *y_sc_buf;
    float         *out;
    GdnMidSync    *sync;
    int K;
    int hk;
    int hv;
    int rows;
    int conv_slot_stride;
    int state_slot_stride;
    int record_slots;
    float eps;
    bool ba_f32;
    bool sigmoid_gate;
};

template <bool Records, bool Tree = false>
__global__ void __launch_bounds__(512, 1) gdn_mid_chain_kernel(const __grid_constant__ GdnMidArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(128) uint8_t sm[];
    PermTail &perm = *reinterpret_cast<PermTail *>(sm + kOffPerm);
    float (*s_red)[8][16][8] = reinterpret_cast<float (*)[8][16][8]>(sm + kOffRed);
    int32_t (*s_ired)[16][8] = reinterpret_cast<int32_t (*)[16][8]>(sm + kOffRed);

    const int b     = int(blockIdx.x);
    const int G     = int(gridDim.x);
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int half  = tid >> 8;
    const int ltid  = tid & 255;
    const int lwarp = warp & 7;
    const int gid   = lane >> 2;
    const int t4    = lane & 3;
    const int c0    = t4 * 2;
    const int c1    = c0 + 1;

    const int K = a.K;
    const int hk = a.hk;
    const int hv = a.hv;
    const int rows = a.rows;
    const int N_qkv = (2 * hk + hv) * 128;
    const int N_z   = hv * 128;
    const int N_qkvz = N_qkv + N_z;
    const int n_qkv_tiles = N_qkv >> 4;
    const int n_z_tiles   = N_z >> 4;
    const int n_all_tiles = n_qkv_tiles + n_z_tiles;
    const int n_out_tiles = K >> 4;
    const uint32_t slot_bytes = uint32_t(16 * K);

    // Rec CTAs are FIRST (b = 0..hv-1) so they launch immediately during pre-GDN hc_fused
    // tail and finish ALL state_bank + Records + conv + W_ba loads BEFORE pdl_wait()!
    const bool is_rec   = (b < hv);
    const int  head     = b;
    const int  n_nonrec = G - hv;
    const int  nr_b     = b - hv; // 0..n_nonrec-1
    const int  nr_stride = n_nonrec * 2;
    const int  nr_id    = nr_b * 2 + half;

    // Assign out_proj tiles to non-rec CTAs FIRST (so 35B has ZERO overlap between rec & out!)
    const int out_slot = is_rec ? (n_nonrec + b) : nr_b;
    const bool has_out = (out_slot < n_out_tiles);

    const uint32_t gen = a.sync->gen + 1u;

#if __CUDA_ARCH__ >= 900
    if (tid == 0) {
        mbar_init(&perm.bar_p1[0], 1);
        mbar_init(&perm.bar_p1[1], 1);
        mbar_init(&perm.bar_out, 1);
        mbar_fence_init();
    }
    __syncthreads();

    auto issue_out_tma = [&](int ot) {
        if (tid == 0) {
            pfence_async();
            const uint32_t row_sm = uint32_t(N_z <= kOutSmemRow ? N_z : kOutSmemRow);
            mbar_expect_tx(&perm.bar_out, 16u * row_sm);
            if (N_z <= kOutSmemRow) {
                bulk_w2s(sm, a.w_out_i8 + size_t(ot) * 16 * N_z, 16u * row_sm, &perm.bar_out);
            } else {
                for (int r = 0; r < 16; ++r) {
                    bulk_w2s(sm + size_t(r) * kOutSmemRow,
                             a.w_out_i8 + size_t(ot * 16 + r) * N_z, kOutSmemRow, &perm.bar_out);
                }
            }
        }
        if (N_z > kOutSmemRow && (lane & 7) == 0) {
            const int row_pf = ot * 16 + warp;
            const int8_t *wp = a.w_out_i8 + size_t(row_pf) * N_z + kOutSmemRow;
            for (int off = (lane >> 3) * 128; off < (N_z - kOutSmemRow); off += 512) {
                pf_l2_line(wp + off);
            }
        }
    };

    auto qkvz_tile_ptr = [&](int tl) -> const int8_t * {
        return (tl < n_qkv_tiles)
            ? (a.w_qkv_i8 + size_t(tl) * 16 * K)
            : (a.w_z_i8 + size_t(tl - n_qkv_tiles) * 16 * K);
    };
    // Non-rec CTAs pre-fetch first 2 W_qkv/W_z tiles via TMA BEFORE pdl_wait()!
    if (!is_rec && ltid == 0 && nr_id < n_all_tiles) {
        mbar_expect_tx(&perm.bar_p1[half], slot_bytes);
        bulk_w2s(sm + size_t(half) * slot_bytes,
                 qkvz_tile_ptr(nr_id), slot_bytes, &perm.bar_p1[half]);
    }
#endif

    // =========================================================================
    // BRANCH A: REC CTAs (b = 0..hv-1)
    //   Pre-PDL: load state_bank + replay Records + load conv_w/bank + load W_ba!
    //   Post-PDL: fast ba (~0.5 us) -> conv1d + zero-shuffle GDN -> gate_norm_i8!
    // =========================================================================
    if (is_rec) {
        float *sm_state = reinterpret_cast<float *>(sm);
        RecSmem &rec_s  = *reinterpret_cast<RecSmem *>(sm + kOffRec);

        // --- PRE-PDL: 100% independent of pre-GDN hc_fused! ---
        const int base_h = head * 128;
        {
            const float *src_s = Records
                ? (a.state_bank + size_t(base_h) * 128)
                : (a.state_bank + size_t(*a.state_back) * a.state_slot_stride + size_t(base_h) * 128);
            const float4 *src4 = reinterpret_cast<const float4 *>(src_s);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int col_ld = warp * 8 + c;
                const float4 v = src4[col_ld * 32 + lane];
                float *dst_r = sm_state + col_ld * 129 + lane * 4;
                dst_r[0] = v.x; dst_r[1] = v.y; dst_r[2] = v.z; dst_r[3] = v.w;
            }
        }
        __syncthreads();

        const int rank = tid >> 7;
        const int rlt  = tid & 127;
        const int rg   = rlt >> 5;
        const int col  = rank * 32 + lane;

        float sreg[32];
        {
            const float *scol = sm_state + col * 129 + rg * 32;
            #pragma unroll
            for (int r = 0; r < 32; ++r) sreg[r] = scol[r];
        }
        if constexpr (Records) {
            const float *records = a.state_bank + size_t(hv) * 128 * 128;
            const int keep  = a.state_back[0] - a.state_back[2];
            const int rhalf = a.state_back[1];
            for (int t = 1; t < keep; ++t) {
                const float *rec = records + ((size_t(rhalf) * a.record_slots + t) * hv + head) * 260;
                if (tid < 128) rec_s.rk_tmp[tid] = __ldg(rec + tid);
                __syncthreads();
                const float d  = __ldg(rec + 256);
                const float dl = __ldg(rec + 128 + col);
                const float *rk_rg = rec_s.rk_tmp + rg * 32;
                #pragma unroll
                for (int r = 0; r < 32; ++r) sreg[r] = fmaf(d, sreg[r], rk_rg[r] * dl);
                __syncthreads();
            }
        }

        // Preload conv weights & history BEFORE pdl_wait()!
        const int group  = head % hk;
        const int role_c = tid >> 7;
        const int c_loc  = tid & 127;
        const int ch_c   = (role_c == 0) ? (group * 128 + c_loc)
                         : (role_c == 1) ? ((hk + group) * 128 + c_loc)
                         : (role_c == 2) ? ((2 * hk + head) * 128 + c_loc) : 0;
        float4 wc = make_float4(0.f, 0.f, 0.f, 0.f);
        float ac = 0.f, bc = 0.f, cc = 0.f, ac0 = 0.f, bc0 = 0.f, cc0 = 0.f;
        if (role_c < 3) {
            wc = __ldg(reinterpret_cast<const float4 *>(a.conv_w) + ch_c);
            const float *cstart = a.conv_bank + size_t(*a.conv_back) * a.conv_slot_stride;
            ac = cstart[size_t(ch_c) * 3 + 0];
            bc = cstart[size_t(ch_c) * 3 + 1];
            cc = cstart[size_t(ch_c) * 3 + 2];
            ac0 = ac; bc0 = bc; cc0 = cc;
        }

        // Preload W_ba into registers BEFORE pdl_wait()!
        const int K4 = K >> 2;
        const bool has_k1 = (tid + 512 < K4);
        float4 wb0, wa0, wb1 = make_float4(0.f, 0.f, 0.f, 0.f), wa1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (a.ba_f32) {
            const float4 *wbp = reinterpret_cast<const float4 *>(static_cast<const float *>(a.w_beta) + size_t(head) * K);
            const float4 *wap = reinterpret_cast<const float4 *>(static_cast<const float *>(a.w_alpha) + size_t(head) * K);
            wb0 = __ldg(wbp + tid);
            wa0 = __ldg(wap + tid);
            if (has_k1) { wb1 = __ldg(wbp + tid + 512); wa1 = __ldg(wap + tid + 512); }
        } else {
            const char4 *wbp = reinterpret_cast<const char4 *>(static_cast<const int8_t *>(a.w_beta) + size_t(head) * K);
            const char4 *wap = reinterpret_cast<const char4 *>(static_cast<const int8_t *>(a.w_alpha) + size_t(head) * K);
            const char4 qb0 = __ldg(wbp + tid);
            const char4 qa0 = __ldg(wap + tid);
            wb0 = make_float4(float(qb0.x), float(qb0.y), float(qb0.z), float(qb0.w));
            wa0 = make_float4(float(qa0.x), float(qa0.y), float(qa0.z), float(qa0.w));
            if (has_k1) {
                const char4 qb1 = __ldg(wbp + tid + 512);
                const char4 qa1 = __ldg(wap + tid + 512);
                wb1 = make_float4(float(qb1.x), float(qb1.y), float(qb1.z), float(qb1.w));
                wa1 = make_float4(float(qa1.x), float(qa1.y), float(qa1.z), float(qa1.w));
            }
        }

        // --- NOW WAIT FOR pre-GDN hc_fused (x_f32 ready) ---
        pdl_wait();
        pdl_launch_dependents();
        const int live = a.active_rows ? min(rows, max(1, *a.active_rows)) : rows;
        if constexpr (Tree) {
            if (tid < live) {
                rec_s.tree[tid] = a.tree_rows[tid];
            }
            __syncthreads();
            if (tid < live) {
                uint8_t need = 0u;
                for (int u = tid + 2; u < live; ++u) {
                    if (int(rec_s.tree[u].parent) == tid) { need = 1u; break; }
                }
                rec_s.save_mask[tid] = need;
            }
        }

        // Compute alpha/beta gates immediately (W_ba already in registers -> ~0.5 us!)
        for (int t = 0; t < live; ++t) {
            const float4 *xp = reinterpret_cast<const float4 *>(a.x_f32 + size_t(t) * K);
            const float4 x0 = __ldg(xp + tid);
            float db = fmaf(x0.x, wb0.x, fmaf(x0.y, wb0.y, fmaf(x0.z, wb0.z, x0.w * wb0.w)));
            float da = fmaf(x0.x, wa0.x, fmaf(x0.y, wa0.y, fmaf(x0.z, wa0.z, x0.w * wa0.w)));
            if (has_k1) {
                const float4 x1 = __ldg(xp + tid + 512);
                db = fmaf(x1.x, wb1.x, fmaf(x1.y, wb1.y, fmaf(x1.z, wb1.z, fmaf(x1.w, wb1.w, db))));
                da = fmaf(x1.x, wa1.x, fmaf(x1.y, wa1.y, fmaf(x1.z, wa1.z, fmaf(x1.w, wa1.w, da))));
            }
            db = warp_sum32(db);
            da = warp_sum32(da);
            if (lane == 0) {
                rec_s.ba_red[t][0][warp] = db;
                rec_s.ba_red[t][1][warp] = da;
            }
        }
        __syncthreads();
        if (tid < live) {
            float bv = 0.0f, av = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) {
                bv += rec_s.ba_red[tid][0][w];
                av += rec_s.ba_red[tid][1][w];
            }
            const float sc_b = a.ba_f32 ? 1.0f : __ldg(a.w_beta_sc + head);
            const float sc_a = a.ba_f32 ? 1.0f : __ldg(a.w_alpha_sc + head);
            bv *= sc_b;
            av = av * sc_a + __ldg(a.bias + head);
            const float soft = av > 20.0f ? av : logf(1.0f + expf(av));
            rec_s.gates[tid] = make_float2(expf(soft * __ldg(a.decay + head)), 1.0f / (1.0f + expf(-bv)));
        }

        // Wait in parallel (24 lanes) for q(8) + k(8) + v(8) tiles
        if (tid < 24) {
            const int qt = (tid < 8)  ? (group * 8 + tid)
                         : (tid < 16) ? (hk * 8 + group * 8 + (tid - 8))
                                      : (2 * hk * 8 + head * 8 + (tid - 16));
            while (ld_acq_u32(&a.sync->flg[qt]) < gen) {}
        }
        __syncthreads();

        // Parallel Conv1D + SiLU
        if (role_c < 3) {
            for (int t = 0; t < live; ++t) {
                const float xval = __ldg(a.qkvz_buf + size_t(t) * N_qkvz + ch_c);
                float ta = ac, tb = bc, tc = cc;
                if constexpr (Tree) {
                    const int p1 = (t > 0) ? int(rec_s.tree[t].parent) : -1;
                    const int p2 = (p1 > 0) ? int(rec_s.tree[p1].parent) : -1;
                    const int p3 = (p2 > 0) ? int(rec_s.tree[p2].parent) : -1;
                    tc = (p1 >= 0) ? __ldg(a.qkvz_buf + size_t(p1) * N_qkvz + ch_c) : cc0;
                    tb = (p2 >= 0) ? __ldg(a.qkvz_buf + size_t(p2) * N_qkvz + ch_c) : (p1 >= 0 ? cc0 : bc0);
                    ta = (p3 >= 0) ? __ldg(a.qkvz_buf + size_t(p3) * N_qkvz + ch_c) : (p2 >= 0 ? cc0 : (p1 >= 0 ? bc0 : ac0));
                }
                const float hval = fmaf(wc.w, xval, fmaf(wc.z, tc, fmaf(wc.y, tb, wc.x * ta)));
                const float vval = hval * __frcp_rn(1.0f + __expf(-hval));
                if (role_c == 0) {
                    rec_s.q[t][c_loc] = vval;
                    const float sq = warp_sum32(vval * vval);
                    if (lane == 0) rec_s.sum_q[t][warp] = sq;
                } else if (role_c == 1) {
                    rec_s.k[t][c_loc] = vval;
                    const float sk = warp_sum32(vval * vval);
                    if (lane == 0) rec_s.sum_k[t][warp - 4] = sk;
                } else {
                    rec_s.v[t][c_loc] = vval;
                    float *dst_v = a.conv_bank + size_t(rows - 1 - t) * a.conv_slot_stride + size_t(ch_c) * 3;
                    dst_v[0] = tb; dst_v[1] = tc; dst_v[2] = xval;
                }
                if constexpr (!Tree) { ac = bc; bc = cc; cc = xval; }
            }
        }
        __syncthreads();

        constexpr float inv_head = 0.08838834764831845f;
        const float eps_128 = a.eps * (1.0f / 128.0f);
        if (role_c < 2) {
            for (int t = 0; t < live; ++t) {
                if (role_c == 0) {
                    const float tot = rec_s.sum_q[t][0] + rec_s.sum_q[t][1] + rec_s.sum_q[t][2] + rec_s.sum_q[t][3];
                    rec_s.q[t][c_loc] *= (inv_head * rsqrtf(tot * (1.0f / 128.0f) + eps_128));
                } else {
                    const float tot = rec_s.sum_k[t][0] + rec_s.sum_k[t][1] + rec_s.sum_k[t][2] + rec_s.sum_k[t][3];
                    rec_s.k[t][c_loc] *= (inv_head * rsqrtf(tot * (1.0f / 128.0f) + eps_128));
                }
            }
        }
        __syncthreads();

        // Zero-shuffle col-lane GDN recurrence
        const int out_half = Records ? (1 - a.state_back[1]) : 0;
        for (int t = 0; t < live; ++t) {
            if constexpr (Tree) {
                if (t > 0 && int(rec_s.tree[t].parent) != t - 1) {
                    const int par = int(rec_s.tree[t].parent);
                    const float4 *src_p = reinterpret_cast<const float4 *>(
                        a.tree_state_buf + ((size_t(head) * 7 + size_t(par)) * 128 + col) * 128 + rg * 32);
                    #pragma unroll
                    for (int r4 = 0; r4 < 8; ++r4) {
                        const float4 v = src_p[r4];
                        sreg[r4 * 4 + 0] = v.x; sreg[r4 * 4 + 1] = v.y;
                        sreg[r4 * 4 + 2] = v.z; sreg[r4 * 4 + 3] = v.w;
                    }
                }
            }
            const float *qn_rg = rec_s.q[t] + rg * 32;
            const float *kn_rg = rec_s.k[t] + rg * 32;
            const float g_dec = rec_s.gates[t].x;
            const float b_val = rec_s.gates[t].y;

            float kv = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) kv = fmaf(sreg[r], kn_rg[r], kv);
            rec_s.red_kv[rank][rg][lane] = kv;
            bar_sync_rank(rank);

            const float kv_col = rec_s.red_kv[rank][0][lane] + rec_s.red_kv[rank][1][lane]
                               + rec_s.red_kv[rank][2][lane] + rec_s.red_kv[rank][3][lane];
            const float delta = (rec_s.v[t][col] - g_dec * kv_col) * b_val;

            float o = 0.0f;
            #pragma unroll
            for (int r = 0; r < 32; ++r) {
                sreg[r] = fmaf(g_dec, sreg[r], kn_rg[r] * delta);
                o = fmaf(sreg[r], qn_rg[r], o);
            }
            rec_s.red_o[rank][rg][lane] = o;
            bar_sync_rank(rank);

            if (rg == 0) {
                const float ov = rec_s.red_o[rank][0][lane] + rec_s.red_o[rank][1][lane]
                               + rec_s.red_o[rank][2][lane] + rec_s.red_o[rank][3][lane];
                rec_s.v[t][col] = ov * inv_head;
            }
            if constexpr (Tree) {
                if (t < 7 && rec_s.save_mask[t]) {
                    float4 *dst_p = reinterpret_cast<float4 *>(
                        a.tree_state_buf + ((size_t(head) * 7 + size_t(t)) * 128 + col) * 128 + rg * 32);
                    #pragma unroll
                    for (int r4 = 0; r4 < 8; ++r4) {
                        dst_p[r4] = make_float4(sreg[r4 * 4 + 0], sreg[r4 * 4 + 1],
                                                sreg[r4 * 4 + 2], sreg[r4 * 4 + 3]);
                    }
                }
            }
            if constexpr (Records) {
                if (t > 0) {
                    float *rec_dst = a.state_bank + size_t(hv) * 128 * 128 +
                                     ((size_t(out_half) * a.record_slots + t) * hv + head) * 260;
                    if (tid < 128) rec_dst[tid] = rec_s.k[t][tid];
                    if (tid == 0)  rec_dst[256] = g_dec;
                    if (rg == 0)   rec_dst[128 + col] = delta;
                }
            }
            if (!Records || t == 0) {
                float *scol = sm_state + col * 129 + rg * 32;
                #pragma unroll
                for (int r = 0; r < 32; ++r) scol[r] = sreg[r];
                __syncthreads();
                float4 *dst4 = reinterpret_cast<float4 *>(
                    a.state_bank + size_t(Records ? 0 : (rows - 1 - t)) * a.state_slot_stride + size_t(base_h) * 128);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int col_st = warp * 8 + c;
                    const float *sr = sm_state + col_st * 129 + lane * 4;
                    dst4[col_st * 32 + lane] = make_float4(sr[0], sr[1], sr[2], sr[3]);
                }
                if constexpr (!Records) __syncthreads();
            }
        }
        __syncthreads();

        // Wait in parallel (8 lanes) for z tiles
        if (tid < 8) {
            const int zt = n_qkv_tiles + head * 8 + tid;
            while (ld_acq_u32(&a.sync->flg[zt]) < gen) {}
        }
        __syncthreads();

        // Fused gate_norm128_i8
        float4 v4_reg = make_float4(0.f, 0.f, 0.f, 0.f);
        if (warp < live) {
            const float4 a4 = reinterpret_cast<const float4 *>(rec_s.v[warp])[lane];
            const float sq = fmaf(a4.x, a4.x, fmaf(a4.y, a4.y, fmaf(a4.z, a4.z, a4.w * a4.w)));
            const float inv = rsqrtf(warp_sum32(sq) * (1.0f / 128.0f) + a.eps);
            const float4 w4 = __ldg(reinterpret_cast<const float4 *>(a.norm_w) + lane);
            const float4 g4 = __ldg(reinterpret_cast<const float4 *>(
                a.qkvz_buf + size_t(warp) * N_qkvz + N_qkv + head * 128) + lane);
            auto act = [&](float g) {
                const float sig = __frcp_rn(1.0f + __expf(-g));
                return a.sigmoid_gate ? sig : (g * sig);
            };
            v4_reg.x = (inv * a4.x * w4.x) * act(g4.x);
            v4_reg.y = (inv * a4.y * w4.y) * act(g4.y);
            v4_reg.z = (inv * a4.z * w4.z) * act(g4.z);
            v4_reg.w = (inv * a4.w * w4.w) * act(g4.w);
            const float lmax = fmaxf(fmaxf(fabsf(v4_reg.x), fabsf(v4_reg.y)),
                                     fmaxf(fabsf(v4_reg.z), fabsf(v4_reg.w)));
            const float hmax = warp_max32(lmax);
            if (lane == 0) atomicMax(&a.sync->row_max[warp], __float_as_uint(hmax));
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(&a.sync->c_norm_max, 1u);
            while (ld_acq_u32(&a.sync->c_norm_max) < uint32_t(hv)) {}
        }
        __syncthreads();

        if (warp < live) {
            const float rmax = __uint_as_float(a.sync->row_max[warp]);
            const float inv_sc = rmax > 0.0f ? (127.0f / rmax) : 0.0f;
            if (head == 0 && lane == 0) {
                a.y_sc_buf[warp] = rmax > 0.0f ? (rmax / 127.0f) : 1.0f;
            }
            const uint32_t b0 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v4_reg.x * inv_sc)))));
            const uint32_t b1 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v4_reg.y * inv_sc)))));
            const uint32_t b2 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v4_reg.z * inv_sc)))));
            const uint32_t b3 = uint8_t(int8_t(max(-127, min(127, __float2int_rn(v4_reg.w * inv_sc)))));
            uint32_t *out_u32 = reinterpret_cast<uint32_t *>(a.y_i8_buf + size_t(warp) * N_z);
            out_u32[head * 32 + lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }

        if (head < hk && role_c < 2) {
            float bb = bc0, cc_l = cc0;
            for (int t = 0; t < live; ++t) {
                const float xqk = __ldg(a.qkvz_buf + size_t(t) * N_qkvz + ch_c);
                float tb = bb, tc = cc_l;
                if constexpr (Tree) {
                    const int p1 = (t > 0) ? int(rec_s.tree[t].parent) : -1;
                    const int p2 = (p1 > 0) ? int(rec_s.tree[p1].parent) : -1;
                    tc = (p1 >= 0) ? __ldg(a.qkvz_buf + size_t(p1) * N_qkvz + ch_c) : cc0;
                    tb = (p2 >= 0) ? __ldg(a.qkvz_buf + size_t(p2) * N_qkvz + ch_c) : (p1 >= 0 ? cc0 : bc0);
                }
                float *dst_qk = a.conv_bank + size_t(rows - 1 - t) * a.conv_slot_stride + size_t(ch_c) * 3;
                dst_qk[0] = tb; dst_qk[1] = tc; dst_qk[2] = xqk;
                if constexpr (!Tree) { bb = cc_l; cc_l = xqk; }
            }
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            atomicAdd(&a.sync->c_rec, 1u);
        }
#if __CUDA_ARCH__ >= 900
        if (has_out) issue_out_tma(out_slot);
#endif
    } else {
        // =====================================================================
        // BRANCH B: NON-REC CTAs (b = hv..G-1) -> STREAM ALL QKV + Z VIA TMA!
        // =====================================================================
        pdl_wait();
        pdl_launch_dependents();
        const int K16   = K >> 4;
        const int n_blk = K >> 6;
        const int k_start = lwarp * 4;
        const int n_kit = (K16 - k_start + 31) >> 5;
        const int4 *x_p = (gid < rows) ? reinterpret_cast<const int4 *>(a.x_i8 + size_t(gid) * K) : nullptr;
        const __half *sc_c0 = (c0 < rows) ? (a.x_blk_sc + size_t(c0) * n_blk) : nullptr;
        const __half *sc_c1 = (c1 < rows) ? (a.x_blk_sc + size_t(c1) * n_blk) : nullptr;

        int4  x_reg[5];
        float s0_reg[5], s1_reg[5];
        #pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int k4 = k_start + it * 32;
            if (k4 < K16) {
                x_reg[it]  = x_p ? __ldg(x_p + k4 + t4) : make_int4(0, 0, 0, 0);
                s0_reg[it] = sc_c0 ? __half2float(__ldg(sc_c0 + (k4 >> 2))) : 0.0f;
                s1_reg[it] = sc_c1 ? __half2float(__ldg(sc_c1 + (k4 >> 2))) : 0.0f;
            } else {
                x_reg[it] = make_int4(0, 0, 0, 0);
                s0_reg[it] = s1_reg[it] = 0.0f;
            }
        }

        uint32_t ph = 0u;
        for (int tl = nr_id; tl < n_all_tiles; tl += nr_stride) {
            const int next_tl = (tl + nr_stride < n_all_tiles) ? (tl + nr_stride) : -1;
            const int row0 = tl * 16;
            float facc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if __CUDA_ARCH__ >= 900
            mbar_wait(&perm.bar_p1[half], ph);
            ph ^= 1u;
            const uint8_t *slot_ptr = sm + size_t(half) * slot_bytes;
            const int4 *w0_s = reinterpret_cast<const int4 *>(slot_ptr + size_t(gid) * K);
            const int4 *w1_s = reinterpret_cast<const int4 *>(slot_ptr + size_t(gid + 8) * K);
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                if (it >= n_kit) break;
                const int idx = k_start + it * 32 + t4;
                const int4 a0 = w0_s[idx];
                const int4 a1 = w1_s[idx];
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0.x), "r"(a1.x), "r"(a0.y), "r"(a1.y), "r"(x_reg[it].x), "r"(x_reg[it].y), "r"(0));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0.z), "r"(a1.z), "r"(a0.w), "r"(a1.w), "r"(x_reg[it].z), "r"(x_reg[it].w));
                facc[0] = fmaf(float(d0), s0_reg[it], facc[0]);
                facc[1] = fmaf(float(d1), s1_reg[it], facc[1]);
                facc[2] = fmaf(float(d2), s0_reg[it], facc[2]);
                facc[3] = fmaf(float(d3), s1_reg[it], facc[3]);
            }
#else
            const int8_t *wt_base = (tl < n_qkv_tiles)
                ? (a.w_qkv_i8 + size_t(tl) * 16 * K)
                : (a.w_z_i8 + size_t(tl - n_qkv_tiles) * 16 * K);
            const int4 *w0_g = reinterpret_cast<const int4 *>(wt_base + size_t(gid) * K);
            const int4 *w1_g = reinterpret_cast<const int4 *>(wt_base + size_t(gid + 8) * K);
            #pragma unroll
            for (int it = 0; it < 5; ++it) {
                if (it >= n_kit) break;
                const int idx = k_start + it * 32 + t4;
                const int4 a0 = __ldg(w0_g + idx);
                const int4 a1 = __ldg(w1_g + idx);
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                    : "r"(a0.x), "r"(a1.x), "r"(a0.y), "r"(a1.y), "r"(x_reg[it].x), "r"(x_reg[it].y), "r"(0));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0.z), "r"(a1.z), "r"(a0.w), "r"(a1.w), "r"(x_reg[it].z), "r"(x_reg[it].w));
                facc[0] = fmaf(float(d0), s0_reg[it], facc[0]);
                facc[1] = fmaf(float(d1), s1_reg[it], facc[1]);
                facc[2] = fmaf(float(d2), s0_reg[it], facc[2]);
                facc[3] = fmaf(float(d3), s1_reg[it], facc[3]);
            }
#endif
            s_red[half][lwarp][gid    ][c0] = facc[0];
            s_red[half][lwarp][gid    ][c1] = facc[1];
            s_red[half][lwarp][gid + 8][c0] = facc[2];
            s_red[half][lwarp][gid + 8][c1] = facc[3];
            bar_sync_half(half);
#if __CUDA_ARCH__ >= 900
            if (ltid == 0 && next_tl >= 0) {
                pfence_async();
                mbar_expect_tx(&perm.bar_p1[half], slot_bytes);
                bulk_w2s(sm + size_t(half) * slot_bytes,
                         qkvz_tile_ptr(next_tl), slot_bytes, &perm.bar_p1[half]);
            }
#endif
            if (ltid < 128) {
                const int lr = ltid >> 3, lc = ltid & 7, gr = row0 + lr;
                if (lc < rows) {
                    float sum = 0.0f;
                    #pragma unroll
                    for (int sp = 0; sp < 8; ++sp) sum += s_red[half][sp][lr][lc];
                    const float wsc = (gr < N_qkv) ? __ldg(a.w_qkv_sc + gr) : __ldg(a.w_z_sc + (gr - N_qkv));
                    a.qkvz_buf[size_t(lc) * N_qkvz + gr] = sum * wsc;
                }
            }
            bar_sync_half(half);
            if (ltid == 0) st_rel_u32(&a.sync->flg[tl], gen);
        }
        __syncthreads();
#if __CUDA_ARCH__ >= 900
        if (has_out) issue_out_tma(out_slot);
#endif
    }

    // ---- 3. PHASE 3: 512-THREAD SplitK=16 SMEM OUT_PROJ ----
    const int live_out = a.active_rows ? min(rows, max(1, *a.active_rows)) : rows;
    if (has_out) {
        if (tid == 0) {
            while (ld_acq_u32(&a.sync->c_rec) < uint32_t(hv)) {}
        }
        __syncthreads();
    }
    
    if (has_out) {
        const int K16 = N_z >> 4;
        const int k_start = warp * 4;
        const int4 *y_p = (gid < live_out) ? reinterpret_cast<const int4 *>(a.y_i8_buf + size_t(gid) * N_z) : nullptr;
        uint32_t ph_o = 0u;

        for (int ot = out_slot; ot < n_out_tiles; ot += G) {
            const int row0 = ot * 16;
#if __CUDA_ARCH__ >= 900
            mbar_wait(&perm.bar_out, ph_o);
            ph_o ^= 1u;
            const int sm_row_b = (N_z <= kOutSmemRow) ? N_z : kOutSmemRow;
            const int sm_k16   = sm_row_b >> 4;
            const int4 *w0_s = reinterpret_cast<const int4 *>(sm + size_t(gid) * sm_row_b);
            const int4 *w1_s = reinterpret_cast<const int4 *>(sm + size_t(gid + 8) * sm_row_b);
            const int4 *w0_g = reinterpret_cast<const int4 *>(a.w_out_i8 + size_t(row0 + gid) * N_z);
            const int4 *w1_g = reinterpret_cast<const int4 *>(a.w_out_i8 + size_t(row0 + gid + 8) * N_z);
#else
            const int4 *w0_g = reinterpret_cast<const int4 *>(a.w_out_i8 + size_t(row0 + gid) * N_z);
            const int4 *w1_g = reinterpret_cast<const int4 *>(a.w_out_i8 + size_t(row0 + gid + 8) * N_z);
#endif
            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            for (int k4 = k_start; k4 < K16; k4 += 64) {
                const int idx = k4 + t4;
#if __CUDA_ARCH__ >= 900
                const int4 a0 = (k4 < sm_k16) ? w0_s[idx] : __ldg(w0_g + idx);
                const int4 a1 = (k4 < sm_k16) ? w1_s[idx] : __ldg(w1_g + idx);
#else
                const int4 a0 = __ldg(w0_g + idx);
                const int4 a1 = __ldg(w1_g + idx);
#endif
                const int4 xv = y_p ? __ldg(y_p + idx) : make_int4(0, 0, 0, 0);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0.x), "r"(a1.x), "r"(a0.y), "r"(a1.y), "r"(xv.x), "r"(xv.y));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                    : "r"(a0.z), "r"(a1.z), "r"(a0.w), "r"(a1.w), "r"(xv.z), "r"(xv.w));
            }
            s_ired[warp][gid    ][c0] = d0;
            s_ired[warp][gid    ][c1] = d1;
            s_ired[warp][gid + 8][c0] = d2;
            s_ired[warp][gid + 8][c1] = d3;
            __syncthreads();
#if __CUDA_ARCH__ >= 900
            if (ot + G < n_out_tiles) issue_out_tma(ot + G);
#endif
            if (tid < 128) {
                const int lr = tid >> 3, lc = tid & 7, gr = row0 + lr;
                if (lc < rows) {
                    if (lc < live_out) {
                        int32_t sum = 0;
                        #pragma unroll
                        for (int sp = 0; sp < 16; ++sp) sum += s_ired[sp][lr][lc];
                        a.out[size_t(lc) * K + gr] = float(sum) * __ldg(a.w_out_sc + gr) * __ldg(a.y_sc_buf + lc);
                    } else {
                        a.out[size_t(lc) * K + gr] = 0.0f;
                    }
                }
            }
            __syncthreads();
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&a.sync->done_ctas, 1u) == uint32_t(G - 1)) {
            a.sync->c_norm_max = 0u;
            a.sync->c_rec      = 0u;
            a.sync->done_ctas  = 0u;
            #pragma unroll
            for (int t = 0; t < 8; ++t) a.sync->row_max[t] = 0u;
            __threadfence();
            a.sync->gen = gen;
        }
    }
#endif
}

inline GdnMidWorkspace &get_workspace(int need_qkvz, int need_kout) {
    static std::mutex mu;
    static GdnMidWorkspace ws[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    std::lock_guard<std::mutex> lock(mu);
    auto &w = ws[dev];
    if (w.device != dev) {
        int sms = 128, maj = 8;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        w.sm_count = sms > 0 ? sms : 128;
        w.arch_major = maj;
        w.device = dev;
    }
    if (!w.smem_set) {
        cudaFuncSetAttribute(gdn_mid_chain_kernel<true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmemBytes);
        cudaFuncSetAttribute(gdn_mid_chain_kernel<false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmemBytes);
        cudaFuncSetAttribute(gdn_mid_chain_kernel<true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmemBytes);
        cudaFuncSetAttribute(gdn_mid_chain_kernel<false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kDynSmemBytes);
        w.smem_set = true;
    }
    if (!w.sync) {
        cudaMalloc(&w.sync, sizeof(GdnMidSync) * kMaxSyncLayers);
        cudaMemset(w.sync, 0, sizeof(GdnMidSync) * kMaxSyncLayers);
    }
    if (need_qkvz > w.max_qkvz) {
        const int cap = need_qkvz < 16384 ? 16384 : need_qkvz;
        for (int b = 0; b < 2; ++b) {
            if (w.qkvz_buf[b]) cudaFree(w.qkvz_buf[b]);
            cudaMalloc(&w.qkvz_buf[b], size_t(8) * size_t(cap) * sizeof(float));
        }
        w.max_qkvz = cap;
    }
    if (need_kout > w.max_kout) {
        const int cap = need_kout < 6144 ? 6144 : need_kout;
        for (int b = 0; b < 2; ++b) {
            if (w.y_i8_buf[b]) cudaFree(w.y_i8_buf[b]);
            if (w.y_sc_buf[b]) cudaFree(w.y_sc_buf[b]);
            cudaMalloc(&w.y_i8_buf[b], size_t(8) * size_t(cap));
            cudaMalloc(&w.y_sc_buf[b], size_t(8) * sizeof(float));
        }
        w.max_kout = cap;
    }
    return w;
}

inline void ensure_tree_state(int need_hv) {
    auto &w = get_workspace(0, 0);
    if (need_hv > w.max_tree_hv) {
        if (w.tree_state_buf) cudaFree(w.tree_state_buf);
        cudaMalloc(&w.tree_state_buf, size_t(need_hv) * 7 * 128 * 128 * sizeof(float));
        w.max_tree_hv = need_hv;
    }
}

} // namespace qwenedge::native::gdn_mid
