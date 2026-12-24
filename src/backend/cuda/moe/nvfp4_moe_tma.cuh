#pragma once
#include <cuda_bf16.h>

#include "backend/cuda/moe/nvfp4_common.cuh"
#include "offload/dual_prefill.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace qwenedge::native::nvfp4_tma {

constexpr int kBM     = 192; // 3 x 64 tokens per tile (fits ~171 avg jobs/expert in 1 tile)
constexpr int kBK     = 256; // 256 FP4 values = 128 B nibbles + 16 B UE4M3 scales per stage
constexpr int kStages = 2;
constexpr int kProdWarps = 4; // 128 producer threads: 4x cp.async issue rate, 4 lanes/row (64B coalesced)

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "TmaDesc size mismatch");

struct GateUpMaps {
    TmaDesc g_nib;
    TmaDesc g_sc;
    TmaDesc u_nib;
    TmaDesc u_sc;
};

struct DownMaps {
    TmaDesc d_nib;
    TmaDesc d_sc;
};

struct LayerTmaCache {
    GateUpMaps gu{};
    DownMaps dn{};
    const char *gate_ptr = nullptr;
    const char *up_ptr   = nullptr;
    const char *down_ptr = nullptr;
    int cap_l = 0;
    int width = 0;
    int inner = 0;
    size_t gu_eb = 0;
    size_t dn_eb = 0;
    bool gu_ok = false;
    bool dn_ok = false;
    bool dn_sc_tma = false;
};

using EncodeTiledFn = CUresult (*)(
    CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *,
    const cuuint64_t *, const cuuint64_t *,
    const cuuint32_t *, const cuuint32_t *,
    CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

inline EncodeTiledFn get_encode_tiled() {
    static const EncodeTiledFn fn = []() -> EncodeTiledFn {
        void *fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        return reinterpret_cast<EncodeTiledFn>(fp);
    }();
    return fn;
}

inline int sm120_sm_count() {
    static std::atomic<int> cached[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return 0;
    int v = cached[dev].load(std::memory_order_acquire);
    if (v != 0) return v > 0 ? v : 0;
    int major = 0, sms = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        major < 12 || sms <= 0) {
        cudaGetLastError();
        cached[dev].store(-1, std::memory_order_release);
        return 0;
    }
    cached[dev].store(sms, std::memory_order_release);
    return sms;
}

inline bool encode_3d(TmaDesc *out, const void *base,
                      uint64_t d0, uint64_t d1, uint64_t d2,
                      uint64_t s0, uint64_t s1,
                      uint32_t b0, uint32_t b1,
                      CUtensorMapSwizzle swz,
                      CUtensorMapL2promotion l2p) {
    const EncodeTiledFn f = get_encode_tiled();
    if (!f || !base) return false;
    if ((uintptr_t(base) & 15u) != 0 || (s0 & 15u) != 0 || (s1 & 15u) != 0) return false;
    CUtensorMap m{};
    const cuuint64_t dim[3] = {d0, d1, d2};
    const cuuint64_t str[2] = {s0, s1};
    const cuuint32_t box[3] = {b0, b1, 1u};
    const cuuint32_t es[3]  = {1u, 1u, 1u};
    if (f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<void *>(base), dim, str, box, es,
          CU_TENSOR_MAP_INTERLEAVE_NONE, swz, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return false;
    }
    std::memcpy(out, &m, sizeof m);
    return true;
}

inline bool ensure_layer_maps(LayerTmaCache &c,
                              const char *gate_gpu, const char *up_gpu, const char *down_gpu,
                              int cap_l, int width, int inner,
                              size_t gu_eb, size_t dn_eb, bool for_gu) {
    if (sm120_sm_count() <= 0) return false;
    if (cap_l <= 0 || (width % kBK) != 0 || (inner % 128) != 0 || (inner % 64) != 0 || (width % 128) != 0)
        return false;
    if (c.gate_ptr != gate_gpu || c.up_ptr != up_gpu || c.down_ptr != down_gpu ||
        c.cap_l != cap_l || c.width != width || c.inner != inner ||
        c.gu_eb != gu_eb || c.dn_eb != dn_eb) {
        c.gate_ptr = gate_gpu;
        c.up_ptr   = up_gpu;
        c.down_ptr = down_gpu;
        c.cap_l    = cap_l;
        c.width    = width;
        c.inner    = inner;
        c.gu_eb    = gu_eb;
        c.dn_eb    = dn_eb;
        c.gu_ok    = false;
        c.dn_ok    = false;
        c.dn_sc_tma = false;
        if (gate_gpu && up_gpu) {
            const uint64_t k2  = uint64_t(width >> 1);
            const uint64_t k16 = uint64_t(width >> 4);
            const size_t sc_off = size_t(inner) * k2;
            c.gu_ok =
                encode_3d(&c.gu.g_nib, gate_gpu, k2, inner, cap_l, k2, gu_eb, 128, 64,
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) &&
                encode_3d(&c.gu.g_sc, gate_gpu + sc_off, k16, inner, cap_l, k16, gu_eb, 16, 64,
                          CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) &&
                encode_3d(&c.gu.u_nib, up_gpu, k2, inner, cap_l, k2, gu_eb, 128, 64,
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) &&
                encode_3d(&c.gu.u_sc, up_gpu + sc_off, k16, inner, cap_l, k16, gu_eb, 16, 64,
                          CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
        }
        if (down_gpu) {
            const uint64_t k2  = uint64_t(inner >> 1);
            const uint64_t k16 = uint64_t(inner >> 4);
            const size_t sc_off = size_t(width) * k2;
            const bool nib_ok =
                encode_3d(&c.dn.d_nib, down_gpu, k2, width, cap_l, k2, dn_eb, 128, 128,
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE);
            if ((inner % kBK) == 0) {
                c.dn_sc_tma = nib_ok &&
                    encode_3d(&c.dn.d_sc, down_gpu + sc_off, k16, width, cap_l, k16, dn_eb, 16, 128,
                              CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE);
                c.dn_ok = c.dn_sc_tma;
            } else {
                c.dn_sc_tma = false;
                c.dn_ok = nib_ok;
            }
        }
    }
    return for_gu ? c.gu_ok : c.dn_ok;
}

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int sw128_off(int r, int c) {
    return (r << 7) + ((c ^ (r & 7)) << 4);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void mbar_init(uint64_t *b, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(b)), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t *b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nw_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra d_%=;\nbra w_%=;\nd_%=:\n}\n"
                 :: "r"(smem_u32(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t *b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t *b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp16_cg(void *dst, const void *src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem_u32(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_arrive(uint64_t *b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void tma_3d(void *dst, const TmaDesc *map, int c0, int c1, int c2, uint64_t *bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(smem_u32(dst)), "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void fence_async_reads() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t &r0, uint32_t &r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma_nvfp4(float (&c)[4],
                                          uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                          uint32_t b0, uint32_t b1,
                                          uint32_t sfa, uint32_t sfb) {
    constexpr uint16_t kId = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(kId), "h"(kId), "r"(sfb), "h"(kId), "h"(kId));
}
#endif

// ============================================================================
// Persistent Warp-Specialized 3D-TMA NVFP4 Gate+Up+SiLU->NVFP4 Kernel (SM120)
// BM=192 tokens, BN=64 Gate + 64 Up, BK=256, 2-stage mbarrier pipeline, 92 KB SMEM
// 4 producer warps (TMA weights + 4-lane/row coalesced cp.async A) + 12 consumer warps = 512 threads
// ============================================================================
struct GuLayout {
    static constexpr int kBN         = 64;
    static constexpr int kConsWarps  = 12; // 6 M-warps (32 tok each) x 2 N-warps (32 cols each)
    static constexpr int kThreads    = (kConsWarps + kProdWarps) * 32; // 512
    static constexpr int kANibBytes  = kBM * 128; // 24,576
    static constexpr int kAScBytes   = kBM * 16;  //  3,072
    static constexpr int kBgNibBytes = kBN * 128; //  8,192
    static constexpr int kBuNibBytes = kBN * 128; //  8,192
    static constexpr int kBgScBytes  = kBN * 16;  //  1,024
    static constexpr int kBuScBytes  = kBN * 16;  //  1,024
    static constexpr int kTmaBytes   = kBgNibBytes + kBuNibBytes + kBgScBytes + kBuScBytes; // 18,432
    static constexpr int kStageBytes = kANibBytes + kAScBytes + kTmaBytes; // 46,080 (multiple of 1024)
    static constexpr int kSmemBytes  = kStages * kStageBytes + 2 * kStages * 8; // 92,192
    static_assert((kStageBytes % 1024) == 0 && kSmemBytes <= 99 * 1024);
};

__global__ void __launch_bounds__(GuLayout::kThreads, 1)
nvfp4_tma_gate_up_kernel(const __grid_constant__ GateUpMaps maps,
                         const float *__restrict__ gate_sc2,
                         const float *__restrict__ up_sc2,
                         int K, int N, int cap_l, int max_tiles, int top,
                         const int *__restrict__ dual_map,
                         const uint8_t *__restrict__ x_nib,
                         const uint8_t *__restrict__ x_sc,
                         const float *__restrict__ x_sc2,
                         const DualTile *__restrict__ tiles,
                         const int *__restrict__ sorted_jobs,
                         uint8_t *__restrict__ mid_nib,
                         uint8_t *__restrict__ mid_sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using L = GuLayout;
    extern __shared__ __align__(1024) uint8_t smem[];
    uint64_t *full  = reinterpret_cast<uint64_t *>(smem + kStages * L::kStageBytes);
    uint64_t *empty = full + kStages;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full + s, kProdWarps * 32 + 1); // 128 cp.async arrives + 1 TMA expect_tx arrive
            mbar_init(empty + s, L::kConsWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int row_tiles   = N >> 6; // N / 64
    const int total_tasks = max_tiles * row_tiles;
    const int k_steps     = K >> 8; // K / 256
    const int K2          = K >> 1;
    const int K16         = K >> 4;

    if (warp < kProdWarps) {
        // 128 producer threads: 4 threads per row -> 32 rows/step -> 6 steps for 192 rows (2 cp16 per row = 12 cp16/thread!)
        const int r_base = tid >> 2; // 0..31
        const int c4     = tid & 3;  // 0..3 (64B contiguous per 4 threads)
        int step = 0;
        for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
            const int ti = task / row_tiles;
            const int rb = task % row_tiles;
            const DualTile tile = tiles[ti];
            if (tile.count <= 0) break;
            const int loc = __ldg(dual_map + tile.expert);
            if (loc < 0 || loc >= cap_l) continue;

            const int col0 = rb << 6;
            const int cnt  = tile.count;
            const int off0 = tile.offset;

            int ctok_nib[6];
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int r = r_base + (i << 5);
                ctok_nib[i] = (r < cnt) ? (__ldg(sorted_jobs + off0 + r) / top) : -1;
            }
            const int sc_r0 = tid;
            const int sc_r1 = tid + 128;
            const int ctok_sc0 = (sc_r0 < cnt) ? (__ldg(sorted_jobs + off0 + sc_r0) / top) : -1;
            const int ctok_sc1 = (sc_r1 < cnt) ? (__ldg(sorted_jobs + off0 + sc_r1) / top) : -1;

            for (int ks = 0; ks < k_steps; ++ks, ++step) {
                const int st = step & 1;
                mbar_wait(empty + st, ((step >> 1) & 1) ^ 1);

                uint8_t *base   = smem + st * L::kStageBytes;
                uint8_t *sA_nib = base;
                uint8_t *sA_sc  = sA_nib + L::kANibBytes;
                uint8_t *sBg_n  = sA_sc  + L::kAScBytes;
                uint8_t *sBu_n  = sBg_n  + L::kBgNibBytes;
                uint8_t *sBg_s  = sBu_n  + L::kBuNibBytes;
                uint8_t *sBu_s  = sBg_s  + L::kBgScBytes;

                if (tid == 0) {
                    mbar_expect_tx(full + st, L::kTmaBytes);
                    tma_3d(sBg_n, &maps.g_nib, ks << 7, col0, loc, full + st);
                    tma_3d(sBu_n, &maps.u_nib, ks << 7, col0, loc, full + st);
                    tma_3d(sBg_s, &maps.g_sc,  ks << 4, col0, loc, full + st);
                    tma_3d(sBu_s, &maps.u_sc,  ks << 4, col0, loc, full + st);
                }

                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    const int tok = ctok_nib[i];
                    if (tok >= 0) {
                        const int r = r_base + (i << 5);
                        const uint8_t *src = x_nib + size_t(tok) * K2 + (ks << 7);
                        cp16_cg(sA_nib + sw128_off(r, c4),     src + (c4 << 4));
                        cp16_cg(sA_nib + sw128_off(r, c4 + 4), src + ((c4 + 4) << 4));
                    }
                }
                if (ctok_sc0 >= 0) cp16_cg(sA_sc + (sc_r0 << 4), x_sc + size_t(ctok_sc0) * K16 + (ks << 4));
                if (ctok_sc1 >= 0) cp16_cg(sA_sc + (sc_r1 << 4), x_sc + size_t(ctok_sc1) * K16 + (ks << 4));
                cp_arrive(full + st);
            }
        }
        return;
    }

    // Consumer warps (warps 4..15): 6 M-warps x 2 N-warps
    const int cw       = warp - kProdWarps;
    const int m_warp   = cw >> 1; // 0..5 (32 rows each)
    const int n_warp   = cw & 1;  // 0..1 (32 cols each)
    const int m_base   = m_warp * 32;
    const int n0       = n_warp * 32;
    const int group_id = lane >> 2;
    const int tig      = lane & 3;
    const int a_ld_sub = lane & 15;
    const int a_ld_c   = lane >> 4;
    const int b_ld_sub = lane & 7;
    const int b_ld_c   = (lane >> 3) & 1;
    const int N2       = N >> 1;
    const int N16      = N >> 4;
    const int base_lane = group_id * 4;

    int step = 0;
    for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
        const int ti = task / row_tiles;
        const int rb = task % row_tiles;
        const DualTile tile = tiles[ti];
        if (tile.count <= 0) break;
        const int loc = __ldg(dual_map + tile.expert);
        if (loc < 0 || loc >= cap_l) continue;

        const int col0 = rb << 6;
        const int cnt  = tile.count;
        const int off0 = tile.offset;

        float acc_g[2][4][4] = {};
        float acc_u[2][4][4] = {};

        for (int ks = 0; ks < k_steps; ++ks, ++step) {
            const int st = step & 1;
            mbar_wait(full + st, (step >> 1) & 1);

            if (m_base < cnt) {
                const uint8_t *base   = smem + st * L::kStageBytes;
                const uint8_t *sA_nib = base;
                const uint32_t *sA_sc = reinterpret_cast<const uint32_t *>(sA_nib + L::kANibBytes);
                const uint8_t *sBg_n  = base + L::kANibBytes + L::kAScBytes;
                const uint8_t *sBu_n  = sBg_n + L::kBgNibBytes;
                const uint32_t *sBg_s = reinterpret_cast<const uint32_t *>(sBu_n + L::kBuNibBytes);
                const uint32_t *sBu_s = reinterpret_cast<const uint32_t *>(sBu_n + L::kBuNibBytes + L::kBgScBytes);

                #pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    const int c_base = hh << 1;
                    uint32_t a0[2], a1[2], a2[2], a3[2], sfa[2];
                    #pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int m0 = m_base + mi * 16;
                        const int ar = m0 + a_ld_sub;
                        ldsm_x4(a0[mi], a1[mi], a2[mi], a3[mi],
                                smem_u32(sA_nib + sw128_off(ar, c_base + a_ld_c)));
                        const int r_lo = m0 + group_id;
                        const int r_hi = m0 + group_id + 8;
                        sfa[mi] = (tig == 0) ? ((r_lo < cnt) ? sA_sc[r_lo * 4 + hh] : 0u)
                                : (tig == 1) ? ((r_hi < cnt) ? sA_sc[r_hi * 4 + hh] : 0u) : 0u;
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br   = n0 + nt * 8 + b_ld_sub;
                        const int boff = sw128_off(br, c_base + b_ld_c);
                        uint32_t bg0, bg1, bu0, bu1;
                        ldsm_x2(bg0, bg1, smem_u32(sBg_n + boff));
                        ldsm_x2(bu0, bu1, smem_u32(sBu_n + boff));
                        const int ncol = n0 + nt * 8 + group_id;
                        const uint32_t sfbg = (tig == 0) ? sBg_s[ncol * 4 + hh] : 0u;
                        const uint32_t sfbu = (tig == 0) ? sBu_s[ncol * 4 + hh] : 0u;
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            mma_nvfp4(acc_g[mi][nt], a0[mi], a1[mi], a2[mi], a3[mi], bg0, bg1, sfa[mi], sfbg);
                            mma_nvfp4(acc_u[mi][nt], a0[mi], a1[mi], a2[mi], a3[mi], bu0, bu1, sfa[mi], sfbu);
                        }
                    }
                }
            }
            fence_async_reads();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + st);
        }

        if (m_base >= cnt) continue;

        const float gsc2 = __ldg(gate_sc2 + tile.expert);
        const float usc2 = __ldg(up_sc2   + tile.expert);
        auto silu_f32 = [](float g, float u) -> float {
            return (g / (1.0f + __expf(-g))) * u;
        };
        auto emit_nvfp4_sb = [&](int job, int c_sb, float v0, float v1, float v2, float v3) {
            float bmax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
            const uint8_t sc_u8 = nvfp4_f32_to_ue4m3(bmax * (1.0f / 6.0f));
            const float sc_f = nvfp4_e4m3_to_f32(sc_u8);
            const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            const uint32_t ba = nvfp4_f32x2_to_e2m1x2(v0 * inv, v1 * inv);
            const uint32_t bb = nvfp4_f32x2_to_e2m1x2(v2 * inv, v3 * inv);
            const uint32_t a0 = __shfl_sync(0xffffffffu, ba, base_lane + 0);
            const uint32_t a1 = __shfl_sync(0xffffffffu, ba, base_lane + 1);
            const uint32_t a2 = __shfl_sync(0xffffffffu, ba, base_lane + 2);
            const uint32_t a3 = __shfl_sync(0xffffffffu, ba, base_lane + 3);
            const uint32_t b0 = __shfl_sync(0xffffffffu, bb, base_lane + 0);
            const uint32_t b1 = __shfl_sync(0xffffffffu, bb, base_lane + 1);
            const uint32_t b2 = __shfl_sync(0xffffffffu, bb, base_lane + 2);
            const uint32_t b3 = __shfl_sync(0xffffffffu, bb, base_lane + 3);
            if (tig == 0 && job >= 0 && c_sb < N) {
                const uint32_t w0 = a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
                const uint32_t w1 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                *reinterpret_cast<uint2 *>(mid_nib + size_t(job) * N2 + (c_sb >> 1)) = make_uint2(w0, w1);
                mid_sc[size_t(job) * N16 + (c_sb >> 4)] = sc_u8;
            }
        };

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int m0   = m_base + mi * 16;
            const int r_lo = m0 + group_id;
            const int r_hi = m0 + group_id + 8;
            const int p_lo = (r_lo < cnt) ? (off0 + r_lo) : -1;
            const int p_hi = (r_hi < cnt) ? (off0 + r_hi) : -1;
            const int j_lo = (p_lo >= 0) ? __ldg(sorted_jobs + p_lo) : -1;
            const int j_hi = (p_hi >= 0) ? __ldg(sorted_jobs + p_hi) : -1;
            const float xs_lo = (j_lo >= 0) ? __ldg(x_sc2 + (j_lo / top)) : 0.0f;
            const float xs_hi = (j_hi >= 0) ? __ldg(x_sc2 + (j_hi / top)) : 0.0f;
            const float g_lo = xs_lo * gsc2, u_lo = xs_lo * usc2;
            const float g_hi = xs_hi * gsc2, u_hi = xs_hi * usc2;
            #pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const int nt0 = sb * 2, nt1 = sb * 2 + 1;
                const int c_sb = col0 + n0 + sb * 16;
                emit_nvfp4_sb(p_lo, c_sb,
                              silu_f32(acc_g[mi][nt0][0] * g_lo, acc_u[mi][nt0][0] * u_lo),
                              silu_f32(acc_g[mi][nt0][1] * g_lo, acc_u[mi][nt0][1] * u_lo),
                              silu_f32(acc_g[mi][nt1][0] * g_lo, acc_u[mi][nt1][0] * u_lo),
                              silu_f32(acc_g[mi][nt1][1] * g_lo, acc_u[mi][nt1][1] * u_lo));
                emit_nvfp4_sb(p_hi, c_sb,
                              silu_f32(acc_g[mi][nt0][2] * g_hi, acc_u[mi][nt0][2] * u_hi),
                              silu_f32(acc_g[mi][nt0][3] * g_hi, acc_u[mi][nt0][3] * u_hi),
                              silu_f32(acc_g[mi][nt1][2] * g_hi, acc_u[mi][nt1][2] * u_hi),
                              silu_f32(acc_g[mi][nt1][3] * g_hi, acc_u[mi][nt1][3] * u_hi));
            }
        }
    }
#endif
}

// ============================================================================
// Persistent Warp-Specialized 3D-TMA NVFP4 Down + 128B-Coalesced Warp Epilogue (SM120)
// BM=192 jobs, BN=128 cols, BK=256, 2-stage mbarrier pipeline + disjoint per-warp epilogue (99 KB)
// 4 producer warps + 12 consumer warps (3 M-warps x 4 N-warps: each 64 jobs x 32 cols) = 512 threads
// ============================================================================
struct DnLayout {
    static constexpr int kBN         = 128;
    static constexpr int kConsWarps  = 12; // 3 M-warps (64 jobs each) x 4 N-warps (32 cols each)
    static constexpr int kThreads    = (kConsWarps + kProdWarps) * 32; // 512
    static constexpr int kANibBytes  = kBM * 128; // 24,576
    static constexpr int kAScBytes   = kBM * 16;  //  3,072
    static constexpr int kBNibBytes  = kBN * 128; // 16,384
    static constexpr int kBScBytes   = kBN * 16;  //  2,048
    static constexpr int kTmaBytes   = kBNibBytes + kBScBytes; // 18,432
    static constexpr int kStageBytes = kANibBytes + kAScBytes + kTmaBytes; // 46,080 (multiple of 1024)
    static constexpr int kEpiStride  = 36; // 32 floats + 4 pad (bank-conflict-free)
    static constexpr int kEpiWarpFlt = 4 * kEpiStride; // 4 rows x 36 floats = 144 floats = 576 B/warp
    static constexpr int kEpiBytes   = kConsWarps * kEpiWarpFlt * int(sizeof(float)); // 6,912 B
    static constexpr int kSmemBytes  = kStages * kStageBytes + kEpiBytes + 2 * kStages * 8; // 99,104 B
    static_assert((kStageBytes % 1024) == 0 && kSmemBytes <= 100 * 1024);
};

template <bool OutBF16 = false, bool FullBK = true>
__global__ void __launch_bounds__(DnLayout::kThreads, 1)
nvfp4_tma_down_kernel(const __grid_constant__ DownMaps maps,
                      const uint8_t *__restrict__ down_sc_base,
                      size_t dn_expert_bytes,
                      const float *__restrict__ down_sc2,
                      int K, int N, int cap_l, int max_tiles, int top,
                      const int *__restrict__ dual_map,
                      const uint8_t *__restrict__ mid_nib,
                      const uint8_t *__restrict__ mid_sc,
                      const DualTile *__restrict__ tiles,
                      const int *__restrict__ sorted_jobs,
                      const float *__restrict__ route_weights,
                      void *__restrict__ output) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    using L = DnLayout;
    extern __shared__ __align__(1024) uint8_t smem[];
    float *epi_all  = reinterpret_cast<float *>(smem + kStages * L::kStageBytes);
    uint64_t *full  = reinterpret_cast<uint64_t *>(smem + kStages * L::kStageBytes + L::kEpiBytes);
    uint64_t *empty = full + kStages;

    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            mbar_init(full + s, kProdWarps * 32 + 1);
            mbar_init(empty + s, L::kConsWarps);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    const int row_tiles   = N >> 7; // N / 128
    const int total_tasks = max_tiles * row_tiles;
    const int k_steps     = FullBK ? (K >> 8) : ((K + 255) >> 8);
    const int K2          = K >> 1;
    const int K16         = K >> 4;

    if (warp < kProdWarps) {
        const int r_base = tid >> 2;
        const int c4     = tid & 3;
        int step = 0;
        for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
            const int ti = task / row_tiles;
            const int rb = task % row_tiles;
            const DualTile tile = tiles[ti];
            if (tile.count <= 0) break;
            const int loc = __ldg(dual_map + tile.expert);
            if (loc < 0 || loc >= cap_l) continue;

            const int col0 = rb << 7;
            const int cnt  = tile.count;
            const int off0 = tile.offset;

            const int sc_r0 = tid;
            const int sc_r1 = tid + 128;

            for (int ks = 0; ks < k_steps; ++ks, ++step) {
                const int st = step & 1;
                mbar_wait(empty + st, ((step >> 1) & 1) ^ 1);

                uint8_t *base   = smem + st * L::kStageBytes;
                uint8_t *sA_nib = base;
                uint8_t *sA_sc  = sA_nib + L::kANibBytes;
                uint8_t *sB_n   = sA_sc  + L::kAScBytes;
                uint8_t *sB_s   = sB_n   + L::kBNibBytes;

                if (tid == 0) {
                    if constexpr (FullBK) {
                        mbar_expect_tx(full + st, L::kTmaBytes);
                        tma_3d(sB_n, &maps.d_nib, ks << 7, col0, loc, full + st);
                        tma_3d(sB_s, &maps.d_sc,  ks << 4, col0, loc, full + st);
                    } else {
                        mbar_expect_tx(full + st, L::kBNibBytes);
                        tma_3d(sB_n, &maps.d_nib, ks << 7, col0, loc, full + st);
                    }
                }
                const int k2_off = ks << 7;
                const int k16_off = ks << 4;
                const bool partial_k = !FullBK && (k2_off + 128 > K2);
                if constexpr (!FullBK) {
                    const uint8_t *dsc_row = down_sc_base + size_t(loc) * dn_expert_bytes + size_t(col0 + tid) * K16 + k16_off;
                    uint64_t *sbs_u64 = reinterpret_cast<uint64_t *>(sB_s + (tid << 4));
                    if (partial_k) {
                        sbs_u64[0] = *reinterpret_cast<const uint64_t *>(dsc_row);
                        sbs_u64[1] = 0ull;
                    } else {
                        sbs_u64[0] = *reinterpret_cast<const uint64_t *>(dsc_row);
                        sbs_u64[1] = *reinterpret_cast<const uint64_t *>(dsc_row + 8);
                    }
                }

                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    const int r = r_base + (i << 5);
                    if (r < cnt) {
                        const uint8_t *src = mid_nib + size_t(off0 + r) * K2 + k2_off;
                        cp16_cg(sA_nib + sw128_off(r, c4), src + (c4 << 4));
                        if (!partial_k) {
                            cp16_cg(sA_nib + sw128_off(r, c4 + 4), src + ((c4 + 4) << 4));
                        } else {
                            *reinterpret_cast<uint4 *>(sA_nib + sw128_off(r, c4 + 4)) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
                if constexpr (FullBK) {
                    if (sc_r0 < cnt) cp16_cg(sA_sc + (sc_r0 << 4), mid_sc + size_t(off0 + sc_r0) * K16 + k16_off);
                    if (sc_r1 < cnt) cp16_cg(sA_sc + (sc_r1 << 4), mid_sc + size_t(off0 + sc_r1) * K16 + k16_off);
                } else {
                    if (sc_r0 < cnt) {
                        const uint8_t *src_s = mid_sc + size_t(off0 + sc_r0) * K16 + k16_off;
                        uint64_t *dst_s = reinterpret_cast<uint64_t *>(sA_sc + (sc_r0 << 4));
                        dst_s[0] = *reinterpret_cast<const uint64_t *>(src_s);
                        dst_s[1] = partial_k ? 0ull : *reinterpret_cast<const uint64_t *>(src_s + 8);
                    }
                    if (sc_r1 < cnt) {
                        const uint8_t *src_s = mid_sc + size_t(off0 + sc_r1) * K16 + k16_off;
                        uint64_t *dst_s = reinterpret_cast<uint64_t *>(sA_sc + (sc_r1 << 4));
                        dst_s[0] = *reinterpret_cast<const uint64_t *>(src_s);
                        dst_s[1] = partial_k ? 0ull : *reinterpret_cast<const uint64_t *>(src_s + 8);
                    }
                }
                cp_arrive(full + st);
            }
        }
        return;
    }

    // Consumer warps (warps 4..15): 3 M-warps (64 jobs = 4 x m16) x 4 N-warps (32 cols = 4 x n8)
    const int cw       = warp - kProdWarps;
    const int m_warp   = cw >> 2; // 0..2
    const int n_warp   = cw & 3;  // 0..3
    const int m_base   = m_warp * 64;
    const int n0       = n_warp * 32;
    const int group_id = lane >> 2;
    const int tig      = lane & 3;
    const int a_ld_sub = lane & 15;
    const int a_ld_c   = lane >> 4;
    const int b_ld_sub = lane & 7;
    const int b_ld_c   = (lane >> 3) & 1;
    float *epi = epi_all + cw * L::kEpiWarpFlt;

    int step = 0;
    for (int task = int(blockIdx.x); task < total_tasks; task += int(gridDim.x)) {
        const int ti = task / row_tiles;
        const int rb = task % row_tiles;
        const DualTile tile = tiles[ti];
        if (tile.count <= 0) break;
        const int loc = __ldg(dual_map + tile.expert);
        if (loc < 0 || loc >= cap_l) continue;

        const int col0 = rb << 7;
        const int cnt  = tile.count;
        const int off0 = tile.offset;

        float acc[4][4][4] = {};

        for (int ks = 0; ks < k_steps; ++ks, ++step) {
            const int st = step & 1;
            mbar_wait(full + st, (step >> 1) & 1);

            if (m_base < cnt) {
                const uint8_t *base   = smem + st * L::kStageBytes;
                const uint8_t *sA_nib = base;
                const uint32_t *sA_sc = reinterpret_cast<const uint32_t *>(sA_nib + L::kANibBytes);
                const uint8_t *sB_n   = base + L::kANibBytes + L::kAScBytes;
                const uint32_t *sB_s  = reinterpret_cast<const uint32_t *>(sB_n + L::kBNibBytes);

                #pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    const int c_base = hh << 1;
                    uint32_t a0[4], a1[4], a2[4], a3[4], sfa[4];
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        const int m0 = m_base + mi * 16;
                        const int ar = m0 + a_ld_sub;
                        ldsm_x4(a0[mi], a1[mi], a2[mi], a3[mi],
                                smem_u32(sA_nib + sw128_off(ar, c_base + a_ld_c)));
                        const int r_lo = m0 + group_id;
                        const int r_hi = m0 + group_id + 8;
                        sfa[mi] = (tig == 0) ? ((r_lo < cnt) ? sA_sc[r_lo * 4 + hh] : 0u)
                                : (tig == 1) ? ((r_hi < cnt) ? sA_sc[r_hi * 4 + hh] : 0u) : 0u;
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int br = n0 + nt * 8 + b_ld_sub;
                        uint32_t b0, b1;
                        ldsm_x2(b0, b1, smem_u32(sB_n + sw128_off(br, c_base + b_ld_c)));
                        const int ncol = n0 + nt * 8 + group_id;
                        const uint32_t sfb = (tig == 0) ? sB_s[ncol * 4 + hh] : 0u;
                        #pragma unroll
                        for (int mi = 0; mi < 4; ++mi) {
                            mma_nvfp4(acc[mi][nt], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sfa[mi], sfb);
                        }
                    }
                }
            }
            fence_async_reads();
            __syncwarp();
            if (lane == 0) mbar_arrive(empty + st);
        }

        if (m_base >= cnt) continue;

        // 128-byte cache-line coalesced warp epilogue: 8 consecutive lanes emit 32 contiguous floats
        // (128 B = 1 full L2 sector) per token via red.relaxed.gpu.global.add.v4.f32!
        const float dsc2 = __ldg(down_sc2 + tile.expert);
        const int e_row  = lane >> 3;       // 0..3 (4 rows emitted in parallel)
        const int e_col4 = (lane & 7) << 2; // 0, 4, 8, ..., 28 (32 contiguous floats)
        const int g_col  = col0 + n0 + e_col4;

        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int m0 = m_base + mi * 16;
            if (m0 >= cnt) break;
            const int r_lo = m0 + group_id;
            const int r_hi = m0 + group_id + 8;
            const int j_lo = (r_lo < cnt) ? __ldg(sorted_jobs + off0 + r_lo) : -1;
            const int j_hi = (r_hi < cnt) ? __ldg(sorted_jobs + off0 + r_hi) : -1;
            const float w_lo = (j_lo >= 0) ? (dsc2 * __ldg(route_weights + j_lo)) : 0.0f;
            const float w_hi = (j_hi >= 0) ? (dsc2 * __ldg(route_weights + j_hi)) : 0.0f;

            // Emit 16 rows in 4 batches of 4 rows: [0..3], [4..7], [8..11], [12..15]
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const bool use_hi = (sub >= 2);
                const int g_lo = (sub & 1) * 4;
                if (group_id >= g_lo && group_id < g_lo + 4) {
                    const int lr = group_id - g_lo;
                    const float w = use_hi ? w_hi : w_lo;
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float v0 = (use_hi ? acc[mi][nt][2] : acc[mi][nt][0]) * w;
                        const float v1 = (use_hi ? acc[mi][nt][3] : acc[mi][nt][1]) * w;
                        *reinterpret_cast<float2 *>(epi + lr * L::kEpiStride + nt * 8 + tig * 2) = make_float2(v0, v1);
                    }
                }
                __syncwarp();
                const int rr = m0 + sub * 4 + e_row;
                if (rr < cnt) {
                    const int tok = __ldg(sorted_jobs + off0 + rr) / top;
                    const float4 v = *reinterpret_cast<const float4 *>(epi + e_row * L::kEpiStride + e_col4);
                    if constexpr (OutBF16) {
                        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
                        const unsigned u0 = *reinterpret_cast<const unsigned *>(&b0);
                        const unsigned u1 = *reinterpret_cast<const unsigned *>(&b1);
                        __nv_bfloat16 *dst = static_cast<__nv_bfloat16 *>(output) + size_t(tok) * N + g_col;
                        asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst), "r"(u0) : "memory");
                        asm volatile("red.relaxed.gpu.global.add.noftz.bf16x2 [%0], %1;" :: "l"(dst + 2), "r"(u1) : "memory");
                    } else {
                        float *dst = static_cast<float *>(output) + size_t(tok) * N + g_col;
                        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                    }
                }
                __syncwarp();
            }
        }
    }
#endif
}

inline bool launch_gate_up(LayerTmaCache &cache,
                           const char *gate_gpu, const char *up_gpu,
                           const float *gate_sc2, const float *up_sc2,
                           int K, int N, size_t expert_bytes, int cap_l, int max_tiles, int top,
                           const int *dual_map,
                           const uint8_t *x_nib, const uint8_t *x_sc, const float *x_sc2,
                           const DualTile *tiles, const int *sorted_jobs,
                           uint8_t *mid_nib, uint8_t *mid_sc,
                           cudaStream_t stream) {
    if (!ensure_layer_maps(cache, gate_gpu, up_gpu, cache.down_ptr, cap_l, K, N, expert_bytes, cache.dn_eb, true))
        return false;
    static std::atomic<int> smem_set[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    if (smem_set[dev].load(std::memory_order_acquire) == 0) {
        const bool ok = cudaFuncSetAttribute(nvfp4_tma_gate_up_kernel,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             GuLayout::kSmemBytes) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            smem_set[dev].store(-1, std::memory_order_release);
            return false;
        }
        smem_set[dev].store(1, std::memory_order_release);
    }
    if (smem_set[dev].load(std::memory_order_acquire) < 0) return false;
    const int sms = sm120_sm_count();
    const int total_tasks = max_tiles * (N >> 6);
    const int grid = total_tasks < sms ? total_tasks : sms;
    if (grid <= 0) return true;
    nvfp4_tma_gate_up_kernel<<<grid, GuLayout::kThreads, GuLayout::kSmemBytes, stream>>>(
        cache.gu, gate_sc2, up_sc2, K, N, cap_l, max_tiles, top,
        dual_map, x_nib, x_sc, x_sc2, tiles, sorted_jobs, mid_nib, mid_sc);
    return cudaPeekAtLastError() == cudaSuccess;
}

inline bool launch_down(LayerTmaCache &cache,
                        const char *down_gpu, const float *down_sc2,
                        int K, int N, size_t expert_bytes, int cap_l, int max_tiles, int top,
                        const int *dual_map,
                        const uint8_t *mid_nib, const uint8_t *mid_sc,
                        const DualTile *tiles, const int *sorted_jobs,
                        const float *route_weights, void *output,
                        cudaStream_t stream, bool out_bf16 = false) {
    if (!ensure_layer_maps(cache, cache.gate_ptr, cache.up_ptr, down_gpu, cap_l, N, K, cache.gu_eb, expert_bytes, false))
        return false;
    const bool full_bk = cache.dn_sc_tma;
    static std::atomic<int> smem_set[4][16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    const int idx = (out_bf16 ? 2 : 0) + (full_bk ? 0 : 1);
    if (smem_set[idx][dev].load(std::memory_order_acquire) == 0) {
        cudaError_t err = cudaSuccess;
        if (out_bf16 && full_bk)       err = cudaFuncSetAttribute(nvfp4_tma_down_kernel<true, true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, DnLayout::kSmemBytes);
        else if (out_bf16 && !full_bk) err = cudaFuncSetAttribute(nvfp4_tma_down_kernel<true, false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, DnLayout::kSmemBytes);
        else if (!out_bf16 && full_bk) err = cudaFuncSetAttribute(nvfp4_tma_down_kernel<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, DnLayout::kSmemBytes);
        else                           err = cudaFuncSetAttribute(nvfp4_tma_down_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, DnLayout::kSmemBytes);
        if (err != cudaSuccess) {
            cudaGetLastError();
            smem_set[idx][dev].store(-1, std::memory_order_release);
            return false;
        }
        smem_set[idx][dev].store(1, std::memory_order_release);
    }
    if (smem_set[idx][dev].load(std::memory_order_acquire) < 0) return false;
    const int sms = sm120_sm_count();
    const int total_tasks = max_tiles * (N >> 7);
    const int grid = total_tasks < sms ? total_tasks : sms;
    if (grid <= 0) return true;
    const uint8_t *down_sc_base = reinterpret_cast<const uint8_t *>(down_gpu) + size_t(N) * size_t(K >> 1);
    if (out_bf16 && full_bk) {
        nvfp4_tma_down_kernel<true, true><<<grid, DnLayout::kThreads, DnLayout::kSmemBytes, stream>>>(
            cache.dn, down_sc_base, expert_bytes, down_sc2, K, N, cap_l, max_tiles, top,
            dual_map, mid_nib, mid_sc, tiles, sorted_jobs, route_weights, output);
    } else if (out_bf16 && !full_bk) {
        nvfp4_tma_down_kernel<true, false><<<grid, DnLayout::kThreads, DnLayout::kSmemBytes, stream>>>(
            cache.dn, down_sc_base, expert_bytes, down_sc2, K, N, cap_l, max_tiles, top,
            dual_map, mid_nib, mid_sc, tiles, sorted_jobs, route_weights, output);
    } else if (!out_bf16 && full_bk) {
        nvfp4_tma_down_kernel<false, true><<<grid, DnLayout::kThreads, DnLayout::kSmemBytes, stream>>>(
            cache.dn, down_sc_base, expert_bytes, down_sc2, K, N, cap_l, max_tiles, top,
            dual_map, mid_nib, mid_sc, tiles, sorted_jobs, route_weights, output);
    } else {
        nvfp4_tma_down_kernel<false, false><<<grid, DnLayout::kThreads, DnLayout::kSmemBytes, stream>>>(
            cache.dn, down_sc_base, expert_bytes, down_sc2, K, N, cap_l, max_tiles, top,
            dual_map, mid_nib, mid_sc, tiles, sorted_jobs, route_weights, output);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}

} // namespace qwenedge::native::nvfp4_tma
