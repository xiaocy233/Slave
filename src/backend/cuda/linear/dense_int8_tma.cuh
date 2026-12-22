#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>

namespace qwenedge::native::i8_tma {

constexpr int BK = 128;

struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "TmaDesc size mismatch");

struct Args {
    TmaDesc tm_a;
    TmaDesc tm_w;
    const float *a_scale;
    const float *w_scale;
    void *dst;
    int M, N, tok_tiles, row_tiles, k_tiles;
    int tiles, group;
    int wide, persist;
};

__device__ __forceinline__ float i8_val(int acc, float sa, float sw) {
    return __fmul_rn(__fmul_rn(float(acc), sa), sw);
}

__device__ __forceinline__ void quad_transpose(unsigned (&w)[4], int q) {
#pragma unroll
    for (int x = 2; x >= 1; x >>= 1) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            if (a & x) continue;
            const bool hi = (q & x) != 0;
            const unsigned got = __shfl_xor_sync(0xffffffffu, hi ? w[a] : w[a | x], x);
            if (hi) w[a] = got;
            else w[a | x] = got;
        }
    }
}

template <int BT_, int BR_, int WT_, int WR_, int ST_, bool WS_ = true>
struct Cfg {
    static constexpr int BT = BT_, BR = BR_, WT = WT_, WR = WR_, ST = ST_;
    static constexpr bool WS = WS_;
    static constexpr int NT = WT * WR * 32 + (WS ? 32 : 0);
    static constexpr int WTOK = BT / WT, WROW = BR / WR;
    static constexpr int MT = WTOK / 16, MR = WROW / 8;
    static constexpr int ACT = ST * BT * BK, WGT = ST * BR * BK;
    static constexpr int SCALES = (BT + BR) * 4;
    static constexpr int SMEM = ACT + WGT + (2 * ST + 1) * 8 + SCALES;
    static_assert(WTOK % 16 == 0 && WROW % 8 == 0 && BR <= 256 && BT <= 256 && SMEM <= 99 * 1024);
};

// Big uses 8 warps (256 threads, WS=false) -> 255 regs/thread on SM120 (0 stack spills with full double-buffered frags!)
using Big   = Cfg<128, 256, 2, 4, 2, false>;
using Mid   = Cfg<128, 128, 4, 2, 2, true>;
using Small = Cfg<64,  128, 2, 4, 3, true>;
using Tiny  = Cfg<32,  128, 1, 4, 3, true>;

__device__ __forceinline__ unsigned su(const void *p) { return unsigned(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ int sw(int row, int byte) { return row * BK + (byte ^ ((row & 7) << 4)); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void ldsm4(unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mb_init(unsigned long long *b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long *b, unsigned phase) {
    asm volatile("{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra w_%=;\ne_%=:\n}\n"
                 :: "r"(su(b)), "r"(phase), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long *b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su(b)) : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long *b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tma2d(void *dst, const TmaDesc *map, int k, int row, unsigned long long *bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(su(dst)), "l"(map), "r"(k), "r"(row), "r"(su(bar)) : "memory");
}
__device__ __forceinline__ void cp_async4(void *dst, const void *src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(su(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_arrive(unsigned long long *b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(su(b)) : "memory");
}
template <class C>
__device__ __forceinline__ void consumers_sync() {
    asm volatile("bar.sync 1, %0;" :: "n"(C::NT - 32) : "memory");
}
#endif

template <class C, bool StoreF16>
__global__ void __launch_bounds__(C::NT, 1) gemm_tma_kernel(const __grid_constant__ Args p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char *act = raw;
    unsigned char *wt  = raw + C::ACT;
    unsigned long long *full   = reinterpret_cast<unsigned long long *>(raw + C::ACT + C::WGT);
    unsigned long long *empty  = full + C::ST;
    unsigned long long *landed = empty + C::ST;
    float *sc_tok = reinterpret_cast<float *>(landed + 1);
    float *sc_row = sc_tok + C::BT;

    auto tile_coords = [&](int tile, int &row0, int &tok0) {
        const int first = tile / (p.group * p.row_tiles) * p.group;
        const int gsz = min(p.group, p.tok_tiles - first);
        const int in  = tile - first * p.row_tiles;
        row0 = (in / gsz) * C::BR;
        tok0 = (first + in % gsz) * C::BT;
    };

    constexpr int kConsThreads = C::WS ? (C::NT - 32) : C::NT;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int s = 0; s < C::ST; ++s) {
            mb_init(full + s, 1);
            if constexpr (C::WS) mb_init(empty + s, C::WT * C::WR);
        }
        mb_init(landed, kConsThreads);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    if constexpr (C::WS) {
        if (threadIdx.x < 32) {
            if (threadIdx.x == 0) {
                int n = 0;
                const int step = p.persist ? int(gridDim.x) : p.tiles;
                for (int b = int(blockIdx.x); b < p.tiles; b += step) {
                    int row0, tok0;
                    tile_coords(b, row0, tok0);
                    for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
                        const int st = n % C::ST;
                        mb_wait(empty + st, 1u ^ ((n / C::ST) & 1u));
                        mb_expect(full + st, (C::BT + C::BR) * BK);
                        tma2d(act + st * C::BT * BK, &p.tm_a, kt * BK, tok0, full + st);
                        tma2d(wt  + st * C::BR * BK, &p.tm_w, kt * BK, row0, full + st);
                    }
                }
            }
            return;
        }
    }

    const int tid  = C::WS ? (int(threadIdx.x) - 32) : int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wtk  = warp / C::WR;
    const int wrw  = warp % C::WR;
    const int am = lane >> 3, a_row = (lane & 7) + ((am & 1) << 3), a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((lane >> 4) << 3), b_col = ((lane >> 3) & 1) * 16;
    static_assert(C::MR % 2 == 0);

    int n = 0;
    int issue_n = 0;
    unsigned landed_phase = 0;
    const int step = p.persist ? int(gridDim.x) : p.tiles;
    const int copy_kt = p.k_tiles > C::ST ? C::ST : 0;

    for (int b = int(blockIdx.x); b < p.tiles; b += step) {
        int row0, tok0;
        tile_coords(b, row0, tok0);
        if constexpr (C::WS) {
            if (copy_kt == 0) consumers_sync<C>();
        } else {
            if (b != int(blockIdx.x)) __syncthreads();
            if (tid == 0 && p.k_tiles > 0) {
                const int st0 = issue_n % C::ST;
                mb_expect(full + st0, (C::BT + C::BR) * BK);
                tma2d(act + st0 * C::BT * BK, &p.tm_a, 0, tok0, full + st0);
                tma2d(wt  + st0 * C::BR * BK, &p.tm_w, 0, row0, full + st0);
            }
            if (p.k_tiles > 0) ++issue_n;
            for (int i = tid; i < C::BT + C::BR; i += kConsThreads) {
                if (i < C::BT) {
                    if (tok0 + i < p.M) cp_async4(sc_tok + i, p.a_scale + tok0 + i);
                } else if (row0 + i - C::BT < p.N) {
                    cp_async4(sc_row + (i - C::BT), p.w_scale + row0 + i - C::BT);
                }
            }
            cp_async_arrive(landed);
        }

        int acc[C::MT][C::MR][4] = {};
        for (int kt = 0; kt < p.k_tiles; ++kt, ++n) {
            const int st = n % C::ST;
            if constexpr (!C::WS) {
                if (kt + 1 < p.k_tiles) {
                    if (tid == 0) {
                        const int st_nxt = issue_n % C::ST;
                        mb_expect(full + st_nxt, (C::BT + C::BR) * BK);
                        tma2d(act + st_nxt * C::BT * BK, &p.tm_a, (kt + 1) * BK, tok0, full + st_nxt);
                        tma2d(wt  + st_nxt * C::BR * BK, &p.tm_w, (kt + 1) * BK, row0, full + st_nxt);
                    }
                    ++issue_n;
                }
            }
            mb_wait(full + st, (n / C::ST) & 1u);
            if constexpr (C::WS) {
                if (kt == copy_kt) {
                    for (int i = tid; i < C::BT + C::BR; i += kConsThreads) {
                        if (i < C::BT) {
                            if (tok0 + i < p.M) cp_async4(sc_tok + i, p.a_scale + tok0 + i);
                        } else if (row0 + i - C::BT < p.N) {
                            cp_async4(sc_row + (i - C::BT), p.w_scale + row0 + i - C::BT);
                        }
                    }
                    cp_async_arrive(landed);
                }
            }

            const unsigned char *as = act + st * C::BT * BK;
            const unsigned char *ws = wt  + st * C::BR * BK;
            unsigned af[2][C::MT][4], bf[2][C::MR][2];
            auto load = [&](int ks, unsigned (&a)[C::MT][4], unsigned (&bb)[C::MR][2]) {
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
                    ldsm4(a[mt][0], a[mt][1], a[mt][2], a[mt][3], su(as + sw(wtk * C::WTOK + mt * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                for (int mr = 0; mr < C::MR; mr += 2)
                    ldsm4(bb[mr][0], bb[mr][1], bb[mr + 1][0], bb[mr + 1][1], su(ws + sw(wrw * C::WROW + mr * 8 + b_row, ks * 32 + b_col)));
            };
            load(0, af[0], bf[0]);
#pragma unroll
            for (int ks = 0; ks < BK / 32; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < BK / 32) load(ks + 1, af[slot ^ 1], bf[slot ^ 1]);
#pragma unroll
                for (int mt = 0; mt < C::MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < C::MR; ++mr)
                        mma_s8(acc[mt][mr], af[slot][mt][0], af[slot][mt][1], af[slot][mt][2], af[slot][mt][3],
                               bf[slot][mr][0], bf[slot][mr][1]);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            if constexpr (C::WS) {
                __syncwarp();
                if (lane == 0) mb_arrive(empty + st);
            } else {
                __syncthreads();
            }
        }

        mb_wait(landed, landed_phase);
        landed_phase ^= 1u;

        const int g = lane >> 2, q = lane & 3, c2 = 2 * q;
#pragma unroll
        for (int mt = 0; mt < C::MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tk = tok0 + wtk * C::WTOK + mt * 16 + g + h * 8;
                if (p.wide) {
                    const float sa = tk < p.M ? sc_tok[wtk * C::WTOK + mt * 16 + g + h * 8] : 0.0f;
                    const int rw = row0 + wrw * C::WROW;
                    auto eval_mr = [&](int mr) -> float2 {
                        const float2 swv = (rw + mr * 8 + c2 + 1 < p.N)
                                               ? *reinterpret_cast<const float2 *>(sc_row + wrw * C::WROW + mr * 8 + c2)
                                               : make_float2(0.0f, 0.0f);
                        return make_float2(i8_val(acc[mt][mr][2 * h], sa, swv.x),
                                           i8_val(acc[mt][mr][2 * h + 1], sa, swv.y));
                    };
                    static_assert(C::MR % 4 == 0);
                    if constexpr (StoreF16) {
#pragma unroll
                        for (int j = 0; j < C::MR; j += 4) {
                            unsigned w[4];
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float2 vi = eval_mr(j + i);
                                const __half2 hb = __floats2half2_rn(vi.x, vi.y);
                                w[i] = *reinterpret_cast<const unsigned *>(&hb);
                            }
                            quad_transpose(w, q);
                            const int r = rw + (j + q) * 8;
                            if (tk >= p.M || r >= p.N) continue;
                            *reinterpret_cast<uint4 *>(static_cast<__half *>(p.dst) + int64_t(tk) * p.N + r) =
                                make_uint4(w[0], w[1], w[2], w[3]);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < C::MR; j += 2) {
                            const bool odd = (q & 1) != 0;
                            const float2 v0 = eval_mr(j), v1 = eval_mr(j + 1), send = odd ? v0 : v1;
                            const float2 got = make_float2(
                                __shfl_xor_sync(0xffffffffu, send.x, 1),
                                __shfl_xor_sync(0xffffffffu, send.y, 1));
                            const float4 o = odd ? make_float4(got.x, got.y, v1.x, v1.y)
                                                 : make_float4(v0.x, v0.y, got.x, got.y);
                            const int r = rw + (j + odd) * 8 + 4 * (q >> 1);
                            if (tk >= p.M || r >= p.N) continue;
                            *reinterpret_cast<float4 *>(static_cast<float *>(p.dst) + int64_t(tk) * p.N + r) = o;
                        }
                    }
                    continue;
                }
                if (tk >= p.M) continue;
                const float sa = sc_tok[wtk * C::WTOK + mt * 16 + g + h * 8];
#pragma unroll
                for (int mr = 0; mr < C::MR; ++mr) {
                    const int r = row0 + wrw * C::WROW + mr * 8 + c2;
                    if (r + 1 >= p.N) continue;
                    const float2 swv = *reinterpret_cast<const float2 *>(sc_row + wrw * C::WROW + mr * 8 + c2);
                    const float2 val = make_float2(i8_val(acc[mt][mr][2 * h], sa, swv.x),
                                                   i8_val(acc[mt][mr][2 * h + 1], sa, swv.y));
                    if constexpr (StoreF16) {
                        *reinterpret_cast<__half2 *>(static_cast<__half *>(p.dst) + int64_t(tk) * p.N + r) =
                            __floats2half2_rn(val.x, val.y);
                    } else {
                        *reinterpret_cast<float2 *>(static_cast<float *>(p.dst) + int64_t(tk) * p.N + r) = val;
                    }
                }
            }
        }
    }
#else
    (void)p;
#endif
}

using EncodeFn = CUresult (*)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *,
                              const cuuint64_t *, const cuuint64_t *, const cuuint32_t *, const cuuint32_t *,
                              CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion,
                              CUtensorMapFloatOOBfill);

inline EncodeFn encode_fn() {
    static const EncodeFn f = []() -> EncodeFn {
        void *fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

struct DevCaps {
    int sm_major = 0;
    int sm_count = 1;
    int l2_bytes = 0;
    int max_smem = 0;
};

inline DevCaps get_dev_caps() {
    static const DevCaps caps = [] {
        DevCaps c{};
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&c.sm_major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&c.sm_count, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&c.l2_bytes, cudaDevAttrL2CacheSize, dev);
        cudaDeviceGetAttribute(&c.max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (c.sm_count <= 0) c.sm_count = 1;
        return c;
    }();
    return caps;
}

inline bool encode_tmap(TmaDesc *out, const void *base, int64_t rows, int64_t cols, int box_rows) {
    const EncodeFn f = encode_fn();
    if (!f) return false;
    CUtensorMap m{};
    const cuuint64_t dim[2] = {cuuint64_t(cols), cuuint64_t(rows)};
    const cuuint64_t str[1] = {cuuint64_t(cols)};
    const cuuint32_t box[2] = {cuuint32_t(BK), cuuint32_t(box_rows)};
    const cuuint32_t es[2]  = {1, 1};
    if (f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void *>(base), dim, str, box, es,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return false;
    }
    std::memcpy(out, &m, sizeof m);
    return true;
}

template <class C, bool StoreF16>
inline bool launch_cfg(const int8_t *w_i8, const float *w_sc,
                       const int8_t *x_i8, const float *x_sc,
                       void *dst, int M, int N, int K,
                       bool persist, cudaStream_t stream) {
    static std::atomic<int> smem_ok{0};
    int st = smem_ok.load(std::memory_order_acquire);
    if (st == 0) {
        const bool ok = (cudaFuncSetAttribute(gemm_tma_kernel<C, StoreF16>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) == cudaSuccess);
        if (!ok) cudaGetLastError();
        smem_ok.store(ok ? 1 : -1, std::memory_order_release);
        st = ok ? 1 : -1;
    }
    if (st < 0) return false;

    Args p{};
    if (!encode_tmap(&p.tm_a, x_i8, M, K, C::BT)) return false;
    if (!encode_tmap(&p.tm_w, w_i8, N, K, C::BR)) return false;
    p.a_scale   = x_sc;
    p.w_scale   = w_sc;
    p.dst       = dst;
    p.M         = M;
    p.N         = N;
    p.tok_tiles = (M + C::BT - 1) / C::BT;
    p.row_tiles = (N + C::BR - 1) / C::BR;
    p.k_tiles   = K / BK;
    p.tiles     = p.tok_tiles * p.row_tiles;
    const auto caps = get_dev_caps();
    p.group     = (caps.l2_bytes >= (64 << 20)) ? std::min(4, p.tok_tiles) : p.tok_tiles;
    const int esz = StoreF16 ? 2 : 4;
    p.wide      = (((uintptr_t(dst) & 15) == 0) && ((int64_t(N) * esz) % 16 == 0)) ? 1 : 0;
    p.persist   = persist ? 1 : 0;

    const unsigned grid = unsigned(persist ? std::min(p.tiles, caps.sm_count) : p.tiles);
    gemm_tma_kernel<C, StoreF16><<<grid, C::NT, C::SMEM, stream>>>(p);
    return true;
}

template <bool StoreF16>
inline bool try_launch(const int8_t *w_i8, const float *w_sc,
                       const int8_t *x_i8, const float *x_sc,
                       void *dst, int M, int N, int K, cudaStream_t stream) {
    const auto caps = get_dev_caps();
    if (caps.sm_major < 9 || !encode_fn()) return false;
    if (M < 16 || (K % BK) != 0 || (N & 1) != 0) return false;
    if ((uintptr_t(w_i8) & 15) != 0 || (uintptr_t(x_i8) & 15) != 0 || (uintptr_t(dst) & 7) != 0) return false;

    if (M <= 32)  return launch_cfg<Tiny,  StoreF16>(w_i8, w_sc, x_i8, x_sc, dst, M, N, K, false, stream);
    if (M < 128)  return launch_cfg<Small, StoreF16>(w_i8, w_sc, x_i8, x_sc, dst, M, N, K, false, stream);

    const int64_t sms = caps.sm_count;
    const auto waves = [&](int64_t ctas) { return (ctas + sms - 1) / sms; };
    const int64_t t_big = int64_t((N + Big::BR - 1) / Big::BR) * int64_t((M + Big::BT - 1) / Big::BT);
    const int64_t t_mid = int64_t((N + Mid::BR - 1) / Mid::BR) * int64_t((M + Mid::BT - 1) / Mid::BT);
    const bool use_big = (caps.max_smem >= Big::SMEM) &&
                         (double(waves(t_big)) <= 0.77 * double(waves(t_mid)));
    if (use_big && launch_cfg<Big, StoreF16>(w_i8, w_sc, x_i8, x_sc, dst, M, N, K, t_big > sms, stream))
        return true;
    return launch_cfg<Mid, StoreF16>(w_i8, w_sc, x_i8, x_sc, dst, M, N, K, false, stream);
}

} // namespace qwenedge::native::i8_tma
