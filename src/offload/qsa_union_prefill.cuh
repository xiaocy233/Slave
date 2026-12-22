#pragma once

#include "qsa_nvfp4.cuh"

// Query-tile block-union sparse GQA prefill (head_dim = 256) with split-D fallback.
// Adapted from Basalt / NInfer (Apache-2.0, see cmake/LICENSE.basalt.txt):
//   - 8 adjacent queries share one CTA per (KV head, 8-head group), walking the union of
//     their selected 4-cell blocks once with per-cell/query membership bitmasks.
//   - Supports Fmt == 0 (F16), Fmt == 1 (Q8: 272 B/head), Fmt == 2 (K8V4: 272 B K / 160 B V),
//     arbitrary GQA (8 for 35B, 12 for Flash-Next via 8-head groups), dense causal (sel_ids == nullptr),
//     and optional fused sigmoid query-gating in the epilogue.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <mutex>

namespace qwenedge::native::qsa_union {

constexpr int UQ        = 8;
constexpr int UHEADS    = 8;
constexpr int UWIN      = 32768;
constexpr int UWORDS    = UWIN / 32;
constexpr int UCAP      = 2048;
constexpr int ULIMIT    = 2048;
constexpr int UFALLBACK = -1;

struct UnionBlock {
    int id;
    unsigned membership; // bit 8 * (cell % 4) + query
};

struct UnionTile {
    int count;
    unsigned live;
    UnionBlock blocks[UCAP];
};

__device__ __forceinline__ int swz(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ unsigned saddr(const void *p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void cp16(void *dst, const void *src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(saddr(dst)), "l"(src));
#else
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
#endif
}
__device__ __forceinline__ void cp8(void *dst, const void *src) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(saddr(dst)), "l"(src));
#else
    *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(src);
#endif
}
__device__ __forceinline__ void cp_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void cp_wait0() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}
__device__ __forceinline__ void cp_wait1() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
__device__ __forceinline__ void cp16_zfill(void *dst, const void *src, bool valid) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(saddr(dst)), "l"(src), "r"(valid ? 16 : 0));
#else
    *reinterpret_cast<uint4 *>(dst) = valid ? *reinterpret_cast<const uint4 *>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cp8_zfill(void *dst, const void *src, bool valid) {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(saddr(dst)), "l"(src), "r"(valid ? 8 : 0));
#else
    *reinterpret_cast<uint2 *>(dst) = valid ? *reinterpret_cast<const uint2 *>(src) : make_uint2(0, 0);
#endif
}

__device__ __forceinline__ void ldsm_x2(unsigned &a, unsigned &b, unsigned addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr));
#endif
}
__device__ __forceinline__ void ldsm_x4(unsigned *r, unsigned addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#endif
}
__device__ __forceinline__ void ldsm_x4_t(unsigned *r, unsigned addr) {
#if __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#endif
}
__device__ __forceinline__ void mma_f16(float *c, const unsigned *a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned *>(&h);
}
__device__ __forceinline__ float sigmoid_f32(float v) {
    return 1.0f / (1.0f + expf(-v));
}

// Fast exact INT8->FP16 dequant for 8 signed int8 values with shared __half scale.
__device__ __forceinline__ uint4 dequant_i8_x8(uint2 packed, uint16_t sc_bits) {
    const __half sc  = __ushort_as_half(sc_bits);
    const __half2 sc2 = __halves2half2(sc, sc);
    constexpr unsigned kBias = 0x64806480u;
    const __half2 bias = *reinterpret_cast<const __half2 *>(&kBias);
    unsigned out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
        const __half2 codes = __hsub2(*reinterpret_cast<const __half2 *>(&b), bias);
        const __half2 v = __hmul2(codes, sc2);
        out[j] = *reinterpret_cast<const unsigned *>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// Fast exact asymmetric U4->FP16 dequant for 8 nibbles (4 bytes) with __half2(scale, min).
__device__ __forceinline__ uint4 dequant_u4_x8(uint32_t w, uint32_t sm_bits) {
    const __half2 sm  = *reinterpret_cast<const __half2 *>(&sm_bits);
    const __half sc   = __low2half(sm);
    const __half mn   = __high2half(sm);
    const __half2 sc2 = __halves2half2(sc, sc);
    const __half2 mn2 = __halves2half2(mn, mn);
    constexpr unsigned kBias = 0x64006400u;
    const __half2 bias = *reinterpret_cast<const __half2 *>(&kBias);
    const unsigned raw[4] = {
        kBias | (w & 0x0fu)         | ((w & 0xf0u) << 12),
        kBias | ((w >> 8) & 0x0fu)  | ((w & 0xf000u) << 4),
        kBias | ((w >> 16) & 0x0fu) | ((w >> 4) & 0x000f0000u),
        kBias | ((w >> 24) & 0x0fu) | ((w >> 12) & 0x000f0000u),
    };
    unsigned out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const __half2 nib = __hsub2(*reinterpret_cast<const __half2 *>(&raw[j]), bias);
        const __half2 v   = __hfma2(nib, sc2, mn2);
        out[j] = *reinterpret_cast<const unsigned *>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// Build ascending 4-cell block union with per-(cell%4, query) membership bitmasks.
// Supports both sparse sel_ids (with optional -1 padding) and dense causal (sel_ids == nullptr).
__global__ void __launch_bounds__(256)
qsa_union_build_kernel(const int32_t *__restrict__ sel_ids,
                       const int32_t *__restrict__ positions,
                       int n_q, int n_sel,
                       UnionTile *__restrict__ tiles,
                       int ulimit = ULIMIT) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];
    const int t = int(threadIdx.x), lane = t & 31, w = t >> 5;
    const int q = int(blockIdx.x) * UQ + w;
    UnionTile &tile = tiles[blockIdx.x];

    if (sel_ids == nullptr) {
        // Dense causal fast path: contiguous blocks 0..hi with exact causal membership.
        const int vis = (q < n_q) ? (__ldg(positions + q) + 1) : 0;
        if (lane == 0) wmax[w] = vis;
        __syncthreads();
        int max_vis = 0;
        unsigned live_mask = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            max_vis = max(max_vis, wmax[i]);
            if (wmax[i] > 0) live_mask |= (1u << i);
        }
        const int n_blocks = (max_vis + 3) >> 2;
        if (n_blocks > ulimit) {
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live  = 0u;
            }
            return;
        }
        for (int r = t; r < n_blocks; r += 256) {
            unsigned m = 0u;
            const int c0 = r * 4;
#pragma unroll
            for (int qi = 0; qi < 8; ++qi) {
                const int vi = wmax[qi];
                if (c0     < vi) m |= (1u << (0  + qi));
                if (c0 + 1 < vi) m |= (1u << (8  + qi));
                if (c0 + 2 < vi) m |= (1u << (16 + qi));
                if (c0 + 3 < vi) m |= (1u << (24 + qi));
            }
            tile.blocks[r] = UnionBlock{r, m};
        }
        if (t == 0) {
            tile.count = n_blocks;
            tile.live  = live_mask;
        }
        return;
    }

    const int32_t *my = (q < n_q) ? (sel_ids + size_t(q) * n_sel) : nullptr;
    int hi = -1;
    if (my != nullptr) {
        for (int i = lane; i < n_sel; i += 32) {
            const int cell = __ldg(my + i);
            if (cell >= 0) hi = max(hi, cell >> 2);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, off));
    }
    if (lane == 0) wmax[w] = hi;
    __syncthreads();
    int tile_hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) tile_hi = max(tile_hi, wmax[i]);

    int base = 0;
    for (int b0 = 0; b0 <= tile_hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((tile_hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();
        if (my != nullptr) {
            for (int i = lane; i < n_sel; i += 32) {
                const int cell = __ldg(my + i);
                if (cell >= 0) {
                    const int b = (cell >> 2) - b0;
                    if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
                }
            }
        }
        __syncthreads();

        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = (i < nw) ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();
        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += (i < w) ? wsum[i] : 0;
            total += wsum[i];
        }
        if (base + total > ulimit) {
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live  = 0u;
            }
            return;
        }
        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < UCAP) tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();
        if (my != nullptr) {
            for (int i = lane; i < n_sel; i += 32) {
                const int cell = __ldg(my + i);
                if (cell >= 0) {
                    const int b = (cell >> 2) - b0;
                    if (b >= 0 && b < UWIN) {
                        const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                        if (r < UCAP) atomicOr(&tile.blocks[r].membership, 1u << (8 * (cell & 3) + w));
                    }
                }
            }
        }
        base += total;
        __syncthreads();
    }

    if (t == 0) {
        unsigned m = 0u;
        for (int i = 0; i < 8; ++i)
            if (wmax[i] >= 0) m |= (1u << i);
        tile.count = min(base, UCAP);
        tile.live  = m;
    }
}

template <int Fmt>
struct UnionSmem {
    static constexpr int N = (Fmt == 0) ? 32 : 64;
    union {
        struct {
            alignas(16) uint16_t dec[(Fmt == 0) ? (2 * N * 256) : (N * 256)];
            union {
                struct {
                    alignas(16) uint8_t  codes[(Fmt == 1 || Fmt == 2) ? (N * 256) : 16];
                    alignas(16) uint16_t scales[(Fmt == 1 || Fmt == 2) ? (N * 8) : 8];
                } k;
                struct {
                    alignas(16) uint8_t  codes[(Fmt == 2) ? (N * 128) : 16];
                    alignas(16) uint32_t sm[(Fmt == 2) ? (N * 8) : 4];
                } v;
                struct {
                    alignas(16) uint8_t  codes[(Fmt == 3) ? (N * 128) : 16];
                    alignas(16) uint8_t  scales[(Fmt == 3) ? (N * 16) : 16];
                } nv4;
            } raw;
        } c;
        alignas(16) uint16_t queries[UQ * UHEADS * 256];
    };
    int rows[N];
    unsigned mask[N / 4];
};

static_assert(sizeof(UnionSmem<3>) <= 46080, "UnionSmem<3> exceeds 2 CTAs/SM");

template <int Fmt, bool Gate>
__global__ void __launch_bounds__(256, 1)
qsa_union_attn_kernel(const float *__restrict__ q,
                      const void *__restrict__ k_cache,
                      const void *__restrict__ v_cache,
                      const UnionTile *__restrict__ tiles,
                      float *__restrict__ out,
                      const float *__restrict__ gate_full,
                      int full_stride,
                      int n_q, int n_kv_heads, int gqa, int n_hg,
                      float scale) {
#if __CUDA_ARCH__ >= 800
    using S = UnionSmem<Fmt>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S &s = *reinterpret_cast<S *>(smem_raw);

    const int group   = int(gridDim.x) - 1 - int(blockIdx.x);
    const int head    = int(blockIdx.y) / n_hg;
    const int hg      = int(blockIdx.y) % n_hg;
    const int h_off   = hg * UHEADS;
    const int valid_h = min(UHEADS, gqa - h_off);
    const UnionTile &tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;

    const int t = int(threadIdx.x), lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qi = group * UQ + warp;
    const bool live = (qi < n_q) && (((tile.live >> warp) & 1u) != 0u);
    const int n_head = n_kv_heads * gqa;
    const int end = count * 4;

    // Load 8 queries x up to 8 heads into swizzled FP16 SMEM (with FWHT-256 for NVFP4), then into B registers.
    if constexpr (Fmt == 3) {
        const int qq = group * UQ + warp;
        const int d = lane * 8;
#pragma unroll
        for (int h = 0; h < UHEADS; ++h) {
            const int row = warp * UHEADS + h;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (qq < n_q && h < valid_h) {
                const size_t at = (size_t(qq) * n_head + head * gqa + h_off + h) * 256 + d;
                const float4 *qsrc = reinterpret_cast<const float4 *>(q + at);
                const float4 x = __ldg(qsrc), y = __ldg(qsrc + 1);
                float vr[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
                qsa_nvfp4::fwht256_cont8(vr, lane, 0.0625f);
                v = make_uint4(pack_h2(vr[0], vr[1]), pack_h2(vr[2], vr[3]),
                               pack_h2(vr[4], vr[5]), pack_h2(vr[6], vr[7]));
            }
            *reinterpret_cast<uint4 *>(s.queries + row * 256 + swz(row, d)) = v;
        }
    } else {
        for (int i = t; i < UQ * UHEADS * 32; i += 256) {
            const int row = i >> 5, d = (i & 31) << 3;
            const int qq = group * UQ + (row >> 3), h = row & 7;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (qq < n_q && h < valid_h) {
                const size_t at = (size_t(qq) * n_head + head * gqa + h_off + h) * 256 + d;
                const float4 *src = reinterpret_cast<const float4 *>(q + at);
                const float4 x = __ldg(src), y = __ldg(src + 1);
                v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
            }
            *reinterpret_cast<uint4 *>(s.queries + row * 256 + swz(row, d)) = v;
        }
    }
    __syncthreads();
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = warp * 8 + (lane & 7), d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    const uint8_t  *kb = static_cast<const uint8_t *>(k_cache);
    const uint8_t  *vb = static_cast<const uint8_t *>(v_cache);
    const uint16_t *kh = static_cast<const uint16_t *>(k_cache);
    const uint16_t *vh = static_cast<const uint16_t *>(v_cache);

    struct Rows {
        unsigned m;
        int cell[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        if (t < N / 4) {
            const int e = (start >> 2) + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id  = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu))
                    f.cell[r] = id * 4 + r;
            }
        }
        return f;
    };
    auto publish = [&](const Rows &f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.cell[r];
        }
        __syncthreads();
    };
    auto stage = [&](bool is_key) {
        if constexpr (Fmt == 0) {
            const uint16_t *pool = is_key ? kh : vh;
            uint16_t *base = s.c.dec + (is_key ? 0 : N * 256);
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5, d = (i & 31) << 3;
                const int cell = s.rows[row];
                uint16_t *dst = base + row * 256 + swz(row, d);
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 256 + d;
                    cp16(dst, pool + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        } else if constexpr (Fmt == 3) {
            const uint8_t *src_base = is_key ? kb : vb;
            for (int i = t; i < N * 8; i += 256) {
                const int row = i >> 3, c = i & 7;
                const int cell = s.rows[row];
                uint8_t *dst = s.c.raw.nv4.codes + row * 128 + c * 16;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 144 + c * 16;
                    cp16(dst, src_base + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            if (t < N) {
                const int cell = s.rows[t];
                uint8_t *dst = s.c.raw.nv4.scales + t * 16;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 144 + 128;
                    cp16(dst, src_base + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        } else if (Fmt == 1 || is_key) {
            const uint8_t *src_base = is_key ? kb : vb;
            for (int i = t; i < N * 16; i += 256) {
                const int row = i >> 4, c = i & 15;
                const int cell = s.rows[row];
                uint8_t *dst = s.c.raw.k.codes + row * 256 + c * 16;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 272 + c * 16;
                    cp16(dst, src_base + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            if (t < N) {
                const int cell = s.rows[t];
                uint16_t *dst = s.c.raw.k.scales + t * 8;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 272 + 256;
                    cp16(dst, src_base + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            // Fmt == 2 (K8V4) V: 160 B/head ([128 B nibbles][32 B = 8 half2(scale, min)])
            for (int i = t; i < N * 8; i += 256) {
                const int row = i >> 3, c = i & 7;
                const int cell = s.rows[row];
                uint8_t *dst = s.c.raw.v.codes + row * 128 + c * 16;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 160 + c * 16;
                    cp16(dst, vb + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            if (t < N * 2) {
                const int row = t >> 1, half = t & 1;
                const int cell = s.rows[row];
                uint32_t *dst = s.c.raw.v.sm + row * 8 + half * 4;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 160 + 128 + half * 16;
                    cp16(dst, vb + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };
    auto expand = [&](bool is_key) {
        if constexpr (Fmt == 0) {
            return;
        } else if constexpr (Fmt == 3) {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5, d = (i & 31) << 3;
                const uint32_t w = *reinterpret_cast<const uint32_t *>(s.c.raw.nv4.codes + row * 128 + (d >> 1));
                const uint8_t sc = s.c.raw.nv4.scales[row * 16 + (d >> 4)];
                *reinterpret_cast<uint4 *>(s.c.dec + row * 256 + swz(row, d)) = qsa_nvfp4::dequant_nvfp4_x8_h8(w, sc);
            }
            __syncthreads();
        } else if (Fmt == 1 || is_key) {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5, d = (i & 31) << 3;
                const uint2 packed = *reinterpret_cast<const uint2 *>(s.c.raw.k.codes + row * 256 + d);
                const uint16_t sc  = s.c.raw.k.scales[row * 8 + (d >> 5)];
                *reinterpret_cast<uint4 *>(s.c.dec + row * 256 + swz(row, d)) = dequant_i8_x8(packed, sc);
            }
            __syncthreads();
        } else {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5, d = (i & 31) << 3;
                const uint32_t w  = *reinterpret_cast<const uint32_t *>(s.c.raw.v.codes + row * 128 + (d >> 1));
                const uint32_t sm = s.c.raw.v.sm[row * 8 + (d >> 5)];
                *reinterpret_cast<uint4 *>(s.c.dec + row * 256 + swz(row, d)) = dequant_u4_x8(w, sm);
            }
            __syncthreads();
        }
    };

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    const float scale_log2 = scale * 1.4426950408889634f;

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_commit();
        ahead = fetch(N);
    }
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        __syncthreads();
        expand(true);
        stage(false);
        cp_commit();

        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float score[N / 16][4];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = -INFINITY;
            if (!mine) continue;
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned kf[4];
                const int r = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                ldsm_x4(kf, saddr(s.c.dec + r * 256 + swz(r, d)));
                mma_f16(score[n], kf, qf[k][0], qf[k][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j / 2) * 8;
                if (!(s.mask[r >> 2] & (1u << (8 * (r & 3) + warp)))) score[n][j] = -INFINITY;
            }
        }
        cp_wait0();
        __syncthreads();
        expand(false);
        const uint16_t *vs = s.c.dec + ((Fmt == 0) ? (N * 256) : 0);
        if (start + N < end) {
            publish(ahead);
            stage(true);
            cp_commit();
            ahead = fetch(start + 2 * N);
        }
        if (!mine) continue;

        float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < N / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j & 1] = fmaxf(m[j & 1], score[n][j]);
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = (mx[h] == -INFINITY) ? 0.0f : (mx[h] * scale_log2);
            alpha[h] = ex2_approx(__fmaf_rn(prev, scale_log2, -smx[h]));
        }
        unsigned pf[N / 16][2];
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2_approx(__fmaf_rn(score[n][j], scale_log2, -smx[j & 1]));
                ts[j & 1] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + (gid >> 1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[n][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j & 1];
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                unsigned vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4_t(vf, saddr(vs + r * 256 + swz(r, d)));
                mma_f16(acc[n], vf, pf[k][0], pf[k][1]);
            }
        }
    }
    cp_wait0();

    if constexpr (Fmt == 3) {
        __syncthreads();
        if (qi < n_q) {
            float inv[2] = {0.0f, 0.0f};
            if (live) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float l = sum[h];
#pragma unroll
                    for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
                    inv[h] = (l > 0.0f) ? (1.0f / l) : 0.0f;
                }
            }
            float *ws = reinterpret_cast<float *>(s.c.dec) + warp * 256;
            for (int lh = 0; lh < valid_h; ++lh) {
                if (lid == (lh >> 1)) {
                    const int j_parity = lh & 1;
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        ws[n * 16 + gid]     = acc[n][j_parity]     * inv[j_parity];
                        ws[n * 16 + gid + 8] = acc[n][j_parity + 2] * inv[j_parity];
                    }
                }
                __syncwarp();
                const float4 *wp = reinterpret_cast<const float4 *>(ws + lane * 8);
                const float4 a0 = wp[0], a1 = wp[1];
                float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                qsa_nvfp4::fwht256_cont8(v, lane, 0.0625f);
                const int h = head * gqa + h_off + lh;
                const size_t at = (size_t(qi) * n_head + h) * 256 + lane * 8;
                float4 *dst = reinterpret_cast<float4 *>(out + at);
                if constexpr (Gate) {
                    const float4 *gp = reinterpret_cast<const float4 *>(
                        gate_full + size_t(qi) * full_stride + size_t(h) * 512 + 256 + lane * 8);
                    const float4 g0 = gp[0], g1 = gp[1];
                    dst[0] = make_float4(v[0] * sigmoid_f32(g0.x), v[1] * sigmoid_f32(g0.y),
                                         v[2] * sigmoid_f32(g0.z), v[3] * sigmoid_f32(g0.w));
                    dst[1] = make_float4(v[4] * sigmoid_f32(g1.x), v[5] * sigmoid_f32(g1.y),
                                         v[6] * sigmoid_f32(g1.z), v[7] * sigmoid_f32(g1.w));
                } else {
                    dst[0] = make_float4(v[0], v[1], v[2], v[3]);
                    dst[1] = make_float4(v[4], v[5], v[6], v[7]);
                }
                __syncwarp();
            }
        }
    } else if (qi < n_q) {
        float inv[2] = {0.0f, 0.0f};
        if (live) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                float l = sum[h];
#pragma unroll
                for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
                inv[h] = (l > 0.0f) ? (1.0f / l) : 0.0f;
            }
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = acc[n][j] * inv[j & 1];
                const float y = __shfl_xor_sync(0xffffffffu, x, 4);
                if (!(gid & 1)) {
                    const int lh = lid * 2 + (j & 1);
                    if (lh < valid_h) {
                        const int h = head * gqa + h_off + lh;
                        const int d = n * 16 + gid + (j / 2) * 8;
                        const size_t at = (size_t(qi) * n_head + h) * 256 + d;
                        if constexpr (Gate) {
                            const float2 g = *reinterpret_cast<const float2 *>(
                                gate_full + size_t(qi) * full_stride + size_t(h) * 512 + 256 + d);
                            *reinterpret_cast<float2 *>(out + at) =
                                make_float2(x * sigmoid_f32(g.x), y * sigmoid_f32(g.y));
                        } else {
                            *reinterpret_cast<float2 *>(out + at) = make_float2(x, y);
                        }
                    }
                }
            }
        }
    }
#endif
}

template <int Fmt>
struct SplitSmem {
    static constexpr int N = 64;
    union {
        struct {
            alignas(16) uint16_t dec[(Fmt == 0) ? (2 * N * 256) : (N * 256)];
            // Keep every row strictly inside its own 256B k.codes stride so the 4
            // pair_sync()-isolated seq groups never alias across K/V stages for Fmt == 2.
            struct {
                alignas(16) uint8_t  codes[(Fmt == 0) ? 16 : (N * 256)];
                alignas(16) uint16_t scales[(Fmt == 0) ? 8 : (N * 8)];
            } raw;
        } c;
        alignas(16) uint16_t queries[UHEADS * 256];
        struct {
            alignas(16) float out[4 * UHEADS * 256];
            float mxs[4 * UHEADS], sums[4 * UHEADS];
        } fin;
    };
};

static_assert(sizeof(SplitSmem<1>) <= 50176, "SplitSmem<1> exceeds 2 CTAs/SM");
static_assert(sizeof(SplitSmem<2>) <= 50176, "SplitSmem<2> exceeds 2 CTAs/SM");

template <int Fmt, bool Gate>
__global__ void __launch_bounds__(256, 2)
qsa_split_d_kernel(const float *__restrict__ q,
                   const void *__restrict__ k_cache,
                   const void *__restrict__ v_cache,
                   const int32_t *__restrict__ sel_ids,
                   const int32_t *__restrict__ positions,
                   const UnionTile *__restrict__ tiles,
                   float *__restrict__ out,
                   const float *__restrict__ gate_full,
                   int full_stride,
                   int n_q, int n_sel, int n_kv_heads, int gqa, int n_hg,
                   float scale) {
#if __CUDA_ARCH__ >= 800
    using S = SplitSmem<Fmt>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S &s = *reinterpret_cast<S *>(smem_raw);

    const int qi = int(blockIdx.x);
    if (qi >= n_q) return;
    if (tiles[qi / UQ].count != UFALLBACK) return;
    const int head    = int(blockIdx.z) / n_hg;
    const int hg      = int(blockIdx.z) % n_hg;
    const int h_off   = hg * UHEADS;
    const int valid_h = min(UHEADS, gqa - h_off);
    const int pos_end = __ldg(positions + qi) + 1;
    const int end     = sel_ids ? min(n_sel, pos_end) : pos_end;
    const int32_t *my = sel_ids ? (sel_ids + size_t(qi) * n_sel) : nullptr;

    const int t = int(threadIdx.x), lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int seq = warp >> 1, slice = warp & 1;
    const int n_head = n_kv_heads * gqa;

    if constexpr (Fmt == 3) {
        const int h = warp, d = lane * 8;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (h < valid_h) {
            const size_t at = (size_t(qi) * n_head + head * gqa + h_off + h) * 256 + d;
            const float4 *qsrc = reinterpret_cast<const float4 *>(q + at);
            const float4 x = __ldg(qsrc), y = __ldg(qsrc + 1);
            float vr[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
            qsa_nvfp4::fwht256_cont8(vr, lane, 0.0625f);
            v = make_uint4(pack_h2(vr[0], vr[1]), pack_h2(vr[2], vr[3]),
                           pack_h2(vr[4], vr[5]), pack_h2(vr[6], vr[7]));
        }
        *reinterpret_cast<uint4 *>(s.queries + h * 256 + swz(h, d)) = v;
    } else {
        for (int i = t; i < UHEADS * 32; i += 256) {
            const int h = i >> 5, d = (i & 31) << 3;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (h < valid_h) {
                const size_t at = (size_t(qi) * n_head + head * gqa + h_off + h) * 256 + d;
                const float4 *src = reinterpret_cast<const float4 *>(q + at);
                const float4 x = __ldg(src), y = __ldg(src + 1);
                v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
            }
            *reinterpret_cast<uint4 *>(s.queries + h * 256 + swz(h, d)) = v;
        }
    }
    __syncthreads();
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = lane & 7, d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    const uint8_t  *kb = static_cast<const uint8_t *>(k_cache);
    const uint8_t  *vb = static_cast<const uint8_t *>(v_cache);
    const uint16_t *kh = static_cast<const uint16_t *>(k_cache);
    const uint16_t *vh = static_cast<const uint16_t *>(v_cache);

    const auto pair_sync = [&]() {
        switch (seq) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        }
    };
    const int first_key = seq * 16;
    const auto load_cell = [&](int start) {
        const int key = start + first_key + (lane & 15);
        if (key >= end) return -1;
        return my ? __ldg(my + key) : key;
    };
    auto stage = [&](bool is_key, int cell_lane) {
        if constexpr (Fmt == 0) {
            const uint16_t *pool = is_key ? kh : vh;
            uint16_t *base = s.c.dec + (is_key ? 0 : N * 256);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = slice * 8 + j, row = first_key + k, d = lane * 8;
                const int cell = __shfl_sync(0xffffffffu, cell_lane, k);
                uint16_t *dst = base + row * 256 + swz(row, d);
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 256 + d;
                    cp16(dst, pool + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        } else if constexpr (Fmt == 3) {
            const uint8_t *src_base = is_key ? kb : vb;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = j * 8 + (lane >> 2), c = slice * 4 + (lane & 3);
                const int cell = __shfl_sync(0xffffffffu, cell_lane, k);
                uint8_t *dst = s.c.raw.codes + (first_key + k) * 256 + c * 16;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 144 + c * 16;
                    cp16(dst, src_base + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            if (lane < 16) {
                uint8_t *dst = s.c.raw.codes + (first_key + lane) * 256 + 128 + slice * 8;
                if (cell_lane >= 0) {
                    const size_t off = (size_t(cell_lane) * n_kv_heads + head) * 144 + 128 + slice * 8;
                    cp8(dst, src_base + off);
                } else {
                    *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
                }
            }
        } else if (Fmt == 1 || is_key) {
            const uint8_t *src_base = is_key ? kb : vb;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = j * 4 + (lane >> 3), c = slice * 8 + (lane & 7);
                const int cell = __shfl_sync(0xffffffffu, cell_lane, k);
                uint8_t *dst = s.c.raw.codes + (first_key + k) * 256 + c * 16;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 272 + c * 16;
                    cp16(dst, src_base + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            if (lane < 16) {
                uint16_t *dst = s.c.raw.scales + (first_key + lane) * 8 + slice * 4;
                if (cell_lane >= 0) {
                    const size_t off = (size_t(cell_lane) * n_kv_heads + head) * 272 + 256 + slice * 8;
                    cp8(dst, src_base + off);
                } else {
                    *reinterpret_cast<uint2 *>(dst) = make_uint2(0, 0);
                }
            }
        } else {
            // Fmt == 2 (K8V4) V: place 128 B nibbles at [0..127] and 32 B half2(scale,min) at [128..159]
            // inside each row's own 256 B raw.codes slice so the 4 seq groups remain disjoint.
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = j * 8 + (lane >> 2), c = slice * 4 + (lane & 3);
                const int cell = __shfl_sync(0xffffffffu, cell_lane, k);
                uint8_t *dst = s.c.raw.codes + (first_key + k) * 256 + c * 16;
                if (cell >= 0) {
                    const size_t off = (size_t(cell) * n_kv_heads + head) * 160 + c * 16;
                    cp16(dst, vb + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
            if (lane < 16) {
                uint8_t *dst = s.c.raw.codes + (first_key + lane) * 256 + 128 + slice * 16;
                if (cell_lane >= 0) {
                    const size_t off = (size_t(cell_lane) * n_kv_heads + head) * 160 + 128 + slice * 16;
                    cp16(dst, vb + off);
                } else {
                    *reinterpret_cast<uint4 *>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };
    auto expand = [&](bool is_key, int half) {
        if constexpr (Fmt == 0) {
            return;
        } else if constexpr (Fmt == 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = first_key + j * 2 + (lane >> 4), d = half * 128 + (lane & 15) * 8;
                const uint32_t w = *reinterpret_cast<const uint32_t *>(s.c.raw.codes + row * 256 + (d >> 1));
                const uint8_t sc = s.c.raw.codes[row * 256 + 128 + (d >> 4)];
                *reinterpret_cast<uint4 *>(s.c.dec + row * 256 + swz(row, d)) = qsa_nvfp4::dequant_nvfp4_x8_h8(w, sc);
            }
        } else if (Fmt == 1 || is_key) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = first_key + j * 2 + (lane >> 4), d = half * 128 + (lane & 15) * 8;
                const uint2 packed = *reinterpret_cast<const uint2 *>(s.c.raw.codes + row * 256 + d);
                const uint16_t sc  = s.c.raw.scales[row * 8 + (d >> 5)];
                *reinterpret_cast<uint4 *>(s.c.dec + row * 256 + swz(row, d)) = dequant_i8_x8(packed, sc);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = first_key + j * 2 + (lane >> 4), d = half * 128 + (lane & 15) * 8;
                const uint32_t w  = *reinterpret_cast<const uint32_t *>(s.c.raw.codes + row * 256 + (d >> 1));
                const uint32_t sm = *reinterpret_cast<const uint32_t *>(s.c.raw.codes + row * 256 + 128 + (d >> 5) * 4);
                *reinterpret_cast<uint4 *>(s.c.dec + row * 256 + swz(row, d)) = dequant_u4_x8(w, sm);
            }
        }
    };

    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    const float scale_log2 = scale * 1.4426950408889634f;

    int cur_cell = load_cell(0);
    stage(true, cur_cell);
    cp_commit();
    int next_cell = load_cell(N);
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        pair_sync();
        expand(true, slice);
        pair_sync();
        stage(false, cur_cell);
        cp_commit();

        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned kf[4];
            const int r = first_key + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d = (slice * 8 + k) * 16 + (lane >> 4) * 8;
            ldsm_x4(kf, saddr(s.c.dec + r * 256 + swz(r, d)));
            mma_f16(score, kf, qf[k][0], qf[k][1]);
        }
        __syncwarp();
        *reinterpret_cast<float4 *>(s.c.dec + (first_key + (lane >> 3)) * 256 + slice * 128 + (lane & 7) * 8) =
            make_float4(score[0], score[1], score[2], score[3]);
        cp_wait0();
        pair_sync();
        {
            const float4 x = *reinterpret_cast<const float4 *>(
                s.c.dec + (first_key + (lane >> 3)) * 256 + (slice ^ 1) * 128 + (lane & 7) * 8);
            score[0] += x.x; score[1] += x.y; score[2] += x.z; score[3] += x.w;
        }
        // Mask invalid/padded cells (-1 or past end) using cur_cell held in lanes 0..15.
        const int cell_lo = __shfl_sync(0xffffffffu, cur_cell, gid);
        const int cell_hi = __shfl_sync(0xffffffffu, cur_cell, gid + 8);
        if (cell_lo < 0) { score[0] = -INFINITY; score[1] = -INFINITY; }
        if (cell_hi < 0) { score[2] = -INFINITY; score[3] = -INFINITY; }

        __syncwarp();
        expand(false, slice ^ 1);
        pair_sync();
        const uint16_t *vs = s.c.dec + ((Fmt == 0) ? (N * 256) : 0);
        if (start + N < end) {
            cur_cell = next_cell;
            stage(true, cur_cell);
            cp_commit();
            next_cell = load_cell(start + 2 * N);
        }

        float m[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = (mx[h] == -INFINITY) ? 0.0f : (mx[h] * scale_log2);
            alpha[h] = ex2_approx(__fmaf_rn(prev, scale_log2, -smx[h]));
        }
        unsigned pf[2];
        float ts[2] = {0.0f, 0.0f};
        {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2_approx(__fmaf_rn(score[j], scale_log2, -smx[j & 1]));
                ts[j & 1] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + (gid >> 1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j & 1];
            unsigned vf[4];
            const int r = first_key + (lane & 7) + (lane >> 4) * 8;
            const int d = (slice * 8 + n) * 16 + ((lane >> 3) & 1) * 8;
            ldsm_x4_t(vf, saddr(vs + r * 256 + swz(r, d)));
            mma_f16(acc[n], vf, pf[0], pf[1]);
        }
    }
    cp_wait0();
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (gid == 0 && slice == 0) {
            s.fin.mxs[seq * UHEADS + lid * 2 + h]  = (l > 0.0f) ? smx[h] : -INFINITY;
            s.fin.sums[seq * UHEADS + lid * 2 + h] = l;
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            s.fin.out[(seq * UHEADS + lid * 2 + (j & 1)) * 256 + (slice * 8 + n) * 16 + gid + (j / 2) * 8] = acc[n][j];
    __syncthreads();

    const int h = warp;
    if (h < valid_h) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, s.fin.mxs[w * UHEADS + h]);
        float wt[4], denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = s.fin.mxs[w * UHEADS + h];
            wt[w] = (mw == -INFINITY) ? 0.0f : ex2_approx(mw - M);
            denom = __fmaf_rn(wt[w], s.fin.sums[w * UHEADS + h], denom);
        }
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * UHEADS + h) * 256 + lane * 8 + i], a);
            v[i] = a * inv;
        }
        if constexpr (Fmt == 3) qsa_nvfp4::fwht256_cont8(v, lane, 0.0625f);
        const int hh = head * gqa + h_off + h;
        const size_t at = (size_t(qi) * n_head + hh) * 256 + lane * 8;
        if constexpr (Gate) {
            const float4 *gp = reinterpret_cast<const float4 *>(
                gate_full + size_t(qi) * full_stride + size_t(hh) * 512 + 256 + lane * 8);
            const float4 g0 = gp[0], g1 = gp[1];
            float4 *dst = reinterpret_cast<float4 *>(out + at);
            dst[0] = make_float4(v[0] * sigmoid_f32(g0.x), v[1] * sigmoid_f32(g0.y),
                                 v[2] * sigmoid_f32(g0.z), v[3] * sigmoid_f32(g0.w));
            dst[1] = make_float4(v[4] * sigmoid_f32(g1.x), v[5] * sigmoid_f32(g1.y),
                                 v[6] * sigmoid_f32(g1.z), v[7] * sigmoid_f32(g1.w));
        } else {
            float4 *dst = reinterpret_cast<float4 *>(out + at);
            dst[0] = make_float4(v[0], v[1], v[2], v[3]);
            dst[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
#endif
}


// ---------------------------------------------------------------------------
// Direct-decode Split-D NVFP4 Prefill Attention Kernel (Fmt == 3, 2 CTAs/SM).
// Zero expand(), zero dec[32 KB] SMEM, zero ldmatrix, zero union_build,
// zero block-wide __syncthreads() in KV loop, 1-step cp.async lookahead!
// Matches our 144 B/head layout: [0..127] contiguous E2M1 nibbles, [128..143] 16 E4M3 scales.
// ---------------------------------------------------------------------------
struct SplitNv4Smem {
    static constexpr int N = 64;
    static constexpr int HSTRIDE = 80; // [0..63]: 64B nibbles (16B aligned), [64..71]: 8B scales, [72..79]: pad -> 0 bank conflicts
    union {
        struct {
            alignas(16) uint8_t k_raw[8][16 * HSTRIDE]; // 10,240 B (private per warp)
            alignas(16) uint8_t v_raw[8][16 * HSTRIDE]; // 10,240 B (private per warp)
            alignas(16) float   logits[2][4][2][128];   //  8,192 B (double-buffered by stage parity)
        } c;
        alignas(16) uint16_t queries[UHEADS * 256];     //  4,096 B
        struct {
            alignas(16) float out[4 * UHEADS * 256];    // 32,768 B
            float mxs[4 * UHEADS], sums[4 * UHEADS];    //    256 B
        } fin;
    };
};
static_assert(sizeof(SplitNv4Smem) <= 49152, "SplitNv4Smem must fit 2 CTAs/SM");

__device__ __forceinline__ unsigned hmul2_u32(unsigned a, __half2 b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2 *>(&a), b);
    return *reinterpret_cast<const unsigned *>(&r);
}

__device__ __forceinline__ __half2 nv4_e4m3_to_h2_dup(uint8_t sc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint16_t pair = static_cast<uint16_t>(sc) | (static_cast<uint16_t>(sc) << 8);
    unsigned h2_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(pair));
    return *reinterpret_cast<const __half2 *>(&h2_u);
#else
    const float s = qsa_nvfp4::e4m3_to_float(sc) * 16384.0f;
    return __floats2half2_rn(s, s);
#endif
}

__device__ __forceinline__ __half2 nv4_e4m3x2_to_h2(uint8_t s0, uint8_t s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint16_t pair = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
    unsigned h2_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(pair));
    return *reinterpret_cast<const __half2 *>(&h2_u);
#else
    return __floats2half2_rn(qsa_nvfp4::e4m3_to_float(s0) * 16384.0f,
                             qsa_nvfp4::e4m3_to_float(s1) * 16384.0f);
#endif
}

__device__ __forceinline__ void nv4_e2m1x8_to_f16x2(uint32_t packed, unsigned (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}" : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(packed));
#else
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t b = (packed >> (8 * e)) & 0xffu;
        const uint32_t c0 = b & 15u, c1 = b >> 4;
        const uint32_t h0 = ((c0 & 8u) << 12) | ((c0 & 7u) << 9);
        const uint32_t h1 = ((c1 & 8u) << 12) | ((c1 & 7u) << 9);
        d[e] = h0 | (h1 << 16);
    }
#endif
}

// Permutation within each 32-dim block so 1 uint32_t load per lid (8 contiguous dims)
// splits cleanly into h=0 (even dims: 0,2,4,6) and h=1 (odd dims: 1,3,5,7) for mma.m16n8k16.
__device__ __forceinline__ int nv4_q_pos(int d) {
    return (d & ~31) + 16 * (d & 1) + 8 * ((d >> 2) & 1) + 2 * ((d >> 3) & 3) + ((d >> 1) & 1);
}

template <bool Gate>
__global__ void __launch_bounds__(256, 2)
qsa_split_d_nvfp4_kernel(const float *__restrict__ q,
                         const void *__restrict__ k_cache,
                         const void *__restrict__ v_cache,
                         const int32_t *__restrict__ sel_ids,
                         const int32_t *__restrict__ positions,
                         const UnionTile *__restrict__ tiles,
                         float *__restrict__ out,
                         const float *__restrict__ gate_full,
                         int full_stride,
                         int n_q, int n_sel, int n_kv_heads, int gqa, int n_hg,
                         float scale) {
#if __CUDA_ARCH__ >= 800
    using S = SplitNv4Smem;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S &s = *reinterpret_cast<S *>(smem_raw);

    const int qi = int(blockIdx.x);
    if (qi >= n_q) return;
    if (tiles && tiles[qi / UQ].count != UFALLBACK) return;
    const int head    = int(blockIdx.z) / n_hg;
    const int hg      = int(blockIdx.z) % n_hg;
    const int h_off   = hg * UHEADS;
    const int valid_h = min(UHEADS, gqa - h_off);
    const int pos_qi  = __ldg(positions + qi);
    const int end     = sel_ids ? min(n_sel, pos_qi + 1) : (pos_qi + 1);
    if (end <= 0) return;
    const int32_t *my = sel_ids ? (sel_ids + size_t(qi) * n_sel) : nullptr;

    const int t = int(threadIdx.x), lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int seq = warp >> 1, slice = warp & 1;
    const int n_head = n_kv_heads * gqa;

    // Q prologue: FWHT-256 + nv4_q_pos permutation into swizzled FP16 SMEM, then ldmatrix into qf[8][2].
    {
        const int h = warp;
        const int d_base = lane * 8;
        float vr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (h < valid_h) {
            const size_t at = (size_t(qi) * n_head + head * gqa + h_off + h) * 256 + d_base;
            const float4 *qsrc = reinterpret_cast<const float4 *>(q + at);
            const float4 x = __ldg(qsrc), y = __ldg(qsrc + 1);
            vr[0] = x.x; vr[1] = x.y; vr[2] = x.z; vr[3] = x.w;
            vr[4] = y.x; vr[5] = y.y; vr[6] = y.z; vr[7] = y.w;
            qsa_nvfp4::fwht256_cont8(vr, lane, 0.0625f);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e = nv4_q_pos(d_base + k);
            s.queries[h * 256 + swz(h, e)] = __half_as_ushort(__float2half_rn(vr[k]));
        }
    }
    __syncthreads();
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = lane & 7, d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    const uint8_t *kb = static_cast<const uint8_t *>(k_cache);
    const uint8_t *vb = static_cast<const uint8_t *>(v_cache);

    const auto pair_sync = [&]() {
        switch (seq) {
            case 0: asm volatile("bar.sync 1, 64;\n" ::: "memory"); break;
            case 1: asm volatile("bar.sync 2, 64;\n" ::: "memory"); break;
            case 2: asm volatile("bar.sync 3, 64;\n" ::: "memory"); break;
            default: asm volatile("bar.sync 4, 64;\n" ::: "memory"); break;
        }
    };
    const int first_key = seq * 16;
    const auto load_cell = [&](int start) {
        const int key = start + first_key + (lane & 15);
        if (key >= end) return -1;
        return my ? __ldg(my + key) : key;
    };
    auto stage_half = [&](bool is_key, int cell_lane) {
        const uint8_t *src_base = is_key ? kb : vb;
        uint8_t *dst_base = is_key ? s.c.k_raw[warp] : s.c.v_raw[warp];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int k = j * 8 + (lane >> 2);
            const int c = lane & 3;
            const int cell = __shfl_sync(0xffffffffu, cell_lane, k);
            const bool ok = cell >= 0;
            const size_t off = ok ? ((size_t(cell) * n_kv_heads + head) * 144 + (slice * 4 + c) * 16) : 0;
            cp16_zfill(dst_base + k * S::HSTRIDE + c * 16, src_base + off, ok);
        }
        if (lane < 16) {
            const bool ok = cell_lane >= 0;
            const size_t off = ok ? ((size_t(cell_lane) * n_kv_heads + head) * 144 + 128 + slice * 8) : 0;
            cp8_zfill(dst_base + lane * S::HSTRIDE + 64, src_base + off, ok);
        }
    };

    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    const float scale_log2 = scale * 1.4426950408889634f;

    int cur_cell = load_cell(0);
    stage_half(true, cur_cell);
    cp_commit();
    stage_half(false, cur_cell);
    cp_commit();
    int next_cell = load_cell(N);

    for (int start = 0, phase = 0; start < end; start += N, phase ^= 1) {
        cp_wait1();
        __syncwarp();
        float score[4]     = {0.0f, 0.0f, 0.0f, 0.0f};
        float score_odd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint8_t *kbase = s.c.k_raw[warp];
        const uint8_t *r0 = kbase + gid * S::HSTRIDE;
        const uint8_t *r1 = kbase + (gid + 8) * S::HSTRIDE;
        const int sc_sub = lid >> 1;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const __half2 sc0 = nv4_e4m3_to_h2_dup(r0[64 + 2 * bi + sc_sub]);
            const __half2 sc1 = nv4_e4m3_to_h2_dup(r1[64 + 2 * bi + sc_sub]);
            const uint32_t w0 = *reinterpret_cast<const uint32_t *>(r0 + 16 * bi + 4 * lid);
            const uint32_t w1 = *reinterpret_cast<const uint32_t *>(r1 + 16 * bi + 4 * lid);
            unsigned d0[4], d1[4];
            nv4_e2m1x8_to_f16x2(w0, d0);
            nv4_e2m1x8_to_f16x2(w1, d1);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sel = (h == 0) ? 0x5410u : 0x7632u;
                unsigned kf[4];
                kf[0] = hmul2_u32(__byte_perm(d0[0], d0[1], sel), sc0);
                kf[1] = hmul2_u32(__byte_perm(d1[0], d1[1], sel), sc1);
                kf[2] = hmul2_u32(__byte_perm(d0[2], d0[3], sel), sc0);
                kf[3] = hmul2_u32(__byte_perm(d1[2], d1[3], sel), sc1);
                mma_f16(h == 0 ? score : score_odd, kf, qf[2 * bi + h][0], qf[2 * bi + h][1]);
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) score[i] += score_odd[i];

        const bool has_next = (start + N) < end;
        __syncwarp();
        if (has_next) stage_half(true, next_cell);
        cp_commit();

        *reinterpret_cast<float4 *>(&s.c.logits[phase][seq][slice][lane * 4]) =
            make_float4(score[0], score[1], score[2], score[3]);
        pair_sync();
        {
            const float4 x = *reinterpret_cast<const float4 *>(&s.c.logits[phase][seq][slice ^ 1][lane * 4]);
            score[0] += x.x; score[1] += x.y; score[2] += x.z; score[3] += x.w;
        }
        const int k0_cell = __shfl_sync(0xffffffffu, cur_cell, gid);
        const int k8_cell = __shfl_sync(0xffffffffu, cur_cell, gid + 8);
        if (k0_cell < 0) { score[0] = -INFINITY; score[1] = -INFINITY; }
        if (k8_cell < 0) { score[2] = -INFINITY; score[3] = -INFINITY; }

        float m[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = (mx[h] == -INFINITY) ? 0.0f : mx[h] * scale_log2;
            alpha[h] = ex2_approx(__fmaf_rn(prev, scale_log2, -smx[h]));
        }
        unsigned pf[2];
        float ts[2] = {0.0f, 0.0f};
        {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2_approx(__fmaf_rn(score[j], scale_log2, -smx[j & 1]));
                ts[j & 1] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + (gid >> 1);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632u : 0x5410u);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
        if (!__all_sync(0xffffffffu, alpha[0] == 1.0f && alpha[1] == 1.0f)) {
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                acc[n][0] *= alpha[0]; acc[n][1] *= alpha[1];
                acc[n][2] *= alpha[0]; acc[n][3] *= alpha[1];
            }
        }

        cp_wait1();
        __syncwarp();
        const uint8_t *vbase = s.c.v_raw[warp];
        const int key = 2 * lid;
        const uint8_t *p0 = vbase + key * S::HSTRIDE;
        const uint8_t *p1 = vbase + (key + 1) * S::HSTRIDE;
        const uint8_t *p8 = vbase + (key + 8) * S::HSTRIDE;
        const uint8_t *p9 = vbase + (key + 9) * S::HSTRIDE;
        const int v_sc_sub = gid >> 2;
        const int v_off = 2 * gid;
#pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const int sc_idx = 64 + 2 * bi + v_sc_sub;
            const __half2 s01 = nv4_e4m3x2_to_h2(p0[sc_idx], p1[sc_idx]);
            const __half2 s89 = nv4_e4m3x2_to_h2(p8[sc_idx], p9[sc_idx]);
            const uint32_t vr0 = *reinterpret_cast<const uint16_t *>(p0 + 16 * bi + v_off);
            const uint32_t vr1 = *reinterpret_cast<const uint16_t *>(p1 + 16 * bi + v_off);
            const uint32_t vr2 = *reinterpret_cast<const uint16_t *>(p8 + 16 * bi + v_off);
            const uint32_t vr3 = *reinterpret_cast<const uint16_t *>(p9 + 16 * bi + v_off);
            unsigned d0[4], d1[4];
            nv4_e2m1x8_to_f16x2(vr0 | (vr1 << 16), d0);
            nv4_e2m1x8_to_f16x2(vr2 | (vr3 << 16), d1);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t sel = (h == 0) ? 0x5410u : 0x7632u;
                unsigned vf[4];
                vf[0] = hmul2_u32(__byte_perm(d0[0], d0[2], sel), s01);
                vf[1] = hmul2_u32(__byte_perm(d0[1], d0[3], sel), s01);
                vf[2] = hmul2_u32(__byte_perm(d1[0], d1[2], sel), s89);
                vf[3] = hmul2_u32(__byte_perm(d1[1], d1[3], sel), s89);
                mma_f16(acc[2 * bi + h], vf, pf[0], pf[1]);
            }
        }
        __syncwarp();
        if (has_next) {
            stage_half(false, next_cell);
            cur_cell = next_cell;
            next_cell = load_cell(start + 2 * N);
        }
        cp_commit();
    }
    cp_wait0();
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (gid == 0 && slice == 0) {
            s.fin.mxs[seq * UHEADS + lid * 2 + h]  = (l > 0.0f) ? smx[h] : -INFINITY;
            s.fin.sums[seq * UHEADS + lid * 2 + h] = l;
        }
    }
#pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int dim = slice * 128 + bi * 32 + gid * 4 + (j / 2) * 2 + h;
                s.fin.out[(seq * UHEADS + lid * 2 + (j & 1)) * 256 + dim] = acc[2 * bi + h][j];
            }
        }
    }
    __syncthreads();

    const int h = warp;
    if (h < valid_h) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, s.fin.mxs[w * UHEADS + h]);
        float wt[4], denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = s.fin.mxs[w * UHEADS + h];
            wt[w] = (mw == -INFINITY) ? 0.0f : ex2_approx(mw - M);
            denom = __fmaf_rn(wt[w], s.fin.sums[w * UHEADS + h], denom);
        }
        const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * UHEADS + h) * 256 + lane * 8 + i], a);
            v[i] = a * inv;
        }
        qsa_nvfp4::fwht256_cont8(v, lane, 0.0625f);
        const int hh = head * gqa + h_off + h;
        const size_t at = (size_t(qi) * n_head + hh) * 256 + lane * 8;
        if constexpr (Gate) {
            const float4 *gp = reinterpret_cast<const float4 *>(
                gate_full + size_t(qi) * full_stride + size_t(hh) * 512 + 256 + lane * 8);
            const float4 g0 = gp[0], g1 = gp[1];
            float4 *dst = reinterpret_cast<float4 *>(out + at);
            dst[0] = make_float4(v[0] * sigmoid_f32(g0.x), v[1] * sigmoid_f32(g0.y),
                                 v[2] * sigmoid_f32(g0.z), v[3] * sigmoid_f32(g0.w));
            dst[1] = make_float4(v[4] * sigmoid_f32(g1.x), v[5] * sigmoid_f32(g1.y),
                                 v[6] * sigmoid_f32(g1.z), v[7] * sigmoid_f32(g1.w));
        } else {
            float4 *dst = reinterpret_cast<float4 *>(out + at);
            dst[0] = make_float4(v[0], v[1], v[2], v[3]);
            dst[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
#endif
}

inline UnionTile *ensure_union_scratch(int groups) {
    static std::mutex mu;
    static void *ptrs[16] = {};
    static size_t caps[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return nullptr;
    const size_t need = size_t(groups) * sizeof(UnionTile);
    std::lock_guard<std::mutex> lock(mu);
    if (caps[dev] < need) {
        if (ptrs[dev]) cudaFree(ptrs[dev]);
        ptrs[dev] = nullptr;
        caps[dev] = 0;
        const size_t alloc_bytes = std::max(need, size_t(512) * sizeof(UnionTile));
        if (cudaMalloc(&ptrs[dev], alloc_bytes) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        caps[dev] = alloc_bytes;
    }
    return static_cast<UnionTile *>(ptrs[dev]);
}

template <int Fmt, bool Gate>
inline bool launch_qsa_union_prefill(const float *q, const void *k_cache, const void *v_cache,
                                     const int32_t *sel_ids, const int32_t *positions,
                                     float *out, const float *gate_full, int full_stride,
                                     int cur_rows, int n_sel, int kv_heads, int gqa, float scale,
                                     cudaStream_t stream) {
    static std::atomic<bool> ready[16];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    const int n_hg = (gqa + UHEADS - 1) / UHEADS;
    if constexpr (Fmt == 3) {
        if (!ready[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(qsa_union_attn_kernel<Fmt, Gate>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     int(sizeof(UnionSmem<Fmt>))) != cudaSuccess ||
                cudaFuncSetAttribute(qsa_split_d_nvfp4_kernel<Gate>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     int(sizeof(SplitNv4Smem))) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            ready[dev].store(true, std::memory_order_release);
        }
        const int groups = (cur_rows + UQ - 1) / UQ;
        UnionTile *tiles = ensure_union_scratch(groups);
        if (!tiles) return false;
        qsa_union_build_kernel<<<groups, 256, 0, stream>>>(sel_ids, positions, cur_rows, n_sel, tiles, 1408);
        qsa_union_attn_kernel<Fmt, Gate><<<dim3(groups, kv_heads * n_hg), 256, sizeof(UnionSmem<Fmt>), stream>>>(
            q, k_cache, v_cache, tiles, out, gate_full, full_stride, cur_rows, kv_heads, gqa, n_hg, scale);
        qsa_split_d_nvfp4_kernel<Gate><<<dim3(cur_rows, 1, kv_heads * n_hg), 256, sizeof(SplitNv4Smem), stream>>>(
            q, k_cache, v_cache, sel_ids, positions, tiles, out, gate_full, full_stride,
            cur_rows, n_sel, kv_heads, gqa, n_hg, scale);
        return true;
    } else {
        if (!ready[dev].load(std::memory_order_acquire)) {
            if (cudaFuncSetAttribute(qsa_union_attn_kernel<Fmt, Gate>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     int(sizeof(UnionSmem<Fmt>))) != cudaSuccess ||
                cudaFuncSetAttribute(qsa_split_d_kernel<Fmt, Gate>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     int(sizeof(SplitSmem<Fmt>))) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            ready[dev].store(true, std::memory_order_release);
        }
        const int groups = (cur_rows + UQ - 1) / UQ;
        UnionTile *tiles = ensure_union_scratch(groups);
        if (!tiles) return false;

        qsa_union_build_kernel<<<groups, 256, 0, stream>>>(sel_ids, positions, cur_rows, n_sel, tiles);
        qsa_union_attn_kernel<Fmt, Gate><<<dim3(groups, kv_heads * n_hg), 256, sizeof(UnionSmem<Fmt>), stream>>>(
            q, k_cache, v_cache, tiles, out, gate_full, full_stride, cur_rows, kv_heads, gqa, n_hg, scale);
        qsa_split_d_kernel<Fmt, Gate><<<dim3(cur_rows, 1, kv_heads * n_hg), 256, sizeof(SplitSmem<Fmt>), stream>>>(
            q, k_cache, v_cache, sel_ids, positions, tiles, out, gate_full, full_stride,
            cur_rows, n_sel, kv_heads, gqa, n_hg, scale);
        return true;
    }
}

} // namespace qwenedge::native::qsa_union
