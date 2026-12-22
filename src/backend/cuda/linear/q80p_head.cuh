#pragma once

#include "../pdl.cuh"
#include "ggml-cuda.h"
#include "vecdotq.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_set>

namespace qwenedge::native::q80p {

// Lossless 6+2 split-plane layout for Q8_0 output.weight (exact same 34 * NB bytes/row, zero extra VRAM).
// Inside each row of NB blocks (NB=64 for K=2048, NB=80 for K=2560):
//   [0 .. 2*NB)       : fp16 scales[NB]
//   [2*NB .. 18*NB)   : uint4 nib[NB]   (bits 2..5 of u = q ^ 0x80)
//   [18*NB .. 26*NB)  : uint2 top[NB]   (bits 6..7 of u = q ^ 0x80)
//   [26*NB .. 34*NB)  : uint2 low[NB]   (bits 0..1 of u = q ^ 0x80, skipped in Pass 1!)
__host__ __device__ constexpr int row_bytes(int nb) { return 34 * nb; }
__host__ __device__ constexpr int nib_at(int nb) { return 2 * nb; }
__host__ __device__ constexpr int top_at(int nb) { return 18 * nb; }
__host__ __device__ constexpr int low_at(int nb) { return 26 * nb; }

constexpr int kMaxTokens = 8;
constexpr int kMaxCands  = 4096;

struct Scratch {
    uint32_t best_lo_ord[kMaxTokens];
    uint32_t cand_cnt[kMaxTokens];
    uint32_t overflow[kMaxTokens];
    uint64_t cands[kMaxTokens][kMaxCands]; // high32 = ord_bits(hi), low32 = row
};

inline Scratch *get_scratch(int dev) {
    static Scratch *s[16]{};
    if (dev < 0 || dev >= 16) dev = 0;
    if (!s[dev]) {
        cudaMalloc(&s[dev], sizeof(Scratch));
        cudaMemset(s[dev], 0, sizeof(Scratch));
    }
    return s[dev];
}

inline std::mutex &repack_mutex() {
    static std::mutex m;
    return m;
}
inline std::unordered_set<const void *> &repacked_set() {
    static std::unordered_set<const void *> st;
    return st;
}
inline bool is_repacked(const void *p) {
    std::lock_guard<std::mutex> lk(repack_mutex());
    return repacked_set().count(p) > 0;
}

__device__ __forceinline__ int dp4a_u8s8(uint32_t a_u8, int b_s8, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int r;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a_u8), "r"(b_s8), "r"(c));
    return r;
#else
    int r = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int au = int((a_u8 >> (8 * i)) & 0xffu);
        const int bs = int(int8_t((b_s8 >> (8 * i)) & 0xffu));
        r += au * bs;
    }
    return r;
#endif
}

__device__ __forceinline__ int dp4a_s8s8(int a_s8, int b_s8, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a_s8), "r"(b_s8), "r"(c));
    return r;
#else
    int r = c;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int as = int(int8_t((a_s8 >> (8 * i)) & 0xffu));
        const int bs = int(int8_t((b_s8 >> (8 * i)) & 0xffu));
        r += as * bs;
    }
    return r;
#endif
}

__device__ __forceinline__ void hi6_words(uint32_t nib, uint32_t top, int p, uint32_t &h0, uint32_t &h1) {
    const int s = 4 * (p & 1);
    h0 = (nib & 0x0F0F0F0Fu) | (((top >> s) & 0x03030303u) << 4);
    h1 = ((nib >> 4) & 0x0F0F0F0Fu) | (((top >> (s + 2)) & 0x03030303u) << 4);
}

__device__ __forceinline__ void exact_words(uint32_t nib, uint32_t top, uint32_t low, int p, int &v0, int &v1) {
    uint32_t h0, h1;
    hi6_words(nib, top, p, h0, h1);
    const int s = 4 * (p & 1);
    v0 = int(((h0 << 2) | ((low >> s) & 0x03030303u)) ^ 0x80808080u);
    v1 = int(((h1 << 2) | ((low >> (s + 2)) & 0x03030303u)) ^ 0x80808080u);
}

__device__ __forceinline__ uint32_t ord_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
__device__ __forceinline__ float ord_float(uint32_t k) {
    if (k == 0u) return -INFINITY;
    return __uint_as_float((k & 0x80000000u) ? (k ^ 0x80000000u) : ~k);
}

__device__ __forceinline__ unsigned long long logit_key(float score, unsigned index) {
    const unsigned bits = __float_as_uint(score);
    const unsigned ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<unsigned long long>(ordered) << 32) | ~index;
}

template <int NB>
__global__ void __launch_bounds__(NB) pack_kernel(uint8_t *__restrict__ w) {
    uint8_t *row = w + size_t(blockIdx.x) * row_bytes(NB);
    const int b = int(threadIdx.x);
    const block_q8_0 *src = reinterpret_cast<const block_q8_0 *>(row) + b;
    const uint16_t d = *reinterpret_cast<const uint16_t *>(&src->d);
    uint8_t u[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) u[i] = uint8_t(src->qs[i]) ^ 0x80u;
    __syncthreads();
    uint32_t nib[4], top[2], low[2];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t x = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            x |= (uint32_t((u[8 * p + j] >> 2) & 15u) | (uint32_t((u[8 * p + 4 + j] >> 2) & 15u) << 4)) << (8 * j);
        nib[p] = x;
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        uint32_t t = 0u, l = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t v = u[16 * h + 4 * k + j];
                t |= (v >> 6) << (8 * j + 2 * k);
                l |= (v & 3u) << (8 * j + 2 * k);
            }
        top[h] = t;
        low[h] = l;
    }
    reinterpret_cast<uint16_t *>(row)[b] = d;
    reinterpret_cast<uint4 *>(row + nib_at(NB))[b] = make_uint4(nib[0], nib[1], nib[2], nib[3]);
    reinterpret_cast<uint2 *>(row + top_at(NB))[b] = make_uint2(top[0], top[1]);
    reinterpret_cast<uint2 *>(row + low_at(NB))[b] = make_uint2(low[0], low[1]);
}

template <int NB>
__global__ void __launch_bounds__(NB) unpack_kernel(uint8_t *__restrict__ w) {
    uint8_t *row = w + size_t(blockIdx.x) * row_bytes(NB);
    const int b = int(threadIdx.x);
    const uint16_t d = reinterpret_cast<const uint16_t *>(row)[b];
    const uint4 n = reinterpret_cast<const uint4 *>(row + nib_at(NB))[b];
    const uint2 t = reinterpret_cast<const uint2 *>(row + top_at(NB))[b];
    const uint2 l = reinterpret_cast<const uint2 *>(row + low_at(NB))[b];
    const uint32_t na[4] = {n.x, n.y, n.z, n.w};
    const uint32_t ta[2] = {t.x, t.y};
    const uint32_t la[2] = {l.x, l.y};
    int8_t q[32];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int v0, v1;
        exact_words(na[p], ta[p >> 1], la[p >> 1], p, v0, v1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[8 * p + j]     = int8_t((v0 >> (8 * j)) & 0xff);
            q[8 * p + 4 + j] = int8_t((v1 >> (8 * j)) & 0xff);
        }
    }
    __syncthreads();
    block_q8_0 *dst = reinterpret_cast<block_q8_0 *>(row) + b;
    *reinterpret_cast<uint16_t *>(&dst->d) = d;
    #pragma unroll
    for (int i = 0; i < 32; ++i) dst->qs[i] = q[i];
}

inline bool ensure_repacked(void *data, int rows, int blocks) {
    if (!data || (blocks != 64 && blocks != 80) || rows <= 0) return false;
    std::lock_guard<std::mutex> lk(repack_mutex());
    if (repacked_set().count(data) > 0) return true;
    if (blocks == 64) pack_kernel<64><<<rows, 64>>>(static_cast<uint8_t *>(data));
    else              pack_kernel<80><<<rows, 80>>>(static_cast<uint8_t *>(data));
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    repacked_set().insert(data);
    return true;
}

inline void ensure_unpacked(void *data, int rows, int blocks) {
    if (!data || (blocks != 64 && blocks != 80) || rows <= 0) return;
    std::lock_guard<std::mutex> lk(repack_mutex());
    if (repacked_set().count(data) == 0) return;
    if (blocks == 64) unpack_kernel<64><<<rows, 64>>>(static_cast<uint8_t *>(data));
    else              unpack_kernel<80><<<rows, 80>>>(static_cast<uint8_t *>(data));
    cudaDeviceSynchronize();
    repacked_set().erase(data);
}

// Per-block unpacked Q8_1 activation cached in SMEM:
// 8 int32 words (32B) + d4 (4B) + off (4B) + err (4B) + d1 (4B) = 48 B/block (16-byte aligned!)
struct alignas(16) SxBlock {
    int4  q0;
    int4  q1;
    float d4;   // 4.0f * d_x
    float off;  // -126.5f * d_x * sum(x_i)
    float err;  // 1.5f * |d_x| * sum(|x_i|)
    float d1;   // d_x (for exact Pass 2)
};

template <int NB, int Tokens>
__device__ __forceinline__ void load_sx(const block_q8_1 *__restrict__ x, SxBlock *__restrict__ sx, int live) {
    const int total = live * NB;
    for (int idx = int(threadIdx.x); idx < total; idx += int(blockDim.x)) {
        const block_q8_1 &q = x[idx];
        int w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = get_int_b4(q.qs, k);
        int sum_x = 0, abs_x = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            sum_x = dp4a_s8s8(w[k], 0x01010101, sum_x);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v = int(int8_t((w[k] >> (8 * j)) & 0xff));
                abs_x += (v < 0 ? -v : v);
            }
        }
        const float dx = __low2float(q.ds);
        SxBlock &dst = sx[idx];
        dst.q0  = make_int4(w[0], w[1], w[2], w[3]);
        dst.q1  = make_int4(w[4], w[5], w[6], w[7]);
        dst.d4  = 4.0f * dx;
        dst.off = -126.5f * dx * float(sum_x);
        dst.err = 1.5f * fabsf(dx) * float(abs_x);
        dst.d1  = dx;
    }
}

template <int NB>
struct Hi6Row {
    static constexpr int kChunks = (NB + 31) / 32; // 2 for NB=64, 3 for NB=80
    uint4 nib[kChunks];
    uint2 top[kChunks];
    float d[kChunks];
};

template <int NB>
__device__ __forceinline__ void load_hi6_row(const uint8_t *__restrict__ row, int lane, Hi6Row<NB> &r) {
    const uint16_t *sc = reinterpret_cast<const uint16_t *>(row);
    const uint4    *np = reinterpret_cast<const uint4 *>(row + nib_at(NB));
    const uint2    *tp = reinterpret_cast<const uint2 *>(row + top_at(NB));
    #pragma unroll
    for (int c = 0; c < Hi6Row<NB>::kChunks; ++c) {
        const int b = lane + c * 32;
        if (b < NB) {
            r.nib[c] = __ldcs(np + b);
            r.top[c] = __ldcs(tp + b);
            r.d[c]   = __half2float(__ushort_as_half(__ldcs(sc + b)));
        }
    }
}

template <int NB, int Tokens>
__device__ __forceinline__ void dot_hi6_row(const Hi6Row<NB> &r, const SxBlock *__restrict__ sx,
                                            int lane, int live, float (&est)[Tokens], float (&err)[Tokens]) {
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) { est[t] = 0.0f; err[t] = 0.0f; }
    #pragma unroll
    for (int c = 0; c < Hi6Row<NB>::kChunks; ++c) {
        const int b = lane + c * 32;
        if (b < NB) {
            uint32_t h[8];
            hi6_words(r.nib[c].x, r.top[c].x, 0, h[0], h[1]);
            hi6_words(r.nib[c].y, r.top[c].x, 1, h[2], h[3]);
            hi6_words(r.nib[c].z, r.top[c].y, 2, h[4], h[5]);
            hi6_words(r.nib[c].w, r.top[c].y, 3, h[6], h[7]);
            const float db = r.d[c];
            const float adb = fabsf(db);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t < live) {
                    const SxBlock &xb = sx[t * NB + b];
                    int acc = 0;
                    acc = dp4a_u8s8(h[0], xb.q0.x, acc);
                    acc = dp4a_u8s8(h[1], xb.q0.y, acc);
                    acc = dp4a_u8s8(h[2], xb.q0.z, acc);
                    acc = dp4a_u8s8(h[3], xb.q0.w, acc);
                    acc = dp4a_u8s8(h[4], xb.q1.x, acc);
                    acc = dp4a_u8s8(h[5], xb.q1.y, acc);
                    acc = dp4a_u8s8(h[6], xb.q1.z, acc);
                    acc = dp4a_u8s8(h[7], xb.q1.w, acc);
                    est[t] = fmaf(db, fmaf(float(acc), xb.d4, xb.off), est[t]);
                    err[t] = fmaf(adb, xb.err, err[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (t < live) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                est[t] += __shfl_xor_sync(0xffffffffu, est[t], off);
                err[t] += __shfl_xor_sync(0xffffffffu, err[t], off);
            }
        }
    }
}

template <int NB, int Tokens>
__device__ __forceinline__ void dot_exact_row(const uint8_t *__restrict__ row, const SxBlock *__restrict__ sx,
                                              int lane, int live, float (&val)[Tokens]) {
    const uint16_t *sc = reinterpret_cast<const uint16_t *>(row);
    const uint4    *np = reinterpret_cast<const uint4 *>(row + nib_at(NB));
    const uint2    *tp = reinterpret_cast<const uint2 *>(row + top_at(NB));
    const uint2    *lp = reinterpret_cast<const uint2 *>(row + low_at(NB));
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) val[t] = 0.0f;
    #pragma unroll
    for (int c = 0; c < (NB + 31) / 32; ++c) {
        const int b = lane + c * 32;
        if (b < NB) {
            const uint4 n = __ldg(np + b);
            const uint2 tpv = __ldg(tp + b);
            const uint2 lpv = __ldg(lp + b);
            const float db = __half2float(__ushort_as_half(__ldg(sc + b)));
            int v[8];
            exact_words(n.x, tpv.x, lpv.x, 0, v[0], v[1]);
            exact_words(n.y, tpv.x, lpv.x, 1, v[2], v[3]);
            exact_words(n.z, tpv.y, lpv.y, 2, v[4], v[5]);
            exact_words(n.w, tpv.y, lpv.y, 3, v[6], v[7]);
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                if (t < live) {
                    const SxBlock &xb = sx[t * NB + b];
                    int acc = 0;
                    acc = dp4a_s8s8(v[0], xb.q0.x, acc);
                    acc = dp4a_s8s8(v[1], xb.q0.y, acc);
                    acc = dp4a_s8s8(v[2], xb.q0.z, acc);
                    acc = dp4a_s8s8(v[3], xb.q0.w, acc);
                    acc = dp4a_s8s8(v[4], xb.q1.x, acc);
                    acc = dp4a_s8s8(v[5], xb.q1.y, acc);
                    acc = dp4a_s8s8(v[6], xb.q1.z, acc);
                    acc = dp4a_s8s8(v[7], xb.q1.w, acc);
                    val[t] = fmaf(db * xb.d1, float(acc), val[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (t < live) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                val[t] += __shfl_xor_sync(0xffffffffu, val[t], off);
        }
    }
}

// Pass 1: Persistent 340-CTA grid (load_sx runs ONCE per CTA, 11x less overhead!) reading ONLY 26 B/blk (76.5% DRAM!),
// writing exact lower-bound group peak to `out` and collecting provably-complete (hi_ord, row) candidates into `sc`.
template <int NB, int Tokens>
__global__ void __launch_bounds__(256, 2)
screen_vocabulary_best_kernel(const uint8_t *__restrict__ w, const block_q8_1 *__restrict__ x,
                              unsigned long long *__restrict__ out, Scratch *__restrict__ sc,
                              int groups, int total_rows, const int *__restrict__ active_rows) {
    extern __shared__ SxBlock sx[];
    __shared__ unsigned long long warp_best[Tokens][8];
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int live = active_rows ? min(Tokens, max(1, *active_rows)) : Tokens;

    Hi6Row<NB> cur, nxt;
    const int first_r0 = int(blockIdx.x) * 64 + warp;
    if (first_r0 < total_rows) load_hi6_row<NB>(w + size_t(first_r0) * row_bytes(NB), lane, cur);
    pdl_wait();
    load_sx<NB, Tokens>(x, sx, live);
    __syncthreads();

    uint32_t g_lo[Tokens];
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        g_lo[t] = (t < live) ? *reinterpret_cast<const volatile uint32_t *>(&sc->best_lo_ord[t]) : 0u;
    }

    for (int group = int(blockIdx.x); group < groups; group += int(gridDim.x)) {
        const int base_row = group * 64;
        if (group != int(blockIdx.x)) {
            const int r0 = base_row + warp;
            if (r0 < total_rows) load_hi6_row<NB>(w + size_t(r0) * row_bytes(NB), lane, cur);
        }
        unsigned long long best_lo_key[Tokens];
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) best_lo_key[t] = 0ull;

        for (int r = warp; r < 64; r += 8) {
            const int row = base_row + r;
            if (row >= total_rows) break;
            const int row_next = row + 8;
            if (r + 8 < 64 && row_next < total_rows)
                load_hi6_row<NB>(w + size_t(row_next) * row_bytes(NB), lane, nxt);

            float est[Tokens], err[Tokens];
            dot_hi6_row<NB, Tokens>(cur, sx, lane, live, est, err);
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    if (t < live) {
                        const float margin = err[t] + 1e-4f * fabsf(est[t]) + 1e-3f;
                        const float lo = est[t] - margin;
                        const float hi = est[t] + margin;
                        const unsigned long long k_lo = logit_key(lo, unsigned(row));
                        if (k_lo > best_lo_key[t]) best_lo_key[t] = k_lo;
                        const uint32_t lo_o = ord_bits(lo);
                        if (lo_o > g_lo[t]) {
                            const uint32_t prev = atomicMax(&sc->best_lo_ord[t], lo_o);
                            g_lo[t] = lo_o > prev ? lo_o : prev;
                        }
                        const uint32_t hi_o = ord_bits(hi);
                        if (hi_o >= g_lo[t]) {
                            const uint32_t fresh = *reinterpret_cast<const volatile uint32_t *>(&sc->best_lo_ord[t]);
                            if (fresh > g_lo[t]) g_lo[t] = fresh;
                            if (hi_o >= g_lo[t]) {
                                const uint32_t pos = atomicAdd(&sc->cand_cnt[t], 1u);
                                if (pos < kMaxCands) sc->cands[t][pos] = (uint64_t(hi_o) << 32) | uint32_t(row);
                                else sc->overflow[t] = 1u;
                            }
                        }
                    }
                }
            }
            cur = nxt;
        }

        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < Tokens; ++t) warp_best[t][warp] = (t < live) ? best_lo_key[t] : 0ull;
        }
        __syncthreads();
        if (warp == 0 && lane < Tokens) {
            unsigned long long winner = 0ull;
            if (lane < live) {
                winner = warp_best[lane][0];
                #pragma unroll
                for (int w_idx = 1; w_idx < 8; ++w_idx)
                    if (warp_best[lane][w_idx] > winner) winner = warp_best[lane][w_idx];
            }
            out[size_t(lane) * groups + group] = winner;
        }
        __syncthreads();
    }
    pdl_launch_dependents();
}

// Pass 2: Exact Q8_0 evaluation of ONLY candidates whose hi_ord >= FINAL best_lo_ord (~5-25 rows/token -> ~2.5 us!),
// updating out[t * groups + (best_row / 64)] with the 100%-bit-exact winning logit_key, and resetting Scratch.
template <int NB, int Tokens>
__global__ void __launch_bounds__(256)
exact_vocabulary_best_kernel(const uint8_t *__restrict__ w, const block_q8_1 *__restrict__ x,
                             unsigned long long *__restrict__ out, Scratch *__restrict__ sc,
                             int groups, int total_rows, const int *__restrict__ active_rows) {
    extern __shared__ SxBlock sx[];
    const int t = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int live = active_rows ? min(Tokens, max(1, *active_rows)) : Tokens;

    pdl_wait();
    if (t >= live) {
        if (tid == 0) {
            sc->best_lo_ord[t] = 0u;
            sc->cand_cnt[t] = 0u;
            sc->overflow[t] = 0u;
        }
        return;
    }

    load_sx<NB, 1>(x + size_t(t) * NB, sx, 1);
    __syncthreads();

    const uint32_t ovf = sc->overflow[t];
    const uint32_t final_lo = sc->best_lo_ord[t];
    const uint32_t cnt = ovf ? uint32_t(total_rows) : min(sc->cand_cnt[t], uint32_t(kMaxCands));

    unsigned long long my_best = 0ull;
    int my_best_row = -1;
    for (uint32_t i = uint32_t(warp); i < cnt; i += 8u) {
        int row;
        if (ovf) {
            row = int(i);
        } else {
            const uint64_t entry = sc->cands[t][i];
            if (uint32_t(entry >> 32) < final_lo) continue;
            row = int(entry & 0xffffffffu);
        }
        float v[1];
        dot_exact_row<NB, 1>(w + size_t(row) * row_bytes(NB), sx, lane, 1, v);
        if (lane == 0) {
            const unsigned long long k = logit_key(v[0], unsigned(row));
            if (k > my_best) {
                my_best = k;
                my_best_row = row;
            }
        }
    }

    __shared__ unsigned long long s_key[8];
    __shared__ int s_row[8];
    if (lane == 0) {
        s_key[warp] = my_best;
        s_row[warp] = my_best_row;
    }
    __syncthreads();
    if (tid == 0) {
        unsigned long long win_k = s_key[0];
        int win_r = s_row[0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (s_key[i] > win_k) {
                win_k = s_key[i];
                win_r = s_row[i];
            }
        }
        if (win_r >= 0) {
            const int g = win_r / 64;
            unsigned long long *slot = out + size_t(t) * groups + g;
            if (win_k > *slot) *slot = win_k;
        }
        sc->best_lo_ord[t] = 0u;
        sc->cand_cnt[t] = 0u;
        sc->overflow[t] = 0u;
    }
}

// Exact Q80P indexed vocabulary kernel (for DFlash2 draft when output.weight is repacked).
template <int NB, int Tokens>
__global__ void __launch_bounds__(256)
indexed_vocabulary_kernel(const uint8_t *__restrict__ w, const block_q8_1 *__restrict__ x,
                          float *__restrict__ out, int cols, const int *__restrict__ ids) {
    extern __shared__ SxBlock sx[];
    load_sx<NB, Tokens>(x, sx, Tokens);
    __syncthreads();
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int col = int(blockIdx.x) * 8 + warp;
    if (col >= cols) return;
    const int row = ids[col];
    float v[Tokens];
    dot_exact_row<NB, Tokens>(w + size_t(row) * row_bytes(NB), sx, lane, Tokens, v);
    if (lane == 0) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) out[size_t(t) * cols + col] = v[t];
    }
}

// Exact Q80P vocabulary_subset_one kernel (for MTP/subset if ever called).
template <int NB>
__global__ void __launch_bounds__(256)
subset_one_kernel(const uint8_t *__restrict__ w, const block_q8_1 *__restrict__ x,
                  float *__restrict__ out, const int *__restrict__ tiles, int group, int cols) {
    extern __shared__ SxBlock sx[];
    load_sx<NB, 1>(x, sx, 1);
    __syncthreads();
    const int warp = int(threadIdx.x) >> 5, lane = int(threadIdx.x) & 31;
    const int col = int(blockIdx.x) * 8 + warp;
    if (col >= cols) return;
    const int row = tiles[col / group] * group + col % group;
    float v[1];
    dot_exact_row<NB, 1>(w + size_t(row) * row_bytes(NB), sx, lane, 1, v);
    if (lane == 0) out[col] = v[0];
}

template <int NB, int Tokens>
inline void launch_vocabulary_best_impl(const uint8_t *w, const block_q8_1 *x, unsigned long long *out,
                                        int groups, int rows, const int *active, cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    Scratch *sc = get_scratch(dev);
    const size_t smem1 = size_t(Tokens) * NB * sizeof(SxBlock);
    const size_t smem2 = size_t(NB) * sizeof(SxBlock);
    const int screen_grid = groups < 340 ? groups : 340;
    launch_pdl(screen_vocabulary_best_kernel<NB, Tokens>, dim3(screen_grid), dim3(256), smem1, stream,
               w, x, out, sc, groups, rows, active);
    launch_pdl(exact_vocabulary_best_kernel<NB, Tokens>, dim3(Tokens), dim3(256), smem2, stream,
               w, x, out, sc, groups, rows, active);
}

inline void launch_vocabulary_best(const void *w_ptr, const block_q8_1 *x, unsigned long long *out,
                                   int blocks, int groups, int rows, int nt, const int *active, cudaStream_t stream) {
    const auto *w = static_cast<const uint8_t *>(w_ptr);
    auto go_nb = [&]<int NB>() {
        switch (nt) {
        case 1: launch_vocabulary_best_impl<NB, 1>(w, x, out, groups, rows, active, stream); break;
        case 2: launch_vocabulary_best_impl<NB, 2>(w, x, out, groups, rows, active, stream); break;
        case 3: launch_vocabulary_best_impl<NB, 3>(w, x, out, groups, rows, active, stream); break;
        case 4: launch_vocabulary_best_impl<NB, 4>(w, x, out, groups, rows, active, stream); break;
        case 5: launch_vocabulary_best_impl<NB, 5>(w, x, out, groups, rows, active, stream); break;
        case 6: launch_vocabulary_best_impl<NB, 6>(w, x, out, groups, rows, active, stream); break;
        case 7: launch_vocabulary_best_impl<NB, 7>(w, x, out, groups, rows, active, stream); break;
        default: launch_vocabulary_best_impl<NB, 8>(w, x, out, groups, rows, active, stream); break;
        }
    };
    if (blocks == 64) go_nb.template operator()<64>();
    else              go_nb.template operator()<80>();
}

inline void launch_indexed_vocabulary(const void *w_ptr, const block_q8_1 *x, float *out,
                                      int blocks, int cols, int nt, const int *ids, cudaStream_t stream) {
    const auto *w = static_cast<const uint8_t *>(w_ptr);
    auto go_nb = [&]<int NB>() {
        auto run = [&]<int N>(const block_q8_1 *xp, float *op) {
            const size_t smem = size_t(N) * NB * sizeof(SxBlock);
            indexed_vocabulary_kernel<NB, N><<<(cols + 7) / 8, 256, smem, stream>>>(w, xp, op, cols, ids);
        };
        if (nt <= 8) {
            switch (nt) {
            case 1: run.template operator()<1>(x, out); break;
            case 2: run.template operator()<2>(x, out); break;
            case 3: run.template operator()<3>(x, out); break;
            case 4: run.template operator()<4>(x, out); break;
            case 5: run.template operator()<5>(x, out); break;
            case 6: run.template operator()<6>(x, out); break;
            case 7: run.template operator()<7>(x, out); break;
            default: run.template operator()<8>(x, out); break;
            }
        } else {
            for (int first = 0; first < nt; first += 4) {
                const int chunk = (nt - first) < 4 ? (nt - first) : 4;
                const block_q8_1 *xp = x + size_t(first) * NB;
                float *op = out + size_t(first) * cols;
                switch (chunk) {
                case 1: run.template operator()<1>(xp, op); break;
                case 2: run.template operator()<2>(xp, op); break;
                case 3: run.template operator()<3>(xp, op); break;
                default: run.template operator()<4>(xp, op); break;
                }
            }
        }
    };
    if (blocks == 64) go_nb.template operator()<64>();
    else              go_nb.template operator()<80>();
}

inline void launch_subset_one(const void *w_ptr, const block_q8_1 *x, float *out,
                              const int *tiles, int blocks, int group, int cols, cudaStream_t stream) {
    const auto *w = static_cast<const uint8_t *>(w_ptr);
    if (blocks == 64)
        subset_one_kernel<64><<<(cols + 7) / 8, 256, 64 * sizeof(SxBlock), stream>>>(w, x, out, tiles, group, cols);
    else
        subset_one_kernel<80><<<(cols + 7) / 8, 256, 80 * sizeof(SxBlock), stream>>>(w, x, out, tiles, group, cols);
}

} // namespace qwenedge::native::q80p
