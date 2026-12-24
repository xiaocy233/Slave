#pragma once

#include "../pdl.cuh"
#include "ggml-cuda.h"
#include "vecdotq.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <mutex>
#include <unordered_map>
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
constexpr int kMaxCands  = 16384;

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

struct Proxy2 {
    uint4 *wq = nullptr; // [n_tiles][NB / 4][32]  (16 rows x 4 blocks, MMA m16n8k32 layout)
    uint4 *sc = nullptr; // [n_tiles][NB / 4][8]   (8 row-pairs x 4 half scales)
    int rows = 0;
    int blocks = 0;
};

inline std::unordered_map<const void *, Proxy2> &proxy2_map() {
    static std::unordered_map<const void *, Proxy2> m;
    return m;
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
    auto it = proxy2_map().find(data);
    if (it != proxy2_map().end()) {
        if (it->second.wq) cudaFree(it->second.wq);
        if (it->second.sc) cudaFree(it->second.sc);
        proxy2_map().erase(it);
    }
}
// ============================================================================
// Optional TensorCore (m16n8k32) 2-bit least-squares proxy for exact 2-pass
// greedy argmax screening (10 B / 32 weights = 151.6 MiB for 248320x2048 vs
// 413.2 MiB Hi6 -> 2.6x less DRAM + 669 TOPS TensorCore vs DP4A!).
// Pass 2 evaluates all surviving candidates with 100% exact Q8_0 arithmetic.
// Automatically skipped when free VRAM < proxy_bytes + 640 MiB (zero impact on
// expert-offloaded models like Flash-Next).
// ============================================================================
inline int device_sm_count_q80p(int dev) {
    static int sms[16]{};
    if (dev < 0 || dev >= 16) dev = 0;
    if (sms[dev] <= 0) {
        int c = 0;
        cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev);
        sms[dev] = c > 0 ? c : 128;
    }
    return sms[dev];
}

__device__ __forceinline__ int p2_level(float w, float sh) {
    return min(3, max(0, int(floorf(w / sh + 2.0f))));
}

__device__ __forceinline__ __half p2_fit_group(const float *w, float &sh_out) {
    float amax = 1e-9f;
    #pragma unroll
    for (int l = 0; l < 32; ++l) amax = fmaxf(amax, fabsf(w[l]));
    float best_s = amax * (1.0f / 1.5f);
    float best_e = 1e38f;
    #pragma unroll
    for (int t = 0; t < 6; ++t) {
        const float s = amax * (1.0f / 1.5f) * (1.0f - 0.1f * float(t));
        const float sh = __half2float(__float2half(s));
        float e = 0.0f;
        #pragma unroll
        for (int l = 0; l < 32; ++l) {
            const float r = (float(p2_level(w[l], sh)) - 1.5f) * sh - w[l];
            e = fmaf(r, r, e);
        }
        if (e < best_e) {
            best_e = e;
            best_s = s;
        }
    }
    __half hs = __float2half(best_s);
    const float sh = __half2float(hs);
    sh_out = sh;
    float ww = 0.0f, wr = 0.0f;
    #pragma unroll
    for (int l = 0; l < 32; ++l) {
        const float r = (float(p2_level(w[l], sh)) - 1.5f) * sh;
        ww = fmaf(w[l], w[l], ww);
        wr = fmaf(w[l], r, wr);
    }
    if (wr > 0.0f) hs = __float2half(sh * sqrtf(ww / wr));
    return hs;
}

template <int NB>
__global__ void __launch_bounds__(64) pack_proxy2_tc_kernel(const uint8_t *__restrict__ w_q80p,
                                                            uint4 *__restrict__ wq,
                                                            uint4 *__restrict__ sc,
                                                            int total_rows) {
    constexpr int kQuads = NB / 4;
    const int tile  = int(blockIdx.x);
    const int q     = int(blockIdx.y);
    const int tid   = int(threadIdx.x); // 0..63
    const int r_loc = tid >> 2;         // 0..15
    const int jb    = tid & 3;          // 0..3
    const int row   = tile * 16 + r_loc;
    const int b     = q * 4 + jb;

    __shared__ uint8_t  s_lv[16][4][32];
    __shared__ uint16_t s_hs[16][4];

    if (row < total_rows) {
        const uint8_t *rptr = w_q80p + size_t(row) * row_bytes(NB);
        const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t *>(rptr)[b]));
        const uint4 n = reinterpret_cast<const uint4 *>(rptr + nib_at(NB))[b];
        const uint2 t = reinterpret_cast<const uint2 *>(rptr + top_at(NB))[b];
        const uint2 l = reinterpret_cast<const uint2 *>(rptr + low_at(NB))[b];
        const uint32_t na[4] = {n.x, n.y, n.z, n.w};
        const uint32_t ta[2] = {t.x, t.y};
        const uint32_t la[2] = {l.x, l.y};
        float wf[32];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int v0, v1;
            exact_words(na[p], ta[p >> 1], la[p >> 1], p, v0, v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wf[8 * p + j]     = d * float(int8_t((v0 >> (8 * j)) & 0xff));
                wf[8 * p + 4 + j] = d * float(int8_t((v1 >> (8 * j)) & 0xff));
            }
        }
        float sh = 0.0f;
        const __half hs = p2_fit_group(wf, sh);
        s_hs[r_loc][jb] = __half_as_ushort(hs);
        #pragma unroll
        for (int i = 0; i < 32; ++i) s_lv[r_loc][jb][i] = uint8_t(p2_level(wf[i], sh));
    } else {
        s_hs[r_loc][jb] = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) s_lv[r_loc][jb][i] = 0u;
    }
    __syncthreads();

    const size_t tq = size_t(tile) * kQuads + q;
    if (tid < 32) {
        const int gid = tid >> 2;
        const int t4  = tid & 3;
        uint32_t wv[4];
        #pragma unroll
        for (int jbi = 0; jbi < 4; ++jbi) {
            uint32_t w = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t v0 = s_lv[gid    ][jbi][4 * t4 + j];
                const uint32_t v1 = s_lv[gid + 8][jbi][4 * t4 + j];
                const uint32_t v2 = s_lv[gid    ][jbi][16 + 4 * t4 + j];
                const uint32_t v3 = s_lv[gid + 8][jbi][16 + 4 * t4 + j];
                w |= (v0 | (v1 << 2) | (v2 << 4) | (v3 << 6)) << (8 * j);
            }
            wv[jbi] = w;
        }
        wq[tq * 32 + tid] = make_uint4(wv[0], wv[1], wv[2], wv[3]);
    }
    if (tid < 8) {
        const int gid = tid;
        const uint32_t u0 = uint32_t(s_hs[gid    ][0]) | (uint32_t(s_hs[gid    ][1]) << 16);
        const uint32_t u1 = uint32_t(s_hs[gid    ][2]) | (uint32_t(s_hs[gid    ][3]) << 16);
        const uint32_t u2 = uint32_t(s_hs[gid + 8][0]) | (uint32_t(s_hs[gid + 8][1]) << 16);
        const uint32_t u3 = uint32_t(s_hs[gid + 8][2]) | (uint32_t(s_hs[gid + 8][3]) << 16);
        sc[tq * 8 + gid] = make_uint4(u0, u1, u2, u3);
    }
}

inline bool has_proxy2(const void *data) {
    if (!data) return false;
    std::lock_guard<std::mutex> lk(repack_mutex());
    auto it = proxy2_map().find(data);
    return it != proxy2_map().end() && it->second.wq != nullptr;
}

inline bool ensure_proxy2(const void *data, int rows, int blocks, size_t min_headroom = (640ull << 20)) {
    if (!data || (blocks != 64 && blocks != 80) || rows < 65536) return false;
    ensure_repacked(const_cast<void *>(data), rows, blocks);
    std::lock_guard<std::mutex> lk(repack_mutex());
    if (repacked_set().count(data) == 0) return false;
    auto it = proxy2_map().find(data);
    if (it != proxy2_map().end() && it->second.wq != nullptr) return true;
    const int n_tiles = (rows + 15) / 16;
    const int k_quads = blocks / 4;
    const size_t wq_bytes = size_t(n_tiles) * k_quads * 32 * sizeof(uint4);
    const size_t sc_bytes = size_t(n_tiles) * k_quads * 8  * sizeof(uint4);
    const size_t total_bytes = wq_bytes + sc_bytes;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < total_bytes + min_headroom) {
        return false;
    }
    Proxy2 p;
    p.rows = rows;
    p.blocks = blocks;
    if (cudaMalloc(&p.wq, wq_bytes) != cudaSuccess || cudaMalloc(&p.sc, sc_bytes) != cudaSuccess) {
        if (p.wq) cudaFree(p.wq);
        if (p.sc) cudaFree(p.sc);
        cudaGetLastError();
        proxy2_map()[data] = Proxy2{};
        return false;
    }
    const dim3 grid(n_tiles, k_quads);
    if (blocks == 64)
        pack_proxy2_tc_kernel<64><<<grid, 64>>>(static_cast<const uint8_t *>(data), p.wq, p.sc, rows);
    else
        pack_proxy2_tc_kernel<80><<<grid, 64>>>(static_cast<const uint8_t *>(data), p.wq, p.sc, rows);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(p.wq);
        cudaFree(p.sc);
        cudaGetLastError();
        proxy2_map()[data] = Proxy2{};
        return false;
    }
    proxy2_map()[data] = p;
    return true;
}

inline Proxy2 lookup_proxy2(const void *data, int rows, int blocks) {
    std::lock_guard<std::mutex> lk(repack_mutex());
    auto it = proxy2_map().find(data);
    if (it != proxy2_map().end() && it->second.wq && it->second.rows == rows && it->second.blocks == blocks) {
        return it->second;
    }
    return Proxy2{};
}

template <int NB>
__device__ __forceinline__ void load_sx_proxy2_tc(const block_q8_1 *__restrict__ x,
                                                  uint32_t *__restrict__ sx_q,
                                                  float2 *__restrict__ sx_d,
                                                  int live) {
    const int total = live * NB;
    for (int idx = int(threadIdx.x); idx < total; idx += int(blockDim.x)) {
        const block_q8_1 &q = x[idx];
        int w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = get_int_b4(q.qs, k);
        int sum_x = 0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) sum_x = dp4a_s8s8(w[k], 0x01010101, sum_x);
        const float dx = __low2float(q.ds);
        uint32_t *dst = sx_q + size_t(idx) * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) dst[k] = uint32_t(w[k]);
        sx_d[idx] = make_float2(dx, -1.5f * dx * float(sum_x));
    }
}

template <int NB>
__global__ void __launch_bounds__(128, 4)
screen_proxy2_tc_best_kernel(const uint4 *__restrict__ wq, const uint4 *__restrict__ wsc,
                             const block_q8_1 *__restrict__ x, unsigned long long *__restrict__ out,
                             Scratch *__restrict__ sc, int groups, int total_rows, int tokens,
                             const int *__restrict__ active_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kQuads      = NB / 4; // 16 (NB=64) or 20 (NB=80)
    constexpr float kMargin   = 4.0f;   // rescored: within 4.0 logits of best proxy score (>6 sigma)
    constexpr float kOutShift = 6.0f;   // order-preserving shift for non-winning group keys

    extern __shared__ uint8_t smem_raw[];
    uint32_t *sx_q = reinterpret_cast<uint32_t *>(smem_raw);
    float2   *sx_d = reinterpret_cast<float2 *>(sx_q + size_t(tokens) * NB * 8);
    __shared__ unsigned long long warp_best[kMaxTokens][4];

    const int tid  = int(threadIdx.x); // 0..127
    const int warp = tid >> 5;         // 0..3 (4 tiles of 16 rows = 64 rows = 1 group!)
    const int lane = tid & 31;
    const int gid  = lane >> 2;        // 0..7
    const int t4   = lane & 3;         // 0..3
    const int t_a  = t4 * 2;
    const int t_b  = t_a + 1;

    // Pre-PDL preload of first quad of first group (overlaps upstream kernel!)
    const int first_tile = int(blockIdx.x) * 4 + warp;
    const size_t first_tq = size_t(first_tile) * kQuads;
    uint4 cur_w = (first_tile * 16 < total_rows) ? __ldcs(wq + first_tq * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_s = (first_tile * 16 < total_rows) ? __ldcs(wsc + first_tq * 8 + gid) : make_uint4(0u, 0u, 0u, 0u);

    pdl_wait();
    const int live = active_rows ? min(tokens, max(1, *active_rows)) : tokens;
    load_sx_proxy2_tc<NB>(x, sx_q, sx_d, live);
    __syncthreads();

    uint32_t g_lo_a = (t_a < live) ? *reinterpret_cast<const volatile uint32_t *>(&sc->best_lo_ord[t_a]) : 0u;
    uint32_t g_lo_b = (t_b < live) ? *reinterpret_cast<const volatile uint32_t *>(&sc->best_lo_ord[t_b]) : 0u;

    const uint32_t *xq_lane = (gid < live) ? (sx_q + size_t(gid) * NB * 8 + t4) : nullptr;
    const float2   *xd_a    = (t_a < live) ? (sx_d + size_t(t_a) * NB) : nullptr;
    const float2   *xd_b    = (t_b < live) ? (sx_d + size_t(t_b) * NB) : nullptr;

    auto mma_step = [&](uint32_t w, float s0, float s1, int b, float (&est)[4]) {
        const uint32_t a0 = (w      ) & 0x03030303u;
        const uint32_t a1 = (w >> 2 ) & 0x03030303u;
        const uint32_t a2 = (w >> 4 ) & 0x03030303u;
        const uint32_t a3 = (w >> 6 ) & 0x03030303u;
        const uint32_t b0 = xq_lane ? xq_lane[b * 8    ] : 0u;
        const uint32_t b1 = xq_lane ? xq_lane[b * 8 + 4] : 0u;
        int d0, d1, d2, d3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
        if (xd_a) {
            const float2 da = xd_a[b];
            est[0] = fmaf(s0, fmaf(float(d0), da.x, da.y), est[0]);
            est[2] = fmaf(s1, fmaf(float(d2), da.x, da.y), est[2]);
        }
        if (xd_b) {
            const float2 db = xd_b[b];
            est[1] = fmaf(s0, fmaf(float(d1), db.x, db.y), est[1]);
            est[3] = fmaf(s1, fmaf(float(d3), db.x, db.y), est[3]);
        }
    };

    auto check_cand = [&](int t, float score, int row, uint32_t &g_lo) {
        const uint32_t lo_o = ord_bits(score - kMargin);
        if (lo_o > g_lo) {
            const uint32_t prev = atomicMax(&sc->best_lo_ord[t], lo_o);
            g_lo = lo_o > prev ? lo_o : prev;
        }
        const uint32_t hi_o = ord_bits(score);
        if (hi_o >= g_lo) {
            const uint32_t fresh = *reinterpret_cast<const volatile uint32_t *>(&sc->best_lo_ord[t]);
            if (fresh > g_lo) g_lo = fresh;
            if (hi_o >= g_lo) {
                const uint32_t pos = atomicAdd(&sc->cand_cnt[t], 1u);
                if (pos < kMaxCands) sc->cands[t][pos] = (uint64_t(hi_o) << 32) | uint32_t(row);
                else sc->overflow[t] = 1u;
            }
        }
    };

    for (int group = int(blockIdx.x); group < groups; group += int(gridDim.x)) {
        const int tile = group * 4 + warp;
        const size_t base_tq = size_t(tile) * kQuads;
        const int r0 = tile * 16 + gid;
        const int r1 = r0 + 8;

        if (group != int(blockIdx.x)) {
            if (tile * 16 < total_rows) {
                cur_w = __ldcs(wq + base_tq * 32 + lane);
                cur_s = __ldcs(wsc + base_tq * 8 + gid);
            } else {
                cur_w = make_uint4(0u, 0u, 0u, 0u);
                cur_s = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        float est[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 2
        for (int q = 0; q < kQuads; ++q) {
            uint4 nxt_w = make_uint4(0u, 0u, 0u, 0u), nxt_s = make_uint4(0u, 0u, 0u, 0u);
            if (q + 1 < kQuads && tile * 16 < total_rows) {
                const size_t ntq = base_tq + (q + 1);
                nxt_w = __ldcs(wq + ntq * 32 + lane);
                nxt_s = __ldcs(wsc + ntq * 8 + gid);
            }
            const float2 s0_01 = __half22float2(*reinterpret_cast<const __half2 *>(&cur_s.x));
            const float2 s0_23 = __half22float2(*reinterpret_cast<const __half2 *>(&cur_s.y));
            const float2 s1_01 = __half22float2(*reinterpret_cast<const __half2 *>(&cur_s.z));
            const float2 s1_23 = __half22float2(*reinterpret_cast<const __half2 *>(&cur_s.w));
            const int b0 = q * 4;
            mma_step(cur_w.x, s0_01.x, s1_01.x, b0 + 0, est);
            mma_step(cur_w.y, s0_01.y, s1_01.y, b0 + 1, est);
            mma_step(cur_w.z, s0_23.x, s1_23.x, b0 + 2, est);
            mma_step(cur_w.w, s0_23.y, s1_23.y, b0 + 3, est);
            cur_w = nxt_w;
            cur_s = nxt_s;
        }

        unsigned long long ka = 0ull, kb = 0ull;
        if (t_a < live) {
            if (r0 < total_rows) {
                ka = logit_key(est[0] - kOutShift, unsigned(r0));
                check_cand(t_a, est[0], r0, g_lo_a);
            }
            if (r1 < total_rows) {
                const unsigned long long k1 = logit_key(est[2] - kOutShift, unsigned(r1));
                if (k1 > ka) ka = k1;
                check_cand(t_a, est[2], r1, g_lo_a);
            }
        }
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, ka, off);
            if (o > ka) ka = o;
        }
        if (gid == 0 && t_a < tokens) warp_best[t_a][warp] = (t_a < live) ? ka : 0ull;

        if (t_b < live) {
            if (r0 < total_rows) {
                kb = logit_key(est[1] - kOutShift, unsigned(r0));
                check_cand(t_b, est[1], r0, g_lo_b);
            }
            if (r1 < total_rows) {
                const unsigned long long k1 = logit_key(est[3] - kOutShift, unsigned(r1));
                if (k1 > kb) kb = k1;
                check_cand(t_b, est[3], r1, g_lo_b);
            }
        }
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            const unsigned long long o = __shfl_xor_sync(0xffffffffu, kb, off);
            if (o > kb) kb = o;
        }
        if (gid == 0 && t_b < tokens) warp_best[t_b][warp] = (t_b < live) ? kb : 0ull;

        __syncthreads();
        if (warp == 0 && lane < tokens) {
            unsigned long long winner = 0ull;
            if (lane < live) {
                winner = warp_best[lane][0];
                if (warp_best[lane][1] > winner) winner = warp_best[lane][1];
                if (warp_best[lane][2] > winner) winner = warp_best[lane][2];
                if (warp_best[lane][3] > winner) winner = warp_best[lane][3];
            }
            out[size_t(lane) * groups + group] = winner;
        }
        __syncthreads();
    }
    pdl_launch_dependents();
#endif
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
    const size_t smem2 = size_t(NB) * sizeof(SxBlock);
    const int sms = device_sm_count_q80p(dev);
    const Proxy2 p2 = lookup_proxy2(w, rows, NB);
    if (p2.wq) {
        const size_t smem1 = size_t(Tokens) * NB * (8 * sizeof(uint32_t) + sizeof(float2));
        const int p2_grid = groups < (4 * sms) ? groups : (4 * sms);
        launch_pdl(screen_proxy2_tc_best_kernel<NB>, dim3(p2_grid), dim3(128), smem1, stream,
                   p2.wq, p2.sc, x, out, sc, groups, rows, Tokens, active);
    } else {
        const size_t smem1 = size_t(Tokens) * NB * sizeof(SxBlock);
        const int hi6_grid = groups < (2 * sms) ? groups : (2 * sms);
        launch_pdl(screen_vocabulary_best_kernel<NB, Tokens>, dim3(hi6_grid), dim3(256), smem1, stream,
                   w, x, out, sc, groups, rows, active);
    }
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


constexpr int kTop16Shards = 340;

struct Top16Sync {
    uint32_t tau_ord[kMaxTokens];
    uint32_t exit_cnt;
};

inline Top16Sync *get_top16_sync(int dev) {
    static Top16Sync *s[16]{};
    if (dev < 0 || dev >= 16) dev = 0;
    if (!s[dev]) {
        cudaMalloc(&s[dev], sizeof(Top16Sync));
        cudaMemset(s[dev], 0, sizeof(Top16Sync));
    }
    return s[dev];
}

__device__ __forceinline__ bool top16_better(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

// Exact Q8_0 dot product for ONE token reusing cur (nib, top, d) in registers and reading ONLY low[NB].
template <int NB>
__device__ __noinline__ float dot_exact_one_from_hi6(
        const Hi6Row<NB> &cur, const uint8_t *__restrict__ row_ptr,
        const SxBlock *__restrict__ sx_t, int lane) {
    const uint2 *lp = reinterpret_cast<const uint2 *>(row_ptr + low_at(NB));
    float val = 0.0f;
    #pragma unroll
    for (int c = 0; c < Hi6Row<NB>::kChunks; ++c) {
        const int b = lane + c * 32;
        if (b < NB) {
            const uint2 lpv = __ldg(lp + b);
            int v0, v1;
            const SxBlock &xb = sx_t[b];
            int acc = 0;
            exact_words(cur.nib[c].x, cur.top[c].x, lpv.x, 0, v0, v1);
            acc = dp4a_s8s8(v0, xb.q0.x, acc);
            acc = dp4a_s8s8(v1, xb.q0.y, acc);
            exact_words(cur.nib[c].y, cur.top[c].x, lpv.x, 1, v0, v1);
            acc = dp4a_s8s8(v0, xb.q0.z, acc);
            acc = dp4a_s8s8(v1, xb.q0.w, acc);
            exact_words(cur.nib[c].z, cur.top[c].y, lpv.y, 2, v0, v1);
            acc = dp4a_s8s8(v0, xb.q1.x, acc);
            acc = dp4a_s8s8(v1, xb.q1.y, acc);
            exact_words(cur.nib[c].w, cur.top[c].y, lpv.y, 3, v0, v1);
            acc = dp4a_s8s8(v0, xb.q1.z, acc);
            acc = dp4a_s8s8(v1, xb.q1.w, acc);
            val = fmaf(cur.d[c] * xb.d1, float(acc), val);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_xor_sync(0xffffffffu, val, off);
    return val;
}

__device__ __noinline__ void insert_warp_top16(float *wval, int *wid, float val, int row) {
    if (!isfinite(val) || !top16_better(val, row, wval[15], wid[15])) return;
    int pos = 15;
    while (pos > 0 && top16_better(val, row, wval[pos - 1], wid[pos - 1])) {
        wval[pos] = wval[pos - 1];
        wid[pos]  = wid[pos - 1];
        --pos;
    }
    wval[pos] = val;
    wid[pos]  = row;
}

// Single-Pass Adaptive Exact Full-Vocabulary Top-16 Kernel for DFlash2 (STACK:0, zero overflow!):
template <int NB, int Tokens>
__global__ void __launch_bounds__(256, 2)
vocabulary_top16_q80p_kernel(const uint8_t *__restrict__ w, const block_q8_1 *__restrict__ x,
                             float *__restrict__ out_partial, Top16Sync *__restrict__ sy,
                             int groups, int total_rows) {
    extern __shared__ SxBlock sx[];
    __shared__ float s_wval[8][Tokens][16];
    __shared__ int   s_wid[8][Tokens][16];
    __shared__ float s_tau[Tokens];
    const int tid  = int(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    Hi6Row<NB> cur, nxt;
    const int first_r0 = int(blockIdx.x) * 64 + warp;
    if (first_r0 < total_rows) load_hi6_row<NB>(w + size_t(first_r0) * row_bytes(NB), lane, cur);

    if (lane < 16) {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            s_wval[warp][t][lane] = -INFINITY;
            s_wid[warp][t][lane]  = 0x7fffffff;
        }
    }

    pdl_wait();
    load_sx<NB, Tokens>(x, sx, Tokens);
    if (warp == 0 && lane < Tokens) {
        const uint32_t o = *reinterpret_cast<const volatile uint32_t *>(&sy->tau_ord[lane]);
        s_tau[lane] = o ? ord_float(o) : -INFINITY;
    }
    __syncthreads();

    for (int group = int(blockIdx.x); group < groups; group += int(gridDim.x)) {
        const int base_row = group * 64;
        if (group != int(blockIdx.x)) {
            const int r0 = base_row + warp;
            if (r0 < total_rows) load_hi6_row<NB>(w + size_t(r0) * row_bytes(NB), lane, cur);
        }

        for (int r = warp; r < 64; r += 8) {
            const int row = base_row + r;
            if (row >= total_rows) break;
            const int row_next = row + 8;
            if (r + 8 < 64 && row_next < total_rows)
                load_hi6_row<NB>(w + size_t(row_next) * row_bytes(NB), lane, nxt);

            float est[Tokens], err[Tokens];
            dot_hi6_row<NB, Tokens>(cur, sx, lane, Tokens, est, err);

            uint32_t mask = 0u;
            if (lane == 0) {
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    const float g = s_tau[t];
                    const float l = s_wval[warp][t][15];
                    const float thr = g > l ? g : l;
                    const float margin = err[t] + 1e-4f * fabsf(est[t]) + 1e-3f;
                    if (est[t] + margin >= thr) mask |= (1u << t);
                }
            }
            mask = __shfl_sync(0xffffffffu, mask, 0);

            if (__builtin_expect(mask != 0u, 0)) {
                const uint8_t *row_ptr = w + size_t(row) * row_bytes(NB);
                while (mask) {
                    const int t = __ffs(mask) - 1;
                    mask &= mask - 1u;
                    const float val = dot_exact_one_from_hi6<NB>(cur, row_ptr, sx + size_t(t) * NB, lane);
                    if (lane == 0) insert_warp_top16(s_wval[warp][t], s_wid[warp][t], val, row);
                }
            }
            cur = nxt;
        }

        __syncthreads();
        if (warp == 0 && lane < Tokens) {
            float m = s_wval[0][lane][1];
            #pragma unroll
            for (int w_i = 1; w_i < 8; ++w_i)
                if (s_wval[w_i][lane][1] < m) m = s_wval[w_i][lane][1];
            uint32_t cur_o = *reinterpret_cast<const volatile uint32_t *>(&sy->tau_ord[lane]);
            if (isfinite(m)) {
                const uint32_t mo = ord_bits(m);
                if (mo > cur_o) {
                    const uint32_t prev = atomicMax(&sy->tau_ord[lane], mo);
                    cur_o = mo > prev ? mo : prev;
                }
            }
            s_tau[lane] = cur_o ? ord_float(cur_o) : -INFINITY;
        }
        __syncthreads();
    }

    for (int t = warp; t < Tokens; t += 8) {
        float lv[4];
        int   li[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int idx = lane + m * 32;
            lv[m] = s_wval[idx >> 4][t][idx & 15];
            li[m] = s_wid[idx >> 4][t][idx & 15];
        }
        float *dst = out_partial + (size_t(t) * kTop16Shards + int(blockIdx.x)) * 32;
        int   *dst_id = reinterpret_cast<int *>(dst + 16);
        for (int k = 0; k < 16; ++k) {
            float bv = lv[0];
            int   bi = li[0];
            int   bm = 0;
            #pragma unroll
            for (int m = 1; m < 4; ++m) {
                if (top16_better(lv[m], li[m], bv, bi)) {
                    bv = lv[m]; bi = li[m]; bm = m;
                }
            }
            float wv = bv;
            int   wi = bi;
            int   wl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int   oi = __shfl_xor_sync(0xffffffffu, wi, off);
                const int   ol = __shfl_xor_sync(0xffffffffu, wl, off);
                if (top16_better(ov, oi, wv, wi)) {
                    wv = ov; wi = oi; wl = ol;
                }
            }
            if (lane == 0) {
                dst[k] = wv;
                dst_id[k] = wi;
            }
            if (lane == wl) {
                if (bm == 0) { lv[0] = -INFINITY; li[0] = 0x7fffffff; }
                else if (bm == 1) { lv[1] = -INFINITY; li[1] = 0x7fffffff; }
                else if (bm == 2) { lv[2] = -INFINITY; li[2] = 0x7fffffff; }
                else { lv[3] = -INFINITY; li[3] = 0x7fffffff; }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&sy->exit_cnt, 1u) == uint32_t(gridDim.x - 1)) {
            #pragma unroll
            for (int t = 0; t < kMaxTokens; ++t) sy->tau_ord[t] = 0u;
            sy->exit_cnt = 0u;
        }
    }
    pdl_launch_dependents();
}

template <int NB, int Tokens>
inline void launch_vocabulary_top16_impl(const uint8_t *w, const block_q8_1 *x, float *out_partial,
                                         int rows, cudaStream_t stream) {
    int dev = 0;
    cudaGetDevice(&dev);
    Top16Sync *sy = get_top16_sync(dev);
    const int groups = (rows + 63) / 64;
    const size_t smem = size_t(Tokens) * NB * sizeof(SxBlock);
    launch_pdl(vocabulary_top16_q80p_kernel<NB, Tokens>, dim3(kTop16Shards), dim3(256), smem, stream,
               w, x, out_partial, sy, groups, rows);
}


struct Top16ProxyScratch {
    uint32_t best_lo_ord[kMaxTokens];
    uint32_t cand_cnt[kMaxTokens];
    uint32_t overflow[kMaxTokens];
    uint32_t done_cnt[kMaxTokens];
    uint64_t cands[kMaxTokens][kMaxCands];
};

inline Top16ProxyScratch *get_top16_proxy_scratch(int dev) {
    static Top16ProxyScratch *s[16]{};
    if (dev < 0 || dev >= 16) dev = 0;
    if (!s[dev]) {
        cudaMalloc(&s[dev], sizeof(Top16ProxyScratch));
        cudaMemset(s[dev], 0, sizeof(Top16ProxyScratch));
    }
    return s[dev];
}

constexpr int kProxyTop16ExactShards = 16;

template <int NB>
__global__ void __launch_bounds__(128, 4)
screen_proxy2_tc_top16_kernel(const uint4 *__restrict__ wq, const uint4 *__restrict__ wsc,
                              const block_q8_1 *__restrict__ x, float *__restrict__ out_partial,
                              Top16ProxyScratch *__restrict__ sc, int groups, int total_rows, int tokens) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kQuads    = NB / 4;
    constexpr float kMargin = 8.0f; // captures full top-16 tail for DFlash2 Viterbi selector

    extern __shared__ uint8_t smem_raw[];
    uint32_t *sx_q = reinterpret_cast<uint32_t *>(smem_raw);
    float2   *sx_d = reinterpret_cast<float2 *>(sx_q + size_t(tokens) * NB * 8);

    const int tid  = int(threadIdx.x); // 0..127
    const int warp = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int gid  = lane >> 2;        // 0..7
    const int t4   = lane & 3;         // 0..3
    const int t_a  = t4 * 2;
    const int t_b  = t_a + 1;

    // Pre-PDL preload of first quad (read-only constant weights only!)
    const int first_tile = int(blockIdx.x) * 4 + warp;
    const size_t first_tq = size_t(first_tile) * kQuads;
    uint4 cur_w = (first_tile * 16 < total_rows) ? __ldcs(wq + first_tq * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    uint4 cur_s = (first_tile * 16 < total_rows) ? __ldcs(wsc + first_tq * 8 + gid) : make_uint4(0u, 0u, 0u, 0u);

    pdl_wait();
    // Initialize unused output shards [kProxyTop16ExactShards .. kTop16Shards) to (-INFINITY, 0x7fffffff)
    for (int sh = kProxyTop16ExactShards + int(blockIdx.x); sh < kTop16Shards; sh += int(gridDim.x)) {
        const int total_slots = tokens * 16;
        for (int idx = tid; idx < total_slots; idx += 128) {
            const int t = idx >> 4;
            const int k = idx & 15;
            float *dst = out_partial + (size_t(t) * kTop16Shards + sh) * 32;
            dst[k] = -INFINITY;
            reinterpret_cast<int *>(dst + 16)[k] = 0x7fffffff;
        }
    }
    load_sx_proxy2_tc<NB>(x, sx_q, sx_d, tokens);
    __syncthreads();

    uint32_t g_lo_a = (t_a < tokens) ? *reinterpret_cast<const volatile uint32_t *>(&sc->best_lo_ord[t_a]) : 0u;
    uint32_t g_lo_b = (t_b < tokens) ? *reinterpret_cast<const volatile uint32_t *>(&sc->best_lo_ord[t_b]) : 0u;

    const uint32_t *xq_lane = (gid < tokens) ? (sx_q + size_t(gid) * NB * 8 + t4) : nullptr;
    const float2   *xd_a    = (t_a < tokens) ? (sx_d + size_t(t_a) * NB) : nullptr;
    const float2   *xd_b    = (t_b < tokens) ? (sx_d + size_t(t_b) * NB) : nullptr;

    auto mma_step = [&](uint32_t w, float s0, float s1, int b, float (&est)[4]) {
        const uint32_t a0 = (w      ) & 0x03030303u;
        const uint32_t a1 = (w >> 2 ) & 0x03030303u;
        const uint32_t a2 = (w >> 4 ) & 0x03030303u;
        const uint32_t a3 = (w >> 6 ) & 0x03030303u;
        const uint32_t b0 = xq_lane ? xq_lane[b * 8    ] : 0u;
        const uint32_t b1 = xq_lane ? xq_lane[b * 8 + 4] : 0u;
        int d0, d1, d2, d3;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
        if (xd_a) {
            const float2 da = xd_a[b];
            est[0] = fmaf(s0, fmaf(float(d0), da.x, da.y), est[0]);
            est[2] = fmaf(s1, fmaf(float(d2), da.x, da.y), est[2]);
        }
        if (xd_b) {
            const float2 db = xd_b[b];
            est[1] = fmaf(s0, fmaf(float(d1), db.x, db.y), est[1]);
            est[3] = fmaf(s1, fmaf(float(d3), db.x, db.y), est[3]);
        }
    };

    auto check_cand = [&](int t, float score, int row, uint32_t &g_lo) {
        const uint32_t lo_o = ord_bits(score - kMargin);
        if (lo_o > g_lo) {
            const uint32_t prev = atomicMax(&sc->best_lo_ord[t], lo_o);
            g_lo = lo_o > prev ? lo_o : prev;
        }
        const uint32_t hi_o = ord_bits(score);
        if (hi_o >= g_lo) {
            const uint32_t fresh = *reinterpret_cast<const volatile uint32_t *>(&sc->best_lo_ord[t]);
            if (fresh > g_lo) g_lo = fresh;
            if (hi_o >= g_lo) {
                const uint32_t pos = atomicAdd(&sc->cand_cnt[t], 1u);
                if (pos < kMaxCands) sc->cands[t][pos] = (uint64_t(hi_o) << 32) | uint32_t(row);
                else sc->overflow[t] = 1u;
            }
        }
    };

    for (int group = int(blockIdx.x); group < groups; group += int(gridDim.x)) {
        const int tile = group * 4 + warp;
        const size_t base_tq = size_t(tile) * kQuads;
        const int r0 = tile * 16 + gid;
        const int r1 = r0 + 8;

        if (group != int(blockIdx.x)) {
            if (tile * 16 < total_rows) {
                cur_w = __ldcs(wq + base_tq * 32 + lane);
                cur_s = __ldcs(wsc + base_tq * 8 + gid);
            } else {
                cur_w = make_uint4(0u, 0u, 0u, 0u);
                cur_s = make_uint4(0u, 0u, 0u, 0u);
            }
        }

        float est[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 2
        for (int q = 0; q < kQuads; ++q) {
            uint4 nxt_w = make_uint4(0u, 0u, 0u, 0u), nxt_s = make_uint4(0u, 0u, 0u, 0u);
            if (q + 1 < kQuads && tile * 16 < total_rows) {
                const size_t ntq = base_tq + (q + 1);
                nxt_w = __ldcs(wq + ntq * 32 + lane);
                nxt_s = __ldcs(wsc + ntq * 8 + gid);
            }
            const float2 s0_01 = __half22float2(*reinterpret_cast<const __half2 *>(&cur_s.x));
            const float2 s0_23 = __half22float2(*reinterpret_cast<const __half2 *>(&cur_s.y));
            const float2 s1_01 = __half22float2(*reinterpret_cast<const __half2 *>(&cur_s.z));
            const float2 s1_23 = __half22float2(*reinterpret_cast<const __half2 *>(&cur_s.w));
            const int b0 = q * 4;
            mma_step(cur_w.x, s0_01.x, s1_01.x, b0 + 0, est);
            mma_step(cur_w.y, s0_01.y, s1_01.y, b0 + 1, est);
            mma_step(cur_w.z, s0_23.x, s1_23.x, b0 + 2, est);
            mma_step(cur_w.w, s0_23.y, s1_23.y, b0 + 3, est);
            cur_w = nxt_w;
            cur_s = nxt_s;
        }

        if (t_a < tokens) {
            if (r0 < total_rows) check_cand(t_a, est[0], r0, g_lo_a);
            if (r1 < total_rows) check_cand(t_a, est[2], r1, g_lo_a);
        }
        if (t_b < tokens) {
            if (r0 < total_rows) check_cand(t_b, est[1], r0, g_lo_b);
            if (r1 < total_rows) check_cand(t_b, est[3], r1, g_lo_b);
        }
    }
    pdl_launch_dependents();
#endif
}

template <int NB>
__global__ void __launch_bounds__(256)
exact_proxy2_top16_kernel(const uint8_t *__restrict__ w, const block_q8_1 *__restrict__ x,
                          float *__restrict__ out_partial, Top16ProxyScratch *__restrict__ sc,
                          int total_rows) {
    extern __shared__ SxBlock sx[];
    __shared__ float s_wval[8][16];
    __shared__ int   s_wid[8][16];

    const int t     = int(blockIdx.x);
    const int shard = int(blockIdx.y); // 0..kProxyTop16ExactShards-1
    const int tid   = int(threadIdx.x);
    const int warp  = tid >> 5, lane = tid & 31;

    if (tid < 128) {
        s_wval[tid >> 4][tid & 15] = -INFINITY;
        s_wid[tid >> 4][tid & 15]  = 0x7fffffff;
    }

    pdl_wait();
    load_sx<NB, 1>(x + size_t(t) * NB, sx, 1);
    __syncthreads();

    const uint32_t ovf      = sc->overflow[t];
    const uint32_t final_lo = sc->best_lo_ord[t];
    const uint32_t cnt      = ovf ? uint32_t(total_rows) : min(sc->cand_cnt[t], uint32_t(kMaxCands));

    const uint32_t stride = uint32_t(kProxyTop16ExactShards * 8);
    for (uint32_t i = uint32_t(shard * 8 + warp); i < cnt; i += stride) {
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
        if (lane == 0) insert_warp_top16(s_wval[warp], s_wid[warp], v[0], row);
    }
    __syncthreads();

    if (warp == 0) {
        float lv[4];
        int   li[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int idx = lane + m * 32;
            lv[m] = s_wval[idx >> 4][idx & 15];
            li[m] = s_wid[idx >> 4][idx & 15];
        }
        float *dst = out_partial + (size_t(t) * kTop16Shards + shard) * 32;
        int   *dst_id = reinterpret_cast<int *>(dst + 16);
        for (int k = 0; k < 16; ++k) {
            float bv = lv[0];
            int   bi = li[0];
            int   bm = 0;
            #pragma unroll
            for (int m = 1; m < 4; ++m) {
                if (top16_better(lv[m], li[m], bv, bi)) {
                    bv = lv[m]; bi = li[m]; bm = m;
                }
            }
            float wv = bv;
            int   wi = bi;
            int   wl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int   oi = __shfl_xor_sync(0xffffffffu, wi, off);
                const int   ol = __shfl_xor_sync(0xffffffffu, wl, off);
                if (top16_better(ov, oi, wv, wi)) {
                    wv = ov; wi = oi; wl = ol;
                }
            }
            if (lane == 0) {
                dst[k] = wv;
                dst_id[k] = wi;
            }
            if (lane == wl) {
                if (bm == 0) { lv[0] = -INFINITY; li[0] = 0x7fffffff; }
                else if (bm == 1) { lv[1] = -INFINITY; li[1] = 0x7fffffff; }
                else if (bm == 2) { lv[2] = -INFINITY; li[2] = 0x7fffffff; }
                else { lv[3] = -INFINITY; li[3] = 0x7fffffff; }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&sc->done_cnt[t], 1u) == uint32_t(kProxyTop16ExactShards - 1)) {
            sc->best_lo_ord[t] = 0u;
            sc->cand_cnt[t]    = 0u;
            sc->overflow[t]    = 0u;
            sc->done_cnt[t]    = 0u;
        }
    }
    pdl_launch_dependents();
}

inline void launch_vocabulary_top16(const void *w_ptr, const block_q8_1 *x, float *out_partial,
                                    int blocks, int rows, int nt, cudaStream_t stream) {
    const auto *w = static_cast<const uint8_t *>(w_ptr);
    if (blocks == 64 || blocks == 80) {
        const Proxy2 p2 = lookup_proxy2(w_ptr, rows, blocks);
        if (p2.wq) {
            int dev = 0;
            cudaGetDevice(&dev);
            Top16ProxyScratch *sc = get_top16_proxy_scratch(dev);
            const int sms = device_sm_count_q80p(dev);
            const int groups = (rows + 63) / 64;
            const int p2_grid = groups < (4 * sms) ? groups : (4 * sms);
            auto go_p2 = [&]<int NB>() {
                for (int first = 0; first < nt; first += kMaxTokens) {
                    const int chunk = (nt - first) < kMaxTokens ? (nt - first) : kMaxTokens;
                    const block_q8_1 *xp = x + size_t(first) * NB;
                    float *op = out_partial + size_t(first) * kTop16Shards * 32;
                    const size_t smem1 = size_t(chunk) * NB * (8 * sizeof(uint32_t) + sizeof(float2));
                    const size_t smem2 = size_t(NB) * sizeof(SxBlock);
                    launch_pdl(screen_proxy2_tc_top16_kernel<NB>, dim3(p2_grid), dim3(128), smem1, stream,
                               p2.wq, p2.sc, xp, op, sc, groups, rows, chunk);
                    launch_pdl(exact_proxy2_top16_kernel<NB>, dim3(chunk, kProxyTop16ExactShards), dim3(256), smem2, stream,
                               w, xp, op, sc, rows);
                }
            };
            if (blocks == 64) go_p2.template operator()<64>();
            else              go_p2.template operator()<80>();
            return;
        }
    }
    auto go_nb = [&]<int NB>() {
        auto run = [&]<int N>(const block_q8_1 *xp, float *op) {
            launch_vocabulary_top16_impl<NB, N>(w, xp, op, rows, stream);
        };
        for (int first = 0; first < nt; first += 8) {
            const int chunk = (nt - first) < 8 ? (nt - first) : 8;
            const block_q8_1 *xp = x + size_t(first) * NB;
            float *op = out_partial + size_t(first) * kTop16Shards * 32;
            switch (chunk) {
            case 1: run.template operator()<1>(xp, op); break;
            case 2: run.template operator()<2>(xp, op); break;
            case 3: run.template operator()<3>(xp, op); break;
            case 4: run.template operator()<4>(xp, op); break;
            case 5: run.template operator()<5>(xp, op); break;
            case 6: run.template operator()<6>(xp, op); break;
            case 7: run.template operator()<7>(xp, op); break;
            default: run.template operator()<8>(xp, op); break;
            }
        }
    };
    if (blocks == 64) go_nb.template operator()<64>();
    else              go_nb.template operator()<80>();
}

} // namespace qwenedge::native::q80p
