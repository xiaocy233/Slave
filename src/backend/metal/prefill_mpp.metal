#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

constant bool FC_COOP_K4 [[function_constant(0)]];
constant bool sm_fc_coop_k4 = is_function_constant_defined(FC_COOP_K4) ? FC_COOP_K4 : true;

static inline half sm_hsat(float v) {
    return half(clamp(v, -65504.0f, 65504.0f));
}
static inline half4 sm_hsat4(float4 v) {
    return half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
}

// ---- 0. Runtime COOP_K4 layout probe ------------------------------------------------------------------------------
template <int TM, int TN, int TK>
kernel void sm_coop_layout(device int *out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
#ifdef SM_SSD_ROW_V
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
#else
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
#endif
    matmul2d<desc, execution_simdgroup> op;
    auto r = op.template get_right_input_cooperative_tensor<half, half, float>();
    for (uint16_t i = 0; i < r.get_capacity() && i < 128; ++i) {
        auto ix = r.get_multidimensional_index(i);
        device int *o = out + (uint(lane) * 128u + uint(i)) * 4u;
        o[0] = ix[0];
        o[1] = ix[1];
        o[2] = int(r.get_capacity());
        o[3] = 0;
    }
}
template [[host_name("sm_coop_layout_16_64_32")]] kernel decltype(sm_coop_layout<16, 64, 32>) sm_coop_layout<16, 64, 32>;
template [[host_name("sm_coop_layout_16_32_32")]] kernel decltype(sm_coop_layout<16, 32, 32>) sm_coop_layout<16, 32, 32>;
template [[host_name("sm_coop_layout_16_16_32")]] kernel decltype(sm_coop_layout<16, 16, 32>) sm_coop_layout<16, 16, 32>;
template [[host_name("sm_coop_layout_32_16_32")]] kernel decltype(sm_coop_layout<32, 16, 32>) sm_coop_layout<32, 16, 32>;
template [[host_name("sm_coop_layout_32_32_32")]] kernel decltype(sm_coop_layout<32, 32, 32>) sm_coop_layout<32, 32, 32>;

// ---- 1. QSA Sparse Flash Attention via Metal 4 MPP matmul2d -------------------------------------------------------
kernel void sm_qsa_flash_mpp(device float *out [[buffer(0)]],
                             device const float *q [[buffer(1)]],
                             device const half *k_cache [[buffer(2)]],
                             device const half *v_cache [[buffer(3)]],
                             device const int *sel_ids [[buffer(4)]],
                             constant uint *a [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int QCH = 64;
#ifdef SM_SSD_ROW_V
    // The SSD host selects this variant only for eight query heads.
    // The MPP operation retains its 16-row tile, but tensor extents,
    // threadgroup storage and softmax work cover only the active rows.
    constexpr int ActiveHeads = 8;
#else
    constexpr int ActiveHeads = 16;
#endif
    uint g = tg.x, row = tg.y;
    uint n_rows = a[0], n_sel = a[1], q_s1 = a[2], q_s2 = a[3];
    uint k_s1 = a[4], k_s2 = a[5], v_s1 = a[6], v_s2 = a[7];
    float scale = as_type<float>(a[8]);
    uint kv_heads = a[9], gqa = a[10];
    if (g >= kv_heads || row >= n_rows) return;

    threadgroup half  sq[ActiveHeads * 256];
    threadgroup float sp[4][ActiveHeads * QCH];
    threadgroup half  p[ActiveHeads * QCH];
    threadgroup int   cid[QCH];
    threadgroup float fac[16], lsum[16], mrun[16];

    for (uint idx4 = tid; idx4 < ActiveHeads * 64; idx4 += 128) {
        uint h = idx4 >> 6;
        uint c4 = idx4 & 63u;
        float4 q4 = 0.0f;
        if (h < gqa) {
            device const float *qh = q + size_t(row) * q_s2 + size_t(g * gqa + h) * q_s1;
            q4 = ((device const float4 *)qh)[c4] * scale;
        }
        ((threadgroup half4 *)sq)[idx4] = sm_hsat4(q4);
    }
    if (tid < 16) {
        mrun[tid] = -INFINITY;
        lsum[tid] = 0.0f;
        fac[tid] = 0.0f;
    }

    constexpr auto dS = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
#ifdef SM_SSD_ROW_V
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
#else
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
#endif
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sq, dextents<int32_t, 2>(256, ActiveHeads));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, ActiveHeads));
    auto rv = opO.template get_right_input_cooperative_tensor<half, half, float>();
    auto tPh = tP.template slice<32, ActiveHeads>(0, 0);
    auto acc = opO.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    auto tot = opO.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) tot[i] = 0.0f;
    }

    const int d0 = int(sg) * 64;
    for (uint c0 = 0; c0 < n_sel; c0 += QCH) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QCH) {
            uint idx = c0 + tid;
            cid[tid] = idx < n_sel ? sel_ids[size_t(row) * n_sel + idx] : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cid[0] < 0) break;

        // 1. S partial over this simdgroup's 64 dims (d0 .. d0 + 63)
        {
            auto rk = opS.template get_right_input_cooperative_tensor<half, half, float>();
            auto tA = tQ.template slice<32, ActiveHeads>(d0, 0);
            auto s = opS.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i) {
                if (s.is_valid_element(i)) s[i] = 0.0f;
            }
            for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
                if (!sm_fc_coop_k4) {
                    for (uint16_t i = 0; i < rk.get_capacity(); ++i) {
                        const auto ix = rk.get_multidimensional_index(i);
                        const int k = k0 + ix[0], kv_pos = cid[ix[1]];
                        rk[i] = kv_pos >= 0 ? k_cache[size_t(kv_pos) * k_s2 + size_t(g) * k_s1 + uint(k)] : half(0.0h);
                    }
                } else {
#pragma clang loop unroll(full)
                    for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                        const auto ix = rk.get_multidimensional_index(i);
                        const int k = k0 + ix[0], kv_pos = cid[ix[1]];
#ifdef SM_SSD_ROW_V
                        // Padded scores are masked before softmax. Give every
                        // lane a legal address so the gather can issue together.
                        device const half *kp = k_cache + size_t(max(kv_pos, 0)) * k_s2 + size_t(g) * k_s1 + uint(k);
                        half4 w = *(device const half4 *)kp;
#else
                        half4 w = half4(0.0h);
                        if (kv_pos >= 0) {
                            device const half *kp = k_cache + size_t(kv_pos) * k_s2 + size_t(g) * k_s1 + uint(k);
                            w = *(device const half4 *)kp;
                        }
#endif
                        rk[i] = w.x; rk[i + 1] = w.y; rk[i + 2] = w.z; rk[i + 3] = w.w;
                    }
                }
                tA = tQ.template slice<32, ActiveHeads>(k0, 0);
                opS.run(tA, rk, s);
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg], dextents<int32_t, 2>(QCH, ActiveHeads));
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Parallel 4-warp x 32-lane online softmax over QCH = 64 cells
        int id0 = cid[lane], id1 = cid[lane + 32];
        for (uint h = sg; h < ActiveHeads; h += 4) {
            uint q0 = h * QCH + lane, q1 = q0 + 32;
            if (h < gqa) {
                float s0 = id0 >= 0 ? ((sp[0][q0] + sp[1][q0]) + (sp[2][q0] + sp[3][q0])) : -INFINITY;
                float s1 = id1 >= 0 ? ((sp[0][q1] + sp[1][q1]) + (sp[2][q1] + sp[3][q1])) : -INFINITY;
                float m_prev = mrun[h];
                float m_cur = simd_max(max(s0, s1));
                float m_new = max(m_prev, m_cur);
                float f = m_new > -INFINITY ? exp(m_prev - m_new) : 0.0f;
                float e0 = (id0 >= 0 && m_new > -INFINITY) ? exp(s0 - m_new) : 0.0f;
                float e1 = (id1 >= 0 && m_new > -INFINITY) ? exp(s1 - m_new) : 0.0f;
                float l_add = simd_sum(e0 + e1);
                p[q0] = half(e0);
                p[q1] = half(e1);
                if (lane == 0) {
                    mrun[h] = m_new;
                    lsum[h] = lsum[h] * f + l_add;
                    fac[h] = f;
                }
            } else {
                p[q0] = half(0.0h);
                p[q1] = half(0.0h);
                if (lane == 0) fac[h] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. P @ V over this simdgroup's 64 dims (two K=32 steps) and online rescaling
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (int cs = 0; cs < QCH; cs += 32) {
#ifdef SM_SSD_ROW_V
            // A row-major right operand groups four adjacent features of
            // one selected value. The host checks this MPP layout at load.
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rv.get_capacity(); i += 4) {
                const auto ix = rv.get_multidimensional_index(i);
                const int kv_pos = cid[cs + ix[1]];
                // A zero probability alone would not mask a non-finite V.
                device const half *vp = v_cache + size_t(max(kv_pos, 0)) * v_s2 + size_t(g) * v_s1;
                half4 w = select(half4(0), *(device const half4 *)(vp + d0 + ix[0]), bool4(kv_pos >= 0));
                rv[i] = w.x; rv[i+1] = w.y; rv[i+2] = w.z; rv[i+3] = w.w;
            }
#else
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rv.get_capacity(); ++i) {
                const auto ix = rv.get_multidimensional_index(i);
                const int c = cs + ix[0], d = d0 + ix[1], kv_pos = cid[c];
                rv[i] = kv_pos >= 0 ? v_cache[size_t(kv_pos) * v_s2 + size_t(g) * v_s1 + uint(d)] : half(0.0h);
            }
#endif
            tPh = tP.template slice<32, ActiveHeads>(cs, 0);
            opO.run(tPh, rv, acc);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);
            const uint h = uint(ix[1]), d = uint(d0 + ix[0]);
            if (h < gqa) {
                const float ls = lsum[h];
                out[(size_t(row) * (kv_heads * gqa) + size_t(g * gqa + h)) * 256 + d] =
                    ls > 0.0f ? (tot[i] / ls) : 0.0f;
            }
        }
    }
}

#ifdef SM_SSD_ROW_V
kernel void sm_qsa_flash_mpp_q8(device float *out [[buffer(0)]],
                                device const float *q [[buffer(1)]],
                                device const char *k_cache [[buffer(2)]],
                                device const char *v_cache [[buffer(3)]],
                                device const int *sel_ids [[buffer(4)]],
                                constant uint *a [[buffer(5)]],
                                device const float2 *scales [[buffer(6)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int QCH = 64;
    constexpr int ActiveHeads = 8;
    uint g = tg.x, row = tg.y;
    uint n_rows = a[0], n_sel = a[1], q_s1 = a[2], q_s2 = a[3];
    uint k_s1 = a[4], k_s2 = a[5], v_s1 = a[6], v_s2 = a[7];
    float scale = as_type<float>(a[8]);
    uint kv_heads = a[9], gqa = a[10];
    if (g >= kv_heads || row >= n_rows) return;

    threadgroup half  sq[ActiveHeads * 256];
    threadgroup float sp[4][ActiveHeads * QCH];
    threadgroup half  p[ActiveHeads * QCH];
    threadgroup int   cid[QCH];
    threadgroup float fac[16], lsum[16], mrun[16];

    for (uint idx4 = tid; idx4 < ActiveHeads * 64; idx4 += 128) {
        uint h = idx4 >> 6;
        uint c4 = idx4 & 63u;
        float4 q4 = 0.0f;
        if (h < gqa) {
            device const float *qh = q + size_t(row) * q_s2 + size_t(g * gqa + h) * q_s1;
            q4 = ((device const float4 *)qh)[c4] * scale;
        }
        ((threadgroup half4 *)sq)[idx4] = sm_hsat4(q4);
    }
    if (tid < 16) {
        mrun[tid] = -INFINITY;
        lsum[tid] = 0.0f;
        fac[tid] = 0.0f;
    }

    constexpr auto dS = matmul2d_descriptor(16, QCH, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto dO = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tQ(sq, dextents<int32_t, 2>(256, ActiveHeads));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(p, dextents<int32_t, 2>(QCH, ActiveHeads));
    auto rv = opO.template get_right_input_cooperative_tensor<half, half, float>();
    auto tPh = tP.template slice<32, ActiveHeads>(0, 0);
    auto acc = opO.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    auto tot = opO.template get_destination_cooperative_tensor<
        __tensor_ops_detail::__remove_addrspace_t<decltype(tPh)>,
        __tensor_ops_detail::__remove_addrspace_t<decltype(rv)>, float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) tot[i] = 0.0f;
    }

    const int d0 = int(sg) * 64;
    for (uint c0 = 0; c0 < n_sel; c0 += QCH) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < QCH) {
            uint idx = c0 + tid;
            cid[tid] = idx < n_sel ? sel_ids[size_t(row) * n_sel + idx] : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cid[0] < 0) break;

        {
            auto rk = opS.template get_right_input_cooperative_tensor<half, half, float>();
            auto tA = tQ.template slice<32, ActiveHeads>(d0, 0);
            auto s = opS.template get_destination_cooperative_tensor<
                __tensor_ops_detail::__remove_addrspace_t<decltype(tA)>,
                __tensor_ops_detail::__remove_addrspace_t<decltype(rk)>, float>();
            for (uint16_t i = 0; i < s.get_capacity(); ++i) {
                if (s.is_valid_element(i)) s[i] = 0.0f;
            }
            for (int k0 = d0; k0 < d0 + 64; k0 += 32) {
#pragma clang loop unroll(full)
                for (uint16_t i = 0; i < rk.get_capacity(); i += 4) {
                    const auto ix = rk.get_multidimensional_index(i);
                    const int k = k0 + ix[0], kv_pos = cid[ix[1]];
                    device const char *kp = k_cache + size_t(max(kv_pos, 0)) * k_s2 + size_t(g) * k_s1 + uint(k);
                    char4 w = *(device const char4 *)kp;
                    rk[i] = half(w.x); rk[i + 1] = half(w.y); rk[i + 2] = half(w.z); rk[i + 3] = half(w.w);
                }
                tA = tQ.template slice<32, ActiveHeads>(k0, 0);
                opS.run(tA, rk, s);
            }
            tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tS(sp[sg], dextents<int32_t, 2>(QCH, ActiveHeads));
            s.store(tS);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int id0 = cid[lane], id1 = cid[lane + 32];
        float2 sc0 = id0 >= 0 ? scales[size_t(id0) * kv_heads + g] : float2(0.0f);
        float2 sc1 = id1 >= 0 ? scales[size_t(id1) * kv_heads + g] : float2(0.0f);
        for (uint h = sg; h < ActiveHeads; h += 4) {
            uint q0 = h * QCH + lane, q1 = q0 + 32;
            if (h < gqa) {
                float s0 = id0 >= 0 ? (((sp[0][q0] + sp[1][q0]) + (sp[2][q0] + sp[3][q0])) * sc0.x) : -INFINITY;
                float s1 = id1 >= 0 ? (((sp[0][q1] + sp[1][q1]) + (sp[2][q1] + sp[3][q1])) * sc1.x) : -INFINITY;
                float m_prev = mrun[h];
                float m_cur = simd_max(max(s0, s1));
                float m_new = max(m_prev, m_cur);
                float f = m_new > -INFINITY ? exp(m_prev - m_new) : 0.0f;
                float e0 = (id0 >= 0 && m_new > -INFINITY) ? exp(s0 - m_new) : 0.0f;
                float e1 = (id1 >= 0 && m_new > -INFINITY) ? exp(s1 - m_new) : 0.0f;
                float l_add = simd_sum(e0 + e1);
                p[q0] = half(e0 * sc0.y);
                p[q1] = half(e1 * sc1.y);
                if (lane == 0) {
                    mrun[h] = m_new;
                    lsum[h] = lsum[h] * f + l_add;
                    fac[h] = f;
                }
            } else {
                p[q0] = half(0.0h);
                p[q1] = half(0.0h);
                if (lane == 0) fac[h] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) acc[i] = 0.0f;
        }
        for (int cs = 0; cs < QCH; cs += 32) {
#pragma clang loop unroll(full)
            for (uint16_t i = 0; i < rv.get_capacity(); i += 4) {
                const auto ix = rv.get_multidimensional_index(i);
                const int kv_pos = cid[cs + ix[1]];
                device const char *vp = v_cache + size_t(max(kv_pos, 0)) * v_s2 + size_t(g) * v_s1;
                char4 w = select(char4(0), *(device const char4 *)(vp + d0 + ix[0]), bool4(kv_pos >= 0));
                rv[i] = half(w.x); rv[i + 1] = half(w.y); rv[i + 2] = half(w.z); rv[i + 3] = half(w.w);
            }
            tPh = tP.template slice<32, ActiveHeads>(cs, 0);
            opO.run(tPh, rv, acc);
        }
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                tot[i] = fma(tot[i], fac[acc.get_multidimensional_index(i)[1]], acc[i]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            const auto ix = acc.get_multidimensional_index(i);
            const uint h = uint(ix[1]), d = uint(d0 + ix[0]);
            if (h < gqa) {
                const float ls = lsum[h];
                out[(size_t(row) * (kv_heads * gqa) + size_t(g * gqa + h)) * 256 + d] =
                    ls > 0.0f ? (tot[i] / ls) : 0.0f;
            }
        }
    }
}
#endif

// Gather sparse KV tiles cooperatively before QK/PV instead of fetching their
// elements through each matrix accumulator's register layout.
#ifndef SM_SSD_ROW_V

// ---- 2. Dense Prefill GEMM (act_f16 + once-per-chunk dq_f16 + zero-loop dynamic-K matmul2d) ------------------------
struct SmActF16Args {
    uint K;
    uint M;
    uint x_stride;
    uint pad;
};
kernel void sm_act_f16(device const float *x [[buffer(0)]],
                       device half *xh [[buffer(1)]],
                       constant SmActF16Args &a [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    uint c4 = gid.x, r = gid.y;
    if (r >= a.M || c4 * 4u >= a.K) return;
    float4 v = *(device const float4 *)(x + ulong(r) * a.x_stride + ulong(c4) * 4ul);
    ((device half4 *)(xh + ulong(r) * a.K))[c4] = sm_hsat4(v);
}

struct SmDqF16Args {
    uint K;
    uint N;
    uint row_bytes;
    uint pad;
};

#define SM_DEFINE_DQ_F16(SUFFIX, BLOCK_T, QK_ELEMS, DEQ_FN) \
kernel void sm_dq_f16_##SUFFIX(device const uchar *W [[buffer(0)]], \
                               device half *Wh [[buffer(1)]], \
                               constant SmDqF16Args &a [[buffer(2)]], \
                               uint2 gid [[thread_position_in_grid]]) { \
    constexpr uint IL_PER_BLK = (QK_ELEMS) / 16u; \
    uint u = gid.x, r = gid.y; \
    if (r >= a.N || u * 16u >= a.K) return; \
    uint blk_idx = u / IL_PER_BLK; \
    short il = short(u % IL_PER_BLK); \
    device const BLOCK_T *xb = (device const BLOCK_T *)(W + ulong(r) * a.row_bytes) + blk_idx; \
    float4x4 reg_f; \
    DEQ_FN(xb, il, reg_f); \
    device half4 *dst = (device half4 *)(Wh + ulong(r) * a.K + ulong(u) * 16ul); \
    dst[0] = sm_hsat4(reg_f[0]); \
    dst[1] = sm_hsat4(reg_f[1]); \
    dst[2] = sm_hsat4(reg_f[2]); \
    dst[3] = sm_hsat4(reg_f[3]); \
}

SM_DEFINE_DQ_F16(q8_0, block_q8_0, 32u,  dequantize_q8_0)
SM_DEFINE_DQ_F16(q4_K, block_q4_K, 256u, dequantize_q4_K)
SM_DEFINE_DQ_F16(q5_K, block_q5_K, 256u, dequantize_q5_K)
SM_DEFINE_DQ_F16(q6_K, block_q6_K, 256u, dequantize_q6_K)
#endif // !SM_SSD_ROW_V

struct SmGemmArgs {
    int M;
    int N;
    int K;
    int pad;
};

#ifndef SM_SSD_ROW_V
template <int TM, int TN, int SG>
kernel void sm_gemm_f16(device half *A [[buffer(0)]],
                        device half *B [[buffer(1)]],
                        device float *Y [[buffer(2)]],
                        constant SmGemmArgs &a [[buffer(3)]],
                        uint3 tg [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tA(A, dextents<int32_t, 2>(a.K, a.M));
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tB(B, dextents<int32_t, 2>(a.K, a.N));
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tY(Y, dextents<int32_t, 2>(a.N, a.M));
    constexpr auto desc = matmul2d_descriptor(TM, TN, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto mA = tA.slice(0, int(tg.y) * TM);
    auto mB = tB.slice(0, int(tg.x) * TN);
    auto mY = tY.slice(int(tg.x) * TN, int(tg.y) * TM);
    op.run(mA, mB, mY);
}

template<int TN>
inline void sm_gemm_tail_tile(device half *x,device half *w,device float *y,
                              constant SmGemmArgs &a,uint2 g) {
    tensor<device half,dextents<int32_t,2>,tensor_inline> X(x,dextents<int32_t,2>(a.K,a.M));
    tensor<device half,dextents<int32_t,2>,tensor_inline> W(w,dextents<int32_t,2>(a.K,a.N));
    tensor<device float,dextents<int32_t,2>,tensor_inline> Y(y,dextents<int32_t,2>(a.N,a.M));
    constexpr auto desc=matmul2d_descriptor(128,TN,dynamic_length_v<int>,false,true,false);
    matmul2d<desc,execution_simdgroups<4>> mm;
    auto xx=X.slice(0,int(g.y)*128),ww=W.slice(0,int(g.x)*64);
    auto yy=Y.slice(int(g.x)*64,int(g.y)*128);
    mm.run(xx,ww,yy);
}
// The merged HC down/injection has 260 columns. Its last four columns
// should not run a padded 64-column matrix tile.
kernel void sm_gemm_f16_tail(device half *x [[buffer(0)]],device half *w [[buffer(1)]],
                             device float *y [[buffer(2)]],constant SmGemmArgs &a [[buffer(3)]],
                             uint2 g [[threadgroup_position_in_grid]]) {
    if(int(g.x)*64+64<=a.N) sm_gemm_tail_tile<64>(x,w,y,a,g);
    else sm_gemm_tail_tile<8>(x,w,y,a,g);
}

template [[host_name("sm_gemm_f16_64_64_4")]]   kernel decltype(sm_gemm_f16<64, 64, 4>)   sm_gemm_f16<64, 64, 4>;
template [[host_name("sm_gemm_f16_128_64_4")]]  kernel decltype(sm_gemm_f16<128, 64, 4>)  sm_gemm_f16<128, 64, 4>;
template [[host_name("sm_gemm_f16_64_128_4")]]  kernel decltype(sm_gemm_f16<64, 128, 4>)  sm_gemm_f16<64, 128, 4>;
template [[host_name("sm_gemm_f16_64_32_4")]]   kernel decltype(sm_gemm_f16<64, 32, 4>)   sm_gemm_f16<64, 32, 4>;
#endif // !SM_SSD_ROW_V

// Each SIMD group computes one HC stream; reduce the four gate projections
// after a single GEMM pass, preserving the FP32 normalization and mix order.
template<int Rows,int Cols=64,typename Out=float>
kernel void sm_dense_hc_stream(device half *X [[buffer(0)]],device half *W [[buffer(1)]],
                               device Out *Y [[buffer(2)]],constant SmGemmArgs &a [[buffer(3)]],
                               device const float *normalized [[buffer(4)]],device const float *gamma [[buffer(5)]],
                               device const float *inv_rms [[buffer(6)]],uint2 tg [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float gates[4*Rows*Cols];
    tensor<device half,dextents<int,2>,tensor_inline> tx(X,dextents<int,2>(a.K,a.M)),tw(W,dextents<int,2>(a.K,a.N));
    tensor<threadgroup float,dextents<int,2>,tensor_inline> dest(gates+sg*Rows*Cols,dextents<int,2>(Cols,Rows));
    constexpr auto desc=matmul2d_descriptor(Rows,Cols,dynamic_length_v<int>,false,true,false);
    matmul2d<desc,execution_simdgroup> mm;
    auto x=tx.slice(0,int(tg.y)*Rows),w=tw.slice(0,int(sg)*2048+int(tg.x)*Cols);
    auto g=dest.template slice<Cols,Rows>(0,0);
    auto projected=mm.template get_destination_cooperative_tensor<decltype(x),decltype(w),float>();
    mm.run(x,w,projected);projected.store(g);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tid;i<Rows*Cols;i+=128){uint row=tg.y*Rows+i/Cols,col=tg.x*Cols+i%Cols;if(row>=uint(a.M))continue;
        float sum=0;
        for(uint s=0;s<4;++s){float norm=normalized[ulong(row)*8192+s*2048+col];
            if(a.pad)norm=(norm*inv_rms[ulong(row)*4+s])*gamma[s*2048+col];
            sum=fma(norm,1.f/(1.f+exp(-gates[s*Rows*Cols+i])),sum);}
        // Match sm_act_f16 at the original input precision boundary.
        if constexpr (sizeof(Out)==2) Y[ulong(row)*2048+col]=sm_hsat(sum*.25f);
        else Y[ulong(row)*2048+col]=sum*.25f;
    }
}
#ifndef SM_SSD_ROW_V
template [[host_name("sm_dense_hc_narrow")]] kernel decltype(sm_dense_hc_stream<32,16>) sm_dense_hc_stream<32,16>;
#else
template [[host_name("sm_ssd_hc_half")]] kernel decltype(sm_dense_hc_stream<32,16,half>) sm_dense_hc_stream<32,16,half>;
#endif

#ifndef SM_SSD_ROW_V
// ---- 3. Grouped Ragged-Tile MoE Prefill (v6 COOP_K4 register-direct Gate+Up & Down) --------------------------------
struct SmMoePlanArgs {
    uint n_ent;      // rows * topk
    uint topk;       // 8
    uint n_expert;   // 256
    uint ms;         // 4 (subtiles of 16 rows sharing weight decode)
    uint n_blocks;   // ceil(n_ent / 256)
    uint gu_gx;      // n_ff / (SG * TN_gu) = n_ff / 64
    uint dn_gx;      // n_embd / (SG * TN_dn) = n_embd / 128
    uint max_rows;   // padded row capacity
    uint loc_mode;   // 0: loc=e, 1: loc=routed[i], 2: loc=(routed[i]>=0 ? routed[i] : -2-routed[n_ent+i])
};

kernel void sm_moe_clear(device int *srt_tok [[buffer(0)]],
                         device int *expert_loc [[buffer(1)]],
                         constant SmMoePlanArgs &a [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid < a.max_rows) srt_tok[gid] = -1;
    if (gid < a.n_expert) expert_loc[gid] = -1;
}

kernel void sm_moe_hist(device const int *ids [[buffer(0)]],
                        device uint *bcnt [[buffer(1)]],
                        constant SmMoePlanArgs &a [[buffer(2)]],
                        uint3 tg [[threadgroup_position_in_grid]],
                        ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint h[256];
    if (tid < a.n_expert) atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint i = tg.x * 256u + tid;
    if (i < a.n_ent) {
        uint e = uint(ids[i]);
        if (e < a.n_expert) atomic_fetch_add_explicit(&h[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < a.n_expert) {
        bcnt[tg.x * a.n_expert + tid] = atomic_load_explicit(&h[tid], memory_order_relaxed);
    }
}

// Writes 64-byte aligned indirect dispatch args into meta:
//   meta[0..3]   (offset   0 B): (gu_gx, all_tiles, 1, 0)
//   meta[16..19] (offset  64 B): (dn_gx, all_tiles, 1, 0)
//   meta[32..35] (offset 128 B): (all_rows, 1, 1, 0)
kernel void sm_moe_scan6(device const uint *bcnt [[buffer(0)]],
                         device uint *boff [[buffer(1)]],
                         device uint *eoff [[buffer(2)]],
                         device int2 *tiles [[buffer(3)]],
                         device uint *meta [[buffer(4)]],
                         constant SmMoePlanArgs &a [[buffer(5)]],
                         ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]],
                         ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup uint s_rows[32], s_tiles[32];
    if (tid < 32) { s_rows[tid] = 0; s_tiles[tid] = 0; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint e = tid;
    uint tot = 0;
    if (e < a.n_expert) {
        for (uint b = 0; b < a.n_blocks; ++b) {
            boff[b * a.n_expert + e] = tot;
            tot += bcnt[b * a.n_expert + e];
        }
    }
    uint nsub = (tot + 15u) / 16u;
    uint rows = nsub * 16u;
    uint nt = (nsub + a.ms - 1u) / a.ms;
    uint pr = simd_prefix_exclusive_sum(rows);
    uint pt = simd_prefix_exclusive_sum(nt);
    if (lane == 31) {
        s_rows[sg] = pr + rows;
        s_tiles[sg] = pt + nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint orow = 0, otile = 0, all_rows = 0, all_tiles = 0;
    for (ushort i = 0; i < 8; ++i) {
        if (i < sg) { orow += s_rows[i]; otile += s_tiles[i]; }
        all_rows += s_rows[i];
        all_tiles += s_tiles[i];
    }
    if (e < a.n_expert) {
        uint r0 = orow + pr, t0 = otile + pt;
        eoff[e] = r0;
        for (uint k = 0; k < nt; ++k) {
            uint n = min(a.ms, nsub - k * a.ms);
            tiles[t0 + k] = int2(int(e | (n << 16)), int(r0 + k * a.ms * 16u));
        }
    }
    if (tid == 0) {
        meta[0]  = a.gu_gx;
        meta[1]  = all_tiles;
        meta[2]  = 1u;
        meta[3]  = all_rows;
        meta[16] = a.dn_gx;
        meta[17] = all_tiles;
        meta[18] = 1u;
        meta[19] = 0u;
        meta[32] = all_rows;
        meta[33] = 1u;
        meta[34] = 1u;
        meta[35] = 0u;
    }
}

kernel void sm_moe_place(device const int *ids [[buffer(0)]],
                         device const float *w [[buffer(1)]],
                         device const int *routed [[buffer(2)]],
                         device const uint *boff [[buffer(3)]],
                         device const uint *eoff [[buffer(4)]],
                         device int *srt_tok [[buffer(5)]],
                         device float *srt_w [[buffer(6)]],
                         device int *pos [[buffer(7)]],
                         device int *expert_loc [[buffer(8)]],
                         constant SmMoePlanArgs &a [[buffer(9)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup int s_id[256];
    uint i = tg.x * 256u + tid;
    int e = i < a.n_ent ? ids[i] : -1;
    s_id[tid] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i >= a.n_ent || uint(e) >= a.n_expert) return;

    uint rank = 0;
    for (ushort j = 0; j < tid; ++j) rank += uint(s_id[j] == e);
    uint local_idx = boff[tg.x * a.n_expert + uint(e)] + rank;
    uint row = eoff[uint(e)] + local_idx;
    srt_tok[row] = int(i / a.topk);
    srt_w[row] = w[i];
    pos[i] = int(row);

    if (local_idx == 0u) {
        int loc = e;
        if (a.loc_mode == 1u) {
            loc = routed[i];
        } else if (a.loc_mode == 2u) {
            int rslot = routed[i];
            int cslot = routed[a.n_ent + i];
            loc = (rslot >= 0) ? rslot : ((cslot >= 0) ? (-2 - cslot) : -1);
        }
        expert_loc[uint(e)] = loc;
    }
}

struct SmMoeGatherArgs {
    uint n_embd;
    uint x_stride;
};
kernel void sm_moe_gather(device const float *x [[buffer(0)]],
                          device const int *srt_tok [[buffer(1)]],
                          device half *XS [[buffer(2)]],
                          constant SmMoeGatherArgs &a [[buffer(3)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          ushort tid [[thread_index_in_threadgroup]]) {
    int t = srt_tok[tg.x];
    device half4 *o4 = (device half4 *)(XS + ulong(tg.x) * a.n_embd);
    uint n4 = a.n_embd >> 2;
    if (t >= 0) {
        device const float *xr = x + ulong(t) * a.x_stride;
        for (uint k4 = tid; k4 < n4; k4 += 256) {
            o4[k4] = sm_hsat4(*(device const float4 *)(xr + ulong(k4) * 4ul));
        }
    } else {
        for (uint k4 = tid; k4 < n4; k4 += 256) {
            o4[k4] = half4(0.0h);
        }
    }
}

// ---- Quantized W8<F> Paired Register-Direct Decoders (k..k+3 and k+16..k+19) --------------------------------------
enum SmMoeFmt {
    SMF_Q8_0    = 8,
    SMF_Q4_K    = 12,
    SMF_Q5_K    = 13,
    SMF_Q6_K    = 14,
    SMF_IQ3_XXS = 18,
    SMF_IQ4_NL  = 20,
    SMF_IQ3_S   = 21,
    SMF_IQ2_S   = 22,
    SMF_IQ4_XS  = 23
};

template <int F> struct SmFmt;
template <> struct SmFmt<SMF_Q8_0>    { enum { TAB = 1 }; };
template <> struct SmFmt<SMF_Q4_K>    { enum { TAB = 1 }; };
template <> struct SmFmt<SMF_Q5_K>    { enum { TAB = 1 }; };
template <> struct SmFmt<SMF_Q6_K>    { enum { TAB = 1 }; };
template <> struct SmFmt<SMF_IQ3_XXS> { enum { TAB = 256 }; };
template <> struct SmFmt<SMF_IQ3_S>   { enum { TAB = 512 }; };
template <> struct SmFmt<SMF_IQ2_S>   { enum { TAB = 2048 }; };
template <> struct SmFmt<SMF_IQ4_NL>  { enum { TAB = 256 }; };
template <> struct SmFmt<SMF_IQ4_XS>  { enum { TAB = 256 }; };

static inline uint sm_rd32(device const uchar *p) {
    device const ushort *s = (device const ushort *)p;
    return uint(s[0]) | (uint(s[1]) << 16);
}
static inline uint sm_rd32_u8(device const uchar *p) {
    return as_type<uint>(*(device const packed_uchar4 *)p);
}
static inline float sm_rdh(device const uchar *p) {
    return float(*(device const half *)p);
}
static inline half4 sm_w4_signed(uint g, uint s, float sc) {
    const uchar4 v = as_type<uchar4>(g);
    const half4 q = half4(float4(v) * sc);
    return select(q, -q, bool4(s & 1u, s & 2u, s & 4u, s & 8u));
}
static inline uint sm_signs7(uint index) { return index | ((popcount(index) & 1u) << 7); }
static inline void sm_scale_min_k4(int j, device const uchar *q, thread float &s, thread float &m) {
    if (j < 4) {
        s = float(q[j] & 63);
        m = float(q[j + 4] & 63);
    } else {
        s = float((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = float((q[j + 4] >> 4)  | ((q[j]     >> 6) << 4));
    }
}
static inline float4 sm_nib4(uint v, int hi) {
    const uint s = hi ? (v >> 4) : v;
    return float4(as_type<uchar4>(s & 0x0F0F0F0Fu));
}

template <int F> static inline void sm_load_tab(threadgroup uint *, ushort, ushort) {}
template <> inline void sm_load_tab<SMF_IQ3_XXS>(threadgroup uint *tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth) tab[i] = iq3xxs_grid[i];
}
template <> inline void sm_load_tab<SMF_IQ3_S>(threadgroup uint *tab, ushort tid, ushort nth) {
    for (int i = tid; i < 512; i += nth) tab[i] = iq3s_grid[i];
}
template <> inline void sm_load_tab<SMF_IQ2_S>(threadgroup uint *tab, ushort tid, ushort nth) {
    for (int i = tid; i < 1024; i += nth) {
        ulong g = iq2s_grid[i];
        tab[2 * i + 0] = uint(g);
        tab[2 * i + 1] = uint(g >> 32);
    }
}
template <> inline void sm_load_tab<SMF_IQ4_NL>(threadgroup uint *tab, ushort tid, ushort nth) {
    for (int i = tid; i < 256; i += nth) {
        tab[i] = as_type<uint>(half2(half(kvalues_iq4nl[i & 15]), half(kvalues_iq4nl[i >> 4])));
    }
}
template <> inline void sm_load_tab<SMF_IQ4_XS>(threadgroup uint *tab, ushort tid, ushort nth) {
    sm_load_tab<SMF_IQ4_NL>(tab, tid, nth);
}

template <int F> struct SmW8;

template <> struct SmW8<SMF_Q8_0> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 5) * 34;
        const float d = sm_rdh(bl);
        device const char *q = (device const char *)(bl + 2 + (k & 15));
        a = half4(float4(*(device const packed_char4 *)(q + 0)) * d);
        b = half4(float4(*(device const packed_char4 *)(q + 16)) * d);
    }
};
template <> struct SmW8<SMF_Q4_K> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 8) * 144;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        sm_scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = sm_rdh(bl) * s, m1 = sm_rdh(bl + 2) * mm;
        device const uchar *qp = bl + 16 + 32 * c + l;
        a = half4(d1 * sm_nib4(sm_rd32_u8(qp), hi) - m1);
        b = half4(d1 * sm_nib4(sm_rd32_u8(qp + 16), hi) - m1);
    }
};
template <> struct SmW8<SMF_Q5_K> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 8) * 176;
        const int j = k & 255, c = j >> 6, hi = (j >> 5) & 1, l = j & 31;
        float s, mm;
        sm_scale_min_k4(2 * c + hi, bl + 4, s, mm);
        const float d1 = sm_rdh(bl) * s, m1 = sm_rdh(bl + 2) * mm;
        device const uchar *qhp = bl + 16 + l;
        device const uchar *qlp = bl + 48 + 32 * c + l;
        const uint sh = uint(2 * c + hi);
        const float4 ha = float4(as_type<uchar4>((sm_rd32_u8(qhp) >> sh) & 0x01010101u)) * 16.0f;
        const float4 hb = float4(as_type<uchar4>((sm_rd32_u8(qhp + 16) >> sh) & 0x01010101u)) * 16.0f;
        a = half4(d1 * (sm_nib4(sm_rd32_u8(qlp), hi) + ha) - m1);
        b = half4(d1 * (sm_nib4(sm_rd32_u8(qlp + 16), hi) + hb) - m1);
    }
};
template <> struct SmW8<SMF_Q6_K> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 8) * 210;
        const int j = k & 255, n = j >> 7, jj = j & 127, qd = jj >> 5, l = jj & 31;
        device const uchar *ql = bl + 64 * n + l + ((qd & 1) ? 32 : 0);
        device const uchar *qh = bl + 128 + 32 * n + l;
        const float d = sm_rdh(bl + 208);
        device const char *sc = (device const char *)(bl + 192 + 8 * n);
        const float dsa = d * float(sc[2 * qd]), dsb = d * float(sc[1 + 2 * qd]);
        const uint la = sm_rd32_u8(ql), lb = sm_rd32_u8(ql + 16);
        const uint ha = sm_rd32_u8(qh), hb = sm_rd32_u8(qh + 16);
        const uint sl = (qd >> 1) ? 4u : 0u, shh = uint(2 * qd);
        const uint4 qa = uint4(as_type<uchar4>((la >> sl) & 0x0F0F0F0Fu)) | (uint4(as_type<uchar4>((ha >> shh) & 0x03030303u)) << 4);
        const uint4 qb = uint4(as_type<uchar4>((lb >> sl) & 0x0F0F0F0Fu)) | (uint4(as_type<uchar4>((hb >> shh) & 0x03030303u)) << 4);
        a = half4(dsa * (float4(qa) - 32.0f));
        b = half4(dsb * (float4(qb) - 32.0f));
    }
};
template <> struct SmW8<SMF_IQ3_XXS> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *tab, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 8) * 98;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        const uint aux = sm_rd32(bl + 2 + 64 + 4 * ib);
        const float sc = sm_rdh(bl) * (0.5f + float(aux >> 28)) * 0.5f;
        device const uchar *qs = bl + 2 + 8 * ib + hh;
        const uint s0 = sm_signs7((aux >> (7 * l)) & 127);
        const uint s1 = sm_signs7((aux >> (7 * (l + 2))) & 127);
        a = sm_w4_signed(tab[qs[2 * l]], hh ? (s0 >> 4) : s0, sc);
        b = sm_w4_signed(tab[qs[2 * l + 4]], hh ? (s1 >> 4) : s1, sc);
    }
};
template <> struct SmW8<SMF_IQ3_S> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *tab, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 8) * 110;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2, l1 = l + 2;
        const uint qh = bl[66 + ib], scb = bl[106 + (ib >> 1)];
        const float sc = sm_rdh(bl) * float(1 + 2 * ((scb >> (4 * (ib & 1))) & 15));
        const uint i0 = hh ? (uint(bl[2 + 8 * ib + 2 * l + 1])  | ((qh << (7 - 2 * l))  & 256u))
                           : (uint(bl[2 + 8 * ib + 2 * l])      | ((qh << (8 - 2 * l))  & 256u));
        const uint i1 = hh ? (uint(bl[2 + 8 * ib + 2 * l1 + 1]) | ((qh << (7 - 2 * l1)) & 256u))
                           : (uint(bl[2 + 8 * ib + 2 * l1])     | ((qh << (8 - 2 * l1)) & 256u));
        const uint s0 = bl[74 + 4 * ib + l], s1 = bl[74 + 4 * ib + l1];
        a = sm_w4_signed(tab[i0], hh ? (s0 >> 4) : s0, sc);
        b = sm_w4_signed(tab[i1], hh ? (s1 >> 4) : s1, sc);
    }
};
template <> struct SmW8<SMF_IQ2_S> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *tab, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 8) * 82;
        const int ib = (k & 255) >> 5, l = (k & 31) >> 3, hh = (k & 7) >> 2;
        const uint qh = bl[66 + ib], scb = bl[74 + ib];
        const float d = sm_rdh(bl);
        const uint i0 = uint(bl[2 + 4 * ib + l])     | ((qh << (8 - 2 * l))       & 0x300u);
        const uint i1 = uint(bl[2 + 4 * ib + l + 2]) | ((qh << (8 - 2 * (l + 2))) & 0x300u);
        const uint s0 = bl[2 + 32 + 4 * ib + l], s1 = bl[2 + 32 + 4 * ib + l + 2];
        const float sc0 = d * (0.5f + float((scb >> (4 * (l >> 1))) & 15)) * 0.25f;
        const float sc1 = d * (0.5f + float((scb >> (4 * ((l + 2) >> 1))) & 15)) * 0.25f;
        a = sm_w4_signed(tab[2 * i0 + hh], hh ? (s0 >> 4) : s0, sc0);
        b = sm_w4_signed(tab[2 * i1 + hh], hh ? (s1 >> 4) : s1, sc1);
    }
};
template <> struct SmW8<SMF_IQ4_NL> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *tab, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 5) * 18;
        const int o = k & 15;
        const float d = sm_rdh(bl);
        device const uchar *qs = bl + 2 + o;
        float4 qa, qb;
        for (int c = 0; c < 4; ++c) {
            const half2 w = as_type<half2>(tab[qs[c]]);
            qa[c] = float(w.x);
            qb[c] = float(w.y);
        }
        a = half4(qa * d);
        b = half4(qb * d);
    }
};
template <> struct SmW8<SMF_IQ4_XS> {
    static inline void run(device const uchar *row, int k, threadgroup const uint *tab, thread half4 &a, thread half4 &b) {
        device const uchar *bl = row + (k >> 8) * 136;
        const int j = k & 255, ib = j >> 5, o = j & 15;
        const uint sh = *(device const ushort *)(bl + 2);
        const int ls = int((bl[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | int(((sh >> (2 * ib)) & 3) << 4);
        const float s = sm_rdh(bl) * float(ls - 32);
        device const uchar *qs = bl + 8 + 16 * ib + o;
        float4 qa, qb;
        for (int c = 0; c < 4; ++c) {
            const half2 w = as_type<half2>(tab[qs[c]]);
            qa[c] = float(w.x);
            qb[c] = float(w.y);
        }
        a = half4(qa * s);
        b = half4(qb * s);
    }
};

struct SmMoeGuArgs {
    ulong res_g_stride;
    ulong res_u_stride;
    ulong stg_g_stride;
    ulong stg_u_stride;
    uint  gu_row;
    uint  n_embd;
    uint  n_ff;
    uint  pad;
};

struct SmMoeDnArgs {
    ulong res_d_stride;
    ulong stg_d_stride;
    uint  d_row;
    uint  n_embd;
    uint  n_ff;
    uint  pad;
};

template <int F, int R>
inline auto sm_moe_staged_acc(device const uchar *w, uint row_bytes, uint K,
                              device half *x, uint row0, uint n0,
                              threadgroup half *stage, threadgroup uint *tab,
                              ushort lane) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tx(x + ulong(row0)*K, dextents<int32_t,2>(K,R));
    tensor<threadgroup half, dextents<int32_t,2>, tensor_inline> tw(stage,dextents<int32_t,2>(32,32));
    constexpr auto desc=matmul2d_descriptor(R,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroup> op;
    auto a=tx.template slice<32,R>(0,0);
    auto b=tw.template slice<32,32>(0,0);
    auto acc=op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    for(ushort i=0;i<acc.get_capacity();++i) acc[i]=0.0f;
    device const uchar *col=w+ulong(n0+lane)*row_bytes;
    auto block_at=[&](uint k,uint bytes)->device const uchar* {
        return col+(k>>8)*bytes;
    };
    if constexpr (F == SMF_IQ3_XXS || F == SMF_IQ3_S) {
        tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tw1(stage+1024,dextents<int32_t,2>(32,32));
        auto b1=tw1.template slice<32,32>(0,0);
        uint2 payload;uint aux,high=0;float scale;
        auto load=[&](uint k){
            device const uchar *block=block_at(k,F==SMF_IQ3_XXS?98:110);
            uint ib=(k&255)>>5;
            payload=uint2(sm_rd32(block+2+8*ib),sm_rd32(block+6+8*ib));
            if constexpr(F==SMF_IQ3_XXS) {
                aux=sm_rd32(block+66+4*ib);scale=sm_rdh(block)*(0.5f+float(aux>>28))*0.5f;
            } else {
                aux=sm_rd32(block+74+4*ib);high=block[66+ib];
                scale=sm_rdh(block)*float(1+2*((block[106+(ib>>1)]>>(4*(ib&1)))&15));
            }
        };
        load(0);
        for(uint k=0;k<K;k+=32){
            const uint slot=((k/32)&1);
            threadgroup half4 *dst=(threadgroup half4*)(stage+slot*1024+lane*32);
            uchar4 q0=as_type<uchar4>(payload.x),q1=as_type<uchar4>(payload.y);
#pragma unroll
            for(uint j=0;j<8;++j){
                uint sign,index=j<4?q0[j]:q1[j-4];
                if constexpr(F==SMF_IQ3_XXS)sign=sm_signs7((aux>>(7*(j/2)))&127);
                else {sign=(aux>>(8*(j/2)))&255;index|=((high>>j)&1)<<8;}
                dst[j]=sm_w4_signed(tab[index],(j&1)?sign>>4:sign,scale);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if(k+32<K)load(k+32);
            a=tx.template slice<32,R>(k,0);
            if(slot)op.run(a,b1,acc);else op.run(a,b,acc);
        }
        return acc;
    }
    if constexpr (F==SMF_IQ4_XS || F==SMF_Q4_K) {
        tensor<threadgroup half,dextents<int32_t,2>,tensor_inline> tw1(stage+1024,dextents<int32_t,2>(32,32));
        auto b1=tw1.template slice<32,32>(0,0);
        uint4 payload0,payload1;float scale,minimum;uint high=0;
        auto load=[&](uint k) {
            device const uchar *block=block_at(k,F==SMF_IQ4_XS?136:144);
            uint ib=(k&255)/32;
            device const uchar *codes;
            if constexpr(F==SMF_IQ4_XS) {
                uint hi=*(device const ushort*)(block+2);
                int factor=int((block[4+ib/2]>>(4*(ib&1)))&15)|int(((hi>>(2*ib))&3)<<4);
                scale=sm_rdh(block)*float(factor-32);codes=block+8+16*ib;
            } else {
                float s,m;sm_scale_min_k4(ib,block+4,s,m);
                scale=sm_rdh(block)*s;minimum=sm_rdh(block+2)*m;high=ib&1;codes=block+16+32*(ib/2);
                payload1=uint4(sm_rd32(codes+16),sm_rd32(codes+20),sm_rd32(codes+24),sm_rd32(codes+28));
            }
            payload0=uint4(sm_rd32(codes),sm_rd32(codes+4),sm_rd32(codes+8),sm_rd32(codes+12));
        };
        load(0);
        for(uint k=0;k<K;k+=32) {
            uint slot=((k/32)&1);threadgroup half4 *dest=(threadgroup half4*)(stage+slot*1024+lane*32);
            if constexpr(F==SMF_IQ4_XS) {
#pragma unroll
                for(uint j=0;j<4;++j) {
                    uchar4 bytes=as_type<uchar4>(payload0[j]);float4 lo,hi;
#pragma unroll
                    for(uint c=0;c<4;++c){half2 v=as_type<half2>(tab[bytes[c]]);lo[c]=float(v.x);hi[c]=float(v.y);}
                    dest[j]=half4(lo*scale);dest[j+4]=half4(hi*scale);
                }
            } else {
#pragma unroll
                for(uint j=0;j<4;++j) {
                    dest[j]=half4(scale*sm_nib4(payload0[j],high)-minimum);
                    dest[j+4]=half4(scale*sm_nib4(payload1[j],high)-minimum);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if(k+32<K)load(k+32);
            a=tx.template slice<32,R>(k,0);
            if(slot)op.run(a,b1,acc);else op.run(a,b,acc);
        }
        return acc;
    }
    for(uint k=0;k<K;k+=32) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for(uint j=0;j<4;++j) {
            half4 v0,v1;
            SmW8<F>::run(col,k+j*4,tab,v0,v1);
            *(threadgroup half4*)(stage+lane*32+j*4)=v0;
            *(threadgroup half4*)(stage+lane*32+j*4+16)=v1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        a=tx.template slice<32,R>(k,0);
        op.run(a,b,acc);
    }
    return acc;
}

template <int F,int R>
inline void sm_moe_staged_gu_rows(device const uchar *g,device const uchar *u,
                                  device half *x,device half *y,
                                  uint row_bytes,uint K,uint N,uint row0,uint n0,uint rows,
                                  threadgroup half *stage,threadgroup uint *tab,
                                  ushort sg,ushort lane) {
    constexpr int StageStride = 2048;
    auto acc=sm_moe_staged_acc<F,R>((sg&1)?u:g,row_bytes,K,x,row0,n0,stage+sg*StageStride,tab,lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *gate=(threadgroup float*)(stage+(sg/2)*StageStride*2);
    if(!(sg&1)) {
        tensor<threadgroup float,dextents<int32_t,2>,tensor_inline> out(gate,dextents<int32_t,2>(32,R));
        acc.store(out);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg&1) {
        for(ushort i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) {
            auto ix=acc.get_multidimensional_index(i);
            if(ix[1]<rows) {
                float gv=gate[ix[1]*32+ix[0]];
                y[ulong(row0+ix[1])*N+n0+ix[0]]=sm_hsat((gv/(1.0f+exp(-gv)))*acc[i]);
            }
        }
    }
}

template <int F>
kernel void sm_moe_gu_staged(device const uchar *R0 [[buffer(0)]],device const uchar *R1 [[buffer(1)]],
                             device const uchar *S0 [[buffer(2)]],device const uchar *S1 [[buffer(3)]],
                             device half *X [[buffer(4)]],device half *Y [[buffer(5)]],
                             device const int2 *tiles [[buffer(6)]],device const int *locs [[buffer(7)]],
                             constant SmMoeGuArgs &a [[buffer(8)]],
                             uint2 tg [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int StageStride = 2048, Simds = 4;
    threadgroup half stage[Simds*StageStride];
    threadgroup uint tab[SmFmt<F>::TAB];
    int2 tl=tiles[tg.y];int e=tl.x&65535,loc=locs[e];uint rows=((tl.x>>16)&255)*16;
    constexpr uint columns=Simds*16,threads=Simds*32;
    uint n0=tg.x*columns+(sg/2)*32;
    if(loc==-1) {
        for(uint i=tid;i<rows*columns;i+=threads) Y[ulong(tl.y+i/columns)*a.n_ff+tg.x*columns+i%columns]=half(0);
        return;
    }
    sm_load_tab<F>(tab,tid,threads);threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar *g=loc>=0?R0+ulong(loc)*a.res_g_stride:S0+ulong(-2-loc)*a.stg_g_stride;
    device const uchar *u=loc>=0?R1+ulong(loc)*a.res_u_stride:S1+ulong(-2-loc)*a.stg_u_stride;
#define SM_STAGED_GU(R) \
    sm_moe_staged_gu_rows<F,R>(g,u,X,Y,a.gu_row,a.n_embd,a.n_ff,tl.y,n0,rows,stage,tab,sg,lane);
    if(rows<=16) {SM_STAGED_GU(16);} else if(rows<=32) {SM_STAGED_GU(32);} else {SM_STAGED_GU(64);}
#undef SM_STAGED_GU
}

template <int F,int R>
inline void sm_moe_staged_dn_rows(device const uchar *w,device half *x,device half *y,
                                  uint row_bytes,uint K,uint N,uint row0,uint n0,uint rows,
                                  threadgroup half *stage,threadgroup uint *tab,ushort lane) {
    auto acc=sm_moe_staged_acc<F,R>(w,row_bytes,K,x,row0,n0,stage,tab,lane);

    if(rows==R) {
        for(ushort i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) {
            auto ix=acc.get_multidimensional_index(i);
            y[ulong(row0+ix[1])*N+n0+ix[0]]=sm_hsat(acc[i]);
        }
    } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort i=0;i<acc.get_capacity();++i) if(acc.is_valid_element(i)) {
            auto ix=acc.get_multidimensional_index(i);stage[ix[1]*32+ix[0]]=sm_hsat(acc[i]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for(uint r=0;r<rows;++r) y[ulong(row0+r)*N+n0+lane]=stage[r*32+lane];
    }

}
template <int F>
kernel void sm_moe_dn_staged(device const uchar *R [[buffer(0)]],device const uchar *S [[buffer(1)]],
                             device half *X [[buffer(2)]],device half *Y [[buffer(3)]],
                             device const int2 *tiles [[buffer(4)]],device const int *locs [[buffer(5)]],
                             constant SmMoeDnArgs &a [[buffer(6)]],
                             uint2 tg [[threadgroup_position_in_grid]],ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int StageStride = 2048, Simds = 4;
    threadgroup half stage[Simds*StageStride];threadgroup uint tab[SmFmt<F>::TAB];
    int2 tl=tiles[tg.y];int e=tl.x&65535,loc=locs[e];uint rows=((tl.x>>16)&255)*16,n0=tg.x*(Simds*32)+sg*32;
    if(loc==-1) {
        for(uint r=0;r<rows;++r) Y[ulong(tl.y+r)*a.n_embd+n0+lane]=half(0);
        return;
    }
    sm_load_tab<F>(tab,tid,Simds*32);threadgroup_barrier(mem_flags::mem_threadgroup);
    device const uchar *w=loc>=0?R+ulong(loc)*a.res_d_stride:S+ulong(-2-loc)*a.stg_d_stride;
#define SM_STAGED_DN(R) \
    sm_moe_staged_dn_rows<F,R>(w,X,Y,a.d_row,a.n_ff,a.n_embd,tl.y,n0,rows,stage+sg*StageStride,tab,lane);
    if(rows<=16) {SM_STAGED_DN(16);} else if(rows<=32) {SM_STAGED_DN(32);} else {SM_STAGED_DN(64);}
#undef SM_STAGED_DN
}

#define SM_MOE_PREFETCH(F, NAME) \
    template [[host_name("sm_moe_gu_prefetch_" NAME)]] kernel decltype(sm_moe_gu_staged<F>) sm_moe_gu_staged<F>; \
    template [[host_name("sm_moe_dn_prefetch_" NAME)]] kernel decltype(sm_moe_dn_staged<F>) sm_moe_dn_staged<F>;
SM_MOE_PREFETCH(SMF_Q8_0, "q8_0")
SM_MOE_PREFETCH(SMF_Q4_K, "q4_K")
SM_MOE_PREFETCH(SMF_Q5_K, "q5_K")
SM_MOE_PREFETCH(SMF_Q6_K, "q6_K")
SM_MOE_PREFETCH(SMF_IQ3_XXS, "iq3_xxs")
SM_MOE_PREFETCH(SMF_IQ4_NL, "iq4_nl")
SM_MOE_PREFETCH(SMF_IQ3_S, "iq3_s")
SM_MOE_PREFETCH(SMF_IQ2_S, "iq2_s")
SM_MOE_PREFETCH(SMF_IQ4_XS, "iq4_xs")
#undef SM_MOE_PREFETCH

struct SmMoeCombineArgs {
    uint rows;
    uint n_embd;
    uint topk;
    uint sstride;
    uint gstride;
    uint has_gate;
};
kernel void sm_moe_combine(device const half *YE [[buffer(0)]],
                           device const int *pos [[buffer(1)]],
                           device const float *srt_w [[buffer(2)]],
                           device const float *shared_down [[buffer(3)]],
                           device const float *shared_gate [[buffer(4)]],
                           device float *out [[buffer(5)]],
                           constant SmMoeCombineArgs &a [[buffer(6)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint d = gid.x, t = gid.y;
    if (d >= a.n_embd || t >= a.rows) return;
    float s = 0.0f;
    uint base = t * a.topk;
    for (uint k = 0; k < a.topk; ++k) {
        int r = pos[base + k];
        float wv = srt_w[r];
        float ev = float(YE[ulong(r) * a.n_embd + d]);
        if (isfinite(wv) && isfinite(ev)) s = fma(wv, ev, s);
    }
    float sval = shared_down[ulong(t) * a.sstride + d];
    if (a.has_gate) {
        float g = shared_gate[ulong(t) * a.gstride];
        sval *= 1.0f / (1.0f + exp(-g));
    }
    out[ulong(t) * a.n_embd + d] = s + sval;
}
#endif // !SM_SSD_ROW_V
