// Specialized zero-spill FP16-MMA kernels for Q6_K and Q4_K few-row mat-mul.
// Uses exact integer nibble unpacking via mul_mv_mma_1024_plus and per-subblock
// FP32 scaling, avoiding float4x4 dequantization register spills on Apple GPUs.

struct sm_q6_sub_a {
    ushort2 qh;
    ushort2 ql02;
    ushort2 ql13;
    char4   sc;
    float   d;
};

template<short NT>
inline void sm_load_q6_sub_a(device const block_q6_K * const x[NT], int isub, short fn, thread sm_q6_sub_a * a) {
    const int   ib    = isub >> 2;
    const short n128  = (isub >> 1) & 1;
    const short sub16 = isub & 1;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q6_K * xb = x[t] + ib;
        a[t].qh   = *(device const packed_ushort2 *) (xb->qh + 32*n128 + 16*sub16 + 2*fn);
        a[t].ql02 = *(device const packed_ushort2 *) (xb->ql + 64*n128 + 16*sub16 + 2*fn);
        a[t].ql13 = *(device const packed_ushort2 *) (xb->ql + 64*n128 + 32 + 16*sub16 + 2*fn);
        device const int8_t * sc = xb->scales + 8*n128 + sub16;
        a[t].sc   = char4(sc[0], sc[2], sc[4], sc[6]);
        a[t].d    = float(xb->d);
    }
}

template<short RT>
inline void sm_load_q6_sub_b(device const float2 * const y[RT][2], int isub, thread float2 (*xs)[2][4]) {
    const int base = (isub >> 1) * 64 + (isub & 1) * 8;
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            FOR_UNROLL (short quad = 0; quad < 4; ++quad) {
                xs[rt][e][quad] = y[rt][e][base + 16*quad];
            }
        }
    }
}

template<short NT, short RT>
kernel void kernel_mul_mv_mma_q6_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    constexpr half q6_bias = mma_f16_1024 + 32.0h;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q6_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q6_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 2*tile.fm);
        }
    }

    float acc[RT][NT][2] = {};
    const int nsub = args.ne00 / 64;

    sm_q6_sub_a an[NT];
    float2 xn[RT][2][4];

    const int isub0 = min((int) sgitg, nsub - 1);
    sm_load_q6_sub_a<NT>(x, isub0, tile.fn, an);
    sm_load_q6_sub_b<RT>(y, isub0, xn);

    for (int isub = sgitg; isub < nsub; isub += NSG) {
        sm_q6_sub_a ac[NT];
        float2 xs[RT][2][4];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            ac[t] = an[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short quad = 0; quad < 4; ++quad) {
                    xs[rt][e][quad] = xn[rt][e][quad];
                }
            }
        }

        const int isubn = min(isub + NSG, nsub - 1);
        sm_load_q6_sub_a<NT>(x, isubn, tile.fn, an);
        sm_load_q6_sub_b<RT>(y, isubn, xn);

        FOR_UNROLL (short quad = 0; quad < 4; ++quad) {
            simdgroup_float8x8 mb0[RT], mb1[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mb0[rt].thread_elements()[0] = xs[rt][0][quad].x;
                mb0[rt].thread_elements()[1] = xs[rt][1][quad].x;
                mb1[rt].thread_elements()[0] = xs[rt][0][quad].y;
                mb1[rt].thread_elements()[1] = xs[rt][1][quad].y;
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const ushort2 ql_u = (quad & 1) ? ac[t].ql13 : ac[t].ql02;
                const ushort2 qh_u = ac[t].qh;
                const ushort2 q0 = (((quad >= 2) ? (ql_u >> 4) : ql_u) & 0x000F) |
                                   ((quad == 0 ? (qh_u << 4) : quad == 1 ? (qh_u << 2) : quad == 2 ? qh_u : (qh_u >> 2)) & 0x0030);
                const ushort2 q1 = (((quad >= 2) ? (ql_u >> 12) : (ql_u >> 8)) & 0x000F) |
                                   ((qh_u >> (4 + 2*quad)) & 0x0030);

                const half2 h0 = mul_mv_mma_1024_plus(q0) - q6_bias;
                const half2 h1 = mul_mv_mma_1024_plus(q1) - q6_bias;

                simdgroup_half8x8 ma0, ma1;
                ma0.thread_elements()[0] = h0.x;
                ma0.thread_elements()[1] = h0.y;
                ma1.thread_elements()[0] = h1.x;
                ma1.thread_elements()[1] = h1.y;

                const float scale = ac[t].d * float(ac[t].sc[quad]);

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_float8x8 mp = make_filled_simdgroup_matrix<float, 8>(0.0f);
                    simdgroup_multiply_accumulate(mp, ma0, mb0[rt], mp);
                    simdgroup_multiply_accumulate(mp, ma1, mb1[rt], mp);
                    acc[rt][t][0] = fma(scale, mp.thread_elements()[0], acc[rt][t][0]);
                    acc[rt][t][1] = fma(scale, mp.thread_elements()[1], acc[rt][t][1]);
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<4, 2>;

inline void sm_q4_K_mma_frags(uint q, thread half2 * lo, thread half2 * hi) {
    const ushort2 qw = as_type<ushort2>(q);
    lo[0] = mul_mv_mma_1024_plus( qw        & 0x000F) - mma_f16_1024;
    lo[1] = mul_mv_mma_1024_plus((qw >> 8)  & 0x000F) - mma_f16_1024;
    hi[0] = mul_mv_mma_1024_plus( qw        & 0x00F0) - mma_f16_1024;
    hi[1] = mul_mv_mma_1024_plus((qw >> 8)  & 0x00F0) - mma_f16_1024;
}

struct sm_q4_K_mma_a {
    uint2 q;
    uint  sc[3];
    uint  dm;
};

template<short NT>
inline void sm_load_q4_K_mma_a(device const block_q4_K * const x[NT], int ip, short fn, thread sm_q4_K_mma_a * a) {
    constexpr short pairs = QK_K/64;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q4_K * xb = x[t] + ip/pairs;
        device const uint * sp = (device const uint *) xb->scales;

        a[t].q     = *((device const uint2 *) (xb->qs + 32*(ip%pairs)) + fn/2);
        a[t].sc[0] = sp[0];
        a[t].sc[1] = sp[1];
        a[t].sc[2] = sp[2];
        a[t].dm    = *((device const uint *) xb);
    }
}

template<short NT, short RT>
kernel void kernel_mul_mv_mma_q4_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;
    constexpr float hi_scale = 1.0f/16;
    constexpr short pairs    = QK_K/64;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, tgpig, tiisg);

    device const block_q4_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q4_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};
    const int np = args.ne00 / 64;

    sm_q4_K_mma_a an[NT];
    float2 xn[RT][2][2][2];

    const int ip0 = min((int) sgitg, np - 1);
    sm_load_q4_K_mma_a<NT>(x, ip0, tile.fn, an);
    load_q5_K_mma_b<RT>(y, ip0, xn);

    for (int ip = sgitg; ip < np; ip += NSG) {
        const short p = ip % pairs;

        sm_q4_K_mma_a ac[NT];
        float2 xs[RT][2][2][2];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            ac[t] = an[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    xs[rt][e][h][0] = xn[rt][e][h][0];
                    xs[rt][e][h][1] = xn[rt][e][h][1];
                }
            }
        }

        const int ipn = min(ip + NSG, np - 1);
        sm_load_q4_K_mma_a<NT>(x, ipn, tile.fn, an);
        load_q5_K_mma_b<RT>(y, ipn, xn);

        float c[RT][2][2];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e][h] = u;
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 0);
            const float2 sm1 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 1);

            half2 a[2][2][2];
            sm_q4_K_mma_frags(ac[t].q.x, a[0][0], a[1][0]);
            sm_q4_K_mma_frags(ac[t].q.y, a[0][1], a[1][1]);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }

                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = a[hh][s/2][s%2].x;
                    ma.thread_elements()[1] = a[hh][s/2][s%2].y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = s % 2 == 0 ? xs[rt][0][hh][s/2].x : xs[rt][0][hh][s/2].y;
                        mb.thread_elements()[1] = s % 2 == 0 ? xs[rt][1][hh][s/2].x : xs[rt][1][hh][s/2].y;

                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                const float2 smh = hh == 0 ? sm0 : sm1;
                const float  dsc = dm.x*smh.x*(hh == 0 ? 1.0f : hi_scale);
                const float  dmn = dm.y*smh.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q4_K_f32<4, 2>;
