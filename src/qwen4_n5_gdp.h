/* Native Hexagon v79 6-thread HVX Fused GDP Block (Q4_OP_N5_GDP_BLOCK = 31)
 * for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
 * Included by qwen4_skel.c right after qwen4_n5_q233.h.
 *
 * Executes in ONE dspqueue command (eliminates 64 FastRPC round-trips/token and frees
 * all 6 Oryon cores during all 32 GDP layers!):
 *   1. gdp_qkvg Tile32 Q4_g64 DMA GEMM (K=3072 -> M=18432, x_off -> qkvg_off)
 *   2. Async VTCM preload of gdp_wo (2.53 MiB) hidden behind:
 *   3. 6-thread HVX (4 heads/thread) L2-coherent Conv1D + SiLU + L2-norm +
 *      Rank-3 WY FP32 gdp_S (768 KiB/layer) + Gated RMSNorm (+ optional t==0 snapshot)
 *   4. gdp_wo Tile32 Q4_g64 DMA GEMM (K=1536 -> M=3072, gdp_y_off -> y_off)
 *
 * Cache coherency contract (locked #32):
 *   - gdp_s_va & conv_s_va use L2-coherent HVX vmem loads/stores (NO bypass=1 DMA),
 *     so consecutive DSP decode tokens stay 100% coherent with 0 flush overhead.
 *   - Host receives updated state via Q4_N5_GDP_F_FLUSH_STATE / Q4_N5_GDP_F_SYNC_ONLY.
 */

#ifndef QWEN4_N5_GDP_H
#define QWEN4_N5_GDP_H

#define N5_GDP_S_BYTES    (Q4_N5_GDP_HEADS * Q4_N5_GDP_V_DIM * Q4_N5_GDP_K_DIM * 4u) /* 786,432 B */
#define N5_GDP_CONV_BYTES (3u * Q4_N5_GDP_QKV_DIM * 4u)                              /* 202,752 B */

static struct {
    const float *qkvg_all;      /* [B][18432] */
    const float *db_all;        /* [B][96] */
    const float *conv_w;        /* [16896][4] tap-interleaved */
    const float *a_log;         /* [24] */
    const float *dt_bias;       /* [24] */
    const float *norm_w;        /* [1536] */
    const float *conv_in;       /* [3][16896] (read-only on t==0 when STATE_OUT_ALT) */
    float       *conv_out;      /* [3][16896] (written in-place or alt bank) */
    const float *S_in;          /* [24][64][128] (read-only on t==0 when STATE_OUT_ALT) */
    float       *S_out;         /* [24][64][128] (written in-place or alt bank) */
    float       *y_all;         /* [B][1536] (NULL in REPLAY_ONLY) */
    float       *snap_S_b0;     /* optional [24][64][128] */
    float       *snap_conv_b0;  /* optional [3][16896] */
    float       *rep_qkvg_dst;  /* optional [B-1][18432] CDSP-local replay export */
    int          B;
    int          do_snap;
    int          export_qkvg;
} g_n5g;

static hvx_dma_desc0_t g_n5g_pre_desc __attribute__((aligned(64)));

/* Fast freestanding ln(x) for x > 0 (<2e-7 relative error across full float range) */
static inline float n5g_fast_logf(float x) {
    if (x <= 0.0f) return -88.0f;
    union { float f; uint32_t u; } v;
    v.f = x;
    int e = (int)((v.u >> 23) & 0xFFu) - 127;
    v.u = (v.u & 0x007FFFFFu) | 0x3F800000u;
    float m = v.f;
    if (m > 1.41421356f) { m *= 0.5f; e++; }
    float y = (m - 1.0f) / (m + 1.0f);
    float y2 = y * y;
    float p = 0.11111111f;
    p = 0.14285714f + y2 * p;
    p = 0.20000000f + y2 * p;
    p = 0.33333334f + y2 * p;
    float ln_m = 2.0f * y * (1.0f + y2 * p);
    return (float)e * 0.69314718f + ln_m;
}

static inline void n5g_reduce4_sf32(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3, float out4[4]) {
    HVX_Vector s01 = hvx_pair_sum_sf(v0, v1);
    HVX_Vector s23 = hvx_pair_sum_sf(v2, v3);
    HVX_Vector a   = hvx_pair_sum_sf(s01, s23);
    a = hvx_pair_sum_sf(a, a);
    a = hvx_pair_sum_sf(a, a);
    a = hvx_pair_sum_sf(a, a);
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = a;
    out4[0] = tmp[0]; out4[1] = tmp[1]; out4[2] = tmp[2]; out4[3] = tmp[3];
}

/* Deinterleave 32 channels of [ch][4] tap-interleaved conv_w into 4 contiguous 32-lane HVX vectors */
static inline void n5g_deint4_32(const float *cw32, HVX_Vector *w0, HVX_Vector *w1, HVX_Vector *w2, HVX_Vector *w3) {
    HVX_Vector a = *(const hvx_u32i *)(cw32 +  0);
    HVX_Vector b = *(const hvx_u32i *)(cw32 + 32);
    HVX_Vector c = *(const hvx_u32i *)(cw32 + 64);
    HVX_Vector d = *(const hvx_u32i *)(cw32 + 96);
    HVX_VectorPair p0  = Q6_W_vdeal_VVR(b, a, -4);
    HVX_VectorPair p1  = Q6_W_vdeal_VVR(d, c, -4);
    HVX_VectorPair w02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p1), Q6_V_lo_W(p0), -4);
    HVX_VectorPair w13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p1), Q6_V_hi_W(p0), -4);
    *w0 = Q6_V_lo_W(w02);
    *w2 = Q6_V_hi_W(w02);
    *w1 = Q6_V_lo_W(w13);
    *w3 = Q6_V_hi_W(w13);
}

static inline HVX_Vector n5g_conv_silu_32(const float *qkv_in, const float *conv_w,
                                          const float *in0, const float *in1, const float *in2,
                                          float *out0, float *out1, float *out2, int c) {
    HVX_Vector x0 = *(const hvx_u32i *)(in0 + c);
    HVX_Vector x1 = *(const hvx_u32i *)(in1 + c);
    HVX_Vector x2 = *(const hvx_u32i *)(in2 + c);
    HVX_Vector x3 = *(const hvx_u32i *)(qkv_in + c);
    *(hvx_u32i *)(out0 + c) = x1;
    *(hvx_u32i *)(out1 + c) = x2;
    *(hvx_u32i *)(out2 + c) = x3;
    HVX_Vector w0, w1, w2, w3;
    n5g_deint4_32(conv_w + (size_t)c * 4u, &w0, &w1, &w2, &w3);
    HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(w0, x0);
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vmpy_VsfVsf(w1, x1));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vmpy_VsfVsf(w2, x2));
    s = Q6_Vsf_vadd_VsfVsf(s, Q6_Vsf_vmpy_VsfVsf(w3, x3));
    return Q6_Vsf_vmpy_VsfVsf(s, hvx_fast_sigmoid_sf(s));
}

static inline void n5g_step_head(int h, const float *qkv_in, const float *gate_in,
                                 const float *decay_in, const float *beta_in,
                                 const float *conv_w, const float *a_log, const float *dt_bias,
                                 const float *norm_w, const float *conv_in, float *conv_out,
                                 const float *Sh_in, float *Sh_out, float *y_out) {
    const float *in0 = conv_in;
    const float *in1 = conv_in + Q4_N5_GDP_QKV_DIM;
    const float *in2 = conv_in + 2u * Q4_N5_GDP_QKV_DIM;
    float *out0 = conv_out;
    float *out1 = conv_out + Q4_N5_GDP_QKV_DIM;
    float *out2 = conv_out + 2u * Q4_N5_GDP_QKV_DIM;

    HVX_Vector qv[4], k0[4], k1[4], k2[4], v0[2], v1[2], v2[2];
    HVX_Vector ssq = Q6_V_vzero(), ssk0 = Q6_V_vzero(), ssk1 = Q6_V_vzero(), ssk2 = Q6_V_vzero();

    int c_q  = h * 128;
    int c_k0 = (int)Q4_N5_GDP_Q_DIM + (h * 3 + 0) * 128;
    int c_k1 = (int)Q4_N5_GDP_Q_DIM + (h * 3 + 1) * 128;
    int c_k2 = (int)Q4_N5_GDP_Q_DIM + (h * 3 + 2) * 128;
    int c_v0 = (int)(Q4_N5_GDP_Q_DIM + Q4_N5_GDP_K_TOT) + (h * 3 + 0) * 64;
    int c_v1 = (int)(Q4_N5_GDP_Q_DIM + Q4_N5_GDP_K_TOT) + (h * 3 + 1) * 64;
    int c_v2 = (int)(Q4_N5_GDP_Q_DIM + Q4_N5_GDP_K_TOT) + (h * 3 + 2) * 64;

    for (int i = 0; i < 4; i++) {
        qv[i] = n5g_conv_silu_32(qkv_in, conv_w, in0, in1, in2, out0, out1, out2, c_q  + i * 32);
        k0[i] = n5g_conv_silu_32(qkv_in, conv_w, in0, in1, in2, out0, out1, out2, c_k0 + i * 32);
        k1[i] = n5g_conv_silu_32(qkv_in, conv_w, in0, in1, in2, out0, out1, out2, c_k1 + i * 32);
        k2[i] = n5g_conv_silu_32(qkv_in, conv_w, in0, in1, in2, out0, out1, out2, c_k2 + i * 32);
        ssq  = Q6_Vsf_vadd_VsfVsf(ssq,  Q6_Vsf_vmpy_VsfVsf(qv[i], qv[i]));
        ssk0 = Q6_Vsf_vadd_VsfVsf(ssk0, Q6_Vsf_vmpy_VsfVsf(k0[i], k0[i]));
        ssk1 = Q6_Vsf_vadd_VsfVsf(ssk1, Q6_Vsf_vmpy_VsfVsf(k1[i], k1[i]));
        ssk2 = Q6_Vsf_vadd_VsfVsf(ssk2, Q6_Vsf_vmpy_VsfVsf(k2[i], k2[i]));
    }
    for (int i = 0; i < 2; i++) {
        v0[i] = n5g_conv_silu_32(qkv_in, conv_w, in0, in1, in2, out0, out1, out2, c_v0 + i * 32);
        v1[i] = n5g_conv_silu_32(qkv_in, conv_w, in0, in1, in2, out0, out1, out2, c_v1 + i * 32);
        v2[i] = n5g_conv_silu_32(qkv_in, conv_w, in0, in1, in2, out0, out1, out2, c_v2 + i * 32);
    }

    float ss4[4];
    n5g_reduce4_sf32(ssq, ssk0, ssk1, ssk2, ss4);

    /* Match exact CPU decay/softplus/beta formulas (nemo5_kernels.h:2306-2316) */
    float dx = decay_in[h] + dt_bias[h];
    float sp = (dx <= 20.0f) ? n5g_fast_logf(1.0f + fast_expf(dx)) : dx;
    float gamma = fast_expf(-fast_expf(a_log[h]) * sp);
    float b0 = fast_sigmoid(beta_in[h * 3 + 0]);
    float b1 = fast_sigmoid(beta_in[h * 3 + 1]);
    float b2 = fast_sigmoid(beta_in[h * 3 + 2]);

    /* 1 / sqrt(128) = 0.0883883476f */
    float iq  = 0.0883883476f * fast_inv_sqrtf(ss4[0] + 1e-6f);
    float ik0 = fast_inv_sqrtf(ss4[1] + 1e-6f);
    float ik1 = fast_inv_sqrtf(ss4[2] + 1e-6f);
    float ik2 = fast_inv_sqrtf(ss4[3] + 1e-6f);

    union { float f; int32_t i; } uq, u0, u1, u2, ug;
    uq.f = iq; u0.f = ik0; u1.f = ik1; u2.f = ik2; ug.f = gamma;
    HVX_Vector viq  = Q6_V_vsplat_R(uq.i);
    HVX_Vector vik0 = Q6_V_vsplat_R(u0.i);
    HVX_Vector vik1 = Q6_V_vsplat_R(u1.i);
    HVX_Vector vik2 = Q6_V_vsplat_R(u2.i);
    HVX_Vector vgam = Q6_V_vsplat_R(ug.i);

    HVX_Vector vg10 = Q6_V_vzero(), vg20 = Q6_V_vzero(), vg21 = Q6_V_vzero();
    HVX_Vector vk0q = Q6_V_vzero(), vk1q = Q6_V_vzero(), vk2q = Q6_V_vzero();
    for (int i = 0; i < 4; i++) {
        qv[i] = Q6_Vsf_vmpy_VsfVsf(qv[i], viq);
        k0[i] = Q6_Vsf_vmpy_VsfVsf(k0[i], vik0);
        k1[i] = Q6_Vsf_vmpy_VsfVsf(k1[i], vik1);
        k2[i] = Q6_Vsf_vmpy_VsfVsf(k2[i], vik2);
        vg10 = Q6_Vsf_vadd_VsfVsf(vg10, Q6_Vsf_vmpy_VsfVsf(k1[i], k0[i]));
        vg20 = Q6_Vsf_vadd_VsfVsf(vg20, Q6_Vsf_vmpy_VsfVsf(k2[i], k0[i]));
        vg21 = Q6_Vsf_vadd_VsfVsf(vg21, Q6_Vsf_vmpy_VsfVsf(k2[i], k1[i]));
        vk0q = Q6_Vsf_vadd_VsfVsf(vk0q, Q6_Vsf_vmpy_VsfVsf(k0[i], qv[i]));
        vk1q = Q6_Vsf_vadd_VsfVsf(vk1q, Q6_Vsf_vmpy_VsfVsf(k1[i], qv[i]));
        vk2q = Q6_Vsf_vadd_VsfVsf(vk2q, Q6_Vsf_vmpy_VsfVsf(k2[i], qv[i]));
    }
    float gr4[4], kq4[4];
    n5g_reduce4_sf32(vg10, vg20, vg21, Q6_V_vzero(), gr4);
    n5g_reduce4_sf32(vk0q, vk1q, vk2q, Q6_V_vzero(), kq4);
    float g10 = gr4[0], g20 = gr4[1], g21 = gr4[2];
    float k0q = kq4[0], k1q = kq4[1], k2q = kq4[2];

    float v0s[64] __attribute__((aligned(128)));
    float v1s[64] __attribute__((aligned(128)));
    float v2s[64] __attribute__((aligned(128)));
    float yh[64]  __attribute__((aligned(128)));
    *(HVX_Vector *)(v0s +  0) = v0[0]; *(HVX_Vector *)(v0s + 32) = v0[1];
    *(HVX_Vector *)(v1s +  0) = v1[0]; *(HVX_Vector *)(v1s + 32) = v1[1];
    *(HVX_Vector *)(v2s +  0) = v2[0]; *(HVX_Vector *)(v2s + 32) = v2[1];

    /* Rank-3 WY update on 64x128 FP32 Sh_in -> Sh_out: k0/k1/k2/qv stay pinned (16/32 HVX regs), L2-coherent! */
    hex_l2fetch(Sh_in, 512u, 512u, 8u);
    for (int r = 0; r < 64; r++) {
        if ((r & 7) == 0 && r + 8 < 64) {
            hex_l2fetch(Sh_in + (size_t)(r + 8) * 128u, 512u, 512u, 8u);
        }
        const float *sr_in  = Sh_in  + (size_t)r * 128u;
        float       *sr_out = Sh_out + (size_t)r * 128u;
        HVX_Vector s0 = *(const hvx_u32i *)(sr_in +  0);
        HVX_Vector s1 = *(const hvx_u32i *)(sr_in + 32);
        HVX_Vector s2 = *(const hvx_u32i *)(sr_in + 64);
        HVX_Vector s3 = *(const hvx_u32i *)(sr_in + 96);

        HVX_Vector a0 = Q6_Vsf_vmpy_VsfVsf(s0, k0[0]);
        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(s1, k0[1]));
        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(s2, k0[2]));
        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(s3, k0[3]));

        HVX_Vector a1 = Q6_Vsf_vmpy_VsfVsf(s0, k1[0]);
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(s1, k1[1]));
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(s2, k1[2]));
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(s3, k1[3]));

        HVX_Vector a2 = Q6_Vsf_vmpy_VsfVsf(s0, k2[0]);
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(s1, k2[1]));
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(s2, k2[2]));
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(s3, k2[3]));

        HVX_Vector aq = Q6_Vsf_vmpy_VsfVsf(s0, qv[0]);
        aq = Q6_Vsf_vadd_VsfVsf(aq, Q6_Vsf_vmpy_VsfVsf(s1, qv[1]));
        aq = Q6_Vsf_vadd_VsfVsf(aq, Q6_Vsf_vmpy_VsfVsf(s2, qv[2]));
        aq = Q6_Vsf_vadd_VsfVsf(aq, Q6_Vsf_vmpy_VsfVsf(s3, qv[3]));

        float dots[4];
        n5g_reduce4_sf32(a0, a1, a2, aq, dots);
        float dr0 = b0 * (v0s[r] - gamma * dots[0]);
        float dr1 = b1 * (v1s[r] - gamma * dots[1] - g10 * dr0);
        float dr2 = b2 * (v2s[r] - gamma * dots[2] - g20 * dr0 - g21 * dr1);
        yh[r] = gamma * dots[3] + k0q * dr0 + k1q * dr1 + k2q * dr2;

        union { float f; int32_t i; } ud0, ud1, ud2;
        ud0.f = dr0; ud1.f = dr1; ud2.f = dr2;
        HVX_Vector vd0 = Q6_V_vsplat_R(ud0.i);
        HVX_Vector vd1 = Q6_V_vsplat_R(ud1.i);
        HVX_Vector vd2 = Q6_V_vsplat_R(ud2.i);

        s0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s0, vgam), Q6_Vsf_vmpy_VsfVsf(vd0, k0[0])),
                                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vd1, k1[0]), Q6_Vsf_vmpy_VsfVsf(vd2, k2[0])));
        s1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s1, vgam), Q6_Vsf_vmpy_VsfVsf(vd0, k0[1])),
                                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vd1, k1[1]), Q6_Vsf_vmpy_VsfVsf(vd2, k2[1])));
        s2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s2, vgam), Q6_Vsf_vmpy_VsfVsf(vd0, k0[2])),
                                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vd1, k1[2]), Q6_Vsf_vmpy_VsfVsf(vd2, k2[2])));
        s3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s3, vgam), Q6_Vsf_vmpy_VsfVsf(vd0, k0[3])),
                                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vd1, k1[3]), Q6_Vsf_vmpy_VsfVsf(vd2, k2[3])));
        *(hvx_u32i *)(sr_out +  0) = s0;
        *(hvx_u32i *)(sr_out + 32) = s1;
        *(hvx_u32i *)(sr_out + 64) = s2;
        *(hvx_u32i *)(sr_out + 96) = s3;
    }

    if (!y_out) return; /* Q4_N5_GDP_F_REPLAY_ONLY skips Gated RMSNorm output */

    /* Gated RMSNorm (64 floats = 2 HVX vectors, eps = N5K_RMS_EPS = 1e-5f) */
    const float *gh = gate_in + h * 64;
    const float *nw = norm_w + h * 64;
    float *yo = y_out + h * 64;
    HVX_Vector g0 = *(const hvx_u32i *)(gh +  0);
    HVX_Vector g1 = *(const hvx_u32i *)(gh + 32);
    HVX_Vector yg0 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(yh +  0), Q6_Vsf_vmpy_VsfVsf(g0, hvx_fast_sigmoid_sf(g0)));
    HVX_Vector yg1 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(yh + 32), Q6_Vsf_vmpy_VsfVsf(g1, hvx_fast_sigmoid_sf(g1)));
    float ss = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yg0, yg0), Q6_Vsf_vmpy_VsfVsf(yg1, yg1)));
    union { float f; int32_t i; } uinv;
    uinv.f = fast_inv_sqrtf(ss * (1.0f / 64.0f) + 1e-5f);
    HVX_Vector vinv = Q6_V_vsplat_R(uinv.i);
    *(hvx_u32i *)(yo +  0) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yg0, vinv), *(const hvx_u32i *)(nw +  0));
    *(hvx_u32i *)(yo + 32) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yg1, vinv), *(const hvx_u32i *)(nw + 32));
}

__attribute__((noinline))
static void exec_n5_gdp(int tid) {
    const int h0 = ((int)Q4_N5_GDP_HEADS * tid) / N_HVX_THREADS;
    const int h1 = ((int)Q4_N5_GDP_HEADS * (tid + 1)) / N_HVX_THREADS;
    const int B  = g_n5g.B;

    /* Parallel 6-thread HVX copy of qkvg[1..B-1] into CDSP-local replay chunk (576 vecs/tok = 96 vecs/thread!) */
    if (g_n5g.export_qkvg && B > 1 && g_n5g.rep_qkvg_dst) {
        const int vecs_per_tok = (int)(Q4_N5_GDP_QKVG_DIM / 32u); /* 576 */
        const int tot_vecs = (B - 1) * vecs_per_tok;
        const int v0 = (tot_vecs * tid) / N_HVX_THREADS;
        const int v1 = (tot_vecs * (tid + 1)) / N_HVX_THREADS;
        const HVX_Vector *src_q = (const HVX_Vector *)(g_n5g.qkvg_all + Q4_N5_GDP_QKVG_DIM);
        HVX_Vector       *dst_q = (HVX_Vector *)(g_n5g.rep_qkvg_dst);
        for (int vi = v0; vi < v1; vi++) dst_q[vi] = src_q[vi];
    }

    for (int h = h0; h < h1; h++) {
        const float *Sh_in0 = g_n5g.S_in  + (size_t)h * 64u * 128u;
        float       *Sh_out = g_n5g.S_out + (size_t)h * 64u * 128u;
        for (int t = 0; t < B; t++) {
            const float *qt  = g_n5g.qkvg_all + (size_t)t * Q4_N5_GDP_QKVG_DIM;
            const float *db  = g_n5g.db_all   + (size_t)t * Q4_N5_GDP_DB_DIM;
            const float *cin = (t == 0) ? g_n5g.conv_in : g_n5g.conv_out;
            const float *sin = (t == 0) ? Sh_in0 : Sh_out;
            float       *yt  = g_n5g.y_all ? (g_n5g.y_all + (size_t)t * Q4_N5_GDP_OUT_DIM) : (float *)0;
            n5g_step_head(h, qt, qt + Q4_N5_GDP_QKV_DIM, db, db + Q4_N5_GDP_HEADS,
                          g_n5g.conv_w, g_n5g.a_log, g_n5g.dt_bias, g_n5g.norm_w,
                          cin, g_n5g.conv_out, sin, Sh_out, yt);
            if (t == 0 && g_n5g.do_snap) {
                if (g_n5g.snap_S_b0) {
                    const HVX_Vector *src = (const HVX_Vector *)Sh_out;
                    HVX_Vector *dst = (HVX_Vector *)(g_n5g.snap_S_b0 + (size_t)h * 64u * 128u);
                    for (int k = 0; k < 256; k++) dst[k] = src[k];
                }
                if (g_n5g.snap_conv_b0) {
                    for (int s = 0; s < 3; s++) {
                        const float *sc = g_n5g.conv_out + (size_t)s * Q4_N5_GDP_QKV_DIM;
                        float       *dc = g_n5g.snap_conv_b0 + (size_t)s * Q4_N5_GDP_QKV_DIM;
                        for (int k = 0; k < 128; k += 32)
                            *(hvx_u32i *)(dc + h * 128 + k) = *(const hvx_u32i *)(sc + h * 128 + k);
                        for (int k = 0; k < 384; k += 32)
                            *(hvx_u32i *)(dc + Q4_N5_GDP_Q_DIM + h * 384 + k) =
                                *(const hvx_u32i *)(sc + Q4_N5_GDP_Q_DIM + h * 384 + k);
                        for (int k = 0; k < 192; k += 32)
                            *(hvx_u32i *)(dc + Q4_N5_GDP_Q_DIM + Q4_N5_GDP_K_TOT + h * 192 + k) =
                                *(const hvx_u32i *)(sc + Q4_N5_GDP_Q_DIM + Q4_N5_GDP_K_TOT + h * 192 + k);
                    }
                }
            }
        }
    }
}

static int run_n5_gdp_block(const q4_cmd_n5_gdp_t *cmd, uint32_t *out_y_bytes) {
    if (!cmd || !out_y_bytes) return 0;
    *out_y_bytes = 0u;
    if (cmd->flags & Q4_N5_GDP_F_SYNC_ONLY) {
        if (cmd->gdp_s_va && cmd->state_fd_sz) {
            q4_dcache_flush(cmd->gdp_s_va, cmd->state_fd_sz);
        }
        return 1;
    }
    const uint32_t B = cmd->batch;
    if (B < 1u || B > 16u) return 0;
    if (!cmd->gdp_s_va || !cmd->conv_s_va || !cmd->conv_w_va || !cmd->alog_va || !cmd->dtbias_va || !cmd->norm_w_va)
        return 0;

    /* Fast CDSP-local partial rollback replay: skip qkvg/wo GEMMs, run ONLY Stage 3 HVX over rep_qkvg_va! */
    if (cmd->flags & Q4_N5_GDP_F_REPLAY_ONLY) {
        const uint32_t db_bytes = B * Q4_N5_GDP_DB_DIM * 4u;
        if (!cmd->rep_qkvg_va || (cmd->rep_qkvg_va & 127u) != 0u) return 0;
        if (db_bytes > Q4_NPU_IO_TOTAL || cmd->db_off > Q4_NPU_IO_TOTAL - db_bytes) return 0;
        if (cmd->flags & Q4_N5_GDP_F_INVAL_STATE) {
            q4_dcache_inval(cmd->gdp_s_va, N5_GDP_S_BYTES);
            q4_dcache_inval(cmd->conv_s_va, N5_GDP_CONV_BYTES);
        }
        g_n5g.qkvg_all     = (const float *)(uintptr_t)cmd->rep_qkvg_va;
        g_n5g.db_all       = (const float *)(g_io_base + cmd->db_off);
        g_n5g.conv_w       = (const float *)(uintptr_t)cmd->conv_w_va;
        g_n5g.a_log        = (const float *)(uintptr_t)cmd->alog_va;
        g_n5g.dt_bias      = (const float *)(uintptr_t)cmd->dtbias_va;
        g_n5g.norm_w       = (const float *)(uintptr_t)cmd->norm_w_va;
        g_n5g.conv_in      = (const float *)(uintptr_t)cmd->conv_s_va;
        g_n5g.conv_out     = (float *)(uintptr_t)cmd->conv_s_va;
        g_n5g.S_in         = (const float *)(uintptr_t)cmd->gdp_s_va;
        g_n5g.S_out        = (float *)(uintptr_t)cmd->gdp_s_va;
        g_n5g.y_all        = (float *)0;
        g_n5g.snap_S_b0    = (float *)0;
        g_n5g.snap_conv_b0 = (float *)0;
        g_n5g.rep_qkvg_dst = (float *)0;
        g_n5g.B            = (int)B;
        g_n5g.do_snap      = 0;
        g_n5g.export_qkvg  = 0;
        dispatch_hvx(JOB_N5_GDP);
        if (cmd->flags & Q4_N5_GDP_F_FLUSH_STATE) {
            q4_dcache_flush(cmd->gdp_s_va, N5_GDP_S_BYTES);
            q4_dcache_flush(cmd->conv_s_va, N5_GDP_CONV_BYTES);
        }
        return 1;
    }

    if ((cmd->x_off & 127u) != 0u || (cmd->y_off & 127u) != 0u) return 0;
    if (!cmd->qkvg_va || !cmd->wo_va) return 0;
    const int out_alt = (cmd->flags & Q4_N5_GDP_F_STATE_OUT_ALT) != 0u;
    if (out_alt) {
        if (!cmd->snap_s_va || !cmd->snap_conv_va || (cmd->snap_s_va & 127u) != 0u) return 0;
    } else if ((cmd->flags & Q4_N5_GDP_F_SNAP_B0) && cmd->snap_s_va && ((cmd->snap_s_va & 127u) != 0u)) {
        return 0;
    }
    const int do_export = ((cmd->flags & Q4_N5_GDP_F_EXPORT_QKVG) != 0u && B > 1u && cmd->rep_qkvg_va != 0u);
    if (do_export && (cmd->rep_qkvg_va & 127u) != 0u) return 0;

    const uint32_t x_bytes    = B * Q4_N5_GDP_DIM * 4u;
    const uint32_t db_bytes   = B * Q4_N5_GDP_DB_DIM * 4u;
    const uint32_t y_bytes    = B * Q4_N5_GDP_DIM * 4u;
    const uint32_t qkvg_bytes = B * Q4_N5_GDP_QKVG_DIM * 4u;
    const uint32_t gdpy_bytes = B * Q4_N5_GDP_OUT_DIM * 4u;
    const uint32_t scratch_off = cmd->scratch_off ? cmd->scratch_off : ((cmd->y_off + y_bytes + 127u) & ~127u);
    const uint32_t qkvg_off    = scratch_off;
    const uint32_t qkvg_pad    = (qkvg_bytes + 127u) & ~127u;
    if ((scratch_off & 127u) != 0u) return 0;
    if (x_bytes > Q4_NPU_IO_TOTAL || cmd->x_off > Q4_NPU_IO_TOTAL - x_bytes ||
        db_bytes > Q4_NPU_IO_TOTAL || cmd->db_off > Q4_NPU_IO_TOTAL - db_bytes ||
        y_bytes > Q4_NPU_IO_TOTAL || cmd->y_off > Q4_NPU_IO_TOTAL - y_bytes ||
        qkvg_pad > Q4_NPU_IO_TOTAL || qkvg_off > Q4_NPU_IO_TOTAL - qkvg_pad) return 0;
    const uint32_t gdpy_off = qkvg_off + qkvg_pad;
    if (gdpy_bytes > Q4_NPU_IO_TOTAL || gdpy_off > Q4_NPU_IO_TOTAL - gdpy_bytes) return 0;

    /* 1. Tile32 Q4_g64 gdp_qkvg (K=3072 -> M=18432, x_off -> qkvg_off) */
    q4_cmd_gemv_t g;
    for (int i = 0; i < (int)(sizeof(g) / 4); i++) ((uint32_t *)&g)[i] = 0u;
    g.op              = Q4_OP_Q4_TILE32_DMA;
    g.seq             = cmd->seq;
    g.in_dim          = Q4_N5_GDP_DIM;
    g.group_size      = 64u;
    g.n_mats          = 1u;
    g.x_off           = cmd->x_off;
    g.batch           = B;
    g.mats[0].w_va    = cmd->qkvg_va;
    g.mats[0].out_dim = Q4_N5_GDP_QKVG_DIM;
    g.mats[0].y_off   = qkvg_off;
    if (!run_q4_tile32_dma(&g)) return 0;

    /* 2. Kick off async VTCM preload of gdp_wo (2.53 MiB) hidden behind 6-thread HVX Rank-3 WY GDP! */
    const uint32_t wo_bytes = (Q4_N5_GDP_DIM >> 5) * (Q4_N5_GDP_OUT_DIM >> 6) * Q4_T32_GRP_BYTES;
    size_t sc_sz = 0;
    uint8_t *sc_ptr = vtcm_dma_scratch(&sc_sz);
    int did_pre = 0;
    if (sc_ptr && wo_bytes <= (uint32_t)sc_sz) {
        vtcm_preload_drain();
        dma_fill_desc0(&g_n5g_pre_desc, (const void *)(uintptr_t)cmd->wo_va, sc_ptr, wo_bytes, 1u);
        Q6_dmstart_A(&g_n5g_pre_desc.d);
        g_vtcm_pre_va    = cmd->wo_va;
        g_vtcm_pre_bytes = wo_bytes;
        did_pre = 1;
    }

    /* 2b. Invalidate stale CDSP L2 lines if host mutated gdp_S / conv_state (overlaps gdp_wo DMA!) */
    if (cmd->flags & Q4_N5_GDP_F_INVAL_STATE) {
        q4_dcache_inval(cmd->gdp_s_va, N5_GDP_S_BYTES);
        q4_dcache_inval(cmd->conv_s_va, N5_GDP_CONV_BYTES);
    }

    /* 3. 6-thread HVX L2-coherent Conv1D + SiLU + L2-norm + Rank-3 WY + Gated RMSNorm */
    g_n5g.qkvg_all     = (const float *)(g_io_base + qkvg_off);
    g_n5g.db_all       = (const float *)(g_io_base + cmd->db_off);
    g_n5g.conv_w       = (const float *)(uintptr_t)cmd->conv_w_va;
    g_n5g.a_log        = (const float *)(uintptr_t)cmd->alog_va;
    g_n5g.dt_bias      = (const float *)(uintptr_t)cmd->dtbias_va;
    g_n5g.norm_w       = (const float *)(uintptr_t)cmd->norm_w_va;
    g_n5g.conv_in      = (const float *)(uintptr_t)cmd->conv_s_va;
    g_n5g.conv_out     = (float *)(uintptr_t)(out_alt ? cmd->snap_conv_va : cmd->conv_s_va);
    g_n5g.S_in         = (const float *)(uintptr_t)cmd->gdp_s_va;
    g_n5g.S_out        = (float *)(uintptr_t)(out_alt ? cmd->snap_s_va : cmd->gdp_s_va);
    g_n5g.y_all        = (float *)(g_io_base + gdpy_off);
    g_n5g.snap_S_b0    = (!out_alt && (cmd->flags & Q4_N5_GDP_F_SNAP_B0)) ? (float *)(uintptr_t)cmd->snap_s_va : (float *)0;
    g_n5g.snap_conv_b0 = (!out_alt && (cmd->flags & Q4_N5_GDP_F_SNAP_B0)) ? (float *)(uintptr_t)cmd->snap_conv_va : (float *)0;
    g_n5g.rep_qkvg_dst = do_export ? (float *)(uintptr_t)cmd->rep_qkvg_va : (float *)0;
    g_n5g.B            = (int)B;
    g_n5g.do_snap      = (!out_alt && ((cmd->flags & Q4_N5_GDP_F_SNAP_B0) != 0u) && (g_n5g.snap_S_b0 || g_n5g.snap_conv_b0));
    g_n5g.export_qkvg  = do_export;
    dispatch_hvx(JOB_N5_GDP);

    /* 3b. Flush updated state from CDSP L2 -> DDR when requested by host */
    if (cmd->flags & Q4_N5_GDP_F_FLUSH_STATE) {
        if (out_alt) {
            q4_dcache_flush(cmd->snap_s_va, N5_GDP_S_BYTES);
            q4_dcache_flush(cmd->snap_conv_va, N5_GDP_CONV_BYTES);
        } else {
            q4_dcache_flush(cmd->gdp_s_va, N5_GDP_S_BYTES);
            q4_dcache_flush(cmd->conv_s_va, N5_GDP_CONV_BYTES);
            if (g_n5g.do_snap) {
                if (cmd->snap_s_va)    q4_dcache_flush(cmd->snap_s_va, N5_GDP_S_BYTES);
                if (cmd->snap_conv_va) q4_dcache_flush(cmd->snap_conv_va, N5_GDP_CONV_BYTES);
            }
        }
    }

    /* 4. Tile32 Q4_g64 gdp_wo (K=1536 -> M=3072, hits preloaded VTCM fast path!) */
    for (int i = 0; i < (int)(sizeof(g) / 4); i++) ((uint32_t *)&g)[i] = 0u;
    g.op              = Q4_OP_Q4_TILE32_DMA;
    g.seq             = cmd->seq;
    g.in_dim          = Q4_N5_GDP_OUT_DIM;
    g.group_size      = 64u;
    g.n_mats          = 1u;
    g.x_off           = gdpy_off;
    g.batch           = B;
    g.mats[0].w_va    = cmd->wo_va;
    g.mats[0].out_dim = Q4_N5_GDP_DIM;
    g.mats[0].y_off   = cmd->y_off;
    int ok = run_q4_tile32_dma(&g);
    if (!ok && did_pre) vtcm_preload_drain();
    if (!ok) return 0;

    *out_y_bytes = y_bytes;
    return 1;
}

#endif /* QWEN4_N5_GDP_H */
