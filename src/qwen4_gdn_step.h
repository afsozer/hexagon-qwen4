/* Native Hexagon v79 6-thread HVX Fused Qwen4 Gated DeltaNet Decode (Q4_OP_Q4_GDN_STEP = 32)
 * for Swift (Qwen 4 35B MoE, 30 GDN layers, 16 K-heads x 128, 32 V-heads x 128, FP16 S = 1.0 MiB/layer).
 * Included by qwen4_skel.c right after qwen4_n5_gdp.h.
 *
 * Executes in ONE dspqueue command for B = 1..4 decode tokens (eliminating 60 FastRPC round-trips/token
 * and 66 MiB/token of CPU LPDDR state bounce across 30 GDN layers!):
 *   1. Merged Tile32 Q4_g64 DMA GEMM (n_mats=2): la_qkv (8192x2048) + la_z (4096x2048), 1x activation quant.
 *   2. Async VTCM preload of la_out (4.5 MiB, when !Q4_GDN_F_SKIP_OUT_PROJ) overlapped with:
 *      - Optional CDSP L2 invalidation (Q4_GDN_F_INVAL_STATE) when host mutated S / conv_state.
 *      - 6-thread HVX (K-head-pair split, 0 internal barriers!) L2-coherent Conv1D + SiLU + L2-norm +
 *        4-row-unrolled FP16->FP32->FP16 DeltaNet recurrence (1x FP16 read + 1x FP16 write across B=1..4) +
 *        RMSNorm * sigmoid(z) (eps = 1e-6f, shared la_norm[128]) + optional MTP replay/pre-S export.
 *   3. Optional CDSP L2 flush (Q4_GDN_F_FLUSH_STATE) when host requests coherent readback.
 *   4. la_out Tile32 Q4_g64 DMA GEMM (K=4096 -> M=2048, hits preloaded VTCM fast path!) unless SKIP_OUT_PROJ.
 */

#ifndef QWEN4_GDN_STEP_H
#define QWEN4_GDN_STEP_H

static struct {
    const float    *qkv_all;        /* [B][8192] */
    const float    *z_all;          /* [B][4096] */
    const float    *ab_all;         /* [B][64]: a[32], b[32] per token */
    const uint16_t *conv_w_tap;     /* [4][8192] BF16 tap-major */
    const float    *a_exp;          /* [32] -expf(A_log) */
    const float    *dt_bias;        /* [32] FP32 */
    const uint16_t *norm_w;         /* [128] BF16 shared across 32 heads */
    float          *conv_state;     /* [3][8192] FP32 (in-place unless readonly) */
    const uint16_t *s_in;           /* [32][128][128] IEEE FP16 */
    uint16_t       *s_out;          /* [32][128][128] IEEE FP16 */
    float          *y_norm;         /* [B][4096] FP32 */
    float          *replay_qkv;     /* optional [B-1][8192] FP32 */
    float          *conv_snaps;     /* optional [B-1][3][8192] FP32 */
    uint16_t       *snap_s_pre;     /* optional [32][128][128] IEEE FP16 pre-step S_in copy */
    int             B;
    int             readonly;
    int             export_replay;
} g_q4g;

static hvx_dma_desc0_t g_q4g_pre_desc __attribute__((aligned(64)));

/* Standalone Hexagon v79 HVX IEEE FP16 <-> FP32 helpers (works with or without Q4_EXPERIMENTAL_HMX).
 * Exact linear halfword ordering matching ARM64 __fp16 (verified against qwen4_hmx_fp16.h & qwen4_hmx_dn_fa.h). */
static inline void q4g_load_f16_row128(const uint16_t *p,
                                       HVX_Vector *s0, HVX_Vector *s1,
                                       HVX_Vector *s2, HVX_Vector *s3,
                                       HVX_Vector *raw0_out, HVX_Vector *raw1_out) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    HVX_Vector r0 = *(const hvx_u32i *)(p +  0);
    HVX_Vector r1 = *(const hvx_u32i *)(p + 64);
    if (raw0_out) *raw0_out = r0;
    if (raw1_out) *raw1_out = r1;
    HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(r0), one);
    HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(r1), one);
    *s0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p0));
    *s1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p0));
    *s2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p1));
    *s3 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p1));
}

static inline HVX_Vector q4g_f32_to_f16(HVX_Vector v0, HVX_Vector v1) {
    HVX_Vector z  = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, z);
    return Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0)));
}

static inline void q4g_store_f16_row128(uint16_t *p, HVX_Vector s0, HVX_Vector s1,
                                        HVX_Vector s2, HVX_Vector s3) {
    *(hvx_u32i *)(p +  0) = q4g_f32_to_f16(s0, s1);
    *(hvx_u32i *)(p + 64) = q4g_f32_to_f16(s2, s3);
}

/* Load 4 BF16 taps (tap-major [4][8192]) for 128 contiguous channels starting at ch -> w[tap][0..3] */
static inline void q4g_load_conv_w128(const uint16_t *cw_tap, int ch, HVX_Vector w[4][4]) {
    for (int tap = 0; tap < 4; tap++) {
        const uint16_t *p = cw_tap + (size_t)tap * Q4_GDN_QKV_DIM + (size_t)ch;
        hvx_load_64_bf16_as_2sf(p +  0, &w[tap][0], &w[tap][1]);
        hvx_load_64_bf16_as_2sf(p + 64, &w[tap][2], &w[tap][3]);
    }
}

/* 6-thread HVX fused Qwen4 GDN kernel: disjoint K-head-pair split (hk0..hk1, each owns hv=2*hk, 2*hk+1).
 * Every thread owns 100% disjoint Q, K, V, conv_state, S, y_norm, and replay channels -> 0 internal barriers! */
__attribute__((noinline))
static void exec_q4_gdn(int tid) {
    const int hk0 = ((int)Q4_GDN_HK * tid) / N_HVX_THREADS;
    const int hk1 = ((int)Q4_GDN_HK * (tid + 1)) / N_HVX_THREADS;
    if (hk0 >= hk1) return;

    const int B        = g_q4g.B;
    const int readonly = g_q4g.readonly;
    const int exp_rep  = g_q4g.export_replay;
    const int n_rep    = (exp_rep && B > 1) ? (B - 1) : 0;

    float *const cs0 = g_q4g.conv_state;
    float *const cs1 = g_q4g.conv_state + Q4_GDN_QKV_DIM;
    float *const cs2 = g_q4g.conv_state + 2u * Q4_GDN_QKV_DIM;

    /* Shared RMSNorm weights la_norm[128] BF16 -> 4 FP32 HVX vectors (loaded once per thread) */
    HVX_Vector nw[4];
    hvx_load_64_bf16_as_2sf(g_q4g.norm_w +  0, &nw[0], &nw[1]);
    hvx_load_64_bf16_as_2sf(g_q4g.norm_w + 64, &nw[2], &nw[3]);

    for (int hk = hk0; hk < hk1; hk++) {
        const int qc = hk * 128;
        const int kc = 2048 + hk * 128;

        HVX_Vector q_tok[4][4];
        HVX_Vector k_tok[4][4];

        /* 1. Q & K 4-tap Conv1D + SiLU + L2-norm across t = 0..B-1 */
        {
            HVX_Vector cw[4][4];
            HVX_Vector qs0[4], qs1[4], qs2[4];
            HVX_Vector ks0[4], ks1[4], ks2[4];
            HVX_Vector q_raw[4][4];
            float q_ss[4];

            /* Q channels [qc .. qc+128) */
            q4g_load_conv_w128(g_q4g.conv_w_tap, qc, cw);
            for (int i = 0; i < 4; i++) {
                qs0[i] = *(const hvx_u32i *)(cs0 + qc + i * 32);
                qs1[i] = *(const hvx_u32i *)(cs1 + qc + i * 32);
                qs2[i] = *(const hvx_u32i *)(cs2 + qc + i * 32);
            }
            for (int t = 0; t < B; t++) {
                const float *qsrc = g_q4g.qkv_all + (size_t)t * Q4_GDN_QKV_DIM + (size_t)qc;
                HVX_Vector ssq = Q6_V_vzero();
                for (int i = 0; i < 4; i++) {
                    HVX_Vector x = *(const hvx_u32i *)(qsrc + i * 32);
                    HVX_Vector r = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cw[0][i], qs0[i]),
                                           Q6_Vsf_vmpy_VsfVsf(cw[1][i], qs1[i])),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cw[2][i], qs2[i]),
                                           Q6_Vsf_vmpy_VsfVsf(cw[3][i], x)));
                    qs0[i] = qs1[i]; qs1[i] = qs2[i]; qs2[i] = x;
                    HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(r, hvx_fast_sigmoid_sf(r));
                    q_raw[t][i] = y;
                    ssq = Q6_Vsf_vadd_VsfVsf(ssq, Q6_Vsf_vmpy_VsfVsf(y, y));
                }
                q_ss[t] = hvx_reduce_sf32(ssq);
                if (t < n_rep && g_q4g.conv_snaps) {
                    float *sc = g_q4g.conv_snaps + (size_t)t * 3u * Q4_GDN_QKV_DIM + (size_t)qc;
                    for (int i = 0; i < 4; i++) {
                        *(hvx_u32i *)(sc + 0u * Q4_GDN_QKV_DIM + i * 32) = qs0[i];
                        *(hvx_u32i *)(sc + 1u * Q4_GDN_QKV_DIM + i * 32) = qs1[i];
                        *(hvx_u32i *)(sc + 2u * Q4_GDN_QKV_DIM + i * 32) = qs2[i];
                    }
                }
            }
            if (!readonly) {
                for (int i = 0; i < 4; i++) {
                    *(hvx_u32i *)(cs0 + qc + i * 32) = qs0[i];
                    *(hvx_u32i *)(cs1 + qc + i * 32) = qs1[i];
                    *(hvx_u32i *)(cs2 + qc + i * 32) = qs2[i];
                }
            }

            /* K channels [kc .. kc+128) + simultaneous L2-norm of Q and K */
            q4g_load_conv_w128(g_q4g.conv_w_tap, kc, cw);
            for (int i = 0; i < 4; i++) {
                ks0[i] = *(const hvx_u32i *)(cs0 + kc + i * 32);
                ks1[i] = *(const hvx_u32i *)(cs1 + kc + i * 32);
                ks2[i] = *(const hvx_u32i *)(cs2 + kc + i * 32);
            }
            for (int t = 0; t < B; t++) {
                const float *ksrc = g_q4g.qkv_all + (size_t)t * Q4_GDN_QKV_DIM + (size_t)kc;
                HVX_Vector k_raw[4];
                HVX_Vector ssk = Q6_V_vzero();
                for (int i = 0; i < 4; i++) {
                    HVX_Vector x = *(const hvx_u32i *)(ksrc + i * 32);
                    HVX_Vector r = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cw[0][i], ks0[i]),
                                           Q6_Vsf_vmpy_VsfVsf(cw[1][i], ks1[i])),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cw[2][i], ks2[i]),
                                           Q6_Vsf_vmpy_VsfVsf(cw[3][i], x)));
                    ks0[i] = ks1[i]; ks1[i] = ks2[i]; ks2[i] = x;
                    HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(r, hvx_fast_sigmoid_sf(r));
                    k_raw[i] = y;
                    ssk = Q6_Vsf_vadd_VsfVsf(ssk, Q6_Vsf_vmpy_VsfVsf(y, y));
                }
                if (t < n_rep && g_q4g.conv_snaps) {
                    float *sc = g_q4g.conv_snaps + (size_t)t * 3u * Q4_GDN_QKV_DIM + (size_t)kc;
                    for (int i = 0; i < 4; i++) {
                        *(hvx_u32i *)(sc + 0u * Q4_GDN_QKV_DIM + i * 32) = ks0[i];
                        *(hvx_u32i *)(sc + 1u * Q4_GDN_QKV_DIM + i * 32) = ks1[i];
                        *(hvx_u32i *)(sc + 2u * Q4_GDN_QKV_DIM + i * 32) = ks2[i];
                    }
                }
                /* 1 / sqrt(128) = 0.0883883476f, eps = 1e-6f */
                union { float f; int32_t i; } uq, uk;
                uq.f = 0.0883883476f * fast_inv_sqrtf(q_ss[t] + 1e-6f);
                uk.f = fast_inv_sqrtf(hvx_reduce_sf32(ssk) + 1e-6f);
                HVX_Vector viq = Q6_V_vsplat_R(uq.i);
                HVX_Vector vik = Q6_V_vsplat_R(uk.i);
                for (int i = 0; i < 4; i++) {
                    q_tok[t][i] = Q6_Vsf_vmpy_VsfVsf(q_raw[t][i], viq);
                    k_tok[t][i] = Q6_Vsf_vmpy_VsfVsf(k_raw[i],    vik);
                }
                if (t < n_rep && g_q4g.replay_qkv) {
                    float *rq = g_q4g.replay_qkv + (size_t)t * Q4_GDN_QKV_DIM;
                    for (int i = 0; i < 4; i++) {
                        *(hvx_u32i *)(rq + qc + i * 32) = q_tok[t][i];
                        *(hvx_u32i *)(rq + kc + i * 32) = k_tok[t][i];
                    }
                }
            }
            if (!readonly) {
                for (int i = 0; i < 4; i++) {
                    *(hvx_u32i *)(cs0 + kc + i * 32) = ks0[i];
                    *(hvx_u32i *)(cs1 + kc + i * 32) = ks1[i];
                    *(hvx_u32i *)(cs2 + kc + i * 32) = ks2[i];
                }
            }
        }

        /* 2. Two paired V-heads: hv = 2*hk and 2*hk + 1 */
        for (int sub = 0; sub < 2; sub++) {
            const int hv = (hk << 1) + sub;
            const int vc = 4096 + hv * 128;

            float v_tok[4][128] __attribute__((aligned(128)));
            {
                HVX_Vector cw[4][4];
                HVX_Vector vs0[4], vs1[4], vs2[4];
                q4g_load_conv_w128(g_q4g.conv_w_tap, vc, cw);
                for (int i = 0; i < 4; i++) {
                    vs0[i] = *(const hvx_u32i *)(cs0 + vc + i * 32);
                    vs1[i] = *(const hvx_u32i *)(cs1 + vc + i * 32);
                    vs2[i] = *(const hvx_u32i *)(cs2 + vc + i * 32);
                }
                for (int t = 0; t < B; t++) {
                    const float *vsrc = g_q4g.qkv_all + (size_t)t * Q4_GDN_QKV_DIM + (size_t)vc;
                    for (int i = 0; i < 4; i++) {
                        HVX_Vector x = *(const hvx_u32i *)(vsrc + i * 32);
                        HVX_Vector r = Q6_Vsf_vadd_VsfVsf(
                            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cw[0][i], vs0[i]),
                                               Q6_Vsf_vmpy_VsfVsf(cw[1][i], vs1[i])),
                            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cw[2][i], vs2[i]),
                                               Q6_Vsf_vmpy_VsfVsf(cw[3][i], x)));
                        vs0[i] = vs1[i]; vs1[i] = vs2[i]; vs2[i] = x;
                        HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(r, hvx_fast_sigmoid_sf(r));
                        *(HVX_Vector *)(v_tok[t] + i * 32) = y;
                        if (t < n_rep && g_q4g.replay_qkv) {
                            *(hvx_u32i *)(g_q4g.replay_qkv + (size_t)t * Q4_GDN_QKV_DIM + vc + i * 32) = y;
                        }
                    }
                    if (t < n_rep && g_q4g.conv_snaps) {
                        float *sc = g_q4g.conv_snaps + (size_t)t * 3u * Q4_GDN_QKV_DIM + (size_t)vc;
                        for (int i = 0; i < 4; i++) {
                            *(hvx_u32i *)(sc + 0u * Q4_GDN_QKV_DIM + i * 32) = vs0[i];
                            *(hvx_u32i *)(sc + 1u * Q4_GDN_QKV_DIM + i * 32) = vs1[i];
                            *(hvx_u32i *)(sc + 2u * Q4_GDN_QKV_DIM + i * 32) = vs2[i];
                        }
                    }
                }
                if (!readonly) {
                    for (int i = 0; i < 4; i++) {
                        *(hvx_u32i *)(cs0 + vc + i * 32) = vs0[i];
                        *(hvx_u32i *)(cs1 + vc + i * 32) = vs1[i];
                        *(hvx_u32i *)(cs2 + vc + i * 32) = vs2[i];
                    }
                }
            }

            /* Exact decay & beta per token t = 0..B-1 (matches qwen4_engine.c:4340 / qwen4_batch.h:3196) */
            const float A_exp = g_q4g.a_exp[hv];
            const float dt_b  = g_q4g.dt_bias[hv];
            float betas[4], decays[4];
            HVX_Vector vdec[4];
            for (int t = 0; t < B; t++) {
                const float *abt = g_q4g.ab_all + (size_t)t * Q4_GDN_AB_DIM;
                float at = abt[hv];
                float bt = abt[32 + hv];
                float sp_in = at + dt_b;
                float sp = (sp_in > 20.0f) ? sp_in :
                           ((sp_in < -20.0f) ? 0.0f : n5g_fast_logf(1.0f + fast_expf(sp_in)));
                betas[t]  = fast_sigmoid(bt);
                decays[t] = fast_expf(A_exp * sp);
                union { float f; int32_t i; } ud;
                ud.f = decays[t];
                vdec[t] = Q6_V_vsplat_R(ud.i);
            }

            /* 3. 4-row-unrolled FP16 -> FP32 (across B=1..4) -> FP16 DeltaNet recurrence */
            const size_t head_elems = (size_t)Q4_GDN_DV * Q4_GDN_DK; /* 16,384 FP16 = 32 KiB */
            const uint16_t *S_in_h  = g_q4g.s_in + (size_t)hv * head_elems;
            uint16_t       *S_out_h = readonly ? (uint16_t *)0 : (g_q4g.s_out + (size_t)hv * head_elems);
            uint16_t       *S_snp_h = g_q4g.snap_s_pre ? (g_q4g.snap_s_pre + (size_t)hv * head_elems) : (uint16_t *)0;

            float yh[4][128] __attribute__((aligned(128)));
            float ss[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            hex_l2fetch(S_in_h, 256u, 256u, 16u);
            for (int dv = 0; dv < (int)Q4_GDN_DV; dv += 4) {
                if ((dv & 7) == 0 && dv + 16 < (int)Q4_GDN_DV) {
                    hex_l2fetch(S_in_h + (size_t)(dv + 16) * Q4_GDN_DK, 256u, 256u, 8u);
                }

                HVX_Vector s00, s01, s02, s03;
                HVX_Vector s10, s11, s12, s13;
                HVX_Vector s20, s21, s22, s23;
                HVX_Vector s30, s31, s32, s33;

                if (S_snp_h) {
                    HVX_Vector r0, r1;
                    q4g_load_f16_row128(S_in_h + (size_t)(dv + 0) * 128u, &s00, &s01, &s02, &s03, &r0, &r1);
                    *(hvx_u32i *)(S_snp_h + (size_t)(dv + 0) * 128u +  0) = r0;
                    *(hvx_u32i *)(S_snp_h + (size_t)(dv + 0) * 128u + 64) = r1;
                    q4g_load_f16_row128(S_in_h + (size_t)(dv + 1) * 128u, &s10, &s11, &s12, &s13, &r0, &r1);
                    *(hvx_u32i *)(S_snp_h + (size_t)(dv + 1) * 128u +  0) = r0;
                    *(hvx_u32i *)(S_snp_h + (size_t)(dv + 1) * 128u + 64) = r1;
                    q4g_load_f16_row128(S_in_h + (size_t)(dv + 2) * 128u, &s20, &s21, &s22, &s23, &r0, &r1);
                    *(hvx_u32i *)(S_snp_h + (size_t)(dv + 2) * 128u +  0) = r0;
                    *(hvx_u32i *)(S_snp_h + (size_t)(dv + 2) * 128u + 64) = r1;
                    q4g_load_f16_row128(S_in_h + (size_t)(dv + 3) * 128u, &s30, &s31, &s32, &s33, &r0, &r1);
                    *(hvx_u32i *)(S_snp_h + (size_t)(dv + 3) * 128u +  0) = r0;
                    *(hvx_u32i *)(S_snp_h + (size_t)(dv + 3) * 128u + 64) = r1;
                } else {
                    q4g_load_f16_row128(S_in_h + (size_t)(dv + 0) * 128u, &s00, &s01, &s02, &s03, 0, 0);
                    q4g_load_f16_row128(S_in_h + (size_t)(dv + 1) * 128u, &s10, &s11, &s12, &s13, 0, 0);
                    q4g_load_f16_row128(S_in_h + (size_t)(dv + 2) * 128u, &s20, &s21, &s22, &s23, 0, 0);
                    q4g_load_f16_row128(S_in_h + (size_t)(dv + 3) * 128u, &s30, &s31, &s32, &s33, 0, 0);
                }

                for (int t = 0; t < B; t++) {
                    const HVX_Vector vd_t = vdec[t];
                    const HVX_Vector k0 = k_tok[t][0], k1 = k_tok[t][1], k2 = k_tok[t][2], k3 = k_tok[t][3];

                    /* Scale 4 rows by decay and compute kv_mem = dot(s_r, k) */
                    s00 = Q6_Vsf_vmpy_VsfVsf(s00, vd_t); s01 = Q6_Vsf_vmpy_VsfVsf(s01, vd_t);
                    s02 = Q6_Vsf_vmpy_VsfVsf(s02, vd_t); s03 = Q6_Vsf_vmpy_VsfVsf(s03, vd_t);
                    HVX_Vector m0 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s00, k0), Q6_Vsf_vmpy_VsfVsf(s01, k1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s02, k2), Q6_Vsf_vmpy_VsfVsf(s03, k3)));

                    s10 = Q6_Vsf_vmpy_VsfVsf(s10, vd_t); s11 = Q6_Vsf_vmpy_VsfVsf(s11, vd_t);
                    s12 = Q6_Vsf_vmpy_VsfVsf(s12, vd_t); s13 = Q6_Vsf_vmpy_VsfVsf(s13, vd_t);
                    HVX_Vector m1 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s10, k0), Q6_Vsf_vmpy_VsfVsf(s11, k1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s12, k2), Q6_Vsf_vmpy_VsfVsf(s13, k3)));

                    s20 = Q6_Vsf_vmpy_VsfVsf(s20, vd_t); s21 = Q6_Vsf_vmpy_VsfVsf(s21, vd_t);
                    s22 = Q6_Vsf_vmpy_VsfVsf(s22, vd_t); s23 = Q6_Vsf_vmpy_VsfVsf(s23, vd_t);
                    HVX_Vector m2 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s20, k0), Q6_Vsf_vmpy_VsfVsf(s21, k1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s22, k2), Q6_Vsf_vmpy_VsfVsf(s23, k3)));

                    s30 = Q6_Vsf_vmpy_VsfVsf(s30, vd_t); s31 = Q6_Vsf_vmpy_VsfVsf(s31, vd_t);
                    s32 = Q6_Vsf_vmpy_VsfVsf(s32, vd_t); s33 = Q6_Vsf_vmpy_VsfVsf(s33, vd_t);
                    HVX_Vector m3 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s30, k0), Q6_Vsf_vmpy_VsfVsf(s31, k1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s32, k2), Q6_Vsf_vmpy_VsfVsf(s33, k3)));

                    float kvm[4];
                    n5g_reduce4_sf32(m0, m1, m2, m3, kvm);

                    const float bt = betas[t];
                    union { float f; int32_t i; } u0, u1, u2, u3;
                    u0.f = (v_tok[t][dv + 0] - kvm[0]) * bt;
                    u1.f = (v_tok[t][dv + 1] - kvm[1]) * bt;
                    u2.f = (v_tok[t][dv + 2] - kvm[2]) * bt;
                    u3.f = (v_tok[t][dv + 3] - kvm[3]) * bt;
                    HVX_Vector d0 = Q6_V_vsplat_R(u0.i), d1 = Q6_V_vsplat_R(u1.i);
                    HVX_Vector d2 = Q6_V_vsplat_R(u2.i), d3 = Q6_V_vsplat_R(u3.i);

                    /* Rank-1 update s_r += delta_r * k and query projection dot(s_r, q) */
                    const HVX_Vector q0 = q_tok[t][0], q1 = q_tok[t][1], q2 = q_tok[t][2], q3 = q_tok[t][3];

                    s00 = Q6_Vsf_vadd_VsfVsf(s00, Q6_Vsf_vmpy_VsfVsf(d0, k0));
                    s01 = Q6_Vsf_vadd_VsfVsf(s01, Q6_Vsf_vmpy_VsfVsf(d0, k1));
                    s02 = Q6_Vsf_vadd_VsfVsf(s02, Q6_Vsf_vmpy_VsfVsf(d0, k2));
                    s03 = Q6_Vsf_vadd_VsfVsf(s03, Q6_Vsf_vmpy_VsfVsf(d0, k3));
                    HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s00, q0), Q6_Vsf_vmpy_VsfVsf(s01, q1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s02, q2), Q6_Vsf_vmpy_VsfVsf(s03, q3)));

                    s10 = Q6_Vsf_vadd_VsfVsf(s10, Q6_Vsf_vmpy_VsfVsf(d1, k0));
                    s11 = Q6_Vsf_vadd_VsfVsf(s11, Q6_Vsf_vmpy_VsfVsf(d1, k1));
                    s12 = Q6_Vsf_vadd_VsfVsf(s12, Q6_Vsf_vmpy_VsfVsf(d1, k2));
                    s13 = Q6_Vsf_vadd_VsfVsf(s13, Q6_Vsf_vmpy_VsfVsf(d1, k3));
                    HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s10, q0), Q6_Vsf_vmpy_VsfVsf(s11, q1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s12, q2), Q6_Vsf_vmpy_VsfVsf(s13, q3)));

                    s20 = Q6_Vsf_vadd_VsfVsf(s20, Q6_Vsf_vmpy_VsfVsf(d2, k0));
                    s21 = Q6_Vsf_vadd_VsfVsf(s21, Q6_Vsf_vmpy_VsfVsf(d2, k1));
                    s22 = Q6_Vsf_vadd_VsfVsf(s22, Q6_Vsf_vmpy_VsfVsf(d2, k2));
                    s23 = Q6_Vsf_vadd_VsfVsf(s23, Q6_Vsf_vmpy_VsfVsf(d2, k3));
                    HVX_Vector y2 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s20, q0), Q6_Vsf_vmpy_VsfVsf(s21, q1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s22, q2), Q6_Vsf_vmpy_VsfVsf(s23, q3)));

                    s30 = Q6_Vsf_vadd_VsfVsf(s30, Q6_Vsf_vmpy_VsfVsf(d3, k0));
                    s31 = Q6_Vsf_vadd_VsfVsf(s31, Q6_Vsf_vmpy_VsfVsf(d3, k1));
                    s32 = Q6_Vsf_vadd_VsfVsf(s32, Q6_Vsf_vmpy_VsfVsf(d3, k2));
                    s33 = Q6_Vsf_vadd_VsfVsf(s33, Q6_Vsf_vmpy_VsfVsf(d3, k3));
                    HVX_Vector y3 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s30, q0), Q6_Vsf_vmpy_VsfVsf(s31, q1)),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s32, q2), Q6_Vsf_vmpy_VsfVsf(s33, q3)));

                    float y4[4];
                    n5g_reduce4_sf32(y0, y1, y2, y3, y4);
                    yh[t][dv + 0] = y4[0]; yh[t][dv + 1] = y4[1];
                    yh[t][dv + 2] = y4[2]; yh[t][dv + 3] = y4[3];
                    ss[t] += y4[0] * y4[0] + y4[1] * y4[1] + y4[2] * y4[2] + y4[3] * y4[3];
                }

                if (S_out_h) {
                    q4g_store_f16_row128(S_out_h + (size_t)(dv + 0) * 128u, s00, s01, s02, s03);
                    q4g_store_f16_row128(S_out_h + (size_t)(dv + 1) * 128u, s10, s11, s12, s13);
                    q4g_store_f16_row128(S_out_h + (size_t)(dv + 2) * 128u, s20, s21, s22, s23);
                    q4g_store_f16_row128(S_out_h + (size_t)(dv + 3) * 128u, s30, s31, s32, s33);
                }
            }

            /* 4. Exact RMSNorm(yh, la_norm) * sigmoid(z) (eps = 1e-6f; NOTE: sigmoid(z), NOT silu!) */
            for (int t = 0; t < B; t++) {
                union { float f; int32_t i; } uinv;
                uinv.f = fast_inv_sqrtf(ss[t] * (1.0f / 128.0f) + 1e-6f);
                HVX_Vector vinv = Q6_V_vsplat_R(uinv.i);
                const float *zh = g_q4g.z_all  + (size_t)t * Q4_GDN_Z_DIM + (size_t)hv * 128u;
                float       *yo = g_q4g.y_norm + (size_t)t * Q4_GDN_Z_DIM + (size_t)hv * 128u;
                for (int i = 0; i < 4; i++) {
                    HVX_Vector yv = *(const HVX_Vector *)(yh[t] + i * 32);
                    HVX_Vector zv = *(const hvx_u32i *)(zh + i * 32);
                    HVX_Vector yn = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yv, vinv), nw[i]);
                    *(hvx_u32i *)(yo + i * 32) = Q6_Vsf_vmpy_VsfVsf(yn, hvx_fast_sigmoid_sf(zv));
                }
            }
        }
    }
}

static int run_q4_gdn_step(const q4_cmd_q4_gdn_t *cmd, uint32_t *out_y_bytes,
                           uint32_t *out_replay_bytes) {
    if (!cmd || !out_y_bytes || !out_replay_bytes) return 0;
    *out_y_bytes = 0u;
    *out_replay_bytes = 0u;

    if (cmd->flags & Q4_GDN_F_SYNC_ONLY) {
        if (cmd->s_in_va && cmd->state_fd_sz) {
            q4_dcache_flush(cmd->s_in_va, cmd->state_fd_sz);
        }
        return 1;
    }

    const uint32_t B        = cmd->batch;
    const int skip_out      = (cmd->flags & Q4_GDN_F_SKIP_OUT_PROJ) != 0u;
    const int readonly      = (cmd->flags & Q4_GDN_F_READONLY) != 0u;
    const int multi_branch  = (cmd->flags & Q4_GDN_F_MULTI_BRANCH) != 0u;
    const int exp_rep       = (!multi_branch && (cmd->flags & Q4_GDN_F_EXPORT_REPLAY) != 0u && (B > 1u));
    const uint32_t s_out_va = (!multi_branch && (cmd->flags & Q4_GDN_F_S_SEPARATE) && cmd->s_out_va)
                                  ? cmd->s_out_va : cmd->s_in_va;

    if (B < 1u || B > (multi_branch ? 3u : 4u)) return 0;
    if ((cmd->x_off & 127u) != 0u || (cmd->ab_off & 127u) != 0u || (cmd->y_off & 127u) != 0u) return 0;
    if (!cmd->qkv_va || !cmd->z_va || (!skip_out && !cmd->out_va) || !cmd->const_va) return 0;
    if ((cmd->const_va & 127u) != 0u) return 0;
    if (multi_branch) {
        for (uint32_t t = 0u; t < B; t++) {
            if (!cmd->branch_state_va[t] || (cmd->branch_state_va[t] & 127u) != 0u) return 0;
        }
    } else {
        if (!cmd->s_in_va || !s_out_va || !cmd->conv_s_va) return 0;
        if ((cmd->s_in_va & 127u) != 0u || (s_out_va & 127u) != 0u ||
            (cmd->conv_s_va & 127u) != 0u) return 0;
    }

    const uint32_t x_bytes     = B * Q4_GDN_DIM * 4u;
    const uint32_t ab_bytes    = B * Q4_GDN_AB_DIM * 4u;
    const uint32_t y_bytes     = B * (skip_out ? Q4_GDN_Z_DIM : Q4_GDN_DIM) * 4u;
    const uint32_t qkv_bytes   = B * Q4_GDN_QKV_DIM * 4u;
    const uint32_t z_bytes     = B * Q4_GDN_Z_DIM * 4u;
    const uint32_t ynorm_bytes = B * Q4_GDN_Z_DIM * 4u;

    const uint32_t scratch_off = cmd->scratch_off ? cmd->scratch_off : ((cmd->y_off + y_bytes + 127u) & ~127u);
    if ((scratch_off & 127u) != 0u) return 0;
    if (x_bytes > Q4_NPU_IO_TOTAL || cmd->x_off > Q4_NPU_IO_TOTAL - x_bytes ||
        ab_bytes > Q4_NPU_IO_TOTAL || cmd->ab_off > Q4_NPU_IO_TOTAL - ab_bytes ||
        y_bytes > Q4_NPU_IO_TOTAL || cmd->y_off > Q4_NPU_IO_TOTAL - y_bytes) return 0;

    const uint32_t qkv_off   = scratch_off;
    const uint32_t qkv_pad   = (qkv_bytes + 127u) & ~127u;
    const uint32_t z_pad     = (z_bytes + 127u) & ~127u;
    const uint32_t ynorm_pad = skip_out ? 0u : ((ynorm_bytes + 127u) & ~127u);
    if (qkv_pad > Q4_NPU_IO_TOTAL || qkv_off > Q4_NPU_IO_TOTAL - qkv_pad) return 0;
    const uint32_t z_off = qkv_off + qkv_pad;
    if (z_pad > Q4_NPU_IO_TOTAL || z_off > Q4_NPU_IO_TOTAL - z_pad) return 0;
    const uint32_t ynorm_off   = skip_out ? cmd->y_off : (z_off + z_pad);
    const uint32_t scratch_end = skip_out ? (z_off + z_pad) : (ynorm_off + ynorm_pad);
    if (scratch_end > Q4_NPU_IO_TOTAL) return 0;

    uint32_t replay_total = 0u;
    float *replay_qkv_ptr = (float *)0;
    float *conv_snaps_ptr = (float *)0;
    uint16_t *snap_s_ptr  = (uint16_t *)0;
    if (exp_rep) {
        const uint32_t n_rep = B - 1u;
        const uint32_t rq_bytes = n_rep * Q4_GDN_QKV_DIM * 4u;
        const uint32_t cs_bytes = n_rep * Q4_GDN_CONV_BYTES;
        replay_total = rq_bytes + cs_bytes;
        if (!cmd->replay_off || (cmd->replay_off & 127u) != 0u ||
            cmd->replay_off < scratch_end ||
            replay_total > Q4_NPU_IO_TOTAL - cmd->replay_off) return 0;
        replay_qkv_ptr = (float *)(g_io_base + cmd->replay_off);
        conv_snaps_ptr = (float *)(g_io_base + cmd->replay_off + rq_bytes);
        if (cmd->snap_s_off) {
            if ((cmd->snap_s_off & 127u) != 0u ||
                cmd->snap_s_off < cmd->replay_off + replay_total ||
                Q4_GDN_S_BYTES > Q4_NPU_IO_TOTAL - cmd->snap_s_off) return 0;
            snap_s_ptr = (uint16_t *)(g_io_base + cmd->snap_s_off);
        }
    }

    /* Stage 1: Merged Tile32 Q4_g64 DMA GEMM (la_qkv + la_z, 1x activation quant!) */
    q4_cmd_gemv_t g;
    for (int i = 0; i < (int)(sizeof(g) / 4); i++) ((uint32_t *)&g)[i] = 0u;
    g.op              = Q4_OP_Q4_TILE32_DMA;
    g.seq             = cmd->seq;
    g.in_dim          = Q4_GDN_DIM;
    g.group_size      = 64u;
    g.n_mats          = 2u;
    g.x_off           = cmd->x_off;
    g.batch           = B;
    g.mats[0].w_va    = cmd->qkv_va;
    g.mats[0].out_dim = Q4_GDN_QKV_DIM;
    g.mats[0].y_off   = qkv_off;
    g.mats[1].w_va    = cmd->z_va;
    g.mats[1].out_dim = Q4_GDN_Z_DIM;
    g.mats[1].y_off   = z_off;
    if (!run_q4_tile32_dma(&g)) return 0;

    /* Stage 2: Async VTCM preload of la_out (4.5 MiB) hidden behind cache-inval + 6-thread HVX DeltaNet! */
    int did_pre = 0;
    if (!skip_out) {
        const uint32_t out_bytes = (Q4_GDN_DIM >> 5) * (Q4_GDN_Z_DIM >> 6) * Q4_T32_GRP_BYTES;
        size_t sc_sz = 0;
        uint8_t *sc_ptr = vtcm_dma_scratch(&sc_sz);
        if (sc_ptr && out_bytes <= (uint32_t)sc_sz) {
            vtcm_preload_drain();
            dma_fill_desc0(&g_q4g_pre_desc, (const void *)(uintptr_t)cmd->out_va, sc_ptr, out_bytes, 1u);
            Q6_dmstart_A(&g_q4g_pre_desc.d);
            g_vtcm_pre_va    = cmd->out_va;
            g_vtcm_pre_bytes = out_bytes;
            did_pre = 1;
        }
    }

    /* Stage 2b: Invalidate stale CDSP L2 lines if host mutated S / conv_state (overlaps la_out DMA!) */
    if (cmd->flags & Q4_GDN_F_INVAL_STATE) {
        if (multi_branch) {
            const uint32_t imask = cmd->active_mask ? cmd->active_mask : ((1u << B) - 1u);
            for (uint32_t t = 0u; t < B; t++) {
                if (imask & (1u << t)) {
                    q4_dcache_inval(cmd->branch_state_va[t], Q4_GDN_STATE_STRIDE);
                }
            }
        } else {
            q4_dcache_inval(cmd->s_in_va, Q4_GDN_S_BYTES);
            q4_dcache_inval(cmd->conv_s_va, Q4_GDN_CONV_BYTES);
        }
    }

    /* Stage 2c: 6-thread HVX L2-coherent Conv1D + SiLU + L2-norm + FP16 DeltaNet + RMSNorm * sigmoid(z) */
    const uintptr_t cb = (uintptr_t)cmd->const_va;
    g_q4g.conv_w_tap = (const uint16_t *)(cb + Q4_GDN_CONST_CONV_OFF);
    g_q4g.a_exp      = (const float *)(cb + Q4_GDN_CONST_AEXP_OFF);
    g_q4g.dt_bias    = (const float *)(cb + Q4_GDN_CONST_DTB_OFF);
    g_q4g.norm_w     = (const uint16_t *)(cb + Q4_GDN_CONST_NORM_OFF);
    if (multi_branch) {
        g_q4g.replay_qkv    = (float *)0;
        g_q4g.conv_snaps    = (float *)0;
        g_q4g.snap_s_pre    = (uint16_t *)0;
        g_q4g.B             = 1;
        g_q4g.readonly      = readonly;
        g_q4g.export_replay = 0;
        for (uint32_t t = 0u; t < B; t++) {
            const uint32_t bva = cmd->branch_state_va[t];
            g_q4g.qkv_all    = (const float *)(g_io_base + qkv_off) + (size_t)t * Q4_GDN_QKV_DIM;
            g_q4g.z_all      = (const float *)(g_io_base + z_off)   + (size_t)t * Q4_GDN_Z_DIM;
            g_q4g.ab_all     = (const float *)(g_io_base + cmd->ab_off) + (size_t)t * Q4_GDN_AB_DIM;
            g_q4g.s_in       = (const uint16_t *)(uintptr_t)bva;
            g_q4g.s_out      = (uint16_t *)(uintptr_t)bva;
            g_q4g.conv_state = (float *)(uintptr_t)(bva + Q4_GDN_S_BYTES);
            g_q4g.y_norm     = (float *)(g_io_base + ynorm_off) + (size_t)t * Q4_GDN_Z_DIM;
            dispatch_hvx(JOB_Q4_GDN);
        }
        if ((cmd->flags & Q4_GDN_F_FLUSH_STATE) && !readonly) {
            for (uint32_t t = 0u; t < B; t++) {
                q4_dcache_flush(cmd->branch_state_va[t], Q4_GDN_STATE_STRIDE);
            }
        }
    } else {
        g_q4g.qkv_all       = (const float *)(g_io_base + qkv_off);
        g_q4g.z_all         = (const float *)(g_io_base + z_off);
        g_q4g.ab_all        = (const float *)(g_io_base + cmd->ab_off);
        g_q4g.conv_state    = (float *)(uintptr_t)cmd->conv_s_va;
        g_q4g.s_in          = (const uint16_t *)(uintptr_t)cmd->s_in_va;
        g_q4g.s_out         = (uint16_t *)(uintptr_t)s_out_va;
        g_q4g.y_norm        = (float *)(g_io_base + ynorm_off);
        g_q4g.replay_qkv    = replay_qkv_ptr;
        g_q4g.conv_snaps    = conv_snaps_ptr;
        g_q4g.snap_s_pre    = snap_s_ptr;
        g_q4g.B             = (int)B;
        g_q4g.readonly      = readonly;
        g_q4g.export_replay = exp_rep;
        dispatch_hvx(JOB_Q4_GDN);

        /* Stage 3: Optional DSP->DDR state flush when requested by host */
        if ((cmd->flags & Q4_GDN_F_FLUSH_STATE) && !readonly) {
            q4_dcache_flush(s_out_va, Q4_GDN_S_BYTES);
            q4_dcache_flush(cmd->conv_s_va, Q4_GDN_CONV_BYTES);
        }
    }

    /* Stage 4: la_out Tile32 Q4_g64 DMA GEMM (K=4096 -> M=2048, hits VTCM preload fast path!) */
    if (!skip_out) {
        for (int i = 0; i < (int)(sizeof(g) / 4); i++) ((uint32_t *)&g)[i] = 0u;
        g.op              = Q4_OP_Q4_TILE32_DMA;
        g.seq             = cmd->seq;
        g.in_dim          = Q4_GDN_Z_DIM;
        g.group_size      = 64u;
        g.n_mats          = 1u;
        g.x_off           = ynorm_off;
        g.batch           = B;
        g.mats[0].w_va    = cmd->out_va;
        g.mats[0].out_dim = Q4_GDN_DIM;
        g.mats[0].y_off   = cmd->y_off;
        int ok = run_q4_tile32_dma(&g);
        if (!ok && did_pre) vtcm_preload_drain();
        if (!ok) return 0;
    }

    *out_y_bytes      = y_bytes;
    *out_replay_bytes = replay_total;
    return 1;
}

#endif /* QWEN4_GDN_STEP_H */
