/* Direct FP16 HMX Gated DeltaNet (Phase 3) & Causal FlashAttention (Phase 4)
 * for Hexagon v75 (4xHVX-128B + 8 MiB VTCM).
 * Included by qwen4_skel.c right after qwen4_hmx_fp16.h.
 *
 * Overlays hmx_f16_sc() (64 KiB-aligned inside g_hmx strictly BEFORE g_hmx->bias)
 * so ZERO extra VTCM is consumed and NO HMX mxmem burst ever crosses 0xff400000.
 */

/* Pure-HVX 32-lane FP32 exp(x), <1e-6 accuracy across [-80, 80]; returns 0 for x <= -80. */
static inline HVX_Vector hvx_fast_exp_sf(HVX_Vector x) {
    const HVX_Vector vsign    = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_lo     = Q6_V_vsplat_R((int32_t)0xc2a00000u); /* -80.0f */
    const HVX_Vector v_hi     = Q6_V_vsplat_R((int32_t)0x42a00000u); /* +80.0f */
    const HVX_Vector v_half   = Q6_V_vsplat_R((int32_t)0x3f000000u); /* 0.5f */
    const HVX_Vector v_one    = Q6_V_vsplat_R((int32_t)0x3f800000u); /* 1.0f */
    const HVX_Vector v_invln2 = Q6_V_vsplat_R((int32_t)0x3fb8aa3bu); /* 1.44269504f */
    const HVX_Vector v_ln2hi  = Q6_V_vsplat_R((int32_t)0x3f318000u); /* 0.693359375f */
    const HVX_Vector v_ln2lo  = Q6_V_vsplat_R((int32_t)0xb95e8083u); /* -2.1219444e-4f */
    const HVX_Vector v_c2     = Q6_V_vsplat_R((int32_t)0x3f000000u); /* 0.5f */
    const HVX_Vector v_c3     = Q6_V_vsplat_R((int32_t)0x3e2aaaabu); /* 1/6 */
    const HVX_Vector v_c4     = Q6_V_vsplat_R((int32_t)0x3d2aaaabu); /* 1/24 */
    const HVX_Vector v_c5     = Q6_V_vsplat_R((int32_t)0x3c088889u); /* 1/120 */
    const HVX_Vector v_127    = Q6_V_vsplat_R(127);

    HVX_VectorPred q_zero = Q6_Q_vcmp_gt_VsfVsf(v_lo, x);
    HVX_Vector xc = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, v_lo), v_hi);

    HVX_Vector kf  = Q6_Vsf_vmpy_VsfVsf(xc, v_invln2);
    HVX_Vector rnd = Q6_V_vor_VV(Q6_V_vand_VV(kf, vsign), v_half);
    HVX_Vector vk  = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(kf, rnd));
    HVX_Vector vkf = Q6_Vsf_equals_Vw(vk);

    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vsub_VsfVsf(xc, Q6_Vsf_vmpy_VsfVsf(vkf, v_ln2hi)),
                                      Q6_Vsf_vmpy_VsfVsf(vkf, v_ln2lo));
    HVX_Vector p = Q6_Vsf_vadd_VsfVsf(v_c4, Q6_Vsf_vmpy_VsfVsf(r, v_c5));
    p = Q6_Vsf_vadd_VsfVsf(v_c3, Q6_Vsf_vmpy_VsfVsf(r, p));
    p = Q6_Vsf_vadd_VsfVsf(v_c2, Q6_Vsf_vmpy_VsfVsf(r, p));
    p = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r, p));
    p = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r, p));

    HVX_Vector sc = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vk, v_127), 23);
    HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(p, sc);
    return Q6_V_vmux_QVV(q_zero, Q6_V_vzero(), res);
}

/* 4-way pipelined HVX 32-lane FP32 exp(x), degree-4 Horner (<4e-5 err across [-80, 80]), fills all Vsf slots! */
static inline void hvx_fast_exp_sf4(HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
                                    HVX_Vector *e0, HVX_Vector *e1, HVX_Vector *e2, HVX_Vector *e3) {
    const HVX_Vector v_lo     = Q6_V_vsplat_R((int32_t)0xc2a00000u); /* -80.0f */
    const HVX_Vector v_hi     = Q6_V_vsplat_R((int32_t)0x42a00000u); /* +80.0f */
    const HVX_Vector vsign    = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half   = Q6_V_vsplat_R((int32_t)0x3f000000u);
    const HVX_Vector v_invln2 = Q6_V_vsplat_R((int32_t)0x3fb8aa3bu);

    HVX_VectorPred qz0 = Q6_Q_vcmp_gt_VsfVsf(v_lo, x0), qz1 = Q6_Q_vcmp_gt_VsfVsf(v_lo, x1);
    HVX_VectorPred qz2 = Q6_Q_vcmp_gt_VsfVsf(v_lo, x2), qz3 = Q6_Q_vcmp_gt_VsfVsf(v_lo, x3);
    x0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, v_lo), v_hi);
    x1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x1, v_lo), v_hi);
    x2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x2, v_lo), v_hi);
    x3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x3, v_lo), v_hi);

    HVX_Vector kf0 = Q6_Vsf_vmpy_VsfVsf(x0, v_invln2), kf1 = Q6_Vsf_vmpy_VsfVsf(x1, v_invln2);
    HVX_Vector kf2 = Q6_Vsf_vmpy_VsfVsf(x2, v_invln2), kf3 = Q6_Vsf_vmpy_VsfVsf(x3, v_invln2);
    HVX_Vector vk0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(kf0, Q6_V_vor_VV(Q6_V_vand_VV(kf0, vsign), v_half)));
    HVX_Vector vk1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(kf1, Q6_V_vor_VV(Q6_V_vand_VV(kf1, vsign), v_half)));
    HVX_Vector vk2 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(kf2, Q6_V_vor_VV(Q6_V_vand_VV(kf2, vsign), v_half)));
    HVX_Vector vk3 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(kf3, Q6_V_vor_VV(Q6_V_vand_VV(kf3, vsign), v_half)));

    const HVX_Vector v_ln2 = Q6_V_vsplat_R((int32_t)0x3f317218u); /* 0.69314718f */
    HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vk0), v_ln2));
    HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vk1), v_ln2));
    HVX_Vector r2 = Q6_Vsf_vsub_VsfVsf(x2, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vk2), v_ln2));
    HVX_Vector r3 = Q6_Vsf_vsub_VsfVsf(x3, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vk3), v_ln2));

    const HVX_Vector v_c4  = Q6_V_vsplat_R((int32_t)0x3d2aaaabu); /* 1/24 */
    const HVX_Vector v_c3  = Q6_V_vsplat_R((int32_t)0x3e2aaaabu); /* 1/6  */
    const HVX_Vector v_one = Q6_V_vsplat_R((int32_t)0x3f800000u); /* 1.0f */
    HVX_Vector p0 = Q6_Vsf_vadd_VsfVsf(v_c3, Q6_Vsf_vmpy_VsfVsf(r0, v_c4));
    HVX_Vector p1 = Q6_Vsf_vadd_VsfVsf(v_c3, Q6_Vsf_vmpy_VsfVsf(r1, v_c4));
    HVX_Vector p2 = Q6_Vsf_vadd_VsfVsf(v_c3, Q6_Vsf_vmpy_VsfVsf(r2, v_c4));
    HVX_Vector p3 = Q6_Vsf_vadd_VsfVsf(v_c3, Q6_Vsf_vmpy_VsfVsf(r3, v_c4));
    p0 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(r0, p0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(r1, p1));
    p2 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(r2, p2));
    p3 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(r3, p3));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r0, p0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r1, p1));
    p2 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r2, p2));
    p3 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r3, p3));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r0, p0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r1, p1));
    p2 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r2, p2));
    p3 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r3, p3));

    const HVX_Vector v_127 = Q6_V_vsplat_R(127);
    const HVX_Vector vz    = Q6_V_vzero();
    *e0 = Q6_V_vmux_QVV(qz0, vz, Q6_Vsf_vmpy_VsfVsf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vk0, v_127), 23)));
    *e1 = Q6_V_vmux_QVV(qz1, vz, Q6_Vsf_vmpy_VsfVsf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vk1, v_127), 23)));
    *e2 = Q6_V_vmux_QVV(qz2, vz, Q6_Vsf_vmpy_VsfVsf(p2, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vk2, v_127), 23)));
    *e3 = Q6_V_vmux_QVV(qz3, vz, Q6_Vsf_vmpy_VsfVsf(p3, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vk3, v_127), 23)));
}

static inline void hvx_fast_exp_sf2(HVX_Vector x0, HVX_Vector x1, HVX_Vector *e0, HVX_Vector *e1) {
    const HVX_Vector v_lo     = Q6_V_vsplat_R((int32_t)0xc2a00000u);
    const HVX_Vector v_hi     = Q6_V_vsplat_R((int32_t)0x42a00000u);
    const HVX_Vector vsign    = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half   = Q6_V_vsplat_R((int32_t)0x3f000000u);
    const HVX_Vector v_invln2 = Q6_V_vsplat_R((int32_t)0x3fb8aa3bu);
    HVX_VectorPred qz0 = Q6_Q_vcmp_gt_VsfVsf(v_lo, x0), qz1 = Q6_Q_vcmp_gt_VsfVsf(v_lo, x1);
    x0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, v_lo), v_hi);
    x1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x1, v_lo), v_hi);
    HVX_Vector kf0 = Q6_Vsf_vmpy_VsfVsf(x0, v_invln2), kf1 = Q6_Vsf_vmpy_VsfVsf(x1, v_invln2);
    HVX_Vector vk0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(kf0, Q6_V_vor_VV(Q6_V_vand_VV(kf0, vsign), v_half)));
    HVX_Vector vk1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(kf1, Q6_V_vor_VV(Q6_V_vand_VV(kf1, vsign), v_half)));
    const HVX_Vector v_ln2 = Q6_V_vsplat_R((int32_t)0x3f317218u);
    HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vk0), v_ln2));
    HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vk1), v_ln2));
    const HVX_Vector v_c4  = Q6_V_vsplat_R((int32_t)0x3d2aaaabu);
    const HVX_Vector v_c3  = Q6_V_vsplat_R((int32_t)0x3e2aaaabu);
    const HVX_Vector v_one = Q6_V_vsplat_R((int32_t)0x3f800000u);
    HVX_Vector p0 = Q6_Vsf_vadd_VsfVsf(v_c3, Q6_Vsf_vmpy_VsfVsf(r0, v_c4));
    HVX_Vector p1 = Q6_Vsf_vadd_VsfVsf(v_c3, Q6_Vsf_vmpy_VsfVsf(r1, v_c4));
    p0 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(r0, p0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_half, Q6_Vsf_vmpy_VsfVsf(r1, p1));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r0, p0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r1, p1));
    p0 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r0, p0));
    p1 = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r1, p1));
    const HVX_Vector v_127 = Q6_V_vsplat_R(127);
    const HVX_Vector vz    = Q6_V_vzero();
    *e0 = Q6_V_vmux_QVV(qz0, vz, Q6_Vsf_vmpy_VsfVsf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vk0, v_127), 23)));
    *e1 = Q6_V_vmux_QVV(qz1, vz, Q6_Vsf_vmpy_VsfVsf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vk1, v_127), 23)));
}

/* Exact power-of-2 dynamic scaling: returns scale = 2^e so max|x/scale| in [1, 2). */
static inline void hmx_pow2_scale(float max_abs, float *out_sc, float *out_inv) {
    if (max_abs < 1e-18f) {
        *out_sc = 1.0f; *out_inv = 1.0f;
        return;
    }
    union { float f; uint32_t u; } u;
    u.f = max_abs;
    int32_t e = (int32_t)((u.u & 0x7f800000u) >> 23) - 127;
    if (e > 120) e = 120;
    if (e < -120) e = -120;
    union { float f; uint32_t u; } us, ui;
    us.u = (uint32_t)(e + 127) << 23;
    ui.u = (uint32_t)(-e + 127) << 23;
    *out_sc  = us.f;
    *out_inv = ui.f;
}

static inline void hmx_f16_tile_mac(const void *act_ptr, const void *wt_ptr, void *out_ptr, uint32_t range_bytes) {
    __asm__ volatile(
        "mxclracc.hf\n"
        "{ activation.hf = mxmem(%0, %2):deep\n"
        "  weight.hf = mxmem(%1, %2) }\n"
        "mxmem(%3, %4):after.hf = acc\n"
        :: "r"(act_ptr), "r"(wt_ptr), "r"(range_bytes), "r"(out_ptr), "r"(0)
        : "memory");
}

/* ============================================================================
 * Phase 3: Direct FP16 HMX Chunkwise WY Gated DeltaNet (C=64, B=1..128, 32 heads)
 *
 * Key optimizations:
 *   - Head-major FP16 Q[16][B][128], K[16][B][128], V[32][B][128], Z[32][B][128]
 *     eliminates 100% of 4KB/8KB power-of-2 L2 set-conflict thrashing!
 *   - Fast 2-vector QF32 triangular inverse A = (I + M)^{-1} on 4xHVX, then
 *     W = A @ K_s (stays directly in HMX act-tile format!), U = A @ V_s, and
 *     WS = W @ S^T run back-to-back on HMX with ZERO W unpack/repack!
 * ============================================================================ */
#define HMX_DN_WAVE 8
#define HMX_DN_C    64

typedef struct {
    float g_step[128][32]; /* A_exp[hv] * softplus(a[t][hv] + dt_bias[hv]) <= 0 */
    float beta[128][32];   /* sigmoid(b[t][hv]) */
    float la_norm[128];    /* bf16_to_f32(la_norm[dv]) */
} hmx_dn_meta_t;

typedef struct {
    /* All HMX tile arrays are 64 KiB-aligned -> NEVER straddle 4 MiB VTCM boundary! */
    uint16_t S_wt[HMX_DN_WAVE][4][4][1024];      /* 256 KB */
    uint16_t A_tiles[HMX_DN_WAVE][16][1024];     /* 256 KB: Q_act/K_act | A_act[0..3]+W_raw[4..11]+QKtril[12..15] | D_act[0..7]+QKtril[12..15] */
    uint16_t B_tiles[HMX_DN_WAVE][16][1024];     /* 256 KB: K_wt | Ks_wt[0..7]+Vs_wt[8..15] | D_wt[0..7]+Ks_wt[8..15] */
    uint16_t C_tiles[HMX_DN_WAVE][16][1024];     /* 256 KB: KK+QK | WS_raw[0..7]+U_raw[8..15] | QKd[0..7] */
    uint16_t QS_tiles[HMX_DN_WAVE][8][1024];     /* 128 KB: QS[64][128] kept across steps 2..7 */
    uint16_t dS_tiles[HMX_DN_WAVE][16][1024];    /* 256 KB: dS[128][128] = delta^T @ Ks */

    uint16_t S_f16[HMX_DN_WAVE][128][128];       /* 256 KB */
    float    delta_f32[HMX_DN_WAVE][HMX_DN_C][128]; /* 256 KB */
    float    M_f32[HMX_DN_WAVE][HMX_DN_C][64];   /* 128 KB */
    float    A_inv[HMX_DN_WAVE][HMX_DN_C][64];   /* 128 KB: (I + M)^{-1} */
    float    QK_f32[HMX_DN_WAVE][HMX_DN_C][64];  /* 128 KB */
    float    Q_f32[HMX_DN_WAVE/2][HMX_DN_C][128];/* 128 KB (4 unique hk) */
    float    K_f32[HMX_DN_WAVE/2][HMX_DN_C][128];/* 128 KB (4 unique hk) */

    float    G[HMX_DN_WAVE][HMX_DN_C];
    float    expG[HMX_DN_WAVE][HMX_DN_C];
    float    beta[HMX_DN_WAVE][HMX_DN_C];
    float    a_sc[HMX_DN_WAVE][2];       /* per-row-block (mt=0,1) exact power-of-2 scale of A */
    float    qk_sc[HMX_DN_WAVE][HMX_DN_C];
    float    ks_sc[HMX_DN_WAVE];
    float    vs_sc[HMX_DN_WAVE];
    float    d_sc[HMX_DN_WAVE];
    float    la_norm[128] __attribute__((aligned(128)));
    uint16_t bias_1[128]  __attribute__((aligned(256)));
} hmx_dn_scratch_t;

_Static_assert(sizeof(hmx_dn_scratch_t) + 65536u <= offsetof(hmx_scratch_t, bias),
               "64KB-aligned hmx_dn_scratch_t must fit inside g_hmx before bias/digits");

static inline hmx_dn_scratch_t *hmx_dn_sc(void) {
    return (hmx_dn_scratch_t *)(((uintptr_t)g_hmx + 65535u) & ~65535u);
}

typedef struct {
    const uint16_t      *Q_f16; /* head-major: [16][B][128] */
    const uint16_t      *K_f16; /* head-major: [16][B][128] */
    const uint16_t      *V_f16; /* head-major: [32][B][128] */
    const uint16_t      *Z_f16; /* head-major: [32][B][128] */
    uint16_t            *S_ddr; /* [32][128][128] */
    uint16_t            *S_export;
    const hmx_dn_meta_t *meta;
    void                *Y_out;
    /* Optional DSP-side conv1d + SiLU + L2norm inputs */
    const uint16_t      *qkv_vtcm; /* [B][8192] FP16 in VTCM */
    const uint16_t      *z_vtcm;   /* [B][4096] FP16 in VTCM */
    const float         *conv_w;   /* [4][8192] FP32 */
    float               *conv_s;   /* [3][8192] FP32 in-place */
    float               *conv_exp; /* optional exported [3][8192] FP32 in g_io_base */
    int B, h0, h1;
    int y_fp16;
    int conv_tile_maj;
    int wave_hv0;
    int wave_nh;
    int chunk_t0;
    int chunk_cb;
    int chunk_idx;
    int has_next_chunk;
} hmx_dn_job_t;

static hmx_dn_job_t g_hmx_dn_job;

_Static_assert(3145728u + 65536u <= offsetof(hmx_scratch_t, bias),
               "3 MiB VTCM staging for qkv_f16 + z_f16 must fit before g_hmx->bias");

/* Step 0 (optional, 4xHVX): Fused conv1d + SiLU + L2norm + head-major pack of Q, K, V, Z from VTCM! */
static void hmx_dn_conv_hvx(int tid) {
    if (tid >= 4) return;
    const hmx_dn_job_t *j = &g_hmx_dn_job;
    const int B = j->B;
    const int h0 = tid * 8, h1 = h0 + 8;
    const int hk0 = tid * 4, hk1 = hk0 + 4;
    const float q_scale = 0.08838834764831845f; /* 1 / sqrt(128) */
    const float *cw0 = j->conv_w + 0 * 8192u;
    const float *cw1 = j->conv_w + 1 * 8192u;
    const float *cw2 = j->conv_w + 2 * 8192u;
    const float *cw3 = j->conv_w + 3 * 8192u;
    float *cs0 = j->conv_s + 0 * 8192u;
    float *cs1 = j->conv_s + 1 * 8192u;
    float *cs2 = j->conv_s + 2 * 8192u;
    uint16_t *Q_dst = (uint16_t *)j->Q_f16;
    uint16_t *K_dst = (uint16_t *)j->K_f16;
    uint16_t *V_dst = (uint16_t *)j->V_f16;
    uint16_t *Z_dst = (uint16_t *)j->Z_f16;

    /* 1. Q & K heads [hk0 .. hk1-1]: 4-tap conv1d + SiLU + L2norm -> head-major FP16 */
    for (int hk = hk0; hk < hk1; hk++) {
        int qc = hk * 128;
        int kc = 2048 + hk * 128;
        HVX_Vector qw0[4], qw1[4], qw2[4], qw3[4], qs0[4], qs1[4], qs2[4];
        HVX_Vector kw0[4], kw1[4], kw2[4], kw3[4], ks0[4], ks1[4], ks2[4];
        for (int v = 0; v < 4; v++) {
            int oq = qc + v * 32, ok = kc + v * 32;
            qw0[v] = *(const HVX_Vector *)(cw0 + oq); qw1[v] = *(const HVX_Vector *)(cw1 + oq);
            qw2[v] = *(const HVX_Vector *)(cw2 + oq); qw3[v] = *(const HVX_Vector *)(cw3 + oq);
            qs0[v] = *(const HVX_Vector *)(cs0 + oq); qs1[v] = *(const HVX_Vector *)(cs1 + oq);
            qs2[v] = *(const HVX_Vector *)(cs2 + oq);
            kw0[v] = *(const HVX_Vector *)(cw0 + ok); kw1[v] = *(const HVX_Vector *)(cw1 + ok);
            kw2[v] = *(const HVX_Vector *)(cw2 + ok); kw3[v] = *(const HVX_Vector *)(cw3 + ok);
            ks0[v] = *(const HVX_Vector *)(cs0 + ok); ks1[v] = *(const HVX_Vector *)(cs1 + ok);
            ks2[v] = *(const HVX_Vector *)(cs2 + ok);
        }
        uint16_t *q_out = Q_dst + (size_t)hk * (size_t)B * 128u;
        uint16_t *k_out = K_dst + (size_t)hk * (size_t)B * 128u;
        if (j->conv_tile_maj) {
            const uint16_t *qt_b[4], *kt_b[4];
            for (int v = 0; v < 4; v++) {
                qt_b[v] = j->qkv_vtcm + (size_t)(hk * 4 + v) * (size_t)B * 32u;
                kt_b[v] = j->qkv_vtcm + (size_t)(64 + hk * 4 + v) * (size_t)B * 32u;
                hex_l2fetch(qt_b[v], (uint32_t)B * 64u, (uint32_t)B * 64u, 1u);
                hex_l2fetch(kt_b[v], (uint32_t)B * 64u, (uint32_t)B * 64u, 1u);
            }
            for (int t = 0; t < B; t += 2) {
                HVX_Vector qx0[4], qx1[4], kx0[4], kx1[4];
                for (int v = 0; v < 4; v++) {
                    HVX_VectorPair pq = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const hvx_u32i *)(qt_b[v] + (size_t)t * 32u)));
                    HVX_VectorPair pk = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const hvx_u32i *)(kt_b[v] + (size_t)t * 32u)));
                    qx0[v] = Q6_V_lo_W(pq); qx1[v] = Q6_V_hi_W(pq);
                    kx0[v] = Q6_V_lo_W(pk); kx1[v] = Q6_V_hi_W(pk);
                }
                for (int sub = 0; sub < 2 && (t + sub) < B; sub++) {
                    HVX_Vector *qx = (sub == 0) ? qx0 : qx1;
                    HVX_Vector *kx = (sub == 0) ? kx0 : kx1;
                    HVX_Vector rq[4], rk[4], sq[4], sk[4];
                    for (int v = 0; v < 4; v++) {
                        rq[v] = Q6_Vsf_vadd_VsfVsf(
                            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qw0[v], qs0[v]), Q6_Vsf_vmpy_VsfVsf(qw1[v], qs1[v])),
                            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qw2[v], qs2[v]), Q6_Vsf_vmpy_VsfVsf(qw3[v], qx[v])));
                        qs0[v] = qs1[v]; qs1[v] = qs2[v]; qs2[v] = qx[v];
                        rk[v] = Q6_Vsf_vadd_VsfVsf(
                            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(kw0[v], ks0[v]), Q6_Vsf_vmpy_VsfVsf(kw1[v], ks1[v])),
                            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(kw2[v], ks2[v]), Q6_Vsf_vmpy_VsfVsf(kw3[v], kx[v])));
                        ks0[v] = ks1[v]; ks1[v] = ks2[v]; ks2[v] = kx[v];
                    }
                    hvx_fast_sigmoid_sf_fast4(rq[0], rq[1], rq[2], rq[3], &sq[0], &sq[1], &sq[2], &sq[3]);
                    hvx_fast_sigmoid_sf_fast4(rk[0], rk[1], rk[2], rk[3], &sk[0], &sk[1], &sk[2], &sk[3]);
                    HVX_Vector qss = Q6_V_vzero(), kss = Q6_V_vzero();
                    for (int v = 0; v < 4; v++) {
                        rq[v] = Q6_Vsf_vmpy_VsfVsf(rq[v], sq[v]);
                        rk[v] = Q6_Vsf_vmpy_VsfVsf(rk[v], sk[v]);
                        qss = Q6_Vsf_vadd_VsfVsf(qss, Q6_Vsf_vmpy_VsfVsf(rq[v], rq[v]));
                        kss = Q6_Vsf_vadd_VsfVsf(kss, Q6_Vsf_vmpy_VsfVsf(rk[v], rk[v]));
                    }
                    union { float f; int32_t u; } uq, uk;
                    uq.f = q_scale * fast_inv_sqrtf(hvx_reduce_sf32(qss) + 1e-6f);
                    uk.f = fast_inv_sqrtf(hvx_reduce_sf32(kss) + 1e-6f);
                    HVX_Vector viq = Q6_V_vsplat_R(uq.u), vik = Q6_V_vsplat_R(uk.u);
                    size_t to = (size_t)(t + sub) * 128u;
                    *(HVX_Vector *)(q_out + to +  0) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rq[0], viq), Q6_Vsf_vmpy_VsfVsf(rq[1], viq));
                    *(HVX_Vector *)(q_out + to + 64) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rq[2], viq), Q6_Vsf_vmpy_VsfVsf(rq[3], viq));
                    *(HVX_Vector *)(k_out + to +  0) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rk[0], vik), Q6_Vsf_vmpy_VsfVsf(rk[1], vik));
                    *(HVX_Vector *)(k_out + to + 64) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rk[2], vik), Q6_Vsf_vmpy_VsfVsf(rk[3], vik));
                }
            }
        } else {
            for (int t = 0; t < B; t++) {
                const uint16_t *qt = j->qkv_vtcm + (size_t)t * 8192u + (size_t)qc;
                const uint16_t *kt = j->qkv_vtcm + (size_t)t * 8192u + (size_t)kc;
                HVX_VectorPair pq0 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(qt +  0)));
                HVX_VectorPair pq1 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(qt + 64)));
                HVX_VectorPair pk0 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(kt +  0)));
                HVX_VectorPair pk1 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(kt + 64)));
                HVX_Vector qx[4] = { Q6_V_lo_W(pq0), Q6_V_hi_W(pq0), Q6_V_lo_W(pq1), Q6_V_hi_W(pq1) };
                HVX_Vector kx[4] = { Q6_V_lo_W(pk0), Q6_V_hi_W(pk0), Q6_V_lo_W(pk1), Q6_V_hi_W(pk1) };
                HVX_Vector rq[4], rk[4], sq[4], sk[4];
                for (int v = 0; v < 4; v++) {
                    rq[v] = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qw0[v], qs0[v]), Q6_Vsf_vmpy_VsfVsf(qw1[v], qs1[v])),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(qw2[v], qs2[v]), Q6_Vsf_vmpy_VsfVsf(qw3[v], qx[v])));
                    qs0[v] = qs1[v]; qs1[v] = qs2[v]; qs2[v] = qx[v];
                    rk[v] = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(kw0[v], ks0[v]), Q6_Vsf_vmpy_VsfVsf(kw1[v], ks1[v])),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(kw2[v], ks2[v]), Q6_Vsf_vmpy_VsfVsf(kw3[v], kx[v])));
                    ks0[v] = ks1[v]; ks1[v] = ks2[v]; ks2[v] = kx[v];
                }
                hvx_fast_sigmoid_sf_fast4(rq[0], rq[1], rq[2], rq[3], &sq[0], &sq[1], &sq[2], &sq[3]);
                hvx_fast_sigmoid_sf_fast4(rk[0], rk[1], rk[2], rk[3], &sk[0], &sk[1], &sk[2], &sk[3]);
                HVX_Vector qss = Q6_V_vzero(), kss = Q6_V_vzero();
                for (int v = 0; v < 4; v++) {
                    rq[v] = Q6_Vsf_vmpy_VsfVsf(rq[v], sq[v]);
                    rk[v] = Q6_Vsf_vmpy_VsfVsf(rk[v], sk[v]);
                    qss = Q6_Vsf_vadd_VsfVsf(qss, Q6_Vsf_vmpy_VsfVsf(rq[v], rq[v]));
                    kss = Q6_Vsf_vadd_VsfVsf(kss, Q6_Vsf_vmpy_VsfVsf(rk[v], rk[v]));
                }
                union { float f; int32_t u; } uq, uk;
                uq.f = q_scale * fast_inv_sqrtf(hvx_reduce_sf32(qss) + 1e-6f);
                uk.f = fast_inv_sqrtf(hvx_reduce_sf32(kss) + 1e-6f);
                HVX_Vector viq = Q6_V_vsplat_R(uq.u), vik = Q6_V_vsplat_R(uk.u);
                *(HVX_Vector *)(q_out + (size_t)t * 128u +  0) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rq[0], viq), Q6_Vsf_vmpy_VsfVsf(rq[1], viq));
                *(HVX_Vector *)(q_out + (size_t)t * 128u + 64) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rq[2], viq), Q6_Vsf_vmpy_VsfVsf(rq[3], viq));
                *(HVX_Vector *)(k_out + (size_t)t * 128u +  0) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rk[0], vik), Q6_Vsf_vmpy_VsfVsf(rk[1], vik));
                *(HVX_Vector *)(k_out + (size_t)t * 128u + 64) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rk[2], vik), Q6_Vsf_vmpy_VsfVsf(rk[3], vik));
            }
        }
        for (int v = 0; v < 4; v++) {
            int oq = qc + v * 32, ok = kc + v * 32;
            *(HVX_Vector *)(cs0 + oq) = qs0[v]; *(HVX_Vector *)(cs1 + oq) = qs1[v]; *(HVX_Vector *)(cs2 + oq) = qs2[v];
            *(HVX_Vector *)(cs0 + ok) = ks0[v]; *(HVX_Vector *)(cs1 + ok) = ks1[v]; *(HVX_Vector *)(cs2 + ok) = ks2[v];
            if (j->conv_exp) {
                *(HVX_Vector *)(j->conv_exp + 0 * 8192u + oq) = qs0[v];
                *(HVX_Vector *)(j->conv_exp + 1 * 8192u + oq) = qs1[v];
                *(HVX_Vector *)(j->conv_exp + 2 * 8192u + oq) = qs2[v];
                *(HVX_Vector *)(j->conv_exp + 0 * 8192u + ok) = ks0[v];
                *(HVX_Vector *)(j->conv_exp + 1 * 8192u + ok) = ks1[v];
                *(HVX_Vector *)(j->conv_exp + 2 * 8192u + ok) = ks2[v];
            }
        }
    }

    /* 2. V & Z heads [h0 .. h1-1]: 4-tap conv1d + SiLU for V, head-major transpose for Z */
    for (int hv = h0; hv < h1; hv++) {
        int vc = 4096 + hv * 128;
        HVX_Vector vw0[4], vw1[4], vw2[4], vw3[4], vs0[4], vs1[4], vs2[4];
        for (int v = 0; v < 4; v++) {
            int ov = vc + v * 32;
            vw0[v] = *(const HVX_Vector *)(cw0 + ov); vw1[v] = *(const HVX_Vector *)(cw1 + ov);
            vw2[v] = *(const HVX_Vector *)(cw2 + ov); vw3[v] = *(const HVX_Vector *)(cw3 + ov);
            vs0[v] = *(const HVX_Vector *)(cs0 + ov); vs1[v] = *(const HVX_Vector *)(cs1 + ov);
            vs2[v] = *(const HVX_Vector *)(cs2 + ov);
        }
        uint16_t *v_out = V_dst + (size_t)hv * (size_t)B * 128u;
        uint16_t *z_out = Z_dst + (size_t)hv * (size_t)B * 128u;
        if (j->conv_tile_maj) {
            const uint16_t *vt_b[4], *zt_b[4];
            for (int v = 0; v < 4; v++) {
                vt_b[v] = j->qkv_vtcm + (size_t)(128 + hv * 4 + v) * (size_t)B * 32u;
                zt_b[v] = j->z_vtcm   + (size_t)(hv * 4 + v) * (size_t)B * 32u;
                hex_l2fetch(vt_b[v], (uint32_t)B * 64u, (uint32_t)B * 64u, 1u);
                hex_l2fetch(zt_b[v], (uint32_t)B * 64u, (uint32_t)B * 64u, 1u);
            }
            for (int t = 0; t < B; t += 2) {
                HVX_Vector vx0[4], vx1[4], zv[4];
                for (int v = 0; v < 4; v++) {
                    HVX_VectorPair pv = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const hvx_u32i *)(vt_b[v] + (size_t)t * 32u)));
                    vx0[v] = Q6_V_lo_W(pv); vx1[v] = Q6_V_hi_W(pv);
                    zv[v]  = *(const hvx_u32i *)(zt_b[v] + (size_t)t * 32u);
                }
                HVX_VectorPair zp0 = Q6_W_vshuff_VVR(zv[1], zv[0], -64);
                HVX_VectorPair zp1 = Q6_W_vshuff_VVR(zv[3], zv[2], -64);
                *(HVX_Vector *)(z_out + (size_t)t * 128u +  0) = Q6_V_lo_W(zp0);
                *(HVX_Vector *)(z_out + (size_t)t * 128u + 64) = Q6_V_lo_W(zp1);
                if (t + 1 < B) {
                    *(HVX_Vector *)(z_out + (size_t)(t + 1) * 128u +  0) = Q6_V_hi_W(zp0);
                    *(HVX_Vector *)(z_out + (size_t)(t + 1) * 128u + 64) = Q6_V_hi_W(zp1);
                }
                for (int sub = 0; sub < 2 && (t + sub) < B; sub++) {
                    HVX_Vector *vx = (sub == 0) ? vx0 : vx1;
                    HVX_Vector rv[4], sv[4];
                    for (int v = 0; v < 4; v++) {
                        rv[v] = Q6_Vsf_vadd_VsfVsf(
                            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vw0[v], vs0[v]), Q6_Vsf_vmpy_VsfVsf(vw1[v], vs1[v])),
                            Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vw2[v], vs2[v]), Q6_Vsf_vmpy_VsfVsf(vw3[v], vx[v])));
                        vs0[v] = vs1[v]; vs1[v] = vs2[v]; vs2[v] = vx[v];
                    }
                    hvx_fast_sigmoid_sf_fast4(rv[0], rv[1], rv[2], rv[3], &sv[0], &sv[1], &sv[2], &sv[3]);
                    size_t to = (size_t)(t + sub) * 128u;
                    *(HVX_Vector *)(v_out + to +  0) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rv[0], sv[0]), Q6_Vsf_vmpy_VsfVsf(rv[1], sv[1]));
                    *(HVX_Vector *)(v_out + to + 64) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rv[2], sv[2]), Q6_Vsf_vmpy_VsfVsf(rv[3], sv[3]));
                }
            }
        } else {
            for (int t = 0; t < B; t++) {
                const uint16_t *vt = j->qkv_vtcm + (size_t)t * 8192u + (size_t)vc;
                HVX_VectorPair pv0 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(vt +  0)));
                HVX_VectorPair pv1 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(vt + 64)));
                HVX_Vector vx[4] = { Q6_V_lo_W(pv0), Q6_V_hi_W(pv0), Q6_V_lo_W(pv1), Q6_V_hi_W(pv1) };
                HVX_Vector rv[4], sv[4];
                for (int v = 0; v < 4; v++) {
                    rv[v] = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vw0[v], vs0[v]), Q6_Vsf_vmpy_VsfVsf(vw1[v], vs1[v])),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vw2[v], vs2[v]), Q6_Vsf_vmpy_VsfVsf(vw3[v], vx[v])));
                    vs0[v] = vs1[v]; vs1[v] = vs2[v]; vs2[v] = vx[v];
                }
                hvx_fast_sigmoid_sf_fast4(rv[0], rv[1], rv[2], rv[3], &sv[0], &sv[1], &sv[2], &sv[3]);
                *(HVX_Vector *)(v_out + (size_t)t * 128u +  0) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rv[0], sv[0]), Q6_Vsf_vmpy_VsfVsf(rv[1], sv[1]));
                *(HVX_Vector *)(v_out + (size_t)t * 128u + 64) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(rv[2], sv[2]), Q6_Vsf_vmpy_VsfVsf(rv[3], sv[3]));

                const uint16_t *zt = j->z_vtcm + (size_t)t * 4096u + (size_t)hv * 128u;
                *(HVX_Vector *)(z_out + (size_t)t * 128u +  0) = *(const HVX_Vector *)(zt +  0);
                *(HVX_Vector *)(z_out + (size_t)t * 128u + 64) = *(const HVX_Vector *)(zt + 64);
            }
        }
        for (int v = 0; v < 4; v++) {
            int ov = vc + v * 32;
            *(HVX_Vector *)(cs0 + ov) = vs0[v]; *(HVX_Vector *)(cs1 + ov) = vs1[v]; *(HVX_Vector *)(cs2 + ov) = vs2[v];
            if (j->conv_exp) {
                *(HVX_Vector *)(j->conv_exp + 0 * 8192u + ov) = vs0[v];
                *(HVX_Vector *)(j->conv_exp + 1 * 8192u + ov) = vs1[v];
                *(HVX_Vector *)(j->conv_exp + 2 * 8192u + ov) = vs2[v];
            }
        }
    }
}

static inline void hmx_dn_pack_S_wt(const uint16_t (*S_src)[128], uint16_t (*S_wt)[4][1024]) {
    const HVX_Vector v_scat_base = *(const HVX_Vector *)g_hmx_scat_off;
    for (int nt = 0; nt < 4; nt++) {
        for (int ln = 0; ln < 32; ln++) {
            int r = nt * 32 + ln;
            HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(ln * 4));
            HVX_Vector v0 = *(const HVX_Vector *)(S_src[r] +  0);
            HVX_Vector v1 = *(const HVX_Vector *)(S_src[r] + 64);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&S_wt[nt][0][0], 4095, v_off, v0);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&S_wt[nt][2][0], 4095, v_off, v1);
        }
    }
}

/* Pack contiguous head-major FP16 X[cb][128] into act tiles [2 mt][4 kt][1024] using pure vshuff (ZERO f32!). */
static inline void hmx_dn_pack_act_64x128_f16(const uint16_t *src, int cb, uint16_t (*dst)[4][1024]) {
    const HVX_Vector vz = Q6_V_vzero();
    for (int mt = 0; mt < 2; mt++) {
        for (int p = 0; p < 16; p++) {
            int i0 = mt * 32 + 2 * p, i1 = i0 + 1;
            const uint16_t *p0 = (i0 < cb) ? (src + (size_t)i0 * 128u) : 0;
            const uint16_t *p1 = (i1 < cb) ? (src + (size_t)i1 * 128u) : 0;
            HVX_Vector a00 = p0 ? *(const HVX_Vector *)(p0 +  0) : vz;
            HVX_Vector a10 = p1 ? *(const HVX_Vector *)(p1 +  0) : vz;
            HVX_VectorPair vp0 = Q6_W_vshuff_VVR(a10, a00, -64);
            ((HVX_Vector *)dst[mt][0])[p] = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp0));
            ((HVX_Vector *)dst[mt][1])[p] = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp0));

            HVX_Vector a01 = p0 ? *(const HVX_Vector *)(p0 + 64) : vz;
            HVX_Vector a11 = p1 ? *(const HVX_Vector *)(p1 + 64) : vz;
            HVX_VectorPair vp1 = Q6_W_vshuff_VVR(a11, a01, -64);
            ((HVX_Vector *)dst[mt][2])[p] = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp1));
            ((HVX_Vector *)dst[mt][3])[p] = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp1));
        }
    }
}

/* Step 1 (4xHVX): Load contiguous head-major Q/K, pack Q_act/K_act/K_wt/S_wt, compute G/expG/beta. */
static void hmx_dn_step1_hvx(int tid) {
    hmx_dn_scratch_t *sc = hmx_dn_sc();
    const hmx_dn_job_t *j = &g_hmx_dn_job;
    const int nh = j->wave_nh;
    const int lh0 = tid * 2;
    if (lh0 >= nh) return;
    const int lh_lim = (lh0 + 2 <= nh) ? (lh0 + 2) : nh;
    const int lk = tid;
    const int hk = (j->wave_hv0 >> 1) + lk;
    const int t0 = j->chunk_t0;
    const int cb = j->chunk_cb;
    const HVX_Vector v_scat_base = *(const HVX_Vector *)g_hmx_scat_off;
    const HVX_Vector vz = Q6_V_vzero();

    const uint16_t *qh_base = j->Q_f16 + ((size_t)hk * (size_t)j->B + (size_t)t0) * 128u;
    const uint16_t *kh_base = j->K_f16 + ((size_t)hk * (size_t)j->B + (size_t)t0) * 128u;
    hex_l2fetch(qh_base, (uint32_t)cb * 256u, (uint32_t)cb * 256u, 1u);
    hex_l2fetch(kh_base, (uint32_t)cb * 256u, (uint32_t)cb * 256u, 1u);

    /* Pack Q_act & K_act straight from contiguous FP16 via vshuff (zero f32 conversion!) */
    hmx_dn_pack_act_64x128_f16(qh_base, cb, (uint16_t (*)[4][1024])&sc->A_tiles[2 * lk    ][0][0]);
    hmx_dn_pack_act_64x128_f16(kh_base, cb, (uint16_t (*)[4][1024])&sc->A_tiles[2 * lk + 1][0][0]);

    /* Scatter K_f16 into K_wt AND cache K_f32[lk] for Ks_wt */
    uint16_t (*K_wt)[4][1024] = (uint16_t (*)[4][1024])&sc->B_tiles[2 * lk][0][0];
    for (int t = 0; t < 64; t++) {
        int nt = t >> 5, ln = t & 31;
        HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(ln * 4));
        if (t < cb) {
            const uint16_t *kp = kh_base + (size_t)t * 128u;
            HVX_Vector kh0 = *(const HVX_Vector *)(kp +  0);
            HVX_Vector kh1 = *(const HVX_Vector *)(kp + 64);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&K_wt[nt][0][0], 4095, v_off, kh0);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&K_wt[nt][2][0], 4095, v_off, kh1);
            HVX_VectorPair pk0 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(kh0));
            HVX_VectorPair pk1 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(kh1));
            *(HVX_Vector *)(sc->K_f32[lk][t] +  0) = Q6_V_lo_W(pk0);
            *(HVX_Vector *)(sc->K_f32[lk][t] + 32) = Q6_V_hi_W(pk0);
            *(HVX_Vector *)(sc->K_f32[lk][t] + 64) = Q6_V_lo_W(pk1);
            *(HVX_Vector *)(sc->K_f32[lk][t] + 96) = Q6_V_hi_W(pk1);
        } else {
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&K_wt[nt][0][0], 4095, v_off, vz);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&K_wt[nt][2][0], 4095, v_off, vz);
        }
    }

    for (int lh = lh0; lh < lh_lim; lh++) {
        int hv = j->wave_hv0 + lh;
        float g_acc = 0.0f;
        for (int t = 0; t < cb; t++) {
            g_acc += j->meta->g_step[t0 + t][hv];
            sc->G[lh][t]    = g_acc;
            sc->expG[lh][t] = fast_expf(g_acc);
            sc->beta[lh][t] = j->meta->beta[t0 + t][hv];
        }
        for (int t = cb; t < 64; t++) {
            sc->G[lh][t]    = g_acc;
            sc->expG[lh][t] = 0.0f;
            sc->beta[lh][t] = 0.0f;
        }
        if (j->chunk_idx == 0) {
            const uint16_t *sp = j->S_ddr + (size_t)hv * 16384u;
            hex_l2fetch(sp, 32768u, 32768u, 1u);
            const HVX_Vector *s_src = (const HVX_Vector *)sp;
            HVX_Vector       *s_dst = (HVX_Vector *)&sc->S_f16[lh][0][0];
            for (int v = 0; v < 256; v++) s_dst[v] = s_src[v];
            hmx_dn_pack_S_wt(sc->S_f16[lh], sc->S_wt[lh]);
        }
    }
    hvx_scatter_sync(&sc->S_wt[lh0][0][0][0]);
}

/* Pack 64x64 FP32 matrix into act tiles [2 mt][2 kt][1024] with exact power-of-2 per-row scaling. */
static inline void hmx_dn_pack_act_64x64_f32(const float (*src)[64], int cb,
                                             float *row_sc, uint16_t (*dst)[2][1024]) {
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector vabs_mask = Q6_V_vsplat_R(0x7fffffff);
    for (int mt = 0; mt < 2; mt++) {
        for (int p = 0; p < 16; p++) {
            int i0 = mt * 32 + 2 * p, i1 = i0 + 1;
            HVX_Vector a00 = vz, a01 = vz, a10 = vz, a11 = vz;
            if (i0 < cb) {
                a00 = *(const HVX_Vector *)(src[i0] +  0);
                a01 = *(const HVX_Vector *)(src[i0] + 32);
                float inv;
                HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(a00, vabs_mask), Q6_V_vand_VV(a01, vabs_mask));
                hmx_pow2_scale(hvx_reduce_max_sf32(mx), &row_sc[i0], &inv);
                union { float f; int32_t u; } u; u.f = inv;
                HVX_Vector vi = Q6_V_vsplat_R(u.u);
                a00 = Q6_Vsf_vmpy_VsfVsf(a00, vi); a01 = Q6_Vsf_vmpy_VsfVsf(a01, vi);
            } else { row_sc[i0] = 1.0f; }
            if (i1 < cb) {
                a10 = *(const HVX_Vector *)(src[i1] +  0);
                a11 = *(const HVX_Vector *)(src[i1] + 32);
                float inv;
                HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(a10, vabs_mask), Q6_V_vand_VV(a11, vabs_mask));
                hmx_pow2_scale(hvx_reduce_max_sf32(mx), &row_sc[i1], &inv);
                union { float f; int32_t u; } u; u.f = inv;
                HVX_Vector vi = Q6_V_vsplat_R(u.u);
                a10 = Q6_Vsf_vmpy_VsfVsf(a10, vi); a11 = Q6_Vsf_vmpy_VsfVsf(a11, vi);
            } else { row_sc[i1] = 1.0f; }
            ((HVX_Vector *)dst[mt][0])[p] = hvx_f32_to_f16_shuff(a00, a10);
            ((HVX_Vector *)dst[mt][1])[p] = hvx_f32_to_f16_shuff(a01, a11);
        }
    }
}

/* Step 3 (4xHVX): M_tril & QK_tril -> QF32 A = (I+M)^{-1} -> pack A_act, QKtril_act, Ks_wt, Vs_wt! */
static void hmx_dn_step3_hvx(int tid) {
    hmx_dn_scratch_t *sc = hmx_dn_sc();
    const hmx_dn_job_t *j = &g_hmx_dn_job;
    const int nh = j->wave_nh;
    const int lh0 = tid * 2;
    if (lh0 >= nh) return;
    const int lh_lim = (lh0 + 2 <= nh) ? (lh0 + 2) : nh;
    const int lk = tid;
    const int t0 = j->chunk_t0;
    const int cb = j->chunk_cb;
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector vabs_mask = Q6_V_vsplat_R(0x7fffffff);

    const HVX_Vector (*kk_tiles)[16] = (const HVX_Vector (*)[16])&sc->C_tiles[2 * lk][0][0];
    const HVX_Vector (*qk_tiles)[16] = (const HVX_Vector (*)[16])&sc->C_tiles[2 * lk][4][0];

    static const int32_t lane_idx0[32] __attribute__((aligned(128))) = {
         0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    };
    static const int32_t lane_idx1[32] __attribute__((aligned(128))) = {
        32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
    };
    const HVX_Vector vidx0 = *(const HVX_Vector *)lane_idx0;
    const HVX_Vector vidx1 = *(const HVX_Vector *)lane_idx1;

    for (int lh = lh0; lh < lh_lim; lh++) {
        int hv = j->wave_hv0 + lh;
        HVX_Vector vG0 = *(const HVX_Vector *)&sc->G[lh][0];
        HVX_Vector vG1 = *(const HVX_Vector *)&sc->G[lh][32];

        /* 1. Build strictly lower-triangular M_f32 and causal lower-triangular QK_f32 (4-way/2-way pipelined exp!) */
        for (int mt = 0; mt < 2; mt++) {
            for (int p = 0; p < 16; p++) {
                HVX_VectorPair pkk0 = hvx_f16_to_f32_shuff(kk_tiles[mt * 2 + 0][p]);
                HVX_VectorPair pkk1 = hvx_f16_to_f32_shuff(kk_tiles[mt * 2 + 1][p]);
                HVX_VectorPair pqk0 = hvx_f16_to_f32_shuff(qk_tiles[mt * 2 + 0][p]);
                HVX_VectorPair pqk1 = hvx_f16_to_f32_shuff(qk_tiles[mt * 2 + 1][p]);
                int i0 = mt * 32 + 2 * p, i1 = i0 + 1;
                if (i0 >= cb) {
                    *(HVX_Vector *)(sc->M_f32[lh][i0] + 0) = vz; *(HVX_Vector *)(sc->M_f32[lh][i0] + 32) = vz;
                    *(HVX_Vector *)(sc->QK_f32[lh][i0] + 0) = vz; *(HVX_Vector *)(sc->QK_f32[lh][i0] + 32) = vz;
                    *(HVX_Vector *)(sc->M_f32[lh][i1] + 0) = vz; *(HVX_Vector *)(sc->M_f32[lh][i1] + 32) = vz;
                    *(HVX_Vector *)(sc->QK_f32[lh][i1] + 0) = vz; *(HVX_Vector *)(sc->QK_f32[lh][i1] + 32) = vz;
                    continue;
                }
                union { float f; int32_t u; } ug0, ub0, ug1, ub1;
                ug0.f = sc->G[lh][i0]; ub0.f = sc->beta[lh][i0];
                ug1.f = (i1 < cb) ? sc->G[lh][i1] : 0.0f; ub1.f = (i1 < cb) ? sc->beta[lh][i1] : 0.0f;
                HVX_Vector vg0 = Q6_V_vsplat_R(ug0.u), vb0 = Q6_V_vsplat_R(ub0.u);
                HVX_Vector vg1 = Q6_V_vsplat_R(ug1.u), vb1 = Q6_V_vsplat_R(ub1.u);
                if (mt == 0) {
                    HVX_Vector d00, d10;
                    hvx_fast_exp_sf2(Q6_Vsf_vsub_VsfVsf(vg0, vG0), Q6_Vsf_vsub_VsfVsf(vg1, vG0), &d00, &d10);
                    HVX_Vector vi0 = Q6_V_vsplat_R(i0), vi01 = Q6_V_vsplat_R(i0 + 1);
                    *(HVX_Vector *)(sc->M_f32[lh][i0]  +  0) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vi0,  vidx0), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vb0, d00), Q6_V_lo_W(pkk0)), vz);
                    *(HVX_Vector *)(sc->QK_f32[lh][i0] +  0) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vi01, vidx0), Q6_Vsf_vmpy_VsfVsf(d00, Q6_V_lo_W(pqk0)), vz);
                    *(HVX_Vector *)(sc->M_f32[lh][i0]  + 32) = vz;
                    *(HVX_Vector *)(sc->QK_f32[lh][i0] + 32) = vz;
                    if (i1 < cb) {
                        HVX_Vector vi1 = Q6_V_vsplat_R(i1), vi11 = Q6_V_vsplat_R(i1 + 1);
                        *(HVX_Vector *)(sc->M_f32[lh][i1]  +  0) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vi1,  vidx0), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vb1, d10), Q6_V_hi_W(pkk0)), vz);
                        *(HVX_Vector *)(sc->QK_f32[lh][i1] +  0) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vi11, vidx0), Q6_Vsf_vmpy_VsfVsf(d10, Q6_V_hi_W(pqk0)), vz);
                    } else {
                        *(HVX_Vector *)(sc->M_f32[lh][i1]  +  0) = vz;
                        *(HVX_Vector *)(sc->QK_f32[lh][i1] +  0) = vz;
                    }
                    *(HVX_Vector *)(sc->M_f32[lh][i1]  + 32) = vz;
                    *(HVX_Vector *)(sc->QK_f32[lh][i1] + 32) = vz;
                } else {
                    HVX_Vector d00, d01, d10, d11;
                    hvx_fast_exp_sf4(Q6_Vsf_vsub_VsfVsf(vg0, vG0), Q6_Vsf_vsub_VsfVsf(vg0, vG1),
                                     Q6_Vsf_vsub_VsfVsf(vg1, vG0), Q6_Vsf_vsub_VsfVsf(vg1, vG1),
                                     &d00, &d01, &d10, &d11);
                    HVX_Vector vi0 = Q6_V_vsplat_R(i0), vi01 = Q6_V_vsplat_R(i0 + 1);
                    *(HVX_Vector *)(sc->M_f32[lh][i0]  +  0) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vb0, d00), Q6_V_lo_W(pkk0));
                    *(HVX_Vector *)(sc->QK_f32[lh][i0] +  0) = Q6_Vsf_vmpy_VsfVsf(d00, Q6_V_lo_W(pqk0));
                    *(HVX_Vector *)(sc->M_f32[lh][i0]  + 32) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vi0,  vidx1), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vb0, d01), Q6_V_lo_W(pkk1)), vz);
                    *(HVX_Vector *)(sc->QK_f32[lh][i0] + 32) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vi01, vidx1), Q6_Vsf_vmpy_VsfVsf(d01, Q6_V_lo_W(pqk1)), vz);
                    if (i1 < cb) {
                        HVX_Vector vi1 = Q6_V_vsplat_R(i1), vi11 = Q6_V_vsplat_R(i1 + 1);
                        *(HVX_Vector *)(sc->M_f32[lh][i1]  +  0) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vb1, d10), Q6_V_hi_W(pkk0));
                        *(HVX_Vector *)(sc->QK_f32[lh][i1] +  0) = Q6_Vsf_vmpy_VsfVsf(d10, Q6_V_hi_W(pqk0));
                        *(HVX_Vector *)(sc->M_f32[lh][i1]  + 32) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vi1,  vidx1), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vb1, d11), Q6_V_hi_W(pkk1)), vz);
                        *(HVX_Vector *)(sc->QK_f32[lh][i1] + 32) = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vi11, vidx1), Q6_Vsf_vmpy_VsfVsf(d11, Q6_V_hi_W(pqk1)), vz);
                    } else {
                        *(HVX_Vector *)(sc->M_f32[lh][i1]  +  0) = vz; *(HVX_Vector *)(sc->M_f32[lh][i1]  + 32) = vz;
                        *(HVX_Vector *)(sc->QK_f32[lh][i1] +  0) = vz; *(HVX_Vector *)(sc->QK_f32[lh][i1] + 32) = vz;
                    }
                }
            }
        }

        /* 2. Blocked 32x32 simultaneous QF32 inversion of L00 & L11 (2x unrolled, 4 independent accumulators!)
         *    A10 = (-A11 @ L10) @ A00 is computed on HMX in 2 tile-MACs with ZERO scatters! */
        const HVX_Vector v_one = Q6_V_vsplat_R((int32_t)0x3f800000u);
        const HVX_Vector vsign = Q6_V_vsplat_R((int32_t)0x80000000u);
        const int cb0 = (cb < 32) ? cb : 32;
        const int cb1 = (cb > 32) ? (cb - 32) : 0;
        HVX_Vector (*A00_v)[2] = (HVX_Vector (*)[2])&sc->A_inv[lh][0][0]; /* A00 stored in [r][0], A11 in [r][1] */
        HVX_Vector max_a0 = v_one, max_a1 = v_one;

        A00_v[0][0] = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vz, vidx0), v_one, vz);
        A00_v[0][1] = (cb1 > 0) ? A00_v[0][0] : vz;
        for (int i = 1; i < 32; i++) {
            HVX_Vector vi = Q6_V_vsplat_R(i);
            HVX_VectorPred q_eq = Q6_Q_vcmp_eq_VwVw(vi, vidx0);
            if (i < cb0 && i < cb1) {
                const float *m0 = sc->M_f32[lh][i];
                const float *m1 = sc->M_f32[lh][32 + i] + 32;
                HVX_Vector q0a = vz, q0b = vz, q1a = vz, q1b = vz;
                int k = 0;
                for (; k + 1 < i; k += 2) {
                    union { float f; int32_t u; } u0a, u0b, u1a, u1b;
                    u0a.f = -m0[k]; u0b.f = -m0[k + 1];
                    u1a.f = -m1[k]; u1b.f = -m1[k + 1];
                    q0a = Q6_Vqf32_vadd_Vqf32Vqf32(q0a, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u0a.u), A00_v[k    ][0]));
                    q0b = Q6_Vqf32_vadd_Vqf32Vqf32(q0b, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u0b.u), A00_v[k + 1][0]));
                    q1a = Q6_Vqf32_vadd_Vqf32Vqf32(q1a, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u1a.u), A00_v[k    ][1]));
                    q1b = Q6_Vqf32_vadd_Vqf32Vqf32(q1b, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u1b.u), A00_v[k + 1][1]));
                }
                if (k < i) {
                    union { float f; int32_t u; } u0a, u1a;
                    u0a.f = -m0[k]; u1a.f = -m1[k];
                    q0a = Q6_Vqf32_vadd_Vqf32Vqf32(q0a, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u0a.u), A00_v[k][0]));
                    q1a = Q6_Vqf32_vadd_Vqf32Vqf32(q1a, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u1a.u), A00_v[k][1]));
                }
                HVX_Vector r0 = Q6_V_vmux_QVV(q_eq, v_one, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0a, q0b)));
                HVX_Vector r1 = Q6_V_vmux_QVV(q_eq, v_one, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q1a, q1b)));
                A00_v[i][0] = r0;
                A00_v[i][1] = r1;
                max_a0 = Q6_Vsf_vmax_VsfVsf(max_a0, Q6_V_vand_VV(r0, vabs_mask));
                max_a1 = Q6_Vsf_vmax_VsfVsf(max_a1, Q6_V_vand_VV(r1, vabs_mask));
            } else {
                if (i < cb0) {
                    const float *m0 = sc->M_f32[lh][i];
                    HVX_Vector q0a = vz, q0b = vz;
                    int k = 0;
                    for (; k + 1 < i; k += 2) {
                        union { float f; int32_t u; } u0a, u0b;
                        u0a.f = -m0[k]; u0b.f = -m0[k + 1];
                        q0a = Q6_Vqf32_vadd_Vqf32Vqf32(q0a, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u0a.u), A00_v[k    ][0]));
                        q0b = Q6_Vqf32_vadd_Vqf32Vqf32(q0b, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u0b.u), A00_v[k + 1][0]));
                    }
                    if (k < i) {
                        union { float f; int32_t u; } u0a; u0a.f = -m0[k];
                        q0a = Q6_Vqf32_vadd_Vqf32Vqf32(q0a, Q6_Vqf32_vmpy_VsfVsf(Q6_V_vsplat_R(u0a.u), A00_v[k][0]));
                    }
                    HVX_Vector r0 = Q6_V_vmux_QVV(q_eq, v_one, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(q0a, q0b)));
                    A00_v[i][0] = r0;
                    max_a0 = Q6_Vsf_vmax_VsfVsf(max_a0, Q6_V_vand_VV(r0, vabs_mask));
                } else {
                    A00_v[i][0] = vz;
                }
                A00_v[i][1] = vz;
            }
        }

        /* 3. Pack A00/s0 -> A_tiles[lh][0], 0 -> [1], A11/(s0*s1) -> [3], -A11/s1 -> [4], L10 -> [6]! */
        float s0, s0_inv, s1, s1_inv;
        hmx_pow2_scale(hvx_reduce_max_sf32(max_a0), &s0, &s0_inv);
        hmx_pow2_scale(hvx_reduce_max_sf32(max_a1), &s1, &s1_inv);
        sc->a_sc[lh][0] = s0;
        sc->a_sc[lh][1] = s0 * s1;
        union { float f; int32_t u; } us0, us1, us01;
        us0.f  = s0_inv;
        us1.f  = s1_inv;
        us01.f = s0_inv * s1_inv;
        HVX_Vector vs0  = Q6_V_vsplat_R(us0.u);
        HVX_Vector vs1  = Q6_V_vsplat_R(us1.u);
        HVX_Vector vs01 = Q6_V_vsplat_R(us01.u);

        HVX_Vector *t_a00  = (HVX_Vector *)sc->A_tiles[lh][0];
        HVX_Vector *t_z01  = (HVX_Vector *)sc->A_tiles[lh][1];
        HVX_Vector *t_a11  = (HVX_Vector *)sc->A_tiles[lh][3];
        HVX_Vector *t_na11 = (HVX_Vector *)sc->A_tiles[lh][4];
        HVX_Vector *t_l10  = (HVX_Vector *)sc->A_tiles[lh][6];
        for (int p = 0; p < 16; p++) {
            int r0 = 2 * p, r1 = r0 + 1;
            t_a00[p]  = hvx_f32_to_f16_shuff(Q6_Vsf_vmpy_VsfVsf(A00_v[r0][0], vs0),
                                             Q6_Vsf_vmpy_VsfVsf(A00_v[r1][0], vs0));
            t_z01[p]  = vz;
            t_a11[p]  = hvx_f32_to_f16_shuff(Q6_Vsf_vmpy_VsfVsf(A00_v[r0][1], vs01),
                                             Q6_Vsf_vmpy_VsfVsf(A00_v[r1][1], vs01));
            t_na11[p] = hvx_f32_to_f16_shuff(Q6_V_vxor_VV(Q6_Vsf_vmpy_VsfVsf(A00_v[r0][1], vs1), vsign),
                                             Q6_V_vxor_VV(Q6_Vsf_vmpy_VsfVsf(A00_v[r1][1], vs1), vsign));
            t_l10[p]  = hvx_f32_to_f16_shuff(*(const HVX_Vector *)(sc->M_f32[lh][32 + r0] + 0),
                                             *(const HVX_Vector *)(sc->M_f32[lh][32 + r1] + 0));
        }

        /* Fast pack QKtril_act into A_tiles[lh][12..15]: |QK_tril| <= 0.1 (||q||=0.0884, ||k||=1, exp<=1),
         * so constant 8.0f boost puts QK_tril right in [-0.8, 0.8] with ZERO per-row max reductions! */
        {
            const HVX_Vector v8 = Q6_V_vsplat_R((int32_t)0x41000000u); /* 8.0f */
            uint16_t (*qkt_act)[2][1024] = (uint16_t (*)[2][1024])&sc->A_tiles[lh][12][0];
            for (int mt = 0; mt < 2; mt++) {
                for (int p = 0; p < 16; p++) {
                    int i0 = mt * 32 + 2 * p, i1 = i0 + 1;
                    sc->qk_sc[lh][i0] = 0.125f;
                    sc->qk_sc[lh][i1] = 0.125f;
                    HVX_Vector a00 = (i0 < cb) ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->QK_f32[lh][i0] +  0), v8) : vz;
                    HVX_Vector a01 = (i0 < cb) ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->QK_f32[lh][i0] + 32), v8) : vz;
                    HVX_Vector a10 = (i1 < cb) ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->QK_f32[lh][i1] +  0), v8) : vz;
                    HVX_Vector a11 = (i1 < cb) ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->QK_f32[lh][i1] + 32), v8) : vz;
                    ((HVX_Vector *)qkt_act[mt][0])[p] = hvx_f32_to_f16_shuff(a00, a10);
                    ((HVX_Vector *)qkt_act[mt][1])[p] = hvx_f32_to_f16_shuff(a01, a11);
                }
            }
        }

        /* 4. Pack Ks_wt = diag(beta*expG)*K / ks_sc into B_tiles[lh][0..7]
         *    and  Vs_wt = diag(beta)*V / vs_sc      into B_tiles[lh][8..15] (ZERO scatters!) */
        const uint16_t *vh_base = j->V_f16 + ((size_t)hv * (size_t)j->B + (size_t)t0) * 128u;
        hex_l2fetch(vh_base, (uint32_t)cb * 256u, (uint32_t)cb * 256u, 1u);

        float max_bw = 0.0f;
        HVX_Vector vmax_v = vz;
        for (int t = 0; t < cb; t++) {
            float bw = sc->beta[lh][t] * sc->expG[lh][t];
            if (bw > max_bw) max_bw = bw;
            const uint16_t *vp = vh_base + (size_t)t * 128u;
            HVX_VectorPair pv0 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(vp +  0)));
            HVX_VectorPair pv1 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(vp + 64)));
            union { float f; int32_t u; } ub; ub.f = sc->beta[lh][t];
            HVX_Vector vb = Q6_V_vsplat_R(ub.u);
            HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pv0), vb);
            HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pv0), vb);
            HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pv1), vb);
            HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pv1), vb);
            *(HVX_Vector *)(sc->delta_f32[lh][t] +  0) = v0;
            *(HVX_Vector *)(sc->delta_f32[lh][t] + 32) = v1;
            *(HVX_Vector *)(sc->delta_f32[lh][t] + 64) = v2;
            *(HVX_Vector *)(sc->delta_f32[lh][t] + 96) = v3;
            vmax_v = Q6_Vsf_vmax_VsfVsf(vmax_v,
                     Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(v0, vabs_mask), Q6_V_vand_VV(v1, vabs_mask)),
                                        Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(v2, vabs_mask), Q6_V_vand_VV(v3, vabs_mask))));
        }
        float ks_inv, vs_inv;
        hmx_pow2_scale(max_bw, &sc->ks_sc[lh], &ks_inv);
        hmx_pow2_scale(hvx_reduce_max_sf32(vmax_v), &sc->vs_sc[lh], &vs_inv);
        union { float f; int32_t u; } uvi; uvi.f = vs_inv;
        HVX_Vector v_vsinv = Q6_V_vsplat_R(uvi.u);

        uint16_t (*Ks_wt)[2][1024] = (uint16_t (*)[2][1024])&sc->B_tiles[lh][0][0];
        uint16_t (*Vs_wt)[2][1024] = (uint16_t (*)[2][1024])&sc->B_tiles[lh][8][0];
        for (int tt = 0; tt < 2; tt++) {
            for (int p = 0; p < 16; p++) {
                int i0 = tt * 32 + 2 * p, i1 = i0 + 1;
                int ok0 = (i0 < cb), ok1 = (i1 < cb);
                union { float f; int32_t u; } uk0, uk1;
                uk0.f = ok0 ? (sc->beta[lh][i0] * sc->expG[lh][i0] * ks_inv) : 0.0f;
                uk1.f = ok1 ? (sc->beta[lh][i1] * sc->expG[lh][i1] * ks_inv) : 0.0f;
                HVX_Vector vk0 = Q6_V_vsplat_R(uk0.u);
                HVX_Vector vk1 = Q6_V_vsplat_R(uk1.u);
                for (int dt = 0; dt < 4; dt++) {
                    HVX_Vector k0 = ok0 ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->K_f32[lk][i0] + dt * 32), vk0) : vz;
                    HVX_Vector k1 = ok1 ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->K_f32[lk][i1] + dt * 32), vk1) : vz;
                    ((HVX_Vector *)Ks_wt[dt][tt])[p] = hvx_f32_to_f16_shuff(k0, k1);

                    HVX_Vector v0 = ok0 ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->delta_f32[lh][i0] + dt * 32), v_vsinv) : vz;
                    HVX_Vector v1 = ok1 ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->delta_f32[lh][i1] + dt * 32), v_vsinv) : vz;
                    ((HVX_Vector *)Vs_wt[dt][tt])[p] = hvx_f32_to_f16_shuff(v0, v1);
                }
            }
        }
    }
}

/* Step 5 (4xHVX): delta = (a_sc*vs_sc)*U_raw - (a_sc*ks_sc)*WS_raw; pack D_wt, D_act, Ks_end_wt! */
static void hmx_dn_step5_hvx(int tid) {
    hmx_dn_scratch_t *sc = hmx_dn_sc();
    const hmx_dn_job_t *j = &g_hmx_dn_job;
    const int nh = j->wave_nh;
    const int lh0 = tid * 2;
    if (lh0 >= nh) return;
    const int lh_lim = (lh0 + 2 <= nh) ? (lh0 + 2) : nh;
    const int lk = tid;
    const int cb = j->chunk_cb;
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector vabs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_scat_base = *(const HVX_Vector *)g_hmx_scat_off;
    const HVX_VectorPred q_mask64 = Q6_Q_vsetq_R(64);

    for (int lh = lh0; lh < lh_lim; lh++) {
        const HVX_Vector (*ws_tiles)[16] = (const HVX_Vector (*)[16])&sc->C_tiles[lh][0][0];
        const HVX_Vector (*u_tiles)[16]  = (const HVX_Vector (*)[16])&sc->C_tiles[lh][8][0];
        float ks_s = sc->ks_sc[lh], vs_s = sc->vs_sc[lh];
        HVX_Vector vmax = vz;
        for (int mt = 0; mt < 2; mt++) {
            union { float f; int32_t u; } uu, uw;
            uu.f = sc->a_sc[lh][mt] * vs_s;
            uw.f = sc->a_sc[lh][mt] * ks_s;
            HVX_Vector vu = Q6_V_vsplat_R(uu.u), vw = Q6_V_vsplat_R(uw.u);
            for (int p = 0; p < 16; p++) {
                int i0 = mt * 32 + 2 * p, i1 = i0 + 1;
                for (int nt = 0; nt < 4; nt++) {
                    HVX_VectorPair pu = hvx_f16_to_f32_shuff(u_tiles[mt * 4 + nt][p]);
                    HVX_VectorPair pw = hvx_f16_to_f32_shuff(ws_tiles[mt * 4 + nt][p]);
                    if (i0 < cb) {
                        HVX_Vector d = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pu), vu),
                                                          Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pw), vw));
                        *(HVX_Vector *)(sc->delta_f32[lh][i0] + nt * 32) = d;
                        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(d, vabs_mask));
                    }
                    if (i1 < cb) {
                        HVX_Vector d = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pu), vu),
                                                          Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pw), vw));
                        *(HVX_Vector *)(sc->delta_f32[lh][i1] + nt * 32) = d;
                        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(d, vabs_mask));
                    }
                }
            }
        }
        float d_inv;
        hmx_pow2_scale(hvx_reduce_max_sf32(vmax), &sc->d_sc[lh], &d_inv);
        union { float f; int32_t u; } ud; ud.f = d_inv;
        HVX_Vector vd_inv = Q6_V_vsplat_R(ud.u);

        uint16_t (*D_wt)[2][1024]  = (uint16_t (*)[2][1024])&sc->B_tiles[lh][0][0];
        uint16_t (*Ks_wt)[2][1024] = (uint16_t (*)[2][1024])&sc->B_tiles[lh][8][0];
        float g_end = sc->G[lh][cb - 1];
        for (int tt = 0; tt < 2; tt++) {
            for (int p = 0; p < 16; p++) {
                int i0 = tt * 32 + 2 * p, i1 = i0 + 1;
                int ok0 = (i0 < cb), ok1 = (i1 < cb);
                union { float f; int32_t u; } ue0, ue1;
                ue0.f = ok0 ? fast_expf(g_end - sc->G[lh][i0]) : 0.0f;
                ue1.f = ok1 ? fast_expf(g_end - sc->G[lh][i1]) : 0.0f;
                HVX_Vector ve0 = Q6_V_vsplat_R(ue0.u);
                HVX_Vector ve1 = Q6_V_vsplat_R(ue1.u);
                for (int dt = 0; dt < 4; dt++) {
                    HVX_Vector d0 = ok0 ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->delta_f32[lh][i0] + dt * 32), vd_inv) : vz;
                    HVX_Vector d1 = ok1 ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->delta_f32[lh][i1] + dt * 32), vd_inv) : vz;
                    ((HVX_Vector *)D_wt[dt][tt])[p] = hvx_f32_to_f16_shuff(d0, d1);

                    HVX_Vector k0 = ok0 ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->K_f32[lk][i0] + dt * 32), ve0) : vz;
                    HVX_Vector k1 = ok1 ? Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(sc->K_f32[lk][i1] + dt * 32), ve1) : vz;
                    ((HVX_Vector *)Ks_wt[dt][tt])[p] = hvx_f32_to_f16_shuff(k0, k1);
                }
            }
        }

        /* Pack D_act into A_tiles[lh][0..7] (4 dv_t x 2 t_t); A_tiles[lh][12..15] keeps QKtril_act! */
        uint16_t (*D_act)[2][1024] = (uint16_t (*)[2][1024])&sc->A_tiles[lh][0][0];
        for (int tt = 0; tt < 2; tt++) {
            for (int lt = 0; lt < 32; lt++) {
                int i = tt * 32 + lt;
                HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(lt * 4));
                if (i < cb) {
                    const HVX_Vector *up = (const HVX_Vector *)sc->delta_f32[lh][i];
                    for (int dt = 0; dt < 4; dt++) {
                        HVX_Vector vh = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(up[dt], vd_inv), vz);
                        Q6_vscatter_QRMVwV(q_mask64, (int32_t)(uintptr_t)&D_act[dt][tt][0], 2047, v_off, vh);
                    }
                } else {
                    for (int dt = 0; dt < 4; dt++) {
                        Q6_vscatter_QRMVwV(q_mask64, (int32_t)(uintptr_t)&D_act[dt][tt][0], 2047, v_off, vz);
                    }
                }
            }
        }
    }
    hvx_scatter_sync(&sc->A_tiles[lh0][0][0]);
}

/* Step 7 (4xHVX): Gated RMSNorm -> Y_out (with contiguous head-major Z!); S = expG_last*S + d_sc*dS! */
static void hmx_dn_step7_hvx(int tid) {
    hmx_dn_scratch_t *sc = hmx_dn_sc();
    const hmx_dn_job_t *j = &g_hmx_dn_job;
    const int nh = j->wave_nh;
    const int lh0 = tid * 2;
    if (lh0 >= nh) return;
    const int lh_lim = (lh0 + 2 <= nh) ? (lh0 + 2) : nh;
    const int t0 = j->chunk_t0;
    const int cb = j->chunk_cb;
    const HVX_Vector wn0 = *(const HVX_Vector *)(sc->la_norm +  0);
    const HVX_Vector wn1 = *(const HVX_Vector *)(sc->la_norm + 32);
    const HVX_Vector wn2 = *(const HVX_Vector *)(sc->la_norm + 64);
    const HVX_Vector wn3 = *(const HVX_Vector *)(sc->la_norm + 96);

    for (int lh = lh0; lh < lh_lim; lh++) {
        int hv = j->wave_hv0 + lh;
        float d_sc = sc->d_sc[lh];
        const uint16_t *zh_base = j->Z_f16 + ((size_t)hv * (size_t)j->B + (size_t)t0) * 128u;
        hex_l2fetch(zh_base, (uint32_t)cb * 256u, (uint32_t)cb * 256u, 1u);

        const HVX_Vector (*qs_tiles)[16]  = (const HVX_Vector (*)[16])&sc->QS_tiles[lh][0][0];
        const HVX_Vector (*qkd_tiles)[16] = (const HVX_Vector (*)[16])&sc->C_tiles[lh][0][0];

        for (int mt = 0; mt < 2; mt++) {
            for (int p = 0; p < 16; p++) {
                int i0 = mt * 32 + 2 * p, i1 = i0 + 1;
                if (i0 >= cb) break;
                HVX_Vector y0[4], y1[4];
                union { float f; int32_t u; } ug0, ug1, uq0, uq1;
                ug0.f = sc->expG[lh][i0]; uq0.f = sc->qk_sc[lh][i0] * d_sc;
                ug1.f = (i1 < cb) ? sc->expG[lh][i1] : 0.0f;
                uq1.f = (i1 < cb) ? (sc->qk_sc[lh][i1] * d_sc) : 0.0f;
                HVX_Vector veg0 = Q6_V_vsplat_R(ug0.u), vqs0 = Q6_V_vsplat_R(uq0.u);
                HVX_Vector veg1 = Q6_V_vsplat_R(ug1.u), vqs1 = Q6_V_vsplat_R(uq1.u);
                for (int nt = 0; nt < 4; nt++) {
                    HVX_VectorPair pqs  = hvx_f16_to_f32_shuff(qs_tiles[mt * 4 + nt][p]);
                    HVX_VectorPair pqkd = hvx_f16_to_f32_shuff(qkd_tiles[mt * 4 + nt][p]);
                    y0[nt] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pqs), veg0),
                                                Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pqkd), vqs0));
                    y1[nt] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pqs), veg1),
                                                Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pqkd), vqs1));
                }
                for (int sub = 0; sub < 2; sub++) {
                    int idx = (sub == 0) ? i0 : i1;
                    if (idx >= cb) break;
                    HVX_Vector *yv = (sub == 0) ? y0 : y1;
                    HVX_Vector vss = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yv[0], yv[0]), Q6_Vsf_vmpy_VsfVsf(yv[1], yv[1])),
                        Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yv[2], yv[2]), Q6_Vsf_vmpy_VsfVsf(yv[3], yv[3])));
                    float inv_rms = fast_inv_sqrtf(hvx_reduce_sf32(vss) * (1.0f / 128.0f) + 1e-6f);
                    union { float f; int32_t u; } ui; ui.f = inv_rms;
                    HVX_Vector vinv = Q6_V_vsplat_R(ui.u);

                    const uint16_t *zp = zh_base + (size_t)idx * 128u;
                    HVX_VectorPair pz0 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(zp +  0)));
                    HVX_VectorPair pz1 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*(const HVX_Vector *)(zp + 64)));
                    HVX_Vector sg0, sg1, sg2, sg3;
                    hvx_fast_sigmoid_sf_fast4(Q6_V_lo_W(pz0), Q6_V_hi_W(pz0), Q6_V_lo_W(pz1), Q6_V_hi_W(pz1),
                                              &sg0, &sg1, &sg2, &sg3);
                    HVX_Vector o0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yv[0], vinv), wn0), sg0);
                    HVX_Vector o1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yv[1], vinv), wn1), sg1);
                    HVX_Vector o2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yv[2], vinv), wn2), sg2);
                    HVX_Vector o3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(yv[3], vinv), wn3), sg3);

                    size_t tok_off = (size_t)(t0 + idx) * 4096u + (size_t)hv * 128u;
                    if (j->y_fp16) {
                        uint16_t *yo = (uint16_t *)j->Y_out + tok_off;
                        *(HVX_Vector *)(yo +  0) = hvx_f32_to_f16(o0, o1);
                        *(HVX_Vector *)(yo + 64) = hvx_f32_to_f16(o2, o3);
                    } else {
                        float *yo = (float *)j->Y_out + tok_off;
                        *(HVX_Vector *)(yo +  0) = o0;
                        *(HVX_Vector *)(yo + 32) = o1;
                        *(HVX_Vector *)(yo + 64) = o2;
                        *(HVX_Vector *)(yo + 96) = o3;
                    }
                }
            }
        }

        /* State update: S_f16 = expG[cb-1] * S_f16 + d_sc * dS (128x128 FP16) */
        union { float f; int32_t u; } ug, ud;
        ug.f = sc->expG[lh][cb - 1];
        ud.f = d_sc;
        HVX_Vector vgl = Q6_V_vsplat_R(ug.u);
        HVX_Vector vds = Q6_V_vsplat_R(ud.u);
        const HVX_Vector (*ds_tiles)[16] = (const HVX_Vector (*)[16])&sc->dS_tiles[lh][0][0];
        for (int dv_t = 0; dv_t < 4; dv_t++) {
            for (int p = 0; p < 16; p++) {
                int r0 = dv_t * 32 + 2 * p, r1 = r0 + 1;
                for (int dk_pair = 0; dk_pair < 2; dk_pair++) {
                    int dk_t0 = dk_pair * 2, dk_t1 = dk_t0 + 1;
                    HVX_VectorPair pd0 = hvx_f16_to_f32_shuff(ds_tiles[dv_t * 4 + dk_t0][p]);
                    HVX_VectorPair pd1 = hvx_f16_to_f32_shuff(ds_tiles[dv_t * 4 + dk_t1][p]);

                    HVX_Vector *s0p = (HVX_Vector *)(sc->S_f16[lh][r0] + dk_pair * 64);
                    HVX_VectorPair ps0 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*s0p));
                    HVX_Vector ns00 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(ps0), vgl),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pd0), vds));
                    HVX_Vector ns01 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(ps0), vgl),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pd1), vds));
                    *s0p = hvx_f32_to_f16(ns00, ns01);

                    HVX_Vector *s1p = (HVX_Vector *)(sc->S_f16[lh][r1] + dk_pair * 64);
                    HVX_VectorPair ps1 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(*s1p));
                    HVX_Vector ns10 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(ps1), vgl),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pd0), vds));
                    HVX_Vector ns11 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(ps1), vgl),
                                                         Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pd1), vds));
                    *s1p = hvx_f32_to_f16(ns10, ns11);
                }
            }
        }

        if (j->has_next_chunk) {
            hmx_dn_pack_S_wt(sc->S_f16[lh], sc->S_wt[lh]);
        } else {
            const HVX_Vector *s_src = (const HVX_Vector *)&sc->S_f16[lh][0][0];
            HVX_Vector       *s_dst = (HVX_Vector *)(j->S_ddr + (size_t)hv * 16384u);
            for (int v = 0; v < 256; v++) s_dst[v] = s_src[v];
            if (j->S_export) {
                HVX_Vector *s_exp = (HVX_Vector *)(j->S_export + (size_t)hv * 16384u);
                for (int v = 0; v < 256; v++) s_exp[v] = s_src[v];
            }
        }
    }
    if (j->has_next_chunk) hvx_scatter_sync(&sc->S_wt[lh0][0][0][0]);
}

static int hmx_dn_cmd(q4_npu_resp_t *resp) {
    if (!g_hmx_mode || !g_hmx) { resp->status = -2; return 0; }
    const uint32_t B = g_cur_dn.batch;
    if (B < 1u || B > Q4_HMX_FP16_MAX_B || !g_cur_dn.base_va) { resp->status = -3; return 0; }

    const uint8_t *base = (const uint8_t *)(uintptr_t)g_cur_dn.base_va;
    hmx_dn_scratch_t *sc = hmx_dn_sc();
    int h0 = (int)(g_cur_dn.head_range & 0xffffu);
    int h1 = (int)(g_cur_dn.head_range >> 16);
    if (h1 <= h0 || h1 > 32) { h0 = 0; h1 = 32; }
    h0 &= ~1;

    g_hmx_dn_job.Q_f16    = (const uint16_t *)(base + g_cur_dn.q_off);
    g_hmx_dn_job.K_f16    = (const uint16_t *)(base + g_cur_dn.k_off);
    g_hmx_dn_job.V_f16    = (const uint16_t *)(base + g_cur_dn.v_off);
    g_hmx_dn_job.Z_f16    = (const uint16_t *)(base + g_cur_dn.z_off);
    g_hmx_dn_job.S_ddr    = (uint16_t *)(base + g_cur_dn.s_off);
    g_hmx_dn_job.S_export = (g_cur_dn.flags & Q4_DN_F_EXPORT_S)
                            ? (uint16_t *)(g_io_base + g_cur_dn.s_out_io_off) : 0;
    g_hmx_dn_job.meta     = (const hmx_dn_meta_t *)(base + g_cur_dn.meta_off);
    g_hmx_dn_job.Y_out    = (void *)(g_io_base + g_cur_dn.y_off);
    g_hmx_dn_job.B        = (int)B;
    g_hmx_dn_job.h0       = h0;
    g_hmx_dn_job.h1       = h1;
    g_hmx_dn_job.y_fp16   = (g_cur_dn.flags & Q4_DN_F_Y_FP16) ? 1 : 0;

    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) { resp->status = -6; return 0; }

    /* Optional Step 0: L2-coherent User DMA of qkv_f16 (<=2 MiB) & z_f16 (<=1 MiB) from g_io_base
     * into idle VTCM, then 4xHVX conv1d + SiLU + L2norm -> head-major Q, K, V, Z! */
    if (g_cur_dn.flags & Q4_DN_F_DSP_CONV) {
        g_hmx_dn_job.conv_tile_maj = (g_cur_dn.flags & Q4_DN_F_CONV_TILE_MAJ) ? 1 : 0;
        if (g_hmx_dn_job.conv_tile_maj) {
            /* Tile-major qkv_f16 & z_f16 sit L2-hot in g_io_base -> ZERO 3 MiB User DMA! */
            g_hmx_dn_job.qkv_vtcm = (const uint16_t *)(g_io_base + g_cur_dn.qkv_io_off);
            g_hmx_dn_job.z_vtcm   = (const uint16_t *)(g_io_base + g_cur_dn.z_io_off);
        } else {
            uint8_t *vtcm_base = (uint8_t *)sc;
            uint32_t qkv_bytes = B * 8192u * 2u;
            uint32_t z_bytes   = B * 4096u * 2u;
            /* bypass=0 snoops DSP L2 coherently (qkv_f16 & z_f16 were just produced by la_qkv+la_z on DSP!). */
            hmx_dma_fill_link(&g_hmx_dma_descs[0][0][0], &g_hmx_dma_descs[0][0][1],
                              g_io_base + g_cur_dn.qkv_io_off, vtcm_base, qkv_bytes, 0u);
            hmx_dma_fill_link(&g_hmx_dma_descs[0][0][1], 0,
                              g_io_base + g_cur_dn.z_io_off, vtcm_base + 2097152u, z_bytes, 0u);
            Q6_dmstart_A(&g_hmx_dma_descs[0][0][0].d);
            (void)Q6_R_dmwait();
            g_hmx_dn_job.qkv_vtcm = (const uint16_t *)vtcm_base;
            g_hmx_dn_job.z_vtcm   = (const uint16_t *)(vtcm_base + 2097152u);
        }
        g_hmx_dn_job.conv_w   = (const float *)(base + g_cur_dn.conv_w_off);
        g_hmx_dn_job.conv_s   = (float *)(base + g_cur_dn.conv_s_off);
        g_hmx_dn_job.conv_exp = (g_cur_dn.flags & Q4_DN_F_EXPORT_S)
                                ? (float *)(g_io_base + g_cur_dn.conv_out_off) : 0;
        dispatch_hvx(JOB_HMX_DN_CONV);
    }

    for (int i = 0; i < 128; i++) {
        sc->bias_1[i] = (i < 64 && !(i & 1)) ? 0x3c00u : 0u;
        sc->la_norm[i] = g_hmx_dn_job.meta->la_norm[i];
    }
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(sc->bias_1) : "memory");

    uint64_t t_st[7] = {0,0,0,0,0,0,0};
    for (int hv0 = h0; hv0 < h1; hv0 += HMX_DN_WAVE) {
        int nh = h1 - hv0;
        if (nh > HMX_DN_WAVE) nh = HMX_DN_WAVE;
        int nk = (nh + 1) >> 1;
        g_hmx_dn_job.wave_hv0 = hv0;
        g_hmx_dn_job.wave_nh  = nh;

        int n_chunks = ((int)B + HMX_DN_C - 1) / HMX_DN_C;
        for (int ci = 0; ci < n_chunks; ci++) {
            int t0 = ci * HMX_DN_C;
            int cb = (int)B - t0; if (cb > HMX_DN_C) cb = HMX_DN_C;
            g_hmx_dn_job.chunk_t0       = t0;
            g_hmx_dn_job.chunk_cb       = cb;
            g_hmx_dn_job.chunk_idx      = ci;
            g_hmx_dn_job.has_next_chunk = (ci + 1 < n_chunks);

            uint64_t c0 = qurt_sysclock_get_hw_ticks();
            dispatch_hvx(JOB_HMX_DN_STEP1);
            uint64_t c1 = qurt_sysclock_get_hw_ticks();
            t_st[0] += c1 - c0;

            /* Step 2 (HMX): KK = K @ K^T, QK = Q @ K^T (per hk), QS = Q @ S^T (per hv) */
            for (int lk = 0; lk < nk; lk++) {
                const uint16_t (*Q_act)[4][1024] = (const uint16_t (*)[4][1024])&sc->A_tiles[2 * lk    ][0][0];
                const uint16_t (*K_act)[4][1024] = (const uint16_t (*)[4][1024])&sc->A_tiles[2 * lk + 1][0][0];
                const uint16_t (*K_wt)[4][1024]  = (const uint16_t (*)[4][1024])&sc->B_tiles[2 * lk    ][0][0];
                for (int mt = 0; mt < 2; mt++) {
                    for (int nt = 0; nt < 2; nt++) {
                        hmx_f16_tile_mac(K_act[mt], K_wt[nt], sc->C_tiles[2 * lk][mt * 2 + nt],     8191u);
                        hmx_f16_tile_mac(Q_act[mt], K_wt[nt], sc->C_tiles[2 * lk][4 + mt * 2 + nt], 8191u);
                    }
                }
            }
            for (int lh = 0; lh < nh; lh++) {
                int lk = lh >> 1;
                const uint16_t (*Q_act)[4][1024] = (const uint16_t (*)[4][1024])&sc->A_tiles[2 * lk][0][0];
                for (int mt = 0; mt < 2; mt++) {
                    for (int nt = 0; nt < 4; nt++) {
                        hmx_f16_tile_mac(Q_act[mt], sc->S_wt[lh][nt], sc->QS_tiles[lh][mt * 4 + nt], 8191u);
                    }
                }
            }
            uint64_t c2 = qurt_sysclock_get_hw_ticks();
            t_st[1] += c2 - c1;

            dispatch_hvx(JOB_HMX_DN_STEP3);
            uint64_t c3 = qurt_sysclock_get_hw_ticks();
            t_st[2] += c3 - c2;

            /* Step 4 (HMX): Schur complement A10 = (-A11/s1 @ L10) @ (A00/s0) -> W_raw = A @ K_s -> WS_raw = W_raw @ S^T & U_raw = A @ V_s! */
            for (int lh = 0; lh < nh; lh++) {
                hmx_f16_tile_mac(sc->A_tiles[lh][4], sc->A_tiles[lh][6], sc->A_tiles[lh][5], 2047u); /* T = (-A11/s1) @ L10 */
                hmx_f16_tile_mac(sc->A_tiles[lh][5], sc->A_tiles[lh][0], sc->A_tiles[lh][2], 2047u); /* A10 = T @ (A00/s0) */
                const uint16_t (*A_act)[2][1024] = (const uint16_t (*)[2][1024])&sc->A_tiles[lh][0][0];
                uint16_t       (*W_act)[4][1024] = (uint16_t (*)[4][1024])&sc->A_tiles[lh][4][0];
                const uint16_t (*Ks_wt)[2][1024] = (const uint16_t (*)[2][1024])&sc->B_tiles[lh][0][0];
                const uint16_t (*Vs_wt)[2][1024] = (const uint16_t (*)[2][1024])&sc->B_tiles[lh][8][0];
                for (int mt = 0; mt < 2; mt++) {
                    for (int nt = 0; nt < 4; nt++) {
                        hmx_f16_tile_mac(A_act[mt], Ks_wt[nt], W_act[mt][nt],                      4095u);
                        hmx_f16_tile_mac(A_act[mt], Vs_wt[nt], sc->C_tiles[lh][8 + mt * 4 + nt],   4095u);
                    }
                    /* W_act[mt][0..3] is ALREADY in exact HMX act-tile layout -> feed straight into WS! */
                    for (int nt = 0; nt < 4; nt++) {
                        hmx_f16_tile_mac(W_act[mt], sc->S_wt[lh][nt], sc->C_tiles[lh][mt * 4 + nt], 8191u);
                    }
                }
            }
            uint64_t c4 = qurt_sysclock_get_hw_ticks();
            t_st[3] += c4 - c3;

            dispatch_hvx(JOB_HMX_DN_STEP5);
            uint64_t c5 = qurt_sysclock_get_hw_ticks();
            t_st[4] += c5 - c4;

            /* Step 6 (HMX): QKd = QK_tril @ delta, dS = delta^T @ Ks */
            for (int lh = 0; lh < nh; lh++) {
                const uint16_t (*qkt_act)[2][1024] = (const uint16_t (*)[2][1024])&sc->A_tiles[lh][12][0];
                const uint16_t (*D_wt)[2][1024]    = (const uint16_t (*)[2][1024])&sc->B_tiles[lh][0][0];
                const uint16_t (*D_act)[2][1024]   = (const uint16_t (*)[2][1024])&sc->A_tiles[lh][0][0];
                const uint16_t (*Ks_wt)[2][1024]   = (const uint16_t (*)[2][1024])&sc->B_tiles[lh][8][0];
                for (int mt = 0; mt < 2; mt++) {
                    for (int nt = 0; nt < 4; nt++) {
                        hmx_f16_tile_mac(qkt_act[mt], D_wt[nt], sc->C_tiles[lh][mt * 4 + nt], 4095u);
                    }
                }
                for (int dv_t = 0; dv_t < 4; dv_t++) {
                    for (int dk_t = 0; dk_t < 4; dk_t++) {
                        hmx_f16_tile_mac(D_act[dv_t], Ks_wt[dk_t], sc->dS_tiles[lh][dv_t * 4 + dk_t], 4095u);
                    }
                }
            }
            uint64_t c6 = qurt_sysclock_get_hw_ticks();
            t_st[5] += c6 - c5;

            dispatch_hvx(JOB_HMX_DN_STEP7);
            uint64_t c7 = qurt_sysclock_get_hw_ticks();
            t_st[6] += c7 - c6;
        }
    }
    if (!g_hmx_dn_job.y_fp16 && g_hmx_dn_job.S_export) {
        uint32_t *pr = (uint32_t *)(g_io_base + g_cur_dn.s_out_io_off + 1048576u);
        for (int i = 0; i < 7; i++) pr[i] = (uint32_t)((t_st[i] * 1000u) / 19200u);
        __asm__ volatile("dccleana(%0)" :: "r"(pr) : "memory");
    }

    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks() - start) * 1000u) / 19200u);
    return 1;
}

/* ============================================================================
 * Phase 4: Direct FP16 HMX Causal FlashAttention (B=1..128, HQ=16, HKV=2, HD=256)
 *
 * Key architecture (GQA 8:1 reuse + fused HMX diagonal O-rescaling):
 *   - Processes 1 KV head at a time (shared across ALL 8 Q heads x B<=128 tokens!).
 *   - Loads Q_act[32][8] (scaled by 0x2c00 = 1/16 = 1/sqrt(256) in FP16!) ONCE per KV head.
 *   - Streams 64-token block-major KV tiles (32 KB K + 32 KB V contiguous per block).
 *   - Fuses O_new = diag(exp(m_old - m_new)) @ O_old + P @ V in a single HMX pass!
 *   - Fuses final 1/l_sum normalization + sigmoid(Gate) -> FP16/FP32 output in g_io_base.
 * ============================================================================ */
#define HMX_FA_KBLK 64
#define HMX_FA_MAX_QT 32 /* 8 GQA Q-heads x 4 batch-tiles (B <= 128) */

typedef struct {
    /* All HMX tile arrays 64 KiB-aligned -> NEVER straddle 4 MiB VTCM page boundary! */
    uint16_t Q_act[HMX_FA_MAX_QT][8][1024];    /* 512 KB: [h_loc*4 + bt][dt=0..7] */
    uint16_t O_tiles[HMX_FA_MAX_QT][8][1024];  /* 512 KB: [h_loc*4 + bt][dt=0..7] */
    uint16_t S_tiles[HMX_FA_MAX_QT][2][1024];  /* 128 KB: S_raw -> overwritten in-place by P */
    uint16_t d_diag[HMX_FA_MAX_QT][1024];      /*  64 KB: diagonal exp(m_old - m_new) tiles */
    uint16_t K_wt[2][8][1024];                 /*  32 KB: [kt=0..1][dt=0..7] */
    uint16_t V_wt[8][2][1024];                 /*  32 KB: [dt=0..7][kt=0..1] */

    float    m_max[HMX_FA_MAX_QT][32] __attribute__((aligned(128))); /* 4 KB */
    float    l_sum[HMX_FA_MAX_QT][32] __attribute__((aligned(128))); /* 4 KB */
    uint16_t bias_1[128]              __attribute__((aligned(256)));
} hmx_fa_scratch_t;

_Static_assert(sizeof(hmx_fa_scratch_t) + 65536u <= offsetof(hmx_scratch_t, bias),
               "64KB-aligned hmx_fa_scratch_t must fit inside g_hmx before bias/digits");

static inline hmx_fa_scratch_t *hmx_fa_sc(void) {
    return (hmx_fa_scratch_t *)(((uintptr_t)g_hmx + 65535u) & ~65535u);
}

typedef struct {
    const uint16_t *Q_f16;    /* [16][B][256] head-major */
    const uint16_t *Gate_f16; /* [16][B][256] head-major */
    const uint16_t *K_f16;    /* [n_blk][2][64][256] block-major */
    const uint16_t *V_f16;    /* [n_blk][2][64][256] block-major */
    const uint16_t *qsa_mask; /* [n_blk][B], one bit per 4 keys */
    void           *O_out;    /* [B][4096] FP16 or FP32 */
    int B, nbt;
    int base_pos, kv_len;
    int o_fp16;
    /* per-kv / per-block state */
    int cur_kv;
    int cur_kb;
    int cur_k_cnt;
} hmx_fa_job_t;

static hmx_fa_job_t g_hmx_fa_job;

static void hmx_fa_init_hvx(int tid) {
    if (tid >= 4) return;
    hmx_fa_scratch_t *sc = hmx_fa_sc();
    const hmx_fa_job_t *j = &g_hmx_fa_job;
    const int B = j->B, nbt = j->nbt;
    const int kv = j->cur_kv;
    const HVX_Vector vz = Q6_V_vzero();
    const HVX_Vector v_sc = Q6_Vh_vsplat_R(0x2c00u); /* 1/16 = 1/sqrt(256) exact! */
    const HVX_Vector v_ninf = Q6_V_vsplat_R((int32_t)0xf1a00000u); /* -1e30f approx -> use exact union */
    (void)v_ninf;
    union { float f; int32_t u; } uninf; uninf.f = -1e30f;
    const HVX_Vector vm_init = Q6_V_vsplat_R(uninf.u);

    for (int h_loc = tid * 2; h_loc < tid * 2 + 2; h_loc++) {
        int h = kv * 8 + h_loc;
        const uint16_t *qh_base = j->Q_f16 + (size_t)h * (size_t)B * 256u;
        hex_l2fetch(qh_base, (uint32_t)B * 512u, (uint32_t)B * 512u, 1u);
        for (int bt = 0; bt < nbt; bt++) {
            int qt = h_loc * 4 + bt;
            *(HVX_Vector *)sc->m_max[qt] = vm_init;
            *(HVX_Vector *)sc->l_sum[qt] = vz;
            int b0 = bt * 32;
            for (int p = 0; p < 16; p++) {
                int i0 = b0 + 2 * p, i1 = i0 + 1;
                const uint16_t *p0 = (i0 < B) ? (qh_base + (size_t)i0 * 256u) : 0;
                const uint16_t *p1 = (i1 < B) ? (qh_base + (size_t)i1 * 256u) : 0;
                for (int dg = 0; dg < 4; dg++) {
                    HVX_Vector a0 = p0 ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *)(p0 + dg * 64), v_sc)) : vz;
                    HVX_Vector a1 = p1 ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(*(const HVX_Vector *)(p1 + dg * 64), v_sc)) : vz;
                    HVX_VectorPair vp = Q6_W_vshuff_VVR(a1, a0, -64);
                    ((HVX_Vector *)sc->Q_act[qt][2 * dg    ])[p] = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
                    ((HVX_Vector *)sc->Q_act[qt][2 * dg + 1])[p] = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
                }
            }
        }
    }
}

static void hmx_fa_pack_kv_hvx(int tid) {
    if (tid >= 4) return;
    hmx_fa_scratch_t *sc = hmx_fa_sc();
    const hmx_fa_job_t *j = &g_hmx_fa_job;
    const int kv   = j->cur_kv;
    const int blk  = j->cur_kb >> 6;
    const int kcnt = j->cur_k_cnt;
    const uint16_t *k_blk = j->K_f16 + ((size_t)blk * 2u + (size_t)kv) * 64u * 256u;
    const uint16_t *v_blk = j->V_f16 + ((size_t)blk * 2u + (size_t)kv) * 64u * 256u;
    const HVX_Vector v_scat_base = *(const HVX_Vector *)g_hmx_scat_off;
    const HVX_Vector vz = Q6_V_vzero();

    /* Each thread handles 16 rows (r = tid*16 .. tid*16+15) of K (scatter) and V (vshuff). */
    const int r_start = tid * 16;
    const int r_end   = r_start + 16;
    hex_l2fetch(k_blk + (size_t)r_start * 256u, 16u * 512u, 16u * 512u, 1u);
    hex_l2fetch(v_blk + (size_t)r_start * 256u, 16u * 512u, 16u * 512u, 1u);

    for (int r = r_start; r < r_end; r++) {
        int kt = r >> 5, lr = r & 31;
        HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(lr * 4));
        if (r < kcnt) {
            const HVX_Vector *kp = (const HVX_Vector *)(k_blk + (size_t)r * 256u);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&sc->K_wt[kt][0][0], 4095, v_off, kp[0]);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&sc->K_wt[kt][2][0], 4095, v_off, kp[1]);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&sc->K_wt[kt][4][0], 4095, v_off, kp[2]);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&sc->K_wt[kt][6][0], 4095, v_off, kp[3]);
        } else {
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&sc->K_wt[kt][0][0], 4095, v_off, vz);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&sc->K_wt[kt][2][0], 4095, v_off, vz);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&sc->K_wt[kt][4][0], 4095, v_off, vz);
            Q6_vscatter_RMVwV((int32_t)(uintptr_t)&sc->K_wt[kt][6][0], 4095, v_off, vz);
        }
    }
    for (int r = r_start; r < r_end; r += 2) {
        int tt = r >> 5, p = (r & 31) >> 1;
        const HVX_Vector *vp0 = (r     < kcnt) ? (const HVX_Vector *)(v_blk + (size_t)r * 256u)       : 0;
        const HVX_Vector *vp1 = (r + 1 < kcnt) ? (const HVX_Vector *)(v_blk + (size_t)(r + 1) * 256u) : 0;
        for (int dg = 0; dg < 4; dg++) {
            HVX_Vector a0 = vp0 ? vp0[dg] : vz;
            HVX_Vector a1 = vp1 ? vp1[dg] : vz;
            HVX_VectorPair vp = Q6_W_vshuff_VVR(a1, a0, -64);
            ((HVX_Vector *)sc->V_wt[2 * dg    ][tt])[p] = Q6_Vh_vshuff_Vh(Q6_V_lo_W(vp));
            ((HVX_Vector *)sc->V_wt[2 * dg + 1][tt])[p] = Q6_Vh_vshuff_Vh(Q6_V_hi_W(vp));
        }
    }
    hvx_scatter_sync(&sc->K_wt[0][0][0]);
}

static void hmx_fa_softmax_hvx(int tid) {
    if (tid >= 4) return;
    hmx_fa_scratch_t *sc = hmx_fa_sc();
    const hmx_fa_job_t *j = &g_hmx_fa_job;
    const int B = j->B, nbt = j->nbt;
    const int kb = j->cur_kb, kcnt = j->cur_k_cnt;
    const int base_pos = j->base_pos;
    const HVX_Vector vz = Q6_V_vzero();
    union { float f; int32_t u; } uninf; uninf.f = -1e30f;
    const HVX_Vector vninf = Q6_V_vsplat_R(uninf.u);

    static const int32_t lane_idx0[32] __attribute__((aligned(128))) = {
         0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    };
    static const int32_t lane_idx1[32] __attribute__((aligned(128))) = {
        32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63
    };
    const HVX_Vector vidx0 = *(const HVX_Vector *)lane_idx0;
    const HVX_Vector vidx1 = *(const HVX_Vector *)lane_idx1;
    const HVX_Vector vkpos0 = Q6_Vw_vadd_VwVw(vidx0, Q6_V_vsplat_R(kb));
    const HVX_Vector vkpos1 = Q6_Vw_vadd_VwVw(vidx1, Q6_V_vsplat_R(kb));
    static const int32_t qsa_bits[32] __attribute__((aligned(128))) = {
        1,1,1,1, 2,2,2,2, 4,4,4,4, 8,8,8,8,
        16,16,16,16, 32,32,32,32, 64,64,64,64, 128,128,128,128,
    };
    const HVX_Vector vbits = *(const HVX_Vector *)qsa_bits;
    const uint16_t *qsa = j->qsa_mask ? j->qsa_mask + (size_t)(kb >> 6) * B : 0;

    for (int bt = 0; bt < nbt; bt++) {
        int b0 = bt * 32;
        int b_end = b0 + 32; if (b_end > B) b_end = B;
        int max_qpos = base_pos + b_end - 1;
        if (kb > max_qpos) continue; /* causally skipped */
        int min_qpos = base_pos + b0;
        int need_mask = (kb + 63 > min_qpos) || (kcnt < 64);

        for (int h_loc = tid * 2; h_loc < tid * 2 + 2; h_loc++) {
            int qt = h_loc * 4 + bt;
            HVX_Vector *s0_v = (HVX_Vector *)sc->S_tiles[qt][0];
            HVX_Vector *s1_v = (HVX_Vector *)sc->S_tiles[qt][1];
            float alpha_f32[32] __attribute__((aligned(128)));

            for (int p = 0; p < 16; p++) {
                HVX_VectorPair ps0 = hvx_f16_to_f32_shuff(s0_v[p]);
                HVX_VectorPair ps1 = (kcnt > 32) ? hvx_f16_to_f32_shuff(s1_v[p]) : Q6_W_vcombine_VV(vninf, vninf);
                int lr0 = 2 * p, lr1 = lr0 + 1;
                int b_0 = b0 + lr0, b_1 = b0 + lr1;
                HVX_Vector r00 = Q6_V_lo_W(ps0), r01 = Q6_V_lo_W(ps1);
                HVX_Vector r10 = Q6_V_hi_W(ps0), r11 = Q6_V_hi_W(ps1);
                int valid0 = b_0 < B, valid1 = b_1 < B;
                if (qsa) {
                    uint32_t m0 = valid0 ? qsa[b_0] : 0, m1 = valid1 ? qsa[b_1] : 0;
                    valid0 = m0 && base_pos + b_0 >= kb;
                    valid1 = m1 && base_pos + b_1 >= kb;
                    r00 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(vbits, Q6_V_vsplat_R(m0 & 255u)), vz), r00, vninf);
                    r01 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(vbits, Q6_V_vsplat_R(m0 >> 8)), vz), r01, vninf);
                    r10 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(vbits, Q6_V_vsplat_R(m1 & 255u)), vz), r10, vninf);
                    r11 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(vbits, Q6_V_vsplat_R(m1 >> 8)), vz), r11, vninf);
                }
                if (need_mask) {
                    if (b_0 < B) {
                        int ql = base_pos + b_0 + 1; if (ql > kb + kcnt) ql = kb + kcnt;
                        HVX_Vector vq = Q6_V_vsplat_R(ql);
                        r00 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vq, vkpos0), r00, vninf);
                        r01 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vq, vkpos1), r01, vninf);
                    }
                    if (b_1 < B) {
                        int ql = base_pos + b_1 + 1; if (ql > kb + kcnt) ql = kb + kcnt;
                        HVX_Vector vq = Q6_V_vsplat_R(ql);
                        r10 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vq, vkpos0), r10, vninf);
                        r11 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(vq, vkpos1), r11, vninf);
                    }
                }
                float a0 = (qsa && kb && !valid0) ? 1.0f : 0.0f;
                float a1 = (qsa && kb && !valid1) ? 1.0f : 0.0f;
                HVX_Vector vm0 = vz, vm1 = vz;
                if (valid0) {
                    float m_blk = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(r00, r01));
                    if (qsa && m_blk == -1e30f) valid0 = 0;
                    float m_old = sc->m_max[qt][lr0];
                    float m_new = (m_blk > m_old) ? m_blk : m_old;
                    a0 = (kb == 0) ? 0.0f : fast_expf(m_old - m_new);
                    sc->m_max[qt][lr0] = m_new;
                    union { float f; int32_t u; } um; um.f = m_new;
                    vm0 = Q6_V_vsplat_R(um.u);
                }
                if (valid1) {
                    float m_blk = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(r10, r11));
                    if (qsa && m_blk == -1e30f) valid1 = 0;
                    float m_old = sc->m_max[qt][lr1];
                    float m_new = (m_blk > m_old) ? m_blk : m_old;
                    a1 = (kb == 0) ? 0.0f : fast_expf(m_old - m_new);
                    sc->m_max[qt][lr1] = m_new;
                    union { float f; int32_t u; } um; um.f = m_new;
                    vm1 = Q6_V_vsplat_R(um.u);
                }
                alpha_f32[lr0] = a0;
                alpha_f32[lr1] = a1;

                HVX_Vector e00 = vz, e01 = vz, e10 = vz, e11 = vz;
                if (kcnt > 32) {
                    hvx_fast_exp_sf4(Q6_Vsf_vsub_VsfVsf(r00, vm0), Q6_Vsf_vsub_VsfVsf(r01, vm0),
                                     Q6_Vsf_vsub_VsfVsf(r10, vm1), Q6_Vsf_vsub_VsfVsf(r11, vm1),
                                     &e00, &e01, &e10, &e11);
                } else {
                    hvx_fast_exp_sf2(Q6_Vsf_vsub_VsfVsf(r00, vm0), Q6_Vsf_vsub_VsfVsf(r10, vm1), &e00, &e10);
                }
                if (valid0) sc->l_sum[qt][lr0] = sc->l_sum[qt][lr0] * a0 + hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(e00, e01));
                else         { e00 = vz; e01 = vz; }
                if (valid1) sc->l_sum[qt][lr1] = sc->l_sum[qt][lr1] * a1 + hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(e10, e11));
                else         { e10 = vz; e11 = vz; }

                s0_v[p] = hvx_f32_to_f16_shuff(e00, e10);
                if (kcnt > 32) s1_v[p] = hvx_f32_to_f16_shuff(e01, e11);
            }

            /* Build diagonal FP16 tile d_diag[qt] when kb > 0 (pure HVX vmux, ZERO scatter/aliasing!) */
            if (kb > 0) {
                uint16_t a_h[64] __attribute__((aligned(128)));
                *(HVX_Vector *)a_h = hvx_f32_to_f16(*(const HVX_Vector *)alpha_f32, vz);
                HVX_Vector *dd = (HVX_Vector *)sc->d_diag[qt];
                for (int p = 0; p < 16; p++) {
                    HVX_Vector v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vidx0, Q6_V_vsplat_R(2 * p)),
                                                 Q6_V_vsplat_R((int32_t)(uint32_t)a_h[2 * p]), vz);
                    v = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(vidx0, Q6_V_vsplat_R(2 * p + 1)),
                                      Q6_V_vsplat_R((int32_t)((uint32_t)a_h[2 * p + 1] << 16)), v);
                    dd[p] = v;
                }
            }
        }
    }
}

static void hmx_fa_finish_hvx(int tid) {
    if (tid >= 4) return;
    hmx_fa_scratch_t *sc = hmx_fa_sc();
    const hmx_fa_job_t *j = &g_hmx_fa_job;
    const int B = j->B, nbt = j->nbt;
    const int kv = j->cur_kv;

    for (int h_loc = tid * 2; h_loc < tid * 2 + 2; h_loc++) {
        int h = kv * 8 + h_loc;
        const uint16_t *gh_base = j->Gate_f16 + (size_t)h * (size_t)B * 256u;
        hex_l2fetch(gh_base, (uint32_t)B * 512u, (uint32_t)B * 512u, 1u);
        for (int bt = 0; bt < nbt; bt++) {
            int qt = h_loc * 4 + bt;
            int b0 = bt * 32;
            const HVX_Vector (*ot)[16] = (const HVX_Vector (*)[16])&sc->O_tiles[qt][0][0];
            for (int p = 0; p < 16; p++) {
                int i0 = b0 + 2 * p, i1 = i0 + 1;
                if (i0 >= B) break;
                union { float f; int32_t u; } ui0, ui1;
                float l0 = sc->l_sum[qt][2 * p];
                float l1 = (i1 < B) ? sc->l_sum[qt][2 * p + 1] : 1.0f;
                ui0.f = (l0 > 1e-20f) ? (1.0f / l0) : 0.0f;
                ui1.f = (l1 > 1e-20f) ? (1.0f / l1) : 0.0f;
                HVX_Vector vinv0 = Q6_V_vsplat_R(ui0.u);
                HVX_Vector vinv1 = Q6_V_vsplat_R(ui1.u);
                const HVX_Vector *gp0 = (const HVX_Vector *)(gh_base + (size_t)i0 * 256u);
                const HVX_Vector *gp1 = (i1 < B) ? (const HVX_Vector *)(gh_base + (size_t)i1 * 256u) : 0;

                for (int dg = 0; dg < 4; dg++) {
                    HVX_VectorPair po0 = hvx_f16_to_f32_shuff(ot[2 * dg    ][p]);
                    HVX_VectorPair po1 = hvx_f16_to_f32_shuff(ot[2 * dg + 1][p]);
                    HVX_VectorPair pg0 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(gp0[dg]));
                    if (gp1) {
                        HVX_VectorPair pg1 = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(gp1[dg]));
                        HVX_Vector sg00, sg01, sg10, sg11;
                        hvx_fast_sigmoid_sf_fast4(Q6_V_lo_W(pg0), Q6_V_hi_W(pg0), Q6_V_lo_W(pg1), Q6_V_hi_W(pg1),
                                                  &sg00, &sg01, &sg10, &sg11);
                        HVX_Vector r00 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(po0), vinv0), sg00);
                        HVX_Vector r01 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(po1), vinv0), sg01);
                        HVX_Vector r10 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(po0), vinv1), sg10);
                        HVX_Vector r11 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(po1), vinv1), sg11);
                        size_t off0 = (size_t)i0 * 4096u + (size_t)h * 256u + (size_t)dg * 64u;
                        size_t off1 = (size_t)i1 * 4096u + (size_t)h * 256u + (size_t)dg * 64u;
                        if (j->o_fp16) {
                            *(HVX_Vector *)((uint16_t *)j->O_out + off0) = hvx_f32_to_f16(r00, r01);
                            *(HVX_Vector *)((uint16_t *)j->O_out + off1) = hvx_f32_to_f16(r10, r11);
                        } else {
                            *(HVX_Vector *)((float *)j->O_out + off0 +  0) = r00;
                            *(HVX_Vector *)((float *)j->O_out + off0 + 32) = r01;
                            *(HVX_Vector *)((float *)j->O_out + off1 +  0) = r10;
                            *(HVX_Vector *)((float *)j->O_out + off1 + 32) = r11;
                        }
                    } else {
                        HVX_Vector r00 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(po0), vinv0), hvx_fast_sigmoid_sf_fast(Q6_V_lo_W(pg0)));
                        HVX_Vector r01 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(po1), vinv0), hvx_fast_sigmoid_sf_fast(Q6_V_hi_W(pg0)));
                        size_t off0 = (size_t)i0 * 4096u + (size_t)h * 256u + (size_t)dg * 64u;
                        if (j->o_fp16) {
                            *(HVX_Vector *)((uint16_t *)j->O_out + off0) = hvx_f32_to_f16(r00, r01);
                        } else {
                            *(HVX_Vector *)((float *)j->O_out + off0 +  0) = r00;
                            *(HVX_Vector *)((float *)j->O_out + off0 + 32) = r01;
                        }
                    }
                }
            }
        }
    }
}

static int hmx_fa_cmd(q4_npu_resp_t *resp) {
    if (!g_hmx_mode || !g_hmx) { resp->status = -2; return 0; }
    const uint32_t B = g_cur_fa.batch;
    const uint32_t kv_len_u = g_cur_fa.kv_len;
    const uint32_t o_bytes = B * 4096u * ((g_cur_fa.flags & Q4_FA_F_O_FP16) ? 2u : 4u);
    if (B < 1u || B > Q4_HMX_FP16_MAX_B || !g_cur_fa.base_va ||
        kv_len_u < B || kv_len_u > Q4_FA_QSA_MAX_KV || g_cur_fa.base_pos != kv_len_u - B ||
        g_cur_fa.o_off > g_hmx_io_size || o_bytes > g_hmx_io_size - g_cur_fa.o_off) {
        resp->status = -3; return 0;
    }
    const int sparse = (g_cur_fa.flags & Q4_FA_F_QSA_MASK) != 0;
    if (sparse && ((g_cur_fa.mask_off & 127u) || g_cur_fa.mask_off > 14u * 1024u * 1024u)) {
        resp->status = -3; return 0;
    }

    const uint8_t *base = (const uint8_t *)(uintptr_t)g_cur_fa.base_va;
    hmx_fa_scratch_t *sc = hmx_fa_sc();
    g_hmx_fa_job.Q_f16    = (const uint16_t *)(base + g_cur_fa.q_off);
    g_hmx_fa_job.Gate_f16 = (const uint16_t *)(base + g_cur_fa.gate_off);
    g_hmx_fa_job.K_f16    = (const uint16_t *)(base + g_cur_fa.k_off);
    g_hmx_fa_job.V_f16    = (const uint16_t *)(base + g_cur_fa.v_off);
    g_hmx_fa_job.qsa_mask = sparse ? (const uint16_t *)(base + g_cur_fa.mask_off) : 0;
    g_hmx_fa_job.O_out    = (void *)(g_io_base + g_cur_fa.o_off);
    g_hmx_fa_job.B        = (int)B;
    g_hmx_fa_job.nbt      = ((int)B + 31) >> 5;
    g_hmx_fa_job.base_pos = (int)g_cur_fa.base_pos;
    g_hmx_fa_job.kv_len   = (int)g_cur_fa.kv_len;
    g_hmx_fa_job.o_fp16   = (g_cur_fa.flags & Q4_FA_F_O_FP16) ? 1 : 0;

    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) { resp->status = -6; return 0; }

    for (int i = 0; i < 128; i++) sc->bias_1[i] = (i < 64 && !(i & 1)) ? 0x3c00u : 0u;
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(sc->bias_1) : "memory");

    const int nbt      = g_hmx_fa_job.nbt;
    const int kv_len   = g_hmx_fa_job.kv_len;
    const int base_pos = g_hmx_fa_job.base_pos;

    for (int kv = 0; kv < 2; kv++) {
        g_hmx_fa_job.cur_kv = kv;
        dispatch_hvx(JOB_HMX_FA_INIT);

        for (int kb = 0; kb < kv_len; kb += HMX_FA_KBLK) {
            int kcnt = kv_len - kb;
            if (kcnt > HMX_FA_KBLK) kcnt = HMX_FA_KBLK;
            g_hmx_fa_job.cur_kb    = kb;
            g_hmx_fa_job.cur_k_cnt = kcnt;

            dispatch_hvx(JOB_HMX_FA_PACK_KV);

            /* Step B (HMX): S = Q_scaled @ K^T across all 8 GQA Q-heads x active batch-tiles! */
            for (int bt = 0; bt < nbt; bt++) {
                int b_end = (bt + 1) * 32; if (b_end > (int)B) b_end = (int)B;
                if (kb > base_pos + b_end - 1) continue;
                for (int h_loc = 0; h_loc < 8; h_loc++) {
                    int qt = h_loc * 4 + bt;
                    hmx_f16_tile_mac(sc->Q_act[qt], sc->K_wt[0], sc->S_tiles[qt][0], 16383u);
                    if (kcnt > 32) {
                        hmx_f16_tile_mac(sc->Q_act[qt], sc->K_wt[1], sc->S_tiles[qt][1], 16383u);
                    }
                }
            }

            /* Step C (4xHVX): causal mask + online softmax -> P in S_tiles, alpha in d_diag! */
            dispatch_hvx(JOB_HMX_FA_SOFTMAX);

            /* Step D (HMX): O = d_diag @ O_old + P @ V! */
            uint32_t pv_rng = (kcnt > 32) ? 4095u : 2047u;
            for (int bt = 0; bt < nbt; bt++) {
                int b_end = (bt + 1) * 32; if (b_end > (int)B) b_end = (int)B;
                if (kb > base_pos + b_end - 1) continue;
                for (int h_loc = 0; h_loc < 8; h_loc++) {
                    int qt = h_loc * 4 + bt;
                    if (kb == 0) {
                        for (int dt = 0; dt < 8; dt++) {
                            hmx_f16_tile_mac(sc->S_tiles[qt], sc->V_wt[dt], sc->O_tiles[qt][dt], pv_rng);
                        }
                    } else {
                        for (int dt = 0; dt < 8; dt++) {
                            __asm__ volatile(
                                "mxclracc.hf\n"
                                "{ activation.hf = mxmem(%0, %5):deep\n"
                                "  weight.hf = mxmem(%1, %5) }\n"
                                "{ activation.hf = mxmem(%2, %4):deep\n"
                                "  weight.hf = mxmem(%3, %4) }\n"
                                "mxmem(%1, %6):after.hf = acc\n"
                                :: "r"(sc->d_diag[qt]), "r"(sc->O_tiles[qt][dt]),
                                   "r"(sc->S_tiles[qt]), "r"(sc->V_wt[dt]),
                                   "r"(pv_rng), "r"(2047u), "r"(0)
                                : "memory");
                        }
                    }
                }
            }
        }

        dispatch_hvx(JOB_HMX_FA_FINISH);
    }

    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks() - start) * 1000u) / 19200u);
    return 1;
}
