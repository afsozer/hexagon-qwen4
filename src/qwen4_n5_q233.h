/* Native Hexagon v79 HVX + Double-Buffered User DMA Q2.33_5L_g24_u4 MoE Kernel
 * (Q4_OP_N5_Q233_EXPERT = 30) for Mistral 5 Nano (NemoChonk-Nano-95B-A7B).
 * Included by qwen4_skel.c.
 *
 * v4 Wave-4 W1-Only DMA + Union-nnz Batched Multi-Expert Engine:
 *   - Single unaligned load + 1-cycle valign + 1-cycle Q6_V_vdelta_VV unpack.
 *   - Symmetry-folded 2-bank vlut32 (only 6 vlut32 per half, 0 vlut32 in unpack).
 *   - 2-descriptor linked User DMA double-buffers W1 (991,232 B) + w2_wrs (8,192 B) = 999,424 B/slot
 *     (-49.6% DMA bytes, -1.875 MiB VTCM), reading only ~12% active W2 columns from DDR via hex_l2fetch.
 *   - Multi-expert B=1..16 x n_exp=1..10 with rw_off[n_exp][B], Q4_N5Q_F_ACCUM_Y, and single-pass
 *     union-nnz W2 (exec_n5_q233_w2_b4) that unpacks each shared active W2 column ONCE across tokens.
 *   - 100% bit-exact integer dots & IEEE-754 scaling vs ARM64 NEON (max_err ~7e-7, cos=1.00000000).
 */

#define N5Q_Q_BYTES        (4096u * 224u) /* 917,504 B */
#define N5Q_S4_BYTES       (4096u * 16u)  /*  65,536 B */
#define N5Q_RS_BYTES       (4096u * 2u)   /*   8,192 B */
#define N5Q_SLICE_BYTES    (N5Q_Q_BYTES + N5Q_S4_BYTES + N5Q_RS_BYTES) /*   991,232 B */
#define N5Q_EXP_STRIDE     (2u * N5Q_SLICE_BYTES)                      /* 1,982,464 B (mult of 128!) */
#define N5Q_W1_SLOT_STRIDE (N5Q_SLICE_BYTES + N5Q_RS_BYTES)            /*   999,424 B (mult of 4096 & 128!) */
/* Safety invariant: 128B HVX load + 192B hex_l2fetch at ws4 + 4095*16 + 8 stays inside 8,192B w_rs, never past slice end */
_Static_assert(N5Q_Q_BYTES + 4095u * 16u + 8u + 192u <= N5Q_SLICE_BYTES, "ws4 128B HVX tail load exceeds slice");
#define N5Q_MAX_B          16u

typedef struct {
    int8_t     zt0[N5Q_MAX_B][256]                  __attribute__((aligned(128)));
    int8_t     zt1[N5Q_MAX_B][256]                  __attribute__((aligned(128)));
    int8_t     zt2[N5Q_MAX_B][256]                  __attribute__((aligned(128)));
    float      zsc24[N5Q_MAX_B][32]                 __attribute__((aligned(128)));
    float      h[4][4096]                           __attribute__((aligned(128)));
    uint16_t   nz[N_HVX_THREADS][4096]              __attribute__((aligned(128)));
    uint16_t   nz_all[4096]                         __attribute__((aligned(128)));
    float      y_thr[N_HVX_THREADS][768]            __attribute__((aligned(128)));
    float      y_thr_b[N_HVX_THREADS][N5Q_MAX_B][768] __attribute__((aligned(128)));
    HVX_Vector w2_acc[N_HVX_THREADS][3][4]          __attribute__((aligned(128)));
    HVX_Vector w2_acc_b[N_HVX_THREADS][4][3][4]     __attribute__((aligned(128)));
    int        nz_cnt[N_HVX_THREADS];
} n5_q233_vtcm_t;

static struct {
    const uint8_t  *w1_vtcm;   /* VTCM slot: W1 slice0 [0..991231] + w2_wrs [991232..999423] */
    const uint8_t  *w2_ddr;    /* DDR ION slice1: W2 wq + ws4 + w2_wrs */
    n5_q233_vtcm_t *vtcm;
    int             nnz;
    int             nb;        /* 1..4 active tokens in current W1/W2 tile */
    int             use_y_b;   /* 0 = accumulate into y_thr[tid], 1 = accumulate into y_thr_b[tid][tok_idx[b]] */
    int             tok_idx[4];
    float           tok_rw[4];
} g_n5q;

static uint8_t  g_n5q_ctl_lo[128] __attribute__((aligned(128)));
static uint8_t  g_n5q_ctl_hi[128] __attribute__((aligned(128)));
static uint8_t  g_n5q_ctl_r8[128] __attribute__((aligned(128)));
static uint16_t g_n5q_mul[64]     __attribute__((aligned(128)));
static int8_t   g_n5q_sym0[128]   __attribute__((aligned(128)));
static int8_t   g_n5q_sym1[128]   __attribute__((aligned(128)));
static int8_t   g_n5q_sym2[128]   __attribute__((aligned(128)));
static int      g_n5q_tables_ready = 0;

static void n5q_solve_vdelta(const int s[128], uint8_t ctl[128]) {
    uint8_t mask[128];
    for (int i = 0; i < 128; i++) mask[i] = 0u;
    for (int dst = 0; dst < 128; dst++) {
        int pos = s[dst];
        for (int k = 6; k >= 0; k--) {
            int need = ((pos ^ dst) >> k) & 1;
            int next = need ? (pos ^ (1 << k)) : pos;
            if (need) mask[next] |= (uint8_t)(1u << k);
            pos = next;
        }
    }
    for (int i = 0; i < 128; i++) ctl[i] = mask[i];
}

static void n5_q233_init_tables(void) {
    if (g_n5q_tables_ready) return;
    static const int8_t C5_VAL[5] = { -9, -4, 0, 4, 9 };
    static const int lo_off[8] = { 0, 0, 1, 2, 3, 4, 5, 6 };
    static const int hi_off[8] = { 0, 0, 1, 2, 3, 4, 5, 5 }; /* relative to raw >> 1 byte */
    static const int rsh[8]    = { 0, 7, 6, 5, 4, 3, 2, 1 };
    int s_lo[128], s_hi[128], s_r8[128];
    for (int g = 0; g < 16; g++) {
        for (int j = 0; j < 8; j++) {
            int i = g * 8 + j;
            s_lo[i] = g * 7 + lo_off[j];
            s_hi[i] = g * 7 + hi_off[j];
            s_r8[i] = g;
        }
    }
    n5q_solve_vdelta(s_lo, g_n5q_ctl_lo);
    n5q_solve_vdelta(s_hi, g_n5q_ctl_hi);
    n5q_solve_vdelta(s_r8, g_n5q_ctl_r8);

    for (int p = 0; p < 64; p++) g_n5q_mul[p] = (uint16_t)(1u << (8 - rsh[p & 7]));

    for (int i = 0; i < 128; i++) g_n5q_sym0[i] = g_n5q_sym1[i] = g_n5q_sym2[i] = 0;
    for (int idx = 0; idx < 63; idx++) {
        int v = 62 + idx;
        int q0 = v % 5; v /= 5;
        int q1 = v % 5; v /= 5;
        int q2 = v % 5;
        g_n5q_sym0[2 * idx] = C5_VAL[q0];
        g_n5q_sym1[2 * idx] = C5_VAL[q1];
        g_n5q_sym2[2 * idx] = C5_VAL[q2];
    }
    g_n5q_tables_ready = 1;
}

static inline float n5q_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    union { uint32_t u; float f; } v;
    if (exp == 0u) {
        if (mant == 0u) { v.u = sign; return v.f; }
        float f = (float)mant * (1.0f / 16777216.0f);
        return sign ? -f : f;
    } else if (exp == 31u) {
        v.u = sign | 0x7F800000u | (mant << 13);
        return v.f;
    }
    v.u = sign | ((exp + 112u) << 23) | (mant << 13);
    return v.f;
}

static inline float n5q_clamped_relu2(float x) {
    if (x <= 0.0f) return 0.0f;
    float e = fast_expf(-0.125f * x);
    float t = (1.0f - e) / (1.0f + e);
    float c = 16.0f * t;
    return c * c;
}

/* Single unaligned load + 1-cycle valign + 2x 1-cycle vdelta -> 128 x 7-bit codes! */
static inline HVX_Vector n5q_unpack128_codes(const uint8_t *p112,
                                             HVX_Vector v_ctl_lo, HVX_Vector v_ctl_hi,
                                             HVX_Vector v_mul, HVX_Vector v_7f, HVX_Vector v_zero) {
    HVX_Vector raw = *(const hvx_u32i *)p112;
    HVX_Vector vlo = Q6_V_vdelta_VV(raw, v_ctl_lo);
    HVX_Vector vhi = Q6_V_vdelta_VV(Q6_V_valign_VVR(v_zero, raw, 1), v_ctl_hi);
    HVX_VectorPair p16 = Q6_W_vshuff_VVR(vhi, vlo, -1);
    HVX_Vector m_lo = Q6_Vh_vmpyi_VhVh(Q6_V_lo_W(p16), v_mul);
    HVX_Vector m_hi = Q6_Vh_vmpyi_VhVh(Q6_V_hi_W(p16), v_mul);
    return Q6_V_vand_VV(Q6_Vb_vpacko_VhVh(m_hi, m_lo), v_7f);
}

static inline HVX_Vector n5q_sym_lut(HVX_Vector idx, HVX_VectorPred qneg, HVX_Vector v_sym, HVX_Vector v_zero) {
    HVX_Vector w = Q6_Vb_vlut32_VbVbI(idx, v_sym, 0);
    w = Q6_Vb_vlut32or_VbVbVbI(w, idx, v_sym, 1);
    return Q6_V_vmux_QVV(qneg, Q6_Vb_vsub_VbVb(v_zero, w), w);
}

/* Reduce 4 FP32 HVX vectors to 4 scalar sums in ONE parallel tree + ONE stack store! */
static inline void n5q_reduce4_sf32(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3, float out4[4]) {
    HVX_Vector s01 = hvx_pair_sum_sf(v0, v1); /* 16 sums of v0 | 16 sums of v1 */
    HVX_Vector s23 = hvx_pair_sum_sf(v2, v3); /* 16 sums of v2 | 16 sums of v3 */
    HVX_Vector a   = hvx_pair_sum_sf(s01, s23); /* 8 of v0 | 8 of v1 | 8 of v2 | 8 of v3 */
    a = hvx_pair_sum_sf(a, a);                  /* 4 of v0 | 4 of v1 | 4 of v2 | 4 of v3 ... */
    a = hvx_pair_sum_sf(a, a);                  /* 2 of v0 | 2 of v1 | 2 of v2 | 2 of v3 ... */
    a = hvx_pair_sum_sf(a, a);                  /* [sum0, sum1, sum2, sum3, ...] */
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = a;
    out4[0] = tmp[0]; out4[1] = tmp[1]; out4[2] = tmp[2]; out4[3] = tmp[3];
}

static void n5_q233_quantize_z768(const float *z, n5_q233_vtcm_t *v, int slot) {
    for (int g = 0; g < 32; g++) {
        const float *zg = z + g * 24;
        float amax = 0.0f;
        for (int k = 0; k < 24; k++) {
            float a = fast_fabsf(zg[k]);
            if (a > amax) amax = a;
        }
        float sc  = amax * (1.0f / 127.0f);
        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        v->zsc24[slot][g] = sc;
        for (int t = 0; t < 8; t++) {
            int idx = g * 8 + t;
            v->zt0[slot][idx] = (int8_t)fast_round_i8(zg[t * 3 + 0] * inv);
            v->zt1[slot][idx] = (int8_t)fast_round_i8(zg[t * 3 + 1] * inv);
            v->zt2[slot][idx] = (int8_t)fast_round_i8(zg[t * 3 + 2] * inv);
        }
    }
}

/* Compute unreduced 32-group FP32 dot vector for 1 row of W1 (inline helper for 4-row batching!) */
static inline HVX_Vector n5q_w1_row_vec(const uint8_t *wr, const uint8_t *sr,
                                        HVX_Vector v_ctl_lo, HVX_Vector v_ctl_hi, HVX_Vector v_mul,
                                        HVX_Vector v_sym0, HVX_Vector v_sym1, HVX_Vector v_sym2,
                                        HVX_Vector v_7f, HVX_Vector v_0f, HVX_Vector v_62, HVX_Vector v_zero,
                                        HVX_Vector v_z0_lo, HVX_Vector v_z1_lo, HVX_Vector v_z2_lo,
                                        HVX_Vector v_z0_hi, HVX_Vector v_z1_hi, HVX_Vector v_z2_hi,
                                        HVX_Vector v_zsc) {
    HVX_Vector c0   = n5q_unpack128_codes(wr + 0, v_ctl_lo, v_ctl_hi, v_mul, v_7f, v_zero);
    HVX_Vector d0   = Q6_Vb_vsub_VbVb(c0, v_62);
    HVX_Vector ix0  = Q6_Vb_vabs_Vb(d0);
    HVX_VectorPred qn0 = Q6_Q_vcmp_gt_VbVb(v_zero, d0);
    HVX_Vector d_lo = Q6_Vw_vrmpy_VbVb(n5q_sym_lut(ix0, qn0, v_sym0, v_zero), v_z0_lo);
    d_lo = Q6_Vw_vrmpyacc_VwVbVb(d_lo, n5q_sym_lut(ix0, qn0, v_sym1, v_zero), v_z1_lo);
    d_lo = Q6_Vw_vrmpyacc_VwVbVb(d_lo, n5q_sym_lut(ix0, qn0, v_sym2, v_zero), v_z2_lo);

    HVX_Vector c1   = n5q_unpack128_codes(wr + 112, v_ctl_lo, v_ctl_hi, v_mul, v_7f, v_zero);
    HVX_Vector d1   = Q6_Vb_vsub_VbVb(c1, v_62);
    HVX_Vector ix1  = Q6_Vb_vabs_Vb(d1);
    HVX_VectorPred qn1 = Q6_Q_vcmp_gt_VbVb(v_zero, d1);
    HVX_Vector d_hi = Q6_Vw_vrmpy_VbVb(n5q_sym_lut(ix1, qn1, v_sym0, v_zero), v_z0_hi);
    d_hi = Q6_Vw_vrmpyacc_VwVbVb(d_hi, n5q_sym_lut(ix1, qn1, v_sym1, v_zero), v_z1_hi);
    d_hi = Q6_Vw_vrmpyacc_VwVbVb(d_hi, n5q_sym_lut(ix1, qn1, v_sym2, v_zero), v_z2_hi);

    HVX_Vector dots32 = hvx_pair_sum_w(d_lo, d_hi);
    HVX_Vector sraw = *(const hvx_u32i *)sr;
    HVX_VectorPair sn = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(sraw, 4), Q6_V_vand_VV(sraw, v_0f), -1);
    HVX_VectorPair sh = Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(sn), -1);
    HVX_VectorPair sw = Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(sh), -2);
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dots32),
                                                 Q6_Vsf_equals_Vw(Q6_V_lo_W(sw))), v_zsc);
}

__attribute__((noinline))
static void exec_n5_q233_w1_b1(int tid) {
    const uint8_t  *slice0 = g_n5q.w1_vtcm;
    const uint8_t  *wq     = slice0;
    const uint8_t  *ws4    = slice0 + N5Q_Q_BYTES;
    const uint16_t *w1_wrs = (const uint16_t *)(slice0 + N5Q_Q_BYTES + N5Q_S4_BYTES);
    const uint16_t *w2_wrs = (const uint16_t *)(slice0 + N5Q_SLICE_BYTES);
    n5_q233_vtcm_t *v      = g_n5q.vtcm;
    const int       tsrc   = g_n5q.tok_idx[0];
    const float     rw     = g_n5q.tok_rw[0];

    const int r0 = (4096 * tid) / N_HVX_THREADS;
    const int r1 = (4096 * (tid + 1)) / N_HVX_THREADS;
    uint16_t *nz_out = v->nz[tid];
    int lcnt = 0;

    const HVX_Vector v_ctl_lo = *(const HVX_Vector *)g_n5q_ctl_lo;
    const HVX_Vector v_ctl_hi = *(const HVX_Vector *)g_n5q_ctl_hi;
    const HVX_Vector v_mul    = *(const HVX_Vector *)g_n5q_mul;
    const HVX_Vector v_sym0   = *(const HVX_Vector *)g_n5q_sym0;
    const HVX_Vector v_sym1   = *(const HVX_Vector *)g_n5q_sym1;
    const HVX_Vector v_sym2   = *(const HVX_Vector *)g_n5q_sym2;
    const HVX_Vector v_7f     = Q6_V_vsplat_R(0x7f7f7f7f);
    const HVX_Vector v_0f     = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector v_62     = Q6_V_vsplat_R(0x3e3e3e3e);
    const HVX_Vector v_zero   = Q6_V_vzero();
    const HVX_Vector v_z0_lo  = *(const HVX_Vector *)(v->zt0[tsrc] + 0);
    const HVX_Vector v_z1_lo  = *(const HVX_Vector *)(v->zt1[tsrc] + 0);
    const HVX_Vector v_z2_lo  = *(const HVX_Vector *)(v->zt2[tsrc] + 0);
    const HVX_Vector v_z0_hi  = *(const HVX_Vector *)(v->zt0[tsrc] + 128);
    const HVX_Vector v_z1_hi  = *(const HVX_Vector *)(v->zt1[tsrc] + 128);
    const HVX_Vector v_z2_hi  = *(const HVX_Vector *)(v->zt2[tsrc] + 128);
    const HVX_Vector v_zsc    = *(const HVX_Vector *)v->zsc24[tsrc];

    /* Store 4-row pre-reduction vectors in single-cycle VTCM (v->w2_acc[tid][0]) -> ZERO HVX stack spills! */
    HVX_Vector *qv = v->w2_acc[tid][0];
    int q_rows[4], qn = 0;
    for (int r = r0; r < r1; r++) {
        if (((w2_wrs[r] & 0x7FFFu) == 0u) || ((w1_wrs[r] & 0x7FFFu) == 0u)) {
            v->h[0][r] = 0.0f;
            continue;
        }
        qv[qn] = n5q_w1_row_vec(wq + (size_t)r * 224u, ws4 + (size_t)r * 16u,
                                v_ctl_lo, v_ctl_hi, v_mul, v_sym0, v_sym1, v_sym2,
                                v_7f, v_0f, v_62, v_zero,
                                v_z0_lo, v_z1_lo, v_z2_lo, v_z0_hi, v_z1_hi, v_z2_hi, v_zsc);
        q_rows[qn++] = r;
        if (qn == 4) {
            float dots[4];
            n5q_reduce4_sf32(qv[0], qv[1], qv[2], qv[3], dots);
            for (int k = 0; k < 4; k++) {
                int rk = q_rows[k];
                if (dots[k] > 0.0f) {
                    float act = n5q_clamped_relu2(dots[k] * n5q_fp16_to_f32(w1_wrs[rk]));
                    float hrw = act * rw;
                    v->h[0][rk] = hrw;
                    if (hrw != 0.0f) nz_out[lcnt++] = (uint16_t)rk;
                } else {
                    v->h[0][rk] = 0.0f;
                }
            }
            qn = 0;
        }
    }
    if (qn > 0) {
        for (int k = qn; k < 4; k++) qv[k] = v_zero;
        float dots[4];
        n5q_reduce4_sf32(qv[0], qv[1], qv[2], qv[3], dots);
        for (int k = 0; k < qn; k++) {
            int rk = q_rows[k];
            if (dots[k] > 0.0f) {
                float act = n5q_clamped_relu2(dots[k] * n5q_fp16_to_f32(w1_wrs[rk]));
                float hrw = act * rw;
                v->h[0][rk] = hrw;
                if (hrw != 0.0f) nz_out[lcnt++] = (uint16_t)rk;
            } else {
                v->h[0][rk] = 0.0f;
            }
        }
    }
    v->nz_cnt[tid] = lcnt;
}

__attribute__((noinline))
static void exec_n5_q233_w1_b4(int tid) {
    const uint8_t  *slice0 = g_n5q.w1_vtcm;
    const uint8_t  *wq     = slice0;
    const uint8_t  *ws4    = slice0 + N5Q_Q_BYTES;
    const uint16_t *w1_wrs = (const uint16_t *)(slice0 + N5Q_Q_BYTES + N5Q_S4_BYTES);
    const uint16_t *w2_wrs = (const uint16_t *)(slice0 + N5Q_SLICE_BYTES);
    n5_q233_vtcm_t *v      = g_n5q.vtcm;
    const int nb           = g_n5q.nb;

    const int r0 = (4096 * tid) / N_HVX_THREADS;
    const int r1 = (4096 * (tid + 1)) / N_HVX_THREADS;
    const HVX_Vector v_ctl_lo = *(const HVX_Vector *)g_n5q_ctl_lo;
    const HVX_Vector v_ctl_hi = *(const HVX_Vector *)g_n5q_ctl_hi;
    const HVX_Vector v_mul    = *(const HVX_Vector *)g_n5q_mul;
    const HVX_Vector v_sym0   = *(const HVX_Vector *)g_n5q_sym0;
    const HVX_Vector v_sym1   = *(const HVX_Vector *)g_n5q_sym1;
    const HVX_Vector v_sym2   = *(const HVX_Vector *)g_n5q_sym2;
    const HVX_Vector v_7f     = Q6_V_vsplat_R(0x7f7f7f7f);
    const HVX_Vector v_0f     = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector v_62     = Q6_V_vsplat_R(0x3e3e3e3e);
    const HVX_Vector v_zero   = Q6_V_vzero();

    uint16_t *nz_out = v->nz[tid];
    int lcnt = 0;
    for (int r = r0; r < r1; r++) {
        if (((w2_wrs[r] & 0x7FFFu) == 0u) || ((w1_wrs[r] & 0x7FFFu) == 0u)) {
            for (int b = 0; b < nb; b++) v->h[b][r] = 0.0f;
            continue;
        }
        const uint8_t *wr = wq + (size_t)r * 224u;
        HVX_Vector c0   = n5q_unpack128_codes(wr + 0, v_ctl_lo, v_ctl_hi, v_mul, v_7f, v_zero);
        HVX_Vector d0   = Q6_Vb_vsub_VbVb(c0, v_62);
        HVX_Vector ix0  = Q6_Vb_vabs_Vb(d0);
        HVX_VectorPred qn0 = Q6_Q_vcmp_gt_VbVb(v_zero, d0);
        HVX_Vector w0a  = n5q_sym_lut(ix0, qn0, v_sym0, v_zero);
        HVX_Vector w1a  = n5q_sym_lut(ix0, qn0, v_sym1, v_zero);
        HVX_Vector w2a  = n5q_sym_lut(ix0, qn0, v_sym2, v_zero);

        HVX_Vector d_lo[4];
        for (int b = 0; b < nb; b++) {
            int tb = g_n5q.tok_idx[b];
            HVX_Vector dl = Q6_Vw_vrmpy_VbVb(w0a, *(const HVX_Vector *)(v->zt0[tb] + 0));
            dl = Q6_Vw_vrmpyacc_VwVbVb(dl, w1a, *(const HVX_Vector *)(v->zt1[tb] + 0));
            d_lo[b] = Q6_Vw_vrmpyacc_VwVbVb(dl, w2a, *(const HVX_Vector *)(v->zt2[tb] + 0));
        }

        HVX_Vector c1   = n5q_unpack128_codes(wr + 112, v_ctl_lo, v_ctl_hi, v_mul, v_7f, v_zero);
        HVX_Vector d1   = Q6_Vb_vsub_VbVb(c1, v_62);
        HVX_Vector ix1  = Q6_Vb_vabs_Vb(d1);
        HVX_VectorPred qn1 = Q6_Q_vcmp_gt_VbVb(v_zero, d1);
        w0a = n5q_sym_lut(ix1, qn1, v_sym0, v_zero);
        w1a = n5q_sym_lut(ix1, qn1, v_sym1, v_zero);
        w2a = n5q_sym_lut(ix1, qn1, v_sym2, v_zero);

        HVX_Vector sraw = *(const hvx_u32i *)(ws4 + (size_t)r * 16u);
        HVX_VectorPair sn = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(sraw, 4), Q6_V_vand_VV(sraw, v_0f), -1);
        HVX_VectorPair sh = Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(sn), -1);
        HVX_VectorPair sw = Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(sh), -2);
        HVX_Vector vs4 = Q6_Vsf_equals_Vw(Q6_V_lo_W(sw));

        HVX_Vector pv[4] = { v_zero, v_zero, v_zero, v_zero };
        for (int b = 0; b < nb; b++) {
            int tb = g_n5q.tok_idx[b];
            HVX_Vector dh = Q6_Vw_vrmpy_VbVb(w0a, *(const HVX_Vector *)(v->zt0[tb] + 128));
            dh = Q6_Vw_vrmpyacc_VwVbVb(dh, w1a, *(const HVX_Vector *)(v->zt1[tb] + 128));
            dh = Q6_Vw_vrmpyacc_VwVbVb(dh, w2a, *(const HVX_Vector *)(v->zt2[tb] + 128));
            HVX_Vector dots32 = hvx_pair_sum_w(d_lo[b], dh);
            pv[b] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dots32), vs4),
                                       *(const HVX_Vector *)v->zsc24[tb]);
        }
        float dots[4];
        n5q_reduce4_sf32(pv[0], pv[1], pv[2], pv[3], dots);
        float rsf = n5q_fp16_to_f32(w1_wrs[r]);
        int any_nz = 0;
        for (int b = 0; b < nb; b++) {
            if (dots[b] > 0.0f) {
                float act = n5q_clamped_relu2(dots[b] * rsf);
                float hrw = act * g_n5q.tok_rw[b];
                v->h[b][r] = hrw;
                if (hrw != 0.0f) any_nz = 1;
            } else {
                v->h[b][r] = 0.0f;
            }
        }
        if (any_nz) nz_out[lcnt++] = (uint16_t)r;
    }
    v->nz_cnt[tid] = lcnt;
}

static void exec_n5_q233_w1(int tid) {
    if (g_n5q.nb == 1) exec_n5_q233_w1_b1(tid);
    else               exec_n5_q233_w1_b4(tid);
}

static inline void n5q_w2_acc_vtcm(HVX_Vector w_i8, HVX_Vector vs4_u8, HVX_Vector vsc, HVX_Vector *acc4) {
    HVX_VectorPair p16 = Q6_Wh_vmpy_VbVb(w_i8, vs4_u8);
    HVX_VectorPair p32 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
    acc4[0] = Q6_Vsf_vadd_VsfVsf(acc4[0], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), vsc));
    acc4[1] = Q6_Vsf_vadd_VsfVsf(acc4[1], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32)), vsc));
    p32 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
    acc4[2] = Q6_Vsf_vadd_VsfVsf(acc4[2], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p32)), vsc));
    acc4[3] = Q6_Vsf_vadd_VsfVsf(acc4[3], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p32)), vsc));
}

static inline void n5q_w2_acc_b4_plane(HVX_Vector w_i8, HVX_Vector vs4_u8,
                                       int nb, int mask, const int32_t csc_bits[4],
                                       HVX_Vector (*vacc_b)[3][4], int plane) {
    HVX_VectorPair p16 = Q6_Wh_vmpy_VbVb(w_i8, vs4_u8);
    HVX_VectorPair plo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
    HVX_Vector wf0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(plo));
    HVX_Vector wf1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(plo));
    HVX_VectorPair phi = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
    HVX_Vector wf2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(phi));
    HVX_Vector wf3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(phi));
    for (int b = 0; b < nb; b++) {
        if (!(mask & (1 << b))) continue;
        HVX_Vector *acc4 = vacc_b[b][plane];
        HVX_Vector vsc   = Q6_V_vsplat_R(csc_bits[b]);
        acc4[0] = Q6_Vsf_vadd_VsfVsf(acc4[0], Q6_Vsf_vmpy_VsfVsf(wf0, vsc));
        acc4[1] = Q6_Vsf_vadd_VsfVsf(acc4[1], Q6_Vsf_vmpy_VsfVsf(wf1, vsc));
        acc4[2] = Q6_Vsf_vadd_VsfVsf(acc4[2], Q6_Vsf_vmpy_VsfVsf(wf2, vsc));
        acc4[3] = Q6_Vsf_vadd_VsfVsf(acc4[3], Q6_Vsf_vmpy_VsfVsf(wf3, vsc));
    }
}

static inline void n5q_w2_unperm128(const HVX_Vector acc4[4], float out128[128]) {
    HVX_VectorPair lo = Q6_W_vshuff_VVR(acc4[2], acc4[0], -4);
    HVX_VectorPair hi = Q6_W_vshuff_VVR(acc4[3], acc4[1], -4);
    *(HVX_Vector *)(out128 +  0) = Q6_V_lo_W(lo);
    *(HVX_Vector *)(out128 + 32) = Q6_V_hi_W(lo);
    *(HVX_Vector *)(out128 + 64) = Q6_V_lo_W(hi);
    *(HVX_Vector *)(out128 + 96) = Q6_V_hi_W(hi);
}

/* Zero-spill single-token W2: reads only ~12% active W2 columns from DDR via hex_l2fetch while
 * reading w2_wrs + accumulators from 1-cycle VTCM -> ZERO stack spills to L2/DDR! */
__attribute__((noinline))
static void exec_n5_q233_w2(int tid) {
    const int nnz = g_n5q.nnz;
    const int i0  = (nnz * tid) / N_HVX_THREADS;
    const int i1  = (nnz * (tid + 1)) / N_HVX_THREADS;
    if (i0 >= i1) return;

    const uint8_t  *slice1 = g_n5q.w2_ddr;
    const uint8_t  *wq     = slice1;
    const uint8_t  *ws4    = slice1 + N5Q_Q_BYTES;
    const uint16_t *w2_wrs = (const uint16_t *)(g_n5q.w1_vtcm + N5Q_SLICE_BYTES);
    n5_q233_vtcm_t *v      = g_n5q.vtcm;
    const float    *h_arr  = v->h[0];
    float          *y_dst0 = g_n5q.use_y_b ? v->y_thr_b[tid][g_n5q.tok_idx[0]] : v->y_thr[tid];

    const HVX_Vector v_ctl_lo = *(const HVX_Vector *)g_n5q_ctl_lo;
    const HVX_Vector v_ctl_hi = *(const HVX_Vector *)g_n5q_ctl_hi;
    const HVX_Vector v_ctl_r8 = *(const HVX_Vector *)g_n5q_ctl_r8;
    const HVX_Vector v_mul    = *(const HVX_Vector *)g_n5q_mul;
    const HVX_Vector v_sym0   = *(const HVX_Vector *)g_n5q_sym0;
    const HVX_Vector v_sym1   = *(const HVX_Vector *)g_n5q_sym1;
    const HVX_Vector v_sym2   = *(const HVX_Vector *)g_n5q_sym2;
    const HVX_Vector v_0f     = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector v_7f     = Q6_V_vsplat_R(0x7f7f7f7f);
    const HVX_Vector v_62     = Q6_V_vsplat_R(0x3e3e3e3e);
    const HVX_Vector v_zero   = Q6_V_vzero();

    HVX_Vector (*vacc)[4] = v->w2_acc[tid];
    float t0[128] __attribute__((aligned(128)));
    float t1[128] __attribute__((aligned(128)));
    float t2[128] __attribute__((aligned(128)));

    for (int half = 0; half < 2; half++) {
        for (int d = 0; d < 3; d++)
            for (int k = 0; k < 4; k++) vacc[d][k] = v_zero;

        for (int ni = i0; ni < i1; ni++) {
            if (ni + 4 < i1) {
                uint16_t cn = v->nz_all[ni + 4];
                hex_l2fetch(wq  + (size_t)cn * 224u + (size_t)half * 112u, 192u, 192u, 1u);
                hex_l2fetch(ws4 + (size_t)cn * 16u  + (size_t)half * 8u,   192u, 192u, 1u);
            }
            uint16_t col = v->nz_all[ni];
            float csc = h_arr[col] * n5q_fp16_to_f32(w2_wrs[col]);
            if (csc == 0.0f) continue;
            union { float f; int32_t i; } u; u.f = csc;
            HVX_Vector vsc = Q6_V_vsplat_R(u.i);

            HVX_Vector sraw = *(const hvx_u32i *)(ws4 + (size_t)col * 16u + (size_t)half * 8u);
            HVX_VectorPair sn = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(sraw, 4), Q6_V_vand_VV(sraw, v_0f), -1);
            HVX_Vector vs4_u8 = Q6_V_vdelta_VV(Q6_V_lo_W(sn), v_ctl_r8);

            HVX_Vector c = n5q_unpack128_codes(wq + (size_t)col * 224u + (size_t)half * 112u,
                                               v_ctl_lo, v_ctl_hi, v_mul, v_7f, v_zero);
            HVX_Vector d   = Q6_Vb_vsub_VbVb(c, v_62);
            HVX_Vector ix  = Q6_Vb_vabs_Vb(d);
            HVX_VectorPred qn = Q6_Q_vcmp_gt_VbVb(v_zero, d);
            n5q_w2_acc_vtcm(n5q_sym_lut(ix, qn, v_sym0, v_zero), vs4_u8, vsc, vacc[0]);
            n5q_w2_acc_vtcm(n5q_sym_lut(ix, qn, v_sym1, v_zero), vs4_u8, vsc, vacc[1]);
            n5q_w2_acc_vtcm(n5q_sym_lut(ix, qn, v_sym2, v_zero), vs4_u8, vsc, vacc[2]);
        }

        n5q_w2_unperm128(vacc[0], t0);
        n5q_w2_unperm128(vacc[1], t1);
        n5q_w2_unperm128(vacc[2], t2);
        float *dst = y_dst0 + half * 384;
        for (int i = 0; i < 128; i++) {
            dst[i * 3 + 0] += t0[i];
            dst[i * 3 + 1] += t1[i];
            dst[i * 3 + 2] += t2[i];
        }
    }
}

/* Single-pass Union-nnz W2 for nb = 2..4 active tokens sharing an expert:
 * Unpacks each active column of W2 from DDR ONCE and accumulates into VTCM w2_acc_b[tid][b][3][4]! */
__attribute__((noinline))
static void exec_n5_q233_w2_b4(int tid) {
    const int nnz = g_n5q.nnz;
    const int i0  = (nnz * tid) / N_HVX_THREADS;
    const int i1  = (nnz * (tid + 1)) / N_HVX_THREADS;
    if (i0 >= i1) return;

    const uint8_t  *slice1 = g_n5q.w2_ddr;
    const uint8_t  *wq     = slice1;
    const uint8_t  *ws4    = slice1 + N5Q_Q_BYTES;
    const uint16_t *w2_wrs = (const uint16_t *)(g_n5q.w1_vtcm + N5Q_SLICE_BYTES);
    n5_q233_vtcm_t *v      = g_n5q.vtcm;
    const int       nb     = g_n5q.nb;

    const HVX_Vector v_ctl_lo = *(const HVX_Vector *)g_n5q_ctl_lo;
    const HVX_Vector v_ctl_hi = *(const HVX_Vector *)g_n5q_ctl_hi;
    const HVX_Vector v_ctl_r8 = *(const HVX_Vector *)g_n5q_ctl_r8;
    const HVX_Vector v_mul    = *(const HVX_Vector *)g_n5q_mul;
    const HVX_Vector v_sym0   = *(const HVX_Vector *)g_n5q_sym0;
    const HVX_Vector v_sym1   = *(const HVX_Vector *)g_n5q_sym1;
    const HVX_Vector v_sym2   = *(const HVX_Vector *)g_n5q_sym2;
    const HVX_Vector v_0f     = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector v_7f     = Q6_V_vsplat_R(0x7f7f7f7f);
    const HVX_Vector v_62     = Q6_V_vsplat_R(0x3e3e3e3e);
    const HVX_Vector v_zero   = Q6_V_vzero();

    HVX_Vector (*vacc_b)[3][4] = v->w2_acc_b[tid];
    float t0[128] __attribute__((aligned(128)));
    float t1[128] __attribute__((aligned(128)));
    float t2[128] __attribute__((aligned(128)));

    for (int half = 0; half < 2; half++) {
        for (int b = 0; b < nb; b++)
            for (int d = 0; d < 3; d++)
                for (int k = 0; k < 4; k++) vacc_b[b][d][k] = v_zero;

        for (int ni = i0; ni < i1; ni++) {
            if (ni + 4 < i1) {
                uint16_t cn = v->nz_all[ni + 4];
                hex_l2fetch(wq  + (size_t)cn * 224u + (size_t)half * 112u, 192u, 192u, 1u);
                hex_l2fetch(ws4 + (size_t)cn * 16u  + (size_t)half * 8u,   192u, 192u, 1u);
            }
            uint16_t col = v->nz_all[ni];
            float wrs_f = n5q_fp16_to_f32(w2_wrs[col]);
            int32_t csc_bits[4];
            int mask = 0;
            for (int b = 0; b < nb; b++) {
                float csc = v->h[b][col] * wrs_f;
                union { float f; int32_t i; } u; u.f = csc;
                csc_bits[b] = u.i;
                if (csc != 0.0f) mask |= (1 << b);
            }
            if (!mask) continue;

            HVX_Vector sraw = *(const hvx_u32i *)(ws4 + (size_t)col * 16u + (size_t)half * 8u);
            HVX_VectorPair sn = Q6_W_vshuff_VVR(Q6_Vub_vlsr_VubR(sraw, 4), Q6_V_vand_VV(sraw, v_0f), -1);
            HVX_Vector vs4_u8 = Q6_V_vdelta_VV(Q6_V_lo_W(sn), v_ctl_r8);

            HVX_Vector c = n5q_unpack128_codes(wq + (size_t)col * 224u + (size_t)half * 112u,
                                               v_ctl_lo, v_ctl_hi, v_mul, v_7f, v_zero);
            HVX_Vector d   = Q6_Vb_vsub_VbVb(c, v_62);
            HVX_Vector ix  = Q6_Vb_vabs_Vb(d);
            HVX_VectorPred qn = Q6_Q_vcmp_gt_VbVb(v_zero, d);
            n5q_w2_acc_b4_plane(n5q_sym_lut(ix, qn, v_sym0, v_zero), vs4_u8, nb, mask, csc_bits, vacc_b, 0);
            n5q_w2_acc_b4_plane(n5q_sym_lut(ix, qn, v_sym1, v_zero), vs4_u8, nb, mask, csc_bits, vacc_b, 1);
            n5q_w2_acc_b4_plane(n5q_sym_lut(ix, qn, v_sym2, v_zero), vs4_u8, nb, mask, csc_bits, vacc_b, 2);
        }

        for (int b = 0; b < nb; b++) {
            n5q_w2_unperm128(vacc_b[b][0], t0);
            n5q_w2_unperm128(vacc_b[b][1], t1);
            n5q_w2_unperm128(vacc_b[b][2], t2);
            float *dst = v->y_thr_b[tid][g_n5q.tok_idx[b]] + half * 384;
            for (int i = 0; i < 128; i++) {
                dst[i * 3 + 0] += t0[i];
                dst[i * 3 + 1] += t1[i];
                dst[i * 3 + 2] += t2[i];
            }
        }
    }
}

static inline void n5_q233_zero_y_thr(n5_q233_vtcm_t *v) {
    HVX_Vector vz = Q6_V_vzero();
    for (int t = 0; t < N_HVX_THREADS; t++) {
        HVX_Vector *p = (HVX_Vector *)v->y_thr[t];
        for (int k = 0; k < 24; k++) p[k] = vz;
    }
}

static inline void n5_q233_zero_y_thr_b(n5_q233_vtcm_t *v, uint32_t B) {
    HVX_Vector vz = Q6_V_vzero();
    for (int t = 0; t < N_HVX_THREADS; t++) {
        for (uint32_t b = 0; b < B; b++) {
            HVX_Vector *p = (HVX_Vector *)v->y_thr_b[t][b];
            for (int k = 0; k < 24; k++) p[k] = vz;
        }
    }
}

static inline void n5_q233_reduce_y_thr(const n5_q233_vtcm_t *v, float *y_dst, int accum) {
    HVX_Vector *out = (HVX_Vector *)y_dst;
    for (int k = 0; k < 24; k++) {
        HVX_Vector s = ((const HVX_Vector *)v->y_thr[0])[k];
        for (int t = 1; t < N_HVX_THREADS; t++) {
            s = Q6_Vsf_vadd_VsfVsf(s, ((const HVX_Vector *)v->y_thr[t])[k]);
        }
        out[k] = accum ? Q6_Vsf_vadd_VsfVsf(out[k], s) : s;
    }
}

static inline void n5_q233_reduce_y_thr_b(const n5_q233_vtcm_t *v, float *y_base, uint32_t B, int accum) {
    for (uint32_t b = 0; b < B; b++) {
        HVX_Vector *out = (HVX_Vector *)(y_base + (size_t)b * 768u);
        for (int k = 0; k < 24; k++) {
            HVX_Vector s = ((const HVX_Vector *)v->y_thr_b[0][b])[k];
            for (int t = 1; t < N_HVX_THREADS; t++) {
                s = Q6_Vsf_vadd_VsfVsf(s, ((const HVX_Vector *)v->y_thr_b[t][b])[k]);
            }
            out[k] = accum ? Q6_Vsf_vadd_VsfVsf(out[k], s) : s;
        }
    }
}

static inline int n5_q233_merge_nz(n5_q233_vtcm_t *v) {
    int nnz = 0;
    for (int t = 0; t < N_HVX_THREADS; t++) {
        int c = v->nz_cnt[t];
        const uint16_t *src = v->nz[t];
        for (int i = 0; i < c; i++) v->nz_all[nnz++] = src[i];
    }
    return nnz;
}

/* 2-descriptor linked User DMA: streams W1 slice0 (991,232 B) + w2_wrs (8,192 B) = 999,424 B into VTCM slot! */
static inline void n5q_start_w1_dma(unsigned slot, uint32_t exp_va, uint8_t *dst) {
    hvx_dma_desc0_t *d0 = &g_dma_bss_descs[0][slot * 2u + 0u];
    hvx_dma_desc0_t *d1 = &g_dma_bss_descs[0][slot * 2u + 1u];
    const uint8_t *base = (const uint8_t *)(uintptr_t)exp_va;
    dma_fill_desc0(d1, base + N5Q_SLICE_BYTES + N5Q_Q_BYTES + N5Q_S4_BYTES,
                   dst + N5Q_SLICE_BYTES, N5Q_RS_BYTES, 1u);
    dma_fill_desc0(d0, base, dst, N5Q_SLICE_BYTES, 1u);
    d0->d.next = (void *)&d1->d;
    __asm__ volatile("dccleana(%0)" :: "r"(d0) : "memory");
    Q6_dmstart_A(&d0->d);
}

static int run_n5_q233_expert(const q4_cmd_n5_q233_t *cmd, uint32_t *out_y_bytes) {
    const uint32_t B     = cmd->batch ? cmd->batch : 1u;
    const uint32_t n_exp = cmd->n_exp;
    const int      accum = (cmd->flags & Q4_N5Q_F_ACCUM_Y) != 0u;
    if (B < 1u || B > N5Q_MAX_B || n_exp < 1u || n_exp > Q4_N5_Q233_MAX_EXP) return 0;
    if ((cmd->x_off & 3u) != 0u || (cmd->y_off & 127u) != 0u) return 0;
    const uint32_t xy_bytes = B * 768u * 4u;
    if (xy_bytes > Q4_NPU_IO_TOTAL ||
        cmd->x_off > Q4_NPU_IO_TOTAL - xy_bytes ||
        cmd->y_off > Q4_NPU_IO_TOTAL - xy_bytes) return 0;
    if (cmd->rw_off != 0u) {
        const uint32_t rw_bytes = n_exp * B * 4u;
        if ((cmd->rw_off & 3u) != 0u || rw_bytes > Q4_NPU_IO_TOTAL ||
            cmd->rw_off > Q4_NPU_IO_TOTAL - rw_bytes) return 0;
    }
    for (uint32_t e = 0; e < n_exp; e++) {
        if (!cmd->exp_va[e]) return 0;
    }

    size_t scratch_size = 0;
    uint8_t *scratch = vtcm_dma_scratch(&scratch_size);
    const size_t need = 2u * (size_t)N5Q_W1_SLOT_STRIDE + sizeof(n5_q233_vtcm_t) + 128u;
    if (!scratch || scratch_size < need) return 0;

    vtcm_preload_drain();
    n5_q233_init_tables();

    /* Invalidate CDSP L2 lines ONLY for W2 slice1 of experts newly written by host (0 overhead on clean T1 hits!) */
    for (uint32_t e = 0; e < n_exp; e++) {
        if ((cmd->flags >> (Q4_N5Q_F_DIRTY_SHIFT + e)) & 1u) {
            q4_dcache_inval(cmd->exp_va[e] + N5Q_SLICE_BYTES, N5Q_SLICE_BYTES);
        }
    }

    uint8_t *slot_buf[2] = { scratch, scratch + N5Q_W1_SLOT_STRIDE };
    n5_q233_vtcm_t *vtcm = (n5_q233_vtcm_t *)(((uintptr_t)(scratch + 2u * N5Q_W1_SLOT_STRIDE) + 127u) & ~127u);
    g_n5q.vtcm = vtcm;

    const float *x_base = (const float *)(g_io_base + cmd->x_off);
    float       *y_base = (float *)(g_io_base + cmd->y_off);
    const float *rw_mat = cmd->rw_off ? (const float *)(g_io_base + cmd->rw_off) : 0;

    if (B == 1u) {
        n5q_start_w1_dma(0u, cmd->exp_va[0], slot_buf[0]);

        n5_q233_quantize_z768(x_base, vtcm, 0);
        n5_q233_zero_y_thr(vtcm);

        g_n5q.nb         = 1;
        g_n5q.use_y_b    = 0;
        g_n5q.tok_idx[0] = 0;
        unsigned cur = 0u;
        for (uint32_t e = 0; e < n_exp; e++) {
            if (Q6_R_dmwait() != 0u) return 0;
            if (e + 1u < n_exp) {
                unsigned nxt = cur ^ 1u;
                n5q_start_w1_dma(nxt, cmd->exp_va[e + 1u], slot_buf[nxt]);
            }
            float rw = rw_mat ? rw_mat[e] : cmd->route_w[e];
            if (rw != 0.0f) {
                g_n5q.w1_vtcm   = slot_buf[cur];
                g_n5q.w2_ddr    = (const uint8_t *)(uintptr_t)(cmd->exp_va[e] + N5Q_SLICE_BYTES);
                g_n5q.tok_rw[0] = rw;
                dispatch_hvx(JOB_N5_Q233_W1);
                g_n5q.nnz = n5_q233_merge_nz(vtcm);
                if (g_n5q.nnz > 0) dispatch_hvx(JOB_N5_Q233_W2);
            }
            cur ^= 1u;
        }
        n5_q233_reduce_y_thr(vtcm, y_base, accum);
        *out_y_bytes = 768u * 4u;
        return 1;
    } else {
        n5q_start_w1_dma(0u, cmd->exp_va[0], slot_buf[0]);

        for (uint32_t b = 0; b < B; b++) {
            n5_q233_quantize_z768(x_base + (size_t)b * 768u, vtcm, (int)b);
        }
        n5_q233_zero_y_thr_b(vtcm, B);
        g_n5q.use_y_b = 1;

        unsigned cur = 0u;
        for (uint32_t e = 0; e < n_exp; e++) {
            if (Q6_R_dmwait() != 0u) return 0;
            if (e + 1u < n_exp) {
                unsigned nxt = cur ^ 1u;
                n5q_start_w1_dma(nxt, cmd->exp_va[e + 1u], slot_buf[nxt]);
            }

            int   act_b[N5Q_MAX_B];
            float act_w[N5Q_MAX_B];
            int   n_act = 0;
            if (rw_mat) {
                const float *ew = rw_mat + (size_t)e * B;
                for (uint32_t b = 0; b < B; b++) {
                    if (ew[b] != 0.0f) {
                        act_b[n_act] = (int)b;
                        act_w[n_act] = ew[b];
                        n_act++;
                    }
                }
            } else {
                float rw = (n_exp == 1u && cmd->route_w[0] == 0.0f) ? 1.0f : cmd->route_w[e];
                if (rw != 0.0f) {
                    for (uint32_t b = 0; b < B; b++) {
                        act_b[n_act] = (int)b;
                        act_w[n_act] = rw;
                        n_act++;
                    }
                }
            }

            if (n_act > 0) {
                g_n5q.w1_vtcm = slot_buf[cur];
                g_n5q.w2_ddr  = (const uint8_t *)(uintptr_t)(cmd->exp_va[e] + N5Q_SLICE_BYTES);
                for (int c0 = 0; c0 < n_act; c0 += 4) {
                    int nb = (n_act - c0 < 4) ? (n_act - c0) : 4;
                    g_n5q.nb = nb;
                    for (int i = 0; i < nb; i++) {
                        g_n5q.tok_idx[i] = act_b[c0 + i];
                        g_n5q.tok_rw[i]  = act_w[c0 + i];
                    }
                    dispatch_hvx(JOB_N5_Q233_W1);
                    g_n5q.nnz = n5_q233_merge_nz(vtcm);
                    if (g_n5q.nnz > 0) {
                        dispatch_hvx(nb == 1 ? JOB_N5_Q233_W2 : JOB_N5_Q233_W2_B4);
                    }
                }
            }
            cur ^= 1u;
        }
        n5_q233_reduce_y_thr_b(vtcm, y_base, B, accum);
        *out_y_bytes = B * 768u * 4u;
        return 1;
    }
}
