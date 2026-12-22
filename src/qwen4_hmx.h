/* Generalized v75 prefill balanced-base-7 FP16 HMX kernel. Included by qwen4_skel.c.
 * Multiply W[32,64] by X[64,32] transposed relative to the host view.
 * Every plane is integral and bounded by 64*8*3 = 1536, including partial
 * sums. The original g64 scaling and exact HVX FP32 reduction tree stay on HVX.
 * Supports K in {256, 512, 2048, 4096, 8192}, M % 32 == 0, B in q4_hmx_batch(B), covering:
 *   - Q4_OP_Q4_GEMM_LARGE:     la_qkv (2048->8192), fa_q (2048->8192), la_z (2048->4096),
 *                              la_out (4096->2048), fa_o (4096->2048)
 *   - Q4_OP_MOE_Q4_MACRO:      gate+up (2048->512 x 2, single X-pack) + down (512->2048)
 *   - Q4_OP_HC_COLLAPSE_LARGE: hc_down (8192->256, 1-bt x[128] reuse) + fused hc_up (256->8192) */
enum {
    HMX_BB7_WORKERS = (N_HVX_THREADS > 4) ? 3 : (N_HVX_THREADS - 1),
    HMX_BB7_SLOTS   = 2 * HMX_BB7_WORKERS,
    HMX_WORKERS     = (N_HVX_THREADS - 1),
    HMX_SLOTS       = 2 * HMX_WORKERS,
    HMX_MAX_G       = 72
};
typedef struct {
    uint16_t w[32][2048];
    uint16_t y[2][32][3][1024];
} hmx_slot_t;

typedef struct {
    hmx_slot_t slot[HMX_BB7_SLOTS];
    uint16_t x[2][HMX_MAX_G][3][2048];
    uint16_t bias[128];
    int32_t correction[2][HMX_MAX_G][32];
    float scale[2][HMX_MAX_G][32], sum[2][HMX_MAX_G][32];
    HVX_Vector terms[HMX_BB7_WORKERS][2][32][32];
    HVX_Vector hc_acc[HMX_BB7_WORKERS][2][32];
    uint16_t digits[256][3];
} hmx_scratch_t;

typedef struct {
    const uint8_t  *w_base;
    const uint16_t *s_base;
    const uint16_t *z_base;
    float          *y_base;
    const float    *hc_hn;    /* non-NULL when hc_fuse == 1 */
    int K, M, B;              /* B for this pass (<=32 when K==8192, else <=64) */
    int b_off;                /* starting token offset in g_sc / y_base */
    int x_stride_g;           /* 64 (for K<=4096, 2 bt) or 128 (for K==8192, 1 bt) */
    int ntiles;               /* M / 32 (or 64 d_tiles when hc_fuse == 1) */
    int ng_tot;               /* K / 64 (4, 8, 32, 64, or 128) */
    int ng_c;                 /* groups per HMX chunk: 4, 8, or 32 */
    int nchunks;              /* 1, 2, or 4 (or 4 streams when hc_fuse == 1) */
    int row_vecs;             /* K / 256 (1, 2, 8, 16, or 32) */
    int nvecs_c;              /* ng_c / 4 (1, 2, or 8) */
    int hc_fuse;              /* 1 = fused hc_up (256->8192) + sigmoid*Hn collapse -> Y[B][2048] */
} hmx_job_t;

static hmx_scratch_t *g_hmx;
static hmx_job_t g_hmx_job;
static uint32_t g_hmx_mode, g_hmx_io_size;
static atomic_uint hmx_ready[HMX_SLOTS], hmx_done[HMX_SLOTS];
static unsigned hmx_bad[HMX_BB7_WORKERS];

static inline uint16_t *hmx_x_ptr(int bt, int g, int p) {
    return g_hmx->x[0][0][0] + (((size_t)bt * (size_t)g_hmx_job.x_stride_g + (size_t)g) * 3u + (size_t)p) * 2048u;
}
static inline int32_t *hmx_corr_ptr(int bt, int g) {
    return g_hmx->correction[0][0] + ((size_t)bt * (size_t)g_hmx_job.x_stride_g + (size_t)g) * 32u;
}
static inline float *hmx_scale_ptr(int bt, int g) {
    return g_hmx->scale[0][0] + ((size_t)bt * (size_t)g_hmx_job.x_stride_g + (size_t)g) * 32u;
}
static inline float *hmx_sum_ptr(int bt, int g) {
    return g_hmx->sum[0][0] + ((size_t)bt * (size_t)g_hmx_job.x_stride_g + (size_t)g) * 32u;
}

static int hmx_power(int up) {
    HAP_power_request_t p = {0};
    p.type = HAP_power_set_HMX_v2;
    p.hmx_v2.set_power = 1;
    p.hmx_v2.power_up = p.hmx_v2.set_clock = up;
    p.hmx_v2.min_corner = p.hmx_v2.target_corner = p.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_TUR;
    p.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
    return HAP_power_set(&g_pwr_ctx, &p);
}

static void hmx_shutdown(void) {
    if (g_hmx_mode) hmx_power(0);
    g_hmx_mode = 0;
    g_hmx = 0;
}

static void hmx_request(void *attr, uint32_t mode) {
    if ((mode == Q4_HMX_RUN || mode == Q4_HMX_CHECK || mode == Q4_HMX_FP16) && HAP_power_set &&
        compute_resource_attr_set_hmx_param && compute_resource_hmx_lock &&
        compute_resource_hmx_unlock && qurt_sysclock_get_hw_ticks && !hmx_power(1)) {
        g_hmx_mode = mode;
        if (compute_resource_attr_set_hmx_param(attr, 1)) hmx_shutdown();
    }
}

static void hmx_init(uint32_t io_size) {
    if (!g_hmx_mode) return;
    uintptr_t start = ((uintptr_t)(g_sc+1) + 4095u) & ~4095u;
    if (!g_vtcm_rctx || start - (uintptr_t)g_sc + sizeof(*g_hmx) > g_vtcm_sz) {
        hmx_shutdown();
        return;
    }
    g_hmx = (hmx_scratch_t *)start;
    g_hmx_io_size = io_size;
    for (int i = 0; i < 128; i++) g_hmx->bias[i] = (i < 64 && !(i & 1)) ? 0x3c00 : 0;
    static const uint16_t half[7] = {0xc200,0xc000,0xbc00,0,0x3c00,0x4000,0x4200};
    for (int i = -128; i < 128; i++) {
        int q = i;
        for (int p = 0; p < 3; p++) {
            int d = q % 7;
            if (d < -3) d += 7;
            if (d > 3) d -= 7;
            g_hmx->digits[i+128][p] = half[d+3];
            q = (q-d)/7;
        }
    }
}

static inline void hmx_copy32(void *dst, const void *src) {
    uint64_t *d = (uint64_t *)dst;
    const uint64_t *s = (const uint64_t *)src;
    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
}

static inline void hmx_zero32(void *dst) {
    uint64_t *d = (uint64_t *)dst;
    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
}

static inline void hmx_transpose_16x32_to_x(HVX_Vector *f, HVX_Vector *tmp, HVX_Vector *dst) {
    /* Input f[m][0..15]=(t=m, r=0..15), f[m][16..31]=(t=m+16, r=0..15) as 32-bit fp16-pairs.
     * 4 stages of vshuff(-4) + 1 stage of vshuff(-64) -> dst[r][t] = (t, r) for r=0..15, t=0..31. */
    HVX_Vector *in = f, *out = tmp;
    for (int p = 0; p < 4; p++) {
        for (int j = 0; j < 8; j++) {
            HVX_VectorPair v = Q6_W_vshuff_VVR(in[j + 8], in[j], -4);
            out[2 * j]     = Q6_V_lo_W(v);
            out[2 * j + 1] = Q6_V_hi_W(v);
        }
        HVX_Vector *sw = in; in = out; out = sw;
    }
    for (int j = 0; j < 8; j++) {
        HVX_VectorPair v = Q6_W_vshuff_VVR(in[j + 8], in[j], -64);
        dst[2 * j]     = Q6_V_lo_W(v);
        dst[2 * j + 1] = Q6_V_hi_W(v);
    }
}

/* Pure-HVX 128B balanced-base-7 X-packer (0 scalar loops, 0 table lookups, 100% VTCM-resident):
 * For every int8 x in [-128..127]: q0 = round(x * 4681 / 32768), d0 = x - 7*q0,
 * q1 = round(q0 * 4681 / 32768), d1 = q0 - 7*q1, d2 = q1 -> exact bit-for-bit balanced base-7! */
static void hmx_pack_x(int tid) {
    const int B = g_hmx_job.B;
    const int b_off = g_hmx_job.b_off;
    const int ng_tot = g_hmx_job.ng_tot;
    const HVX_Vector inv7  = Q6_V_vsplat_R(0x12491249); /* 4681 = round(32768 / 7) */
    const HVX_Vector sev   = Q6_V_vsplat_R(0x00070007);
    const HVX_Vector vones = Q6_V_vsplat_R(0x01010101);
    /* Reuse idle VTCM slot[tid].w (128 KB) as single-cycle per-thread pack scratch (10 KB used). */
    HVX_Vector *raw_ev = (HVX_Vector *)g_hmx->slot[tid].w;
    HVX_Vector *raw_od = raw_ev + 8;
    HVX_Vector *f0     = raw_od + 8;
    HVX_Vector *f1     = f0 + 16;
    HVX_Vector *f2     = f1 + 16;
    HVX_Vector *tmp    = f2 + 16;

    for (int g = tid; g < ng_tot; g += N_HVX_THREADS) {
        const int g32 = g * 32;
        for (int bt = 0; bt * 32 < B; bt++) {
            const int b0 = bt * 32;
            uint8_t *ev_b = (uint8_t *)raw_ev;
            uint8_t *od_b = (uint8_t *)raw_od;
            for (int k = 0; k < 8; k++) {
                const int ts[4] = { 2 * k, 2 * k + 16, 2 * k + 1, 2 * k + 17 };
                for (int q = 0; q < 4; q++) {
                    int b = b0 + ts[q];
                    uint8_t *de = ev_b + k * 128 + q * 32;
                    uint8_t *do_ = od_b + k * 128 + q * 32;
                    if (b < B) {
                        hmx_copy32(de,  g_sc->xev_l[b_off + b] + g32);
                        hmx_copy32(do_, g_sc->xod_l[b_off + b] + g32);
                    } else {
                        hmx_zero32(de);
                        hmx_zero32(do_);
                    }
                }
            }

            /* Vectorized correction[bt][g][0..31] = 8 * sum_j(xev[b][j] + xod[b][j]) in 12 HVX ops */
            HVX_Vector s[8];
            for (int k = 0; k < 8; k++) {
                s[k] = Q6_Vw_vadd_VwVw(Q6_Vw_vrmpy_VubVb(vones, raw_ev[k]),
                                       Q6_Vw_vrmpy_VubVb(vones, raw_od[k]));
            }
            HVX_Vector t0 = hvx_pair_sum_w(s[0], s[1]), t1 = hvx_pair_sum_w(s[2], s[3]);
            HVX_Vector t2 = hvx_pair_sum_w(s[4], s[5]), t3 = hvx_pair_sum_w(s[6], s[7]);
            HVX_Vector vsum = hvx_pair_sum_w(hvx_pair_sum_w(t0, t1), hvx_pair_sum_w(t2, t3));
            HVX_VectorPair dl = Q6_W_vdeal_VVR(vsum, vsum, -4);
            HVX_Vector ord = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(dl), Q6_V_lo_W(dl), -64));
            *(HVX_Vector *)hmx_corr_ptr(bt, g) = Q6_Vw_vasl_VwR(ord, 3);

            float *sc_dst = hmx_scale_ptr(bt, g);
            float *sm_dst = hmx_sum_ptr(bt, g);
            for (int t = 0; t < 32; t++) {
                int b = b0 + t;
                sc_dst[t] = (b < B) ? g_sc->xsc_l[b_off + b][g] : 0.0f;
                sm_dst[t] = (b < B) ? g_sc->xsx_l[b_off + b][g] : 0.0f;
            }

            for (int h = 0; h < 2; h++) {
                const HVX_Vector *raw = h ? raw_od : raw_ev;
                for (int k = 0; k < 8; k++) {
                    HVX_VectorPair up = Q6_Wh_vunpack_Vb(raw[k]);
                    HVX_Vector xlo = Q6_V_lo_W(up), xhi = Q6_V_hi_W(up);

                    HVX_Vector q0a = Q6_Vh_vmpy_VhVh_s1_rnd_sat(xlo, inv7);
                    HVX_Vector d0a = Q6_Vh_vsub_VhVh(xlo, Q6_Vh_vmpyi_VhVh(q0a, sev));
                    HVX_Vector q1a = Q6_Vh_vmpy_VhVh_s1_rnd_sat(q0a, inv7);
                    HVX_Vector d1a = Q6_Vh_vsub_VhVh(q0a, Q6_Vh_vmpyi_VhVh(q1a, sev));
                    f0[2 * k] = Q6_Vhf_vcvt_Vh(d0a);
                    f1[2 * k] = Q6_Vhf_vcvt_Vh(d1a);
                    f2[2 * k] = Q6_Vhf_vcvt_Vh(q1a);

                    HVX_Vector q0b = Q6_Vh_vmpy_VhVh_s1_rnd_sat(xhi, inv7);
                    HVX_Vector d0b = Q6_Vh_vsub_VhVh(xhi, Q6_Vh_vmpyi_VhVh(q0b, sev));
                    HVX_Vector q1b = Q6_Vh_vmpy_VhVh_s1_rnd_sat(q0b, inv7);
                    HVX_Vector d1b = Q6_Vh_vsub_VhVh(q0b, Q6_Vh_vmpyi_VhVh(q1b, sev));
                    f0[2 * k + 1] = Q6_Vhf_vcvt_Vh(d0b);
                    f1[2 * k + 1] = Q6_Vhf_vcvt_Vh(d1b);
                    f2[2 * k + 1] = Q6_Vhf_vcvt_Vh(q1b);
                }
                hmx_transpose_16x32_to_x(f0, tmp, (HVX_Vector *)(hmx_x_ptr(bt, g, 0) + 1024 * h));
                hmx_transpose_16x32_to_x(f1, tmp, (HVX_Vector *)(hmx_x_ptr(bt, g, 1) + 1024 * h));
                hmx_transpose_16x32_to_x(f2, tmp, (HVX_Vector *)(hmx_x_ptr(bt, g, 2) + 1024 * h));
            }
        }
    }
}

static inline void hmx_store_w(uint16_t *dst, HVX_Vector v) {
    HVX_Vector center = Q6_V_vsplat_R(0x00080008);
    HVX_Vector lo = Q6_V_vand_VV(v, Q6_V_vsplat_R(0x000f000f));
    HVX_Vector hi = Q6_Vuh_vlsr_VuhR(v, 4);
    *(HVX_Vector *)dst = Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(lo, center));
    *(HVX_Vector *)(dst+1024) = Q6_Vhf_vcvt_Vh(Q6_Vh_vsub_VhVh(hi, center));
}

static inline int hmx_chunk_ng(int c) {
    if (g_hmx_job.hc_fuse) return 4;
    int rem = g_hmx_job.ng_tot - c * 32;
    return (rem > 32) ? 32 : rem;
}

static void hmx_pack_w(int tile, int c, hmx_slot_t *slot) {
    const int row_vecs = g_hmx_job.row_vecs;
    const int ng_here  = hmx_chunk_ng(c);
    const int nvecs_c  = ng_here >> 2;
    const int w_tile   = g_hmx_job.hc_fuse ? (c * 64 + tile) : tile;
    const int c_off    = g_hmx_job.hc_fuse ? 0 : (c * 8);
    int r_lim = g_hmx_job.hc_fuse ? 32 : (g_hmx_job.M - tile * 32);
    if (r_lim > 32) r_lim = 32;
    const HVX_Vector *w = (const HVX_Vector *)g_hmx_job.w_base
                        + (size_t)w_tile * 32u * (size_t)row_vecs + (size_t)c_off;
    const uint32_t f_w = (uint32_t)nvecs_c * 128u;
    const uint32_t f_s = (uint32_t)row_vecs * 128u;
    for (int r = 0; r < r_lim; r += 2) {
        if (r + 4 < r_lim) hex_l2fetch(w + (r + 4) * row_vecs, f_w, f_s, 2);
        for (int j = 0; j < nvecs_c; j++) {
            HVX_VectorPair v = Q6_W_vshuff_VVR(w[(r+1)*row_vecs+j], w[r*row_vecs+j], -1);
            HVX_VectorPair lo = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(v));
            HVX_VectorPair hi = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(v));
            hmx_store_w(slot->w[4*j  ]+r*32, Q6_V_lo_W(lo));
            hmx_store_w(slot->w[4*j+1]+r*32, Q6_V_hi_W(lo));
            hmx_store_w(slot->w[4*j+2]+r*32, Q6_V_lo_W(hi));
            hmx_store_w(slot->w[4*j+3]+r*32, Q6_V_hi_W(hi));
        }
    }
    if (r_lim < 32) {
        HVX_Vector vz = Q6_V_vzero();
        for (int g = 0; g < ng_here; g++) {
            for (int r = r_lim; r < 32; r += 2) {
                *(HVX_Vector *)(slot->w[g] + r * 32)        = vz;
                *(HVX_Vector *)(slot->w[g] + r * 32 + 1024) = vz;
            }
        }
    }
}

static inline HVX_Vector hmx_scale(HVX_Vector d, HVX_Vector correction, HVX_Vector scale,
                                    HVX_Vector sum, uint16_t s, uint16_t z) {
    HVX_Vector dot = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(d, correction));
    HVX_Vector gain = Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R((uint32_t)s<<16), scale);
    HVX_Vector bias = Q6_Vsf_vmpy_VsfVsf(Q6_V_vsplat_R((uint32_t)z<<16), sum);
    return Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(dot, gain), bias);
}

/* Exact integer FP16 -> int16 conversion: on Hexagon v79, Q6_Vh_equals_Vhf is a single native instruction
 * whereas Q6_Vh_vcvt_Vhf lowers to an external __qf_convert_hf_to_h_rne call unavailable in freestanding skel. */
static inline HVX_Vector hmx_hf_to_h(HVX_Vector v) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    return Q6_Vh_equals_Vhf(v);
#else
    return Q6_Vh_vcvt_Vhf(v);
#endif
}

static unsigned hmx_consume_chunk(int worker, int tile, int c, int idx, unsigned tag) {
    while (atomic_load_explicit(&hmx_done[idx], memory_order_acquire) != tag)
        __asm__ volatile("pause(#8)" ::: "memory");
    const hmx_slot_t *slot = &g_hmx->slot[idx];
    const int ng_tot  = g_hmx_job.ng_tot;
    const int ng_here = hmx_chunk_ng(c);
    const int nchunks = g_hmx_job.nchunks;
    const int ntiles  = g_hmx_job.ntiles;
    const int M       = g_hmx_job.M;
    const int B       = g_hmx_job.B;
    const int b_off   = g_hmx_job.b_off;
    const int hc_fuse = g_hmx_job.hc_fuse;
    const int g0      = hc_fuse ? 0 : (c * 32);
    const int w_tile  = hc_fuse ? (c * 64 + tile) : tile;
    int r_lim = hc_fuse ? 32 : (M - tile * 32);
    if (r_lim > 32) r_lim = 32;
    const uint16_t *s = g_hmx_job.s_base + (size_t)w_tile * 32u * (size_t)ng_tot + (size_t)g0;
    const uint16_t *z = g_hmx_job.z_base + (size_t)w_tile * 32u * (size_t)ng_tot + (size_t)g0;
    HVX_Vector *y = (HVX_Vector *)g_hmx_job.y_base + tile;
    HVX_Vector errors = Q6_V_vzero();
    uint32_t bad_scalar = 0;
    if (hc_fuse || nchunks == 1) {
        uint32_t sb = (uint32_t)(r_lim * ng_tot * 2);
        hex_l2fetch(s, sb, sb, 1);
        hex_l2fetch(z, sb, sb, 1);
        if (hc_fuse) {
            hex_l2fetch(g_hmx_job.hc_hn + (size_t)c * Q4_D + (size_t)(tile << 5),
                        128u, 32768u, (uint32_t)B);
        }
    } else {
        hex_l2fetch(s, (uint32_t)(ng_here * 2), (uint32_t)(ng_tot * 2), (uint32_t)r_lim);
        hex_l2fetch(z, (uint32_t)(ng_here * 2), (uint32_t)(ng_tot * 2), (uint32_t)r_lim);
    }

    for (int bt = 0; bt*32 < B; bt++) {
        HVX_Vector (*a)[32] = g_hmx->terms[worker][bt];
        if (!hc_fuse && nchunks == 1 && ng_here == 32 && r_lim == 32) {
            /* Fast K=2048 path: fold g>=16 directly into a[g&15] (saves 16*32 VTCM stores). */
            for (int g = 0; g < 32; g++) {
                HVX_Vector correction = *(HVX_Vector *)hmx_corr_ptr(bt, g);
                HVX_Vector scale = *(HVX_Vector *)hmx_scale_ptr(bt, g);
                HVX_Vector sum = *(HVX_Vector *)hmx_sum_ptr(bt, g);
                HVX_Vector *dst = a[g&15];
                for (int r = 0; r < 32; r += 2) {
                    const HVX_Vector *src = (const HVX_Vector *)slot->y[bt][g]+r/2;
                    HVX_VectorPair v = Q6_Ww_vmpy_VhRh(hmx_hf_to_h(src[0]), 0x00010001);
                    v = Q6_Ww_vmpyacc_WwVhRh(v, hmx_hf_to_h(src[16]), 0x00070007);
                    v = Q6_Ww_vmpyacc_WwVhRh(v, hmx_hf_to_h(src[32]), 0x00310031);
                    int k = r*32+g;
                    HVX_Vector v0 = hmx_scale(Q6_V_lo_W(v), correction, scale, sum, s[k], z[k]);
                    HVX_Vector v1 = hmx_scale(Q6_V_hi_W(v), correction, scale, sum, s[k+32], z[k+32]);
                    dst[r]   = g < 16 ? v0 : Q6_Vsf_vadd_VsfVsf(dst[r],   v0);
                    dst[r+1] = g < 16 ? v1 : Q6_Vsf_vadd_VsfVsf(dst[r+1], v1);
                }
            }
            for (int step = 8; step; step >>= 1)
                for (int g = 0; g < step; g++)
                    for (int r = 0; r < 32; r++)
                        a[g][r] = Q6_Vsf_vadd_VsfVsf(a[g][r], a[g+step][r]);
        } else {
            for (int g = 0; g < ng_here; g++) {
                HVX_Vector correction = *(HVX_Vector *)hmx_corr_ptr(bt, g0+g);
                HVX_Vector scale = *(HVX_Vector *)hmx_scale_ptr(bt, g0+g);
                HVX_Vector sum = *(HVX_Vector *)hmx_sum_ptr(bt, g0+g);
                HVX_Vector *dst = a[g];
                for (int r = 0; r < r_lim; r += 2) {
                    const HVX_Vector *src = (const HVX_Vector *)slot->y[bt][g]+r/2;
                    HVX_VectorPair v = Q6_Ww_vmpy_VhRh(hmx_hf_to_h(src[0]), 0x00010001);
                    v = Q6_Ww_vmpyacc_WwVhRh(v, hmx_hf_to_h(src[16]), 0x00070007);
                    v = Q6_Ww_vmpyacc_WwVhRh(v, hmx_hf_to_h(src[32]), 0x00310031);
                    int k = r*ng_tot+g;
                    HVX_Vector v0 = hmx_scale(Q6_V_lo_W(v), correction, scale, sum, s[k], z[k]);
                    HVX_Vector v1 = hmx_scale(Q6_V_hi_W(v), correction, scale, sum, s[k+ng_tot], z[k+ng_tot]);
                    dst[r]   = (hc_fuse || c == 0) ? v0 : Q6_Vsf_vadd_VsfVsf(dst[r],   v0);
                    dst[r+1] = (hc_fuse || c == 0) ? v1 : Q6_Vsf_vadd_VsfVsf(dst[r+1], v1);
                }
                for (int r = r_lim; r < 32; r++) dst[r] = Q6_V_vzero();
            }
            if (!hc_fuse && c != nchunks - 1) continue;
            if (!hc_fuse && (nchunks > 1 || ng_here > 8)) {
                if (nchunks == 1 && ng_here < 32) {
                    for (int g = ng_here; g < 32; g++)
                        for (int r = 0; r < 32; r++)
                            a[g][r] = Q6_V_vzero();
                }
                /* Exact hvx_reduce_sf32 tree for K=1280/4096/4352/4608/8192 after summing chunks lane-wise. */
                for (int step = 16; step; step >>= 1)
                    for (int g = 0; g < step; g++)
                        for (int r = 0; r < 32; r++)
                            a[g][r] = Q6_Vsf_vadd_VsfVsf(a[g][r], a[g+step][r]);
            } else {
                /* Exact pairwise adjacent reduction tree for K=256 (ng=4) and K=512 (ng=8). */
                for (int step = 1; step < ng_here; step <<= 1)
                    for (int g = 0; g < ng_here; g += step * 2)
                        for (int r = 0; r < 32; r++)
                            a[g][r] = Q6_Vsf_vadd_VsfVsf(a[g][r], a[g+step][r]);
            }
        }
        /* Transpose back to token-major with five perfect shuffles. */
        for (int p = 0; p < 5; p++) {
            HVX_Vector *in = a[p&1], *out = a[(p+1)&1];
            for (int j = 0; j < 16; j++) {
                HVX_VectorPair v = Q6_W_vshuff_VVR(in[j+16], in[j], -4);
                out[2*j] = Q6_V_lo_W(v);
                out[2*j+1] = Q6_V_hi_W(v);
            }
        }
        if (hc_fuse) {
            /* Fused sigmoid(mv) * Hn_all stream collapse across s = c (0..3), bit-exact to exec_hc_l_up_coll! */
            const size_t s_off = (size_t)c * Q4_D + (size_t)(tile << 5);
            HVX_Vector *hacc = g_hmx->hc_acc[worker][bt];
            if (c == 0) {
                for (int t = 0; t < 32 && bt*32+t < B; t++) {
                    HVX_Vector vsg = hvx_fast_sigmoid_sf(a[1][t]);
                    HVX_Vector vhn = *(const HVX_Vector *)(g_hmx_job.hc_hn + (size_t)(bt*32+t)*8192u + s_off);
                    hacc[t] = Q6_Vsf_vmpy_VsfVsf(vsg, vhn);
                }
            } else if (c < 3) {
                for (int t = 0; t < 32 && bt*32+t < B; t++) {
                    HVX_Vector vsg = hvx_fast_sigmoid_sf(a[1][t]);
                    HVX_Vector vhn = *(const HVX_Vector *)(g_hmx_job.hc_hn + (size_t)(bt*32+t)*8192u + s_off);
                    hacc[t] = Q6_Vsf_vadd_VsfVsf(hacc[t], Q6_Vsf_vmpy_VsfVsf(vsg, vhn));
                }
            } else {
                const HVX_Vector vq = Q6_V_vsplat_R((int32_t)0x3e800000u); /* 0.25f */
                for (int t = 0; t < 32 && bt*32+t < B; t++) {
                    HVX_Vector vsg = hvx_fast_sigmoid_sf(a[1][t]);
                    HVX_Vector vhn = *(const HVX_Vector *)(g_hmx_job.hc_hn + (size_t)(bt*32+t)*8192u + s_off);
                    HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(hacc[t], Q6_Vsf_vmpy_VsfVsf(vsg, vhn));
                    HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(sum, vq);
                    HVX_Vector *dst = y + (size_t)(bt*32+t)*64u;
                    if (g_hmx_mode == Q4_HMX_CHECK) {
                        HVX_VectorPred eq = Q6_Q_vcmp_eq_VwVw(*dst, res);
                        errors = Q6_Vw_vadd_VwVw(errors, Q6_V_vmux_QVV(eq, Q6_V_vzero(), Q6_V_vsplat_R(1)));
                    } else *dst = res;
                }
            }
        } else if ((M & 31) == 0) {
            for (int t = 0; t < 32 && bt*32+t < B; t++) {
                HVX_Vector *dst = y + (size_t)(b_off + bt*32+t)*(size_t)ntiles;
                if (g_hmx_mode == Q4_HMX_CHECK) {
                    HVX_VectorPred eq = Q6_Q_vcmp_eq_VwVw(*dst, a[1][t]);
                    errors = Q6_Vw_vadd_VwVw(errors, Q6_V_vmux_QVV(eq, Q6_V_vzero(), Q6_V_vsplat_R(1)));
                } else *dst = a[1][t];
            }
        } else {
            /* Non-32-multiple M (e.g. ViT fc1 M=4304): token stride is 64B-aligned, use unaligned HVX store / tail copy. */
            for (int t = 0; t < 32 && bt*32+t < B; t++) {
                float *yd = g_hmx_job.y_base + (size_t)(b_off + bt*32+t) * (size_t)M + (size_t)(tile << 5);
                if (r_lim == 32) {
                    if (g_hmx_mode == Q4_HMX_CHECK) {
                        HVX_Vector cur = *(const hvx_u32i *)yd;
                        HVX_VectorPred eq = Q6_Q_vcmp_eq_VwVw(cur, a[1][t]);
                        errors = Q6_Vw_vadd_VwVw(errors, Q6_V_vmux_QVV(eq, Q6_V_vzero(), Q6_V_vsplat_R(1)));
                    } else {
                        *(hvx_u32i *)yd = a[1][t];
                    }
                } else {
                    float tmp32[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp32 = a[1][t];
                    if (g_hmx_mode == Q4_HMX_CHECK) {
                        const uint32_t *u0 = (const uint32_t *)yd;
                        const uint32_t *u1 = (const uint32_t *)tmp32;
                        for (int r = 0; r < r_lim; r++) if (u0[r] != u1[r]) bad_scalar++;
                    } else {
                        for (int r = 0; r < r_lim; r++) yd[r] = tmp32[r];
                    }
                }
            }
        }
    }
    if (g_hmx_mode != Q4_HMX_CHECK || c != nchunks - 1) return 0;
    for (int shift = 64; shift >= 4; shift >>= 1) {
        errors = Q6_Vw_vadd_VwVw(errors, Q6_V_vror_VR(errors, shift));
    }
    return (unsigned)errors[0] + bad_scalar;
}

/* Thread zero owns the HMX context. Each other thread alternates two
 * private slots, packing the next (tile, chunk) before consuming the previous one. */
static void hmx_pipeline(int tid) {
    const int ntiles  = g_hmx_job.ntiles;
    const int nchunks = g_hmx_job.nchunks;
    const int B       = g_hmx_job.B;
    const int hc_fuse = g_hmx_job.hc_fuse;
    if (tid > HMX_BB7_WORKERS) return;
    if (tid) {
        int w = tid - 1;
        unsigned bad = 0;
        int k = 0;
        for (int tile = w; tile < ntiles; tile += HMX_BB7_WORKERS) {
            for (int c = 0; c < nchunks; c++, k++) {
                int idx = (k & 1) * HMX_BB7_WORKERS + w;
                hmx_pack_w(tile, c, &g_hmx->slot[idx]);
                atomic_store_explicit(&hmx_ready[idx], (unsigned)(k + 1), memory_order_release);
                if (k > 0) {
                    int pk = k - 1;
                    int ptile = w + (pk / nchunks) * HMX_BB7_WORKERS;
                    int pc    = pk % nchunks;
                    int pidx  = (pk & 1) * HMX_BB7_WORKERS + w;
                    bad += hmx_consume_chunk(w, ptile, pc, pidx, (unsigned)(pk + 1));
                }
            }
        }
        if (k > 0) {
            int lk = k - 1;
            int ltile = w + (lk / nchunks) * HMX_BB7_WORKERS;
            int lc    = lk % nchunks;
            int lidx  = (lk & 1) * HMX_BB7_WORKERS + w;
            bad += hmx_consume_chunk(w, ltile, lc, lidx, (unsigned)(lk + 1));
        }
        hmx_bad[w] = bad;
        return;
    }
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(g_hmx->bias) : "memory");
    int max_k[HMX_BB7_WORKERS], cur_k[HMX_BB7_WORKERS];
    for (int w = 0; w < HMX_BB7_WORKERS; w++) {
        int wt = (ntiles > w) ? ((ntiles - 1 - w) / HMX_BB7_WORKERS + 1) : 0;
        max_k[w] = wt * nchunks;
        cur_k[w] = 0;
    }
    for (int active = 1; active; ) {
        active = 0;
        for (int w = 0; w < HMX_BB7_WORKERS; w++) {
            if (cur_k[w] >= max_k[w]) continue;
            active = 1;
            int k = cur_k[w]++;
            int c = k % nchunks;
            int idx = (k & 1) * HMX_BB7_WORKERS + w;
            unsigned tag = (unsigned)(k + 1);
            hmx_slot_t *slot = &g_hmx->slot[idx];
            while (atomic_load_explicit(&hmx_ready[idx], memory_order_acquire) != tag)
                __asm__ volatile("pause(#8)" ::: "memory");
            int g0 = hc_fuse ? 0 : (c * 32);
            int ng_here = hmx_chunk_ng(c);
            for (int bt = 0; bt*32 < B; bt++)
                for (int g = 0; g < ng_here; g++)
                    for (int p = 0; p < 3; p++)
                        __asm__ volatile(
                            "mxclracc.hf\n"
                            "{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }\n"
                            "mxmem(%3,%4):after.hf = acc\n"
                            :: "r"(slot->w[g]), "r"(hmx_x_ptr(bt, g0+g, p)), "r"(4095),
                               "r"(slot->y[bt][g][p]), "r"(0) : "memory");
            atomic_store_explicit(&hmx_done[idx], tag, memory_order_release);
        }
    }
}

static unsigned hmx_run_pass(int pack_x) {
    for (int i = 0; i < HMX_BB7_SLOTS; i++) {
        atomic_store_explicit(&hmx_ready[i], 0, memory_order_relaxed);
        atomic_store_explicit(&hmx_done[i], 0, memory_order_relaxed);
    }
    if (pack_x) dispatch_hvx(JOB_HMX_PACK);
    dispatch_hvx(JOB_HMX_PIPE);
    unsigned bad = 0;
    for (int i = 0; i < HMX_BB7_WORKERS; i++) bad += hmx_bad[i];
    return bad;
}

static unsigned hmx_run_mat(const uint8_t *w_base, const uint16_t *s_base,
                            const uint16_t *z_base, float *y_base,
                            int K, int M, int B, int pack_x) {
    g_hmx_job.w_base     = w_base;
    g_hmx_job.s_base     = s_base;
    g_hmx_job.z_base     = z_base;
    g_hmx_job.y_base     = y_base;
    g_hmx_job.hc_hn      = 0;
    g_hmx_job.K          = K;
    g_hmx_job.M          = M;
    g_hmx_job.ntiles     = (M + 31) >> 5;
    g_hmx_job.ng_tot     = K >> 6;
    g_hmx_job.nchunks    = (g_hmx_job.ng_tot + 31) >> 5;
    g_hmx_job.ng_c       = (g_hmx_job.nchunks > 1) ? 32 : g_hmx_job.ng_tot;
    g_hmx_job.row_vecs   = K >> 8;
    g_hmx_job.nvecs_c    = g_hmx_job.ng_c >> 2;
    g_hmx_job.hc_fuse    = 0;
    if (g_hmx_job.ng_tot > HMX_MAX_G) {
        /* K == 8192 (128 groups): reuse x[2][64] as x_1bt[128] in 1 or 2 passes of <=32 tokens! */
        g_hmx_job.x_stride_g = g_hmx_job.ng_tot;
        unsigned bad = 0;
        for (int bo = 0; bo < B; bo += 32) {
            g_hmx_job.b_off = bo;
            g_hmx_job.B     = (B - bo > 32) ? 32 : (B - bo);
            bad += hmx_run_pass(1);
        }
        return bad;
    }
    g_hmx_job.x_stride_g = HMX_MAX_G;
    g_hmx_job.b_off      = 0;
    g_hmx_job.B          = B;
    return hmx_run_pass(pack_x);
}

static unsigned hmx_run_hc_up_fused(const uint8_t *w_base, const uint16_t *s_base,
                                    const uint16_t *z_base, const float *hn_all,
                                    float *y_base, int B) {
    g_hmx_job.w_base     = w_base;
    g_hmx_job.s_base     = s_base;
    g_hmx_job.z_base     = z_base;
    g_hmx_job.y_base     = y_base;
    g_hmx_job.hc_hn      = hn_all;
    g_hmx_job.K          = 256;
    g_hmx_job.M          = 8192;
    g_hmx_job.B          = B;
    g_hmx_job.b_off      = 0;
    g_hmx_job.x_stride_g = HMX_MAX_G;
    g_hmx_job.ntiles     = 64; /* 64 d_tiles x 4 streams (c=0..3) */
    g_hmx_job.ng_tot     = 4;
    g_hmx_job.ng_c       = 4;
    g_hmx_job.nchunks    = 4;  /* streams s = 0..3 */
    g_hmx_job.row_vecs   = 1;
    g_hmx_job.nvecs_c    = 1;
    g_hmx_job.hc_fuse    = 1;
    return hmx_run_pass(1);
}

static int hmx_gemm(q4_npu_resp_t *resp) {
    const q4_mat_desc_t *m = &g_cur_gemv.mats[0];
    const uint32_t K = g_cur_gemv.in_dim;
    const uint32_t M = m->out_dim;
    const uint32_t B = g_cur_gemv.batch;
    if (!g_hmx_mode || !q4_hmx_shape(K, M) || g_cur_gemv.group_size != 64 ||
        g_cur_gemv.n_mats != 1 || !q4_hmx_batch(B) ||
        ((m->w_va | m->y_off) & 127) || m->y_off > g_hmx_io_size ||
        B * M * 4u > g_hmx_io_size - m->y_off) return 0;
    if (g_hmx_mode == Q4_HMX_CHECK) dispatch_hvx(JOB_Q4_GEMM_L);
    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) return g_hmx_mode == Q4_HMX_CHECK;
    unsigned bad = hmx_run_mat((const uint8_t *)(uintptr_t)m->w_va,
                               (const uint16_t *)(uintptr_t)m->s_va,
                               (const uint16_t *)(uintptr_t)m->b_va,
                               (float *)(g_io_base + m->y_off),
                               (int)K, (int)M, (int)B, 1);
    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks()-start)*1000u)/19200u);
    resp->status += (int32_t)bad;
    return 1;
}

static int hmx_moe_macro(q4_npu_resp_t *resp) {
    const uint32_t B = g_cur_moe_macro.batch;
    const uint32_t exp_va = g_cur_moe_macro.exp_va;
    const uint32_t y_off  = g_cur_moe_macro.y_off;
    if (!g_hmx_mode || !q4_hmx_batch(B) || ((exp_va | y_off) & 127) ||
        y_off > g_hmx_io_size || B * Q4_D * 4u > g_hmx_io_size - y_off) return 0;

    const uint8_t  *base = (const uint8_t *)(uintptr_t)exp_va;
    const uint8_t  *wg = base;
    const uint16_t *sg = (const uint16_t *)(wg + 524288u);
    const uint16_t *bg = (const uint16_t *)(wg + 524288u + 32768u);
    const uint8_t  *wu = base + Q4_EXPERT_ONE;
    const uint16_t *su = (const uint16_t *)(wu + 524288u);
    const uint16_t *bu = (const uint16_t *)(wu + 524288u + 32768u);
    const uint8_t  *wd = base + 2u * Q4_EXPERT_ONE;
    const uint16_t *sd = (const uint16_t *)(wd + 524288u);
    const uint16_t *bd = (const uint16_t *)(wd + 524288u + 32768u);
    float *Y = (float *)(g_io_base + y_off);

    if (g_hmx_mode == Q4_HMX_CHECK) dispatch_hvx(JOB_MOE_L_GU);
    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) {
        if (g_hmx_mode == Q4_HMX_CHECK) {
            dispatch_hvx(JOB_MOE_L_SILU);
            dispatch_hvx(JOB_MOE_L_DOWN);
            return 1;
        }
        return 0;
    }
    unsigned bad = 0;
    bad += hmx_run_mat(wg, sg, bg, g_sc->macro_g[0], Q4_D, Q4_MOE_INTER, (int)B, 1);
    bad += hmx_run_mat(wu, su, bu, g_sc->macro_u[0], Q4_D, Q4_MOE_INTER, (int)B, 0);
    dispatch_hvx(JOB_MOE_L_SILU);
    if (g_hmx_mode == Q4_HMX_CHECK) dispatch_hvx(JOB_MOE_L_DOWN);
    bad += hmx_run_mat(wd, sd, bd, Y, Q4_MOE_INTER, Q4_D, (int)B, 1);
    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks()-start)*1000u)/19200u);
    resp->status += (int32_t)bad;
    return 1;
}

static int hmx_hc_collapse(q4_npu_resp_t *resp) {
    const uint32_t B     = g_cur_hc.batch;
    const uint32_t x_off = g_cur_hc.x_off;
    const uint32_t y_off = g_cur_hc.y_off;
    if (!g_hmx_mode || !q4_hmx_batch(B) ||
        ((g_cur_hc.up_w_va | x_off | y_off) & 127) ||
        x_off > g_hmx_io_size || B * 8192u * 4u > g_hmx_io_size - x_off ||
        y_off > g_hmx_io_size || B * Q4_D * 4u > g_hmx_io_size - y_off) return 0;

    const float *Hn_all = (const float *)(g_io_base + x_off);
    float *Y            = (float *)(g_io_base + y_off);

    /* Hybrid optimal split: hc_down (8192->256, only 8 tiles) runs faster on HVX (1.75 ms),
     * while hc_up (256->8192, 256 tiles x 4 groups) + fused sigmoid*Hn collapse flies on HMX (~1.4 ms)! */
    dispatch_hvx(JOB_HC_L_DOWN);
    dispatch_hvx(JOB_HC_L_SILU);
    if (g_hmx_mode == Q4_HMX_CHECK) dispatch_hvx(JOB_HC_L_UP_COLL);
    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) {
        if (g_hmx_mode != Q4_HMX_CHECK) dispatch_hvx(JOB_HC_L_UP_COLL);
        return 1;
    }
    unsigned bad = hmx_run_hc_up_fused((const uint8_t *)(uintptr_t)g_cur_hc.up_w_va,
                                       (const uint16_t *)(uintptr_t)g_cur_hc.up_s_va,
                                       (const uint16_t *)(uintptr_t)g_cur_hc.up_b_va,
                                       Hn_all, Y, (int)B);
    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks()-start)*1000u)/19200u);
    resp->status += (int32_t)bad;
    return 1;
}
