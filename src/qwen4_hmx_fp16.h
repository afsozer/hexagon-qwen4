/* Direct FP16 HMX prefill engine for Hexagon v75 (4xHVX-128B + 8 MiB VTCM).
 * Included by qwen4_skel.c right after qwen4_hmx.h.
 *
 * Key architecture (eliminates 3-plane balanced-base-7 & 96x per-group drains):
 *   - Dequantizes Q4 g64 / Q8 g64|g128 / BF16 weights directly to 16x-boosted IEEE FP16
 *     (w_fp16 = (16*s)*q + (16*b)) on HVX in 128B row-pair tiles (slot_w[idx][32][2048]).
 *   - Packs activations as 1 single real FP16 plane with exact power-of-2 per-token
 *     dynamic scaling (max|x_scaled| in [1, 2)) via Q6_vscatter_RMVwV (B up to 128!).
 *   - 64 KiB aligns both x[bt][16*m] and slot_w[idx][16*m] in VTCM so HMX 64 KiB
 *     mxmem(..., 65535):deep bursts NEVER straddle a 4 MiB VTCM TLB page boundary!
 *   - Accumulates across the ENTIRE K-chunk (up to 32 groups = 2048 K) in HMX internal
 *     FP32 accumulator and drains ONCE with HMX column bias = 1/16 (0x2c00) to cancel
 *     the 16x weight boost BEFORE FP16 store!
 *   - Overlays g_hmx VTCM strictly BEFORE g_hmx->bias (0 extra VTCM, preserves exact mode!).
 */

typedef struct {
    /* 64 KiB aligned base via hmx_f16_sc(): x[bt][16*m] & slot_w[idx][16*m] are ALWAYS 64 KiB aligned! */
    uint16_t       x[4][128][2048];                       /* 4 bt x 128 g x 4 KB = 2048 KB */
    uint16_t       slot_w[HMX_SLOTS][32][2048];           /* 6 x 128 KB          =  768 KB */
    uint16_t       slot_y[HMX_SLOTS][4][1024];            /* 6 x 8 KB            =   48 KB */
    uint8_t        dma_raw[HMX_WORKERS][2][140 * 1024];   /* 3 x 2 x 140 KB      =  840 KB */
    HVX_Vector     chunk_acc[HMX_WORKERS][4][32];         /* 3 x 4 x 4 KB        =   48 KB */
    HVX_Vector     hc_acc[HMX_WORKERS][4][32];            /* 3 x 4 x 4 KB        =   48 KB */
    HVX_Vector     tr_tmp[N_HVX_THREADS][32];             /* 4 x 4 KB            =   16 KB */
    float          moe_g[Q4_HMX_FP16_MAX_B][Q4_MOE_INTER];/* 256 KB */
    float          moe_u[Q4_HMX_FP16_MAX_B][Q4_MOE_INTER];/* 256 KB */
    uint16_t       bias_1_16[128];                        /* 256 B (0x2c00 = 1/16) */
    uint16_t       bias_1[128];                           /* 256 B (0x3c00 = 1.0) */
    float          x_scale[Q4_HMX_FP16_MAX_B];            /* 512 B (2^e per token) */
    float          x_inv_scale[Q4_HMX_FP16_MAX_B];        /* 512 B (2^-e per token) */
    uint16_t       x_inv_hf[Q4_HMX_FP16_MAX_B];           /* 256 B (fp16 2^-e) */
} hmx_f16_scratch_t;

#define Q4_HMX_BIAS_VTCM_OFF ((((sizeof(vtcm_scratch_t) + 4095u) & ~4095u)) + offsetof(hmx_scratch_t, bias))
_Static_assert(sizeof(hmx_f16_scratch_t) + 65536u <= Q4_HMX_BIAS_VTCM_OFF,
               "64KB-aligned VTCM-union hmx_f16_scratch_t must fit strictly before g_hmx->bias");
_Static_assert(((sizeof(vtcm_scratch_t) + 4095u) & ~4095u) + sizeof(hmx_scratch_t) <= 8u * 1024u * 1024u,
               "vtcm_scratch_t + legacy hmx_scratch_t must fit inside 8 MiB VTCM");
_Static_assert(offsetof(hmx_f16_scratch_t, moe_u) ==
               offsetof(hmx_f16_scratch_t, moe_g) + sizeof(((hmx_f16_scratch_t *)0)->moe_g),
               "moe_g and moe_u must be contiguous 512 KB for VTCM HC Y_fp16 staging");

typedef struct {
    const void     *x_base;
    const uint16_t *x_idx;      /* optional indirect token index table [B] for MoE gather */
    const uint8_t  *w_base;
    const uint16_t *s_base;
    const uint16_t *z_base;
    void           *y_base;
    const void     *hc_hn;
    int K, M, B;
    int nbt;        /* (B + 31) >> 5, 1..4 */
    int ntiles;     /* (M + 31) >> 5 */
    int ng_tot;     /* K >> 6 (groups of 64 K) */
    int nchunks;    /* (ng_tot + 31) >> 5 */
    int w_bits;     /* 4 (Q4 g64), 8 (Q8 g64/128), 16 (BF16) */
    int gs;         /* 64 or 128 (or 0 for BF16) */
    int x_is_fp16;  /* 1 if x_base is __fp16[B][K], else float[B][K] */
    int y_is_fp16;  /* 1 if y_base is __fp16[B][M], else float[B][M] */
    int x_even_odd; /* 1 for Q4 nibble even/odd layout, 0 for contiguous Q8/BF16 */
    int use_dma;    /* 1 to double-buffer DDR->VTCM weights via User DMA */
    int hc_fuse;    /* 1 = fused hc_up (256->8192) + sigmoid*Hn collapse */
    int hc_hn_fp16; /* 1 if hc_hn is __fp16[B][8192], else float[B][8192] */
    int y_tile_major; /* 1 if y_is_fp16 writes tile-major [ntiles][B][32] (0 L2 conflicts!) */
    int w_tile32;   /* 1 if Q4 weights use 32-row interleaved tile32 layout (s_base==0 && z_base==0) */
} hmx_f16_job_t;

static hmx_f16_job_t g_hmx_f16_job;
static int g_hmx_hc_bt;
static atomic_uint g_hmx_f16_abort;
static hvx_dma_desc0_t g_hmx_dma_descs[HMX_WORKERS][2][3] __attribute__((aligned(64)));

/* Bounded 200 ms spin-wait (3,840,000 ticks @ 19.2 MHz QTimer) so an HVX/HMX stall can NEVER wedge CDSP in D-state! */
static inline int hmx_f16_wait_eq(const atomic_uint *slot, unsigned tag) {
    uint32_t spins = 0;
    uint64_t t0 = 0;
    while (atomic_load_explicit(slot, memory_order_acquire) != tag) {
        if (atomic_load_explicit(&g_hmx_f16_abort, memory_order_acquire)) return -1;
        if ((++spins & 4095u) == 0u) {
            if (qurt_sysclock_get_hw_ticks) {
                uint64_t now = qurt_sysclock_get_hw_ticks();
                if (t0 == 0) t0 = now;
                else if (now - t0 > 3840000ULL) {
                    atomic_store_explicit(&g_hmx_f16_abort, 1u, memory_order_release);
                    return -1;
                }
            } else if (spins > 50000000u) {
                atomic_store_explicit(&g_hmx_f16_abort, 1u, memory_order_release);
                return -1;
            }
        }
        __asm__ volatile("pause(#8)" ::: "memory");
    }
    return 0;
}

static const int32_t g_hmx_scat_off[32] __attribute__((aligned(128))) = {
     0*128,  1*128,  2*128,  3*128,  4*128,  5*128,  6*128,  7*128,
     8*128,  9*128, 10*128, 11*128, 12*128, 13*128, 14*128, 15*128,
    16*128, 17*128, 18*128, 19*128, 20*128, 21*128, 22*128, 23*128,
    24*128, 25*128, 26*128, 27*128, 28*128, 29*128, 30*128, 31*128
};

static inline hmx_f16_scratch_t *hmx_f16_sc(void) {
    /* VTCM union over unused g_sc + g_hmx scratch strictly below g_hmx->bias (64 KiB aligned, 5 HMX_WORKERS on v79!) */
    return (hmx_f16_scratch_t *)(((uintptr_t)g_sc + 65535u) & ~65535u);
}

static inline uint16_t *hmx_f16_x_ptr(int bt, int g) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    if (g_hmx_f16_job.hc_fuse && g_hmx_f16_job.hc_hn_fp16) {
        /* During hc_up with VTCM-resident Hn_fp16 (in sc->x), store the tiny 64 KB z-tiles in 64KB-aligned dma_raw! */
        uint16_t *z_base = (uint16_t *)(((uintptr_t)sc->dma_raw + 65535u) & ~65535u);
        return z_base + ((size_t)bt * 4u + (size_t)g) * 2048u;
    }
    return sc->x[bt][g];
}

static inline void hvx_scatter_sync(void *vtcm_addr) {
    __asm__ volatile(
        "vmem(%0+#0):scatter_release\n"
        "v0 = vmem(%0+#0)\n"
        :: "r"(vtcm_addr) : "v0", "memory");
}

/* Hexagon v75 HVX FP32 <-> FP16 helpers (proven on v75 without v79+ vcvt_sf_hf). */
static inline HVX_Vector hvx_f32_to_f16_shuff(HVX_Vector v0, HVX_Vector v1) {
    HVX_Vector z  = Q6_V_vzero();
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, z);
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, z);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
}

static inline HVX_Vector hvx_f32_to_f16(HVX_Vector v0, HVX_Vector v1) {
    return Q6_Vh_vdeal_Vh(hvx_f32_to_f16_shuff(v0, v1));
}

static inline HVX_VectorPair hvx_f16_to_f32_shuff(HVX_Vector v) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(v, one);
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)),
                            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
}

static inline HVX_Vector hvx_f16_lo32_to_f32(HVX_Vector v) {
    const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(Q6_Vh_vshuff_Vh(v), one);
    return Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p));
}

/* 5-stage 32x32 32-bit HVX transpose: tmp[32] -> dst[32] (0 vscatter, 0 VTCM bank conflicts!) */
static inline void hvx_transpose_32x32_w(HVX_Vector *tmp, HVX_Vector *dst) {
    HVX_Vector *in = tmp, *out = dst;
    for (int p = 0; p < 5; p++) {
        for (int j = 0; j < 16; j++) {
            HVX_VectorPair v = Q6_W_vshuff_VVR(in[j + 16], in[j], -4);
            out[2 * j]     = Q6_V_lo_W(v);
            out[2 * j + 1] = Q6_V_hi_W(v);
        }
        HVX_Vector *sw = in; in = out; out = sw;
    }
}

/* 4-way pipelined Padé [3/3] HVX 32-lane FP32 sigmoid(x), 1-NR (~0.1% max err), fills all HVX Vsf slots! */
static inline void hvx_fast_sigmoid_sf_fast4(HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3,
                                             HVX_Vector *s0, HVX_Vector *s1, HVX_Vector *s2, HVX_Vector *s3) {
    const HVX_Vector v_lo  = Q6_V_vsplat_R((int32_t)0xc1a00000u); /* -20.0f */
    const HVX_Vector v_hi  = Q6_V_vsplat_R((int32_t)0x41a00000u); /* +20.0f */
    const HVX_Vector v_hl2 = Q6_V_vsplat_R((int32_t)0x3f38aa3bu); /* 0.5*log2(e) */
    x0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x0, v_lo), v_hi);
    x1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x1, v_lo), v_hi);
    x2 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x2, v_lo), v_hi);
    x3 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x3, v_lo), v_hi);

    HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(x0, v_hl2), v1 = Q6_Vsf_vmpy_VsfVsf(x1, v_hl2);
    HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(x2, v_hl2), v3 = Q6_Vsf_vmpy_VsfVsf(x3, v_hl2);
    HVX_Vector k0 = Q6_Vw_equals_Vsf(v0), k1 = Q6_Vw_equals_Vsf(v1);
    HVX_Vector k2 = Q6_Vw_equals_Vsf(v2), k3 = Q6_Vw_equals_Vsf(v3);
    HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(v0, Q6_Vsf_equals_Vw(k0));
    HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(v1, Q6_Vsf_equals_Vw(k1));
    HVX_Vector r2 = Q6_Vsf_vsub_VsfVsf(v2, Q6_Vsf_equals_Vw(k2));
    HVX_Vector r3 = Q6_Vsf_vsub_VsfVsf(v3, Q6_Vsf_equals_Vw(k3));
    HVX_Vector rr0 = Q6_Vsf_vmpy_VsfVsf(r0, r0), rr1 = Q6_Vsf_vmpy_VsfVsf(r1, r1);
    HVX_Vector rr2 = Q6_Vsf_vmpy_VsfVsf(r2, r2), rr3 = Q6_Vsf_vmpy_VsfVsf(r3, r3);

    const HVX_Vector v_c0 = Q6_V_vsplat_R((int32_t)0x3fb8aa3bu);
    const HVX_Vector v_c1 = Q6_V_vsplat_R((int32_t)0x3d009076u);
    const HVX_Vector v_c2 = Q6_V_vsplat_R((int32_t)0x3e8d74bdu);
    HVX_Vector a0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(rr0, v_c2), v_c0);
    HVX_Vector a1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(rr1, v_c2), v_c0);
    HVX_Vector a2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(rr2, v_c2), v_c0);
    HVX_Vector a3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(rr3, v_c2), v_c0);
    HVX_Vector b0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r0, v_c1), rr0), r0);
    HVX_Vector b1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r1, v_c1), rr1), r1);
    HVX_Vector b2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r2, v_c1), rr2), r2);
    HVX_Vector b3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r3, v_c1), rr3), r3);

    HVX_Vector n0 = Q6_Vw_vadd_VwVw(Q6_Vsf_vadd_VsfVsf(a0, b0), Q6_Vw_vasl_VwR(k0, 24));
    HVX_Vector n1 = Q6_Vw_vadd_VwVw(Q6_Vsf_vadd_VsfVsf(a1, b1), Q6_Vw_vasl_VwR(k1, 24));
    HVX_Vector n2 = Q6_Vw_vadd_VwVw(Q6_Vsf_vadd_VsfVsf(a2, b2), Q6_Vw_vasl_VwR(k2, 24));
    HVX_Vector n3 = Q6_Vw_vadd_VwVw(Q6_Vsf_vadd_VsfVsf(a3, b3), Q6_Vw_vasl_VwR(k3, 24));
    HVX_Vector d0 = Q6_Vsf_vsub_VsfVsf(n0, Q6_Vsf_vsub_VsfVsf(b0, a0));
    HVX_Vector d1 = Q6_Vsf_vsub_VsfVsf(n1, Q6_Vsf_vsub_VsfVsf(b1, a1));
    HVX_Vector d2 = Q6_Vsf_vsub_VsfVsf(n2, Q6_Vsf_vsub_VsfVsf(b2, a2));
    HVX_Vector d3 = Q6_Vsf_vsub_VsfVsf(n3, Q6_Vsf_vsub_VsfVsf(b3, a3));

    const HVX_Vector v_two = Q6_V_vsplat_R((int32_t)0x40000000u);
    const HVX_Vector v_rcp = Q6_V_vsplat_R((int32_t)0x7ef311c2u);
    HVX_Vector i0 = Q6_Vw_vsub_VwVw(v_rcp, d0), i1 = Q6_Vw_vsub_VwVw(v_rcp, d1);
    HVX_Vector i2 = Q6_Vw_vsub_VwVw(v_rcp, d2), i3 = Q6_Vw_vsub_VwVw(v_rcp, d3);
    i0 = Q6_Vsf_vmpy_VsfVsf(i0, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d0, i0)));
    i1 = Q6_Vsf_vmpy_VsfVsf(i1, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d1, i1)));
    i2 = Q6_Vsf_vmpy_VsfVsf(i2, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d2, i2)));
    i3 = Q6_Vsf_vmpy_VsfVsf(i3, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d3, i3)));
    *s0 = Q6_Vsf_vmpy_VsfVsf(n0, i0);
    *s1 = Q6_Vsf_vmpy_VsfVsf(n1, i1);
    *s2 = Q6_Vsf_vmpy_VsfVsf(n2, i2);
    *s3 = Q6_Vsf_vmpy_VsfVsf(n3, i3);
}

/* Fast Padé [3/3] HVX 32-lane FP32 sigmoid(x), <1e-5 accuracy across all x, ~2.2x faster than degree-5 exp */
static inline HVX_Vector hvx_fast_sigmoid_sf_fast(HVX_Vector x) {
    const HVX_Vector v_lo  = Q6_V_vsplat_R((int32_t)0xc1a00000u); /* -20.0f */
    const HVX_Vector v_hi  = Q6_V_vsplat_R((int32_t)0x41a00000u); /* +20.0f */
    const HVX_Vector v_hl2 = Q6_V_vsplat_R((int32_t)0x3f38aa3bu); /* 0.5*log2(e) */
    const HVX_Vector v_c0  = Q6_V_vsplat_R((int32_t)0x3fb8aa3bu); /* log2(e) */
    const HVX_Vector v_c1  = Q6_V_vsplat_R((int32_t)0x3d009076u); /* 0.03138777 */
    const HVX_Vector v_c2  = Q6_V_vsplat_R((int32_t)0x3e8d74bdu); /* 0.276281267 */
    const HVX_Vector v_two = Q6_V_vsplat_R((int32_t)0x40000000u); /* 2.0f */
    const HVX_Vector v_rcp = Q6_V_vsplat_R((int32_t)0x7ef311c2u);

    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, v_lo), v_hi);
    HVX_Vector v  = Q6_Vsf_vmpy_VsfVsf(x, v_hl2);
    HVX_Vector k  = Q6_Vw_equals_Vsf(v);
    HVX_Vector r  = Q6_Vsf_vsub_VsfVsf(v, Q6_Vsf_equals_Vw(k));
    HVX_Vector rr = Q6_Vsf_vmpy_VsfVsf(r, r);
    HVX_Vector v1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(rr, v_c2), v_c0);
    HVX_Vector v2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r, v_c1), rr), r);
    HVX_Vector v3 = Q6_Vw_vadd_VwVw(Q6_Vsf_vadd_VsfVsf(v1, v2), Q6_Vw_vasl_VwR(k, 24));
    HVX_Vector v5 = Q6_Vsf_vsub_VsfVsf(v3, Q6_Vsf_vsub_VsfVsf(v2, v1));

    HVX_Vector inv = Q6_Vw_vsub_VwVw(v_rcp, v5);
    inv = Q6_Vsf_vmpy_VsfVsf(inv, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(v5, inv)));
    inv = Q6_Vsf_vmpy_VsfVsf(inv, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(v5, inv)));
    return Q6_Vsf_vmpy_VsfVsf(v3, inv);
}

static inline void hmx_dma_fill_link(hvx_dma_desc0_t *desc, hvx_dma_desc0_t *next,
                                     const void *src, void *dst, uint32_t len, uint32_t bypass) {
    desc->d.next      = next ? (void *)&next->d : 0;
    desc->d.length    = len & 0xffffffu;
    desc->d.desctype  = HEXAGON_UDMA_DESC_DESCTYPE_TYPE0;
    desc->d.dstcomp   = HEXAGON_UDMA_DESC_COMP_NONE;
    desc->d.srccomp   = HEXAGON_UDMA_DESC_COMP_NONE;
    desc->d.dstbypass = HEXAGON_UDMA_DESC_BYPASS_OFF;
    desc->d.srcbypass = bypass ? HEXAGON_UDMA_DESC_BYPASS_ON : HEXAGON_UDMA_DESC_BYPASS_OFF;
    desc->d.order     = HEXAGON_UDMA_DESC_ORDER_NOORDER;
    desc->d.dstate    = HEXAGON_UDMA_DESC_DSTATE_INCOMPLETE;
    desc->d.src       = (void *)src;
    desc->d.dst       = dst;
    __asm__ volatile("dccleana(%0)" :: "r"(desc) : "memory");
}

static inline int hmx_f16_chunk_ng(int c) {
    if (g_hmx_f16_job.hc_fuse) return 4;
    int rem = g_hmx_f16_job.ng_tot - c * 32;
    return (rem > 32) ? 32 : rem;
}

/* Pass 1: Per-token exact power-of-2 dynamic scaling (max|x_scaled| in [1, 2)). */
static void hmx_f16_xscale(int tid) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int B = g_hmx_f16_job.B;
    const int K = g_hmx_f16_job.K;
    const int x_fp16 = g_hmx_f16_job.x_is_fp16;
    const uint16_t *x_idx = g_hmx_f16_job.x_idx;

    if (tid == 0) {
        int b_pad = g_hmx_f16_job.nbt * 32;
        for (int b = B; b < b_pad; b++) {
            sc->x_scale[b]     = 0.0f;
            sc->x_inv_scale[b] = 0.0f;
            sc->x_inv_hf[b]    = 0x0000u;
        }
    }

    for (int b = tid; b < B; b += N_HVX_THREADS) {
        const size_t sb = x_idx ? (size_t)x_idx[b] : (size_t)b;
        float ma = 0.0f;
        if (x_fp16) {
            const uint16_t *xb = (const uint16_t *)g_hmx_f16_job.x_base + sb * (size_t)K;
            HVX_Vector vm = Q6_V_vzero();
            for (int k = 0; k < K; k += 64) {
                HVX_Vector v = *(const hvx_u32i *)(xb + k);
                vm = Q6_Vhf_vmax_VhfVhf(vm, Q6_Vhf_vabs_Vhf(v));
            }
            HVX_VectorPair pf = hvx_f16_to_f32_shuff(vm);
            ma = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(pf), Q6_V_hi_W(pf)));
        } else {
            const float *xb = (const float *)g_hmx_f16_job.x_base + sb * (size_t)K;
            HVX_Vector vm0 = Q6_V_vzero(), vm1 = Q6_V_vzero();
            for (int k = 0; k < K; k += 64) {
                HVX_Vector v0 = *(const hvx_u32i *)(xb + k);
                HVX_Vector v1 = *(const hvx_u32i *)(xb + k + 32);
                vm0 = Q6_Vsf_vmax_VsfVsf(vm0, Q6_Vsf_vabs_Vsf(v0));
                vm1 = Q6_Vsf_vmax_VsfVsf(vm1, Q6_Vsf_vabs_Vsf(v1));
            }
            ma = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(vm0, vm1));
        }

        if (ma > 1e-12f) {
            union { float f; uint32_t u; } um, us, ui;
            um.f = ma;
            int e = (int)((um.u >> 23) & 0xffu) - 127; /* ma in [2^e, 2^(e+1)) */
            if (x_fp16) {
                if (e >  14) e =  14;
                if (e < -14) e = -14;
                sc->x_inv_hf[b] = (uint16_t)((15 - e) << 10); /* exact normal FP16 2^-e */
            }
            us.u = (uint32_t)(127 + e) << 23; /* 2^e */
            ui.u = (uint32_t)(127 - e) << 23; /* 2^-e */
            sc->x_scale[b]     = us.f;
            sc->x_inv_scale[b] = ui.f;
        } else {
            sc->x_scale[b]     = 1.0f;
            sc->x_inv_scale[b] = 0.0f;
            sc->x_inv_hf[b]    = 0x0000u;
        }
    }
}

/* Pass 2: Scale + convert + 32x32 vshuff transpose X into VTCM HMX [bt][g] tiles (0 vscatter bank conflicts!). */
static void hmx_f16_pack_x(int tid) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int B      = g_hmx_f16_job.B;
    const int K      = g_hmx_f16_job.K;
    const int nbt    = g_hmx_f16_job.nbt;
    const int ng_tot = g_hmx_f16_job.ng_tot;
    const int x_fp16 = g_hmx_f16_job.x_is_fp16;
    const int ev_od  = g_hmx_f16_job.x_even_odd;
    const uint16_t *x_idx = g_hmx_f16_job.x_idx;
    const HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector *tmp = sc->tr_tmp[tid];
    const int total_tiles = nbt * ng_tot;

    for (int t = tid; t < total_tiles; t += N_HVX_THREADS) {
        int nt = t + N_HVX_THREADS;
        if (!x_idx && nt < total_tiles) {
            int nbt_i = nt / ng_tot, ng_i = nt - nbt_i * ng_tot;
            int nb0 = nbt_i * 32;
            int nlim = B - nb0; if (nlim > 32) nlim = 32;
            uint32_t w_b = x_fp16 ? 128u : 256u;
            uint32_t s_b = (uint32_t)K * (x_fp16 ? 2u : 4u);
            const uint8_t *np = (const uint8_t *)g_hmx_f16_job.x_base + (size_t)nb0 * s_b + (size_t)ng_i * w_b;
            hex_l2fetch(np, w_b, s_b, (uint32_t)nlim);
        }
        int bt = t / ng_tot;
        int g  = t - bt * ng_tot;
        int b0 = bt * 32;
        HVX_Vector *tile_base = (HVX_Vector *)hmx_f16_x_ptr(bt, g);
        const size_t g_koff = (size_t)g * 64u;

        if (x_fp16) {
            const uint16_t *xb_base = (const uint16_t *)g_hmx_f16_job.x_base;
            for (int lb = 0; lb < 32; lb++) {
                int b = b0 + lb;
                if (b < B) {
                    size_t sb = x_idx ? (size_t)x_idx[b] : (size_t)b;
                    HVX_Vector vh = *(const hvx_u32i *)(xb_base + sb * (size_t)K + g_koff);
                    uint16_t ih = sc->x_inv_hf[b];
                    if (ih != 0x3c00u) {
                        vh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh, Q6_Vh_vsplat_R(ih)));
                    }
                    if (ev_od) vh = Q6_Vh_vdeal_Vh(vh);
                    tmp[lb] = vh;
                } else {
                    tmp[lb] = vzero;
                }
            }
        } else {
            const float *xb_base = (const float *)g_hmx_f16_job.x_base;
            for (int lb = 0; lb < 32; lb++) {
                int b = b0 + lb;
                if (b < B) {
                    size_t sb = x_idx ? (size_t)x_idx[b] : (size_t)b;
                    const float *xp = xb_base + sb * (size_t)K + g_koff;
                    union { float f; int32_t i; } ui;
                    ui.f = sc->x_inv_scale[b];
                    HVX_Vector vinv = Q6_V_vsplat_R(ui.i);
                    HVX_Vector f0 = Q6_Vsf_vmpy_VsfVsf(*(const hvx_u32i *)(xp +  0), vinv);
                    HVX_Vector f1 = Q6_Vsf_vmpy_VsfVsf(*(const hvx_u32i *)(xp + 32), vinv);
                    if (ev_od) {
                        HVX_VectorPair d = Q6_W_vdeal_VVR(f1, f0, -4);
                        tmp[lb] = hvx_f32_to_f16(Q6_V_lo_W(d), Q6_V_hi_W(d));
                    } else {
                        tmp[lb] = hvx_f32_to_f16(f0, f1);
                    }
                } else {
                    tmp[lb] = vzero;
                }
            }
        }
        hvx_transpose_32x32_w(tmp, tile_base);
    }
}

/* Helper: load up to 32 BF16 values for row r & r+1, boost by 16.0f, pack into interleaved FP16 pairs. */
static inline void hmx_f16_load_sb_pairs(const uint16_t *p0, const uint16_t *p1, int cnt,
                                         int safe_128, uint32_t *out_pairs) {
    const HVX_Vector vboost = Q6_V_vsplat_R((int32_t)0x41800000u); /* 16.0f */
    HVX_Vector sf0, sf1;
    if (cnt == 32 && safe_128) {
        sf0 = hvx_load_32_bf16_as_sf(p0);
        sf1 = hvx_load_32_bf16_as_sf(p1);
    } else {
        uint16_t t0[64] __attribute__((aligned(128)));
        uint16_t t1[64] __attribute__((aligned(128)));
        *(HVX_Vector *)t0 = Q6_V_vzero();
        *(HVX_Vector *)t1 = Q6_V_vzero();
        for (int i = 0; i < cnt; i++) { t0[i] = p0[i]; t1[i] = p1[i]; }
        sf0 = hvx_load_32_bf16_as_sf(t0);
        sf1 = hvx_load_32_bf16_as_sf(t1);
    }
    sf0 = Q6_Vsf_vmpy_VsfVsf(sf0, vboost);
    sf1 = Q6_Vsf_vmpy_VsfVsf(sf1, vboost);
    *(HVX_Vector *)out_pairs = hvx_f32_to_f16_shuff(sf0, sf1);
}

/* Fast batch-load of all 32 rows x 4 BF16 scales/biases (128 BF16 = 2 HVX loads -> 64 uint32 pairs!) */
static inline void hmx_f16_load_sb4_all32(const uint16_t *p, uint32_t *out64) {
    const HVX_Vector vboost = Q6_V_vsplat_R((int32_t)0x41800000u); /* 16.0f */
    /* p has 32 rows x 4 BF16 = 128 BF16: row 0..15 in first 64 BF16, row 16..31 in next 64 BF16.
     * Convert each 64 BF16 -> 64 FP16*16 -> deinterleave even/odd rows (r, r+1) into uint32 pairs! */
    for (int half = 0; half < 2; half++) {
        HVX_Vector lo, hi;
        hvx_load_64_bf16_as_2sf(p + half * 64, &lo, &hi);
        HVX_Vector h64 = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(lo, vboost), Q6_Vsf_vmpy_VsfVsf(hi, vboost));
        /* h64 holds 16 rows x 4 FP16 (64 bytes = 8 rows per half-vector).
         * Each pair of adjacent rows (2k, 2k+1) sits at 8B offsets (2k)*8 and (2k+1)*8.
         * Use vdeal(-8) to separate even rows (lo) and odd rows (hi), then vshuff(-2) to interleave FP16 pairs! */
        HVX_VectorPair eo = Q6_W_vdeal_VVR(h64, h64, -8); /* lo: 8 even rows (64B) dup, hi: 8 odd rows (64B) dup */
        /* Wait: vdeal_VVR(v1, v0, -8) takes 128B+128B -> lo gets even 8B chunks from v0 then v1, hi gets odd 8B chunks!
         * So lo[0..63] = even rows 0,2,4,6,8,10,12,14 (32 FP16), hi[0..63] = odd rows 1,3,5,7,9,11,13,15 (32 FP16)!
         * Now vshuff_VVR(hi, lo, -2) interleaves 2B FP16 elements: lo_out = 32 interleaved uint32 pairs! */
        HVX_VectorPair pairs = Q6_W_vshuff_VVR(Q6_V_hi_W(eo), Q6_V_lo_W(eo), -2);
        *(HVX_Vector *)(out64 + half * 32) = Q6_V_lo_W(pairs);
    }
}

/* Fast batch-load of all 32 rows x 8 BF16 scales/biases (256 BF16 = 4 HVX loads -> 128 uint32 pairs!) */
static inline void hmx_f16_load_sb8_all32(const uint16_t *p, uint32_t *out128) {
    const HVX_Vector vboost = Q6_V_vsplat_R((int32_t)0x41800000u); /* 16.0f */
    for (int q = 0; q < 4; q++) {
        HVX_Vector lo, hi;
        hvx_load_64_bf16_as_2sf(p + q * 64, &lo, &hi);
        HVX_Vector h64 = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(lo, vboost), Q6_Vsf_vmpy_VsfVsf(hi, vboost));
        HVX_VectorPair eo = Q6_W_vdeal_VVR(h64, h64, -16);
        HVX_VectorPair pairs = Q6_W_vshuff_VVR(Q6_V_hi_W(eo), Q6_V_lo_W(eo), -2);
        *(HVX_Vector *)(out128 + q * 32) = Q6_V_lo_W(pairs);
    }
}

static inline void hmx_f16_store_w_q4(uint16_t *dst, HVX_Vector v, HVX_Vector vs, HVX_Vector vb,
                                      HVX_Vector mask0f) {
    HVX_Vector lo = Q6_Vhf_equals_Vh(Q6_V_vand_VV(v, mask0f));
    HVX_Vector hi = Q6_Vhf_equals_Vh(Q6_Vuh_vlsr_VuhR(v, 4));
    *(HVX_Vector *)dst        = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(lo, vs), vb));
    *(HVX_Vector *)(dst+1024) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(hi, vs), vb));
}

static void hmx_f16_pack_w_q4(const uint8_t *w_ptr, const uint16_t *s_ptr, const uint16_t *z_ptr,
                              int row_vecs, int s_row_stride, int ng_here, int r_lim,
                              int do_l2f, uint16_t (*slot_w)[2048]) {
    const int nvecs_c = ng_here >> 2;
    const HVX_Vector *w = (const HVX_Vector *)w_ptr;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x000f000f);
    const uint32_t f_w = (uint32_t)nvecs_c * 128u;
    const uint32_t f_s = (uint32_t)row_vecs * 128u;
    uint32_t s_p[32] __attribute__((aligned(128)));
    uint32_t b_p[32] __attribute__((aligned(128)));

    if (do_l2f) {
        hex_l2fetch(s_ptr, (uint32_t)(ng_here * 2), (uint32_t)(s_row_stride * 2), (uint32_t)r_lim);
        hex_l2fetch(z_ptr, (uint32_t)(ng_here * 2), (uint32_t)(s_row_stride * 2), (uint32_t)r_lim);
    }

    if (ng_here == 4 && s_row_stride == 4 && r_lim == 32) {
        uint32_t sp64[64] __attribute__((aligned(128)));
        uint32_t bp64[64] __attribute__((aligned(128)));
        hmx_f16_load_sb4_all32(s_ptr, sp64);
        hmx_f16_load_sb4_all32(z_ptr, bp64);
        for (int r = 0; r < 32; r += 2) {
            if (do_l2f && r + 4 < 32) hex_l2fetch(w + (r + 4) * row_vecs, f_w, f_s, 2);
            const HVX_Vector *wr0 = w + (size_t)r * row_vecs;
            const HVX_Vector *wr1 = w + (size_t)(r + 1) * row_vecs;
            const uint32_t *sp = sp64 + (r >> 1) * 4;
            const uint32_t *bp = bp64 + (r >> 1) * 4;
            HVX_VectorPair v  = Q6_W_vshuff_VVR(wr1[0], wr0[0], -1);
            HVX_VectorPair lo = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(v));
            HVX_VectorPair hi = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(v));
            hmx_f16_store_w_q4(slot_w[0] + r * 32, Q6_V_lo_W(lo), Q6_V_vsplat_R((int32_t)sp[0]), Q6_V_vsplat_R((int32_t)bp[0]), mask0f);
            hmx_f16_store_w_q4(slot_w[1] + r * 32, Q6_V_hi_W(lo), Q6_V_vsplat_R((int32_t)sp[1]), Q6_V_vsplat_R((int32_t)bp[1]), mask0f);
            hmx_f16_store_w_q4(slot_w[2] + r * 32, Q6_V_lo_W(hi), Q6_V_vsplat_R((int32_t)sp[2]), Q6_V_vsplat_R((int32_t)bp[2]), mask0f);
            hmx_f16_store_w_q4(slot_w[3] + r * 32, Q6_V_hi_W(hi), Q6_V_vsplat_R((int32_t)sp[3]), Q6_V_vsplat_R((int32_t)bp[3]), mask0f);
        }
        return;
    }
    if (ng_here == 8 && s_row_stride == 8 && r_lim == 32) {
        uint32_t sp128[128] __attribute__((aligned(128)));
        uint32_t bp128[128] __attribute__((aligned(128)));
        hmx_f16_load_sb8_all32(s_ptr, sp128);
        hmx_f16_load_sb8_all32(z_ptr, bp128);
        for (int r = 0; r < 32; r += 2) {
            if (do_l2f && r + 4 < 32) hex_l2fetch(w + (r + 4) * row_vecs, f_w, f_s, 2);
            const HVX_Vector *wr0 = w + (size_t)r * row_vecs;
            const HVX_Vector *wr1 = w + (size_t)(r + 1) * row_vecs;
            const uint32_t *sp = sp128 + (r >> 1) * 8;
            const uint32_t *bp = bp128 + (r >> 1) * 8;
            for (int j = 0; j < 2; j++) {
                HVX_VectorPair v  = Q6_W_vshuff_VVR(wr1[j], wr0[j], -1);
                HVX_VectorPair lo = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(v));
                HVX_VectorPair hi = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(v));
                int g0 = 4 * j;
                hmx_f16_store_w_q4(slot_w[g0 + 0] + r * 32, Q6_V_lo_W(lo), Q6_V_vsplat_R((int32_t)sp[g0 + 0]), Q6_V_vsplat_R((int32_t)bp[g0 + 0]), mask0f);
                hmx_f16_store_w_q4(slot_w[g0 + 1] + r * 32, Q6_V_hi_W(lo), Q6_V_vsplat_R((int32_t)sp[g0 + 1]), Q6_V_vsplat_R((int32_t)bp[g0 + 1]), mask0f);
                hmx_f16_store_w_q4(slot_w[g0 + 2] + r * 32, Q6_V_lo_W(hi), Q6_V_vsplat_R((int32_t)sp[g0 + 2]), Q6_V_vsplat_R((int32_t)bp[g0 + 2]), mask0f);
                hmx_f16_store_w_q4(slot_w[g0 + 3] + r * 32, Q6_V_hi_W(hi), Q6_V_vsplat_R((int32_t)sp[g0 + 3]), Q6_V_vsplat_R((int32_t)bp[g0 + 3]), mask0f);
            }
        }
        return;
    }

    for (int r = 0; r < r_lim; r += 2) {
        if (do_l2f && r + 4 < r_lim) hex_l2fetch(w + (r + 4) * row_vecs, f_w, f_s, 2);
        int r1 = (r + 1 < r_lim) ? (r + 1) : r;
        int safe_128 = (r + 2 < r_lim);
        hmx_f16_load_sb_pairs(s_ptr + (size_t)r * s_row_stride, s_ptr + (size_t)r1 * s_row_stride, ng_here, safe_128, s_p);
        hmx_f16_load_sb_pairs(z_ptr + (size_t)r * s_row_stride, z_ptr + (size_t)r1 * s_row_stride, ng_here, safe_128, b_p);
        const HVX_Vector *wr0 = w + (size_t)r  * row_vecs;
        const HVX_Vector *wr1 = w + (size_t)r1 * row_vecs;
        for (int j = 0; j < nvecs_c; j++) {
            HVX_VectorPair v  = Q6_W_vshuff_VVR(wr1[j], wr0[j], -1);
            HVX_VectorPair lo = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(v));
            HVX_VectorPair hi = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(v));
            int g0 = 4 * j;
            hmx_f16_store_w_q4(slot_w[g0 + 0] + r * 32, Q6_V_lo_W(lo),
                               Q6_V_vsplat_R((int32_t)s_p[g0 + 0]), Q6_V_vsplat_R((int32_t)b_p[g0 + 0]), mask0f);
            hmx_f16_store_w_q4(slot_w[g0 + 1] + r * 32, Q6_V_hi_W(lo),
                               Q6_V_vsplat_R((int32_t)s_p[g0 + 1]), Q6_V_vsplat_R((int32_t)b_p[g0 + 1]), mask0f);
            hmx_f16_store_w_q4(slot_w[g0 + 2] + r * 32, Q6_V_lo_W(hi),
                               Q6_V_vsplat_R((int32_t)s_p[g0 + 2]), Q6_V_vsplat_R((int32_t)b_p[g0 + 2]), mask0f);
            hmx_f16_store_w_q4(slot_w[g0 + 3] + r * 32, Q6_V_hi_W(hi),
                               Q6_V_vsplat_R((int32_t)s_p[g0 + 3]), Q6_V_vsplat_R((int32_t)b_p[g0 + 3]), mask0f);
        }
    }
    if (r_lim < 32) {
        HVX_Vector vz = Q6_V_vzero();
        for (int g = 0; g < ng_here; g++) {
            for (int r = (r_lim + 1) & ~1; r < 32; r += 2) {
                *(HVX_Vector *)(slot_w[g] + r * 32)        = vz;
                *(HVX_Vector *)(slot_w[g] + r * 32 + 1024) = vz;
            }
        }
    }
}

static void hmx_f16_pack_w_q8(const uint8_t *w_ptr, const uint16_t *s_ptr, const uint16_t *z_ptr,
                              int row_vecs, int s_row_stride, int ng_here, int gs, int r_lim,
                              int do_l2f, uint16_t (*slot_w)[2048]) {
    const int nvecs_c = ng_here >> 1; /* 128B per vec = 2 groups of 64 K */
    const int ns_here = (gs == 128) ? (ng_here >> 1) : ng_here;
    const HVX_Vector *w = (const HVX_Vector *)w_ptr;
    const uint32_t f_w = (uint32_t)nvecs_c * 128u;
    const uint32_t f_s = (uint32_t)row_vecs * 128u;
    uint32_t s_p[32] __attribute__((aligned(128)));
    uint32_t b_p[32] __attribute__((aligned(128)));

    if (do_l2f) {
        hex_l2fetch(s_ptr, (uint32_t)(ns_here * 2), (uint32_t)(s_row_stride * 2), (uint32_t)r_lim);
        hex_l2fetch(z_ptr, (uint32_t)(ns_here * 2), (uint32_t)(s_row_stride * 2), (uint32_t)r_lim);
    }

    for (int r = 0; r < r_lim; r += 2) {
        if (do_l2f && r + 4 < r_lim) hex_l2fetch(w + (r + 4) * row_vecs, f_w, f_s, 2);
        int r1 = (r + 1 < r_lim) ? (r + 1) : r;
        int safe_128 = (r + 2 < r_lim);
        hmx_f16_load_sb_pairs(s_ptr + (size_t)r * s_row_stride, s_ptr + (size_t)r1 * s_row_stride, ns_here, safe_128, s_p);
        hmx_f16_load_sb_pairs(z_ptr + (size_t)r * s_row_stride, z_ptr + (size_t)r1 * s_row_stride, ns_here, safe_128, b_p);
        const HVX_Vector *wr0 = w + (size_t)r  * row_vecs;
        const HVX_Vector *wr1 = w + (size_t)r1 * row_vecs;
        for (int j = 0; j < nvecs_c; j++) {
            HVX_VectorPair v  = Q6_W_vshuff_VVR(wr1[j], wr0[j], -1);
            HVX_VectorPair u0 = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(v));
            HVX_VectorPair u1 = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(v));
            int g0 = 2 * j;
            int si0 = (gs == 128) ? j : g0;
            int si1 = (gs == 128) ? j : (g0 + 1);
            HVX_Vector vs0 = Q6_V_vsplat_R((int32_t)s_p[si0]), vb0 = Q6_V_vsplat_R((int32_t)b_p[si0]);
            HVX_Vector vs1 = Q6_V_vsplat_R((int32_t)s_p[si1]), vb1 = Q6_V_vsplat_R((int32_t)b_p[si1]);
            *(HVX_Vector *)(slot_w[g0    ] + r * 32)        = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(u0)), vs0), vb0));
            *(HVX_Vector *)(slot_w[g0    ] + r * 32 + 1024) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(u0)), vs0), vb0));
            *(HVX_Vector *)(slot_w[g0 + 1] + r * 32)        = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(u1)), vs1), vb1));
            *(HVX_Vector *)(slot_w[g0 + 1] + r * 32 + 1024) = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(u1)), vs1), vb1));
        }
    }
    if (r_lim < 32) {
        HVX_Vector vz = Q6_V_vzero();
        for (int g = 0; g < ng_here; g++) {
            for (int r = (r_lim + 1) & ~1; r < 32; r += 2) {
                *(HVX_Vector *)(slot_w[g] + r * 32)        = vz;
                *(HVX_Vector *)(slot_w[g] + r * 32 + 1024) = vz;
            }
        }
    }
}

static void hmx_f16_pack_w_bf16(const uint8_t *w_ptr, int row_vecs, int ng_here, int r_lim,
                                int do_l2f, uint16_t (*slot_w)[2048]) {
    const HVX_Vector *w = (const HVX_Vector *)w_ptr;
    const HVX_Vector vboost = Q6_V_vsplat_R((int32_t)0x41800000u); /* 16.0f */
    const uint32_t f_w = (uint32_t)ng_here * 128u;
    const uint32_t f_s = (uint32_t)row_vecs * 128u;

    for (int r = 0; r < r_lim; r += 2) {
        if (do_l2f && r + 4 < r_lim) hex_l2fetch(w + (r + 4) * row_vecs, f_w, f_s, 2);
        int r1 = (r + 1 < r_lim) ? (r + 1) : r;
        const uint16_t *wr0 = (const uint16_t *)(w + (size_t)r  * row_vecs);
        const uint16_t *wr1 = (const uint16_t *)(w + (size_t)r1 * row_vecs);
        for (int g = 0; g < ng_here; g++) {
            HVX_Vector lo0, hi0, lo1, hi1;
            hvx_load_64_bf16_as_2sf(wr0 + g * 64, &lo0, &hi0);
            hvx_load_64_bf16_as_2sf(wr1 + g * 64, &lo1, &hi1);
            *(HVX_Vector *)(slot_w[g] + r * 32)        = hvx_f32_to_f16_shuff(Q6_Vsf_vmpy_VsfVsf(lo0, vboost),
                                                                              Q6_Vsf_vmpy_VsfVsf(lo1, vboost));
            *(HVX_Vector *)(slot_w[g] + r * 32 + 1024) = hvx_f32_to_f16_shuff(Q6_Vsf_vmpy_VsfVsf(hi0, vboost),
                                                                              Q6_Vsf_vmpy_VsfVsf(hi1, vboost));
        }
    }
    if (r_lim < 32) {
        HVX_Vector vz = Q6_V_vzero();
        for (int g = 0; g < ng_here; g++) {
            for (int r = (r_lim + 1) & ~1; r < 32; r += 2) {
                *(HVX_Vector *)(slot_w[g] + r * 32)        = vz;
                *(HVX_Vector *)(slot_w[g] + r * 32 + 1024) = vz;
            }
        }
    }
}

/* Dequantize one 32-row tile (ng_here groups) from tile32 layout [tile][group][1152B] into HMX FP16 slot_w.
 * Bit-identical to hmx_f16_pack_w_q4 on the same Q4 matrix! */
static inline void hmx_f16_emit_4rows_t32(uint16_t *slot_g, HVX_Vector v4, int r0,
                                          const uint32_t *s_p, const uint32_t *b_p, HVX_Vector mask0f) {
    HVX_Vector vrot = Q6_V_vror_VR(v4, 32);
    HVX_VectorPair d = Q6_W_vshuff_VVR(vrot, v4, -1);
    HVX_VectorPair u0 = Q6_Wuh_vunpack_Vub(Q6_V_lo_W(d));
    HVX_VectorPair u1 = Q6_Wuh_vunpack_Vub(Q6_V_hi_W(d));
    int q0 = r0 >> 1;
    hmx_f16_store_w_q4(slot_g + r0 * 32,       Q6_V_lo_W(u0), Q6_V_vsplat_R((int32_t)s_p[q0]),     Q6_V_vsplat_R((int32_t)b_p[q0]),     mask0f);
    hmx_f16_store_w_q4(slot_g + (r0 + 2) * 32, Q6_V_lo_W(u1), Q6_V_vsplat_R((int32_t)s_p[q0 + 1]), Q6_V_vsplat_R((int32_t)b_p[q0 + 1]), mask0f);
}

static void hmx_f16_pack_w_q4_tile32(const uint8_t *t32_ptr, int ng_here, int do_l2f, uint16_t (*slot_w)[2048]) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x000f000f);
    const HVX_Vector vboost = Q6_V_vsplat_R((int32_t)0x41800000u); /* 16.0f */
    uint32_t sb_u32[32] __attribute__((aligned(128)));
    if (do_l2f) {
        uint32_t sz = (uint32_t)ng_here * Q4_T32_GRP_BYTES;
        if (sz > 65535u) sz = 65535u;
        hex_l2fetch(t32_ptr, sz, sz, 1u);
    }
    for (int g = 0; g < ng_here; g++) {
        const HVX_Vector *wp = (const HVX_Vector *)(t32_ptr + (size_t)g * Q4_T32_GRP_BYTES);
        HVX_VectorPair up = Q6_Wuw_vunpack_Vuh(wp[8]);
        HVX_Vector s_sf = Q6_Vsf_vmpy_VsfVsf(Q6_Vw_vasl_VwR(Q6_V_lo_W(up), 16), vboost);
        HVX_Vector b_sf = Q6_Vsf_vmpy_VsfVsf(Q6_Vw_vasl_VwR(Q6_V_hi_W(up), 16), vboost);
        *(HVX_Vector *)sb_u32 = hvx_f32_to_f16(s_sf, b_sf);
        const uint32_t *s_p = sb_u32;
        const uint32_t *b_p = sb_u32 + 16;

        HVX_VectorPair a0 = Q6_W_vshuff_VVR(wp[1], wp[0], -4);
        HVX_VectorPair a1 = Q6_W_vshuff_VVR(wp[3], wp[2], -4);
        HVX_VectorPair a2 = Q6_W_vshuff_VVR(wp[5], wp[4], -4);
        HVX_VectorPair a3 = Q6_W_vshuff_VVR(wp[7], wp[6], -4);

        HVX_VectorPair b0 = Q6_W_vshuff_VVR(Q6_V_lo_W(a1), Q6_V_lo_W(a0), -8);
        HVX_VectorPair b1 = Q6_W_vshuff_VVR(Q6_V_lo_W(a3), Q6_V_lo_W(a2), -8);
        HVX_VectorPair c0 = Q6_W_vshuff_VVR(Q6_V_lo_W(b1), Q6_V_lo_W(b0), -16);
        HVX_VectorPair c1 = Q6_W_vshuff_VVR(Q6_V_hi_W(b1), Q6_V_hi_W(b0), -16);
        hmx_f16_emit_4rows_t32(slot_w[g], Q6_V_lo_W(c0),  0, s_p, b_p, mask0f);
        hmx_f16_emit_4rows_t32(slot_w[g], Q6_V_hi_W(c0),  4, s_p, b_p, mask0f);
        hmx_f16_emit_4rows_t32(slot_w[g], Q6_V_lo_W(c1),  8, s_p, b_p, mask0f);
        hmx_f16_emit_4rows_t32(slot_w[g], Q6_V_hi_W(c1), 12, s_p, b_p, mask0f);

        HVX_VectorPair b2 = Q6_W_vshuff_VVR(Q6_V_hi_W(a1), Q6_V_hi_W(a0), -8);
        HVX_VectorPair b3 = Q6_W_vshuff_VVR(Q6_V_hi_W(a3), Q6_V_hi_W(a2), -8);
        HVX_VectorPair c2 = Q6_W_vshuff_VVR(Q6_V_lo_W(b3), Q6_V_lo_W(b2), -16);
        HVX_VectorPair c3 = Q6_W_vshuff_VVR(Q6_V_hi_W(b3), Q6_V_hi_W(b2), -16);
        hmx_f16_emit_4rows_t32(slot_w[g], Q6_V_lo_W(c2), 16, s_p, b_p, mask0f);
        hmx_f16_emit_4rows_t32(slot_w[g], Q6_V_hi_W(c2), 20, s_p, b_p, mask0f);
        hmx_f16_emit_4rows_t32(slot_w[g], Q6_V_lo_W(c3), 24, s_p, b_p, mask0f);
        hmx_f16_emit_4rows_t32(slot_w[g], Q6_V_hi_W(c3), 28, s_p, b_p, mask0f);
    }
}

/* Kick off async User DMA for a single-chunk full 32-row tile into dma_raw[worker][buf]. */
static hvx_dma_desc0_t *hmx_f16_dma_start_tile(int worker, int buf, int tile) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int K      = g_hmx_f16_job.K;
    const int ng_tot = g_hmx_f16_job.ng_tot;
    const int w_bits = g_hmx_f16_job.w_bits;
    const int gs     = g_hmx_f16_job.gs;
    uint8_t *dst     = sc->dma_raw[worker][buf];
    hvx_dma_desc0_t *d = g_hmx_dma_descs[worker][buf];

    if (w_bits == 4 && g_hmx_f16_job.w_tile32) {
        uint32_t t_sz = (uint32_t)ng_tot * Q4_T32_GRP_BYTES;
        const uint8_t *src = g_hmx_f16_job.w_base + (size_t)tile * t_sz;
        hmx_dma_fill_link(&d[0], 0, src, dst, t_sz, 1u);
        Q6_dmstart_A(&d[0].d);
        return &d[0];
    }
    if (w_bits == 16) {
        uint32_t w_sz = 32u * (uint32_t)K * 2u;
        const uint8_t *src_w = g_hmx_f16_job.w_base + (size_t)tile * w_sz;
        hmx_dma_fill_link(&d[0], 0, src_w, dst, w_sz, 1u);
        Q6_dmstart_A(&d[0].d);
        return &d[0];
    }
    uint32_t w_sz  = (w_bits == 4) ? (32u * (uint32_t)(K >> 1)) : (32u * (uint32_t)K);
    uint32_t ns    = (w_bits == 8 && gs == 128) ? (uint32_t)(ng_tot >> 1) : (uint32_t)ng_tot;
    uint32_t sb_sz = 32u * ns * 2u;
    uint32_t s_off = (w_sz + 127u) & ~127u;
    uint32_t b_off = s_off + ((sb_sz + 127u) & ~127u);
    const uint8_t *src_w = g_hmx_f16_job.w_base + (size_t)tile * w_sz;
    const uint8_t *src_s = (const uint8_t *)g_hmx_f16_job.s_base + (size_t)tile * sb_sz;
    const uint8_t *src_b = (const uint8_t *)g_hmx_f16_job.z_base + (size_t)tile * sb_sz;
    hmx_dma_fill_link(&d[2], 0,     src_b, dst + b_off, sb_sz, 1u);
    hmx_dma_fill_link(&d[1], &d[2], src_s, dst + s_off, sb_sz, 1u);
    hmx_dma_fill_link(&d[0], &d[1], src_w, dst,         w_sz,  1u);
    Q6_dmstart_A(&d[0].d);
    return &d[2];
}

static void hmx_f16_pack_w_tile(int tile, int c, const uint8_t *dma_buf, uint16_t (*slot_w)[2048]) {
    const int K       = g_hmx_f16_job.K;
    const int M       = g_hmx_f16_job.M;
    const int ng_tot  = g_hmx_f16_job.ng_tot;
    const int ng_here = hmx_f16_chunk_ng(c);
    const int w_bits  = g_hmx_f16_job.w_bits;
    const int gs      = g_hmx_f16_job.gs;
    const int hc_fuse = g_hmx_f16_job.hc_fuse;
    const int w_tile  = hc_fuse ? (c * 64 + tile) : tile;
    const int g0      = hc_fuse ? 0 : (c * 32);
    int r_lim = hc_fuse ? 32 : (M - tile * 32);
    if (r_lim > 32) r_lim = 32;

    if (dma_buf) {
        if (w_bits == 4 && g_hmx_f16_job.w_tile32) {
            hmx_f16_pack_w_q4_tile32(dma_buf, ng_here, 0, slot_w);
        } else if (w_bits == 4) {
            uint32_t w_sz = 32u * (uint32_t)(K >> 1);
            uint32_t sb_sz = 32u * (uint32_t)ng_tot * 2u;
            uint32_t s_off = (w_sz + 127u) & ~127u;
            uint32_t b_off = s_off + ((sb_sz + 127u) & ~127u);
            hmx_f16_pack_w_q4(dma_buf, (const uint16_t *)(dma_buf + s_off), (const uint16_t *)(dma_buf + b_off),
                              K >> 8, ng_tot, ng_here, 32, 0, slot_w);
        } else if (w_bits == 8) {
            uint32_t w_sz = 32u * (uint32_t)K;
            uint32_t ns   = (gs == 128) ? (uint32_t)(ng_tot >> 1) : (uint32_t)ng_tot;
            uint32_t sb_sz = 32u * ns * 2u;
            uint32_t s_off = (w_sz + 127u) & ~127u;
            uint32_t b_off = s_off + ((sb_sz + 127u) & ~127u);
            hmx_f16_pack_w_q8(dma_buf, (const uint16_t *)(dma_buf + s_off), (const uint16_t *)(dma_buf + b_off),
                              K >> 7, (int)ns, ng_here, gs, 32, 0, slot_w);
        } else {
            hmx_f16_pack_w_bf16(dma_buf, K >> 6, ng_here, 32, 0, slot_w);
        }
        return;
    }

    if (w_bits == 4 && g_hmx_f16_job.w_tile32) {
        if (hc_fuse && !g_hmx_f16_job.hc_hn_fp16) {
            hex_l2fetch((const float *)g_hmx_f16_job.hc_hn + (size_t)c * Q4_D + (size_t)(tile << 5),
                        128u, 32768u, (uint32_t)g_hmx_f16_job.B);
        }
        const uint8_t *tp = g_hmx_f16_job.w_base + ((size_t)w_tile * (size_t)ng_tot + (size_t)g0) * Q4_T32_GRP_BYTES;
        hmx_f16_pack_w_q4_tile32(tp, ng_here, 1, slot_w);
    } else if (w_bits == 4) {
        if (hc_fuse && !g_hmx_f16_job.hc_hn_fp16) {
            hex_l2fetch((const float *)g_hmx_f16_job.hc_hn + (size_t)c * Q4_D + (size_t)(tile << 5),
                        128u, 32768u, (uint32_t)g_hmx_f16_job.B);
        }
        int row_vecs = K >> 8;
        const uint8_t  *wp = g_hmx_f16_job.w_base + ((size_t)w_tile * 32u * (size_t)row_vecs + (size_t)(g0 >> 2)) * 128u;
        const uint16_t *sp = g_hmx_f16_job.s_base + (size_t)w_tile * 32u * (size_t)ng_tot + (size_t)g0;
        const uint16_t *zp = g_hmx_f16_job.z_base + (size_t)w_tile * 32u * (size_t)ng_tot + (size_t)g0;
        hmx_f16_pack_w_q4(wp, sp, zp, row_vecs, ng_tot, ng_here, r_lim, 1, slot_w);
    } else if (w_bits == 8) {
        int row_vecs = K >> 7;
        int ns_tot   = (gs == 128) ? (ng_tot >> 1) : ng_tot;
        int s_g0     = (gs == 128) ? (g0 >> 1) : g0;
        const uint8_t  *wp = g_hmx_f16_job.w_base + ((size_t)w_tile * 32u * (size_t)row_vecs + (size_t)(g0 >> 1)) * 128u;
        const uint16_t *sp = g_hmx_f16_job.s_base + (size_t)w_tile * 32u * (size_t)ns_tot + (size_t)s_g0;
        const uint16_t *zp = g_hmx_f16_job.z_base + (size_t)w_tile * 32u * (size_t)ns_tot + (size_t)s_g0;
        hmx_f16_pack_w_q8(wp, sp, zp, row_vecs, ns_tot, ng_here, gs, r_lim, 1, slot_w);
    } else {
        int row_vecs = K >> 6;
        const uint8_t *wp = g_hmx_f16_job.w_base + ((size_t)w_tile * 32u * (size_t)row_vecs + (size_t)g0) * 128u;
        hmx_f16_pack_w_bf16(wp, row_vecs, ng_here, r_lim, 1, slot_w);
    }
}

static void hmx_f16_consume_chunk(int worker, int tile, int c, int idx, unsigned tag) {
    if (hmx_f16_wait_eq(&hmx_done[idx], tag) != 0) return;
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int nchunks = g_hmx_f16_job.nchunks;
    const int ntiles  = g_hmx_f16_job.ntiles;
    const int M       = g_hmx_f16_job.M;
    const int B       = g_hmx_f16_job.B;
    const int nbt     = g_hmx_f16_job.nbt;
    const int y_fp16  = g_hmx_f16_job.y_is_fp16;
    const int hc_fuse = g_hmx_f16_job.hc_fuse;
    int r_lim = hc_fuse ? 32 : (M - tile * 32);
    if (r_lim > 32) r_lim = 32;
    HVX_Vector *tmp = sc->tr_tmp[worker];

    if (hc_fuse && !g_hmx_f16_job.hc_hn_fp16) {
        hex_l2fetch((const float *)g_hmx_f16_job.hc_hn + (size_t)c * Q4_D + (size_t)(tile << 5),
                    128u, 32768u, (uint32_t)B);
    }

    for (int bt = 0; bt < nbt; bt++) {
        const HVX_Vector *src = (const HVX_Vector *)sc->slot_y[idx][bt];
        HVX_Vector *acc = sc->chunk_acc[worker][bt];
        if (hc_fuse || c == 0) {
            for (int r = 0; r < r_lim; r += 2) {
                HVX_VectorPair p = hvx_f16_to_f32_shuff(src[r >> 1]);
                acc[r]     = Q6_V_lo_W(p);
                acc[r + 1] = Q6_V_hi_W(p);
            }
        } else {
            for (int r = 0; r < r_lim; r += 2) {
                HVX_VectorPair p = hvx_f16_to_f32_shuff(src[r >> 1]);
                acc[r]     = Q6_Vsf_vadd_VsfVsf(acc[r],     Q6_V_lo_W(p));
                acc[r + 1] = Q6_Vsf_vadd_VsfVsf(acc[r + 1], Q6_V_hi_W(p));
            }
        }
        if (!hc_fuse && c != nchunks - 1) continue;

        for (int r = r_lim; r < 32; r++) acc[r] = Q6_V_vzero();

        /* Rescale each row by per-token x_scale[bt*32 .. bt*32+31] (bias_1_16 already cancelled 16x W_BOOST!) */
        HVX_Vector v_xsc = *(const HVX_Vector *)(sc->x_scale + bt * 32);
        for (int r = 0; r < 32; r++) acc[r] = Q6_Vsf_vmpy_VsfVsf(acc[r], v_xsc);

        /* 5-stage 32x32 FP32 transpose: row-major -> token-major (result in `in` = tmp[0..31]). */
        HVX_Vector *in = acc, *out = tmp;
        for (int p = 0; p < 5; p++) {
            for (int j = 0; j < 16; j++) {
                HVX_VectorPair v = Q6_W_vshuff_VVR(in[j + 16], in[j], -4);
                out[2 * j]     = Q6_V_lo_W(v);
                out[2 * j + 1] = Q6_V_hi_W(v);
            }
            HVX_Vector *sw = in; in = out; out = sw;
        }
        const int b0 = bt * 32;
        int tb_lim = B - b0;
        if (tb_lim > 32) tb_lim = 32;

        if (hc_fuse) {
            const size_t s_off = (size_t)c * Q4_D + (size_t)(tile << 5);
            HVX_Vector *hacc = sc->hc_acc[worker][bt];
            const int hn_fp16 = g_hmx_f16_job.hc_hn_fp16;
            const HVX_Vector vq = Q6_V_vsplat_R((int32_t)0x3e800000u); /* 0.25f */
            /* 1. 4-way pipelined sigmoid(in[0..tb_lim-1]) in-place -> fills all HVX FP32 slots! */
            int t = 0;
            for (; t + 3 < tb_lim; t += 4) {
                hvx_fast_sigmoid_sf_fast4(in[t], in[t + 1], in[t + 2], in[t + 3],
                                          &in[t], &in[t + 1], &in[t + 2], &in[t + 3]);
            }
            for (; t < tb_lim; t++) in[t] = hvx_fast_sigmoid_sf_fast(in[t]);

            /* 2. Hoisted c-stage & hn_fp16 branches -> tight branch-free Hn accumulate / VTCM FP16 store */
            if (hn_fp16) {
                const uint16_t *hn_base = (const uint16_t *)g_hmx_f16_job.hc_hn + (size_t)b0 * 8192u + s_off;
                if (c == 0) {
                    for (t = 0; t < tb_lim; t++) {
                        HVX_Vector vhn = hvx_f16_lo32_to_f32(*(const hvx_u32i *)(hn_base + (size_t)t * 8192u));
                        hacc[t] = Q6_Vsf_vmpy_VsfVsf(in[t], vhn);
                    }
                } else if (c < 3) {
                    for (t = 0; t < tb_lim; t++) {
                        HVX_Vector vhn = hvx_f16_lo32_to_f32(*(const hvx_u32i *)(hn_base + (size_t)t * 8192u));
                        hacc[t] = Q6_Vsf_vadd_VsfVsf(hacc[t], Q6_Vsf_vmpy_VsfVsf(in[t], vhn));
                    }
                } else {
                    uint16_t *yv = (uint16_t *)&sc->moe_g[0][0] + (size_t)(tile << 5);
                    uint64_t hbuf[16] __attribute__((aligned(128)));
                    for (t = 0; t < tb_lim; t++) {
                        HVX_Vector vhn = hvx_f16_lo32_to_f32(*(const hvx_u32i *)(hn_base + (size_t)t * 8192u));
                        HVX_Vector ys = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(hacc[t], Q6_Vsf_vmpy_VsfVsf(in[t], vhn)), vq);
                        *(HVX_Vector *)hbuf = hvx_f32_to_f16(ys, Q6_V_vzero());
                        uint64_t *d64 = (uint64_t *)(yv + (size_t)(b0 + t) * Q4_D);
                        d64[0]=hbuf[0]; d64[1]=hbuf[1]; d64[2]=hbuf[2]; d64[3]=hbuf[3];
                        d64[4]=hbuf[4]; d64[5]=hbuf[5]; d64[6]=hbuf[6]; d64[7]=hbuf[7];
                    }
                }
            } else {
                const float *hn_base = (const float *)g_hmx_f16_job.hc_hn + (size_t)b0 * 8192u + s_off;
                uint16_t *yv = (uint16_t *)&sc->moe_g[0][0] + (size_t)(tile << 5);
                uint64_t hbuf[16] __attribute__((aligned(128)));
                for (t = 0; t < tb_lim; t++) {
                    HVX_Vector vhn = *(const HVX_Vector *)(hn_base + (size_t)t * 8192u);
                    HVX_Vector prod = Q6_Vsf_vmpy_VsfVsf(in[t], vhn);
                    if (c == 0)      hacc[t] = prod;
                    else if (c < 3)  hacc[t] = Q6_Vsf_vadd_VsfVsf(hacc[t], prod);
                    else {
                        HVX_Vector ys = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(hacc[t], prod), vq);
                        *(HVX_Vector *)hbuf = hvx_f32_to_f16(ys, Q6_V_vzero());
                        uint64_t *d64 = (uint64_t *)(yv + (size_t)(b0 + t) * Q4_D);
                        d64[0]=hbuf[0]; d64[1]=hbuf[1]; d64[2]=hbuf[2]; d64[3]=hbuf[3];
                        d64[4]=hbuf[4]; d64[5]=hbuf[5]; d64[6]=hbuf[6]; d64[7]=hbuf[7];
                    }
                }
            }
        } else if (y_fp16) {
            uint16_t *yb = (uint16_t *)g_hmx_f16_job.y_base;
            uint64_t hbuf[16] __attribute__((aligned(128)));
            if (g_hmx_f16_job.y_tile_major && r_lim == 32) {
                /* Contiguous 128B HVX stores of 2 tokens/store -> 0 power-of-2 L2 conflicts, 16x fewer stores! */
                uint16_t *yt = yb + ((size_t)tile * (size_t)B + (size_t)b0) * 32u;
                int t = 0;
                for (; t + 1 < tb_lim; t += 2) {
                    *(hvx_u32i *)(yt + (size_t)t * 32u) = hvx_f32_to_f16(in[t], in[t + 1]);
                }
                if (t < tb_lim) {
                    *(HVX_Vector *)hbuf = hvx_f32_to_f16(in[t], Q6_V_vzero());
                    uint64_t *d64 = (uint64_t *)(yt + (size_t)t * 32u);
                    d64[0]=hbuf[0]; d64[1]=hbuf[1]; d64[2]=hbuf[2]; d64[3]=hbuf[3];
                    d64[4]=hbuf[4]; d64[5]=hbuf[5]; d64[6]=hbuf[6]; d64[7]=hbuf[7];
                }
            } else {
                for (int t = 0; t < tb_lim; t++) {
                    *(HVX_Vector *)hbuf = hvx_f32_to_f16(in[t], Q6_V_vzero());
                    uint16_t *dst = yb + (size_t)(b0 + t) * (size_t)M + (size_t)(tile << 5);
                    if (r_lim == 32) {
                        uint64_t *d64 = (uint64_t *)dst;
                        d64[0]=hbuf[0]; d64[1]=hbuf[1]; d64[2]=hbuf[2]; d64[3]=hbuf[3];
                        d64[4]=hbuf[4]; d64[5]=hbuf[5]; d64[6]=hbuf[6]; d64[7]=hbuf[7];
                    } else {
                        const uint16_t *h16 = (const uint16_t *)hbuf;
                        for (int r = 0; r < r_lim; r++) dst[r] = h16[r];
                    }
                }
            }
        } else if ((M & 31) == 0) {
            HVX_Vector *y = (HVX_Vector *)g_hmx_f16_job.y_base + tile;
            for (int t = 0; t < tb_lim; t++) {
                y[(size_t)(b0 + t) * (size_t)ntiles] = in[t];
            }
        } else {
            float *yb = (float *)g_hmx_f16_job.y_base;
            for (int t = 0; t < tb_lim; t++) {
                float *yd = yb + (size_t)(b0 + t) * (size_t)M + (size_t)(tile << 5);
                if (r_lim == 32) {
                    *(hvx_u32i *)yd = in[t];
                } else {
                    float tmp32[32] __attribute__((aligned(128)));
                    *(HVX_Vector *)tmp32 = in[t];
                    for (int r = 0; r < r_lim; r++) yd[r] = tmp32[r];
                }
            }
        }
    }
}

/* Thread 0 drives HMX with deep 16-group (65535B) accumulates; threads 1..3 pack W & consume Y. */
static void hmx_f16_pipeline(int tid) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int ntiles  = g_hmx_f16_job.ntiles;
    const int nchunks = g_hmx_f16_job.nchunks;
    const int nbt     = g_hmx_f16_job.nbt;
    const int hc_fuse = g_hmx_f16_job.hc_fuse;

    if (tid > HMX_WORKERS) return;
    if (tid) {
        const int w = tid - 1;
        const int can_dma = (g_hmx_f16_job.use_dma && !hc_fuse && nchunks == 1 && (g_hmx_f16_job.M & 31) == 0);
        int k = 0;
        if (can_dma) {
            hvx_dma_desc0_t *pending = 0;
            if (w < ntiles) pending = hmx_f16_dma_start_tile(w, 0, w);
            for (int tile = w; tile < ntiles; tile += HMX_WORKERS, k++) {
                if (atomic_load_explicit(&g_hmx_f16_abort, memory_order_acquire)) break;
                int buf = k & 1;
                int idx = buf * HMX_WORKERS + w;
                if (pending) (void)dma_wait_desc(pending);
                int next_tile = tile + HMX_WORKERS;
                pending = (next_tile < ntiles) ? hmx_f16_dma_start_tile(w, buf ^ 1, next_tile) : 0;
                hmx_f16_pack_w_tile(tile, 0, sc->dma_raw[w][buf], sc->slot_w[idx]);
                atomic_store_explicit(&hmx_ready[idx], (unsigned)(k + 1), memory_order_release);
                if (k > 0) {
                    int pk    = k - 1;
                    int ptile = w + pk * HMX_WORKERS;
                    int pidx  = (pk & 1) * HMX_WORKERS + w;
                    hmx_f16_consume_chunk(w, ptile, 0, pidx, (unsigned)(pk + 1));
                }
            }
            if (k > 0) {
                int lk    = k - 1;
                int ltile = w + lk * HMX_WORKERS;
                int lidx  = (lk & 1) * HMX_WORKERS + w;
                hmx_f16_consume_chunk(w, ltile, 0, lidx, (unsigned)(lk + 1));
            }
            (void)Q6_R_dmwait();
            return;
        }
        for (int tile = w; tile < ntiles; tile += HMX_WORKERS) {
            if (atomic_load_explicit(&g_hmx_f16_abort, memory_order_acquire)) break;
            for (int c = 0; c < nchunks; c++, k++) {
                if (atomic_load_explicit(&g_hmx_f16_abort, memory_order_acquire)) break;
                int idx = (k & 1) * HMX_WORKERS + w;
                hmx_f16_pack_w_tile(tile, c, 0, sc->slot_w[idx]);
                atomic_store_explicit(&hmx_ready[idx], (unsigned)(k + 1), memory_order_release);
                if (k > 0) {
                    int pk    = k - 1;
                    int ptile = w + (pk / nchunks) * HMX_WORKERS;
                    int pc    = pk % nchunks;
                    int pidx  = (pk & 1) * HMX_WORKERS + w;
                    hmx_f16_consume_chunk(w, ptile, pc, pidx, (unsigned)(pk + 1));
                }
            }
        }
        if (k > 0) {
            int lk    = k - 1;
            int ltile = w + (lk / nchunks) * HMX_WORKERS;
            int lc    = lk % nchunks;
            int lidx  = (lk & 1) * HMX_WORKERS + w;
            hmx_f16_consume_chunk(w, ltile, lc, lidx, (unsigned)(lk + 1));
        }
        return;
    }

    /* Thread 0: HMX controller! Bias = 1/16 (0x2c00) cancels 16x W_BOOST before FP16 drain. */
    __asm__ volatile("bias = mxmem2(%0)" :: "r"(sc->bias_1_16) : "memory");
    int max_k[HMX_WORKERS], cur_k[HMX_WORKERS];
    for (int w = 0; w < HMX_WORKERS; w++) {
        int wt = (ntiles > w) ? ((ntiles - 1 - w) / HMX_WORKERS + 1) : 0;
        max_k[w] = wt * nchunks;
        cur_k[w] = 0;
    }
    for (int active = 1; active; ) {
        active = 0;
        for (int w = 0; w < HMX_WORKERS; w++) {
            if (cur_k[w] >= max_k[w]) continue;
            active = 1;
            int k = cur_k[w]++;
            int c = k % nchunks;
            int idx = (k & 1) * HMX_WORKERS + w;
            unsigned tag = (unsigned)(k + 1);
            if (hmx_f16_wait_eq(&hmx_ready[idx], tag) != 0) return;
            const int g0      = hc_fuse ? 0 : (c * 32);
            const int ng_here = hmx_f16_chunk_ng(c);
            for (int bt = 0; bt < nbt; bt++) {
                __asm__ volatile("mxclracc.hf\n" ::: "memory");
                int g_rem = ng_here;
                int g_off = 0;
                while (g_rem > 0) {
                    int step = (g_rem > 16) ? 16 : g_rem;
                    uint32_t rng = (uint32_t)step * 4096u - 1u;
                    const uint16_t *wp = sc->slot_w[idx][g_off];
                    const uint16_t *xp = hmx_f16_x_ptr(bt, g0 + g_off);
                    __asm__ volatile(
                        "{ activation.hf = mxmem(%0,%2):deep\n"
                        "  weight.hf = mxmem(%1,%2) }\n"
                        :: "r"(wp), "r"(xp), "r"(rng) : "memory");
                    g_off += step;
                    g_rem -= step;
                }
                __asm__ volatile("mxmem(%0,%1):after.hf = acc\n"
                                 :: "r"(sc->slot_y[idx][bt]), "r"(0) : "memory");
            }
            atomic_store_explicit(&hmx_done[idx], tag, memory_order_release);
        }
    }
}

static void hmx_f16_init_bias(void) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    for (int i = 0; i < 128; i++) {
        sc->bias_1_16[i] = (i < 64 && !(i & 1)) ? 0x2c00u : 0u; /* 1/16 */
        sc->bias_1[i]    = (i < 64 && !(i & 1)) ? 0x3c00u : 0u; /* 1.0  */
    }
}

static void hmx_f16_run_mat_ex(const void *x_base, const uint16_t *x_idx,
                               const uint8_t *w_base, const uint16_t *s_base,
                               const uint16_t *z_base, void *y_base,
                               int K, int M, int B, int w_bits, int gs,
                               int x_is_fp16, int y_is_fp16, int use_dma, int pack_x) {
    g_hmx_f16_job.x_base     = x_base;
    g_hmx_f16_job.x_idx      = x_idx;
    g_hmx_f16_job.w_base     = w_base;
    g_hmx_f16_job.s_base     = s_base;
    g_hmx_f16_job.z_base     = z_base;
    g_hmx_f16_job.y_base     = y_base;
    g_hmx_f16_job.hc_hn      = 0;
    g_hmx_f16_job.K          = K;
    g_hmx_f16_job.M          = M;
    g_hmx_f16_job.B          = B;
    g_hmx_f16_job.nbt        = (B + 31) >> 5;
    g_hmx_f16_job.ntiles     = (M + 31) >> 5;
    g_hmx_f16_job.ng_tot     = K >> 6;
    g_hmx_f16_job.nchunks    = (g_hmx_f16_job.ng_tot + 31) >> 5;
    g_hmx_f16_job.w_bits     = w_bits;
    g_hmx_f16_job.gs         = gs;
    g_hmx_f16_job.x_is_fp16  = x_is_fp16;
    g_hmx_f16_job.y_is_fp16  = y_is_fp16;
    g_hmx_f16_job.x_even_odd = (w_bits == 4) ? 1 : 0;
    g_hmx_f16_job.use_dma    = use_dma;
    g_hmx_f16_job.hc_fuse    = 0;
    g_hmx_f16_job.hc_hn_fp16 = 0;
    g_hmx_f16_job.y_tile_major = 0;
    g_hmx_f16_job.w_tile32   = (w_bits == 4 && !s_base && !z_base) ? 1 : 0;

    atomic_store_explicit(&g_hmx_f16_abort, 0u, memory_order_relaxed);
    for (int i = 0; i < HMX_SLOTS; i++) {
        atomic_store_explicit(&hmx_ready[i], 0, memory_order_relaxed);
        atomic_store_explicit(&hmx_done[i], 0, memory_order_relaxed);
    }
    if (pack_x) {
        hmx_f16_init_bias();
        dispatch_hvx(JOB_HMX_F16_XSCALE);
        dispatch_hvx(JOB_HMX_F16_PACKX);
    }
    dispatch_hvx(JOB_HMX_F16_PIPE);
}

static inline void hmx_f16_run_mat(const void *x_base, const uint8_t *w_base, const uint16_t *s_base,
                                   const uint16_t *z_base, void *y_base,
                                   int K, int M, int B, int w_bits, int gs,
                                   int x_is_fp16, int y_is_fp16, int use_dma, int pack_x) {
    hmx_f16_run_mat_ex(x_base, 0, w_base, s_base, z_base, y_base, K, M, B, w_bits, gs,
                       x_is_fp16, y_is_fp16, use_dma, pack_x);
}

static int hmx_f16_gemm_cmd(q4_npu_resp_t *resp) {
    if (!g_hmx_mode || !g_hmx) { resp->status = -2; return 0; }
    const uint32_t K = g_cur_gemv.in_dim;
    const uint32_t B = g_cur_gemv.batch;
    const uint32_t nm = g_cur_gemv.n_mats;
    const uint32_t gs_packed = g_cur_gemv.group_size;
    int gs     = (int)(gs_packed & 0xffu);
    int w_bits = (int)((gs_packed >> 8) & 0xffu);
    uint32_t flags = (gs_packed >> 16) & 0xffu;
    if (w_bits == 0) w_bits = 4;
    if (gs == 0 && w_bits != 16) gs = 64;
    const int x_fp16  = (flags & Q4_HMX_F_X_FP16) ? 1 : 0;
    const int y_fp16  = (flags & Q4_HMX_F_Y_FP16) ? 1 : 0;
    const int use_dma = (flags & Q4_HMX_F_USE_DMA) ? 1 : 0;
    const int y_tmaj  = (flags & Q4_HMX_F_Y_TILE_MAJOR) ? 1 : 0;

    if (B < 1u || B > Q4_HMX_FP16_MAX_B || nm < 1u || nm > 4u ||
        K < 256u || K > 8192u || (K & 63u) != 0u) {
        resp->status = -3;
        return 0;
    }
    if (w_bits == 4 && (K & 255u) != 0u) { resp->status = -4; return 0; }
    if (w_bits == 8 && (K & 127u) != 0u) { resp->status = -5; return 0; }

    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) { resp->status = -6; return 0; }
    const void *x_ptr = (const void *)(g_io_base + g_cur_gemv.x_off);
    for (uint32_t mi = 0; mi < nm; mi++) {
        const q4_mat_desc_t *m = &g_cur_gemv.mats[mi];
        g_hmx_f16_job.x_base     = x_ptr;
        g_hmx_f16_job.x_idx      = 0;
        g_hmx_f16_job.w_base     = (const uint8_t *)(uintptr_t)m->w_va;
        g_hmx_f16_job.s_base     = (const uint16_t *)(uintptr_t)m->s_va;
        g_hmx_f16_job.z_base     = (const uint16_t *)(uintptr_t)m->b_va;
        g_hmx_f16_job.y_base     = (void *)(g_io_base + m->y_off);
        g_hmx_f16_job.hc_hn      = 0;
        g_hmx_f16_job.K          = (int)K;
        g_hmx_f16_job.M          = (int)m->out_dim;
        g_hmx_f16_job.B          = (int)B;
        g_hmx_f16_job.nbt        = ((int)B + 31) >> 5;
        g_hmx_f16_job.ntiles     = ((int)m->out_dim + 31) >> 5;
        g_hmx_f16_job.ng_tot     = (int)K >> 6;
        g_hmx_f16_job.nchunks    = (g_hmx_f16_job.ng_tot + 31) >> 5;
        g_hmx_f16_job.w_bits     = w_bits;
        g_hmx_f16_job.gs         = gs;
        g_hmx_f16_job.x_is_fp16  = x_fp16;
        g_hmx_f16_job.y_is_fp16  = y_fp16;
        g_hmx_f16_job.x_even_odd = (w_bits == 4) ? 1 : 0;
        g_hmx_f16_job.use_dma    = use_dma;
        g_hmx_f16_job.hc_fuse    = 0;
        g_hmx_f16_job.hc_hn_fp16 = 0;
        g_hmx_f16_job.y_tile_major = y_tmaj;
        g_hmx_f16_job.w_tile32   = (w_bits == 4 && m->s_va == 0u && m->b_va == 0u) ? 1 : 0;
        atomic_store_explicit(&g_hmx_f16_abort, 0u, memory_order_relaxed);
        for (int i = 0; i < HMX_SLOTS; i++) {
            atomic_store_explicit(&hmx_ready[i], 0, memory_order_relaxed);
            atomic_store_explicit(&hmx_done[i], 0, memory_order_relaxed);
        }
        if (mi == 0) {
            hmx_f16_init_bias();
            dispatch_hvx(JOB_HMX_F16_XSCALE);
            dispatch_hvx(JOB_HMX_F16_PACKX);
        }
        dispatch_hvx(JOB_HMX_F16_PIPE);
        if (atomic_load_explicit(&g_hmx_f16_abort, memory_order_acquire)) {
            compute_resource_hmx_unlock(g_vtcm_rctx);
            resp->status = -7;
            return 0;
        }
    }
    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks() - start) * 1000u) / 19200u);
    return 1;
}

/* Fused Direct FP16 HMX mHC Collapse (B=1..128):
 *   1. Chunked User DMA of Hn_fp16 (<=512 KB/bt into dma_raw) -> fused x_scale + 64-wide FP16 hc_inject + VTCM pack_x
 *   2. hc_down (8192->256 Q4) on Direct FP16 HMX -> VTCM sc->moe_g[B][256]
 *   3. User DMA Hn_fp16 (<=2 MiB) -> VTCM sc->x + silu(0.25*z)
 *   4. hc_up (256->8192 Q4) + fused fast-Padé sigmoid*Hn -> VTCM Y_fp16 (0 L2 thrash!) -> sequential store! */
static void hmx_f16_hc_deq_inj(int tid) {
    /* Dequantize 4 rows of Q8 g64 inject weights (4 x 8192) into 16x-boosted FP16 in VTCM sc->moe_u (64 KB)
     * when hn_fp16=1, or FP32 (128 KB) for legacy hn_fp16=0 fallback. */
    if (!g_cur_hc.inj_w_va) return;
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const uint8_t  *w_base = (const uint8_t *)(uintptr_t)g_cur_hc.inj_w_va;
    const uint16_t *s_base = (const uint16_t *)(uintptr_t)g_cur_hc.inj_s_va;
    const uint16_t *b_base = (const uint16_t *)(uintptr_t)g_cur_hc.inj_b_va;
    const int hn_fp16 = (g_cur_hc.sh_exp_va & Q4_HMX_F_X_FP16) ? 1 : 0;
    const HVX_Vector v16 = Q6_V_vsplat_R((int32_t)0x41800000u); /* 16.0f boost avoids Q8 FP16 subnormal loss */

    for (int r = tid; r < 4; r += N_HVX_THREADS) {
        const uint8_t  *wr = w_base + (size_t)r * 8192u;
        const uint16_t *sr = s_base + (size_t)r * 128u;
        const uint16_t *br = b_base + (size_t)r * 128u;
        uint16_t *dr_f16 = (uint16_t *)&sc->moe_u[0][0] + (size_t)r * 8192u;
        float    *dr_f32 = &sc->moe_u[0][0] + (size_t)r * 8192u;
        for (int g = 0; g < 128; g++) {
            HVX_Vector vs = Q6_V_vsplat_R((int32_t)((uint32_t)sr[g] << 16));
            HVX_Vector vb = Q6_V_vsplat_R((int32_t)((uint32_t)br[g] << 16));
            uint8_t raw64[128] __attribute__((aligned(128)));
            const uint64_t *src64 = (const uint64_t *)(wr + g * 64);
            uint64_t *dst64 = (uint64_t *)raw64;
            dst64[0]=src64[0]; dst64[1]=src64[1]; dst64[2]=src64[2]; dst64[3]=src64[3];
            dst64[4]=src64[4]; dst64[5]=src64[5]; dst64[6]=src64[6]; dst64[7]=src64[7];
            HVX_VectorPair u16 = Q6_Wuh_vunpack_Vub(*(const HVX_Vector *)raw64);
            HVX_VectorPair u32 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(u16));
            HVX_Vector f0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(u32)), vs), vb);
            HVX_Vector f1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(u32)), vs), vb);
            if (hn_fp16) {
                *(HVX_Vector *)(dr_f16 + g * 64) = hvx_f32_to_f16(Q6_Vsf_vmpy_VsfVsf(f0, v16),
                                                                  Q6_Vsf_vmpy_VsfVsf(f1, v16));
            } else {
                *(HVX_Vector *)(dr_f32 + g * 64 +  0) = f0;
                *(HVX_Vector *)(dr_f32 + g * 64 + 32) = f1;
            }
        }
    }
}

/* Fused VTCM x_scale + 64-wide FP16 hc_inject on 1 batch-tile (<=32 tokens) in sc->dma_raw! */
static void hmx_f16_hc_pre_bt(int tid) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int bt = g_hmx_hc_bt;
    const int B  = (int)g_cur_hc.batch;
    const int b0 = bt * 32;
    const int b1 = (b0 + 32 < B) ? (b0 + 32) : B;
    const int has_inj = (g_cur_hc.inj_w_va != 0u);
    const int y_fp16  = (g_cur_hc.sh_exp_va & Q4_HMX_F_Y_FP16) ? 1 : 0;
    float *inj_out = (float *)(g_io_base + g_cur_hc.y_off + (uint32_t)B * Q4_D * (y_fp16 ? 2u : 4u));
    const uint16_t *hn_bt = (const uint16_t *)sc->dma_raw;
    const HVX_Vector *w0 = (const HVX_Vector *)((const uint16_t *)&sc->moe_u[0][0] + 0u * 8192u);
    const HVX_Vector *w1 = (const HVX_Vector *)((const uint16_t *)&sc->moe_u[0][0] + 1u * 8192u);
    const HVX_Vector *w2 = (const HVX_Vector *)((const uint16_t *)&sc->moe_u[0][0] + 2u * 8192u);
    const HVX_Vector *w3 = (const HVX_Vector *)((const uint16_t *)&sc->moe_u[0][0] + 3u * 8192u);

    if (tid == 0 && b1 < b0 + 32) {
        for (int b = b1; b < b0 + 32; b++) {
            sc->x_scale[b]     = 0.0f;
            sc->x_inv_scale[b] = 0.0f;
            sc->x_inv_hf[b]    = 0x0000u;
        }
    }
    for (int lb = tid; lb < (b1 - b0); lb += N_HVX_THREADS) {
        int b = b0 + lb;
        const HVX_Vector *hb = (const HVX_Vector *)(hn_bt + (size_t)lb * 8192u);
        HVX_Vector vm = Q6_V_vzero();
        if (has_inj) {
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
            for (int k = 0; k < 128; k++) {
                HVX_Vector vh = hb[k];
                vm = Q6_Vhf_vmax_VhfVhf(vm, Q6_Vhf_vabs_Vhf(vh));
                HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(vh, w0[k]);
                HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(vh, w1[k]);
                HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(vh, w2[k]);
                HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(vh, w3[k]);
                a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0)));
                a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1)));
                a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2)));
                a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3), Q6_V_hi_W(p3)));
            }
            float *io = inj_out + (size_t)b * 4u;
            io[0] = 2.0f * fast_sigmoid(0.015625f * hvx_reduce_sf32(Q6_Vsf_equals_Vqf32(a0)));
            io[1] = 2.0f * fast_sigmoid(0.015625f * hvx_reduce_sf32(Q6_Vsf_equals_Vqf32(a1)));
            io[2] = 2.0f * fast_sigmoid(0.015625f * hvx_reduce_sf32(Q6_Vsf_equals_Vqf32(a2)));
            io[3] = 2.0f * fast_sigmoid(0.015625f * hvx_reduce_sf32(Q6_Vsf_equals_Vqf32(a3)));
        } else {
            for (int k = 0; k < 128; k++) {
                vm = Q6_Vhf_vmax_VhfVhf(vm, Q6_Vhf_vabs_Vhf(hb[k]));
            }
        }
        HVX_VectorPair pf = hvx_f16_to_f32_shuff(vm);
        float ma = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(Q6_V_lo_W(pf), Q6_V_hi_W(pf)));
        if (ma > 1e-12f) {
            union { float f; uint32_t u; } um, us, ui;
            um.f = ma;
            int e = (int)((um.u >> 23) & 0xffu) - 127;
            if (e >  14) e =  14;
            if (e < -14) e = -14;
            sc->x_inv_hf[b]    = (uint16_t)((15 - e) << 10);
            us.u = (uint32_t)(127 + e) << 23;
            ui.u = (uint32_t)(127 - e) << 23;
            sc->x_scale[b]     = us.f;
            sc->x_inv_scale[b] = ui.f;
        } else {
            sc->x_scale[b]     = 1.0f;
            sc->x_inv_scale[b] = 0.0f;
            sc->x_inv_hf[b]    = 0x0000u;
        }
    }
}

/* VTCM-to-VTCM vscatter pack_x for 1 batch-tile of hc_down (faster than 5-stage vshuff on VTCM!) */
static void hmx_f16_hc_packx_bt(int tid) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int bt = g_hmx_hc_bt;
    const int B  = (int)g_cur_hc.batch;
    const int b0 = bt * 32;
    const uint16_t *hn_bt = (const uint16_t *)sc->dma_raw;
    const HVX_Vector v_scat_base = *(const HVX_Vector *)g_hmx_scat_off;
    const HVX_Vector vzero       = Q6_V_vzero();

    for (int g = tid; g < 128; g += N_HVX_THREADS) {
        uint16_t *tile_base = sc->x[bt][g];
        const size_t g_koff = (size_t)g * 64u;
        for (int lb = 0; lb < 32; lb++) {
            int b = b0 + lb;
            HVX_Vector v_off = Q6_Vw_vadd_VwVw(v_scat_base, Q6_V_vsplat_R(lb * 4));
            if (b < B) {
                HVX_Vector vh = *(const HVX_Vector *)(hn_bt + (size_t)lb * 8192u + g_koff);
                uint16_t ih = sc->x_inv_hf[b];
                if (ih != 0x3c00u) {
                    vh = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vh, Q6_Vh_vsplat_R(ih)));
                }
                vh = Q6_Vh_vdeal_Vh(vh);
                Q6_vscatter_RMVwV((int32_t)(uintptr_t)tile_base, 4095, v_off, vh);
            } else {
                Q6_vscatter_RMVwV((int32_t)(uintptr_t)tile_base, 4095, v_off, vzero);
            }
        }
    }
    hvx_scatter_sync(sc->x[bt][0]);
}

static void hmx_f16_hc_silu_inj(int tid) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int B = (int)g_cur_hc.batch;
    const int hn_fp16 = (g_cur_hc.sh_exp_va & Q4_HMX_F_X_FP16) ? 1 : 0;
    const int y_fp16  = (g_cur_hc.sh_exp_va & Q4_HMX_F_Y_FP16) ? 1 : 0;
    const int has_inj = (!hn_fp16 && g_cur_hc.inj_w_va != 0u); /* hn_fp16 already computed hc_inject in pre_bt! */
    const HVX_Vector vq = Q6_V_vsplat_R((int32_t)0x3e800000u); /* 0.25f */
    float *z_all = &sc->moe_g[0][0];
    const float *w_inj = &sc->moe_u[0][0];
    float *inj_out = (float *)(g_io_base + g_cur_hc.y_off + (uint32_t)B * Q4_D * (y_fp16 ? 2u : 4u));

    for (int b = tid; b < B; b += N_HVX_THREADS) {
        HVX_Vector *zb = (HVX_Vector *)(z_all + (size_t)b * 256u);
        for (int v = 0; v < 8; v++) {
            HVX_Vector x = Q6_Vsf_vmpy_VsfVsf(zb[v], vq);
            zb[v] = Q6_Vsf_vmpy_VsfVsf(x, hvx_fast_sigmoid_sf_fast(x));
        }
        if (has_inj) {
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
            const HVX_Vector *w0 = (const HVX_Vector *)(w_inj + 0 * 8192u);
            const HVX_Vector *w1 = (const HVX_Vector *)(w_inj + 1 * 8192u);
            const HVX_Vector *w2 = (const HVX_Vector *)(w_inj + 2 * 8192u);
            const HVX_Vector *w3 = (const HVX_Vector *)(w_inj + 3 * 8192u);
            const float *hb = (const float *)(g_io_base + g_cur_hc.x_off) + (size_t)b * 8192u;
            for (int k = 0; k < 8192; k += 32) {
                HVX_Vector x0 = *(const hvx_u32i *)(hb + k);
                int vi = k >> 5;
                a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(x0, w0[vi]));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(x0, w1[vi]));
                a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(x0, w2[vi]));
                a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vmpy_VsfVsf(x0, w3[vi]));
            }
            float *io = inj_out + (size_t)b * 4u;
            io[0] = 2.0f * fast_sigmoid(0.25f * hvx_reduce_sf32(a0));
            io[1] = 2.0f * fast_sigmoid(0.25f * hvx_reduce_sf32(a1));
            io[2] = 2.0f * fast_sigmoid(0.25f * hvx_reduce_sf32(a2));
            io[3] = 2.0f * fast_sigmoid(0.25f * hvx_reduce_sf32(a3));
        }
    }
}

/* Sequential 4xHVX VTCM->DDR store of Y[B][2048] (FP16 or FP32) - zero 8KB-stride L2 conflicts! */
static void hmx_f16_hc_store(int tid) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int B      = (int)g_cur_hc.batch;
    const int y_fp16 = (g_cur_hc.sh_exp_va & Q4_HMX_F_Y_FP16) ? 1 : 0;
    const uint16_t *yv = (const uint16_t *)&sc->moe_g[0][0];

    for (int b = tid; b < B; b += N_HVX_THREADS) {
        const HVX_Vector *src = (const HVX_Vector *)(yv + (size_t)b * Q4_D);
        if (y_fp16) {
            uint16_t *dst = (uint16_t *)(g_io_base + g_cur_hc.y_off) + (size_t)b * Q4_D;
            for (int v = 0; v < 32; v++) *(hvx_u32i *)(dst + v * 64) = src[v];
        } else {
            float *dst = (float *)(g_io_base + g_cur_hc.y_off) + (size_t)b * Q4_D;
            for (int v = 0; v < 32; v++) {
                HVX_VectorPair pf = hvx_f16_to_f32_shuff(Q6_Vh_vshuff_Vh(src[v]));
                *(hvx_u32i *)(dst + v * 64 +  0) = Q6_V_lo_W(pf);
                *(hvx_u32i *)(dst + v * 64 + 32) = Q6_V_hi_W(pf);
            }
        }
    }
}

static int hmx_f16_hc_collapse_cmd(q4_npu_resp_t *resp) {
    if (!g_hmx_mode || !g_hmx) { resp->status = -2; return 0; }
    const uint32_t B = g_cur_hc.batch;
    const int hn_fp16 = (g_cur_hc.sh_exp_va & Q4_HMX_F_X_FP16) ? 1 : 0;
    const int y_fp16  = (g_cur_hc.sh_exp_va & Q4_HMX_F_Y_FP16) ? 1 : 0;
    if (B < 1u || B > Q4_HMX_FP16_MAX_B) { resp->status = -3; return 0; }

    const void *Hn_all = (const void *)(g_io_base + g_cur_hc.x_off);
    void *Y            = (void *)(g_io_base + g_cur_hc.y_off);
    hmx_f16_scratch_t *sc = hmx_f16_sc();

    uint64_t start = qurt_sysclock_get_hw_ticks();
    uint64_t t_pre = 0, t_down = 0, t_dma = 0, t_silu = 0, t_up = 0, t_store = 0;
    if (compute_resource_hmx_lock(g_vtcm_rctx)) { resp->status = -6; return 0; }

    if (hn_fp16) {
        hmx_f16_init_bias();
        if (g_cur_hc.inj_w_va) dispatch_hvx(JOB_HMX_F16_HC_INJW);
        const int nbt = ((int)B + 31) >> 5;
        for (int bt = 0; bt < nbt; bt++) {
            uint32_t b0 = (uint32_t)bt * 32u;
            uint32_t nb = (b0 + 32u <= B) ? 32u : (B - b0);
            const uint8_t *src = (const uint8_t *)Hn_all + (size_t)b0 * 8192u * 2u;
            hmx_dma_fill_link(&g_hmx_dma_descs[0][0][0], 0, src, sc->dma_raw, nb * 8192u * 2u, 1u);
            Q6_dmstart_A(&g_hmx_dma_descs[0][0][0].d);
            (void)Q6_R_dmwait();
            g_hmx_hc_bt = bt;
            dispatch_hvx(JOB_HMX_F16_HC_PRE);
            dispatch_hvx(JOB_HMX_F16_HC_PACKX);
        }
        t_pre = qurt_sysclock_get_hw_ticks();
        /* 1. hc_down: 8192 -> 256 (Q4 g64, X already packed in sc->x!) -> VTCM sc->moe_g[B][256] */
        hmx_f16_run_mat(Hn_all,
                        (const uint8_t *)(uintptr_t)g_cur_hc.down_w_va,
                        (const uint16_t *)(uintptr_t)g_cur_hc.down_s_va,
                        (const uint16_t *)(uintptr_t)g_cur_hc.down_b_va,
                        &sc->moe_g[0][0], 8192, 256, (int)B, 4, 64, 1, 0, 0, 0);
        t_down = qurt_sysclock_get_hw_ticks();
    } else {
        hmx_f16_run_mat(Hn_all,
                        (const uint8_t *)(uintptr_t)g_cur_hc.down_w_va,
                        (const uint16_t *)(uintptr_t)g_cur_hc.down_s_va,
                        (const uint16_t *)(uintptr_t)g_cur_hc.down_b_va,
                        &sc->moe_g[0][0], 8192, 256, (int)B, 4, 64, 0, 0, 0, 1);
        if (g_cur_hc.inj_w_va) dispatch_hvx(JOB_HMX_F16_HC_INJW);
        t_pre = t_down = qurt_sysclock_get_hw_ticks();
    }

    /* 1b. User DMA all B*8192 FP16 Hn (<= 2 MiB) ONCE into idle VTCM sc->x at 46 GB/s (~45 us)! */
    const void *hc_hn_ptr = Hn_all;
    if (hn_fp16) {
        uint32_t hn_bytes = B * 8192u * 2u;
        hmx_dma_fill_link(&g_hmx_dma_descs[0][0][0], 0, Hn_all, &sc->x[0][0][0], hn_bytes, 1u);
        Q6_dmstart_A(&g_hmx_dma_descs[0][0][0].d);
        (void)Q6_R_dmwait();
        hc_hn_ptr = &sc->x[0][0][0];
    }
    t_dma = qurt_sysclock_get_hw_ticks();

    /* 2. silu(0.25*z) (+ legacy FP32 hc_inject when hn_fp16=0) on 4xHVX */
    dispatch_hvx(JOB_HMX_F16_HC_SILU);
    t_silu = qurt_sysclock_get_hw_ticks();

    /* 3. Fused hc_up (256 -> 8192 Q4) + fast sigmoid*Hn collapse -> VTCM Y_fp16 -> sequential DDR store */
    g_hmx_f16_job.x_base     = &sc->moe_g[0][0];
    g_hmx_f16_job.x_idx      = 0;
    g_hmx_f16_job.w_base     = (const uint8_t *)(uintptr_t)g_cur_hc.up_w_va;
    g_hmx_f16_job.s_base     = (const uint16_t *)(uintptr_t)g_cur_hc.up_s_va;
    g_hmx_f16_job.z_base     = (const uint16_t *)(uintptr_t)g_cur_hc.up_b_va;
    g_hmx_f16_job.y_base     = Y;
    g_hmx_f16_job.hc_hn      = hc_hn_ptr;
    g_hmx_f16_job.K          = 256;
    g_hmx_f16_job.M          = 8192;
    g_hmx_f16_job.B          = (int)B;
    g_hmx_f16_job.nbt        = ((int)B + 31) >> 5;
    g_hmx_f16_job.ntiles     = 64; /* 64 d_tiles x 4 streams */
    g_hmx_f16_job.ng_tot     = 4;
    g_hmx_f16_job.nchunks    = 4;
    g_hmx_f16_job.w_bits     = 4;
    g_hmx_f16_job.gs         = 64;
    g_hmx_f16_job.x_is_fp16  = 0;
    g_hmx_f16_job.y_is_fp16  = y_fp16;
    g_hmx_f16_job.w_tile32   = (g_cur_hc.up_s_va == 0u && g_cur_hc.up_b_va == 0u) ? 1 : 0;
    g_hmx_f16_job.x_even_odd = 1;
    g_hmx_f16_job.use_dma    = 0;
    g_hmx_f16_job.hc_fuse    = 1;
    g_hmx_f16_job.hc_hn_fp16 = hn_fp16;
    g_hmx_f16_job.y_tile_major = 0;

    for (int i = 0; i < HMX_SLOTS; i++) {
        atomic_store_explicit(&hmx_ready[i], 0, memory_order_relaxed);
        atomic_store_explicit(&hmx_done[i], 0, memory_order_relaxed);
    }
    dispatch_hvx(JOB_HMX_F16_XSCALE);
    dispatch_hvx(JOB_HMX_F16_PACKX);
    dispatch_hvx(JOB_HMX_F16_PIPE);
    t_up = qurt_sysclock_get_hw_ticks();
    dispatch_hvx(JOB_HMX_F16_HC_STORE);
    t_store = qurt_sysclock_get_hw_ticks();

    compute_resource_hmx_unlock(g_vtcm_rctx);
    /* Pack 6 stage times (us/4, 0..63 -> 5-bit each? No, pack pre/down/up in resp->reserved? Better: write 6 u32 after inj_out if B==128 and space) */
    uint32_t *prof = (uint32_t *)(g_io_base + g_cur_hc.y_off + B * Q4_D * (y_fp16 ? 2u : 4u) + (g_cur_hc.inj_w_va ? ((B * 16u + 63u) & ~63u) : 0u));
    if (g_cur_hc.sh_exp_va & 0x80u) {
        prof[0] = (uint32_t)(((t_pre   - start) * 1000u) / 19200u);
        prof[1] = (uint32_t)(((t_down  - t_pre) * 1000u) / 19200u);
        prof[2] = (uint32_t)(((t_dma   - t_down)* 1000u) / 19200u);
        prof[3] = (uint32_t)(((t_silu  - t_dma) * 1000u) / 19200u);
        prof[4] = (uint32_t)(((t_up    - t_silu)* 1000u) / 19200u);
        prof[5] = (uint32_t)(((t_store - t_up)  * 1000u) / 19200u);
    }
    resp->reserved = (uint32_t)(((t_store - start) * 1000u) / 19200u);
    return 1;
}

/* Direct FP16 HMX Macro-MoE (B=1..128): gate+up (shared X-pack) + HVX SwiGLU + down! */
static void hmx_f16_moe_silu(int tid) {
    hmx_f16_scratch_t *sc = hmx_f16_sc();
    const int B = g_hmx_f16_job.B;
    for (int b = tid; b < B; b += N_HVX_THREADS) {
        HVX_Vector *vg = (HVX_Vector *)sc->moe_g[b];
        const HVX_Vector *vu = (const HVX_Vector *)sc->moe_u[b];
        for (int v = 0; v < 16; v++) {
            HVX_Vector x = vg[v];
            vg[v] = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, hvx_fast_sigmoid_sf_fast(x)), vu[v]);
        }
    }
}

static void hmx_f16_moe_macro(const q4_cmd_moe_macro_t *cmd) {
    const uint32_t B = cmd->batch;
    const int use_dma = (cmd->flags & Q4_HMX_F_USE_DMA) != 0;

    const uint8_t  *base = (const uint8_t *)(uintptr_t)cmd->exp_va;
    const uint8_t  *wg = base;
    const uint16_t *sg = (const uint16_t *)(wg + 524288u);
    const uint16_t *bg = (const uint16_t *)(wg + 524288u + 32768u);
    const uint8_t  *wu = base + Q4_EXPERT_ONE;
    const uint16_t *su = (const uint16_t *)(wu + 524288u);
    const uint16_t *bu = (const uint16_t *)(wu + 524288u + 32768u);
    const uint8_t  *wd = base + 2u * Q4_EXPERT_ONE;
    const uint16_t *sd = (const uint16_t *)(wd + 524288u);
    const uint16_t *bd = (const uint16_t *)(wd + 524288u + 32768u);

    const void     *x_ptr = cmd->qx_va ? (const void *)(uintptr_t)cmd->qx_va
                                                  : (const void *)(g_io_base + cmd->x_off);
    const uint16_t *x_idx = cmd->qx_va ? (const uint16_t *)(g_io_base + cmd->x_off) : 0;
    void *Y               = (void *)(g_io_base + cmd->y_off);
    hmx_f16_scratch_t *sc = hmx_f16_sc();

    /* 1. gate (2048->512 Q4) + up (2048->512 Q4, shared X-pack!) -> VTCM moe_g, moe_u */
    hmx_f16_run_mat_ex(x_ptr, x_idx, wg, sg, bg, sc->moe_g[0], Q4_D, Q4_MOE_INTER, (int)B, 4, 64, 1, 0, use_dma, 1);
    hmx_f16_run_mat_ex(x_ptr, x_idx, wu, su, bu, sc->moe_u[0], Q4_D, Q4_MOE_INTER, (int)B, 4, 64, 1, 0, use_dma, 0);

    /* 2. HVX SwiGLU: moe_g = silu(moe_g) * moe_u in VTCM */
    dispatch_hvx(JOB_HMX_F16_MOE_SILU);

    /* 3. down (512->2048 Q4, FP32 VTCM input) -> Y[B][2048] */
    hmx_f16_run_mat_ex(sc->moe_g[0], 0, wd, sd, bd, Y, Q4_MOE_INTER, Q4_D, (int)B, 4, 64, 0, 0, use_dma, 1);
}

static int hmx_f16_moe_macro_cmd(q4_npu_resp_t *resp) {
    if (!g_hmx_mode || !g_hmx) { resp->status = -2; return 0; }
    const q4_cmd_moe_macro_t *cmd = &g_cur_moe_macro;
    if (cmd->batch < 1u || cmd->batch > Q4_HMX_FP16_MAX_B || !cmd->exp_va) {
        resp->status = -3;
        return 0;
    }

    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) { resp->status = -6; return 0; }
    hmx_f16_moe_macro(cmd);
    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks() - start) * 1000u) / 19200u);
    return 1;
}

static uint32_t hmx_f16_moe_list(const q4_cmd_moe_list_t *cmd, q4_npu_resp_t *resp) {
    if (!g_hmx_mode || !g_hmx) { resp->status = -2; return 0; }
    const uint32_t y_row = Q4_D * sizeof(float);
    uint32_t rows = 0;
    if (cmd->count == 0 || cmd->count > Q4_MOE_LIST_MAX || !cmd->qx_va || !cmd->qx_rows ||
        (cmd->x_off | cmd->y_off) & 127u || cmd->x_off >= g_hmx_io_size ||
        cmd->count * Q4_MOE_LIST_INDEX_STRIDE > g_hmx_io_size - cmd->x_off ||
        cmd->y_off >= g_hmx_io_size) {
        resp->status = -3;
        return 0;
    }
    for (uint32_t i = 0; i < cmd->count; i++) {
        uint32_t batch = cmd->items[i].batch;
        if (!cmd->items[i].exp_va || batch == 0 || batch > Q4_HMX_FP16_MAX_B) {
            resp->status = -3;
            return 0;
        }
        const uint16_t *idx = (const uint16_t *)(g_io_base + cmd->x_off + i * Q4_MOE_LIST_INDEX_STRIDE);
        for (uint32_t b = 0; b < batch; b++) {
            if (idx[b] >= cmd->qx_rows) { resp->status = -3; return 0; }
        }
        rows += batch;
    }
    uint32_t y_size = rows * y_row;
    if (rows > Q4_MOE_LIST_MAX_TOKENS || y_size > g_hmx_io_size - cmd->y_off) {
        resp->status = -3;
        return 0;
    }

    uint64_t start = qurt_sysclock_get_hw_ticks();
    if (compute_resource_hmx_lock(g_vtcm_rctx)) { resp->status = -6; return 0; }
    uint32_t y_off = cmd->y_off;
    for (uint32_t i = 0; i < cmd->count; i++) {
        q4_cmd_moe_macro_t item = {
            .exp_va = cmd->items[i].exp_va, .batch = cmd->items[i].batch, .qx_va = cmd->qx_va, .flags = cmd->flags,
            .x_off = cmd->x_off + i * Q4_MOE_LIST_INDEX_STRIDE, .y_off = y_off,
        };
        hmx_f16_moe_macro(&item);
        y_off += item.batch * y_row;
    }
    compute_resource_hmx_unlock(g_vtcm_rctx);
    resp->reserved = (uint32_t)(((qurt_sysclock_get_hw_ticks() - start) * 1000u) / 19200u);
    return y_size;
}
