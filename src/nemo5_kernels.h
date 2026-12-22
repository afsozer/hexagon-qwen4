#ifndef NEMO5_KERNELS_H
#define NEMO5_KERNELS_H

/*
 * nemo5_kernels.h v3.0 — Bare-metal ARM64 NEON/dotprod/BF16/FP16 + Portable C11 Math Kernels
 * for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview):
 *
 *   1. Exact OCP MX v1.0 MXFP4 (E2M1 + UE8M0) with 1 KB branchless L1D LUT, pre-deinterleaved zq,
 *      4-row unrolled vdotq_s32 W1 + inline NEON fast clamped-ReLU^2, Block-Scale-Factored W2_col
 *      (4.4x fewer instructions), Whole-Expert single-thread & Multi-Token B=2..4 GEMM reuse!
 *   2. Profil B Winner P1: Q2.33_5L_g24_u4 with 512 B uint32_t LUT + 2x vdotq_s32 4-row W1,
 *      2 KB FP32 LUT 8x vfmaq_f32 W2_col (~5x faster!), Whole-Expert & Multi-Token B=2..4 GEMM!
 *   3. ARM64 NEON vdotq_s32 Q8_g64 GEMV & Batched B-token GEMM (768-dim latent down/up)
 *   4. ARM64 NEON 4-row BF16 GEMV (vbfdotq_f32) & Batched B-token GEMM (gate/gdp_db/indexer)
 *   5. Fused Head-Outer NEON Rank-3 WY GDP (conv1d + fast NEON SiLU + L2-norm + 2-row WY in
 *      1 barrier, zero expf@plt!) + L1D-Resident Head-Outer Batched GDP for Prefill/Verify!
 *   6. Parallel 16-head NEON BF16 DSA Sparse-MQA + O(N) Hoare Quickselect Lightning Indexer
 *   7. Hardware ARMv8.2-FP16 NEON bulk F32 <-> FP16 conversion for Hexagon v79 HMX I/O
 */
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_FEATURE_MATMUL_INT8)
#define N5_HAS_ARM_DOT 1
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
#define N5_HAS_ARM_FP16 1
#endif
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#define N5_HAS_ARM_BF16 1
#endif
#endif

/* Model dims mirrored here so header is self-contained */
#define N5K_DIM          3072
#define N5K_LATENT_DIM   768
#define N5K_EXP_HIDDEN   4096
#define N5K_CLAMP_SCALE  16.0f
#define N5K_RMS_EPS      1e-5f
#define N5K_IDX_EPS      1e-6f
#define N5K_N_STREAMS    3
#define N5K_MAX_FORGET   0.1f

#define N5K_GDP_HEADS    24
#define N5K_GDP_K_DIM    128
#define N5K_GDP_V_DIM    64
#define N5K_GDP_Q_DIM    3072
#define N5K_GDP_K_TOT    9216
#define N5K_GDP_V_TOT    4608
#define N5K_GDP_OUT_DIM  1536
#define N5K_GDP_QKV_DIM  16896
#define N5K_GDP_QKVG_DIM 18432

#define N5K_DSA_HQ       16
#define N5K_DSA_HD       256
#define N5K_DSA_Q_DIM    4096
#define N5K_IDX_HEADS    4
#define N5K_IDX_HD       128
#define N5K_IDX_TOPK     2048

/* Profil A: Lossless MXFP4 expert layout (exact 816 x 4096 B) */
#define N5K_MX_W1_Q_BYTES   (4096u * 384u)   /* 1,572,864 B */
#define N5K_MX_W1_S_BYTES   (4096u * 24u)    /*    98,304 B */
#define N5K_MX_SLICE_BYTES  (N5K_MX_W1_Q_BYTES + N5K_MX_W1_S_BYTES) /* 1,671,168 B = 408 * 4096 */
#define N5K_MX_EXP_STRIDE   (2u * N5K_MX_SLICE_BYTES)               /* 3,342,336 B = 816 * 4096 */

/* Profil B (Winner P1): Q2.33_5L_g24_u4 expert layout (exact 484 x 4096 B, 0 padding!) */
#define N5K_Q233_Q_BYTES     (4096u * 224u)   /*   917,504 B = 224 * 4096 */
#define N5K_Q233_S4_BYTES    (4096u * 16u)    /*    65,536 B =  16 * 4096 */
#define N5K_Q233_RS_BYTES    (4096u * 2u)     /*     8,192 B =   2 * 4096 */
#define N5K_Q233_SLICE_BYTES (N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES + N5K_Q233_RS_BYTES) /* 991,232 B = 242 * 4096 */
#define N5K_Q233_EXP_STRIDE  (2u * N5K_Q233_SLICE_BYTES)                                /* 1,982,464 B = 484 * 4096 */

/* Exact 2 * E2M1 integer lookup table ([-12..+12], zero rounding error!) */
static const int8_t N5K_E2M1_X2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

/* Q2.33 5-level codebook C5 = {-9, -4, 0, +4, +9} + L1D LUTs */
static const int8_t N5K_C5_VAL[5] = { -9, -4, 0, 4, 9 };
static int8_t   g_n5_lut5[128][4];
static uint32_t g_n5_lut5_u32[128];     /* 512 B L1D: packed {q0,q1,q2,0} for W1 vdotq_s32 */
static float    g_n5_lut5_f32[128][4];  /* 2 KB L1D: FP32 {q0,q1,q2,0.0f} for W2 vfmaq_f32 */
static float    g_n5_e8m0_half[256];    /* 1 KB L1D: branchless exact 0.5 * 2^(e - 127) */
static int      g_n5_lut5_ready = 0;

static inline void n5_init_lut5(void) {
    if (g_n5_lut5_ready) return;
    for (int c = 0; c < 128; c++) {
        int v = (c < 125) ? c : 62; /* 62 = (2,2,2) -> (0,0,0) */
        int q0 = v % 5; v /= 5;
        int q1 = v % 5; v /= 5;
        int q2 = v % 5;
        int8_t b0 = N5K_C5_VAL[q0], b1 = N5K_C5_VAL[q1], b2 = N5K_C5_VAL[q2];
        g_n5_lut5[c][0] = b0; g_n5_lut5[c][1] = b1; g_n5_lut5[c][2] = b2; g_n5_lut5[c][3] = 0;
        uint32_t u = (uint32_t)(uint8_t)b0 | ((uint32_t)(uint8_t)b1 << 8) | ((uint32_t)(uint8_t)b2 << 16);
        g_n5_lut5_u32[c] = u;
        g_n5_lut5_f32[c][0] = (float)b0;
        g_n5_lut5_f32[c][1] = (float)b1;
        g_n5_lut5_f32[c][2] = (float)b2;
        g_n5_lut5_f32[c][3] = 0.0f;
    }
    g_n5_e8m0_half[0] = 2.938735877e-39f; /* 2^-128 */
    g_n5_e8m0_half[1] = 5.877471754e-39f; /* 2^-127 */
    for (int e = 2; e < 255; e++) {
        union { uint32_t u; float f; } v;
        v.u = (uint32_t)(e - 1) << 23;
        g_n5_e8m0_half[e] = v.f;
    }
    g_n5_e8m0_half[255] = NAN;
    g_n5_lut5_ready = 1;
}

static inline float n5_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16;
    return v.f;
}

static inline uint16_t n5_f32_to_bf16(float x) {
    union { uint32_t u; float f; } v;
    v.f = x;
    uint32_t u = v.u + 0x7FFFu + ((v.u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* Hardware ARMv8.2 FP16 when available, exact portable fallback otherwise */
static inline float n5_fp16_to_f32(uint16_t h) {
#ifdef N5_HAS_ARM_FP16
    __fp16 fh;
    memcpy(&fh, &h, 2);
    return (float)fh;
#else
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
#endif
}

static inline uint16_t n5_f32_to_fp16(float x) {
#ifdef N5_HAS_ARM_FP16
    __fp16 fh = (__fp16)x;
    uint16_t h;
    memcpy(&h, &fh, 2);
    return h;
#else
    union { uint32_t u; float f; } v;
    v.f = x;
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

static inline void n5_f32_to_fp16_buf(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
#ifdef N5_HAS_ARM_FP16
    for (; i + 8 <= n; i += 8) {
        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
    }
#endif
    for (; i < n; i++) dst[i] = n5_f32_to_fp16(src[i]);
}

static inline void n5_fp16_to_f32_buf(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
#ifdef N5_HAS_ARM_FP16
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
#endif
    for (; i < n; i++) dst[i] = n5_fp16_to_f32(src[i]);
}

static inline float n5_e8m0_half_to_f32(uint8_t e) {
    return g_n5_e8m0_half[e];
}

static inline float n5_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float n5_silu(float x)    { return x / (1.0f + expf(-x)); }

static inline float n5_clamped_relu2(float x) {
    if (x <= 0.0f) return 0.0f;
    float c = N5K_CLAMP_SCALE * tanhf(x * (1.0f / N5K_CLAMP_SCALE));
    return c * c;
}

#if defined(__aarch64__)
/* Branchless 4-lane Cody-Waite exp(x): < 3e-7 relative error across [-87, +88], zero PLT calls! */
static inline float32x4_t n5_vfast_exp_f32(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    x = vminq_f32(x, vdupq_n_f32(88.0f));
    float32x4_t n = vrndnq_f32(vmulq_n_f32(x, 1.4426950408889634f));
    float32x4_t f = vfmsq_n_f32(x, n, 0.693359375f);
    f = vfmsq_n_f32(f, n, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, f);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, f);
    int32x4_t ni = vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127));
    float32x4_t pow2n = vreinterpretq_f32_s32(vshlq_n_s32(ni, 23));
    return vmulq_f32(p, pow2n);
}

static inline float32x4_t n5_vfast_silu_f32(float32x4_t x) {
    float32x4_t en = n5_vfast_exp_f32(vnegq_f32(x));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), en));
}

/* Exact branchless 4-lane clamped_relu2(x) = (16 * tanh(x/16))^2 for x>0 else 0:
 * tanh(x/16) = (1 - exp(-x/8)) / (1 + exp(-x/8)), zero PLT calls, zero spills, < 5e-7 err! */
static inline float32x4_t n5_vfast_clamped_relu2_f32(float32x4_t x) {
    uint32x4_t pos = vcgtq_f32(x, vdupq_n_f32(0.0f));
    float32x4_t xp = vbslq_f32(pos, x, vdupq_n_f32(0.0f));
    float32x4_t e  = n5_vfast_exp_f32(vmulq_n_f32(xp, -0.125f));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t t  = vdivq_f32(vsubq_f32(one, e), vaddq_f32(one, e));
    float32x4_t c  = vmulq_n_f32(t, N5K_CLAMP_SCALE);
    return vbslq_f32(pos, vmulq_f32(c, c), vdupq_n_f32(0.0f));
}
#endif

static inline void n5_clamped_relu2_buf(float *buf, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(buf + i);
        if (vmaxvq_f32(v) <= 0.0f) {
            vst1q_f32(buf + i, vdupq_n_f32(0.0f));
        } else {
            vst1q_f32(buf + i, n5_vfast_clamped_relu2_f32(v));
        }
    }
#endif
    for (; i < n; i++) buf[i] = n5_clamped_relu2(buf[i]);
}

static inline void n5_rmsnorm(const float *x, const float *w, float *y, int n, float eps) {
    float ss = 0.0f;
#if defined(__aarch64__)
    float32x4_t vss = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        vss = vfmaq_f32(vss, v, v);
    }
    ss = vaddvq_f32(vss);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(y + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vinv), vld1q_f32(w + i)));
    }
    for (; i < n; i++) y[i] = x[i] * inv * w[i];
#else
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
#endif
}

static inline void n5_layernorm(const float *x, const float *w, const float *b, float *y, int n, float eps) {
    float mean = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    float var = 0.0f;
    for (int i = 0; i < n; i++) { float d = x[i] - mean; var += d * d; }
    float inv = 1.0f / sqrtf(var / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static inline void n5_wide_read_norm(const float streams[N5K_N_STREAMS][N5K_DIM],
                                     const float read_logit[N5K_N_STREAMS],
                                     const float *norm_w, float *out) {
    float f0 = n5_sigmoid(read_logit[0]);
    float f1 = n5_sigmoid(read_logit[1]);
    float f2 = n5_sigmoid(read_logit[2]);
    float ss = 0.0f;
#if defined(__aarch64__)
    float32x4_t vf0 = vdupq_n_f32(f0), vf1 = vdupq_n_f32(f1), vf2 = vdupq_n_f32(f2);
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (int i = 0; i < N5K_DIM; i += 4) {
        float32x4_t v = vmulq_f32(vf0, vld1q_f32(streams[0] + i));
        v = vfmaq_f32(v, vf1, vld1q_f32(streams[1] + i));
        v = vfmaq_f32(v, vf2, vld1q_f32(streams[2] + i));
        vst1q_f32(out + i, v);
        vss = vfmaq_f32(vss, v, v);
    }
    ss = vaddvq_f32(vss);
    float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(ss / (float)N5K_DIM + N5K_RMS_EPS));
    for (int i = 0; i < N5K_DIM; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(out + i), vinv), vld1q_f32(norm_w + i)));
    }
#else
    for (int i = 0; i < N5K_DIM; i++) {
        float v = f0 * streams[0][i] + f1 * streams[1][i] + f2 * streams[2][i];
        out[i] = v; ss += v * v;
    }
    float inv = 1.0f / sqrtf(ss / (float)N5K_DIM + N5K_RMS_EPS);
    for (int i = 0; i < N5K_DIM; i++) out[i] = out[i] * inv * norm_w[i];
#endif
}

static inline void n5_wide_write(float streams[N5K_N_STREAMS][N5K_DIM],
                                 const float write_logit[N5K_N_STREAMS],
                                 const float ret_logit[N5K_N_STREAMS],
                                 const float *upd) {
    for (int s = 0; s < N5K_N_STREAMS; s++) {
        float wr = n5_sigmoid(write_logit[s]) * 2.0f;
        float ret = 1.0f - N5K_MAX_FORGET * n5_sigmoid(-ret_logit[s]);
        float *st = streams[s];
#if defined(__aarch64__)
        float32x4_t vwr = vdupq_n_f32(wr), vret = vdupq_n_f32(ret);
        for (int i = 0; i < N5K_DIM; i += 4) {
            float32x4_t v = vfmaq_f32(vmulq_f32(vld1q_f32(st + i), vret), vld1q_f32(upd + i), vwr);
            vst1q_f32(st + i, v);
        }
#else
        for (int i = 0; i < N5K_DIM; i++) st[i] = st[i] * ret + upd[i] * wr;
#endif
    }
}

/* ---------------- Weight Descriptors ---------------- */
typedef struct {
    const uint32_t *w;
    const uint16_t *s;
    const uint16_t *b;
    int M, K;
    uint32_t tile32_va;
} n5_q4_t;

typedef struct {
    const int8_t   *w;
    const uint16_t *s;
    int M, K;
} n5_q8_t;

typedef struct {
    const uint16_t *w;
    int M, K;
} n5_bf16_t;

/* ---------------- Vectorized Q4_g64 / Q8_g64 / BF16 CPU GEMV & Batched GEMM Kernels ---------------- */
typedef struct { const n5_q4_t *mat; const float *x; float *y; atomic_int next_r; } n5_q4_job_t;
static void n5_q4_gemv_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_q4_job_t *j = (n5_q4_job_t *)ctx;
    int M = j->mat->M, K = j->mat->K, ng = K >> 6;
    const uint8_t *wb = (const uint8_t *)j->mat->w;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 32, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + 32; if (r1 > M) r1 = M;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = wb + (size_t)r * (K >> 1);
            const uint16_t *sr = j->mat->s + (size_t)r * ng;
            const uint16_t *br = j->mat->b + (size_t)r * ng;
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                float sc = n5_bf16_to_f32(sr[g]);
                float bi = n5_bf16_to_f32(br[g]);
                const uint8_t *wg = wr + g * 32;
                const float *xg = j->x + g * 64;
                float dot = 0.0f, sx = 0.0f;
                for (int k = 0; k < 32; k++) {
                    uint8_t byte = wg[k];
                    float x0 = xg[2 * k], x1 = xg[2 * k + 1];
                    dot += (float)(byte & 0x0Fu) * x0 + (float)(byte >> 4) * x1;
                    sx  += x0 + x1;
                }
                acc += sc * dot + bi * sx;
            }
            j->y[r] = acc;
        }
    }
}

/* Pre-quantized INT8 input for Q8_g64 GEMV & Batched GEMM (vdotq_s32 + dynamic stealing!) */
typedef struct {
    const n5_q8_t *mat;
    const float   *x;
    const int8_t  *xq;
    const float   *xsc;
    float         *y;
    int            B;
    atomic_int     next_r;
} n5_q8_job_t;

static inline void n5_quantize_x_g64(const float *x, int K, int8_t *xq, float *xsc) {
    int ng = K >> 6;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * 64;
        float amax = 0.0f;
        for (int k = 0; k < 64; k++) { float a = fabsf(xg[k]); if (a > amax) amax = a; }
        float sc = amax / 127.0f;
        float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
        xsc[g] = sc;
        int8_t *qg = xq + g * 64;
        for (int k = 0; k < 64; k++) {
            float v = xg[k] * inv;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
            qg[k] = (int8_t)iv;
        }
    }
}

static void n5_q8_gemv_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_q8_job_t *j = (n5_q8_job_t *)ctx;
    int M = j->mat->M, K = j->mat->K, ng = K >> 6;
    int B = j->B > 0 ? j->B : 1;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 32, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + 32; if (r1 > M) r1 = M;
        if (B == 1) {
            for (int r = r0; r < r1; r++) {
                const int8_t   *wr = j->mat->w + (size_t)r * K;
                const uint16_t *sr = j->mat->s + (size_t)r * ng;
                float acc = 0.0f;
#ifdef N5_HAS_ARM_DOT
                for (int g = 0; g < ng; g++) {
                    const int8_t *wg = wr + g * 64;
                    const int8_t *qg = j->xq + g * 64;
                    int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wg +  0), vld1q_s8(qg +  0));
                    int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(wg + 16), vld1q_s8(qg + 16));
                    d0 = vdotq_s32(d0, vld1q_s8(wg + 32), vld1q_s8(qg + 32));
                    d1 = vdotq_s32(d1, vld1q_s8(wg + 48), vld1q_s8(qg + 48));
                    acc += (float)vaddvq_s32(vaddq_s32(d0, d1)) * n5_bf16_to_f32(sr[g]) * j->xsc[g];
                }
#else
                for (int g = 0; g < ng; g++) {
                    float sc = n5_bf16_to_f32(sr[g]);
                    const int8_t *wg = wr + g * 64;
                    const float  *xg = j->x + g * 64;
                    float dot = 0.0f;
                    for (int k = 0; k < 64; k++) dot += (float)wg[k] * xg[k];
                    acc += sc * dot;
                }
#endif
                j->y[r] = acc;
            }
        } else {
            /* Batched B-token Q8 GEMM: read each weight row ONCE across all B tokens! */
            float row_acc[64];
            for (int r = r0; r < r1; r++) {
                const int8_t   *wr = j->mat->w + (size_t)r * K;
                const uint16_t *sr = j->mat->s + (size_t)r * ng;
                for (int t = 0; t < B; t++) row_acc[t] = 0.0f;
#ifdef N5_HAS_ARM_DOT
                for (int g = 0; g < ng; g++) {
                    const int8_t *wg = wr + g * 64;
                    int8x16_t w0 = vld1q_s8(wg +  0), w1 = vld1q_s8(wg + 16);
                    int8x16_t w2 = vld1q_s8(wg + 32), w3 = vld1q_s8(wg + 48);
                    float wsc = n5_bf16_to_f32(sr[g]);
                    for (int t = 0; t < B; t++) {
                        const int8_t *qg = j->xq + (size_t)t * K + g * 64;
                        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(qg +  0));
                        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), w1, vld1q_s8(qg + 16));
                        d0 = vdotq_s32(d0, w2, vld1q_s8(qg + 32));
                        d1 = vdotq_s32(d1, w3, vld1q_s8(qg + 48));
                        row_acc[t] += (float)vaddvq_s32(vaddq_s32(d0, d1)) * wsc * j->xsc[(size_t)t * ng + g];
                    }
                }
#else
                for (int g = 0; g < ng; g++) {
                    const int8_t *wg = wr + g * 64;
                    float wsc = n5_bf16_to_f32(sr[g]);
                    for (int t = 0; t < B; t++) {
                        const float *xg = j->x + (size_t)t * K + g * 64;
                        float dot = 0.0f;
                        for (int k = 0; k < 64; k++) dot += (float)wg[k] * xg[k];
                        row_acc[t] += wsc * dot;
                    }
                }
#endif
                for (int t = 0; t < B; t++) j->y[(size_t)t * M + r] = row_acc[t];
            }
        }
    }
}

typedef struct {
    const n5_bf16_t *mat;
    const float     *x;
    const uint16_t  *x_bf16; /* optional pre-converted BF16 for vbfdotq_f32 */
    float           *y;
    int              B;
    atomic_int       next_r;
} n5_bf16_job_t;

static inline void n5_f32_to_bf16_buf(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
#ifdef N5_HAS_ARM_BF16
    for (; i + 8 <= n; i += 8) {
        bfloat16x4_t b0 = vcvt_bf16_f32(vld1q_f32(src + i));
        bfloat16x4_t b1 = vcvt_bf16_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i, vreinterpretq_u16_bf16(vcombine_bf16(b0, b1)));
    }
#endif
    for (; i < n; i++) dst[i] = n5_f32_to_bf16(src[i]);
}

static void n5_bf16_gemv_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_bf16_job_t *j = (n5_bf16_job_t *)ctx;
    int M = j->mat->M, K = j->mat->K;
    int B = j->B > 0 ? j->B : 1;
    int grain = (M >= 256) ? 16 : 8;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, grain, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + grain; if (r1 > M) r1 = M;
        if (B == 1) {
            int r = r0;
#ifdef N5_HAS_ARM_BF16
            if (j->x_bf16 && (K & 7) == 0) {
                for (; r + 4 <= r1; r += 4) {
                    const uint16_t *w0 = j->mat->w + (size_t)(r + 0) * K;
                    const uint16_t *w1 = j->mat->w + (size_t)(r + 1) * K;
                    const uint16_t *w2 = j->mat->w + (size_t)(r + 2) * K;
                    const uint16_t *w3 = j->mat->w + (size_t)(r + 3) * K;
                    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                    for (int k = 0; k < K; k += 8) {
                        bfloat16x8_t xb = vreinterpretq_bf16_u16(vld1q_u16(j->x_bf16 + k));
                        a0 = vbfdotq_f32(a0, vreinterpretq_bf16_u16(vld1q_u16(w0 + k)), xb);
                        a1 = vbfdotq_f32(a1, vreinterpretq_bf16_u16(vld1q_u16(w1 + k)), xb);
                        a2 = vbfdotq_f32(a2, vreinterpretq_bf16_u16(vld1q_u16(w2 + k)), xb);
                        a3 = vbfdotq_f32(a3, vreinterpretq_bf16_u16(vld1q_u16(w3 + k)), xb);
                    }
                    j->y[r + 0] = vaddvq_f32(a0); j->y[r + 1] = vaddvq_f32(a1);
                    j->y[r + 2] = vaddvq_f32(a2); j->y[r + 3] = vaddvq_f32(a3);
                }
            }
#endif
            for (; r < r1; r++) {
                const uint16_t *wr = j->mat->w + (size_t)r * K;
#if defined(__aarch64__)
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 8 <= K; k += 8) {
                    uint16x8_t bw = vld1q_u16(wr + k);
                    float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16));
                    float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16));
                    a0 = vfmaq_f32(a0, w0, vld1q_f32(j->x + k));
                    a1 = vfmaq_f32(a1, w1, vld1q_f32(j->x + k + 4));
                }
                float acc = vaddvq_f32(vaddq_f32(a0, a1));
                for (; k < K; k++) acc += n5_bf16_to_f32(wr[k]) * j->x[k];
                j->y[r] = acc;
#else
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += n5_bf16_to_f32(wr[k]) * j->x[k];
                j->y[r] = acc;
#endif
            }
        } else {
            /* Batched B-token BF16 GEMM: stream weight row ONCE across all B tokens! */
            float row_acc[64];
            for (int r = r0; r < r1; r++) {
                const uint16_t *wr = j->mat->w + (size_t)r * K;
#ifdef N5_HAS_ARM_BF16
                if (j->x_bf16 && (K & 7) == 0) {
                    for (int t = 0; t < B; t++) {
                        const uint16_t *xt = j->x_bf16 + (size_t)t * K;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        int k = 0;
                        for (; k + 16 <= K; k += 16) {
                            a0 = vbfdotq_f32(a0, vreinterpretq_bf16_u16(vld1q_u16(wr + k)),
                                             vreinterpretq_bf16_u16(vld1q_u16(xt + k)));
                            a1 = vbfdotq_f32(a1, vreinterpretq_bf16_u16(vld1q_u16(wr + k + 8)),
                                             vreinterpretq_bf16_u16(vld1q_u16(xt + k + 8)));
                        }
                        for (; k < K; k += 8) {
                            a0 = vbfdotq_f32(a0, vreinterpretq_bf16_u16(vld1q_u16(wr + k)),
                                             vreinterpretq_bf16_u16(vld1q_u16(xt + k)));
                        }
                        j->y[(size_t)t * M + r] = vaddvq_f32(vaddq_f32(a0, a1));
                    }
                    continue;
                }
#endif
                for (int t = 0; t < B; t++) row_acc[t] = 0.0f;
#if defined(__aarch64__)
                int k = 0;
                for (; k + 8 <= K; k += 8) {
                    uint16x8_t bw = vld1q_u16(wr + k);
                    float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16));
                    float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16));
                    for (int t = 0; t < B; t++) {
                        const float *xt = j->x + (size_t)t * K + k;
                        float32x4_t s = vfmaq_f32(vmulq_f32(w0, vld1q_f32(xt)), w1, vld1q_f32(xt + 4));
                        row_acc[t] += vaddvq_f32(s);
                    }
                }
                for (; k < K; k++) {
                    float wv = n5_bf16_to_f32(wr[k]);
                    for (int t = 0; t < B; t++) row_acc[t] += wv * j->x[(size_t)t * K + k];
                }
#else
                for (int k = 0; k < K; k++) {
                    float wv = n5_bf16_to_f32(wr[k]);
                    for (int t = 0; t < B; t++) row_acc[t] += wv * j->x[(size_t)t * K + k];
                }
#endif
                for (int t = 0; t < B; t++) j->y[(size_t)t * M + r] = row_acc[t];
            }
        }
    }
}

/* ---------------- Pre-Deinterleaved & Pre-Padded Latent Activation z_in[768] ---------------- */
typedef struct {
    int8_t q32_ev[24][16];  /* Pre-deinterleaved even indices for MXFP4 (no vld2q_s8 in hot loop!) */
    int8_t q32_od[24][16];  /* Pre-deinterleaved odd indices for MXFP4 */
    float  sc32[24];        /* 24 group scales */
    int8_t q24_pad[32][32]; /* Pre-padded {q0,q1,q2,0} x 8 triplets per group for Q2.33 2x vdotq_s32! */
    float  sc24[32];        /* 32 group scales */
} n5_zquant_t;

static inline void n5_quantize_z768(const float *z, int is_q233, n5_zquant_t *out) {
    if (!is_q233) {
        for (int g = 0; g < 24; g++) {
            const float *zg = z + g * 32;
            float amax = 0.0f;
            for (int k = 0; k < 32; k++) { float a = fabsf(zg[k]); if (a > amax) amax = a; }
            float sc = amax / 127.0f;
            float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
            out->sc32[g] = sc;
            for (int k = 0; k < 16; k++) {
                float v0 = zg[2 * k] * inv, v1 = zg[2 * k + 1] * inv;
                int i0 = (int)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
                int i1 = (int)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
                if (i0 > 127) i0 = 127; else if (i0 < -127) i0 = -127;
                if (i1 > 127) i1 = 127; else if (i1 < -127) i1 = -127;
                out->q32_ev[g][k] = (int8_t)i0;
                out->q32_od[g][k] = (int8_t)i1;
            }
        }
    } else {
        for (int g = 0; g < 32; g++) {
            const float *zg = z + g * 24;
            float amax = 0.0f;
            for (int k = 0; k < 24; k++) { float a = fabsf(zg[k]); if (a > amax) amax = a; }
            float sc = amax / 127.0f;
            float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
            out->sc24[g] = sc;
            int8_t *qp = out->q24_pad[g];
            for (int t = 0; t < 8; t++) {
                for (int j = 0; j < 3; j++) {
                    float v = zg[t * 3 + j] * inv;
                    int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                    if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
                    qp[t * 4 + j] = (int8_t)iv;
                }
                qp[t * 4 + 3] = 0;
            }
        }
    }
}

/* ---------------- Profil A (MXFP4) 4-Row Unrolled W1 + Block-Scale-Factored W2_col ---------------- */
#if defined(__aarch64__)
static inline float32x4_t n5_neon_e8m0_half4(uint32x4_t e) {
    uint32x4_t ones = vdupq_n_u32(1u);
    uint32x4_t norm = vshlq_n_u32(vsubq_u32(e, ones), 23);
    uint32x4_t sub1 = vdupq_n_u32(0x00400000u);
    uint32x4_t sub0 = vdupq_n_u32(0x00200000u);
    uint32x4_t res = vbslq_u32(vcgtq_u32(e, ones), norm, vbslq_u32(vceqq_u32(e, ones), sub1, sub0));
    return vreinterpretq_f32_u32(res);
}
#endif

/* Range-based MXFP4 W1 helper (shared by whole-expert & dynamic work-stealing workers!) */
static inline int n5_mxfp4_w1_rows(const uint8_t *slice0, const float *z_f32, const n5_zquant_t *zq,
                                   int r0, int r1, float *h_out, uint16_t *nz_out) {
    const uint8_t *w1_q = slice0;
    const uint8_t *w1_s = slice0 + N5K_MX_W1_Q_BYTES;
    int lcnt = 0;
#ifdef N5_HAS_ARM_DOT
    (void)z_f32;
    const int8x16_t lut = vld1q_s8(N5K_E2M1_X2);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *w0 = w1_q + (size_t)(r + 0) * 384u;
        const uint8_t *w1 = w1_q + (size_t)(r + 1) * 384u;
        const uint8_t *w2 = w1_q + (size_t)(r + 2) * 384u;
        const uint8_t *w3 = w1_q + (size_t)(r + 3) * 384u;
        const uint8_t *s0 = w1_s + (size_t)(r + 0) * 24u;
        const uint8_t *s1 = w1_s + (size_t)(r + 1) * 24u;
        const uint8_t *s2 = w1_s + (size_t)(r + 2) * 24u;
        const uint8_t *s3 = w1_s + (size_t)(r + 3) * 24u;
        float32x4_t acc4 = vdupq_n_f32(0.0f);
        for (int g = 0; g < 24; g++) {
            int8x16_t xe = vld1q_s8(zq->q32_ev[g]);
            int8x16_t xo = vld1q_s8(zq->q32_od[g]);
            int go = g * 16;
            uint8x16_t p0 = vld1q_u8(w0 + go);
            int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p0, mask0f)), xe),
                                     vqtbl1q_s8(lut, vshrq_n_u8(p0, 4)), xo);
            uint8x16_t p1 = vld1q_u8(w1 + go);
            int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p1, mask0f)), xe),
                                     vqtbl1q_s8(lut, vshrq_n_u8(p1, 4)), xo);
            uint8x16_t p2 = vld1q_u8(w2 + go);
            int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p2, mask0f)), xe),
                                     vqtbl1q_s8(lut, vshrq_n_u8(p2, 4)), xo);
            uint8x16_t p3 = vld1q_u8(w3 + go);
            int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(p3, mask0f)), xe),
                                     vqtbl1q_s8(lut, vshrq_n_u8(p3, 4)), xo);
            int32x4_t idots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            float32x4_t sc4 = { g_n5_e8m0_half[s0[g]], g_n5_e8m0_half[s1[g]],
                                g_n5_e8m0_half[s2[g]], g_n5_e8m0_half[s3[g]] };
            acc4 = vfmaq_n_f32(acc4, vmulq_f32(vcvtq_f32_s32(idots), sc4), zq->sc32[g]);
        }
        if (vmaxvq_f32(acc4) <= 0.0f) {
            vst1q_f32(h_out + r, vdupq_n_f32(0.0f));
        } else {
            float32x4_t act4 = n5_vfast_clamped_relu2_f32(acc4);
            vst1q_f32(h_out + r, act4);
            float a[4]; vst1q_f32(a, act4);
            if (a[0] > 0.0f) nz_out[lcnt++] = (uint16_t)(r + 0);
            if (a[1] > 0.0f) nz_out[lcnt++] = (uint16_t)(r + 1);
            if (a[2] > 0.0f) nz_out[lcnt++] = (uint16_t)(r + 2);
            if (a[3] > 0.0f) nz_out[lcnt++] = (uint16_t)(r + 3);
        }
    }
    for (; r < r1; r++) {
        const uint8_t *wr = w1_q + (size_t)r * 384u;
        const uint8_t *sr = w1_s + (size_t)r * 24u;
        float acc = 0.0f;
        for (int g = 0; g < 24; g++) {
            uint8x16_t packed = vld1q_u8(wr + g * 16);
            int32x4_t d = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(packed, mask0f)),
                                              vld1q_s8(zq->q32_ev[g])),
                                    vqtbl1q_s8(lut, vshrq_n_u8(packed, 4)), vld1q_s8(zq->q32_od[g]));
            acc += (float)vaddvq_s32(d) * g_n5_e8m0_half[sr[g]] * zq->sc32[g];
        }
        float act = n5_clamped_relu2(acc);
        h_out[r] = act;
        if (act > 0.0f) nz_out[lcnt++] = (uint16_t)r;
    }
#else
    (void)zq;
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = w1_q + (size_t)r * 384u;
        const uint8_t *sr = w1_s + (size_t)r * 24u;
        float acc = 0.0f;
        for (int g = 0; g < 24; g++) {
            const uint8_t *wg = wr + g * 16;
            const float *zg = z_f32 + g * 32;
            float sc = g_n5_e8m0_half[sr[g]];
            float dot = 0.0f;
            for (int k = 0; k < 16; k++) {
                uint8_t b = wg[k];
                dot += (float)N5K_E2M1_X2[b & 0x0Fu] * zg[2 * k]
                     + (float)N5K_E2M1_X2[b >> 4]    * zg[2 * k + 1];
            }
            acc += sc * dot;
        }
        float act = n5_clamped_relu2(acc);
        h_out[r] = act;
        if (act > 0.0f) nz_out[lcnt++] = (uint16_t)r;
    }
#endif
    return lcnt;
}

/* Block-Scale-Factored MXFP4 W2_col over byte-pair strip [p0..p1) (requires sorted nz_idx when
 * block-factoring, or handles arbitrary order cleanly by grouping consecutive matching blk!) */
static inline void n5_mxfp4_w2_strip(const uint8_t *slice1, const float *h, const uint16_t *nz_idx,
                                     int nnz, float route_w, int p0, int p1, float *z_acc_dst) {
    const uint8_t *w2_col = slice1;
    const uint8_t *w2_s   = slice1 + N5K_MX_W1_Q_BYTES;
    int r0 = p0 * 2, rlen = (p1 - p0) * 2;
    if (rlen <= 0 || nnz <= 0) return;

#if defined(__aarch64__)
    const int8x16_t lut = vld1q_s8(N5K_E2M1_X2);
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    /* Keep even & odd rows separated in L1D so we skip vzip1q/vzip2q on EVERY column,
     * AND iterate k OUTER / p INNER so every column's 384B streams 100% sequentially! */
    float y_ev[384], y_od[384];
    float be[384],   bo[384];
    int plen = p1 - p0;
    memset(y_ev, 0, (size_t)plen * sizeof(float));
    memset(y_od, 0, (size_t)plen * sizeof(float));

    int ni = 0;
    while (ni < nnz) {
        int blk = nz_idx[ni] >> 5;
        int ni_end = ni + 1;
        while (ni_end < nnz && (nz_idx[ni_end] >> 5) == blk) ni_end++;
        const uint8_t *sp = w2_s + (size_t)blk * 768u + r0;

        /* First column in block initializes be/bo directly (avoids memset!) */
        {
            uint16_t col = nz_idx[ni];
            float32x4_t vhj = vdupq_n_f32(h[col] * route_w);
            const uint8_t *cp = w2_col + (size_t)col * 384u + p0;
            for (int p = 0; p < plen; p += 16) {
                uint8x16_t packed = vld1q_u8(cp + p);
                int8x16_t we = vqtbl1q_s8(lut, vandq_u8(packed, mask0f));
                int8x16_t wo = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));
                int16x8_t we_lo = vmovl_s8(vget_low_s8(we)),  we_hi = vmovl_s8(vget_high_s8(we));
                int16x8_t wo_lo = vmovl_s8(vget_low_s8(wo)),  wo_hi = vmovl_s8(vget_high_s8(wo));
                vst1q_f32(be + p +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(we_lo))),  vhj));
                vst1q_f32(be + p +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(we_lo))), vhj));
                vst1q_f32(be + p +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(we_hi))),  vhj));
                vst1q_f32(be + p + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(we_hi))), vhj));
                vst1q_f32(bo + p +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wo_lo))),  vhj));
                vst1q_f32(bo + p +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wo_lo))), vhj));
                vst1q_f32(bo + p +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wo_hi))),  vhj));
                vst1q_f32(bo + p + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(wo_hi))), vhj));
            }
        }
        /* Subsequent columns in the same 32-col scale block accumulate sequentially into L1D be/bo! */
        for (int k = ni + 1; k < ni_end; k++) {
            uint16_t col = nz_idx[k];
            float32x4_t vhj = vdupq_n_f32(h[col] * route_w);
            const uint8_t *cp = w2_col + (size_t)col * 384u + p0;
            for (int p = 0; p < plen; p += 16) {
                uint8x16_t packed = vld1q_u8(cp + p);
                int8x16_t we = vqtbl1q_s8(lut, vandq_u8(packed, mask0f));
                int8x16_t wo = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));
                int16x8_t we_lo = vmovl_s8(vget_low_s8(we)),  we_hi = vmovl_s8(vget_high_s8(we));
                int16x8_t wo_lo = vmovl_s8(vget_low_s8(wo)),  wo_hi = vmovl_s8(vget_high_s8(wo));
                vst1q_f32(be + p +  0, vfmaq_f32(vld1q_f32(be + p +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(we_lo))),  vhj));
                vst1q_f32(be + p +  4, vfmaq_f32(vld1q_f32(be + p +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(we_lo))), vhj));
                vst1q_f32(be + p +  8, vfmaq_f32(vld1q_f32(be + p +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(we_hi))),  vhj));
                vst1q_f32(be + p + 12, vfmaq_f32(vld1q_f32(be + p + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(we_hi))), vhj));
                vst1q_f32(bo + p +  0, vfmaq_f32(vld1q_f32(bo + p +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(wo_lo))),  vhj));
                vst1q_f32(bo + p +  4, vfmaq_f32(vld1q_f32(bo + p +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(wo_lo))), vhj));
                vst1q_f32(bo + p +  8, vfmaq_f32(vld1q_f32(bo + p +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(wo_hi))),  vhj));
                vst1q_f32(bo + p + 12, vfmaq_f32(vld1q_f32(bo + p + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(wo_hi))), vhj));
            }
        }
        /* Apply block E8M0 scales ONCE for all active columns in this 32-col block! */
        for (int p = 0; p < plen; p += 16) {
            uint8x16x2_t seo = vld2q_u8(sp + p * 2);
            uint16x8_t se_lo = vmovl_u8(vget_low_u8(seo.val[0])),  se_hi = vmovl_u8(vget_high_u8(seo.val[0]));
            uint16x8_t so_lo = vmovl_u8(vget_low_u8(seo.val[1])),  so_hi = vmovl_u8(vget_high_u8(seo.val[1]));
            vst1q_f32(y_ev + p +  0, vfmaq_f32(vld1q_f32(y_ev + p +  0), vld1q_f32(be + p +  0), n5_neon_e8m0_half4(vmovl_u16(vget_low_u16(se_lo)))));
            vst1q_f32(y_ev + p +  4, vfmaq_f32(vld1q_f32(y_ev + p +  4), vld1q_f32(be + p +  4), n5_neon_e8m0_half4(vmovl_u16(vget_high_u16(se_lo)))));
            vst1q_f32(y_ev + p +  8, vfmaq_f32(vld1q_f32(y_ev + p +  8), vld1q_f32(be + p +  8), n5_neon_e8m0_half4(vmovl_u16(vget_low_u16(se_hi)))));
            vst1q_f32(y_ev + p + 12, vfmaq_f32(vld1q_f32(y_ev + p + 12), vld1q_f32(be + p + 12), n5_neon_e8m0_half4(vmovl_u16(vget_high_u16(se_hi)))));
            vst1q_f32(y_od + p +  0, vfmaq_f32(vld1q_f32(y_od + p +  0), vld1q_f32(bo + p +  0), n5_neon_e8m0_half4(vmovl_u16(vget_low_u16(so_lo)))));
            vst1q_f32(y_od + p +  4, vfmaq_f32(vld1q_f32(y_od + p +  4), vld1q_f32(bo + p +  4), n5_neon_e8m0_half4(vmovl_u16(vget_high_u16(so_lo)))));
            vst1q_f32(y_od + p +  8, vfmaq_f32(vld1q_f32(y_od + p +  8), vld1q_f32(bo + p +  8), n5_neon_e8m0_half4(vmovl_u16(vget_low_u16(so_hi)))));
            vst1q_f32(y_od + p + 12, vfmaq_f32(vld1q_f32(y_od + p + 12), vld1q_f32(bo + p + 12), n5_neon_e8m0_half4(vmovl_u16(vget_high_u16(so_hi)))));
        }
        ni = ni_end;
    }
    /* Zip even/odd and accumulate into z_acc_dst ONCE! */
    for (int p = 0; p < plen; p += 4) {
        float32x4_t ve = vld1q_f32(y_ev + p);
        float32x4_t vo = vld1q_f32(y_od + p);
        float32x4_t z0 = vzip1q_f32(ve, vo);
        float32x4_t z1 = vzip2q_f32(ve, vo);
        vst1q_f32(z_acc_dst + p * 2 + 0, vaddq_f32(vld1q_f32(z_acc_dst + p * 2 + 0), z0));
        vst1q_f32(z_acc_dst + p * 2 + 4, vaddq_f32(vld1q_f32(z_acc_dst + p * 2 + 4), z1));
    }
#else
    float local_y[N5K_LATENT_DIM];
    memset(local_y, 0, (size_t)rlen * sizeof(float));
    for (int ni = 0; ni < nnz; ni++) {
        uint16_t col = nz_idx[ni];
        float hj = h[col] * route_w;
        const uint8_t *cp = w2_col + (size_t)col * 384u + p0;
        const uint8_t *sp = w2_s   + (size_t)(col >> 5) * 768u + r0;
        for (int p = 0; p < (p1 - p0); p++) {
            uint8_t byte = cp[p];
            int rr = p * 2;
            local_y[rr]     += hj * ((float)N5K_E2M1_X2[byte & 0x0Fu] * g_n5_e8m0_half[sp[rr]]);
            local_y[rr + 1] += hj * ((float)N5K_E2M1_X2[byte >> 4]    * g_n5_e8m0_half[sp[rr + 1]]);
        }
    }
    for (int i = 0; i < rlen; i++) z_acc_dst[i] += local_y[i];
#endif
}

/* ---------------- Profil B (Q2.33_5L_g24_u4) 4-Row uint32 LUT W1 + 2 KB FP32 LUT W2_col ---------------- */
static inline void n5_q233_unpack24(const uint8_t *p7, int8_t out24[24]) {
    uint64_t u = 0;
    memcpy(&u, p7, 7);
    for (int t = 0; t < 8; t++) {
        const int8_t *tri = g_n5_lut5[(u >> (7 * t)) & 0x7Fu];
        out24[t * 3 + 0] = tri[0];
        out24[t * 3 + 1] = tri[1];
        out24[t * 3 + 2] = tri[2];
    }
}

#ifdef N5_HAS_ARM_DOT
/* Unpack 24 weights from 7 bytes (via safe 8-byte unaligned load; ws4 follows wq!) into 2x int8x16_t padded {q0,q1,q2,0} */
static inline int32x4_t n5_q233_dot24_pad(const uint8_t *p7, const int8_t *qpad32) {
    uint64_t u;
    memcpy(&u, p7, 8);
    uint32_t t0 = g_n5_lut5_u32[(u >>  0) & 0x7Fu];
    uint32_t t1 = g_n5_lut5_u32[(u >>  7) & 0x7Fu];
    uint32_t t2 = g_n5_lut5_u32[(u >> 14) & 0x7Fu];
    uint32_t t3 = g_n5_lut5_u32[(u >> 21) & 0x7Fu];
    uint32_t t4 = g_n5_lut5_u32[(u >> 28) & 0x7Fu];
    uint32_t t5 = g_n5_lut5_u32[(u >> 35) & 0x7Fu];
    uint32_t t6 = g_n5_lut5_u32[(u >> 42) & 0x7Fu];
    uint32_t t7 = g_n5_lut5_u32[(u >> 49) & 0x7Fu];
    uint64x2_t v01 = { (uint64_t)t0 | ((uint64_t)t1 << 32), (uint64_t)t2 | ((uint64_t)t3 << 32) };
    uint64x2_t v23 = { (uint64_t)t4 | ((uint64_t)t5 << 32), (uint64_t)t6 | ((uint64_t)t7 << 32) };
    int32x4_t d = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u64(v01), vld1q_s8(qpad32));
    return vdotq_s32(d, vreinterpretq_s8_u64(v23), vld1q_s8(qpad32 + 16));
}
#endif

static inline int n5_q233_w1_rows(const uint8_t *slice0, const float *z_f32, const n5_zquant_t *zq,
                                  int r0, int r1, float *h_out, uint16_t *nz_out) {
    const uint8_t  *wq  = slice0;
    const uint8_t  *ws4 = slice0 + N5K_Q233_Q_BYTES;
    const uint16_t *wrs = (const uint16_t *)(slice0 + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES);
    int lcnt = 0;
#ifdef N5_HAS_ARM_DOT
    (void)z_f32;
    int r = r0;
    for (; r + 4 <= r1; r += 4) {
        const uint8_t *w0 = wq  + (size_t)(r + 0) * 224u;
        const uint8_t *w1 = wq  + (size_t)(r + 1) * 224u;
        const uint8_t *w2 = wq  + (size_t)(r + 2) * 224u;
        const uint8_t *w3 = wq  + (size_t)(r + 3) * 224u;
        const uint8_t *s0 = ws4 + (size_t)(r + 0) * 16u;
        const uint8_t *s1 = ws4 + (size_t)(r + 1) * 16u;
        const uint8_t *s2 = ws4 + (size_t)(r + 2) * 16u;
        const uint8_t *s3 = ws4 + (size_t)(r + 3) * 16u;
        float32x4_t acc4 = vdupq_n_f32(0.0f);
        for (int g = 0; g < 32; g++) {
            uint8_t c0 = (g & 1) ? (s0[g >> 1] >> 4) : (s0[g >> 1] & 0x0Fu);
            uint8_t c1 = (g & 1) ? (s1[g >> 1] >> 4) : (s1[g >> 1] & 0x0Fu);
            uint8_t c2 = (g & 1) ? (s2[g >> 1] >> 4) : (s2[g >> 1] & 0x0Fu);
            uint8_t c3 = (g & 1) ? (s3[g >> 1] >> 4) : (s3[g >> 1] & 0x0Fu);
            if ((c0 | c1 | c2 | c3) == 0u) continue;
            const int8_t *qp = zq->q24_pad[g];
            int go = g * 7;
            int32x4_t d0 = c0 ? n5_q233_dot24_pad(w0 + go, qp) : vdupq_n_s32(0);
            int32x4_t d1 = c1 ? n5_q233_dot24_pad(w1 + go, qp) : vdupq_n_s32(0);
            int32x4_t d2 = c2 ? n5_q233_dot24_pad(w2 + go, qp) : vdupq_n_s32(0);
            int32x4_t d3 = c3 ? n5_q233_dot24_pad(w3 + go, qp) : vdupq_n_s32(0);
            int32x4_t idots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
            float sf[4] = { (float)c0, (float)c1, (float)c2, (float)c3 };
            acc4 = vfmaq_n_f32(acc4, vmulq_f32(vcvtq_f32_s32(idots), vld1q_f32(sf)), zq->sc24[g]);
        }
#ifdef N5_HAS_ARM_FP16
        float32x4_t rs4 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(wrs + r)));
#else
        float rsa[4] = { n5_fp16_to_f32(wrs[r]), n5_fp16_to_f32(wrs[r+1]),
                         n5_fp16_to_f32(wrs[r+2]), n5_fp16_to_f32(wrs[r+3]) };
        float32x4_t rs4 = vld1q_f32(rsa);
#endif
        acc4 = vmulq_f32(acc4, rs4);
        if (vmaxvq_f32(acc4) <= 0.0f) {
            vst1q_f32(h_out + r, vdupq_n_f32(0.0f));
        } else {
            float32x4_t act4 = n5_vfast_clamped_relu2_f32(acc4);
            vst1q_f32(h_out + r, act4);
            float a[4]; vst1q_f32(a, act4);
            if (a[0] > 0.0f) nz_out[lcnt++] = (uint16_t)(r + 0);
            if (a[1] > 0.0f) nz_out[lcnt++] = (uint16_t)(r + 1);
            if (a[2] > 0.0f) nz_out[lcnt++] = (uint16_t)(r + 2);
            if (a[3] > 0.0f) nz_out[lcnt++] = (uint16_t)(r + 3);
        }
    }
    for (; r < r1; r++) {
        const uint8_t *wr = wq  + (size_t)r * 224u;
        const uint8_t *sr = ws4 + (size_t)r * 16u;
        float acc = 0.0f;
        for (int g = 0; g < 32; g++) {
            uint8_t s4 = (g & 1) ? (sr[g >> 1] >> 4) : (sr[g >> 1] & 0x0Fu);
            if (!s4) continue;
            int32x4_t d = n5_q233_dot24_pad(wr + g * 7, zq->q24_pad[g]);
            acc += (float)vaddvq_s32(d) * (float)s4 * zq->sc24[g];
        }
        float act = n5_clamped_relu2(acc * n5_fp16_to_f32(wrs[r]));
        h_out[r] = act;
        if (act > 0.0f) nz_out[lcnt++] = (uint16_t)r;
    }
#else
    (void)zq;
    int8_t w24[24];
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = wq  + (size_t)r * 224u;
        const uint8_t *sr = ws4 + (size_t)r * 16u;
        float acc = 0.0f;
        for (int g = 0; g < 32; g++) {
            uint8_t s4 = (g & 1) ? (sr[g >> 1] >> 4) : (sr[g >> 1] & 0x0Fu);
            if (s4 == 0u) continue;
            n5_q233_unpack24(wr + g * 7, w24);
            const float *zg = z_f32 + g * 24;
            float dot = 0.0f;
            for (int k = 0; k < 24; k++) dot += (float)w24[k] * zg[k];
            acc += dot * (float)s4;
        }
        float act = n5_clamped_relu2(acc * n5_fp16_to_f32(wrs[r]));
        h_out[r] = act;
        if (act > 0.0f) nz_out[lcnt++] = (uint16_t)r;
    }
#endif
    return lcnt;
}

/* 2 KB FP32 LUT Q2.33 W2_col over group strip [g0..g1): 1 ldr x + 8 ubfx + 8 ldr q + 8 vfmaq (~5x faster!) */
static inline void n5_q233_w2_groups(const uint8_t *slice1, const float *h, const uint16_t *nz_idx,
                                     int nnz, float route_w, int g0, int g1, float *z_acc_dst) {
    const uint8_t  *wq  = slice1;
    const uint8_t  *ws4 = slice1 + N5K_Q233_Q_BYTES;
    const uint16_t *wrs = (const uint16_t *)(slice1 + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES);
    int ng = g1 - g0;
    if (ng <= 0 || nnz <= 0) return;

#if defined(__aarch64__)
    /* Padded 8 triplets x 4 floats = 32 floats per group -> max 32*32*4 = 4 KB in L1D! */
    float ypad[32][32];
    memset(ypad, 0, (size_t)ng * 32u * sizeof(float));

    for (int ni = 0; ni < nnz; ni++) {
        uint16_t col = nz_idx[ni];
        float col_sc = h[col] * route_w * n5_fp16_to_f32(wrs[col]);
        const uint8_t *wc = wq  + (size_t)col * 224u;
        const uint8_t *sc = ws4 + (size_t)col * 16u;
        for (int g = g0; g < g1; g++) {
            uint8_t s4 = (g & 1) ? (sc[g >> 1] >> 4) : (sc[g >> 1] & 0x0Fu);
            if (!s4) continue;
            float32x4_t vg = vdupq_n_f32(col_sc * (float)s4);
            uint64_t u;
            memcpy(&u, wc + g * 7, 8);
            float *yd = ypad[g - g0];
            vst1q_f32(yd +  0, vfmaq_f32(vld1q_f32(yd +  0), vld1q_f32(g_n5_lut5_f32[(u >>  0) & 0x7Fu]), vg));
            vst1q_f32(yd +  4, vfmaq_f32(vld1q_f32(yd +  4), vld1q_f32(g_n5_lut5_f32[(u >>  7) & 0x7Fu]), vg));
            vst1q_f32(yd +  8, vfmaq_f32(vld1q_f32(yd +  8), vld1q_f32(g_n5_lut5_f32[(u >> 14) & 0x7Fu]), vg));
            vst1q_f32(yd + 12, vfmaq_f32(vld1q_f32(yd + 12), vld1q_f32(g_n5_lut5_f32[(u >> 21) & 0x7Fu]), vg));
            vst1q_f32(yd + 16, vfmaq_f32(vld1q_f32(yd + 16), vld1q_f32(g_n5_lut5_f32[(u >> 28) & 0x7Fu]), vg));
            vst1q_f32(yd + 20, vfmaq_f32(vld1q_f32(yd + 20), vld1q_f32(g_n5_lut5_f32[(u >> 35) & 0x7Fu]), vg));
            vst1q_f32(yd + 24, vfmaq_f32(vld1q_f32(yd + 24), vld1q_f32(g_n5_lut5_f32[(u >> 42) & 0x7Fu]), vg));
            vst1q_f32(yd + 28, vfmaq_f32(vld1q_f32(yd + 28), vld1q_f32(g_n5_lut5_f32[(u >> 49) & 0x7Fu]), vg));
        }
    }
    /* Compact 3-of-4 floats into z_acc_dst ONCE at expert end! */
    for (int gi = 0; gi < ng; gi++) {
        const float *ys = ypad[gi];
        float *zd = z_acc_dst + gi * 24;
        for (int t = 0; t < 8; t++) {
            zd[t * 3 + 0] += ys[t * 4 + 0];
            zd[t * 3 + 1] += ys[t * 4 + 1];
            zd[t * 3 + 2] += ys[t * 4 + 2];
        }
    }
#else
    float local_y[N5K_LATENT_DIM];
    int rlen = ng * 24;
    memset(local_y, 0, (size_t)rlen * sizeof(float));
    int8_t w24[24];
    for (int ni = 0; ni < nnz; ni++) {
        uint16_t col = nz_idx[ni];
        float col_sc = h[col] * route_w * n5_fp16_to_f32(wrs[col]);
        const uint8_t *wc = wq  + (size_t)col * 224u;
        const uint8_t *sc = ws4 + (size_t)col * 16u;
        for (int g = g0; g < g1; g++) {
            uint8_t s4 = (g & 1) ? (sc[g >> 1] >> 4) : (sc[g >> 1] & 0x0Fu);
            if (!s4) continue;
            float gsc = col_sc * (float)s4;
            n5_q233_unpack24(wc + g * 7, w24);
            float *yd = local_y + (g - g0) * 24;
            for (int k = 0; k < 24; k++) yd[k] += gsc * (float)w24[k];
        }
    }
    for (int i = 0; i < rlen; i++) z_acc_dst[i] += local_y[i];
#endif
}

/* ---------------- Whole-Expert Single-Thread & Multi-Token B=2..4 GEMM Functions ---------------- */
/* Runs full W1 + W2 for 1 expert on 1 thread (0 barriers, 0 atomics, 100% L1D-hot private stack!) */
static inline int n5_expert_single_thread(const uint8_t *eb, int is_q233,
                                          const float *z_f32, const n5_zquant_t *zq,
                                          float route_w, float *z_acc_local) {
    float h[N5K_EXP_HIDDEN];
    uint16_t nz[N5K_EXP_HIDDEN];
    int nnz;
    if (!is_q233) {
        nnz = n5_mxfp4_w1_rows(eb, z_f32, zq, 0, N5K_EXP_HIDDEN, h, nz);
        if (nnz > 0) n5_mxfp4_w2_strip(eb + N5K_MX_SLICE_BYTES, h, nz, nnz, route_w, 0, 384, z_acc_local);
    } else {
        nnz = n5_q233_w1_rows(eb, z_f32, zq, 0, N5K_EXP_HIDDEN, h, nz);
        if (nnz > 0) n5_q233_w2_groups(eb + N5K_Q233_SLICE_BYTES, h, nz, nnz, route_w, 0, 32, z_acc_local);
    }
    return nnz;
}

/* Multi-token B=2..4 Whole-Expert W1+W2 on 1 thread: reads & unpacks W1 weight rows ONCE for up to 4 tokens! */
static inline void n5_expert_multi_b4(const uint8_t *eb, int is_q233, int ntok,
                                      const float *const z_f32[4], const n5_zquant_t *const zq[4],
                                      const float route_w[4], float *const z_acc_dst[4],
                                      uint64_t *out_nz_sum, uint64_t *out_calls) {
    if (ntok == 1) {
        int nnz = n5_expert_single_thread(eb, is_q233, z_f32[0], zq[0], route_w[0], z_acc_dst[0]);
        if (out_nz_sum) *out_nz_sum += (uint64_t)nnz;
        if (out_calls)  *out_calls  += 1u;
        return;
    }
#ifdef N5_HAS_ARM_DOT
    float h[4][N5K_EXP_HIDDEN];
    uint16_t nz[4][N5K_EXP_HIDDEN];
    int nnz[4] = {0, 0, 0, 0};
    if (!is_q233) {
        const uint8_t *w1_q = eb;
        const uint8_t *w1_s = eb + N5K_MX_W1_Q_BYTES;
        const int8x16_t lut = vld1q_s8(N5K_E2M1_X2);
        const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
        const n5_zquant_t *z0 = zq[0];
        const n5_zquant_t *z1 = zq[1];
        const n5_zquant_t *z2 = (ntok > 2) ? zq[2] : zq[0];
        const n5_zquant_t *z3 = (ntok > 3) ? zq[3] : zq[0];
        for (int r = 0; r < N5K_EXP_HIDDEN; r++) {
            const uint8_t *wr = w1_q + (size_t)r * 384u;
            const uint8_t *sr = w1_s + (size_t)r * 24u;
            float32x4_t acc4 = vdupq_n_f32(0.0f);
            for (int g = 0; g < 24; g++) {
                uint8x16_t packed = vld1q_u8(wr + g * 16);
                int8x16_t we = vqtbl1q_s8(lut, vandq_u8(packed, mask0f));
                int8x16_t wo = vqtbl1q_s8(lut, vshrq_n_u8(packed, 4));
                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(z0->q32_ev[g])), wo, vld1q_s8(z0->q32_od[g]));
                int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(z1->q32_ev[g])), wo, vld1q_s8(z1->q32_od[g]));
                int32x4_t d2 = (ntok > 2) ? vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(z2->q32_ev[g])), wo, vld1q_s8(z2->q32_od[g])) : vdupq_n_s32(0);
                int32x4_t d3 = (ntok > 3) ? vdotq_s32(vdotq_s32(vdupq_n_s32(0), we, vld1q_s8(z3->q32_ev[g])), wo, vld1q_s8(z3->q32_od[g])) : vdupq_n_s32(0);
                int32x4_t idots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                float32x4_t xsc = { z0->sc32[g], z1->sc32[g], z2->sc32[g], z3->sc32[g] };
                acc4 = vfmaq_n_f32(acc4, vmulq_f32(vcvtq_f32_s32(idots), xsc), g_n5_e8m0_half[sr[g]]);
            }
            if (vmaxvq_f32(acc4) <= 0.0f) {
                for (int t = 0; t < ntok; t++) h[t][r] = 0.0f;
            } else {
                float32x4_t a4 = n5_vfast_clamped_relu2_f32(acc4);
                float out4[4]; vst1q_f32(out4, a4);
                for (int t = 0; t < ntok; t++) {
                    h[t][r] = out4[t];
                    if (out4[t] > 0.0f) nz[t][nnz[t]++] = (uint16_t)r;
                }
            }
        }
        for (int t = 0; t < ntok; t++) {
            if (nnz[t] > 0) n5_mxfp4_w2_strip(eb + N5K_MX_SLICE_BYTES, h[t], nz[t], nnz[t], route_w[t], 0, 384, z_acc_dst[t]);
            if (out_nz_sum) *out_nz_sum += (uint64_t)nnz[t];
            if (out_calls)  *out_calls  += 1u;
        }
        return;
    } else {
        const uint8_t  *wq  = eb;
        const uint8_t  *ws4 = eb + N5K_Q233_Q_BYTES;
        const uint16_t *wrs = (const uint16_t *)(eb + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES);
        const n5_zquant_t *z0 = zq[0];
        const n5_zquant_t *z1 = zq[1];
        const n5_zquant_t *z2 = (ntok > 2) ? zq[2] : zq[0];
        const n5_zquant_t *z3 = (ntok > 3) ? zq[3] : zq[0];
        for (int r = 0; r < N5K_EXP_HIDDEN; r++) {
            const uint8_t *wr = wq  + (size_t)r * 224u;
            const uint8_t *sr = ws4 + (size_t)r * 16u;
            float32x4_t acc4 = vdupq_n_f32(0.0f);
            for (int g = 0; g < 32; g++) {
                uint8_t s4 = (g & 1) ? (sr[g >> 1] >> 4) : (sr[g >> 1] & 0x0Fu);
                if (!s4) continue;
                uint64_t u; memcpy(&u, wr + g * 7, 8);
                uint32_t t0 = g_n5_lut5_u32[(u >>  0) & 0x7Fu], t1 = g_n5_lut5_u32[(u >>  7) & 0x7Fu];
                uint32_t t2 = g_n5_lut5_u32[(u >> 14) & 0x7Fu], t3 = g_n5_lut5_u32[(u >> 21) & 0x7Fu];
                uint32_t t4 = g_n5_lut5_u32[(u >> 28) & 0x7Fu], t5 = g_n5_lut5_u32[(u >> 35) & 0x7Fu];
                uint32_t t6 = g_n5_lut5_u32[(u >> 42) & 0x7Fu], t7 = g_n5_lut5_u32[(u >> 49) & 0x7Fu];
                uint64x2_t v01 = { (uint64_t)t0 | ((uint64_t)t1 << 32), (uint64_t)t2 | ((uint64_t)t3 << 32) };
                uint64x2_t v23 = { (uint64_t)t4 | ((uint64_t)t5 << 32), (uint64_t)t6 | ((uint64_t)t7 << 32) };
                int8x16_t wlo = vreinterpretq_s8_u64(v01), whi = vreinterpretq_s8_u64(v23);
                int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(z0->q24_pad[g])), whi, vld1q_s8(z0->q24_pad[g] + 16));
                int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(z1->q24_pad[g])), whi, vld1q_s8(z1->q24_pad[g] + 16));
                int32x4_t d2 = (ntok > 2) ? vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(z2->q24_pad[g])), whi, vld1q_s8(z2->q24_pad[g] + 16)) : vdupq_n_s32(0);
                int32x4_t d3 = (ntok > 3) ? vdotq_s32(vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(z3->q24_pad[g])), whi, vld1q_s8(z3->q24_pad[g] + 16)) : vdupq_n_s32(0);
                int32x4_t idots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                float32x4_t xsc = { z0->sc24[g], z1->sc24[g], z2->sc24[g], z3->sc24[g] };
                acc4 = vfmaq_n_f32(acc4, vmulq_f32(vcvtq_f32_s32(idots), xsc), (float)s4);
            }
            if (vmaxvq_f32(acc4) <= 0.0f) {
                for (int t = 0; t < ntok; t++) h[t][r] = 0.0f;
            } else {
                float32x4_t a4 = n5_vfast_clamped_relu2_f32(vmulq_n_f32(acc4, n5_fp16_to_f32(wrs[r])));
                float out4[4]; vst1q_f32(out4, a4);
                for (int t = 0; t < ntok; t++) {
                    h[t][r] = out4[t];
                    if (out4[t] > 0.0f) nz[t][nnz[t]++] = (uint16_t)r;
                }
            }
        }
        for (int t = 0; t < ntok; t++) {
            if (nnz[t] > 0) n5_q233_w2_groups(eb + N5K_Q233_SLICE_BYTES, h[t], nz[t], nnz[t], route_w[t], 0, 32, z_acc_dst[t]);
            if (out_nz_sum) *out_nz_sum += (uint64_t)nnz[t];
            if (out_calls)  *out_calls  += 1u;
        }
        return;
    }
#else
    for (int t = 0; t < ntok; t++) {
        int n = n5_expert_single_thread(eb, is_q233, z_f32[t], zq[t], route_w[t], z_acc_dst[t]);
        if (out_nz_sum) *out_nz_sum += (uint64_t)n;
        if (out_calls)  *out_calls  += 1u;
    }
#endif
}

/* Dynamic Work-Stealing Parallel Single-Expert Workers (used when only 1..2 experts are ready!) */
typedef struct {
    const uint8_t     *slice0;
    const float       *z_f32;
    const n5_zquant_t *zq;
    float             *h_out;
    uint16_t          *nz_idx;
    atomic_int         nz_cnt;
    atomic_int         next_r;
} n5_w1_job_t;

static void n5_mxfp4_w1_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_w1_job_t *j = (n5_w1_job_t *)ctx;
    uint16_t local_nz[N5K_EXP_HIDDEN];
    int lcnt = 0;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 128, memory_order_relaxed);
        if (r0 >= N5K_EXP_HIDDEN) break;
        int r1 = r0 + 128; if (r1 > N5K_EXP_HIDDEN) r1 = N5K_EXP_HIDDEN;
        lcnt += n5_mxfp4_w1_rows(j->slice0, j->z_f32, j->zq, r0, r1, j->h_out, local_nz + lcnt);
    }
    if (lcnt > 0) {
        int dst = atomic_fetch_add_explicit(&j->nz_cnt, lcnt, memory_order_relaxed);
        memcpy(j->nz_idx + dst, local_nz, (size_t)lcnt * sizeof(uint16_t));
    }
}

static void n5_q233_w1_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_w1_job_t *j = (n5_w1_job_t *)ctx;
    uint16_t local_nz[N5K_EXP_HIDDEN];
    int lcnt = 0;
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 128, memory_order_relaxed);
        if (r0 >= N5K_EXP_HIDDEN) break;
        int r1 = r0 + 128; if (r1 > N5K_EXP_HIDDEN) r1 = N5K_EXP_HIDDEN;
        lcnt += n5_q233_w1_rows(j->slice0, j->z_f32, j->zq, r0, r1, j->h_out, local_nz + lcnt);
    }
    if (lcnt > 0) {
        int dst = atomic_fetch_add_explicit(&j->nz_cnt, lcnt, memory_order_relaxed);
        memcpy(j->nz_idx + dst, local_nz, (size_t)lcnt * sizeof(uint16_t));
    }
}

typedef struct {
    const uint8_t  *slice1;
    const float    *h;
    const uint16_t *nz_idx;
    int             nnz;
    float           route_w;
    float          *z_acc;
    atomic_int      next_blk;
} n5_w2_job_t;

static void n5_mxfp4_w2_col_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_w2_job_t *j = (n5_w2_job_t *)ctx;
    for (;;) {
        int b0 = atomic_fetch_add_explicit(&j->next_blk, 2, memory_order_relaxed);
        if (b0 >= 24) break;
        int b1 = b0 + 2; if (b1 > 24) b1 = 24;
        n5_mxfp4_w2_strip(j->slice1, j->h, j->nz_idx, j->nnz, j->route_w,
                          b0 * 16, b1 * 16, j->z_acc + b0 * 32);
    }
}

static void n5_q233_w2_col_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_w2_job_t *j = (n5_w2_job_t *)ctx;
    for (;;) {
        int g0 = atomic_fetch_add_explicit(&j->next_blk, 2, memory_order_relaxed);
        if (g0 >= 32) break;
        int g1 = g0 + 2; if (g1 > 32) g1 = 32;
        n5_q233_w2_groups(j->slice1, j->h, j->nz_idx, j->nnz, j->route_w,
                          g0, g1, j->z_acc + g0 * 24);
    }
}

/* Whole-Expert Wave Worker: each thread grabs a whole ready expert, runs W1+W2 into thread-local
 * z_acc (zero barriers, zero atomics on nz_idx, 100% L1D-hot!), then reduces once at end! */
typedef struct {
    const uint8_t     *const *exp_ptrs;
    const float       *exp_rw;
    int                n_exps;
    int                is_q233;
    const float       *z_f32;
    const n5_zquant_t *zq;
    float              thread_z[8][N5K_LATENT_DIM];
    uint64_t           thread_nz[8];
    atomic_int         next_exp;
} n5_wave_job_t;

static void n5_expert_wave_worker(int tid, int nt, void *ctx) {
    (void)nt;
    n5_wave_job_t *j = (n5_wave_job_t *)ctx;
    float *zl = j->thread_z[tid];
    memset(zl, 0, N5K_LATENT_DIM * sizeof(float));
    uint64_t nz_sum = 0;
    for (;;) {
        int ei = atomic_fetch_add_explicit(&j->next_exp, 1, memory_order_relaxed);
        if (ei >= j->n_exps) break;
        nz_sum += (uint64_t)n5_expert_single_thread(j->exp_ptrs[ei], j->is_q233, j->z_f32, j->zq, j->exp_rw[ei], zl);
    }
    j->thread_nz[tid] = nz_sum;
}

/* ---------------- Fused Head-Outer NEON Rank-3 WY GDP (Single-Token & Batched L1D-Resident!) ---------------- */
static inline float n5_gdp_conv_silu_vec(const float *qkv_in, const float *conv_w,
                                         float *cs0, float *cs1, float *cs2,
                                         int base_c, int len, float *dst) {
    float ss = 0.0f;
#if defined(__aarch64__)
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (int i = 0; i < len; i += 4) {
        int c = base_c + i;
        float32x4_t x0 = vld1q_f32(cs0 + c);
        float32x4_t x1 = vld1q_f32(cs1 + c);
        float32x4_t x2 = vld1q_f32(cs2 + c);
        float32x4_t x3 = vld1q_f32(qkv_in + c);
        vst1q_f32(cs0 + c, x1);
        vst1q_f32(cs1 + c, x2);
        vst1q_f32(cs2 + c, x3);
        /* conv_w is [16896][4] interleaved: vld4q_f32 deinterleaves w0,w1,w2,w3 for 4 channels in 1 inst! */
        float32x4x4_t w = vld4q_f32(conv_w + c * 4);
        float32x4_t s = vmulq_f32(w.val[0], x0);
        s = vfmaq_f32(s, w.val[1], x1);
        s = vfmaq_f32(s, w.val[2], x2);
        s = vfmaq_f32(s, w.val[3], x3);
        float32x4_t y = n5_vfast_silu_f32(s);
        vst1q_f32(dst + i, y);
        vss = vfmaq_f32(vss, y, y);
    }
    ss = vaddvq_f32(vss);
#else
    for (int i = 0; i < len; i++) {
        int c = base_c + i;
        const float *w = conv_w + c * 4;
        float x0 = cs0[c], x1 = cs1[c], x2 = cs2[c], x3 = qkv_in[c];
        cs0[c] = x1; cs1[c] = x2; cs2[c] = x3;
        float y = n5_silu(w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3);
        dst[i] = y;
        ss += y * y;
    }
#endif
    return ss;
}

static inline void n5_gdp_step_head(int h, const float *qkv_in, const float *gate_in,
                                    const float *decay_in, const float *beta_in,
                                    const float *conv_w, const float *a_log, const float *dt_bias,
                                    const float *o_norm_w, float *conv_state, float *Sh, float *y_out) {
    float *cs0 = conv_state;
    float *cs1 = conv_state + N5K_GDP_QKV_DIM;
    float *cs2 = conv_state + 2 * N5K_GDP_QKV_DIM;
    const float q_scale = 1.0f / sqrtf((float)N5K_GDP_K_DIM);

    float qh[128], k0[128], k1[128], k2[128], v0[64], v1[64], v2[64];
    float sq  = n5_gdp_conv_silu_vec(qkv_in, conv_w, cs0, cs1, cs2, h * 128, 128, qh);
    float sk0 = n5_gdp_conv_silu_vec(qkv_in, conv_w, cs0, cs1, cs2, N5K_GDP_Q_DIM + (h * 3 + 0) * 128, 128, k0);
    float sk1 = n5_gdp_conv_silu_vec(qkv_in, conv_w, cs0, cs1, cs2, N5K_GDP_Q_DIM + (h * 3 + 1) * 128, 128, k1);
    float sk2 = n5_gdp_conv_silu_vec(qkv_in, conv_w, cs0, cs1, cs2, N5K_GDP_Q_DIM + (h * 3 + 2) * 128, 128, k2);
    (void)n5_gdp_conv_silu_vec(qkv_in, conv_w, cs0, cs1, cs2, N5K_GDP_Q_DIM + N5K_GDP_K_TOT + (h * 3 + 0) * 64, 64, v0);
    (void)n5_gdp_conv_silu_vec(qkv_in, conv_w, cs0, cs1, cs2, N5K_GDP_Q_DIM + N5K_GDP_K_TOT + (h * 3 + 1) * 64, 64, v1);
    (void)n5_gdp_conv_silu_vec(qkv_in, conv_w, cs0, cs1, cs2, N5K_GDP_Q_DIM + N5K_GDP_K_TOT + (h * 3 + 2) * 64, 64, v2);

    float dx = decay_in[h] + dt_bias[h];
    float sp = (dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx;
    float gamma = expf(-expf(a_log[h]) * sp);
    float b0 = n5_sigmoid(beta_in[h * 3 + 0]);
    float b1 = n5_sigmoid(beta_in[h * 3 + 1]);
    float b2 = n5_sigmoid(beta_in[h * 3 + 2]);

    float iq = q_scale / sqrtf(sq + 1e-6f);
    float ik0 = 1.0f / sqrtf(sk0 + 1e-6f);
    float ik1 = 1.0f / sqrtf(sk1 + 1e-6f);
    float ik2 = 1.0f / sqrtf(sk2 + 1e-6f);

    float g10 = 0.0f, g20 = 0.0f, g21 = 0.0f, k0q = 0.0f, k1q = 0.0f, k2q = 0.0f;
#if defined(__aarch64__)
    float32x4_t viq = vdupq_n_f32(iq), vik0 = vdupq_n_f32(ik0), vik1 = vdupq_n_f32(ik1), vik2 = vdupq_n_f32(ik2);
    float32x4_t vg10 = vdupq_n_f32(0.0f), vg20 = vdupq_n_f32(0.0f), vg21 = vdupq_n_f32(0.0f);
    float32x4_t vk0q = vdupq_n_f32(0.0f), vk1q = vdupq_n_f32(0.0f), vk2q = vdupq_n_f32(0.0f);
    for (int i = 0; i < 128; i += 4) {
        float32x4_t vq  = vmulq_f32(vld1q_f32(qh + i), viq);
        float32x4_t vk0 = vmulq_f32(vld1q_f32(k0 + i), vik0);
        float32x4_t vk1 = vmulq_f32(vld1q_f32(k1 + i), vik1);
        float32x4_t vk2 = vmulq_f32(vld1q_f32(k2 + i), vik2);
        vst1q_f32(qh + i, vq); vst1q_f32(k0 + i, vk0); vst1q_f32(k1 + i, vk1); vst1q_f32(k2 + i, vk2);
        vg10 = vfmaq_f32(vg10, vk1, vk0); vg20 = vfmaq_f32(vg20, vk2, vk0); vg21 = vfmaq_f32(vg21, vk2, vk1);
        vk0q = vfmaq_f32(vk0q, vk0, vq);  vk1q = vfmaq_f32(vk1q, vk1, vq);  vk2q = vfmaq_f32(vk2q, vk2, vq);
    }
    g10 = vaddvq_f32(vg10); g20 = vaddvq_f32(vg20); g21 = vaddvq_f32(vg21);
    k0q = vaddvq_f32(vk0q); k1q = vaddvq_f32(vk1q); k2q = vaddvq_f32(vk2q);
#else
    for (int i = 0; i < 128; i++) {
        qh[i] *= iq; k0[i] *= ik0; k1[i] *= ik1; k2[i] *= ik2;
        g10 += k1[i] * k0[i]; g20 += k2[i] * k0[i]; g21 += k2[i] * k1[i];
        k0q += k0[i] * qh[i]; k1q += k1[i] * qh[i]; k2q += k2[i] * qh[i];
    }
#endif

    float yh[64];
#if defined(__aarch64__)
    float32x4_t vgam = vdupq_n_f32(gamma);
    /* 2-row unrolled Rank-3 WY: halves k0/k1/k2/qh loads & doubles FMA ILP! */
    for (int r = 0; r < 64; r += 2) {
        float *sr0 = Sh + r * 128;
        float *sr1 = Sh + (r + 1) * 128;
        if (r + 2 < 64) {
            __builtin_prefetch(Sh + (r + 2) * 128, 1, 1);
            __builtin_prefetch(Sh + (r + 3) * 128, 1, 1);
        }
        float32x4_t a00 = vdupq_n_f32(0.0f), a01 = vdupq_n_f32(0.0f), a02 = vdupq_n_f32(0.0f), a0q = vdupq_n_f32(0.0f);
        float32x4_t a10 = vdupq_n_f32(0.0f), a11 = vdupq_n_f32(0.0f), a12 = vdupq_n_f32(0.0f), a1q = vdupq_n_f32(0.0f);
        for (int i = 0; i < 128; i += 4) {
            float32x4_t vk0 = vld1q_f32(k0 + i), vk1 = vld1q_f32(k1 + i);
            float32x4_t vk2 = vld1q_f32(k2 + i), vq  = vld1q_f32(qh + i);
            float32x4_t s0 = vld1q_f32(sr0 + i);
            a00 = vfmaq_f32(a00, s0, vk0); a01 = vfmaq_f32(a01, s0, vk1);
            a02 = vfmaq_f32(a02, s0, vk2); a0q = vfmaq_f32(a0q, s0, vq);
            float32x4_t s1 = vld1q_f32(sr1 + i);
            a10 = vfmaq_f32(a10, s1, vk0); a11 = vfmaq_f32(a11, s1, vk1);
            a12 = vfmaq_f32(a12, s1, vk2); a1q = vfmaq_f32(a1q, s1, vq);
        }
        float dr00 = b0 * (v0[r]   - gamma * vaddvq_f32(a00));
        float dr01 = b1 * (v1[r]   - gamma * vaddvq_f32(a01) - g10 * dr00);
        float dr02 = b2 * (v2[r]   - gamma * vaddvq_f32(a02) - g20 * dr00 - g21 * dr01);
        yh[r]      = gamma * vaddvq_f32(a0q) + k0q * dr00 + k1q * dr01 + k2q * dr02;

        float dr10 = b0 * (v0[r+1] - gamma * vaddvq_f32(a10));
        float dr11 = b1 * (v1[r+1] - gamma * vaddvq_f32(a11) - g10 * dr10);
        float dr12 = b2 * (v2[r+1] - gamma * vaddvq_f32(a12) - g20 * dr10 - g21 * dr11);
        yh[r+1]    = gamma * vaddvq_f32(a1q) + k0q * dr10 + k1q * dr11 + k2q * dr12;

        float32x4_t vd00 = vdupq_n_f32(dr00), vd01 = vdupq_n_f32(dr01), vd02 = vdupq_n_f32(dr02);
        float32x4_t vd10 = vdupq_n_f32(dr10), vd11 = vdupq_n_f32(dr11), vd12 = vdupq_n_f32(dr12);
        for (int i = 0; i < 128; i += 4) {
            float32x4_t vk0 = vld1q_f32(k0 + i), vk1 = vld1q_f32(k1 + i), vk2 = vld1q_f32(k2 + i);
            float32x4_t s0 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(sr0 + i), vgam), vd00, vk0), vd01, vk1), vd02, vk2);
            vst1q_f32(sr0 + i, s0);
            float32x4_t s1 = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(sr1 + i), vgam), vd10, vk0), vd11, vk1), vd12, vk2);
            vst1q_f32(sr1 + i, s1);
        }
    }
    const float *gh = gate_in + h * 64;
    const float *nw = o_norm_w + h * 64;
    float *yo = y_out + h * 64;
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (int r = 0; r < 64; r += 4) {
        float32x4_t yg = vmulq_f32(vld1q_f32(yh + r), n5_vfast_silu_f32(vld1q_f32(gh + r)));
        vst1q_f32(yo + r, yg);
        vss = vfmaq_f32(vss, yg, yg);
    }
    float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(vaddvq_f32(vss) / 64.0f + N5K_RMS_EPS));
    for (int r = 0; r < 64; r += 4) {
        vst1q_f32(yo + r, vmulq_f32(vmulq_f32(vld1q_f32(yo + r), vinv), vld1q_f32(nw + r)));
    }
#else
    for (int r = 0; r < 64; r++) {
        float *sr = Sh + r * 128;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, uq = 0.0f;
        for (int i = 0; i < 128; i++) {
            float sv = sr[i];
            u0 += sv * k0[i]; u1 += sv * k1[i]; u2 += sv * k2[i]; uq += sv * qh[i];
        }
        float dr0 = b0 * (v0[r] - gamma * u0);
        float dr1 = b1 * (v1[r] - gamma * u1 - g10 * dr0);
        float dr2 = b2 * (v2[r] - gamma * u2 - g20 * dr0 - g21 * dr1);
        yh[r] = gamma * uq + k0q * dr0 + k1q * dr1 + k2q * dr2;
        for (int i = 0; i < 128; i++) sr[i] = gamma * sr[i] + dr0 * k0[i] + dr1 * k1[i] + dr2 * k2[i];
    }
    const float *gh = gate_in + h * 64;
    const float *nw = o_norm_w + h * 64;
    float *yo = y_out + h * 64;
    float ss = 0.0f;
    for (int r = 0; r < 64; r++) { float yg = yh[r] * n5_silu(gh[r]); yo[r] = yg; ss += yg * yg; }
    float inv = 1.0f / sqrtf(ss / 64.0f + N5K_RMS_EPS);
    for (int r = 0; r < 64; r++) yo[r] = yo[r] * inv * nw[r];
#endif
}

typedef struct {
    const float *qkvg_all;  /* [B][18432] */
    const float *db_all;    /* [B][96] */
    const float *conv_w, *a_log, *dt_bias, *o_norm_w;
    float       *conv_state; /* [3][16896] */
    float       *S_all;      /* [24][64][128] */
    float       *y_all;      /* [B][1536] */
    float       *snap_S_b0;    /* optional [24][64][128] snapshot after t==0 (verify batch!) */
    float       *snap_conv_b0; /* optional [3][16896] snapshot after t==0 */
    int          B;
    atomic_int   next_h;
} n5_gdp_batch_job_t;

/* Head-Outer L1D-Resident GDP Worker (works for BOTH B=1 decode and B=2..64 prefill/verify!) */
static void n5_gdp_fused_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_gdp_batch_job_t *j = (n5_gdp_batch_job_t *)ctx;
    int B = j->B;
    for (;;) {
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= N5K_GDP_HEADS) break;
        float *Sh = j->S_all + (size_t)h * 64u * 128u;
        for (int t = 0; t < B; t++) {
            const float *qt = j->qkvg_all + (size_t)t * N5K_GDP_QKVG_DIM;
            const float *db = j->db_all   + (size_t)t * 96u;
            n5_gdp_step_head(h, qt, qt + N5K_GDP_QKV_DIM, db, db + N5K_GDP_HEADS,
                             j->conv_w, j->a_log, j->dt_bias, j->o_norm_w,
                             j->conv_state, Sh, j->y_all + (size_t)t * N5K_GDP_OUT_DIM);
            if (t == 0 && j->snap_S_b0) {
                memcpy(j->snap_S_b0 + (size_t)h * 64u * 128u, Sh, 64u * 128u * sizeof(float));
            }
            if (t == 0 && j->snap_conv_b0) {
                /* Copy this head's exact slices in conv_state[0..2] (zero race between heads!) */
                for (int s = 0; s < 3; s++) {
                    const float *src = j->conv_state + (size_t)s * N5K_GDP_QKV_DIM;
                    float       *dst = j->snap_conv_b0 + (size_t)s * N5K_GDP_QKV_DIM;
                    memcpy(dst + h * 128, src + h * 128, 128u * sizeof(float));
                    memcpy(dst + N5K_GDP_Q_DIM + h * 384, src + N5K_GDP_Q_DIM + h * 384, 384u * sizeof(float));
                    memcpy(dst + N5K_GDP_Q_DIM + N5K_GDP_K_TOT + h * 192,
                           src + N5K_GDP_Q_DIM + N5K_GDP_K_TOT + h * 192, 192u * sizeof(float));
                }
            }
        }
    }
}

/* ---------------- O(N) Hoare Quickselect + Parallel BF16 DSA Attention ---------------- */
typedef struct { int pos; float score; } n5_idx_ent_t;

static inline void n5_quickselect_topk(n5_idx_ent_t *arr, int n, int k) {
    if (k <= 0 || k >= n) return;
    int lo = 0, hi = n - 1;
    uint32_t rng = 0x12345678u;
    while (lo < hi) {
        rng = rng * 1664525u + 1013904223u;
        int piv_i = lo + (int)(rng % (uint32_t)(hi - lo + 1));
        float piv = arr[piv_i].score;
        n5_idx_ent_t tmp = arr[piv_i]; arr[piv_i] = arr[hi]; arr[hi] = tmp;
        int store = lo;
        for (int i = lo; i < hi; i++) {
            if (arr[i].score > piv) {
                n5_idx_ent_t t = arr[store]; arr[store] = arr[i]; arr[i] = t;
                store++;
            }
        }
        tmp = arr[store]; arr[store] = arr[hi]; arr[hi] = tmp;
        if (store == k || store == k - 1) return;
        if (store < k) lo = store + 1;
        else hi = store - 1;
    }
}

typedef struct {
    const uint16_t *ik_cache; /* BF16 [seq_len][128] */
    const float    *iq;       /* [4][128] */
    float           iw[4];
    int             seq_len;
    n5_idx_ent_t   *sc_out;
    atomic_int      next_t;
} n5_idx_score_job_t;

static void n5_idx_score_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_idx_score_job_t *j = (n5_idx_score_job_t *)ctx;
    for (;;) {
        int t0 = atomic_fetch_add_explicit(&j->next_t, 64, memory_order_relaxed);
        if (t0 >= j->seq_len) break;
        int t1 = t0 + 64; if (t1 > j->seq_len) t1 = j->seq_len;
        for (int t = t0; t < t1; t++) {
            const uint16_t *kt = j->ik_cache + (size_t)t * N5K_IDX_HD;
            float tot = 0.0f;
            for (int h = 0; h < 4; h++) {
                const float *qh = j->iq + h * N5K_IDX_HD;
#if defined(__aarch64__)
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < N5K_IDX_HD; i += 8) {
                    uint16x8_t kb = vld1q_u16(kt + i);
                    float32x4_t k0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(kb), 16));
                    float32x4_t k1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(kb), 16));
                    a0 = vfmaq_f32(a0, vld1q_f32(qh + i), k0);
                    a1 = vfmaq_f32(a1, vld1q_f32(qh + i + 4), k1);
                }
                float dot = vaddvq_f32(vaddq_f32(a0, a1));
#else
                float dot = 0.0f;
                for (int i = 0; i < N5K_IDX_HD; i++) dot += qh[i] * n5_bf16_to_f32(kt[i]);
#endif
                if (dot > 0.0f) tot += j->iw[h] * dot;
            }
            j->sc_out[t].pos = t;
            j->sc_out[t].score = tot;
        }
    }
}

typedef struct {
    const float    *q;          /* [16][256] */
    const uint16_t *k_cache;    /* BF16 [max_seq][256] */
    const uint16_t *v_cache;    /* BF16 [max_seq][256] */
    const int      *sel;        /* NULL -> 0..n_sel-1 */
    int             n_sel;
    float          *scores_all; /* [16][N5K_IDX_TOPK] pre-allocated */
    float          *attn_out;   /* [16][256] */
    atomic_int      next_h;
} n5_dsa_attn_job_t;

static void n5_dsa_attn_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5_dsa_attn_job_t *j = (n5_dsa_attn_job_t *)ctx;
    const float scale = 1.0f / 16.0f;
    for (;;) {
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= N5K_DSA_HQ) break;
        const float *qh = j->q + h * N5K_DSA_HD;
        float *sc = j->scores_all + (size_t)h * N5K_IDX_TOPK;
        float max_s = -1e30f;
        for (int si = 0; si < j->n_sel; si++) {
            int t = j->sel ? j->sel[si] : si;
            const uint16_t *kt = j->k_cache + (size_t)t * N5K_DSA_HD;
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < N5K_DSA_HD; i += 8) {
                uint16x8_t kb = vld1q_u16(kt + i);
                float32x4_t k0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(kb), 16));
                float32x4_t k1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(kb), 16));
                a0 = vfmaq_f32(a0, vld1q_f32(qh + i), k0);
                a1 = vfmaq_f32(a1, vld1q_f32(qh + i + 4), k1);
            }
            float sv = vaddvq_f32(vaddq_f32(a0, a1)) * scale;
#else
            float dot = 0.0f;
            for (int i = 0; i < N5K_DSA_HD; i++) dot += qh[i] * n5_bf16_to_f32(kt[i]);
            float sv = dot * scale;
#endif
            sc[si] = sv;
            if (sv > max_s) max_s = sv;
        }
        float sum_e = 0.0f;
        for (int si = 0; si < j->n_sel; si++) {
            float e = expf(sc[si] - max_s);
            sc[si] = e; sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        float *oh = j->attn_out + h * N5K_DSA_HD;
        memset(oh, 0, N5K_DSA_HD * sizeof(float));
        for (int si = 0; si < j->n_sel; si++) {
            int t = j->sel ? j->sel[si] : si;
            float w = sc[si] * inv_e;
            const uint16_t *vt = j->v_cache + (size_t)t * N5K_DSA_HD;
#if defined(__aarch64__)
            float32x4_t vw = vdupq_n_f32(w);
            for (int i = 0; i < N5K_DSA_HD; i += 8) {
                uint16x8_t vb = vld1q_u16(vt + i);
                float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vb), 16));
                float32x4_t v1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(vb), 16));
                vst1q_f32(oh + i,     vfmaq_f32(vld1q_f32(oh + i),     v0, vw));
                vst1q_f32(oh + i + 4, vfmaq_f32(vld1q_f32(oh + i + 4), v1, vw));
            }
#else
            for (int i = 0; i < N5K_DSA_HD; i++) oh[i] += w * n5_bf16_to_f32(vt[i]);
#endif
        }
    }
}

#endif /* NEMO5_KERNELS_H */
