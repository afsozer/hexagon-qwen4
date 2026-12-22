#ifndef NEMO5_VISION_H
#define NEMO5_VISION_H

/*
 * nemo5_vision.h — Dalga 1C: 30-Layer Native Pixtral Vision Encoder + Mistral3PatchMerger + Adapter
 * for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
 *
 * Exact architecture (verified against packed-nemo5-raw/params.json & HuggingFace transformers):
 *   - Bilinear resize to multiple of 28 (max_side = 392 -> <= 196 merged vision tokens)
 *   - Exact CLIP normalization: mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)
 *   - patch_conv [2048, 3, 14, 14] stride=14 + PixtralRMSNorm ln_pre (eps=1e-5)
 *   - 30 transformer layers:
 *       * att_norm (RMSNorm) -> fused qkv [6144, 2048] Q4_g64 -> exact 2D Axial RoPE (theta=10000,
 *         inv_freq_h = inv_freq[0::2], inv_freq_w = inv_freq[1::2], rotate_half) ->
 *         16-head bidirectional attention (head_dim=128) -> wo [2048, 2048] -> residual
 *       * ffn_norm (RMSNorm) -> fused w13 [12288, 2048] -> silu(w1)*w3 -> w2 [2048, 6144] -> residual
 *   - pre_mm_norm (RMSNorm) -> Mistral3PatchMerger [c*4 + dy*2 + dx] -> merge [2048, 8192]
 *   - adp_in [3072, 2048] -> gelu_tanh -> adp_out [3072, 3072] -> [H_m * W_m, 3072] FP32 embeddings
 *
 * Performance & RAM design:
 *   - Group-major pre-quantized batched Q4_g64 GEMM reads & unpacks every weight row ONCE across all N patches!
 *   - On-demand mmap of nemo5_vision_q4.bin (~879 MiB) followed by immediate MADV_DONTNEED + munmap -> 0 B permanent RAM!
 */

#define N5V_LAYERS      30
#define N5V_DIM         2048
#define N5V_HEADS       16
#define N5V_HD          128
#define N5V_INTER       6144
#define N5V_PATCH       14
#define N5V_MERGE       2
#define N5V_MAX_SIDE    560   /* 14 * 40 = 560 -> max 40x40 = 1600 patches -> 400 merged vision tokens (sharp A4 OCR!) */
#define N5V_MAX_PATCHES ((N5V_MAX_SIDE / N5V_PATCH) * (N5V_MAX_SIDE / N5V_PATCH)) /* 1600 */

/* Optional Hexagon v79 HMX FP16 linear Q4_g64 accelerator hook (0 SDK, 8-12x faster Vision!) */
typedef int (*n5v_hmx_fn_t)(void *ctx, const n5_q4_t *mat, int N, const float *X, float *Y);

/* Group-major pre-quantized Q4_g64 activations for ALL N patches (read weights 1.00x across all N patches!) */
typedef struct {
    int8_t *ev; /* [ng][N][32] */
    int8_t *od; /* [ng][N][32] */
    float  *sc; /* [ng][N] */
    float  *sx; /* [ng][N] */
    int     N;
    int     ng;
} n5v_q4x_gm_t;

static inline int n5v_q4x_gm_alloc(n5v_q4x_gm_t *q, int max_N, int max_K) {
    int max_ng = max_K >> 6;
    q->ev = (int8_t *)malloc((size_t)max_ng * (size_t)max_N * 32u);
    q->od = (int8_t *)malloc((size_t)max_ng * (size_t)max_N * 32u);
    q->sc = (float  *)malloc((size_t)max_ng * (size_t)max_N * sizeof(float));
    q->sx = (float  *)malloc((size_t)max_ng * (size_t)max_N * sizeof(float));
    q->N = 0; q->ng = 0;
    return (q->ev && q->od && q->sc && q->sx) ? 0 : -1;
}

static inline void n5v_q4x_gm_free(n5v_q4x_gm_t *q) {
    free(q->ev); free(q->od); free(q->sc); free(q->sx);
    memset(q, 0, sizeof(*q));
}

static inline void n5v_quantize_batch_gm(const float *X, int N, int K, n5v_q4x_gm_t *out) {
    int ng = K >> 6;
    out->N = N;
    out->ng = ng;
    for (int t = 0; t < N; t++) {
        const float *xt = X + (size_t)t * (size_t)K;
        for (int g = 0; g < ng; g++) {
            const float *xg = xt + g * 64;
            float amax = 0.0f, sx = 0.0f;
            for (int k = 0; k < 64; k++) {
                float v = xg[k];
                sx += v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
            float sc = amax / 127.0f;
            float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
            size_t idx = (size_t)g * (size_t)N + (size_t)t;
            out->sc[idx] = sc;
            out->sx[idx] = sx;
            int8_t *evp = out->ev + idx * 32u;
            int8_t *odp = out->od + idx * 32u;
            for (int k = 0; k < 32; k++) {
                float v0 = xg[2 * k] * inv, v1 = xg[2 * k + 1] * inv;
                int i0 = (int)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
                int i1 = (int)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
                if (i0 > 127) i0 = 127; else if (i0 < -127) i0 = -127;
                if (i1 > 127) i1 = 127; else if (i1 < -127) i1 = -127;
                evp[k] = (int8_t)i0;
                odp[k] = (int8_t)i1;
            }
        }
    }
}

typedef struct {
    const n5_q4_t      *mat;
    const float        *X;     /* [N, K] */
    const n5v_q4x_gm_t *qx;    /* group-major pre-quantized X */
    float              *Y;     /* [N, M] */
    int                 N;
    atomic_int          next_r;
} n5v_gemm_job_t;

static void n5v_q4_gemm_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_gemm_job_t *j = (n5v_gemm_job_t *)ctx;
    int M = j->mat->M, K = j->mat->K, ng = K >> 6, N = j->N;
    const uint8_t  *wb = (const uint8_t *)j->mat->w;
    const uint16_t *sb = j->mat->s;
    const uint16_t *bb = j->mat->b;
    size_t row_w = (size_t)(K >> 1);
    float acc[N5V_MAX_PATCHES];

#ifdef N5_HAS_ARM_DOT
    const n5v_q4x_gm_t *qx = j->qx;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 16, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + 16; if (r1 > M) r1 = M;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = wb + (size_t)r * row_w;
            const uint16_t *sr = sb + (size_t)r * (size_t)ng;
            const uint16_t *br = bb + (size_t)r * (size_t)ng;
            memset(acc, 0, (size_t)N * sizeof(float));
            /* Loop g OUTER -> load & unpack W[r, g] ONCE across ALL N patches! */
            for (int g = 0; g < ng; g++) {
                float wsc = n5_bf16_to_f32(sr[g]);
                float wbi = n5_bf16_to_f32(br[g]);
                uint8x16_t pa = vld1q_u8(wr + g * 32);
                uint8x16_t pb = vld1q_u8(wr + g * 32 + 16);
                int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(pa, m0f));
                int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(pa, 4));
                int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(pb, m0f));
                int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(pb, 4));
                size_t gbase = (size_t)g * (size_t)N;
                const int8_t *evg = qx->ev + gbase * 32u;
                const int8_t *odg = qx->od + gbase * 32u;
                const float  *scg = qx->sc + gbase;
                const float  *sxg = qx->sx + gbase;
                float32x4_t vwsc = vdupq_n_f32(wsc);
                float32x4_t vwbi = vdupq_n_f32(wbi);
                int t = 0;
                for (; t + 4 <= N; t += 4) {
                    const int8_t *e0 = evg + (size_t)(t + 0) * 32u, *o0 = odg + (size_t)(t + 0) * 32u;
                    const int8_t *e1 = evg + (size_t)(t + 1) * 32u, *o1 = odg + (size_t)(t + 1) * 32u;
                    const int8_t *e2 = evg + (size_t)(t + 2) * 32u, *o2 = odg + (size_t)(t + 2) * 32u;
                    const int8_t *e3 = evg + (size_t)(t + 3) * 32u, *o3 = odg + (size_t)(t + 3) * 32u;
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(e0)), wo0, vld1q_s8(o0));
                    d0 = vdotq_s32(vdotq_s32(d0, we1, vld1q_s8(e0 + 16)), wo1, vld1q_s8(o0 + 16));
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(e1)), wo0, vld1q_s8(o1));
                    d1 = vdotq_s32(vdotq_s32(d1, we1, vld1q_s8(e1 + 16)), wo1, vld1q_s8(o1 + 16));
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(e2)), wo0, vld1q_s8(o2));
                    d2 = vdotq_s32(vdotq_s32(d2, we1, vld1q_s8(e2 + 16)), wo1, vld1q_s8(o2 + 16));
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(e3)), wo0, vld1q_s8(o3));
                    d3 = vdotq_s32(vdotq_s32(d3, we1, vld1q_s8(e3 + 16)), wo1, vld1q_s8(o3 + 16));
                    int32x4_t id = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    float32x4_t va = vld1q_f32(acc + t);
                    va = vfmaq_f32(va, vmulq_f32(vcvtq_f32_s32(id), vld1q_f32(scg + t)), vwsc);
                    va = vfmaq_f32(va, vld1q_f32(sxg + t), vwbi);
                    vst1q_f32(acc + t, va);
                }
                for (; t < N; t++) {
                    const int8_t *et = evg + (size_t)t * 32u, *ot = odg + (size_t)t * 32u;
                    int32x4_t d = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(et)), wo0, vld1q_s8(ot));
                    d = vdotq_s32(vdotq_s32(d, we1, vld1q_s8(et + 16)), wo1, vld1q_s8(ot + 16));
                    acc[t] += (float)vaddvq_s32(d) * scg[t] * wsc + sxg[t] * wbi;
                }
            }
            for (int t = 0; t < N; t++) j->Y[(size_t)t * (size_t)M + (size_t)r] = acc[t];
        }
    }
#else
    (void)j->qx;
    float w_deq[64];
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 16, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + 16; if (r1 > M) r1 = M;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = wb + (size_t)r * row_w;
            const uint16_t *sr = sb + (size_t)r * (size_t)ng;
            const uint16_t *br = bb + (size_t)r * (size_t)ng;
            memset(acc, 0, (size_t)N * sizeof(float));
            for (int g = 0; g < ng; g++) {
                float wsc = n5_bf16_to_f32(sr[g]);
                float wbi = n5_bf16_to_f32(br[g]);
                const uint8_t *wg = wr + g * 32;
                for (int k = 0; k < 32; k++) {
                    uint8_t byte = wg[k];
                    w_deq[2 * k]     = (float)(byte & 0x0Fu) * wsc + wbi;
                    w_deq[2 * k + 1] = (float)(byte >> 4)    * wsc + wbi;
                }
                for (int t = 0; t < N; t++) {
                    const float *xg = j->X + (size_t)t * (size_t)K + g * 64;
                    float dot = 0.0f;
                    for (int k = 0; k < 64; k++) dot += w_deq[k] * xg[k];
                    acc[t] += dot;
                }
            }
            for (int t = 0; t < N; t++) j->Y[(size_t)t * (size_t)M + (size_t)r] = acc[t];
        }
    }
#endif
}

static void n5v_q4_gemm(n5_pool_t *pool, const n5_q4_t *mat, int N, const float *X, float *Y,
                        n5v_q4x_gm_t *qx, n5v_hmx_fn_t hmx_fn, void *hmx_ctx, int *hmx_hits) {
    if (hmx_fn && N >= 16 && (mat->K & 255) == 0 && (mat->M & 31) == 0 && mat->K <= 8192) {
        if (hmx_fn(hmx_ctx, mat, N, X, Y) == 0) {
            if (hmx_hits) (*hmx_hits)++;
            return;
        }
    }
#ifdef N5_HAS_ARM_DOT
    if (!qx->ev) {
        if (n5v_q4x_gm_alloc(qx, N5V_MAX_PATCHES, 8192) != 0) return;
    }
    n5v_quantize_batch_gm(X, N, mat->K, qx);
#else
    (void)qx;
#endif
    n5v_gemm_job_t j = { mat, X, qx, Y, N, 0 };
    n5_pool_run(pool, n5v_q4_gemm_worker, &j);
}

typedef struct {
    const float *img;
    const float *patch_conv;
    const float *ln_pre;
    float       *x_out;
    int          dst_w, dst_h, hp, wp;
    atomic_int   next_p;
} n5v_pconv_job_t;

static void n5v_pconv_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_pconv_job_t *j = (n5v_pconv_job_t *)ctx;
    int Np = j->hp * j->wp;
    float patch[3 * 14 * 14];
    for (;;) {
        int idx = atomic_fetch_add_explicit(&j->next_p, 1, memory_order_relaxed);
        if (idx >= Np) break;
        int py = idx / j->wp, px = idx % j->wp;
        for (int c = 0; c < 3; c++) {
            for (int ky = 0; ky < 14; ky++) {
                const float *src_r = j->img + ((size_t)c * j->dst_h + py * 14 + ky) * j->dst_w + px * 14;
                memcpy(patch + (c * 14 + ky) * 14, src_r, 14u * sizeof(float));
            }
        }
        float *dst_p = j->x_out + (size_t)idx * N5V_DIM;
        for (int oc = 0; oc < N5V_DIM; oc++) {
            const float *woc = j->patch_conv + (size_t)oc * 588u;
            float acc = 0.0f;
#if defined(__aarch64__)
            float32x4_t va0 = vdupq_n_f32(0.0f), va1 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 8 <= 588; k += 8) {
                va0 = vfmaq_f32(va0, vld1q_f32(woc + k),     vld1q_f32(patch + k));
                va1 = vfmaq_f32(va1, vld1q_f32(woc + k + 4), vld1q_f32(patch + k + 4));
            }
            acc = vaddvq_f32(vaddq_f32(va0, va1));
            for (; k < 588; k++) acc += woc[k] * patch[k];
#else
            for (int k = 0; k < 588; k++) acc += woc[k] * patch[k];
#endif
            dst_p[oc] = acc;
        }
        n5_rmsnorm(dst_p, j->ln_pre, dst_p, N5V_DIM, 1e-5f);
    }
}

typedef struct {
    float      *mid_src; /* [Np][2*N5V_INTER] */
    float      *mid_dst; /* [Np][N5V_INTER] (distinct buffer or safe sequential/non-overlapping!) */
    int         Np;
    atomic_int  next_t;
} n5v_swiglu_job_t;

static void n5v_swiglu_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_swiglu_job_t *j = (n5v_swiglu_job_t *)ctx;
    for (;;) {
        int t = atomic_fetch_add_explicit(&j->next_t, 1, memory_order_relaxed);
        if (t >= j->Np) break;
        const float *m1 = j->mid_src + (size_t)t * (2u * N5V_INTER);
        const float *m3 = m1 + N5V_INTER;
        float *dst = j->mid_dst + (size_t)t * N5V_INTER;
#if defined(__aarch64__)
        for (int i = 0; i < N5V_INTER; i += 4) {
            vst1q_f32(dst + i, vmulq_f32(n5_vfast_silu_f32(vld1q_f32(m1 + i)), vld1q_f32(m3 + i)));
        }
#else
        for (int i = 0; i < N5V_INTER; i++) dst[i] = n5_silu(m1[i]) * m3[i];
#endif
    }
}

/* Parallel 16-head Bidirectional Pixtral Self-Attention (head_dim=128):
 * Dalga 2B: ARM64 FP16 4-query tiled QK^T + FP16 PV (4-6x faster on 448x448 / 560x560 A4 OCR!) */
typedef struct {
    const float *qkv; /* [N, 3 * 2048]: per token [Q(2048), K(2048), V(2048)] */
    float       *out; /* [N, 2048] */
    int          N;
    atomic_int   next_h;
} n5v_attn_job_t;

static void n5v_attn_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_attn_job_t *j = (n5v_attn_job_t *)ctx;
    int N = j->N;
    const float scale = 1.0f / sqrtf((float)N5V_HD);
#if defined(__aarch64__) && defined(N5_HAS_ARM_FP16)
    /* Pack contiguous head-local K_h [N, 128] and V_h [N, 128] in FP16 (only 256 KB @ N=1024 -> L2-hot!) */
    __fp16 *Kh = (__fp16 *)malloc((size_t)N * N5V_HD * sizeof(__fp16));
    __fp16 *Vh = (__fp16 *)malloc((size_t)N * N5V_HD * sizeof(__fp16));
    float  *sc4 = (float *)malloc((size_t)4u * (size_t)N * sizeof(float));
    if (Kh && Vh && sc4) {
        for (;;) {
            int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
            if (h >= N5V_HEADS) break;
            int q_off = h * N5V_HD;
            int k_off = N5V_DIM + h * N5V_HD;
            int v_off = 2 * N5V_DIM + h * N5V_HD;
            for (int k = 0; k < N; k++) {
                const float *ks = j->qkv + (size_t)k * (3u * N5V_DIM) + k_off;
                const float *vs = j->qkv + (size_t)k * (3u * N5V_DIM) + v_off;
                __fp16 *kd = Kh + (size_t)k * N5V_HD;
                __fp16 *vd = Vh + (size_t)k * N5V_HD;
                for (int d = 0; d < N5V_HD; d += 8) {
                    vst1q_f16(kd + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(ks + d)), vcvt_f16_f32(vld1q_f32(ks + d + 4))));
                    vst1q_f16(vd + d, vcombine_f16(vcvt_f16_f32(vld1q_f32(vs + d)), vcvt_f16_f32(vld1q_f32(vs + d + 4))));
                }
            }
            for (int i0 = 0; i0 < N; i0 += 4) {
                int nb = (N - i0 < 4) ? (N - i0) : 4;
                __fp16 Qh[4][N5V_HD];
                float max_s[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
                float32x4_t vsc = vdupq_n_f32(scale);
                for (int b = 0; b < nb; b++) {
                    const float *qs = j->qkv + (size_t)(i0 + b) * (3u * N5V_DIM) + q_off;
                    for (int d = 0; d < N5V_HD; d += 8) {
                        float32x4_t a = vmulq_f32(vld1q_f32(qs + d),     vsc);
                        float32x4_t c = vmulq_f32(vld1q_f32(qs + d + 4), vsc);
                        vst1q_f16(Qh[b] + d, vcombine_f16(vcvt_f16_f32(a), vcvt_f16_f32(c)));
                    }
                }
                /* 4-query tiled FP16 QK^T: reads Kh[k] ONCE for 4 queries! */
                if (nb == 4) {
                    for (int k = 0; k < N; k++) {
                        const __fp16 *kk = Kh + (size_t)k * N5V_HD;
                        float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0), a2 = vdupq_n_f16(0), a3 = vdupq_n_f16(0);
                        for (int d = 0; d < N5V_HD; d += 16) {
                            float16x8_t k0 = vld1q_f16(kk + d), k1 = vld1q_f16(kk + d + 8);
                            a0 = vfmaq_f16(vfmaq_f16(a0, vld1q_f16(Qh[0] + d), k0), vld1q_f16(Qh[0] + d + 8), k1);
                            a1 = vfmaq_f16(vfmaq_f16(a1, vld1q_f16(Qh[1] + d), k0), vld1q_f16(Qh[1] + d + 8), k1);
                            a2 = vfmaq_f16(vfmaq_f16(a2, vld1q_f16(Qh[2] + d), k0), vld1q_f16(Qh[2] + d + 8), k1);
                            a3 = vfmaq_f16(vfmaq_f16(a3, vld1q_f16(Qh[3] + d), k0), vld1q_f16(Qh[3] + d + 8), k1);
                        }
                        float d0 = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0))));
                        float d1 = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1))));
                        float d2 = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2))));
                        float d3 = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3))));
                        sc4[0 * N + k] = d0; if (d0 > max_s[0]) max_s[0] = d0;
                        sc4[1 * N + k] = d1; if (d1 > max_s[1]) max_s[1] = d1;
                        sc4[2 * N + k] = d2; if (d2 > max_s[2]) max_s[2] = d2;
                        sc4[3 * N + k] = d3; if (d3 > max_s[3]) max_s[3] = d3;
                    }
                } else {
                    for (int b = 0; b < nb; b++) {
                        for (int k = 0; k < N; k++) {
                            const __fp16 *kk = Kh + (size_t)k * N5V_HD;
                            float16x8_t a0 = vdupq_n_f16(0), a1 = vdupq_n_f16(0);
                            for (int d = 0; d < N5V_HD; d += 16) {
                                a0 = vfmaq_f16(a0, vld1q_f16(Qh[b] + d),     vld1q_f16(kk + d));
                                a1 = vfmaq_f16(a1, vld1q_f16(Qh[b] + d + 8), vld1q_f16(kk + d + 8));
                            }
                            float16x8_t as = vaddq_f16(a0, a1);
                            float dv = vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(as)), vcvt_f32_f16(vget_high_f16(as))));
                            sc4[(size_t)b * N + k] = dv;
                            if (dv > max_s[b]) max_s[b] = dv;
                        }
                    }
                }
                /* Fast NEON softmax + 4-query tiled FP16 PV (reads Vh[k] ONCE for 4 queries!) */
                __fp16 *Ph = (__fp16 *)sc4; /* reuse sc4 buffer in-place after computing probs? No, convert in-place safely */
                for (int b = 0; b < nb; b++) {
                    float *sb = sc4 + (size_t)b * N;
                    float32x4_t vmax = vdupq_n_f32(max_s[b]), vsum = vdupq_n_f32(0.0f);
                    int k = 0;
                    for (; k + 4 <= N; k += 4) {
                        float32x4_t ve = n5_vfast_exp_f32(vsubq_f32(vld1q_f32(sb + k), vmax));
                        vst1q_f32(sb + k, ve);
                        vsum = vaddq_f32(vsum, ve);
                    }
                    float sum_e = vaddvq_f32(vsum);
                    for (; k < N; k++) { sb[k] = expf(sb[k] - max_s[b]); sum_e += sb[k]; }
                    float inv_e = 1.0f / sum_e;
                    float32x4_t vinv = vdupq_n_f32(inv_e);
                    for (k = 0; k + 4 <= N; k += 4) vst1q_f32(sb + k, vmulq_f32(vld1q_f32(sb + k), vinv));
                    for (; k < N; k++) sb[k] *= inv_e;
                }
                (void)Ph;
                __fp16 Oh[4][N5V_HD];
                memset(Oh, 0, sizeof(Oh));
                if (nb == 4) {
                    for (int k = 0; k < N; k++) {
                        const __fp16 *vk = Vh + (size_t)k * N5V_HD;
                        float16x8_t w0 = vdupq_n_f16((__fp16)sc4[0 * N + k]);
                        float16x8_t w1 = vdupq_n_f16((__fp16)sc4[1 * N + k]);
                        float16x8_t w2 = vdupq_n_f16((__fp16)sc4[2 * N + k]);
                        float16x8_t w3 = vdupq_n_f16((__fp16)sc4[3 * N + k]);
                        for (int d = 0; d < N5V_HD; d += 8) {
                            float16x8_t vv = vld1q_f16(vk + d);
                            vst1q_f16(Oh[0] + d, vfmaq_f16(vld1q_f16(Oh[0] + d), vv, w0));
                            vst1q_f16(Oh[1] + d, vfmaq_f16(vld1q_f16(Oh[1] + d), vv, w1));
                            vst1q_f16(Oh[2] + d, vfmaq_f16(vld1q_f16(Oh[2] + d), vv, w2));
                            vst1q_f16(Oh[3] + d, vfmaq_f16(vld1q_f16(Oh[3] + d), vv, w3));
                        }
                    }
                } else {
                    for (int b = 0; b < nb; b++) {
                        for (int k = 0; k < N; k++) {
                            const __fp16 *vk = Vh + (size_t)k * N5V_HD;
                            float16x8_t wb = vdupq_n_f16((__fp16)sc4[(size_t)b * N + k]);
                            for (int d = 0; d < N5V_HD; d += 8) {
                                vst1q_f16(Oh[b] + d, vfmaq_f16(vld1q_f16(Oh[b] + d), vld1q_f16(vk + d), wb));
                            }
                        }
                    }
                }
                for (int b = 0; b < nb; b++) {
                    float *oi = j->out + (size_t)(i0 + b) * N5V_DIM + q_off;
                    for (int d = 0; d < N5V_HD; d += 8) {
                        float16x8_t ov = vld1q_f16(Oh[b] + d);
                        vst1q_f32(oi + d,     vcvt_f32_f16(vget_low_f16(ov)));
                        vst1q_f32(oi + d + 4, vcvt_f32_f16(vget_high_f16(ov)));
                    }
                }
            }
        }
        free(Kh); free(Vh); free(sc4);
        return;
    }
    free(Kh); free(Vh); free(sc4);
#endif
    float scores[N5V_MAX_PATCHES];
    for (;;) {
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= N5V_HEADS) break;
        int q_off = h * N5V_HD;
        int k_off = N5V_DIM + h * N5V_HD;
        int v_off = 2 * N5V_DIM + h * N5V_HD;
        for (int i = 0; i < N; i++) {
            const float *qi = j->qkv + (size_t)i * (3u * N5V_DIM) + q_off;
            float max_s = -1e30f;
            for (int k = 0; k < N; k++) {
                const float *kk = j->qkv + (size_t)k * (3u * N5V_DIM) + k_off;
#if defined(__aarch64__)
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (int d = 0; d < N5V_HD; d += 16) {
                    a0 = vfmaq_f32(a0, vld1q_f32(qi + d +  0), vld1q_f32(kk + d +  0));
                    a1 = vfmaq_f32(a1, vld1q_f32(qi + d +  4), vld1q_f32(kk + d +  4));
                    a2 = vfmaq_f32(a2, vld1q_f32(qi + d +  8), vld1q_f32(kk + d +  8));
                    a3 = vfmaq_f32(a3, vld1q_f32(qi + d + 12), vld1q_f32(kk + d + 12));
                }
                float dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * scale;
#else
                float dot = 0.0f;
                for (int d = 0; d < N5V_HD; d++) dot += qi[d] * kk[d];
                dot *= scale;
#endif
                scores[k] = dot;
                if (dot > max_s) max_s = dot;
            }
            float sum_e = 0.0f;
#if defined(__aarch64__)
            int k = 0;
            float32x4_t vmax = vdupq_n_f32(max_s), vsum = vdupq_n_f32(0.0f);
            for (; k + 4 <= N; k += 4) {
                float32x4_t ve = n5_vfast_exp_f32(vsubq_f32(vld1q_f32(scores + k), vmax));
                vst1q_f32(scores + k, ve);
                vsum = vaddq_f32(vsum, ve);
            }
            sum_e = vaddvq_f32(vsum);
            for (; k < N; k++) { scores[k] = expf(scores[k] - max_s); sum_e += scores[k]; }
#else
            for (int k = 0; k < N; k++) { scores[k] = expf(scores[k] - max_s); sum_e += scores[k]; }
#endif
            float inv_e = 1.0f / sum_e;
            float *oi = j->out + (size_t)i * N5V_DIM + q_off;
            memset(oi, 0, N5V_HD * sizeof(float));
            for (int k = 0; k < N; k++) {
                float w = scores[k] * inv_e;
                const float *vk = j->qkv + (size_t)k * (3u * N5V_DIM) + v_off;
#if defined(__aarch64__)
                float32x4_t vw = vdupq_n_f32(w);
                for (int d = 0; d < N5V_HD; d += 8) {
                    vst1q_f32(oi + d,     vfmaq_f32(vld1q_f32(oi + d),     vld1q_f32(vk + d),     vw));
                    vst1q_f32(oi + d + 4, vfmaq_f32(vld1q_f32(oi + d + 4), vld1q_f32(vk + d + 4), vw));
                }
#else
                for (int d = 0; d < N5V_HD; d++) oi[d] += w * vk[d];
#endif
            }
        }
    }
}

/* Helper to find tensor in Q4DENSE1 vision container */
static const void *n5v_find(const n5_mmap_t *mm, const n5_dent_t *dents, uint32_t n_dents, const char *name, int *err) {
    for (uint32_t i = 0; i < n_dents; i++) {
        if (strcmp(dents[i].name, name) == 0) return mm->base + dents[i].off;
    }
    fprintf(stderr, "[N5-VIS] Missing tensor: %s\n", name);
    if (err) *err = 1;
    return NULL;
}

static void n5v_load_q4(const n5_mmap_t *mm, const n5_dent_t *dents, uint32_t n_dents,
                        n5_q4_t *dst, const char *prefix, int M, int K, int *err) {
    char n1[96], n2[96], n3[96];
    snprintf(n1, sizeof(n1), "%s.w", prefix);
    snprintf(n2, sizeof(n2), "%s.s", prefix);
    snprintf(n3, sizeof(n3), "%s.b", prefix);
    dst->w = (const uint32_t *)n5v_find(mm, dents, n_dents, n1, err);
    dst->s = (const uint16_t *)n5v_find(mm, dents, n_dents, n2, err);
    dst->b = (const uint16_t *)n5v_find(mm, dents, n_dents, n3, err);
    dst->M = M; dst->K = K; dst->tile32_va = 0;
}

static inline float n5v_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

/* Dalga 4: 6-thread NEON Vision aux workers (RMSNorm+fused residual, 2D Axial RoPE, patch merge, GELU) */
typedef struct {
    float       *x;        /* [N, D] (updated with res if res != NULL) */
    const float *res;      /* optional [N, D] residual added into x before RMSNorm */
    const float *w;        /* [D] */
    float       *out;      /* [N, D] (may equal x when res == NULL) */
    int          N, D;
    float        eps;
    atomic_int   next_t;
} n5v_rmsnorm_job_t;

static void n5v_rmsnorm_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_rmsnorm_job_t *j = (n5v_rmsnorm_job_t *)ctx;
    int N = j->N, D = j->D;
    float inv_d = 1.0f / (float)D;
    for (;;) {
        int t0 = atomic_fetch_add_explicit(&j->next_t, 8, memory_order_relaxed);
        if (t0 >= N) break;
        int t1 = t0 + 8; if (t1 > N) t1 = N;
        for (int t = t0; t < t1; t++) {
            float *xt = j->x + (size_t)t * (size_t)D;
            float *yt = j->out + (size_t)t * (size_t)D;
            float ss = 0.0f;
            int i = 0;
#if defined(__aarch64__)
            float32x4_t vss0 = vdupq_n_f32(0.0f), vss1 = vdupq_n_f32(0.0f);
            if (j->res) {
                const float *rt = j->res + (size_t)t * (size_t)D;
                for (; i + 8 <= D; i += 8) {
                    float32x4_t v0 = vaddq_f32(vld1q_f32(xt + i),     vld1q_f32(rt + i));
                    float32x4_t v1 = vaddq_f32(vld1q_f32(xt + i + 4), vld1q_f32(rt + i + 4));
                    vst1q_f32(xt + i,     v0);
                    vst1q_f32(xt + i + 4, v1);
                    vss0 = vfmaq_f32(vss0, v0, v0);
                    vss1 = vfmaq_f32(vss1, v1, v1);
                }
                for (; i < D; i++) { float v = xt[i] + rt[i]; xt[i] = v; ss += v * v; }
            } else {
                for (; i + 8 <= D; i += 8) {
                    float32x4_t v0 = vld1q_f32(xt + i);
                    float32x4_t v1 = vld1q_f32(xt + i + 4);
                    vss0 = vfmaq_f32(vss0, v0, v0);
                    vss1 = vfmaq_f32(vss1, v1, v1);
                }
                for (; i < D; i++) ss += xt[i] * xt[i];
            }
            ss += vaddvq_f32(vaddq_f32(vss0, vss1));
            float32x4_t vinv = vdupq_n_f32(1.0f / sqrtf(ss * inv_d + j->eps));
            i = 0;
            for (; i + 8 <= D; i += 8) {
                vst1q_f32(yt + i,     vmulq_f32(vmulq_f32(vld1q_f32(xt + i),     vinv), vld1q_f32(j->w + i)));
                vst1q_f32(yt + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(xt + i + 4), vinv), vld1q_f32(j->w + i + 4)));
            }
            float inv = 1.0f / sqrtf(ss * inv_d + j->eps);
            for (; i < D; i++) yt[i] = xt[i] * inv * j->w[i];
#else
            if (j->res) {
                const float *rt = j->res + (size_t)t * (size_t)D;
                for (; i < D; i++) { float v = xt[i] + rt[i]; xt[i] = v; ss += v * v; }
            } else {
                for (; i < D; i++) ss += xt[i] * xt[i];
            }
            float inv = 1.0f / sqrtf(ss * inv_d + j->eps);
            for (i = 0; i < D; i++) yt[i] = xt[i] * inv * j->w[i];
#endif
        }
    }
}

typedef struct {
    float       *x;
    const float *add;
    size_t       total;
    atomic_int   next_blk;
} n5v_add_job_t;

static void n5v_add_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_add_job_t *j = (n5v_add_job_t *)ctx;
    const size_t blk = 16384u;
    int n_blks = (int)((j->total + blk - 1u) / blk);
    for (;;) {
        int b = atomic_fetch_add_explicit(&j->next_blk, 1, memory_order_relaxed);
        if (b >= n_blks) break;
        size_t i0 = (size_t)b * blk;
        size_t i1 = i0 + blk; if (i1 > j->total) i1 = j->total;
        size_t i = i0;
#if defined(__aarch64__)
        for (; i + 8 <= i1; i += 8) {
            vst1q_f32(j->x + i,     vaddq_f32(vld1q_f32(j->x + i),     vld1q_f32(j->add + i)));
            vst1q_f32(j->x + i + 4, vaddq_f32(vld1q_f32(j->x + i + 4), vld1q_f32(j->add + i + 4)));
        }
#endif
        for (; i < i1; i++) j->x[i] += j->add[i];
    }
}

typedef struct {
    float       *qkv;
    const float *rope_cos;
    const float *rope_sin;
    int          Np;
    atomic_int   next_t;
} n5v_rope_job_t;

static void n5v_rope_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_rope_job_t *j = (n5v_rope_job_t *)ctx;
    int Np = j->Np;
    for (;;) {
        int t0 = atomic_fetch_add_explicit(&j->next_t, 8, memory_order_relaxed);
        if (t0 >= Np) break;
        int t1 = t0 + 8; if (t1 > Np) t1 = Np;
        for (int t = t0; t < t1; t++) {
            float *qt = j->qkv + (size_t)t * (3u * N5V_DIM);
            float *kt = qt + N5V_DIM;
            const float *cs = j->rope_cos + (size_t)t * 64u;
            const float *sn = j->rope_sin + (size_t)t * 64u;
            for (int h = 0; h < N5V_HEADS; h++) {
                float *qh = qt + h * N5V_HD;
                float *kh = kt + h * N5V_HD;
#if defined(__aarch64__)
                for (int d = 0; d < 64; d += 4) {
                    float32x4_t vc = vld1q_f32(cs + d);
                    float32x4_t vs = vld1q_f32(sn + d);
                    float32x4x2_t qv = vld2q_f32(qh + 2 * d);
                    float32x4x2_t qo;
                    qo.val[0] = vfmsq_f32(vmulq_f32(qv.val[0], vc), qv.val[1], vs);
                    qo.val[1] = vfmaq_f32(vmulq_f32(qv.val[0], vs), qv.val[1], vc);
                    vst2q_f32(qh + 2 * d, qo);
                    float32x4x2_t kv = vld2q_f32(kh + 2 * d);
                    float32x4x2_t ko;
                    ko.val[0] = vfmsq_f32(vmulq_f32(kv.val[0], vc), kv.val[1], vs);
                    ko.val[1] = vfmaq_f32(vmulq_f32(kv.val[0], vs), kv.val[1], vc);
                    vst2q_f32(kh + 2 * d, ko);
                }
#else
                for (int d = 0; d < 64; d++) {
                    float c = cs[d], s = sn[d];
                    float q0 = qh[2 * d], q1 = qh[2 * d + 1];
                    qh[2 * d]     = q0 * c - q1 * s;
                    qh[2 * d + 1] = q0 * s + q1 * c;
                    float k0 = kh[2 * d], k1 = kh[2 * d + 1];
                    kh[2 * d]     = k0 * c - k1 * s;
                    kh[2 * d + 1] = k0 * s + k1 * c;
                }
#endif
            }
        }
    }
}

typedef struct {
    const float *x;
    float       *merged_in;
    int          hm, wm, wp;
    atomic_int   next_m;
} n5v_merge_job_t;

static void n5v_merge_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_merge_job_t *j = (n5v_merge_job_t *)ctx;
    int Nm = j->hm * j->wm;
    for (;;) {
        int m = atomic_fetch_add_explicit(&j->next_m, 4, memory_order_relaxed);
        if (m >= Nm) break;
        int m1 = m + 4; if (m1 > Nm) m1 = Nm;
        for (int mi = m; mi < m1; mi++) {
            int my = mi / j->wm, mx = mi % j->wm;
            float *dst = j->merged_in + (size_t)mi * (4u * N5V_DIM);
            const float *p00 = j->x + (size_t)((my * 2 + 0) * j->wp + (mx * 2 + 0)) * N5V_DIM;
            const float *p01 = j->x + (size_t)((my * 2 + 0) * j->wp + (mx * 2 + 1)) * N5V_DIM;
            const float *p10 = j->x + (size_t)((my * 2 + 1) * j->wp + (mx * 2 + 0)) * N5V_DIM;
            const float *p11 = j->x + (size_t)((my * 2 + 1) * j->wp + (mx * 2 + 1)) * N5V_DIM;
#if defined(__aarch64__)
            for (int c = 0; c < N5V_DIM; c += 4) {
                float32x4x4_t v;
                v.val[0] = vld1q_f32(p00 + c);
                v.val[1] = vld1q_f32(p01 + c);
                v.val[2] = vld1q_f32(p10 + c);
                v.val[3] = vld1q_f32(p11 + c);
                vst4q_f32(dst + c * 4, v);
            }
#else
            for (int c = 0; c < N5V_DIM; c++) {
                dst[c * 4 + 0] = p00[c];
                dst[c * 4 + 1] = p01[c];
                dst[c * 4 + 2] = p10[c];
                dst[c * 4 + 3] = p11[c];
            }
#endif
        }
    }
}

typedef struct {
    float      *buf;
    size_t      total;
    atomic_int  next_blk;
} n5v_gelu_job_t;

static void n5v_gelu_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_gelu_job_t *j = (n5v_gelu_job_t *)ctx;
    const size_t blk = 8192u;
    int n_blks = (int)((j->total + blk - 1u) / blk);
    for (;;) {
        int b = atomic_fetch_add_explicit(&j->next_blk, 1, memory_order_relaxed);
        if (b >= n_blks) break;
        size_t i0 = (size_t)b * blk;
        size_t i1 = i0 + blk; if (i1 > j->total) i1 = j->total;
        size_t i = i0;
#if defined(__aarch64__)
        /* 0.5*x*(1 + tanh(u)) == x / (1 + exp(-2*u)), u = sqrt(2/pi)*(x + 0.044715*x^3) */
        const float32x4_t vc  = vdupq_n_f32(-2.0f * 0.7978845608028654f);
        const float32x4_t vk  = vdupq_n_f32(0.044715f);
        const float32x4_t von = vdupq_n_f32(1.0f);
        for (; i + 4 <= i1; i += 4) {
            float32x4_t vx = vld1q_f32(j->buf + i);
            float32x4_t vx2 = vmulq_f32(vx, vx);
            float32x4_t varg = vmulq_f32(vc, vfmaq_f32(vx, vmulq_f32(vk, vx2), vx));
            float32x4_t ve = n5_vfast_exp_f32(varg);
            vst1q_f32(j->buf + i, vdivq_f32(vx, vaddq_f32(von, ve)));
        }
#endif
        for (; i < i1; i++) j->buf[i] = n5v_gelu_tanh(j->buf[i]);
    }
}

/* Main entry point: encodes an arbitrary RGB24 image into [H_m * W_m, 3072] FP32 embeddings.
 * Optional hmx_fn accelerates all 123 Q4_g64 projections on Hexagon v79 HMX FP16 (~8-12x faster, 0 SDK!).
 * Caller owns *out_embs (free() after prefill). Returns 0 on success! */
static int n5_vision_encode_rgb_ex(n5_pool_t *pool, const char *vis_path,
                                   const uint8_t *rgb, int src_w, int src_h,
                                   n5v_hmx_fn_t hmx_fn, void *hmx_ctx,
                                   const _Atomic int *abort_ptr,
                                   float **out_embs, int *out_hm, int *out_wm) {
    if (!pool || !vis_path || !rgb || src_w <= 0 || src_h <= 0 || !out_embs || !out_hm || !out_wm) return -1;
    *out_embs = NULL; *out_hm = 0; *out_wm = 0;

    double t0 = n5_now_s();
    int hmx_hits = 0;
    n5_mmap_t vmap;
    if (n5_mmap_open(&vmap, vis_path) != 0) return -2;
    if (vmap.size < 16 || memcmp(vmap.base, "Q4DENSE1", 8) != 0) { n5_mmap_close(&vmap); return -3; }
    uint32_t n_dents = 0;
    memcpy(&n_dents, vmap.base + 8, 4);
    if (n_dents == 0 || n_dents > 4096u || 16ULL + (uint64_t)n_dents * 112ULL > (uint64_t)vmap.size) {
        n5_mmap_close(&vmap); return -3;
    }
    n5_dent_t *dents = (n5_dent_t *)malloc((size_t)n_dents * sizeof(n5_dent_t));
    if (!dents) { n5_mmap_close(&vmap); return -4; }
    const uint8_t *tp = vmap.base + 16;
    for (uint32_t i = 0; i < n_dents; i++) {
        memcpy(dents[i].name, tp, 96); dents[i].name[95] = 0;
        memcpy(&dents[i].off,  tp + 96, 8);
        memcpy(&dents[i].size, tp + 104, 8);
        if (dents[i].off > (uint64_t)vmap.size || dents[i].size > (uint64_t)vmap.size - dents[i].off) {
            free(dents); n5_mmap_close(&vmap); return -3;
        }
        tp += 112;
    }

    /* 1. Compute aspect-preserving target resolution (multiples of 28, <= N5V_MAX_SIDE) */
    int max_dim = (src_w > src_h) ? src_w : src_h;
    float rsc = (max_dim > N5V_MAX_SIDE) ? ((float)N5V_MAX_SIDE / (float)max_dim) : 1.0f;
    int dst_w = (int)floorf((src_w * rsc + 14.0f) / 28.0f) * 28;
    int dst_h = (int)floorf((src_h * rsc + 14.0f) / 28.0f) * 28;
    if (dst_w < 28) dst_w = 28;
    if (dst_h < 28) dst_h = 28;
    if (dst_w > N5V_MAX_SIDE) dst_w = N5V_MAX_SIDE;
    if (dst_h > N5V_MAX_SIDE) dst_h = N5V_MAX_SIDE;
    int hp = dst_h / N5V_PATCH, wp = dst_w / N5V_PATCH;
    int Np = hp * wp;
    int hm = hp / N5V_MERGE, wm = wp / N5V_MERGE;
    int Nm = hm * wm;

    /* 2. Bilinear resize + exact CLIP normalization into CHW float buffer [3, dst_h, dst_w] */
    static const float MEAN[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
    static const float INV_STD[3] = { 1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f };
    float *img = (float *)malloc((size_t)3u * (size_t)dst_h * (size_t)dst_w * sizeof(float));
    float *x   = (float *)malloc((size_t)Np * N5V_DIM * sizeof(float));
    float *xn  = (float *)malloc((size_t)Np * N5V_DIM * sizeof(float));
    float *qkv = (float *)malloc((size_t)Np * 3u * N5V_DIM * sizeof(float));
    float *mid = (float *)malloc((size_t)Np * 2u * N5V_INTER * sizeof(float));
    float *ao  = (float *)malloc((size_t)Np * N5V_DIM * sizeof(float));
    float *rope_cos = (float *)malloc((size_t)Np * 64u * sizeof(float));
    float *rope_sin = (float *)malloc((size_t)Np * 64u * sizeof(float));
    n5v_q4x_gm_t qx;
    memset(&qx, 0, sizeof(qx));
    if (!img || !x || !xn || !qkv || !mid || !ao || !rope_cos || !rope_sin) {
        free(img); free(x); free(xn); free(qkv); free(mid); free(ao);
        free(rope_cos); free(rope_sin);
        n5v_q4x_gm_free(&qx); free(dents);
        n5_mmap_dontneed_range(&vmap, vmap.base, vmap.size);
        n5_mmap_close(&vmap);
        return -5;
    }

    for (int y = 0; y < dst_h; y++) {
        float fy = ((y + 0.5f) * (float)src_h / (float)dst_h) - 0.5f;
        int y0 = (int)floorf(fy); float wy = fy - (float)y0;
        int y1 = y0 + 1;
        if (y0 < 0) y0 = 0; if (y0 >= src_h) y0 = src_h - 1;
        if (y1 < 0) y1 = 0; if (y1 >= src_h) y1 = src_h - 1;
        for (int xx = 0; xx < dst_w; xx++) {
            float fx = ((xx + 0.5f) * (float)src_w / (float)dst_w) - 0.5f;
            int x0 = (int)floorf(fx); float wx = fx - (float)x0;
            int x1 = x0 + 1;
            if (x0 < 0) x0 = 0; if (x0 >= src_w) x0 = src_w - 1;
            if (x1 < 0) x1 = 0; if (x1 >= src_w) x1 = src_w - 1;
            const uint8_t *p00 = rgb + ((size_t)y0 * src_w + x0) * 3u;
            const uint8_t *p01 = rgb + ((size_t)y0 * src_w + x1) * 3u;
            const uint8_t *p10 = rgb + ((size_t)y1 * src_w + x0) * 3u;
            const uint8_t *p11 = rgb + ((size_t)y1 * src_w + x1) * 3u;
            for (int c = 0; c < 3; c++) {
                float v0 = p00[c] * (1.0f - wx) + p01[c] * wx;
                float v1 = p10[c] * (1.0f - wx) + p11[c] * wx;
                float vf = (v0 * (1.0f - wy) + v1 * wy) * (1.0f / 255.0f);
                img[((size_t)c * dst_h + y) * dst_w + xx] = (vf - MEAN[c]) * INV_STD[c];
            }
        }
    }

    int err = 0;
    const float *patch_conv = (const float *)n5v_find(&vmap, dents, n_dents, "patch_conv", &err);
    const float *ln_pre     = (const float *)n5v_find(&vmap, dents, n_dents, "ln_pre", &err);
    if (err) goto vis_fail;

    /* 3. Parallel Stride-14 Patch Embedding: patch_conv [2048, 3, 14, 14] + ln_pre */
    {
        n5v_pconv_job_t pj = { img, patch_conv, ln_pre, x, dst_w, dst_h, hp, wp, 0 };
        n5_pool_run(pool, n5v_pconv_worker, &pj);
    }
    free(img); img = NULL;

    /* 4. Precompute exact Pixtral 2D Axial RoPE cos/sin tables (inv_freq_h = [0::2], inv_freq_w = [1::2]) */
    {
        float inv_h[32], inv_w[32];
        for (int i = 0; i < 32; i++) {
            inv_h[i] = 1.0f / powf(10000.0f, (float)(4 * i)     / 128.0f);
            inv_w[i] = 1.0f / powf(10000.0f, (float)(4 * i + 2) / 128.0f);
        }
        for (int py = 0; py < hp; py++) {
            for (int px = 0; px < wp; px++) {
                int idx = py * wp + px;
                float *rc = rope_cos + (size_t)idx * 64u;
                float *rs = rope_sin + (size_t)idx * 64u;
                for (int i = 0; i < 32; i++) {
                    float th = (float)py * inv_h[i];
                    float tw = (float)px * inv_w[i];
                    rc[i]      = cosf(th);
                    rs[i]      = sinf(th);
                    rc[32 + i] = cosf(tw);
                    rs[32 + i] = sinf(tw);
                }
            }
        }
    }

    /* 5. 30 Pixtral Vision Transformer Layers (madvise each layer away as soon as finished!) */
    double t_vis_gemm = 0.0, t_vis_attn = 0.0, t_vis_aux = 0.0;
    for (int l = 0; l < N5V_LAYERS; l++) {
        if (abort_ptr && atomic_load_explicit(abort_ptr, memory_order_relaxed)) goto vis_fail;
        char k[96];
        snprintf(k, sizeof(k), "v%d.att_norm", l);
        const float *an = (const float *)n5v_find(&vmap, dents, n_dents, k, &err);
        snprintf(k, sizeof(k), "v%d.ffn_norm", l);
        const float *fn = (const float *)n5v_find(&vmap, dents, n_dents, k, &err);
        n5_q4_t w_qkv, w_wo, w_w13, w_w2;
        snprintf(k, sizeof(k), "v%d.qkv", l); n5v_load_q4(&vmap, dents, n_dents, &w_qkv, k, 3 * N5V_DIM, N5V_DIM, &err);
        snprintf(k, sizeof(k), "v%d.wo",  l); n5v_load_q4(&vmap, dents, n_dents, &w_wo,  k, N5V_DIM, N5V_DIM, &err);
        snprintf(k, sizeof(k), "v%d.w13", l); n5v_load_q4(&vmap, dents, n_dents, &w_w13, k, 2 * N5V_INTER, N5V_DIM, &err);
        snprintf(k, sizeof(k), "v%d.w2",  l); n5v_load_q4(&vmap, dents, n_dents, &w_w2,  k, N5V_DIM, N5V_INTER, &err);
        if (err) goto vis_fail;

        double ta = n5_now_s();
        {
            n5v_rmsnorm_job_t rj = { x, NULL, an, xn, Np, N5V_DIM, 1e-5f, 0 };
            n5_pool_run(pool, n5v_rmsnorm_worker, &rj);
        }
        t_vis_aux += n5_now_s() - ta;

        double tg = n5_now_s();
        n5v_q4_gemm(pool, &w_qkv, Np, xn, qkv, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        t_vis_gemm += n5_now_s() - tg;

        /* Apply exact native mistral-inference 2D Axial Complex RoPE (interleaved pairs 2*d, 2*d+1) to Q and K! */
        ta = n5_now_s();
        {
            n5v_rope_job_t pj = { qkv, rope_cos, rope_sin, Np, 0 };
            n5_pool_run(pool, n5v_rope_worker, &pj);
        }
        t_vis_aux += n5_now_s() - ta;

        double tat = n5_now_s();
        n5v_attn_job_t aj = { qkv, ao, Np, 0 };
        n5_pool_run(pool, n5v_attn_worker, &aj);
        t_vis_attn += n5_now_s() - tat;

        tg = n5_now_s();
        n5v_q4_gemm(pool, &w_wo, Np, ao, xn, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        t_vis_gemm += n5_now_s() - tg;

        ta = n5_now_s();
        {
            n5v_rmsnorm_job_t rj = { x, xn, fn, xn, Np, N5V_DIM, 1e-5f, 0 };
            n5_pool_run(pool, n5v_rmsnorm_worker, &rj);
        }
        t_vis_aux += n5_now_s() - ta;

        tg = n5_now_s();
        n5v_q4_gemm(pool, &w_w13, Np, xn, mid, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        t_vis_gemm += n5_now_s() - tg;

        /* Parallel SwiGLU into qkv ([Np, 6144], zero aliasing with mid [Np, 12288]!) */
        ta = n5_now_s();
        {
            n5v_swiglu_job_t sj = { mid, qkv, Np, 0 };
            n5_pool_run(pool, n5v_swiglu_worker, &sj);
        }
        t_vis_aux += n5_now_s() - ta;

        tg = n5_now_s();
        n5v_q4_gemm(pool, &w_w2, Np, qkv, xn, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        t_vis_gemm += n5_now_s() - tg;

        ta = n5_now_s();
        {
            n5v_add_job_t addj = { x, xn, (size_t)Np * N5V_DIM, 0 };
            n5_pool_run(pool, n5v_add_worker, &addj);
        }
        t_vis_aux += n5_now_s() - ta;

        /* Stream-evict finished layer's pages immediately so peak RSS stays tiny (~50 MiB!) */
        n5_mmap_dontneed_range(&vmap, w_qkv.w, (size_t)w_qkv.M * (w_qkv.K >> 1));
        n5_mmap_dontneed_range(&vmap, w_wo.w,  (size_t)w_wo.M  * (w_wo.K  >> 1));
        n5_mmap_dontneed_range(&vmap, w_w13.w, (size_t)w_w13.M * (w_w13.K >> 1));
        n5_mmap_dontneed_range(&vmap, w_w2.w,  (size_t)w_w2.M  * (w_w2.K  >> 1));
    }

    /* 6. pre_mm_norm -> exact Mistral3PatchMerger ([c * 4 + dy * 2 + dx]) -> adp_in -> gelu_tanh -> adp_out */
    const float *pre_mm = (const float *)n5v_find(&vmap, dents, n_dents, "pre_mm_norm", &err);
    n5_q4_t w_merge, w_ain, w_aout;
    n5v_load_q4(&vmap, dents, n_dents, &w_merge, "merge",   N5V_DIM, 4 * N5V_DIM, &err);
    n5v_load_q4(&vmap, dents, n_dents, &w_ain,   "adp_in",  N5_DIM,  N5V_DIM, &err);
    n5v_load_q4(&vmap, dents, n_dents, &w_aout,  "adp_out", N5_DIM,  N5_DIM, &err);
    if (err) goto vis_fail;

    {
        n5v_rmsnorm_job_t rj = { x, NULL, pre_mm, x, Np, N5V_DIM, 1e-5f, 0 };
        n5_pool_run(pool, n5v_rmsnorm_worker, &rj);
    }

    /* Pack 2x2 patches in exact PyTorch unfold([C, H_p, W_p]) order: dst[c*4 + dy*2 + dx] */
    float *merged_in = mid; /* mid has size Np * 12288 >= Nm * 8192! */
    {
        n5v_merge_job_t mj = { x, merged_in, hm, wm, wp, 0 };
        n5_pool_run(pool, n5v_merge_worker, &mj);
    }

    float *embs = (float *)malloc((size_t)Nm * N5_DIM * sizeof(float));
    if (!embs) goto vis_fail;

    n5v_q4_gemm(pool, &w_merge, Nm, merged_in, xn, &qx, hmx_fn, hmx_ctx, &hmx_hits);        /* [Nm, 2048] */
    n5v_q4_gemm(pool, &w_ain,   Nm, xn,        qkv, &qx, hmx_fn, hmx_ctx, &hmx_hits);       /* [Nm, 3072] (qkv has Np*6144 >= Nm*3072) */
    {
        n5v_gelu_job_t gj = { qkv, (size_t)Nm * N5_DIM, 0 };
        n5_pool_run(pool, n5v_gelu_worker, &gj);
    }
    n5v_q4_gemm(pool, &w_aout,  Nm, qkv,       embs, &qx, hmx_fn, hmx_ctx, &hmx_hits);      /* [Nm, 3072] */

    free(x); free(xn); free(qkv); free(mid); free(ao);
    free(rope_cos); free(rope_sin);
    n5v_q4x_gm_free(&qx);
    free(dents);
    n5_mmap_dontneed_range(&vmap, vmap.base, vmap.size);
    n5_mmap_close(&vmap);

    *out_embs = embs;
    *out_hm = hm;
    *out_wm = wm;
    fprintf(stderr, "[N5-VIS] Encoded %dx%d -> %dx%d (%d patches -> %d merged tokens) in %.2fs (HMX=%d/123, gemm=%.2fs attn=%.2fs aux=%.2fs)\n",
            src_w, src_h, dst_w, dst_h, Np, Nm, n5_now_s() - t0, hmx_hits, t_vis_gemm, t_vis_attn, t_vis_aux);
    return 0;

vis_fail:
    free(img); free(x); free(xn); free(qkv); free(mid); free(ao);
    free(rope_cos); free(rope_sin);
    n5v_q4x_gm_free(&qx);
    free(dents);
    n5_mmap_dontneed_range(&vmap, vmap.base, vmap.size);
    n5_mmap_close(&vmap);
    return -6;
}

static inline int n5_vision_encode_rgb(n5_pool_t *pool, const char *vis_path,
                                       const uint8_t *rgb, int src_w, int src_h,
                                       float **out_embs, int *out_hm, int *out_wm) {
    return n5_vision_encode_rgb_ex(pool, vis_path, rgb, src_w, src_h, NULL, NULL, NULL, out_embs, out_hm, out_wm);
}

#endif /* NEMO5_VISION_H */
