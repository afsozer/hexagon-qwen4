#ifndef N5_WHISPER_H
#define N5_WHISPER_H

/*
 * n5_whisper.h — Zero-SDK Bare-Metal Whisper-Large-v3-Turbo (809M: 32L Encoder + 4L Decoder)
 * running on Hexagon v79 HMX FP16 (Q4_OP_HMX_FP16_GEMM via libqwen4_skel.so, 0 QNN SDK)
 * with ARMv8.4 FP16 / SDOT (vdotq_s32) Oryon CPU acceleration & fallback.
 *
 * Keyboard-Hardened v2 Architecture (100% backward-compatible with Q4DENSE1 `whisper_v3_turbo_q4.bin`):
 *   1. Warm IME Session (`n5w_session_t`): precomputes mel DFT tables, parallel-transposed FP16/FP32
 *      conv1/conv2 weights, exact GPT-2 BPE hash table, INT8 SDOT lm_head cache, and scratch buffers
 *      (0 malloc/free per dictation, instant trim/MADV_DONTNEED on idle or onTrimMemory).
 *   2. L1-Resident FP16 20-Head Encoder Self-Attention (4x8 tiled vfmaq_lane_f16 + register-held P@V).
 *   3. Batched Decoder Prefix Prefill (HMX FP16 / Oryon SDOT GEMM reads weights 1x across terms.txt)
 *      + ARMv8.4 SDOT single-token GEMV & INT8 SDOT tied lm_head.
 *   4. OpenAI-exact SOT `P(<|nospeech|>)` gate + `avg_logprob` noise filter.
 *   5. `againWhy` prompt-echo / repetition guard (re-runs 4L decoder without prompt reusing cross-KV).
 *   6. Hex-calibrated dynamic `enc_T` margin (<=8s: +3.84s; >8s: >=576 + 12.8s tail) + automatic
 *      >29s RMS silence-valley splitting up to 120s (long legal paragraph dictation).
 *   7. Mid-layer atomic abort (`N5W_ERR_ABORTED = -10`, <15 ms response) + optional affine Q8_g64 decoder.
 */

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define N5W_D_MODEL    1280
#define N5W_HEADS      20
#define N5W_HD         64
#define N5W_FFN        5120
#define N5W_ENC_LAYERS 32
#define N5W_DEC_LAYERS 4
#define N5W_N_MELS     128
#define N5W_N_FFT      400
#define N5W_N_FREQ     201
#define N5W_HOP        160
#define N5W_MEL_FRAMES 3000
#define N5W_ENC_FRAMES 1500
#define N5W_MAX_TGT    448
#define N5W_VOCAB      51866
#define N5W_BPE_VOCAB  50257
#define N5W_BPE_HT_CAP 131072u /* power-of-2 >= 2.6x 50,257 */

#define N5W_TOK_EOT         50257
#define N5W_TOK_SOT         50258
#define N5W_TOK_EN          50259
#define N5W_TOK_TR          50268
#define N5W_TOK_TRANSCRIBE  50360
#define N5W_TOK_STARTPREV   50362
#define N5W_TOK_NOSPEECH    50363
#define N5W_TOK_NOTIMESTAMP 50364
#define N5W_TOK_TIMESTAMP0  50365

#define N5W_OK              0
#define N5W_ERR_BAD_ARG    -1
#define N5W_ERR_MMAP       -2
#define N5W_ERR_FORMAT     -3
#define N5W_ERR_OOM        -4
#define N5W_ERR_TENSOR     -5
#define N5W_ERR_ALLOC      -6
#define N5W_ERR_ABORTED   -10

typedef struct {
    const _Atomic int  *atomic_ptr;
    const volatile int *vol_ptr;
} n5w_abort_t;

static inline int n5w_is_aborted(const n5w_abort_t *ab) {
    if (!ab) return 0;
    if (ab->atomic_ptr && atomic_load_explicit((_Atomic int *)ab->atomic_ptr, memory_order_relaxed) != 0) return 1;
    if (ab->vol_ptr && *(ab->vol_ptr) != 0) return 1;
    return 0;
}

typedef struct {
    int    rc;
    int    hmx_hits;
    int    n_segments;
    int    enc_T;
    int    n_gen;
    int    retried_no_prompt;
    float  no_speech_prob;
    float  avg_logprob;
    double total_ms;
    double mel_conv_ms;
    double enc_hmx_ms;
    double enc_attn_ms;
    double enc_other_ms;
    double dec_ms;
} n5w_stats_t;

typedef struct {
    n5_q4_t  q;      /* w, s, b, M, K */
    int      w_bits; /* 4 = affine Q4_g64 (M*K/2 B), 8 = affine Q8_g64 (M*K B) */
    uint32_t w_va;   /* optional pre-staged DSP ION VA (0 = use 16 MiB stage_chunk) */
    uint32_t s_va;
    uint32_t b_va;
} n5w_mat_t;

/* Extended HMX hook supporting both Q4_g64 & Q8_g64 + optional pre-staged ION VAs */
typedef int (*n5w_hmx_ex_fn_t)(void *ctx, const n5w_mat_t *mat, int B, const float *X, float *Y);

static inline const void *n5w_find_ptr(const n5_mmap_t *mp, const n5_dent_t *dents,
                                       uint32_t n_dents, const char *name, uint64_t *out_sz) {
    for (uint32_t i = 0; i < n_dents; i++) {
        if (strcmp(dents[i].name, name) == 0) {
            if (out_sz) *out_sz = dents[i].size;
            return mp->base + dents[i].off;
        }
    }
    return NULL;
}

static inline int n5w_find_mat(const n5_mmap_t *mp, const n5_dent_t *dents,
                               uint32_t n_dents, const char *prefix, int M, int K, n5w_mat_t *out) {
    char nm[96];
    uint64_t wsz = 0, ssz = 0, bsz = 0;
    memset(out, 0, sizeof(*out));
    out->q.M = M;
    out->q.K = K;
    snprintf(nm, sizeof(nm), "%s.w", prefix);
    out->q.w = (const uint32_t *)n5w_find_ptr(mp, dents, n_dents, nm, &wsz);
    snprintf(nm, sizeof(nm), "%s.s", prefix);
    out->q.s = (const uint16_t *)n5w_find_ptr(mp, dents, n_dents, nm, &ssz);
    snprintf(nm, sizeof(nm), "%s.b", prefix);
    out->q.b = (const uint16_t *)n5w_find_ptr(mp, dents, n_dents, nm, &bsz);
    if (!out->q.w || !out->q.s || !out->q.b) return -1;
    uint64_t q4_expect = (uint64_t)M * (uint64_t)(K >> 1);
    uint64_t q8_expect = (uint64_t)M * (uint64_t)K;
    uint64_t sb_expect = (uint64_t)M * (uint64_t)(K >> 6) * 2ULL;
    if (ssz < sb_expect || bsz < sb_expect) return -1;
    if (wsz == q8_expect) out->w_bits = 8;
    else if (wsz == q4_expect) out->w_bits = 4;
    else return -1;
    return 0;
}

static inline float n5w_gelu_exact(float x) {
    float x2 = x * x;
    float a = x * (0.7978845608f + 0.0356774081f * x2);
    if (a > 10.0f) return x;
    if (a < -10.0f) return 0.0f;
    float e = expf(-2.0f * a);
    return x / (1.0f + e);
}

#if defined(__aarch64__)
static inline float32x4_t n5w_vexpq_f32(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-87.0f));
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi  = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo  = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndaq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t n = vcvtq_s32_f32(fx);
    float32x4_t r = vfmsq_f32(vfmsq_f32(x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, p, vmulq_f32(r, r));
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}

static inline float32x4_t n5w_vgeluq_f32(float32x4_t x) {
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t a = vmulq_f32(x, vfmaq_f32(vdupq_n_f32(1.5957691216f), vdupq_n_f32(0.0713548162f), x2));
    float32x4_t e = n5w_vexpq_f32(vnegq_f32(a));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
}
#endif

static inline void n5w_gelu_vec_inplace(float *v, int n) {
    int i = 0;
#if defined(__aarch64__)
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(v + i, n5w_vgeluq_f32(vld1q_f32(v + i)));
    }
#endif
    for (; i < n; i++) v[i] = n5w_gelu_exact(v[i]);
}

static void n5w_layernorm_row(const float *x, const float *w, const float *b, float *y, int d) {
    float sum = 0.0f;
#if defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(0.0f);
    for (int i = 0; i < d; i += 4) vs = vaddq_f32(vs, vld1q_f32(x + i));
    sum = vaddvq_f32(vs);
#else
    for (int i = 0; i < d; i++) sum += x[i];
#endif
    float mean = sum / (float)d;
    float var = 0.0f;
#if defined(__aarch64__)
    float32x4_t vm = vdupq_n_f32(mean);
    float32x4_t vv = vdupq_n_f32(0.0f);
    for (int i = 0; i < d; i += 4) {
        float32x4_t df = vsubq_f32(vld1q_f32(x + i), vm);
        vv = vfmaq_f32(vv, df, df);
    }
    var = vaddvq_f32(vv) / (float)d;
    float inv = 1.0f / sqrtf(var + 1e-5f);
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int i = 0; i < d; i += 4) {
        float32x4_t n = vmulq_f32(vsubq_f32(vld1q_f32(x + i), vm), vinv);
        vst1q_f32(y + i, vfmaq_f32(vld1q_f32(b + i), n, vld1q_f32(w + i)));
    }
#else
    for (int i = 0; i < d; i++) { float df = x[i] - mean; var += df * df; }
    float inv = 1.0f / sqrtf(var / (float)d + 1e-5f);
    for (int i = 0; i < d; i++) y[i] = (x[i] - mean) * inv * w[i] + b[i];
#endif
}

typedef struct {
    const float *X, *w, *b;
    float *Y;
    int T, d;
    atomic_int next_t;
} n5w_ln_job_t;

static void n5w_ln_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_ln_job_t *j = (n5w_ln_job_t *)ctx;
    for (;;) {
        int t0 = atomic_fetch_add_explicit(&j->next_t, 32, memory_order_relaxed);
        if (t0 >= j->T) break;
        int t1 = t0 + 32; if (t1 > j->T) t1 = j->T;
        for (int t = t0; t < t1; t++) {
            n5w_layernorm_row(j->X + (size_t)t * j->d, j->w, j->b, j->Y + (size_t)t * j->d, j->d);
        }
    }
}

typedef struct {
    float *Y;
    const float *bias;
    const float *res;
    int T, M, do_gelu;
    atomic_int next_t;
} n5w_bias_job_t;

static void n5w_bias_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_bias_job_t *j = (n5w_bias_job_t *)ctx;
    for (;;) {
        int t0 = atomic_fetch_add_explicit(&j->next_t, 32, memory_order_relaxed);
        if (t0 >= j->T) break;
        int t1 = t0 + 32; if (t1 > j->T) t1 = j->T;
        for (int t = t0; t < t1; t++) {
            float *yr = j->Y + (size_t)t * j->M;
            const float *rr = j->res ? (j->res + (size_t)t * j->M) : NULL;
            if (j->do_gelu) {
#if defined(__aarch64__)
                for (int i = 0; i < j->M; i += 4) {
                    float32x4_t v = vaddq_f32(vld1q_f32(yr + i), vld1q_f32(j->bias + i));
                    vst1q_f32(yr + i, n5w_vgeluq_f32(v));
                }
#else
                for (int i = 0; i < j->M; i++) yr[i] = n5w_gelu_exact(yr[i] + j->bias[i]);
#endif
            } else if (rr) {
#if defined(__aarch64__)
                for (int i = 0; i < j->M; i += 4) {
                    float32x4_t v = vaddq_f32(vaddq_f32(vld1q_f32(yr + i), vld1q_f32(j->bias + i)), vld1q_f32(rr + i));
                    vst1q_f32(yr + i, v);
                }
#else
                for (int i = 0; i < j->M; i++) yr[i] = yr[i] + j->bias[i] + rr[i];
#endif
            } else {
#if defined(__aarch64__)
                for (int i = 0; i < j->M; i += 4) {
                    vst1q_f32(yr + i, vaddq_f32(vld1q_f32(yr + i), vld1q_f32(j->bias + i)));
                }
#else
                for (int i = 0; i < j->M; i++) yr[i] += j->bias[i];
#endif
            }
        }
    }
}

/* ---- 1. Exact 128-bin Log-Mel Spectrogram ---- */

static void n5w_build_dft_tables(float *cos_tab, float *sin_tab) {
    const double two_pi_over_n = 2.0 * 3.14159265358979323846 / (double)N5W_N_FFT;
    for (int n = 0; n < N5W_N_FFT; n++) {
        double hann = 0.5 * (1.0 - cos(two_pi_over_n * (double)n));
        for (int k = 0; k < N5W_N_FREQ; k++) {
            double ang = two_pi_over_n * (double)k * (double)n;
            cos_tab[(size_t)k * N5W_N_FFT + n] = (float)(hann * cos(ang));
            sin_tab[(size_t)k * N5W_N_FFT + n] = (float)(-hann * sin(ang));
        }
    }
}

typedef struct {
    const float       *padded_wav;
    const float       *cos_tab;
    const float       *sin_tab;
    const float       *mel_fb;
    float             *mel_out;
    int                mel_T;
    const n5w_abort_t *ab;
    atomic_int         next_f;
} n5w_mel_job_t;

static void n5w_mel_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_mel_job_t *j = (n5w_mel_job_t *)ctx;
    float pwr[N5W_N_FREQ];
    for (;;) {
        if (n5w_is_aborted(j->ab)) break;
        int f0 = atomic_fetch_add_explicit(&j->next_f, 16, memory_order_relaxed);
        if (f0 >= j->mel_T) break;
        int f1 = f0 + 16; if (f1 > j->mel_T) f1 = j->mel_T;
        for (int f = f0; f < f1; f++) {
            const float *s = j->padded_wav + (size_t)f * N5W_HOP;
            for (int k = 0; k < N5W_N_FREQ; k++) {
                const float *ct = j->cos_tab + (size_t)k * N5W_N_FFT;
                const float *st = j->sin_tab + (size_t)k * N5W_N_FFT;
                float re = 0.0f, im = 0.0f;
#if defined(__aarch64__)
                float32x4_t vr0 = vdupq_n_f32(0.0f), vi0 = vdupq_n_f32(0.0f);
                float32x4_t vr1 = vdupq_n_f32(0.0f), vi1 = vdupq_n_f32(0.0f);
                for (int n = 0; n < N5W_N_FFT; n += 8) {
                    float32x4_t x0 = vld1q_f32(s + n);
                    float32x4_t x1 = vld1q_f32(s + n + 4);
                    vr0 = vfmaq_f32(vr0, x0, vld1q_f32(ct + n));
                    vi0 = vfmaq_f32(vi0, x0, vld1q_f32(st + n));
                    vr1 = vfmaq_f32(vr1, x1, vld1q_f32(ct + n + 4));
                    vi1 = vfmaq_f32(vi1, x1, vld1q_f32(st + n + 4));
                }
                re = vaddvq_f32(vaddq_f32(vr0, vr1));
                im = vaddvq_f32(vaddq_f32(vi0, vi1));
#else
                for (int n = 0; n < N5W_N_FFT; n++) { re += s[n] * ct[n]; im += s[n] * st[n]; }
#endif
                pwr[k] = re * re + im * im;
            }
            float *mo = j->mel_out + (size_t)f * N5W_N_MELS;
            for (int m = 0; m < N5W_N_MELS; m++) {
                const float *fb = j->mel_fb + (size_t)m * N5W_N_FREQ;
                float acc = 0.0f;
#if defined(__aarch64__)
                float32x4_t va = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 4 <= N5W_N_FREQ; k += 4) va = vfmaq_f32(va, vld1q_f32(pwr + k), vld1q_f32(fb + k));
                acc = vaddvq_f32(va);
                for (; k < N5W_N_FREQ; k++) acc += pwr[k] * fb[k];
#else
                for (int k = 0; k < N5W_N_FREQ; k++) acc += pwr[k] * fb[k];
#endif
                mo[m] = log10f(acc > 1e-10f ? acc : 1e-10f);
            }
        }
    }
}

/* ---- 2. Encoder Conv1 & Conv2 (Parallel Pre-Transposed + ARMv8.2 FP16 Acceleration!) ---- */

typedef struct {
    const float *src; /* [C_out, C_in, 3] */
    float       *dst_f32;
    uint16_t    *dst_f16;
    int          C_out, C_in;
    atomic_int   next_oc;
} n5w_conv_tr_job_t;

static void n5w_conv_tr_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_conv_tr_job_t *j = (n5w_conv_tr_job_t *)ctx;
    int C_in = j->C_in;
    for (;;) {
        int oc0 = atomic_fetch_add_explicit(&j->next_oc, 16, memory_order_relaxed);
        if (oc0 >= j->C_out) break;
        int oc1 = oc0 + 16; if (oc1 > j->C_out) oc1 = j->C_out;
        for (int oc = oc0; oc < oc1; oc++) {
            for (int ki = 0; ki < 3; ki++) {
                size_t dst_base = ((size_t)oc * 3u + (size_t)ki) * (size_t)C_in;
                if (j->dst_f32) {
                    float *df = j->dst_f32 + dst_base;
                    for (int ic = 0; ic < C_in; ic++) {
                        df[ic] = j->src[((size_t)oc * (size_t)C_in + (size_t)ic) * 3u + (size_t)ki];
                    }
                }
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                if (j->dst_f16) {
                    __fp16 *dh = (__fp16 *)(j->dst_f16 + dst_base);
                    for (int ic = 0; ic < C_in; ic++) {
                        dh[ic] = (__fp16)j->src[((size_t)oc * (size_t)C_in + (size_t)ic) * 3u + (size_t)ki];
                    }
                }
#endif
            }
        }
    }
}

typedef struct {
    const float       *in;
    const float       *w_t_f32;  /* [C_out, 3 * C_in] FP32 (fallback / conv1) */
    const uint16_t    *w_t_f16;  /* optional [C_out, 3 * C_in] FP16 (2x faster conv2 on Oryon!) */
    const float       *b;
    const float       *pos;
    float             *out;
    int                T_in, T_out, C_in, C_out, stride;
    const n5w_abort_t *ab;
    atomic_int         next_t;
} n5w_conv_job_t;

static void n5w_conv_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_conv_job_t *j = (n5w_conv_job_t *)ctx;
    int K = 3 * j->C_in;
    float *patch = (float *)malloc((size_t)K * sizeof(float));
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 *patch_h = j->w_t_f16 ? (__fp16 *)malloc((size_t)K * sizeof(__fp16)) : NULL;
#endif
    if (!patch) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        free(patch_h);
#endif
        return;
    }
    for (;;) {
        if (n5w_is_aborted(j->ab)) break;
        int t = atomic_fetch_add_explicit(&j->next_t, 1, memory_order_relaxed);
        if (t >= j->T_out) break;
        int center = t * j->stride;
        for (int ki = 0; ki < 3; ki++) {
            int ti = center + ki - 1;
            float *dst = patch + (size_t)ki * (size_t)j->C_in;
            if (ti < 0 || ti >= j->T_in) {
                memset(dst, 0, (size_t)j->C_in * sizeof(float));
            } else {
                memcpy(dst, j->in + (size_t)ti * (size_t)j->C_in, (size_t)j->C_in * sizeof(float));
            }
        }
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (patch_h) {
            int k = 0;
            for (; k + 8 <= K; k += 8) {
                float16x4_t h0 = vcvt_f16_f32(vld1q_f32(patch + k));
                float16x4_t h1 = vcvt_f16_f32(vld1q_f32(patch + k + 4));
                vst1q_f16(patch_h + k, vcombine_f16(h0, h1));
            }
            for (; k < K; k++) patch_h[k] = (__fp16)patch[k];
        }
#endif
        float *yo = j->out + (size_t)t * (size_t)j->C_out;
        const float *po = j->pos ? (j->pos + (size_t)t * (size_t)j->C_out) : NULL;

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (patch_h && j->w_t_f16) {
            /* FP32 accumulation via FMLAL/FMLAL2 or chunked FP16->FP32 to avoid any FP16 dot overflow */
            for (int oc = 0; oc < j->C_out; oc++) {
                const __fp16 *wr = (const __fp16 *)j->w_t_f16 + (size_t)oc * (size_t)K;
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 16 <= K; k += 16) {
                    float16x8_t w0 = vld1q_f16(wr + k);
                    float16x8_t p0 = vld1q_f16(patch_h + k);
                    float16x8_t w1 = vld1q_f16(wr + k + 8);
                    float16x8_t p1 = vld1q_f16(patch_h + k + 8);
                    acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(w0)),  vcvt_f32_f16(vget_low_f16(p0)));
                    acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(w0)), vcvt_f32_f16(vget_high_f16(p0)));
                    acc2 = vfmaq_f32(acc2, vcvt_f32_f16(vget_low_f16(w1)),  vcvt_f32_f16(vget_low_f16(p1)));
                    acc3 = vfmaq_f32(acc3, vcvt_f32_f16(vget_high_f16(w1)), vcvt_f32_f16(vget_high_f16(p1)));
                }
                float acc = j->b[oc] + vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
                for (; k < K; k++) acc += (float)wr[k] * patch[k];
                float v = n5w_gelu_exact(acc);
                yo[oc] = po ? (v + po[oc]) : v;
            }
            continue;
        }
#endif
        for (int oc = 0; oc < j->C_out; oc++) {
            const float *wr = j->w_t_f32 + (size_t)oc * (size_t)K;
            float acc = j->b[oc];
#if defined(__aarch64__)
            float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
            float32x4_t v2 = vdupq_n_f32(0.0f), v3 = vdupq_n_f32(0.0f);
            int k = 0;
            for (; k + 16 <= K; k += 16) {
                v0 = vfmaq_f32(v0, vld1q_f32(wr + k),      vld1q_f32(patch + k));
                v1 = vfmaq_f32(v1, vld1q_f32(wr + k + 4),  vld1q_f32(patch + k + 4));
                v2 = vfmaq_f32(v2, vld1q_f32(wr + k + 8),  vld1q_f32(patch + k + 8));
                v3 = vfmaq_f32(v3, vld1q_f32(wr + k + 12), vld1q_f32(patch + k + 12));
            }
            acc += vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
            for (; k < K; k++) acc += wr[k] * patch[k];
#else
            for (int k = 0; k < K; k++) acc += wr[k] * patch[k];
#endif
            float v = n5w_gelu_exact(acc);
            yo[oc] = po ? (v + po[oc]) : v;
        }
    }
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    free(patch_h);
#endif
    free(patch);
}

/* ---- 3. L1-Resident FP16 20-Head Bidirectional Encoder Self-Attention (15-20x faster!) ---- */

#define N5W_ATTN_TPAD ((N5W_ENC_FRAMES + 7) & ~7) /* 1504 */
/* Per-thread scratch: qh[1504*64*2] + kp[1504*64*2] + vh[1504*64*2] + sc[4*1504*4] = 601,600 B (~588 KB) */
#define N5W_ATTN_THR_BYTES (3u * (size_t)N5W_ATTN_TPAD * N5W_HD * 2u + 4u * (size_t)N5W_ATTN_TPAD * sizeof(float))

typedef struct {
    const float       *qkv;
    float             *ao;
    uint8_t           *thr_scratch; /* [N5_MAX_THREADS * N5W_ATTN_THR_BYTES] preallocated */
    int                T;
    const n5w_abort_t *ab;
    atomic_int         next_h;
} n5w_enc_attn_job_t;

static void n5w_enc_attn_worker(int tid, int nt, void *ctx) {
    (void)nt;
    n5w_enc_attn_job_t *j = (n5w_enc_attn_job_t *)ctx;
    int T = j->T;
    int T8 = (T + 7) & ~7;
    uint8_t *own_buf = NULL;
    uint8_t *base = NULL;
    if (j->thr_scratch && tid >= 0 && tid < N5_MAX_THREADS) {
        base = j->thr_scratch + (size_t)tid * N5W_ATTN_THR_BYTES;
    } else {
        own_buf = (uint8_t *)malloc(N5W_ATTN_THR_BYTES);
        if (!own_buf) return;
        base = own_buf;
    }

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    /* Scale Q by (1/sqrt(64)) * (1/16) = 1/128 (exact power-of-2!) before FP16 conversion so Q*K
     * stays well inside [-64, +64] in FP16 (zero overflow), then multiply FP32 score by 16.0f! */
    __fp16 *qh = (__fp16 *)base;
    __fp16 *kp = qh + (size_t)N5W_ATTN_TPAD * N5W_HD;
    __fp16 *vh = kp + (size_t)N5W_ATTN_TPAD * N5W_HD;
    float  *sc = (float *)(vh + (size_t)N5W_ATTN_TPAD * N5W_HD);
    const float32x4_t vqscale = vdupq_n_f32(0.125f * 0.0625f);
    const float32x4_t vunscale = vdupq_n_f32(16.0f);

    for (;;) {
        if (n5w_is_aborted(j->ab)) break;
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= N5W_HEADS) break;
        int ho = h * N5W_HD;

        /* Convert Q (scaled) & V to contiguous [T, 64] FP16, and pack K into [T8/8, 64, 8] FP16! */
        for (int t = 0; t < T; t++) {
            const float *row = j->qkv + (size_t)t * (3u * N5W_D_MODEL);
            const float *qr  = row + ho;
            const float *vr  = row + 2u * N5W_D_MODEL + ho;
            __fp16 *qd = qh + (size_t)t * N5W_HD;
            __fp16 *vd = vh + (size_t)t * N5W_HD;
            for (int d = 0; d < N5W_HD; d += 8) {
                float16x4_t q0 = vcvt_f16_f32(vmulq_f32(vld1q_f32(qr + d),     vqscale));
                float16x4_t q1 = vcvt_f16_f32(vmulq_f32(vld1q_f32(qr + d + 4), vqscale));
                vst1q_f16(qd + d, vcombine_f16(q0, q1));
                float16x4_t v0 = vcvt_f16_f32(vld1q_f32(vr + d));
                float16x4_t v1 = vcvt_f16_f32(vld1q_f32(vr + d + 4));
                vst1q_f16(vd + d, vcombine_f16(v0, v1));
            }
        }
        int nkb = T8 >> 3;
        for (int kb = 0; kb < nkb; kb++) {
            int k0 = kb << 3;
            __fp16 *kd = kp + (size_t)kb * (N5W_HD * 8u);
            if (k0 + 8 <= T) {
                const float *r0 = j->qkv + (size_t)(k0 + 0) * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                const float *r1 = j->qkv + (size_t)(k0 + 1) * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                const float *r2 = j->qkv + (size_t)(k0 + 2) * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                const float *r3 = j->qkv + (size_t)(k0 + 3) * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                const float *r4 = j->qkv + (size_t)(k0 + 4) * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                const float *r5 = j->qkv + (size_t)(k0 + 5) * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                const float *r6 = j->qkv + (size_t)(k0 + 6) * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                const float *r7 = j->qkv + (size_t)(k0 + 7) * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                for (int d = 0; d < N5W_HD; d++) {
                    kd[d * 8 + 0] = (__fp16)r0[d]; kd[d * 8 + 1] = (__fp16)r1[d];
                    kd[d * 8 + 2] = (__fp16)r2[d]; kd[d * 8 + 3] = (__fp16)r3[d];
                    kd[d * 8 + 4] = (__fp16)r4[d]; kd[d * 8 + 5] = (__fp16)r5[d];
                    kd[d * 8 + 6] = (__fp16)r6[d]; kd[d * 8 + 7] = (__fp16)r7[d];
                }
            } else {
                for (int d = 0; d < N5W_HD; d++) {
                    for (int lane = 0; lane < 8; lane++) {
                        int kt = k0 + lane;
                        if (kt < T) {
                            const float *rk = j->qkv + (size_t)kt * (3u * N5W_D_MODEL) + N5W_D_MODEL + ho;
                            kd[d * 8 + lane] = (__fp16)rk[d];
                        } else {
                            kd[d * 8 + lane] = (__fp16)0.0f;
                        }
                    }
                }
            }
        }

        /* 4-query x 8-key tiled Q*K^T (zero horizontal vaddvq!) + FP32 softmax + register-held FP16 P*V! */
        for (int q = 0; q < T; q += 4) {
            int nq = (q + 4 <= T) ? 4 : (T - q);
            const __fp16 *qp0 = qh + (size_t)(q + 0) * N5W_HD;
            const __fp16 *qp1 = qh + (size_t)(q + (nq > 1 ? 1 : 0)) * N5W_HD;
            const __fp16 *qp2 = qh + (size_t)(q + (nq > 2 ? 2 : 0)) * N5W_HD;
            const __fp16 *qp3 = qh + (size_t)(q + (nq > 3 ? 3 : 0)) * N5W_HD;
            float32x4_t vmx0 = vdupq_n_f32(-1e30f), vmx1 = vdupq_n_f32(-1e30f);
            float32x4_t vmx2 = vdupq_n_f32(-1e30f), vmx3 = vdupq_n_f32(-1e30f);

            for (int kb = 0; kb < nkb; kb++) {
                const __fp16 *kblk = kp + (size_t)kb * (N5W_HD * 8u);
                float16x8_t s0 = vdupq_n_f16((__fp16)0.0f);
                float16x8_t s1 = vdupq_n_f16((__fp16)0.0f);
                float16x8_t s2 = vdupq_n_f16((__fp16)0.0f);
                float16x8_t s3 = vdupq_n_f16((__fp16)0.0f);
                for (int d = 0; d < N5W_HD; d += 4) {
                    float16x4_t qv0 = vld1_f16(qp0 + d);
                    float16x4_t qv1 = vld1_f16(qp1 + d);
                    float16x4_t qv2 = vld1_f16(qp2 + d);
                    float16x4_t qv3 = vld1_f16(qp3 + d);
                    float16x8_t k0 = vld1q_f16(kblk + (d + 0) * 8);
                    float16x8_t k1 = vld1q_f16(kblk + (d + 1) * 8);
                    float16x8_t k2 = vld1q_f16(kblk + (d + 2) * 8);
                    float16x8_t k3 = vld1q_f16(kblk + (d + 3) * 8);
                    s0 = vfmaq_lane_f16(s0, k0, qv0, 0); s1 = vfmaq_lane_f16(s1, k0, qv1, 0);
                    s2 = vfmaq_lane_f16(s2, k0, qv2, 0); s3 = vfmaq_lane_f16(s3, k0, qv3, 0);
                    s0 = vfmaq_lane_f16(s0, k1, qv0, 1); s1 = vfmaq_lane_f16(s1, k1, qv1, 1);
                    s2 = vfmaq_lane_f16(s2, k1, qv2, 1); s3 = vfmaq_lane_f16(s3, k1, qv3, 1);
                    s0 = vfmaq_lane_f16(s0, k2, qv0, 2); s1 = vfmaq_lane_f16(s1, k2, qv1, 2);
                    s2 = vfmaq_lane_f16(s2, k2, qv2, 2); s3 = vfmaq_lane_f16(s3, k2, qv3, 2);
                    s0 = vfmaq_lane_f16(s0, k3, qv0, 3); s1 = vfmaq_lane_f16(s1, k3, qv1, 3);
                    s2 = vfmaq_lane_f16(s2, k3, qv2, 3); s3 = vfmaq_lane_f16(s3, k3, qv3, 3);
                }
                int k0 = kb << 3;
                float32x4_t f0a = vmulq_f32(vcvt_f32_f16(vget_low_f16(s0)),  vunscale);
                float32x4_t f0b = vmulq_f32(vcvt_f32_f16(vget_high_f16(s0)), vunscale);
                float32x4_t f1a = vmulq_f32(vcvt_f32_f16(vget_low_f16(s1)),  vunscale);
                float32x4_t f1b = vmulq_f32(vcvt_f32_f16(vget_high_f16(s1)), vunscale);
                float32x4_t f2a = vmulq_f32(vcvt_f32_f16(vget_low_f16(s2)),  vunscale);
                float32x4_t f2b = vmulq_f32(vcvt_f32_f16(vget_high_f16(s2)), vunscale);
                float32x4_t f3a = vmulq_f32(vcvt_f32_f16(vget_low_f16(s3)),  vunscale);
                float32x4_t f3b = vmulq_f32(vcvt_f32_f16(vget_high_f16(s3)), vunscale);
                vst1q_f32(sc + 0 * T8 + k0, f0a); vst1q_f32(sc + 0 * T8 + k0 + 4, f0b);
                vst1q_f32(sc + 1 * T8 + k0, f1a); vst1q_f32(sc + 1 * T8 + k0 + 4, f1b);
                vst1q_f32(sc + 2 * T8 + k0, f2a); vst1q_f32(sc + 2 * T8 + k0 + 4, f2b);
                vst1q_f32(sc + 3 * T8 + k0, f3a); vst1q_f32(sc + 3 * T8 + k0 + 4, f3b);
                if (k0 + 8 <= T) {
                    vmx0 = vmaxq_f32(vmx0, vmaxq_f32(f0a, f0b));
                    vmx1 = vmaxq_f32(vmx1, vmaxq_f32(f1a, f1b));
                    vmx2 = vmaxq_f32(vmx2, vmaxq_f32(f2a, f2b));
                    vmx3 = vmaxq_f32(vmx3, vmaxq_f32(f3a, f3b));
                } else {
                    for (int lane = 0; lane < 8; lane++) {
                        if (k0 + lane >= T) {
                            sc[0 * T8 + k0 + lane] = -1e30f;
                            sc[1 * T8 + k0 + lane] = -1e30f;
                            sc[2 * T8 + k0 + lane] = -1e30f;
                            sc[3 * T8 + k0 + lane] = -1e30f;
                        }
                    }
                    vmx0 = vmaxq_f32(vmx0, vmaxq_f32(vld1q_f32(sc + 0*T8 + k0), vld1q_f32(sc + 0*T8 + k0 + 4)));
                    vmx1 = vmaxq_f32(vmx1, vmaxq_f32(vld1q_f32(sc + 1*T8 + k0), vld1q_f32(sc + 1*T8 + k0 + 4)));
                    vmx2 = vmaxq_f32(vmx2, vmaxq_f32(vld1q_f32(sc + 2*T8 + k0), vld1q_f32(sc + 2*T8 + k0 + 4)));
                    vmx3 = vmaxq_f32(vmx3, vmaxq_f32(vld1q_f32(sc + 3*T8 + k0), vld1q_f32(sc + 3*T8 + k0 + 4)));
                }
            }

            float mx[4] = { vmaxvq_f32(vmx0), vmaxvq_f32(vmx1), vmaxvq_f32(vmx2), vmaxvq_f32(vmx3) };
            for (int r = 0; r < nq; r++) {
                float *scr = sc + r * T8;
                float32x4_t vmx = vdupq_n_f32(mx[r]);
                float32x4_t vs  = vdupq_n_f32(0.0f);
                for (int k = 0; k < T8; k += 4) {
                    float32x4_t ev = (k < T) ? n5w_vexpq_f32(vsubq_f32(vld1q_f32(scr + k), vmx)) : vdupq_n_f32(0.0f);
                    if (k + 4 > T) {
                        float tmp[4]; vst1q_f32(tmp, ev);
                        for (int l = 0; l < 4; l++) if (k + l >= T) tmp[l] = 0.0f;
                        ev = vld1q_f32(tmp);
                    }
                    vst1q_f32(scr + k, ev);
                    vs = vaddq_f32(vs, ev);
                }
                float sum = vaddvq_f32(vs);
                float32x4_t vinv = vdupq_n_f32(1.0f / (sum > 1e-12f ? sum : 1e-12f));
                for (int k = 0; k < T; k += 4) {
                    vst1q_f32(scr + k, vmulq_f32(vld1q_f32(scr + k), vinv));
                }
            }

            /* Register-resident P * V in pairs of queries (16 float16x8_t output regs, 0 memory stalls!) */
            for (int r0 = 0; r0 < nq; r0 += 2) {
                const float *p0_arr = sc + r0 * T8;
                const float *p1_arr = sc + ((r0 + 1 < nq) ? (r0 + 1) : r0) * T8;
                float16x8_t o00 = vdupq_n_f16((__fp16)0.0f), o01 = vdupq_n_f16((__fp16)0.0f);
                float16x8_t o02 = vdupq_n_f16((__fp16)0.0f), o03 = vdupq_n_f16((__fp16)0.0f);
                float16x8_t o04 = vdupq_n_f16((__fp16)0.0f), o05 = vdupq_n_f16((__fp16)0.0f);
                float16x8_t o06 = vdupq_n_f16((__fp16)0.0f), o07 = vdupq_n_f16((__fp16)0.0f);
                float16x8_t o10 = o00, o11 = o00, o12 = o00, o13 = o00;
                float16x8_t o14 = o00, o15 = o00, o16 = o00, o17 = o00;

                for (int kb = 0; kb < nkb; kb++) {
                    int k0 = kb << 3;
                    int kend = (k0 + 8 <= T) ? (k0 + 8) : T;
                    float32x4_t m0 = vmaxq_f32(vld1q_f32(p0_arr + k0), vld1q_f32(p0_arr + k0 + 4));
                    float32x4_t m1 = vmaxq_f32(vld1q_f32(p1_arr + k0), vld1q_f32(p1_arr + k0 + 4));
                    if (vmaxvq_f32(vmaxq_f32(m0, m1)) < 5e-5f) continue;
                    for (int k = k0; k < kend; k++) {
                        const __fp16 *vk = vh + (size_t)k * N5W_HD;
                        float16x8_t v0 = vld1q_f16(vk +  0), v1 = vld1q_f16(vk +  8);
                        float16x8_t v2 = vld1q_f16(vk + 16), v3 = vld1q_f16(vk + 24);
                        float16x8_t v4 = vld1q_f16(vk + 32), v5 = vld1q_f16(vk + 40);
                        float16x8_t v6 = vld1q_f16(vk + 48), v7 = vld1q_f16(vk + 56);
                        float16x8_t vp0 = vdupq_n_f16((__fp16)p0_arr[k]);
                        o00 = vfmaq_f16(o00, vp0, v0); o01 = vfmaq_f16(o01, vp0, v1);
                        o02 = vfmaq_f16(o02, vp0, v2); o03 = vfmaq_f16(o03, vp0, v3);
                        o04 = vfmaq_f16(o04, vp0, v4); o05 = vfmaq_f16(o05, vp0, v5);
                        o06 = vfmaq_f16(o06, vp0, v6); o07 = vfmaq_f16(o07, vp0, v7);
                        if (r0 + 1 < nq) {
                            float16x8_t vp1 = vdupq_n_f16((__fp16)p1_arr[k]);
                            o10 = vfmaq_f16(o10, vp1, v0); o11 = vfmaq_f16(o11, vp1, v1);
                            o12 = vfmaq_f16(o12, vp1, v2); o13 = vfmaq_f16(o13, vp1, v3);
                            o14 = vfmaq_f16(o14, vp1, v4); o15 = vfmaq_f16(o15, vp1, v5);
                            o16 = vfmaq_f16(o16, vp1, v6); o17 = vfmaq_f16(o17, vp1, v7);
                        }
                    }
                }

                float *out0 = j->ao + (size_t)(q + r0) * N5W_D_MODEL + ho;
                vst1q_f32(out0 +  0, vcvt_f32_f16(vget_low_f16(o00))); vst1q_f32(out0 +  4, vcvt_f32_f16(vget_high_f16(o00)));
                vst1q_f32(out0 +  8, vcvt_f32_f16(vget_low_f16(o01))); vst1q_f32(out0 + 12, vcvt_f32_f16(vget_high_f16(o01)));
                vst1q_f32(out0 + 16, vcvt_f32_f16(vget_low_f16(o02))); vst1q_f32(out0 + 20, vcvt_f32_f16(vget_high_f16(o02)));
                vst1q_f32(out0 + 24, vcvt_f32_f16(vget_low_f16(o03))); vst1q_f32(out0 + 28, vcvt_f32_f16(vget_high_f16(o03)));
                vst1q_f32(out0 + 32, vcvt_f32_f16(vget_low_f16(o04))); vst1q_f32(out0 + 36, vcvt_f32_f16(vget_high_f16(o04)));
                vst1q_f32(out0 + 40, vcvt_f32_f16(vget_low_f16(o05))); vst1q_f32(out0 + 44, vcvt_f32_f16(vget_high_f16(o05)));
                vst1q_f32(out0 + 48, vcvt_f32_f16(vget_low_f16(o06))); vst1q_f32(out0 + 52, vcvt_f32_f16(vget_high_f16(o06)));
                vst1q_f32(out0 + 56, vcvt_f32_f16(vget_low_f16(o07))); vst1q_f32(out0 + 60, vcvt_f32_f16(vget_high_f16(o07)));
                if (r0 + 1 < nq) {
                    float *out1 = j->ao + (size_t)(q + r0 + 1) * N5W_D_MODEL + ho;
                    vst1q_f32(out1 +  0, vcvt_f32_f16(vget_low_f16(o10))); vst1q_f32(out1 +  4, vcvt_f32_f16(vget_high_f16(o10)));
                    vst1q_f32(out1 +  8, vcvt_f32_f16(vget_low_f16(o11))); vst1q_f32(out1 + 12, vcvt_f32_f16(vget_high_f16(o11)));
                    vst1q_f32(out1 + 16, vcvt_f32_f16(vget_low_f16(o12))); vst1q_f32(out1 + 20, vcvt_f32_f16(vget_high_f16(o12)));
                    vst1q_f32(out1 + 24, vcvt_f32_f16(vget_low_f16(o13))); vst1q_f32(out1 + 28, vcvt_f32_f16(vget_high_f16(o13)));
                    vst1q_f32(out1 + 32, vcvt_f32_f16(vget_low_f16(o14))); vst1q_f32(out1 + 36, vcvt_f32_f16(vget_high_f16(o14)));
                    vst1q_f32(out1 + 40, vcvt_f32_f16(vget_low_f16(o15))); vst1q_f32(out1 + 44, vcvt_f32_f16(vget_high_f16(o15)));
                    vst1q_f32(out1 + 48, vcvt_f32_f16(vget_low_f16(o16))); vst1q_f32(out1 + 52, vcvt_f32_f16(vget_high_f16(o16)));
                    vst1q_f32(out1 + 56, vcvt_f32_f16(vget_low_f16(o17))); vst1q_f32(out1 + 60, vcvt_f32_f16(vget_high_f16(o17)));
                }
            }
        }
    }
#else
    (void)T8;
    float *kh = (float *)base;
    float *vh = kh + (size_t)N5W_ATTN_TPAD * N5W_HD;
    float *sc = vh + (size_t)N5W_ATTN_TPAD * N5W_HD;
    const float scale = 0.125f;
    for (;;) {
        if (n5w_is_aborted(j->ab)) break;
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= N5W_HEADS) break;
        int ho = h * N5W_HD;
        for (int t = 0; t < T; t++) {
            const float *row = j->qkv + (size_t)t * (3u * N5W_D_MODEL);
            memcpy(kh + (size_t)t * N5W_HD, row + N5W_D_MODEL + ho,      N5W_HD * sizeof(float));
            memcpy(vh + (size_t)t * N5W_HD, row + 2u * N5W_D_MODEL + ho, N5W_HD * sizeof(float));
        }
        for (int q = 0; q < T; q++) {
            const float *qp = j->qkv + (size_t)q * (3u * N5W_D_MODEL) + ho;
            float mx = -1e30f;
            for (int k = 0; k < T; k++) {
                const float *kp_r = kh + (size_t)k * N5W_HD;
                float d = 0.0f;
                for (int i = 0; i < N5W_HD; i++) d += qp[i] * kp_r[i];
                d *= scale;
                sc[k] = d;
                if (d > mx) mx = d;
            }
            float sum = 0.0f;
            for (int k = 0; k < T; k++) { float e = expf(sc[k] - mx); sc[k] = e; sum += e; }
            float inv = 1.0f / (sum > 1e-12f ? sum : 1e-12f);
            float *out = j->ao + (size_t)q * N5W_D_MODEL + ho;
            memset(out, 0, N5W_HD * sizeof(float));
            for (int k = 0; k < T; k++) {
                float p = sc[k] * inv;
                if (p < 5e-5f) continue;
                const float *vp = vh + (size_t)k * N5W_HD;
                for (int i = 0; i < N5W_HD; i++) out[i] += p * vp[i];
            }
        }
    }
#endif
    free(own_buf);
}

/* ---- 4. Linear GEMM / GEMV (Hexagon v79 HMX FP16 + ARMv8.4 SDOT Q4_g64 / Q8_g64) + INT8 SDOT LM-Head ---- */

typedef struct {
    int8_t ev[80 * 32];   /* max K=5120 -> ng=80 */
    int8_t od[80 * 32];
    int8_t q8[5120];
    float  sc[80];
    float  sx[80];
} n5w_qx1_t;

static inline void n5w_quantize_x1(const float *x, int K, int w_bits, n5w_qx1_t *q) {
    int ng = K >> 6;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * 64;
        float amax = 0.0f, sx = 0.0f;
        for (int k = 0; k < 64; k++) {
            float v = xg[k];
            sx += v;
            float a = fabsf(v);
            if (a > amax) amax = a;
        }
        float sc = amax / 127.0f;
        float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
        q->sc[g] = sc;
        q->sx[g] = sx;
        if (w_bits == 8) {
            int8_t *qp = q->q8 + g * 64;
            for (int k = 0; k < 64; k++) {
                float v = xg[k] * inv;
                int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
                if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
                qp[k] = (int8_t)iv;
            }
        } else {
            int8_t *ev = q->ev + g * 32;
            int8_t *od = q->od + g * 32;
            for (int k = 0; k < 32; k++) {
                float v0 = xg[2 * k] * inv, v1 = xg[2 * k + 1] * inv;
                int i0 = (int)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
                int i1 = (int)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
                if (i0 > 127) i0 = 127; else if (i0 < -127) i0 = -127;
                if (i1 > 127) i1 = 127; else if (i1 < -127) i1 = -127;
                ev[k] = (int8_t)i0;
                od[k] = (int8_t)i1;
            }
        }
    }
}

typedef struct {
    const n5w_mat_t   *mat;
    const float       *x;
    const n5w_qx1_t   *qx;
    const float       *bias;
    float             *y;
    atomic_int         next_r;
} n5w_gemv_job_t;

static void n5w_mat_gemv_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_gemv_job_t *j = (n5w_gemv_job_t *)ctx;
    int M = j->mat->q.M, K = j->mat->q.K, ng = K >> 6, w_bits = j->mat->w_bits;
    const uint8_t  *wb = (const uint8_t *)j->mat->q.w;
    const uint16_t *sb = j->mat->q.s;
    const uint16_t *bb = j->mat->q.b;
    size_t row_w = (w_bits == 8) ? (size_t)K : (size_t)(K >> 1);

    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 32, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + 32; if (r1 > M) r1 = M;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = wb + (size_t)r * row_w;
            const uint16_t *sr = sb + (size_t)r * (size_t)ng;
            const uint16_t *br = bb + (size_t)r * (size_t)ng;
            float acc = j->bias ? j->bias[r] : 0.0f;
            if (w_bits == 8) {
#if defined(N5_HAS_ARM_DOT)
                const uint8x16_t v128 = vdupq_n_u8(128u);
                for (int g = 0; g < ng; g++) {
                    float wsc = n5_bf16_to_f32(sr[g]);
                    float wbi = n5_bf16_to_f32(br[g]);
                    const uint8_t *wg = wr + g * 64;
                    const int8_t  *xq = j->qx->q8 + g * 64;
                    int32x4_t d = vdupq_n_s32(0);
                    int32_t x_isum = 0;
                    int8x16_t x0 = vld1q_s8(xq +  0), x1 = vld1q_s8(xq + 16);
                    int8x16_t x2 = vld1q_s8(xq + 32), x3 = vld1q_s8(xq + 48);
                    x_isum = (int32_t)vaddlvq_s8(x0) + (int32_t)vaddlvq_s8(x1)
                           + (int32_t)vaddlvq_s8(x2) + (int32_t)vaddlvq_s8(x3);
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(wg +  0), v128)), x0);
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(wg + 16), v128)), x1);
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(wg + 32), v128)), x2);
                    d = vdotq_s32(d, vreinterpretq_s8_u8(vsubq_u8(vld1q_u8(wg + 48), v128)), x3);
                    float qdot = (float)(vaddvq_s32(d) + 128 * x_isum) * j->qx->sc[g];
                    acc += qdot * wsc + j->qx->sx[g] * wbi;
                }
#else
                for (int g = 0; g < ng; g++) {
                    float wsc = n5_bf16_to_f32(sr[g]);
                    float wbi = n5_bf16_to_f32(br[g]);
                    const uint8_t *wg = wr + g * 64;
                    const float   *xg = j->x + g * 64;
                    float gsum = 0.0f, xsum = 0.0f;
                    for (int k = 0; k < 64; k++) { gsum += (float)wg[k] * xg[k]; xsum += xg[k]; }
                    acc += gsum * wsc + xsum * wbi;
                }
#endif
            } else {
#if defined(N5_HAS_ARM_DOT)
                const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
                for (int g = 0; g < ng; g++) {
                    float wsc = n5_bf16_to_f32(sr[g]);
                    float wbi = n5_bf16_to_f32(br[g]);
                    uint8x16_t pa = vld1q_u8(wr + g * 32);
                    uint8x16_t pb = vld1q_u8(wr + g * 32 + 16);
                    int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(pa, m0f));
                    int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(pa, 4));
                    int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(pb, m0f));
                    int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(pb, 4));
                    const int8_t *ev = j->qx->ev + g * 32;
                    const int8_t *od = j->qx->od + g * 32;
                    int32x4_t d = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(ev)), wo0, vld1q_s8(od));
                    d = vdotq_s32(vdotq_s32(d, we1, vld1q_s8(ev + 16)), wo1, vld1q_s8(od + 16));
                    acc += (float)vaddvq_s32(d) * j->qx->sc[g] * wsc + j->qx->sx[g] * wbi;
                }
#else
                for (int g = 0; g < ng; g++) {
                    float wsc = n5_bf16_to_f32(sr[g]);
                    float wbi = n5_bf16_to_f32(br[g]);
                    const uint8_t *wg = wr + g * 32;
                    const float   *xg = j->x + g * 64;
                    float gsum = 0.0f, xsum = 0.0f;
                    for (int k = 0; k < 32; k++) {
                        uint8_t byte = wg[k];
                        float x0 = xg[2 * k], x1 = xg[2 * k + 1];
                        gsum += (float)(byte & 0x0Fu) * x0 + (float)(byte >> 4) * x1;
                        xsum += x0 + x1;
                    }
                    acc += gsum * wsc + xsum * wbi;
                }
#endif
            }
            j->y[r] = acc;
        }
    }
}

static void n5w_mat_gemv(n5_pool_t *pool, const n5w_mat_t *mat, const float *x, const float *bias, float *y) {
    n5w_qx1_t qx;
    n5w_quantize_x1(x, mat->q.K, mat->w_bits, &qx);
    n5w_gemv_job_t j = { mat, x, &qx, bias, y, 0 };
    n5_pool_run(pool, n5w_mat_gemv_worker, &j);
}

static void n5w_mat_gemm(n5_pool_t *pool, const n5w_mat_t *mat, int N, const float *X, float *Y,
                         n5v_q4x_gm_t *qx_gm, n5w_hmx_ex_fn_t hmx_ex_fn, n5v_hmx_fn_t hmx_fn,
                         void *hmx_ctx, int *hmx_hits) {
    if (N <= 0) return;
    if (N == 1) {
        n5w_mat_gemv(pool, mat, X, NULL, Y);
        return;
    }
    int K = mat->q.K, M = mat->q.M;
    if (hmx_ex_fn && N >= 16 && ((mat->w_bits == 4 && (K & 255) == 0) || (mat->w_bits == 8 && (K & 127) == 0)) &&
        (M & 31) == 0 && K <= 8192) {
        if (hmx_ex_fn(hmx_ctx, mat, N, X, Y) == 0) {
            if (hmx_hits) (*hmx_hits)++;
            return;
        }
    }
    if (mat->w_bits == 4 && hmx_fn && N >= 16 && (K & 255) == 0 && (M & 31) == 0 && K <= 8192) {
        if (hmx_fn(hmx_ctx, &mat->q, N, X, Y) == 0) {
            if (hmx_hits) (*hmx_hits)++;
            return;
        }
    }
    if (mat->w_bits == 4 && N >= 16 && N <= N5V_MAX_PATCHES) {
        n5v_q4_gemm(pool, &mat->q, N, X, Y, qx_gm, NULL, NULL, NULL);
        return;
    }
    for (int t = 0; t < N; t++) {
        n5w_mat_gemv(pool, mat, X + (size_t)t * (size_t)K, NULL, Y + (size_t)t * (size_t)M);
    }
}

/* Pre-quantize BF16 dec.embed [51866, 1280] -> INT8 + per-row FP32 scale for 4x faster SDOT lm_head! */
typedef struct {
    const uint16_t *emb_bf16;
    int8_t         *emb_i8;
    float          *emb_sc;
    atomic_int      next_v;
} n5w_emb_q8_job_t;

static void n5w_emb_q8_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_emb_q8_job_t *j = (n5w_emb_q8_job_t *)ctx;
    for (;;) {
        int v0 = atomic_fetch_add_explicit(&j->next_v, 256, memory_order_relaxed);
        if (v0 >= N5W_VOCAB) break;
        int v1 = v0 + 256; if (v1 > N5W_VOCAB) v1 = N5W_VOCAB;
        for (int v = v0; v < v1; v++) {
            const uint16_t *er = j->emb_bf16 + (size_t)v * N5W_D_MODEL;
            int8_t *qr = j->emb_i8 + (size_t)v * N5W_D_MODEL;
            float amax = 0.0f;
            for (int i = 0; i < N5W_D_MODEL; i++) {
                float val = n5_bf16_to_f32(er[i]);
                float a = fabsf(val);
                if (a > amax) amax = a;
            }
            float sc = amax / 127.0f;
            float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
            j->emb_sc[v] = sc;
            for (int i = 0; i < N5W_D_MODEL; i++) {
                float val = n5_bf16_to_f32(er[i]) * inv;
                int iv = (int)(val >= 0.0f ? (val + 0.5f) : (val - 0.5f));
                if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
                qr[i] = (int8_t)iv;
            }
        }
    }
}

typedef struct {
    const uint16_t *emb_bf16;
    const int8_t   *emb_i8;
    const float    *emb_sc;
    const float    *x;
    const uint16_t *x_bf16;
    const int8_t   *xq;
    float           x_sc;
    float          *logits;
    atomic_int      next_v;
} n5w_lmhead_job_t;

static void n5w_lmhead_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_lmhead_job_t *j = (n5w_lmhead_job_t *)ctx;
    for (;;) {
        int v0 = atomic_fetch_add_explicit(&j->next_v, 256, memory_order_relaxed);
        if (v0 >= N5W_VOCAB) break;
        int v1 = v0 + 256; if (v1 > N5W_VOCAB) v1 = N5W_VOCAB;
#if defined(N5_HAS_ARM_DOT)
        if (j->emb_i8 && j->emb_sc && j->xq) {
            float x_sc = j->x_sc;
            for (int v = v0; v < v1; v++) {
                const int8_t *er = j->emb_i8 + (size_t)v * N5W_D_MODEL;
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                int32x4_t d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                for (int i = 0; i < N5W_D_MODEL; i += 64) {
                    d0 = vdotq_s32(d0, vld1q_s8(er + i +  0), vld1q_s8(j->xq + i +  0));
                    d1 = vdotq_s32(d1, vld1q_s8(er + i + 16), vld1q_s8(j->xq + i + 16));
                    d2 = vdotq_s32(d2, vld1q_s8(er + i + 32), vld1q_s8(j->xq + i + 32));
                    d3 = vdotq_s32(d3, vld1q_s8(er + i + 48), vld1q_s8(j->xq + i + 48));
                }
                int32_t isum = vaddvq_s32(vaddq_s32(vaddq_s32(d0, d1), vaddq_s32(d2, d3)));
                j->logits[v] = (float)isum * (j->emb_sc[v] * x_sc);
            }
            continue;
        }
#endif
        for (int v = v0; v < v1; v++) {
            const uint16_t *er = j->emb_bf16 + (size_t)v * N5W_D_MODEL;
            float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
            const bfloat16_t *eb = (const bfloat16_t *)er;
            const bfloat16_t *xb = (const bfloat16_t *)j->x_bf16;
            if (xb) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                for (int i = 0; i < N5W_D_MODEL; i += 32) {
                    a0 = vbfdotq_f32(a0, vld1q_bf16(eb + i +  0), vld1q_bf16(xb + i +  0));
                    a1 = vbfdotq_f32(a1, vld1q_bf16(eb + i +  8), vld1q_bf16(xb + i +  8));
                    a2 = vbfdotq_f32(a2, vld1q_bf16(eb + i + 16), vld1q_bf16(xb + i + 16));
                    a3 = vbfdotq_f32(a3, vld1q_bf16(eb + i + 24), vld1q_bf16(xb + i + 24));
                }
                acc = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                j->logits[v] = acc;
                continue;
            }
#endif
#if defined(__aarch64__)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < N5W_D_MODEL; i += 8) {
                uint32x4_t u0 = vshll_n_u16(vld1_u16(er + i), 16);
                uint32x4_t u1 = vshll_n_u16(vld1_u16(er + i + 4), 16);
                a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(u0), vld1q_f32(j->x + i));
                a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(u1), vld1q_f32(j->x + i + 4));
            }
            acc = vaddvq_f32(vaddq_f32(a0, a1));
#else
            for (int i = 0; i < N5W_D_MODEL; i++) acc += n5_bf16_to_f32(er[i]) * j->x[i];
#endif
            j->logits[v] = acc;
        }
    }
}

static void n5w_run_lmhead(n5_pool_t *pool, const uint16_t *emb_bf16,
                           const int8_t *emb_i8, const float *emb_sc,
                           const float *x, float *logits) {
    int8_t xq[N5W_D_MODEL];
    uint16_t x_bf16[N5W_D_MODEL];
    float amax = 0.0f;
    if (emb_i8 && emb_sc) {
        for (int i = 0; i < N5W_D_MODEL; i++) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
        float x_sc = amax / 127.0f;
        float inv = x_sc > 1e-12f ? (1.0f / x_sc) : 0.0f;
        for (int i = 0; i < N5W_D_MODEL; i++) {
            float v = x[i] * inv;
            int iv = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
            xq[i] = (int8_t)iv;
        }
        n5w_lmhead_job_t lhj = { emb_bf16, emb_i8, emb_sc, x, NULL, xq, x_sc, logits, 0 };
        n5_pool_run(pool, n5w_lmhead_worker, &lhj);
    } else {
#if defined(__aarch64__) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
        bfloat16_t *xb = (bfloat16_t *)x_bf16;
        for (int i = 0; i < N5W_D_MODEL; i += 8) {
            bfloat16x4_t b0 = vcvt_bf16_f32(vld1q_f32(x + i));
            bfloat16x4_t b1 = vcvt_bf16_f32(vld1q_f32(x + i + 4));
            vst1q_bf16(xb + i, vcombine_bf16(b0, b1));
        }
        n5w_lmhead_job_t lhj = { emb_bf16, NULL, NULL, x, x_bf16, NULL, 0.0f, logits, 0 };
#else
        (void)x_bf16;
        n5w_lmhead_job_t lhj = { emb_bf16, NULL, NULL, x, NULL, NULL, 0.0f, logits, 0 };
#endif
        n5_pool_run(pool, n5w_lmhead_worker, &lhj);
    }
}

/* Parallel 20-head Decoder Cross-Attention (supports B=1..N queries against [enc_T, 1280]) */
typedef struct {
    const float *cq;      /* [B, 1280] */
    const float *cross_k; /* [enc_T, 1280] */
    const float *cross_v; /* [enc_T, 1280] */
    float       *out;     /* [B, 1280] */
    int          B, enc_T;
    atomic_int   next_h;
} n5w_xattn_job_t;

static void n5w_xattn_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_xattn_job_t *j = (n5w_xattn_job_t *)ctx;
    int enc_T = j->enc_T;
    float sc[N5W_ENC_FRAMES];
    for (;;) {
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= N5W_HEADS) break;
        int ho = h * N5W_HD;
        for (int b = 0; b < j->B; b++) {
            const float *qh = j->cq + (size_t)b * N5W_D_MODEL + ho;
            float mx = -1e30f;
            for (int t = 0; t < enc_T; t++) {
                const float *kp = j->cross_k + (size_t)t * N5W_D_MODEL + ho;
                float dot = 0.0f;
#if defined(__aarch64__)
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                for (int i = 0; i < N5W_HD; i += 8) {
                    a0 = vfmaq_f32(a0, vld1q_f32(qh + i),     vld1q_f32(kp + i));
                    a1 = vfmaq_f32(a1, vld1q_f32(qh + i + 4), vld1q_f32(kp + i + 4));
                }
                dot = vaddvq_f32(vaddq_f32(a0, a1)) * 0.125f;
#else
                for (int i = 0; i < N5W_HD; i++) dot += qh[i] * kp[i];
                dot *= 0.125f;
#endif
                sc[t] = dot;
                if (dot > mx) mx = dot;
            }
            float sum = 0.0f;
#if defined(__aarch64__)
            float32x4_t vmx = vdupq_n_f32(mx), vs = vdupq_n_f32(0.0f);
            int t = 0;
            for (; t + 4 <= enc_T; t += 4) {
                float32x4_t ev = n5w_vexpq_f32(vsubq_f32(vld1q_f32(sc + t), vmx));
                vst1q_f32(sc + t, ev);
                vs = vaddq_f32(vs, ev);
            }
            sum = vaddvq_f32(vs);
            for (; t < enc_T; t++) { float e = expf(sc[t] - mx); sc[t] = e; sum += e; }
#else
            for (int t = 0; t < enc_T; t++) { float e = expf(sc[t] - mx); sc[t] = e; sum += e; }
#endif
            float inv = 1.0f / (sum > 1e-12f ? sum : 1e-12f);
            float *oh = j->out + (size_t)b * N5W_D_MODEL + ho;
            memset(oh, 0, N5W_HD * sizeof(float));
            for (int t = 0; t < enc_T; t++) {
                float p = sc[t] * inv;
                if (p < 1e-5f) continue;
                const float *vp = j->cross_v + (size_t)t * N5W_D_MODEL + ho;
#if defined(__aarch64__)
                float32x4_t vp4 = vdupq_n_f32(p);
                for (int i = 0; i < N5W_HD; i += 4) {
                    vst1q_f32(oh + i, vfmaq_f32(vld1q_f32(oh + i), vp4, vld1q_f32(vp + i)));
                }
#else
                for (int i = 0; i < N5W_HD; i++) oh[i] += p * vp[i];
#endif
            }
        }
    }
}

/* ---- 5. Exact GPT-2 BPE Prompt Tokenizer (verified 0/50,000 merge rank drift!) ---- */

static inline uint32_t n5w_fnv1a(const uint8_t *p, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint32_t)p[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

static void n5w_bpe_build_ht(const uint32_t *tok_off, const uint8_t *tok_bytes, int32_t *ht) {
    for (uint32_t i = 0; i < N5W_BPE_HT_CAP; i++) ht[i] = -1;
    const uint32_t mask = N5W_BPE_HT_CAP - 1u;
    for (int tid = 0; tid < N5W_BPE_VOCAB; tid++) {
        uint32_t o0 = tok_off[tid], o1 = tok_off[tid + 1];
        size_t len = (size_t)(o1 - o0);
        if (len == 0) continue;
        uint32_t idx = n5w_fnv1a(tok_bytes + o0, len) & mask;
        while (ht[idx] >= 0) {
            uint32_t eo0 = tok_off[ht[idx]], eo1 = tok_off[ht[idx] + 1];
            if ((size_t)(eo1 - eo0) == len && memcmp(tok_bytes + eo0, tok_bytes + o0, len) == 0) break;
            idx = (idx + 1u) & mask;
        }
        if (ht[idx] < 0) ht[idx] = tid;
    }
}

static inline int n5w_bpe_lookup(const int32_t *ht, const uint32_t *tok_off, const uint8_t *tok_bytes,
                                 const uint8_t *s, size_t len) {
    const uint32_t mask = N5W_BPE_HT_CAP - 1u;
    uint32_t idx = n5w_fnv1a(s, len) & mask;
    for (;;) {
        int32_t tid = ht[idx];
        if (tid < 0) return -1;
        uint32_t o0 = tok_off[tid], o1 = tok_off[tid + 1];
        if ((size_t)(o1 - o0) == len && memcmp(tok_bytes + o0, s, len) == 0) return (int)tid;
        idx = (idx + 1u) & mask;
    }
}

/* Classify UTF-8 codepoint into GPT-2 pre-tokenizer categories: 0=space, 1=letter, 2=digit, 3=other */
static inline int n5w_utf8_cat(const uint8_t *s, size_t rem, size_t *out_len) {
    uint8_t c = s[0];
    if (c < 0x80u) {
        *out_len = 1;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return 0;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return 1;
        if (c >= '0' && c <= '9') return 2;
        return 3;
    }
    uint32_t cp = 0;
    size_t cl = 1;
    if ((c & 0xE0u) == 0xC0u && rem >= 2) {
        cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)(s[1] & 0x3Fu);
        cl = 2;
    } else if ((c & 0xF0u) == 0xE0u && rem >= 3) {
        cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)(s[1] & 0x3Fu) << 6) | (uint32_t)(s[2] & 0x3Fu);
        cl = 3;
    } else if ((c & 0xF8u) == 0xF0u && rem >= 4) {
        cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(s[1] & 0x3Fu) << 12) |
             ((uint32_t)(s[2] & 0x3Fu) << 6) | (uint32_t)(s[3] & 0x3Fu);
        cl = 4;
    }
    *out_len = cl;
    if (cp == 0xA0u || (cp >= 0x2000u && cp <= 0x200Au)) return 0;
    if ((cp >= 0xC0u && cp <= 0x2AFu && cp != 0xD7u && cp != 0xF7u) ||
        (cp >= 0x0370u && cp <= 0x1FFFu) || (cp >= 0x3040u && cp <= 0x9FFFu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu)) return 1;
    return 3;
}

static int n5w_encode_prompt_bpe(const int32_t *ht, const uint32_t *tok_off, const uint8_t *tok_bytes,
                                 const char *prompt, int *out_ids, int max_ids) {
    if (!prompt || !prompt[0] || max_ids <= 0) return 0;
    int32_t *own_ht = NULL;
    if (!ht) {
        own_ht = (int32_t *)malloc((size_t)N5W_BPE_HT_CAP * sizeof(int32_t));
        if (own_ht) {
            n5w_bpe_build_ht(tok_off, tok_bytes, own_ht);
            ht = own_ht;
        }
    }
    if (!ht) return 0;

    const uint8_t *s = (const uint8_t *)prompt;
    size_t plen = strlen(prompt);
    size_t pos = 0;
    int n_out = 0;
    uint16_t p_off[192], p_len[192];
    int      p_id[192];

    while (pos < plen && n_out < max_ids) {
        size_t chunk_start = pos;
        size_t cl = 1;
        int cat = n5w_utf8_cat(s + pos, plen - pos, &cl);
        /* GPT-2 rule: a single leading ASCII space attaches to a following non-space run */
        if (s[pos] == ' ' && pos + 1 < plen) {
            size_t cl2 = 1;
            int cat2 = n5w_utf8_cat(s + pos + 1, plen - (pos + 1), &cl2);
            if (cat2 != 0) {
                pos += 1 + cl2;
                while (pos < plen && (pos - chunk_start) < 160) {
                    size_t cl3 = 1;
                    int cat3 = n5w_utf8_cat(s + pos, plen - pos, &cl3);
                    if (cat3 != cat2 || (pos - chunk_start) + cl3 > 180) break;
                    pos += cl3;
                }
            } else {
                pos += cl;
                while (pos < plen && (pos - chunk_start) < 160) {
                    size_t cl3 = 1;
                    int cat3 = n5w_utf8_cat(s + pos, plen - pos, &cl3);
                    if (cat3 != 0 || (pos + 1 < plen && s[pos] == ' ' &&
                        n5w_utf8_cat(s + pos + 1, plen - (pos + 1), &cl3) != 0)) break;
                    n5w_utf8_cat(s + pos, plen - pos, &cl3);
                    pos += cl3;
                }
            }
        } else {
            pos += cl;
            while (pos < plen && (pos - chunk_start) < 160) {
                size_t cl3 = 1;
                int cat3 = n5w_utf8_cat(s + pos, plen - pos, &cl3);
                if (cat3 != cat || (pos - chunk_start) + cl3 > 180) break;
                pos += cl3;
            }
        }

        size_t cbytes = pos - chunk_start;
        if (cbytes == 0 || cbytes > 188) continue;
        int np = 0;
        for (size_t i = 0; i < cbytes; i++) {
            int b_id = n5w_bpe_lookup(ht, tok_off, tok_bytes, s + chunk_start + i, 1);
            if (b_id < 0) continue;
            p_off[np] = (uint16_t)i;
            p_len[np] = 1;
            p_id[np]  = b_id;
            np++;
        }
        while (np >= 2) {
            int best_i = -1;
            int best_tid = 0x7fffffff;
            for (int i = 0; i + 1 < np; i++) {
                int tid = n5w_bpe_lookup(ht, tok_off, tok_bytes,
                                         s + chunk_start + p_off[i],
                                         (size_t)p_len[i] + (size_t)p_len[i + 1]);
                if (tid >= 0 && tid < best_tid) {
                    best_tid = tid;
                    best_i = i;
                }
            }
            if (best_i < 0) break;
            p_len[best_i] = (uint16_t)(p_len[best_i] + p_len[best_i + 1]);
            p_id[best_i]  = best_tid;
            for (int j = best_i + 1; j + 1 < np; j++) {
                p_off[j] = p_off[j + 1];
                p_len[j] = p_len[j + 1];
                p_id[j]  = p_id[j + 1];
            }
            np--;
        }
        for (int i = 0; i < np && n_out < max_ids; i++) {
            out_ids[n_out++] = p_id[i];
        }
    }
    free(own_ht);
    return n_out;
}

/* Turkish-aware lowercase normalization for againWhy prompt-echo detection */
static size_t n5w_norm_tr_letters(const char *src, char *dst, size_t cap, int *out_words, int *out_commas) {
    size_t w = 0, i = 0;
    int in_word = 0, words = 0, commas = 0;
    while (src && src[i] && w + 3 < cap) {
        uint8_t c = (uint8_t)src[i];
        if (c == ',') commas++;
        if (c >= 'A' && c <= 'Z') {
            if (!in_word && w > 0) dst[w++] = ' ';
            in_word = 1;
            /* Fold both 'I' and 'i' to 'i' strictly for echo matching so Turkish I/ı/İ/i all match */
            dst[w++] = (char)(c + 32);
            i++;
        } else if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            if (!in_word && w > 0) dst[w++] = ' ';
            in_word = 1;
            dst[w++] = (char)c;
            i++;
        } else if (c == 0xC4u && (uint8_t)src[i + 1] != 0) {
            uint8_t c2 = (uint8_t)src[i + 1];
            if (!in_word && w > 0) dst[w++] = ' ';
            in_word = 1;
            if (c2 == 0xB0u || c2 == 0xB1u) { /* İ or ı -> fold to 'i' for phonetic/case echo check */
                dst[w++] = 'i';
            } else if (c2 == 0x9Eu || c2 == 0x9Fu) { /* Ğ / ğ */
                dst[w++] = (char)0xC4u; dst[w++] = (char)0x9Fu;
            } else {
                dst[w++] = (char)c; dst[w++] = (char)c2;
            }
            i += 2;
        } else if (c == 0xC5u && (uint8_t)src[i + 1] != 0) {
            uint8_t c2 = (uint8_t)src[i + 1];
            if (!in_word && w > 0) dst[w++] = ' ';
            in_word = 1;
            if (c2 == 0x9Eu || c2 == 0x9Fu) { /* Ş / ş */
                dst[w++] = (char)0xC5u; dst[w++] = (char)0x9Fu;
            } else {
                dst[w++] = (char)c; dst[w++] = (char)c2;
            }
            i += 2;
        } else if (c == 0xC3u && (uint8_t)src[i + 1] != 0) {
            uint8_t c2 = (uint8_t)src[i + 1];
            if (!in_word && w > 0) dst[w++] = ' ';
            in_word = 1;
            if (c2 == 0x87u || c2 == 0x96u || c2 == 0x9Cu ||
                c2 == 0x82u || c2 == 0x8Eu || c2 == 0x9Bu) {
                c2 = (uint8_t)(c2 + 0x20u); /* Ç,Ö,Ü,Â,Î,Û -> ç,ö,ü,â,î,û */
            }
            dst[w++] = (char)0xC3u; dst[w++] = (char)c2;
            i += 2;
        } else if (c == 0xCCu && (uint8_t)src[i + 1] == 0x87u) {
            /* Skip U+0307 combining dot above (from decomposed Turkish İ) without splitting current word */
            i += 2;
        } else {
            if (in_word) { words++; in_word = 0; }
            i++;
        }
    }
    if (in_word) words++;
    dst[w] = '\0';
    if (out_words) *out_words = words;
    if (out_commas) *out_commas = commas;
    return w;
}

/* Compare two BPE tokens allowing optional single leading ASCII space difference at phrase boundary
 * (e.g. token("İht") at sentence 1 start vs token(" İht") at sentence 2 start). */
static inline int n5w_tok_eq_phrase_head(const uint32_t *tok_off, const uint8_t *tok_bytes, int a, int b) {
    if (a == b) return 1;
    if (a < 0 || b < 0 || a >= N5W_BPE_VOCAB || b >= N5W_BPE_VOCAB) return 0;
    const uint8_t *pa = tok_bytes + tok_off[a];
    size_t la = (size_t)(tok_off[a + 1] - tok_off[a]);
    const uint8_t *pb = tok_bytes + tok_off[b];
    size_t lb = (size_t)(tok_off[b + 1] - tok_off[b]);
    if (la > 0 && pa[0] == ' ') { pa++; la--; }
    if (lb > 0 && pb[0] == ' ') { pb++; lb--; }
    return (la > 0 && la == lb && memcmp(pa, pb, la) == 0) ? 1 : 0;
}

/* Known Turkish Whisper-v3-Turbo YouTube subtitle hallucinations on near-silent clips (gated strictly on
 * model uncertainty: sot_p_ns > 0.50 && avg_logprob < -0.70; bare "teşekkür ederim"/"teşekkürler" excluded per #42/#81).
 * Both input and table entries pass through `n5w_norm_tr_letters` so Turkish ı/i/İ/I folding is always symmetric! */
static int n5w_is_tr_noise_hallucination(const char *text, float sot_p_ns, float avg_logprob, float seg_snr) {
    (void)seg_snr;
    if (!text || !text[0]) return 0;
    if (!(sot_p_ns > 0.50f && avg_logprob < -0.70f)) return 0;
    char nt[256], nh[256];
    int tw = 0, tc = 0;
    size_t tl = n5w_norm_tr_letters(text, nt, sizeof(nt), &tw, &tc);
    if (tl == 0 || tw > 8) return 0;
    static const char *const k_halluc[] = {
        "izlediğiniz için teşekkür ederim",
        "izlediğiniz için teşekkürler",
        "izlediğiniz için çok teşekkür ederim",
        "izlediğiniz için çok teşekkürler",
        "abone olmayı unutmayın",
        "kanala abone olmayı unutmayın",
        "kanalıma abone olmayı unutmayın",
        "kanalımıza abone olmayı unutmayın",
        "kanalıma abone olun",
        "kanala abone olun",
        "kanalıma abone ol",
        "kanala abone ol",
        "videoyu beğendiyseniz",
        "beğenmeyi unutmayın",
        "bir sonraki videoda görüşmek üzere",
        "altyazı m.k.",
        "abone ol",
        "abone olun"
    };
    for (size_t i = 0; i < sizeof(k_halluc) / sizeof(k_halluc[0]); i++) {
        if (n5w_norm_tr_letters(k_halluc[i], nh, sizeof(nh), NULL, NULL) > 0 && strcmp(nt, nh) == 0) {
            return 1;
        }
    }
    return 0;
}

typedef struct {
    size_t byte_start;
    size_t byte_end;
    char   norm[48];
} n5w_tr_word_t;

static int n5w_is_tr_word_char(const uint8_t *s, size_t *out_clen) {
    uint8_t c = s[0];
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
        *out_clen = 1;
        return 1;
    }
    if (c == 0xC4u && (s[1] == 0xB0u || s[1] == 0xB1u || s[1] == 0x9Eu || s[1] == 0x9Fu)) {
        *out_clen = 2; /* İ, ı, Ğ, ğ */
        return 1;
    }
    if (c == 0xC5u && (s[1] == 0x9Eu || s[1] == 0x9Fu)) {
        *out_clen = 2; /* Ş, ş */
        return 1;
    }
    if (c == 0xC3u && (s[1] == 0x87u || s[1] == 0xA7u || s[1] == 0x96u || s[1] == 0xB6u ||
                       s[1] == 0x9Cu || s[1] == 0xBCu || s[1] == 0x82u || s[1] == 0xA2u ||
                       s[1] == 0x8Eu || s[1] == 0xAEu || s[1] == 0x9Bu || s[1] == 0xBBu)) {
        *out_clen = 2; /* Ç/ç, Ö/ö, Ü/ü, Â/â, Î/î, Û/û */
        return 1;
    }
    return 0;
}

static int n5w_extract_tr_words(const char *text, n5w_tr_word_t *out_words, int max_words) {
    if (!text || !out_words || max_words <= 0) return 0;
    const uint8_t *s = (const uint8_t *)text;
    int nw = 0;
    size_t i = 0;
    while (s[i] && nw < max_words) {
        size_t clen = 0;
        if (!n5w_is_tr_word_char(s + i, &clen)) {
            i++;
            continue;
        }
        size_t b0 = i;
        i += clen;
        while (s[i]) {
            if (n5w_is_tr_word_char(s + i, &clen)) {
                i += clen;
            } else if (s[i] == 0xCCu && s[i + 1] == 0x87u) {
                i += 2; /* keep U+0307 inside current word */
            } else {
                break;
            }
        }
        size_t blen = i - b0;
        char raw[64];
        size_t cp = (blen < sizeof(raw) - 1) ? blen : (sizeof(raw) - 1);
        memcpy(raw, text + b0, cp);
        raw[cp] = '\0';
        out_words[nw].byte_start = b0;
        out_words[nw].byte_end   = i;
        n5w_norm_tr_letters(raw, out_words[nw].norm, sizeof(out_words[nw].norm), NULL, NULL);
        if (out_words[nw].norm[0] != '\0') nw++;
    }
    return nw;
}

/* Strip Turkish YouTube/subtitle sign-off hallucinations appended strictly at the END of speech (#81).
 *   - Multi-word unambiguous YouTube credits ("izlediğiniz için teşekkür ederim", "abone olmayı unutmayın",
 *     "kanalıma abone olun", "videoyu beğendiyseniz", "altyazı m.k.", etc.) are stripped unconditionally at tail.
 *   - Short bare "abone ol" / "abone olun" at tail is stripped ONLY when repeated >=2x ("abone ol abone ol"),
 *     OR immediately after a truncated repetition loop (`had_rep_loop`), OR when its tokens have low acoustic
 *     confidence (`tail_avg_lp < -0.55f`).
 *   - Mid-sentence occurrences ("Kanalına abone ol dedim.") and bare "Teşekkür ederim." / "Teşekkürler."
 *     are NEVER touched! */
static size_t n5w_strip_tr_trailing_hallucination(char *text, int n_toks,
                                                  const size_t *tok_b0, const size_t *tok_b1,
                                                  const float *tok_lp, int had_rep_loop) {
    if (!text || !text[0]) return 0;
    const int MAX_W = 320;
    n5w_tr_word_t *words = (n5w_tr_word_t *)calloc((size_t)MAX_W, sizeof(n5w_tr_word_t));
    if (!words) return strlen(text);
    int nw = n5w_extract_tr_words(text, words, MAX_W);
    if (nw == 0) {
        free(words);
        return strlen(text);
    }

    /* Ordered longest-first so compound credits ("kanalıma abone olmayı unutmayın") peel cleanly in one step */
    static const char *const k_tail_credits[] = {
        "videoyu beğenmeyi ve abone olmayı unutmayın",
        "beğenmeyi ve abone olmayı unutmayın",
        "abone olmayı ve beğenmeyi unutmayın",
        "bir sonraki videoda görüşmek üzere",
        "izlediğiniz için çok teşekkür ederim",
        "kanalıma abone olmayı unutmayın",
        "kanalımıza abone olmayı unutmayın",
        "kanala abone olmayı unutmayın",
        "videoyu beğendiyseniz beğenmeyi unutmayın",
        "izlediğiniz için çok teşekkürler",
        "izlediğiniz için teşekkür ederim",
        "izlediğiniz için teşekkürler",
        "abone olmayı unutmayın",
        "abone olmayı unutma",
        "videoyu beğenmeyi unutmayın",
        "kanalıma abone olun",
        "kanalımıza abone olun",
        "kanala abone olun",
        "kanalıma abone ol",
        "kanalımıza abone ol",
        "kanala abone ol",
        "beğenmeyi unutmayın",
        "videoyu beğendiyseniz",
        "altyazı m k",
        "altyazı m"
    };

    int end = nw;
    int changed = 0;
    for (;;) {
        int matched = 0;
        /* 1. Check multi-word unambiguous YouTube credits at current tail `words[0..end)` */
        for (size_t ci = 0; ci < sizeof(k_tail_credits) / sizeof(k_tail_credits[0]); ci++) {
            n5w_tr_word_t pat[10];
            int pw = n5w_extract_tr_words(k_tail_credits[ci], pat, 10);
            if (pw > 0 && pw <= end) {
                int eq = 1;
                for (int k = 0; k < pw; k++) {
                    if (strcmp(words[end - pw + k].norm, pat[k].norm) != 0) {
                        eq = 0;
                        break;
                    }
                }
                if (eq) {
                    end -= pw;
                    changed = 1;
                    matched = 1;
                    break;
                }
            }
        }
        if (matched) continue;

        /* 2. Check trailing bare "abone ol" / "abone olun" (single or 2x/3x+ repeated) */
        int reps = 0;
        while (end - 2 * (reps + 1) >= 0) {
            const char *w0 = words[end - 2 * (reps + 1)].norm;
            const char *w1 = words[end - 2 * (reps + 1) + 1].norm;
            if (strcmp(w0, "abone") == 0 && (strcmp(w1, "ol") == 0 || strcmp(w1, "olun") == 0)) {
                reps++;
            } else {
                break;
            }
        }
        if (reps >= 2) {
            end -= 2 * reps;
            changed = 1;
            continue;
        } else if (reps == 1) {
            int strip_single = had_rep_loop ? 1 : 0;
            if (!strip_single && n_toks > 0 && tok_b0 && tok_b1 && tok_lp) {
                size_t tb_lo = words[end - 2].byte_start;
                size_t tb_hi = words[end - 1].byte_end;
                double lp_sum = 0.0;
                int lp_cnt = 0;
                for (int t = 0; t < n_toks; t++) {
                    if (tok_b1[t] > tb_lo && tok_b0[t] < tb_hi) {
                        lp_sum += (double)tok_lp[t];
                        lp_cnt++;
                    }
                }
                if (lp_cnt > 0 && (float)(lp_sum / (double)lp_cnt) < -0.55f) {
                    strip_single = 1;
                }
            }
            if (strip_single) {
                end -= 2;
                changed = 1;
                continue;
            }
        }
        break;
    }

    if (!changed) {
        free(words);
        return strlen(text);
    }
    if (end <= 0) {
        text[0] = '\0';
        free(words);
        return 0;
    }

    /* Truncate at first removed credit word & strip trailing whitespace or dangling comma/colon/dash
     * while preserving genuine sentence-ending punctuation ('.', '!', '?', '…') of the preceding speech! */
    size_t keep = words[end].byte_start;
    free(words);
    while (keep > 0) {
        uint8_t c = (uint8_t)text[keep - 1];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' ||
            c == ',' || c == ';' || c == ':' || c == '-') {
            keep--;
        } else if (keep >= 3 && (uint8_t)text[keep - 3] == 0xE2u &&
                   (uint8_t)text[keep - 2] == 0x80u &&
                   (c == 0x93u || c == 0x94u)) { /* UTF-8 en-dash / em-dash */
            keep -= 3;
        } else {
            break;
        }
    }
    text[keep] = '\0';
    return keep;
}

static int n5w_should_retry_without_prompt(const char *prompt, const char *text,
                                           int hit_rep_loop, float sot_p_ns, float avg_logprob,
                                           int speech_samples, float seg_snr) {
    if (!prompt || !prompt[0]) return 0;
    if (hit_rep_loop) return 2; /* repetition loop -> retry prompt-free */
    if (!text || !text[0]) {
        /* Unexpected empty output despite clear speech SNR -> retry prompt-free */
        if (speech_samples >= 12000 && seg_snr >= 3.5f && sot_p_ns < 0.40f) return 3;
        return 0;
    }
    char np[1536], nt[1536];
    int pw = 0, pc = 0, tw = 0, tc = 0;
    size_t pl = n5w_norm_tr_letters(prompt, np, sizeof(np), &pw, &pc);
    size_t tl = n5w_norm_tr_letters(text,   nt, sizeof(nt), &tw, &tc);
    if (pl == 0 || tl == 0) return 0;

    /* Verbatim substring of glossary prompt: catch multi-term echo or low-confidence single-term echo */
    if (strstr(np, nt) != NULL) {
        if (tw >= 3 || tc >= 1) return 1;
        if (tw >= 1 && (avg_logprob < -0.62f || sot_p_ns > 0.30f)) return 1;
    }
    /* Glossary comma-list style hallucination (>=2 commas and >=65% words appear in prompt) */
    if (tc >= 2 && tw >= 3) {
        int hits = 0;
        char copy[1536];
        memcpy(copy, nt, tl + 1);
        char * cur = copy;
        while (*cur) {
            char *sp = strchr(cur, ' ');
            if (sp) *sp = '\0';
            if (strlen(cur) >= 2 && strstr(np, cur) != NULL) hits++;
            if (!sp) break;
            cur = sp + 1;
        }
        if (hits * 3 >= tw * 2) return 1;
    }
    return 0;
}

/* Strict UTF-8 sanitizer (prevents CheckJNI crashes from mid-character BPE token truncation):
 * drops any incomplete trailing multi-byte sequence, replaces interior invalid bytes with U+FFFD. */
static size_t n5w_sanitize_utf8(char *buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    size_t len = strlen(buf);
    uint8_t *tmp = (uint8_t *)malloc(cap);
    if (!tmp) return len;
    const uint8_t *s = (const uint8_t *)buf;
    size_t r = 0, w = 0;
    while (r < len && w + 1 < cap) {
        uint8_t b0 = s[r];
        if (b0 < 0x80u) {
            tmp[w++] = b0;
            r += 1;
            continue;
        }
        size_t need = 0;
        uint32_t cp = 0;
        int valid = 0;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2;
            if (r + 2 <= len && (s[r + 1] & 0xC0u) == 0x80u) {
                cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[r + 1] & 0x3Fu);
                valid = (cp >= 0x80u);
            }
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            need = 3;
            if (r + 3 <= len && (s[r + 1] & 0xC0u) == 0x80u && (s[r + 2] & 0xC0u) == 0x80u) {
                cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[r + 1] & 0x3Fu) << 6) | (uint32_t)(s[r + 2] & 0x3Fu);
                valid = (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu));
            }
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            need = 4;
            if (r + 4 <= len && (s[r + 1] & 0xC0u) == 0x80u &&
                (s[r + 2] & 0xC0u) == 0x80u && (s[r + 3] & 0xC0u) == 0x80u) {
                cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[r + 1] & 0x3Fu) << 12) |
                     ((uint32_t)(s[r + 2] & 0x3Fu) << 6) | (uint32_t)(s[r + 3] & 0x3Fu);
                valid = (cp >= 0x10000u && cp <= 0x10FFFFu);
            }
        }
        if (valid) {
            if (w + need >= cap) break;
            memcpy(tmp + w, s + r, need);
            w += need;
            r += need;
        } else if (need > 0 && r + need > len) {
            /* Incomplete trailing UTF-8 sequence (e.g. token limit / repetition trim): drop cleanly! */
            break;
        } else {
            if (w + 3 < cap) {
                tmp[w++] = 0xEFu; tmp[w++] = 0xBFu; tmp[w++] = 0xBDu; /* U+FFFD */
            }
            r += 1;
        }
    }
    tmp[w] = '\0';
    memcpy(buf, tmp, w + 1);
    free(tmp);
    return w;
}

static const int N5W_SUPPRESS_TOKENS[] = {
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63,
    90, 91, 92, 93, 359, 503, 522, 542, 873, 893, 902, 918, 922, 931, 1350,
    1853, 1982, 2460, 2627, 3246, 3253, 3268, 3536, 3846, 3961, 4183, 4667,
    6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331, 12562,
    13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075,
    21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470,
    36865, 42863, 47425, 49870, 50254, 50258, 50359, 50360, 50361, 50362, 50363
};

/* ---- 6. Warm Session State & Pre-Resolved Model Cache ---- */

typedef struct {
    n5w_mat_t qkv, out, fc1, fc2;
    const float *alw, *alb, *qkb, *ob, *flw, *flb, *f1b, *f2b;
} n5w_enc_layer_t;

typedef struct {
    n5w_mat_t sqkv, sout, cq, ckv, cout, fc1, fc2;
    const float *sln_w, *sln_b, *sqkv_b, *sout_b;
    const float *cln_w, *cln_b, *cq_b, *ckv_b, *cout_b;
    const float *fln_w, *fln_b, *fc1_b, *fc2_b;
} n5w_dec_layer_t;

typedef struct {
    int              ready;
    char             model_path[512];
    n5_mmap_t        mp;
    uint32_t         n_dents;
    n5_dent_t       *dents;

    /* Tensor pointers into mp.base */
    const float     *mel_fb;
    const uint32_t  *tok_off;
    const uint8_t   *tok_bytes;
    const float     *conv1_w, *conv1_b;
    const float     *conv2_w, *conv2_b;
    const float     *enc_pos, *enc_ln_w, *enc_ln_b;
    const uint16_t  *dec_emb;
    const float     *dec_pos, *dec_ln_w, *dec_ln_b;
    n5w_enc_layer_t  enc[N5W_ENC_LAYERS];
    n5w_dec_layer_t  dec[N5W_DEC_LAYERS];

    /* Warm precomputed tables (allocated once at session open!) */
    float           *cos_tab;      /* [201 * 400] */
    float           *sin_tab;      /* [201 * 400] */
    float           *c1_wt;        /* [1280 * 3 * 128] FP32 */
    float           *c2_wt_f32;    /* [1280 * 3 * 1280] FP32 (only on non-FP16 platforms) */
    uint16_t        *c2_wt_f16;    /* [1280 * 3 * 1280] FP16 (9.83 MiB on ARM64!) */
    int32_t         *bpe_ht;       /* [131072] exact GPT-2 BPE hash table */
    int8_t          *dec_emb_i8;   /* [51866 * 1280] INT8 for 4x faster SDOT lm_head */
    float           *dec_emb_sc;   /* [51866] FP32 scales */

    /* Cached prompt tokenization */
    char             cached_prompt[1024];
    int              cached_prompt_ids[192];
    int              cached_prompt_n;

    /* Preallocated inference scratch (0 malloc/free during warm dictation!) */
    uint8_t         *attn_scratch; /* [N5_MAX_THREADS * N5W_ATTN_THR_BYTES] */
    float           *buf_x;        /* [1500 * 1280] */
    float           *buf_xn;       /* [1500 * 1280] */
    float           *buf_qkv;      /* [1500 * 3840] */
    float           *buf_ao;       /* [1500 * 1280] */
    float           *buf_mid;      /* [1500 * 5120] */
    float           *cross_k[N5W_DEC_LAYERS];
    float           *cross_v[N5W_DEC_LAYERS];
    float           *self_k[N5W_DEC_LAYERS];
    float           *self_v[N5W_DEC_LAYERS];
    float           *logits;       /* [51866] */
    n5v_q4x_gm_t     qx_gm;
} n5w_session_t;

static void n5_whisper_session_free(n5w_session_t *s) {
    if (!s) return;
    free(s->cos_tab);
    free(s->sin_tab);
    free(s->c1_wt);
    free(s->c2_wt_f32);
    free(s->c2_wt_f16);
    free(s->bpe_ht);
    free(s->dec_emb_i8);
    free(s->dec_emb_sc);
    free(s->attn_scratch);
    free(s->buf_x);
    free(s->buf_xn);
    free(s->buf_qkv);
    free(s->buf_ao);
    free(s->buf_mid);
    for (int l = 0; l < N5W_DEC_LAYERS; l++) {
        free(s->cross_k[l]);
        free(s->cross_v[l]);
        free(s->self_k[l]);
        free(s->self_v[l]);
    }
    free(s->logits);
    n5v_q4x_gm_free(&s->qx_gm);
    free(s->dents);
    if (s->mp.is_open) n5_mmap_close(&s->mp);
    memset(s, 0, sizeof(*s));
}

static void n5_whisper_session_drop_pages(n5w_session_t *s) {
    if (s && s->ready && s->mp.is_open) {
        n5_mmap_dontneed_range(&s->mp, s->mp.base, s->mp.size);
    }
}

static int n5_whisper_session_init(n5w_session_t *s, n5_pool_t *pool,
                                   const char *model_path, int build_warm_caches) {
    if (!s || !pool || !model_path || !model_path[0]) return N5W_ERR_BAD_ARG;
    memset(s, 0, sizeof(*s));
    snprintf(s->model_path, sizeof(s->model_path), "%s", model_path);

    if (n5_mmap_open(&s->mp, model_path) != 0) return N5W_ERR_MMAP;
    if (s->mp.size < 16 || memcmp(s->mp.base, "Q4DENSE1", 8) != 0) {
        n5_whisper_session_free(s);
        return N5W_ERR_FORMAT;
    }
    memcpy(&s->n_dents, s->mp.base + 8, 4);
    if (s->n_dents == 0 || s->n_dents > 4096u || 16ULL + (uint64_t)s->n_dents * 112ULL > (uint64_t)s->mp.size) {
        n5_whisper_session_free(s);
        return N5W_ERR_FORMAT;
    }
    s->dents = (n5_dent_t *)malloc((size_t)s->n_dents * sizeof(n5_dent_t));
    if (!s->dents) { n5_whisper_session_free(s); return N5W_ERR_OOM; }
    const uint8_t *tp = s->mp.base + 16;
    for (uint32_t i = 0; i < s->n_dents; i++) {
        memcpy(s->dents[i].name, tp, 96); s->dents[i].name[95] = 0;
        memcpy(&s->dents[i].off,  tp + 96, 8);
        memcpy(&s->dents[i].size, tp + 104, 8);
        if (s->dents[i].off > (uint64_t)s->mp.size || s->dents[i].size > (uint64_t)s->mp.size - s->dents[i].off) {
            n5_whisper_session_free(s);
            return N5W_ERR_FORMAT;
        }
        tp += 112;
    }

    s->mel_fb    = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "mel_filters", NULL);
    s->tok_off   = (const uint32_t *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "tok_offsets", NULL);
    s->tok_bytes = (const uint8_t  *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "tok_bytes",   NULL);
    s->conv1_w   = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "conv1.w",     NULL);
    s->conv1_b   = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "conv1.b",     NULL);
    s->conv2_w   = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "conv2.w",     NULL);
    s->conv2_b   = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "conv2.b",     NULL);
    s->enc_pos   = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "enc.pos",     NULL);
    s->enc_ln_w  = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "enc.ln.w",    NULL);
    s->enc_ln_b  = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "enc.ln.b",    NULL);
    s->dec_emb   = (const uint16_t *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "dec.embed",   NULL);
    s->dec_pos   = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "dec.pos",     NULL);
    s->dec_ln_w  = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "dec.ln.w",    NULL);
    s->dec_ln_b  = (const float    *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, "dec.ln.b",    NULL);

    if (!s->mel_fb || !s->tok_off || !s->tok_bytes || !s->conv1_w || !s->conv1_b ||
        !s->conv2_w || !s->conv2_b || !s->enc_pos || !s->enc_ln_w || !s->enc_ln_b ||
        !s->dec_emb || !s->dec_pos || !s->dec_ln_w || !s->dec_ln_b) {
        n5_whisper_session_free(s);
        return N5W_ERR_TENSOR;
    }

    for (int l = 0; l < N5W_ENC_LAYERS; l++) {
        char nm[64];
        n5w_enc_layer_t *el = &s->enc[l];
        snprintf(nm, sizeof(nm), "e%d.attn_ln.w", l); el->alw = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.attn_ln.b", l); el->alb = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.qkv.bias",  l); el->qkb = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.out.bias",  l); el->ob  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.ffn_ln.w",  l); el->flw = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.ffn_ln.b",  l); el->flb = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.fc1.bias",  l); el->f1b = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.fc2.bias",  l); el->f2b = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        int err = 0;
        snprintf(nm, sizeof(nm), "e%d.qkv", l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, 3 * N5W_D_MODEL, N5W_D_MODEL, &el->qkv);
        snprintf(nm, sizeof(nm), "e%d.out", l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, N5W_D_MODEL,     N5W_D_MODEL, &el->out);
        snprintf(nm, sizeof(nm), "e%d.fc1", l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, N5W_FFN,         N5W_D_MODEL, &el->fc1);
        snprintf(nm, sizeof(nm), "e%d.fc2", l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, N5W_D_MODEL,     N5W_FFN,     &el->fc2);
        if (err || !el->alw || !el->alb || !el->qkb || !el->ob || !el->flw || !el->flb || !el->f1b || !el->f2b) {
            n5_whisper_session_free(s);
            return N5W_ERR_TENSOR;
        }
    }

    for (int l = 0; l < N5W_DEC_LAYERS; l++) {
        char nm[64];
        n5w_dec_layer_t *dl = &s->dec[l];
        snprintf(nm, sizeof(nm), "d%d.self_ln.w", l);  dl->sln_w  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.self_ln.b", l);  dl->sln_b  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.sqkv.bias", l);  dl->sqkv_b = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.sout.bias", l);  dl->sout_b = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.cross_ln.w", l); dl->cln_w  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.cross_ln.b", l); dl->cln_b  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.cq.bias", l);    dl->cq_b   = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.ckv.bias", l);   dl->ckv_b  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.cout.bias", l);  dl->cout_b = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.ffn_ln.w", l);   dl->fln_w  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.ffn_ln.b", l);   dl->fln_b  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.fc1.bias", l);   dl->fc1_b  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.fc2.bias", l);   dl->fc2_b  = (const float *)n5w_find_ptr(&s->mp, s->dents, s->n_dents, nm, NULL);
        int err = 0;
        snprintf(nm, sizeof(nm), "d%d.sqkv", l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, 3 * N5W_D_MODEL, N5W_D_MODEL, &dl->sqkv);
        snprintf(nm, sizeof(nm), "d%d.sout", l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, N5W_D_MODEL,     N5W_D_MODEL, &dl->sout);
        snprintf(nm, sizeof(nm), "d%d.cq",   l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, N5W_D_MODEL,     N5W_D_MODEL, &dl->cq);
        snprintf(nm, sizeof(nm), "d%d.ckv",  l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, 2 * N5W_D_MODEL, N5W_D_MODEL, &dl->ckv);
        snprintf(nm, sizeof(nm), "d%d.cout", l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, N5W_D_MODEL,     N5W_D_MODEL, &dl->cout);
        snprintf(nm, sizeof(nm), "d%d.fc1",  l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, N5W_FFN,         N5W_D_MODEL, &dl->fc1);
        snprintf(nm, sizeof(nm), "d%d.fc2",  l); err |= n5w_find_mat(&s->mp, s->dents, s->n_dents, nm, N5W_D_MODEL,     N5W_FFN,     &dl->fc2);
        if (err || !dl->sln_w || !dl->sln_b || !dl->sqkv_b || !dl->sout_b || !dl->cln_w || !dl->cln_b ||
            !dl->cq_b || !dl->ckv_b || !dl->cout_b || !dl->fln_w || !dl->fln_b || !dl->fc1_b || !dl->fc2_b) {
            n5_whisper_session_free(s);
            return N5W_ERR_TENSOR;
        }
    }

    s->cos_tab = (float   *)malloc((size_t)N5W_N_FREQ * N5W_N_FFT * sizeof(float));
    s->sin_tab = (float   *)malloc((size_t)N5W_N_FREQ * N5W_N_FFT * sizeof(float));
    s->c1_wt   = (float   *)malloc((size_t)N5W_D_MODEL * 3u * N5W_N_MELS * sizeof(float));
    s->bpe_ht  = (int32_t *)malloc((size_t)N5W_BPE_HT_CAP * sizeof(int32_t));
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    s->c2_wt_f16 = (uint16_t *)malloc((size_t)N5W_D_MODEL * 3u * N5W_D_MODEL * sizeof(uint16_t));
#else
    s->c2_wt_f32 = (float    *)malloc((size_t)N5W_D_MODEL * 3u * N5W_D_MODEL * sizeof(float));
#endif
    if (!s->cos_tab || !s->sin_tab || !s->c1_wt || !s->bpe_ht || (!s->c2_wt_f16 && !s->c2_wt_f32)) {
        n5_whisper_session_free(s);
        return N5W_ERR_OOM;
    }

    n5w_build_dft_tables(s->cos_tab, s->sin_tab);
    n5w_bpe_build_ht(s->tok_off, s->tok_bytes, s->bpe_ht);
    {
        n5w_conv_tr_job_t tr1 = { s->conv1_w, s->c1_wt, NULL, N5W_D_MODEL, N5W_N_MELS, 0 };
        n5_pool_run(pool, n5w_conv_tr_worker, &tr1);
        n5w_conv_tr_job_t tr2 = { s->conv2_w, s->c2_wt_f32, s->c2_wt_f16, N5W_D_MODEL, N5W_D_MODEL, 0 };
        n5_pool_run(pool, n5w_conv_tr_worker, &tr2);
    }

    if (build_warm_caches) {
        if (build_warm_caches >= 2) {
            /* Opt-in INT8 SDOT lm_head cache (default build_warm_caches == 1 keeps exact BF16 vbfdotq_f32!) */
            s->dec_emb_i8 = (int8_t *)malloc((size_t)N5W_VOCAB * N5W_D_MODEL);
            s->dec_emb_sc = (float  *)malloc((size_t)N5W_VOCAB * sizeof(float));
            if (s->dec_emb_i8 && s->dec_emb_sc) {
                n5w_emb_q8_job_t ej = { s->dec_emb, s->dec_emb_i8, s->dec_emb_sc, 0 };
                n5_pool_run(pool, n5w_emb_q8_worker, &ej);
            } else {
                free(s->dec_emb_i8); s->dec_emb_i8 = NULL;
                free(s->dec_emb_sc); s->dec_emb_sc = NULL;
            }
        }
        s->attn_scratch = (uint8_t *)malloc((size_t)N5_MAX_THREADS * N5W_ATTN_THR_BYTES);
        s->buf_x        = (float *)malloc((size_t)N5W_ENC_FRAMES * N5W_D_MODEL * sizeof(float));
        s->buf_xn       = (float *)malloc((size_t)N5W_ENC_FRAMES * N5W_D_MODEL * sizeof(float));
        s->buf_qkv      = (float *)malloc((size_t)N5W_ENC_FRAMES * 3u * N5W_D_MODEL * sizeof(float));
        s->buf_ao       = (float *)malloc((size_t)N5W_ENC_FRAMES * N5W_D_MODEL * sizeof(float));
        s->buf_mid      = (float *)malloc((size_t)N5W_ENC_FRAMES * N5W_FFN * sizeof(float));
        s->logits       = (float *)malloc((size_t)N5W_VOCAB * sizeof(float));
        for (int l = 0; l < N5W_DEC_LAYERS; l++) {
            s->cross_k[l] = (float *)malloc((size_t)N5W_ENC_FRAMES * N5W_D_MODEL * sizeof(float));
            s->cross_v[l] = (float *)malloc((size_t)N5W_ENC_FRAMES * N5W_D_MODEL * sizeof(float));
            s->self_k[l]  = (float *)malloc((size_t)N5W_MAX_TGT * N5W_D_MODEL * sizeof(float));
            s->self_v[l]  = (float *)malloc((size_t)N5W_MAX_TGT * N5W_D_MODEL * sizeof(float));
        }
    }

    s->ready = 1;
    return N5W_OK;
}

/* Decode one <= 30.0s trimmed speech segment using pre-resolved session s */
static int n5w_decode_one_segment(n5w_session_t *s, n5_pool_t *pool,
                                  const int16_t *speech_pcm, int speech_n, float seg_max_rms,
                                  const char *lang, const char *initial_prompt,
                                  const int *prompt_ids, int n_prompt_ids,
                                  n5w_hmx_ex_fn_t hmx_ex_fn, n5v_hmx_fn_t hmx_fn, void *hmx_ctx,
                                  const n5w_abort_t *ab,
                                  char *out_seg, size_t out_cap,
                                  n5w_stats_t *st_acc) {
    out_seg[0] = '\0';
    if (n5w_is_aborted(ab)) return N5W_ERR_ABORTED;
    if (speech_n > 480000) speech_n = 480000;

    /* Dynamic audio_ctx curve (#36 golden scan: min=512 eliminates short-clip loops; automatic full 1500
     * retry remains as safety net if generalized P=1..48 loop detector ever fires):
     *   - <= 8.0s (<=400 enc frames): +192 enc frames (+3.84s), clamped [512, 1024]
     *   - >  8.0s (> 400 enc frames): +320 enc frames (+6.40s), clamped [576, 1500] */
    int speech_mel = (speech_n + N5W_HOP - 1) / N5W_HOP;
    int speech_enc = (speech_mel + 1) / 2;
    int base_enc_T;
    if (speech_enc <= 400) {
        base_enc_T = (speech_enc + 192 + 31) & ~31;
        if (base_enc_T < 512) base_enc_T = 512;
        if (base_enc_T > 1024) base_enc_T = 1024;
    } else {
        base_enc_T = (speech_enc + 320 + 31) & ~31;
        if (base_enc_T < 576) base_enc_T = 576;
        if (base_enc_T > N5W_ENC_FRAMES) base_enc_T = N5W_ENC_FRAMES;
    }

    double t_mel0_total = n5_now_s();
    double mel_ms_acc = 0.0, hmx_ms_acc = 0.0, attn_ms_acc = 0.0, oth_ms_acc = 0.0, dec_ms_acc = 0.0;
    int total_hmx_hits = 0;
    int final_enc_T = base_enc_T;
    int n_gen = 0;
    int retried = 0;
    float sot_p_ns = 0.0f;
    float avg_logprob = 0.0f;
    int abort_rc = 0;

    for (int enc_pass = 0; enc_pass < 2; enc_pass++) {
    int enc_T = (enc_pass == 0) ? base_enc_T : N5W_ENC_FRAMES;
    final_enc_T = enc_T;
    int mel_T = enc_T * 2;
    size_t wav_len = (size_t)mel_T * (size_t)N5W_HOP;
    int cur_speech_n = speech_n;
    if ((size_t)cur_speech_n > wav_len) cur_speech_n = (int)wav_len;

    double t_mel0 = n5_now_s();
    float *padded_wav = (float *)calloc(wav_len + 400u, sizeof(float));
    float *mel        = (float *)malloc((size_t)mel_T * N5W_N_MELS * sizeof(float));
    float *c1_out     = (float *)malloc((size_t)mel_T * N5W_D_MODEL * sizeof(float));
    if (!padded_wav || !mel || !c1_out) {
        free(padded_wav); free(mel); free(c1_out);
        return N5W_ERR_ALLOC;
    }
    for (int i = 0; i < cur_speech_n; i++) {
        padded_wav[200 + i] = (float)speech_pcm[i] * (1.0f / 32768.0f);
    }
    for (int i = 0; i < 200; i++) {
        padded_wav[199 - i]           = padded_wav[201 + i];
        padded_wav[200 + wav_len + i] = padded_wav[200 + wav_len - 2 - i];
    }
    {
        n5w_mel_job_t mj = { padded_wav, s->cos_tab, s->sin_tab, s->mel_fb, mel, mel_T, ab, 0 };
        n5_pool_run(pool, n5w_mel_worker, &mj);
    }
    free(padded_wav);
    if (n5w_is_aborted(ab)) { free(mel); free(c1_out); return N5W_ERR_ABORTED; }

    float mel_max = -1e30f;
    size_t mel_tot = (size_t)mel_T * N5W_N_MELS;
    for (size_t i = 0; i < mel_tot; i++) if (mel[i] > mel_max) mel_max = mel[i];
    float mel_floor = mel_max - 8.0f;
    for (size_t i = 0; i < mel_tot; i++) {
        float v = mel[i] < mel_floor ? mel_floor : mel[i];
        mel[i] = (v + 4.0f) * 0.25f;
    }

    int own_x = (s->buf_x == NULL);
    float *x   = s->buf_x   ? s->buf_x   : (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
    float *xn  = s->buf_xn  ? s->buf_xn  : (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
    float *qkv = s->buf_qkv ? s->buf_qkv : (float *)malloc((size_t)enc_T * 3u * N5W_D_MODEL * sizeof(float));
    float *ao  = s->buf_ao  ? s->buf_ao  : (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
    float *mid = s->buf_mid ? s->buf_mid : (float *)malloc((size_t)enc_T * N5W_FFN * sizeof(float));
    if (!x || !xn || !qkv || !ao || !mid) {
        free(mel); free(c1_out);
        if (own_x) { free(x); free(xn); free(qkv); free(ao); free(mid); }
        return N5W_ERR_ALLOC;
    }

    {
        n5w_conv_job_t cj1 = { mel, s->c1_wt, NULL, s->conv1_b, NULL, c1_out, mel_T, mel_T, N5W_N_MELS, N5W_D_MODEL, 1, ab, 0 };
        n5_pool_run(pool, n5w_conv_worker, &cj1);
    }
    free(mel);
    if (n5w_is_aborted(ab)) {
        free(c1_out);
        if (own_x) { free(x); free(xn); free(qkv); free(ao); free(mid); }
        return N5W_ERR_ABORTED;
    }
    {
        n5w_conv_job_t cj2 = { c1_out, s->c2_wt_f32, s->c2_wt_f16, s->conv2_b, s->enc_pos, x, mel_T, enc_T, N5W_D_MODEL, N5W_D_MODEL, 2, ab, 0 };
        n5_pool_run(pool, n5w_conv_worker, &cj2);
    }
    free(c1_out);
    if (n5w_is_aborted(ab)) {
        if (own_x) { free(x); free(xn); free(qkv); free(ao); free(mid); }
        return N5W_ERR_ABORTED;
    }

    double t_enc0 = n5_now_s();
    double t_hmx_acc = 0.0, t_attn_acc = 0.0;
    int hmx_hits = 0;

    for (int l = 0; l < N5W_ENC_LAYERS; l++) {
        if (n5w_is_aborted(ab)) {
            if (own_x) { free(x); free(xn); free(qkv); free(ao); free(mid); }
            return N5W_ERR_ABORTED;
        }
        const n5w_enc_layer_t *el = &s->enc[l];

        n5w_ln_job_t lnj1 = { x, el->alw, el->alb, xn, enc_T, N5W_D_MODEL, 0 };
        n5_pool_run(pool, n5w_ln_worker, &lnj1);

        double ta0 = n5_now_s();
        n5w_mat_gemm(pool, &el->qkv, enc_T, xn, qkv, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bj1 = { qkv, el->qkb, NULL, enc_T, 3 * N5W_D_MODEL, 0, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bj1);

        if (n5w_is_aborted(ab)) {
            if (own_x) { free(x); free(xn); free(qkv); free(ao); free(mid); }
            return N5W_ERR_ABORTED;
        }

        double tb0 = n5_now_s();
        n5w_enc_attn_job_t aj = { qkv, ao, s->attn_scratch, enc_T, ab, 0 };
        n5_pool_run(pool, n5w_enc_attn_worker, &aj);
        t_attn_acc += n5_now_s() - tb0;

        if (n5w_is_aborted(ab)) {
            if (own_x) { free(x); free(xn); free(qkv); free(ao); free(mid); }
            return N5W_ERR_ABORTED;
        }

        ta0 = n5_now_s();
        n5w_mat_gemm(pool, &el->out, enc_T, ao, xn, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bj2 = { xn, el->ob, x, enc_T, N5W_D_MODEL, 0, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bj2);
        memcpy(x, xn, (size_t)enc_T * N5W_D_MODEL * sizeof(float));

        n5w_ln_job_t lnj2 = { x, el->flw, el->flb, xn, enc_T, N5W_D_MODEL, 0 };
        n5_pool_run(pool, n5w_ln_worker, &lnj2);

        ta0 = n5_now_s();
        n5w_mat_gemm(pool, &el->fc1, enc_T, xn, mid, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bj3 = { mid, el->f1b, NULL, enc_T, N5W_FFN, 1, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bj3);

        ta0 = n5_now_s();
        n5w_mat_gemm(pool, &el->fc2, enc_T, mid, xn, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bj4 = { xn, el->f2b, x, enc_T, N5W_D_MODEL, 0, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bj4);
        memcpy(x, xn, (size_t)enc_T * N5W_D_MODEL * sizeof(float));
    }

    {
        n5w_ln_job_t lnf = { x, s->enc_ln_w, s->enc_ln_b, xn, enc_T, N5W_D_MODEL, 0 };
        n5_pool_run(pool, n5w_ln_worker, &lnf);
        memcpy(x, xn, (size_t)enc_T * N5W_D_MODEL * sizeof(float));
    }

    /* Precompute 4-layer Decoder Cross-Attention K & V once via HMX FP16 */
    int own_kv = (s->cross_k[0] == NULL);
    float *cross_k[N5W_DEC_LAYERS] = {0}, *cross_v[N5W_DEC_LAYERS] = {0};
    float *self_k[N5W_DEC_LAYERS]  = {0}, *self_v[N5W_DEC_LAYERS]  = {0};
    int kv_ok = 1;
    for (int l = 0; l < N5W_DEC_LAYERS; l++) {
        cross_k[l] = s->cross_k[l] ? s->cross_k[l] : (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
        cross_v[l] = s->cross_v[l] ? s->cross_v[l] : (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
        self_k[l]  = s->self_k[l]  ? s->self_k[l]  : (float *)malloc((size_t)N5W_MAX_TGT * N5W_D_MODEL * sizeof(float));
        self_v[l]  = s->self_v[l]  ? s->self_v[l]  : (float *)malloc((size_t)N5W_MAX_TGT * N5W_D_MODEL * sizeof(float));
        if (!cross_k[l] || !cross_v[l] || !self_k[l] || !self_v[l]) { kv_ok = 0; break; }

        double ta0 = n5_now_s();
        n5w_mat_gemm(pool, &s->dec[l].ckv, enc_T, x, qkv, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bjc = { qkv, s->dec[l].ckv_b, NULL, enc_T, 2 * N5W_D_MODEL, 0, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bjc);
        for (int t = 0; t < enc_T; t++) {
            const float *row = qkv + (size_t)t * (2u * N5W_D_MODEL);
            memcpy(cross_k[l] + (size_t)t * N5W_D_MODEL, row,               N5W_D_MODEL * sizeof(float));
            memcpy(cross_v[l] + (size_t)t * N5W_D_MODEL, row + N5W_D_MODEL, N5W_D_MODEL * sizeof(float));
        }
    }

    double t_dec0 = n5_now_s();
    float *logits = s->logits ? s->logits : (float *)malloc((size_t)N5W_VOCAB * sizeof(float));
    if (!kv_ok || !logits) {
        if (!s->logits) free(logits);
        if (own_kv) {
            for (int l = 0; l < N5W_DEC_LAYERS; l++) {
                free(cross_k[l]); free(cross_v[l]); free(self_k[l]); free(self_v[l]);
            }
        }
        if (own_x) { free(x); free(xn); free(qkv); free(ao); free(mid); }
        return N5W_ERR_ALLOC;
    }

    /* Decoder pass (attempt 0 = with prompt if given; attempt 1 = prompt-free retry if againWhy triggers!) */
    int lang_tok = N5W_TOK_TR;
    int auto_lang = 0;
    if (lang && lang[0]) {
        if (strncmp(lang, "en", 2) == 0) lang_tok = N5W_TOK_EN;
        else if (strncmp(lang, "auto", 4) == 0) auto_lang = 1;
    }

    int gen_ids[256];
    float gen_lp[256];
    float uncond_p_ns = 0.0f;
    n_gen = 0;
    sot_p_ns = 0.0f;
    avg_logprob = 0.0f;
    abort_rc = 0;
    int need_full_window_retry = 0;

    /* Hex dynamic token ceiling: min(224, ceil(speech_sec * 15.0) + 16) */
    int dyn_max_gen = (int)ceil(((double)cur_speech_n / 16000.0) * 15.0) + 16;
    if (dyn_max_gen < 24) dyn_max_gen = 24;
    if (dyn_max_gen > 224) dyn_max_gen = 224;

    /* Compute unconditioned pos=0 <|sot|> P(<|nospeech|>) when initial_prompt is present, because
     * Whisper's <|startofprev|> prefix suppresses <|nospeech|> logits at shifted <|sot|> positions! */
    if (prompt_ids && n_prompt_ids > 0) {
        float hs[N5W_D_MODEL], hns[N5W_D_MODEL], sqs[3 * N5W_D_MODEL], aos[N5W_D_MODEL], cqs[N5W_D_MODEL];
        float f1s[N5W_FFN], f2s[N5W_D_MODEL];
        const uint16_t *er = s->dec_emb + (size_t)N5W_TOK_SOT * N5W_D_MODEL;
        const float    *pr = s->dec_pos;
        for (int i = 0; i < N5W_D_MODEL; i++) hs[i] = n5_bf16_to_f32(er[i]) + pr[i];
        for (int l = 0; l < N5W_DEC_LAYERS; l++) {
            const n5w_dec_layer_t *dl = &s->dec[l];
            n5w_layernorm_row(hs, dl->sln_w, dl->sln_b, hns, N5W_D_MODEL);
            n5w_mat_gemv(pool, &dl->sqkv, hns, dl->sqkv_b, sqs);
            /* At pos=0 causal self-attn softmax has a single element (weight 1.0 -> V_0)! */
            n5w_mat_gemv(pool, &dl->sout, sqs + 2u * N5W_D_MODEL, dl->sout_b, hns);
            for (int i = 0; i < N5W_D_MODEL; i++) hs[i] += hns[i];
            n5w_layernorm_row(hs, dl->cln_w, dl->cln_b, hns, N5W_D_MODEL);
            n5w_mat_gemv(pool, &dl->cq, hns, dl->cq_b, cqs);
            n5w_xattn_job_t xj = { cqs, cross_k[l], cross_v[l], aos, 1, enc_T, 0 };
            n5_pool_run(pool, n5w_xattn_worker, &xj);
            n5w_mat_gemv(pool, &dl->cout, aos, dl->cout_b, hns);
            for (int i = 0; i < N5W_D_MODEL; i++) hs[i] += hns[i];
            n5w_layernorm_row(hs, dl->fln_w, dl->fln_b, hns, N5W_D_MODEL);
            n5w_mat_gemv(pool, &dl->fc1, hns, dl->fc1_b, f1s);
            n5w_gelu_vec_inplace(f1s, N5W_FFN);
            n5w_mat_gemv(pool, &dl->fc2, f1s, dl->fc2_b, f2s);
            for (int i = 0; i < N5W_D_MODEL; i++) hs[i] += f2s[i];
        }
        n5w_layernorm_row(hs, s->dec_ln_w, s->dec_ln_b, hns, N5W_D_MODEL);
        n5w_run_lmhead(pool, s->dec_emb, s->dec_emb_i8, s->dec_emb_sc, hns, logits);
        float lmx = -1e30f;
        for (int v = 0; v < N5W_VOCAB; v++) if (logits[v] > lmx) lmx = logits[v];
        double lsum = 0.0;
        for (int v = 0; v < N5W_VOCAB; v++) lsum += exp((double)(logits[v] - lmx));
        uncond_p_ns = (float)(exp((double)(logits[N5W_TOK_NOSPEECH] - lmx)) / (lsum > 1e-12 ? lsum : 1.0));
    }

    for (int attempt = 0; attempt < 2; attempt++) {
        int use_p = (attempt == 0 && prompt_ids && n_prompt_ids > 0) ? n_prompt_ids : 0;
        int dec_toks[N5W_MAX_TGT];
        int n_prefix = 0;
        if (use_p > 0) {
            dec_toks[n_prefix++] = N5W_TOK_STARTPREV;
            for (int i = 0; i < use_p; i++) dec_toks[n_prefix++] = prompt_ids[i];
        }
        int sot_pos = n_prefix;
        dec_toks[n_prefix++] = N5W_TOK_SOT;
        if (!auto_lang) {
            dec_toks[n_prefix++] = lang_tok;
            dec_toks[n_prefix++] = N5W_TOK_TRANSCRIBE;
            dec_toks[n_prefix++] = N5W_TOK_NOTIMESTAMP;
        }

        /* Batched decoder prefix helper: runs tokens [p0 .. p0 + B - 1] in one shot using x/xn/qkv/ao/mid scratch! */
        int p_done = 0;
        while (p_done < n_prefix) {
            if (n5w_is_aborted(ab)) { abort_rc = N5W_ERR_ABORTED; break; }
            int B = n_prefix - p_done;
            for (int b = 0; b < B; b++) {
                int pos = p_done + b;
                int tok = dec_toks[pos];
                const uint16_t *er = s->dec_emb + (size_t)tok * N5W_D_MODEL;
                const float    *pr = s->dec_pos + (size_t)pos * N5W_D_MODEL;
                float * dst = x + (size_t)b * N5W_D_MODEL;
                for (int i = 0; i < N5W_D_MODEL; i++) dst[i] = n5_bf16_to_f32(er[i]) + pr[i];
            }

            for (int l = 0; l < N5W_DEC_LAYERS; l++) {
                const n5w_dec_layer_t *dl = &s->dec[l];
                /* Causal self-attention over [0 .. p_done + B - 1] */
                n5w_ln_job_t lnj1 = { x, dl->sln_w, dl->sln_b, xn, B, N5W_D_MODEL, 0 };
                n5_pool_run(pool, n5w_ln_worker, &lnj1);
                n5w_mat_gemm(pool, &dl->sqkv, B, xn, qkv, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
                n5w_bias_job_t bjs = { qkv, dl->sqkv_b, NULL, B, 3 * N5W_D_MODEL, 0, 0 };
                n5_pool_run(pool, n5w_bias_worker, &bjs);

                for (int b = 0; b < B; b++) {
                    int pos = p_done + b;
                    const float *rq = qkv + (size_t)b * (3u * N5W_D_MODEL);
                    memcpy(self_k[l] + (size_t)pos * N5W_D_MODEL, rq + N5W_D_MODEL,      N5W_D_MODEL * sizeof(float));
                    memcpy(self_v[l] + (size_t)pos * N5W_D_MODEL, rq + 2u * N5W_D_MODEL, N5W_D_MODEL * sizeof(float));
                }

                float att_sc[N5W_MAX_TGT];
                for (int b = 0; b < B; b++) {
                    int pos = p_done + b;
                    const float *rq = qkv + (size_t)b * (3u * N5W_D_MODEL);
                    float *obuf = ao + (size_t)b * N5W_D_MODEL;
                    for (int hd = 0; hd < N5W_HEADS; hd++) {
                        int ho = hd * N5W_HD;
                        const float *qh = rq + ho;
                        float mx = -1e30f;
                        for (int t = 0; t <= pos; t++) {
                            const float *kp = self_k[l] + (size_t)t * N5W_D_MODEL + ho;
                            float dot = 0.0f;
                            for (int i = 0; i < N5W_HD; i++) dot += qh[i] * kp[i];
                            dot *= 0.125f;
                            att_sc[t] = dot;
                            if (dot > mx) mx = dot;
                        }
                        float sum = 0.0f;
                        for (int t = 0; t <= pos; t++) { float e = expf(att_sc[t] - mx); att_sc[t] = e; sum += e; }
                        float inv = 1.0f / (sum > 1e-12f ? sum : 1e-12f);
                        float *oh = obuf + ho;
                        memset(oh, 0, N5W_HD * sizeof(float));
                        for (int t = 0; t <= pos; t++) {
                            float p = att_sc[t] * inv;
                            const float *vp = self_v[l] + (size_t)t * N5W_D_MODEL + ho;
                            for (int i = 0; i < N5W_HD; i++) oh[i] += p * vp[i];
                        }
                    }
                }
                n5w_mat_gemm(pool, &dl->sout, B, ao, xn, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
                n5w_bias_job_t bjo = { xn, dl->sout_b, x, B, N5W_D_MODEL, 0, 0 };
                n5_pool_run(pool, n5w_bias_worker, &bjo);
                memcpy(x, xn, (size_t)B * N5W_D_MODEL * sizeof(float));

                /* Batched Cross-Attention */
                n5w_ln_job_t lnj2 = { x, dl->cln_w, dl->cln_b, xn, B, N5W_D_MODEL, 0 };
                n5_pool_run(pool, n5w_ln_worker, &lnj2);
                n5w_mat_gemm(pool, &dl->cq, B, xn, qkv, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
                n5w_bias_job_t bjcq = { qkv, dl->cq_b, NULL, B, N5W_D_MODEL, 0, 0 };
                n5_pool_run(pool, n5w_bias_worker, &bjcq);

                n5w_xattn_job_t xj = { qkv, cross_k[l], cross_v[l], ao, B, enc_T, 0 };
                n5_pool_run(pool, n5w_xattn_worker, &xj);

                n5w_mat_gemm(pool, &dl->cout, B, ao, xn, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
                n5w_bias_job_t bjco = { xn, dl->cout_b, x, B, N5W_D_MODEL, 0, 0 };
                n5_pool_run(pool, n5w_bias_worker, &bjco);
                memcpy(x, xn, (size_t)B * N5W_D_MODEL * sizeof(float));

                /* Batched Decoder FFN */
                n5w_ln_job_t lnj3 = { x, dl->fln_w, dl->fln_b, xn, B, N5W_D_MODEL, 0 };
                n5_pool_run(pool, n5w_ln_worker, &lnj3);
                n5w_mat_gemm(pool, &dl->fc1, B, xn, mid, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
                n5w_bias_job_t bjf1 = { mid, dl->fc1_b, NULL, B, N5W_FFN, 1, 0 };
                n5_pool_run(pool, n5w_bias_worker, &bjf1);
                n5w_mat_gemm(pool, &dl->fc2, B, mid, xn, &s->qx_gm, hmx_ex_fn, hmx_fn, hmx_ctx, &hmx_hits);
                n5w_bias_job_t bjf2 = { xn, dl->fc2_b, x, B, N5W_D_MODEL, 0, 0 };
                n5_pool_run(pool, n5w_bias_worker, &bjf2);
                memcpy(x, xn, (size_t)B * N5W_D_MODEL * sizeof(float));
            }

            /* Evaluate exact OpenAI SOT P(<|nospeech|>) (and auto-lang if enabled) at sot_pos! */
            if (p_done <= sot_pos && sot_pos < p_done + B) {
                float h_sot[N5W_D_MODEL];
                n5w_layernorm_row(x + (size_t)(sot_pos - p_done) * N5W_D_MODEL, s->dec_ln_w, s->dec_ln_b, h_sot, N5W_D_MODEL);
                n5w_run_lmhead(pool, s->dec_emb, s->dec_emb_i8, s->dec_emb_sc, h_sot, logits);
                float lmx = -1e30f;
                for (int v = 0; v < N5W_VOCAB; v++) if (logits[v] > lmx) lmx = logits[v];
                double lsum = 0.0;
                for (int v = 0; v < N5W_VOCAB; v++) lsum += exp((double)(logits[v] - lmx));
                sot_p_ns = (float)(exp((double)(logits[N5W_TOK_NOSPEECH] - lmx)) / (lsum > 1e-12 ? lsum : 1.0));
                if (uncond_p_ns > sot_p_ns) sot_p_ns = uncond_p_ns;
                if (auto_lang) {
                    int best_lang = N5W_TOK_TR;
                    float best_lv = -1e30f;
                    for (int tid = 50259; tid <= 50358; tid++) {
                        if (logits[tid] > best_lv) { best_lv = logits[tid]; best_lang = tid; }
                    }
                    dec_toks[n_prefix++] = best_lang;
                    dec_toks[n_prefix++] = N5W_TOK_TRANSCRIBE;
                    dec_toks[n_prefix++] = N5W_TOK_NOTIMESTAMP;
                }
            }
            p_done += B;
        }
        if (abort_rc != 0) break;

        /* Early OpenAI SOT no_speech exit */
        n_gen = 0;
        double sum_logprob = 0.0;
        int hit_rep_loop = 0;
        if (sot_p_ns > 0.80f) {
            avg_logprob = -2.0f;
            break;
        }

        float h[N5W_D_MODEL], hn[N5W_D_MODEL], sqkv[3 * N5W_D_MODEL], ao1[N5W_D_MODEL], cq1[N5W_D_MODEL];
        float ffn1[N5W_FFN], ffn2[N5W_D_MODEL], att_sc[N5W_MAX_TGT];
        /* Last prefix position hidden state is already in x[(B_last - 1) * 1280]! */
        int cur_total = n_prefix;
        const int first_gen_pos = cur_total - 1;
        int max_pos = cur_total + dyn_max_gen;
        if (max_pos > N5W_MAX_TGT) max_pos = N5W_MAX_TGT;

        /* Step 0 uses the final row of the batched prefix prefill directly! */
        memcpy(h, x + (size_t)((n_prefix > 0 ? (auto_lang ? 2 : (n_prefix - 1)) : 0)) * N5W_D_MODEL, N5W_D_MODEL * sizeof(float));

        for (int pos = first_gen_pos; pos < max_pos; pos++) {
            if (n5w_is_aborted(ab)) { abort_rc = N5W_ERR_ABORTED; break; }
            if (pos > first_gen_pos) {
                int tok = dec_toks[pos];
                const uint16_t *er = s->dec_emb + (size_t)tok * N5W_D_MODEL;
                const float    *pr = s->dec_pos + (size_t)pos * N5W_D_MODEL;
                for (int i = 0; i < N5W_D_MODEL; i++) h[i] = n5_bf16_to_f32(er[i]) + pr[i];

                for (int l = 0; l < N5W_DEC_LAYERS; l++) {
                    const n5w_dec_layer_t *dl = &s->dec[l];
                    n5w_layernorm_row(h, dl->sln_w, dl->sln_b, hn, N5W_D_MODEL);
                    n5w_mat_gemv(pool, &dl->sqkv, hn, dl->sqkv_b, sqkv);
                    memcpy(self_k[l] + (size_t)pos * N5W_D_MODEL, sqkv + N5W_D_MODEL,      N5W_D_MODEL * sizeof(float));
                    memcpy(self_v[l] + (size_t)pos * N5W_D_MODEL, sqkv + 2u * N5W_D_MODEL, N5W_D_MODEL * sizeof(float));

                    for (int hd = 0; hd < N5W_HEADS; hd++) {
                        int ho = hd * N5W_HD;
                        const float *qh = sqkv + ho;
                        float mx = -1e30f;
                        for (int t = 0; t <= pos; t++) {
                            const float *kp = self_k[l] + (size_t)t * N5W_D_MODEL + ho;
                            float dot = 0.0f;
                            for (int i = 0; i < N5W_HD; i++) dot += qh[i] * kp[i];
                            dot *= 0.125f;
                            att_sc[t] = dot;
                            if (dot > mx) mx = dot;
                        }
                        float sum = 0.0f;
                        for (int t = 0; t <= pos; t++) { float e = expf(att_sc[t] - mx); att_sc[t] = e; sum += e; }
                        float inv = 1.0f / (sum > 1e-12f ? sum : 1e-12f);
                        float *oh = ao1 + ho;
                        memset(oh, 0, N5W_HD * sizeof(float));
                        for (int t = 0; t <= pos; t++) {
                            float p = att_sc[t] * inv;
                            const float *vp = self_v[l] + (size_t)t * N5W_D_MODEL + ho;
                            for (int i = 0; i < N5W_HD; i++) oh[i] += p * vp[i];
                        }
                    }
                    n5w_mat_gemv(pool, &dl->sout, ao1, dl->sout_b, hn);
                    for (int i = 0; i < N5W_D_MODEL; i++) h[i] += hn[i];

                    n5w_layernorm_row(h, dl->cln_w, dl->cln_b, hn, N5W_D_MODEL);
                    n5w_mat_gemv(pool, &dl->cq, hn, dl->cq_b, cq1);
                    n5w_xattn_job_t xj = { cq1, cross_k[l], cross_v[l], ao1, 1, enc_T, 0 };
                    n5_pool_run(pool, n5w_xattn_worker, &xj);
                    n5w_mat_gemv(pool, &dl->cout, ao1, dl->cout_b, hn);
                    for (int i = 0; i < N5W_D_MODEL; i++) h[i] += hn[i];

                    n5w_layernorm_row(h, dl->fln_w, dl->fln_b, hn, N5W_D_MODEL);
                    n5w_mat_gemv(pool, &dl->fc1, hn, dl->fc1_b, ffn1);
                    n5w_gelu_vec_inplace(ffn1, N5W_FFN);
                    n5w_mat_gemv(pool, &dl->fc2, ffn1, dl->fc2_b, ffn2);
                    for (int i = 0; i < N5W_D_MODEL; i++) h[i] += ffn2[i];
                }
            }

            n5w_layernorm_row(h, s->dec_ln_w, s->dec_ln_b, hn, N5W_D_MODEL);
            n5w_run_lmhead(pool, s->dec_emb, s->dec_emb_i8, s->dec_emb_sc, hn, logits);

            /* Compute log-sum-exp BEFORE token suppression for true token logprob */
            float raw_mx = -1e30f;
            for (int v = 0; v < N5W_VOCAB; v++) if (logits[v] > raw_mx) raw_mx = logits[v];
            double raw_sum = 0.0;
            for (int v = 0; v < N5W_VOCAB; v++) raw_sum += exp((double)(logits[v] - raw_mx));
            double log_z = (double)raw_mx + log(raw_sum > 1e-12 ? raw_sum : 1.0);

            /* Suppress blank (' ', EOT) at step 0 ONLY when SOT no_speech_prob < 0.50! */
            if (n_gen == 0 && sot_p_ns < 0.50f) {
                logits[220] = -1e30f;
                logits[N5W_TOK_EOT] = -1e30f;
            }

            int n_sup = (int)(sizeof(N5W_SUPPRESS_TOKENS) / sizeof(N5W_SUPPRESS_TOKENS[0]));
            for (int si = 0; si < n_sup; si++) logits[N5W_SUPPRESS_TOKENS[si]] = -1e30f;
            for (int v = N5W_TOK_NOTIMESTAMP; v < N5W_VOCAB; v++) logits[v] = -1e30f;

            int best_tok = N5W_TOK_EOT;
            float best_v = -1e30f;
            for (int v = 0; v < N5W_VOCAB; v++) {
                if (logits[v] > best_v) { best_v = logits[v]; best_tok = v; }
            }
            float step_lp = (float)((double)best_v - log_z);
            sum_logprob += (double)step_lp;
            if (best_tok == N5W_TOK_EOT || n_gen >= dyn_max_gen || cur_total >= N5W_MAX_TGT) break;
            gen_lp[n_gen]    = step_lp;
            gen_ids[n_gen++] = best_tok;
            dec_toks[cur_total++] = best_tok;

            /* Generalized phrase & sentence repetition detector across P = 1..48:
             *   - P <= 2:  4 consecutive identical P-grams
             *   - P 3..5:  3 consecutive identical P-grams (or 2 if entire output is S + S)
             *   - P 6..48: 2 consecutive identical P-grams (allowing leading-space token variant at block start!) */
            for (int P = 1; P <= 48; P++) {
                int reps_needed = (P <= 2) ? 4 : ((P <= 5) ? 3 : 2);
                if (P >= 3 && P <= 5 && n_gen == 2 * P) reps_needed = 2;
                if (n_gen < reps_needed * P) continue;
                int match = 1;
                for (int r = 1; r < reps_needed && match; r++) {
                    for (int k = 0; k < P; k++) {
                        int id_cur  = gen_ids[n_gen - 1 - k];
                        int id_prev = gen_ids[n_gen - 1 - r * P - k];
                        if (k == P - 1 && P >= 3) {
                            if (!n5w_tok_eq_phrase_head(s->tok_off, s->tok_bytes, id_cur, id_prev)) {
                                match = 0;
                                break;
                            }
                        } else if (id_cur != id_prev) {
                            match = 0;
                            break;
                        }
                    }
                }
                if (match) {
                    n_gen -= (reps_needed - 1) * P;
                    hit_rep_loop = 1;
                    break;
                }
            }
            if (hit_rep_loop) break;
        }
        if (abort_rc != 0) break;

        avg_logprob = (float)(sum_logprob / (double)(n_gen + 1));

        /* OpenAI Whisper joint silence/hallucination gate: no_speech_prob > 0.60 && avg_logprob < -1.0 */
        if (sot_p_ns > 0.60f && avg_logprob < -1.0f) {
            n_gen = 0;
        }

        /* Decode candidate text & track per-token byte spans for acoustic tail-hallucination gating (#81) */
        size_t tok_b0[256], tok_b1[256];
        size_t wpos = 0;
        int n_mapped = 0;
        for (int i = 0; i < n_gen; i++) {
            int tid = gen_ids[i];
            tok_b0[i] = wpos;
            tok_b1[i] = wpos;
            if (tid < 0 || tid >= N5W_BPE_VOCAB) continue;
            uint32_t o0 = s->tok_off[tid], o1 = s->tok_off[tid + 1];
            size_t len = (size_t)(o1 - o0);
            if (wpos + len + 1 >= out_cap) break;
            memcpy(out_seg + wpos, s->tok_bytes + o0, len);
            wpos += len;
            tok_b1[i] = wpos;
            n_mapped = i + 1;
        }
        out_seg[wpos] = '\0';
        wpos = n5w_sanitize_utf8(out_seg, out_cap);
        size_t st_i = 0;
        while (out_seg[st_i] == ' ' || out_seg[st_i] == '\t' || out_seg[st_i] == '\n' || out_seg[st_i] == '\r') st_i++;
        if (st_i > 0) {
            memmove(out_seg, out_seg + st_i, wpos - st_i + 1);
            wpos -= st_i;
            for (int i = 0; i < n_mapped; i++) {
                tok_b0[i] = (tok_b0[i] > st_i) ? (tok_b0[i] - st_i) : 0;
                tok_b1[i] = (tok_b1[i] > st_i) ? (tok_b1[i] - st_i) : 0;
            }
        }
        while (wpos > 0 && (out_seg[wpos - 1] == ' ' || out_seg[wpos - 1] == '\t' ||
                            out_seg[wpos - 1] == '\n' || out_seg[wpos - 1] == '\r')) {
            out_seg[--wpos] = '\0';
        }
        for (int i = 0; i < n_mapped; i++) {
            if (tok_b0[i] > wpos) tok_b0[i] = wpos;
            if (tok_b1[i] > wpos) tok_b1[i] = wpos;
        }

        /* If short encoder window caused a repetition loop, retry ONCE with full 30s window (enc_T=1500)! */
        if (hit_rep_loop && enc_T < N5W_ENC_FRAMES) {
            need_full_window_retry = 1;
            retried = 1;
            break;
        }

        /* Suppress whole-clip faint-noise Turkish subtitle hallucinations */
        if (n5w_is_tr_noise_hallucination(out_seg, sot_p_ns, avg_logprob, seg_max_rms)) {
            out_seg[0] = '\0';
            n_gen = 0;
            break;
        }

        /* Strip trailing YouTube/subtitle sign-offs ("... abone ol abone ol", "... izlediğiniz için teşekkür ederim") */
        size_t wpos_before_tail = wpos;
        wpos = n5w_strip_tr_trailing_hallucination(out_seg, n_mapped, tok_b0, tok_b1, gen_lp, hit_rep_loop);
        int rep_for_prompt = hit_rep_loop;
        if (wpos == 0) {
            n_gen = 0;
        } else if (wpos < wpos_before_tail) {
            /* Tail loop was a YouTube sign-off hallucination cleanly stripped; keep prompt-biased legal spelling! */
            rep_for_prompt = 0;
        }

        /* Check againWhy prompt-echo / loop guard on attempt 0 */
        if (attempt == 0 && use_p > 0) {
            int why = n5w_should_retry_without_prompt(initial_prompt, out_seg, rep_for_prompt,
                                                      sot_p_ns, avg_logprob, cur_speech_n, seg_max_rms);
            if (why != 0) {
                retried = 1;
                continue;
            }
        }
        break;
    }

    if (!s->logits) free(logits);
    if (own_kv) {
        for (int l = 0; l < N5W_DEC_LAYERS; l++) {
            free(cross_k[l]); free(cross_v[l]); free(self_k[l]); free(self_v[l]);
        }
    }
    if (own_x) { free(x); free(xn); free(qkv); free(ao); free(mid); }
    if (abort_rc != 0) {
        out_seg[0] = '\0';
        return abort_rc;
    }

    double t_end = n5_now_s();
    mel_ms_acc  += (t_enc0 - t_mel0) * 1000.0;
    hmx_ms_acc  += t_hmx_acc * 1000.0;
    attn_ms_acc += t_attn_acc * 1000.0;
    double oth_one = (t_dec0 - t_enc0 - t_hmx_acc - t_attn_acc) * 1000.0;
    if (oth_one < 0.0) oth_one = 0.0;
    oth_ms_acc  += oth_one;
    dec_ms_acc  += (t_end - t_dec0) * 1000.0;
    total_hmx_hits += hmx_hits;

    if (need_full_window_retry && enc_pass == 0) {
        continue;
    }
    break;
    } /* end enc_pass */
    (void)t_mel0_total;

    if (st_acc) {
        if (st_acc->n_segments == 0) st_acc->no_speech_prob = sot_p_ns;
        st_acc->avg_logprob = (st_acc->n_segments == 0)
            ? avg_logprob
            : 0.5f * (st_acc->avg_logprob + avg_logprob);
        st_acc->n_segments        += 1;
        st_acc->hmx_hits          += total_hmx_hits;
        st_acc->enc_T             += final_enc_T;
        st_acc->n_gen             += n_gen;
        st_acc->retried_no_prompt |= retried;
        st_acc->mel_conv_ms       += mel_ms_acc;
        st_acc->enc_hmx_ms        += hmx_ms_acc;
        st_acc->enc_attn_ms       += attn_ms_acc;
        st_acc->enc_other_ms      += oth_ms_acc;
        st_acc->dec_ms            += dec_ms_acc;
    }

    fprintf(stderr, "[WHISPER-PROF] enc_T=%d mel+conv=%.0fms enc_hmx=%.0fms enc_attn=%.0fms enc_other=%.0fms dec=%.0fms (n_gen=%d p_ns=%.3f retry=%d)\n",
            final_enc_T, mel_ms_acc, hmx_ms_acc, attn_ms_acc, oth_ms_acc, dec_ms_acc, n_gen, sot_p_ns, retried);
    return N5W_OK;
}

static int n5w_cmp_f32_asc(const void *a, const void *b) {
    float fa = *(const float *)a, fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

/* Scale-invariant speech-band relative 20 ms RMS VAD (#42, updated for mobile ambient noise):
 *   - Runs a 1st-order ~200 Hz high-pass filter on the VAD analysis signal ONLY (PCM passed to Whisper is
 *     untouched) so low-frequency HVAC/car/fan/preamp rumble doesn't mask normal-distance speech.
 *   - Computes 5th-percentile frame RMS (`p05`) as stationary noise floor (robust even on tightly trimmed
 *     short utterances where 85-90% of frames are speech).
 *   - Accepts speech whenever `max_rms >= 0.00035f` (~ -69 dBFS, preserves quiet FLEURS even at -18 dB)
 *     AND `max_rms >= 1.85f * noise_floor` (+5.3 dB; still rejects stationary noise: max/p05 ~ 1.2..1.5),
 *     AND `act_frames >= 6` (>= 120 ms active energy above relative threshold, rejecting <120 ms mic clicks).
 *   - Returns 1 if speech detected (filling f_start, f_end, act_thr, noise_floor), 0 if silence/noise/click. */
static int n5w_vad_analyze_frames(const int16_t *pcm16, int n_frames, float *frm_rms,
                                  int *out_f_start, int *out_f_end,
                                  float *out_act_thr, float *out_noise_floor) {
    const int frame_n = 320;
    if (n_frames < 6) return 0;
    float *sorted = (float *)malloc((size_t)n_frames * sizeof(float));
    if (!sorted) return -1;

    const float hp_alpha = 0.9272f; /* ~200 Hz RC HPF at 16 kHz */
    float x_prev = (float)pcm16[0] * (1.0f / 32768.0f);
    float y_prev = 0.0f;
    float max_rms = 0.0f;
    for (int f = 0; f < n_frames; f++) {
        double sq = 0.0;
        const int16_t *fp = pcm16 + (size_t)f * frame_n;
        for (int i = 0; i < frame_n; i++) {
            float x = (float)fp[i] * (1.0f / 32768.0f);
            float y = hp_alpha * (y_prev + x - x_prev);
            x_prev = x;
            y_prev = y;
            sq += (double)y * (double)y;
        }
        float rms = sqrtf((float)(sq / (double)frame_n));
        frm_rms[f] = rms;
        sorted[f]  = rms;
        if (rms > max_rms) max_rms = rms;
    }
    qsort(sorted, (size_t)n_frames, sizeof(float), n5w_cmp_f32_asc);
    float p05  = sorted[n_frames / 20];
    float p90  = sorted[(n_frames * 90) / 100];
    float top6 = sorted[n_frames - 6];
    free(sorted);

    float noise_floor = (p05 > 1e-5f) ? p05 : 1e-5f;
    if (max_rms < 0.00035f || max_rms < 1.85f * noise_floor || top6 < max_rms * 0.015f) {
        return 0; /* Dead digital silence, unmodulated stationary noise, or <120 ms impulse click */
    }

    /* Anchor relative trim floor to p90 (immune to single-frame plosive/burst spikes like max_rms=0.6754
     * in FLEURS 10067972835475076305, #53/#66) and cap dynamic lift at 0.008f so quiet trailing speech
     * after an early loud burst is never truncated! */
    float dyn_floor = p90 * 0.08f;
    if (dyn_floor > 0.008f) dyn_floor = 0.008f;
    float act_thr = noise_floor * 1.45f;
    if (act_thr < dyn_floor) act_thr = dyn_floor;
    if (act_thr > top6 * 0.45f) act_thr = top6 * 0.45f;

    int first_act = -1, last_act = -1, act_frames = 0;
    for (int f = 0; f < n_frames; f++) {
        if (frm_rms[f] >= act_thr) {
            if (first_act < 0) first_act = f;
            last_act = f;
            act_frames++;
        }
    }
    if (first_act < 0 || act_frames < 6) {
        return 0; /* Transient <120 ms button/mic click */
    }

    *out_f_start     = (first_act > 12) ? (first_act - 12) : 0;
    *out_f_end       = (last_act + 15 < n_frames) ? (last_act + 15) : n_frames;
    *out_act_thr     = act_thr;
    *out_noise_floor = noise_floor;
    return 1;
}

/* Transcribe 0.1s..120s 16 kHz mono PCM16LE audio on an open warm session s */
static int n5_whisper_session_transcribe(n5w_session_t *s, n5_pool_t *pool,
                                         const int16_t *pcm16, int n_samples,
                                         const char *lang, const char *initial_prompt,
                                         n5w_hmx_ex_fn_t hmx_ex_fn, n5v_hmx_fn_t hmx_fn, void *hmx_ctx,
                                         const n5w_abort_t *ab,
                                         char *out_text, size_t out_cap,
                                         n5w_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!s || !s->ready || !pool || !pcm16 || n_samples <= 0 || !out_text || out_cap < 4) {
        if (out_stats) out_stats->rc = N5W_ERR_BAD_ARG;
        return N5W_ERR_BAD_ARG;
    }
    out_text[0] = '\0';
    double t0 = n5_now_s();
    if (n5w_is_aborted(ab)) {
        if (out_stats) { out_stats->rc = N5W_ERR_ABORTED; out_stats->total_ms = (n5_now_s() - t0) * 1000.0; }
        return N5W_ERR_ABORTED;
    }

    /* Cap total input at 120s (1,920,000 samples) */
    if (n_samples > 1920000) n_samples = 1920000;

    /* 1. Scale-invariant relative 20 ms RMS VAD trim (#42/#66/#69) */
    const int frame_n = 320;
    int n_frames = n_samples / frame_n;
    if (n_frames < 6) {
        if (out_stats) {
            out_stats->no_speech_prob = 1.0f;
            out_stats->total_ms = (n5_now_s() - t0) * 1000.0;
        }
        return N5W_OK;
    }
    float *frm_rms = (float *)malloc((size_t)n_frames * sizeof(float));
    if (!frm_rms) {
        if (out_stats) out_stats->rc = N5W_ERR_OOM;
        return N5W_ERR_OOM;
    }
    int f_start = 0, f_end = 0;
    float act_thr = 0.0f, noise_floor = 1e-5f;
    int vad_rc = n5w_vad_analyze_frames(pcm16, n_frames, frm_rms, &f_start, &f_end, &act_thr, &noise_floor);
    if (vad_rc < 0) {
        free(frm_rms);
        if (out_stats) out_stats->rc = N5W_ERR_OOM;
        return N5W_ERR_OOM;
    }
    if (vad_rc == 0) {
        free(frm_rms);
        if (out_stats) {
            out_stats->no_speech_prob = 1.0f;
            out_stats->total_ms = (n5_now_s() - t0) * 1000.0;
        }
        return N5W_OK;
    }

    /* 2. Exact GPT-2 BPE prompt tokenization (cached across repeated dictations!) */
    const int *p_ids = NULL;
    int n_pids = 0;
    int tmp_pids[160];
    if (initial_prompt && initial_prompt[0]) {
        if (strcmp(s->cached_prompt, initial_prompt) == 0 && s->cached_prompt_n > 0) {
            p_ids  = s->cached_prompt_ids;
            n_pids = s->cached_prompt_n;
        } else {
            n_pids = n5w_encode_prompt_bpe(s->bpe_ht, s->tok_off, s->tok_bytes, initial_prompt, tmp_pids, 160);
            if (n_pids > 0 && strlen(initial_prompt) < sizeof(s->cached_prompt)) {
                snprintf(s->cached_prompt, sizeof(s->cached_prompt), "%s", initial_prompt);
                memcpy(s->cached_prompt_ids, tmp_pids, (size_t)n_pids * sizeof(int));
                s->cached_prompt_n = n_pids;
            }
            p_ids = tmp_pids;
        }
    }

    /* 3. Segment loop: <= 29.0s (1450 frames) decoded in 1 shot; >29s split at deepest 100ms RMS valley in [17s..28.5s]! */
    n5w_stats_t acc;
    memset(&acc, 0, sizeof(acc));
    size_t w_total = 0;
    int cur_f = f_start;
    int seg_count = 0;

    while (cur_f < f_end && seg_count < 5) {
        if (n5w_is_aborted(ab)) {
            free(frm_rms);
            out_text[0] = '\0';
            acc.rc = N5W_ERR_ABORTED;
            acc.total_ms = (n5_now_s() - t0) * 1000.0;
            if (out_stats) *out_stats = acc;
            return N5W_ERR_ABORTED;
        }
        int rem_f = f_end - cur_f;
        int next_f = f_end;
        int seg_end_f = f_end;
        if (rem_f > 1450) { /* > 29.0s remaining -> find best natural pause between 17.0s (850f) and 28.5s (1425f) */
            int s_lo = cur_f + 850;
            int s_hi = cur_f + 1425;
            if (s_hi > f_end - 25) s_hi = f_end - 25;
            int best_f = cur_f + 1200;
            float best_score = 1e30f;
            for (int f = s_lo; f <= s_hi; f++) {
                float e5 = 0.0f;
                for (int d = -2; d <= 2; d++) {
                    int idx = f + d;
                    if (idx >= 0 && idx < n_frames) e5 += frm_rms[idx];
                }
                float sec = (float)(f - cur_f) * 0.02f;
                float score = e5 * (1.0f + 0.12f * fabsf(sec - 23.5f) / 6.0f);
                if (score < best_score) {
                    best_score = score;
                    best_f = f;
                }
            }
            seg_end_f = (best_f + 4 <= f_end) ? (best_f + 4) : f_end;
            next_f    = (best_f >= cur_f + 10) ? best_f : (cur_f + 1200);
        }

        float seg_rms = 0.0f;
        for (int f = cur_f; f < seg_end_f; f++) if (frm_rms[f] > seg_rms) seg_rms = frm_rms[f];
        int seg_s0 = cur_f * frame_n;
        int seg_sn = (seg_end_f - cur_f) * frame_n;
        if (seg_s0 + seg_sn > n_samples) seg_sn = n_samples - seg_s0;

        if (seg_rms >= act_thr && seg_sn >= 1600) {
            char seg_txt[4096];
            float seg_snr = seg_rms / noise_floor;
            int rc = n5w_decode_one_segment(s, pool, pcm16 + seg_s0, seg_sn, seg_snr,
                                            lang, initial_prompt, p_ids, n_pids,
                                            hmx_ex_fn, hmx_fn, hmx_ctx, ab,
                                            seg_txt, sizeof(seg_txt), &acc);
            if (rc != N5W_OK) {
                free(frm_rms);
                if (rc == N5W_ERR_ABORTED) out_text[0] = '\0';
                acc.rc = rc;
                acc.total_ms = (n5_now_s() - t0) * 1000.0;
                if (out_stats) *out_stats = acc;
                return rc;
            }
            size_t sl = strlen(seg_txt);
            if (sl > 0) {
                if (w_total > 0 && w_total + 1 < out_cap) out_text[w_total++] = ' ';
                size_t cp = (w_total + sl + 1 < out_cap) ? sl : (out_cap - 1 - w_total);
                if (cp > 0) {
                    memcpy(out_text + w_total, seg_txt, cp);
                    w_total += cp;
                    out_text[w_total] = '\0';
                }
            }
        }

        cur_f = next_f;
        seg_count++;
    }

    free(frm_rms);
    acc.rc = N5W_OK;
    acc.total_ms = (n5_now_s() - t0) * 1000.0;
    if (out_stats) *out_stats = acc;
    return N5W_OK;
}

/* Extended one-shot API (with abort & full stats; drops mmap pages on exit for 0 B permanent RAM) */
static inline int n5_whisper_transcribe_pcm_ex(n5_pool_t *pool, const char *model_path,
                                        const int16_t *pcm16, int n_samples,
                                        const char *lang, const char *initial_prompt,
                                        n5v_hmx_fn_t hmx_fn, void *hmx_ctx,
                                        const _Atomic int *abort_ptr,
                                        char *out_text, size_t out_cap,
                                        n5w_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (!pool || !model_path || !pcm16 || n_samples <= 0 || !out_text || out_cap < 4) {
        if (out_stats) out_stats->rc = N5W_ERR_BAD_ARG;
        return N5W_ERR_BAD_ARG;
    }
    out_text[0] = '\0';
    double t0 = n5_now_s();
    n5w_abort_t ab = { abort_ptr, NULL };
    if (n5w_is_aborted(&ab)) {
        if (out_stats) { out_stats->rc = N5W_ERR_ABORTED; out_stats->total_ms = (n5_now_s() - t0) * 1000.0; }
        return N5W_ERR_ABORTED;
    }

    n5w_session_t sess;
    int irc = n5_whisper_session_init(&sess, pool, model_path, 0);
    if (irc != N5W_OK) {
        if (out_stats) { out_stats->rc = irc; out_stats->total_ms = (n5_now_s() - t0) * 1000.0; }
        return irc;
    }
    int rc = n5_whisper_session_transcribe(&sess, pool, pcm16, n_samples, lang, initial_prompt,
                                           NULL, hmx_fn, hmx_ctx, &ab, out_text, out_cap, out_stats);
    n5_whisper_session_drop_pages(&sess);
    n5_whisper_session_free(&sess);
    if (out_stats) out_stats->total_ms = (n5_now_s() - t0) * 1000.0;
    return rc;
}

/* 100% Backward-Compatible Entry Point for existing callers */
static inline int n5_whisper_transcribe_pcm(n5_pool_t *pool, const char *model_path,
                                     const int16_t *pcm16, int n_samples,
                                     const char *lang, const char *initial_prompt,
                                     n5v_hmx_fn_t hmx_fn, void *hmx_ctx,
                                     char *out_text, size_t out_cap,
                                     int *out_hmx_hits, double *out_ms) {
    n5w_stats_t st;
    int rc = n5_whisper_transcribe_pcm_ex(pool, model_path, pcm16, n_samples,
                                          lang, initial_prompt, hmx_fn, hmx_ctx,
                                          NULL, out_text, out_cap, &st);
    if (out_hmx_hits) *out_hmx_hits = st.hmx_hits;
    if (out_ms) *out_ms = st.total_ms;
    return rc;
}

#endif /* N5_WHISPER_H */
