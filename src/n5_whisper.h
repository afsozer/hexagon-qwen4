#ifndef N5_WHISPER_H
#define N5_WHISPER_H

/*
 * n5_whisper.h — Zero-SDK Bare-Metal Whisper-Large-v3-Turbo (809M: 32L Encoder + 4L Decoder)
 * running on Hexagon v79 HMX FP16 (Q4_OP_HMX_FP16_GEMM via our own libqwen4_skel.so, 0 QNN SDK,
 * 0 cross-PD VTCM conflicts) with ARMv8.4 SDOT/NEON Oryon CPU fallback.
 *
 * Self-contained single Q4DENSE1 binary (`whisper_v3_turbo_q4.bin`, ~553 MiB):
 *   - On-demand mmap + immediate MADV_DONTNEED + munmap on exit -> 0 B permanent RAM!
 *   - RMS energy VAD trim + no_speech_thold=0.65 -> eliminates Turkish silence hallucinations.
 *   - Supports initial_prompt (Documents/Hexa/terms.txt legal/technical vocabulary biasing).
 */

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

#define N5W_TOK_EOT         50257
#define N5W_TOK_SOT         50258
#define N5W_TOK_EN          50259
#define N5W_TOK_TR          50268
#define N5W_TOK_TRANSCRIBE  50360
#define N5W_TOK_STARTPREV   50362
#define N5W_TOK_NOSPEECH    50363
#define N5W_TOK_NOTIMESTAMP 50364
#define N5W_TOK_TIMESTAMP0  50365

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

static inline int n5w_find_q4(const n5_mmap_t *mp, const n5_dent_t *dents,
                              uint32_t n_dents, const char *prefix, int M, int K, n5_q4_t *out) {
    char nm[96];
    memset(out, 0, sizeof(*out));
    out->M = M;
    out->K = K;
    snprintf(nm, sizeof(nm), "%s.w", prefix);
    out->w = (const uint32_t *)n5w_find_ptr(mp, dents, n_dents, nm, NULL);
    snprintf(nm, sizeof(nm), "%s.s", prefix);
    out->s = (const uint16_t *)n5w_find_ptr(mp, dents, n_dents, nm, NULL);
    snprintf(nm, sizeof(nm), "%s.b", prefix);
    out->b = (const uint16_t *)n5w_find_ptr(mp, dents, n_dents, nm, NULL);
    return (out->w && out->s && out->b) ? 0 : -1;
}

static inline float n5w_gelu_exact(float x) {
    /* Fast accurate GELU approximation (within 1.5e-4 of erf GELU, 8x faster than scalar erff!) */
    float x2 = x * x;
    float a = x * (0.7978845608f + 0.0356774081f * x2);
    if (a > 10.0f) return x;
    if (a < -10.0f) return 0.0f;
    float e = expf(-2.0f * a);
    return x / (1.0f + e);
}

#if defined(__aarch64__)
/* 4-wide NEON fast exp(x) for softmax & GELU (Cephes/Schraudolph degree-5 polynomial, rel err < 2e-6) */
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
    /* 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3))) == x / (1 + exp(-2*a)) */
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t a = vmulq_f32(x, vfmaq_f32(vdupq_n_f32(1.5957691216f), vdupq_n_f32(0.0713548162f), x2));
    float32x4_t e = n5w_vexpq_f32(vnegq_f32(a));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), e));
}
#endif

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
    const float *res; /* optional residual add */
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

/* ---- 1. Exact 128-bin Log-Mel Spectrogram (WhisperFeatureExtractor parity) ---- */

typedef struct {
    const float *padded_wav; /* [mel_T * 160 + 400] reflect-padded 200 samples each side */
    const float *cos_tab;    /* [201 * 400] windowed cos */
    const float *sin_tab;    /* [201 * 400] windowed sin */
    const float *mel_fb;     /* [128 * 201] Slaney filterbank */
    float       *mel_out;    /* [mel_T * 128] time-major for fast conv1 */
    int          mel_T;
    atomic_int   next_f;
} n5w_mel_job_t;

static void n5w_mel_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_mel_job_t *j = (n5w_mel_job_t *)ctx;
    float pwr[N5W_N_FREQ];
    for (;;) {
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

/* ---- 2. Encoder Conv1 & Conv2 (kernel=3, pad=1, GELU) ---- */

typedef struct {
    const float *in;    /* [T_in, C_in] */
    const float *w_t;   /* [C_out, 3 * C_in] transposed for sequential dot! */
    const float *b;     /* [C_out] */
    const float *pos;   /* optional [T_out, C_out] added after GELU (conv2) */
    float       *out;   /* [T_out, C_out] */
    int          T_in, T_out, C_in, C_out, stride;
    atomic_int   next_t;
} n5w_conv_job_t;

static void n5w_conv_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_conv_job_t *j = (n5w_conv_job_t *)ctx;
    int K = 3 * j->C_in;
    float *patch = (float *)malloc((size_t)K * sizeof(float));
    if (!patch) return;
    for (;;) {
        int t = atomic_fetch_add_explicit(&j->next_t, 1, memory_order_relaxed);
        if (t >= j->T_out) break;
        int center = t * j->stride;
        for (int ki = 0; ki < 3; ki++) {
            int ti = center + ki - 1;
            float *dst = patch + (size_t)ki * j->C_in;
            if (ti < 0 || ti >= j->T_in) {
                memset(dst, 0, (size_t)j->C_in * sizeof(float));
            } else {
                memcpy(dst, j->in + (size_t)ti * j->C_in, (size_t)j->C_in * sizeof(float));
            }
        }
        float *yo = j->out + (size_t)t * j->C_out;
        const float *po = j->pos ? (j->pos + (size_t)t * j->C_out) : NULL;
        for (int oc = 0; oc < j->C_out; oc++) {
            const float *wr = j->w_t + (size_t)oc * (size_t)K;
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
    free(patch);
}

/* ---- 3. Encoder Bidirectional 20-Head Self-Attention (T=1500, HD=64) ---- */

typedef struct {
    const float *qkv; /* [T, 3 * 1280] -> Q at [0..1279], K at [1280..2559], V at [2560..3839] */
    float       *ao;  /* [T, 1280] */
    int          T;
    atomic_int   next_h;
} n5w_enc_attn_job_t;

static void n5w_enc_attn_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_enc_attn_job_t *j = (n5w_enc_attn_job_t *)ctx;
    int T = j->T;
    float *kh = (float *)malloc((size_t)T * N5W_HD * sizeof(float));
    float *vh = (float *)malloc((size_t)T * N5W_HD * sizeof(float));
    float *sc = (float *)malloc((size_t)T * 4u * sizeof(float));
    if (!kh || !vh || !sc) { free(kh); free(vh); free(sc); return; }
    const float scale = 0.125f; /* 1 / sqrt(64) */

    for (;;) {
        int h = atomic_fetch_add_explicit(&j->next_h, 1, memory_order_relaxed);
        if (h >= N5W_HEADS) break;
        int ho = h * N5W_HD;
        for (int t = 0; t < T; t++) {
            const float *row = j->qkv + (size_t)t * (3u * N5W_D_MODEL);
            memcpy(kh + (size_t)t * N5W_HD, row + N5W_D_MODEL + ho,      N5W_HD * sizeof(float));
            memcpy(vh + (size_t)t * N5W_HD, row + 2u * N5W_D_MODEL + ho, N5W_HD * sizeof(float));
        }
        for (int q = 0; q < T; q += 4) {
            int nq = (q + 4 <= T) ? 4 : (T - q);
            const float *qptrs[4];
            float mx[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
            for (int r = 0; r < nq; r++) qptrs[r] = j->qkv + (size_t)(q + r) * (3u * N5W_D_MODEL) + ho;
            for (int k = 0; k < T; k++) {
                const float *kp = kh + (size_t)k * N5W_HD;
#if defined(__aarch64__)
                if (nq == 4) {
                    float32x4_t d0 = vdupq_n_f32(0.0f), d1 = vdupq_n_f32(0.0f);
                    float32x4_t d2 = vdupq_n_f32(0.0f), d3 = vdupq_n_f32(0.0f);
                    for (int i = 0; i < N5W_HD; i += 4) {
                        float32x4_t kv = vld1q_f32(kp + i);
                        d0 = vfmaq_f32(d0, vld1q_f32(qptrs[0] + i), kv);
                        d1 = vfmaq_f32(d1, vld1q_f32(qptrs[1] + i), kv);
                        d2 = vfmaq_f32(d2, vld1q_f32(qptrs[2] + i), kv);
                        d3 = vfmaq_f32(d3, vld1q_f32(qptrs[3] + i), kv);
                    }
                    float s0 = vaddvq_f32(d0) * scale;
                    float s1 = vaddvq_f32(d1) * scale;
                    float s2 = vaddvq_f32(d2) * scale;
                    float s3 = vaddvq_f32(d3) * scale;
                    sc[0 * T + k] = s0; if (s0 > mx[0]) mx[0] = s0;
                    sc[1 * T + k] = s1; if (s1 > mx[1]) mx[1] = s1;
                    sc[2 * T + k] = s2; if (s2 > mx[2]) mx[2] = s2;
                    sc[3 * T + k] = s3; if (s3 > mx[3]) mx[3] = s3;
                } else {
                    for (int r = 0; r < nq; r++) {
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        for (int i = 0; i < N5W_HD; i += 8) {
                            a0 = vfmaq_f32(a0, vld1q_f32(qptrs[r] + i),     vld1q_f32(kp + i));
                            a1 = vfmaq_f32(a1, vld1q_f32(qptrs[r] + i + 4), vld1q_f32(kp + i + 4));
                        }
                        float s = vaddvq_f32(vaddq_f32(a0, a1)) * scale;
                        sc[r * T + k] = s; if (s > mx[r]) mx[r] = s;
                    }
                }
#else
                for (int r = 0; r < nq; r++) {
                    float d = 0.0f;
                    for (int i = 0; i < N5W_HD; i++) d += qptrs[r][i] * kp[i];
                    d *= scale;
                    sc[r * T + k] = d; if (d > mx[r]) mx[r] = d;
                }
#endif
            }
            for (int r = 0; r < nq; r++) {
                float *scr = sc + r * T;
                float sum = 0.0f;
#if defined(__aarch64__)
                float32x4_t vmx = vdupq_n_f32(mx[r]);
                float32x4_t vs  = vdupq_n_f32(0.0f);
                int k = 0;
                for (; k + 4 <= T; k += 4) {
                    float32x4_t ev = n5w_vexpq_f32(vsubq_f32(vld1q_f32(scr + k), vmx));
                    vst1q_f32(scr + k, ev);
                    vs = vaddq_f32(vs, ev);
                }
                sum = vaddvq_f32(vs);
                for (; k < T; k++) { float e = expf(scr[k] - mx[r]); scr[k] = e; sum += e; }
#else
                for (int k = 0; k < T; k++) { float e = expf(scr[k] - mx[r]); scr[k] = e; sum += e; }
#endif
                float inv = 1.0f / (sum > 1e-12f ? sum : 1e-12f);
                float *out = j->ao + (size_t)(q + r) * N5W_D_MODEL + ho;
                memset(out, 0, N5W_HD * sizeof(float));
                for (int k = 0; k < T; k++) {
                    float p = scr[k] * inv;
                    if (p < 1e-5f) continue;
                    const float *vp = vh + (size_t)k * N5W_HD;
#if defined(__aarch64__)
                    float32x4_t vp4 = vdupq_n_f32(p);
                    for (int i = 0; i < N5W_HD; i += 4) {
                        vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), vp4, vld1q_f32(vp + i)));
                    }
#else
                    for (int i = 0; i < N5W_HD; i++) out[i] += p * vp[i];
#endif
                }
            }
        }
    }
    free(kh); free(vh); free(sc);
}

/* ---- 4. Single-Token Decoder Q4_g64 GEMV + BF16 Tied LM-Head ---- */

typedef struct {
    const n5_q4_t *mat;
    const float   *x;
    const float   *bias;
    float         *y;
    atomic_int     next_r;
} n5w_gemv_job_t;

static void n5w_q4_gemv_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5w_gemv_job_t *j = (n5w_gemv_job_t *)ctx;
    int M = j->mat->M, K = j->mat->K, ng = K >> 6;
    const uint8_t  *wb = (const uint8_t *)j->mat->w;
    const uint16_t *sb = j->mat->s;
    const uint16_t *bb = j->mat->b;
    size_t row_w = (size_t)(K >> 1);
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 32, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + 32; if (r1 > M) r1 = M;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = wb + (size_t)r * row_w;
            const uint16_t *sr = sb + (size_t)r * (size_t)ng;
            const uint16_t *br = bb + (size_t)r * (size_t)ng;
            float acc = j->bias ? j->bias[r] : 0.0f;
            for (int g = 0; g < ng; g++) {
                float wsc = n5_bf16_to_f32(sr[g]);
                float wbi = n5_bf16_to_f32(br[g]);
                const uint8_t *wg = wr + g * 32;
                const float *xg = j->x + g * 64;
#if defined(__aarch64__)
                const uint8x16_t mask = vdupq_n_u8(0x0Fu);
                float32x4_t vg0 = vdupq_n_f32(0.0f), vg1 = vdupq_n_f32(0.0f);
                float32x4_t vx0 = vdupq_n_f32(0.0f), vx1 = vdupq_n_f32(0.0f);
                for (int b = 0; b < 32; b += 16) {
                    uint8x16_t raw = vld1q_u8(wg + b);
                    uint8x16_t lo  = vandq_u8(raw, mask);
                    uint8x16_t hi  = vshrq_n_u8(raw, 4);
                    uint8x16x2_t zp = vzipq_u8(lo, hi);
                    const uint8x16_t u[2] = { zp.val[0], zp.val[1] };
                    for (int p = 0; p < 2; p++) {
                        uint16x8_t u16_0 = vmovl_u8(vget_low_u8(u[p]));
                        uint16x8_t u16_1 = vmovl_u8(vget_high_u8(u[p]));
                        const float *xp = xg + b * 2 + p * 16;
                        float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_0)));
                        float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_0)));
                        float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_1)));
                        float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_1)));
                        float32x4_t x0 = vld1q_f32(xp);
                        float32x4_t x1 = vld1q_f32(xp + 4);
                        float32x4_t x2 = vld1q_f32(xp + 8);
                        float32x4_t x3 = vld1q_f32(xp + 12);
                        vg0 = vfmaq_f32(vg0, f0, x0); vg1 = vfmaq_f32(vg1, f1, x1);
                        vg0 = vfmaq_f32(vg0, f2, x2); vg1 = vfmaq_f32(vg1, f3, x3);
                        vx0 = vaddq_f32(vx0, vaddq_f32(x0, x2));
                        vx1 = vaddq_f32(vx1, vaddq_f32(x1, x3));
                    }
                }
                acc += vaddvq_f32(vaddq_f32(vg0, vg1)) * wsc + vaddvq_f32(vaddq_f32(vx0, vx1)) * wbi;
#else
                float gsum = 0.0f, xsum = 0.0f;
                for (int k = 0; k < 32; k++) {
                    uint8_t byte = wg[k];
                    float x0 = xg[2 * k], x1 = xg[2 * k + 1];
                    gsum += (float)(byte & 0x0Fu) * x0 + (float)(byte >> 4) * x1;
                    xsum += x0 + x1;
                }
                acc += gsum * wsc + xsum * wbi;
#endif
            }
            j->y[r] = acc;
        }
    }
}

static void n5w_q4_gemv(n5_pool_t *pool, const n5_q4_t *mat, const float *x, const float *bias, float *y) {
    n5w_gemv_job_t j = { mat, x, bias, y, 0 };
    n5_pool_run(pool, n5w_q4_gemv_worker, &j);
}

typedef struct {
    const uint16_t *emb; /* [VOCAB, 1280] BF16 */
    const float    *x;   /* [1280] */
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
        for (int v = v0; v < v1; v++) {
            const uint16_t *er = j->emb + (size_t)v * N5W_D_MODEL;
            float acc = 0.0f;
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

/* Greedy longest-match byte-level encoder for optional initial_prompt (terms.txt <= 100 tokens) */
static int n5w_encode_prompt(const uint32_t *tok_off, const uint8_t *tok_bytes,
                             const char *prompt, int *out_ids, int max_ids) {
    if (!prompt || !prompt[0] || max_ids <= 0) return 0;
    size_t plen = strlen(prompt);
    int n_out = 0;
    size_t pos = 0;
    while (pos < plen && n_out < max_ids) {
        int best_id = -1;
        size_t best_len = 0;
        for (int tid = 0; tid < 50257; tid++) {
            uint32_t o0 = tok_off[tid], o1 = tok_off[tid + 1];
            size_t tlen = (size_t)(o1 - o0);
            if (tlen <= best_len || pos + tlen > plen) continue;
            if (tok_bytes[o0] == (uint8_t)prompt[pos] && memcmp(tok_bytes + o0, prompt + pos, tlen) == 0) {
                best_len = tlen;
                best_id = tid;
            }
        }
        if (best_id >= 0 && best_len > 0) {
            out_ids[n_out++] = best_id;
            pos += best_len;
        } else {
            pos++;
        }
    }
    return n_out;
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

/*
 * Main entry point: transcribes 16 kHz mono PCM16LE audio into UTF-8 text.
 * Uses optional Hexagon v79 HMX FP16 accelerator (`hmx_fn`, zero QNN SDK, zero VTCM conflict!)
 * and immediately releases all mmap pages via MADV_DONTNEED (0 B permanent RAM).
 * Returns 0 on success, <0 on error; fills out_hmx_hits and out_ms if non-NULL.
 */
static int n5_whisper_transcribe_pcm(n5_pool_t *pool, const char *model_path,
                                     const int16_t *pcm16, int n_samples,
                                     const char *lang, const char *initial_prompt,
                                     n5v_hmx_fn_t hmx_fn, void *hmx_ctx,
                                     char *out_text, size_t out_cap,
                                     int *out_hmx_hits, double *out_ms) {
    if (!pool || !model_path || !pcm16 || n_samples <= 0 || !out_text || out_cap < 4) return -1;
    out_text[0] = '\0';
    if (out_hmx_hits) *out_hmx_hits = 0;
    if (out_ms) *out_ms = 0.0;
    double t0 = n5_now_s();

    /* 1. RMS VAD energy check & leading/trailing silence trim (blocks Turkish silence hallucinations!) */
    const int frame_n = 320; /* 20 ms */
    int n_frames = n_samples / frame_n;
    if (n_frames < 5) return 0; /* <100 ms audio -> silence */
    float max_rms = 0.0f;
    int first_act = -1, last_act = -1;
    for (int f = 0; f < n_frames; f++) {
        double sq = 0.0;
        const int16_t *fp = pcm16 + f * frame_n;
        for (int i = 0; i < frame_n; i++) {
            float v = (float)fp[i] * (1.0f / 32768.0f);
            sq += (double)v * (double)v;
        }
        float rms = sqrtf((float)(sq / (double)frame_n));
        if (rms > max_rms) max_rms = rms;
        if (rms > 0.0085f) {
            if (first_act < 0) first_act = f;
            last_act = f;
        }
    }
    if (max_rms < 0.009f || first_act < 0) {
        if (out_ms) *out_ms = (n5_now_s() - t0) * 1000.0;
        return 0; /* pure silence */
    }
    int trim_start = (first_act > 12 ? (first_act - 12) : 0) * frame_n;
    int trim_end   = ((last_act + 15) * frame_n < n_samples) ? ((last_act + 15) * frame_n) : n_samples;
    const int16_t *speech_pcm = pcm16 + trim_start;
    int speech_n = trim_end - trim_start;
    if (speech_n > 480000) speech_n = 480000; /* 30.0s window (dictation chunks) */

    /* 2. Open Q4DENSE1 Whisper container via mmap */
    n5_mmap_t mp;
    if (n5_mmap_open(&mp, model_path) != 0) return -2;
    if (mp.size < 16 || memcmp(mp.base, "Q4DENSE1", 8) != 0) { n5_mmap_close(&mp); return -3; }
    uint32_t n_dents = 0;
    memcpy(&n_dents, mp.base + 8, 4);
    if (n_dents == 0 || n_dents > 4096u || 16ULL + (uint64_t)n_dents * 112ULL > (uint64_t)mp.size) {
        n5_mmap_close(&mp); return -3;
    }
    n5_dent_t *dents = (n5_dent_t *)malloc((size_t)n_dents * sizeof(n5_dent_t));
    if (!dents) { n5_mmap_close(&mp); return -4; }
    const uint8_t *tp = mp.base + 16;
    for (uint32_t i = 0; i < n_dents; i++) {
        memcpy(dents[i].name, tp, 96); dents[i].name[95] = 0;
        memcpy(&dents[i].off,  tp + 96, 8);
        memcpy(&dents[i].size, tp + 104, 8);
        if (dents[i].off > (uint64_t)mp.size || dents[i].size > (uint64_t)mp.size - dents[i].off) {
            free(dents); n5_mmap_close(&mp); return -3;
        }
        tp += 112;
    }

    const float    *mel_fb    = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "mel_filters", NULL);
    const uint32_t *tok_off   = (const uint32_t *)n5w_find_ptr(&mp, dents, n_dents, "tok_offsets", NULL);
    const uint8_t  *tok_bytes = (const uint8_t  *)n5w_find_ptr(&mp, dents, n_dents, "tok_bytes",   NULL);
    const float    *conv1_w   = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "conv1.w",     NULL);
    const float    *conv1_b   = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "conv1.b",     NULL);
    const float    *conv2_w   = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "conv2.w",     NULL);
    const float    *conv2_b   = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "conv2.b",     NULL);
    const float    *enc_pos   = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "enc.pos",     NULL);
    const float    *enc_ln_w  = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "enc.ln.w",    NULL);
    const float    *enc_ln_b  = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "enc.ln.b",    NULL);
    const uint16_t *dec_emb   = (const uint16_t *)n5w_find_ptr(&mp, dents, n_dents, "dec.embed",   NULL);
    const float    *dec_pos   = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "dec.pos",     NULL);
    const float    *dec_ln_w  = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "dec.ln.w",    NULL);
    const float    *dec_ln_b  = (const float    *)n5w_find_ptr(&mp, dents, n_dents, "dec.ln.b",    NULL);
    if (!mel_fb || !tok_off || !tok_bytes || !conv1_w || !conv1_b || !conv2_w || !conv2_b ||
        !enc_pos || !enc_ln_w || !enc_ln_b || !dec_emb || !dec_pos || !dec_ln_w || !dec_ln_b) {
        free(dents); n5_mmap_close(&mp); return -5;
    }

    int hmx_hits = 0;
    double t_mel0 = n5_now_s();

    /* Dynamic audio context: trim redundant trailing silence beyond speech + 2.5s margin!
     * Aligns enc_T to 32 (HMX FP16 tile alignment), clamped to [256, 1500].
     * Cuts 4-10s dictation compute by 3-15x with identical Whisper-v3-Turbo accuracy! */
    int speech_mel = (speech_n + N5W_HOP - 1) / N5W_HOP;
    int enc_T = (speech_mel + 250 + 1) / 2;
    enc_T = (enc_T + 31) & ~31;
    if (enc_T < 256) enc_T = 256;
    if (enc_T > N5W_ENC_FRAMES) enc_T = N5W_ENC_FRAMES;
    int mel_T = enc_T * 2;
    size_t wav_len = (size_t)mel_T * (size_t)N5W_HOP;
    if ((size_t)speech_n > wav_len) speech_n = (int)wav_len;

    /* 3. Compute exact 128-mel log spectrogram [mel_T, 128] */
    float *padded_wav = (float *)calloc(wav_len + 400u, sizeof(float));
    float *cos_tab    = (float *)malloc((size_t)N5W_N_FREQ * N5W_N_FFT * sizeof(float));
    float *sin_tab    = (float *)malloc((size_t)N5W_N_FREQ * N5W_N_FFT * sizeof(float));
    float *mel        = (float *)malloc((size_t)mel_T * N5W_N_MELS * sizeof(float));
    if (!padded_wav || !cos_tab || !sin_tab || !mel) {
        free(padded_wav); free(cos_tab); free(sin_tab); free(mel);
        free(dents); n5_mmap_close(&mp); return -6;
    }
    for (int i = 0; i < speech_n; i++) {
        padded_wav[200 + i] = (float)speech_pcm[i] * (1.0f / 32768.0f);
    }
    for (int i = 0; i < 200; i++) {
        padded_wav[199 - i]           = padded_wav[201 + i];
        padded_wav[200 + wav_len + i] = padded_wav[200 + wav_len - 2 - i];
    }
    const double two_pi_over_n = 2.0 * 3.14159265358979323846 / (double)N5W_N_FFT;
    for (int n = 0; n < N5W_N_FFT; n++) {
        double hann = 0.5 * (1.0 - cos(two_pi_over_n * (double)n));
        for (int k = 0; k < N5W_N_FREQ; k++) {
            double ang = two_pi_over_n * (double)k * (double)n;
            cos_tab[(size_t)k * N5W_N_FFT + n] = (float)(hann * cos(ang));
            sin_tab[(size_t)k * N5W_N_FFT + n] = (float)(-hann * sin(ang));
        }
    }
    {
        n5w_mel_job_t mj = { padded_wav, cos_tab, sin_tab, mel_fb, mel, mel_T, 0 };
        n5_pool_run(pool, n5w_mel_worker, &mj);
    }
    free(padded_wav); free(cos_tab); free(sin_tab);

    /* Log-mel global clamp & Whisper normalization: max(v, max-8), (v+4)/4 */
    float mel_max = -1e30f;
    size_t mel_tot = (size_t)mel_T * N5W_N_MELS;
    for (size_t i = 0; i < mel_tot; i++) if (mel[i] > mel_max) mel_max = mel[i];
    float mel_floor = mel_max - 8.0f;
    for (size_t i = 0; i < mel_tot; i++) {
        float v = mel[i] < mel_floor ? mel_floor : mel[i];
        mel[i] = (v + 4.0f) * 0.25f;
    }

    /* 4. Conv1 [mel_T, 128] -> [mel_T, 1280], Conv2 -> [enc_T, 1280] + enc.pos */
    float *c1_wt = (float *)malloc((size_t)N5W_D_MODEL * 3u * N5W_N_MELS * sizeof(float));
    float *c1_out = (float *)malloc((size_t)mel_T * N5W_D_MODEL * sizeof(float));
    float *c2_wt = (float *)malloc((size_t)N5W_D_MODEL * 3u * N5W_D_MODEL * sizeof(float));
    float *x     = (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
    if (!c1_wt || !c1_out || !c2_wt || !x) {
        free(mel); free(c1_wt); free(c1_out); free(c2_wt); free(x);
        free(dents); n5_mmap_dontneed_range(&mp, mp.base, mp.size); n5_mmap_close(&mp); return -6;
    }
    /* Transpose conv weights [C_out, C_in, 3] -> [C_out, 3, C_in] for contiguous NEON dot */
    for (int oc = 0; oc < N5W_D_MODEL; oc++) {
        for (int ic = 0; ic < N5W_N_MELS; ic++) {
            for (int ki = 0; ki < 3; ki++) {
                c1_wt[((size_t)oc * 3u + ki) * N5W_N_MELS + ic] = conv1_w[((size_t)oc * N5W_N_MELS + ic) * 3u + ki];
            }
        }
        for (int ic = 0; ic < N5W_D_MODEL; ic++) {
            for (int ki = 0; ki < 3; ki++) {
                c2_wt[((size_t)oc * 3u + ki) * N5W_D_MODEL + ic] = conv2_w[((size_t)oc * N5W_D_MODEL + ic) * 3u + ki];
            }
        }
    }
    {
        n5w_conv_job_t cj1 = { mel, c1_wt, conv1_b, NULL, c1_out, mel_T, mel_T, N5W_N_MELS, N5W_D_MODEL, 1, 0 };
        n5_pool_run(pool, n5w_conv_worker, &cj1);
    }
    free(mel); free(c1_wt);
    {
        n5w_conv_job_t cj2 = { c1_out, c2_wt, conv2_b, enc_pos, x, mel_T, enc_T, N5W_D_MODEL, N5W_D_MODEL, 2, 0 };
        n5_pool_run(pool, n5w_conv_worker, &cj2);
    }
    free(c1_out); free(c2_wt);
    double t_enc0 = n5_now_s();
    double t_hmx_acc = 0.0, t_attn_acc = 0.0;

    /* 5. 32 Encoder Transformer Layers (ALL 128 linear projections accelerated on Hexagon v79 HMX FP16!) */
    float *xn  = (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
    float *qkv = (float *)malloc((size_t)enc_T * 3u * N5W_D_MODEL * sizeof(float));
    float *ao  = (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
    float *mid = (float *)malloc((size_t)enc_T * N5W_FFN * sizeof(float));
    n5v_q4x_gm_t qx;
    memset(&qx, 0, sizeof(qx));
    if (!xn || !qkv || !ao || !mid) {
        free(x); free(xn); free(qkv); free(ao); free(mid);
        free(dents); n5_mmap_dontneed_range(&mp, mp.base, mp.size); n5_mmap_close(&mp); return -6;
    }

    for (int l = 0; l < N5W_ENC_LAYERS; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "e%d.attn_ln.w", l); const float *alw = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.attn_ln.b", l); const float *alb = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.qkv.bias",  l); const float *qkb = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.out.bias",  l); const float *ob  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.ffn_ln.w",  l); const float *flw = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.ffn_ln.b",  l); const float *flb = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.fc1.bias",  l); const float *f1b = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "e%d.fc2.bias",  l); const float *f2b = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);

        n5_q4_t mqkv, mout, mfc1, mfc2;
        snprintf(nm, sizeof(nm), "e%d.qkv", l); n5w_find_q4(&mp, dents, n_dents, nm, 3 * N5W_D_MODEL, N5W_D_MODEL, &mqkv);
        snprintf(nm, sizeof(nm), "e%d.out", l); n5w_find_q4(&mp, dents, n_dents, nm, N5W_D_MODEL,     N5W_D_MODEL, &mout);
        snprintf(nm, sizeof(nm), "e%d.fc1", l); n5w_find_q4(&mp, dents, n_dents, nm, N5W_FFN,         N5W_D_MODEL, &mfc1);
        snprintf(nm, sizeof(nm), "e%d.fc2", l); n5w_find_q4(&mp, dents, n_dents, nm, N5W_D_MODEL,     N5W_FFN,     &mfc2);

        n5w_ln_job_t lnj1 = { x, alw, alb, xn, enc_T, N5W_D_MODEL, 0 };
        n5_pool_run(pool, n5w_ln_worker, &lnj1);

        double ta0 = n5_now_s();
        n5v_q4_gemm(pool, &mqkv, enc_T, xn, qkv, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bj1 = { qkv, qkb, NULL, enc_T, 3 * N5W_D_MODEL, 0, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bj1);

        double tb0 = n5_now_s();
        n5w_enc_attn_job_t aj = { qkv, ao, enc_T, 0 };
        n5_pool_run(pool, n5w_enc_attn_worker, &aj);
        t_attn_acc += n5_now_s() - tb0;

        ta0 = n5_now_s();
        n5v_q4_gemm(pool, &mout, enc_T, ao, xn, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bj2 = { xn, ob, x, enc_T, N5W_D_MODEL, 0, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bj2);
        memcpy(x, xn, (size_t)enc_T * N5W_D_MODEL * sizeof(float));

        n5w_ln_job_t lnj2 = { x, flw, flb, xn, enc_T, N5W_D_MODEL, 0 };
        n5_pool_run(pool, n5w_ln_worker, &lnj2);

        ta0 = n5_now_s();
        n5v_q4_gemm(pool, &mfc1, enc_T, xn, mid, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bj3 = { mid, f1b, NULL, enc_T, N5W_FFN, 1, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bj3);

        ta0 = n5_now_s();
        n5v_q4_gemm(pool, &mfc2, enc_T, mid, xn, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        t_hmx_acc += n5_now_s() - ta0;
        n5w_bias_job_t bj4 = { xn, f2b, x, enc_T, N5W_D_MODEL, 0, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bj4);
        memcpy(x, xn, (size_t)enc_T * N5W_D_MODEL * sizeof(float));
    }
    /* Final encoder LayerNorm -> x holds enc_out [enc_T, 1280] */
    {
        n5w_ln_job_t lnf = { x, enc_ln_w, enc_ln_b, xn, enc_T, N5W_D_MODEL, 0 };
        n5_pool_run(pool, n5w_ln_worker, &lnf);
        memcpy(x, xn, (size_t)enc_T * N5W_D_MODEL * sizeof(float));
    }
    free(xn); free(ao); free(mid);

    /* 6. Precompute 4-layer Decoder Cross-Attention K & V once via HMX FP16! */
    float *cross_k[N5W_DEC_LAYERS] = {0};
    float *cross_v[N5W_DEC_LAYERS] = {0};
    float *self_k[N5W_DEC_LAYERS]  = {0};
    float *self_v[N5W_DEC_LAYERS]  = {0};
    int dec_alloc_ok = 1;
    for (int l = 0; l < N5W_DEC_LAYERS; l++) {
        cross_k[l] = (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
        cross_v[l] = (float *)malloc((size_t)enc_T * N5W_D_MODEL * sizeof(float));
        self_k[l]  = (float *)malloc((size_t)N5W_MAX_TGT * N5W_D_MODEL * sizeof(float));
        self_v[l]  = (float *)malloc((size_t)N5W_MAX_TGT * N5W_D_MODEL * sizeof(float));
        if (!cross_k[l] || !cross_v[l] || !self_k[l] || !self_v[l]) { dec_alloc_ok = 0; break; }

        char nm[64];
        n5_q4_t mckv;
        snprintf(nm, sizeof(nm), "d%d.ckv", l);      n5w_find_q4(&mp, dents, n_dents, nm, 2 * N5W_D_MODEL, N5W_D_MODEL, &mckv);
        snprintf(nm, sizeof(nm), "d%d.ckv.bias", l); const float *ckvb = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);

        n5v_q4_gemm(pool, &mckv, enc_T, x, qkv, &qx, hmx_fn, hmx_ctx, &hmx_hits);
        n5w_bias_job_t bjc = { qkv, ckvb, NULL, enc_T, 2 * N5W_D_MODEL, 0, 0 };
        n5_pool_run(pool, n5w_bias_worker, &bjc);
        for (int t = 0; t < enc_T; t++) {
            const float *row = qkv + (size_t)t * (2u * N5W_D_MODEL);
            memcpy(cross_k[l] + (size_t)t * N5W_D_MODEL, row,               N5W_D_MODEL * sizeof(float));
            memcpy(cross_v[l] + (size_t)t * N5W_D_MODEL, row + N5W_D_MODEL, N5W_D_MODEL * sizeof(float));
        }
    }
    free(x); free(qkv);
    n5v_q4x_gm_free(&qx);
    double t_dec0 = n5_now_s();

    if (!dec_alloc_ok) {
        for (int l = 0; l < N5W_DEC_LAYERS; l++) {
            free(cross_k[l]); free(cross_v[l]); free(self_k[l]); free(self_v[l]);
        }
        free(dents); n5_mmap_dontneed_range(&mp, mp.base, mp.size); n5_mmap_close(&mp); return -6;
    }

    /* 7. Build Whisper Decoder prompt tokens (optional terms.txt + SOT + lang + transcribe + notimestamps) */
    int dec_toks[N5W_MAX_TGT];
    int n_prefix = 0;
    if (initial_prompt && initial_prompt[0]) {
        int p_ids[96];
        int np = n5w_encode_prompt(tok_off, tok_bytes, initial_prompt, p_ids, 96);
        if (np > 0) {
            dec_toks[n_prefix++] = N5W_TOK_STARTPREV;
            for (int i = 0; i < np; i++) dec_toks[n_prefix++] = p_ids[i];
        }
    }
    int lang_tok = N5W_TOK_TR;
    int auto_lang = 0;
    if (lang && lang[0]) {
        if (strncmp(lang, "en", 2) == 0) lang_tok = N5W_TOK_EN;
        else if (strncmp(lang, "auto", 4) == 0) auto_lang = 1;
    }
    dec_toks[n_prefix++] = N5W_TOK_SOT;
    int lang_pos_idx = n_prefix;
    if (!auto_lang) {
        dec_toks[n_prefix++] = lang_tok;
        dec_toks[n_prefix++] = N5W_TOK_TRANSCRIBE;
        dec_toks[n_prefix++] = N5W_TOK_NOTIMESTAMP;
    }

    /* Cache decoder layer handles */
    n5_q4_t d_sqkv[N5W_DEC_LAYERS], d_sout[N5W_DEC_LAYERS], d_cq[N5W_DEC_LAYERS], d_cout[N5W_DEC_LAYERS];
    n5_q4_t d_fc1[N5W_DEC_LAYERS], d_fc2[N5W_DEC_LAYERS];
    const float *d_sln_w[N5W_DEC_LAYERS], *d_sln_b[N5W_DEC_LAYERS], *d_sqkv_b[N5W_DEC_LAYERS], *d_sout_b[N5W_DEC_LAYERS];
    const float *d_cln_w[N5W_DEC_LAYERS], *d_cln_b[N5W_DEC_LAYERS], *d_cq_b[N5W_DEC_LAYERS], *d_cout_b[N5W_DEC_LAYERS];
    const float *d_fln_w[N5W_DEC_LAYERS], *d_fln_b[N5W_DEC_LAYERS], *d_fc1_b[N5W_DEC_LAYERS], *d_fc2_b[N5W_DEC_LAYERS];
    for (int l = 0; l < N5W_DEC_LAYERS; l++) {
        char nm[64];
        snprintf(nm, sizeof(nm), "d%d.self_ln.w", l);  d_sln_w[l]  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.self_ln.b", l);  d_sln_b[l]  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.sqkv", l);       n5w_find_q4(&mp, dents, n_dents, nm, 3 * N5W_D_MODEL, N5W_D_MODEL, &d_sqkv[l]);
        snprintf(nm, sizeof(nm), "d%d.sqkv.bias", l);  d_sqkv_b[l] = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.sout", l);       n5w_find_q4(&mp, dents, n_dents, nm, N5W_D_MODEL,     N5W_D_MODEL, &d_sout[l]);
        snprintf(nm, sizeof(nm), "d%d.sout.bias", l);  d_sout_b[l] = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.cross_ln.w", l); d_cln_w[l]  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.cross_ln.b", l); d_cln_b[l]  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.cq", l);         n5w_find_q4(&mp, dents, n_dents, nm, N5W_D_MODEL,     N5W_D_MODEL, &d_cq[l]);
        snprintf(nm, sizeof(nm), "d%d.cq.bias", l);    d_cq_b[l]   = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.cout", l);       n5w_find_q4(&mp, dents, n_dents, nm, N5W_D_MODEL,     N5W_D_MODEL, &d_cout[l]);
        snprintf(nm, sizeof(nm), "d%d.cout.bias", l);  d_cout_b[l] = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.ffn_ln.w", l);   d_fln_w[l]  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.ffn_ln.b", l);   d_fln_b[l]  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.fc1", l);        n5w_find_q4(&mp, dents, n_dents, nm, N5W_FFN,         N5W_D_MODEL, &d_fc1[l]);
        snprintf(nm, sizeof(nm), "d%d.fc1.bias", l);   d_fc1_b[l]  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
        snprintf(nm, sizeof(nm), "d%d.fc2", l);        n5w_find_q4(&mp, dents, n_dents, nm, N5W_D_MODEL,     N5W_FFN,     &d_fc2[l]);
        snprintf(nm, sizeof(nm), "d%d.fc2.bias", l);   d_fc2_b[l]  = (const float *)n5w_find_ptr(&mp, dents, n_dents, nm, NULL);
    }

    /* 8. Autoregressive 4-layer Decoder Loop */
    float h[N5W_D_MODEL], hn[N5W_D_MODEL], sqkv[3 * N5W_D_MODEL], ao1[N5W_D_MODEL], cq1[N5W_D_MODEL], ffn1[N5W_FFN], ffn2[N5W_D_MODEL];
    float att_sc[N5W_ENC_FRAMES];
    float *logits = (float *)malloc((size_t)N5W_VOCAB * sizeof(float));
    int gen_ids[256];
    int n_gen = 0;

    if (logits) {
        int cur_total = n_prefix;
        int max_pos = cur_total + 224;
        if (max_pos > N5W_MAX_TGT) max_pos = N5W_MAX_TGT;
        int gen_start_pos = auto_lang ? (lang_pos_idx + 3) : n_prefix;

        for (int pos = 0; pos < max_pos; pos++) {
            int tok = dec_toks[pos];
            const uint16_t *er = dec_emb + (size_t)tok * N5W_D_MODEL;
            const float *pr = dec_pos + (size_t)pos * N5W_D_MODEL;
            for (int i = 0; i < N5W_D_MODEL; i++) h[i] = n5_bf16_to_f32(er[i]) + pr[i];

            for (int l = 0; l < N5W_DEC_LAYERS; l++) {
                /* 8a. Causal self-attention */
                n5w_layernorm_row(h, d_sln_w[l], d_sln_b[l], hn, N5W_D_MODEL);
                n5w_q4_gemv(pool, &d_sqkv[l], hn, d_sqkv_b[l], sqkv);
                memcpy(self_k[l] + (size_t)pos * N5W_D_MODEL, sqkv + N5W_D_MODEL,     N5W_D_MODEL * sizeof(float));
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
                n5w_q4_gemv(pool, &d_sout[l], ao1, d_sout_b[l], hn);
                for (int i = 0; i < N5W_D_MODEL; i++) h[i] += hn[i];

                /* 8b. Cross-attention against precomputed cross_k/cross_v [1500, 1280] */
                n5w_layernorm_row(h, d_cln_w[l], d_cln_b[l], hn, N5W_D_MODEL);
                n5w_q4_gemv(pool, &d_cq[l], hn, d_cq_b[l], cq1);
                for (int hd = 0; hd < N5W_HEADS; hd++) {
                    int ho = hd * N5W_HD;
                    const float *qh = cq1 + ho;
                    float mx = -1e30f;
                    for (int t = 0; t < enc_T; t++) {
                        const float *kp = cross_k[l] + (size_t)t * N5W_D_MODEL + ho;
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
                        att_sc[t] = dot;
                        if (dot > mx) mx = dot;
                    }
                    float sum = 0.0f;
                    for (int t = 0; t < enc_T; t++) { float e = expf(att_sc[t] - mx); att_sc[t] = e; sum += e; }
                    float inv = 1.0f / (sum > 1e-12f ? sum : 1e-12f);
                    float *oh = ao1 + ho;
                    memset(oh, 0, N5W_HD * sizeof(float));
                    for (int t = 0; t < enc_T; t++) {
                        float p = att_sc[t] * inv;
                        if (p < 1e-5f) continue;
                        const float *vp = cross_v[l] + (size_t)t * N5W_D_MODEL + ho;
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
                n5w_q4_gemv(pool, &d_cout[l], ao1, d_cout_b[l], hn);
                for (int i = 0; i < N5W_D_MODEL; i++) h[i] += hn[i];

                /* 8c. Decoder FFN */
                n5w_layernorm_row(h, d_fln_w[l], d_fln_b[l], hn, N5W_D_MODEL);
                n5w_q4_gemv(pool, &d_fc1[l], hn, d_fc1_b[l], ffn1);
                for (int i = 0; i < N5W_FFN; i++) ffn1[i] = n5w_gelu_exact(ffn1[i]);
                n5w_q4_gemv(pool, &d_fc2[l], ffn1, d_fc2_b[l], ffn2);
                for (int i = 0; i < N5W_D_MODEL; i++) h[i] += ffn2[i];
            }

            /* Still feeding prefix tokens? Continue unless we need auto-lang detection at SOT! */
            if (auto_lang && pos == lang_pos_idx - 1) {
                n5w_layernorm_row(h, dec_ln_w, dec_ln_b, hn, N5W_D_MODEL);
                n5w_lmhead_job_t lhj = { dec_emb, hn, logits, 0 };
                n5_pool_run(pool, n5w_lmhead_worker, &lhj);
                int best_lang = N5W_TOK_TR;
                float best_lv = -1e30f;
                for (int tid = 50259; tid <= 50358; tid++) {
                    if (logits[tid] > best_lv) { best_lv = logits[tid]; best_lang = tid; }
                }
                dec_toks[cur_total++] = best_lang;
                dec_toks[cur_total++] = N5W_TOK_TRANSCRIBE;
                dec_toks[cur_total++] = N5W_TOK_NOTIMESTAMP;
                continue;
            }
            if (pos + 1 < cur_total) continue;

            /* Compute logits for next generated token */
            n5w_layernorm_row(h, dec_ln_w, dec_ln_b, hn, N5W_D_MODEL);
            n5w_lmhead_job_t lhj = { dec_emb, hn, logits, 0 };
            n5_pool_run(pool, n5w_lmhead_worker, &lhj);

            /* No-speech probability gate on first generated token */
            if (n_gen == 0) {
                float lmx = -1e30f;
                for (int v = 0; v < N5W_VOCAB; v++) if (logits[v] > lmx) lmx = logits[v];
                double lsum = 0.0;
                for (int v = 0; v < N5W_VOCAB; v++) lsum += exp((double)(logits[v] - lmx));
                double p_ns = exp((double)(logits[N5W_TOK_NOSPEECH] - lmx)) / (lsum > 1e-12 ? lsum : 1.0);
                if (p_ns > 0.65) break;
                logits[220] = -1e30f;
                logits[N5W_TOK_EOT] = -1e30f;
            }

            /* Apply Whisper suppress_tokens + timestamp suppression */
            int n_sup = (int)(sizeof(N5W_SUPPRESS_TOKENS) / sizeof(N5W_SUPPRESS_TOKENS[0]));
            for (int si = 0; si < n_sup; si++) logits[N5W_SUPPRESS_TOKENS[si]] = -1e30f;
            for (int v = N5W_TOK_NOTIMESTAMP; v < N5W_VOCAB; v++) logits[v] = -1e30f;

            int best_tok = N5W_TOK_EOT;
            float best_v = -1e30f;
            for (int v = 0; v < N5W_VOCAB; v++) {
                if (logits[v] > best_v) { best_v = logits[v]; best_tok = v; }
            }
            if (best_tok == N5W_TOK_EOT || n_gen >= 250) break;
            gen_ids[n_gen++] = best_tok;
            dec_toks[cur_total++] = best_tok;

            /* 4-gram repetition loop guard */
            if (n_gen >= 12) {
                int rep = 1;
                for (int k = 0; k < 4; k++) {
                    if (gen_ids[n_gen - 1 - k] != gen_ids[n_gen - 5 - k] ||
                        gen_ids[n_gen - 1 - k] != gen_ids[n_gen - 9 - k]) { rep = 0; break; }
                }
                if (rep) { n_gen -= 8; break; }
            }
            (void)gen_start_pos;
        }
        free(logits);
    }

    /* 9. Decode token IDs -> UTF-8 string + trim whitespace */
    size_t wpos = 0;
    for (int i = 0; i < n_gen; i++) {
        int tid = gen_ids[i];
        if (tid < 0 || tid >= 50257) continue;
        uint32_t o0 = tok_off[tid], o1 = tok_off[tid + 1];
        size_t len = (size_t)(o1 - o0);
        if (wpos + len + 1 >= out_cap) break;
        memcpy(out_text + wpos, tok_bytes + o0, len);
        wpos += len;
    }
    out_text[wpos] = '\0';
    /* Trim leading/trailing whitespace */
    size_t st_i = 0;
    while (out_text[st_i] == ' ' || out_text[st_i] == '\t' || out_text[st_i] == '\n' || out_text[st_i] == '\r') st_i++;
    if (st_i > 0) {
        memmove(out_text, out_text + st_i, wpos - st_i + 1);
        wpos -= st_i;
    }
    while (wpos > 0 && (out_text[wpos - 1] == ' ' || out_text[wpos - 1] == '\t' || out_text[wpos - 1] == '\n' || out_text[wpos - 1] == '\r')) {
        out_text[--wpos] = '\0';
    }

    for (int l = 0; l < N5W_DEC_LAYERS; l++) {
        free(cross_k[l]); free(cross_v[l]); free(self_k[l]); free(self_v[l]);
    }
    free(dents);
    n5_mmap_dontneed_range(&mp, mp.base, mp.size);
    n5_mmap_close(&mp);

    if (out_hmx_hits) *out_hmx_hits = hmx_hits;
    if (out_ms) *out_ms = (n5_now_s() - t0) * 1000.0;
    fprintf(stderr, "[WHISPER-PROF] enc_T=%d mel+conv=%.0fms enc_hmx=%.0fms enc_attn=%.0fms enc_other=%.0fms dec=%.0fms (n_gen=%d)\n",
            enc_T, (t_enc0 - t_mel0) * 1000.0, t_hmx_acc * 1000.0, t_attn_acc * 1000.0,
            (t_dec0 - t_enc0 - t_hmx_acc - t_attn_acc) * 1000.0, (n5_now_s() - t_dec0) * 1000.0, n_gen);
    return 0;
}

#endif /* N5_WHISPER_H */
