/*
 * qwen4_dflash2.h — Clean-room MIT implementation of DFlash-2 parallel
 * block-diffusion speculative drafter for hexagon-qwen4.
 *
 * Reads DF2P v2 weight packs (TileQ4_0_4r 4-row Q4_0 tiles + FP32 norms/kernels)
 * via zero-copy mmap, maintains a 5-layer sliding FP16 context KV ring fed from
 * target-model hidden taps, runs single-pass parallel block drafting with
 * ARM64 DOTPROD 4-row batched GEMM, and scores draft positions via the host
 * engine's zero-copy 65K bilingual Dual-Chip shortlist LM head.
 */
#ifndef QWEN4_DFLASH2_H
#define QWEN4_DFLASH2_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define Q4_DF2_MAX_LAYERS 8
#define Q4_DF2_MAX_TAPS   8
#define Q4_DF2_MAX_BLOCK  8
#define Q4_DF2_Q8_BLK     32

typedef struct __attribute__((packed)) {
    uint16_t d[4];
    uint8_t  qs[64]; /* 4 rows x 16 bytes, each standard GGML Q4_0 split lo/hi */
} q4_df2_tile_q4_t;

typedef struct {
    const q4_df2_tile_q4_t *tiles;
    int rows;
    int cols;
    int nb_k; /* cols / 32 */
} q4_df2_mat_t;

typedef struct {
    float  d;
    int8_t q[32];
} q4_df2_q8_blk_t;

typedef struct {
    const float *input_ln;       /* [hidden] */
    const float *post_ln;        /* [hidden] */
    const float *attn_conv_base; /* [4 * hidden] */
    const float *mlp_conv_base;  /* [4 * hidden] */
    q4_df2_mat_t attn_conv_kp;   /* [4 * (hidden/conv_group), hidden] */
    q4_df2_mat_t mlp_conv_kp;    /* [4 * (hidden/conv_group), hidden] */
    q4_df2_mat_t q_proj;         /* [heads*head_dim, hidden] */
    q4_df2_mat_t k_proj;         /* [kv_heads*head_dim, hidden] */
    q4_df2_mat_t v_proj;         /* [kv_heads*head_dim, hidden] */
    q4_df2_mat_t o_proj;         /* [hidden, heads*head_dim] */
    const float *q_norm;         /* [head_dim] */
    const float *k_norm;         /* [head_dim] */
    q4_df2_mat_t gate_proj;      /* [inter, hidden] */
    q4_df2_mat_t up_proj;        /* [inter, hidden] */
    q4_df2_mat_t down_proj;      /* [hidden, inter] */
} q4_df2_layer_t;

typedef struct {
    int enabled;
    void  *mmap_base;
    size_t mmap_size;
    int    mmap_fd;

    int   hidden;
    int   layers;
    int   heads;
    int   kv_heads;
    int   head_dim;
    int   inter;
    int   window;
    int   block;
    int   conv_group;
    int   mask_token;
    int   n_taps;
    int   taps[Q4_DF2_MAX_TAPS];
    float rope_theta;
    float eps;

    q4_df2_mat_t    fc;          /* [hidden, n_taps * hidden] */
    const float    *hidden_norm; /* [hidden] */
    const float    *norm;        /* [hidden] */
    const uint32_t *shortlist_ids;
    int             shortlist_n;
    q4_df2_layer_t  layer[Q4_DF2_MAX_LAYERS];

    /* Sliding FP16 context KV ring per layer: [window * kv_heads * head_dim] */
    uint16_t *k_ring[Q4_DF2_MAX_LAYERS];
    uint16_t *v_ring[Q4_DF2_MAX_LAYERS];
    int       ctx_len;

    /* Precomputed RoPE inverse frequencies [head_dim / 2] */
    float *inv_freq;

    /* Preallocated draft scratch buffers (zero malloc per decode round) */
    float *scr_x;        /* [Q4_DF2_MAX_BLOCK * hidden] */
    float *scr_xn;       /* [Q4_DF2_MAX_BLOCK * hidden] */
    float *scr_pre;      /* [Q4_DF2_MAX_BLOCK * hidden] */
    float *scr_kp;       /* [Q4_DF2_MAX_BLOCK * 4 * (hidden/conv_group)] */
    float *scr_q;        /* [Q4_DF2_MAX_BLOCK * heads * head_dim] */
    float *scr_k;        /* [Q4_DF2_MAX_BLOCK * kv_heads * head_dim] */
    float *scr_v;        /* [Q4_DF2_MAX_BLOCK * kv_heads * head_dim] */
    float *scr_attn;     /* [Q4_DF2_MAX_BLOCK * heads * head_dim] */
    float *scr_sub;      /* [Q4_DF2_MAX_BLOCK * hidden] */
    float *scr_mlp;      /* [Q4_DF2_MAX_BLOCK * inter] */
    float *scr_ctx_h;    /* [Q4_DF2_MAX_BLOCK * hidden] */
    q4_df2_q8_blk_t *scr_q8; /* [Q4_DF2_MAX_BLOCK * max_k_blocks] */

    /* Runtime policy */
    int   max_k;         /* max drafts per round (default 3 -> B=4 verify) */
    float conf_thresh;   /* dynamic early stop on Top-1 softmax prob (default 0.35) */

    /* Telemetry */
    int    rounds;
    int    total_drafted;
    int    total_accepted;
    int    pos_drafted[Q4_DF2_MAX_BLOCK];
    int    pos_accepted[Q4_DF2_MAX_BLOCK];
    double draft_s;
    double ctx_s;
    double head_s;
} q4_df2_t;

/* Portable IEEE-754 FP16 <-> FP32 helpers */
static inline float q4_df2_f16_to_f32(uint16_t h) {
#if defined(__aarch64__)
    __fp16 fh;
    memcpy(&fh, &h, sizeof(fh));
    return (float)fh;
#else
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            u = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
#endif
}

static inline uint16_t q4_df2_f32_to_f16(float x) {
#if defined(__aarch64__)
    __fp16 fh = (__fp16)x;
    uint16_t h;
    memcpy(&h, &fh, sizeof(h));
    return h;
#else
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t  e = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        return (uint16_t)(s | (m >> shift));
    }
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
#endif
}

static inline void q4_df2_rmsnorm(const float *x, const float *w, int n, float eps, float *y) {
    float ss = 0.0f;
#if defined(__aarch64__)
    float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t v0 = vld1q_f32(x + i);
        float32x4_t v1 = vld1q_f32(x + i + 4);
        vs0 = vfmaq_f32(vs0, v0, v0);
        vs1 = vfmaq_f32(vs1, v1, v1);
    }
    ss = vaddvq_f32(vaddq_f32(vs0, vs1));
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(y + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vinv), vld1q_f32(w + i)));
        vst1q_f32(y + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w + i + 4)));
    }
    for (; i < n; i++) y[i] = x[i] * inv * w[i];
#else
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
#endif
}

static inline void q4_df2_rope_neox(float *vec, int n_heads, int head_dim, int pos, const float *inv_freq) {
    const int half = head_dim >> 1;
    float cos_t[128], sin_t[128];
    const float pf = (float)pos;
    for (int i = 0; i < half; i++) {
        float ang = pf * inv_freq[i];
        cos_t[i] = cosf(ang);
        sin_t[i] = sinf(ang);
    }
    for (int h = 0; h < n_heads; h++) {
        float *v0 = vec + (size_t)h * head_dim;
        float *v1 = v0 + half;
        for (int i = 0; i < half; i++) {
            float a = v0[i], b = v1[i];
            float c = cos_t[i], s = sin_t[i];
            v0[i] = a * c - b * s;
            v1[i] = b * c + a * s;
        }
    }
}

static inline void q4_df2_quantize_q8(const float *x, int K, q4_df2_q8_blk_t *out) {
    const int nb = K / 32;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 32;
        float amax = 0.0f;
#if defined(__aarch64__)
        float32x4_t vm0 = vdupq_n_f32(0.0f), vm1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 32; j += 8) {
            vm0 = vmaxq_f32(vm0, vabsq_f32(vld1q_f32(xb + j)));
            vm1 = vmaxq_f32(vm1, vabsq_f32(vld1q_f32(xb + j + 4)));
        }
        amax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#else
        for (int j = 0; j < 32; j++) {
            float a = fabsf(xb[j]);
            if (a > amax) amax = a;
        }
#endif
        if (amax == 0.0f) {
            out[b].d = 0.0f;
            memset(out[b].q, 0, 32);
        } else {
            float d = amax / 127.0f;
            float inv = 127.0f / amax;
            out[b].d = d;
#if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv);
            for (int j = 0; j < 32; j += 16) {
                int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j),      vinv));
                int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 4),  vinv));
                int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 8),  vinv));
                int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 12), vinv));
                int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                vst1q_s8(out[b].q + j, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
            }
#else
            for (int j = 0; j < 32; j++) {
                int v = (int)lrintf(xb[j] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                out[b].q[j] = (int8_t)v;
            }
#endif
        }
    }
}

/* Single-read 4-row x B-token TileQ4_0_4r x Q8_0 dot product kernel */
static inline void q4_df2_dot4r_batch(const q4_df2_tile_q4_t *tiles, int nb_k,
                                      const q4_df2_q8_blk_t *xq_all, int B,
                                      float out_4r[Q4_DF2_MAX_BLOCK][4]) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    float32x4_t acc[Q4_DF2_MAX_BLOCK];
    for (int b = 0; b < B; b++) acc[b] = vdupq_n_f32(0.0f);
    const uint8x16_t vmask = vdupq_n_u8(0x0F);
    const int8x16_t  v8    = vdupq_n_s8(8);
    const int32x4_t  vz    = vdupq_n_s32(0);

    for (int kb = 0; kb < nb_k; kb++) {
        const q4_df2_tile_q4_t *t = tiles + kb;
        float16x4_t dh;
        memcpy(&dh, t->d, sizeof(dh));
        float32x4_t vd = vcvt_f32_f16(dh);

        uint8x16_t r0 = vld1q_u8(t->qs + 0);
        uint8x16_t r1 = vld1q_u8(t->qs + 16);
        uint8x16_t r2 = vld1q_u8(t->qs + 32);
        uint8x16_t r3 = vld1q_u8(t->qs + 48);

        int8x16_t w0_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r0, vmask)), v8);
        int8x16_t w0_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)),   v8);
        int8x16_t w1_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r1, vmask)), v8);
        int8x16_t w1_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)),   v8);
        int8x16_t w2_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r2, vmask)), v8);
        int8x16_t w2_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r2, 4)),   v8);
        int8x16_t w3_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(r3, vmask)), v8);
        int8x16_t w3_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r3, 4)),   v8);

        for (int b = 0; b < B; b++) {
            const q4_df2_q8_blk_t *xb = xq_all + (size_t)b * nb_k + kb;
            int8x16_t xlo = vld1q_s8(xb->q);
            int8x16_t xhi = vld1q_s8(xb->q + 16);
            int32x4_t p0 = vdotq_s32(vdotq_s32(vz, w0_lo, xlo), w0_hi, xhi);
            int32x4_t p1 = vdotq_s32(vdotq_s32(vz, w1_lo, xlo), w1_hi, xhi);
            int32x4_t p2 = vdotq_s32(vdotq_s32(vz, w2_lo, xlo), w2_hi, xhi);
            int32x4_t p3 = vdotq_s32(vdotq_s32(vz, w3_lo, xlo), w3_hi, xhi);
            int32x4_t p01 = vpaddq_s32(p0, p1);
            int32x4_t p23 = vpaddq_s32(p2, p3);
            int32x4_t sum4 = vpaddq_s32(p01, p23);
            acc[b] = vfmaq_f32(acc[b], vmulq_n_f32(vd, xb->d), vcvtq_f32_s32(sum4));
        }
    }
    for (int b = 0; b < B; b++) vst1q_f32(out_4r[b], acc[b]);
#else
    for (int b = 0; b < B; b++) {
        out_4r[b][0] = out_4r[b][1] = out_4r[b][2] = out_4r[b][3] = 0.0f;
    }
    for (int kb = 0; kb < nb_k; kb++) {
        const q4_df2_tile_q4_t *t = tiles + kb;
        float dw[4];
        for (int r = 0; r < 4; r++) dw[r] = q4_df2_f16_to_f32(t->d[r]);
        for (int b = 0; b < B; b++) {
            const q4_df2_q8_blk_t *xb = xq_all + (size_t)b * nb_k + kb;
            const float xd = xb->d;
            for (int r = 0; r < 4; r++) {
                const uint8_t *qr = t->qs + r * 16;
                int32_t dot = 0;
                for (int j = 0; j < 16; j++) {
                    int wlo = (int)(qr[j] & 0x0F) - 8;
                    int whi = (int)(qr[j] >> 4)   - 8;
                    dot += wlo * (int)xb->q[j] + whi * (int)xb->q[j + 16];
                }
                out_4r[b][r] += (dw[r] * xd) * (float)dot;
            }
        }
    }
#endif
}

/* ---------------- Threaded GEMM & Fused Sublayer Workers ---------------- */
typedef struct {
    q4_df2_mat_t mat;
    const q4_df2_q8_blk_t *xq;
    float *y;
    int B;
} q4_df2_gemm_ctx_t;

static void q4_df2_gemm_worker(int tid, int nt, void *vctx) {
    const q4_df2_gemm_ctx_t *c = (const q4_df2_gemm_ctx_t *)vctx;
    const int n_rg = c->mat.rows >> 2;
    const int rg0 = (n_rg * tid) / nt;
    const int rg1 = (n_rg * (tid + 1)) / nt;
    const int M = c->mat.rows;
    const int nb_k = c->mat.nb_k;
    const int B = c->B;
    float tmp[Q4_DF2_MAX_BLOCK][4];
    for (int rg = rg0; rg < rg1; rg++) {
        q4_df2_dot4r_batch(c->mat.tiles + (size_t)rg * nb_k, nb_k, c->xq, B, tmp);
        const int r0 = rg << 2;
        for (int b = 0; b < B; b++) {
            float *yb = c->y + (size_t)b * M + r0;
            yb[0] = tmp[b][0]; yb[1] = tmp[b][1]; yb[2] = tmp[b][2]; yb[3] = tmp[b][3];
        }
    }
}

typedef struct {
    q4_df2_mat_t q_mat, k_mat, v_mat;
    const q4_df2_q8_blk_t *xq;
    float *q_out, *k_out, *v_out;
    int B;
} q4_df2_qkv_ctx_t;

static void q4_df2_qkv_worker(int tid, int nt, void *vctx) {
    const q4_df2_qkv_ctx_t *c = (const q4_df2_qkv_ctx_t *)vctx;
    const int rg_q = c->q_mat.rows >> 2;
    const int rg_k = c->k_mat.rows >> 2;
    const int rg_v = c->v_mat.rows >> 2;
    const int tot  = rg_q + rg_k + rg_v;
    const int j0 = (tot * tid) / nt;
    const int j1 = (tot * (tid + 1)) / nt;
    const int B = c->B;
    float tmp[Q4_DF2_MAX_BLOCK][4];
    for (int j = j0; j < j1; j++) {
        const q4_df2_mat_t *mat;
        float *dst;
        int rg;
        if (j < rg_q) {
            mat = &c->q_mat; dst = c->q_out; rg = j;
        } else if (j < rg_q + rg_k) {
            mat = &c->k_mat; dst = c->k_out; rg = j - rg_q;
        } else {
            mat = &c->v_mat; dst = c->v_out; rg = j - rg_q - rg_k;
        }
        q4_df2_dot4r_batch(mat->tiles + (size_t)rg * mat->nb_k, mat->nb_k, c->xq, B, tmp);
        const int r0 = rg << 2;
        for (int b = 0; b < B; b++) {
            float *yb = dst + (size_t)b * mat->rows + r0;
            yb[0] = tmp[b][0]; yb[1] = tmp[b][1]; yb[2] = tmp[b][2]; yb[3] = tmp[b][3];
        }
    }
}

typedef struct {
    q4_df2_mat_t gate, up;
    const q4_df2_q8_blk_t *xq;
    float *out; /* [B, inter] = SiLU(gate) * up */
    int B;
} q4_df2_swiglu_ctx_t;

static void q4_df2_swiglu_worker(int tid, int nt, void *vctx) {
    const q4_df2_swiglu_ctx_t *c = (const q4_df2_swiglu_ctx_t *)vctx;
    const int n_rg = c->gate.rows >> 2;
    const int rg0 = (n_rg * tid) / nt;
    const int rg1 = (n_rg * (tid + 1)) / nt;
    const int M = c->gate.rows;
    const int nb_k = c->gate.nb_k;
    const int B = c->B;
    float g4[Q4_DF2_MAX_BLOCK][4], u4[Q4_DF2_MAX_BLOCK][4];
    for (int rg = rg0; rg < rg1; rg++) {
        q4_df2_dot4r_batch(c->gate.tiles + (size_t)rg * nb_k, nb_k, c->xq, B, g4);
        q4_df2_dot4r_batch(c->up.tiles   + (size_t)rg * nb_k, nb_k, c->xq, B, u4);
        const int r0 = rg << 2;
        for (int b = 0; b < B; b++) {
            float *yb = c->out + (size_t)b * M + r0;
            for (int r = 0; r < 4; r++) {
                float gv = g4[b][r];
                yb[r] = (gv / (1.0f + expf(-gv))) * u4[b][r];
            }
        }
    }
}

typedef struct {
    const q4_df2_t *df;
    int layer;
    int B;
    int ctx_count;  /* number of valid entries in ring (<= window) */
    int ctx_start;  /* starting slot in ring */
    const float *q_all; /* [B, heads * head_dim] */
    const float *k_blk; /* [B, kv_heads * head_dim] */
    const float *v_blk; /* [B, kv_heads * head_dim] */
    float *out_all;     /* [B, heads * head_dim] */
} q4_df2_attn_ctx_t;

static void q4_df2_attn_worker(int tid, int nt, void *vctx) {
    const q4_df2_attn_ctx_t *c = (const q4_df2_attn_ctx_t *)vctx;
    const q4_df2_t *df = c->df;
    const int H  = df->heads;
    const int KH = df->kv_heads;
    const int HD = df->head_dim;
    const int G  = H / KH;
    const int B  = c->B;
    const int W  = df->window;
    const int n_ctx = c->ctx_count;
    const int kv_stride = KH * HD;
    const float scale = 1.0f / sqrtf((float)HD);
    const uint16_t *k_ring = df->k_ring[c->layer];
    const uint16_t *v_ring = df->v_ring[c->layer];

    const int h0 = (H * tid) / nt;
    const int h1 = (H * (tid + 1)) / nt;

    for (int h = h0; h < h1; h++) {
        const int kvh = h / G;
        for (int b = 0; b < B; b++) {
            const float *qh = c->q_all + (size_t)b * H * HD + (size_t)h * HD;
            float *oh = c->out_all + (size_t)b * H * HD + (size_t)h * HD;
            float acc[256]; /* HD == 128 */
            memset(acc, 0, (size_t)HD * sizeof(float));
            float m_max = -1e30f;
            float l_sum = 0.0f;

            /* 1. Attend over sliding context ring [0 .. n_ctx - 1] */
            for (int ci = 0; ci < n_ctx; ci++) {
                int slot = c->ctx_start + ci;
                if (slot >= W) slot -= W;
                const uint16_t *kh16 = k_ring + (size_t)slot * kv_stride + (size_t)kvh * HD;
                const uint16_t *vh16 = v_ring + (size_t)slot * kv_stride + (size_t)kvh * HD;
                float dot = 0.0f;
#if defined(__aarch64__)
                float32x4_t vd0 = vdupq_n_f32(0.0f), vd1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < HD; d += 8) {
                    float16x8_t k8 = vld1q_f16((const __fp16 *)(kh16 + d));
                    vd0 = vfmaq_f32(vd0, vld1q_f32(qh + d),     vcvt_f32_f16(vget_low_f16(k8)));
                    vd1 = vfmaq_f32(vd1, vld1q_f32(qh + d + 4), vcvt_f32_f16(vget_high_f16(k8)));
                }
                dot = vaddvq_f32(vaddq_f32(vd0, vd1)) * scale;
#else
                for (int d = 0; d < HD; d++) dot += qh[d] * q4_df2_f16_to_f32(kh16[d]);
                dot *= scale;
#endif
                float new_max = (dot > m_max) ? dot : m_max;
                float alpha = expf(m_max - new_max);
                float w     = expf(dot - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
#if defined(__aarch64__)
                float32x4_t va = vdupq_n_f32(alpha), vw = vdupq_n_f32(w);
                for (int d = 0; d < HD; d += 8) {
                    float16x8_t v8 = vld1q_f16((const __fp16 *)(vh16 + d));
                    float32x4_t a0 = vfmaq_f32(vmulq_f32(vld1q_f32(acc + d),     va), vw, vcvt_f32_f16(vget_low_f16(v8)));
                    float32x4_t a1 = vfmaq_f32(vmulq_f32(vld1q_f32(acc + d + 4), va), vw, vcvt_f32_f16(vget_high_f16(v8)));
                    vst1q_f32(acc + d, a0);
                    vst1q_f32(acc + d + 4, a1);
                }
#else
                for (int d = 0; d < HD; d++) acc[d] = acc[d] * alpha + w * q4_df2_f16_to_f32(vh16[d]);
#endif
            }

            /* 2. Full bidirectional attention over current draft block [0 .. B - 1] */
            for (int j = 0; j < B; j++) {
                const float *kh = c->k_blk + (size_t)j * kv_stride + (size_t)kvh * HD;
                const float *vh = c->v_blk + (size_t)j * kv_stride + (size_t)kvh * HD;
                float dot = 0.0f;
#if defined(__aarch64__)
                float32x4_t vd0 = vdupq_n_f32(0.0f), vd1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < HD; d += 8) {
                    vd0 = vfmaq_f32(vd0, vld1q_f32(qh + d),     vld1q_f32(kh + d));
                    vd1 = vfmaq_f32(vd1, vld1q_f32(qh + d + 4), vld1q_f32(kh + d + 4));
                }
                dot = vaddvq_f32(vaddq_f32(vd0, vd1)) * scale;
#else
                for (int d = 0; d < HD; d++) dot += qh[d] * kh[d];
                dot *= scale;
#endif
                float new_max = (dot > m_max) ? dot : m_max;
                float alpha = expf(m_max - new_max);
                float w     = expf(dot - new_max);
                l_sum = l_sum * alpha + w;
                m_max = new_max;
#if defined(__aarch64__)
                float32x4_t va = vdupq_n_f32(alpha), vw = vdupq_n_f32(w);
                for (int d = 0; d < HD; d += 8) {
                    vst1q_f32(acc + d,     vfmaq_f32(vmulq_f32(vld1q_f32(acc + d),     va), vw, vld1q_f32(vh + d)));
                    vst1q_f32(acc + d + 4, vfmaq_f32(vmulq_f32(vld1q_f32(acc + d + 4), va), vw, vld1q_f32(vh + d + 4)));
                }
#else
                for (int d = 0; d < HD; d++) acc[d] = acc[d] * alpha + w * vh[d];
#endif
            }

            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            for (int d = 0; d < HD; d++) oh[d] = acc[d] * inv_l;
        }
    }
}

/* Two-tap grouped dynamic causal convolution (pre-sublayer and post-sublayer) */
static inline void q4_df2_conv_pre(const float *x, const float *base, const float *kp,
                                   int B, int H, int cg, float *out) {
    const int ng = H / cg;
    const int kp_stride = 4 * ng;
    const float *b0 = base;
    const float *b1 = base + H;
    for (int t = 0; t < B; t++) {
        const float *xt  = x + (size_t)t * H;
        const float *xp  = (t > 0) ? (x + (size_t)(t - 1) * H) : NULL;
        const float *k0p = kp + (size_t)t * kp_stride;
        const float *k1p = k0p + ng;
        float *ot = out + (size_t)t * H;
        for (int g = 0; g < ng; g++) {
            float d0 = k0p[g], d1 = k1p[g];
            int c0 = g * cg;
            if (xp) {
                for (int c = c0; c < c0 + cg; c++) {
                    ot[c] = (b0[c] + d0) * xt[c] + (b1[c] + d1) * xp[c];
                }
            } else {
                for (int c = c0; c < c0 + cg; c++) {
                    ot[c] = (b0[c] + d0) * xt[c];
                }
            }
        }
    }
}

static inline void q4_df2_conv_post_add(float *resid, const float *sub, const float *base,
                                        const float *kp, int B, int H, int cg) {
    const int ng = H / cg;
    const int kp_stride = 4 * ng;
    const float *b2 = base + 2 * H;
    const float *b3 = base + 3 * H;
    for (int t = 0; t < B; t++) {
        const float *st  = sub + (size_t)t * H;
        const float *sp  = (t > 0) ? (sub + (size_t)(t - 1) * H) : NULL;
        const float *k2p = kp + (size_t)t * kp_stride + 2 * ng;
        const float *k3p = k2p + ng;
        float *rt = resid + (size_t)t * H;
        for (int g = 0; g < ng; g++) {
            float d2 = k2p[g], d3 = k3p[g];
            int c0 = g * cg;
            if (sp) {
                for (int c = c0; c < c0 + cg; c++) {
                    rt[c] += (b2[c] + d2) * st[c] + (b3[c] + d3) * sp[c];
                }
            } else {
                for (int c = c0; c < c0 + cg; c++) {
                    rt[c] += (b2[c] + d2) * st[c];
                }
            }
        }
    }
}

/* ---------------- Loader & Lifecycle ---------------- */
static void q4_df2_free(q4_df2_t *df) {
    if (!df) return;
    for (int l = 0; l < Q4_DF2_MAX_LAYERS; l++) {
        free(df->k_ring[l]);
        free(df->v_ring[l]);
    }
    free(df->inv_freq);
    free(df->scr_x); free(df->scr_xn); free(df->scr_pre); free(df->scr_kp);
    free(df->scr_q); free(df->scr_k);  free(df->scr_v);   free(df->scr_attn);
    free(df->scr_sub); free(df->scr_mlp); free(df->scr_ctx_h); free(df->scr_q8);
    if (df->mmap_base && df->mmap_base != MAP_FAILED) munmap(df->mmap_base, df->mmap_size);
    if (df->mmap_fd >= 0) close(df->mmap_fd);
    memset(df, 0, sizeof(*df));
    df->mmap_fd = -1;
}

static void q4_df2_reset(q4_df2_t *df) {
    if (!df || !df->enabled) return;
    df->ctx_len = 0;
}

static int q4_df2_load(q4_df2_t *df, const char *path) {
    memset(df, 0, sizeof(*df));
    df->mmap_fd = -1;
    df->max_k = 3;
    df->conf_thresh = 0.35f;

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[DFlash2] Cannot open %s\n", path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        close(fd);
        fprintf(stderr, "[DFlash2] Invalid file size for %s\n", path);
        return -1;
    }
    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        fprintf(stderr, "[DFlash2] mmap failed for %s\n", path);
        return -1;
    }
    df->mmap_fd = fd;
    df->mmap_base = base;
    df->mmap_size = (size_t)st.st_size;
#ifdef MADV_WILLNEED
    madvise(base, df->mmap_size, MADV_WILLNEED);
#endif

    const uint8_t *p = (const uint8_t *)base;
    if (memcmp(p, "DF2P", 4) != 0) {
        fprintf(stderr, "[DFlash2] Bad magic (expected DF2P)\n");
        q4_df2_free(df);
        return -1;
    }
    uint32_t ver = 0, idx_len = 0;
    memcpy(&ver, p + 4, 4);
    memcpy(&idx_len, p + 8, 4);
    if (ver != 2 || 12u + (size_t)idx_len > df->mmap_size) {
        fprintf(stderr, "[DFlash2] Unsupported DF2P version=%u or bad idx_len=%u\n", ver, idx_len);
        q4_df2_free(df);
        return -1;
    }

    const uint8_t *data_base = p + 12 + idx_len;
    const size_t data_avail = df->mmap_size - (12 + (size_t)idx_len);

    char *idx = (char *)malloc((size_t)idx_len + 1);
    if (!idx) { q4_df2_free(df); return -1; }
    memcpy(idx, p + 12, idx_len);
    idx[idx_len] = '\0';

    char *saveptr = NULL;
    for (char *line = strtok_r(idx, "\n", &saveptr); line; line = strtok_r(NULL, "\n", &saveptr)) {
        if (strncmp(line, "cfg ", 4) == 0) {
            char key[64], val[128];
            if (sscanf(line + 4, "%63s %127s", key, val) == 2) {
                if      (strcmp(key, "hidden") == 0)     df->hidden = atoi(val);
                else if (strcmp(key, "layers") == 0)     df->layers = atoi(val);
                else if (strcmp(key, "heads") == 0)      df->heads = atoi(val);
                else if (strcmp(key, "kv_heads") == 0)   df->kv_heads = atoi(val);
                else if (strcmp(key, "head_dim") == 0)   df->head_dim = atoi(val);
                else if (strcmp(key, "inter") == 0)      df->inter = atoi(val);
                else if (strcmp(key, "window") == 0)     df->window = atoi(val);
                else if (strcmp(key, "block") == 0)      df->block = atoi(val);
                else if (strcmp(key, "conv_group") == 0) df->conv_group = atoi(val);
                else if (strcmp(key, "mask_token") == 0) df->mask_token = atoi(val);
                else if (strcmp(key, "rope_theta") == 0) df->rope_theta = (float)atof(val);
                else if (strcmp(key, "eps") == 0)        df->eps = (float)atof(val);
                else if (strcmp(key, "taps") == 0) {
                    df->n_taps = 0;
                    char *ts = NULL;
                    for (char *tok = strtok_r(val, ",", &ts); tok && df->n_taps < Q4_DF2_MAX_TAPS;
                         tok = strtok_r(NULL, ",", &ts)) {
                        df->taps[df->n_taps++] = atoi(tok);
                    }
                }
            }
        } else if (strncmp(line, "t ", 2) == 0) {
            char name[128], dt[16];
            int rows = 0, cols = 0;
            unsigned long long off = 0, nb = 0;
            if (sscanf(line + 2, "%127s %15s %d %d %llu %llu", name, dt, &rows, &cols, &off, &nb) == 6) {
                if (off + nb > data_avail) {
                    fprintf(stderr, "[DFlash2] Tensor %s out of bounds\n", name);
                    free(idx); q4_df2_free(df); return -1;
                }
                const uint8_t *ptr = data_base + off;
                if (strcmp(name, "fc.weight") == 0) {
                    df->fc = (q4_df2_mat_t){ (const q4_df2_tile_q4_t *)ptr, rows, cols, cols / 32 };
                } else if (strcmp(name, "hidden_norm.weight") == 0) {
                    df->hidden_norm = (const float *)ptr;
                } else if (strcmp(name, "norm.weight") == 0) {
                    df->norm = (const float *)ptr;
                } else if (strcmp(name, "shortlist_ids") == 0) {
                    df->shortlist_ids = (const uint32_t *)ptr;
                    df->shortlist_n = cols;
                } else if (strncmp(name, "layers.", 7) == 0) {
                    int l = atoi(name + 7);
                    const char *dot = strchr(name + 7, '.');
                    if (dot && l >= 0 && l < Q4_DF2_MAX_LAYERS) {
                        const char *sub = dot + 1;
                        q4_df2_layer_t *L = &df->layer[l];
                        q4_df2_mat_t mat = { (const q4_df2_tile_q4_t *)ptr, rows, cols, cols / 32 };
                        if      (strcmp(sub, "input_layernorm.weight") == 0)              L->input_ln = (const float *)ptr;
                        else if (strcmp(sub, "post_attention_layernorm.weight") == 0)     L->post_ln  = (const float *)ptr;
                        else if (strcmp(sub, "attention_conv.base_kernel") == 0)          L->attn_conv_base = (const float *)ptr;
                        else if (strcmp(sub, "mlp_conv.base_kernel") == 0)                L->mlp_conv_base  = (const float *)ptr;
                        else if (strcmp(sub, "attention_conv.kernel_projection.weight") == 0) L->attn_conv_kp = mat;
                        else if (strcmp(sub, "mlp_conv.kernel_projection.weight") == 0)       L->mlp_conv_kp  = mat;
                        else if (strcmp(sub, "self_attn.q_proj.weight") == 0)             L->q_proj = mat;
                        else if (strcmp(sub, "self_attn.k_proj.weight") == 0)             L->k_proj = mat;
                        else if (strcmp(sub, "self_attn.v_proj.weight") == 0)             L->v_proj = mat;
                        else if (strcmp(sub, "self_attn.o_proj.weight") == 0)             L->o_proj = mat;
                        else if (strcmp(sub, "self_attn.q_norm.weight") == 0)             L->q_norm = (const float *)ptr;
                        else if (strcmp(sub, "self_attn.k_norm.weight") == 0)             L->k_norm = (const float *)ptr;
                        else if (strcmp(sub, "mlp.gate_proj.weight") == 0)                L->gate_proj = mat;
                        else if (strcmp(sub, "mlp.up_proj.weight") == 0)                  L->up_proj   = mat;
                        else if (strcmp(sub, "mlp.down_proj.weight") == 0)                L->down_proj = mat;
                    }
                }
            }
        }
    }
    free(idx);

    if (df->hidden <= 0 || df->layers <= 0 || df->layers > Q4_DF2_MAX_LAYERS ||
        !df->fc.tiles || !df->hidden_norm || !df->norm || df->n_taps <= 0) {
        fprintf(stderr, "[DFlash2] Incomplete DF2P pack (%s)\n", path);
        q4_df2_free(df);
        return -1;
    }
    for (int l = 0; l < df->layers; l++) {
        q4_df2_layer_t *L = &df->layer[l];
        if (!L->input_ln || !L->post_ln || !L->q_proj.tiles || !L->k_proj.tiles ||
            !L->v_proj.tiles || !L->o_proj.tiles || !L->gate_proj.tiles ||
            !L->up_proj.tiles || !L->down_proj.tiles || !L->q_norm || !L->k_norm) {
            fprintf(stderr, "[DFlash2] Missing tensor in layer %d\n", l);
            q4_df2_free(df);
            return -1;
        }
    }

    const size_t ring_elems = (size_t)df->window * df->kv_heads * df->head_dim;
    for (int l = 0; l < df->layers; l++) {
        df->k_ring[l] = (uint16_t *)calloc(ring_elems, sizeof(uint16_t));
        df->v_ring[l] = (uint16_t *)calloc(ring_elems, sizeof(uint16_t));
        if (!df->k_ring[l] || !df->v_ring[l]) { q4_df2_free(df); return -1; }
    }

    df->inv_freq = (float *)malloc((size_t)(df->head_dim / 2) * sizeof(float));
    for (int i = 0; i < df->head_dim / 2; i++) {
        df->inv_freq[i] = (float)(1.0 / pow((double)df->rope_theta, (2.0 * (double)i) / (double)df->head_dim));
    }

    const int ng = (df->conv_group > 0) ? (df->hidden / df->conv_group) : 128;
    const int max_k_dim = (df->n_taps * df->hidden > df->inter) ? (df->n_taps * df->hidden) : df->inter;
    df->scr_x     = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->hidden * sizeof(float));
    df->scr_xn    = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->hidden * sizeof(float));
    df->scr_pre   = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->hidden * sizeof(float));
    df->scr_kp    = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * 4 * ng * sizeof(float));
    df->scr_q     = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->heads * df->head_dim * sizeof(float));
    df->scr_k     = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->kv_heads * df->head_dim * sizeof(float));
    df->scr_v     = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->kv_heads * df->head_dim * sizeof(float));
    df->scr_attn  = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->heads * df->head_dim * sizeof(float));
    df->scr_sub   = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->hidden * sizeof(float));
    df->scr_mlp   = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->inter * sizeof(float));
    df->scr_ctx_h = (float *)malloc((size_t)Q4_DF2_MAX_BLOCK * df->hidden * sizeof(float));
    df->scr_q8    = (q4_df2_q8_blk_t *)malloc((size_t)Q4_DF2_MAX_BLOCK * (max_k_dim / 32) * sizeof(q4_df2_q8_blk_t));

    df->enabled = 1;
    fprintf(stderr, "[DFlash2] Loaded %s (%.1f MiB mmap, %dL H=%d heads=%d/%d inter=%d win=%d mask=%d taps=[",
            path, (double)df->mmap_size / (1024.0 * 1024.0), df->layers, df->hidden,
            df->heads, df->kv_heads, df->inter, df->window, df->mask_token);
    for (int i = 0; i < df->n_taps; i++) fprintf(stderr, "%s%d", i ? "," : "", df->taps[i]);
    fprintf(stderr, "], KV ring=%.1f MiB)\n",
            (double)(2 * df->layers * ring_elems * sizeof(uint16_t)) / (1024.0 * 1024.0));
    return 0;
}

/* Dispatch helper: works with engine's cpu_pool_t OR single-threaded in standalone tests */
#ifdef Q4_DF2_STANDALONE
static inline void q4_df2_run(void *pool, void (*fn)(int, int, void *), void *ctx) {
    (void)pool;
    fn(0, 1, ctx);
}
#else
static inline void q4_df2_run(cpu_pool_t *pool, void (*fn)(int, int, void *), void *ctx) {
    if (pool && pool->nt > 1) cpu_pool_run(pool, fn, ctx);
    else fn(0, 1, ctx);
}
#endif

/* Commit n_rows target-model tap vectors [n_rows, n_taps * hidden] at positions pos0..pos0+n_rows-1 */
static void q4_df2_update_context(q4_df2_t *df,
#ifdef Q4_DF2_STANDALONE
                                  void *pool,
#else
                                  cpu_pool_t *pool,
#endif
                                  const float *taps, int n_rows, int pos0) {
    if (!df || !df->enabled || !taps || n_rows <= 0) return;
    const int H = df->hidden;
    const int tap_dim = df->n_taps * H;
    const int kv_dim = df->kv_heads * df->head_dim;
    const int W = df->window;

    /* Only last `window` rows survive in ring */
    int skip = 0;
    if (n_rows > W) {
        skip = n_rows - W;
        taps += (size_t)skip * tap_dim;
        pos0 += skip;
        n_rows -= skip;
    }

    for (int off = 0; off < n_rows; off += Q4_DF2_MAX_BLOCK) {
        int B = n_rows - off;
        if (B > Q4_DF2_MAX_BLOCK) B = Q4_DF2_MAX_BLOCK;

        /* 1. fc.weight: [B, n_taps * H] -> [B, H] + hidden_norm */
        for (int b = 0; b < B; b++) {
            q4_df2_quantize_q8(taps + (size_t)(off + b) * tap_dim, tap_dim,
                               df->scr_q8 + (size_t)b * (tap_dim / 32));
        }
        q4_df2_gemm_ctx_t fc_ctx = { df->fc, df->scr_q8, df->scr_ctx_h, B };
        q4_df2_run(pool, q4_df2_gemm_worker, &fc_ctx);
        for (int b = 0; b < B; b++) {
            float *hb = df->scr_ctx_h + (size_t)b * H;
            q4_df2_rmsnorm(hb, df->hidden_norm, H, df->eps, hb);
            q4_df2_quantize_q8(hb, H, df->scr_q8 + (size_t)b * (H / 32));
        }

        /* 2. Project context K, V into each layer's sliding FP16 ring */
        for (int l = 0; l < df->layers; l++) {
            const q4_df2_layer_t *L = &df->layer[l];
            q4_df2_gemm_ctx_t kc = { L->k_proj, df->scr_q8, df->scr_k, B };
            q4_df2_gemm_ctx_t vc = { L->v_proj, df->scr_q8, df->scr_v, B };
            q4_df2_run(pool, q4_df2_gemm_worker, &kc);
            q4_df2_run(pool, q4_df2_gemm_worker, &vc);

            for (int b = 0; b < B; b++) {
                int pos = pos0 + off + b;
                int slot = pos % W;
                float *kb = df->scr_k + (size_t)b * kv_dim;
                const float *vb = df->scr_v + (size_t)b * kv_dim;
                for (int kh = 0; kh < df->kv_heads; kh++) {
                    q4_df2_rmsnorm(kb + (size_t)kh * df->head_dim, L->k_norm,
                                   df->head_dim, df->eps, kb + (size_t)kh * df->head_dim);
                }
                q4_df2_rope_neox(kb, df->kv_heads, df->head_dim, pos, df->inv_freq);

                uint16_t *kd = df->k_ring[l] + (size_t)slot * kv_dim;
                uint16_t *vd = df->v_ring[l] + (size_t)slot * kv_dim;
                for (int i = 0; i < kv_dim; i++) {
                    kd[i] = q4_df2_f32_to_f16(kb[i]);
                    vd[i] = q4_df2_f32_to_f16(vb[i]);
                }
            }
        }
    }
    int new_end = pos0 + n_rows;
    if (new_end > df->ctx_len) df->ctx_len = new_end;
}

/* Run 5-layer DFlash-2 forward pass on embeddings_in [B, H] (row 0 = anchor, rows 1..B-1 = mask)
 * at positions [anchor_pos .. anchor_pos + B - 1]. Writes final normalized hidden states
 * for rows 1..B-1 into out_norm_drafts [(B-1) * H]. */
static void q4_df2_forward_block(q4_df2_t *df,
#ifdef Q4_DF2_STANDALONE
                                 void *pool,
#else
                                 cpu_pool_t *pool,
#endif
                                 const float *emb_in, int B, int anchor_pos,
                                 float *out_norm_drafts) {
    const int H  = df->hidden;
    const int HD = df->head_dim;
    const int cg = df->conv_group;
    const int W  = df->window;

    memcpy(df->scr_x, emb_in, (size_t)B * H * sizeof(float));

    const int n_ctx = (df->ctx_len < W) ? df->ctx_len : W;
    const int ctx_start = (df->ctx_len <= W) ? 0 : (df->ctx_len % W);

    for (int l = 0; l < df->layers; l++) {
        const q4_df2_layer_t *L = &df->layer[l];

        /* 1. input_layernorm -> attention_conv pre -> Q, K, V */
        for (int b = 0; b < B; b++) {
            q4_df2_rmsnorm(df->scr_x + (size_t)b * H, L->input_ln, H, df->eps, df->scr_xn + (size_t)b * H);
            q4_df2_quantize_q8(df->scr_xn + (size_t)b * H, H, df->scr_q8 + (size_t)b * (H / 32));
        }
        const float *attn_in = df->scr_xn;
        if (L->attn_conv_base && L->attn_conv_kp.tiles) {
            q4_df2_gemm_ctx_t kpc = { L->attn_conv_kp, df->scr_q8, df->scr_kp, B };
            q4_df2_run(pool, q4_df2_gemm_worker, &kpc);
            q4_df2_conv_pre(df->scr_xn, L->attn_conv_base, df->scr_kp, B, H, cg, df->scr_pre);
            attn_in = df->scr_pre;
            for (int b = 0; b < B; b++) {
                q4_df2_quantize_q8(attn_in + (size_t)b * H, H, df->scr_q8 + (size_t)b * (H / 32));
            }
        }

        q4_df2_qkv_ctx_t qkvc = { L->q_proj, L->k_proj, L->v_proj, df->scr_q8,
                                  df->scr_q, df->scr_k, df->scr_v, B };
        q4_df2_run(pool, q4_df2_qkv_worker, &qkvc);

        for (int b = 0; b < B; b++) {
            float *qb = df->scr_q + (size_t)b * df->heads * HD;
            float *kb = df->scr_k + (size_t)b * df->kv_heads * HD;
            for (int h = 0; h < df->heads; h++) {
                q4_df2_rmsnorm(qb + (size_t)h * HD, L->q_norm, HD, df->eps, qb + (size_t)h * HD);
            }
            for (int kh = 0; kh < df->kv_heads; kh++) {
                q4_df2_rmsnorm(kb + (size_t)kh * HD, L->k_norm, HD, df->eps, kb + (size_t)kh * HD);
            }
            q4_df2_rope_neox(qb, df->heads,    HD, anchor_pos + b, df->inv_freq);
            q4_df2_rope_neox(kb, df->kv_heads, HD, anchor_pos + b, df->inv_freq);
        }

        /* 2. Block-diffusion attention over [context ring + bidirectional draft block] */
        q4_df2_attn_ctx_t ac = { df, l, B, n_ctx, ctx_start, df->scr_q, df->scr_k, df->scr_v, df->scr_attn };
        q4_df2_run(pool, q4_df2_attn_worker, &ac);

        /* 3. o_proj -> attention_conv post + residual */
        for (int b = 0; b < B; b++) {
            q4_df2_quantize_q8(df->scr_attn + (size_t)b * H, H, df->scr_q8 + (size_t)b * (H / 32));
        }
        q4_df2_gemm_ctx_t oc = { L->o_proj, df->scr_q8, df->scr_sub, B };
        q4_df2_run(pool, q4_df2_gemm_worker, &oc);

        if (L->attn_conv_base && L->attn_conv_kp.tiles) {
            q4_df2_conv_post_add(df->scr_x, df->scr_sub, L->attn_conv_base, df->scr_kp, B, H, cg);
        } else {
            for (int i = 0; i < B * H; i++) df->scr_x[i] += df->scr_sub[i];
        }

        /* 4. post_attention_layernorm -> mlp_conv pre -> fused SwiGLU -> down_proj -> mlp_conv post + residual */
        for (int b = 0; b < B; b++) {
            q4_df2_rmsnorm(df->scr_x + (size_t)b * H, L->post_ln, H, df->eps, df->scr_xn + (size_t)b * H);
            q4_df2_quantize_q8(df->scr_xn + (size_t)b * H, H, df->scr_q8 + (size_t)b * (H / 32));
        }
        const float *mlp_in = df->scr_xn;
        if (L->mlp_conv_base && L->mlp_conv_kp.tiles) {
            q4_df2_gemm_ctx_t kpc = { L->mlp_conv_kp, df->scr_q8, df->scr_kp, B };
            q4_df2_run(pool, q4_df2_gemm_worker, &kpc);
            q4_df2_conv_pre(df->scr_xn, L->mlp_conv_base, df->scr_kp, B, H, cg, df->scr_pre);
            mlp_in = df->scr_pre;
            for (int b = 0; b < B; b++) {
                q4_df2_quantize_q8(mlp_in + (size_t)b * H, H, df->scr_q8 + (size_t)b * (H / 32));
            }
        }

        q4_df2_swiglu_ctx_t swc = { L->gate_proj, L->up_proj, df->scr_q8, df->scr_mlp, B };
        q4_df2_run(pool, q4_df2_swiglu_worker, &swc);

        for (int b = 0; b < B; b++) {
            q4_df2_quantize_q8(df->scr_mlp + (size_t)b * df->inter, df->inter,
                               df->scr_q8 + (size_t)b * (df->inter / 32));
        }
        q4_df2_gemm_ctx_t dc = { L->down_proj, df->scr_q8, df->scr_sub, B };
        q4_df2_run(pool, q4_df2_gemm_worker, &dc);

        if (L->mlp_conv_base && L->mlp_conv_kp.tiles) {
            q4_df2_conv_post_add(df->scr_x, df->scr_sub, L->mlp_conv_base, df->scr_kp, B, H, cg);
        } else {
            for (int i = 0; i < B * H; i++) df->scr_x[i] += df->scr_sub[i];
        }
    }

    /* Final RMSNorm on draft positions 1 .. B-1 */
    for (int b = 1; b < B; b++) {
        q4_df2_rmsnorm(df->scr_x + (size_t)b * H, df->norm, H, df->eps,
                       out_norm_drafts + (size_t)(b - 1) * H);
    }
}

#endif /* QWEN4_DFLASH2_H */
