/*
 * qwen4_loop.h - Zero-LoRA Recurrent-Depth (Adaptive Looped) Sidecar for Qwen4-35B-A3B.
 *
 * Implements the exact mlx_serve_looped_qwen4_exp_v1 sidecar math (WorkspaceEntry +
 * pre-layer CrossPassMixers at L15, 19, 23, 27 + optional LoopCD-Hidden + zero-parameter
 * 4-stream HC syndrome early exit) with 1.00x-cache commit_p1 semantics.
 */
#ifndef QWEN4_LOOP_H
#define QWEN4_LOOP_H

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

#define Q4LP_MAGIC_0 'Q'
#define Q4LP_MAGIC_1 '4'
#define Q4LP_MAGIC_2 'L'
#define Q4LP_MAGIC_3 'P'
#define Q4LP_VERSION 1
#define Q4LP_HDR_BYTES 256
#define Q4LP_MAX_PASSES 4
#define Q4LP_MAX_MIXERS 8
#define Q4LP_MAX_RANK   256

#define Q4LP_FLAG_DELTA_RMS_MATCH (1u << 0)
#define Q4LP_FLAG_S_HAT_MUL_REF   (1u << 1)
#define Q4LP_FLAG_COMMIT_P1       (1u << 2)
#define Q4LP_FLAG_SYNDROME_AUTO   (1u << 3)

typedef enum {
    Q4_LOOP_OFF  = 0,
    Q4_LOOP_AUTO = 1,
    Q4_LOOP_T2   = 2,
    Q4_LOOP_T3   = 3,
} q4_loop_mode_t;

typedef struct __attribute__((packed)) {
    char     magic[4];
    uint32_t version;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t hc_count;
    uint32_t hidden_size;
    uint32_t rank;
    uint32_t num_passes;
    uint32_t n_mixers;
    uint32_t flags;
    int32_t  mixer_layers[Q4LP_MAX_MIXERS];
    float    tau_p1;
    float    tau_p2;
    float    loop_cd_omega;
    uint32_t reserved[16];
} q4lp_header_t;

typedef struct {
    int loaded;
    q4_loop_mode_t mode;
    int prompt_tail_w; /* 0 = Uniform (all tokens), 1 = Prompt-Split (last token only), W>1 = Tail-Split */
    int core_start, core_end;
    int hc_count, hidden_size, cd, rank;
    int num_passes, n_mixers;
    uint32_t flags;
    int mixer_layers[Q4LP_MAX_MIXERS];
    int layer_to_mixer[Q4_LAYERS]; /* -1 if not a mixer layer */
    float tau_p1, tau_p2;
    float loop_cd_omega;

    /* mmap backing */
    void *mmap_ptr;
    size_t mmap_sz;

    /* Pre-folded FP32 vectors */
    const float *ws_scale_s;
    const float *ws_scale_a;
    const float *ws_gs[Q4LP_MAX_PASSES - 1];
    const float *ws_gm[Q4LP_MAX_PASSES - 1];
    const float *mix_scale[Q4LP_MAX_MIXERS];
    const float *mix_one_plus_dk[Q4LP_MAX_PASSES - 1][Q4LP_MAX_MIXERS];
    const float *mix_gamma[Q4LP_MAX_PASSES - 1][Q4LP_MAX_MIXERS];

    /* Row-major BF16 matrices for bf16_gemv_par */
    const uint16_t *ws_a; /* [rank, 2*CD] */
    const uint16_t *ws_b; /* [CD, rank] */
    const uint16_t *mix_a[Q4LP_MAX_MIXERS]; /* [rank, CD] */
    const uint16_t *mix_b[Q4LP_MAX_MIXERS]; /* [CD, rank] */

    /* Reusable commit_p1 scratch for Core linear layers (L12..27, 12 GDN layers) */
    q4_state_f16_t *pre_la_S[Q4_LAYERS];
    float *pre_la_conv[Q4_LAYERS];

    /* Telemetry counters */
    uint8_t  last_batch_passes[4];
    uint64_t stat_tokens;
    uint64_t stat_p1, stat_p2, stat_p3;
    double   stat_sidecar_s;
} q4_loop_t;

static inline void q4_loop_commit_batch_stats(q4_loop_t *lp, int n_committed) {
    if (!lp || !lp->loaded || lp->mode == Q4_LOOP_OFF) return;
    if (n_committed > 4) n_committed = 4;
    for (int i = 0; i < n_committed; i++) {
        uint8_t t = lp->last_batch_passes[i];
        if (t == 0) continue;
        lp->stat_tokens++;
        if (t == 1) lp->stat_p1++;
        else if (t == 2) lp->stat_p2++;
        else lp->stat_p3++;
    }
}

/* Exact round-to-nearest-even FP32 -> BF16 -> FP32 to match MLX/PyTorch matmul inputs */
static inline float q4_f32_round_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
    u = (u + bias) & 0xFFFF0000u;
    float y;
    memcpy(&y, &u, sizeof(y));
    return y;
}

static inline void q4_round_vec_bf16(float *v, int n) {
    for (int i = 0; i < n; i++) v[i] = q4_f32_round_bf16(v[i]);
}

/* 4-stream HC pairwise unit-residual syndrome at L27: s = 4 - ||sum_a u_a||^2 / 4 in [0, 4] */
static inline float q4_loop_syndrome_l27(const float *H, int hc, int d) {
    float sum_u[Q4_D];
    memset(sum_u, 0, (size_t)d * sizeof(float));
    for (int a = 0; a < hc; a++) {
        const float *ha = H + (size_t)a * d;
        double ss = 0.0;
        for (int i = 0; i < d; i++) ss += (double)ha[i] * (double)ha[i];
        float inv = 1.0f / (sqrtf((float)ss) + 1e-8f);
        for (int i = 0; i < d; i++) sum_u[i] += ha[i] * inv;
    }
    double norm2 = 0.0;
    for (int i = 0; i < d; i++) norm2 += (double)sum_u[i] * (double)sum_u[i];
    return (float)hc - (float)(norm2 / (double)hc);
}

static int q4_loop_load(q4_loop_t *lp, const char *path, const layer_weights_t *layers) {
    memset(lp, 0, sizeof(*lp));
    for (int l = 0; l < Q4_LAYERS; l++) lp->layer_to_mixer[l] = -1;
    lp->mode = Q4_LOOP_OFF;
    lp->prompt_tail_w = 1; /* Prompt-Split by default */

    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "q4_loop_load: cannot open %s\n", path);
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < Q4LP_HDR_BYTES) {
        close(fd);
        fprintf(stderr, "q4_loop_load: invalid file size for %s\n", path);
        return -1;
    }
    void *ptr = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) {
        fprintf(stderr, "q4_loop_load: mmap failed for %s\n", path);
        return -1;
    }

    const q4lp_header_t *h = (const q4lp_header_t *)ptr;
    if (h->magic[0] != Q4LP_MAGIC_0 || h->magic[1] != Q4LP_MAGIC_1 ||
        h->magic[2] != Q4LP_MAGIC_2 || h->magic[3] != Q4LP_MAGIC_3 ||
        h->version != Q4LP_VERSION) {
        munmap(ptr, (size_t)st.st_size);
        fprintf(stderr, "q4_loop_load: bad magic/version in %s\n", path);
        return -1;
    }
    if (h->hc_count != Q4_C || h->hidden_size != Q4_D ||
        h->num_passes < 2 || h->num_passes > Q4LP_MAX_PASSES ||
        h->n_mixers > Q4LP_MAX_MIXERS || h->rank == 0 || h->rank > Q4LP_MAX_RANK ||
        h->core_start >= h->core_end || h->core_end > Q4_LAYERS) {
        munmap(ptr, (size_t)st.st_size);
        fprintf(stderr, "q4_loop_load: invalid geometry in %s\n", path);
        return -1;
    }

    lp->mmap_ptr = ptr;
    lp->mmap_sz = (size_t)st.st_size;
    lp->core_start = (int)h->core_start;
    lp->core_end = (int)h->core_end;
    lp->hc_count = (int)h->hc_count;
    lp->hidden_size = (int)h->hidden_size;
    lp->cd = lp->hc_count * lp->hidden_size;
    lp->rank = (int)h->rank;
    lp->num_passes = (int)h->num_passes;
    lp->n_mixers = (int)h->n_mixers;
    lp->flags = h->flags;
    lp->tau_p1 = h->tau_p1;
    lp->tau_p2 = h->tau_p2;
    lp->loop_cd_omega = h->loop_cd_omega;

    for (int mi = 0; mi < lp->n_mixers; mi++) {
        int lid = h->mixer_layers[mi];
        lp->mixer_layers[mi] = lid;
        if (lid >= 0 && lid < Q4_LAYERS) lp->layer_to_mixer[lid] = mi;
    }

    const uint8_t *p = (const uint8_t *)ptr + Q4LP_HDR_BYTES;
    const size_t vec_bytes = (size_t)lp->cd * sizeof(float);
    lp->ws_scale_s = (const float *)p; p += vec_bytes;
    lp->ws_scale_a = (const float *)p; p += vec_bytes;
    for (int pi = 0; pi < lp->num_passes - 1; pi++) {
        lp->ws_gs[pi] = (const float *)p; p += vec_bytes;
        lp->ws_gm[pi] = (const float *)p; p += vec_bytes;
    }
    for (int mi = 0; mi < lp->n_mixers; mi++) {
        lp->mix_scale[mi] = (const float *)p; p += vec_bytes;
        for (int pi = 0; pi < lp->num_passes - 1; pi++) {
            lp->mix_one_plus_dk[pi][mi] = (const float *)p; p += vec_bytes;
            lp->mix_gamma[pi][mi] = (const float *)p; p += vec_bytes;
        }
    }

    const size_t ws_a_bytes = (size_t)lp->rank * (size_t)(2 * lp->cd) * sizeof(uint16_t);
    const size_t ws_b_bytes = (size_t)lp->cd * (size_t)lp->rank * sizeof(uint16_t);
    const size_t mix_a_bytes = (size_t)lp->rank * (size_t)lp->cd * sizeof(uint16_t);
    const size_t mix_b_bytes = (size_t)lp->cd * (size_t)lp->rank * sizeof(uint16_t);

    lp->ws_a = (const uint16_t *)p; p += ws_a_bytes;
    lp->ws_b = (const uint16_t *)p; p += ws_b_bytes;
    for (int mi = 0; mi < lp->n_mixers; mi++) {
        lp->mix_a[mi] = (const uint16_t *)p; p += mix_a_bytes;
        lp->mix_b[mi] = (const uint16_t *)p; p += mix_b_bytes;
    }

    if ((size_t)(p - (const uint8_t *)ptr) != lp->mmap_sz) {
        munmap(ptr, lp->mmap_sz);
        memset(lp, 0, sizeof(*lp));
        fprintf(stderr, "q4_loop_load: size mismatch in %s\n", path);
        return -1;
    }

    /* Allocate fixed pre_snap scratch ONLY for Core linear-attention layers (12 x 1.05 MiB = 12.6 MiB) */
    if (layers) {
        int alloc_err = 0;
        for (int l = lp->core_start; l < lp->core_end; l++) {
            if (!layers[l].is_full_attn) {
                void *ps = NULL, *pc = NULL;
                if (posix_memalign(&ps, 64, (size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK * sizeof(q4_state_f16_t)) != 0 ||
                    posix_memalign(&pc, 64, (size_t)3 * Q4_LA_QKV_DIM * sizeof(float)) != 0) {
                    free(ps);
                    free(pc);
                    alloc_err = 1;
                    break;
                }
                lp->pre_la_S[l] = (q4_state_f16_t *)ps;
                lp->pre_la_conv[l] = (float *)pc;
            }
        }
        if (alloc_err) {
            for (int l = 0; l < Q4_LAYERS; l++) {
                free(lp->pre_la_S[l]);    lp->pre_la_S[l] = NULL;
                free(lp->pre_la_conv[l]); lp->pre_la_conv[l] = NULL;
            }
            munmap(ptr, lp->mmap_sz);
            memset(lp, 0, sizeof(*lp));
            fprintf(stderr, "q4_loop_load: OOM allocating pre_la buffers\n");
            return -1;
        }
    }

    lp->loaded = 1;
    return 0;
}

static inline const char *q4_loop_mode_str(int mode) {
    switch (mode) {
        case Q4_LOOP_AUTO: return "auto";
        case Q4_LOOP_T2:   return "t2";
        case Q4_LOOP_T3:   return "t3";
        default:           return "off";
    }
}

static inline int q4_loop_mode_parse(const char *s) {
    if (!s || !s[0]) return Q4_LOOP_OFF;
    if (strcmp(s, "auto") == 0) return Q4_LOOP_AUTO;
    if (strcmp(s, "t2") == 0 || strcmp(s, "2") == 0) return Q4_LOOP_T2;
    if (strcmp(s, "t3") == 0 || strcmp(s, "3") == 0) return Q4_LOOP_T3;
    return Q4_LOOP_OFF;
}

static void q4_loop_destroy(q4_loop_t *lp) {
    if (!lp) return;
    for (int l = 0; l < Q4_LAYERS; l++) {
        free(lp->pre_la_S[l]);    lp->pre_la_S[l] = NULL;
        free(lp->pre_la_conv[l]); lp->pre_la_conv[l] = NULL;
    }
    if (lp->mmap_ptr && lp->mmap_sz) {
        munmap(lp->mmap_ptr, lp->mmap_sz);
    }
    memset(lp, 0, sizeof(*lp));
}

/* Exact WorkspaceEntry for extra pass pass_idx (1..T-1) */
static void q4_loop_workspace_entry(cpu_pool_t *pool, const q4_loop_t *lp, int pass_idx,
                                    const float *anchor, const float *s_prev, float *out) {
    const int pi = pass_idx - 1;
    const int hc = lp->hc_count, d = lp->hidden_size, cd = lp->cd, r = lp->rank;
    float cat[2 * Q4_CD] __attribute__((aligned(64)));
    float s_hat[Q4_CD] __attribute__((aligned(64)));
    float af_rms_s[Q4_C];

    float *ns_all = cat;
    float *na_all = cat + cd;
    const int mul_ref = (lp->flags & Q4LP_FLAG_S_HAT_MUL_REF) != 0;

    for (int s = 0; s < hc; s++) {
        const float *af = anchor + (size_t)s * d;
        const float *sf = s_prev + (size_t)s * d;
        const float *sc_s = lp->ws_scale_s + (size_t)s * d;
        const float *sc_a = lp->ws_scale_a + (size_t)s * d;
        float *ns = ns_all + (size_t)s * d;
        float *na = na_all + (size_t)s * d;
        float *sh = s_hat + (size_t)s * d;

        double ms_s = 0.0, ms_a = 0.0;
        for (int i = 0; i < d; i++) {
            ms_s += (double)sf[i] * (double)sf[i];
            ms_a += (double)af[i] * (double)af[i];
        }
        float inv_s = 1.0f / sqrtf((float)(ms_s / (double)d) + Q4_EPS);
        float inv_a = 1.0f / sqrtf((float)(ms_a / (double)d) + Q4_EPS);
        float af_rms = sqrtf((float)(ms_a / (double)d) + Q4_EPS);
        af_rms_s[s] = af_rms;

        double ms_ns = 0.0;
        for (int i = 0; i < d; i++) {
            float v_ns = sf[i] * inv_s * sc_s[i];
            float v_na = af[i] * inv_a * sc_a[i];
            ns[i] = v_ns;
            na[i] = v_na;
            ms_ns += (double)v_ns * (double)v_ns;
        }
        float sh_scale = mul_ref ? af_rms : (af_rms / sqrtf((float)(ms_ns / (double)d) + Q4_EPS));
        for (int i = 0; i < d; i++) sh[i] = ns[i] * sh_scale;
    }

    /* Match MLX/PyTorch BF16 projection inputs for bit-exact row_exact parity */
    q4_round_vec_bf16(cat, 2 * cd);
    float mid[Q4LP_MAX_RANK] __attribute__((aligned(64)));
    float delta[Q4_CD] __attribute__((aligned(64)));
    bf16_gemv_par(pool, lp->ws_a, r, 2 * cd, cat, mid);
    q4_round_vec_bf16(mid, r);
    bf16_gemv_par(pool, lp->ws_b, cd, r, mid, delta);
    q4_round_vec_bf16(delta, cd);

    const float *gs = lp->ws_gs[pi];
    const float *gm = lp->ws_gm[pi];
    const int d_match = (lp->flags & Q4LP_FLAG_DELTA_RMS_MATCH) != 0;

    for (int s = 0; s < hc; s++) {
        const float *af = anchor + (size_t)s * d;
        const float *sh = s_hat + (size_t)s * d;
        const float *dl = delta + (size_t)s * d;
        const float *gss = gs + (size_t)s * d;
        const float *gms = gm + (size_t)s * d;
        float *oo = out + (size_t)s * d;

        float d_scale = 1.0f;
        if (d_match) {
            double ms_d = 0.0;
            for (int i = 0; i < d; i++) ms_d += (double)dl[i] * (double)dl[i];
            d_scale = af_rms_s[s] / sqrtf((float)(ms_d / (double)d) + Q4_EPS);
        }
        for (int i = 0; i < d; i++) {
            oo[i] = af[i] + gss[i] * (sh[i] - af[i]) + gms[i] * (dl[i] * d_scale);
        }
    }
}

/* Exact CrossPassMixer applied IMMEDIATELY BEFORE layer_idx in {15, 19, 23, 27} on pass_idx (1..T-1) */
static void q4_loop_mixer(cpu_pool_t *pool, const q4_loop_t *lp, int pass_idx, int layer_idx,
                          float *h_inout, const float *m_prev) {
    int mi = (layer_idx >= 0 && layer_idx < Q4_LAYERS) ? lp->layer_to_mixer[layer_idx] : -1;
    if (mi < 0) return;
    const int pi = pass_idx - 1;
    const int hc = lp->hc_count, d = lp->hidden_size, cd = lp->cd, r = lp->rank;

    float u[Q4_CD] __attribute__((aligned(64)));
    for (int s = 0; s < hc; s++) {
        const float *m4 = m_prev + (size_t)s * d;
        const float *sc = lp->mix_scale[mi] + (size_t)s * d;
        float *us = u + (size_t)s * d;
        double ms = 0.0;
        for (int i = 0; i < d; i++) ms += (double)m4[i] * (double)m4[i];
        float inv = 1.0f / sqrtf((float)(ms / (double)d) + Q4_EPS);
        for (int i = 0; i < d; i++) us[i] = m4[i] * inv * sc[i];
    }

    q4_round_vec_bf16(u, cd);
    float mid[Q4LP_MAX_RANK] __attribute__((aligned(64)));
    float delta[Q4_CD] __attribute__((aligned(64)));
    bf16_gemv_par(pool, lp->mix_a[mi], r, cd, u, mid);
    q4_round_vec_bf16(mid, r);
    bf16_gemv_par(pool, lp->mix_b[mi], cd, r, mid, delta);
    q4_round_vec_bf16(delta, cd);

    const float *dk = lp->mix_one_plus_dk[pi][mi];
    const float *ga = lp->mix_gamma[pi][mi];
    const int d_match = (lp->flags & Q4LP_FLAG_DELTA_RMS_MATCH) != 0;

    for (int s = 0; s < hc; s++) {
        float *x4 = h_inout + (size_t)s * d;
        const float *dl = delta + (size_t)s * d;
        const float *dks = dk + (size_t)s * d;
        const float *gas = ga + (size_t)s * d;
        float d_scale = 1.0f;
        if (d_match) {
            double ms_x = 0.0, ms_d = 0.0;
            for (int i = 0; i < d; i++) {
                ms_x += (double)x4[i] * (double)x4[i];
                ms_d += (double)dl[i] * (double)dl[i];
            }
            d_scale = sqrtf((float)(ms_x / (double)d) + Q4_EPS) /
                      sqrtf((float)(ms_d / (double)d) + Q4_EPS);
        }
        for (int i = 0; i < d; i++) {
            x4[i] = dks[i] * x4[i] + gas[i] * (dl[i] * d_scale);
        }
    }
}

/* Optional LoopCD-Hidden contrastive extrapolation before Coda (zero extra memory) */
static void q4_loop_apply_cd(const q4_loop_t *lp, float *s_final, const float *s_ref, float omega) {
    if (omega <= 0.0f) return;
    const int hc = lp->hc_count, d = lp->hidden_size;
    for (int s = 0; s < hc; s++) {
        float *mf = s_final + (size_t)s * d;
        const float *rf = s_ref + (size_t)s * d;
        double ms_m = 0.0, ms_e = 0.0;
        float ext[Q4_D];
        for (int i = 0; i < d; i++) {
            ms_m += (double)mf[i] * (double)mf[i];
            ext[i] = mf[i] + omega * (mf[i] - rf[i]);
            ms_e += (double)ext[i] * (double)ext[i];
        }
        float sc = sqrtf((float)(ms_m / (double)d) + Q4_EPS) /
                   sqrtf((float)(ms_e / (double)d) + Q4_EPS);
        for (int i = 0; i < d; i++) mf[i] = ext[i] * sc;
    }
}

/* Stack-allocated single-token QSA + KV backup for commit_p1 (exact 1.3 KiB per QSA core layer!) */
typedef struct {
    int fi, page_idx, off, pos;
    int8_t         k_rot[Q4_FA_HKV][Q4_FA_ROTARY];
    uint8_t        k_nope[Q4_FA_HKV][Q4_KV_NOPE_GROUPS * 32];
    uint8_t        v_q4[Q4_FA_HKV][Q4_KV_V_GROUPS * 32];
    q4_state_f16_t k_rot_s[Q4_FA_HKV];
    q4_state_f16_t k_nope_s[Q4_FA_HKV][Q4_KV_NOPE_GROUPS];
    q4_state_f16_t k_nope_b[Q4_FA_HKV][Q4_KV_NOPE_GROUPS];
    q4_state_f16_t v_s[Q4_FA_HKV][Q4_KV_V_GROUPS];
    q4_state_f16_t v_b[Q4_FA_HKV][Q4_KV_V_GROUPS];
    /* QSA pending ring slot + block key backup for bit-exact pos%4==3 handling */
    float          qsa_pending_slot[Q4_QSA_HD];
    int            qsa_blk_pos3d[3];
    int            has_blk_backup;
    int            blk_idx;
    int8_t         qsa_bk_q[Q4_QSA_HD];
    float          qsa_bk_s;
} q4_loop_qsa_tok_snap_t;

static inline void q4_loop_qsa_snap_save(const q4_state_t *st, int fi, int pos,
                                         q4_loop_qsa_tok_snap_t *out) {
    int pg = pos / Q4_KV_PAGE_TOKENS;
    int off = pos % Q4_KV_PAGE_TOKENS;
    out->fi = fi;
    out->page_idx = pg;
    out->off = off;
    out->pos = pos;
    const kv_page_t *page = st->fa_pages[fi][pg];
    if (page) {
        for (int kv = 0; kv < Q4_FA_HKV; kv++) {
            memcpy(out->k_rot[kv], page->k_rot[kv][off], sizeof(out->k_rot[kv]));
            memcpy(out->k_nope[kv], page->k_nope[kv][off], sizeof(out->k_nope[kv]));
            memcpy(out->v_q4[kv], page->v_q4[kv][off], sizeof(out->v_q4[kv]));
            out->k_rot_s[kv] = page->k_rot_s[kv][off];
            memcpy(out->k_nope_s[kv], page->k_nope_s[kv][off], sizeof(out->k_nope_s[kv]));
            memcpy(out->k_nope_b[kv], page->k_nope_b[kv][off], sizeof(out->k_nope_b[kv]));
            memcpy(out->v_s[kv], page->v_s[kv][off], sizeof(out->v_s[kv]));
            memcpy(out->v_b[kv], page->v_b[kv][off], sizeof(out->v_b[kv]));
        }
    }
    int sub = pos & (Q4_QSA_BLOCK - 1);
    memcpy(out->qsa_pending_slot, st->qsa_pending_k[fi][sub], sizeof(out->qsa_pending_slot));
    memcpy(out->qsa_blk_pos3d, st->qsa_blk_pos3d[fi], sizeof(out->qsa_blk_pos3d));
    out->has_blk_backup = 0;
    if (sub == Q4_QSA_BLOCK - 1) {
        int blk = pos >> 2;
        if (st->qsa_bk_q[fi] && blk < st->qsa_bk_cap) {
            out->has_blk_backup = 1;
            out->blk_idx = blk;
            memcpy(out->qsa_bk_q, st->qsa_bk_q[fi] + (size_t)blk * Q4_QSA_HD, Q4_QSA_HD);
            out->qsa_bk_s = st->qsa_bk_s[fi][blk];
        }
    }
}

static inline void q4_loop_qsa_snap_restore(q4_state_t *st, const q4_loop_qsa_tok_snap_t *in) {
    int fi = in->fi, pg = in->page_idx, off = in->off, pos = in->pos;
    kv_page_t *page = st->fa_pages[fi][pg];
    if (page) {
        for (int kv = 0; kv < Q4_FA_HKV; kv++) {
            memcpy(page->k_rot[kv][off], in->k_rot[kv], sizeof(in->k_rot[kv]));
            memcpy(page->k_nope[kv][off], in->k_nope[kv], sizeof(in->k_nope[kv]));
            memcpy(page->v_q4[kv][off], in->v_q4[kv], sizeof(in->v_q4[kv]));
            page->k_rot_s[kv][off] = in->k_rot_s[kv];
            memcpy(page->k_nope_s[kv][off], in->k_nope_s[kv], sizeof(in->k_nope_s[kv]));
            memcpy(page->k_nope_b[kv][off], in->k_nope_b[kv], sizeof(in->k_nope_b[kv]));
            memcpy(page->v_s[kv][off], in->v_s[kv], sizeof(in->v_s[kv]));
            memcpy(page->v_b[kv][off], in->v_b[kv], sizeof(in->v_b[kv]));
        }
    }
    int sub = pos & (Q4_QSA_BLOCK - 1);
    memcpy(st->qsa_pending_k[fi][sub], in->qsa_pending_slot, sizeof(in->qsa_pending_slot));
    memcpy(st->qsa_blk_pos3d[fi], in->qsa_blk_pos3d, sizeof(in->qsa_blk_pos3d));
    if (in->has_blk_backup && st->qsa_bk_q[fi] && in->blk_idx < st->qsa_bk_cap) {
        memcpy(st->qsa_bk_q[fi] + (size_t)in->blk_idx * Q4_QSA_HD, in->qsa_bk_q, Q4_QSA_HD);
        st->qsa_bk_s[fi][in->blk_idx] = in->qsa_bk_s;
        if ((in->blk_idx & (Q4_QSA_SB_SIZE - 1)) == (Q4_QSA_SB_SIZE - 1)) {
            q4_qsa_update_superblock(st, fi, in->blk_idx >> Q4_QSA_SB_SHIFT);
        }
    }
}

#endif /* QWEN4_LOOP_H */
