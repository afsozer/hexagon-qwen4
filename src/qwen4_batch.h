#ifndef QWEN4_BATCH_H
#define QWEN4_BATCH_H

/*
 * Batched Forward Pass (B = 1..32) for Fast Prefill (50-100+ tok/s) and
 * Lossless MTP Speculative Verification (B = 2..4) with Zero-Copy DeltaNet Snapshots.
 *
 * Key optimizations:
 *  - 4-token register-blocked ARMv8.4 vusdotq_s32 GEMM (1x weight read across 4 tokens)
 *  - Hexagon v79 Q4_OP_Q4_GEMM (B=2..4) Dual-Chip overlap + Q4_OP_Q6_GEMM (lm_head x B)
 *  - Grouped-by-Expert Batched MoE: deduplicates active experts across B tokens, fetches
 *    misses in parallel O_DIRECT waves, computes all assigned tokens per expert in 1 read
 *  - Zero-copy pointer-swap DeltaNet/Conv/PLE rollback snapshots for MTP partial acceptance
 */

#define Q4_MAX_BATCH 32
#define Q4_MTP_MAX_SNAPS 3 /* supports up to K=3 drafts (B=4 verify) */

typedef struct {
    int n_snaps;
    int64_t ple_prev1[Q4_MTP_MAX_SNAPS];
    int64_t ple_prev2[Q4_MTP_MAX_SNAPS];
    float *ple_conv[Q4_MTP_MAX_SNAPS];
    float *la_conv[Q4_MTP_MAX_SNAPS][Q4_LAYERS];
    /* F2a-4 Lazy-Replay DeltaNet: 1 single S_prev (30 MiB) + 2.2 MiB replay log instead of 60-90 MiB snapshot copies! */
    q4_state_f16_t *la_S_prev[Q4_LAYERS];
    float *la_replay_qkv[Q4_LAYERS]; /* [n_snaps * Q4_LA_QKV_DIM] post-conv/L2norm (q,k,v) */
    float  la_replay_a[Q4_LAYERS][Q4_MTP_MAX_SNAPS][Q4_LA_HV];
    float  la_replay_b[Q4_LAYERS][Q4_MTP_MAX_SNAPS][Q4_LA_HV];
    float qsa_pending_k[Q4_MTP_MAX_SNAPS][Q4_FA_NUM][Q4_QSA_BLOCK][Q4_QSA_HD];
    int32_t qsa_blk_pos3d[Q4_MTP_MAX_SNAPS][Q4_FA_NUM][3];
} q4_mtp_snaps_t;

static void q4_mtp_snaps_init(q4_mtp_snaps_t *sn, const layer_weights_t *layers, int n_snaps) {
    memset(sn, 0, sizeof(*sn));
    if (n_snaps > Q4_MTP_MAX_SNAPS) n_snaps = Q4_MTP_MAX_SNAPS;
    sn->n_snaps = n_snaps;
    for (int s = 0; s < n_snaps; s++) {
        sn->ple_conv[s] = (float *)calloc(9 * Q4_CD, sizeof(float));
        for (int l = 0; l < Q4_LAYERS; l++) {
            if (!layers[l].is_full_attn) {
                sn->la_conv[s][l] = (float *)calloc(3 * Q4_LA_QKV_DIM, sizeof(float));
            }
        }
    }
    for (int l = 0; l < Q4_LAYERS; l++) {
        if (!layers[l].is_full_attn) {
            sn->la_S_prev[l]     = (q4_state_f16_t *)calloc((size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK, sizeof(q4_state_f16_t));
            sn->la_replay_qkv[l] = (float *)calloc((size_t)n_snaps * Q4_LA_QKV_DIM, sizeof(float));
        }
    }
}

static void q4_mtp_snaps_free(q4_mtp_snaps_t *sn) {
    for (int s = 0; s < sn->n_snaps; s++) {
        free(sn->ple_conv[s]);
        for (int l = 0; l < Q4_LAYERS; l++) {
            free(sn->la_conv[s][l]);
        }
    }
    for (int l = 0; l < Q4_LAYERS; l++) {
        free(sn->la_S_prev[l]);
        free(sn->la_replay_qkv[l]);
    }
    memset(sn, 0, sizeof(*sn));
}

typedef struct {
    q4_state_t *st;
    const layer_weights_t *layers;
    const q4_mtp_snaps_t *sn;
    int n_steps; /* snap_idx + 1 */
} la_replay_ctx_t;

static void la_replay_worker(int tid, int nt, void *vctx) {
    const la_replay_ctx_t *c = (const la_replay_ctx_t *)vctx;
    const int n_steps = c->n_steps;
    int total_jobs = 0;
    int la_layers[Q4_LAYERS];
    for (int l = 0; l < Q4_LAYERS; l++) {
        if (!c->layers[l].is_full_attn) la_layers[total_jobs++] = l;
    }
    int total_heads = total_jobs * Q4_LA_HV;
    for (int job = tid; job < total_heads; job += nt) {
        int l  = la_layers[job / Q4_LA_HV];
        int hv = job % Q4_LA_HV;
        int hk = hv >> 1;
        const layer_weights_t *lw = &c->layers[l];
        float A_exp = -expf(bf16_to_f32(lw->la_A_log[hv]));
        float dt_b  = bf16_to_f32(lw->la_dt_bias[hv]);
        float betas[Q4_MTP_MAX_SNAPS], decays[Q4_MTP_MAX_SNAPS];
        for (int t = 0; t < n_steps; t++) {
            betas[t]  = sigmoid_f(c->sn->la_replay_b[l][t][hv]);
            decays[t] = expf(A_exp * softplus_f(c->sn->la_replay_a[l][t][hv] + dt_b));
        }
        const float *qkv_base = c->sn->la_replay_qkv[l];
        const q4_state_f16_t *S_in  = c->sn->la_S_prev[l] + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        q4_state_f16_t       *S_out = c->st->la_S[l]      + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        float row[Q4_LA_DK] __attribute__((aligned(64)));
        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            const q4_state_f16_t *Sr_in  = S_in  + dv * Q4_LA_DK;
            q4_state_f16_t       *Sr_out = S_out + dv * Q4_LA_DK;
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                float16x8_t h8 = vld1q_f16(Sr_in + dk);
                vst1q_f32(row + dk,     vcvt_f32_f16(vget_low_f16(h8)));
                vst1q_f32(row + dk + 4, vcvt_f32_f16(vget_high_f16(h8)));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) row[dk] = Sr_in[dk];
#endif
            for (int t = 0; t < n_steps; t++) {
                const float *kh = qkv_base + (size_t)t * Q4_LA_QKV_DIM + 2048 + hk * Q4_LA_DK;
                const float *vh = qkv_base + (size_t)t * Q4_LA_QKV_DIM + 4096 + hv * Q4_LA_DV;
                float decay = decays[t], beta = betas[t];
#if defined(__aarch64__)
                float32x4_t vdec = vdupq_n_f32(decay), vmem0 = vdupq_n_f32(0.0f), vmem1 = vdupq_n_f32(0.0f);
                for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                    float32x4_t s0 = vmulq_f32(vld1q_f32(row + dk),     vdec);
                    float32x4_t s1 = vmulq_f32(vld1q_f32(row + dk + 4), vdec);
                    vst1q_f32(row + dk, s0); vst1q_f32(row + dk + 4, s1);
                    vmem0 = vfmaq_f32(vmem0, s0, vld1q_f32(kh + dk));
                    vmem1 = vfmaq_f32(vmem1, s1, vld1q_f32(kh + dk + 4));
                }
                float kv_mem = vaddvq_f32(vaddq_f32(vmem0, vmem1));
                float delta = (vh[dv] - kv_mem) * beta;
                float32x4_t vdel = vdupq_n_f32(delta);
                for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                    vst1q_f32(row + dk,     vfmaq_f32(vld1q_f32(row + dk),     vdel, vld1q_f32(kh + dk)));
                    vst1q_f32(row + dk + 4, vfmaq_f32(vld1q_f32(row + dk + 4), vdel, vld1q_f32(kh + dk + 4)));
                }
#else
                float kv_mem = 0.0f;
                for (int dk = 0; dk < Q4_LA_DK; dk++) { row[dk] *= decay; kv_mem += row[dk] * kh[dk]; }
                float delta = (vh[dv] - kv_mem) * beta;
                for (int dk = 0; dk < Q4_LA_DK; dk++) row[dk] += delta * kh[dk];
#endif
            }
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                vst1q_f16(Sr_out + dk, vcombine_f16(vcvt_f16_f32(vld1q_f32(row + dk)), vcvt_f16_f32(vld1q_f32(row + dk + 4))));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) Sr_out[dk] = row[dk];
#endif
        }
    }
}

/* 0-ULP Exact Lazy-Replay rollback to state after verify token index `snap_idx` (0..n_snaps-1) */
static void q4_mtp_restore_snap(q4_state_t *st, const layer_weights_t *layers, cpu_pool_t *pool,
                                q4_mtp_snaps_t *sn, int snap_idx, int new_pos) {
    st->ple_prev1 = sn->ple_prev1[snap_idx];
    st->ple_prev2 = sn->ple_prev2[snap_idx];
    float *tp = st->ple_conv_state;
    st->ple_conv_state = sn->ple_conv[snap_idx];
    sn->ple_conv[snap_idx] = tp;
    for (int l = 0; l < Q4_LAYERS; l++) {
        if (!layers[l].is_full_attn) {
            float *tc = st->la_conv[l];
            st->la_conv[l] = sn->la_conv[snap_idx][l];
            sn->la_conv[snap_idx][l] = tc;
        }
    }
    la_replay_ctx_t rc = { st, layers, sn, snap_idx + 1 };
    if (pool) cpu_pool_run(pool, la_replay_worker, &rc);
    else la_replay_worker(0, 1, &rc);
    memcpy(st->qsa_pending_k, sn->qsa_pending_k[snap_idx], sizeof(st->qsa_pending_k));
    memcpy(st->qsa_blk_pos3d, sn->qsa_blk_pos3d[snap_idx], sizeof(st->qsa_blk_pos3d));
    st->pos = new_pos;
}

/* Replay Core GDN layers (cs..ce-1) for `n_steps` Pass-0 tokens into dst_S[l] (for 0-ULP MTP B>=2 loop) */
typedef struct {
    q4_state_f16_t **dst_S;
    const layer_weights_t *layers;
    const q4_mtp_snaps_t *sn;
    int cs, ce, n_steps;
} la_replay_core_ctx_t;

static void la_replay_core_worker(int tid, int nt, void *vctx) {
    const la_replay_core_ctx_t *c = (const la_replay_core_ctx_t *)vctx;
    const int n_steps = c->n_steps;
    int la_layers[Q4_LAYERS], total_jobs = 0;
    for (int l = c->cs; l < c->ce; l++) {
        if (!c->layers[l].is_full_attn) la_layers[total_jobs++] = l;
    }
    int total_heads = total_jobs * Q4_LA_HV;
    for (int job = tid; job < total_heads; job += nt) {
        int l  = la_layers[job / Q4_LA_HV];
        int hv = job % Q4_LA_HV;
        int hk = hv >> 1;
        const layer_weights_t *lw = &c->layers[l];
        float A_exp = -expf(bf16_to_f32(lw->la_A_log[hv]));
        float dt_b  = bf16_to_f32(lw->la_dt_bias[hv]);
        float betas[Q4_MTP_MAX_SNAPS], decays[Q4_MTP_MAX_SNAPS];
        for (int t = 0; t < n_steps; t++) {
            betas[t]  = sigmoid_f(c->sn->la_replay_b[l][t][hv]);
            decays[t] = expf(A_exp * softplus_f(c->sn->la_replay_a[l][t][hv] + dt_b));
        }
        const float *qkv_base = c->sn->la_replay_qkv[l];
        const q4_state_f16_t *S_in  = c->sn->la_S_prev[l] + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        q4_state_f16_t       *S_out = c->dst_S[l]         + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        float row[Q4_LA_DK] __attribute__((aligned(64)));
        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            const q4_state_f16_t *Sr_in  = S_in  + dv * Q4_LA_DK;
            q4_state_f16_t       *Sr_out = S_out + dv * Q4_LA_DK;
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                float16x8_t h8 = vld1q_f16(Sr_in + dk);
                vst1q_f32(row + dk,     vcvt_f32_f16(vget_low_f16(h8)));
                vst1q_f32(row + dk + 4, vcvt_f32_f16(vget_high_f16(h8)));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) row[dk] = Sr_in[dk];
#endif
            for (int t = 0; t < n_steps; t++) {
                const float *kh = qkv_base + (size_t)t * Q4_LA_QKV_DIM + 2048 + hk * Q4_LA_DK;
                const float *vh = qkv_base + (size_t)t * Q4_LA_QKV_DIM + 4096 + hv * Q4_LA_DV;
                float decay = decays[t], beta = betas[t];
#if defined(__aarch64__)
                float32x4_t vdec = vdupq_n_f32(decay), vmem0 = vdupq_n_f32(0.0f), vmem1 = vdupq_n_f32(0.0f);
                for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                    float32x4_t s0 = vmulq_f32(vld1q_f32(row + dk),     vdec);
                    float32x4_t s1 = vmulq_f32(vld1q_f32(row + dk + 4), vdec);
                    vst1q_f32(row + dk, s0); vst1q_f32(row + dk + 4, s1);
                    vmem0 = vfmaq_f32(vmem0, s0, vld1q_f32(kh + dk));
                    vmem1 = vfmaq_f32(vmem1, s1, vld1q_f32(kh + dk + 4));
                }
                float kv_mem = vaddvq_f32(vaddq_f32(vmem0, vmem1));
                float delta = (vh[dv] - kv_mem) * beta;
                float32x4_t vdel = vdupq_n_f32(delta);
                for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                    vst1q_f32(row + dk,     vfmaq_f32(vld1q_f32(row + dk),     vdel, vld1q_f32(kh + dk)));
                    vst1q_f32(row + dk + 4, vfmaq_f32(vld1q_f32(row + dk + 4), vdel, vld1q_f32(kh + dk + 4)));
                }
#else
                float kv_mem = 0.0f;
                for (int dk = 0; dk < Q4_LA_DK; dk++) { row[dk] *= decay; kv_mem += row[dk] * kh[dk]; }
                float delta = (vh[dv] - kv_mem) * beta;
                for (int dk = 0; dk < Q4_LA_DK; dk++) row[dk] += delta * kh[dk];
#endif
            }
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                vst1q_f16(Sr_out + dk, vcombine_f16(vcvt_f16_f32(vld1q_f32(row + dk)), vcvt_f16_f32(vld1q_f32(row + dk + 4))));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) Sr_out[dk] = row[dk];
#endif
        }
    }
}

/* Optional Vision Embedding Injection Descriptor (single image per turn, extensible) */
typedef struct {
    const float *emb; /* [n_vis * Q4_D] float embeddings from qwen4_vision.h, NULL if text-only */
    int start_idx;    /* index in prefill ids[] where first Q4_TOK_IMAGE_PAD begins */
    int n_vis;        /* gh * gw */
    int gh, gw;       /* merged visual grid (H/32, W/32) */
} q4_vis_inject_t;

/* ---------------- 2-Row x 8/4/2-Token Pre-Packed ARMv8.4 i8mm (vusmmlaq_s32) GEMM ---------------- */
#define Q4_PREFILL_DENSE_B 128

typedef struct {
    int B, K, gs;
    const int8_t *xp;   /* [B/2][ng][gs*2]: pre-interleaved 8B tok(2p) + 8B tok(2p+1) */
    const float  *sc_p; /* [B/2][ng][2] */
    const float  *sx_p; /* [B/2][ng][2] */
} xpack_t;

typedef struct {
    const qmat_t *m;
    const float *x_all;
    const xq_cpu_t *xqs;
    const xpack_t *pk;  /* optional pre-packed pairs for B >= 2 i8mm fast path */
    int B;
    float *y_all; /* layout: y_all[b * M + r] */
    int row_start;
    int row_end;  /* 0 => full [0, M) */
} gemm_ctx_t;

#if defined(__ARM_FEATURE_MATMUL_INT8)
typedef struct {
    const xq_cpu_t *xqs;
    int n_pairs, K, gs;
    int8_t *xp_buf;
    float  *sc_buf, *sx_buf;
} pack_xq_ctx_t;

static void pack_xq_pairs_worker(int tid, int nt, void *vctx) {
    const pack_xq_ctx_t *c = (const pack_xq_ctx_t *)vctx;
    int p0 = (c->n_pairs * tid) / nt, p1 = (c->n_pairs * (tid + 1)) / nt;
    const int K = c->K, gs = c->gs, ng = K / gs;
    for (int p = p0; p < p1; p++) {
        const xq_cpu_t *q0 = &c->xqs[2 * p + 0];
        const xq_cpu_t *q1 = &c->xqs[2 * p + 1];
        int8_t *dst = c->xp_buf + (size_t)p * (size_t)K * 2;
        float  *ds  = c->sc_buf + (size_t)p * (size_t)ng * 2;
        float  *dx  = c->sx_buf + (size_t)p * (size_t)ng * 2;
        for (int g = 0; g < ng; g++) {
            const int8_t *a0 = q0->q + g * gs;
            const int8_t *a1 = q1->q + g * gs;
            int8_t *dg = dst + g * gs * 2;
            for (int i = 0; i < gs; i += 8) {
                vst1q_s8(dg + i * 2, vcombine_s8(vld1_s8(a0 + i), vld1_s8(a1 + i)));
            }
            ds[g * 2 + 0] = q0->sc[g];
            ds[g * 2 + 1] = q1->sc[g];
            dx[g * 2 + 0] = q0->sx[g];
            dx[g * 2 + 1] = q1->sx[g];
        }
    }
}

static void pack_xq_pairs_par(cpu_pool_t *pool, const xq_cpu_t *xqs, int B, int K, int gs,
                              int8_t *xp_buf, float *sc_buf, float *sx_buf, xpack_t *pk_out) {
    pk_out->B = B; pk_out->K = K; pk_out->gs = gs;
    pk_out->xp = xp_buf; pk_out->sc_p = sc_buf; pk_out->sx_p = sx_buf;
    int n_pairs = B / 2;
    pack_xq_ctx_t ctx = { xqs, n_pairs, K, gs, xp_buf, sc_buf, sx_buf };
    if (pool && n_pairs >= 8 && (size_t)n_pairs * (size_t)K >= 32768) {
        cpu_pool_run(pool, pack_xq_pairs_worker, &ctx);
    } else {
        pack_xq_pairs_worker(0, 1, &ctx);
    }
}

static void pack_xq_pairs(const xq_cpu_t *xqs, int B, int K, int gs,
                          int8_t *xp_buf, float *sc_buf, float *sx_buf, xpack_t *pk_out) {
    pack_xq_pairs_par(NULL, xqs, B, K, gs, xp_buf, sc_buf, sx_buf, pk_out);
}

#define Q4_I8MM_STEP4_PK(acc, w0, w1, w2, w3, xp, off) do { \
    (acc) = vusmmlaq_s32((acc), (w0), vld1q_s8((xp) + (off) +  0)); \
    (acc) = vusmmlaq_s32((acc), (w1), vld1q_s8((xp) + (off) + 16)); \
    (acc) = vusmmlaq_s32((acc), (w2), vld1q_s8((xp) + (off) + 32)); \
    (acc) = vusmmlaq_s32((acc), (w3), vld1q_s8((xp) + (off) + 48)); \
} while (0)

#define Q4_I8MM_ACC_PK(fa, acc, vsr, vbr, sp, xp, g) do { \
    float32x2_t s2_ = vld1_f32((sp) + (g) * 2), x2_ = vld1_f32((xp) + (g) * 2); \
    (fa) = vfmaq_f32((fa), vmulq_f32((vsr), vcombine_f32(s2_, s2_)), vcvtq_f32_s32(acc)); \
    (fa) = vfmaq_f32((fa), (vbr), vcombine_f32(x2_, x2_)); \
} while (0)

#define Q4_I8MM_STEP4(acc, w0, w1, w2, w3, pA, pB, off) do { \
    (acc) = vusmmlaq_s32((acc), (w0), vcombine_s8(vld1_s8((pA) + (off) +  0), vld1_s8((pB) + (off) +  0))); \
    (acc) = vusmmlaq_s32((acc), (w1), vcombine_s8(vld1_s8((pA) + (off) +  8), vld1_s8((pB) + (off) +  8))); \
    (acc) = vusmmlaq_s32((acc), (w2), vcombine_s8(vld1_s8((pA) + (off) + 16), vld1_s8((pB) + (off) + 16))); \
    (acc) = vusmmlaq_s32((acc), (w3), vcombine_s8(vld1_s8((pA) + (off) + 24), vld1_s8((pB) + (off) + 24))); \
} while (0)

#define Q4_I8MM_ACC_F32(fa, acc, vsr, vbr, qA, qB, g) do { \
    float sc2_[2] = { (qA)->sc[(g)], (qB)->sc[(g)] }; \
    float sx2_[2] = { (qA)->sx[(g)], (qB)->sx[(g)] }; \
    float32x2_t s2_ = vld1_f32(sc2_), x2_ = vld1_f32(sx2_); \
    (fa) = vfmaq_f32((fa), vmulq_f32((vsr), vcombine_f32(s2_, s2_)), vcvtq_f32_s32(acc)); \
    (fa) = vfmaq_f32((fa), (vbr), vcombine_f32(x2_, x2_)); \
} while (0)

#define Q4_I8MM_STORE(fa, bA, bB, r, M, y_all) do { \
    float o4_[4]; vst1q_f32(o4_, (fa)); \
    (y_all)[(size_t)(bA) * (size_t)(M) + (r) + 0] = o4_[0]; \
    (y_all)[(size_t)(bB) * (size_t)(M) + (r) + 0] = o4_[1]; \
    (y_all)[(size_t)(bA) * (size_t)(M) + (r) + 1] = o4_[2]; \
    (y_all)[(size_t)(bB) * (size_t)(M) + (r) + 1] = o4_[3]; \
} while (0)
#endif

static void gemm_q4_g64_slice(int tid, int nt, void *vctx) {
    const gemm_ctx_t *c = (const gemm_ctx_t *)vctx;
    const qmat_t *m = c->m;
    const int M = m->out_dim, K = m->in_dim, ng = K / 64, B = c->B;
    const int rs = c->row_start;
    const int re = (c->row_end > 0) ? c->row_end : M;
    const int n_rows = re - rs;
    const int r0 = rs + (n_rows * tid) / nt, r1 = rs + (n_rows * (tid + 1)) / nt;
    const uint8_t *w4 = (const uint8_t *)m->w;
    const xq_cpu_t *xqs = c->xqs;
    const xpack_t *pk = c->pk;
    (void)pk;

    int r = r0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const uint8x16_t mask0f = vdupq_n_u8(0x0f);
    if (B >= 2 && pk && pk->xp && pk->gs == 64 && pk->K == K) {
        /* Peak 80 GMAC/s Pre-Packed 2-row x 8/4/2-tok i8mm kernel (single 16B vld1q_s8 loads!) */
        const int n_pairs = B / 2;
        for (; r + 1 < r1; r += 2) {
            const uint8_t  *wr0 = w4 + (size_t)(r + 0) * (size_t)(K / 2);
            const uint8_t  *wr1 = w4 + (size_t)(r + 1) * (size_t)(K / 2);
            const uint16_t *sr0 = m->s + (size_t)(r + 0) * (size_t)ng;
            const uint16_t *sr1 = m->s + (size_t)(r + 1) * (size_t)ng;
            const uint16_t *br0 = m->b + (size_t)(r + 0) * (size_t)ng;
            const uint16_t *br1 = m->b + (size_t)(r + 1) * (size_t)ng;
            int p = 0;

            for (; p + 3 < n_pairs; p += 4) {
                const int8_t *xp0 = pk->xp + (size_t)(p + 0) * (size_t)K * 2;
                const int8_t *xp1 = pk->xp + (size_t)(p + 1) * (size_t)K * 2;
                const int8_t *xp2 = pk->xp + (size_t)(p + 2) * (size_t)K * 2;
                const int8_t *xp3 = pk->xp + (size_t)(p + 3) * (size_t)K * 2;
                const float *s0 = pk->sc_p + (size_t)(p + 0) * ng * 2, *s1 = pk->sc_p + (size_t)(p + 1) * ng * 2;
                const float *s2 = pk->sc_p + (size_t)(p + 2) * ng * 2, *s3 = pk->sc_p + (size_t)(p + 3) * ng * 2;
                const float *x0 = pk->sx_p + (size_t)(p + 0) * ng * 2, *x1 = pk->sx_p + (size_t)(p + 1) * ng * 2;
                const float *x2 = pk->sx_p + (size_t)(p + 2) * ng * 2, *x3 = pk->sx_p + (size_t)(p + 3) * ng * 2;
                float32x4_t fa0 = vdupq_n_f32(0.0f), fa1 = vdupq_n_f32(0.0f);
                float32x4_t fa2 = vdupq_n_f32(0.0f), fa3 = vdupq_n_f32(0.0f);
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
                    const int go = g * 128;
                    int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0), d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);

                    uint8x16_t a0v = vld1q_u8(wg0), b0v = vld1q_u8(wg1);
                    uint8x16x2_t za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    uint8x16x2_t zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    uint8x16_t w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    uint8x16_t w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    uint8x16_t w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    uint8x16_t w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4_PK(d0, w0, w1, w2, w3, xp0, go);
                    Q4_I8MM_STEP4_PK(d1, w0, w1, w2, w3, xp1, go);
                    Q4_I8MM_STEP4_PK(d2, w0, w1, w2, w3, xp2, go);
                    Q4_I8MM_STEP4_PK(d3, w0, w1, w2, w3, xp3, go);

                    a0v = vld1q_u8(wg0 + 16); b0v = vld1q_u8(wg1 + 16);
                    za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4_PK(d0, w0, w1, w2, w3, xp0, go + 64);
                    Q4_I8MM_STEP4_PK(d1, w0, w1, w2, w3, xp1, go + 64);
                    Q4_I8MM_STEP4_PK(d2, w0, w1, w2, w3, xp2, go + 64);
                    Q4_I8MM_STEP4_PK(d3, w0, w1, w2, w3, xp3, go + 64);

                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_PK(fa0, d0, vsr, vbr, s0, x0, g);
                    Q4_I8MM_ACC_PK(fa1, d1, vsr, vbr, s1, x1, g);
                    Q4_I8MM_ACC_PK(fa2, d2, vsr, vbr, s2, x2, g);
                    Q4_I8MM_ACC_PK(fa3, d3, vsr, vbr, s3, x3, g);
                }
                int b = p * 2;
                Q4_I8MM_STORE(fa0, b + 0, b + 1, r, M, c->y_all);
                Q4_I8MM_STORE(fa1, b + 2, b + 3, r, M, c->y_all);
                Q4_I8MM_STORE(fa2, b + 4, b + 5, r, M, c->y_all);
                Q4_I8MM_STORE(fa3, b + 6, b + 7, r, M, c->y_all);
            }
            for (; p + 1 < n_pairs; p += 2) {
                const int8_t *xp0 = pk->xp + (size_t)(p + 0) * (size_t)K * 2;
                const int8_t *xp1 = pk->xp + (size_t)(p + 1) * (size_t)K * 2;
                const float *s0 = pk->sc_p + (size_t)(p + 0) * ng * 2, *s1 = pk->sc_p + (size_t)(p + 1) * ng * 2;
                const float *x0 = pk->sx_p + (size_t)(p + 0) * ng * 2, *x1 = pk->sx_p + (size_t)(p + 1) * ng * 2;
                float32x4_t fa0 = vdupq_n_f32(0.0f), fa1 = vdupq_n_f32(0.0f);
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
                    const int go = g * 128;
                    int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);

                    uint8x16_t a0v = vld1q_u8(wg0), b0v = vld1q_u8(wg1);
                    uint8x16x2_t za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    uint8x16x2_t zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    uint8x16_t w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    uint8x16_t w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    uint8x16_t w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    uint8x16_t w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4_PK(d0, w0, w1, w2, w3, xp0, go);
                    Q4_I8MM_STEP4_PK(d1, w0, w1, w2, w3, xp1, go);

                    a0v = vld1q_u8(wg0 + 16); b0v = vld1q_u8(wg1 + 16);
                    za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4_PK(d0, w0, w1, w2, w3, xp0, go + 64);
                    Q4_I8MM_STEP4_PK(d1, w0, w1, w2, w3, xp1, go + 64);

                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_PK(fa0, d0, vsr, vbr, s0, x0, g);
                    Q4_I8MM_ACC_PK(fa1, d1, vsr, vbr, s1, x1, g);
                }
                int b = p * 2;
                Q4_I8MM_STORE(fa0, b + 0, b + 1, r, M, c->y_all);
                Q4_I8MM_STORE(fa1, b + 2, b + 3, r, M, c->y_all);
            }
            if (p < n_pairs) {
                const int8_t *xp0 = pk->xp + (size_t)p * (size_t)K * 2;
                const float *s0 = pk->sc_p + (size_t)p * ng * 2, *x0 = pk->sx_p + (size_t)p * ng * 2;
                float32x4_t fa0 = vdupq_n_f32(0.0f);
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
                    const int go = g * 128;
                    int32x4_t d0 = vdupq_n_s32(0);

                    uint8x16_t a0v = vld1q_u8(wg0), b0v = vld1q_u8(wg1);
                    uint8x16x2_t za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    uint8x16x2_t zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    uint8x16_t w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    uint8x16_t w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    uint8x16_t w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    uint8x16_t w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4_PK(d0, w0, w1, w2, w3, xp0, go);

                    a0v = vld1q_u8(wg0 + 16); b0v = vld1q_u8(wg1 + 16);
                    za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4_PK(d0, w0, w1, w2, w3, xp0, go + 64);

                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_PK(fa0, d0, vsr, vbr, s0, x0, g);
                }
                int b = p * 2;
                Q4_I8MM_STORE(fa0, b + 0, b + 1, r, M, c->y_all);
            }
            if (B & 1) {
                const int b = B - 1;
                const xq_cpu_t *qb = &xqs[b];
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
                    const int8_t *qg = qb->q + g * 64;
                    int8x16_t x0 = vld1q_s8(qg), x1 = vld1q_s8(qg + 16), x2 = vld1q_s8(qg + 32), x3 = vld1q_s8(qg + 48);
                    uint8x16_t r0v = vld1q_u8(wg0), r1v = vld1q_u8(wg0 + 16);
                    uint8x16x2_t z0 = vzipq_u8(vandq_u8(r0v, mask0f), vshrq_n_u8(r0v, 4));
                    uint8x16x2_t z1 = vzipq_u8(vandq_u8(r1v, mask0f), vshrq_n_u8(r1v, 4));
                    int32x4_t vd0 = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), z0.val[0], x0), z1.val[0], x2);
                    int32x4_t vd1 = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), z0.val[1], x1), z1.val[1], x3);
                    acc0 += (bf16_to_f32(sr0[g]) * qb->sc[g]) * (float)vaddvq_s32(vaddq_s32(vd0, vd1)) + bf16_to_f32(br0[g]) * qb->sx[g];

                    r0v = vld1q_u8(wg1); r1v = vld1q_u8(wg1 + 16);
                    z0 = vzipq_u8(vandq_u8(r0v, mask0f), vshrq_n_u8(r0v, 4));
                    z1 = vzipq_u8(vandq_u8(r1v, mask0f), vshrq_n_u8(r1v, 4));
                    vd0 = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), z0.val[0], x0), z1.val[0], x2);
                    vd1 = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), z0.val[1], x1), z1.val[1], x3);
                    acc1 += (bf16_to_f32(sr1[g]) * qb->sc[g]) * (float)vaddvq_s32(vaddq_s32(vd0, vd1)) + bf16_to_f32(br1[g]) * qb->sx[g];
                }
                c->y_all[(size_t)b * (size_t)M + r + 0] = acc0;
                c->y_all[(size_t)b * (size_t)M + r + 1] = acc1;
            }
        }
    } else if (B >= 2) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t  *wr0 = w4 + (size_t)(r + 0) * (size_t)(K / 2);
            const uint8_t  *wr1 = w4 + (size_t)(r + 1) * (size_t)(K / 2);
            const uint16_t *sr0 = m->s + (size_t)(r + 0) * (size_t)ng;
            const uint16_t *sr1 = m->s + (size_t)(r + 1) * (size_t)ng;
            const uint16_t *br0 = m->b + (size_t)(r + 0) * (size_t)ng;
            const uint16_t *br1 = m->b + (size_t)(r + 1) * (size_t)ng;
            int b = 0;

            /* 2 rows x 8 tokens via vusmmlaq_s32: 1 nibble unpack for 8 tokens, ZERO horizontal addv! */
            for (; b + 7 < B; b += 8) {
                const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1], *q2 = &xqs[b + 2], *q3 = &xqs[b + 3];
                const xq_cpu_t *q4 = &xqs[b + 4], *q5 = &xqs[b + 5], *q6 = &xqs[b + 6], *q7 = &xqs[b + 7];
                float32x4_t fa01 = vdupq_n_f32(0.0f), fa23 = vdupq_n_f32(0.0f);
                float32x4_t fa45 = vdupq_n_f32(0.0f), fa67 = vdupq_n_f32(0.0f);
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
                    const int go = g * 64;
                    int32x4_t d01 = vdupq_n_s32(0), d23 = vdupq_n_s32(0);
                    int32x4_t d45 = vdupq_n_s32(0), d67 = vdupq_n_s32(0);

                    /* First 32 elements */
                    uint8x16_t a0v = vld1q_u8(wg0), b0v = vld1q_u8(wg1);
                    uint8x16x2_t za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    uint8x16x2_t zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    uint8x16_t w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    uint8x16_t w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    uint8x16_t w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    uint8x16_t w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4(d01, w0, w1, w2, w3, q0->q, q1->q, go);
                    Q4_I8MM_STEP4(d23, w0, w1, w2, w3, q2->q, q3->q, go);
                    Q4_I8MM_STEP4(d45, w0, w1, w2, w3, q4->q, q5->q, go);
                    Q4_I8MM_STEP4(d67, w0, w1, w2, w3, q6->q, q7->q, go);

                    /* Second 32 elements */
                    a0v = vld1q_u8(wg0 + 16); b0v = vld1q_u8(wg1 + 16);
                    za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4(d01, w0, w1, w2, w3, q0->q, q1->q, go + 32);
                    Q4_I8MM_STEP4(d23, w0, w1, w2, w3, q2->q, q3->q, go + 32);
                    Q4_I8MM_STEP4(d45, w0, w1, w2, w3, q4->q, q5->q, go + 32);
                    Q4_I8MM_STEP4(d67, w0, w1, w2, w3, q6->q, q7->q, go + 32);

                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_F32(fa01, d01, vsr, vbr, q0, q1, g);
                    Q4_I8MM_ACC_F32(fa23, d23, vsr, vbr, q2, q3, g);
                    Q4_I8MM_ACC_F32(fa45, d45, vsr, vbr, q4, q5, g);
                    Q4_I8MM_ACC_F32(fa67, d67, vsr, vbr, q6, q7, g);
                }
                Q4_I8MM_STORE(fa01, b + 0, b + 1, r, M, c->y_all);
                Q4_I8MM_STORE(fa23, b + 2, b + 3, r, M, c->y_all);
                Q4_I8MM_STORE(fa45, b + 4, b + 5, r, M, c->y_all);
                Q4_I8MM_STORE(fa67, b + 6, b + 7, r, M, c->y_all);
            }

            /* 2 rows x 4 tokens */
            for (; b + 3 < B; b += 4) {
                const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1], *q2 = &xqs[b + 2], *q3 = &xqs[b + 3];
                float32x4_t fa01 = vdupq_n_f32(0.0f), fa23 = vdupq_n_f32(0.0f);
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
                    const int go = g * 64;
                    int32x4_t d01 = vdupq_n_s32(0), d23 = vdupq_n_s32(0);

                    uint8x16_t a0v = vld1q_u8(wg0), b0v = vld1q_u8(wg1);
                    uint8x16x2_t za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    uint8x16x2_t zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    uint8x16_t w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    uint8x16_t w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    uint8x16_t w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    uint8x16_t w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4(d01, w0, w1, w2, w3, q0->q, q1->q, go);
                    Q4_I8MM_STEP4(d23, w0, w1, w2, w3, q2->q, q3->q, go);

                    a0v = vld1q_u8(wg0 + 16); b0v = vld1q_u8(wg1 + 16);
                    za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4(d01, w0, w1, w2, w3, q0->q, q1->q, go + 32);
                    Q4_I8MM_STEP4(d23, w0, w1, w2, w3, q2->q, q3->q, go + 32);

                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_F32(fa01, d01, vsr, vbr, q0, q1, g);
                    Q4_I8MM_ACC_F32(fa23, d23, vsr, vbr, q2, q3, g);
                }
                Q4_I8MM_STORE(fa01, b + 0, b + 1, r, M, c->y_all);
                Q4_I8MM_STORE(fa23, b + 2, b + 3, r, M, c->y_all);
            }

            /* 2 rows x 2 tokens (fast path for B=2 MTP verify!) */
            if (b + 1 < B) {
                const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1];
                float32x4_t fa01 = vdupq_n_f32(0.0f);
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
                    const int go = g * 64;
                    int32x4_t d01 = vdupq_n_s32(0);

                    uint8x16_t a0v = vld1q_u8(wg0), b0v = vld1q_u8(wg1);
                    uint8x16x2_t za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    uint8x16x2_t zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    uint8x16_t w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    uint8x16_t w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    uint8x16_t w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    uint8x16_t w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4(d01, w0, w1, w2, w3, q0->q, q1->q, go);

                    a0v = vld1q_u8(wg0 + 16); b0v = vld1q_u8(wg1 + 16);
                    za = vzipq_u8(vandq_u8(a0v, mask0f), vshrq_n_u8(a0v, 4));
                    zb = vzipq_u8(vandq_u8(b0v, mask0f), vshrq_n_u8(b0v, 4));
                    w0 = vcombine_u8(vget_low_u8(za.val[0]),  vget_low_u8(zb.val[0]));
                    w1 = vcombine_u8(vget_high_u8(za.val[0]), vget_high_u8(zb.val[0]));
                    w2 = vcombine_u8(vget_low_u8(za.val[1]),  vget_low_u8(zb.val[1]));
                    w3 = vcombine_u8(vget_high_u8(za.val[1]), vget_high_u8(zb.val[1]));
                    Q4_I8MM_STEP4(d01, w0, w1, w2, w3, q0->q, q1->q, go + 32);

                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_F32(fa01, d01, vsr, vbr, q0, q1, g);
                }
                Q4_I8MM_STORE(fa01, b + 0, b + 1, r, M, c->y_all);
                b += 2;
            }

            /* Odd trailing single token for both rows r and r+1 */
            if (b < B) {
                const xq_cpu_t *qb = &xqs[b];
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * 32, *wg1 = wr1 + g * 32;
                    const int8_t *qg = qb->q + g * 64;
                    int8x16_t x0 = vld1q_s8(qg), x1 = vld1q_s8(qg + 16), x2 = vld1q_s8(qg + 32), x3 = vld1q_s8(qg + 48);
                    uint8x16_t r0v = vld1q_u8(wg0), r1v = vld1q_u8(wg0 + 16);
                    uint8x16x2_t z0 = vzipq_u8(vandq_u8(r0v, mask0f), vshrq_n_u8(r0v, 4));
                    uint8x16x2_t z1 = vzipq_u8(vandq_u8(r1v, mask0f), vshrq_n_u8(r1v, 4));
                    int32x4_t vd0 = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), z0.val[0], x0), z1.val[0], x2);
                    int32x4_t vd1 = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), z0.val[1], x1), z1.val[1], x3);
                    acc0 += (bf16_to_f32(sr0[g]) * qb->sc[g]) * (float)vaddvq_s32(vaddq_s32(vd0, vd1)) + bf16_to_f32(br0[g]) * qb->sx[g];

                    r0v = vld1q_u8(wg1); r1v = vld1q_u8(wg1 + 16);
                    z0 = vzipq_u8(vandq_u8(r0v, mask0f), vshrq_n_u8(r0v, 4));
                    z1 = vzipq_u8(vandq_u8(r1v, mask0f), vshrq_n_u8(r1v, 4));
                    vd0 = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), z0.val[0], x0), z1.val[0], x2);
                    vd1 = vusdotq_s32(vusdotq_s32(vdupq_n_s32(0), z0.val[1], x1), z1.val[1], x3);
                    acc1 += (bf16_to_f32(sr1[g]) * qb->sc[g]) * (float)vaddvq_s32(vaddq_s32(vd0, vd1)) + bf16_to_f32(br1[g]) * qb->sx[g];
                }
                c->y_all[(size_t)b * (size_t)M + r + 0] = acc0;
                c->y_all[(size_t)b * (size_t)M + r + 1] = acc1;
            }
        }
    }
#endif

    for (; r < r1; r++) {
        const uint8_t  *wr = w4 + (size_t)r * (size_t)(K / 2);
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
#if defined(Q4_HAS_ARM_DOT)
        const uint8x16_t mask0f_d = vdupq_n_u8(0x0f);
        int b = 0;
        for (; b + 3 < B; b += 4) {
            const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1], *q2 = &xqs[b + 2], *q3 = &xqs[b + 3];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * 32;
                uint8x16_t r0v = vld1q_u8(wg), r1v = vld1q_u8(wg + 16);
                uint8x16x2_t z0 = vzipq_u8(vandq_u8(r0v, mask0f_d), vshrq_n_u8(r0v, 4));
                uint8x16x2_t z1 = vzipq_u8(vandq_u8(r1v, mask0f_d), vshrq_n_u8(r1v, 4));
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                const int go = g * 64;

                const int8_t *p0 = q0->q + go;
                int32x4_t d0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[0], vld1q_s8(p0)), z1.val[0], vld1q_s8(p0 + 32));
                int32x4_t e0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[1], vld1q_s8(p0 + 16)), z1.val[1], vld1q_s8(p0 + 48));
                a0 += (fs * q0->sc[g]) * (float)vaddvq_s32(vaddq_s32(d0, e0)) + fb * q0->sx[g];

                const int8_t *p1 = q1->q + go;
                int32x4_t d1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[0], vld1q_s8(p1)), z1.val[0], vld1q_s8(p1 + 32));
                int32x4_t e1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[1], vld1q_s8(p1 + 16)), z1.val[1], vld1q_s8(p1 + 48));
                a1 += (fs * q1->sc[g]) * (float)vaddvq_s32(vaddq_s32(d1, e1)) + fb * q1->sx[g];

                const int8_t *p2 = q2->q + go;
                int32x4_t d2 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[0], vld1q_s8(p2)), z1.val[0], vld1q_s8(p2 + 32));
                int32x4_t e2 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[1], vld1q_s8(p2 + 16)), z1.val[1], vld1q_s8(p2 + 48));
                a2 += (fs * q2->sc[g]) * (float)vaddvq_s32(vaddq_s32(d2, e2)) + fb * q2->sx[g];

                const int8_t *p3 = q3->q + go;
                int32x4_t d3 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[0], vld1q_s8(p3)), z1.val[0], vld1q_s8(p3 + 32));
                int32x4_t e3 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[1], vld1q_s8(p3 + 16)), z1.val[1], vld1q_s8(p3 + 48));
                a3 += (fs * q3->sc[g]) * (float)vaddvq_s32(vaddq_s32(d3, e3)) + fb * q3->sx[g];
            }
            c->y_all[(size_t)(b + 0) * (size_t)M + r] = a0;
            c->y_all[(size_t)(b + 1) * (size_t)M + r] = a1;
            c->y_all[(size_t)(b + 2) * (size_t)M + r] = a2;
            c->y_all[(size_t)(b + 3) * (size_t)M + r] = a3;
        }
        for (; b < B; b++) {
            const xq_cpu_t *qb = &xqs[b];
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * 32;
                const int8_t  *qg = qb->q + g * 64;
                uint8x16_t r0v = vld1q_u8(wg), r1v = vld1q_u8(wg + 16);
                uint8x16x2_t z0 = vzipq_u8(vandq_u8(r0v, mask0f_d), vshrq_n_u8(r0v, 4));
                uint8x16x2_t z1 = vzipq_u8(vandq_u8(r1v, mask0f_d), vshrq_n_u8(r1v, 4));
                int32x4_t vd0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[0], vld1q_s8(qg)),      z1.val[0], vld1q_s8(qg + 32));
                int32x4_t vd1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), z0.val[1], vld1q_s8(qg + 16)), z1.val[1], vld1q_s8(qg + 48));
                acc += (bf16_to_f32(sr[g]) * qb->sc[g]) * (float)vaddvq_s32(vaddq_s32(vd0, vd1)) + bf16_to_f32(br[g]) * qb->sx[g];
            }
            c->y_all[(size_t)b * (size_t)M + r] = acc;
        }
#else
        (void)xqs;
        for (int b = 0; b < B; b++) {
            const float *x = c->x_all + (size_t)b * (size_t)K;
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0.0f, sx = 0.0f;
                for (int i = 0; i < 32; i++) {
                    uint8_t byte = wr[g * 32 + i];
                    sw += (float)(byte & 0x0f) * x[g * 64 + 2 * i] + (float)(byte >> 4) * x[g * 64 + 2 * i + 1];
                    sx += x[g * 64 + 2 * i] + x[g * 64 + 2 * i + 1];
                }
                acc += sc * sw + bi * sx;
            }
            c->y_all[(size_t)b * (size_t)M + r] = acc;
        }
#endif
    }
}

static void gemm_q8_slice(int tid, int nt, void *vctx) {
    const gemm_ctx_t *c = (const gemm_ctx_t *)vctx;
    const qmat_t *m = c->m;
    const int M = m->out_dim, K = m->in_dim, gs = m->group_size, ng = K / gs, B = c->B;
    const int rs = c->row_start;
    const int re = (c->row_end > 0) ? c->row_end : M;
    const int n_rows = re - rs;
    const int r0 = rs + (n_rows * tid) / nt, r1 = rs + (n_rows * (tid + 1)) / nt;
    const uint8_t *w8 = (const uint8_t *)m->w;
    const xq_cpu_t *xqs = c->xqs;

    int r = r0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2) {
        for (; r + 1 < r1; r += 2) {
            const uint8_t  *wr0 = w8 + (size_t)(r + 0) * (size_t)K;
            const uint8_t  *wr1 = w8 + (size_t)(r + 1) * (size_t)K;
            const uint16_t *sr0 = m->s + (size_t)(r + 0) * (size_t)ng;
            const uint16_t *sr1 = m->s + (size_t)(r + 1) * (size_t)ng;
            const uint16_t *br0 = m->b + (size_t)(r + 0) * (size_t)ng;
            const uint16_t *br1 = m->b + (size_t)(r + 1) * (size_t)ng;
            int b = 0;

            for (; b + 3 < B; b += 4) {
                const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1], *q2 = &xqs[b + 2], *q3 = &xqs[b + 3];
                float32x4_t fa01 = vdupq_n_f32(0.0f), fa23 = vdupq_n_f32(0.0f);
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * gs, *wg1 = wr1 + g * gs;
                    const int go = g * gs;
                    int32x4_t d01 = vdupq_n_s32(0), d23 = vdupq_n_s32(0);
                    for (int i = 0; i < gs; i += 8) {
                        uint8x16_t wv = vcombine_u8(vld1_u8(wg0 + i), vld1_u8(wg1 + i));
                        d01 = vusmmlaq_s32(d01, wv, vcombine_s8(vld1_s8(q0->q + go + i), vld1_s8(q1->q + go + i)));
                        d23 = vusmmlaq_s32(d23, wv, vcombine_s8(vld1_s8(q2->q + go + i), vld1_s8(q3->q + go + i)));
                    }
                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_F32(fa01, d01, vsr, vbr, q0, q1, g);
                    Q4_I8MM_ACC_F32(fa23, d23, vsr, vbr, q2, q3, g);
                }
                Q4_I8MM_STORE(fa01, b + 0, b + 1, r, M, c->y_all);
                Q4_I8MM_STORE(fa23, b + 2, b + 3, r, M, c->y_all);
            }
            if (b + 1 < B) {
                const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1];
                float32x4_t fa01 = vdupq_n_f32(0.0f);
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * gs, *wg1 = wr1 + g * gs;
                    const int go = g * gs;
                    int32x4_t d01 = vdupq_n_s32(0);
                    for (int i = 0; i < gs; i += 8) {
                        uint8x16_t wv = vcombine_u8(vld1_u8(wg0 + i), vld1_u8(wg1 + i));
                        d01 = vusmmlaq_s32(d01, wv, vcombine_s8(vld1_s8(q0->q + go + i), vld1_s8(q1->q + go + i)));
                    }
                    float32x4_t vsr = vcombine_f32(vdup_n_f32(bf16_to_f32(sr0[g])), vdup_n_f32(bf16_to_f32(sr1[g])));
                    float32x4_t vbr = vcombine_f32(vdup_n_f32(bf16_to_f32(br0[g])), vdup_n_f32(bf16_to_f32(br1[g])));
                    Q4_I8MM_ACC_F32(fa01, d01, vsr, vbr, q0, q1, g);
                }
                Q4_I8MM_STORE(fa01, b + 0, b + 1, r, M, c->y_all);
                b += 2;
            }
            if (b < B) {
                const xq_cpu_t *qb = &xqs[b];
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int g = 0; g < ng; g++) {
                    const uint8_t *wg0 = wr0 + g * gs, *wg1 = wr1 + g * gs;
                    const int8_t *qg = qb->q + g * gs;
                    int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                    for (int i = 0; i < gs; i += 16) {
                        int8x16_t xv = vld1q_s8(qg + i);
                        d0 = vusdotq_s32(d0, vld1q_u8(wg0 + i), xv);
                        d1 = vusdotq_s32(d1, vld1q_u8(wg1 + i), xv);
                    }
                    acc0 += (bf16_to_f32(sr0[g]) * qb->sc[g]) * (float)vaddvq_s32(d0) + bf16_to_f32(br0[g]) * qb->sx[g];
                    acc1 += (bf16_to_f32(sr1[g]) * qb->sc[g]) * (float)vaddvq_s32(d1) + bf16_to_f32(br1[g]) * qb->sx[g];
                }
                c->y_all[(size_t)b * (size_t)M + r + 0] = acc0;
                c->y_all[(size_t)b * (size_t)M + r + 1] = acc1;
            }
        }
    }
#endif

    for (; r < r1; r++) {
        const uint8_t  *wr = w8 + (size_t)r * (size_t)K;
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
#if defined(Q4_HAS_ARM_DOT)
        int b = 0;
        for (; b + 3 < B; b += 4) {
            const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1], *q2 = &xqs[b + 2], *q3 = &xqs[b + 3];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * gs;
                const int go = g * gs;
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0), d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
                for (int i = 0; i < gs; i += 16) {
                    uint8x16_t wv = vld1q_u8(wg + i);
                    d0 = q4_usdot_u8(d0, wv, vld1q_s8(q0->q + go + i));
                    d1 = q4_usdot_u8(d1, wv, vld1q_s8(q1->q + go + i));
                    d2 = q4_usdot_u8(d2, wv, vld1q_s8(q2->q + go + i));
                    d3 = q4_usdot_u8(d3, wv, vld1q_s8(q3->q + go + i));
                }
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                a0 += (fs * q0->sc[g]) * (float)(vaddvq_s32(d0) + q4_u8_bias(q0, g)) + fb * q0->sx[g];
                a1 += (fs * q1->sc[g]) * (float)(vaddvq_s32(d1) + q4_u8_bias(q1, g)) + fb * q1->sx[g];
                a2 += (fs * q2->sc[g]) * (float)(vaddvq_s32(d2) + q4_u8_bias(q2, g)) + fb * q2->sx[g];
                a3 += (fs * q3->sc[g]) * (float)(vaddvq_s32(d3) + q4_u8_bias(q3, g)) + fb * q3->sx[g];
            }
            c->y_all[(size_t)(b + 0) * (size_t)M + r] = a0;
            c->y_all[(size_t)(b + 1) * (size_t)M + r] = a1;
            c->y_all[(size_t)(b + 2) * (size_t)M + r] = a2;
            c->y_all[(size_t)(b + 3) * (size_t)M + r] = a3;
        }
        if (b + 2 < B) {
            const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1], *q2 = &xqs[b + 2];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * gs;
                const int go = g * gs;
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0), d2 = vdupq_n_s32(0);
                for (int i = 0; i < gs; i += 16) {
                    uint8x16_t wv = vld1q_u8(wg + i);
                    d0 = q4_usdot_u8(d0, wv, vld1q_s8(q0->q + go + i));
                    d1 = q4_usdot_u8(d1, wv, vld1q_s8(q1->q + go + i));
                    d2 = q4_usdot_u8(d2, wv, vld1q_s8(q2->q + go + i));
                }
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                a0 += (fs * q0->sc[g]) * (float)(vaddvq_s32(d0) + q4_u8_bias(q0, g)) + fb * q0->sx[g];
                a1 += (fs * q1->sc[g]) * (float)(vaddvq_s32(d1) + q4_u8_bias(q1, g)) + fb * q1->sx[g];
                a2 += (fs * q2->sc[g]) * (float)(vaddvq_s32(d2) + q4_u8_bias(q2, g)) + fb * q2->sx[g];
            }
            c->y_all[(size_t)(b + 0) * (size_t)M + r] = a0;
            c->y_all[(size_t)(b + 1) * (size_t)M + r] = a1;
            c->y_all[(size_t)(b + 2) * (size_t)M + r] = a2;
            b += 3;
        } else if (b + 1 < B) {
            const xq_cpu_t *q0 = &xqs[b + 0], *q1 = &xqs[b + 1];
            float a0 = 0.0f, a1 = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * gs;
                const int go = g * gs;
                int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0);
                for (int i = 0; i < gs; i += 16) {
                    uint8x16_t wv = vld1q_u8(wg + i);
                    d0 = q4_usdot_u8(d0, wv, vld1q_s8(q0->q + go + i));
                    d1 = q4_usdot_u8(d1, wv, vld1q_s8(q1->q + go + i));
                }
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                a0 += (fs * q0->sc[g]) * (float)(vaddvq_s32(d0) + q4_u8_bias(q0, g)) + fb * q0->sx[g];
                a1 += (fs * q1->sc[g]) * (float)(vaddvq_s32(d1) + q4_u8_bias(q1, g)) + fb * q1->sx[g];
            }
            c->y_all[(size_t)(b + 0) * (size_t)M + r] = a0;
            c->y_all[(size_t)(b + 1) * (size_t)M + r] = a1;
            b += 2;
        }
        for (; b < B; b++) {
            const xq_cpu_t *qb = &xqs[b];
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                const uint8_t *wg = wr + g * gs;
                const int8_t  *qg = qb->q + g * gs;
                int32x4_t vd0 = vdupq_n_s32(0), vd1 = vdupq_n_s32(0);
                for (int i = 0; i < gs; i += 32) {
                    vd0 = q4_usdot_u8(vd0, vld1q_u8(wg + i),      vld1q_s8(qg + i));
                    vd1 = q4_usdot_u8(vd1, vld1q_u8(wg + i + 16), vld1q_s8(qg + i + 16));
                }
                acc += (bf16_to_f32(sr[g]) * qb->sc[g]) * (float)(vaddvq_s32(vaddq_s32(vd0, vd1)) + q4_u8_bias(qb, g)) + bf16_to_f32(br[g]) * qb->sx[g];
            }
            c->y_all[(size_t)b * (size_t)M + r] = acc;
        }
#else
        (void)xqs;
        for (int b = 0; b < B; b++) {
            const float *x = c->x_all + (size_t)b * (size_t)K;
            float acc = 0.0f;
            for (int g = 0; g < ng; g++) {
                float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0.0f, sx = 0.0f;
                for (int i = 0; i < gs; i++) { sw += (float)wr[g * gs + i] * x[g * gs + i]; sx += x[g * gs + i]; }
                acc += sc * sw + bi * sx;
            }
            c->y_all[(size_t)b * (size_t)M + r] = acc;
        }
#endif
    }
}

typedef struct {
    const float *x_all;
    int B, K, gs;
    xq_cpu_t *xqs;
} quant_x_ctx_t;

static void quantize_x_batch_worker(int tid, int nt, void *vctx) {
    const quant_x_ctx_t *c = (const quant_x_ctx_t *)vctx;
    int b0 = (c->B * tid) / nt, b1 = (c->B * (tid + 1)) / nt;
#if defined(Q4_HAS_ARM_DOT)
    for (int b = b0; b < b1; b++) quantize_x_cpu(c->x_all + (size_t)b * (size_t)c->K, c->K, c->gs, &c->xqs[b]);
#else
    for (int b = b0; b < b1; b++) c->xqs[b].gs = c->gs;
#endif
}

static void quantize_x_batch_par(cpu_pool_t *pool, const float *x_all, int B, int K, int gs, xq_cpu_t *xqs) {
    quant_x_ctx_t ctx = { x_all, B, K, gs, xqs };
    if (pool && B >= 8 && (size_t)B * (size_t)K >= 32768) {
        cpu_pool_run(pool, quantize_x_batch_worker, &ctx);
    } else {
        quantize_x_batch_worker(0, 1, &ctx);
    }
}

static void quantize_x_batch(const float *x_all, int B, int K, int gs, xq_cpu_t *xqs) {
    quantize_x_batch_par(NULL, x_all, B, K, gs, xqs);
}

static void qmat_gemm_cpu(cpu_pool_t *pool, const qmat_t *m, const float *x_all, int B, float *y_all);

static void qmat_gemm_cpu_rows_preq(cpu_pool_t *pool, const qmat_t *m, const float *x_all, const xq_cpu_t *xqs,
                                    int B, float *y_all, int row_start, int row_end) {
    if (row_end <= row_start) return;
    if (B > 0 && xqs && xqs[0].gs != m->group_size) {
        xq_cpu_t xqs_loc[4];
        xq_cpu_t *xq_use = (B <= 4) ? xqs_loc : (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
        quantize_x_batch_par(pool, x_all, B, m->in_dim, m->group_size, xq_use);
        qmat_gemm_cpu_rows_preq(pool, m, x_all, xq_use, B, y_all, row_start, row_end);
        if (xq_use != xqs_loc) free(xq_use);
        return;
    }
    xpack_t pk;
    memset(&pk, 0, sizeof(pk));
#if defined(__ARM_FEATURE_MATMUL_INT8)
    int8_t  xp_s[2 * 4096 * 2];
    float   sc_s[2 * 64 * 2], sx_s[2 * 64 * 2];
    int8_t *xp_buf = NULL;
    float  *sc_buf = NULL, *sx_buf = NULL;
    if (B >= 2 && m->bits == 4 && m->group_size == 64 && (row_end - row_start) >= 32) {
        int n_pairs = B / 2;
        int ng = m->in_dim / 64;
        if (B <= 4 && m->in_dim <= 4096) {
            pack_xq_pairs(xqs, B, m->in_dim, 64, xp_s, sc_s, sx_s, &pk);
        } else {
            xp_buf = (int8_t *)malloc((size_t)n_pairs * (size_t)m->in_dim * 2);
            sc_buf = (float  *)malloc((size_t)n_pairs * (size_t)ng * 2 * sizeof(float));
            sx_buf = (float  *)malloc((size_t)n_pairs * (size_t)ng * 2 * sizeof(float));
            if (xp_buf && sc_buf && sx_buf) {
                pack_xq_pairs_par(pool, xqs, B, m->in_dim, 64, xp_buf, sc_buf, sx_buf, &pk);
            }
        }
    }
#endif
    gemm_ctx_t ctx = { m, x_all, xqs, pk.xp ? &pk : NULL, B, y_all, row_start, row_end };
    int n_rows = row_end - row_start;
    if (m->bits == 4) {
        if (n_rows < 32) gemm_q4_g64_slice(0, 1, &ctx);
        else cpu_pool_run(pool, gemm_q4_g64_slice, &ctx);
    } else if (m->bits == 8) {
        if (n_rows < 64) gemm_q8_slice(0, 1, &ctx);
        else cpu_pool_run(pool, gemm_q8_slice, &ctx);
    } else {
        for (int b = 0; b < B; b++) {
            qmat_gemv_cpu(pool, m, x_all + (size_t)b * (size_t)m->in_dim, y_all + (size_t)b * (size_t)m->out_dim);
        }
    }
#if defined(__ARM_FEATURE_MATMUL_INT8)
    free(xp_buf); free(sc_buf); free(sx_buf);
#endif
}

static void qmat_gemm_cpu_preq(cpu_pool_t *pool, const qmat_t *m, const float *x_all, const xq_cpu_t *xqs, int B, float *y_all) {
    qmat_gemm_cpu_rows_preq(pool, m, x_all, xqs, B, y_all, 0, m->out_dim);
}

static void qmat_gemm_cpu(cpu_pool_t *pool, const qmat_t *m, const float *x_all, int B, float *y_all) {
    xq_cpu_t *xqs = (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    quantize_x_batch_par(pool, x_all, B, m->in_dim, m->group_size, xqs);
    qmat_gemm_cpu_preq(pool, m, x_all, xqs, B, y_all);
    free(xqs);
}

/* 4-token BF16 GEMM for MoE Router (256 x 2048 x B) with ARMv8.4 vbfdotq_f32! */
typedef struct {
    const uint16_t *w;
    int M, K, B;
    const float *x_all;
    const uint16_t *x_bf16;
    float *y_all;
} bf16_gemm_ctx_t;

static void bf16_gemm_slice(int tid, int nt, void *vctx) {
    const bf16_gemm_ctx_t *c = (const bf16_gemm_ctx_t *)vctx;
    int r0 = (c->M * tid) / nt, r1 = (c->M * (tid + 1)) / nt;
    for (int r = r0; r < r1; r++) {
        const uint16_t *wr = c->w + (size_t)r * (size_t)c->K;
        int b = 0;
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
        for (; b + 3 < c->B; b += 4) {
            const uint16_t *x0 = c->x_bf16 + (size_t)(b + 0) * c->K;
            const uint16_t *x1 = c->x_bf16 + (size_t)(b + 1) * c->K;
            const uint16_t *x2 = c->x_bf16 + (size_t)(b + 2) * c->K;
            const uint16_t *x3 = c->x_bf16 + (size_t)(b + 3) * c->K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (int col = 0; col < c->K; col += 8) {
                bfloat16x8_t wv = vreinterpretq_bf16_u16(vld1q_u16(wr + col));
                a0 = vbfdotq_f32(a0, wv, vreinterpretq_bf16_u16(vld1q_u16(x0 + col)));
                a1 = vbfdotq_f32(a1, wv, vreinterpretq_bf16_u16(vld1q_u16(x1 + col)));
                a2 = vbfdotq_f32(a2, wv, vreinterpretq_bf16_u16(vld1q_u16(x2 + col)));
                a3 = vbfdotq_f32(a3, wv, vreinterpretq_bf16_u16(vld1q_u16(x3 + col)));
            }
            c->y_all[(size_t)(b + 0) * c->M + r] = vaddvq_f32(a0);
            c->y_all[(size_t)(b + 1) * c->M + r] = vaddvq_f32(a1);
            c->y_all[(size_t)(b + 2) * c->M + r] = vaddvq_f32(a2);
            c->y_all[(size_t)(b + 3) * c->M + r] = vaddvq_f32(a3);
        }
        for (; b < c->B; b++) {
            const uint16_t *xb = c->x_bf16 + (size_t)b * c->K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int col = 0; col < c->K; col += 16) {
                a0 = vbfdotq_f32(a0, vreinterpretq_bf16_u16(vld1q_u16(wr + col)),     vreinterpretq_bf16_u16(vld1q_u16(xb + col)));
                a1 = vbfdotq_f32(a1, vreinterpretq_bf16_u16(vld1q_u16(wr + col + 8)), vreinterpretq_bf16_u16(vld1q_u16(xb + col + 8)));
            }
            c->y_all[(size_t)b * c->M + r] = vaddvq_f32(vaddq_f32(a0, a1));
        }
#elif defined(__aarch64__)
        for (; b + 3 < c->B; b += 4) {
            const float *x0 = c->x_all + (size_t)(b + 0) * c->K;
            const float *x1 = c->x_all + (size_t)(b + 1) * c->K;
            const float *x2 = c->x_all + (size_t)(b + 2) * c->K;
            const float *x3 = c->x_all + (size_t)(b + 3) * c->K;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
            for (int col = 0; col < c->K; col += 8) {
                uint16x8_t b16 = vld1q_u16(wr + col);
                float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b16), 16));
                float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b16), 16));
                a0 = vfmaq_f32(vfmaq_f32(a0, f0, vld1q_f32(x0 + col)), f1, vld1q_f32(x0 + col + 4));
                a1 = vfmaq_f32(vfmaq_f32(a1, f0, vld1q_f32(x1 + col)), f1, vld1q_f32(x1 + col + 4));
                a2 = vfmaq_f32(vfmaq_f32(a2, f0, vld1q_f32(x2 + col)), f1, vld1q_f32(x2 + col + 4));
                a3 = vfmaq_f32(vfmaq_f32(a3, f0, vld1q_f32(x3 + col)), f1, vld1q_f32(x3 + col + 4));
            }
            c->y_all[(size_t)(b + 0) * c->M + r] = vaddvq_f32(a0);
            c->y_all[(size_t)(b + 1) * c->M + r] = vaddvq_f32(a1);
            c->y_all[(size_t)(b + 2) * c->M + r] = vaddvq_f32(a2);
            c->y_all[(size_t)(b + 3) * c->M + r] = vaddvq_f32(a3);
        }
        for (; b < c->B; b++) {
            const float *xb = c->x_all + (size_t)b * c->K;
            float32x4_t va0 = vdupq_n_f32(0.0f), va1 = vdupq_n_f32(0.0f);
            for (int col = 0; col < c->K; col += 8) {
                uint16x8_t b16 = vld1q_u16(wr + col);
                float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b16), 16));
                float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b16), 16));
                va0 = vfmaq_f32(va0, f0, vld1q_f32(xb + col));
                va1 = vfmaq_f32(va1, f1, vld1q_f32(xb + col + 4));
            }
            c->y_all[(size_t)b * c->M + r] = vaddvq_f32(vaddq_f32(va0, va1));
        }
#else
        for (; b < c->B; b++) {
            const float *xb = c->x_all + (size_t)b * c->K;
            float acc = 0.0f;
            for (int col = 0; col < c->K; col++) acc += bf16_to_f32(wr[col]) * xb[col];
            c->y_all[(size_t)b * c->M + r] = acc;
        }
#endif
    }
}

static void bf16_gemm_par(cpu_pool_t *pool, const uint16_t *w, int M, int K, const float *x_all, int B, float *y_all) {
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
    uint16_t x_bf16_stack[Q4_MAX_BATCH * Q4_D];
    size_t n_el = (size_t)B * (size_t)K;
    uint16_t *x_bf16 = (n_el <= Q4_MAX_BATCH * Q4_D) ? x_bf16_stack : (uint16_t *)malloc(n_el * sizeof(uint16_t));
    for (size_t i = 0; i < n_el; i += 8) {
        bfloat16x8_t bv = vcombine_bf16(vcvt_bf16_f32(vld1q_f32(x_all + i)),
                                        vcvt_bf16_f32(vld1q_f32(x_all + i + 4)));
        vst1q_u16(x_bf16 + i, vreinterpretq_u16_bf16(bv));
    }
    bf16_gemm_ctx_t c = { w, M, K, B, x_all, x_bf16, y_all };
    cpu_pool_run(pool, bf16_gemm_slice, &c);
    if (x_bf16 != x_bf16_stack) free(x_bf16);
#else
    bf16_gemm_ctx_t c = { w, M, K, B, x_all, NULL, y_all };
    cpu_pool_run(pool, bf16_gemm_slice, &c);
#endif
}

/* ---------------- Hexagon v79 Batched Q4/Q6 GEMM Dispatch (B=2..4) ---------------- */
#ifdef Q4_HAS_HEXAGON_NPU
static void npu_submit_q4_gemm1(npu_ctx_t *npu, const qmat_t *mat, const float *x_all, int B) {
    size_t x_bytes = (size_t)B * (size_t)mat->in_dim * sizeof(float);
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x_all, x_bytes);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q4_GEMM;
    cmd.gemv.in_dim = (uint32_t)mat->in_dim;
    cmd.gemv.group_size = 64;
    cmd.gemv.n_mats = 1;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.batch = (uint32_t)B;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ mat->w_va, mat->s_va, mat->b_va, (uint32_t)mat->out_dim, Q4_NPU_IO_Y_OFF };
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

static void npu_finish_q4_gemm1(npu_ctx_t *npu, int out_dim, int B, float *y_all) {
    npu_dq_wait(npu);
    memcpy(y_all, npu->io_buf + Q4_NPU_IO_Y_OFF, (size_t)B * (size_t)out_dim * sizeof(float));
}

static void npu_submit_q4_gemm1_rows(npu_ctx_t *npu, const qmat_t *mat, const float *x_all,
                                     int B, int row0, int nrows) {
    size_t x_bytes = (size_t)B * (size_t)mat->in_dim * sizeof(float);
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x_all, x_bytes);
    uint32_t w_off = (uint32_t)((size_t)row0 * (size_t)(mat->in_dim / 2));
    uint32_t s_off = (uint32_t)((size_t)row0 * (size_t)(mat->in_dim / 64) * 2u);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q4_GEMM;
    cmd.gemv.in_dim = (uint32_t)mat->in_dim;
    cmd.gemv.group_size = 64;
    cmd.gemv.n_mats = 1;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.batch = (uint32_t)B;
    cmd.gemv.mats[0] = (q4_mat_desc_t){
        mat->w_va + w_off, mat->s_va + s_off, mat->b_va + s_off,
        (uint32_t)nrows, Q4_NPU_IO_Y_OFF
    };
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

static void npu_finish_q4_gemm1_rows(npu_ctx_t *npu, int out_dim, int B, int row0, int nrows, float *y_all) {
    npu_dq_wait(npu);
    const float *src = (const float *)(npu->io_buf + Q4_NPU_IO_Y_OFF);
    for (int b = 0; b < B; b++) {
        memcpy(y_all + (size_t)b * (size_t)out_dim + (size_t)row0,
               src + (size_t)b * (size_t)nrows, (size_t)nrows * sizeof(float));
    }
}

static inline int q4_row_split_count(int M, int pct) {
    if (pct <= 0) return 0;
    if (pct >= 100) return M;
    int r = ((M * pct / 100) + 31) & ~31;
    if (r < 32) r = 32;
    if (r > M) r = M;
    return r;
}

__attribute__((unused))
static void npu_submit_q4_gemm2(npu_ctx_t *npu, const qmat_t *m0, const qmat_t *m1, const float *x_all, int B) {
    size_t x_bytes = (size_t)B * (size_t)m0->in_dim * sizeof(float);
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x_all, x_bytes);
    uint32_t y0_sz = (uint32_t)B * (uint32_t)m0->out_dim * 4u;
    uint32_t y1_off = Q4_NPU_IO_Y_OFF + ((y0_sz + 63u) & ~63u);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q4_GEMM;
    cmd.gemv.in_dim = (uint32_t)m0->in_dim;
    cmd.gemv.group_size = 64;
    cmd.gemv.n_mats = 2;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.batch = (uint32_t)B;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ m0->w_va, m0->s_va, m0->b_va, (uint32_t)m0->out_dim, Q4_NPU_IO_Y_OFF };
    cmd.gemv.mats[1] = (q4_mat_desc_t){ m1->w_va, m1->s_va, m1->b_va, (uint32_t)m1->out_dim, y1_off };
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

__attribute__((unused))
static void npu_finish_q4_gemm2(npu_ctx_t *npu, int out0, int out1, int B, float *y0, float *y1) {
    npu_dq_wait(npu);
    size_t y0_bytes = (size_t)B * (size_t)out0 * sizeof(float);
    uint32_t y1_off = Q4_NPU_IO_Y_OFF + (((uint32_t)y0_bytes + 63u) & ~63u);
    memcpy(y0, npu->io_buf + Q4_NPU_IO_Y_OFF, y0_bytes);
    memcpy(y1, npu->io_buf + y1_off, (size_t)B * (size_t)out1 * sizeof(float));
}

/* F2b-1 + F3-2: Large-batch VTCM Q4 g64 GEMM + Macro-MoE telemetry */
static uint64_t g_npu_gl_calls = 0;
static double   g_npu_gl_dsp_s = 0.0, g_npu_gl_wait_s = 0.0, g_npu_gl_cp_s = 0.0;
static uint64_t g_npu_mm_exps = 0, g_npu_mm_toks = 0;
static double   g_npu_mm_dsp_s = 0.0;

static inline int npu_q4_gemm_large_supported(const q4_model_t *m, const qmat_t *mat) {
    if (!m->npu.enabled || !m->npu.dense_npu || !mat->w_va || mat->bits != 4 || mat->group_size != 64) return 0;
    int K = mat->in_dim;
    return (K == 256 || K == 512 || (K >= 2048 && (K & 2047) == 0 && K <= 8192));
}

static inline uint32_t npu_q4_gemm_large_yoff(int in_dim, int B) {
    size_t x_bytes = (size_t)B * (size_t)in_dim * sizeof(float);
    return ((uint32_t)x_bytes + 127u) & ~127u;
}

static void npu_submit_q4_gemm_large1(npu_ctx_t *npu, const qmat_t *mat, const float *x_all, int B) {
    size_t x_bytes = (size_t)B * (size_t)mat->in_dim * sizeof(float);
    uint32_t y_off = npu_q4_gemm_large_yoff(mat->in_dim, B);
    double tc0 = now_s();
    memcpy(npu->io_buf, x_all, x_bytes);
    g_npu_gl_cp_s += now_s() - tc0;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op         = Q4_OP_Q4_GEMM_LARGE;
    cmd.gemv.in_dim     = (uint32_t)mat->in_dim;
    cmd.gemv.group_size = 64u;
    cmd.gemv.n_mats     = 1u;
    cmd.gemv.x_off      = 0u;
    cmd.gemv.batch      = (uint32_t)B;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ mat->w_va, mat->s_va, mat->b_va, (uint32_t)mat->out_dim, y_off };
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)x_bytes, 0u,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

/* F5-lite: Auto-adaptive Dual-Chip split controller (anti-windup EMA step per op).
 * Automatically shifts work across cold (4.32 GHz) and thermally-capped (1.02-1.96 GHz) Oryon clocks
 * while Hexagon v79 runs at locked 2.11 GHz, keeping CPU wait ≈ 0 at every thermal point! */
typedef struct {
    float pct;
    float lo, hi;
    float step;
} npu_adapt_t;

static npu_adapt_t g_adapt_hc_inj = { 50.0f, 28.0f, 62.0f, 2.0f };
static npu_adapt_t g_adapt_hc_no  = { 46.0f, 26.0f, 62.0f, 2.0f };
static npu_adapt_t g_adapt_la_qkv = { 78.0f, 50.0f, 100.0f, 2.5f };
static npu_adapt_t g_adapt_gemm   = { 55.0f, 32.0f, 75.0f, 2.0f };
static npu_adapt_t g_adapt_faq_c1 = { 32.0f,  0.0f, 48.0f, 2.0f }; /* Wave-1 CPU fa_q token count */

static inline void npu_adapt_update(npu_adapt_t *a, double cpu_s, double wait_s, double dsp_s,
                                    int can_up, int can_dn) {
    double thr_hi = (dsp_s > 0.0005) ? (dsp_s * 0.08) : 0.00010;
    double thr_lo = (dsp_s > 0.0005) ? (dsp_s * 0.02) : 0.00003;
    if (wait_s > thr_hi) {
        if (can_dn) a->pct -= a->step;
    } else if (wait_s < thr_lo && cpu_s > dsp_s * 1.05) {
        if (can_up) a->pct += a->step;
    }
    if (a->pct < a->lo) a->pct = a->lo;
    if (a->pct > a->hi) a->pct = a->hi;
}

static void npu_finish_q4_gemm_large1_ex(npu_ctx_t *npu, int in_dim, int out_dim, int B, float *y_all,
                                         double *out_wait, double *out_dsp) {
    double tw0 = now_s();
    q4_npu_resp_t r = npu_dq_wait(npu);
    double tw1 = now_s();
    uint32_t y_off = npu_q4_gemm_large_yoff(in_dim, B);
    memcpy(y_all, npu->io_buf + y_off, (size_t)B * (size_t)out_dim * sizeof(float));
    double tw2 = now_s();
    double dsp_s = (double)r.dsp_us * 1e-6;
    double wait_s = tw1 - tw0;
    g_npu_gl_calls++;
    g_npu_gl_dsp_s  += dsp_s;
    g_npu_gl_wait_s += wait_s;
    g_npu_gl_cp_s   += tw2 - tw1;
    if (out_wait) *out_wait = wait_s;
    if (out_dsp)  *out_dsp  = dsp_s;
}

__attribute__((unused))
static void npu_finish_q4_gemm_large1(npu_ctx_t *npu, int in_dim, int out_dim, int B, float *y_all) {
    npu_finish_q4_gemm_large1_ex(npu, in_dim, out_dim, B, y_all, NULL, NULL);
}

static void npu_submit_q4_gemm_large2(npu_ctx_t *npu, const qmat_t *m0, const qmat_t *m1, const float *x_all, int B) {
    size_t x_bytes = (size_t)B * (size_t)m0->in_dim * sizeof(float);
    uint32_t y0_off = npu_q4_gemm_large_yoff(m0->in_dim, B);
    uint32_t y0_sz  = (uint32_t)B * (uint32_t)m0->out_dim * 4u;
    uint32_t y1_off = y0_off + ((y0_sz + 127u) & ~127u);
    double tc0 = now_s();
    memcpy(npu->io_buf, x_all, x_bytes);
    g_npu_gl_cp_s += now_s() - tc0;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op         = Q4_OP_Q4_GEMM_LARGE;
    cmd.gemv.in_dim     = (uint32_t)m0->in_dim;
    cmd.gemv.group_size = 64u;
    cmd.gemv.n_mats     = 2u;
    cmd.gemv.x_off      = 0u;
    cmd.gemv.batch      = (uint32_t)B;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ m0->w_va, m0->s_va, m0->b_va, (uint32_t)m0->out_dim, y0_off };
    cmd.gemv.mats[1]    = (q4_mat_desc_t){ m1->w_va, m1->s_va, m1->b_va, (uint32_t)m1->out_dim, y1_off };
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)x_bytes, 0u,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

static void npu_finish_q4_gemm_large2(npu_ctx_t *npu, int in_dim, int out0, int out1, int B, float *y0, float *y1) {
    double tw0 = now_s();
    q4_npu_resp_t r = npu_dq_wait(npu);
    double tw1 = now_s();
    uint32_t y0_off = npu_q4_gemm_large_yoff(in_dim, B);
    size_t y0_bytes = (size_t)B * (size_t)out0 * sizeof(float);
    uint32_t y1_off = y0_off + (((uint32_t)y0_bytes + 127u) & ~127u);
    memcpy(y0, npu->io_buf + y0_off, y0_bytes);
    memcpy(y1, npu->io_buf + y1_off, (size_t)B * (size_t)out1 * sizeof(float));
    double tw2 = now_s();
    g_npu_gl_calls++;
    g_npu_gl_dsp_s  += (double)r.dsp_us * 1e-6;
    g_npu_gl_wait_s += tw1 - tw0;
    g_npu_gl_cp_s   += tw2 - tw1;
}

/* F4-2: Large-batch VTCM Fused mHC Collapse (B=1..64, down+silu+up+collapse -> 512 KB x_in, 0 mv_all DMA!) */
static void npu_submit_hc_collapse_large(npu_ctx_t *npu, const hc_weights_t *hc, const float *Hn_all, int B) {
    uint32_t x_bytes = (uint32_t)B * Q4_CD * 4u;
    uint32_t y_off   = (x_bytes + 127u) & ~127u;
    double tc0 = now_s();
    memcpy(npu->io_buf, Hn_all, x_bytes);
    g_npu_gl_cp_s += now_s() - tc0;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hc.op        = Q4_OP_HC_COLLAPSE_LARGE;
    cmd.hc.batch     = (uint32_t)B;
    cmd.hc.down_w_va = hc->down.w_va; cmd.hc.down_s_va = hc->down.s_va; cmd.hc.down_b_va = hc->down.b_va;
    cmd.hc.up_w_va   = hc->up.w_va;   cmd.hc.up_s_va   = hc->up.s_va;   cmd.hc.up_b_va   = hc->up.b_va;
    cmd.hc.x_off     = 0u;
    cmd.hc.y_off     = y_off;
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, x_bytes, 0u,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

static void npu_finish_hc_collapse_large_ex(npu_ctx_t *npu, int B, float *x_in_all,
                                            double *out_wait, double *out_dsp) {
    double tw0 = now_s();
    q4_npu_resp_t r = npu_dq_wait(npu);
    double tw1 = now_s();
    uint32_t y_off = ((uint32_t)B * Q4_CD * 4u + 127u) & ~127u;
    memcpy(x_in_all, npu->io_buf + y_off, (size_t)B * Q4_D * sizeof(float));
    double tw2 = now_s();
    double dsp_s = (double)r.dsp_us * 1e-6;
    double wait_s = tw1 - tw0;
    g_npu_gl_calls++;
    g_npu_gl_dsp_s  += dsp_s;
    g_npu_gl_wait_s += wait_s;
    g_npu_gl_cp_s   += tw2 - tw1;
    if (out_wait) *out_wait = wait_s;
    if (out_dsp)  *out_dsp  = dsp_s;
}

/* Dual-Chip Large-Batch GEMM: Hexagon v79 handles first n_npu tokens || 8 Oryon cores handle remaining tokens! */
static void qmat_gemm_dual_large(q4_model_t *m, const qmat_t *mat, const float *x_all, const xq_cpu_t *xqs,
                                 int B, float *y_all) {
    if (B >= 16 && npu_q4_gemm_large_supported(m, mat)) {
        uint32_t per_tok = ((uint32_t)mat->in_dim + (uint32_t)mat->out_dim) * 4u;
        int max_b = (int)((Q4_NPU_IO_TOTAL - 256u) / per_tok);
        if (max_b > Q4_GEMM_L_MAX_B) max_b = Q4_GEMM_L_MAX_B;
        if (max_b > B) max_b = B;
        int n_npu = (int)(B * g_adapt_gemm.pct * 0.01f + 0.5f);
        if (n_npu > max_b) n_npu = max_b;
        if (n_npu >= 8) {
            int n_cpu = B - n_npu;
            npu_submit_q4_gemm_large1(&m->npu, mat, x_all, n_npu);
            double tc0 = now_s();
            if (n_cpu > 0) {
                const float *xc = x_all + (size_t)n_npu * (size_t)mat->in_dim;
                float       *yc = y_all + (size_t)n_npu * (size_t)mat->out_dim;
                if (xqs) qmat_gemm_cpu_preq(&m->pool, mat, xc, xqs + n_npu, n_cpu, yc);
                else     qmat_gemm_cpu(&m->pool, mat, xc, n_cpu, yc);
            }
            double cpu_s = now_s() - tc0, wait_s = 0.0, dsp_s = 0.0;
            npu_finish_q4_gemm_large1_ex(&m->npu, mat->in_dim, mat->out_dim, n_npu, y_all, &wait_s, &dsp_s);
            if (B >= 64) npu_adapt_update(&g_adapt_gemm, cpu_s, wait_s, dsp_s, n_npu < max_b, n_npu > 8);
            return;
        }
    }
    if (xqs) qmat_gemm_cpu_preq(&m->pool, mat, x_all, xqs, B, y_all);
    else     qmat_gemm_cpu(&m->pool, mat, x_all, B, y_all);
}

/* F2a-5: Fused VTCM out_proj(4096->2048) + residual inject + RMSNorm + mlp_hc in 1 DSP call! */
__attribute__((unused))
static void npu_run_out_res_hc_batch(npu_ctx_t *npu, const qmat_t *out_m, const hc_weights_t *mlp_hc,
                                     const float *x_in_proj, const float *H_in, const float *inj_in,
                                     int B, float *x_mlp_out, float *inj_mlp_out, float *H_out) {
    size_t x_bytes   = (size_t)B * (size_t)out_m->in_dim * sizeof(float);
    uint32_t h_off   = Q4_NPU_IO_X_OFF + (((uint32_t)x_bytes + 127u) & ~127u);
    size_t h_bytes   = (size_t)B * Q4_CD * sizeof(float);
    uint32_t inj_off = h_off + (uint32_t)h_bytes;
    size_t inj_bytes = (size_t)B * Q4_C * sizeof(float);
    uint32_t in_sz   = (inj_off + (uint32_t)inj_bytes + 63u) & ~63u;

    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x_in_proj, x_bytes);
    memcpy(npu->io_buf + h_off, H_in, h_bytes);
    memcpy(npu->io_buf + inj_off, inj_in, inj_bytes);

    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.out_hc.op         = Q4_OP_OUT_RES_HC_BATCH;
    cmd.out_hc.batch      = (uint32_t)B;
    cmd.out_hc.in_dim     = (uint32_t)out_m->in_dim;
    cmd.out_hc.out_w_va   = out_m->w_va;
    cmd.out_hc.out_s_va   = out_m->s_va;
    cmd.out_hc.out_b_va   = out_m->b_va;
    cmd.out_hc.hc_norm_va = mlp_hc->hc_norm_va;
    cmd.out_hc.down_w_va  = mlp_hc->down.w_va;
    cmd.out_hc.down_s_va  = mlp_hc->down.s_va;
    cmd.out_hc.down_b_va  = mlp_hc->down.b_va;
    cmd.out_hc.up_w_va    = mlp_hc->up.w_va;
    cmd.out_hc.up_s_va    = mlp_hc->up.s_va;
    cmd.out_hc.up_b_va    = mlp_hc->up.b_va;
    cmd.out_hc.inj_w_va   = mlp_hc->inject.w_va;
    cmd.out_hc.inj_s_va   = mlp_hc->inject.s_va;
    cmd.out_hc.inj_b_va   = mlp_hc->inject.b_va;
    cmd.out_hc.x_off      = Q4_NPU_IO_X_OFF;
    cmd.out_hc.h_off      = h_off;
    cmd.out_hc.inj_in_off = inj_off;
    cmd.out_hc.y_off      = Q4_NPU_IO_Y_OFF;

    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, in_sz, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
    npu_dq_wait(npu);

    size_t xm_bytes = (size_t)B * Q4_D * sizeof(float);
    memcpy(x_mlp_out, npu->io_buf + Q4_NPU_IO_Y_OFF, xm_bytes);
    memcpy(inj_mlp_out, npu->io_buf + Q4_NPU_IO_Y_OFF + xm_bytes, inj_bytes);
    memcpy(H_out, npu->io_buf + Q4_NPU_IO_Y_OFF + xm_bytes + 128u, h_bytes);
}

static void run_lm_head_batch(q4_model_t *m, const float *x_all, int B, float *logits_all) {
    if (B == 1) { run_lm_head(m, x_all, logits_all); return; }
    if (m->npu.enabled && m->dense.lm_head_npu_split && B <= 4) {
        run_lm_head_top48_npu(m, x_all, B);
        return;
    }
    m->has_top48 = 0;
    for (int b = 0; b < B; b++) {
        qmat_gemv_cpu(&m->pool, &m->lm_head, x_all + (size_t)b * Q4_D, logits_all + (size_t)b * Q4_VOCAB);
    }
}
#else
static void run_lm_head_batch(q4_model_t *m, const float *x_all, int B, float *logits_all) {
    for (int b = 0; b < B; b++) run_lm_head(m, x_all + (size_t)b * Q4_D, logits_all + (size_t)b * Q4_VOCAB);
}
#endif

/* ---------------- Batched Sub-Layer Implementations ---------------- */
typedef struct {
    const float    *H_all;
    const uint16_t *hc_norm;
    float          *Hn_all;
    int             B;
} hc_rmsnorm_ctx_t;

static void hc_rmsnorm_worker(int tid, int nt, void *vctx) {
    const hc_rmsnorm_ctx_t *c = (const hc_rmsnorm_ctx_t *)vctx;
    int b0 = (c->B * tid) / nt, b1 = (c->B * (tid + 1)) / nt;
    for (int b = b0; b < b1; b++) {
        rmsnorm_0centered(c->H_all + (size_t)b * Q4_CD, c->hc_norm, Q4_CD, Q4_D, c->Hn_all + (size_t)b * Q4_CD);
    }
}

typedef struct {
    const float *mv_all;
    const float *Hn_all;
    float       *x_in_all;
    int          B;
} hc_coll_ctx_t;

static void hc_coll_worker(int tid, int nt, void *vctx) {
    const hc_coll_ctx_t *c = (const hc_coll_ctx_t *)vctx;
    int b0 = (c->B * tid) / nt, b1 = (c->B * (tid + 1)) / nt;
    for (int b = b0; b < b1; b++) {
        const float *mv = c->mv_all + (size_t)b * Q4_CD;
        const float *Hn = c->Hn_all + (size_t)b * Q4_CD;
        float *x_in = c->x_in_all + (size_t)b * Q4_D;
#if defined(__aarch64__)
        float32x4_t vq = vdupq_n_f32(0.25f);
        for (int d = 0; d < Q4_D; d += 4) {
            float32x4_t acc = vmulq_f32(fast_sigmoidq_f32(vld1q_f32(mv + 0 * Q4_D + d)), vld1q_f32(Hn + 0 * Q4_D + d));
            acc = vfmaq_f32(acc, fast_sigmoidq_f32(vld1q_f32(mv + 1 * Q4_D + d)), vld1q_f32(Hn + 1 * Q4_D + d));
            acc = vfmaq_f32(acc, fast_sigmoidq_f32(vld1q_f32(mv + 2 * Q4_D + d)), vld1q_f32(Hn + 2 * Q4_D + d));
            acc = vfmaq_f32(acc, fast_sigmoidq_f32(vld1q_f32(mv + 3 * Q4_D + d)), vld1q_f32(Hn + 3 * Q4_D + d));
            vst1q_f32(x_in + d, vmulq_f32(acc, vq));
        }
#else
        for (int d = 0; d < Q4_D; d++) {
            float acc = 0.0f;
            for (int s = 0; s < Q4_C; s++) acc += sigmoid_f(mv[s * Q4_D + d]) * Hn[s * Q4_D + d];
            x_in[d] = 0.25f * acc;
        }
#endif
    }
}

/* F4-2: Collapse from ALREADY-normalized Hn_all[B][8192] (enables L2-hot fused inject_res + rmsnorm!) */
static void hc_collapse_batch_prenorm(q4_model_t *m, const hc_weights_t *hc, const float *Hn_all, int B,
                                      float *x_in_all, float *inj_all) {
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B >= 2 && B <= 4 &&
        hc->down.w_va && hc->down.bits == 4 && hc->up.w_va && hc->up.bits == 4 &&
        (!inj_all || hc->inject.w_va)) {
        npu_submit_hc_collapse_batch(&m->npu, hc, Hn_all, B, inj_all != NULL);
        npu_finish_hc_collapse_batch(&m->npu, B, x_in_all, inj_all);
        return;
    }
    if (B >= 16 && npu_q4_gemm_large_supported(m, &hc->down) && npu_q4_gemm_large_supported(m, &hc->up)) {
        /* F4-2 + F5-lite Auto-Adaptive Dual-Chip Fused HC: Hexagon v79 Q4_OP_HC_COLLAPSE_LARGE(n_npu)
         * CONCURRENTLY while 8 Oryon cores run inject(B) + down/silu/up/collapse(n_cpu)! */
        npu_adapt_t *ap = inj_all ? &g_adapt_hc_inj : &g_adapt_hc_no;
        int cap = (B < Q4_GEMM_L_MAX_B) ? B : Q4_GEMM_L_MAX_B;
        int n_npu = (int)(B * ap->pct * 0.01f + 0.5f);
        if (n_npu < 8) n_npu = 8;
        if (n_npu > cap) n_npu = cap;
        int n_cpu = B - n_npu;
        npu_submit_hc_collapse_large(&m->npu, hc, Hn_all, n_npu);
        double tc0 = now_s();

        int nq_start = inj_all ? 0 : n_npu;
        int nq_cnt   = B - nq_start;
        xq_cpu_t *xq_h = (xq_cpu_t *)malloc((size_t)nq_cnt * sizeof(xq_cpu_t));
        quantize_x_batch_par(&m->pool, Hn_all + (size_t)nq_start * Q4_CD, nq_cnt, Q4_CD, 64, xq_h);
        if (inj_all) {
            float raw_inj[Q4_PREFILL_DENSE_B * Q4_C];
            qmat_gemm_cpu_preq(&m->pool, &hc->inject, Hn_all, xq_h, B, raw_inj);
            for (int i = 0; i < B * Q4_C; i++) inj_all[i] = 2.0f * sigmoid_f(raw_inj[i] * 0.25f);
        }
        if (n_cpu > 0) {
            float z_cpu[Q4_PREFILL_DENSE_B * Q4_HC_R];
            const float *Hn_c = Hn_all + (size_t)n_npu * Q4_CD;
            const xq_cpu_t *xq_c = xq_h + (n_npu - nq_start);
            qmat_gemm_cpu_preq(&m->pool, &hc->down, Hn_c, xq_c, n_cpu, z_cpu);
#if defined(__aarch64__)
            float32x4_t vq = vdupq_n_f32(0.25f);
            for (int i = 0; i < n_cpu * Q4_HC_R; i += 4) {
                vst1q_f32(z_cpu + i, fast_siluq_f32(vmulq_f32(vld1q_f32(z_cpu + i), vq)));
            }
#else
            for (int i = 0; i < n_cpu * Q4_HC_R; i++) z_cpu[i] = silu_f(z_cpu[i] * 0.25f);
#endif
            float *mv_cpu = (float *)malloc((size_t)n_cpu * Q4_CD * sizeof(float));
            qmat_gemm_cpu(&m->pool, &hc->up, z_cpu, n_cpu, mv_cpu);
            hc_coll_ctx_t cc = { mv_cpu, Hn_c, x_in_all + (size_t)n_npu * Q4_D, n_cpu };
            if (n_cpu >= 8) cpu_pool_run(&m->pool, hc_coll_worker, &cc);
            else            hc_coll_worker(0, 1, &cc);
            free(mv_cpu);
        }
        free(xq_h);
        double cpu_s = now_s() - tc0, wait_s = 0.0, dsp_s = 0.0;
        npu_finish_hc_collapse_large_ex(&m->npu, n_npu, x_in_all, &wait_s, &dsp_s);
        if (B >= 64) npu_adapt_update(ap, cpu_s, wait_s, dsp_s, n_npu < cap, n_npu > 8);
        return;
    }
#endif
    float z_all[Q4_PREFILL_DENSE_B * Q4_HC_R];
    xq_cpu_t *xq_h = (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    if (B >= 16) quantize_x_batch_par(&m->pool, Hn_all, B, Q4_CD, 64, xq_h);
    else         quantize_x_batch(Hn_all, B, Q4_CD, 64, xq_h);
    qmat_gemm_cpu_preq(&m->pool, &hc->down, Hn_all, xq_h, B, z_all);
    if (inj_all) {
        float raw_inj[Q4_PREFILL_DENSE_B * Q4_C];
        qmat_gemm_cpu_preq(&m->pool, &hc->inject, Hn_all, xq_h, B, raw_inj);
        for (int i = 0; i < B * Q4_C; i++) inj_all[i] = 2.0f * sigmoid_f(raw_inj[i] * 0.25f);
    }
    free(xq_h);
#if defined(__aarch64__)
    {
        float32x4_t vq = vdupq_n_f32(0.25f);
        for (int i = 0; i < B * Q4_HC_R; i += 4) {
            vst1q_f32(z_all + i, fast_siluq_f32(vmulq_f32(vld1q_f32(z_all + i), vq)));
        }
    }
#else
    for (int i = 0; i < B * Q4_HC_R; i++) z_all[i] = silu_f(z_all[i] * 0.25f);
#endif
    float *mv_all = (float *)malloc((size_t)B * Q4_CD * sizeof(float));
    qmat_gemm_cpu(&m->pool, &hc->up, z_all, B, mv_all);
    hc_coll_ctx_t cc = { mv_all, Hn_all, x_in_all, B };
    if (B >= 16) cpu_pool_run(&m->pool, hc_coll_worker, &cc);
    else         hc_coll_worker(0, 1, &cc);
    free(mv_all);
}

static void hc_collapse_batch_cpu(q4_model_t *m, const hc_weights_t *hc, const float *H_all, int B,
                                  float *Hn_all, float *x_in_all, float *inj_all) {
    if (B == 1) {
        hc_collapse_cpu(m, hc, H_all, Hn_all, x_in_all, inj_all);
        return;
    }
    if (B >= 16) {
        hc_rmsnorm_ctx_t rc = { H_all, hc->hc_norm, Hn_all, B };
        cpu_pool_run(&m->pool, hc_rmsnorm_worker, &rc);
    } else {
        for (int b = 0; b < B; b++) {
            rmsnorm_0centered(H_all + (size_t)b * Q4_CD, hc->hc_norm, Q4_CD, Q4_D, Hn_all + (size_t)b * Q4_CD);
        }
    }
    hc_collapse_batch_prenorm(m, hc, Hn_all, B, x_in_all, inj_all);
}

static void hc_collapse_batch_ex(q4_model_t *m, const hc_weights_t *hc, const float *H_all, int B,
                                 float *Hn_all, float *x_in_all, float *inj_all, uint32_t sh_exp_va) {
    if (B == 1) {
        hc_collapse(m, hc, H_all, Hn_all, x_in_all, inj_all);
        return;
    }
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B >= 2 && B <= 4 &&
        hc->down.w_va && hc->down.bits == 4 && hc->up.w_va && hc->up.bits == 4 &&
        (!inj_all || hc->inject.w_va)) {
        /* F1a: Single-read Hexagon v79 Q4_OP_HC_COLLAPSE_BATCH (reads 178 MB 1x instead of 2x!) */
        for (int b = 0; b < B; b++) {
            rmsnorm_0centered(H_all + (size_t)b * Q4_CD, hc->hc_norm, Q4_CD, Q4_D, Hn_all + (size_t)b * Q4_CD);
        }
        npu_submit_hc_collapse_batch_ex(&m->npu, hc, Hn_all, B, inj_all != NULL, sh_exp_va);
        npu_finish_hc_collapse_batch(&m->npu, B, x_in_all, inj_all);
        return;
    }
#else
    (void)sh_exp_va;
#endif
    hc_collapse_batch_cpu(m, hc, H_all, B, Hn_all, x_in_all, inj_all);
}

static void hc_collapse_batch(q4_model_t *m, const hc_weights_t *hc, const float *H_all, int B,
                              float *Hn_all, float *x_in_all, float *inj_all) {
    hc_collapse_batch_ex(m, hc, H_all, B, Hn_all, x_in_all, inj_all, 0u);
}

typedef struct {
    int fd_engram;
    int engram_bf16;
    int B;
    const int64_t *row_ids; /* [B * Q4_PLE_HEADS] */
    float *e_ple_all;       /* [B * Q4_D] */
} ple_batch_io_ctx_t;

static void ple_batch_io_worker(int tid, int nt, void *vctx) {
    ple_batch_io_ctx_t *c = (ple_batch_io_ctx_t *)vctx;
    int total = c->B * Q4_PLE_HEADS;
    for (int idx = tid; idx < total; idx += nt) {
        int b = idx / Q4_PLE_HEADS;
        int h = idx % Q4_PLE_HEADS;
        q4_ple_read_row(c->fd_engram, c->engram_bf16, c->row_ids[idx],
                        c->e_ple_all + (size_t)b * Q4_D + h * Q4_PLE_HDIM);
    }
}

static void run_ple_engram_batch(q4_model_t *m, const int32_t *toks, int B, float *H_all, q4_mtp_snaps_t *sn) {
    if (B == 1) {
        run_ple_engram(m, toks[0], H_all);
        if (sn && 0 < sn->n_snaps) {
            sn->ple_prev1[0] = m->state.ple_prev1;
            sn->ple_prev2[0] = m->state.ple_prev2;
            memcpy(sn->ple_conv[0], m->state.ple_conv_state, 9 * Q4_CD * sizeof(float));
        }
        return;
    }

    int use_prefetched = (m->ple_prefetched == B && B <= 4);
    if (use_prefetched) {
        double t0 = now_s();
        ple_prefetch_wait();
        m->ple_prefetched = 0;
        m->ple_io_s += now_s() - t0;
    }

    float *e_chunk     = (float *)malloc(Q4_MAX_BATCH * Q4_D * sizeof(float));
    float *k_raw_chunk = (float *)malloc(Q4_MAX_BATCH * Q4_CD * sizeof(float));
    float *v_chunk     = (float *)malloc(Q4_MAX_BATCH * Q4_D * sizeof(float));
    int64_t row_ids[Q4_MAX_BATCH * Q4_PLE_HEADS];
    xq_cpu_t xqs[Q4_MAX_BATCH];

    const float inv_sqrt_d = 1.0f / sqrtf((float)Q4_D);
    float *st = m->state.ple_conv_state;
    const uint16_t *cw = m->ple.conv1d;

    for (int b0 = 0; b0 < B; b0 += Q4_MAX_BATCH) {
        int cb = B - b0;
        if (cb > Q4_MAX_BATCH) cb = Q4_MAX_BATCH;

        /* 1. Parallel Engram IO (or zero-stall prefetched buffer for B <= 4) + track n-gram state */
        double tio0 = now_s();
        const float *e_src = e_chunk;
        int64_t p1 = m->state.ple_prev1;
        int64_t p2 = m->state.ple_prev2;
        if (use_prefetched) {
            e_src = m->ple_e_buf[0];
        } else {
            for (int b = 0; b < cb; b++) {
                int64_t s0 = (int64_t)toks[b0 + b];
                int64_t s1 = p1;
                int64_t s2 = (s1 == Q4_TOK_EOS) ? Q4_TOK_EOS : p2;
                int64_t mix2 = (s0 * m->ple.multipliers[0]) ^ (s1 * m->ple.multipliers[1]);
                int64_t mix3 = mix2 ^ (s2 * m->ple.multipliers[2]);
                for (int h = 0; h < Q4_PLE_HEADS; h++) {
                    int64_t mix = (h < 8) ? mix2 : mix3;
                    row_ids[b * Q4_PLE_HEADS + h] = (mix % m->ple.vocab_sizes[h]) + m->ple.offsets[h];
                }
                p2 = s1;
                p1 = s0;
            }
            ple_batch_io_ctx_t ioc = { m->fd_engram, m->engram_bf16, cb, row_ids, e_chunk };
            cpu_pool_run(&m->pool, ple_batch_io_worker, &ioc);
            m->ple_io_s += now_s() - tio0;
        }

        /* 2. Batched key_proj (8192x2048) + value_proj (2048x2048): 1 weight read for cb tokens (up to 32x less DRAM!) */
        double tp0 = now_s();
        quantize_x_batch(e_src, cb, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &m->ple.key_proj,   e_src, xqs, cb, k_raw_chunk);
        qmat_gemm_cpu_preq(&m->pool, &m->ple.value_proj, e_src, xqs, cb, v_chunk);

        /* 3. Exact per-token gate + causal conv1d recurrence + optional MTP snapshots */
        float k[Q4_CD], q[Q4_CD], gv[Q4_CD], gv_norm[Q4_CD];
        for (int b = 0; b < cb; b++) {
            int bi = b0 + b;
            int64_t s0 = (int64_t)toks[bi];
            int64_t s1 = m->state.ple_prev1;
            m->state.ple_prev2 = s1;
            m->state.ple_prev1 = s0;

            float *H = H_all + (size_t)bi * Q4_CD;
            const float *k_raw = k_raw_chunk + (size_t)b * Q4_CD;
            const float *v     = v_chunk     + (size_t)b * Q4_D;
            rmsnorm_0centered(k_raw, m->ple.norm_key, Q4_CD, Q4_D, k);
            rmsnorm_0centered(H, m->ple.norm_query, Q4_CD, Q4_D, q);

            for (int s = 0; s < Q4_C; s++) {
                float dot = 0.0f;
                const float *ks = k + s * Q4_D, *qs = q + s * Q4_D;
#if defined(__aarch64__)
                float32x4_t vd0 = vdupq_n_f32(0.0f), vd1 = vdupq_n_f32(0.0f);
                for (int d = 0; d < Q4_D; d += 8) {
                    vd0 = vfmaq_f32(vd0, vld1q_f32(ks + d),     vld1q_f32(qs + d));
                    vd1 = vfmaq_f32(vd1, vld1q_f32(ks + d + 4), vld1q_f32(qs + d + 4));
                }
                dot = vaddvq_f32(vaddq_f32(vd0, vd1));
#else
                for (int d = 0; d < Q4_D; d++) dot += ks[d] * qs[d];
#endif
                dot *= inv_sqrt_d;
                float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
                float ad = fabsf(dot);
                float gate = sigmoid_f(sgn * sqrtf(ad > Q4_EPS ? ad : Q4_EPS));
                float *gvs = gv + s * Q4_D;
#if defined(__aarch64__)
                float32x4_t vg = vdupq_n_f32(gate);
                for (int d = 0; d < Q4_D; d += 4) vst1q_f32(gvs + d, vmulq_f32(vg, vld1q_f32(v + d)));
#else
                for (int d = 0; d < Q4_D; d++) gvs[d] = gate * v[d];
#endif
            }

            rmsnorm_0centered(gv, m->ple.norm_conv, Q4_CD, Q4_D, gv_norm);
#if defined(__aarch64__)
            for (int c = 0; c < Q4_CD; c += 4) {
                float r0 = bf16_to_f32(cw[(c+0)*4+0])*st[0*Q4_CD+c+0] + bf16_to_f32(cw[(c+0)*4+1])*st[3*Q4_CD+c+0]
                         + bf16_to_f32(cw[(c+0)*4+2])*st[6*Q4_CD+c+0] + bf16_to_f32(cw[(c+0)*4+3])*gv_norm[c+0];
                float r1 = bf16_to_f32(cw[(c+1)*4+0])*st[0*Q4_CD+c+1] + bf16_to_f32(cw[(c+1)*4+1])*st[3*Q4_CD+c+1]
                         + bf16_to_f32(cw[(c+1)*4+2])*st[6*Q4_CD+c+1] + bf16_to_f32(cw[(c+1)*4+3])*gv_norm[c+1];
                float r2 = bf16_to_f32(cw[(c+2)*4+0])*st[0*Q4_CD+c+2] + bf16_to_f32(cw[(c+2)*4+1])*st[3*Q4_CD+c+2]
                         + bf16_to_f32(cw[(c+2)*4+2])*st[6*Q4_CD+c+2] + bf16_to_f32(cw[(c+2)*4+3])*gv_norm[c+2];
                float r3 = bf16_to_f32(cw[(c+3)*4+0])*st[0*Q4_CD+c+3] + bf16_to_f32(cw[(c+3)*4+1])*st[3*Q4_CD+c+3]
                         + bf16_to_f32(cw[(c+3)*4+2])*st[6*Q4_CD+c+3] + bf16_to_f32(cw[(c+3)*4+3])*gv_norm[c+3];
                float tmp4[4] = { r0, r1, r2, r3 };
                float32x4_t addv = vaddq_f32(vld1q_f32(gv + c), fast_siluq_f32(vld1q_f32(tmp4)));
                vst1q_f32(H + c, vaddq_f32(vld1q_f32(H + c), addv));
            }
#else
            for (int c = 0; c < Q4_CD; c++) {
                float r = bf16_to_f32(cw[c * 4 + 0]) * st[0 * Q4_CD + c]
                        + bf16_to_f32(cw[c * 4 + 1]) * st[3 * Q4_CD + c]
                        + bf16_to_f32(cw[c * 4 + 2]) * st[6 * Q4_CD + c]
                        + bf16_to_f32(cw[c * 4 + 3]) * gv_norm[c];
                H[c] += gv[c] + silu_f(r);
            }
#endif
            memmove(st, st + Q4_CD, 8 * Q4_CD * sizeof(float));
            memcpy(st + 8 * Q4_CD, gv_norm, Q4_CD * sizeof(float));

            if (sn && bi < sn->n_snaps) {
                sn->ple_prev1[bi] = m->state.ple_prev1;
                sn->ple_prev2[bi] = m->state.ple_prev2;
                memcpy(sn->ple_conv[bi], m->state.ple_conv_state, 9 * Q4_CD * sizeof(float));
            }
        }
        m->p_ple_comp_s += now_s() - tp0;
    }

    free(e_chunk); free(k_raw_chunk); free(v_chunk);
}

/* Persistent 0-malloc scratch buffers for B <= 4 decode/verify (eliminates 220+ malloc/free per round!) */
typedef struct {
    float    qkv[4 * Q4_LA_QKV_DIM];
    float    z[4 * Q4_LA_Z_DIM];
    float    conv[4 * Q4_LA_QKV_DIM];
    float    y_norm[4 * Q4_LA_Z_DIM];
    xq_cpu_t xqs[4];
    float    qg[4 * Q4_FA_HQ * Q4_FA_HD * 2];
    float    k[4 * Q4_FA_HKV * Q4_FA_HD];
    float    v[4 * Q4_FA_HKV * Q4_FA_HD];
    float    qsa_qk[4 * (Q4_QSA_HQ + 1) * Q4_QSA_HD];
    float    q[4 * Q4_FA_HQ * Q4_FA_HD];
    float    gate[4 * Q4_FA_HQ * Q4_FA_HD];
    float    o_in[4 * Q4_FA_HQ * Q4_FA_HD];
    float    H_all[4 * Q4_CD];
    float    Hn_all[4 * Q4_CD];
    float    x_in_all[4 * Q4_D];
    float    y_sub[4 * Q4_D];
} f2a_dec_scr_t;

static f2a_dec_scr_t *g_dscr = NULL;

static inline f2a_dec_scr_t *ensure_dec_scratch(void) {
    if (!g_dscr) g_dscr = (f2a_dec_scr_t *)calloc(1, sizeof(f2a_dec_scr_t));
    return g_dscr;
}

static inline void la_conv1d_range(const uint16_t *cw, float *cs, const float *qkv_all, float *conv_all,
                                   q4_mtp_snaps_t *sn, int l, int B, int c0, int c1) {
    int c = c0;
#if defined(__aarch64__)
    for (; c + 3 < c1; c += 4) {
        float w0[4], w1[4], w2[4], w3[4];
        for (int k = 0; k < 4; k++) {
            w0[k] = bf16_to_f32(cw[(c + k) * 4 + 0]);
            w1[k] = bf16_to_f32(cw[(c + k) * 4 + 1]);
            w2[k] = bf16_to_f32(cw[(c + k) * 4 + 2]);
            w3[k] = bf16_to_f32(cw[(c + k) * 4 + 3]);
        }
        float32x4_t vw0 = vld1q_f32(w0), vw1 = vld1q_f32(w1), vw2 = vld1q_f32(w2), vw3 = vld1q_f32(w3);
        float32x4_t s0 = vld1q_f32(cs + 0 * Q4_LA_QKV_DIM + c);
        float32x4_t s1 = vld1q_f32(cs + 1 * Q4_LA_QKV_DIM + c);
        float32x4_t s2 = vld1q_f32(cs + 2 * Q4_LA_QKV_DIM + c);
        for (int t = 0; t < B; t++) {
            float32x4_t x = vld1q_f32(qkv_all + (size_t)t * Q4_LA_QKV_DIM + c);
            float32x4_t r = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(vw0, s0), vw1, s1), vw2, s2), vw3, x);
            vst1q_f32(conv_all + (size_t)t * Q4_LA_QKV_DIM + c, fast_siluq_f32(r));
            s0 = s1; s1 = s2; s2 = x;
            if (sn && t < sn->n_snaps) {
                float *sc = sn->la_conv[t][l];
                vst1q_f32(sc + 0 * Q4_LA_QKV_DIM + c, s0);
                vst1q_f32(sc + 1 * Q4_LA_QKV_DIM + c, s1);
                vst1q_f32(sc + 2 * Q4_LA_QKV_DIM + c, s2);
            }
        }
        vst1q_f32(cs + 0 * Q4_LA_QKV_DIM + c, s0);
        vst1q_f32(cs + 1 * Q4_LA_QKV_DIM + c, s1);
        vst1q_f32(cs + 2 * Q4_LA_QKV_DIM + c, s2);
    }
#endif
    for (; c < c1; c++) {
        float w0 = bf16_to_f32(cw[c * 4 + 0]), w1 = bf16_to_f32(cw[c * 4 + 1]);
        float w2 = bf16_to_f32(cw[c * 4 + 2]), w3 = bf16_to_f32(cw[c * 4 + 3]);
        float s0 = cs[0 * Q4_LA_QKV_DIM + c], s1 = cs[1 * Q4_LA_QKV_DIM + c], s2 = cs[2 * Q4_LA_QKV_DIM + c];
        for (int t = 0; t < B; t++) {
            float x = qkv_all[(size_t)t * Q4_LA_QKV_DIM + c];
            conv_all[(size_t)t * Q4_LA_QKV_DIM + c] = silu_f(w0 * s0 + w1 * s1 + w2 * s2 + w3 * x);
            s0 = s1; s1 = s2; s2 = x;
            if (sn && t < sn->n_snaps) {
                float *sc = sn->la_conv[t][l];
                sc[0 * Q4_LA_QKV_DIM + c] = s0;
                sc[1 * Q4_LA_QKV_DIM + c] = s1;
                sc[2 * Q4_LA_QKV_DIM + c] = s2;
            }
        }
        cs[0 * Q4_LA_QKV_DIM + c] = s0;
        cs[1 * Q4_LA_QKV_DIM + c] = s1;
        cs[2 * Q4_LA_QKV_DIM + c] = s2;
    }
}

static inline void la_l2norm_head(float *qh, float *kh, float q_scale) {
#if defined(__aarch64__)
    float32x4_t vq0 = vdupq_n_f32(0.0f), vq1 = vdupq_n_f32(0.0f);
    float32x4_t vk0 = vdupq_n_f32(0.0f), vk1 = vdupq_n_f32(0.0f);
    for (int i = 0; i < Q4_LA_DK; i += 8) {
        float32x4_t a0 = vld1q_f32(qh + i), a1 = vld1q_f32(qh + i + 4);
        float32x4_t b0 = vld1q_f32(kh + i), b1 = vld1q_f32(kh + i + 4);
        vq0 = vfmaq_f32(vq0, a0, a0); vq1 = vfmaq_f32(vq1, a1, a1);
        vk0 = vfmaq_f32(vk0, b0, b0); vk1 = vfmaq_f32(vk1, b1, b1);
    }
    float iq = q_scale / sqrtf(vaddvq_f32(vaddq_f32(vq0, vq1)) + Q4_EPS);
    float ik = 1.0f    / sqrtf(vaddvq_f32(vaddq_f32(vk0, vk1)) + Q4_EPS);
    float32x4_t viq = vdupq_n_f32(iq), vik = vdupq_n_f32(ik);
    for (int i = 0; i < Q4_LA_DK; i += 8) {
        vst1q_f32(qh + i,     vmulq_f32(vld1q_f32(qh + i),     viq));
        vst1q_f32(qh + i + 4, vmulq_f32(vld1q_f32(qh + i + 4), viq));
        vst1q_f32(kh + i,     vmulq_f32(vld1q_f32(kh + i),     vik));
        vst1q_f32(kh + i + 4, vmulq_f32(vld1q_f32(kh + i + 4), vik));
    }
#else
    float sq = 0.0f, sk = 0.0f;
    for (int i = 0; i < Q4_LA_DK; i++) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
    float iq = q_scale / sqrtf(sq + Q4_EPS), ik = 1.0f / sqrtf(sk + Q4_EPS);
    for (int i = 0; i < Q4_LA_DK; i++) { qh[i] *= iq; kh[i] *= ik; }
#endif
}

/* F2a-4 Batched FP16 DeltaNet worker: fused parallel conv1d + L2norm + Lazy-Replay (1x write, 0 snapshot writes!) */
typedef struct {
    const layer_weights_t *lw;
    int l, B, fused_conv;
    const float *qkv_in; /* raw qkv_all if fused_conv == 1 */
    float *cs;           /* m->state.la_conv[l] if fused_conv == 1 */
    float *conv_all;     /* output conv_all if fused_conv == 1, else pre-computed */
    const float *z_all, *a_all, *b_all;
    const q4_state_f16_t *S_in;  /* pre-verify S_prev (when sn != NULL) or m->state.la_S[l] */
    q4_state_f16_t       *S_out; /* m->state.la_S[l] (1x final FP16 write!) */
    q4_mtp_snaps_t *sn;
    float *y_norm_all;
} deltanet_batch_ctx_t;

static void deltanet_batch_worker(int tid, int nt, void *vctx) {
    deltanet_batch_ctx_t *c = (deltanet_batch_ctx_t *)vctx;
    int h0 = (Q4_LA_HV * tid) / nt, h1 = (Q4_LA_HV * (tid + 1)) / nt;
    const int B = c->B;

    if (c->fused_conv) {
        /* Disjoint Q/K heads [h0>>1, h1>>1) and V heads [h0, h1) -> 0 extra barrier, L1-hot conv1d + L2norm! */
        int hk0 = h0 >> 1, hk1 = h1 >> 1;
        const float q_scale = 1.0f / sqrtf((float)Q4_LA_DK);
        la_conv1d_range(c->lw->la_conv, c->cs, c->qkv_in, c->conv_all, c->sn, c->l, B,
                        hk0 * Q4_LA_DK, hk1 * Q4_LA_DK);
        la_conv1d_range(c->lw->la_conv, c->cs, c->qkv_in, c->conv_all, c->sn, c->l, B,
                        2048 + hk0 * Q4_LA_DK, 2048 + hk1 * Q4_LA_DK);
        la_conv1d_range(c->lw->la_conv, c->cs, c->qkv_in, c->conv_all, c->sn, c->l, B,
                        4096 + h0 * Q4_LA_DV, 4096 + h1 * Q4_LA_DV);
        for (int t = 0; t < B; t++) {
            float *co = c->conv_all + (size_t)t * Q4_LA_QKV_DIM;
            for (int hk = hk0; hk < hk1; hk++) {
                la_l2norm_head(co + hk * Q4_LA_DK, co + 2048 + hk * Q4_LA_DK, q_scale);
            }
            if (c->sn && t < c->sn->n_snaps) {
                float *rq = c->sn->la_replay_qkv[c->l] + (size_t)t * Q4_LA_QKV_DIM;
                memcpy(rq + hk0 * Q4_LA_DK,        co + hk0 * Q4_LA_DK,        (size_t)(hk1 - hk0) * Q4_LA_DK * sizeof(float));
                memcpy(rq + 2048 + hk0 * Q4_LA_DK, co + 2048 + hk0 * Q4_LA_DK, (size_t)(hk1 - hk0) * Q4_LA_DK * sizeof(float));
                memcpy(rq + 4096 + h0 * Q4_LA_DV,  co + 4096 + h0 * Q4_LA_DV,  (size_t)(h1 - h0) * Q4_LA_DV * sizeof(float));
            }
        }
    }

    const float *q_all = c->conv_all;
    const float *k_all = c->conv_all + 2048;
    const float *v_all = c->conv_all + 4096;

    for (int hv = h0; hv < h1; hv++) {
        int hk = hv >> 1;
        float A_exp = -expf(bf16_to_f32(c->lw->la_A_log[hv]));
        float dt_b  = bf16_to_f32(c->lw->la_dt_bias[hv]);
        float betas[Q4_MAX_BATCH], decays[Q4_MAX_BATCH];
        for (int t = 0; t < B; t++) {
            float at = c->a_all[t * Q4_LA_HV + hv];
            float bt = c->b_all[t * Q4_LA_HV + hv];
            if (c->sn && t < c->sn->n_snaps) {
                c->sn->la_replay_a[c->l][t][hv] = at;
                c->sn->la_replay_b[c->l][t][hv] = bt;
            }
            betas[t]  = sigmoid_f(bt);
            decays[t] = expf(A_exp * softplus_f(at + dt_b));
        }

        const q4_state_f16_t *S_in  = c->S_in  + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        q4_state_f16_t       *S_out = c->S_out + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        float yh[Q4_MAX_BATCH][Q4_LA_DV];
        float ss[Q4_MAX_BATCH];
        for (int t = 0; t < B; t++) ss[t] = 0.0f;

        float row[Q4_LA_DK] __attribute__((aligned(64)));
        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            const q4_state_f16_t *Sr_in  = S_in  + dv * Q4_LA_DK;
            q4_state_f16_t       *Sr_out = S_out + dv * Q4_LA_DK;
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                float16x8_t h8 = vld1q_f16(Sr_in + dk);
                vst1q_f32(row + dk,     vcvt_f32_f16(vget_low_f16(h8)));
                vst1q_f32(row + dk + 4, vcvt_f32_f16(vget_high_f16(h8)));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) row[dk] = Sr_in[dk];
#endif
            for (int t = 0; t < B; t++) {
                const float *qh = q_all + (size_t)t * Q4_LA_QKV_DIM + hk * Q4_LA_DK;
                const float *kh = k_all + (size_t)t * Q4_LA_QKV_DIM + hk * Q4_LA_DK;
                const float *vh = v_all + (size_t)t * Q4_LA_QKV_DIM + hv * Q4_LA_DV;
                float decay = decays[t], beta = betas[t];
#if defined(__aarch64__)
                float32x4_t vdec = vdupq_n_f32(decay), vmem0 = vdupq_n_f32(0.0f), vmem1 = vdupq_n_f32(0.0f);
                for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                    float32x4_t s0 = vmulq_f32(vld1q_f32(row + dk),     vdec);
                    float32x4_t s1 = vmulq_f32(vld1q_f32(row + dk + 4), vdec);
                    vst1q_f32(row + dk, s0); vst1q_f32(row + dk + 4, s1);
                    vmem0 = vfmaq_f32(vmem0, s0, vld1q_f32(kh + dk));
                    vmem1 = vfmaq_f32(vmem1, s1, vld1q_f32(kh + dk + 4));
                }
                float kv_mem = vaddvq_f32(vaddq_f32(vmem0, vmem1));
                float delta = (vh[dv] - kv_mem) * beta;
                float32x4_t vdel = vdupq_n_f32(delta), vy0 = vdupq_n_f32(0.0f), vy1 = vdupq_n_f32(0.0f);
                for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                    float32x4_t s0 = vfmaq_f32(vld1q_f32(row + dk),     vdel, vld1q_f32(kh + dk));
                    float32x4_t s1 = vfmaq_f32(vld1q_f32(row + dk + 4), vdel, vld1q_f32(kh + dk + 4));
                    vst1q_f32(row + dk, s0); vst1q_f32(row + dk + 4, s1);
                    vy0 = vfmaq_f32(vy0, s0, vld1q_f32(qh + dk));
                    vy1 = vfmaq_f32(vy1, s1, vld1q_f32(qh + dk + 4));
                }
                float yv = vaddvq_f32(vaddq_f32(vy0, vy1));
#else
                float kv_mem = 0.0f;
                for (int dk = 0; dk < Q4_LA_DK; dk++) { row[dk] *= decay; kv_mem += row[dk] * kh[dk]; }
                float delta = (vh[dv] - kv_mem) * beta, yv = 0.0f;
                for (int dk = 0; dk < Q4_LA_DK; dk++) { row[dk] += delta * kh[dk]; yv += row[dk] * qh[dk]; }
#endif
                yh[t][dv] = yv;
                ss[t] += yv * yv;
            }
            /* Single FP16 write at end of batch (3x less DRAM write traffic on verify rounds!) */
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                vst1q_f16(Sr_out + dk, vcombine_f16(vcvt_f16_f32(vld1q_f32(row + dk)), vcvt_f16_f32(vld1q_f32(row + dk + 4))));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) Sr_out[dk] = row[dk];
#endif
        }

        for (int t = 0; t < B; t++) {
            float inv_rms = 1.0f / sqrtf(ss[t] / (float)Q4_LA_DV + Q4_EPS);
            const float *zh = c->z_all + (size_t)t * Q4_LA_Z_DIM + hv * Q4_LA_DV;
            float *yo = c->y_norm_all + (size_t)t * Q4_LA_Z_DIM + hv * Q4_LA_DV;
#if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv_rms);
            for (int dv = 0; dv < Q4_LA_DV; dv += 4) {
                uint16x4_t bw = vld1_u16(c->lw->la_norm + dv);
                float32x4_t wn = vreinterpretq_f32_u32(vshll_n_u16(bw, 16));
                float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh[t] + dv), vinv), wn);
                vst1q_f32(yo + dv, vmulq_f32(yv, fast_sigmoidq_f32(vld1q_f32(zh + dv))));
            }
#else
            for (int dv = 0; dv < Q4_LA_DV; dv++) {
                yo[dv] = (yh[t][dv] * inv_rms * bf16_to_f32(c->lw->la_norm[dv])) * sigmoid_f(zh[dv]);
            }
#endif
        }
    }
}

/* ---------------- F3-3: Chunkwise WY DeltaNet (C=64) for Prefill (B >= 16 && sn == NULL) ----------------
 * Exact algebraic equivalence to token-by-token DeltaNet recurrence using cumulative log-decay
 * G[t] = sum_{i<=t} g_i <= 0 (so exp(G[t] - G[j]) in (0,1] NEVER overflows/underflows!).
 * Turns 16,384 serial dot reductions into 4x4 NEON register-tiled FP32 GEMMs + 1x FP16 state write per B=128! */
#define Q4_DN_WY_C 64

typedef struct {
    float S[Q4_LA_DV][Q4_LA_DK]      __attribute__((aligned(64))); /* 64 KB L1-resident state */
    float K_blk[Q4_DN_WY_C][Q4_LA_DK] __attribute__((aligned(64))); /* 32 KB */
    float Q_blk[Q4_DN_WY_C][Q4_LA_DK] __attribute__((aligned(64))); /* 32 KB */
    float W[Q4_DN_WY_C][Q4_LA_DK]     __attribute__((aligned(64))); /* 32 KB (reused as Ks/Qs) */
    float U[Q4_DN_WY_C][Q4_LA_DV]     __attribute__((aligned(64))); /* 32 KB (becomes delta, then reused) */
    float Y[Q4_DN_WY_C][Q4_LA_DV]     __attribute__((aligned(64))); /* 32 KB */
    float M_tril[Q4_DN_WY_C][Q4_DN_WY_C] __attribute__((aligned(64))); /* 16 KB */
    float QK[Q4_DN_WY_C][Q4_DN_WY_C]     __attribute__((aligned(64))); /* 16 KB */
} dn_wy_scr_t;

/* 4x4 NEON register-tiled GEMM: C[M][N] = A[M][K] @ B[N][K]^T (or C -= A @ B^T when sub_from_c == 1).
 * N and K MUST be multiples of 4 (always 128 here); M is arbitrary (1..64). */
static inline void dn_gemm_nt_128(const float *A, const float *B, float *C, int M, int sub_from_c) {
    const int N = Q4_LA_DV, K = Q4_LA_DK;
#if defined(__aarch64__)
    int m = 0;
    for (; m + 3 < M; m += 4) {
        const float *a0 = A + (size_t)(m + 0) * K;
        const float *a1 = A + (size_t)(m + 1) * K;
        const float *a2 = A + (size_t)(m + 2) * K;
        const float *a3 = A + (size_t)(m + 3) * K;
        float *c0p = C + (size_t)(m + 0) * N;
        float *c1p = C + (size_t)(m + 1) * N;
        float *c2p = C + (size_t)(m + 2) * N;
        float *c3p = C + (size_t)(m + 3) * N;
        for (int n = 0; n < N; n += 4) {
            const float *b0 = B + (size_t)(n + 0) * K;
            const float *b1 = B + (size_t)(n + 1) * K;
            const float *b2 = B + (size_t)(n + 2) * K;
            const float *b3 = B + (size_t)(n + 3) * K;
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);
            float32x4_t c20 = vdupq_n_f32(0.0f), c21 = vdupq_n_f32(0.0f), c22 = vdupq_n_f32(0.0f), c23 = vdupq_n_f32(0.0f);
            float32x4_t c30 = vdupq_n_f32(0.0f), c31 = vdupq_n_f32(0.0f), c32 = vdupq_n_f32(0.0f), c33 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 4) {
                float32x4_t va0 = vld1q_f32(a0 + k), va1 = vld1q_f32(a1 + k);
                float32x4_t va2 = vld1q_f32(a2 + k), va3 = vld1q_f32(a3 + k);
                float32x4_t vb0 = vld1q_f32(b0 + k), vb1 = vld1q_f32(b1 + k);
                float32x4_t vb2 = vld1q_f32(b2 + k), vb3 = vld1q_f32(b3 + k);
                c00 = vfmaq_f32(c00, va0, vb0); c01 = vfmaq_f32(c01, va0, vb1); c02 = vfmaq_f32(c02, va0, vb2); c03 = vfmaq_f32(c03, va0, vb3);
                c10 = vfmaq_f32(c10, va1, vb0); c11 = vfmaq_f32(c11, va1, vb1); c12 = vfmaq_f32(c12, va1, vb2); c13 = vfmaq_f32(c13, va1, vb3);
                c20 = vfmaq_f32(c20, va2, vb0); c21 = vfmaq_f32(c21, va2, vb1); c22 = vfmaq_f32(c22, va2, vb2); c23 = vfmaq_f32(c23, va2, vb3);
                c30 = vfmaq_f32(c30, va3, vb0); c31 = vfmaq_f32(c31, va3, vb1); c32 = vfmaq_f32(c32, va3, vb2); c33 = vfmaq_f32(c33, va3, vb3);
            }
            float32x4_t r0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
            float32x4_t r1 = vpaddq_f32(vpaddq_f32(c10, c11), vpaddq_f32(c12, c13));
            float32x4_t r2 = vpaddq_f32(vpaddq_f32(c20, c21), vpaddq_f32(c22, c23));
            float32x4_t r3 = vpaddq_f32(vpaddq_f32(c30, c31), vpaddq_f32(c32, c33));
            if (sub_from_c) {
                vst1q_f32(c0p + n, vsubq_f32(vld1q_f32(c0p + n), r0));
                vst1q_f32(c1p + n, vsubq_f32(vld1q_f32(c1p + n), r1));
                vst1q_f32(c2p + n, vsubq_f32(vld1q_f32(c2p + n), r2));
                vst1q_f32(c3p + n, vsubq_f32(vld1q_f32(c3p + n), r3));
            } else {
                vst1q_f32(c0p + n, r0);
                vst1q_f32(c1p + n, r1);
                vst1q_f32(c2p + n, r2);
                vst1q_f32(c3p + n, r3);
            }
        }
    }
    for (; m < M; m++) {
        const float *a0 = A + (size_t)m * K;
        float *c0p = C + (size_t)m * N;
        for (int n = 0; n < N; n += 4) {
            const float *b0 = B + (size_t)(n + 0) * K, *b1 = B + (size_t)(n + 1) * K;
            const float *b2 = B + (size_t)(n + 2) * K, *b3 = B + (size_t)(n + 3) * K;
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
            for (int k = 0; k < K; k += 4) {
                float32x4_t va0 = vld1q_f32(a0 + k);
                c00 = vfmaq_f32(c00, va0, vld1q_f32(b0 + k));
                c01 = vfmaq_f32(c01, va0, vld1q_f32(b1 + k));
                c02 = vfmaq_f32(c02, va0, vld1q_f32(b2 + k));
                c03 = vfmaq_f32(c03, va0, vld1q_f32(b3 + k));
            }
            float32x4_t r0 = vpaddq_f32(vpaddq_f32(c00, c01), vpaddq_f32(c02, c03));
            if (sub_from_c) vst1q_f32(c0p + n, vsubq_f32(vld1q_f32(c0p + n), r0));
            else            vst1q_f32(c0p + n, r0);
        }
    }
#else
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += A[(size_t)m * K + k] * B[(size_t)n * K + k];
            if (sub_from_c) C[(size_t)m * N + n] -= s;
            else            C[(size_t)m * N + n]  = s;
        }
    }
#endif
}

/* 4x16 NEON register-tiled rank-cb state update: S[128][128] = g_last * S + delta[cb][128]^T @ Ks[cb][128] */
static inline void dn_state_rank_update(float (*S)[Q4_LA_DK], float g_last,
                                        const float (*delta)[Q4_LA_DV], const float (*Ks)[Q4_LA_DK], int cb) {
#if defined(__aarch64__)
    float32x4_t vg = vdupq_n_f32(g_last);
    for (int dv = 0; dv < Q4_LA_DV; dv += 4) {
        for (int dk = 0; dk < Q4_LA_DK; dk += 16) {
            float32x4_t c00 = vmulq_f32(vld1q_f32(S[dv + 0] + dk +  0), vg);
            float32x4_t c01 = vmulq_f32(vld1q_f32(S[dv + 0] + dk +  4), vg);
            float32x4_t c02 = vmulq_f32(vld1q_f32(S[dv + 0] + dk +  8), vg);
            float32x4_t c03 = vmulq_f32(vld1q_f32(S[dv + 0] + dk + 12), vg);

            float32x4_t c10 = vmulq_f32(vld1q_f32(S[dv + 1] + dk +  0), vg);
            float32x4_t c11 = vmulq_f32(vld1q_f32(S[dv + 1] + dk +  4), vg);
            float32x4_t c12 = vmulq_f32(vld1q_f32(S[dv + 1] + dk +  8), vg);
            float32x4_t c13 = vmulq_f32(vld1q_f32(S[dv + 1] + dk + 12), vg);

            float32x4_t c20 = vmulq_f32(vld1q_f32(S[dv + 2] + dk +  0), vg);
            float32x4_t c21 = vmulq_f32(vld1q_f32(S[dv + 2] + dk +  4), vg);
            float32x4_t c22 = vmulq_f32(vld1q_f32(S[dv + 2] + dk +  8), vg);
            float32x4_t c23 = vmulq_f32(vld1q_f32(S[dv + 2] + dk + 12), vg);

            float32x4_t c30 = vmulq_f32(vld1q_f32(S[dv + 3] + dk +  0), vg);
            float32x4_t c31 = vmulq_f32(vld1q_f32(S[dv + 3] + dk +  4), vg);
            float32x4_t c32 = vmulq_f32(vld1q_f32(S[dv + 3] + dk +  8), vg);
            float32x4_t c33 = vmulq_f32(vld1q_f32(S[dv + 3] + dk + 12), vg);

            for (int t = 0; t < cb; t++) {
                float32x4_t k0 = vld1q_f32(Ks[t] + dk +  0);
                float32x4_t k1 = vld1q_f32(Ks[t] + dk +  4);
                float32x4_t k2 = vld1q_f32(Ks[t] + dk +  8);
                float32x4_t k3 = vld1q_f32(Ks[t] + dk + 12);
                float32x4_t d4 = vld1q_f32(delta[t] + dv);
                c00 = vfmaq_laneq_f32(c00, k0, d4, 0); c01 = vfmaq_laneq_f32(c01, k1, d4, 0);
                c02 = vfmaq_laneq_f32(c02, k2, d4, 0); c03 = vfmaq_laneq_f32(c03, k3, d4, 0);
                c10 = vfmaq_laneq_f32(c10, k0, d4, 1); c11 = vfmaq_laneq_f32(c11, k1, d4, 1);
                c12 = vfmaq_laneq_f32(c12, k2, d4, 1); c13 = vfmaq_laneq_f32(c13, k3, d4, 1);
                c20 = vfmaq_laneq_f32(c20, k0, d4, 2); c21 = vfmaq_laneq_f32(c21, k1, d4, 2);
                c22 = vfmaq_laneq_f32(c22, k2, d4, 2); c23 = vfmaq_laneq_f32(c23, k3, d4, 2);
                c30 = vfmaq_laneq_f32(c30, k0, d4, 3); c31 = vfmaq_laneq_f32(c31, k1, d4, 3);
                c32 = vfmaq_laneq_f32(c32, k2, d4, 3); c33 = vfmaq_laneq_f32(c33, k3, d4, 3);
            }

            vst1q_f32(S[dv + 0] + dk +  0, c00); vst1q_f32(S[dv + 0] + dk +  4, c01);
            vst1q_f32(S[dv + 0] + dk +  8, c02); vst1q_f32(S[dv + 0] + dk + 12, c03);
            vst1q_f32(S[dv + 1] + dk +  0, c10); vst1q_f32(S[dv + 1] + dk +  4, c11);
            vst1q_f32(S[dv + 1] + dk +  8, c12); vst1q_f32(S[dv + 1] + dk + 12, c13);
            vst1q_f32(S[dv + 2] + dk +  0, c20); vst1q_f32(S[dv + 2] + dk +  4, c21);
            vst1q_f32(S[dv + 2] + dk +  8, c22); vst1q_f32(S[dv + 2] + dk + 12, c23);
            vst1q_f32(S[dv + 3] + dk +  0, c30); vst1q_f32(S[dv + 3] + dk +  4, c31);
            vst1q_f32(S[dv + 3] + dk +  8, c32); vst1q_f32(S[dv + 3] + dk + 12, c33);
        }
    }
#else
    for (int dv = 0; dv < Q4_LA_DV; dv++) {
        for (int dk = 0; dk < Q4_LA_DK; dk++) {
            float s = g_last * S[dv][dk];
            for (int t = 0; t < cb; t++) s += delta[t][dv] * Ks[t][dk];
            S[dv][dk] = s;
        }
    }
#endif
}

static inline float dn_dot_128(const float *a, const float *b) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f), s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
    for (int k = 0; k < Q4_LA_DK; k += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + k +  0), vld1q_f32(b + k +  0));
        s1 = vfmaq_f32(s1, vld1q_f32(a + k +  4), vld1q_f32(b + k +  4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + k +  8), vld1q_f32(b + k +  8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + k + 12), vld1q_f32(b + k + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
    float s = 0.0f;
    for (int k = 0; k < Q4_LA_DK; k++) s += a[k] * b[k];
    return s;
#endif
}

static void deltanet_wy_chunk64_worker(int tid, int nt, void *vctx) {
    deltanet_batch_ctx_t *c = (deltanet_batch_ctx_t *)vctx;
    int h0 = (Q4_LA_HV * tid) / nt, h1 = (Q4_LA_HV * (tid + 1)) / nt;
    const int B = c->B;

    if (c->fused_conv) {
        int hk0 = h0 >> 1, hk1 = h1 >> 1;
        const float q_scale = 1.0f / sqrtf((float)Q4_LA_DK);
        la_conv1d_range(c->lw->la_conv, c->cs, c->qkv_in, c->conv_all, NULL, c->l, B,
                        hk0 * Q4_LA_DK, hk1 * Q4_LA_DK);
        la_conv1d_range(c->lw->la_conv, c->cs, c->qkv_in, c->conv_all, NULL, c->l, B,
                        2048 + hk0 * Q4_LA_DK, 2048 + hk1 * Q4_LA_DK);
        la_conv1d_range(c->lw->la_conv, c->cs, c->qkv_in, c->conv_all, NULL, c->l, B,
                        4096 + h0 * Q4_LA_DV, 4096 + h1 * Q4_LA_DV);
        for (int t = 0; t < B; t++) {
            float *co = c->conv_all + (size_t)t * Q4_LA_QKV_DIM;
            for (int hk = hk0; hk < hk1; hk++) {
                la_l2norm_head(co + hk * Q4_LA_DK, co + 2048 + hk * Q4_LA_DK, q_scale);
            }
        }
    }

    dn_wy_scr_t *sc = (dn_wy_scr_t *)malloc(sizeof(dn_wy_scr_t));
    if (!sc) return;

    const float *q_all = c->conv_all;
    const float *k_all = c->conv_all + 2048;
    const float *v_all = c->conv_all + 4096;

    for (int hv = h0; hv < h1; hv++) {
        int hk = hv >> 1;
        float A_exp = -expf(bf16_to_f32(c->lw->la_A_log[hv]));
        float dt_b  = bf16_to_f32(c->lw->la_dt_bias[hv]);

        /* Load FP16 state ONCE into L1-resident FP32 S[128][128] for all B tokens (e.g. 128)! */
        const q4_state_f16_t *S_in  = c->S_in  + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        q4_state_f16_t       *S_out = c->S_out + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            const q4_state_f16_t *sr = S_in + (size_t)dv * Q4_LA_DK;
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                float16x8_t h8 = vld1q_f16(sr + dk);
                vst1q_f32(sc->S[dv] + dk,     vcvt_f32_f16(vget_low_f16(h8)));
                vst1q_f32(sc->S[dv] + dk + 4, vcvt_f32_f16(vget_high_f16(h8)));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) sc->S[dv][dk] = sr[dk];
#endif
        }

        for (int t0 = 0; t0 < B; t0 += Q4_DN_WY_C) {
            int cb = B - t0;
            if (cb > Q4_DN_WY_C) cb = Q4_DN_WY_C;

            float G[Q4_DN_WY_C], expG[Q4_DN_WY_C], betas[Q4_DN_WY_C];
            float g_acc = 0.0f;
            for (int t = 0; t < cb; t++) {
                float at = c->a_all[(size_t)(t0 + t) * Q4_LA_HV + hv];
                float bt = c->b_all[(size_t)(t0 + t) * Q4_LA_HV + hv];
                betas[t] = sigmoid_f(bt);
                g_acc   += A_exp * softplus_f(at + dt_b);
                G[t]     = g_acc;
                expG[t]  = expf(g_acc);
                memcpy(sc->Q_blk[t], q_all + (size_t)(t0 + t) * Q4_LA_QKV_DIM + hk * Q4_LA_DK, Q4_LA_DK * sizeof(float));
                memcpy(sc->K_blk[t], k_all + (size_t)(t0 + t) * Q4_LA_QKV_DIM + hk * Q4_LA_DK, Q4_LA_DK * sizeof(float));
            }

            /* 1. Build strictly lower-triangular M[i][j] = beta[i]*exp(G[i]-G[j])*(k_i . k_j)
             *    and causal lower-triangular QK[i][j] = exp(G[i]-G[j])*(q_i . k_j) (j <= i)
             *    Vectorized 4-wide fast_expq_f32 (0 libm expf() calls!) + fused K[j..j+3] loads! */
            for (int i = 0; i < cb; i++) {
                float bi = betas[i], gi = G[i];
                const float *ki = sc->K_blk[i];
                const float *qi = sc->Q_blk[i];
                int j = 0;
#if defined(__aarch64__)
                float32x4_t vgi = vdupq_n_f32(gi), vbi = vdupq_n_f32(bi);
                for (; j + 3 < i; j += 4) {
                    const float *k0 = sc->K_blk[j + 0], *k1 = sc->K_blk[j + 1];
                    const float *k2 = sc->K_blk[j + 2], *k3 = sc->K_blk[j + 3];
                    float32x4_t kk0 = vdupq_n_f32(0.0f), kk1 = vdupq_n_f32(0.0f), kk2 = vdupq_n_f32(0.0f), kk3 = vdupq_n_f32(0.0f);
                    float32x4_t qk0 = vdupq_n_f32(0.0f), qk1 = vdupq_n_f32(0.0f), qk2 = vdupq_n_f32(0.0f), qk3 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < Q4_LA_DK; d += 4) {
                        float32x4_t vki = vld1q_f32(ki + d), vqi = vld1q_f32(qi + d);
                        float32x4_t vk0 = vld1q_f32(k0 + d), vk1 = vld1q_f32(k1 + d);
                        float32x4_t vk2 = vld1q_f32(k2 + d), vk3 = vld1q_f32(k3 + d);
                        kk0 = vfmaq_f32(kk0, vki, vk0); qk0 = vfmaq_f32(qk0, vqi, vk0);
                        kk1 = vfmaq_f32(kk1, vki, vk1); qk1 = vfmaq_f32(qk1, vqi, vk1);
                        kk2 = vfmaq_f32(kk2, vki, vk2); qk2 = vfmaq_f32(qk2, vqi, vk2);
                        kk3 = vfmaq_f32(kk3, vki, vk3); qk3 = vfmaq_f32(qk3, vqi, vk3);
                    }
                    float32x4_t vkk = vpaddq_f32(vpaddq_f32(kk0, kk1), vpaddq_f32(kk2, kk3));
                    float32x4_t vqk = vpaddq_f32(vpaddq_f32(qk0, qk1), vpaddq_f32(qk2, qk3));
                    float32x4_t vd  = fast_expq_f32(vsubq_f32(vgi, vld1q_f32(G + j)));
                    vst1q_f32(&sc->M_tril[i][j], vmulq_f32(vmulq_f32(vbi, vd), vkk));
                    vst1q_f32(&sc->QK[i][j],     vmulq_f32(vd, vqk));
                }
#endif
                for (; j < i; j++) {
                    float d_ij = expf(gi - G[j]);
                    sc->M_tril[i][j] = (bi * d_ij) * dn_dot_128(ki, sc->K_blk[j]);
                    sc->QK[i][j]     = d_ij * dn_dot_128(qi, sc->K_blk[j]);
                }
                sc->QK[i][i] = dn_dot_128(qi, ki);
            }

            /* 2. Register-resident forward substitution: (I + M) W = diag(beta * expG) K,  (I + M) U = diag(beta) V
             *    Outer over d += 16 keeps w0..w3 and u0..u3 in NEON registers across ALL j = 0..i-1 (0 reloads!) */
            for (int i = 0; i < cb; i++) {
                float bw = betas[i] * expG[i];
                float bv = betas[i];
                const float *ki = sc->K_blk[i];
                const float *vi = v_all + (size_t)(t0 + i) * Q4_LA_QKV_DIM + hv * Q4_LA_DV;
                float *wi = sc->W[i];
                float *ui = sc->U[i];
#if defined(__aarch64__)
                float32x4_t vbw = vdupq_n_f32(bw), vbv = vdupq_n_f32(bv);
                for (int d = 0; d < Q4_LA_DK; d += 16) {
                    float32x4_t w0 = vmulq_f32(vld1q_f32(ki + d +  0), vbw);
                    float32x4_t w1 = vmulq_f32(vld1q_f32(ki + d +  4), vbw);
                    float32x4_t w2 = vmulq_f32(vld1q_f32(ki + d +  8), vbw);
                    float32x4_t w3 = vmulq_f32(vld1q_f32(ki + d + 12), vbw);
                    float32x4_t u0 = vmulq_f32(vld1q_f32(vi + d +  0), vbv);
                    float32x4_t u1 = vmulq_f32(vld1q_f32(vi + d +  4), vbv);
                    float32x4_t u2 = vmulq_f32(vld1q_f32(vi + d +  8), vbv);
                    float32x4_t u3 = vmulq_f32(vld1q_f32(vi + d + 12), vbv);
                    int j = 0;
                    for (; j + 3 < i; j += 4) {
                        float32x4_t m4 = vld1q_f32(&sc->M_tril[i][j]);
                        w0 = vfmsq_laneq_f32(w0, vld1q_f32(sc->W[j + 0] + d +  0), m4, 0);
                        w1 = vfmsq_laneq_f32(w1, vld1q_f32(sc->W[j + 0] + d +  4), m4, 0);
                        w2 = vfmsq_laneq_f32(w2, vld1q_f32(sc->W[j + 0] + d +  8), m4, 0);
                        w3 = vfmsq_laneq_f32(w3, vld1q_f32(sc->W[j + 0] + d + 12), m4, 0);
                        u0 = vfmsq_laneq_f32(u0, vld1q_f32(sc->U[j + 0] + d +  0), m4, 0);
                        u1 = vfmsq_laneq_f32(u1, vld1q_f32(sc->U[j + 0] + d +  4), m4, 0);
                        u2 = vfmsq_laneq_f32(u2, vld1q_f32(sc->U[j + 0] + d +  8), m4, 0);
                        u3 = vfmsq_laneq_f32(u3, vld1q_f32(sc->U[j + 0] + d + 12), m4, 0);

                        w0 = vfmsq_laneq_f32(w0, vld1q_f32(sc->W[j + 1] + d +  0), m4, 1);
                        w1 = vfmsq_laneq_f32(w1, vld1q_f32(sc->W[j + 1] + d +  4), m4, 1);
                        w2 = vfmsq_laneq_f32(w2, vld1q_f32(sc->W[j + 1] + d +  8), m4, 1);
                        w3 = vfmsq_laneq_f32(w3, vld1q_f32(sc->W[j + 1] + d + 12), m4, 1);
                        u0 = vfmsq_laneq_f32(u0, vld1q_f32(sc->U[j + 1] + d +  0), m4, 1);
                        u1 = vfmsq_laneq_f32(u1, vld1q_f32(sc->U[j + 1] + d +  4), m4, 1);
                        u2 = vfmsq_laneq_f32(u2, vld1q_f32(sc->U[j + 1] + d +  8), m4, 1);
                        u3 = vfmsq_laneq_f32(u3, vld1q_f32(sc->U[j + 1] + d + 12), m4, 1);

                        w0 = vfmsq_laneq_f32(w0, vld1q_f32(sc->W[j + 2] + d +  0), m4, 2);
                        w1 = vfmsq_laneq_f32(w1, vld1q_f32(sc->W[j + 2] + d +  4), m4, 2);
                        w2 = vfmsq_laneq_f32(w2, vld1q_f32(sc->W[j + 2] + d +  8), m4, 2);
                        w3 = vfmsq_laneq_f32(w3, vld1q_f32(sc->W[j + 2] + d + 12), m4, 2);
                        u0 = vfmsq_laneq_f32(u0, vld1q_f32(sc->U[j + 2] + d +  0), m4, 2);
                        u1 = vfmsq_laneq_f32(u1, vld1q_f32(sc->U[j + 2] + d +  4), m4, 2);
                        u2 = vfmsq_laneq_f32(u2, vld1q_f32(sc->U[j + 2] + d +  8), m4, 2);
                        u3 = vfmsq_laneq_f32(u3, vld1q_f32(sc->U[j + 2] + d + 12), m4, 2);

                        w0 = vfmsq_laneq_f32(w0, vld1q_f32(sc->W[j + 3] + d +  0), m4, 3);
                        w1 = vfmsq_laneq_f32(w1, vld1q_f32(sc->W[j + 3] + d +  4), m4, 3);
                        w2 = vfmsq_laneq_f32(w2, vld1q_f32(sc->W[j + 3] + d +  8), m4, 3);
                        w3 = vfmsq_laneq_f32(w3, vld1q_f32(sc->W[j + 3] + d + 12), m4, 3);
                        u0 = vfmsq_laneq_f32(u0, vld1q_f32(sc->U[j + 3] + d +  0), m4, 3);
                        u1 = vfmsq_laneq_f32(u1, vld1q_f32(sc->U[j + 3] + d +  4), m4, 3);
                        u2 = vfmsq_laneq_f32(u2, vld1q_f32(sc->U[j + 3] + d +  8), m4, 3);
                        u3 = vfmsq_laneq_f32(u3, vld1q_f32(sc->U[j + 3] + d + 12), m4, 3);
                    }
                    for (; j < i; j++) {
                        float32x4_t vm = vdupq_n_f32(sc->M_tril[i][j]);
                        w0 = vfmsq_f32(w0, vm, vld1q_f32(sc->W[j] + d +  0));
                        w1 = vfmsq_f32(w1, vm, vld1q_f32(sc->W[j] + d +  4));
                        w2 = vfmsq_f32(w2, vm, vld1q_f32(sc->W[j] + d +  8));
                        w3 = vfmsq_f32(w3, vm, vld1q_f32(sc->W[j] + d + 12));
                        u0 = vfmsq_f32(u0, vm, vld1q_f32(sc->U[j] + d +  0));
                        u1 = vfmsq_f32(u1, vm, vld1q_f32(sc->U[j] + d +  4));
                        u2 = vfmsq_f32(u2, vm, vld1q_f32(sc->U[j] + d +  8));
                        u3 = vfmsq_f32(u3, vm, vld1q_f32(sc->U[j] + d + 12));
                    }
                    vst1q_f32(wi + d +  0, w0); vst1q_f32(wi + d +  4, w1);
                    vst1q_f32(wi + d +  8, w2); vst1q_f32(wi + d + 12, w3);
                    vst1q_f32(ui + d +  0, u0); vst1q_f32(ui + d +  4, u1);
                    vst1q_f32(ui + d +  8, u2); vst1q_f32(ui + d + 12, u3);
                }
#else
                for (int d = 0; d < Q4_LA_DK; d++) { wi[d] = bw * ki[d]; ui[d] = bv * vi[d]; }
                for (int j = 0; j < i; j++) {
                    float mij = sc->M_tril[i][j];
                    for (int d = 0; d < Q4_LA_DK; d++) { wi[d] -= mij * sc->W[j][d]; ui[d] -= mij * sc->U[j][d]; }
                }
#endif
            }

            /* 3. Exact delta = U - W @ S^T (in-place into sc->U) via 4x4 NEON register-tiled GEMM! */
            dn_gemm_nt_128(sc->W[0], sc->S[0], sc->U[0], cb, 1);

            /* 4. Exact Y_inter = Qs @ S^T (Qs[t] = expG[t] * Q_blk[t], overwritten into sc->Q_blk!) */
            for (int t = 0; t < cb; t++) {
                float eg = expG[t];
                float *qt = sc->Q_blk[t];
#if defined(__aarch64__)
                float32x4_t veg = vdupq_n_f32(eg);
                for (int d = 0; d < Q4_LA_DK; d += 8) {
                    vst1q_f32(qt + d,     vmulq_f32(vld1q_f32(qt + d),     veg));
                    vst1q_f32(qt + d + 4, vmulq_f32(vld1q_f32(qt + d + 4), veg));
                }
#else
                for (int d = 0; d < Q4_LA_DK; d++) qt[d] *= eg;
#endif
            }
            dn_gemm_nt_128(sc->Q_blk[0], sc->S[0], sc->Y[0], cb, 0);

            /* 5. Exact Y += QK_tril @ delta (delta is in sc->U!) + fused RMSNorm * sigmoid(z) -> y_norm_all */
            for (int t = 0; t < cb; t++) {
                float *yt = sc->Y[t];
#if defined(__aarch64__)
                for (int dv = 0; dv < Q4_LA_DV; dv += 16) {
                    float32x4_t y0 = vld1q_f32(yt + dv +  0);
                    float32x4_t y1 = vld1q_f32(yt + dv +  4);
                    float32x4_t y2 = vld1q_f32(yt + dv +  8);
                    float32x4_t y3 = vld1q_f32(yt + dv + 12);
                    int j = 0;
                    for (; j + 3 <= t; j += 4) {
                        float32x4_t qk4 = vld1q_f32(&sc->QK[t][j]);
                        y0 = vfmaq_laneq_f32(y0, vld1q_f32(sc->U[j + 0] + dv +  0), qk4, 0);
                        y1 = vfmaq_laneq_f32(y1, vld1q_f32(sc->U[j + 0] + dv +  4), qk4, 0);
                        y2 = vfmaq_laneq_f32(y2, vld1q_f32(sc->U[j + 0] + dv +  8), qk4, 0);
                        y3 = vfmaq_laneq_f32(y3, vld1q_f32(sc->U[j + 0] + dv + 12), qk4, 0);

                        y0 = vfmaq_laneq_f32(y0, vld1q_f32(sc->U[j + 1] + dv +  0), qk4, 1);
                        y1 = vfmaq_laneq_f32(y1, vld1q_f32(sc->U[j + 1] + dv +  4), qk4, 1);
                        y2 = vfmaq_laneq_f32(y2, vld1q_f32(sc->U[j + 1] + dv +  8), qk4, 1);
                        y3 = vfmaq_laneq_f32(y3, vld1q_f32(sc->U[j + 1] + dv + 12), qk4, 1);

                        y0 = vfmaq_laneq_f32(y0, vld1q_f32(sc->U[j + 2] + dv +  0), qk4, 2);
                        y1 = vfmaq_laneq_f32(y1, vld1q_f32(sc->U[j + 2] + dv +  4), qk4, 2);
                        y2 = vfmaq_laneq_f32(y2, vld1q_f32(sc->U[j + 2] + dv +  8), qk4, 2);
                        y3 = vfmaq_laneq_f32(y3, vld1q_f32(sc->U[j + 2] + dv + 12), qk4, 2);

                        y0 = vfmaq_laneq_f32(y0, vld1q_f32(sc->U[j + 3] + dv +  0), qk4, 3);
                        y1 = vfmaq_laneq_f32(y1, vld1q_f32(sc->U[j + 3] + dv +  4), qk4, 3);
                        y2 = vfmaq_laneq_f32(y2, vld1q_f32(sc->U[j + 3] + dv +  8), qk4, 3);
                        y3 = vfmaq_laneq_f32(y3, vld1q_f32(sc->U[j + 3] + dv + 12), qk4, 3);
                    }
                    for (; j <= t; j++) {
                        float32x4_t vqk = vdupq_n_f32(sc->QK[t][j]);
                        y0 = vfmaq_f32(y0, vld1q_f32(sc->U[j] + dv +  0), vqk);
                        y1 = vfmaq_f32(y1, vld1q_f32(sc->U[j] + dv +  4), vqk);
                        y2 = vfmaq_f32(y2, vld1q_f32(sc->U[j] + dv +  8), vqk);
                        y3 = vfmaq_f32(y3, vld1q_f32(sc->U[j] + dv + 12), vqk);
                    }
                    vst1q_f32(yt + dv +  0, y0); vst1q_f32(yt + dv +  4, y1);
                    vst1q_f32(yt + dv +  8, y2); vst1q_f32(yt + dv + 12, y3);
                }
                float32x4_t ss0 = vdupq_n_f32(0.0f), ss1 = vdupq_n_f32(0.0f);
                for (int dv = 0; dv < Q4_LA_DV; dv += 8) {
                    float32x4_t a0 = vld1q_f32(yt + dv), a1 = vld1q_f32(yt + dv + 4);
                    ss0 = vfmaq_f32(ss0, a0, a0); ss1 = vfmaq_f32(ss1, a1, a1);
                }
                float inv_rms = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(ss0, ss1)) / (float)Q4_LA_DV + Q4_EPS);
                const float *zh = c->z_all + (size_t)(t0 + t) * Q4_LA_Z_DIM + hv * Q4_LA_DV;
                float *yo = c->y_norm_all + (size_t)(t0 + t) * Q4_LA_Z_DIM + hv * Q4_LA_DV;
                float32x4_t vinv = vdupq_n_f32(inv_rms);
                for (int dv = 0; dv < Q4_LA_DV; dv += 4) {
                    uint16x4_t bw = vld1_u16(c->lw->la_norm + dv);
                    float32x4_t wn = vreinterpretq_f32_u32(vshll_n_u16(bw, 16));
                    float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yt + dv), vinv), wn);
                    vst1q_f32(yo + dv, vmulq_f32(yv, fast_sigmoidq_f32(vld1q_f32(zh + dv))));
                }
#else
                for (int j = 0; j <= t; j++) {
                    float qkj = sc->QK[t][j];
                    for (int dv = 0; dv < Q4_LA_DV; dv++) yt[dv] += qkj * sc->U[j][dv];
                }
                float ss = 0.0f;
                for (int dv = 0; dv < Q4_LA_DV; dv++) ss += yt[dv] * yt[dv];
                float inv_rms = 1.0f / sqrtf(ss / (float)Q4_LA_DV + Q4_EPS);
                const float *zh = c->z_all + (size_t)(t0 + t) * Q4_LA_Z_DIM + hv * Q4_LA_DV;
                float *yo = c->y_norm_all + (size_t)(t0 + t) * Q4_LA_Z_DIM + hv * Q4_LA_DV;
                for (int dv = 0; dv < Q4_LA_DV; dv++) {
                    yo[dv] = (yt[dv] * inv_rms * bf16_to_f32(c->lw->la_norm[dv])) * sigmoid_f(zh[dv]);
                }
#endif
            }

            /* 6. Exact state update: S = exp(G[cb-1]) * S + delta^T @ Ks, where Ks[j] = exp(G[cb-1]-G[j]) * K_blk[j] */
            float g_end = G[cb - 1];
            for (int j = 0; j < cb; j++) {
                float dj = expf(g_end - G[j]); /* <= 1.0f, zero overflow! */
                float *kj = sc->K_blk[j];
#if defined(__aarch64__)
                float32x4_t vdj = vdupq_n_f32(dj);
                for (int d = 0; d < Q4_LA_DK; d += 8) {
                    vst1q_f32(kj + d,     vmulq_f32(vld1q_f32(kj + d),     vdj));
                    vst1q_f32(kj + d + 4, vmulq_f32(vld1q_f32(kj + d + 4), vdj));
                }
#else
                for (int d = 0; d < Q4_LA_DK; d++) kj[d] *= dj;
#endif
            }
            dn_state_rank_update(sc->S, expG[cb - 1], (const float (*)[Q4_LA_DV])sc->U,
                                 (const float (*)[Q4_LA_DK])sc->K_blk, cb);
        }

        /* Single FP16 state write at end of B=128 tokens (4x fewer FP16 writes + 4x less long-context drift!) */
        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            q4_state_f16_t *sr = S_out + (size_t)dv * Q4_LA_DK;
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                vst1q_f16(sr + dk, vcombine_f16(vcvt_f16_f32(vld1q_f32(sc->S[dv] + dk)),
                                                vcvt_f16_f32(vld1q_f32(sc->S[dv] + dk + 4))));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) sr[dk] = sc->S[dv][dk];
#endif
        }
    }

    free(sc);
}

static void run_linear_attn_batch_ex(q4_model_t *m, int l, const float *x_all, int B, float *out_all,
                                     q4_mtp_snaps_t *sn, int skip_out_proj) {
    const layer_weights_t *lw = &m->layers[l];
    f2a_dec_scr_t *ds = (B <= 4) ? ensure_dec_scratch() : NULL;
    float    *qkv_all    = ds ? ds->qkv    : (float    *)malloc((size_t)B * Q4_LA_QKV_DIM * sizeof(float));
    float    *z_all      = ds ? ds->z      : (float    *)malloc((size_t)B * Q4_LA_Z_DIM * sizeof(float));
    float    *conv_all   = ds ? ds->conv   : (float    *)malloc((size_t)B * Q4_LA_QKV_DIM * sizeof(float));
    float    *y_norm_all = ds ? ds->y_norm : (float    *)malloc((size_t)B * Q4_LA_Z_DIM * sizeof(float));
    xq_cpu_t *xqs        = ds ? ds->xqs    : (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    float a_all[Q4_PREFILL_DENSE_B * Q4_LA_HV], b_all[Q4_PREFILL_DENSE_B * Q4_LA_HV];

    double tp0 = now_s();
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B >= 2 && B <= 4 && lw->la_qkv.w_va && lw->la_qkv.bits == 4) {
        static int s_laqkv_pct = -1;
        if (s_laqkv_pct < 0) {
            const char *ev = getenv("Q4_LAQKV_NPU_PCT");
            s_laqkv_pct = ev ? atoi(ev) : 85;
        }
        int npu_r = q4_row_split_count(Q4_LA_QKV_DIM, s_laqkv_pct);
        if (npu_r <= 0) {
            quantize_x_batch(x_all, B, Q4_D, 64, xqs);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_qkv, x_all, xqs, B, qkv_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_z, x_all, xqs, B, z_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_a, x_all, xqs, B, a_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_b, x_all, xqs, B, b_all);
        } else if (npu_r >= Q4_LA_QKV_DIM) {
            npu_submit_q4_gemm1(&m->npu, &lw->la_qkv, x_all, B);
            quantize_x_batch(x_all, B, Q4_D, 64, xqs);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_z, x_all, xqs, B, z_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_a, x_all, xqs, B, a_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_b, x_all, xqs, B, b_all);
            npu_finish_q4_gemm1(&m->npu, Q4_LA_QKV_DIM, B, qkv_all);
        } else {
            npu_submit_q4_gemm1_rows(&m->npu, &lw->la_qkv, x_all, B, 0, npu_r);
            quantize_x_batch(x_all, B, Q4_D, 64, xqs);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_z, x_all, xqs, B, z_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_a, x_all, xqs, B, a_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_b, x_all, xqs, B, b_all);
            qmat_gemm_cpu_rows_preq(&m->pool, &lw->la_qkv, x_all, xqs, B, qkv_all, npu_r, Q4_LA_QKV_DIM);
            npu_finish_q4_gemm1_rows(&m->npu, Q4_LA_QKV_DIM, B, 0, npu_r, qkv_all);
        }
    } else if (B > 4 && npu_q4_gemm_large_supported(m, &lw->la_qkv)) {
        /* F4-2 + F5-lite Auto-Adaptive Dual-Chip Prefill: NPU runs adaptive % of la_qkv (up to 100% under
         * thermal cap, down to ~55% when cold 4.32 GHz) || 8 Oryon cores run la_z/a/b(cb) + remaining la_qkv! */
        for (int b0 = 0; b0 < B; b0 += Q4_GEMM_L_MAX_B) {
            int cb = B - b0; if (cb > Q4_GEMM_L_MAX_B) cb = Q4_GEMM_L_MAX_B;
            int n_npu = (cb >= 16) ? (int)(cb * g_adapt_la_qkv.pct * 0.01f + 0.5f) : cb;
            if (n_npu < 8 && cb >= 16) n_npu = 8;
            if (n_npu > cb) n_npu = cb;
            int n_cpu_qkv = cb - n_npu;
            const float *xc = x_all + (size_t)b0 * Q4_D;
            npu_submit_q4_gemm_large1(&m->npu, &lw->la_qkv, xc, n_npu);
            double tc0 = now_s();
            quantize_x_batch_par(&m->pool, xc, cb, Q4_D, 64, xqs + b0);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_z, xc, xqs + b0, cb, z_all + (size_t)b0 * Q4_LA_Z_DIM);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_a, xc, xqs + b0, cb, a_all + (size_t)b0 * Q4_LA_HV);
            qmat_gemm_cpu_preq(&m->pool, &lw->la_b, xc, xqs + b0, cb, b_all + (size_t)b0 * Q4_LA_HV);
            if (n_cpu_qkv > 0) {
                qmat_gemm_cpu_preq(&m->pool, &lw->la_qkv, xc + (size_t)n_npu * Q4_D, xqs + b0 + n_npu, n_cpu_qkv,
                                   qkv_all + (size_t)(b0 + n_npu) * Q4_LA_QKV_DIM);
            }
            double cpu_s = now_s() - tc0, wait_s = 0.0, dsp_s = 0.0;
            npu_finish_q4_gemm_large1_ex(&m->npu, Q4_D, Q4_LA_QKV_DIM, n_npu, qkv_all + (size_t)b0 * Q4_LA_QKV_DIM,
                                         &wait_s, &dsp_s);
            if (cb >= 32) npu_adapt_update(&g_adapt_la_qkv, cpu_s, wait_s, dsp_s, n_npu < cb, n_npu > 8);
        }
    } else
#endif
    {
        quantize_x_batch_par(&m->pool, x_all, B, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_qkv, x_all, xqs, B, qkv_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_z,   x_all, xqs, B, z_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_a,   x_all, xqs, B, a_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_b,   x_all, xqs, B, b_all);
    }
    double tp1 = now_s();
    m->p_la_proj_s += tp1 - tp0;

    /* F2a-4: O(1) swap S_prev <-> la_S[l] when sn != NULL (Lazy-Replay!) + fused 8-core conv1d + L2norm + DeltaNet! */
    const q4_state_f16_t *S_in = m->state.la_S[l];
    q4_state_f16_t *S_out = m->state.la_S[l];
    if (sn) {
        q4_state_f16_t *prev = m->state.la_S[l];
        m->state.la_S[l] = sn->la_S_prev[l];
        sn->la_S_prev[l] = prev;
        S_in  = sn->la_S_prev[l]; /* read-only pre-verify state */
        S_out = m->state.la_S[l]; /* receives single post-B FP16 write */
    }

    int can_fuse_conv = (m->pool.nt > 0 && (Q4_LA_HV % m->pool.nt) == 0 && ((Q4_LA_HV / m->pool.nt) & 1) == 0);
    if (sn == NULL && B >= 16) {
        /* F3-3 Fast Path: Chunkwise WY DeltaNet (C=64) across full B=128 in 1 single barrier + 1 FP16 state write! */
        if (!can_fuse_conv) {
            la_conv1d_range(lw->la_conv, m->state.la_conv[l], qkv_all, conv_all, NULL, l, B, 0, Q4_LA_QKV_DIM);
            const float q_scale = 1.0f / sqrtf((float)Q4_LA_DK);
            for (int t = 0; t < B; t++) {
                float *co = conv_all + (size_t)t * Q4_LA_QKV_DIM;
                for (int hk = 0; hk < Q4_LA_HK; hk++) {
                    la_l2norm_head(co + hk * Q4_LA_DK, co + 2048 + hk * Q4_LA_DK, q_scale);
                }
            }
        }
        deltanet_batch_ctx_t dc = {
            lw, l, B, can_fuse_conv,
            qkv_all, m->state.la_conv[l], conv_all, z_all, a_all, b_all,
            S_in, S_out, NULL, y_norm_all
        };
        cpu_pool_run(&m->pool, deltanet_wy_chunk64_worker, &dc);
    } else {
        for (int t0 = 0; t0 < B; t0 += Q4_MAX_BATCH) {
            int tb = B - t0; if (tb > Q4_MAX_BATCH) tb = Q4_MAX_BATCH;
            q4_mtp_snaps_t *sn_cur = (t0 == 0) ? sn : NULL;
            const q4_state_f16_t *cur_Sin = (t0 == 0) ? S_in : S_out;
            if (!can_fuse_conv) {
                la_conv1d_range(lw->la_conv, m->state.la_conv[l],
                                qkv_all + (size_t)t0 * Q4_LA_QKV_DIM,
                                conv_all + (size_t)t0 * Q4_LA_QKV_DIM,
                                sn_cur, l, tb, 0, Q4_LA_QKV_DIM);
                const float q_scale = 1.0f / sqrtf((float)Q4_LA_DK);
                for (int t = 0; t < tb; t++) {
                    float *co = conv_all + (size_t)(t0 + t) * Q4_LA_QKV_DIM;
                    for (int hk = 0; hk < Q4_LA_HK; hk++) {
                        la_l2norm_head(co + hk * Q4_LA_DK, co + 2048 + hk * Q4_LA_DK, q_scale);
                    }
                    if (sn_cur && t < sn_cur->n_snaps) {
                        memcpy(sn_cur->la_replay_qkv[l] + (size_t)t * Q4_LA_QKV_DIM, co, Q4_LA_QKV_DIM * sizeof(float));
                    }
                }
            }
            deltanet_batch_ctx_t dc = {
                lw, l, tb, can_fuse_conv,
                qkv_all + (size_t)t0 * Q4_LA_QKV_DIM,
                m->state.la_conv[l],
                conv_all + (size_t)t0 * Q4_LA_QKV_DIM,
                z_all + (size_t)t0 * Q4_LA_Z_DIM,
                a_all + (size_t)t0 * Q4_LA_HV,
                b_all + (size_t)t0 * Q4_LA_HV,
                cur_Sin, S_out, sn_cur,
                y_norm_all + (size_t)t0 * Q4_LA_Z_DIM
            };
            cpu_pool_run(&m->pool, deltanet_batch_worker, &dc);
        }
    }
    double tp2 = now_s();
    m->p_la_state_s += tp2 - tp1;
    if (skip_out_proj && ds) return;

#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B >= 2 && B <= 4 && lw->la_out.w_va && lw->la_out.bits == 4) {
        if (m->npu_gemm_out) {
            static int s_out_pct = -1;
            if (s_out_pct < 0) {
                const char *ev = getenv("Q4_OUT_NPU_PCT");
                s_out_pct = ev ? atoi(ev) : 70;
            }
            int npu_r = q4_row_split_count(Q4_D, s_out_pct);
            if (npu_r <= 0) {
                qmat_gemm_cpu(&m->pool, &lw->la_out, y_norm_all, B, out_all);
            } else if (npu_r >= Q4_D) {
                npu_submit_q4_gemm1(&m->npu, &lw->la_out, y_norm_all, B);
                npu_finish_q4_gemm1(&m->npu, Q4_D, B, out_all);
            } else {
                npu_submit_q4_gemm1_rows(&m->npu, &lw->la_out, y_norm_all, B, 0, npu_r);
                quantize_x_batch(y_norm_all, B, Q4_LA_Z_DIM, 64, xqs);
                qmat_gemm_cpu_rows_preq(&m->pool, &lw->la_out, y_norm_all, xqs, B, out_all, npu_r, Q4_D);
                npu_finish_q4_gemm1_rows(&m->npu, Q4_D, B, 0, npu_r, out_all);
            }
        } else {
            /* Dual-Chip Token-Split la_out: Token 0 on Hexagon v79 || Tokens 1..B-1 on Oryon CPU! */
            npu_submit_gemv1(&m->npu, &lw->la_out, y_norm_all);
            if (B == 2) qmat_gemv_cpu(&m->pool, &lw->la_out, y_norm_all + Q4_LA_Z_DIM, out_all + Q4_D);
            else qmat_gemm_cpu(&m->pool, &lw->la_out, y_norm_all + Q4_LA_Z_DIM, B - 1, out_all + Q4_D);
            npu_finish_gemv1(&m->npu, Q4_D, out_all);
        }
    } else if (B >= 16 && npu_q4_gemm_large_supported(m, &lw->la_out)) {
        qmat_gemm_dual_large(m, &lw->la_out, y_norm_all, NULL, B, out_all);
    } else
#endif
    {
        qmat_gemm_cpu(&m->pool, &lw->la_out, y_norm_all, B, out_all);
    }
    m->p_la_proj_s += now_s() - tp2;

    if (!ds) { free(qkv_all); free(z_all); free(conv_all); free(y_norm_all); free(xqs); }
}

static void run_linear_attn_batch(q4_model_t *m, int l, const float *x_all, int B, float *out_all, q4_mtp_snaps_t *sn) {
    run_linear_attn_batch_ex(m, l, x_all, B, out_all, sn, 0);
}

/* Single-pass read-only causal DeltaNet worker for batched commit_p1 loop passes (B_act = 2..4):
 * Reads sn->la_S_prev[l] ONCE into L1 registers, computes exact per-token causal readout for each
 * active b in act_b[] without mutating S_prev/la_S/la_conv, advancing L1 row via Pass-0 replay! */
typedef struct {
    const layer_weights_t *lw;
    const q4_mtp_snaps_t  *sn;
    int l;
    int B_act;
    int act_b[4];
    const float *conv_all;
    const float *z_all;
    const float *a_all;
    const float *b_all;
    float *y_norm_all;
} deltanet_loop_p1_ctx_t;

static void deltanet_loop_p1_batch_worker(int tid, int nt, void *vctx) {
    const deltanet_loop_p1_ctx_t *c = (const deltanet_loop_p1_ctx_t *)vctx;
    const layer_weights_t *lw = c->lw;
    const int l = c->l, B_act = c->B_act;
    const int max_b = c->act_b[B_act - 1];
    const float *rep_qkv = c->sn->la_replay_qkv[l];

    for (int hv = tid; hv < Q4_LA_HV; hv += nt) {
        int hk = hv >> 1;
        float A_exp = -expf(bf16_to_f32(lw->la_A_log[hv]));
        float dt_b  = bf16_to_f32(lw->la_dt_bias[hv]);

        float act_dec[4], act_bet[4];
        for (int k = 0; k < B_act; k++) {
            act_dec[k] = expf(A_exp * softplus_f(c->a_all[(size_t)k * Q4_LA_HV + hv] + dt_b));
            act_bet[k] = sigmoid_f(c->b_all[(size_t)k * Q4_LA_HV + hv]);
        }
        float rep_dec[Q4_MTP_MAX_SNAPS], rep_bet[Q4_MTP_MAX_SNAPS];
        for (int t = 0; t < max_b; t++) {
            rep_dec[t] = expf(A_exp * softplus_f(c->sn->la_replay_a[l][t][hv] + dt_b));
            rep_bet[t] = sigmoid_f(c->sn->la_replay_b[l][t][hv]);
        }

        const q4_state_f16_t *S_in = c->sn->la_S_prev[l] + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        float row[Q4_LA_DK] __attribute__((aligned(64)));
        float yh[4][Q4_LA_DV];
        float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            const q4_state_f16_t *Sr_in = S_in + dv * Q4_LA_DK;
#if defined(__aarch64__)
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                float16x8_t h8 = vld1q_f16(Sr_in + dk);
                vst1q_f32(row + dk,     vcvt_f32_f16(vget_low_f16(h8)));
                vst1q_f32(row + dk + 4, vcvt_f32_f16(vget_high_f16(h8)));
            }
#else
            for (int dk = 0; dk < Q4_LA_DK; dk++) row[dk] = Sr_in[dk];
#endif
            int ki = 0;
            for (int b = 0; b <= max_b; b++) {
                if (ki < B_act && c->act_b[ki] == b) {
                    const float *ck = c->conv_all + (size_t)ki * Q4_LA_QKV_DIM;
                    const float *qh = ck + hk * Q4_LA_DK;
                    const float *kh = ck + 2048 + hk * Q4_LA_DK;
                    const float *vh = ck + 4096 + hv * Q4_LA_DV;
                    float dec = act_dec[ki], bet = act_bet[ki];
#if defined(__aarch64__)
                    float32x4_t vdec = vdupq_n_f32(dec);
                    float32x4_t vmem0 = vdupq_n_f32(0.0f), vmem1 = vdupq_n_f32(0.0f);
                    float32x4_t vq0 = vdupq_n_f32(0.0f), vq1 = vdupq_n_f32(0.0f);
                    float32x4_t vkq0 = vdupq_n_f32(0.0f), vkq1 = vdupq_n_f32(0.0f);
                    for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                        float32x4_t s0 = vmulq_f32(vld1q_f32(row + dk),     vdec);
                        float32x4_t s1 = vmulq_f32(vld1q_f32(row + dk + 4), vdec);
                        float32x4_t k0 = vld1q_f32(kh + dk), k1 = vld1q_f32(kh + dk + 4);
                        float32x4_t q0 = vld1q_f32(qh + dk), q1 = vld1q_f32(qh + dk + 4);
                        vmem0 = vfmaq_f32(vmem0, s0, k0);
                        vmem1 = vfmaq_f32(vmem1, s1, k1);
                        vq0   = vfmaq_f32(vq0,   s0, q0);
                        vq1   = vfmaq_f32(vq1,   s1, q1);
                        vkq0  = vfmaq_f32(vkq0,  k0, q0);
                        vkq1  = vfmaq_f32(vkq1,  k1, q1);
                    }
                    float kv_mem = vaddvq_f32(vaddq_f32(vmem0, vmem1));
                    float delta  = (vh[dv] - kv_mem) * bet;
                    float yv     = vaddvq_f32(vaddq_f32(vq0, vq1)) + delta * vaddvq_f32(vaddq_f32(vkq0, vkq1));
#else
                    float kv_mem = 0.0f, sq_dot = 0.0f, kq_dot = 0.0f;
                    for (int dk = 0; dk < Q4_LA_DK; dk++) {
                        float sd = row[dk] * dec;
                        kv_mem += sd * kh[dk];
                        sq_dot += sd * qh[dk];
                        kq_dot += kh[dk] * qh[dk];
                    }
                    float delta = (vh[dv] - kv_mem) * bet;
                    float yv = sq_dot + delta * kq_dot;
#endif
                    yh[ki][dv] = yv;
                    ss[ki] += yv * yv;
                    ki++;
                }
                if (b < max_b) {
                    const float *rk = rep_qkv + (size_t)b * Q4_LA_QKV_DIM + 2048 + hk * Q4_LA_DK;
                    const float *rv = rep_qkv + (size_t)b * Q4_LA_QKV_DIM + 4096 + hv * Q4_LA_DV;
                    float rdec = rep_dec[b], rbet = rep_bet[b];
#if defined(__aarch64__)
                    float32x4_t vdec = vdupq_n_f32(rdec), vmem0 = vdupq_n_f32(0.0f), vmem1 = vdupq_n_f32(0.0f);
                    for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                        float32x4_t s0 = vmulq_f32(vld1q_f32(row + dk),     vdec);
                        float32x4_t s1 = vmulq_f32(vld1q_f32(row + dk + 4), vdec);
                        vst1q_f32(row + dk, s0); vst1q_f32(row + dk + 4, s1);
                        vmem0 = vfmaq_f32(vmem0, s0, vld1q_f32(rk + dk));
                        vmem1 = vfmaq_f32(vmem1, s1, vld1q_f32(rk + dk + 4));
                    }
                    float kv_mem = vaddvq_f32(vaddq_f32(vmem0, vmem1));
                    float delta  = (rv[dv] - kv_mem) * rbet;
                    float32x4_t vdel = vdupq_n_f32(delta);
                    for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                        vst1q_f32(row + dk,     vfmaq_f32(vld1q_f32(row + dk),     vdel, vld1q_f32(rk + dk)));
                        vst1q_f32(row + dk + 4, vfmaq_f32(vld1q_f32(row + dk + 4), vdel, vld1q_f32(rk + dk + 4)));
                    }
#else
                    float kv_mem = 0.0f;
                    for (int dk = 0; dk < Q4_LA_DK; dk++) { row[dk] *= rdec; kv_mem += row[dk] * rk[dk]; }
                    float delta = (rv[dv] - kv_mem) * rbet;
                    for (int dk = 0; dk < Q4_LA_DK; dk++) row[dk] += delta * rk[dk];
#endif
                }
            }
        }

        for (int k = 0; k < B_act; k++) {
            float inv_rms = 1.0f / sqrtf(ss[k] / (float)Q4_LA_DV + Q4_EPS);
            float *yo = c->y_norm_all + (size_t)k * Q4_LA_Z_DIM + hv * Q4_LA_DV;
            const float *zh = c->z_all + (size_t)k * Q4_LA_Z_DIM + hv * Q4_LA_DV;
#if defined(__aarch64__)
            float32x4_t vinv = vdupq_n_f32(inv_rms);
            for (int dv = 0; dv < Q4_LA_DV; dv += 4) {
                uint16x4_t bw = vld1_u16(lw->la_norm + dv);
                float32x4_t wn = vreinterpretq_f32_u32(vshll_n_u16(bw, 16));
                float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh[k] + dv), vinv), wn);
                vst1q_f32(yo + dv, vmulq_f32(yv, fast_sigmoidq_f32(vld1q_f32(zh + dv))));
            }
#else
            for (int dv = 0; dv < Q4_LA_DV; dv++) {
                yo[dv] = (yh[k][dv] * inv_rms * bf16_to_f32(lw->la_norm[dv])) * sigmoid_f(zh[dv]);
            }
#endif
        }
    }
}

static void run_linear_attn_batch_loop_p1(q4_model_t *m, int l, const float *x_all, int B_act,
                                          const int *act_b, const q4_mtp_snaps_t *sn, float *out_all) {
    const layer_weights_t *lw = &m->layers[l];
    f2a_dec_scr_t *ds = ensure_dec_scratch();
    float    *qkv_all    = ds->qkv;
    float    *z_all      = ds->z;
    float    *conv_all   = ds->conv;
    float    *y_norm_all = ds->y_norm;
    xq_cpu_t *xqs        = ds->xqs;
    float a_all[4 * Q4_LA_HV], b_all[4 * Q4_LA_HV];

    double tp0 = now_s();
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B_act >= 2 && B_act <= 4 && lw->la_qkv.w_va && lw->la_qkv.bits == 4) {
        npu_submit_q4_gemm1(&m->npu, &lw->la_qkv, x_all, B_act);
        quantize_x_batch(x_all, B_act, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_z, x_all, xqs, B_act, z_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_a, x_all, xqs, B_act, a_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_b, x_all, xqs, B_act, b_all);
        npu_finish_q4_gemm1(&m->npu, Q4_LA_QKV_DIM, B_act, qkv_all);
    } else
#endif
    {
        quantize_x_batch_par(&m->pool, x_all, B_act, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_qkv, x_all, xqs, B_act, qkv_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_z,   x_all, xqs, B_act, z_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_a,   x_all, xqs, B_act, a_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->la_b,   x_all, xqs, B_act, b_all);
    }
    double tp1 = now_s();
    m->p_la_proj_s += tp1 - tp0;

    const uint16_t *cw = lw->la_conv;
    const float q_scale = 1.0f / sqrtf((float)Q4_LA_DK);
    for (int k = 0; k < B_act; k++) {
        int b = act_b[k];
        const float *cs_in = (b == 0) ? m->loop.pre_la_conv[l] : sn->la_conv[b - 1][l];
        const float *qkv = qkv_all + (size_t)k * Q4_LA_QKV_DIM;
        float *co = conv_all + (size_t)k * Q4_LA_QKV_DIM;
#if defined(__aarch64__)
        for (int c = 0; c < Q4_LA_QKV_DIM; c += 4) {
            float r0 = bf16_to_f32(cw[(c+0)*4+0])*cs_in[0*Q4_LA_QKV_DIM+c+0] + bf16_to_f32(cw[(c+0)*4+1])*cs_in[1*Q4_LA_QKV_DIM+c+0]
                     + bf16_to_f32(cw[(c+0)*4+2])*cs_in[2*Q4_LA_QKV_DIM+c+0] + bf16_to_f32(cw[(c+0)*4+3])*qkv[c+0];
            float r1 = bf16_to_f32(cw[(c+1)*4+0])*cs_in[0*Q4_LA_QKV_DIM+c+1] + bf16_to_f32(cw[(c+1)*4+1])*cs_in[1*Q4_LA_QKV_DIM+c+1]
                     + bf16_to_f32(cw[(c+1)*4+2])*cs_in[2*Q4_LA_QKV_DIM+c+1] + bf16_to_f32(cw[(c+1)*4+3])*qkv[c+1];
            float r2 = bf16_to_f32(cw[(c+2)*4+0])*cs_in[0*Q4_LA_QKV_DIM+c+2] + bf16_to_f32(cw[(c+2)*4+1])*cs_in[1*Q4_LA_QKV_DIM+c+2]
                     + bf16_to_f32(cw[(c+2)*4+2])*cs_in[2*Q4_LA_QKV_DIM+c+2] + bf16_to_f32(cw[(c+2)*4+3])*qkv[c+2];
            float r3 = bf16_to_f32(cw[(c+3)*4+0])*cs_in[0*Q4_LA_QKV_DIM+c+3] + bf16_to_f32(cw[(c+3)*4+1])*cs_in[1*Q4_LA_QKV_DIM+c+3]
                     + bf16_to_f32(cw[(c+3)*4+2])*cs_in[2*Q4_LA_QKV_DIM+c+3] + bf16_to_f32(cw[(c+3)*4+3])*qkv[c+3];
            float tmp4[4] = { r0, r1, r2, r3 };
            vst1q_f32(co + c, fast_siluq_f32(vld1q_f32(tmp4)));
        }
#else
        for (int c = 0; c < Q4_LA_QKV_DIM; c++) {
            float r = bf16_to_f32(cw[c * 4 + 0]) * cs_in[0 * Q4_LA_QKV_DIM + c]
                    + bf16_to_f32(cw[c * 4 + 1]) * cs_in[1 * Q4_LA_QKV_DIM + c]
                    + bf16_to_f32(cw[c * 4 + 2]) * cs_in[2 * Q4_LA_QKV_DIM + c]
                    + bf16_to_f32(cw[c * 4 + 3]) * qkv[c];
            co[c] = silu_f(r);
        }
#endif
        for (int hk = 0; hk < Q4_LA_HK; hk++) {
            la_l2norm_head(co + hk * Q4_LA_DK, co + 2048 + hk * Q4_LA_DK, q_scale);
        }
    }

    deltanet_loop_p1_ctx_t dc;
    dc.lw = lw; dc.sn = sn; dc.l = l; dc.B_act = B_act;
    for (int k = 0; k < B_act; k++) dc.act_b[k] = act_b[k];
    dc.conv_all = conv_all; dc.z_all = z_all; dc.a_all = a_all; dc.b_all = b_all; dc.y_norm_all = y_norm_all;
    cpu_pool_run(&m->pool, deltanet_loop_p1_batch_worker, &dc);
    double tp2 = now_s();
    m->p_la_state_s += tp2 - tp1;

#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B_act >= 2 && B_act <= 4 && lw->la_out.w_va && lw->la_out.bits == 4) {
        if (m->npu_gemm_out) {
            npu_submit_q4_gemm1(&m->npu, &lw->la_out, y_norm_all, B_act);
            npu_finish_q4_gemm1(&m->npu, Q4_D, B_act, out_all);
        } else {
            npu_submit_gemv1(&m->npu, &lw->la_out, y_norm_all);
            if (B_act == 2) qmat_gemv_cpu(&m->pool, &lw->la_out, y_norm_all + Q4_LA_Z_DIM, out_all + Q4_D);
            else qmat_gemm_cpu(&m->pool, &lw->la_out, y_norm_all + Q4_LA_Z_DIM, B_act - 1, out_all + Q4_D);
            npu_finish_gemv1(&m->npu, Q4_D, out_all);
        }
    } else
#endif
    {
        qmat_gemm_cpu(&m->pool, &lw->la_out, y_norm_all, B_act, out_all);
    }
    m->p_la_proj_s += now_s() - tp2;
}

/* Adaptive GQA-Grouped Causal Multi-Token INT8 Paged Full Attention (with Native QSA Sparse 32K!)
 * Shares each contiguous K/V load across 2/4/8 Q heads while saturating all 8 Oryon cores! */
typedef struct {
    const q4_state_t *st;
    const layer_weights_t *lw;
    int fi, base_pos, B;
    const int (*pos3d)[3]; /* optional [B][3] 3D MRoPE positions */
    const float *qsa_qk_all;
    int32_t *sel_blocks_all; /* [B][Q4_QSA_TOPK] */
} qsa_batch_sel_ctx_t;

static void qsa_batch_sel_worker(int tid, int nt, void *vctx) {
    const qsa_batch_sel_ctx_t *c = (const qsa_batch_sel_ctx_t *)vctx;
    const int n_tiles = (c->B + 3) / 4;
    const int8_t *bk_base = c->st->qsa_bk_q[c->fi];
    const float  *bs_base = c->st->qsa_bk_s[c->fi];

    for (int tile = tid; tile < n_tiles; tile += nt) {
        int b0 = tile * 4;
        int qb_cnt = c->B - b0;
        if (qb_cnt > 4) qb_cnt = 4;

        int n_comp[4] = {0, 0, 0, 0};
        int active_idx[4], n_act = 0, n_max = 0;
        int8_t qq[4][Q4_QSA_HQ][Q4_QSA_HD] __attribute__((aligned(64)));
        float  qsc[4][Q4_QSA_HQ];

        for (int q = 0; q < qb_cnt; q++) {
            int b = b0 + q;
            int pos = c->base_pos + b;
            int nc = (pos + 1) / Q4_QSA_BLOCK;
            if (nc <= Q4_QSA_TOPK) continue;
            float q_idx[Q4_QSA_HQ * Q4_QSA_HD];
            const float *q_raw = c->qsa_qk_all + (size_t)b * (Q4_QSA_HQ + 1) * Q4_QSA_HD;
            if (c->pos3d) {
                qsa_prepare_query_3d(q_raw, c->lw->qsa_q_norm,
                                     c->pos3d[b][0], c->pos3d[b][1], c->pos3d[b][2],
                                     c->st->rope_inv_freq, q_idx);
            } else {
                int rp = pos + c->st->rope_delta;
                qsa_prepare_query(q_raw, c->lw->qsa_q_norm, rp, c->st->rope_inv_freq, q_idx);
            }
            for (int h = 0; h < Q4_QSA_HQ; h++) {
                quantize_vec128_i8(q_idx + h * Q4_QSA_HD, qq[n_act][h], &qsc[n_act][h]);
            }
            n_comp[n_act] = nc;
            active_idx[n_act] = b;
            if (nc > n_max) n_max = nc;
            n_act++;
        }
        if (n_act == 0) continue;

        float sc_stack[4 * 2048];
        float *sc_buf = (n_max <= 2048) ? sc_stack : (float *)malloc((size_t)n_act * (size_t)n_max * sizeof(float));

        /* F2b-1: Load each contiguous INT8 block key ONCE into 8 NEON regs and score all <=4 queries x 4 heads! */
        for (int blk = 0; blk < n_max; blk++) {
            const int8_t *bk = bk_base + (size_t)blk * Q4_QSA_HD;
            float bs = bs_base[blk];
#if defined(__ARM_FEATURE_DOTPROD)
            int8x16_t k0 = vld1q_s8(bk +   0), k1 = vld1q_s8(bk +  16);
            int8x16_t k2 = vld1q_s8(bk +  32), k3 = vld1q_s8(bk +  48);
            int8x16_t k4 = vld1q_s8(bk +  64), k5 = vld1q_s8(bk +  80);
            int8x16_t k6 = vld1q_s8(bk +  96), k7 = vld1q_s8(bk + 112);
            for (int a = 0; a < n_act; a++) {
                float sum_r = 0.0f;
                for (int h = 0; h < Q4_QSA_HQ; h++) {
                    const int8_t *qh = qq[a][h];
                    int32x4_t vd = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qh +  0), k0), vld1q_s8(qh +  16), k1);
                    vd = vdotq_s32(vdotq_s32(vd, vld1q_s8(qh +  32), k2), vld1q_s8(qh +  48), k3);
                    vd = vdotq_s32(vdotq_s32(vd, vld1q_s8(qh +  64), k4), vld1q_s8(qh +  80), k5);
                    vd = vdotq_s32(vdotq_s32(vd, vld1q_s8(qh +  96), k6), vld1q_s8(qh + 112), k7);
                    float rv = (float)vaddvq_s32(vd) * (qsc[a][h] * bs);
                    if (rv > 0.0f) sum_r += rv;
                }
                sc_buf[(size_t)a * (size_t)n_max + (size_t)blk] = sum_r;
            }
#else
            for (int a = 0; a < n_act; a++) {
                float sum_r = 0.0f;
                for (int h = 0; h < Q4_QSA_HQ; h++) {
                    float rv = (float)dot_i8_128(qq[a][h], bk) * (qsc[a][h] * bs);
                    if (rv > 0.0f) sum_r += rv;
                }
                sc_buf[(size_t)a * (size_t)n_max + (size_t)blk] = sum_r;
            }
#endif
        }

        for (int a = 0; a < n_act; a++) {
            qsa_pick_topk_from_scores(sc_buf + (size_t)a * (size_t)n_max, n_comp[a],
                                      c->sel_blocks_all + (size_t)active_idx[a] * Q4_QSA_TOPK);
        }
        if (sc_buf != sc_stack) free(sc_buf);
    }
}

typedef struct {
    const int8_t *bk_base;
    const float  *bs_base;
    int           n_act, n_max;
    int           n_comp[4];
    int           active_idx[4];
    int8_t        qq[4][Q4_QSA_HQ][Q4_QSA_HD] __attribute__((aligned(64)));
    float         qsc[4][Q4_QSA_HQ];
    float        *sc_buf;
    int32_t      *sel_blocks_all;
} qsa_small_sel_ctx_t;

static void qsa_small_score_worker(int tid, int nt, void *vctx) {
    const qsa_small_sel_ctx_t *c = (const qsa_small_sel_ctx_t *)vctx;
    int blk0 = (c->n_max * tid) / nt;
    int blk1 = (c->n_max * (tid + 1)) / nt;
    const int8_t *bk_base = c->bk_base;
    const float  *bs_base = c->bs_base;
    const int n_act = c->n_act;
    const int n_max = c->n_max;
    float *sc_buf = c->sc_buf;

    for (int blk = blk0; blk < blk1; blk++) {
        const int8_t *bk = bk_base + (size_t)blk * Q4_QSA_HD;
        float bs = bs_base[blk];
#if defined(__ARM_FEATURE_DOTPROD)
        int8x16_t k0 = vld1q_s8(bk +   0), k1 = vld1q_s8(bk +  16);
        int8x16_t k2 = vld1q_s8(bk +  32), k3 = vld1q_s8(bk +  48);
        int8x16_t k4 = vld1q_s8(bk +  64), k5 = vld1q_s8(bk +  80);
        int8x16_t k6 = vld1q_s8(bk +  96), k7 = vld1q_s8(bk + 112);
        for (int a = 0; a < n_act; a++) {
            float sum_r = 0.0f;
            for (int h = 0; h < Q4_QSA_HQ; h++) {
                const int8_t *qh = c->qq[a][h];
                int32x4_t vd = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qh +  0), k0), vld1q_s8(qh +  16), k1);
                vd = vdotq_s32(vdotq_s32(vd, vld1q_s8(qh +  32), k2), vld1q_s8(qh +  48), k3);
                vd = vdotq_s32(vdotq_s32(vd, vld1q_s8(qh +  64), k4), vld1q_s8(qh +  80), k5);
                vd = vdotq_s32(vdotq_s32(vd, vld1q_s8(qh +  96), k6), vld1q_s8(qh + 112), k7);
                float rv = (float)vaddvq_s32(vd) * (c->qsc[a][h] * bs);
                if (rv > 0.0f) sum_r += rv;
            }
            sc_buf[(size_t)a * (size_t)n_max + (size_t)blk] = sum_r;
        }
#else
        for (int a = 0; a < n_act; a++) {
            float sum_r = 0.0f;
            for (int h = 0; h < Q4_QSA_HQ; h++) {
                float rv = (float)dot_i8_128(c->qq[a][h], bk) * (c->qsc[a][h] * bs);
                if (rv > 0.0f) sum_r += rv;
            }
            sc_buf[(size_t)a * (size_t)n_max + (size_t)blk] = sum_r;
        }
#endif
    }
}

static void qsa_small_pick_worker(int tid, int nt, void *vctx) {
    const qsa_small_sel_ctx_t *c = (const qsa_small_sel_ctx_t *)vctx;
    for (int a = tid; a < c->n_act; a += nt) {
        qsa_pick_topk_from_scores(c->sc_buf + (size_t)a * (size_t)c->n_max, c->n_comp[a],
                                  c->sel_blocks_all + (size_t)c->active_idx[a] * Q4_QSA_TOPK);
    }
}

static void qsa_batch_sel_run(cpu_pool_t *pool, const qsa_batch_sel_ctx_t *c) {
    static int s_qsa_par = -1;
    if (s_qsa_par < 0) {
        const char *ev = getenv("Q4_QSA_PAR");
        s_qsa_par = (ev && atoi(ev) == 0) ? 0 : 1;
    }
    if (!s_qsa_par || c->B > 4 || !pool || pool->nt <= 1) {
        cpu_pool_run(pool, qsa_batch_sel_worker, (void *)c);
        return;
    }
    qsa_small_sel_ctx_t sctx;
    sctx.bk_base = c->st->qsa_bk_q[c->fi];
    sctx.bs_base = c->st->qsa_bk_s[c->fi];
    sctx.n_act = 0;
    sctx.n_max = 0;
    sctx.sel_blocks_all = c->sel_blocks_all;

    for (int b = 0; b < c->B; b++) {
        int pos = c->base_pos + b;
        int nc = (pos + 1) / Q4_QSA_BLOCK;
        if (nc <= Q4_QSA_TOPK) continue;
        float q_idx[Q4_QSA_HQ * Q4_QSA_HD];
        const float *q_raw = c->qsa_qk_all + (size_t)b * (Q4_QSA_HQ + 1) * Q4_QSA_HD;
        if (c->pos3d) {
            qsa_prepare_query_3d(q_raw, c->lw->qsa_q_norm,
                                 c->pos3d[b][0], c->pos3d[b][1], c->pos3d[b][2],
                                 c->st->rope_inv_freq, q_idx);
        } else {
            int rp = pos + c->st->rope_delta;
            qsa_prepare_query(q_raw, c->lw->qsa_q_norm, rp, c->st->rope_inv_freq, q_idx);
        }
        int a = sctx.n_act;
        for (int h = 0; h < Q4_QSA_HQ; h++) {
            quantize_vec128_i8(q_idx + h * Q4_QSA_HD, sctx.qq[a][h], &sctx.qsc[a][h]);
        }
        sctx.n_comp[a] = nc;
        sctx.active_idx[a] = b;
        if (nc > sctx.n_max) sctx.n_max = nc;
        sctx.n_act++;
    }
    if (sctx.n_act == 0) return;

    /* Long context (>=16K..512K): exact Cauchy-Schwarz super-block pruning! */
    if (sctx.n_max >= 4096 && q4_qsa_cs_enabled() && c->st->qsa_sb_q[c->fi] &&
        (sctx.n_max >> Q4_QSA_SB_SHIFT) <= c->st->qsa_sb_cap) {
        for (int a = 0; a < sctx.n_act; a++) {
            qsa_select_topk_blocks_cs(c->st, c->fi, sctx.qq[a], sctx.qsc[a],
                                      sctx.n_comp[a],
                                      c->sel_blocks_all + (size_t)sctx.active_idx[a] * Q4_QSA_TOPK,
                                      pool);
        }
        return;
    }

    float sc_stack[4 * 2048];
    sctx.sc_buf = (sctx.n_max <= 2048) ? sc_stack : (float *)malloc((size_t)sctx.n_act * (size_t)sctx.n_max * sizeof(float));
    if (sctx.n_max >= 64) cpu_pool_run(pool, qsa_small_score_worker, &sctx);
    else                  qsa_small_score_worker(0, 1, &sctx);

    if (sctx.n_act > 1) cpu_pool_run(pool, qsa_small_pick_worker, &sctx);
    else                qsa_small_pick_worker(0, 1, &sctx);

    if (sctx.sc_buf != sc_stack) free(sctx.sc_buf);
}

typedef struct {
    q4_state_t *st;
    int fi, base_pos, B;
    const float *q_all, *gate_all;
    const int32_t *sel_blocks_all; /* NULL if dense, else [B][Q4_QSA_TOPK] */
    float *o_in_all;
} fa_batch_ctx_t;

/* F3-1: Vectorized 8-head online softmax pair update using fast_expq_f32 (0 libm expf() calls!)
 * Fuses (t0, t1) into exact combined (r_tot = r0*r1, w0 = p0*r1, w1 = p1) so acc[256] is touched ONCE per 2 keys! */
static inline int fa_g64_update_8heads_pair_vexp(const float sc0[8], const float sc1[8],
                                                 float *m_max, float *l_sum, float *thr,
                                                 float r_tot_out[8], float w0_out[8], float w1_out[8]) {
#if defined(__aarch64__)
    float32x4_t v0a = vld1q_f32(sc0 + 0), v0b = vld1q_f32(sc0 + 4);
    float32x4_t v1a = vld1q_f32(sc1 + 0), v1b = vld1q_f32(sc1 + 4);
    float32x4_t tha = vld1q_f32(thr + 0), thb = vld1q_f32(thr + 4);
    uint32x4_t a0a = vcgeq_f32(v0a, tha), a0b = vcgeq_f32(v0b, thb);
    uint32x4_t a1a = vcgeq_f32(v1a, tha), a1b = vcgeq_f32(v1b, thb);
    uint64x2_t any0 = vreinterpretq_u64_u32(vorrq_u32(a0a, a0b));
    uint64x2_t any1 = vreinterpretq_u64_u32(vorrq_u32(a1a, a1b));
    int has0 = ((vgetq_lane_u64(any0, 0) | vgetq_lane_u64(any0, 1)) != 0ULL);
    int has1 = ((vgetq_lane_u64(any1, 0) | vgetq_lane_u64(any1, 1)) != 0ULL);
    if (!has0 && !has1) return 0;

    float32x4_t vzero = vdupq_n_f32(0.0f), vone = vdupq_n_f32(1.0f), v18 = vdupq_n_f32(18.0f), vneg = vdupq_n_f32(-1e20f);
    float32x4_t m0a = vld1q_f32(m_max + 0), m0b = vld1q_f32(m_max + 4);
    float32x4_t l0a = vld1q_f32(l_sum + 0), l0b = vld1q_f32(l_sum + 4);

    /* Step t0 */
    float32x4_t r0a = vone, r0b = vone, p0a = vzero, p0b = vzero;
    if (has0) {
        uint32x4_t g0a = vandq_u32(vcgtq_f32(v0a, m0a), a0a);
        uint32x4_t g0b = vandq_u32(vcgtq_f32(v0b, m0b), a0b);
        float32x4_t nm0a = vbslq_f32(g0a, v0a, m0a);
        float32x4_t nm0b = vbslq_f32(g0b, v0b, m0b);
        r0a = vbslq_f32(g0a, vbslq_f32(vcgtq_f32(m0a, vneg), fast_expq_f32(vsubq_f32(m0a, nm0a)), vzero), vone);
        r0b = vbslq_f32(g0b, vbslq_f32(vcgtq_f32(m0b, vneg), fast_expq_f32(vsubq_f32(m0b, nm0b)), vzero), vone);
        p0a = vbslq_f32(a0a, vbslq_f32(g0a, vone, fast_expq_f32(vsubq_f32(v0a, nm0a))), vzero);
        p0b = vbslq_f32(a0b, vbslq_f32(g0b, vone, fast_expq_f32(vsubq_f32(v0b, nm0b))), vzero);
        l0a = vfmaq_f32(p0a, l0a, r0a);
        l0b = vfmaq_f32(p0b, l0b, r0b);
        m0a = nm0a; m0b = nm0b;
        tha = vmaxq_f32(tha, vsubq_f32(m0a, v18));
        thb = vmaxq_f32(thb, vsubq_f32(m0b, v18));
    }

    /* Step t1 (re-evaluate active against updated thr) */
    a1a = vcgeq_f32(v1a, tha);
    a1b = vcgeq_f32(v1b, thb);
    any1 = vreinterpretq_u64_u32(vorrq_u32(a1a, a1b));
    has1 = ((vgetq_lane_u64(any1, 0) | vgetq_lane_u64(any1, 1)) != 0ULL);

    float32x4_t r1a = vone, r1b = vone, p1a = vzero, p1b = vzero;
    if (has1) {
        uint32x4_t g1a = vandq_u32(vcgtq_f32(v1a, m0a), a1a);
        uint32x4_t g1b = vandq_u32(vcgtq_f32(v1b, m0b), a1b);
        float32x4_t nm1a = vbslq_f32(g1a, v1a, m0a);
        float32x4_t nm1b = vbslq_f32(g1b, v1b, m0b);
        r1a = vbslq_f32(g1a, vbslq_f32(vcgtq_f32(m0a, vneg), fast_expq_f32(vsubq_f32(m0a, nm1a)), vzero), vone);
        r1b = vbslq_f32(g1b, vbslq_f32(vcgtq_f32(m0b, vneg), fast_expq_f32(vsubq_f32(m0b, nm1b)), vzero), vone);
        p1a = vbslq_f32(a1a, vbslq_f32(g1a, vone, fast_expq_f32(vsubq_f32(v1a, nm1a))), vzero);
        p1b = vbslq_f32(a1b, vbslq_f32(g1b, vone, fast_expq_f32(vsubq_f32(v1b, nm1b))), vzero);
        l0a = vfmaq_f32(p1a, l0a, r1a);
        l0b = vfmaq_f32(p1b, l0b, r1b);
        m0a = nm1a; m0b = nm1b;
        tha = vmaxq_f32(tha, vsubq_f32(m0a, v18));
        thb = vmaxq_f32(thb, vsubq_f32(m0b, v18));
    }

    vst1q_f32(m_max + 0, m0a); vst1q_f32(m_max + 4, m0b);
    vst1q_f32(l_sum + 0, l0a); vst1q_f32(l_sum + 4, l0b);
    vst1q_f32(thr   + 0, tha); vst1q_f32(thr   + 4, thb);
    vst1q_f32(r_tot_out + 0, vmulq_f32(r0a, r1a)); vst1q_f32(r_tot_out + 4, vmulq_f32(r0b, r1b));
    vst1q_f32(w0_out    + 0, vmulq_f32(p0a, r1a)); vst1q_f32(w0_out    + 4, vmulq_f32(p0b, r1b));
    vst1q_f32(w1_out    + 0, p1a);                 vst1q_f32(w1_out    + 4, p1b);
    return (has0 ? 1 : 0) | (has1 ? 2 : 0);
#else
    (void)sc0; (void)sc1; (void)m_max; (void)l_sum; (void)thr; (void)r_tot_out; (void)w0_out; (void)w1_out;
    return 0;
#endif
}

/* F3-1: Vectorized 8-head online softmax update using fast_expq_f32 (0 libm expf() calls!) */
static inline int fa_g64_update_8heads_vexp(const float sc[8], float *m_max, float *l_sum, float *thr,
                                            float (*acc)[Q4_FA_HD], float pw_out[8]) {
#if defined(__aarch64__)
    float32x4_t vsc0 = vld1q_f32(sc + 0),    vsc1 = vld1q_f32(sc + 4);
    float32x4_t vth0 = vld1q_f32(thr + 0),   vth1 = vld1q_f32(thr + 4);
    uint32x4_t  act0 = vcgeq_f32(vsc0, vth0);
    uint32x4_t  act1 = vcgeq_f32(vsc1, vth1);
    uint64x2_t  anyv = vreinterpretq_u64_u32(vorrq_u32(act0, act1));
    if ((vgetq_lane_u64(anyv, 0) | vgetq_lane_u64(anyv, 1)) == 0ULL) {
        vst1q_f32(pw_out + 0, vdupq_n_f32(0.0f));
        vst1q_f32(pw_out + 4, vdupq_n_f32(0.0f));
        return 0;
    }

    float32x4_t vm0 = vld1q_f32(m_max + 0), vm1 = vld1q_f32(m_max + 4);
    float32x4_t vl0 = vld1q_f32(l_sum + 0), vl1 = vld1q_f32(l_sum + 4);
    uint32x4_t  gt0 = vcgtq_f32(vsc0, vm0), gt1 = vcgtq_f32(vsc1, vm1);
    float32x4_t nm0 = vmaxq_f32(vm0, vsc0), nm1 = vmaxq_f32(vm1, vsc1);
    /* Only update m_max for active lanes (already guaranteed since thr <= m_max - 18 when m_max > -1e20) */
    nm0 = vbslq_f32(act0, nm0, vm0);
    nm1 = vbslq_f32(act1, nm1, vm1);
    gt0 = vandq_u32(gt0, act0);
    gt1 = vandq_u32(gt1, act1);

    float32x4_t vzero = vdupq_n_f32(0.0f), vone = vdupq_n_f32(1.0f), v18 = vdupq_n_f32(18.0f);
    float32x4_t vneg  = vdupq_n_f32(-1e20f);
    float32x4_t rsc0 = vbslq_f32(gt0, vbslq_f32(vcgtq_f32(vm0, vneg), fast_expq_f32(vsubq_f32(vm0, nm0)), vzero), vone);
    float32x4_t rsc1 = vbslq_f32(gt1, vbslq_f32(vcgtq_f32(vm1, vneg), fast_expq_f32(vsubq_f32(vm1, nm1)), vzero), vone);
    float32x4_t pw0  = vbslq_f32(act0, vbslq_f32(gt0, vone, fast_expq_f32(vsubq_f32(vsc0, nm0))), vzero);
    float32x4_t pw1  = vbslq_f32(act1, vbslq_f32(gt1, vone, fast_expq_f32(vsubq_f32(vsc1, nm1))), vzero);

    vl0 = vfmaq_f32(pw0, vl0, rsc0);
    vl1 = vfmaq_f32(pw1, vl1, rsc1);
    vst1q_f32(m_max + 0, nm0);
    vst1q_f32(m_max + 4, nm1);
    vst1q_f32(l_sum + 0, vl0);
    vst1q_f32(l_sum + 4, vl1);
    vst1q_f32(thr + 0, vmaxq_f32(vth0, vsubq_f32(nm0, v18)));
    vst1q_f32(thr + 4, vmaxq_f32(vth1, vsubq_f32(nm1, v18)));
    vst1q_f32(pw_out + 0, pw0);
    vst1q_f32(pw_out + 4, pw1);

    uint64x2_t gtv = vreinterpretq_u64_u32(vorrq_u32(gt0, gt1));
    if ((vgetq_lane_u64(gtv, 0) | vgetq_lane_u64(gtv, 1)) != 0ULL) {
        float rsc_arr[8];
        uint32_t gt_arr[8];
        vst1q_f32(rsc_arr + 0, rsc0); vst1q_f32(rsc_arr + 4, rsc1);
        vst1q_u32(gt_arr + 0, gt0);   vst1q_u32(gt_arr + 4, gt1);
        for (int g = 0; g < 8; g++) {
            if (!gt_arr[g]) continue;
            float r = rsc_arr[g];
            if (r != 0.0f) {
                float *a = acc[g];
                float32x4_t vr = vdupq_n_f32(r);
                for (int d = 0; d < Q4_FA_HD; d += 8) {
                    vst1q_f32(a + d,     vmulq_f32(vld1q_f32(a + d),     vr));
                    vst1q_f32(a + d + 4, vmulq_f32(vld1q_f32(a + d + 4), vr));
                }
            } else {
                memset(acc[g], 0, Q4_FA_HD * sizeof(float));
            }
        }
    }
    return 1;
#else
    int any = 0;
    for (int g = 0; g < 8; g++) {
        float score = sc[g];
        if (score < thr[g]) { pw_out[g] = 0.0f; continue; }
        if (score > m_max[g]) {
            float rescale = (m_max[g] > -1e20f) ? expf(m_max[g] - score) : 0.0f;
            l_sum[g] = l_sum[g] * rescale + 1.0f;
            m_max[g] = score;
            if (score - 18.0f > thr[g]) thr[g] = score - 18.0f;
            pw_out[g] = 1.0f; any = 1;
            if (rescale != 0.0f) { for (int d = 0; d < Q4_FA_HD; d++) acc[g][d] *= rescale; }
            else memset(acc[g], 0, Q4_FA_HD * sizeof(float));
        } else {
            float p = expf(score - m_max[g]);
            l_sum[g] += p; pw_out[g] = p; any = 1;
        }
    }
    return any;
#endif
}

/* F3-1: Masked 4-Query x 8-Head Tiled Asymmetric g64 FlashAttention single-key step (supports arbitrary 4-bit mask!) */
static inline void fa_g64_accum_tok_tile_masked(uint8_t mask,
                                                const fa_qg64_t (*qq)[8],
                                                const kv_page_t *page, int kv, int t,
                                                float (*m_max)[8], float (*l_sum)[8], float (*thr)[8],
                                                float (*acc)[8][Q4_FA_HD], float *vf) {
    float pw[4][8];
    uint8_t act_mask = 0;

    const int8_t  *kr = page->k_rot[kv][t];
    const uint8_t *kn = page->k_nope[kv][t];
    const float ks0  = (float)page->k_rot_s[kv][t];
    const float kns0 = (float)page->k_nope_s[kv][t][0], knb0 = (float)page->k_nope_b[kv][t][0];
    const float kns1 = (float)page->k_nope_s[kv][t][1], knb1 = (float)page->k_nope_b[kv][t][1];
    const float kns2 = (float)page->k_nope_s[kv][t][2], knb2 = (float)page->k_nope_b[kv][t][2];

#if defined(__ARM_FEATURE_DOTPROD)
    uint8x16_t m0f = vdupq_n_u8(0x0f);
    int8x16_t kr0 = vld1q_s8(kr +  0), kr1 = vld1q_s8(kr + 16), kr2 = vld1q_s8(kr + 32), kr3 = vld1q_s8(kr + 48);
    uint8x16_t b00 = vld1q_u8(kn +  0), b01 = vld1q_u8(kn + 16);
    int8x16_t n00 = vreinterpretq_s8_u8(vandq_u8(b00, m0f)), n01 = vreinterpretq_s8_u8(vandq_u8(b01, m0f));
    int8x16_t n02 = vreinterpretq_s8_u8(vshrq_n_u8(b00, 4)), n03 = vreinterpretq_s8_u8(vshrq_n_u8(b01, 4));
    uint8x16_t b10 = vld1q_u8(kn + 32), b11 = vld1q_u8(kn + 48);
    int8x16_t n10 = vreinterpretq_s8_u8(vandq_u8(b10, m0f)), n11 = vreinterpretq_s8_u8(vandq_u8(b11, m0f));
    int8x16_t n12 = vreinterpretq_s8_u8(vshrq_n_u8(b10, 4)), n13 = vreinterpretq_s8_u8(vshrq_n_u8(b11, 4));
    uint8x16_t b20 = vld1q_u8(kn + 64), b21 = vld1q_u8(kn + 80);
    int8x16_t n20 = vreinterpretq_s8_u8(vandq_u8(b20, m0f)), n21 = vreinterpretq_s8_u8(vandq_u8(b21, m0f));
    int8x16_t n22 = vreinterpretq_s8_u8(vshrq_n_u8(b20, 4)), n23 = vreinterpretq_s8_u8(vshrq_n_u8(b21, 4));
#endif

    for (int qb = 0; qb < 4; qb++) {
        if (!((mask >> qb) & 1u)) continue;
        float sc[8];
        for (int g = 0; g < 8; g++) {
            const fa_qg64_t *q = &qq[qb][g];
#if defined(__ARM_FEATURE_DOTPROD)
            const int8_t *qp = q->q;
            int32x4_t vd0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qp +   0), kr0), vld1q_s8(qp +  16), kr1);
            vd0 = vdotq_s32(vdotq_s32(vd0, vld1q_s8(qp +  32), kr2), vld1q_s8(qp +  48), kr3);
            int32x4_t vd1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qp +  64), n00), vld1q_s8(qp +  80), n01);
            vd1 = vdotq_s32(vdotq_s32(vd1, vld1q_s8(qp +  96), n02), vld1q_s8(qp + 112), n03);
            int32x4_t vd2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qp + 128), n10), vld1q_s8(qp + 144), n11);
            vd2 = vdotq_s32(vdotq_s32(vd2, vld1q_s8(qp + 160), n12), vld1q_s8(qp + 176), n13);
            int32x4_t vd3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(qp + 192), n20), vld1q_s8(qp + 208), n21);
            vd3 = vdotq_s32(vdotq_s32(vd3, vld1q_s8(qp + 224), n22), vld1q_s8(qp + 240), n23);
            sc[g] = (float)vaddvq_s32(vd0) * (q->sc[0] * ks0)
                  + (float)vaddvq_s32(vd1) * (q->sc[1] * kns0) + q->sum[1] * knb0
                  + (float)vaddvq_s32(vd2) * (q->sc[2] * kns1) + q->sum[2] * knb1
                  + (float)vaddvq_s32(vd3) * (q->sc[3] * kns2) + q->sum[3] * knb2;
#else
            (void)kr; (void)kn; (void)ks0; (void)kns0; (void)knb0; (void)kns1; (void)knb1; (void)kns2; (void)knb2;
            sc[g] = fa_g64_dot_k_single(q, page, kv, t);
#endif
        }
        if (fa_g64_update_8heads_vexp(sc, m_max[qb], l_sum[qb], thr[qb], acc[qb], pw[qb])) {
            act_mask |= (uint8_t)(1u << qb);
        }
    }

    if (!act_mask) return;

    kv_dequant_v_asym_g64(page, kv, t, vf);
    for (int qb = 0; qb < 4; qb++) {
        if (!((act_mask >> qb) & 1u)) continue;
        for (int g = 0; g < 8; g++) {
            float p = pw[qb][g];
            if (p == 0.0f) continue;
            float *a = acc[qb][g];
#if defined(__aarch64__)
            float32x4_t vp4 = vdupq_n_f32(p);
            for (int d = 0; d < Q4_FA_HD; d += 8) {
                vst1q_f32(a + d,     vfmaq_f32(vld1q_f32(a + d),     vld1q_f32(vf + d),     vp4));
                vst1q_f32(a + d + 4, vfmaq_f32(vld1q_f32(a + d + 4), vld1q_f32(vf + d + 4), vp4));
            }
#else
            for (int d = 0; d < Q4_FA_HD; d++) a[d] += p * vf[d];
#endif
        }
    }
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
/* F3-1: ARMv8.2-I8MM vmmlaq_s32 2-head x 2-key paired Q/K dot + fast_expq_f32 softmax!
 * 32 vmmlaq_s32 instructions compute 4 full 256-dim Q*K dot products (0 horizontal reductions)! */
typedef struct {
    int8x16_t qp[4][32]; /* 4 head-pairs (0&1, 2&3, 4&5, 6&7) x 32 chunks of 2x8 int8 */
    float32x4_t qsc[4][4];  /* [hp][g] = {q0.sc[g], q0.sc[g], q1.sc[g], q1.sc[g]} */
    float32x4_t qsum[4][3]; /* [hp][ng] = {q0.sum[ng+1], q0.sum[ng+1], q1.sum[ng+1], q1.sum[ng+1]} */
} fa_qpair_t;

static inline void fa_g64_pack_q_pairs(const fa_qg64_t qq[8], fa_qpair_t *out) {
    for (int hp = 0; hp < 4; hp++) {
        const fa_qg64_t *q0 = &qq[hp * 2 + 0];
        const fa_qg64_t *q1 = &qq[hp * 2 + 1];
        for (int c = 0; c < 32; c++) {
            out->qp[hp][c] = vcombine_s8(vld1_s8(q0->q + c * 8), vld1_s8(q1->q + c * 8));
        }
        for (int g = 0; g < 4; g++) {
            out->qsc[hp][g] = vcombine_f32(vdup_n_f32(q0->sc[g]), vdup_n_f32(q1->sc[g]));
        }
        for (int ng = 0; ng < 3; ng++) {
            out->qsum[hp][ng] = vcombine_f32(vdup_n_f32(q0->sum[ng + 1]), vdup_n_f32(q1->sum[ng + 1]));
        }
    }
}

static inline void fa_g64_accum_pair_tile_i8mm(uint8_t mask,
                                               const fa_qpair_t *qpr,
                                               const kv_page_t *page, int kv, int t0, int t1,
                                               float (*m_max)[8], float (*l_sum)[8], float (*thr)[8],
                                               float (*acc)[8][Q4_FA_HD], float *vf) {
    /* Unpack & interleave K[t0], K[t1] ONCE into 32 int8x16_t vectors (512 B L1) for all active queries! */
    int8x16_t kp[32];
    const int8_t  *kr0 = page->k_rot[kv][t0],  *kr1 = page->k_rot[kv][t1];
    const uint8_t *kn0 = page->k_nope[kv][t0], *kn1 = page->k_nope[kv][t1];
    for (int i = 0; i < 4; i++) {
        int8x16_t a = vld1q_s8(kr0 + i * 16), b = vld1q_s8(kr1 + i * 16);
        kp[i * 2 + 0] = vcombine_s8(vget_low_s8(a),  vget_low_s8(b));
        kp[i * 2 + 1] = vcombine_s8(vget_high_s8(a), vget_high_s8(b));
    }
    uint8x16_t m0f = vdupq_n_u8(0x0f);
    for (int ng = 0; ng < 3; ng++) {
        int base = 8 + ng * 8;
        uint8x16_t a0 = vld1q_u8(kn0 + ng * 32 +  0), b0 = vld1q_u8(kn1 + ng * 32 +  0);
        uint8x16_t a1 = vld1q_u8(kn0 + ng * 32 + 16), b1 = vld1q_u8(kn1 + ng * 32 + 16);
        int8x16_t la0 = vreinterpretq_s8_u8(vandq_u8(a0, m0f)), lb0 = vreinterpretq_s8_u8(vandq_u8(b0, m0f));
        int8x16_t la1 = vreinterpretq_s8_u8(vandq_u8(a1, m0f)), lb1 = vreinterpretq_s8_u8(vandq_u8(b1, m0f));
        int8x16_t ha0 = vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), hb0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        int8x16_t ha1 = vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)), hb1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
        kp[base + 0] = vcombine_s8(vget_low_s8(la0),  vget_low_s8(lb0));
        kp[base + 1] = vcombine_s8(vget_high_s8(la0), vget_high_s8(lb0));
        kp[base + 2] = vcombine_s8(vget_low_s8(la1),  vget_low_s8(lb1));
        kp[base + 3] = vcombine_s8(vget_high_s8(la1), vget_high_s8(lb1));
        kp[base + 4] = vcombine_s8(vget_low_s8(ha0),  vget_low_s8(hb0));
        kp[base + 5] = vcombine_s8(vget_high_s8(ha0), vget_high_s8(hb0));
        kp[base + 6] = vcombine_s8(vget_low_s8(ha1),  vget_low_s8(hb1));
        kp[base + 7] = vcombine_s8(vget_high_s8(ha1), vget_high_s8(hb1));
    }

    float tmp2[2];
    tmp2[0] = (float)page->k_rot_s[kv][t0]; tmp2[1] = (float)page->k_rot_s[kv][t1];
    float32x2_t ks0_2 = vld1_f32(tmp2);
    float32x4_t ks0_22 = vcombine_f32(ks0_2, ks0_2);

    float32x4_t kns_22[3], knb_22[3];
    for (int ng = 0; ng < 3; ng++) {
        tmp2[0] = (float)page->k_nope_s[kv][t0][ng]; tmp2[1] = (float)page->k_nope_s[kv][t1][ng];
        float32x2_t vs = vld1_f32(tmp2); kns_22[ng] = vcombine_f32(vs, vs);
        tmp2[0] = (float)page->k_nope_b[kv][t0][ng]; tmp2[1] = (float)page->k_nope_b[kv][t1][ng];
        float32x2_t vb = vld1_f32(tmp2); knb_22[ng] = vcombine_f32(vb, vb);
    }

    float r_tot[4][8], w0[4][8], w1[4][8];
    uint8_t any_mask = 0;
    int need_v0 = 0, need_v1 = 0;

    for (int qb = 0; qb < 4; qb++) {
        if (!((mask >> qb) & 1u)) continue;
        const fa_qpair_t *qp_q = &qpr[qb];
        float sc0[8], sc1[8];
        for (int hp = 0; hp < 4; hp++) {
            const int8x16_t *qp = qp_q->qp[hp];
            int32x4_t d0 = vdupq_n_s32(0), d1 = vdupq_n_s32(0), d2 = vdupq_n_s32(0), d3 = vdupq_n_s32(0);
            for (int c = 0; c < 8; c++) {
                d0 = vmmlaq_s32(d0, qp[ 0 + c], kp[ 0 + c]);
                d1 = vmmlaq_s32(d1, qp[ 8 + c], kp[ 8 + c]);
                d2 = vmmlaq_s32(d2, qp[16 + c], kp[16 + c]);
                d3 = vmmlaq_s32(d3, qp[24 + c], kp[24 + c]);
            }
            float32x4_t s = vmulq_f32(vcvtq_f32_s32(d0), vmulq_f32(qp_q->qsc[hp][0], ks0_22));
            s = vfmaq_f32(s, vcvtq_f32_s32(d1), vmulq_f32(qp_q->qsc[hp][1], kns_22[0]));
            s = vfmaq_f32(s, qp_q->qsum[hp][0], knb_22[0]);
            s = vfmaq_f32(s, vcvtq_f32_s32(d2), vmulq_f32(qp_q->qsc[hp][2], kns_22[1]));
            s = vfmaq_f32(s, qp_q->qsum[hp][1], knb_22[1]);
            s = vfmaq_f32(s, vcvtq_f32_s32(d3), vmulq_f32(qp_q->qsc[hp][3], kns_22[2]));
            s = vfmaq_f32(s, qp_q->qsum[hp][2], knb_22[2]);
            /* s = [g0*t0, g0*t1, g1*t0, g1*t1] */
            sc0[hp * 2 + 0] = vgetq_lane_f32(s, 0);
            sc1[hp * 2 + 0] = vgetq_lane_f32(s, 1);
            sc0[hp * 2 + 1] = vgetq_lane_f32(s, 2);
            sc1[hp * 2 + 1] = vgetq_lane_f32(s, 3);
        }
        int flg = fa_g64_update_8heads_pair_vexp(sc0, sc1, m_max[qb], l_sum[qb], thr[qb], r_tot[qb], w0[qb], w1[qb]);
        if (flg) {
            any_mask |= (uint8_t)(1u << qb);
            if (flg & 1) need_v0 = 1;
            if (flg & 2) need_v1 = 1;
        }
    }

    if (!any_mask) return;

    float vf1[Q4_FA_HD] __attribute__((aligned(64)));
    if (need_v0) kv_dequant_v_asym_g64(page, kv, t0, vf);
    if (need_v1) kv_dequant_v_asym_g64(page, kv, t1, vf1);

    for (int qb = 0; qb < 4; qb++) {
        if (!((any_mask >> qb) & 1u)) continue;
        for (int g = 0; g < 8; g++) {
            float rt = r_tot[qb][g], p0 = w0[qb][g], p1 = w1[qb][g];
            if (p0 == 0.0f && p1 == 0.0f) continue;
            float *a = acc[qb][g];
            if (rt == 1.0f) {
                if (p0 != 0.0f && p1 != 0.0f) {
                    float32x4_t vp0 = vdupq_n_f32(p0), vp1 = vdupq_n_f32(p1);
                    for (int d = 0; d < Q4_FA_HD; d += 8) {
                        float32x4_t a0 = vfmaq_f32(vfmaq_f32(vld1q_f32(a + d),     vld1q_f32(vf + d),     vp0), vld1q_f32(vf1 + d),     vp1);
                        float32x4_t a1 = vfmaq_f32(vfmaq_f32(vld1q_f32(a + d + 4), vld1q_f32(vf + d + 4), vp0), vld1q_f32(vf1 + d + 4), vp1);
                        vst1q_f32(a + d, a0); vst1q_f32(a + d + 4, a1);
                    }
                } else {
                    const float *vs = (p0 != 0.0f) ? vf : vf1;
                    float32x4_t vp = vdupq_n_f32((p0 != 0.0f) ? p0 : p1);
                    for (int d = 0; d < Q4_FA_HD; d += 8) {
                        vst1q_f32(a + d,     vfmaq_f32(vld1q_f32(a + d),     vld1q_f32(vs + d),     vp));
                        vst1q_f32(a + d + 4, vfmaq_f32(vld1q_f32(a + d + 4), vld1q_f32(vs + d + 4), vp));
                    }
                }
            } else if (rt == 0.0f) {
                if (p0 != 0.0f && p1 != 0.0f) {
                    float32x4_t vp0 = vdupq_n_f32(p0), vp1 = vdupq_n_f32(p1);
                    for (int d = 0; d < Q4_FA_HD; d += 8) {
                        vst1q_f32(a + d,     vfmaq_f32(vmulq_f32(vld1q_f32(vf + d),     vp0), vld1q_f32(vf1 + d),     vp1));
                        vst1q_f32(a + d + 4, vfmaq_f32(vmulq_f32(vld1q_f32(vf + d + 4), vp0), vld1q_f32(vf1 + d + 4), vp1));
                    }
                } else {
                    const float *vs = (p0 != 0.0f) ? vf : vf1;
                    float32x4_t vp = vdupq_n_f32((p0 != 0.0f) ? p0 : p1);
                    for (int d = 0; d < Q4_FA_HD; d += 8) {
                        vst1q_f32(a + d,     vmulq_f32(vld1q_f32(vs + d),     vp));
                        vst1q_f32(a + d + 4, vmulq_f32(vld1q_f32(vs + d + 4), vp));
                    }
                }
            } else {
                float32x4_t vrt = vdupq_n_f32(rt);
                if (p0 != 0.0f && p1 != 0.0f) {
                    float32x4_t vp0 = vdupq_n_f32(p0), vp1 = vdupq_n_f32(p1);
                    for (int d = 0; d < Q4_FA_HD; d += 8) {
                        float32x4_t a0 = vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(a + d),     vrt), vld1q_f32(vf + d),     vp0), vld1q_f32(vf1 + d),     vp1);
                        float32x4_t a1 = vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(a + d + 4), vrt), vld1q_f32(vf + d + 4), vp0), vld1q_f32(vf1 + d + 4), vp1);
                        vst1q_f32(a + d, a0); vst1q_f32(a + d + 4, a1);
                    }
                } else {
                    const float *vs = (p0 != 0.0f) ? vf : vf1;
                    float32x4_t vp = vdupq_n_f32((p0 != 0.0f) ? p0 : p1);
                    for (int d = 0; d < Q4_FA_HD; d += 8) {
                        vst1q_f32(a + d,     vfmaq_f32(vmulq_f32(vld1q_f32(a + d),     vrt), vld1q_f32(vs + d),     vp));
                        vst1q_f32(a + d + 4, vfmaq_f32(vmulq_f32(vld1q_f32(a + d + 4), vrt), vld1q_f32(vs + d + 4), vp));
                    }
                }
            }
        }
    }
}
#endif

static void fa_batch_worker(int tid, int nt, void *vctx) {
    fa_batch_ctx_t *c = (fa_batch_ctx_t *)vctx;
    const float scale = 1.0f / sqrtf((float)Q4_FA_HD);
    kv_page_t *pg_scr = (c->st->kvswap_n_evicted > 0) ? (kv_page_t *)malloc(sizeof(kv_page_t)) : NULL;

    /* F3-1 Fast Path: 4-Query x 8-Head Tiled Prefill for BOTH Dense (<=2K) AND Sparse QSA (2K-128K)!
     * Uses 4-way sorted union-block merge (dedups ~75-85% shared QSA blocks -> ~3.2x fewer KV loads)
     * + ARMv8.2-I8MM vmmlaq_s32 (2x MAC rate) + vectorized fast_expq_f32 (0 libm expf() calls)! */
    static int s_fa_dec_mode = -1;
    if (s_fa_dec_mode < 0) {
        const char *ev = getenv("Q4_FA_DEC_MODE");
        s_fa_dec_mode = ev ? atoi(ev) : 1; /* 0=legacy g8, 1=balanced 12-job g4 for B=3 (bit-exact) */
    }
    if (c->B >= 4) {
        const int n_tiles = (c->B + 3) / 4;
        const int total = n_tiles * Q4_FA_HKV;
        for (int job = tid; job < total; job += nt) {
            int tile = job / Q4_FA_HKV;
            int kv   = job % Q4_FA_HKV;
            int b0   = tile * 4;
            int qb_cnt = c->B - b0;
            if (qb_cnt > 4) qb_cnt = 4;
            int h0 = kv * 8;

            int min_nc = (c->base_pos + b0 + 1) / Q4_QSA_BLOCK;
            int max_nc = (c->base_pos + b0 + qb_cnt) / Q4_QSA_BLOCK;
            int tile_all_dense  = (c->sel_blocks_all == NULL || max_nc <= Q4_QSA_TOPK);
            int tile_all_sparse = (c->sel_blocks_all != NULL && min_nc > Q4_QSA_TOPK);

            fa_qg64_t qq[4][8];
#if defined(__ARM_FEATURE_MATMUL_INT8)
            fa_qpair_t qpr[4];
#endif
            float acc[4][8][Q4_FA_HD] __attribute__((aligned(64)));
            float m_max[4][8], l_sum[4][8], thr[4][8];
            const kv_page_t *pg0 = q4_kv_get_page(c->st, c->fi, 0, pg_scr);

            for (int qb = 0; qb < qb_cnt; qb++) {
                int self_pos = c->base_pos + b0 + qb;
                const kv_page_t *pg_s = c->st->fa_pages[c->fi][self_pos / Q4_KV_PAGE_TOKENS];
                int off_s = self_pos % Q4_KV_PAGE_TOKENS;
                for (int g = 0; g < 8; g++) {
                    const float *qh = c->q_all + ((size_t)(b0 + qb) * Q4_FA_HQ + (h0 + g)) * Q4_FA_HD;
                    fa_quant_q_g64(qh, scale, &qq[qb][g]);
                    memset(acc[qb][g], 0, Q4_FA_HD * sizeof(float));
                    m_max[qb][g] = -1e30f;
                    l_sum[qb][g] = 0.0f;
                    float s0 = fa_g64_dot_k_single(&qq[qb][g], pg0, kv, 0);
                    float ss = fa_g64_dot_k_single(&qq[qb][g], pg_s, kv, off_s);
                    thr[qb][g] = ((s0 > ss) ? s0 : ss) - 18.0f;
                }
#if defined(__ARM_FEATURE_MATMUL_INT8)
                if (tile_all_dense || tile_all_sparse) fa_g64_pack_q_pairs(qq[qb], &qpr[qb]);
#endif
            }

            float vf[Q4_FA_HD] __attribute__((aligned(64)));
            if (tile_all_dense) {
                uint8_t full_mask = (uint8_t)((1u << qb_cnt) - 1u);
                int common_len = c->base_pos + b0;
                int n_cpages = (common_len + Q4_KV_PAGE_TOKENS - 1) / Q4_KV_PAGE_TOKENS;
                for (int pg = 0; pg < n_cpages; pg++) {
                    const kv_page_t *page = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                    int lim = (pg == n_cpages - 1) ? (common_len - pg * Q4_KV_PAGE_TOKENS) : Q4_KV_PAGE_TOKENS;
                    int t = 0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
                    for (; t + 1 < lim; t += 2) {
                        fa_g64_accum_pair_tile_i8mm(full_mask, qpr, page, kv, t, t + 1, m_max, l_sum, thr, acc, vf);
                    }
#endif
                    for (; t < lim; t++) {
                        fa_g64_accum_tok_tile_masked(full_mask, qq, page, kv, t, m_max, l_sum, thr, acc, vf);
                    }
                }
                for (int d = 0; d < qb_cnt; d++) {
                    int pos = c->base_pos + b0 + d;
                    const kv_page_t *page = q4_kv_get_page(c->st, c->fi, pos / Q4_KV_PAGE_TOKENS, pg_scr);
                    uint8_t dmask = (uint8_t)(((1u << qb_cnt) - 1u) & ~((1u << d) - 1u));
                    fa_g64_accum_tok_tile_masked(dmask, qq, page, kv, pos % Q4_KV_PAGE_TOKENS, m_max, l_sum, thr, acc, vf);
                }
            } else if (tile_all_sparse) {
                /* 4-way sorted union merge of sel_blocks[b0 .. b0+qb_cnt-1] (O(512), ~2 us!) */
                const int32_t *sels[4];
                int idx[4] = {0, 0, 0, 0};
                for (int qb = 0; qb < qb_cnt; qb++) sels[qb] = c->sel_blocks_all + (size_t)(b0 + qb) * Q4_QSA_TOPK;

                int32_t u_blk[4 * Q4_QSA_TOPK];
                uint8_t u_msk[4 * Q4_QSA_TOPK];
                int n_union = 0;
                for (;;) {
                    int32_t mn = INT32_MAX;
                    for (int qb = 0; qb < qb_cnt; qb++) {
                        if (idx[qb] < Q4_QSA_TOPK && sels[qb][idx[qb]] < mn) mn = sels[qb][idx[qb]];
                    }
                    if (mn == INT32_MAX) break;
                    uint8_t msk = 0;
                    for (int qb = 0; qb < qb_cnt; qb++) {
                        if (idx[qb] < Q4_QSA_TOPK && sels[qb][idx[qb]] == mn) {
                            msk |= (uint8_t)(1u << qb);
                            idx[qb]++;
                        }
                    }
                    u_blk[n_union] = mn;
                    u_msk[n_union] = msk;
                    n_union++;
                }

                int cached_pg = -1;
                const kv_page_t *page = NULL;
                for (int ui = 0; ui < n_union; ui++) {
                    int tok0 = u_blk[ui] * Q4_QSA_BLOCK;
                    int pg   = tok0 / Q4_KV_PAGE_TOKENS;
                    int off0 = tok0 % Q4_KV_PAGE_TOKENS;
                    if (pg != cached_pg) {
                        page = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                        cached_pg = pg;
                    }
                    uint8_t msk = u_msk[ui];
#if defined(__ARM_FEATURE_MATMUL_INT8)
                    fa_g64_accum_pair_tile_i8mm(msk, qpr, page, kv, off0 + 0, off0 + 1, m_max, l_sum, thr, acc, vf);
                    fa_g64_accum_pair_tile_i8mm(msk, qpr, page, kv, off0 + 2, off0 + 3, m_max, l_sum, thr, acc, vf);
#else
                    for (int t = off0; t < off0 + Q4_QSA_BLOCK; t++) {
                        fa_g64_accum_tok_tile_masked(msk, qq, page, kv, t, m_max, l_sum, thr, acc, vf);
                    }
#endif
                }
                /* Handle 0..3 trailing incomplete-block tokens per query qb */
                int t_min = ((c->base_pos + b0 + 1) / Q4_QSA_BLOCK) * Q4_QSA_BLOCK;
                int t_end = c->base_pos + b0 + qb_cnt;
                for (int pos = t_min; pos < t_end; pos++) {
                    uint8_t tmask = 0;
                    for (int qb = 0; qb < qb_cnt; qb++) {
                        int sl = c->base_pos + b0 + qb + 1;
                        int ts = (sl / Q4_QSA_BLOCK) * Q4_QSA_BLOCK;
                        if (pos >= ts && pos < sl) tmask |= (uint8_t)(1u << qb);
                    }
                    if (!tmask) continue;
                    const kv_page_t *tpage = q4_kv_get_page(c->st, c->fi, pos / Q4_KV_PAGE_TOKENS, pg_scr);
                    fa_g64_accum_tok_tile_masked(tmask, qq, tpage, kv, pos % Q4_KV_PAGE_TOKENS, m_max, l_sum, thr, acc, vf);
                }
            } else {
                /* Rare single boundary tile straddling seq == 2051: exact per-token loop */
                for (int qb = 0; qb < qb_cnt; qb++) {
                    int b = b0 + qb;
                    int seq_len = c->base_pos + b + 1;
                    int n_complete = seq_len / Q4_QSA_BLOCK;
                    uint8_t m1 = (uint8_t)(1u << qb);
                    if (n_complete <= Q4_QSA_TOPK) {
                        int n_pages = (seq_len + Q4_KV_PAGE_TOKENS - 1) / Q4_KV_PAGE_TOKENS;
                        for (int pg = 0; pg < n_pages; pg++) {
                            const kv_page_t *page = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                            int lim = (pg == n_pages - 1) ? (seq_len - pg * Q4_KV_PAGE_TOKENS) : Q4_KV_PAGE_TOKENS;
                            for (int t = 0; t < lim; t++) {
                                fa_g64_accum_tok_tile_masked(m1, qq, page, kv, t, m_max, l_sum, thr, acc, vf);
                            }
                        }
                    } else {
                        const int32_t *sel = c->sel_blocks_all + (size_t)b * Q4_QSA_TOPK;
                        for (int bi = 0; bi < Q4_QSA_TOPK; bi++) {
                            int tok0 = sel[bi] * Q4_QSA_BLOCK;
                            const kv_page_t *page = q4_kv_get_page(c->st, c->fi, tok0 / Q4_KV_PAGE_TOKENS, pg_scr);
                            int off0 = tok0 % Q4_KV_PAGE_TOKENS;
                            for (int t = off0; t < off0 + Q4_QSA_BLOCK; t++) {
                                fa_g64_accum_tok_tile_masked(m1, qq, page, kv, t, m_max, l_sum, thr, acc, vf);
                            }
                        }
                        int ts = n_complete * Q4_QSA_BLOCK;
                        if (ts < seq_len) {
                            const kv_page_t *page = q4_kv_get_page(c->st, c->fi, ts / Q4_KV_PAGE_TOKENS, pg_scr);
                            int off0 = ts % Q4_KV_PAGE_TOKENS;
                            for (int t = off0; t < off0 + (seq_len - ts); t++) {
                                fa_g64_accum_tok_tile_masked(m1, qq, page, kv, t, m_max, l_sum, thr, acc, vf);
                            }
                        }
                    }
                }
            }

            for (int qb = 0; qb < qb_cnt; qb++) {
                for (int g = 0; g < 8; g++) {
                    int h = h0 + g;
                    float inv_l = (l_sum[qb][g] > 0.0f) ? (1.0f / l_sum[qb][g]) : 0.0f;
                    float *oh = c->o_in_all + ((size_t)(b0 + qb) * Q4_FA_HQ + h) * Q4_FA_HD;
                    const float *gh = c->gate_all + ((size_t)(b0 + qb) * Q4_FA_HQ + h) * Q4_FA_HD;
#if defined(__aarch64__)
                    float32x4_t vil = vdupq_n_f32(inv_l);
                    for (int d = 0; d < Q4_FA_HD; d += 4) {
                        vst1q_f32(oh + d, vmulq_f32(vmulq_f32(vld1q_f32(acc[qb][g] + d), vil), fast_sigmoidq_f32(vld1q_f32(gh + d))));
                    }
#else
                    for (int d = 0; d < Q4_FA_HD; d++) oh[d] = (acc[qb][g][d] * inv_l) * sigmoid_f(gh[d]);
#endif
                }
            }
        }
        free(pg_scr);
        return;
    }

    const int g_size = (c->B == 1) ? 2 : ((c->B == 2) ? 4 : ((s_fa_dec_mode >= 1 && c->B == 3) ? 4 : 8));
    const int g_per_kv = 8 / g_size;
    const int total = c->B * Q4_FA_HKV * g_per_kv;

    for (int job = tid; job < total; job += nt) {
        int b   = job / (Q4_FA_HKV * g_per_kv);
        int rem = job % (Q4_FA_HKV * g_per_kv);
        int kv  = rem / g_per_kv;
        int h0  = kv * 8 + (rem % g_per_kv) * g_size;
        int seq_len = c->base_pos + b + 1;
        int n_complete = seq_len / Q4_QSA_BLOCK;
        int use_sparse = (c->sel_blocks_all != NULL && n_complete > Q4_QSA_TOPK);

        fa_qg64_t qq[8];
        float  acc_buf[8][Q4_FA_HD] __attribute__((aligned(64)));
        float *acc[8];
        float  m_max[8], l_sum[8], thr[8];
        const kv_page_t *pg0  = q4_kv_get_page(c->st, c->fi, 0, pg_scr);
        int self_pos = seq_len - 1;
        const kv_page_t *pg_s = c->st->fa_pages[c->fi][self_pos / Q4_KV_PAGE_TOKENS];
        int off_s = self_pos % Q4_KV_PAGE_TOKENS;

        for (int g = 0; g < g_size; g++) {
            const float *qh = c->q_all + ((size_t)b * Q4_FA_HQ + (h0 + g)) * Q4_FA_HD;
            fa_quant_q_g64(qh, scale, &qq[g]);
            acc[g] = acc_buf[g];
            memset(acc[g], 0, Q4_FA_HD * sizeof(float));
            m_max[g] = -1e30f;
            l_sum[g] = 0.0f;
            float s0 = fa_g64_dot_k_single(&qq[g], pg0, kv, 0);
            float ss = fa_g64_dot_k_single(&qq[g], pg_s, kv, off_s);
            thr[g] = ((s0 > ss) ? s0 : ss) - 18.0f;
        }

        float vf[Q4_FA_HD] __attribute__((aligned(64)));
        if (!use_sparse) {
            int n_pages = (seq_len + Q4_KV_PAGE_TOKENS - 1) / Q4_KV_PAGE_TOKENS;
            for (int pg = 0; pg < n_pages; pg++) {
                const kv_page_t *page = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                int lim = (pg == n_pages - 1) ? (seq_len - pg * Q4_KV_PAGE_TOKENS) : Q4_KV_PAGE_TOKENS;
                for (int t = 0; t < lim; t++) {
                    fa_g64_accum_tok_ptrs(g_size, qq, page, kv, t, m_max, l_sum, thr, acc, vf);
                }
            }
        } else {
            const int32_t *sel = c->sel_blocks_all + (size_t)b * Q4_QSA_TOPK;
            int cached_pg = -1;
            const kv_page_t *page = NULL;
            for (int bi = 0; bi < Q4_QSA_TOPK; bi++) {
                int tok0 = sel[bi] * Q4_QSA_BLOCK;
                int pg   = tok0 / Q4_KV_PAGE_TOKENS;
                int off0 = tok0 % Q4_KV_PAGE_TOKENS;
                if (pg != cached_pg) {
                    page = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                    cached_pg = pg;
                }
                for (int t = off0; t < off0 + Q4_QSA_BLOCK; t++) {
                    fa_g64_accum_tok_ptrs(g_size, qq, page, kv, t, m_max, l_sum, thr, acc, vf);
                }
            }
            int tail_start = n_complete * Q4_QSA_BLOCK;
            if (tail_start < seq_len) {
                int pg   = tail_start / Q4_KV_PAGE_TOKENS;
                int off0 = tail_start % Q4_KV_PAGE_TOKENS;
                int lim  = off0 + (seq_len - tail_start);
                const kv_page_t *tpage = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                for (int t = off0; t < lim; t++) {
                    fa_g64_accum_tok_ptrs(g_size, qq, tpage, kv, t, m_max, l_sum, thr, acc, vf);
                }
            }
        }

        for (int g = 0; g < g_size; g++) {
            int h = h0 + g;
            float inv_l = (l_sum[g] > 0.0f) ? (1.0f / l_sum[g]) : 0.0f;
            float *oh = c->o_in_all + ((size_t)b * Q4_FA_HQ + h) * Q4_FA_HD;
            const float *gh = c->gate_all + ((size_t)b * Q4_FA_HQ + h) * Q4_FA_HD;
#if defined(__aarch64__)
            float32x4_t vil = vdupq_n_f32(inv_l);
            for (int d = 0; d < Q4_FA_HD; d += 4) {
                vst1q_f32(oh + d, vmulq_f32(vmulq_f32(vld1q_f32(acc[g] + d), vil), fast_sigmoidq_f32(vld1q_f32(gh + d))));
            }
#else
            for (int d = 0; d < Q4_FA_HD; d++) oh[d] = (acc[g][d] * inv_l) * sigmoid_f(gh[d]);
#endif
        }
    }
    free(pg_scr);
}

typedef struct {
    q4_state_t *st;
    const layer_weights_t *lw;
    int fi, base_pos, B;
    const int (*pos3d)[3];
    const float *qg_all, *k_all, *v_all;
    float *q_all, *gate_all;
} fa_prep_ctx_t;

static void fa_prep_worker(int tid, int nt, void *vctx) {
    fa_prep_ctx_t *c = (fa_prep_ctx_t *)vctx;
    int b0 = (c->B * tid) / nt;
    int b1 = (c->B * (tid + 1)) / nt;
    float k_tmp[Q4_FA_HD];
    for (int b = b0; b < b1; b++) {
        int pos = c->base_pos + b;
        int pt = c->pos3d ? c->pos3d[b][0] : (pos + c->st->rope_delta);
        int ph = c->pos3d ? c->pos3d[b][1] : pt;
        int pw = c->pos3d ? c->pos3d[b][2] : pt;
        const float *qgb = c->qg_all + (size_t)b * Q4_FA_HQ * Q4_FA_HD * 2;
        for (int h = 0; h < Q4_FA_HQ; h++) {
            const float *src = qgb + h * 512;
            float *qd = c->q_all + ((size_t)b * Q4_FA_HQ + h) * Q4_FA_HD;
            rmsnorm_0centered(src, c->lw->fa_q_norm, Q4_FA_HD, Q4_FA_HD, qd);
            apply_partial_rope_3d(qd, pt, ph, pw, c->st->rope_inv_freq);
            memcpy(c->gate_all + ((size_t)b * Q4_FA_HQ + h) * Q4_FA_HD, src + Q4_FA_HD, Q4_FA_HD * sizeof(float));
        }
        kv_page_t *page = c->st->fa_pages[c->fi][pos / Q4_KV_PAGE_TOKENS];
        int off = pos % Q4_KV_PAGE_TOKENS;
        const float *kb = c->k_all + (size_t)b * Q4_FA_HKV * Q4_FA_HD;
        const float *vb = c->v_all + (size_t)b * Q4_FA_HKV * Q4_FA_HD;
        for (int kv = 0; kv < Q4_FA_HKV; kv++) {
            rmsnorm_0centered(kb + kv * Q4_FA_HD, c->lw->fa_k_norm, Q4_FA_HD, Q4_FA_HD, k_tmp);
            apply_partial_rope_3d(k_tmp, pt, ph, pw, c->st->rope_inv_freq);
            kv_store_k_asym_g64(page, kv, off, k_tmp);
            kv_store_v_asym_g64(page, kv, off, vb + kv * Q4_FA_HD);
        }
    }
}

static void run_full_attn_batch_ex2(q4_model_t *m, int l, const float *x_all, int B, int base_pos,
                                    const int (*pos3d)[3], float *out_all, q4_mtp_snaps_t *sn,
                                    int skip_out_proj) {
    const layer_weights_t *lw = &m->layers[l];
    const int has_qsa = (lw->qsa_q_norm != NULL && lw->qsa_k_norm != NULL && lw->qsa_qk.w != NULL);
    f2a_dec_scr_t *ds = (B <= 4) ? ensure_dec_scratch() : NULL;
    float *qg_all     = ds ? ds->qg     : (float *)malloc((size_t)B * Q4_FA_HQ * Q4_FA_HD * 2 * sizeof(float));
    float *k_all      = ds ? ds->k      : (float *)malloc((size_t)B * Q4_FA_HKV * Q4_FA_HD * sizeof(float));
    float *v_all      = ds ? ds->v      : (float *)malloc((size_t)B * Q4_FA_HKV * Q4_FA_HD * sizeof(float));
    float *qsa_qk_all = has_qsa ? (ds ? ds->qsa_qk : (float *)malloc((size_t)B * (Q4_QSA_HQ + 1) * Q4_QSA_HD * sizeof(float))) : NULL;
    xq_cpu_t *xqs     = ds ? ds->xqs    : (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));

    double tf0 = now_s();
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B >= 2 && B <= 4 && lw->fa_q.w_va && lw->fa_q.bits == 4) {
        static int s_faq_pct = -1;
        if (s_faq_pct < 0) {
            const char *ev = getenv("Q4_FAQ_NPU_PCT");
            s_faq_pct = ev ? atoi(ev) : 75;
        }
        const int fq_dim = Q4_FA_HQ * Q4_FA_HD * 2;
        int npu_r = q4_row_split_count(fq_dim, s_faq_pct);
        if (npu_r <= 0) {
            quantize_x_batch(x_all, B, Q4_D, 64, xqs);
            qmat_gemm_cpu_preq(&m->pool, &lw->fa_q, x_all, xqs, B, qg_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B, k_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B, v_all);
            if (has_qsa) qmat_gemm_cpu_preq(&m->pool, &lw->qsa_qk, x_all, xqs, B, qsa_qk_all);
        } else if (npu_r >= fq_dim) {
            npu_submit_q4_gemm1(&m->npu, &lw->fa_q, x_all, B);
            quantize_x_batch(x_all, B, Q4_D, 64, xqs);
            qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B, k_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B, v_all);
            if (has_qsa) qmat_gemm_cpu_preq(&m->pool, &lw->qsa_qk, x_all, xqs, B, qsa_qk_all);
            npu_finish_q4_gemm1(&m->npu, fq_dim, B, qg_all);
        } else {
            npu_submit_q4_gemm1_rows(&m->npu, &lw->fa_q, x_all, B, 0, npu_r);
            quantize_x_batch(x_all, B, Q4_D, 64, xqs);
            qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B, k_all);
            qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B, v_all);
            if (has_qsa) qmat_gemm_cpu_preq(&m->pool, &lw->qsa_qk, x_all, xqs, B, qsa_qk_all);
            qmat_gemm_cpu_rows_preq(&m->pool, &lw->fa_q, x_all, xqs, B, qg_all, npu_r, fq_dim);
            npu_finish_q4_gemm1_rows(&m->npu, fq_dim, B, 0, npu_r, qg_all);
        }
    } else if (B > 4 && npu_q4_gemm_large_supported(m, &lw->fa_q)) {
        /* F4-2 + F5-lite Auto-Adaptive Wave 1: NPU fa_q[0..cb1-1] || CPU quantize + fa_k/v/qsa(B) + adaptive fa_q(cpu_q1)! */
        int cb1 = (B > Q4_GEMM_L_MAX_B) ? Q4_GEMM_L_MAX_B : B;
        int max_c1 = (B > cb1) ? (B - cb1) : 0;
        if (max_c1 > 48) max_c1 = 48;
        int cpu_q1 = (max_c1 > 0) ? (int)(g_adapt_faq_c1.pct + 0.5f) : 0;
        if (cpu_q1 > max_c1) cpu_q1 = max_c1;
        if (cpu_q1 < 0) cpu_q1 = 0;
        npu_submit_q4_gemm_large1(&m->npu, &lw->fa_q, x_all, cb1);
        double tc0 = now_s();
        quantize_x_batch_par(&m->pool, x_all, B, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B, k_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B, v_all);
        if (has_qsa) qmat_gemm_cpu_preq(&m->pool, &lw->qsa_qk, x_all, xqs, B, qsa_qk_all);
        if (cpu_q1 > 0) {
            qmat_gemm_cpu_preq(&m->pool, &lw->fa_q, x_all + (size_t)cb1 * Q4_D, xqs + cb1, cpu_q1,
                               qg_all + (size_t)cb1 * Q4_FA_HQ * Q4_FA_HD * 2);
        }
        double cpu_s = now_s() - tc0, wait_s = 0.0, dsp_s = 0.0;
        npu_finish_q4_gemm_large1_ex(&m->npu, Q4_D, Q4_FA_HQ * Q4_FA_HD * 2, cb1, qg_all, &wait_s, &dsp_s);
        if (max_c1 >= 32) {
            /* Inverse direction: high wait_s -> give CPU more (cpu_q1 UP); CPU slow -> give CPU less (cpu_q1 DOWN) */
            double thr_hi = (dsp_s > 0.0005) ? (dsp_s * 0.08) : 0.00010;
            double thr_lo = (dsp_s > 0.0005) ? (dsp_s * 0.02) : 0.00003;
            if (wait_s > thr_hi) {
                if (cpu_q1 < max_c1) g_adapt_faq_c1.pct += g_adapt_faq_c1.step;
            } else if (wait_s < thr_lo && cpu_s > dsp_s * 1.05) {
                if (cpu_q1 > 0) g_adapt_faq_c1.pct -= g_adapt_faq_c1.step;
            }
            if (g_adapt_faq_c1.pct < g_adapt_faq_c1.lo) g_adapt_faq_c1.pct = g_adapt_faq_c1.lo;
            if (g_adapt_faq_c1.pct > g_adapt_faq_c1.hi) g_adapt_faq_c1.pct = g_adapt_faq_c1.hi;
        }
        int rem_start = cb1 + cpu_q1;
        if (rem_start < B) {
            qmat_gemm_dual_large(m, &lw->fa_q, x_all + (size_t)rem_start * Q4_D, xqs + rem_start, B - rem_start,
                                 qg_all + (size_t)rem_start * Q4_FA_HQ * Q4_FA_HD * 2);
        }
    } else
#endif
    {
        quantize_x_batch_par(&m->pool, x_all, B, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_q, x_all, xqs, B, qg_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B, k_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B, v_all);
        if (has_qsa) qmat_gemm_cpu_preq(&m->pool, &lw->qsa_qk, x_all, xqs, B, qsa_qk_all);
    }
    double tf1 = now_s();
    m->p_fa_proj_s += tf1 - tf0;
    if (!ds) free(xqs);

    float *q_all    = ds ? ds->q    : (float *)malloc((size_t)B * Q4_FA_HQ * Q4_FA_HD * sizeof(float));
    float *gate_all = ds ? ds->gate : (float *)malloc((size_t)B * Q4_FA_HQ * Q4_FA_HD * sizeof(float));
    int fi = lw->fa_idx;
    if (B >= 16) {
        int pg_first = base_pos / Q4_KV_PAGE_TOKENS;
        int pg_last  = (base_pos + B - 1) / Q4_KV_PAGE_TOKENS;
        for (int pg = pg_first; pg <= pg_last; pg++) (void)q4_kv_ensure_page(&m->state, fi, pg);
        fa_prep_ctx_t pc = { &m->state, lw, fi, base_pos, B, pos3d, qg_all, k_all, v_all, q_all, gate_all };
        cpu_pool_run(&m->pool, fa_prep_worker, &pc);
        if (has_qsa) {
            for (int b = 0; b < B; b++) {
                int pos = base_pos + b;
                int pt = pos3d ? pos3d[b][0] : (pos + m->state.rope_delta);
                int ph = pos3d ? pos3d[b][1] : pt;
                int pw = pos3d ? pos3d[b][2] : pt;
                qsa_push_key_3d(&m->state, lw, fi, pos, pt, ph, pw,
                                qsa_qk_all + (size_t)b * (Q4_QSA_HQ + 1) * Q4_QSA_HD + Q4_QSA_HQ * Q4_QSA_HD);
                if (sn && b < sn->n_snaps) {
                    memcpy(sn->qsa_pending_k[b][fi], m->state.qsa_pending_k[fi], sizeof(m->state.qsa_pending_k[fi]));
                    memcpy(sn->qsa_blk_pos3d[b][fi], m->state.qsa_blk_pos3d[fi], sizeof(m->state.qsa_blk_pos3d[fi]));
                }
            }
        }
    } else {
        float k_tmp[Q4_FA_HD];
        for (int b = 0; b < B; b++) {
            int pos = base_pos + b;
            int pt = pos3d ? pos3d[b][0] : (pos + m->state.rope_delta);
            int ph = pos3d ? pos3d[b][1] : pt;
            int pw = pos3d ? pos3d[b][2] : pt;
            const float *qgb = qg_all + (size_t)b * Q4_FA_HQ * Q4_FA_HD * 2;
            for (int h = 0; h < Q4_FA_HQ; h++) {
                const float *src = qgb + h * 512;
                float *qd = q_all + ((size_t)b * Q4_FA_HQ + h) * Q4_FA_HD;
                rmsnorm_0centered(src, lw->fa_q_norm, Q4_FA_HD, Q4_FA_HD, qd);
                apply_partial_rope_3d(qd, pt, ph, pw, m->state.rope_inv_freq);
                memcpy(gate_all + ((size_t)b * Q4_FA_HQ + h) * Q4_FA_HD, src + Q4_FA_HD, Q4_FA_HD * sizeof(float));
            }
            kv_page_t *page = q4_kv_ensure_page(&m->state, fi, pos / Q4_KV_PAGE_TOKENS);
            int off = pos % Q4_KV_PAGE_TOKENS;
            const float *kb = k_all + (size_t)b * Q4_FA_HKV * Q4_FA_HD;
            const float *vb = v_all + (size_t)b * Q4_FA_HKV * Q4_FA_HD;
            for (int kv = 0; kv < Q4_FA_HKV; kv++) {
                rmsnorm_0centered(kb + kv * Q4_FA_HD, lw->fa_k_norm, Q4_FA_HD, Q4_FA_HD, k_tmp);
                apply_partial_rope_3d(k_tmp, pt, ph, pw, m->state.rope_inv_freq);
                kv_store_k_asym_g64(page, kv, off, k_tmp);
                kv_store_v_asym_g64(page, kv, off, vb + kv * Q4_FA_HD);
            }
            if (has_qsa) {
                qsa_push_key_3d(&m->state, lw, fi, pos, pt, ph, pw,
                                qsa_qk_all + (size_t)b * (Q4_QSA_HQ + 1) * Q4_QSA_HD + Q4_QSA_HQ * Q4_QSA_HD);
                if (sn && b < sn->n_snaps) {
                    memcpy(sn->qsa_pending_k[b][fi], m->state.qsa_pending_k[fi], sizeof(m->state.qsa_pending_k[fi]));
                    memcpy(sn->qsa_blk_pos3d[b][fi], m->state.qsa_blk_pos3d[fi], sizeof(m->state.qsa_blk_pos3d[fi]));
                }
            }
        }
    }

    int32_t *sel_blocks_all = NULL;
    if (has_qsa && ((base_pos + B) / Q4_QSA_BLOCK) > Q4_QSA_TOPK) {
        sel_blocks_all = (int32_t *)malloc((size_t)B * Q4_QSA_TOPK * sizeof(int32_t));
        qsa_batch_sel_ctx_t sc = { &m->state, lw, fi, base_pos, B, pos3d, qsa_qk_all, sel_blocks_all };
        qsa_batch_sel_run(&m->pool, &sc);
        if (m->state.mflash.enabled) {
            q4_mflash_prefetch_qsa_blocks_ex(&m->state.mflash, m->state.fa_pages, fi,
                                             sel_blocks_all, B * Q4_QSA_TOPK, base_pos + B, m->state.kvlog_epoch,
                                             q4_mflash_cpu_pool_run, &m->pool);
            m->state.kvswap_n_evicted = m->state.mflash.n_evicted;
        }
    }

    float *o_in_all = ds ? ds->o_in : (float *)malloc((size_t)B * Q4_FA_HQ * Q4_FA_HD * sizeof(float));
    fa_batch_ctx_t fc = { &m->state, fi, base_pos, B, q_all, gate_all, sel_blocks_all, o_in_all };
    cpu_pool_run(&m->pool, fa_batch_worker, &fc);
    if (m->state.mflash.enabled) q4_mflash_unpin_all(&m->state.mflash);
    double tf2 = now_s();
    m->p_fa_attn_s += tf2 - tf1;
    if (skip_out_proj && ds) {
        free(sel_blocks_all);
        return;
    }

#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B >= 2 && B <= 4 && lw->fa_o.w_va && lw->fa_o.bits == 4) {
        if (m->npu_gemm_out) {
            static int s_fao_pct = -1;
            if (s_fao_pct < 0) {
                const char *ev = getenv("Q4_OUT_NPU_PCT");
                s_fao_pct = ev ? atoi(ev) : 70;
            }
            int npu_r = q4_row_split_count(Q4_D, s_fao_pct);
            if (npu_r <= 0) {
                qmat_gemm_cpu(&m->pool, &lw->fa_o, o_in_all, B, out_all);
            } else if (npu_r >= Q4_D) {
                npu_submit_q4_gemm1(&m->npu, &lw->fa_o, o_in_all, B);
                npu_finish_q4_gemm1(&m->npu, Q4_D, B, out_all);
            } else {
                xq_cpu_t xqs_o[4];
                npu_submit_q4_gemm1_rows(&m->npu, &lw->fa_o, o_in_all, B, 0, npu_r);
                quantize_x_batch(o_in_all, B, Q4_FA_HQ * Q4_FA_HD, 64, xqs_o);
                qmat_gemm_cpu_rows_preq(&m->pool, &lw->fa_o, o_in_all, xqs_o, B, out_all, npu_r, Q4_D);
                npu_finish_q4_gemm1_rows(&m->npu, Q4_D, B, 0, npu_r, out_all);
            }
        } else {
            /* Dual-Chip Token-Split fa_o: Token 0 on Hexagon v79 || Tokens 1..B-1 on Oryon CPU! */
            npu_submit_gemv1(&m->npu, &lw->fa_o, o_in_all);
            if (B == 2) qmat_gemv_cpu(&m->pool, &lw->fa_o, o_in_all + Q4_FA_HQ * Q4_FA_HD, out_all + Q4_D);
            else qmat_gemm_cpu(&m->pool, &lw->fa_o, o_in_all + Q4_FA_HQ * Q4_FA_HD, B - 1, out_all + Q4_D);
            npu_finish_gemv1(&m->npu, Q4_D, out_all);
        }
    } else if (B >= 16 && npu_q4_gemm_large_supported(m, &lw->fa_o)) {
        qmat_gemm_dual_large(m, &lw->fa_o, o_in_all, NULL, B, out_all);
    } else
#endif
    {
        qmat_gemm_cpu(&m->pool, &lw->fa_o, o_in_all, B, out_all);
    }
    m->p_fa_proj_s += now_s() - tf2;

    free(sel_blocks_all);
    if (!ds) { free(qsa_qk_all); free(qg_all); free(k_all); free(v_all); free(q_all); free(gate_all); free(o_in_all); }
}

static void run_full_attn_batch_ex(q4_model_t *m, int l, const float *x_all, int B, int base_pos,
                                   const int (*pos3d)[3], float *out_all, q4_mtp_snaps_t *sn) {
    run_full_attn_batch_ex2(m, l, x_all, B, base_pos, pos3d, out_all, sn, 0);
}

static void run_full_attn_batch(q4_model_t *m, int l, const float *x_all, int B, int base_pos,
                                float *out_all, q4_mtp_snaps_t *sn) {
    run_full_attn_batch_ex(m, l, x_all, B, base_pos, NULL, out_all, sn);
}

/* Batched Q/K/V/O projections + causally isolated commit_p1 Full-Attn/QSA readout for loop passes (B_act = 2..4) */
static void run_full_attn_batch_loop_p1(q4_model_t *m, int l, const float *x_all, int B_act,
                                        int orig_pos, const int *act_b,
                                        const float pre_qsa_pending[Q4_QSA_BLOCK][Q4_QSA_HD],
                                        const int pre_qsa_pos3d[3],
                                        const q4_mtp_snaps_t *sn,
                                        const q4_loop_qsa_tok_snap_t p1_qsa_all[4][Q4LP_MAX_MIXERS],
                                        int qi, float *out_all) {
    const layer_weights_t *lw = &m->layers[l];
    const int has_qsa = (lw->qsa_q_norm != NULL && lw->qsa_k_norm != NULL && lw->qsa_qk.w != NULL);
    f2a_dec_scr_t *ds = ensure_dec_scratch();
    float *qg_all     = ds->qg;
    float *k_all      = ds->k;
    float *v_all      = ds->v;
    float *qsa_qk_all = has_qsa ? ds->qsa_qk : NULL;
    xq_cpu_t *xqs     = ds->xqs;

    double tf0 = now_s();
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B_act >= 2 && B_act <= 4 && lw->fa_q.w_va && lw->fa_q.bits == 4) {
        npu_submit_q4_gemm1(&m->npu, &lw->fa_q, x_all, B_act);
        quantize_x_batch(x_all, B_act, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B_act, k_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B_act, v_all);
        if (has_qsa) qmat_gemm_cpu_preq(&m->pool, &lw->qsa_qk, x_all, xqs, B_act, qsa_qk_all);
        npu_finish_q4_gemm1(&m->npu, Q4_FA_HQ * Q4_FA_HD * 2, B_act, qg_all);
    } else
#endif
    {
        quantize_x_batch_par(&m->pool, x_all, B_act, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_q, x_all, xqs, B_act, qg_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B_act, k_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B_act, v_all);
        if (has_qsa) qmat_gemm_cpu_preq(&m->pool, &lw->qsa_qk, x_all, xqs, B_act, qsa_qk_all);
    }
    double tf1 = now_s();
    m->p_fa_proj_s += tf1 - tf0;

    float *q_all    = ds->q;
    float *gate_all = ds->gate;
    float *o_in_all = ds->o_in;
    int fi = lw->fa_idx;
    float k_tmp[Q4_FA_HD];
    int32_t sel_blk[Q4_QSA_TOPK];

    for (int k = 0; k < B_act; k++) {
        int b = act_b[k];
        int pos = orig_pos + b;
        int pt = pos + m->state.rope_delta;
        const float *qgb = qg_all + (size_t)k * Q4_FA_HQ * Q4_FA_HD * 2;
        float *qk    = q_all    + (size_t)k * Q4_FA_HQ * Q4_FA_HD;
        float *gatek = gate_all + (size_t)k * Q4_FA_HQ * Q4_FA_HD;
        for (int h = 0; h < Q4_FA_HQ; h++) {
            const float *src = qgb + h * 512;
            float *qd = qk + (size_t)h * Q4_FA_HD;
            rmsnorm_0centered(src, lw->fa_q_norm, Q4_FA_HD, Q4_FA_HD, qd);
            apply_partial_rope_3d(qd, pt, pt, pt, m->state.rope_inv_freq);
            memcpy(gatek + (size_t)h * Q4_FA_HD, src + Q4_FA_HD, Q4_FA_HD * sizeof(float));
        }
        kv_page_t *page = q4_kv_ensure_page(&m->state, fi, pos / Q4_KV_PAGE_TOKENS);
        int off = pos % Q4_KV_PAGE_TOKENS;
        const float *kb = k_all + (size_t)k * Q4_FA_HKV * Q4_FA_HD;
        const float *vb = v_all + (size_t)k * Q4_FA_HKV * Q4_FA_HD;
        for (int kv = 0; kv < Q4_FA_HKV; kv++) {
            rmsnorm_0centered(kb + kv * Q4_FA_HD, lw->fa_k_norm, Q4_FA_HD, Q4_FA_HD, k_tmp);
            apply_partial_rope_3d(k_tmp, pt, pt, pt, m->state.rope_inv_freq);
            kv_store_k_asym_g64(page, kv, off, k_tmp);
            kv_store_v_asym_g64(page, kv, off, vb + kv * Q4_FA_HD);
        }
        int32_t *sel_ptr = NULL;
        if (has_qsa) {
            if (b == 0) {
                memcpy(m->state.qsa_pending_k[fi], pre_qsa_pending, sizeof(m->state.qsa_pending_k[fi]));
                memcpy(m->state.qsa_blk_pos3d[fi], pre_qsa_pos3d, sizeof(m->state.qsa_blk_pos3d[fi]));
            } else {
                memcpy(m->state.qsa_pending_k[fi], sn->qsa_pending_k[b - 1][fi], sizeof(m->state.qsa_pending_k[fi]));
                memcpy(m->state.qsa_blk_pos3d[fi], sn->qsa_blk_pos3d[b - 1][fi], sizeof(m->state.qsa_blk_pos3d[fi]));
            }
            const float *qsa_k = qsa_qk_all + (size_t)k * (Q4_QSA_HQ + 1) * Q4_QSA_HD;
            qsa_push_key_3d(&m->state, lw, fi, pos, pt, pt, pt, qsa_k + Q4_QSA_HQ * Q4_QSA_HD);
            if (((pos + 1) / Q4_QSA_BLOCK) > Q4_QSA_TOPK) {
                qsa_batch_sel_ctx_t sc = { &m->state, lw, fi, pos, 1, NULL, qsa_k, sel_blk };
                qsa_batch_sel_run(&m->pool, &sc);
                sel_ptr = sel_blk;
                if (m->state.mflash.enabled) {
                    q4_mflash_prefetch_qsa_blocks_ex(&m->state.mflash, m->state.fa_pages, fi,
                                                     sel_blk, Q4_QSA_TOPK, pos + 1, m->state.kvlog_epoch,
                                                     q4_mflash_cpu_pool_run, &m->pool);
                    m->state.kvswap_n_evicted = m->state.mflash.n_evicted;
                }
            }
        }
        fa_batch_ctx_t fc = { &m->state, fi, pos, 1, qk, gatek, sel_ptr,
                              o_in_all + (size_t)k * Q4_FA_HQ * Q4_FA_HD };
        cpu_pool_run(&m->pool, fa_batch_worker, &fc);
        if (m->state.mflash.enabled) q4_mflash_unpin_all(&m->state.mflash);
        /* Immediately restore token b's clean Pass-0 KV/QSA slot before token b+1! */
        q4_loop_qsa_snap_restore(&m->state, &p1_qsa_all[b][qi]);
    }
    double tf2 = now_s();
    m->p_fa_attn_s += tf2 - tf1;

#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B_act >= 2 && B_act <= 4 && lw->fa_o.w_va && lw->fa_o.bits == 4) {
        if (m->npu_gemm_out) {
            npu_submit_q4_gemm1(&m->npu, &lw->fa_o, o_in_all, B_act);
            npu_finish_q4_gemm1(&m->npu, Q4_D, B_act, out_all);
        } else {
            npu_submit_gemv1(&m->npu, &lw->fa_o, o_in_all);
            if (B_act == 2) qmat_gemv_cpu(&m->pool, &lw->fa_o, o_in_all + Q4_FA_HQ * Q4_FA_HD, out_all + Q4_D);
            else qmat_gemm_cpu(&m->pool, &lw->fa_o, o_in_all + Q4_FA_HQ * Q4_FA_HD, B_act - 1, out_all + Q4_D);
            npu_finish_gemv1(&m->npu, Q4_D, out_all);
        }
    } else
#endif
    {
        qmat_gemm_cpu(&m->pool, &lw->fa_o, o_in_all, B_act, out_all);
    }
    m->p_fa_proj_s += now_s() - tf2;
}

/* ---------------- Grouped-by-Expert Batched MoE (Prefill & MTP Verify) ---------------- */
typedef struct {
    int exp_id;
    int n_toks;
    uint8_t tok_idx[Q4_MAX_BATCH];
    uint8_t tok_rank[Q4_MAX_BATCH];
    float   tok_w[Q4_MAX_BATCH];
    uint8_t *host_ptr; /* resident in cache slot (or miss_buf if cache=0) */
    int is_miss;
    int cache_slot;
} uniq_exp_t;

typedef struct {
    expert_cache_t *ec;
    int layer;
    uniq_exp_t *uexps;
    int n_uniq;
    const float *x_all;
    const xq_cpu_t *xqs;
    int B;
    _Atomic int next_job;
    float *y_tls; /* [MAX_CPU_THREADS][B][Q4_D] */
} moe_batch_work_t;

static void moe_batch_compute_worker(int tid, int nt, void *vctx) {
    (void)nt;
    moe_batch_work_t *w = (moe_batch_work_t *)vctx;
    const int B = w->B;
    float *y_me = w->y_tls + (size_t)tid * (size_t)B * Q4_D;
    memset(y_me, 0, (size_t)B * Q4_D * sizeof(float));

    float    *x_sub  = (float    *)malloc((size_t)B * Q4_D * sizeof(float));
    xq_cpu_t *xq_sub = (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    float    *fg_all = (float    *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
    float    *fu_all = (float    *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
    xq_cpu_t *xq_h   = (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    float    *yd_all = (float    *)malloc((size_t)B * Q4_D * sizeof(float));

    for (;;) {
        int idx = atomic_fetch_add_explicit(&w->next_job, 1, memory_order_relaxed);
        if (idx >= w->n_uniq) break;
        const uniq_exp_t *ue = &w->uexps[idx];
        const int nt_e = ue->n_toks;
        const uint8_t *ep = ue->host_ptr;

        for (int k = 0; k < nt_e; k++) {
            int bi = ue->tok_idx[k];
            memcpy(x_sub + (size_t)k * Q4_D, w->x_all + (size_t)bi * Q4_D, Q4_D * sizeof(float));
            xq_sub[k] = w->xqs[bi];
        }

        qmat_t mg = { (const uint32_t *)ep, (const uint16_t *)(ep + Q4_EXPERT_PROJ_W),
                      (const uint16_t *)(ep + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_MOE_INTER, Q4_D, 4, 64 };
        const uint8_t *eu = ep + Q4_EXPERT_ONE;
        qmat_t mu = { (const uint32_t *)eu, (const uint16_t *)(eu + Q4_EXPERT_PROJ_W),
                      (const uint16_t *)(eu + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_MOE_INTER, Q4_D, 4, 64 };
        const uint8_t *ed = ep + 2 * Q4_EXPERT_ONE;
        qmat_t md = { (const uint32_t *)ed, (const uint16_t *)(ed + Q4_EXPERT_PROJ_W),
                      (const uint16_t *)(ed + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_D, Q4_MOE_INTER, 4, 64 };

        gemm_ctx_t cg = { &mg, x_sub, xq_sub, NULL, nt_e, fg_all, 0, 0 };
        gemm_ctx_t cu = { &mu, x_sub, xq_sub, NULL, nt_e, fu_all, 0, 0 };
        gemm_q4_g64_slice(0, 1, &cg);
        gemm_q4_g64_slice(0, 1, &cu);

        for (int i = 0; i < nt_e * Q4_MOE_INTER; i++) fg_all[i] = silu_f(fg_all[i]) * fu_all[i];
        quantize_x_batch(fg_all, nt_e, Q4_MOE_INTER, 64, xq_h);

        gemm_ctx_t cd = { &md, fg_all, xq_h, NULL, nt_e, yd_all, 0, 0 };
        gemm_q4_g64_slice(0, 1, &cd);

        for (int k = 0; k < nt_e; k++) {
            int bi = ue->tok_idx[k];
            float rw = ue->tok_w[k];
            float *dst = y_me + (size_t)bi * Q4_D;
            const float *src = yd_all + (size_t)k * Q4_D;
#if defined(__aarch64__)
            float32x4_t vw = vdupq_n_f32(rw);
            for (int d = 0; d < Q4_D; d += 4) vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vw, vld1q_f32(src + d)));
#else
            for (int d = 0; d < Q4_D; d++) dst[d] += rw * src[d];
#endif
        }
    }
    free(x_sub); free(xq_sub); free(fg_all); free(fu_all); free(xq_h); free(yd_all);
}

typedef struct {
    expert_cache_t *ec;
    int layer;
    uniq_exp_t *uexps;
    int *miss_indices;
    int n_miss;
    _Atomic int next_m;
} batch_miss_io_t;

static void batch_miss_io_worker(int tid, int nt, void *vctx) {
    (void)nt;
    batch_miss_io_t *io = (batch_miss_io_t *)vctx;
    expert_cache_t *ec = io->ec;
    /* Cap concurrent O_DIRECT readers at 4 to keep UFS 4.0 queue depth optimal without thrashing */
    if (tid >= 4) return;
    int fd = (ec->fd_direct >= 0) ? ec->fd_direct : ec->fd_normal;
    uint8_t *bnc = (ec->npu_backed && ec->direct_bounce[tid]) ? ec->direct_bounce[tid] : NULL;

    for (;;) {
        int m = atomic_fetch_add_explicit(&io->next_m, 1, memory_order_relaxed);
        if (m >= io->n_miss) break;
        uniq_exp_t *ue = &io->uexps[io->miss_indices[m]];
        int key = io->layer * Q4_N_EXPERTS + ue->exp_id;
        off_t off = (off_t)key * (off_t)Q4_EXPERT_STRIDE;
        uint8_t *rd = bnc ? bnc : ue->host_ptr;
        size_t done = 0;
        while (done < Q4_EXPERT_STRIDE) {
            ssize_t r = pread(fd, rd + done, Q4_EXPERT_STRIDE - done, off + (off_t)done);
            if (r <= 0) {
                if (ec->fd_normal >= 0 && fd != ec->fd_normal) {
                    done = 0;
                    while (done < Q4_EXPERT_STRIDE) {
                        ssize_t r2 = pread(ec->fd_normal, rd + done, Q4_EXPERT_STRIDE - done, off + (off_t)done);
                        if (r2 <= 0) { fprintf(stderr, "FATAL: batch expert pread errno=%d\n", errno); exit(1); }
                        done += (size_t)r2;
                    }
                    break;
                }
                fprintf(stderr, "FATAL: batch expert pread errno=%d\n", errno); exit(1);
            }
            done += (size_t)r;
        }
        if (bnc && ue->host_ptr != bnc) memcpy(ue->host_ptr, bnc, Q4_EXPERT_STRIDE);
    }
}

typedef struct {
    expert_cache_t *ec;
    int layer;
    uniq_exp_t *uexps;
    const int *indices;
    int n_indices;
    const float *x_all;
    const xq_cpu_t *xqs;
    int B;
    _Atomic int next_job;
    float *y_tls; /* [nt][B][Q4_D] */
} moe_subset_work_t;

/* Step 3 STBLarge expert I/O coordinator toggles (inspired by zenodante/hexagon-qwen4-v75, MIT):
 * immediate per-candidate cancellation, 3x 576KiB piece-wise gate->up+SwiGLU->down compute overlap,
 * and warm-layer L+1 lookahead prefetch. Lossless; ablation via Q4_IO_COORD=0/1 / Q4_L1_LOOKAHEAD=0/1.
 * Default: 1 on Linux/NVMe (+12-18%), 0 on Android SM8750 UFS 4.0 (avoids 12-on-8 3-part CFS contention). */
static inline int q4_io_coord_enabled(void) {
    static int s_v = -1;
    if (s_v < 0) {
        const char *ev = getenv("Q4_IO_COORD");
#if defined(__ANDROID__)
        s_v = (ev && atoi(ev) != 0) ? 1 : 0;
#else
        s_v = (ev && atoi(ev) == 0) ? 0 : 1;
#endif
    }
    return s_v;
}

static inline int q4_l1_lookahead_enabled(void) {
    static int s_v = -1;
    if (s_v < 0) {
        const char *ev = getenv("Q4_L1_LOOKAHEAD");
        s_v = (ev && atoi(ev) == 0) ? 0 : 1;
    }
    return s_v && q4_io_coord_enabled();
}

static void moe_compute_one_uniq_pw(const uniq_exp_t *ue, const uint8_t *ep,
                                    const _Atomic uint8_t *piece_mask, double *t0_wait_io, int tid,
                                    const float *x_all, const xq_cpu_t *xqs,
                                    float *x_sub, xq_cpu_t *xq_sub, float *fg_all, float *fu_all,
                                    xq_cpu_t *xq_h, float *yd_all, float *y_me, int rank_stride) {
    const int nt_e = ue->n_toks;
    for (int k = 0; k < nt_e; k++) {
        int bi = ue->tok_idx[k];
        memcpy(x_sub + (size_t)k * Q4_D, x_all + (size_t)bi * Q4_D, Q4_D * sizeof(float));
        xq_sub[k] = xqs[bi];
    }
    qmat_t mg = { (const uint32_t *)ep, (const uint16_t *)(ep + Q4_EXPERT_PROJ_W),
                  (const uint16_t *)(ep + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_MOE_INTER, Q4_D, 4, 64 };
    const uint8_t *eu = ep + Q4_EXPERT_ONE;
    qmat_t mu = { (const uint32_t *)eu, (const uint16_t *)(eu + Q4_EXPERT_PROJ_W),
                  (const uint16_t *)(eu + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_MOE_INTER, Q4_D, 4, 64 };
    const uint8_t *ed = ep + 2 * Q4_EXPERT_ONE;
    qmat_t md = { (const uint32_t *)ed, (const uint16_t *)(ed + Q4_EXPERT_PROJ_W),
                  (const uint16_t *)(ed + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_D, Q4_MOE_INTER, 4, 64 };

    /* Piece 0: wait for gate_proj (576 KiB) if piece-wise streaming */
    if (piece_mask && (atomic_load_explicit(piece_mask, memory_order_acquire) & 1u) == 0u) {
        double tw0 = (tid == 0 && t0_wait_io) ? now_s() : 0.0;
        int spins = 0;
        while ((atomic_load_explicit(piece_mask, memory_order_acquire) & 1u) == 0u) {
            if (++spins < 64) cpu_relax(); else { sched_yield(); spins = 0; }
        }
        if (tid == 0 && t0_wait_io) *t0_wait_io += now_s() - tw0;
    }
    gemm_ctx_t cg = { &mg, x_sub, xq_sub, NULL, nt_e, fg_all, 0, 0 };
    gemm_q4_g64_slice(0, 1, &cg);

    /* Piece 1: wait for up_proj (576 KiB), then compute up + SwiGLU + quantize(h) while down streams! */
    if (piece_mask && (atomic_load_explicit(piece_mask, memory_order_acquire) & 2u) == 0u) {
        double tw0 = (tid == 0 && t0_wait_io) ? now_s() : 0.0;
        int spins = 0;
        while ((atomic_load_explicit(piece_mask, memory_order_acquire) & 2u) == 0u) {
            if (++spins < 64) cpu_relax(); else { sched_yield(); spins = 0; }
        }
        if (tid == 0 && t0_wait_io) *t0_wait_io += now_s() - tw0;
    }
    gemm_ctx_t cu = { &mu, x_sub, xq_sub, NULL, nt_e, fu_all, 0, 0 };
    gemm_q4_g64_slice(0, 1, &cu);

    for (int i = 0; i < nt_e * Q4_MOE_INTER; i++) fg_all[i] = silu_f(fg_all[i]) * fu_all[i];
    quantize_x_batch(fg_all, nt_e, Q4_MOE_INTER, 64, xq_h);

    /* Piece 2: wait for down_proj (576 KiB) */
    if (piece_mask && (atomic_load_explicit(piece_mask, memory_order_acquire) & 4u) == 0u) {
        double tw0 = (tid == 0 && t0_wait_io) ? now_s() : 0.0;
        int spins = 0;
        while ((atomic_load_explicit(piece_mask, memory_order_acquire) & 4u) == 0u) {
            if (++spins < 64) cpu_relax(); else { sched_yield(); spins = 0; }
        }
        if (tid == 0 && t0_wait_io) *t0_wait_io += now_s() - tw0;
    }
    gemm_ctx_t cd = { &md, fg_all, xq_h, NULL, nt_e, yd_all, 0, 0 };
    gemm_q4_g64_slice(0, 1, &cd);

    for (int k = 0; k < nt_e; k++) {
        int bi = ue->tok_idx[k];
        float rw = ue->tok_w[k];
        int row = rank_stride ? ((int)ue->tok_rank[k] * rank_stride + bi) : bi;
        float *dst = y_me + (size_t)row * Q4_D;
        const float *src = yd_all + (size_t)k * Q4_D;
#if defined(__aarch64__)
        float32x4_t vw = vdupq_n_f32(rw);
        for (int d = 0; d < Q4_D; d += 4) vst1q_f32(dst + d, vfmaq_f32(vld1q_f32(dst + d), vw, vld1q_f32(src + d)));
#else
        for (int d = 0; d < Q4_D; d++) dst[d] += rw * src[d];
#endif
    }
}

static void moe_compute_one_uniq(const uniq_exp_t *ue, const uint8_t *ep,
                                 const float *x_all, const xq_cpu_t *xqs,
                                 float *x_sub, xq_cpu_t *xq_sub, float *fg_all, float *fu_all,
                                 xq_cpu_t *xq_h, float *yd_all, float *y_me, int rank_stride) {
    moe_compute_one_uniq_pw(ue, ep, NULL, NULL, 0, x_all, xqs,
                            x_sub, xq_sub, fg_all, fu_all, xq_h, yd_all, y_me, rank_stride);
}

static void moe_subset_compute_worker(int tid, int nt, void *vctx) {
    (void)nt;
    moe_subset_work_t *w = (moe_subset_work_t *)vctx;
    const int B = w->B;
    float *y_me = w->y_tls + (size_t)tid * (size_t)B * Q4_D;
    memset(y_me, 0, (size_t)B * Q4_D * sizeof(float));

    float    *x_sub  = (float    *)malloc((size_t)B * Q4_D * sizeof(float));
    xq_cpu_t *xq_sub = (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    float    *fg_all = (float    *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
    float    *fu_all = (float    *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
    xq_cpu_t *xq_h   = (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    float    *yd_all = (float    *)malloc((size_t)B * Q4_D * sizeof(float));

    for (;;) {
        int j = atomic_fetch_add_explicit(&w->next_job, 1, memory_order_relaxed);
        if (j >= w->n_indices) break;
        const uniq_exp_t *ue = &w->uexps[w->indices[j]];
        moe_compute_one_uniq(ue, ue->host_ptr, w->x_all, w->xqs,
                             x_sub, xq_sub, fg_all, fu_all, xq_h, yd_all, y_me, 0);
    }
    free(x_sub); free(xq_sub); free(fg_all); free(fu_all); free(xq_h); free(yd_all);
}

/* Reusable zero-malloc thread-local scratch for B <= 4 MTP verify (eliminates ~3,000 malloc/free per round!) */
typedef struct {
    float    x_sub[4 * Q4_D];
    xq_cpu_t xq_sub[4];
    float    fg[4 * Q4_MOE_INTER];
    float    fu[4 * Q4_MOE_INTER];
    xq_cpu_t xq_h[4];
    float    yd[4 * Q4_D];
} batch_tls_t;

#define Q4_SPEC_MAX       4
#define Q4_DCOPY_MAX      20
/* Tier-1 admission hysteresis & demotion filter (inspired by zenodante/hexagon-qwen4-v75, MIT):
 * cuts Phase-2 memcpy thrashing while improving cache hit rate with zero math approximation. */
#define Q4_T1_ADMIT_HYST  3
#define Q4_T1_DEMOTE_MIN  3

static batch_tls_t *g_bscr = NULL; /* [12]: 0..7 for cpu_pool, 8..11 for io_pool */
static float *g_y_cpu_tls = NULL;  /* [max(MAX_CPU_THREADS, Q4_TOP_K) * 4 * Q4_D] */
static float *g_y_io_tls  = NULL;  /* [4 * 4 * Q4_D] */
static uint8_t *g_tok1_scratch[4] = {0}; /* 4x 4KB-aligned scratch for uncached speculative Token-1-only misses */
static uint8_t *g_spec_buf[Q4_SPEC_MAX] = {0}; /* F2a-2: 4x 1.77 MB 4KB-aligned speculative UFS prefetch buffers (7.08 MiB) */

typedef struct {
    expert_cache_t *ec;
    int layer;
    _Atomic int n_cand;
    int exp_ids[Q4_SPEC_MAX];
    int active;
    int piece_mode; /* Step 3: 3x 576KiB projection pieces + per-candidate immediate cancellation */
    _Atomic int next_io;
    _Atomic int cancel;
    _Atomic uint8_t remaining[Q4_SPEC_MAX];
    _Atomic uint8_t needed[Q4_SPEC_MAX];
    _Atomic uint8_t piece_mask[Q4_SPEC_MAX];
} f2a_spec_io_t;

static f2a_spec_io_t g_spec_io;

static void q4_batch_drain_io_before_ec_change(void) {
    atomic_store_explicit(&g_spec_io.cancel, 1, memory_order_release);
    io_pool_wait();
    io_pool_wait_copy();
    g_spec_io.active = 0;
}

typedef struct {
    uint8_t *dst[Q4_DCOPY_MAX];
    uint8_t *src[Q4_DCOPY_MAX];
    uint8_t *demote_dst[Q4_DCOPY_MAX]; /* optional Tier-2 slot to save evicted Tier-1 victim BEFORE overwriting dst! */
    int n_copies;
} batch_deferred_copy_t;

static batch_deferred_copy_t g_batch_dcopy;

static void ensure_batch_scratch(void) {
    if (!g_bscr) {
        int y_slots = (MAX_CPU_THREADS > Q4_TOP_K) ? MAX_CPU_THREADS : Q4_TOP_K;
        g_bscr      = (batch_tls_t *)calloc(12, sizeof(batch_tls_t));
        g_y_cpu_tls = (float *)calloc((size_t)y_slots * 4 * Q4_D, sizeof(float));
        g_y_io_tls  = (float *)calloc((size_t)4 * 4 * Q4_D, sizeof(float));
        for (int t = 0; t < 4; t++) {
            if (posix_memalign((void **)&g_tok1_scratch[t], 4096, Q4_EXPERT_STRIDE) != 0)
                g_tok1_scratch[t] = (uint8_t *)malloc(Q4_EXPERT_STRIDE);
        }
        for (int s = 0; s < Q4_SPEC_MAX; s++) {
            if (posix_memalign((void **)&g_spec_buf[s], 4096, Q4_EXPERT_STRIDE) != 0)
                g_spec_buf[s] = (uint8_t *)malloc(Q4_EXPERT_STRIDE);
        }
    }
}

/* Opt-in decode-only MoE active top-k & EMNLP 2026 Eq. 4 norm preservation (default k=8 lossless).
 * Inspired by @mingyeye's zenodante/hexagon-qwen4-v75 (MIT). Prefill stays exact k=8 for lossless 128K KV. */
static int g_moe_active_k = Q4_TOP_K;
static int g_moe_eq4 = 0;

/* Split 1-2 expert O_DIRECT reads across all 4 io_pool threads (opt-in --split-io 1 for NVMe + dedicated I/O cores).
 * Default 0: on all-compute-core Android UFS 4.0 (SM8750), 1-part kernel block splitting avoids 12-on-8 CFS contention
 * (measured 7.35 vs 5.49 tok/s). Q4_EXPERT_STRIDE = 1,769,472 B = 432 * 4096 B preserves strict 4 KiB alignment.
 * Inspired by @mingyeye's zenodante/hexagon-qwen4-v75 (MIT). */
static int g_io_split_reads = 0; /* 0 = 1-part (default SM8750 UFS 4.0 winner), 1 = 4-part (1 miss)/2-part (2 misses), 2 = 1-miss only */
static inline int expert_read_parts(int count) {
    if (!g_io_split_reads || (Q4_EXPERT_STRIDE % (4 * 4096)) != 0) return 1;
    if (g_io_split_reads == 2) return (count == 1) ? 4 : 1;
    return (count == 1) ? 4 : (count == 2) ? 2 : 1;
}

/* F2a-2 + Step 3: Pure O_DIRECT speculative UFS prefetcher in 3x 576KiB projection pieces with per-candidate cancellation! */
static void spec_pure_io_worker(int tid, int nt, void *vctx) {
    (void)tid; (void)nt;
    f2a_spec_io_t *s = (f2a_spec_io_t *)vctx;
    expert_cache_t *ec = s->ec;
    int fd = (ec->fd_direct >= 0) ? ec->fd_direct : ec->fd_normal;

    const int init_nc = atomic_load_explicit(&s->n_cand, memory_order_acquire);
    const int parts = s->piece_mode ? 3 : expert_read_parts(init_nc);
    const size_t part_sz = (size_t)Q4_EXPERT_STRIDE / (size_t)parts;
    for (;;) {
        if (atomic_load_explicit(&s->cancel, memory_order_acquire)) break;
        int cur_nc = atomic_load_explicit(&s->n_cand, memory_order_acquire);
        int job = atomic_fetch_add_explicit(&s->next_io, 1, memory_order_relaxed);
        if (job >= cur_nc * parts) break;
        int j = job / parts;
        int p = job % parts;
        if (s->piece_mode && !atomic_load_explicit(&s->needed[j], memory_order_acquire)) continue;
        size_t part_off = (size_t)p * part_sz;
        int key = s->layer * Q4_N_EXPERTS + s->exp_ids[j];
        off_t off = (off_t)key * (off_t)Q4_EXPERT_STRIDE + (off_t)part_off;
        uint8_t *rd = g_spec_buf[j] + part_off;
        size_t done = 0;
        while (done < part_sz) {
            ssize_t r = pread(fd, rd + done, part_sz - done, off + (off_t)done);
            if (r <= 0) {
                if (ec->fd_normal >= 0 && fd != ec->fd_normal) {
                    done = 0;
                    while (done < part_sz) {
                        ssize_t r2 = pread(ec->fd_normal, rd + done, part_sz - done, off + (off_t)done);
                        if (r2 <= 0) { fprintf(stderr, "FATAL: spec expert pread errno=%d\n", errno); exit(1); }
                        done += (size_t)r2;
                    }
                    break;
                }
                fprintf(stderr, "FATAL: spec expert pread errno=%d\n", errno); exit(1);
            }
            done += (size_t)r;
        }
        if (s->piece_mode) {
            atomic_fetch_or_explicit(&s->piece_mask[j], (uint8_t)(1u << p), memory_order_release);
        }
        atomic_fetch_sub_explicit(&s->remaining[j], 1, memory_order_acq_rel);
    }
}

/* Compute top-P uncached predicted cold experts for layer l using proxy hidden state H_all */
static int x_proxy_predict_cands(q4_model_t *m, int l, const float *H_all, int B, int P, int *cands_out) {
    const layer_weights_t *lw = &m->layers[l];
    expert_cache_t *ec = &m->experts;

    if (B < 1 || B > 4) return 0;
    float x_proxy[4 * Q4_D];
    float hn[Q4_CD];
    for (int b = 0; b < B; b++) {
        rmsnorm_0centered(H_all + (size_t)b * Q4_CD, lw->mlp_hc.hc_norm, Q4_CD, Q4_D, hn);
        float *xp = x_proxy + (size_t)b * Q4_D;
#if defined(__aarch64__)
        float32x4_t vq = vdupq_n_f32(0.25f);
        for (int d = 0; d < Q4_D; d += 4) {
            float32x4_t s01 = vaddq_f32(vld1q_f32(hn + d), vld1q_f32(hn + Q4_D + d));
            float32x4_t s23 = vaddq_f32(vld1q_f32(hn + 2 * Q4_D + d), vld1q_f32(hn + 3 * Q4_D + d));
            vst1q_f32(xp + d, vmulq_f32(vaddq_f32(s01, s23), vq));
        }
#else
        for (int d = 0; d < Q4_D; d++) {
            xp[d] = 0.25f * (hn[d] + hn[Q4_D + d] + hn[2 * Q4_D + d] + hn[3 * Q4_D + d]);
        }
#endif
    }

    float lg_all[4 * Q4_N_EXPERTS];
    bf16_gemm_par(&m->pool, lw->mlp_gate, Q4_N_EXPERTS, Q4_D, x_proxy, B, lg_all);

    /* Gate strictly to uncached top-k experts (cuts 9th-10th cold tail without starving 256-expert softmax!) */
    float cand_score[Q4_N_EXPERTS];
    memset(cand_score, 0, sizeof(cand_score));
    for (int b = 0; b < B; b++) {
        float *lg = lg_all + (size_t)b * Q4_N_EXPERTS;
        float ml = lg[0];
        for (int i = 1; i < Q4_N_EXPERTS; i++) if (lg[i] > ml) ml = lg[i];
        float se = 0.0f;
        for (int i = 0; i < Q4_N_EXPERTS; i++) { lg[i] = expf(lg[i] - ml); se += lg[i]; }
        float inv_se = 1.0f / se;
        const int act_k = g_moe_active_k;
        for (int k = 0; k < act_k; k++) {
            int best = -1; float bv = -1.0f;
            for (int i = 0; i < Q4_N_EXPERTS; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
            if (best < 0 || bv <= 0.0f) break;
            if (ec->key_to_slot[l * Q4_N_EXPERTS + best] < 0) {
                cand_score[best] += bv * inv_se;
            }
            lg[best] = -2.0f;
        }
    }

    int nc = 0;
    for (int k = 0; k < P; k++) {
        int best = -1; float bv = 0.0f;
        for (int i = 0; i < Q4_N_EXPERTS; i++) {
            if (cand_score[i] > bv) { bv = cand_score[i]; best = i; }
        }
        if (best < 0) break;
        cands_out[nc++] = best;
        cand_score[best] = -1.0f;
    }

    /* Sort ascending by exp_id (sequential UFS 4.0 LBA order!) */
    for (int i = 1; i < nc; i++) {
        int key = cands_out[i], j = i - 1;
        while (j >= 0 && cands_out[j] > key) { cands_out[j + 1] = cands_out[j]; j--; }
        cands_out[j + 1] = key;
    }
    return nc;
}

/* Launch or refine x_proxy speculative UFS prefetch for layer l >= 1 (0 ms shadow during NPU attn_hc!) */
static void x_proxy_prefetch_start(q4_model_t *m, int l, const float *H_all, int B) {
    int P = g_spec_p;
    if (P <= 0 || l < 1 || l >= Q4_LAYERS || B < 1 || B > 4 || !m->experts.key_to_slot) {
        g_spec_io.active = 0;
        return;
    }
    if (P > Q4_SPEC_MAX) P = Q4_SPEC_MAX;
    ensure_batch_scratch();

    int cands[Q4_SPEC_MAX];
    int nc = x_proxy_predict_cands(m, l, H_all, B, P, cands);

    /* Step 3: If L+1 lookahead already launched prefetch for THIS layer l during MoE(l-1), refine in-place! */
    if (g_spec_io.active && g_spec_io.layer == l && g_spec_io.piece_mode) {
        int old_n = atomic_load_explicit(&g_spec_io.n_cand, memory_order_acquire);
        int any_kept = 0;
        for (int s = 0; s < old_n; s++) {
            int in_new = 0;
            for (int k = 0; k < nc; k++) {
                if (cands[k] == g_spec_io.exp_ids[s]) { in_new = 1; break; }
            }
            if (!in_new) {
                /* Cancel remaining unstarted pieces unless all 3 pieces already landed in g_spec_buf[s] */
                if ((atomic_load_explicit(&g_spec_io.piece_mask[s], memory_order_acquire) & 7u) != 7u) {
                    atomic_store_explicit(&g_spec_io.needed[s], 0, memory_order_release);
                }
            } else {
                any_kept = 1;
            }
        }
        /* Case 1: Early L+1 already finished -> keep completed hits and launch ONLY new exact-H_l cands! */
        if (atomic_load_explicit(&g_io_pool.pending_y, memory_order_acquire) == 0) {
            io_pool_wait_copy();
            int cur_n = old_n;
            int added = 0;
            for (int k = 0; k < nc && cur_n < Q4_SPEC_MAX; k++) {
                int dup = 0;
                for (int s = 0; s < old_n; s++) {
                    if (g_spec_io.exp_ids[s] == cands[k] &&
                        (atomic_load_explicit(&g_spec_io.piece_mask[s], memory_order_acquire) & 7u) == 7u) {
                        dup = 1; break;
                    }
                }
                if (!dup) {
                    g_spec_io.exp_ids[cur_n] = cands[k];
                    atomic_init(&g_spec_io.remaining[cur_n], 3);
                    atomic_init(&g_spec_io.needed[cur_n], 1);
                    atomic_init(&g_spec_io.piece_mask[cur_n], 0);
                    cur_n++;
                    added++;
                }
            }
            if (added > 0) {
                m->spec_launched += (uint64_t)added;
                atomic_store_explicit(&g_spec_io.n_cand, cur_n, memory_order_release);
                atomic_store_explicit(&g_spec_io.next_io, old_n * 3, memory_order_release);
                atomic_store_explicit(&g_spec_io.cancel, 0, memory_order_release);
                io_pool_start_raw(spec_pure_io_worker, &g_spec_io);
            }
            return;
        }
        /* Case 2: Early L+1 still in flight and >=1 candidate matches exact H_l -> keep it uninterrupted! */
        if (any_kept) return;
        /* Case 3: Early L+1 still in flight and 0 match exact H_l -> cancel & fall through to fresh launch! */
        atomic_store_explicit(&g_spec_io.cancel, 1, memory_order_release);
        if (nc == 0) return;
    }

    g_spec_io.active = 0;
    if (nc == 0) return;

    /* Wait for previous layer's Phase-2 memcpy before reusing io_pool & g_spec_buf */
    io_pool_wait_copy();
    g_spec_io.ec = &m->experts;
    g_spec_io.layer = l;
    atomic_init(&g_spec_io.n_cand, nc);
    g_spec_io.piece_mode = q4_io_coord_enabled();
    const uint8_t spec_parts = g_spec_io.piece_mode ? 3u : (uint8_t)expert_read_parts(nc);
    for (int i = 0; i < nc; i++) {
        g_spec_io.exp_ids[i] = cands[i];
        atomic_init(&g_spec_io.remaining[i], spec_parts);
        atomic_init(&g_spec_io.needed[i], 1);
        atomic_init(&g_spec_io.piece_mask[i], 0);
    }
    atomic_init(&g_spec_io.next_io, 0);
    atomic_init(&g_spec_io.cancel, 0);
    g_spec_io.active = 1;
    m->spec_launched += (uint64_t)nc;
    io_pool_start_raw(spec_pure_io_worker, &g_spec_io);
}

/* F1a Pure-IO UFS 4.0 Reader (QD=4 steady!) + Contention-Free 8-Core Oryon Worker!
 * io_pool ONLY pumps O_DIRECT pread() (0 GEMM -> 0 12-on-8 CFS preemption!), signaling miss_ready[j]=1;
 * cpu_pool computes 1x shared_expert(B) + Tier-2 Host-RAM HITs + every ready UFS miss concurrently with NPU! */
typedef struct {
    expert_cache_t *ec;
    int layer;
    uniq_exp_t *uexps;
    const int *indices;
    uint8_t **miss_ptrs;
    int n_indices;
    int piece_mode; /* Step 3: 3x 576KiB projection pieces [gate, up, down] for piece-wise compute overlap */
    _Atomic int next_io;
    _Atomic uint8_t remaining[Q4_N_EXPERTS];
    _Atomic uint8_t piece_mask[Q4_N_EXPERTS];
} f1a_pure_io_t;

static f1a_pure_io_t g_f1a_io;

static void batch_miss_pure_io_worker(int tid, int nt, void *vctx) {
    (void)tid; (void)nt;
    f1a_pure_io_t *w = (f1a_pure_io_t *)vctx;
    expert_cache_t *ec = w->ec;
    int fd = (ec->fd_direct >= 0) ? ec->fd_direct : ec->fd_normal;

    const int parts = w->piece_mode ? 3 : expert_read_parts(w->n_indices);
    const size_t part_sz = (size_t)Q4_EXPERT_STRIDE / (size_t)parts;
    const int total_jobs = w->n_indices * parts;
    for (;;) {
        int job = atomic_fetch_add_explicit(&w->next_io, 1, memory_order_relaxed);
        if (job >= total_jobs) break;
        int j = job / parts;
        int p = job % parts;
        size_t part_off = (size_t)p * part_sz;
        const uniq_exp_t *ue = &w->uexps[w->indices[j]];
        int key = w->layer * Q4_N_EXPERTS + ue->exp_id;
        off_t off = (off_t)key * (off_t)Q4_EXPERT_STRIDE + (off_t)part_off;
        uint8_t *rd = w->miss_ptrs[j] + part_off;

        size_t done = 0;
        while (done < part_sz) {
            ssize_t r = pread(fd, rd + done, part_sz - done, off + (off_t)done);
            if (r <= 0) {
                if (ec->fd_normal >= 0 && fd != ec->fd_normal) {
                    done = 0;
                    while (done < part_sz) {
                        ssize_t r2 = pread(ec->fd_normal, rd + done, part_sz - done, off + (off_t)done);
                        if (r2 <= 0) { fprintf(stderr, "FATAL: batch expert pread errno=%d\n", errno); exit(1); }
                        done += (size_t)r2;
                    }
                    break;
                }
                fprintf(stderr, "FATAL: batch expert pread errno=%d\n", errno); exit(1);
            }
            done += (size_t)r;
        }
        if (w->piece_mode) {
            atomic_fetch_or_explicit(&w->piece_mask[j], (uint8_t)(1u << p), memory_order_release);
        }
        atomic_fetch_sub_explicit(&w->remaining[j], 1, memory_order_acq_rel);
    }
}

typedef struct {
    const uniq_exp_t *t2_exps;
    int n_t2;
    const uniq_exp_t *uexps;
    const int *miss_indices;
    uint8_t * const *miss_ptrs;
    int n_miss;
    f1a_pure_io_t *io;
    const float *x_all;
    const xq_cpu_t *xqs;
    int B;
    _Atomic int next_t2;
    _Atomic uint8_t miss_claimed[Q4_N_EXPERTS];
    _Atomic int miss_done;
    double t0_io_wait_s;
    float *y_tls;
} f1a_cpu_moe_ctx_t;

static void f1a_cpu_moe_worker(int tid, int nt, void *vctx) {
    (void)nt;
    f1a_cpu_moe_ctx_t *w = (f1a_cpu_moe_ctx_t *)vctx;
    const int B = w->B;
    /* Deterministic rank-indexed reduction: every (tok_rank, b) slot is owned by a unique expert */
    float *y_rank = w->y_tls;

    float    *x_sub  = (B <= 4) ? g_bscr[tid].x_sub  : (float    *)malloc((size_t)B * Q4_D * sizeof(float));
    xq_cpu_t *xq_sub = (B <= 4) ? g_bscr[tid].xq_sub : (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    float    *fg_all = (B <= 4) ? g_bscr[tid].fg     : (float    *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
    float    *fu_all = (B <= 4) ? g_bscr[tid].fu     : (float    *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
    xq_cpu_t *xq_h   = (B <= 4) ? g_bscr[tid].xq_h   : (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    float    *yd_all = (B <= 4) ? g_bscr[tid].yd     : (float    *)malloc((size_t)B * Q4_D * sizeof(float));

    /* 1. Drain all Tier-2 Host-RAM (and spec-prefetched!) HIT experts first */
    for (;;) {
        int j = atomic_fetch_add_explicit(&w->next_t2, 1, memory_order_relaxed);
        if (j >= w->n_t2) break;
        const uniq_exp_t *ue = &w->t2_exps[j];
        moe_compute_one_uniq(ue, ue->host_ptr, w->x_all, w->xqs,
                             x_sub, xq_sub, fg_all, fu_all, xq_h, yd_all, y_rank, B);
    }

    /* 2. Drain remaining UFS misses immediately; in Step 3 piece_mode, claim as soon as gate_proj (bit 0) lands! */
    if (w->n_miss > 0) {
        const int pm = w->io->piece_mode;
        int idle_spins = 0;
        double wait_start = 0.0;
        while (atomic_load_explicit(&w->miss_done, memory_order_acquire) < w->n_miss) {
            int picked = -1;
            if (pm) {
                /* Prefer fully-landed (7), then gate+up (3), then gate-only (1) to maximize zero-spin compute! */
                static const uint8_t reqs[3] = { 7u, 3u, 1u };
                for (int pr = 0; pr < 3 && picked < 0; pr++) {
                    uint8_t req = reqs[pr];
                    for (int j = 0; j < w->n_miss; j++) {
                        if ((atomic_load_explicit(&w->io->piece_mask[j], memory_order_acquire) & req) == req &&
                            atomic_load_explicit(&w->miss_claimed[j], memory_order_relaxed) == 0) {
                            if (atomic_exchange_explicit(&w->miss_claimed[j], 1, memory_order_acq_rel) == 0) {
                                picked = j;
                                break;
                            }
                        }
                    }
                }
            } else {
                for (int j = 0; j < w->n_miss; j++) {
                    if (atomic_load_explicit(&w->io->remaining[j], memory_order_acquire) == 0 &&
                        atomic_load_explicit(&w->miss_claimed[j], memory_order_relaxed) == 0) {
                        if (atomic_exchange_explicit(&w->miss_claimed[j], 1, memory_order_acq_rel) == 0) {
                            picked = j;
                            break;
                        }
                    }
                }
            }
            if (picked >= 0) {
                if (tid == 0 && wait_start > 0.0) { w->t0_io_wait_s += now_s() - wait_start; wait_start = 0.0; }
                idle_spins = 0;
                const uniq_exp_t *ue = &w->uexps[w->miss_indices[picked]];
                if (pm) {
                    moe_compute_one_uniq_pw(ue, w->miss_ptrs[picked], &w->io->piece_mask[picked],
                                            &w->t0_io_wait_s, tid, w->x_all, w->xqs,
                                            x_sub, xq_sub, fg_all, fu_all, xq_h, yd_all, y_rank, B);
                } else {
                    moe_compute_one_uniq(ue, w->miss_ptrs[picked], w->x_all, w->xqs,
                                         x_sub, xq_sub, fg_all, fu_all, xq_h, yd_all, y_rank, B);
                }
                atomic_fetch_add_explicit(&w->miss_done, 1, memory_order_release);
            } else {
                if (tid == 0 && wait_start == 0.0) wait_start = now_s();
                if (++idle_spins < 64) cpu_relax();
                else { sched_yield(); idle_spins = 0; }
            }
        }
        if (tid == 0 && wait_start > 0.0) w->t0_io_wait_s += now_s() - wait_start;
    }

    if (B > 4) {
        free(x_sub); free(xq_sub); free(fg_all); free(fu_all); free(xq_h); free(yd_all);
    }
}

static void batch_miss_deferred_copy_worker(int tid, int nt, void *vctx) {
    if (vctx) {
        while (atomic_load_explicit(&g_io_pool.pending_y, memory_order_acquire) != 0) cpu_relax();
    }
    if (g_io_split_reads && nt > 1) {
        size_t start = (((size_t)Q4_EXPERT_STRIDE * (size_t)tid) / (size_t)nt) & ~(size_t)63u;
        size_t end   = (tid + 1 == nt)
                     ? (size_t)Q4_EXPERT_STRIDE
                     : ((((size_t)Q4_EXPERT_STRIDE * (size_t)(tid + 1)) / (size_t)nt) & ~(size_t)63u);
        size_t len = end - start;
        for (int i = 0; i < g_batch_dcopy.n_copies; i++) {
            uint8_t *dst = g_batch_dcopy.dst[i] + start;
            if (g_batch_dcopy.demote_dst[i]) {
                memcpy(g_batch_dcopy.demote_dst[i] + start, dst, len);
            }
            memcpy(dst, g_batch_dcopy.src[i] + start, len);
        }
        return;
    }
    for (int i = tid; i < g_batch_dcopy.n_copies; i += nt) {
        if (g_batch_dcopy.demote_dst[i]) {
            memcpy(g_batch_dcopy.demote_dst[i], g_batch_dcopy.dst[i], Q4_EXPERT_STRIDE);
        }
        memcpy(g_batch_dcopy.dst[i], g_batch_dcopy.src[i], Q4_EXPERT_STRIDE);
    }
}

typedef struct {
    gemm_ctx_t cg, cu, ce;
    float *sg, *su, *g_sh;
    int B;
} sh_exp_gu_ctx_t;

static void sh_exp_gu_worker(int tid, int nt, void *vctx) {
    sh_exp_gu_ctx_t *c = (sh_exp_gu_ctx_t *)vctx;
    if (c->cg.m->bits == 4) {
        gemm_q4_g64_slice(tid, nt, &c->cg);
        gemm_q4_g64_slice(tid, nt, &c->cu);
    } else {
        gemm_q8_slice(tid, nt, &c->cg);
        gemm_q8_slice(tid, nt, &c->cu);
    }
    int r0 = (Q4_MOE_INTER * tid) / nt;
    int r1 = (Q4_MOE_INTER * (tid + 1)) / nt;
    for (int b = 0; b < c->B; b++) {
        float *g = c->sg + (size_t)b * Q4_MOE_INTER;
        const float *u = c->su + (size_t)b * Q4_MOE_INTER;
        int r = r0;
#if defined(__aarch64__)
        for (; r + 3 < r1; r += 4) {
            vst1q_f32(g + r, vmulq_f32(fast_siluq_f32(vld1q_f32(g + r)), vld1q_f32(u + r)));
        }
#endif
        for (; r < r1; r++) g[r] = silu_f(g[r]) * u[r];
    }
    if (tid == 0) {
        if (c->ce.m->bits == 4) gemm_q4_g64_slice(0, 1, &c->ce);
        else gemm_q8_slice(0, 1, &c->ce);
        for (int b = 0; b < c->B; b++) c->g_sh[b] = sigmoid_f(c->g_sh[b]);
    }
}

typedef struct {
    gemm_ctx_t cd;
    const float *g_sh;
    float *out_all;
    int B;
} sh_exp_down_ctx_t;

static void sh_exp_down_worker(int tid, int nt, void *vctx) {
    sh_exp_down_ctx_t *c = (sh_exp_down_ctx_t *)vctx;
    if (c->cd.m->bits == 4) gemm_q4_g64_slice(tid, nt, &c->cd);
    else gemm_q8_slice(tid, nt, &c->cd);
    int r0 = (Q4_D * tid) / nt;
    int r1 = (Q4_D * (tid + 1)) / nt;
    for (int b = 0; b < c->B; b++) {
        float g_sh = c->g_sh[b];
        float *o = c->out_all + (size_t)b * Q4_D;
        const float *ys = c->cd.y_all + (size_t)b * Q4_D;
        int r = r0;
#if defined(__aarch64__)
        float32x4_t vg = vdupq_n_f32(g_sh);
        for (; r + 3 < r1; r += 4) {
            vst1q_f32(o + r, vfmaq_f32(vld1q_f32(o + r), vg, vld1q_f32(ys + r)));
        }
#endif
        for (; r < r1; r++) o[r] += g_sh * ys[r];
    }
}

static void run_moe_mlp_batch_ex(q4_model_t *m, int l, const float *x_all, int B, float *out_all,
                                 const float *H_post_attn) {
    int spec_active = (g_spec_io.active && g_spec_io.layer == l);
    if (!spec_active) io_pool_wait_copy();
    ensure_batch_scratch();
    const layer_weights_t *lw = &m->layers[l];

    /* 1. Batched Router (BF16 GEMM) -> top-8 per token -> group by unique expert! */
    double tr0 = now_s();
    float logits_all[Q4_MAX_BATCH * Q4_N_EXPERTS];
    bf16_gemm_par(&m->pool, lw->mlp_gate, Q4_N_EXPERTS, Q4_D, x_all, B, logits_all);

    int exp_to_u[Q4_N_EXPERTS];
    for (int i = 0; i < Q4_N_EXPERTS; i++) exp_to_u[i] = -1;
    uniq_exp_t uexps[Q4_N_EXPERTS];
    int n_uniq = 0;

    for (int b = 0; b < B; b++) {
        float *lg = logits_all + (size_t)b * Q4_N_EXPERTS;
        float max_l = lg[0];
        for (int i = 1; i < Q4_N_EXPERTS; i++) if (lg[i] > max_l) max_l = lg[i];
        float sum_e = 0.0f;
        for (int i = 0; i < Q4_N_EXPERTS; i++) { lg[i] = expf(lg[i] - max_l); sum_e += lg[i]; }
        for (int i = 0; i < Q4_N_EXPERTS; i++) lg[i] /= sum_e;

        const int act_k = g_moe_active_k;
        const int pick_k = (g_moe_eq4 && act_k < Q4_TOP_K) ? Q4_TOP_K : act_k;
        int top_idx[Q4_TOP_K];
        float top_w[Q4_TOP_K];
        for (int k = 0; k < pick_k; k++) {
            int best = -1; float bv = -1.0f;
            for (int i = 0; i < Q4_N_EXPERTS; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
            top_idx[k] = best; top_w[k] = bv; lg[best] = -2.0f;
        }
        /* Eq. 4: normalize surviving act_k weights by full top-8 denominator (routed experts only; shared_expert untouched). */
        float wsum = 0.0f;
        for (int k = 0; k < pick_k; k++) wsum += top_w[k];
        for (int k = 0; k < act_k; k++) top_w[k] /= wsum;

        for (int k = 0; k < act_k; k++) {
            int e = top_idx[k];
            int ui = exp_to_u[e];
            if (ui < 0) {
                ui = n_uniq++;
                exp_to_u[e] = ui;
                uexps[ui].exp_id = e;
                uexps[ui].n_toks = 0;
                uexps[ui].host_ptr = NULL;
                uexps[ui].is_miss = 0;
                uexps[ui].cache_slot = -1;
            }
            int p = uexps[ui].n_toks++;
            uexps[ui].tok_idx[p]  = (uint8_t)b;
            uexps[ui].tok_rank[p] = (uint8_t)k;
            uexps[ui].tok_w[p]    = top_w[k];
        }
    }
    m->p_router_s += now_s() - tr0;

    /* 2. Tier-1 (rpcmem) + Tier-2 (Elastic Host-RAM) Resolution with 2-Hit W-TinyLFU,
     *    F2a-2: x_proxy Spec-Hit Matching, Ascending LBA Sort, Tier-1->2 Victim Demotion & Hot Tier-2->1 Promotion! */
    expert_cache_t *ec = &m->experts;
    ec->clock++;
    uint8_t *pinned = (ec->n_slots > 0) ? (uint8_t *)calloc((size_t)ec->n_slots, 1) : NULL;
    int miss_indices[Q4_N_EXPERTS];
    int n_miss = 0;
    int t2_promo_u[2], n_t2_promo = 0;
    const int has_t2 = (ec->npu_backed && ec->n_slots > ec->n_tier1);

    for (int u = 0; u < n_uniq; u++) {
        int key = l * Q4_N_EXPERTS + uexps[u].exp_id;
        if (ec_mark_seen_in_step(ec, l, uexps[u].exp_id)) {
            ec_touch_freq(ec, key, uexps[u].n_toks);
        }
        int slot = ec->key_to_slot[key];
        if (slot >= 0) {
            ec->hits += (uint64_t)uexps[u].n_toks;
            ec->slot_lru[slot] = ec->clock;
            if (pinned) pinned[slot] = 1;
            uexps[u].host_ptr = ec->slots[slot].host;
            uexps[u].cache_slot = slot;
            if (has_t2 && slot >= ec->n_tier1 && ec->key_freq && ec->key_freq[key] >= 3 && n_t2_promo < 2) {
                t2_promo_u[n_t2_promo++] = u;
            }
        } else {
            ec->misses += (uint64_t)uexps[u].n_toks;
            uexps[u].is_miss = 1;
            miss_indices[n_miss++] = u;
        }
    }

    /* Partition misses into spec_hit (already prefetched in g_spec_buf!) vs rem_miss (sorted ascending LBA order!) */
    int spec_hit_u[Q4_SPEC_MAX];
    int spec_hit_idx[Q4_SPEC_MAX];
    uint8_t *spec_hit_buf[Q4_SPEC_MAX];
    int n_spec_hits = 0;
    int spec_swap_victim[Q4_SPEC_MAX];
    int spec_swap_slot[Q4_SPEC_MAX];
    int n_spec_swaps = 0;
    int rem_indices[Q4_N_EXPERTS];
    int n_rem_miss = 0;

    int spec_nc = spec_active ? atomic_load_explicit(&g_spec_io.n_cand, memory_order_acquire) : 0;
    uint8_t spec_matched[Q4_SPEC_MAX];
    memset(spec_matched, 0, sizeof(spec_matched));
    for (int mi = 0; mi < n_miss; mi++) {
        int u = miss_indices[mi];
        int eid = uexps[u].exp_id;
        int matched = -1;
        if (spec_active) {
            for (int s = 0; s < spec_nc; s++) {
                if (g_spec_io.exp_ids[s] == eid) {
                    /* Only match if candidate was never cancelled (or already completed all 3 pieces) */
                    if (!g_spec_io.piece_mode ||
                        atomic_load_explicit(&g_spec_io.needed[s], memory_order_acquire) != 0u ||
                        (atomic_load_explicit(&g_spec_io.piece_mask[s], memory_order_acquire) & 7u) == 7u) {
                        matched = s;
                        break;
                    }
                }
            }
        }
        if (matched >= 0 && n_spec_hits < Q4_SPEC_MAX) {
            spec_matched[matched]     = 1;
            spec_hit_u[n_spec_hits]   = u;
            spec_hit_idx[n_spec_hits] = matched;
            spec_hit_buf[n_spec_hits] = g_spec_buf[matched];
            n_spec_hits++;
            m->spec_hits++;
        } else {
            rem_indices[n_rem_miss++] = u;
        }
    }
    /* Step 3 Immediate Settlement: cancel all unneeded speculative pieces RIGHT NOW before slot/NPU work! */
    if (spec_active && g_spec_io.piece_mode) {
        if (n_spec_hits == 0) {
            atomic_store_explicit(&g_spec_io.cancel, 1, memory_order_release);
        } else {
            for (int s = 0; s < spec_nc; s++) {
                if (!spec_matched[s]) {
                    atomic_store_explicit(&g_spec_io.needed[s], 0, memory_order_release);
                }
            }
        }
    }
    /* Sort remaining misses ascending by exp_id (sequential UFS 4.0 LBA reads!) */
    for (int i = 1; i < n_rem_miss; i++) {
        int ku = rem_indices[i], ke = uexps[ku].exp_id, j = i - 1;
        while (j >= 0 && uexps[rem_indices[j]].exp_id > ke) {
            rem_indices[j + 1] = rem_indices[j];
            j--;
        }
        rem_indices[j + 1] = ku;
    }

    uint8_t *temp_miss_mem = NULL;
    int temp_miss_cnt = 0;
    g_batch_dcopy.n_copies = 0;
    int n_bounce_used = 0;
    uint8_t *rem_miss_ptrs[Q4_N_EXPERTS];

    /* 2a. Assign cache slots for spec_hits (already in g_spec_buf[s] -> Phase-2 copies to cache slot, 0 bounce used!) */
    for (int si = 0; si < n_spec_hits; si++) {
        uniq_exp_t *ue = &uexps[spec_hit_u[si]];
        int key = l * Q4_N_EXPERTS + ue->exp_id;
        int cf = ec->key_freq ? (int)ec->key_freq[key] : 1;
        int has_tok0 = (ue->tok_idx[0] == 0);
        int victim = -1, to_tier2 = 0;

        if (ec->n_slots > 0 && g_batch_dcopy.n_copies < Q4_DCOPY_MAX) {
            if (has_t2) {
                if (has_tok0 || ue->n_toks >= 2 || cf >= 2) {
                    int vf1 = 999;
                    int v1 = ec_pick_victim_range(ec, 0, ec->n_tier1, pinned, NULL, 0, &vf1);
                    if (v1 >= 0 && (vf1 == 0 || cf >= vf1 + Q4_T1_ADMIT_HYST)) victim = v1;
                }
                if (victim < 0) {
                    victim = ec_pick_victim_range(ec, ec->n_tier1, ec->n_slots, pinned, NULL, 0, NULL);
                    to_tier2 = (victim >= 0);
                }
            } else if (ec->npu_backed) {
                if (!(B >= 2 && B <= 4 && !has_tok0 && ue->n_toks == 1 && cf < 2)) {
                    victim = ec_pick_victim_range(ec, 0, ec->n_slots, pinned, NULL, 0, NULL);
                }
            } else {
                victim = ec_pick_victim_range(ec, 0, ec->n_slots, pinned, NULL, 0, NULL);
                to_tier2 = (victim >= 0);
            }
        }
        if (victim >= 0) {
            uint8_t *demote_dst = NULL;
            int old_k = ec->slot_key[victim];
            if (old_k >= 0) {
                if (has_t2 && !to_tier2) {
                    int old_f = ec->key_freq ? (int)ec->key_freq[old_k] : 1;
                    int vf2 = 999;
                    int v2 = (old_f >= Q4_T1_DEMOTE_MIN) ? ec_pick_victim_range(ec, ec->n_tier1, ec->n_slots, pinned, NULL, 0, &vf2) : -1;
                    if (v2 >= 0 && (vf2 == 0 || vf2 < old_f)) {
                        if (ec->slot_key[v2] >= 0) ec->key_to_slot[ec->slot_key[v2]] = -1;
                        ec->slot_key[v2] = old_k;
                        ec->slot_lru[v2] = ec->slot_lru[victim];
                        ec->key_to_slot[old_k] = v2;
                        pinned[v2] = 1;
                        demote_dst = ec->slots[v2].host;
                    } else {
                        ec->key_to_slot[old_k] = -1;
                    }
                } else {
                    ec->key_to_slot[old_k] = -1;
                }
            }
            ec->slot_key[victim] = key;
            ec->slot_lru[victim] = ec->clock;
            ec->key_to_slot[key] = victim;
            if (!to_tier2 && ec->slot_dirty) ec->slot_dirty[victim] = 1;
            pinned[victim] = 1;
            ue->cache_slot = victim;
            if (to_tier2 && ec->npu_backed && victim >= ec->n_tier1) {
                /* O(1) zero-copy pointer swap deferred until right after spec io_pool_wait()! */
                spec_swap_victim[n_spec_swaps] = victim;
                spec_swap_slot[n_spec_swaps]   = spec_hit_idx[si];
                n_spec_swaps++;
            } else {
                int ci = g_batch_dcopy.n_copies++;
                g_batch_dcopy.dst[ci]        = ec->slots[victim].host;
                g_batch_dcopy.src[ci]        = spec_hit_buf[si];
                g_batch_dcopy.demote_dst[ci] = demote_dst;
            }
        }
        ue->host_ptr = spec_hit_buf[si]; /* Read directly from g_spec_buf in Phase-1! */
    }

    /* 2b. Assign cache slots for remaining UFS misses (rem_indices, LBA-sorted!) */
    for (int ri = 0; ri < n_rem_miss; ri++) {
        uniq_exp_t *ue = &uexps[rem_indices[ri]];
        int key = l * Q4_N_EXPERTS + ue->exp_id;
        int cf = ec->key_freq ? (int)ec->key_freq[key] : 1;
        int has_tok0 = (ue->tok_idx[0] == 0);
        int victim = -1;
        int to_tier2 = 0;

        if (ec->n_slots > 0) {
            if (has_t2) {
                if ((has_tok0 || ue->n_toks >= 2 || cf >= 2) &&
                    n_bounce_used < Q4_TOP_K && ec->direct_bounce[n_bounce_used] &&
                    g_batch_dcopy.n_copies < Q4_DCOPY_MAX) {
                    int vf1 = 999;
                    int v1 = ec_pick_victim_range(ec, 0, ec->n_tier1, pinned, NULL, 0, &vf1);
                    if (v1 >= 0 && (vf1 == 0 || cf >= vf1 + Q4_T1_ADMIT_HYST)) victim = v1;
                }
                if (victim < 0) {
                    victim = ec_pick_victim_range(ec, ec->n_tier1, ec->n_slots, pinned, NULL, 0, NULL);
                    to_tier2 = (victim >= 0);
                }
            } else if (ec->npu_backed) {
                if (B >= 2 && B <= 4 && !has_tok0 && ue->n_toks == 1 && cf < 2) {
                    victim = -1;
                } else {
                    victim = ec_pick_victim_range(ec, 0, ec->n_slots, pinned, NULL, 0, NULL);
                }
            } else {
                victim = ec_pick_victim_range(ec, 0, ec->n_slots, pinned, NULL, 0, NULL);
                to_tier2 = (victim >= 0);
            }
        }

        if (victim >= 0) {
            uint8_t *demote_dst = NULL;
            int can_dcopy = (ec->npu_backed && !to_tier2 &&
                             n_bounce_used < Q4_TOP_K && ec->direct_bounce[n_bounce_used] &&
                             g_batch_dcopy.n_copies < Q4_DCOPY_MAX);
            int old_k = ec->slot_key[victim];
            if (old_k >= 0) {
                if (has_t2 && !to_tier2 && can_dcopy) {
                    int old_f = ec->key_freq ? (int)ec->key_freq[old_k] : 1;
                    int vf2 = 999;
                    int v2 = (old_f >= Q4_T1_DEMOTE_MIN) ? ec_pick_victim_range(ec, ec->n_tier1, ec->n_slots, pinned, NULL, 0, &vf2) : -1;
                    if (v2 >= 0 && (vf2 == 0 || vf2 < old_f)) {
                        if (ec->slot_key[v2] >= 0) ec->key_to_slot[ec->slot_key[v2]] = -1;
                        ec->slot_key[v2] = old_k;
                        ec->slot_lru[v2] = ec->slot_lru[victim];
                        ec->key_to_slot[old_k] = v2;
                        pinned[v2] = 1;
                        demote_dst = ec->slots[v2].host;
                    } else {
                        ec->key_to_slot[old_k] = -1;
                    }
                } else {
                    ec->key_to_slot[old_k] = -1;
                }
            }
            ec->slot_key[victim] = key;
            ec->slot_lru[victim] = ec->clock;
            ec->key_to_slot[key] = victim;
            if (!to_tier2 && ec->slot_dirty) ec->slot_dirty[victim] = 1;
            pinned[victim] = 1;
            ue->host_ptr = ec->slots[victim].host;
            ue->cache_slot = victim;
            if (ec->npu_backed && !to_tier2) {
                if (can_dcopy) {
                    uint8_t *bnc = ec->direct_bounce[n_bounce_used++];
                    int ci = g_batch_dcopy.n_copies++;
                    g_batch_dcopy.dst[ci]        = ue->host_ptr;
                    g_batch_dcopy.src[ci]        = bnc;
                    g_batch_dcopy.demote_dst[ci] = demote_dst;
                    rem_miss_ptrs[ri] = bnc;
                } else {
                    rem_miss_ptrs[ri] = NULL;
                    temp_miss_cnt++;
                }
            } else {
                /* Tier-2 Host-RAM (or CPU pool): 4KB-aligned direct O_DIRECT target, 0 memcpy! */
                rem_miss_ptrs[ri] = ue->host_ptr;
            }
        } else {
            rem_miss_ptrs[ri] = NULL;
            temp_miss_cnt++;
        }
    }

    /* 2c. Hot Tier-2 -> Tier-1 Promotion in Phase-2 (cf >= 3, hysteresis +2, max 2/layer, read-read race-free!) */
    if (has_t2 && n_t2_promo > 0 && pinned) {
        for (int pi = 0; pi < n_t2_promo && g_batch_dcopy.n_copies < Q4_DCOPY_MAX; pi++) {
            int u = t2_promo_u[pi];
            int s2 = uexps[u].cache_slot;
            if (s2 < ec->n_tier1) continue;
            int key = l * Q4_N_EXPERTS + uexps[u].exp_id;
            int cf = ec->key_freq ? (int)ec->key_freq[key] : 0;
            int vf1 = 999;
            int v1 = ec_pick_victim_range(ec, 0, ec->n_tier1, pinned, NULL, 0, &vf1);
            if (v1 >= 0 && (vf1 == 0 || vf1 + Q4_T1_ADMIT_HYST <= cf)) {
                uint8_t *demote_dst = NULL;
                int old_k = ec->slot_key[v1];
                if (old_k >= 0) {
                    int old_f = ec->key_freq ? (int)ec->key_freq[old_k] : 1;
                    int vf2 = 999;
                    int v2 = (old_f >= Q4_T1_DEMOTE_MIN) ? ec_pick_victim_range(ec, ec->n_tier1, ec->n_slots, pinned, NULL, 0, &vf2) : -1;
                    if (v2 >= 0 && (vf2 == 0 || vf2 < old_f)) {
                        if (ec->slot_key[v2] >= 0) ec->key_to_slot[ec->slot_key[v2]] = -1;
                        ec->slot_key[v2] = old_k;
                        ec->slot_lru[v2] = ec->slot_lru[v1];
                        ec->key_to_slot[old_k] = v2;
                        pinned[v2] = 1;
                        demote_dst = ec->slots[v2].host;
                    } else {
                        ec->key_to_slot[old_k] = -1;
                    }
                }
                ec->slot_key[s2] = -1;
                ec->slot_lru[s2] = 0;
                ec->slot_key[v1] = key;
                ec->slot_lru[v1] = ec->clock;
                ec->key_to_slot[key] = v1;
                if (ec->slot_dirty) ec->slot_dirty[v1] = 1;
                pinned[v1] = 1;
                /* Note: uexps[u].host_ptr remains ec->slots[s2].host for Phase-1 read (read-read with Phase-2 copy!) */
                int ci = g_batch_dcopy.n_copies++;
                g_batch_dcopy.dst[ci]        = ec->slots[v1].host;
                g_batch_dcopy.src[ci]        = ec->slots[s2].host;
                g_batch_dcopy.demote_dst[ci] = demote_dst;
            }
        }
    }

    if (temp_miss_cnt > 0) {
        if (posix_memalign((void **)&temp_miss_mem, 4096, (size_t)temp_miss_cnt * Q4_EXPERT_STRIDE) != 0)
            temp_miss_mem = (uint8_t *)malloc((size_t)temp_miss_cnt * Q4_EXPERT_STRIDE);
        int ti = 0;
        for (int ri = 0; ri < n_rem_miss; ri++) {
            if (!rem_miss_ptrs[ri]) rem_miss_ptrs[ri] = temp_miss_mem + (size_t)(ti++) * Q4_EXPERT_STRIDE;
        }
    }
    free(pinned);

    /* 3. Quantize x_all ONCE, launch NPU (shared_expert + Tier-1 HITs) FIRST, then overlap spec_io finish + LBA-sorted rem_miss! */
    double tc0 = now_s();
    double io_exposed = 0.0, spec_wait_s = 0.0;
    xq_cpu_t xqs_small[4];
    xq_cpu_t *xqs = (B <= 4) ? xqs_small : (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    quantize_x_batch(x_all, B, Q4_D, 64, xqs);
    memset(out_all, 0, (size_t)B * Q4_D * sizeof(float));

    uniq_exp_t t2_exps[Q4_N_EXPERTS];
    int n_t2 = 0;
    int npu_launched = 0;
    int sh_on_npu = 0;

#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && ec->npu_backed && B >= 1 && B <= 4) {
        /* F2a-1: Fold 4-bit g64 shared_expert as Expert #0 + ALL deduplicated Tier-1 HITs into ONE Q4_OP_MOE_Q4_BATCH! */
        q4_moe_batch_exp_t npu_exps[Q4_MOE_BATCH_MAX_EXP];
        slot_loc_t npu_locs[Q4_MOE_BATCH_MAX_EXP];
        uint8_t    npu_dirty[Q4_MOE_BATCH_MAX_EXP];
        int        n_npu = 0, n_npu_pairs = 0, n_dirty_tx = 0;

        if (lw->sh_exp_va != 0u && lw->sh_exp_gate.group_size == 64) {
            double ts_g0 = now_s();
            float g_sh[4];
            gemm_ctx_t ce = { &lw->sh_exp_gate, x_all, xqs, NULL, B, g_sh, 0, 0 };
            if (lw->sh_exp_gate.bits == 4) gemm_q4_g64_slice(0, 1, &ce);
            else gemm_q8_slice(0, 1, &ce);
            q4_moe_batch_exp_t me;
            me.exp_va   = lw->sh_exp_va;
            me.tok_mask = (1u << B) - 1u;
            me.w[0] = me.w[1] = me.w[2] = me.w[3] = 0.0f;
            for (int b = 0; b < B; b++) me.w[b] = sigmoid_f(g_sh[b]);
            npu_exps[0]  = me;
            npu_locs[0]  = (slot_loc_t){ NULL, lw->sh_exp_va, -1, 0u };
            npu_dirty[0] = 0;
            n_npu = 1;
            n_npu_pairs = B;
            sh_on_npu = 1;
            m->p_sh_exp_s += now_s() - ts_g0;
        }

        for (int u = 0; u < n_uniq; u++) {
            if (uexps[u].is_miss) continue;
            const uniq_exp_t *ue = &uexps[u];
            int slot = ue->cache_slot;
            uint8_t is_dirty = (slot >= 0 && ec->slot_dirty) ? ec->slot_dirty[slot] : 0;
            /* Keep total dspqueue tx buffers (1 io_buf + n_dirty_tx) <= 32 (DSP rx_bufs[32] limit) */
            if (slot >= 0 && slot < ec->n_tier1 &&
                n_npu < Q4_MOE_BATCH_MAX_EXP &&
                n_npu_pairs + ue->n_toks <= Q4_MOE_BATCH_MAX_PAIRS &&
                n_dirty_tx + (int)is_dirty <= 31) {
                q4_moe_batch_exp_t me;
                me.exp_va   = ec->slots[slot].dsp_va;
                me.tok_mask = 0u;
                me.w[0] = me.w[1] = me.w[2] = me.w[3] = 0.0f;
                for (int k = 0; k < ue->n_toks; k++) {
                    int bi = ue->tok_idx[k];
                    me.tok_mask |= (1u << bi);
                    me.w[bi] = ue->tok_w[k];
                }
                npu_exps[n_npu]  = me;
                npu_locs[n_npu]  = ec->slots[slot];
                npu_dirty[n_npu] = is_dirty;
                if (is_dirty) {
                    ec->slot_dirty[slot] = 0;
                    n_dirty_tx++;
                }
                n_npu++;
                n_npu_pairs += ue->n_toks;
            } else {
                t2_exps[n_t2++] = *ue;
            }
        }
        if (n_npu > 0) {
            npu_run_moe_batch_submit(&m->npu, B, n_npu, npu_exps, npu_locs, npu_dirty, x_all);
            npu_launched = 1;
        }
    } else
#endif
    {
        for (int u = 0; u < n_uniq; u++) {
            if (!uexps[u].is_miss) t2_exps[n_t2++] = uexps[u];
        }
    }

    /* Wait for in-flight x_proxy spec_io ONLY if we have spec_hits, rem_miss, or Phase-2 copies! */
    if (spec_active && (n_spec_hits > 0 || n_rem_miss > 0 || g_batch_dcopy.n_copies > 0)) {
        double tsw0 = now_s();
        io_pool_wait();
        spec_wait_s = now_s() - tsw0;
        g_spec_io.active = 0;
    } else if (spec_active) {
        /* 0-miss warm layer: cancel remaining unstarted spec_io chunks immediately so UFS + io_pool drain fast! */
        atomic_store_explicit(&g_spec_io.cancel, 1, memory_order_release);
        g_spec_io.active = 0;
    }

    /* O(1) zero-copy pointer swap for Tier-2 spec_hits (safe now that spec_io completed and all pieces landed!) */
    for (int sw = 0; sw < n_spec_swaps; sw++) {
        int v = spec_swap_victim[sw];
        int s = spec_swap_slot[sw];
        int ok = g_spec_io.piece_mode
            ? ((atomic_load_explicit(&g_spec_io.piece_mask[s], memory_order_acquire) & 7u) == 7u)
            : (atomic_load_explicit(&g_spec_io.remaining[s], memory_order_acquire) == 0);
        if (ok) {
            uint8_t *old_t2 = ec->slots[v].host;
            ec->slots[v].host = g_spec_buf[s];
            g_spec_buf[s]     = old_t2;
        }
    }

    /* Append already-ready spec_hits into t2_exps so 8 Oryon cores compute them IMMEDIATELY while io_pool fetches rem_miss! */
    for (int si = 0; si < n_spec_hits; si++) {
        t2_exps[n_t2++] = uexps[spec_hit_u[si]];
    }

    if (n_rem_miss > 0) {
        int pm = q4_io_coord_enabled();
        g_f1a_io.ec         = ec;
        g_f1a_io.layer      = l;
        g_f1a_io.uexps      = uexps;
        g_f1a_io.indices    = rem_indices;
        g_f1a_io.miss_ptrs  = rem_miss_ptrs;
        g_f1a_io.n_indices  = n_rem_miss;
        g_f1a_io.piece_mode = pm;
        atomic_init(&g_f1a_io.next_io, 0);
        const uint8_t miss_parts = pm ? 3u : (uint8_t)expert_read_parts(n_rem_miss);
        for (int j = 0; j < n_rem_miss; j++) {
            atomic_init(&g_f1a_io.remaining[j], miss_parts);
            atomic_init(&g_f1a_io.piece_mask[j], 0);
        }
        if (g_batch_dcopy.n_copies > 0) {
            io_pool_start_raw2(batch_miss_pure_io_worker, batch_miss_deferred_copy_worker, &g_f1a_io);
        } else {
            io_pool_start_raw(batch_miss_pure_io_worker, &g_f1a_io);
        }
    } else if (g_batch_dcopy.n_copies > 0) {
        /* All misses were spec_hits or Tier-2 promotions -> run async Phase-2 copy only! */
        io_pool_start_raw2(NULL, batch_miss_deferred_copy_worker, NULL);
    } else if (q4_l1_lookahead_enabled() && n_spec_hits == 0 && H_post_attn && l >= 1 && l + 1 < Q4_LAYERS &&
               g_spec_p > 0 && B >= 1 && B <= 4) {
        /* Step 3 Stall-Time L+1 Lookahead: warm layer has 0 UFS misses & 0 copies -> launch L+1 prefetch NOW
         * while NPU computes Tier-1 HITs + CPU computes Tier-2 HITs (doubles prefetch shadow window)! */
        x_proxy_prefetch_start(m, l + 1, H_post_attn, B);
    }

    /* 4. Fused 2-barrier zero-malloc shared_expert(B) across all 8 Oryon cores (skipped when folded into NPU!) */
    if (!sh_on_npu) {
        double ts0 = now_s();
        if (B <= 4 && (lw->sh_gate.bits == 4 || lw->sh_gate.bits == 8) &&
            (lw->sh_down.bits == 4 || lw->sh_down.bits == 8) &&
            (lw->sh_exp_gate.bits == 4 || lw->sh_exp_gate.bits == 8) &&
            lw->sh_exp_gate.group_size == 64) {
            float sg_s[4 * Q4_MOE_INTER], su_s[4 * Q4_MOE_INTER], ysh_s[4 * Q4_D], g_sh[4];
            xq_cpu_t xqs_sh_buf[4], xq_h[4];
            const xq_cpu_t *xqs_in = xqs;
            if (lw->sh_gate.group_size != 64) {
                quantize_x_batch(x_all, B, Q4_D, lw->sh_gate.group_size, xqs_sh_buf);
                xqs_in = xqs_sh_buf;
            }
            xpack_t pk_in, pk_h;
            memset(&pk_in, 0, sizeof(pk_in));
            memset(&pk_h, 0, sizeof(pk_h));
#if defined(__ARM_FEATURE_MATMUL_INT8)
            int8_t xp_in[2 * Q4_D * 2], xp_h[2 * Q4_MOE_INTER * 2];
            float  sc_in[2 * 32 * 2], sx_in[2 * 32 * 2], sc_h[2 * 8 * 2], sx_h[2 * 8 * 2];
            if (B >= 2 && lw->sh_gate.bits == 4 && lw->sh_gate.group_size == 64) {
                pack_xq_pairs(xqs_in, B, Q4_D, 64, xp_in, sc_in, sx_in, &pk_in);
            }
#endif
            sh_exp_gu_ctx_t gu_ctx = {
                { &lw->sh_gate,     x_all, xqs_in, pk_in.xp ? &pk_in : NULL, B, sg_s, 0, 0 },
                { &lw->sh_up,       x_all, xqs_in, pk_in.xp ? &pk_in : NULL, B, su_s, 0, 0 },
                { &lw->sh_exp_gate, x_all, xqs,    NULL,                     B, g_sh, 0, 0 },
                sg_s, su_s, g_sh, B
            };
            cpu_pool_run(&m->pool, sh_exp_gu_worker, &gu_ctx);

            quantize_x_batch(sg_s, B, Q4_MOE_INTER, lw->sh_down.group_size, xq_h);
#if defined(__ARM_FEATURE_MATMUL_INT8)
            if (B >= 2 && lw->sh_down.bits == 4 && lw->sh_down.group_size == 64) {
                pack_xq_pairs(xq_h, B, Q4_MOE_INTER, 64, xp_h, sc_h, sx_h, &pk_h);
            }
#endif
            sh_exp_down_ctx_t dn_ctx = {
                { &lw->sh_down, sg_s, xq_h, pk_h.xp ? &pk_h : NULL, B, ysh_s, 0, 0 },
                g_sh, out_all, B
            };
            cpu_pool_run(&m->pool, sh_exp_down_worker, &dn_ctx);
        } else {
            float *sg   = (float *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
            float *su   = (float *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
            float *y_sh = (float *)malloc((size_t)B * Q4_D * sizeof(float));
            float g_raw[Q4_MAX_BATCH];
            if (lw->sh_gate.group_size == 64) {
                qmat_gemm_cpu_preq(&m->pool, &lw->sh_gate, x_all, xqs, B, sg);
                qmat_gemm_cpu_preq(&m->pool, &lw->sh_up,   x_all, xqs, B, su);
            } else {
                qmat_gemm_cpu(&m->pool, &lw->sh_gate, x_all, B, sg);
                qmat_gemm_cpu(&m->pool, &lw->sh_up,   x_all, B, su);
            }
#if defined(__aarch64__)
            for (int i = 0; i < B * Q4_MOE_INTER; i += 4) {
                vst1q_f32(sg + i, vmulq_f32(fast_siluq_f32(vld1q_f32(sg + i)), vld1q_f32(su + i)));
            }
#else
            for (int i = 0; i < B * Q4_MOE_INTER; i++) sg[i] = silu_f(sg[i]) * su[i];
#endif
            qmat_gemm_cpu(&m->pool, &lw->sh_down, sg, B, y_sh);
            qmat_gemm_cpu_preq(&m->pool, &lw->sh_exp_gate, x_all, xqs, B, g_raw);
            for (int b = 0; b < B; b++) {
                float g_sh = sigmoid_f(g_raw[b]);
                float *o = out_all + (size_t)b * Q4_D;
                const float *ys = y_sh + (size_t)b * Q4_D;
#if defined(__aarch64__)
                float32x4_t vg = vdupq_n_f32(g_sh);
                for (int d = 0; d < Q4_D; d += 8) {
                    vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     vg, vld1q_f32(ys + d)));
                    vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vg, vld1q_f32(ys + d + 4)));
                }
#else
                for (int d = 0; d < Q4_D; d++) o[d] += g_sh * ys[d];
#endif
            }
            free(sg); free(su); free(y_sh);
        }
        m->p_sh_exp_s += now_s() - ts0;
    }

    /* 5. Run Tier-2 Host-RAM HITs + spec_hits + ready rem_miss on single 8-thread cpu_pool! */
    if (n_t2 > 0 || n_rem_miss > 0) {
        double tw0 = now_s();
        float *y_rank = (B <= 4)
            ? g_y_cpu_tls
            : (float *)calloc((size_t)Q4_TOP_K * (size_t)B * Q4_D, sizeof(float));
        if (B <= 4) memset(y_rank, 0, (size_t)Q4_TOP_K * (size_t)B * Q4_D * sizeof(float));
        f1a_cpu_moe_ctx_t cw;
        cw.t2_exps      = t2_exps;
        cw.n_t2         = n_t2;
        cw.uexps        = uexps;
        cw.miss_indices = rem_indices;
        cw.miss_ptrs    = rem_miss_ptrs;
        cw.n_miss       = n_rem_miss;
        cw.io           = &g_f1a_io;
        cw.x_all        = x_all;
        cw.xqs          = xqs;
        cw.B            = B;
        cw.t0_io_wait_s = 0.0;
        cw.y_tls        = y_rank;
        atomic_init(&cw.next_t2, 0);
        atomic_init(&cw.miss_done, 0);
        for (int j = 0; j < n_rem_miss; j++) atomic_init(&cw.miss_claimed[j], 0);
        cpu_pool_run(&m->pool, f1a_cpu_moe_worker, &cw);
        /* Deterministic rank-ordered reduction across r = 0..Q4_TOP_K-1 (0-ULP repeat variance) */
        for (int r = 0; r < Q4_TOP_K; r++) {
            const float *yr = y_rank + (size_t)r * (size_t)B * Q4_D;
            for (int i = 0; i < B * Q4_D; i++) out_all[i] += yr[i];
        }
        if (B > 4) free(y_rank);
        double io_tail = 0.0;
        if (n_rem_miss > 0) {
            double tiw0 = now_s();
            io_pool_wait(); /* Wait for Phase-1 pure IO; Phase-2 Tier-1/2 memcpy runs async in background! */
            io_tail = now_s() - tiw0;
        }
        double tw_dt = now_s() - tw0;
        double iow = spec_wait_s + cw.t0_io_wait_s + io_tail;
        if (iow > tw_dt + spec_wait_s) iow = tw_dt + spec_wait_s;
        double t2c = (tw_dt + spec_wait_s) - iow;
        if (t2c < 0.0) t2c = 0.0;
        m->p_moe_io_wait_s += iow;
        m->p_moe_t2_comp_s += t2c;
        if (n_rem_miss > 0 || spec_wait_s > 0.0) {
            io_exposed = (n_rem_miss > 0) ? (tw_dt + spec_wait_s) : spec_wait_s;
            ec->io_time_s += io_exposed;
        }
    } else if (spec_wait_s > 0.0) {
        m->p_moe_io_wait_s += spec_wait_s;
        io_exposed = spec_wait_s;
        ec->io_time_s += spec_wait_s;
    }

#ifdef Q4_HAS_HEXAGON_NPU
    if (npu_launched) {
        double tn0 = now_s();
        float y_npu[4 * Q4_D];
        npu_run_moe_batch_finish(&m->npu, B, y_npu);
        m->p_moe_npu_s += now_s() - tn0;
        for (int i = 0; i < B * Q4_D; i++) out_all[i] += y_npu[i];
    }
#else
    (void)npu_launched;
#endif

    /* Sync any Tier-1 overflow misses that staged in temp_miss_mem (rare: only if >8 Tier-1 misses in 1 batch) */
    if (temp_miss_mem) {
        for (int ri = 0; ri < n_rem_miss; ri++) {
            const uniq_exp_t *ue = &uexps[rem_indices[ri]];
            if (ue->cache_slot >= 0 && ec->npu_backed && ue->cache_slot < ec->n_tier1 &&
                rem_miss_ptrs[ri] >= temp_miss_mem &&
                rem_miss_ptrs[ri] < temp_miss_mem + (size_t)temp_miss_cnt * Q4_EXPERT_STRIDE) {
                memcpy(ue->host_ptr, rem_miss_ptrs[ri], Q4_EXPERT_STRIDE);
            }
        }
        free(temp_miss_mem);
    }
    if (B > 4) free(xqs);
    m->moe_compute_s += (now_s() - tc0) - io_exposed;
}

static void run_moe_mlp_batch(q4_model_t *m, int l, const float *x_all, int B, float *out_all) {
    run_moe_mlp_batch_ex(m, l, x_all, B, out_all, NULL);
}

/* ---------------- Full Batched Forward Pass (B = 1..32) ----------------
 * logits_out_all : NULL (skip lm_head, e.g. non-final prefill chunks),
 *                  OR float[B * Q4_VOCAB] if logits_all_tokens==1 (MTP verify),
 *                  OR float[Q4_VOCAB]     if logits_all_tokens==0 (only last token's logits!)
 * H_out_all      : optional float[B * Q4_CD] (saves final 4-stream H for MTP draft head!)
 * sn             : optional checkpoint buffer for O(1) MTP rollback
 */
static inline const float *q4_vis_lookup(const q4_vis_inject_t *vis_arr, int n_vis, int gi) {
    if (!vis_arr || n_vis <= 0) return NULL;
    for (int k = 0; k < n_vis; k++) {
        const q4_vis_inject_t *v = &vis_arr[k];
        if (v->emb && v->n_vis > 0 && gi >= v->start_idx && gi < v->start_idx + v->n_vis) {
            return v->emb + (size_t)(gi - v->start_idx) * Q4_D;
        }
    }
    return NULL;
}

/* Fill exact 3D MRoPE positions for slice [slice_start .. slice_start+slice_len-1] across 1..N sorted images.
 * Returns total cumulative rope_delta adjustment sum_k(max(gh_k, gw_k) - n_vis_k). */
static inline int q4_fill_pos3d_multi(int (*pos3d)[3], int n_ids, int slice_start, int slice_len,
                                      int base_rpos, const q4_vis_inject_t *vis_arr, int n_vis) {
    int r_cursor = base_rpos;
    int prev_end = 0;
    int delta_add = 0;
    int slice_end = slice_start + slice_len;
    for (int k = 0; k < n_vis; k++) {
        const q4_vis_inject_t *v = &vis_arr[k];
        if (!v->emb || v->n_vis <= 0) continue;
        int vs = v->start_idx;
        int ve = vs + v->n_vis;
        if (vs > prev_end) {
            int i0 = (prev_end > slice_start) ? prev_end : slice_start;
            int i1 = (vs < slice_end) ? vs : slice_end;
            for (int i = i0; i < i1; i++) {
                int r = r_cursor + (i - prev_end);
                pos3d[i - slice_start][0] = r;
                pos3d[i - slice_start][1] = r;
                pos3d[i - slice_start][2] = r;
            }
            r_cursor += (vs - prev_end);
        }
        int img_base = r_cursor;
        int i0 = (vs > slice_start) ? vs : slice_start;
        int i1 = (ve < slice_end) ? ve : slice_end;
        for (int i = i0; i < i1; i++) {
            int j = i - vs;
            pos3d[i - slice_start][0] = img_base;
            pos3d[i - slice_start][1] = img_base + (j / v->gw);
            pos3d[i - slice_start][2] = img_base + (j % v->gw);
        }
        int max_hw = (v->gh > v->gw) ? v->gh : v->gw;
        r_cursor += max_hw;
        delta_add += (max_hw - v->n_vis);
        prev_end = ve;
    }
    if (prev_end < n_ids) {
        int i0 = (prev_end > slice_start) ? prev_end : slice_start;
        int i1 = (n_ids < slice_end) ? n_ids : slice_end;
        for (int i = i0; i < i1; i++) {
            int r = r_cursor + (i - prev_end);
            pos3d[i - slice_start][0] = r;
            pos3d[i - slice_start][1] = r;
            pos3d[i - slice_start][2] = r;
        }
    }
    return delta_add;
}

static inline int q4_vis_has_any(const q4_vis_inject_t *vis_arr, int n_vis) {
    if (!vis_arr || n_vis <= 0) return 0;
    for (int k = 0; k < n_vis; k++) {
        if (vis_arr[k].emb && vis_arr[k].n_vis > 0) return 1;
    }
    return 0;
}

static void q4_forward_batch_ex(q4_model_t *m, const int32_t *toks, int B,
                                const q4_vis_inject_t *vis_arr, int n_vis, const int (*pos3d)[3],
                                float *logits_out, int logits_all_tokens,
                                float *H_out_all, q4_mtp_snaps_t *sn) {
    int has_vis = q4_vis_has_any(vis_arr, n_vis);
    if (B == 1 && !H_out_all && !sn && !has_vis && !pos3d) {
        q4_forward_token(m, toks[0], logits_out, 0);
        return;
    }
    m->has_top48 = 0;
    ec_step_reset_seen(&m->experts);
    memset(m->loop.last_batch_passes, 0, sizeof(m->loop.last_batch_passes));

    if (B <= 4) ple_prefetch_start_batch(m, toks, B);

    f2a_dec_scr_t *ds = (B <= 4) ? ensure_dec_scratch() : NULL;
    float *H_all    = ds ? ds->H_all    : (float *)malloc((size_t)B * Q4_CD * sizeof(float));
    float *Hn_all   = ds ? ds->Hn_all   : (float *)malloc((size_t)B * Q4_CD * sizeof(float));
    float *x_in_all = ds ? ds->x_in_all : (float *)malloc((size_t)B * Q4_D  * sizeof(float));
    float *y_sub    = ds ? ds->y_sub    : (float *)malloc((size_t)B * Q4_D  * sizeof(float));
    float inj_all[Q4_MAX_BATCH * Q4_C];

    for (int b = 0; b < B; b++) {
        float e[Q4_D];
        const float *ve = has_vis ? q4_vis_lookup(vis_arr, n_vis, b) : NULL;
        if (ve) {
            memcpy(e, ve, Q4_D * sizeof(float));
        } else {
            lookup_embed(m, toks[b], e);
        }
        for (int s = 0; s < Q4_C; s++) memcpy(H_all + (size_t)b * Q4_CD + s * Q4_D, e, Q4_D * sizeof(float));
    }

    const int use_loop_b = (m->loop.loaded && m->loop.mode != Q4_LOOP_OFF &&
                            B >= 2 && B <= 4 && !has_vis && !pos3d && sn != NULL);
    float loop_anchor[4 * Q4_CD];
    float pre_qsa_pending[Q4LP_MAX_MIXERS][Q4_QSA_BLOCK][Q4_QSA_HD];
    int   pre_qsa_pos3d[Q4LP_MAX_MIXERS][3];
    int   core_qsa_fi[Q4LP_MAX_MIXERS];
    int   n_core_qsa = 0;
    if (use_loop_b) {
        for (int l = m->loop.core_start; l < m->loop.core_end; l++) {
            if (m->layers[l].is_full_attn && n_core_qsa < Q4LP_MAX_MIXERS) {
                core_qsa_fi[n_core_qsa++] = m->layers[l].fa_idx;
            }
        }
    }

    for (int l = 0; l < Q4_LAYERS; l++) {
        if (l == 1) run_ple_engram_batch(m, toks, B, H_all, sn);
        if (use_loop_b && l == m->loop.core_start) {
            memcpy(loop_anchor, H_all, (size_t)B * Q4_CD * sizeof(float));
            for (int cl = m->loop.core_start; cl < m->loop.core_end; cl++) {
                if (!m->layers[cl].is_full_attn) {
                    memcpy(m->loop.pre_la_conv[cl], m->state.la_conv[cl], (size_t)3 * Q4_LA_QKV_DIM * sizeof(float));
                }
            }
            for (int qi = 0; qi < n_core_qsa; qi++) {
                int fi = core_qsa_fi[qi];
                memcpy(pre_qsa_pending[qi], m->state.qsa_pending_k[fi], sizeof(pre_qsa_pending[qi]));
                memcpy(pre_qsa_pos3d[qi], m->state.qsa_blk_pos3d[fi], sizeof(pre_qsa_pos3d[qi]));
            }
        }

        double td0 = now_s();
        double th0 = td0;
#ifdef Q4_HAS_HEXAGON_NPU
        if (l >= 1 && g_spec_p > 0 && m->npu.enabled && m->npu.dense_npu && B >= 2 && B <= 4 &&
            m->layers[l].attn_hc.down.w_va && m->layers[l].attn_hc.down.bits == 4 &&
            m->layers[l].attn_hc.up.w_va && m->layers[l].attn_hc.up.bits == 4 &&
            m->layers[l].attn_hc.inject.w_va) {
            /* F2a-2: Run x_proxy router + launch QD=4 speculative UFS prefetch FOR FREE inside NPU attn_hc shadow! */
            for (int b = 0; b < B; b++) {
                rmsnorm_0centered(H_all + (size_t)b * Q4_CD, m->layers[l].attn_hc.hc_norm, Q4_CD, Q4_D, Hn_all + (size_t)b * Q4_CD);
            }
            npu_submit_hc_collapse_batch(&m->npu, &m->layers[l].attn_hc, Hn_all, B, 1);
            x_proxy_prefetch_start(m, l, H_all, B);
            npu_finish_hc_collapse_batch(&m->npu, B, x_in_all, inj_all);
        } else
#endif
        {
            hc_collapse_batch(m, &m->layers[l].attn_hc, H_all, B, Hn_all, x_in_all, inj_all);
            if (l >= 1 && g_spec_p > 0 && B >= 2 && B <= 4) x_proxy_prefetch_start(m, l, H_all, B);
        }
        m->p_hc_s += now_s() - th0;
        if (!m->layers[l].is_full_attn) run_linear_attn_batch(m, l, x_in_all, B, y_sub, sn);
        else run_full_attn_batch_ex(m, l, x_in_all, B, m->state.pos, pos3d, y_sub, sn);

        for (int b = 0; b < B; b++) {
            float *Hb = H_all + (size_t)b * Q4_CD;
            const float *yb = y_sub + (size_t)b * Q4_D;
            for (int s = 0; s < Q4_C; s++) {
                float w = inj_all[b * Q4_C + s];
                float *Hs = Hb + s * Q4_D;
#if defined(__aarch64__)
                float32x4_t vw = vdupq_n_f32(w);
                for (int d = 0; d < Q4_D; d += 8) {
                    vst1q_f32(Hs + d,     vfmaq_f32(vld1q_f32(Hs + d),     vw, vld1q_f32(yb + d)));
                    vst1q_f32(Hs + d + 4, vfmaq_f32(vld1q_f32(Hs + d + 4), vw, vld1q_f32(yb + d + 4)));
                }
#else
                for (int d = 0; d < Q4_D; d++) Hs[d] += w * yb[d];
#endif
            }
        }

        th0 = now_s();
        uint32_t sh_pre_va = 0u;
#ifdef Q4_HAS_HEXAGON_NPU
        {
            static int s_sh_ovl = -1;
            if (s_sh_ovl < 0) {
                const char *ev = getenv("Q4_SH_OVERLAP");
                s_sh_ovl = (ev && atoi(ev) == 0) ? 0 : 1;
            }
            if (s_sh_ovl && m->npu.enabled && m->npu.dense_npu && m->experts.npu_backed &&
                m->layers[l].sh_exp_va != 0u && m->layers[l].sh_exp_gate.group_size == 64 &&
                B >= 2 && B <= 4) {
                sh_pre_va = m->layers[l].sh_exp_va;
            }
        }
#endif
        hc_collapse_batch_ex(m, &m->layers[l].mlp_hc, H_all, B, Hn_all, x_in_all, inj_all, sh_pre_va);
        m->p_hc_s += now_s() - th0;
        m->dense_compute_s += now_s() - td0;

        run_moe_mlp_batch_ex(m, l, x_in_all, B, y_sub, (!use_loop_b && l >= 1) ? H_all : NULL);

        for (int b = 0; b < B; b++) {
            float *Hb = H_all + (size_t)b * Q4_CD;
            const float *yb = y_sub + (size_t)b * Q4_D;
            for (int s = 0; s < Q4_C; s++) {
                float w = inj_all[b * Q4_C + s];
                float *Hs = Hb + s * Q4_D;
#if defined(__aarch64__)
                float32x4_t vw = vdupq_n_f32(w);
                for (int d = 0; d < Q4_D; d += 8) {
                    vst1q_f32(Hs + d,     vfmaq_f32(vld1q_f32(Hs + d),     vw, vld1q_f32(yb + d)));
                    vst1q_f32(Hs + d + 4, vfmaq_f32(vld1q_f32(Hs + d + 4), vw, vld1q_f32(yb + d + 4)));
                }
#else
                for (int d = 0; d < Q4_D; d++) Hs[d] += w * yb[d];
#endif
            }
        }

        /* 0-ULP Bit-Exact commit_p1 Core Extra Passes for MTP verify (B=2..4) at L27 exit! */
        if (use_loop_b && l == m->loop.core_end - 1) {
            q4_loop_t *lp = &m->loop;
            const int cs = lp->core_start, ce = lp->core_end;
            float syn1_b[4];
            int need_extra[4] = {0, 0, 0, 0}, any_extra = 0;
            for (int b = 0; b < B; b++) {
                syn1_b[b] = q4_loop_syndrome_l27(H_all + (size_t)b * Q4_CD, lp->hc_count, lp->hidden_size);
                need_extra[b] = (lp->mode == Q4_LOOP_AUTO) ? (syn1_b[b] > lp->tau_p1) : 1;
                if (need_extra[b]) any_extra = 1;
            }
            if (!any_extra) {
                for (int b = 0; b < B; b++) {
                    lp->last_batch_passes[b] = 1;
                    if (m->loop_syn_log) {
                        fprintf(stderr, "  [LOOP pos=%d] T=1 syn1=%.6f syn2=-1.000000\n",
                                m->state.pos + b, syn1_b[b]);
                    }
                }
            } else {
                const int orig_pos = m->state.pos;
                const int max_passes = (lp->mode == Q4_LOOP_T2) ? 2 : lp->num_passes;
                q4_loop_qsa_tok_snap_t p1_qsa_all[4][Q4LP_MAX_MIXERS];
                float p1_qsa_pending_end[Q4LP_MAX_MIXERS][Q4_QSA_BLOCK][Q4_QSA_HD];
                int   p1_qsa_pos3d_end[Q4LP_MAX_MIXERS][3];
                for (int b = 0; b < B; b++) {
                    for (int qi = 0; qi < n_core_qsa; qi++) {
                        q4_loop_qsa_snap_save(&m->state, core_qsa_fi[qi], orig_pos + b, &p1_qsa_all[b][qi]);
                    }
                }
                for (int qi = 0; qi < n_core_qsa; qi++) {
                    int fi = core_qsa_fi[qi];
                    memcpy(p1_qsa_pending_end[qi], m->state.qsa_pending_k[fi], sizeof(p1_qsa_pending_end[qi]));
                    memcpy(p1_qsa_pos3d_end[qi], m->state.qsa_blk_pos3d[fi], sizeof(p1_qsa_pos3d_end[qi]));
                }

                /* Batched commit_p1 Core Extra Passes (B_act >= 2 uses full NPU GEMM/MoE-batch + x_proxy UFS prefetch!) */
                float s_0_all[4 * Q4_CD], s_prev_all[4 * Q4_CD], H_act[4 * Q4_CD];
                memcpy(s_0_all, H_all, (size_t)B * Q4_CD * sizeof(float));
                memcpy(s_prev_all, H_all, (size_t)B * Q4_CD * sizeof(float));

                int act_b[4], n_act = 0;
                for (int b = 0; b < B; b++) {
                    if (!need_extra[b]) {
                        lp->last_batch_passes[b] = 1;
                        if (m->loop_syn_log) {
                            fprintf(stderr, "  [LOOP pos=%d] T=1 syn1=%.6f syn2=-1.000000\n",
                                    orig_pos + b, syn1_b[b]);
                        }
                    } else {
                        act_b[n_act++] = b;
                    }
                }

                int replayed_b = -1;
                float syn2_b[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
                int cl_to_qi[Q4_LAYERS];
                for (int i = 0; i < Q4_LAYERS; i++) cl_to_qi[i] = -1;
                for (int qi = 0; qi < n_core_qsa; qi++) {
                    for (int cl = cs; cl < ce; cl++) {
                        if (m->layers[cl].is_full_attn && m->layers[cl].fa_idx == core_qsa_fi[qi]) {
                            cl_to_qi[cl] = qi;
                        }
                    }
                }

                for (int p = 1; p < max_passes && n_act > 0; p++) {
                    if (n_act == 1) {
                        int b = act_b[0];
                        float *Hb = H_all + (size_t)b * Q4_CD;
                        const float *anc_b = loop_anchor + (size_t)b * Q4_CD;
                        float *sp_b = s_prev_all + (size_t)b * Q4_CD;
                        if (b > 0 && replayed_b != b) {
                            la_replay_core_ctx_t rc = { lp->pre_la_S, m->layers, sn, cs, ce, b };
                            cpu_pool_run(&m->pool, la_replay_core_worker, &rc);
                            replayed_b = b;
                        }
                        m->state.pos = orig_pos + b;
                        for (int qi = 0; qi < n_core_qsa; qi++) {
                            int fi = core_qsa_fi[qi];
                            if (b == 0) {
                                memcpy(m->state.qsa_pending_k[fi], pre_qsa_pending[qi], sizeof(pre_qsa_pending[qi]));
                                memcpy(m->state.qsa_blk_pos3d[fi], pre_qsa_pos3d[qi], sizeof(pre_qsa_pos3d[qi]));
                            } else {
                                memcpy(m->state.qsa_pending_k[fi], sn->qsa_pending_k[b - 1][fi], sizeof(m->state.qsa_pending_k[fi]));
                                memcpy(m->state.qsa_blk_pos3d[fi], sn->qsa_blk_pos3d[b - 1][fi], sizeof(m->state.qsa_blk_pos3d[fi]));
                            }
                        }
                        double ts0 = now_s();
                        q4_loop_workspace_entry(&m->pool, lp, p, anc_b, sp_b, Hb);
                        lp->stat_sidecar_s += now_s() - ts0;
                        float tmp_Hn[Q4_CD], tmp_x[Q4_D], tmp_y[Q4_D], tmp_inj[Q4_C];
                        for (int cl = cs; cl < ce; cl++) {
                            if (lp->layer_to_mixer[cl] >= 0) {
                                double tm0 = now_s();
                                q4_loop_mixer(&m->pool, lp, p, cl, Hb, sp_b);
                                lp->stat_sidecar_s += now_s() - tm0;
                            }
                            const float *cv_b = (b == 0) ? lp->pre_la_conv[cl] : sn->la_conv[b - 1][cl];
                            const q4_state_f16_t *S_b = (b == 0) ? sn->la_S_prev[cl] : lp->pre_la_S[cl];
                            q4_run_layer_tok_ex(m, cl, Hb, tmp_Hn, tmp_x, tmp_y, tmp_inj, 2, cv_b, S_b);
                        }
                        for (int qi = 0; qi < n_core_qsa; qi++) {
                            q4_loop_qsa_snap_restore(&m->state, &p1_qsa_all[b][qi]);
                        }
                        memcpy(sp_b, Hb, Q4_CD * sizeof(float));
                    } else {
                        /* n_act >= 2: Full Batched NPU + Deduplicated MoE + x_proxy Speculative UFS Prefetch! */
                        for (int k = 0; k < n_act; k++) {
                            int b = act_b[k];
                            double ts0 = now_s();
                            q4_loop_workspace_entry(&m->pool, lp, p,
                                                    loop_anchor + (size_t)b * Q4_CD,
                                                    s_prev_all + (size_t)b * Q4_CD,
                                                    H_act + (size_t)k * Q4_CD);
                            lp->stat_sidecar_s += now_s() - ts0;
                        }
                        for (int cl = cs; cl < ce; cl++) {
                            if (lp->layer_to_mixer[cl] >= 0) {
                                double tm0 = now_s();
                                for (int k = 0; k < n_act; k++) {
                                    q4_loop_mixer(&m->pool, lp, p, cl,
                                                  H_act + (size_t)k * Q4_CD,
                                                  s_prev_all + (size_t)act_b[k] * Q4_CD);
                                }
                                lp->stat_sidecar_s += now_s() - tm0;
                            }
                            double td0 = now_s();
                            double th0 = td0;
#ifdef Q4_HAS_HEXAGON_NPU
                            if (g_spec_p > 0 && m->npu.enabled && m->npu.dense_npu &&
                                m->layers[cl].attn_hc.down.w_va && m->layers[cl].attn_hc.down.bits == 4 &&
                                m->layers[cl].attn_hc.up.w_va && m->layers[cl].attn_hc.up.bits == 4 &&
                                m->layers[cl].attn_hc.inject.w_va) {
                                for (int k = 0; k < n_act; k++) {
                                    rmsnorm_0centered(H_act + (size_t)k * Q4_CD, m->layers[cl].attn_hc.hc_norm,
                                                      Q4_CD, Q4_D, Hn_all + (size_t)k * Q4_CD);
                                }
                                npu_submit_hc_collapse_batch(&m->npu, &m->layers[cl].attn_hc, Hn_all, n_act, 1);
                                x_proxy_prefetch_start(m, cl, H_act, n_act);
                                npu_finish_hc_collapse_batch(&m->npu, n_act, x_in_all, inj_all);
                            } else
#endif
                            {
                                hc_collapse_batch(m, &m->layers[cl].attn_hc, H_act, n_act, Hn_all, x_in_all, inj_all);
                                if (g_spec_p > 0) x_proxy_prefetch_start(m, cl, H_act, n_act);
                            }
                            m->p_hc_s += now_s() - th0;

                            if (!m->layers[cl].is_full_attn) {
                                run_linear_attn_batch_loop_p1(m, cl, x_in_all, n_act, act_b, sn, y_sub);
                            } else {
                                int qi = cl_to_qi[cl];
                                run_full_attn_batch_loop_p1(m, cl, x_in_all, n_act, orig_pos, act_b,
                                                            pre_qsa_pending[qi], pre_qsa_pos3d[qi],
                                                            sn, p1_qsa_all, qi, y_sub);
                            }
                            for (int k = 0; k < n_act; k++) {
                                float *Hk = H_act + (size_t)k * Q4_CD;
                                const float *yk = y_sub + (size_t)k * Q4_D;
                                for (int s = 0; s < Q4_C; s++) {
                                    float w = inj_all[k * Q4_C + s];
                                    float *Hs = Hk + s * Q4_D;
#if defined(__aarch64__)
                                    float32x4_t vw = vdupq_n_f32(w);
                                    for (int d = 0; d < Q4_D; d += 8) {
                                        vst1q_f32(Hs + d,     vfmaq_f32(vld1q_f32(Hs + d),     vw, vld1q_f32(yk + d)));
                                        vst1q_f32(Hs + d + 4, vfmaq_f32(vld1q_f32(Hs + d + 4), vw, vld1q_f32(yk + d + 4)));
                                    }
#else
                                    for (int d = 0; d < Q4_D; d++) Hs[d] += w * yk[d];
#endif
                                }
                            }
                            th0 = now_s();
                            uint32_t sh_pre_va_lp = 0u;
#ifdef Q4_HAS_HEXAGON_NPU
                            {
                                static int s_sh_ovl_lp = -1;
                                if (s_sh_ovl_lp < 0) {
                                    const char *ev = getenv("Q4_SH_OVERLAP");
                                    s_sh_ovl_lp = (ev && atoi(ev) == 0) ? 0 : 1;
                                }
                                if (s_sh_ovl_lp && m->npu.enabled && m->npu.dense_npu && m->experts.npu_backed &&
                                    m->layers[cl].sh_exp_va != 0u && m->layers[cl].sh_exp_gate.group_size == 64 &&
                                    n_act >= 2 && n_act <= 4) {
                                    sh_pre_va_lp = m->layers[cl].sh_exp_va;
                                }
                            }
#endif
                            hc_collapse_batch_ex(m, &m->layers[cl].mlp_hc, H_act, n_act, Hn_all, x_in_all, inj_all, sh_pre_va_lp);
                            m->p_hc_s += now_s() - th0;
                            m->dense_compute_s += now_s() - td0;

                            run_moe_mlp_batch(m, cl, x_in_all, n_act, y_sub);

                            for (int k = 0; k < n_act; k++) {
                                float *Hk = H_act + (size_t)k * Q4_CD;
                                const float *yk = y_sub + (size_t)k * Q4_D;
                                for (int s = 0; s < Q4_C; s++) {
                                    float w = inj_all[k * Q4_C + s];
                                    float *Hs = Hk + s * Q4_D;
#if defined(__aarch64__)
                                    float32x4_t vw = vdupq_n_f32(w);
                                    for (int d = 0; d < Q4_D; d += 8) {
                                        vst1q_f32(Hs + d,     vfmaq_f32(vld1q_f32(Hs + d),     vw, vld1q_f32(yk + d)));
                                        vst1q_f32(Hs + d + 4, vfmaq_f32(vld1q_f32(Hs + d + 4), vw, vld1q_f32(yk + d + 4)));
                                    }
#else
                                    for (int d = 0; d < Q4_D; d++) Hs[d] += w * yk[d];
#endif
                                }
                            }
                        }
                        for (int k = 0; k < n_act; k++) {
                            int b = act_b[k];
                            memcpy(H_all + (size_t)b * Q4_CD, H_act + (size_t)k * Q4_CD, Q4_CD * sizeof(float));
                            memcpy(s_prev_all + (size_t)b * Q4_CD, H_act + (size_t)k * Q4_CD, Q4_CD * sizeof(float));
                        }
                    }

                    /* Per-token early exit after Pass 1 (or finalize on last pass) */
                    int next_act[4], n_next = 0;
                    for (int k = 0; k < n_act; k++) {
                        int b = act_b[k];
                        float *Hb = H_all + (size_t)b * Q4_CD;
                        int done_tok = (p == max_passes - 1);
                        if (lp->mode == Q4_LOOP_AUTO && p == 1) {
                            syn2_b[b] = q4_loop_syndrome_l27(Hb, lp->hc_count, lp->hidden_size);
                            if (syn2_b[b] <= lp->tau_p2) done_tok = 1;
                        }
                        if (done_tok) {
                            if (lp->loop_cd_omega > 0.0f) {
                                q4_loop_apply_cd(lp, Hb, s_0_all + (size_t)b * Q4_CD, lp->loop_cd_omega);
                            }
                            lp->last_batch_passes[b] = (uint8_t)(p + 1);
                            if (m->loop_syn_log) {
                                fprintf(stderr, "  [LOOP pos=%d] T=%d syn1=%.6f syn2=%.6f\n",
                                        orig_pos + b, p + 1, syn1_b[b], syn2_b[b]);
                            }
                        } else {
                            next_act[n_next++] = b;
                        }
                    }
                    n_act = n_next;
                    for (int k = 0; k < n_act; k++) act_b[k] = next_act[k];
                }
                m->state.pos = orig_pos;
                for (int qi = 0; qi < n_core_qsa; qi++) {
                    int fi = core_qsa_fi[qi];
                    memcpy(m->state.qsa_pending_k[fi], p1_qsa_pending_end[qi], sizeof(p1_qsa_pending_end[qi]));
                    memcpy(m->state.qsa_blk_pos3d[fi], p1_qsa_pos3d_end[qi], sizeof(p1_qsa_pos3d_end[qi]));
                }
            }
        }
    }

    m->state.pos += B;
    if (H_out_all) memcpy(H_out_all, H_all, (size_t)B * Q4_CD * sizeof(float));

    if (logits_out) {
        if (logits_all_tokens) {
            hc_collapse_batch(m, &m->final_hc, H_all, B, Hn_all, x_in_all, NULL);
            double tl0 = now_s();
            run_lm_head_batch(m, x_in_all, B, logits_out);
            m->lm_head_s += now_s() - tl0;
        } else {
            float x_final[Q4_D];
            hc_collapse(m, &m->final_hc, H_all + (size_t)(B - 1) * Q4_CD, Hn_all, x_final, NULL);
            double tl0 = now_s();
            run_lm_head(m, x_final, logits_out);
            m->lm_head_s += now_s() - tl0;
        }
    }

    if (!ds) { free(H_all); free(Hn_all); free(x_in_all); free(y_sub); }
}

static void q4_forward_batch(q4_model_t *m, const int32_t *toks, int B,
                             float *logits_out, int logits_all_tokens,
                             float *H_out_all, q4_mtp_snaps_t *sn) {
    q4_forward_batch_ex(m, toks, B, NULL, 0, NULL, logits_out, logits_all_tokens, H_out_all, sn);
}

/* ---------------- Layer-Outer Macro-Batch Prefill (F3-2: Adaptive M=2048, 0-y_tls Slab Lock + Dual-Chip MoE!) ----------------
 * Eliminates UFS 4.0 cache thrashing on long prompts (2K-128K tokens):
 * Each layer's <=256 active experts are read from UFS AT MOST ONCE in ascending LBA order!
 * Zero y_tls RAM (slab spinlocks over 64-tok slabs), Hexagon v79 steals Tier-1 experts from front while 8 Oryon cores
 * drain UFS/Tier-2 + steal small-batch Tier-1 experts from back! */
#define Q4_PREFILL_MACRO_LO 1024
#define Q4_PREFILL_MACRO_HI 2048
#define Q4_MOE_SLAB_SHIFT   6
#define Q4_MOE_MAX_SLABS    ((Q4_PREFILL_MACRO_HI + (1 << Q4_MOE_SLAB_SHIFT) - 1) >> Q4_MOE_SLAB_SHIFT)

typedef struct {
    int exp_id;
    int n_toks;
    int cap;
    uint16_t *tok_idx;
    float    *tok_w;
    uint8_t  *cached_ptr; /* non-NULL if already in RAM cache */
    int       cache_slot; /* >=0 if already resident in Tier-1/Tier-2 */
    int       warm_slot;  /* >=0: empty Tier-1/Tier-2 slot to populate at 0 extra UFS reads! */
} macro_exp_t;

typedef struct {
    atomic_flag lock;
    char pad[64 - sizeof(atomic_flag)];
} q4_slab_lock_t;

typedef struct {
    q4_model_t *m;
    expert_cache_t *ec;
    int layer;
    macro_exp_t *exps;
    int n_exps;
    int *cpu_jobs;
    int  n_cpu_jobs;
    int *t1_jobs;
    int  n_t1_jobs;
    const float *x_all;
    const xq_cpu_t *xqs;
    float *out_all;
    int M;
    _Atomic uint64_t cpu_ht;             /* lo32 = head (CPU steals front LBA), hi32 = tail (NPU steals back!) */
    _Atomic uint64_t t1_ht;              /* lo32 = head (NPU steals front), hi32 = tail (CPU steals back) */
    q4_slab_lock_t slab_locks[Q4_MOE_MAX_SLABS];
    uint8_t *local_bufs[MAX_CPU_THREADS]; /* 4KB-aligned O_DIRECT scratch, reused across all 40 layers! */
    int qx_flushed;
} macro_moe_ctx_t;

static inline int steal_t1_front(_Atomic uint64_t *ht) {
    uint64_t cur = atomic_load_explicit(ht, memory_order_relaxed);
    for (;;) {
        uint32_t h = (uint32_t)cur, t = (uint32_t)(cur >> 32);
        if (h >= t) return -1;
        uint64_t nxt = ((uint64_t)t << 32) | (uint64_t)(h + 1u);
        if (atomic_compare_exchange_weak_explicit(ht, &cur, nxt, memory_order_acq_rel, memory_order_relaxed))
            return (int)h;
    }
}

static inline int steal_t1_back(_Atomic uint64_t *ht) {
    uint64_t cur = atomic_load_explicit(ht, memory_order_relaxed);
    for (;;) {
        uint32_t h = (uint32_t)cur, t = (uint32_t)(cur >> 32);
        if (h >= t) return -1;
        uint64_t nxt = ((uint64_t)(t - 1u) << 32) | (uint64_t)h;
        if (atomic_compare_exchange_weak_explicit(ht, &cur, nxt, memory_order_acq_rel, memory_order_relaxed))
            return (int)(t - 1u);
    }
}

/* Scatter yd_all[0..nt_e-1] into out_all with per-64-token-slab spinlocks (tok_idx is sorted ascending!) */
static inline void macro_scatter_slabs(macro_moe_ctx_t *w, const uint16_t *tok_idx, const float *tok_w,
                                       const float *yd_all, int nt_e) {
    int k = 0;
    while (k < nt_e) {
        int slab = (int)(tok_idx[k] >> Q4_MOE_SLAB_SHIFT);
        int k_end = k + 1;
        while (k_end < nt_e && (int)(tok_idx[k_end] >> Q4_MOE_SLAB_SHIFT) == slab) k_end++;

        while (atomic_flag_test_and_set_explicit(&w->slab_locks[slab].lock, memory_order_acquire)) {
#if defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#endif
        }
        for (int j = k; j < k_end; j++) {
            int bi = tok_idx[j];
            float rw = tok_w[j];
            float *dst = w->out_all + (size_t)bi * Q4_D;
            const float *src = yd_all + (size_t)j * Q4_D;
#if defined(__aarch64__)
            float32x4_t vw = vdupq_n_f32(rw);
            for (int d = 0; d < Q4_D; d += 8) {
                vst1q_f32(dst + d,     vfmaq_f32(vld1q_f32(dst + d),     vw, vld1q_f32(src + d)));
                vst1q_f32(dst + d + 4, vfmaq_f32(vld1q_f32(dst + d + 4), vw, vld1q_f32(src + d + 4)));
            }
#else
            for (int d = 0; d < Q4_D; d++) dst[d] += rw * src[d];
#endif
        }
        atomic_flag_clear_explicit(&w->slab_locks[slab].lock, memory_order_release);
        k = k_end;
    }
}

#ifdef Q4_HAS_HEXAGON_NPU
#define Q4_MISS_QX_OFF (4u * 1024u * 1024u) /* [4 MiB .. 8.5 MiB) inside 15 MiB ec->miss_buf -> 0 extra rpcmem! */

typedef struct {
    const xq_cpu_t *xqs;
    q4_moe_qx_t *qx_out;
    int M;
} deinterleave_qx_ctx_t;

static void deinterleave_qx_worker(int tid, int nt, void *vctx) {
    const deinterleave_qx_ctx_t *c = (const deinterleave_qx_ctx_t *)vctx;
    int b0 = (c->M * tid) / nt;
    int b1 = (c->M * (tid + 1)) / nt;
    for (int b = b0; b < b1; b++) {
        const xq_cpu_t *xq = &c->xqs[b];
        q4_moe_qx_t *dst = &c->qx_out[b];
        for (int g = 0; g < 32; g++) {
            const int8_t *src = xq->q + g * 64;
            int8_t *ev = dst->xev + g * 32;
            int8_t *od = dst->xod + g * 32;
#if defined(__aarch64__)
            int8x16_t a0 = vld1q_s8(src +  0), b0v = vld1q_s8(src + 16);
            int8x16_t a1 = vld1q_s8(src + 32), b1v = vld1q_s8(src + 48);
            vst1q_s8(ev +  0, vuzp1q_s8(a0, b0v));
            vst1q_s8(od +  0, vuzp2q_s8(a0, b0v));
            vst1q_s8(ev + 16, vuzp1q_s8(a1, b1v));
            vst1q_s8(od + 16, vuzp2q_s8(a1, b1v));
#else
            for (int i = 0; i < 32; i++) { ev[i] = src[2 * i]; od[i] = src[2 * i + 1]; }
#endif
        }
        memcpy(dst->xsc, xq->sc, 32 * sizeof(float));
        memcpy(dst->xsx, xq->sx, 32 * sizeof(float));
    }
}

typedef struct {
    int active;
    int io_slot;
    int nt_e;
    const uint16_t *tok_idx;
    const float    *tok_w;
} npu_mm_inflight_t;

static void npu_macro_pread_expert(expert_cache_t *ec, int fd, int key, uint8_t *dst_buf) {
    off_t off = (off_t)key * (off_t)Q4_EXPERT_STRIDE;
    size_t done = 0;
    while (done < Q4_EXPERT_STRIDE) {
        ssize_t r = pread(fd, dst_buf + done, Q4_EXPERT_STRIDE - done, off + (off_t)done);
        if (r <= 0) {
            if (ec->fd_normal >= 0 && fd != ec->fd_normal) {
                done = 0;
                while (done < Q4_EXPERT_STRIDE) {
                    ssize_t r2 = pread(ec->fd_normal, dst_buf + done, Q4_EXPERT_STRIDE - done, off + (off_t)done);
                    if (r2 <= 0) { fprintf(stderr, "FATAL: npu macro pread errno=%d\n", errno); exit(1); }
                    done += (size_t)r2;
                }
                break;
            }
            fprintf(stderr, "FATAL: npu macro pread errno=%d\n", errno); exit(1);
        }
        done += (size_t)r;
    }
}

/* F4-1: Ping-pong pipelined NPU Macro-MoE using layer-once pre-quantized qx_va (128 B tok_idx dispatch!)
 * Overlaps previous slice's slab scatter + next cold expert pread/memcpy behind Hexagon v79 execution! */
static void *npu_macro_moe_thread(void *arg) {
    macro_moe_ctx_t *w = (macro_moe_ctx_t *)arg;
    npu_ctx_t *npu = &w->m->npu;
    expert_cache_t *ec = w->ec;
    int fd = (ec->fd_direct >= 0) ? ec->fd_direct : ec->fd_normal;
    uint8_t *bnc = ec->direct_bounce[0];
    const int use_qx = (ec->miss_buf != NULL && ec->miss_va != 0u && w->M <= Q4_PREFILL_MACRO_HI);
    const uint32_t qx_bytes = (uint32_t)w->M * (uint32_t)sizeof(q4_moe_qx_t);
    int qx_need_flush = use_qx;
    int cur_io = 0, cur_miss = 0;
    npu_mm_inflight_t inf = { 0, 0, 0, NULL, NULL };

    for (;;) {
        const macro_exp_t *ue = NULL;
        uint32_t exp_va = 0u, flush_fd = 0u, flush_off = 0u;
        int need_flush = 0;

        int pos = steal_t1_front(&w->t1_ht);
        if (pos >= 0) {
            ue = &w->exps[w->t1_jobs[pos]];
            int sl = ue->cache_slot;
            slot_loc_t loc = ec->slots[sl];
            exp_va = loc.dsp_va;
            if (ec->slot_dirty && ec->slot_dirty[sl]) {
                need_flush = 1;
                flush_fd   = (uint32_t)loc.fd;
                flush_off  = loc.chunk_off;
                ec->slot_dirty[sl] = 0;
            }
        } else if (ec->miss_buf && ec->miss_va && bnc) {
            int cpos = steal_t1_back(&w->cpu_ht);
            if (cpos < 0) break;
            ue = &w->exps[w->cpu_jobs[cpos]];
            uint32_t m_off = (cur_miss == 0) ? 0u : (uint32_t)Q4_EXPERT_STRIDE;
            if (ue->cached_ptr) {
                memcpy(ec->miss_buf + m_off, ue->cached_ptr, Q4_EXPERT_STRIDE);
                exp_va = ec->miss_va + m_off; flush_fd = (uint32_t)ec->miss_fd; flush_off = m_off;
                need_flush = 1;
                cur_miss ^= 1;
            } else {
                int key = w->layer * Q4_N_EXPERTS + ue->exp_id;
                int ws = ue->warm_slot;
                if (ws >= 0 && ws < ec->n_tier1 && ec->slots[ws].dsp_va != 0u) {
                    npu_macro_pread_expert(ec, fd, key, bnc);
                    memcpy(ec->slots[ws].host, bnc, Q4_EXPERT_STRIDE);
                    exp_va    = ec->slots[ws].dsp_va;
                    flush_fd  = (uint32_t)ec->slots[ws].fd;
                    flush_off = ec->slots[ws].chunk_off;
                    need_flush = 1;
                    if (ec->slot_dirty) ec->slot_dirty[ws] = 0;
                } else if (ws >= ec->n_tier1 && ws < ec->n_slots) {
                    npu_macro_pread_expert(ec, fd, key, ec->slots[ws].host);
                    memcpy(ec->miss_buf + m_off, ec->slots[ws].host, Q4_EXPERT_STRIDE);
                    exp_va = ec->miss_va + m_off; flush_fd = (uint32_t)ec->miss_fd; flush_off = m_off;
                    need_flush = 1;
                    cur_miss ^= 1;
                } else {
                    npu_macro_pread_expert(ec, fd, key, bnc);
                    memcpy(ec->miss_buf + m_off, bnc, Q4_EXPERT_STRIDE);
                    exp_va = ec->miss_va + m_off; flush_fd = (uint32_t)ec->miss_fd; flush_off = m_off;
                    need_flush = 1;
                    cur_miss ^= 1;
                }
            }
        } else {
            break;
        }

        for (int t0 = 0; t0 < ue->n_toks; t0 += Q4_GEMM_L_MAX_B) {
            int nt_e = ue->n_toks - t0;
            if (nt_e > Q4_GEMM_L_MAX_B) nt_e = Q4_GEMM_L_MAX_B;

            uint32_t y_off = (cur_io == 0) ? 0u : 524288u;
            uint32_t x_off, x_bytes;
            if (use_qx) {
                x_off   = (cur_io == 0) ? 1048576u : 1048704u;
                x_bytes = 128u;
                memcpy(npu->io_buf + x_off, ue->tok_idx + t0, (size_t)nt_e * sizeof(uint16_t));
            } else {
                x_off   = (cur_io == 0) ? 1048576u : 1572864u;
                x_bytes = (uint32_t)nt_e * Q4_D * 4u;
                float *x_dst = (float *)(npu->io_buf + x_off);
                for (int k = 0; k < nt_e; k++) {
                    memcpy(x_dst + (size_t)k * Q4_D, w->x_all + (size_t)ue->tok_idx[t0 + k] * Q4_D, Q4_D * sizeof(float));
                }
            }

            q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.moe_macro.op     = Q4_OP_MOE_Q4_MACRO;
            cmd.moe_macro.exp_va = exp_va;
            cmd.moe_macro.batch  = (uint32_t)nt_e;
            cmd.moe_macro.x_off  = x_off;
            cmd.moe_macro.y_off  = y_off;
            cmd.moe_macro.qx_va  = use_qx ? (ec->miss_va + Q4_MISS_QX_OFF) : 0u;

            struct q4_dq_buffer txb[3];
            uint32_t n_txb = 0;
            txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)npu->io_fd, x_bytes, x_off,
                                                  Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            if (qx_need_flush) {
                txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)ec->miss_fd, qx_bytes, Q4_MISS_QX_OFF,
                                                      Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                qx_need_flush = 0;
                w->qx_flushed = 1;
            }
            if (need_flush) {
                txb[n_txb++] = (struct q4_dq_buffer){ flush_fd, Q4_EXPERT_STRIDE, flush_off,
                                                      Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                need_flush = 0;
            }

            npu_mm_inflight_t done = inf;
            if (done.active) {
                q4_npu_resp_t r = npu_dq_wait(npu);
                g_npu_mm_dsp_s += (double)r.dsp_us * 1e-6;
                g_npu_mm_toks  += (uint64_t)done.nt_e;
            }

            npu_dq_submit(npu, &cmd, txb, n_txb);
            inf.active  = 1;
            inf.io_slot = cur_io;
            inf.nt_e    = nt_e;
            inf.tok_idx = ue->tok_idx + t0;
            inf.tok_w   = ue->tok_w + t0;
            cur_io ^= 1;

            if (done.active) {
                uint32_t prev_y = (done.io_slot == 0) ? 0u : 524288u;
                macro_scatter_slabs(w, done.tok_idx, done.tok_w, (const float *)(npu->io_buf + prev_y), done.nt_e);
            }
        }
        g_npu_mm_exps++;
    }

    if (inf.active) {
        q4_npu_resp_t r = npu_dq_wait(npu);
        g_npu_mm_dsp_s += (double)r.dsp_us * 1e-6;
        g_npu_mm_toks  += (uint64_t)inf.nt_e;
        uint32_t prev_y = (inf.io_slot == 0) ? 0u : 524288u;
        macro_scatter_slabs(w, inf.tok_idx, inf.tok_w, (const float *)(npu->io_buf + prev_y), inf.nt_e);
    }
    return NULL;
}
#endif

typedef struct {
    float *H_all;
    const float *y_all;
    const float *inj_all;
    const uint16_t *hc_norm;
    float *Hn_out;
    int B;
} inject_res_rmsnorm_ctx_t;

/* F4-2: L2-hot fused residual inject + next-HC RMSNorm in ONE pass over B<=128 tokens (saves 7.68 GB DRAM/2K!) */
static void inject_res_rmsnorm_worker(int tid, int nt, void *vctx) {
    const inject_res_rmsnorm_ctx_t *c = (const inject_res_rmsnorm_ctx_t *)vctx;
    int b0 = (c->B * tid) / nt, b1 = (c->B * (tid + 1)) / nt;
    for (int b = b0; b < b1; b++) {
        float *Hb = c->H_all + (size_t)b * Q4_CD;
        const float *yb = c->y_all + (size_t)b * Q4_D;
        for (int s = 0; s < Q4_C; s++) {
            float w = c->inj_all[(size_t)b * Q4_C + s];
            float *Hs = Hb + s * Q4_D;
#if defined(__aarch64__)
            float32x4_t vw = vdupq_n_f32(w);
            for (int d = 0; d < Q4_D; d += 8) {
                vst1q_f32(Hs + d,     vfmaq_f32(vld1q_f32(Hs + d),     vw, vld1q_f32(yb + d)));
                vst1q_f32(Hs + d + 4, vfmaq_f32(vld1q_f32(Hs + d + 4), vw, vld1q_f32(yb + d + 4)));
            }
#else
            for (int d = 0; d < Q4_D; d++) Hs[d] += w * yb[d];
#endif
        }
        rmsnorm_0centered(Hb, c->hc_norm, Q4_CD, Q4_D, c->Hn_out + (size_t)b * Q4_CD);
    }
}

typedef struct {
    float *H_all;
    const float *y_all;
    const float *inj_all;
    int M;
} inject_res_ctx_t;

static void inject_res_worker(int tid, int nt, void *vctx) {
    const inject_res_ctx_t *c = (const inject_res_ctx_t *)vctx;
    int b0 = (c->M * tid) / nt, b1 = (c->M * (tid + 1)) / nt;
    for (int b = b0; b < b1; b++) {
        float *Hb = c->H_all + (size_t)b * Q4_CD;
        const float *yb = c->y_all + (size_t)b * Q4_D;
        for (int s = 0; s < Q4_C; s++) {
            float w = c->inj_all[(size_t)b * Q4_C + s];
            float *Hs = Hb + s * Q4_D;
#if defined(__aarch64__)
            float32x4_t vw = vdupq_n_f32(w);
            for (int d = 0; d < Q4_D; d += 8) {
                vst1q_f32(Hs + d,     vfmaq_f32(vld1q_f32(Hs + d),     vw, vld1q_f32(yb + d)));
                vst1q_f32(Hs + d + 4, vfmaq_f32(vld1q_f32(Hs + d + 4), vw, vld1q_f32(yb + d + 4)));
            }
#else
            for (int d = 0; d < Q4_D; d++) Hs[d] += w * yb[d];
#endif
        }
    }
}

static void macro_moe_worker(int tid, int nt, void *vctx) {
    (void)nt;
    macro_moe_ctx_t *w = (macro_moe_ctx_t *)vctx;
    expert_cache_t *ec = w->ec;

    int fd = (ec->fd_direct >= 0) ? ec->fd_direct : ec->fd_normal;
    uint8_t *local_buf = w->local_bufs[tid];
    if (!local_buf) return;

    float    *x_sub  = (float    *)malloc(Q4_MAX_BATCH * Q4_D * sizeof(float));
    xq_cpu_t *xq_sub = (xq_cpu_t *)malloc(Q4_MAX_BATCH * sizeof(xq_cpu_t));
    float    *fg_all = (float    *)malloc(Q4_MAX_BATCH * Q4_MOE_INTER * sizeof(float));
    float    *fu_all = (float    *)malloc(Q4_MAX_BATCH * Q4_MOE_INTER * sizeof(float));
    xq_cpu_t *xq_h   = (xq_cpu_t *)malloc(Q4_MAX_BATCH * sizeof(xq_cpu_t));
    float    *yd_all = (float    *)malloc(Q4_MAX_BATCH * Q4_D * sizeof(float));
#if defined(__ARM_FEATURE_MATMUL_INT8)
    int8_t *xp_in  = (int8_t *)malloc((Q4_MAX_BATCH / 2) * Q4_D * 2);
    float  *sc_in  = (float  *)malloc((Q4_MAX_BATCH / 2) * (Q4_D / 64) * 2 * sizeof(float));
    float  *sx_in  = (float  *)malloc((Q4_MAX_BATCH / 2) * (Q4_D / 64) * 2 * sizeof(float));
    int8_t *xp_h   = (int8_t *)malloc((Q4_MAX_BATCH / 2) * Q4_MOE_INTER * 2);
    float  *sc_h   = (float  *)malloc((Q4_MAX_BATCH / 2) * (Q4_MOE_INTER / 64) * 2 * sizeof(float));
    float  *sx_h   = (float  *)malloc((Q4_MAX_BATCH / 2) * (Q4_MOE_INTER / 64) * 2 * sizeof(float));
#endif

    for (;;) {
        int ui = -1;
        int cidx = steal_t1_front(&w->cpu_ht);
        if (cidx >= 0) {
            ui = w->cpu_jobs[cidx];
        } else {
            int tpos = steal_t1_back(&w->t1_ht);
            if (tpos < 0) break;
            ui = w->t1_jobs[tpos];
        }
        const macro_exp_t *ue = &w->exps[ui];
        const uint8_t *ep = ue->cached_ptr;

        if (!ep) {
            /* Stream this expert ONCE from UFS 4.0 in ascending LBA order!
             * If warming an empty Tier-2 Host-RAM slot (4KB-aligned), O_DIRECT reads STRAIGHT into it (0 memcpy!). */
            int key = w->layer * Q4_N_EXPERTS + ue->exp_id;
            off_t off = (off_t)key * (off_t)Q4_EXPERT_STRIDE;
            int ws = ue->warm_slot;
            int direct_t2 = (ws >= 0 && (!ec->npu_backed || ws >= ec->n_tier1));
            uint8_t *rd_buf = direct_t2 ? ec->slots[ws].host : local_buf;
            size_t done = 0;
            while (done < Q4_EXPERT_STRIDE) {
                ssize_t r = pread(fd, rd_buf + done, Q4_EXPERT_STRIDE - done, off + (off_t)done);
                if (r <= 0) {
                    if (ec->fd_normal >= 0 && fd != ec->fd_normal) {
                        done = 0;
                        while (done < Q4_EXPERT_STRIDE) {
                            ssize_t r2 = pread(ec->fd_normal, rd_buf + done, Q4_EXPERT_STRIDE - done, off + (off_t)done);
                            if (r2 <= 0) { fprintf(stderr, "FATAL: macro pread errno=%d\n", errno); exit(1); }
                            done += (size_t)r2;
                        }
                        break;
                    }
                    fprintf(stderr, "FATAL: macro pread errno=%d\n", errno); exit(1);
                }
                done += (size_t)r;
            }
            if (ws >= 0 && !direct_t2) {
                memcpy(ec->slots[ws].host, rd_buf, Q4_EXPERT_STRIDE);
            }
            ep = rd_buf;
        }

        qmat_t mg = { (const uint32_t *)ep, (const uint16_t *)(ep + Q4_EXPERT_PROJ_W),
                      (const uint16_t *)(ep + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_MOE_INTER, Q4_D, 4, 64 };
        const uint8_t *eu = ep + Q4_EXPERT_ONE;
        qmat_t mu = { (const uint32_t *)eu, (const uint16_t *)(eu + Q4_EXPERT_PROJ_W),
                      (const uint16_t *)(eu + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_MOE_INTER, Q4_D, 4, 64 };
        const uint8_t *ed = ep + 2 * Q4_EXPERT_ONE;
        qmat_t md = { (const uint32_t *)ed, (const uint16_t *)(ed + Q4_EXPERT_PROJ_W),
                      (const uint16_t *)(ed + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S), 0,0,0, Q4_D, Q4_MOE_INTER, 4, 64 };

        /* Compute ALL assigned tokens for this expert in <=32-token slices while weights are L2-hot! */
        for (int t0 = 0; t0 < ue->n_toks; t0 += Q4_MAX_BATCH) {
            int nt_e = ue->n_toks - t0;
            if (nt_e > Q4_MAX_BATCH) nt_e = Q4_MAX_BATCH;
            for (int k = 0; k < nt_e; k++) {
                int bi = ue->tok_idx[t0 + k];
                memcpy(x_sub + (size_t)k * Q4_D, w->x_all + (size_t)bi * Q4_D, Q4_D * sizeof(float));
                xq_sub[k] = w->xqs[bi];
            }
            xpack_t pk_in; memset(&pk_in, 0, sizeof(pk_in));
#if defined(__ARM_FEATURE_MATMUL_INT8)
            if (nt_e >= 2) pack_xq_pairs(xq_sub, nt_e, Q4_D, 64, xp_in, sc_in, sx_in, &pk_in);
#endif
            gemm_ctx_t cg = { &mg, x_sub, xq_sub, pk_in.xp ? &pk_in : NULL, nt_e, fg_all, 0, 0 };
            gemm_ctx_t cu = { &mu, x_sub, xq_sub, pk_in.xp ? &pk_in : NULL, nt_e, fu_all, 0, 0 };
            gemm_q4_g64_slice(0, 1, &cg);
            gemm_q4_g64_slice(0, 1, &cu);
#if defined(__aarch64__)
            for (int i = 0; i < nt_e * Q4_MOE_INTER; i += 4) {
                vst1q_f32(fg_all + i, vmulq_f32(fast_siluq_f32(vld1q_f32(fg_all + i)), vld1q_f32(fu_all + i)));
            }
#else
            for (int i = 0; i < nt_e * Q4_MOE_INTER; i++) fg_all[i] = silu_f(fg_all[i]) * fu_all[i];
#endif
            quantize_x_batch(fg_all, nt_e, Q4_MOE_INTER, 64, xq_h);
            xpack_t pk_h; memset(&pk_h, 0, sizeof(pk_h));
#if defined(__ARM_FEATURE_MATMUL_INT8)
            if (nt_e >= 2) pack_xq_pairs(xq_h, nt_e, Q4_MOE_INTER, 64, xp_h, sc_h, sx_h, &pk_h);
#endif
            gemm_ctx_t cd = { &md, fg_all, xq_h, pk_h.xp ? &pk_h : NULL, nt_e, yd_all, 0, 0 };
            gemm_q4_g64_slice(0, 1, &cd);

            macro_scatter_slabs(w, ue->tok_idx + t0, ue->tok_w + t0, yd_all, nt_e);
        }
    }

#if defined(__ARM_FEATURE_MATMUL_INT8)
    free(xp_in); free(sc_in); free(sx_in); free(xp_h); free(sc_h); free(sx_h);
#endif
    free(x_sub); free(xq_sub); free(fg_all); free(fu_all); free(xq_h); free(yd_all);
}

static void run_moe_mlp_macro(q4_model_t *m, int l, const float *x_all, int M, float *out_all,
                              uint8_t **local_bufs) {
    io_pool_wait_copy();
    const layer_weights_t *lw = &m->layers[l];

    macro_exp_t exps[Q4_N_EXPERTS];
    int exp_to_u[Q4_N_EXPERTS];
    for (int i = 0; i < Q4_N_EXPERTS; i++) exp_to_u[i] = -1;
    int n_exps = 0;

    /* 1. Route all M tokens in micro-batches of 32 */
    float logits_mb[Q4_MAX_BATCH * Q4_N_EXPERTS];
    for (int b0 = 0; b0 < M; b0 += Q4_MAX_BATCH) {
        int B = M - b0; if (B > Q4_MAX_BATCH) B = Q4_MAX_BATCH;
        bf16_gemm_par(&m->pool, lw->mlp_gate, Q4_N_EXPERTS, Q4_D, x_all + (size_t)b0 * Q4_D, B, logits_mb);
        for (int b = 0; b < B; b++) {
            float *lg = logits_mb + (size_t)b * Q4_N_EXPERTS;
            float max_l = lg[0];
            for (int i = 1; i < Q4_N_EXPERTS; i++) if (lg[i] > max_l) max_l = lg[i];
            float sum_e = 0.0f;
            for (int i = 0; i < Q4_N_EXPERTS; i++) { lg[i] = expf(lg[i] - max_l); sum_e += lg[i]; }
            for (int i = 0; i < Q4_N_EXPERTS; i++) lg[i] /= sum_e;

            int top_idx[Q4_TOP_K];
            float top_w[Q4_TOP_K];
            for (int k = 0; k < Q4_TOP_K; k++) {
                int best = -1; float bv = -1.0f;
                for (int i = 0; i < Q4_N_EXPERTS; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
                top_idx[k] = best; top_w[k] = bv; lg[best] = -2.0f;
            }
            float wsum = 0.0f;
            for (int k = 0; k < Q4_TOP_K; k++) wsum += top_w[k];
            for (int k = 0; k < Q4_TOP_K; k++) top_w[k] /= wsum;

            for (int k = 0; k < Q4_TOP_K; k++) {
                int e = top_idx[k];
                int ui = exp_to_u[e];
                if (ui < 0) {
                    ui = n_exps++;
                    exp_to_u[e] = ui;
                    exps[ui].exp_id = e;
                    exps[ui].n_toks = 0;
                    exps[ui].cap = 32;
                    exps[ui].tok_idx = (uint16_t *)malloc(32 * sizeof(uint16_t));
                    exps[ui].tok_w   = (float    *)malloc(32 * sizeof(float));
                    int slot = m->experts.key_to_slot[l * Q4_N_EXPERTS + e];
                    exps[ui].cached_ptr = (slot >= 0) ? m->experts.slots[slot].host : NULL;
                    exps[ui].cache_slot = slot;
                    exps[ui].warm_slot = -1;
                }
                if (exps[ui].n_toks == exps[ui].cap) {
                    exps[ui].cap *= 2;
                    exps[ui].tok_idx = (uint16_t *)realloc(exps[ui].tok_idx, (size_t)exps[ui].cap * sizeof(uint16_t));
                    exps[ui].tok_w   = (float    *)realloc(exps[ui].tok_w,   (size_t)exps[ui].cap * sizeof(float));
                }
                int p = exps[ui].n_toks++;
                exps[ui].tok_idx[p] = (uint16_t)(b0 + b);
                exps[ui].tok_w[p]   = top_w[k];
            }
        }
    }

    /* Sort active experts ascending by exp_id for sequential UFS 4.0 LBA streaming! */
    for (int i = 1; i < n_exps; i++) {
        macro_exp_t tmp = exps[i];
        int j = i - 1;
        while (j >= 0 && exps[j].exp_id > tmp.exp_id) {
            exps[j + 1] = exps[j];
            j--;
        }
        exps[j + 1] = tmp;
    }

    /* 1b. Zero-cost prefill cache warming: fill empty Tier-1 / Tier-2 slots evenly across 40 layers
     * with the highest-frequency uncached experts from this prefill (0 extra UFS reads!) */
    expert_cache_t *ec = &m->experts;
    if (ec->n_slots > 0) {
        ec->clock++;
        int empty_t1[64], n_et1 = 0;
        int empty_t2[64], n_et2 = 0;
        int q_t1 = (ec->n_tier1 > 0) ? ((ec->n_tier1 + Q4_LAYERS - 1) / Q4_LAYERS) : 0;
        int n_t2_tot = ec->n_slots - ec->n_tier1;
        int q_t2 = (n_t2_tot > 0) ? ((n_t2_tot + Q4_LAYERS - 1) / Q4_LAYERS) : 0;
        if (q_t1 > 64) q_t1 = 64;
        if (q_t2 > 64) q_t2 = 64;
        for (int s = 0; s < ec->n_tier1 && n_et1 < q_t1; s++) {
            if (ec->slot_key[s] < 0) empty_t1[n_et1++] = s;
        }
        for (int s = ec->n_tier1; s < ec->n_slots && n_et2 < q_t2; s++) {
            if (ec->slot_key[s] < 0) empty_t2[n_et2++] = s;
        }
        int total_warm = n_et1 + n_et2;
        uint8_t picked[Q4_N_EXPERTS] = {0};
        if (total_warm > 0) {
            for (int w = 0; w < total_warm; w++) {
                int best_u = -1, best_nt = 0;
                for (int u = 0; u < n_exps; u++) {
                    if (!picked[u] && !exps[u].cached_ptr && exps[u].n_toks > best_nt) {
                        best_nt = exps[u].n_toks;
                        best_u = u;
                    }
                }
                if (best_u < 0) break;
                picked[best_u] = 1;
                int ws = (w < n_et1) ? empty_t1[w] : empty_t2[w - n_et1];
                int key = l * Q4_N_EXPERTS + exps[best_u].exp_id;
                ec->slot_key[ws] = key;
                ec->slot_lru[ws] = ec->clock;
                ec->key_to_slot[key] = ws;
                ec_touch_freq(ec, key, best_nt > 8 ? 8 : best_nt);
                if (ws < ec->n_tier1 && ec->slot_dirty) ec->slot_dirty[ws] = 1;
                exps[best_u].warm_slot = ws;
            }
        } else {
            /* F2b-1: Even when cache is full, allow up to 4 very hot uncached prefill experts (n_toks >= 16)
             * to replace cold freq<=1 victims via W-TinyLFU (0 extra UFS reads!) */
            int replaced = 0;
            for (int w = 0; w < 4; w++) {
                int best_u = -1, best_nt = 15;
                for (int u = 0; u < n_exps; u++) {
                    if (!picked[u] && !exps[u].cached_ptr && exps[u].n_toks > best_nt) {
                        best_nt = exps[u].n_toks;
                        best_u = u;
                    }
                }
                if (best_u < 0) break;
                picked[best_u] = 1;
                int key = l * Q4_N_EXPERTS + exps[best_u].exp_id;
                ec_touch_freq(ec, key, best_nt > 8 ? 8 : best_nt);
                /* Prefer cold Tier-2 victim first, else cold Tier-1 victim (freq <= 1, oldest LRU) */
                int ws = -1;
                uint64_t best_lru = UINT64_MAX;
                for (int s = ec->n_tier1; s < ec->n_slots; s++) {
                    int sk = ec->slot_key[s];
                    int sf = (ec->key_freq && sk >= 0) ? (int)ec->key_freq[sk] : 1;
                    if (sk >= 0 && (sk / Q4_N_EXPERTS) != l && sf <= 1 && ec->slot_lru[s] < best_lru) {
                        best_lru = ec->slot_lru[s]; ws = s;
                    }
                }
                if (ws < 0) {
                    for (int s = 0; s < ec->n_tier1; s++) {
                        int sk = ec->slot_key[s];
                        int sf = (ec->key_freq && sk >= 0) ? (int)ec->key_freq[sk] : 1;
                        if (sk >= 0 && (sk / Q4_N_EXPERTS) != l && sf <= 1 && ec->slot_lru[s] < best_lru) {
                            best_lru = ec->slot_lru[s]; ws = s;
                        }
                    }
                }
                if (ws < 0) break;
                int old_key = ec->slot_key[ws];
                if (old_key >= 0) ec->key_to_slot[old_key] = -1;
                ec->slot_key[ws] = key;
                ec->slot_lru[ws] = ec->clock;
                ec->key_to_slot[key] = ws;
                if (ws < ec->n_tier1 && ec->slot_dirty) ec->slot_dirty[ws] = 1;
                exps[best_u].warm_slot = ws;
                replaced++;
            }
            (void)replaced;
        }
    }

    /* 2. Quantize all M activations ONCE, deinterleave layer-once qx_table into rpcmem (4.5 MiB),
     *    then run Dual-Chip Work-Stealing Ping-Pong Macro-MoE with 0-y_tls slab locks! */
    xq_cpu_t *xqs = (xq_cpu_t *)malloc((size_t)M * sizeof(xq_cpu_t));
    quantize_x_batch_par(&m->pool, x_all, M, Q4_D, 64, xqs);
    memset(out_all, 0, (size_t)M * Q4_D * sizeof(float));

    int cpu_jobs[Q4_N_EXPERTS], n_cpu_jobs = 0;
    int t1_warm_jobs[Q4_N_EXPERTS], n_t1_warm = 0;
    int t1_jobs[Q4_N_EXPERTS],  n_t1_jobs  = 0;
#ifdef Q4_HAS_HEXAGON_NPU
    int use_npu_moe = (m->npu.enabled && m->npu.dense_npu && ec->npu_backed && ec->n_tier1 > 0);
    if (use_npu_moe && ec->miss_buf && ec->miss_va && M <= Q4_PREFILL_MACRO_HI) {
        deinterleave_qx_ctx_t qc = { xqs, (q4_moe_qx_t *)(ec->miss_buf + Q4_MISS_QX_OFF), M };
        cpu_pool_run(&m->pool, deinterleave_qx_worker, &qc);
    }
#else
    int use_npu_moe = 0;
#endif
    for (int u = 0; u < n_exps; u++) {
        int sl = exps[u].cache_slot;
        int ws = exps[u].warm_slot;
        if (use_npu_moe && sl >= 0 && sl < ec->n_tier1 && ec->slots[sl].dsp_va != 0u) {
            t1_jobs[n_t1_jobs++] = u;
        } else if (use_npu_moe && ws >= 0 && ws < ec->n_tier1 && ec->slots[ws].dsp_va != 0u) {
            t1_warm_jobs[n_t1_warm++] = u;
        } else {
            cpu_jobs[n_cpu_jobs++] = u;
        }
    }
    /* Sort cold cpu_jobs and t1_warm_jobs ASCENDING by n_toks so CPU (front) chews tiny batches
     * while NPU (back) steals the largest-batch experts first (max compute/IO ratio on cold Chunk 1)! */
    for (int i = 1; i < n_cpu_jobs; i++) {
        int key_u = cpu_jobs[i], j = i - 1;
        while (j >= 0 && exps[cpu_jobs[j]].n_toks > exps[key_u].n_toks) { cpu_jobs[j + 1] = cpu_jobs[j]; j--; }
        cpu_jobs[j + 1] = key_u;
    }
    for (int i = 1; i < n_t1_warm; i++) {
        int key_u = t1_warm_jobs[i], j = i - 1;
        while (j >= 0 && exps[t1_warm_jobs[j]].n_toks > exps[key_u].n_toks) { t1_warm_jobs[j + 1] = t1_warm_jobs[j]; j--; }
        t1_warm_jobs[j + 1] = key_u;
    }
    /* Append Tier-1-warming (hottest cold!) experts to the BACK of cpu_jobs so NPU steals them FIRST on cold Chunk 1! */
    for (int i = 0; i < n_t1_warm; i++) cpu_jobs[n_cpu_jobs++] = t1_warm_jobs[i];

    /* Sort Tier-1 NPU queue descending by n_toks: NPU steals biggest batches (front), CPU steals smallest (back)! */
    for (int i = 1; i < n_t1_jobs; i++) {
        int key_u = t1_jobs[i];
        int j = i - 1;
        while (j >= 0 && exps[t1_jobs[j]].n_toks < exps[key_u].n_toks) {
            t1_jobs[j + 1] = t1_jobs[j];
            j--;
        }
        t1_jobs[j + 1] = key_u;
    }

    macro_moe_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.m = m; ctx.ec = ec; ctx.layer = l; ctx.exps = exps; ctx.n_exps = n_exps;
    ctx.cpu_jobs = cpu_jobs; ctx.n_cpu_jobs = n_cpu_jobs;
    ctx.t1_jobs  = t1_jobs;  ctx.n_t1_jobs  = n_t1_jobs;
    ctx.x_all = x_all; ctx.xqs = xqs; ctx.out_all = out_all; ctx.M = M;
    for (int t = 0; t < m->pool.nt; t++) ctx.local_bufs[t] = local_bufs[t];
    for (int s = 0; s < Q4_MOE_MAX_SLABS; s++) atomic_flag_clear(&ctx.slab_locks[s].lock);
    atomic_init(&ctx.cpu_ht, ((uint64_t)(uint32_t)n_cpu_jobs << 32));
    atomic_init(&ctx.t1_ht,  ((uint64_t)(uint32_t)n_t1_jobs  << 32));

#ifdef Q4_HAS_HEXAGON_NPU
    pthread_t npu_th;
    int npu_started = 0;
    if (use_npu_moe && (n_t1_jobs > 0 || (n_cpu_jobs > 0 && ec->miss_buf && ec->miss_va && ec->direct_bounce[0]))) {
        if (pthread_create(&npu_th, NULL, npu_macro_moe_thread, &ctx) == 0) npu_started = 1;
    }
#endif
    cpu_pool_run(&m->pool, macro_moe_worker, &ctx);
#ifdef Q4_HAS_HEXAGON_NPU
    if (npu_started) pthread_join(npu_th, NULL);
#endif
    for (int u = 0; u < n_exps; u++) { free(exps[u].tok_idx); free(exps[u].tok_w); }

    /* 3. Shared expert in micro-batches of Q4_PREFILL_DENSE_B (128) */
    float *sg   = (float *)malloc(Q4_PREFILL_DENSE_B * Q4_MOE_INTER * sizeof(float));
    float *su   = (float *)malloc(Q4_PREFILL_DENSE_B * Q4_MOE_INTER * sizeof(float));
    float *y_sh = (float *)malloc(Q4_PREFILL_DENSE_B * Q4_D * sizeof(float));
    float g_raw[Q4_PREFILL_DENSE_B];
#ifdef Q4_HAS_HEXAGON_NPU
    const int sh_fused_macro = (use_npu_moe && ec->miss_buf && ec->miss_va && M <= Q4_PREFILL_MACRO_HI &&
                                lw->sh_gate.bits == 4 && lw->sh_gate.w_va != 0u &&
                                lw->sh_up.w_va   == lw->sh_gate.w_va + Q4_EXPERT_ONE &&
                                lw->sh_down.w_va == lw->sh_gate.w_va + 2u * Q4_EXPERT_ONE);
#endif
    for (int b0 = 0; b0 < M; b0 += Q4_PREFILL_DENSE_B) {
        int B = M - b0; if (B > Q4_PREFILL_DENSE_B) B = Q4_PREFILL_DENSE_B;
        const float *xb = x_all + (size_t)b0 * Q4_D;
#ifdef Q4_HAS_HEXAGON_NPU
        if (sh_fused_macro && B >= 16) {
            /* F4-1b: Single-call zero-DMA fused VTCM Q4_OP_MOE_Q4_MACRO for sh_exp (reuses layer-once qx_va!)
             * Hexagon runs gate+up+silu+down(64) || 8 Oryon cores run sh_exp_gate(128) + sh_exp(64) + scatter! */
            int n_npu = (B * 55) / 100;
            if (n_npu > Q4_GEMM_L_MAX_B) n_npu = Q4_GEMM_L_MAX_B;
            int n_cpu = B - n_npu;
            uint16_t *sh_idx = (uint16_t *)(m->npu.io_buf + 1048576u);
            for (int k = 0; k < n_npu; k++) sh_idx[k] = (uint16_t)(b0 + k);
            q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.moe_macro.op     = Q4_OP_MOE_Q4_MACRO;
            cmd.moe_macro.exp_va = lw->sh_gate.w_va;
            cmd.moe_macro.batch  = (uint32_t)n_npu;
            cmd.moe_macro.x_off  = 1048576u;
            cmd.moe_macro.y_off  = 0u;
            cmd.moe_macro.qx_va  = ec->miss_va + Q4_MISS_QX_OFF;
            struct q4_dq_buffer txb[2];
            uint32_t n_txb = 0;
            txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)m->npu.io_fd, 128u, 1048576u,
                                                  Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            if (!ctx.qx_flushed) {
                txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)ec->miss_fd, (uint32_t)M * (uint32_t)sizeof(q4_moe_qx_t),
                                                      Q4_MISS_QX_OFF, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                ctx.qx_flushed = 1;
            }
            npu_dq_submit(&m->npu, &cmd, txb, n_txb);

            qmat_gemm_cpu_preq(&m->pool, &lw->sh_exp_gate, xb, xqs + b0, B, g_raw);
            if (n_cpu > 0) {
                const float *xc = xb + (size_t)n_npu * Q4_D;
                const xq_cpu_t *xqc = xqs + b0 + n_npu;
                qmat_gemm_cpu_preq(&m->pool, &lw->sh_gate, xc, xqc, n_cpu, sg);
                qmat_gemm_cpu_preq(&m->pool, &lw->sh_up,   xc, xqc, n_cpu, su);
#if defined(__aarch64__)
                for (int i = 0; i < n_cpu * Q4_MOE_INTER; i += 4) {
                    vst1q_f32(sg + i, vmulq_f32(fast_siluq_f32(vld1q_f32(sg + i)), vld1q_f32(su + i)));
                }
#else
                for (int i = 0; i < n_cpu * Q4_MOE_INTER; i++) sg[i] = silu_f(sg[i]) * su[i];
#endif
                qmat_gemm_cpu(&m->pool, &lw->sh_down, sg, n_cpu, y_sh);
                for (int b = 0; b < n_cpu; b++) {
                    float g_sh = sigmoid_f(g_raw[n_npu + b]);
                    float *o = out_all + (size_t)(b0 + n_npu + b) * Q4_D;
                    const float *ys = y_sh + (size_t)b * Q4_D;
#if defined(__aarch64__)
                    float32x4_t vg = vdupq_n_f32(g_sh);
                    for (int d = 0; d < Q4_D; d += 8) {
                        vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     vg, vld1q_f32(ys + d)));
                        vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vg, vld1q_f32(ys + d + 4)));
                    }
#else
                    for (int d = 0; d < Q4_D; d++) o[d] += g_sh * ys[d];
#endif
                }
            }
            double tw0 = now_s();
            q4_npu_resp_t r = npu_dq_wait(&m->npu);
            g_npu_gl_calls++;
            g_npu_gl_dsp_s  += (double)r.dsp_us * 1e-6;
            g_npu_gl_wait_s += now_s() - tw0;
            const float *y_npu = (const float *)m->npu.io_buf;
            for (int b = 0; b < n_npu; b++) {
                float g_sh = sigmoid_f(g_raw[b]);
                float *o = out_all + (size_t)(b0 + b) * Q4_D;
                const float *ys = y_npu + (size_t)b * Q4_D;
#if defined(__aarch64__)
                float32x4_t vg = vdupq_n_f32(g_sh);
                for (int d = 0; d < Q4_D; d += 8) {
                    vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     vg, vld1q_f32(ys + d)));
                    vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vg, vld1q_f32(ys + d + 4)));
                }
#else
                for (int d = 0; d < Q4_D; d++) o[d] += g_sh * ys[d];
#endif
            }
            continue;
        }
        if (B >= 16 && npu_q4_gemm_large_supported(m, &lw->sh_gate) && npu_q4_gemm_large_supported(m, &lw->sh_up)) {
            int n_npu = (B * 55) / 100;
            if (n_npu > Q4_GEMM_L_MAX_B) n_npu = Q4_GEMM_L_MAX_B;
            int n_cpu = B - n_npu;
            npu_submit_q4_gemm_large2(&m->npu, &lw->sh_gate, &lw->sh_up, xb, n_npu);
            if (n_cpu > 0) {
                qmat_gemm_cpu_preq(&m->pool, &lw->sh_gate, xb + (size_t)n_npu * Q4_D, xqs + b0 + n_npu, n_cpu,
                                   sg + (size_t)n_npu * Q4_MOE_INTER);
                qmat_gemm_cpu_preq(&m->pool, &lw->sh_up,   xb + (size_t)n_npu * Q4_D, xqs + b0 + n_npu, n_cpu,
                                   su + (size_t)n_npu * Q4_MOE_INTER);
            }
            qmat_gemm_cpu_preq(&m->pool, &lw->sh_exp_gate, xb, xqs + b0, B, g_raw);
            npu_finish_q4_gemm_large2(&m->npu, Q4_D, Q4_MOE_INTER, Q4_MOE_INTER, n_npu, sg, su);
        } else
#endif
        {
            qmat_gemm_cpu_preq(&m->pool, &lw->sh_gate, xb, xqs + b0, B, sg);
            qmat_gemm_cpu_preq(&m->pool, &lw->sh_up,   xb, xqs + b0, B, su);
            qmat_gemm_cpu_preq(&m->pool, &lw->sh_exp_gate, xb, xqs + b0, B, g_raw);
        }
#if defined(__aarch64__)
        for (int i = 0; i < B * Q4_MOE_INTER; i += 4) {
            vst1q_f32(sg + i, vmulq_f32(fast_siluq_f32(vld1q_f32(sg + i)), vld1q_f32(su + i)));
        }
#else
        for (int i = 0; i < B * Q4_MOE_INTER; i++) sg[i] = silu_f(sg[i]) * su[i];
#endif
#ifdef Q4_HAS_HEXAGON_NPU
        qmat_gemm_dual_large(m, &lw->sh_down, sg, NULL, B, y_sh);
#else
        qmat_gemm_cpu(&m->pool, &lw->sh_down, sg, B, y_sh);
#endif
        for (int b = 0; b < B; b++) {
            float g_sh = sigmoid_f(g_raw[b]);
            float *o = out_all + (size_t)(b0 + b) * Q4_D;
            const float *ys = y_sh + (size_t)b * Q4_D;
#if defined(__aarch64__)
            float32x4_t vg = vdupq_n_f32(g_sh);
            for (int d = 0; d < Q4_D; d += 8) {
                vst1q_f32(o + d,     vfmaq_f32(vld1q_f32(o + d),     vg, vld1q_f32(ys + d)));
                vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vg, vld1q_f32(ys + d + 4)));
            }
#else
            for (int d = 0; d < Q4_D; d++) o[d] += g_sh * ys[d];
#endif
        }
    }
    free(xqs); free(sg); free(su); free(y_sh);
}

/* Layer-Outer Macro Prefill with optional live progress callback:
 * uses fast micro-batch for short prompts (<=32) and adaptive macro-batches (1024-2048) for long prompts! */
typedef void (*q4_prefill_progress_fn)(int done, int total, void *ud);

static void q4_prefill_chunked_vis_multi_ex(q4_model_t *m, const int32_t *ids, int n_ids,
                                            const q4_vis_inject_t *vis_arr, int n_vis,
                                            float *last_logits, float *tail_H_out, int tail_cap,
                                            _Atomic int *abort_flag,
                                            q4_prefill_progress_fn progress_cb, void *progress_ud) {
    int n_tail = (tail_H_out && tail_cap > 0) ? ((n_ids < tail_cap) ? n_ids : tail_cap) : 0;
    int tail_start = n_ids - n_tail;

    /* Prompt-Split (W=1) / Tail-Split (W>1) / Uniform (W=0) hook for commit_p1 Looped mode:
     * keeps fast 58.56 tok/s macro-batch prefill intact on the prefix and runs trailing text
     * tokens through the exact single-token looped path! */
    if (m->loop.loaded && m->loop.mode != Q4_LOOP_OFF && n_ids > 0) {
        int vis_end = 0;
        for (int v = 0; v < n_vis; v++) {
            if (vis_arr && vis_arr[v].emb && vis_arr[v].n_vis > 0) {
                int ve = vis_arr[v].start_idx + vis_arr[v].n_vis;
                if (ve > vis_end) vis_end = ve;
            }
        }
        int max_text_tail = n_ids - vis_end;
        int n_loop_tail = (m->loop.prompt_tail_w <= 0) ? max_text_tail : m->loop.prompt_tail_w;
        if (n_loop_tail > max_text_tail) n_loop_tail = max_text_tail;
        if (n_loop_tail < 0) n_loop_tail = 0;
        if (n_loop_tail > 0) {
            int n_fast = n_ids - n_loop_tail;
            q4_loop_mode_t saved_mode = m->loop.mode;
            if (n_fast > 0) {
                m->loop.mode = Q4_LOOP_OFF;
                int fast_tail_n = (tail_H_out && n_fast > tail_start) ? (n_fast - tail_start) : 0;
                q4_prefill_chunked_vis_multi_ex(
                    m, ids, n_fast, vis_arr, n_vis, NULL,
                    fast_tail_n > 0 ? tail_H_out : NULL, fast_tail_n,
                    abort_flag, progress_cb, progress_ud);
                m->loop.mode = saved_mode;
            }
            for (int i = n_fast; i < n_ids; i++) {
                if (abort_flag && atomic_load(abort_flag)) break;
                float *h_dst = (tail_H_out && i >= tail_start) ? (tail_H_out + (size_t)(i - tail_start) * Q4_CD) : NULL;
                float *lg_dst = (i == n_ids - 1) ? last_logits : NULL;
                q4_forward_token_h(m, ids[i], lg_dst, h_dst, 0);
            }
            if (progress_cb && !(abort_flag && atomic_load(abort_flag))) {
                progress_cb(n_ids, n_ids, progress_ud);
            }
            return;
        }
    }
    int (*pos3d)[3] = NULL;
    int delta_add = 0;
    int has_vis = q4_vis_has_any(vis_arr, n_vis);
    if (has_vis) {
        pos3d = (int (*)[3])malloc((size_t)n_ids * 3 * sizeof(int));
        int base_rpos = m->state.pos + m->state.rope_delta;
        delta_add = q4_fill_pos3d_multi(pos3d, n_ids, 0, n_ids, base_rpos, vis_arr, n_vis);
    }

    if (n_ids <= Q4_MAX_BATCH) {
        if (n_tail == 0) {
            q4_forward_batch_ex(m, ids, n_ids, vis_arr, n_vis, pos3d, last_logits, 0, NULL, NULL);
        } else if (n_tail == n_ids) {
            q4_forward_batch_ex(m, ids, n_ids, vis_arr, n_vis, pos3d, last_logits, 0, tail_H_out, NULL);
        } else {
            float *tmp_H = (float *)malloc((size_t)n_ids * Q4_CD * sizeof(float));
            q4_forward_batch_ex(m, ids, n_ids, vis_arr, n_vis, pos3d, last_logits, 0, tmp_H, NULL);
            if (tmp_H) {
                memcpy(tail_H_out, tmp_H + (size_t)tail_start * Q4_CD, (size_t)n_tail * Q4_CD * sizeof(float));
                free(tmp_H);
            }
        }
        if (pos3d) { m->state.rope_delta += delta_add; free(pos3d); }
        if (progress_cb) progress_cb(n_ids, n_ids, progress_ud);
        return;
    }

    /* F3-2: Adaptive 2048-token macro chunk (0-y_tls -> ~96 MB scratch, 2x less UFS I/O & 2x expert batch!).
     * Falls back cleanly to 1024 only if MemAvail is close to the LMK floor. */
    int off = 0;
    while (off < n_ids) {
        if (abort_flag && atomic_load(abort_flag)) break;
        /* F2b-2 + F3-4: Proactive Tier-2 shrink, then cold-page .kvswap insurance at 96K-128K when Tier-2 == 0! */
        if (m->t2_mem_floor_mb > 0) {
            while (m->experts.n_t2_chunks > 0 && get_mem_avail_mb() < (long)m->t2_mem_floor_mb) {
                expert_cache_shrink_tier2(&m->experts, m->experts.n_t2_chunks - 1);
            }
            if (m->experts.n_t2_chunks == 0 && m->state.pos >= 2048) {
                while (get_mem_avail_mb() < (long)m->t2_mem_floor_mb) {
                    if (q4_kv_evict_cold_pages(&m->state, m->kvswap_dir, 512) <= 0) break;
                }
            }
        }
        if (m->kvswap_test_pages > 0 && m->state.pos >= 1024) {
            q4_kv_evict_cold_pages(&m->state, m->kvswap_dir, m->kvswap_test_pages);
        }
        int macro_cap = Q4_PREFILL_MACRO_HI;
        if (m->t2_mem_floor_mb > 0 && m->experts.n_t2_chunks == 0 &&
            get_mem_avail_mb() < (long)m->t2_mem_floor_mb + 100L) {
            macro_cap = Q4_PREFILL_MACRO_LO;
        }
        int M = n_ids - off;
        if (M > macro_cap) M = macro_cap;
        int is_last = (off + M == n_ids);

        float *H_all    = (float *)malloc((size_t)M * Q4_CD * sizeof(float));
        float *x_all    = (float *)malloc((size_t)M * Q4_D  * sizeof(float));
        float *y_all    = (float *)malloc((size_t)M * Q4_D  * sizeof(float));
        float *inj_all  = (float *)malloc((size_t)M * Q4_C  * sizeof(float));
        float *Hn_mb    = (float *)malloc(Q4_PREFILL_DENSE_B * Q4_CD * sizeof(float));
        uint8_t *local_bufs[MAX_CPU_THREADS] = {0};
        for (int t = 0; t < m->pool.nt; t++) {
            if (posix_memalign((void **)&local_bufs[t], 4096, Q4_EXPERT_STRIDE) != 0)
                local_bufs[t] = (uint8_t *)malloc(Q4_EXPERT_STRIDE);
        }

        for (int b = 0; b < M; b++) {
            float e[Q4_D];
            int gi = off + b;
            const float *ve = has_vis ? q4_vis_lookup(vis_arr, n_vis, gi) : NULL;
            if (ve) {
                memcpy(e, ve, Q4_D * sizeof(float));
            } else {
                lookup_embed(m, ids[gi], e);
            }
            for (int s = 0; s < Q4_C; s++) memcpy(H_all + (size_t)b * Q4_CD + s * Q4_D, e, Q4_D * sizeof(float));
        }

        double t_ple = 0, t_hc = 0, t_la = 0, t_fa = 0, t_moe = 0, t_res = 0;
        double lap0 = m->p_la_proj_s, las0 = m->p_la_state_s, fap0 = m->p_fa_proj_s, faa0 = m->p_fa_attn_s;
#ifdef Q4_HAS_HEXAGON_NPU
        g_npu_gl_calls = 0; g_npu_gl_dsp_s = 0.0; g_npu_gl_wait_s = 0.0; g_npu_gl_cp_s = 0.0;
        g_npu_mm_exps = 0; g_npu_mm_toks = 0; g_npu_mm_dsp_s = 0.0;
#endif
        for (int l = 0; l < Q4_LAYERS; l++) {
            if (abort_flag && atomic_load(abort_flag)) break;
            if (l == 1) { double tp0 = now_s(); run_ple_engram_batch(m, ids + off, M, H_all, NULL); t_ple += now_s() - tp0; }

            float inj_attn_mb[Q4_PREFILL_DENSE_B * Q4_C];
            for (int b0 = 0; b0 < M; b0 += Q4_PREFILL_DENSE_B) {
                int B = M - b0; if (B > Q4_PREFILL_DENSE_B) B = Q4_PREFILL_DENSE_B;
                double t0 = now_s();
                hc_collapse_batch(m, &m->layers[l].attn_hc, H_all + (size_t)b0 * Q4_CD, B,
                                  Hn_mb, x_all + (size_t)b0 * Q4_D, inj_attn_mb);
                double t1 = now_s(); t_hc += t1 - t0;
                if (!m->layers[l].is_full_attn) {
                    run_linear_attn_batch(m, l, x_all + (size_t)b0 * Q4_D, B, y_all + (size_t)b0 * Q4_D, NULL);
                    t_la += now_s() - t1;
                } else {
                    const int (*p3)[3] = pos3d ? (pos3d + off + b0) : NULL;
                    run_full_attn_batch_ex(m, l, x_all + (size_t)b0 * Q4_D, B, m->state.pos + b0, p3,
                                           y_all + (size_t)b0 * Q4_D, NULL);
                    t_fa += now_s() - t1;
                }
                /* F4-2: L2-hot fused residual inject + mlp_hc rmsnorm + mlp_hc on this B=128 slice (4 MB stays in L2!) */
                double tr0 = now_s();
                inject_res_rmsnorm_ctx_t irc = {
                    H_all + (size_t)b0 * Q4_CD, y_all + (size_t)b0 * Q4_D, inj_attn_mb,
                    m->layers[l].mlp_hc.hc_norm, Hn_mb, B
                };
                if (B >= 16) cpu_pool_run(&m->pool, inject_res_rmsnorm_worker, &irc);
                else         inject_res_rmsnorm_worker(0, 1, &irc);
                double th0 = now_s(); t_res += th0 - tr0;

                hc_collapse_batch_prenorm(m, &m->layers[l].mlp_hc, Hn_mb, B,
                                          x_all + (size_t)b0 * Q4_D, inj_all + (size_t)b0 * Q4_C);
                t_hc += now_s() - th0;
            }
            double tm0 = now_s();

            /* Layer-outer MoE: each active expert in layer l read from UFS AT MOST ONCE for all M tokens! */
            run_moe_mlp_macro(m, l, x_all, M, y_all, local_bufs);
            double tr1 = now_s(); t_moe += tr1 - tm0;

            inject_res_ctx_t ic2 = { H_all, y_all, inj_all, M };
            cpu_pool_run(&m->pool, inject_res_worker, &ic2);
            t_res += now_s() - tr1;

            if (progress_cb && ((l & 3) == 3 || l == Q4_LAYERS - 1)) {
                progress_cb(off + (M * (l + 1)) / Q4_LAYERS, n_ids, progress_ud);
            }
        }
        fprintf(stderr, "  [PREFILL M=%d] ple=%.2fs hc=%.2fs la=%.2fs(p=%.2f,s=%.2f) fa=%.2fs(p=%.2f,a=%.2f) moe=%.2fs res=%.2fs"
#ifdef Q4_HAS_HEXAGON_NPU
                " | npu_gl=%llu(dsp=%.2fs,wait=%.2fs,cp=%.2fs) npu_mm=%llu(toks=%llu,dsp=%.2fs) adp=%.0f/%.0f/%.0f/%.0f"
#endif
                "\n",
                M, t_ple, t_hc, t_la, m->p_la_proj_s - lap0, m->p_la_state_s - las0,
                t_fa, m->p_fa_proj_s - fap0, m->p_fa_attn_s - faa0, t_moe, t_res
#ifdef Q4_HAS_HEXAGON_NPU
                , (unsigned long long)g_npu_gl_calls, g_npu_gl_dsp_s, g_npu_gl_wait_s, g_npu_gl_cp_s
                , (unsigned long long)g_npu_mm_exps, (unsigned long long)g_npu_mm_toks, g_npu_mm_dsp_s
                , g_adapt_hc_inj.pct, g_adapt_hc_no.pct, g_adapt_la_qkv.pct, g_adapt_faq_c1.pct
#endif
                );

        m->state.pos += M;
        if (n_tail > 0 && off + M > tail_start) {
            int c0  = (off < tail_start) ? (tail_start - off) : 0;
            int d0  = (off + c0) - tail_start;
            int cnt = M - c0;
            memcpy(tail_H_out + (size_t)d0 * Q4_CD, H_all + (size_t)c0 * Q4_CD, (size_t)cnt * Q4_CD * sizeof(float));
        }

        if (is_last && last_logits && !(abort_flag && atomic_load(abort_flag))) {
            float x_final[Q4_D];
            hc_collapse(m, &m->final_hc, H_all + (size_t)(M - 1) * Q4_CD, Hn_mb, x_final, NULL);
            run_lm_head(m, x_final, last_logits);
        }

        for (int t = 0; t < m->pool.nt; t++) free(local_bufs[t]);
        free(H_all); free(x_all); free(y_all); free(inj_all); free(Hn_mb);
        off += M;
    }
    if (pos3d) {
        if (!(abort_flag && atomic_load(abort_flag))) m->state.rope_delta += delta_add;
        free(pos3d);
    }
}

static void q4_prefill_chunked_vis_ex(q4_model_t *m, const int32_t *ids, int n_ids,
                                      const q4_vis_inject_t *vis,
                                      float *last_logits, float *tail_H_out, int tail_cap,
                                      _Atomic int *abort_flag,
                                      q4_prefill_progress_fn progress_cb, void *progress_ud) {
    q4_prefill_chunked_vis_multi_ex(m, ids, n_ids, vis, vis ? 1 : 0, last_logits, tail_H_out, tail_cap,
                                    abort_flag, progress_cb, progress_ud);
}

static void q4_prefill_chunked_vis(q4_model_t *m, const int32_t *ids, int n_ids,
                                   const q4_vis_inject_t *vis,
                                   float *last_logits, float *all_H_out, _Atomic int *abort_flag,
                                   q4_prefill_progress_fn progress_cb, void *progress_ud) {
    q4_prefill_chunked_vis_ex(m, ids, n_ids, vis, last_logits, all_H_out, all_H_out ? n_ids : 0,
                              abort_flag, progress_cb, progress_ud);
}

static void q4_prefill_chunked_cb(q4_model_t *m, const int32_t *ids, int n_ids,
                                  float *last_logits, float *all_H_out, _Atomic int *abort_flag,
                                  q4_prefill_progress_fn progress_cb, void *progress_ud) {
    q4_prefill_chunked_vis(m, ids, n_ids, NULL, last_logits, all_H_out, abort_flag, progress_cb, progress_ud);
}

static void q4_prefill_chunked(q4_model_t *m, const int32_t *ids, int n_ids,
                               float *last_logits, float *all_H_out, _Atomic int *abort_flag) {
    q4_prefill_chunked_vis(m, ids, n_ids, NULL, last_logits, all_H_out, abort_flag, NULL, NULL);
}

#endif /* QWEN4_BATCH_H */
