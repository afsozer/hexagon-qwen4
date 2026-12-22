#ifndef QWEN4_MTP_H
#define QWEN4_MTP_H

#include "qwen4_sam.h"

/*
 * Native Qwen4 Multi-Token Prediction (MTP) Draft Model + Lossless Speculative Decoding.
 * Matches Qwen4ExpMTPDraftModel (qwen4_exp_mtp.py) + AutoregressiveMTPDraftModel (mtp_base.py):
 *   - 1 Full-Attention + MoE decoder layer (qwen4_mtp_dense.bin 55.7 MB + qwen4_mtp_experts.bin 453 MB)
 *   - Global 8192-dim RMSNorm on pre_fc_norm_hidden + per-stream fc_hidden + fc_embedding fusion
 *   - Shares target model's embed_tokens and Hexagon v79 Planar 6-bit lm_head
 *   - O(1) zero-copy pointer-swap DeltaNet rollback on partial acceptance
 */

#define Q4_MTP_SINK        4
#define Q4_MTP_RING_CAP    4096
#define Q4_MTP_PAGE_TOKENS 256
#define Q4_MTP_MAX_PAGES   (Q4_MTP_RING_CAP / Q4_MTP_PAGE_TOKENS) /* 16 pages = 4.1 MiB max lossless INT8 ring! */
#define Q4_MTP_TAIL_SEED   512  /* max hidden states kept for long-prompt MTP warm seeding (16 MB) */

typedef struct {
    int8_t k_q[Q4_FA_HKV][Q4_MTP_PAGE_TOKENS][Q4_FA_HD];
    float  k_s[Q4_FA_HKV][Q4_MTP_PAGE_TOKENS];
    int8_t v_q[Q4_FA_HKV][Q4_MTP_PAGE_TOKENS][Q4_FA_HD];
    float  v_s[Q4_FA_HKV][Q4_MTP_PAGE_TOKENS];
} mtp_kv_page_t;

#define Q4_MTP_INIT_MAGIC  0x4d545031

typedef struct {
    int enabled;
    int inited;
    int sam_only;
    int self_spec_opt_in;
    dense_file_t dense;
    expert_cache_t experts;

    const uint16_t *pre_fc_norm_embedding; /* BF16 [2048] */
    const uint16_t *pre_fc_norm_hidden;    /* BF16 [8192], global RMSNorm! */
    qmat_t fc_embedding;                   /* 2048 x 2048 (8-bit g64) */
    qmat_t fc_hidden;                      /* 2048 x 2048 (8-bit g64) */
    layer_weights_t layer;                 /* mtp.layers.0 (full_attn + MoE) */
    hc_weights_t final_hc;                 /* mtp.hyper_connection_mixer */

    /* 65K Planar 6-bit Draft Shortlist LM Head (F1b: zero-copy shared prefix of main lm_head_lo + lm_head_cpu!) */
    int has_shortlist;
    int head_id_map_owned;
    int head_cpu_rows;
    qmat_t head_mat;
    int32_t *head_id_map;

    /* Preallocated zero-malloc scratch buffers for B <= 4 MTP steps */
    float *scr_buf;

    /* 1-layer 4K ring-buffer paged INT8 KV cache (4 sinks + 4092 ring = max 16 pages / 4.1 MiB!) */
    mtp_kv_page_t *kv_pages[Q4_MTP_MAX_PAGES];
    int pos;       /* logical sequence pos aligned with main model m->state.pos */
    int kv_base;   /* logical pos of slot 0 in current ring */
    int kv_len;    /* valid populated slots in ring (0..Q4_MTP_RING_CAP) */
    int round_appended;
    int has_seed;
    int32_t seed_tok;
    float seed_margin;
    float margin_thr;    /* adaptive K=1 <-> K=0 logit margin gate (0 = always K>=1) */
    float k2_margin_thr; /* adaptive K=2 gate on seed_margin (default 1.8f stock) */
    float k2_second_thr; /* adaptive K=2 gate on 2nd draft margin (default 0.8f stock) */
    float k3_margin_thr; /* adaptive K=3 gate on seed_margin (default 2.6f stock) */
    float k3_third_thr;  /* adaptive K=3 gate on 2nd/3rd draft margin (default 1.2f stock) */
    int user_thr_override; /* 1 if CLI explicitly set --mtp-margin / --k2-margin / --k3-margin */
    int has_seed_x;
    float ema_accept;
    float seed_x[Q4_D];
    float seed_H[Q4_CD];

    /* Rollback snapshots for main model's DeltaNet/PLE state */
    q4_mtp_snaps_t snaps;

    /* Lossless zero-weight SAM + Prompt-Lookup + 32K Session Ring pre-drafter (Q4_SAM=1 default) */
    q4_sam_t sam;
    int sam_pending;
    int32_t sam_drafts[Q4_MTP_MAX_SNAPS];
    float *sam_verify_H;       /* (Q4_MTP_MAX_SNAPS + 1) * Q4_CD */
    float *sam_verify_logits;  /* lazy (Q4_MTP_MAX_SNAPS + 1) * Q4_VOCAB when sam_k > caller_K */

    /* Stats */
    uint64_t rounds;
    uint64_t skipped_rounds;
    uint64_t total_drafts;
    uint64_t total_accepted;
    uint64_t self_rounds;
    uint64_t self_drafts;
    uint64_t self_accepted;
    uint64_t self_prefetched;
    double draft_time_s;
    double verify_time_s;
} q4_mtp_t;

static void q4_mtp_reset(q4_mtp_t *mtp) {
    if (!mtp || !mtp->enabled) return;
    for (int p = 0; p < Q4_MTP_MAX_PAGES; p++) {
        if (mtp->kv_pages[p]) { free(mtp->kv_pages[p]); mtp->kv_pages[p] = NULL; }
    }
    mtp->pos = 0;
    mtp->kv_base = 0;
    mtp->kv_len = 0;
    mtp->round_appended = 0;
    mtp->has_seed = 0;
    mtp->has_seed_x = 0;
    mtp->seed_tok = 0;
    mtp->seed_margin = 10.0f;
    mtp->ema_accept = 0.80f;
    mtp->rounds = mtp->skipped_rounds = mtp->total_drafts = mtp->total_accepted = 0;
    mtp->self_rounds = mtp->self_drafts = mtp->self_accepted = mtp->self_prefetched = 0;
    mtp->draft_time_s = mtp->verify_time_s = 0.0;
    mtp->sam_pending = 0;
    if (mtp->sam.enabled) {
        q4_sam_reset_state(&mtp->sam);
        q4_sam_reset_stats(&mtp->sam);
    }
}

/* Dynamically drop the ~434 MiB CPU MoE expert pool + dense buffers under RAM/thermal pressure
 * while keeping the ~2 MiB zero-weight SAM + Lazy-Replay rollback snapshots active! */
static size_t q4_mtp_unload_weights_keep_sam(q4_mtp_t *mtp) {
    if (!mtp || (!mtp->enabled && mtp->inited != Q4_MTP_INIT_MAGIC) || mtp->sam_only) return 0;
    size_t freed_bytes = 0;
    for (int p = 0; p < Q4_MTP_MAX_PAGES; p++) {
        if (mtp->kv_pages[p]) {
            free(mtp->kv_pages[p]);
            mtp->kv_pages[p] = NULL;
            freed_bytes += sizeof(mtp_kv_page_t);
        }
    }
    if (mtp->scr_buf) {
        free(mtp->scr_buf);
        mtp->scr_buf = NULL;
        freed_bytes += (size_t)(4 * 7 * Q4_CD) * sizeof(float);
    }
    if (mtp->head_id_map_owned && mtp->head_id_map) {
        free(mtp->head_id_map);
    }
    mtp->head_id_map = NULL;
    mtp->head_id_map_owned = 0;
    mtp->has_shortlist = 0;
    mtp->head_cpu_rows = 0;
    memset(&mtp->head_mat, 0, sizeof(mtp->head_mat));

    if (mtp->inited == Q4_MTP_INIT_MAGIC) {
        if (mtp->experts.fd_direct >= 0) { close(mtp->experts.fd_direct); mtp->experts.fd_direct = -1; }
        if (mtp->experts.fd_normal >= 0) { close(mtp->experts.fd_normal); mtp->experts.fd_normal = -1; }
    }
    if (mtp->experts.n_slots > 0 && mtp->experts.cpu_pool) {
        freed_bytes += (size_t)mtp->experts.n_slots * Q4_EXPERT_STRIDE;
    }
    expert_cache_shrink_tier2(&mtp->experts, 0);
    free(mtp->experts.cpu_pool);
    free(mtp->experts.slots);
    free(mtp->experts.slot_key);
    free(mtp->experts.slot_lru);
    free(mtp->experts.slot_dirty);
    free(mtp->experts.key_to_slot);
    free(mtp->experts.key_freq);
    free(mtp->experts.key_hits);
    if (!mtp->experts.npu_backed) free(mtp->experts.miss_buf);
    memset(&mtp->experts, 0, sizeof(mtp->experts));
    mtp->experts.fd_direct = mtp->experts.fd_normal = mtp->experts.xd.fd = -1;

    if (mtp->dense.base && mtp->dense.base != MAP_FAILED) {
        munmap(mtp->dense.base, mtp->dense.file_size);
        freed_bytes += mtp->dense.file_size;
    }
    if (mtp->inited == Q4_MTP_INIT_MAGIC && mtp->dense.fd >= 0) {
        close(mtp->dense.fd);
    }
    if (mtp->dense.cpu_arena) {
        free(mtp->dense.cpu_arena);
    }
    free(mtp->dense.ents);
    memset(&mtp->dense, 0, sizeof(mtp->dense));
    mtp->dense.fd = -1;

    mtp->has_seed = 0;
    mtp->has_seed_x = 0;
    mtp->round_appended = 0;
    mtp->kv_len = 0;
    mtp->sam_pending = 0;
    mtp->sam_only = 1;
    return freed_bytes / (1024ULL * 1024ULL);
}

static void q4_mtp_free(q4_mtp_t *mtp) {
    if (!mtp) return;
    const int was_init = (mtp->inited == Q4_MTP_INIT_MAGIC);
    if (!mtp->enabled && !was_init && !mtp->sam.enabled && mtp->snaps.n_snaps <= 0) return;
    if (mtp->sam.enabled && mtp->sam.sam_rounds > 0) {
        fprintf(stderr, "  [SAM] stats  : rounds=%llu accept=%llu/%llu (%.1f%%) zero_acc=%llu pl_hits=%llu ring_hits=%llu\n",
                (unsigned long long)mtp->sam.sam_rounds,
                (unsigned long long)mtp->sam.sam_accepted,
                (unsigned long long)mtp->sam.sam_drafts,
                mtp->sam.sam_drafts ? (100.0 * mtp->sam.sam_accepted / mtp->sam.sam_drafts) : 0.0,
                (unsigned long long)mtp->sam.sam_zero_acc,
                (unsigned long long)mtp->sam.pl_hits,
                (unsigned long long)mtp->sam.ring_hits);
    }
    for (int p = 0; p < Q4_MTP_MAX_PAGES; p++) {
        if (mtp->kv_pages[p]) { free(mtp->kv_pages[p]); mtp->kv_pages[p] = NULL; }
    }
    q4_sam_free(&mtp->sam);
    free(mtp->sam_verify_H);
    free(mtp->sam_verify_logits);
    q4_mtp_snaps_free(&mtp->snaps);
    if (mtp->head_id_map_owned) free(mtp->head_id_map);
    free(mtp->scr_buf);
    if (was_init) {
        if (mtp->experts.fd_direct >= 0) close(mtp->experts.fd_direct);
        if (mtp->experts.fd_normal >= 0) close(mtp->experts.fd_normal);
    }
    expert_cache_shrink_tier2(&mtp->experts, 0);
    free(mtp->experts.cpu_pool);
    free(mtp->experts.slots);
    free(mtp->experts.slot_key);
    free(mtp->experts.slot_lru);
    free(mtp->experts.slot_dirty);
    free(mtp->experts.key_to_slot);
    free(mtp->experts.key_freq);
    free(mtp->experts.key_hits);
    if (!mtp->experts.npu_backed) free(mtp->experts.miss_buf);
    if (mtp->dense.base && mtp->dense.base != MAP_FAILED) munmap(mtp->dense.base, mtp->dense.file_size);
    if (was_init && mtp->dense.fd >= 0) close(mtp->dense.fd);
    free(mtp->dense.ents);
    free(mtp->dense.cpu_arena);
    memset(mtp, 0, sizeof(*mtp));
    mtp->dense.fd = mtp->experts.fd_direct = mtp->experts.fd_normal = mtp->experts.xd.fd = -1;
}

/* Zero-weight SAM-only speculative setup (~2 MiB SAM + ~34 MiB rollback snaps, 0 MiB MTP weights!).
 * Saves ~466 MiB RAM under tight memory / high thermal load while keeping lossless SAM bursts active. */
static int q4_mtp_load_sam_only(q4_mtp_t *mtp, q4_model_t *main_m, int max_drafts) {
    if (!mtp || !main_m) return -1;
    q4_mtp_free(mtp);
    memset(mtp, 0, sizeof(*mtp));
    mtp->inited = Q4_MTP_INIT_MAGIC;
    mtp->dense.fd = mtp->experts.fd_direct = mtp->experts.fd_normal = mtp->experts.xd.fd = -1;

    int sam_k = Q4_MTP_MAX_SNAPS;
    const char *env_sam_k = getenv("Q4_SAM_K");
    if (env_sam_k && env_sam_k[0]) {
        int v = atoi(env_sam_k);
        if (v >= 1 && v <= Q4_MTP_MAX_SNAPS) sam_k = v;
    }
    int sam_min = 4;
    const char *env_sam_min = getenv("Q4_SAM_MIN");
    if (env_sam_min && env_sam_min[0]) {
        int v = atoi(env_sam_min);
        if (v >= 2 && v <= 12) sam_min = v;
    }
    int sam_cd = 6;
    const char *env_sam_cd = getenv("Q4_SAM_COOLDOWN");
    if (env_sam_cd && env_sam_cd[0]) {
        int v = atoi(env_sam_cd);
        if (v >= 0 && v <= 32) sam_cd = v;
    }

    if (max_drafts < 1) max_drafts = 1;
    if (max_drafts > Q4_MTP_MAX_SNAPS) max_drafts = Q4_MTP_MAX_SNAPS;
    int snap_k = (sam_k > max_drafts) ? sam_k : max_drafts;
    if (snap_k > Q4_MTP_MAX_SNAPS) snap_k = Q4_MTP_MAX_SNAPS;

    q4_mtp_snaps_init(&mtp->snaps, main_m->layers, snap_k);
    if (q4_sam_init(&mtp->sam, sam_k, sam_min, sam_cd) != 0) {
        q4_mtp_free(mtp);
        return -2;
    }
    mtp->sam_verify_H = (float *)malloc((size_t)(Q4_MTP_MAX_SNAPS + 1) * Q4_CD * sizeof(float));
    mtp->seed_margin = 10.0f;
    mtp->margin_thr = 0.40f;
    mtp->k2_margin_thr = 1.8f;
    mtp->k2_second_thr = 0.8f;
    mtp->k3_margin_thr = 2.6f;
    mtp->k3_third_thr  = 1.2f;
    mtp->ema_accept = 0.80f;
    mtp->sam_only = 1;
    mtp->enabled = 1;
    fprintf(stderr, "[MTP] Loaded SAM-only zero-weight drafter (0 MB MTP weights, snaps=%d, sam=K%d/min%d/cd%d | MemAvail=%ld MB)\n",
            mtp->snaps.n_snaps, mtp->sam.max_k, mtp->sam.min_match, mtp->sam.miss_cooldown, get_mem_avail_mb());
    return 0;
}

static int q4_mtp_load(q4_mtp_t *mtp, q4_model_t *main_m, const char *dir, int mtp_cache_mb, int max_drafts) {
    if (!mtp || !main_m) return -1;
    if (mtp_cache_mb <= 0) return q4_mtp_load_sam_only(mtp, main_m, max_drafts);
    q4_mtp_free(mtp);
    memset(mtp, 0, sizeof(*mtp));
    mtp->inited = Q4_MTP_INIT_MAGIC;
    mtp->dense.fd = mtp->experts.fd_direct = mtp->experts.fd_normal = mtp->experts.xd.fd = -1;

    char p_dense[512], p_exp[512];
    snprintf(p_dense, sizeof(p_dense), "%s/qwen4_mtp_dense_q4.bin", dir);
    if (access(p_dense, R_OK) != 0) {
        snprintf(p_dense, sizeof(p_dense), "%s/qwen4_mtp_dense.bin", dir);
    }
    snprintf(p_exp, sizeof(p_exp), "%s/qwen4_mtp_experts.bin", dir);
    if (access(p_dense, R_OK) != 0 || access(p_exp, R_OK) != 0) {
        return -1; /* MTP files not present */
    }

    /* F2a-5: Load 29.7 MiB MTP dense weights directly into a single 32 MiB rpcmem chunk when NPU enabled
     * (replaces cpu_arena -> +2 MiB net RAM, packs 4-bit shared_expert contiguously for Hexagon v79!) */
    if (dense_parse_header(&mtp->dense, p_dense) != 0) { q4_mtp_free(mtp); return -2; }
    size_t tot = 0;
    for (int i = 0; i < mtp->dense.n_ents; i++) tot += (mtp->dense.ents[i].size + 127ULL) & ~127ULL;

    int mtp_npu_mapped = 0;
#ifdef Q4_HAS_HEXAGON_NPU
    if (main_m->npu.enabled && main_m->npu.dense_npu && get_mem_avail_mb() >= 900) {
        static const char *const sh_suf[9] = {
            "gate_proj.weight", "gate_proj.scales", "gate_proj.biases",
            "up_proj.weight",   "up_proj.scales",   "up_proj.biases",
            "down_proj.weight", "down_proj.scales", "down_proj.biases"
        };
        static const uint64_t sh_sz[9] = {
            Q4_EXPERT_PROJ_W, Q4_EXPERT_PROJ_S, Q4_EXPERT_PROJ_S,
            Q4_EXPERT_PROJ_W, Q4_EXPERT_PROJ_S, Q4_EXPERT_PROJ_S,
            Q4_EXPERT_PROJ_W, Q4_EXPERT_PROJ_S, Q4_EXPERT_PROJ_S
        };
        static const size_t sh_off[9] = {
            0u, Q4_EXPERT_PROJ_W, Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S,
            Q4_EXPERT_ONE, Q4_EXPERT_ONE + Q4_EXPERT_PROJ_W, Q4_EXPERT_ONE + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S,
            2u * Q4_EXPERT_ONE, 2u * Q4_EXPERT_ONE + Q4_EXPERT_PROJ_W, 2u * Q4_EXPERT_ONE + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S
        };
        int sh_idx[9], pack_sh = 1;
        for (int k = 0; k < 9; k++) {
            char nm[160];
            snprintf(nm, sizeof(nm), "mtp.layers.0.mlp.shared_expert.%s", sh_suf[k]);
            int idx = dense_find_idx_opt(&mtp->dense, nm);
            if (idx < 0 || mtp->dense.ents[idx].size != sh_sz[k]) { pack_sh = 0; break; }
            sh_idx[k] = idx;
        }
        size_t chunk_sz = ((tot + 4096ULL) + 0xfffffull) & ~0xfffffull;
        npu_chunk_t ch;
        if (npu_map_chunk(&main_m->npu, chunk_sz, &ch) == 0) {
            size_t off = 0;
            for (int i = 0; i < mtp->dense.n_ents; i++) {
                dense_ent_t *e = &mtp->dense.ents[i];
                if (pack_sh && strstr(e->name, ".mlp.shared_expert.")) continue;
                pread_full(mtp->dense.fd, ch.host + off, e->size, (off_t)e->offset);
                e->host_ptr = ch.host + off;
                e->dsp_va   = ch.dsp_va + (uint32_t)off;
                off += (e->size + 127ULL) & ~127ULL;
            }
            if (pack_sh) {
                for (int k = 0; k < 9; k++) {
                    dense_ent_t *e = &mtp->dense.ents[sh_idx[k]];
                    pread_full(mtp->dense.fd, ch.host + off + sh_off[k], e->size, (off_t)e->offset);
                    e->host_ptr = ch.host + off + sh_off[k];
                    e->dsp_va   = ch.dsp_va + (uint32_t)(off + sh_off[k]);
                }
                off += Q4_EXPERT_STRIDE;
            }
            npu_flush_chunk_to_dsp(&main_m->npu, &ch);
            mtp->dense.cpu_arena = NULL;
            mtp_npu_mapped = 1;
        }
    }
#endif
    if (!mtp_npu_mapped) {
        mtp->dense.cpu_arena = (uint8_t *)aligned_alloc(128, tot + 256);
        if (!mtp->dense.cpu_arena) { q4_mtp_free(mtp); return -3; }
        size_t off = 0;
        for (int i = 0; i < mtp->dense.n_ents; i++) {
            dense_ent_t *e = &mtp->dense.ents[i];
            pread_full(mtp->dense.fd, mtp->dense.cpu_arena + off, e->size, (off_t)e->offset);
            e->host_ptr = mtp->dense.cpu_arena + off;
            e->dsp_va = 0;
            off += (e->size + 127ULL) & ~127ULL;
        }
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(mtp->dense.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif

    /* Load MTP 1-layer expert cache: pin 100% of all 256 experts (432 MiB) in RAM when headroom allows -> 0.0 ms MTP UFS I/O! */
    int eff_mtp_mb = mtp_cache_mb;
    int pin_all_mtp = (mtp_cache_mb >= 432 && get_mem_avail_mb() >= 1050);
    if (pin_all_mtp) {
        eff_mtp_mb = 434; /* 256 * 1,769,472 = 432.0 MiB -> exact 256 slots */
    } else if (eff_mtp_mb > 200) {
        eff_mtp_mb = 200;
    }
#ifdef Q4_HAS_HEXAGON_NPU
    if (expert_cache_init(&mtp->experts, p_exp, eff_mtp_mb, NULL) != 0) { q4_mtp_free(mtp); return -4; }
#else
    if (expert_cache_init(&mtp->experts, p_exp, eff_mtp_mb) != 0) { q4_mtp_free(mtp); return -4; }
#endif
    if (pin_all_mtp && mtp->experts.n_slots >= Q4_N_EXPERTS && mtp->experts.cpu_pool) {
        /* Bulk sequential pre-load of all 256 MTP experts (~120 ms on UFS 4.0) -> 100% RAM hit from token 1! */
        size_t full_sz = (size_t)Q4_N_EXPERTS * Q4_EXPERT_STRIDE;
        if (pread_full(mtp->experts.fd_normal, mtp->experts.cpu_pool, full_sz, 0) == 0) {
            for (int e = 0; e < Q4_N_EXPERTS; e++) {
                mtp->experts.slot_key[e] = e;
                mtp->experts.slot_lru[e] = 1;
                mtp->experts.key_to_slot[e] = e;
            }
            mtp->experts.clock = 1;
        }
#ifdef POSIX_FADV_DONTNEED
        posix_fadvise(mtp->experts.fd_normal, 0, 0, POSIX_FADV_DONTNEED);
#endif
    }

    mtp->pre_fc_norm_embedding = dense_find(&mtp->dense, "mtp.pre_fc_norm_embedding.weight");
    mtp->pre_fc_norm_hidden    = dense_find(&mtp->dense, "mtp.pre_fc_norm_hidden.weight");
    mtp->fc_embedding = dense_qmat(&mtp->dense, "mtp.fc_embedding", Q4_D, Q4_D, 8, 64);
    mtp->fc_hidden    = dense_qmat(&mtp->dense, "mtp.fc_hidden",    Q4_D, Q4_D, 8, 64);

    layer_weights_t *lw = &mtp->layer;
    lw->is_full_attn = 1;
    lw->fa_idx = 0;
    lw->attn_hc.hc_norm    = dense_find(&mtp->dense, "mtp.layers.0.attn_hyper_connection.hc_norm.weight");
    lw->attn_hc.hc_norm_va = dense_find_va(&mtp->dense, "mtp.layers.0.attn_hyper_connection.hc_norm.weight");
    lw->attn_hc.down    = dense_qmat(&mtp->dense, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down", 256, 8192, 8, 64);
    lw->attn_hc.up      = dense_qmat(&mtp->dense, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up",   8192, 256, 8, 64);
    lw->attn_hc.inject  = dense_qmat(&mtp->dense, "mtp.layers.0.attn_hyper_connection.block_inject_weight",   4, 8192, 8, 64);

    lw->mlp_hc.hc_norm    = dense_find(&mtp->dense, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight");
    lw->mlp_hc.hc_norm_va = dense_find_va(&mtp->dense, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight");
    lw->mlp_hc.down     = dense_qmat(&mtp->dense, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down",  256, 8192, 8, 64);
    lw->mlp_hc.up       = dense_qmat(&mtp->dense, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up",    8192, 256, 8, 64);
    lw->mlp_hc.inject   = dense_qmat(&mtp->dense, "mtp.layers.0.mlp_hyper_connection.block_inject_weight",    4, 8192, 8, 64);

    lw->fa_q      = dense_qmat(&mtp->dense, "mtp.layers.0.self_attn.q_proj", 8192, 2048, 8, 64);
    lw->fa_k      = dense_qmat(&mtp->dense, "mtp.layers.0.self_attn.k_proj", 512,  2048, 8, 64);
    lw->fa_v      = dense_qmat(&mtp->dense, "mtp.layers.0.self_attn.v_proj", 512,  2048, 8, 64);
    lw->fa_o      = dense_qmat(&mtp->dense, "mtp.layers.0.self_attn.o_proj", 2048, 4096, 8, 64);
    lw->fa_q_norm = dense_find(&mtp->dense, "mtp.layers.0.self_attn.q_norm.weight");
    lw->fa_k_norm = dense_find(&mtp->dense, "mtp.layers.0.self_attn.k_norm.weight");

    lw->mlp_gate    = dense_find(&mtp->dense, "mtp.layers.0.mlp.gate.weight");
    lw->sh_gate     = dense_qmat(&mtp->dense, "mtp.layers.0.mlp.shared_expert.gate_proj", 512, 2048, 8, 128);
    lw->sh_up       = dense_qmat(&mtp->dense, "mtp.layers.0.mlp.shared_expert.up_proj",   512, 2048, 8, 128);
    lw->sh_down     = dense_qmat(&mtp->dense, "mtp.layers.0.mlp.shared_expert.down_proj", 2048, 512, 8, 128);
    lw->sh_exp_gate = dense_qmat(&mtp->dense, "mtp.layers.0.mlp.shared_expert_gate",      1, 2048, 8, 64);
    lw->sh_exp_va   = 0u;
    if (lw->sh_gate.bits == 4 && lw->sh_gate.group_size == 64 &&
        lw->sh_up.bits == 4 && lw->sh_up.group_size == 64 &&
        lw->sh_down.bits == 4 && lw->sh_down.group_size == 64 &&
        lw->sh_gate.w_va != 0u &&
        lw->sh_gate.s_va == lw->sh_gate.w_va + Q4_EXPERT_PROJ_W &&
        lw->sh_gate.b_va == lw->sh_gate.w_va + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S &&
        lw->sh_up.w_va   == lw->sh_gate.w_va + Q4_EXPERT_ONE &&
        lw->sh_down.w_va == lw->sh_gate.w_va + 2u * Q4_EXPERT_ONE) {
        lw->sh_exp_va = lw->sh_gate.w_va;
    }

    mtp->final_hc.hc_norm    = dense_find(&mtp->dense, "mtp.hyper_connection_mixer.hc_norm.weight");
    mtp->final_hc.hc_norm_va = dense_find_va(&mtp->dense, "mtp.hyper_connection_mixer.hc_norm.weight");
    mtp->final_hc.down    = dense_qmat(&mtp->dense, "mtp.hyper_connection_mixer.input_mix_weight_down", 256, 8192, 8, 64);
    mtp->final_hc.up      = dense_qmat(&mtp->dense, "mtp.hyper_connection_mixer.input_mix_weight_up",   8192, 256, 8, 64);
    if (mtp->dense.missing_tensors > 0) {
        HEXA_LOG("FATAL: %d required MTP dense tensor(s) missing; aborting MTP load", mtp->dense.missing_tensors);
        q4_mtp_free(mtp);
        return -2;
    }

    int sam_on = 1;
    const char *env_sam = getenv("Q4_SAM");
    if (env_sam && (strcmp(env_sam, "0") == 0 || strcmp(env_sam, "off") == 0 ||
                    strcmp(env_sam, "false") == 0 || strcmp(env_sam, "no") == 0)) {
        sam_on = 0;
    }
    int sam_k = Q4_MTP_MAX_SNAPS;
    const char *env_sam_k = getenv("Q4_SAM_K");
    if (env_sam_k && env_sam_k[0]) {
        int v = atoi(env_sam_k);
        if (v >= 1 && v <= Q4_MTP_MAX_SNAPS) sam_k = v;
    }
    int sam_min = 4;
    const char *env_sam_min = getenv("Q4_SAM_MIN");
    if (env_sam_min && env_sam_min[0]) {
        int v = atoi(env_sam_min);
        if (v >= 2 && v <= 12) sam_min = v;
    }
    int sam_cd = 6;
    const char *env_sam_cd = getenv("Q4_SAM_COOLDOWN");
    if (env_sam_cd && env_sam_cd[0]) {
        int v = atoi(env_sam_cd);
        if (v >= 0 && v <= 32) sam_cd = v;
    }

    if (max_drafts < 1) max_drafts = 1;
    if (max_drafts > Q4_MTP_MAX_SNAPS) max_drafts = Q4_MTP_MAX_SNAPS;
    int snap_k = max_drafts;
    if (sam_on && sam_k > snap_k) snap_k = sam_k;
    if (snap_k > Q4_MTP_MAX_SNAPS) snap_k = Q4_MTP_MAX_SNAPS;
    q4_mtp_snaps_init(&mtp->snaps, main_m->layers, snap_k);
    if (sam_on) {
        if (q4_sam_init(&mtp->sam, sam_k, sam_min, sam_cd) == 0) {
            mtp->sam_verify_H = (float *)malloc((size_t)(Q4_MTP_MAX_SNAPS + 1) * Q4_CD * sizeof(float));
        }
    }
    mtp->scr_buf = (float *)malloc((size_t)(4 * 7 * Q4_CD) * sizeof(float));
    mtp->seed_margin = 10.0f;
    mtp->margin_thr = 0.40f;    /* F1a: B=2 is ~1.15x B=1 -> skip only truly uncertain drafts */
    mtp->k2_margin_thr = 1.8f;  /* F3-4: tuned on SM8750 (1.48->1.56 tok/r, +2.7% decode) */
    mtp->k2_second_thr = 0.8f;
    mtp->k3_margin_thr = 2.6f;
    mtp->k3_third_thr  = 1.2f;
    mtp->ema_accept = 0.80f;

    /* F1b: Zero-copy shared 65K shortlist prefix of main lm_head_lo (+104 MiB rpcmem saved!) */
#ifdef Q4_HAS_HEXAGON_NPU
    if (main_m->npu.enabled) {
        if (main_m->dense.lm_head_npu_split && main_m->dense.lm_permuted &&
            main_m->dense.lm_shortlist_n > 0 && main_m->dense.lm_perm) {
            mtp->head_mat          = main_m->dense.lm_head_lo;
            mtp->head_mat.out_dim  = main_m->dense.lm_shortlist_npu > 0
                                     ? main_m->dense.lm_shortlist_npu
                                     : main_m->dense.lm_shortlist_n;
            mtp->head_cpu_rows     = main_m->dense.lm_shortlist_cpu;
            mtp->head_id_map       = main_m->dense.lm_perm;
            mtp->head_id_map_owned = 0;
            mtp->has_shortlist     = 1;
        } else {
            char p_head[512];
            snprintf(p_head, sizeof(p_head), "%s/qwen4_mtp_head.bin", dir);
            int fd_h = open(p_head, O_RDONLY);
            if (fd_h >= 0) {
                uint8_t hbuf[64];
                if (pread_full(fd_h, hbuf, 64, 0) == 0 && memcmp(hbuf, "Q4MHEAD1", 8) == 0) {
                    uint32_t v_short = 0, in_dim = 0, w_off = 0, s_off = 0, b_off = 0, map_off = 0;
                    memcpy(&v_short, hbuf + 8, 4);
                    memcpy(&in_dim,  hbuf + 12, 4);
                    memcpy(&w_off,   hbuf + 16, 4);
                    memcpy(&s_off,   hbuf + 20, 4);
                    memcpy(&b_off,   hbuf + 24, 4);
                    memcpy(&map_off, hbuf + 28, 4);
                    size_t data_sz = (size_t)b_off + (size_t)v_short * 64u - (size_t)w_off;
                    size_t chunk_sz = (data_sz + 4096u + 4095u) & ~4095u;
                    npu_chunk_t ch;
                    if (in_dim == Q4_D && get_mem_avail_mb() > (long)(chunk_sz / (1024 * 1024)) + 300 &&
                        npu_map_chunk(&main_m->npu, chunk_sz, &ch) == 0) {
                        if (pread_full(fd_h, ch.host, data_sz, (off_t)w_off) == 0) {
                            npu_flush_chunk_to_dsp(&main_m->npu, &ch);
                            mtp->head_id_map = (int32_t *)malloc((size_t)v_short * sizeof(int32_t));
                            if (mtp->head_id_map && pread_full(fd_h, mtp->head_id_map, (size_t)v_short * 4u, (off_t)map_off) == 0) {
                                memset(&mtp->head_mat, 0, sizeof(mtp->head_mat));
                                mtp->head_mat.w_va = ch.dsp_va;
                                mtp->head_mat.s_va = ch.dsp_va + (s_off - w_off);
                                mtp->head_mat.b_va = ch.dsp_va + (b_off - w_off);
                                mtp->head_mat.out_dim = (int)v_short;
                                mtp->head_mat.in_dim  = (int)in_dim;
                                mtp->head_mat.bits    = 6;
                                mtp->head_mat.group_size = 64;
                                mtp->head_id_map_owned = 1;
                                mtp->has_shortlist = 1;
                            }
                        }
                    }
                }
#ifdef POSIX_FADV_DONTNEED
                posix_fadvise(fd_h, 0, 0, POSIX_FADV_DONTNEED);
#endif
                close(fd_h);
            }
        }
    }
#endif

    mtp->enabled = 1;
    fprintf(stderr, "[MTP] Loaded Qwen4 MTP drafter (dense=%.1f MB [npu=%d, sh_npu=%d], expert_cache=%d slots [%.0f MB], shortlist=%d [%dN+%dC], snaps=%d, sam=%s(K=%d,min=%d,cd=%d,ring=%d) | MemAvail=%ld MB)\n",
            tot / (1024.0 * 1024.0), mtp_npu_mapped, lw->sh_exp_va != 0u, mtp->experts.n_slots,
            (mtp->experts.n_slots * (double)Q4_EXPERT_STRIDE) / (1024.0 * 1024.0),
            mtp->has_shortlist ? (mtp->head_mat.out_dim + mtp->head_cpu_rows) : Q4_VOCAB,
            mtp->has_shortlist ? mtp->head_mat.out_dim : 0,
            mtp->has_shortlist ? mtp->head_cpu_rows : 0,
            mtp->snaps.n_snaps,
            mtp->sam.enabled ? "on" : "off", mtp->sam.max_k, mtp->sam.min_match, mtp->sam.miss_cooldown,
            mtp->sam.ring_enabled, get_mem_avail_mb());
    return 0;
}

static void mtp_draft_argmax(q4_model_t *m, q4_mtp_t *mtp, const float *x_vec,
                             float *logits_fallback, int32_t *best_tok_out, float *margin_out) {
    (void)mtp;
#ifdef Q4_HAS_HEXAGON_NPU
    if (mtp->has_shortlist && m->npu.enabled) {
        int32_t i1 = 0, i2 = 0;
        float v1 = -1e30f, v2 = -1e30f;
        if (mtp->head_cpu_rows > 0 && m->dense.lm_head_cpu.w &&
            npu_submit_q6_argmax(&m->npu, &mtp->head_mat, x_vec) == 0) {
            xq_cpu_t xq_c;
#if defined(Q4_HAS_ARM_DOT)
            quantize_x_cpu(x_vec, Q4_D, 64, &xq_c);
#endif
            lm_cpu_q6s_ctx_t cctx;
            cctx.w        = (const uint8_t *)m->dense.lm_head_cpu.w;
            cctx.s        = m->dense.lm_head_cpu.s;
            cctx.b        = m->dense.lm_head_cpu.b;
            cctx.M        = mtp->head_cpu_rows;
            cctx.row_base = m->dense.lm_cpu_row_base;
            cctx.B        = 1;
            cctx.x_all    = x_vec;
            cctx.xqs      = &xq_c;
            cpu_pool_run(&m->pool, lm_cpu_q6s_top48_worker, &cctx);
            if (npu_finish_q6_argmax(&m->npu, &i1, &i2, &v1, &v2) == 0) {
                int32_t b1_id = i1;
                float b1_v = v1, b2_v = v2;
                for (int t = 0; t < m->pool.nt; t++) {
                    for (int k = 0; k < Q4_LM_TOPK; k++) {
                        int32_t cid = cctx.top[t][0][k].id;
                        float cv = cctx.top[t][0][k].val;
                        if (cid < 0) continue;
                        if (cv > b1_v) { b2_v = b1_v; b1_v = cv; b1_id = cid; }
                        else if (cv > b2_v) { b2_v = cv; }
                    }
                }
                if (b1_id >= 0 && b1_id < Q4_VOCAB) {
                    *best_tok_out = mtp->head_id_map[b1_id];
                    if (margin_out) *margin_out = b1_v - b2_v;
                    return;
                }
            }
        } else if (npu_run_q6_argmax(&m->npu, &mtp->head_mat, x_vec, &i1, &i2, &v1, &v2) == 0 &&
                   i1 >= 0 && i1 < mtp->head_mat.out_dim) {
            *best_tok_out = mtp->head_id_map[i1];
            if (margin_out) *margin_out = v1 - v2;
            return;
        }
    }
#endif
    run_lm_head(m, x_vec, logits_fallback);
    if (m->has_top48 >= 1) {
        *best_tok_out = m->last_top48[0][0].id;
        if (margin_out) *margin_out = m->last_top48[0][0].val - m->last_top48[0][1].val;
        return;
    }
    int32_t b1 = 0;
    float v1 = -1e30f, v2 = -1e30f;
    for (int i = 0; i < Q4_VOCAB; i++) {
        float v = logits_fallback[i];
        if (v > v1) { v2 = v1; v1 = v; b1 = i; }
        else if (v > v2) { v2 = v; }
    }
    *best_tok_out = b1;
    if (margin_out) *margin_out = v1 - v2;
}

/* Top-48 draft logits for lossless Leviathan et al. speculative rejection sampling (temp > 0).
 * Reuses existing Q4_OP_Q6_TOP48 on the shared 65K shortlist with zero DSP changes. */
static void mtp_draft_top48(q4_model_t *m, q4_mtp_t *mtp, const float *x_vec,
                            float *logits_fallback, q4_top_ent_t *top_out) {
    (void)mtp;
#ifdef Q4_HAS_HEXAGON_NPU
    if (mtp->has_shortlist && m->npu.enabled) {
        if (mtp->head_cpu_rows > 0 && m->dense.lm_head_cpu.w &&
            npu_submit_q6_top48_single(&m->npu, &mtp->head_mat, x_vec) == 0) {
            xq_cpu_t xq_c;
#if defined(Q4_HAS_ARM_DOT)
            quantize_x_cpu(x_vec, Q4_D, 64, &xq_c);
#endif
            lm_cpu_q6s_ctx_t cctx;
            cctx.w        = (const uint8_t *)m->dense.lm_head_cpu.w;
            cctx.s        = m->dense.lm_head_cpu.s;
            cctx.b        = m->dense.lm_head_cpu.b;
            cctx.M        = mtp->head_cpu_rows;
            cctx.row_base = m->dense.lm_cpu_row_base;
            cctx.B        = 1;
            cctx.x_all    = x_vec;
            cctx.xqs      = &xq_c;
            cpu_pool_run(&m->pool, lm_cpu_q6s_top48_worker, &cctx);
            if (npu_finish_q6_top48_single(&m->npu, top_out) == 0) {
                float th = top_out[Q4_LM_TOPK - 1].val;
                int mi = Q4_LM_TOPK - 1;
                for (int t = 0; t < m->pool.nt; t++) {
                    for (int k = 0; k < Q4_LM_TOPK; k++) {
                        int32_t cid = cctx.top[t][0][k].id;
                        float cv = cctx.top[t][0][k].val;
                        if (cid >= 0 && cv > th) cpu_top48_insert(top_out, &th, &mi, cid, cv);
                    }
                }
                cpu_top48_sort_desc(top_out, Q4_LM_TOPK);
                for (int k = 0; k < Q4_LM_TOPK; k++) {
                    int32_t r = top_out[k].id;
                    if (r >= 0 && r < Q4_VOCAB) top_out[k].id = mtp->head_id_map[r];
                    else top_out[k].id = -1;
                }
                return;
            }
        } else if (npu_run_q6_top48_single(&m->npu, &mtp->head_mat, x_vec, top_out) == 0) {
            for (int k = 0; k < Q4_LM_TOPK; k++) {
                int32_t r = top_out[k].id;
                if (r >= 0 && r < mtp->head_mat.out_dim) top_out[k].id = mtp->head_id_map[r];
                else top_out[k].id = -1;
            }
            return;
        }
    }
#endif
    run_lm_head(m, x_vec, logits_fallback);
    if (m->has_top48 >= 1) {
        memcpy(top_out, m->last_top48[0], Q4_LM_TOPK * sizeof(q4_top_ent_t));
        return;
    }
    float th = -1e30f;
    int mi = 0;
    for (int k = 0; k < Q4_LM_TOPK; k++) { top_out[k].id = -1; top_out[k].val = -1e30f; }
    for (int i = 0; i < Q4_VOCAB; i++) {
        if (logits_fallback[i] > th) cpu_top48_insert(top_out, &th, &mi, i, logits_fallback[i]);
    }
    cpu_top48_sort_desc(top_out, Q4_LM_TOPK);
}

static inline int mtp_kv_slot(int rel) {
    if (rel < Q4_MTP_SINK) return rel;
    return Q4_MTP_SINK + ((rel - Q4_MTP_SINK) % (Q4_MTP_RING_CAP - Q4_MTP_SINK));
}

static inline mtp_kv_page_t *mtp_kv_ensure_page(q4_mtp_t *mtp, int page_idx) {
    if (!mtp->kv_pages[page_idx]) {
        mtp->kv_pages[page_idx] = (mtp_kv_page_t *)calloc(1, sizeof(mtp_kv_page_t));
    }
    return mtp->kv_pages[page_idx];
}

static inline void mtp_accum_tok_i8(int g_size, const int8_t (*qq)[Q4_FA_HD], const float *qsc,
                                    const int8_t *kt, float k_scale,
                                    const int8_t *vt, float v_scale,
                                    float *m_max, float *l_sum, float (*acc)[Q4_FA_HD], float *vf) {
    float pw[8];
    int any_active = 0;

    for (int g = 0; g < g_size; g++) {
        int32_t dot = dot_i8_256(qq[g], kt);
        float score = (float)dot * qsc[g] * k_scale;
        if (score > m_max[g]) {
            float rescale = (m_max[g] > -1e20f) ? expf(m_max[g] - score) : 0.0f;
            l_sum[g] = l_sum[g] * rescale + 1.0f;
            m_max[g] = score;
            pw[g] = 1.0f;
            any_active = 1;
            if (rescale != 0.0f) {
#if defined(__aarch64__)
                float32x4_t vr = vdupq_n_f32(rescale);
                for (int d = 0; d < Q4_FA_HD; d += 8) {
                    vst1q_f32(acc[g] + d,     vmulq_f32(vld1q_f32(acc[g] + d),     vr));
                    vst1q_f32(acc[g] + d + 4, vmulq_f32(vld1q_f32(acc[g] + d + 4), vr));
                }
#else
                for (int d = 0; d < Q4_FA_HD; d++) acc[g][d] *= rescale;
#endif
            } else {
                memset(acc[g], 0, Q4_FA_HD * sizeof(float));
            }
        } else if (score >= m_max[g] - 18.0f) {
            float p = expf(score - m_max[g]);
            l_sum[g] += p;
            pw[g] = p;
            any_active = 1;
        } else {
            pw[g] = 0.0f;
        }
    }

    if (!any_active) return;
#if defined(__aarch64__)
    float32x4_t vvs = vdupq_n_f32(v_scale);
    for (int d = 0; d < Q4_FA_HD; d += 16) {
        int8x16_t bv = vld1q_s8(vt + d);
        int16x8_t lo16 = vmovl_s8(vget_low_s8(bv));
        int16x8_t hi16 = vmovl_s8(vget_high_s8(bv));
        vst1q_f32(vf + d +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vvs));
        vst1q_f32(vf + d +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vvs));
        vst1q_f32(vf + d +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vvs));
        vst1q_f32(vf + d + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vvs));
    }
    for (int g = 0; g < g_size; g++) {
        if (pw[g] == 0.0f) continue;
        float32x4_t vp4 = vdupq_n_f32(pw[g]);
        float *ag = acc[g];
        for (int d = 0; d < Q4_FA_HD; d += 8) {
            vst1q_f32(ag + d,     vfmaq_f32(vld1q_f32(ag + d),     vld1q_f32(vf + d),     vp4));
            vst1q_f32(ag + d + 4, vfmaq_f32(vld1q_f32(ag + d + 4), vld1q_f32(vf + d + 4), vp4));
        }
    }
#else
    for (int d = 0; d < Q4_FA_HD; d++) vf[d] = (float)vt[d] * v_scale;
    for (int g = 0; g < g_size; g++) {
        if (pw[g] == 0.0f) continue;
        for (int d = 0; d < Q4_FA_HD; d++) acc[g][d] += pw[g] * vf[d];
    }
#endif
}

typedef struct {
    mtp_kv_page_t * const *pages;
    int B;
    int base_rel;
    int wrapped;
    const int *write_slots; /* [B] ring slots written by this batch */
    const float *q_all;
    const float *gate_all;
    float *o_in_all;
} mtp_ring_attn_ctx_t;

static void mtp_ring_attn_worker(int tid, int nt, void *vctx) {
    const mtp_ring_attn_ctx_t *c = (const mtp_ring_attn_ctx_t *)vctx;
    const int g_size = (c->B == 1) ? 2 : ((c->B == 2) ? 4 : 8);
    const int g_per_kv = 8 / g_size;
    const int total = c->B * Q4_FA_HKV * g_per_kv;
    const float scale = 1.0f / sqrtf((float)Q4_FA_HD);

    for (int job = tid; job < total; job += nt) {
        int b   = job / (Q4_FA_HKV * g_per_kv);
        int rem = job % (Q4_FA_HKV * g_per_kv);
        int kv  = rem / g_per_kv;
        int h0  = kv * 8 + (rem % g_per_kv) * g_size;

        int8_t qq[8][Q4_FA_HD] __attribute__((aligned(64)));
        float  qsc[8];
        float  acc[8][Q4_FA_HD] __attribute__((aligned(64)));
        float  m_max[8], l_sum[8];
        for (int g = 0; g < g_size; g++) {
            const float *qh = c->q_all + ((size_t)b * Q4_FA_HQ + (h0 + g)) * Q4_FA_HD;
            float sc_raw;
            quantize_vec256_i8(qh, qq[g], &sc_raw);
            qsc[g] = sc_raw * scale;
            memset(acc[g], 0, Q4_FA_HD * sizeof(float));
            m_max[g] = -1e30f;
            l_sum[g] = 0.0f;
        }

        float vf[Q4_FA_HD] __attribute__((aligned(64)));
        if (!c->wrapped) {
            int seq_len = c->base_rel + b + 1;
            int n_pages = (seq_len + Q4_MTP_PAGE_TOKENS - 1) / Q4_MTP_PAGE_TOKENS;
            for (int pg = 0; pg < n_pages; pg++) {
                const mtp_kv_page_t *page = c->pages[pg];
                if (!page) continue;
                int lim = (pg == n_pages - 1) ? (seq_len - pg * Q4_MTP_PAGE_TOKENS) : Q4_MTP_PAGE_TOKENS;
                const int8_t (*kp)[Q4_FA_HD] = page->k_q[kv];
                const float  *ks             = page->k_s[kv];
                const int8_t (*vp)[Q4_FA_HD] = page->v_q[kv];
                const float  *vs             = page->v_s[kv];
                for (int t = 0; t < lim; t++) {
                    mtp_accum_tok_i8(g_size, qq, qsc, kp[t], ks[t], vp[t], vs[t], m_max, l_sum, acc, vf);
                }
            }
        } else {
            /* Skip slots overwritten by strictly future tokens b2 > b within this batch */
            int has_skip = (b + 1 < c->B);
            uint64_t skip_mask[Q4_MTP_RING_CAP / 64];
            if (has_skip) {
                memset(skip_mask, 0, sizeof(skip_mask));
                for (int b2 = b + 1; b2 < c->B; b2++) {
                    int s = c->write_slots[b2];
                    skip_mask[s >> 6] |= (1ULL << (s & 63));
                }
            }
            for (int pg = 0; pg < Q4_MTP_MAX_PAGES; pg++) {
                const mtp_kv_page_t *page = c->pages[pg];
                if (!page) continue;
                const int8_t (*kp)[Q4_FA_HD] = page->k_q[kv];
                const float  *ks             = page->k_s[kv];
                const int8_t (*vp)[Q4_FA_HD] = page->v_q[kv];
                const float  *vs             = page->v_s[kv];
                if (!has_skip) {
                    for (int t = 0; t < Q4_MTP_PAGE_TOKENS; t++) {
                        mtp_accum_tok_i8(g_size, qq, qsc, kp[t], ks[t], vp[t], vs[t], m_max, l_sum, acc, vf);
                    }
                } else {
                    int sbase = pg * Q4_MTP_PAGE_TOKENS;
                    for (int t = 0; t < Q4_MTP_PAGE_TOKENS; t++) {
                        int s = sbase + t;
                        if ((skip_mask[s >> 6] >> (s & 63)) & 1ULL) continue;
                        mtp_accum_tok_i8(g_size, qq, qsc, kp[t], ks[t], vp[t], vs[t], m_max, l_sum, acc, vf);
                    }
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
}

/* MTP 1-layer Full Attention (batched B = 1..32, F2a-5: Dual-Chip NPU fa_q/fa_o || Oryon 8-bit fa_k/fa_v + 0-malloc!) */
static void mtp_run_full_attn_batch(q4_model_t *m, q4_mtp_t *mtp, const float *x_all, int B,
                                    const int (*pos3d)[3], float *out_all) {
    const layer_weights_t *lw = &mtp->layer;
    f2a_dec_scr_t *ds = (B <= 4) ? ensure_dec_scratch() : NULL;
    float    *qg_all = ds ? ds->qg  : (float    *)malloc((size_t)B * Q4_FA_HQ * Q4_FA_HD * 2 * sizeof(float));
    float    *k_all  = ds ? ds->k   : (float    *)malloc((size_t)B * Q4_FA_HKV * Q4_FA_HD * sizeof(float));
    float    *v_all  = ds ? ds->v   : (float    *)malloc((size_t)B * Q4_FA_HKV * Q4_FA_HD * sizeof(float));
    xq_cpu_t *xqs    = ds ? ds->xqs : (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));

#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B <= 4 && lw->fa_q.w_va && lw->fa_q.bits == 4) {
        if (B == 1) npu_submit_gemv1(&m->npu, &lw->fa_q, x_all);
        else        npu_submit_q4_gemm1(&m->npu, &lw->fa_q, x_all, B);
        quantize_x_batch(x_all, B, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B, k_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B, v_all);
        if (B == 1) npu_finish_gemv1(&m->npu, Q4_FA_HQ * Q4_FA_HD * 2, qg_all);
        else        npu_finish_q4_gemm1(&m->npu, Q4_FA_HQ * Q4_FA_HD * 2, B, qg_all);
    } else
#endif
    {
        quantize_x_batch(x_all, B, Q4_D, 64, xqs);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_q, x_all, xqs, B, qg_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_k, x_all, xqs, B, k_all);
        qmat_gemm_cpu_preq(&m->pool, &lw->fa_v, x_all, xqs, B, v_all);
    }
    if (!ds) free(xqs);

    float *q_all    = ds ? ds->q    : (float *)malloc((size_t)B * Q4_FA_HQ * Q4_FA_HD * sizeof(float));
    float *gate_all = ds ? ds->gate : (float *)malloc((size_t)B * Q4_FA_HQ * Q4_FA_HD * sizeof(float));
    int base_pos = mtp->pos;
    int base_rel = base_pos - mtp->kv_base;
    if (base_rel < 0) { mtp->kv_base = base_pos; mtp->kv_len = 0; base_rel = 0; }
    int write_slots[Q4_MAX_BATCH];
    float k_tmp[Q4_FA_HD];

    for (int b = 0; b < B; b++) {
        int pos = base_pos + b;
        int pt, ph, pw;
        if (pos3d) {
            pt = pos3d[b][0]; ph = pos3d[b][1]; pw = pos3d[b][2];
        } else {
            int rpos = pos + m->state.rope_delta;
            if (rpos < 0) rpos = 0;
            pt = ph = pw = rpos;
        }
        const float *qgb = qg_all + (size_t)b * Q4_FA_HQ * Q4_FA_HD * 2;
        for (int h = 0; h < Q4_FA_HQ; h++) {
            const float *src = qgb + h * 512;
            float *qd = q_all + ((size_t)b * Q4_FA_HQ + h) * Q4_FA_HD;
            rmsnorm_0centered(src, lw->fa_q_norm, Q4_FA_HD, Q4_FA_HD, qd);
            apply_partial_rope_3d(qd, pt, ph, pw, m->state.rope_inv_freq);
            memcpy(gate_all + ((size_t)b * Q4_FA_HQ + h) * Q4_FA_HD, src + Q4_FA_HD, Q4_FA_HD * sizeof(float));
        }
        int slot = mtp_kv_slot(base_rel + b);
        write_slots[b] = slot;
        mtp_kv_page_t *page = mtp_kv_ensure_page(mtp, slot / Q4_MTP_PAGE_TOKENS);
        int off = slot % Q4_MTP_PAGE_TOKENS;
        const float *kb = k_all + (size_t)b * Q4_FA_HKV * Q4_FA_HD;
        const float *vb = v_all + (size_t)b * Q4_FA_HKV * Q4_FA_HD;
        for (int kv = 0; kv < Q4_FA_HKV; kv++) {
            rmsnorm_0centered(kb + kv * Q4_FA_HD, lw->fa_k_norm, Q4_FA_HD, Q4_FA_HD, k_tmp);
            apply_partial_rope_3d(k_tmp, pt, ph, pw, m->state.rope_inv_freq);
            quantize_vec256_i8(k_tmp, page->k_q[kv][off], &page->k_s[kv][off]);
            quantize_vec256_i8(vb + kv * Q4_FA_HD, page->v_q[kv][off], &page->v_s[kv][off]);
        }
    }

    float *o_in_all = ds ? ds->o_in : (float *)malloc((size_t)B * Q4_FA_HQ * Q4_FA_HD * sizeof(float));
    int wrapped = !(base_rel + B <= Q4_MTP_RING_CAP && mtp->kv_len < Q4_MTP_RING_CAP);
    mtp_ring_attn_ctx_t rc = { mtp->kv_pages, B, base_rel, wrapped, write_slots, q_all, gate_all, o_in_all };
    if (!wrapped && B == 1 && base_rel < 256) mtp_ring_attn_worker(0, 1, &rc);
    else cpu_pool_run(&m->pool, mtp_ring_attn_worker, &rc);

#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && B <= 4 && lw->fa_o.w_va && lw->fa_o.bits == 4) {
        if (B == 1) qmat_gemv1(m, &lw->fa_o, o_in_all, out_all);
        else { npu_submit_q4_gemm1(&m->npu, &lw->fa_o, o_in_all, B); npu_finish_q4_gemm1(&m->npu, Q4_D, B, out_all); }
    } else
#endif
    {
        qmat_gemm_cpu(&m->pool, &lw->fa_o, o_in_all, B, out_all);
    }
    if (!ds) { free(qg_all); free(k_all); free(v_all); free(q_all); free(gate_all); free(o_in_all); }
}

/* MTP 1-layer MoE MLP (batched B = 1..32, CPU-only using mtp->experts cache) */
static void mtp_run_moe_batch(q4_model_t *m, q4_mtp_t *mtp, const float *x_all, int B, float *out_all) {
    const layer_weights_t *lw = &mtp->layer;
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

    expert_cache_t *ec = &mtp->experts;
    ec->clock++;
    uint8_t pinned_stack[264];
    uint8_t *pinned = NULL;
    if (ec->n_slots > 0) {
        if (ec->n_slots <= (int)sizeof(pinned_stack)) {
            memset(pinned_stack, 0, (size_t)ec->n_slots);
            pinned = pinned_stack;
        } else {
            pinned = (uint8_t *)calloc((size_t)ec->n_slots, 1);
        }
    }
    int miss_indices[Q4_N_EXPERTS], n_miss = 0;

    for (int u = 0; u < n_uniq; u++) {
        int key = uexps[u].exp_id; /* layer 0 */
        int slot = ec->key_to_slot[key];
        if (slot >= 0) {
            ec->hits += (uint64_t)uexps[u].n_toks;
            ec->slot_lru[slot] = ec->clock;
            if (pinned) pinned[slot] = 1;
            uexps[u].host_ptr = ec->slots[slot].host;
        } else {
            ec->misses += (uint64_t)uexps[u].n_toks;
            uexps[u].is_miss = 1;
            miss_indices[n_miss++] = u;
        }
    }

    uint8_t *temp_miss = NULL;
    int temp_cnt = 0;
    for (int mi = 0; mi < n_miss; mi++) {
        uniq_exp_t *ue = &uexps[miss_indices[mi]];
        int key = ue->exp_id;
        int victim = -1;
        if (ec->n_slots > 0) {
            uint64_t best_lru = UINT64_MAX;
            for (int s = 0; s < ec->n_slots; s++) {
                if (!pinned[s] && ec->slot_lru[s] < best_lru) {
                    best_lru = ec->slot_lru[s];
                    victim = s;
                    if (best_lru == 0) break;
                }
            }
        }
        if (victim >= 0) {
            if (ec->slot_key[victim] >= 0) ec->key_to_slot[ec->slot_key[victim]] = -1;
            ec->slot_key[victim] = key;
            ec->slot_lru[victim] = ec->clock;
            ec->key_to_slot[key] = victim;
            pinned[victim] = 1;
            ue->host_ptr = ec->slots[victim].host;
        } else {
            temp_cnt++;
        }
    }
    if (temp_cnt > 0) {
        temp_miss = (uint8_t *)malloc((size_t)temp_cnt * Q4_EXPERT_STRIDE);
        int ti = 0;
        for (int mi = 0; mi < n_miss; mi++) {
            uniq_exp_t *ue = &uexps[miss_indices[mi]];
            if (!ue->host_ptr) ue->host_ptr = temp_miss + (size_t)(ti++) * Q4_EXPERT_STRIDE;
        }
    }
    if (pinned && pinned != pinned_stack) free(pinned);

    if (n_miss > 0) {
        batch_miss_io_t io = { ec, 0, uexps, miss_indices, n_miss, 0 };
        atomic_init(&io.next_m, 0);
        cpu_pool_run(&m->pool, batch_miss_io_worker, &io);
    }

    ensure_batch_scratch();
    xq_cpu_t xqs_stack[4];
    xq_cpu_t *xqs = (B <= 4) ? xqs_stack : (xq_cpu_t *)malloc((size_t)B * sizeof(xq_cpu_t));
    quantize_x_batch(x_all, B, Q4_D, 64, xqs);

    int sh_npu_active = 0;
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && lw->sh_exp_va != 0u && B <= 4 && lw->sh_exp_gate.group_size == 64) {
        /* F2a-5 Dual-Chip Overlap: NPU computes shared_expert CONCURRENTLY while 8 Oryon cores compute 8 RAM-pinned routed experts! */
        float g_sh[4];
        gemm_ctx_t ce = { &lw->sh_exp_gate, x_all, xqs, NULL, B, g_sh, 0, 0 };
        if (lw->sh_exp_gate.bits == 4) gemm_q4_g64_slice(0, 1, &ce);
        else gemm_q8_slice(0, 1, &ce);
        for (int b = 0; b < B; b++) g_sh[b] = sigmoid_f(g_sh[b]);
        if (B == 1) {
            slot_loc_t sl = { NULL, lw->sh_exp_va, -1, 0u };
            uint8_t dirty = 0;
            npu_run_moe_submit(&m->npu, 1, &sl, g_sh, x_all, NULL, 0, &dirty);
        } else {
            q4_moe_batch_exp_t me;
            me.exp_va   = lw->sh_exp_va;
            me.tok_mask = (1u << B) - 1u;
            me.w[0] = me.w[1] = me.w[2] = me.w[3] = 0.0f;
            for (int b = 0; b < B; b++) me.w[b] = g_sh[b];
            slot_loc_t sl = { NULL, lw->sh_exp_va, -1, 0u };
            uint8_t dirty = 0;
            npu_run_moe_batch_submit(&m->npu, B, 1, &me, &sl, &dirty, x_all);
        }
        sh_npu_active = 1;
    }
#endif

    float *y_tls = (B <= 4) ? g_y_cpu_tls : (float *)malloc((size_t)m->pool.nt * (size_t)B * Q4_D * sizeof(float));
    moe_batch_work_t bw = { ec, 0, uexps, n_uniq, x_all, xqs, B, 0, y_tls };
    atomic_init(&bw.next_job, 0);
    cpu_pool_run(&m->pool, moe_batch_compute_worker, &bw);

    memset(out_all, 0, (size_t)B * Q4_D * sizeof(float));
    for (int t = 0; t < m->pool.nt; t++) {
        const float *yt = y_tls + (size_t)t * (size_t)B * Q4_D;
        for (int i = 0; i < B * Q4_D; i++) out_all[i] += yt[i];
    }
    if (B > 4) free(y_tls);
    if (temp_miss) free(temp_miss);

#ifdef Q4_HAS_HEXAGON_NPU
    if (sh_npu_active) {
        float y_sh_npu[4 * Q4_D];
        if (B == 1) npu_run_moe_finish(&m->npu, y_sh_npu);
        else        npu_run_moe_batch_finish(&m->npu, B, y_sh_npu);
        for (int i = 0; i < B * Q4_D; i++) out_all[i] += y_sh_npu[i];
        if (B > 4) free(xqs);
        return;
    }
#else
    (void)sh_npu_active;
#endif

    float sg_s[4 * Q4_MOE_INTER], su_s[4 * Q4_MOE_INTER], ysh_s[4 * Q4_D];
    float *sg   = (B <= 4) ? sg_s  : (float *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
    float *su   = (B <= 4) ? su_s  : (float *)malloc((size_t)B * Q4_MOE_INTER * sizeof(float));
    float *y_sh = (B <= 4) ? ysh_s : (float *)malloc((size_t)B * Q4_D * sizeof(float));
    float g_raw[Q4_MAX_BATCH];
    qmat_gemm_cpu_preq(&m->pool, &lw->sh_gate, x_all, xqs, B, sg);
    qmat_gemm_cpu_preq(&m->pool, &lw->sh_up,   x_all, xqs, B, su);
    for (int i = 0; i < B * Q4_MOE_INTER; i++) sg[i] = silu_f(sg[i]) * su[i];
    qmat_gemm_cpu(&m->pool, &lw->sh_down, sg, B, y_sh);
    qmat_gemm_cpu_preq(&m->pool, &lw->sh_exp_gate, x_all, xqs, B, g_raw);
    if (B > 4) free(xqs);
    for (int b = 0; b < B; b++) {
        float g_sh = sigmoid_f(g_raw[b]);
        float *o = out_all + (size_t)b * Q4_D;
        const float *ys = y_sh + (size_t)b * Q4_D;
        for (int d = 0; d < Q4_D; d++) o[d] += g_sh * ys[d];
    }
    if (B > 4) { free(sg); free(su); free(y_sh); }
}

/* Exact Qwen4 MTP forward for B tokens (chunked automatically if B > Q4_MAX_BATCH).
 * Writes the LAST token's collapsed x_out[2048] and pre-mixer H_out[8192]! */
static void mtp_forward_tokens_vis_multi_ex(q4_model_t *m, q4_mtp_t *mtp, const int32_t *toks,
                                            const float *H_in_all, int N,
                                            const q4_vis_inject_t *vis_arr, int n_vis, int vis_shift,
                                            const int (*pos3d)[3],
                                            float *last_x_out, float *last_H_out) {
    if (!mtp || !mtp->enabled || N <= 0) return;
    if (mtp->sam_only) {
        mtp->pos += N;
        mtp->kv_base = mtp->pos;
        mtp->kv_len = 0;
        mtp->has_seed = 0;
        mtp->has_seed_x = 0;
        if (last_x_out) memset(last_x_out, 0, Q4_D * sizeof(float));
        if (last_H_out) memset(last_H_out, 0, Q4_CD * sizeof(float));
        return;
    }
    int has_vis = q4_vis_has_any(vis_arr, n_vis);
    int off = 0;
    while (off < N) {
        int B = N - off;
        if (B > Q4_MAX_BATCH) B = Q4_MAX_BATCH;
        int is_last = (off + B == N);

        int use_scr = (B <= 4 && mtp->scr_buf != NULL);
        float *e_norm   = use_scr ? (mtp->scr_buf + 0 * 4 * Q4_CD) : (float *)malloc((size_t)B * Q4_D * sizeof(float));
        float *proj_e   = use_scr ? (mtp->scr_buf + 1 * 4 * Q4_CD) : (float *)malloc((size_t)B * Q4_D * sizeof(float));
        float *h_norm   = use_scr ? (mtp->scr_buf + 2 * 4 * Q4_CD) : (float *)malloc((size_t)B * Q4_CD * sizeof(float));
        float *proj_h   = use_scr ? (mtp->scr_buf + 3 * 4 * Q4_CD) : (float *)malloc((size_t)B * Q4_CD * sizeof(float));
        float *H_all    = use_scr ? (mtp->scr_buf + 4 * 4 * Q4_CD) : (float *)malloc((size_t)B * Q4_CD * sizeof(float));

        for (int b = 0; b < B; b++) {
            float e[Q4_D];
            int gi = off + b + vis_shift;
            const float *ve = has_vis ? q4_vis_lookup(vis_arr, n_vis, gi) : NULL;
            if (ve) {
                memcpy(e, ve, Q4_D * sizeof(float));
            } else {
                lookup_embed(m, toks[off + b], e);
            }
            rmsnorm_0centered(e, mtp->pre_fc_norm_embedding, Q4_D, Q4_D, e_norm + (size_t)b * Q4_D);
            /* CRITICAL: global RMSNorm across all 8192 dims (group_size = Q4_CD = 8192)! */
            rmsnorm_0centered(H_in_all + (size_t)(off + b) * Q4_CD, mtp->pre_fc_norm_hidden, Q4_CD, Q4_CD, h_norm + (size_t)b * Q4_CD);
        }

#ifdef Q4_HAS_HEXAGON_NPU
        if (m->npu.enabled && m->npu.dense_npu && B <= 4 &&
            mtp->fc_embedding.w_va && mtp->fc_embedding.bits == 4 &&
            mtp->fc_hidden.w_va && mtp->fc_hidden.bits == 4) {
            if (B == 1) {
                qmat_gemv1(m, &mtp->fc_embedding, e_norm, proj_e);
                npu_submit_q4_gemm1(&m->npu, &mtp->fc_hidden, h_norm, Q4_C);
                npu_finish_q4_gemm1(&m->npu, Q4_D, Q4_C, proj_h);
            } else {
                npu_submit_q4_gemm1(&m->npu, &mtp->fc_embedding, e_norm, B);
                npu_finish_q4_gemm1(&m->npu, Q4_D, B, proj_e);
                for (int s0 = 0; s0 < B * Q4_C; s0 += 4) {
                    int sb = B * Q4_C - s0; if (sb > 4) sb = 4;
                    npu_submit_q4_gemm1(&m->npu, &mtp->fc_hidden, h_norm + (size_t)s0 * Q4_D, sb);
                    npu_finish_q4_gemm1(&m->npu, Q4_D, sb, proj_h + (size_t)s0 * Q4_D);
                }
            }
        } else
#endif
        {
            qmat_gemm_cpu(&m->pool, &mtp->fc_embedding, e_norm, B, proj_e);
            /* Project all B*4 streams of 2048 independently via fc_hidden (in chunks of <= Q4_MAX_BATCH) */
            for (int s0 = 0; s0 < B * Q4_C; s0 += Q4_MAX_BATCH) {
                int sb = B * Q4_C - s0;
                if (sb > Q4_MAX_BATCH) sb = Q4_MAX_BATCH;
                qmat_gemm_cpu(&m->pool, &mtp->fc_hidden, h_norm + (size_t)s0 * Q4_D, sb, proj_h + (size_t)s0 * Q4_D);
            }
        }

        for (int b = 0; b < B; b++) {
            const float *pe = proj_e + (size_t)b * Q4_D;
            for (int s = 0; s < Q4_C; s++) {
                const float *ph = proj_h + ((size_t)b * Q4_C + s) * Q4_D;
                float *dst = H_all + ((size_t)b * Q4_C + s) * Q4_D;
                for (int d = 0; d < Q4_D; d++) dst[d] = pe[d] + ph[d];
            }
        }
        if (!use_scr) { free(e_norm); free(proj_e); free(h_norm); free(proj_h); }

        float *Hn_all   = use_scr ? (mtp->scr_buf + 5 * 4 * Q4_CD) : (float *)malloc((size_t)B * Q4_CD * sizeof(float));
        float *x_in_all = use_scr ? (mtp->scr_buf + 6 * 4 * Q4_CD) : (float *)malloc((size_t)B * Q4_D  * sizeof(float));
        float *y_sub    = use_scr ? (mtp->scr_buf + 6 * 4 * Q4_CD + 4 * Q4_D) : (float *)malloc((size_t)B * Q4_D  * sizeof(float));
        float inj_all[Q4_MAX_BATCH * Q4_C];

        hc_collapse_batch(m, &mtp->layer.attn_hc, H_all, B, Hn_all, x_in_all, inj_all);
        mtp_run_full_attn_batch(m, mtp, x_in_all, B, pos3d ? (pos3d + off) : NULL, y_sub);
        for (int b = 0; b < B; b++) {
            float *Hb = H_all + (size_t)b * Q4_CD;
            const float *yb = y_sub + (size_t)b * Q4_D;
            for (int s = 0; s < Q4_C; s++) {
                float w = inj_all[b * Q4_C + s];
                for (int d = 0; d < Q4_D; d++) Hb[s * Q4_D + d] += w * yb[d];
            }
        }

        hc_collapse_batch(m, &mtp->layer.mlp_hc, H_all, B, Hn_all, x_in_all, inj_all);
        mtp_run_moe_batch(m, mtp, x_in_all, B, y_sub);
        for (int b = 0; b < B; b++) {
            float *Hb = H_all + (size_t)b * Q4_CD;
            const float *yb = y_sub + (size_t)b * Q4_D;
            for (int s = 0; s < Q4_C; s++) {
                float w = inj_all[b * Q4_C + s];
                for (int d = 0; d < Q4_D; d++) Hb[s * Q4_D + d] += w * yb[d];
            }
        }

        mtp->pos += B;
        int rel_end = mtp->pos - mtp->kv_base;
        if (rel_end > mtp->kv_len) {
            mtp->kv_len = (rel_end < Q4_MTP_RING_CAP) ? rel_end : Q4_MTP_RING_CAP;
        }

        if (is_last) {
            const float *H_last = H_all + (size_t)(B - 1) * Q4_CD;
            if (last_H_out) memcpy(last_H_out, H_last, Q4_CD * sizeof(float));
            if (last_x_out) hc_collapse(m, &mtp->final_hc, H_last, Hn_all, last_x_out, NULL);
        }

        if (!use_scr) { free(H_all); free(Hn_all); free(x_in_all); free(y_sub); }
        off += B;
    }
}

static void mtp_forward_tokens_vis_ex(q4_model_t *m, q4_mtp_t *mtp, const int32_t *toks,
                                      const float *H_in_all, int N,
                                      const q4_vis_inject_t *vis, int vis_shift,
                                      const int (*pos3d)[3],
                                      float *last_x_out, float *last_H_out) {
    mtp_forward_tokens_vis_multi_ex(m, mtp, toks, H_in_all, N, vis, vis ? 1 : 0, vis_shift, pos3d, last_x_out, last_H_out);
}

static void mtp_forward_tokens_vis(q4_model_t *m, q4_mtp_t *mtp, const int32_t *toks,
                                   const float *H_in_all, int N,
                                   const q4_vis_inject_t *vis, int vis_shift,
                                   float *last_x_out, float *last_H_out) {
    mtp_forward_tokens_vis_multi_ex(m, mtp, toks, H_in_all, N, vis, vis ? 1 : 0, vis_shift, NULL, last_x_out, last_H_out);
}

static void mtp_forward_tokens(q4_model_t *m, q4_mtp_t *mtp, const int32_t *toks,
                               const float *H_in_all, int N, float *last_x_out, float *last_H_out) {
    mtp_forward_tokens_vis_multi_ex(m, mtp, toks, H_in_all, N, NULL, 0, 0, NULL, last_x_out, last_H_out);
}

/* Seed MTP after prompt prefill from tail slice [tail_start .. n_ids-1] paired with tail_H[0 .. n_tail-1].
 * Computes exact 3D MRoPE positions across 1..N images so post-image MTP has zero RoPE drift! */
static void mtp_seed_from_tail_vis_multi_ex(q4_model_t *m, q4_mtp_t *mtp, const int32_t *ids, int n_ids,
                                            int tail_start, const q4_vis_inject_t *vis_arr, int n_vis,
                                            const float *tail_H, int32_t bonus_tok, float *logits_scratch,
                                            int skip_argmax) {
    int n_tail = n_ids - tail_start;
    if (!mtp || !mtp->enabled || n_tail <= 0) return;
    if (mtp->sam_only) {
        mtp->pos = m->state.pos;
        mtp->kv_base = mtp->pos;
        mtp->kv_len = 0;
        mtp->has_seed = 0;
        mtp->has_seed_x = 0;
        mtp->round_appended = 0;
        if (mtp->sam.enabled) {
            q4_sam_push_batch(&mtp->sam, ids, n_ids);
            q4_sam_push(&mtp->sam, bonus_tok);
            int32_t cd[Q4_MTP_MAX_SNAPS];
            int nc = q4_sam_draft(&mtp->sam, cd, mtp->snaps.n_snaps);
            if (nc >= 1) {
                for (int i = 0; i < nc; i++) mtp->sam_drafts[i] = cd[i];
                mtp->sam_pending = nc;
            } else {
                mtp->sam_pending = 0;
            }
        }
        return;
    }
    int32_t *shifted = (int32_t *)malloc((size_t)n_tail * sizeof(int32_t));
    if (!shifted) return;
    for (int i = 0; i < n_tail - 1; i++) shifted[i] = ids[tail_start + i + 1];
    shifted[n_tail - 1] = bonus_tok;

    int (*pos3d)[3] = NULL;
    if (q4_vis_has_any(vis_arr, n_vis)) {
        pos3d = (int (*)[3])malloc((size_t)n_tail * 3 * sizeof(int));
        if (pos3d) {
            int delta_add = 0;
            for (int k = 0; k < n_vis; k++) {
                if (!vis_arr[k].emb || vis_arr[k].n_vis <= 0) continue;
                int max_hw = (vis_arr[k].gh > vis_arr[k].gw) ? vis_arr[k].gh : vis_arr[k].gw;
                delta_add += (max_hw - vis_arr[k].n_vis);
            }
            int prompt_start_pos = m->state.pos - n_ids;
            int old_base_rpos = prompt_start_pos + (m->state.rope_delta - delta_add);
            (void)q4_fill_pos3d_multi(pos3d, n_ids, tail_start, n_tail, old_base_rpos, vis_arr, n_vis);
        }
    }

    mtp_forward_tokens_vis_multi_ex(m, mtp, shifted, tail_H, n_tail, vis_arr, n_vis, tail_start + 1, pos3d, mtp->seed_x, mtp->seed_H);
    mtp->has_seed_x = 1;
    free(pos3d);
    free(shifted);

    if (!skip_argmax) {
        mtp_draft_argmax(m, mtp, mtp->seed_x, logits_scratch, &mtp->seed_tok, &mtp->seed_margin);
        mtp->has_seed = 1;
    } else {
        mtp->has_seed = 0;
    }
    mtp->round_appended = 0;

    if (mtp->sam.enabled) {
        q4_sam_push_batch(&mtp->sam, ids, n_ids);
        q4_sam_push(&mtp->sam, bonus_tok);
        int32_t cd[Q4_MTP_MAX_SNAPS];
        int nc = q4_sam_draft(&mtp->sam, cd, mtp->snaps.n_snaps);
        if (nc >= 2 && (!mtp->has_seed || cd[0] == mtp->seed_tok)) {
            for (int i = 0; i < nc; i++) mtp->sam_drafts[i] = cd[i];
            mtp->sam_pending = nc;
        } else {
            mtp->sam_pending = 0;
        }
    }
}

static void mtp_seed_from_tail_vis_multi(q4_model_t *m, q4_mtp_t *mtp, const int32_t *ids, int n_ids,
                                         int tail_start, const q4_vis_inject_t *vis_arr, int n_vis,
                                         const float *tail_H, int32_t bonus_tok, float *logits_scratch) {
    mtp_seed_from_tail_vis_multi_ex(m, mtp, ids, n_ids, tail_start, vis_arr, n_vis, tail_H, bonus_tok, logits_scratch, 0);
}

static void mtp_seed_from_tail_vis(q4_model_t *m, q4_mtp_t *mtp, const int32_t *ids, int n_ids,
                                   int tail_start, const q4_vis_inject_t *vis,
                                   const float *tail_H, int32_t bonus_tok, float *logits_scratch) {
    mtp_seed_from_tail_vis_multi(m, mtp, ids, n_ids, tail_start, vis, vis ? 1 : 0, tail_H, bonus_tok, logits_scratch);
}

static void mtp_seed_from_prefill_vis(q4_model_t *m, q4_mtp_t *mtp, const int32_t *ids, int n_ids,
                                      const q4_vis_inject_t *vis,
                                      const float *all_H, int32_t bonus_tok, float *logits_scratch) {
    mtp_seed_from_tail_vis(m, mtp, ids, n_ids, 0, vis, all_H, bonus_tok, logits_scratch);
}

static void mtp_seed_from_prefill(q4_model_t *m, q4_mtp_t *mtp, const int32_t *ids, int n_ids,
                                  const float *all_H, int32_t bonus_tok, float *logits_scratch) {
    mtp_seed_from_tail_vis(m, mtp, ids, n_ids, 0, NULL, all_H, bonus_tok, logits_scratch);
}

/* One full lossless MTP speculative round (K drafts = 1..3, greedy verify + adaptive K=1 <-> K=0 gate).
 * Returns number of newly committed tokens (1 .. K+1) written into out_toks[].
 * `cur_tok` is updated to the final committed bonus token for the next round! */
static inline float mtp_ema_thr_scale(const q4_mtp_t *mtp) {
    if (!mtp || mtp->user_thr_override || mtp->rounds < 3) return 1.0f;
    if (mtp->ema_accept >= 0.70f) return 0.75f;
    if (mtp->ema_accept <  0.42f) return 1.35f;
    return 1.0f;
}

static inline void mtp_eff_thresholds_ex(const q4_model_t *m, const q4_mtp_t *mtp,
                                         float *out_m,
                                         float *out_k2_m1, float *out_k2_m2,
                                         float *out_k3_m1, float *out_k3_m3) {
    const int is_loop = (!mtp->user_thr_override && m->loop.loaded && m->loop.mode != Q4_LOOP_OFF);
    const float s = mtp_ema_thr_scale(mtp);
    float m0    = is_loop ? 0.80f : mtp->margin_thr;
    float k2_1  = (is_loop ? 3.0f : mtp->k2_margin_thr) * s;
    float k2_2  = (is_loop ? 1.6f : mtp->k2_second_thr) * s;
    float k3_1  = (is_loop ? 4.2f : mtp->k3_margin_thr) * s;
    float k3_3  = (is_loop ? 2.2f : mtp->k3_third_thr)  * s;
    if (out_m)     *out_m     = m0;
    if (out_k2_m1) *out_k2_m1 = k2_1;
    if (out_k2_m2) *out_k2_m2 = k2_2;
    if (out_k3_m1) *out_k3_m1 = k3_1;
    if (out_k3_m3) *out_k3_m3 = k3_3;
}

static inline void mtp_eff_thresholds(const q4_model_t *m, const q4_mtp_t *mtp,
                                      float *out_m, float *out_k2_m1, float *out_k2_m2) {
    mtp_eff_thresholds_ex(m, mtp, out_m, out_k2_m1, out_k2_m2, NULL, NULL);
}

static inline int mtp_should_try_k3_prob(const q4_model_t *m, const q4_mtp_t *mtp,
                                         float qd0, float qd1) {
    if (!mtp || mtp->snaps.n_snaps < 3) return 0;
    const int is_loop = (m && m->loop.loaded && m->loop.mode != Q4_LOOP_OFF);
    const float s = mtp_ema_thr_scale(mtp);
    float thr0 = (is_loop ? 0.78f : 0.62f) * (s < 1.0f ? 0.90f : (s > 1.0f ? 1.12f : 1.0f));
    float thr1 = (is_loop ? 0.72f : 0.54f) * (s < 1.0f ? 0.90f : (s > 1.0f ? 1.12f : 1.0f));
    if (thr0 > 0.94f) thr0 = 0.94f;
    if (thr1 > 0.92f) thr1 = 0.92f;
    return (qd0 >= thr0 && qd1 >= thr1) ? 1 : 0;
}

static inline void mtp_update_ema(q4_mtp_t *mtp, int K, int accepted) {
    if (!mtp || K <= 0) return;
    mtp->ema_accept = 0.85f * mtp->ema_accept + 0.15f * ((float)accepted / (float)K);
}

/* ---------------- Phase 2: Zero-UFS Tier-1-Only Self-Speculation (for sam_only / trimmed mode) ---------------- */
typedef int32_t (*q4_self_sample_fn)(int step, const q4_top_ent_t *top48, float *out_chosen_prob, void *ud);

typedef struct {
    expert_cache_t *ec;
    int             n_items;
    int             keys[6];
    uint8_t        *dsts[6];
    _Atomic int     next_job;
    uint8_t         ok[6];
} q4_self_prewarm_ctx_t;

static void q4_self_prewarm_io_worker(int tid, int nt, void *vctx) {
    (void)tid; (void)nt;
    q4_self_prewarm_ctx_t *c = (q4_self_prewarm_ctx_t *)vctx;
    expert_cache_t *ec = c->ec;
    const int fd = (ec->fd_direct >= 0) ? ec->fd_direct : ec->fd_normal;
    for (;;) {
        int j = atomic_fetch_add_explicit(&c->next_job, 1, memory_order_relaxed);
        if (j >= c->n_items) break;
        if (ec->xd.enabled) {
            ec_pread_expert_full(ec, c->keys[j], c->dsts[j]);
            c->ok[j] = 1u;
        } else {
            off_t off = (off_t)c->keys[j] * (off_t)Q4_EXPERT_STRIDE;
            c->ok[j] = (pread_full(fd, c->dsts[j], Q4_EXPERT_STRIDE, off) == 0 ||
                        (ec->fd_normal >= 0 && fd != ec->fd_normal &&
                         pread_full(ec->fd_normal, c->dsts[j], Q4_EXPERT_STRIDE, off) == 0)) ? 1u : 0u;
        }
    }
}

static int g_q4_self_spec_opt_in = 0; /* explicit --self-spec CLI opt-in */

static inline int q4_self_spec_env_opt_in(void) {
    static int s_env = -1;
    if (s_env < 0) {
        const char *ev = getenv("Q4_SELF_SPEC");
        s_env = (ev && ev[0] && atoi(ev) > 0) ? 1 : 0;
    }
    return s_env;
}

static inline int q4_self_spec_enabled(const q4_model_t *m, const q4_mtp_t *mtp) {
    if (!m || !mtp || g_q4_no_self_spec) return 0;
    if (!g_q4_self_spec_opt_in && !mtp->self_spec_opt_in && !q4_self_spec_env_opt_in()) return 0;
    if (!mtp->enabled || !mtp->sam_only || mtp->snaps.n_snaps < 1) return 0;
    if (m->loop.loaded && m->loop.mode != Q4_LOOP_OFF) return 0;
    if (m->state.kvswap_n_evicted > 0) return 0;
#ifdef Q4_HAS_HEXAGON_NPU
    if (!m->npu.enabled || m->npu.io_error || !m->dense.lm_head_npu_split) return 0;
    if (m->experts.n_tier1 < 256) return 0;
    return 1;
#else
    return 0;
#endif
}

static int q4_self_spec_draft_k(q4_model_t *m, q4_mtp_t *mtp, int32_t cur_tok, int K_max,
                                int32_t *drafts_out, q4_self_sample_fn sample_fn, void *sample_ud) {
    if (!q4_self_spec_enabled(m, mtp) || K_max < 1 || !drafts_out) return 0;
    if (cur_tok == Q4_TOK_EOS || cur_tok == Q4_TOK_IM_END) return 0;
    if (K_max > 2) K_max = 2;
    if (K_max > mtp->snaps.n_snaps) K_max = mtp->snaps.n_snaps;
    if (m->state.pos + K_max + 2 >= m->state.max_seq) return 0;

    io_pool_wait_copy();
    (void)q4_gdn_sync_to_host(m);

    const int start_pos       = m->state.pos;
    const int64_t saved_p1    = m->state.ple_prev1;
    const int64_t saved_p2    = m->state.ple_prev2;
    const int saved_topk_hint = m->lm_topk_hint;

    memcpy(mtp->snaps.ple_conv[0], m->state.ple_conv_state, 9 * Q4_CD * sizeof(float));
    memcpy(mtp->snaps.qsa_pending_k[0], m->state.qsa_pending_k, sizeof(m->state.qsa_pending_k));
    memcpy(mtp->snaps.qsa_blk_pos3d[0], m->state.qsa_blk_pos3d, sizeof(m->state.qsa_blk_pos3d));

    memset(m->self_spec_cold_cnt, 0, sizeof(m->self_spec_cold_cnt));
    m->self_spec_hit_mass_sum = 0.0f;
    m->self_spec_hit_mass_cnt = 0;
    m->lm_topk_hint = sample_fn ? Q4_LM_TOPK : 2;
    m->self_spec_draft = 1;

    q4_self_prewarm_ctx_t pw_ctx;
    memset(&pw_ctx, 0, sizeof(pw_ctx));
    int pw_slots[6];
    int pw_launched = 0;

    int n_draft = 0;
    for (int step = 0; step < K_max; step++) {
        int32_t in_tok = (step == 0) ? cur_tok : drafts_out[step - 1];
        q4_forward_token_h(m, in_tok, NULL, NULL, 0);
#ifdef Q4_HAS_HEXAGON_NPU
        if (!m->npu.enabled || m->npu.io_error) break;
#endif
        if (m->has_top48 < 1 || m->last_top48[0][0].id < 0) break;

        float avg_hm = (m->self_spec_hit_mass_cnt > 0)
                     ? (m->self_spec_hit_mass_sum / (float)m->self_spec_hit_mass_cnt)
                     : 0.0f;
        if (step == 0 && avg_hm < 0.18f) break;

        q4_top_ent_t step_top[Q4_LM_TOPK];
        memcpy(step_top, m->last_top48[0], sizeof(step_top));

        int32_t d_tok = -1;
        int go_next = 0;
        if (sample_fn) {
            float q_prob = 0.0f;
            d_tok = sample_fn(step, step_top, &q_prob, sample_ud);
            if (d_tok < 0 || d_tok >= Q4_VOCAB) break;
            drafts_out[n_draft++] = d_tok;
            go_next = (step + 1 < K_max && avg_hm >= 0.32f && q_prob >= 0.52f);
        } else {
            d_tok = step_top[0].id;
            float margin = step_top[0].val - step_top[1].val;
            if (step == 0 && margin < 0.55f) break;
            drafts_out[n_draft++] = d_tok;
            go_next = (step + 1 < K_max && avg_hm >= 0.32f && margin >= 1.55f);
        }

        if (d_tok == Q4_TOK_EOS || d_tok == Q4_TOK_IM_END ||
            d_tok == Q4_TOK_THINK_E || d_tok == Q4_TOK_TOOL_CALL_E) {
            go_next = 0;
        }

        /* Overlap UFS 4.0 Tier-2 pre-warm of up to 6 guaranteed cur_tok cold misses behind step 1 CDSP compute! */
        if (step == 0 && go_next && m->experts.n_slots > m->experts.n_tier1 && m->experts.key_to_slot) {
            expert_cache_t *ec = &m->experts;
            pw_ctx.ec = ec;
            for (int l = 0; l < Q4_LAYERS && pw_ctx.n_items < 6; l++) {
                for (int j = 0; j < (int)m->self_spec_cold_cnt[l] && pw_ctx.n_items < 6; j++) {
                    int key = l * Q4_N_EXPERTS + (int)m->self_spec_cold_id[l][j];
                    if (ec->key_to_slot[key] >= 0) continue;
                    int best_v = -1;
                    uint64_t best_lru = UINT64_MAX;
                    for (int s = ec->n_tier1; s < ec->n_slots; s++) {
                        int already = 0;
                        for (int p = 0; p < pw_ctx.n_items; p++) {
                            if (pw_slots[p] == s) { already = 1; break; }
                        }
                        if (already) continue;
                        if (ec->slot_key[s] < 0) { best_v = s; break; }
                        if (ec->slot_lru[s] < best_lru) { best_lru = ec->slot_lru[s]; best_v = s; }
                    }
                    if (best_v < 0) break;
                    int old_k = ec->slot_key[best_v];
                    if (old_k >= 0) ec->key_to_slot[old_k] = -1;
                    ec->slot_key[best_v] = -1;
                    int idx = pw_ctx.n_items++;
                    pw_slots[idx]    = best_v;
                    pw_ctx.keys[idx] = key;
                    pw_ctx.dsts[idx] = ec->slots[best_v].host;
                    pw_ctx.ok[idx]   = 0u;
                }
            }
            if (pw_ctx.n_items > 0) {
                atomic_init(&pw_ctx.next_job, 0);
                io_pool_start_raw(q4_self_prewarm_io_worker, &pw_ctx);
                pw_launched = 1;
            }
        }

        if (!go_next) break;
    }

    if (pw_launched) {
        io_pool_wait();
        expert_cache_t *ec = &m->experts;
        for (int i = 0; i < pw_ctx.n_items; i++) {
            if (pw_ctx.ok[i]) {
                int v = pw_slots[i];
                int key = pw_ctx.keys[i];
                ec->slot_key[v] = key;
                ec->slot_lru[v] = ++ec->clock;
                ec->key_to_slot[key] = v;
                mtp->self_prefetched++;
            }
        }
    }

    m->self_spec_draft = 0;
    m->lm_topk_hint    = saved_topk_hint;
    m->state.pos       = start_pos;
    m->state.ple_prev1 = saved_p1;
    m->state.ple_prev2 = saved_p2;
    memcpy(m->state.ple_conv_state, mtp->snaps.ple_conv[0], 9 * Q4_CD * sizeof(float));
    memcpy(m->state.qsa_pending_k, mtp->snaps.qsa_pending_k[0], sizeof(m->state.qsa_pending_k));
    memcpy(m->state.qsa_blk_pos3d, mtp->snaps.qsa_blk_pos3d[0], sizeof(m->state.qsa_blk_pos3d));
    q4_gdn_mark_host_dirty(m);

    m->self_spec_prefetch_armed = (n_draft > 0) ? 1 : 0;
    return n_draft;
}

static int mtp_speculative_step_greedy(q4_model_t *m, q4_mtp_t *mtp, int K,
                                       int32_t *cur_tok, int32_t *out_toks,
                                       float *verify_logits, float *verify_H) {
    int caller_K = K;
    if (caller_K < 1) caller_K = 1;
    if (caller_K > mtp->snaps.n_snaps) caller_K = mtp->snaps.n_snaps;
    K = caller_K;

    float eff_margin = 0.0f, eff_k2_m1 = 0.0f, eff_k2_m2 = 0.0f, eff_k3_m1 = 0.0f, eff_k3_m3 = 0.0f;
    mtp_eff_thresholds_ex(m, mtp, &eff_margin, &eff_k2_m1, &eff_k2_m2, &eff_k3_m1, &eff_k3_m3);

    int32_t drafts[Q4_MTP_MAX_SNAPS];
    int used_sam = 0;
    int used_self = 0;
    float *vl_use = verify_logits;
    float *vh_use = verify_H;

    if (mtp->sam.enabled && mtp->sam_pending > 0) {
        int use_k = mtp->sam_pending;
        if (use_k > mtp->snaps.n_snaps) use_k = mtp->snaps.n_snaps;
        if (use_k > caller_K) {
            if (!mtp->sam_verify_logits) {
                mtp->sam_verify_logits = (float *)malloc((size_t)(Q4_MTP_MAX_SNAPS + 1) * Q4_VOCAB * sizeof(float));
            }
            if (mtp->sam_verify_H && mtp->sam_verify_logits) {
                vh_use = mtp->sam_verify_H;
                vl_use = mtp->sam_verify_logits;
            } else {
                use_k = caller_K;
            }
        }
        for (int i = 0; i < use_k; i++) drafts[i] = mtp->sam_drafts[i];
        K = use_k;
        mtp->sam_pending = 0;
        mtp->has_seed = 0;
        mtp->round_appended = 0;
        used_sam = 1;
    } else if (mtp->sam_only) {
        double tds0 = now_s();
        int sk = q4_self_spec_draft_k(m, mtp, *cur_tok, caller_K > 2 ? 2 : caller_K, drafts, NULL, NULL);
        mtp->draft_time_s += now_s() - tds0;
        if (sk > 0) {
            K = sk;
            mtp->round_appended = 0;
            used_self = 1;
        } else {
            double tv0 = now_s();
            q4_forward_token_h(m, *cur_tok, verify_logits, verify_H, 0);
            int32_t bonus_tok = q4_model_argmax(m, 0, verify_logits, NULL);
            mtp->verify_time_s += now_s() - tv0;
            if (mtp->sam.enabled) {
                q4_sam_push(&mtp->sam, bonus_tok);
                if (bonus_tok != Q4_TOK_EOS && bonus_tok != Q4_TOK_IM_END) {
                    mtp->sam_pending = q4_sam_draft(&mtp->sam, mtp->sam_drafts, mtp->snaps.n_snaps);
                }
            }
            mtp->skipped_rounds++;
            out_toks[0] = bonus_tok;
            *cur_tok = bonus_tok;
            return 1;
        }
    } else {
        if (mtp->has_seed && eff_margin > 0.0f && mtp->seed_margin < eff_margin) {
            double tv0 = now_s();
            q4_forward_token_h(m, *cur_tok, verify_logits, verify_H, 0);
            int32_t bonus_tok = q4_model_argmax(m, 0, verify_logits, NULL);
            mtp->verify_time_s += now_s() - tv0;

            int n_next_sam = 0;
            if (mtp->sam.enabled) {
                q4_sam_push(&mtp->sam, bonus_tok);
                if (mtp->sam.streak >= 1 && bonus_tok != Q4_TOK_EOS && bonus_tok != Q4_TOK_IM_END) {
                    n_next_sam = q4_sam_draft(&mtp->sam, mtp->sam_drafts, mtp->snaps.n_snaps);
                }
            }

            double td1 = now_s();
            if (n_next_sam > 0 || mtp->sam_only) {
                mtp_forward_tokens(m, mtp, &bonus_tok, verify_H, 1, NULL, NULL);
                mtp->sam_pending = n_next_sam;
                mtp->has_seed = 0;
                mtp->has_seed_x = 0;
            } else {
                mtp_forward_tokens(m, mtp, &bonus_tok, verify_H, 1, mtp->seed_x, mtp->seed_H);
                mtp->has_seed_x = 1;
                mtp_draft_argmax(m, mtp, mtp->seed_x, verify_logits, &mtp->seed_tok, &mtp->seed_margin);
                mtp->has_seed = 1;
                mtp->sam_pending = 0;
                if (mtp->sam.enabled && bonus_tok != Q4_TOK_EOS && bonus_tok != Q4_TOK_IM_END) {
                    int32_t cd[Q4_MTP_MAX_SNAPS];
                    int nc = q4_sam_draft(&mtp->sam, cd, mtp->snaps.n_snaps);
                    if (nc >= 2 && cd[0] == mtp->seed_tok) {
                        for (int i = 0; i < nc; i++) mtp->sam_drafts[i] = cd[i];
                        mtp->sam_pending = nc;
                    }
                }
            }
            mtp->round_appended = 0;
            mtp->draft_time_s += now_s() - td1;
            mtp->skipped_rounds++;
            out_toks[0] = bonus_tok;
            *cur_tok = bonus_tok;
            return 1;
        }

        int eff_K = K;
        if (eff_K >= 3 && eff_k3_m1 > 0.0f && mtp->seed_margin < eff_k3_m1) {
            eff_K = 2;
        }
        if (eff_K >= 2 && eff_k2_m1 > 0.0f && mtp->seed_margin < eff_k2_m1) {
            eff_K = 1;
        }

        double td0 = now_s();
        float h_prev[Q4_CD];
        int n_draft = 0;
        mtp->round_appended = 0;

        if (mtp->has_seed) {
            drafts[n_draft++] = mtp->seed_tok;
            memcpy(h_prev, mtp->seed_H, sizeof(h_prev));
            mtp->has_seed = 0;
        } else {
            q4_forward_token(m, *cur_tok, verify_logits, 0);
            int32_t nt = q4_model_argmax(m, 0, verify_logits, NULL);
            if (mtp->sam.enabled) {
                q4_sam_push(&mtp->sam, nt);
                mtp->sam_pending = q4_sam_draft(&mtp->sam, mtp->sam_drafts, mtp->snaps.n_snaps);
            }
            out_toks[0] = nt;
            *cur_tok = nt;
            return 1;
        }

        float x_d[Q4_D], h_next[Q4_CD];
        while (n_draft < eff_K) {
            int32_t prev_t = drafts[n_draft - 1];
            if (prev_t == Q4_TOK_EOS || prev_t == Q4_TOK_IM_END) {
                eff_K = n_draft;
                break;
            }
            mtp_forward_tokens(m, mtp, &prev_t, h_prev, 1, x_d, h_next);
            mtp->round_appended++;
            float d_margin = 10.0f;
            int32_t d_tok = 0;
            mtp_draft_argmax(m, mtp, x_d, verify_logits, &d_tok, &d_margin);
            if (n_draft == 1 && eff_k2_m2 > 0.0f && d_margin < eff_k2_m2) {
                mtp->pos--;
                int rel_end = mtp->pos - mtp->kv_base;
                if (rel_end < 0) rel_end = 0;
                if (mtp->kv_len < Q4_MTP_RING_CAP) mtp->kv_len = rel_end;
                mtp->round_appended--;
                eff_K = 1;
                break;
            }
            if (n_draft == 2 && eff_k3_m3 > 0.0f && d_margin < eff_k3_m3) {
                mtp->pos--;
                int rel_end = mtp->pos - mtp->kv_base;
                if (rel_end < 0) rel_end = 0;
                if (mtp->kv_len < Q4_MTP_RING_CAP) mtp->kv_len = rel_end;
                mtp->round_appended--;
                eff_K = 2;
                break;
            }
            drafts[n_draft++] = d_tok;
            if (n_draft == 2 && eff_K >= 3 && eff_k3_m3 > 0.0f && d_margin < eff_k3_m3) {
                eff_K = 2;
                break;
            }
            memcpy(h_prev, h_next, sizeof(h_prev));
        }
        K = eff_K;
        mtp->draft_time_s += now_s() - td0;
    }

    /* 2. Target model batched verify: [cur_tok, draft[0], ..., draft[K-1]] (B = K + 1) */
    double tv0 = now_s();
    int32_t vtoks[Q4_MTP_MAX_SNAPS + 1];
    vtoks[0] = *cur_tok;
    for (int k = 0; k < K; k++) vtoks[k + 1] = drafts[k];

    int start_pos = m->state.pos;
    q4_forward_batch(m, vtoks, K + 1, vl_use, 1, vh_use, &mtp->snaps);

    /* 3. Exact lossless greedy verification */
    int accepted = 0;
    int32_t bonus_tok = 0;
    for (int k = 0; k < K; k++) {
        int32_t target_tok = q4_model_argmax(m, k, vl_use + (size_t)k * Q4_VOCAB, NULL);
        if (target_tok == drafts[k]) {
            out_toks[accepted++] = drafts[k];
        } else {
            bonus_tok = target_tok;
            break;
        }
    }
    if (accepted == K) {
        bonus_tok = q4_model_argmax(m, K, vl_use + (size_t)K * Q4_VOCAB, NULL);
    }
    out_toks[accepted] = bonus_tok;
    int n_emitted = accepted + 1;
    q4_loop_commit_batch_stats(&m->loop, n_emitted);

    /* 4. Exact 0-ULP Lazy-Replay rollback of main model if accepted < K */
    if (accepted < K) {
        q4_mtp_restore_snap(&m->state, m->layers, &m->pool, &mtp->snaps, accepted, start_pos + accepted + 1);
        q4_gdn_mark_host_dirty(m);
    }
    mtp->verify_time_s += now_s() - tv0;

    int n_next_sam = 0;
    if (mtp->sam.enabled) {
        if (used_sam) q4_sam_feedback(&mtp->sam, K, accepted);
        q4_sam_push_batch(&mtp->sam, out_toks, n_emitted);
        if ((mtp->sam_only || mtp->sam.streak >= 1) && bonus_tok != Q4_TOK_EOS && bonus_tok != Q4_TOK_IM_END) {
            n_next_sam = q4_sam_draft(&mtp->sam, mtp->sam_drafts, mtp->snaps.n_snaps);
        }
    }
    if (used_self) {
        mtp->self_rounds++;
        mtp->self_drafts   += (uint64_t)K;
        mtp->self_accepted += (uint64_t)accepted;
    }

    /* 5. Sync MTP cache & produce next round's seed_tok (or skip argmax scan on hot SAM streak!) */
    double td1 = now_s();
    int keep_appended = (accepted < mtp->round_appended) ? accepted : mtp->round_appended;
    int trim = mtp->round_appended - keep_appended;
    if (trim > 0) {
        mtp->pos -= trim;
        int rel_end = mtp->pos - mtp->kv_base;
        if (rel_end < 0) rel_end = 0;
        if (mtp->kv_len < Q4_MTP_RING_CAP) mtp->kv_len = rel_end;
    }

    int32_t sync_toks[Q4_MTP_MAX_SNAPS + 1];
    float sync_H[(Q4_MTP_MAX_SNAPS + 1) * Q4_CD];
    int n_sync = 0;
    for (int j = keep_appended; j < accepted; j++) {
        sync_toks[n_sync] = drafts[j];
        memcpy(sync_H + (size_t)n_sync * Q4_CD, vh_use + (size_t)j * Q4_CD, Q4_CD * sizeof(float));
        n_sync++;
    }
    sync_toks[n_sync] = bonus_tok;
    memcpy(sync_H + (size_t)n_sync * Q4_CD, vh_use + (size_t)accepted * Q4_CD, Q4_CD * sizeof(float));
    n_sync++;

    if (n_next_sam > 0 || mtp->sam_only) {
        mtp_forward_tokens(m, mtp, sync_toks, sync_H, n_sync, NULL, NULL);
        mtp->sam_pending = n_next_sam;
        mtp->has_seed = 0;
        mtp->has_seed_x = 0;
    } else {
        mtp_forward_tokens(m, mtp, sync_toks, sync_H, n_sync, mtp->seed_x, mtp->seed_H);
        mtp->has_seed_x = 1;
        mtp_draft_argmax(m, mtp, mtp->seed_x, verify_logits, &mtp->seed_tok, &mtp->seed_margin);
        mtp->has_seed = 1;
        mtp->sam_pending = 0;
        if (mtp->sam.enabled && bonus_tok != Q4_TOK_EOS && bonus_tok != Q4_TOK_IM_END) {
            int32_t cd[Q4_MTP_MAX_SNAPS];
            int nc = q4_sam_draft(&mtp->sam, cd, mtp->snaps.n_snaps);
            if (nc >= 2 && cd[0] == mtp->seed_tok) {
                for (int i = 0; i < nc; i++) mtp->sam_drafts[i] = cd[i];
                mtp->sam_pending = nc;
            }
        }
    }
    mtp->round_appended = 0;
    mtp->draft_time_s += now_s() - td1;

    mtp->rounds++;
    mtp->total_drafts   += (uint64_t)K;
    mtp->total_accepted += (uint64_t)accepted;
    if (!used_sam && !used_self) mtp_update_ema(mtp, K, accepted);

    *cur_tok = bonus_tok;
    return n_emitted;
}

#endif /* QWEN4_MTP_H */
