#ifndef NEMO5_SPEC_H
#define NEMO5_SPEC_H

/*
 * nemo5_spec.h — Phase 3 Lossless Speculative Decoding for Mistral 5 Nano:
 *   1. Zero-Weight Suffix Automaton + 3-Gram Prompt Lookup + 32K Cross-Session Ring (n5_sam_t)
 *   2. Native mtp_layers.0 Draft Head (n5_mtp_t, 49.5 MiB dense + 512 Q2.33_5L experts:
 *      either 968 MiB RAM-pinned [0 UFS I/O!] or compact W-TinyLFU cached!)
 *   3. Batched B=2..4 Trunk Verification (n5_verify_batch) with:
 *      - R^768 routed expert deduplication across all B_alive tokens (1x UFS read!)
 *      - Mid-Flight Lossless Batch Truncation (drops divergent tail drafts mid-layer!)
 *      - 100% Bit-Exact GDP State Rollback (O(1) swap for a=0, fast replay for a=1..2)
 *      - Single-Sweep 4-Shard Batched lm_head (4 x 262K FP32 = 4.00 MiB <= 4.25 MiB IO_Y!)
 *      - Exact Leviathan Rejection Sampling (100% lossless at greedy & temp=1.0, min_p=0.005!)
 */

/* ---------------- 1. Zero-Weight SAM + 3-Gram Prompt Lookup + 32K Cross-Session Ring ---------------- */
#define N5_SAM_PL_SETS   4096
#define N5_SAM_PL_WAYS   4
#define N5_SAM_RING_CAP  32768
#define N5_SAM_RING_MASK (N5_SAM_RING_CAP - 1)
#define N5_SAM_MAX_DRAFT 5
#define N5_SPEC_MAX_B    6
#define N5_SPEC_MAX_DRAFT (N5_SPEC_MAX_B - 1)
#define N5_DRAFT_DIST_MAX 64
#define N5_DRAFT_SRC_NONE 0
#define N5_DRAFT_SRC_SAM  1
#define N5_DRAFT_SRC_MTP  2
#define N5_DRAFT_SRC_SELF 3

typedef struct {
    int     n;
    int32_t ids[N5_DRAFT_DIST_MAX];
    float   probs[N5_DRAFT_DIST_MAX];
} n5_draft_dist_t;

typedef struct {
    int enabled;
    int max_k;
    int cooldown;
    int streak;

    int32_t *hist;
    int      hist_len;
    int      hist_cap;
    int32_t *pl_tbl;    /* [4096 x 4] newest positions in hist (3-gram) */
    int32_t *pl2_tbl;   /* [4096 x 2] Dalga 2B: 2-gram fallback for Turkish suffixes & JSON keys */

    int32_t *ring_toks; /* [32768] cross-session persistent ring */
    int32_t *ring_pl;   /* [4096 x 4] monotonic ring pos */
    int64_t  ring_total;

    uint64_t rounds, drafts, accepted, ring_hits;
} n5_sam_t;

static inline uint32_t n5_sam_hash2(int32_t a, int32_t b) {
    uint32_t h = (uint32_t)a * 2654435761u ^ ((uint32_t)b * 2246822519u);
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
    return h;
}

static inline uint32_t n5_sam_hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = (uint32_t)a * 2654435761u;
    h ^= (uint32_t)b * 2246822519u;
    h = (h << 13) | (h >> 19);
    h ^= (uint32_t)c * 3266489917u;
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
    return h;
}

static inline int n5_sam_is_stop(int32_t t) {
    return (t == N5_TOK_EOS || t == N5_TOK_INST_END || t == N5_TOK_THINK_END ||
            t == N5_TOK_ARGS || t == N5_TOK_TCALL);
}

static inline int n5_sam_init(n5_sam_t *s, int max_k) {
    memset(s, 0, sizeof(*s));
    s->enabled = 1;
    s->max_k = (max_k > 0 && max_k <= N5_SAM_MAX_DRAFT) ? max_k : 3;
    s->hist_cap = 8192;
    s->hist = (int32_t *)malloc((size_t)s->hist_cap * sizeof(int32_t));
    s->pl_tbl = (int32_t *)malloc((size_t)(N5_SAM_PL_SETS * N5_SAM_PL_WAYS) * sizeof(int32_t));
    s->pl2_tbl = (int32_t *)malloc((size_t)(N5_SAM_PL_SETS * 2) * sizeof(int32_t));
    s->ring_toks = (int32_t *)malloc((size_t)N5_SAM_RING_CAP * sizeof(int32_t));
    s->ring_pl = (int32_t *)malloc((size_t)(N5_SAM_PL_SETS * N5_SAM_PL_WAYS) * sizeof(int32_t));
    if (!s->hist || !s->pl_tbl || !s->pl2_tbl || !s->ring_toks || !s->ring_pl) {
        free(s->hist); free(s->pl_tbl); free(s->pl2_tbl); free(s->ring_toks); free(s->ring_pl);
        memset(s, 0, sizeof(*s));
        return -1;
    }
    memset(s->pl_tbl, 0xFF, (size_t)(N5_SAM_PL_SETS * N5_SAM_PL_WAYS) * sizeof(int32_t));
    memset(s->pl2_tbl, 0xFF, (size_t)(N5_SAM_PL_SETS * 2) * sizeof(int32_t));
    memset(s->ring_toks, 0xFF, (size_t)N5_SAM_RING_CAP * sizeof(int32_t));
    memset(s->ring_pl, 0xFF, (size_t)(N5_SAM_PL_SETS * N5_SAM_PL_WAYS) * sizeof(int32_t));
    return 0;
}

static inline void n5_sam_free(n5_sam_t *s) {
    free(s->hist); free(s->pl_tbl); free(s->pl2_tbl); free(s->ring_toks); free(s->ring_pl);
    memset(s, 0, sizeof(*s));
}

/* Dalga 2B: Persistent Cross-Session SAM Ring save/load (sam_ring.bin = 128 KB, atomic rename!) */
static inline int n5_sam_save_ring(const n5_sam_t *s, const char *path) {
    if (!s || !s->enabled || !s->ring_toks || !path || s->ring_total < 8) return 0;
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    uint32_t hdr[4] = { 0x524D4153u /* "SAMR" */, 1u, (uint32_t)(s->ring_total & 0xFFFFFFFFu), (uint32_t)(s->ring_total >> 32) };
    fwrite(hdr, 4, 4, f);
    fwrite(s->ring_toks, sizeof(int32_t), N5_SAM_RING_CAP, f);
    int err = ferror(f) || fflush(f) != 0;
    fclose(f);
    if (err) { remove(tmp); return -2; }
#ifdef _WIN32
    remove(path);
#endif
    if (rename(tmp, path) != 0) { remove(tmp); return -3; }
    return 0;
}

static inline int n5_sam_load_ring(n5_sam_t *s, const char *path) {
    if (!s || !s->enabled || !s->ring_toks || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[4] = {0};
    if (fread(hdr, 4, 4, f) != 4 || hdr[0] != 0x524D4153u || hdr[1] != 1u ||
        fread(s->ring_toks, sizeof(int32_t), N5_SAM_RING_CAP, f) != N5_SAM_RING_CAP) {
        fclose(f);
        return -2;
    }
    fclose(f);
    s->ring_total = (int64_t)((uint64_t)hdr[2] | ((uint64_t)hdr[3] << 32));
    memset(s->ring_pl, 0xFF, (size_t)(N5_SAM_PL_SETS * N5_SAM_PL_WAYS) * sizeof(int32_t));
    int64_t start = (s->ring_total > N5_SAM_RING_CAP) ? (s->ring_total - N5_SAM_RING_CAP) : 0;
    for (int64_t rp = start + 2; rp < s->ring_total; rp++) {
        int32_t a = s->ring_toks[(size_t)((rp - 2) & N5_SAM_RING_MASK)];
        int32_t b = s->ring_toks[(size_t)((rp - 1) & N5_SAM_RING_MASK)];
        int32_t c = s->ring_toks[(size_t)(rp & N5_SAM_RING_MASK)];
        if (a < 0 || b < 0 || c < 0) continue;
        uint32_t set = n5_sam_hash3(a, b, c) & (N5_SAM_PL_SETS - 1u);
        int32_t *w = s->ring_pl + (size_t)set * N5_SAM_PL_WAYS;
        w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = (int32_t)(rp & 0x7FFFFFFF);
    }
    return 0;
}

static inline void n5_sam_reset_session(n5_sam_t *s) {
    if (!s->enabled) return;
    /* Archive active session into persistent 32K ring before reset */
    if (s->hist_len >= 8) {
        int start = (s->hist_len > 8192) ? (s->hist_len - 8192) : 0;
        s->ring_toks[(size_t)(s->ring_total & N5_SAM_RING_MASK)] = -1;
        s->ring_total++;
        for (int i = start; i < s->hist_len; i++) {
            int64_t rp = s->ring_total++;
            s->ring_toks[(size_t)(rp & N5_SAM_RING_MASK)] = s->hist[i];
            if (i - start >= 2) {
                uint32_t set = n5_sam_hash3(s->hist[i-2], s->hist[i-1], s->hist[i]) & (N5_SAM_PL_SETS - 1u);
                int32_t *w = s->ring_pl + (size_t)set * N5_SAM_PL_WAYS;
                w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = (int32_t)(rp & 0x7FFFFFFF);
            }
        }
    }
    s->hist_len = 0;
    s->cooldown = 0;
    s->streak = 0;
    memset(s->pl_tbl, 0xFF, (size_t)(N5_SAM_PL_SETS * N5_SAM_PL_WAYS) * sizeof(int32_t));
    if (s->pl2_tbl) memset(s->pl2_tbl, 0xFF, (size_t)(N5_SAM_PL_SETS * 2) * sizeof(int32_t));
}

static inline void n5_sam_feed(n5_sam_t *s, int32_t tok) {
    if (!s->enabled || tok < 0) return;
    if (s->hist_len >= s->hist_cap) {
        int nc = s->hist_cap * 2;
        if (nc > 131072) return;
        int32_t *nh = (int32_t *)realloc(s->hist, (size_t)nc * sizeof(int32_t));
        if (!nh) return;
        s->hist = nh; s->hist_cap = nc;
    }
    int pos = s->hist_len++;
    s->hist[pos] = tok;
    if (pos >= 1 && s->pl2_tbl) {
        uint32_t set2 = n5_sam_hash2(s->hist[pos - 1], tok) & (N5_SAM_PL_SETS - 1u);
        int32_t *w2 = s->pl2_tbl + (size_t)set2 * 2u;
        w2[1] = w2[0]; w2[0] = pos;
    }
    if (pos >= 2) {
        uint32_t set = n5_sam_hash3(s->hist[pos-2], s->hist[pos-1], tok) & (N5_SAM_PL_SETS - 1u);
        int32_t *w = s->pl_tbl + (size_t)set * N5_SAM_PL_WAYS;
        w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = pos;
    }
}

/* Propose up to max_k lossless draft tokens by longest suffix match (session hist -> 32K cross-session ring) */
static inline int n5_sam_draft(n5_sam_t *s, int32_t *out, int max_k) {
    if (!s->enabled || s->hist_len < 3 || max_k <= 0) return 0;
    if (s->cooldown > 0) { s->cooldown--; return 0; }
    if (max_k > s->max_k) max_k = s->max_k;
    int n = s->hist_len;
    int32_t t0 = s->hist[n - 3], t1 = s->hist[n - 2], t2 = s->hist[n - 1];
    uint32_t set = n5_sam_hash3(t0, t1, t2) & (N5_SAM_PL_SETS - 1u);

    /* 1. Search current session prompt+output history (recency-first, longest suffix tie-break) */
    int best_p = -1, best_len = 0;
    const int32_t *w = s->pl_tbl + (size_t)set * N5_SAM_PL_WAYS;
    for (int k = 0; k < N5_SAM_PL_WAYS; k++) {
        int p = w[k];
        if (p < 2 || p >= n - 1) continue;
        if (s->hist[p] == t2 && s->hist[p - 1] == t1 && s->hist[p - 2] == t0) {
            int mlen = 3;
            while (mlen < 32 && p - mlen >= 0 && n - 1 - mlen >= 0 &&
                   s->hist[p - mlen] == s->hist[n - 1 - mlen]) mlen++;
            if (mlen > best_len) { best_len = mlen; best_p = p; }
        }
    }
    if (best_p >= 0 && best_len >= 3) {
        int want = (best_len >= 5 || s->streak >= 2) ? max_k : (max_k < 2 ? max_k : 2);
        int cnt = 0;
        for (int i = 1; i <= want && best_p + i < n; i++) {
            int32_t d = s->hist[best_p + i];
            if (n5_sam_is_stop(d)) break;
            out[cnt++] = d;
        }
        return cnt;
    }

    /* 2. Search 32K cross-session ring bank */
    if (s->ring_total >= 4) {
        const int32_t *rw = s->ring_pl + (size_t)set * N5_SAM_PL_WAYS;
        int64_t rmin = (s->ring_total > N5_SAM_RING_CAP) ? (s->ring_total - N5_SAM_RING_CAP + 4) : 2;
        for (int k = 0; k < N5_SAM_PL_WAYS; k++) {
            int32_t rp31 = rw[k];
            if (rp31 < 2) continue;
            int64_t base = (s->ring_total & ~0x7FFFFFFFLL) | (int64_t)rp31;
            if (base >= s->ring_total) base -= 0x80000000LL;
            if (base < rmin || base >= s->ring_total - 1) continue;
            if (s->ring_toks[(size_t)(base & N5_SAM_RING_MASK)] == t2 &&
                s->ring_toks[(size_t)((base - 1) & N5_SAM_RING_MASK)] == t1 &&
                s->ring_toks[(size_t)((base - 2) & N5_SAM_RING_MASK)] == t0) {
                int cnt = 0;
                int want = (max_k < 2) ? max_k : 2;
                for (int i = 1; i <= want && base + i < s->ring_total; i++) {
                    int32_t d = s->ring_toks[(size_t)((base + i) & N5_SAM_RING_MASK)];
                    if (d < 0 || n5_sam_is_stop(d)) break;
                    out[cnt++] = d;
                }
                if (cnt > 0) { s->ring_hits++; return cnt; }
            }
        }
    }
    /* 3. Dalga 2B: Conservative 2-gram fallback (1 draft token when streak >= 1 or JSON/Turkish repeat!) */
    if (s->pl2_tbl && s->streak >= 1 && n >= 2) {
        uint32_t set2 = n5_sam_hash2(t1, t2) & (N5_SAM_PL_SETS - 1u);
        const int32_t *w2 = s->pl2_tbl + (size_t)set2 * 2u;
        for (int k = 0; k < 2; k++) {
            int p = w2[k];
            if (p >= 1 && p < n - 1 && s->hist[p] == t2 && s->hist[p - 1] == t1) {
                int32_t d = s->hist[p + 1];
                if (d >= 0 && !n5_sam_is_stop(d)) { out[0] = d; return 1; }
            }
        }
    }
    return 0;
}

/* ---------------- 2. Native mtp_layers.0 Speculative Draft Head ---------------- */
typedef struct {
    int        loaded;
    int        pinned_ram;  /* 1 = all 512 Q2.33 experts pinned (968 MiB); 0 = UFS stream */
    int        shared_only; /* Dalga 2C: 1 = ZERO-RAM Shared-Expert-Only MTP (49.5 MiB dense, 0 MiB routed experts!) */
    n5_mmap_t  dense_map;
    n5_dent_t *dents;
    uint32_t   n_dents;

    n5_file_t  exp_file;
    uint8_t   *pinned_exps; /* [512 * N5K_Q233_EXP_STRIDE] if pinned_ram==1 */
    uint8_t   *stream_bufs[N5_TOP_K]; /* fallback O_DIRECT buffers if pinned_ram==0 */

    /* Megatron fusion + 1-layer Sparse MQA + Shortcut MoE weights */
    const float *norm_e, *norm_h, *norm_out;
    n5_q4_t      linear;   /* [3072, 6144] */
    const float *att_norm;
    n5_q4_t      dsa_qkv;  /* [4608, 3072] */
    n5_q4_t      dsa_wo;   /* [3072, 4096] */
    const float *idx_qn_w, *idx_qn_b, *idx_kn_w, *idx_kn_b;
    n5_bf16_t    idx_wqb, idx_wkw;
    const float *ffn_norm, *sc_norm, *rbias, *rnorm;
    n5_bf16_t    gate;
    n5_q8_t      down, up;
    n5_q4_t      sh_w1, sh_w2;

    /* MTP 1-layer Paged Symmetric Q8 KV & Indexer cache (0 B upfront, 163 KB/256 toks) */
    int            max_seq;
    int            pos;
    n5_dsa_page_t *pages[N5_MAX_KV_PAGES];

    /* Telemetry */
    uint64_t   rounds, drafts, accepted;
    double     t_draft;
} n5_mtp_t;

static const void *n5_mtp_find(const n5_mtp_t *mtp, const char *name, int *err) {
    for (uint32_t i = 0; i < mtp->n_dents; i++) {
        if (strcmp(mtp->dents[i].name, name) == 0) return mtp->dense_map.base + mtp->dents[i].off;
    }
    fprintf(stderr, "[N5-MTP] Missing tensor: %s\n", name);
    if (err) *err = 1;
    return NULL;
}

static void n5_mtp_load_q4(n5_model_t *m, n5_mtp_t *mtp, n5_q4_t *dst, const char *p, int M, int K, int *err) {
    char n1[96], n2[96], n3[96];
    snprintf(n1, sizeof(n1), "%s.w", p);
    snprintf(n2, sizeof(n2), "%s.s", p);
    snprintf(n3, sizeof(n3), "%s.b", p);
    dst->w = (const uint32_t *)n5_mtp_find(mtp, n1, err);
    dst->s = (const uint16_t *)n5_mtp_find(mtp, n2, err);
    dst->b = (const uint16_t *)n5_mtp_find(mtp, n3, err);
    dst->M = M; dst->K = K; dst->tile32_va = 0;
#ifdef N5_HAS_NPU
    if (m->npu.enabled && dst->w && dst->s && dst->b) {
        dst->tile32_va = n5_npu_stage_tile32_rows(&m->npu, (const uint8_t *)dst->w, dst->s, dst->b, M, K, 64);
    }
#else
    (void)m;
#endif
}

static void n5_mtp_free(n5_mtp_t *mtp) {
    if (!mtp) return;
    for (int i = 0; i < N5_MAX_KV_PAGES; i++) { free(mtp->pages[i]); mtp->pages[i] = NULL; }
    n5_aligned_free(mtp->pinned_exps);
    for (int i = 0; i < N5_TOP_K; i++) n5_aligned_free(mtp->stream_bufs[i]);
    free(mtp->dents);
    n5_mmap_close(&mtp->dense_map);
    n5_file_close(&mtp->exp_file);
    memset(mtp, 0, sizeof(*mtp));
}

static int n5_mtp_load(n5_model_t *m, n5_mtp_t *mtp, const char *dir, int pin_ram) {
    memset(mtp, 0, sizeof(*mtp));
    mtp->max_seq = m->max_seq;
    mtp->shared_only = (pin_ram == 2) ? 1 : 0;
    char pd[512], pe[512];
    snprintf(pd, sizeof(pd), "%s/nemo5_mtp_dense_q4.bin", dir);
    snprintf(pe, sizeof(pe), "%s/nemo5_mtp_experts_q233.bin", dir);
    if (n5_mmap_open(&mtp->dense_map, pd) != 0) return -1;
    uint64_t want_sz = (uint64_t)N5_N_EXPERTS * (uint64_t)N5K_Q233_EXP_STRIDE;
    if (!mtp->shared_only) {
        if (n5_file_open(&mtp->exp_file, pe, 1) != 0) {
            /* Graceful auto-fallback to Zero-RAM Shared-Only MTP if experts file absent! */
            mtp->shared_only = 1;
        } else if (mtp->exp_file.size != want_sz) {
            fprintf(stderr, "[N5-MTP] Bad MTP experts size %llu != %llu\n",
                    (unsigned long long)mtp->exp_file.size, (unsigned long long)want_sz);
            goto fail;
        }
    }
    if (mtp->dense_map.size < 16 || memcmp(mtp->dense_map.base, "Q4DENSE1", 8) != 0) goto fail;
    memcpy(&mtp->n_dents, mtp->dense_map.base + 8, 4);
    if (mtp->n_dents == 0 || mtp->n_dents > 4096u ||
        16ULL + (uint64_t)mtp->n_dents * 112ULL > (uint64_t)mtp->dense_map.size) goto fail;
    mtp->dents = (n5_dent_t *)malloc((size_t)mtp->n_dents * sizeof(n5_dent_t));
    if (!mtp->dents) goto fail;
    const uint8_t *tp = mtp->dense_map.base + 16;
    for (uint32_t i = 0; i < mtp->n_dents; i++) {
        memcpy(mtp->dents[i].name, tp, 96);
        mtp->dents[i].name[95] = 0;
        memcpy(&mtp->dents[i].off, tp + 96, 8);
        memcpy(&mtp->dents[i].size, tp + 104, 8);
        if (mtp->dents[i].off > (uint64_t)mtp->dense_map.size ||
            mtp->dents[i].size > (uint64_t)mtp->dense_map.size - mtp->dents[i].off) goto fail;
        tp += 112;
    }

    int err = 0;
    mtp->norm_e   = (const float *)n5_mtp_find(mtp, "mtp.norm_e", &err);
    mtp->norm_h   = (const float *)n5_mtp_find(mtp, "mtp.norm_h", &err);
    mtp->norm_out = (const float *)n5_mtp_find(mtp, "mtp.norm_out", &err);
    n5_mtp_load_q4(m, mtp, &mtp->linear,  "mtp.linear",  N5_DIM, 2 * N5_DIM, &err);
    mtp->att_norm = (const float *)n5_mtp_find(mtp, "mtp.att_norm", &err);
    n5_mtp_load_q4(m, mtp, &mtp->dsa_qkv, "mtp.dsa_qkv", N5_DSA_QKV_DIM, N5_DIM, &err);
    n5_mtp_load_q4(m, mtp, &mtp->dsa_wo,  "mtp.dsa_wo",  N5_DIM, N5_DSA_Q_DIM, &err);
    mtp->idx_qn_w = (const float *)n5_mtp_find(mtp, "mtp.idx_qn_w", &err);
    mtp->idx_qn_b = (const float *)n5_mtp_find(mtp, "mtp.idx_qn_b", &err);
    mtp->idx_wqb  = (n5_bf16_t){ (const uint16_t *)n5_mtp_find(mtp, "mtp.idx_wqb", &err), 512, N5_DIM };
    mtp->idx_wkw  = (n5_bf16_t){ (const uint16_t *)n5_mtp_find(mtp, "mtp.idx_wkw", &err), 132, N5_DIM };
    mtp->idx_kn_w = (const float *)n5_mtp_find(mtp, "mtp.idx_kn_w", &err);
    mtp->idx_kn_b = (const float *)n5_mtp_find(mtp, "mtp.idx_kn_b", &err);
    mtp->ffn_norm = (const float *)n5_mtp_find(mtp, "mtp.ffn_norm", &err);
    mtp->sc_norm  = (const float *)n5_mtp_find(mtp, "mtp.sc_norm", &err);
    mtp->gate     = (n5_bf16_t){ (const uint16_t *)n5_mtp_find(mtp, "mtp.gate", &err), N5_N_EXPERTS, N5_DIM };
    mtp->rbias    = (const float *)n5_mtp_find(mtp, "mtp.rbias", &err);
    mtp->down     = (n5_q8_t){ (const int8_t *)n5_mtp_find(mtp, "mtp.down.w", &err),
                               (const uint16_t *)n5_mtp_find(mtp, "mtp.down.s", &err), N5_LATENT_DIM, N5_DIM };
    mtp->rnorm    = (const float *)n5_mtp_find(mtp, "mtp.rnorm", &err);
    mtp->up       = (n5_q8_t){ (const int8_t *)n5_mtp_find(mtp, "mtp.up.w", &err),
                               (const uint16_t *)n5_mtp_find(mtp, "mtp.up.s", &err), N5_DIM, N5_LATENT_DIM };
    n5_mtp_load_q4(m, mtp, &mtp->sh_w1, "mtp.sh_w1", N5_EXP_HIDDEN, N5_DIM, &err);
    n5_mtp_load_q4(m, mtp, &mtp->sh_w2, "mtp.sh_w2", N5_DIM, N5_EXP_HIDDEN, &err);
    if (err) goto fail;

#ifdef N5_HAS_NPU
    if (m->npu.enabled) n5_npu_flush_all_chunks(&m->npu);
#endif

    /* Lazy paged KV: allocated on-demand per 256 tokens in n5_mtp_step (0 B upfront!) */

    /* Check MemAvailable before pinning 968 MiB in Host RAM (leave >= 780 MiB headroom) */
    int avail = n5_mem_available_mb();
    if (mtp->shared_only) {
        fprintf(stderr, "[N5-MTP] Zero-RAM Shared-Only MTP ready (49.5 MiB dense, 0 B routed experts, 1-shard 65K draft lm_head!)\n");
    } else if (pin_ram && (avail < 0 || avail > 1750)) {
        mtp->pinned_exps = (uint8_t *)n5_aligned_alloc(4096, (size_t)want_sz);
        if (mtp->pinned_exps) {
            double t0 = n5_now_s();
            if (n5_file_pread(&mtp->exp_file, mtp->pinned_exps, (size_t)want_sz, 0) == 0) {
                mtp->pinned_ram = 1;
                fprintf(stderr, "[N5-MTP] Pinned 512 Q2.33_5L experts (968 MiB, 0-UFS!) in %.2fs\n", n5_now_s() - t0);
            } else {
                n5_aligned_free(mtp->pinned_exps); mtp->pinned_exps = NULL;
            }
        }
    }
    if (!mtp->shared_only && !mtp->pinned_ram) {
        for (int i = 0; i < N5_TOP_K; i++) {
            mtp->stream_bufs[i] = (uint8_t *)n5_aligned_alloc(4096, N5K_Q233_EXP_STRIDE);
            if (!mtp->stream_bufs[i]) goto fail;
        }
        fprintf(stderr, "[N5-MTP] Loaded (streaming Q2.33_5L experts mode, avail=%d MiB)\n", avail);
    }
    mtp->loaded = 1;
    return 0;
fail:
    n5_mtp_free(mtp);
    return -3;
}

/* Single exact Megatron mtp_layers.0 step: (tok_id, h_prev) -> h_out + optional logits */
static int n5_mtp_step(n5_model_t *m, n5_mtp_t *mtp, int32_t tok_id, const float *h_prev,
                       float *h_out, int compute_logits) {
    if (!mtp->loaded || mtp->pos >= mtp->max_seq) return -1;
    if (tok_id < 0 || tok_id >= N5_VOCAB) tok_id = N5_TOK_UNK;
    /* Protect zero-copy NPU lm_head logits inside io_buf before MTP overwrites io_buf! */
    if (!compute_logits && m->logits_ptr && m->logits_ptr != m->logits) {
        memcpy(m->logits, m->logits_ptr, (size_t)N5_VOCAB * sizeof(float));
        m->logits_ptr = m->logits;
    }
    double t0 = n5_now_s();

    /* 1. Megatron input fusion: u = [RMSNorm(embed(tok)) || RMSNorm(h_prev)] -> mtp_linear */
    uint16_t emb_bf16[N5_DIM];
    if (n5_file_pread(&m->embed_file, emb_bf16, sizeof(emb_bf16), (uint64_t)tok_id * sizeof(emb_bf16)) != 0)
        return -2;
    float emb_f[N5_DIM], u_cat[2 * N5_DIM], x[N5_DIM];
    for (int i = 0; i < N5_DIM; i++) emb_f[i] = n5_bf16_to_f32(emb_bf16[i]);
    n5_rmsnorm(emb_f, mtp->norm_e, u_cat, N5_DIM, N5_RMS_EPS);
    n5_rmsnorm(h_prev, mtp->norm_h, u_cat + N5_DIM, N5_DIM, N5_RMS_EPS);
    n5_q4_gemv(m, &mtp->linear, u_cat, x);

    /* 2. Overlap Hexagon v79 mtp->dsa_qkv (7.59 MiB) ASYNC behind 10-expert Q2.33 MoE! */
    n5_scratch_t *sc = m->sc;
    n5_rmsnorm(x, mtp->att_norm, sc->x_att, N5_DIM, N5_RMS_EPS);
    int dsa_qkv_async = 0;
    (void)dsa_qkv_async;
#ifdef N5_HAS_NPU
    if (m->npu.enabled && mtp->dsa_qkv.tile32_va &&
        n5_npu_tile32_start(&m->npu, mtp->dsa_qkv.tile32_va, N5_DSA_QKV_DIM, N5_DIM, sc->x_att,
                            Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
        dsa_qkv_async = 1;
    }
#endif

    /* 3. Shortcut MoE Prologue (skipped in Zero-RAM Shared-Only MTP -> 0 MiB RAM, 0 ms expert compute!) */
    if (!mtp->shared_only) {
        n5_rmsnorm(x, mtp->sc_norm, sc->x_sc, N5_DIM, N5_RMS_EPS);
        float g_logits[N5_N_EXPERTS], scores[N5_N_EXPERTS], keys[N5_N_EXPERTS];
        n5_bf16_gemv(m, &mtp->gate, sc->x_sc, g_logits);
        for (int e = 0; e < N5_N_EXPERTS; e++) { scores[e] = n5_sigmoid(g_logits[e]); keys[e] = scores[e] + mtp->rbias[e]; }
        int top_ids[N5_TOP_K]; float top_w[N5_TOP_K]; uint8_t used[N5_N_EXPERTS];
        memset(used, 0, sizeof(used));
        float wsum = 0.0f;
        for (int k = 0; k < N5_TOP_K; k++) {
            int best = 0; float bv = -1e30f;
            for (int e = 0; e < N5_N_EXPERTS; e++) if (!used[e] && keys[e] > bv) { bv = keys[e]; best = e; }
            used[best] = 1; top_ids[k] = best; top_w[k] = scores[best]; wsum += scores[best];
        }
        float inv_w = (wsum > 1e-12f) ? (N5_ROUTED_SCALE / wsum) : 0.0f;
        for (int k = 0; k < N5_TOP_K; k++) top_w[k] *= inv_w;

        n5_q8_gemv(m, &mtp->down, sc->x_sc, sc->z_in);
        n5_zquant_t zq;
        n5_quantize_z768(sc->z_in, 1, &zq);
        memset(sc->z_acc, 0, sizeof(sc->z_acc));

        const uint8_t *eb_ptrs[N5_TOP_K];
        float eb_rws[N5_TOP_K];
        int n_eb = 0;
        for (int k = 0; k < N5_TOP_K; k++) {
            if (mtp->pinned_ram) {
                eb_ptrs[n_eb] = mtp->pinned_exps + (size_t)top_ids[k] * (size_t)N5K_Q233_EXP_STRIDE;
                eb_rws[n_eb] = top_w[k];
                n_eb++;
            } else {
                if (n5_file_pread(&mtp->exp_file, mtp->stream_bufs[k], N5K_Q233_EXP_STRIDE,
                                  (uint64_t)top_ids[k] * (uint64_t)N5K_Q233_EXP_STRIDE) == 0) {
                    eb_ptrs[n_eb] = mtp->stream_bufs[k];
                    eb_rws[n_eb] = top_w[k];
                    n_eb++;
                }
            }
        }
        if (n_eb > 0) {
            n5_wave_job_t wj;
            wj.exp_ptrs = eb_ptrs; wj.exp_rw = eb_rws; wj.n_exps = n_eb;
            wj.is_q233 = 1; wj.z_f32 = sc->z_in; wj.zq = &zq;
            atomic_store_explicit(&wj.next_exp, 0, memory_order_relaxed);
            n5_pool_run(&m->pool, n5_expert_wave_worker, &wj);
            for (int t = 0; t < m->pool.nt; t++) {
                for (int i = 0; i < N5_LATENT_DIM; i++) sc->z_acc[i] += wj.thread_z[t][i];
            }
        }
        n5_rmsnorm(sc->z_acc, mtp->rnorm, sc->z_norm, N5_LATENT_DIM, N5_RMS_EPS);
        n5_q8_gemv(m, &mtp->up, sc->z_norm, sc->routed_out);
    } else {
        memset(sc->routed_out, 0, sizeof(sc->routed_out));
    }

    /* 4. Finish MTP Sparse MQA + DSA Indexer */
#ifdef N5_HAS_NPU
    if (dsa_qkv_async) {
        if (n5_npu_tile32_finish(&m->npu, N5_DSA_QKV_DIM, Q4_NPU_IO_Y_OFF, sc->qkvg) != 0)
            n5_q4_gemv(m, &mtp->dsa_qkv, sc->x_att, sc->qkvg);
    } else
#endif
    {
        n5_q4_gemv(m, &mtp->dsa_qkv, sc->x_att, sc->qkvg);
    }

    int pos = mtp->pos;
    int pi = pos >> N5K_KV_PAGE_SHIFT;
    if (pi < 0 || pi >= N5_MAX_KV_PAGES) return -3;
    if (!mtp->pages[pi]) {
        mtp->pages[pi] = (n5_dsa_page_t *)calloc(1, sizeof(n5_dsa_page_t));
        if (!mtp->pages[pi]) return -3;
    }
    n5_dsa_page_t *pg = mtp->pages[pi];
    int lt = pos & N5K_KV_PAGE_MASK;
    float ikw[132], ik_f32[N5_IDX_HD];
    n5_bf16_gemv(m, &mtp->idx_wkw, sc->x_att, ikw);
    n5_layernorm(ikw, mtp->idx_kn_w, mtp->idx_kn_b, ik_f32, N5_IDX_HD, N5_IDX_EPS);
    pg->ik_sc[lt] = n5_quant_sym_i8(ik_f32, pg->ik[lt], N5_IDX_HD);

    const float *kp = sc->qkvg + N5_DSA_Q_DIM;
    const float *vp = sc->qkvg + N5_DSA_Q_DIM + N5_DSA_HD;
    pg->k_sc[lt] = n5_quant_sym_i8(kp, pg->k[lt], N5_DSA_HD);
    pg->v_sc[lt] = n5_quant_sym_i8(vp, pg->v[lt], N5_DSA_HD);

    int seq_len = pos + 1;
    int sel_buf[N5_IDX_TOPK];
    int n_sel = seq_len;
    const int *sel = NULL;
    if (seq_len > N5_IDX_TOPK) {
        float q_in[N5_DIM], iq[512];
        n5_layernorm(sc->x_att, mtp->idx_qn_w, mtp->idx_qn_b, q_in, N5_DIM, N5_IDX_EPS);
        n5_bf16_gemv(m, &mtp->idx_wqb, q_in, iq);
        float w_scale = 1.0f / sqrtf((float)(N5_IDX_HD * N5_IDX_HEADS));
        n5_idx_score_job_t sj;
        sj.pages = mtp->pages; sj.iq = iq; sj.seq_len = seq_len; sj.sc_out = sc->idx_ents;
        atomic_store_explicit(&sj.next_t, 0, memory_order_relaxed);
        for (int h = 0; h < 4; h++) {
            sj.iw[h] = ikw[128 + h] * w_scale;
            sj.iq_sc[h] = n5_quant_sym_i8(iq + h * N5_IDX_HD, sj.iq_q[h], N5_IDX_HD);
        }
        n5_pool_run(&m->pool, n5_idx_score_worker, &sj);
        n5_quickselect_topk(sc->idx_ents, seq_len, N5_IDX_TOPK);
        for (int i = 0; i < N5_IDX_TOPK; i++) sel_buf[i] = sc->idx_ents[i].pos;
        n_sel = N5_IDX_TOPK; sel = sel_buf;
    }
    n5_dsa_attn_job_t aj = { sc->qkvg, mtp->pages, sel, n_sel, sc->dsa_scores, sc->dsa_o, 0 };
    n5_pool_run(&m->pool, n5_dsa_attn_worker, &aj);
    n5_q4_gemv(m, &mtp->dsa_wo, sc->dsa_o, sc->mix_out);
    for (int i = 0; i < N5_DIM; i++) x[i] += sc->mix_out[i];

    /* 5. Shared Expert + Final MTP Norm */
    n5_rmsnorm(x, mtp->ffn_norm, sc->x_ffn, N5_DIM, N5_RMS_EPS);
    n5_q4_gemv(m, &mtp->sh_w1, sc->x_ffn, sc->sh_h);
    n5_clamped_relu2_buf(sc->sh_h, N5_EXP_HIDDEN);
    n5_q4_gemv(m, &mtp->sh_w2, sc->sh_h, sc->sh_out);
    for (int i = 0; i < N5_DIM; i++) x[i] += sc->sh_out[i] + sc->routed_out[i];
    n5_rmsnorm(x, mtp->norm_out, h_out, N5_DIM, N5_RMS_EPS);
    mtp->pos++;

    if (compute_logits) {
#ifdef N5_HAS_NPU
        /* Dalga 2C + CS fix: In Zero-RAM Shared-Only MTP, run single NPU call on Shard 0 (65K) OR CS Hot Head (32K)! */
        if (mtp->shared_only && m->npu.enabled) {
            uint32_t fast_va = 0u;
            int fast_rows = 0;
            if (m->lm_head_va[0]) {
                fast_va = m->lm_head_va[0];
                fast_rows = 65536;
            } else if (m->lm_cs.loaded && m->lm_cs.hot_npu_va &&
                       m->lm_cs.n_hot > 0u && m->lm_cs.n_hot <= (uint32_t)N5_VOCAB) {
                fast_va = m->lm_cs.hot_npu_va;
                fast_rows = (int)m->lm_cs.n_hot;
            }
            if (fast_va &&
                n5_npu_tile32_start(&m->npu, fast_va, fast_rows, N5_DIM, h_out, Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0 &&
                n5_npu_tile32_finish(&m->npu, fast_rows, Q4_NPU_IO_Y_OFF, m->logits) == 0) {
                m->logits_ptr = m->logits;
                mtp->t_draft += n5_now_s() - t0;
                return 0;
            }
        }
#endif
        n5_compute_lm_head_b1(m, h_out);
    }
    mtp->t_draft += n5_now_s() - t0;
    return 0;
}

/* Draft K tokens autoregressively using mtp_layers.0 (greedy argmax -> fast & highest acceptance!)
 * Leaves MTP KV entries populated at [saved_pos .. saved_pos + got - 1]; caller sets
 * mtp->pos = saved_pos + 1 + n_acc after verification (0 ms KV sync!). */
static int n5_mtp_draft_k(n5_model_t *m, n5_mtp_t *mtp, int32_t seed_tok, const float *h_trunk,
                          int K, int32_t *out_draft, int *out_saved_pos) {
    if (!mtp->loaded || K <= 0) return 0;
    int saved_pos = mtp->pos;
    if (out_saved_pos) *out_saved_pos = saved_pos;
    float h_cur[N5_DIM], h_nxt[N5_DIM];
    memcpy(h_cur, h_trunk, sizeof(h_cur));
    int32_t cur = seed_tok;
    int got = 0;
#ifdef N5_HAS_NPU
    int scan_v = N5_VOCAB;
    if (mtp->shared_only && m->npu.enabled) {
        if (m->lm_head_va[0]) scan_v = 65536;
        else if (m->lm_cs.loaded && m->lm_cs.hot_npu_va &&
                 m->lm_cs.n_hot > 0u && m->lm_cs.n_hot <= (uint32_t)N5_VOCAB) scan_v = (int)m->lm_cs.n_hot;
    }
#else
    int scan_v = N5_VOCAB;
#endif
    float old_margin = m->cs_margin;
    m->cs_margin = 0.05f; /* MTP drafting is always greedy argmax -> maximum Cauchy-Schwarz pruning! */
    for (int k = 0; k < K; k++) {
        if (n5_mtp_step(m, mtp, cur, h_cur, h_nxt, 1) != 0) break;
        const float *lg = m->logits_ptr;
        int32_t best = 0; float bv = lg[0];
        for (int i = 1; i < scan_v; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
        if (best == N5_TOK_EOS) break;
        out_draft[got++] = best;
        memcpy(h_cur, h_nxt, sizeof(h_cur));
        cur = best;
    }
    m->cs_margin = old_margin;
    return got;
}

/* ---------------- 3. Batched B=2..6 Trunk Verification + Tier-1 Self-Spec + Fused CDSP GDP ---------------- */
#define N5_SPEC_RING        16
#define N5_PREF_LA_SLOTS    32  /* la_ptrs[0..31] dedicated to draft-time UFS union prefetch (60.5 MiB ION) */
#define N5_SPEC_PREF_MAX_PIN 180

typedef struct {
    int      active;
    uint64_t queued_bm[N5_N_MOE][N5_N_EXPERTS / 64]; /* 28 x 8 = 1,792 B union deduplication bitmap */
    int8_t   la_slot_for_exp[N5_TOTAL_EXPERTS];      /* -1 or [0..N5_PREF_LA_SLOTS-1] */
    int      la_exp_in_slot[N5_PREF_LA_SLOTS];       /* -1 or gexp assigned to la_ptrs[s] */
    int16_t  pin_slots[N5_SPEC_PREF_MAX_PIN];        /* temp-pinned ecache slots for active round */
    int      n_pinned;
    int      n_enqueued;
    int      rr_cursor;
} n5_spec_prefetch_t;

typedef struct {
    float *rep_qkvg;      /* [32][5][18432] host fallback ONLY when !gdp_ion_ok (0 B when ION active!) */
    float *rep_db;        /* [32][5][96]    =  60 KiB */
    float *b_logits;      /* [6][262144]    =  6.00 MiB batched FP32 logits */
    float *b_h_trunk;     /* [6][3072]      =  72 KiB post-final_norm hidden states */
    float *v_streams;     /* [6][3][3072] */
    float *v_x, *v_xsc, *v_qkvg, *v_mid, *v_out, *v_out2, *v_zin, *v_zacc, *v_znorm, *v_ha, *v_hb;
    float *v_tzacc;       /* [8][6][768] = 144 KiB thread-local accumulators */
    float *v_db;          /* [6][96] */
    int8_t *v_q8q;        /* [6][3072] */
    float *v_q8s;         /* [6][48] */
    uint16_t *v_bf16;     /* [6][3072] */
    float    *v_ikw;      /* [6][132] */
    n5_spec_prefetch_t pref;
    int    initialized;
    uint64_t truncations;
    uint64_t total_verify_rounds;
    uint64_t total_draft_verified;
    uint64_t total_draft_accepted;
    uint64_t self_rounds;
    uint64_t self_drafts;
    uint64_t self_accepted;
    uint64_t pref_enqueued;
    uint64_t pref_hits;
    double   t_self_draft;
} n5_spec_bufs_t;

static void n5_spec_bufs_free(n5_spec_bufs_t *sb);

static int n5_spec_bufs_init_ex(n5_model_t *m, n5_spec_bufs_t *sb) {
    if (sb->initialized) {
        if (m && !m->gdp_alt_ok) return n5_gdp_ensure_alt_bank(m);
        return 0;
    }
    memset(sb, 0, sizeof(*sb));
    if (m && n5_gdp_ensure_alt_bank(m) != 0) return -1;
    int need_host_rep = 1;
#ifdef N5_HAS_NPU
    if (m && m->gdp_ion_ok && m->gdp_cdsp_spec_ok && m->gdp_rep_qkvg_va) need_host_rep = 0;
#endif
    if (need_host_rep) {
        sb->rep_qkvg = (float *)malloc((size_t)N5_N_GDP * (size_t)N5_SPEC_MAX_DRAFT * N5_GDP_QKVG_DIM * sizeof(float));
        if (!sb->rep_qkvg) return -1;
    }
    sb->rep_db      = (float *)malloc((size_t)N5_N_GDP * (size_t)N5_SPEC_MAX_DRAFT * 96u * sizeof(float));
    sb->b_logits    = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_VOCAB * sizeof(float));
    sb->b_h_trunk   = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_DIM * sizeof(float));
    sb->v_streams   = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_N_STREAMS * N5_DIM * sizeof(float));
    sb->v_x         = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_DIM * sizeof(float));
    sb->v_xsc       = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_DIM * sizeof(float));
    sb->v_qkvg      = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_GDP_QKVG_DIM * sizeof(float));
    sb->v_mid       = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_FFN_DIM * sizeof(float));
    sb->v_out       = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_DIM * sizeof(float));
    sb->v_out2      = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_DIM * sizeof(float));
    sb->v_zin       = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_LATENT_DIM * sizeof(float));
    sb->v_zacc      = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_LATENT_DIM * sizeof(float));
    sb->v_znorm     = (float *)malloc((size_t)N5_SPEC_MAX_B * N5_LATENT_DIM * sizeof(float));
    sb->v_ha        = (float *)malloc((size_t)N5_SPEC_MAX_B * 6144u * sizeof(float));
    sb->v_hb        = (float *)malloc((size_t)N5_SPEC_MAX_B * 6144u * sizeof(float));
    sb->v_tzacc     = (float *)malloc((size_t)N5_MAX_THREADS * (size_t)N5_SPEC_MAX_B * N5_LATENT_DIM * sizeof(float));
    sb->v_db        = (float *)malloc((size_t)N5_SPEC_MAX_B * 96u * sizeof(float));
    sb->v_q8q       = (int8_t *)malloc((size_t)N5_SPEC_MAX_B * N5_DIM);
    sb->v_q8s       = (float *)malloc((size_t)N5_SPEC_MAX_B * (N5_DIM / 64u) * sizeof(float));
    sb->v_bf16      = (uint16_t *)malloc((size_t)N5_SPEC_MAX_B * N5_DIM * sizeof(uint16_t));
    sb->v_ikw       = (float *)malloc((size_t)N5_SPEC_MAX_B * 132u * sizeof(float));
    if (!sb->rep_db || !sb->b_logits || !sb->b_h_trunk ||
        !sb->v_streams || !sb->v_x || !sb->v_xsc || !sb->v_qkvg || !sb->v_mid || !sb->v_out || !sb->v_out2 ||
        !sb->v_zin || !sb->v_zacc || !sb->v_znorm || !sb->v_ha || !sb->v_hb || !sb->v_tzacc || !sb->v_db ||
        !sb->v_q8q || !sb->v_q8s || !sb->v_bf16 || !sb->v_ikw) {
        sb->initialized = 1;
        n5_spec_bufs_free(sb);
        return -1;
    }
    sb->initialized = 1;
    return 0;
}

static inline int n5_spec_bufs_init(n5_spec_bufs_t *sb, uint32_t exp_stride) {
    (void)exp_stride;
    return n5_spec_bufs_init_ex(NULL, sb);
}

static void n5_spec_bufs_free(n5_spec_bufs_t *sb) {
    if (!sb || !sb->initialized) return;
    free(sb->rep_qkvg); free(sb->rep_db);
    free(sb->b_logits); free(sb->b_h_trunk);
    free(sb->v_streams); free(sb->v_x); free(sb->v_xsc); free(sb->v_qkvg); free(sb->v_mid);
    free(sb->v_out); free(sb->v_out2); free(sb->v_zin); free(sb->v_zacc); free(sb->v_znorm);
    free(sb->v_ha); free(sb->v_hb); free(sb->v_tzacc); free(sb->v_db);
    free(sb->v_q8q); free(sb->v_q8s); free(sb->v_bf16); free(sb->v_ikw);
    memset(sb, 0, sizeof(*sb));
}

typedef struct {
    int            is_q233;
    int            B_alive;
    int            n_exps;
    const uint8_t *const *exp_ptrs;
    const int     *exp_ids;
    const uint8_t *exp_mask;
    const float  (*exp_w)[N5_SPEC_MAX_B];
    const float   *B_zin;
    const n5_zquant_t *B_zq;
    float         *tzacc; /* [nt][N5_SPEC_MAX_B][768] */
    uint64_t       thread_nz[N5_MAX_THREADS];
    uint64_t       thread_calls[N5_MAX_THREADS];
    atomic_int     next_e;
} n5_ver_wave_t;

static void n5_ver_wave_worker(int tid, int nt, void *ctx) {
    (void)nt;
    n5_ver_wave_t *j = (n5_ver_wave_t *)ctx;
    float *zl = j->tzacc + (size_t)tid * (size_t)N5_SPEC_MAX_B * N5_LATENT_DIM;
    uint64_t nz_s = 0, c_s = 0;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&j->next_e, 1, memory_order_relaxed);
        if (idx >= j->n_exps) break;
        int e = j->exp_ids[idx];
        uint8_t mask = j->exp_mask[e];
        const float *zf[N5_SPEC_MAX_B]; const n5_zquant_t *zq[N5_SPEC_MAX_B];
        float rw[N5_SPEC_MAX_B]; float *zd[N5_SPEC_MAX_B];
        int ntok = 0;
        for (int t = 0; t < j->B_alive; t++) {
            if (!(mask & (1u << t))) continue;
            zf[ntok] = j->B_zin + (size_t)t * N5_LATENT_DIM;
            zq[ntok] = &j->B_zq[t];
            rw[ntok] = j->exp_w[e][t];
            zd[ntok] = zl + (size_t)t * N5_LATENT_DIM;
            ntok++;
        }
        /* Chunk in <=4-token bursts for n5_expert_multi_b4 (handles B=5..6 cleanly!) */
        for (int c0 = 0; c0 < ntok; c0 += 4) {
            int nb = (ntok - c0 < 4) ? (ntok - c0) : 4;
            n5_expert_multi_b4(j->exp_ptrs[idx], j->is_q233, nb, zf + c0, zq + c0, rw + c0, zd + c0, &nz_s, &c_s);
        }
    }
    j->thread_nz[tid] = nz_s;
    j->thread_calls[tid] = c_s;
}

static inline void n5_ver_run_one_parallel(n5_model_t *m, const uint8_t *eb, int B_alive,
                                           uint8_t mask, const float *ew,
                                           const float *B_zin, const n5_zquant_t *B_zq, float *tzacc0) {
    const float *zf[N5_SPEC_MAX_B]; const n5_zquant_t *zq[N5_SPEC_MAX_B];
    float rw[N5_SPEC_MAX_B]; float *zd[N5_SPEC_MAX_B];
    int ntok = 0;
    for (int t = 0; t < B_alive; t++) {
        if (!(mask & (1u << t))) continue;
        zf[ntok] = B_zin + (size_t)t * N5_LATENT_DIM;
        zq[ntok] = &B_zq[t];
        rw[ntok] = ew[t];
        zd[ntok] = tzacc0 + (size_t)t * N5_LATENT_DIM;
        ntok++;
    }
    for (int c0 = 0; c0 < ntok; c0 += 4) {
        int nb = (ntok - c0 < 4) ? (ntok - c0) : 4;
        n5_run_expert_multi_parallel(m, eb, nb, zf + c0, zq + c0, rw + c0, zd + c0);
    }
}

/* ---------------- 3a. Tier-1/RAM-Only Self-Speculation (0 UFS) + Background UFS Union Prefetch ---------------- */
static inline int n5_self_spec_allowed(const n5_model_t *m, int allow_self_spec) {
    if (!m || !allow_self_spec || m->disable_self_spec || m->parity_streams) return 0;
    if (m->exp_fmt != N5_EXP_FMT_Q233_5L) return 0;
    int min_slots = (allow_self_spec >= 2) ? 64 : 200;
    if (m->ecache.used_slots < min_slots) return 0; /* wait until warm cache gives profitable acceptance */
    int avail = n5_mem_available_mb();
    /* Note: n5_model_load sizes ecache to leave ~1164 MiB free on 16 GB MagicOS; once gdp_alt_ok (41.4 MiB)
     * is allocated, steady-state cost is 0 extra MiB. Keep LMK safety floor aligned with post-ecache budget! */
    int min_avail = m->gdp_alt_ok ? ((allow_self_spec >= 2) ? 800 : 950)
                                  : ((allow_self_spec >= 2) ? 850 : 1050);
    if (avail > 0 && avail < min_avail) return 0;
    return 1;
}

static inline float n5_draft_dist_prob(const n5_draft_dist_t *d, int32_t tok) {
    if (!d) return 0.0f;
    for (int i = 0; i < d->n; i++) {
        if (d->ids[i] == tok) return d->probs[i];
    }
    return 0.0f;
}

/* Build sparse top-64 normalized min_p distribution from draft logits and sample 1 token */
static int32_t n5_build_draft_dist_and_sample(n5_model_t *m, const float *lg, float temp, float min_p,
                                              n5_draft_dist_t *out_d, float *out_top2, float *out_chosen_p) {
    float max_l = lg[0];
#if defined(__aarch64__)
    float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
    for (int i = 0; i < N5_VOCAB; i += 8) {
        vm0 = vmaxq_f32(vm0, vld1q_f32(lg + i));
        vm1 = vmaxq_f32(vm1, vld1q_f32(lg + i + 4));
    }
    max_l = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#else
    for (int i = 1; i < N5_VOCAB; i++) if (lg[i] > max_l) max_l = lg[i];
#endif
    float inv_t  = 1.0f / temp;
    float log_mp = (min_p > 0.0f) ? logf(min_p) : -1e30f;
    float thr    = max_l + temp * log_mp;

    int32_t top_id[N5_DRAFT_DIST_MAX];
    float   top_lg[N5_DRAFT_DIST_MAX];
    int n_top = 0;
    for (int i = 0; i < N5_VOCAB; i++) {
        float v = lg[i];
        if (v < thr) continue;
        if (n_top < N5_DRAFT_DIST_MAX) {
            int p = n_top++;
            while (p > 0 && top_lg[p - 1] < v) {
                top_lg[p] = top_lg[p - 1]; top_id[p] = top_id[p - 1]; p--;
            }
            top_lg[p] = v; top_id[p] = i;
        } else if (v > top_lg[N5_DRAFT_DIST_MAX - 1]) {
            int p = N5_DRAFT_DIST_MAX - 1;
            while (p > 0 && top_lg[p - 1] < v) {
                top_lg[p] = top_lg[p - 1]; top_id[p] = top_id[p - 1]; p--;
            }
            top_lg[p] = v; top_id[p] = i;
        }
    }
    if (n_top <= 0) {
        int32_t best = 0;
        for (int i = 0; i < N5_VOCAB; i++) if (lg[i] >= max_l) { best = i; break; }
        out_d->n = 1; out_d->ids[0] = best; out_d->probs[0] = 1.0f;
        if (out_top2) *out_top2 = 1.0f;
        if (out_chosen_p) *out_chosen_p = 1.0f;
        return best;
    }
    double sum = 0.0;
    for (int i = 0; i < n_top; i++) {
        float p = expf((top_lg[i] - max_l) * inv_t);
        out_d->ids[i] = top_id[i];
        out_d->probs[i] = p;
        sum += (double)p;
    }
    out_d->n = n_top;
    float inv_s = (sum > 1e-12) ? (float)(1.0 / sum) : 1.0f;
    for (int i = 0; i < n_top; i++) out_d->probs[i] *= inv_s;
    if (out_top2) *out_top2 = out_d->probs[0] + (n_top > 1 ? out_d->probs[1] : 0.0f);

    float r = n5_randf(&m->rng);
    float acc = 0.0f;
    int pick = n_top - 1;
    for (int i = 0; i < n_top; i++) {
        acc += out_d->probs[i];
        if (acc >= r) { pick = i; break; }
    }
    if (out_chosen_p) *out_chosen_p = out_d->probs[pick];
    return out_d->ids[pick];
}

static void n5_spec_prefetch_cleanup(n5_model_t *m, n5_spec_prefetch_t *pf) {
    if (!m || !pf || !pf->active) return;
    n5_iopool_wait_all(&m->iopool);
    for (int s = 0; s < N5_PREF_LA_SLOTS; s++) {
        int g = pf->la_exp_in_slot[s];
        if (g >= 0) {
            if (atomic_load_explicit(&m->la_done[s], memory_order_acquire) == 1 && m->ecache.freq[g] >= 2) {
                n5_admit_la_slot(m, g, s);
            }
            if (g < N5_TOTAL_EXPERTS) pf->la_slot_for_exp[g] = -1;
            pf->la_exp_in_slot[s] = -1;
        }
        atomic_store_explicit(&m->la_done[s], 1, memory_order_relaxed);
    }
    for (int i = 0; i < pf->n_pinned; i++) {
        int sl = pf->pin_slots[i];
        if (sl >= 0 && sl < m->ecache.n_slots) m->ecache.pinned[sl] = 0;
    }
    pf->n_pinned = 0;
    pf->active = 0;
}

/* Enqueue cold experts discovered during RAM-only draft onto the idle 4-thread iopool! */
static void n5_spec_prefetch_enqueue_layer(n5_model_t *m, n5_spec_bufs_t *sb, int moe_idx,
                                           const int *cold_e, int n_cold) {
    n5_spec_prefetch_t *pf = &sb->pref;
    if (!pf->active || n_cold <= 0) return;
    int cand_g[N5_TOP_K], cand_i[N5_TOP_K], nc = 0;
    for (int i = 0; i < n_cold && nc < N5_TOP_K; i++) {
        int e = cold_e[i];
        int gexp = moe_idx * N5_N_EXPERTS + e;
        uint64_t bit = 1ULL << (uint32_t)(e & 63);
        if (pf->queued_bm[moe_idx][e >> 6] & bit) continue;
        if (m->ecache.exp_to_slot[gexp] >= 0 || pf->la_slot_for_exp[gexp] >= 0) continue;
        pf->queued_bm[moe_idx][e >> 6] |= bit;
        cand_g[nc] = gexp;
        cand_i[nc] = nc;
        nc++;
    }
    if (nc <= 0) return;
    n5_sort_u32_pairs(cand_g, cand_i, nc);

    int launched = 0;
    for (int i = 0; i < nc; i++) {
        int gexp = cand_g[i];
        int chosen = -1;
        for (int s = 0; s < N5_PREF_LA_SLOTS; s++) {
            int idx = (pf->rr_cursor + s) % N5_PREF_LA_SLOTS;
            if (pf->la_exp_in_slot[idx] < 0) { chosen = idx; break; }
        }
        if (chosen < 0 && pf->n_pinned < N5_SPEC_PREF_MAX_PIN) {
            /* All 32 ION prefetch slots full -> reap a completed slot into temp-pinned ecache! */
            for (int s = 0; s < N5_PREF_LA_SLOTS; s++) {
                int idx = (pf->rr_cursor + s) % N5_PREF_LA_SLOTS;
                int old_g = pf->la_exp_in_slot[idx];
                if (old_g < 0) { chosen = idx; break; }
                int st = atomic_load_explicit(&m->la_done[idx], memory_order_acquire);
                if (st == 0) continue;
                if (st == 1) {
                    int ec_slot = n5_admit_la_slot_spec_temp(m, old_g, idx);
                    if (ec_slot < 0) continue; /* keep in ION la_ptrs rather than dropping completed I/O */
                    if (!m->ecache.pinned[ec_slot] && pf->n_pinned < N5_SPEC_PREF_MAX_PIN) {
                        m->ecache.pinned[ec_slot] = 1;
                        pf->pin_slots[pf->n_pinned++] = (int16_t)ec_slot;
                    }
                }
                if (old_g >= 0 && old_g < N5_TOTAL_EXPERTS) pf->la_slot_for_exp[old_g] = -1;
                pf->la_exp_in_slot[idx] = -1;
                chosen = idx;
                break;
            }
        }
        if (chosen < 0) break; /* 32 in-flight ION + 180 pinned RAM already saturated */
        pf->rr_cursor = (chosen + 1) % N5_PREF_LA_SLOTS;
        pf->la_exp_in_slot[chosen] = gexp;
        pf->la_slot_for_exp[gexp]  = (int8_t)chosen;
        m->la_dirty[chosen] = 1;
        atomic_store_explicit(&m->la_done[chosen], 0, memory_order_relaxed);
        n5_iopool_enqueue(&m->iopool, gexp, 1, 0, m->la_ptrs[chosen], &m->la_done[chosen], NULL);
        pf->n_enqueued++;
        sb->pref_enqueued++;
        launched++;
    }
    if (launched > 0) n5_iopool_wake(&m->iopool);
}

/* Tier-1/RAM-Only Self-Speculation Drafter (0 UFS wait, Dual-Bank 0-copy GDP rollback, background UFS union prefetch!):
 * - Draft k=0 reads live GDP bank READ-ONLY and writes approx state into alt bank (Q4_N5_GDP_F_STATE_OUT_ALT).
 * - Draft k>=1 updates alt bank in-place -> live GDP bank is NEVER touched (0.00 ms rollback!).
 * - DSA KV slots [base_pos..base_pos+K-1] are overwritten directly by n5_verify_batch_ex (0.00 ms rollback!). */
static int n5_draft_self_k(n5_model_t *m, n5_spec_bufs_t *sb,
                           int32_t cur_tok, int want_k, float temp, float min_p,
                           int32_t *drafts_out, n5_draft_dist_t *draft_q_out, int *out_has_q) {
    if (out_has_q) *out_has_q = 0;
    if (!m || !sb || want_k <= 0 || m->pos + 2 >= m->max_seq) return 0;
    if (n5_spec_bufs_init_ex(m, sb) != 0) return 0;

    int K_cap = (want_k < 3) ? want_k : 3;
    int avail_pos = m->max_seq - m->pos - 2;
    if (K_cap > avail_pos) K_cap = avail_pos;
    if (K_cap <= 0) return 0;

    double t_start = n5_now_s();

    /* Drain any prior single-token decode lookahead before claiming la_ptrs[0..31] */
    n5_iopool_wait_all(&m->iopool);
    for (int bk = 0; bk < N5_LA_BANKS; bk++) m->la_bank_cnt[bk] = 0;
    for (int i = 0; i < N5_LA_TOTAL; i++) atomic_store_explicit(&m->la_done[i], 1, memory_order_relaxed);

    n5_spec_prefetch_t *pf = &sb->pref;
    memset(pf->queued_bm, 0, sizeof(pf->queued_bm));
    memset(pf->la_slot_for_exp, -1, sizeof(pf->la_slot_for_exp));
    for (int s = 0; s < N5_PREF_LA_SLOTS; s++) pf->la_exp_in_slot[s] = -1;
    pf->n_pinned = 0;
    pf->n_enqueued = 0;
    pf->rr_cursor = 0;
    pf->active = 1;

    int use_cdsp_gdp = 0;
#ifdef N5_HAS_NPU
    use_cdsp_gdp = (m->use_fused_gdp && m->npu.enabled && m->gdp_ion_ok && m->gdp_alt_ok &&
                    m->gdp_cdsp_spec_ok && m->gdp_rep_qkvg_va != 0u && !m->parity_streams) ? 1 : 0;
#endif
    if (!use_cdsp_gdp) n5_gdp_sync_to_cpu(m);

    int base_pos = m->pos;
    int32_t tok_in = cur_tok;
    int got = 0;
    n5_scratch_t *sc = m->sc;
    float streams[N5_N_STREAMS][N5_DIM];

    for (int k = 0; k < K_cap; k++) {
        int step_pos = base_pos + k;
        int32_t tid = (tok_in >= 0 && tok_in < N5_VOCAB) ? tok_in : N5_TOK_UNK;
        uint16_t emb[N5_DIM];
        if (n5_file_pread(&m->embed_file, emb, sizeof(emb), (uint64_t)tid * sizeof(emb)) != 0) break;
        for (int i = 0; i < N5_DIM; i++) {
            float v = n5_bf16_to_f32(emb[i]);
            streams[0][i] = streams[1][i] = streams[2][i] = v;
        }

        float sum_hit_mass = 0.0f;
        for (int bi = 0; bi < N5_N_BLOCKS; bi++) {
            const n5_block_t *b = &m->blocks[bi];
            n5_wide_read_norm(streams, b->att_r, b->att_norm, sc->x_att);

            /* 1. Fire mixer async on CDSP (Fused GDP -> alt bank on k=0, in-place alt on k>=1!) */
            int gdp_async = 0, gdp_done = 0, qkv_async = 0;
            (void)gdp_async; (void)gdp_done; (void)qkv_async;
#ifdef N5_HAS_NPU
            if (b->mkind == 'M' && use_cdsp_gdp) {
                n5_bf16_gemv(m, &b->gdp_db, sc->x_att, sc->gdp_db);
                uint32_t gflags = (k == 0) ? Q4_N5_GDP_F_STATE_OUT_ALT : 0u;
                if (n5_npu_gdp_batch_start(m, b, 1, sc->x_att, sc->gdp_db, gflags, (k > 0) ? 1 : 0, 0u) == 0) {
                    gdp_async = 1;
                }
            }
            if (!gdp_async && m->npu.enabled) {
                const n5_q4_t *qm = (b->mkind == 'M') ? &b->gdp_qkvg : &b->dsa_qkv;
                if (qm->tile32_va && n5_npu_tile32_start(&m->npu, qm->tile32_va, qm->M, qm->K, sc->x_att,
                                                         Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
                    qkv_async = 1;
                }
            }
#endif

            /* 2. Shortcut MoE Prologue overlapped behind NPU mixer: partition RAM hits vs idle-iopool prefetch! */
            int t1_slots[N5_TOP_K], n_t1 = 0;
            float t1_w[N5_TOP_K];
            int pref_la_s[N5_TOP_K], n_pla = 0;
            float pref_la_w[N5_TOP_K];
            const uint8_t *t2_ptrs[N5_TOP_K];
            float t2_w[N5_TOP_K];
            int n_t2 = 0, t2_done = 0;
            float hit_mass = 1.0f;
            n5_zquant_t zq;
            int has_routed = 0;
            if (b->fkind == 'E') {
                n5_wide_read_norm(streams, b->sc_r, b->sc_norm, sc->x_sc);
                int top_ids[N5_TOP_K]; float top_w[N5_TOP_K];
                n5_route_top10_ex(m, b, sc->x_sc, 0, top_ids, top_w); /* gate_q8: matches verify routing! */
                int cold_e[N5_TOP_K], n_cold = 0;
                float hit_wsum = 0.0f;
                for (int i = 0; i < N5_TOP_K; i++) {
                    int e = top_ids[i];
                    int gexp = b->moe_idx * N5_N_EXPERTS + e;
                    int sl = m->ecache.exp_to_slot[gexp];
                    if (sl >= 0) {
                        hit_wsum += top_w[i];
                        if (sl < m->ecache.n_t1 && m->ecache.slot_va[sl]) {
                            t1_slots[n_t1] = sl; t1_w[n_t1] = top_w[i]; n_t1++;
                        } else {
                            t2_ptrs[n_t2] = m->ecache.slot_ptrs[sl]; t2_w[n_t2] = top_w[i]; n_t2++;
                        }
                    } else {
                        int ps = pf->la_slot_for_exp[gexp];
                        if (ps >= 0 && atomic_load_explicit(&m->la_done[ps], memory_order_acquire) == 1) {
                            /* Bonus: already finished loading from UFS during an earlier draft step! */
                            hit_wsum += top_w[i];
                            pref_la_s[n_pla] = ps; pref_la_w[n_pla] = top_w[i]; n_pla++;
                        } else {
                            cold_e[n_cold++] = e;
                        }
                    }
                }
                if (n_cold > 0) n5_spec_prefetch_enqueue_layer(m, sb, b->moe_idx, cold_e, n_cold);
                hit_mass = hit_wsum / N5_ROUTED_SCALE;
                if (hit_mass > 1.0f) hit_mass = 1.0f;
                sum_hit_mass += hit_mass;
                if ((n_t1 + n_t2 + n_pla) > 0 && hit_mass >= 0.10f) {
                    has_routed = 1;
                    n5_q8_gemv(m, &b->down, sc->x_sc, sc->z_in);
                    n5_quantize_z768(sc->z_in, 1, &zq);
                    memset(sc->z_acc, 0, sizeof(sc->z_acc));
                }
            }

            /* 3. DSA indexer or fallback CPU GDP db + overlap T2 hits behind NPU mixer */
            int dsa_sel_buf[N5_IDX_TOPK], dsa_n_sel = 0;
            const int *dsa_sel = NULL;
            if (!gdp_async) {
                if (b->mkind == 'M') n5_bf16_gemv(m, &b->gdp_db, sc->x_att, sc->gdp_db);
                else n5_dsa_prepare_indexer(m, b, sc->x_att, step_pos, dsa_sel_buf, &dsa_n_sel, &dsa_sel);
            }
#ifdef N5_HAS_NPU
            if (gdp_async && has_routed && n_t2 > 0) {
                while (t2_done < n_t2) {
                    int ps = n5_npu_gdp_poll(&m->npu, sc->mix_out);
                    if (ps > 0) { gdp_done = 1; break; }
                    if (ps < 0) { gdp_async = 0; break; }
                    n5_run_expert_wave(m, &t2_ptrs[t2_done], &t2_w[t2_done], 1, sc->z_in, &zq, sc->z_acc);
                    t2_done++;
                }
            }
#endif

            /* 4. Finish Mixer */
            int mix_ok = 0;
#ifdef N5_HAS_NPU
            if (gdp_async) {
                if (gdp_done || n5_npu_gdp_finish(&m->npu, sc->mix_out) == 0) mix_ok = 1;
            }
#endif
            if (!mix_ok) {
#ifdef N5_HAS_NPU
                if (qkv_async) {
                    int M_q = (b->mkind == 'M') ? N5_GDP_QKVG_DIM : N5_DSA_QKV_DIM;
                    if (n5_npu_tile32_finish(&m->npu, M_q, Q4_NPU_IO_Y_OFF, sc->qkvg) != 0)
                        n5_q4_gemv(m, (b->mkind == 'M') ? &b->gdp_qkvg : &b->dsa_qkv, sc->x_att, sc->qkvg);
                } else
#endif
                {
                    n5_q4_gemv(m, (b->mkind == 'M') ? &b->gdp_qkvg : &b->dsa_qkv, sc->x_att, sc->qkvg);
                }
                if (b->mkind == 'M') {
                    int gi = b->gdp_idx;
                    float *alt_s = n5_gdp_layer_alt_s_host(m, gi);
                    float *alt_c = n5_gdp_layer_alt_conv_host(m, gi);
                    if (k == 0) {
                        /* Host-CPU fallback: copy live bank -> alt bank once on k=0 so live bank stays untouched */
                        memcpy(alt_s, n5_gdp_layer_s_host(m, gi),
                               (size_t)N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM * sizeof(float));
                        memcpy(alt_c, n5_gdp_layer_conv_host(m, gi), (size_t)3u * N5_GDP_QKV_DIM * sizeof(float));
                    }
                    n5_gdp_batch_job_t gj = {
                        sc->qkvg, sc->gdp_db, b->gdp_conv, b->gdp_alog, b->gdp_dtbias, b->gdp_onorm,
                        alt_c, alt_s, sc->gdp_y, NULL, NULL, 1, 0
                    };
                    n5_pool_run(&m->pool, n5_gdp_fused_worker, &gj);
                    n5_q4_gemv(m, &b->gdp_wo, sc->gdp_y, sc->mix_out);
                } else {
                    n5_dsa_attend(m, b, step_pos, sc->qkvg, dsa_n_sel, dsa_sel, sc->dsa_o);
                    n5_q4_gemv(m, &b->dsa_wo, sc->dsa_o, sc->mix_out);
                }
            }
            n5_wide_write(streams, b->att_w, b->att_ret, sc->mix_out);

            /* 5. FFN / Shared + RAM-Hit Routed MoE (ZERO UFS wait!) */
            if (b->fkind == '-') {
                n5_wide_read_norm(streams, b->ffn_r, b->ffn_norm, sc->x_ffn);
                n5_q4_gemv(m, &b->ffn_w1, sc->x_ffn, sc->ffn_h);
                n5_clamped_relu2_buf(sc->ffn_h, N5_FFN_DIM);
                if (b->ffn_w2_col.w && !b->ffn_w2a.tile32_va) {
                    n5_q4_col_sparse_gemv(m, &b->ffn_w2_col, sc->ffn_h, sc->ffn_o1);
                } else {
                    n5_q4_gemv(m, &b->ffn_w2a, sc->ffn_h, sc->ffn_o1);
                    n5_q4_gemv(m, &b->ffn_w2b, sc->ffn_h + 6144, sc->ffn_o2);
                    for (int i = 0; i < N5_DIM; i++) sc->ffn_o1[i] += sc->ffn_o2[i];
                }
                n5_wide_write(streams, b->ffn_w, b->ffn_ret, sc->ffn_o1);
            } else if (b->fkind == 'E') {
                n5_wide_read_norm(streams, b->ffn_r, b->ffn_norm, sc->x_ffn);
                n5_q4_gemv(m, &b->sh_w1, sc->x_ffn, sc->sh_h);
                n5_clamped_relu2_buf(sc->sh_h, N5_EXP_HIDDEN);
                int npu_moe_in_flight = 0;
#ifdef N5_HAS_NPU
                int n_ion_exp = 0;
                n5_npu_exp_ref_t ion_refs[N5_TOP_K];
                float ion_rws[N5_TOP_K];
                if (has_routed && m->npu.enabled && !m->no_npu_moe && !b->sh_w2.tile32_va) {
                    for (int i = 0; i < n_t1 && n_ion_exp < (int)Q4_N5_Q233_MAX_EXP; i++) {
                        int sl = t1_slots[i];
                        ion_refs[n_ion_exp] = (n5_npu_exp_ref_t){
                            m->ecache.slot_va[sl], m->ecache.slot_fd[sl],
                            m->ecache.slot_fd_off[sl], &m->ecache.slot_dirty[sl]
                        };
                        ion_rws[n_ion_exp++] = t1_w[i];
                    }
                    if (m->cold_la_ion) {
                        for (int i = 0; i < n_pla && n_ion_exp < (int)Q4_N5_Q233_MAX_EXP; i++) {
                            int ps = pref_la_s[i];
                            ion_refs[n_ion_exp] = (n5_npu_exp_ref_t){
                                m->la_va[ps], m->la_fd[ps], m->la_fd_off[ps], &m->la_dirty[ps]
                            };
                            ion_rws[n_ion_exp++] = pref_la_w[i];
                        }
                    }
                    if (n_ion_exp > 0 &&
                        n5_npu_q233_batch_start(&m->npu, m->ecache.exp_stride, ion_refs, n_ion_exp, 1,
                                                sc->z_in, ion_rws, 0) == 0) {
                        npu_moe_in_flight = 1;
                    }
                }
#endif
                /* CPU computes sparse sh_w2 + T2 hits concurrently while Hexagon v79 runs T1/pref ION hits! */
                if (b->sh_w2_col.w && !b->sh_w2.tile32_va) {
                    n5_q4_col_sparse_gemv(m, &b->sh_w2_col, sc->sh_h, sc->sh_out);
                } else {
                    n5_q4_gemv(m, &b->sh_w2, sc->sh_h, sc->sh_out);
                }
                if (has_routed) {
                    if (t2_done < n_t2) {
                        n5_run_expert_wave(m, t2_ptrs + t2_done, t2_w + t2_done, n_t2 - t2_done, sc->z_in, &zq, sc->z_acc);
                    }
                    if (!npu_moe_in_flight) {
                        const uint8_t *fb_p[N5_TOP_K]; float fb_w[N5_TOP_K]; int n_fb = 0;
                        for (int i = 0; i < n_t1; i++) { fb_p[n_fb] = m->ecache.slot_ptrs[t1_slots[i]]; fb_w[n_fb++] = t1_w[i]; }
                        for (int i = 0; i < n_pla; i++) { fb_p[n_fb] = m->la_ptrs[pref_la_s[i]]; fb_w[n_fb++] = pref_la_w[i]; }
                        if (n_fb > 0) n5_run_expert_wave(m, fb_p, fb_w, n_fb, sc->z_in, &zq, sc->z_acc);
                    } else {
#ifdef N5_HAS_NPU
                        if (n5_npu_q233_batch_finish_add(&m->npu, 1, sc->z_acc) != 0) {
                            const uint8_t *fb_p[N5_TOP_K]; float fb_w[N5_TOP_K]; int n_fb = 0;
                            for (int i = 0; i < n_t1; i++) { fb_p[n_fb] = m->ecache.slot_ptrs[t1_slots[i]]; fb_w[n_fb++] = t1_w[i]; }
                            for (int i = 0; i < n_pla; i++) { fb_p[n_fb] = m->la_ptrs[pref_la_s[i]]; fb_w[n_fb++] = pref_la_w[i]; }
                            if (n_fb > 0) n5_run_expert_wave(m, fb_p, fb_w, n_fb, sc->z_in, &zq, sc->z_acc);
                        } else if (!m->cold_la_ion && n_pla > 0) {
                            const uint8_t *fb_p[N5_TOP_K]; float fb_w[N5_TOP_K];
                            for (int i = 0; i < n_pla; i++) { fb_p[i] = m->la_ptrs[pref_la_s[i]]; fb_w[i] = pref_la_w[i]; }
                            n5_run_expert_wave(m, fb_p, fb_w, n_pla, sc->z_in, &zq, sc->z_acc);
                        }
#endif
                    }
                    n5_rmsnorm(sc->z_acc, b->rnorm, sc->z_norm, N5_LATENT_DIM, N5_RMS_EPS);
                    n5_q8_gemv(m, &b->up, sc->z_norm, sc->routed_out);
                    if (hit_mass < 0.20f) {
                        float damp = sqrtf(hit_mass / 0.20f);
                        for (int i = 0; i < N5_DIM; i++) sc->sh_out[i] += damp * sc->routed_out[i];
                    } else {
                        for (int i = 0; i < N5_DIM; i++) sc->sh_out[i] += sc->routed_out[i];
                    }
                }
                n5_wide_write(streams, b->ffn_w, b->ffn_ret, sc->sh_out);
            }
        }

        /* Final readout + Full 262K Cauchy-Schwarz lm_head (~2.5 ms; full Turkish + English + code coverage!) */
        float h_draft[N5_DIM];
        n5_wide_read_norm(streams, m->final_r, m->final_norm, h_draft);
        float draft_margin = (temp <= 1e-4f) ? 0.05f : m->cs_margin;
        if (m->lm_cs.loaded) {
            n5_compute_lm_head_cs(m, h_draft, draft_margin, m->logits);
            m->logits_ptr = m->logits;
        } else {
            n5_compute_lm_head_b1(m, h_draft);
        }
        const float *lg = m->logits_ptr;
        float avg_hm = sum_hit_mass / (float)N5_N_MOE;

        if (temp <= 1e-4f) {
            int32_t b1 = 0; float v1 = -1e30f, v2 = -1e30f;
            for (int i = 0; i < N5_VOCAB; i++) {
                float v = lg[i];
                if (v > v1) { v2 = v1; v1 = v; b1 = i; }
                else if (v > v2) { v2 = v; }
            }
            if (b1 == N5_TOK_EOS) break;
            drafts_out[got++] = b1;
            tok_in = b1;
            float margin = v1 - v2;
            if (k == 0 && (avg_hm < 0.42f || margin < 1.5f)) break;
            if (k == 1 && (avg_hm < 0.55f || margin < 2.8f)) break;
        } else if (draft_q_out) {
            float q_top2 = 0.0f, q_chosen = 0.0f;
            int32_t tok_s = n5_build_draft_dist_and_sample(m, lg, temp, min_p,
                                                           &draft_q_out[got], &q_top2, &q_chosen);
            if (tok_s == N5_TOK_EOS) break;
            drafts_out[got++] = tok_s;
            if (out_has_q) *out_has_q = 1;
            tok_in = tok_s;
            if (k == 0 && (avg_hm < 0.42f || q_chosen < 0.45f || q_top2 < 0.55f)) break;
            if (k == 1 && (avg_hm < 0.55f || q_chosen < 0.65f || q_top2 < 0.78f)) break;
        } else {
            int32_t tok_s = n5_sample(m, lg, temp, min_p);
            if (tok_s == N5_TOK_EOS) break;
            drafts_out[got++] = tok_s;
            tok_in = tok_s;
            if (k == 0 && avg_hm < 0.45f) break;
        }
    }

    /* 0.00 ms rollback: live GDP bank was NEVER mutated; DSA KV rewinds in O(1) via m->pos = base_pos! */
    m->pos = base_pos;
    sb->t_self_draft += n5_now_s() - t_start;
    if (got == 0) n5_spec_prefetch_cleanup(m, pf);
    return got;
}

/* 3-Tier Lossless Speculative Draft Cascade:
 *   Tier 0: SAM (0.01 ms, K <= 5) -> Tier 1: MTP (if loaded, K <= 3) -> Tier 2: Tier-1/RAM-Only Self-Spec (0 UFS, K = 1..3)! */
static int n5_spec_draft_cascade(n5_model_t *m, n5_spec_bufs_t *sb,
                                 n5_sam_t *sam, n5_mtp_t *mtp,
                                 int use_sam, int use_mtp, int mtp_k, int use_self_spec,
                                 int32_t cur_tok, int want_k, float temp, float min_p,
                                 int32_t *drafts, n5_draft_dist_t *draft_q, int *out_has_q,
                                 int *out_src, int *out_mtp_saved) {
    if (out_has_q) *out_has_q = 0;
    if (out_src) *out_src = N5_DRAFT_SRC_NONE;
    if (out_mtp_saved) *out_mtp_saved = mtp ? mtp->pos : 0;
    if (!m || !sb || want_k <= 0) return 0;
    if (want_k > N5_SPEC_MAX_DRAFT) want_k = N5_SPEC_MAX_DRAFT;

    int nd = 0;
    if (use_sam && sam && sam->enabled) {
        nd = n5_sam_draft(sam, drafts, want_k);
        if (nd > 0) {
            if (out_src) *out_src = N5_DRAFT_SRC_SAM;
            return nd;
        }
    }
    if (use_mtp && mtp && mtp->loaded) {
        int mk = (mtp_k > 0 && mtp_k < want_k) ? mtp_k : want_k;
        if (mk > 3) mk = 3;
        int saved_p = mtp->pos;
        nd = n5_mtp_draft_k(m, mtp, cur_tok, m->last_h_trunk, mk, drafts, &saved_p);
        if (out_mtp_saved) *out_mtp_saved = saved_p;
        if (nd > 0) {
            if (out_src) *out_src = N5_DRAFT_SRC_MTP;
            return nd;
        }
        mtp->pos = saved_p;
    }
    if (n5_self_spec_allowed(m, use_self_spec)) {
        nd = n5_draft_self_k(m, sb, cur_tok, want_k, temp, min_p, drafts, draft_q, out_has_q);
        if (nd > 0) {
            if (out_src) *out_src = N5_DRAFT_SRC_SELF;
            return nd;
        }
    }
    return 0;
}

/* Single-sweep parallel 3-Shard NPU || 1-Shard CPU OR Dalga 4 Batched Cauchy-Schwarz lm_head for B=2..4! */
static void n5_lm_head_batch(n5_model_t *m, int B, const float *X, float *Y_out) {
    double tl0 = n5_now_s();
    if (m->lm_cs.loaded) {
#ifdef N5_HAS_NPU
        n5_lm_cs_t *cs = &m->lm_cs;
        int n_hot = (int)cs->n_hot;
        int C = (int)cs->n_clusters;
        int force_all = (m->parity_streams != NULL || m->cs_margin >= 1e20f);
        size_t x_bytes = (size_t)B * N5_DIM * sizeof(float);
        size_t y_bytes = (size_t)B * (size_t)n_hot * sizeof(float);
        if (B >= 2 && B <= N5_SPEC_MAX_B && m->npu.enabled && cs->hot_npu_va &&
            x_bytes <= (Q4_NPU_IO_Y_OFF - Q4_NPU_IO_X_OFF) &&
            Q4_NPU_IO_Y_OFF + y_bytes <= Q4_NPU_IO_TOTAL) {
            float *ub_all = (!force_all && C > 0) ? (float *)malloc((size_t)B * (size_t)C * sizeof(float)) : NULL;
            memcpy(m->npu.io_buf + Q4_NPU_IO_X_OFF, X, x_bytes);
            q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.gemv.op              = Q4_OP_Q4_TILE32_DMA;
            cmd.gemv.seq             = ++m->npu.seq;
            cmd.gemv.in_dim          = N5_DIM;
            cmd.gemv.group_size      = 64u;
            cmd.gemv.n_mats          = 1u;
            cmd.gemv.x_off           = Q4_NPU_IO_X_OFF;
            cmd.gemv.batch           = (uint32_t)B;
            cmd.gemv.mats[0].w_va    = cs->hot_npu_va;
            cmd.gemv.mats[0].out_dim = (uint32_t)n_hot;
            cmd.gemv.mats[0].y_off   = Q4_NPU_IO_Y_OFF;
            struct q4_dq_buffer txb = { (uint32_t)m->npu.io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            if (m->npu.dq_write(m->npu.dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 1, &txb,
                                sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE) == 0) {
                /* Overlap: while NPU computes 54 MiB Hot Head ONCE for all B tokens, CPU scores all B centroids! */
                float x_norm[N5_SPEC_MAX_B] = {0}, slack[N5_SPEC_MAX_B] = {0};
                for (int b = 0; b < B; b++) {
                    const float *xb = X + (size_t)b * N5_DIM;
                    float *dst = Y_out + (size_t)b * N5_VOCAB;
                    for (int i = n_hot; i < N5_VOCAB; i++) dst[i] = -1e30f;
                    float ss = 0.0f;
#if defined(__aarch64__)
                    float32x4_t vss = vdupq_n_f32(0.0f);
                    for (int i = 0; i < N5_DIM; i += 4) { float32x4_t v = vld1q_f32(xb + i); vss = vfmaq_f32(vss, v, v); }
                    ss = vaddvq_f32(vss);
#else
                    for (int i = 0; i < N5_DIM; i++) ss += xb[i] * xb[i];
#endif
                    x_norm[b] = sqrtf(ss);
#ifdef N5_HAS_ARM_DOT
                    slack[b] = 0.008f * x_norm[b] + 0.05f;
#else
                    slack[b] = 1e-3f;
#endif
                    if (ub_all) {
                        n5_cs_centroid_job_t cj = {
                            cs->mu_bf16, cs->radii, xb, x_norm[b], slack[b], C, N5_DIM,
                            ub_all + (size_t)b * (size_t)C, 0
                        };
                        n5_pool_run(&m->pool, n5_cs_centroid_worker, &cj);
                    }
                }
                q4_npu_resp_t resp;
                if (n5_npu_dq_read_fast(&m->npu, &resp) == 0 && resp.status == 0) {
                    const float *hy = (const float *)(m->npu.io_buf + Q4_NPU_IO_Y_OFF);
                    for (int b = 0; b < B; b++) {
                        const float *xb = X + (size_t)b * N5_DIM;
                        float *dst = Y_out + (size_t)b * N5_VOCAB;
                        memcpy(dst, hy + (size_t)b * (size_t)n_hot, (size_t)n_hot * sizeof(float));
                        const n5_q4x_t *qx = NULL;
#ifdef N5_HAS_ARM_DOT
                        n5_quantize_x_q4g64(xb, N5_DIM, &m->sc->q4x);
                        qx = &m->sc->q4x;
#endif
                        int *ord = m->sc->cs_order;
                        int n_surv = 0;
                        float max_l = -1e30f;
                        int use_full = (force_all || !ub_all);
                        if (use_full) {
                            for (int c = 0; c < C; c++) ord[n_surv++] = c;
                        } else {
                            const float *ub = ub_all + (size_t)b * (size_t)C;
#if defined(__aarch64__)
                            float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
                            for (int i = 0; i < n_hot; i += 8) {
                                vm0 = vmaxq_f32(vm0, vld1q_f32(dst + i));
                                vm1 = vmaxq_f32(vm1, vld1q_f32(dst + i + 4));
                            }
                            max_l = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#else
                            for (int i = 0; i < n_hot; i++) if (dst[i] > max_l) max_l = dst[i];
#endif
                            float tau = max_l - m->cs_margin;
                            for (int c = 0; c < C; c++) if (ub[c] >= tau) ord[n_surv++] = c;
                            for (int i = 1; i < n_surv; i++) {
                                int kc = ord[i]; float ku = ub[kc]; int k = i - 1;
                                while (k >= 0 && ub[ord[k]] < ku) { ord[k + 1] = ord[k]; k--; }
                                ord[k + 1] = kc;
                            }
                        }
                        int eval_cl = 0;
                        uint64_t eval_rows = 0;
                        if (n_surv > 0) {
                            int nt = m->pool.nt > 0 ? m->pool.nt : 1;
                            int w1 = (!use_full && n_surv > nt) ? nt : n_surv;
                            n5_cs_tail_job_t tj;
                            tj.wq_bytes = cs->wq_bytes; tj.sb = cs->sb; tj.bb = cs->bb;
                            tj.tok_ids = cs->tok_ids; tj.offs = cs->offs;
                            tj.c_list = ord; tj.n_cl = w1; tj.dim = N5_DIM;
                            tj.x = xb; tj.qx = qx; tj.dst_logits = dst;
                            for (int t = 0; t < 8; t++) tj.thread_max[t] = -1e30f;
                            atomic_store_explicit(&tj.next_ci, 0, memory_order_relaxed);
                            n5_pool_run(&m->pool, n5_cs_tail_worker, &tj);
                            for (int i = 0; i < w1; i++) eval_rows += (uint64_t)(cs->offs[ord[i] + 1] - cs->offs[ord[i]]);
                            eval_cl += w1;
                            for (int t = 0; t < nt; t++) if (tj.thread_max[t] > max_l) max_l = tj.thread_max[t];
                            if (w1 < n_surv) {
                                const float *ub = ub_all + (size_t)b * (size_t)C;
                                float tau2 = max_l - m->cs_margin;
                                int w2 = 0;
                                for (int i = w1; i < n_surv; i++) {
                                    int c = ord[i];
                                    if (ub[c] >= tau2) ord[w2++] = c;
                                }
                                if (w2 > 0) {
                                    tj.c_list = ord; tj.n_cl = w2;
                                    atomic_store_explicit(&tj.next_ci, 0, memory_order_relaxed);
                                    n5_pool_run(&m->pool, n5_cs_tail_worker, &tj);
                                    for (int i = 0; i < w2; i++) eval_rows += (uint64_t)(cs->offs[ord[i] + 1] - cs->offs[ord[i]]);
                                    eval_cl += w2;
                                }
                            }
                        }
                        cs->calls++;
                        cs->clusters_eval  += (uint64_t)eval_cl;
                        cs->clusters_total += (uint64_t)C;
                        cs->rows_eval      += eval_rows;
                    }
                    free(ub_all);
                    m->t_lm_head += n5_now_s() - tl0;
                    return;
                }
            }
            free(ub_all);
        }
#endif
        for (int b = 0; b < B; b++) {
            n5_compute_lm_head_cs(m, X + (size_t)b * N5_DIM, m->cs_margin, Y_out + (size_t)b * N5_VOCAB);
        }
        m->t_lm_head += n5_now_s() - tl0;
        return;
    }
#ifdef N5_HAS_NPU
    if (m->npu.enabled && m->lm_head_va[0] && m->lm_head_n_npu >= 2 && B >= 1 && B <= 4) {
        int ns = m->lm_head_n_npu;
        int npu_rows = ns * 65536;
        if (n5_npu_lm_head_start(&m->npu, m->lm_head_va, ns, B, X) == 0) {
            if (ns < 4) {
                for (int b = 0; b < B; b++) {
                    n5_q4_gemv_range(m, &m->lm_head, X + (size_t)b * N5_DIM,
                                     Y_out + (size_t)b * N5_VOCAB + npu_rows, npu_rows, N5_VOCAB);
                }
            }
            q4_npu_resp_t resp;
            if (n5_npu_dq_read_fast(&m->npu, &resp) == 0 && resp.status == 0) {
                for (int s = 0; s < ns; s++) {
                    const float *src_s = (const float *)(m->npu.io_buf + Q4_NPU_IO_Y_OFF + (size_t)s * B * 65536u * 4u);
                    for (int b = 0; b < B; b++) {
                        memcpy(Y_out + (size_t)b * N5_VOCAB + (size_t)s * 65536u,
                               src_s + (size_t)b * 65536u, 65536u * sizeof(float));
                    }
                }
                m->t_lm_head += n5_now_s() - tl0;
                return;
            }
        }
    }
#endif
    for (int b = 0; b < B; b++) {
        n5_q4_gemv(m, &m->lm_head, X + (size_t)b * N5_DIM, Y_out + (size_t)b * N5_VOCAB);
    }
    m->t_lm_head += n5_now_s() - tl0;
}

#ifdef N5_HAS_NPU
/* Phase 2: Unified async multi-expert B=2..6 Q2.33_5L launch on Hexagon v79 (handles T1 ION + prefetched/cold ION!) */
static int n5_ver_npu_q233_launch_refs(n5_model_t *m, const n5_npu_exp_ref_t *refs, const int *eids, int n_cur,
                                       int B_alive, const float *B_zin, const float (*exp_w)[N5_SPEC_MAX_B],
                                       const uint8_t *exp_mask, int accum_y) {
    if (!m || !m->npu.enabled || n_cur < 1 || n_cur > (int)Q4_N5_Q233_MAX_EXP ||
        B_alive < 2 || B_alive > N5_SPEC_MAX_B) return -1;
    float rw_mat[Q4_N5_Q233_MAX_EXP * N5_SPEC_MAX_B];
    for (int i = 0; i < n_cur; i++) {
        int e = eids[i];
        uint8_t mk = exp_mask[e];
        for (int t = 0; t < B_alive; t++) {
            rw_mat[i * B_alive + t] = (mk & (1u << t)) ? exp_w[e][t] : 0.0f;
        }
    }
    return n5_npu_q233_batch_start(&m->npu, m->ecache.exp_stride, refs, n_cur, B_alive, B_zin, rw_mat, accum_y);
}
#endif

/* Verify B = 1 + n_draft tokens (B in 2..6) with Fused CDSP GDP Op 31, Dual-Bank O(1) Rollback,
 * Draft-Time UFS Prefetch Harvest, Dual-Chip Cold/T1 Op 30, Mid-Flight Truncation & Exact Leviathan p/q! */
static int n5_verify_batch_ex(n5_model_t *m, n5_spec_bufs_t *sb,
                              int32_t cur_tok, const int32_t *drafts, int n_draft,
                              const n5_draft_dist_t *draft_q,
                              float temp, float min_p, int trunc_budget,
                              int *out_n_accepted, int32_t *out_bonus_tok, float *out_h_trunk) {
    int B = 1 + n_draft;
    n5_spec_prefetch_t *pf = &sb->pref;
    if (B < 2 || B > N5_SPEC_MAX_B || m->pos + B > m->max_seq) {
        n5_spec_prefetch_cleanup(m, pf);
        return -1;
    }
    if (n5_spec_bufs_init_ex(m, sb) != 0) {
        n5_spec_prefetch_cleanup(m, pf);
        return -2;
    }

    /* When no draft prefetch is active (SAM/MTP), drain any prior decode lookahead cleanly */
    if (!pf->active) {
        n5_iopool_wait_all(&m->iopool);
        for (int bk = 0; bk < N5_LA_BANKS; bk++) m->la_bank_cnt[bk] = 0;
        for (int i = 0; i < N5_LA_TOTAL; i++) atomic_store_explicit(&m->la_done[i], 1, memory_order_relaxed);
    }

    /* Dedicated 16-slot verify cold streaming ring: cold_ptrs[0..9] + la_ptrs[32..37] (disjoint from pref [0..31]!) */
    uint8_t  *vr_ptrs[N5_SPEC_RING];
    uint32_t  vr_va[N5_SPEC_RING];
    int       vr_fd[N5_SPEC_RING];
    uint32_t  vr_off[N5_SPEC_RING];
    uint8_t  *vr_dirty[N5_SPEC_RING];
    int       vr_is_la[N5_SPEC_RING];
    int       vr_orig_idx[N5_SPEC_RING];
    (void)vr_va; (void)vr_fd; (void)vr_off;
    int was_self_spec = pf->active ? 1 : 0;
    for (int s = 0; s < N5_SPEC_RING; s++) {
        if (s < N5_TOP_K) {
            vr_ptrs[s] = m->cold_ptrs[s]; vr_va[s] = m->cold_va[s];
            vr_fd[s] = m->cold_fd[s]; vr_off[s] = m->cold_fd_off[s];
            vr_dirty[s] = &m->cold_dirty[s]; vr_is_la[s] = 0; vr_orig_idx[s] = s;
        } else {
            int ls = N5_PREF_LA_SLOTS + (s - N5_TOP_K);
            vr_ptrs[s] = m->la_ptrs[ls]; vr_va[s] = m->la_va[ls];
            vr_fd[s] = m->la_fd[ls]; vr_off[s] = m->la_fd_off[ls];
            vr_dirty[s] = &m->la_dirty[ls]; vr_is_la[s] = 1; vr_orig_idx[s] = ls;
        }
    }

    int32_t toks[N5_SPEC_MAX_B];
    toks[0] = cur_tok;
    for (int k = 0; k < n_draft; k++) toks[1 + k] = drafts[k];

    float (*B_streams)[N5_N_STREAMS][N5_DIM] = (float (*)[N5_N_STREAMS][N5_DIM])sb->v_streams;
    uint16_t emb[N5_DIM];
    for (int t = 0; t < B; t++) {
        int32_t tid = (toks[t] >= 0 && toks[t] < N5_VOCAB) ? toks[t] : N5_TOK_UNK;
        if (n5_file_pread(&m->embed_file, emb, sizeof(emb), (uint64_t)tid * sizeof(emb)) != 0) {
            n5_spec_prefetch_cleanup(m, pf);
            return -3;
        }
        for (int i = 0; i < N5_DIM; i++) {
            float v = n5_bf16_to_f32(emb[i]);
            B_streams[t][0][i] = B_streams[t][1][i] = B_streams[t][2][i] = v;
        }
    }

    float *B_x = sb->v_x, *B_xsc = sb->v_xsc, *B_qkvg = sb->v_qkvg, *B_mid = sb->v_mid;
    float *B_out = sb->v_out, *B_out2 = sb->v_out2, *B_zin = sb->v_zin, *B_zacc = sb->v_zacc;
    n5_zquant_t B_zq[N5_SPEC_MAX_B];
    int base_pos = m->pos;
    int B_alive = B;
    int cum_extra_cold[N5_SPEC_MAX_B] = {0};
    int layer_b_ran[N5_N_GDP];
    int layer_ran_cdsp[N5_N_GDP];
    memset(layer_b_ran, 0, sizeof(layer_b_ran));
    memset(layer_ran_cdsp, 0, sizeof(layer_ran_cdsp));

    int use_cdsp_gdp = 0;
#ifdef N5_HAS_NPU
    use_cdsp_gdp = (m->use_fused_gdp && m->npu.enabled && m->gdp_ion_ok && m->gdp_alt_ok &&
                    m->gdp_cdsp_spec_ok && m->gdp_rep_qkvg_va != 0u && !m->parity_streams) ? 1 : 0;
#endif
    if (!use_cdsp_gdp) n5_gdp_sync_to_cpu(m);

    for (int bi = 0; bi < N5_N_BLOCKS; bi++) {
        const n5_block_t *b = &m->blocks[bi];

        for (int t = 0; t < B_alive; t++) {
            n5_wide_read_norm(B_streams[t], b->att_r, b->att_norm, B_x + (size_t)t * N5_DIM);
        }

        /* Shortcut MoE Prologue + Deduplication + Mid-Flight Lossless Batch Truncation */
        uint8_t exp_mask[N5_N_EXPERTS];
        float   exp_w[N5_N_EXPERTS][N5_SPEC_MAX_B];
        int     hit_slots[64], hit_ids[64], n_hits = 0;
        const uint8_t *hit_ptrs[64];
        int     pre_ids[64], pre_la_slots[64], n_pre = 0;
        int     cold_e[64], n_cold = 0;
        atomic_int ring_done[N5_SPEC_RING];
        int     ring_exp[N5_SPEC_RING];
        int     ring_sub = 0;
        if (b->fkind == 'E') {
            memset(exp_mask, 0, sizeof(exp_mask));
            for (int t = 0; t < B_alive; t++) {
                n5_wide_read_norm(B_streams[t], b->sc_r, b->sc_norm, B_xsc + (size_t)t * N5_DIM);
            }
            /* Batched gate_q8 GEMM (reads 42 MiB/28 once across all B_alive tokens!) */
            float g_logits_b[N5_SPEC_MAX_B * N5_N_EXPERTS];
            if (!m->parity_streams && b->gate_q8.w) {
                n5_q8_gemm(m, &b->gate_q8, B_alive, B_xsc, g_logits_b, sb->v_q8q, sb->v_q8s);
            } else {
                n5_bf16_gemm(m, &b->gate, B_alive, B_xsc, g_logits_b, sb->v_bf16);
            }
            for (int t = 0; t < B_alive; t++) {
                const float *gl = g_logits_b + (size_t)t * N5_N_EXPERTS;
                float scores[N5_N_EXPERTS], keys[N5_N_EXPERTS];
#if defined(__aarch64__)
                for (int e = 0; e < N5_N_EXPERTS; e += 4) {
                    float32x4_t sc = n5_vfast_sigmoid_f32(vld1q_f32(gl + e));
                    vst1q_f32(scores + e, sc);
                    vst1q_f32(keys + e, vaddq_f32(sc, vld1q_f32(b->rbias + e)));
                }
#else
                for (int e = 0; e < N5_N_EXPERTS; e++) {
                    scores[e] = n5_sigmoid(gl[e]);
                    keys[e]   = scores[e] + b->rbias[e];
                }
#endif
                uint8_t used[N5_N_EXPERTS]; memset(used, 0, sizeof(used));
                int tids[N5_TOP_K]; float tw[N5_TOP_K], wsum = 0.0f;
                for (int k = 0; k < N5_TOP_K; k++) {
                    int best = 0; float bv = -1e30f;
                    for (int e = 0; e < N5_N_EXPERTS; e++) if (!used[e] && keys[e] > bv) { bv = keys[e]; best = e; }
                    used[best] = 1; tids[k] = best; tw[k] = scores[best]; wsum += scores[best];
                }
                float inv = (wsum > 1e-12f) ? (N5_ROUTED_SCALE / wsum) : 0.0f;
                for (int k = 0; k < N5_TOP_K; k++) {
                    int e = tids[k];
                    exp_mask[e] |= (uint8_t)(1u << t);
                    exp_w[e][t] = tw[k] * inv;
                }
            }
            n5_q8_gemm(m, &b->down, B_alive, B_xsc, B_zin, sb->v_q8q, sb->v_q8s);
            for (int t = 0; t < B_alive; t++) {
                n5_quantize_z768(B_zin + (size_t)t * N5_LATENT_DIM, m->exp_fmt == N5_EXP_FMT_Q233_5L, &B_zq[t]);
            }

            /* Accurate per-token tail cold tracking (excludes already-prefetched experts!) */
            if (trunc_budget > 0 && B_alive >= 3) {
                for (int e = 0; e < N5_N_EXPERTS; e++) {
                    uint8_t mk = exp_mask[e];
                    if (mk < 4u) continue;
                    int gexp = b->moe_idx * N5_N_EXPERTS + e;
                    if (m->ecache.exp_to_slot[gexp] >= 0) continue;
                    if (pf->active && pf->la_slot_for_exp[gexp] >= 0) continue;
                    for (int t = 2; t < B_alive; t++) {
                        if (mk == (uint8_t)(1u << t)) { cum_extra_cold[t]++; break; }
                    }
                }
                while (B_alive >= 3 && cum_extra_cold[B_alive - 1] > trunc_budget) {
                    uint8_t tail_bit = (uint8_t)(1u << (B_alive - 1));
                    for (int e = 0; e < N5_N_EXPERTS; e++) exp_mask[e] &= (uint8_t)(~tail_bit);
                    B_alive--;
                    sb->truncations++;
                }
            }

            /* Partition deduplicated experts into: (1) ecache RAM hits, (2) draft-prefetched ION hits, (3) residual cold UFS */
            for (int e = 0; e < N5_N_EXPERTS; e++) {
                if (!exp_mask[e]) continue;
                int gexp = b->moe_idx * N5_N_EXPERTS + e;
                n5_ecache_touch(&m->ecache, gexp);
                int slot = m->ecache.exp_to_slot[gexp];
                if (slot >= 0) {
                    m->ecache.last_use[slot] = m->ecache.tick;
                    if (m->ecache.temp_spec[slot]) {
                        sb->pref_hits++;
                        if (m->ecache.freq[gexp] >= 2) m->ecache.temp_spec[slot] = 0;
                    }
                    m->ecache.pinned[slot] = 1;
                    m->ecache.hits++;
                    hit_slots[n_hits] = slot;
                    hit_ids[n_hits] = e;
                    hit_ptrs[n_hits] = m->ecache.slot_ptrs[slot];
                    n_hits++;
                } else if (pf->active && pf->la_slot_for_exp[gexp] >= 0) {
                    int ps = (int)pf->la_slot_for_exp[gexp];
                    sb->pref_hits++;
                    m->ecache.hits++;
                    pre_ids[n_pre] = e;
                    pre_la_slots[n_pre] = ps;
                    n_pre++;
                } else {
                    m->ecache.misses++;
                    cold_e[n_cold++] = e;
                }
            }
            for (int s = 0; s < N5_SPEC_RING; s++) {
                if (ring_sub < n_cold) {
                    int e = cold_e[ring_sub++];
                    ring_exp[s] = e;
                    atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                    *vr_dirty[s] = 1;
                    n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + e, 1, 0, vr_ptrs[s], &ring_done[s], NULL);
                } else {
                    ring_exp[s] = -1;
                    atomic_store_explicit(&ring_done[s], 2, memory_order_relaxed);
                }
            }
            if (ring_sub > 0) n5_iopool_wake(&m->iopool);
        }

        /* Mixer (1x dense weight read for all B_alive tokens! Fused CDSP GDP Op 31 when active!) */
        double tm0 = n5_now_s();
        if (b->mkind == 'M') {
            int gi = b->gdp_idx;
            layer_b_ran[gi] = B_alive;
            double tg0 = n5_now_s();
            n5_bf16_gemm(m, &b->gdp_db, B_alive, B_x, sb->v_db, sb->v_bf16);
            if (B_alive > 1) {
                memcpy(sb->rep_db + (size_t)gi * (size_t)N5_SPEC_MAX_DRAFT * 96u,
                       sb->v_db + 96u, (size_t)(B_alive - 1) * 96u * sizeof(float));
            }
            m->t_gdp_dsa += n5_now_s() - tg0;

            int gdp_cdsp_ok = 0;
#ifdef N5_HAS_NPU
            if (use_cdsp_gdp) {
                uint32_t rep_va = m->gdp_rep_qkvg_va
                    ? (m->gdp_rep_qkvg_va + (uint32_t)((size_t)gi * (size_t)N5_SPEC_MAX_DRAFT * N5_GDP_QKVG_DIM * sizeof(float)))
                    : 0u;
                uint32_t gflags = Q4_N5_GDP_F_SNAP_B0 | ((rep_va && B_alive > 1) ? Q4_N5_GDP_F_EXPORT_QKVG : 0u);
                double tn0 = n5_now_s();
                if (n5_npu_gdp_batch_start(m, b, B_alive, B_x, sb->v_db, gflags, 0, rep_va) == 0 &&
                    n5_npu_gdp_finish_batch(&m->npu, B_alive, B_out) == 0) {
                    gdp_cdsp_ok = 1;
                    layer_ran_cdsp[gi] = 1;
                } else {
                    use_cdsp_gdp = 0;
                    n5_gdp_sync_to_cpu(m);
                }
                m->t_npu_dense += n5_now_s() - tn0;
            }
#endif
            if (!gdp_cdsp_ok) {
                tm0 = n5_now_s();
                n5_q4_gemm(m, &b->gdp_qkvg, B_alive, B_x, B_qkvg);
                m->t_npu_dense += n5_now_s() - tm0;
#ifdef N5_HAS_NPU
                if (m->npu.enabled && b->gdp_wo.tile32_va) {
                    n5_npu_preload_vtcm(&m->npu, b->gdp_wo.tile32_va,
                                        (uint32_t)q4_tile32_mat_bytes(N5_DIM, N5_GDP_OUT_DIM));
                }
#endif
                tg0 = n5_now_s();
                if (B_alive > 1 && sb->rep_qkvg) {
                    memcpy(sb->rep_qkvg + (size_t)gi * (size_t)N5_SPEC_MAX_DRAFT * N5_GDP_QKVG_DIM,
                           B_qkvg + N5_GDP_QKVG_DIM, (size_t)(B_alive - 1) * N5_GDP_QKVG_DIM * sizeof(float));
                }
                n5_gdp_batch_job_t gj = {
                    B_qkvg, sb->v_db, b->gdp_conv, b->gdp_alog, b->gdp_dtbias, b->gdp_onorm,
                    n5_gdp_layer_conv_host(m, gi),
                    n5_gdp_layer_s_host(m, gi),
                    B_mid,
                    n5_gdp_layer_alt_s_host(m, gi),
                    n5_gdp_layer_alt_conv_host(m, gi),
                    B_alive, 0
                };
                n5_pool_run(&m->pool, n5_gdp_fused_worker, &gj);
                m->t_gdp_dsa += n5_now_s() - tg0;
                tm0 = n5_now_s();
                n5_q4_gemm(m, &b->gdp_wo, B_alive, B_mid, B_out);
                m->t_npu_dense += n5_now_s() - tm0;
            }
        } else {
            n5_q4_gemm(m, &b->dsa_qkv, B_alive, B_x, B_qkvg);
            m->t_npu_dense += n5_now_s() - tm0;
            double td0 = n5_now_s();
            n5_bf16_gemm(m, &b->idx_wkw, B_alive, B_x, sb->v_ikw, sb->v_bf16);
            int sel_buf[N5_IDX_TOPK];
            for (int t = 0; t < B_alive; t++) {
                int n_sel = 0; const int *sel = NULL;
                n5_dsa_prepare_indexer_ex(m, b, B_x + (size_t)t * N5_DIM, sb->v_ikw + (size_t)t * 132u,
                                          base_pos + t, sel_buf, &n_sel, &sel);
                n5_dsa_attend(m, b, base_pos + t, B_qkvg + (size_t)t * N5_DSA_QKV_DIM,
                              n_sel, sel, B_mid + (size_t)t * N5_DSA_Q_DIM);
            }
            m->t_gdp_dsa += n5_now_s() - td0;
            tm0 = n5_now_s();
            n5_q4_gemm(m, &b->dsa_wo, B_alive, B_mid, B_out);
            m->t_npu_dense += n5_now_s() - tm0;
        }
        for (int t = 0; t < B_alive; t++) {
            n5_wide_write(B_streams[t], b->att_w, b->att_ret, B_out + (size_t)t * N5_DIM);
        }

        /* FFN / Shared + Deduplicated Routed MoE (Dual-Chip T1 + Prefetched + Cold ION at B=2..6!) */
        if (b->fkind == '-') {
            for (int t = 0; t < B_alive; t++) {
                n5_wide_read_norm(B_streams[t], b->ffn_r, b->ffn_norm, B_x + (size_t)t * N5_DIM);
            }
            double tf0 = n5_now_s();
            n5_q4_gemm(m, &b->ffn_w1, B_alive, B_x, B_mid);
            n5_clamped_relu2_buf(B_mid, (size_t)B_alive * N5_FFN_DIM);
            if (b->ffn_w2_col.w && !b->ffn_w2a.tile32_va) {
                n5_q4_col_sparse_gemm(m, &b->ffn_w2_col, NULL, B_alive, B_mid, B_out);
                m->t_npu_dense += n5_now_s() - tf0;
                for (int t = 0; t < B_alive; t++) {
                    n5_wide_write(B_streams[t], b->ffn_w, b->ffn_ret, B_out + (size_t)t * N5_DIM);
                }
            } else {
                float *ha = sb->v_ha, *hb = sb->v_hb;
                for (int t = 0; t < B_alive; t++) {
                    memcpy(ha + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM, 6144u * sizeof(float));
                    memcpy(hb + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM + 6144u, 6144u * sizeof(float));
                }
                n5_q4_gemm(m, &b->ffn_w2a, B_alive, ha, B_out);
                n5_q4_gemm(m, &b->ffn_w2b, B_alive, hb, B_out2);
                m->t_npu_dense += n5_now_s() - tf0;
                for (int t = 0; t < B_alive; t++) {
                    float *o1 = B_out + (size_t)t * N5_DIM, *o2 = B_out2 + (size_t)t * N5_DIM;
                    for (int i = 0; i < N5_DIM; i++) o1[i] += o2[i];
                    n5_wide_write(B_streams[t], b->ffn_w, b->ffn_ret, o1);
                }
            }
        } else if (b->fkind == 'E') {
            for (int t = 0; t < B_alive; t++) {
                n5_wide_read_norm(B_streams[t], b->ffn_r, b->ffn_norm, B_x + (size_t)t * N5_DIM);
            }
            double ts0 = n5_now_s();
            n5_q4_gemm(m, &b->sh_w1, B_alive, B_x, B_mid);
            n5_clamped_relu2_buf(B_mid, (size_t)B_alive * N5_EXP_HIDDEN);
            if (b->sh_w2_col.w && !b->sh_w2.tile32_va) {
                n5_q4_col_sparse_gemm(m, &b->sh_w2_col, NULL, B_alive, B_mid, B_out);
            } else {
                n5_q4_gemm(m, &b->sh_w2, B_alive, B_mid, B_out);
            }
            m->t_npu_dense += n5_now_s() - ts0;

            int nt = m->pool.nt > 0 ? m->pool.nt : 1;
            memset(sb->v_tzacc, 0, (size_t)nt * (size_t)N5_SPEC_MAX_B * N5_LATENT_DIM * sizeof(float));

            /* Dual-Chip B=2..6 verify: T1 ION hits + ready prefetched ION hits -> Hexagon v79 Op 30!
             * (Fixed: sh_w2 already finished synchronously above, so no !b->sh_w2.tile32_va gate!) */
            int npu_q233_ver = 0;
            (void)npu_q233_ver;
#ifdef N5_HAS_NPU
            npu_q233_ver = (m->npu.enabled && !m->no_npu_moe && m->exp_fmt == N5_EXP_FMT_Q233_5L &&
                            (m->ecache.n_t1 > 0 || m->cold_la_ion) && B_alive >= 2 && B_alive <= N5_SPEC_MAX_B) ? 1 : 0;
            n5_npu_exp_ref_t npu_refs[64];
#endif
            int npu_ids[64], n_npu_q = 0;
            const uint8_t *npu_fb_ptrs[64];
            int t2_ids[64], n_t2 = 0;
            const uint8_t *t2_ptrs[64];
            for (int hi = 0; hi < n_hits; hi++) {
#ifdef N5_HAS_NPU
                int s = hit_slots[hi];
                if (npu_q233_ver && s < m->ecache.n_t1 && m->ecache.slot_va[s]) {
                    npu_refs[n_npu_q] = (n5_npu_exp_ref_t){
                        m->ecache.slot_va[s], m->ecache.slot_fd[s],
                        m->ecache.slot_fd_off[s], &m->ecache.slot_dirty[s]
                    };
                    npu_ids[n_npu_q]     = hit_ids[hi];
                    npu_fb_ptrs[n_npu_q] = hit_ptrs[hi];
                    n_npu_q++;
                    continue;
                }
#endif
                t2_ids[n_t2]  = hit_ids[hi];
                t2_ptrs[n_t2] = hit_ptrs[hi];
                n_t2++;
            }

            /* Harvest draft-prefetched la_ptrs[0..31] hits for this layer (wait only if still in-flight!) */
            for (int pi = 0; pi < n_pre; pi++) {
                int ps = pre_la_slots[pi];
                int e  = pre_ids[pi];
                if (atomic_load_explicit(&m->la_done[ps], memory_order_acquire) == 0) {
                    double tw0 = n5_now_s();
                    while (atomic_load_explicit(&m->la_done[ps], memory_order_acquire) == 0) n5_cpu_relax();
                    m->t_ufs_wait += n5_now_s() - tw0;
                }
                if (atomic_load_explicit(&m->la_done[ps], memory_order_acquire) != 1) continue;
#ifdef N5_HAS_NPU
                if (npu_q233_ver && m->cold_la_ion && m->la_va[ps]) {
                    npu_refs[n_npu_q] = (n5_npu_exp_ref_t){
                        m->la_va[ps], m->la_fd[ps], m->la_fd_off[ps], &m->la_dirty[ps]
                    };
                    npu_ids[n_npu_q]     = e;
                    npu_fb_ptrs[n_npu_q] = m->la_ptrs[ps];
                    n_npu_q++;
                    continue;
                }
#endif
                t2_ids[n_t2]  = e;
                t2_ptrs[n_t2] = m->la_ptrs[ps];
                n_t2++;
            }

            int npu_inflight = 0, npu_sent = 0, npu_done = 0, npu_q_done = 0, npu_failed = 0;
#ifdef N5_HAS_NPU
            if (npu_q233_ver && n_npu_q > 0) {
                int ch = (n_npu_q > (int)Q4_N5_Q233_MAX_EXP) ? (int)Q4_N5_Q233_MAX_EXP : n_npu_q;
                if (n5_ver_npu_q233_launch_refs(m, npu_refs, npu_ids, ch, B_alive, B_zin, exp_w, exp_mask, 0) == 0) {
                    npu_inflight = ch;
                    npu_sent = ch;
                } else {
                    npu_failed = 1;
                }
            }
#else
            (void)npu_inflight; (void)npu_sent; (void)npu_done; (void)npu_q_done; (void)npu_failed; (void)npu_ids; (void)npu_fb_ptrs; (void)n_npu_q;
#endif

            if (n_t2 > 0) {
                double tc0 = n5_now_s();
                if (n_t2 < nt) {
                    for (int hi = 0; hi < n_t2; hi++) {
                        int e = t2_ids[hi];
                        n5_ver_run_one_parallel(m, t2_ptrs[hi], B_alive, exp_mask[e], exp_w[e], B_zin, B_zq, sb->v_tzacc);
                    }
                } else {
                    n5_ver_wave_t vw = {
                        m->exp_fmt == N5_EXP_FMT_Q233_5L, B_alive, n_t2, t2_ptrs, t2_ids,
                        exp_mask, exp_w, B_zin, B_zq, sb->v_tzacc, {0}, {0}, 0
                    };
                    n5_pool_run(&m->pool, n5_ver_wave_worker, &vw);
                    for (int ti = 0; ti < nt; ti++) { m->tot_w2_nz += vw.thread_nz[ti]; m->tot_w2_calls += vw.thread_calls[ti]; }
                }
                m->t_moe_cpu += n5_now_s() - tc0;
            }

#ifdef N5_HAS_NPU
            /* Advance in-flight NPU chunk before cold wave so next chunk overlaps UFS drain! */
            if (npu_inflight > 0 && npu_sent < n_npu_q && !npu_failed) {
                q4_npu_resp_t resp;
                if (n5_npu_dq_read_fast(&m->npu, &resp) == 0 && resp.status == 0) {
                    npu_done += npu_inflight;
                    npu_q_done += npu_inflight;
                    npu_inflight = 0;
                    int ch = n_npu_q - npu_sent;
                    if (ch > (int)Q4_N5_Q233_MAX_EXP) ch = (int)Q4_N5_Q233_MAX_EXP;
                    if (n5_ver_npu_q233_launch_refs(m, npu_refs + npu_sent, npu_ids + npu_sent, ch,
                                                    B_alive, B_zin, exp_w, exp_mask, 1) == 0) {
                        npu_inflight = ch;
                        npu_sent += ch;
                    } else {
                        npu_failed = 1;
                    }
                } else {
                    npu_inflight = 0;
                    npu_failed = 1;
                }
            }
#endif

            /* Continuous 16-slot streaming cold drain (Dual-Chip Cold ION on Hexagon v79 || 6 Oryon cores!) */
            int cold_rem = n_cold;
            while (cold_rem > 0) {
                const uint8_t *w_ptrs[N5_SPEC_RING];
                int w_ids[N5_SPEC_RING], w_slots[N5_SPEC_RING];
                int wn = 0;
                for (int s = 0; s < N5_SPEC_RING; s++) {
                    if (ring_exp[s] < 0) continue;
                    int st = atomic_load_explicit(&ring_done[s], memory_order_acquire);
                    if (st != 0) {
                        if (st == 1) {
                            w_ptrs[wn] = vr_ptrs[s];
                            w_ids[wn]  = ring_exp[s];
                            w_slots[wn] = s;
                            wn++;
                        } else {
                            cold_rem--;
                            if (ring_sub < n_cold) {
                                int ne = cold_e[ring_sub++];
                                ring_exp[s] = ne;
                                atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                                *vr_dirty[s] = 1;
                                n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + ne, 1, 0, vr_ptrs[s], &ring_done[s], NULL);
                                n5_iopool_wake(&m->iopool);
                            } else ring_exp[s] = -1;
                        }
                    }
                }
                int want_wn = (cold_rem >= nt) ? nt : cold_rem;
                if (wn >= want_wn) {
                    int cpu_start = 0;
                    int cold_npu_cnt = 0;
                    (void)cold_npu_cnt;
#ifdef N5_HAS_NPU
                    /* If NPU finished its T1/pref queue, dispatch half of ready cold ION wave to Hexagon v79! */
                    if (npu_q233_ver && m->cold_la_ion && !npu_failed && npu_sent >= n_npu_q && wn >= 2) {
                        if (npu_inflight > 0) {
                            q4_npu_resp_t resp;
                            if (n5_npu_dq_try_read(&m->npu, &resp)) {
                                if (resp.status == 0) { npu_done += npu_inflight; npu_q_done += npu_inflight; npu_inflight = 0; }
                                else { npu_inflight = 0; npu_failed = 1; }
                            }
                        }
                        if (npu_inflight == 0 && !npu_failed) {
                            int want_npu = wn / 2;
                            if (want_npu > (int)Q4_N5_Q233_MAX_EXP) want_npu = (int)Q4_N5_Q233_MAX_EXP;
                            n5_npu_exp_ref_t crefs[Q4_N5_Q233_MAX_EXP];
                            for (int i = 0; i < want_npu; i++) {
                                int rs = w_slots[i];
                                crefs[i] = (n5_npu_exp_ref_t){ vr_va[rs], vr_fd[rs], vr_off[rs], vr_dirty[rs] };
                            }
                            if (n5_ver_npu_q233_launch_refs(m, crefs, w_ids, want_npu, B_alive, B_zin, exp_w, exp_mask,
                                                            npu_done > 0 ? 1 : 0) == 0) {
                                cold_npu_cnt = want_npu;
                                cpu_start = want_npu;
                            }
                        }
                    }
#endif
                    double tmc = n5_now_s();
                    int cpu_wn = wn - cpu_start;
                    if (cpu_wn > 0) {
                        if (cpu_wn < nt) {
                            for (int i = cpu_start; i < wn; i++) {
                                int e = w_ids[i];
                                n5_ver_run_one_parallel(m, w_ptrs[i], B_alive, exp_mask[e], exp_w[e], B_zin, B_zq, sb->v_tzacc);
                            }
                        } else {
                            n5_ver_wave_t vw = {
                                m->exp_fmt == N5_EXP_FMT_Q233_5L, B_alive, cpu_wn, w_ptrs + cpu_start, w_ids + cpu_start,
                                exp_mask, exp_w, B_zin, B_zq, sb->v_tzacc, {0}, {0}, 0
                            };
                            n5_pool_run(&m->pool, n5_ver_wave_worker, &vw);
                            for (int ti = 0; ti < nt; ti++) { m->tot_w2_nz += vw.thread_nz[ti]; m->tot_w2_calls += vw.thread_calls[ti]; }
                        }
                    }
                    m->t_moe_cpu += n5_now_s() - tmc;

#ifdef N5_HAS_NPU
                    /* Drain cold NPU slice BEFORE admitting/refilling those exact ring slots (100% race-free!) */
                    if (cold_npu_cnt > 0) {
                        double tnw = n5_now_s();
                        q4_npu_resp_t resp;
                        if (n5_npu_dq_read_fast(&m->npu, &resp) == 0 && resp.status == 0) {
                            npu_done += cold_npu_cnt;
                            m->t_moe_npu += n5_now_s() - tnw;
                        } else {
                            npu_failed = 1;
                            for (int i = 0; i < cold_npu_cnt; i++) {
                                int e = w_ids[i];
                                n5_ver_run_one_parallel(m, w_ptrs[i], B_alive, exp_mask[e], exp_w[e], B_zin, B_zq, sb->v_tzacc);
                            }
                        }
                    }
#endif
                    int refilled = 0;
                    for (int i = 0; i < wn; i++) {
                        int s = w_slots[i], e = w_ids[i];
                        int gexp = b->moe_idx * N5_N_EXPERTS + e;
                        if (vr_is_la[s]) {
                            n5_admit_la_slot(m, gexp, vr_orig_idx[s]);
                            vr_ptrs[s] = m->la_ptrs[vr_orig_idx[s]];
                            vr_va[s]   = m->la_va[vr_orig_idx[s]];
                            vr_fd[s]   = m->la_fd[vr_orig_idx[s]];
                            vr_off[s]  = m->la_fd_off[vr_orig_idx[s]];
                        } else {
                            n5_admit_cold_slot(m, gexp, vr_orig_idx[s]);
                            vr_ptrs[s] = m->cold_ptrs[vr_orig_idx[s]];
                            vr_va[s]   = m->cold_va[vr_orig_idx[s]];
                            vr_fd[s]   = m->cold_fd[vr_orig_idx[s]];
                            vr_off[s]  = m->cold_fd_off[vr_orig_idx[s]];
                        }
                        cold_rem--;
                        if (ring_sub < n_cold) {
                            int ne = cold_e[ring_sub++];
                            ring_exp[s] = ne;
                            atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                            *vr_dirty[s] = 1;
                            n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + ne, 1, 0, vr_ptrs[s], &ring_done[s], NULL);
                            refilled = 1;
                        } else ring_exp[s] = -1;
                    }
                    if (refilled) n5_iopool_wake(&m->iopool);
                } else {
                    double tw0 = n5_now_s();
                    while (1) {
                        int ready_now = 0;
                        for (int s = 0; s < N5_SPEC_RING; s++) {
                            if (ring_exp[s] >= 0 && atomic_load_explicit(&ring_done[s], memory_order_acquire) != 0) ready_now++;
                        }
                        if (ready_now >= want_wn) break;
                        n5_cpu_relax();
                    }
                    m->t_ufs_wait += n5_now_s() - tw0;
                }
            }

            /* Finish all remaining queued T1/pref ION experts on Hexagon v79 (BEFORE unpinning or releasing la_ptrs!) */
#ifdef N5_HAS_NPU
            while (npu_inflight > 0) {
                q4_npu_resp_t resp;
                if (n5_npu_dq_read_fast(&m->npu, &resp) == 0 && resp.status == 0) {
                    npu_done += npu_inflight;
                    npu_q_done += npu_inflight;
                    npu_inflight = 0;
                    if (npu_sent < n_npu_q && !npu_failed) {
                        int ch = n_npu_q - npu_sent;
                        if (ch > (int)Q4_N5_Q233_MAX_EXP) ch = (int)Q4_N5_Q233_MAX_EXP;
                        if (n5_ver_npu_q233_launch_refs(m, npu_refs + npu_sent, npu_ids + npu_sent, ch,
                                                        B_alive, B_zin, exp_w, exp_mask, 1) == 0) {
                            npu_inflight = ch;
                            npu_sent += ch;
                        } else {
                            npu_failed = 1;
                        }
                    }
                } else {
                    npu_inflight = 0;
                    npu_failed = 1;
                    break;
                }
            }
            if (npu_done > 0) {
                m->npu_exp_cnt += (uint64_t)npu_done;
            }
            if (npu_failed && npu_q_done < n_npu_q) {
                double tc0 = n5_now_s();
                n5_ver_wave_t vw = {
                    m->exp_fmt == N5_EXP_FMT_Q233_5L, B_alive, n_npu_q - npu_q_done, npu_fb_ptrs + npu_q_done, npu_ids + npu_q_done,
                    exp_mask, exp_w, B_zin, B_zq, sb->v_tzacc, {0}, {0}, 0
                };
                n5_pool_run(&m->pool, n5_ver_wave_worker, &vw);
                for (int ti = 0; ti < nt; ti++) { m->tot_w2_nz += vw.thread_nz[ti]; m->tot_w2_calls += vw.thread_calls[ti]; }
                m->t_moe_cpu += n5_now_s() - tc0;
            }
#endif
            /* Admit & release consumed draft-prefetched la_ptrs slots (now safe after NPU finished!) */
            for (int pi = 0; pi < n_pre; pi++) {
                int ps = pre_la_slots[pi];
                int gexp = b->moe_idx * N5_N_EXPERTS + pre_ids[pi];
                n5_admit_la_slot(m, gexp, ps);
                pf->la_slot_for_exp[gexp] = -1;
                pf->la_exp_in_slot[ps] = -1;
            }
            for (int hi = 0; hi < n_hits; hi++) m->ecache.pinned[hit_slots[hi]] = 0;

            memset(B_zacc, 0, (size_t)B_alive * N5_LATENT_DIM * sizeof(float));
#ifdef N5_HAS_NPU
            if (npu_done > 0) {
                const float *zy = (const float *)(m->npu.io_buf + Q4_NPU_IO_Y_OFF);
                size_t n_el = (size_t)B_alive * N5_LATENT_DIM;
                memcpy(B_zacc, zy, n_el * sizeof(float));
            }
#endif
            for (int ti = 0; ti < nt; ti++) {
                const float *src = sb->v_tzacc + (size_t)ti * (size_t)N5_SPEC_MAX_B * N5_LATENT_DIM;
                size_t n_el = (size_t)B_alive * N5_LATENT_DIM;
                for (size_t i = 0; i < n_el; i++) B_zacc[i] += src[i];
            }
            for (int t = 0; t < B_alive; t++) {
                n5_rmsnorm(B_zacc + (size_t)t * N5_LATENT_DIM, b->rnorm,
                           sb->v_znorm + (size_t)t * N5_LATENT_DIM, N5_LATENT_DIM, N5_RMS_EPS);
            }
            n5_q8_gemm(m, &b->up, B_alive, sb->v_znorm, B_out2, sb->v_q8q, sb->v_q8s);
            for (int t = 0; t < B_alive; t++) {
                float *so = B_out + (size_t)t * N5_DIM, *ro = B_out2 + (size_t)t * N5_DIM;
                for (int i = 0; i < N5_DIM; i++) so[i] += ro[i];
                n5_wide_write(B_streams[t], b->ffn_w, b->ffn_ret, so);
            }
        }
    }

    /* Final readout + Single-Sweep Batched lm_head for all B_alive tokens (B=2..6)! */
    for (int t = 0; t < B_alive; t++) {
        n5_wide_read_norm(B_streams[t], m->final_r, m->final_norm, sb->b_h_trunk + (size_t)t * N5_DIM);
    }
    n5_set_sampling_margin(m, temp, min_p);
    n5_lm_head_batch(m, B_alive, sb->b_h_trunk, sb->b_logits);

    /* Exact Speculative Acceptance (Greedy OR Exact General Leviathan p/q with min_p!) */
    int n_verified = B_alive - 1;
    int n_acc = 0;
    int32_t bonus = N5_TOK_EOS;

    if (temp <= 1e-4f) {
        for (int k = 0; k < n_verified; k++) {
            const float *lg = sb->b_logits + (size_t)k * N5_VOCAB;
            int32_t best = 0; float bv = lg[0];
            for (int i = 1; i < N5_VOCAB; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
            if (best == drafts[k]) {
                n_acc++;
            } else {
                bonus = best;
                goto accept_done;
            }
        }
        {
            const float *lg = sb->b_logits + (size_t)n_verified * N5_VOCAB;
            int32_t best = 0; float bv = lg[0];
            for (int i = 1; i < N5_VOCAB; i++) if (lg[i] > bv) { bv = lg[i]; best = i; }
            bonus = best;
        }
    } else {
        /* Exact Leviathan rejection sampling:
         * - When draft_q != NULL (Self-Spec): accept w.p. min(1, p(d)/q(d)), residual max(0, p(v) - q(v))!
         * - When draft_q == NULL (SAM/MTP deterministic q(d)=1): accept w.p. p(d), residual p(v) for v != d! */
        float inv_t = 1.0f / temp;
        float log_mp = (min_p > 0.0f) ? logf(min_p) : -1e30f;
        for (int k = 0; k < n_verified; k++) {
            const float *lg = sb->b_logits + (size_t)k * N5_VOCAB;
            float max_l = lg[0];
#if defined(__aarch64__)
            float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
            for (int i = 0; i < N5_VOCAB; i += 8) {
                vm0 = vmaxq_f32(vm0, vld1q_f32(lg + i));
                vm1 = vmaxq_f32(vm1, vld1q_f32(lg + i + 4));
            }
            max_l = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#else
            for (int i = 1; i < N5_VOCAB; i++) if (lg[i] > max_l) max_l = lg[i];
#endif
            float thr = max_l + temp * log_mp;
            int32_t *ids = m->sc->samp_ids;
            float   *pr  = m->sc->samp_probs;
            int cnt = 0; double sum = 0.0; float p_d = 0.0f;
            for (int i = 0; i < N5_VOCAB; i++) {
                if (lg[i] >= thr) {
                    float p = expf((lg[i] - max_l) * inv_t);
                    ids[cnt] = i; pr[cnt] = p; sum += p;
                    if (i == drafts[k]) p_d = p;
                    cnt++;
                }
            }
            float prob_d = (sum > 0.0) ? (float)(p_d / sum) : 0.0f;
            float q_d = draft_q ? n5_draft_dist_prob(&draft_q[k], drafts[k]) : 1.0f;
            if (q_d > 0.0f && n5_randf(&m->rng) * q_d < prob_d) {
                n_acc++;
            } else {
                double rsum = 0.0;
                if (draft_q) {
                    float inv_sum = (sum > 1e-12) ? (float)(1.0 / sum) : 0.0f;
                    for (int i = 0; i < cnt; i++) {
                        float pv = pr[i] * inv_sum;
                        float qv = n5_draft_dist_prob(&draft_q[k], ids[i]);
                        float df = pv - qv;
                        pr[i] = (df > 0.0f) ? df : 0.0f;
                        rsum += (double)pr[i];
                    }
                } else {
                    for (int i = 0; i < cnt; i++) {
                        if (ids[i] == drafts[k]) pr[i] = 0.0f;
                        else rsum += (double)pr[i];
                    }
                }
                if (rsum <= 1e-12) {
                    bonus = n5_sample(m, lg, temp, min_p);
                } else {
                    float r = n5_randf(&m->rng) * (float)rsum;
                    float acc = 0.0f;
                    int32_t last_valid = -1;
                    bonus = -1;
                    for (int i = 0; i < cnt; i++) {
                        if (pr[i] <= 0.0f) continue;
                        last_valid = ids[i];
                        acc += pr[i];
                        if (acc >= r) { bonus = ids[i]; break; }
                    }
                    if (bonus < 0) bonus = (last_valid >= 0) ? last_valid : n5_sample(m, lg, temp, min_p);
                }
                goto accept_done;
            }
        }
        bonus = n5_sample(m, sb->b_logits + (size_t)n_verified * N5_VOCAB, temp, min_p);
    }

accept_done:
    /* 100% Bit-Exact O(1) Dual-Bank Flip + CDSP-Native Selective GDP Rollback (0 CPU sync when Fused GDP ran!) */
    {
        int any_cpu_mut = 0;
        const float *ion_rep_synced = NULL;
        for (int bi = 0; bi < N5_N_BLOCKS; bi++) {
            const n5_block_t *b = &m->blocks[bi];
            if (b->mkind != 'M') continue;
            int gi = b->gdp_idx;
            if (layer_b_ran[gi] - 1 <= n_acc) {
                if (!layer_ran_cdsp[gi]) any_cpu_mut = 1;
                continue;
            }
            /* O(1) instant bank flip: live bank is now bit-exact post-b=0 snapshot! */
            m->gdp_active_bank_mask ^= (1u << (uint32_t)gi);
            if (n_acc > 0) {
                int replayed_cdsp = 0;
#ifdef N5_HAS_NPU
                if (layer_ran_cdsp[gi] && m->gdp_cdsp_spec_ok && m->gdp_rep_qkvg_va) {
                    uint32_t rep_va = m->gdp_rep_qkvg_va +
                        (uint32_t)((size_t)gi * (size_t)N5_SPEC_MAX_DRAFT * N5_GDP_QKVG_DIM * sizeof(float));
                    if (n5_npu_gdp_replay(m, b, n_acc,
                                          sb->rep_db + (size_t)gi * (size_t)N5_SPEC_MAX_DRAFT * 96u,
                                          rep_va) == 0) {
                        replayed_cdsp = 1;
                    }
                }
#endif
                if (!replayed_cdsp) {
                    n5_gdp_sync_to_cpu(m);
                    const float *rep_base = sb->rep_qkvg;
                    if (!rep_base) {
                        if (!ion_rep_synced) {
                            fprintf(stderr, "[N5-GDP] WARN: CDSP Op 31 replay failed at gi=%d (n_acc=%d); "
                                            "syncing ION rep_qkvg to CPU for bit-exact replay!\n", gi, n_acc);
                            ion_rep_synced = n5_gdp_sync_rep_to_cpu(m);
                        }
                        rep_base = ion_rep_synced;
                    }
                    if (rep_base) {
                        n5_gdp_batch_job_t gj = {
                            rep_base   + (size_t)gi * (size_t)N5_SPEC_MAX_DRAFT * N5_GDP_QKVG_DIM,
                            sb->rep_db + (size_t)gi * (size_t)N5_SPEC_MAX_DRAFT * 96u,
                            b->gdp_conv, b->gdp_alog, b->gdp_dtbias, b->gdp_onorm,
                            n5_gdp_layer_conv_host(m, gi),
                            n5_gdp_layer_s_host(m, gi),
                            sb->v_mid, NULL, NULL, n_acc, 0
                        };
                        n5_pool_run(&m->pool, n5_gdp_fused_worker, &gj);
                    }
                    any_cpu_mut = 1;
                }
            } else if (!layer_ran_cdsp[gi]) {
                any_cpu_mut = 1;
            }
        }
        if (any_cpu_mut) n5_gdp_mark_cpu_dirty(m);
    }

    /* Clean up remaining draft-time prefetch pins & in-flight reads before returning */
    n5_spec_prefetch_cleanup(m, pf);

    /* DSA KV is append-only -> exact rollback is just setting m->pos! */
    m->pos = base_pos + n_acc + 1;
    if (out_h_trunk) memcpy(out_h_trunk, sb->b_h_trunk + (size_t)n_acc * N5_DIM, N5_DIM * sizeof(float));
    sb->total_verify_rounds++;
    sb->total_draft_verified += (uint64_t)n_verified;
    sb->total_draft_accepted += (uint64_t)n_acc;
    if (was_self_spec) {
        sb->self_rounds++;
        sb->self_drafts   += (uint64_t)n_verified;
        sb->self_accepted += (uint64_t)n_acc;
    }
    *out_n_accepted = n_acc;
    *out_bonus_tok = bonus;
    return 0;
}

static inline int n5_verify_batch(n5_model_t *m, n5_spec_bufs_t *sb,
                                  int32_t cur_tok, const int32_t *drafts, int n_draft,
                                  float temp, float min_p, int trunc_budget,
                                  int *out_n_accepted, int32_t *out_bonus_tok, float *out_h_trunk) {
    return n5_verify_batch_ex(m, sb, cur_tok, drafts, n_draft, NULL,
                              temp, min_p, trunc_budget, out_n_accepted, out_bonus_tok, out_h_trunk);
}

#endif /* NEMO5_SPEC_H */
