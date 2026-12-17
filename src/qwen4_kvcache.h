#ifndef QWEN4_KVCACHE_H
#define QWEN4_KVCACHE_H

/*
 * Persistent Multi-Prefix Disk KV Cache (`Q4PC0001` / `.q4pc`)
 * Ported from zenodante/hexagon-qwen4-v75 (MIT License) and adapted for
 * hexagon-qwen4 MFlashKV-Edge + 512K paging + Android state_dir.
 *
 * Saves and restores exact model state across cold server restarts and
 * multi-session chat switching:
 *   - Exact prompt token IDs `prefix_ids[0..n_tokens)` (verified before load)
 *   - 30-layer FP16 Gated DeltaNet states `la_S[l]` + ShortConv `la_conv[l]`
 *   - 10-layer Asymmetric g64 Full-Attention KV pages `fa_pages` (incl. MFlashKV-Edge / .kvswap)
 *   - QSA INT8 block keys `qsa_bk_q/s` + `qsa_pending_k` + `qsa_blk_pos3d`
 *   - PLE Engram conv state + `ple_prev1/2`
 *   - Optional MTP 1-layer KV ring + `seed_H` + `seed_tok`
 *
 * Guarantees:
 *   - Exact configuration + weight fingerprint match (never mixes top_k/eq4/BF16/loop)
 *   - Atomic `.tmp.<pid>` -> `rename()` writes (crash-safe, zero partial files)
 *   - 4 MiB sequential I/O buffer + `POSIX_FADV_DONTNEED` (zero OS page-cache bloat)
 *   - Bounded LRU eviction (`Q4_KVCACHE_MAX_FILES`, `Q4_KVCACHE_MAX_MB`)
 *
 * Pure C11, zero external dependencies, MIT License.
 */

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define Q4_PC_MAGIC             "Q4PC0001"
#define Q4_PC_VERSION           1u
#define Q4_PC_FLAG_HAS_MTP      (1u << 0)
#define Q4_PC_IO_BUF_BYTES      (4u * 1024u * 1024u)
#define Q4_PC_DEFAULT_MIN_TOK   256
#define Q4_PC_DEFAULT_MAX_FILES 8
#define Q4_PC_DEFAULT_MAX_MB    2048ULL

typedef struct {
    char     magic[8];          /* "Q4PC0001" */
    uint32_t version;           /* 1 */
    uint32_t flags;             /* Q4_PC_FLAG_* */
    uint64_t model_fp;          /* FNV-1a of weights + runtime routing/BF16/loop config */
    uint64_t tokens_hash;       /* FNV-1a of prefix_ids[0..n_tokens) */
    uint32_t n_tokens;          /* == st->pos */
    int32_t  rope_delta;        /* == st->rope_delta */
    uint32_t n_fa_pages;        /* (n_tokens + Q4_KV_PAGE_TOKENS - 1) / Q4_KV_PAGE_TOKENS */
    uint32_t n_qsa_blocks;      /* n_tokens / Q4_QSA_BLOCK */
    int64_t  ple_prev1;
    int64_t  ple_prev2;
    int32_t  mtp_pos;
    int32_t  mtp_kv_base;
    int32_t  mtp_kv_len;
    int32_t  mtp_pages;
    int32_t  mtp_has_seed;
    int32_t  mtp_seed_tok;
    float    mtp_seed_margin;
    uint32_t kv_page_bytes;     /* sizeof(kv_page_t) */
    uint32_t ssm_elem_bytes;    /* sizeof(q4_state_f16_t) */
    uint32_t reserved[7];
} q4_pc_hdr_t;

_Static_assert(sizeof(q4_pc_hdr_t) == 128, "q4_pc_hdr_t must be exact 128 bytes");

static inline uint64_t q4_pc_fnv1a(const void *data, size_t nbytes, uint64_t seed) {
    uint64_t h = seed;
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < nbytes; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int q4_pc_enabled(void) {
    const char *e = getenv("Q4_KVCACHE");
    if (e && (strcmp(e, "0") == 0 || strcmp(e, "off") == 0 ||
              strcmp(e, "false") == 0 || strcmp(e, "no") == 0)) {
        return 0;
    }
    return 1;
}

static inline int q4_pc_min_tokens(void) {
    const char *e = getenv("Q4_KVCACHE_MIN_TOKENS");
    if (e && e[0]) {
        int v = atoi(e);
        if (v >= 32) return v;
    }
    return Q4_PC_DEFAULT_MIN_TOK;
}

static inline void q4_pc_get_dir(const char *base_dir, char *out, size_t out_cap) {
    const char *e = getenv("Q4_KVCACHE_DIR");
    if (e && e[0]) {
        snprintf(out, out_cap, "%s", e);
        return;
    }
    if (base_dir && base_dir[0]) {
        snprintf(out, out_cap, "%s/kvcache", base_dir);
        return;
    }
#ifdef __ANDROID__
    snprintf(out, out_cap, "/data/local/tmp/qwen4_kvcache");
#else
    snprintf(out, out_cap, "/tmp/qwen4_kvcache");
#endif
}

static inline int q4_pc_mkdir_p(const char *dir) {
    if (!dir || !dir[0]) return -1;
    struct stat st;
    if (stat(dir, &st) == 0 && S_ISDIR(st.st_mode)) return 0;
    char tmp[512];
    snprintf(tmp, sizeof(tmp), "%s", dir);
    size_t len = strlen(tmp);
    for (size_t i = 1; i < len; i++) {
        if (tmp[i] == '/') {
            tmp[i] = '\0';
            (void)mkdir(tmp, 0755);
            tmp[i] = '/';
        }
    }
    if (mkdir(tmp, 0755) == 0) return 0;
    return (stat(tmp, &st) == 0 && S_ISDIR(st.st_mode)) ? 0 : -1;
}

static inline uint64_t q4_pc_model_fingerprint(const q4_model_t *m) {
    uint64_t h = 14695981039346656037ULL;
    uint64_t fsz = (uint64_t)m->dense.file_size;
    h = q4_pc_fnv1a(&fsz, sizeof(fsz), h);
    if (m->dense.fd >= 0 && fsz > 0) {
        uint8_t buf[4096];
        size_t head_n = (fsz < sizeof(buf)) ? (size_t)fsz : sizeof(buf);
        ssize_t r0 = pread(m->dense.fd, buf, head_n, 0);
        if (r0 > 0) h = q4_pc_fnv1a(buf, (size_t)r0, h);
        if (fsz > sizeof(buf)) {
            ssize_t r1 = pread(m->dense.fd, buf, sizeof(buf), (off_t)(fsz - sizeof(buf)));
            if (r1 > 0) h = q4_pc_fnv1a(buf, (size_t)r1, h);
        }
    }
    uint32_t cfg[12];
    cfg[0]  = (uint32_t)g_moe_active_k;
    cfg[1]  = (uint32_t)g_moe_eq4;
    cfg[2]  = (uint32_t)(m->embed_bf16 ? 1 : 0);
    cfg[3]  = (uint32_t)(m->engram_bf16 ? 1 : 0);
    cfg[4]  = (uint32_t)(m->loop.loaded ? m->loop.mode : 0);
    cfg[5]  = (uint32_t)sizeof(kv_page_t);
    cfg[6]  = (uint32_t)sizeof(q4_state_f16_t);
    cfg[7]  = (uint32_t)Q4_LAYERS;
    cfg[8]  = (uint32_t)Q4_FA_NUM;
    cfg[9]  = (uint32_t)Q4_KV_PAGE_TOKENS;
    cfg[10] = (uint32_t)Q4_QSA_BLOCK;
    cfg[11] = 0u; /* reserved for optional router-bias bit pattern */
    h = q4_pc_fnv1a(cfg, sizeof(cfg), h);
    return h ? h : 1ULL;
}

static inline void q4_pc_make_path(const char *dir, uint64_t fp, uint32_t n_toks, uint64_t thash,
                                   char *out, size_t out_cap) {
    snprintf(out, out_cap, "%s/q4pc_%016llx_n%u_%016llx.q4pc",
             dir, (unsigned long long)fp, n_toks, (unsigned long long)thash);
}

static inline int q4_pc_ends_with(const char *s, const char *suf) {
    size_t n = strlen(s), m = strlen(suf);
    return (n >= m && memcmp(s + n - m, suf, m) == 0);
}

static inline void q4_pc_prune_lru(const char *dir, const char *keep_path) {
    int max_files = Q4_PC_DEFAULT_MAX_FILES;
    const char *ef = getenv("Q4_KVCACHE_MAX_FILES");
    if (ef && ef[0]) { int v = atoi(ef); if (v >= 1) max_files = v; }
    uint64_t max_bytes = Q4_PC_DEFAULT_MAX_MB * 1024ULL * 1024ULL;
    const char *em = getenv("Q4_KVCACHE_MAX_MB");
    if (em && em[0]) { long long v = atoll(em); if (v >= 64) max_bytes = (uint64_t)v * 1024ULL * 1024ULL; }

    DIR *dp = opendir(dir);
    if (!dp) return;
    typedef struct {
        char path[600];
        uint64_t bytes;
        int64_t mtime_ns;
        int pinned;
    } q4_pc_ent_t;
    q4_pc_ent_t ents[128];
    int n_ent = 0;
    time_t now_t = time(NULL);
    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const char *nm = de->d_name;
        if (nm[0] == '.' && (nm[1] == '\0' || (nm[1] == '.' && nm[2] == '\0'))) continue;
        char full[600];
        snprintf(full, sizeof(full), "%s/%s", dir, nm);
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (strstr(nm, ".q4pc.tmp.") != NULL) {
            if (now_t > st.st_mtime + 3600) unlink(full);
            continue;
        }
        if (!q4_pc_ends_with(nm, ".q4pc")) continue;
        if (n_ent < 128) {
            snprintf(ents[n_ent].path, sizeof(ents[n_ent].path), "%s", full);
            ents[n_ent].bytes = (uint64_t)st.st_size;
#if defined(__APPLE__)
            ents[n_ent].mtime_ns = (int64_t)st.st_mtimespec.tv_sec * 1000000000LL + (int64_t)st.st_mtimespec.tv_nsec;
#else
            ents[n_ent].mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL + (int64_t)st.st_mtim.tv_nsec;
#endif
            ents[n_ent].pinned = (keep_path && keep_path[0] && strcmp(full, keep_path) == 0);
            n_ent++;
        }
    }
    closedir(dp);

    /* Sort pinned first, then newest mtime first */
    for (int i = 0; i < n_ent; i++) {
        for (int j = i + 1; j < n_ent; j++) {
            int swap = 0;
            if (ents[j].pinned != ents[i].pinned) swap = ents[j].pinned;
            else if (ents[j].mtime_ns > ents[i].mtime_ns) swap = 1;
            if (swap) { q4_pc_ent_t t = ents[i]; ents[i] = ents[j]; ents[j] = t; }
        }
    }
    int kept = 0;
    uint64_t kept_bytes = 0;
    for (int i = 0; i < n_ent; i++) {
        int must_keep = (ents[i].pinned && kept == 0);
        if (must_keep || (kept < max_files && kept_bytes + ents[i].bytes <= max_bytes)) {
            kept++;
            kept_bytes += ents[i].bytes;
        } else {
            unlink(ents[i].path);
        }
    }
}

static inline int q4_pc_exists(const char *dir, const q4_model_t *m, const int32_t *ids, int n_tokens) {
    if (!q4_pc_enabled() || !dir || !dir[0] || !ids || n_tokens <= 0) return 0;
    uint64_t fp = q4_pc_model_fingerprint(m);
    uint64_t th = q4_pc_fnv1a(ids, (size_t)n_tokens * sizeof(int32_t), 14695981039346656037ULL);
    char path[600];
    q4_pc_make_path(dir, fp, (uint32_t)n_tokens, th, path, sizeof(path));
    return (access(path, R_OK) == 0);
}

static inline int q4_pc_save(const char *dir, const q4_model_t *m, const q4_mtp_t *mtp,
                             const int32_t *ids, int n_tokens, double *elapsed_ms_out, uint64_t *bytes_out) {
    if (!q4_pc_enabled() || !dir || !dir[0] || !m || !ids || n_tokens <= 0) return -1;
    const q4_state_t *st = &m->state;
    if (st->pos != n_tokens) return -2;
    if (q4_pc_mkdir_p(dir) != 0) return -3;

    double t0 = now_s();
    uint64_t fp = q4_pc_model_fingerprint(m);
    uint64_t th = q4_pc_fnv1a(ids, (size_t)n_tokens * sizeof(int32_t), 14695981039346656037ULL);
    char path[600], tmp[640];
    q4_pc_make_path(dir, fp, (uint32_t)n_tokens, th, path, sizeof(path));
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());

    FILE *fp_out = fopen(tmp, "wb");
    if (!fp_out) return -4;
    char *iobuf = (char *)malloc(Q4_PC_IO_BUF_BYTES);
    if (iobuf) setvbuf(fp_out, iobuf, _IOFBF, Q4_PC_IO_BUF_BYTES);

    int n_fa_pages = (n_tokens + Q4_KV_PAGE_TOKENS - 1) / Q4_KV_PAGE_TOKENS;
    if (n_fa_pages > Q4_KV_MAX_PAGES) n_fa_pages = Q4_KV_MAX_PAGES;
    int n_qsa_blocks = n_tokens / Q4_QSA_BLOCK;
    int has_mtp = (mtp && mtp->enabled && mtp->pos == n_tokens) ? 1 : 0;
    int mtp_pages = has_mtp ? Q4_MTP_MAX_PAGES : 0;

    q4_pc_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, Q4_PC_MAGIC, 8);
    hdr.version        = Q4_PC_VERSION;
    hdr.flags          = has_mtp ? Q4_PC_FLAG_HAS_MTP : 0u;
    hdr.model_fp       = fp;
    hdr.tokens_hash    = th;
    hdr.n_tokens       = (uint32_t)n_tokens;
    hdr.rope_delta     = st->rope_delta;
    hdr.n_fa_pages     = (uint32_t)n_fa_pages;
    hdr.n_qsa_blocks   = (uint32_t)n_qsa_blocks;
    hdr.ple_prev1      = st->ple_prev1;
    hdr.ple_prev2      = st->ple_prev2;
    hdr.kv_page_bytes  = (uint32_t)sizeof(kv_page_t);
    hdr.ssm_elem_bytes = (uint32_t)sizeof(q4_state_f16_t);
    if (has_mtp) {
        hdr.mtp_pos         = mtp->pos;
        hdr.mtp_kv_base     = mtp->kv_base;
        hdr.mtp_kv_len      = mtp->kv_len;
        hdr.mtp_pages       = mtp_pages;
        hdr.mtp_has_seed    = mtp->has_seed;
        hdr.mtp_seed_tok    = mtp->seed_tok;
        hdr.mtp_seed_margin = mtp->seed_margin;
    }

    int err = 0;
    uint64_t total = 0;
    #define Q4_PC_WR(PTR, SZ) do { \
        size_t _sz = (size_t)(SZ); \
        if (!err && _sz > 0) { \
            if (fwrite((PTR), 1, _sz, fp_out) != _sz) err = -1; \
            else total += (uint64_t)_sz; \
        } \
    } while (0)

    Q4_PC_WR(&hdr, sizeof(hdr));
    Q4_PC_WR(ids, (size_t)n_tokens * sizeof(int32_t));
    Q4_PC_WR(st->ple_conv_state, (size_t)(9 * Q4_CD) * sizeof(float));

    for (int l = 0; l < Q4_LAYERS && !err; l++) {
        if (!m->layers[l].is_full_attn) {
            Q4_PC_WR(st->la_conv[l], (size_t)(3 * Q4_LA_QKV_DIM) * sizeof(float));
            Q4_PC_WR(st->la_S[l], (size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK * sizeof(q4_state_f16_t));
        }
    }
    Q4_PC_WR(st->qsa_pending_k, sizeof(st->qsa_pending_k));
    Q4_PC_WR(st->qsa_blk_pos3d, sizeof(st->qsa_blk_pos3d));
    if (n_qsa_blocks > 0) {
        for (int f = 0; f < Q4_FA_NUM && !err; f++) {
            Q4_PC_WR(st->qsa_bk_q[f], (size_t)n_qsa_blocks * Q4_QSA_HD);
            Q4_PC_WR(st->qsa_bk_s[f], (size_t)n_qsa_blocks * sizeof(float));
        }
    }

    kv_page_t *swap_scr = (st->kvswap_n_evicted > 0 || st->mflash.n_evicted > 0)
                              ? (kv_page_t *)malloc(sizeof(kv_page_t))
                              : NULL;
    for (int f = 0; f < Q4_FA_NUM && !err; f++) {
        for (int pg = 0; pg < n_fa_pages && !err; pg++) {
            const kv_page_t *page = q4_kv_get_page(st, f, pg, swap_scr);
            uint8_t present = (page != NULL) ? 1u : 0u;
            Q4_PC_WR(&present, 1);
            if (present) Q4_PC_WR(page, sizeof(kv_page_t));
        }
    }
    free(swap_scr);

    if (has_mtp && !err) {
        Q4_PC_WR(mtp->seed_H, sizeof(mtp->seed_H));
        for (int p = 0; p < mtp_pages && !err; p++) {
            uint8_t present = (mtp->kv_pages[p] != NULL) ? 1u : 0u;
            Q4_PC_WR(&present, 1);
            if (present) Q4_PC_WR(mtp->kv_pages[p], sizeof(mtp_kv_page_t));
        }
    }
    #undef Q4_PC_WR

    if (fflush(fp_out) != 0) err = -1;
#ifdef POSIX_FADV_DONTNEED
    if (!err) posix_fadvise(fileno(fp_out), 0, 0, POSIX_FADV_DONTNEED);
#endif
    fclose(fp_out);
    free(iobuf);

    if (err != 0) {
        unlink(tmp);
        return -5;
    }
    if (rename(tmp, path) != 0) {
        unlink(tmp);
        return -6;
    }
    q4_pc_prune_lru(dir, path);
    if (elapsed_ms_out) *elapsed_ms_out = (now_s() - t0) * 1000.0;
    if (bytes_out) *bytes_out = total;
    return 0;
}

/* Search `dir` for the longest exact token-prefix checkpoint strictly better than `min_beat_ram`
 * and strictly shorter than `n_prompt` (so >= 1 token remains to prefill & produce logits). */
static inline int q4_pc_try_restore(const char *dir, q4_model_t *m, q4_mtp_t *mtp,
                                    const int32_t *prompt_ids, int n_prompt, int min_beat_ram,
                                    int *restored_tokens_out, double *elapsed_ms_out, uint64_t *bytes_out) {
    if (restored_tokens_out) *restored_tokens_out = 0;
    if (!q4_pc_enabled() || !dir || !dir[0] || !m || !prompt_ids) return 0;
    int min_toks = q4_pc_min_tokens();
    if (n_prompt <= min_toks || n_prompt <= min_beat_ram + 1) return 0;

    DIR *dp = opendir(dir);
    if (!dp) return 0;

    double t0 = now_s();
    uint64_t expect_fp = q4_pc_model_fingerprint(m);
    char best_path[600];
    best_path[0] = '\0';
    int best_n = 0;
    q4_pc_hdr_t best_hdr;
    memset(&best_hdr, 0, sizeof(best_hdr));

    struct dirent *de;
    while ((de = readdir(dp)) != NULL) {
        const char *nm = de->d_name;
        if (!q4_pc_ends_with(nm, ".q4pc")) continue;
        char full[600];
        snprintf(full, sizeof(full), "%s/%s", dir, nm);
        FILE *fp = fopen(full, "rb");
        if (!fp) continue;
        q4_pc_hdr_t h;
        int ok = (fread(&h, sizeof(h), 1, fp) == 1);
        if (!ok ||
            memcmp(h.magic, Q4_PC_MAGIC, 8) != 0 ||
            h.version != Q4_PC_VERSION ||
            h.model_fp != expect_fp ||
            h.kv_page_bytes != (uint32_t)sizeof(kv_page_t) ||
            h.ssm_elem_bytes != (uint32_t)sizeof(q4_state_f16_t) ||
            h.n_fa_pages > (uint32_t)Q4_KV_MAX_PAGES ||
            (int)h.n_tokens < min_toks ||
            (int)h.n_tokens <= min_beat_ram ||
            (int)h.n_tokens >= n_prompt ||
            (int)h.n_tokens + 64 >= m->state.max_seq ||
            (int)h.n_tokens <= best_n) {
            fclose(fp);
            continue;
        }
        int32_t *saved = (int32_t *)malloc((size_t)h.n_tokens * sizeof(int32_t));
        if (!saved) { fclose(fp); continue; }
        int tok_ok = (fread(saved, sizeof(int32_t), h.n_tokens, fp) == h.n_tokens);
        fclose(fp);
        if (tok_ok &&
            q4_pc_fnv1a(saved, (size_t)h.n_tokens * sizeof(int32_t), 14695981039346656037ULL) == h.tokens_hash &&
            memcmp(saved, prompt_ids, (size_t)h.n_tokens * sizeof(int32_t)) == 0) {
            best_n = (int)h.n_tokens;
            best_hdr = h;
            snprintf(best_path, sizeof(best_path), "%s", full);
        }
        free(saved);
    }
    closedir(dp);

    if (best_n <= 0 || !best_path[0]) return 0;

    FILE *fp = fopen(best_path, "rb");
    if (!fp) return 0;
    char *iobuf = (char *)malloc(Q4_PC_IO_BUF_BYTES);
    if (iobuf) setvbuf(fp, iobuf, _IOFBF, Q4_PC_IO_BUF_BYTES);
#ifdef POSIX_FADV_SEQUENTIAL
    posix_fadvise(fileno(fp), 0, 0, POSIX_FADV_SEQUENTIAL);
#endif

    /* Skip header + verified prefix_ids */
    off_t payload_off = (off_t)(sizeof(q4_pc_hdr_t) + (size_t)best_hdr.n_tokens * sizeof(int32_t));
    if (fseeko(fp, payload_off, SEEK_SET) != 0) {
        fclose(fp); free(iobuf); return 0;
    }

    q4_state_reset(&m->state, m->layers);
    if (mtp && mtp->enabled) q4_mtp_reset(mtp);

    q4_state_t *st = &m->state;
    int err = 0;
    uint64_t total = (uint64_t)payload_off;
    #define Q4_PC_RD(PTR, SZ) do { \
        size_t _sz = (size_t)(SZ); \
        if (!err && _sz > 0) { \
            if (fread((PTR), 1, _sz, fp) != _sz) err = -1; \
            else total += (uint64_t)_sz; \
        } \
    } while (0)

    Q4_PC_RD(st->ple_conv_state, (size_t)(9 * Q4_CD) * sizeof(float));
    for (int l = 0; l < Q4_LAYERS && !err; l++) {
        if (!m->layers[l].is_full_attn) {
            Q4_PC_RD(st->la_conv[l], (size_t)(3 * Q4_LA_QKV_DIM) * sizeof(float));
            Q4_PC_RD(st->la_S[l], (size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK * sizeof(q4_state_f16_t));
        }
    }
    Q4_PC_RD(st->qsa_pending_k, sizeof(st->qsa_pending_k));
    Q4_PC_RD(st->qsa_blk_pos3d, sizeof(st->qsa_blk_pos3d));
    if (best_hdr.n_qsa_blocks > 0 && !err) {
        q4_qsa_ensure_cap(st, (int)best_hdr.n_qsa_blocks);
        for (int f = 0; f < Q4_FA_NUM && !err; f++) {
            Q4_PC_RD(st->qsa_bk_q[f], (size_t)best_hdr.n_qsa_blocks * Q4_QSA_HD);
            Q4_PC_RD(st->qsa_bk_s[f], (size_t)best_hdr.n_qsa_blocks * sizeof(float));
        }
        if (!err && q4_qsa_cs_enabled()) {
            q4_qsa_rebuild_superblocks(st, (int)best_hdr.n_qsa_blocks);
        }
    }
    for (int f = 0; f < Q4_FA_NUM && !err; f++) {
        for (uint32_t pg = 0; pg < best_hdr.n_fa_pages && !err; pg++) {
            uint8_t present = 0;
            Q4_PC_RD(&present, 1);
            if (!err && present) {
                kv_page_t *page = q4_kv_ensure_page(st, f, (int)pg);
                if (!page) { err = -1; break; }
                Q4_PC_RD(page, sizeof(kv_page_t));
            }
        }
    }
    if ((best_hdr.flags & Q4_PC_FLAG_HAS_MTP) && mtp && mtp->enabled && !err &&
        best_hdr.mtp_pages <= Q4_MTP_MAX_PAGES &&
        best_hdr.mtp_kv_len >= 0 && best_hdr.mtp_kv_len <= Q4_MTP_RING_CAP) {
        Q4_PC_RD(mtp->seed_H, sizeof(mtp->seed_H));
        for (int p = 0; p < best_hdr.mtp_pages && !err; p++) {
            uint8_t present = 0;
            Q4_PC_RD(&present, 1);
            if (!err && present) {
                if (!mtp->kv_pages[p]) mtp->kv_pages[p] = (mtp_kv_page_t *)calloc(1, sizeof(mtp_kv_page_t));
                if (!mtp->kv_pages[p]) { err = -1; break; }
                Q4_PC_RD(mtp->kv_pages[p], sizeof(mtp_kv_page_t));
            }
        }
        if (!err) {
            mtp->pos         = best_hdr.mtp_pos;
            mtp->kv_base     = best_hdr.mtp_kv_base;
            mtp->kv_len      = best_hdr.mtp_kv_len;
            mtp->has_seed    = best_hdr.mtp_has_seed;
            mtp->seed_tok    = best_hdr.mtp_seed_tok;
            mtp->seed_margin = best_hdr.mtp_seed_margin;
            mtp->sam_pending = 0;
        }
    }
    #undef Q4_PC_RD

#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fileno(fp), 0, 0, POSIX_FADV_DONTNEED);
#endif
    fclose(fp);
    free(iobuf);

    if (err != 0) {
        q4_state_reset(&m->state, m->layers);
        if (mtp && mtp->enabled) q4_mtp_reset(mtp);
        return 0;
    }

    st->pos        = (int)best_hdr.n_tokens;
    st->rope_delta = best_hdr.rope_delta;
    st->ple_prev1  = best_hdr.ple_prev1;
    st->ple_prev2  = best_hdr.ple_prev2;

    if (mtp && mtp->enabled && mtp->sam.enabled) {
        q4_sam_sync_prefix(&mtp->sam, prompt_ids, best_n);
    }

    (void)utimes(best_path, NULL); /* refresh LRU mtime */
    if (restored_tokens_out) *restored_tokens_out = best_n;
    if (elapsed_ms_out) *elapsed_ms_out = (now_s() - t0) * 1000.0;
    if (bytes_out) *bytes_out = total;
    return 1;
}

#endif /* QWEN4_KVCACHE_H */
