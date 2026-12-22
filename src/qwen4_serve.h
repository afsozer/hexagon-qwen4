#ifndef QWEN4_SERVE_H
#define QWEN4_SERVE_H

/*
 * Embedded localhost-only HTTP/1.1 + SSE server for Hexa Android app.
 * Binds strictly to 127.0.0.1:<port>.
 *
 * Features:
 *   - Lazy model load on first chat (~1.7s on Honor Magic7 Pro)
 *   - 5-minute idle watchdog auto-unloads model (frees all ~3.4 GB RAM -> <2 MB idle)
 *   - Instant /v1/stop via concurrent request handler + atomic abort flag
 *   - Multi-turn KV/DeltaNet/PLE state + /v1/reset + /v1/unload + /v1/mode (4bit/8bit)
 *   - UTF-8 multi-byte safe token streaming (zero broken Turkish glyphs)
 */
#include <arpa/inet.h>
#include <dirent.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/time.h>

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif

#define IK_EMBEDDED 1
#include "inkling2_engine.c"
#define N5_EMBEDDED 1
#include "nemo5_engine.c"

typedef struct {
    uint64_t hash;
    int      w, h, hm, wm;
    float   *embs;
    uint64_t stamp;
} n5_vis_cache_ent_t;

typedef struct {
    char dir[256];
    char dense_name[128];
    char state_dir[256];
    uint32_t model_fp;
    int  nthreads;
    int  cache_mb;
    int  max_seq;
    int  use_npu;
    int  npu_moe_only;
    int  standalone_npu;
    int  sfd;
    int  has_autosave;
    char active_state_id[64];
    char running_state_id[64];
    int  discard_running_state;
    int  discard_saved_state;

    pthread_mutex_t mu;
    int  loaded;
    int  loading;
    int  busy;
    int  busy_kind; /* 0=idle, 1=chat, 2=title */
    int  mtp_wanted;
    int  loop_mode; /* Q4_LOOP_OFF/AUTO/T2/T3 (persisted across idle unload/reload) */
    q4_model_t model;
    q4_mtp_t   mtp;
    q4_council_state_t council;
    char       council_state_id[64];
    char       council_roles[Q4_COUNCIL_MAX_B][64];
    int        q4_hot_dirty;
    float      q4_loop_base_tau1;
    float      base_router_bias;
    int        is_inkling2;
    ik_model_t ik_model;
    int        is_nemo5;
    int        n5_mtp_wanted; /* opt-in on Nemo5: SAM+Lookahead is 2.2x faster than MTP on 512-expert MoE! */
    n5_model_t n5_model;
    n5_sam_t   n5_sam;
    n5_mtp_t   n5_mtp;
    n5_spec_bufs_t n5_sbuf;
    char       n5_effort[16]; /* "low" | "high" | "max" | "none" */
    char       n5_active_effort[16]; /* effort currently baked into live n5_model KV/state */
    char       n5_hot_ws[48]; /* optional workspace slug for workspace-scoped .m5hot */
    int        n5_hot_dirty;  /* deferred .m5hot save: flushed on idle (>45s), workspace switch, or unload */
    n5_vis_cache_ent_t n5_vis_cache[4]; /* Dalga 2B: prewarmed HMX Vision embeddings (0.00s TTFT!) */
    uint64_t   n5_vis_stamp;
    float *logits;   /* 3 * Q4_VOCAB floats (supports B=3 MTP verify) */
    float *verify_H; /* 3 * Q4_CD floats */
    int32_t *oai_ids; /* Committed token IDs in live KV cache for OpenAI automatic prefix reuse */
    int      oai_n_ids;
    int      oai_cap;
    double last_tok_s;
    double last_active_s;
    _Atomic int abort_gen;
    _Atomic int force_answer; /* POST /v1/think_stop: injects [/THINK] mid-thought for instant answer! */
    _Atomic int stop_server;
} q4_server_t;

static q4_server_t g_srv;

/* Dalga 3A: Dynamic CDSP sleep/wake helpers (0.77 ms wake, aggressive DCVS sleep between chat turns!) */
static inline int srv_n5_self_spec_opt_in(void) {
    const char *ns = getenv("N5_NO_SELF_SPEC");
    if (ns && atoi(ns) == 1) return 0;
    const char *s = getenv("N5_SELF_SPEC");
    return (s && atoi(s) == 1) ? 1 : 0;
}

static inline void srv_n5_cdsp_power(n5_model_t *m, int turbo) {
#ifdef N5_HAS_NPU
    if (m && m->npu.enabled) n5_npu_set_power(&m->npu, turbo);
#else
    (void)m; (void)turbo;
#endif
}

static inline const char *srv_q4_profile_str(int p) {
    if (p == 0) return "cool";
    if (p == 2) return "turbo";
    return "balanced";
}

static inline uint32_t srv_q4_pick_decode_pwr(void) {
#ifdef Q4_HAS_HEXAGON_NPU
    if (g_q4_perf_profile == 0 || g_q4_thermal_status >= 4 ||
        g_q4_battery_c >= 43.0f || g_q4_thermal_headroom_pct <= 25) {
        return Q4_PWR_DECODE_ECO;
    }
    if (g_q4_thermal_status >= 2 || g_q4_battery_c >= 40.0f ||
        g_q4_thermal_headroom_pct <= 55) {
        return Q4_PWR_DECODE_COOL;
    }
    return Q4_PWR_DECODE_BALANCED;
#else
    return 0u;
#endif
}

static inline uint32_t srv_q4_pick_prefill_pwr(void) {
#ifdef Q4_HAS_HEXAGON_NPU
    if (g_q4_perf_profile == 0 || g_q4_thermal_status >= 4 ||
        g_q4_battery_c >= 43.5f || g_q4_thermal_headroom_pct <= 20) {
        return Q4_PWR_DECODE_BALANCED;
    }
    return Q4_PWR_PREFILL_TURBO;
#else
    return 1u;
#endif
}

static inline void srv_q4_cdsp_power_mode(q4_model_t *m, uint32_t mode) {
#ifdef Q4_HAS_HEXAGON_NPU
    if (m && m->npu.enabled) (void)npu_set_power_mode(&m->npu, mode);
#else
    (void)m; (void)mode;
#endif
}

static inline void srv_q4_cdsp_power(q4_model_t *m, int turbo) {
#ifdef Q4_HAS_HEXAGON_NPU
    srv_q4_cdsp_power_mode(m, turbo ? Q4_PWR_PREFILL_TURBO : Q4_PWR_IDLE);
#else
    (void)m; (void)turbo;
#endif
}

static void srv_q4_apply_profile_tunables_locked(void) {
    /* Cache-aware router bias is strictly opt-in under Serin (cool) profile only; preserve CLI --router-bias otherwise. */
    g_moe_router_bias = (g_q4_perf_profile == 0)
        ? ((g_srv.base_router_bias > 0.16f) ? g_srv.base_router_bias : 0.16f)
        : g_srv.base_router_bias;
    if (g_q4_perf_profile == 0 || (g_q4_perf_profile == 1 && g_q4_thermal_status >= 2)) {
        g_moe_nucleus_p  = 0.90f;
        g_moe_cold_min_w = 0.035f;
    } else {
        g_moe_nucleus_p  = g_base_moe_nucleus_p;
        g_moe_cold_min_w = g_base_moe_cold_min_w;
    }
    if (g_srv.loaded && !g_srv.is_nemo5 && !g_srv.is_inkling2 &&
        g_srv.model.loop.loaded && g_srv.q4_loop_base_tau1 > 0.0f) {
        float scale = 1.0f;
        if (g_q4_perf_profile == 0 || g_q4_thermal_status >= 3 || g_q4_battery_c >= 42.0f) {
            scale = 1.25f;
        } else if (g_q4_thermal_status >= 2 || g_q4_battery_c >= 40.0f) {
            scale = 1.12f;
        }
        g_srv.model.loop.tau_p1 = g_srv.q4_loop_base_tau1 * scale;
    }
}

/* ---------------- Q4ST v4 Split Mutable State + Append-Only .kvlog ---------------- */
#define Q4ST_MAGIC 0x54533451u /* "Q4ST" */
#define Q4ST_VER   4u
#define Q4KV_MAGIC 0x564B3451u /* "Q4KV" */

typedef struct {
    uint32_t magic;
    uint32_t ver;
    int32_t  pos;
    int32_t  rope_delta;
    int32_t  n_fa_pages;
    int32_t  n_qsa_blocks;
    int64_t  ple_prev1;
    int64_t  ple_prev2;
    int32_t  has_mtp;
    int32_t  mtp_pos;
    int32_t  mtp_has_seed;
    int32_t  mtp_seed_tok;
    float    mtp_seed_margin;
    int32_t  mtp_pages;
    int32_t  mtp_kv_base;
    int32_t  mtp_kv_len;
    uint64_t kvlog_epoch;
    uint64_t kvlog_valid_bytes;
} q4st_hdr_t;

typedef struct {
    uint32_t magic;       /* Q4KV_MAGIC */
    uint32_t ver;         /* Q4ST_VER (4) */
    uint32_t page_tokens; /* Q4_KV_PAGE_TOKENS (32) */
    uint32_t model_fp;    /* 0 = legacy, non-zero = 32-bit FNV-1a model fingerprint */
    uint64_t epoch;       /* matches q4st_hdr_t.kvlog_epoch */
} q4kv_hdr_t;

typedef struct {
    uint32_t kind;  /* 1 = KV page (a=fi, b=page_idx, count=1), 2 = QSA blocks (a=fi, b=blk0, count=n_blks) */
    uint32_t a;
    uint32_t b;
    uint32_t count;
} q4kv_rec_hdr_t;

static void srv_make_kvlog_path(const char *q4st_path, char *out, size_t cap) {
    size_t len = strlen(q4st_path);
    if (len >= 5 && strcmp(q4st_path + len - 5, ".q4st") == 0) {
        snprintf(out, cap, "%.*s.kvlog", (int)(len - 5), q4st_path);
    } else {
        snprintf(out, cap, "%s.kvlog", q4st_path);
    }
}

static void srv_make_prev_state_path(const char *q4st_path, char *out, size_t cap) {
    size_t len = strlen(q4st_path);
    if (len >= 5 && strcmp(q4st_path + len - 5, ".q4st") == 0) {
        snprintf(out, cap, "%.*s.prev.q4st", (int)(len - 5), q4st_path);
    } else {
        snprintf(out, cap, "%s.prev.q4st", q4st_path);
    }
}

static int srv_write_all_fd(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = write(fd, p + done, n - done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int srv_read_all_fd(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = read(fd, p + done, n - done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int srv_is_inkling2_dir(const char *dir) {
    if (!dir || dir[0] != '/') return 0;
    char p1[320], p2[320], p3[320], p4[320];
    snprintf(p1, sizeof(p1), "%s/inkling2_dense_q4.bin", dir);
    snprintf(p2, sizeof(p2), "%s/inkling2_experts.bin", dir);
    snprintf(p3, sizeof(p3), "%s/inkling2_embed_bf16.bin", dir);
    snprintf(p4, sizeof(p4), "%s/inkling2_tok.bin", dir);
    return (access(p1, R_OK) == 0 && access(p2, R_OK) == 0 &&
            access(p3, R_OK) == 0 && access(p4, R_OK) == 0);
}

static int srv_is_nemo5_dir(const char *dir) {
    if (!dir || dir[0] != '/') return 0;
    char p1[320], p2[320], p2b[320], p3[320], p4[320];
    snprintf(p1, sizeof(p1), "%s/nemo5_dense_q4.bin", dir); /* local mandatory: no fallback */
    n5_resolve_asset(dir, "nemo5_experts.bin", p2, sizeof(p2));
    n5_resolve_asset(dir, "nemo5_experts_q233.bin", p2b, sizeof(p2b));
    n5_resolve_asset(dir, "nemo5_embed_bf16.bin", p3, sizeof(p3));
    n5_resolve_asset(dir, "nemo5_tok.bin", p4, sizeof(p4));
    return (access(p1, R_OK) == 0 && (access(p2, R_OK) == 0 || access(p2b, R_OK) == 0) &&
            access(p3, R_OK) == 0 && access(p4, R_OK) == 0);
}

static int srv_validate_model_dir(const char *dir) {
    if (!dir || dir[0] != '/') return 0;
    size_t len = strlen(dir);
    if (len < 2 || len >= 240) return 0;
    if (strstr(dir, "..") != NULL) return 0;
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)dir[i];
        if (c < 0x20 || c == '"' || c == '\\') return 0;
    }
    if (srv_is_inkling2_dir(dir) || srv_is_nemo5_dir(dir)) return 1;
    char tok[320], emb[320], eng[320], exp[320], exp_xd[320], dq4[320], d8[320];
    q4_resolve_file(dir, "qwen4_tok.bin", tok, sizeof(tok));
    q4_resolve_embed_file(dir, emb, sizeof(emb));
    q4_resolve_engram_file(dir, eng, sizeof(eng));
    snprintf(exp, sizeof(exp), "%s/qwen4_experts.bin", dir);
    snprintf(exp_xd, sizeof(exp_xd), "%s/qwen4_experts.q4xd", dir);
    snprintf(dq4, sizeof(dq4), "%s/qwen4_dense_q4.bin", dir);
    snprintf(d8, sizeof(d8), "%s/qwen4_dense.bin", dir);
    return (access(tok, R_OK) == 0 && access(emb, R_OK) == 0 &&
            access(eng, R_OK) == 0 &&
            (access(exp, R_OK) == 0 || access(exp_xd, R_OK) == 0) &&
            (access(dq4, R_OK) == 0 || access(d8, R_OK) == 0));
}

static uint32_t srv_fnv1a_bytes(uint32_t h, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint32_t)p[i];
        h *= 16777619u;
    }
    return h;
}

static uint32_t srv_hash_file_head(uint32_t h, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return h;
    struct stat st;
    uint64_t sz = 0;
    if (fstat(fd, &st) == 0) {
        sz = (st.st_size > 0) ? (uint64_t)st.st_size : 0ULL;
        h = srv_fnv1a_bytes(h, &sz, sizeof(sz));
    }
    uint8_t buf[65536];
    ssize_t r = read(fd, buf, sizeof(buf));
    if (r > 0) h = srv_fnv1a_bytes(h, buf, (size_t)r);
    if (sz > sizeof(buf)) {
        uint64_t offs[2] = { sz / 2ULL, (sz / 4ULL) * 3ULL };
        for (int i = 0; i < 2; i++) {
            if (offs[i] > 0 && offs[i] < sz) {
                ssize_t r2 = pread(fd, buf, sizeof(buf), (off_t)offs[i]);
                if (r2 > 0) h = srv_fnv1a_bytes(h, buf, (size_t)r2);
            }
        }
    }
    close(fd);
    return h;
}

/* Canonical model fingerprint independent of active 4-bit/8-bit dense precision so
 * toggling 4-bit <-> 8-bit on the same weights preserves KV/DeltaNet continuity. */
static uint32_t srv_compute_model_fp(const char *dir) {
    uint32_t h = 2166136261u;
    if (dir && dir[0]) {
        if (srv_is_nemo5_dir(dir)) {
            char d[384], e[384];
            snprintf(d, sizeof(d), "%s/nemo5_dense_q4.bin", dir);
            n5_resolve_asset(dir, "nemo5_experts_q233.bin", e, sizeof(e));
            if (access(e, R_OK) != 0) n5_resolve_asset(dir, "nemo5_experts.bin", e, sizeof(e));
            h = srv_hash_file_head(h, d);
            h = srv_hash_file_head(h, e);
            return h ? h : 1u;
        }
        if (srv_is_inkling2_dir(dir)) {
            char d[384], e[384];
            snprintf(d, sizeof(d), "%s/inkling2_dense_q4.bin", dir);
            snprintf(e, sizeof(e), "%s/inkling2_experts.bin", dir);
            h = srv_hash_file_head(h, d);
            h = srv_hash_file_head(h, e);
            return h ? h : 1u;
        }
        char dq4[384], d8[384], exp[384];
        snprintf(dq4, sizeof(dq4), "%s/qwen4_dense_q4.bin", dir);
        snprintf(d8, sizeof(d8), "%s/qwen4_dense.bin", dir);
        if (access(dq4, R_OK) == 0) h = srv_hash_file_head(h, dq4);
        else if (access(d8, R_OK) == 0) h = srv_hash_file_head(h, d8);
        snprintf(exp, sizeof(exp), "%s/qwen4_experts.bin", dir);
        if (access(exp, R_OK) == 0) {
            h = srv_hash_file_head(h, exp);
        } else {
            snprintf(exp, sizeof(exp), "%s/qwen4_experts.q4xd", dir);
            h = srv_hash_file_head(h, exp);
        }
        if (h == 2166136261u) h = srv_fnv1a_bytes(h, dir, strlen(dir));
    }
    return h ? h : 1u;
}

/* Legacy pre-multi-model checkpoints carry model_fp == 0; allow them only when
 * the active directory is the shared base model dir (or single-model mode). */
static int srv_kv_fp_compatible(uint32_t kh_fp) {
    if (kh_fp == 0u) {
        return (g_shared_model_dir[0] == 0 || strcmp(g_srv.dir, g_shared_model_dir) == 0);
    }
    return (g_srv.model_fp == 0u || kh_fp == g_srv.model_fp);
}

static void srv_pick_available_dense_locked(void) {
    char dp[384], dq4[384], d8[384];
    snprintf(dp, sizeof(dp), "%s/%s", g_srv.dir, g_srv.dense_name);
    if (access(dp, R_OK) == 0) return;
    snprintf(dq4, sizeof(dq4), "%s/qwen4_dense_q4.bin", g_srv.dir);
    snprintf(d8, sizeof(d8), "%s/qwen4_dense.bin", g_srv.dir);
    if (access(dq4, R_OK) == 0) {
        snprintf(g_srv.dense_name, sizeof(g_srv.dense_name), "qwen4_dense_q4.bin");
        g_srv.cache_mb = g_srv.standalone_npu ? 2048 : 2304;
    } else if (access(d8, R_OK) == 0) {
        snprintf(g_srv.dense_name, sizeof(g_srv.dense_name), "qwen4_dense.bin");
        g_srv.cache_mb = 1280;
    }
}

static int srv_make_state_path(const char *id, char *out, size_t cap) {
    if (!g_srv.state_dir[0] || !id || !id[0]) return -1;
    char clean[64];
    size_t o = 0;
    for (size_t i = 0; id[i] && o + 1 < sizeof(clean); i++) {
        char c = id[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            clean[o++] = c;
        }
    }
    clean[o] = 0;
    if (o == 0) return -1;
    snprintf(out, cap, "%s/%s.q4st", g_srv.state_dir, clean);
    return 0;
}

static int srv_make_n5_state_path(const char *id, char *out, size_t cap) {
    char q4p[512];
    if (srv_make_state_path(id, q4p, sizeof(q4p)) != 0) return -1;
    size_t len = strlen(q4p);
    if (len < 5 || strcmp(q4p + len - 5, ".q4st") != 0 || len + 1 > cap) return -1;
    memcpy(out, q4p, len - 5);
    memcpy(out + len - 5, ".n5pc", 6);
    return 0;
}

static void srv_make_n5_prev_state_path(const char *n5_path, char *out, size_t cap) {
    size_t len = strlen(n5_path);
    if (len > 5 && strcmp(n5_path + len - 5, ".n5pc") == 0 && len + 6 < cap) {
        memcpy(out, n5_path, len - 5);
        strcpy(out + len - 5, ".prev.n5pc");
    } else {
        snprintf(out, cap, "%s.prev", n5_path);
    }
}

static void srv_n5_hot_path(char *out, size_t cap) {
    if (g_srv.n5_hot_ws[0]) {
        snprintf(out, cap, "%s/hot_%08x_%s.m5hot", g_srv.state_dir, g_srv.model_fp, g_srv.n5_hot_ws);
    } else {
        snprintf(out, cap, "%s/hot_%08x.m5hot", g_srv.state_dir, g_srv.model_fp);
    }
}

static void srv_n5_sam_ring_path(char *out, size_t cap) {
    snprintf(out, cap, "%s/sam_ring_%08x.bin", g_srv.state_dir, g_srv.model_fp);
}

static void srv_make_n5_kv_path(const char *n5_path, char *out, size_t cap) {
    snprintf(out, cap, "%s.kv", n5_path);
}

static int srv_make_n5_cart_path(const char *id, char *out, size_t cap) {
    if (!g_srv.state_dir[0] || !id || !id[0]) return -1;
    char clean[64];
    size_t o = 0;
    for (size_t i = 0; id[i] && o + 1 < sizeof(clean); i++) {
        char c = id[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (c >= '0' && c <= '9') || c == '_' || c == '-') {
            clean[o++] = c;
        }
    }
    clean[o] = 0;
    if (o == 0) return -1;
    snprintf(out, cap, "%s/cart_%s.n5cart", g_srv.state_dir, clean);
    return 0;
}

static uint64_t srv_fnv1a64_bytes(const void *data, size_t len, uint64_t seed) {
    uint64_t h = seed ? seed : 14695981039346656037ULL;
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static void srv_n5_vis_cache_clear_locked(void) {
    for (int i = 0; i < 4; i++) {
        free(g_srv.n5_vis_cache[i].embs);
        memset(&g_srv.n5_vis_cache[i], 0, sizeof(g_srv.n5_vis_cache[i]));
    }
}

static int srv_n5_vis_encode_cached(n5_model_t *m, const char *vpath,
                                    const uint8_t *rgb, int w, int h,
                                    const _Atomic int *abort_ptr,
                                    float **out_embs, int *out_hm, int *out_wm, int *out_hit) {
    if (out_hit) *out_hit = 0;
    if (!m || !vpath || !rgb || w < 28 || h < 28) return -1;
    size_t nb = (size_t)w * (size_t)h * 3u;
    uint32_t dims[2] = { (uint32_t)w, (uint32_t)h };
    uint64_t kh = srv_fnv1a64_bytes(dims, sizeof(dims), 14695981039346656037ULL);
    kh = srv_fnv1a64_bytes(rgb, nb, kh);
    if (kh == 0ULL) kh = 1ULL;

    pthread_mutex_lock(&g_srv.mu);
    for (int i = 0; i < 4; i++) {
        n5_vis_cache_ent_t *e = &g_srv.n5_vis_cache[i];
        if (e->embs && e->hash == kh && e->w == w && e->h == h) {
            size_t cnt = (size_t)e->hm * (size_t)e->wm * N5_DIM;
            float *cp = (float *)malloc(cnt * sizeof(float));
            if (cp) {
                memcpy(cp, e->embs, cnt * sizeof(float));
                e->stamp = ++g_srv.n5_vis_stamp;
                *out_embs = cp;
                *out_hm = e->hm;
                *out_wm = e->wm;
                if (out_hit) *out_hit = 1;
                pthread_mutex_unlock(&g_srv.mu);
                return 0;
            }
        }
    }
    pthread_mutex_unlock(&g_srv.mu);

    float *embs = NULL;
    int hm = 0, wm = 0;
    int rc = n5_vision_encode_model_ex(m, vpath, rgb, w, h, abort_ptr, &embs, &hm, &wm);
    if (rc != 0 || !embs || hm <= 0 || wm <= 0) {
        free(embs);
        return -2;
    }

    size_t cnt = (size_t)hm * (size_t)wm * N5_DIM;
    float *cache_cp = (float *)malloc(cnt * sizeof(float));
    if (cache_cp) {
        memcpy(cache_cp, embs, cnt * sizeof(float));
        pthread_mutex_lock(&g_srv.mu);
        int victim = 0;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < 4; i++) {
            if (!g_srv.n5_vis_cache[i].embs) { victim = i; break; }
            if (g_srv.n5_vis_cache[i].stamp < oldest) { oldest = g_srv.n5_vis_cache[i].stamp; victim = i; }
        }
        free(g_srv.n5_vis_cache[victim].embs);
        g_srv.n5_vis_cache[victim].hash  = kh;
        g_srv.n5_vis_cache[victim].w     = w;
        g_srv.n5_vis_cache[victim].h     = h;
        g_srv.n5_vis_cache[victim].hm    = hm;
        g_srv.n5_vis_cache[victim].wm    = wm;
        g_srv.n5_vis_cache[victim].embs  = cache_cp;
        g_srv.n5_vis_cache[victim].stamp = ++g_srv.n5_vis_stamp;
        pthread_mutex_unlock(&g_srv.mu);
    }

    *out_embs = embs;
    *out_hm = hm;
    *out_wm = wm;
    return 0;
}

/* Dalga 2B: Structural JSON FSM Guard for Tekken v15 [ARGS] tool-call generation (<10 us/tok!) */
typedef struct {
    int started;
    int depth;
    int in_str;
    int esc;
    int closed;
} n5_json_fsm_t;

static inline int n5_json_fsm_step(n5_json_fsm_t *st, const char *s, size_t len) {
    for (size_t i = 0; i < len; i++) {
        unsigned char c = (unsigned char)s[i];
        if (st->in_str) {
            if (c < 0x20u) return -1; /* raw control chars illegal even after backslash per RFC 8259 */
            if (st->esc) {
                if (c != '"' && c != '\\' && c != '/' && c != 'b' && c != 'f' && c != 'n' && c != 'r' && c != 't' && c != 'u') {
                    return -1;
                }
                st->esc = 0;
            } else if (c == '\\') { st->esc = 1; }
            else if (c == '"') { st->in_str = 0; }
        } else {
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
            if (!st->started) {
                if (c != '{') return -1;
                st->started = 1;
                st->depth = 1;
            } else if (st->closed) {
                return -1; /* no trailing non-whitespace allowed after root '}' */
            } else {
                if (c == '"') st->in_str = 1;
                else if (c == '{') st->depth++;
                else if (c == '}') {
                    st->depth--;
                    if (st->depth < 0) return -1;
                    if (st->depth == 0) st->closed = 1;
                }
            }
        }
    }
    return 0;
}

static inline int n5_json_fsm_allows(const n5_model_t *m, const n5_json_fsm_t *fsm, int32_t tok) {
    if (tok < 0 || tok >= m->tok.max_id) return 0;
    if (tok < N5_TOK_N_SPECIAL) {
        if (!fsm->closed) return 0; /* forbid EOS/TCALL/ARGS/THINK while JSON object is open */
        return (tok == N5_TOK_EOS || tok == N5_TOK_TCALL || tok == N5_TOK_CALL_ID);
    }
    if (m->tok.len[tok] <= 0) return 0;
    n5_json_fsm_t tmp = *fsm;
    const char *p = (const char *)(m->tok.blob + m->tok.off[tok]);
    return (n5_json_fsm_step(&tmp, p, (size_t)m->tok.len[tok]) == 0) ? 1 : 0;
}

static int32_t n5_sample_json_guarded(n5_model_t *m, const float *logits, float temp, float min_p,
                                      const n5_json_fsm_t *fsm) {
    int32_t best_raw = 0;
    float max_l = logits[0];
    for (int i = 1; i < N5_VOCAB; i++) {
        if (logits[i] > max_l) { max_l = logits[i]; best_raw = i; }
    }
    if (temp <= 1e-4f) {
        if (n5_json_fsm_allows(m, fsm, best_raw)) return best_raw;
        int32_t best_ok = N5_TOK_EOS;
        float best_v = -1e30f;
        for (int i = 0; i < N5_VOCAB; i++) {
            if (logits[i] > best_v && n5_json_fsm_allows(m, fsm, i)) {
                best_v = logits[i]; best_ok = i;
            }
        }
        return best_ok;
    }
    float inv_t = 1.0f / temp;
    float thr = (min_p > 0.0f) ? (max_l + temp * logf(min_p)) : (max_l - 8.0f);
    int32_t *ids = m->sc->samp_ids;
    float *probs = m->sc->samp_probs;
    int cnt = 0;
    double sum = 0.0;
    int32_t best_ok = -1;
    float best_ok_l = -1e30f;
    for (int i = 0; i < N5_VOCAB; i++) {
        float l = logits[i];
        if (l >= thr && n5_json_fsm_allows(m, fsm, i)) {
            if (l > best_ok_l) { best_ok_l = l; best_ok = i; }
            float p = expf((l - max_l) * inv_t);
            ids[cnt] = i; probs[cnt] = p; sum += p; cnt++;
        }
    }
    if (cnt == 0) {
        for (int i = 0; i < N5_VOCAB; i++) {
            if (logits[i] > best_ok_l && n5_json_fsm_allows(m, fsm, i)) {
                best_ok_l = logits[i]; best_ok = i;
            }
        }
        return (best_ok >= 0) ? best_ok : N5_TOK_EOS;
    }
    if (cnt == 1 || sum <= 0.0) return best_ok;
    float r = n5_randf(&m->rng) * (float)sum;
    float acc = 0.0f;
    for (int i = 0; i < cnt; i++) {
        acc += probs[i];
        if (acc >= r) return ids[i];
    }
    return ids[cnt - 1];
}

static void srv_n5_sanitize_slug(const char *in, char *out, size_t cap) {
    size_t o = 0;
    if (in) {
        for (size_t i = 0; in[i] && o + 1 < cap; i++) {
            char c = in[i];
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '_' || c == '-') {
                out[o++] = c;
            }
        }
    }
    out[o] = 0;
}

static uint32_t srv_n5_effort_to_code(const char *eff) {
    if (!eff || !eff[0]) return 0u;
    if (strcmp(eff, "none") == 0) return 1u;
    if (strcmp(eff, "low")  == 0) return 2u;
    if (strcmp(eff, "high") == 0) return 3u;
    if (strcmp(eff, "max")  == 0) return 4u;
    return 0u;
}

static const char *srv_n5_code_to_effort(uint32_t code) {
    if (code == 1u) return "none";
    if (code == 2u) return "low";
    if (code == 3u) return "high";
    if (code == 4u) return "max";
    return "__legacy__";
}

static int srv_n5_load_state_with_sam(n5_model_t *m, n5_sam_t *sam, const char *path) {
    m->state_model_fp = g_srv.model_fp;
    int32_t *sam_buf = (int32_t *)malloc(32768u * sizeof(int32_t));
    int sam_len = 0;
    int rc = n5_state_load_ex(m, path, sam_buf, sam_buf ? 32768 : 0, &sam_len);
    if (rc == 0) {
        if (sam && sam->enabled) {
            n5_sam_reset_session(sam);
            for (int i = 0; i < sam_len; i++) n5_sam_feed(sam, sam_buf[i]);
        }
        snprintf(g_srv.n5_active_effort, sizeof(g_srv.n5_active_effort), "%s",
                 srv_n5_code_to_effort(m->state_effort_code));
    }
    free(sam_buf);
    return rc;
}

static int srv_n5_save_state_with_sam(n5_model_t *m, const n5_sam_t *sam, const char *path) {
    m->state_effort_code = srv_n5_effort_to_code(g_srv.n5_active_effort);
    m->state_model_fp    = g_srv.model_fp;
    const int32_t *sh = (sam && sam->enabled && sam->hist_len > 0) ? sam->hist : NULL;
    int slen = (sam && sam->enabled) ? sam->hist_len : 0;
    if (slen > 32768) { sh += (slen - 32768); slen = 32768; }
    return n5_state_save_ex(m, path, sh, slen);
}

static void srv_unlink_all_session_states(const char *id) {
    if (!id || !id[0]) return;
    char sp[512], kvp[540], psp[540], n5p[512], n5prev[540], n5kv[560], n5pkv[560];
    if (srv_make_state_path(id, sp, sizeof(sp)) == 0) {
        srv_make_kvlog_path(sp, kvp, sizeof(kvp));
        srv_make_prev_state_path(sp, psp, sizeof(psp));
        unlink(sp); unlink(kvp); unlink(psp);
    }
    if (srv_make_n5_state_path(id, n5p, sizeof(n5p)) == 0) {
        srv_make_n5_prev_state_path(n5p, n5prev, sizeof(n5prev));
        srv_make_n5_kv_path(n5p, n5kv, sizeof(n5kv));
        srv_make_n5_kv_path(n5prev, n5pkv, sizeof(n5pkv));
        unlink(n5p); unlink(n5prev); unlink(n5kv); unlink(n5pkv);
    }
}

static int srv_is_valid_n5_effort(const char *e) {
    return e && (strcmp(e, "low") == 0 || strcmp(e, "high") == 0 ||
                 strcmp(e, "max") == 0 || strcmp(e, "none") == 0);
}

static int srv_kvlog_write_range(int kfd, const q4_state_t *st, int p_start, int n_fa_pages,
                                 int b_start, int n_qsa_blocks, size_t *written_out) {
    size_t w = 0;
    kv_page_t *pg_scr = (st->kvswap_n_evicted > 0) ? (kv_page_t *)malloc(sizeof(kv_page_t)) : NULL;
    for (int f = 0; f < Q4_FA_NUM; f++) {
        for (int p = p_start; p < n_fa_pages; p++) {
            const kv_page_t *page = q4_kv_get_page(st, f, p, pg_scr);
            if (!page) continue;
            q4kv_rec_hdr_t rh = { 1u, (uint32_t)f, (uint32_t)p, 1u };
            if (srv_write_all_fd(kfd, &rh, sizeof(rh)) != 0) { free(pg_scr); return -1; }
            if (srv_write_all_fd(kfd, page, sizeof(kv_page_t)) != 0) { free(pg_scr); return -1; }
            w += sizeof(rh) + sizeof(kv_page_t);
        }
    }
    free(pg_scr);
    if (b_start < n_qsa_blocks && st->qsa_bk_cap >= n_qsa_blocks) {
        int cnt = n_qsa_blocks - b_start;
        for (int f = 0; f < Q4_FA_NUM; f++) {
            if (!st->qsa_bk_q[f] || !st->qsa_bk_s[f]) continue;
            q4kv_rec_hdr_t rh = { 2u, (uint32_t)f, (uint32_t)b_start, (uint32_t)cnt };
            size_t qb = (size_t)cnt * Q4_QSA_HD;
            size_t sb = (size_t)cnt * sizeof(float);
            if (srv_write_all_fd(kfd, &rh, sizeof(rh)) != 0) return -1;
            if (srv_write_all_fd(kfd, st->qsa_bk_q[f] + (size_t)b_start * Q4_QSA_HD, qb) != 0) return -1;
            if (srv_write_all_fd(kfd, st->qsa_bk_s[f] + (size_t)b_start, sb) != 0) return -1;
            w += sizeof(rh) + qb + sb;
        }
    }
    *written_out = w;
    return 0;
}

static int srv_state_save_file_ex(q4_model_t *m, const q4_mtp_t *mtp, const char *path,
                                  const char *rotate_prev_path, size_t *bytes_out) {
    q4_state_t *st = &m->state;
    (void)q4_gdn_sync_to_host(m);
    if (st->kvlog_epoch == 0) st->kvlog_epoch = q4_new_kvlog_epoch();

    int n_fa_pages   = (st->pos + Q4_KV_PAGE_TOKENS - 1) / Q4_KV_PAGE_TOKENS;
    if (n_fa_pages > Q4_KV_MAX_PAGES) n_fa_pages = Q4_KV_MAX_PAGES;
    int n_qsa_blocks = st->pos / Q4_QSA_BLOCK;
    int has_mtp = (mtp && mtp->enabled && !mtp->sam_only && mtp->pos == st->pos && mtp->kv_len > 0);
    int mtp_pages = has_mtp ? ((mtp->kv_len + Q4_MTP_PAGE_TOKENS - 1) / Q4_MTP_PAGE_TOKENS) : 0;
    if (mtp_pages > Q4_MTP_MAX_PAGES) mtp_pages = Q4_MTP_MAX_PAGES;

    /* 1. Append-only .kvlog: write ONLY newly modified/added KV pages & QSA blocks when epoch+path match! */
    char kvpath[540];
    srv_make_kvlog_path(path, kvpath, sizeof(kvpath));
    size_t kv_written = 0;
    uint64_t kv_valid_bytes = 0;

    int appended = 0;
    if (strcmp(st->kvlog_path, kvpath) == 0 && st->kvlog_synced_pos >= 0 &&
        st->kvlog_synced_pos <= st->pos && st->kvlog_file_off >= sizeof(q4kv_hdr_t)) {
        int kfd = open(kvpath, O_RDWR);
        if (kfd >= 0) {
            q4kv_hdr_t kh;
            struct stat kst;
            if (fstat(kfd, &kst) == 0 && (uint64_t)kst.st_size >= st->kvlog_file_off &&
                srv_read_all_fd(kfd, &kh, sizeof(kh)) == 0 &&
                kh.magic == Q4KV_MAGIC && kh.ver == Q4ST_VER &&
                kh.page_tokens == Q4_KV_PAGE_TOKENS && kh.epoch == st->kvlog_epoch &&
                (kh.model_fp == 0u || g_srv.model_fp == 0u || kh.model_fp == g_srv.model_fp)) {
                if (st->pos == st->kvlog_synced_pos) {
                    kv_valid_bytes = st->kvlog_file_off;
                    kv_written = 0;
                    appended = 1;
                } else if (ftruncate(kfd, (off_t)st->kvlog_file_off) == 0 &&
                           lseek(kfd, (off_t)st->kvlog_file_off, SEEK_SET) == (off_t)st->kvlog_file_off) {
                    int p_start = st->kvlog_synced_pos / Q4_KV_PAGE_TOKENS;
                    int b_start = st->kvlog_synced_pos / Q4_QSA_BLOCK;
                    if (srv_kvlog_write_range(kfd, st, p_start, n_fa_pages, b_start, n_qsa_blocks, &kv_written) == 0) {
                        kv_valid_bytes = st->kvlog_file_off + (uint64_t)kv_written;
                        appended = 1;
                    }
                }
            }
            close(kfd);
        }
    }

    if (!appended) {
        char ktmp[560];
        snprintf(ktmp, sizeof(ktmp), "%s.tmp", kvpath);
        int kfd = open(ktmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (kfd < 0) return -1;
        q4kv_hdr_t kh = { Q4KV_MAGIC, Q4ST_VER, Q4_KV_PAGE_TOKENS, g_srv.model_fp, st->kvlog_epoch };
        size_t body_w = 0;
        int kerr = srv_write_all_fd(kfd, &kh, sizeof(kh));
        if (!kerr) kerr = srv_kvlog_write_range(kfd, st, 0, n_fa_pages, 0, n_qsa_blocks, &body_w);
        close(kfd);
        if (kerr != 0) { unlink(ktmp); return -2; }
        if (rename(ktmp, kvpath) != 0) { unlink(ktmp); return -3; }
        kv_written = sizeof(kh) + body_w;
        kv_valid_bytes = (uint64_t)kv_written;
    }

    /* 2. Atomic ~35 MiB mutable checkpoint .q4st (DeltaNet S + convs + QSA pending + MTP ring + kvlog pointer) */
    char tmp[540];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return -1;

    q4st_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = Q4ST_MAGIC;
    hdr.ver               = Q4ST_VER;
    hdr.pos               = st->pos;
    hdr.rope_delta        = st->rope_delta;
    hdr.n_fa_pages        = n_fa_pages;
    hdr.n_qsa_blocks      = n_qsa_blocks;
    hdr.ple_prev1         = st->ple_prev1;
    hdr.ple_prev2         = st->ple_prev2;
    hdr.has_mtp           = has_mtp;
    hdr.kvlog_epoch       = st->kvlog_epoch;
    hdr.kvlog_valid_bytes = kv_valid_bytes;
    if (has_mtp) {
        hdr.mtp_pos         = mtp->pos;
        hdr.mtp_has_seed    = mtp->has_seed;
        hdr.mtp_seed_tok    = mtp->seed_tok;
        hdr.mtp_seed_margin = mtp->seed_margin;
        hdr.mtp_pages       = mtp_pages;
        hdr.mtp_kv_base     = mtp->kv_base;
        hdr.mtp_kv_len      = mtp->kv_len;
    }

    size_t total = 0;
    int err = 0;
    if (!err) { err = srv_write_all_fd(fd, &hdr, sizeof(hdr)); total += sizeof(hdr); }
    if (!err) { size_t nb = 9 * Q4_CD * sizeof(float); err = srv_write_all_fd(fd, st->ple_conv_state, nb); total += nb; }
    for (int l = 0; l < Q4_LAYERS && !err; l++) {
        if (!m->layers[l].is_full_attn) {
            size_t nc = 3 * Q4_LA_QKV_DIM * sizeof(float);
            size_t ns = (size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK * sizeof(q4_state_f16_t);
            err = srv_write_all_fd(fd, st->la_conv[l], nc); total += nc;
            if (!err) { err = srv_write_all_fd(fd, st->la_S[l], ns); total += ns; }
        }
    }
    if (!err) { err = srv_write_all_fd(fd, st->qsa_pending_k, sizeof(st->qsa_pending_k)); total += sizeof(st->qsa_pending_k); }
    if (!err) { err = srv_write_all_fd(fd, st->qsa_blk_pos3d, sizeof(st->qsa_blk_pos3d)); total += sizeof(st->qsa_blk_pos3d); }
    if (has_mtp && !err) {
        err = srv_write_all_fd(fd, mtp->seed_H, sizeof(mtp->seed_H)); total += sizeof(mtp->seed_H);
        for (int p = 0; p < mtp_pages && !err; p++) {
            uint8_t present = (mtp->kv_pages[p] != NULL) ? 1 : 0;
            err = srv_write_all_fd(fd, &present, 1); total += 1;
            if (!err && present) {
                err = srv_write_all_fd(fd, mtp->kv_pages[p], sizeof(mtp_kv_page_t));
                total += sizeof(mtp_kv_page_t);
            }
        }
    }
    close(fd);
    if (err != 0) { unlink(tmp); return -2; }
    if (rotate_prev_path && rotate_prev_path[0]) {
        unlink(rotate_prev_path);
        if (access(path, R_OK) == 0) {
            (void)rename(path, rotate_prev_path);
        }
    }
    if (rename(tmp, path) != 0) { unlink(tmp); return -3; }

    st->kvlog_synced_pos = st->pos;
    st->kvlog_file_off   = kv_valid_bytes;
    snprintf(st->kvlog_path, sizeof(st->kvlog_path), "%s", kvpath);
    if (bytes_out) *bytes_out = total + kv_written;
    return 0;
}

static int srv_state_save_file(q4_model_t *m, const q4_mtp_t *mtp, const char *path, size_t *bytes_out) {
    return srv_state_save_file_ex(m, mtp, path, NULL, bytes_out);
}

static void q4_state_reset(q4_state_t *st, const layer_weights_t *layers);

static int srv_state_load_file(q4_model_t *m, q4_mtp_t *mtp, const char *path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    q4st_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    if (srv_read_all_fd(fd, &hdr, sizeof(hdr)) != 0 ||
        hdr.magic != Q4ST_MAGIC || hdr.ver != Q4ST_VER) {
        close(fd);
        return -2;
    }
    int max_blks = (Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES) / Q4_QSA_BLOCK;
    if (hdr.pos < 0 || hdr.pos > m->state.max_seq ||
        hdr.n_fa_pages < 0 || hdr.n_fa_pages > Q4_KV_MAX_PAGES ||
        hdr.n_qsa_blocks < 0 || hdr.n_qsa_blocks > max_blks ||
        hdr.mtp_pages < 0 || hdr.mtp_pages > Q4_MTP_MAX_PAGES ||
        hdr.kvlog_valid_bytes < sizeof(q4kv_hdr_t)) {
        close(fd);
        return -2;
    }

    char kvpath[540];
    srv_make_kvlog_path(path, kvpath, sizeof(kvpath));
    int kfd = open(kvpath, O_RDONLY);
    if (kfd < 0) { close(fd); return -2; }
    q4kv_hdr_t kh;
    if (srv_read_all_fd(kfd, &kh, sizeof(kh)) != 0 ||
        kh.magic != Q4KV_MAGIC || kh.ver != Q4ST_VER ||
        kh.page_tokens != Q4_KV_PAGE_TOKENS || kh.epoch != hdr.kvlog_epoch) {
        close(kfd); close(fd);
        return -2;
    }
    if (!srv_kv_fp_compatible(kh.model_fp)) {
        close(kfd); close(fd);
        HEXA_LOG("[HEXA-SRV] Skipping checkpoint %s (model_fp 0x%08x != active 0x%08x, dir=%s)",
                 path, kh.model_fp, g_srv.model_fp, g_srv.dir);
        return -3;
    }

    q4_state_t *st = &m->state;
    q4_state_reset(st, m->layers);
    if (mtp && mtp->enabled) q4_mtp_reset(mtp);

    st->pos = hdr.pos;
    st->rope_delta = hdr.rope_delta;
    st->ple_prev1 = hdr.ple_prev1;
    st->ple_prev2 = hdr.ple_prev2;

    int err = 0;
    if (!err) err = srv_read_all_fd(fd, st->ple_conv_state, 9 * Q4_CD * sizeof(float));
    for (int l = 0; l < Q4_LAYERS && !err; l++) {
        if (!m->layers[l].is_full_attn) {
            err = srv_read_all_fd(fd, st->la_conv[l], 3 * Q4_LA_QKV_DIM * sizeof(float));
            if (!err) err = srv_read_all_fd(fd, st->la_S[l], (size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK * sizeof(q4_state_f16_t));
        }
    }
    if (!err) err = srv_read_all_fd(fd, st->qsa_pending_k, sizeof(st->qsa_pending_k));
    if (!err) err = srv_read_all_fd(fd, st->qsa_blk_pos3d, sizeof(st->qsa_blk_pos3d));
    if (hdr.has_mtp && mtp && mtp->enabled && !mtp->sam_only && !err && hdr.mtp_pages <= Q4_MTP_MAX_PAGES &&
        hdr.mtp_kv_len >= 0 && hdr.mtp_kv_len <= Q4_MTP_RING_CAP) {
        err = srv_read_all_fd(fd, mtp->seed_H, sizeof(mtp->seed_H));
        for (int p = 0; p < hdr.mtp_pages && !err; p++) {
            uint8_t present = 0;
            err = srv_read_all_fd(fd, &present, 1);
            if (!err && present) {
                if (!mtp->kv_pages[p]) mtp->kv_pages[p] = (mtp_kv_page_t *)calloc(1, sizeof(mtp_kv_page_t));
                err = srv_read_all_fd(fd, mtp->kv_pages[p], sizeof(mtp_kv_page_t));
            }
        }
        if (!err) {
            mtp->pos         = hdr.mtp_pos;
            mtp->kv_base     = hdr.mtp_kv_base;
            mtp->kv_len      = hdr.mtp_kv_len;
            mtp->has_seed    = hdr.mtp_has_seed;
            mtp->seed_tok    = hdr.mtp_seed_tok;
            mtp->seed_margin = hdr.mtp_seed_margin;
            mtp->sam_pending = 0;
            if (mtp->sam.enabled) q4_sam_reset_state(&mtp->sam);
        }
    }
    close(fd);

    /* Replay committed .kvlog records up to hdr.kvlog_valid_bytes (last write wins for updated partial pages!) */
    if (!err && hdr.n_qsa_blocks > 0) q4_qsa_ensure_cap(st, hdr.n_qsa_blocks);
    uint64_t koff = sizeof(q4kv_hdr_t);
    while (!err && koff < hdr.kvlog_valid_bytes) {
        if (koff + sizeof(q4kv_rec_hdr_t) > hdr.kvlog_valid_bytes) { err = -1; break; }
        q4kv_rec_hdr_t rh;
        if (srv_read_all_fd(kfd, &rh, sizeof(rh)) != 0) { err = -1; break; }
        koff += sizeof(rh);
        if (rh.kind == 1u) {
            if (rh.a >= Q4_FA_NUM || rh.b >= (uint32_t)hdr.n_fa_pages ||
                koff + sizeof(kv_page_t) > hdr.kvlog_valid_bytes) { err = -1; break; }
            kv_page_t *pg = q4_kv_ensure_page(st, (int)rh.a, (int)rh.b);
            if (srv_read_all_fd(kfd, pg, sizeof(kv_page_t)) != 0) { err = -1; break; }
            koff += sizeof(kv_page_t);
        } else if (rh.kind == 2u) {
            size_t qb = (size_t)rh.count * Q4_QSA_HD;
            size_t sb = (size_t)rh.count * sizeof(float);
            if (rh.a >= Q4_FA_NUM || rh.b > (uint32_t)hdr.n_qsa_blocks ||
                rh.count > (uint32_t)hdr.n_qsa_blocks - rh.b ||
                koff + qb + sb > hdr.kvlog_valid_bytes) { err = -1; break; }
            if (srv_read_all_fd(kfd, st->qsa_bk_q[rh.a] + (size_t)rh.b * Q4_QSA_HD, qb) != 0) { err = -1; break; }
            if (srv_read_all_fd(kfd, st->qsa_bk_s[rh.a] + (size_t)rh.b, sb) != 0) { err = -1; break; }
            koff += qb + sb;
        } else {
            err = -1;
            break;
        }
    }
    close(kfd);

    if (err != 0) {
        q4_state_reset(st, m->layers);
        q4_gdn_mark_host_dirty(m);
        if (mtp && mtp->enabled) q4_mtp_reset(mtp);
        return -3;
    }
    if (hdr.n_qsa_blocks >= Q4_QSA_SB_SIZE) {
        q4_qsa_rebuild_superblocks(st, hdr.n_qsa_blocks);
    }
    st->kvlog_epoch      = hdr.kvlog_epoch;
    st->kvlog_synced_pos = hdr.pos;
    st->kvlog_file_off   = hdr.kvlog_valid_bytes;
    snprintf(st->kvlog_path, sizeof(st->kvlog_path), "%s", kvpath);
    q4_gdn_mark_host_dirty(m);
    return 0;
}

static void q4_state_reset(q4_state_t *st, const layer_weights_t *layers) {
    st->ple_prev1 = Q4_TOK_EOS;
    st->ple_prev2 = Q4_TOK_EOS;
    st->pos = 0;
    st->rope_delta = 0;
    if (st->ple_conv_state) memset(st->ple_conv_state, 0, 9 * Q4_CD * sizeof(float));
    for (int l = 0; l < Q4_LAYERS; l++) {
        if (!layers[l].is_full_attn) {
            if (st->la_conv[l]) memset(st->la_conv[l], 0, 3 * Q4_LA_QKV_DIM * sizeof(float));
            if (st->la_S[l])    memset(st->la_S[l], 0, (size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK * sizeof(q4_state_f16_t));
        }
    }
    q4_state_free_pages(st);
    memset(st->qsa_pending_k, 0, sizeof(st->qsa_pending_k));
    memset(st->qsa_blk_pos3d, 0, sizeof(st->qsa_blk_pos3d));
    st->kvlog_epoch = q4_new_kvlog_epoch();
    st->kvlog_synced_pos = 0;
    st->kvlog_file_off = 0;
    st->kvlog_path[0] = 0;
}

static void q4_model_free(q4_model_t *m) {
    io_pool_destroy();
#ifdef Q4_HAS_HEXAGON_NPU
    npu_shutdown(&m->npu);
#endif
    cpu_pool_destroy(&m->pool);

    /* Free state */
    free(m->state.ple_conv_state);
    for (int l = 0; l < Q4_LAYERS; l++) {
        free(m->state.la_conv[l]);
        free(m->state.la_S[l]);
    }
    q4_state_free_pages(&m->state);

    /* Free expert cache */
    q4_xd_close(&m->experts.xd);
    if (m->experts.fd_direct >= 0) close(m->experts.fd_direct);
    if (m->experts.fd_normal >= 0) close(m->experts.fd_normal);
    expert_cache_shrink_tier2(&m->experts, 0);
    free(m->experts.cpu_pool);
    free(m->experts.slots);
    free(m->experts.slot_key);
    free(m->experts.slot_lru);
    free(m->experts.slot_dirty);
    free(m->experts.key_to_slot);
    free(m->experts.key_freq);
    free(m->experts.key_hits);
    if (!m->experts.npu_backed) free(m->experts.miss_buf);
    for (int b = 0; b < 8; b++) free(m->experts.direct_bounce[b]);

    /* Free dense */
    if (m->dense.base && m->dense.base != MAP_FAILED) munmap(m->dense.base, m->dense.file_size);
    if (m->dense.fd >= 0) close(m->dense.fd);
    free(m->dense.ents);
    free(m->dense.cpu_arena);
    free(m->dense.lm_perm);
    free(m->dense.lm_inv_perm);
    free(m->dense.lm_cpu_buf);
    q4_lm_cs_free(&m->dense);
    q4_engram_cache_free(m);

    if (m->fd_embed >= 0) close(m->fd_embed);
    if (m->fd_engram >= 0) close(m->fd_engram);

    /* Free tokenizer & optional looped sidecar */
    free(m->tok.blob);
    free(m->tok.off);
    free(m->tok.len);
    free(m->tok.ht_ids);
    q4_loop_destroy(&m->loop);

    memset(m, 0, sizeof(*m));
    m->fd_embed = m->fd_engram = m->dense.fd = m->experts.fd_direct = m->experts.fd_normal = m->experts.xd.fd = -1;
}

static int srv_ensure_loaded_locked(void) {
    if (g_srv.loaded) return 0;
    g_srv.loading = 1;
    if (srv_is_nemo5_dir(g_srv.dir)) {
        /* Pass 0 so Nemo5's self-calibrating MagicOS LMK guard (MemAvailable - 1100 MiB) automatically
         * claims ALL freed ION RAM from Dalga 1A sparse_w2 + 2NPU+2CPU lm_head (~1,400-1,550 slots)! */
        int n5_cache = (g_srv.cache_mb >= 4000) ? g_srv.cache_mb : 0;
        int n5_max_seq = (g_srv.max_seq >= 2048 && g_srv.max_seq <= 262144) ? g_srv.max_seq : 131072;
        int n5_threads = g_srv.nthreads;
#ifdef __ANDROID__
        if (g_srv.use_npu && n5_threads > 6) n5_threads = 6;
#endif
        char exp_p[384] = {0};
        n5_resolve_asset(g_srv.dir, "nemo5_experts_q233.bin", exp_p, sizeof(exp_p));
        if (access(exp_p, R_OK) != 0) exp_p[0] = 0;
        pthread_mutex_unlock(&g_srv.mu);
#ifdef Q4_HAS_HEXAGON_NPU
        const char *n5_skel = g_npu_skel_dir;
#else
        const char *n5_skel = NULL;
#endif
        int rc = n5_model_load(&g_srv.n5_model, g_srv.dir, exp_p[0] ? exp_p : NULL,
                               n5_threads, n5_cache, n5_max_seq, g_srv.use_npu, n5_skel);
        if (rc == 0) {
            /* Drop CDSP Turbo+ immediately after init so pure UFS->RAM prewarm runs at idle power! */
            srv_n5_cdsp_power(&g_srv.n5_model, 0);
            n5_sam_init(&g_srv.n5_sam, N5_SPEC_MAX_DRAFT);
            if (g_srv.state_dir[0] && g_srv.model_fp != 0u) {
                char rpath[512];
                srv_n5_sam_ring_path(rpath, sizeof(rpath));
                if (n5_sam_load_ring(&g_srv.n5_sam, rpath) == 0) {
                    HEXA_LOG("[HEXA-SRV] Loaded persistent SAM ring (%lld tok)", (long long)g_srv.n5_sam.ring_total);
                }
            }
            if (g_srv.n5_mtp_wanted) {
                n5_mtp_load(&g_srv.n5_model, &g_srv.n5_mtp,
                            n5_resolve_asset_dir(g_srv.dir, "nemo5_mtp_dense_q4.bin"), 1);
            }
            if ((g_ec_prewarm || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
                char hpath[512];
                srv_n5_hot_path(hpath, sizeof(hpath));
                if (access(hpath, R_OK) != 0) {
                    snprintf(hpath, sizeof(hpath), "%s/hot_%08x.m5hot", g_srv.state_dir, g_srv.model_fp);
                }
                n5_ec_prewarm(&g_srv.n5_model.ecache, &g_srv.n5_model.iopool, hpath);
            }
        }
        pthread_mutex_lock(&g_srv.mu);
        g_srv.loading = 0;
        if (rc != 0) {
            HEXA_LOG("[HEXA-SRV] n5_model_load failed rc=%d (dir=%s)", rc, g_srv.dir);
            return rc;
        }
        g_srv.is_nemo5 = 1;
        g_srv.is_inkling2 = 0;
        if (!g_srv.n5_effort[0]) snprintf(g_srv.n5_effort, sizeof(g_srv.n5_effort), "low");
        g_srv.loaded = 1;
        g_srv.last_active_s = now_s();
        srv_n5_cdsp_power(&g_srv.n5_model, 0);
        HEXA_LOG("[HEXA-SRV] Mistral 5 Nano ready: fmt=%s slots=%d (t1_ion=%d t2_ram=%d) max_seq=%d mtp=%d cold_ion=%d fused_gdp=%d MemAvail=%ld MB",
                 g_srv.n5_model.exp_fmt == N5_EXP_FMT_Q233_5L ? "Q2.33_5L" : "MXFP4",
                 g_srv.n5_model.ecache.n_slots, g_srv.n5_model.ecache.n_t1,
                 g_srv.n5_model.ecache.n_slots - g_srv.n5_model.ecache.n_t1,
                 g_srv.n5_model.max_seq, g_srv.n5_mtp.loaded,
                 g_srv.n5_model.cold_la_ion, g_srv.n5_model.use_fused_gdp, get_mem_avail_mb());
        return 0;
    }
    if (srv_is_inkling2_dir(g_srv.dir)) {
        int ik_cache = g_srv.cache_mb > 0 ? g_srv.cache_mb : 2048;
        if (g_srv.standalone_npu) {
            long avail = get_mem_avail_mb();
            if (avail > 0) {
                /* Reserve ~1.6 GB (0.9 GB NPU+KV + safe MagicOS iAwareR headroom; 12 GB phone gets ~2.8-3.2 GB cache) */
                long dyn = avail - 1600;
                if (dyn < 1800) dyn = 1800;
                if (dyn > 3200) dyn = 3200;
                ik_cache = (int)dyn;
            } else if (ik_cache > 2048) {
                ik_cache = 2048;
            }
        }
        int ik_max_seq = (g_srv.max_seq >= 2048 && g_srv.max_seq <= 16384) ? g_srv.max_seq : 4096;
        int ik_threads = g_srv.nthreads;
#ifdef __ANDROID__
        /* Leave 2 Oryon cores uncontended for 4-thread O_DIRECT ik_iopool + FastRPC DSP -> 6.7 tok/s! */
        if (g_srv.use_npu && ik_threads > 6) ik_threads = 6;
#endif
        pthread_mutex_unlock(&g_srv.mu);
#ifdef Q4_HAS_HEXAGON_NPU
        const char *ik_skel = g_npu_skel_dir;
#else
        const char *ik_skel = NULL;
#endif
        int rc = ik_model_load(&g_srv.ik_model, g_srv.dir, ik_threads,
                               ik_cache, ik_max_seq, g_srv.use_npu, ik_skel);
        if (rc == 0 && (g_ec_prewarm || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
            char hpath[512];
            snprintf(hpath, sizeof(hpath), "%s/hot_%08x.bin", g_srv.state_dir, g_srv.model_fp);
            ik_ec_prewarm_path(&g_srv.ik_model.ec, &g_srv.ik_model.pool, hpath, 75);
        }
        pthread_mutex_lock(&g_srv.mu);
        g_srv.loading = 0;
        if (rc != 0) {
            HEXA_LOG("[HEXA-SRV] ik_model_load failed rc=%d (dir=%s)", rc, g_srv.dir);
            return rc;
        }
        g_srv.is_inkling2 = 1;
        if (!g_srv.logits) g_srv.logits = (float *)malloc((size_t)IK_VOCAB * sizeof(float));
        g_srv.loaded = 1;
        g_srv.last_active_s = now_s();
        ik_pool_set_active(&g_srv.ik_model.pool, 0);
        HEXA_LOG("[HEXA-SRV] Zero-Cool-Mini (Inkling2Loop) ready: cache=%dMB slots=%d max_seq=%d MemAvail=%ld MB",
                 ik_cache, g_srv.ik_model.ec.n_slots, g_srv.ik_model.max_seq, get_mem_avail_mb());
        return 0;
    }
    g_srv.is_inkling2 = 0;
    /* NOTE: q4_model_load spawns cpu_pool worker threads holding &m->pool,
     * so we MUST load directly into &g_srv.model (never a stack temp!).
     * g_srv.busy == 1 already protects &g_srv.model from concurrent access. */
    int q4_threads = g_srv.nthreads;
#ifdef __ANDROID__
    if (g_srv.use_npu && q4_threads > 6) q4_threads = 6;
#endif
    long avail_pre = get_mem_avail_mb();
    int want_mtp_load = (g_srv.mtp_wanted &&
                         avail_pre >= 2700L &&
                         g_q4_thermal_status < 3 &&
                         g_q4_perf_profile != 0);
    g_q4_init_extra_reserve_mb = 220u + (want_mtp_load ? 470u : 0u);
    pthread_mutex_unlock(&g_srv.mu);
    int rc = q4_model_load(&g_srv.model, g_srv.dir, g_srv.dense_name, q4_threads,
                           g_srv.cache_mb, g_srv.max_seq, g_srv.use_npu, g_srv.npu_moe_only);
    g_q4_init_extra_reserve_mb = 0u;
    int mtp_rc = -1;
    if (rc == 0) {
        /* F2a: Reserve state (+ MTP when enabled) BEFORE Tier-1 ION allocation, then attach elastic
         * Tier-2 Host-RAM (APK keeps >=1050 MB for MagicOS iAwareR; CLI >=750 MB)! */
        g_srv.model.t2_mem_floor_mb = g_srv.standalone_npu ? 950 : 750;
        snprintf(g_srv.model.kvswap_dir, sizeof(g_srv.model.kvswap_dir), "%s", g_srv.state_dir);
        long avail_post = get_mem_avail_mb();
        if (want_mtp_load && avail_post < 1450L) {
            HEXA_LOG("[HEXA-SRV] Post-load MemAvail=%ldMB < 1450MB -> downgrading CPU-MTP to SAM-only", avail_post);
            want_mtp_load = 0;
        }
        if (want_mtp_load) {
            mtp_rc = q4_mtp_load(&g_srv.mtp, &g_srv.model, g_srv.dir, 434, 3);
        } else {
            HEXA_LOG("[HEXA-SRV] Skipping 434 MiB CPU-MTP (wanted=%d avail_pre=%ldMB avail_post=%ldMB thermal=%d profile=%s)",
                     g_srv.mtp_wanted, avail_pre, avail_post, g_q4_thermal_status, srv_q4_profile_str(g_q4_perf_profile));
        }
        if (mtp_rc != 0 && get_mem_avail_mb() >= 1200L) {
            if (q4_mtp_load_sam_only(&g_srv.mtp, &g_srv.model, 3) == 0) {
                HEXA_LOG("[HEXA-SRV] SAM-only speculative mode active (~2 MiB SAM + ~43 MiB snaps, 0 MiB MTP weights)");
            }
        }
        long t2_avail = get_mem_avail_mb();
        int t2_budget = g_srv.standalone_npu ? (int)(t2_avail - 1050L) : 1024;
        if (t2_budget < 0) t2_budget = 0;
        if (t2_budget > 0) {
            expert_cache_attach_tier2(&g_srv.model.experts, t2_budget,
                                      g_srv.standalone_npu ? 1000 : 750);
        }
        if ((g_ec_prewarm || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
            char hpath[512];
            snprintf(hpath, sizeof(hpath), "%s/hot_%08x.bin", g_srv.state_dir, g_srv.model_fp);
            ec_prewarm_tier1_path(&g_srv.model.experts, &g_srv.model.pool, hpath, 75);
        }
        char lpath[512];
        q4_resolve_file(g_srv.dir, "qwen4_loop.bin", lpath, sizeof(lpath));
        if (access(lpath, R_OK) == 0) {
            if (q4_loop_load(&g_srv.model.loop, lpath, g_srv.model.layers) == 0) {
                g_srv.model.loop.mode = g_srv.loop_mode;
                g_srv.model.loop.prompt_tail_w = 1;
                g_srv.q4_loop_base_tau1 = g_srv.model.loop.tau_p1;
                HEXA_LOG("[HEXA-SRV] Loop sidecar loaded (%.1f MiB, core=L%d..%d, T=%d, tau=%.3f/%.3f)",
                         (double)g_srv.model.loop.mmap_sz / (1024.0 * 1024.0),
                         g_srv.model.loop.core_start, g_srv.model.loop.core_end - 1,
                         g_srv.model.loop.num_passes,
                         g_srv.model.loop.tau_p1, g_srv.model.loop.tau_p2);
            }
        }
    }
    pthread_mutex_lock(&g_srv.mu);
    g_srv.loading = 0;
    if (rc != 0) {
        HEXA_LOG("[HEXA-SRV] q4_model_load failed rc=%d (dir=%s)", rc, g_srv.dir);
        return rc;
    }
    g_srv.q4_hot_dirty = 0;
    if (!g_srv.logits)   g_srv.logits   = (float *)malloc((size_t)(Q4_MTP_MAX_SNAPS + 1) * Q4_VOCAB * sizeof(float));
    if (!g_srv.verify_H) g_srv.verify_H = (float *)malloc((size_t)(Q4_MTP_MAX_SNAPS + 1) * Q4_CD    * sizeof(float));
    if (want_mtp_load && mtp_rc != 0) {
        HEXA_LOG("[HEXA-SRV] MTP weights not found in %s (continuing with sam_only=%d)", g_srv.dir, g_srv.mtp.sam_only);
    }
    HEXA_LOG("[HEXA-SRV] Model ready: threads=%d cache=%d slots (t1=%d t2=%d) mtp=%d (slots=%d) sam_only=%d shortlist=%d MemAvail=%ld MB",
             q4_threads, g_srv.model.experts.n_slots, g_srv.model.experts.n_tier1,
             g_srv.model.experts.n_slots - g_srv.model.experts.n_tier1,
             g_srv.mtp.enabled && !g_srv.mtp.sam_only, g_srv.mtp.experts.n_slots, g_srv.mtp.sam_only,
             g_srv.mtp.has_shortlist ? g_srv.mtp.head_mat.out_dim : 0, get_mem_avail_mb());
    g_srv.loaded = 1;
    g_srv.last_active_s = now_s();
    srv_q4_apply_profile_tunables_locked();
    cpu_pool_set_active(&g_srv.model.pool, 0);
    srv_q4_cdsp_power_mode(&g_srv.model, Q4_PWR_IDLE);
    return 0;
}

static void srv_unload_locked(void) {
    if (!g_srv.loaded) return;
    if (g_srv.is_nemo5) {
        if ((g_ec_save_hot || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
            char hpath[512];
            srv_n5_hot_path(hpath, sizeof(hpath));
            n5_ec_save_hot(&g_srv.n5_model.ecache, hpath);
            g_srv.n5_hot_dirty = 0;
        }
        if (g_srv.state_dir[0] && g_srv.model_fp != 0u) {
            char rpath[512];
            srv_n5_sam_ring_path(rpath, sizeof(rpath));
            n5_sam_reset_session(&g_srv.n5_sam);
            n5_sam_save_ring(&g_srv.n5_sam, rpath);
        }
        srv_n5_vis_cache_clear_locked();
        n5_spec_bufs_free(&g_srv.n5_sbuf);
        n5_mtp_free(&g_srv.n5_mtp);
        n5_sam_free(&g_srv.n5_sam);
        n5_model_free(&g_srv.n5_model);
        g_srv.n5_active_effort[0] = 0;
        g_srv.is_nemo5 = 0;
    } else if (g_srv.is_inkling2) {
        if ((g_ec_save_hot || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
            char hpath[512];
            snprintf(hpath, sizeof(hpath), "%s/hot_%08x.bin", g_srv.state_dir, g_srv.model_fp);
            ik_ec_save_hot_path(&g_srv.ik_model.ec, hpath, 512);
        }
        ik_model_free(&g_srv.ik_model);
        g_srv.is_inkling2 = 0;
    } else {
        if ((g_ec_save_hot || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
            char hpath[512];
            snprintf(hpath, sizeof(hpath), "%s/hot_%08x.bin", g_srv.state_dir, g_srv.model_fp);
            ec_save_hot_experts_path(&g_srv.model.experts, hpath, 512);
            g_srv.q4_hot_dirty = 0;
        }
        g_srv.q4_loop_base_tau1 = 0.0f;
        if (g_srv.council.active) q4_council_free(&g_srv.model, &g_srv.council);
        g_srv.council_state_id[0] = 0;
        q4_mtp_free(&g_srv.mtp);
        q4_model_free(&g_srv.model);
    }
    free(g_srv.logits);
    g_srv.logits = NULL;
    free(g_srv.verify_H);
    g_srv.verify_H = NULL;
    g_srv.loaded = 0;
    g_srv.active_state_id[0] = 0;
    g_srv.oai_n_ids = 0;
    HEXA_LOG("[HEXA-SRV] Model unloaded (MemAvail=%ld MB)", get_mem_avail_mb());
}

/* Sampling: greedy if temp <= 0.01, else top-k=40 + top-p=0.9 + gentle repeat penalty.
 * Uses F1b exact Top-48 buffer (0.2 us!) when available, otherwise scans full 248K logits. */
static int32_t srv_sample_token_m(const q4_model_t *m, int b, const float *logits,
                                  float temp, const int32_t *recent, int n_recent) {
    if (temp <= 0.01f) return q4_model_argmax(m, b, logits, NULL);

    /* Find top-40 candidates */
    enum { TOPK = 40 };
    int32_t ids[TOPK];
    float   vals[TOPK];
    int     cnt = 0;

    if (m->has_top48 > b && b >= 0 && b < 4) {
        for (int i = 0; i < TOPK; i++) {
            ids[i]  = m->last_top48[b][i].id;
            vals[i] = m->last_top48[b][i].val;
        }
        cnt = TOPK;
    } else {
        float min_v = -1e30f;
        int   min_i = 0;
        for (int i = 0; i < Q4_VOCAB; i++) {
            float v = logits[i];
            if (cnt < TOPK) {
                ids[cnt] = i; vals[cnt] = v; cnt++;
                if (cnt == TOPK) {
                    min_v = vals[0]; min_i = 0;
                    for (int j = 1; j < TOPK; j++) if (vals[j] < min_v) { min_v = vals[j]; min_i = j; }
                }
            } else if (v > min_v) {
                ids[min_i] = i; vals[min_i] = v;
                min_v = vals[0]; min_i = 0;
                for (int j = 1; j < TOPK; j++) if (vals[j] < min_v) { min_v = vals[j]; min_i = j; }
            }
        }
    }

    /* Apply light repeat penalty (1.06) to recent tokens */
    for (int j = 0; j < cnt; j++) {
        for (int r = 0; r < n_recent; r++) {
            if (ids[j] == recent[r]) {
                vals[j] = (vals[j] > 0.0f) ? (vals[j] / 1.06f) : (vals[j] * 1.06f);
                break;
            }
        }
    }

    /* Sort descending */
    for (int i = 0; i < cnt; i++) {
        for (int j = i + 1; j < cnt; j++) {
            if (vals[j] > vals[i]) {
                float tv = vals[i]; vals[i] = vals[j]; vals[j] = tv;
                int32_t ti = ids[i]; ids[i] = ids[j]; ids[j] = ti;
            }
        }
    }

    /* Softmax with temperature + top-p = 0.9 */
    float max_v = vals[0], sum = 0.0f;
    for (int i = 0; i < cnt; i++) { vals[i] = expf((vals[i] - max_v) / temp); sum += vals[i]; }
    float cum = 0.0f;
    int cutoff = cnt;
    for (int i = 0; i < cnt; i++) {
        vals[i] /= sum;
        cum += vals[i];
        if (cum >= 0.90f && i >= 0) { cutoff = i + 1; break; }
    }
    float r = ((float)rand() / (float)RAND_MAX) * cum;
    float acc = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        acc += vals[i];
        if (r <= acc) return ids[i];
    }
    return ids[0];
}

/* Thread-safe xorshift64* PRNG + exact Top-40/Top-p=0.9/repeat=1.06 distribution helpers
 * for mathematically lossless Leviathan et al. speculative rejection sampling (temp > 0).
 * Inspired by zenodante/hexagon-qwen4-v75 (MIT). */
static inline uint64_t srv_rng_init(uint64_t salt) {
    uint64_t s = ((uint64_t)time(NULL) * 6364136223846793005ULL) ^ ((uint64_t)getpid() << 32) ^ salt;
    return s ? s : 0x9e3779b97f4a7c15ULL;
}

static inline float srv_rng_f32(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return (float)((x * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

typedef struct {
    int32_t ids[40];
    float   probs[40];
    int     n;
} srv_dist_t;

static void srv_build_dist_top48(const q4_top_ent_t *top48, float temp,
                                 const int32_t *recent, int n_recent, srv_dist_t *d) {
    enum { TOPK = 40 };
    float vals[TOPK];
    int cnt = 0;
    for (int i = 0; i < TOPK; i++) {
        if (top48[i].id < 0) continue;
        d->ids[cnt] = top48[i].id;
        vals[cnt]   = top48[i].val;
        cnt++;
    }
    if (cnt == 0) { d->n = 0; return; }
    for (int j = 0; j < cnt; j++) {
        for (int r = 0; r < n_recent; r++) {
            if (d->ids[j] == recent[r]) {
                vals[j] = (vals[j] > 0.0f) ? (vals[j] / 1.06f) : (vals[j] * 1.06f);
                break;
            }
        }
    }
    for (int i = 0; i < cnt; i++) {
        for (int j = i + 1; j < cnt; j++) {
            if (vals[j] > vals[i]) {
                float tv = vals[i]; vals[i] = vals[j]; vals[j] = tv;
                int32_t ti = d->ids[i]; d->ids[i] = d->ids[j]; d->ids[j] = ti;
            }
        }
    }
    float max_v = vals[0], sum = 0.0f;
    for (int i = 0; i < cnt; i++) { vals[i] = expf((vals[i] - max_v) / temp); sum += vals[i]; }
    float cum = 0.0f;
    int cutoff = cnt;
    for (int i = 0; i < cnt; i++) {
        vals[i] /= sum;
        cum += vals[i];
        if (cum >= 0.90f) { cutoff = i + 1; break; }
    }
    float inv_cum = (cum > 1e-12f) ? (1.0f / cum) : 1.0f;
    for (int i = 0; i < cutoff; i++) d->probs[i] = vals[i] * inv_cum;
    d->n = cutoff;
}

static void srv_build_dist_from_model(const q4_model_t *m, int b, const float *logits,
                                      float temp, const int32_t *recent, int n_recent, srv_dist_t *d) {
    if (m->has_top48 > b && b >= 0 && b < 4) {
        srv_build_dist_top48(m->last_top48[b], temp, recent, n_recent, d);
        return;
    }
    q4_top_ent_t top48[Q4_LM_TOPK];
    float th = -1e30f;
    int mi = 0;
    for (int k = 0; k < Q4_LM_TOPK; k++) { top48[k].id = -1; top48[k].val = -1e30f; }
    for (int i = 0; i < Q4_VOCAB; i++) {
        if (logits[i] > th) cpu_top48_insert(top48, &th, &mi, i, logits[i]);
    }
    cpu_top48_sort_desc(top48, Q4_LM_TOPK);
    srv_build_dist_top48(top48, temp, recent, n_recent, d);
}

static inline float srv_dist_prob(const srv_dist_t *d, int32_t tok) {
    for (int i = 0; i < d->n; i++) if (d->ids[i] == tok) return d->probs[i];
    return 0.0f;
}

static int32_t srv_dist_sample(const srv_dist_t *d, uint64_t *rng) {
    if (d->n <= 0) return 0;
    float r = srv_rng_f32(rng);
    float acc = 0.0f;
    int last_pos = 0;
    for (int i = 0; i < d->n; i++) {
        if (d->probs[i] > 0.0f) last_pos = i;
        acc += d->probs[i];
        if (r < acc) return d->ids[i];
    }
    return d->ids[last_pos];
}

/* Sample from exact residual distribution norm(max(0, p(x) - q(x))) on speculative rejection */
static int32_t srv_dist_sample_residual(const srv_dist_t *p, const srv_dist_t *q, uint64_t *rng) {
    float res[40];
    float sum = 0.0f;
    int last_pos = 0;
    for (int i = 0; i < p->n; i++) {
        float diff = p->probs[i] - srv_dist_prob(q, p->ids[i]);
        res[i] = (diff > 0.0f) ? diff : 0.0f;
        if (res[i] > 0.0f) last_pos = i;
        sum += res[i];
    }
    if (sum <= 1e-12f) return srv_dist_sample(p, rng);
    float r = srv_rng_f32(rng) * sum;
    float acc = 0.0f;
    for (int i = 0; i < p->n; i++) {
        acc += res[i];
        if (r < acc) return p->ids[i];
    }
    return p->ids[last_pos];
}

static inline void srv_recent_with_tok(const int32_t *recent, int n_recent, int32_t tok,
                                       int32_t *out, int *out_n) {
    if (n_recent < 64) {
        if (n_recent > 0) memcpy(out, recent, (size_t)n_recent * sizeof(int32_t));
        out[n_recent] = tok;
        *out_n = n_recent + 1;
    } else {
        memcpy(out, recent + 1, 63 * sizeof(int32_t));
        out[63] = tok;
        *out_n = 64;
    }
}

typedef struct {
    float       temp;
    uint64_t   *rng;
    srv_dist_t  draft_q[Q4_MTP_MAX_SNAPS];
    int32_t     rec[Q4_MTP_MAX_SNAPS][64];
    int         n_rec[Q4_MTP_MAX_SNAPS];
} srv_q4_self_sample_ctx_t;

static int32_t srv_q4_self_sample_cb(int step, const q4_top_ent_t *top48, float *out_chosen_prob, void *ud) {
    srv_q4_self_sample_ctx_t *ctx = (srv_q4_self_sample_ctx_t *)ud;
    if (!ctx || step < 0 || step >= Q4_MTP_MAX_SNAPS) return -1;
    srv_build_dist_top48(top48, ctx->temp, ctx->rec[step], ctx->n_rec[step], &ctx->draft_q[step]);
    if (ctx->draft_q[step].n <= 0) return -1;
    if (step == 0) {
        float q_top2 = ctx->draft_q[0].probs[0]
                     + (ctx->draft_q[0].n > 1 ? ctx->draft_q[0].probs[1] : 0.0f);
        if (q_top2 < 0.35f) return -1;
    }
    int32_t d = srv_dist_sample(&ctx->draft_q[step], ctx->rng);
    float p = srv_dist_prob(&ctx->draft_q[step], d);
    if (step >= 1 && p < 0.35f) return -1;
    if (out_chosen_prob) *out_chosen_prob = p;
    if (step + 1 < Q4_MTP_MAX_SNAPS) {
        srv_recent_with_tok(ctx->rec[step], ctx->n_rec[step], d, ctx->rec[step + 1], &ctx->n_rec[step + 1]);
    }
    return d;
}

/* JSON helpers (minimal, zero deps) */
static int send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t r = send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (r <= 0) return -1;
        sent += (size_t)r;
    }
    return 0;
}

static void send_json_resp(int fd, int code, const char *body) {
    char hdr[512];
    int blen = (int)strlen(body);
    int hlen = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %d\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        code, code == 200 ? "OK" : "Error", blen);
    send_all(fd, hdr, (size_t)hlen);
    send_all(fd, body, (size_t)blen);
}

/* ---------------- Top-Level JSON Helpers (zero deps, safe against nested keys) ---------------- */
static const char *json_skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *json_skip_string(const char *p) {
    if (*p != '"') return p;
    p++;
    while (*p) {
        if (*p == '\\' && p[1]) { p += 2; continue; }
        if (*p == '"') return p + 1;
        p++;
    }
    return p;
}

static const char *json_skip_value(const char *p) {
    p = json_skip_ws(p);
    if (*p == '"') return json_skip_string(p);
    if (*p == '{' || *p == '[') {
        int depth = 0;
        while (*p) {
            if (*p == '"') { p = json_skip_string(p); continue; }
            if (*p == '{' || *p == '[') depth++;
            else if (*p == '}' || *p == ']') { depth--; if (depth <= 0) return p + 1; }
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') p++;
    return p;
}

static const char *json_find_top_val(const char *json, const char *key) {
    if (!json || !key) return NULL;
    size_t klen = strlen(key);
    const char *p = json_skip_ws(json);
    if (*p != '{') return NULL;
    p++;
    while (*p) {
        p = json_skip_ws(p);
        if (*p == '}' || !*p) return NULL;
        if (*p == ',') { p++; continue; }
        if (*p != '"') return NULL;
        const char *kstart = p + 1;
        const char *kend = json_skip_string(p);
        size_t got_len = (kend > kstart) ? (size_t)(kend - kstart - 1) : 0;
        p = json_skip_ws(kend);
        if (*p != ':') return NULL;
        p = json_skip_ws(p + 1);
        if (got_len == klen && memcmp(kstart, key, klen) == 0) {
            return p;
        }
        p = json_skip_value(p);
    }
    return NULL;
}

/* JSON string unescaper for top-level "key":"..." */
static int json_get_string(const char *json, const char *key, char *out, size_t cap) {
    const char *p = json_find_top_val(json, key);
    if (!p || *p != '"') return -1;
    p++;
    size_t o = 0;
    while (*p && *p != '"' && o + 4 < cap) {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n') out[o++] = '\n';
            else if (*p == 'r') out[o++] = '\r';
            else if (*p == 't') out[o++] = '\t';
            else if (*p == '"' || *p == '\\' || *p == '/') out[o++] = *p;
            else if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
                char hex[5] = { p[1], p[2], p[3], p[4], 0 };
                unsigned cp = (unsigned)strtoul(hex, NULL, 16);
                p += 4;
                if (cp < 0x80) out[o++] = (char)cp;
                else if (cp < 0x800) { out[o++] = (char)(0xc0 | (cp >> 6)); out[o++] = (char)(0x80 | (cp & 0x3f)); }
                else { out[o++] = (char)(0xe0 | (cp >> 12)); out[o++] = (char)(0x80 | ((cp >> 6) & 0x3f)); out[o++] = (char)(0x80 | (cp & 0x3f)); }
            } else out[o++] = *p;
            p++;
        } else {
            out[o++] = *p++;
        }
    }
    out[o] = 0;
    return (int)o;
}

static int json_get_bool(const char *json, const char *key, int def_val) {
    const char *p = json_find_top_val(json, key);
    if (!p) return def_val;
    if (strncmp(p, "true", 4) == 0) return 1;
    if (strncmp(p, "false", 5) == 0) return 0;
    return def_val;
}

static double json_get_num(const char *json, const char *key, double def_val) {
    const char *p = json_find_top_val(json, key);
    if (!p) return def_val;
    return strtod(p, NULL);
}

static size_t json_escape_str(const char *src, char *dst, size_t cap) {
    size_t o = 0;
    for (const unsigned char *p = (const unsigned char *)src; *p && o + 8 < cap; p++) {
        unsigned char c = *p;
        if (c == '"')       { dst[o++] = '\\'; dst[o++] = '"'; }
        else if (c == '\\') { dst[o++] = '\\'; dst[o++] = '\\'; }
        else if (c == '\n') { dst[o++] = '\\'; dst[o++] = 'n'; }
        else if (c == '\r') { dst[o++] = '\\'; dst[o++] = 'r'; }
        else if (c == '\t') { dst[o++] = '\\'; dst[o++] = 't'; }
        else if (c < 0x20)  { o += (size_t)snprintf(dst + o, cap - o, "\\u%04x", c); }
        else                { dst[o++] = (char)c; }
    }
    dst[o] = 0;
    return o;
}

static int sse_send_text_event(int fd, const char *field, const uint8_t *bytes, size_t len) {
    char out[2048];
    size_t o = (size_t)snprintf(out, sizeof(out), "data: {\"%s\":\"", field);
    for (size_t i = 0; i < len && o + 16 < sizeof(out); i++) {
        uint8_t c = bytes[i];
        if (c == '"')       { out[o++] = '\\'; out[o++] = '"'; }
        else if (c == '\\') { out[o++] = '\\'; out[o++] = '\\'; }
        else if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (c == '\r') { out[o++] = '\\'; out[o++] = 'r'; }
        else if (c == '\t') { out[o++] = '\\'; out[o++] = 't'; }
        else if (c < 0x20)  { o += (size_t)snprintf(out + o, sizeof(out) - o, "\\u%04x", c); }
        else                { out[o++] = (char)c; }
    }
    o += (size_t)snprintf(out + o, sizeof(out) - o, "\"}\n\n");
    return send_all(fd, out, o);
}

static int sse_send_branch_text_event(int fd, int branch, const char *field, const uint8_t *bytes, size_t len) {
    char out[2048];
    size_t o = (size_t)snprintf(out, sizeof(out), "data: {\"branch\":%d,\"%s\":\"", branch, field);
    for (size_t i = 0; i < len && o + 16 < sizeof(out); i++) {
        uint8_t c = bytes[i];
        if (c == '"')       { out[o++] = '\\'; out[o++] = '"'; }
        else if (c == '\\') { out[o++] = '\\'; out[o++] = '\\'; }
        else if (c == '\n') { out[o++] = '\\'; out[o++] = 'n'; }
        else if (c == '\r') { out[o++] = '\\'; out[o++] = 'r'; }
        else if (c == '\t') { out[o++] = '\\'; out[o++] = 't'; }
        else if (c < 0x20)  { o += (size_t)snprintf(out + o, sizeof(out) - o, "\\u%04x", c); }
        else                { out[o++] = (char)c; }
    }
    o += (size_t)snprintf(out + o, sizeof(out) - o, "\"}\n\n");
    return send_all(fd, out, o);
}

static int json_get_str_array(const char *json, const char *key, char out[][64], int max_n) {
    if (!json || !key || !out || max_n <= 0) return 0;
    char pat[80];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(json, pat);
    if (!p) return 0;
    p = strchr(p + strlen(pat), ':');
    if (!p) return 0;
    p = json_skip_ws(p + 1);
    if (*p != '[') return 0;
    p++;
    int n = 0;
    while (*p && n < max_n) {
        p = json_skip_ws(p);
        if (*p == ']' || !*p) break;
        if (*p == ',') { p++; continue; }
        if (*p != '"') { p = json_skip_value(p); continue; }
        p++;
        size_t o = 0;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) {
                p++;
                char c = *p++;
                if (c == 'n') c = '\n';
                else if (c == 'r') c = '\r';
                else if (c == 't') c = '\t';
                if (o + 1 < 64) out[n][o++] = c;
            } else {
                if (o + 1 < 64) out[n][o++] = *p;
                p++;
            }
        }
        out[n][o] = 0;
        if (*p == '"') p++;
        if (o > 0) n++;
    }
    return n;
}

static inline void srv_council_clear_locked(void) {
    if (g_srv.council.active) q4_council_free(&g_srv.model, &g_srv.council);
    g_srv.council_state_id[0] = 0;
}

/* Count complete UTF-8 prefix bytes so partial multi-byte Turkish chars wait for the next token */
static size_t utf8_complete_prefix(const uint8_t *buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        uint8_t c = buf[i];
        size_t need = 1;
        if ((c & 0x80) == 0) need = 1;
        else if ((c & 0xe0) == 0xc0) need = 2;
        else if ((c & 0xf0) == 0xe0) need = 3;
        else if ((c & 0xf8) == 0xf0) need = 4;
        else { i++; continue; } /* stray continuation byte */
        if (i + need > len) break;
        i += need;
    }
    return i;
}

static void srv_prefill_progress_cb(int done, int total, void *ud) {
    int cfd = (int)(intptr_t)ud;
    char ev[128];
    snprintf(ev, sizeof(ev), "data: {\"status\":\"prefill\",\"done\":%d,\"total\":%d}\n\n", done, total);
    send_all(cfd, ev, strlen(ev));
}

static int srv_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

static size_t srv_b64_decode(const char *src, uint8_t *dst, size_t max_dst) {
    uint32_t acc = 0;
    int bits = 0;
    size_t out = 0;
    for (; *src && *src != '"'; src++) {
        if (*src == '=') break;
        int v = srv_b64_val((unsigned char)*src);
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out < max_dst) dst[out++] = (uint8_t)((acc >> bits) & 0xffu);
        }
    }
    return out;
}

static const char *srv_json_find_str_start(const char *json, const char *key) {
    const char *p = json_find_top_val(json, key);
    if (!p || *p != '"') return NULL;
    return p + 1;
}

static uint64_t srv_fnv1a64(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

static void srv_unlink_autosave(void) {
    char ap[512], akp[540], app[540], an5[512], an5p[540], an5kv[560], an5pkv[560];
    if (srv_make_state_path("autosave", ap, sizeof(ap)) == 0) {
        unlink(ap);
        srv_make_kvlog_path(ap, akp, sizeof(akp));
        srv_make_prev_state_path(ap, app, sizeof(app));
        unlink(akp);
        unlink(app);
    }
    if (srv_make_n5_state_path("autosave", an5, sizeof(an5)) == 0) {
        srv_make_n5_prev_state_path(an5, an5p, sizeof(an5p));
        srv_make_n5_kv_path(an5, an5kv, sizeof(an5kv));
        srv_make_n5_kv_path(an5p, an5pkv, sizeof(an5pkv));
        unlink(an5);
        unlink(an5p);
        unlink(an5kv);
        unlink(an5pkv);
    }
}

/* Remove stale sys_*.q4st, sys_*.kvlog, and sys_*.n5pc[.kv] files except `keep_name` (per-model-fp). */
static void srv_prune_sys_caches(const char *keep_name) {
    if (!g_srv.state_dir[0]) return;
    char keep_kv[72] = {0};
    int keep_is_n5 = 0;
    if (keep_name && keep_name[0]) {
        size_t kl = strlen(keep_name);
        if (kl > 5 && strcmp(keep_name + kl - 5, ".q4st") == 0 && kl + 2 < sizeof(keep_kv)) {
            memcpy(keep_kv, keep_name, kl - 5);
            strcpy(keep_kv + kl - 5, ".kvlog");
        } else if (kl > 5 && strcmp(keep_name + kl - 5, ".n5pc") == 0 && kl + 4 < sizeof(keep_kv)) {
            keep_is_n5 = 1;
            snprintf(keep_kv, sizeof(keep_kv), "%s.kv", keep_name);
        }
    }
    char fp_pref[20] = {0};
    if (keep_name && strncmp(keep_name, "sys_", 4) == 0 && strlen(keep_name) >= 13 && keep_name[12] == '_') {
        memcpy(fp_pref, keep_name, 13); /* "sys_<8hex>_" */
        fp_pref[13] = 0;
    }
    DIR *d = opendir(g_srv.state_dir);
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "sys_", 4) != 0) continue;
        size_t nl = strlen(ent->d_name);
        int is_q4st  = (nl >= 10 && strcmp(ent->d_name + nl - 5, ".q4st") == 0);
        int is_kvlog = (nl >= 11 && strcmp(ent->d_name + nl - 6, ".kvlog") == 0);
        int is_n5pc  = (nl >= 10 && strcmp(ent->d_name + nl - 5, ".n5pc") == 0);
        int is_n5kv  = (nl >= 13 && strcmp(ent->d_name + nl - 8, ".n5pc.kv") == 0);
        if (keep_is_n5) {
            if (!is_n5pc && !is_n5kv) continue;
        } else {
            if (!is_q4st && !is_kvlog) continue;
        }
        /* Keep other models' per-fp system caches intact so switching models stays instant */
        if (fp_pref[0] && nl >= 13 && ent->d_name[12] == '_' && strncmp(ent->d_name, fp_pref, 13) != 0) continue;
        if ((is_q4st || is_n5pc) && keep_name && strcmp(ent->d_name, keep_name) == 0) continue;
        if ((is_kvlog || is_n5kv) && keep_kv[0] && strcmp(ent->d_name, keep_kv) == 0) continue;
        char full[540];
        snprintf(full, sizeof(full), "%s/%s", g_srv.state_dir, ent->d_name);
        unlink(full);
    }
    closedir(d);
}

/* Encode system text while mapping literal "<tool_call>" / "</tool_call>" markers
 * to Qwen4's true control tokens (248058 / 248059) so tool-call examples in the system
 * prompt match encoding_qwen4.py bit-for-bit. Never used on untrusted user/tool content. */
static int srv_encode_system_with_tools(const q4_tok_t *tok, const char *s, int32_t *out, int cap) {
    static const char *TC_O = "<tool_call>";
    static const char *TC_C = "</tool_call>";
    const size_t lo = 11, lc = 12;
    int n = 0;
    const char *p = s;
    while (*p && n < cap - 2) {
        const char *po = strstr(p, TC_O);
        const char *pc = strstr(p, TC_C);
        const char *hit = NULL;
        int32_t hit_tok = 0;
        size_t hit_len = 0;
        if (po && (!pc || po < pc)) { hit = po; hit_tok = Q4_TOK_TOOL_CALL_S; hit_len = lo; }
        else if (pc) { hit = pc; hit_tok = Q4_TOK_TOOL_CALL_E; hit_len = lc; }
        if (!hit) {
            n += q4_tok_encode(tok, p, out + n, cap - n);
            break;
        }
        if (hit > p) {
            size_t clen = (size_t)(hit - p);
            char *chunk = (char *)malloc(clen + 1);
            if (chunk) {
                memcpy(chunk, p, clen);
                chunk[clen] = 0;
                n += q4_tok_encode(tok, chunk, out + n, cap - n);
                free(chunk);
            }
        }
        if (n < cap) out[n++] = hit_tok;
        p = hit + hit_len;
    }
    return n;
}

/* Prefill (or load from ~12ms f2fs cache) `<|im_start|>system\n{sys}<|im_end|>\n` with exact MTP alignment.
 * Caller holds exclusive engine access (g_srv.busy == 1), mutex unlocked during compute. */
static int srv_apply_system_prompt(q4_model_t *m, const char *sys_prompt, int think) {
    int has_sys = (sys_prompt && sys_prompt[0] != 0);
    if ((!has_sys && think) || m->state.pos != 0) return 0;

    uint64_t h = has_sys ? srv_fnv1a64(sys_prompt) : 0xcbf29ce484222325ULL;
    if (!think) h ^= 0x9e3779b97f4a7c15ULL;
    char cache_id[48], cache_file[56], cache_path[512];
    snprintf(cache_id, sizeof(cache_id), "sys_%08x_%016llx", g_srv.model_fp, (unsigned long long)h);
    snprintf(cache_file, sizeof(cache_file), "%s.q4st", cache_id);
    int has_path = (srv_make_state_path(cache_id, cache_path, sizeof(cache_path)) == 0);

    if (has_path) {
        double t0 = now_s();
        if (srv_state_load_file(m, &g_srv.mtp, cache_path) == 0 && m->state.pos > 0) {
            HEXA_LOG("[HEXA-SRV] System KV cache hit (%s, pos=%d, %.1f ms)",
                     cache_id, m->state.pos, (now_s() - t0) * 1000.0);
            return 1;
        }
    }

    int32_t *sids = (int32_t *)malloc(8192 * sizeof(int32_t));
    if (!sids) return 0;
    int ns = 0;
    if (!think) {
        sids[ns++] = Q4_TOK_IM_START;
        ns += q4_tok_encode(&m->tok, "system\nReasoning effort is set to off.", sids + ns, 8192 - ns);
        sids[ns++] = Q4_TOK_IM_END;
        ns += q4_tok_encode(&m->tok, "\n", sids + ns, 8192 - ns);
    }
    if (has_sys) {
        sids[ns++] = Q4_TOK_IM_START;
        ns += q4_tok_encode(&m->tok, "system\n", sids + ns, 8192 - ns);
        ns += srv_encode_system_with_tools(&m->tok, sys_prompt, sids + ns, 8192 - ns - 8);
        sids[ns++] = Q4_TOK_IM_END;
        ns += q4_tok_encode(&m->tok, "\n", sids + ns, 8192 - ns);
    }

    int use_mtp_sys = (g_srv.mtp.enabled && !g_srv.mtp.sam_only && g_srv.mtp.pos == 0);
    int n_sys_tail = (ns < Q4_MTP_TAIL_SEED) ? ns : Q4_MTP_TAIL_SEED;
    int sys_tail_start = ns - n_sys_tail;
    float *sys_H = use_mtp_sys ? (float *)malloc((size_t)n_sys_tail * Q4_CD * sizeof(float)) : NULL;
    if (!sys_H) use_mtp_sys = 0;

    /* Always prefill cached system prompt at pure T=1 so sys_*.q4st is 100% mode-agnostic across off/auto/t3 */
    int saved_loop_mode = m->loop.mode;
    m->loop.mode = Q4_LOOP_OFF;
    q4_prefill_chunked_vis_ex(m, sids, ns, NULL, g_srv.logits, sys_H, n_sys_tail, &g_srv.abort_gen, NULL, NULL);
    m->loop.mode = saved_loop_mode;

    if (!atomic_load(&g_srv.abort_gen)) {
        if (use_mtp_sys) {
            /* Next token after `<|im_start|>system\n...<|im_end|>\n` is guaranteed to be Q4_TOK_IM_START */
            int32_t *shifted = (int32_t *)malloc((size_t)n_sys_tail * sizeof(int32_t));
            if (shifted) {
                for (int i = 0; i < n_sys_tail - 1; i++) shifted[i] = sids[sys_tail_start + i + 1];
                shifted[n_sys_tail - 1] = Q4_TOK_IM_START;
                g_srv.mtp.pos = sys_tail_start;
                g_srv.mtp.kv_base = sys_tail_start;
                g_srv.mtp.kv_len = 0;
                mtp_forward_tokens(m, &g_srv.mtp, shifted, sys_H, n_sys_tail, NULL, NULL);
                free(shifted);
            }
        }
        if (has_path) {
            srv_prune_sys_caches(cache_file);
            size_t bytes = 0;
            if (srv_state_save_file(m, &g_srv.mtp, cache_path, &bytes) == 0) {
                HEXA_LOG("[HEXA-SRV] Cached system KV (%s, pos=%d, %zu bytes)", cache_id, m->state.pos, bytes);
            }
        }
    }
    free(sys_H);
    free(sids);
    return (m->state.pos > 0) ? 1 : 0;
}

static int32_t srv_ik_sample(const float *logits, float temp, const int32_t *recent, int n_recent) {
    if (temp <= 0.01f) {
        int32_t best = 0; float bv = -1e30f;
        for (int v = 0; v < IK_UNPAD_VOCAB; v++) {
            if (logits[v] > bv) { bv = logits[v]; best = v; }
        }
        return best;
    }
    enum { TOPK = 40 };
    int32_t ids[TOPK]; float vals[TOPK]; int cnt = 0;
    float min_v = -1e30f; int min_i = 0;
    for (int v = 0; v < IK_UNPAD_VOCAB; v++) {
        float val = logits[v];
        if (cnt < TOPK) {
            ids[cnt] = v; vals[cnt] = val; cnt++;
            if (cnt == TOPK) {
                min_v = vals[0]; min_i = 0;
                for (int k = 1; k < TOPK; k++) if (vals[k] < min_v) { min_v = vals[k]; min_i = k; }
            }
        } else if (val > min_v) {
            ids[min_i] = v; vals[min_i] = val;
            min_v = vals[0]; min_i = 0;
            for (int k = 1; k < TOPK; k++) if (vals[k] < min_v) { min_v = vals[k]; min_i = k; }
        }
    }
    for (int i = 0; i < cnt; i++) {
        for (int r = 0; r < n_recent; r++) {
            if (recent[r] == ids[i]) { vals[i] = vals[i] > 0.0f ? vals[i] / 1.05f : vals[i] * 1.05f; break; }
        }
    }
    float mx = vals[0];
    for (int i = 1; i < cnt; i++) if (vals[i] > mx) mx = vals[i];
    float probs[TOPK], sum = 0.0f;
    for (int i = 0; i < cnt; i++) { probs[i] = expf((vals[i] - mx) / temp); sum += probs[i]; }
    float r = ((float)(rand() & 0x7fffffff) / (float)0x7fffffff) * sum;
    float acc = 0.0f;
    for (int i = 0; i < cnt; i++) { acc += probs[i]; if (r <= acc) return ids[i]; }
    return ids[0];
}

/* Prefill (or load from ~62 ms f2fs cache) Nemo5 static prefix:
 *   <s> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT] [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS] [MODEL_SETTINGS]...[/MODEL_SETTINGS]
 * Caller holds exclusive engine access (g_srv.busy == 1), mutex unlocked during compute. */
static int srv_apply_nemo5_system_prompt(n5_model_t *m, const char *sys_prompt,
                                         const char *tools_json, const char *effort) {
    if (m->pos != 0) return 0;
    int has_sys   = (sys_prompt && sys_prompt[0] != 0);
    int has_tools = (tools_json && tools_json[0] == '[');
    int has_eff   = (effort && effort[0] != 0 && strcmp(effort, "none") != 0);

    /* Hash (sys_prompt, tools_json, effort) into sys_<fp>_<hash>.n5pc */
    uint64_t h = 14695981039346656037ULL;
    if (has_sys)   h ^= srv_fnv1a64(sys_prompt) * 1099511628211ULL;
    h ^= 0x9e3779b97f4a7c15ULL;
    if (has_tools) h ^= srv_fnv1a64(tools_json) * 1099511628211ULL;
    h ^= 0xbf58476d1ce4e5b9ULL;
    if (has_eff)   h ^= srv_fnv1a64(effort)     * 1099511628211ULL;

    char cache_id[48], cache_file[56], cache_path[512];
    snprintf(cache_id, sizeof(cache_id), "sys_%08x_%016llx", g_srv.model_fp, (unsigned long long)h);
    snprintf(cache_file, sizeof(cache_file), "%s.n5pc", cache_id);
    int has_path = (srv_make_n5_state_path(cache_id, cache_path, sizeof(cache_path)) == 0);

    /* Only bother caching to disk when prefix is non-trivial (system prompt or tools) */
    int want_disk_cache = (has_path && (has_sys || has_tools));
    if (want_disk_cache) {
        double t0 = now_s();
        if (srv_n5_load_state_with_sam(m, &g_srv.n5_sam, cache_path) == 0 && m->pos > 0) {
            /* Give each new session a globally unique kv_gen_id decoupled from sys_*.n5pc.kv! */
            m->kv_gen_id = n5_new_kv_gen_id(m->kv_gen_id);
            m->kv_synced_pos = 0;
            m->kv_synced_path[0] = 0;
            snprintf(g_srv.n5_active_effort, sizeof(g_srv.n5_active_effort), "%s",
                     (effort && effort[0]) ? effort : "none");
            HEXA_LOG("[HEXA-SRV] Nemo5 System prefix cache hit (%s, pos=%d, %.1f ms)",
                     cache_id, m->pos, (now_s() - t0) * 1000.0);
            return 1;
        }
    }

    int cap = 8192;
    int32_t *sids = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    if (!sids) return 0;
    int ns = 0;
    sids[ns++] = N5_TOK_BOS;
    if (has_sys) {
        sids[ns++] = N5_TOK_SYS;
        ns += n5_tok_encode(&m->tok, sys_prompt, sids + ns, cap - ns - 256);
        sids[ns++] = N5_TOK_SYS_END;
    }
    if (has_tools) {
        ns += n5_tok_append_available_tools(&m->tok, tools_json, sids + ns, cap - ns - 128);
    }
    ns += n5_tok_append_model_settings(&m->tok, effort, sids + ns, cap - ns - 16);

    for (int i = 0; i < ns; i++) n5_sam_feed(&g_srv.n5_sam, sids[i]);
    int rc = 0;
    if (ns >= 4) {
        rc = n5_prefill_batch_ex(m, sids, ns, 0, &g_srv.abort_gen);
    } else {
        for (int i = 0; i < ns; i++) {
            if (atomic_load(&g_srv.abort_gen)) { rc = 1; break; }
            if (n5_forward_token(m, sids[i], 0) != 0) { rc = -1; break; }
        }
    }
    if (rc == 0 && !atomic_load(&g_srv.abort_gen)) {
        snprintf(g_srv.n5_active_effort, sizeof(g_srv.n5_active_effort), "%s",
                 (effort && effort[0]) ? effort : "none");
        if (want_disk_cache) {
            srv_prune_sys_caches(cache_file);
            if (srv_n5_save_state_with_sam(m, &g_srv.n5_sam, cache_path) == 0) {
                HEXA_LOG("[HEXA-SRV] Cached Nemo5 system prefix (%s, pos=%d)", cache_id, m->pos);
            }
            /* Decouple subsequent session saves from sys_*.n5pc.kv */
            m->kv_gen_id = n5_new_kv_gen_id(m->kv_gen_id);
            m->kv_synced_pos = 0;
            m->kv_synced_path[0] = 0;
        }
    }
    free(sids);
    return (rc == 0 && m->pos > 0) ? 1 : 0;
}

/* Helper to emit one completed native Tekken v15 tool call as standard Hexa SSE {"tc":...}+{"tc_end":true} */
static void srv_n5_emit_tool_call(int cfd, const char *name, size_t name_len,
                                  const char *args, size_t args_len) {
    while (name_len > 0 && (name[0] == ' ' || name[0] == '\n' || name[0] == '\r' || name[0] == '\t')) {
        name++; name_len--;
    }
    while (name_len > 0 && (name[name_len - 1] == ' ' || name[name_len - 1] == '\n' ||
                            name[name_len - 1] == '\r' || name[name_len - 1] == '\t')) {
        name_len--;
    }
    if (name_len == 0) return;
    while (args_len > 0 && (args[0] == ' ' || args[0] == '\n' || args[0] == '\r' || args[0] == '\t')) {
        args++; args_len--;
    }
    while (args_len > 0 && (args[args_len - 1] == ' ' || args[args_len - 1] == '\n' ||
                            args[args_len - 1] == '\r' || args[args_len - 1] == '\t')) {
        args_len--;
    }
    char clean_name[128], esc_name[256];
    size_t cn = name_len < sizeof(clean_name) - 1 ? name_len : sizeof(clean_name) - 1;
    memcpy(clean_name, name, cn);
    clean_name[cn] = 0;
    json_escape_str(clean_name, esc_name, sizeof(esc_name));

    int args_is_obj = (args_len >= 2 && args[0] == '{' && args[args_len - 1] == '}');
    size_t pay_cap = strlen(esc_name) + (args_is_obj ? args_len : args_len * 2u) + 64u;
    char *pay = (char *)malloc(pay_cap);
    if (!pay) return;
    if (args_is_obj) {
        int n = snprintf(pay, pay_cap, "{\"name\":\"%s\",\"arguments\":", esc_name);
        if (n > 0 && (size_t)n + args_len + 2 < pay_cap) {
            memcpy(pay + n, args, args_len);
            pay[n + args_len] = '}';
            pay[n + args_len + 1] = 0;
            sse_send_text_event(cfd, "tc", (const uint8_t *)pay, (size_t)n + args_len + 1);
            send_all(cfd, "data: {\"tc_end\":true}\n\n", 23);
        }
    } else {
        int n = snprintf(pay, pay_cap, "{\"name\":\"%s\",\"arguments\":{}}", esc_name);
        if (n > 0) {
            sse_send_text_event(cfd, "tc", (const uint8_t *)pay, (size_t)n);
            send_all(cfd, "data: {\"tc_end\":true}\n\n", 23);
        }
    }
    free(pay);
}

/* Embedded SSE chat handler for Mistral 5 Nano (NemoChonk-Nano-95B-A7B) inside libhexa_engine.so.
 * Caller holds g_srv.mu on entry; this function unlocks g_srv.mu before returning and frees msg/sys_prompt. */
#ifndef Q4_MAX_CHAT_IMAGES
#define Q4_MAX_CHAT_IMAGES 4
#endif

static void srv_handle_chat_sse_nemo5(int cfd, const char *body, char *msg, char *sys_prompt,
                                      const char *session_id, const char *role, int reset, int think,
                                      int max_tokens, float temp,
                                      uint8_t **raw_imgs, const int *raw_w, const int *raw_h, int n_raw_imgs) {
    #define N5_FREE_RAW_IMGS() do { \
        if (raw_imgs) { for (int _ri = 0; _ri < n_raw_imgs; _ri++) { free(raw_imgs[_ri]); raw_imgs[_ri] = NULL; } } \
    } while (0)
    n5_model_t *m = &g_srv.n5_model;
    int is_tool_role = (role && strcmp(role, "tool") == 0);
    char effort[16] = {0};
    int req_ephemeral = json_get_bool(body, "loop_ephemeral", 0);
    if (json_get_string(body, "effort", effort, sizeof(effort)) > 0 && srv_is_valid_n5_effort(effort)) {
        if (!req_ephemeral) snprintf(g_srv.n5_effort, sizeof(g_srv.n5_effort), "%s", effort);
    } else if (srv_is_valid_n5_effort(g_srv.n5_effort)) {
        snprintf(effort, sizeof(effort), "%s", g_srv.n5_effort);
    } else {
        snprintf(effort, sizeof(effort), "%s", think ? "high" : "low");
    }

    /* Optional workspace slug for workspace-scoped .m5hot hot-expert persistence (empty resets to default!) */
    char ws_raw[64] = {0}, ws_slug[48] = {0};
    if (json_get_string(body, "workspace", ws_raw, sizeof(ws_raw)) >= 0) {
        srv_n5_sanitize_slug(ws_raw, ws_slug, sizeof(ws_slug));
        if (!req_ephemeral && strcmp(g_srv.n5_hot_ws, ws_slug) != 0) {
            /* Caller (handle_chat_sse) already holds non-recursive g_srv.mu until line ~2143. */
            if (g_srv.loaded && g_srv.is_nemo5 && g_srv.n5_hot_dirty &&
                (g_ec_save_hot || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
                char old_hpath[512];
                srv_n5_hot_path(old_hpath, sizeof(old_hpath));
                n5_ec_save_hot(&g_srv.n5_model.ecache, old_hpath);
                g_srv.n5_hot_dirty = 0;
            }
            snprintf(g_srv.n5_hot_ws, sizeof(g_srv.n5_hot_ws), "%s", ws_slug);
        }
    }

    /* Optional separate memory_context (injected into Turn-1 [INST] so editing memory.md never invalidates sys_*.n5pc!) */
    char *mem_ctx = NULL;
    {
        const char *mv = json_find_top_val(body, "memory_context");
        if (mv && *mv == '"') {
            mem_ctx = (char *)malloc(32768u);
            if (mem_ctx) {
                if (json_get_string(body, "memory_context", mem_ctx, 32768u) <= 0 || !mem_ctx[0]) {
                    free(mem_ctx); mem_ctx = NULL;
                }
            }
        }
    }

    /* Optional native Tekken v15 tools JSON array: "tools":[{...},...] */
    char *tools_json = NULL;
    const char *tools_val = json_find_top_val(body, "tools");
    if (tools_val && *json_skip_ws(tools_val) == '[') {
        const char *ts = json_skip_ws(tools_val);
        const char *te = json_skip_value(ts);
        if (te > ts + 2 && (size_t)(te - ts) < 65536u) {
            size_t tlen = (size_t)(te - ts);
            tools_json = (char *)malloc(tlen + 1);
            if (tools_json) { memcpy(tools_json, ts, tlen); tools_json[tlen] = 0; }
        }
    }

    if (reset || (session_id[0] && strcmp(g_srv.active_state_id, session_id) != 0)) {
        n5_state_reset(m);
        n5_sam_reset_session(&g_srv.n5_sam);
        g_srv.n5_mtp.pos = 0;
        g_srv.n5_active_effort[0] = 0;
        g_srv.active_state_id[0] = 0;
        if (reset && session_id[0]) {
            srv_unlink_all_session_states(session_id);
        } else if (!reset && session_id[0]) {
            char sp[512];
            if (srv_make_n5_state_path(session_id, sp, sizeof(sp)) == 0 &&
                srv_n5_load_state_with_sam(m, &g_srv.n5_sam, sp) == 0) {
                snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", session_id);
                g_srv.has_autosave = 0;
            }
        }
    } else if (!reset && g_srv.has_autosave && m->pos == 0) {
        char ap[512];
        if (srv_make_n5_state_path("autosave", ap, sizeof(ap)) == 0 &&
            srv_n5_load_state_with_sam(m, &g_srv.n5_sam, ap) == 0) {
            HEXA_LOG("[HEXA-SRV] Auto-restored Nemo5 idle checkpoint (pos=%d, eff=%s)", m->pos, g_srv.n5_active_effort);
        }
        g_srv.has_autosave = 0;
    }

    int had_prev_turn = (!is_tool_role && !reset && m->pos > 0);
    int use_mtp = g_srv.n5_mtp_wanted && g_srv.n5_mtp.loaded;
    atomic_store(&g_srv.force_answer, 0);
    pthread_mutex_unlock(&g_srv.mu);

    n5_pool_repin(&m->pool, 0);
    n5_pool_set_active(&m->pool, 1);
    srv_n5_cdsp_power(m, 1);
    /* Dalga 2B: Effort-coupled adaptive tail skip ("none" skips <2.5% cold UFS tail; others stay 100% lossless!) */
    m->tail_skip_eps = (strcmp(effort, "none") == 0) ? 0.025f : 0.0f;

    /* Apply cached [SYSTEM_PROMPT]+[AVAILABLE_TOOLS]+[MODEL_SETTINGS] prefix (~62 ms on cache hit!) */
    int aborted = 0, prefill_aborted = 0, prefill_err = 0;
    if (m->pos == 0 && !use_mtp) {
        const char *pev0 = "data: {\"status\":\"prefill\",\"done\":0,\"total\":1}\n\n";
        send_all(cfd, pev0, strlen(pev0));
        srv_apply_nemo5_system_prompt(m, sys_prompt, tools_json, effort);
        if (atomic_load(&g_srv.abort_gen)) { aborted = 1; prefill_aborted = 1; }
    }

    int ids_cap = (m->max_seq > 64) ? (m->max_seq - 32) : m->max_seq;
    int32_t *ids = (int32_t *)malloc((size_t)ids_cap * sizeof(int32_t));
    if (!ids) {
        free(msg); free(sys_prompt); free(tools_json); free(mem_ctx); N5_FREE_RAW_IMGS();
        srv_n5_cdsp_power(m, 0);
        atomic_store_explicit(&m->pool.active, 0, memory_order_relaxed);
        pthread_mutex_lock(&g_srv.mu);
        g_srv.running_state_id[0] = 0;
        g_srv.discard_running_state = 0;
        g_srv.busy = 0; g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        const char *eb = "data: {\"error\":\"oom\"}\n\n";
        send_all(cfd, eb, strlen(eb));
        return;
    }

    /* Dalga 2A+2B: HMX FP16 Vision encoding + Prewarm RAM Cache (0.00s perceived Vision TTFT on prewarm hit!) */
    float *vis_embs = NULL;
    int    tot_vis = 0;
    int    im_hm[Q4_MAX_CHAT_IMAGES] = {0}, im_wm[Q4_MAX_CHAT_IMAGES] = {0};
    int    n_enc_imgs = 0;
    if (!aborted && raw_imgs && n_raw_imgs > 0) {
        char vpath[512];
        n5_resolve_asset(m->dir_path, "nemo5_vision_q4.bin", vpath, sizeof(vpath));
        if (access(vpath, R_OK) == 0) {
            const char *vev = "data: {\"status\":\"vision\"}\n\n";
            send_all(cfd, vev, strlen(vev));
            float *per_emb[Q4_MAX_CHAT_IMAGES] = {0};
            for (int im = 0; im < n_raw_imgs && im < Q4_MAX_CHAT_IMAGES; im++) {
                if (atomic_load(&g_srv.abort_gen)) { aborted = 1; prefill_aborted = 1; break; }
                if (!raw_imgs[im]) continue;
                int hm = 0, wm = 0, vhit = 0;
                double tv0 = now_s();
                if (srv_n5_vis_encode_cached(m, vpath, raw_imgs[im], raw_w[im], raw_h[im], &g_srv.abort_gen,
                                             &per_emb[n_enc_imgs], &hm, &wm, &vhit) == 0 && per_emb[n_enc_imgs]) {
                    HEXA_LOG("[HEXA-SRV] Nemo5 Vision img#%d (%dx%d -> %dx%d=%d tok) %s in %.1f ms",
                             im, raw_w[im], raw_h[im], hm, wm, hm * wm,
                             vhit ? "PREWARM-HIT" : "HMX-ENCODE", (now_s() - tv0) * 1000.0);
                    im_hm[n_enc_imgs] = hm;
                    im_wm[n_enc_imgs] = wm;
                    tot_vis += hm * wm;
                    n_enc_imgs++;
                }
                free(raw_imgs[im]); raw_imgs[im] = NULL;
            }
            if (tot_vis > 0 && !aborted) {
                vis_embs = (float *)malloc((size_t)tot_vis * N5_DIM * sizeof(float));
                if (vis_embs) {
                    int off_v = 0;
                    for (int im = 0; im < n_enc_imgs; im++) {
                        int cnt = im_hm[im] * im_wm[im];
                        memcpy(vis_embs + (size_t)off_v * N5_DIM, per_emb[im], (size_t)cnt * N5_DIM * sizeof(float));
                        off_v += cnt;
                    }
                } else {
                    tot_vis = 0; n_enc_imgs = 0;
                }
            }
            for (int im = 0; im < Q4_MAX_CHAT_IMAGES; im++) free(per_emb[im]);
        }
    }
    N5_FREE_RAW_IMGS();
    #undef N5_FREE_RAW_IMGS

    int vis_tok_need = 0;
    for (int im = 0; im < n_enc_imgs; im++) vis_tok_need += im_hm[im] * (im_wm[im] + 1);
    int n_ids = 0;
    int did_overflow_rebuild = 0;
n5_build_ids: ;
    n_ids = 0;
    if (m->pos == 0) {
        /* Fallback (e.g. MTP mode needing contiguous prefill_h_ring from pos=0) */
        ids[n_ids++] = N5_TOK_BOS;
        if (sys_prompt && sys_prompt[0]) {
            ids[n_ids++] = N5_TOK_SYS;
            n_ids += n5_tok_encode(&m->tok, sys_prompt, ids + n_ids, ids_cap - n_ids - 512);
            ids[n_ids++] = N5_TOK_SYS_END;
        }
        if (tools_json) {
            n_ids += n5_tok_append_available_tools(&m->tok, tools_json, ids + n_ids, ids_cap - n_ids - 256);
        }
        n_ids += n5_tok_append_model_settings(&m->tok, effort, ids + n_ids, ids_cap - n_ids - 128);
        snprintf(g_srv.n5_active_effort, sizeof(g_srv.n5_active_effort), "%s", effort);
    } else if (!is_tool_role && (!g_srv.n5_active_effort[0] || strcmp(effort, g_srv.n5_active_effort) != 0)) {
        /* Turn 2+ effort switch (or legacy .n5pc without effort metadata): inject updated [MODEL_SETTINGS] */
        n_ids += n5_tok_append_model_settings_ex(&m->tok, effort, 1, ids + n_ids, ids_cap - n_ids - 128);
        snprintf(g_srv.n5_active_effort, sizeof(g_srv.n5_active_effort), "%s", effort);
    }

    const char *hdelta = json_find_top_val(body, "history_delta");
    if (hdelta && *hdelta == '[') {
        size_t dbuf_cap = 131072;
        char *dbuf = (char *)malloc(dbuf_cap);
        int hdelta_lim = ids_cap - 256 - vis_tok_need;
        if (hdelta_lim < 64) hdelta_lim = 64;
        if (dbuf) {
            const char *p = hdelta + 1;
            while (*p && n_ids < hdelta_lim) {
                p = json_skip_ws(p);
                if (*p == ']' || !*p) break;
                if (*p == ',') { p++; continue; }
                if (*p == '{') {
                    char drole[16] = "user";
                    if (json_get_string(p, "role", drole, sizeof(drole)) <= 0) strcpy(drole, "user");
                    int dlen = json_get_string(p, "content", dbuf, dbuf_cap);
                    if (dlen >= 0 && dbuf[0]) {
                        if (strcmp(drole, "assistant") == 0) {
                            n_ids += n5_tok_encode(&m->tok, dbuf, ids + n_ids, hdelta_lim - n_ids);
                            if (n_ids < ids_cap - 32) ids[n_ids++] = N5_TOK_EOS;
                        } else if (strcmp(drole, "tool") == 0) {
                            n_ids += n5_tok_append_tool_result(&m->tok, dbuf, ids + n_ids, hdelta_lim - n_ids);
                        } else {
                            ids[n_ids++] = N5_TOK_INST;
                            n_ids += n5_tok_encode(&m->tok, dbuf, ids + n_ids, hdelta_lim - n_ids);
                            if (n_ids < ids_cap - 32) ids[n_ids++] = N5_TOK_INST_END;
                        }
                    }
                    p = json_skip_value(p);
                } else {
                    p = json_skip_value(p);
                }
            }
            free(dbuf);
        }
    }
    int emitted_vis = 0;
    if (is_tool_role) {
        if (n_ids < ids_cap - 16) ids[n_ids++] = N5_TOK_TRES;
        if (vis_embs && tot_vis > 0) {
            for (int im = 0; im < n_enc_imgs; im++) {
                int need_im = im_hm[im] * (im_wm[im] + 1);
                if (n_ids + need_im >= ids_cap - 32) break;
                for (int r = 0; r < im_hm[im]; r++) {
                    for (int c = 0; c < im_wm[im]; c++) { ids[n_ids++] = N5_TOK_IMG; emitted_vis++; }
                    ids[n_ids++] = (r + 1 < im_hm[im]) ? N5_TOK_IMG_BREAK : N5_TOK_IMG_END;
                }
            }
        }
        n_ids += n5_tok_encode(&m->tok, msg, ids + n_ids, ids_cap - n_ids - 16);
        if (n_ids < ids_cap - 8) ids[n_ids++] = N5_TOK_TRES_END;
    } else {
        ids[n_ids++] = N5_TOK_INST;
        if (mem_ctx && mem_ctx[0] && (!had_prev_turn || did_overflow_rebuild)) {
            n_ids += n5_tok_encode(&m->tok, "# Persistent User Memory (memory.md)\n", ids + n_ids, ids_cap - n_ids - 128);
            n_ids += n5_tok_encode(&m->tok, mem_ctx, ids + n_ids, ids_cap - n_ids - 128);
            n_ids += n5_tok_encode(&m->tok, "\n\n", ids + n_ids, ids_cap - n_ids - 64);
        }
        if (vis_embs && tot_vis > 0) {
            for (int im = 0; im < n_enc_imgs; im++) {
                int need_im = im_hm[im] * (im_wm[im] + 1);
                if (n_ids + need_im >= ids_cap - 32) break;
                for (int r = 0; r < im_hm[im]; r++) {
                    for (int c = 0; c < im_wm[im]; c++) { ids[n_ids++] = N5_TOK_IMG; emitted_vis++; }
                    ids[n_ids++] = (r + 1 < im_hm[im]) ? N5_TOK_IMG_BREAK : N5_TOK_IMG_END;
                }
            }
        }
        n_ids += n5_tok_encode(&m->tok, msg, ids + n_ids, ids_cap - n_ids - 16);
        ids[n_ids++] = N5_TOK_INST_END;
    }
    if (strcmp(effort, "none") == 0 && n_ids + 2 < ids_cap) {
        /* Effort "none" (Hizli): prefill empty [THINK][/THINK] so model skips CoT and answers immediately! */
        ids[n_ids++] = N5_TOK_THINK;
        ids[n_ids++] = N5_TOK_THINK_END;
    }
    /* P0 #5: Check context overflow BEFORE freeing sys_prompt/tools_json/msg so reset keeps BOS+SYS+TOOLS! */
    if (!did_overflow_rebuild && m->pos > 0 && m->pos + n_ids + 32 >= m->max_seq) {
        did_overflow_rebuild = 1;
        n5_state_reset(m);
        n5_sam_reset_session(&g_srv.n5_sam);
        g_srv.n5_mtp.pos = 0;
        g_srv.n5_active_effort[0] = 0;
        if (!aborted && !use_mtp) {
            srv_apply_nemo5_system_prompt(m, sys_prompt, tools_json, effort);
            if (atomic_load(&g_srv.abort_gen)) { aborted = 1; prefill_aborted = 1; }
        }
        goto n5_build_ids;
    }
    tot_vis = emitted_vis;
    free(msg); free(sys_prompt); free(tools_json); free(mem_ctx);

    char pev[128];
    snprintf(pev, sizeof(pev), "data: {\"status\":\"prefill\",\"done\":0,\"total\":%d}\n\n", n_ids);
    send_all(cfd, pev, strlen(pev));

    int prefill_start_pos = m->pos;
    int can_sync_mtp = (use_mtp && g_srv.n5_mtp.loaded && n_ids >= 2 && n_ids <= 2048);
    if (can_sync_mtp) {
        m->prefill_h_ring = (float *)malloc((size_t)n_ids * N5_DIM * sizeof(float));
        m->prefill_h_cap = m->prefill_h_ring ? n_ids : 0;
        m->prefill_h_cnt = 0;
    }

    n5_set_sampling_margin(m, temp, 0.005f);
    if (!aborted) {
        for (int i = 0; i < n_ids; i++) n5_sam_feed(&g_srv.n5_sam, ids[i]);
        if (n_ids >= 4) {
            /* Call full n5_prefill_batch_vis so Layer-Outer Prefill + Pixtral Vision embeddings engage automatically! */
            int prc = n5_prefill_batch_vis(m, ids, n_ids, vis_embs, tot_vis, 1, &g_srv.abort_gen);
            if (prc == 1 || atomic_load(&g_srv.abort_gen)) { aborted = 1; prefill_aborted = 1; }
            else if (prc != 0) prefill_err = 1;
            if (!aborted && !prefill_err) {
                snprintf(pev, sizeof(pev), "data: {\"status\":\"prefill\",\"done\":%d,\"total\":%d}\n\n", n_ids, n_ids);
                send_all(cfd, pev, strlen(pev));
            }
        } else {
            int vi = 0;
            for (int i = 0; i < n_ids; i++) {
                if (atomic_load(&g_srv.abort_gen)) { aborted = 1; prefill_aborted = 1; break; }
                const float *ve = (ids[i] == N5_TOK_IMG && vis_embs && vi < tot_vis)
                                  ? (vis_embs + (size_t)(vi++) * N5_DIM) : NULL;
                if (n5_forward_token_emb(m, ids[i], ve, i == n_ids - 1) != 0) { prefill_err = 1; break; }
            }
            if (!aborted && !prefill_err) {
                snprintf(pev, sizeof(pev), "data: {\"status\":\"prefill\",\"done\":%d,\"total\":%d}\n\n", n_ids, n_ids);
                send_all(cfd, pev, strlen(pev));
            }
        }
    }
    free(vis_embs); vis_embs = NULL;

    /* Populate MTP Sparse-MQA KV cache over prompt pairs (ids[i], h_trunk[i-1]) when contiguous */
    if (!aborted && !prefill_err && can_sync_mtp && m->prefill_h_ring && m->prefill_h_cnt == n_ids) {
        if (prefill_start_pos == 0) g_srv.n5_mtp.pos = 0;
        if (g_srv.n5_mtp.pos == prefill_start_pos || prefill_start_pos == 0) {
            float h_tmp[N5_DIM];
            int start_i = (prefill_start_pos == 0) ? 1 : 0;
            for (int i = start_i; i < n_ids && !atomic_load(&g_srv.abort_gen); i++) {
                const float *hp = (i > 0) ? (m->prefill_h_ring + (size_t)(i - 1) * N5_DIM) : m->last_h_trunk;
                n5_mtp_step(m, &g_srv.n5_mtp, ids[i], hp, h_tmp, 0);
            }
        }
    }
    free(m->prefill_h_ring); m->prefill_h_ring = NULL; m->prefill_h_cap = m->prefill_h_cnt = 0;
    free(ids);
    if (use_mtp && g_srv.n5_mtp.pos != m->pos - 1) use_mtp = 0;

    int generated = 0;
    double td0 = now_s();
    float min_p = 0.005f;
    int trunc_budget = (m->exp_fmt == N5_EXP_FMT_Q233_5L) ? 160 : 110;
    if (!aborted && !prefill_err && !atomic_load(&g_srv.abort_gen) && m->logits_ptr) {
        int in_think = 0;
        int in_tc = 0; /* 0=text/think, 1=tool name, 2=tool args JSON, 3=skip call_id */
        n5_json_fsm_t tc_fsm;
        memset(&tc_fsm, 0, sizeof(tc_fsm));
        char tc_name[128]; size_t tc_name_len = 0;
        size_t tc_args_cap = 16384u, tc_args_len = 0;
        char *tc_args = (char *)malloc(tc_args_cap);
        uint8_t utf_buf[256];
        size_t utf_len = 0;
        int32_t cur = n5_sample(m, m->logits_ptr, temp, min_p);
        int cur_is_fed = 0;

        #define N5_SSE_CONSUME_TOK(T_) do { \
            int32_t _t = (T_); \
            if (_t == N5_TOK_THINK) { \
                if (utf_len > 0) { sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len); utf_len = 0; } \
                if (in_tc) { srv_n5_emit_tool_call(cfd, tc_name, tc_name_len, tc_args ? tc_args : "", tc_args_len); in_tc = 0; tc_name_len = tc_args_len = 0; } \
                in_think = 1; \
            } else if (_t == N5_TOK_THINK_END) { \
                if (utf_len > 0) { sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len); utf_len = 0; } \
                in_think = 0; \
            } else if (_t == N5_TOK_TCALL) { \
                if (utf_len > 0) { sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len); utf_len = 0; } \
                if (in_tc) { srv_n5_emit_tool_call(cfd, tc_name, tc_name_len, tc_args ? tc_args : "", tc_args_len); } \
                in_think = 0; in_tc = 1; tc_name_len = 0; tc_args_len = 0; memset(&tc_fsm, 0, sizeof(tc_fsm)); \
            } else if (_t == N5_TOK_ARGS) { \
                if (in_tc) { in_tc = 2; memset(&tc_fsm, 0, sizeof(tc_fsm)); } \
            } else if (_t == N5_TOK_CALL_ID) { \
                if (in_tc) in_tc = 3; \
            } else if (_t >= N5_TOK_N_SPECIAL && _t < m->tok.max_id && m->tok.len[_t] > 0) { \
                const char *_piece = (const char *)(m->tok.blob + m->tok.off[_t]); \
                size_t _plen = (size_t)m->tok.len[_t]; \
                if (in_tc == 1) { \
                    size_t _cp = (_plen < sizeof(tc_name) - 1 - tc_name_len) ? _plen : (sizeof(tc_name) - 1 - tc_name_len); \
                    if (_cp > 0) { memcpy(tc_name + tc_name_len, _piece, _cp); tc_name_len += _cp; } \
                } else if (in_tc == 2) { \
                    if (tc_args) { \
                        size_t _cp = (_plen < tc_args_cap - 1 - tc_args_len) ? _plen : (tc_args_cap - 1 - tc_args_len); \
                        if (_cp > 0) { memcpy(tc_args + tc_args_len, _piece, _cp); tc_args_len += _cp; } \
                    } \
                    (void)n5_json_fsm_step(&tc_fsm, _piece, _plen); \
                } else if (in_tc == 0) { \
                    if (utf_len + _plen >= sizeof(utf_buf)) { \
                        sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len); utf_len = 0; \
                    } \
                    if (_plen < sizeof(utf_buf)) { \
                        memcpy(utf_buf + utf_len, _piece, _plen); utf_len += _plen; \
                        size_t _ok = utf8_complete_prefix(utf_buf, utf_len); \
                        if (_ok > 0) { \
                            sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, _ok); \
                            if (_ok < utf_len) memmove(utf_buf, utf_buf + _ok, utf_len - _ok); \
                            utf_len -= _ok; \
                        } \
                    } \
                } \
            } \
        } while (0)

        while (generated < max_tokens && cur != N5_TOK_EOS) {
            N5_SSE_CONSUME_TOK(cur);
            n5_sam_feed(&g_srv.n5_sam, cur);
            generated++;
            cur_is_fed = 0;
            if (generated >= max_tokens || atomic_load(&g_srv.abort_gen) || m->pos + 3 >= m->max_seq) break;

            /* Live "Hemen Cevapla" steering: inject [/THINK] immediately while keeping thought context! */
            if (in_think && atomic_exchange(&g_srv.force_answer, 0) != 0) {
                float prev_h[N5_DIM];
                memcpy(prev_h, m->last_h_trunk, sizeof(prev_h));
                if (n5_forward_token(m, cur, 0) != 0) break;
                if (use_mtp) { float h_tmp[N5_DIM]; n5_mtp_step(m, &g_srv.n5_mtp, cur, prev_h, h_tmp, 0); }
                cur_is_fed = 1;
                cur = N5_TOK_THINK_END;
                continue;
            }

            int32_t drafts[N5_SPEC_MAX_DRAFT];
            n5_draft_dist_t draft_q[N5_SPEC_MAX_DRAFT];
            int nd = 0, draft_src = N5_DRAFT_SRC_NONE, has_q = 0, mtp_saved = g_srv.n5_mtp.pos;
            int rem = max_tokens - generated;
            int avail_ctx = m->max_seq - m->pos - 2;
            int want_k = rem < N5_SPEC_MAX_DRAFT ? rem : N5_SPEC_MAX_DRAFT;
            if (want_k > avail_ctx) want_k = avail_ctx;
            if (in_tc == 0 && want_k >= 1 && !(in_think && atomic_load(&g_srv.force_answer))) {
                int allow_self = n5_self_spec_allowed(m, srv_n5_self_spec_opt_in());
                nd = n5_spec_draft_cascade(m, &g_srv.n5_sbuf, &g_srv.n5_sam, &g_srv.n5_mtp,
                                           1, use_mtp, 3, allow_self,
                                           cur, want_k, temp, min_p,
                                           drafts, draft_q, &has_q, &draft_src, &mtp_saved);
            }
            if (nd > 0 && m->pos + 1 + nd + 2 <= m->max_seq) {
                int n_acc = 0; int32_t bonus = N5_TOK_EOS;
                float next_h[N5_DIM], prev_h[N5_DIM];
                memcpy(prev_h, m->last_h_trunk, sizeof(prev_h));
                if (n5_verify_batch_ex(m, &g_srv.n5_sbuf, cur, drafts, nd, has_q ? draft_q : NULL,
                                       temp, min_p, trunc_budget,
                                       &n_acc, &bonus, next_h) != 0) break;
                cur_is_fed = 1;
                memcpy(m->last_h_trunk, next_h, sizeof(next_h));
                if (draft_src == N5_DRAFT_SRC_SAM) {
                    g_srv.n5_sam.rounds++; g_srv.n5_sam.drafts += (uint64_t)nd; g_srv.n5_sam.accepted += (uint64_t)n_acc;
                    if (n_acc == 0) { g_srv.n5_sam.streak = 0; g_srv.n5_sam.cooldown = 4; } else g_srv.n5_sam.streak++;
                    if (use_mtp) {
                        float h_tmp[N5_DIM];
                        n5_mtp_step(m, &g_srv.n5_mtp, cur, prev_h, h_tmp, 0);
                        for (int k = 0; k < n_acc; k++) {
                            n5_mtp_step(m, &g_srv.n5_mtp, drafts[k], g_srv.n5_sbuf.b_h_trunk + (size_t)k * N5_DIM, h_tmp, 0);
                        }
                    }
                } else if (draft_src == N5_DRAFT_SRC_MTP && use_mtp) {
                    g_srv.n5_mtp.rounds++; g_srv.n5_mtp.drafts += (uint64_t)nd; g_srv.n5_mtp.accepted += (uint64_t)n_acc;
                    int kept = (n_acc < nd) ? (n_acc + 1) : nd;
                    g_srv.n5_mtp.pos = mtp_saved + kept;
                    if (n_acc == nd && nd >= 1) {
                        float h_tmp[N5_DIM];
                        n5_mtp_step(m, &g_srv.n5_mtp, drafts[nd - 1], g_srv.n5_sbuf.b_h_trunk + (size_t)(nd - 1) * N5_DIM, h_tmp, 0);
                    }
                } else if (draft_src == N5_DRAFT_SRC_SELF && use_mtp) {
                    float h_tmp[N5_DIM];
                    n5_mtp_step(m, &g_srv.n5_mtp, cur, prev_h, h_tmp, 0);
                    for (int k = 0; k < n_acc; k++) {
                        n5_mtp_step(m, &g_srv.n5_mtp, drafts[k], g_srv.n5_sbuf.b_h_trunk + (size_t)k * N5_DIM, h_tmp, 0);
                    }
                }
                for (int k = 0; k < n_acc && generated < max_tokens; k++) {
                    int32_t dt = drafts[k];
                    if (dt == N5_TOK_EOS) { cur = N5_TOK_EOS; cur_is_fed = 1; goto n5_sse_end; }
                    N5_SSE_CONSUME_TOK(dt);
                    n5_sam_feed(&g_srv.n5_sam, dt);
                    generated++;
                }
                cur = bonus;
                cur_is_fed = (generated >= max_tokens && cur != N5_TOK_EOS) ? 1 : 0;
            } else {
                float prev_h[N5_DIM];
                memcpy(prev_h, m->last_h_trunk, sizeof(prev_h));
                /* Protect JSON FSM-constrained tool-call args from Cauchy-Schwarz hot-max pruning! */
                float saved_cs_margin = m->cs_margin;
                if (in_tc == 2) m->cs_margin = 1e30f;
                int fwd_rc = n5_forward_token(m, cur, 1);
                m->cs_margin = saved_cs_margin;
                if (fwd_rc != 0 || !m->logits_ptr) break;
                cur_is_fed = 1;
                if (use_mtp) {
                    float h_tmp[N5_DIM];
                    n5_mtp_step(m, &g_srv.n5_mtp, cur, prev_h, h_tmp, 0);
                }
                cur = (in_tc == 2) ? n5_sample_json_guarded(m, m->logits_ptr, temp, min_p, &tc_fsm)
                                   : n5_sample(m, m->logits_ptr, temp, min_p);
                cur_is_fed = 0;
            }
        }
n5_sse_end: ;
        #undef N5_SSE_CONSUME_TOK
        if (utf_len > 0) sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len);
        if (in_tc) {
            srv_n5_emit_tool_call(cfd, tc_name, tc_name_len, tc_args ? tc_args : "", tc_args_len);
            in_tc = 0;
        }
        free(tc_args);

        /* Clean Tekken v15 turn closure even on Stop / max_tokens (prevents Turn 2+ unclosed [THINK] corruption!) */
        if (m->pos + 3 < m->max_seq) {
            if (cur == N5_TOK_EOS) {
                if (!cur_is_fed) {
                    float prev_h[N5_DIM]; memcpy(prev_h, m->last_h_trunk, sizeof(prev_h));
                    if (n5_forward_token(m, N5_TOK_EOS, 0) == 0 && use_mtp) {
                        float h_tmp[N5_DIM]; n5_mtp_step(m, &g_srv.n5_mtp, N5_TOK_EOS, prev_h, h_tmp, 0);
                    }
                    n5_sam_feed(&g_srv.n5_sam, N5_TOK_EOS);
                }
            } else if (generated > 0) {
                /* Stopped mid-stream or hit max_tokens: commit last emitted token + [/THINK] if open + </s> */
                if (!cur_is_fed && cur >= 0) {
                    float prev_h[N5_DIM]; memcpy(prev_h, m->last_h_trunk, sizeof(prev_h));
                    if (n5_forward_token(m, cur, 0) == 0 && use_mtp) {
                        float h_tmp[N5_DIM]; n5_mtp_step(m, &g_srv.n5_mtp, cur, prev_h, h_tmp, 0);
                    }
                }
                if (in_think) {
                    float prev_h[N5_DIM]; memcpy(prev_h, m->last_h_trunk, sizeof(prev_h));
                    if (n5_forward_token(m, N5_TOK_THINK_END, 0) == 0 && use_mtp) {
                        float h_tmp[N5_DIM]; n5_mtp_step(m, &g_srv.n5_mtp, N5_TOK_THINK_END, prev_h, h_tmp, 0);
                    }
                    n5_sam_feed(&g_srv.n5_sam, N5_TOK_THINK_END);
                }
                float prev_h[N5_DIM]; memcpy(prev_h, m->last_h_trunk, sizeof(prev_h));
                if (n5_forward_token(m, N5_TOK_EOS, 0) == 0 && use_mtp) {
                    float h_tmp[N5_DIM]; n5_mtp_step(m, &g_srv.n5_mtp, N5_TOK_EOS, prev_h, h_tmp, 0);
                }
                n5_sam_feed(&g_srv.n5_sam, N5_TOK_EOS);
            }
        }
    }
    srv_n5_cdsp_power(m, 0);
    atomic_store_explicit(&m->pool.active, 0, memory_order_relaxed);

    int mark_hot_dirty = 0;
    if ((g_ec_save_hot || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u &&
        m->ecache.hits + m->ecache.misses >= 2048) {
        mark_hot_dirty = 1;
    }

    double dt = now_s() - td0;
    double tok_s = (generated > 1 && dt > 0.001) ? ((generated - 1) / dt) : (dt > 0.001 ? generated / dt : 0.0);

    /* Save session checkpoint outside g_srv.mu: atomically rotate previous .n5pc -> .prev.n5pc for 62ms Rewind! */
    char saved_sp[512] = {0}, prev_n5p[540] = {0};
    int did_save = 0;
    if (session_id[0] && m->pos > 0 && !prefill_err && !prefill_aborted &&
        srv_make_n5_state_path(session_id, saved_sp, sizeof(saved_sp)) == 0) {
        int rotated = 0;
        srv_make_n5_prev_state_path(saved_sp, prev_n5p, sizeof(prev_n5p));
        if (did_overflow_rebuild) {
            /* New kv_gen_id after context overflow reset: drop stale .prev.n5pc so rewind cleanly resets! */
            unlink(prev_n5p);
            prev_n5p[0] = 0;
        } else if (!is_tool_role && had_prev_turn && access(saved_sp, R_OK) == 0) {
            if (rename(saved_sp, prev_n5p) == 0) rotated = 1;
        }
        if (srv_n5_save_state_with_sam(m, &g_srv.n5_sam, saved_sp) == 0) {
            did_save = 1;
            /* Unlink stale Qwen4 state files if this session previously ran Qwen4 */
            char q4p[512], kvp[540], psp[540];
            if (srv_make_state_path(session_id, q4p, sizeof(q4p)) == 0) {
                srv_make_kvlog_path(q4p, kvp, sizeof(kvp));
                srv_make_prev_state_path(q4p, psp, sizeof(psp));
                unlink(q4p); unlink(kvp); unlink(psp);
            }
        } else if (rotated) {
            rename(prev_n5p, saved_sp);
        }
    }

    pthread_mutex_lock(&g_srv.mu);
    if (g_srv.discard_running_state || prefill_aborted || prefill_err) {
        if (did_save) {
            char skv[560]; srv_make_n5_kv_path(saved_sp, skv, sizeof(skv));
            unlink(saved_sp); unlink(skv);
            if (prev_n5p[0]) unlink(prev_n5p);
        }
        n5_state_reset(m);
        n5_sam_reset_session(&g_srv.n5_sam);
        g_srv.n5_mtp.pos = 0;
        g_srv.n5_active_effort[0] = 0;
        g_srv.active_state_id[0] = 0;
    } else if (session_id[0] && m->pos > 0) {
        snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", session_id);
    }
    g_srv.running_state_id[0] = 0;
    g_srv.discard_running_state = 0;
    if (mark_hot_dirty) g_srv.n5_hot_dirty = 1;
    g_srv.last_tok_s = tok_s;
    g_srv.last_active_s = now_s();
    g_srv.busy = 0;
    g_srv.busy_kind = 0;
    int cur_pos = m->pos;
    pthread_mutex_unlock(&g_srv.mu);

    char done_ev[384];
    snprintf(done_ev, sizeof(done_ev),
             "data: {\"done\":true,\"tokens\":%d,\"tok_s\":%.2f,\"pos\":%d,\"mem_avail_mb\":%ld}\n\n",
             generated, tok_s, cur_pos, get_mem_avail_mb());
    send_all(cfd, done_ev, strlen(done_ev));
}

static void srv_handle_chat_sse_inkling2(int cfd, const char *body, char *msg, char *sys_prompt,
                                         const char *session_id, int reset, int think,
                                         int max_tokens, float temp) {
    ik_model_t *m = &g_srv.ik_model;
    if (reset || (session_id[0] && strcmp(g_srv.active_state_id, session_id) != 0)) {
        ik_state_reset(m);
        g_srv.active_state_id[0] = 0;
        if (reset && session_id[0]) srv_unlink_all_session_states(session_id);
    }
    pthread_mutex_unlock(&g_srv.mu);

    int ids_cap = m->max_seq;
    if (ids_cap < 4096) ids_cap = 4096;
    int32_t *ids = (int32_t *)malloc((size_t)ids_cap * sizeof(int32_t));
    int n_ids = 0;

    if (m->pos == 0) {
        ids[n_ids++] = IK_TOK_BOS;
        ids[n_ids++] = IK_TOK_SYSTEM;
        ids[n_ids++] = IK_TOK_TEXT;
        char eff[48];
        snprintf(eff, sizeof(eff), "Thinking effort level: %d", think ? 1 : 0);
        n_ids += ik_tok_encode(&m->tok, eff, ids + n_ids, ids_cap - n_ids - 64);
        if (sys_prompt && sys_prompt[0]) {
            n_ids += ik_tok_encode(&m->tok, "\n\n", ids + n_ids, ids_cap - n_ids - 64);
            n_ids += ik_tok_encode(&m->tok, sys_prompt, ids + n_ids, ids_cap - n_ids - 256);
        }
        ids[n_ids++] = IK_TOK_END_MSG;
    }

    const char *hdelta = json_find_top_val(body, "history_delta");
    if (hdelta && *hdelta == '[') {
        size_t dbuf_cap = 131072;
        char *dbuf = (char *)malloc(dbuf_cap);
        if (dbuf) {
            const char *p = hdelta + 1;
            while (*p && n_ids < ids_cap - 256) {
                p = json_skip_ws(p);
                if (*p == ']' || !*p) break;
                if (*p == ',') { p++; continue; }
                if (*p == '{') {
                    char drole[16] = "user";
                    if (json_get_string(p, "role", drole, sizeof(drole)) <= 0) strcpy(drole, "user");
                    int dlen = json_get_string(p, "content", dbuf, dbuf_cap);
                    if (dlen >= 0 && dbuf[0]) {
                        ids[n_ids++] = (strcmp(drole, "assistant") == 0) ? IK_TOK_MODEL : IK_TOK_USER;
                        ids[n_ids++] = IK_TOK_TEXT;
                        n_ids += ik_tok_encode(&m->tok, dbuf, ids + n_ids, ids_cap - n_ids - 128);
                        ids[n_ids++] = IK_TOK_END_MSG;
                    }
                    p = json_skip_value(p);
                } else {
                    p = json_skip_value(p);
                }
            }
            free(dbuf);
        }
    }

    ids[n_ids++] = IK_TOK_USER;
    ids[n_ids++] = IK_TOK_TEXT;
    n_ids += ik_tok_encode(&m->tok, msg, ids + n_ids, ids_cap - n_ids - 32);
    ids[n_ids++] = IK_TOK_END_MSG;
    ids[n_ids++] = IK_TOK_MODEL;
    ids[n_ids++] = think ? IK_TOK_THINK : IK_TOK_TEXT;

    free(msg);
    free(sys_prompt);

    if (m->pos + n_ids + 32 >= m->max_seq) {
        ik_state_reset(m);
    }

    char pev[128];
    snprintf(pev, sizeof(pev), "data: {\"status\":\"prefill\",\"done\":0,\"total\":%d}\n\n", n_ids);
    send_all(cfd, pev, strlen(pev));

    int aborted = 0;
    ik_pool_set_active(&m->pool, 1);
    for (int i = 0; i < n_ids; i++) {
        if (atomic_load(&g_srv.abort_gen)) { aborted = 1; break; }
        ik_forward_token(m, ids[i], (i == n_ids - 1) ? g_srv.logits : NULL);
        if (((i + 1) & 3) == 0 || i == n_ids - 1) {
            snprintf(pev, sizeof(pev), "data: {\"status\":\"prefill\",\"done\":%d,\"total\":%d}\n\n", i + 1, n_ids);
            send_all(cfd, pev, strlen(pev));
        }
    }
    free(ids);

    int generated = 0;
    double td0 = now_s();
    if (!aborted && !atomic_load(&g_srv.abort_gen)) {
        int in_think = think;
        uint8_t utf_buf[256];
        size_t utf_len = 0;
        int32_t recent[64];
        int n_recent = 0;
        int32_t tok = srv_ik_sample(g_srv.logits, temp, recent, n_recent);

        while (generated < max_tokens) {
            if (tok == IK_TOK_EOS || tok == IK_TOK_END_MSG) break;
            if (tok == IK_TOK_TEXT) {
                if (utf_len > 0) { sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len); utf_len = 0; }
                in_think = 0;
            } else if (tok == IK_TOK_THINK) {
                if (utf_len > 0) { sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len); utf_len = 0; }
                in_think = 1;
            } else if (tok >= 0 && tok <= m->tok.max_id && m->tok.len[tok] > 0) {
                const char *piece = (const char *)(m->tok.blob + m->tok.off[tok]);
                size_t plen = (size_t)m->tok.len[tok];
                if (utf_len + plen >= sizeof(utf_buf)) {
                    sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len);
                    utf_len = 0;
                }
                if (plen < sizeof(utf_buf)) {
                    memcpy(utf_buf + utf_len, piece, plen);
                    utf_len += plen;
                    size_t ok = utf8_complete_prefix(utf_buf, utf_len);
                    if (ok > 0) {
                        sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, ok);
                        if (ok < utf_len) memmove(utf_buf, utf_buf + ok, utf_len - ok);
                        utf_len -= ok;
                    }
                }
            }
            if (n_recent < 64) recent[n_recent++] = tok;
            else { memmove(recent, recent + 1, 63 * sizeof(int32_t)); recent[63] = tok; }
            generated++;
            if (generated >= max_tokens || atomic_load(&g_srv.abort_gen) || m->pos + 2 >= m->max_seq) break;
            ik_forward_token(m, tok, g_srv.logits);
            tok = srv_ik_sample(g_srv.logits, temp, recent, n_recent);
        }
        if (utf_len > 0) sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len);
        if (m->pos + 1 < m->max_seq && !atomic_load(&g_srv.abort_gen)) {
            ik_forward_token(m, IK_TOK_END_MSG, NULL);
        }
    }
    ik_pool_set_active(&m->pool, 0);
    if ((g_ec_save_hot || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u &&
        m->ec.hits + m->ec.misses >= 4096) {
        char hpath[512];
        snprintf(hpath, sizeof(hpath), "%s/hot_%08x.bin", g_srv.state_dir, g_srv.model_fp);
        ik_ec_save_hot_path(&m->ec, hpath, 4096);
    }

    double dt = now_s() - td0;
    double tok_s = (generated > 1 && dt > 0.001) ? ((generated - 1) / dt) : (dt > 0.001 ? generated / dt : 0.0);

    pthread_mutex_lock(&g_srv.mu);
    if (g_srv.discard_running_state) {
        ik_state_reset(m);
        g_srv.active_state_id[0] = 0;
    } else if (session_id[0] && m->pos > 0) {
        snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", session_id);
    }
    g_srv.running_state_id[0] = 0;
    g_srv.discard_running_state = 0;
    g_srv.last_tok_s = tok_s;
    g_srv.last_active_s = now_s();
    g_srv.busy = 0;
    g_srv.busy_kind = 0;
    int cur_pos = m->pos;
    pthread_mutex_unlock(&g_srv.mu);

    char done_ev[384];
    snprintf(done_ev, sizeof(done_ev),
             "data: {\"done\":true,\"tokens\":%d,\"tok_s\":%.2f,\"pos\":%d,\"mem_avail_mb\":%ld,"
             "\"loop_mode\":\"t3\",\"loop_t_avg\":3.00,\"loop_p1\":0,\"loop_p2\":0,\"loop_p3\":%d}\n\n",
             generated, tok_s, cur_pos, get_mem_avail_mb(), generated);
    send_all(cfd, done_ev, strlen(done_ev));
}

#ifndef Q4_MAX_CHAT_IMAGES
#define Q4_MAX_CHAT_IMAGES 4
#endif

/* Zero-copy rgb_path OR base64 RGB24 loader (supports both Pixtral %28 and Qwen4 %32 alignments!) */
static int srv_load_rgb_item(const char *obj, uint8_t **out_buf, int *out_w, int *out_h) {
    int w = (int)json_get_num(obj, "w", 0);
    int h = (int)json_get_num(obj, "h", 0);
    int align_ok = ((w % 28) == 0 && (h % 28) == 0) || ((w % 32) == 0 && (h % 32) == 0);
    if (w < 28 || h < 28 || !align_ok || (size_t)w * (size_t)h > 1024u * 1024u) return -1;
    size_t need_rgb = (size_t)w * (size_t)h * 3u;

    char rpath[512] = {0};
    if (json_get_string(obj, "rgb_path", rpath, sizeof(rpath)) > 0 && rpath[0] == '/' && !strstr(rpath, "..")) {
        FILE *f = fopen(rpath, "rb");
        if (f) {
            uint8_t *buf = (uint8_t *)malloc(need_rgb);
            if (buf && fread(buf, 1, need_rgb, f) == need_rgb) {
                fclose(f);
                *out_buf = buf; *out_w = w; *out_h = h;
                return 0;
            }
            free(buf);
            fclose(f);
        }
    }
    const char *b64 = srv_json_find_str_start(obj, "b64");
    if (b64) {
        uint8_t *buf = (uint8_t *)malloc(need_rgb);
        if (buf) {
            if (srv_b64_decode(b64, buf, need_rgb) == need_rgb) {
                *out_buf = buf; *out_w = w; *out_h = h;
                return 0;
            }
            free(buf);
        }
    }
    return -2;
}

static void handle_vision_prewarm(int cfd, const char *body) {
    uint8_t *raw_imgs[Q4_MAX_CHAT_IMAGES] = {0};
    int raw_w[Q4_MAX_CHAT_IMAGES] = {0}, raw_h[Q4_MAX_CHAT_IMAGES] = {0};
    int n_raw = 0;
    const char *imgs_arr = json_find_top_val(body, "images");
    if (imgs_arr && *imgs_arr == '[') {
        const char *p = imgs_arr + 1;
        while (*p && n_raw < Q4_MAX_CHAT_IMAGES) {
            p = json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                if (srv_load_rgb_item(p, &raw_imgs[n_raw], &raw_w[n_raw], &raw_h[n_raw]) == 0) n_raw++;
                p = json_skip_value(p);
            } else {
                p = json_skip_value(p);
            }
        }
    } else if (srv_load_rgb_item(body, &raw_imgs[0], &raw_w[0], &raw_h[0]) == 0) {
        n_raw = 1;
    }
    if (n_raw == 0) {
        send_json_resp(cfd, 400, "{\"ok\":false,\"error\":\"no_images\"}");
        return;
    }

    pthread_mutex_lock(&g_srv.mu);
    if (g_srv.busy || g_srv.loading) {
        pthread_mutex_unlock(&g_srv.mu);
        for (int i = 0; i < n_raw; i++) free(raw_imgs[i]);
        send_json_resp(cfd, 200, "{\"ok\":false,\"reason\":\"busy\"}");
        return;
    }
    if (!g_srv.loaded || !g_srv.is_nemo5) {
        /* Never trigger an uninterruptible cold 95B model load on image attach; prewarm when already hot! */
        pthread_mutex_unlock(&g_srv.mu);
        for (int i = 0; i < n_raw; i++) free(raw_imgs[i]);
        send_json_resp(cfd, 200, g_srv.loaded ? "{\"ok\":false,\"reason\":\"not_nemo5\"}" : "{\"ok\":false,\"reason\":\"not_loaded\"}");
        return;
    }
    g_srv.busy = 1;
    g_srv.busy_kind = 2; /* low-priority background work: chat/rewind preempts within 1 ViT layer (<50ms)! */
    g_srv.discard_saved_state = 0;
    atomic_store(&g_srv.abort_gen, 0);
    n5_model_t *m = &g_srv.n5_model;
    char vpath[512];
    n5_resolve_asset(m->dir_path, "nemo5_vision_q4.bin", vpath, sizeof(vpath));
    pthread_mutex_unlock(&g_srv.mu);

    double t0 = now_s();
    int encoded = 0, hits = 0;
    if (access(vpath, R_OK) == 0) {
        n5_pool_set_active(&m->pool, 1);
        srv_n5_cdsp_power(m, 1);
        for (int i = 0; i < n_raw && !atomic_load(&g_srv.abort_gen); i++) {
            float *embs = NULL; int hm = 0, wm = 0, vhit = 0;
            if (srv_n5_vis_encode_cached(m, vpath, raw_imgs[i], raw_w[i], raw_h[i], &g_srv.abort_gen, &embs, &hm, &wm, &vhit) == 0) {
                encoded++;
                if (vhit) hits++;
                free(embs);
            }
        }
        srv_n5_cdsp_power(m, 0);
        atomic_store_explicit(&m->pool.active, 0, memory_order_relaxed);
    }
    for (int i = 0; i < n_raw; i++) free(raw_imgs[i]);

    pthread_mutex_lock(&g_srv.mu);
    if (g_srv.discard_saved_state) {
        n5_state_reset(m);
        n5_sam_reset_session(&g_srv.n5_sam);
        g_srv.n5_mtp.pos = 0;
        g_srv.n5_active_effort[0] = 0;
        g_srv.active_state_id[0] = 0;
        g_srv.has_autosave = 0;
        g_srv.discard_saved_state = 0;
        srv_unlink_autosave();
    }
    g_srv.last_active_s = now_s();
    g_srv.busy = 0; g_srv.busy_kind = 0;
    pthread_mutex_unlock(&g_srv.mu);

    char js[192];
    snprintf(js, sizeof(js), "{\"ok\":true,\"encoded\":%d,\"hits\":%d,\"ms\":%.1f}",
             encoded, hits, (now_s() - t0) * 1000.0);
    send_json_resp(cfd, 200, js);
}

static void handle_chat_sse(int cfd, const char *body, size_t body_len) {
    size_t msg_cap = body_len + 64;
    if (msg_cap < 131072) msg_cap = 131072;
    if (msg_cap > 8 * 1024 * 1024) msg_cap = 8 * 1024 * 1024;
    char *msg = (char *)malloc(msg_cap);
    if (!msg || json_get_string(body, "message", msg, msg_cap) < 0) {
        free(msg);
        send_json_resp(cfd, 400, "{\"error\":\"missing message\"}");
        return;
    }
    char *sys_prompt = (char *)malloc(65536);
    if (sys_prompt) {
        if (json_get_string(body, "system", sys_prompt, 65536) < 0) sys_prompt[0] = 0;
    }
    char session_id[64] = {0};
    json_get_string(body, "session_id", session_id, sizeof(session_id));
    char role[16] = "user";
    if (json_get_string(body, "role", role, sizeof(role)) <= 0) strcpy(role, "user");
    int is_tool_role = (strcmp(role, "tool") == 0);

    int think = json_get_bool(body, "think", 0);
    int reset = json_get_bool(body, "reset", 0);
    float temp = (float)json_get_num(body, "temp", 0.6);
    char loop_mode_str[16] = {0};
    int has_loop_mode = (json_get_string(body, "loop_mode", loop_mode_str, sizeof(loop_mode_str)) > 0);
    int loop_ephemeral = json_get_bool(body, "loop_ephemeral", 0);
    char req_model_dir[256] = {0};
    int has_model_dir = (json_get_string(body, "model_dir", req_model_dir, sizeof(req_model_dir)) > 0);
    /* max_tokens <= 0 means unbounded (stopped only by EOS/IM_END, user abort, or KV max_seq) */
    int max_tokens = (int)json_get_num(body, "max_tokens", 0);
    if (max_tokens <= 0 || max_tokens > g_srv.max_seq) max_tokens = g_srv.max_seq;

    /* Optional attached RGB24 images: new "images":[{b64,w,h},...] (up to 4) or legacy single image_b64/w/h */
    uint8_t *raw_imgs[Q4_MAX_CHAT_IMAGES] = {0};
    int raw_w[Q4_MAX_CHAT_IMAGES] = {0};
    int raw_h[Q4_MAX_CHAT_IMAGES] = {0};
    int n_raw_imgs = 0;

    const char *imgs_arr = json_find_top_val(body, "images");
    if (imgs_arr && *imgs_arr == '[') {
        const char *p = imgs_arr + 1;
        while (*p && n_raw_imgs < Q4_MAX_CHAT_IMAGES) {
            p = json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                if (srv_load_rgb_item(p, &raw_imgs[n_raw_imgs], &raw_w[n_raw_imgs], &raw_h[n_raw_imgs]) == 0) {
                    n_raw_imgs++;
                }
                p = json_skip_value(p);
            } else {
                p = json_skip_value(p);
            }
        }
    }
    if (n_raw_imgs == 0) {
        int img_w = (int)json_get_num(body, "image_w", 0);
        int img_h = (int)json_get_num(body, "image_h", 0);
        int align_ok = ((img_w % 28) == 0 && (img_h % 28) == 0) || ((img_w % 32) == 0 && (img_h % 32) == 0);
        if (img_w >= 28 && img_h >= 28 && align_ok && (size_t)img_w * (size_t)img_h <= 1024u * 1024u) {
            const char *b64 = srv_json_find_str_start(body, "image_b64");
            if (b64) {
                size_t need_rgb = (size_t)img_w * (size_t)img_h * 3u;
                uint8_t *buf = (uint8_t *)malloc(need_rgb);
                if (buf) {
                    if (srv_b64_decode(b64, buf, need_rgb) == need_rgb) {
                        raw_imgs[0] = buf;
                        raw_w[0] = img_w;
                        raw_h[0] = img_h;
                        n_raw_imgs = 1;
                    } else {
                        free(buf);
                    }
                }
            }
        }
    }

    #define SRV_FREE_RAW_IMGS() do { \
        for (int _ri = 0; _ri < Q4_MAX_CHAT_IMAGES; _ri++) { free(raw_imgs[_ri]); raw_imgs[_ri] = NULL; } \
        n_raw_imgs = 0; \
    } while (0)

    const char *sse_hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    if (send_all(cfd, sse_hdr, strlen(sse_hdr)) != 0) { free(msg); free(sys_prompt); SRV_FREE_RAW_IMGS(); return; }

    pthread_mutex_lock(&g_srv.mu);
    /* If a background auto-title request is running, abort it and wait briefly instead of failing chat with busy */
    for (int w = 0; g_srv.busy && g_srv.busy_kind == 2 && w < 100; w++) {
        atomic_store(&g_srv.abort_gen, 1);
        pthread_mutex_unlock(&g_srv.mu);
        usleep(20000);
        pthread_mutex_lock(&g_srv.mu);
    }
    if (g_srv.busy) {
        pthread_mutex_unlock(&g_srv.mu);
        free(msg); free(sys_prompt); SRV_FREE_RAW_IMGS();
        const char *eb = "data: {\"error\":\"busy\"}\n\n";
        send_all(cfd, eb, strlen(eb));
        return;
    }
    g_srv.busy = 1;
    g_srv.busy_kind = 1;
    g_srv.oai_n_ids = 0;
    snprintf(g_srv.running_state_id, sizeof(g_srv.running_state_id), "%s", session_id);
    g_srv.discard_running_state = 0;
    atomic_store(&g_srv.abort_gen, 0);

    if (has_model_dir && srv_validate_model_dir(req_model_dir) && strcmp(g_srv.dir, req_model_dir) != 0) {
        srv_unload_locked();
        snprintf(g_srv.dir, sizeof(g_srv.dir), "%s", req_model_dir);
        srv_pick_available_dense_locked();
        g_srv.model_fp = srv_compute_model_fp(g_srv.dir);
        g_srv.has_autosave = 0;
        g_srv.active_state_id[0] = 0;
        srv_unlink_autosave();
        HEXA_LOG("[HEXA-SRV] Chat switched model dir -> %s (fp=0x%08x)", g_srv.dir, g_srv.model_fp);
    }

    if (!g_srv.loaded) {
        const char *ev = "data: {\"status\":\"loading\"}\n\n";
        send_all(cfd, ev, strlen(ev));
        if (srv_ensure_loaded_locked() != 0) {
            g_srv.busy = 0;
            g_srv.busy_kind = 0;
            g_srv.running_state_id[0] = 0;
            g_srv.discard_running_state = 0;
            pthread_mutex_unlock(&g_srv.mu);
            free(msg); free(sys_prompt); SRV_FREE_RAW_IMGS();
            const char *eb = "data: {\"error\":\"load_failed\"}\n\n";
            send_all(cfd, eb, strlen(eb));
            return;
        }
    }
    if (g_srv.is_nemo5) {
        srv_handle_chat_sse_nemo5(cfd, body, msg, sys_prompt, session_id, role, reset, think, max_tokens, temp,
                                  raw_imgs, raw_w, raw_h, n_raw_imgs);
        return;
    }
    if (g_srv.is_inkling2) {
        SRV_FREE_RAW_IMGS();
        srv_handle_chat_sse_inkling2(cfd, body, msg, sys_prompt, session_id, reset, think, max_tokens, temp);
        return;
    }
    q4_model_t *m = &g_srv.model;
    srv_council_clear_locked();
    m->lm_topk_hint = Q4_LM_TOPK;
    if (reset) {
        q4_state_reset(&m->state, m->layers);
        q4_gdn_mark_host_dirty(m);
        q4_mtp_reset(&g_srv.mtp);
        g_srv.has_autosave = 0;
        g_srv.active_state_id[0] = 0;
        srv_unlink_autosave();
        if (session_id[0]) {
            srv_unlink_all_session_states(session_id);
        }
    } else if (session_id[0] && (m->state.pos == 0 || strcmp(g_srv.active_state_id, session_id) != 0)) {
        char sp[512];
        if (srv_make_state_path(session_id, sp, sizeof(sp)) == 0 &&
            srv_state_load_file(m, &g_srv.mtp, sp) == 0) {
            snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", session_id);
            g_srv.has_autosave = 0;
            HEXA_LOG("[HEXA-SRV] Auto-loaded session checkpoint %s (pos=%d)", session_id, m->state.pos);
        } else {
            /* Checkpoint missing, corrupt, or from a different model: never keep stale KV or active_state_id */
            if (m->state.pos > 0) {
                q4_state_reset(&m->state, m->layers);
                q4_gdn_mark_host_dirty(m);
                q4_mtp_reset(&g_srv.mtp);
            }
            g_srv.active_state_id[0] = 0;
        }
    } else if (g_srv.has_autosave && m->state.pos == 0) {
        /* Seamlessly restore KV/DeltaNet state auto-saved before 5-min idle RAM unload! */
        char ap[512];
        if (srv_make_state_path("autosave", ap, sizeof(ap)) == 0 &&
            srv_state_load_file(m, &g_srv.mtp, ap) == 0) {
            HEXA_LOG("[HEXA-SRV] Auto-restored idle checkpoint (pos=%d)", m->state.pos);
        }
        g_srv.has_autosave = 0;
    }

    int need_turn_sep = (m->state.pos > 0);
    int want_sys = (!need_turn_sep && ((!think) || (sys_prompt && sys_prompt[0] != 0)));
    int had_prev_turn = (!is_tool_role && !reset && m->state.pos > 0);
    int req_lm = has_loop_mode ? q4_loop_mode_parse(loop_mode_str) : g_srv.loop_mode;
    if (has_loop_mode && !loop_ephemeral) {
        g_srv.loop_mode = req_lm;
    }
    if (m->loop.loaded) {
        m->loop.mode = req_lm;
        m->loop.prompt_tail_w = 1;
        m->loop.stat_tokens = m->loop.stat_p1 = m->loop.stat_p2 = m->loop.stat_p3 = 0;
        m->loop.stat_sidecar_s = 0.0;
    }
    atomic_store(&g_srv.force_answer, 0);
    srv_q4_apply_profile_tunables_locked();
    pthread_mutex_unlock(&g_srv.mu);
    srv_q4_cdsp_power_mode(m, srv_q4_pick_prefill_pwr());

    /* Ensure pre-turn checkpoint exists on disk for Turn 2+ (before mutating KV), and clear stale .prev on Turn 1.
     * Actual rotation happens atomically via rename(sp, prev_sp) inside srv_state_save_file_ex (SELinux-safe, 0 B copy). */
    if (session_id[0] && !is_tool_role && !atomic_load(&g_srv.abort_gen)) {
        char sp[512], prev_sp[540];
        if (srv_make_state_path(session_id, sp, sizeof(sp)) == 0) {
            srv_make_prev_state_path(sp, prev_sp, sizeof(prev_sp));
            if (!had_prev_turn) {
                unlink(prev_sp);
            } else if (access(sp, R_OK) != 0) {
                srv_state_save_file(m, &g_srv.mtp, sp, NULL);
            }
        }
    }

    /* Apply cached or newly-prefilled system prompt at pos == 0 (keeps need_turn_sep == 0!) */
    if (want_sys && !atomic_load(&g_srv.abort_gen)) {
        srv_apply_system_prompt(m, sys_prompt, think);
    }
    free(sys_prompt);
    sys_prompt = NULL;

    /* Optional on-demand Multi-Image Vision Encoding (single mmap of qwen4_vision.bin for 1..4 images!) */
    float *vis_embs[Q4_MAX_CHAT_IMAGES] = {0};
    q4_vis_inject_t vis_inj[Q4_MAX_CHAT_IMAGES];
    memset(vis_inj, 0, sizeof(vis_inj));
    int n_vis_imgs = 0;
    if (n_raw_imgs > 0 && !atomic_load(&g_srv.abort_gen)) {
        const char *vev = "data: {\"status\":\"vision\"}\n\n";
        send_all(cfd, vev, strlen(vev));
        char vpath[512];
        q4_resolve_file(g_srv.dir, "qwen4_vision.bin", vpath, sizeof(vpath));
        q4_vis_img_in_t vin[Q4_MAX_CHAT_IMAGES];
        int vcounts[Q4_MAX_CHAT_IMAGES] = {0};
        int vghs[Q4_MAX_CHAT_IMAGES] = {0};
        int vgws[Q4_MAX_CHAT_IMAGES] = {0};
        int n_q4_imgs = 0;
        for (int i = 0; i < n_raw_imgs; i++) {
            if (raw_w[i] >= 32 && raw_h[i] >= 32 && (raw_w[i] % 32) == 0 && (raw_h[i] % 32) == 0) {
                vin[n_q4_imgs].rgb = raw_imgs[i];
                vin[n_q4_imgs].w   = raw_w[i];
                vin[n_q4_imgs].h   = raw_h[i];
                n_q4_imgs++;
            }
        }
        int enc = (n_q4_imgs > 0) ? q4_vision_encode_rgb_multi(&m->pool, vpath, vin, n_q4_imgs, vis_embs, vcounts, vghs, vgws) : 0;
        SRV_FREE_RAW_IMGS();
        if (enc == n_raw_imgs || enc > 0) {
            for (int i = 0; i < enc; i++) {
                if (vcounts[i] > 0 && vis_embs[i]) {
                    vis_inj[n_vis_imgs].emb   = vis_embs[i];
                    vis_inj[n_vis_imgs].n_vis = vcounts[i];
                    vis_inj[n_vis_imgs].gh    = vghs[i];
                    vis_inj[n_vis_imgs].gw    = vgws[i];
                    n_vis_imgs++;
                }
            }
        } else {
            HEXA_LOG("[HEXA-SRV] Vision encode failed (rc=%d, path=%s)", enc, vpath);
        }
    }
    SRV_FREE_RAW_IMGS();
    #undef SRV_FREE_RAW_IMGS

    #define SRV_FREE_VIS_EMBS() do { \
        for (int _vi = 0; _vi < Q4_MAX_CHAT_IMAGES; _vi++) { free(vis_embs[_vi]); vis_embs[_vi] = NULL; } \
    } while (0)

    /* Build prompt tokens (multi-turn, optional history_delta for cloud->local handoff, & native tool role) */
    int ids_cap = m->state.max_seq;
    if (ids_cap < 4096) ids_cap = 4096;
    int32_t *ids = (int32_t *)malloc((size_t)ids_cap * sizeof(int32_t));
    int n_ids = 0;

    const char *hdelta = (!is_tool_role) ? json_find_top_val(body, "history_delta") : NULL;
    if (hdelta && *hdelta == '[') {
        size_t dbuf_cap = 262144;
        char *dbuf = (char *)malloc(dbuf_cap);
        if (dbuf) {
            const char *p = hdelta + 1;
            int n_delta_turns = 0;
            while (*p && n_ids < ids_cap - 512) {
                p = json_skip_ws(p);
                if (*p == ']' || !*p) break;
                if (*p == ',') { p++; continue; }
                if (*p == '{') {
                    char drole[16] = "user";
                    if (json_get_string(p, "role", drole, sizeof(drole)) <= 0) strcpy(drole, "user");
                    int dlen = json_get_string(p, "content", dbuf, dbuf_cap);
                    if (dlen >= 0 && dbuf[0] != 0) {
                        if (need_turn_sep && n_ids < ids_cap - 256) {
                            ids[n_ids++] = Q4_TOK_IM_END;
                            n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 128);
                            need_turn_sep = 0;
                        }
                        if (n_ids < ids_cap - 256) {
                            ids[n_ids++] = Q4_TOK_IM_START;
                            if (strcmp(drole, "assistant") == 0) {
                                n_ids += q4_tok_encode(&m->tok, "assistant\n", ids + n_ids, ids_cap - n_ids - 128);
                                if (n_ids + 2 < ids_cap - 128) {
                                    ids[n_ids++] = Q4_TOK_THINK_S;
                                    ids[n_ids++] = Q4_TOK_THINK_E;
                                }
                                n_ids += q4_tok_encode(&m->tok, dbuf, ids + n_ids, ids_cap - n_ids - 128);
                            } else {
                                int d_is_tool = (strcmp(drole, "tool") == 0);
                                n_ids += q4_tok_encode(&m->tok, d_is_tool ? "tool\n" : "user\n",
                                                       ids + n_ids, ids_cap - n_ids - 128);
                                n_ids += q4_tok_encode(&m->tok, dbuf, ids + n_ids, ids_cap - n_ids - 128);
                                if (d_is_tool) {
                                    n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 128);
                                }
                            }
                            if (n_ids < ids_cap - 64) {
                                ids[n_ids++] = Q4_TOK_IM_END;
                                n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 32);
                            }
                            n_delta_turns++;
                        }
                    }
                    p = json_skip_value(p);
                } else {
                    p = json_skip_value(p);
                }
            }
            if (n_delta_turns > 0) {
                HEXA_LOG("[HEXA-SRV] Injected %d history_delta turn(s) (%d tokens)", n_delta_turns, n_ids);
            }
            free(dbuf);
        }
    }

    if (need_turn_sep && n_ids < ids_cap - 64) {
        ids[n_ids++] = Q4_TOK_IM_END;
        n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 32);
    }
    ids[n_ids++] = Q4_TOK_IM_START;
    n_ids += q4_tok_encode(&m->tok, is_tool_role ? "tool\n" : "user\n", ids + n_ids, ids_cap - n_ids);
    if (!is_tool_role && n_vis_imgs > 0) {
        int active_vis = 0;
        for (int vi = 0; vi < n_vis_imgs; vi++) {
            if (n_ids + vis_inj[vi].n_vis + 4 >= ids_cap - 128) break;
            ids[n_ids++] = Q4_TOK_VIS_START;
            vis_inj[vi].start_idx = n_ids;
            for (int v = 0; v < vis_inj[vi].n_vis; v++) ids[n_ids++] = Q4_TOK_IMAGE_PAD;
            ids[n_ids++] = Q4_TOK_VIS_END;
            active_vis++;
        }
        n_vis_imgs = active_vis;
    } else {
        n_vis_imgs = 0;
    }
    n_ids += q4_tok_encode(&m->tok, msg, ids + n_ids, ids_cap - n_ids);
    free(msg);
    if (is_tool_role) {
        /* encoding_qwen4.py: <|im_start|>tool\n{content}\n<|im_end|>\n */
        n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids);
    }
    ids[n_ids++] = Q4_TOK_IM_END;
    n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids);
    ids[n_ids++] = Q4_TOK_IM_START;
    n_ids += q4_tok_encode(&m->tok, "assistant\n", ids + n_ids, ids_cap - n_ids);
    /* encoding_qwen4.py: tight <think> (or <think></think> when off), deliberately no padding newline */
    ids[n_ids++] = Q4_TOK_THINK_S;
    if (!think) {
        ids[n_ids++] = Q4_TOK_THINK_E;
    }

    if (m->state.pos + n_ids + 64 >= m->state.max_seq) {
        q4_state_reset(&m->state, m->layers);
        q4_gdn_mark_host_dirty(m);
        q4_mtp_reset(&g_srv.mtp);
    }
    /* F2a: Proactive 64 MiB step Tier-2 Host-RAM shrink whenever MemAvail drops below LMK floor (zero fastrpc_munmap!) */
    long t2_floor = g_srv.standalone_npu ? 950 : 750;
    while (m->experts.n_t2_chunks > 0 && get_mem_avail_mb() < t2_floor) {
        expert_cache_shrink_tier2(&m->experts, m->experts.n_t2_chunks - 1);
    }
    /* MTP works at ANY prompt length (up to 32K) using <= 16 MB tail-512 seeding + 4K ring-buffer! */
    int prefill_start_pos = m->state.pos;
    int use_mtp = (g_srv.mtp_wanted && g_srv.mtp.enabled);
    int mtp_contiguous = (use_mtp && !g_srv.mtp.sam_only && g_srv.mtp.pos == prefill_start_pos && n_ids <= Q4_MTP_TAIL_SEED);
    int n_tail = (n_ids < Q4_MTP_TAIL_SEED) ? n_ids : Q4_MTP_TAIL_SEED;
    int tail_start = n_ids - n_tail;

    /* Fast Batched / Layer-Outer Macro Prefill with live SSE progress */
    cpu_pool_set_active(&m->pool, 1);
    char pev[128];
    snprintf(pev, sizeof(pev), "data: {\"status\":\"prefill\",\"done\":0,\"total\":%d}\n\n", n_ids);
    send_all(cfd, pev, strlen(pev));
    int need_all_h = (use_mtp && !g_srv.mtp.sam_only);
    float *all_H = need_all_h ? (float *)malloc((size_t)n_tail * Q4_CD * sizeof(float)) : NULL;
    if (need_all_h && !all_H) use_mtp = 0;
    q4_prefill_chunked_vis_multi_ex(m, ids, n_ids, n_vis_imgs > 0 ? vis_inj : NULL, n_vis_imgs,
                                    g_srv.logits, all_H, n_tail,
                                    &g_srv.abort_gen,
                                    (n_ids > Q4_MAX_BATCH) ? srv_prefill_progress_cb : NULL,
                                    (void *)(intptr_t)cfd);

    int32_t recent[64];
    int n_recent = 0;
    int in_think = think;
    int in_tool_call = 0;
    uint8_t utf_buf[64];
    size_t utf_len = 0;
    int generated = 0;
    int last_pwr_gen = 0;
    double td0 = now_s();
    srv_q4_cdsp_power_mode(m, srv_q4_pick_decode_pwr());

    if (!atomic_load(&g_srv.abort_gen)) {
        int32_t tok = srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
        if (use_mtp && tok != Q4_TOK_EOS && tok != Q4_TOK_IM_END) {
            if (!mtp_contiguous) {
                q4_mtp_reset(&g_srv.mtp);
                g_srv.mtp.pos     = prefill_start_pos + tail_start;
                g_srv.mtp.kv_base = g_srv.mtp.pos;
                g_srv.mtp.kv_len  = 0;
            }
            mtp_seed_from_tail_vis_multi_ex(m, &g_srv.mtp, ids, n_ids, tail_start,
                                            n_vis_imgs > 0 ? vis_inj : NULL, n_vis_imgs,
                                            all_H, tok, g_srv.logits, (temp > 0.01f) ? 1 : 0);
        }
        SRV_FREE_VIS_EMBS();
        free(all_H); all_H = NULL;
        free(ids);   ids   = NULL;

        /* Helper macro to emit one decoded token over UTF-8-safe SSE (separating think, text, and tool_call) */
        #define SRV_EMIT_TOKEN(TK) do { \
            int32_t _t = (TK); \
            if (_t == Q4_TOK_EOS || _t == Q4_TOK_IM_END) { stop_gen = 1; break; } \
            if (_t == Q4_TOK_THINK_E) { \
                if (utf_len > 0) { sse_send_text_event(cfd, "think", utf_buf, utf_len); utf_len = 0; } \
                in_think = 0; \
            } else if (_t == Q4_TOK_TOOL_CALL_S) { \
                if (utf_len > 0) { sse_send_text_event(cfd, in_think ? "think" : "t", utf_buf, utf_len); utf_len = 0; } \
                in_tool_call = 1; \
            } else if (_t == Q4_TOK_TOOL_CALL_E) { \
                if (utf_len > 0) { sse_send_text_event(cfd, "tc", utf_buf, utf_len); utf_len = 0; } \
                send_all(cfd, "data: {\"tc_end\":true}\n\n", 23); \
                in_tool_call = 0; \
            } else if (_t != Q4_TOK_THINK_S) { \
                uint16_t _blen = 0; \
                const uint8_t *_bs = q4_tok_decode(&m->tok, _t, &_blen); \
                if (utf_len + _blen <= sizeof(utf_buf)) { \
                    memcpy(utf_buf + utf_len, _bs, _blen); \
                    utf_len += _blen; \
                    size_t _ok = utf8_complete_prefix(utf_buf, utf_len); \
                    if (_ok > 0) { \
                        const char *_fld = in_tool_call ? "tc" : (in_think ? "think" : "t"); \
                        if (sse_send_text_event(cfd, _fld, utf_buf, _ok) != 0) { stop_gen = 1; break; } \
                        if (_ok < utf_len) memmove(utf_buf, utf_buf + _ok, utf_len - _ok); \
                        utf_len -= _ok; \
                    } \
                } \
            } \
            if (n_recent < 64) recent[n_recent++] = _t; \
            else { memmove(recent, recent + 1, 63 * sizeof(int32_t)); recent[63] = _t; } \
            generated++; \
        } while (0)

        int stop_gen = 0;
        SRV_EMIT_TOKEN(tok);

        if (use_mtp && !stop_gen) {
            float eff_margin = 0.0f, eff_k2_m1 = 0.0f, eff_k2_m2 = 0.0f, eff_k3_m1 = 0.0f, eff_k3_m3 = 0.0f;
            mtp_eff_thresholds_ex(m, &g_srv.mtp, &eff_margin, &eff_k2_m1, &eff_k2_m2, &eff_k3_m1, &eff_k3_m3);
            const int use_rej = (temp > 0.01f);
            const int is_loop = (m->loop.loaded && m->loop.mode != Q4_LOOP_OFF);
            uint64_t rng = srv_rng_init((uint64_t)(uintptr_t)&rng ^ (uint64_t)m->state.pos);
            srv_dist_t seed_q;
            memset(&seed_q, 0, sizeof(seed_q));
            int has_seed_q = 0;

            /* F1a Lossless Dynamic K=0 / K=1 / K=2 / K=3 Speculative Decoding (SAM + MTP; greedy & Leviathan!) */
            while (!stop_gen && generated < max_tokens) {
                if (atomic_load(&g_srv.abort_gen) || m->state.pos + 6 >= m->state.max_seq) break;
                if (generated - last_pwr_gen >= 16) {
                    last_pwr_gen = generated;
                    srv_q4_cdsp_power_mode(m, srv_q4_pick_decode_pwr());
                }

                /* Live "Hemen Cevapla" steering: inject </think> immediately while keeping thought context! */
                if (in_think && atomic_exchange(&g_srv.force_answer, 0) != 0) {
                    q4_forward_token_h(m, tok, g_srv.logits, g_srv.verify_H, 0);
                    tok = Q4_TOK_THINK_E;
                    /* MTP pairs (token_{P+1}, H_P): feed </think> AFTER updating tok! */
                    mtp_forward_tokens(m, &g_srv.mtp, &tok, g_srv.verify_H, 1, NULL, NULL);
                    SRV_EMIT_TOKEN(tok);
                    if (g_srv.mtp.sam.enabled) q4_sam_push(&g_srv.mtp.sam, tok);
                    g_srv.mtp.sam_pending = 0;
                    g_srv.mtp.has_seed = 0;
                    g_srv.mtp.has_seed_x = 0;
                    has_seed_q = 0;
                    continue;
                }

                int32_t drafts[Q4_MTP_MAX_SNAPS];
                srv_dist_t draft_q[Q4_MTP_MAX_SNAPS];
                int K = 0;
                int used_sam = 0;
                int used_self = 0;

                if (g_srv.mtp.sam.enabled && g_srv.mtp.sam_pending > 0 && generated + 1 < max_tokens) {
                    int use_k = g_srv.mtp.sam_pending;
                    if (use_k > g_srv.mtp.snaps.n_snaps) use_k = g_srv.mtp.snaps.n_snaps;
                    int rem_d = max_tokens - generated - 1;
                    if (use_k > rem_d) use_k = rem_d;
                    if (use_k > 0) {
                        for (int i = 0; i < use_k; i++) {
                            drafts[i] = g_srv.mtp.sam_drafts[i];
                            if (use_rej) {
                                draft_q[i].n = 1;
                                draft_q[i].ids[0] = drafts[i];
                                draft_q[i].probs[0] = 1.0f;
                            }
                        }
                        K = use_k;
                        used_sam = 1;
                        g_srv.mtp.sam_pending = 0;
                        g_srv.mtp.has_seed = 0;
                        g_srv.mtp.round_appended = 0;
                    }
                }

                if (!used_sam && q4_self_spec_enabled(m, &g_srv.mtp) &&
                    generated + 1 < max_tokens &&
                    !(in_think && atomic_load(&g_srv.force_answer))) {
                    int k_self_max = max_tokens - generated - 1;
                    if (k_self_max > 2) k_self_max = 2;
                    if (k_self_max > g_srv.mtp.snaps.n_snaps) k_self_max = g_srv.mtp.snaps.n_snaps;
                    if (k_self_max >= 1) {
                        srv_q4_self_sample_ctx_t sctx;
                        sctx.temp = temp;
                        sctx.rng  = &rng;
                        if (use_rej) {
                            if (n_recent > 0) memcpy(sctx.rec[0], recent, (size_t)n_recent * sizeof(int32_t));
                            sctx.n_rec[0] = n_recent;
                        }
                        int ks = q4_self_spec_draft_k(m, &g_srv.mtp, tok, k_self_max, drafts,
                                                      use_rej ? srv_q4_self_sample_cb : NULL,
                                                      use_rej ? &sctx : NULL);
                        if (ks > 0) {
                            if (use_rej) {
                                for (int i = 0; i < ks; i++) draft_q[i] = sctx.draft_q[i];
                            }
                            K = ks;
                            used_self = 1;
                            g_srv.mtp.has_seed = 0;
                            g_srv.mtp.round_appended = 0;
                        }
                    }
                }

                if (!used_sam && !used_self) {
                    /* Lazy seed_q computation: reuse cached mtp->seed_x (no double hc_collapse!) */
                    if (use_rej && !has_seed_q && !g_srv.mtp.sam_only) {
                        if (g_srv.mtp.has_seed || g_srv.mtp.has_seed_x) {
                            q4_top_ent_t dt0[Q4_LM_TOPK];
                            if (g_srv.mtp.has_seed_x) {
                                mtp_draft_top48(m, &g_srv.mtp, g_srv.mtp.seed_x, g_srv.logits, dt0);
                            } else {
                                float Hn_s0[Q4_CD], x_s0[Q4_D];
                                hc_collapse(m, &g_srv.mtp.final_hc, g_srv.mtp.seed_H, Hn_s0, x_s0, NULL);
                                mtp_draft_top48(m, &g_srv.mtp, x_s0, g_srv.logits, dt0);
                            }
                            srv_build_dist_top48(dt0, temp, recent, n_recent, &seed_q);
                            if (seed_q.n > 0) {
                                g_srv.mtp.seed_tok    = srv_dist_sample(&seed_q, &rng);
                                g_srv.mtp.seed_margin = dt0[0].val - dt0[1].val;
                                g_srv.mtp.has_seed    = 1;
                                has_seed_q = 1;
                            }
                        }
                        if (!has_seed_q) {
                            seed_q.ids[0] = g_srv.mtp.seed_tok;
                            seed_q.probs[0] = 1.0f;
                            seed_q.n = 1;
                            has_seed_q = 1;
                        }
                    }
                    /* K=0 gate: greedy uses logit margin; stochastic Leviathan uses top-2 probability mass */
                    int skip_to_k0 = 0;
                    if (g_srv.mtp.sam_only || !g_srv.mtp.has_seed) {
                        skip_to_k0 = 1;
                    } else if (use_rej) {
                        float q_top2 = (seed_q.n > 0 ? seed_q.probs[0] : 0.0f)
                                     + (seed_q.n > 1 ? seed_q.probs[1] : 0.0f);
                        skip_to_k0 = (q_top2 < (is_loop ? 0.55f : 0.35f));
                    } else {
                        skip_to_k0 = (eff_margin > 0.0f && g_srv.mtp.seed_margin < eff_margin);
                    }
                    if (skip_to_k0) {
                        q4_forward_token_h(m, tok, g_srv.logits, g_srv.verify_H, 0);
                        int32_t next_t;
                        if (use_rej) {
                            srv_dist_t p0;
                            srv_build_dist_from_model(m, 0, g_srv.logits, temp, recent, n_recent, &p0);
                            next_t = (p0.n > 0) ? srv_dist_sample(&p0, &rng)
                                                : srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
                        } else {
                            next_t = srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
                        }
                        SRV_EMIT_TOKEN(next_t);
                        tok = next_t;
                        int n_next_sam = 0;
                        int can_cont = (!stop_gen && generated < max_tokens && !atomic_load(&g_srv.abort_gen)
                                        && !(in_think && atomic_load(&g_srv.force_answer)));
                        int need_seed = (can_cont && !g_srv.mtp.sam_only);
                        if (g_srv.mtp.sam.enabled) {
                            q4_sam_push(&g_srv.mtp.sam, next_t);
                            if ((g_srv.mtp.sam_only || g_srv.mtp.sam.streak >= 1) && can_cont) {
                                n_next_sam = q4_sam_draft(&g_srv.mtp.sam, g_srv.mtp.sam_drafts, g_srv.mtp.snaps.n_snaps);
                            }
                        }
                        if (n_next_sam > 0 || g_srv.mtp.sam_only) {
                            mtp_forward_tokens(m, &g_srv.mtp, &next_t, g_srv.verify_H, 1, NULL, NULL);
                            g_srv.mtp.sam_pending = n_next_sam;
                            g_srv.mtp.has_seed = 0;
                            has_seed_q = 0;
                        } else {
                            float x_seed[Q4_D];
                            mtp_forward_tokens(m, &g_srv.mtp, &next_t, g_srv.verify_H, 1,
                                               need_seed ? x_seed : NULL, g_srv.mtp.seed_H);
                            g_srv.mtp.sam_pending = 0;
                            g_srv.mtp.has_seed = 0;
                            has_seed_q = 0;
                            if (need_seed) {
                                if (use_rej) {
                                    q4_top_ent_t dt0[Q4_LM_TOPK];
                                    mtp_draft_top48(m, &g_srv.mtp, x_seed, g_srv.logits, dt0);
                                    srv_build_dist_top48(dt0, temp, recent, n_recent, &seed_q);
                                    if (seed_q.n > 0) {
                                        g_srv.mtp.seed_tok    = srv_dist_sample(&seed_q, &rng);
                                        g_srv.mtp.seed_margin = dt0[0].val - dt0[1].val;
                                    } else if (dt0[0].id >= 0) {
                                        g_srv.mtp.seed_tok    = dt0[0].id;
                                        g_srv.mtp.seed_margin = dt0[0].val - dt0[1].val;
                                        seed_q.ids[0] = dt0[0].id; seed_q.probs[0] = 1.0f; seed_q.n = 1;
                                    } else {
                                        mtp_draft_argmax(m, &g_srv.mtp, x_seed, g_srv.logits, &g_srv.mtp.seed_tok, &g_srv.mtp.seed_margin);
                                        seed_q.ids[0] = g_srv.mtp.seed_tok; seed_q.probs[0] = 1.0f; seed_q.n = 1;
                                    }
                                    has_seed_q = 1;
                                } else {
                                    mtp_draft_argmax(m, &g_srv.mtp, x_seed, g_srv.logits, &g_srv.mtp.seed_tok, &g_srv.mtp.seed_margin);
                                }
                                g_srv.mtp.has_seed = 1;
                                if (g_srv.mtp.sam.enabled) {
                                    int32_t cd[Q4_MTP_MAX_SNAPS];
                                    int nc = q4_sam_draft(&g_srv.mtp.sam, cd, g_srv.mtp.snaps.n_snaps);
                                    if (nc >= 2 && cd[0] == g_srv.mtp.seed_tok) {
                                        for (int i = 0; i < nc; i++) g_srv.mtp.sam_drafts[i] = cd[i];
                                        g_srv.mtp.sam_pending = nc;
                                    }
                                }
                            }
                        }
                        g_srv.mtp.skipped_rounds++;
                        continue;
                    }

                    drafts[0] = g_srv.mtp.seed_tok;
                    if (use_rej) draft_q[0] = seed_q;
                    K = 1;
                    g_srv.mtp.round_appended = 0;

                    int try_k2 = 0;
                    float qd0 = 0.0f;
                    if (g_srv.mtp.snaps.n_snaps >= 2 &&
                        drafts[0] != Q4_TOK_EOS && drafts[0] != Q4_TOK_IM_END &&
                        drafts[0] != Q4_TOK_THINK_E && drafts[0] != Q4_TOK_TOOL_CALL_E &&
                        generated + 2 < max_tokens) {
                        if (use_rej) {
                            qd0 = srv_dist_prob(&draft_q[0], drafts[0]);
                            try_k2 = (qd0 >= (is_loop ? 0.65f : 0.45f));
                        } else {
                            try_k2 = (eff_k2_m1 > 0.0f && g_srv.mtp.seed_margin >= eff_k2_m1);
                        }
                    }
                    if (try_k2) {
                        float x_d1[Q4_D], h_d1[Q4_CD];
                        mtp_forward_tokens(m, &g_srv.mtp, &drafts[0], g_srv.mtp.seed_H, 1, x_d1, h_d1);
                        g_srv.mtp.round_appended = 1;
                        int keep_k2 = 0;
                        int32_t d1 = 0;
                        float qd1 = 0.0f;
                        int32_t rec1[64];
                        int n_rec1 = 0;
                        if (use_rej) {
                            q4_top_ent_t dt1[Q4_LM_TOPK];
                            srv_recent_with_tok(recent, n_recent, drafts[0], rec1, &n_rec1);
                            mtp_draft_top48(m, &g_srv.mtp, x_d1, g_srv.logits, dt1);
                            srv_build_dist_top48(dt1, temp, rec1, n_rec1, &draft_q[1]);
                            if (draft_q[1].n > 0) {
                                d1 = srv_dist_sample(&draft_q[1], &rng);
                                qd1 = srv_dist_prob(&draft_q[1], d1);
                                keep_k2 = (qd1 >= (is_loop ? 0.55f : 0.35f));
                            }
                        } else {
                            float m1 = 0.0f;
                            mtp_draft_argmax(m, &g_srv.mtp, x_d1, g_srv.logits, &d1, &m1);
                            keep_k2 = (m1 >= eff_k2_m2);
                        }
                        if (keep_k2) {
                            drafts[1] = d1;
                            K = 2;
                            int try_k3 = 0;
                            if (g_srv.mtp.snaps.n_snaps >= 3 &&
                                drafts[1] != Q4_TOK_EOS && drafts[1] != Q4_TOK_IM_END &&
                                drafts[1] != Q4_TOK_THINK_E && drafts[1] != Q4_TOK_TOOL_CALL_E &&
                                generated + 3 < max_tokens) {
                                if (use_rej) {
                                    try_k3 = mtp_should_try_k3_prob(m, &g_srv.mtp, qd0, qd1);
                                } else {
                                    try_k3 = (eff_k3_m1 > 0.0f && g_srv.mtp.seed_margin >= eff_k3_m1);
                                }
                            }
                            if (try_k3) {
                                float x_d2[Q4_D], h_d2[Q4_CD];
                                mtp_forward_tokens(m, &g_srv.mtp, &drafts[1], h_d1, 1, x_d2, h_d2);
                                g_srv.mtp.round_appended = 2;
                                int keep_k3 = 0;
                                int32_t d2 = 0;
                                if (use_rej) {
                                    q4_top_ent_t dt2[Q4_LM_TOPK];
                                    int32_t rec2[64];
                                    int n_rec2 = 0;
                                    srv_recent_with_tok(rec1, n_rec1, drafts[1], rec2, &n_rec2);
                                    mtp_draft_top48(m, &g_srv.mtp, x_d2, g_srv.logits, dt2);
                                    srv_build_dist_top48(dt2, temp, rec2, n_rec2, &draft_q[2]);
                                    if (draft_q[2].n > 0) {
                                        d2 = srv_dist_sample(&draft_q[2], &rng);
                                        float qd2 = srv_dist_prob(&draft_q[2], d2);
                                        float thr3 = (is_loop ? 0.58f : 0.40f) * mtp_ema_thr_scale(&g_srv.mtp);
                                        if (thr3 < 0.25f) thr3 = 0.25f;
                                        if (thr3 > 0.85f) thr3 = 0.85f;
                                        keep_k3 = (qd2 >= thr3);
                                    }
                                } else {
                                    float m2 = 0.0f;
                                    mtp_draft_argmax(m, &g_srv.mtp, x_d2, g_srv.logits, &d2, &m2);
                                    keep_k3 = (eff_k3_m3 > 0.0f && m2 >= eff_k3_m3);
                                }
                                if (keep_k3) {
                                    drafts[2] = d2;
                                    K = 3;
                                } else {
                                    g_srv.mtp.pos--;
                                    int rel_end = g_srv.mtp.pos - g_srv.mtp.kv_base;
                                    if (rel_end < 0) rel_end = 0;
                                    if (g_srv.mtp.kv_len < Q4_MTP_RING_CAP) g_srv.mtp.kv_len = rel_end;
                                    g_srv.mtp.round_appended = 1;
                                }
                            }
                        } else {
                            g_srv.mtp.pos--;
                            int rel_end = g_srv.mtp.pos - g_srv.mtp.kv_base;
                            if (rel_end < 0) rel_end = 0;
                            if (g_srv.mtp.kv_len < Q4_MTP_RING_CAP) g_srv.mtp.kv_len = rel_end;
                            g_srv.mtp.round_appended = 0;
                        }
                    }
                }

                int32_t vtoks[Q4_MTP_MAX_SNAPS + 1];
                vtoks[0] = tok;
                for (int k = 0; k < K; k++) vtoks[k + 1] = drafts[k];
                int start_pos = m->state.pos;

                q4_forward_batch(m, vtoks, K + 1, g_srv.logits, 1, g_srv.verify_H, &g_srv.mtp.snaps);

                int accepted = 0;
                int32_t bonus_tok = 0;
                int early_stop = 0;
                for (int k = 0; k < K; k++) {
                    int is_acc = 0;
                    int32_t fallback_tok = 0;
                    if (use_rej) {
                        srv_dist_t p_dist;
                        srv_build_dist_from_model(m, k, g_srv.logits + (size_t)k * Q4_VOCAB, temp, recent, n_recent, &p_dist);
                        float pd = srv_dist_prob(&p_dist, drafts[k]);
                        float qd = srv_dist_prob(&draft_q[k], drafts[k]);
                        float u  = srv_rng_f32(&rng);
                        if (qd > 0.0f && u * qd <= pd) {
                            is_acc = 1;
                        } else {
                            fallback_tok = srv_dist_sample_residual(&p_dist, &draft_q[k], &rng);
                        }
                    } else {
                        int32_t target_k = srv_sample_token_m(m, k, g_srv.logits + (size_t)k * Q4_VOCAB, temp, recent, n_recent);
                        if (target_k == drafts[k]) is_acc = 1;
                        else fallback_tok = target_k;
                    }
                    if (is_acc) {
                        accepted++;
                        SRV_EMIT_TOKEN(drafts[k]);
                        if (stop_gen || generated >= max_tokens) {
                            /* Rollback main model to start_pos + k + 1 (before EOS/IM_END or past max_tokens) and align MTP */
                            q4_mtp_restore_snap(&m->state, m->layers, &m->pool, &g_srv.mtp.snaps, k, start_pos + k + 1);
                            if (g_srv.mtp.sam.enabled) {
                                if (used_sam) q4_sam_feedback(&g_srv.mtp.sam, K, accepted);
                                q4_sam_push_batch(&g_srv.mtp.sam, drafts, k + 1);
                                g_srv.mtp.sam_pending = 0;
                            }
                            int keep_app = (k < g_srv.mtp.round_appended) ? k : g_srv.mtp.round_appended;
                            int trim = g_srv.mtp.round_appended - keep_app;
                            if (trim > 0) {
                                g_srv.mtp.pos -= trim;
                                int rel_end = g_srv.mtp.pos - g_srv.mtp.kv_base;
                                if (rel_end < 0) rel_end = 0;
                                if (g_srv.mtp.kv_len < Q4_MTP_RING_CAP) g_srv.mtp.kv_len = rel_end;
                            }
                            int32_t stoks[Q4_MTP_MAX_SNAPS]; float sH[Q4_MTP_MAX_SNAPS * Q4_CD]; int ns_ = 0;
                            for (int j = keep_app; j <= k; j++) {
                                stoks[ns_] = drafts[j];
                                memcpy(sH + (size_t)ns_ * Q4_CD, g_srv.verify_H + (size_t)j * Q4_CD, Q4_CD * sizeof(float));
                                ns_++;
                            }
                            if (ns_ > 0) mtp_forward_tokens(m, &g_srv.mtp, stoks, sH, ns_, NULL, NULL);
                            g_srv.mtp.round_appended = 0;
                            g_srv.mtp.rounds++;
                            g_srv.mtp.total_drafts += (uint64_t)K;
                            g_srv.mtp.total_accepted += (uint64_t)accepted;
                            if (used_self) {
                                g_srv.mtp.self_rounds++;
                                g_srv.mtp.self_drafts   += (uint64_t)K;
                                g_srv.mtp.self_accepted += (uint64_t)accepted;
                            } else if (!used_sam) {
                                mtp_update_ema(&g_srv.mtp, K, accepted);
                            }
                            q4_loop_commit_batch_stats(&m->loop, k + 1);
                            early_stop = 1;
                            break;
                        }
                    } else {
                        bonus_tok = fallback_tok;
                        break;
                    }
                }
                if (early_stop) break;

                if (accepted == K) {
                    if (use_rej) {
                        srv_dist_t pb;
                        srv_build_dist_from_model(m, K, g_srv.logits + (size_t)K * Q4_VOCAB, temp, recent, n_recent, &pb);
                        bonus_tok = (pb.n > 0) ? srv_dist_sample(&pb, &rng)
                                               : srv_sample_token_m(m, K, g_srv.logits + (size_t)K * Q4_VOCAB, temp, recent, n_recent);
                    } else {
                        bonus_tok = srv_sample_token_m(m, K, g_srv.logits + (size_t)K * Q4_VOCAB, temp, recent, n_recent);
                    }
                } else {
                    q4_mtp_restore_snap(&m->state, m->layers, &m->pool, &g_srv.mtp.snaps, accepted, start_pos + accepted + 1);
                }

                SRV_EMIT_TOKEN(bonus_tok);
                q4_loop_commit_batch_stats(&m->loop, accepted + 1);
                tok = bonus_tok;

                int n_next_sam = 0;
                if (g_srv.mtp.sam.enabled) {
                    if (used_sam) q4_sam_feedback(&g_srv.mtp.sam, K, accepted);
                    if (accepted > 0) q4_sam_push_batch(&g_srv.mtp.sam, drafts, accepted);
                    q4_sam_push(&g_srv.mtp.sam, bonus_tok);
                    if ((g_srv.mtp.sam_only || g_srv.mtp.sam.streak >= 1) && !stop_gen && generated < max_tokens && !atomic_load(&g_srv.abort_gen)
                        && !(in_think && atomic_load(&g_srv.force_answer))) {
                        n_next_sam = q4_sam_draft(&g_srv.mtp.sam, g_srv.mtp.sam_drafts, g_srv.mtp.snaps.n_snaps);
                    }
                }

                /* Sync MTP cache cleanly with accepted + bonus_tok and generate next round's seed_tok */
                int keep_app = (accepted < g_srv.mtp.round_appended) ? accepted : g_srv.mtp.round_appended;
                int trim = g_srv.mtp.round_appended - keep_app;
                if (trim > 0) {
                    g_srv.mtp.pos -= trim;
                    int rel_end = g_srv.mtp.pos - g_srv.mtp.kv_base;
                    if (rel_end < 0) rel_end = 0;
                    if (g_srv.mtp.kv_len < Q4_MTP_RING_CAP) g_srv.mtp.kv_len = rel_end;
                }
                int32_t sync_toks[Q4_MTP_MAX_SNAPS + 1];
                float sync_H[(Q4_MTP_MAX_SNAPS + 1) * Q4_CD];
                int n_sync = 0;
                for (int j = keep_app; j < accepted; j++) {
                    sync_toks[n_sync] = drafts[j];
                    memcpy(sync_H + (size_t)n_sync * Q4_CD, g_srv.verify_H + (size_t)j * Q4_CD, Q4_CD * sizeof(float));
                    n_sync++;
                }
                sync_toks[n_sync] = bonus_tok;
                memcpy(sync_H + (size_t)n_sync * Q4_CD, g_srv.verify_H + (size_t)accepted * Q4_CD, Q4_CD * sizeof(float));
                n_sync++;

                int can_cont_post = (!stop_gen && generated < max_tokens && !atomic_load(&g_srv.abort_gen)
                                     && !(in_think && atomic_load(&g_srv.force_answer)));
                int need_seed_post = (can_cont_post && !g_srv.mtp.sam_only);
                if ((n_next_sam > 0 && can_cont_post) || g_srv.mtp.sam_only) {
                    mtp_forward_tokens(m, &g_srv.mtp, sync_toks, sync_H, n_sync, NULL, NULL);
                    g_srv.mtp.round_appended = 0;
                    g_srv.mtp.sam_pending = can_cont_post ? n_next_sam : 0;
                    g_srv.mtp.has_seed = 0;
                    has_seed_q = 0;
                } else {
                    float x_seed[Q4_D];
                    mtp_forward_tokens(m, &g_srv.mtp, sync_toks, sync_H, n_sync,
                                       need_seed_post ? x_seed : NULL, g_srv.mtp.seed_H);
                    g_srv.mtp.round_appended = 0;
                    g_srv.mtp.sam_pending = 0;
                    g_srv.mtp.has_seed = 0;
                    has_seed_q = 0;
                    if (need_seed_post) {
                        if (use_rej) {
                            q4_top_ent_t dt0[Q4_LM_TOPK];
                            mtp_draft_top48(m, &g_srv.mtp, x_seed, g_srv.logits, dt0);
                            srv_build_dist_top48(dt0, temp, recent, n_recent, &seed_q);
                            if (seed_q.n > 0) {
                                g_srv.mtp.seed_tok    = srv_dist_sample(&seed_q, &rng);
                                g_srv.mtp.seed_margin = dt0[0].val - dt0[1].val;
                            } else if (dt0[0].id >= 0) {
                                g_srv.mtp.seed_tok    = dt0[0].id;
                                g_srv.mtp.seed_margin = dt0[0].val - dt0[1].val;
                                seed_q.ids[0] = dt0[0].id; seed_q.probs[0] = 1.0f; seed_q.n = 1;
                            } else {
                                mtp_draft_argmax(m, &g_srv.mtp, x_seed, g_srv.logits, &g_srv.mtp.seed_tok, &g_srv.mtp.seed_margin);
                                seed_q.ids[0] = g_srv.mtp.seed_tok; seed_q.probs[0] = 1.0f; seed_q.n = 1;
                            }
                            has_seed_q = 1;
                        } else {
                            mtp_draft_argmax(m, &g_srv.mtp, x_seed, g_srv.logits, &g_srv.mtp.seed_tok, &g_srv.mtp.seed_margin);
                        }
                        g_srv.mtp.has_seed = 1;
                        if (g_srv.mtp.sam.enabled) {
                            int32_t cd[Q4_MTP_MAX_SNAPS];
                            int nc = q4_sam_draft(&g_srv.mtp.sam, cd, g_srv.mtp.snaps.n_snaps);
                            if (nc >= 2 && cd[0] == g_srv.mtp.seed_tok) {
                                for (int i = 0; i < nc; i++) g_srv.mtp.sam_drafts[i] = cd[i];
                                g_srv.mtp.sam_pending = nc;
                            }
                        }
                    }
                }
                g_srv.mtp.rounds++;
                g_srv.mtp.total_drafts += (uint64_t)K;
                g_srv.mtp.total_accepted += (uint64_t)accepted;
                if (used_self) {
                    g_srv.mtp.self_rounds++;
                    g_srv.mtp.self_drafts   += (uint64_t)K;
                    g_srv.mtp.self_accepted += (uint64_t)accepted;
                } else if (!used_sam) {
                    mtp_update_ema(&g_srv.mtp, K, accepted);
                }
            }
        } else {
            while (!stop_gen && generated < max_tokens) {
                if (atomic_load(&g_srv.abort_gen) || m->state.pos + 2 >= m->state.max_seq) break;
                if (generated - last_pwr_gen >= 16) {
                    last_pwr_gen = generated;
                    srv_q4_cdsp_power_mode(m, srv_q4_pick_decode_pwr());
                }
                if (in_think && atomic_exchange(&g_srv.force_answer, 0) != 0) {
                    q4_forward_token(m, tok, g_srv.logits, 0);
                    tok = Q4_TOK_THINK_E;
                    SRV_EMIT_TOKEN(tok);
                    continue;
                }
                q4_forward_token(m, tok, g_srv.logits, 0);
                tok = srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
                SRV_EMIT_TOKEN(tok);
            }
        }
        #undef SRV_EMIT_TOKEN
        if (utf_len > 0) sse_send_text_event(cfd, in_tool_call ? "tc" : (in_think ? "think" : "t"), utf_buf, utf_len);
    }
    SRV_FREE_VIS_EMBS();
    #undef SRV_FREE_VIS_EMBS
    free(all_H);
    free(ids);

    double dt = now_s() - td0;
    double tok_s = (generated > 1 && dt > 0.001) ? ((generated - 1) / dt) : (dt > 0.001 ? generated / dt : 0.0);

    pthread_mutex_lock(&g_srv.mu);
    int discard_deleted = g_srv.discard_running_state;
    pthread_mutex_unlock(&g_srv.mu);

    if (discard_deleted) {
        /* Session was deleted while generating: wipe RAM KV/MTP and any disk state rather than resurrecting it */
        q4_state_reset(&m->state, m->layers);
        q4_gdn_mark_host_dirty(m);
        q4_mtp_reset(&g_srv.mtp);
        if (session_id[0]) {
            char sp[512], kvp[540], prev_sp[540];
            if (srv_make_state_path(session_id, sp, sizeof(sp)) == 0) {
                srv_make_kvlog_path(sp, kvp, sizeof(kvp));
                srv_make_prev_state_path(sp, prev_sp, sizeof(prev_sp));
                unlink(sp); unlink(kvp); unlink(prev_sp);
            }
        }
        srv_unlink_autosave();
    } else if (session_id[0] && m->state.pos > 0) {
        /* Atomically persist session checkpoint (rotating previous turn sp -> prev_sp on non-tool turns, SELinux-safe) */
        char sp[512], prev_sp[540];
        if (srv_make_state_path(session_id, sp, sizeof(sp)) == 0) {
            const char *rot = NULL;
            if (!is_tool_role && had_prev_turn) {
                srv_make_prev_state_path(sp, prev_sp, sizeof(prev_sp));
                rot = prev_sp;
            }
            srv_state_save_file_ex(m, &g_srv.mtp, sp, rot, NULL);
        }
    }

    pthread_mutex_lock(&g_srv.mu);
    if (!discard_deleted && g_srv.discard_running_state) {
        /* /v1/state/delete arrived during the unlocked checkpoint write window: scrub RAM + newly written files */
        q4_state_reset(&m->state, m->layers);
        q4_gdn_mark_host_dirty(m);
        q4_mtp_reset(&g_srv.mtp);
        if (session_id[0]) {
            char sp[512], kvp[540], prev_sp[540];
            if (srv_make_state_path(session_id, sp, sizeof(sp)) == 0) {
                srv_make_kvlog_path(sp, kvp, sizeof(kvp));
                srv_make_prev_state_path(sp, prev_sp, sizeof(prev_sp));
                unlink(sp); unlink(kvp); unlink(prev_sp);
            }
        }
        srv_unlink_autosave();
        discard_deleted = 1;
    }
    if (discard_deleted) {
        g_srv.active_state_id[0] = 0;
        g_srv.has_autosave = 0;
    } else if (session_id[0] && m->state.pos > 0) {
        snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", session_id);
    }
    g_srv.running_state_id[0] = 0;
    g_srv.discard_running_state = 0;
    cpu_pool_set_active(&m->pool, 0);
    srv_q4_cdsp_power_mode(m, Q4_PWR_IDLE);
    if (!discard_deleted && generated > 0) g_srv.q4_hot_dirty = 1;
    g_srv.last_tok_s = tok_s;
    g_srv.last_active_s = now_s();
    g_srv.busy = 0;
    g_srv.busy_kind = 0;
    int cur_pos = m->state.pos;
    int active_lm = (m->loop.loaded) ? m->loop.mode : Q4_LOOP_OFF;
    uint64_t lp_toks = m->loop.stat_tokens;
    uint64_t lp_p1 = m->loop.stat_p1, lp_p2 = m->loop.stat_p2, lp_p3 = m->loop.stat_p3;
    double lp_t_avg = (lp_toks > 0) ? ((double)(lp_p1 + 2 * lp_p2 + 3 * lp_p3) / (double)lp_toks) : 1.0;
    if (m->loop.loaded) m->loop.mode = g_srv.loop_mode;
    srv_q4_apply_profile_tunables_locked();
    pthread_mutex_unlock(&g_srv.mu);

    char done_ev[384];
    snprintf(done_ev, sizeof(done_ev),
             "data: {\"done\":true,\"tokens\":%d,\"tok_s\":%.2f,\"pos\":%d,\"mem_avail_mb\":%ld,"
             "\"loop_mode\":\"%s\",\"loop_t_avg\":%.2f,\"loop_p1\":%llu,\"loop_p2\":%llu,\"loop_p3\":%llu}\n\n",
             generated, tok_s, cur_pos, get_mem_avail_mb(),
             q4_loop_mode_str(active_lm), lp_t_avg,
             (unsigned long long)lp_p1, (unsigned long long)lp_p2, (unsigned long long)lp_p3);
    send_all(cfd, done_ev, strlen(done_ev));
}

/* Stateless 2-5 word session title generator using an isolated ~35 MB temp state:
 * live conversation KV (m->state) and MTP ring-buffer (g_srv.mtp) stay 100% untouched with zero disk I/O! */
/* 0-ms UTF-8-safe extractive title for Nemo5 (zero CDSP wake, zero cache pollution!) */
static size_t srv_extractive_title(const char *src, char *dst, size_t dst_cap) {
    if (!dst || dst_cap < 2) return 0;
    dst[0] = 0;
    if (!src || !src[0]) return 0;

    const unsigned char *p = (const unsigned char *)src;
    /* Find first non-empty line after stripping leading whitespace/markdown/list markers */
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
        if (*p == 0) return 0;
        /* Strip UTF-8 BOM if present */
        if (p[0] == 0xEF && p[1] == 0xBB && p[2] == 0xBF) { p += 3; continue; }
        /* Strip markdown heading/quote/bullet/quote prefixes */
        while (*p == '#' || *p == '>' || *p == '*' || *p == '-' || *p == '+' ||
               *p == '`' || *p == '"' || *p == '\'' || *p == ':' || *p == ' ' || *p == '\t') p++;
        /* Strip simple numbered list prefix like "1. " or "2) " */
        if (*p >= '0' && *p <= '9') {
            const unsigned char *q = p;
            while (*q >= '0' && *q <= '9') q++;
            if ((*q == '.' || *q == ')') && (q[1] == ' ' || q[1] == '\t')) {
                p = q + 2;
                while (*p == ' ' || *p == '\t') p++;
            }
        }
        if (*p == '\r' || *p == '\n') continue;
        break;
    }

    unsigned char buf[256];
    size_t blen = 0, last_sp = 0;
    int words = 0, in_word = 0, cps = 0;
    while (*p && *p != '\r' && *p != '\n' && cps < 48 && blen + 4 < sizeof(buf)) {
        unsigned char c = *p;
        if (c == ' ' || c == '\t') {
            if (in_word) {
                in_word = 0;
                if (words >= 6) break;
                last_sp = blen;
                buf[blen++] = ' ';
                cps++;
            }
            p++;
            continue;
        }
        if (c == '`' || c == '*' || c == '_') { p++; continue; }
        if (c < 0x80) {
            if (!in_word) { in_word = 1; words++; }
            buf[blen++] = c;
            p++;
            cps++;
        } else {
            size_t clen = ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 1;
            int valid = 1;
            for (size_t k = 1; k < clen; k++) {
                if ((p[k] & 0xC0) != 0x80) { valid = 0; break; }
            }
            if (!valid || blen + clen >= sizeof(buf)) break;
            if (!in_word) { in_word = 1; words++; }
            for (size_t k = 0; k < clen; k++) buf[blen++] = p[k];
            p += clen;
            cps++;
        }
    }
    /* If stopped mid-word due to codepoint limit, snap back to last word boundary */
    if (*p && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n' && last_sp > 0) {
        blen = last_sp;
    }
    blen = utf8_complete_prefix(buf, blen);
    while (blen > 0) {
        unsigned char c = buf[blen - 1];
        if (c == ' ' || c == '\t' || c == '.' || c == ',' || c == ':' || c == ';' ||
            c == '!' || c == '?' || c == '"' || c == '\'' || c == '-' || c == '*' || c == '`') {
            blen--;
        } else {
            break;
        }
    }
    if (blen >= dst_cap) blen = utf8_complete_prefix(buf, dst_cap - 1);
    memcpy(dst, buf, blen);
    dst[blen] = 0;
    return blen;
}

static void handle_title_req(int cfd, const char *body) {
    char user_snip[512] = {0};
    char asst_snip[512] = {0};
    char restore_id[64] = {0};
    json_get_string(body, "user", user_snip, sizeof(user_snip));
    json_get_string(body, "assistant", asst_snip, sizeof(asst_snip));
    json_get_string(body, "restore_id", restore_id, sizeof(restore_id));
    if (!user_snip[0] && !asst_snip[0]) {
        send_json_resp(cfd, 400, "{\"ok\":false,\"error\":\"empty\"}");
        return;
    }

    pthread_mutex_lock(&g_srv.mu);
    if (g_srv.is_inkling2 || srv_is_inkling2_dir(g_srv.dir)) {
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 200, "{\"ok\":false,\"error\":\"unsupported_for_alt_arch\"}");
        return;
    }
    if (!g_srv.is_inkling2 && !srv_is_inkling2_dir(g_srv.dir)) {
        pthread_mutex_unlock(&g_srv.mu);
        double t0 = now_s();
        char title[256] = {0};
        size_t tlen = srv_extractive_title(user_snip, title, sizeof(title));
        if (tlen == 0) tlen = srv_extractive_title(asst_snip, title, sizeof(title));
        char esc[512], resp[640];
        json_escape_str(title, esc, sizeof(esc));
        snprintf(resp, sizeof(resp), "{\"ok\":%s,\"title\":\"%s\",\"ms\":%.1f,\"extractive\":true}",
                 tlen > 0 ? "true" : "false", esc, (now_s() - t0) * 1000.0);
        send_json_resp(cfd, 200, resp);
        return;
    }
    if (g_srv.busy) {
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 409, "{\"ok\":false,\"busy\":true}");
        return;
    }
    g_srv.busy = 1;
    g_srv.busy_kind = 2;
    atomic_store(&g_srv.abort_gen, 0);
    if (!g_srv.loaded) {
        if (srv_ensure_loaded_locked() != 0) {
            g_srv.busy = 0;
            g_srv.busy_kind = 0;
            pthread_mutex_unlock(&g_srv.mu);
            send_json_resp(cfd, 500, "{\"ok\":false,\"error\":\"load_failed\"}");
            return;
        }
    }
    q4_model_t *m = &g_srv.model;
    m->lm_topk_hint = Q4_LM_TOPK;
    q4_state_t *tmp_st   = (q4_state_t *)malloc(sizeof(q4_state_t));
    q4_state_t *saved_st = (q4_state_t *)malloc(sizeof(q4_state_t));
    if (!tmp_st || !saved_st) {
        free(tmp_st); free(saved_st);
        g_srv.busy = 0; g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 500, "{\"ok\":false,\"error\":\"oom\"}");
        return;
    }
    q4_state_init(tmp_st, m->layers, 1024);
    int alloc_ok = (tmp_st->ple_conv_state != NULL);
    for (int l = 0; l < Q4_LAYERS && alloc_ok; l++) {
        if (!m->layers[l].is_full_attn && (!tmp_st->la_conv[l] || !tmp_st->la_S[l])) alloc_ok = 0;
    }
    if (!alloc_ok) {
        q4_state_destroy(tmp_st);
        free(tmp_st); free(saved_st);
        g_srv.busy = 0;
        g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 500, "{\"ok\":false,\"error\":\"oom\"}");
        return;
    }
    *saved_st = m->state;
    m->loop.mode = Q4_LOOP_OFF;
    m->state = *tmp_st;
    g_srv.discard_saved_state = 0;
    pthread_mutex_unlock(&g_srv.mu);

    size_t ulen = strlen(user_snip);
    if (ulen > 240) ulen = utf8_complete_prefix((const uint8_t *)user_snip, 240);
    user_snip[ulen] = 0;
    size_t alen = strlen(asst_snip);
    if (alen > 240) alen = utf8_complete_prefix((const uint8_t *)asst_snip, 240);
    asst_snip[alen] = 0;

    char prompt_user[1200];
    snprintf(prompt_user, sizeof(prompt_user),
             "User: %s\nAssistant: %s", user_snip, asst_snip);

    int32_t ids[1024];
    int n_ids = 0;
    /* Official encoding_qwen4.py off-mode prefix: prevents Qwen4 from leaking CoT into short titles */
    ids[n_ids++] = Q4_TOK_IM_START;
    n_ids += q4_tok_encode(&m->tok, "system\nReasoning effort is set to off.", ids + n_ids, 1024 - n_ids);
    ids[n_ids++] = Q4_TOK_IM_END;
    n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, 1024 - n_ids);
    ids[n_ids++] = Q4_TOK_IM_START;
    n_ids += q4_tok_encode(&m->tok,
        "system\nWrite a very short 2 to 5 word title in the same language as the conversation. No quotes, markdown, or trailing punctuation. Output only the title.",
        ids + n_ids, 1024 - n_ids);
    ids[n_ids++] = Q4_TOK_IM_END;
    n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, 1024 - n_ids);
    ids[n_ids++] = Q4_TOK_IM_START;
    n_ids += q4_tok_encode(&m->tok, "user\n", ids + n_ids, 1024 - n_ids);
    n_ids += q4_tok_encode(&m->tok, prompt_user, ids + n_ids, 1024 - n_ids - 32);
    ids[n_ids++] = Q4_TOK_IM_END;
    n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, 1024 - n_ids);
    ids[n_ids++] = Q4_TOK_IM_START;
    n_ids += q4_tok_encode(&m->tok, "assistant\n", ids + n_ids, 1024 - n_ids);
    ids[n_ids++] = Q4_TOK_THINK_S;
    ids[n_ids++] = Q4_TOK_THINK_E;

    double t0 = now_s();
    srv_q4_cdsp_power(m, 1);
    q4_prefill_chunked_vis(m, ids, n_ids, NULL, g_srv.logits, NULL, &g_srv.abort_gen, NULL, NULL);

    uint8_t raw[160];
    size_t raw_len = 0;
    if (!atomic_load(&g_srv.abort_gen)) {
        int32_t tok = q4_model_argmax(m, 0, g_srv.logits, NULL);
        for (int step = 0; step < 18 && !atomic_load(&g_srv.abort_gen); step++) {
            if (tok == Q4_TOK_EOS || tok == Q4_TOK_IM_END) break;
            if (tok != Q4_TOK_THINK_S && tok != Q4_TOK_THINK_E) {
                uint16_t blen = 0;
                const uint8_t *bs = q4_tok_decode(&m->tok, tok, &blen);
                int hit_nl = 0;
                for (uint16_t i = 0; i < blen; i++) {
                    if (bs[i] == '\n' || bs[i] == '\r') { if (raw_len > 0) { hit_nl = 1; break; } else continue; }
                    if (raw_len + 1 < sizeof(raw)) raw[raw_len++] = bs[i];
                }
                if (hit_nl) break;
            }
            if (step + 1 >= 18) break;
            q4_forward_token(m, tok, g_srv.logits, 0);
            tok = q4_model_argmax(m, 0, g_srv.logits, NULL);
        }
    }
    srv_q4_cdsp_power(m, 0);
    raw_len = utf8_complete_prefix(raw, raw_len);
    raw[raw_len] = 0;

    /* Trim whitespace, markdown/quote wrappers and trailing punctuation */
    char *s = (char *)raw;
    while (*s == ' ' || *s == '\t' || *s == '"' || *s == '\'' || *s == '*' || *s == '#' || *s == '-' || *s == ':') s++;
    size_t slen = strlen(s);
    while (slen > 0) {
        char c = s[slen - 1];
        if (c == ' ' || c == '\t' || c == '"' || c == '\'' || c == '*' || c == '.' || c == ':' || c == '!' || c == ',') {
            s[--slen] = 0;
        } else break;
    }

    pthread_mutex_lock(&g_srv.mu);
    *tmp_st = m->state;
    m->state = *saved_st;
    if (m->loop.loaded) m->loop.mode = g_srv.loop_mode;
    if (g_srv.discard_saved_state) {
        q4_state_reset(&m->state, m->layers);
        q4_gdn_mark_host_dirty(m);
        q4_mtp_reset(&g_srv.mtp);
        g_srv.active_state_id[0] = 0;
        g_srv.has_autosave = 0;
        g_srv.discard_saved_state = 0;
        srv_unlink_autosave();
    }
    int live_pos = m->state.pos;
    g_srv.last_active_s = now_s();
    g_srv.busy = 0;
    g_srv.busy_kind = 0;
    pthread_mutex_unlock(&g_srv.mu);
    q4_state_destroy(tmp_st);
    free(tmp_st);
    free(saved_st);

    char esc[384], resp[512];
    json_escape_str(s, esc, sizeof(esc));
    snprintf(resp, sizeof(resp), "{\"ok\":%s,\"title\":\"%s\",\"ms\":%.1f}",
             slen > 0 ? "true" : "false", esc, (now_s() - t0) * 1000.0);
    HEXA_LOG("[HEXA-SRV] Auto-title len=%zu (%.1f ms, isolated, live_pos=%d)",
             slen, (now_s() - t0) * 1000.0, live_pos);
    send_json_resp(cfd, 200, resp);
}

#include "qwen4_openai.h"

#define Q4_HTTP_MAX_REQ (16 * 1024 * 1024 + 16384)

static void handle_council_sse(int cfd, const char *body, size_t body_len);
static void handle_council_commit(int cfd, const char *body);

static void *client_thread(void *arg) {
    int cfd = (int)(intptr_t)arg;
    struct timeval tv = { 15, 0 };
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    size_t cap = 65536;
    char *req = (char *)malloc(cap);
    if (!req) { close(cfd); return NULL; }
    size_t got = 0;
    char *hdr_end = NULL;
    size_t content_len = 0;
    for (;;) {
        if (got + 1 >= cap) {
            if (cap >= Q4_HTTP_MAX_REQ) break;
            size_t ncap = cap * 2;
            if (ncap > Q4_HTTP_MAX_REQ) ncap = Q4_HTTP_MAX_REQ;
            char *nreq = (char *)realloc(req, ncap);
            if (!nreq) break;
            if (hdr_end) hdr_end = nreq + (hdr_end - req);
            req = nreq;
            cap = ncap;
        }
        ssize_t r = recv(cfd, req + got, cap - 1 - got, 0);
        if (r <= 0) break;
        got += (size_t)r;
        req[got] = 0;
        if (!hdr_end) {
            hdr_end = strstr(req, "\r\n\r\n");
            if (hdr_end) {
                const char *cl = strcasestr(req, "Content-Length:");
                if (cl && cl < hdr_end) {
                    content_len = (size_t)strtoull(cl + 15, NULL, 10);
                    size_t hdr_len = (size_t)((hdr_end + 4) - req);
                    if (content_len > Q4_HTTP_MAX_REQ - 16384 || hdr_len + content_len + 16 > Q4_HTTP_MAX_REQ) {
                        send_json_resp(cfd, 413, "{\"error\":\"payload_too_large\"}");
                        free(req);
                        close(cfd);
                        return NULL;
                    }
                    size_t need = hdr_len + content_len + 16;
                    if (need > cap) {
                        char *nreq = (char *)realloc(req, need);
                        if (nreq) { hdr_end = nreq + (hdr_end - req); req = nreq; cap = need; }
                    }
                }
            }
        }
        if (hdr_end) {
            size_t body_got = got - (size_t)((hdr_end + 4) - req);
            if (body_got >= content_len) break;
        }
    }
    if (got == 0 || !hdr_end) { free(req); close(cfd); return NULL; }
    const char *body = hdr_end + 4;
    size_t body_len = got - (size_t)(body - req);

    if (strncmp(req, "OPTIONS ", 8) == 0) {
        const char *opt =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        send_all(cfd, opt, strlen(opt));
    } else if (strncmp(req, "GET /v1/models", 14) == 0) {
        handle_oai_models(cfd);
    } else if (strncmp(req, "GET /v1/status", 14) == 0 || strncmp(req, "GET /health", 11) == 0) {
        pthread_mutex_lock(&g_srv.mu);
        int loaded = g_srv.loaded, loading = g_srv.loading, busy = g_srv.busy;
        int is_n5 = g_srv.is_nemo5 || (!loaded && srv_is_nemo5_dir(g_srv.dir));
        int is_ik = !is_n5 && (g_srv.is_inkling2 || (!loaded && srv_is_inkling2_dir(g_srv.dir)));
        int is_alt = is_n5 || is_ik;
        int pos = loaded ? (g_srv.is_nemo5 ? g_srv.n5_model.pos : (g_srv.is_inkling2 ? g_srv.ik_model.pos : g_srv.model.state.pos)) : 0;
        int eff_max_seq = loaded ? (g_srv.is_nemo5 ? g_srv.n5_model.max_seq : (g_srv.is_inkling2 ? g_srv.ik_model.max_seq : g_srv.max_seq)) : g_srv.max_seq;
        uint64_t hits = loaded ? (g_srv.is_nemo5 ? g_srv.n5_model.ecache.hits : (g_srv.is_inkling2 ? g_srv.ik_model.ec.hits : g_srv.model.experts.hits)) : 0;
        uint64_t tot  = loaded ? (g_srv.is_nemo5 ? (g_srv.n5_model.ecache.hits + g_srv.n5_model.ecache.misses)
                                                 : (g_srv.is_inkling2 ? (g_srv.ik_model.ec.hits + g_srv.ik_model.ec.misses)
                                                                      : (g_srv.model.experts.hits + g_srv.model.experts.misses))) : 0;
        double hit_pct = tot ? (100.0 * hits / tot) : 0.0;
        int is_q4 = is_alt ? 1 : (strstr(g_srv.dense_name, "_q4") != NULL);
        int mtp_on = 0;
        if (is_ik) {
            mtp_on = 0;
        } else if (is_n5) {
            if (loaded) mtp_on = g_srv.n5_mtp_wanted && g_srv.n5_mtp.loaded;
            else {
                char mp[384];
                n5_resolve_asset(g_srv.dir, "nemo5_mtp_dense_q4.bin", mp, sizeof(mp));
                mtp_on = g_srv.n5_mtp_wanted && (access(mp, R_OK) == 0);
            }
        } else {
            mtp_on = g_srv.mtp_wanted && (!loaded || g_srv.mtp.enabled);
        }
        double mtp_acc = 0.0;
        double self_spec_acc = 0.0;
        uint64_t self_spec_rounds = 0ULL;
        float nucleus_p_cur = g_moe_nucleus_p;
        uint64_t nucleus_skipped = g_moe_nucleus_skipped;
        if (loaded && g_srv.is_nemo5) {
            if (g_srv.n5_sbuf.total_draft_verified > 0)
                mtp_acc = 100.0 * (double)g_srv.n5_sbuf.total_draft_accepted / (double)g_srv.n5_sbuf.total_draft_verified;
            if (g_srv.n5_sbuf.self_drafts > 0)
                self_spec_acc = 100.0 * (double)g_srv.n5_sbuf.self_accepted / (double)g_srv.n5_sbuf.self_drafts;
            self_spec_rounds = g_srv.n5_sbuf.self_rounds;
        } else if (!is_alt && loaded) {
            if (g_srv.mtp.total_drafts > 0)
                mtp_acc = 100.0 * (double)g_srv.mtp.total_accepted / (double)g_srv.mtp.total_drafts;
            if (g_srv.mtp.self_drafts > 0)
                self_spec_acc = 100.0 * (double)g_srv.mtp.self_accepted / (double)g_srv.mtp.self_drafts;
            self_spec_rounds = g_srv.mtp.self_rounds;
        }
        int npu_ready = 0;
        int fused_gdp = 0;
#ifdef Q4_HAS_HEXAGON_NPU
        if (loaded) {
            if (g_srv.is_nemo5) {
#ifdef N5_HAS_NPU
                npu_ready = g_srv.n5_model.npu.enabled;
                fused_gdp = g_srv.n5_model.use_fused_gdp ? 1 : 0;
#endif
            } else if (g_srv.is_inkling2) {
#ifdef IK_HAS_NPU
                npu_ready = g_srv.ik_model.npu.enabled;
#endif
            } else {
                npu_ready = g_srv.model.npu.enabled;
            }
        }
#endif
        int qsa_active = is_alt ? 0 : (pos >= (Q4_QSA_TOPK * Q4_QSA_BLOCK + Q4_QSA_BLOCK));
        int standalone = g_srv.standalone_npu;
        char vpath[512], lpath[512];
        int vision_ready = 0;
        if (is_n5) {
            n5_resolve_asset(g_srv.dir, "nemo5_vision_q4.bin", vpath, sizeof(vpath));
            vision_ready = (access(vpath, R_OK) == 0);
        } else if (!is_alt) {
            q4_resolve_file(g_srv.dir, "qwen4_vision.bin", vpath, sizeof(vpath));
            vision_ready = (access(vpath, R_OK) == 0);
        }
        q4_resolve_file(g_srv.dir, "qwen4_loop.bin", lpath, sizeof(lpath));
        int loop_available = is_alt ? 0 : (loaded ? g_srv.model.loop.loaded : (access(lpath, R_OK) == 0));
        int loop_mode = loop_available ? g_srv.loop_mode : Q4_LOOP_OFF;
        double lts = g_srv.last_tok_s;
        int t1_slots = loaded ? (g_srv.is_nemo5 ? g_srv.n5_model.ecache.n_t1 : (g_srv.is_inkling2 ? g_srv.ik_model.ec.n_slots : g_srv.model.experts.n_tier1)) : 0;
        int t2_slots = loaded ? (g_srv.is_nemo5 ? (g_srv.n5_model.ecache.n_slots - g_srv.n5_model.ecache.n_t1) : (!is_alt ? (g_srv.model.experts.n_slots - g_srv.model.experts.n_tier1) : 0)) : 0;
        if (t2_slots < 0) t2_slots = 0;
        uint64_t npu_exp_cnt = (loaded && g_srv.is_nemo5) ? g_srv.n5_model.npu_exp_cnt : 0ULL;
        int kvswap_pages = (!is_alt && loaded) ? g_srv.model.state.kvswap_n_evicted : 0;
        double spec_hit_rate = 0.0;
        if (loaded) {
            if (g_srv.is_nemo5 && g_srv.n5_model.la_launched > 0)
                spec_hit_rate = 100.0 * (double)g_srv.n5_model.la_hits / (double)g_srv.n5_model.la_launched;
            else if (g_srv.is_inkling2 && g_srv.ik_model.ec.spec_launched > 0)
                spec_hit_rate = 100.0 * (double)g_srv.ik_model.ec.spec_hits / (double)g_srv.ik_model.ec.spec_launched;
            else if (!is_alt && g_srv.model.spec_launched > 0)
                spec_hit_rate = 100.0 * (double)g_srv.model.spec_hits / (double)g_srv.model.spec_launched;
        }
        double expert_mb = 1.6875;
        if (is_n5) {
            if (loaded) expert_mb = g_srv.n5_model.exp_stride / (1024.0 * 1024.0);
            else {
                char q2p[384];
                n5_resolve_asset(g_srv.dir, "nemo5_experts_q233.bin", q2p, sizeof(q2p));
                expert_mb = (access(q2p, R_OK) == 0) ? 1.891 : 3.188;
            }
        }
        int t1_mb = (loaded && t1_slots > 0) ? (int)(t1_slots * expert_mb + 0.5) : 0;
        int t2_mb = (loaded && t2_slots > 0) ? (int)(t2_slots * expert_mb + 0.5) : 0;
        int mtp_active = loaded ? (is_n5 ? (g_srv.n5_mtp_wanted && g_srv.n5_mtp.loaded) : (is_ik ? 0 : (g_srv.mtp.enabled && !g_srv.mtp.sam_only))) : 0;
        int therm_st = g_q4_thermal_status;
        float bat_c = g_q4_battery_c;
        int hr_pct = g_q4_thermal_headroom_pct;
        const char *prof_str = srv_q4_profile_str(g_q4_perf_profile);
        double eng_hit_pct = (g_engram_cache_lookups > 0)
            ? (100.0 * (double)g_engram_cache_hits / (double)g_engram_cache_lookups) : 0.0;
        double relu2_zero = (loaded && g_srv.is_nemo5 && g_srv.n5_model.tot_w2_calls > 0)
            ? (100.0 * (1.0 - (double)g_srv.n5_model.tot_w2_nz / (g_srv.n5_model.tot_w2_calls * 4096.0))) : 0.0;
        const char *arch_str = is_n5 ? "nemo5" : (is_ik ? "inkling2" : "qwen4");
        char eff_str[16];
        snprintf(eff_str, sizeof(eff_str), "%s", g_srv.n5_effort[0] ? g_srv.n5_effort : "low");
        char adp_str[48] = "";
#ifdef Q4_HAS_HEXAGON_NPU
        if (loaded && !is_alt) {
            snprintf(adp_str, sizeof(adp_str), "%.0f/%.0f/%.0f/%.0f",
                     g_adapt_hc_inj.pct, g_adapt_hc_no.pct, g_adapt_la_qkv.pct, g_adapt_faq_c1.pct);
        }
#endif
        int emb_bf16 = is_alt ? 1 : 0, eng_bf16 = 0;
        if (!is_alt) {
            if (loaded) {
                emb_bf16 = g_srv.model.embed_bf16;
                eng_bf16 = g_srv.model.engram_bf16;
            } else {
                char probe_p[512];
                q4_resolve_embed_file(g_srv.dir, probe_p, sizeof(probe_p));
                const char *ebn = strrchr(probe_p, '/'); ebn = ebn ? ebn + 1 : probe_p;
                emb_bf16 = (strcmp(ebn, "qwen4_embed_bf16.bin") == 0 && access(probe_p, R_OK) == 0);
                q4_resolve_engram_file(g_srv.dir, probe_p, sizeof(probe_p));
                const char *gbn = strrchr(probe_p, '/'); gbn = gbn ? gbn + 1 : probe_p;
                eng_bf16 = (strcmp(gbn, "qwen4_engram_bf16.bin") == 0 && access(probe_p, R_OK) == 0);
            }
        }
        char st_id[64];
        snprintf(st_id, sizeof(st_id), "%s", g_srv.active_state_id);
        char cur_dir[256];
        snprintf(cur_dir, sizeof(cur_dir), "%s", g_srv.dir);
        uint32_t cur_fp = g_srv.model_fp;
        pthread_mutex_unlock(&g_srv.mu);

        char dir_esc[512];
        json_escape_str(cur_dir, dir_esc, sizeof(dir_esc));
        char js[2560];
        snprintf(js, sizeof(js),
            "{\"ok\":true,\"loaded\":%s,\"loading\":%s,\"busy\":%s,\"arch\":\"%s\",\"effort\":\"%s\","
            "\"expert_mb\":%.4f,\"relu2_zero_pct\":%.1f,\"mode\":\"%s\",\"mtp\":%s,\"mtp_active\":%s,"
            "\"mtp_accept\":%.1f,\"npu_ready\":%s,\"standalone_npu\":%s,\"qsa_active\":%s,\"vision_ready\":%s,"
            "\"embed_bf16\":%s,\"engram_bf16\":%s,\"engram_hit_pct\":%.1f,"
            "\"thermal_status\":%d,\"battery_c\":%.1f,\"headroom_pct\":%d,\"perf_profile\":\"%s\","
            "\"loop_available\":%s,\"loop_mode\":\"%s\","
            "\"model_dir\":\"%s\",\"model_fp\":\"%08x\","
            "\"state_id\":\"%s\",\"tok_s\":%.2f,\"pos\":%d,\"max_seq\":%d,\"cache_hit\":%.1f,\"mem_avail_mb\":%ld,"
            "\"t1_slots\":%d,\"t2_slots\":%d,\"t1_mb\":%d,\"t2_mb\":%d,\"npu_exp_cnt\":%llu,\"kvswap_pages\":%d,\"spec_hit_rate\":%.1f,\"adp\":\"%s\",\"fused_gdp\":%s,"
            "\"self_spec_acc\":%.1f,\"self_spec_rounds\":%llu,\"nucleus_p\":%.2f,\"nucleus_skipped\":%llu}",
            loaded ? "true" : "false", loading ? "true" : "false", busy ? "true" : "false",
            arch_str, eff_str, expert_mb, relu2_zero,
            is_q4 ? "4bit" : "8bit", mtp_on ? "true" : "false", mtp_active ? "true" : "false",
            mtp_acc, npu_ready ? "true" : "false", standalone ? "true" : "false",
            qsa_active ? "true" : "false", vision_ready ? "true" : "false",
            emb_bf16 ? "true" : "false", eng_bf16 ? "true" : "false", eng_hit_pct,
            therm_st, bat_c, hr_pct, prof_str,
            loop_available ? "true" : "false", q4_loop_mode_str(loop_mode),
            dir_esc, cur_fp,
            st_id, lts, pos, eff_max_seq, hit_pct, get_mem_avail_mb(),
            t1_slots, t2_slots, t1_mb, t2_mb, (unsigned long long)npu_exp_cnt, kvswap_pages, spec_hit_rate, adp_str,
            fused_gdp ? "true" : "false",
            self_spec_acc, (unsigned long long)self_spec_rounds, nucleus_p_cur, (unsigned long long)nucleus_skipped);
        send_json_resp(cfd, 200, js);
    } else if (strncmp(req, "POST /v1/effort", 15) == 0) {
        char eff[16] = {0};
        if (json_get_string(body, "effort", eff, sizeof(eff)) > 0 &&
            (strcmp(eff, "low") == 0 || strcmp(eff, "high") == 0 || strcmp(eff, "max") == 0 || strcmp(eff, "none") == 0)) {
            pthread_mutex_lock(&g_srv.mu);
            snprintf(g_srv.n5_effort, sizeof(g_srv.n5_effort), "%s", eff);
            pthread_mutex_unlock(&g_srv.mu);
            char okb[96];
            snprintf(okb, sizeof(okb), "{\"ok\":true,\"effort\":\"%s\"}", eff);
            send_json_resp(cfd, 200, okb);
        } else {
            send_json_resp(cfd, 400, "{\"ok\":false,\"error\":\"invalid_effort\"}");
        }
    } else if (strncmp(req, "POST /v1/think_stop", 19) == 0) {
        atomic_store(&g_srv.force_answer, 1);
        send_json_resp(cfd, 200, "{\"ok\":true}");
    } else if (strncmp(req, "POST /v1/thermal", 16) == 0 && (req[16] == ' ' || req[16] == '\r' || req[16] == '\n')) {
        int has_ts = (json_find_top_val(body, "thermal_status") != NULL);
        int has_bc = (json_find_top_val(body, "battery_c") != NULL);
        int has_hr = (json_find_top_val(body, "headroom_pct") != NULL);
        char prof[24] = {0};
        int has_pr = (json_get_string(body, "profile", prof, sizeof(prof)) > 0);
        pthread_mutex_lock(&g_srv.mu);
        if (has_ts) {
            int ts = (int)json_get_num(body, "thermal_status", g_q4_thermal_status);
            if (ts < 0) ts = 0;
            if (ts > 6) ts = 6;
            g_q4_thermal_status = ts;
        }
        if (has_bc) {
            float bc = (float)json_get_num(body, "battery_c", g_q4_battery_c);
            if (bc >= 0.0f && bc <= 90.0f) g_q4_battery_c = bc;
        }
        if (has_hr) {
            int hr = (int)json_get_num(body, "headroom_pct", g_q4_thermal_headroom_pct);
            if (hr < 0) hr = 0;
            if (hr > 100) hr = 100;
            g_q4_thermal_headroom_pct = hr;
        }
        if (has_pr) {
            if (strcmp(prof, "cool") == 0) g_q4_perf_profile = 0;
            else if (strcmp(prof, "turbo") == 0) g_q4_perf_profile = 2;
            else if (strcmp(prof, "balanced") == 0) g_q4_perf_profile = 1;
        }
        srv_q4_apply_profile_tunables_locked();
        int ts_o = g_q4_thermal_status;
        float bc_o = g_q4_battery_c;
        int hr_o = g_q4_thermal_headroom_pct;
        const char *pr_o = srv_q4_profile_str(g_q4_perf_profile);
        float rb_o = g_moe_router_bias;
        float np_o = g_moe_nucleus_p;
        pthread_mutex_unlock(&g_srv.mu);
        char js[288];
        snprintf(js, sizeof(js),
                 "{\"ok\":true,\"thermal_status\":%d,\"battery_c\":%.1f,\"headroom_pct\":%d,"
                 "\"perf_profile\":\"%s\",\"router_bias\":%.2f,\"nucleus_p\":%.2f}",
                 ts_o, bc_o, hr_o, pr_o, rb_o, np_o);
        send_json_resp(cfd, 200, js);
    } else if (strncmp(req, "POST /v1/stop", 13) == 0) {
        atomic_store(&g_srv.abort_gen, 1);
        send_json_resp(cfd, 200, "{\"stopped\":true}");
    } else if (strncmp(req, "POST /v1/reset", 14) == 0) {
        atomic_store(&g_srv.abort_gen, 1);
        pthread_mutex_lock(&g_srv.mu);
        if (g_srv.loaded && !g_srv.busy) {
            if (g_srv.is_nemo5) {
                n5_state_reset(&g_srv.n5_model);
                n5_sam_reset_session(&g_srv.n5_sam);
                g_srv.n5_mtp.pos = 0;
                g_srv.n5_active_effort[0] = 0;
            } else if (g_srv.is_inkling2) {
                ik_state_reset(&g_srv.ik_model);
            } else {
                srv_council_clear_locked();
                q4_state_reset(&g_srv.model.state, g_srv.model.layers);
                q4_gdn_mark_host_dirty(&g_srv.model);
                q4_mtp_reset(&g_srv.mtp);
            }
        }
        g_srv.has_autosave = 0;
        g_srv.active_state_id[0] = 0;
        g_srv.oai_n_ids = 0;
        srv_unlink_autosave();
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 200, "{\"reset\":true}");
    } else if (strncmp(req, "POST /v1/state/save", 19) == 0) {
        char id[64] = "active";
        json_get_string(body, "id", id, sizeof(id));
        char path[512];
        if (srv_make_state_path(id, path, sizeof(path)) != 0) {
            send_json_resp(cfd, 400, "{\"saved\":false,\"error\":\"invalid_id\"}");
        } else {
            pthread_mutex_lock(&g_srv.mu);
            double t0 = now_s();
            size_t bytes = 0;
            int rc = -1;
            if (g_srv.loaded && !g_srv.busy) {
                if (g_srv.is_nemo5) {
                    char n5p[512];
                    if (srv_make_n5_state_path(id, n5p, sizeof(n5p)) == 0) {
                        rc = srv_n5_save_state_with_sam(&g_srv.n5_model, &g_srv.n5_sam, n5p);
                        if (rc == 0) {
                            struct stat st;
                            if (stat(n5p, &st) == 0) bytes = (size_t)st.st_size;
                        }
                    }
                } else if (!g_srv.is_inkling2 && !g_srv.is_nemo5) {
                    rc = srv_state_save_file(&g_srv.model, &g_srv.mtp, path, &bytes);
                }
            }
            if (rc == 0) snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", id);
            int pos = g_srv.loaded ? (g_srv.is_nemo5 ? g_srv.n5_model.pos : (g_srv.is_inkling2 ? g_srv.ik_model.pos : g_srv.model.state.pos)) : 0;
            pthread_mutex_unlock(&g_srv.mu);
            char js[192];
            snprintf(js, sizeof(js), "{\"saved\":%s,\"pos\":%d,\"bytes\":%zu,\"ms\":%.1f}",
                     rc == 0 ? "true" : "false", pos, bytes, (now_s() - t0) * 1000.0);
            send_json_resp(cfd, rc == 0 ? 200 : 409, js);
        }
    } else if (strncmp(req, "POST /v1/state/load", 19) == 0) {
        char id[64] = "active";
        json_get_string(body, "id", id, sizeof(id));
        char path[512];
        if (srv_make_state_path(id, path, sizeof(path)) != 0) {
            send_json_resp(cfd, 400, "{\"loaded\":false,\"error\":\"invalid_id\"}");
        } else {
            pthread_mutex_lock(&g_srv.mu);
            int rc = -1;
            double t0 = now_s();
            if (!g_srv.busy) {
                g_srv.busy = 1;
                if (!g_srv.loaded) srv_ensure_loaded_locked();
                if (g_srv.loaded) {
                    if (g_srv.is_nemo5) {
                        char n5p[512];
                        if (srv_make_n5_state_path(id, n5p, sizeof(n5p)) == 0) {
                            rc = srv_n5_load_state_with_sam(&g_srv.n5_model, &g_srv.n5_sam, n5p);
                            if (rc == 0) {
                                g_srv.n5_mtp.pos = 0;
                                g_srv.has_autosave = 0;
                                g_srv.oai_n_ids = 0;
                                snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", id);
                            } else {
                                g_srv.active_state_id[0] = 0;
                                g_srv.n5_active_effort[0] = 0;
                            }
                        }
                    } else if (!g_srv.is_inkling2 && !g_srv.is_nemo5) {
                        rc = srv_state_load_file(&g_srv.model, &g_srv.mtp, path);
                        if (rc == 0) {
                            g_srv.has_autosave = 0;
                            g_srv.oai_n_ids = 0;
                            snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", id);
                        }
                    }
                }
                g_srv.busy = 0;
            }
            int pos = g_srv.loaded ? (g_srv.is_nemo5 ? g_srv.n5_model.pos : (g_srv.is_inkling2 ? g_srv.ik_model.pos : g_srv.model.state.pos)) : 0;
            pthread_mutex_unlock(&g_srv.mu);
            char js[192];
            snprintf(js, sizeof(js), "{\"loaded\":%s,\"pos\":%d,\"ms\":%.1f}",
                     rc == 0 ? "true" : "false", pos, (now_s() - t0) * 1000.0);
            send_json_resp(cfd, 200, js);
        }
    } else if (strncmp(req, "POST /v1/state/delete", 21) == 0) {
        char id[64] = {0};
        json_get_string(body, "id", id, sizeof(id));
        char path[512];
        if (srv_make_state_path(id, path, sizeof(path)) != 0) {
            send_json_resp(cfd, 400, "{\"deleted\":false,\"error\":\"invalid_id\"}");
        } else {
            char kvp[540], prev_sp[540];
            srv_make_kvlog_path(path, kvp, sizeof(kvp));
            srv_make_prev_state_path(path, prev_sp, sizeof(prev_sp));
            int ok = (unlink(path) == 0);
            if (unlink(kvp) == 0) ok = 1;
            if (unlink(prev_sp) == 0) ok = 1;
            char n5p[512], n5prev[540], n5kv[560], n5pkv[560];
            if (srv_make_n5_state_path(id, n5p, sizeof(n5p)) == 0) {
                srv_make_n5_prev_state_path(n5p, n5prev, sizeof(n5prev));
                srv_make_n5_kv_path(n5p, n5kv, sizeof(n5kv));
                srv_make_n5_kv_path(n5prev, n5pkv, sizeof(n5pkv));
                if (unlink(n5p) == 0) ok = 1;
                if (unlink(n5prev) == 0) ok = 1;
                if (unlink(n5kv) == 0) ok = 1;
                if (unlink(n5pkv) == 0) ok = 1;
            }
            pthread_mutex_lock(&g_srv.mu);
            if (g_srv.busy && g_srv.busy_kind == 1 && strcmp(g_srv.running_state_id, id) == 0) {
                g_srv.discard_running_state = 1;
                atomic_store(&g_srv.abort_gen, 1);
            }
            if (strcmp(g_srv.active_state_id, id) == 0) {
                if (g_srv.loaded && !g_srv.busy) {
                    if (g_srv.is_nemo5) {
                        n5_state_reset(&g_srv.n5_model);
                        n5_sam_reset_session(&g_srv.n5_sam);
                        g_srv.n5_mtp.pos = 0;
                    } else if (g_srv.is_inkling2) {
                        ik_state_reset(&g_srv.ik_model);
                    } else {
                        q4_state_reset(&g_srv.model.state, g_srv.model.layers);
                        q4_gdn_mark_host_dirty(&g_srv.model);
                        q4_mtp_reset(&g_srv.mtp);
                    }
                    g_srv.oai_n_ids = 0;
                } else if (g_srv.loaded && g_srv.busy && g_srv.busy_kind == 2) {
                    g_srv.discard_saved_state = 1;
                    atomic_store(&g_srv.abort_gen, 1);
                }
                g_srv.active_state_id[0] = 0;
                g_srv.has_autosave = 0;
                srv_unlink_autosave();
            } else if (g_srv.active_state_id[0] == 0) {
                g_srv.has_autosave = 0;
                srv_unlink_autosave();
            }
            pthread_mutex_unlock(&g_srv.mu);
            send_json_resp(cfd, 200, ok ? "{\"deleted\":true}" : "{\"deleted\":false}");
        }
    } else if (strncmp(req, "POST /v1/state/rewind", 21) == 0) {
        char id[64] = {0};
        json_get_string(body, "id", id, sizeof(id));
        char sp[512];
        if (!id[0] || srv_make_state_path(id, sp, sizeof(sp)) != 0) {
            send_json_resp(cfd, 400, "{\"rewound\":false,\"error\":\"invalid_id\"}");
        } else {
            char kvp[540], prev_sp[540];
            srv_make_kvlog_path(sp, kvp, sizeof(kvp));
            srv_make_prev_state_path(sp, prev_sp, sizeof(prev_sp));
            double t0 = now_s();
            pthread_mutex_lock(&g_srv.mu);
            for (int w = 0; g_srv.busy && g_srv.busy_kind == 2 && w < 100; w++) {
                atomic_store(&g_srv.abort_gen, 1);
                pthread_mutex_unlock(&g_srv.mu);
                usleep(20000);
                pthread_mutex_lock(&g_srv.mu);
            }
            if (g_srv.busy) {
                pthread_mutex_unlock(&g_srv.mu);
                send_json_resp(cfd, 409, "{\"rewound\":false,\"error\":\"busy\"}");
            } else {
                g_srv.busy = 1;
                int rewound = 0, was_reset = 0, new_pos = 0;
                const char *err_msg = NULL;
                int is_n5_dir = g_srv.is_nemo5 || (!g_srv.loaded && srv_is_nemo5_dir(g_srv.dir));
                char n5p[512] = {0}, n5prev[540] = {0};
                int has_n5_prev = 0;
                if (is_n5_dir && srv_make_n5_state_path(id, n5p, sizeof(n5p)) == 0) {
                    srv_make_n5_prev_state_path(n5p, n5prev, sizeof(n5prev));
                    has_n5_prev = (access(n5prev, R_OK) == 0);
                }
                if (is_n5_dir && has_n5_prev) {
                    /* Nemo5 Turn 2+ rewind: truncate .n5pc.kv sidecar + atomic .prev.n5pc -> .n5pc + ~62 ms reload! */
                    int prev_pos_hdr = 0;
                    if (n5_state_rewind_kv_sidecar(n5prev, n5p, &prev_pos_hdr) != 0) {
                        unlink(n5prev);
                        err_msg = "kv_rewind_failed";
                    } else if (rename(n5prev, n5p) != 0) {
                        err_msg = "rename_failed";
                    } else if (g_srv.loaded) {
                        if (srv_n5_load_state_with_sam(&g_srv.n5_model, &g_srv.n5_sam, n5p) == 0) {
                            g_srv.n5_mtp.pos = 0;
                            g_srv.has_autosave = 0;
                            g_srv.oai_n_ids = 0;
                            snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", id);
                            rewound = 1;
                            new_pos = g_srv.n5_model.pos;
                        } else {
                            g_srv.active_state_id[0] = 0;
                            g_srv.n5_active_effort[0] = 0;
                            err_msg = "load_failed";
                        }
                    } else {
                        rewound = 1;
                        new_pos = prev_pos_hdr > 0 ? prev_pos_hdr : 1;
                    }
                } else if (is_n5_dir || g_srv.is_inkling2 || access(prev_sp, R_OK) != 0) {
                    /* Turn 1 rewind or alt-arch rewind: clean reset + unlink current state */
                    unlink(sp);
                    unlink(kvp);
                    if (n5p[0]) {
                        char n5kv[560]; srv_make_n5_kv_path(n5p, n5kv, sizeof(n5kv));
                        unlink(n5p); unlink(n5kv);
                        if (n5prev[0]) unlink(n5prev);
                    }
                    if (g_srv.loaded) {
                        if (g_srv.is_nemo5) {
                            n5_state_reset(&g_srv.n5_model);
                            n5_sam_reset_session(&g_srv.n5_sam);
                            g_srv.n5_mtp.pos = 0;
                            g_srv.n5_active_effort[0] = 0;
                        } else if (g_srv.is_inkling2) {
                            ik_state_reset(&g_srv.ik_model);
                        } else {
                            q4_state_reset(&g_srv.model.state, g_srv.model.layers);
                            q4_gdn_mark_host_dirty(&g_srv.model);
                            q4_mtp_reset(&g_srv.mtp);
                        }
                    }
                    if (strcmp(g_srv.active_state_id, id) == 0) g_srv.active_state_id[0] = 0;
                    g_srv.oai_n_ids = 0;
                    g_srv.has_autosave = 0;
                    srv_unlink_autosave();
                    rewound = 1;
                    was_reset = 1;
                    new_pos = 0;
                } else {
                    /* Turn 2+ rewind: verify kvlog epoch, atomically swap .prev.q4st -> .q4st, ftruncate .kvlog */
                    q4st_hdr_t phdr;
                    q4kv_hdr_t kh;
                    memset(&phdr, 0, sizeof(phdr));
                    memset(&kh, 0, sizeof(kh));
                    int pfd = open(prev_sp, O_RDONLY);
                    int kfd = open(kvp, O_RDWR);
                    int hdr_ok = (pfd >= 0 && srv_read_all_fd(pfd, &phdr, sizeof(phdr)) == 0 &&
                                  phdr.magic == Q4ST_MAGIC && phdr.ver == Q4ST_VER &&
                                  phdr.kvlog_valid_bytes >= sizeof(q4kv_hdr_t));
                    int kv_ok  = (kfd >= 0 && srv_read_all_fd(kfd, &kh, sizeof(kh)) == 0 &&
                                  kh.magic == Q4KV_MAGIC && kh.ver == Q4ST_VER &&
                                  kh.page_tokens == Q4_KV_PAGE_TOKENS);
                    if (pfd >= 0) close(pfd);
                    if (!hdr_ok || !kv_ok || kh.epoch != phdr.kvlog_epoch) {
                        if (kfd >= 0) close(kfd);
                        unlink(prev_sp);
                        err_msg = "epoch_mismatch";
                    } else if (!srv_kv_fp_compatible(kh.model_fp)) {
                        close(kfd);
                        err_msg = "model_mismatch";
                    } else if (ftruncate(kfd, (off_t)phdr.kvlog_valid_bytes) != 0) {
                        close(kfd);
                        err_msg = "truncate_failed";
                    } else {
                        close(kfd);
                        if (rename(prev_sp, sp) != 0) {
                            err_msg = "rename_failed";
                        } else {
                            if (g_srv.loaded) {
                                if (srv_state_load_file(&g_srv.model, &g_srv.mtp, sp) == 0) {
                                    g_srv.has_autosave = 0;
                                    g_srv.oai_n_ids = 0;
                                    snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", id);
                                    rewound = 1;
                                    new_pos = g_srv.model.state.pos;
                                } else {
                                    err_msg = "load_failed";
                                }
                            } else {
                                /* Engine unloaded: files rewound atomically on disk; next turn auto-loads sp */
                                rewound = 1;
                                new_pos = phdr.pos;
                            }
                        }
                    }
                }
                g_srv.busy = 0;
                pthread_mutex_unlock(&g_srv.mu);
                char js[256];
                if (rewound) {
                    snprintf(js, sizeof(js), "{\"rewound\":true,\"pos\":%d,\"reset\":%s,\"ms\":%.1f}",
                             new_pos, was_reset ? "true" : "false", (now_s() - t0) * 1000.0);
                    send_json_resp(cfd, 200, js);
                } else {
                    snprintf(js, sizeof(js), "{\"rewound\":false,\"error\":\"%s\",\"ms\":%.1f}",
                             err_msg ? err_msg : "rewind_failed", (now_s() - t0) * 1000.0);
                    send_json_resp(cfd, 409, js);
                }
            }
        }
    } else if (strncmp(req, "POST /v1/title", 14) == 0) {
        handle_title_req(cfd, body);
    } else if (strncmp(req, "POST /v1/mtp", 12) == 0) {
        int en = json_get_bool(body, "enabled", 1);
        pthread_mutex_lock(&g_srv.mu);
        int is_n5_mtp = g_srv.is_nemo5 || (!g_srv.loaded && srv_is_nemo5_dir(g_srv.dir));
        if (is_n5_mtp) {
            g_srv.n5_mtp_wanted = en;
            if (g_srv.loaded && g_srv.is_nemo5 && en && !g_srv.n5_mtp.loaded && !g_srv.busy) {
                g_srv.busy = 1;
                char mdir[256];
                snprintf(mdir, sizeof(mdir), "%s", g_srv.dir);
                pthread_mutex_unlock(&g_srv.mu);
                n5_mtp_load(&g_srv.n5_model, &g_srv.n5_mtp,
                            n5_resolve_asset_dir(mdir, "nemo5_mtp_dense_q4.bin"), 0); /* streaming on live toggle to avoid OOM */
                pthread_mutex_lock(&g_srv.mu);
                g_srv.busy = 0;
            }
        } else {
            g_srv.mtp_wanted = en;
        }
        int mtp_on = is_n5_mtp ? (g_srv.n5_mtp_wanted && (!g_srv.loaded || g_srv.n5_mtp.loaded))
                               : (g_srv.mtp_wanted && (!g_srv.loaded || g_srv.mtp.enabled));
        pthread_mutex_unlock(&g_srv.mu);
        char js[64];
        snprintf(js, sizeof(js), "{\"mtp\":%s}", mtp_on ? "true" : "false");
        send_json_resp(cfd, 200, js);
    } else if (strncmp(req, "POST /v1/loop", 13) == 0) {
        char lm_str[16] = "off";
        json_get_string(body, "mode", lm_str, sizeof(lm_str));
        int req_lm = q4_loop_mode_parse(lm_str);
        pthread_mutex_lock(&g_srv.mu);
        g_srv.loop_mode = req_lm;
        if (g_srv.loaded && !g_srv.busy && g_srv.model.loop.loaded) {
            g_srv.model.loop.mode = req_lm;
        }
        int is_alt_lp = g_srv.is_nemo5 || g_srv.is_inkling2 ||
                        (!g_srv.loaded && (srv_is_nemo5_dir(g_srv.dir) || srv_is_inkling2_dir(g_srv.dir)));
        char lpath[512];
        q4_resolve_file(g_srv.dir, "qwen4_loop.bin", lpath, sizeof(lpath));
        int loop_avail = is_alt_lp ? 0 : (g_srv.loaded ? g_srv.model.loop.loaded : (access(lpath, R_OK) == 0));
        int eff_lm = loop_avail ? g_srv.loop_mode : Q4_LOOP_OFF;
        pthread_mutex_unlock(&g_srv.mu);
        char js[96];
        snprintf(js, sizeof(js), "{\"loop_available\":%s,\"loop_mode\":\"%s\"}",
                 loop_avail ? "true" : "false", q4_loop_mode_str(eff_lm));
        send_json_resp(cfd, 200, js);
    } else if (strncmp(req, "POST /v1/unload", 15) == 0) {
        atomic_store(&g_srv.abort_gen, 1);
        int was_busy = 0;
        pthread_mutex_lock(&g_srv.mu);
        if (!g_srv.busy) {
            if (g_srv.loaded && g_srv.is_nemo5 && g_srv.n5_model.pos > 0) {
                char ap[512];
                if (srv_make_n5_state_path("autosave", ap, sizeof(ap)) == 0 &&
                    srv_n5_save_state_with_sam(&g_srv.n5_model, &g_srv.n5_sam, ap) == 0) {
                    g_srv.has_autosave = 1;
                }
            } else if (g_srv.loaded && !g_srv.is_nemo5 && !g_srv.is_inkling2 && g_srv.model.state.pos > 0) {
                char ap[512];
                if (srv_make_state_path("autosave", ap, sizeof(ap)) == 0 &&
                    srv_state_save_file(&g_srv.model, &g_srv.mtp, ap, NULL) == 0) {
                    g_srv.has_autosave = 1;
                }
            }
            srv_unload_locked();
        } else {
            was_busy = 1;
        }
        pthread_mutex_unlock(&g_srv.mu);
        char js[160];
        if (was_busy) {
            snprintf(js, sizeof(js), "{\"unloaded\":false,\"busy\":true,\"mem_avail_mb\":%ld}", get_mem_avail_mb());
            send_json_resp(cfd, 409, js);
        } else {
            snprintf(js, sizeof(js), "{\"unloaded\":true,\"mem_avail_mb\":%ld}", get_mem_avail_mb());
            send_json_resp(cfd, 200, js);
        }
    } else if (strncmp(req, "POST /v1/trim", 13) == 0 && (req[13] == ' ' || req[13] == '\r' || req[13] == '\n')) {
        int drop = (int)json_get_num(body, "drop_slots", 0);
        int freed = 0, rem_t1 = 0, rem_t2 = 0, was_busy = 0;
        size_t trimmed_mb = 0;
        pthread_mutex_lock(&g_srv.mu);
        if (g_srv.busy) {
            was_busy = 1;
            if (g_srv.loaded && g_srv.is_nemo5) {
                rem_t1 = g_srv.n5_model.ecache.n_t1;
                rem_t2 = g_srv.n5_model.ecache.n_slots - g_srv.n5_model.ecache.n_t1;
                if (rem_t2 < 0) rem_t2 = 0;
            } else if (g_srv.loaded && !g_srv.is_inkling2) {
                rem_t1 = g_srv.model.experts.n_tier1;
                rem_t2 = g_srv.model.experts.n_slots - g_srv.model.experts.n_tier1;
                if (rem_t2 < 0) rem_t2 = 0;
            }
        } else if (g_srv.loaded && g_srv.is_nemo5) {
            int cur_t2 = g_srv.n5_model.ecache.n_slots - g_srv.n5_model.ecache.n_t1;
            if (cur_t2 < 0) cur_t2 = 0;
            if (drop <= 0) drop = cur_t2 / 2;
            if (drop > cur_t2) drop = cur_t2;
            if (drop > 0) freed = n5_ecache_shrink_t2(&g_srv.n5_model, drop);
            rem_t1 = g_srv.n5_model.ecache.n_t1;
            rem_t2 = g_srv.n5_model.ecache.n_slots - g_srv.n5_model.ecache.n_t1;
            if (rem_t2 < 0) rem_t2 = 0;
            trimmed_mb = (size_t)((double)freed * (g_srv.n5_model.exp_stride / (1024.0 * 1024.0)) + 0.5);
        } else if (g_srv.loaded && !g_srv.is_inkling2) {
            expert_cache_t *ec = &g_srv.model.experts;
            int t1_before = ec->n_tier1;
            int t2_before = ec->n_slots - ec->n_tier1;
            if (t2_before < 0) t2_before = 0;
            if (drop <= 0) {
                if (ec->n_t2_chunks > 0) {
                    int keep_c = ec->n_t2_chunks / 2;
                    expert_cache_shrink_tier2(ec, keep_c);
                    int t2_after = ec->n_slots - ec->n_tier1;
                    if (t2_after < 0) t2_after = 0;
                    freed = t2_before - t2_after;
                    trimmed_mb = (size_t)((double)freed * 1.6875 + 0.5);
                } else if (g_srv.mtp.enabled && !g_srv.mtp.sam_only) {
                    size_t mb_m = q4_mtp_unload_weights_keep_sam(&g_srv.mtp);
                    trimmed_mb += mb_m;
                    freed = (mb_m > 0) ? (int)((mb_m * 1048576ULL + 1769471ULL) / 1769472ULL) : 0;
                } else if (ec->n_tier1 > 0) {
                    size_t mb = expert_cache_shrink_t1(ec, 1u);
                    trimmed_mb += mb;
                    freed = t1_before - ec->n_tier1;
                }
            } else {
                while (ec->n_t2_chunks > 0 && freed < drop) {
                    int prev_slots = ec->n_slots;
                    expert_cache_shrink_tier2(ec, ec->n_t2_chunks - 1);
                    freed += (prev_slots - ec->n_slots);
                }
                trimmed_mb = (size_t)((double)freed * 1.6875 + 0.5);
                if (freed < drop && g_srv.mtp.enabled && !g_srv.mtp.sam_only) {
                    size_t mb_m = q4_mtp_unload_weights_keep_sam(&g_srv.mtp);
                    trimmed_mb += mb_m;
                    freed += (mb_m > 0) ? (int)((mb_m * 1048576ULL + 1769471ULL) / 1769472ULL) : 0;
                }
                if (freed < drop && ec->n_tier1 > 0) {
                    int need_slots = drop - freed;
                    size_t target_mb = ((size_t)need_slots * 1769472ULL + 1048575ULL) / 1048576ULL;
                    if (target_mb < 1u) target_mb = 1u;
                    size_t mb = expert_cache_shrink_t1(ec, target_mb);
                    trimmed_mb += mb;
                    freed += (t1_before - ec->n_tier1);
                }
            }
            rem_t1 = ec->n_tier1;
            rem_t2 = ec->n_slots - ec->n_tier1;
            if (rem_t2 < 0) rem_t2 = 0;
        }
        pthread_mutex_unlock(&g_srv.mu);
        char js[224];
        if (was_busy) {
            snprintf(js, sizeof(js),
                     "{\"trimmed\":0,\"trimmed_mb\":0,\"busy\":true,\"t1_slots\":%d,\"t2_slots\":%d,\"mem_avail_mb\":%ld}",
                     rem_t1, rem_t2, get_mem_avail_mb());
        } else {
            snprintf(js, sizeof(js),
                     "{\"trimmed\":%d,\"trimmed_mb\":%zu,\"t1_slots\":%d,\"t2_slots\":%d,\"mem_avail_mb\":%ld}",
                     freed, trimmed_mb, rem_t1, rem_t2, get_mem_avail_mb());
        }
        send_json_resp(cfd, 200, js);
    } else if (strncmp(req, "POST /v1/mode", 13) == 0 && (req[13] == ' ' || req[13] == '\r' || req[13] == '\n')) {
        char mode[32] = {0};
        json_get_string(body, "mode", mode, sizeof(mode));
        pthread_mutex_lock(&g_srv.mu);
        int is_alt_mode = g_srv.is_nemo5 || g_srv.is_inkling2 ||
                          srv_is_nemo5_dir(g_srv.dir) || srv_is_inkling2_dir(g_srv.dir);
        if (!g_srv.busy && !g_srv.loading && !is_alt_mode) {
            char d8[384], dq4[384];
            snprintf(d8, sizeof(d8), "%s/qwen4_dense.bin", g_srv.dir);
            snprintf(dq4, sizeof(dq4), "%s/qwen4_dense_q4.bin", g_srv.dir);
            if (strcmp(mode, "8bit") == 0 && access(d8, R_OK) == 0) {
                snprintf(g_srv.dense_name, sizeof(g_srv.dense_name), "qwen4_dense.bin");
                g_srv.cache_mb = 1280;
            } else if (access(dq4, R_OK) == 0) {
                snprintf(g_srv.dense_name, sizeof(g_srv.dense_name), "qwen4_dense_q4.bin");
                g_srv.cache_mb = g_srv.standalone_npu ? 2048 : 2304;
            } else if (access(d8, R_OK) == 0) {
                snprintf(g_srv.dense_name, sizeof(g_srv.dense_name), "qwen4_dense.bin");
                g_srv.cache_mb = 1280;
            }
            g_srv.model_fp = srv_compute_model_fp(g_srv.dir);
            srv_unload_locked();
            g_srv.has_autosave = 0;
            g_srv.active_state_id[0] = 0;
            srv_unlink_autosave();
        }
        int is_q4 = is_alt_mode ? 1 : (strstr(g_srv.dense_name, "_q4") != NULL);
        pthread_mutex_unlock(&g_srv.mu);
        char js[128];
        snprintf(js, sizeof(js), "{\"mode\":\"%s\"}", is_q4 ? "4bit" : "8bit");
        send_json_resp(cfd, 200, js);
    } else if (strncmp(req, "POST /v1/model", 14) == 0 && (req[14] == ' ' || req[14] == '\r' || req[14] == '\n')) {
        char new_dir[256] = {0};
        json_get_string(body, "dir", new_dir, sizeof(new_dir));
        if (!srv_validate_model_dir(new_dir)) {
            send_json_resp(cfd, 400, "{\"ok\":false,\"error\":\"invalid_model_dir\"}");
        } else {
            pthread_mutex_lock(&g_srv.mu);
            /* If a background auto-title request is running, abort it and wait briefly before switching */
            for (int w = 0; g_srv.busy && g_srv.busy_kind == 2 && w < 100; w++) {
                atomic_store(&g_srv.abort_gen, 1);
                pthread_mutex_unlock(&g_srv.mu);
                usleep(20000);
                pthread_mutex_lock(&g_srv.mu);
            }
            if (g_srv.busy || g_srv.loading) {
                pthread_mutex_unlock(&g_srv.mu);
                send_json_resp(cfd, 409, "{\"ok\":false,\"error\":\"busy\"}");
            } else {
                int changed = (strcmp(g_srv.dir, new_dir) != 0);
                if (changed) {
                    srv_unload_locked();
                    snprintf(g_srv.dir, sizeof(g_srv.dir), "%s", new_dir);
                    srv_pick_available_dense_locked();
                    g_srv.model_fp = srv_compute_model_fp(g_srv.dir);
                    g_srv.has_autosave = 0;
                    g_srv.active_state_id[0] = 0;
                    srv_unlink_autosave();
                    HEXA_LOG("[HEXA-SRV] Switched model dir -> %s (fp=0x%08x)", g_srv.dir, g_srv.model_fp);
                }
                int is_n5_dir = srv_is_nemo5_dir(g_srv.dir);
                int is_alt_dir = is_n5_dir || srv_is_inkling2_dir(g_srv.dir);
                char vpath[512], lpath[512];
                int vision_ready = 0;
                if (is_n5_dir) {
                    n5_resolve_asset(g_srv.dir, "nemo5_vision_q4.bin", vpath, sizeof(vpath));
                    vision_ready = (access(vpath, R_OK) == 0);
                } else if (!is_alt_dir) {
                    q4_resolve_file(g_srv.dir, "qwen4_vision.bin", vpath, sizeof(vpath));
                    vision_ready = (access(vpath, R_OK) == 0);
                }
                q4_resolve_file(g_srv.dir, "qwen4_loop.bin", lpath, sizeof(lpath));
                int loop_available = is_alt_dir ? 0 : (access(lpath, R_OK) == 0);
                int loop_mode = loop_available ? g_srv.loop_mode : Q4_LOOP_OFF;
                char cur_dir[256];
                snprintf(cur_dir, sizeof(cur_dir), "%s", g_srv.dir);
                uint32_t cur_fp = g_srv.model_fp;
                pthread_mutex_unlock(&g_srv.mu);
                char dir_esc[512];
                json_escape_str(cur_dir, dir_esc, sizeof(dir_esc));
                char js[896];
                snprintf(js, sizeof(js),
                    "{\"ok\":true,\"changed\":%s,\"model_dir\":\"%s\",\"model_fp\":\"%08x\","
                    "\"vision_ready\":%s,\"loop_available\":%s,\"loop_mode\":\"%s\"}",
                    changed ? "true" : "false", dir_esc, cur_fp,
                    vision_ready ? "true" : "false", loop_available ? "true" : "false",
                    q4_loop_mode_str(loop_mode));
                send_json_resp(cfd, 200, js);
            }
        }
    } else if (strncmp(req, "POST /v1/vision_prewarm", 23) == 0) {
        handle_vision_prewarm(cfd, body);
    } else if (strncmp(req, "POST /v1/cartridge/save", 23) == 0) {
        char id[64] = {0};
        json_get_string(body, "id", id, sizeof(id));
        int start_pos = (int)json_get_num(body, "start_pos", 0);
        int n_toks    = (int)json_get_num(body, "n_toks", 0);
        char cpath[512];
        if (!id[0] || srv_make_n5_cart_path(id, cpath, sizeof(cpath)) != 0) {
            send_json_resp(cfd, 400, "{\"ok\":false,\"error\":\"invalid_id\"}");
        } else {
            pthread_mutex_lock(&g_srv.mu);
            double t0 = now_s();
            int rc = -1;
            size_t bytes = 0;
            if (g_srv.loaded && g_srv.is_nemo5 && !g_srv.busy) {
                if (start_pos < 0) start_pos = 0;
                if (n_toks <= 0) n_toks = g_srv.n5_model.pos - start_pos;
                g_srv.n5_model.state_model_fp = g_srv.model_fp;
                rc = n5_cartridge_save(&g_srv.n5_model, cpath, start_pos, n_toks);
                if (rc == 0) {
                    struct stat st;
                    if (stat(cpath, &st) == 0) bytes = (size_t)st.st_size;
                }
            }
            pthread_mutex_unlock(&g_srv.mu);
            char js[256];
            snprintf(js, sizeof(js), "{\"ok\":%s,\"n_toks\":%d,\"bytes\":%zu,\"ms\":%.1f}",
                     rc == 0 ? "true" : "false", rc == 0 ? n_toks : 0, bytes, (now_s() - t0) * 1000.0);
            send_json_resp(cfd, rc == 0 ? 200 : 409, js);
        }
    } else if (strncmp(req, "POST /v1/cartridge/mount", 24) == 0) {
        char id[64] = {0}, sess_id[64] = {0};
        json_get_string(body, "id", id, sizeof(id));
        json_get_string(body, "session_id", sess_id, sizeof(sess_id));
        char cpath[512];
        if (!id[0] || srv_make_n5_cart_path(id, cpath, sizeof(cpath)) != 0) {
            send_json_resp(cfd, 400, "{\"ok\":false,\"error\":\"invalid_id\"}");
        } else {
            pthread_mutex_lock(&g_srv.mu);
            double t0 = now_s();
            int mounted = -1, cur_pos = 0;
            if (!g_srv.busy) {
                g_srv.busy = 1;
                if (!g_srv.loaded) srv_ensure_loaded_locked();
                if (g_srv.loaded && g_srv.is_nemo5) {
                    if (sess_id[0] && strcmp(g_srv.active_state_id, sess_id) != 0) {
                        char sp[512];
                        if (srv_make_n5_state_path(sess_id, sp, sizeof(sp)) == 0 &&
                            srv_n5_load_state_with_sam(&g_srv.n5_model, &g_srv.n5_sam, sp) == 0) {
                            snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", sess_id);
                        } else {
                            n5_state_reset(&g_srv.n5_model);
                            n5_sam_reset_session(&g_srv.n5_sam);
                            snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", sess_id);
                        }
                    }
                    g_srv.n5_model.state_model_fp = g_srv.model_fp;
                    mounted = n5_cartridge_mount(&g_srv.n5_model, cpath);
                    if (mounted > 0) {
                        g_srv.oai_n_ids = 0;
                        g_srv.n5_mtp.pos = 0;
                    }
                    cur_pos = g_srv.n5_model.pos;
                }
                g_srv.busy = 0;
            }
            pthread_mutex_unlock(&g_srv.mu);
            char js[256];
            snprintf(js, sizeof(js), "{\"ok\":%s,\"mounted_toks\":%d,\"pos\":%d,\"ms\":%.1f}",
                     mounted > 0 ? "true" : "false", mounted > 0 ? mounted : 0, cur_pos, (now_s() - t0) * 1000.0);
            send_json_resp(cfd, mounted > 0 ? 200 : 409, js);
        }
    } else if (strncmp(req, "POST /v1/council/commit", 23) == 0) {
        handle_council_commit(cfd, body);
    } else if (strncmp(req, "POST /v1/council", 16) == 0) {
        handle_council_sse(cfd, body, body_len);
    } else if (strncmp(req, "POST /v1/chat/completions", 25) == 0) {
        handle_oai_chat_completions(cfd, body, body_len);
    } else if (strncmp(req, "POST /v1/chat", 13) == 0) {
        handle_chat_sse(cfd, body, body_len);
    } else {
        send_json_resp(cfd, 404, "{\"error\":\"not_found\"}");
    }

    free(req);
    close(cfd);
    return NULL;
}

static void handle_council_sse(int cfd, const char *body, size_t body_len) {
    (void)body_len;
    const size_t msg_cap = 1048576;
    char *msg = (char *)calloc(1, msg_cap);
    char *sys_prompt = (char *)calloc(1, 65536);
    if (!msg || !sys_prompt) { free(msg); free(sys_prompt); send_json_resp(cfd, 500, "{\"error\":\"oom\"}"); return; }

    json_get_string(body, "message", msg, msg_cap);
    json_get_string(body, "system", sys_prompt, 65536);
    char session_id[64] = {0};
    if (json_get_string(body, "state_id", session_id, sizeof(session_id)) <= 0) {
        json_get_string(body, "session_id", session_id, sizeof(session_id));
    }
    char req_model_dir[256] = {0};
    int has_model_dir = (json_get_string(body, "model_dir", req_model_dir, sizeof(req_model_dir)) > 0);
    char roles[Q4_COUNCIL_MAX_B][64];
    memset(roles, 0, sizeof(roles));
    int n_roles = json_get_str_array(body, "roles", roles, Q4_COUNCIL_MAX_B);
    const char *def_roles[Q4_COUNCIL_MAX_B] = { "Davacı", "Davalı", "Hâkim" };
    for (int i = 0; i < Q4_COUNCIL_MAX_B; i++) {
        if (i >= n_roles || !roles[i][0]) snprintf(roles[i], sizeof(roles[i]), "%s", def_roles[i]);
    }
    int think = json_get_bool(body, "think", 0);
    int reset = json_get_bool(body, "reset", 0);
    int max_tokens = (int)json_get_num(body, "max_tokens", 256);
    if (max_tokens < 16) max_tokens = 16;
    if (max_tokens > 1536) max_tokens = 1536;
    float temp = (float)json_get_num(body, "temp", 0.60);
    if (temp < 0.0f) temp = 0.0f;
    if (temp > 2.0f) temp = 2.0f;

    const char *sse_hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    if (send_all(cfd, sse_hdr, strlen(sse_hdr)) != 0) { free(msg); free(sys_prompt); return; }

    pthread_mutex_lock(&g_srv.mu);
    for (int w = 0; g_srv.busy && g_srv.busy_kind == 2 && w < 100; w++) {
        atomic_store(&g_srv.abort_gen, 1);
        pthread_mutex_unlock(&g_srv.mu);
        usleep(20000);
        pthread_mutex_lock(&g_srv.mu);
    }
    if (g_srv.busy) {
        pthread_mutex_unlock(&g_srv.mu);
        free(msg); free(sys_prompt);
        const char *eb = "data: {\"error\":\"busy\"}\n\n";
        send_all(cfd, eb, strlen(eb));
        return;
    }
    g_srv.busy = 1;
    g_srv.busy_kind = 1;
    g_srv.oai_n_ids = 0;
    atomic_store(&g_srv.abort_gen, 0);

    if (has_model_dir && srv_validate_model_dir(req_model_dir) && strcmp(g_srv.dir, req_model_dir) != 0) {
        srv_unload_locked();
        snprintf(g_srv.dir, sizeof(g_srv.dir), "%s", req_model_dir);
        srv_pick_available_dense_locked();
        g_srv.model_fp = srv_compute_model_fp(g_srv.dir);
        g_srv.has_autosave = 0;
        g_srv.active_state_id[0] = 0;
        srv_unlink_autosave();
    }
    if (!g_srv.loaded) {
        const char *ev = "data: {\"status\":\"loading\"}\n\n";
        send_all(cfd, ev, strlen(ev));
        if (srv_ensure_loaded_locked() != 0) {
            g_srv.busy = 0; g_srv.busy_kind = 0;
            pthread_mutex_unlock(&g_srv.mu);
            free(msg); free(sys_prompt);
            const char *eb = "data: {\"error\":\"load_failed\"}\n\n";
            send_all(cfd, eb, strlen(eb));
            return;
        }
    }
    if (g_srv.is_nemo5 || g_srv.is_inkling2) {
        g_srv.busy = 0; g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        free(msg); free(sys_prompt);
        const char *eb = "data: {\"error\":\"swift_only\"}\n\n";
        send_all(cfd, eb, strlen(eb));
        return;
    }

    q4_model_t *m = &g_srv.model;
    srv_council_clear_locked();
    m->lm_topk_hint = Q4_LM_TOPK;

    if (reset) {
        q4_state_reset(&m->state, m->layers);
        q4_gdn_mark_host_dirty(m);
        q4_mtp_reset(&g_srv.mtp);
        g_srv.has_autosave = 0;
        g_srv.active_state_id[0] = 0;
        srv_unlink_autosave();
        if (session_id[0]) srv_unlink_all_session_states(session_id);
    } else if (session_id[0] && (m->state.pos == 0 || strcmp(g_srv.active_state_id, session_id) != 0)) {
        char sp[512];
        if (srv_make_state_path(session_id, sp, sizeof(sp)) == 0 &&
            srv_state_load_file(m, &g_srv.mtp, sp) == 0) {
            snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", session_id);
            g_srv.has_autosave = 0;
        } else if (m->state.pos > 0) {
            q4_state_reset(&m->state, m->layers);
            q4_gdn_mark_host_dirty(m);
            q4_mtp_reset(&g_srv.mtp);
            g_srv.active_state_id[0] = 0;
        }
    }

    int need_turn_sep = (m->state.pos > 0);
    int want_sys = (!need_turn_sep && sys_prompt[0] != 0);
    const int ids_cap = (int)(strlen(msg) + strlen(sys_prompt) + 1024);
    int32_t *ids = (int32_t *)malloc((size_t)ids_cap * sizeof(int32_t));
    if (!ids) {
        g_srv.busy = 0; g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        free(msg); free(sys_prompt);
        const char *eb = "data: {\"error\":\"oom\"}\n\n";
        send_all(cfd, eb, strlen(eb));
        return;
    }

    int n_ids = 0;
    if (want_sys) {
        ids[n_ids++] = Q4_TOK_IM_START;
        n_ids += q4_tok_encode(&m->tok, "system\n", ids + n_ids, ids_cap - n_ids - 128);
        n_ids += q4_tok_encode(&m->tok, sys_prompt, ids + n_ids, ids_cap - n_ids - 128);
        ids[n_ids++] = Q4_TOK_IM_END;
        n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 64);
    }
    if (need_turn_sep && n_ids < ids_cap - 64) {
        ids[n_ids++] = Q4_TOK_IM_END;
        n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 32);
    }
    ids[n_ids++] = Q4_TOK_IM_START;
    n_ids += q4_tok_encode(&m->tok, "user\n", ids + n_ids, ids_cap - n_ids - 64);
    n_ids += q4_tok_encode(&m->tok, msg, ids + n_ids, ids_cap - n_ids - 64);
    ids[n_ids++] = Q4_TOK_IM_END;
    n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 32);
    ids[n_ids++] = Q4_TOK_IM_START;
    n_ids += q4_tok_encode(&m->tok, "assistant\n", ids + n_ids, ids_cap - n_ids - 16);
    free(msg); free(sys_prompt);

    if (m->state.pos + n_ids + max_tokens + 64 >= m->state.max_seq) {
        q4_state_reset(&m->state, m->layers);
        q4_gdn_mark_host_dirty(m);
        q4_mtp_reset(&g_srv.mtp);
    }

    int saved_loop_mode = m->loop.mode;
    m->loop.mode = Q4_LOOP_OFF;
    cpu_pool_set_active(&m->pool, 1);

    char pev[128];
    snprintf(pev, sizeof(pev), "data: {\"status\":\"prefill\",\"done\":0,\"total\":%d}\n\n", n_ids);
    send_all(cfd, pev, strlen(pev));
    q4_prefill_chunked_vis_multi_ex(m, ids, n_ids, NULL, 0,
                                    g_srv.logits, NULL, 0,
                                    &g_srv.abort_gen,
                                    (n_ids > Q4_MAX_BATCH) ? srv_prefill_progress_cb : NULL,
                                    (void *)(intptr_t)cfd);
    free(ids);

    if (!atomic_load(&g_srv.abort_gen)) {
        int c_before = m->experts.n_t2_chunks;
        long av_before = get_mem_avail_mb();
        while (m->experts.n_t2_chunks > 0 && get_mem_avail_mb() < 1050L) {
            expert_cache_shrink_tier2(&m->experts, m->experts.n_t2_chunks - 1);
        }
        if (m->experts.n_t2_chunks != c_before) {
            HEXA_LOG("[COUNCIL] Auto-trimmed Tier-2 %d->%d chunks (MemAvail %ld->%ld MB)",
                     c_before, m->experts.n_t2_chunks, av_before, get_mem_avail_mb());
        }
    }
    int ok_init = (!atomic_load(&g_srv.abort_gen) && q4_council_init(m, &g_srv.council) == 0);
    if (!ok_init) {
        m->loop.mode = saved_loop_mode;
        srv_q4_cdsp_power_mode(m, Q4_PWR_IDLE);
        cpu_pool_set_active(&m->pool, 0);
        g_srv.busy = 0; g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        const char *eb = atomic_load(&g_srv.abort_gen) ? "data: {\"done\":true,\"total_tok_s\":0.0}\n\n"
                                                       : "data: {\"error\":\"oom\"}\n\n";
        send_all(cfd, eb, strlen(eb));
        return;
    }

    snprintf(g_srv.council_state_id, sizeof(g_srv.council_state_id), "%s", session_id);
    memcpy(g_srv.council_roles, roles, sizeof(roles));

    int32_t suf_ids[Q4_COUNCIL_MAX_B][160];
    int     n_suf[Q4_COUNCIL_MAX_B];
    int32_t toks[Q4_COUNCIL_MAX_B];
    int     gen[Q4_COUNCIL_MAX_B] = {0, 0, 0};
    int     in_think[Q4_COUNCIL_MAX_B] = {think, think, think};
    uint8_t utf_buf[Q4_COUNCIL_MAX_B][64];
    size_t  utf_len[Q4_COUNCIL_MAX_B] = {0, 0, 0};
    int32_t recent[Q4_COUNCIL_MAX_B][64];
    int     n_recent[Q4_COUNCIL_MAX_B] = {0, 0, 0};
    double  br_tok_s[Q4_COUNCIL_MAX_B] = {0.0, 0.0, 0.0};
    int     br_done[Q4_COUNCIL_MAX_B] = {0, 0, 0};
    const int delta_tok_cap = Q4_COUNCIL_MAX_DELTA_PAGES * Q4_KV_PAGE_TOKENS - 4;

    uint32_t active_mask = 0x7u;
    for (int b = 0; b < Q4_COUNCIL_MAX_B; b++) {
        char sbuf[160];
        snprintf(sbuf, sizeof(sbuf), "[Bakış açısı: %s]\n", roles[b]);
        int ns = q4_tok_encode(&m->tok, sbuf, suf_ids[b], 150);
        if (ns < 0) ns = 0;
        suf_ids[b][ns++] = Q4_TOK_THINK_S;
        if (!think) suf_ids[b][ns++] = Q4_TOK_THINK_E;
        n_suf[b] = ns;
        if (ns > 1) {
            if (q4_council_prefill_branch_suffix(m, &g_srv.council, b, suf_ids[b], ns - 1, NULL) != 0) {
                active_mask &= ~(1u << b);
                br_done[b] = 1;
                continue;
            }
        }
        toks[b] = suf_ids[b][ns - 1];
    }

    srv_q4_cdsp_power_mode(m, srv_q4_pick_decode_pwr());
    double td0 = now_s();
    float *lptrs[Q4_COUNCIL_MAX_B] = {
        g_srv.logits,
        g_srv.logits + (size_t)Q4_VOCAB,
        g_srv.logits + (size_t)2 * Q4_VOCAB
    };
    int total_gen = 0;

    while (active_mask != 0u && !atomic_load(&g_srv.abort_gen)) {
        if (q4_forward_council_step(m, &g_srv.council, toks, active_mask, lptrs) != 0) break;
        for (int b = 0; b < Q4_COUNCIL_MAX_B; b++) {
            if ((active_mask & (1u << b)) == 0u) continue;
            int32_t next_t = srv_sample_token_m(m, b, lptrs[b], temp, recent[b], n_recent[b]);
            if (next_t == Q4_TOK_EOS || next_t == Q4_TOK_IM_END) {
                if (utf_len[b] > 0) {
                    sse_send_branch_text_event(cfd, b, in_think[b] ? "think" : "t", utf_buf[b], utf_len[b]);
                    utf_len[b] = 0;
                }
                double dt = now_s() - td0;
                br_tok_s[b] = (gen[b] > 0 && dt > 0.001) ? ((double)gen[b] / dt) : 0.0;
                char dev[128];
                snprintf(dev, sizeof(dev), "data: {\"branch\":%d,\"done\":true,\"tokens\":%d,\"tok_s\":%.2f}\n\n",
                         b, gen[b], br_tok_s[b]);
                send_all(cfd, dev, strlen(dev));
                active_mask &= ~(1u << b);
                br_done[b] = 1;
                continue;
            }
            if (in_think[b] && next_t == Q4_TOK_THINK_E) {
                if (utf_len[b] > 0) {
                    sse_send_branch_text_event(cfd, b, "think", utf_buf[b], utf_len[b]);
                    utf_len[b] = 0;
                }
                in_think[b] = 0;
            } else if (next_t != Q4_TOK_THINK_S) {
                uint16_t plen = 0;
                const uint8_t *piece = q4_tok_decode(&m->tok, next_t, &plen);
                if (piece && plen > 0) {
                    size_t psz = (size_t)plen;
                    if (utf_len[b] + psz >= sizeof(utf_buf[b])) {
                        sse_send_branch_text_event(cfd, b, in_think[b] ? "think" : "t", utf_buf[b], utf_len[b]);
                        utf_len[b] = 0;
                    }
                    if (psz < sizeof(utf_buf[b])) {
                        memcpy(utf_buf[b] + utf_len[b], piece, psz);
                        utf_len[b] += psz;
                        size_t ok = utf8_complete_prefix(utf_buf[b], utf_len[b]);
                        if (ok > 0) {
                            sse_send_branch_text_event(cfd, b, in_think[b] ? "think" : "t", utf_buf[b], ok);
                            if (ok < utf_len[b]) memmove(utf_buf[b], utf_buf[b] + ok, utf_len[b] - ok);
                            utf_len[b] -= ok;
                        }
                    } else {
                        sse_send_branch_text_event(cfd, b, in_think[b] ? "think" : "t", piece, psz);
                    }
                }
            }
            if (n_recent[b] < 64) recent[b][n_recent[b]++] = next_t;
            else { memmove(recent[b], recent[b] + 1, 63 * sizeof(int32_t)); recent[b][63] = next_t; }
            toks[b] = next_t;
            gen[b]++;
            total_gen++;
            if (gen[b] >= max_tokens ||
                g_srv.council.branch_pos[b] + 2 >= m->state.max_seq ||
                g_srv.council.branch_pos[b] - g_srv.council.shared_pos >= delta_tok_cap) {
                if (utf_len[b] > 0) {
                    sse_send_branch_text_event(cfd, b, in_think[b] ? "think" : "t", utf_buf[b], utf_len[b]);
                    utf_len[b] = 0;
                }
                double dt = now_s() - td0;
                br_tok_s[b] = (gen[b] > 0 && dt > 0.001) ? ((double)gen[b] / dt) : 0.0;
                char dev[128];
                snprintf(dev, sizeof(dev), "data: {\"branch\":%d,\"done\":true,\"tokens\":%d,\"tok_s\":%.2f}\n\n",
                         b, gen[b], br_tok_s[b]);
                send_all(cfd, dev, strlen(dev));
                active_mask &= ~(1u << b);
                br_done[b] = 1;
            }
        }
    }

    double tot_dt = now_s() - td0;
    double tot_tok_s = (total_gen > 0 && tot_dt > 0.001) ? ((double)total_gen / tot_dt) : 0.0;
    for (int b = 0; b < Q4_COUNCIL_MAX_B; b++) {
        if (utf_len[b] > 0) {
            sse_send_branch_text_event(cfd, b, in_think[b] ? "think" : "t", utf_buf[b], utf_len[b]);
            utf_len[b] = 0;
        }
        if (!br_done[b]) {
            br_tok_s[b] = (gen[b] > 0 && tot_dt > 0.001) ? ((double)gen[b] / tot_dt) : 0.0;
            char dev[128];
            snprintf(dev, sizeof(dev), "data: {\"branch\":%d,\"done\":true,\"tokens\":%d,\"tok_s\":%.2f}\n\n",
                     b, gen[b], br_tok_s[b]);
            send_all(cfd, dev, strlen(dev));
        }
    }

    if (atomic_load(&g_srv.abort_gen) || total_gen == 0) {
        srv_council_clear_locked();
    }

    m->loop.mode = saved_loop_mode;
    srv_q4_cdsp_power_mode(m, Q4_PWR_IDLE);
    cpu_pool_set_active(&m->pool, 0);
    g_srv.last_tok_s = tot_tok_s;
    g_srv.last_active_s = now_s();
    g_srv.busy = 0;
    g_srv.busy_kind = 0;
    int shared_pos = m->state.pos;
    pthread_mutex_unlock(&g_srv.mu);

    char ev[512];
    snprintf(ev, sizeof(ev),
             "data: {\"done\":true,\"total_tok_s\":%.2f,\"pos\":%d,\"mem_avail_mb\":%ld,"
             "\"branches\":[{\"branch\":0,\"tokens\":%d,\"tok_s\":%.2f},"
             "{\"branch\":1,\"tokens\":%d,\"tok_s\":%.2f},"
             "{\"branch\":2,\"tokens\":%d,\"tok_s\":%.2f}]}\n\n",
             tot_tok_s, shared_pos, get_mem_avail_mb(),
             gen[0], br_tok_s[0], gen[1], br_tok_s[1], gen[2], br_tok_s[2]);
    send_all(cfd, ev, strlen(ev));
}

static void handle_council_commit(int cfd, const char *body) {
    int branch = (int)json_get_num(body, "branch", -1);
    if (branch < 0 || branch >= Q4_COUNCIL_MAX_B) {
        send_json_resp(cfd, 400, "{\"ok\":false,\"error\":\"bad_branch\"}");
        return;
    }
    pthread_mutex_lock(&g_srv.mu);
    if (!g_srv.loaded || g_srv.busy || g_srv.is_nemo5 || g_srv.is_inkling2 || !g_srv.council.active) {
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 409, "{\"ok\":false,\"error\":\"no_council\"}");
        return;
    }
    int rc = q4_council_commit(&g_srv.model, &g_srv.council, branch);
    if (rc != 0) {
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 500, "{\"ok\":false,\"error\":\"commit_failed\"}");
        return;
    }
    q4_mtp_reset(&g_srv.mtp);
    g_srv.oai_n_ids = 0;
    int pos = g_srv.model.state.pos;
    char sid[64];
    snprintf(sid, sizeof(sid), "%s", g_srv.council_state_id);
    if (sid[0]) snprintf(g_srv.active_state_id, sizeof(g_srv.active_state_id), "%s", sid);
    g_srv.council_state_id[0] = 0;
    g_srv.last_active_s = now_s();
    int do_save = (sid[0] && pos > 0);
    if (do_save) {
        char sp[512];
        if (srv_make_state_path(sid, sp, sizeof(sp)) == 0) {
            size_t saved_bytes = 0;
            (void)srv_state_save_file(&g_srv.model, &g_srv.mtp, sp, &saved_bytes);
        }
    }
    pthread_mutex_unlock(&g_srv.mu);
    char js[160];
    snprintf(js, sizeof(js), "{\"ok\":true,\"branch\":%d,\"pos\":%d}", branch, pos);
    send_json_resp(cfd, 200, js);
}

static void *idle_watchdog_thread(void *arg) {
    (void)arg;
    while (!atomic_load(&g_srv.stop_server)) {
        sleep(15);
        pthread_mutex_lock(&g_srv.mu);
        if (g_srv.loaded && !g_srv.busy && (now_s() - g_srv.last_active_s) > 300.0) {
            if (g_srv.is_nemo5 && g_srv.n5_model.pos > 0) {
                char ap[512];
                if (srv_make_n5_state_path("autosave", ap, sizeof(ap)) == 0 &&
                    srv_n5_save_state_with_sam(&g_srv.n5_model, &g_srv.n5_sam, ap) == 0) {
                    g_srv.has_autosave = 1;
                    HEXA_LOG("[HEXA-SRV] Auto-saved Nemo5 idle checkpoint (pos=%d)", g_srv.n5_model.pos);
                }
            } else if (!g_srv.is_inkling2 && !g_srv.is_nemo5 && g_srv.model.state.pos > 0) {
                char ap[512];
                size_t bytes = 0;
                if (srv_make_state_path("autosave", ap, sizeof(ap)) == 0 &&
                    srv_state_save_file(&g_srv.model, &g_srv.mtp, ap, &bytes) == 0) {
                    g_srv.has_autosave = 1;
                    HEXA_LOG("[HEXA-SRV] Auto-saved idle checkpoint (%zu bytes, pos=%d)", bytes, g_srv.model.state.pos);
                }
            }
            HEXA_LOG("[HEXA-SRV] 5m idle -> auto-unloading model to free RAM");
            srv_unload_locked();
        } else if (g_srv.loaded && !g_srv.busy && g_srv.is_nemo5 && g_srv.n5_hot_dirty &&
                   (now_s() - g_srv.last_active_s) > 45.0) {
            if ((g_ec_save_hot || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
                char hpath[512];
                srv_n5_hot_path(hpath, sizeof(hpath));
                n5_ec_save_hot(&g_srv.n5_model.ecache, hpath);
                HEXA_LOG("[HEXA-SRV] Deferred idle flush of Nemo5 hot-expert profile");
            }
            g_srv.n5_hot_dirty = 0;
        } else if (g_srv.loaded && !g_srv.busy && !g_srv.is_nemo5 && !g_srv.is_inkling2 && g_srv.q4_hot_dirty &&
                   (now_s() - g_srv.last_active_s) > 45.0) {
            if ((g_ec_save_hot || g_srv.standalone_npu) && g_srv.state_dir[0] && g_srv.model_fp != 0u) {
                char hpath[512];
                snprintf(hpath, sizeof(hpath), "%s/hot_%08x.bin", g_srv.state_dir, g_srv.model_fp);
                ec_save_hot_experts_path(&g_srv.model.experts, hpath, 512);
                HEXA_LOG("[HEXA-SRV] Deferred idle flush of Qwen4 hot-expert profile");
            }
            g_srv.q4_hot_dirty = 0;
        }
        pthread_mutex_unlock(&g_srv.mu);
    }
    return NULL;
}

static int run_http_server_ex(int port, const char *dir, const char *dense_name, const char *state_dir,
                              int nthreads, int cache_mb, int max_seq, int use_npu, int npu_moe_only, int standalone) {
    signal(SIGPIPE, SIG_IGN);
    srand((unsigned)time(NULL));
    float orig_router_bias = g_moe_router_bias;
    memset(&g_srv, 0, sizeof(g_srv));
    g_srv.base_router_bias = orig_router_bias;
    snprintf(g_srv.dir, sizeof(g_srv.dir), "%s", dir);
    snprintf(g_srv.dense_name, sizeof(g_srv.dense_name), "%s", dense_name);
    g_srv.cache_mb = cache_mb;
    g_srv.standalone_npu = standalone;
    srv_pick_available_dense_locked();
    g_srv.model_fp = srv_compute_model_fp(g_srv.dir);
    if (state_dir && state_dir[0]) snprintf(g_srv.state_dir, sizeof(g_srv.state_dir), "%s", state_dir);
    else snprintf(g_srv.state_dir, sizeof(g_srv.state_dir), "%s", dir);
    g_srv.nthreads = nthreads;
    g_srv.max_seq  = (max_seq < 65536) ? 65536 : max_seq;
    if (g_srv.max_seq > Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES) g_srv.max_seq = Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES;
    g_srv.use_npu  = use_npu;
    g_srv.npu_moe_only = npu_moe_only;
    g_srv.mtp_wanted = 1;
    g_srv.sfd = -1;
    pthread_mutex_init(&g_srv.mu, NULL);

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); return 1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); /* 127.0.0.1 ONLY */

    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) { perror("bind"); close(sfd); return 2; }
    if (listen(sfd, 16) != 0) { perror("listen"); close(sfd); return 3; }
    g_srv.sfd = sfd;

    pthread_t wd;
    pthread_create(&wd, NULL, idle_watchdog_thread, NULL);
    pthread_detach(wd);

    HEXA_LOG("[HEXA-SRV] Listening on http://127.0.0.1:%d (dir=%s, dense=%s, cache=%dMB, npu=%d, standalone=%d)",
             port, g_srv.dir, g_srv.dense_name, g_srv.cache_mb, g_srv.use_npu, standalone);

    pthread_attr_t cattr;
    pthread_attr_init(&cattr);
    pthread_attr_setstacksize(&cattr, 4 * 1024 * 1024);
    pthread_attr_setdetachstate(&cattr, PTHREAD_CREATE_DETACHED);

    while (!atomic_load(&g_srv.stop_server)) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (atomic_load(&g_srv.stop_server)) break;
            continue;
        }
        pthread_t th;
        if (pthread_create(&th, &cattr, client_thread, (void *)(intptr_t)cfd) != 0) {
            close(cfd);
        }
    }
    pthread_attr_destroy(&cattr);
    if (g_srv.sfd >= 0) { close(g_srv.sfd); g_srv.sfd = -1; }
    pthread_mutex_lock(&g_srv.mu);
    srv_unload_locked();
    free(g_srv.oai_ids);
    g_srv.oai_ids = NULL;
    g_srv.oai_n_ids = g_srv.oai_cap = 0;
    pthread_mutex_unlock(&g_srv.mu);
    return 0;
}

static int run_http_server(int port, const char *dir, const char *dense_name,
                           int nthreads, int cache_mb, int max_seq, int use_npu, int npu_moe_only) {
    return run_http_server_ex(port, dir, dense_name, dir, nthreads, cache_mb, max_seq, use_npu, npu_moe_only, 0);
}

#ifdef HEXA_JNI_LIB
#define HEXA_JNI_CAT_(a, b) a##b
#define HEXA_JNI_CAT(a, b) HEXA_JNI_CAT_(a, b)
#ifndef HEXA_JNI_PREFIX
#define HEXA_JNI_PREFIX Java_org_hexagonqwen4_hexa_EngineService_
#endif
#define HEXA_JNI_FN(name) HEXA_JNI_CAT(HEXA_JNI_PREFIX, name)

JNIEXPORT jint JNICALL
HEXA_JNI_FN(startServerNative)(JNIEnv *env, jclass cls,
                               jint port, jstring jModelDir,
                               jstring jSkelDir, jstring jStateDir) {
    (void)cls;
    const char *m_dir  = jModelDir ? (*env)->GetStringUTFChars(env, jModelDir, NULL) : "/data/local/tmp/qwen4";
    const char *s_dir  = jSkelDir  ? (*env)->GetStringUTFChars(env, jSkelDir, NULL)  : "/data/local/tmp";
    const char *st_dir = jStateDir ? (*env)->GetStringUTFChars(env, jStateDir, NULL) : m_dir;

    snprintf(g_npu_skel_dir, sizeof(g_npu_skel_dir), "%s", s_dir);
    int rc = run_http_server_ex((int)port, m_dir, "qwen4_dense_q4.bin", st_dir,
                                8, 2048, 524288, 1, 0, 1);

    if (jModelDir) (*env)->ReleaseStringUTFChars(env, jModelDir, m_dir);
    if (jSkelDir)  (*env)->ReleaseStringUTFChars(env, jSkelDir, s_dir);
    if (jStateDir) (*env)->ReleaseStringUTFChars(env, jStateDir, st_dir);
    return (jint)rc;
}

JNIEXPORT void JNICALL
HEXA_JNI_FN(stopServerNative)(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    atomic_store(&g_srv.abort_gen, 1);
    atomic_store(&g_srv.stop_server, 1);
    if (g_srv.sfd >= 0) {
        shutdown(g_srv.sfd, SHUT_RDWR);
        close(g_srv.sfd);
        g_srv.sfd = -1;
    }
}
#endif

#endif /* QWEN4_SERVE_H */
