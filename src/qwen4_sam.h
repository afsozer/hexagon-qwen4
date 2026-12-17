#ifndef QWEN4_SAM_H
#define QWEN4_SAM_H

/*
 * Lossless Zero-Weight Speculative Pre-Drafter:
 *   1. Online Suffix Automaton (SAM) with O(1) flat open-addressed transition table
 *      for arbitrary-length longest-suffix matching across prompt + generated history.
 *   2. 64 KiB 4-way set-associative 3-gram Prompt-Lookup table (recency-ordered)
 *      providing O(1) exact N-gram matching even beyond the SAM state budget (128K+).
 *   3. 32K Cross-Session Ring Bank (~192 KiB) retaining recent completed turns across
 *      session resets so repeated code/legal templates accelerate Turn-1 immediately.
 *   4. Adaptive precision-first gating (min match length, miss cooldown, hit streak,
 *      K=2 cold ramp -> K=3 hot streak) sitting in front of neural MTP.
 *
 * Adapted from zenodante/hexagon-qwen4-v75 (MIT) + Session Ring extension.
 * Pure C11, zero external dependencies, MIT License.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define Q4_SAM_MAX_HIST     131072  /* 128K token history cap (512 KiB max) */
#define Q4_SAM_MAX_NODES    65536   /* 32K+ tokens in SAM (~1.0 MiB max) */
#define Q4_SAM_MAX_EDGES    131072  /* ~2.0 MiB max edge pool */
#define Q4_SAM_PL_SETS      4096    /* 4096 x 4 ways x 4 B = 64 KiB L2-resident */
#define Q4_SAM_PL_WAYS      4
#define Q4_SAM_RING_CAP     32768   /* 32K cross-session token ring (128 KiB) */
#define Q4_SAM_RING_MASK    (Q4_SAM_RING_CAP - 1)
#define Q4_SAM_MAX_DRAFT    8       /* internal upper bound (clamped by caller max_k) */
#define Q4_SAM_ENDPOS_HOPS  6       /* bounded suffix-link hops to refresh recent endpos */

#ifndef Q4_TOK_EOS
#define Q4_TOK_EOS          248044
#endif
#ifndef Q4_TOK_IM_END
#define Q4_TOK_IM_END       248046
#endif
#ifndef Q4_TOK_THINK_E
#define Q4_TOK_THINK_E      248069
#endif
#ifndef Q4_TOK_TOOL_CALL_E
#define Q4_TOK_TOOL_CALL_E  248059
#endif

typedef struct {
    int32_t link;
    int32_t len;
    int32_t endpos;
    int32_t head_edge;
} q4_sam_node_t;

typedef struct {
    int32_t from;
    int32_t tok;
    int32_t to;
    int32_t next;
} q4_sam_edge_t;

typedef struct {
    int enabled;
    int ring_enabled;
    int max_k;           /* max draft tokens per hit (default 3 -> B=4 verify) */
    int min_match;       /* min exact suffix match length (default 4 with MTP) */
    int miss_cooldown;   /* rounds to skip SAM after a 0-accepted SAM round (default 6) */

    /* Active session token history */
    int32_t *hist;
    int hist_len;
    int hist_cap;

    /* Suffix Automaton storage */
    q4_sam_node_t *nodes;
    int n_nodes;
    int cap_nodes;

    q4_sam_edge_t *edges;
    int n_edges;
    int cap_edges;

    /* Flat power-of-2 open-addressed hash table: (from, tok) -> edge index (-1 empty) */
    int32_t *ht;
    int ht_cap;
    int ht_mask;

    int32_t last_st;
    int32_t match_st;
    int32_t match_len;
    int32_t last_match_len;
    int32_t last_match_endpos;
    int sam_frozen;

    /* 4-way set-associative 3-gram Prompt-Lookup table (newest first per set) */
    int32_t *pl_tbl;            /* [Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS], -1 = empty */

    /* 32K Cross-Session Ring Bank (persists across q4_sam_reset_state!) */
    int32_t *ring_toks;         /* [Q4_SAM_RING_CAP] */
    int32_t *ring_pl;           /* [Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS] storing monotonic ring_pos */
    int64_t  ring_total;        /* monotonic count of tokens pushed to ring */

    /* Adaptive gating state */
    int cooldown;
    int streak;

    /* Telemetry */
    uint64_t sam_rounds;
    uint64_t sam_drafts;
    uint64_t sam_accepted;
    uint64_t sam_zero_acc;
    uint64_t pl_hits;
    uint64_t ring_hits;
} q4_sam_t;

static inline uint32_t q4_sam_hash_edge(int32_t from, int32_t tok) {
    uint64_t x = ((uint64_t)(uint32_t)from << 32) ^ (uint64_t)(uint32_t)tok;
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return (uint32_t)x;
}

static inline uint32_t q4_sam_hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = (uint32_t)a * 2654435761u;
    h ^= (uint32_t)b * 2246822519u;
    h = (h << 13) | (h >> 19);
    h ^= (uint32_t)c * 3266489917u;
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return h;
}

static inline int q4_sam_is_stop_tok(int32_t t) {
    return (t == Q4_TOK_EOS || t == Q4_TOK_IM_END ||
            t == Q4_TOK_THINK_E || t == Q4_TOK_TOOL_CALL_E);
}

/* Archive active session tail into the persistent 32K cross-session ring bank */
static inline void q4_sam_archive_to_ring(q4_sam_t *s, const int32_t *toks, int n) {
    if (!s || !s->ring_enabled || !s->ring_toks || !s->ring_pl || !toks || n < 4) return;
    int start = (n > 8192) ? (n - 8192) : 0; /* archive up to latest 8K tokens per session */
    /* Insert sentinel separator so cross-session 3-grams never bridge unrelated turns */
    s->ring_toks[(size_t)(s->ring_total & Q4_SAM_RING_MASK)] = -1;
    s->ring_total++;
    for (int i = start; i < n; i++) {
        int64_t rp = s->ring_total;
        s->ring_toks[(size_t)(rp & Q4_SAM_RING_MASK)] = toks[i];
        s->ring_total = rp + 1;
        if (i - start >= 2) {
            int32_t t0 = toks[i - 2], t1 = toks[i - 1], t2 = toks[i];
            if (t0 >= 0 && t1 >= 0 && t2 >= 0) {
                uint32_t set = q4_sam_hash3(t0, t1, t2) & (Q4_SAM_PL_SETS - 1u);
                int32_t *w = s->ring_pl + (size_t)set * Q4_SAM_PL_WAYS;
                /* Store low 31-bit monotonic ring position (safe for billions of tokens) */
                int32_t rpos = (int32_t)(rp & 0x7FFFFFFF);
                w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = rpos;
            }
        }
    }
}

static inline void q4_sam_reset_state(q4_sam_t *s) {
    if (s->ring_enabled && s->hist && s->hist_len >= 16) {
        q4_sam_archive_to_ring(s, s->hist, s->hist_len);
    }
    s->hist_len = 0;
    s->n_nodes = 1;
    s->n_edges = 0;
    s->last_st = 0;
    s->match_st = 0;
    s->match_len = 0;
    s->last_match_len = 0;
    s->last_match_endpos = -1;
    s->sam_frozen = 0;
    s->cooldown = 0;
    s->streak = 0;
    if (s->nodes && s->cap_nodes > 0) {
        s->nodes[0].link = -1;
        s->nodes[0].len = 0;
        s->nodes[0].endpos = -1;
        s->nodes[0].head_edge = -1;
    }
    if (s->ht && s->ht_cap > 0) {
        memset(s->ht, 0xFF, (size_t)s->ht_cap * sizeof(int32_t));
    }
    if (s->pl_tbl) {
        memset(s->pl_tbl, 0xFF, (size_t)(Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS) * sizeof(int32_t));
    }
}

static inline void q4_sam_reset_stats(q4_sam_t *s) {
    s->sam_rounds = 0;
    s->sam_drafts = 0;
    s->sam_accepted = 0;
    s->sam_zero_acc = 0;
    s->pl_hits = 0;
    s->ring_hits = 0;
}

static inline int q4_sam_init(q4_sam_t *s, int max_k, int min_match, int miss_cooldown) {
    memset(s, 0, sizeof(*s));
    if (max_k < 1) max_k = 1;
    if (max_k > Q4_SAM_MAX_DRAFT) max_k = Q4_SAM_MAX_DRAFT;
    if (min_match < 2) min_match = 2;
    if (miss_cooldown < 0) miss_cooldown = 0;

    s->enabled       = 1;
    s->max_k         = max_k;
    s->min_match     = min_match;
    s->miss_cooldown = miss_cooldown;
    {
        const char *er = getenv("Q4_SAM_RING");
        s->ring_enabled = (er && (strcmp(er, "0") == 0 || strcmp(er, "off") == 0)) ? 0 : 1;
    }

    s->hist_cap  = 4096;
    s->cap_nodes = 2048;
    s->cap_edges = 4096;
    s->ht_cap    = 8192;
    s->ht_mask   = s->ht_cap - 1;

    s->hist   = (int32_t *)malloc((size_t)s->hist_cap * sizeof(int32_t));
    s->nodes  = (q4_sam_node_t *)malloc((size_t)s->cap_nodes * sizeof(q4_sam_node_t));
    s->edges  = (q4_sam_edge_t *)malloc((size_t)s->cap_edges * sizeof(q4_sam_edge_t));
    s->ht     = (int32_t *)malloc((size_t)s->ht_cap * sizeof(int32_t));
    s->pl_tbl = (int32_t *)malloc((size_t)(Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS) * sizeof(int32_t));
    if (s->ring_enabled) {
        s->ring_toks = (int32_t *)malloc((size_t)Q4_SAM_RING_CAP * sizeof(int32_t));
        s->ring_pl   = (int32_t *)malloc((size_t)(Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS) * sizeof(int32_t));
        if (s->ring_toks && s->ring_pl) {
            memset(s->ring_toks, 0xFF, (size_t)Q4_SAM_RING_CAP * sizeof(int32_t));
            memset(s->ring_pl, 0xFF, (size_t)(Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS) * sizeof(int32_t));
        } else {
            free(s->ring_toks); free(s->ring_pl);
            s->ring_toks = NULL; s->ring_pl = NULL;
            s->ring_enabled = 0;
        }
    }

    if (!s->hist || !s->nodes || !s->edges || !s->ht || !s->pl_tbl) {
        free(s->hist); free(s->nodes); free(s->edges); free(s->ht); free(s->pl_tbl);
        free(s->ring_toks); free(s->ring_pl);
        memset(s, 0, sizeof(*s));
        return -1;
    }
    q4_sam_reset_state(s);
    return 0;
}

static inline void q4_sam_free(q4_sam_t *s) {
    if (!s) return;
    free(s->hist);
    free(s->nodes);
    free(s->edges);
    free(s->ht);
    free(s->pl_tbl);
    free(s->ring_toks);
    free(s->ring_pl);
    memset(s, 0, sizeof(*s));
}

static inline int q4_sam_rehash(q4_sam_t *s, int new_cap) {
    int32_t *nht = (int32_t *)malloc((size_t)new_cap * sizeof(int32_t));
    if (!nht) return -1;
    memset(nht, 0xFF, (size_t)new_cap * sizeof(int32_t));
    int mask = new_cap - 1;
    for (int i = 0; i < s->n_edges; i++) {
        uint32_t slot = q4_sam_hash_edge(s->edges[i].from, s->edges[i].tok) & (uint32_t)mask;
        while (nht[slot] >= 0) slot = (slot + 1u) & (uint32_t)mask;
        nht[slot] = i;
    }
    free(s->ht);
    s->ht = nht;
    s->ht_cap = new_cap;
    s->ht_mask = mask;
    return 0;
}

static inline int32_t q4_sam_find_edge(const q4_sam_t *s, int32_t from, int32_t tok) {
    uint32_t slot = q4_sam_hash_edge(from, tok) & (uint32_t)s->ht_mask;
    for (;;) {
        int32_t ei = s->ht[slot];
        if (ei < 0) return -1;
        if (s->edges[ei].from == from && s->edges[ei].tok == tok) {
            return s->edges[ei].to;
        }
        slot = (slot + 1u) & (uint32_t)s->ht_mask;
    }
}

static inline int q4_sam_set_edge(q4_sam_t *s, int32_t from, int32_t tok, int32_t to) {
    uint32_t slot = q4_sam_hash_edge(from, tok) & (uint32_t)s->ht_mask;
    for (;;) {
        int32_t ei = s->ht[slot];
        if (ei < 0) {
            if (s->n_edges >= s->cap_edges) {
                int nc = s->cap_edges * 2;
                if (nc > Q4_SAM_MAX_EDGES) nc = Q4_SAM_MAX_EDGES;
                if (s->n_edges >= nc) return -1;
                q4_sam_edge_t *ne = (q4_sam_edge_t *)realloc(s->edges, (size_t)nc * sizeof(q4_sam_edge_t));
                if (!ne) return -1;
                s->edges = ne;
                s->cap_edges = nc;
            }
            if ((s->n_edges + 1) * 2 >= s->ht_cap) {
                if (q4_sam_rehash(s, s->ht_cap * 2) != 0) return -1;
                slot = q4_sam_hash_edge(from, tok) & (uint32_t)s->ht_mask;
                while (s->ht[slot] >= 0) slot = (slot + 1u) & (uint32_t)s->ht_mask;
            }
            int32_t idx = s->n_edges++;
            s->edges[idx].from = from;
            s->edges[idx].tok  = tok;
            s->edges[idx].to   = to;
            s->edges[idx].next = s->nodes[from].head_edge;
            s->nodes[from].head_edge = idx;
            s->ht[slot] = idx;
            return 0;
        }
        if (s->edges[ei].from == from && s->edges[ei].tok == tok) {
            s->edges[ei].to = to;
            return 0;
        }
        slot = (slot + 1u) & (uint32_t)s->ht_mask;
    }
}

static inline int q4_sam_ensure_nodes(q4_sam_t *s, int need) {
    if (s->n_nodes + need <= s->cap_nodes) return 0;
    int nc = s->cap_nodes * 2;
    while (nc < s->n_nodes + need && nc < Q4_SAM_MAX_NODES) nc *= 2;
    if (nc > Q4_SAM_MAX_NODES) nc = Q4_SAM_MAX_NODES;
    if (s->n_nodes + need > nc) return -1;
    q4_sam_node_t *nn = (q4_sam_node_t *)realloc(s->nodes, (size_t)nc * sizeof(q4_sam_node_t));
    if (!nn) return -1;
    s->nodes = nn;
    s->cap_nodes = nc;
    return 0;
}

static inline void q4_sam_push(q4_sam_t *s, int32_t tok) {
    if (!s || !s->enabled || !s->hist) return;

    if (s->hist_len >= s->hist_cap) {
        if (s->hist_cap < Q4_SAM_MAX_HIST) {
            int nc = s->hist_cap * 2;
            if (nc > Q4_SAM_MAX_HIST) nc = Q4_SAM_MAX_HIST;
            int32_t *nh = (int32_t *)realloc(s->hist, (size_t)nc * sizeof(int32_t));
            if (nh) {
                s->hist = nh;
                s->hist_cap = nc;
            }
        }
        if (s->hist_len >= s->hist_cap) {
            int keep = s->hist_cap / 2;
            memmove(s->hist, s->hist + (s->hist_len - keep), (size_t)keep * sizeof(int32_t));
            s->hist_len = keep;
            s->sam_frozen = 1;
            s->last_match_len = 0;
            s->last_match_endpos = -1;
            memset(s->pl_tbl, 0xFF, (size_t)(Q4_SAM_PL_SETS * Q4_SAM_PL_WAYS) * sizeof(int32_t));
            for (int p = 2; p < s->hist_len; p++) {
                uint32_t set = q4_sam_hash3(s->hist[p - 2], s->hist[p - 1], s->hist[p]) & (Q4_SAM_PL_SETS - 1u);
                int32_t *w = s->pl_tbl + (size_t)set * Q4_SAM_PL_WAYS;
                w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = p;
            }
        }
    }

    int32_t pos = s->hist_len;

    /* 1. Walk running SAM match BEFORE extending with `tok` so endpos is guaranteed < pos */
    if (!s->sam_frozen) {
        int32_t ms = s->match_st;
        int32_t ml = s->match_len;
        int32_t nxt = -1;
        while (ms >= 0) {
            nxt = q4_sam_find_edge(s, ms, tok);
            if (nxt >= 0) break;
            ms = s->nodes[ms].link;
            if (ms >= 0) ml = s->nodes[ms].len;
        }
        if (nxt >= 0) {
            ms = nxt;
            ml += 1;
        } else {
            ms = 0;
            ml = 0;
        }
        s->match_st = ms;
        s->match_len = ml;
        s->last_match_len = ml;
        s->last_match_endpos = (ms > 0) ? s->nodes[ms].endpos : -1;
    } else {
        s->last_match_len = 0;
        s->last_match_endpos = -1;
    }

    /* 2. Append to history */
    s->hist[pos] = tok;
    s->hist_len = pos + 1;

    /* 3. Index previous 3-gram [pos-3, pos-2, pos-1] -> pos-1 */
    if (pos >= 3) {
        int32_t prev_end = pos - 1;
        uint32_t set = q4_sam_hash3(s->hist[prev_end - 2], s->hist[prev_end - 1], s->hist[prev_end]) & (Q4_SAM_PL_SETS - 1u);
        int32_t *w = s->pl_tbl + (size_t)set * Q4_SAM_PL_WAYS;
        w[3] = w[2]; w[2] = w[1]; w[1] = w[0]; w[0] = prev_end;
    }

    /* 4. Extend SAM with `tok` at position `pos` */
    if (!s->sam_frozen) {
        if (q4_sam_ensure_nodes(s, 2) != 0) {
            s->sam_frozen = 1;
            return;
        }
        int32_t cur = s->n_nodes++;
        s->nodes[cur].link = 0;
        s->nodes[cur].len = s->nodes[s->last_st].len + 1;
        s->nodes[cur].endpos = pos;
        s->nodes[cur].head_edge = -1;

        int32_t p = s->last_st;
        while (p >= 0 && q4_sam_find_edge(s, p, tok) < 0) {
            if (q4_sam_set_edge(s, p, tok, cur) != 0) {
                s->sam_frozen = 1;
                return;
            }
            p = s->nodes[p].link;
        }
        if (p < 0) {
            s->nodes[cur].link = 0;
        } else {
            int32_t q = q4_sam_find_edge(s, p, tok);
            if (s->nodes[p].len + 1 == s->nodes[q].len) {
                s->nodes[cur].link = q;
            } else {
                int32_t cl = s->n_nodes++;
                s->nodes[cl].len = s->nodes[p].len + 1;
                s->nodes[cl].link = s->nodes[q].link;
                s->nodes[cl].endpos = s->nodes[q].endpos;
                s->nodes[cl].head_edge = -1;
                for (int32_t ei = s->nodes[q].head_edge; ei >= 0; ei = s->edges[ei].next) {
                    int32_t etok = s->edges[ei].tok;
                    int32_t eto  = s->edges[ei].to;
                    if (q4_sam_set_edge(s, cl, etok, eto) != 0) {
                        s->sam_frozen = 1;
                        return;
                    }
                }
                while (p >= 0 && q4_sam_find_edge(s, p, tok) == q) {
                    if (q4_sam_set_edge(s, p, tok, cl) != 0) {
                        s->sam_frozen = 1;
                        return;
                    }
                    p = s->nodes[p].link;
                }
                s->nodes[q].link = cl;
                s->nodes[cur].link = cl;
                if (s->match_st == q && s->match_len <= s->nodes[cl].len) {
                    s->match_st = cl;
                }
            }
        }
        s->last_st = cur;

        int32_t anc = s->nodes[cur].link;
        for (int hops = 0; hops < Q4_SAM_ENDPOS_HOPS && anc > 0; hops++) {
            s->nodes[anc].endpos = pos;
            anc = s->nodes[anc].link;
        }
    }
}

static inline void q4_sam_push_batch(q4_sam_t *s, const int32_t *toks, int n) {
    if (!s || !s->enabled || !toks || n <= 0) return;
    for (int i = 0; i < n; i++) q4_sam_push(s, toks[i]);
}

static inline void q4_sam_sync_prefix(q4_sam_t *s, const int32_t *ids, int n_ids) {
    if (!s || !s->enabled || !ids || n_ids <= 0) return;
    if (s->hist_len > 0 && s->hist_len <= n_ids &&
        memcmp(s->hist, ids, (size_t)s->hist_len * sizeof(int32_t)) == 0) {
        q4_sam_push_batch(s, ids + s->hist_len, n_ids - s->hist_len);
    } else {
        q4_sam_reset_state(s);
        q4_sam_push_batch(s, ids, n_ids);
    }
}

/* Query SAM + 4-way 3-gram Prompt-Lookup + 32K Cross-Session Ring for up to `max_k` draft tokens. */
static inline int q4_sam_draft(q4_sam_t *s, int32_t *out_drafts, int max_k) {
    if (!s || !s->enabled || !s->hist || s->hist_len < 4) return 0;
    if (s->cooldown > 0) {
        s->cooldown--;
        return 0;
    }

    int limit = s->max_k;
    if (max_k < limit) limit = max_k;
    if (limit > Q4_SAM_MAX_DRAFT) limit = Q4_SAM_MAX_DRAFT;
    if (limit <= 0) return 0;

    int32_t cur_pos = s->hist_len - 1;
    int32_t best_len = 0;
    int32_t best_end = -1;
    int from_pl = 0;

    int req_match = s->min_match;
    if (s->streak >= 1 && req_match > 3) req_match -= 1;

    /* Candidate 1: Online Suffix Automaton */
    if (!s->sam_frozen && s->last_match_len >= req_match &&
        s->last_match_endpos >= 0 && s->last_match_endpos + 1 < cur_pos) {
        best_len = s->last_match_len;
        best_end = s->last_match_endpos;
    }

    /* Candidate 2: 4-way 3-gram Prompt-Lookup */
    if (cur_pos >= 3) {
        int32_t t0 = s->hist[cur_pos - 2];
        int32_t t1 = s->hist[cur_pos - 1];
        int32_t t2 = s->hist[cur_pos];
        uint32_t set = q4_sam_hash3(t0, t1, t2) & (Q4_SAM_PL_SETS - 1u);
        const int32_t *w = s->pl_tbl + (size_t)set * Q4_SAM_PL_WAYS;
        for (int i = 0; i < Q4_SAM_PL_WAYS; i++) {
            int32_t pos = w[i];
            if (pos < 2 || pos + 1 >= cur_pos) continue;
            if (s->hist[pos] == t2 && s->hist[pos - 1] == t1 && s->hist[pos - 2] == t0) {
                int32_t mlen = 3;
                while (mlen < 16 && pos - mlen >= 0 && cur_pos - mlen >= 0 &&
                       s->hist[pos - mlen] == s->hist[cur_pos - mlen]) {
                    mlen++;
                }
                if (mlen >= req_match &&
                    (mlen > best_len || (mlen == best_len && pos > best_end))) {
                    best_len = mlen;
                    best_end = pos;
                    from_pl = 1;
                }
            }
        }
    }

    /* Adaptive draft horizon: K=2 cold entry -> K=3 hot streak */
    int eff_k = limit;
    if (s->streak == 0 && eff_k > 2) eff_k = 2;

    if (best_len >= req_match && best_end >= 0) {
        int n_out = 0;
        for (int k = 0; k < eff_k; k++) {
            int32_t src_idx = best_end + 1 + k;
            if (src_idx >= cur_pos) break;
            int32_t dt = s->hist[src_idx];
            out_drafts[n_out++] = dt;
            if (q4_sam_is_stop_tok(dt)) break;
        }
        if (n_out > 0 && from_pl) s->pl_hits++;
        return n_out;
    }

    /* Candidate 3: 32K Cross-Session Ring Bank fallback (accelerates repeated domain/code/legal turns) */
    if (s->ring_enabled && s->ring_toks && s->ring_pl && s->ring_total >= 4 && cur_pos >= 3) {
        int32_t t0 = s->hist[cur_pos - 2];
        int32_t t1 = s->hist[cur_pos - 1];
        int32_t t2 = s->hist[cur_pos];
        uint32_t set = q4_sam_hash3(t0, t1, t2) & (Q4_SAM_PL_SETS - 1u);
        const int32_t *w = s->ring_pl + (size_t)set * Q4_SAM_PL_WAYS;
        int64_t rmin = s->ring_total - Q4_SAM_RING_CAP;
        if (rmin < 0) rmin = 0;
        int32_t best_rlen = 0;
        int64_t best_rpos = -1;
        for (int i = 0; i < Q4_SAM_PL_WAYS; i++) {
            int32_t rp31 = w[i];
            if (rp31 < 0) continue;
            /* Reconstruct closest monotonic position <= ring_total matching low 31 bits */
            int64_t rp = (s->ring_total & ~0x7FFFFFFFLL) | (int64_t)rp31;
            if (rp >= s->ring_total) rp -= 0x80000000LL;
            if (rp - 2 < rmin || rp + 1 >= s->ring_total) continue;
            if (s->ring_toks[(size_t)(rp & Q4_SAM_RING_MASK)] == t2 &&
                s->ring_toks[(size_t)((rp - 1) & Q4_SAM_RING_MASK)] == t1 &&
                s->ring_toks[(size_t)((rp - 2) & Q4_SAM_RING_MASK)] == t0) {
                int32_t mlen = 3;
                while (mlen < 16 && rp - mlen >= rmin && cur_pos - mlen >= 0) {
                    int32_t rt = s->ring_toks[(size_t)((rp - mlen) & Q4_SAM_RING_MASK)];
                    if (rt < 0 || rt != s->hist[cur_pos - mlen]) break;
                    mlen++;
                }
                if (mlen >= req_match &&
                    (mlen > best_rlen || (mlen == best_rlen && rp > best_rpos))) {
                    best_rlen = mlen;
                    best_rpos = rp;
                }
            }
        }
        if (best_rlen >= req_match && best_rpos >= 0) {
            int n_out = 0;
            for (int k = 0; k < eff_k; k++) {
                int64_t ridx = best_rpos + 1 + k;
                if (ridx >= s->ring_total) break;
                int32_t dt = s->ring_toks[(size_t)(ridx & Q4_SAM_RING_MASK)];
                if (dt < 0) break; /* crossed session separator */
                out_drafts[n_out++] = dt;
                if (q4_sam_is_stop_tok(dt)) break;
            }
            if (n_out > 0) s->ring_hits++;
            return n_out;
        }
    }

    return 0;
}

static inline void q4_sam_feedback(q4_sam_t *s, int n_drafted, int n_accepted) {
    if (!s || !s->enabled || n_drafted <= 0) return;
    s->sam_rounds++;
    s->sam_drafts += (uint64_t)n_drafted;
    s->sam_accepted += (uint64_t)n_accepted;
    if (n_accepted == 0) {
        s->sam_zero_acc++;
        s->streak = 0;
        s->cooldown = s->miss_cooldown;
    } else {
        s->streak++;
        s->cooldown = 0;
    }
}

#endif /* QWEN4_SAM_H */
