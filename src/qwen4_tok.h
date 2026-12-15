#ifndef QWEN4_TOK_H
#define QWEN4_TOK_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q4_TOK_EOS       248044
#define Q4_TOK_IM_START  248045
#define Q4_TOK_IM_END    248046
#define Q4_TOK_VIS_START   248053
#define Q4_TOK_VIS_END     248054
#define Q4_TOK_IMAGE_PAD   248056
#define Q4_TOK_TOOL_CALL_S 248058
#define Q4_TOK_TOOL_CALL_E 248059
#define Q4_TOK_THINK_S     248068
#define Q4_TOK_THINK_E     248069

typedef struct {
    uint32_t max_id;
    uint32_t count;
    uint8_t *blob;
    uint32_t *off;
    uint16_t *len;
    /* Open-addressing hash table: bytes -> token id (only mergeable ranks < 248044) */
    uint32_t ht_mask;
    int32_t *ht_ids;
} q4_tok_t;

static inline uint64_t q4_fnv1a(const uint8_t *p, uint32_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline int q4_tok_load(q4_tok_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    char magic[8];
    uint32_t hdr[2];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "Q4TOK001", 8) != 0 ||
        fread(hdr, 4, 2, f) != 2) {
        fclose(f);
        return -2;
    }
    t->max_id = hdr[0];
    t->count = hdr[1];

    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 16, SEEK_SET);
    size_t body_sz = (size_t)(fsz - 16);
    uint8_t *raw = (uint8_t *)malloc(body_sz);
    if (!raw || fread(raw, 1, body_sz, f) != body_sz) {
        free(raw);
        fclose(f);
        return -3;
    }
    fclose(f);

    t->blob = raw;
    t->off = (uint32_t *)calloc(t->max_id, sizeof(uint32_t));
    t->len = (uint16_t *)calloc(t->max_id, sizeof(uint16_t));

    uint32_t cap = 1;
    while (cap < t->count * 2) cap <<= 1;
    t->ht_mask = cap - 1;
    t->ht_ids = (int32_t *)malloc(cap * sizeof(int32_t));
    for (uint32_t i = 0; i < cap; i++) t->ht_ids[i] = -1;

    size_t pos = 0;
    for (uint32_t i = 0; i < t->count; i++) {
        uint32_t tid;
        uint16_t blen;
        memcpy(&tid, raw + pos, 4); pos += 4;
        memcpy(&blen, raw + pos, 2); pos += 2;
        if (tid < t->max_id) {
            t->off[tid] = (uint32_t)pos;
            t->len[tid] = blen;
            if (tid < Q4_TOK_EOS) {
                uint32_t slot = (uint32_t)(q4_fnv1a(raw + pos, blen) & t->ht_mask);
                while (t->ht_ids[slot] != -1) slot = (slot + 1) & t->ht_mask;
                t->ht_ids[slot] = (int32_t)tid;
            }
        }
        pos += blen;
    }
    return 0;
}

static inline int32_t q4_tok_lookup(const q4_tok_t *t, const uint8_t *p, uint32_t n) {
    uint32_t slot = (uint32_t)(q4_fnv1a(p, n) & t->ht_mask);
    while (t->ht_ids[slot] != -1) {
        int32_t id = t->ht_ids[slot];
        if (t->len[id] == n && memcmp(t->blob + t->off[id], p, n) == 0)
            return id;
        slot = (slot + 1) & t->ht_mask;
    }
    return -1;
}

/* Simple exact greedy BPE encoder on a byte span */
static inline int q4_tok_encode_span(const q4_tok_t *t, const uint8_t *s, size_t n, int32_t *out, int max_out) {
    if (n == 0) return 0;
    typedef struct { uint32_t start, len; int prev, next; } node_t;
    node_t *nodes = (node_t *)malloc(n * sizeof(node_t));
    for (size_t i = 0; i < n; i++) {
        nodes[i].start = (uint32_t)i;
        nodes[i].len = 1;
        nodes[i].prev = (int)i - 1;
        nodes[i].next = (i + 1 < n) ? (int)(i + 1) : -1;
    }
    for (;;) {
        int best_i = -1;
        int32_t best_rank = 0x7fffffff;
        for (int i = 0; i != -1; i = nodes[i].next) {
            int j = nodes[i].next;
            if (j == -1) break;
            int32_t r = q4_tok_lookup(t, s + nodes[i].start, nodes[i].len + nodes[j].len);
            if (r >= 0 && r < best_rank) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_i < 0) break;
        int j = nodes[best_i].next;
        nodes[best_i].len += nodes[j].len;
        nodes[best_i].next = nodes[j].next;
        if (nodes[j].next != -1) nodes[nodes[j].next].prev = best_i;
    }
    int cnt = 0;
    for (int i = 0; i != -1 && cnt < max_out; i = nodes[i].next) {
        int32_t id = q4_tok_lookup(t, s + nodes[i].start, nodes[i].len);
        if (id >= 0) out[cnt++] = id;
    }
    free(nodes);
    return cnt;
}

static inline int q4_tok_encode(const q4_tok_t *t, const char *text, int32_t *out, int max_out) {
    /* Split on spaces/newlines lightly to approximate tiktoken pre-tokenization */
    const uint8_t *p = (const uint8_t *)text;
    size_t len = strlen(text);
    int total = 0;
    size_t i = 0;
    while (i < len && total < max_out) {
        size_t start = i;
        if (p[i] == '\n' || p[i] == '\r') {
            while (i < len && (p[i] == '\n' || p[i] == '\r')) i++;
        } else {
            if (p[i] == ' ') i++;
            while (i < len && p[i] != ' ' && p[i] != '\n' && p[i] != '\r') {
                /* Split single digits like Qwen/tiktoken \p{N} */
                if (p[i] >= '0' && p[i] <= '9') {
                    if (i > start && !(i == start + 1 && p[start] == ' ')) break;
                    i++;
                    break;
                }
                i++;
            }
        }
        total += q4_tok_encode_span(t, p + start, i - start, out + total, max_out - total);
    }
    return total;
}

/* Official Qwen4 chat template helpers (inspired by zenodante/hexagon-qwen4-v75, MIT):
 * keeps CLI, server, and OpenAI endpoints consistent with zero CoT template leakage. */
static inline int q4_chat_effort(const q4_tok_t *tok, int32_t *ids, int cap, int think) {
    if (cap < 64) return 0;
    int n = 0;
    ids[n++] = Q4_TOK_IM_START;
    n += q4_tok_encode(tok, "system\n", ids + n, cap - n);
    n += q4_tok_encode(tok, think ? "Reasoning effort is set to high." : "Reasoning effort is set to off.",
                       ids + n, cap - n);
    ids[n++] = Q4_TOK_IM_END;
    n += q4_tok_encode(tok, "\n", ids + n, cap - n);
    return n;
}

static inline int q4_chat_generation(const q4_tok_t *tok, int32_t *ids, int cap, int think) {
    if (cap < 16) return 0;
    int n = 0;
    ids[n++] = Q4_TOK_IM_END;
    n += q4_tok_encode(tok, "\n", ids + n, cap - n);
    ids[n++] = Q4_TOK_IM_START;
    n += q4_tok_encode(tok, "assistant\n", ids + n, cap - n);
    ids[n++] = Q4_TOK_THINK_S;
    if (!think) ids[n++] = Q4_TOK_THINK_E;
    return n;
}

static inline const uint8_t *q4_tok_decode(const q4_tok_t *t, int32_t id, uint16_t *out_len) {
    if (id < 0 || (uint32_t)id >= t->max_id) { *out_len = 0; return (const uint8_t *)""; }
    *out_len = t->len[id];
    return t->blob + t->off[id];
}

static inline void q4_tok_free(q4_tok_t *t) {
    free(t->blob);
    free(t->off);
    free(t->len);
    free(t->ht_ids);
    memset(t, 0, sizeof(*t));
}

#endif
