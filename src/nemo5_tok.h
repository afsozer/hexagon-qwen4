#ifndef NEMO5_TOK_H
#define NEMO5_TOK_H

/*
 * nemo5_tok.h — Zero-dependency Tekken v15 (Mistral 5 Nano) UTF-8 Pre-Tokenizer + BPE Encoder
 *
 * Implements the exact Tekken v15 regex pattern from tekken.json:
 *   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
 * | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
 * | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
 * | \p{N}{1,2}
 * |  ?[^\s\p{L}\p{N}]+[\r\n/]*
 * | \s*[\r\n]+
 * | \s+(?!\S)
 * | \s+
 *
 * Zero per-word heap allocations; 100% compatible with Q4TOK001 binary format.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N5_TOK_VOCAB      262144
#define N5_TOK_N_SPECIAL  1000

#define N5_TOK_UNK        0
#define N5_TOK_BOS        1
#define N5_TOK_EOS        2
#define N5_TOK_INST       3
#define N5_TOK_INST_END   4
#define N5_TOK_TOOLS      5
#define N5_TOK_TOOLS_END  6
#define N5_TOK_TRES       7
#define N5_TOK_TRES_END   8
#define N5_TOK_TCALL      9
#define N5_TOK_IMG        10
#define N5_TOK_PAD        11
#define N5_TOK_IMG_BREAK  12
#define N5_TOK_IMG_END    13
#define N5_TOK_SYS        17
#define N5_TOK_SYS_END    18
#define N5_TOK_TCONTENT   19
#define N5_TOK_ARGS       32
#define N5_TOK_CALL_ID    33
#define N5_TOK_THINK      34
#define N5_TOK_THINK_END  35
#define N5_TOK_MSET       36
#define N5_TOK_MSET_END   37

typedef struct {
    int32_t   max_id;
    uint8_t  *blob;
    uint32_t *off;
    uint16_t *len;
    uint32_t  ht_mask;
    int32_t  *ht_ids;
} n5_tok_t;

static inline uint64_t n5_tok_fnv1a(const uint8_t *s, int n) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ULL; }
    return h;
}

static inline void n5_tok_free(n5_tok_t *t) {
    free(t->blob); free(t->off); free(t->len); free(t->ht_ids);
    memset(t, 0, sizeof(*t));
}

static inline int n5_tok_load(n5_tok_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open tok"); return -1; }
    char magic[8];
    uint32_t hdr[2];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "Q4TOK001", 8) != 0 || fread(hdr, 4, 2, f) != 2) {
        fclose(f); return -2;
    }
    if (hdr[0] <= (uint32_t)N5_TOK_N_SPECIAL || hdr[0] > 393216u) {
        fclose(f); return -2;
    }
    t->max_id = (int32_t)hdr[0];
    uint32_t n_toks = hdr[1];
    t->off = (uint32_t *)calloc((size_t)t->max_id, sizeof(uint32_t));
    t->len = (uint16_t *)calloc((size_t)t->max_id, sizeof(uint16_t));
    size_t cap = 4u * 1024u * 1024u, pos = 0;
    t->blob = (uint8_t *)malloc(cap);
    if (!t->off || !t->len || !t->blob) { fclose(f); n5_tok_free(t); return -3; }
    for (uint32_t i = 0; i < n_toks; i++) {
        uint32_t id = 0; uint16_t l = 0;
        if (fread(&id, 4, 1, f) != 1 || fread(&l, 2, 1, f) != 1) break;
        if (pos + l + 1 > cap) {
            cap *= 2;
            uint8_t *nb = (uint8_t *)realloc(t->blob, cap);
            if (!nb) { fclose(f); n5_tok_free(t); return -4; }
            t->blob = nb;
        }
        if (l > 0 && fread(t->blob + pos, 1, l, f) != l) break;
        t->blob[pos + l] = 0;
        if ((int32_t)id < t->max_id) { t->off[id] = (uint32_t)pos; t->len[id] = l; }
        pos += l + 1;
    }
    fclose(f);

    /* Index ONLY regular vocab IDs [1000..max_id-1] so BPE never collides with control tokens */
    uint32_t hsz = 1u << 19; /* 512K slots */
    t->ht_mask = hsz - 1u;
    t->ht_ids = (int32_t *)malloc(hsz * sizeof(int32_t));
    if (!t->ht_ids) { n5_tok_free(t); return -5; }
    for (uint32_t i = 0; i < hsz; i++) t->ht_ids[i] = -1;
    for (int32_t id = N5_TOK_N_SPECIAL; id < t->max_id; id++) {
        if (t->len[id] == 0) continue;
        uint32_t slot = (uint32_t)n5_tok_fnv1a(t->blob + t->off[id], t->len[id]) & t->ht_mask;
        while (t->ht_ids[slot] >= 0) slot = (slot + 1u) & t->ht_mask;
        t->ht_ids[slot] = id;
    }
    return 0;
}

static inline int32_t n5_tok_lookup(const n5_tok_t *t, const uint8_t *s, int n) {
    uint32_t slot = (uint32_t)n5_tok_fnv1a(s, n) & t->ht_mask;
    while (t->ht_ids[slot] >= 0) {
        int32_t id = t->ht_ids[slot];
        if ((int)t->len[id] == n && memcmp(t->blob + t->off[id], s, (size_t)n) == 0) return id;
        slot = (slot + 1u) & t->ht_mask;
    }
    return -1;
}

/* Decode one UTF-8 codepoint at s[pos..len-1], returning decoded cp and advancing *next_pos */
static inline uint32_t n5_utf8_next(const uint8_t *s, int pos, int len, int *next_pos) {
    uint8_t b0 = s[pos];
    if (b0 < 0x80u) { *next_pos = pos + 1; return b0; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < len && (s[pos + 1] & 0xC0u) == 0x80u) {
        *next_pos = pos + 2;
        return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(s[pos + 1] & 0x3Fu);
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < len &&
        (s[pos + 1] & 0xC0u) == 0x80u && (s[pos + 2] & 0xC0u) == 0x80u) {
        *next_pos = pos + 3;
        return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(s[pos + 1] & 0x3Fu) << 6) |
               (uint32_t)(s[pos + 2] & 0x3Fu);
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < len &&
        (s[pos + 1] & 0xC0u) == 0x80u && (s[pos + 2] & 0xC0u) == 0x80u && (s[pos + 3] & 0xC0u) == 0x80u) {
        *next_pos = pos + 4;
        return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(s[pos + 1] & 0x3Fu) << 12) |
               ((uint32_t)(s[pos + 2] & 0x3Fu) << 6) | (uint32_t)(s[pos + 3] & 0x3Fu);
    }
    *next_pos = pos + 1;
    return 0xFFFDu;
}

/* Unicode character classes for Tekken v15 pre-tokenization (covers ASCII, Turkish, Latin-Ext, Cyrillic, Greek, Arabic, CJK) */
enum {
    N5_CC_PUNCT  = 0,
    N5_CC_SPACE  = 1, /* whitespace other than \r \n */
    N5_CC_NL     = 2, /* \r or \n */
    N5_CC_DIGIT  = 3, /* \p{N} */
    N5_CC_UPPER  = 4, /* \p{Lu} / \p{Lt} */
    N5_CC_LOWER  = 5, /* \p{Ll} */
    N5_CC_BOTH_L = 6  /* \p{Lm}, \p{Lo}, \p{M} (matches both Upper & Lower groups in regex!) */
};

static inline int n5_cp_class(uint32_t cp) {
    if (cp == '\n' || cp == '\r') return N5_CC_NL;
    if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f' || cp == 0x00A0u ||
        (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u)
        return N5_CC_SPACE;
    if (cp >= '0' && cp <= '9') return N5_CC_DIGIT;
    if (cp >= 'A' && cp <= 'Z') return N5_CC_UPPER;
    if (cp >= 'a' && cp <= 'z') return N5_CC_LOWER;
    if (cp < 0x80u) return N5_CC_PUNCT;

    /* Latin-1 Supplement (0x00C0..0x00FF) */
    if (cp >= 0x00C0u && cp <= 0x00D6u) return N5_CC_UPPER;
    if (cp >= 0x00D8u && cp <= 0x00DEu) return N5_CC_UPPER;
    if (cp == 0x00DFu || (cp >= 0x00E0u && cp <= 0x00F6u) || (cp >= 0x00F8u && cp <= 0x00FFu)) return N5_CC_LOWER;

    /* Latin Extended-A (0x0100..0x017F: includes Turkish Ğ/ğ, İ/ı, Ş/ş) */
    if (cp >= 0x0100u && cp <= 0x017Fu) {
        if (cp == 0x0130u) return N5_CC_UPPER; /* İ */
        if (cp == 0x0131u) return N5_CC_LOWER; /* ı */
        if (cp == 0x0138u || cp == 0x0149u || cp == 0x017Fu) return N5_CC_LOWER;
        if (cp <= 0x0137u) return (cp & 1u) ? N5_CC_LOWER : N5_CC_UPPER;
        if (cp <= 0x0148u) return (cp & 1u) ? N5_CC_UPPER : N5_CC_LOWER;
        if (cp <= 0x0177u) return (cp & 1u) ? N5_CC_LOWER : N5_CC_UPPER;
        if (cp == 0x0178u) return N5_CC_UPPER;
        return (cp & 1u) ? N5_CC_UPPER : N5_CC_LOWER;
    }
    /* Combining Diacritical Marks (\p{M}) */
    if (cp >= 0x0300u && cp <= 0x036Fu) return N5_CC_BOTH_L;
    /* Greek & Cyrillic */
    if (cp >= 0x0391u && cp <= 0x03ABu) return N5_CC_UPPER;
    if (cp >= 0x03B1u && cp <= 0x03CEu) return N5_CC_LOWER;
    if (cp >= 0x0400u && cp <= 0x042Fu) return N5_CC_UPPER;
    if (cp >= 0x0430u && cp <= 0x045Fu) return N5_CC_LOWER;
    /* General Punctuation, Currency, Arrows, Math, Box, Symbols, CJK Punct, Emojis -> PUNCT! */
    if ((cp >= 0x2010u && cp <= 0x2BFFu) || (cp >= 0x2E00u && cp <= 0x2E7Fu) ||
        (cp >= 0x3001u && cp <= 0x303Fu) || (cp >= 0xFE30u && cp <= 0xFE6Fu) ||
        (cp >= 0xFF01u && cp <= 0xFF0Fu) || (cp >= 0xFF1Au && cp <= 0xFF20u) ||
        (cp >= 0xFF3Bu && cp <= 0xFF40u) || (cp >= 0xFF5Bu && cp <= 0xFF65u) ||
        cp >= 0x1F000u) {
        return N5_CC_PUNCT;
    }
    /* Remaining Unicode scripts (Arabic, Hebrew, Devanagari, CJK, Hangul, Kana, Latin-Ext-B) -> \p{Lo} */
    if ((cp >= 0x0180u && cp <= 0x02FFu) || (cp >= 0x0530u && cp <= 0x1FFFu) ||
        (cp >= 0x3040u && cp <= 0xD7FFu) || (cp >= 0xF900u && cp <= 0xFDFFu)) {
        return N5_CC_BOTH_L;
    }
    return N5_CC_PUNCT;
}

static inline int n5_cc_is_letter(int c) { return c >= N5_CC_UPPER; }
static inline int n5_cc_is_upper_grp(int c) { return c == N5_CC_UPPER || c == N5_CC_BOTH_L; }
static inline int n5_cc_is_lower_grp(int c) { return c == N5_CC_LOWER || c == N5_CC_BOTH_L; }
static inline int n5_cc_is_ws(int c) { return c == N5_CC_SPACE || c == N5_CC_NL; }

static inline int n5_tok_encode_piece(const n5_tok_t *t, const uint8_t *s, int n, int32_t *out, int cap) {
    if (n <= 0 || cap <= 0) return 0;
    int32_t exact = n5_tok_lookup(t, s, n);
    if (exact >= N5_TOK_N_SPECIAL) { out[0] = exact; return 1; }
    int stack_parts[512];
    int *parts = (n + 1 <= 512) ? stack_parts : (int *)malloc((size_t)(n + 1) * sizeof(int));
    if (!parts) return 0;
    for (int i = 0; i <= n; i++) parts[i] = i;
    int np = n;
    while (np > 1) {
        int32_t best_r = 0x7fffffff;
        int best_i = -1;
        for (int i = 0; i < np - 1; i++) {
            int32_t r = n5_tok_lookup(t, s + parts[i], parts[i + 2] - parts[i]);
            if (r >= N5_TOK_N_SPECIAL && r < best_r) { best_r = r; best_i = i; }
        }
        if (best_i < 0) break;
        memmove(parts + best_i + 1, parts + best_i + 2, (size_t)(np - best_i - 1) * sizeof(int));
        np--;
    }
    int cnt = 0;
    for (int i = 0; i < np && cnt < cap; i++) {
        int32_t id = n5_tok_lookup(t, s + parts[i], parts[i + 1] - parts[i]);
        if (id >= 0) out[cnt++] = id;
    }
    if (parts != stack_parts) free(parts);
    return cnt;
}

static inline int n5_tok_encode(const n5_tok_t *t, const char *text, int32_t *out, int cap) {
    const uint8_t *s = (const uint8_t *)text;
    int len = (int)strlen(text);
    int pos = 0, cnt = 0;

    while (pos < len && cnt < cap) {
        int start = pos;
        int p1 = pos;
        uint32_t cp0 = n5_utf8_next(s, pos, len, &p1);
        int c0 = n5_cp_class(cp0);

        /* Branch 1 & 2: [^\r\n\p{L}\p{N}]? followed by Upper* Lower+ OR Upper+ Lower* */
        int is_word_start = 0;
        int wpos = pos;
        if (n5_cc_is_letter(c0)) {
            is_word_start = 1;
        } else if (c0 != N5_CC_NL && c0 != N5_CC_DIGIT && p1 < len) {
            int p2 = p1;
            uint32_t cp1 = n5_utf8_next(s, p1, len, &p2);
            if (n5_cc_is_letter(n5_cp_class(cp1))) {
                is_word_start = 1;
                wpos = p1;
            }
        }
        if (is_word_start) {
            /* Match Upper* Lower+ (Branch 1) or Upper+ Lower* (Branch 2).
             * Note: in PCRE2 greedy match, [Lu|Lo|M]*[Ll|Lo|M]+ consumes all leading Upper,
             * then all contiguous Lower|Lo|M; if an Upper run has NO following Lower, Branch 2 consumes Upper+. */
            int cur = wpos;
            int has_upper = 0, has_lower = 0;
            while (cur < len) {
                int np = cur;
                int cc = n5_cp_class(n5_utf8_next(s, cur, len, &np));
                if (cc == N5_CC_UPPER) { cur = np; has_upper = 1; }
                else break;
            }
            while (cur < len) {
                int np = cur;
                int cc = n5_cp_class(n5_utf8_next(s, cur, len, &np));
                if (n5_cc_is_lower_grp(cc)) { cur = np; has_lower = 1; }
                else break;
            }
            if (has_upper || has_lower) {
                pos = cur;
                cnt += n5_tok_encode_piece(t, s + start, pos - start, out + cnt, cap - cnt);
                continue;
            }
        }

        /* Branch 3 & 4: Right-to-left 3-digit grouping \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) */
        if (c0 == N5_CC_DIGIT) {
            int dend = p1, ndig = 1;
            while (dend < len) {
                int np = dend;
                if (n5_cp_class(n5_utf8_next(s, dend, len, &np)) == N5_CC_DIGIT) { dend = np; ndig++; }
                else break;
            }
            int first = (ndig % 3 == 0) ? 3 : (ndig % 3);
            int cur = pos;
            for (int k = 0; k < first; k++) n5_utf8_next(s, cur, len, &cur);
            pos = cur;
            cnt += n5_tok_encode_piece(t, s + start, pos - start, out + cnt, cap - cnt);
            continue;
        }

        /* Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
        int is_punct_run = 0;
        int pcur = pos;
        if (c0 == N5_CC_PUNCT) {
            is_punct_run = 1;
            pcur = p1;
        } else if (cp0 == ' ' && p1 < len) {
            int p2 = p1;
            if (n5_cp_class(n5_utf8_next(s, p1, len, &p2)) == N5_CC_PUNCT) {
                is_punct_run = 1;
                pcur = p2;
            }
        }
        if (is_punct_run) {
            while (pcur < len) {
                int np = pcur;
                if (n5_cp_class(n5_utf8_next(s, pcur, len, &np)) == N5_CC_PUNCT) pcur = np;
                else break;
            }
            while (pcur < len && (s[pcur] == '\r' || s[pcur] == '\n' || s[pcur] == '/')) pcur++;
            pos = pcur;
            cnt += n5_tok_encode_piece(t, s + start, pos - start, out + cnt, cap - cnt);
            continue;
        }

        /* Branch 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+ */
        if (n5_cc_is_ws(c0)) {
            int cur = pos, last_nl_end = -1;
            while (cur < len) {
                int np = cur;
                int cc = n5_cp_class(n5_utf8_next(s, cur, len, &np));
                if (!n5_cc_is_ws(cc)) break;
                if (cc == N5_CC_NL) last_nl_end = np;
                cur = np;
            }
            if (last_nl_end > 0) {
                pos = last_nl_end;
            } else if (cur < len) {
                /* Followed by \S: \s+(?!\S) leaves the final whitespace char for the next piece if >1 chars */
                int prev = pos, it = pos;
                while (it < cur) { prev = it; n5_utf8_next(s, it, len, &it); }
                pos = (prev > pos) ? prev : cur;
            } else {
                pos = cur;
            }
            cnt += n5_tok_encode_piece(t, s + start, pos - start, out + cnt, cap - cnt);
            continue;
        }

        /* Fallback: single codepoint */
        pos = p1;
        cnt += n5_tok_encode_piece(t, s + start, pos - start, out + cnt, cap - cnt);
    }
    return cnt;
}

/* Format Tekken v15 [MODEL_SETTINGS]{"reasoning_effort": "<effort>"}[/MODEL_SETTINGS]
 * Official InstructTokenizerV15 uses space after ':'; at pos==0 effort=="none" omits block,
 * while mid-session effort switches can pass emit_none=1 to explicitly override prior effort. */
static inline int n5_tok_append_model_settings_ex(const n5_tok_t *t, const char *effort, int emit_none,
                                                  int32_t *out, int cap) {
    if (!effort || !effort[0] || (!emit_none && strcmp(effort, "none") == 0) || cap < 4) return 0;
    int n = 0;
    out[n++] = N5_TOK_MSET;
    char buf[96];
    snprintf(buf, sizeof(buf), "{\"reasoning_effort\": \"%s\"}", effort);
    n += n5_tok_encode(t, buf, out + n, cap - n - 1);
    out[n++] = N5_TOK_MSET_END;
    return n;
}

static inline int n5_tok_append_model_settings(const n5_tok_t *t, const char *effort,
                                               int32_t *out, int cap) {
    return n5_tok_append_model_settings_ex(t, effort, 0, out, cap);
}

/* Format Tekken v15 [AVAILABLE_TOOLS]<json_array>[/AVAILABLE_TOOLS] (placed before [MODEL_SETTINGS] & first [INST]) */
static inline int n5_tok_append_available_tools(const n5_tok_t *t, const char *tools_json,
                                                int32_t *out, int cap) {
    if (!tools_json || tools_json[0] != '[' || cap < 4) return 0;
    int n = 0;
    out[n++] = N5_TOK_TOOLS;
    n += n5_tok_encode(t, tools_json, out + n, cap - n - 1);
    out[n++] = N5_TOK_TOOLS_END;
    return n;
}

/* Format Tekken v15 [TOOL_RESULTS]<raw_content>[/TOOL_RESULTS] (exact InstructTokenizerV13/V15 spec: no call_id!) */
static inline int n5_tok_append_tool_result(const n5_tok_t *t, const char *content,
                                            int32_t *out, int cap) {
    if (!content || cap < 4) return 0;
    int n = 0;
    out[n++] = N5_TOK_TRES;
    if (content[0]) n += n5_tok_encode(t, content, out + n, cap - n - 1);
    out[n++] = N5_TOK_TRES_END;
    return n;
}

#endif /* NEMO5_TOK_H */
