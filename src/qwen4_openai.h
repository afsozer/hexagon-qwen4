#ifndef QWEN4_OPENAI_H
#define QWEN4_OPENAI_H

#include "qwen4_kvcache.h"

/*
 * Standard OpenAI-Compatible HTTP API for hexagon-qwen4:
 *   - GET  /v1/models
 *   - POST /v1/chat/completions (stream: true|false, messages[], tools[], tool_calls,
 *                                reasoning_content, automatic prefix KV cache reuse,
 *                                full MTP K=2 + Leviathan lossless rejection sampling)
 *
 * Adapted from zenodante/hexagon-qwen4-v75 (MIT License).
 * Included by qwen4_serve.h (reuses g_srv, JSON helpers, UTF-8 streaming, MTP engine).
 */

typedef struct {
    char  *buf;
    size_t len;
    size_t cap;
} oai_sb_t;

static void oai_sb_init(oai_sb_t *sb, size_t init_cap) {
    sb->len = 0;
    sb->cap = (init_cap < 64) ? 64 : init_cap;
    sb->buf = (char *)malloc(sb->cap);
    if (sb->buf) sb->buf[0] = 0;
    else sb->cap = 0;
}

static void oai_sb_free(oai_sb_t *sb) {
    free(sb->buf);
    sb->buf = NULL;
    sb->len = sb->cap = 0;
}

static void oai_sb_reserve(oai_sb_t *sb, size_t extra) {
    if (!sb->buf) return;
    if (sb->len + extra + 1 <= sb->cap) return;
    size_t ncap = sb->cap * 2;
    while (ncap < sb->len + extra + 1) ncap *= 2;
    char *nb = (char *)realloc(sb->buf, ncap);
    if (!nb) return;
    sb->buf = nb;
    sb->cap = ncap;
}

static void oai_sb_append(oai_sb_t *sb, const char *s, size_t n) {
    if (!s || n == 0) return;
    oai_sb_reserve(sb, n);
    if (!sb->buf || sb->len + n + 1 > sb->cap) return;
    memcpy(sb->buf + sb->len, s, n);
    sb->len += n;
    sb->buf[sb->len] = 0;
}

static void oai_sb_appends(oai_sb_t *sb, const char *s) {
    if (s) oai_sb_append(sb, s, strlen(s));
}

static void oai_sb_append_json_str(oai_sb_t *sb, const uint8_t *s, size_t n) {
    oai_sb_reserve(sb, n * 2 + 4);
    oai_sb_append(sb, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        uint8_t c = s[i];
        if (c == '"')       oai_sb_append(sb, "\\\"", 2);
        else if (c == '\\') oai_sb_append(sb, "\\\\", 2);
        else if (c == '\n') oai_sb_append(sb, "\\n", 2);
        else if (c == '\r') oai_sb_append(sb, "\\r", 2);
        else if (c == '\t') oai_sb_append(sb, "\\t", 2);
        else if (c < 0x20) {
            char esc[8];
            int el = snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)c);
            oai_sb_append(sb, esc, (size_t)el);
        } else {
            oai_sb_append(sb, (const char *)&c, 1);
        }
    }
    oai_sb_append(sb, "\"", 1);
}

static const char *oai_json_decode_str(const char *p, oai_sb_t *out) {
    if (!p || *p != '"') return p;
    p++;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) {
            p++;
            if (*p == 'n')       oai_sb_append(out, "\n", 1);
            else if (*p == 'r')  oai_sb_append(out, "\r", 1);
            else if (*p == 't')  oai_sb_append(out, "\t", 1);
            else if (*p == '\\') oai_sb_append(out, "\\", 1);
            else if (*p == '"')  oai_sb_append(out, "\"", 1);
            else if (*p == '/')  oai_sb_append(out, "/", 1);
            else if (*p == 'u' && p[1] && p[2] && p[3] && p[4]) {
                unsigned cp = 0;
                for (int k = 1; k <= 4; k++) {
                    char c = p[k];
                    cp <<= 4;
                    if (c >= '0' && c <= '9') cp |= (unsigned)(c - '0');
                    else if (c >= 'a' && c <= 'f') cp |= (unsigned)(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') cp |= (unsigned)(c - 'A' + 10);
                }
                p += 4;
                if (cp < 0x80) {
                    char c1 = (char)cp;
                    oai_sb_append(out, &c1, 1);
                } else if (cp < 0x800) {
                    char u2[2] = { (char)(0xC0 | (cp >> 6)), (char)(0x80 | (cp & 0x3F)) };
                    oai_sb_append(out, u2, 2);
                } else {
                    char u3[3] = {
                        (char)(0xE0 | (cp >> 12)),
                        (char)(0x80 | ((cp >> 6) & 0x3F)),
                        (char)(0x80 | (cp & 0x3F))
                    };
                    oai_sb_append(out, u3, 3);
                }
            } else {
                oai_sb_append(out, p, 1);
            }
            p++;
        } else {
            oai_sb_append(out, p, 1);
            p++;
        }
    }
    return (*p == '"') ? (p + 1) : p;
}

static void oai_extract_content(const char *val, oai_sb_t *out) {
    if (!val) return;
    val = json_skip_ws(val);
    if (*val == '"') {
        oai_json_decode_str(val, out);
    } else if (*val == '[') {
        const char *p = val + 1;
        while (*p) {
            p = json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                const char *tv = json_find_top_val(p, "type");
                int is_text = 0;
                if (tv && *tv == '"') {
                    oai_sb_t tsb; oai_sb_init(&tsb, 16);
                    oai_json_decode_str(tv, &tsb);
                    if (tsb.buf && (strcmp(tsb.buf, "text") == 0 || strcmp(tsb.buf, "input_text") == 0)) is_text = 1;
                    oai_sb_free(&tsb);
                }
                if (is_text) {
                    const char *tx = json_find_top_val(p, "text");
                    if (tx && *tx == '"') oai_json_decode_str(tx, out);
                }
                p = json_skip_value(p);
            } else {
                p = json_skip_value(p);
            }
        }
    }
}

/* Parse a Qwen4 <tool_call> body supporting BOTH JSON and Qwen4 XML <function=...> */
static int oai_parse_tool_call_json(const char *raw, oai_sb_t *name_out, oai_sb_t *args_out) {
    if (!raw) return 0;
    const char *p = strchr(raw, '{');
    if (p) {
        const char *nv = json_find_top_val(p, "name");
        if (nv && *nv == '"') {
            oai_json_decode_str(nv, name_out);
            if (name_out->buf && name_out->len > 0) {
                const char *av = json_find_top_val(p, "arguments");
                if (!av) {
                    oai_sb_appends(args_out, "{}");
                    return 1;
                }
                av = json_skip_ws(av);
                if (*av == '"') {
                    oai_json_decode_str(av, args_out);
                } else {
                    const char *aend = json_skip_value(av);
                    if (aend > av) oai_sb_append(args_out, av, (size_t)(aend - av));
                    else oai_sb_appends(args_out, "{}");
                }
                return 1;
            }
        }
    }

    /* Format C: single-key shorthand {"fn_name": {...}} occasionally emitted inside <tool_call> */
    if (p) {
        const char *q = json_skip_ws(p + 1);
        if (*q == '"') {
            oai_sb_t ksb; oai_sb_init(&ksb, 64);
            const char *after_k = oai_json_decode_str(q, &ksb);
            after_k = json_skip_ws(after_k);
            if (*after_k == ':' && ksb.buf && ksb.len > 0) {
                const char *v = json_skip_ws(after_k + 1);
                if (*v == '{') {
                    const char *vend = json_skip_value(v);
                    const char *tail = json_skip_ws(vend);
                    if (vend > v && *tail == '}') {
                        oai_sb_append(name_out, ksb.buf, ksb.len);
                        oai_sb_append(args_out, v, (size_t)(vend - v));
                        oai_sb_free(&ksb);
                        return 1;
                    }
                }
            }
            oai_sb_free(&ksb);
        }
    }

    const char *fn = strstr(raw, "<function=");
    if (!fn) return 0;
    fn += 10;
    const char *fend = strchr(fn, '>');
    if (!fend || fend <= fn) return 0;
    oai_sb_append(name_out, fn, (size_t)(fend - fn));
    oai_sb_appends(args_out, "{");
    int n_params = 0;
    const char *q = fend + 1;
    while (q && *q) {
        const char *pm = strstr(q, "<parameter=");
        if (!pm) break;
        pm += 11;
        const char *pend = strchr(pm, '>');
        if (!pend || pend <= pm) break;
        const char *vstart = pend + 1;
        const char *vend = strstr(vstart, "</parameter>");
        if (!vend) break;
        if (vstart < vend && *vstart == '\r') vstart++;
        if (vstart < vend && *vstart == '\n') vstart++;
        const char *vt = vend;
        if (vt > vstart && vt[-1] == '\n') vt--;
        if (vt > vstart && vt[-1] == '\r') vt--;

        if (n_params > 0) oai_sb_appends(args_out, ",");
        oai_sb_append_json_str(args_out, (const uint8_t *)pm, (size_t)(pend - pm));
        oai_sb_appends(args_out, ":");
        size_t vlen = (size_t)(vt - vstart);
        int is_raw_json = 0;
        if (vlen > 0) {
            if ((vlen == 4 && memcmp(vstart, "true", 4) == 0) ||
                (vlen == 5 && memcmp(vstart, "false", 5) == 0) ||
                (vlen == 4 && memcmp(vstart, "null", 4) == 0) ||
                (vstart[0] == '{' && vt[-1] == '}') ||
                (vstart[0] == '[' && vt[-1] == ']')) {
                is_raw_json = 1;
            } else if ((vstart[0] >= '0' && vstart[0] <= '9') || vstart[0] == '-') {
                char tmp[64];
                if (vlen < sizeof(tmp)) {
                    memcpy(tmp, vstart, vlen); tmp[vlen] = 0;
                    char *ep = NULL;
                    strtod(tmp, &ep);
                    if (ep && *ep == 0) is_raw_json = 1;
                }
            }
        }
        if (is_raw_json) oai_sb_append(args_out, vstart, vlen);
        else oai_sb_append_json_str(args_out, (const uint8_t *)vstart, vlen);
        n_params++;
        q = vend + 12;
    }
    oai_sb_appends(args_out, "}");
    return 1;
}

typedef struct {
    char *id;
    char *name;
    char *arguments;
} oai_tool_call_t;

#define OAI_MAX_TOOL_CALLS 16

static int oai_sse_send_chunk(int cfd, const char *cmpl_id, long created, const char *model,
                              const char *delta_json, const char *finish_reason,
                              const char *usage_json) {
    oai_sb_t sb;
    oai_sb_init(&sb, 256);
    char hdr[192];
    int hl = snprintf(hdr, sizeof(hdr),
        "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":",
        cmpl_id, created);
    oai_sb_append(&sb, hdr, (size_t)hl);
    oai_sb_append_json_str(&sb, (const uint8_t *)model, strlen(model));
    oai_sb_appends(&sb, ",\"choices\":[{\"index\":0,\"delta\":");
    oai_sb_appends(&sb, delta_json ? delta_json : "{}");
    oai_sb_appends(&sb, ",\"finish_reason\":");
    if (finish_reason) oai_sb_append_json_str(&sb, (const uint8_t *)finish_reason, strlen(finish_reason));
    else oai_sb_appends(&sb, "null");
    oai_sb_appends(&sb, "}]");
    if (usage_json) {
        oai_sb_appends(&sb, ",\"usage\":");
        oai_sb_appends(&sb, usage_json);
    }
    oai_sb_appends(&sb, "}\n\n");
    int rc = sb.buf ? send_all(cfd, sb.buf, sb.len) : -1;
    oai_sb_free(&sb);
    return rc;
}

static int oai_sse_send_text(int cfd, const char *cmpl_id, long created, const char *model,
                             const char *field, const uint8_t *bytes, size_t len) {
    if (len == 0) return 0;
    oai_sb_t dsb;
    oai_sb_init(&dsb, len * 2 + 32);
    oai_sb_appends(&dsb, "{\"");
    oai_sb_appends(&dsb, field);
    oai_sb_appends(&dsb, "\":");
    oai_sb_append_json_str(&dsb, bytes, len);
    oai_sb_appends(&dsb, "}");
    int rc = oai_sse_send_chunk(cfd, cmpl_id, created, model, dsb.buf, NULL, NULL);
    oai_sb_free(&dsb);
    return rc;
}

static int oai_sse_send_tool_call(int cfd, const char *cmpl_id, long created, const char *model,
                                  int tc_idx, const char *tc_id, const char *name, const char *args) {
    oai_sb_t dsb;
    oai_sb_init(&dsb, 256);
    char pre[128];
    int pl = snprintf(pre, sizeof(pre),
        "{\"tool_calls\":[{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":",
        tc_idx, tc_id);
    oai_sb_append(&dsb, pre, (size_t)pl);
    oai_sb_append_json_str(&dsb, (const uint8_t *)name, strlen(name));
    oai_sb_appends(&dsb, ",\"arguments\":");
    oai_sb_append_json_str(&dsb, (const uint8_t *)args, strlen(args));
    oai_sb_appends(&dsb, "}}]}");
    int rc = oai_sse_send_chunk(cfd, cmpl_id, created, model, dsb.buf, NULL, NULL);
    oai_sb_free(&dsb);
    return rc;
}

static void oai_record_prefix_id(int32_t tok_id, int pos_after) {
    if (pos_after <= 0) return;
    if (pos_after > g_srv.oai_cap) {
        int ncap = (g_srv.oai_cap > 0) ? g_srv.oai_cap * 2 : 4096;
        while (ncap < pos_after) ncap *= 2;
        int32_t *ni = (int32_t *)realloc(g_srv.oai_ids, (size_t)ncap * sizeof(int32_t));
        if (!ni) return;
        g_srv.oai_ids = ni;
        g_srv.oai_cap = ncap;
    }
    g_srv.oai_ids[pos_after - 1] = tok_id;
    g_srv.oai_n_ids = pos_after;
}

static void handle_oai_models(int cfd) {
    pthread_mutex_lock(&g_srv.mu);
    const char *mid = (g_srv.is_nemo5 || srv_is_nemo5_dir(g_srv.dir)) ? "mistral-5-nano-95b" :
                      ((g_srv.is_inkling2 || srv_is_inkling2_dir(g_srv.dir)) ? "zero-cool-inkling2" : "qwen4-35b-a3b");
    pthread_mutex_unlock(&g_srv.mu);
    char js[256];
    snprintf(js, sizeof(js),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":1740000000,\"owned_by\":\"hexa-v79\"}]}",
        mid);
    send_json_resp(cfd, 200, js);
}

/* OpenAI-compatible /v1/chat/completions handler for Mistral 5 Nano (Tekken v15 native tools + reasoning_effort) */
static void handle_oai_chat_completions_nemo5(int cfd, const char *body, const char *req_model,
                                              int stream, float temp, int max_tokens,
                                              const char *msgs_val, const char *tools_val, int has_tools,
                                              const char *sys_text, int think) {
    n5_model_t *m = &g_srv.n5_model;
    char effort[16] = {0};
    if (json_get_string(body, "reasoning_effort", effort, sizeof(effort)) > 0 && srv_is_valid_n5_effort(effort)) {
        /* use explicit reasoning_effort */
    } else if (json_get_string(body, "effort", effort, sizeof(effort)) > 0 && srv_is_valid_n5_effort(effort)) {
        /* use explicit effort */
    } else if (think) {
        snprintf(effort, sizeof(effort), "high");
    } else if (srv_is_valid_n5_effort(g_srv.n5_effort)) {
        snprintf(effort, sizeof(effort), "%s", g_srv.n5_effort);
    } else {
        snprintf(effort, sizeof(effort), "low");
    }

    char *tools_json = NULL;
    if (has_tools && tools_val) {
        const char *ts = json_skip_ws(tools_val);
        const char *te = json_skip_value(ts);
        if (te > ts + 2 && (size_t)(te - ts) < 65536u) {
            size_t tlen = (size_t)(te - ts);
            tools_json = (char *)malloc(tlen + 1);
            if (tools_json) { memcpy(tools_json, ts, tlen); tools_json[tlen] = 0; }
        }
    }

    /* Keep g_srv.mu unlocked during tokenization & prefix matching (g_srv.busy == 1 grants exclusive engine access!) */
    pthread_mutex_unlock(&g_srv.mu);

    n5_pool_repin(&m->pool, 0);
    n5_pool_set_active(&m->pool, 1);
    srv_n5_cdsp_power(m, 1);
    m->tail_skip_eps = (strcmp(effort, "none") == 0) ? 0.025f : 0.0f;

    int ids_cap = (m->max_seq > 64) ? (m->max_seq - 64) : m->max_seq;
    int32_t *ids = (int32_t *)malloc((size_t)ids_cap * sizeof(int32_t));
    if (!ids) {
        free(tools_json);
        srv_n5_cdsp_power(m, 0);
        atomic_store_explicit(&m->pool.active, 0, memory_order_relaxed);
        pthread_mutex_lock(&g_srv.mu);
        g_srv.busy = 0; g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 500, "{\"error\":{\"message\":\"Out of memory\",\"type\":\"server_error\"}}");
        return;
    }

    /* 1. Build complete Tekken v15 token sequence from pos=0 to enable exact RAM + disk KV prefix reuse! */
    int n_ids = 0;
    ids[n_ids++] = N5_TOK_BOS;
    if (sys_text && sys_text[0]) {
        ids[n_ids++] = N5_TOK_SYS;
        n_ids += n5_tok_encode(&m->tok, sys_text, ids + n_ids, ids_cap - n_ids - 512);
        ids[n_ids++] = N5_TOK_SYS_END;
    }
    if (tools_json) {
        n_ids += n5_tok_append_available_tools(&m->tok, tools_json, ids + n_ids, ids_cap - n_ids - 256);
    }
    n_ids += n5_tok_append_model_settings(&m->tok, effort, ids + n_ids, ids_cap - n_ids - 128);
    int sys_end_n = n_ids;

    /* Encode user/assistant/tool messages in exact Tekken v15 format */
    {
        const char *p = json_skip_ws(msgs_val) + 1;
        while (*p && n_ids < ids_cap - 64) {
            p = json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                const char *rv = json_find_top_val(p, "role");
                oai_sb_t rsb; oai_sb_init(&rsb, 16);
                if (rv && *rv == '"') oai_json_decode_str(rv, &rsb);
                const char *role = rsb.buf ? rsb.buf : "";

                if (strcmp(role, "user") == 0 || strcmp(role, "assistant") == 0 || strcmp(role, "tool") == 0) {
                    oai_sb_t csb; oai_sb_init(&csb, 256);
                    oai_extract_content(json_find_top_val(p, "content"), &csb);
                    if (strcmp(role, "user") == 0) {
                        ids[n_ids++] = N5_TOK_INST;
                        if (csb.len > 0) n_ids += n5_tok_encode(&m->tok, csb.buf, ids + n_ids, ids_cap - n_ids - 32);
                        ids[n_ids++] = N5_TOK_INST_END;
                    } else if (strcmp(role, "tool") == 0) {
                        n_ids += n5_tok_append_tool_result(&m->tok, csb.buf ? csb.buf : "", ids + n_ids, ids_cap - n_ids - 32);
                    } else {
                        const char *rcv = json_find_top_val(p, "reasoning_content");
                        int emitted_think_hist = 0;
                        if (rcv && *json_skip_ws(rcv) == '"') {
                            oai_sb_t rcsb; oai_sb_init(&rcsb, 128);
                            oai_json_decode_str(json_skip_ws(rcv), &rcsb);
                            if (rcsb.len > 0 && n_ids < ids_cap - 48) {
                                ids[n_ids++] = N5_TOK_THINK;
                                n_ids += n5_tok_encode(&m->tok, rcsb.buf, ids + n_ids, ids_cap - n_ids - 32);
                                ids[n_ids++] = N5_TOK_THINK_END;
                                emitted_think_hist = 1;
                            }
                            oai_sb_free(&rcsb);
                        }
                        if (!emitted_think_hist && strcmp(effort, "none") == 0 && n_ids + 2 < ids_cap - 48) {
                            /* Match Turn 1's prefilled empty [THINK][/THINK] so Turn 2+ gets 100% RAM prefix hit! */
                            ids[n_ids++] = N5_TOK_THINK;
                            ids[n_ids++] = N5_TOK_THINK_END;
                        }
                        if (csb.len > 0) n_ids += n5_tok_encode(&m->tok, csb.buf, ids + n_ids, ids_cap - n_ids - 32);
                        const char *tcv = json_find_top_val(p, "tool_calls");
                        if (tcv && *json_skip_ws(tcv) == '[') {
                            const char *tp = json_skip_ws(tcv) + 1;
                            while (*tp && n_ids < ids_cap - 48) {
                                tp = json_skip_ws(tp);
                                if (*tp == ']' || !*tp) break;
                                if (*tp == ',') { tp++; continue; }
                                if (*tp == '{') {
                                    const char *fv = json_find_top_val(tp, "function");
                                    if (fv && *json_skip_ws(fv) == '{') {
                                        oai_sb_t nsb, asb; oai_sb_init(&nsb, 64); oai_sb_init(&asb, 128);
                                        const char *nv = json_find_top_val(fv, "name");
                                        const char *av = json_find_top_val(fv, "arguments");
                                        if (nv && *json_skip_ws(nv) == '"') oai_json_decode_str(json_skip_ws(nv), &nsb);
                                        if (av && *json_skip_ws(av) == '"') oai_json_decode_str(json_skip_ws(av), &asb);
                                        if (nsb.len > 0) {
                                            ids[n_ids++] = N5_TOK_TCALL;
                                            n_ids += n5_tok_encode(&m->tok, nsb.buf, ids + n_ids, ids_cap - n_ids - 32);
                                            ids[n_ids++] = N5_TOK_ARGS;
                                            n_ids += n5_tok_encode(&m->tok, asb.len > 0 ? asb.buf : "{}", ids + n_ids, ids_cap - n_ids - 16);
                                        }
                                        oai_sb_free(&nsb); oai_sb_free(&asb);
                                    }
                                    tp = json_skip_value(tp);
                                } else {
                                    tp = json_skip_value(tp);
                                }
                            }
                        }
                        ids[n_ids++] = N5_TOK_EOS;
                    }
                    oai_sb_free(&csb);
                }
                oai_sb_free(&rsb);
                p = json_skip_value(p);
            } else {
                p = json_skip_value(p);
            }
        }
    }

    if (strcmp(effort, "none") == 0 && n_ids + 2 < ids_cap) {
        ids[n_ids++] = N5_TOK_THINK;
        ids[n_ids++] = N5_TOK_THINK_END;
    }

    /* 2. Dalga 2B: Multi-turn OpenAI KV Prefix Reuse (0ms live RAM hit -> 62ms sys_*.n5pc disk hit -> fresh prefill!) */
    int cached_tokens = 0;
    if (g_srv.oai_ids && g_srv.oai_n_ids > 0 && m->pos == g_srv.oai_n_ids &&
        g_srv.oai_n_ids < n_ids && n_ids + 64 < m->max_seq &&
        memcmp(ids, g_srv.oai_ids, (size_t)g_srv.oai_n_ids * sizeof(int32_t)) == 0) {
        cached_tokens = g_srv.oai_n_ids;
    } else {
        n5_state_reset(m);
        n5_sam_reset_session(&g_srv.n5_sam);
        g_srv.n5_mtp.pos = 0;
        g_srv.n5_active_effort[0] = 0;
        g_srv.oai_n_ids = 0;
        if ((sys_text && sys_text[0]) || tools_json) {
            srv_apply_nemo5_system_prompt(m, sys_text ? sys_text : "", tools_json, effort);
            if (m->pos == sys_end_n && sys_end_n < n_ids) cached_tokens = sys_end_n;
            else if (m->pos > 0) { n5_state_reset(m); n5_sam_reset_session(&g_srv.n5_sam); }
        }
    }
    free(tools_json);

    int prefill_n = n_ids - cached_tokens;
    const int32_t *prefill_ids = ids + cached_tokens;
    int prompt_tokens = n_ids;
    int prefill_rc = 0;
    double tpf0 = now_s();
    n5_set_sampling_margin(m, temp, 0.005f);
    for (int i = 0; i < prefill_n; i++) n5_sam_feed(&g_srv.n5_sam, prefill_ids[i]);
    if (prefill_n >= 4) {
        prefill_rc = n5_prefill_batch_ex(m, prefill_ids, prefill_n, 1, &g_srv.abort_gen);
    } else if (prefill_n > 0) {
        for (int i = 0; i < prefill_n; i++) {
            if (atomic_load(&g_srv.abort_gen)) { prefill_rc = 1; break; }
            if (n5_forward_token(m, prefill_ids[i], i == prefill_n - 1) != 0) { prefill_rc = -1; break; }
        }
    }
    if (prefill_rc == 0 && m->pos == n_ids) {
        if (n_ids + 256 > g_srv.oai_cap) {
            int ncap = (g_srv.oai_cap > 0) ? g_srv.oai_cap * 2 : 4096;
            while (ncap < n_ids + 512) ncap *= 2;
            int32_t *ni = (int32_t *)realloc(g_srv.oai_ids, (size_t)ncap * sizeof(int32_t));
            if (ni) { g_srv.oai_ids = ni; g_srv.oai_cap = ncap; }
        }
        if (g_srv.oai_ids && g_srv.oai_cap >= n_ids) {
            memcpy(g_srv.oai_ids, ids, (size_t)n_ids * sizeof(int32_t));
            g_srv.oai_n_ids = n_ids;
        }
    } else {
        g_srv.oai_n_ids = 0;
    }
    HEXA_LOG("[OPENAI-N5] /v1/chat/completions prompt=%d cached=%d prefill=%d (%.1f ms) effort=%s stream=%d tools=%d",
             n_ids, cached_tokens, prefill_n, (now_s() - tpf0) * 1000.0, effort, stream, has_tools);
    free(ids);

    long created = (long)time(NULL);
    char cmpl_id[64];
    snprintf(cmpl_id, sizeof(cmpl_id), "chatcmpl-n5-%lx%04x", (unsigned long)created, (unsigned)(rand() & 0xffff));
    const char *model_out = (req_model && req_model[0]) ? req_model : "mistral-5-nano-95b";

    if (stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        send_all(cfd, sse_hdr, strlen(sse_hdr));
        oai_sse_send_chunk(cfd, cmpl_id, created, model_out, "{\"role\":\"assistant\",\"content\":\"\"}", NULL, NULL);
    }

    oai_sb_t content_sb, think_sb;
    oai_sb_init(&content_sb, 512);
    oai_sb_init(&think_sb, 256);
    oai_tool_call_t tcs[OAI_MAX_TOOL_CALLS];
    memset(tcs, 0, sizeof(tcs));
    int n_tcs = 0;

    int in_think = 0, in_tc = 0;
    n5_json_fsm_t tc_fsm;
    memset(&tc_fsm, 0, sizeof(tc_fsm));
    char tc_name[128]; size_t tc_name_len = 0;
    size_t tc_args_cap = 16384u, tc_args_len = 0;
    char *tc_args = (char *)malloc(tc_args_cap);
    uint8_t utf_buf[256]; size_t utf_len = 0;
    int generated = 0;
    int hit_eos = 0;
    double td0 = now_s();
    float min_p = 0.005f;
    int trunc_budget = (m->exp_fmt == N5_EXP_FMT_Q233_5L) ? 160 : 110;

    #define N5_OAI_RECORD_COMMITTED(T_) do { \
        if (g_srv.oai_n_ids >= g_srv.oai_cap) { \
            int _nc = (g_srv.oai_cap > 0) ? (g_srv.oai_cap * 2) : 4096; \
            int32_t *_ni = (int32_t *)realloc(g_srv.oai_ids, (size_t)_nc * sizeof(int32_t)); \
            if (_ni) { g_srv.oai_ids = _ni; g_srv.oai_cap = _nc; } \
        } \
        if (g_srv.oai_ids && g_srv.oai_n_ids < g_srv.oai_cap) g_srv.oai_ids[g_srv.oai_n_ids++] = (T_); \
    } while (0)

    #define N5_OAI_FLUSH_TC() do { \
        if (in_tc && tc_name_len > 0 && n_tcs < OAI_MAX_TOOL_CALLS) { \
            const char *_ns = tc_name; size_t _nl = tc_name_len; \
            while (_nl > 0 && (*_ns == ' ' || *_ns == '\n' || *_ns == '\r' || *_ns == '\t')) { _ns++; _nl--; } \
            while (_nl > 0 && (_ns[_nl-1] == ' ' || _ns[_nl-1] == '\n' || _ns[_nl-1] == '\r' || _ns[_nl-1] == '\t')) _nl--; \
            const char *_as = tc_args ? tc_args : "{}"; size_t _al = tc_args ? tc_args_len : 2; \
            while (_al > 0 && (*_as == ' ' || *_as == '\n' || *_as == '\r' || *_as == '\t')) { _as++; _al--; } \
            while (_al > 0 && (_as[_al-1] == ' ' || _as[_al-1] == '\n' || _as[_al-1] == '\r' || _as[_al-1] == '\t')) _al--; \
            if (_nl > 0) { \
                char _cid[32]; snprintf(_cid, sizeof(_cid), "call_%04x%04x", (unsigned)(rand() & 0xffff), n_tcs); \
                tcs[n_tcs].id = strdup(_cid); \
                tcs[n_tcs].name = (char *)malloc(_nl + 1); if (tcs[n_tcs].name) { memcpy(tcs[n_tcs].name, _ns, _nl); tcs[n_tcs].name[_nl] = 0; } \
                if (_al >= 2 && _as[0] == '{') { \
                    tcs[n_tcs].arguments = (char *)malloc(_al + 1); \
                    if (tcs[n_tcs].arguments) { memcpy(tcs[n_tcs].arguments, _as, _al); tcs[n_tcs].arguments[_al] = 0; } \
                } else { \
                    tcs[n_tcs].arguments = strdup("{}"); \
                } \
                if (stream && tcs[n_tcs].name && tcs[n_tcs].arguments) { \
                    oai_sse_send_tool_call(cfd, cmpl_id, created, model_out, n_tcs, _cid, tcs[n_tcs].name, tcs[n_tcs].arguments); \
                } \
                n_tcs++; \
            } \
        } \
        in_tc = 0; tc_name_len = 0; tc_args_len = 0; \
    } while (0)

    #define N5_OAI_CONSUME(T_) do { \
        int32_t _t = (T_); \
        if (_t == N5_TOK_THINK) { \
            if (utf_len > 0) { \
                if (stream) oai_sse_send_text(cfd, cmpl_id, created, model_out, in_think ? "reasoning_content" : "content", utf_buf, utf_len); \
                else oai_sb_append(in_think ? &think_sb : &content_sb, (const char *)utf_buf, utf_len); \
                utf_len = 0; \
            } \
            if (in_tc) { N5_OAI_FLUSH_TC(); } \
            in_think = 1; \
        } else if (_t == N5_TOK_THINK_END) { \
            if (utf_len > 0) { \
                if (stream) oai_sse_send_text(cfd, cmpl_id, created, model_out, in_think ? "reasoning_content" : "content", utf_buf, utf_len); \
                else oai_sb_append(in_think ? &think_sb : &content_sb, (const char *)utf_buf, utf_len); \
                utf_len = 0; \
            } \
            in_think = 0; \
        } else if (_t == N5_TOK_TCALL) { \
            if (utf_len > 0) { \
                if (stream) oai_sse_send_text(cfd, cmpl_id, created, model_out, in_think ? "reasoning_content" : "content", utf_buf, utf_len); \
                else oai_sb_append(in_think ? &think_sb : &content_sb, (const char *)utf_buf, utf_len); \
                utf_len = 0; \
            } \
            if (in_tc) { N5_OAI_FLUSH_TC(); } \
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
                    if (stream) oai_sse_send_text(cfd, cmpl_id, created, model_out, in_think ? "reasoning_content" : "content", utf_buf, utf_len); \
                    else oai_sb_append(in_think ? &think_sb : &content_sb, (const char *)utf_buf, utf_len); \
                    utf_len = 0; \
                } \
                if (_plen < sizeof(utf_buf)) { \
                    memcpy(utf_buf + utf_len, _piece, _plen); utf_len += _plen; \
                    size_t _ok = utf8_complete_prefix(utf_buf, utf_len); \
                    if (_ok > 0) { \
                        if (stream) oai_sse_send_text(cfd, cmpl_id, created, model_out, in_think ? "reasoning_content" : "content", utf_buf, _ok); \
                        else oai_sb_append(in_think ? &think_sb : &content_sb, (const char *)utf_buf, _ok); \
                        if (_ok < utf_len) memmove(utf_buf, utf_buf + _ok, utf_len - _ok); \
                        utf_len -= _ok; \
                    } \
                } \
            } \
        } \
    } while (0)

    if (prefill_rc == 0 && !atomic_load(&g_srv.abort_gen) && m->logits_ptr) {
        int32_t cur = n5_sample(m, m->logits_ptr, temp, min_p);
        int cur_is_fed = 0;
        while (generated < max_tokens && cur != N5_TOK_EOS) {
            N5_OAI_CONSUME(cur);
            n5_sam_feed(&g_srv.n5_sam, cur);
            generated++;
            cur_is_fed = 0;
            if (generated >= max_tokens || atomic_load(&g_srv.abort_gen) || m->pos + 2 >= m->max_seq) break;

            int32_t drafts[N5_SPEC_MAX_DRAFT];
            n5_draft_dist_t draft_q[N5_SPEC_MAX_DRAFT];
            int nd = 0, draft_src = N5_DRAFT_SRC_NONE, has_q = 0;
            int rem = max_tokens - generated;
            int avail_ctx = m->max_seq - m->pos - 1;
            int want_k = rem < N5_SPEC_MAX_DRAFT ? rem : N5_SPEC_MAX_DRAFT;
            if (want_k > avail_ctx) want_k = avail_ctx;
            if (in_tc == 0 && want_k >= 1) {
                nd = n5_spec_draft_cascade(m, &g_srv.n5_sbuf, &g_srv.n5_sam, NULL,
                                           1, 0, 0, n5_self_spec_allowed(m, srv_n5_self_spec_opt_in()),
                                           cur, want_k, temp, min_p,
                                           drafts, draft_q, &has_q, &draft_src, NULL);
            }
            if (nd > 0 && m->pos + 1 + nd <= m->max_seq) {
                int n_acc = 0; int32_t bonus = N5_TOK_EOS;
                float next_h[N5_DIM];
                if (n5_verify_batch_ex(m, &g_srv.n5_sbuf, cur, drafts, nd, has_q ? draft_q : NULL,
                                       temp, min_p, trunc_budget,
                                       &n_acc, &bonus, next_h) != 0) { cur_is_fed = 1; break; }
                cur_is_fed = 1;
                N5_OAI_RECORD_COMMITTED(cur);
                for (int k = 0; k < n_acc; k++) N5_OAI_RECORD_COMMITTED(drafts[k]);
                memcpy(m->last_h_trunk, next_h, sizeof(next_h));
                if (draft_src == N5_DRAFT_SRC_SAM) {
                    g_srv.n5_sam.rounds++; g_srv.n5_sam.drafts += (uint64_t)nd; g_srv.n5_sam.accepted += (uint64_t)n_acc;
                    if (n_acc == 0) { g_srv.n5_sam.streak = 0; g_srv.n5_sam.cooldown = 4; } else g_srv.n5_sam.streak++;
                }
                for (int k = 0; k < n_acc && generated < max_tokens; k++) {
                    if (drafts[k] == N5_TOK_EOS) { hit_eos = 1; cur = N5_TOK_EOS; cur_is_fed = 1; goto n5_oai_end; }
                    N5_OAI_CONSUME(drafts[k]);
                    n5_sam_feed(&g_srv.n5_sam, drafts[k]);
                    generated++;
                }
                cur = bonus;
                cur_is_fed = (generated >= max_tokens && cur != N5_TOK_EOS) ? 1 : 0;
            } else {
                if (n5_forward_token(m, cur, 1) != 0 || !m->logits_ptr) { cur_is_fed = 1; break; }
                cur_is_fed = 1;
                N5_OAI_RECORD_COMMITTED(cur);
                cur = (in_tc == 2) ? n5_sample_json_guarded(m, m->logits_ptr, temp, min_p, &tc_fsm)
                                   : n5_sample(m, m->logits_ptr, temp, min_p);
                cur_is_fed = 0;
            }
        }
        if (cur == N5_TOK_EOS) {
            hit_eos = 1;
            if (!cur_is_fed && m->pos + 1 < m->max_seq) {
                if (n5_forward_token(m, N5_TOK_EOS, 0) == 0) {
                    N5_OAI_RECORD_COMMITTED(N5_TOK_EOS);
                    n5_sam_feed(&g_srv.n5_sam, N5_TOK_EOS);
                }
            }
        } else if (!cur_is_fed && generated > 0 && cur >= 0 && m->pos + 1 < m->max_seq) {
            if (n5_forward_token(m, cur, 0) == 0) N5_OAI_RECORD_COMMITTED(cur);
        }
    }
n5_oai_end: ;
    if (m->pos != g_srv.oai_n_ids) g_srv.oai_n_ids = 0;
    #undef N5_OAI_RECORD_COMMITTED
    if (utf_len > 0) {
        if (stream) oai_sse_send_text(cfd, cmpl_id, created, model_out, in_think ? "reasoning_content" : "content", utf_buf, utf_len);
        else oai_sb_append(in_think ? &think_sb : &content_sb, (const char *)utf_buf, utf_len);
    }
    if (in_tc) { N5_OAI_FLUSH_TC(); }
    #undef N5_OAI_CONSUME
    #undef N5_OAI_FLUSH_TC
    free(tc_args);

    srv_n5_cdsp_power(m, 0);
    atomic_store_explicit(&m->pool.active, 0, memory_order_relaxed);
    double dt = now_s() - td0;
    double tok_s = (generated > 1 && dt > 0.001) ? ((generated - 1) / dt) : (dt > 0.001 ? generated / dt : 0.0);

    pthread_mutex_lock(&g_srv.mu);
    g_srv.last_tok_s = tok_s;
    g_srv.last_active_s = now_s();
    g_srv.busy = 0; g_srv.busy_kind = 0;
    pthread_mutex_unlock(&g_srv.mu);

    const char *fin = (n_tcs > 0) ? "tool_calls" : (hit_eos ? "stop" : "length");
    char usage[128];
    snprintf(usage, sizeof(usage), "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}",
             prompt_tokens, generated, prompt_tokens + generated);

    if (stream) {
        oai_sse_send_chunk(cfd, cmpl_id, created, model_out, "{}", fin, usage);
        send_all(cfd, "data: [DONE]\n\n", 14);
    } else {
        oai_sb_t resp; oai_sb_init(&resp, 1024);
        char pre[256];
        int pl = snprintf(pre, sizeof(pre),
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", cmpl_id, created);
        oai_sb_append(&resp, pre, (size_t)pl);
        oai_sb_append_json_str(&resp, (const uint8_t *)model_out, strlen(model_out));
        oai_sb_appends(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (content_sb.len > 0 || n_tcs == 0)
            oai_sb_append_json_str(&resp, (const uint8_t *)(content_sb.buf ? content_sb.buf : ""), content_sb.len);
        else
            oai_sb_appends(&resp, "null");
        if (think_sb.len > 0) {
            oai_sb_appends(&resp, ",\"reasoning_content\":");
            oai_sb_append_json_str(&resp, (const uint8_t *)think_sb.buf, think_sb.len);
        }
        if (n_tcs > 0) {
            oai_sb_appends(&resp, ",\"tool_calls\":[");
            for (int i = 0; i < n_tcs; i++) {
                if (i > 0) oai_sb_appends(&resp, ",");
                oai_sb_appends(&resp, "{\"id\":");
                oai_sb_append_json_str(&resp, (const uint8_t *)(tcs[i].id ? tcs[i].id : "call_0"), strlen(tcs[i].id ? tcs[i].id : "call_0"));
                oai_sb_appends(&resp, ",\"type\":\"function\",\"function\":{\"name\":");
                oai_sb_append_json_str(&resp, (const uint8_t *)(tcs[i].name ? tcs[i].name : ""), strlen(tcs[i].name ? tcs[i].name : ""));
                oai_sb_appends(&resp, ",\"arguments\":");
                oai_sb_append_json_str(&resp, (const uint8_t *)(tcs[i].arguments ? tcs[i].arguments : "{}"), strlen(tcs[i].arguments ? tcs[i].arguments : "{}"));
                oai_sb_appends(&resp, "}}");
            }
            oai_sb_appends(&resp, "]");
        }
        oai_sb_appends(&resp, "},\"finish_reason\":");
        oai_sb_append_json_str(&resp, (const uint8_t *)fin, strlen(fin));
        oai_sb_appends(&resp, "}],\"usage\":");
        oai_sb_appends(&resp, usage);
        oai_sb_appends(&resp, "}");
        send_json_resp(cfd, 200, resp.buf ? resp.buf : "{}");
        oai_sb_free(&resp);
    }

    for (int i = 0; i < n_tcs; i++) { free(tcs[i].id); free(tcs[i].name); free(tcs[i].arguments); }
    oai_sb_free(&content_sb);
    oai_sb_free(&think_sb);
}

static void handle_oai_chat_completions(int cfd, const char *body, size_t body_len) {
    (void)body_len;
    char req_model[96] = "qwen4-35b-a3b";
    json_get_string(body, "model", req_model, sizeof(req_model));
    int stream = json_get_bool(body, "stream", 0);
    float temp = (float)json_get_num(body, "temperature", 0.7);
    if (temp < 0.0f) temp = 0.0f;
    int max_tokens = (int)json_get_num(body, "max_tokens", -1);
    if (max_tokens < 0) max_tokens = (int)json_get_num(body, "max_completion_tokens", 2048);
    if (max_tokens < 1) max_tokens = 1;
    if (max_tokens > 16384) max_tokens = 16384;

    const char *tools_val = json_find_top_val(body, "tools");
    int has_tools = (tools_val && *json_skip_ws(tools_val) == '[');
    if (has_tools) {
        const char *tp = json_skip_ws(tools_val + 1);
        if (*tp == ']') has_tools = 0;
    }

    int think = 0;
    if (json_find_top_val(body, "enable_thinking") != NULL)
        think = json_get_bool(body, "enable_thinking", 0);
    else if (json_find_top_val(body, "think") != NULL)
        think = json_get_bool(body, "think", 0);
    else if (has_tools && (g_auto_think_tools > 0 || (g_auto_think_tools < 0 && g_moe_active_k < Q4_TOP_K)))
        think = 1;

    const char *msgs_val = json_find_top_val(body, "messages");
    if (!msgs_val || *json_skip_ws(msgs_val) != '[') {
        send_json_resp(cfd, 400, "{\"error\":{\"message\":\"Missing required 'messages' array\",\"type\":\"invalid_request_error\"}}");
        return;
    }

    oai_sb_t sys_sb;
    oai_sb_init(&sys_sb, 512);
    {
        const char *p = json_skip_ws(msgs_val) + 1;
        while (*p) {
            p = json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                const char *rv = json_find_top_val(p, "role");
                oai_sb_t rsb; oai_sb_init(&rsb, 16);
                if (rv && *rv == '"') oai_json_decode_str(rv, &rsb);
                if (rsb.buf && (strcmp(rsb.buf, "system") == 0 || strcmp(rsb.buf, "developer") == 0)) {
                    const char *cv = json_find_top_val(p, "content");
                    if (sys_sb.len > 0) oai_sb_appends(&sys_sb, "\n\n");
                    oai_extract_content(cv, &sys_sb);
                }
                oai_sb_free(&rsb);
                p = json_skip_value(p);
            } else {
                p = json_skip_value(p);
            }
        }
    }
    pthread_mutex_lock(&g_srv.mu);
    for (int w = 0; g_srv.busy && g_srv.busy_kind == 2 && w < 100; w++) {
        atomic_store(&g_srv.abort_gen, 1);
        pthread_mutex_unlock(&g_srv.mu);
        usleep(20000);
        pthread_mutex_lock(&g_srv.mu);
    }
    if (g_srv.busy) {
        pthread_mutex_unlock(&g_srv.mu);
        oai_sb_free(&sys_sb);
        send_json_resp(cfd, 429, "{\"error\":{\"message\":\"Server is busy processing another request\",\"type\":\"rate_limit_error\"}}");
        return;
    }
    if (g_srv.is_inkling2 || (!g_srv.loaded && srv_is_inkling2_dir(g_srv.dir))) {
        pthread_mutex_unlock(&g_srv.mu);
        oai_sb_free(&sys_sb);
        send_json_resp(cfd, 501, "{\"error\":{\"message\":\"OpenAI endpoint is not implemented for Inkling2; use /v1/chat\",\"type\":\"not_implemented\"}}");
        return;
    }
    g_srv.busy = 1;
    g_srv.busy_kind = 1;
    g_srv.running_state_id[0] = 0;
    g_srv.active_state_id[0] = 0; /* Invalidate named-session KV tag whenever OpenAI mutates live state */
    g_srv.has_autosave = 0;
    g_srv.discard_running_state = 0;
    atomic_store(&g_srv.abort_gen, 0);

    if (!g_srv.loaded) {
        if (srv_ensure_loaded_locked() != 0) {
            g_srv.busy = 0;
            g_srv.busy_kind = 0;
            pthread_mutex_unlock(&g_srv.mu);
            oai_sb_free(&sys_sb);
            send_json_resp(cfd, 500, "{\"error\":{\"message\":\"Failed to load model\",\"type\":\"server_error\"}}");
            return;
        }
    }
    if (g_srv.is_nemo5) {
        handle_oai_chat_completions_nemo5(cfd, body, req_model, stream, temp, max_tokens,
                                          msgs_val, tools_val, has_tools, sys_sb.buf, think);
        oai_sb_free(&sys_sb);
        return;
    }
    if (g_srv.is_inkling2) {
        g_srv.busy = 0;
        g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        oai_sb_free(&sys_sb);
        send_json_resp(cfd, 501, "{\"error\":{\"message\":\"OpenAI endpoint is not implemented for Inkling2; use /v1/chat\",\"type\":\"not_implemented\"}}");
        return;
    }
    if (has_tools) {
        if (sys_sb.len > 0) oai_sb_appends(&sys_sb, "\n\n");
        oai_sb_appends(&sys_sb,
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n");
        const char *p = json_skip_ws(tools_val) + 1;
        while (*p) {
            p = json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            const char *end = json_skip_value(p);
            if (end > p) {
                oai_sb_append(&sys_sb, p, (size_t)(end - p));
                oai_sb_appends(&sys_sb, "\n");
            }
            p = end;
        }
        oai_sb_appends(&sys_sb,
            "</tools>\n\n"
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n"
            "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
            "</tool_call>");
    }
    q4_model_t *m = &g_srv.model;
    m->lm_topk_hint = Q4_LM_TOPK;
    if (m->loop.loaded) {
        m->loop.mode = g_srv.loop_mode;
        m->loop.prompt_tail_w = 1;
        m->loop.stat_tokens = m->loop.stat_p1 = m->loop.stat_p2 = m->loop.stat_p3 = 0;
        m->loop.stat_sidecar_s = 0.0;
    }
    pthread_mutex_unlock(&g_srv.mu);

    int ids_cap = m->state.max_seq - 64;
    if (ids_cap < 4096) ids_cap = 4096;
    if (ids_cap > Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES - 64) ids_cap = Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES - 64;
    int32_t *ids = (int32_t *)malloc((size_t)ids_cap * sizeof(int32_t));
    if (!ids) {
        oai_sb_free(&sys_sb);
        pthread_mutex_lock(&g_srv.mu);
        g_srv.busy = 0; g_srv.busy_kind = 0;
        pthread_mutex_unlock(&g_srv.mu);
        send_json_resp(cfd, 500, "{\"error\":{\"message\":\"Out of memory\",\"type\":\"server_error\"}}");
        return;
    }
    int n_ids = 0;

    n_ids += q4_chat_effort(&m->tok, ids + n_ids, ids_cap - n_ids, think);
    int sys_end_n = 0;
    if (sys_sb.len > 0 && n_ids < ids_cap - 128) {
        ids[n_ids++] = Q4_TOK_IM_START;
        n_ids += q4_tok_encode(&m->tok, "system\n", ids + n_ids, ids_cap - n_ids - 64);
        n_ids += srv_encode_system_with_tools(&m->tok, sys_sb.buf, ids + n_ids, ids_cap - n_ids - 64);
        ids[n_ids++] = Q4_TOK_IM_END;
        n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 32);
        sys_end_n = n_ids;
    }
    oai_sb_free(&sys_sb);

    {
        const char *p = json_skip_ws(msgs_val) + 1;
        while (*p && n_ids < ids_cap - 64) {
            p = json_skip_ws(p);
            if (*p == ']' || !*p) break;
            if (*p == ',') { p++; continue; }
            if (*p == '{') {
                const char *rv = json_find_top_val(p, "role");
                oai_sb_t rsb; oai_sb_init(&rsb, 16);
                if (rv && *rv == '"') oai_json_decode_str(rv, &rsb);
                const char *role = rsb.buf ? rsb.buf : "";

                if (strcmp(role, "user") == 0 || strcmp(role, "assistant") == 0 || strcmp(role, "tool") == 0) {
                    oai_sb_t csb; oai_sb_init(&csb, 256);
                    oai_extract_content(json_find_top_val(p, "content"), &csb);

                    ids[n_ids++] = Q4_TOK_IM_START;
                    if (strcmp(role, "user") == 0) {
                        n_ids += q4_tok_encode(&m->tok, "user\n", ids + n_ids, ids_cap - n_ids - 32);
                        if (csb.len > 0) n_ids += q4_tok_encode(&m->tok, csb.buf, ids + n_ids, ids_cap - n_ids - 32);
                    } else if (strcmp(role, "tool") == 0) {
                        n_ids += q4_tok_encode(&m->tok, "tool\n", ids + n_ids, ids_cap - n_ids - 32);
                        if (csb.len > 0) n_ids += q4_tok_encode(&m->tok, csb.buf, ids + n_ids, ids_cap - n_ids - 32);
                        n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 32);
                    } else {
                        n_ids += q4_tok_encode(&m->tok, "assistant\n", ids + n_ids, ids_cap - n_ids - 32);
                        ids[n_ids++] = Q4_TOK_THINK_S;
                        const char *rcv = json_find_top_val(p, "reasoning_content");
                        if (rcv && *json_skip_ws(rcv) == '"') {
                            oai_sb_t rcsb; oai_sb_init(&rcsb, 128);
                            oai_json_decode_str(json_skip_ws(rcv), &rcsb);
                            if (rcsb.len > 0) n_ids += q4_tok_encode(&m->tok, rcsb.buf, ids + n_ids, ids_cap - n_ids - 32);
                            oai_sb_free(&rcsb);
                        }
                        ids[n_ids++] = Q4_TOK_THINK_E;
                        if (csb.len > 0) n_ids += q4_tok_encode(&m->tok, csb.buf, ids + n_ids, ids_cap - n_ids - 32);
                        const char *tcv = json_find_top_val(p, "tool_calls");
                        if (tcv && *json_skip_ws(tcv) == '[') {
                            const char *tp = json_skip_ws(tcv) + 1;
                            while (*tp && n_ids < ids_cap - 48) {
                                tp = json_skip_ws(tp);
                                if (*tp == ']' || !*tp) break;
                                if (*tp == ',') { tp++; continue; }
                                if (*tp == '{') {
                                    const char *fn = json_find_top_val(tp, "function");
                                    const char *obj = (fn && *json_skip_ws(fn) == '{') ? json_skip_ws(fn) : tp;
                                    oai_sb_t fnm, farg, tc_txt;
                                    oai_sb_init(&fnm, 64); oai_sb_init(&farg, 128); oai_sb_init(&tc_txt, 256);
                                    const char *nv = json_find_top_val(obj, "name");
                                    if (nv && *nv == '"') oai_json_decode_str(nv, &fnm);
                                    const char *av = json_find_top_val(obj, "arguments");
                                    if (av && *json_skip_ws(av) == '"') oai_json_decode_str(json_skip_ws(av), &farg);
                                    else if (av) {
                                        const char *ae = json_skip_value(json_skip_ws(av));
                                        oai_sb_append(&farg, json_skip_ws(av), (size_t)(ae - json_skip_ws(av)));
                                    }
                                    if (fnm.len > 0) {
                                        oai_sb_appends(&tc_txt, "\n{\"name\": ");
                                        oai_sb_append_json_str(&tc_txt, (const uint8_t *)fnm.buf, fnm.len);
                                        oai_sb_appends(&tc_txt, ", \"arguments\": ");
                                        oai_sb_appends(&tc_txt, (farg.len > 0) ? farg.buf : "{}");
                                        oai_sb_appends(&tc_txt, "}\n");
                                        ids[n_ids++] = Q4_TOK_TOOL_CALL_S;
                                        n_ids += q4_tok_encode(&m->tok, tc_txt.buf, ids + n_ids, ids_cap - n_ids - 32);
                                        ids[n_ids++] = Q4_TOK_TOOL_CALL_E;
                                    }
                                    oai_sb_free(&fnm); oai_sb_free(&farg); oai_sb_free(&tc_txt);
                                    tp = json_skip_value(tp);
                                } else {
                                    tp = json_skip_value(tp);
                                }
                            }
                        }
                    }
                    ids[n_ids++] = Q4_TOK_IM_END;
                    n_ids += q4_tok_encode(&m->tok, "\n", ids + n_ids, ids_cap - n_ids - 16);
                    oai_sb_free(&csb);
                }
                oai_sb_free(&rsb);
                p = json_skip_value(p);
            } else {
                p = json_skip_value(p);
            }
        }
    }

    if (n_ids < ids_cap - 16) {
        ids[n_ids++] = Q4_TOK_IM_START;
        n_ids += q4_tok_encode(&m->tok, "assistant\n", ids + n_ids, ids_cap - n_ids - 4);
        ids[n_ids++] = Q4_TOK_THINK_S;
        if (!think) ids[n_ids++] = Q4_TOK_THINK_E;
    }

    /* Automatic multi-turn KV prefix reuse: RAM first, then persistent .q4pc disk cache! */
    char pc_dir[512];
    q4_pc_get_dir(g_srv.state_dir[0] ? g_srv.state_dir : g_srv.dir, pc_dir, sizeof(pc_dir));
    int cached_tokens = 0;
    if (g_srv.oai_ids && g_srv.oai_n_ids > 0 && m->state.pos == g_srv.oai_n_ids &&
        g_srv.oai_n_ids < n_ids && n_ids + 64 < m->state.max_seq &&
        memcmp(ids, g_srv.oai_ids, (size_t)g_srv.oai_n_ids * sizeof(int32_t)) == 0) {
        cached_tokens = g_srv.oai_n_ids;
    } else {
        int disk_n = 0;
        double disk_ms = 0.0;
        uint64_t disk_bytes = 0;
        if (q4_pc_try_restore(pc_dir, m, (g_srv.mtp.enabled && !g_srv.mtp.sam_only) ? &g_srv.mtp : NULL, ids, n_ids, 0, &disk_n, &disk_ms, &disk_bytes) && disk_n > 0) {
            q4_gdn_mark_host_dirty(m);
            cached_tokens = disk_n;
            g_srv.active_state_id[0] = 0;
            HEXA_LOG("[KVCACHE] Restored %d/%d tok from disk in %.1f ms (%.1f MiB)",
                     disk_n, n_ids, disk_ms, (double)disk_bytes / (1024.0 * 1024.0));
        } else {
            q4_state_reset(&m->state, m->layers);
            q4_gdn_mark_host_dirty(m);
            q4_mtp_reset(&g_srv.mtp);
            g_srv.active_state_id[0] = 0;
            g_srv.oai_n_ids = 0;
            cached_tokens = 0;
        }
    }

    int prefill_n = n_ids - cached_tokens;
    const int32_t *prefill_ids = ids + cached_tokens;

    if (n_ids > g_srv.oai_cap) {
        int ncap = (g_srv.oai_cap > 0) ? g_srv.oai_cap * 2 : 4096;
        while (ncap < n_ids + 256) ncap *= 2;
        int32_t *ni = (int32_t *)realloc(g_srv.oai_ids, (size_t)ncap * sizeof(int32_t));
        if (ni) { g_srv.oai_ids = ni; g_srv.oai_cap = ncap; }
    }
    if (g_srv.oai_ids && g_srv.oai_cap >= n_ids) {
        memcpy(g_srv.oai_ids, ids, (size_t)n_ids * sizeof(int32_t));
        g_srv.oai_n_ids = n_ids;
    }

    uint64_t rng = srv_rng_init((uint64_t)(uintptr_t)&rng ^ (uint64_t)n_ids);
    char cmpl_id[64];
    long created_ts = (long)time(NULL);
    snprintf(cmpl_id, sizeof(cmpl_id), "chatcmpl-%lx-%04x",
             (unsigned long)created_ts, (unsigned)(srv_rng_f32(&rng) * 65535.0f));

    if (stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        if (send_all(cfd, sse_hdr, strlen(sse_hdr)) != 0 ||
            oai_sse_send_chunk(cfd, cmpl_id, created_ts, req_model, "{\"role\":\"assistant\"}", NULL, NULL) != 0) {
            free(ids);
            pthread_mutex_lock(&g_srv.mu);
            g_srv.busy = 0; g_srv.busy_kind = 0;
            pthread_mutex_unlock(&g_srv.mu);
            return;
        }
    }

    long t2_floor = g_srv.standalone_npu ? 950 : 750;
    while (m->experts.n_t2_chunks > 0 && get_mem_avail_mb() < t2_floor) {
        expert_cache_shrink_tier2(&m->experts, m->experts.n_t2_chunks - 1);
    }

    cpu_pool_set_active(&m->pool, 1);
    srv_q4_cdsp_power(m, 1);

    double tpf0 = now_s();
    int sys_split_saved = 0;
    int pc_min_toks = q4_pc_min_tokens();
    /* Reusable system+tools boundary checkpoint: prefill system turn first and persist to disk
     * so future chats / cold restarts sharing the same system prompt restore in ~30-50 ms! */
    if (q4_pc_enabled() && sys_end_n >= pc_min_toks && sys_end_n > cached_tokens && sys_end_n < n_ids &&
        !q4_pc_exists(pc_dir, m, ids, sys_end_n)) {
        int sys_rem = sys_end_n - cached_tokens;
        q4_prefill_chunked_vis_multi_ex(m, ids + cached_tokens, sys_rem, NULL, 0,
                                        g_srv.logits, NULL, 0,
                                        &g_srv.abort_gen, NULL, NULL);
        if (!atomic_load(&g_srv.abort_gen) && m->state.pos == sys_end_n) {
            double sms = 0.0; uint64_t sbytes = 0;
            (void)q4_gdn_sync_to_host(m);
            if (q4_pc_save(pc_dir, m, NULL, ids, sys_end_n, &sms, &sbytes) == 0) {
                HEXA_LOG("[KVCACHE] Saved system prefix %d tok to disk in %.1f ms (%.1f MiB)",
                         sys_end_n, sms, (double)sbytes / (1024.0 * 1024.0));
                sys_split_saved = 1;
            }
            prefill_ids = ids + sys_end_n;
            prefill_n   = n_ids - sys_end_n;
        }
    }

    int prefill_start_pos = m->state.pos;
    int use_mtp = (g_srv.mtp_wanted && g_srv.mtp.enabled);
    int mtp_contiguous = (use_mtp && !g_srv.mtp.sam_only && g_srv.mtp.pos == prefill_start_pos && prefill_n <= Q4_MTP_TAIL_SEED);
    int n_tail = (prefill_n < Q4_MTP_TAIL_SEED) ? prefill_n : Q4_MTP_TAIL_SEED;
    int tail_start = prefill_n - n_tail;

    int need_all_h = (use_mtp && !g_srv.mtp.sam_only);
    float *all_H = need_all_h ? (float *)malloc((size_t)n_tail * Q4_CD * sizeof(float)) : NULL;
    if (need_all_h && !all_H) use_mtp = 0;
    if (!atomic_load(&g_srv.abort_gen) && prefill_n > 0) {
        q4_prefill_chunked_vis_multi_ex(m, prefill_ids, prefill_n, NULL, 0,
                                        g_srv.logits, all_H, n_tail,
                                        &g_srv.abort_gen, NULL, NULL);
    }
    double prefill_ms = (now_s() - tpf0) * 1000.0;

    HEXA_LOG("[OPENAI] /v1/chat/completions prompt=%d cached=%d prefill=%d (%.1f ms) stream=%d tools=%d think=%d temp=%.2f",
             n_ids, cached_tokens, prefill_n, prefill_ms, stream, has_tools, think, temp);

    int32_t recent[64];
    int n_recent = 0;
    int in_think = think;
    int in_tool_call = 0;
    uint8_t utf_buf[64];
    size_t utf_len = 0;
    int generated = 0;
    int stop_gen = 0;
    int hit_length = 0;

    oai_sb_t content_sb, think_sb, tc_buf_sb;
    oai_sb_init(&content_sb, 512);
    oai_sb_init(&think_sb, 256);
    oai_sb_init(&tc_buf_sb, 256);
    oai_tool_call_t tcs[OAI_MAX_TOOL_CALLS];
    memset(tcs, 0, sizeof(tcs));
    int n_tcs = 0;

    double td0 = now_s();

    #define OAI_FLUSH_UTF_TO_FIELD(IS_THINK, IS_TC) do { \
        if (utf_len > 0) { \
            if (IS_TC) { \
                oai_sb_append(&tc_buf_sb, (const char *)utf_buf, utf_len); \
            } else if (IS_THINK) { \
                if (stream) { if (oai_sse_send_text(cfd, cmpl_id, created_ts, req_model, "reasoning_content", utf_buf, utf_len) != 0) stop_gen = 1; } \
                else oai_sb_append(&think_sb, (const char *)utf_buf, utf_len); \
            } else { \
                if (stream) { if (oai_sse_send_text(cfd, cmpl_id, created_ts, req_model, "content", utf_buf, utf_len) != 0) stop_gen = 1; } \
                else oai_sb_append(&content_sb, (const char *)utf_buf, utf_len); \
            } \
            utf_len = 0; \
        } \
    } while (0)

    #define OAI_COMMIT_TOOL_CALL() do { \
        if (tc_buf_sb.len > 0 && n_tcs < OAI_MAX_TOOL_CALLS) { \
            oai_sb_t fnm, farg; oai_sb_init(&fnm, 64); oai_sb_init(&farg, 128); \
            if (oai_parse_tool_call_json(tc_buf_sb.buf, &fnm, &farg)) { \
                char tid_s[32]; snprintf(tid_s, sizeof(tid_s), "call_q4_%d", n_tcs); \
                tcs[n_tcs].id = strdup(tid_s); \
                tcs[n_tcs].name = strdup(fnm.buf); \
                tcs[n_tcs].arguments = strdup(farg.buf); \
                if (stream) { if (oai_sse_send_tool_call(cfd, cmpl_id, created_ts, req_model, n_tcs, tid_s, fnm.buf, farg.buf) != 0) stop_gen = 1; } \
                n_tcs++; \
            } else { \
                if (stream) { if (oai_sse_send_text(cfd, cmpl_id, created_ts, req_model, "content", (const uint8_t *)tc_buf_sb.buf, tc_buf_sb.len) != 0) stop_gen = 1; } \
                else oai_sb_append(&content_sb, tc_buf_sb.buf, tc_buf_sb.len); \
            } \
            oai_sb_free(&fnm); oai_sb_free(&farg); \
        } \
        tc_buf_sb.len = 0; if (tc_buf_sb.buf) tc_buf_sb.buf[0] = 0; \
    } while (0)

    #define OAI_EMIT_TOKEN(TK) do { \
        int32_t _t = (TK); \
        if (_t == Q4_TOK_EOS || _t == Q4_TOK_IM_END) { stop_gen = 1; break; } \
        if (_t == Q4_TOK_THINK_E) { \
            OAI_FLUSH_UTF_TO_FIELD(1, 0); \
            in_think = 0; \
        } else if (_t == Q4_TOK_TOOL_CALL_S) { \
            OAI_FLUSH_UTF_TO_FIELD(in_think, 0); \
            in_tool_call = 1; \
            tc_buf_sb.len = 0; if (tc_buf_sb.buf) tc_buf_sb.buf[0] = 0; \
        } else if (_t == Q4_TOK_TOOL_CALL_E) { \
            OAI_FLUSH_UTF_TO_FIELD(0, 1); \
            OAI_COMMIT_TOOL_CALL(); \
            in_tool_call = 0; \
        } else if (_t != Q4_TOK_THINK_S) { \
            uint16_t _blen = 0; \
            const uint8_t *_bs = q4_tok_decode(&m->tok, _t, &_blen); \
            if (utf_len + _blen <= sizeof(utf_buf)) { \
                memcpy(utf_buf + utf_len, _bs, _blen); \
                utf_len += _blen; \
                size_t _ok = utf8_complete_prefix(utf_buf, utf_len); \
                if (_ok > 0) { \
                    if (in_tool_call) { \
                        oai_sb_append(&tc_buf_sb, (const char *)utf_buf, _ok); \
                    } else if (in_think) { \
                        if (stream) { if (oai_sse_send_text(cfd, cmpl_id, created_ts, req_model, "reasoning_content", utf_buf, _ok) != 0) stop_gen = 1; } \
                        else oai_sb_append(&think_sb, (const char *)utf_buf, _ok); \
                    } else { \
                        if (stream) { if (oai_sse_send_text(cfd, cmpl_id, created_ts, req_model, "content", utf_buf, _ok) != 0) stop_gen = 1; } \
                        else oai_sb_append(&content_sb, (const char *)utf_buf, _ok); \
                    } \
                    if (_ok < utf_len) memmove(utf_buf, utf_buf + _ok, utf_len - _ok); \
                    utf_len -= _ok; \
                } \
            } \
        } \
        if (n_recent < 64) recent[n_recent++] = _t; \
        else { memmove(recent, recent + 1, 63 * sizeof(int32_t)); recent[63] = _t; } \
        generated++; \
    } while (0)

    if (!atomic_load(&g_srv.abort_gen)) {
        int32_t tok;
        if (temp > 0.01f) {
            srv_dist_t p0;
            srv_build_dist_from_model(m, 0, g_srv.logits, temp, recent, n_recent, &p0);
            tok = (p0.n > 0) ? srv_dist_sample(&p0, &rng)
                             : srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
        } else {
            tok = srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
        }
        if (use_mtp && tok != Q4_TOK_EOS && tok != Q4_TOK_IM_END) {
            if (!mtp_contiguous) {
                q4_mtp_reset(&g_srv.mtp);
                g_srv.mtp.pos     = prefill_start_pos + tail_start;
                g_srv.mtp.kv_base = g_srv.mtp.pos;
                g_srv.mtp.kv_len  = 0;
            }
            mtp_seed_from_tail_vis_multi_ex(m, &g_srv.mtp, prefill_ids, prefill_n, tail_start,
                                            NULL, 0, all_H, tok, g_srv.logits, (temp > 0.01f) ? 1 : 0);
            if (g_srv.mtp.sam.enabled && (cached_tokens > 0 || sys_split_saved)) {
                /* Ensure SAM indexes the FULL prompt (including restored/split system prefix) */
                q4_sam_sync_prefix(&g_srv.mtp.sam, ids, n_ids);
                q4_sam_push(&g_srv.mtp.sam, tok);
                int32_t cd[Q4_MTP_MAX_SNAPS];
                int nc = q4_sam_draft(&g_srv.mtp.sam, cd, g_srv.mtp.snaps.n_snaps);
                if (nc >= 2 && (g_srv.mtp.sam_only || !g_srv.mtp.has_seed || cd[0] == g_srv.mtp.seed_tok)) {
                    for (int i = 0; i < nc; i++) g_srv.mtp.sam_drafts[i] = cd[i];
                    g_srv.mtp.sam_pending = nc;
                } else {
                    g_srv.mtp.sam_pending = 0;
                }
            }
        }
        free(all_H); all_H = NULL;
        free(ids);   ids   = NULL;

        OAI_EMIT_TOKEN(tok);

        if (use_mtp && !stop_gen && generated < max_tokens) {
            float eff_margin = 0.0f, eff_k2_m1 = 0.0f, eff_k2_m2 = 0.0f, eff_k3_m1 = 0.0f, eff_k3_m3 = 0.0f;
            mtp_eff_thresholds_ex(m, &g_srv.mtp, &eff_margin, &eff_k2_m1, &eff_k2_m2, &eff_k3_m1, &eff_k3_m3);
            const int use_rej = (temp > 0.01f);
            const int is_loop = (m->loop.loaded && m->loop.mode != Q4_LOOP_OFF);
            srv_dist_t seed_q;
            memset(&seed_q, 0, sizeof(seed_q));
            if (use_rej && !g_srv.mtp.sam_only) {
                int has_sq = 0;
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
                        has_sq = 1;
                    }
                }
                if (!has_sq) {
                    seed_q.ids[0] = g_srv.mtp.seed_tok;
                    seed_q.probs[0] = 1.0f;
                    seed_q.n = 1;
                }
            }

            while (!stop_gen && generated < max_tokens) {
                if (atomic_load(&g_srv.abort_gen) || m->state.pos + 6 >= m->state.max_seq) break;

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
                    generated + 1 < max_tokens) {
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
                        oai_record_prefix_id(tok, m->state.pos);
                        int32_t next_t;
                        if (use_rej) {
                            srv_dist_t p0;
                            srv_build_dist_from_model(m, 0, g_srv.logits, temp, recent, n_recent, &p0);
                            next_t = (p0.n > 0) ? srv_dist_sample(&p0, &rng)
                                                : srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
                        } else {
                            next_t = srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
                        }
                        OAI_EMIT_TOKEN(next_t);
                        tok = next_t;
                        int n_next_sam = 0;
                        if (g_srv.mtp.sam.enabled) {
                            q4_sam_push(&g_srv.mtp.sam, next_t);
                            if ((g_srv.mtp.sam_only || g_srv.mtp.sam.streak >= 1) && !stop_gen && generated < max_tokens && !atomic_load(&g_srv.abort_gen)) {
                                n_next_sam = q4_sam_draft(&g_srv.mtp.sam, g_srv.mtp.sam_drafts, g_srv.mtp.snaps.n_snaps);
                            }
                        }
                        if (n_next_sam > 0 || g_srv.mtp.sam_only) {
                            mtp_forward_tokens(m, &g_srv.mtp, &next_t, g_srv.verify_H, 1, NULL, NULL);
                            g_srv.mtp.sam_pending = n_next_sam;
                            g_srv.mtp.has_seed = 0;
                            g_srv.mtp.has_seed_x = 0;
                        } else {
                            float x_seed[Q4_D];
                            mtp_forward_tokens(m, &g_srv.mtp, &next_t, g_srv.verify_H, 1, x_seed, g_srv.mtp.seed_H);
                            g_srv.mtp.sam_pending = 0;
                            if (!stop_gen && generated < max_tokens && !atomic_load(&g_srv.abort_gen)) {
                                if (use_rej) {
                                    q4_top_ent_t dt0[Q4_LM_TOPK];
                                    mtp_draft_top48(m, &g_srv.mtp, x_seed, g_srv.logits, dt0);
                                    srv_build_dist_top48(dt0, temp, recent, n_recent, &seed_q);
                                    if (seed_q.n > 0) {
                                        g_srv.mtp.seed_tok    = srv_dist_sample(&seed_q, &rng);
                                        g_srv.mtp.seed_margin = dt0[0].val - dt0[1].val;
                                    } else {
                                        mtp_draft_argmax(m, &g_srv.mtp, x_seed, g_srv.logits, &g_srv.mtp.seed_tok, &g_srv.mtp.seed_margin);
                                        seed_q.ids[0] = g_srv.mtp.seed_tok; seed_q.probs[0] = 1.0f; seed_q.n = 1;
                                    }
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
                oai_record_prefix_id(tok, start_pos + 1);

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
                        if (qd > 0.0f && u * qd <= pd) is_acc = 1;
                        else fallback_tok = srv_dist_sample_residual(&p_dist, &draft_q[k], &rng);
                    } else {
                        int32_t target_k = srv_sample_token_m(m, k, g_srv.logits + (size_t)k * Q4_VOCAB, temp, recent, n_recent);
                        if (target_k == drafts[k]) is_acc = 1;
                        else fallback_tok = target_k;
                    }
                    if (is_acc) {
                        accepted++;
                        OAI_EMIT_TOKEN(drafts[k]);
                        if (stop_gen || generated >= max_tokens) {
                            q4_mtp_restore_snap(&m->state, m->layers, &m->pool, &g_srv.mtp.snaps, k, start_pos + k + 1);
                            g_srv.oai_n_ids = m->state.pos;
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
                            g_srv.mtp.total_drafts += (uint64_t)K;
                            g_srv.mtp.total_accepted += (uint64_t)accepted;
                            g_srv.mtp.rounds++;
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
                        oai_record_prefix_id(drafts[k], start_pos + k + 2);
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
                    g_srv.oai_n_ids = m->state.pos;
                }
                OAI_EMIT_TOKEN(bonus_tok);
                q4_loop_commit_batch_stats(&m->loop, accepted + 1);
                g_srv.mtp.total_drafts += (uint64_t)K;
                g_srv.mtp.total_accepted += (uint64_t)accepted;
                g_srv.mtp.rounds++;
                if (used_self) {
                    g_srv.mtp.self_rounds++;
                    g_srv.mtp.self_drafts   += (uint64_t)K;
                    g_srv.mtp.self_accepted += (uint64_t)accepted;
                } else if (!used_sam) {
                    mtp_update_ema(&g_srv.mtp, K, accepted);
                }

                int n_next_sam = 0;
                if (g_srv.mtp.sam.enabled) {
                    if (used_sam) q4_sam_feedback(&g_srv.mtp.sam, K, accepted);
                    if (accepted > 0) q4_sam_push_batch(&g_srv.mtp.sam, drafts, accepted);
                    q4_sam_push(&g_srv.mtp.sam, bonus_tok);
                    if ((g_srv.mtp.sam_only || g_srv.mtp.sam.streak >= 1) && !stop_gen && generated < max_tokens && !atomic_load(&g_srv.abort_gen)) {
                        n_next_sam = q4_sam_draft(&g_srv.mtp.sam, g_srv.mtp.sam_drafts, g_srv.mtp.snaps.n_snaps);
                    }
                }

                int keep_app = (accepted < g_srv.mtp.round_appended) ? accepted : g_srv.mtp.round_appended;
                int trim = g_srv.mtp.round_appended - keep_app;
                if (trim > 0) {
                    g_srv.mtp.pos -= trim;
                    int rel_end = g_srv.mtp.pos - g_srv.mtp.kv_base;
                    if (rel_end < 0) rel_end = 0;
                    if (g_srv.mtp.kv_len < Q4_MTP_RING_CAP) g_srv.mtp.kv_len = rel_end;
                }
                int32_t seed_toks[Q4_MTP_MAX_SNAPS + 1];
                float seed_H_in[(Q4_MTP_MAX_SNAPS + 1) * Q4_CD];
                int n_seed = 0;
                for (int k = keep_app; k < accepted; k++) {
                    seed_toks[n_seed] = drafts[k];
                    memcpy(seed_H_in + (size_t)n_seed * Q4_CD, g_srv.verify_H + (size_t)k * Q4_CD, Q4_CD * sizeof(float));
                    n_seed++;
                }
                seed_toks[n_seed] = bonus_tok;
                memcpy(seed_H_in + (size_t)n_seed * Q4_CD, g_srv.verify_H + (size_t)accepted * Q4_CD, Q4_CD * sizeof(float));
                n_seed++;

                tok = bonus_tok;
                if (n_next_sam > 0 || g_srv.mtp.sam_only) {
                    mtp_forward_tokens(m, &g_srv.mtp, seed_toks, seed_H_in, n_seed, NULL, NULL);
                    g_srv.mtp.round_appended = 0;
                    g_srv.mtp.sam_pending = n_next_sam;
                    g_srv.mtp.has_seed = 0;
                    g_srv.mtp.has_seed_x = 0;
                } else {
                    float x_seed[Q4_D];
                    mtp_forward_tokens(m, &g_srv.mtp, seed_toks, seed_H_in, n_seed, x_seed, g_srv.mtp.seed_H);
                    g_srv.mtp.round_appended = 0;
                    g_srv.mtp.sam_pending = 0;
                    if (!stop_gen && generated < max_tokens && !atomic_load(&g_srv.abort_gen)) {
                        if (use_rej) {
                            q4_top_ent_t dt0[Q4_LM_TOPK];
                            mtp_draft_top48(m, &g_srv.mtp, x_seed, g_srv.logits, dt0);
                            srv_build_dist_top48(dt0, temp, recent, n_recent, &seed_q);
                            if (seed_q.n > 0) {
                                g_srv.mtp.seed_tok    = srv_dist_sample(&seed_q, &rng);
                                g_srv.mtp.seed_margin = dt0[0].val - dt0[1].val;
                            } else {
                                mtp_draft_argmax(m, &g_srv.mtp, x_seed, g_srv.logits, &g_srv.mtp.seed_tok, &g_srv.mtp.seed_margin);
                                seed_q.ids[0] = g_srv.mtp.seed_tok; seed_q.probs[0] = 1.0f; seed_q.n = 1;
                            }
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
            }
        } else {
            while (!stop_gen && generated < max_tokens) {
                if (atomic_load(&g_srv.abort_gen) || m->state.pos + 2 >= m->state.max_seq) break;
                q4_forward_token(m, tok, g_srv.logits, 0);
                oai_record_prefix_id(tok, m->state.pos);
                if (temp > 0.01f) {
                    srv_dist_t p0;
                    srv_build_dist_from_model(m, 0, g_srv.logits, temp, recent, n_recent, &p0);
                    tok = (p0.n > 0) ? srv_dist_sample(&p0, &rng)
                                     : srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
                } else {
                    tok = srv_sample_token_m(m, 0, g_srv.logits, temp, recent, n_recent);
                }
                OAI_EMIT_TOKEN(tok);
            }
        }

        if (!stop_gen && generated >= max_tokens) hit_length = 1;
        OAI_FLUSH_UTF_TO_FIELD(in_think, in_tool_call);
        if (in_tool_call) OAI_COMMIT_TOOL_CALL();
    } else {
        free(all_H); free(ids);
    }

    #undef OAI_EMIT_TOKEN
    #undef OAI_COMMIT_TOOL_CALL
    #undef OAI_FLUSH_UTF_TO_FIELD

    double decode_s = now_s() - td0;
    double tok_s = (decode_s > 1e-6 && generated > 0) ? (double)generated / decode_s : 0.0;
    const char *finish_reason = (n_tcs > 0) ? "tool_calls" : (hit_length ? "length" : "stop");

    char usage_js[192];
    snprintf(usage_js, sizeof(usage_js),
        "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,"
        "\"prompt_tokens_details\":{\"cached_tokens\":%d}}",
        n_ids, generated, n_ids + generated, cached_tokens);

    if (stream) {
        oai_sse_send_chunk(cfd, cmpl_id, created_ts, req_model, "{}", finish_reason, usage_js);
        send_all(cfd, "data: [DONE]\n\n", 14);
    } else {
        oai_sb_t resp;
        oai_sb_init(&resp, content_sb.len + think_sb.len + 1024);
        char head[256];
        int hl = snprintf(head, sizeof(head),
            "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":",
            cmpl_id, created_ts);
        oai_sb_append(&resp, head, (size_t)hl);
        oai_sb_append_json_str(&resp, (const uint8_t *)req_model, strlen(req_model));
        oai_sb_appends(&resp, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
        if (content_sb.len > 0 || n_tcs == 0) {
            oai_sb_append_json_str(&resp, (const uint8_t *)(content_sb.buf ? content_sb.buf : ""), content_sb.len);
        } else {
            oai_sb_appends(&resp, "null");
        }
        if (think_sb.len > 0) {
            oai_sb_appends(&resp, ",\"reasoning_content\":");
            oai_sb_append_json_str(&resp, (const uint8_t *)think_sb.buf, think_sb.len);
        }
        if (n_tcs > 0) {
            oai_sb_appends(&resp, ",\"tool_calls\":[");
            for (int i = 0; i < n_tcs; i++) {
                if (i > 0) oai_sb_appends(&resp, ",");
                oai_sb_appends(&resp, "{\"id\":");
                oai_sb_append_json_str(&resp, (const uint8_t *)tcs[i].id, strlen(tcs[i].id));
                oai_sb_appends(&resp, ",\"type\":\"function\",\"function\":{\"name\":");
                oai_sb_append_json_str(&resp, (const uint8_t *)tcs[i].name, strlen(tcs[i].name));
                oai_sb_appends(&resp, ",\"arguments\":");
                oai_sb_append_json_str(&resp, (const uint8_t *)tcs[i].arguments, strlen(tcs[i].arguments));
                oai_sb_appends(&resp, "}}");
            }
            oai_sb_appends(&resp, "]");
        }
        oai_sb_appends(&resp, "},\"finish_reason\":");
        oai_sb_append_json_str(&resp, (const uint8_t *)finish_reason, strlen(finish_reason));
        oai_sb_appends(&resp, "}],\"usage\":");
        oai_sb_appends(&resp, usage_js);
        char tjs[128];
        snprintf(tjs, sizeof(tjs), ",\"timings\":{\"tok_s\":%.2f,\"prefill_ms\":%.1f,\"decode_ms\":%.1f}}",
                 tok_s, prefill_ms, decode_s * 1000.0);
        oai_sb_appends(&resp, tjs);
        if (resp.buf) send_json_resp(cfd, 200, resp.buf);
        oai_sb_free(&resp);
    }

    for (int i = 0; i < n_tcs; i++) {
        free(tcs[i].id); free(tcs[i].name); free(tcs[i].arguments);
    }
    oai_sb_free(&content_sb);
    oai_sb_free(&think_sb);
    oai_sb_free(&tc_buf_sb);

    /* Persist full conversation checkpoint after response is already sent (0 ms user latency!) */
    if (q4_pc_enabled() && !atomic_load(&g_srv.abort_gen) &&
        m->state.pos >= pc_min_toks && m->state.pos >= cached_tokens + pc_min_toks &&
        g_srv.oai_ids && g_srv.oai_n_ids == m->state.pos) {
        double sms = 0.0; uint64_t sbytes = 0;
        (void)q4_gdn_sync_to_host(m);
        if (q4_pc_save(pc_dir, m, (g_srv.mtp.enabled && !g_srv.mtp.sam_only) ? &g_srv.mtp : NULL, g_srv.oai_ids, m->state.pos, &sms, &sbytes) == 0) {
            HEXA_LOG("[KVCACHE] Saved turn checkpoint %d tok to disk in %.1f ms (%.1f MiB)",
                     m->state.pos, sms, (double)sbytes / (1024.0 * 1024.0));
        }
    }
    cpu_pool_set_active(&m->pool, 0);
    srv_q4_cdsp_power(m, 0);

    pthread_mutex_lock(&g_srv.mu);
    g_srv.last_tok_s = tok_s;
    g_srv.last_active_s = now_s();
    g_srv.busy = 0;
    g_srv.busy_kind = 0;
    pthread_mutex_unlock(&g_srv.mu);
}

#endif /* QWEN4_OPENAI_H */
