/*
 * inkling2_engine.c — Zero-dependency C11 + ARM64 i8mm/NEON + Hexagon v79 NPU
 * inference engine for Inkling2Loop (Zero-Cool-Mini: 24L x 3-pass Loop, 128E MoE,
 * SWA-1024 + Global Attention, AttnRes, Short/Dynamic Causal Conv, Relative Bias + Sink).
 *
 * Reuses the existing Hexagon v79 Unsigned PD DSP skeleton (`libqwen4_skel.so`)
 * via Q4_OP_Q4_TILE32_DMA (59.7 GB/s User DMA) for all 24 dense attention layers
 * and the 201K-vocab lm_head (all dimensions are exact multiples of 64/256 & 32!).
 *
 * MIT License.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_FEATURE_MATMUL_INT8)
#define IK_HAS_ARM_DOT 1
#endif
#endif

#if defined(__ANDROID__) || defined(Q4_LINUX_NPU)
#define IK_HAS_NPU 1
#include <dlfcn.h>
#include "q4_npu_cmd.h"
#include "q4_tile32.h"
#endif

/* ---------------- Model Constants (Zero-Cool-Mini / Inkling2Loop) ---------------- */
#define IK_H            2304
#define IK_INTER        1152
#define IK_LAYERS       24
#define IK_CORE_START   6
#define IK_CORE_END     18
#define IK_LOOP_PASSES  3
#define IK_VISITS       48   /* 6 prelude + 3*12 core + 6 postlude */
#define IK_LOOP_RANK    64
#define IK_ATTN_BLOCK   6
#define IK_HQ           24
#define IK_HKV          8
#define IK_HD           128
#define IK_DQ           (IK_HQ * IK_HD)   /* 3072 */
#define IK_DKV          (IK_HKV * IK_HD)  /* 1024 */
#define IK_DREL         16
#define IK_DR           (IK_HQ * IK_DREL) /* 384 */
#define IK_REL_EXTENT   1024
#define IK_SWA_WIN      1024
#define IK_CONV_K       4
#define IK_N_EXPERTS    128
#define IK_TOP_K        8
#define IK_VOCAB        201024
#define IK_UNPAD_VOCAB  200058
#define IK_GS           64

#define IK_EXP_PROJ_W   1327104u /* 1152 * 2304 / 2 */
#define IK_EXP_PROJ_S   82944u   /* 1152 * 36 * 2 */
#define IK_EXP_PROJ_B   82944u
#define IK_EXP_ONE      1492992u
#define IK_EXP_STRIDE   4481024u /* exact 1094 * 4096 for O_DIRECT */

#define IK_QK_CLIP      22.627416997969522f
#define IK_REL_CLIP     8.0f
#define IK_GCAP         4.0f
#define IK_UCAP         25.0f
#define IK_LOGIT_CAP    30.0f
#define IK_ROUTE_SCALE  8.0f
#define IK_LOG_FLOOR    8192.0f
#define IK_LOG_ALPHA    0.1f
#define IK_RMS_EPS      1e-6f

/* Special token IDs (Inkling2) */
#define IK_TOK_EOS      200006
#define IK_TOK_EOT      199999
#define IK_TOK_USER     200000
#define IK_TOK_MODEL    200001
#define IK_TOK_SYSTEM   200002
#define IK_TOK_TEXT     200004
#define IK_TOK_THINK    200008
#define IK_TOK_END_MSG  200010
#define IK_TOK_BOS      200028

static double ik_now_s(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

static inline float ik_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16;
    return v.f;
}

static inline uint16_t ik_f32_to_bf16(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    v.u += 0x7fffu + ((v.u >> 16) & 1u);
    return (uint16_t)(v.u >> 16);
}

static inline int ik_is_sliding(int l) {
    return (l != 5 && l != 11 && l != 17 && l != 23);
}

static inline void ik_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

/* ---------------- Persistent Spin-Barrier Thread Pool ---------------- */
#define IK_MAX_THREADS 8
typedef void (*ik_fn_t)(int tid, int nt, void *ctx);

typedef struct {
    int nt;
    pthread_t th[IK_MAX_THREADS];
    int tids[IK_MAX_THREADS];
    ik_fn_t fn;
    void *ctx;
    atomic_uint gen;
    atomic_uint done;
    atomic_int stop;
} ik_pool_t;

typedef struct { ik_pool_t *p; int tid; } ik_parg_t;
static ik_parg_t g_ik_pargs[IK_MAX_THREADS];

static void *ik_pool_worker(void *v) {
    ik_parg_t *a = (ik_parg_t *)v;
    ik_pool_t *p = a->p;
    int tid = a->tid;
    uint32_t last = 0;
    for (;;) {
        uint32_t g, spins = 0;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == last) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
            if (++spins < 200000u) ik_cpu_relax();
            else { usleep(50); spins = 0; }
        }
        last = g;
        p->fn(tid, p->nt, p->ctx);
        atomic_fetch_add_explicit(&p->done, 1u, memory_order_release);
    }
}

static void ik_pool_init(ik_pool_t *p, int nt) {
    memset(p, 0, sizeof(*p));
    if (nt < 1) nt = 1;
    if (nt > IK_MAX_THREADS) nt = IK_MAX_THREADS;
    p->nt = nt;
    for (int t = 1; t < nt; t++) {
        g_ik_pargs[t].p = p; g_ik_pargs[t].tid = t;
        pthread_create(&p->th[t], NULL, ik_pool_worker, &g_ik_pargs[t]);
    }
}

static void ik_pool_run(ik_pool_t *p, ik_fn_t fn, void *ctx) {
    if (p->nt <= 1) { fn(0, 1, ctx); return; }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->done, 0u, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1u, memory_order_release);
    fn(0, p->nt, ctx);
    uint32_t want = (uint32_t)(p->nt - 1);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < want) ik_cpu_relax();
}

static void ik_pool_destroy(ik_pool_t *p) {
    atomic_store_explicit(&p->stop, 1, memory_order_release);
    for (int t = 1; t < p->nt; t++) pthread_join(p->th[t], NULL);
}

/* ---------------- Q4TOK001 BPE Tokenizer ---------------- */
typedef struct {
    int32_t  max_id;
    uint8_t *blob;
    uint32_t *off;
    uint16_t *len;
    uint32_t ht_mask;
    int32_t *ht_ids;
} ik_tok_t;

static inline uint64_t ik_tok_hash(const uint8_t *s, int n) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ULL; }
    return h;
}

static int ik_tok_load(ik_tok_t *t, const char *path) {
    memset(t, 0, sizeof(*t));
    FILE *f = fopen(path, "rb");
    if (!f) { perror("open tok"); return -1; }
    char magic[8];
    uint32_t hdr[2];
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "Q4TOK001", 8) != 0 ||
        fread(hdr, 4, 2, f) != 2) { fclose(f); return -2; }
    t->max_id = (int32_t)hdr[0];
    uint32_t n_toks = hdr[1];
    t->off = (uint32_t *)calloc((size_t)t->max_id, sizeof(uint32_t));
    t->len = (uint16_t *)calloc((size_t)t->max_id, sizeof(uint16_t));
    size_t cap = 4u * 1024u * 1024u, pos = 0;
    t->blob = (uint8_t *)malloc(cap);
    for (uint32_t i = 0; i < n_toks; i++) {
        uint32_t id = 0; uint16_t l = 0;
        if (fread(&id, 4, 1, f) != 1 || fread(&l, 2, 1, f) != 1) break;
        if (pos + l + 1 > cap) { cap *= 2; t->blob = (uint8_t *)realloc(t->blob, cap); }
        if (l > 0 && fread(t->blob + pos, 1, l, f) != l) break;
        t->blob[pos + l] = 0;
        if ((int32_t)id < t->max_id) { t->off[id] = (uint32_t)pos; t->len[id] = l; }
        pos += l + 1;
    }
    fclose(f);
    uint32_t hsz = 1u << 19; /* 512K slots for 200K vocab */
    t->ht_mask = hsz - 1u;
    t->ht_ids = (int32_t *)malloc(hsz * sizeof(int32_t));
    for (uint32_t i = 0; i < hsz; i++) t->ht_ids[i] = -1;
    for (int32_t id = 0; id < t->max_id; id++) {
        if (t->len[id] == 0) continue;
        uint32_t slot = (uint32_t)ik_tok_hash(t->blob + t->off[id], t->len[id]) & t->ht_mask;
        while (t->ht_ids[slot] >= 0) slot = (slot + 1u) & t->ht_mask;
        t->ht_ids[slot] = id;
    }
    return 0;
}

static int32_t ik_tok_lookup(const ik_tok_t *t, const uint8_t *s, int n) {
    uint32_t slot = (uint32_t)ik_tok_hash(s, n) & t->ht_mask;
    while (t->ht_ids[slot] >= 0) {
        int32_t id = t->ht_ids[slot];
        if ((int)t->len[id] == n && memcmp(t->blob + t->off[id], s, (size_t)n) == 0) return id;
        slot = (slot + 1u) & t->ht_mask;
    }
    return -1;
}

/* Exact BPE merge encoding matching tiktoken rank order */
static int ik_tok_encode_piece(const ik_tok_t *t, const uint8_t *s, int n, int32_t *out, int cap) {
    if (n <= 0) return 0;
    int32_t exact = ik_tok_lookup(t, s, n);
    if (exact >= 0 && exact < 199998) { if (cap > 0) out[0] = exact; return 1; }
    int *parts = (int *)malloc((size_t)(n + 1) * sizeof(int));
    for (int i = 0; i <= n; i++) parts[i] = i;
    int np = n;
    while (np > 1) {
        int32_t best_r = 0x7fffffff;
        int best_i = -1;
        for (int i = 0; i < np - 1; i++) {
            int32_t r = ik_tok_lookup(t, s + parts[i], parts[i + 2] - parts[i]);
            if (r >= 0 && r < 199998 && r < best_r) { best_r = r; best_i = i; }
        }
        if (best_i < 0) break;
        memmove(parts + best_i + 1, parts + best_i + 2, (size_t)(np - best_i - 1) * sizeof(int));
        np--;
    }
    int cnt = 0;
    for (int i = 0; i < np && cnt < cap; i++) {
        int32_t id = ik_tok_lookup(t, s + parts[i], parts[i + 1] - parts[i]);
        if (id >= 0) out[cnt++] = id;
    }
    free(parts);
    return cnt;
}

static int ik_tok_encode(const ik_tok_t *t, const char *text, int32_t *out, int cap) {
    /* Simple word/punct splitter approximating o200k pre-tokenization */
    const uint8_t *p = (const uint8_t *)text;
    int len = (int)strlen(text);
    int pos = 0, cnt = 0;
    while (pos < len && cnt < cap) {
        int start = pos;
        if (p[pos] == '\n' || p[pos] == '\r') {
            pos++;
        } else {
            if (p[pos] == ' ' && pos + 1 < len && p[pos + 1] != ' ' && p[pos + 1] != '\n') pos++;
            int is_alnum = ((p[pos] >= 'A' && p[pos] <= 'Z') || (p[pos] >= 'a' && p[pos] <= 'z') || p[pos] >= 0x80);
            int is_digit = (p[pos] >= '0' && p[pos] <= '9');
            if (is_alnum) {
                while (pos < len && ((p[pos] >= 'A' && p[pos] <= 'Z') || (p[pos] >= 'a' && p[pos] <= 'z') || p[pos] >= 0x80)) pos++;
            } else if (is_digit) {
                int d = 0;
                while (pos < len && p[pos] >= '0' && p[pos] <= '9' && d < 3) { pos++; d++; }
            } else {
                pos++;
            }
        }
        cnt += ik_tok_encode_piece(t, p + start, pos - start, out + cnt, cap - cnt);
    }
    return cnt;
}

/* ---------------- Hexagon v79 NPU Runtime (Reusing libqwen4_skel.so!) ---------------- */
#ifdef IK_HAS_NPU
#define IK_CDSP_DOMAIN 3
#define IK_DSPRPC_UNSIGNED 2
#define IK_SCALARS(m,i,o) ((((uint32_t)(m))<<24)|(((uint32_t)(i))<<16)|(((uint32_t)(o))<<8))
typedef uint64_t ik_handle64;
typedef union { struct { void *pv; size_t nLen; } buf; uint32_t h; } ik_rarg;
struct ik_umod { int domain; int enable; };

typedef struct {
    uint8_t *host;
    size_t   size;
    int      fd;
    uint32_t dsp_va;
} ik_chunk_t;

typedef struct {
    int enabled;
    void *lib;
    ik_handle64 handle;
    void *dq;
    int (*h_invoke)(ik_handle64, uint32_t, ik_rarg *);
    int (*h_close)(ik_handle64);
    void (*rpcmem_deinit)(void);
    void *(*rpcmem_alloc)(int, uint32_t, int);
    void (*rpcmem_free)(void *);
    int (*rpcmem_to_fd)(void *);
    int (*fastrpc_mmap)(int, int, void *, uint64_t, size_t, uint32_t);
    int (*fastrpc_munmap)(int, int, void *, size_t);
    int (*dq_create)(int, uint32_t, uint32_t, uint32_t, void *, void *, void *, void **);
    int (*dq_export)(void *, uint64_t *);
    int (*dq_close)(void *);
    int (*dq_write)(void *, uint32_t, uint32_t, struct q4_dq_buffer *, uint32_t, const uint8_t *, uint32_t);
    int (*dq_read)(void *, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *, uint32_t);
    uint32_t *ctrl_in, *ctrl_out;
    uint8_t  *io_buf;
    int       io_fd;
    uint32_t  io_va;
    uint32_t  seq;
    ik_chunk_t chunks[16];
    int        n_chunks;
} ik_npu_t;

static int ik_npu_dq_call(ik_npu_t *n, q4_npu_cmd_t *cmd, struct q4_dq_buffer *txb, uint32_t n_txb, q4_npu_resp_t *out) {
    cmd->hdr.seq = ++n->seq;
    uint32_t wf = Q4_DQ_PKT_MESSAGE | (n_txb ? Q4_DQ_PKT_BUFFERS : 0u);
    if (n->dq_write(n->dq, wf, n_txb, txb, sizeof(*cmd), (const uint8_t *)cmd, Q4_DQ_TIMEOUT_NONE) != 0) return -1;
    uint32_t rf = 0, nb = 0, ml = 0;
    struct q4_dq_buffer rxb[4];
    q4_npu_resp_t resp; memset(&resp, 0, sizeof(resp));
    if (n->dq_read(n->dq, &rf, 4, &nb, rxb, sizeof(resp), &ml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE) != 0) return -2;
    if (out) *out = resp;
    return resp.status;
}

static int ik_npu_map_chunk(ik_npu_t *n, size_t bytes, ik_chunk_t *out) {
    if (n->n_chunks >= 16) return -1;
    size_t sz = (bytes + 4095u) & ~4095u;
    void *p = n->rpcmem_alloc(25, 1, (int)sz);
    if (!p) return -2;
    int fd = n->rpcmem_to_fd(p);
    if (n->fastrpc_mmap(IK_CDSP_DOMAIN, fd, p, 0, sz, 3) != 0) { n->rpcmem_free(p); return -3; }
    n->ctrl_in[0] = (uint32_t)fd;
    n->ctrl_in[1] = (uint32_t)sz;
    ik_rarg pa[2] = { {.buf={n->ctrl_in, 16}}, {.buf={n->ctrl_out, 16}} };
    if (n->h_invoke(n->handle, IK_SCALARS(3, 1, 1), pa) != 0 || n->ctrl_out[0] != 0 || n->ctrl_out[1] == 0) {
        n->fastrpc_munmap(IK_CDSP_DOMAIN, fd, p, sz);
        n->rpcmem_free(p);
        return -4;
    }
    ik_chunk_t c = { (uint8_t *)p, sz, fd, n->ctrl_out[1] };
    n->chunks[n->n_chunks++] = c;
    *out = c;
    return 0;
}

static void ik_npu_flush_chunk(ik_npu_t *n, const ik_chunk_t *c) {
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hdr.op = Q4_OP_NOP;
    struct q4_dq_buffer b = { (uint32_t)c->fd, (uint32_t)c->size, 0,
                              Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    ik_npu_dq_call(n, &cmd, &b, 1, NULL);
}

static int ik_npu_init(ik_npu_t *n, const char *skel_dir) {
    memset(n, 0, sizeof(*n));
    if (skel_dir && skel_dir[0]) {
        char eb[1024];
        snprintf(eb, sizeof(eb), "%s;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp", skel_dir);
        setenv("ADSP_LIBRARY_PATH", eb, 1);
        setenv("DSP_LIBRARY_PATH", eb, 1);
    }
    n->lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!n->lib) n->lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!n->lib) return -1;
    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(n->lib, "remote_session_control");
    int (*h_open)(const char *, ik_handle64 *) = dlsym(n->lib, "remote_handle64_open");
    n->h_invoke = dlsym(n->lib, "remote_handle64_invoke");
    n->h_close = dlsym(n->lib, "remote_handle64_close");
    void (*rpcmem_init)(void) = dlsym(n->lib, "rpcmem_init");
    n->rpcmem_deinit = dlsym(n->lib, "rpcmem_deinit");
    n->rpcmem_alloc = dlsym(n->lib, "rpcmem_alloc");
    n->rpcmem_free = dlsym(n->lib, "rpcmem_free");
    n->rpcmem_to_fd = dlsym(n->lib, "rpcmem_to_fd");
    n->fastrpc_mmap = dlsym(n->lib, "fastrpc_mmap");
    n->fastrpc_munmap = dlsym(n->lib, "fastrpc_munmap");
    n->dq_create = dlsym(n->lib, "dspqueue_create");
    n->dq_export = dlsym(n->lib, "dspqueue_export");
    n->dq_close = dlsym(n->lib, "dspqueue_close");
    n->dq_write = dlsym(n->lib, "dspqueue_write");
    n->dq_read = dlsym(n->lib, "dspqueue_read");
    struct ik_umod umod = { IK_CDSP_DOMAIN, 1 };
    if (sess_ctrl(IK_DSPRPC_UNSIGNED, &umod, sizeof(umod)) != 0) return -2;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &n->handle) != 0) return -3;
    rpcmem_init();
    n->ctrl_in  = (uint32_t *)n->rpcmem_alloc(25, 1, 64);
    n->ctrl_out = (uint32_t *)n->rpcmem_alloc(25, 1, 64);
    n->io_buf   = (uint8_t  *)n->rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    if (!n->ctrl_in || !n->ctrl_out || !n->io_buf) return -4;
    n->io_fd = n->rpcmem_to_fd(n->io_buf);
    if (n->fastrpc_mmap(IK_CDSP_DOMAIN, n->io_fd, n->io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) return -5;
    uint64_t qid = 0;
    if (n->dq_create(IK_CDSP_DOMAIN, 0, 16384, 16384, NULL, NULL, NULL, &n->dq) != 0) return -6;
    if (n->dq_export(n->dq, &qid) != 0) return -7;
    n->ctrl_in[0] = (uint32_t)(qid & 0xffffffffu);
    n->ctrl_in[1] = (uint32_t)(qid >> 32);
    n->ctrl_in[2] = (uint32_t)n->io_fd;
    n->ctrl_in[3] = Q4_NPU_IO_TOTAL;
    n->ctrl_in[4] = 0; /* Tile32 DMA decode mode */
    ik_rarg pa[2] = { {.buf={n->ctrl_in, 32}}, {.buf={n->ctrl_out, 32}} };
    if (n->h_invoke(n->handle, IK_SCALARS(2, 1, 1), pa) != 0 || n->ctrl_out[3] != 0 || n->ctrl_out[4] == 0) return -8;
    n->io_va = n->ctrl_out[4];
    n->enabled = 1;
    fprintf(stderr, "[IK-NPU] Hexagon v79 DSP ready: threads=%u vtcm=%.1fMB io_va=0x%08x (skel=%s)\n",
            n->ctrl_out[0], n->ctrl_out[1] / (1024.0 * 1024.0), n->io_va, skel_dir ? skel_dir : "");
    return 0;
}

static void ik_npu_shutdown(ik_npu_t *n) {
    if (!n->enabled) return;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hdr.op = Q4_OP_STOP;
    ik_npu_dq_call(n, &cmd, NULL, 0, NULL);
    n->h_invoke(n->handle, IK_SCALARS(4, 0, 0), NULL);
    if (n->dq) n->dq_close(n->dq);
    for (int i = 0; i < n->n_chunks; i++) {
        n->fastrpc_munmap(IK_CDSP_DOMAIN, n->chunks[i].fd, n->chunks[i].host, n->chunks[i].size);
        n->rpcmem_free(n->chunks[i].host);
    }
    n->fastrpc_munmap(IK_CDSP_DOMAIN, n->io_fd, n->io_buf, Q4_NPU_IO_TOTAL);
    n->rpcmem_free(n->io_buf); n->rpcmem_free(n->ctrl_in); n->rpcmem_free(n->ctrl_out);
    n->rpcmem_deinit();
    n->h_close(n->handle);
    dlclose(n->lib);
    n->enabled = 0;
}
#endif

/* ---------------- Q4DENSE1 Container & Matrices ---------------- */
typedef struct {
    char     name[96];
    uint64_t offset;
    uint64_t size;
    uint8_t *ptr;
} ik_ent_t;

typedef struct {
    const uint32_t *w;
    const uint16_t *s;
    const uint16_t *b;
    int M, K;
    uint32_t tile32_va; /* non-zero if mapped in Hexagon v79 Tile32 layout */
} ik_q4_t;

typedef struct {
    int fd;
    size_t file_size;
    uint8_t *base;
    ik_ent_t *ents;
    int n_ents;
} ik_dense_t;

static int ik_dense_open(ik_dense_t *d, const char *path) {
    memset(d, 0, sizeof(*d));
    d->fd = open(path, O_RDONLY);
    if (d->fd < 0) { perror("open dense"); return -1; }
    struct stat st;
    if (fstat(d->fd, &st) != 0) return -2;
    d->file_size = (size_t)st.st_size;
    d->base = (uint8_t *)mmap(NULL, d->file_size, PROT_READ, MAP_PRIVATE, d->fd, 0);
    if (d->base == MAP_FAILED) { perror("mmap dense"); return -3; }
    if (memcmp(d->base, "Q4DENSE1", 8) != 0) return -4;
    uint64_t hlen = 0;
    memcpy(&hlen, d->base + 8, 8);
    char *js = (char *)malloc((size_t)hlen + 1);
    memcpy(js, d->base + 16, (size_t)hlen);
    js[hlen] = 0;
    int cap = 1200;
    d->ents = (ik_ent_t *)calloc((size_t)cap, sizeof(ik_ent_t));
    const char *p = js, *end = js + hlen;
    while (p < end) {
        const char *nk = strstr(p, "\"name\":\"");
        if (!nk || nk >= end) break;
        nk += 8;
        const char *nq = strchr(nk, '"');
        if (!nq) break;
        const char *ok = strstr(nq, "\"offset\":");
        const char *sk = strstr(nq, "\"size\":");
        if (!ok || !sk) break;
        if (d->n_ents >= cap) { cap *= 2; d->ents = (ik_ent_t *)realloc(d->ents, (size_t)cap * sizeof(ik_ent_t)); }
        ik_ent_t *e = &d->ents[d->n_ents++];
        size_t nl = (size_t)(nq - nk); if (nl >= sizeof(e->name)) nl = sizeof(e->name) - 1;
        memcpy(e->name, nk, nl); e->name[nl] = 0;
        e->offset = strtoull(ok + 9, NULL, 10);
        e->size   = strtoull(sk + 7, NULL, 10);
        e->ptr    = d->base + e->offset;
        p = sk + 7;
    }
    free(js);
    return 0;
}

static const void *ik_find(const ik_dense_t *d, const char *name) {
    for (int i = 0; i < d->n_ents; i++) {
        if (strcmp(d->ents[i].name, name) == 0) return d->ents[i].ptr;
    }
    fprintf(stderr, "FATAL: missing dense tensor '%s'\n", name);
    exit(1);
}

static ik_q4_t ik_get_q4(const ik_dense_t *d, const char *prefix, int M, int K) {
    char nm[128];
    ik_q4_t q; memset(&q, 0, sizeof(q));
    snprintf(nm, sizeof(nm), "%s.weight", prefix); q.w = (const uint32_t *)ik_find(d, nm);
    snprintf(nm, sizeof(nm), "%s.scales", prefix); q.s = (const uint16_t *)ik_find(d, nm);
    snprintf(nm, sizeof(nm), "%s.biases", prefix); q.b = (const uint16_t *)ik_find(d, nm);
    q.M = M; q.K = K;
    return q;
}

/* ---------------- Quantized X + Fast ARM64 i8mm/SDOT Q4_g64 GEMV ---------------- */
typedef struct {
    int8_t q[4096] __attribute__((aligned(64)));
    float  sc[64];
    float  sx[64];
} ik_xq_t;

static void ik_quant_x(const float *x, int K, ik_xq_t *xq) {
    int ng = K / IK_GS;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * IK_GS;
        float mx = 0.0f, sx = 0.0f;
        for (int i = 0; i < IK_GS; i++) {
            float v = xg[i];
            float av = fabsf(v);
            if (av > mx) mx = av;
            sx += v;
        }
        float sc = mx / 127.0f;
        float inv = (sc > 0.0f) ? (127.0f / mx) : 0.0f;
        xq->sc[g] = sc;
        xq->sx[g] = sx;
        int8_t *qg = xq->q + g * IK_GS;
        for (int i = 0; i < IK_GS; i++) {
            int qv = (int)lrintf(xg[i] * inv);
            if (qv > 127) qv = 127;
            if (qv < -127) qv = -127;
            qg[i] = (int8_t)qv;
        }
    }
}

static inline int32x4_t ik_usdot4(int32x4_t acc, uint8x16_t wu, int8x16_t xs) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return vusdotq_s32(acc, wu, xs);
#elif defined(IK_HAS_ARM_DOT)
    return vdotq_s32(acc, vreinterpretq_s8_u8(wu), xs);
#else
    (void)wu; (void)xs; return acc;
#endif
}

typedef struct {
    const ik_q4_t *m;
    const float   *x;
    const ik_xq_t *xq;
    float         *y;
} ik_gemv_ctx_t;

static void ik_gemv_q4_worker(int tid, int nt, void *vctx) {
    const ik_gemv_ctx_t *c = (const ik_gemv_ctx_t *)vctx;
    const ik_q4_t *m = c->m;
    const int M = m->M, K = m->K, ng = K / IK_GS;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const uint8_t *w4 = (const uint8_t *)m->w;
#if defined(IK_HAS_ARM_DOT)
    const uint8x16_t mask0f = vdupq_n_u8(0x0f);
    const ik_xq_t *xq = c->xq;
    for (int r = r0; r < r1; r++) {
        const uint8_t  *wr = w4 + (size_t)r * (size_t)(K / 2);
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
        float acc = 0.0f;
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg = wr + g * 32;
            const int8_t  *qg = xq->q + g * 64;
            uint8x16_t r0v = vld1q_u8(wg), r1v = vld1q_u8(wg + 16);
            uint8x16x2_t z0 = vzipq_u8(vandq_u8(r0v, mask0f), vshrq_n_u8(r0v, 4));
            uint8x16x2_t z1 = vzipq_u8(vandq_u8(r1v, mask0f), vshrq_n_u8(r1v, 4));
            int32x4_t d0 = ik_usdot4(ik_usdot4(vdupq_n_s32(0), z0.val[0], vld1q_s8(qg)),      z1.val[0], vld1q_s8(qg + 32));
            int32x4_t d1 = ik_usdot4(ik_usdot4(vdupq_n_s32(0), z0.val[1], vld1q_s8(qg + 16)), z1.val[1], vld1q_s8(qg + 48));
            acc += (ik_bf16_to_f32(sr[g]) * xq->sc[g]) * (float)vaddvq_s32(vaddq_s32(d0, d1))
                 + ik_bf16_to_f32(br[g]) * xq->sx[g];
        }
        c->y[r] = acc;
    }
#else
    const float *x = c->x;
    for (int r = r0; r < r1; r++) {
        const uint8_t  *wr = w4 + (size_t)r * (size_t)(K / 2);
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
        float acc = 0.0f;
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg = wr + g * 32;
            const float *xg = x + g * 64;
            float sw = 0.0f, sx = 0.0f;
            for (int i = 0; i < 32; i++) {
                sw += (float)(wg[i] & 0x0f) * xg[2 * i] + (float)(wg[i] >> 4) * xg[2 * i + 1];
                sx += xg[2 * i] + xg[2 * i + 1];
            }
            acc += ik_bf16_to_f32(sr[g]) * sw + ik_bf16_to_f32(br[g]) * sx;
        }
        c->y[r] = acc;
    }
#endif
}

static void ik_gemv_q4_cpu(ik_pool_t *pool, const ik_q4_t *m, const float *x, const ik_xq_t *xq_opt, float *y) {
    ik_xq_t xq_loc;
    const ik_xq_t *xq = xq_opt;
#if defined(IK_HAS_ARM_DOT)
    if (!xq) { ik_quant_x(x, m->K, &xq_loc); xq = &xq_loc; }
#else
    (void)xq_loc;
#endif
    ik_gemv_ctx_t ctx = { m, x, xq, y };
    if (pool && pool->nt > 1 && m->M >= 128) ik_pool_run(pool, ik_gemv_q4_worker, &ctx);
    else ik_gemv_q4_worker(0, 1, &ctx);
}

static void ik_gemv_bf16(const uint16_t *w, int M, int K, const float *x, float *y) {
    for (int r = 0; r < M; r++) {
        const uint16_t *wr = w + (size_t)r * (size_t)K;
        float s = 0.0f;
        for (int k = 0; k < K; k++) s += ik_bf16_to_f32(wr[k]) * x[k];
        y[r] = s;
    }
}

/* ---------------- Layer & Model Structures ---------------- */
typedef struct {
    int is_swa;
    int is_boundary;
    int is_core;
    const float    *attn_res_q;  /* [1 or 3, H], NULL for layer 0 */
    const float    *mlp_res_q;   /* [H] */
    const float    *loop_msg_q;  /* [4, H], NULL if !is_core */
    const uint16_t *loop_down;   /* [4, 64, 4608] BF16 */
    const uint16_t *loop_gain;   /* [4, 2304, 64] BF16 */
    const uint16_t *loop_forget; /* [4, 2304, 64] BF16 */
    ik_q4_t wq, wk, wv, wr, wgate, wo;
    const uint16_t *wsink;       /* [24, H] BF16 */
    const float *attn_norm;      /* SWA */
    const float *q_norm, *k_norm, *v_norm; /* Global */
    const float *k_conv, *v_conv;          /* SWA [1024, 4] */
    const uint16_t *k_dconv_w, *v_dconv_w; /* Global [32, H] BF16 */
    const float *k_static, *v_static;      /* Global [4, 1024] */
    const float *q_scale;        /* [24, 128] */
    const float *r_scale;        /* [24, 16] */
    const float *rel_proj;       /* [16, 1024] */
    const float *attn_conv;      /* [H, 4] */
    const float *mlp_conv;       /* [H, 4] */
    const float *mlp_norm;       /* [H] */
    const uint16_t *router_w;    /* [128, H] BF16 */
    const float *router_b;       /* [128] */
} ik_layer_t;

/* Expert Cache (W-TinyLFU with Loop-Core Priority!) */
typedef struct {
    int fd_direct, fd_normal;
    uint8_t  *pool_mem;
    int       n_slots;
    int32_t  *slot_key;
    uint64_t *slot_lru;
    int32_t  *key_to_slot;
    uint8_t  *key_freq;
    uint64_t  clock;
    uint64_t  hits, misses;
    double    io_s;
    uint8_t  *miss_bufs[IK_TOP_K];
} ik_ec_t;

/* Per-Visit Runtime State (48 visits!) */
typedef struct {
    int is_swa;
    float s_k[3][IK_DKV];
    float s_v[3][IK_DKV];
    float s_attn[3][IK_H];
    float s_mlp[3][IK_H];
    /* KV cache: BF16 [cap, HKV, HD] -> SWA cap=1024 (4 MiB/visit), Global cap=max_seq */
    uint16_t *k_buf;
    uint16_t *v_buf;
    int       cap;
    int       len; /* number of tokens cached so far (pos) */
} ik_visit_state_t;

typedef struct {
    ik_pool_t   pool;
    ik_tok_t    tok;
    ik_dense_t  dense;
    int         fd_embed;
    ik_ec_t     ec;
#ifdef IK_HAS_NPU
    ik_npu_t    npu;
#endif
    const float *embed_norm;
    const float *final_norm;
    const float *final_res_q;
    ik_q4_t      lm_head;
    ik_layer_t   layers[IK_LAYERS];
    int          visit_layer[IK_VISITS];
    int          visit_pass[IK_VISITS];
    ik_visit_state_t vst[IK_VISITS];
    int          pos;
    int          max_seq;
    double       t_dense_s, t_attn_s, t_moe_io_s, t_moe_comp_s, t_lm_s;
} ik_model_t;

/* ---------------- Math Primitives ---------------- */
static inline void ik_unit_rms(const float *x, float *out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + IK_RMS_EPS);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv;
}

static inline void ik_rmsnorm(const float *x, const float *w, float *out, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + IK_RMS_EPS);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
}

static inline float ik_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static void ik_attn_res_mix(const float *const *srcs, int n_src, const float *queries, int n_q, float *out) {
    const float scale = 1.0f / sqrtf((float)IK_H);
    for (int q = 0; q < n_q; q++) {
        const float *qq = queries + (size_t)q * IK_H;
        float logits[16];
        float mx = -1e30f;
        for (int s = 0; s < n_src; s++) {
            float d = 0.0f;
            const float *sp = srcs[s];
            for (int i = 0; i < IK_H; i++) d += sp[i] * qq[i];
            logits[s] = d * scale;
            if (logits[s] > mx) mx = logits[s];
        }
        float sum = 0.0f;
        for (int s = 0; s < n_src; s++) { logits[s] = expf(logits[s] - mx); sum += logits[s]; }
        float inv = 1.0f / sum;
        float *oq = out + (size_t)q * IK_H;
        memset(oq, 0, IK_H * sizeof(float));
        for (int s = 0; s < n_src; s++) {
            float w = logits[s] * inv;
            const float *sp = srcs[s];
            for (int i = 0; i < IK_H; i++) oq[i] += w * sp[i];
        }
    }
}

static void ik_mix_message_one(const float *x, const float *msg,
                               const uint16_t *down_w, const uint16_t *gain_w, const uint16_t *forget_w,
                               float *out) {
    float zx[IK_H], zm[IK_H];
    ik_unit_rms(x, zx, IK_H);
    ik_unit_rms(msg, zm, IK_H);
    float low[IK_LOOP_RANK];
    for (int r = 0; r < IK_LOOP_RANK; r++) {
        const uint16_t *dr = down_w + (size_t)r * (2u * IK_H);
        float s = 0.0f;
        for (int i = 0; i < IK_H; i++) s += ik_bf16_to_f32(dr[i]) * zx[i];
        for (int i = 0; i < IK_H; i++) s += ik_bf16_to_f32(dr[IK_H + i]) * zm[i];
        low[r] = ik_bf16_to_f32(ik_f32_to_bf16(s));
    }
    for (int i = 0; i < IK_H; i++) {
        const uint16_t *gr = gain_w + (size_t)i * IK_LOOP_RANK;
        const uint16_t *fr = forget_w + (size_t)i * IK_LOOP_RANK;
        float sg = 0.0f, sf = 0.0f;
        for (int r = 0; r < IK_LOOP_RANK; r++) {
            sg += ik_bf16_to_f32(gr[r]) * low[r];
            sf += ik_bf16_to_f32(fr[r]) * low[r];
        }
        float g = tanhf(sg);
        float f = tanhf(sf);
        out[i] = (1.0f - f) * x[i] + g * msg[i];
    }
}

static void ik_short_conv_step(const float *x, const float *w, float state[3][IK_H],
                               int C, float scale, const float *residual, float *out) {
    for (int c = 0; c < C; c++) {
        const float *wc = w + (size_t)c * 4u;
        float xc = x[c];
        float cv = wc[0] * state[0][c] + wc[1] * state[1][c] + wc[2] * state[2][c] + wc[3] * xc;
        float o = (cv + xc) * scale;
        out[c] = residual ? (residual[c] + o) : o;
        state[0][c] = state[1][c];
        state[1][c] = state[2][c];
        state[2][c] = xc;
    }
}

static void ik_short_conv_kv_step(const float *x, const float *w, float state[3][IK_DKV], float *out) {
    const float scale = 1.0f / sqrtf(5.0f);
    for (int c = 0; c < IK_DKV; c++) {
        const float *wc = w + (size_t)c * 4u;
        float xc = x[c];
        float cv = wc[0] * state[0][c] + wc[1] * state[1][c] + wc[2] * state[2][c] + wc[3] * xc;
        out[c] = (cv + xc) * scale;
        state[0][c] = state[1][c];
        state[1][c] = state[2][c];
        state[2][c] = xc;
    }
}

static void ik_dyn_conv_kv_step(const float *x, const float *dyn, const float *static_w,
                                float state[3][IK_DKV], float *out) {
    const float scale = 1.0f / 3.0f; /* 1 / sqrt(2*4 + 1) */
    for (int h = 0; h < IK_HKV; h++) {
        const float *dh = dyn + h * 4;
        for (int d = 0; d < IK_HD; d++) {
            int c = h * IK_HD + d;
            float xc = x[c];
            float t0 = (static_w[0 * IK_DKV + c] + dh[0]) * xc;
            float t1 = (static_w[1 * IK_DKV + c] + dh[1]) * state[2][c];
            float t2 = (static_w[2 * IK_DKV + c] + dh[2]) * state[1][c];
            float t3 = (static_w[3 * IK_DKV + c] + dh[3]) * state[0][c];
            out[c] = (t0 + t1 + t2 + t3 + xc) * scale;
            state[0][c] = state[1][c];
            state[1][c] = state[2][c];
            state[2][c] = xc;
        }
    }
}

/* ---------------- Hexagon v79 Tile32 DMA Dispatch ---------------- */
#ifdef IK_HAS_NPU
static int ik_npu_pack_tile32_mats(ik_model_t *m) {
    if (!m->npu.enabled) return 0;
    /* Pack all 24 layers' Q4 dense projections (wq, wk, wv, wr, wgate, wo) + lm_head into Tile32 rpcmem chunks */
    const size_t CHUNK_SZ = 256ULL * 1024 * 1024;
    ik_q4_t *mats[IK_LAYERS * 6 + 1];
    int nm = 0;
    for (int l = 0; l < IK_LAYERS; l++) {
        mats[nm++] = &m->layers[l].wq;
        mats[nm++] = &m->layers[l].wk;
        mats[nm++] = &m->layers[l].wv;
        mats[nm++] = &m->layers[l].wr;
        mats[nm++] = &m->layers[l].wgate;
        mats[nm++] = &m->layers[l].wo;
    }
    /* Map lm_head in 4 equal-ish chunks? Actually 201024*2304 Q4 Tile32 is 249.1 MiB -> fits in ONE 256 MiB chunk! */
    mats[nm++] = &m->lm_head;

    ik_chunk_t cur; memset(&cur, 0, sizeof(cur));
    int has_cur = 0;
    size_t cur_pos = 0;
    double t0 = ik_now_s();
    size_t total_b = 0;
    for (int i = 0; i < nm; i++) {
        ik_q4_t *q = mats[i];
        size_t need = q4_tile32_mat_bytes((uint32_t)q->M, (uint32_t)q->K);
        if (need > CHUNK_SZ) continue;
        if (!has_cur || cur_pos + need > CHUNK_SZ) {
            if (has_cur) ik_npu_flush_chunk(&m->npu, &cur);
            if (ik_npu_map_chunk(&m->npu, CHUNK_SZ, &cur) != 0) {
                fprintf(stderr, "[IK-NPU] rpcmem chunk map failed at mat %d\n", i);
                return -1;
            }
            has_cur = 1; cur_pos = 0;
        }
        q4_tile32_pack_matrix((const uint8_t *)q->w, q->s, q->b, (uint32_t)q->M, (uint32_t)q->K, cur.host + cur_pos);
        q->tile32_va = cur.dsp_va + (uint32_t)cur_pos;
        cur_pos = (cur_pos + need + 127u) & ~127u;
        total_b += need;
    }
    if (has_cur) ik_npu_flush_chunk(&m->npu, &cur);
    fprintf(stderr, "[IK-NPU] Packed %d Tile32 Q4 matrices (%.1f MiB incl. 201K lm_head) into %d rpcmem chunks in %.0f ms\n",
            nm, (double)total_b / (1024.0 * 1024.0), m->npu.n_chunks, (ik_now_s() - t0) * 1000.0);
    return 0;
}

static void ik_npu_gemv_multi(ik_npu_t *n, const float *x, int K, int n_mats,
                              const ik_q4_t *const *mats, float *const *ys) {
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)K * sizeof(float));
    int done = 0;
    while (done < n_mats) {
        int chunk = n_mats - done;
        if (chunk > 4) chunk = 4;
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.gemv.op         = Q4_OP_Q4_TILE32_DMA;
        cmd.gemv.n_mats     = (uint32_t)chunk;
        cmd.gemv.in_dim     = (uint32_t)K;
        cmd.gemv.group_size = IK_GS;
        cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
        cmd.gemv.batch      = 1u;
        uint32_t y_off = Q4_NPU_IO_Y_OFF;
        for (int i = 0; i < chunk; i++) {
            cmd.gemv.mats[i].w_va    = mats[done + i]->tile32_va;
            cmd.gemv.mats[i].out_dim = (uint32_t)mats[done + i]->M;
            cmd.gemv.mats[i].y_off   = y_off;
            y_off += (uint32_t)mats[done + i]->M * sizeof(float);
        }
        struct q4_dq_buffer txb = { (uint32_t)n->io_fd, (uint32_t)(K * sizeof(float)), Q4_NPU_IO_X_OFF,
                                    Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        int rc = ik_npu_dq_call(n, &cmd, done == 0 ? &txb : NULL, done == 0 ? 1u : 0u, NULL);
        if (rc != 0) { fprintf(stderr, "FATAL: NPU Q4_TILE32_DMA rc=%d K=%d nm=%d\n", rc, K, chunk); exit(1); }
        y_off = Q4_NPU_IO_Y_OFF;
        for (int i = 0; i < chunk; i++) {
            memcpy(ys[done + i], n->io_buf + y_off, (size_t)mats[done + i]->M * sizeof(float));
            y_off += (uint32_t)mats[done + i]->M * sizeof(float);
        }
        done += chunk;
    }
}
#endif

static void ik_gemv1(ik_model_t *m, const ik_q4_t *mat, const float *x, const ik_xq_t *xq, float *y) {
#ifdef IK_HAS_NPU
    if (m->npu.enabled && mat->tile32_va) {
        const ik_q4_t *ms[1] = { mat };
        float *ys[1] = { y };
        ik_npu_gemv_multi(&m->npu, x, mat->K, 1, ms, ys);
        return;
    }
#endif
    ik_gemv_q4_cpu(&m->pool, mat, x, xq, y);
}

/* ---------------- Expert Cache & Parallel MoE ---------------- */
static int ik_ec_init(ik_ec_t *ec, const char *path, int cache_mb) {
    memset(ec, 0, sizeof(*ec));
    ec->fd_normal = open(path, O_RDONLY);
    if (ec->fd_normal < 0) { perror("open inkling2_experts"); return -1; }
#ifdef O_DIRECT
    ec->fd_direct = open(path, O_RDONLY | O_DIRECT);
#else
    ec->fd_direct = -1;
#endif
    int total_keys = IK_LAYERS * IK_N_EXPERTS;
    ec->key_to_slot = (int32_t *)malloc((size_t)total_keys * sizeof(int32_t));
    for (int i = 0; i < total_keys; i++) ec->key_to_slot[i] = -1;
    ec->key_freq = (uint8_t *)calloc((size_t)total_keys, 1);

    size_t budget = (size_t)cache_mb * 1024ULL * 1024ULL;
    ec->n_slots = (int)(budget / IK_EXP_STRIDE);
    if (ec->n_slots > total_keys) ec->n_slots = total_keys;
    if (ec->n_slots > 0) {
        if (posix_memalign((void **)&ec->pool_mem, 4096, (size_t)ec->n_slots * IK_EXP_STRIDE) != 0) {
            ec->n_slots = 0;
        } else {
            ec->slot_key = (int32_t *)malloc((size_t)ec->n_slots * sizeof(int32_t));
            ec->slot_lru = (uint64_t *)calloc((size_t)ec->n_slots, sizeof(uint64_t));
            for (int s = 0; s < ec->n_slots; s++) ec->slot_key[s] = -1;
        }
    }
    for (int i = 0; i < IK_TOP_K; i++) {
        if (posix_memalign((void **)&ec->miss_bufs[i], 4096, IK_EXP_STRIDE) != 0) return -2;
    }
    fprintf(stderr, "[IK-EC] Expert cache: %d/%d slots (%.0f MiB, %.1f%% of model, O_DIRECT=%d)\n",
            ec->n_slots, total_keys, (double)ec->n_slots * IK_EXP_STRIDE / (1024.0 * 1024.0),
            100.0 * ec->n_slots / total_keys, ec->fd_direct >= 0);
    return 0;
}

static void ik_ec_pread(const ik_ec_t *ec, int key, uint8_t *dst) {
    int fd = (ec->fd_direct >= 0) ? ec->fd_direct : ec->fd_normal;
    off_t off = (off_t)key * (off_t)IK_EXP_STRIDE;
    size_t done = 0;
    while (done < IK_EXP_STRIDE) {
        ssize_t r = pread(fd, dst + done, IK_EXP_STRIDE - done, off + (off_t)done);
        if (r <= 0) {
            if (ec->fd_normal >= 0 && fd != ec->fd_normal) {
                done = 0;
                while (done < IK_EXP_STRIDE) {
                    ssize_t r2 = pread(ec->fd_normal, dst + done, IK_EXP_STRIDE - done, off + (off_t)done);
                    if (r2 <= 0) { fprintf(stderr, "FATAL: ik_ec_pread errno=%d\n", errno); exit(1); }
                    done += (size_t)r2;
                }
                return;
            }
            fprintf(stderr, "FATAL: ik_ec_pread errno=%d\n", errno);
            exit(1);
        }
        done += (size_t)r;
    }
}

typedef struct {
    ik_ec_t *ec;
    int      keys[IK_TOP_K];
    uint8_t *dsts[IK_TOP_K];
    int      n_miss;
    atomic_int next;
} ik_miss_io_t;

static void ik_miss_io_worker(int tid, int nt, void *v) {
    (void)nt;
    if (tid >= 4) return;
    ik_miss_io_t *io = (ik_miss_io_t *)v;
    for (;;) {
        int i = atomic_fetch_add(&io->next, 1);
        if (i >= io->n_miss) break;
        ik_ec_pread(io->ec, io->keys[i], io->dsts[i]);
    }
}

typedef struct {
    const uint8_t *ptrs[IK_TOP_K];
    float          ws[IK_TOP_K];
    const float   *x;
    const ik_xq_t *xq;
    float          outs[IK_TOP_K][IK_H];
} ik_moe_comp_t;

static void ik_moe_comp_worker(int tid, int nt, void *v) {
    ik_moe_comp_t *c = (ik_moe_comp_t *)v;
    for (int k = tid; k < IK_TOP_K; k += nt) {
        const uint8_t *ep = c->ptrs[k];
        ik_q4_t mg = { (const uint32_t *)ep, (const uint16_t *)(ep + IK_EXP_PROJ_W),
                       (const uint16_t *)(ep + IK_EXP_PROJ_W + IK_EXP_PROJ_S), IK_INTER, IK_H, 0 };
        const uint8_t *eu = ep + IK_EXP_ONE;
        ik_q4_t mu = { (const uint32_t *)eu, (const uint16_t *)(eu + IK_EXP_PROJ_W),
                       (const uint16_t *)(eu + IK_EXP_PROJ_W + IK_EXP_PROJ_S), IK_INTER, IK_H, 0 };
        const uint8_t *ed = ep + 2u * IK_EXP_ONE;
        ik_q4_t md = { (const uint32_t *)ed, (const uint16_t *)(ed + IK_EXP_PROJ_W),
                       (const uint16_t *)(ed + IK_EXP_PROJ_W + IK_EXP_PROJ_S), IK_H, IK_INTER, 0 };
        float fg[IK_INTER], fu[IK_INTER];
        ik_gemv_q4_cpu(NULL, &mg, c->x, c->xq, fg);
        ik_gemv_q4_cpu(NULL, &mu, c->x, c->xq, fu);
        for (int i = 0; i < IK_INTER; i++) {
            float g = fg[i], u = fu[i];
            float sg = tanhf(g * (1.0f / IK_GCAP)) * IK_GCAP * ik_sigmoid(g);
            float su = tanhf(u * (1.0f / IK_UCAP)) * IK_UCAP;
            fg[i] = sg * su;
        }
        ik_gemv_q4_cpu(NULL, &md, fg, NULL, c->outs[k]);
    }
}

static void ik_run_moe(ik_model_t *m, int l, const float *x, float *out) {
    const ik_layer_t *lw = &m->layers[l];
    ik_ec_t *ec = &m->ec;

    /* 1. Router: sigmoid scores, top-8 by (score + bias), renorm unbiased scores * 8.0 */
    float logits[IK_N_EXPERTS], scores[IK_N_EXPERTS], keys_v[IK_N_EXPERTS];
    ik_gemv_bf16(lw->router_w, IK_N_EXPERTS, IK_H, x, logits);
    for (int e = 0; e < IK_N_EXPERTS; e++) {
        scores[e] = ik_sigmoid(logits[e]);
        keys_v[e] = scores[e] + lw->router_b[e];
    }
    int   eids[IK_TOP_K];
    float ws[IK_TOP_K];
    float wsum = 0.0f;
    for (int k = 0; k < IK_TOP_K; k++) {
        int best = 0;
        float bv = -1e30f;
        for (int e = 0; e < IK_N_EXPERTS; e++) {
            if (keys_v[e] > bv) { bv = keys_v[e]; best = e; }
        }
        keys_v[best] = -1e30f;
        eids[k] = best;
        ws[k] = scores[best];
        wsum += scores[best];
    }
    float norm = IK_ROUTE_SCALE / (wsum + 1e-20f);
    for (int k = 0; k < IK_TOP_K; k++) ws[k] *= norm;

    /* 2. Lookup + W-TinyLFU with Loop-Core 3x priority */
    ec->clock++;
    const uint8_t *ptrs[IK_TOP_K];
    int miss_k[IK_TOP_K], miss_slot[IK_TOP_K], n_miss = 0;
    uint8_t pinned[IK_TOP_K];
    int n_pin = 0;
    int pin_slots[IK_TOP_K];
    for (int k = 0; k < IK_TOP_K; k++) {
        int key = l * IK_N_EXPERTS + eids[k];
        /* Give looped core layers (6..17) +2 frequency boost because they run 3x per token! */
        uint32_t inc = lw->is_core ? 2u : 1u;
        uint32_t nf = (uint32_t)ec->key_freq[key] + inc;
        ec->key_freq[key] = (nf > 255u) ? 255u : (uint8_t)nf;
        int sl = ec->key_to_slot[key];
        if (sl >= 0) {
            ec->hits++;
            ec->slot_lru[sl] = ec->clock;
            ptrs[k] = ec->pool_mem + (size_t)sl * IK_EXP_STRIDE;
            pin_slots[n_pin++] = sl;
        } else {
            ec->misses++;
            miss_k[n_miss] = k;
            miss_slot[n_miss] = -1;
            n_miss++;
        }
    }
    (void)pinned;

    if (n_miss > 0) {
        double ti0 = ik_now_s();
        ik_miss_io_t io;
        io.ec = ec; io.n_miss = n_miss; atomic_init(&io.next, 0);
        for (int i = 0; i < n_miss; i++) {
            int k = miss_k[i];
            int key = l * IK_N_EXPERTS + eids[k];
            int victim = -1;
            if (ec->n_slots > 0) {
                int best_f = 999; uint64_t best_lru = UINT64_MAX;
                for (int s = 0; s < ec->n_slots; s++) {
                    int is_p = 0;
                    for (int p = 0; p < n_pin; p++) if (pin_slots[p] == s) { is_p = 1; break; }
                    if (is_p) continue;
                    int sk = ec->slot_key[s];
                    if (sk < 0) { victim = s; best_f = 0; break; }
                    int f = ec->key_freq[sk];
                    if (f < best_f || (f == best_f && ec->slot_lru[s] < best_lru)) {
                        best_f = f; best_lru = ec->slot_lru[s]; victim = s;
                    }
                }
                if (victim >= 0 && (ec->slot_key[victim] < 0 || ec->key_freq[key] >= best_f)) {
                    int old = ec->slot_key[victim];
                    if (old >= 0) ec->key_to_slot[old] = -1;
                    ec->slot_key[victim] = key;
                    ec->slot_lru[victim] = ec->clock;
                    ec->key_to_slot[key] = victim;
                    pin_slots[n_pin++] = victim;
                    miss_slot[i] = victim;
                }
            }
            uint8_t *dst = (miss_slot[i] >= 0)
                         ? (ec->pool_mem + (size_t)miss_slot[i] * IK_EXP_STRIDE)
                         : ec->miss_bufs[i];
            io.keys[i] = key;
            io.dsts[i] = dst;
            ptrs[k] = dst;
        }
        ik_pool_run(&m->pool, ik_miss_io_worker, &io);
        double dt = ik_now_s() - ti0;
        ec->io_s += dt;
        m->t_moe_io_s += dt;
    }

    double tc0 = ik_now_s();
    ik_xq_t xq;
    ik_quant_x(x, IK_H, &xq);
    ik_moe_comp_t mc;
    for (int k = 0; k < IK_TOP_K; k++) { mc.ptrs[k] = ptrs[k]; mc.ws[k] = ws[k]; }
    mc.x = x; mc.xq = &xq;
    ik_pool_run(&m->pool, ik_moe_comp_worker, &mc);
    memset(out, 0, IK_H * sizeof(float));
    for (int k = 0; k < IK_TOP_K; k++) {
        float wk = ws[k];
        for (int i = 0; i < IK_H; i++) out[i] += wk * mc.outs[k][i];
    }
    m->t_moe_comp_s += ik_now_s() - tc0;
}

/* ---------------- Attention (Banded Relative Bias + Sink + SWA-1024/Global) ---------------- */
typedef struct {
    const float *q;     /* [24, 128] */
    const float *rel;   /* [24, 1024] */
    const float *sink;  /* [24] */
    const float *gate;  /* [24, 128] */
    const ik_visit_state_t *vs;
    int pos;
    float *out;         /* [24, 128] */
} ik_attn_ctx_t;

static void ik_attn_worker(int tid, int nt, void *v) {
    const ik_attn_ctx_t *c = (const ik_attn_ctx_t *)v;
    const ik_visit_state_t *vs = c->vs;
    const int pos = c->pos;
    const int lo = vs->is_swa ? ((pos + 1 > IK_SWA_WIN) ? (pos + 1 - IK_SWA_WIN) : 0) : 0;
    const float scale = 1.0f / sqrtf((float)IK_HD);
    const int h0 = (IK_HQ * tid) / nt;
    const int h1 = (IK_HQ * (tid + 1)) / nt;
    const int n_kv_per_q = IK_HQ / IK_HKV; /* 3 */

    for (int h = h0; h < h1; h++) {
        int kh = h / n_kv_per_q;
        const float *qh = c->q + (size_t)h * IK_HD;
        const float *rh = c->rel + (size_t)h * IK_REL_EXTENT;
        float m_max = c->sink[h];
        float l_sum = 1.0f; /* exp(sink - sink) = 1.0, V_sink = 0 */
        float acc[IK_HD];
        memset(acc, 0, sizeof(acc));

        for (int t = lo; t <= pos; t++) {
            int slot = vs->is_swa ? (t & (IK_SWA_WIN - 1)) : t;
            const uint16_t *kt = vs->k_buf + ((size_t)slot * IK_HKV + (size_t)kh) * IK_HD;
            const uint16_t *vt = vs->v_buf + ((size_t)slot * IK_HKV + (size_t)kh) * IK_HD;
            float dot = 0.0f;
            for (int d = 0; d < IK_HD; d++) dot += qh[d] * ik_bf16_to_f32(kt[d]);
            int dist = pos - t;
            float sc = dot * scale + ((dist < IK_REL_EXTENT) ? rh[dist] : 0.0f);
            if (sc > m_max) {
                float alpha = expf(m_max - sc);
                l_sum = l_sum * alpha + 1.0f;
                for (int d = 0; d < IK_HD; d++) acc[d] = acc[d] * alpha + ik_bf16_to_f32(vt[d]);
                m_max = sc;
            } else {
                float w = expf(sc - m_max);
                l_sum += w;
                for (int d = 0; d < IK_HD; d++) acc[d] += w * ik_bf16_to_f32(vt[d]);
            }
        }
        float inv_l = 1.0f / l_sum;
        const float *gh = c->gate + (size_t)h * IK_HD;
        float *oh = c->out + (size_t)h * IK_HD;
        for (int d = 0; d < IK_HD; d++) {
            oh[d] = (acc[d] * inv_l) * ik_sigmoid(gh[d]);
        }
    }
}

/* ---------------- Single-Token Forward Pass (All 48 Visits!) ---------------- */
static void ik_forward_token(ik_model_t *m, int32_t tok, float *logits_out) {
    /* 1. Disk-paged BF16 embedding + embed_norm */
    uint16_t eraw[IK_H];
    if (pread(m->fd_embed, eraw, sizeof(eraw), (off_t)tok * (off_t)sizeof(eraw)) != sizeof(eraw)) {
        fprintf(stderr, "FATAL: embed pread tok=%d\n", tok); exit(1);
    }
    float e_f32[IK_H], h[IK_H];
    for (int i = 0; i < IK_H; i++) e_f32[i] = ik_bf16_to_f32(eraw[i]);
    ik_rmsnorm(e_f32, m->embed_norm, h, IK_H);

    /* AttnRes completed block stack (max 8 blocks) + Loop prelude & message bank */
    float blocks[8][IK_H];
    int   n_blocks = 0;

    float pre_h[IK_H];
    float pre_blocks[4][IK_H];
    int   pre_n_blocks = 0;
    int   have_prelude = 0;

    float bank_blocks[4][IK_H];
    int   bank_n = 0;
    float bank_partial[IK_H];

    const int pos = m->pos;
    const float tau_global = 1.0f + IK_LOG_ALPHA * logf(fmaxf((float)(pos + 1) / IK_LOG_FLOOR, 1.0f));

    for (int vis = 0; vis < IK_VISITS; vis++) {
        int l = m->visit_layer[vis];
        int lp = m->visit_pass[vis];
        const ik_layer_t *lw = &m->layers[l];
        ik_visit_state_t *vs = &m->vst[vis];

        if (l == IK_CORE_START && !have_prelude) {
            memcpy(pre_h, h, sizeof(h));
            pre_n_blocks = n_blocks;
            for (int b = 0; b < n_blocks; b++) memcpy(pre_blocks[b], blocks[b], sizeof(h));
            have_prelude = 1;
        } else if (l == IK_CORE_START && lp > 0) {
            /* Bank = blocks[pre_n_blocks + 1 .. n_blocks - 1] + unit_rms(h) */
            bank_n = 0;
            for (int b = pre_n_blocks + 1; b < n_blocks; b++) {
                memcpy(bank_blocks[bank_n++], blocks[b], sizeof(h));
            }
            ik_unit_rms(h, bank_partial, IK_H);
            /* Restart from prelude */
            memcpy(h, pre_h, sizeof(h));
            n_blocks = pre_n_blocks;
            for (int b = 0; b < pre_n_blocks; b++) memcpy(blocks[b], pre_blocks[b], sizeof(h));
        }

        /* Compute loop messages [4, H] if lp > 0 */
        float msgs[4][IK_H];
        int has_msg = (lp > 0);
        if (has_msg) {
            const float *bsrcs[8];
            for (int b = 0; b < bank_n; b++) bsrcs[b] = bank_blocks[b];
            bsrcs[bank_n] = bank_partial;
            ik_attn_res_mix(bsrcs, bank_n + 1, lw->loop_msg_q, 4, msgs[0]);
        }

        /* Pre-attention AttnRes + optional loop controller + RMSNorm */
        float h_n[IK_H];
        ik_unit_rms(h, h_n, IK_H);
        float xq_raw[IK_H], xk_raw[IK_H], xv_raw[IK_H];
        if (l == 0) {
            memcpy(xq_raw, h, sizeof(h));
            memcpy(xk_raw, h, sizeof(h));
            memcpy(xv_raw, h, sizeof(h));
        } else {
            const float *srcs[10];
            for (int b = 0; b < n_blocks; b++) srcs[b] = blocks[b];
            srcs[n_blocks] = h_n;
            if (lw->is_swa) {
                ik_attn_res_mix(srcs, n_blocks + 1, lw->attn_res_q, 1, xq_raw);
                memcpy(xk_raw, xq_raw, sizeof(h));
                memcpy(xv_raw, xq_raw, sizeof(h));
            } else {
                float mix3[3 * IK_H];
                ik_attn_res_mix(srcs, n_blocks + 1, lw->attn_res_q, 3, mix3);
                memcpy(xq_raw, mix3 + 0 * IK_H, sizeof(h));
                memcpy(xk_raw, mix3 + 1 * IK_H, sizeof(h));
                memcpy(xv_raw, mix3 + 2 * IK_H, sizeof(h));
            }
        }

        if (has_msg) {
            float tx[IK_H];
            const size_t d_str = (size_t)IK_LOOP_RANK * (2u * IK_H);
            const size_t g_str = (size_t)IK_H * IK_LOOP_RANK;
            ik_mix_message_one(xq_raw, msgs[0], lw->loop_down + 0 * d_str, lw->loop_gain + 0 * g_str, lw->loop_forget + 0 * g_str, tx);
            memcpy(xq_raw, tx, sizeof(h));
            ik_mix_message_one(xk_raw, msgs[1], lw->loop_down + 1 * d_str, lw->loop_gain + 1 * g_str, lw->loop_forget + 1 * g_str, tx);
            memcpy(xk_raw, tx, sizeof(h));
            ik_mix_message_one(xv_raw, msgs[2], lw->loop_down + 2 * d_str, lw->loop_gain + 2 * g_str, lw->loop_forget + 2 * g_str, tx);
            memcpy(xv_raw, tx, sizeof(h));
        }

        float xq[IK_H], xk[IK_H], xv[IK_H];
        if (lw->is_swa) {
            ik_rmsnorm(xq_raw, lw->attn_norm, xq, IK_H);
            if (has_msg) {
                ik_rmsnorm(xk_raw, lw->attn_norm, xk, IK_H);
                ik_rmsnorm(xv_raw, lw->attn_norm, xv, IK_H);
            }
        } else {
            ik_rmsnorm(xq_raw, lw->q_norm, xq, IK_H);
            ik_rmsnorm(xk_raw, lw->k_norm, xk, IK_H);
            ik_rmsnorm(xv_raw, lw->v_norm, xv, IK_H);
        }

        /* Dense Q/K/V/R/Gate/Sink projections (Hexagon v79 Tile32 DMA when NPU enabled!) */
        double td0 = ik_now_s();
        float q_vec[IK_DQ], k_vec[IK_DKV], v_vec[IK_DKV], r_vec[IK_DR], gate_vec[IK_DQ], sink_vec[IK_HQ];
        float k_dyn[32], v_dyn[32];
        ik_gemv_bf16(lw->wsink, IK_HQ, IK_H, xq, sink_vec);
        if (!lw->is_swa) {
            ik_gemv_bf16(lw->k_dconv_w, 32, IK_H, xk, k_dyn);
            ik_gemv_bf16(lw->v_dconv_w, 32, IK_H, xv, v_dyn);
        }
#ifdef IK_HAS_NPU
        if (m->npu.enabled && lw->wq.tile32_va) {
            if (lw->is_swa && !has_msg) {
                const ik_q4_t *m1[4] = { &lw->wq, &lw->wk, &lw->wv, &lw->wr };
                float *y1[4] = { q_vec, k_vec, v_vec, r_vec };
                ik_npu_gemv_multi(&m->npu, xq, IK_H, 4, m1, y1);
                const ik_q4_t *m2[1] = { &lw->wgate };
                float *y2[1] = { gate_vec };
                ik_npu_gemv_multi(&m->npu, xq, IK_H, 1, m2, y2);
            } else {
                const ik_q4_t *m1[3] = { &lw->wq, &lw->wr, &lw->wgate };
                float *y1[3] = { q_vec, r_vec, gate_vec };
                ik_npu_gemv_multi(&m->npu, xq, IK_H, 3, m1, y1);
                ik_gemv1(m, &lw->wk, xk, NULL, k_vec);
                ik_gemv1(m, &lw->wv, xv, NULL, v_vec);
            }
        } else
#endif
        {
            ik_xq_t xqq; ik_quant_x(xq, IK_H, &xqq);
            ik_gemv_q4_cpu(&m->pool, &lw->wq, xq, &xqq, q_vec);
            ik_gemv_q4_cpu(&m->pool, &lw->wr, xq, &xqq, r_vec);
            ik_gemv_q4_cpu(&m->pool, &lw->wgate, xq, &xqq, gate_vec);
            if (lw->is_swa && !has_msg) {
                ik_gemv_q4_cpu(&m->pool, &lw->wk, xq, &xqq, k_vec);
                ik_gemv_q4_cpu(&m->pool, &lw->wv, xq, &xqq, v_vec);
            } else {
                ik_gemv_q4_cpu(&m->pool, &lw->wk, xk, NULL, k_vec);
                ik_gemv_q4_cpu(&m->pool, &lw->wv, xv, NULL, v_vec);
            }
        }
        m->t_dense_s += ik_now_s() - td0;

        /* Short/Dynamic Conv on K and V + L2 clip + Unit-RMS V + Rel bias + Attention */
        double ta0 = ik_now_s();
        float kc[IK_DKV], vc[IK_DKV];
        if (lw->is_swa) {
            ik_short_conv_kv_step(k_vec, lw->k_conv, vs->s_k, kc);
            ik_short_conv_kv_step(v_vec, lw->v_conv, vs->s_v, vc);
        } else {
            ik_dyn_conv_kv_step(k_vec, k_dyn, lw->k_static, vs->s_k, kc);
            ik_dyn_conv_kv_step(v_vec, v_dyn, lw->v_static, vs->s_v, vc);
        }

        /* L2 clip Q & R, L2 clip K, unit-RMS V */
        for (int hh = 0; hh < IK_HQ; hh++) {
            float *qh = q_vec + hh * IK_HD;
            const float *qs = lw->q_scale + hh * IK_HD;
            float n2 = 0.0f;
            for (int d = 0; d < IK_HD; d++) { qh[d] *= qs[d]; n2 += qh[d] * qh[d]; }
            float fac = IK_QK_CLIP / (sqrtf(n2) + 1e-6f);
            if (fac > 1.0f) fac = 1.0f;
            if (!lw->is_swa) fac *= tau_global;
            for (int d = 0; d < IK_HD; d++) qh[d] *= fac;

            float *rh = r_vec + hh * IK_DREL;
            const float *rs = lw->r_scale + hh * IK_DREL;
            float rn2 = 0.0f;
            for (int d = 0; d < IK_DREL; d++) { rh[d] *= rs[d]; rn2 += rh[d] * rh[d]; }
            float rfac = IK_REL_CLIP / (sqrtf(rn2) + 1e-6f);
            if (rfac > 1.0f) rfac = 1.0f;
            if (!lw->is_swa) rfac *= tau_global;
            for (int d = 0; d < IK_DREL; d++) rh[d] *= rfac;
        }
        int kv_slot = lw->is_swa ? (pos & (IK_SWA_WIN - 1)) : pos;
        for (int kh = 0; kh < IK_HKV; kh++) {
            float *khp = kc + kh * IK_HD;
            float n2 = 0.0f;
            for (int d = 0; d < IK_HD; d++) n2 += khp[d] * khp[d];
            float fac = IK_QK_CLIP / (sqrtf(n2) + 1e-6f);
            if (fac > 1.0f) fac = 1.0f;
            uint16_t *kdst = vs->k_buf + ((size_t)kv_slot * IK_HKV + (size_t)kh) * IK_HD;
            for (int d = 0; d < IK_HD; d++) kdst[d] = ik_f32_to_bf16(khp[d] * fac);

            float *vhp = vc + kh * IK_HD;
            float v2 = 0.0f;
            for (int d = 0; d < IK_HD; d++) v2 += vhp[d] * vhp[d];
            float vinv = 1.0f / sqrtf(v2 / (float)IK_HD + IK_RMS_EPS);
            uint16_t *vdst = vs->v_buf + ((size_t)kv_slot * IK_HKV + (size_t)kh) * IK_HD;
            for (int d = 0; d < IK_HD; d++) vdst[d] = ik_f32_to_bf16(vhp[d] * vinv);
        }
        vs->len = pos + 1;

        /* rel_bias [24, 1024] = r [24, 16] @ rel_proj [16, 1024] */
        float rel_bias[IK_HQ * IK_REL_EXTENT];
        for (int hh = 0; hh < IK_HQ; hh++) {
            const float *rh = r_vec + hh * IK_DREL;
            float *dst = rel_bias + hh * IK_REL_EXTENT;
            memset(dst, 0, IK_REL_EXTENT * sizeof(float));
            for (int j = 0; j < IK_DREL; j++) {
                float rv = rh[j];
                const float *rp = lw->rel_proj + (size_t)j * IK_REL_EXTENT;
                for (int t = 0; t < IK_REL_EXTENT; t++) dst[t] += rv * rp[t];
            }
        }

        float attn_out[IK_DQ];
        ik_attn_ctx_t actx = { q_vec, rel_bias, sink_vec, gate_vec, vs, pos, attn_out };
        ik_pool_run(&m->pool, ik_attn_worker, &actx);
        m->t_attn_s += ik_now_s() - ta0;

        /* Commit boundary block right after attention */
        if (lw->is_boundary) {
            memcpy(blocks[n_blocks++], h_n, sizeof(h));
        }

        /* O-proj + attn_sconv + residual */
        double to0 = ik_now_s();
        float a_proj[IK_H], residual[IK_H];
        ik_gemv1(m, &lw->wo, attn_out, NULL, a_proj);
        m->t_dense_s += ik_now_s() - to0;
        ik_short_conv_step(a_proj, lw->attn_conv, vs->s_attn, IK_H, 1.0f / sqrtf(5.0f),
                           lw->is_boundary ? NULL : h, residual);

        /* Pre-MLP AttnRes + optional loop controller + RMSNorm */
        float res_n[IK_H], mlp_in_raw[IK_H], mlp_in[IK_H];
        ik_unit_rms(residual, res_n, IK_H);
        const float *msrcs[10];
        for (int b = 0; b < n_blocks; b++) msrcs[b] = blocks[b];
        msrcs[n_blocks] = res_n;
        ik_attn_res_mix(msrcs, n_blocks + 1, lw->mlp_res_q, 1, mlp_in_raw);
        if (has_msg) {
            float tx[IK_H];
            const size_t d_str = (size_t)IK_LOOP_RANK * (2u * IK_H);
            const size_t g_str = (size_t)IK_H * IK_LOOP_RANK;
            ik_mix_message_one(mlp_in_raw, msgs[3], lw->loop_down + 3 * d_str, lw->loop_gain + 3 * g_str, lw->loop_forget + 3 * g_str, tx);
            memcpy(mlp_in_raw, tx, sizeof(h));
        }
        ik_rmsnorm(mlp_in_raw, lw->mlp_norm, mlp_in, IK_H);

        /* MoE (128 experts, top-8) + mlp_sconv + residual -> h */
        float moe_out[IK_H];
        ik_run_moe(m, l, mlp_in, moe_out);
        ik_short_conv_step(moe_out, lw->mlp_conv, vs->s_mlp, IK_H, 1.0f / sqrtf(5.0f), residual, h);
    }

    m->pos++;

    if (!logits_out) return;

    /* Final readout: AttnRes + final_norm + lm_head + softcap(30.0) */
    double tl0 = ik_now_s();
    float h_end_n[IK_H], final_mix[IK_H], x_final[IK_H];
    ik_unit_rms(h, h_end_n, IK_H);
    const float *fsrcs[10];
    for (int b = 0; b < n_blocks; b++) fsrcs[b] = blocks[b];
    fsrcs[n_blocks] = h_end_n;
    ik_attn_res_mix(fsrcs, n_blocks + 1, m->final_res_q, 1, final_mix);
    ik_rmsnorm(final_mix, m->final_norm, x_final, IK_H);

#ifdef IK_HAS_NPU
    if (m->npu.enabled && m->lm_head.tile32_va) {
        /* Stream 201024 rows in 2 chunks of 100512 rows (each fits in Q4_NPU_IO_TOTAL!) */
        const uint32_t half_m = IK_VOCAB / 2u; /* 100512 (exact multiple of 32!) */
        const uint32_t half_bytes = (uint32_t)q4_tile32_mat_bytes(half_m, IK_H);
        ik_q4_t lo = m->lm_head; lo.M = (int)half_m;
        ik_q4_t hi = m->lm_head; hi.M = (int)half_m; hi.tile32_va += half_bytes;
        const ik_q4_t *m0[1] = { &lo }; float *y0[1] = { logits_out };
        const ik_q4_t *m1[1] = { &hi }; float *y1[1] = { logits_out + half_m };
        ik_npu_gemv_multi(&m->npu, x_final, IK_H, 1, m0, y0);
        ik_npu_gemv_multi(&m->npu, x_final, IK_H, 1, m1, y1);
    } else
#endif
    {
        ik_gemv_q4_cpu(&m->pool, &m->lm_head, x_final, NULL, logits_out);
    }
    for (int v = 0; v < IK_UNPAD_VOCAB; v++) {
        logits_out[v] = tanhf(logits_out[v] * (1.0f / IK_LOGIT_CAP)) * IK_LOGIT_CAP;
    }
    for (int v = IK_UNPAD_VOCAB; v < IK_VOCAB; v++) logits_out[v] = -1e30f;
    m->t_lm_s += ik_now_s() - tl0;
}

/* ---------------- Model Loader & Main CLI ---------------- */
static int ik_model_load(ik_model_t *m, const char *dir, int nthreads, int cache_mb, int max_seq,
                         int use_npu, const char *skel_dir) {
    memset(m, 0, sizeof(*m));
    m->max_seq = max_seq;
    ik_pool_init(&m->pool, nthreads);

    char path[512];
    snprintf(path, sizeof(path), "%s/inkling2_tok.bin", dir);
    if (ik_tok_load(&m->tok, path) != 0) return -1;
    snprintf(path, sizeof(path), "%s/inkling2_embed_bf16.bin", dir);
    m->fd_embed = open(path, O_RDONLY);
    if (m->fd_embed < 0) { perror("open embed"); return -2; }
    snprintf(path, sizeof(path), "%s/inkling2_dense_q4.bin", dir);
    if (ik_dense_open(&m->dense, path) != 0) return -3;
    snprintf(path, sizeof(path), "%s/inkling2_experts.bin", dir);
    if (ik_ec_init(&m->ec, path, cache_mb) != 0) return -4;

    m->embed_norm  = (const float *)ik_find(&m->dense, "embed_norm.weight");
    m->final_norm  = (const float *)ik_find(&m->dense, "norm.weight");
    m->final_res_q = (const float *)ik_find(&m->dense, "attn_res.output_query");
    m->lm_head     = ik_get_q4(&m->dense, "lm_head", IK_VOCAB, IK_H);

    for (int l = 0; l < IK_LAYERS; l++) {
        ik_layer_t *lw = &m->layers[l];
        lw->is_swa      = ik_is_sliding(l);
        lw->is_boundary = (l % IK_ATTN_BLOCK) == 0;
        lw->is_core     = (l >= IK_CORE_START && l < IK_CORE_END);
        char nm[96];
        if (l > 0) { snprintf(nm, sizeof(nm), "L%d.attn_res_q", l); lw->attn_res_q = (const float *)ik_find(&m->dense, nm); }
        snprintf(nm, sizeof(nm), "L%d.mlp_res_q", l); lw->mlp_res_q = (const float *)ik_find(&m->dense, nm);
        if (lw->is_core) {
            snprintf(nm, sizeof(nm), "L%d.loop_msg_q", l);  lw->loop_msg_q  = (const float *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.loop_down", l);   lw->loop_down   = (const uint16_t *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.loop_gain", l);   lw->loop_gain   = (const uint16_t *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.loop_forget", l); lw->loop_forget = (const uint16_t *)ik_find(&m->dense, nm);
        }
        snprintf(nm, sizeof(nm), "L%d.wq", l);    lw->wq    = ik_get_q4(&m->dense, nm, IK_DQ, IK_H);
        snprintf(nm, sizeof(nm), "L%d.wk", l);    lw->wk    = ik_get_q4(&m->dense, nm, IK_DKV, IK_H);
        snprintf(nm, sizeof(nm), "L%d.wv", l);    lw->wv    = ik_get_q4(&m->dense, nm, IK_DKV, IK_H);
        snprintf(nm, sizeof(nm), "L%d.wr", l);    lw->wr    = ik_get_q4(&m->dense, nm, IK_DR, IK_H);
        snprintf(nm, sizeof(nm), "L%d.wgate", l); lw->wgate = ik_get_q4(&m->dense, nm, IK_DQ, IK_H);
        snprintf(nm, sizeof(nm), "L%d.wo", l);    lw->wo    = ik_get_q4(&m->dense, nm, IK_H, IK_DQ);
        snprintf(nm, sizeof(nm), "L%d.wsink", l); lw->wsink = (const uint16_t *)ik_find(&m->dense, nm);
        if (lw->is_swa) {
            snprintf(nm, sizeof(nm), "L%d.attn_norm", l); lw->attn_norm = (const float *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.k_conv", l);    lw->k_conv    = (const float *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.v_conv", l);    lw->v_conv    = (const float *)ik_find(&m->dense, nm);
        } else {
            snprintf(nm, sizeof(nm), "L%d.q_norm", l);    lw->q_norm    = (const float *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.k_norm", l);    lw->k_norm    = (const float *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.v_norm", l);    lw->v_norm    = (const float *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.k_dconv_w", l); lw->k_dconv_w = (const uint16_t *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.v_dconv_w", l); lw->v_dconv_w = (const uint16_t *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.k_static", l);  lw->k_static  = (const float *)ik_find(&m->dense, nm);
            snprintf(nm, sizeof(nm), "L%d.v_static", l);  lw->v_static  = (const float *)ik_find(&m->dense, nm);
        }
        snprintf(nm, sizeof(nm), "L%d.q_scale", l);   lw->q_scale   = (const float *)ik_find(&m->dense, nm);
        snprintf(nm, sizeof(nm), "L%d.r_scale", l);   lw->r_scale   = (const float *)ik_find(&m->dense, nm);
        snprintf(nm, sizeof(nm), "L%d.rel_proj", l);  lw->rel_proj  = (const float *)ik_find(&m->dense, nm);
        snprintf(nm, sizeof(nm), "L%d.attn_conv", l); lw->attn_conv = (const float *)ik_find(&m->dense, nm);
        snprintf(nm, sizeof(nm), "L%d.mlp_conv", l);  lw->mlp_conv  = (const float *)ik_find(&m->dense, nm);
        snprintf(nm, sizeof(nm), "L%d.mlp_norm", l);  lw->mlp_norm  = (const float *)ik_find(&m->dense, nm);
        snprintf(nm, sizeof(nm), "L%d.router_w", l);  lw->router_w  = (const uint16_t *)ik_find(&m->dense, nm);
        snprintf(nm, sizeof(nm), "L%d.router_b", l);  lw->router_b  = (const float *)ik_find(&m->dense, nm);
    }

    /* Build 48-visit execution schedule & allocate KV caches */
    int v = 0;
    for (int l = 0; l < IK_CORE_START; l++) { m->visit_layer[v] = l; m->visit_pass[v++] = 0; }
    for (int p = 0; p < IK_LOOP_PASSES; p++)
        for (int l = IK_CORE_START; l < IK_CORE_END; l++) { m->visit_layer[v] = l; m->visit_pass[v++] = p; }
    for (int l = IK_CORE_END; l < IK_LAYERS; l++) { m->visit_layer[v] = l; m->visit_pass[v++] = 0; }
    size_t kv_tot = 0;
    for (int i = 0; i < IK_VISITS; i++) {
        int swa = ik_is_sliding(m->visit_layer[i]);
        m->vst[i].is_swa = swa;
        int cap = swa ? IK_SWA_WIN : max_seq;
        m->vst[i].cap = cap;
        size_t nb = (size_t)cap * IK_DKV * sizeof(uint16_t);
        m->vst[i].k_buf = (uint16_t *)calloc(1, nb);
        m->vst[i].v_buf = (uint16_t *)calloc(1, nb);
        kv_tot += 2u * nb;
    }
    fprintf(stderr, "[IK-KV] Allocated 48 visits (40 SWA-1024 + 8 Global max_seq=%d): %.1f MiB\n",
            max_seq, (double)kv_tot / (1024.0 * 1024.0));

#ifdef IK_HAS_NPU
    if (use_npu) {
        if (ik_npu_init(&m->npu, skel_dir) == 0) {
            ik_npu_pack_tile32_mats(m);
        } else {
            fprintf(stderr, "[IK-NPU] Init failed, running on ARM64 CPU\n");
        }
    }
#else
    (void)use_npu; (void)skel_dir;
#endif
    return 0;
}

static void ik_state_reset(ik_model_t *m) {
    if (!m) return;
    for (int i = 0; i < IK_VISITS; i++) {
        memset(m->vst[i].s_k, 0, sizeof(m->vst[i].s_k));
        memset(m->vst[i].s_v, 0, sizeof(m->vst[i].s_v));
        memset(m->vst[i].s_attn, 0, sizeof(m->vst[i].s_attn));
        memset(m->vst[i].s_mlp, 0, sizeof(m->vst[i].s_mlp));
        m->vst[i].len = 0;
    }
    m->pos = 0;
}

static void ik_model_free(ik_model_t *m) {
    if (!m) return;
#ifdef IK_HAS_NPU
    ik_npu_shutdown(&m->npu);
#endif
    ik_pool_destroy(&m->pool);
    for (int i = 0; i < IK_VISITS; i++) {
        free(m->vst[i].k_buf);
        free(m->vst[i].v_buf);
    }
    if (m->ec.fd_direct >= 0) close(m->ec.fd_direct);
    if (m->ec.fd_normal >= 0) close(m->ec.fd_normal);
    free(m->ec.pool_mem);
    free(m->ec.slot_key);
    free(m->ec.slot_lru);
    free(m->ec.key_to_slot);
    free(m->ec.key_freq);
    for (int i = 0; i < IK_TOP_K; i++) free(m->ec.miss_bufs[i]);
    if (m->fd_embed >= 0) close(m->fd_embed);
    if (m->dense.base && m->dense.file_size > 0) munmap(m->dense.base, m->dense.file_size);
    if (m->dense.fd >= 0) close(m->dense.fd);
    free(m->dense.ents);
    free(m->tok.blob);
    free(m->tok.off);
    free(m->tok.len);
    free(m->tok.ht_ids);
    memset(m, 0, sizeof(*m));
    m->fd_embed = m->dense.fd = m->ec.fd_direct = m->ec.fd_normal = -1;
}

#ifndef IK_EMBEDDED
#ifdef IK_HAS_NPU
static double ik_vec_cos(const float *a, const float *b, int n, float *max_err) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float me = 0.0f;
    for (int i = 0; i < n; i++) {
        double da = a[i], db = b[i];
        dot += da * db; na += da * da; nb += db * db;
        float e = fabsf(a[i] - b[i]);
        if (e > me) me = e;
    }
    if (max_err) *max_err = me;
    return dot / (sqrt(na * nb) + 1e-18);
}

static void ik_fill_synth_q4(ik_q4_t *q, int M, int K, uint32_t seed) {
    q->M = M; q->K = K; q->tile32_va = 0;
    size_t nw = (size_t)M * (size_t)(K / 2);
    size_t nsb = (size_t)M * (size_t)(K / IK_GS);
    uint8_t *w = (uint8_t *)malloc(nw);
    uint16_t *s = (uint16_t *)malloc(nsb * sizeof(uint16_t));
    uint16_t *b = (uint16_t *)malloc(nsb * sizeof(uint16_t));
    uint32_t x = seed ^ 0x9e3779b9u;
    for (size_t i = 0; i < nw; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; w[i] = (uint8_t)x; }
    for (size_t i = 0; i < nsb; i++) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        float sv = 0.002f + (float)(x & 255u) * (0.006f / 255.0f);
        float bv = -sv * (7.0f + (float)((x >> 8) & 15u) * 0.1f);
        s[i] = ik_f32_to_bf16(sv);
        b[i] = ik_f32_to_bf16(bv);
    }
    q->w = (const uint32_t *)w; q->s = s; q->b = b;
}

static int ik_selftest_npu(const char *skel_dir, int nthreads) {
    ik_pool_t pool; ik_pool_init(&pool, nthreads);
    ik_npu_t npu;
    if (ik_npu_init(&npu, skel_dir) != 0) {
        fprintf(stderr, "[SELFTEST] NPU init failed!\n");
        return 1;
    }
    /* Allocate 1 real-sized layer (6 Q4 dense mats) + full 201024x2304 lm_head, then pack all 145 Tile32 slots */
    ik_q4_t qm, km, vm, rm, gm, om, lm;
    ik_fill_synth_q4(&qm, IK_DQ, IK_H, 1);
    ik_fill_synth_q4(&km, IK_DKV, IK_H, 2);
    ik_fill_synth_q4(&vm, IK_DKV, IK_H, 3);
    ik_fill_synth_q4(&rm, IK_DR, IK_H, 4);
    ik_fill_synth_q4(&gm, IK_DQ, IK_H, 5);
    ik_fill_synth_q4(&om, IK_H, IK_DQ, 6);
    ik_fill_synth_q4(&lm, IK_VOCAB, IK_H, 7);

    /* Pack full 24-layer dense footprint (144 mats) + 201K lm_head into rpcmem chunks (exact Zero-Cool-Mini VA layout) */
    const size_t CHUNK_SZ = 256ULL * 1024 * 1024;
    ik_q4_t *tpl[6] = { &qm, &km, &vm, &rm, &gm, &om };
    ik_q4_t l_mats[IK_LAYERS][6];
    ik_chunk_t cur; memset(&cur, 0, sizeof(cur));
    int has_cur = 0; size_t cur_pos = 0, total_b = 0;
    double tp0 = ik_now_s();
    for (int l = 0; l < IK_LAYERS; l++) {
        for (int j = 0; j < 6; j++) {
            l_mats[l][j] = *tpl[j];
            size_t need = q4_tile32_mat_bytes((uint32_t)tpl[j]->M, (uint32_t)tpl[j]->K);
            if (!has_cur || cur_pos + need > CHUNK_SZ) {
                if (has_cur) ik_npu_flush_chunk(&npu, &cur);
                if (ik_npu_map_chunk(&npu, CHUNK_SZ, &cur) != 0) return 2;
                has_cur = 1; cur_pos = 0;
            }
            q4_tile32_pack_matrix((const uint8_t *)tpl[j]->w, tpl[j]->s, tpl[j]->b,
                                  (uint32_t)tpl[j]->M, (uint32_t)tpl[j]->K, cur.host + cur_pos);
            l_mats[l][j].tile32_va = cur.dsp_va + (uint32_t)cur_pos;
            cur_pos = (cur_pos + need + 127u) & ~127u;
            total_b += need;
        }
    }
    /* Pack full 201024x2304 lm_head (249.1 MiB) */
    size_t lm_need = q4_tile32_mat_bytes(IK_VOCAB, IK_H);
    if (!has_cur || cur_pos + lm_need > CHUNK_SZ) {
        if (has_cur) ik_npu_flush_chunk(&npu, &cur);
        if (ik_npu_map_chunk(&npu, CHUNK_SZ, &cur) != 0) return 3;
        has_cur = 1; cur_pos = 0;
    }
    q4_tile32_pack_matrix((const uint8_t *)lm.w, lm.s, lm.b, IK_VOCAB, IK_H, cur.host + cur_pos);
    lm.tile32_va = cur.dsp_va + (uint32_t)cur_pos;
    total_b += lm_need;
    ik_npu_flush_chunk(&npu, &cur);
    fprintf(stderr, "[SELFTEST] Mapped 145 Zero-Cool-Mini Tile32 mats (%.1f MiB) across %d rpcmem chunks in %.0f ms\n",
            (double)total_b / (1024.0 * 1024.0), npu.n_chunks, (ik_now_s() - tp0) * 1000.0);

    float xh[IK_H], xo[IK_DQ];
    for (int i = 0; i < IK_H; i++) xh[i] = sinf((float)i * 0.13f) * 0.5f;
    for (int i = 0; i < IK_DQ; i++) xo[i] = cosf((float)i * 0.07f) * 0.5f;
    ik_xq_t xqh, xqo;
    ik_quant_x(xh, IK_H, &xqh);
    ik_quant_x(xo, IK_DQ, &xqo);

    /* 1) Numerical parity: fused 5-mat [Q,K,V,R,Gate], O_proj, and split-2 201K lm_head */
    float yc_q[IK_DQ], yc_k[IK_DKV], yc_v[IK_DKV], yc_r[IK_DR], yc_g[IK_DQ], yc_o[IK_H];
    float yn_q[IK_DQ], yn_k[IK_DKV], yn_v[IK_DKV], yn_r[IK_DR], yn_g[IK_DQ], yn_o[IK_H];
    float *yc_lm = (float *)malloc(IK_VOCAB * sizeof(float));
    float *yn_lm = (float *)malloc(IK_VOCAB * sizeof(float));

    ik_gemv_q4_cpu(&pool, &qm, xh, &xqh, yc_q);
    ik_gemv_q4_cpu(&pool, &km, xh, &xqh, yc_k);
    ik_gemv_q4_cpu(&pool, &vm, xh, &xqh, yc_v);
    ik_gemv_q4_cpu(&pool, &rm, xh, &xqh, yc_r);
    ik_gemv_q4_cpu(&pool, &gm, xh, &xqh, yc_g);
    ik_gemv_q4_cpu(&pool, &om, xo, &xqo, yc_o);
    ik_gemv_q4_cpu(&pool, &lm, xh, &xqh, yc_lm);

    const ik_q4_t *m5[5] = { &l_mats[0][0], &l_mats[0][1], &l_mats[0][2], &l_mats[0][3], &l_mats[0][4] };
    float *y5[5] = { yn_q, yn_k, yn_v, yn_r, yn_g };
    ik_npu_gemv_multi(&npu, xh, IK_H, 5, m5, y5);
    const ik_q4_t *mo1[1] = { &l_mats[0][5] };
    float *yo1[1] = { yn_o };
    ik_npu_gemv_multi(&npu, xo, IK_DQ, 1, mo1, yo1);

    const uint32_t half_m = IK_VOCAB / 2;
    const uint32_t half_bytes = (uint32_t)q4_tile32_mat_bytes(half_m, IK_H);
    ik_q4_t lh0 = lm, lh1 = lm;
    lh0.M = (int)half_m; lh1.M = (int)half_m; lh1.tile32_va = lm.tile32_va + half_bytes;
    const ik_q4_t *ml0[1] = { &lh0 }, *ml1[1] = { &lh1 };
    float *yl0[1] = { yn_lm }, *yl1[1] = { yn_lm + half_m };
    ik_npu_gemv_multi(&npu, xh, IK_H, 1, ml0, yl0);
    ik_npu_gemv_multi(&npu, xh, IK_H, 1, ml1, yl1);

    float me;
    fprintf(stderr, "[SELFTEST] Parity CPU(i8mm) vs Hexagon v79 Tile32 DMA:\n");
    fprintf(stderr, "  q_proj  (3072x2304): cos=%.6f max_err=%.5f\n", ik_vec_cos(yc_q, yn_q, IK_DQ, &me), me);
    fprintf(stderr, "  k_proj  (1024x2304): cos=%.6f max_err=%.5f\n", ik_vec_cos(yc_k, yn_k, IK_DKV, &me), me);
    fprintf(stderr, "  v_proj  (1024x2304): cos=%.6f max_err=%.5f\n", ik_vec_cos(yc_v, yn_v, IK_DKV, &me), me);
    fprintf(stderr, "  r_proj   (384x2304): cos=%.6f max_err=%.5f\n", ik_vec_cos(yc_r, yn_r, IK_DR, &me), me);
    fprintf(stderr, "  gate_p  (3072x2304): cos=%.6f max_err=%.5f\n", ik_vec_cos(yc_g, yn_g, IK_DQ, &me), me);
    fprintf(stderr, "  o_proj  (2304x3072): cos=%.6f max_err=%.5f\n", ik_vec_cos(yc_o, yn_o, IK_H, &me), me);
    fprintf(stderr, "  lm_head(201Kx2304):  cos=%.6f max_err=%.5f\n", ik_vec_cos(yc_lm, yn_lm, IK_VOCAB, &me), me);

    /* 2) Speed benchmark: full 48-visit dense + 1x 201K lm_head (average over 5 tokens) */
    const int ITERS = 5;
    double tc0 = ik_now_s();
    for (int it = 0; it < ITERS; it++) {
        for (int v = 0; v < IK_VISITS; v++) {
            ik_gemv_q4_cpu(&pool, &qm, xh, &xqh, yc_q);
            ik_gemv_q4_cpu(&pool, &km, xh, &xqh, yc_k);
            ik_gemv_q4_cpu(&pool, &vm, xh, &xqh, yc_v);
            ik_gemv_q4_cpu(&pool, &rm, xh, &xqh, yc_r);
            ik_gemv_q4_cpu(&pool, &gm, xh, &xqh, yc_g);
            ik_gemv_q4_cpu(&pool, &om, xo, &xqo, yc_o);
        }
    }
    double cpu_dense_ms = (ik_now_s() - tc0) * 1000.0 / ITERS;

    double tcl0 = ik_now_s();
    for (int it = 0; it < ITERS; it++) ik_gemv_q4_cpu(&pool, &lm, xh, &xqh, yc_lm);
    double cpu_lm_ms = (ik_now_s() - tcl0) * 1000.0 / ITERS;

    double tn0 = ik_now_s();
    for (int it = 0; it < ITERS; it++) {
        for (int v = 0; v < IK_VISITS; v++) {
            int l = (v < 6) ? v : (v < 42 ? 6 + ((v - 6) % 12) : 18 + (v - 42));
            const ik_q4_t *mv5[5] = { &l_mats[l][0], &l_mats[l][1], &l_mats[l][2], &l_mats[l][3], &l_mats[l][4] };
            const ik_q4_t *mvo[1] = { &l_mats[l][5] };
            ik_npu_gemv_multi(&npu, xh, IK_H, 5, mv5, y5);
            ik_npu_gemv_multi(&npu, xo, IK_DQ, 1, mvo, yo1);
        }
    }
    double npu_dense_ms = (ik_now_s() - tn0) * 1000.0 / ITERS;

    double tnl0 = ik_now_s();
    for (int it = 0; it < ITERS; it++) {
        ik_npu_gemv_multi(&npu, xh, IK_H, 1, ml0, yl0);
        ik_npu_gemv_multi(&npu, xh, IK_H, 1, ml1, yl1);
    }
    double npu_lm_ms = (ik_now_s() - tnl0) * 1000.0 / ITERS;

    fprintf(stderr, "[SELFTEST] SM8750 Speed (48-visit dense + 201K lm_head per token):\n");
    fprintf(stderr, "  48-visit dense : CPU=%.2f ms  vs  NPU=%.2f ms (%.2fx)\n", cpu_dense_ms, npu_dense_ms, cpu_dense_ms / npu_dense_ms);
    fprintf(stderr, "  201K lm_head   : CPU=%.2f ms  vs  NPU=%.2f ms (%.2fx)\n", cpu_lm_ms, npu_lm_ms, cpu_lm_ms / npu_lm_ms);
    fprintf(stderr, "  Combined/token : CPU=%.2f ms  vs  NPU=%.2f ms (%.2fx, saves %.2f ms/tok)\n",
            cpu_dense_ms + cpu_lm_ms, npu_dense_ms + npu_lm_ms,
            (cpu_dense_ms + cpu_lm_ms) / (npu_dense_ms + npu_lm_ms),
            (cpu_dense_ms + cpu_lm_ms) - (npu_dense_ms + npu_lm_ms));
    free(yc_lm); free(yn_lm);
    ik_npu_shutdown(&npu);
    return 0;
}
#endif

int main(int argc, char **argv) {
    const char *dir = "./packed-zerocool";
    const char *prompt = "The capital of France is";
    const char *skel_dir = "/data/local/tmp/v15";
    int n_gen = 24, nthreads = 8, cache_mb = 2048, max_seq = 4096, use_npu = 0, chat = 0, selftest_npu = 0;
    int32_t raw_ids[256]; int n_raw = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cache-mb") == 0 && i + 1 < argc) cache_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--skel-dir") == 0 && i + 1 < argc) skel_dir = argv[++i];
        else if (strcmp(argv[i], "--npu") == 0) use_npu = 1;
        else if (strcmp(argv[i], "--chat") == 0) chat = 1;
        else if (strcmp(argv[i], "--selftest-npu") == 0) selftest_npu = 1;
        else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc) {
            char *s = strdup(argv[++i]), *sv = NULL;
            for (char *tk = strtok_r(s, ",", &sv); tk && n_raw < 256; tk = strtok_r(NULL, ",", &sv))
                raw_ids[n_raw++] = atoi(tk);
            free(s);
        }
    }

    if (selftest_npu) {
#ifdef IK_HAS_NPU
        return ik_selftest_npu(skel_dir, nthreads);
#else
        fprintf(stderr, "--selftest-npu requires Android Hexagon NPU build\n");
        return 1;
#endif
    }

    double t0 = ik_now_s();
    ik_model_t m;
    if (ik_model_load(&m, dir, nthreads, cache_mb, max_seq, use_npu, skel_dir) != 0) return 1;
    fprintf(stderr, "Loaded Zero-Cool-Mini (Inkling2Loop) in %.2fs (threads=%d, cache=%dMB, npu=%d)\n",
            ik_now_s() - t0, nthreads, cache_mb,
#ifdef IK_HAS_NPU
            m.npu.enabled
#else
            0
#endif
    );

    int32_t ids[4096];
    int n_ids = 0;
    if (n_raw > 0) {
        for (int i = 0; i < n_raw; i++) ids[n_ids++] = raw_ids[i];
    } else if (chat) {
        /* Inkling2 chat template with reasoning_effort=0 (direct answer) */
        ids[n_ids++] = IK_TOK_BOS;
        ids[n_ids++] = IK_TOK_SYSTEM;
        ids[n_ids++] = IK_TOK_TEXT;
        n_ids += ik_tok_encode(&m.tok, "Thinking effort level: 0", ids + n_ids, 4096 - n_ids);
        ids[n_ids++] = IK_TOK_END_MSG;
        ids[n_ids++] = IK_TOK_USER;
        ids[n_ids++] = IK_TOK_TEXT;
        n_ids += ik_tok_encode(&m.tok, prompt, ids + n_ids, 4096 - n_ids);
        ids[n_ids++] = IK_TOK_END_MSG;
        ids[n_ids++] = IK_TOK_MODEL;
        ids[n_ids++] = IK_TOK_TEXT;
    } else {
        ids[n_ids++] = IK_TOK_BOS;
        n_ids += ik_tok_encode(&m.tok, prompt, ids + n_ids, 4096 - n_ids);
    }

    fprintf(stderr, "Prompt (%d tokens): [", n_ids);
    for (int i = 0; i < n_ids; i++) fprintf(stderr, "%s%d", i ? "," : "", ids[i]);
    fprintf(stderr, "]\n");

    float *logits = (float *)malloc(IK_VOCAB * sizeof(float));
    double tp0 = ik_now_s();
    for (int i = 0; i < n_ids; i++) {
        ik_forward_token(&m, ids[i], (i == n_ids - 1) ? logits : NULL);
    }
    double tp_dt = ik_now_s() - tp0;

    int32_t next_tok = 0;
    float best_v = -1e30f;
    for (int v = 0; v < IK_UNPAD_VOCAB; v++) {
        if (logits[v] > best_v) { best_v = logits[v]; next_tok = v; }
    }
    fprintf(stderr, "Prefill %d tok in %.2fs (%.2f tok/s) | first_tok=%d (logit=%.4f)\n",
            n_ids, tp_dt, n_ids / (tp_dt + 1e-9), next_tok, best_v);

    /* Print top-5 first-token logits for ground-truth verification */
    fprintf(stderr, "  Top-5 logits:");
    int top5[5] = {0};
    for (int k = 0; k < 5; k++) {
        int bi = 0; float bv = -1e30f;
        for (int v = 0; v < IK_UNPAD_VOCAB; v++) {
            int dup = 0;
            for (int j = 0; j < k; j++) if (top5[j] == v) dup = 1;
            if (!dup && logits[v] > bv) { bv = logits[v]; bi = v; }
        }
        top5[k] = bi;
        fprintf(stderr, " %d(%.3f)", bi, bv);
    }
    fprintf(stderr, "\n");

    m.t_dense_s = m.t_attn_s = m.t_moe_io_s = m.t_moe_comp_s = m.t_lm_s = 0.0;
    m.ec.hits = m.ec.misses = 0;
    double td0 = ik_now_s();
    int32_t gen_ids[512];
    int gcnt = 0;
    int32_t cur = next_tok;
    for (int step = 0; step < n_gen; step++) {
        if (gcnt < 512) gen_ids[gcnt++] = cur;
        if (cur >= 0 && cur < m.tok.max_id && m.tok.len[cur] > 0) {
            fwrite(m.tok.blob + m.tok.off[cur], 1, m.tok.len[cur], stdout);
            fflush(stdout);
        }
        if (cur == IK_TOK_EOS || cur == IK_TOK_EOT || cur == IK_TOK_END_MSG) break;
        if (step + 1 >= n_gen) break;
        ik_forward_token(&m, cur, logits);
        best_v = -1e30f; cur = 0;
        for (int v = 0; v < IK_UNPAD_VOCAB; v++) {
            if (logits[v] > best_v) { best_v = logits[v]; cur = v; }
        }
    }
    double td_dt = ik_now_s() - td0;
    int dec_steps = (gcnt > 1) ? (gcnt - 1) : 1;
    printf("\n");
    fprintf(stderr, "=== STATS (%d decode tokens) ===\n", dec_steps);
    fprintf(stderr, "  Decode speed : %.2f tok/s (%.0f ms/tok)\n",
            dec_steps / (td_dt + 1e-9), (td_dt * 1000.0) / dec_steps);
    fprintf(stderr, "  Breakdown/tok: dense=%.1fms attn=%.1fms moe_io=%.1fms moe_comp=%.1fms lm_head=%.1fms\n",
            m.t_dense_s * 1000.0 / dec_steps, m.t_attn_s * 1000.0 / dec_steps,
            m.t_moe_io_s * 1000.0 / dec_steps, m.t_moe_comp_s * 1000.0 / dec_steps,
            m.t_lm_s * 1000.0 / dec_steps);
    fprintf(stderr, "  Expert cache : %llu hits / %llu misses (%.1f%% hit rate)\n",
            (unsigned long long)m.ec.hits, (unsigned long long)m.ec.misses,
            (m.ec.hits + m.ec.misses) ? (100.0 * m.ec.hits / (m.ec.hits + m.ec.misses)) : 0.0);
    fprintf(stderr, "  Gen IDs      : [");
    for (int i = 0; i < gcnt; i++) fprintf(stderr, "%s%d", i ? "," : "", gen_ids[i]);
    fprintf(stderr, "]\n");

    free(logits);
#ifdef IK_HAS_NPU
    ik_npu_shutdown(&m.npu);
#endif
    ik_pool_destroy(&m.pool);
    return 0;
}
#endif /* !IK_EMBEDDED */
