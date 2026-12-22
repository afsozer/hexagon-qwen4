/*
 * Bare-metal C inference engine for Qwen4-35B-A3B-OBLITERATED-oQ4e-mtp
 * Zero SDK, zero llama.cpp, zero root.
 *
 * Targets:
 *   - macOS ARM64 (reference verification + USDOT CPU benchmark)
 *   - Android aarch64 (Honor Magic7 Pro Snapdragon 8 Elite:
 *       Hybrid Hexagon v79 2.11 GHz 6xHVX-128B NPU + 8-core Oryon CPU + UFS 4.0 O_DIRECT)
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#if defined(__ANDROID__) || defined(Q4_LINUX_NPU)
#define Q4_HAS_HEXAGON_NPU 1
#endif

#if defined(__linux__)
#include <limits.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

#include "q4_tile32.h"
#include "qwen4_xor_delta.h"

#ifdef Q4_HAS_HEXAGON_NPU
#include <dlfcn.h>
#include "q4_npu_cmd.h"
#ifdef HEXA_JNI_LIB
#include <jni.h>
#include <android/log.h>
#define HEXA_LOG(fmt, ...) __android_log_print(ANDROID_LOG_INFO, "HexaNative", fmt, ##__VA_ARGS__)
#else
#define HEXA_LOG(fmt, ...) fprintf(stderr, fmt "\n", ##__VA_ARGS__)
#endif
#else
#define HEXA_LOG(fmt, ...) fprintf(stderr, fmt "\n", ##__VA_ARGS__)
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "qwen4_tok.h"
#include "q4_npu_cmd.h"

#ifdef __ANDROID__
static char g_shared_model_dir[256] = "/data/local/tmp/qwen4";
#else
static char g_shared_model_dir[256] = "";
#endif

static void q4_resolve_file(const char *dir, const char *name, char *out, size_t cap) {
    snprintf(out, cap, "%s/%s", dir, name);
    if (access(out, R_OK) == 0) return;
    if (g_shared_model_dir[0] && strcmp(g_shared_model_dir, dir) != 0) {
        char fb[512];
        snprintf(fb, sizeof(fb), "%s/%s", g_shared_model_dir, name);
        if (access(fb, R_OK) == 0) {
            snprintf(out, cap, "%s", fb);
            return;
        }
    }
}

/* ---------------- Model Constants ---------------- */
#define Q4_D             2048
#define Q4_C             4
#define Q4_CD            8192
#define Q4_HC_R          256
#define Q4_LAYERS        40
#define Q4_VOCAB         248320
#define Q4_VOCAB_HALF    124160
#define Q4_EPS           1e-6f

/* Gated DeltaNet */
#define Q4_LA_HK         16
#define Q4_LA_DK         128
#define Q4_LA_HV         32
#define Q4_LA_DV         128
#define Q4_LA_QKV_DIM    8192
#define Q4_LA_Z_DIM      4096

/* Full Attention (QSA) */
#define Q4_FA_HQ         16
#define Q4_FA_HKV        2
#define Q4_FA_HD         256
#define Q4_FA_ROTARY     64
#define Q4_FA_THETA      10000000.0
#define Q4_FA_NUM        10
#define Q4_QSA_HQ        4
#define Q4_QSA_HD        128
#define Q4_QSA_BLOCK     4
#define Q4_QSA_TOPK      512  /* 512 * 4 = 2048 tokens + 0..3 trailing */

/* MoE */
#define Q4_N_EXPERTS     256
#define Q4_TOP_K         8
#define Q4_MOE_INTER     512
#define Q4_EXPERT_PROJ_W 524288
#define Q4_EXPERT_PROJ_S 32768
#define Q4_EXPERT_PROJ_B 32768
#define Q4_EXPERT_ONE    589824
#define Q4_EXPERT_STRIDE 1769472 /* exact 432 * 4096 */

/* PLE / Engram */
#define Q4_PLE_HEADS          16
#define Q4_PLE_HDIM           128
#define Q4_PLE_ROW_BYTES      80
#define Q4_PLE_ROW_BYTES_BF16 256
#define Q4_PLE_TOTAL_ROWS     160003584LL
#define Q4_EMBED_ROW_BYTES      2176
#define Q4_EMBED_ROW_BYTES_BF16 4096

static const char *g_embed_name  = NULL; /* NULL = auto-prefer lossless qwen4_embed_bf16.bin if complete */
static const char *g_engram_name = NULL; /* NULL = auto-prefer lossless qwen4_engram_bf16.bin if complete */

static void q4_resolve_embed_file(const char *dir, char *out, size_t cap) {
    if (g_embed_name && g_embed_name[0]) {
        q4_resolve_file(dir, g_embed_name, out, cap);
        return;
    }
    char cand[512];
    q4_resolve_file(dir, "qwen4_embed_bf16.bin", cand, sizeof(cand));
    struct stat st;
    if (stat(cand, &st) == 0 && access(cand, R_OK) == 0 &&
        (int64_t)st.st_size >= (int64_t)Q4_VOCAB * Q4_EMBED_ROW_BYTES_BF16) {
        snprintf(out, cap, "%s", cand);
        return;
    }
    q4_resolve_file(dir, "qwen4_embed.bin", out, cap);
}

static void q4_resolve_engram_file(const char *dir, char *out, size_t cap) {
    if (g_engram_name && g_engram_name[0]) {
        q4_resolve_file(dir, g_engram_name, out, cap);
        return;
    }
    char cand[512], ck[540];
    q4_resolve_file(dir, "qwen4_engram_bf16.bin", cand, sizeof(cand));
    snprintf(ck, sizeof(ck), "%s.done.json", cand);
    struct stat st;
    if (access(ck, F_OK) != 0 && stat(cand, &st) == 0 && access(cand, R_OK) == 0 &&
        (int64_t)st.st_size >= Q4_PLE_TOTAL_ROWS * Q4_PLE_ROW_BYTES_BF16) {
        snprintf(out, cap, "%s", cand);
        return;
    }
    q4_resolve_file(dir, "qwen4_engram.bin", out, cap);
}

/* ---------------- Fast BF16 & Math Helpers ---------------- */
static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

#if defined(__aarch64__)
/* Fast accurate NEON 4-lane expf (max rel err < 2e-6 on [-80, 20]) */
static inline float32x4_t fast_expq_f32(float32x4_t x) {
    x = vmaxq_f32(x, vdupq_n_f32(-87.0f));
    x = vminq_f32(x, vdupq_n_f32(88.0f));
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.4426950408889634f)));
    int32x4_t k = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(x, kf, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, kf, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(0.00833333f);
    p = vfmaq_f32(vdupq_n_f32(0.04166667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),        p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),        p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),        p, r);
    float32x4_t s = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23));
    return vmulq_f32(p, s);
}
static inline float32x4_t fast_sigmoidq_f32(float32x4_t x) {
    float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, fast_expq_f32(vnegq_f32(x))));
}
static inline float32x4_t fast_siluq_f32(float32x4_t x) {
    return vmulq_f32(x, fast_sigmoidq_f32(x));
}
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static long get_mem_avail_mb(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 4096;
    char line[128];
    long kb = 4096 * 1024;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb / 1024;
#else
    return 16384;
#endif
}

/* ---------------- Persistent Atomic Spin-Barrier CPU Thread Pool ---------------- */
/* Longer bounded spins avoid repeatedly sleeping between short DSP jobs.
 * The pools still park on futexes when the server is idle. */
static int g_ventuno_fast;
#define MAX_CPU_THREADS 8
typedef void (*pool_fn_t)(int tid, int nt, void *ctx);

typedef void (*pool_range_fn_t)(int i0, int i1, int tid, void *ctx);

typedef struct {
    int nt;
    pthread_t th[MAX_CPU_THREADS];
    pool_fn_t fn;
    void *ctx;
    _Atomic uint32_t gen;
    _Atomic uint32_t pending;
    _Atomic uint32_t sleeping;
    _Atomic uint32_t stop;
    _Atomic int active;
} cpu_pool_t;

typedef struct { cpu_pool_t *p; int tid; } pool_arg_t;
static pool_arg_t g_pargs[MAX_CPU_THREADS];

static inline void cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

static inline void futex_wait_u32(_Atomic uint32_t *addr, uint32_t expected) {
#if defined(__linux__)
    syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAIT_PRIVATE, expected, NULL, NULL, 0);
#else
    (void)addr; (void)expected;
    usleep(50);
#endif
}

static inline void futex_wake_all(_Atomic uint32_t *addr) {
#if defined(__linux__)
    syscall(SYS_futex, (uint32_t *)addr, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
#else
    (void)addr;
#endif
}

static inline void cpu_pool_set_active(cpu_pool_t *p, int active) {
    if (!p) return;
    atomic_store_explicit(&p->active, active ? 1 : 0, memory_order_release);
}

static void *cpu_pool_worker(void *arg) {
    pool_arg_t *a = (pool_arg_t *)arg;
    cpu_pool_t *p = a->p;
    int tid = a->tid;
    uint32_t last_gen = 0;
    uint32_t my_bit = 1u << tid;
    for (;;) {
        uint32_t spins = 0;
        uint32_t g;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == last_gen) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
            /* Keep bounded active spin (~20K on Android, ~1.5M on Ventuno) to bridge short DSP IPCs;
             * drop immediately to 500 spins (-> 0% idle CPU) when idle between --serve requests! */
            uint32_t spin_lim = atomic_load_explicit(&p->active, memory_order_relaxed)
                                    ? (g_ventuno_fast ? 1500000u : 20000u)
                                    : 500u;
            if (++spins < spin_lim) {
                cpu_relax();
            } else {
                atomic_fetch_or_explicit(&p->sleeping, my_bit, memory_order_seq_cst);
                if (atomic_load_explicit(&p->gen, memory_order_seq_cst) == last_gen &&
                    !atomic_load_explicit(&p->stop, memory_order_relaxed)) {
                    futex_wait_u32(&p->gen, last_gen);
                }
                atomic_fetch_and_explicit(&p->sleeping, ~my_bit, memory_order_relaxed);
                spins = 0;
            }
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
        last_gen = g;
        p->fn(tid, p->nt, p->ctx);
        atomic_fetch_sub_explicit(&p->pending, 1, memory_order_release);
    }
    return NULL;
}

static void cpu_pool_init(cpu_pool_t *p, int nt) {
    memset(p, 0, sizeof(*p));
    if (nt < 1) nt = 1;
    if (nt > MAX_CPU_THREADS) nt = MAX_CPU_THREADS;
    p->nt = nt;
    atomic_init(&p->gen, 0);
    atomic_init(&p->pending, 0);
    atomic_init(&p->sleeping, 0);
    atomic_init(&p->stop, 0);
    atomic_init(&p->active, 1);
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 4 * 1024 * 1024);
    for (int t = 1; t < nt; t++) {
        g_pargs[t] = (pool_arg_t){ p, t };
        pthread_create(&p->th[t], &attr, cpu_pool_worker, &g_pargs[t]);
    }
    pthread_attr_destroy(&attr);
}

static void cpu_pool_run(cpu_pool_t *p, pool_fn_t fn, void *ctx) {
    if (p->nt <= 1) { fn(0, 1, ctx); return; }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->pending, (uint32_t)(p->nt - 1), memory_order_release);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&p->sleeping, memory_order_seq_cst) != 0) {
        futex_wake_all(&p->gen);
    }
    fn(0, p->nt, ctx);
    uint32_t wspins = 0;
    const uint32_t max_wspin = g_ventuno_fast ? 500000u : 16000u;
    while (atomic_load_explicit(&p->pending, memory_order_acquire) != 0) {
        if (++wspins < max_wspin) cpu_relax();
        else { sched_yield(); wspins = 0; }
    }
}

/* Hybrid 50% static slice + 50% atomic work-stealing range dispatcher (eliminates IRQ straggler tails) */
typedef struct {
    int n_items;
    int static_end;
    int grain;
    _Atomic int next_idx;
    pool_range_fn_t rfn;
    void *rctx;
} pool_steal_ctx_t;

static void cpu_pool_steal_worker(int tid, int nt, void *vctx) {
    pool_steal_ctx_t *c = (pool_steal_ctx_t *)vctx;
    int s0 = (c->static_end * tid) / nt;
    int s1 = (c->static_end * (tid + 1)) / nt;
    if (s1 > s0) c->rfn(s0, s1, tid, c->rctx);
    for (;;) {
        int i0 = atomic_fetch_add_explicit(&c->next_idx, c->grain, memory_order_relaxed);
        if (i0 >= c->n_items) break;
        int i1 = i0 + c->grain;
        if (i1 > c->n_items) i1 = c->n_items;
        c->rfn(i0, i1, tid, c->rctx);
    }
}

static void cpu_pool_run_steal(cpu_pool_t *p, int n_items, int grain, pool_range_fn_t fn, void *ctx) {
    if (n_items <= 0) return;
    if (p->nt <= 1 || n_items <= grain) { fn(0, n_items, 0, ctx); return; }
    if (grain < 1) grain = 1;
    int static_end = n_items / 2;
    pool_steal_ctx_t sc;
    sc.n_items    = n_items;
    sc.static_end = static_end;
    sc.grain      = grain;
    atomic_init(&sc.next_idx, static_end);
    sc.rfn        = fn;
    sc.rctx       = ctx;
    cpu_pool_run(p, cpu_pool_steal_worker, &sc);
}

static void cpu_pool_destroy(cpu_pool_t *p) {
    if (p->nt <= 1) return;
    atomic_store_explicit(&p->stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&p->gen, 1, memory_order_release);
    futex_wake_all(&p->gen);
    for (int t = 1; t < p->nt; t++) pthread_join(p->th[t], NULL);
}

/* ---------------- Hexagon NPU v2.1 Context (Android & Linux aarch64) ---------------- */
#ifdef Q4_HAS_HEXAGON_NPU
#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
#define NPU_MAX_CHUNKS 32

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;
struct remote_rpc_control_unsigned_module { int domain; int enable; };
#define REMOTE_SCALARS_MAKEX(a,m,i,o,ni,no) \
    ((((uint32_t)(a)&7)<<29)|(((uint32_t)(m)&0x1f)<<24)|(((uint32_t)(i)&0xff)<<16)| \
     (((uint32_t)(o)&0xff)<<8)|(((uint32_t)(ni)&0xf)<<4)|((uint32_t)(no)&0xf))
#define REMOTE_SCALARS_MAKE(m,i,o) REMOTE_SCALARS_MAKEX(0,m,i,o,0,0)

typedef struct dspqueue *dspqueue_t;
typedef void (*dspqueue_cb_t)(dspqueue_t, int, void *);

typedef struct {
    uint8_t *host;
    int      fd;
    size_t   size;
    uint32_t dsp_va;
} npu_chunk_t;

typedef struct {
    int enabled;
    int dense_npu;
#ifdef Q4_EXPERIMENTAL_HMX
    uint32_t hmx_mode;
    int hmx_qsa_mask;
#endif
    void *lib;
    remote_handle64 handle;
    dspqueue_t dq;
    uint32_t seq;
    int (*h_invoke)(remote_handle64, uint32_t, remote_arg *);
    int (*h_close)(remote_handle64);
    void *(*rpcmem_alloc)(int, uint32_t, int);
    void (*rpcmem_free)(void *);
    void (*rpcmem_deinit)(void);
    int (*rpcmem_to_fd)(void *);
    int (*fastrpc_mmap)(int, int, void *, int, size_t, int);
    int (*fastrpc_munmap)(int, int, void *, size_t);
    int (*dq_create)(int, uint32_t, uint32_t, uint32_t, dspqueue_cb_t, dspqueue_cb_t, void *, dspqueue_t *);
    int (*dq_export)(dspqueue_t, uint64_t *);
    int (*dq_close)(dspqueue_t);
    int (*dq_write)(dspqueue_t, uint32_t, uint32_t, struct q4_dq_buffer *, uint32_t, const uint8_t *, uint32_t);
    int (*dq_read)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *, uint32_t);
    int (*dq_read_nb)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *);

    /* Small RPC control buffers */
    uint32_t *ctrl_in;
    uint32_t *ctrl_out;

    /* Shared zero-copy I/O scratch (1.25 MB) */
    uint8_t *io_buf;
    int      io_fd;
    uint32_t io_va;

    /* All persistent mapped rpcmem chunks (dense + expert cache + miss buf) */
    npu_chunk_t chunks[NPU_MAX_CHUNKS];
    int n_chunks;
    int last_pwr_mode;
    int io_error;
} npu_ctx_t;

typedef npu_ctx_t q4_npu_t;

static int npu_map_chunk(npu_ctx_t *npu, size_t size, npu_chunk_t *out_c) {
    if (npu->n_chunks >= NPU_MAX_CHUNKS) return -1;
    uint8_t *p = (uint8_t *)npu->rpcmem_alloc(25, 1, (int)size);
    if (!p) return -2;
    int fd = npu->rpcmem_to_fd(p);
    if (fd < 0) { npu->rpcmem_free(p); return -3; }
    if (npu->fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, size, 3) != 0) {
        npu->rpcmem_free(p); return -4;
    }
    npu->ctrl_in[0] = (uint32_t)fd;
    npu->ctrl_in[1] = (uint32_t)size;
    remote_arg pa[2] = { {.buf = {npu->ctrl_in, 16}}, {.buf = {npu->ctrl_out, 16}} };
    int rc = npu->h_invoke(npu->handle, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
    if (rc != 0 || npu->ctrl_out[0] != 0 || npu->ctrl_out[1] == 0) {
        npu->fastrpc_munmap(CDSP_DOMAIN_ID, fd, p, size);
        npu->rpcmem_free(p);
        return -5;
    }
    npu_chunk_t c = { p, fd, size, npu->ctrl_out[1] };
    npu->chunks[npu->n_chunks++] = c;
    if (out_c) *out_c = c;
    return 0;
}

static int npu_unmap_chunk(npu_ctx_t *npu, uint32_t dsp_va) {
    if (!npu || !npu->enabled || !dsp_va) return -1;
    int idx = -1;
    for (int i = 0; i < npu->n_chunks; i++) {
        if (npu->chunks[i].dsp_va == dsp_va) { idx = i; break; }
    }
    if (idx < 0) return -2;
    npu_chunk_t c = npu->chunks[idx];
    npu->ctrl_in[0] = dsp_va;
    npu->ctrl_out[0] = 0xffffffffu;
    remote_arg pa[2] = { {.buf = {npu->ctrl_in, 16}}, {.buf = {npu->ctrl_out, 16}} };
    int rc = npu->h_invoke(npu->handle, REMOTE_SCALARS_MAKE(5, 1, 1), pa);
    if (rc != 0 || npu->ctrl_out[0] != 0u) {
        HEXA_LOG("[NPU] WARN: do_unmap_chunk va=0x%08x failed (rc=%d, out=0x%x)", dsp_va, rc, npu->ctrl_out[0]);
        return -3;
    }
    npu->fastrpc_munmap(CDSP_DOMAIN_ID, c.fd, c.host, c.size);
    npu->rpcmem_free(c.host);
    for (int j = idx + 1; j < npu->n_chunks; j++) npu->chunks[j - 1] = npu->chunks[j];
    npu->n_chunks--;
    memset(&npu->chunks[npu->n_chunks], 0, sizeof(npu_chunk_t));
    return 0;
}

static void npu_dq_submit(npu_ctx_t *npu, q4_npu_cmd_t *cmd,
                          struct q4_dq_buffer *txb, uint32_t n_txb) {
    /* Keep host last_pwr_mode coherent with DSP autonomous wake / HMX auto-restore (qwen4_skel.c:dsp_queue_loop) */
    uint32_t op = cmd->hdr.op;
    if (op != Q4_OP_PWR_VOTE && op != Q4_OP_STOP && op != Q4_OP_NOP) {
        int hmx_auto_wake = ((op >= Q4_OP_Q4_GEMM_LARGE && op <= Q4_OP_HC_COLLAPSE_LARGE) ||
                             (op >= Q4_OP_HMX_FP16_GEMM && op <= Q4_OP_MOE_MACRO_LIST));
        if (npu->last_pwr_mode == (int)Q4_PWR_IDLE || hmx_auto_wake) {
            npu->last_pwr_mode = (int)Q4_PWR_PREFILL_TURBO;
        }
    }
    cmd->hdr.seq = ++npu->seq;
    uint32_t fl = Q4_DQ_PKT_MESSAGE | (n_txb ? Q4_DQ_PKT_BUFFERS : 0u);
    int rc = npu->dq_write(npu->dq, fl, n_txb, n_txb ? txb : NULL, sizeof(*cmd), cmd->raw, Q4_DQ_TIMEOUT_NONE);
    if (rc != 0) {
        npu->io_error = rc;
#ifdef Q4_EXPERIMENTAL_HMX
        if (npu->hmx_mode == Q4_HMX_FP16) {
            HEXA_LOG("[HMX] FastRPC send failed (op=%u, rc=%d)", cmd->hdr.op, rc);
#ifndef HEXA_JNI_LIB
            exit(EXIT_FAILURE);
#endif
        }
#endif
    }
}

static q4_npu_resp_t npu_dq_wait(npu_ctx_t *npu) {
    q4_npu_resp_t resp = {0};
    struct q4_dq_buffer rxb[4];
    uint32_t rfl = 0, rnb = 0, rml = 0;
    int rc = -1;
    if (npu->dq_read_nb) {
        const int spin_lim = g_ventuno_fast ? 200000 : 30000;
        for (int spin = 0; spin < spin_lim; spin++) {
            rc = npu->dq_read_nb(npu->dq, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp);
            if (rc == 0) break;
            cpu_relax();
        }
    }
    if (rc != 0) {
        rc = npu->dq_read(npu->dq, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
    }
    if (rc != 0 || rml != sizeof(resp) || resp.seq != npu->seq) {
        npu->io_error = (rc != 0) ? rc : -1;
        resp.status = -1;
#ifdef Q4_EXPERIMENTAL_HMX
        if (npu->hmx_mode == Q4_HMX_FP16) {
            HEXA_LOG("[HMX] FastRPC response failed (rc=%d, bytes=%u, seq=%u, expected=%u)",
                     rc, rml, resp.seq, npu->seq);
#ifndef HEXA_JNI_LIB
            exit(EXIT_FAILURE);
#endif
        }
#endif
    }
    return resp;
}

static q4_npu_resp_t npu_dq_call(npu_ctx_t *npu, q4_npu_cmd_t *cmd,
                                 struct q4_dq_buffer *txb, uint32_t n_txb) {
    npu_dq_submit(npu, cmd, txb, n_txb);
    return npu_dq_wait(npu);
}

static void npu_flush_chunk_to_dsp(npu_ctx_t *npu, const npu_chunk_t *c) {
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hdr.op = Q4_OP_NOP;
    struct q4_dq_buffer b = { (uint32_t)c->fd, (uint32_t)c->size, 0,
                              Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_call(npu, &cmd, &b, 1);
}

/* Dalga 3A + Swift Dalga 1: Dynamic CDSP power vote (0=idle, 1=Prefill Turbo+, 2..4=Decode HMX-OFF; skips no-op votes) */
static int npu_set_power_mode(q4_npu_t *npu, uint32_t mode) {
    if (!npu || !npu->enabled) return -1;
    if (mode > Q4_PWR_DECODE_ECO) mode = Q4_PWR_DECODE_BALANCED;
    if (npu->last_pwr_mode == (int)mode) return 0;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.pwr.op   = Q4_OP_PWR_VOTE;
    cmd.pwr.mode = mode;
    q4_npu_resp_t resp = npu_dq_call(npu, &cmd, NULL, 0);
    if (resp.status == 0) npu->last_pwr_mode = (int)mode;
    return resp.status;
}

static void q4_npu_set_power(npu_ctx_t *npu, int turbo) {
    uint32_t mode = (turbo <= 0) ? Q4_PWR_IDLE : (uint32_t)turbo;
    (void)npu_set_power_mode(npu, mode);
}

#ifdef __ANDROID__
static char g_npu_skel_dir[512] = "/data/local/tmp";
#else
static char g_npu_skel_dir[512] = "";
#endif

static int npu_init(npu_ctx_t *npu, const char *skel_dir) {
    memset(npu, 0, sizeof(*npu));
    if (skel_dir && skel_dir[0]) {
        char envbuf[1024];
#ifdef __ANDROID__
        snprintf(envbuf, sizeof(envbuf), "%s;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp", skel_dir);
#else
        const char *old_adsp = getenv("ADSP_LIBRARY_PATH");
        if (old_adsp && old_adsp[0])
            snprintf(envbuf, sizeof(envbuf), "%s;%s", skel_dir, old_adsp);
        else
            snprintf(envbuf, sizeof(envbuf), "%s", skel_dir);
#endif
        setenv("ADSP_LIBRARY_PATH", envbuf, 1);
        setenv("DSP_LIBRARY_PATH", envbuf, 1);
    }
#ifdef HEXA_JNI_LIB
    npu->lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!npu->lib) npu->lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
#elif defined(__ANDROID__)
    npu->lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!npu->lib) npu->lib = dlopen("libcdsprpc.so", RTLD_NOW);
#else
    npu->lib = dlopen("libcdsprpc.so.1", RTLD_NOW);
    if (!npu->lib) npu->lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!npu->lib) npu->lib = dlopen("/usr/lib/aarch64-linux-gnu/libcdsprpc.so.1", RTLD_NOW);
#endif
    if (!npu->lib) { HEXA_LOG("NPU dlopen failed: %s", dlerror()); return -1; }
    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(npu->lib, "remote_session_control");
    int (*h_open)(const char *, remote_handle64 *) = dlsym(npu->lib, "remote_handle64_open");
    npu->h_invoke = dlsym(npu->lib, "remote_handle64_invoke");
    npu->h_close = dlsym(npu->lib, "remote_handle64_close");
    void (*rpcmem_init)(void) = dlsym(npu->lib, "rpcmem_init");
    npu->rpcmem_deinit = dlsym(npu->lib, "rpcmem_deinit");
    npu->rpcmem_alloc = dlsym(npu->lib, "rpcmem_alloc");
    npu->rpcmem_free = dlsym(npu->lib, "rpcmem_free");
    npu->rpcmem_to_fd = dlsym(npu->lib, "rpcmem_to_fd");
    npu->fastrpc_mmap = dlsym(npu->lib, "fastrpc_mmap");
    npu->fastrpc_munmap = dlsym(npu->lib, "fastrpc_munmap");
    npu->dq_create = dlsym(npu->lib, "dspqueue_create");
    npu->dq_export = dlsym(npu->lib, "dspqueue_export");
    npu->dq_close = dlsym(npu->lib, "dspqueue_close");
    npu->dq_write = dlsym(npu->lib, "dspqueue_write");
    npu->dq_read = dlsym(npu->lib, "dspqueue_read");
    npu->dq_read_nb = dlsym(npu->lib, "dspqueue_read_noblock");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return -2;
    const char *uri = "file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    if (h_open(uri, &npu->handle) != 0) return -3;

    rpcmem_init();
    npu->ctrl_in  = (uint32_t *)npu->rpcmem_alloc(25, 1, 64);
    npu->ctrl_out = (uint32_t *)npu->rpcmem_alloc(25, 1, 64);
    npu->io_buf   = (uint8_t  *)npu->rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    if (!npu->ctrl_in || !npu->ctrl_out || !npu->io_buf) return -4;
    npu->io_fd = npu->rpcmem_to_fd(npu->io_buf);
    if (npu->fastrpc_mmap(CDSP_DOMAIN_ID, npu->io_fd, npu->io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) return -5;

    uint64_t qid = 0;
    if (npu->dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &npu->dq) != 0) return -6;
    if (npu->dq_export(npu->dq, &qid) != 0) return -7;

    npu->ctrl_in[0] = (uint32_t)(qid & 0xffffffffu);
    npu->ctrl_in[1] = (uint32_t)(qid >> 32);
    npu->ctrl_in[2] = (uint32_t)npu->io_fd;
    npu->ctrl_in[3] = Q4_NPU_IO_TOTAL;
#ifdef Q4_EXPERIMENTAL_HMX
    const char *hmx = getenv("Q4_PREFILL_HMX");
    npu->hmx_mode = Q4_HMX_RUN;
#ifdef Q4_HAS_HEXAGON_NPU
    if (!hmx || !*hmx) npu->hmx_mode = Q4_HMX_FP16;
#endif
    if (hmx && (!strcmp(hmx, "off") || !strcmp(hmx, "0"))) npu->hmx_mode = 0;
    else if (hmx && !strcmp(hmx, "check")) npu->hmx_mode = Q4_HMX_CHECK;
    else if (hmx && !strcmp(hmx, "fp16"))  npu->hmx_mode = Q4_HMX_FP16;
    else if (hmx && (!strcmp(hmx, "exact") || !strcmp(hmx, "on") || !strcmp(hmx, "1"))) npu->hmx_mode = Q4_HMX_RUN;
    npu->ctrl_in[4] = npu->hmx_mode;
    npu->ctrl_out[6] = 0;
#endif
    remote_arg pa[2] = { {.buf = {npu->ctrl_in, 32}}, {.buf = {npu->ctrl_out, 32}} };
    if (npu->h_invoke(npu->handle, REMOTE_SCALARS_MAKE(2, 1, 1), pa) != 0) return -8;
    if (npu->ctrl_out[3] != 0 || npu->ctrl_out[4] == 0) return -9;
    npu->io_va = npu->ctrl_out[4];
#ifdef Q4_EXPERIMENTAL_HMX
    npu->hmx_qsa_mask = npu->ctrl_out[6] == Q4_HMX_QSA_MASK_CAP;
    if (npu->hmx_mode == Q4_HMX_FP16 && !npu->hmx_qsa_mask) {
        fprintf(stderr, "[HMX] DSP library lacks sparse QSA mask support. Using CPU sparse attention. "
                        "Update libqwen4_skel.so from the matching build.\n");
    }
    if (npu->hmx_mode && npu->ctrl_out[5] != npu->hmx_mode) {
        fprintf(stderr, "[HMX] unavailable, using HVX (status=%x)\n", npu->ctrl_out[5]);
        npu->hmx_mode = 0;
    }
#endif
    HEXA_LOG("[NPU] Hexagon DSP v2.5 ready: threads=%u vtcm=%.1fMB pwr=0x%x dq=0x%x io_va=0x%08x (skel=%s)",
             npu->ctrl_out[0], npu->ctrl_out[1] / (1024.0 * 1024.0),
             npu->ctrl_out[2], npu->ctrl_out[3], npu->io_va, skel_dir ? skel_dir : "");
    npu->last_pwr_mode = (int)Q4_PWR_PREFILL_TURBO;
    npu->io_error = 0;
    npu->enabled = 1;
    return 0;
}

static void npu_shutdown(npu_ctx_t *npu) {
    if (!npu->enabled) return;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hdr.op = Q4_OP_STOP;
    npu_dq_call(npu, &cmd, NULL, 0);
    npu->h_invoke(npu->handle, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
    if (npu->dq) npu->dq_close(npu->dq);
    for (int i = 0; i < npu->n_chunks; i++) {
        npu->fastrpc_munmap(CDSP_DOMAIN_ID, npu->chunks[i].fd, npu->chunks[i].host, npu->chunks[i].size);
        npu->rpcmem_free(npu->chunks[i].host);
    }
    npu->fastrpc_munmap(CDSP_DOMAIN_ID, npu->io_fd, npu->io_buf, Q4_NPU_IO_TOTAL);
    npu->rpcmem_free(npu->io_buf);
    npu->rpcmem_free(npu->ctrl_in);
    npu->rpcmem_free(npu->ctrl_out);
    npu->h_close(npu->handle);
    npu->enabled = 0;
}
#else
typedef struct { int enabled; int last_pwr_mode; int io_error; } q4_npu_t;
static inline int npu_set_power_mode(q4_npu_t *npu, uint32_t mode) { (void)npu; (void)mode; return 0; }
#endif

/* ---------------- Quantized Matrix Views ---------------- */
typedef struct {
    const uint32_t *w;
    const uint16_t *s;
    const uint16_t *b;
    uint32_t w_va;  /* 32-bit Hexagon DSP VA (0 if CPU-only) */
    uint32_t s_va;
    uint32_t b_va;
    int out_dim;
    int in_dim;
    int bits;       /* 4, 6, or 8 */
    int group_size; /* 32, 64, or 128 */
    uint32_t tile32_va; /* non-zero if packed in-place in 32-row lane-parallel tile32 layout */
} qmat_t;

/* ---------------- Dense Binary Loader (CPU mmap OR Zero-Copy NPU Chunked rpcmem) ---------------- */
typedef struct {
    char name[144];
    uint64_t offset;
    uint64_t size;
    uint8_t *host_ptr;
    uint32_t dsp_va;
    uint8_t  is_tile32;
} dense_ent_t;

/* Dalga 1: 100% Mathematically Lossless Cauchy-Schwarz Hierarchical lm_head sidecar ("Q4LMCS01") */
typedef struct {
    int loaded;
    int fd;
    uint8_t *base;
    size_t file_size;
    uint32_t n_hot;
    uint32_t n_tail;
    uint32_t n_clusters;
    uint32_t dim;
    const int32_t  *hot_ids;   /* [n_hot] original vocab IDs for NPU hot rows 0..n_hot-1 */
    const uint16_t *mu_bf16;   /* [n_clusters, dim] BF16 cluster centroids */
    const float    *radii;     /* [n_clusters] exact max L2 radius + safety eps */
    const uint32_t *offs;      /* [n_clusters + 1] CSR offsets into tail */
    const int32_t  *tok_ids;   /* [n_tail] original vocab IDs in cluster order */
    const uint8_t  *wq_q6s;    /* [n_tail, 1536] Q6S (repack_q6s_row) packed tail weights */
    const uint16_t *sb;        /* [n_tail, 32] BF16 scales */
    const uint16_t *bb;        /* [n_tail, 32] BF16 biases */
    uint64_t calls, clusters_eval, clusters_total, rows_eval;
} q4_lm_cs_t;

typedef struct {
    int fd;
    uint8_t *base;      /* non-NULL only in mmap fallback mode */
    size_t file_size;
    dense_ent_t *ents;
    int n_ents;
    uint8_t *cpu_arena; /* malloc'd arena for tiny BF16/norm/router tensors in NPU mode */
    /* F1b Row-Split + Shortlist-Permuted Planar 6-bit LM Head:
     *   - lm_head_lo  (NPU rpcmem): rows 0 .. 124159 (or 0..65535 when Q4LMCS01 loaded!)
     *   - lm_head_hi  (NPU rpcmem): rows 124160 .. npu_rows-1 (remainder of NPU slice)
     *   - lm_head_cpu (64-bit Host-RAM Q6S 4+2 bit): rows npu_rows .. 248319 */
    int lm_head_npu_split;
    int lm_permuted;
    int lm_shortlist_n;
    int lm_shortlist_npu;  /* prefix rows of shortlist in lm_head_lo (NPU Q6P) */
    int lm_shortlist_cpu;  /* prefix rows of shortlist in lm_head_cpu (CPU Q6S) */
    int32_t *lm_perm;      /* [Q4_VOCAB]: physical row -> original vocab ID */
    int32_t *lm_inv_perm;  /* [Q4_VOCAB]: original vocab ID -> physical row */
    qmat_t lm_head_hi;
    qmat_t lm_head_lo;
    uint8_t *lm_cpu_buf;
    qmat_t lm_head_cpu;
    int lm_cpu_row_base;
    int lm_tile32_enabled;
    q4_lm_cs_t lm_cs;
    int missing_tensors;
} dense_file_t;

/* Dalga 1 shared runtime controls & telemetry (used across engine, batch, and serve) */
static int      g_q4_perf_profile = 1;         /* 0=Serin, 1=Dengeli, 2=Turbo */
static int      g_q4_thermal_status = 0;       /* 0..6 Android PowerManager */
static float    g_q4_battery_c = 0.0f;
static int      g_q4_thermal_headroom_pct = 100;
static size_t   g_q4_init_extra_reserve_mb = 0;
static uint64_t g_engram_cache_hits = 0, g_engram_cache_lookups = 0;
static int      g_q4_wave2_npu_offload = 1;    /* runtime toggle; env Q4_WAVE2_NPU_OFFLOAD=0 disables */

#if defined(Q4_LINUX_NPU)
static int g_lm_split_pct = 55; /* % of lm_head rows on Hexagon v75 (55/45 legacy; 80/20 with Q6_TILE32_DMA!) */
#else
static int g_lm_split_pct = 50; /* % of lm_head rows on Hexagon v79 (50% = 1 rpcmem chunk + 50% Oryon Q6S!) */
#endif
static int g_lm_split_user = 0;
static int g_spec_p = 2;        /* F2a-2: x_proxy speculative UFS prefetch width (0..4, SM8750 warm+cold optimum = 2) */
static int g_t2_npu_mode = 0;   /* 0=in-place CPU Tier-2 (fastest on Ventuno Q), 1..3=experimental Wave-2 NPU miss_buf staging */
static int g_moe_active_k = Q4_TOP_K; /* active routed MoE experts per token (1..8, e.g. --top-k 4) */
static int g_moe_eq4 = 0;             /* EMNLP 2026 Eq. 4 per-token rescaling: top_r(p) / top_8(p).sum() (--eq4) */
static float g_moe_router_bias = 0.0f;/* Cache-aware router logit bonus for RAM-resident experts (--router-bias) */
static float g_moe_nucleus_p = 1.0f;  /* 1.0f = 100% lossless top-8; <1.0f prunes only low-weight cold UFS tail misses */
static float g_moe_cold_min_w = 0.0f; /* min normalized weight for cold UFS tail experts when nucleus < 1.0f */
static float g_base_moe_nucleus_p = 1.0f;
static float g_base_moe_cold_min_w = 0.0f;
static uint64_t g_moe_nucleus_skipped = 0;
static int g_q4_no_self_spec = 0;     /* Q4_NO_SELF_SPEC=1 disables Tier-1-only self-speculation */
static int g_ec_prewarm = 0;          /* Pre-warm Tier-1 NPU cache from qwen4_hot_experts.bin (--prewarm) */
static int g_ec_save_hot = 0;         /* Persist/merge expert frequency table to qwen4_hot_experts.bin (--save-hot) */
static int g_auto_think_tools = -1;   /* Auto-enable think on tool-calling turns (-1=auto when top_k<8, 1=on, 0=off) */
#ifdef Q4_HAS_HEXAGON_NPU
static int g_q4v_use_npu = 1;         /* Offload Qwen4-VL 27-layer ViT Q8 GEMMs to Hexagon NPU (--cpu-vision disables) */
static int g_q4v_npu_pct = 72;        /* Dual-Chip ViT token share sent to NPU (72% NPU + 28% 4xA78C CPU; 100=NPU-only) */
static npu_ctx_t *g_q4v_npu = NULL;
static void      *g_q4v_ec  = NULL;   /* expert_cache_t* (reuses idle 15 MiB ec->miss_buf, 0 extra rpcmem!) */
#endif

static int pread_full(int fd, void *dst, size_t len, off_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, p + done, len - done, off + (off_t)done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int dense_parse_header(dense_file_t *df, const char *path) {
    memset(df, 0, sizeof(*df));
    df->lm_cs.fd = -1;
    df->fd = open(path, O_RDONLY);
    if (df->fd < 0) { perror("open dense"); return -1; }
    struct stat st;
    if (fstat(df->fd, &st) != 0) return -2;
    df->file_size = (size_t)st.st_size;

    uint8_t hdr[16];
    if (pread_full(df->fd, hdr, 16, 0) != 0) return -3;
    if (memcmp(hdr, "Q4DENSE1", 8) != 0) { fprintf(stderr, "bad dense magic\n"); return -4; }
    uint64_t hlen = 0;
    memcpy(&hlen, hdr + 8, 8);
    char *js = (char *)malloc((size_t)hlen + 1);
    if (!js || pread_full(df->fd, js, (size_t)hlen, 16) != 0) { free(js); return -5; }
    js[hlen] = 0;

    int cap = 2500;
    df->ents = (dense_ent_t *)calloc((size_t)cap, sizeof(dense_ent_t));
    df->n_ents = 0;

    const char *p = js, *end = js + hlen;
    while (p < end) {
        const char *nk = strstr(p, "\"name\":\"");
        if (!nk || nk >= end) break;
        nk += 8;
        const char *nq = strchr(nk, '"');
        if (!nq) break;
        const char *ok = strstr(nq, "\"offset\":");
        const char *sk = strstr(ok, "\"size\":");
        if (!ok || !sk) break;
        if (df->n_ents >= cap) {
            cap *= 2;
            df->ents = (dense_ent_t *)realloc(df->ents, (size_t)cap * sizeof(dense_ent_t));
        }
        dense_ent_t *e = &df->ents[df->n_ents++];
        memset(e, 0, sizeof(*e));
        size_t nl = (size_t)(nq - nk);
        if (nl >= sizeof(e->name)) nl = sizeof(e->name) - 1;
        memcpy(e->name, nk, nl);
        e->name[nl] = 0;
        e->offset = strtoull(ok + 9, NULL, 10);
        e->size = strtoull(sk + 7, NULL, 10);
        p = sk + 7;
    }
    free(js);
    return 0;
}

static int dense_find_idx_opt(const dense_file_t *df, const char *name) {
    int lo = 0, hi = df->n_ents - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        int c = strcmp(df->ents[mid].name, name);
        if (c == 0) return mid;
        if (c < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

static int dense_find_idx(const dense_file_t *df, const char *name) {
    int idx = dense_find_idx_opt(df, name);
    if (idx < 0) {
        ((dense_file_t *)df)->missing_tensors++;
        HEXA_LOG("FATAL: missing tensor '%s'", name);
#ifndef HEXA_JNI_LIB
        exit(1);
#endif
    }
    return idx;
}

static int dense_load_mmap(dense_file_t *df, const char *path) {
    if (dense_parse_header(df, path) != 0) return -1;
    df->base = (uint8_t *)mmap(NULL, df->file_size, PROT_READ, MAP_PRIVATE, df->fd, 0);
    if (df->base == MAP_FAILED) { perror("mmap dense"); return -2; }
    for (int i = 0; i < df->n_ents; i++) {
        df->ents[i].host_ptr = df->base + df->ents[i].offset;
        df->ents[i].dsp_va = 0;
    }
    return 0;
}

/* ---------------- F1b: Split 4-bit+2-bit (Q6S) ARMv8.4 NEON LM Head Tail ---------------- */
/* Repack one 2048-dim 6-bit g64 row (384 uint32 = 1536B) into Q6S (32 groups x 48B = 1536B):
 *   dg[0..15]  = (u[i] & 0xf) | ((u[16+i] & 0xf) << 4)
 *   dg[16..31] = (u[32+i] & 0xf) | ((u[48+i] & 0xf) << 4)
 *   dg[32..47] = hi2(u[i]) | (hi2(u[16+i]) << 2) | (hi2(u[32+i]) << 4) | (hi2(u[48+i]) << 6) */
static inline void repack_q6s_row(const uint32_t *src_row, uint8_t *dst_row) {
    uint8_t u[64];
    for (int g = 0; g < 32; g++) {
        const uint32_t *wg = src_row + g * 12;
        for (int k = 0; k < 4; k++) {
            uint32_t w0 = wg[3 * k + 0], w1 = wg[3 * k + 1], w2 = wg[3 * k + 2];
            uint8_t *uk = u + k * 16;
            uk[0]  = (uint8_t)( w0        & 63u); uk[1]  = (uint8_t)((w0 >>  6) & 63u);
            uk[2]  = (uint8_t)((w0 >> 12) & 63u); uk[3]  = (uint8_t)((w0 >> 18) & 63u);
            uk[4]  = (uint8_t)((w0 >> 24) & 63u); uk[5]  = (uint8_t)(((w0 >> 30) | (w1 << 2)) & 63u);
            uk[6]  = (uint8_t)((w1 >>  4) & 63u); uk[7]  = (uint8_t)((w1 >> 10) & 63u);
            uk[8]  = (uint8_t)((w1 >> 16) & 63u); uk[9]  = (uint8_t)((w1 >> 22) & 63u);
            uk[10] = (uint8_t)(((w1 >> 28) | (w2 << 4)) & 63u); uk[11] = (uint8_t)((w2 >>  2) & 63u);
            uk[12] = (uint8_t)((w2 >>  8) & 63u); uk[13] = (uint8_t)((w2 >> 14) & 63u);
            uk[14] = (uint8_t)((w2 >> 20) & 63u); uk[15] = (uint8_t)((w2 >> 26) & 63u);
        }
        uint8_t *dg = dst_row + g * 48;
        for (int i = 0; i < 16; i++) {
            uint8_t a = u[i], b = u[16 + i], c = u[32 + i], d = u[48 + i];
            dg[i]      = (uint8_t)((a & 0x0fu) | ((b & 0x0fu) << 4));
            dg[16 + i] = (uint8_t)((c & 0x0fu) | ((d & 0x0fu) << 4));
            dg[32 + i] = (uint8_t)(((a >> 4) & 3u) | (((b >> 4) & 3u) << 2) |
                                   (((c >> 4) & 3u) << 4) | (((d >> 4) & 3u) << 6));
        }
    }
}

static inline void repack_q6p_row(const uint32_t *src_row, uint32_t *dst_row) {
    for (int ch = 0; ch < 4; ch++) {
        const uint32_t *sb = src_row + ch * 96;
        uint32_t *db = dst_row + ch * 96;
        for (int j = 0; j < 32; j++) {
            db[0  + j] = sb[3 * j + 0];
            db[32 + j] = sb[3 * j + 1];
            db[64 + j] = sb[3 * j + 2];
        }
    }
}

static void q4_lm_cs_free(dense_file_t *df) {
    if (!df) return;
    q4_lm_cs_t *cs = &df->lm_cs;
    if (cs->base && cs->base != MAP_FAILED) munmap(cs->base, cs->file_size);
    if (cs->fd >= 0 && cs->loaded) close(cs->fd);
    memset(cs, 0, sizeof(*cs));
    cs->fd = -1;
}

static int q4_lm_cs_load(q4_lm_cs_t *cs, const char *path) {
    memset(cs, 0, sizeof(*cs));
    cs->fd = -1;
    if (!path || !path[0]) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) { close(fd); return -2; }
    size_t fsz = (size_t)st.st_size;
    uint8_t *base = (uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return -3; }
    if (memcmp(base, "Q4LMCS01", 8) != 0) { munmap(base, fsz); close(fd); return -4; }
    uint32_t hdr[6];
    memcpy(hdr, base + 8, 24);
    uint32_t n_hot = hdr[0], n_tail = hdr[1], n_cl = hdr[2], dim = hdr[3], bits = hdr[4], gs = hdr[5];
    if (dim != (uint32_t)Q4_D || bits != 6u || gs != 64u ||
        n_hot < 1024u || (n_hot & 31u) != 0u || n_hot > (uint32_t)Q4_VOCAB_HALF ||
        n_hot + n_tail != (uint32_t)Q4_VOCAB || n_cl == 0u || n_cl > 2048u) {
        munmap(base, fsz); close(fd); return -5;
    }
    size_t pos = 64u;
    #define Q4_CS_ALIGN(SZ_) do { pos = (pos + 63u) & ~63u; if (pos + (SZ_) > fsz) { munmap(base, fsz); close(fd); return -6; } } while (0)
    size_t sz_hot = (size_t)n_hot * 4u;
    Q4_CS_ALIGN(sz_hot); cs->hot_ids = (const int32_t  *)(base + pos); pos += sz_hot;
    size_t sz_mu  = (size_t)n_cl * (size_t)dim * 2u;
    Q4_CS_ALIGN(sz_mu);  cs->mu_bf16 = (const uint16_t *)(base + pos); pos += sz_mu;
    size_t sz_rad = (size_t)n_cl * 4u;
    Q4_CS_ALIGN(sz_rad); cs->radii   = (const float    *)(base + pos); pos += sz_rad;
    size_t sz_off = (size_t)(n_cl + 1u) * 4u;
    Q4_CS_ALIGN(sz_off); cs->offs    = (const uint32_t *)(base + pos); pos += sz_off;
    size_t sz_tid = (size_t)n_tail * 4u;
    Q4_CS_ALIGN(sz_tid); cs->tok_ids = (const int32_t  *)(base + pos); pos += sz_tid;
    size_t sz_wq  = (size_t)n_tail * 1536u;
    Q4_CS_ALIGN(sz_wq);  cs->wq_q6s  = (const uint8_t  *)(base + pos); pos += sz_wq;
    size_t sz_sb  = (size_t)n_tail * 32u * 2u;
    Q4_CS_ALIGN(sz_sb);  cs->sb      = (const uint16_t *)(base + pos); pos += sz_sb;
    Q4_CS_ALIGN(sz_sb);  cs->bb      = (const uint16_t *)(base + pos); pos += sz_sb;
    #undef Q4_CS_ALIGN
    if (cs->offs[0] != 0u || cs->offs[n_cl] != n_tail) {
        munmap(base, fsz); close(fd); return -7;
    }
    cs->fd         = fd;
    cs->base       = base;
    cs->file_size  = fsz;
    cs->n_hot      = n_hot;
    cs->n_tail     = n_tail;
    cs->n_clusters = n_cl;
    cs->dim        = dim;
    cs->loaded     = 1;
    return 0;
}

#ifdef Q4_HAS_HEXAGON_NPU
static int load_lm_permutation(dense_file_t *df, const char *dir, int npu_rows, int cpu_rows) {
    int32_t *short_ids = NULL;
    uint32_t v_short = 0;
    char p[512];

    /* 1. Try standalone 256 KB qwen4_shortlist.bin */
    snprintf(p, sizeof(p), "%s/qwen4_shortlist.bin", dir);
    int fd = open(p, O_RDONLY);
    if (fd >= 0) {
        uint8_t hdr[12];
        if (pread_full(fd, hdr, 12, 0) == 0 && memcmp(hdr, "Q4SL0001", 8) == 0) {
            memcpy(&v_short, hdr + 8, 4);
            if (v_short >= 1024u && v_short <= (uint32_t)Q4_VOCAB_HALF) {
                short_ids = (int32_t *)malloc((size_t)v_short * sizeof(int32_t));
                if (!short_ids || pread_full(fd, short_ids, (size_t)v_short * 4u, 12) != 0) {
                    free(short_ids); short_ids = NULL; v_short = 0;
                }
            }
        }
        close(fd);
    }

    /* 2. Backward-compat fallback: read ONLY the 256 KB ID map from legacy qwen4_mtp_head.bin (0 MB rpcmem!) */
    if (!short_ids) {
        snprintf(p, sizeof(p), "%s/qwen4_mtp_head.bin", dir);
        fd = open(p, O_RDONLY);
        if (fd >= 0) {
            uint8_t hbuf[64];
            if (pread_full(fd, hbuf, 64, 0) == 0 && memcmp(hbuf, "Q4MHEAD1", 8) == 0) {
                uint32_t vs = 0, map_off = 0;
                memcpy(&vs, hbuf + 8, 4);
                memcpy(&map_off, hbuf + 28, 4);
                if (vs >= 1024u && vs <= (uint32_t)Q4_VOCAB_HALF) {
                    short_ids = (int32_t *)malloc((size_t)vs * sizeof(int32_t));
                    if (short_ids && pread_full(fd, short_ids, (size_t)vs * 4u, (off_t)map_off) == 0) {
                        v_short = vs;
                    } else {
                        free(short_ids); short_ids = NULL;
                    }
                }
            }
            close(fd);
        }
    }

    if (!short_ids || v_short == 0) return 0;

    uint8_t *seen = (uint8_t *)calloc(Q4_VOCAB, 1);
    int32_t *perm = (int32_t *)malloc(Q4_VOCAB * sizeof(int32_t));
    int32_t *inv  = (int32_t *)malloc(Q4_VOCAB * sizeof(int32_t));
    if (!seen || !perm || !inv) { free(short_ids); free(seen); free(perm); free(inv); return 0; }

    int draft_pct = 55;
    {
        const char *ev = getenv("Q4_DRAFT_NPU_PCT");
        if (ev) draft_pct = atoi(ev);
        if (draft_pct < 40) draft_pct = 40;
        if (draft_pct > 100) draft_pct = 100;
    }
    int sl_npu = (int)v_short;
    int sl_cpu = 0;
    if (cpu_rows > 0 && draft_pct < 100) {
        sl_npu = (((int)v_short * draft_pct / 100) + 63) & ~63;
        if (sl_npu < 1024) sl_npu = 1024;
        if (sl_npu > (int)v_short) sl_npu = (int)v_short;
        sl_cpu = (int)v_short - sl_npu;
        if (sl_cpu > cpu_rows) {
            sl_cpu = cpu_rows & ~63;
            sl_npu = (int)v_short - sl_cpu;
        }
    }

    int valid = 1;
    for (int i = 0; i < (int)v_short; i++) {
        int32_t v = short_ids[i];
        if (v < 0 || v >= Q4_VOCAB || seen[v]) { valid = 0; break; }
        seen[v] = 1;
        int phys = (i < sl_npu) ? i : (npu_rows + (i - sl_npu));
        perm[phys] = v;
        inv[v]     = phys;
    }
    if (!valid) {
        free(short_ids); free(seen); free(perm); free(inv);
        return 0;
    }
    int pos = sl_npu;
    for (int v = 0; v < Q4_VOCAB; v++) {
        if (!seen[v]) {
            if (pos == npu_rows) pos = npu_rows + sl_cpu;
            perm[pos] = v;
            inv[v]    = pos;
            pos++;
        }
    }
    free(short_ids);
    free(seen);
    df->lm_perm          = perm;
    df->lm_inv_perm      = inv;
    df->lm_shortlist_n   = (int)v_short;
    df->lm_shortlist_npu = sl_npu;
    df->lm_shortlist_cpu = sl_cpu;
    df->lm_permuted      = 1;
    return 1;
}

typedef struct {
    const uint8_t *stage_w, *stage_s, *stage_b;
    int v0, cnt;
    const int32_t *inv_perm;
    int lo_rows, npu_rows;
    uint8_t *lo_w, *lo_s, *lo_b;
    uint8_t *hi_w, *hi_s, *hi_b;
    uint8_t *cpu_w, *cpu_s, *cpu_b;
    int q6_tile32;
} lm_scatter_repack_t;

static void lm_scatter_repack_worker(int tid, int nt, void *vctx) {
    const lm_scatter_repack_t *c = (const lm_scatter_repack_t *)vctx;
    int i0 = (c->cnt * tid) / nt;
    int i1 = (c->cnt * (tid + 1)) / nt;
    for (int i = i0; i < i1; i++) {
        int v = c->v0 + i;
        int r = c->inv_perm ? c->inv_perm[v] : v;
        const uint32_t *sw = (const uint32_t *)(c->stage_w + (size_t)i * 1536u);
        const uint8_t  *ss = c->stage_s + (size_t)i * 64u;
        const uint8_t  *sb = c->stage_b + (size_t)i * 64u;
        if (r < c->lo_rows) {
            if (c->q6_tile32) {
                uint8_t *td = c->lo_w + (size_t)(r >> 5) * 32u * Q6_T32_GRP_BYTES;
                q6_tile32_pack_row(sw, (const uint16_t *)ss, (const uint16_t *)sb, Q4_D, (uint32_t)(r & 31), td);
            } else {
                repack_q6p_row(sw, (uint32_t *)(c->lo_w + (size_t)r * 1536u));
                memcpy(c->lo_s + (size_t)r * 64u, ss, 64u);
                memcpy(c->lo_b + (size_t)r * 64u, sb, 64u);
            }
        } else if (r < c->npu_rows) {
            int lr = r - c->lo_rows;
            if (c->q6_tile32) {
                uint8_t *td = c->hi_w + (size_t)(lr >> 5) * 32u * Q6_T32_GRP_BYTES;
                q6_tile32_pack_row(sw, (const uint16_t *)ss, (const uint16_t *)sb, Q4_D, (uint32_t)(lr & 31), td);
            } else {
                repack_q6p_row(sw, (uint32_t *)(c->hi_w + (size_t)lr * 1536u));
                memcpy(c->hi_s + (size_t)lr * 64u, ss, 64u);
                memcpy(c->hi_b + (size_t)lr * 64u, sb, 64u);
            }
        } else if (c->cpu_w) {
            int lr = r - c->npu_rows;
            repack_q6s_row(sw, c->cpu_w + (size_t)lr * 1536u);
            memcpy(c->cpu_s + (size_t)lr * 64u, ss, 64u);
            memcpy(c->cpu_b + (size_t)lr * 64u, sb, 64u);
        }
    }
}

typedef struct {
    const uint8_t  *W;
    const uint16_t *S;
    const uint16_t *B;
    uint32_t M, K;
    uint8_t *dst;
} t32_pack_ctx_t;

static void t32_pack_worker(int tid, int nt, void *vctx) {
    const t32_pack_ctx_t *c = (const t32_pack_ctx_t *)vctx;
    const uint32_t n_tiles = c->M >> 5;
    const uint32_t ng = c->K >> 6;
    const size_t row_w_stride = (size_t)(c->K >> 1);
    const size_t row_sb_stride = (size_t)ng;
    const uint32_t t0 = (n_tiles * (uint32_t)tid) / (uint32_t)nt;
    const uint32_t t1 = (n_tiles * (uint32_t)(tid + 1)) / (uint32_t)nt;
    for (uint32_t t = t0; t < t1; t++) {
        const uint32_t row0 = t << 5;
        for (uint32_t g = 0; g < ng; g++) {
            uint8_t *grp = c->dst + ((size_t)t * ng + g) * Q4_T32_GRP_BYTES;
            uint16_t *sb_out = (uint16_t *)(grp + Q4_T32_W_PER_GRP);
            for (uint32_t r = 0; r < 32u; r++) {
                const uint32_t row = row0 + r;
                const uint8_t *w_src = c->W + (size_t)row * row_w_stride + (size_t)g * 32u;
                for (uint32_t p = 0; p < 8u; p++) {
                    uint8_t *w_dst = grp + (size_t)p * 128u + (size_t)r * 4u;
                    const uint8_t *src4 = w_src + (size_t)p * 4u;
                    w_dst[0] = src4[0]; w_dst[1] = src4[1];
                    w_dst[2] = src4[2]; w_dst[3] = src4[3];
                }
                sb_out[r]       = c->S[(size_t)row * row_sb_stride + g];
                sb_out[32u + r] = c->B[(size_t)row * row_sb_stride + g];
            }
        }
    }
}

static int match_tile32_dense_shape(const char *wname, uint32_t *out_M, uint32_t *out_K) {
    static const struct { const char *suf; uint32_t M, K; } specs[] = {
        { ".in_proj_qkv.weight",           8192u, 2048u },
        { ".in_proj_z.weight",             4096u, 2048u },
        { ".out_proj.weight",              2048u, 4096u },
        { ".q_proj.weight",                8192u, 2048u },
        { ".o_proj.weight",                2048u, 4096u },
        { ".input_mix_weight_down.weight",  256u, 8192u },
        { ".input_mix_weight_up.weight",   8192u,  256u },
    };
    const size_t nlen = strlen(wname);
    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); i++) {
        const size_t slen = strlen(specs[i].suf);
        if (nlen >= slen && strcmp(wname + nlen - slen, specs[i].suf) == 0) {
            *out_M = specs[i].M;
            *out_K = specs[i].K;
            return 1;
        }
    }
    return 0;
}

static int is_npu_dense_tensor(const char *name, int direct_fp16) {
    if (strstr(name, "index_qk_proj.") || strstr(name, "mlp.gate.weight")) return direct_fp16;
    if (strstr(name, "lm_head.")) return 0;      /* handled separately as 2-half planar 6-bit */
    if (strstr(name, "in_proj_qkv.") || strstr(name, "in_proj_z.") ||
        strstr(name, "in_proj_a.")   || strstr(name, "in_proj_b.") ||
        strstr(name, "out_proj.")    || strstr(name, "q_proj.")    ||
        strstr(name, "k_proj.")      || strstr(name, "v_proj.")    ||
        strstr(name, "o_proj.")      || strstr(name, "input_mix_weight_") ||
        strstr(name, "block_inject_weight.") || strstr(name, "shared_expert.") ||
        strstr(name, "hc_norm.weight") ||
        strstr(name, "key_proj.")    || strstr(name, "value_proj.")) {
        return 1;
    }
    return 0;
}

static int dense_load_npu(dense_file_t *df, const char *dir, const char *path, npu_ctx_t *npu, cpu_pool_t *pool, int reserve_mb) {
    if (dense_parse_header(df, path) != 0) return -1;

    int direct_fp16 = 0;
#ifdef Q4_EXPERIMENTAL_HMX
    direct_fp16 = npu->hmx_mode == Q4_HMX_FP16;
#endif

    /* 1. Load small CPU tensors (norms, conv1d, A_log, router BF16, QSA indexers, PLE metadata = ~57 MB) into malloc */
    size_t cpu_total = 0;
    for (int i = 0; i < df->n_ents; i++) {
        const char *nm = df->ents[i].name;
        if (strstr(nm, "lm_head.") || is_npu_dense_tensor(nm, direct_fp16)) continue;
        cpu_total += (df->ents[i].size + 127ULL) & ~127ULL;
    }
    df->cpu_arena = (uint8_t *)aligned_alloc(128, cpu_total + 256);
    if (!df->cpu_arena) return -2;
    size_t cpu_pos = 0;
    for (int i = 0; i < df->n_ents; i++) {
        dense_ent_t *e = &df->ents[i];
        if (strstr(e->name, "lm_head.") || is_npu_dense_tensor(e->name, direct_fp16)) continue;
        pread_full(df->fd, df->cpu_arena + cpu_pos, e->size, (off_t)e->offset);
        e->host_ptr = df->cpu_arena + cpu_pos;
        e->dsp_va = 0;
        cpu_pos += (e->size + 127ULL) & ~127ULL;
    }
    posix_fadvise(df->fd, 0, 0, POSIX_FADV_DONTNEED);

    HEXA_LOG("[NPU-DENSE] cpu_arena loaded (%.1f MB), mapping lm_head...", cpu_total / (1024.0 * 1024.0));

    /* 2. F1b: Shortlist-Permuted Row-Split LM Head:
     *   - c0 (rpcmem, 124,160 rows): rows 0..65535 = shared MTP shortlist (+104 MiB rpcmem saved!)
     *   - c1 (rpcmem, npu_rows - 124,160 rows): remainder of NPU slice (~68% total on Hexagon v79)
     *   - lm_cpu_buf (64-bit Host-RAM, Q6S split 4+2 bit): remaining ~32% on 8-core Oryon (+136 MiB rpcmem saved!) */
    int iw = dense_find_idx(df, "language_model.lm_head.weight");
    int is = dense_find_idx(df, "language_model.lm_head.scales");
    int ib = dense_find_idx(df, "language_model.lm_head.biases");
    if (iw < 0 || is < 0 || ib < 0) return -3;

    int use_q6_t32 = 0;
#if defined(Q4_HAS_HEXAGON_NPU) && defined(Q4_EXPERIMENTAL_HMX)
    {
        const char *ev = getenv("Q4_LM_TILE32");
        use_q6_t32 = (direct_fp16 && (!ev || atoi(ev) != 0)) ? 1 : 0;
    }
#endif
    int use_lm_cs = 0;
    {
        const char *no_cs = getenv("Q4_DISABLE_LM_CS");
        if (!no_cs || atoi(no_cs) == 0) {
            char cs_path[512];
            q4_resolve_file(dir, "qwen4_lm_cs.bin", cs_path, sizeof(cs_path));
            if (q4_lm_cs_load(&df->lm_cs, cs_path) == 0) {
                uint8_t *seen = (uint8_t *)calloc(Q4_VOCAB, 1);
                int32_t *perm = (int32_t *)malloc(Q4_VOCAB * sizeof(int32_t));
                int32_t *inv  = (int32_t *)malloc(Q4_VOCAB * sizeof(int32_t));
                int valid = (seen && perm && inv);
                if (valid) {
                    for (uint32_t i = 0; i < df->lm_cs.n_hot; i++) {
                        int32_t v = df->lm_cs.hot_ids[i];
                        if (v < 0 || v >= Q4_VOCAB || seen[v]) { valid = 0; break; }
                        seen[v] = 1;
                        perm[i] = v;
                        inv[v]  = (int32_t)i;
                    }
                    if (valid) {
                        int pos = (int)df->lm_cs.n_hot;
                        for (int v = 0; v < Q4_VOCAB; v++) {
                            if (!seen[v]) { perm[pos] = v; inv[v] = pos; pos++; }
                        }
                        df->lm_perm          = perm;
                        df->lm_inv_perm      = inv;
                        df->lm_shortlist_n   = (int)df->lm_cs.n_hot;
                        df->lm_shortlist_npu = (int)df->lm_cs.n_hot;
                        df->lm_shortlist_cpu = 0;
                        df->lm_permuted      = 1;
                        use_lm_cs = 1;
                    }
                }
                free(seen);
                if (!valid) {
                    free(perm); free(inv);
                    q4_lm_cs_free(df);
                }
            }
        }
    }

    int pct = g_lm_split_pct;
    if (!g_lm_split_user) {
        const char *es = getenv("Q4_LM_SPLIT_PCT");
        if (!es || !es[0]) es = getenv("Q4_LM_SPLIT");
        if (es && es[0]) pct = atoi(es);
    }
    if (pct < 50) pct = 50;
    if (pct > 100) pct = 100;
    int lo_rows, npu_rows, hi_npu_rows, cpu_rows;
    if (use_lm_cs) {
        lo_rows     = (int)df->lm_cs.n_hot;
        npu_rows    = lo_rows;
        hi_npu_rows = 0;
        cpu_rows    = 0;
    } else {
        lo_rows  = Q4_VOCAB_HALF; /* 124,160 >= 65,536 shortlist */
        npu_rows = (((Q4_VOCAB * pct) / 100) + 63) & ~63;
        if (npu_rows < lo_rows) npu_rows = lo_rows;
        if (npu_rows > Q4_VOCAB) npu_rows = Q4_VOCAB;
        hi_npu_rows = npu_rows - lo_rows;
        cpu_rows    = Q4_VOCAB - npu_rows;
        /* When Q6_TILE32_DMA is active, put 100% of 65K shortlist contiguously in lo [0..65535]! */
        load_lm_permutation(df, dir, npu_rows, use_q6_t32 ? 0 : cpu_rows);
    }

    const size_t lo_w_sz  = (size_t)lo_rows * 1536ULL,     lo_sb_sz  = (size_t)lo_rows * 64ULL;
    const size_t lo_off_s = (lo_w_sz + 127ULL) & ~127ULL;
    const size_t lo_off_b = lo_off_s + ((lo_sb_sz + 127ULL) & ~127ULL);
    const size_t lo_chk   = use_q6_t32
        ? (((q6_tile32_mat_bytes((uint32_t)lo_rows, Q4_D) + 4096ULL) + 0xfffffull) & ~0xfffffull)
        : (((lo_off_b + lo_sb_sz + 4096ULL) + 0xfffffull) & ~0xfffffull);

    const size_t hi_w_sz  = (size_t)hi_npu_rows * 1536ULL, hi_sb_sz  = (size_t)hi_npu_rows * 64ULL;
    const size_t hi_off_s = (hi_w_sz + 127ULL) & ~127ULL;
    const size_t hi_off_b = hi_off_s + ((hi_sb_sz + 127ULL) & ~127ULL);
    const size_t hi_chk   = (hi_npu_rows > 0)
        ? (use_q6_t32
            ? (((q6_tile32_mat_bytes((uint32_t)hi_npu_rows, Q4_D) + 4096ULL) + 0xfffffull) & ~0xfffffull)
            : (((hi_off_b + hi_sb_sz + 4096ULL) + 0xfffffull) & ~0xfffffull))
        : 0ULL;

    const size_t cpu_w_sz  = (size_t)cpu_rows * 1536ULL,   cpu_sb_sz = (size_t)cpu_rows * 64ULL;
    const size_t cpu_off_s = (cpu_w_sz + 127ULL) & ~127ULL;
    const size_t cpu_off_b = cpu_off_s + ((cpu_sb_sz + 127ULL) & ~127ULL);
    const size_t cpu_total_sz = (cpu_rows > 0) ? (cpu_off_b + cpu_sb_sz + 256ULL) : 0ULL;

    int lm_ok = 0;
    const long lm_need_mb = (long)((lo_chk + hi_chk + cpu_total_sz) >> 20) + 64L;
    if (get_mem_avail_mb() > (long)reserve_mb + lm_need_mb) {
        npu_chunk_t c0 = {0}, c1 = {0};
        uint8_t *cbuf = NULL;
        int ok0 = (npu_map_chunk(npu, lo_chk, &c0) == 0);
        int ok1 = ok0 && (hi_npu_rows == 0 || npu_map_chunk(npu, hi_chk, &c1) == 0);
        int okc = ok1 && (cpu_rows == 0 || posix_memalign((void **)&cbuf, 4096, cpu_total_sz) == 0);
        if (okc) {
            const int CH = 10240;
            uint8_t *sw = (uint8_t *)malloc((size_t)CH * 1536ULL);
            uint8_t *ss = (uint8_t *)malloc((size_t)CH * 64ULL);
            uint8_t *sb = (uint8_t *)malloc((size_t)CH * 64ULL);
            if (sw && ss && sb) {
                for (int v0 = 0; v0 < Q4_VOCAB; v0 += CH) {
                    int cnt = Q4_VOCAB - v0;
                    if (cnt > CH) cnt = CH;
                    pread_full(df->fd, sw, (size_t)cnt * 1536ULL, (off_t)(df->ents[iw].offset + (size_t)v0 * 1536ULL));
                    pread_full(df->fd, ss, (size_t)cnt * 64ULL,   (off_t)(df->ents[is].offset + (size_t)v0 * 64ULL));
                    pread_full(df->fd, sb, (size_t)cnt * 64ULL,   (off_t)(df->ents[ib].offset + (size_t)v0 * 64ULL));
                    lm_scatter_repack_t sc = {
                        sw, ss, sb, v0, cnt, df->lm_inv_perm, lo_rows, npu_rows,
                        c0.host, c0.host + lo_off_s, c0.host + lo_off_b,
                        hi_npu_rows ? c1.host : NULL, hi_npu_rows ? (c1.host + hi_off_s) : NULL, hi_npu_rows ? (c1.host + hi_off_b) : NULL,
                        cpu_rows ? cbuf : NULL, cpu_rows ? (cbuf + cpu_off_s) : NULL, cpu_rows ? (cbuf + cpu_off_b) : NULL,
                        use_q6_t32
                    };
                    cpu_pool_run(pool, lm_scatter_repack_worker, &sc);
                }
                npu_flush_chunk_to_dsp(npu, &c0);
                if (hi_npu_rows > 0) npu_flush_chunk_to_dsp(npu, &c1);

                df->lm_head_lo = (qmat_t){
                    (const uint32_t *)c0.host,
                    use_q6_t32 ? NULL : (const uint16_t *)(c0.host + lo_off_s),
                    use_q6_t32 ? NULL : (const uint16_t *)(c0.host + lo_off_b),
                    c0.dsp_va,
                    use_q6_t32 ? 0u : (c0.dsp_va + (uint32_t)lo_off_s),
                    use_q6_t32 ? 0u : (c0.dsp_va + (uint32_t)lo_off_b),
                    lo_rows, Q4_D, 6, 64,
                    use_q6_t32 ? c0.dsp_va : 0u
                };
                if (hi_npu_rows > 0) {
                    df->lm_head_hi = (qmat_t){
                        (const uint32_t *)c1.host,
                        use_q6_t32 ? NULL : (const uint16_t *)(c1.host + hi_off_s),
                        use_q6_t32 ? NULL : (const uint16_t *)(c1.host + hi_off_b),
                        c1.dsp_va,
                        use_q6_t32 ? (uint32_t)lo_rows : (c1.dsp_va + (uint32_t)hi_off_s),
                        use_q6_t32 ? 0u : (c1.dsp_va + (uint32_t)hi_off_b),
                        hi_npu_rows, Q4_D, 6, 64,
                        use_q6_t32 ? c1.dsp_va : 0u
                    };
                } else {
                    memset(&df->lm_head_hi, 0, sizeof(df->lm_head_hi));
                }
                df->lm_cpu_buf = cbuf;
                df->lm_cpu_row_base = npu_rows;
                if (cpu_rows > 0) {
                    df->lm_head_cpu = (qmat_t){
                        (const uint32_t *)cbuf, (const uint16_t *)(cbuf + cpu_off_s), (const uint16_t *)(cbuf + cpu_off_b),
                        0u, 0u, 0u, cpu_rows, Q4_D, 6, 64, 0u
                    };
                } else {
                    memset(&df->lm_head_cpu, 0, sizeof(df->lm_head_cpu));
                }
                df->lm_head_npu_split = 1;
                df->lm_tile32_enabled = use_q6_t32;
                lm_ok = 1;
                if (use_lm_cs) {
                    HEXA_LOG("[NPU-LM-CS%s] Cauchy-Schwarz Tail: hot=%d NPU (%.0f MB rpcmem) + tail=%u in %u clusters (%.1f MB mmap)",
                             use_q6_t32 ? "-T32" : "", lo_rows,
                             (double)lo_chk / (1024.0 * 1024.0),
                             df->lm_cs.n_tail, df->lm_cs.n_clusters,
                             (double)df->lm_cs.file_size / (1024.0 * 1024.0));
                } else {
                    HEXA_LOG("[NPU-LM%s] Row-Split %d%%: NPU=%d (lo=%d [shortlist=%d] + hi=%d, %.0f MB rpcmem) | CPU=%d (%.0f MB Q6S)",
                             use_q6_t32 ? "-T32" : "", pct, npu_rows, lo_rows,
                             df->lm_permuted ? df->lm_shortlist_n : 0, hi_npu_rows,
                             (double)(lo_chk + hi_chk) / (1024.0 * 1024.0), cpu_rows,
                             (double)cpu_total_sz / (1024.0 * 1024.0));
                }
                posix_fadvise(df->fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            free(sw); free(ss); free(sb);
        } else {
            free(cbuf);
        }
    }
    if (!lm_ok && use_lm_cs) q4_lm_cs_free(df);

    /* 3. Stream all 4/8-bit NPU dense tensors into 256 MB rpcmem chunks (stopping cleanly if MemAvailable < reserve_mb).
     *    F2a-1: When 4-bit g64 shared_expert.{gate,up,down}_proj tensors are present, pack all 40 layers contiguously
     *    as 40 x Q4_EXPERT_STRIDE (67.5 MiB, 0 extra rpcmem!) so NPU Q4_OP_MOE_Q4[_BATCH] executes shared_expert directly! */
    int sh_idx[Q4_LAYERS][9];
    int pack_sh_exp = 1;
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
    for (int l = 0; l < Q4_LAYERS && pack_sh_exp; l++) {
        for (int k = 0; k < 9; k++) {
            char nm[192];
            snprintf(nm, sizeof(nm), "language_model.model.layers.%d.mlp.shared_expert.%s", l, sh_suf[k]);
            int idx = dense_find_idx(df, nm);
            if (idx < 0 || df->ents[idx].size != sh_sz[k]) { pack_sh_exp = 0; break; }
            sh_idx[l][k] = idx;
        }
    }

    const size_t CHUNK_SZ = 256ULL * 1024 * 1024;
    /* In-place 32-row lane-parallel tile32 packing for Q4 g64 dense projections (0 extra RAM/IOVA). */
    int enable_tile32 = 0;
#if defined(Q4_HAS_HEXAGON_NPU) && defined(Q4_EXPERIMENTAL_HMX)
    {
        const char *ev = getenv("Q4_TILE32_DENSE");
        enable_tile32 = (direct_fp16 && (!ev || atoi(ev) != 0)) ? 1 : 0;
    }
#endif
    int *t32_s_idx = (int *)malloc((size_t)df->n_ents * sizeof(int));
    int *t32_b_idx = (int *)malloc((size_t)df->n_ents * sizeof(int));
    uint32_t *t32_M = (uint32_t *)calloc((size_t)df->n_ents, sizeof(uint32_t));
    uint32_t *t32_K = (uint32_t *)calloc((size_t)df->n_ents, sizeof(uint32_t));
    uint8_t *t32_skip = (uint8_t *)calloc((size_t)df->n_ents, 1);
    for (int i = 0; i < df->n_ents; i++) { t32_s_idx[i] = -1; t32_b_idx[i] = -1; }
    if (enable_tile32) {
        for (int i = 0; i < df->n_ents; i++) {
            const dense_ent_t *ew = &df->ents[i];
            if (!is_npu_dense_tensor(ew->name, direct_fp16)) continue;
            if (pack_sh_exp && strstr(ew->name, ".mlp.shared_expert.")) continue;
            uint32_t M = 0, K = 0;
            if (!match_tile32_dense_shape(ew->name, &M, &K)) continue;
            const uint64_t exp_w  = ((uint64_t)M * K) >> 1;
            const uint64_t exp_sb = (uint64_t)M * (K >> 6) * 2ULL;
            if (ew->size != exp_w) continue;
            char sname[192], bname[192];
            size_t plen = strlen(ew->name) - 7; /* strip ".weight" */
            if (plen >= 180) continue;
            memcpy(sname, ew->name, plen); strcpy(sname + plen, ".scales");
            memcpy(bname, ew->name, plen); strcpy(bname + plen, ".biases");
            int is = dense_find_idx_opt(df, sname);
            int ib = dense_find_idx_opt(df, bname);
            if (is < 0 || ib < 0 || df->ents[is].size != exp_sb || df->ents[ib].size != exp_sb) continue;
            t32_s_idx[i] = is;
            t32_b_idx[i] = ib;
            t32_M[i] = M;
            t32_K[i] = K;
            t32_skip[is] = 1;
            t32_skip[ib] = 1;
        }
    }

    size_t total_need = pack_sh_exp ? ((size_t)Q4_LAYERS * Q4_EXPERT_STRIDE) : 0ULL;
    for (int i = 0; i < df->n_ents; i++) {
        dense_ent_t *e = &df->ents[i];
        if (!is_npu_dense_tensor(e->name, direct_fp16)) continue;
        if (pack_sh_exp && strstr(e->name, ".mlp.shared_expert.")) continue;
        if (t32_skip[i]) continue;
        size_t sz = (t32_M[i] > 0u) ? q4_tile32_mat_bytes(t32_M[i], t32_K[i]) : (size_t)e->size;
        total_need += (sz + 127ULL) & ~127ULL;
    }
    size_t rem_need = total_need;
    npu_chunk_t cur = {0};
    size_t cur_pos = 0, cur_usable = 0;
    int has_cur = 0, npu_tensors = 0, cpu_fallback_tensors = 0, t32_packed = 0;
    size_t npu_bytes = 0, t32_bytes = 0;
    uint8_t *t32_stage = enable_tile32 ? (uint8_t *)aligned_alloc(128, 10ULL * 1024 * 1024) : NULL;
    double t32_pack_s = 0.0;

    for (int i = 0; i < df->n_ents; i++) {
        dense_ent_t *e = &df->ents[i];
        if (!is_npu_dense_tensor(e->name, direct_fp16)) continue;
        if (pack_sh_exp && strstr(e->name, ".mlp.shared_expert.")) continue;
        if (t32_skip[i]) continue;
        const int is_t32 = (t32_M[i] > 0u && t32_stage != NULL);
        size_t payload_sz = is_t32 ? q4_tile32_mat_bytes(t32_M[i], t32_K[i]) : (size_t)e->size;
        size_t need = (payload_sz + 127ULL) & ~127ULL;
        if (!has_cur || cur_pos + need > cur_usable) {
            if (has_cur) {
                npu_flush_chunk_to_dsp(npu, &cur);
                posix_fadvise(df->fd, 0, 0, POSIX_FADV_DONTNEED);
            }
            size_t want_sz = CHUNK_SZ;
            if (direct_fp16 && rem_need + 4ULL * 1024 * 1024 < CHUNK_SZ) {
                want_sz = ((rem_need + 4ULL * 1024 * 1024) + 0xfffffull) & ~0xfffffull;
                if (want_sz < need + 4096ULL) want_sz = ((need + 4096ULL) + 0xfffffull) & ~0xfffffull;
            }
            if (get_mem_avail_mb() < (long)(reserve_mb + (int)(want_sz >> 20) + 24)) {
                has_cur = 0;
                cpu_fallback_tensors += is_t32 ? 3 : 1;
                rem_need = (rem_need > need) ? (rem_need - need) : 0ULL;
                continue;
            }
            if (npu_map_chunk(npu, want_sz, &cur) != 0) {
                has_cur = 0;
                cpu_fallback_tensors += is_t32 ? 3 : 1;
                rem_need = (rem_need > need) ? (rem_need - need) : 0ULL;
                continue;
            }
            cur_pos    = 0;
            cur_usable = want_sz - 256ULL;
            has_cur    = 1;
        }
        if (is_t32) {
            dense_ent_t *es = &df->ents[t32_s_idx[i]];
            dense_ent_t *eb = &df->ents[t32_b_idx[i]];
            size_t w_sz = (size_t)e->size;
            size_t s_sz = (size_t)es->size;
            pread_full(df->fd, t32_stage, w_sz, (off_t)e->offset);
            pread_full(df->fd, t32_stage + w_sz, s_sz, (off_t)es->offset);
            pread_full(df->fd, t32_stage + w_sz + s_sz, s_sz, (off_t)eb->offset);
            double tp0 = now_s();
            t32_pack_ctx_t pc = {
                t32_stage,
                (const uint16_t *)(t32_stage + w_sz),
                (const uint16_t *)(t32_stage + w_sz + s_sz),
                t32_M[i], t32_K[i], cur.host + cur_pos
            };
            if (pool && pool->nt > 1 && t32_M[i] >= 256u) cpu_pool_run(pool, t32_pack_worker, &pc);
            else t32_pack_worker(0, 1, &pc);
            t32_pack_s += now_s() - tp0;
            e->host_ptr  = cur.host + cur_pos;
            e->dsp_va    = cur.dsp_va + (uint32_t)cur_pos;
            e->is_tile32 = 1;
            es->host_ptr = e->host_ptr; es->dsp_va = 0u;
            eb->host_ptr = e->host_ptr; eb->dsp_va = 0u;
            cur_pos     += need;
            rem_need     = (rem_need > need) ? (rem_need - need) : 0ULL;
            npu_tensors += 3;
            npu_bytes   += payload_sz;
            t32_packed++;
            t32_bytes   += payload_sz;
        } else {
            pread_full(df->fd, cur.host + cur_pos, e->size, (off_t)e->offset);
            e->host_ptr = cur.host + cur_pos;
            e->dsp_va   = cur.dsp_va + (uint32_t)cur_pos;
            cur_pos    += need;
            rem_need    = (rem_need > need) ? (rem_need - need) : 0ULL;
            npu_tensors++;
            npu_bytes  += e->size;
        }
    }
    if (t32_stage) free(t32_stage);
    free(t32_s_idx); free(t32_b_idx); free(t32_M); free(t32_K); free(t32_skip);
    if (t32_packed > 0) {
        HEXA_LOG("[NPU-TILE32] Packed %d Q4 dense matrices (%.1f MiB) in-place in %.0f ms (0 extra IOVA)",
                 t32_packed, t32_bytes / (1024.0 * 1024.0), t32_pack_s * 1000.0);
    }
    if (pack_sh_exp) {
        int sh_packed_layers = 0;
        for (int l = 0; l < Q4_LAYERS; l++) {
            size_t need = Q4_EXPERT_STRIDE;
            if (!has_cur || cur_pos + need > cur_usable) {
                if (has_cur) {
                    npu_flush_chunk_to_dsp(npu, &cur);
                    posix_fadvise(df->fd, 0, 0, POSIX_FADV_DONTNEED);
                }
                size_t want_sz = CHUNK_SZ;
                if (direct_fp16 && rem_need + 4ULL * 1024 * 1024 < CHUNK_SZ) {
                    want_sz = ((rem_need + 4ULL * 1024 * 1024) + 0xfffffull) & ~0xfffffull;
                    if (want_sz < need + 4096ULL) want_sz = ((need + 4096ULL) + 0xfffffull) & ~0xfffffull;
                }
                if (get_mem_avail_mb() < (long)(reserve_mb + (int)(want_sz >> 20) + 24) || npu_map_chunk(npu, want_sz, &cur) != 0) {
                    has_cur = 0;
                    cpu_fallback_tensors += 9;
                    rem_need = (rem_need > need) ? (rem_need - need) : 0ULL;
                    continue;
                }
                cur_pos    = 0;
                cur_usable = want_sz - 256ULL;
                has_cur    = 1;
            }
            for (int k = 0; k < 9; k++) {
                dense_ent_t *e = &df->ents[sh_idx[l][k]];
                pread_full(df->fd, cur.host + cur_pos + sh_off[k], e->size, (off_t)e->offset);
                e->host_ptr = cur.host + cur_pos + sh_off[k];
                e->dsp_va   = cur.dsp_va + (uint32_t)(cur_pos + sh_off[k]);
                npu_tensors++;
                npu_bytes += e->size;
            }
            cur_pos += need;
            rem_need = (rem_need > need) ? (rem_need - need) : 0ULL;
            sh_packed_layers++;
        }
        HEXA_LOG("[NPU-SH-EXP] Packed %d/%d 4-bit g64 shared_expert layers contiguously (%.1f MiB, 0 extra rpcmem)",
                 sh_packed_layers, Q4_LAYERS, (sh_packed_layers * (double)Q4_EXPERT_STRIDE) / (1024.0 * 1024.0));
    }
    if (has_cur) {
        npu_flush_chunk_to_dsp(npu, &cur);
        posix_fadvise(df->fd, 0, 0, POSIX_FADV_DONTNEED);
    }

    /* If any tensors (or lm_head) didn't fit in rpcmem budget, mmap file ONLY for those fallback tensors */
    if (!lm_ok || cpu_fallback_tensors > 0) {
        df->base = (uint8_t *)mmap(NULL, df->file_size, PROT_READ, MAP_PRIVATE, df->fd, 0);
        if (df->base == MAP_FAILED) { perror("mmap fallback dense"); return -3; }
        for (int i = 0; i < df->n_ents; i++) {
            if (!df->ents[i].host_ptr) {
                df->ents[i].host_ptr = df->base + df->ents[i].offset;
                df->ents[i].dsp_va = 0;
            }
        }
    }
    HEXA_LOG("[NPU-DENSE] Mapped %d tensors (%.0f MB) + lm_head_npu=%d | cpu_fallback=%d | MemAvail=%ld MB",
             npu_tensors, npu_bytes / (1024.0 * 1024.0), lm_ok, cpu_fallback_tensors, get_mem_avail_mb());
    return 0;
}
#endif

static const void *dense_find(const dense_file_t *df, const char *name) {
    int idx = dense_find_idx(df, name);
    return (idx >= 0) ? df->ents[idx].host_ptr : NULL;
}

static const void *dense_find_opt(const dense_file_t *df, const char *name) {
    int idx = dense_find_idx_opt(df, name);
    return (idx >= 0) ? df->ents[idx].host_ptr : NULL;
}

static qmat_t dense_qmat_opt(const dense_file_t *df, const char *prefix, int out_dim, int in_dim, int bits, int gs) {
    char buf[192];
    qmat_t m;
    memset(&m, 0, sizeof(m));
    snprintf(buf, sizeof(buf), "%s.weight", prefix); int iw = dense_find_idx_opt(df, buf);
    snprintf(buf, sizeof(buf), "%s.scales", prefix); int is = dense_find_idx_opt(df, buf);
    snprintf(buf, sizeof(buf), "%s.biases", prefix); int ib = dense_find_idx_opt(df, buf);
    if (iw < 0 || is < 0 || ib < 0) return m;
    m.w = (const uint32_t *)df->ents[iw].host_ptr;
    m.s = (const uint16_t *)df->ents[is].host_ptr;
    m.b = (const uint16_t *)df->ents[ib].host_ptr;
    if (df->ents[iw].is_tile32 && df->ents[iw].dsp_va) {
        m.w_va = df->ents[iw].dsp_va;
        m.s_va = 0u;
        m.b_va = 0u;
        m.tile32_va = df->ents[iw].dsp_va;
    } else if (df->ents[iw].dsp_va && df->ents[is].dsp_va && df->ents[ib].dsp_va) {
        m.w_va = df->ents[iw].dsp_va;
        m.s_va = df->ents[is].dsp_va;
        m.b_va = df->ents[ib].dsp_va;
    }
    m.out_dim = out_dim; m.in_dim = in_dim; m.bits = bits; m.group_size = gs;
    if (bits == 8 && df->ents[iw].size == ((uint64_t)out_dim * (uint64_t)in_dim) / 2ULL) {
        m.bits = 4;
    }
    if (out_dim > 0 && df->ents[is].size > 0) {
        uint64_t ng = df->ents[is].size / (2ULL * (uint64_t)out_dim);
        if (ng > 0 && ((uint64_t)in_dim % ng) == 0) {
            m.group_size = (int)((uint64_t)in_dim / ng);
        }
    }
    return m;
}

static qmat_t dense_qmat(const dense_file_t *df, const char *prefix, int out_dim, int in_dim, int bits, int gs) {
    char buf[192];
    qmat_t m;
    memset(&m, 0, sizeof(m));
    snprintf(buf, sizeof(buf), "%s.weight", prefix); int iw = dense_find_idx(df, buf);
    snprintf(buf, sizeof(buf), "%s.scales", prefix); int is = dense_find_idx(df, buf);
    snprintf(buf, sizeof(buf), "%s.biases", prefix); int ib = dense_find_idx(df, buf);
    if (iw < 0 || is < 0 || ib < 0) return m;
    m.w = (const uint32_t *)df->ents[iw].host_ptr;
    m.s = (const uint16_t *)df->ents[is].host_ptr;
    m.b = (const uint16_t *)df->ents[ib].host_ptr;
    /* Only enable NPU path if ALL 3 tensors (W, S, B) are zero-copy mapped in DSP VA space */
    if (df->ents[iw].is_tile32 && df->ents[iw].dsp_va) {
        m.w_va = df->ents[iw].dsp_va;
        m.s_va = 0u;
        m.b_va = 0u;
        m.tile32_va = df->ents[iw].dsp_va;
    } else if (df->ents[iw].dsp_va && df->ents[is].dsp_va && df->ents[ib].dsp_va) {
        m.w_va = df->ents[iw].dsp_va;
        m.s_va = df->ents[is].dsp_va;
        m.b_va = df->ents[ib].dsp_va;
    }
    m.out_dim = out_dim; m.in_dim = in_dim; m.bits = bits; m.group_size = gs;
    /* Auto-detect 4-bit requantized dense tensors and exact group_size from scales byte length! */
    if (bits == 8 && df->ents[iw].size == ((uint64_t)out_dim * (uint64_t)in_dim) / 2ULL) {
        m.bits = 4;
    }
    if (out_dim > 0 && df->ents[is].size > 0) {
        uint64_t ng = df->ents[is].size / (2ULL * (uint64_t)out_dim);
        if (ng > 0 && ((uint64_t)in_dim % ng) == 0) {
            m.group_size = (int)((uint64_t)in_dim / ng);
        }
    }
    return m;
}

static uint32_t dense_find_va(const dense_file_t *df, const char *name) {
    int i = dense_find_idx(df, name);
    return (i >= 0) ? df->ents[i].dsp_va : 0u;
}

/* ---------------- Layer Weight Pointers ---------------- */
typedef struct {
    const uint16_t *hc_norm;
    uint32_t        hc_norm_va;
    qmat_t down, up, inject;
} hc_weights_t;

typedef struct {
    int is_full_attn;
    hc_weights_t attn_hc, mlp_hc;
    qmat_t la_qkv, la_z, la_a, la_b, la_out;
    const uint16_t *la_conv, *la_A_log, *la_dt_bias, *la_norm;
    qmat_t fa_q, fa_k, fa_v, fa_o;
    const uint16_t *fa_q_norm, *fa_k_norm;
    qmat_t qsa_qk;
    const uint16_t *qsa_q_norm, *qsa_k_norm;
    int fa_idx;
    const uint16_t *mlp_gate;
    uint32_t mlp_gate_va; /* 32-bit DSP VA of BF16 router (256x2048) for Direct FP16 HMX prefill */
    qmat_t sh_gate, sh_up, sh_down, sh_exp_gate;
    uint32_t sh_exp_va; /* F2a-1: contiguous Q4_EXPERT_STRIDE DSP VA if 4-bit g64 packed */
} layer_weights_t;

typedef struct {
    const int64_t *multipliers, *vocab_sizes, *offsets;
    qmat_t key_proj, value_proj;
    const uint16_t *norm_key, *norm_query, *norm_conv, *conv1d;
} ple_weights_t;

/* ---------------- Zero-Copy Expert LRU RAM Cache + Overlapped UFS 4.0 Reader ---------------- */
typedef struct {
    uint8_t *host;
    uint32_t dsp_va;
    int      fd;
    uint32_t chunk_off;
} slot_loc_t;

typedef struct {
    int fd_direct;
    int fd_normal;
    q4_xd_t xd;            /* Optional Q4XD0001 per-expert lossless XOR delta symbiosis */
    uint8_t *cpu_pool;
    slot_loc_t *slots;
    int n_slots;
    int n_tier1;           /* 0..n_tier1-1 = Tier-1 rpcmem (NPU); n_tier1..n_slots-1 = Tier-2 Host-RAM (CPU) */
    int max_slots_cap;     /* allocated capacity of slots/slot_key/slot_lru/slot_dirty */
#ifdef Q4_HAS_HEXAGON_NPU
#define Q4_MAX_T1_CHUNKS 32
    npu_ctx_t   *npu;
    npu_chunk_t  t1_chunks[Q4_MAX_T1_CHUNKS];
    int          t1_chunk_slots[Q4_MAX_T1_CHUNKS];
    int          n_t1_chunks;
#endif
#define Q4_MAX_T2_CHUNKS 96
    uint8_t *t2_chunks[Q4_MAX_T2_CHUNKS];/* 64 MiB 4KB-aligned elastic Host-RAM chunks (shrinkable via plain free()!) */
    int t2_chunk_slots[Q4_MAX_T2_CHUNKS];
    int n_t2_chunks;
    int32_t *slot_key;
    uint64_t *slot_lru;
    uint8_t *slot_dirty;   /* 1 = written by ARM CPU, needs 1-time flush/inval before first NPU read! */
    int32_t *key_to_slot;
    uint8_t *key_freq;     /* [Q4_LAYERS * Q4_N_EXPERTS] 8-bit saturating W-TinyLFU counter (10 KB) */
    uint32_t *key_hits;    /* [Q4_LAYERS * Q4_N_EXPERTS] cumulative expert frequency for hot-table persistence */
    uint32_t freq_ops;
    uint64_t clock;
    uint64_t hits;
    uint64_t misses;
    double io_time_s;
    /* 8-slot miss staging buffer */
    uint8_t *miss_buf;
    uint32_t miss_va;
    int      miss_fd;
    int      npu_backed;
    uint64_t seen_in_step[Q4_LAYERS][4]; /* 1.28 KB bitmap: at most 1 W-TinyLFU touch per (layer, exp) across loop passes */
    uint8_t *direct_bounce[Q4_TOP_K]; /* 8 dedicated 1.77 MB 4KB-aligned buffers (zero aliasing for 1..8 misses) */
} expert_cache_t;

typedef expert_cache_t q4_expert_cache_t;

static inline void ec_pread_expert_full(const expert_cache_t *ec, int key, uint8_t *dst) {
    if (ec->xd.enabled && ec->xd.entries[key].mode == Q4_XD_RAW_FULL) {
        if (q4_xd_apply(&ec->xd, key, dst) != 0) {
            HEXA_LOG("FATAL: xor-delta raw read failed key=%d", key);
#ifdef HEXA_JNI_LIB
            memset(dst, 0, Q4_EXPERT_STRIDE);
            return;
#else
            exit(1);
#endif
        }
        return;
    }
    int fd = (ec->fd_direct >= 0) ? ec->fd_direct : ec->fd_normal;
    off_t off = (off_t)key * (off_t)Q4_EXPERT_STRIDE;
    size_t done = 0;
    while (done < (size_t)Q4_EXPERT_STRIDE) {
        ssize_t r = pread(fd, dst + done, (size_t)Q4_EXPERT_STRIDE - done, off + (off_t)done);
        if (r <= 0) {
            if (ec->fd_normal >= 0 && fd != ec->fd_normal) {
                done = 0;
                while (done < (size_t)Q4_EXPERT_STRIDE) {
                    ssize_t r2 = pread(ec->fd_normal, dst + done, (size_t)Q4_EXPERT_STRIDE - done, off + (off_t)done);
                    if (r2 <= 0) {
                        HEXA_LOG("FATAL: expert pread errno=%d key=%d", errno, key);
#ifdef HEXA_JNI_LIB
                        memset(dst, 0, Q4_EXPERT_STRIDE);
                        return;
#else
                        exit(1);
#endif
                    }
                    done += (size_t)r2;
                }
                break;
            }
            HEXA_LOG("FATAL: expert pread errno=%d key=%d", errno, key);
#ifdef HEXA_JNI_LIB
            memset(dst, 0, Q4_EXPERT_STRIDE);
            return;
#else
            exit(1);
#endif
        }
        done += (size_t)r;
    }
    if (ec->xd.enabled) {
        int xrc = q4_xd_apply(&ec->xd, key, dst);
        if (xrc != 0) {
            HEXA_LOG("FATAL: xor-delta apply failed rc=%d key=%d", xrc, key);
#ifdef HEXA_JNI_LIB
            memset(dst, 0, Q4_EXPERT_STRIDE);
            return;
#else
            exit(1);
#endif
        }
    }
}

static inline void ec_step_reset_seen(expert_cache_t *ec) {
    memset(ec->seen_in_step, 0, sizeof(ec->seen_in_step));
}

static inline int ec_mark_seen_in_step(expert_cache_t *ec, int layer, int eid) {
    uint64_t mask = 1ULL << (eid & 63);
    uint64_t *w = &ec->seen_in_step[layer][eid >> 6];
    if (*w & mask) return 0;
    *w |= mask;
    return 1;
}

static inline void ec_touch_freq(expert_cache_t *ec, int key, int add) {
    if (ec->key_hits && key >= 0 && key < Q4_LAYERS * Q4_N_EXPERTS) {
        ec->key_hits[key] += (uint32_t)add;
    }
    if (!ec->key_freq) return;
    int v = (int)ec->key_freq[key] + add;
    ec->key_freq[key] = (uint8_t)(v > 255 ? 255 : v);
    if ((++ec->freq_ops & 0x7fffu) == 0u) {
        for (int i = 0; i < Q4_LAYERS * Q4_N_EXPERTS; i++) ec->key_freq[i] >>= 1;
    }
}

/* Persistent hot-expert table ("Q4HOT001", 40 KB) + parallel Tier-1 NPU pre-warm */
#define Q4_HOT_MAGIC "Q4HOT001"

static void ec_save_hot_experts_path(const expert_cache_t *ec, const char *path, uint64_t min_accesses) {
    if (!ec || !ec->key_hits || !path || !path[0]) return;
    if (ec->hits + ec->misses < min_accesses) return;
    const int N = Q4_LAYERS * Q4_N_EXPERTS;
    uint32_t *merged = (uint32_t *)calloc((size_t)N, sizeof(uint32_t));
    if (!merged) return;
    char tmp[540];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *fr = fopen(path, "rb");
    if (fr) {
        char magic[8];
        uint32_t hdr[2];
        if (fread(magic, 1, 8, fr) == 8 && memcmp(magic, Q4_HOT_MAGIC, 8) == 0 &&
            fread(hdr, 4, 2, fr) == 2 && hdr[0] == Q4_LAYERS && hdr[1] == Q4_N_EXPERTS) {
            if (fread(merged, sizeof(uint32_t), (size_t)N, fr) != (size_t)N) {
                memset(merged, 0, (size_t)N * sizeof(uint32_t));
            }
        }
        fclose(fr);
    }
    uint64_t new_tot = 0;
    for (int i = 0; i < N; i++) {
        uint64_t s = (uint64_t)merged[i] + (uint64_t)ec->key_hits[i];
        merged[i] = (s > 0x7fffffffULL) ? 0x7fffffffu : (uint32_t)s;
        new_tot += ec->key_hits[i];
    }
    if (new_tot > 0) {
        FILE *fw = fopen(tmp, "wb");
        if (fw) {
            uint32_t hdr[2] = { Q4_LAYERS, Q4_N_EXPERTS };
            if (fwrite(Q4_HOT_MAGIC, 1, 8, fw) == 8 &&
                fwrite(hdr, 4, 2, fw) == 2 &&
                fwrite(merged, sizeof(uint32_t), (size_t)N, fw) == (size_t)N) {
                fclose(fw);
                if (rename(tmp, path) == 0) {
                    HEXA_LOG("[HOT-EXP] Saved merged frequency table -> %s (+%llu touches)",
                             path, (unsigned long long)new_tot);
                } else {
                    unlink(tmp);
                }
            } else {
                fclose(fw);
                unlink(tmp);
            }
        }
    }
    free(merged);
}

static void ec_save_hot_experts(const expert_cache_t *ec, const char *dir) {
    if (!dir || !dir[0]) return;
    char path[512];
    snprintf(path, sizeof(path), "%s/qwen4_hot_experts.bin", dir);
    ec_save_hot_experts_path(ec, path, 0);
}

typedef struct {
    expert_cache_t *ec;
    const int      *keys;
    int             n_warm;
} ec_prewarm_ctx_t;

static void ec_prewarm_worker(int tid, int nt, void *vctx) {
    const ec_prewarm_ctx_t *c = (const ec_prewarm_ctx_t *)vctx;
    expert_cache_t *ec = c->ec;
    int s0 = (c->n_warm * tid) / nt;
    int s1 = (c->n_warm * (tid + 1)) / nt;
    for (int s = s0; s < s1; s++) {
        int key = c->keys[s];
        uint8_t *dst = ec->slots[s].host;
        ec_pread_expert_full(ec, key, dst);
    }
}

static int ec_prewarm_tier1_path(expert_cache_t *ec, cpu_pool_t *pool, const char *path, int max_pct) {
    if (!ec || ec->n_tier1 <= 0 || !ec->slots || !path || !path[0]) return 0;
    FILE *fr = fopen(path, "rb");
    if (!fr) return 0;
    const int N = Q4_LAYERS * Q4_N_EXPERTS;
    char magic[8];
    uint32_t hdr[2];
    uint32_t *counts = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    if (!counts || fread(magic, 1, 8, fr) != 8 || memcmp(magic, Q4_HOT_MAGIC, 8) != 0 ||
        fread(hdr, 4, 2, fr) != 2 || hdr[0] != Q4_LAYERS || hdr[1] != Q4_N_EXPERTS ||
        fread(counts, sizeof(uint32_t), (size_t)N, fr) != (size_t)N) {
        free(counts);
        fclose(fr);
        return 0;
    }
    fclose(fr);

    int *order = (int *)malloc((size_t)N * sizeof(int));
    if (!order) { free(counts); return 0; }
    int n_nz = 0;
    for (int i = 0; i < N; i++) if (counts[i] > 0) order[n_nz++] = i;
    if (n_nz == 0) { free(order); free(counts); return 0; }

    if (max_pct < 10) max_pct = 10;
    if (max_pct > 100) max_pct = 100;
    int max_slots = (ec->n_tier1 * max_pct) / 100;
    if (max_slots < 1) max_slots = 1;
    int n_warm = (n_nz < max_slots) ? n_nz : max_slots;
    for (int i = 0; i < n_warm; i++) {
        int best = i;
        uint32_t bv = counts[order[i]];
        for (int j = i + 1; j < n_nz; j++) {
            if (counts[order[j]] > bv) { bv = counts[order[j]]; best = j; }
        }
        int tmp = order[i]; order[i] = order[best]; order[best] = tmp;
    }
    for (int i = 1; i < n_warm; i++) {
        int kv = order[i], j = i - 1;
        while (j >= 0 && order[j] > kv) { order[j + 1] = order[j]; j--; }
        order[j + 1] = kv;
    }

    double t0 = now_s();
    ec_prewarm_ctx_t pctx = { ec, order, n_warm };
    if (pool && pool->nt > 1) cpu_pool_run(pool, ec_prewarm_worker, &pctx);
    else ec_prewarm_worker(0, 1, &pctx);

    ec->clock++;
    for (int s = 0; s < n_warm; s++) {
        int key = order[s];
        ec->slot_key[s] = key;
        ec->slot_lru[s] = ec->clock;
        ec->key_to_slot[key] = s;
        if (ec->slot_dirty) ec->slot_dirty[s] = 1;
        if (ec->key_freq) ec->key_freq[key] = 2u;
    }
    double dt = now_s() - t0;
    HEXA_LOG("[HOT-EXP] Pre-warmed %d/%d Tier-1 NPU slots (%.0f MB) in %.2fs (%.0f MB/s)",
             n_warm, ec->n_tier1, ((double)n_warm * Q4_EXPERT_STRIDE) / (1024.0 * 1024.0),
             dt, ((double)n_warm * Q4_EXPERT_STRIDE) / (dt * 1e6 + 1e-9));
    free(order);
    free(counts);
    return n_warm;
}

static int ec_prewarm_tier1(expert_cache_t *ec, cpu_pool_t *pool, const char *dir) {
    if (!dir || !dir[0]) return 0;
    char path[512];
    snprintf(path, sizeof(path), "%s/qwen4_hot_experts.bin", dir);
    return ec_prewarm_tier1_path(ec, pool, path, 100);
}

static inline int ec_pick_victim_range(const expert_cache_t *ec, int lo, int hi,
                                       const uint8_t *pinned_map, const int *pinned_list, int n_pinned,
                                       int *victim_freq_out) {
    int victim = -1;
    int best_f = 999;
    uint64_t best_lru = UINT64_MAX;
    for (int s = lo; s < hi; s++) {
        if (pinned_map && pinned_map[s]) continue;
        if (pinned_list) {
            int p = 0;
            for (int u = 0; u < n_pinned; u++) if (pinned_list[u] == s) { p = 1; break; }
            if (p) continue;
        }
        int k = ec->slot_key[s];
        if (k < 0) {
            if (victim_freq_out) *victim_freq_out = 0;
            return s; /* Empty slot wins immediately! */
        }
        int f = ec->key_freq ? (int)ec->key_freq[k] : 1;
        uint64_t lru = ec->slot_lru[s];
        if (f < best_f || (f == best_f && lru < best_lru)) {
            best_f = f;
            best_lru = lru;
            victim = s;
        }
    }
    if (victim_freq_out) *victim_freq_out = (victim >= 0) ? best_f : 999;
    return victim;
}

static int expert_cache_init(expert_cache_t *ec, const char *path, int cache_mb
#ifdef Q4_HAS_HEXAGON_NPU
                             , npu_ctx_t *npu
#endif
) {
    memset(ec, 0, sizeof(*ec));
    ec->fd_direct = -1;
    ec->fd_normal = -1;
    ec->xd.fd     = -1;

    /* Auto-detect Q4XD0001 lossless XOR delta symbiosis:
     * Used automatically when `<dir>/qwen4_experts.q4xd` exists and `qwen4_experts.bin` is absent,
     * OR explicitly forced via Q4_USE_XOR_DELTA=1 for bit-exact A/B testing. */
    char xd_path[560];
    xd_path[0] = '\0';
    {
        const char *slash = strrchr(path, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - path);
            if (dlen + 24 < sizeof(xd_path)) {
                memcpy(xd_path, path, dlen);
                snprintf(xd_path + dlen, sizeof(xd_path) - dlen, "/qwen4_experts.q4xd");
            }
        } else {
            snprintf(xd_path, sizeof(xd_path), "qwen4_experts.q4xd");
        }
    }
    const char *base_nm = strrchr(path, '/');
    base_nm = base_nm ? (base_nm + 1) : path;
    int is_main_experts = (strcmp(base_nm, "qwen4_experts.bin") == 0);
    const char *env_xd = getenv("Q4_USE_XOR_DELTA");
    int force_xd = (env_xd && atoi(env_xd) != 0);
    int use_xd = (is_main_experts && xd_path[0] && access(xd_path, R_OK) == 0 && (force_xd || access(path, R_OK) != 0));
    char base_path[560];
    const char *open_path = path;
    if (use_xd) {
        const char *env_base = getenv("Q4_BASE_EXPERTS");
        if (env_base && env_base[0]) {
            snprintf(base_path, sizeof(base_path), "%s", env_base);
        } else if (g_shared_model_dir[0]) {
            snprintf(base_path, sizeof(base_path), "%s/qwen4_experts.bin", g_shared_model_dir);
        } else {
            snprintf(base_path, sizeof(base_path), "/data/local/tmp/qwen4/qwen4_experts.bin");
        }
        open_path = base_path;
    }

    ec->fd_normal = open(open_path, O_RDONLY);
    if (ec->fd_normal < 0) { perror("open experts"); return -1; }
#ifdef O_DIRECT
    ec->fd_direct = open(open_path, O_RDONLY | O_DIRECT);
#else
    ec->fd_direct = -1;
#endif
    if (use_xd) {
        int xrc = q4_xd_open(&ec->xd, xd_path, ec->fd_normal, Q4_LAYERS * Q4_N_EXPERTS, Q4_EXPERT_STRIDE);
        if (xrc != 0) {
            fprintf(stderr, "FATAL: failed opening XOR delta %s against base %s (rc=%d)\n", xd_path, open_path, xrc);
            close(ec->fd_normal);
            if (ec->fd_direct >= 0) close(ec->fd_direct);
            return -1;
        }
        HEXA_LOG("[XOR-DELTA] Loaded %s (%.2f GiB) over base %s (%.1f%% of 16.87 GiB, lossless bit-exact)",
                 xd_path, (double)ec->xd.file_size / (1024.0 * 1024.0 * 1024.0), open_path,
                 100.0 * (double)ec->xd.file_size / ((double)Q4_LAYERS * Q4_N_EXPERTS * Q4_EXPERT_STRIDE));
    }
    ec->key_to_slot = (int32_t *)malloc(Q4_LAYERS * Q4_N_EXPERTS * sizeof(int32_t));
    for (int i = 0; i < Q4_LAYERS * Q4_N_EXPERTS; i++) ec->key_to_slot[i] = -1;
    ec->key_freq = (uint8_t *)calloc(Q4_LAYERS * Q4_N_EXPERTS, 1);
    ec->key_hits = (uint32_t *)calloc(Q4_LAYERS * Q4_N_EXPERTS, sizeof(uint32_t));

#ifdef Q4_HAS_HEXAGON_NPU
    if (npu && npu->enabled) {
        ec->npu_backed = 1;
        for (int b = 0; b < 8; b++) {
            if (posix_memalign((void **)&ec->direct_bounce[b], 4096, Q4_EXPERT_STRIDE) != 0) ec->direct_bounce[b] = NULL;
        }
        /* Always map 16 MB zero-copy miss staging buffer */
        size_t miss_sz = ((size_t)Q4_TOP_K * Q4_EXPERT_STRIDE + 0xfffffull) & ~0xfffffull;
        npu_chunk_t mc;
        if (npu_map_chunk(npu, miss_sz, &mc) != 0) {
            fprintf(stderr, "FATAL: failed mapping NPU expert miss buffer\n");
            return -2;
        }
        ec->miss_buf = mc.host;
        ec->miss_va  = mc.dsp_va;
        ec->miss_fd  = mc.fd;

        /* Allocate zero-copy rpcmem Tier-1 expert cache chunks (256 MB trimmable segments)
         * respecting MagicOS 950 MB floor + g_q4_init_extra_reserve_mb (state + MTP reserve)! */
        ec->npu = npu;
        ec->n_t1_chunks = 0;
#if defined(__ANDROID__) || defined(HEXA_JNI_LIB)
        long floor_mb = 950L + (long)g_q4_init_extra_reserve_mb;
#else
        long floor_mb = 380L + (long)g_q4_init_extra_reserve_mb;
#endif
        int target_mb = cache_mb;
        long avail = get_mem_avail_mb();
        if (avail - floor_mb < (long)target_mb) target_mb = (int)(avail - floor_mb);
        if (target_mb < 0) target_mb = 0;

        int max_t1 = (int)(((size_t)target_mb * 1024ULL * 1024ULL) / Q4_EXPERT_STRIDE) + 256;
        int cap = max_t1 + 3584; /* headroom for up to ~6 GB elastic Tier-2 Host-RAM slots */
        ec->slots = (slot_loc_t *)calloc((size_t)cap, sizeof(slot_loc_t));
        ec->max_slots_cap = cap;
        int rem_mb = target_mb;
        int max_cm = 256;
        while (rem_mb >= 32 && max_cm >= 32 && ec->n_t1_chunks < Q4_MAX_T1_CHUNKS) {
            int cm = max_cm;
            while (cm > rem_mb && cm > 32) cm >>= 1;
            if (cm > rem_mb) break;
            if (get_mem_avail_mb() < cm + floor_mb) { max_cm >>= 1; continue; }
            size_t csz = (size_t)cm * 1024ULL * 1024ULL;
            npu_chunk_t ch;
            if (npu_map_chunk(npu, csz, &ch) != 0) { max_cm >>= 1; continue; }
            int n_in_chunk = (int)((csz - 256ULL) / Q4_EXPERT_STRIDE);
            int added_here = 0;
            for (int s = 0; s < n_in_chunk && ec->n_slots < max_t1; s++) {
                uint32_t off = (uint32_t)((size_t)s * Q4_EXPERT_STRIDE);
                ec->slots[ec->n_slots++] = (slot_loc_t){ ch.host + off, ch.dsp_va + off, ch.fd, off };
                added_here++;
            }
            if (added_here == 0) {
                (void)npu_unmap_chunk(npu, ch.dsp_va);
                break;
            }
            ec->t1_chunks[ec->n_t1_chunks]      = ch;
            ec->t1_chunk_slots[ec->n_t1_chunks] = added_here;
            ec->n_t1_chunks++;
            rem_mb -= cm;
        }
        ec->n_tier1 = ec->n_slots;
        ec->slot_key   = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
        ec->slot_lru   = (uint64_t *)calloc((size_t)cap, sizeof(uint64_t));
        ec->slot_dirty = (uint8_t *)calloc((size_t)cap, sizeof(uint8_t));
        for (int i = 0; i < cap; i++) ec->slot_key[i] = -1;
        HEXA_LOG("[NPU-MOE-CACHE] Tier-1 rpcmem %d slots (%.0f MB, %d chunks, floor=%ld MB) | MemAvail=%ld MB",
                 ec->n_tier1, (ec->n_tier1 * (double)Q4_EXPERT_STRIDE) / (1024.0 * 1024.0),
                 ec->n_t1_chunks, floor_mb, get_mem_avail_mb());
        return 0;
    }
#endif

    if (posix_memalign((void **)&ec->miss_buf, 4096, (size_t)Q4_TOP_K * Q4_EXPERT_STRIDE) != 0) return -2;
    if (cache_mb > 0) {
        size_t bytes = (size_t)cache_mb * 1024ULL * 1024ULL;
        ec->n_slots = (int)(bytes / Q4_EXPERT_STRIDE);
        if (ec->n_slots > Q4_LAYERS * Q4_N_EXPERTS) ec->n_slots = Q4_LAYERS * Q4_N_EXPERTS;
        if (ec->n_slots > 0) {
            if (posix_memalign((void **)&ec->cpu_pool, 4096, (size_t)ec->n_slots * Q4_EXPERT_STRIDE) != 0) {
                ec->n_slots = 0;
            } else {
                ec->max_slots_cap = ec->n_slots;
                ec->slots    = (slot_loc_t *)calloc((size_t)ec->n_slots, sizeof(slot_loc_t));
                ec->slot_key = (int32_t *)malloc((size_t)ec->n_slots * sizeof(int32_t));
                ec->slot_lru = (uint64_t *)calloc((size_t)ec->n_slots, sizeof(uint64_t));
                for (int i = 0; i < ec->n_slots; i++) {
                    ec->slot_key[i] = -1;
                    ec->slots[i].host = ec->cpu_pool + (size_t)i * Q4_EXPERT_STRIDE;
                }
            }
        }
    }
    return 0;
}

/* Attach Elastic Tier-2 64-bit Host-RAM expert cache (bypasses 32-bit QuRT DSP VA ceiling,
 * direct O_DIRECT target with zero bounce/memcpy/flush, shrinkable via plain free()!) */
static void expert_cache_attach_tier2(expert_cache_t *ec, int max_t2_mb, int min_avail_mb) {
    if (!ec || !ec->npu_backed || !ec->slots || max_t2_mb < 64) return;
    const size_t chunk_sz = 64ULL * 1024ULL * 1024ULL;
    const int per_chunk = (int)(chunk_sz / Q4_EXPERT_STRIDE); /* 37 slots per 64 MiB chunk */
    long init_avail = get_mem_avail_mb();
    int added_mb = 0, added_slots = 0;
    while (added_mb + 64 <= max_t2_mb && ec->n_t2_chunks < Q4_MAX_T2_CHUNKS &&
           ec->n_slots + per_chunk <= ec->max_slots_cap) {
        /* Account for lazy demand-paged posix_memalign so MemAvail stays >= min_avail_mb even at 100% fill! */
        long cur_avail = get_mem_avail_mb();
        long eff_avail = (init_avail - added_mb < cur_avail) ? (init_avail - added_mb) : cur_avail;
        if (eff_avail < (long)(min_avail_mb + 64)) break;
        int ci = ec->n_t2_chunks++;
        ec->t2_chunks[ci] = NULL;
        int got = 0;
        for (int s = 0; s < per_chunk; s++) {
            uint8_t *slot_buf = NULL;
            if (posix_memalign((void **)&slot_buf, 4096, Q4_EXPERT_STRIDE) != 0 || !slot_buf) break;
            int idx = ec->n_slots++;
            ec->slots[idx] = (slot_loc_t){ slot_buf, 0u, -1, 0u };
            ec->slot_key[idx] = -1;
            ec->slot_lru[idx] = 0;
            if (ec->slot_dirty) ec->slot_dirty[idx] = 0;
            got++;
        }
        if (got == 0) { ec->n_t2_chunks--; break; }
        ec->t2_chunk_slots[ci] = got;
        added_mb += (int)(((size_t)got * Q4_EXPERT_STRIDE) / (1024ULL * 1024ULL));
        added_slots += got;
        if (got < per_chunk) break;
    }
    if (added_slots > 0) {
        HEXA_LOG("[NPU-MOE-TIER2] Attached %d Host-RAM slots (%d MB, %d chunks) -> total %d RAM slots | MemAvail=%ld MB (est_full=%ld MB)",
                 added_slots, added_mb, ec->n_t2_chunks, ec->n_slots, get_mem_avail_mb(), init_avail - added_mb);
    }
}

static void io_pool_wait_copy(void);
static void q4_batch_drain_io_before_ec_change(void);

static void expert_cache_shrink_tier2(expert_cache_t *ec, int keep_chunks) {
    if (!ec || keep_chunks < 0) return;
    q4_batch_drain_io_before_ec_change();
    while (ec->n_t2_chunks > keep_chunks) {
        int ci = --ec->n_t2_chunks;
        int cnt = ec->t2_chunk_slots[ci];
        int start = ec->n_slots - cnt;
        for (int s = start; s < ec->n_slots; s++) {
            int k = ec->slot_key[s];
            if (k >= 0 && ec->key_to_slot[k] == s) ec->key_to_slot[k] = -1;
            ec->slot_key[s] = -1;
            ec->slot_lru[s] = 0;
            if (!ec->t2_chunks[ci]) { free(ec->slots[s].host); ec->slots[s].host = NULL; }
        }
        ec->n_slots = start;
        free(ec->t2_chunks[ci]);
        ec->t2_chunks[ci] = NULL;
        ec->t2_chunk_slots[ci] = 0;
    }
}

/* Dalga 1: Unmap tail 256 MB Tier-1 ION chunks safely via DSP do_unmap_chunk + fastrpc_munmap + rpcmem_free.
 * Preserves at least 1 Tier-1 chunk so NPU hit/victim invariants stay valid; returns freed MB. */
static size_t expert_cache_shrink_t1(q4_expert_cache_t *ec, size_t target_free_mb) {
#ifdef Q4_HAS_HEXAGON_NPU
    if (!ec || !ec->npu_backed || !ec->npu || !ec->npu->enabled || target_free_mb == 0u) return 0u;
    q4_batch_drain_io_before_ec_change();
    size_t freed_mb = 0u;
    while (freed_mb < target_free_mb && ec->n_t1_chunks > 1) {
        int ci = ec->n_t1_chunks - 1;
        int cnt = ec->t1_chunk_slots[ci];
        npu_chunk_t ch = ec->t1_chunks[ci];
        if (cnt <= 0 || cnt > ec->n_tier1) break;
        if (npu_unmap_chunk(ec->npu, ch.dsp_va) != 0) break;

        int start = ec->n_tier1 - cnt;
        for (int s = start; s < ec->n_tier1; s++) {
            int k = ec->slot_key[s];
            if (k >= 0 && ec->key_to_slot[k] == s) ec->key_to_slot[k] = -1;
            ec->slot_key[s] = -1;
            ec->slot_lru[s] = 0;
            if (ec->slot_dirty) ec->slot_dirty[s] = 0;
        }
        int n_t2 = ec->n_slots - ec->n_tier1;
        if (n_t2 > 0) {
            for (int i = 0; i < n_t2; i++) {
                int old_idx = ec->n_tier1 + i;
                int new_idx = start + i;
                ec->slots[new_idx]    = ec->slots[old_idx];
                ec->slot_key[new_idx] = ec->slot_key[old_idx];
                ec->slot_lru[new_idx] = ec->slot_lru[old_idx];
                if (ec->slot_dirty) ec->slot_dirty[new_idx] = ec->slot_dirty[old_idx];
                int k = ec->slot_key[new_idx];
                if (k >= 0 && ec->key_to_slot[k] == old_idx) ec->key_to_slot[k] = new_idx;
            }
            for (int s = start + n_t2; s < ec->n_slots; s++) {
                ec->slot_key[s] = -1;
                ec->slot_lru[s] = 0;
                if (ec->slot_dirty) ec->slot_dirty[s] = 0;
                memset(&ec->slots[s], 0, sizeof(slot_loc_t));
            }
        }
        ec->n_tier1 -= cnt;
        ec->n_slots -= cnt;
        ec->n_t1_chunks--;
        ec->t1_chunk_slots[ci] = 0;
        memset(&ec->t1_chunks[ci], 0, sizeof(npu_chunk_t));
        freed_mb += ch.size >> 20;
    }
    if (freed_mb > 0u) {
        HEXA_LOG("[NPU-MOE-T1-TRIM] Freed %zu MB ION -> t1=%d slots (%d chunks), t2=%d slots | MemAvail=%ld MB",
                 freed_mb, ec->n_tier1, ec->n_t1_chunks, ec->n_slots - ec->n_tier1, get_mem_avail_mb());
    }
    return freed_mb;
#else
    (void)ec; (void)target_free_mb;
    return 0u;
#endif
}

/* ---------------- Quantized Affine GEMV Kernels (ARMv8.6 USDOT / ARMv8.2 SDOT + FP32 Fallback) ---------------- */
#if defined(__ARM_FEATURE_MATMUL_INT8) || defined(__ARM_FEATURE_DOTPROD)
#define Q4_HAS_ARM_DOT 1
static inline int32x4_t q4_usdot_u4_6(int32x4_t acc, uint8x16_t wu, int8x16_t xs) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return vusdotq_s32(acc, wu, xs);
#else
    /* wu lanes are in [0, 63] <= 127: reinterpreting as int8 is bit-exact! */
    return vdotq_s32(acc, vreinterpretq_s8_u8(wu), xs);
#endif
}
static inline int32x4_t q4_usdot_u8(int32x4_t acc, uint8x16_t wu, int8x16_t xs) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return vusdotq_s32(acc, wu, xs);
#else
    /* (int8_t)(wu ^ 0x80) == (int)wu - 128; add 128 * xq->sq[g] at group reduction */
    int8x16_t ws = vreinterpretq_s8_u8(veorq_u8(wu, vdupq_n_u8(0x80)));
    return vdotq_s32(acc, ws, xs);
#endif
}
static inline int32_t q4_u8_bias(int32_t sq_g) {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    (void)sq_g;
    return 0;
#else
    return sq_g << 7;
#endif
}
#endif

typedef struct {
    int8_t  q[Q4_CD];
    float   sc[Q4_CD / 64];
    float   sx[Q4_CD / 64];
    int32_t sq[Q4_CD / 64];
    int     gs;
} xq_cpu_t;

static void quantize_x_cpu(const float *x, int K, int gs, xq_cpu_t *xq) {
    int ng = K / gs;
    xq->gs = gs;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * gs;
        float max_a = 0.0f, sum_x = 0.0f;
#if defined(__aarch64__)
        float32x4_t vmax = vdupq_n_f32(0.0f), vsum = vdupq_n_f32(0.0f);
        for (int i = 0; i < gs; i += 4) {
            float32x4_t v = vld1q_f32(xg + i);
            vsum = vaddq_f32(vsum, v);
            vmax = vmaxq_f32(vmax, vabsq_f32(v));
        }
        max_a = vmaxvq_f32(vmax);
        sum_x = vaddvq_f32(vsum);
#else
        for (int i = 0; i < gs; i++) {
            float v = xg[i]; sum_x += v;
            float a = fabsf(v); if (a > max_a) max_a = a;
        }
#endif
        float sc = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
        float inv_sc = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
        xq->sc[g] = sc; xq->sx[g] = sum_x;
        int8_t *qg = xq->q + g * gs;
#if defined(__aarch64__)
        float32x4_t vinv = vdupq_n_f32(inv_sc);
#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
        int32x4_t vsq = vdupq_n_s32(0);
        const int8x16_t vones = vdupq_n_s8(1);
#endif
        for (int i = 0; i < gs; i += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i +  0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i +  4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i +  8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xg + i + 12), vinv));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t qv = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            vst1q_s8(qg + i, qv);
#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
            vsq = vdotq_s32(vsq, qv, vones);
#endif
        }
#if defined(__ARM_FEATURE_DOTPROD) && !defined(__ARM_FEATURE_MATMUL_INT8)
        xq->sq[g] = vaddvq_s32(vsq);
#else
        xq->sq[g] = 0;
#endif
#else
        int32_t sq_acc = 0;
        for (int i = 0; i < gs; i++) {
            int iv = (int)lrintf(xg[i] * inv_sc);
            if (iv > 127) iv = 127; if (iv < -127) iv = -127;
            qg[i] = (int8_t)iv;
            sq_acc += iv;
        }
        xq->sq[g] = sq_acc;
#endif
    }
}

typedef struct {
    const qmat_t *m;
    const float *x;
    const xq_cpu_t *xq;
    float *y;
} gemv_ctx_t;

static void gemv_q8_slice(int tid, int nt, void *vctx) {
    const gemv_ctx_t *c = (const gemv_ctx_t *)vctx;
    const qmat_t *m = c->m;
    const int M = m->out_dim, K = m->in_dim, gs = m->group_size;
    const int ng = K / gs;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const uint8_t *w8 = (const uint8_t *)m->w;
    const xq_cpu_t *xq = c->xq;

    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = w8 + (size_t)r * (size_t)K;
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
        float acc = 0.0f;
#if defined(Q4_HAS_ARM_DOT)
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg = wr + g * gs;
            const int8_t  *qg = xq->q + g * gs;
            int32x4_t vd0 = vdupq_n_s32(0), vd1 = vdupq_n_s32(0);
            for (int i = 0; i < gs; i += 32) {
                vd0 = q4_usdot_u8(vd0, vld1q_u8(wg + i),      vld1q_s8(qg + i));
                vd1 = q4_usdot_u8(vd1, vld1q_u8(wg + i + 16), vld1q_s8(qg + i + 16));
            }
            int32_t dot = vaddvq_s32(vaddq_s32(vd0, vd1)) + q4_u8_bias(xq->sq[g]);
            acc += (bf16_to_f32(sr[g]) * xq->sc[g]) * (float)dot + bf16_to_f32(br[g]) * xq->sx[g];
        }
#else
        const float *x = c->x; (void)xq;
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0.0f, sx = 0.0f;
            for (int i = 0; i < gs; i++) { sw += (float)wr[g * gs + i] * x[g * gs + i]; sx += x[g * gs + i]; }
            acc += sc * sw + bi * sx;
        }
#endif
        c->y[r] = acc;
    }
}

static void gemv_q4_g64_slice(int tid, int nt, void *vctx) {
    const gemv_ctx_t *c = (const gemv_ctx_t *)vctx;
    const qmat_t *m = c->m;
    const int M = m->out_dim, K = m->in_dim, ng = K / 64;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const uint8_t *w4 = (const uint8_t *)m->w;
    const xq_cpu_t *xq = c->xq;

    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = w4 + (size_t)r * (size_t)(K / 2);
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
        float acc = 0.0f;
#if defined(Q4_HAS_ARM_DOT)
        const uint8x16_t mask0f = vdupq_n_u8(0x0f);
        for (int g = 0; g < ng; g++) {
            const uint8_t *wg = wr + g * 32;
            const int8_t  *qg = xq->q + g * 64;
            uint8x16_t r0v = vld1q_u8(wg), r1v = vld1q_u8(wg + 16);
            uint8x16x2_t z0 = vzipq_u8(vandq_u8(r0v, mask0f), vshrq_n_u8(r0v, 4));
            uint8x16x2_t z1 = vzipq_u8(vandq_u8(r1v, mask0f), vshrq_n_u8(r1v, 4));
            int32x4_t vd0 = q4_usdot_u4_6(vdupq_n_s32(0), z0.val[0], vld1q_s8(qg +  0));
            int32x4_t vd1 = q4_usdot_u4_6(vdupq_n_s32(0), z0.val[1], vld1q_s8(qg + 16));
            vd0 = q4_usdot_u4_6(vd0, z1.val[0], vld1q_s8(qg + 32));
            vd1 = q4_usdot_u4_6(vd1, z1.val[1], vld1q_s8(qg + 48));
            int32_t dot = vaddvq_s32(vaddq_s32(vd0, vd1));
            acc += (bf16_to_f32(sr[g]) * xq->sc[g]) * (float)dot + bf16_to_f32(br[g]) * xq->sx[g];
        }
#else
        const float *x = c->x; (void)xq;
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0.0f, sx = 0.0f;
            for (int i = 0; i < 32; i++) {
                uint8_t byte = wr[g * 32 + i];
                sw += (float)(byte & 0x0f) * x[g * 64 + 2 * i] + (float)(byte >> 4) * x[g * 64 + 2 * i + 1];
                sx += x[g * 64 + 2 * i] + x[g * 64 + 2 * i + 1];
            }
            acc += sc * sw + bi * sx;
        }
#endif
        c->y[r] = acc;
    }
}

static void gemv_q6_g64_slice(int tid, int nt, void *vctx) {
    const gemv_ctx_t *c = (const gemv_ctx_t *)vctx;
    const qmat_t *m = c->m;
    const int M = m->out_dim, K = m->in_dim, ng = K / 64, u32_per_row = (K * 6) / 32;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const xq_cpu_t *xq = c->xq;

    for (int r = r0; r < r1; r++) {
        const uint32_t *wr = m->w + (size_t)r * (size_t)u32_per_row;
        const uint16_t *sr = m->s + (size_t)r * (size_t)ng;
        const uint16_t *br = m->b + (size_t)r * (size_t)ng;
        float acc = 0.0f;
#if defined(Q4_HAS_ARM_DOT)
        for (int g = 0; g < ng; g++) {
            const uint32_t *wg = wr + g * 12;
            const int8_t *qg = xq->q + g * 64;
            int32x4_t vd = vdupq_n_s32(0);
            uint8_t u[16] __attribute__((aligned(16)));
            for (int k = 0; k < 4; k++) {
                uint32_t w0 = wg[3 * k + 0], w1 = wg[3 * k + 1], w2 = wg[3 * k + 2];
                u[0]  = (uint8_t)( w0        & 63u); u[1]  = (uint8_t)((w0 >>  6) & 63u);
                u[2]  = (uint8_t)((w0 >> 12) & 63u); u[3]  = (uint8_t)((w0 >> 18) & 63u);
                u[4]  = (uint8_t)((w0 >> 24) & 63u); u[5]  = (uint8_t)(((w0 >> 30) | (w1 << 2)) & 63u);
                u[6]  = (uint8_t)((w1 >>  4) & 63u); u[7]  = (uint8_t)((w1 >> 10) & 63u);
                u[8]  = (uint8_t)((w1 >> 16) & 63u); u[9]  = (uint8_t)((w1 >> 22) & 63u);
                u[10] = (uint8_t)(((w1 >> 28) | (w2 << 4)) & 63u); u[11] = (uint8_t)((w2 >>  2) & 63u);
                u[12] = (uint8_t)((w2 >>  8) & 63u); u[13] = (uint8_t)((w2 >> 14) & 63u);
                u[14] = (uint8_t)((w2 >> 20) & 63u); u[15] = (uint8_t)((w2 >> 26) & 63u);
                vd = q4_usdot_u4_6(vd, vld1q_u8(u), vld1q_s8(qg + k * 16));
            }
            int32_t dot = vaddvq_s32(vd);
            acc += (bf16_to_f32(sr[g]) * xq->sc[g]) * (float)dot + bf16_to_f32(br[g]) * xq->sx[g];
        }
#else
        const float *x = c->x; (void)xq;
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0.0f, sx = 0.0f;
            const uint32_t *wg = wr + g * 12;
            const float *xg = x + g * 64;
            for (int k = 0; k < 4; k++) {
                uint32_t w0 = wg[3 * k + 0], w1 = wg[3 * k + 1], w2 = wg[3 * k + 2];
                const float *xp = xg + k * 16;
                uint32_t q[16] = {
                    w0 & 63u, (w0 >> 6) & 63u, (w0 >> 12) & 63u, (w0 >> 18) & 63u,
                    (w0 >> 24) & 63u, ((w0 >> 30) | (w1 << 2)) & 63u, (w1 >> 4) & 63u, (w1 >> 10) & 63u,
                    (w1 >> 16) & 63u, (w1 >> 22) & 63u, ((w1 >> 28) | (w2 << 4)) & 63u, (w2 >> 2) & 63u,
                    (w2 >> 8) & 63u, (w2 >> 14) & 63u, (w2 >> 20) & 63u, (w2 >> 26) & 63u
                };
                for (int j = 0; j < 16; j++) { sw += (float)q[j] * xp[j]; sx += xp[j]; }
            }
            acc += sc * sw + bi * sx;
        }
#endif
        c->y[r] = acc;
    }
}

static void gemv_q4_tile32_slice(int tid, int nt, void *vctx) {
    const gemv_ctx_t *c = (const gemv_ctx_t *)vctx;
    const qmat_t *m = c->m;
    const int M = m->out_dim, K = m->in_dim, ng = K >> 6;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const uint8_t *base = (const uint8_t *)m->w;
    const xq_cpu_t *xq = c->xq;

    for (int row = r0; row < r1; row++) {
        const int t = row >> 5, r = row & 31;
        const uint8_t *tbase = base + (size_t)t * (size_t)ng * Q4_T32_GRP_BYTES;
        float acc = 0.0f;
#if defined(Q4_HAS_ARM_DOT)
        const uint8x16_t mask0f = vdupq_n_u8(0x0f);
        for (int g = 0; g < ng; g++) {
            const uint8_t *grp = tbase + (size_t)g * Q4_T32_GRP_BYTES;
            const uint16_t *sb = (const uint16_t *)(grp + Q4_T32_W_PER_GRP);
            uint32_t w32[8] __attribute__((aligned(16)));
            for (int p = 0; p < 8; p++) w32[p] = *(const uint32_t *)(grp + (size_t)p * 128u + (size_t)r * 4u);
            const uint8_t *wg = (const uint8_t *)w32;
            const int8_t  *qg = xq->q + g * 64;
            uint8x16_t r0v = vld1q_u8(wg), r1v = vld1q_u8(wg + 16);
            uint8x16x2_t z0 = vzipq_u8(vandq_u8(r0v, mask0f), vshrq_n_u8(r0v, 4));
            uint8x16x2_t z1 = vzipq_u8(vandq_u8(r1v, mask0f), vshrq_n_u8(r1v, 4));
            int32x4_t vd0 = q4_usdot_u4_6(vdupq_n_s32(0), z0.val[0], vld1q_s8(qg +  0));
            int32x4_t vd1 = q4_usdot_u4_6(vdupq_n_s32(0), z0.val[1], vld1q_s8(qg + 16));
            vd0 = q4_usdot_u4_6(vd0, z1.val[0], vld1q_s8(qg + 32));
            vd1 = q4_usdot_u4_6(vd1, z1.val[1], vld1q_s8(qg + 48));
            int32_t dot = vaddvq_s32(vaddq_s32(vd0, vd1));
            acc += (bf16_to_f32(sb[r]) * xq->sc[g]) * (float)dot + bf16_to_f32(sb[32 + r]) * xq->sx[g];
        }
#else
        const float *x = c->x; (void)xq;
        for (int g = 0; g < ng; g++) {
            const uint8_t *grp = tbase + (size_t)g * Q4_T32_GRP_BYTES;
            const uint16_t *sb = (const uint16_t *)(grp + Q4_T32_W_PER_GRP);
            float sc = bf16_to_f32(sb[r]), bi = bf16_to_f32(sb[32 + r]), sw = 0.0f, sx = 0.0f;
            for (int p = 0; p < 8; p++) {
                const uint8_t *w4 = grp + (size_t)p * 128u + (size_t)r * 4u;
                for (int j = 0; j < 4; j++) {
                    int idx = g * 64 + p * 8 + j * 2;
                    sw += (float)(w4[j] & 0x0f) * x[idx] + (float)(w4[j] >> 4) * x[idx + 1];
                    sx += x[idx] + x[idx + 1];
                }
            }
            acc += sc * sw + bi * sx;
        }
#endif
        c->y[row] = acc;
    }
}

static void qmat_gemv_cpu(cpu_pool_t *pool, const qmat_t *m, const float *x, float *y) {
    xq_cpu_t xq;
#if defined(Q4_HAS_ARM_DOT)
    quantize_x_cpu(x, m->in_dim, m->group_size, &xq);
#endif
    gemv_ctx_t ctx = { m, x, &xq, y };
    if (m->bits == 8) {
        if (m->out_dim < 64) gemv_q8_slice(0, 1, &ctx);
        else cpu_pool_run(pool, gemv_q8_slice, &ctx);
    } else if (m->bits == 4) {
        cpu_pool_run(pool, m->tile32_va ? gemv_q4_tile32_slice : gemv_q4_g64_slice, &ctx);
    } else if (m->bits == 6) {
        cpu_pool_run(pool, gemv_q6_g64_slice, &ctx);
    }
}

static inline void cpu_top48_insert(q4_top_ent_t *arr, float *thresh, int *min_idx, int32_t id, float val) {
    arr[*min_idx].id  = id;
    arr[*min_idx].val = val;
    float mv = arr[0].val;
    int   mi = 0;
    for (int k = 1; k < Q4_LM_TOPK; k++) {
        if (arr[k].val < mv) { mv = arr[k].val; mi = k; }
    }
    *thresh  = mv;
    *min_idx = mi;
}

static inline void cpu_top48_sort_desc(q4_top_ent_t *arr, int n) {
    for (int i = 1; i < n; i++) {
        q4_top_ent_t key = arr[i];
        int j = i - 1;
        while (j >= 0 && arr[j].val < key.val) { arr[j + 1] = arr[j]; j--; }
        arr[j + 1] = key;
    }
}

typedef struct {
    const uint8_t  *w;  /* Q6S [M x 1536] */
    const uint16_t *s;  /* BF16 [M x 32] */
    const uint16_t *b;  /* BF16 [M x 32] */
    int M;
    int row_base;
    int B;
    const float    *x_all;
    const xq_cpu_t *xqs;
    q4_top_ent_t    top[MAX_CPU_THREADS][4][Q4_LM_TOPK];
} lm_cpu_q6s_ctx_t;

static void lm_cpu_q6s_top48_worker(int tid, int nt, void *vctx) {
    lm_cpu_q6s_ctx_t *c = (lm_cpu_q6s_ctx_t *)vctx;
    const int M = c->M, B = c->B, rbase = c->row_base;
    const int r0 = (M * tid) / nt, r1 = (M * (tid + 1)) / nt;
    const uint8_t  *W = c->w;
    const uint16_t *S = c->s, *Bptr = c->b;

    float th[4];
    int   mi[4];
    for (int b = 0; b < B; b++) {
        for (int k = 0; k < Q4_LM_TOPK; k++) { c->top[tid][b][k].id = -1; c->top[tid][b][k].val = -1e30f; }
        th[b] = -1e30f; mi[b] = 0;
    }

#if defined(Q4_HAS_ARM_DOT)
    const uint8x16_t m0f = vdupq_n_u8(0x0f);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m30 = vdupq_n_u8(0x30);

    if (B == 1) {
        const xq_cpu_t *q0 = &c->xqs[0];
        q4_top_ent_t *arr0 = c->top[tid][0];
        float th0 = -1e30f;
        int   mi0 = 0;
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t  *wr0 = W + (size_t)r * 1536u, *wr1 = wr0 + 1536u;
            if (r + 4 < r1) __builtin_prefetch(wr0 + 4 * 1536u, 0, 0);
            const uint16_t *sr0 = S + (size_t)r * 32u, *sr1 = sr0 + 32;
            const uint16_t *br0 = Bptr + (size_t)r * 32u, *br1 = br0 + 32;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int g = 0; g < 32; g++) {
                const int8_t *qg = q0->q + g * 64;
                int8x16_t x0 = vld1q_s8(qg), x1 = vld1q_s8(qg + 16), x2 = vld1q_s8(qg + 32), x3 = vld1q_s8(qg + 48);
                float qsc = q0->sc[g], qsx = q0->sx[g];

                const uint8_t *wg = wr0 + g * 48;
                uint8x16_t vlo0 = vld1q_u8(wg), vlo1 = vld1q_u8(wg + 16), vhi = vld1q_u8(wg + 32);
                uint8x16_t w0 = vorrq_u8(vandq_u8(vlo0, m0f), vshlq_n_u8(vandq_u8(vhi, m03), 4));
                uint8x16_t w1 = vorrq_u8(vshrq_n_u8(vlo0, 4), vandq_u8(vshlq_n_u8(vhi, 2), m30));
                uint8x16_t w2 = vorrq_u8(vandq_u8(vlo1, m0f), vandq_u8(vhi, m30));
                uint8x16_t w3 = vorrq_u8(vshrq_n_u8(vlo1, 4), vandq_u8(vshrq_n_u8(vhi, 2), m30));
                int32x4_t d0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, x0), w2, x2);
                int32x4_t d1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, x1), w3, x3);
                acc0 += (bf16_to_f32(sr0[g]) * qsc) * (float)vaddvq_s32(vaddq_s32(d0, d1)) + bf16_to_f32(br0[g]) * qsx;

                wg = wr1 + g * 48;
                vlo0 = vld1q_u8(wg); vlo1 = vld1q_u8(wg + 16); vhi = vld1q_u8(wg + 32);
                w0 = vorrq_u8(vandq_u8(vlo0, m0f), vshlq_n_u8(vandq_u8(vhi, m03), 4));
                w1 = vorrq_u8(vshrq_n_u8(vlo0, 4), vandq_u8(vshlq_n_u8(vhi, 2), m30));
                w2 = vorrq_u8(vandq_u8(vlo1, m0f), vandq_u8(vhi, m30));
                w3 = vorrq_u8(vshrq_n_u8(vlo1, 4), vandq_u8(vshrq_n_u8(vhi, 2), m30));
                d0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, x0), w2, x2);
                d1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, x1), w3, x3);
                acc1 += (bf16_to_f32(sr1[g]) * qsc) * (float)vaddvq_s32(vaddq_s32(d0, d1)) + bf16_to_f32(br1[g]) * qsx;
            }
            if (__builtin_expect(acc0 > th0, 0)) cpu_top48_insert(arr0, &th0, &mi0, rbase + r + 0, acc0);
            if (__builtin_expect(acc1 > th0, 0)) cpu_top48_insert(arr0, &th0, &mi0, rbase + r + 1, acc1);
        }
        for (; r < r1; r++) {
            const uint8_t  *wr = W + (size_t)r * 1536u;
            const uint16_t *sr = S + (size_t)r * 32u, *br = Bptr + (size_t)r * 32u;
            float acc = 0.0f;
            for (int g = 0; g < 32; g++) {
                const uint8_t *wg = wr + g * 48;
                const int8_t  *qg = q0->q + g * 64;
                uint8x16_t vlo0 = vld1q_u8(wg), vlo1 = vld1q_u8(wg + 16), vhi = vld1q_u8(wg + 32);
                uint8x16_t w0 = vorrq_u8(vandq_u8(vlo0, m0f), vshlq_n_u8(vandq_u8(vhi, m03), 4));
                uint8x16_t w1 = vorrq_u8(vshrq_n_u8(vlo0, 4), vandq_u8(vshlq_n_u8(vhi, 2), m30));
                uint8x16_t w2 = vorrq_u8(vandq_u8(vlo1, m0f), vandq_u8(vhi, m30));
                uint8x16_t w3 = vorrq_u8(vshrq_n_u8(vlo1, 4), vandq_u8(vshrq_n_u8(vhi, 2), m30));
                int32x4_t d0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, vld1q_s8(qg)), w2, vld1q_s8(qg + 32));
                int32x4_t d1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, vld1q_s8(qg + 16)), w3, vld1q_s8(qg + 48));
                acc += (bf16_to_f32(sr[g]) * q0->sc[g]) * (float)vaddvq_s32(vaddq_s32(d0, d1)) + bf16_to_f32(br[g]) * q0->sx[g];
            }
            if (__builtin_expect(acc > th0, 0)) cpu_top48_insert(arr0, &th0, &mi0, rbase + r, acc);
        }
        return;
    } else if (B == 2) {
        const xq_cpu_t *q0 = &c->xqs[0], *q1 = &c->xqs[1];
        q4_top_ent_t *arr0 = c->top[tid][0], *arr1 = c->top[tid][1];
        float th0 = -1e30f, th1 = -1e30f;
        int   mi0 = 0,      mi1 = 0;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = W + (size_t)r * 1536u;
            if (r + 4 < r1) __builtin_prefetch(wr + 4 * 1536u, 0, 0);
            const uint16_t *sr = S + (size_t)r * 32u, *br = Bptr + (size_t)r * 32u;
            float a0 = 0.0f, a1 = 0.0f;
            for (int g = 0; g < 32; g++) {
                const uint8_t *wg = wr + g * 48;
                uint8x16_t vlo0 = vld1q_u8(wg), vlo1 = vld1q_u8(wg + 16), vhi = vld1q_u8(wg + 32);
                uint8x16_t w0 = vorrq_u8(vandq_u8(vlo0, m0f), vshlq_n_u8(vandq_u8(vhi, m03), 4));
                uint8x16_t w1 = vorrq_u8(vshrq_n_u8(vlo0, 4), vandq_u8(vshlq_n_u8(vhi, 2), m30));
                uint8x16_t w2 = vorrq_u8(vandq_u8(vlo1, m0f), vandq_u8(vhi, m30));
                uint8x16_t w3 = vorrq_u8(vshrq_n_u8(vlo1, 4), vandq_u8(vshrq_n_u8(vhi, 2), m30));
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                const int go = g * 64;

                const int8_t *p0 = q0->q + go;
                int32x4_t d0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, vld1q_s8(p0)), w2, vld1q_s8(p0 + 32));
                int32x4_t e0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, vld1q_s8(p0 + 16)), w3, vld1q_s8(p0 + 48));
                a0 += (fs * q0->sc[g]) * (float)vaddvq_s32(vaddq_s32(d0, e0)) + fb * q0->sx[g];

                const int8_t *p1 = q1->q + go;
                int32x4_t d1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, vld1q_s8(p1)), w2, vld1q_s8(p1 + 32));
                int32x4_t e1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, vld1q_s8(p1 + 16)), w3, vld1q_s8(p1 + 48));
                a1 += (fs * q1->sc[g]) * (float)vaddvq_s32(vaddq_s32(d1, e1)) + fb * q1->sx[g];
            }
            int32_t gid = rbase + r;
            if (__builtin_expect(a0 > th0, 0)) cpu_top48_insert(arr0, &th0, &mi0, gid, a0);
            if (__builtin_expect(a1 > th1, 0)) cpu_top48_insert(arr1, &th1, &mi1, gid, a1);
        }
        return;
    } else if (B == 3) {
        const xq_cpu_t *q0 = &c->xqs[0], *q1 = &c->xqs[1], *q2 = &c->xqs[2];
        q4_top_ent_t *arr0 = c->top[tid][0], *arr1 = c->top[tid][1], *arr2 = c->top[tid][2];
        float th0 = -1e30f, th1 = -1e30f, th2 = -1e30f;
        int   mi0 = 0,      mi1 = 0,      mi2 = 0;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = W + (size_t)r * 1536u;
            if (r + 4 < r1) __builtin_prefetch(wr + 4 * 1536u, 0, 0);
            const uint16_t *sr = S + (size_t)r * 32u, *br = Bptr + (size_t)r * 32u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            for (int g = 0; g < 32; g++) {
                const uint8_t *wg = wr + g * 48;
                uint8x16_t vlo0 = vld1q_u8(wg), vlo1 = vld1q_u8(wg + 16), vhi = vld1q_u8(wg + 32);
                uint8x16_t w0 = vorrq_u8(vandq_u8(vlo0, m0f), vshlq_n_u8(vandq_u8(vhi, m03), 4));
                uint8x16_t w1 = vorrq_u8(vshrq_n_u8(vlo0, 4), vandq_u8(vshlq_n_u8(vhi, 2), m30));
                uint8x16_t w2 = vorrq_u8(vandq_u8(vlo1, m0f), vandq_u8(vhi, m30));
                uint8x16_t w3 = vorrq_u8(vshrq_n_u8(vlo1, 4), vandq_u8(vshrq_n_u8(vhi, 2), m30));
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                const int go = g * 64;

                const int8_t *p0 = q0->q + go;
                int32x4_t d0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, vld1q_s8(p0)), w2, vld1q_s8(p0 + 32));
                int32x4_t e0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, vld1q_s8(p0 + 16)), w3, vld1q_s8(p0 + 48));
                a0 += (fs * q0->sc[g]) * (float)vaddvq_s32(vaddq_s32(d0, e0)) + fb * q0->sx[g];

                const int8_t *p1 = q1->q + go;
                int32x4_t d1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, vld1q_s8(p1)), w2, vld1q_s8(p1 + 32));
                int32x4_t e1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, vld1q_s8(p1 + 16)), w3, vld1q_s8(p1 + 48));
                a1 += (fs * q1->sc[g]) * (float)vaddvq_s32(vaddq_s32(d1, e1)) + fb * q1->sx[g];

                const int8_t *p2 = q2->q + go;
                int32x4_t d2 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, vld1q_s8(p2)), w2, vld1q_s8(p2 + 32));
                int32x4_t e2 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, vld1q_s8(p2 + 16)), w3, vld1q_s8(p2 + 48));
                a2 += (fs * q2->sc[g]) * (float)vaddvq_s32(vaddq_s32(d2, e2)) + fb * q2->sx[g];
            }
            int32_t gid = rbase + r;
            if (__builtin_expect(a0 > th0, 0)) cpu_top48_insert(arr0, &th0, &mi0, gid, a0);
            if (__builtin_expect(a1 > th1, 0)) cpu_top48_insert(arr1, &th1, &mi1, gid, a1);
            if (__builtin_expect(a2 > th2, 0)) cpu_top48_insert(arr2, &th2, &mi2, gid, a2);
        }
        return;
    }
    for (int r = r0; r < r1; r++) {
        const uint8_t  *wr = W + (size_t)r * 1536u;
        const uint16_t *sr = S + (size_t)r * 32u, *br = Bptr + (size_t)r * 32u;
        float acc[4] = {0, 0, 0, 0};
        for (int g = 0; g < 32; g++) {
            const uint8_t *wg = wr + g * 48;
            uint8x16_t vlo0 = vld1q_u8(wg), vlo1 = vld1q_u8(wg + 16), vhi = vld1q_u8(wg + 32);
            uint8x16_t w0 = vorrq_u8(vandq_u8(vlo0, m0f), vshlq_n_u8(vandq_u8(vhi, m03), 4));
            uint8x16_t w1 = vorrq_u8(vshrq_n_u8(vlo0, 4), vandq_u8(vshlq_n_u8(vhi, 2), m30));
            uint8x16_t w2 = vorrq_u8(vandq_u8(vlo1, m0f), vandq_u8(vhi, m30));
            uint8x16_t w3 = vorrq_u8(vshrq_n_u8(vlo1, 4), vandq_u8(vshrq_n_u8(vhi, 2), m30));
            float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
            for (int b = 0; b < B; b++) {
                const xq_cpu_t *qb = &c->xqs[b];
                const int8_t *pb = qb->q + g * 64;
                int32x4_t d0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, vld1q_s8(pb)), w2, vld1q_s8(pb + 32));
                int32x4_t d1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, vld1q_s8(pb + 16)), w3, vld1q_s8(pb + 48));
                acc[b] += (fs * qb->sc[g]) * (float)vaddvq_s32(vaddq_s32(d0, d1)) + fb * qb->sx[g];
            }
        }
        int32_t gid = rbase + r;
        for (int b = 0; b < B; b++) {
            if (__builtin_expect(acc[b] > th[b], 0)) cpu_top48_insert(c->top[tid][b], &th[b], &mi[b], gid, acc[b]);
        }
    }
#else
    for (int r = r0; r < r1; r++) {
        const uint8_t  *wr = W + (size_t)r * 1536u;
        const uint16_t *sr = S + (size_t)r * 32u, *br = Bptr + (size_t)r * 32u;
        int32_t gid = rbase + r;
        for (int b = 0; b < B; b++) {
            const float *x = c->x_all + (size_t)b * Q4_D;
            float acc = 0.0f;
            for (int g = 0; g < 32; g++) {
                const uint8_t *wg = wr + g * 48;
                const float *xg = x + g * 64;
                float sw = 0.0f, sx = 0.0f;
                for (int i = 0; i < 16; i++) {
                    uint8_t l0 = wg[i], l1 = wg[16 + i], hi = wg[32 + i];
                    uint32_t u0 = (l0 & 0x0fu) | ((hi & 3u) << 4);
                    uint32_t u1 = (l0 >> 4)    | (((hi >> 2) & 3u) << 4);
                    uint32_t u2 = (l1 & 0x0fu) | (((hi >> 4) & 3u) << 4);
                    uint32_t u3 = (l1 >> 4)    | (((hi >> 6) & 3u) << 4);
                    sw += (float)u0 * xg[i] + (float)u1 * xg[16 + i] + (float)u2 * xg[32 + i] + (float)u3 * xg[48 + i];
                    sx += xg[i] + xg[16 + i] + xg[32 + i] + xg[48 + i];
                }
                acc += bf16_to_f32(sr[g]) * sw + bf16_to_f32(br[g]) * sx;
            }
            if (__builtin_expect(acc > th[b], 0)) cpu_top48_insert(c->top[tid][b], &th[b], &mi[b], gid, acc);
        }
    }
#endif
}

/* Parallel BF16 GEMV for MoE Router (256 x 2048) */
typedef struct {
    const uint16_t *w;
    int M, K;
    const float *x;
    float *y;
} bf16_ctx_t;

static void bf16_gemv_slice(int tid, int nt, void *vctx) {
    const bf16_ctx_t *c = (const bf16_ctx_t *)vctx;
    int r0 = (c->M * tid) / nt, r1 = (c->M * (tid + 1)) / nt;
    for (int r = r0; r < r1; r++) {
        const uint16_t *wr = c->w + (size_t)r * (size_t)c->K;
#if defined(__aarch64__)
        float32x4_t va0 = vdupq_n_f32(0.0f), va1 = vdupq_n_f32(0.0f);
        for (int col = 0; col < c->K; col += 8) {
            uint16x8_t b16 = vld1q_u16(wr + col);
            float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b16), 16));
            float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b16), 16));
            va0 = vfmaq_f32(va0, f0, vld1q_f32(c->x + col));
            va1 = vfmaq_f32(va1, f1, vld1q_f32(c->x + col + 4));
        }
        c->y[r] = vaddvq_f32(vaddq_f32(va0, va1));
#else
        float acc = 0.0f;
        for (int col = 0; col < c->K; col++) acc += bf16_to_f32(wr[col]) * c->x[col];
        c->y[r] = acc;
#endif
    }
}

static void bf16_gemv_par(cpu_pool_t *pool, const uint16_t *w, int M, int K, const float *x, float *y) {
    bf16_ctx_t c = { w, M, K, x, y };
    cpu_pool_run(pool, bf16_gemv_slice, &c);
}

/* ---------------- Runtime State & Model Container ---------------- */
#define Q4_KV_PAGE_TOKENS 32
#define Q4_KV_MAX_PAGES   16384 /* up to 524,288 (512K) tokens dynamically paged via MFlashKV-Edge! */
#define Q4_KV_NOPE_GROUPS 3    /* 192 NoPE K dims = 3 x 64 */
#define Q4_KV_V_GROUPS    4    /* 256 V dims = 4 x 64 */

#if defined(__aarch64__)
typedef __fp16 q4_state_f16_t;
#else
typedef float q4_state_f16_t;
#endif

/* F2b-2: 32-token Asymmetric g64 KV page (K_rot64=INT8, K_nope192=INT4 g64, V256=INT4 g64, half-split lo32|hi32).
 * Exact 20,480 B (20 KiB = 5 x 4 KB) on ARM64 -> 64K = 400 MiB, 128K = 800 MiB across all 10 FA layers! */
typedef struct {
    int8_t         k_rot[Q4_FA_HKV][Q4_KV_PAGE_TOKENS][Q4_FA_ROTARY];            /*  4,096 B */
    uint8_t        k_nope[Q4_FA_HKV][Q4_KV_PAGE_TOKENS][Q4_KV_NOPE_GROUPS * 32]; /*  6,144 B */
    uint8_t        v_q4[Q4_FA_HKV][Q4_KV_PAGE_TOKENS][Q4_KV_V_GROUPS * 32];      /*  8,192 B */
    q4_state_f16_t k_rot_s[Q4_FA_HKV][Q4_KV_PAGE_TOKENS];                        /*    128 B */
    q4_state_f16_t k_nope_s[Q4_FA_HKV][Q4_KV_PAGE_TOKENS][Q4_KV_NOPE_GROUPS];    /*    384 B */
    q4_state_f16_t k_nope_b[Q4_FA_HKV][Q4_KV_PAGE_TOKENS][Q4_KV_NOPE_GROUPS];    /*    384 B */
    q4_state_f16_t v_s[Q4_FA_HKV][Q4_KV_PAGE_TOKENS][Q4_KV_V_GROUPS];            /*    512 B */
    q4_state_f16_t v_b[Q4_FA_HKV][Q4_KV_PAGE_TOKENS][Q4_KV_V_GROUPS];            /*    512 B */
#if defined(__aarch64__)
    uint8_t        _pad[128];
#endif
} kv_page_t;

#if defined(__aarch64__)
_Static_assert(sizeof(kv_page_t) == 20480, "kv_page_t must be exact 20 KiB on ARM64");
#endif

#include "qwen4_mflash_kv.h"

typedef struct {
    int64_t ple_prev1, ple_prev2;
    float *ple_conv_state;
    float *la_conv[Q4_LAYERS];
    q4_state_f16_t *la_S[Q4_LAYERS];
    int max_seq, pos, rope_delta;
    kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES];
    /* F2b-2: Flat contiguous INT8 QSA block keys (132 B/block -> 20.6 MiB @ 64K, 41.2 MiB @ 128K!) */
    int8_t  *qsa_bk_q[Q4_FA_NUM];
    float   *qsa_bk_s[Q4_FA_NUM];
    int      qsa_bk_cap;
    float qsa_pending_k[Q4_FA_NUM][Q4_QSA_BLOCK][Q4_QSA_HD]; /* 20 KB partial 4-tok QSA key accumulator */
    int qsa_blk_pos3d[Q4_FA_NUM][3];                         /* 3D MRoPE start pos of current 4-tok QSA block */
    float rope_inv_freq[Q4_FA_ROTARY / 2];
    /* Q4ST v4 append-only .kvlog sync tracking */
    uint64_t kvlog_epoch;
    int      kvlog_synced_pos;
    uint64_t kvlog_file_off;
    char     kvlog_path[540];
    /* F3-4: 128K APK cold-page .kvswap LMK insurance (unlinked temp file, auto-reclaimed on exit/crash!) */
    int      kvswap_fd;
    int      kvswap_n_evicted;
    uint64_t kv_swapped[Q4_FA_NUM][(Q4_KV_MAX_PAGES + 63) / 64];
    /* QSA + MFlashKV-Edge Exact-LRU 4 KiB-aligned KV Block Pool */
    q4_mflash_pool_t mflash;
} q4_state_t;

static inline uint64_t q4_new_kvlog_epoch(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    static uint64_t seq_ctr = 1u;
    uint64_t x = ((uint64_t)ts.tv_sec << 24) ^ (uint64_t)ts.tv_nsec ^ (seq_ctr++ * 0x9e3779b97f4a7c15ULL);
    return x ? x : 1ULL;
}

static void q4_qsa_ensure_cap(q4_state_t *st, int need_blocks) {
    if (need_blocks <= st->qsa_bk_cap) return;
    int new_cap = (need_blocks + 255) & ~255;
    int max_blks = (Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES) / Q4_QSA_BLOCK;
    if (new_cap > max_blks) new_cap = max_blks;
    if (new_cap <= st->qsa_bk_cap) return;
    for (int f = 0; f < Q4_FA_NUM; f++) {
        int8_t *nq = (int8_t *)realloc(st->qsa_bk_q[f], (size_t)new_cap * Q4_QSA_HD);
        float  *ns = (float  *)realloc(st->qsa_bk_s[f], (size_t)new_cap * sizeof(float));
        if (!nq || !ns) {
            if (nq) st->qsa_bk_q[f] = nq;
            if (ns) st->qsa_bk_s[f] = ns;
            HEXA_LOG("FATAL: OOM growing QSA index to %d blocks", new_cap);
#ifdef HEXA_JNI_LIB
            return;
#else
            exit(1);
#endif
        }
        memset(nq + (size_t)st->qsa_bk_cap * Q4_QSA_HD, 0, (size_t)(new_cap - st->qsa_bk_cap) * Q4_QSA_HD);
        memset(ns + (size_t)st->qsa_bk_cap, 0, (size_t)(new_cap - st->qsa_bk_cap) * sizeof(float));
        st->qsa_bk_q[f] = nq;
        st->qsa_bk_s[f] = ns;
    }
    st->qsa_bk_cap = new_cap;
}

#define Q4_QSA_SB_SIZE  16
#define Q4_QSA_SB_SHIFT 4
static inline int q4_qsa_cs_enabled(void) { return 0; }
static inline void q4_qsa_update_superblock(q4_state_t *st, int fi, int sb) { (void)st; (void)fi; (void)sb; }
static inline void q4_qsa_rebuild_superblocks(q4_state_t *st, int n_blocks) { (void)st; (void)n_blocks; }

#if defined(Q4_HAS_HEXAGON_NPU)
static int g_kv_pool_mb = 160; /* QSA + MFlashKV-Edge Exact-LRU 4 KiB pool (160 MiB -> ~26K hot, 512K paged!) */
#else
static int g_kv_pool_mb = 0;
#endif

static void q4_state_init(q4_state_t *st, const layer_weights_t *layers, int max_seq) {
    memset(st, 0, sizeof(*st));
    st->kvswap_fd = -1;
    st->ple_prev1 = Q4_TOK_EOS;
    st->ple_prev2 = Q4_TOK_EOS;
    st->ple_conv_state = (float *)calloc(9 * Q4_CD, sizeof(float));
    if (max_seq > Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES) max_seq = Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES;
    st->max_seq = max_seq;
    st->pos = 0;
    st->kvlog_epoch = q4_new_kvlog_epoch();
    for (int l = 0; l < Q4_LAYERS; l++) {
        if (!layers[l].is_full_attn) {
            st->la_conv[l] = (float *)calloc(3 * Q4_LA_QKV_DIM, sizeof(float));
            st->la_S[l] = (q4_state_f16_t *)calloc((size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK, sizeof(q4_state_f16_t));
        }
    }
    for (int j = 0; j < Q4_FA_ROTARY / 2; j++) {
        st->rope_inv_freq[j] = (float)(1.0 / pow(Q4_FA_THETA, (2.0 * j) / (double)Q4_FA_ROTARY));
    }
}

static inline int q4_kv_is_swapped(const q4_state_t *st, int fi, int pg) {
    if (st->mflash.enabled) return q4_mflash_is_on_disk(&st->mflash, fi, pg);
    return (st->kvswap_fd >= 0 && ((st->kv_swapped[fi][pg >> 6] >> (pg & 63)) & 1ULL) != 0ULL);
}

static inline int q4_kv_pread_page(const q4_state_t *st, int fi, int pg, kv_page_t *dst) {
    if (st->mflash.enabled) return q4_mflash_io_pread(&st->mflash, fi, pg, dst);
    off_t off = (off_t)((size_t)fi * Q4_KV_MAX_PAGES + (size_t)pg) * (off_t)sizeof(kv_page_t);
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0;
    while (got < sizeof(kv_page_t)) {
        ssize_t r = pread(st->kvswap_fd, p + got, sizeof(kv_page_t) - got, off + (off_t)got);
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static inline const kv_page_t *q4_kv_get_page(const q4_state_t *st, int fi, int pg, kv_page_t *scratch) {
    const kv_page_t *p = st->fa_pages[fi][pg];
    if (__builtin_expect(p != NULL, 1)) return p;
    if (scratch && q4_kv_is_swapped(st, fi, pg) && q4_kv_pread_page(st, fi, pg, scratch) == 0) {
        return scratch;
    }
    return NULL;
}

static inline kv_page_t *q4_kv_ensure_page(q4_state_t *st, int fi, int page_idx) {
    if (st->mflash.enabled) {
        kv_page_t *p = q4_mflash_ensure_write(&st->mflash, st->fa_pages, fi, page_idx, st->pos, st->kvlog_epoch);
        st->kvswap_n_evicted = st->mflash.n_evicted;
        return p;
    }
    if (!st->fa_pages[fi][page_idx]) {
        st->fa_pages[fi][page_idx] = (kv_page_t *)calloc(1, sizeof(kv_page_t));
        if (st->fa_pages[fi][page_idx] && q4_kv_is_swapped(st, fi, page_idx)) {
            if (q4_kv_pread_page(st, fi, page_idx, st->fa_pages[fi][page_idx]) == 0) {
                st->kv_swapped[fi][page_idx >> 6] &= ~(1ULL << (page_idx & 63));
                if (st->kvswap_n_evicted > 0) st->kvswap_n_evicted--;
            }
        }
    }
    return st->fa_pages[fi][page_idx];
}

/* F3-4: Evict up to max_page_idxs cold KV page indices (1..cur_pg-17; keeps sink pg 0 + recent 512 toks in RAM!)
 * into an immediately-unlinked temp file (0 orphaned files on crash/LMK!). Returns total pages evicted across layers. */
static int q4_kv_evict_cold_pages(q4_state_t *st, const char *swap_dir, int max_page_idxs) {
    if (st->mflash.enabled) return 0; /* MFlashKV-Edge caps KV RAM automatically with Exact-LRU */
    int cur_pg = (st->pos > 0) ? ((st->pos - 1) / Q4_KV_PAGE_TOKENS) : 0;
    int last_evict = cur_pg - 16; /* keep page 0 (sink) + 16 recent pages (512 tokens) hot in RAM */
    if (last_evict < 1 || max_page_idxs <= 0) return 0;

    if (st->kvswap_fd < 0) {
        const char *dir = (swap_dir && swap_dir[0]) ? swap_dir :
#ifdef __ANDROID__
            "/data/local/tmp";
#else
            "/tmp";
#endif
        char spath[320];
        snprintf(spath, sizeof(spath), "%s/.hexa_kvswap_%d_%llu.tmp",
                 dir, (int)getpid(), (unsigned long long)st->kvlog_epoch);
        int fd = open(spath, O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0) return 0;
        unlink(spath); /* auto-reclaimed by kernel on close, exit, or SIGKILL! */
        st->kvswap_fd = fd;
    }

    int idxs_evicted = 0, total_evicted = 0;
    for (int pg = 1; pg <= last_evict && idxs_evicted < max_page_idxs; pg++) {
        int any_in_pg = 0;
        for (int fi = 0; fi < Q4_FA_NUM; fi++) {
            kv_page_t *page = st->fa_pages[fi][pg];
            if (!page) continue;
            off_t off = (off_t)((size_t)fi * Q4_KV_MAX_PAGES + (size_t)pg) * (off_t)sizeof(kv_page_t);
            const uint8_t *src = (const uint8_t *)page;
            size_t put = 0;
            int werr = 0;
            while (put < sizeof(kv_page_t)) {
                ssize_t w = pwrite(st->kvswap_fd, src + put, sizeof(kv_page_t) - put, off + (off_t)put);
                if (w <= 0) { werr = 1; break; }
                put += (size_t)w;
            }
            if (werr) return total_evicted;
            st->kv_swapped[fi][pg >> 6] |= (1ULL << (pg & 63));
            free(page);
            st->fa_pages[fi][pg] = NULL;
            st->kvswap_n_evicted++;
            total_evicted++;
            any_in_pg = 1;
        }
        if (any_in_pg) idxs_evicted++;
    }
    if (total_evicted > 0) {
        HEXA_LOG("[KVSWAP] Evicted %d cold pages (%d page indices, %.1f MiB freed; total_swapped=%d) | MemAvail=%ld MB",
                 total_evicted, idxs_evicted, (total_evicted * (double)sizeof(kv_page_t)) / (1024.0 * 1024.0),
                 st->kvswap_n_evicted, get_mem_avail_mb());
    }
    return total_evicted;
}

static void q4_state_free_pages(q4_state_t *st) {
    if (st->mflash.enabled) {
        q4_mflash_reset(&st->mflash, st->fa_pages);
    } else {
        for (int f = 0; f < Q4_FA_NUM; f++) {
            for (int p = 0; p < Q4_KV_MAX_PAGES; p++) {
                if (st->fa_pages[f][p]) {
                    free(st->fa_pages[f][p]);
                    st->fa_pages[f][p] = NULL;
                }
            }
        }
    }
    for (int f = 0; f < Q4_FA_NUM; f++) {
        free(st->qsa_bk_q[f]); st->qsa_bk_q[f] = NULL;
        free(st->qsa_bk_s[f]); st->qsa_bk_s[f] = NULL;
    }
    st->qsa_bk_cap = 0;
    if (st->kvswap_fd >= 0) { close(st->kvswap_fd); st->kvswap_fd = -1; }
    st->kvswap_n_evicted = 0;
    memset(st->kv_swapped, 0, sizeof(st->kv_swapped));
}

static void q4_state_destroy(q4_state_t *st) {
    q4_state_free_pages(st);
    q4_mflash_destroy(&st->mflash, st->fa_pages);
    free(st->ple_conv_state);
    st->ple_conv_state = NULL;
    for (int l = 0; l < Q4_LAYERS; l++) {
        free(st->la_conv[l]); st->la_conv[l] = NULL;
        free(st->la_S[l]);    st->la_S[l]    = NULL;
    }
}

#include "qwen4_loop.h"

/* Dalga 1: 16 MiB RAM Hot-64K N-gram Engram Cache (100% lossless, 0-IOPS, 256-stripe lock for 4-thread io_pool) */
#define Q4_ENGRAM_CACHE_SLOTS   65536u
#define Q4_ENGRAM_CACHE_STRIPES 256u
typedef struct {
    int       enabled;
    size_t    row_bytes;   /* 256 (BF16 = 16 MiB) or 80 (Q4_g32 = 5 MiB) */
    int64_t  *tags;        /* [Q4_ENGRAM_CACHE_SLOTS], -1 = empty */
    uint8_t  *data;        /* [Q4_ENGRAM_CACHE_SLOTS * row_bytes] */
    _Atomic uint32_t locks[Q4_ENGRAM_CACHE_STRIPES];
} q4_engram_cache_t;

typedef struct {
    dense_file_t dense;
    expert_cache_t experts;
    int fd_embed, fd_engram;
    int embed_bf16, engram_bf16;
    q4_engram_cache_t engram_cache;
    layer_weights_t layers[Q4_LAYERS];
    ple_weights_t ple;
    hc_weights_t final_hc;
    qmat_t lm_head;
    cpu_pool_t pool;
    q4_state_t state;
    q4_tok_t tok;
    int ple_prefetched;
    float ple_e_buf[4][Q4_D];
    int npu_hc;
    int npu_gemm_out;
    int t2_mem_floor_mb;
    int kvswap_test_pages;
    char kvswap_dir[256];
    int has_top48;
    int lm_topk_hint; /* 2 for greedy CLI, Q4_LM_TOPK (48) for server sampling/rep-penalty */
    float cs_margin;  /* Cauchy-Schwarz exact pruning margin (1e30f = exact full top-K) */
    q4_top_ent_t last_top48[4][Q4_LM_TOPK];
    /* DFlash-2 target-model hidden tap capture (active only when df2_n_taps > 0) */
    int df2_n_taps;
    int8_t df2_tap_slot[Q4_LAYERS];
    float *df2_tap_buf;
    int df2_tap_cap;
    void (*df2_on_taps)(void *ud, const float *taps, int n_rows, int pos0);
    void *df2_cb_ud;
    double ple_io_s, moe_compute_s, dense_compute_s, lm_head_s;
    double p_hc_s, p_la_proj_s, p_la_state_s, p_fa_proj_s, p_fa_attn_s;
    double p_router_s, p_sh_exp_s, p_moe_npu_s, p_ple_comp_s;
    double p_moe_io_wait_s, p_moe_t2_comp_s;
    uint64_t spec_launched, spec_hits;
    q4_loop_t loop;
    int loop_syn_log;
    /* Phase 2: Zero-UFS Tier-1-Only Self-Speculation & 40-layer cold-expert union prefetch table */
    int      self_spec_draft;
    int      self_spec_prefetch_armed;
    uint8_t  self_spec_cold_cnt[Q4_LAYERS];
    uint8_t  self_spec_cold_id[Q4_LAYERS][8];
    float    self_spec_cold_w[Q4_LAYERS][8];
    float    self_spec_hit_mass_sum;
    int      self_spec_hit_mass_cnt;
#ifdef Q4_HAS_HEXAGON_NPU
    npu_ctx_t npu;
    /* Dalga 2A: Fused CDSP DeltaNet Decode (Q4_OP_Q4_GDN_STEP = 32) */
    int            gdn_cdsp_enabled;
    int8_t         gdn_idx[Q4_LAYERS];
    npu_chunk_t    gdn_state_chunk;
    npu_chunk_t    gdn_const_chunk;
    uint32_t       gdn_cpu_dirty_mask;
    uint32_t       gdn_dsp_dirty_mask;
    int            gdn_expected_pos[Q4_GDN_LAYERS];
    const void    *gdn_last_s_ptr[Q4_GDN_LAYERS];
    const void    *gdn_last_conv_ptr[Q4_GDN_LAYERS];
    uint64_t       gdn_last_epoch[Q4_GDN_LAYERS];
#endif
} q4_model_t;

static q4_engram_cache_t *g_active_engram_cache = NULL;

static void q4_engram_cache_free(q4_model_t *m) {
    if (!m) return;
    q4_engram_cache_t *c = &m->engram_cache;
    if (g_active_engram_cache == c) g_active_engram_cache = NULL;
    free(c->tags);
    free(c->data);
    c->tags = NULL;
    c->data = NULL;
    c->enabled = 0;
    c->row_bytes = 0;
}

static void q4_engram_cache_init(q4_model_t *m) {
    if (!m) return;
    q4_engram_cache_free(m);
    __atomic_store_n(&g_engram_cache_hits, 0ULL, __ATOMIC_RELAXED);
    __atomic_store_n(&g_engram_cache_lookups, 0ULL, __ATOMIC_RELAXED);
    const char *ev = getenv("Q4_ENGRAM_CACHE");
    if (ev && atoi(ev) == 0) return;
    if (get_mem_avail_mb() < 256) return;
    size_t rbytes = m->engram_bf16 ? (size_t)Q4_PLE_ROW_BYTES_BF16 : (size_t)Q4_PLE_ROW_BYTES;
    int64_t *tags = (int64_t *)malloc((size_t)Q4_ENGRAM_CACHE_SLOTS * sizeof(int64_t));
    uint8_t *data = (uint8_t *)malloc((size_t)Q4_ENGRAM_CACHE_SLOTS * rbytes);
    if (!tags || !data) { free(tags); free(data); return; }
    for (uint32_t i = 0; i < Q4_ENGRAM_CACHE_SLOTS; i++) tags[i] = -1;
    for (uint32_t i = 0; i < Q4_ENGRAM_CACHE_STRIPES; i++) atomic_init(&m->engram_cache.locks[i], 0u);
    m->engram_cache.tags      = tags;
    m->engram_cache.data      = data;
    m->engram_cache.row_bytes = rbytes;
    m->engram_cache.enabled   = 1;
    g_active_engram_cache     = &m->engram_cache;
    HEXA_LOG("[ENGRAM-CACHE] Enabled %u-slot RAM cache (%.1f MiB, %s)",
             Q4_ENGRAM_CACHE_SLOTS,
             ((double)Q4_ENGRAM_CACHE_SLOTS * (double)(rbytes + sizeof(int64_t))) / (1024.0 * 1024.0),
             m->engram_bf16 ? "BF16" : "Q4_g32");
}

static inline void q4_set_sampling_margin(q4_model_t *m, float temp, float min_p) {
    if (!m) return;
    if (temp <= 1e-4f) {
        m->cs_margin = 0.05f;
    } else if (min_p > 0.0f) {
        m->cs_margin = -temp * logf(min_p) + 0.15f;
    } else {
        m->cs_margin = 1e30f;
    }
}

/* Record 4-stream mean hidden state 0.25*(H0+H1+H2+H3) for DFlash-2 tapped layers (no-op when disabled) */
static inline void q4_df2_record_tap(q4_model_t *m, int l, const float *H_all,
                                     const float *y_all, const float *inj_all,
                                     int moe_res_pending, int B) {
    if (__builtin_expect(m->df2_n_taps <= 0, 1)) return;
    int slot = m->df2_tap_slot[l];
    if (slot < 0 || !m->df2_tap_buf || B <= 0) return;
    int n_cap = (B <= m->df2_tap_cap) ? B : m->df2_tap_cap;
    const int n_taps = m->df2_n_taps;
    for (int b = 0; b < n_cap; b++) {
        const float *Hb = H_all + (size_t)b * Q4_CD;
        const float *h0 = Hb + 0 * Q4_D;
        const float *h1 = Hb + 1 * Q4_D;
        const float *h2 = Hb + 2 * Q4_D;
        const float *h3 = Hb + 3 * Q4_D;
        float *dst = m->df2_tap_buf + ((size_t)b * n_taps + (size_t)slot) * Q4_D;
        if (moe_res_pending && y_all && inj_all) {
            const float *yb = y_all + (size_t)b * Q4_D;
            const float *ib = inj_all + (size_t)b * Q4_C;
            float isum = 0.25f * (ib[0] + ib[1] + ib[2] + ib[3]);
            for (int d = 0; d < Q4_D; d++) {
                dst[d] = 0.25f * (h0[d] + h1[d] + h2[d] + h3[d]) + isum * yb[d];
            }
        } else {
            for (int d = 0; d < Q4_D; d++) {
                dst[d] = 0.25f * (h0[d] + h1[d] + h2[d] + h3[d]);
            }
        }
    }
}

/* ---------------- Unified Auto-Dispatched Batched GEMV (NPU v2.3 Q4/Q8 OR Oryon CPU) ---------------- */
#ifdef Q4_HAS_HEXAGON_NPU
static void npu_dispatch_gemv_sub(npu_ctx_t *npu, uint32_t op, int K, int gs,
                                  int n, const qmat_t *mats[4], float *ys[4], const float *x, int x_flushed) {
    if (!x_flushed) memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)K * sizeof(float));
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = op;
    cmd.gemv.in_dim = (uint32_t)K;
    cmd.gemv.group_size = (uint32_t)gs;
    cmd.gemv.n_mats = (uint32_t)n;
    cmd.gemv.batch = 1u;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    uint32_t y_off = Q4_NPU_IO_Y_OFF;
    for (int i = 0; i < n; i++) {
        cmd.gemv.mats[i] = (q4_mat_desc_t){ mats[i]->w_va, mats[i]->s_va, mats[i]->b_va, (uint32_t)mats[i]->out_dim, y_off };
        y_off += (((uint32_t)mats[i]->out_dim * 4u) + 127u) & ~127u;
    }
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)(K * 4), Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_call(npu, &cmd, x_flushed ? NULL : &txb, x_flushed ? 0 : 1);
    for (int i = 0; i < n; i++) {
        memcpy(ys[i], npu->io_buf + cmd.gemv.mats[i].y_off, (size_t)mats[i]->out_dim * sizeof(float));
    }
}
#endif

static void qmat_gemv_batch(q4_model_t *m, const float *x, int n_mats, const qmat_t *mats[4], float *ys[4]) {
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && n_mats >= 1 && n_mats <= 4) {
        const qmat_t *q4_m[4], *q8_m[4];
        float *q4_y[4], *q8_y[4];
        int n4 = 0, n8 = 0, x_flushed = 0;
        int q8_gs = 0;

        for (int i = 0; i < n_mats; i++) {
            const qmat_t *mt = mats[i];
            /* Tiny <= 32-row projections (in_proj_a/b, hc_inject) run faster directly on Oryon CPU (~0.01ms) */
            if (mt->w_va && mt->out_dim > 32 && mt->bits == 4 && mt->group_size == 64) {
                q4_m[n4] = mt; q4_y[n4] = ys[i]; n4++;
            } else if (mt->w_va && mt->out_dim > 32 && mt->bits == 8 && (n8 == 0 || mt->group_size == q8_gs)) {
                q8_gs = mt->group_size;
                q8_m[n8] = mt; q8_y[n8] = ys[i]; n8++;
            } else {
                qmat_gemv_cpu(&m->pool, mt, x, ys[i]);
            }
        }
        if (n4 > 0) {
            uint32_t op4 = (q4_m[0]->tile32_va != 0u) ? Q4_OP_Q4_TILE32_DMA : Q4_OP_Q4_GEMV;
            npu_dispatch_gemv_sub(&m->npu, op4, q4_m[0]->in_dim, 64, n4, q4_m, q4_y, x, x_flushed);
            x_flushed = 1;
        }
        if (n8 > 0) {
            npu_dispatch_gemv_sub(&m->npu, Q4_OP_Q8_GEMV, q8_m[0]->in_dim, q8_gs, n8, q8_m, q8_y, x, x_flushed);
        }
        return;
    }
#endif
    for (int i = 0; i < n_mats; i++) qmat_gemv_cpu(&m->pool, mats[i], x, ys[i]);
}

static inline void qmat_gemv1(q4_model_t *m, const qmat_t *mat, const float *x, float *y) {
    const qmat_t *ms[4] = { mat, NULL, NULL, NULL };
    float *ys[4] = { y, NULL, NULL, NULL };
    qmat_gemv_batch(m, x, 1, ms, ys);
}

#ifdef Q4_HAS_HEXAGON_NPU
static void npu_preload_vtcm(npu_ctx_t *npu, uint32_t src_va, uint32_t bytes) {
    static int s_pre = -1;
    if (s_pre < 0) {
        const char *ev = getenv("Q4_VTCM_PRELOAD");
        s_pre = (ev && atoi(ev) != 0) ? 1 : 0;
    }
    if (!s_pre || !npu->enabled || !src_va || !bytes) return;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.preload.op     = Q4_OP_PRELOAD_VTCM;
    cmd.preload.src_va = src_va;
    cmd.preload.bytes  = bytes;
    npu_dq_call(npu, &cmd, NULL, 0);
}

static void npu_submit_q4_tile32_multi(npu_ctx_t *npu, const qmat_t *const *mats, int n_mats,
                                       const float *x_all, int B) {
    const int K = mats[0]->in_dim;
    const size_t x_bytes = (size_t)B * (size_t)K * sizeof(float);
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x_all, x_bytes);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op         = Q4_OP_Q4_TILE32_DMA;
    cmd.gemv.in_dim     = (uint32_t)K;
    cmd.gemv.group_size = 64u;
    cmd.gemv.n_mats     = (uint32_t)n_mats;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.batch      = (uint32_t)B;
    uint32_t y_off = Q4_NPU_IO_Y_OFF;
    for (int i = 0; i < n_mats; i++) {
        cmd.gemv.mats[i] = (q4_mat_desc_t){ mats[i]->tile32_va, 0u, 0u, (uint32_t)mats[i]->out_dim, y_off };
        y_off += (((uint32_t)B * (uint32_t)mats[i]->out_dim * 4u) + 127u) & ~127u;
    }
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

static void npu_finish_q4_tile32_multi(npu_ctx_t *npu, const qmat_t *const *mats, int n_mats,
                                       float *const *ys, int B) {
    npu_dq_wait(npu);
    uint32_t y_off = Q4_NPU_IO_Y_OFF;
    for (int i = 0; i < n_mats; i++) {
        size_t y_bytes = (size_t)B * (size_t)mats[i]->out_dim * sizeof(float);
        memcpy(ys[i], npu->io_buf + y_off, y_bytes);
        y_off += (((uint32_t)y_bytes) + 127u) & ~127u;
    }
}

static void npu_submit_gemv1_ex(npu_ctx_t *npu, const qmat_t *mat, const float *x, int stream_weights) {
    uint32_t op = (mat->bits == 4) ? Q4_OP_Q4_GEMV : Q4_OP_Q8_GEMV;
    if (mat->tile32_va != 0u) op = Q4_OP_Q4_TILE32_DMA;
#if defined(Q4_HAS_HEXAGON_NPU) && defined(Q4_EXPERIMENTAL_HMX)
    else if (stream_weights && op == Q4_OP_Q4_GEMV && mat->group_size == 64) op = Q4_OP_Q4_GEMV_DMA;
#else
    (void)stream_weights;
#endif
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)mat->in_dim * sizeof(float));
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = op;
    cmd.gemv.in_dim = (uint32_t)mat->in_dim;
    cmd.gemv.group_size = (uint32_t)mat->group_size;
    cmd.gemv.n_mats = 1;
    cmd.gemv.batch = 1;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ mat->w_va, mat->s_va, mat->b_va, (uint32_t)mat->out_dim, Q4_NPU_IO_Y_OFF };
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)(mat->in_dim * 4), Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

static void npu_submit_gemv1(npu_ctx_t *npu, const qmat_t *mat, const float *x) {
    npu_submit_gemv1_ex(npu, mat, x, 0);
}

static void npu_finish_gemv1(npu_ctx_t *npu, int out_dim, float *y) {
    npu_dq_wait(npu);
    memcpy(y, npu->io_buf + Q4_NPU_IO_Y_OFF, (size_t)out_dim * sizeof(float));
}

static void npu_submit_hc_collapse(npu_ctx_t *npu, const hc_weights_t *hc, const float *Hn, int want_inj) {
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, Hn, (size_t)Q4_CD * sizeof(float));
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hc.op        = (hc->down.tile32_va && hc->up.tile32_va) ? Q4_OP_HC_TILE32_DMA : Q4_OP_HC_COLLAPSE;
    cmd.hc.batch     = 1u;
    cmd.hc.down_w_va = hc->down.w_va;
    cmd.hc.down_s_va = hc->down.s_va;
    cmd.hc.down_b_va = hc->down.b_va;
    cmd.hc.up_w_va   = hc->up.w_va;
    cmd.hc.up_s_va   = hc->up.s_va;
    cmd.hc.up_b_va   = hc->up.b_va;
    if (want_inj) {
        cmd.hc.inj_w_va = hc->inject.w_va;
        cmd.hc.inj_s_va = hc->inject.s_va;
        cmd.hc.inj_b_va = hc->inject.b_va;
    }
    cmd.hc.x_off = Q4_NPU_IO_X_OFF;
    cmd.hc.y_off = Q4_NPU_IO_Y_OFF;
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)(Q4_CD * sizeof(float)), Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

static void npu_finish_hc_collapse(npu_ctx_t *npu, float *x_in, float *inj_out) {
    npu_dq_wait(npu);
    memcpy(x_in, npu->io_buf + Q4_NPU_IO_Y_OFF, (size_t)Q4_D * sizeof(float));
    if (inj_out) {
        memcpy(inj_out, npu->io_buf + Q4_NPU_IO_Y_OFF + Q4_D * sizeof(float), (size_t)Q4_C * sizeof(float));
    }
}

static void npu_submit_hc_collapse_batch_ex(npu_ctx_t *npu, const hc_weights_t *hc,
                                            const float *Hn_all, int B, int want_inj, uint32_t sh_exp_va) {
    size_t x_bytes = (size_t)B * Q4_CD * sizeof(float);
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, Hn_all, x_bytes);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hc.op        = (hc->down.tile32_va && hc->up.tile32_va) ? Q4_OP_HC_TILE32_DMA : Q4_OP_HC_COLLAPSE_BATCH;
    cmd.hc.batch     = (uint32_t)B;
    cmd.hc.down_w_va = hc->down.w_va;
    cmd.hc.down_s_va = hc->down.s_va;
    cmd.hc.down_b_va = hc->down.b_va;
    cmd.hc.up_w_va   = hc->up.w_va;
    cmd.hc.up_s_va   = hc->up.s_va;
    cmd.hc.up_b_va   = hc->up.b_va;
    if (want_inj) {
        cmd.hc.inj_w_va = hc->inject.w_va;
        cmd.hc.inj_s_va = hc->inject.s_va;
        cmd.hc.inj_b_va = hc->inject.b_va;
    }
    cmd.hc.x_off     = Q4_NPU_IO_X_OFF;
    cmd.hc.y_off     = Q4_NPU_IO_Y_OFF;
    cmd.hc.sh_exp_va = sh_exp_va;
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    npu_dq_submit(npu, &cmd, &txb, 1);
}

static void npu_submit_hc_collapse_batch(npu_ctx_t *npu, const hc_weights_t *hc,
                                         const float *Hn_all, int B, int want_inj) {
    npu_submit_hc_collapse_batch_ex(npu, hc, Hn_all, B, want_inj, 0u);
}

static void npu_finish_hc_collapse_batch(npu_ctx_t *npu, int B, float *x_in_all, float *inj_all) {
    npu_dq_wait(npu);
    size_t y_bytes = (size_t)B * Q4_D * sizeof(float);
    memcpy(x_in_all, npu->io_buf + Q4_NPU_IO_Y_OFF, y_bytes);
    if (inj_all) {
        memcpy(inj_all, npu->io_buf + Q4_NPU_IO_Y_OFF + y_bytes, (size_t)B * Q4_C * sizeof(float));
    }
}

static void npu_run_moe_batch_submit_ex(npu_ctx_t *npu, int B, int n_exp,
                                        const q4_moe_batch_exp_t *exps,
                                        const slot_loc_t *locs, const uint8_t *dirty_flags,
                                        const float *x_all, int accumulate, const float *y_init_all) {
    if (n_exp <= 0) return;
    if (n_exp > Q4_MOE_BATCH_MAX_EXP) n_exp = Q4_MOE_BATCH_MAX_EXP;
    const uint32_t desc_off = Q4_NPU_IO_X_OFF + 32768u;
    const size_t x_bytes = (size_t)B * Q4_D * sizeof(float);
    const size_t d_bytes = (size_t)n_exp * sizeof(q4_moe_batch_exp_t);
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x_all, x_bytes);
    memcpy(npu->io_buf + desc_off, exps, d_bytes);
    if (accumulate && y_init_all) {
        memcpy(npu->io_buf + Q4_NPU_IO_Y_OFF, y_init_all, x_bytes);
    }

    uint32_t dirty_mask = 0u;
    struct q4_dq_buffer txb[Q4_MOE_BATCH_MAX_EXP + 3];
    uint32_t n_txb = 0;
    txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)npu->io_fd, (uint32_t)(32768u + d_bytes), Q4_NPU_IO_X_OFF,
                                          Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    if (accumulate && y_init_all) {
        txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)npu->io_fd, (uint32_t)x_bytes, Q4_NPU_IO_Y_OFF,
                                              Q4_DQ_BUF_FLUSH_SENDER, {0} };
    }
    const uint32_t exp_tx_base = n_txb;
    for (int i = 0; i < n_exp; i++) {
        if (dirty_flags && dirty_flags[i]) {
            dirty_mask |= (1u << (uint32_t)i);
            /* Flush host ARM cache -> DDR (DSP invalidates CDSP L2 explicitly via dirty_mask + q4_dcache_inval!) */
            if (locs && locs[i].fd >= 0 && n_txb < 32u) {
                if (n_txb > exp_tx_base &&
                    txb[n_txb - 1u].fd == (uint32_t)locs[i].fd &&
                    txb[n_txb - 1u].offset + txb[n_txb - 1u].size == locs[i].chunk_off) {
                    txb[n_txb - 1u].size += Q4_EXPERT_STRIDE;
                } else {
                    txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)locs[i].fd, Q4_EXPERT_STRIDE, locs[i].chunk_off,
                                                          Q4_DQ_BUF_FLUSH_SENDER, {0} };
                }
            }
        }
    }

    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.moe_b.op         = Q4_OP_MOE_Q4_BATCH;
    cmd.moe_b.batch      = (uint32_t)B;
    cmd.moe_b.n_exp      = (uint32_t)n_exp;
    cmd.moe_b.x_off      = Q4_NPU_IO_X_OFF;
    cmd.moe_b.desc_off   = desc_off;
    cmd.moe_b.y_off      = Q4_NPU_IO_Y_OFF;
    cmd.moe_b.dirty_mask = dirty_mask;
    cmd.moe_b.accumulate = accumulate ? 1u : 0u;
    npu_dq_submit(npu, &cmd, txb, n_txb);
}

static void npu_run_moe_batch_submit(npu_ctx_t *npu, int B, int n_exp,
                                     const q4_moe_batch_exp_t *exps,
                                     const slot_loc_t *locs, const uint8_t *dirty_flags,
                                     const float *x_all) {
    npu_run_moe_batch_submit_ex(npu, B, n_exp, exps, locs, dirty_flags, x_all, 0, NULL);
}

static void npu_run_moe_batch_finish(npu_ctx_t *npu, int B, float *y_out_all) {
    npu_dq_wait(npu);
    memcpy(y_out_all, npu->io_buf + Q4_NPU_IO_Y_OFF, (size_t)B * Q4_D * sizeof(float));
}

static void npu_run_moe_submit(npu_ctx_t *npu, int n_exp, const slot_loc_t *locs, const float *ws,
                               const float *x, const float *y_init, int accumulate, const uint8_t *dirty_flags) {
    if (n_exp <= 0) return;
    if (n_exp > Q4_MOE_MAX_EXP) n_exp = Q4_MOE_MAX_EXP;
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x, Q4_D * sizeof(float));
    if (accumulate && y_init) memcpy(npu->io_buf + Q4_NPU_IO_Y_OFF, y_init, Q4_D * sizeof(float));

    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.moe.op = Q4_OP_MOE_Q4;
    cmd.moe.n_exp = (uint32_t)n_exp;
    cmd.moe.accumulate = (uint32_t)accumulate;
    cmd.moe.x_off = Q4_NPU_IO_X_OFF;
    cmd.moe.y_off = Q4_NPU_IO_Y_OFF;

    uint32_t dirty_mask = 0u;
    struct q4_dq_buffer txb[Q4_MOE_MAX_EXP + 2];
    uint32_t n_txb = 0;
    txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)npu->io_fd, Q4_D * 4u, Q4_NPU_IO_X_OFF,
                                          Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    if (accumulate && y_init) {
        txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)npu->io_fd, Q4_D * 4u, Q4_NPU_IO_Y_OFF,
                                              Q4_DQ_BUF_FLUSH_SENDER, {0} };
    }
    const uint32_t exp_tx_base = n_txb;
    for (int i = 0; i < n_exp; i++) {
        cmd.moe.exp_va[i]  = locs[i].dsp_va;
        cmd.moe.weights[i] = ws[i];
        if (dirty_flags && dirty_flags[i]) {
            dirty_mask |= (1u << (uint32_t)i);
            if (locs[i].fd >= 0 && n_txb < (uint32_t)(Q4_MOE_MAX_EXP + 2)) {
                if (n_txb > exp_tx_base &&
                    txb[n_txb - 1u].fd == (uint32_t)locs[i].fd &&
                    txb[n_txb - 1u].offset + txb[n_txb - 1u].size == locs[i].chunk_off) {
                    txb[n_txb - 1u].size += Q4_EXPERT_STRIDE;
                } else {
                    txb[n_txb++] = (struct q4_dq_buffer){ (uint32_t)locs[i].fd, Q4_EXPERT_STRIDE, locs[i].chunk_off,
                                                          Q4_DQ_BUF_FLUSH_SENDER, {0} };
                }
            }
        }
    }
    cmd.moe.dirty_mask = dirty_mask;
    npu_dq_submit(npu, &cmd, txb, n_txb);
}

static void npu_run_moe_finish(npu_ctx_t *npu, float *y_out) {
    npu_dq_wait(npu);
    memcpy(y_out, npu->io_buf + Q4_NPU_IO_Y_OFF, Q4_D * sizeof(float));
}

/* ---------------- Dalga 2A: Fused CDSP DeltaNet Decode (Q4_OP_Q4_GDN_STEP = 32) ---------------- */
static void __attribute__((unused)) q4_gdn_mark_host_dirty(q4_model_t *m) {
    if (!m || !m->gdn_cdsp_enabled) return;
    m->gdn_cpu_dirty_mask = 0x3fffffffu;
    m->gdn_dsp_dirty_mask = 0u;
    for (int g = 0; g < (int)Q4_GDN_LAYERS; g++) m->gdn_expected_pos[g] = -1;
}

static void q4_gdn_mark_layer_host_dirty(q4_model_t *m, int l) {
    if (!m || !m->gdn_cdsp_enabled || l < 0 || l >= Q4_LAYERS) return;
    int g = m->gdn_idx[l];
    if (g < 0 || g >= (int)Q4_GDN_LAYERS) return;
    uint32_t bit = 1u << (uint32_t)g;
    m->gdn_cpu_dirty_mask |= bit;
    m->gdn_dsp_dirty_mask &= ~bit;
    m->gdn_expected_pos[g] = -1;
}

static int q4_gdn_sync_layer_to_host(q4_model_t *m, int l) {
    if (!m || !m->gdn_cdsp_enabled || l < 0 || l >= Q4_LAYERS) return 0;
    int g = m->gdn_idx[l];
    if (g < 0 || g >= (int)Q4_GDN_LAYERS) return 0;
    const uint32_t bit = 1u << (uint32_t)g;
    if ((m->gdn_dsp_dirty_mask & bit) == 0u) return 0;
    const int was_idle = (m->npu.last_pwr_mode == (int)Q4_PWR_IDLE);
    const uint32_t off = (uint32_t)((size_t)g * Q4_GDN_STATE_STRIDE);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.q4_gdn.op           = Q4_OP_Q4_GDN_STEP;
    cmd.q4_gdn.batch        = 0u;
    cmd.q4_gdn.flags        = Q4_GDN_F_SYNC_ONLY;
    cmd.q4_gdn.s_in_va      = m->gdn_state_chunk.dsp_va + off;
    cmd.q4_gdn.state_fd     = (uint32_t)m->gdn_state_chunk.fd;
    cmd.q4_gdn.state_fd_off = off;
    cmd.q4_gdn.state_fd_sz  = Q4_GDN_STATE_STRIDE;
    q4_npu_resp_t resp = npu_dq_call(&m->npu, &cmd, NULL, 0);
    if (was_idle) (void)npu_set_power_mode(&m->npu, Q4_PWR_IDLE);
    if (resp.status != 0) return -1;
    if (m->state.la_S[l]) {
        memcpy(m->state.la_S[l], m->gdn_state_chunk.host + off, Q4_GDN_S_BYTES);
    }
    if (m->state.la_conv[l]) {
        memcpy(m->state.la_conv[l], m->gdn_state_chunk.host + off + Q4_GDN_S_BYTES, Q4_GDN_CONV_BYTES);
    }
    m->gdn_dsp_dirty_mask &= ~bit;
    return 0;
}

static int __attribute__((unused)) q4_gdn_sync_to_host(q4_model_t *m) {
    if (!m || !m->gdn_cdsp_enabled || m->gdn_dsp_dirty_mask == 0u) return 0;
    const int was_idle = (m->npu.last_pwr_mode == (int)Q4_PWR_IDLE);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.q4_gdn.op           = Q4_OP_Q4_GDN_STEP;
    cmd.q4_gdn.batch        = 0u;
    cmd.q4_gdn.flags        = Q4_GDN_F_SYNC_ONLY;
    cmd.q4_gdn.s_in_va      = m->gdn_state_chunk.dsp_va;
    cmd.q4_gdn.state_fd     = (uint32_t)m->gdn_state_chunk.fd;
    cmd.q4_gdn.state_fd_off = 0u;
    cmd.q4_gdn.state_fd_sz  = Q4_GDN_LAYERS * Q4_GDN_STATE_STRIDE;
    q4_npu_resp_t resp = npu_dq_call(&m->npu, &cmd, NULL, 0);
    if (was_idle) (void)npu_set_power_mode(&m->npu, Q4_PWR_IDLE);
    if (resp.status != 0) return -1;
    for (int l = 0; l < Q4_LAYERS; l++) {
        int g = m->gdn_idx[l];
        if (g < 0 || g >= (int)Q4_GDN_LAYERS) continue;
        if ((m->gdn_dsp_dirty_mask & (1u << (uint32_t)g)) == 0u) continue;
        size_t off = (size_t)g * Q4_GDN_STATE_STRIDE;
        if (m->state.la_S[l]) {
            memcpy(m->state.la_S[l], m->gdn_state_chunk.host + off, Q4_GDN_S_BYTES);
        }
        if (m->state.la_conv[l]) {
            memcpy(m->state.la_conv[l], m->gdn_state_chunk.host + off + Q4_GDN_S_BYTES, Q4_GDN_CONV_BYTES);
        }
    }
    m->gdn_dsp_dirty_mask = 0u;
    return 0;
}

static void q4_gdn_cdsp_init(q4_model_t *m) {
    if (!m) return;
    m->gdn_cdsp_enabled   = 0;
    m->gdn_cpu_dirty_mask = 0u;
    m->gdn_dsp_dirty_mask = 0u;
    int g_cnt = 0;
    for (int l = 0; l < Q4_LAYERS; l++) {
        if (!m->layers[l].is_full_attn && g_cnt < (int)Q4_GDN_LAYERS) {
            m->gdn_idx[l] = (int8_t)(g_cnt++);
        } else {
            m->gdn_idx[l] = -1;
        }
    }
    for (int g = 0; g < (int)Q4_GDN_LAYERS; g++) {
        m->gdn_expected_pos[g]  = -1;
        m->gdn_last_s_ptr[g]    = NULL;
        m->gdn_last_conv_ptr[g] = NULL;
        m->gdn_last_epoch[g]    = 0ULL;
    }
    if (sizeof(q4_state_f16_t) != 2u || g_cnt != (int)Q4_GDN_LAYERS) return;
    if (!m->npu.enabled || !m->npu.dense_npu) return;
    const char *ev = getenv("Q4_GDN_CDSP");
    if (ev && atoi(ev) == 0) {
        HEXA_LOG("[NPU-GDN] Disabled via Q4_GDN_CDSP=0 (CPU DeltaNet parity path)");
        return;
    }
    for (int l = 0; l < Q4_LAYERS; l++) {
        if (m->layers[l].is_full_attn) continue;
        const layer_weights_t *lw = &m->layers[l];
        if (!lw->la_qkv.tile32_va || !lw->la_z.tile32_va || !lw->la_out.tile32_va ||
            !lw->la_conv || !lw->la_A_log || !lw->la_dt_bias || !lw->la_norm) {
            return;
        }
    }
    if (get_mem_avail_mb() < 950L) {
        HEXA_LOG("[NPU-GDN] Skipped (MemAvailable=%ld MB < 950 MB floor)", get_mem_avail_mb());
        return;
    }
    const size_t state_sz = (((size_t)Q4_GDN_LAYERS * Q4_GDN_STATE_STRIDE) + 0xfffffull) & ~0xfffffull;
    const size_t const_sz = (((size_t)Q4_GDN_LAYERS * Q4_GDN_CONST_STRIDE) + 0xfffffull) & ~0xfffffull;
    if (npu_map_chunk(&m->npu, state_sz, &m->gdn_state_chunk) != 0) {
        HEXA_LOG("[NPU-GDN] WARN: state ION map (%.1f MiB) failed; falling back to CPU",
                 (double)state_sz / (1024.0 * 1024.0));
        return;
    }
    if (npu_map_chunk(&m->npu, const_sz, &m->gdn_const_chunk) != 0) {
        (void)npu_unmap_chunk(&m->npu, m->gdn_state_chunk.dsp_va);
        memset(&m->gdn_state_chunk, 0, sizeof(m->gdn_state_chunk));
        HEXA_LOG("[NPU-GDN] WARN: const ION map (%.1f MiB) failed; falling back to CPU",
                 (double)const_sz / (1024.0 * 1024.0));
        return;
    }
    memset(m->gdn_state_chunk.host, 0, state_sz);
    memset(m->gdn_const_chunk.host, 0, const_sz);

    /* Pack per-layer GDN constants: tap-major BF16 conv_w_tap[4][8192] + A_exp[32] + dt_bias[32] + la_norm[128] */
    for (int l = 0; l < Q4_LAYERS; l++) {
        int g = m->gdn_idx[l];
        if (g < 0) continue;
        const layer_weights_t *lw = &m->layers[l];
        uint8_t *dst = m->gdn_const_chunk.host + (size_t)g * Q4_GDN_CONST_STRIDE;
        uint16_t *cw_tap = (uint16_t *)(dst + Q4_GDN_CONST_CONV_OFF);
        for (int c = 0; c < Q4_LA_QKV_DIM; c++) {
            cw_tap[0 * Q4_LA_QKV_DIM + c] = lw->la_conv[c * 4 + 0];
            cw_tap[1 * Q4_LA_QKV_DIM + c] = lw->la_conv[c * 4 + 1];
            cw_tap[2 * Q4_LA_QKV_DIM + c] = lw->la_conv[c * 4 + 2];
            cw_tap[3 * Q4_LA_QKV_DIM + c] = lw->la_conv[c * 4 + 3];
        }
        float *a_exp = (float *)(dst + Q4_GDN_CONST_AEXP_OFF);
        float *dt_b  = (float *)(dst + Q4_GDN_CONST_DTB_OFF);
        for (int hv = 0; hv < Q4_LA_HV; hv++) {
            a_exp[hv] = -expf(bf16_to_f32(lw->la_A_log[hv]));
            dt_b[hv]  = bf16_to_f32(lw->la_dt_bias[hv]);
        }
        memcpy(dst + Q4_GDN_CONST_NORM_OFF, lw->la_norm, (size_t)Q4_LA_DV * sizeof(uint16_t));
    }
    npu_flush_chunk_to_dsp(&m->npu, &m->gdn_state_chunk);
    npu_flush_chunk_to_dsp(&m->npu, &m->gdn_const_chunk);

    m->gdn_cdsp_enabled   = 1;
    m->gdn_cpu_dirty_mask = 0x3fffffffu;
    m->gdn_dsp_dirty_mask = 0u;
    HEXA_LOG("[NPU-GDN] Fused CDSP DeltaNet decode enabled: 30 layers (%.0f MiB state + %.0f MiB const ION)",
             (double)state_sz / (1024.0 * 1024.0), (double)const_sz / (1024.0 * 1024.0));
}

/* Fused B=1..4 CDSP DeltaNet decode step (used by run_linear_attn_ex & ready for qwen4_batch.h).
 * Returns 0 on success, <0 to trigger clean CPU fallback. */
static int q4_gdn_run_batch_cdsp(q4_model_t *m, int l, const float *x_all, int B,
                                 float *out_all, int skip_out_proj,
                                 q4_state_f16_t *snap_s_pre_out,
                                 float *replay_qkv_out,
                                 float *const *conv_snaps_out,
                                 int n_snaps_out,
                                 float (*replay_a_out)[Q4_LA_HV],
                                 float (*replay_b_out)[Q4_LA_HV]) {
    if (!m || !m->gdn_cdsp_enabled || !m->npu.enabled || B < 1 || B > 4 || l < 0 || l >= Q4_LAYERS) return -1;
    int g = m->gdn_idx[l];
    if (g < 0 || g >= (int)Q4_GDN_LAYERS) return -1;
    const layer_weights_t *lw = &m->layers[l];
    if (!lw->la_qkv.tile32_va || !lw->la_z.tile32_va || (!skip_out_proj && !lw->la_out.tile32_va)) return -1;

    /* Tiny 32x2048 la_a & la_b projections stay on Oryon CPU (~3 us/tok) */
    float ab[4][Q4_GDN_AB_DIM];
    for (int t = 0; t < B; t++) {
        const float *xt = x_all + (size_t)t * Q4_D;
        xq_cpu_t xq;
#if defined(Q4_HAS_ARM_DOT)
        quantize_x_cpu(xt, Q4_D, 64, &xq);
#endif
        gemv_ctx_t ca = { &lw->la_a, xt, &xq, ab[t] };
        gemv_ctx_t cb = { &lw->la_b, xt, &xq, ab[t] + Q4_LA_HV };
        gemv_q8_slice(0, 1, &ca);
        gemv_q8_slice(0, 1, &cb);
        if (replay_a_out && replay_b_out && t < n_snaps_out) {
            memcpy(replay_a_out[t], ab[t],            Q4_LA_HV * sizeof(float));
            memcpy(replay_b_out[t], ab[t] + Q4_LA_HV, Q4_LA_HV * sizeof(float));
        }
    }

    const uint32_t bit = 1u << (uint32_t)g;
    const int need_upload = ((m->gdn_cpu_dirty_mask & bit) != 0u) ||
                            (m->gdn_expected_pos[g]  != m->state.pos) ||
                            (m->gdn_last_s_ptr[g]    != (const void *)m->state.la_S[l]) ||
                            (m->gdn_last_conv_ptr[g] != (const void *)m->state.la_conv[l]) ||
                            (m->gdn_last_epoch[g]    != m->state.kvlog_epoch);

    const size_t x_bytes  = (size_t)B * Q4_D * sizeof(float);
    const size_t ab_bytes = (size_t)B * Q4_GDN_AB_DIM * sizeof(float);
    const uint32_t x_off  = Q4_NPU_IO_X_OFF;
    const uint32_t ab_off = (uint32_t)x_bytes; /* 8192..32768 (always 128B aligned; 4x smaller flush for B=1!) */
    memcpy(m->npu.io_buf + x_off,  x_all, x_bytes);
    memcpy(m->npu.io_buf + ab_off, ab,    ab_bytes);

    struct q4_dq_buffer txb[2];
    uint32_t n_txb = 0u;
    txb[n_txb++] = (struct q4_dq_buffer){
        (uint32_t)m->npu.io_fd, (uint32_t)(ab_off + ab_bytes), 0u,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };

    const size_t st_off = (size_t)g * Q4_GDN_STATE_STRIDE;
    uint32_t flags = skip_out_proj ? Q4_GDN_F_SKIP_OUT_PROJ : 0u;
    if (need_upload) {
        memcpy(m->gdn_state_chunk.host + st_off,                   m->state.la_S[l],    Q4_GDN_S_BYTES);
        memcpy(m->gdn_state_chunk.host + st_off + Q4_GDN_S_BYTES,  m->state.la_conv[l], Q4_GDN_CONV_BYTES);
        txb[n_txb++] = (struct q4_dq_buffer){
            (uint32_t)m->gdn_state_chunk.fd, Q4_GDN_STATE_STRIDE, (uint32_t)st_off,
            Q4_DQ_BUF_FLUSH_SENDER, {0}
        };
        flags |= Q4_GDN_F_INVAL_STATE;
    }

    const int dsp_need_snap_s = (snap_s_pre_out != NULL && !need_upload);
    const int want_replay = (B > 1) && (dsp_need_snap_s ||
                                        (replay_qkv_out != NULL && n_snaps_out > 0) ||
                                        (conv_snaps_out != NULL && n_snaps_out > 0));
    uint32_t replay_off = 0u, snap_s_off = 0u;
    if (want_replay) {
        flags |= Q4_GDN_F_EXPORT_REPLAY;
        replay_off = 1048576u; /* 1.0 MiB offset in io_buf (well past 576 KiB scratch) */
        if (dsp_need_snap_s) snap_s_off = 2097152u; /* 2.0 MiB offset (1.0 MiB S_in copy -> ends at 3.0 MiB < 4.5 MiB) */
    }

    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.q4_gdn.op          = Q4_OP_Q4_GDN_STEP;
    cmd.q4_gdn.batch       = (uint32_t)B;
    cmd.q4_gdn.flags       = flags;
    cmd.q4_gdn.x_off       = x_off;
    cmd.q4_gdn.ab_off      = ab_off;
    cmd.q4_gdn.y_off       = Q4_NPU_IO_Y_OFF;
    cmd.q4_gdn.scratch_off = 0u;
    cmd.q4_gdn.qkv_va      = lw->la_qkv.tile32_va;
    cmd.q4_gdn.z_va        = lw->la_z.tile32_va;
    cmd.q4_gdn.out_va      = skip_out_proj ? 0u : lw->la_out.tile32_va;
    cmd.q4_gdn.s_in_va     = m->gdn_state_chunk.dsp_va + (uint32_t)st_off;
    cmd.q4_gdn.s_out_va    = cmd.q4_gdn.s_in_va;
    cmd.q4_gdn.conv_s_va   = cmd.q4_gdn.s_in_va + Q4_GDN_S_BYTES;
    cmd.q4_gdn.const_va    = m->gdn_const_chunk.dsp_va + (uint32_t)((size_t)g * Q4_GDN_CONST_STRIDE);
    cmd.q4_gdn.replay_off  = replay_off;
    cmd.q4_gdn.snap_s_off  = snap_s_off;

    q4_npu_resp_t resp = npu_dq_call(&m->npu, &cmd, txb, n_txb);
    if (resp.status != 0) return -2;

    const size_t out_bytes = (size_t)B * (size_t)(skip_out_proj ? Q4_LA_Z_DIM : Q4_D) * sizeof(float);
    memcpy(out_all, m->npu.io_buf + Q4_NPU_IO_Y_OFF, out_bytes);

    if (want_replay) {
        const int n_rep = B - 1;
        const int n_cp  = (n_snaps_out < n_rep) ? n_snaps_out : n_rep;
        if (replay_qkv_out && n_cp > 0) {
            memcpy(replay_qkv_out, m->npu.io_buf + replay_off, (size_t)n_cp * Q4_LA_QKV_DIM * sizeof(float));
        }
        if (conv_snaps_out && n_cp > 0) {
            const uint8_t *cs_base = m->npu.io_buf + replay_off + (size_t)n_rep * Q4_LA_QKV_DIM * sizeof(float);
            for (int t = 0; t < n_cp; t++) {
                if (conv_snaps_out[t]) {
                    memcpy(conv_snaps_out[t], cs_base + (size_t)t * Q4_GDN_CONV_BYTES, Q4_GDN_CONV_BYTES);
                }
            }
        }
        if (dsp_need_snap_s) {
            memcpy(snap_s_pre_out, m->npu.io_buf + snap_s_off, Q4_GDN_S_BYTES);
        }
    }
    if (snap_s_pre_out && need_upload) {
        memcpy(snap_s_pre_out, m->state.la_S[l], Q4_GDN_S_BYTES);
    }

    m->gdn_cpu_dirty_mask  &= ~bit;
    m->gdn_dsp_dirty_mask  |= bit;
    m->gdn_expected_pos[g]  = m->state.pos + B;
    m->gdn_last_s_ptr[g]    = (const void *)m->state.la_S[l];
    m->gdn_last_conv_ptr[g] = (const void *)m->state.la_conv[l];
    m->gdn_last_epoch[g]    = m->state.kvlog_epoch;
    return 0;
}
#else
static inline void q4_gdn_mark_host_dirty(q4_model_t *m) { (void)m; }
static inline void q4_gdn_mark_layer_host_dirty(q4_model_t *m, int l) { (void)m; (void)l; }
static inline int  q4_gdn_sync_layer_to_host(q4_model_t *m, int l) { (void)m; (void)l; return 0; }
static inline int  q4_gdn_sync_to_host(q4_model_t *m) { (void)m; return 0; }
static inline int  q4_gdn_run_batch_cdsp(q4_model_t *m, int l, const float *x_all, int B,
                                         float *out_all, int skip_out_proj,
                                         q4_state_f16_t *snap_s_pre_out,
                                         float *replay_qkv_out,
                                         float *const *conv_snaps_out,
                                         int n_snaps_out,
                                         float (*replay_a_out)[Q4_LA_HV],
                                         float (*replay_b_out)[Q4_LA_HV]) {
    (void)m; (void)l; (void)x_all; (void)B; (void)out_all; (void)skip_out_proj;
    (void)snap_s_pre_out; (void)replay_qkv_out; (void)conv_snaps_out; (void)n_snaps_out;
    (void)replay_a_out; (void)replay_b_out;
    return -1;
}
#endif

/* ---------------- Core Qwen4 Ops ---------------- */
static void rmsnorm_0centered(const float *x, const uint16_t *w, int dim, int group_size, float *out) {
    int ng = dim / group_size;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * group_size;
        const uint16_t *wg = w + g * group_size;
        float *og = out + g * group_size;
#if defined(__aarch64__)
        float32x4_t vss0 = vdupq_n_f32(0.0f), vss1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < group_size; i += 8) {
            float32x4_t a = vld1q_f32(xg + i), b = vld1q_f32(xg + i + 4);
            vss0 = vfmaq_f32(vss0, a, a);
            vss1 = vfmaq_f32(vss1, b, b);
        }
        float inv = 1.0f / sqrtf(vaddvq_f32(vaddq_f32(vss0, vss1)) / (float)group_size + Q4_EPS);
        float32x4_t vinv = vdupq_n_f32(inv), vone = vdupq_n_f32(1.0f);
        for (int i = 0; i < group_size; i += 8) {
            uint16x8_t bw = vld1q_u16(wg + i);
            float32x4_t w0 = vaddq_f32(vone, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16)));
            float32x4_t w1 = vaddq_f32(vone, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16)));
            vst1q_f32(og + i,     vmulq_f32(vmulq_f32(vld1q_f32(xg + i),     vinv), w0));
            vst1q_f32(og + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(xg + i + 4), vinv), w1));
        }
#else
        float ss = 0.0f;
        for (int i = 0; i < group_size; i++) ss += xg[i] * xg[i];
        float inv = 1.0f / sqrtf(ss / (float)group_size + Q4_EPS);
        for (int i = 0; i < group_size; i++) og[i] = (xg[i] * inv) * (1.0f + bf16_to_f32(wg[i]));
#endif
    }
}

static void hc_collapse_cpu(q4_model_t *m, const hc_weights_t *hc, const float *H,
                            float *Hn_scratch, float *x_in, float *inj_out) {
    rmsnorm_0centered(H, hc->hc_norm, Q4_CD, Q4_D, Hn_scratch);
    /* Fast Oryon CPU NEON USDOT path for mHC (2 MB/call: 256x8192 + 8192x256 + NEON fast_sigmoid) */
    float z[Q4_HC_R], raw_inj[Q4_C];
    xq_cpu_t xq_h;
#if defined(Q4_HAS_ARM_DOT)
    quantize_x_cpu(Hn_scratch, Q4_CD, 64, &xq_h);
#endif
    gemv_ctx_t cd = { &hc->down, Hn_scratch, &xq_h, z };
    if (hc->down.bits == 4) cpu_pool_run(&m->pool, gemv_q4_g64_slice, &cd);
    else cpu_pool_run(&m->pool, gemv_q8_slice, &cd);
    if (inj_out) {
        gemv_ctx_t ci = { &hc->inject, Hn_scratch, &xq_h, raw_inj };
        gemv_q8_slice(0, 1, &ci);
        for (int s = 0; s < Q4_C; s++) inj_out[s] = 2.0f * sigmoid_f(raw_inj[s] * 0.25f);
    }
    for (int i = 0; i < Q4_HC_R; i++) z[i] = silu_f(z[i] * 0.25f);
    float mv[Q4_CD];
    xq_cpu_t xq_z;
#if defined(Q4_HAS_ARM_DOT)
    quantize_x_cpu(z, Q4_HC_R, 64, &xq_z);
#endif
    gemv_ctx_t cu = { &hc->up, z, &xq_z, mv };
    if (hc->up.bits == 4) cpu_pool_run(&m->pool, gemv_q4_g64_slice, &cu);
    else cpu_pool_run(&m->pool, gemv_q8_slice, &cu);
#if defined(__aarch64__)
    float32x4_t vq = vdupq_n_f32(0.25f);
    for (int d = 0; d < Q4_D; d += 4) {
        float32x4_t acc = vmulq_f32(fast_sigmoidq_f32(vld1q_f32(mv + 0 * Q4_D + d)), vld1q_f32(Hn_scratch + 0 * Q4_D + d));
        acc = vfmaq_f32(acc, fast_sigmoidq_f32(vld1q_f32(mv + 1 * Q4_D + d)), vld1q_f32(Hn_scratch + 1 * Q4_D + d));
        acc = vfmaq_f32(acc, fast_sigmoidq_f32(vld1q_f32(mv + 2 * Q4_D + d)), vld1q_f32(Hn_scratch + 2 * Q4_D + d));
        acc = vfmaq_f32(acc, fast_sigmoidq_f32(vld1q_f32(mv + 3 * Q4_D + d)), vld1q_f32(Hn_scratch + 3 * Q4_D + d));
        vst1q_f32(x_in + d, vmulq_f32(acc, vq));
    }
#else
    for (int d = 0; d < Q4_D; d++) {
        float acc = 0.0f;
        for (int s = 0; s < Q4_C; s++) {
            int idx = s * Q4_D + d;
            acc += sigmoid_f(mv[idx]) * Hn_scratch[idx];
        }
        x_in[d] = 0.25f * acc;
    }
#endif
}

static void hc_collapse(q4_model_t *m, const hc_weights_t *hc, const float *H,
                        float *Hn_scratch, float *x_in, float *inj_out) {
#ifdef Q4_HAS_HEXAGON_NPU
    if ((m->npu_hc || hc->down.tile32_va) && m->npu.enabled && m->npu.dense_npu &&
        hc->down.w_va && hc->down.bits == 4 && hc->up.w_va && hc->up.bits == 4 &&
        (!inj_out || hc->inject.w_va)) {
        rmsnorm_0centered(H, hc->hc_norm, Q4_CD, Q4_D, Hn_scratch);
        npu_submit_hc_collapse(&m->npu, hc, Hn_scratch, inj_out != NULL);
        npu_finish_hc_collapse(&m->npu, x_in, inj_out);
        return;
    }
#endif
    hc_collapse_cpu(m, hc, H, Hn_scratch, x_in, inj_out);
}

/* ---------------- Model Loader ---------------- */
static int q4_model_load(q4_model_t *m, const char *dir, const char *dense_name, int nthreads, int cache_mb, int max_seq,
                         int use_npu, int npu_moe_only) {
    memset(m, 0, sizeof(*m));
    m->npu_hc = 1;       /* Verified winner on Hexagon v79: faster + cooler CPU */
    m->npu_gemm_out = 1; /* Single-read Hexagon v79 Q4_OP_Q4_GEMM for B=2..4 la_out/fa_o */
    m->lm_topk_hint = 2; /* Greedy default (CLI); server sets Q4_LM_TOPK (48) for sampling */
    m->cs_margin = 1e30f;
    {
        const char *w2ev = getenv("Q4_WAVE2_NPU_OFFLOAD");
        if (w2ev && w2ev[0]) g_q4_wave2_npu_offload = atoi(w2ev) ? 1 : 0;
        const char *ssev = getenv("Q4_NO_SELF_SPEC");
        if (ssev && ssev[0]) g_q4_no_self_spec = atoi(ssev) ? 1 : 0;
        const char *ncev = getenv("Q4_NUCLEUS_MOE");
        if (ncev && ncev[0]) {
            float np = (float)atof(ncev);
            if (np > 0.1f && np <= 1.0f) {
                g_moe_nucleus_p = g_base_moe_nucleus_p = np;
                if (np < 1.0f && g_moe_cold_min_w <= 0.0f) {
                    g_moe_cold_min_w = g_base_moe_cold_min_w = 0.035f;
                }
            }
        }
    }
    char path[512];

    q4_resolve_file(dir, "qwen4_tok.bin", path, sizeof(path));
    if (q4_tok_load(&m->tok, path) != 0) { fprintf(stderr, "Failed loading %s\n", path); return -1; }

    cpu_pool_init(&m->pool, nthreads);

#ifdef Q4_HAS_HEXAGON_NPU
    if (use_npu) {
        int nrc = npu_init(&m->npu, g_npu_skel_dir);
        if (nrc != 0) {
            HEXA_LOG("WARN: NPU init failed (rc=%d, skel=%s), falling back to CPU", nrc, g_npu_skel_dir);
        } else {
            m->npu.dense_npu = !npu_moe_only;
        }
    }
#else
    (void)use_npu; (void)npu_moe_only;
#endif

    snprintf(path, sizeof(path), "%s/%s", dir, dense_name);
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu) {
        /* Leave headroom for expert cache + safety floor */
        int reserve = (cache_mb > 384 ? 384 : cache_mb) + 320;
        if (dense_load_npu(&m->dense, dir, path, &m->npu, &m->pool, reserve) != 0) return -2;
    } else
#endif
    {
        if (dense_load_mmap(&m->dense, path) != 0) return -2;
    }

    /* Bind all 40 layers, PLE, final_hc, and lm_head BEFORE expert_cache_init so Fused CDSP GDN (35 MiB ION)
     * maps cleanly before Tier-1 expert cache claims memory down to the 950 MB MagicOS floor! */
    int fa_i = 0;
    for (int l = 0; l < Q4_LAYERS; l++) {
        layer_weights_t *lw = &m->layers[l];
        char p[160], q[192];
        snprintf(p, sizeof(p), "language_model.model.layers.%d", l);
        lw->is_full_attn = (((l + 1) % 4) == 0);

        snprintf(q, sizeof(q), "%s.attn_hyper_connection.hc_norm.weight", p);
        lw->attn_hc.hc_norm = dense_find(&m->dense, q);
        lw->attn_hc.hc_norm_va = dense_find_va(&m->dense, q);
        snprintf(q, sizeof(q), "%s.attn_hyper_connection.input_mix_weight_down", p); lw->attn_hc.down = dense_qmat(&m->dense, q, 256, 8192, 8, 64);
        snprintf(q, sizeof(q), "%s.attn_hyper_connection.input_mix_weight_up", p); lw->attn_hc.up = dense_qmat(&m->dense, q, 8192, 256, 8, 64);
        snprintf(q, sizeof(q), "%s.attn_hyper_connection.block_inject_weight", p); lw->attn_hc.inject = dense_qmat(&m->dense, q, 4, 8192, 8, 64);

        snprintf(q, sizeof(q), "%s.mlp_hyper_connection.hc_norm.weight", p);
        lw->mlp_hc.hc_norm = dense_find(&m->dense, q);
        lw->mlp_hc.hc_norm_va = dense_find_va(&m->dense, q);
        snprintf(q, sizeof(q), "%s.mlp_hyper_connection.input_mix_weight_down", p); lw->mlp_hc.down = dense_qmat(&m->dense, q, 256, 8192, 8, 64);
        snprintf(q, sizeof(q), "%s.mlp_hyper_connection.input_mix_weight_up", p); lw->mlp_hc.up = dense_qmat(&m->dense, q, 8192, 256, 8, 64);
        snprintf(q, sizeof(q), "%s.mlp_hyper_connection.block_inject_weight", p); lw->mlp_hc.inject = dense_qmat(&m->dense, q, 4, 8192, 8, 64);

        if (!lw->is_full_attn) {
            snprintf(q, sizeof(q), "%s.linear_attn.in_proj_qkv", p); lw->la_qkv = dense_qmat(&m->dense, q, 8192, 2048, 8, 64);
            snprintf(q, sizeof(q), "%s.linear_attn.in_proj_z", p);   lw->la_z   = dense_qmat(&m->dense, q, 4096, 2048, 8, 64);
            snprintf(q, sizeof(q), "%s.linear_attn.in_proj_a", p);   lw->la_a   = dense_qmat(&m->dense, q, 32,   2048, 8, 64);
            snprintf(q, sizeof(q), "%s.linear_attn.in_proj_b", p);   lw->la_b   = dense_qmat(&m->dense, q, 32,   2048, 8, 64);
            snprintf(q, sizeof(q), "%s.linear_attn.out_proj", p);    lw->la_out = dense_qmat(&m->dense, q, 2048, 4096, 8, 64);
            snprintf(q, sizeof(q), "%s.linear_attn.conv1d.weight", p); lw->la_conv = dense_find(&m->dense, q);
            snprintf(q, sizeof(q), "%s.linear_attn.A_log", p);         lw->la_A_log = dense_find(&m->dense, q);
            snprintf(q, sizeof(q), "%s.linear_attn.dt_bias", p);       lw->la_dt_bias = dense_find(&m->dense, q);
            snprintf(q, sizeof(q), "%s.linear_attn.norm.weight", p);   lw->la_norm = dense_find(&m->dense, q);
        } else {
            lw->fa_idx = fa_i++;
            snprintf(q, sizeof(q), "%s.self_attn.q_proj", p); lw->fa_q = dense_qmat(&m->dense, q, 8192, 2048, 8, 64);
            snprintf(q, sizeof(q), "%s.self_attn.k_proj", p); lw->fa_k = dense_qmat(&m->dense, q, 512,  2048, 8, 64);
            snprintf(q, sizeof(q), "%s.self_attn.v_proj", p); lw->fa_v = dense_qmat(&m->dense, q, 512,  2048, 8, 64);
            snprintf(q, sizeof(q), "%s.self_attn.o_proj", p); lw->fa_o = dense_qmat(&m->dense, q, 2048, 4096, 8, 64);
            snprintf(q, sizeof(q), "%s.self_attn.q_norm.weight", p); lw->fa_q_norm = dense_find(&m->dense, q);
            snprintf(q, sizeof(q), "%s.self_attn.k_norm.weight", p); lw->fa_k_norm = dense_find(&m->dense, q);
            snprintf(q, sizeof(q), "%s.self_attn.indexer.index_qk_proj", p);
            lw->qsa_qk = dense_qmat_opt(&m->dense, q, (Q4_QSA_HQ + 1) * Q4_QSA_HD, Q4_D, 8, 64);
            snprintf(q, sizeof(q), "%s.self_attn.indexer.q_layernorm.weight", p);
            lw->qsa_q_norm = dense_find_opt(&m->dense, q);
            snprintf(q, sizeof(q), "%s.self_attn.indexer.k_layernorm.weight", p);
            lw->qsa_k_norm = dense_find_opt(&m->dense, q);
            if (!lw->qsa_qk.w || !lw->qsa_q_norm || !lw->qsa_k_norm) {
                lw->qsa_q_norm = lw->qsa_k_norm = NULL;
            }
        }

        snprintf(q, sizeof(q), "%s.mlp.gate.weight", p);
        {
            int ig = dense_find_idx(&m->dense, q);
            if (ig < 0) return -6;
            lw->mlp_gate    = (const uint16_t *)m->dense.ents[ig].host_ptr;
            lw->mlp_gate_va = m->dense.ents[ig].dsp_va;
        }
        snprintf(q, sizeof(q), "%s.mlp.shared_expert.gate_proj", p); lw->sh_gate = dense_qmat(&m->dense, q, 512, 2048, 8, 128);
        snprintf(q, sizeof(q), "%s.mlp.shared_expert.up_proj", p);   lw->sh_up   = dense_qmat(&m->dense, q, 512, 2048, 8, 128);
        snprintf(q, sizeof(q), "%s.mlp.shared_expert.down_proj", p); lw->sh_down = dense_qmat(&m->dense, q, 2048, 512, 8, 128);
        snprintf(q, sizeof(q), "%s.mlp.shared_expert_gate", p);      lw->sh_exp_gate = dense_qmat(&m->dense, q, 1, 2048, 8, 64);
        lw->sh_exp_va = 0u;
        if (lw->sh_gate.bits == 4 && lw->sh_gate.group_size == 64 &&
            lw->sh_up.bits == 4 && lw->sh_up.group_size == 64 &&
            lw->sh_down.bits == 4 && lw->sh_down.group_size == 64 &&
            lw->sh_gate.w_va != 0u &&
            lw->sh_gate.s_va == lw->sh_gate.w_va + Q4_EXPERT_PROJ_W &&
            lw->sh_gate.b_va == lw->sh_gate.w_va + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S &&
            lw->sh_up.w_va   == lw->sh_gate.w_va + Q4_EXPERT_ONE &&
            lw->sh_up.s_va   == lw->sh_up.w_va + Q4_EXPERT_PROJ_W &&
            lw->sh_up.b_va   == lw->sh_up.w_va + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S &&
            lw->sh_down.w_va == lw->sh_gate.w_va + 2u * Q4_EXPERT_ONE &&
            lw->sh_down.s_va == lw->sh_down.w_va + Q4_EXPERT_PROJ_W &&
            lw->sh_down.b_va == lw->sh_down.w_va + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S) {
            lw->sh_exp_va = lw->sh_gate.w_va;
        }
    }

    const char *pp = "language_model.model.layers.1.ple";
    char q[192];
    snprintf(q, sizeof(q), "%s.ple_embedding.layer_multipliers", pp); m->ple.multipliers = dense_find(&m->dense, q);
    snprintf(q, sizeof(q), "%s.ple_embedding.ngram_heads_vocab_sizes", pp); m->ple.vocab_sizes = dense_find(&m->dense, q);
    snprintf(q, sizeof(q), "%s.ple_embedding.ngram_heads_offsets", pp); m->ple.offsets = dense_find(&m->dense, q);
    snprintf(q, sizeof(q), "%s.key_proj", pp);   m->ple.key_proj   = dense_qmat(&m->dense, q, 8192, 2048, 8, 64);
    snprintf(q, sizeof(q), "%s.value_proj", pp); m->ple.value_proj = dense_qmat(&m->dense, q, 2048, 2048, 8, 64);
    snprintf(q, sizeof(q), "%s.norm_key.weight", pp);   m->ple.norm_key   = dense_find(&m->dense, q);
    snprintf(q, sizeof(q), "%s.norm_query.weight", pp); m->ple.norm_query = dense_find(&m->dense, q);
    snprintf(q, sizeof(q), "%s.norm_conv.weight", pp);  m->ple.norm_conv  = dense_find(&m->dense, q);
    snprintf(q, sizeof(q), "%s.conv1d.weight", pp);     m->ple.conv1d     = dense_find(&m->dense, q);

    m->final_hc.hc_norm = dense_find(&m->dense, "language_model.model.hyper_connection_mixer.hc_norm.weight");
    m->final_hc.hc_norm_va = dense_find_va(&m->dense, "language_model.model.hyper_connection_mixer.hc_norm.weight");
    m->final_hc.down    = dense_qmat(&m->dense, "language_model.model.hyper_connection_mixer.input_mix_weight_down", 256, 8192, 8, 64);
    m->final_hc.up      = dense_qmat(&m->dense, "language_model.model.hyper_connection_mixer.input_mix_weight_up", 8192, 256, 8, 64);
    if (!m->dense.lm_head_npu_split) {
        m->lm_head = dense_qmat(&m->dense, "language_model.lm_head", Q4_VOCAB, Q4_D, 6, 64);
    }
    if (m->dense.missing_tensors > 0) {
        HEXA_LOG("FATAL: %d required dense tensor(s) missing; aborting model load", m->dense.missing_tensors);
        return -6;
    }

#ifdef Q4_HAS_HEXAGON_NPU
    q4_gdn_cdsp_init(m);
#endif

    snprintf(path, sizeof(path), "%s/qwen4_experts.bin", dir);
#ifdef Q4_HAS_HEXAGON_NPU
    if (expert_cache_init(&m->experts, path, cache_mb, &m->npu) != 0) return -3;
#else
    if (expert_cache_init(&m->experts, path, cache_mb) != 0) return -3;
#endif

    q4_resolve_embed_file(dir, path, sizeof(path));
    m->fd_embed = open(path, O_RDONLY);
    if (m->fd_embed < 0) { perror("open embed"); return -4; }
#ifdef POSIX_FADV_RANDOM
    (void)posix_fadvise(m->fd_embed, 0, 0, POSIX_FADV_RANDOM);
#endif
    {
        struct stat emst;
        m->embed_bf16 = (fstat(m->fd_embed, &emst) == 0 &&
                         (int64_t)emst.st_size >= (int64_t)Q4_VOCAB * Q4_EMBED_ROW_BYTES_BF16);
    }

    q4_resolve_engram_file(dir, path, sizeof(path));
    m->fd_engram = open(path, O_RDONLY);
    if (m->fd_engram < 0) { perror("open engram"); return -5; }
#ifdef POSIX_FADV_RANDOM
    (void)posix_fadvise(m->fd_engram, 0, 0, POSIX_FADV_RANDOM);
#endif
    {
        struct stat est;
        m->engram_bf16 = 0;
        if (fstat(m->fd_engram, &est) == 0 && (int64_t)est.st_size >= Q4_PLE_TOTAL_ROWS * Q4_PLE_ROW_BYTES_BF16) {
            m->engram_bf16 = 1;
        }
        q4_engram_cache_init(m);
        HEXA_LOG("[LOAD] Experts=%d slots (direct=%d) + embed=%s + engram=%s (%.2f GB), state init...",
                 m->experts.n_slots, m->experts.fd_direct >= 0,
                 m->embed_bf16 ? "BF16" : "Q8_g64",
                 m->engram_bf16 ? "BF16" : "Q4_g32",
                 (fstat(m->fd_engram, &est) == 0) ? (double)est.st_size / 1e9 : 0.0);
    }

    q4_state_init(&m->state, m->layers, max_seq);
    if (g_kv_pool_mb > 0) {
        if (q4_mflash_init(&m->state.mflash, g_kv_pool_mb, m->kvswap_dir) == 0) {
            fprintf(stderr, "[MFlashKV] Exact-LRU 4KiB block pool enabled: budget=%d MiB (%d x 20KiB pages, ~%d tok/layer hot)\n",
                    g_kv_pool_mb, m->state.mflash.max_slots,
                    (m->state.mflash.max_slots / Q4_FA_NUM) * Q4_KV_PAGE_TOKENS);
        }
    }
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->experts.npu_backed && m->experts.miss_buf && m->experts.miss_va) {
        g_q4v_npu = &m->npu;
        g_q4v_ec  = &m->experts;
    }
#endif
    return 0;
}

/* ---------------- Sub-block Implementations ---------------- */
static void lookup_embed(q4_model_t *m, int32_t tok, float *out_e) {
    if (m->embed_bf16) {
        uint16_t row[Q4_D];
        if (pread(m->fd_embed, row, sizeof(row), (off_t)tok * (off_t)Q4_EMBED_ROW_BYTES_BF16) != sizeof(row)) {
            HEXA_LOG("FATAL: embed bf16 pread tok=%d", tok);
#ifdef HEXA_JNI_LIB
            memset(out_e, 0, Q4_D * sizeof(float));
            return;
#else
            exit(1);
#endif
        }
#if defined(__aarch64__)
        for (int i = 0; i < Q4_D; i += 4) {
            uint16x4_t h = vld1_u16(row + i);
            vst1q_f32(out_e + i, vreinterpretq_f32_u32(vshll_n_u16(h, 16)));
        }
#else
        for (int i = 0; i < Q4_D; i++) out_e[i] = bf16_to_f32(row[i]);
#endif
        return;
    }
    uint8_t row[Q4_EMBED_ROW_BYTES];
    if (pread(m->fd_embed, row, sizeof(row), (off_t)tok * (off_t)Q4_EMBED_ROW_BYTES) != sizeof(row)) {
        HEXA_LOG("FATAL: embed pread tok=%d", tok);
#ifdef HEXA_JNI_LIB
        memset(out_e, 0, Q4_D * sizeof(float));
        return;
#else
        exit(1);
#endif
    }
    const uint8_t *w = row;
    const uint16_t *s = (const uint16_t *)(row + 2048);
    const uint16_t *b = (const uint16_t *)(row + 2112);
    for (int g = 0; g < 32; g++) {
        float sc = bf16_to_f32(s[g]), bi = bf16_to_f32(b[g]);
        for (int i = 0; i < 64; i++) out_e[g * 64 + i] = (float)w[g * 64 + i] * sc + bi;
    }
}

static void io_pool_start_raw(pool_fn_t fn, void *ctx);
static void io_pool_start_raw2(pool_fn_t fn1, pool_fn_t fn2, void *ctx);
static void io_pool_wait_copy(void);

typedef struct {
    int fd_engram;
    int engram_bf16;
    q4_engram_cache_t *ec;
    int B;
    int64_t row_ids[4][Q4_PLE_HEADS];
    float (*e_ple)[Q4_D];
    _Atomic uint32_t done_threads;
    _Atomic uint32_t waiter;
} ple_prefetch_ctx_t;

static ple_prefetch_ctx_t g_ple_pf;

static inline void q4_ec_lock(_Atomic uint32_t *lk) {
    uint32_t expected = 0u;
    while (!atomic_compare_exchange_weak_explicit(lk, &expected, 1u, memory_order_acquire, memory_order_relaxed)) {
        expected = 0u;
        cpu_relax();
    }
}
static inline void q4_ec_unlock(_Atomic uint32_t *lk) {
    atomic_store_explicit(lk, 0u, memory_order_release);
}

static inline void q4_ple_read_row_ex2(int fd, int is_bf16, q4_engram_cache_t *ec,
                                       int64_t row_id, float *dst, int allow_io) {
    if (row_id < 0) {
        memset(dst, 0, Q4_PLE_HDIM * sizeof(float));
        return;
    }
    const size_t rbytes = is_bf16 ? (size_t)Q4_PLE_ROW_BYTES_BF16 : (size_t)Q4_PLE_ROW_BYTES;
    uint8_t raw_buf[Q4_PLE_ROW_BYTES_BF16] __attribute__((aligned(16)));
    int hit = 0;
    uint32_t slot = 0u, stripe = 0u;

    if (ec && ec->enabled && ec->row_bytes == rbytes) {
        if (allow_io) __atomic_fetch_add(&g_engram_cache_lookups, 1ULL, __ATOMIC_RELAXED);
        uint64_t h = (uint64_t)row_id * 0x9e3779b97f4a7c15ULL;
        h ^= h >> 32;
        slot = (uint32_t)(h & (Q4_ENGRAM_CACHE_SLOTS - 1u));
        stripe = slot & (Q4_ENGRAM_CACHE_STRIPES - 1u);
        q4_ec_lock(&ec->locks[stripe]);
        if (ec->tags[slot] == row_id) {
            memcpy(raw_buf, ec->data + (size_t)slot * rbytes, rbytes);
            hit = 1;
        }
        q4_ec_unlock(&ec->locks[stripe]);
        if (hit && allow_io) __atomic_fetch_add(&g_engram_cache_hits, 1ULL, __ATOMIC_RELAXED);
    }

    if (!hit) {
        if (!allow_io) {
            memset(dst, 0, Q4_PLE_HDIM * sizeof(float));
            return;
        }
        if (pread(fd, raw_buf, rbytes, (off_t)row_id * (off_t)rbytes) != (ssize_t)rbytes) {
            HEXA_LOG("FATAL: engram %s pread row=%lld", is_bf16 ? "bf16" : "q4", (long long)row_id);
#ifdef HEXA_JNI_LIB
            memset(dst, 0, Q4_PLE_HDIM * sizeof(float));
            return;
#else
            exit(1);
#endif
        }
        if (ec && ec->enabled && ec->row_bytes == rbytes) {
            q4_ec_lock(&ec->locks[stripe]);
            ec->tags[slot] = row_id;
            memcpy(ec->data + (size_t)slot * rbytes, raw_buf, rbytes);
            q4_ec_unlock(&ec->locks[stripe]);
        }
    }

    if (is_bf16) {
        const uint16_t *raw = (const uint16_t *)raw_buf;
#if defined(__aarch64__)
        for (int i = 0; i < Q4_PLE_HDIM; i += 4) {
            uint16x4_t h = vld1_u16(raw + i);
            vst1q_f32(dst + i, vreinterpretq_f32_u32(vshll_n_u16(h, 16)));
        }
#else
        for (int i = 0; i < Q4_PLE_HDIM; i++) dst[i] = bf16_to_f32(raw[i]);
#endif
        return;
    }
    const uint8_t *w4 = raw_buf;
    const uint16_t *sc = (const uint16_t *)(raw_buf + 64);
    const uint16_t *bi = (const uint16_t *)(raw_buf + 72);
    for (int g = 0; g < 4; g++) {
        float fsc = bf16_to_f32(sc[g]), fbi = bf16_to_f32(bi[g]);
        for (int i = 0; i < 16; i++) {
            uint8_t byte = w4[g * 16 + i];
            dst[g * 32 + 2 * i]     = (float)(byte & 0x0f) * fsc + fbi;
            dst[g * 32 + 2 * i + 1] = (float)(byte >> 4)   * fsc + fbi;
        }
    }
}

static inline void q4_ple_read_row_ex(int fd, int is_bf16, q4_engram_cache_t *ec, int64_t row_id, float *dst) {
    q4_ple_read_row_ex2(fd, is_bf16, ec, row_id, dst, 1);
}

static inline void q4_ple_read_row(int fd, int is_bf16, int64_t row_id, float *dst) {
    q4_ple_read_row_ex2(fd, is_bf16, g_active_engram_cache, row_id, dst, 1);
}

static void ple_prefetch_worker(int tid, int nt, void *vctx) {
    ple_prefetch_ctx_t *c = (ple_prefetch_ctx_t *)vctx;
    int total = c->B * Q4_PLE_HEADS;
    for (int idx = tid; idx < total; idx += nt) {
        int b = idx / Q4_PLE_HEADS;
        int h = idx % Q4_PLE_HEADS;
        q4_ple_read_row_ex(c->fd_engram, c->engram_bf16, c->ec, c->row_ids[b][h],
                           c->e_ple[b] + h * Q4_PLE_HDIM);
    }
    if (atomic_fetch_add_explicit(&c->done_threads, 1u, memory_order_acq_rel) == 3u) {
        atomic_thread_fence(memory_order_seq_cst);
        if (atomic_load_explicit(&c->waiter, memory_order_seq_cst) != 0u) {
            futex_wake_all(&c->done_threads);
        }
    }
}

/* Dispatch Layer-1 Engram B*16 row reads asynchronously on 4-thread io_pool BEFORE Layer 0 runs! */
static void ple_prefetch_start_batch(q4_model_t *m, const int32_t *toks, int B) {
    if (B < 1 || B > 4 || m->fd_engram < 0) return;
    int64_t p1 = m->state.ple_prev1;
    int64_t p2 = m->state.ple_prev2;
    g_ple_pf.fd_engram = m->fd_engram;
    g_ple_pf.engram_bf16 = m->engram_bf16;
    g_ple_pf.ec = &m->engram_cache;
    g_ple_pf.B = B;
    g_ple_pf.e_ple = m->ple_e_buf;
    for (int b = 0; b < B; b++) {
        int64_t s0 = (int64_t)toks[b];
        int64_t s1 = p1;
        int64_t s2 = (s1 == Q4_TOK_EOS) ? Q4_TOK_EOS : p2;
        int64_t mix2 = (s0 * m->ple.multipliers[0]) ^ (s1 * m->ple.multipliers[1]);
        int64_t mix3 = mix2 ^ (s2 * m->ple.multipliers[2]);
        for (int h = 0; h < Q4_PLE_HEADS; h++) {
            int64_t mix = (h < 8) ? mix2 : mix3;
            g_ple_pf.row_ids[b][h] = (mix % m->ple.vocab_sizes[h]) + m->ple.offsets[h];
        }
        p2 = s1;
        p1 = s0;
    }
    atomic_store_explicit(&g_ple_pf.waiter, 0u, memory_order_relaxed);
    atomic_store_explicit(&g_ple_pf.done_threads, 0u, memory_order_release);
    m->ple_prefetched = B;
    io_pool_start_raw(ple_prefetch_worker, &g_ple_pf);
}

static inline void ple_prefetch_wait(void) {
    uint32_t spins = 0u;
    const uint32_t max_spin = g_ventuno_fast ? 200000u : 4000u;
    uint32_t cur;
    while ((cur = atomic_load_explicit(&g_ple_pf.done_threads, memory_order_acquire)) < 4u) {
        if (++spins < max_spin) {
            cpu_relax();
        } else {
            atomic_store_explicit(&g_ple_pf.waiter, 1u, memory_order_seq_cst);
            cur = atomic_load_explicit(&g_ple_pf.done_threads, memory_order_seq_cst);
            if (cur < 4u) futex_wait_u32(&g_ple_pf.done_threads, cur);
            atomic_store_explicit(&g_ple_pf.waiter, 0u, memory_order_relaxed);
            spins = 0u;
        }
    }
}

static void run_ple_engram(q4_model_t *m, int32_t tok, float *H) {
    double t0 = now_s();
    int64_t s0 = (int64_t)tok;
    int64_t s1 = m->state.ple_prev1;
    int64_t s2 = (s1 == Q4_TOK_EOS) ? Q4_TOK_EOS : m->state.ple_prev2;
    m->state.ple_prev2 = s1;
    m->state.ple_prev1 = s0;

    float e_ple_local[Q4_D];
    const float *e_ple = e_ple_local;
    if (m->ple_prefetched == 1) {
        ple_prefetch_wait();
        m->ple_prefetched = 0;
        e_ple = m->ple_e_buf[0];
    } else {
        int64_t mix2 = (s0 * m->ple.multipliers[0]) ^ (s1 * m->ple.multipliers[1]);
        int64_t mix3 = mix2 ^ (s2 * m->ple.multipliers[2]);
        for (int h = 0; h < Q4_PLE_HEADS; h++) {
            int64_t mix = (h < 8) ? mix2 : mix3;
            int64_t row_id = (mix % m->ple.vocab_sizes[h]) + m->ple.offsets[h];
            q4_ple_read_row_ex2(m->fd_engram, m->engram_bf16, &m->engram_cache,
                                row_id, e_ple_local + h * Q4_PLE_HDIM, !m->self_spec_draft);
        }
    }
    m->ple_io_s += now_s() - t0;

    double tp0 = now_s();
    float k_raw[Q4_CD], k[Q4_CD], q[Q4_CD], v[Q4_D], gv[Q4_CD], gv_norm[Q4_CD];
    const qmat_t *ms[4] = { &m->ple.key_proj, &m->ple.value_proj, NULL, NULL };
    float *ys[4] = { k_raw, v, NULL, NULL };
    qmat_gemv_batch(m, e_ple, 2, ms, ys);
    rmsnorm_0centered(k_raw, m->ple.norm_key, Q4_CD, Q4_D, k);
    rmsnorm_0centered(H, m->ple.norm_query, Q4_CD, Q4_D, q);

    const float inv_sqrt_d = 1.0f / sqrtf((float)Q4_D);
    for (int s = 0; s < Q4_C; s++) {
        float dot = 0.0f;
        const float *ks = k + s * Q4_D, *qs = q + s * Q4_D;
        for (int d = 0; d < Q4_D; d++) dot += ks[d] * qs[d];
        dot *= inv_sqrt_d;
        float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
        float ad = fabsf(dot);
        float gate = sigmoid_f(sgn * sqrtf(ad > Q4_EPS ? ad : Q4_EPS));
        float *gvs = gv + s * Q4_D;
        for (int d = 0; d < Q4_D; d++) gvs[d] = gate * v[d];
    }

    rmsnorm_0centered(gv, m->ple.norm_conv, Q4_CD, Q4_D, gv_norm);
    float *st = m->state.ple_conv_state;
    const uint16_t *cw = m->ple.conv1d;
    for (int c = 0; c < Q4_CD; c++) {
        float r = bf16_to_f32(cw[c * 4 + 0]) * st[0 * Q4_CD + c]
                + bf16_to_f32(cw[c * 4 + 1]) * st[3 * Q4_CD + c]
                + bf16_to_f32(cw[c * 4 + 2]) * st[6 * Q4_CD + c]
                + bf16_to_f32(cw[c * 4 + 3]) * gv_norm[c];
        H[c] += gv[c] + silu_f(r);
    }
    memmove(st, st + Q4_CD, 8 * Q4_CD * sizeof(float));
    memcpy(st + 8 * Q4_CD, gv_norm, Q4_CD * sizeof(float));
    m->p_ple_comp_s += now_s() - tp0;
}

/* Parallel 32-head Gated DeltaNet state update across CPU pool (Single-Pass FP16 L1-hot!) */
typedef struct {
    const layer_weights_t *lw;
    const float *q, *k, *v, *z, *a, *b;
    const q4_state_f16_t *S_in;
    q4_state_f16_t *S_out; /* NULL = read-only shadow pass (commit_p1 extra pass) */
    float *y_norm;
} deltanet_par_ctx_t;

static void deltanet_heads_worker(int tid, int nt, void *vctx) {
    deltanet_par_ctx_t *c = (deltanet_par_ctx_t *)vctx;
    int h0 = (Q4_LA_HV * tid) / nt, h1 = (Q4_LA_HV * (tid + 1)) / nt;
    for (int hv = h0; hv < h1; hv++) {
        int hk = hv >> 1;
        const float *qh = c->q + hk * Q4_LA_DK;
        const float *kh = c->k + hk * Q4_LA_DK;
        const float *vh = c->v + hv * Q4_LA_DV;
        const float *zh = c->z + hv * Q4_LA_DV;
        float beta = sigmoid_f(c->b[hv]);
        float g_log = -expf(bf16_to_f32(c->lw->la_A_log[hv])) * softplus_f(c->a[hv] + bf16_to_f32(c->lw->la_dt_bias[hv]));
        float decay = expf(g_log);

        const q4_state_f16_t *Sin = c->S_in + (size_t)hv * Q4_LA_DV * Q4_LA_DK;
        q4_state_f16_t *Sout = c->S_out ? (c->S_out + (size_t)hv * Q4_LA_DV * Q4_LA_DK) : NULL;
        float yh[Q4_LA_DV];
        float ss = 0.0f;
#if defined(__aarch64__)
        float32x4_t vdec = vdupq_n_f32(decay);
        float row[Q4_LA_DK] __attribute__((aligned(64)));
        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            const q4_state_f16_t *Sr_in = Sin + dv * Q4_LA_DK;
            q4_state_f16_t *Sr_out = Sout ? (Sout + dv * Q4_LA_DK) : NULL;
            float32x4_t vmem0 = vdupq_n_f32(0.0f), vmem1 = vdupq_n_f32(0.0f);
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                float16x8_t h8 = vld1q_f16(Sr_in + dk);
                float32x4_t s0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h8)),  vdec);
                float32x4_t s1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h8)), vdec);
                vst1q_f32(row + dk,     s0);
                vst1q_f32(row + dk + 4, s1);
                vmem0 = vfmaq_f32(vmem0, s0, vld1q_f32(kh + dk));
                vmem1 = vfmaq_f32(vmem1, s1, vld1q_f32(kh + dk + 4));
            }
            float kv_mem = vaddvq_f32(vaddq_f32(vmem0, vmem1));
            float delta = (vh[dv] - kv_mem) * beta;
            float32x4_t vdel = vdupq_n_f32(delta);
            float32x4_t vy0 = vdupq_n_f32(0.0f), vy1 = vdupq_n_f32(0.0f);
            for (int dk = 0; dk < Q4_LA_DK; dk += 8) {
                float32x4_t s0 = vfmaq_f32(vld1q_f32(row + dk),     vdel, vld1q_f32(kh + dk));
                float32x4_t s1 = vfmaq_f32(vld1q_f32(row + dk + 4), vdel, vld1q_f32(kh + dk + 4));
                if (Sr_out) vst1q_f16(Sr_out + dk, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                vy0 = vfmaq_f32(vy0, s0, vld1q_f32(qh + dk));
                vy1 = vfmaq_f32(vy1, s1, vld1q_f32(qh + dk + 4));
            }
            yh[dv] = vaddvq_f32(vaddq_f32(vy0, vy1));
            ss += yh[dv] * yh[dv];
        }
#else
        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            const float *Sr_in = Sin + dv * Q4_LA_DK;
            float *Sr_out = Sout ? (Sout + dv * Q4_LA_DK) : NULL;
            float row[Q4_LA_DK];
            float kv_mem = 0.0f;
            for (int dk = 0; dk < Q4_LA_DK; dk++) { row[dk] = Sr_in[dk] * decay; kv_mem += row[dk] * kh[dk]; }
            float delta = (vh[dv] - kv_mem) * beta, yv = 0.0f;
            for (int dk = 0; dk < Q4_LA_DK; dk++) {
                float sv = row[dk] + delta * kh[dk];
                if (Sr_out) Sr_out[dk] = sv;
                yv += sv * qh[dk];
            }
            yh[dv] = yv;
            ss += yh[dv] * yh[dv];
        }
#endif
        float inv_rms = 1.0f / sqrtf(ss / (float)Q4_LA_DV + Q4_EPS);
        float *yo = c->y_norm + hv * Q4_LA_DV;
#if defined(__aarch64__)
        float32x4_t vinv = vdupq_n_f32(inv_rms);
        for (int dv = 0; dv < Q4_LA_DV; dv += 4) {
            uint16x4_t bw = vld1_u16(c->lw->la_norm + dv);
            float32x4_t wn = vreinterpretq_f32_u32(vshll_n_u16(bw, 16));
            float32x4_t yv = vmulq_f32(vmulq_f32(vld1q_f32(yh + dv), vinv), wn);
            vst1q_f32(yo + dv, vmulq_f32(yv, fast_sigmoidq_f32(vld1q_f32(zh + dv))));
        }
#else
        for (int dv = 0; dv < Q4_LA_DV; dv++) {
            yo[dv] = (yh[dv] * inv_rms * bf16_to_f32(c->lw->la_norm[dv])) * sigmoid_f(zh[dv]);
        }
#endif
    }
}

static void run_linear_attn_ex(q4_model_t *m, int l, const float *x, float *out,
                               const float *conv_in, const q4_state_f16_t *S_in,
                               q4_state_f16_t *S_out, int update_conv) {
    const layer_weights_t *lw = &m->layers[l];
    double t0 = now_s();
#ifdef Q4_HAS_HEXAGON_NPU
    /* Dalga 2A: Fused 1-call CDSP DeltaNet decode when updating m->state in-place (stock decode + Loop Prelude/Coda) */
    if (m->gdn_cdsp_enabled && update_conv &&
        conv_in == m->state.la_conv[l] && S_in == m->state.la_S[l] && S_out == m->state.la_S[l]) {
        if (q4_gdn_run_batch_cdsp(m, l, x, 1, out, 0, NULL, NULL, NULL, 0, NULL, NULL) == 0) {
            m->p_la_state_s += now_s() - t0;
            return;
        }
    }
    /* Coherency guard before any Host CPU read of m->state.la_S[l] / la_conv[l] */
    if (m->self_spec_draft) {
        /* Never mutate host la_S[l] / la_conv[l] if self-draft ever falls back from CDSP to CPU */
        S_out = NULL;
        update_conv = 0;
    } else if (m->gdn_cdsp_enabled && (S_in == m->state.la_S[l] || conv_in == m->state.la_conv[l])) {
        (void)q4_gdn_sync_layer_to_host(m, l);
    }
#endif
    float qkv[Q4_LA_QKV_DIM], z[Q4_LA_Z_DIM], a[Q4_LA_HV], b[Q4_LA_HV];
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && lw->la_qkv.tile32_va && lw->la_z.tile32_va) {
        /* Merged 42+ GB/s Tile32+DMA la_qkv + la_z in 1 DSP call while CPU computes tiny la_a + la_b! */
        const qmat_t *ms2[2] = { &lw->la_qkv, &lw->la_z };
        float *ys2[2]        = { qkv, z };
        npu_submit_q4_tile32_multi(&m->npu, ms2, 2, x, 1);
        xq_cpu_t xq;
#if defined(Q4_HAS_ARM_DOT)
        quantize_x_cpu(x, Q4_D, 64, &xq);
#endif
        gemv_ctx_t ca = { &lw->la_a, x, &xq, a }, cb = { &lw->la_b, x, &xq, b };
        gemv_q8_slice(0, 1, &ca);
        gemv_q8_slice(0, 1, &cb);
        npu_finish_q4_tile32_multi(&m->npu, ms2, 2, ys2, 1);
        if (lw->la_out.tile32_va) {
            npu_preload_vtcm(&m->npu, lw->la_out.tile32_va,
                             (uint32_t)q4_tile32_mat_bytes((uint32_t)lw->la_out.out_dim, (uint32_t)lw->la_out.in_dim));
        }
    } else if (m->npu.enabled && m->npu.dense_npu && lw->la_qkv.w_va) {
        /* Dual-Chip Concurrent Projection: Hexagon v79 computes la_qkv (8MB) while Oryon CPU computes la_z (4MB)+a+b! */
        npu_submit_gemv1_ex(&m->npu, &lw->la_qkv, x, 1);
        xq_cpu_t xq;
#if defined(Q4_HAS_ARM_DOT)
        quantize_x_cpu(x, Q4_D, 64, &xq);
#endif
        gemv_ctx_t cz = { &lw->la_z, x, &xq, z };
        if (lw->la_z.bits == 4) cpu_pool_run(&m->pool, gemv_q4_g64_slice, &cz);
        else cpu_pool_run(&m->pool, gemv_q8_slice, &cz);
        gemv_ctx_t ca = { &lw->la_a, x, &xq, a }, cb = { &lw->la_b, x, &xq, b };
        gemv_q8_slice(0, 1, &ca);
        gemv_q8_slice(0, 1, &cb);
        npu_finish_gemv1(&m->npu, Q4_LA_QKV_DIM, qkv);
    } else
#endif
    {
        const qmat_t *ms[4] = { &lw->la_qkv, &lw->la_z, &lw->la_a, &lw->la_b };
        float *ys[4] = { qkv, z, a, b };
        qmat_gemv_batch(m, x, 4, ms, ys);
    }
    double t1 = now_s();
    m->p_la_proj_s += t1 - t0;

    const float *cs_in = conv_in;
    const uint16_t *cw = lw->la_conv;
    float conv_out[Q4_LA_QKV_DIM];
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
        vst1q_f32(conv_out + c, fast_siluq_f32(vld1q_f32(tmp4)));
    }
#else
    for (int c = 0; c < Q4_LA_QKV_DIM; c++) {
        float r = bf16_to_f32(cw[c * 4 + 0]) * cs_in[0 * Q4_LA_QKV_DIM + c]
                + bf16_to_f32(cw[c * 4 + 1]) * cs_in[1 * Q4_LA_QKV_DIM + c]
                + bf16_to_f32(cw[c * 4 + 2]) * cs_in[2 * Q4_LA_QKV_DIM + c]
                + bf16_to_f32(cw[c * 4 + 3]) * qkv[c];
        conv_out[c] = silu_f(r);
    }
#endif
    if (update_conv) {
        float *cs = m->state.la_conv[l];
        memmove(cs, cs + Q4_LA_QKV_DIM, 2 * Q4_LA_QKV_DIM * sizeof(float));
        memcpy(cs + 2 * Q4_LA_QKV_DIM, qkv, Q4_LA_QKV_DIM * sizeof(float));
    }

    float *q = conv_out, *k = conv_out + 2048, *v = conv_out + 4096;
    const float q_scale = 1.0f / sqrtf((float)Q4_LA_DK);
    for (int hk = 0; hk < Q4_LA_HK; hk++) {
        float *qh = q + hk * Q4_LA_DK, *kh = k + hk * Q4_LA_DK;
        float sq = 0.0f, sk = 0.0f;
        for (int i = 0; i < Q4_LA_DK; i++) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
        float iq = q_scale / sqrtf(sq + Q4_EPS), ik = 1.0f / sqrtf(sk + Q4_EPS);
        for (int i = 0; i < Q4_LA_DK; i++) { qh[i] *= iq; kh[i] *= ik; }
    }

    float y_norm[Q4_LA_Z_DIM];
    deltanet_par_ctx_t dc = { lw, q, k, v, z, a, b, S_in, S_out, y_norm };
    cpu_pool_run(&m->pool, deltanet_heads_worker, &dc);
    double t2 = now_s();
    m->p_la_state_s += t2 - t1;
    if (S_out == m->state.la_S[l] || update_conv) {
        q4_gdn_mark_layer_host_dirty(m, l);
    }

    qmat_gemv1(m, &lw->la_out, y_norm, out);
    m->p_la_proj_s += now_s() - t2;
}

static void run_linear_attn(q4_model_t *m, int l, const float *x, float *out) {
    run_linear_attn_ex(m, l, x, out, m->state.la_conv[l], m->state.la_S[l], m->state.la_S[l], 1);
}

static inline void apply_partial_rope_3d(float *x, int pt, int ph, int pw, const float *inv_freq) {
    /* Qwen4 3D Interleaved MRoPE: mrope_section = [11, 11, 10] -> axis = j % 3! */
    const int p[3] = { pt, ph, pw };
    for (int j = 0; j < Q4_FA_ROTARY / 2; j++) {
        float th = (float)p[j % 3] * inv_freq[j];
        float c = cosf(th), s = sinf(th);
        float a = x[j], b = x[j + 32];
        x[j]      = a * c - b * s;
        x[j + 32] = b * c + a * s;
    }
}

static void apply_partial_rope(float *x, int pos, const float *inv_freq) {
    for (int j = 0; j < Q4_FA_ROTARY / 2; j++) {
        float th = (float)pos * inv_freq[j];
        float c = cosf(th), s = sinf(th);
        float a = x[j], b = x[j + 32];
        x[j] = a * c - b * s;
        x[j + 32] = b * c + a * s;
    }
}

static inline void quantize_vec64_i8(const float *x, int8_t *q_out, float *sc_out, float *sum_out) {
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < 64; d += 8) {
        float32x4_t a0 = vld1q_f32(x + d), a1 = vld1q_f32(x + d + 4);
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(a0));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(a1));
        vsum0 = vaddq_f32(vsum0, a0);
        vsum1 = vaddq_f32(vsum1, a1);
    }
    float max_a = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    if (sum_out) *sum_out = vaddvq_f32(vaddq_f32(vsum0, vsum1));
#else
    float max_a = 0.0f, sum_v = 0.0f;
    for (int d = 0; d < 64; d++) {
        sum_v += x[d];
        float a = fabsf(x[d]);
        if (a > max_a) max_a = a;
    }
    if (sum_out) *sum_out = sum_v;
#endif
    float sc  = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
    float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
    *sc_out = sc;
#if defined(__aarch64__)
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int d = 0; d < 64; d += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  0), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d + 12), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(q_out + d, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
#else
    for (int d = 0; d < 64; d++) {
        int v = (int)lrintf(x[d] * inv);
        if (v < -127) v = -127; else if (v > 127) v = 127;
        q_out[d] = (int8_t)v;
    }
#endif
}

static inline void quantize_vec128_i8(const float *x, int8_t *q_out, float *sc_out) {
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
    for (int d = 0; d < Q4_QSA_HD; d += 8) {
        vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(x + d)));
        vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(x + d + 4)));
    }
    float max_a = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#else
    float max_a = 0.0f;
    for (int d = 0; d < Q4_QSA_HD; d++) { float a = fabsf(x[d]); if (a > max_a) max_a = a; }
#endif
    float sc  = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
    float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
    *sc_out = sc;
#if defined(__aarch64__)
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int d = 0; d < Q4_QSA_HD; d += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  0), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d + 12), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(q_out + d, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
#else
    for (int d = 0; d < Q4_QSA_HD; d++) {
        int v = (int)lrintf(x[d] * inv);
        if (v < -127) v = -127; else if (v > 127) v = 127;
        q_out[d] = (int8_t)v;
    }
#endif
}

/* F2b-2 Half-split affine g64 4-bit quantizer: low nibbles = elems 0..31, high nibbles = elems 32..63 (0-shuffle NEON!) */
static inline void kv_quant_group64_u4(const float *x, uint8_t *dst32,
                                       q4_state_f16_t *sc_out, q4_state_f16_t *b_out) {
#if defined(__aarch64__)
    float32x4_t vmin0 = vld1q_f32(x), vmin1 = vld1q_f32(x + 4);
    float32x4_t vmax0 = vmin0,        vmax1 = vmin1;
    for (int d = 8; d < 64; d += 8) {
        float32x4_t a0 = vld1q_f32(x + d), a1 = vld1q_f32(x + d + 4);
        vmin0 = vminq_f32(vmin0, a0); vmin1 = vminq_f32(vmin1, a1);
        vmax0 = vmaxq_f32(vmax0, a0); vmax1 = vmaxq_f32(vmax1, a1);
    }
    float mn = vminvq_f32(vminq_f32(vmin0, vmin1));
    float mx = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
#else
    float mn = x[0], mx = x[0];
    for (int d = 1; d < 64; d++) {
        if (x[d] < mn) mn = x[d];
        if (x[d] > mx) mx = x[d];
    }
#endif
    float range = mx - mn;
    q4_state_f16_t sc16 = (q4_state_f16_t)((range > 1e-12f) ? (range / 15.0f) : 0.0f);
    q4_state_f16_t b16  = (q4_state_f16_t)mn;
    *sc_out = sc16;
    *b_out  = b16;
    float sc_f = (float)sc16;
    float b_f  = (float)b16;
    float inv  = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;

#if defined(__aarch64__)
    float32x4_t vb   = vdupq_n_f32(b_f);
    float32x4_t vinv = vdupq_n_f32(inv);
    float32x4_t v0   = vdupq_n_f32(0.0f);
    float32x4_t v15  = vdupq_n_f32(15.0f);
    for (int blk = 0; blk < 2; blk++) {
        const float *xl = x + blk * 16;
        const float *xh = x + 32 + blk * 16;
        uint32x4_t l0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xl +  0), vb), vinv), v0), v15));
        uint32x4_t l1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xl +  4), vb), vinv), v0), v15));
        uint32x4_t l2 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xl +  8), vb), vinv), v0), v15));
        uint32x4_t l3 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xl + 12), vb), vinv), v0), v15));
        uint8x16_t lo = vcombine_u8(vqmovn_u16(vcombine_u16(vqmovn_u32(l0), vqmovn_u32(l1))),
                                    vqmovn_u16(vcombine_u16(vqmovn_u32(l2), vqmovn_u32(l3))));

        uint32x4_t h0 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xh +  0), vb), vinv), v0), v15));
        uint32x4_t h1 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xh +  4), vb), vinv), v0), v15));
        uint32x4_t h2 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xh +  8), vb), vinv), v0), v15));
        uint32x4_t h3 = vcvtnq_u32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vsubq_f32(vld1q_f32(xh + 12), vb), vinv), v0), v15));
        uint8x16_t hi = vcombine_u8(vqmovn_u16(vcombine_u16(vqmovn_u32(h0), vqmovn_u32(h1))),
                                    vqmovn_u16(vcombine_u16(vqmovn_u32(h2), vqmovn_u32(h3))));
        vst1q_u8(dst32 + blk * 16, vorrq_u8(lo, vshlq_n_u8(hi, 4)));
    }
#else
    for (int i = 0; i < 32; i++) {
        int qlo = (int)lrintf((x[i]      - b_f) * inv);
        int qhi = (int)lrintf((x[i + 32] - b_f) * inv);
        if (qlo < 0) qlo = 0; else if (qlo > 15) qlo = 15;
        if (qhi < 0) qhi = 0; else if (qhi > 15) qhi = 15;
        dst32[i] = (uint8_t)(qlo | (qhi << 4));
    }
#endif
}

static inline void kv_store_k_asym_g64(kv_page_t *pg, int kv, int off, const float *k256) {
    float sc0;
    quantize_vec64_i8(k256, pg->k_rot[kv][off], &sc0, NULL);
    pg->k_rot_s[kv][off] = (q4_state_f16_t)sc0;
    for (int g = 0; g < Q4_KV_NOPE_GROUPS; g++) {
        kv_quant_group64_u4(k256 + Q4_FA_ROTARY + g * 64, pg->k_nope[kv][off] + g * 32,
                            &pg->k_nope_s[kv][off][g], &pg->k_nope_b[kv][off][g]);
    }
}

static inline void kv_store_v_asym_g64(kv_page_t *pg, int kv, int off, const float *v256) {
    for (int g = 0; g < Q4_KV_V_GROUPS; g++) {
        kv_quant_group64_u4(v256 + g * 64, pg->v_q4[kv][off] + g * 32,
                            &pg->v_s[kv][off][g], &pg->v_b[kv][off][g]);
    }
}

typedef struct {
    int8_t q[Q4_FA_HD] __attribute__((aligned(64))); /* 4 x 64 INT8 in natural order */
    float  sc[4];   /* per-g64 scale pre-multiplied by attn_scale */
    float  sum[4];  /* per-g64 float sum pre-multiplied by attn_scale */
} fa_qg64_t;

static inline void fa_quant_q_g64(const float *q256, float attn_scale, fa_qg64_t *out) {
    for (int g = 0; g < 4; g++) {
        float sc = 1.0f, sx = 0.0f;
        quantize_vec64_i8(q256 + g * 64, out->q + g * 64, &sc, &sx);
        out->sc[g]  = sc * attn_scale;
        out->sum[g] = sx * attn_scale;
    }
}

static inline float fa_g64_dot_k_single(const fa_qg64_t *qq, const kv_page_t *pg, int kv, int t) {
    const int8_t  *kr = pg->k_rot[kv][t];
    const uint8_t *kn = pg->k_nope[kv][t];
    float ks0 = (float)pg->k_rot_s[kv][t];
#if defined(__ARM_FEATURE_DOTPROD)
    uint8x16_t m0f = vdupq_n_u8(0x0f);
    int32x4_t vd0 = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qq->q +  0), vld1q_s8(kr +  0));
    vd0 = vdotq_s32(vd0, vld1q_s8(qq->q + 16), vld1q_s8(kr + 16));
    vd0 = vdotq_s32(vd0, vld1q_s8(qq->q + 32), vld1q_s8(kr + 32));
    vd0 = vdotq_s32(vd0, vld1q_s8(qq->q + 48), vld1q_s8(kr + 48));
    float score = (float)vaddvq_s32(vd0) * (qq->sc[0] * ks0);

    for (int g = 0; g < Q4_KV_NOPE_GROUPS; g++) {
        uint8x16_t b0 = vld1q_u8(kn + g * 32 +  0), b1 = vld1q_u8(kn + g * 32 + 16);
        const int8_t *qg = qq->q + (g + 1) * 64;
        int32x4_t vd = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qg +  0), vreinterpretq_s8_u8(vandq_u8(b0, m0f)));
        vd = vdotq_s32(vd, vld1q_s8(qg + 16), vreinterpretq_s8_u8(vandq_u8(b1, m0f)));
        vd = vdotq_s32(vd, vld1q_s8(qg + 32), vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)));
        vd = vdotq_s32(vd, vld1q_s8(qg + 48), vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)));
        score += (float)vaddvq_s32(vd) * (qq->sc[g + 1] * (float)pg->k_nope_s[kv][t][g])
               + qq->sum[g + 1] * (float)pg->k_nope_b[kv][t][g];
    }
    return score;
#else
    int32_t d0 = 0;
    for (int d = 0; d < 64; d++) d0 += (int32_t)qq->q[d] * (int32_t)kr[d];
    float score = (float)d0 * (qq->sc[0] * ks0);
    for (int g = 0; g < Q4_KV_NOPE_GROUPS; g++) {
        const uint8_t *kp = kn + g * 32;
        const int8_t  *qg = qq->q + (g + 1) * 64;
        int32_t dg = 0;
        for (int i = 0; i < 32; i++) {
            uint8_t bv = kp[i];
            dg += (int32_t)qg[i]      * (int32_t)(bv & 0x0f);
            dg += (int32_t)qg[i + 32] * (int32_t)(bv >> 4);
        }
        score += (float)dg * (qq->sc[g + 1] * (float)pg->k_nope_s[kv][t][g])
               + qq->sum[g + 1] * (float)pg->k_nope_b[kv][t][g];
    }
    return score;
#endif
}

static inline void kv_dequant_v_asym_g64(const kv_page_t *pg, int kv, int t, float *vf) {
    const uint8_t *vp = pg->v_q4[kv][t];
#if defined(__aarch64__)
    uint8x16_t m0f = vdupq_n_u8(0x0f);
    for (int g = 0; g < Q4_KV_V_GROUPS; g++) {
        uint8x16_t b0 = vld1q_u8(vp + g * 32 +  0);
        uint8x16_t b1 = vld1q_u8(vp + g * 32 + 16);
        float32x4_t vs = vdupq_n_f32((float)pg->v_s[kv][t][g]);
        float32x4_t vb = vdupq_n_f32((float)pg->v_b[kv][t][g]);
        float *dst = vf + g * 64;

        uint8x16_t u0 = vandq_u8(b0, m0f);
        uint16x8_t l0 = vmovl_u8(vget_low_u8(u0)), h0 = vmovl_u8(vget_high_u8(u0));
        vst1q_f32(dst +  0, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l0))),  vs));
        vst1q_f32(dst +  4, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l0))), vs));
        vst1q_f32(dst +  8, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h0))),  vs));
        vst1q_f32(dst + 12, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h0))), vs));

        uint8x16_t u1 = vandq_u8(b1, m0f);
        uint16x8_t l1 = vmovl_u8(vget_low_u8(u1)), h1 = vmovl_u8(vget_high_u8(u1));
        vst1q_f32(dst + 16, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l1))),  vs));
        vst1q_f32(dst + 20, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l1))), vs));
        vst1q_f32(dst + 24, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h1))),  vs));
        vst1q_f32(dst + 28, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h1))), vs));

        uint8x16_t u2 = vshrq_n_u8(b0, 4);
        uint16x8_t l2 = vmovl_u8(vget_low_u8(u2)), h2 = vmovl_u8(vget_high_u8(u2));
        vst1q_f32(dst + 32, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l2))),  vs));
        vst1q_f32(dst + 36, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l2))), vs));
        vst1q_f32(dst + 40, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h2))),  vs));
        vst1q_f32(dst + 44, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h2))), vs));

        uint8x16_t u3 = vshrq_n_u8(b1, 4);
        uint16x8_t l3 = vmovl_u8(vget_low_u8(u3)), h3 = vmovl_u8(vget_high_u8(u3));
        vst1q_f32(dst + 48, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(l3))),  vs));
        vst1q_f32(dst + 52, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(l3))), vs));
        vst1q_f32(dst + 56, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_low_u16(h3))),  vs));
        vst1q_f32(dst + 60, vfmaq_f32(vb, vcvtq_f32_u32(vmovl_u16(vget_high_u16(h3))), vs));
    }
#else
    for (int g = 0; g < Q4_KV_V_GROUPS; g++) {
        float vs = (float)pg->v_s[kv][t][g], vb = (float)pg->v_b[kv][t][g];
        const uint8_t *vg = vp + g * 32;
        float *dst = vf + g * 64;
        for (int i = 0; i < 32; i++) {
            uint8_t bv = vg[i];
            dst[i]      = (float)(bv & 0x0f) * vs + vb;
            dst[i + 32] = (float)(bv >> 4)   * vs + vb;
        }
    }
#endif
}

static inline void quantize_vec256_i8(const float *x, int8_t *q_out, float *sc_out) {
    float max_a = 0.0f;
    for (int d = 0; d < Q4_FA_HD; d++) {
        float a = fabsf(x[d]);
        if (a > max_a) max_a = a;
    }
    float sc = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
    float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
    *sc_out = sc;
#if defined(__aarch64__)
    float32x4_t vinv = vdupq_n_f32(inv);
    for (int d = 0; d < Q4_FA_HD; d += 16) {
        int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  0), vinv));
        int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  4), vinv));
        int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d +  8), vinv));
        int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + d + 12), vinv));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
        vst1q_s8(q_out + d, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
#else
    for (int d = 0; d < Q4_FA_HD; d++) {
        int v = (int)lrintf(x[d] * inv);
        if (v < -127) v = -127; else if (v > 127) v = 127;
        q_out[d] = (int8_t)v;
    }
#endif
}

static inline int32_t dot_i8_128(const int8_t *a, const int8_t *b) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t vd0 = vdupq_n_s32(0), vd1 = vdupq_n_s32(0);
    int32x4_t vd2 = vdupq_n_s32(0), vd3 = vdupq_n_s32(0);
    for (int d = 0; d < Q4_QSA_HD; d += 64) {
        vd0 = vdotq_s32(vd0, vld1q_s8(a + d +  0), vld1q_s8(b + d +  0));
        vd1 = vdotq_s32(vd1, vld1q_s8(a + d + 16), vld1q_s8(b + d + 16));
        vd2 = vdotq_s32(vd2, vld1q_s8(a + d + 32), vld1q_s8(b + d + 32));
        vd3 = vdotq_s32(vd3, vld1q_s8(a + d + 48), vld1q_s8(b + d + 48));
    }
    return vaddvq_s32(vaddq_s32(vaddq_s32(vd0, vd1), vaddq_s32(vd2, vd3)));
#else
    int32_t dot = 0;
    for (int d = 0; d < Q4_QSA_HD; d++) dot += (int32_t)a[d] * (int32_t)b[d];
    return dot;
#endif
}

static inline int32_t dot_i8_256(const int8_t *a, const int8_t *b) {
#if defined(__ARM_FEATURE_DOTPROD)
    int32x4_t vd0 = vdupq_n_s32(0), vd1 = vdupq_n_s32(0);
    int32x4_t vd2 = vdupq_n_s32(0), vd3 = vdupq_n_s32(0);
    for (int d = 0; d < Q4_FA_HD; d += 64) {
        vd0 = vdotq_s32(vd0, vld1q_s8(a + d +  0), vld1q_s8(b + d +  0));
        vd1 = vdotq_s32(vd1, vld1q_s8(a + d + 16), vld1q_s8(b + d + 16));
        vd2 = vdotq_s32(vd2, vld1q_s8(a + d + 32), vld1q_s8(b + d + 32));
        vd3 = vdotq_s32(vd3, vld1q_s8(a + d + 48), vld1q_s8(b + d + 48));
    }
    return vaddvq_s32(vaddq_s32(vaddq_s32(vd0, vd1), vaddq_s32(vd2, vd3)));
#else
    int32_t dot = 0;
    for (int d = 0; d < Q4_FA_HD; d++) dot += (int32_t)a[d] * (int32_t)b[d];
    return dot;
#endif
}

/* ---------------- Native Qwen4 QSA Sparse Block Indexer ---------------- */
static inline void qsa_push_key_3d(q4_state_t *st, const layer_weights_t *lw, int fi, int pos,
                                   int pt, int ph, int pw, const float *raw_k) {
    int sub = pos & (Q4_QSA_BLOCK - 1);
    if (sub == 0) {
        st->qsa_blk_pos3d[fi][0] = pt;
        st->qsa_blk_pos3d[fi][1] = ph;
        st->qsa_blk_pos3d[fi][2] = pw;
    }
    memcpy(st->qsa_pending_k[fi][sub], raw_k, Q4_QSA_HD * sizeof(float));
    if (sub == Q4_QSA_BLOCK - 1) {
        float mean_k[Q4_QSA_HD], bk[Q4_QSA_HD];
        const float *k0 = st->qsa_pending_k[fi][0];
        const float *k1 = st->qsa_pending_k[fi][1];
        const float *k2 = st->qsa_pending_k[fi][2];
        const float *k3 = st->qsa_pending_k[fi][3];
        for (int d = 0; d < Q4_QSA_HD; d++) mean_k[d] = 0.25f * (k0[d] + k1[d] + k2[d] + k3[d]);
        rmsnorm_0centered(mean_k, lw->qsa_k_norm, Q4_QSA_HD, Q4_QSA_HD, bk);
        apply_partial_rope_3d(bk, st->qsa_blk_pos3d[fi][0], st->qsa_blk_pos3d[fi][1],
                              st->qsa_blk_pos3d[fi][2], st->rope_inv_freq);
        int blk = pos >> 2;
        q4_qsa_ensure_cap(st, blk + 1);
        quantize_vec128_i8(bk, st->qsa_bk_q[fi] + (size_t)blk * Q4_QSA_HD, &st->qsa_bk_s[fi][blk]);
    }
}

static inline void qsa_push_key(q4_state_t *st, const layer_weights_t *lw, int fi, int pos, const float *raw_k) {
    int rp = pos + st->rope_delta;
    qsa_push_key_3d(st, lw, fi, pos, rp, rp, rp, raw_k);
}

static inline void qsa_prepare_query_3d(const float *q_raw, const uint16_t *q_norm,
                                        int pt, int ph, int pw,
                                        const float *inv_freq, float *q_idx_out) {
    for (int h = 0; h < Q4_QSA_HQ; h++) {
        float *qh = q_idx_out + h * Q4_QSA_HD;
        rmsnorm_0centered(q_raw + h * Q4_QSA_HD, q_norm, Q4_QSA_HD, Q4_QSA_HD, qh);
        apply_partial_rope_3d(qh, pt, ph, pw, inv_freq);
    }
}

static inline void qsa_prepare_query(const float *q_raw, const uint16_t *q_norm, int pos,
                                     const float *inv_freq, float *q_idx_out) {
    qsa_prepare_query_3d(q_raw, q_norm, pos, pos, pos, inv_freq, q_idx_out);
}

typedef struct {
    const q4_state_t *st;
    int fi;
    int n_blocks;
    int8_t qq[Q4_QSA_HQ][Q4_QSA_HD] __attribute__((aligned(64)));
    float  qsc[Q4_QSA_HQ];
    float *scores;
} qsa_score_ctx_t;

static void qsa_score_worker(int tid, int nt, void *vctx) {
    const qsa_score_ctx_t *c = (const qsa_score_ctx_t *)vctx;
    int b0 = (c->n_blocks * tid) / nt;
    int b1 = (c->n_blocks * (tid + 1)) / nt;
    const int8_t *bk_base = c->st->qsa_bk_q[c->fi];
    const float  *bs_base = c->st->qsa_bk_s[c->fi];
    const int8_t *q0 = c->qq[0], *q1 = c->qq[1], *q2 = c->qq[2], *q3 = c->qq[3];
    const float s0 = c->qsc[0], s1 = c->qsc[1], s2 = c->qsc[2], s3 = c->qsc[3];

    for (int b = b0; b < b1; b++) {
        const int8_t *bk = bk_base + (size_t)b * Q4_QSA_HD;
        float bs = bs_base[b];
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0), a2 = vdupq_n_s32(0), a3 = vdupq_n_s32(0);
        for (int d = 0; d < Q4_QSA_HD; d += 32) {
            int8x16_t k0 = vld1q_s8(bk + d), k1 = vld1q_s8(bk + d + 16);
            a0 = vdotq_s32(vdotq_s32(a0, vld1q_s8(q0 + d), k0), vld1q_s8(q0 + d + 16), k1);
            a1 = vdotq_s32(vdotq_s32(a1, vld1q_s8(q1 + d), k0), vld1q_s8(q1 + d + 16), k1);
            a2 = vdotq_s32(vdotq_s32(a2, vld1q_s8(q2 + d), k0), vld1q_s8(q2 + d + 16), k1);
            a3 = vdotq_s32(vdotq_s32(a3, vld1q_s8(q3 + d), k0), vld1q_s8(q3 + d + 16), k1);
        }
        float r0 = (float)vaddvq_s32(a0) * (s0 * bs);
        float r1 = (float)vaddvq_s32(a1) * (s1 * bs);
        float r2 = (float)vaddvq_s32(a2) * (s2 * bs);
        float r3 = (float)vaddvq_s32(a3) * (s3 * bs);
#else
        float r0 = (float)dot_i8_128(q0, bk) * (s0 * bs);
        float r1 = (float)dot_i8_128(q1, bk) * (s1 * bs);
        float r2 = (float)dot_i8_128(q2, bk) * (s2 * bs);
        float r3 = (float)dot_i8_128(q3, bk) * (s3 * bs);
#endif
        c->scores[b] = (r0 > 0.0f ? r0 : 0.0f) + (r1 > 0.0f ? r1 : 0.0f)
                     + (r2 > 0.0f ? r2 : 0.0f) + (r3 > 0.0f ? r3 : 0.0f);
    }
}

typedef struct {
    float score;
    int32_t id;
} qsa_heap_ent_t;

static inline void qsa_heap_sift_down(qsa_heap_ent_t *h, int n, int i) {
    qsa_heap_ent_t v = h[i];
    for (;;) {
        int l = (i << 1) + 1;
        if (l >= n) break;
        int s = l;
        if (l + 1 < n && h[l + 1].score < h[l].score) s = l + 1;
        if (v.score <= h[s].score) break;
        h[i] = h[s];
        i = s;
    }
    h[i] = v;
}

static inline void qsa_pick_topk_from_scores(const float *scores, int n_complete, int32_t *out_blocks) {
    /* Mandatory attention sink (Block 0 = toks 0..3) + 64-tok local window (last 16 blocks),
     * plus deterministic O(N log K) min-heap top-K over remaining middle blocks! */
    const int pin_sink  = 1;
    const int pin_local = 16;
    const int mid_start = pin_sink;
    const int mid_end   = n_complete - pin_local;
    const int k_mid     = Q4_QSA_TOPK - pin_sink - pin_local;

    qsa_heap_ent_t heap[Q4_QSA_TOPK];
    for (int i = 0; i < k_mid; i++) {
        int b = mid_start + i;
        heap[i].score = scores[b];
        heap[i].id = b;
    }
    for (int i = (k_mid >> 1) - 1; i >= 0; i--) qsa_heap_sift_down(heap, k_mid, i);
    for (int b = mid_start + k_mid; b < mid_end; b++) {
        if (scores[b] > heap[0].score) {
            heap[0].score = scores[b];
            heap[0].id = b;
            qsa_heap_sift_down(heap, k_mid, 0);
        }
    }

    out_blocks[0] = 0;
    for (int i = 0; i < k_mid; i++) out_blocks[pin_sink + i] = heap[i].id;
    int32_t *mid_out = out_blocks + pin_sink;
    for (int gap = k_mid >> 1; gap > 0; gap >>= 1) {
        for (int i = gap; i < k_mid; i++) {
            int32_t tmp = mid_out[i];
            int j = i;
            while (j >= gap && mid_out[j - gap] > tmp) {
                mid_out[j] = mid_out[j - gap];
                j -= gap;
            }
            mid_out[j] = tmp;
        }
    }
    for (int i = 0; i < pin_local; i++) out_blocks[pin_sink + k_mid + i] = mid_end + i;
}

static void qsa_select_topk_blocks(const q4_state_t *st, int fi, const float *q_idx,
                                   int n_complete, int32_t *out_blocks, cpu_pool_t *pool) {
    float scores_stack[2048];
    float *scores = (n_complete <= 2048) ? scores_stack : (float *)malloc((size_t)n_complete * sizeof(float));
    qsa_score_ctx_t sc;
    sc.st = st; sc.fi = fi; sc.n_blocks = n_complete; sc.scores = scores;
    for (int h = 0; h < Q4_QSA_HQ; h++) quantize_vec128_i8(q_idx + h * Q4_QSA_HD, sc.qq[h], &sc.qsc[h]);
    if (pool && n_complete >= 1024) cpu_pool_run(pool, qsa_score_worker, &sc);
    else qsa_score_worker(0, 1, &sc);
    qsa_pick_topk_from_scores(scores, n_complete, out_blocks);
    if (scores != scores_stack) free(scores);
}

/* GQA 8:1 Grouped FlashDecoding Worker (Asymmetric g64 KV: K_rot64 INT8 + K_nope192/V256 INT4 g64):
 * unpacks K ONCE for all 8 Q heads in registers, skips V completely below threshold, saturates all 8 cores! */
#define FA_MAX_SPLITS 4
typedef struct {
    q4_state_t *st;
    int fi;
    int seq_len;
    int n_splits;
    int use_sparse;
    int n_sel_blocks;
    const int32_t *sel_blocks;
    int tail_start;
    fa_qg64_t qq[Q4_FA_HQ];
    float  prune_thr[Q4_FA_HQ]; /* max(score(first), score(last)) - 18.0f: exact V-skip across all splits! */
    /* Per-split partial results [kv][split][qh 0..7] */
    float  p_m[Q4_FA_HKV][FA_MAX_SPLITS][8];
    float  p_l[Q4_FA_HKV][FA_MAX_SPLITS][8];
    float  p_acc[Q4_FA_HKV][FA_MAX_SPLITS][8][Q4_FA_HD] __attribute__((aligned(64)));
} fa_flash_ctx_t;

static inline void fa_g64_accum_tok_ptrs(int g_size, const fa_qg64_t *qqg,
                                         const kv_page_t *page, int kv, int t,
                                         float *m_max, float *l_sum, float *thr, float **acc, float *vf) {
    float p_w[8];
    int any_active = 0;

    const int8_t  *kr = page->k_rot[kv][t];
    const uint8_t *kn = page->k_nope[kv][t];
    const float ks0 = (float)page->k_rot_s[kv][t];
    const float kns0 = (float)page->k_nope_s[kv][t][0], knb0 = (float)page->k_nope_b[kv][t][0];
    const float kns1 = (float)page->k_nope_s[kv][t][1], knb1 = (float)page->k_nope_b[kv][t][1];
    const float kns2 = (float)page->k_nope_s[kv][t][2], knb2 = (float)page->k_nope_b[kv][t][2];

#if defined(__ARM_FEATURE_DOTPROD)
    /* Load & unpack K[t] ONCE into 16 NEON registers and reuse across all g_size (up to 8) Q heads! */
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

    for (int qh = 0; qh < g_size; qh++) {
        const fa_qg64_t *qq = &qqg[qh];
#if defined(__ARM_FEATURE_DOTPROD)
        const int8_t *q = qq->q;
        int32x4_t vd0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q +   0), kr0), vld1q_s8(q +  16), kr1);
        vd0 = vdotq_s32(vdotq_s32(vd0, vld1q_s8(q +  32), kr2), vld1q_s8(q +  48), kr3);
        int32x4_t vd1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q +  64), n00), vld1q_s8(q +  80), n01);
        vd1 = vdotq_s32(vdotq_s32(vd1, vld1q_s8(q +  96), n02), vld1q_s8(q + 112), n03);
        int32x4_t vd2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q + 128), n10), vld1q_s8(q + 144), n11);
        vd2 = vdotq_s32(vdotq_s32(vd2, vld1q_s8(q + 160), n12), vld1q_s8(q + 176), n13);
        int32x4_t vd3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vld1q_s8(q + 192), n20), vld1q_s8(q + 208), n21);
        vd3 = vdotq_s32(vdotq_s32(vd3, vld1q_s8(q + 224), n22), vld1q_s8(q + 240), n23);
        float score = (float)vaddvq_s32(vd0) * (qq->sc[0] * ks0)
                    + (float)vaddvq_s32(vd1) * (qq->sc[1] * kns0) + qq->sum[1] * knb0
                    + (float)vaddvq_s32(vd2) * (qq->sc[2] * kns1) + qq->sum[2] * knb1
                    + (float)vaddvq_s32(vd3) * (qq->sc[3] * kns2) + qq->sum[3] * knb2;
#else
        (void)kr; (void)kn; (void)ks0; (void)kns0; (void)knb0; (void)kns1; (void)knb1; (void)kns2; (void)knb2;
        float score = fa_g64_dot_k_single(qq, page, kv, t);
#endif
        if (score < thr[qh]) {
            p_w[qh] = 0.0f;
            continue;
        }
        if (score > m_max[qh]) {
            float rescale = (m_max[qh] > -1e20f) ? expf(m_max[qh] - score) : 0.0f;
            l_sum[qh] = l_sum[qh] * rescale + 1.0f;
            m_max[qh] = score;
            if (score - 18.0f > thr[qh]) thr[qh] = score - 18.0f;
            p_w[qh] = 1.0f;
            any_active = 1;
            if (rescale != 0.0f) {
                float *a = acc[qh];
#if defined(__aarch64__)
                float32x4_t vr = vdupq_n_f32(rescale);
                for (int d = 0; d < Q4_FA_HD; d += 8) {
                    vst1q_f32(a + d,     vmulq_f32(vld1q_f32(a + d),     vr));
                    vst1q_f32(a + d + 4, vmulq_f32(vld1q_f32(a + d + 4), vr));
                }
#else
                for (int d = 0; d < Q4_FA_HD; d++) a[d] *= rescale;
#endif
            } else {
                memset(acc[qh], 0, Q4_FA_HD * sizeof(float));
            }
        } else {
            float p = expf(score - m_max[qh]);
            l_sum[qh] += p;
            p_w[qh] = p;
            any_active = 1;
        }
    }

    if (!any_active) return;

    kv_dequant_v_asym_g64(page, kv, t, vf);
#if defined(__aarch64__)
    for (int qh = 0; qh < g_size; qh++) {
        if (p_w[qh] == 0.0f) continue;
        float *a = acc[qh];
        float32x4_t vp4 = vdupq_n_f32(p_w[qh]);
        for (int d = 0; d < Q4_FA_HD; d += 8) {
            vst1q_f32(a + d,     vfmaq_f32(vld1q_f32(a + d),     vld1q_f32(vf + d),     vp4));
            vst1q_f32(a + d + 4, vfmaq_f32(vld1q_f32(a + d + 4), vld1q_f32(vf + d + 4), vp4));
        }
    }
#else
    for (int qh = 0; qh < g_size; qh++) {
        if (p_w[qh] == 0.0f) continue;
        float *a = acc[qh], pw = p_w[qh];
        for (int d = 0; d < Q4_FA_HD; d++) a[d] += pw * vf[d];
    }
#endif
}

static void fa_flash_worker(int tid, int nt, void *vctx) {
    fa_flash_ctx_t *c = (fa_flash_ctx_t *)vctx;
    const int n_splits = c->n_splits;
    const int total_jobs = Q4_FA_HKV * n_splits;

    for (int job = tid; job < total_jobs; job += nt) {
        int kv = job / n_splits;
        int sp = job % n_splits;

        float m_max[8], l_sum[8], thr[8];
        float *acc[8];
        for (int qh = 0; qh < 8; qh++) {
            m_max[qh] = -1e30f;
            l_sum[qh] = 0.0f;
            thr[qh]   = c->prune_thr[kv * 8 + qh];
            acc[qh]   = c->p_acc[kv][sp][qh];
            memset(acc[qh], 0, Q4_FA_HD * sizeof(float));
        }

        const fa_qg64_t *qqg = &c->qq[kv * 8];
        float vf[Q4_FA_HD] __attribute__((aligned(64)));
        kv_page_t *pg_scr = (c->st->kvswap_n_evicted > 0) ? (kv_page_t *)malloc(sizeof(kv_page_t)) : NULL;

        if (!c->use_sparse) {
            int t_start = (c->seq_len * sp) / n_splits;
            int t_end   = (c->seq_len * (sp + 1)) / n_splits;
            int pos = t_start;
            while (pos < t_end) {
                int pg = pos / Q4_KV_PAGE_TOKENS;
                int off0 = pos % Q4_KV_PAGE_TOKENS;
                int lim = Q4_KV_PAGE_TOKENS;
                if (pg * Q4_KV_PAGE_TOKENS + lim > t_end) lim = t_end - pg * Q4_KV_PAGE_TOKENS;
                const kv_page_t *page = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                for (int t = off0; t < lim; t++) {
                    fa_g64_accum_tok_ptrs(8, qqg, page, kv, t, m_max, l_sum, thr, acc, vf);
                }
                pos = pg * Q4_KV_PAGE_TOKENS + lim;
            }
        } else {
            int b_start = (c->n_sel_blocks * sp) / n_splits;
            int b_end   = (c->n_sel_blocks * (sp + 1)) / n_splits;
            int cached_pg = -1;
            const kv_page_t *page = NULL;
            for (int bi = b_start; bi < b_end; bi++) {
                int tok0 = c->sel_blocks[bi] * Q4_QSA_BLOCK;
                int pg   = tok0 / Q4_KV_PAGE_TOKENS;
                int off0 = tok0 % Q4_KV_PAGE_TOKENS;
                if (pg != cached_pg) {
                    page = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                    cached_pg = pg;
                }
                for (int t = off0; t < off0 + Q4_QSA_BLOCK; t++) {
                    fa_g64_accum_tok_ptrs(8, qqg, page, kv, t, m_max, l_sum, thr, acc, vf);
                }
            }
            if (sp == n_splits - 1 && c->tail_start < c->seq_len) {
                int pg   = c->tail_start / Q4_KV_PAGE_TOKENS;
                int off0 = c->tail_start % Q4_KV_PAGE_TOKENS;
                int lim  = off0 + (c->seq_len - c->tail_start);
                const kv_page_t *tpage = q4_kv_get_page(c->st, c->fi, pg, pg_scr);
                for (int t = off0; t < lim; t++) {
                    fa_g64_accum_tok_ptrs(8, qqg, tpage, kv, t, m_max, l_sum, thr, acc, vf);
                }
            }
        }
        free(pg_scr);
        for (int qh = 0; qh < 8; qh++) {
            c->p_m[kv][sp][qh] = m_max[qh];
            c->p_l[kv][sp][qh] = l_sum[qh];
        }
    }
}

#ifdef Q4_HAS_HEXAGON_NPU
typedef struct {
    const qmat_t *m0, *m1, *m2;
    const float *x;
    const xq_cpu_t *xq;
    float *y0, *y1, *y2;
} gemv_triple_ctx_t;

static void gemv_fa_kvqsa_slice(int tid, int nt, void *vctx) {
    const gemv_triple_ctx_t *p = (const gemv_triple_ctx_t *)vctx;
    gemv_ctx_t c0 = { p->m0, p->x, p->xq, p->y0 };
    gemv_ctx_t c1 = { p->m1, p->x, p->xq, p->y1 };
    if (p->m0->bits == 4) gemv_q4_g64_slice(tid, nt, &c0); else gemv_q8_slice(tid, nt, &c0);
    if (p->m1->bits == 4) gemv_q4_g64_slice(tid, nt, &c1); else gemv_q8_slice(tid, nt, &c1);
    if (p->m2 && p->m2->w) {
        gemv_ctx_t c2 = { p->m2, p->x, p->xq, p->y2 };
        if (p->m2->bits == 4) gemv_q4_g64_slice(tid, nt, &c2); else gemv_q8_slice(tid, nt, &c2);
    }
}
#endif

static void q4_mflash_cpu_pool_run(void *ud, void (*fn)(int, int, void *), void *ctx) {
    cpu_pool_run((cpu_pool_t *)ud, fn, ctx);
}

static void run_full_attn(q4_model_t *m, int l, const float *x, float *out) {
    const layer_weights_t *lw = &m->layers[l];
    double t0 = now_s();
    float qg[Q4_FA_HQ * Q4_FA_HD * 2], k[Q4_FA_HKV * Q4_FA_HD], v[Q4_FA_HKV * Q4_FA_HD];
    float qsa_qk[(Q4_QSA_HQ + 1) * Q4_QSA_HD];
    const int has_qsa = (lw->qsa_q_norm != NULL && lw->qsa_k_norm != NULL && lw->qsa_qk.w != NULL);
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->npu.dense_npu && lw->fa_q.w_va) {
        /* Dual-Chip Concurrent Projection: Hexagon v79 computes fa_q (8MB) while Oryon CPU computes fused fa_k+fa_v+qsa_qk (0ms exposed)! */
        npu_submit_gemv1(&m->npu, &lw->fa_q, x);
        xq_cpu_t xq;
#if defined(Q4_HAS_ARM_DOT)
        quantize_x_cpu(x, Q4_D, 64, &xq);
#endif
        gemv_triple_ctx_t cp = { &lw->fa_k, &lw->fa_v, has_qsa ? &lw->qsa_qk : NULL, x, &xq, k, v, qsa_qk };
        cpu_pool_run(&m->pool, gemv_fa_kvqsa_slice, &cp);
        npu_finish_gemv1(&m->npu, Q4_FA_HQ * Q4_FA_HD * 2, qg);
        if (lw->fa_o.tile32_va) {
            npu_preload_vtcm(&m->npu, lw->fa_o.tile32_va,
                             (uint32_t)q4_tile32_mat_bytes((uint32_t)lw->fa_o.out_dim, (uint32_t)lw->fa_o.in_dim));
        }
    } else
#endif
    {
        const qmat_t *ms[4] = { &lw->fa_q, &lw->fa_k, &lw->fa_v, has_qsa ? &lw->qsa_qk : NULL };
        float *ys[4] = { qg, k, v, has_qsa ? qsa_qk : NULL };
        qmat_gemv_batch(m, x, has_qsa ? 4 : 3, ms, ys);
    }
    double t1 = now_s();
    m->p_fa_proj_s += t1 - t0;

    int pos = m->state.pos, rpos = pos + m->state.rope_delta, fi = lw->fa_idx;
    float q[Q4_FA_HQ * Q4_FA_HD], gate[Q4_FA_HQ * Q4_FA_HD];
    for (int h = 0; h < Q4_FA_HQ; h++) {
        const float *src = qg + h * 512;
        rmsnorm_0centered(src, lw->fa_q_norm, Q4_FA_HD, Q4_FA_HD, q + h * Q4_FA_HD);
        apply_partial_rope(q + h * Q4_FA_HD, rpos, m->state.rope_inv_freq);
        memcpy(gate + h * Q4_FA_HD, src + Q4_FA_HD, Q4_FA_HD * sizeof(float));
    }
    kv_page_t *page = q4_kv_ensure_page(&m->state, fi, pos / Q4_KV_PAGE_TOKENS);
    int off = pos % Q4_KV_PAGE_TOKENS;
    float k_tmp[Q4_FA_HD];
    for (int kv = 0; kv < Q4_FA_HKV; kv++) {
        rmsnorm_0centered(k + kv * Q4_FA_HD, lw->fa_k_norm, Q4_FA_HD, Q4_FA_HD, k_tmp);
        apply_partial_rope(k_tmp, rpos, m->state.rope_inv_freq);
        kv_store_k_asym_g64(page, kv, off, k_tmp);
        kv_store_v_asym_g64(page, kv, off, v + kv * Q4_FA_HD);
    }
    if (has_qsa) qsa_push_key(&m->state, lw, fi, pos, qsa_qk + Q4_QSA_HQ * Q4_QSA_HD);

    static fa_flash_ctx_t fc;
    int32_t sel_blocks[Q4_QSA_TOPK];
    int seq_len = pos + 1;
    int n_complete = seq_len / Q4_QSA_BLOCK;
    int use_sparse = (has_qsa && n_complete > Q4_QSA_TOPK);
    fc.st = &m->state;
    fc.fi = fi;
    fc.seq_len = seq_len;
    fc.n_splits = (seq_len >= 64) ? FA_MAX_SPLITS : 1;
    fc.use_sparse = use_sparse;
    fc.n_sel_blocks = 0;
    fc.sel_blocks = NULL;
    fc.tail_start = n_complete * Q4_QSA_BLOCK;

    int seed_t0 = 0, seed_tl = pos;
    if (use_sparse) {
        float q_idx[Q4_QSA_HQ * Q4_QSA_HD];
        qsa_prepare_query(qsa_qk, lw->qsa_q_norm, rpos, m->state.rope_inv_freq, q_idx);
        qsa_select_topk_blocks(&m->state, fi, q_idx, n_complete, sel_blocks, &m->pool);
        fc.n_sel_blocks = Q4_QSA_TOPK;
        fc.sel_blocks = sel_blocks;
        seed_t0 = sel_blocks[0] * Q4_QSA_BLOCK;
        seed_tl = (fc.tail_start < seq_len) ? (seq_len - 1) : (sel_blocks[Q4_QSA_TOPK - 1] * Q4_QSA_BLOCK + Q4_QSA_BLOCK - 1);
        if (m->state.mflash.enabled) {
            q4_mflash_prefetch_qsa_blocks_ex(&m->state.mflash, m->state.fa_pages, fi,
                                             sel_blocks, Q4_QSA_TOPK, seq_len, m->state.kvlog_epoch,
                                             q4_mflash_cpu_pool_run, &m->pool);
            m->state.kvswap_n_evicted = m->state.mflash.n_evicted;
        }
    }

    const float scale = 1.0f / sqrtf((float)Q4_FA_HD);
    kv_page_t *seed_scr0 = (m->state.kvswap_n_evicted > 0) ? (kv_page_t *)malloc(sizeof(kv_page_t)) : NULL;
    kv_page_t *seed_scrl = (m->state.kvswap_n_evicted > 0) ? (kv_page_t *)malloc(sizeof(kv_page_t)) : NULL;
    const kv_page_t *pg0 = q4_kv_get_page(&m->state, fi, seed_t0 / Q4_KV_PAGE_TOKENS, seed_scr0);
    const int off_0 = seed_t0 % Q4_KV_PAGE_TOKENS;
    const kv_page_t *pgl = q4_kv_get_page(&m->state, fi, seed_tl / Q4_KV_PAGE_TOKENS, seed_scrl);
    const int off_l = seed_tl % Q4_KV_PAGE_TOKENS;
    for (int h = 0; h < Q4_FA_HQ; h++) {
        fa_quant_q_g64(q + h * Q4_FA_HD, scale, &fc.qq[h]);
        int kv = h >> 3;
        float s0 = fa_g64_dot_k_single(&fc.qq[h], pg0, kv, off_0);
        float sl = fa_g64_dot_k_single(&fc.qq[h], pgl, kv, off_l);
        fc.prune_thr[h] = ((s0 > sl) ? s0 : sl) - 18.0f;
    }
    free(seed_scr0); free(seed_scrl);
    if (fc.seq_len < 16) fa_flash_worker(0, 1, &fc);
    else cpu_pool_run(&m->pool, fa_flash_worker, &fc);
    if (m->state.mflash.enabled) q4_mflash_unpin_all(&m->state.mflash);

    /* Merge FlashDecoding splits + output sigmoid gate */
    float o_in[Q4_FA_HQ * Q4_FA_HD];
    for (int kv = 0; kv < Q4_FA_HKV; kv++) {
        for (int qh = 0; qh < 8; qh++) {
            int h = kv * 8 + qh;
            float *oh = o_in + h * Q4_FA_HD;
            const float *gh = gate + h * Q4_FA_HD;
            if (fc.n_splits == 1) {
                float inv_l = (fc.p_l[kv][0][qh] > 0.0f) ? (1.0f / fc.p_l[kv][0][qh]) : 0.0f;
                const float *acc = fc.p_acc[kv][0][qh];
#if defined(__aarch64__)
                float32x4_t vil = vdupq_n_f32(inv_l);
                for (int d = 0; d < Q4_FA_HD; d += 4)
                    vst1q_f32(oh + d, vmulq_f32(vmulq_f32(vld1q_f32(acc + d), vil), fast_sigmoidq_f32(vld1q_f32(gh + d))));
#else
                for (int d = 0; d < Q4_FA_HD; d++) oh[d] = (acc[d] * inv_l) * sigmoid_f(gh[d]);
#endif
            } else {
                float g_max = -1e30f;
                for (int sp = 0; sp < fc.n_splits; sp++) if (fc.p_m[kv][sp][qh] > g_max) g_max = fc.p_m[kv][sp][qh];
                float g_l = 0.0f, w_sp[FA_MAX_SPLITS];
                for (int sp = 0; sp < fc.n_splits; sp++) {
                    w_sp[sp] = (fc.p_l[kv][sp][qh] > 0.0f) ? expf(fc.p_m[kv][sp][qh] - g_max) : 0.0f;
                    g_l += fc.p_l[kv][sp][qh] * w_sp[sp];
                }
                float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
#if defined(__aarch64__)
                float32x4_t vil = vdupq_n_f32(inv_l);
                float32x4_t vw0 = vdupq_n_f32(w_sp[0]), vw1 = vdupq_n_f32(w_sp[1]);
                float32x4_t vw2 = vdupq_n_f32(w_sp[2]), vw3 = vdupq_n_f32(w_sp[3]);
                const float *a0 = fc.p_acc[kv][0][qh], *a1 = fc.p_acc[kv][1][qh];
                const float *a2 = fc.p_acc[kv][2][qh], *a3 = fc.p_acc[kv][3][qh];
                for (int d = 0; d < Q4_FA_HD; d += 4) {
                    float32x4_t s = vmulq_f32(vld1q_f32(a0 + d), vw0);
                    s = vfmaq_f32(s, vld1q_f32(a1 + d), vw1);
                    s = vfmaq_f32(s, vld1q_f32(a2 + d), vw2);
                    s = vfmaq_f32(s, vld1q_f32(a3 + d), vw3);
                    vst1q_f32(oh + d, vmulq_f32(vmulq_f32(s, vil), fast_sigmoidq_f32(vld1q_f32(gh + d))));
                }
#else
                for (int d = 0; d < Q4_FA_HD; d++) {
                    float s = 0.0f;
                    for (int sp = 0; sp < fc.n_splits; sp++) s += fc.p_acc[kv][sp][qh][d] * w_sp[sp];
                    oh[d] = (s * inv_l) * sigmoid_f(gh[d]);
                }
#endif
            }
        }
    }
    double t2 = now_s();
    m->p_fa_attn_s += t2 - t1;
    qmat_gemv1(m, &lw->fa_o, o_in, out);
    m->p_fa_proj_s += now_s() - t2;
}

/* CPU fallback MoE worker (1 expert per core) */
/* Persistent 4-thread background pool for zero-syscall O_DIRECT UFS reads + async Phase-2 cache copies! */
typedef struct {
    int inited;
    pthread_t th[4];
    pool_fn_t raw_fn;
    pool_fn_t raw_fn2;
    void *raw_ctx;
    _Atomic uint32_t gen;
    _Atomic uint32_t pending_y;
    _Atomic uint32_t pending_copy;
    _Atomic uint32_t wait_y;
    _Atomic uint32_t wait_copy;
    _Atomic uint32_t sleeping;
    _Atomic uint32_t stop;
} io_pool_t;

typedef struct { io_pool_t *p; int tid; } io_parg_t;
static io_parg_t g_iopargs[4];
static io_pool_t g_io_pool;

static void *io_pool_worker(void *varg) {
#if defined(Q4_LINUX_NPU)
    if (g_ventuno_fast) {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(4 + ((io_parg_t *)varg)->tid, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask)) perror("I/O affinity");
    }
#endif
    io_parg_t *a = (io_parg_t *)varg;
    io_pool_t *p = a->p;
    int tid = a->tid;
    uint32_t last_gen = 0;
    uint32_t my_bit = 1u << tid;
    for (;;) {
        uint32_t spins = 0, g;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == last_gen) {
            if (atomic_load_explicit(&p->stop, memory_order_relaxed)) return NULL;
            if (++spins < (g_ventuno_fast ? 5000000u : 4000u)) {
                cpu_relax();
            } else {
                atomic_fetch_or_explicit(&p->sleeping, my_bit, memory_order_seq_cst);
                if (atomic_load_explicit(&p->gen, memory_order_seq_cst) == last_gen &&
                    !atomic_load_explicit(&p->stop, memory_order_relaxed)) {
                    futex_wait_u32(&p->gen, last_gen);
                }
                atomic_fetch_and_explicit(&p->sleeping, ~my_bit, memory_order_relaxed);
                spins = 0;
            }
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) return NULL;
        last_gen = g;
        if (p->raw_fn) p->raw_fn(tid, 4, p->raw_ctx);
        if (atomic_fetch_sub_explicit(&p->pending_y, 1u, memory_order_acq_rel) == 1u) {
            atomic_thread_fence(memory_order_seq_cst);
            if (atomic_load_explicit(&p->wait_y, memory_order_seq_cst) != 0u) {
                futex_wake_all(&p->pending_y);
            }
        }
        if (p->raw_fn2) p->raw_fn2(tid, 4, p->raw_ctx);
        if (atomic_fetch_sub_explicit(&p->pending_copy, 1u, memory_order_acq_rel) == 1u) {
            atomic_thread_fence(memory_order_seq_cst);
            if (atomic_load_explicit(&p->wait_copy, memory_order_seq_cst) != 0u) {
                futex_wake_all(&p->pending_copy);
            }
        }
    }
    return NULL;
}

static void io_pool_ensure(void) {
    if (g_io_pool.inited) return;
    memset(&g_io_pool, 0, sizeof(g_io_pool));
    atomic_init(&g_io_pool.gen, 0);
    atomic_init(&g_io_pool.pending_y, 0);
    atomic_init(&g_io_pool.pending_copy, 0);
    atomic_init(&g_io_pool.wait_y, 0);
    atomic_init(&g_io_pool.wait_copy, 0);
    atomic_init(&g_io_pool.sleeping, 0);
    atomic_init(&g_io_pool.stop, 0);
    for (int t = 0; t < 4; t++) {
        g_iopargs[t] = (io_parg_t){ &g_io_pool, t };
        pthread_create(&g_io_pool.th[t], NULL, io_pool_worker, &g_iopargs[t]);
    }
    g_io_pool.inited = 1;
}

static void io_pool_wait_copy(void) {
    if (!g_io_pool.inited) return;
    uint32_t spins = 0u;
    const uint32_t max_spin = g_ventuno_fast ? 200000u : 4000u;
    uint32_t cur;
    while ((cur = atomic_load_explicit(&g_io_pool.pending_copy, memory_order_acquire)) != 0u) {
        if (++spins < max_spin) {
            cpu_relax();
        } else {
            atomic_store_explicit(&g_io_pool.wait_copy, 1u, memory_order_seq_cst);
            cur = atomic_load_explicit(&g_io_pool.pending_copy, memory_order_seq_cst);
            if (cur != 0u) futex_wait_u32(&g_io_pool.pending_copy, cur);
            atomic_store_explicit(&g_io_pool.wait_copy, 0u, memory_order_relaxed);
            spins = 0u;
        }
    }
}

static void io_pool_start_raw2(pool_fn_t fn1, pool_fn_t fn2, void *ctx) {
    io_pool_ensure();
    io_pool_wait_copy();
    g_io_pool.raw_fn = fn1;
    g_io_pool.raw_fn2 = fn2;
    g_io_pool.raw_ctx = ctx;
    atomic_store_explicit(&g_io_pool.pending_y, 4, memory_order_release);
    atomic_store_explicit(&g_io_pool.pending_copy, 4, memory_order_release);
    atomic_fetch_add_explicit(&g_io_pool.gen, 1, memory_order_seq_cst);
    if (atomic_load_explicit(&g_io_pool.sleeping, memory_order_seq_cst) != 0) {
        futex_wake_all(&g_io_pool.gen);
    }
}

static void io_pool_start_raw(pool_fn_t fn, void *ctx) {
    io_pool_start_raw2(fn, NULL, ctx);
}

static void io_pool_wait(void) {
    if (!g_io_pool.inited) return;
    uint32_t spins = 0u;
    const uint32_t max_spin = g_ventuno_fast ? 200000u : 4000u;
    uint32_t cur;
    while ((cur = atomic_load_explicit(&g_io_pool.pending_y, memory_order_acquire)) != 0u) {
        if (++spins < max_spin) {
            cpu_relax();
        } else {
            atomic_store_explicit(&g_io_pool.wait_y, 1u, memory_order_seq_cst);
            cur = atomic_load_explicit(&g_io_pool.pending_y, memory_order_seq_cst);
            if (cur != 0u) futex_wait_u32(&g_io_pool.pending_y, cur);
            atomic_store_explicit(&g_io_pool.wait_y, 0u, memory_order_relaxed);
            spins = 0u;
        }
    }
}

static void io_pool_destroy(void) {
    if (!g_io_pool.inited) return;
    io_pool_wait_copy();
    atomic_store_explicit(&g_io_pool.stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_io_pool.gen, 1, memory_order_release);
    futex_wake_all(&g_io_pool.gen);
    for (int t = 0; t < 4; t++) pthread_join(g_io_pool.th[t], NULL);
    g_io_pool.inited = 0;
}

static int32_t argmax_f(const float *v, int n, float *best_val);

static inline int32_t q4_model_argmax(const q4_model_t *m, int b, const float *logits_row, float *best_v) {
    if (m->has_top48 > b && b >= 0 && b < 4) {
        if (best_v) *best_v = m->last_top48[b][0].val;
        return m->last_top48[b][0].id;
    }
    return argmax_f(logits_row, Q4_VOCAB, best_v);
}

#ifdef Q4_HAS_HEXAGON_NPU
/* Dalga 1: 100% Mathematically Lossless Cauchy-Schwarz Hierarchical lm_head workers (B=1..4) */
typedef struct {
    const uint16_t *mu_bf16;
    const float    *radii;
    const float    *x_all;
    float           x_norm[4];
    float           slack[4];
    int             B;
    int             C;
    float          (*ub)[2048];
} q4_cs_centroid_ctx_t;

static void q4_cs_centroid_worker(int tid, int nt, void *vctx) {
    const q4_cs_centroid_ctx_t *c = (const q4_cs_centroid_ctx_t *)vctx;
    int c0 = (c->C * tid) / nt;
    int c1 = (c->C * (tid + 1)) / nt;
    const int B = c->B;
    for (int ci = c0; ci < c1; ci++) {
        const uint16_t *mu = c->mu_bf16 + (size_t)ci * Q4_D;
        float rad = c->radii[ci];
        float dot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#if defined(__aarch64__)
        if (B == 1) {
            const float *x0 = c->x_all;
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            for (int d = 0; d < Q4_D; d += 8) {
                uint16x8_t bw = vld1q_u16(mu + d);
                float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16));
                float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16));
                a0 = vfmaq_f32(a0, w0, vld1q_f32(x0 + d));
                a1 = vfmaq_f32(a1, w1, vld1q_f32(x0 + d + 4));
            }
            dot[0] = vaddvq_f32(vaddq_f32(a0, a1));
        } else {
            float32x4_t acc0[4], acc1[4];
            for (int b = 0; b < B; b++) { acc0[b] = vdupq_n_f32(0.0f); acc1[b] = vdupq_n_f32(0.0f); }
            for (int d = 0; d < Q4_D; d += 8) {
                uint16x8_t bw = vld1q_u16(mu + d);
                float32x4_t w0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(bw), 16));
                float32x4_t w1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(bw), 16));
                for (int b = 0; b < B; b++) {
                    const float *xb = c->x_all + (size_t)b * Q4_D + d;
                    acc0[b] = vfmaq_f32(acc0[b], w0, vld1q_f32(xb));
                    acc1[b] = vfmaq_f32(acc1[b], w1, vld1q_f32(xb + 4));
                }
            }
            for (int b = 0; b < B; b++) dot[b] = vaddvq_f32(vaddq_f32(acc0[b], acc1[b]));
        }
#else
        for (int d = 0; d < Q4_D; d++) {
            float w = bf16_to_f32(mu[d]);
            for (int b = 0; b < B; b++) dot[b] += w * c->x_all[(size_t)b * Q4_D + d];
        }
#endif
        for (int b = 0; b < B; b++) {
            c->ub[b][ci] = dot[b] + rad * c->x_norm[b] + c->slack[b];
        }
    }
}

typedef struct {
    const q4_lm_cs_t *cs;
    const int        *c_list;
    int               n_cl;
    const float      *x;
    const xq_cpu_t   *xq;
    float             init_tau;
    _Atomic int       next_ci;
    q4_top_ent_t      top[MAX_CPU_THREADS][Q4_LM_TOPK];
    int               n_found[MAX_CPU_THREADS];
} q4_cs_tail_ctx_t;

static void q4_cs_tail_worker(int tid, int nt, void *vctx) {
    (void)nt;
    q4_cs_tail_ctx_t *c = (q4_cs_tail_ctx_t *)vctx;
    const q4_lm_cs_t *cs = c->cs;
    q4_top_ent_t *arr = c->top[tid];
    for (int k = 0; k < Q4_LM_TOPK; k++) { arr[k].id = -1; arr[k].val = -1e30f; }
    float th = c->init_tau;
    int mi = 0, found = 0;
#if defined(Q4_HAS_ARM_DOT)
    const uint8x16_t m0f = vdupq_n_u8(0x0f), m03 = vdupq_n_u8(0x03), m30 = vdupq_n_u8(0x30);
    const xq_cpu_t *q0 = c->xq;
#endif
    for (;;) {
        int idx = atomic_fetch_add_explicit(&c->next_ci, 1, memory_order_relaxed);
        if (idx >= c->n_cl) break;
        int cl = c->c_list[idx];
        uint32_t r0 = cs->offs[cl], r1 = cs->offs[cl + 1];
        for (uint32_t r = r0; r < r1; r++) {
            const uint8_t  *wr = cs->wq_q6s + (size_t)r * 1536u;
            if (r + 4 < r1) __builtin_prefetch(wr + 4 * 1536u, 0, 0);
            const uint16_t *sr = cs->sb + (size_t)r * 32u;
            const uint16_t *br = cs->bb + (size_t)r * 32u;
            float acc = 0.0f;
#if defined(Q4_HAS_ARM_DOT)
            for (int g = 0; g < 32; g++) {
                const uint8_t *wg = wr + g * 48;
                const int8_t  *qg = q0->q + g * 64;
                uint8x16_t vlo0 = vld1q_u8(wg), vlo1 = vld1q_u8(wg + 16), vhi = vld1q_u8(wg + 32);
                uint8x16_t w0 = vorrq_u8(vandq_u8(vlo0, m0f), vshlq_n_u8(vandq_u8(vhi, m03), 4));
                uint8x16_t w1 = vorrq_u8(vshrq_n_u8(vlo0, 4), vandq_u8(vshlq_n_u8(vhi, 2), m30));
                uint8x16_t w2 = vorrq_u8(vandq_u8(vlo1, m0f), vandq_u8(vhi, m30));
                uint8x16_t w3 = vorrq_u8(vshrq_n_u8(vlo1, 4), vandq_u8(vshrq_n_u8(vhi, 2), m30));
                int32x4_t d0 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w0, vld1q_s8(qg)), w2, vld1q_s8(qg + 32));
                int32x4_t d1 = q4_usdot_u4_6(q4_usdot_u4_6(vdupq_n_s32(0), w1, vld1q_s8(qg + 16)), w3, vld1q_s8(qg + 48));
                acc += (bf16_to_f32(sr[g]) * q0->sc[g]) * (float)vaddvq_s32(vaddq_s32(d0, d1)) + bf16_to_f32(br[g]) * q0->sx[g];
            }
#else
            const float *x = c->x;
            for (int g = 0; g < 32; g++) {
                const uint8_t *wg = wr + g * 48;
                const float *xg = x + g * 64;
                float fs = bf16_to_f32(sr[g]), fb = bf16_to_f32(br[g]);
                float gsum = 0.0f, xsum = 0.0f;
                for (int i = 0; i < 16; i++) {
                    uint8_t lo0 = wg[i], lo1 = wg[16 + i], hi = wg[32 + i];
                    uint8_t u0 = (uint8_t)((lo0 & 0x0fu) | ((hi & 0x03u) << 4));
                    uint8_t u1 = (uint8_t)((lo0 >> 4)    | (((hi >> 2) & 0x03u) << 4));
                    uint8_t u2 = (uint8_t)((lo1 & 0x0fu) | (((hi >> 4) & 0x03u) << 4));
                    uint8_t u3 = (uint8_t)((lo1 >> 4)    | (((hi >> 6) & 0x03u) << 4));
                    gsum += (float)u0 * xg[i] + (float)u1 * xg[16 + i] + (float)u2 * xg[32 + i] + (float)u3 * xg[48 + i];
                    xsum += xg[i] + xg[16 + i] + xg[32 + i] + xg[48 + i];
                }
                acc += fs * gsum + fb * xsum;
            }
#endif
            if (__builtin_expect(acc > th, 0)) {
                cpu_top48_insert(arr, &th, &mi, cs->tok_ids[r], acc);
                if (th < c->init_tau) th = c->init_tau;
                found = 1;
            }
        }
    }
    c->n_found[tid] = found;
}

static float g_q4_cs_ub[4][2048];
static int   g_q4_cs_ord[2048];

static void run_lm_head_top48_cs_npu(q4_model_t *m, const float *x_all, int B) {
    q4_lm_cs_t *cs = &m->dense.lm_cs;
    const size_t x_bytes = (size_t)B * Q4_D * sizeof(float);
    memcpy(m->npu.io_buf + Q4_NPU_IO_X_OFF, x_all, x_bytes);
    struct q4_dq_buffer txb = { (uint32_t)m->npu.io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    int k_need = (m->lm_topk_hint >= 1 && m->lm_topk_hint <= Q4_LM_TOPK) ? m->lm_topk_hint : Q4_LM_TOPK;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op         = m->dense.lm_tile32_enabled ? Q4_OP_Q6_TILE32_DMA : Q4_OP_Q6_TOP48;
    cmd.gemv.in_dim     = Q4_D;
    cmd.gemv.group_size = 64u | (m->dense.lm_tile32_enabled ? ((uint32_t)k_need << 8) : 0u);
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.batch      = (uint32_t)B;
    cmd.gemv.n_mats     = 1;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ m->dense.lm_head_lo.w_va, m->dense.lm_head_lo.s_va,
                                           m->dense.lm_head_lo.b_va, (uint32_t)m->dense.lm_head_lo.out_dim, Q4_NPU_IO_Y_OFF };
    /* 1. Launch 65K Hot Set (~104 MiB ION) ASYNC on Hexagon v79 */
    npu_dq_submit(&m->npu, &cmd, &txb, 1);

    /* 2. Concurrently quantize x, reconstruct exact xhat (0 quantization slack gap!), and score C=1024 centroids */
    q4_cs_centroid_ctx_t cj;
    cj.mu_bf16 = cs->mu_bf16;
    cj.radii   = cs->radii;
    cj.B       = B;
    cj.C       = (int)cs->n_clusters;
    cj.ub      = g_q4_cs_ub;
    xq_cpu_t xqs[4];
#if defined(Q4_HAS_ARM_DOT)
    float xhat[4][Q4_D] __attribute__((aligned(64)));
    cj.x_all = xhat[0];
    for (int b = 0; b < B; b++) {
        const float *xb = x_all + (size_t)b * Q4_D;
        quantize_x_cpu(xb, Q4_D, 64, &xqs[b]);
        float ss = 0.0f, sum_abs_res = 0.0f;
        for (int g = 0; g < 32; g++) {
            float sc = xqs[b].sc[g];
            const int8_t *qg = xqs[b].q + g * 64;
            float *xhg = xhat[b] + g * 64;
            int32_t qsum = 0;
            for (int i = 0; i < 64; i++) {
                int32_t qi = (int32_t)qg[i];
                float v = (float)qi * sc;
                xhg[i] = v;
                ss += v * v;
                qsum += qi;
            }
            sum_abs_res += fabsf(xqs[b].sx[g] - (float)qsum * sc);
        }
        float xhn = sqrtf(ss);
        cj.x_norm[b] = xhn;
        /* Exact upper bound on |<w_r, xhat> + sum_g b_{r,g}*(sx_g - qsum_g*sc_g) - <w_r, xhat>| + FP32 rounding */
        cj.slack[b] = 2.0f * sum_abs_res + 1e-3f * xhn + 0.02f;
    }
#else
    cj.x_all = x_all;
    for (int b = 0; b < B; b++) {
        const float *xb = x_all + (size_t)b * Q4_D;
        float ss = 0.0f;
        for (int i = 0; i < Q4_D; i++) ss += xb[i] * xb[i];
        float xn = sqrtf(ss);
        cj.x_norm[b] = xn;
        cj.slack[b] = 1e-3f * xn + 1e-3f;
    }
#endif
    cpu_pool_run(&m->pool, q4_cs_centroid_worker, &cj);

    /* 3. Receive NPU Hot Set Top-K and un-permute hot_ids */
    npu_dq_wait(&m->npu);
    const q4_top_ent_t *npu_top = (const q4_top_ent_t *)(m->npu.io_buf + Q4_NPU_IO_Y_OFF);
    const int C = (int)cs->n_clusters;
    const int nt = (m->pool.nt > 0) ? m->pool.nt : 1;

    for (int b = 0; b < B; b++) {
        q4_top_ent_t *dst = m->last_top48[b];
        for (int k = 0; k < Q4_LM_TOPK; k++) {
            q4_top_ent_t e = npu_top[(size_t)b * Q4_LM_TOPK + k];
            if (e.id >= 0 && (uint32_t)e.id < cs->n_hot) e.id = cs->hot_ids[e.id];
            else { e.id = -1; e.val = -1e30f; }
            dst[k] = e;
        }
        cpu_top48_sort_desc(dst, Q4_LM_TOPK);

        float kth = dst[k_need - 1].val;
        float tau = (m->cs_margin < 1e20f) ? fmaxf(kth, dst[0].val - m->cs_margin) : kth;
        int n_surv = 0;
        for (int ci = 0; ci < C; ci++) {
            if (g_q4_cs_ub[b][ci] >= tau) g_q4_cs_ord[n_surv++] = ci;
        }
        /* Sort surviving clusters DESCENDING by upper bound so Wave 1 tightens tau first! */
        for (int i = 1; i < n_surv; i++) {
            int kc = g_q4_cs_ord[i]; float ku = g_q4_cs_ub[b][kc]; int k = i - 1;
            while (k >= 0 && g_q4_cs_ub[b][g_q4_cs_ord[k]] < ku) { g_q4_cs_ord[k + 1] = g_q4_cs_ord[k]; k--; }
            g_q4_cs_ord[k + 1] = kc;
        }

        int eval_cl = 0;
        uint64_t eval_rows = 0;
        if (n_surv > 0) {
            int w1 = (n_surv > nt) ? nt : n_surv;
            q4_cs_tail_ctx_t tj;
            tj.cs = cs; tj.c_list = g_q4_cs_ord; tj.n_cl = w1;
            tj.x = x_all + (size_t)b * Q4_D; tj.xq = &xqs[b];
            tj.init_tau = tau;
            atomic_store_explicit(&tj.next_ci, 0, memory_order_relaxed);
            cpu_pool_run(&m->pool, q4_cs_tail_worker, &tj);
            for (int i = 0; i < w1; i++) eval_rows += (uint64_t)(cs->offs[g_q4_cs_ord[i] + 1] - cs->offs[g_q4_cs_ord[i]]);
            eval_cl += w1;

            float th = dst[Q4_LM_TOPK - 1].val;
            int mi = Q4_LM_TOPK - 1;
            for (int t = 0; t < nt; t++) {
                if (!tj.n_found[t]) continue;
                for (int k = 0; k < Q4_LM_TOPK; k++) {
                    if (tj.top[t][k].id >= 0 && tj.top[t][k].val > th) {
                        cpu_top48_insert(dst, &th, &mi, tj.top[t][k].id, tj.top[t][k].val);
                    }
                }
            }
            cpu_top48_sort_desc(dst, Q4_LM_TOPK);

            if (w1 < n_surv) {
                float kth2 = dst[k_need - 1].val;
                float tau2 = (m->cs_margin < 1e20f) ? fmaxf(kth2, dst[0].val - m->cs_margin) : kth2;
                int w2 = 0;
                for (int i = w1; i < n_surv; i++) {
                    int ci = g_q4_cs_ord[i];
                    if (g_q4_cs_ub[b][ci] >= tau2) g_q4_cs_ord[w2++] = ci;
                }
                if (w2 > 0) {
                    tj.c_list = g_q4_cs_ord; tj.n_cl = w2; tj.init_tau = tau2;
                    atomic_store_explicit(&tj.next_ci, 0, memory_order_relaxed);
                    cpu_pool_run(&m->pool, q4_cs_tail_worker, &tj);
                    for (int i = 0; i < w2; i++) eval_rows += (uint64_t)(cs->offs[g_q4_cs_ord[i] + 1] - cs->offs[g_q4_cs_ord[i]]);
                    eval_cl += w2;

                    th = dst[Q4_LM_TOPK - 1].val;
                    mi = Q4_LM_TOPK - 1;
                    for (int t = 0; t < nt; t++) {
                        if (!tj.n_found[t]) continue;
                        for (int k = 0; k < Q4_LM_TOPK; k++) {
                            if (tj.top[t][k].id >= 0 && tj.top[t][k].val > th) {
                                cpu_top48_insert(dst, &th, &mi, tj.top[t][k].id, tj.top[t][k].val);
                            }
                        }
                    }
                    cpu_top48_sort_desc(dst, Q4_LM_TOPK);
                }
            }
        }
        cs->calls++;
        cs->clusters_eval  += (uint64_t)eval_cl;
        cs->clusters_total += (uint64_t)C;
        cs->rows_eval      += eval_rows;
    }
    m->has_top48 = B;
}

/* F1b Dual-Chip Row-Split LM Head:
 *   - If Q4LMCS01 Cauchy-Schwarz sidecar is loaded: 65K NPU Hot Set || 1024 CPU centroids -> 100% lossless!
 *   - Otherwise: Hexagon v79 computes NPU slice via 1x Q4_OP_Q6_TOP48/TILE32_DMA || Oryon Q6S CPU tail. */
static void run_lm_head_top48_npu(q4_model_t *m, const float *x_all, int B) {
    if (m->dense.lm_cs.loaded) {
        run_lm_head_top48_cs_npu(m, x_all, B);
        return;
    }
    const size_t x_bytes = (size_t)B * Q4_D * sizeof(float);
    memcpy(m->npu.io_buf + Q4_NPU_IO_X_OFF, x_all, x_bytes);
    struct q4_dq_buffer txb = { (uint32_t)m->npu.io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    uint32_t k_hint = 0u;
    if (m->dense.lm_tile32_enabled) {
        static int s_k_ov = -1;
        if (s_k_ov < 0) {
            const char *ev = getenv("Q4_LM_TOPK_REQ");
            s_k_ov = ev ? atoi(ev) : 0;
        }
        int k_use = (s_k_ov >= 1 && s_k_ov <= Q4_LM_TOPK) ? s_k_ov :
                    ((m->lm_topk_hint >= 1 && m->lm_topk_hint <= Q4_LM_TOPK) ? m->lm_topk_hint : Q4_LM_TOPK);
        k_hint = (uint32_t)k_use;
    }
    cmd.gemv.op         = m->dense.lm_tile32_enabled ? Q4_OP_Q6_TILE32_DMA : Q4_OP_Q6_TOP48;
    cmd.gemv.in_dim     = Q4_D;
    cmd.gemv.group_size = 64u | (k_hint << 8);
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.batch      = (uint32_t)B;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ m->dense.lm_head_lo.w_va, m->dense.lm_head_lo.s_va,
                                           m->dense.lm_head_lo.b_va, (uint32_t)m->dense.lm_head_lo.out_dim, Q4_NPU_IO_Y_OFF };
    if (m->dense.lm_head_hi.out_dim > 0) {
        cmd.gemv.n_mats  = 2;
        cmd.gemv.mats[1] = (q4_mat_desc_t){ m->dense.lm_head_hi.w_va, m->dense.lm_head_hi.s_va,
                                            m->dense.lm_head_hi.b_va, (uint32_t)m->dense.lm_head_hi.out_dim, Q4_NPU_IO_Y_OFF };
    } else {
        cmd.gemv.n_mats = 1;
    }
    npu_dq_submit(&m->npu, &cmd, &txb, 1);

    lm_cpu_q6s_ctx_t cctx;
    int run_cpu = (m->dense.lm_head_cpu.out_dim > 0);
    if (run_cpu) {
        xq_cpu_t xqs[4];
#if defined(Q4_HAS_ARM_DOT)
        for (int b = 0; b < B; b++) quantize_x_cpu(x_all + (size_t)b * Q4_D, Q4_D, 64, &xqs[b]);
#endif
        cctx.w        = (const uint8_t *)m->dense.lm_head_cpu.w;
        cctx.s        = m->dense.lm_head_cpu.s;
        cctx.b        = m->dense.lm_head_cpu.b;
        cctx.M        = m->dense.lm_head_cpu.out_dim;
        cctx.row_base = m->dense.lm_cpu_row_base;
        cctx.B        = B;
        cctx.x_all    = x_all;
        cctx.xqs      = xqs;
        cpu_pool_run(&m->pool, lm_cpu_q6s_top48_worker, &cctx);
    }

    npu_dq_wait(&m->npu);
    const q4_top_ent_t *npu_top = (const q4_top_ent_t *)(m->npu.io_buf + Q4_NPU_IO_Y_OFF);
    const int32_t *perm = m->dense.lm_permuted ? m->dense.lm_perm : NULL;

    for (int b = 0; b < B; b++) {
        q4_top_ent_t *dst = m->last_top48[b];
        float th = 1e30f;
        int   mi = 0;
        for (int k = 0; k < Q4_LM_TOPK; k++) {
            dst[k] = npu_top[(size_t)b * Q4_LM_TOPK + k];
            if (dst[k].val < th) { th = dst[k].val; mi = k; }
        }
        if (run_cpu) {
            for (int t = 0; t < m->pool.nt; t++) {
                for (int k = 0; k < Q4_LM_TOPK; k++) {
                    float v = cctx.top[t][b][k].val;
                    if (v > th) cpu_top48_insert(dst, &th, &mi, cctx.top[t][b][k].id, v);
                }
            }
        }
        cpu_top48_sort_desc(dst, Q4_LM_TOPK);
        if (perm) {
            for (int k = 0; k < Q4_LM_TOPK; k++) {
                int32_t r = dst[k].id;
                if (r >= 0 && r < Q4_VOCAB) dst[k].id = perm[r];
            }
        }
    }
    m->has_top48 = B;
}

/* Zero-copy 65K bilingual Dual-Chip Shortlist Top-48 (reuses lm_head_lo prefix on NPU + lm_head_cpu prefix on CPU) */
static void run_shortlist_batch_top48(q4_model_t *m, const float *x_all, int B,
                                      q4_top_ent_t top_out[][Q4_LM_TOPK]) {
    const int sl_npu = (m->dense.lm_shortlist_npu > 0) ? m->dense.lm_shortlist_npu : m->dense.lm_head_lo.out_dim;
    const int sl_cpu = (m->dense.lm_shortlist_n > 0 && m->dense.lm_shortlist_cpu >= 0)
                           ? m->dense.lm_shortlist_cpu : m->dense.lm_head_cpu.out_dim;
    const int use_sl = (m->npu.enabled && m->dense.lm_head_npu_split &&
                        m->dense.lm_shortlist_n > 0 && m->dense.lm_perm != NULL);

    for (int b0 = 0; b0 < B; b0 += 4) {
        int cb = B - b0;
        if (cb > 4) cb = 4;
        const float *xb = x_all + (size_t)b0 * Q4_D;
        if (!use_sl) {
            run_lm_head_top48_npu(m, xb, cb);
            for (int b = 0; b < cb; b++) {
                memcpy(top_out[b0 + b], m->last_top48[b], Q4_LM_TOPK * sizeof(q4_top_ent_t));
            }
            continue;
        }
        const size_t x_bytes = (size_t)cb * Q4_D * sizeof(float);
        memcpy(m->npu.io_buf + Q4_NPU_IO_X_OFF, xb, x_bytes);
        struct q4_dq_buffer txb = { (uint32_t)m->npu.io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                    Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.gemv.op         = m->dense.lm_tile32_enabled ? Q4_OP_Q6_TILE32_DMA : Q4_OP_Q6_TOP48;
        cmd.gemv.in_dim     = Q4_D;
        cmd.gemv.group_size = 64;
        cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
        cmd.gemv.batch      = (uint32_t)cb;
        cmd.gemv.n_mats     = 1;
        cmd.gemv.mats[0]    = (q4_mat_desc_t){ m->dense.lm_head_lo.w_va, m->dense.lm_head_lo.s_va,
                                               m->dense.lm_head_lo.b_va,
                                               (uint32_t)(m->dense.lm_tile32_enabled ? (sl_npu & ~31) : sl_npu),
                                               Q4_NPU_IO_Y_OFF };
        npu_dq_submit(&m->npu, &cmd, &txb, 1);

        lm_cpu_q6s_ctx_t cctx;
        int run_cpu = (sl_cpu > 0 && m->dense.lm_head_cpu.w != NULL);
        if (run_cpu) {
            xq_cpu_t xqs[4];
#if defined(Q4_HAS_ARM_DOT)
            for (int b = 0; b < cb; b++) quantize_x_cpu(xb + (size_t)b * Q4_D, Q4_D, 64, &xqs[b]);
#endif
            cctx.w        = (const uint8_t *)m->dense.lm_head_cpu.w;
            cctx.s        = m->dense.lm_head_cpu.s;
            cctx.b        = m->dense.lm_head_cpu.b;
            cctx.M        = sl_cpu;
            cctx.row_base = m->dense.lm_cpu_row_base;
            cctx.B        = cb;
            cctx.x_all    = xb;
            cctx.xqs      = xqs;
            cpu_pool_run(&m->pool, lm_cpu_q6s_top48_worker, &cctx);
        }

        npu_dq_wait(&m->npu);
        const q4_top_ent_t *npu_top = (const q4_top_ent_t *)(m->npu.io_buf + Q4_NPU_IO_Y_OFF);
        const int32_t *perm = m->dense.lm_perm;
        for (int b = 0; b < cb; b++) {
            q4_top_ent_t *dst = top_out[b0 + b];
            float th = 1e30f;
            int   mi = 0;
            for (int k = 0; k < Q4_LM_TOPK; k++) {
                dst[k] = npu_top[(size_t)b * Q4_LM_TOPK + k];
                if (dst[k].val < th) { th = dst[k].val; mi = k; }
            }
            if (run_cpu) {
                for (int t = 0; t < m->pool.nt; t++) {
                    for (int k = 0; k < Q4_LM_TOPK; k++) {
                        float v = cctx.top[t][b][k].val;
                        if (v > th) cpu_top48_insert(dst, &th, &mi, cctx.top[t][b][k].id, v);
                    }
                }
            }
            cpu_top48_sort_desc(dst, Q4_LM_TOPK);
            for (int k = 0; k < Q4_LM_TOPK; k++) {
                int32_t r = dst[k].id;
                if (r >= 0 && r < Q4_VOCAB) dst[k].id = perm[r];
            }
        }
    }
}
#endif

static void run_lm_head(q4_model_t *m, const float *x_final, float *logits_out) {
#ifdef Q4_HAS_HEXAGON_NPU
    if (m->npu.enabled && m->dense.lm_head_npu_split) {
        if (m->self_spec_draft && m->dense.lm_permuted && m->dense.lm_shortlist_n > 0 && m->dense.lm_perm) {
            run_shortlist_batch_top48(m, x_final, 1, m->last_top48);
            m->has_top48 = 1;
            return;
        }
        run_lm_head_top48_npu(m, x_final, 1);
        return;
    }
#endif
    m->has_top48 = 0;
    if (!logits_out) return;
    qmat_gemv_cpu(&m->pool, &m->lm_head, x_final, logits_out);
}

#ifdef Q4_HAS_HEXAGON_NPU
static int npu_submit_q6_argmax(npu_ctx_t *npu, const qmat_t *mat, const float *x) {
    if (!npu->enabled || !mat->w_va) return -1;
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)mat->in_dim * sizeof(float));
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)mat->in_dim * 4u, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q6_GEMV_ARGMAX;
    cmd.gemv.in_dim = (uint32_t)mat->in_dim;
    cmd.gemv.group_size = 64;
    cmd.gemv.n_mats = 1;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ mat->w_va, mat->s_va, mat->b_va, (uint32_t)mat->out_dim, Q4_NPU_IO_Y_OFF };
    npu_dq_submit(npu, &cmd, &txb, 1);
    return 0;
}

static int npu_finish_q6_argmax(npu_ctx_t *npu, int32_t *id1_out, int32_t *id2_out, float *v1_out, float *v2_out) {
    q4_npu_resp_t resp = npu_dq_wait(npu);
    if (resp.status != 0) return -2;
    const uint32_t *res = (const uint32_t *)(npu->io_buf + Q4_NPU_IO_Y_OFF);
    if (id1_out) *id1_out = (int32_t)res[0];
    if (id2_out) *id2_out = (int32_t)res[1];
    float f1, f2;
    memcpy(&f1, &res[2], 4);
    memcpy(&f2, &res[3], 4);
    if (v1_out) *v1_out = f1;
    if (v2_out) *v2_out = f2;
    return 0;
}

static int npu_run_q6_argmax(npu_ctx_t *npu, const qmat_t *mat, const float *x,
                             int32_t *id1_out, int32_t *id2_out, float *v1_out, float *v2_out) {
    if (mat->tile32_va) {
        if (!npu->enabled) return -1;
        memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)mat->in_dim * sizeof(float));
        struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)mat->in_dim * 4u, Q4_NPU_IO_X_OFF,
                                    Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.gemv.op         = Q4_OP_Q6_TILE32_DMA;
        cmd.gemv.in_dim     = (uint32_t)mat->in_dim;
        cmd.gemv.group_size = 64u | (2u << 8);
        cmd.gemv.n_mats     = 1;
        cmd.gemv.batch      = 1;
        cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
        cmd.gemv.mats[0]    = (q4_mat_desc_t){ mat->tile32_va, 0u, 0u, (uint32_t)(mat->out_dim & ~31), Q4_NPU_IO_Y_OFF };
        q4_npu_resp_t resp  = npu_dq_call(npu, &cmd, &txb, 1);
        if (resp.status != 0) return -2;
        const q4_top_ent_t *res = (const q4_top_ent_t *)(npu->io_buf + Q4_NPU_IO_Y_OFF);
        if (id1_out) *id1_out = res[0].id;
        if (id2_out) *id2_out = res[1].id;
        if (v1_out)  *v1_out  = res[0].val;
        if (v2_out)  *v2_out  = res[1].val;
        return 0;
    }
    if (npu_submit_q6_argmax(npu, mat, x) != 0) return -1;
    return npu_finish_q6_argmax(npu, id1_out, id2_out, v1_out, v2_out);
}

static int npu_submit_q6_top48_single(npu_ctx_t *npu, const qmat_t *mat, const float *x) {
    if (!npu->enabled || !mat->w_va) return -1;
    memcpy(npu->io_buf + Q4_NPU_IO_X_OFF, x, (size_t)mat->in_dim * sizeof(float));
    struct q4_dq_buffer txb = { (uint32_t)npu->io_fd, (uint32_t)mat->in_dim * 4u, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op         = mat->tile32_va ? Q4_OP_Q6_TILE32_DMA : Q4_OP_Q6_TOP48;
    cmd.gemv.in_dim     = (uint32_t)mat->in_dim;
    cmd.gemv.group_size = 64;
    cmd.gemv.n_mats     = 1;
    cmd.gemv.batch      = 1;
    cmd.gemv.x_off      = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0]    = (q4_mat_desc_t){ mat->tile32_va ? mat->tile32_va : mat->w_va,
                                           mat->tile32_va ? 0u : mat->s_va,
                                           mat->tile32_va ? 0u : mat->b_va,
                                           (uint32_t)(mat->tile32_va ? (mat->out_dim & ~31) : mat->out_dim),
                                           Q4_NPU_IO_Y_OFF };
    npu_dq_submit(npu, &cmd, &txb, 1);
    return 0;
}

static int npu_finish_q6_top48_single(npu_ctx_t *npu, q4_top_ent_t *out_top) {
    q4_npu_resp_t resp = npu_dq_wait(npu);
    if (resp.status != 0) return -2;
    memcpy(out_top, npu->io_buf + Q4_NPU_IO_Y_OFF, Q4_LM_TOPK * sizeof(q4_top_ent_t));
    cpu_top48_sort_desc(out_top, Q4_LM_TOPK);
    return 0;
}

static int npu_run_q6_top48_single(npu_ctx_t *npu, const qmat_t *mat, const float *x, q4_top_ent_t *out_top) {
    if (!out_top || npu_submit_q6_top48_single(npu, mat, x) != 0) return -1;
    return npu_finish_q6_top48_single(npu, out_top);
}
#endif

static void x_proxy_prefetch_start(q4_model_t *m, int l, const float *H_all, int B);
static void run_moe_mlp_batch_ex(q4_model_t *m, int l, const float *x_all, int B, float *out_all, const float *H_post_attn);
static void run_moe_mlp_batch(q4_model_t *m, int l, const float *x_all, int B, float *out_all);

/* Single-layer step helper for single-token decode & commit_p1 shadow loop passes.
 * la_mode: 0 = normal stock; 1 = commit_p1 pass 0 (write S_t^(0) into lp->pre_la_S[l], save pre_la_conv);
 *          2 = commit_p1 extra pass p>=1 (read-only on custom conv_in/S_in, skip state writeback). */
static void q4_run_layer_tok_ex(q4_model_t *m, int l, float *H, float *Hn, float *x_in,
                                float *y_sub, float *inj, int la_mode,
                                const float *shadow_conv, const q4_state_f16_t *shadow_S) {
    double td0 = now_s();
    double th0 = td0;
#ifdef Q4_HAS_HEXAGON_NPU
    if (l >= 1 && g_spec_p > 0 && m->npu.enabled && m->npu.dense_npu &&
        m->layers[l].attn_hc.down.w_va && m->layers[l].attn_hc.down.bits == 4 &&
        m->layers[l].attn_hc.up.w_va && m->layers[l].attn_hc.up.bits == 4 &&
        m->layers[l].attn_hc.inject.w_va) {
        /* Hide B=1 x_proxy router + QD=4 UFS prefetch at 0 ms inside NPU attn_hc shadow! */
        rmsnorm_0centered(H, m->layers[l].attn_hc.hc_norm, Q4_CD, Q4_D, Hn);
        npu_submit_hc_collapse(&m->npu, &m->layers[l].attn_hc, Hn, 1);
        if (!m->self_spec_draft) x_proxy_prefetch_start(m, l, H, 1);
        npu_finish_hc_collapse(&m->npu, x_in, inj);
    } else
#endif
    {
        hc_collapse(m, &m->layers[l].attn_hc, H, Hn, x_in, inj);
        if (l >= 1 && g_spec_p > 0 && !m->self_spec_draft) x_proxy_prefetch_start(m, l, H, 1);
    }
    m->p_hc_s += now_s() - th0;
    if (!m->layers[l].is_full_attn) {
        if (la_mode == 1) {
            (void)q4_gdn_sync_layer_to_host(m, l);
            memcpy(m->loop.pre_la_conv[l], m->state.la_conv[l], (size_t)3 * Q4_LA_QKV_DIM * sizeof(float));
            run_linear_attn_ex(m, l, x_in, y_sub, m->state.la_conv[l], m->state.la_S[l], m->loop.pre_la_S[l], 1);
        } else if (la_mode == 2) {
            run_linear_attn_ex(m, l, x_in, y_sub, shadow_conv, shadow_S, NULL, 0);
        } else {
            run_linear_attn(m, l, x_in, y_sub);
        }
    } else {
        run_full_attn(m, l, x_in, y_sub);
    }
    for (int s = 0; s < Q4_C; s++) {
        float w = inj[s];
        for (int d = 0; d < Q4_D; d++) H[s * Q4_D + d] += w * y_sub[d];
    }

    th0 = now_s();
    hc_collapse(m, &m->layers[l].mlp_hc, H, Hn, x_in, inj);
    m->p_hc_s += now_s() - th0;
    m->dense_compute_s += now_s() - td0;

    /* Unified B=1 MoE path: consumes x_proxy hits, folds shared_expert into NPU, LBA-sorted pure-IO + Tier-2->1 promotion! */
    run_moe_mlp_batch_ex(m, l, x_in, 1, y_sub, (la_mode == 0 && !m->self_spec_draft) ? H : NULL);

    for (int s = 0; s < Q4_C; s++) {
        float w = inj[s];
        for (int d = 0; d < Q4_D; d++) H[s * Q4_D + d] += w * y_sub[d];
    }
}

/* ---------------- Single Token Forward Pass ---------------- */
static void q4_forward_token_h(q4_model_t *m, int32_t tok, float *logits_out, float *H_out, int debug_trace) {
    m->has_top48 = 0;
    if (!m->self_spec_draft) {
        ec_step_reset_seen(&m->experts);
        /* Overlap Layer-1 Engram 16x80B UFS reads asynchronously behind Layer 0 compute! */
        ple_prefetch_start_batch(m, &tok, 1);
    }

    float e[Q4_D];
    lookup_embed(m, tok, e);

    float H[Q4_CD], Hn[Q4_CD], x_in[Q4_D], y_sub[Q4_D], inj[Q4_C];
    for (int s = 0; s < Q4_C; s++) memcpy(H + s * Q4_D, e, Q4_D * sizeof(float));

    const int use_loop = (m->loop.loaded && m->loop.mode != Q4_LOOP_OFF);
    if (!use_loop) {
        for (int l = 0; l < Q4_LAYERS; l++) {
            if (l == 1) run_ple_engram(m, tok, H);
            q4_run_layer_tok_ex(m, l, H, Hn, x_in, y_sub, inj, 0, NULL, NULL);
            if (!m->self_spec_draft) q4_df2_record_tap(m, l, H, NULL, NULL, 0, 1);
            if (debug_trace && (l == 0 || l == 1 || l == 3 || l == 39)) {
                fprintf(stderr, "  [trace L%02d] H[0..3]=%.4f %.4f %.4f %.4f\n",
                        l, H[0], H[1], H[2], H[3]);
            }
        }
    } else {
        q4_loop_t *lp = &m->loop;
        const int cs = lp->core_start, ce = lp->core_end;
        /* 1. Prelude (0..cs-1) */
        for (int l = 0; l < cs; l++) {
            if (l == 1) run_ple_engram(m, tok, H);
            q4_run_layer_tok_ex(m, l, H, Hn, x_in, y_sub, inj, 0, NULL, NULL);
        }
        float anchor[Q4_CD];
        memcpy(anchor, H, sizeof(anchor));

        /* 2. Core Pass 0 (cs..ce-1) with zero-copy DeltaNet S_t^(0) -> pre_la_S[l] */
        for (int l = cs; l < ce; l++) {
            q4_run_layer_tok_ex(m, l, H, Hn, x_in, y_sub, inj, 1, NULL, NULL);
        }

        float syn1 = q4_loop_syndrome_l27(H, lp->hc_count, lp->hidden_size);
        int run_extra = (lp->mode == Q4_LOOP_AUTO) ? (syn1 > lp->tau_p1) : 1;
        int max_passes = (lp->mode == Q4_LOOP_T2) ? 2 : lp->num_passes;
        int passes_done = 1;
        float syn2 = -1.0f;

        if (run_extra) {
            /* Snapshot Pass-0 QSA/KV current-token slots (4 x 1.3 KiB = 5.2 KiB on stack) */
            q4_loop_qsa_tok_snap_t p1_qsa[Q4LP_MAX_MIXERS];
            int n_qsa = 0;
            for (int l = cs; l < ce; l++) {
                if (m->layers[l].is_full_attn && n_qsa < Q4LP_MAX_MIXERS) {
                    q4_loop_qsa_snap_save(&m->state, m->layers[l].fa_idx, m->state.pos, &p1_qsa[n_qsa++]);
                }
            }

            float s_0[Q4_CD], s_prev[Q4_CD];
            memcpy(s_0, H, sizeof(s_0));
            memcpy(s_prev, H, sizeof(s_prev));

            for (int p = 1; p < max_passes; p++) {
                double ts0 = now_s();
                q4_loop_workspace_entry(&m->pool, lp, p, anchor, s_prev, H);
                lp->stat_sidecar_s += now_s() - ts0;
                for (int l = cs; l < ce; l++) {
                    if (lp->layer_to_mixer[l] >= 0) {
                        double tm0 = now_s();
                        q4_loop_mixer(&m->pool, lp, p, l, H, s_prev);
                        lp->stat_sidecar_s += now_s() - tm0;
                    }
                    q4_run_layer_tok_ex(m, l, H, Hn, x_in, y_sub, inj, 2,
                                        lp->pre_la_conv[l], m->state.la_S[l]);
                }
                memcpy(s_prev, H, sizeof(s_prev));
                passes_done = p + 1;
                if (lp->mode == Q4_LOOP_AUTO && p == 1) {
                    syn2 = q4_loop_syndrome_l27(H, lp->hc_count, lp->hidden_size);
                    if (syn2 <= lp->tau_p2) break;
                }
            }

            /* Restore Pass-0 QSA/KV token slots */
            for (int qi = 0; qi < n_qsa; qi++) {
                q4_loop_qsa_snap_restore(&m->state, &p1_qsa[qi]);
            }
            if (lp->loop_cd_omega > 0.0f) {
                q4_loop_apply_cd(lp, H, s_0, lp->loop_cd_omega);
            }
        }

        /* O(1) pointer swap: commit Pass-0 DeltaNet S_t^(0) into m->state.la_S[l] */
        for (int l = cs; l < ce; l++) {
            if (!m->layers[l].is_full_attn) {
                q4_state_f16_t *tmp = m->state.la_S[l];
                m->state.la_S[l] = lp->pre_la_S[l];
                lp->pre_la_S[l] = tmp;
                q4_gdn_mark_layer_host_dirty(m, l);
            }
        }

        lp->stat_tokens++;
        if (passes_done == 1) lp->stat_p1++;
        else if (passes_done == 2) lp->stat_p2++;
        else lp->stat_p3++;
        if (m->loop_syn_log) {
            fprintf(stderr, "  [LOOP pos=%d] T=%d syn1=%.6f syn2=%.6f\n",
                    m->state.pos, passes_done, syn1, syn2);
        }

        /* 3. Coda (ce..Q4_LAYERS-1) */
        for (int l = ce; l < Q4_LAYERS; l++) {
            q4_run_layer_tok_ex(m, l, H, Hn, x_in, y_sub, inj, 0, NULL, NULL);
        }
    }
    if (!m->self_spec_draft) io_pool_wait_copy();

    m->state.pos++;
    if (H_out) memcpy(H_out, H, Q4_CD * sizeof(float));

    if (logits_out
#ifdef Q4_HAS_HEXAGON_NPU
        || (m->self_spec_draft && m->npu.enabled && m->dense.lm_head_npu_split)
#endif
    ) {
        float x_final[Q4_D];
        hc_collapse(m, &m->final_hc, H, Hn, x_final, NULL);
        double tl0 = now_s();
        run_lm_head(m, x_final, logits_out);
        m->lm_head_s += now_s() - tl0;
    }
}

static void q4_forward_token(q4_model_t *m, int32_t tok, float *logits_out, int debug_trace) {
    q4_forward_token_h(m, tok, logits_out, NULL, debug_trace);
}

static int32_t argmax_f(const float *v, int n, float *best_val) {
    int32_t best = 0;
    float bv = v[0];
    for (int i = 1; i < n; i++) if (v[i] > bv) { bv = v[i]; best = i; }
    if (best_val) *best_val = bv;
    return best;
}

/* ---------------- Phase 3: "3 Acidan Dusun" (B=3 Parallel Universes at 1x UFS Expert Cost!) ---------------- */
#define Q4_COUNCIL_MAX_B           3
#define Q4_COUNCIL_MAX_DELTA_PAGES 64   /* up to +2,048 tokens/branch beyond shared_pos */
#define Q4_COUNCIL_MAX_DELTA_QSA   (Q4_COUNCIL_MAX_DELTA_PAGES * (Q4_KV_PAGE_TOKENS / Q4_QSA_BLOCK)) /* 512 blocks */

typedef struct {
    int      active;              /* 1 = initialized & ready */
    int      shared_pos;          /* immutable shared prefix length [0..shared_pos-1] */
    int      shared_base_pg;      /* shared_pos / Q4_KV_PAGE_TOKENS (pages < this are read-only in m->state.fa_pages!) */
    int      shared_qsa_blks;     /* shared_pos / Q4_QSA_BLOCK (blocks < this are read-only in m->state.qsa_bk_*) */
    uint64_t base_kvlog_epoch;    /* guards commit against session reset/switch */
    int      cdsp_gdn_active;     /* 1 = Branch 0 uses m->gdn_state_chunk, Branches 1..2 use gdn_chunks[1..2] ION */

    int      branch_pos[Q4_COUNCIL_MAX_B];
    int      branch_rope_delta[Q4_COUNCIL_MAX_B];
    int64_t  ple_prev1[Q4_COUNCIL_MAX_B];
    int64_t  ple_prev2[Q4_COUNCIL_MAX_B];
    float   *ple_conv_state[Q4_COUNCIL_MAX_B]; /* [9 * Q4_CD] = 288 KiB/branch */

#ifdef Q4_HAS_HEXAGON_NPU
    npu_chunk_t gdn_chunks[Q4_COUNCIL_MAX_B];  /* [1..2] owned 33 MiB ION; [0] unused (reuses m->gdn_state_chunk) */
#endif
    uint32_t gdn_inval_mask[Q4_COUNCIL_MAX_B]; /* bit g=1 -> CDSP L2 inval needed on first touch of (b, g) */
    int      cpu_la_owned;                     /* 1 = malloc owned, 0 = ION host pointer aliases */
    q4_state_f16_t *cpu_la_S[Q4_COUNCIL_MAX_B][Q4_LAYERS];
    float          *cpu_la_conv[Q4_COUNCIL_MAX_B][Q4_LAYERS];

    kv_page_t *delta_pages[Q4_COUNCIL_MAX_B][Q4_FA_NUM][Q4_COUNCIL_MAX_DELTA_PAGES];
    int8_t    *qsa_delta_q[Q4_COUNCIL_MAX_B][Q4_FA_NUM]; /* [Q4_COUNCIL_MAX_DELTA_QSA * Q4_QSA_HD] */
    float     *qsa_delta_s[Q4_COUNCIL_MAX_B][Q4_FA_NUM]; /* [Q4_COUNCIL_MAX_DELTA_QSA] */
    float      qsa_pending_k[Q4_COUNCIL_MAX_B][Q4_FA_NUM][Q4_QSA_BLOCK][Q4_QSA_HD];
    int        qsa_blk_pos3d[Q4_COUNCIL_MAX_B][Q4_FA_NUM][3];
} q4_council_state_t;

static inline const kv_page_t *q4_council_get_page(const q4_model_t *m, const q4_council_state_t *cs,
                                                   int b, int fi, int pg, kv_page_t *scratch) {
    if (pg < cs->shared_base_pg) return q4_kv_get_page(&m->state, fi, pg, scratch);
    int dp = pg - cs->shared_base_pg;
    if (dp < 0 || dp >= Q4_COUNCIL_MAX_DELTA_PAGES) return NULL;
    return cs->delta_pages[b][fi][dp];
}

static inline kv_page_t *q4_council_ensure_page(q4_council_state_t *cs, int b, int fi, int pg) {
    int dp = pg - cs->shared_base_pg;
    if (dp < 0 || dp >= Q4_COUNCIL_MAX_DELTA_PAGES) return NULL;
    if (!cs->delta_pages[b][fi][dp]) {
        cs->delta_pages[b][fi][dp] = (kv_page_t *)calloc(1, sizeof(kv_page_t));
    }
    return cs->delta_pages[b][fi][dp];
}

static inline void q4_council_qsa_push_key(const q4_model_t *m, q4_council_state_t *cs,
                                           int b, const layer_weights_t *lw, int fi, int pos, const float *raw_k) {
    int rp  = pos + cs->branch_rope_delta[b];
    int sub = pos & (Q4_QSA_BLOCK - 1);
    if (sub == 0) {
        cs->qsa_blk_pos3d[b][fi][0] = rp;
        cs->qsa_blk_pos3d[b][fi][1] = rp;
        cs->qsa_blk_pos3d[b][fi][2] = rp;
    }
    memcpy(cs->qsa_pending_k[b][fi][sub], raw_k, Q4_QSA_HD * sizeof(float));
    if (sub == Q4_QSA_BLOCK - 1) {
        float mean_k[Q4_QSA_HD], bk[Q4_QSA_HD];
        const float *k0 = cs->qsa_pending_k[b][fi][0];
        const float *k1 = cs->qsa_pending_k[b][fi][1];
        const float *k2 = cs->qsa_pending_k[b][fi][2];
        const float *k3 = cs->qsa_pending_k[b][fi][3];
        for (int d = 0; d < Q4_QSA_HD; d++) mean_k[d] = 0.25f * (k0[d] + k1[d] + k2[d] + k3[d]);
        rmsnorm_0centered(mean_k, lw->qsa_k_norm, Q4_QSA_HD, Q4_QSA_HD, bk);
        apply_partial_rope_3d(bk, cs->qsa_blk_pos3d[b][fi][0], cs->qsa_blk_pos3d[b][fi][1],
                              cs->qsa_blk_pos3d[b][fi][2], m->state.rope_inv_freq);
        int blk  = pos >> 2;
        int dblk = blk - cs->shared_qsa_blks;
        if (dblk >= 0 && dblk < Q4_COUNCIL_MAX_DELTA_QSA && cs->qsa_delta_q[b][fi] && cs->qsa_delta_s[b][fi]) {
            quantize_vec128_i8(bk, cs->qsa_delta_q[b][fi] + (size_t)dblk * Q4_QSA_HD, &cs->qsa_delta_s[b][fi][dblk]);
        }
    }
}

static inline int q4_council_qsa_get_blk(const q4_model_t *m, const q4_council_state_t *cs,
                                         int b, int fi, int blk, const int8_t **out_q, float *out_s) {
    if (blk < cs->shared_qsa_blks) {
        if (blk < 0 || blk >= m->state.qsa_bk_cap || !m->state.qsa_bk_q[fi] || !m->state.qsa_bk_s[fi]) return -1;
        *out_q = m->state.qsa_bk_q[fi] + (size_t)blk * Q4_QSA_HD;
        *out_s = m->state.qsa_bk_s[fi][blk];
        return 0;
    }
    int dblk = blk - cs->shared_qsa_blks;
    if (dblk < 0 || dblk >= Q4_COUNCIL_MAX_DELTA_QSA || !cs->qsa_delta_q[b][fi] || !cs->qsa_delta_s[b][fi]) return -1;
    *out_q = cs->qsa_delta_q[b][fi] + (size_t)dblk * Q4_QSA_HD;
    *out_s = cs->qsa_delta_s[b][fi][dblk];
    return 0;
}

static void q4_council_free(q4_model_t *m, q4_council_state_t *cs) {
    if (!cs || !cs->active) return;
#ifdef Q4_HAS_HEXAGON_NPU
    for (int b = 1; b < Q4_COUNCIL_MAX_B; b++) {
        if (m && m->npu.enabled && cs->gdn_chunks[b].dsp_va) {
            (void)npu_unmap_chunk(&m->npu, cs->gdn_chunks[b].dsp_va);
        }
    }
    if (m && cs->cdsp_gdn_active) {
        /* Re-arm host->CDSP upload so uncommitted Council Branch 0 never leaks into m->state! */
        q4_gdn_mark_host_dirty(m);
    }
#endif
    if (cs->cpu_la_owned) {
        for (int b = 0; b < Q4_COUNCIL_MAX_B; b++) {
            for (int l = 0; l < Q4_LAYERS; l++) {
                free(cs->cpu_la_S[b][l]);
                free(cs->cpu_la_conv[b][l]);
            }
        }
    }
    for (int b = 0; b < Q4_COUNCIL_MAX_B; b++) {
        free(cs->ple_conv_state[b]);
        for (int fi = 0; fi < Q4_FA_NUM; fi++) {
            for (int dp = 0; dp < Q4_COUNCIL_MAX_DELTA_PAGES; dp++) {
                free(cs->delta_pages[b][fi][dp]);
            }
            free(cs->qsa_delta_q[b][fi]);
            free(cs->qsa_delta_s[b][fi]);
        }
    }
    memset(cs, 0, sizeof(*cs));
}

static int q4_council_init(q4_model_t *m, q4_council_state_t *cs) {
    if (!m || !cs) return -1;
    if (cs->active) q4_council_free(m, cs);
    memset(cs, 0, sizeof(*cs));

    long avail_mb = get_mem_avail_mb();
    if (avail_mb > 0L && avail_mb < 900L) {
        HEXA_LOG("[COUNCIL] Init refused: MemAvailable=%ld MB < 900 MB safety floor", avail_mb);
        return -2;
    }

    /* Flush live CDSP GDN state into Host m->state so m->state remains an untouched shared_pos checkpoint! */
    if (q4_gdn_sync_to_host(m) != 0) return -3;

    cs->active           = 1;
    cs->shared_pos       = m->state.pos;
    cs->shared_base_pg   = m->state.pos / Q4_KV_PAGE_TOKENS;
    cs->shared_qsa_blks  = m->state.pos / Q4_QSA_BLOCK;
    cs->base_kvlog_epoch = m->state.kvlog_epoch;

    const int has_partial_pg = (cs->shared_pos & (Q4_KV_PAGE_TOKENS - 1)) != 0;
    kv_page_t tmp_pg;
    for (int b = 0; b < Q4_COUNCIL_MAX_B; b++) {
        cs->branch_pos[b]        = m->state.pos;
        cs->branch_rope_delta[b] = m->state.rope_delta;
        cs->ple_prev1[b]         = m->state.ple_prev1;
        cs->ple_prev2[b]         = m->state.ple_prev2;
        cs->ple_conv_state[b]    = (float *)malloc(9u * Q4_CD * sizeof(float));
        if (!cs->ple_conv_state[b]) { q4_council_free(m, cs); return -4; }
        if (m->state.ple_conv_state) {
            memcpy(cs->ple_conv_state[b], m->state.ple_conv_state, 9u * Q4_CD * sizeof(float));
        } else {
            memset(cs->ple_conv_state[b], 0, 9u * Q4_CD * sizeof(float));
        }
        memcpy(cs->qsa_pending_k[b], m->state.qsa_pending_k, sizeof(m->state.qsa_pending_k));
        memcpy(cs->qsa_blk_pos3d[b], m->state.qsa_blk_pos3d, sizeof(m->state.qsa_blk_pos3d));
        for (int fi = 0; fi < Q4_FA_NUM; fi++) {
            cs->qsa_delta_q[b][fi] = (int8_t *)calloc((size_t)Q4_COUNCIL_MAX_DELTA_QSA * Q4_QSA_HD, 1u);
            cs->qsa_delta_s[b][fi] = (float  *)calloc((size_t)Q4_COUNCIL_MAX_DELTA_QSA, sizeof(float));
            if (!cs->qsa_delta_q[b][fi] || !cs->qsa_delta_s[b][fi]) { q4_council_free(m, cs); return -4; }
            if (has_partial_pg) {
                cs->delta_pages[b][fi][0] = (kv_page_t *)calloc(1, sizeof(kv_page_t));
                if (!cs->delta_pages[b][fi][0]) { q4_council_free(m, cs); return -4; }
                const kv_page_t *src = q4_kv_get_page(&m->state, fi, cs->shared_base_pg, &tmp_pg);
                if (src) memcpy(cs->delta_pages[b][fi][0], src, sizeof(kv_page_t));
            }
        }
    }

#ifdef Q4_HAS_HEXAGON_NPU
    if (m->gdn_cdsp_enabled && m->npu.enabled && m->gdn_state_chunk.host && m->gdn_state_chunk.dsp_va) {
        const size_t state_sz = (((size_t)Q4_GDN_LAYERS * Q4_GDN_STATE_STRIDE) + 0xfffffull) & ~0xfffffull;
        if (npu_map_chunk(&m->npu, state_sz, &cs->gdn_chunks[1]) == 0 &&
            npu_map_chunk(&m->npu, state_sz, &cs->gdn_chunks[2]) == 0) {
            /* Populate Branch 0 ION chunk directly from clean Host m->state, then clone to Branches 1 & 2 */
            for (int l = 0; l < Q4_LAYERS; l++) {
                int g = m->gdn_idx[l];
                if (g < 0 || g >= (int)Q4_GDN_LAYERS) continue;
                size_t off = (size_t)g * Q4_GDN_STATE_STRIDE;
                if (m->state.la_S[l]) {
                    memcpy(m->gdn_state_chunk.host + off, m->state.la_S[l], Q4_GDN_S_BYTES);
                } else {
                    memset(m->gdn_state_chunk.host + off, 0, Q4_GDN_S_BYTES);
                }
                if (m->state.la_conv[l]) {
                    memcpy(m->gdn_state_chunk.host + off + Q4_GDN_S_BYTES, m->state.la_conv[l], Q4_GDN_CONV_BYTES);
                } else {
                    memset(m->gdn_state_chunk.host + off + Q4_GDN_S_BYTES, 0, Q4_GDN_CONV_BYTES);
                }
            }
            const size_t active_bytes = (size_t)Q4_GDN_LAYERS * Q4_GDN_STATE_STRIDE;
            memcpy(cs->gdn_chunks[1].host, m->gdn_state_chunk.host, active_bytes);
            memcpy(cs->gdn_chunks[2].host, m->gdn_state_chunk.host, active_bytes);
            npu_flush_chunk_to_dsp(&m->npu, &m->gdn_state_chunk);
            npu_flush_chunk_to_dsp(&m->npu, &cs->gdn_chunks[1]);
            npu_flush_chunk_to_dsp(&m->npu, &cs->gdn_chunks[2]);

            cs->cdsp_gdn_active = 1;
            cs->cpu_la_owned    = 0;
            for (int b = 0; b < Q4_COUNCIL_MAX_B; b++) {
                cs->gdn_inval_mask[b] = 0x3fffffffu;
                uint8_t *base = (b == 0) ? m->gdn_state_chunk.host : cs->gdn_chunks[b].host;
                for (int l = 0; l < Q4_LAYERS; l++) {
                    int g = m->gdn_idx[l];
                    if (g < 0 || g >= (int)Q4_GDN_LAYERS) continue;
                    size_t off = (size_t)g * Q4_GDN_STATE_STRIDE;
                    cs->cpu_la_S[b][l]    = (q4_state_f16_t *)(base + off);
                    cs->cpu_la_conv[b][l] = (float *)(base + off + Q4_GDN_S_BYTES);
                }
            }
            /* Branch 0 borrows m->gdn_state_chunk; mark m->state dirty so abort restores cleanly! */
            q4_gdn_mark_host_dirty(m);
            HEXA_LOG("[COUNCIL] Initialized B=3 CDSP-GDN (shared_pos=%d, +66 MiB ION, MemAvail=%ld MB)",
                     cs->shared_pos, get_mem_avail_mb());
            return 0;
        }
        if (cs->gdn_chunks[1].dsp_va) { (void)npu_unmap_chunk(&m->npu, cs->gdn_chunks[1].dsp_va); memset(&cs->gdn_chunks[1], 0, sizeof(cs->gdn_chunks[1])); }
        if (cs->gdn_chunks[2].dsp_va) { (void)npu_unmap_chunk(&m->npu, cs->gdn_chunks[2].dsp_va); memset(&cs->gdn_chunks[2], 0, sizeof(cs->gdn_chunks[2])); }
    }
#endif

    /* Host-RAM GDN fallback (x86_64 host, --no-npu, or ION map pressure) */
    cs->cdsp_gdn_active = 0;
    cs->cpu_la_owned    = 1;
    const size_t s_bytes = (size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK * sizeof(q4_state_f16_t);
    const size_t c_bytes = (size_t)3u * Q4_LA_QKV_DIM * sizeof(float);
    for (int b = 0; b < Q4_COUNCIL_MAX_B; b++) {
        for (int l = 0; l < Q4_LAYERS; l++) {
            if (m->layers[l].is_full_attn) continue;
            cs->cpu_la_S[b][l]    = (q4_state_f16_t *)malloc(s_bytes);
            cs->cpu_la_conv[b][l] = (float *)malloc(c_bytes);
            if (!cs->cpu_la_S[b][l] || !cs->cpu_la_conv[b][l]) { q4_council_free(m, cs); return -5; }
            if (m->state.la_S[l]) memcpy(cs->cpu_la_S[b][l], m->state.la_S[l], s_bytes);
            else memset(cs->cpu_la_S[b][l], 0, s_bytes);
            if (m->state.la_conv[l]) memcpy(cs->cpu_la_conv[b][l], m->state.la_conv[l], c_bytes);
            else memset(cs->cpu_la_conv[b][l], 0, c_bytes);
        }
    }
    HEXA_LOG("[COUNCIL] Initialized B=3 Host-GDN fallback (shared_pos=%d, MemAvail=%ld MB)",
             cs->shared_pos, get_mem_avail_mb());
    return 0;
}

static int q4_council_commit(q4_model_t *m, q4_council_state_t *cs, int chosen_branch) {
    if (!m || !cs || !cs->active || chosen_branch < 0 || chosen_branch >= Q4_COUNCIL_MAX_B) return -1;
    if (cs->base_kvlog_epoch != m->state.kvlog_epoch || m->state.pos != cs->shared_pos) {
        HEXA_LOG("[COUNCIL] Commit rejected: stale session state (pos %d != shared %d)", m->state.pos, cs->shared_pos);
        q4_council_free(m, cs);
        return -2;
    }

    /* 1. Commit GDN state of chosen_branch -> m->state.la_S/la_conv */
#ifdef Q4_HAS_HEXAGON_NPU
    if (cs->cdsp_gdn_active && m->npu.enabled) {
        const npu_chunk_t *src_chk = (chosen_branch == 0) ? &m->gdn_state_chunk : &cs->gdn_chunks[chosen_branch];
        const int was_idle = (m->npu.last_pwr_mode == (int)Q4_PWR_IDLE);
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.q4_gdn.op           = Q4_OP_Q4_GDN_STEP;
        cmd.q4_gdn.batch        = 0u;
        cmd.q4_gdn.flags        = Q4_GDN_F_SYNC_ONLY;
        cmd.q4_gdn.s_in_va      = src_chk->dsp_va;
        cmd.q4_gdn.state_fd     = (uint32_t)src_chk->fd;
        cmd.q4_gdn.state_fd_off = 0u;
        cmd.q4_gdn.state_fd_sz  = Q4_GDN_LAYERS * Q4_GDN_STATE_STRIDE;
        q4_npu_resp_t resp = npu_dq_call(&m->npu, &cmd, NULL, 0);
        if (was_idle) (void)npu_set_power_mode(&m->npu, Q4_PWR_IDLE);
        if (resp.status != 0) { q4_council_free(m, cs); return -3; }
        for (int l = 0; l < Q4_LAYERS; l++) {
            int g = m->gdn_idx[l];
            if (g < 0 || g >= (int)Q4_GDN_LAYERS) continue;
            size_t off = (size_t)g * Q4_GDN_STATE_STRIDE;
            if (m->state.la_S[l])    memcpy(m->state.la_S[l],    src_chk->host + off,                  Q4_GDN_S_BYTES);
            if (m->state.la_conv[l]) memcpy(m->state.la_conv[l], src_chk->host + off + Q4_GDN_S_BYTES, Q4_GDN_CONV_BYTES);
        }
    } else
#endif
    {
        const size_t s_bytes = (size_t)Q4_LA_HV * Q4_LA_DV * Q4_LA_DK * sizeof(q4_state_f16_t);
        const size_t c_bytes = (size_t)3u * Q4_LA_QKV_DIM * sizeof(float);
        for (int l = 0; l < Q4_LAYERS; l++) {
            if (m->layers[l].is_full_attn) continue;
            if (m->state.la_S[l] && cs->cpu_la_S[chosen_branch][l])
                memcpy(m->state.la_S[l], cs->cpu_la_S[chosen_branch][l], s_bytes);
            if (m->state.la_conv[l] && cs->cpu_la_conv[chosen_branch][l])
                memcpy(m->state.la_conv[l], cs->cpu_la_conv[chosen_branch][l], c_bytes);
        }
    }

    /* 2. Commit PLE Engram state */
    m->state.ple_prev1 = cs->ple_prev1[chosen_branch];
    m->state.ple_prev2 = cs->ple_prev2[chosen_branch];
    if (m->state.ple_conv_state && cs->ple_conv_state[chosen_branch]) {
        memcpy(m->state.ple_conv_state, cs->ple_conv_state[chosen_branch], 9u * Q4_CD * sizeof(float));
    }

    /* 3. Commit FA delta KV pages (MFlashKV / kvswap / RAM agnostic via q4_kv_ensure_page!) */
    int final_pos = cs->branch_pos[chosen_branch];
    if (final_pos > m->state.max_seq) final_pos = m->state.max_seq;
    int final_pg_cnt = (final_pos > 0) ? ((final_pos - 1) / Q4_KV_PAGE_TOKENS + 1) : 0;
    int n_dp = final_pg_cnt - cs->shared_base_pg;
    if (n_dp > Q4_COUNCIL_MAX_DELTA_PAGES) n_dp = Q4_COUNCIL_MAX_DELTA_PAGES;
    for (int fi = 0; fi < Q4_FA_NUM; fi++) {
        for (int dp = 0; dp < n_dp; dp++) {
            if (!cs->delta_pages[chosen_branch][fi][dp]) continue;
            kv_page_t *dst = q4_kv_ensure_page(&m->state, fi, cs->shared_base_pg + dp);
            if (dst) memcpy(dst, cs->delta_pages[chosen_branch][fi][dp], sizeof(kv_page_t));
        }
    }

    /* 4. Commit QSA delta blocks + pending 4-tok accumulator */
    int final_blks = final_pos / Q4_QSA_BLOCK;
    int n_dblk = final_blks - cs->shared_qsa_blks;
    if (n_dblk > Q4_COUNCIL_MAX_DELTA_QSA) n_dblk = Q4_COUNCIL_MAX_DELTA_QSA;
    if (n_dblk > 0) {
        q4_qsa_ensure_cap(&m->state, final_blks);
        if (m->state.qsa_bk_cap >= final_blks) {
            for (int fi = 0; fi < Q4_FA_NUM; fi++) {
                if (m->state.qsa_bk_q[fi] && cs->qsa_delta_q[chosen_branch][fi]) {
                    memcpy(m->state.qsa_bk_q[fi] + (size_t)cs->shared_qsa_blks * Q4_QSA_HD,
                           cs->qsa_delta_q[chosen_branch][fi], (size_t)n_dblk * Q4_QSA_HD);
                }
                if (m->state.qsa_bk_s[fi] && cs->qsa_delta_s[chosen_branch][fi]) {
                    memcpy(m->state.qsa_bk_s[fi] + (size_t)cs->shared_qsa_blks,
                           cs->qsa_delta_s[chosen_branch][fi], (size_t)n_dblk * sizeof(float));
                }
            }
        }
    }
    memcpy(m->state.qsa_pending_k, cs->qsa_pending_k[chosen_branch], sizeof(m->state.qsa_pending_k));
    memcpy(m->state.qsa_blk_pos3d, cs->qsa_blk_pos3d[chosen_branch], sizeof(m->state.qsa_blk_pos3d));

    /* 5. Advance live pos & epoch, free Council buffers (0 re-prefill!) */
    m->state.pos              = final_pos;
    m->state.rope_delta       = cs->branch_rope_delta[chosen_branch];
    m->state.kvlog_epoch      = q4_new_kvlog_epoch();
    m->state.kvlog_synced_pos = 0;
    q4_gdn_mark_host_dirty(m);
    q4_council_free(m, cs);
    HEXA_LOG("[COUNCIL] Committed branch %d -> live pos=%d (0 re-prefill!)", chosen_branch, m->state.pos);
    return 0;
}

/* Multi-branch Fused CDSP GDN step (Q4_GDN_F_MULTI_BRANCH):
 * Stage 1 (la_qkv+la_z) and Stage 4 (la_out) run as ONE shared B=1..3 Tile32 DMA GEMM;
 * Stage 2c runs B independent branch-isolated HVX DeltaNet updates in CDSP L2! */
static int q4_gdn_run_council_cdsp(q4_model_t *m, q4_council_state_t *cs, int l,
                                   const int *branch_ids, int B, const float *x_all, float *out_all, int skip_out_proj) {
#ifdef Q4_HAS_HEXAGON_NPU
    if (!m || !cs || !cs->active || !cs->cdsp_gdn_active || !m->npu.enabled ||
        !branch_ids || B < 1 || B > Q4_COUNCIL_MAX_B || l < 0 || l >= Q4_LAYERS) return -1;
    int g = m->gdn_idx[l];
    if (g < 0 || g >= (int)Q4_GDN_LAYERS) return -1;
    const layer_weights_t *lw = &m->layers[l];
    if (!lw->la_qkv.tile32_va || !lw->la_z.tile32_va || (!skip_out_proj && !lw->la_out.tile32_va)) return -1;

    float ab[Q4_COUNCIL_MAX_B][Q4_GDN_AB_DIM];
    for (int t = 0; t < B; t++) {
        const float *xt = x_all + (size_t)t * Q4_D;
        xq_cpu_t xq;
#if defined(Q4_HAS_ARM_DOT)
        quantize_x_cpu(xt, Q4_D, 64, &xq);
#endif
        gemv_ctx_t ca = { &lw->la_a, xt, &xq, ab[t] };
        gemv_ctx_t cb = { &lw->la_b, xt, &xq, ab[t] + Q4_LA_HV };
        gemv_q8_slice(0, 1, &ca);
        gemv_q8_slice(0, 1, &cb);
    }

    const size_t x_bytes  = (size_t)B * Q4_D * sizeof(float);
    const size_t ab_bytes = (size_t)B * Q4_GDN_AB_DIM * sizeof(float);
    const uint32_t x_off  = Q4_NPU_IO_X_OFF;
    const uint32_t ab_off = (uint32_t)x_bytes;
    memcpy(m->npu.io_buf + x_off,  x_all, x_bytes);
    memcpy(m->npu.io_buf + ab_off, ab,    ab_bytes);

    struct q4_dq_buffer txb = {
        (uint32_t)m->npu.io_fd, (uint32_t)(ab_off + ab_bytes), 0u,
        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}
    };

    const uint32_t bit = 1u << (uint32_t)g;
    const uint32_t layer_off = (uint32_t)((size_t)g * Q4_GDN_STATE_STRIDE);
    uint32_t inval_mask = 0u;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.q4_gdn.op          = Q4_OP_Q4_GDN_STEP;
    cmd.q4_gdn.batch       = (uint32_t)B;
    cmd.q4_gdn.x_off       = x_off;
    cmd.q4_gdn.ab_off      = ab_off;
    cmd.q4_gdn.y_off       = Q4_NPU_IO_Y_OFF;
    cmd.q4_gdn.scratch_off = 0u;
    cmd.q4_gdn.qkv_va      = lw->la_qkv.tile32_va;
    cmd.q4_gdn.z_va        = lw->la_z.tile32_va;
    cmd.q4_gdn.out_va      = skip_out_proj ? 0u : lw->la_out.tile32_va;
    cmd.q4_gdn.const_va    = m->gdn_const_chunk.dsp_va + (uint32_t)((size_t)g * Q4_GDN_CONST_STRIDE);
    for (int t = 0; t < B; t++) {
        int bid = branch_ids[t];
        if (bid < 0 || bid >= Q4_COUNCIL_MAX_B) return -2;
        uint32_t base_va = (bid == 0) ? m->gdn_state_chunk.dsp_va : cs->gdn_chunks[bid].dsp_va;
        if (!base_va) return -2;
        cmd.q4_gdn.branch_state_va[t] = base_va + layer_off;
        if (cs->gdn_inval_mask[bid] & bit) inval_mask |= (1u << (uint32_t)t);
    }
    cmd.q4_gdn.flags       = Q4_GDN_F_MULTI_BRANCH |
                             (skip_out_proj ? Q4_GDN_F_SKIP_OUT_PROJ : 0u) |
                             (inval_mask ? Q4_GDN_F_INVAL_STATE : 0u);
    cmd.q4_gdn.active_mask = inval_mask;

    q4_npu_resp_t resp = npu_dq_call(&m->npu, &cmd, &txb, 1);
    if (resp.status != 0) return -3;

    const size_t out_bytes = (size_t)B * (size_t)(skip_out_proj ? Q4_LA_Z_DIM : Q4_D) * sizeof(float);
    memcpy(out_all, m->npu.io_buf + Q4_NPU_IO_Y_OFF, out_bytes);
    for (int t = 0; t < B; t++) {
        cs->gdn_inval_mask[branch_ids[t]] &= ~bit;
    }
    return 0;
#else
    (void)m; (void)cs; (void)l; (void)branch_ids; (void)B; (void)x_all; (void)out_all; (void)skip_out_proj;
    return -1;
#endif
}

#include "qwen4_batch.h"
#include "qwen4_vision.h"
#include "qwen4_mtp.h"
#include "qwen4_dflash2.h"
#include "qwen4_serve.h"

/* ---------------- DFlash-2 Host Integration ---------------- */
typedef struct {
    q4_df2_t   *df;
    cpu_pool_t *pool;
} q4_df2_cb_ctx_t;

static void q4_df2_on_taps_cb(void *ud, const float *taps, int n_rows, int pos0) {
    q4_df2_cb_ctx_t *c = (q4_df2_cb_ctx_t *)ud;
    if (!c || !c->df || !c->df->enabled) return;
    double t0 = now_s();
    q4_df2_update_context(c->df, c->pool, taps, n_rows, pos0);
    c->df->ctx_s += now_s() - t0;
}

static void q4_df2_attach_model(q4_model_t *m, q4_df2_t *df, q4_df2_cb_ctx_t *cb_ctx) {
    for (int l = 0; l < Q4_LAYERS; l++) m->df2_tap_slot[l] = -1;
    if (!df || !df->enabled) {
        m->df2_n_taps = 0;
        m->df2_on_taps = NULL;
        m->df2_cb_ud = NULL;
        return;
    }
    m->df2_n_taps = df->n_taps;
    for (int i = 0; i < df->n_taps; i++) {
        int l = df->taps[i];
        if (l >= 0 && l < Q4_LAYERS) m->df2_tap_slot[l] = (int8_t)i;
    }
    m->df2_tap_cap = Q4_DF2_MAX_BLOCK;
    m->df2_tap_buf = (float *)calloc((size_t)m->df2_tap_cap * df->n_taps * Q4_D, sizeof(float));
    cb_ctx->df = df;
    cb_ctx->pool = &m->pool;
    m->df2_on_taps = q4_df2_on_taps_cb;
    m->df2_cb_ud   = cb_ctx;
}

static void q4_df2_detach_model(q4_model_t *m) {
    free(m->df2_tap_buf);
    m->df2_tap_buf = NULL;
    m->df2_tap_cap = 0;
    m->df2_n_taps  = 0;
    m->df2_on_taps = NULL;
    m->df2_cb_ud   = NULL;
}

static int df2_speculative_step_greedy(q4_model_t *m, q4_df2_t *df, q4_mtp_snaps_t *snaps,
                                       q4_sam_t *sam, int *sam_pending, int32_t *sam_drafts,
                                       int32_t *cur_tok, int32_t *out_toks, float *verify_logits,
                                       double *verify_s_acc) {
    int max_k = df->max_k;
    if (max_k > snaps->n_snaps) max_k = snaps->n_snaps;
    if (max_k > Q4_DF2_MAX_BLOCK - 1) max_k = Q4_DF2_MAX_BLOCK - 1;
    if (max_k < 1) max_k = 1;

    int32_t drafts[Q4_DF2_MAX_BLOCK];
    int K = 0;
    int used_sam = 0;

    if (sam && sam->enabled && *sam_pending > 0) {
        K = *sam_pending;
        if (K > snaps->n_snaps) K = snaps->n_snaps;
        for (int i = 0; i < K; i++) drafts[i] = sam_drafts[i];
        *sam_pending = 0;
        used_sam = 1;
    } else {
        /* 1. Build block embeddings: [cur_tok, MASK, ..., MASK] (B = max_k + 1) */
        double td0 = now_s();
        const int B_df = max_k + 1;
        float emb_in[Q4_DF2_MAX_BLOCK * Q4_D];
        lookup_embed(m, *cur_tok, emb_in);
        lookup_embed(m, df->mask_token, emb_in + Q4_D);
        for (int b = 2; b < B_df; b++) {
            memcpy(emb_in + (size_t)b * Q4_D, emb_in + Q4_D, Q4_D * sizeof(float));
        }

        float norm_out[Q4_DF2_MAX_BLOCK * Q4_D];
        q4_df2_forward_block(df, &m->pool, emb_in, B_df, m->state.pos, norm_out);
        double th0 = now_s();
        df->draft_s += th0 - td0;

        /* 2. Score all max_k draft positions in ONE Dual-Chip 65K shortlist call */
        q4_top_ent_t top_out[Q4_DF2_MAX_BLOCK][Q4_LM_TOPK];
#ifdef Q4_HAS_HEXAGON_NPU
        run_shortlist_batch_top48(m, norm_out, max_k, top_out);
#else
        for (int d = 0; d < max_k; d++) {
            qmat_gemv_cpu(&m->pool, &m->lm_head, norm_out + (size_t)d * Q4_D, verify_logits);
            int32_t best_id = 0;
            float best_v = verify_logits[0];
            for (int v = 1; v < Q4_VOCAB; v++) {
                if (verify_logits[v] > best_v) { best_v = verify_logits[v]; best_id = v; }
            }
            top_out[d][0].id = best_id;
            top_out[d][0].val = best_v;
            for (int k = 1; k < Q4_LM_TOPK; k++) { top_out[d][k].id = -1; top_out[d][k].val = -1e30f; }
        }
#endif
        df->head_s += now_s() - th0;

        for (int d = 0; d < max_k; d++) {
            int32_t tok = top_out[d][0].id;
            float max_v = top_out[d][0].val;
            float sum_e = 0.0f;
            for (int k = 0; k < Q4_LM_TOPK; k++) {
                if (top_out[d][k].id >= 0) sum_e += expf(top_out[d][k].val - max_v);
            }
            float prob = (sum_e > 0.0f) ? (1.0f / sum_e) : 1.0f;
            if (d >= 1 && df->conf_thresh > 0.0f && prob < df->conf_thresh) break;
            drafts[K++] = tok;
            if (tok == Q4_TOK_EOS || tok == Q4_TOK_IM_END) break;
        }
        if (K == 0) drafts[K++] = top_out[0][0].id;
    }

    /* 3. Target model batched verify: [cur_tok, drafts[0..K-1]] (B = K + 1) */
    double tv0 = now_s();
    int32_t vtoks[Q4_DF2_MAX_BLOCK];
    vtoks[0] = *cur_tok;
    for (int k = 0; k < K; k++) vtoks[k + 1] = drafts[k];

    int start_pos = m->state.pos;
    q4_forward_batch(m, vtoks, K + 1, verify_logits, 1, NULL, snaps);

    /* 4. Exact lossless greedy verification */
    int accepted = 0;
    int32_t bonus_tok = 0;
    for (int k = 0; k < K; k++) {
        int32_t target_tok = q4_model_argmax(m, k, verify_logits + (size_t)k * Q4_VOCAB, NULL);
        if (!used_sam) df->pos_drafted[k]++;
        if (target_tok == drafts[k]) {
            if (!used_sam) df->pos_accepted[k]++;
            out_toks[accepted++] = drafts[k];
        } else {
            bonus_tok = target_tok;
            break;
        }
    }
    if (accepted == K) {
        bonus_tok = q4_model_argmax(m, K, verify_logits + (size_t)K * Q4_VOCAB, NULL);
    }
    out_toks[accepted] = bonus_tok;
    int n_emitted = accepted + 1;

    if (accepted < K) {
        q4_mtp_restore_snap(&m->state, m->layers, &m->pool, snaps, accepted, start_pos + accepted + 1);
        q4_gdn_mark_host_dirty(m);
    }
    if (verify_s_acc) *verify_s_acc += now_s() - tv0;

    /* 5. Commit ONLY accepted+1 target taps to DFlash-2 sliding KV ring (zero rollback!) */
    double tc0 = now_s();
    q4_df2_update_context(df, &m->pool, m->df2_tap_buf, n_emitted, start_pos);
    df->ctx_s += now_s() - tc0;

    if (sam && sam->enabled) {
        if (used_sam) q4_sam_feedback(sam, K, accepted);
        q4_sam_push_batch(sam, out_toks, n_emitted);
        if (bonus_tok != Q4_TOK_EOS && bonus_tok != Q4_TOK_IM_END) {
            *sam_pending = q4_sam_draft(sam, sam_drafts, snaps->n_snaps);
        }
    }

    if (!used_sam) {
        df->rounds++;
        df->total_drafted  += K;
        df->total_accepted += accepted;
    }
    *cur_tok = bonus_tok;
    return n_emitted;
}

#ifndef HEXA_JNI_LIB
int main(int argc, char **argv) {
    const char *dir = "./packed";
    const char *dense_name = "qwen4_dense.bin";
    const char *prompt = "The capital of France is";
    const char *prompt_file = NULL;
    char *prompt_file_buf = NULL;
    const char *kv_dir_arg = NULL;
    int prefill_only = 0;
    int kv_save_flag = 0;
    int n_gen = 12;
#if defined(Q4_LINUX_NPU)
    int auto_pin = 1, nthreads = -1;
#else
    int nthreads = 8;
#endif
    int cache_mb = 1024;
#ifdef __ANDROID__
    int t2_mb = 1024;
#else
    int t2_mb = 4096;
#endif
    int max_seq = 65536;
    int use_npu = 0;
    int npu_moe_only = 0;
    int chat_mode = 0;
    int think_mode = 0;
    const char *loop_path = NULL;
    const char *loop_mode_str = NULL;
    int loop_tail_w = 1;
    float loop_tau1_ov = -1.0f, loop_tau2_ov = -1.0f, loop_omega_ov = -1.0f;
    int loop_syn_log = 0;
    int serve_port = 0;
    const char *serve_bind = "127.0.0.1";
    int serve_preload = 0;
    int serve_idle_unload = 300;
    int prefill_bench = 0;
    int needle_bench = 0;
    int needle_pos = 128;
    int mtp_k = 0;
    int mtp_user = 0;
    int sam_only_cli = 0;
    const char *df2_path = NULL;
    int df2_k = 3;
    float df2_conf = 0.35f;
    int npu_hc = 1;
    int npu_gemm_out = 1;
    float mtp_margin = 0.40f;
    float k2_m1 = -1.0f, k2_m2 = -1.0f;
    float k3_m1 = -1.0f, k3_m3 = -1.0f;
    int mtp_thr_user = 0;
    int kvswap_test_pages = 0;
    {
        const char *ev_kvp = getenv("Q4_KV_POOL_MB");
        if (ev_kvp) g_kv_pool_mb = atoi(ev_kvp);
    }
    int verify_q6s = 0;
    const char *vision_name = "qwen4_vision.bin";
    const char *image_rgb_path = NULL;
    const char *verify_vis_rgb = NULL;
    const char *verify_vis_emb = NULL;
    int raw_ids[64], n_raw_ids = 0;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
        else if (strcmp(argv[i], "--dense") == 0 && i + 1 < argc) dense_name = argv[++i];
        else if (strcmp(argv[i], "--embed") == 0 && i + 1 < argc) g_embed_name = argv[++i];
        else if (strcmp(argv[i], "--engram") == 0 && i + 1 < argc) g_engram_name = argv[++i];
        else if (strcmp(argv[i], "--vision") == 0 && i + 1 < argc) vision_name = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--image-rgb") == 0 && i + 1 < argc) image_rgb_path = argv[++i];
        else if (strcmp(argv[i], "--verify-vision") == 0 && i + 2 < argc) {
            verify_vis_rgb = argv[++i];
            verify_vis_emb = argv[++i];
        }
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--cache-mb") == 0 && i + 1 < argc) cache_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--t2-mb") == 0 && i + 1 < argc) t2_mb = atoi(argv[++i]);
#ifdef Q4_HAS_HEXAGON_NPU
        else if (strcmp(argv[i], "--skel-dir") == 0 && i + 1 < argc) {
            snprintf(g_npu_skel_dir, sizeof(g_npu_skel_dir), "%s", argv[++i]);
        }
#endif
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--serve") == 0 && i + 1 < argc) serve_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--bind") == 0 && i + 1 < argc) serve_bind = argv[++i];
        else if (strcmp(argv[i], "--preload") == 0) serve_preload = 1;
        else if (strcmp(argv[i], "--idle-unload") == 0 && i + 1 < argc) serve_idle_unload = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prefill-bench") == 0 && i + 1 < argc) prefill_bench = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) prompt_file = argv[++i];
        else if (strcmp(argv[i], "--kv-dir") == 0 && i + 1 < argc) kv_dir_arg = argv[++i];
        else if (strcmp(argv[i], "--prefill-only") == 0) { prefill_only = 1; kv_save_flag = 1; }
        else if (strcmp(argv[i], "--kv-save") == 0) kv_save_flag = 1;
        else if (strcmp(argv[i], "--needle-bench") == 0 && i + 1 < argc) needle_bench = atoi(argv[++i]);
        else if (strcmp(argv[i], "--needle-pos") == 0 && i + 1 < argc) needle_pos = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) { mtp_k = atoi(argv[++i]); mtp_user = 1; }
        else if (strcmp(argv[i], "--sam-only") == 0) {
            sam_only_cli = 1;
            if (mtp_k <= 0) mtp_k = 2;
        }
        else if (strcmp(argv[i], "--self-spec") == 0) {
            sam_only_cli = 1;
            g_q4_self_spec_opt_in = 1;
            if (mtp_k <= 0) mtp_k = 2;
        }
        else if (strcmp(argv[i], "--dflash2") == 0 && i + 1 < argc) { df2_path = argv[++i]; }
        else if (strcmp(argv[i], "--df2-k") == 0 && i + 1 < argc) { df2_k = atoi(argv[++i]); }
        else if (strcmp(argv[i], "--df2-conf") == 0 && i + 1 < argc) { df2_conf = (float)atof(argv[++i]); }
        else if (strcmp(argv[i], "--mtp-margin") == 0 && i + 1 < argc) { mtp_margin = (float)atof(argv[++i]); mtp_thr_user = 1; }
        else if (strcmp(argv[i], "--k2-margin") == 0 && i + 2 < argc) {
            k2_m1 = (float)atof(argv[++i]); k2_m2 = (float)atof(argv[++i]); mtp_thr_user = 1;
        }
        else if (strcmp(argv[i], "--k3-margin") == 0 && i + 2 < argc) {
            k3_m1 = (float)atof(argv[++i]); k3_m3 = (float)atof(argv[++i]); mtp_thr_user = 1;
        }
        else if (strcmp(argv[i], "--kvswap-test") == 0 && i + 1 < argc) { kvswap_test_pages = atoi(argv[++i]); g_kv_pool_mb = 0; }
        else if (strcmp(argv[i], "--kv-pool-mb") == 0 && i + 1 < argc) g_kv_pool_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--npu-hc") == 0) npu_hc = 1;
        else if (strcmp(argv[i], "--cpu-hc") == 0) npu_hc = 0;
        else if (strcmp(argv[i], "--npu-gemm-out") == 0) npu_gemm_out = 1;
        else if (strcmp(argv[i], "--cpu-gemm-out") == 0) npu_gemm_out = 0;
        else if (strcmp(argv[i], "--lm-split") == 0 && i + 1 < argc) { g_lm_split_pct = atoi(argv[++i]); g_lm_split_user = 1; }
        else if (strcmp(argv[i], "--spec-p") == 0 && i + 1 < argc) g_spec_p = atoi(argv[++i]);
        else if (strcmp(argv[i], "--t2-npu") == 0 && i + 1 < argc) g_t2_npu_mode = atoi(argv[++i]);
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            g_moe_active_k = atoi(argv[++i]);
            if (g_moe_active_k < 1) g_moe_active_k = 1;
            if (g_moe_active_k > Q4_TOP_K) g_moe_active_k = Q4_TOP_K;
        }
        else if (strcmp(argv[i], "--eq4") == 0) g_moe_eq4 = 1;
        else if (strcmp(argv[i], "--router-bias") == 0 && i + 1 < argc) g_moe_router_bias = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--nucleus-moe") == 0 && i + 1 < argc) {
            float np = (float)atof(argv[++i]);
            if (np < 0.20f) np = 0.20f;
            if (np > 1.00f) np = 1.00f;
            g_moe_nucleus_p = g_base_moe_nucleus_p = np;
            if (np < 1.00f && g_moe_cold_min_w <= 0.0f) g_moe_cold_min_w = g_base_moe_cold_min_w = 0.035f;
        }
        else if (strcmp(argv[i], "--nucleus-min-w") == 0 && i + 1 < argc) {
            float mw = (float)atof(argv[++i]);
            if (mw < 0.0f) mw = 0.0f;
            if (mw > 0.25f) mw = 0.25f;
            g_moe_cold_min_w = g_base_moe_cold_min_w = mw;
        }
        else if (strcmp(argv[i], "--prewarm") == 0) g_ec_prewarm = 1;
        else if (strcmp(argv[i], "--save-hot") == 0) g_ec_save_hot = 1;
        else if (strcmp(argv[i], "--auto-think-tools") == 0) g_auto_think_tools = 1;
        else if (strcmp(argv[i], "--no-auto-think-tools") == 0) g_auto_think_tools = 0;
#ifdef Q4_HAS_HEXAGON_NPU
        else if (strcmp(argv[i], "--cpu-vision") == 0) g_q4v_use_npu = 0;
        else if (strcmp(argv[i], "--vit-split") == 0 && i + 1 < argc) g_q4v_npu_pct = atoi(argv[++i]);
#endif
#if defined(Q4_LINUX_NPU)
        else if (strcmp(argv[i], "--no-pin") == 0) auto_pin = 0;
#endif
        else if (strcmp(argv[i], "--verify-q6s") == 0) verify_q6s = 1;
        else if (strcmp(argv[i], "--npu") == 0) use_npu = 1;
        else if (strcmp(argv[i], "--npu-moe-only") == 0) { use_npu = 1; npu_moe_only = 1; }
        else if (strcmp(argv[i], "--chat") == 0) chat_mode = 1;
        else if (strcmp(argv[i], "--think") == 0) think_mode = 1;
        else if (strcmp(argv[i], "--loop") == 0 && i + 1 < argc) loop_path = argv[++i];
        else if (strcmp(argv[i], "--loop-mode") == 0 && i + 1 < argc) loop_mode_str = argv[++i];
        else if (strcmp(argv[i], "--loop-tail") == 0 && i + 1 < argc) loop_tail_w = atoi(argv[++i]);
        else if (strcmp(argv[i], "--loop-tau") == 0 && i + 2 < argc) {
            loop_tau1_ov = (float)atof(argv[++i]); loop_tau2_ov = (float)atof(argv[++i]);
        }
        else if (strcmp(argv[i], "--loop-omega") == 0 && i + 1 < argc) loop_omega_ov = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--loop-log") == 0) loop_syn_log = 1;
        else if (strcmp(argv[i], "--ids") == 0 && i + 1 < argc) {
            char *s = strdup(argv[++i]), *save = NULL;
            for (char *tk = strtok_r(s, ",", &save); tk && n_raw_ids < 64; tk = strtok_r(NULL, ",", &save))
                raw_ids[n_raw_ids++] = atoi(tk);
            free(s);
        }
    }

#if defined(Q4_LINUX_NPU)
    if (nthreads < 0) nthreads = use_npu ? 4 : 8;
    if (use_npu && auto_pin && nthreads == 4) {
        cpu_set_t allowed, compute;
        CPU_ZERO(&compute);
        int available = sched_getaffinity(0, sizeof(allowed), &allowed) == 0;
        for (int i = 0; available && i < 8; ++i) {
            available = CPU_ISSET(i, &allowed);
            if (i < 4) CPU_SET(i, &compute);
        }
        /* Respect an existing cpuset. Do not let I/O workers expand it. */
        if (!available) {
            fprintf(stderr, "[V75] CPU affinity restricted. Allow cores 0-7 for separate I/O workers.\n");
        } else if (sched_setaffinity(0, sizeof(compute), &compute)) {
            perror("Ventuno compute affinity");
        } else {
            g_ventuno_fast = 1;
#if defined(Q4_HAS_ARM_DOT) && !defined(__ARM_FEATURE_MATMUL_INT8)
            const char *sdot = getenv("Q4_PREFILL_SDOT");
            g_v75_prefill_sdot = !sdot || strcmp(sdot, "0") != 0;
            fprintf(stderr, "[V75] prefill SDOT=%d\n", g_v75_prefill_sdot);
#endif
            fprintf(stderr, "[V75] compute=0-3 io=4-7 threads=4 (extended spin waits)\n");
        }
    }
#endif
    if (verify_q6s) {
        char dpath[512];
        snprintf(dpath, sizeof(dpath), "%s/%s", dir, dense_name);
        dense_file_t df;
        if (dense_load_mmap(&df, dpath) != 0) return 1;
        cpu_pool_t tpool;
        cpu_pool_init(&tpool, nthreads);
        qmat_t ref_m = dense_qmat(&df, "language_model.lm_head", Q4_VOCAB, Q4_D, 6, 64);
        const int M = 8192;
        uint8_t *q6s_w = (uint8_t *)malloc((size_t)M * 1536u);
        for (int r = 0; r < M; r++) repack_q6s_row(ref_m.w + (size_t)r * 384u, q6s_w + (size_t)r * 1536u);
        float x_all[3 * Q4_D];
        for (int i = 0; i < 3 * Q4_D; i++) x_all[i] = sinf((float)(i + 1) * 0.137f) * 1.7f;
        xq_cpu_t xqs[3];
#if defined(Q4_HAS_ARM_DOT)
        for (int b = 0; b < 3; b++) quantize_x_cpu(x_all + b * Q4_D, Q4_D, 64, &xqs[b]);
#endif
        qmat_t sub_ref = ref_m; sub_ref.out_dim = M;
        float *ref_y = (float *)malloc((size_t)3 * (size_t)M * sizeof(float));
        for (int b = 0; b < 3; b++) qmat_gemv_cpu(&tpool, &sub_ref, x_all + b * Q4_D, ref_y + b * M);
        int ok = 1;
        for (int B = 1; B <= 3; B++) {
            lm_cpu_q6s_ctx_t cctx;
            cctx.w = q6s_w; cctx.s = ref_m.s; cctx.b = ref_m.b;
            cctx.M = M; cctx.row_base = 1000; cctx.B = B; cctx.x_all = x_all; cctx.xqs = xqs;
            cpu_pool_run(&tpool, lm_cpu_q6s_top48_worker, &cctx);
            for (int b = 0; b < B; b++) {
                q4_top_ent_t merged[Q4_LM_TOPK];
                float th = 1e30f; int mi = 0;
                for (int k = 0; k < Q4_LM_TOPK; k++) { merged[k] = cctx.top[0][b][k]; if (merged[k].val < th) { th = merged[k].val; mi = k; } }
                for (int t = 1; t < tpool.nt; t++)
                    for (int k = 0; k < Q4_LM_TOPK; k++)
                        if (cctx.top[t][b][k].val > th) cpu_top48_insert(merged, &th, &mi, cctx.top[t][b][k].id, cctx.top[t][b][k].val);
                cpu_top48_sort_desc(merged, Q4_LM_TOPK);
                q4_top_ent_t rtop[Q4_LM_TOPK];
                for (int k = 0; k < Q4_LM_TOPK; k++) { rtop[k].id = -1; rtop[k].val = -1e30f; }
                float rth = -1e30f; int rmi = 0;
                for (int r = 0; r < M; r++) {
                    float v = ref_y[(size_t)b * M + r];
                    if (v > rth) cpu_top48_insert(rtop, &rth, &rmi, 1000 + r, v);
                }
                cpu_top48_sort_desc(rtop, Q4_LM_TOPK);
                double max_err = 0.0; int match = 0;
                for (int k = 0; k < Q4_LM_TOPK; k++) {
                    if (merged[k].id == rtop[k].id) match++;
                    double e = fabs((double)merged[k].val - (double)rtop[k].val);
                    if (e > max_err) max_err = e;
                }
                printf("VERIFY_Q6S B=%d b=%d: %d/%d IDs identical | max_abs_err=%.8f | top1=(%d,%.4f vs %d,%.4f)\n",
                       B, b, match, Q4_LM_TOPK, max_err, merged[0].id, merged[0].val, rtop[0].id, rtop[0].val);
                if (match != Q4_LM_TOPK || max_err > 1e-4) ok = 0;
            }
        }
        free(ref_y); free(q6s_w);
        cpu_pool_destroy(&tpool);
        munmap(df.base, df.file_size); close(df.fd); free(df.ents);
        return ok ? 0 : 2;
    }

    if (verify_vis_rgb && verify_vis_emb) {
        cpu_pool_t vpool;
        cpu_pool_init(&vpool, nthreads);
        FILE *fr = fopen(verify_vis_rgb, "rb");
        FILE *fe = fopen(verify_vis_emb, "rb");
        if (!fr || !fe) { fprintf(stderr, "Failed opening verify-vision files\n"); return 1; }
        uint32_t wh[2], rc2[2];
        if (fread(wh, 4, 2, fr) != 2 || fread(rc2, 4, 2, fe) != 2) return 1;
        size_t nrgb = (size_t)wh[0] * wh[1] * 3u;
        size_t nfloats = (size_t)rc2[0] * rc2[1];
        uint8_t *rgb = (uint8_t *)malloc(nrgb);
        float *ref = (float *)malloc(nfloats * sizeof(float));
        if (fread(rgb, 1, nrgb, fr) != nrgb || fread(ref, 4, nfloats, fe) != nfloats) return 1;
        fclose(fr); fclose(fe);

        char vpath[512];
        snprintf(vpath, sizeof(vpath), "%s/%s", dir, vision_name);
        float *got = NULL;
        int vgh = 0, vgw = 0;
        int nvis = q4_vision_encode_rgb(&vpool, vpath, rgb, (int)wh[0], (int)wh[1], &got, &vgh, &vgw);
        if (nvis != (int)rc2[0]) {
            fprintf(stderr, "Vision encode failed or count mismatch: nvis=%d expected=%u\n", nvis, rc2[0]);
            return 1;
        }
        double dot = 0.0, na = 0.0, nb = 0.0, max_err = 0.0;
        for (size_t i = 0; i < nfloats; i++) {
            double a = got[i], b = ref[i];
            dot += a * b; na += a * a; nb += b * b;
            double e = fabs(a - b);
            if (e > max_err) max_err = e;
        }
        double cos_sim = dot / (sqrt(na) * sqrt(nb) + 1e-12);
        printf("VERIFY_VISION: nvis=%d (%dx%d) cosine=%.6f max_abs_err=%.5f\n",
               nvis, vgw, vgh, cos_sim, max_err);
        printf("  got[0..7]: ");
        for (int i = 0; i < 8; i++) printf("%.4f ", got[i]);
        printf("\n  ref[0..7]: ");
        for (int i = 0; i < 8; i++) printf("%.4f ", ref[i]);
        printf("\n");
        free(rgb); free(ref); free(got);
        cpu_pool_destroy(&vpool);
        return (cos_sim > 0.990) ? 0 : 2;
    }

    if (serve_port > 0) {
        (void)serve_bind; (void)vision_name; (void)t2_mb; (void)mtp_user;
        (void)serve_preload; (void)serve_idle_unload;
        return run_http_server(serve_port, dir, dense_name, nthreads, cache_mb, max_seq, use_npu, npu_moe_only);
    }

    q4_model_t m;
    double tl0 = now_s();
    if (prefill_bench > 0 && max_seq < prefill_bench + n_gen + 64) max_seq = prefill_bench + n_gen + 64;
    if (needle_bench > 0  && max_seq < needle_bench  + n_gen + 64) max_seq = needle_bench  + n_gen + 64;
    if (max_seq > Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES) max_seq = Q4_KV_PAGE_TOKENS * Q4_KV_MAX_PAGES;
    if (q4_model_load(&m, dir, dense_name, nthreads, cache_mb, max_seq, use_npu, npu_moe_only) != 0) return 1;
    m.t2_mem_floor_mb = 750;
    m.kvswap_test_pages = kvswap_test_pages;
    m.npu_hc = npu_hc;
    m.npu_gemm_out = npu_gemm_out;
    m.loop_syn_log = loop_syn_log;
    if (loop_path || (loop_mode_str && strcmp(loop_mode_str, "off") != 0)) {
        char lbuf[512];
        const char *lp_file = loop_path;
        if (!lp_file) {
            snprintf(lbuf, sizeof(lbuf), "%s/qwen4_loop.bin", dir);
            lp_file = lbuf;
        }
        if (q4_loop_load(&m.loop, lp_file, m.layers) != 0) return 1;
        if (!loop_mode_str || strcmp(loop_mode_str, "auto") == 0) m.loop.mode = Q4_LOOP_AUTO;
        else if (strcmp(loop_mode_str, "t2") == 0) m.loop.mode = Q4_LOOP_T2;
        else if (strcmp(loop_mode_str, "t3") == 0) m.loop.mode = Q4_LOOP_T3;
        else m.loop.mode = Q4_LOOP_OFF;
        m.loop.prompt_tail_w = loop_tail_w;
        if (loop_tau1_ov >= 0.0f) m.loop.tau_p1 = loop_tau1_ov;
        if (loop_tau2_ov >= 0.0f) m.loop.tau_p2 = loop_tau2_ov;
        if (loop_omega_ov >= 0.0f) m.loop.loop_cd_omega = loop_omega_ov;
        fprintf(stderr, "Loaded loop sidecar %s (mode=%s, tail_w=%d, tau=%.6f/%.6f, omega=%.2f)\n",
                lp_file, loop_mode_str ? loop_mode_str : "auto",
                m.loop.prompt_tail_w, m.loop.tau_p1, m.loop.tau_p2, m.loop.loop_cd_omega);
    }
    fprintf(stderr, "Loaded Qwen4-35B-A3B-OBLITERATED in %.2fs (threads=%d, expert_cache=%d slots [%.0f MB], npu=%d)\n",
            now_s() - tl0, nthreads, m.experts.n_slots,
            (m.experts.n_slots * (double)Q4_EXPERT_STRIDE) / (1024.0 * 1024.0), use_npu);

    float *vis_emb = NULL;
    q4_vis_inject_t vis_inj;
    memset(&vis_inj, 0, sizeof(vis_inj));
    if (image_rgb_path) {
        FILE *fr = fopen(image_rgb_path, "rb");
        if (!fr) { fprintf(stderr, "Failed opening --image-rgb %s\n", image_rgb_path); return 1; }
        uint32_t wh[2];
        if (fread(wh, 4, 2, fr) != 2) { fclose(fr); return 1; }
        size_t nrgb = (size_t)wh[0] * wh[1] * 3u;
        uint8_t *rgb = (uint8_t *)malloc(nrgb);
        if (!rgb || fread(rgb, 1, nrgb, fr) != nrgb) { fclose(fr); free(rgb); return 1; }
        fclose(fr);
        char vpath[512];
        snprintf(vpath, sizeof(vpath), "%s/%s", dir, vision_name);
        int vgh = 0, vgw = 0;
        int nvis = q4_vision_encode_rgb(&m.pool, vpath, rgb, (int)wh[0], (int)wh[1], &vis_emb, &vgh, &vgw);
        free(rgb);
        if (nvis <= 0) { fprintf(stderr, "Vision encode failed: rc=%d\n", nvis); return 1; }
        vis_inj.emb = vis_emb;
        vis_inj.n_vis = nvis;
        vis_inj.gh = vgh;
        vis_inj.gw = vgw;
        chat_mode = 1;
    }

    if (prompt_file) {
        FILE *pf = fopen(prompt_file, "rb");
        if (!pf) { perror("open --prompt-file"); return 1; }
        fseek(pf, 0, SEEK_END);
        long psz = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        if (psz < 0) { fclose(pf); return 1; }
        prompt_file_buf = (char *)malloc((size_t)psz + 1u);
        if (!prompt_file_buf || (psz > 0 && fread(prompt_file_buf, 1, (size_t)psz, pf) != (size_t)psz)) {
            fclose(pf); free(prompt_file_buf); return 1;
        }
        prompt_file_buf[psz] = '\0';
        fclose(pf);
        prompt = prompt_file_buf;
    }

    int ids_cap = m.state.max_seq;
    if (ids_cap < 4096) ids_cap = 4096;
    int32_t *ids = (int32_t *)malloc((size_t)ids_cap * sizeof(int32_t));
    int n_ids = 0;
    if (prefill_bench > 0) {
        int target = prefill_bench;
        if (target > ids_cap - 64) target = ids_cap - 64;
        int32_t seed[64];
        int ns = q4_tok_encode(&m.tok, "The quick brown fox jumps over the lazy dog in Paris, France. ", seed, 64);
        int32_t tail[32];
        int nt_tail = q4_tok_encode(&m.tok, "The capital of France is", tail, 32);
        while (n_ids + nt_tail < target) {
            ids[n_ids] = seed[n_ids % ns];
            n_ids++;
        }
        for (int i = 0; i < nt_tail; i++) ids[n_ids++] = tail[i];
    } else if (needle_bench > 0) {
        int target = needle_bench;
        if (target > ids_cap - 64) target = ids_cap - 64;
        int32_t hay[128], ndl[64], qry[64];
        int nh = q4_tok_encode(&m.tok, "The weather in Denizli was sunny and calm while clerks filed routine archive boxes in the warehouse. ", hay, 128);
        int nn = q4_tok_encode(&m.tok, "\nIMPORTANT FACT: The secret vault passkey is 849271. Remember 849271.\n", ndl, 64);
        int nq = q4_tok_encode(&m.tok, "\nQuestion: What is the secret vault passkey mentioned earlier?\nAnswer: The secret vault passkey is", qry, 64);
        int npos = needle_pos;
        if (npos < 16) npos = 16;
        if (npos > target - nn - nq - 16) npos = target - nn - nq - 16;
        if (npos < 0) npos = 0;
        while (n_ids < npos) { ids[n_ids] = hay[n_ids % nh]; n_ids++; }
        for (int i = 0; i < nn && n_ids + nq < target; i++) ids[n_ids++] = ndl[i];
        while (n_ids + nq < target) { ids[n_ids] = hay[n_ids % nh]; n_ids++; }
        for (int i = 0; i < nq && n_ids < ids_cap; i++) ids[n_ids++] = qry[i];
    } else if (n_raw_ids > 0) {
        for (int i = 0; i < n_raw_ids; i++) ids[n_ids++] = raw_ids[i];
    } else if (chat_mode) {
        n_ids = q4_chat_effort(&m.tok, ids, ids_cap, think_mode);
        ids[n_ids++] = Q4_TOK_IM_START;
        n_ids += q4_tok_encode(&m.tok, "user\n", ids + n_ids, ids_cap - n_ids);
        if (vis_inj.emb) {
            ids[n_ids++] = Q4_TOK_VIS_START;
            vis_inj.start_idx = n_ids;
            for (int v = 0; v < vis_inj.n_vis && n_ids < ids_cap - 128; v++) ids[n_ids++] = Q4_TOK_IMAGE_PAD;
            ids[n_ids++] = Q4_TOK_VIS_END;
        }
        n_ids += q4_tok_encode(&m.tok, prompt, ids + n_ids, ids_cap - n_ids - 16);
        n_ids += q4_chat_generation(&m.tok, ids + n_ids, ids_cap - n_ids, think_mode);
    } else {
        n_ids = q4_tok_encode(&m.tok, prompt, ids, ids_cap);
    }

    if (n_ids <= 40) {
        fprintf(stderr, "Prompt (%d tokens): [", n_ids);
        for (int i = 0; i < n_ids; i++) fprintf(stderr, "%s%d", i ? "," : "", ids[i]);
        fprintf(stderr, "]\n");
    } else {
        fprintf(stderr, "Prompt (%d tokens, batched chunked prefill B=%d)\n", n_ids, Q4_MAX_BATCH);
    }

    q4_mtp_t mtp;
    memset(&mtp, 0, sizeof(mtp));
    q4_df2_t df2;
    memset(&df2, 0, sizeof(df2));
    df2.mmap_fd = -1;
    q4_df2_cb_ctx_t df2_cb_ctx = { NULL, NULL };
    q4_mtp_snaps_t df2_snaps;
    memset(&df2_snaps, 0, sizeof(df2_snaps));
    q4_sam_t df2_sam;
    memset(&df2_sam, 0, sizeof(df2_sam));
    int df2_sam_pending = 0;
    int32_t df2_sam_drafts[Q4_MTP_MAX_SNAPS];
    double df2_verify_s = 0.0;

    if (df2_path) {
        char df2_full[512];
        if (df2_path[0] == '/' || df2_path[0] == '.') snprintf(df2_full, sizeof(df2_full), "%s", df2_path);
        else snprintf(df2_full, sizeof(df2_full), "%s/%s", dir, df2_path);
        if (q4_df2_load(&df2, df2_full) == 0) {
            if (df2_k < 1) df2_k = 1;
            if (df2_k > Q4_MTP_MAX_SNAPS) df2_k = Q4_MTP_MAX_SNAPS;
            df2.max_k = df2_k;
            df2.conf_thresh = df2_conf;
            q4_df2_attach_model(&m, &df2, &df2_cb_ctx);
            q4_mtp_snaps_init(&df2_snaps, m.layers, df2_k);
            const char *ev_sam = getenv("Q4_SAM");
            int sam_on = (!ev_sam || (strcmp(ev_sam, "0") != 0 && strcmp(ev_sam, "off") != 0));
            if (sam_on) q4_sam_init(&df2_sam, df2_k, 4, 6);
            mtp_k = 0;
        } else {
            fprintf(stderr, "WARN: --dflash2 load failed for %s\n", df2_full);
        }
    }
    if (mtp_k > 0) {
        if (mtp_k > Q4_MTP_MAX_SNAPS) mtp_k = Q4_MTP_MAX_SNAPS;
        int mrc = sam_only_cli ? q4_mtp_load_sam_only(&mtp, &m, mtp_k)
                               : q4_mtp_load(&mtp, &m, dir, 434, mtp_k);
        if (mrc != 0) {
            fprintf(stderr, "WARN: --mtp requested but load failed (rc=%d) in %s\n", mrc, dir);
            mtp_k = 0;
        } else {
            mtp.margin_thr = mtp_margin;
            if (k2_m1 >= 0.0f) mtp.k2_margin_thr = k2_m1;
            if (k2_m2 >= 0.0f) mtp.k2_second_thr = k2_m2;
            if (k3_m1 >= 0.0f) mtp.k3_margin_thr = k3_m1;
            if (k3_m3 >= 0.0f) mtp.k3_third_thr  = k3_m3;
            mtp.user_thr_override = mtp_thr_user;
        }
    }
    expert_cache_attach_tier2(&m.experts, t2_mb, 750);
    if (g_ec_prewarm) ec_prewarm_tier1(&m.experts, &m.pool, dir);

    int max_verify_b = (df2.enabled) ? (df2.max_k + 1) : (mtp_k > 0 ? (mtp_k + 1) : 1);
    float *logits = (float *)malloc((size_t)max_verify_b * Q4_VOCAB * sizeof(float));
    int n_tail = (n_ids < Q4_MTP_TAIL_SEED) ? n_ids : Q4_MTP_TAIL_SEED;
    int tail_start = n_ids - n_tail;
    float *tail_H = (mtp_k > 0) ? (float *)malloc((size_t)n_tail * Q4_CD * sizeof(float)) : NULL;

    char kv_dir_buf[512];
    kv_dir_buf[0] = '\0';
    if (kv_dir_arg && kv_dir_arg[0]) {
        snprintf(kv_dir_buf, sizeof(kv_dir_buf), "%s", kv_dir_arg);
        setenv("Q4_KVCACHE_DIR", kv_dir_buf, 1);
    } else if (getenv("Q4_KVCACHE_DIR") && getenv("Q4_KVCACHE_DIR")[0]) {
        snprintf(kv_dir_buf, sizeof(kv_dir_buf), "%s", getenv("Q4_KVCACHE_DIR"));
    } else if (kv_save_flag) {
        q4_pc_get_dir(dir, kv_dir_buf, sizeof(kv_dir_buf));
    }

    int restored_n = 0;
    double tp0 = now_s();
    if (kv_dir_buf[0] && !prefill_only && !vis_inj.emb && q4_pc_enabled()) {
        int r_toks = 0;
        double ld_ms = 0.0;
        uint64_t ld_bytes = 0;
        if (q4_pc_try_restore(kv_dir_buf, &m, mtp.enabled ? &mtp : NULL,
                              ids, n_ids, 0, &r_toks, &ld_ms, &ld_bytes) > 0 && r_toks > 0 && r_toks < n_ids) {
            q4_gdn_mark_host_dirty(&m);
            restored_n = r_toks;
            fprintf(stderr, "[KV-CARTRIDGE] Restored %d/%d tokens from %s in %.1f ms (%.1f MiB, %.0f MB/s)\n",
                    restored_n, n_ids, kv_dir_buf, ld_ms,
                    (double)ld_bytes / (1024.0 * 1024.0),
                    (ld_ms > 0.0) ? ((double)ld_bytes / (ld_ms * 1000.0)) : 0.0);
        }
    }

    int rem_ids = n_ids - restored_n;
    int tail_take = (n_tail < rem_ids) ? n_tail : rem_ids;
    float *tail_dst = (tail_H && tail_take > 0) ? (tail_H + (size_t)(n_tail - tail_take) * Q4_CD) : NULL;
    q4_prefill_chunked_vis_ex(&m, ids + restored_n, rem_ids, vis_inj.emb ? &vis_inj : NULL,
                              logits, tail_dst, tail_take, NULL, NULL, NULL);
    double tp_dt = now_s() - tp0;

    if (kv_save_flag && kv_dir_buf[0] && !vis_inj.emb) {
        (void)q4_gdn_sync_to_host(&m);
        double sv_ms = 0.0;
        uint64_t sv_bytes = 0;
        int src = q4_pc_save(kv_dir_buf, &m, mtp.enabled ? &mtp : NULL, ids, n_ids, &sv_ms, &sv_bytes);
        if (src == 0) {
            uint64_t fp = q4_pc_model_fingerprint(&m);
            uint64_t th = q4_pc_fnv1a(ids, (size_t)n_ids * sizeof(int32_t), 14695981039346656037ULL);
            char saved_path[600];
            q4_pc_make_path(kv_dir_buf, fp, (uint32_t)n_ids, th, saved_path, sizeof(saved_path));
            fprintf(stderr, "[KV-CARTRIDGE] Saved %d tok to %s (%.1f MiB in %.1f ms | fp=0x%016llx)\n",
                    n_ids, saved_path, (double)sv_bytes / (1024.0 * 1024.0), sv_ms,
                    (unsigned long long)fp);
        } else {
            fprintf(stderr, "WARN: [KV-CARTRIDGE] Save failed rc=%d (dir=%s)\n", src, kv_dir_buf);
        }
    }

    if (prefill_only) {
        fprintf(stderr, "Prefill-only complete: %d tok in %.2fs (%.2f tok/s)\n",
                n_ids, tp_dt, n_ids / (tp_dt + 1e-9));
        free(logits); free(tail_H); free(ids); free(prompt_file_buf); free(vis_emb);
        q4_xd_close(&m.experts.xd);
#ifdef Q4_HAS_HEXAGON_NPU
        npu_shutdown(&m.npu);
#endif
        cpu_pool_destroy(&m.pool);
        return 0;
    }

    float best_v = 0;
    int32_t next_tok = q4_model_argmax(&m, 0, logits, &best_v);
    fprintf(stderr, "Prefill %d tok in %.2fs (%.2f tok/s) | first_tok=%d (logit=%.4f)\n",
            n_ids, tp_dt, n_ids / tp_dt, next_tok, best_v);
    if (m.state.mflash.enabled && (m.state.mflash.evicts_dirty > 0 || m.state.mflash.misses > 0)) {
        fprintf(stderr, "  [MFlashKV prefill] %d/%d slots (%.1f/%d MiB) | evict=%lluD/%lluC | io=%.1fms (W=%.1fMB R=%.1fMB)\n",
                m.state.mflash.used_slots, m.state.mflash.max_slots,
                (double)m.state.mflash.alloc_slots * (double)sizeof(kv_page_t) / (1024.0 * 1024.0),
                m.state.mflash.budget_mb,
                (unsigned long long)m.state.mflash.evicts_dirty, (unsigned long long)m.state.mflash.evicts_clean,
                m.state.mflash.io_s * 1000.0,
                (double)m.state.mflash.bytes_written / (1024.0 * 1024.0),
                (double)m.state.mflash.bytes_read / (1024.0 * 1024.0));
    }

    if (df2.enabled && df2_sam.enabled) {
        q4_sam_push_batch(&df2_sam, ids, n_ids);
        q4_sam_push(&df2_sam, next_tok);
        df2_sam_pending = q4_sam_draft(&df2_sam, df2_sam_drafts, df2_snaps.n_snaps);
    }
    if (mtp_k > 0 && mtp.enabled) {
        double ts0 = now_s();
        if (restored_n > 0 && tail_take < n_tail) {
            /* Cartridge restored prefix; seed MTP cleanly from the newly prefilled tail */
            int mtp_start = restored_n;
            if (mtp_start < tail_start) mtp_start = tail_start;
            mtp.pos = mtp_start;
            mtp.kv_base = mtp_start;
            mtp.kv_len = 0;
            mtp_seed_from_tail_vis(&m, &mtp, ids, n_ids, mtp_start, vis_inj.emb ? &vis_inj : NULL,
                                   tail_H + (size_t)(mtp_start - tail_start) * Q4_CD, next_tok, logits);
        } else {
            mtp.pos = tail_start;
            mtp.kv_base = tail_start;
            mtp.kv_len = 0;
            mtp_seed_from_tail_vis(&m, &mtp, ids, n_ids, tail_start, vis_inj.emb ? &vis_inj : NULL, tail_H, next_tok, logits);
        }
        fprintf(stderr, "[MTP] Seeded %d/%d tok in %.1f ms (first draft=%d)\n",
                n_tail, n_ids, (now_s() - ts0) * 1000.0, mtp.seed_tok);
    }
    free(vis_emb);
    free(tail_H);
    free(ids);

    uint16_t blen = 0;
    const uint8_t *bs = q4_tok_decode(&m.tok, next_tok, &blen);
    fwrite(bs, 1, blen, stdout);
    fflush(stdout);

    m.experts.hits = m.experts.misses = 0;
    m.state.mflash.hits = m.state.mflash.misses = 0;
    m.state.mflash.evicts_dirty = m.state.mflash.evicts_clean = 0;
    m.state.mflash.bytes_written = m.state.mflash.bytes_read = 0;
    m.state.mflash.io_s = 0.0;
    m.experts.io_time_s = m.ple_io_s = m.moe_compute_s = m.dense_compute_s = m.lm_head_s = 0.0;
    m.p_hc_s = m.p_la_proj_s = m.p_la_state_s = m.p_fa_proj_s = m.p_fa_attn_s = 0.0;
    m.p_router_s = m.p_sh_exp_s = m.p_moe_npu_s = m.p_ple_comp_s = 0.0;
    m.p_moe_io_wait_s = m.p_moe_t2_comp_s = 0.0;
    m.spec_launched = m.spec_hits = 0;
    m.loop.stat_tokens = m.loop.stat_p1 = m.loop.stat_p2 = m.loop.stat_p3 = 0;
    m.loop.stat_sidecar_s = 0.0;

    double td0 = now_s();
    int generated = 1;
    int32_t gen_ids[512];
    gen_ids[0] = next_tok;

    if (df2.enabled) {
        int32_t emitted[Q4_DF2_MAX_BLOCK];
        while (generated < n_gen) {
            if (next_tok == Q4_TOK_EOS || next_tok == Q4_TOK_IM_END) break;
            int n_new = df2_speculative_step_greedy(&m, &df2, &df2_snaps,
                                                    df2_sam.enabled ? &df2_sam : NULL,
                                                    &df2_sam_pending, df2_sam_drafts,
                                                    &next_tok, emitted, logits, &df2_verify_s);
            int stopped = 0;
            for (int i = 0; i < n_new && generated < n_gen; i++) {
                int32_t tk = emitted[i];
                gen_ids[generated++] = tk;
                if (tk == Q4_TOK_EOS || tk == Q4_TOK_IM_END) { stopped = 1; break; }
                bs = q4_tok_decode(&m.tok, tk, &blen);
                fwrite(bs, 1, blen, stdout);
                fflush(stdout);
            }
            if (stopped) break;
        }
    } else if (mtp_k > 0 && mtp.enabled) {
        float *verify_H = (float *)malloc((size_t)(mtp_k + 1) * Q4_CD * sizeof(float));
        int32_t emitted[Q4_MTP_MAX_SNAPS + 1];
        while (generated < n_gen) {
            if (next_tok == Q4_TOK_EOS || next_tok == Q4_TOK_IM_END) break;
            int n_new = mtp_speculative_step_greedy(&m, &mtp, mtp_k, &next_tok, emitted, logits, verify_H);
            int stopped = 0;
            for (int i = 0; i < n_new && generated < n_gen; i++) {
                int32_t tk = emitted[i];
                gen_ids[generated++] = tk;
                if (tk == Q4_TOK_EOS || tk == Q4_TOK_IM_END) { stopped = 1; break; }
                bs = q4_tok_decode(&m.tok, tk, &blen);
                fwrite(bs, 1, blen, stdout);
                fflush(stdout);
            }
            if (stopped) break;
        }
        free(verify_H);
    } else {
        for (int step = 1; step < n_gen; step++) {
            if (next_tok == Q4_TOK_EOS || next_tok == Q4_TOK_IM_END) break;
            q4_forward_token(&m, next_tok, logits, 0);
            next_tok = q4_model_argmax(&m, 0, logits, &best_v);
            gen_ids[generated++] = next_tok;
            if (next_tok == Q4_TOK_EOS || next_tok == Q4_TOK_IM_END) break;
            bs = q4_tok_decode(&m.tok, next_tok, &blen);
            fwrite(bs, 1, blen, stdout);
            fflush(stdout);
        }
    }
    double td_dt = now_s() - td0;
    printf("\n");

    int dec_steps = (generated > 1) ? (generated - 1) : 1;
    uint64_t tot_exp = m.experts.hits + m.experts.misses;
    fprintf(stderr, "\n=== STATS (%d decode tokens) ===\n", dec_steps);
    fprintf(stderr, "  Decode speed : %.2f tok/s (%.0f ms/tok)\n", dec_steps / td_dt, (td_dt * 1000.0) / dec_steps);
    if (df2.enabled && (df2.rounds > 0 || df2_sam.sam_rounds > 0)) {
        int tot_r = df2.rounds + (int)df2_sam.sam_rounds;
        int tot_acc = df2.total_accepted + (int)df2_sam.sam_accepted;
        fprintf(stderr, "  DFlash2 stats: K=%d conf=%.2f rounds=%d accept=%d/%d (%.1f%%, avg %.2f tok/r) | draft=%.1fms/r(fwd=%.1f head=%.1f ctx=%.1f) verify=%.1fms/r\n",
                df2.max_k, df2.conf_thresh, df2.rounds, df2.total_accepted, df2.total_drafted,
                df2.total_drafted ? (100.0 * df2.total_accepted / df2.total_drafted) : 0.0,
                tot_r ? ((double)(tot_acc + tot_r) / (double)tot_r) : 0.0,
                df2.rounds ? ((df2.draft_s + df2.head_s + df2.ctx_s) * 1000.0 / df2.rounds) : 0.0,
                df2.rounds ? (df2.draft_s * 1000.0 / df2.rounds) : 0.0,
                df2.rounds ? (df2.head_s  * 1000.0 / df2.rounds) : 0.0,
                df2.rounds ? (df2.ctx_s   * 1000.0 / df2.rounds) : 0.0,
                tot_r ? (df2_verify_s * 1000.0 / tot_r) : 0.0);
        fprintf(stderr, "  DFlash2 pos  :");
        for (int k = 0; k < df2.max_k; k++) {
            fprintf(stderr, " p%d=%d/%d(%.1f%%)", k + 1, df2.pos_accepted[k], df2.pos_drafted[k],
                    df2.pos_drafted[k] ? (100.0 * df2.pos_accepted[k] / df2.pos_drafted[k]) : 0.0);
        }
        fprintf(stderr, "\n");
        if (df2_sam.enabled && df2_sam.sam_rounds > 0) {
            fprintf(stderr, "  [SAM] stats  : rounds=%llu accept=%llu/%llu (%.1f%%)\n",
                    (unsigned long long)df2_sam.sam_rounds, (unsigned long long)df2_sam.sam_accepted,
                    (unsigned long long)df2_sam.sam_drafts,
                    df2_sam.sam_drafts ? (100.0 * df2_sam.sam_accepted / df2_sam.sam_drafts) : 0.0);
        }
    }
    if (mtp_k > 0 && (mtp.rounds > 0 || mtp.skipped_rounds > 0)) {
        uint64_t tot_r = mtp.rounds + mtp.skipped_rounds;
        fprintf(stderr, "  MTP stats    : K=%d rounds=%llu skip=%llu accept=%llu/%llu (%.1f%%, avg %.2f tok/r) | draft=%.1fms/r verify=%.1fms/r\n",
                mtp_k, (unsigned long long)mtp.rounds, (unsigned long long)mtp.skipped_rounds,
                (unsigned long long)mtp.total_accepted, (unsigned long long)mtp.total_drafts,
                mtp.total_drafts ? (100.0 * mtp.total_accepted / mtp.total_drafts) : 0.0,
                (double)(mtp.total_accepted + tot_r) / (double)tot_r,
                mtp.draft_time_s * 1000.0 / (double)tot_r,
                mtp.verify_time_s * 1000.0 / (double)tot_r);
        if (mtp.self_rounds > 0) {
            fprintf(stderr, "  [Self-Spec]  : rounds=%llu accept=%llu/%llu (%.1f%%) prewarmed=%llu\n",
                    (unsigned long long)mtp.self_rounds,
                    (unsigned long long)mtp.self_accepted,
                    (unsigned long long)mtp.self_drafts,
                    mtp.self_drafts ? (100.0 * (double)mtp.self_accepted / (double)mtp.self_drafts) : 0.0,
                    (unsigned long long)mtp.self_prefetched);
        }
    }
    if (g_moe_nucleus_skipped > 0) {
        fprintf(stderr, "  [Nucleus-MoE]: p=%.2f min_cold_w=%.3f skipped_cold_misses=%llu\n",
                g_moe_nucleus_p, g_moe_cold_min_w, (unsigned long long)g_moe_nucleus_skipped);
    }
    fprintf(stderr, "  Breakdown/tok: dense=%.1fms  moe_io=%.1fms  moe_comp=%.1fms  ple_io=%.1fms  lm_head=%.1fms\n",
            m.dense_compute_s * 1000.0 / dec_steps, m.experts.io_time_s * 1000.0 / dec_steps,
            m.moe_compute_s * 1000.0 / dec_steps, m.ple_io_s * 1000.0 / dec_steps,
            m.lm_head_s * 1000.0 / dec_steps);
        fprintf(stderr, "  [PROF ms/tok] hc=%.1f la_proj=%.1f la_state=%.1f fa_proj=%.1f fa_attn=%.1f router=%.1f sh_exp=%.1f moe_npu=%.1f moe_iow=%.1f moe_t2c=%.1f ple_c=%.1f\n",
            m.p_hc_s * 1000.0 / dec_steps, m.p_la_proj_s * 1000.0 / dec_steps,
            m.p_la_state_s * 1000.0 / dec_steps, m.p_fa_proj_s * 1000.0 / dec_steps,
            m.p_fa_attn_s * 1000.0 / dec_steps, m.p_router_s * 1000.0 / dec_steps,
            m.p_sh_exp_s * 1000.0 / dec_steps, m.p_moe_npu_s * 1000.0 / dec_steps,
            m.p_moe_io_wait_s * 1000.0 / dec_steps, m.p_moe_t2_comp_s * 1000.0 / dec_steps,
            m.p_ple_comp_s * 1000.0 / dec_steps);
    if (m.spec_launched > 0) {
        fprintf(stderr, "  Spec prefetch: %llu/%llu hits (%.1f%% precision)\n",
                (unsigned long long)m.spec_hits, (unsigned long long)m.spec_launched,
                100.0 * (double)m.spec_hits / (double)m.spec_launched);
    }
    fprintf(stderr, "  Expert cache : %llu hits / %llu misses (%.1f%% hit rate)\n",
            (unsigned long long)m.experts.hits, (unsigned long long)m.experts.misses,
            tot_exp ? (100.0 * m.experts.hits / tot_exp) : 0.0);
    if (m.state.mflash.enabled && (m.state.mflash.hits > 0 || m.state.mflash.misses > 0 || m.state.mflash.evicts_dirty > 0)) {
        uint64_t mf_tot = m.state.mflash.hits + m.state.mflash.misses;
        fprintf(stderr, "  MFlashKV pool: %d/%d slots (%.1f/%d MiB) | hits=%llu misses=%llu (%.1f%%) | evict=%lluD/%lluC | io=%.1fms (W=%.1fMB R=%.1fMB)\n",
                m.state.mflash.used_slots, m.state.mflash.max_slots,
                (double)m.state.mflash.alloc_slots * (double)sizeof(kv_page_t) / (1024.0 * 1024.0),
                m.state.mflash.budget_mb,
                (unsigned long long)m.state.mflash.hits, (unsigned long long)m.state.mflash.misses,
                mf_tot ? (100.0 * m.state.mflash.hits / mf_tot) : 100.0,
                (unsigned long long)m.state.mflash.evicts_dirty, (unsigned long long)m.state.mflash.evicts_clean,
                m.state.mflash.io_s * 1000.0,
                (double)m.state.mflash.bytes_written / (1024.0 * 1024.0),
                (double)m.state.mflash.bytes_read / (1024.0 * 1024.0));
    }
    if (m.loop.loaded && m.loop.stat_tokens > 0) {
        double avg_t = (double)(m.loop.stat_p1 + 2 * m.loop.stat_p2 + 3 * m.loop.stat_p3) / (double)m.loop.stat_tokens;
        fprintf(stderr, "  Loop stats   : T_avg=%.2f | T1=%llu (%.1f%%) T2=%llu (%.1f%%) T3=%llu (%.1f%%) | sidecar=%.2f ms/tok\n",
                avg_t,
                (unsigned long long)m.loop.stat_p1, 100.0 * m.loop.stat_p1 / m.loop.stat_tokens,
                (unsigned long long)m.loop.stat_p2, 100.0 * m.loop.stat_p2 / m.loop.stat_tokens,
                (unsigned long long)m.loop.stat_p3, 100.0 * m.loop.stat_p3 / m.loop.stat_tokens,
                m.loop.stat_sidecar_s * 1000.0 / (double)m.loop.stat_tokens);
    }
    fprintf(stderr, "  Gen IDs      : [");
    for (int i = 0; i < generated; i++) fprintf(stderr, "%s%d", i ? "," : "", gen_ids[i]);
    fprintf(stderr, "]\n");

    if (g_ec_save_hot) ec_save_hot_experts(&m.experts, dir);
    free(logits);
    if (df2.enabled) {
        q4_df2_detach_model(&m);
        q4_mtp_snaps_free(&df2_snaps);
        q4_sam_free(&df2_sam);
        q4_df2_free(&df2);
    }
    q4_mtp_free(&mtp);
    q4_loop_destroy(&m.loop);
    io_pool_destroy();
#ifdef Q4_HAS_HEXAGON_NPU
    npu_shutdown(&m.npu);
#endif
    cpu_pool_destroy(&m.pool);
    return 0;
}
#endif /* !HEXA_JNI_LIB */
