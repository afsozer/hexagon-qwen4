/*
 * nemo5_engine.c — Bare-Metal ARM64 NEON/dotprod + Hexagon v79 Tile32 User DMA + HMX FP16
 * inference engine for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, 95.2B total / 6.7B active).
 *
 * v2.0 Production Bare-Metal Features:
 *   - Dual-Profile Routed Experts (auto-detected from file size):
 *       * Profil A (Lossless MXFP4): 3,342,336 B/exp (816 x 4096 B, 44.625 GiB)
 *       * Profil B (Q2.33_5L_g24_u4): 1,982,464 B/exp (484 x 4096 B, 26.469 GiB)
 *   - True 3-Way Async Overlap (Hexagon Tile32 || 4-Thread O_DIRECT UFS 4.0 || 6-Core Oryon NEON)
 *   - Q4_OP_PRELOAD_VTCM for all 32x gdp_wo (2.53 MiB) hidden behind parallel 24-head NEON GDP
 *   - dspqueue_read_noblock polling + 4-shard lm_head (zero 432 MiB VA hole, 1x n_mats=4 call)
 *   - Zero-Copy O(1) Pointer-Swap W-TinyLFU Cache + Active-Layer Pinning + .m5hot LBA Prewarm
 *   - Solo-M 2-Block Lookahead UFS Prefetch (across 8 solo-M -> *E transitions) with atomic cancel
 *   - Layer-Outer Macro-MoE Batched Prefill (C=32..64, Q4_OP_HMX_FP16_GEMM on Tile32 + R^768 dedup)
 *   - .n5pc Binary Prefix/Session Cache (~35 MiB @ pos=512 -> ~10 ms instant system-prompt TTFT)
 *   - Self-Calibrating MagicOS MemAvailable Cache Guard + Full 262K min_p=0.005 Sampling
 *   - Exact Tekken v15 UTF-8 Pre-Tokenizer + [MODEL_SETTINGS]{"reasoning_effort": "..."}
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <io.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <limits.h>
#endif
#endif

#include "nemo5_tok.h"
#include "nemo5_kernels.h"

#if defined(__ANDROID__) || defined(Q4_LINUX_NPU)
#define N5_HAS_NPU 1
#ifndef Q4_EXPERIMENTAL_HMX
#define Q4_EXPERIMENTAL_HMX 1
#endif
#include <dlfcn.h>
#include "q4_npu_cmd.h"
#include "q4_tile32.h"
#endif

/* ---------------- Constants ---------------- */
#define N5_DIM            N5K_DIM
#define N5_FFN_DIM        12288
#define N5_LATENT_DIM     N5K_LATENT_DIM
#define N5_EXP_HIDDEN     N5K_EXP_HIDDEN
#define N5_N_EXPERTS      512
#define N5_TOP_K          10
#define N5_ROUTED_SCALE   3.16f
#define N5_RMS_EPS        N5K_RMS_EPS
#define N5_IDX_EPS        N5K_IDX_EPS
#define N5_N_STREAMS      N5K_N_STREAMS
#define N5_VOCAB          N5_TOK_VOCAB
#define N5_GDP_HEADS      N5K_GDP_HEADS
#define N5_GDP_K_DIM      N5K_GDP_K_DIM
#define N5_GDP_V_DIM      N5K_GDP_V_DIM
#define N5_GDP_OUT_DIM    N5K_GDP_OUT_DIM
#define N5_GDP_QKV_DIM    N5K_GDP_QKV_DIM
#define N5_GDP_QKVG_DIM   18432
#define N5_DSA_HQ         N5K_DSA_HQ
#define N5_DSA_HD         N5K_DSA_HD
#define N5_DSA_Q_DIM      N5K_DSA_Q_DIM
#define N5_DSA_QKV_DIM    4608
#define N5_IDX_HEADS      N5K_IDX_HEADS
#define N5_IDX_HD         N5K_IDX_HD
#define N5_IDX_TOPK       N5K_IDX_TOPK
#define N5_N_BLOCKS       40
#define N5_N_GDP          32
#define N5_N_DSA          8
#define N5_N_MOE          28
#define N5_TOTAL_EXPERTS  (N5_N_MOE * N5_N_EXPERTS) /* 14,336 */

#define N5_EXP_FMT_MXFP4    0
#define N5_EXP_FMT_Q233_5L  1

#define N5_PREFILL_MAX_C    64
#define N5_IO_THREADS       4
#define N5_IO_MAX_JOBS      512

/* ---------------- Portable Timing, Alignment & File I/O ---------------- */
static double n5_now_s(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq = {0};
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER cnt;
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
#endif
}

static void *n5_aligned_alloc(size_t align, size_t size) {
    size_t sz = (size + align - 1u) & ~(align - 1u);
#ifdef _WIN32
    return _aligned_malloc(sz, align);
#else
    void *p = NULL;
    if (posix_memalign(&p, align, sz) != 0) return NULL;
    return p;
#endif
}

static void n5_aligned_free(void *p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

typedef struct {
#ifdef _WIN32
    HANDLE h;
#else
    int fd;
#endif
    uint64_t size;
    int direct;
    int is_open;
} n5_file_t;

static int n5_file_open(n5_file_t *f, const char *path, int try_direct) {
    memset(f, 0, sizeof(*f));
#ifdef _WIN32
    (void)try_direct;
    f->h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                       FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
    if (f->h == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    GetFileSizeEx(f->h, &sz);
    f->size = (uint64_t)sz.QuadPart;
    f->is_open = 1;
    return 0;
#else
    f->fd = -1;
#ifdef O_DIRECT
    if (try_direct) {
        f->fd = open(path, O_RDONLY | O_DIRECT);
        if (f->fd >= 0) f->direct = 1;
    }
#endif
    if (!f->direct) {
        f->fd = open(path, O_RDONLY);
        if (f->fd < 0) return -1;
    }
    struct stat st;
    if (fstat(f->fd, &st) == 0) f->size = (uint64_t)st.st_size;
    f->is_open = 1;
    return 0;
#endif
}

static void n5_file_close(n5_file_t *f) {
    if (!f || !f->is_open) return;
#ifdef _WIN32
    if (f->h && f->h != INVALID_HANDLE_VALUE) CloseHandle(f->h);
    f->h = INVALID_HANDLE_VALUE;
#else
    if (f->fd >= 0) close(f->fd);
    f->fd = -1;
#endif
    f->is_open = 0;
}

static int n5_file_pread(const n5_file_t *f, void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
#ifdef _WIN32
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        uint64_t cur = off + done;
        ov.Offset = (DWORD)(cur & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD want = (DWORD)((n - done) > 0x40000000u ? 0x40000000u : (n - done));
        DWORD got = 0;
        if (!ReadFile(f->h, p + done, want, &got, &ov) || got == 0) return -1;
        done += got;
#else
        ssize_t r = pread(f->fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
#endif
    }
    return 0;
}

typedef struct {
    uint8_t *base;
    size_t   size;
#ifdef _WIN32
    HANDLE   hf;
    HANDLE   hm;
#else
    int      fd;
#endif
    int      is_open;
} n5_mmap_t;

static int n5_mmap_open(n5_mmap_t *m, const char *path) {
    memset(m, 0, sizeof(*m));
#ifdef _WIN32
    m->hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (m->hf == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER sz;
    GetFileSizeEx(m->hf, &sz);
    m->size = (size_t)sz.QuadPart;
    m->hm = CreateFileMappingA(m->hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!m->hm) { CloseHandle(m->hf); return -2; }
    m->base = (uint8_t *)MapViewOfFile(m->hm, FILE_MAP_READ, 0, 0, 0);
    if (!m->base) { CloseHandle(m->hm); CloseHandle(m->hf); return -3; }
    m->is_open = 1;
    return 0;
#else
    m->fd = open(path, O_RDONLY);
    if (m->fd < 0) return -1;
    struct stat st;
    if (fstat(m->fd, &st) != 0) { close(m->fd); m->fd = -1; return -2; }
    m->size = (size_t)st.st_size;
    m->base = (uint8_t *)mmap(NULL, m->size, PROT_READ, MAP_PRIVATE, m->fd, 0);
    if (m->base == MAP_FAILED) { m->base = NULL; close(m->fd); m->fd = -1; return -3; }
    m->is_open = 1;
    return 0;
#endif
}

static void n5_mmap_close(n5_mmap_t *m) {
    if (!m || !m->is_open) return;
#ifdef _WIN32
    if (m->base) UnmapViewOfFile(m->base);
    if (m->hm) CloseHandle(m->hm);
    if (m->hf && m->hf != INVALID_HANDLE_VALUE) CloseHandle(m->hf);
#else
    if (m->base) munmap(m->base, m->size);
    if (m->fd >= 0) close(m->fd);
#endif
    memset(m, 0, sizeof(*m));
}

/* Read /proc/meminfo MemAvailable in MiB on Linux/Android (returns -1 on Windows) */
static int n5_mem_available_mb(void) {
#if defined(__linux__)
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[256];
    int avail_mb = -1;
    while (fgets(line, sizeof(line), f)) {
        unsigned long kb = 0;
        if (sscanf(line, "MemAvailable: %lu kB", &kb) == 1) {
            avail_mb = (int)(kb / 1024ul);
            break;
        }
    }
    fclose(f);
    return avail_mb;
#else
    return -1;
#endif
}

/* ---------------- Persistent Thread Pool (Frequency-Aware Pinning + Work-Stealing!) ---------------- */
#define N5_MAX_THREADS 8
typedef void (*n5_fn_t)(int tid, int nt, void *ctx);

typedef struct n5_pool_s n5_pool_t;
typedef struct { n5_pool_t *p; int tid; } n5_parg_t;

struct n5_pool_s {
    int nt;
    int core_map[N5_MAX_THREADS];
    int io_cores[2];
    int n_io_cores;
    atomic_uint pin_epoch;
    atomic_int  active;
    n5_parg_t pargs[N5_MAX_THREADS];
    n5_fn_t fn;
    void *ctx;
    atomic_uint gen;
    atomic_uint done;
    atomic_uint sleeping;
    atomic_int stop;
#ifdef _WIN32
    HANDLE th[N5_MAX_THREADS];
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv;
#else
    pthread_t th[N5_MAX_THREADS];
#endif
};

static inline void n5_cpu_relax(void) {
#if defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    __asm__ volatile("pause" ::: "memory");
#else
    __asm__ volatile("" ::: "memory");
#endif
}

#if defined(__linux__)
static void n5_pin_this_thread_one(int cpu_id) {
    if (cpu_id < 0 || cpu_id >= 64) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static void n5_pin_this_thread_two(int c0, int c1) {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (c0 >= 0 && c0 < 64) CPU_SET(c0, &set);
    if (c1 >= 0 && c1 < 64) CPU_SET(c1, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static void n5_compute_core_order(int order[8], int freqs[8], int *out_ncpu) {
    int ncpu = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (ncpu < 1) ncpu = 1;
    if (ncpu > 8) ncpu = 8;
    for (int c = 0; c < ncpu; c++) {
        order[c] = c; freqs[c] = 0;
        char p[96];
        snprintf(p, sizeof(p), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_max_freq", c);
        FILE *f = fopen(p, "r");
        if (f) { if (fscanf(f, "%d", &freqs[c]) != 1) freqs[c] = 0; fclose(f); }
    }
    for (int i = 1; i < ncpu; i++) {
        int kc = order[i], kf = freqs[kc], j = i - 1;
        while (j >= 0 && freqs[order[j]] < kf) { order[j + 1] = order[j]; j--; }
        order[j + 1] = kc;
    }
    *out_ncpu = ncpu;
}
#endif

static void n5_pool_repin(n5_pool_t *p, int verbose) {
#if defined(__linux__)
    int order[8], freqs[8], ncpu = 0;
    n5_compute_core_order(order, freqs, &ncpu);
    if (ncpu >= 2 && freqs[order[0]] > 0) {
        for (int t = 0; t < p->nt; t++) p->core_map[t] = order[t % ncpu];
        if (ncpu > p->nt) {
            p->io_cores[0] = order[ncpu - 1];
            p->io_cores[1] = (ncpu - p->nt >= 2) ? order[ncpu - 2] : order[ncpu - 1];
            p->n_io_cores = (ncpu - p->nt >= 2) ? 2 : 1;
        } else {
            p->io_cores[0] = order[ncpu - 1];
            p->io_cores[1] = order[ncpu - 1];
            p->n_io_cores = 1;
        }
        atomic_fetch_add_explicit(&p->pin_epoch, 1u, memory_order_release);
        n5_pin_this_thread_one(p->core_map[0]);
        if (verbose) {
            fprintf(stderr, "[N5-CPU] Pinned %d compute threads to fastest cores [", p->nt);
            for (int t = 0; t < p->nt; t++) fprintf(stderr, "%s%d", t ? "," : "", p->core_map[t]);
            fprintf(stderr, "] (top=%d MHz, io_cores=%d,%d @ %d MHz)\n",
                    freqs[p->core_map[0]] / 1000, p->io_cores[0], p->io_cores[1], freqs[p->io_cores[0]] / 1000);
        }
    }
#else
    (void)p; (void)verbose;
#endif
}

static inline void n5_pool_set_active(n5_pool_t *p, int active) {
    if (p) atomic_store_explicit(&p->active, active ? 1 : 0, memory_order_release);
}

#ifdef _WIN32
static DWORD WINAPI n5_pool_worker(LPVOID v)
#else
static void *n5_pool_worker(void *v)
#endif
{
    n5_parg_t *a = (n5_parg_t *)v;
    n5_pool_t *p = a->p;
    int tid = a->tid;
    uint32_t last = 0;
#if defined(__linux__)
    uint32_t my_bit = 1u << tid;
    uint32_t my_pin = 0;
#endif
    for (;;) {
#if defined(__linux__)
        uint32_t pe = atomic_load_explicit(&p->pin_epoch, memory_order_acquire);
        if (pe != my_pin) {
            n5_pin_this_thread_one(p->core_map[tid]);
            my_pin = pe;
        }
#endif
        uint32_t g, spins = 0;
        while ((g = atomic_load_explicit(&p->gen, memory_order_acquire)) == last) {
            if (atomic_load_explicit(&p->stop, memory_order_acquire)) {
#ifdef _WIN32
                return 0;
#else
                return NULL;
#endif
            }
#if defined(__linux__)
            uint32_t slim = atomic_load_explicit(&p->active, memory_order_relaxed) ? 1500000u : 4000u;
            if (++spins < slim) {
                n5_cpu_relax();
            } else {
                atomic_fetch_or_explicit(&p->sleeping, my_bit, memory_order_seq_cst);
                if (atomic_load_explicit(&p->gen, memory_order_seq_cst) == last &&
                    !atomic_load_explicit(&p->stop, memory_order_relaxed)) {
                    syscall(SYS_futex, (uint32_t *)&p->gen, FUTEX_WAIT_PRIVATE, last, NULL, NULL, 0);
                }
                atomic_fetch_and_explicit(&p->sleeping, ~my_bit, memory_order_relaxed);
                spins = 0;
            }
#elif defined(_WIN32)
            if (++spins < 40000u) {
                n5_cpu_relax();
            } else {
                EnterCriticalSection(&p->cs);
                while (atomic_load_explicit(&p->gen, memory_order_acquire) == last &&
                       !atomic_load_explicit(&p->stop, memory_order_acquire)) {
                    SleepConditionVariableCS(&p->cv, &p->cs, 50);
                }
                LeaveCriticalSection(&p->cs);
                spins = 0;
            }
#else
            if (++spins < 200000u) n5_cpu_relax();
            else { sched_yield(); spins = 0; }
#endif
        }
        if (atomic_load_explicit(&p->stop, memory_order_acquire)) break;
        last = g;
        p->fn(tid, p->nt, p->ctx);
        atomic_fetch_add_explicit(&p->done, 1u, memory_order_release);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static void n5_pool_init(n5_pool_t *p, int nt) {
    memset(p, 0, sizeof(*p));
    if (nt < 1) nt = 1;
    if (nt > N5_MAX_THREADS) nt = N5_MAX_THREADS;
    p->nt = nt;
    atomic_store_explicit(&p->active, 1, memory_order_relaxed);
    for (int t = 0; t < N5_MAX_THREADS; t++) p->core_map[t] = -1;
    p->io_cores[0] = p->io_cores[1] = -1;
    n5_pool_repin(p, 1);
#ifdef _WIN32
    InitializeCriticalSection(&p->cs);
    InitializeConditionVariable(&p->cv);
    for (int t = 1; t < nt; t++) {
        p->pargs[t].p = p; p->pargs[t].tid = t;
        p->th[t] = CreateThread(NULL, 0, n5_pool_worker, &p->pargs[t], 0, NULL);
    }
#else
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 2 * 1024 * 1024);
    for (int t = 1; t < nt; t++) {
        p->pargs[t].p = p; p->pargs[t].tid = t;
        pthread_create(&p->th[t], &attr, n5_pool_worker, &p->pargs[t]);
    }
    pthread_attr_destroy(&attr);
#endif
}

static void n5_pool_run(n5_pool_t *p, n5_fn_t fn, void *ctx) {
    if (p->nt <= 1) { fn(0, 1, ctx); return; }
    p->fn = fn;
    p->ctx = ctx;
    atomic_store_explicit(&p->done, 0u, memory_order_relaxed);
    atomic_fetch_add_explicit(&p->gen, 1u, memory_order_seq_cst);
#if defined(__linux__)
    if (atomic_load_explicit(&p->sleeping, memory_order_seq_cst) != 0u) {
        syscall(SYS_futex, (uint32_t *)&p->gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
    }
#elif defined(_WIN32)
    WakeAllConditionVariable(&p->cv);
#endif
    fn(0, p->nt, ctx);
    uint32_t want = (uint32_t)(p->nt - 1);
    while (atomic_load_explicit(&p->done, memory_order_acquire) < want) n5_cpu_relax();
}

static void n5_pool_destroy(n5_pool_t *p) {
    if (!p || p->nt <= 0) return;
    atomic_store_explicit(&p->stop, 1, memory_order_seq_cst);
#if defined(__linux__)
    syscall(SYS_futex, (uint32_t *)&p->gen, FUTEX_WAKE_PRIVATE, INT_MAX, NULL, NULL, 0);
    for (int t = 1; t < p->nt; t++) pthread_join(p->th[t], NULL);
#elif defined(_WIN32)
    WakeAllConditionVariable(&p->cv);
    for (int t = 1; t < p->nt; t++) { WaitForSingleObject(p->th[t], INFINITE); CloseHandle(p->th[t]); }
    DeleteCriticalSection(&p->cs);
#else
    for (int t = 1; t < p->nt; t++) pthread_join(p->th[t], NULL);
#endif
    p->nt = 0;
}

/* ---------------- Lock-Free Appendable 256-Slot O_DIRECT I/O Ring (Zero Lookahead Stalls!) ---------------- */
#define N5_IO_RING_CAP  256u
#define N5_IO_RING_MASK (N5_IO_RING_CAP - 1u)

typedef struct {
    int         global_exp;
    uint8_t     whole;      /* 1 = read exp_stride, 0 = read slice_bytes */
    uint8_t     is_s1;      /* when whole==0: 0=W1 slice, 1=W2 slice */
    uint8_t    *dst;        /* base buffer (4096B-aligned) */
    atomic_int *done_ptr;   /* set to 1 (OK), -1 (err), or 2 (cancelled) */
    atomic_int *cancel_ptr; /* optional non-blocking cancel flag */
} n5_io_desc_t;

typedef struct {
    const n5_file_t *exp_file;
    const n5_pool_t *cpu_pool; /* for pinning I/O workers to non-compute cores! */
    uint32_t         slice_bytes;
    uint32_t         exp_stride;
    n5_io_desc_t     ring[N5_IO_RING_CAP];
    atomic_uint      head;
    atomic_uint      tail;
    atomic_int       in_flight;
    atomic_int       sleeping;
    atomic_int       io_err;
    atomic_int       stop;
#ifdef _WIN32
    HANDLE th[N5_IO_THREADS];
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv;
#else
    pthread_t th[N5_IO_THREADS];
    pthread_mutex_t mu;
    pthread_cond_t  cv;
#endif
} n5_iopool_t;

#ifdef _WIN32
static DWORD WINAPI n5_io_worker(LPVOID arg)
#else
static void *n5_io_worker(void *arg)
#endif
{
    n5_iopool_t *io = (n5_iopool_t *)arg;
#if defined(__linux__)
    uint32_t my_pin = 0;
#endif
    for (;;) {
#if defined(__linux__)
        if (io->cpu_pool) {
            uint32_t pe = atomic_load_explicit(&io->cpu_pool->pin_epoch, memory_order_acquire);
            if (pe != my_pin && io->cpu_pool->io_cores[0] >= 0) {
                n5_pin_this_thread_two(io->cpu_pool->io_cores[0], io->cpu_pool->io_cores[1]);
                my_pin = pe;
            }
        }
#endif
        uint32_t h = atomic_load_explicit(&io->head, memory_order_acquire);
        uint32_t t = atomic_load_explicit(&io->tail, memory_order_acquire);
        if (h == t) {
            if (atomic_load_explicit(&io->stop, memory_order_acquire)) break;
            /* Brief spin to catch back-to-back enqueues without syscall latency */
            int got_work = 0;
            for (int sp = 0; sp < 16000; sp++) {
                if (atomic_load_explicit(&io->tail, memory_order_acquire) !=
                    atomic_load_explicit(&io->head, memory_order_acquire) ||
                    atomic_load_explicit(&io->stop, memory_order_relaxed)) { got_work = 1; break; }
                n5_cpu_relax();
            }
            if (got_work) continue;
#ifdef _WIN32
            EnterCriticalSection(&io->cs);
            atomic_fetch_add_explicit(&io->sleeping, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&io->head, memory_order_acquire) ==
                   atomic_load_explicit(&io->tail, memory_order_acquire) &&
                   !atomic_load_explicit(&io->stop, memory_order_acquire)) {
                SleepConditionVariableCS(&io->cv, &io->cs, INFINITE);
            }
            atomic_fetch_sub_explicit(&io->sleeping, 1, memory_order_relaxed);
            LeaveCriticalSection(&io->cs);
#else
            pthread_mutex_lock(&io->mu);
            atomic_fetch_add_explicit(&io->sleeping, 1, memory_order_seq_cst);
            while (atomic_load_explicit(&io->head, memory_order_acquire) ==
                   atomic_load_explicit(&io->tail, memory_order_acquire) &&
                   !atomic_load_explicit(&io->stop, memory_order_acquire)) {
                pthread_cond_wait(&io->cv, &io->mu);
            }
            atomic_fetch_sub_explicit(&io->sleeping, 1, memory_order_relaxed);
            pthread_mutex_unlock(&io->mu);
#endif
            continue;
        }
        if (!atomic_compare_exchange_weak_explicit(&io->head, &h, h + 1u,
                                                   memory_order_acq_rel, memory_order_relaxed)) {
            continue;
        }
        n5_io_desc_t d = io->ring[h & N5_IO_RING_MASK];
        if (d.cancel_ptr && atomic_load_explicit(d.cancel_ptr, memory_order_relaxed)) {
            if (d.done_ptr) atomic_store_explicit(d.done_ptr, 2, memory_order_release);
        } else {
            uint64_t off = (uint64_t)d.global_exp * (uint64_t)io->exp_stride +
                           ((!d.whole && d.is_s1) ? (uint64_t)io->slice_bytes : 0ULL);
            uint8_t *dst = d.dst + ((!d.whole && d.is_s1) ? io->slice_bytes : 0u);
            size_t   len = d.whole ? (size_t)io->exp_stride : (size_t)io->slice_bytes;
            int rc = n5_file_pread(io->exp_file, dst, len, off);
            if (rc != 0) atomic_store_explicit(&io->io_err, 1, memory_order_release);
            if (d.done_ptr) atomic_store_explicit(d.done_ptr, rc == 0 ? 1 : -1, memory_order_release);
        }
        atomic_fetch_sub_explicit(&io->in_flight, 1, memory_order_release);
    }
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static void n5_iopool_init(n5_iopool_t *io, const n5_file_t *ef, const n5_pool_t *cp,
                           uint32_t slice_bytes, uint32_t exp_stride) {
    memset(io, 0, sizeof(*io));
    io->exp_file = ef;
    io->cpu_pool = cp;
    io->slice_bytes = slice_bytes;
    io->exp_stride = exp_stride;
#ifdef _WIN32
    InitializeCriticalSection(&io->cs);
    InitializeConditionVariable(&io->cv);
    for (int t = 0; t < N5_IO_THREADS; t++)
        io->th[t] = CreateThread(NULL, 0, n5_io_worker, io, 0, NULL);
#else
    pthread_mutex_init(&io->mu, NULL);
    pthread_cond_init(&io->cv, NULL);
    for (int t = 0; t < N5_IO_THREADS; t++)
        pthread_create(&io->th[t], NULL, n5_io_worker, io);
#endif
}

static inline void n5_iopool_wake(n5_iopool_t *io) {
    if (atomic_load_explicit(&io->sleeping, memory_order_seq_cst) > 0) {
#ifdef _WIN32
        EnterCriticalSection(&io->cs);
        WakeAllConditionVariable(&io->cv);
        LeaveCriticalSection(&io->cs);
#else
        pthread_mutex_lock(&io->mu);
        pthread_cond_broadcast(&io->cv);
        pthread_mutex_unlock(&io->mu);
#endif
    }
}

/* Append a single descriptor to the lock-free ring (never blocks existing in-flight jobs!) */
static inline void n5_iopool_enqueue(n5_iopool_t *io, int global_exp, uint8_t whole, uint8_t is_s1,
                                     uint8_t *dst, atomic_int *done_ptr, atomic_int *cancel_ptr) {
    /* Backpressure only if ring is completely full (256 pending descriptors) */
    uint32_t t = atomic_load_explicit(&io->tail, memory_order_relaxed);
    while ((t - atomic_load_explicit(&io->head, memory_order_acquire)) >= (N5_IO_RING_CAP - 1u)) {
        n5_cpu_relax();
    }
    io->ring[t & N5_IO_RING_MASK] = (n5_io_desc_t){ global_exp, whole, is_s1, dst, done_ptr, cancel_ptr };
    atomic_fetch_add_explicit(&io->in_flight, 1, memory_order_relaxed);
    atomic_store_explicit(&io->tail, t + 1u, memory_order_release);
}

static void n5_iopool_wait_all(n5_iopool_t *io) {
    while (atomic_load_explicit(&io->in_flight, memory_order_acquire) > 0) n5_cpu_relax();
}

static void n5_iopool_destroy(n5_iopool_t *io) {
    n5_iopool_wait_all(io);
#ifdef _WIN32
    EnterCriticalSection(&io->cs);
    atomic_store_explicit(&io->stop, 1, memory_order_seq_cst);
    WakeAllConditionVariable(&io->cv);
    LeaveCriticalSection(&io->cs);
    for (int t = 0; t < N5_IO_THREADS; t++) { WaitForSingleObject(io->th[t], INFINITE); CloseHandle(io->th[t]); }
    DeleteCriticalSection(&io->cs);
#else
    pthread_mutex_lock(&io->mu);
    atomic_store_explicit(&io->stop, 1, memory_order_seq_cst);
    pthread_cond_broadcast(&io->cv);
    pthread_mutex_unlock(&io->mu);
    for (int t = 0; t < N5_IO_THREADS; t++) pthread_join(io->th[t], NULL);
    pthread_cond_destroy(&io->cv);
    pthread_mutex_destroy(&io->mu);
#endif
}

/* ---------------- Hexagon v79 NPU Runtime (Tile32 DMA + VTCM Preload + HMX FP16!) ---------------- */
#ifdef N5_HAS_NPU
#define N5_CDSP_DOMAIN     3
#define N5_DSPRPC_UNSIGNED 2
#define N5_SCALARS(m,i,o)  ((((uint32_t)(m))<<24)|(((uint32_t)(i))<<16)|(((uint32_t)(o))<<8))
typedef uint64_t n5_handle64;
typedef union { struct { void *pv; size_t nLen; } buf; uint32_t h; } n5_rarg;
struct n5_umod { int domain; int enable; };

typedef struct {
    uint8_t *host;
    size_t   size;
    int      fd;
    uint32_t dsp_va;
} n5_chunk_t;

typedef struct {
    int enabled;
    int hmx_enabled;
    void *lib;
    n5_handle64 handle;
    void *dq;
    int (*h_invoke)(n5_handle64, uint32_t, n5_rarg *);
    int (*h_close)(n5_handle64);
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
    int (*dq_read_nb)(void *, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *);
    uint32_t *ctrl_in, *ctrl_out;
    uint8_t  *io_buf;
    int       io_fd;
    int       io_mapped;
    uint32_t  io_va;
    uint32_t  seq;
    n5_chunk_t chunks[28];
    int        n_chunks;
    uint8_t   *cur_host;
    uint32_t   cur_va;
    size_t     cur_used;
    size_t     cur_cap;
    uint64_t   hmx_ok;
    uint64_t   hmx_fb;
} n5_npu_t;

static int n5_npu_dq_read_fast(n5_npu_t *n, q4_npu_resp_t *resp) {
    uint32_t rf = 0, nb = 0, ml = 0;
    struct q4_dq_buffer rxb[4];
    memset(resp, 0, sizeof(*resp));
    if (n->dq_read_nb) {
        for (int spin = 0; spin < 2500000; spin++) {
            int rc = n->dq_read_nb(n->dq, &rf, 4, &nb, rxb, sizeof(*resp), &ml, (uint8_t *)resp);
            if (rc == 0) return 0;
            n5_cpu_relax();
        }
    }
    return n->dq_read(n->dq, &rf, 4, &nb, rxb, sizeof(*resp), &ml, (uint8_t *)resp, Q4_DQ_TIMEOUT_NONE);
}

static int n5_npu_dq_call(n5_npu_t *n, q4_npu_cmd_t *cmd, struct q4_dq_buffer *txb, uint32_t n_txb) {
    cmd->hdr.seq = ++n->seq;
    uint32_t wf = Q4_DQ_PKT_MESSAGE | (n_txb ? Q4_DQ_PKT_BUFFERS : 0u);
    if (n->dq_write(n->dq, wf, n_txb, txb, sizeof(*cmd), (const uint8_t *)cmd, Q4_DQ_TIMEOUT_NONE) != 0) return -1;
    q4_npu_resp_t resp;
    if (n5_npu_dq_read_fast(n, &resp) != 0) return -2;
    return resp.status;
}

static int n5_npu_map_chunk(n5_npu_t *n, size_t bytes, n5_chunk_t *out) {
    if (n->n_chunks >= 28) return -1;
    size_t sz = (bytes + 4095u) & ~4095u;
    void *p = n->rpcmem_alloc(25, 1, (int)sz);
    if (!p) return -2;
    int fd = n->rpcmem_to_fd(p);
    if (n->fastrpc_mmap(N5_CDSP_DOMAIN, fd, p, 0, sz, 3) != 0) { n->rpcmem_free(p); return -3; }
    n->ctrl_in[0] = (uint32_t)fd;
    n->ctrl_in[1] = (uint32_t)sz;
    n5_rarg pa[2] = { {.buf={n->ctrl_in, 16}}, {.buf={n->ctrl_out, 16}} };
    if (n->h_invoke(n->handle, N5_SCALARS(3, 1, 1), pa) != 0 || n->ctrl_out[0] != 0 || n->ctrl_out[1] == 0) {
        n->fastrpc_munmap(N5_CDSP_DOMAIN, fd, p, sz);
        n->rpcmem_free(p);
        return -4;
    }
    n5_chunk_t c = { (uint8_t *)p, sz, fd, n->ctrl_out[1] };
    n->chunks[n->n_chunks++] = c;
    *out = c;
    return 0;
}

static void n5_npu_flush_all_chunks(n5_npu_t *n) {
    for (int i = 0; i < n->n_chunks; i++) {
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.hdr.op = Q4_OP_NOP;
        struct q4_dq_buffer b = { (uint32_t)n->chunks[i].fd, (uint32_t)n->chunks[i].size, 0,
                                  Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        n5_npu_dq_call(n, &cmd, &b, 1);
    }
}

static void n5_npu_shutdown(n5_npu_t *n) {
    if (!n) return;
    if (n->enabled) {
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.hdr.op = Q4_OP_STOP;
        n5_npu_dq_call(n, &cmd, NULL, 0);
        n->h_invoke(n->handle, N5_SCALARS(4, 0, 0), NULL);
    }
    if (n->dq && n->dq_close) n->dq_close(n->dq);
    for (int i = 0; i < n->n_chunks; i++) {
        n->fastrpc_munmap(N5_CDSP_DOMAIN, n->chunks[i].fd, n->chunks[i].host, n->chunks[i].size);
        n->rpcmem_free(n->chunks[i].host);
    }
    if (n->io_buf && n->fastrpc_munmap && n->io_mapped) n->fastrpc_munmap(N5_CDSP_DOMAIN, n->io_fd, n->io_buf, Q4_NPU_IO_TOTAL);
    if (n->io_buf && n->rpcmem_free) n->rpcmem_free(n->io_buf);
    if (n->ctrl_in && n->rpcmem_free) n->rpcmem_free(n->ctrl_in);
    if (n->ctrl_out && n->rpcmem_free) n->rpcmem_free(n->ctrl_out);
    if (n->handle && n->h_close) n->h_close(n->handle);
#ifndef N5_EMBEDDED
    if (n->rpcmem_deinit) n->rpcmem_deinit();
    if (n->lib) dlclose(n->lib);
#endif
    memset(n, 0, sizeof(*n));
}

static int n5_npu_init(n5_npu_t *n, const char *skel_dir) {
    memset(n, 0, sizeof(*n));
    if (skel_dir && skel_dir[0]) {
        char eb[1024];
        snprintf(eb, sizeof(eb), "%s;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp", skel_dir);
        setenv("ADSP_LIBRARY_PATH", eb, 1);
        setenv("DSP_LIBRARY_PATH", eb, 1);
    }
#ifdef HEXA_JNI_LIB
    n->lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!n->lib) n->lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
#else
    n->lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!n->lib) n->lib = dlopen("libcdsprpc.so", RTLD_NOW);
#endif
    if (!n->lib) return -1;
    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(n->lib, "remote_session_control");
    int (*h_open)(const char *, n5_handle64 *) = dlsym(n->lib, "remote_handle64_open");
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
    n->dq_read_nb = dlsym(n->lib, "dspqueue_read_noblock");
    if (!sess_ctrl || !h_open || !n->h_invoke || !rpcmem_init || !n->dq_create || !n->dq_write || !n->dq_read)
        goto fail;

    struct n5_umod umod = { N5_CDSP_DOMAIN, 1 };
    if (sess_ctrl(N5_DSPRPC_UNSIGNED, &umod, sizeof(umod)) != 0) goto fail;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &n->handle) != 0) goto fail;
    rpcmem_init();
    n->ctrl_in  = (uint32_t *)n->rpcmem_alloc(25, 1, 64);
    n->ctrl_out = (uint32_t *)n->rpcmem_alloc(25, 1, 64);
    n->io_buf   = (uint8_t  *)n->rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    if (!n->ctrl_in || !n->ctrl_out || !n->io_buf) goto fail;
    n->io_fd = n->rpcmem_to_fd(n->io_buf);
    if (n->fastrpc_mmap(N5_CDSP_DOMAIN, n->io_fd, n->io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) goto fail;
    n->io_mapped = 1;
    uint64_t qid = 0;
    if (n->dq_create(N5_CDSP_DOMAIN, 0, 16384, 16384, NULL, NULL, NULL, &n->dq) != 0) goto fail;
    if (n->dq_export(n->dq, &qid) != 0) goto fail;

    /* Enable Direct FP16 HMX (0x484d5803u): preserves 4.6875 MiB VTCM for ALL 32x gdp_wo (2.53 MiB)
     * preloads AND unlocks Q4_OP_HMX_FP16_GEMM directly on Tile32 weights for B=16..64 prefill! */
    n->ctrl_in[0] = (uint32_t)(qid & 0xffffffffu);
    n->ctrl_in[1] = (uint32_t)(qid >> 32);
    n->ctrl_in[2] = (uint32_t)n->io_fd;
    n->ctrl_in[3] = Q4_NPU_IO_TOTAL;
    n->ctrl_in[4] = Q4_HMX_FP16;
    n5_rarg pa[2] = { {.buf={n->ctrl_in, 32}}, {.buf={n->ctrl_out, 32}} };
    if (n->h_invoke(n->handle, N5_SCALARS(2, 1, 1), pa) != 0 || n->ctrl_out[3] != 0 || n->ctrl_out[4] == 0) goto fail;
    n->io_va = n->ctrl_out[4];
    n->hmx_enabled = (n->ctrl_out[5] == Q4_HMX_FP16) ? 1 : 0;
    n->enabled = 1;
    fprintf(stderr, "[N5-NPU] Hexagon v79 ready: threads=%u vtcm=%.1f MiB pwr=0x%x hmx=%d noblock=%d io_va=0x%08x\n",
            n->ctrl_out[0], n->ctrl_out[1] / (1024.0 * 1024.0), n->ctrl_out[2], n->hmx_enabled,
            n->dq_read_nb ? 1 : 0, n->io_va);
    return 0;
fail:
    n5_npu_shutdown(n);
    return -1;
}

/* Right-sized Tile32 staging with C1 fix (never leaves c uninitialized!) & low VA slack */
static uint32_t n5_npu_stage_tile32_rows(n5_npu_t *n, const uint8_t *w_bytes, const uint16_t *s,
                                         const uint16_t *b, int M, int K, size_t pref_chunk_mb) {
    if (!n->enabled || (M & 31) != 0 || (K & 255) != 0 || K < 256 || K > 8192) return 0;
    size_t need = q4_tile32_mat_bytes((uint32_t)M, (uint32_t)K);
    size_t aligned = (need + 127u) & ~127u;
    if (!n->cur_host || n->cur_used + aligned > n->cur_cap) {
        size_t pref = pref_chunk_mb * 1024u * 1024u;
        size_t chunk_sz = aligned > pref ? aligned : pref;
        n5_chunk_t c; memset(&c, 0, sizeof(c));
        if (n5_npu_map_chunk(n, chunk_sz, &c) != 0) {
            if (chunk_sz <= aligned || n5_npu_map_chunk(n, aligned, &c) != 0) return 0;
        }
        n->cur_host = c.host;
        n->cur_va   = c.dsp_va;
        n->cur_used = 0;
        n->cur_cap  = c.size;
    }
    uint8_t *dst = n->cur_host + n->cur_used;
    uint32_t va  = n->cur_va + (uint32_t)n->cur_used;
    q4_tile32_pack_matrix(w_bytes, s, b, (uint32_t)M, (uint32_t)K, dst);
    n->cur_used += aligned;
    return va;
}

static int n5_npu_preload_vtcm(n5_npu_t *n, uint32_t w_va, uint32_t bytes) {
    if (!n->enabled || !w_va) return -1;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.preload.op = Q4_OP_PRELOAD_VTCM;
    cmd.preload.src_va = w_va;
    cmd.preload.bytes = bytes;
    return n5_npu_dq_call(n, &cmd, NULL, 0);
}

static int n5_npu_tile32_start(n5_npu_t *n, uint32_t w_va, int M, int K, const float *x,
                               uint32_t x_off, uint32_t y_off) {
    size_t x_bytes = (size_t)K * sizeof(float);
    memcpy(n->io_buf + x_off, x, x_bytes);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
    cmd.gemv.seq = ++n->seq;
    cmd.gemv.in_dim = (uint32_t)K;
    cmd.gemv.group_size = 64u;
    cmd.gemv.n_mats = 1u;
    cmd.gemv.x_off = x_off;
    cmd.gemv.batch = 1u;
    cmd.gemv.mats[0].w_va = w_va;
    cmd.gemv.mats[0].out_dim = (uint32_t)M;
    cmd.gemv.mats[0].y_off = y_off;
    struct q4_dq_buffer txb = { (uint32_t)n->io_fd, (uint32_t)x_bytes, x_off,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    return n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 1, &txb,
                       sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE);
}

static int n5_npu_tile32_finish(n5_npu_t *n, int M, uint32_t y_off, float *y) {
    q4_npu_resp_t resp;
    if (n5_npu_dq_read_fast(n, &resp) != 0) return -1;
    if (resp.status != 0) return resp.status;
    if (y) memcpy(y, n->io_buf + y_off, (size_t)M * sizeof(float));
    return 0;
}

/* Single-call 4-shard lm_head (4 x 65536 x 3072 = 262,144 FP32 logits, zero 432 MiB VA hole!) */
static int n5_npu_lm_head_b1(n5_npu_t *n, const uint32_t lm_va[4], const float *x, float **out_zero_copy) {
    size_t x_bytes = (size_t)N5_DIM * sizeof(float);
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, x_bytes);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
    cmd.gemv.seq = ++n->seq;
    cmd.gemv.in_dim = N5_DIM;
    cmd.gemv.group_size = 64u;
    cmd.gemv.n_mats = 4u;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.batch = 1u;
    for (int s = 0; s < 4; s++) {
        cmd.gemv.mats[s].w_va = lm_va[s];
        cmd.gemv.mats[s].out_dim = 65536u;
        cmd.gemv.mats[s].y_off = Q4_NPU_IO_Y_OFF + (uint32_t)s * 65536u * 4u;
    }
    struct q4_dq_buffer txb = { (uint32_t)n->io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    if (n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 1, &txb,
                    sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE) != 0) return -1;
    q4_npu_resp_t resp;
    if (n5_npu_dq_read_fast(n, &resp) != 0 || resp.status != 0) return -2;
    *out_zero_copy = (float *)(n->io_buf + Q4_NPU_IO_Y_OFF);
    return 0;
}

/* Batched Q4 Tile32 / Direct FP16 HMX GEMM for prefill (B = 1..64)! */
static int n5_npu_q4_gemm(n5_npu_t *n, uint32_t w_va, int M, int K, int B, const float *X, float *Y) {
    if (!n->enabled || !w_va || B <= 0) return -1;
    /* Use Direct FP16 HMX for B >= 16 (reads exact Tile32 weights when s_va=b_va=0!) */
    if (n->hmx_enabled && B >= 16 && B <= 64) {
        uint32_t x_bytes = (uint32_t)((size_t)B * (size_t)K * 2u);
        uint32_t y_off   = (x_bytes + 127u) & ~127u;
        uint32_t y_bytes = (uint32_t)((size_t)B * (size_t)M * 2u);
        if (y_off + y_bytes <= Q4_NPU_IO_TOTAL) {
            uint16_t *xh = (uint16_t *)(n->io_buf);
            size_t nx = (size_t)B * (size_t)K;
            n5_f32_to_fp16_buf(X, xh, nx);
            q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
            cmd.gemv.op = Q4_OP_HMX_FP16_GEMM;
            cmd.gemv.seq = ++n->seq;
            cmd.gemv.in_dim = (uint32_t)K;
            cmd.gemv.group_size = Q4_HMX_GS_PACK(64, 4, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16 | Q4_HMX_F_USE_DMA);
            cmd.gemv.n_mats = 1u;
            cmd.gemv.x_off = 0u;
            cmd.gemv.batch = (uint32_t)B;
            cmd.gemv.mats[0].w_va = w_va;
            cmd.gemv.mats[0].s_va = 0u;
            cmd.gemv.mats[0].b_va = 0u;
            cmd.gemv.mats[0].out_dim = (uint32_t)M;
            cmd.gemv.mats[0].y_off = y_off;
            struct q4_dq_buffer txb = { (uint32_t)n->io_fd, (x_bytes + 127u) & ~127u, 0u,
                                        Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            if (n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 1, &txb,
                            sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE) == 0) {
                q4_npu_resp_t resp;
                if (n5_npu_dq_read_fast(n, &resp) == 0 && resp.status == 0) {
                    const uint16_t *yh = (const uint16_t *)(n->io_buf + y_off);
                    size_t ny = (size_t)B * (size_t)M;
                    n5_fp16_to_f32_buf(yh, Y, ny);
                    n->hmx_ok++;
                    return 0;
                }
                n->hmx_fb++;
            }
        }
    }
    /* Tile32 DMA batched FP32 fallback (chunked so X <= 256 KiB and Y <= 4.25 MiB) */
    int max_bx = (int)(Q4_NPU_IO_Y_OFF / ((size_t)K * 4u));
    int max_by = (int)((Q4_NPU_IO_TOTAL - Q4_NPU_IO_Y_OFF) / ((size_t)M * 4u));
    int step = max_bx < max_by ? max_bx : max_by;
    if (step > 64) step = 64;
    if (step < 1) return -1;
    for (int b0 = 0; b0 < B; b0 += step) {
        int nb = (B - b0 < step) ? (B - b0) : step;
        size_t xb = (size_t)nb * (size_t)K * 4u;
        size_t yb = (size_t)nb * (size_t)M * 4u;
        memcpy(n->io_buf + Q4_NPU_IO_X_OFF, X + (size_t)b0 * K, xb);
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
        cmd.gemv.seq = ++n->seq;
        cmd.gemv.in_dim = (uint32_t)K;
        cmd.gemv.group_size = 64u;
        cmd.gemv.n_mats = 1u;
        cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
        cmd.gemv.batch = (uint32_t)nb;
        cmd.gemv.mats[0].w_va = w_va;
        cmd.gemv.mats[0].out_dim = (uint32_t)M;
        cmd.gemv.mats[0].y_off = Q4_NPU_IO_Y_OFF;
        struct q4_dq_buffer txb = { (uint32_t)n->io_fd, (uint32_t)xb, Q4_NPU_IO_X_OFF,
                                    Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        if (n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 1, &txb,
                        sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE) != 0) return -1;
        q4_npu_resp_t resp;
        if (n5_npu_dq_read_fast(n, &resp) != 0 || resp.status != 0) return -2;
        memcpy(Y + (size_t)b0 * M, n->io_buf + Q4_NPU_IO_Y_OFF, yb);
    }
    return 0;
}
#endif

/* ---------------- Zero-Copy O(1) Pointer-Swap W-TinyLFU Cache + .m5hot ---------------- */
#define N5_MAX_CACHE_SLOTS 4096

typedef struct {
    int       n_slots;
    int       used_slots;
    uint32_t  exp_stride;
    int       slot_exp[N5_MAX_CACHE_SLOTS];
    uint8_t  *slot_ptrs[N5_MAX_CACHE_SLOTS];
    uint8_t   pinned[N5_MAX_CACHE_SLOTS];
    int16_t   exp_to_slot[N5_TOTAL_EXPERTS];
    uint8_t   freq[N5_TOTAL_EXPERTS];
    uint32_t  last_use[N5_MAX_CACHE_SLOTS];
    uint8_t  *backing_pool; /* contiguous pool split into n_slots pointers for clean free */
    uint32_t  tick;
    uint64_t  hits;
    uint64_t  misses;
} n5_ecache_t;

static int n5_ecache_init(n5_ecache_t *ec, int cache_mb, uint32_t exp_stride) {
    memset(ec, 0, sizeof(*ec));
    ec->exp_stride = exp_stride;
    int slots = (int)(((uint64_t)cache_mb * 1024ULL * 1024ULL) / (uint64_t)exp_stride);
    if (slots > N5_MAX_CACHE_SLOTS) slots = N5_MAX_CACHE_SLOTS;
    if (slots < 16) slots = 16;
    ec->n_slots = slots;
    for (int i = 0; i < N5_TOTAL_EXPERTS; i++) ec->exp_to_slot[i] = -1;
    for (int i = 0; i < slots; i++) ec->slot_exp[i] = -1;
    /* Allocate each slot individually 4096B-aligned so O(1) pointer swap with cold_ptrs is 100% leak-free! */
    for (int i = 0; i < slots; i++) {
        ec->slot_ptrs[i] = (uint8_t *)n5_aligned_alloc(4096, exp_stride);
        if (!ec->slot_ptrs[i]) {
            ec->n_slots = i;
            break;
        }
    }
    return (ec->n_slots >= 16) ? 0 : -1;
}

static void n5_ecache_free(n5_ecache_t *ec) {
    for (int i = 0; i < ec->n_slots; i++) {
        n5_aligned_free(ec->slot_ptrs[i]);
        ec->slot_ptrs[i] = NULL;
    }
    ec->n_slots = 0;
}

static inline void n5_ecache_touch(n5_ecache_t *ec, int gexp) {
    if (ec->freq[gexp] < 255) ec->freq[gexp]++;
    if ((++ec->tick & 0x3FFFFu) == 0u) {
        for (int i = 0; i < N5_TOTAL_EXPERTS; i++) ec->freq[i] >>= 1;
    }
}

/* Zero-copy O(1) pointer-swap admission (0 bytes copied vs 3.34 MB memcpy!) */
static void n5_ecache_maybe_admit_swap(n5_ecache_t *ec, int gexp, uint8_t **src_ptr_io) {
    if (ec->exp_to_slot[gexp] >= 0) return;
    int victim = -1;
    if (ec->used_slots < ec->n_slots) {
        victim = ec->used_slots++;
    } else {
        if (ec->freq[gexp] < 2) return; /* 2-hit admission filter */
        uint32_t oldest = 0xFFFFFFFFu;
        int base = (int)(ec->tick % (uint32_t)ec->n_slots);
        for (int k = 0; k < 12; k++) {
            int s = (base + k * 97) % ec->n_slots;
            if (ec->pinned[s]) continue;
            if (ec->last_use[s] < oldest) { oldest = ec->last_use[s]; victim = s; }
        }
        if (victim < 0) return;
        int old_e = ec->slot_exp[victim];
        if (old_e >= 0 && ec->freq[gexp] < ec->freq[old_e]) return;
        if (old_e >= 0) ec->exp_to_slot[old_e] = -1;
    }
    /* O(1) pointer swap! */
    uint8_t *old_buf = ec->slot_ptrs[victim];
    ec->slot_ptrs[victim] = *src_ptr_io;
    *src_ptr_io = old_buf;
    ec->slot_exp[victim] = gexp;
    ec->exp_to_slot[gexp] = (int16_t)victim;
    ec->last_use[victim] = ec->tick;
}

static int n5_ec_save_hot(const n5_ecache_t *ec, const char *path) {
    int32_t ids[N5_MAX_CACHE_SLOTS];
    int cnt = 0;
    for (int i = 0; i < ec->used_slots && cnt < N5_MAX_CACHE_SLOTS; i++) {
        if (ec->slot_exp[i] >= 0) ids[cnt++] = ec->slot_exp[i];
    }
    if (cnt == 0) return 0;
    /* Sort ascending LBA order so reload is 100% sequential UFS 4.0 @ ~3.2 GB/s */
    for (int i = 1; i < cnt; i++) {
        int32_t k = ids[i]; int j = i - 1;
        while (j >= 0 && ids[j] > k) { ids[j + 1] = ids[j]; j--; }
        ids[j + 1] = k;
    }
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t hdr[2] = { 0x544F4835u /* "5HOT" */, (uint32_t)cnt };
    fwrite(hdr, 4, 2, f);
    fwrite(ids, sizeof(int32_t), (size_t)cnt, f);
    fclose(f);
    return cnt;
}

static int n5_ec_prewarm(n5_ecache_t *ec, n5_iopool_t *io, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t hdr[2] = {0, 0};
    if (fread(hdr, 4, 2, f) != 2 || hdr[0] != 0x544F4835u) { fclose(f); return 0; }
    int n = (int)hdr[1];
    if (n > ec->n_slots) n = ec->n_slots;
    int32_t *ids = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (!ids) { fclose(f); return 0; }
    int got = (int)fread(ids, sizeof(int32_t), (size_t)n, f);
    fclose(f);

    double t0 = n5_now_s();
    int loaded = 0;
    atomic_int done_flags[128];
    for (int base = 0; base < got; base += 128) {
        int nb = (got - base > 128) ? 128 : (got - base);
        int jc = 0;
        for (int i = 0; i < nb; i++) {
            int gexp = ids[base + i];
            if (gexp < 0 || gexp >= N5_TOTAL_EXPERTS || ec->exp_to_slot[gexp] >= 0) continue;
            if (ec->used_slots >= ec->n_slots) break;
            int slot = ec->used_slots++;
            ec->slot_exp[slot] = gexp;
            ec->exp_to_slot[gexp] = (int16_t)slot;
            ec->freq[gexp] = 4;
            ec->last_use[slot] = ++ec->tick;
            atomic_store_explicit(&done_flags[jc], 0, memory_order_relaxed);
            n5_iopool_enqueue(io, gexp, 1, 0, ec->slot_ptrs[slot], &done_flags[jc], NULL);
            jc++;
            loaded++;
            if ((jc & 7) == 4) n5_iopool_wake(io);
        }
        if (jc > 0) { n5_iopool_wake(io); n5_iopool_wait_all(io); }
    }
    free(ids);
    double dt = n5_now_s() - t0;
    fprintf(stderr, "[N5] Prewarmed %d hot experts (%.2f GiB) in %.2fs (%.2f GB/s)\n",
            loaded, (loaded * (double)ec->exp_stride) / (1024.0 * 1024.0 * 1024.0),
            dt, (loaded * (double)ec->exp_stride) / (1e9 * (dt > 1e-6 ? dt : 1e-6)));
    return loaded;
}

/* ---------------- Block, Scratch & Model Structures ---------------- */
typedef struct {
    int  bidx;
    char mkind; /* 'M' = GDP, '*' = DSA */
    char fkind; /* ' ' = none, '-' = Dense FFN, 'E' = Shortcut MoE */
    int  gdp_idx;
    int  dsa_idx;
    int  moe_idx;

    const float *att_r, *att_w, *att_ret, *att_norm;
    n5_q4_t   gdp_qkvg, gdp_wo;
    n5_bf16_t gdp_db;
    const float *gdp_conv, *gdp_alog, *gdp_dtbias, *gdp_onorm;

    n5_q4_t   dsa_qkv, dsa_wo;
    const float *idx_qn_w, *idx_qn_b, *idx_kn_w, *idx_kn_b;
    n5_bf16_t idx_wqb, idx_wkw;

    const float *ffn_r, *ffn_w, *ffn_ret, *ffn_norm;
    n5_q4_t   ffn_w1, ffn_w2a, ffn_w2b;

    const float *sc_r, *sc_norm, *rbias, *rnorm;
    n5_bf16_t gate;
    n5_q8_t   down, up;
    n5_q4_t   sh_w1, sh_w2;
} n5_block_t;

typedef struct { char name[96]; uint64_t off; uint64_t size; } n5_dent_t;

/* Per-model scratch (zero function-local static arrays -> 100% reentrant!) */
typedef struct {
    float x_att[N5_DIM], x_sc[N5_DIM], x_ffn[N5_DIM];
    float qkvg[N5_GDP_QKVG_DIM], gdp_db[96], gdp_y[N5_GDP_OUT_DIM], conv_y[N5_GDP_QKV_DIM];
    float dsa_o[N5_DSA_Q_DIM], mix_out[N5_DIM];
    float ffn_h[N5_FFN_DIM], ffn_o1[N5_DIM], ffn_o2[N5_DIM];
    float sh_h[N5_EXP_HIDDEN], sh_out[N5_DIM], routed_out[N5_DIM];
    float z_in[N5_LATENT_DIM], z_acc[N5_LATENT_DIM], z_norm[N5_LATENT_DIM];
    float exp_h[N5_EXP_HIDDEN];
    uint16_t exp_nz[N5_EXP_HIDDEN];
    int8_t  q8_xq[N5_DIM];
    float   q8_xsc[N5_DIM / 64];
    uint16_t bf16_x[N5_DIM];
    float   dsa_scores[N5_DSA_HQ * N5_IDX_TOPK];
    n5_idx_ent_t *idx_ents; /* [max_seq] */
    int32_t *samp_ids;      /* [N5_VOCAB] full vocab, zero truncation! */
    float   *samp_probs;    /* [N5_VOCAB] */
} n5_scratch_t;

#define N5_LA_BANKS 2
#define N5_LA_SLOTS 8
#define N5_LA_TOTAL (N5_LA_BANKS * N5_LA_SLOTS)

typedef struct {
    n5_mmap_t  dense_map;
    n5_dent_t *dents;
    uint32_t   n_dents;

    n5_file_t  embed_file;
    n5_file_t  exp_file;
    int        exp_fmt;     /* N5_EXP_FMT_MXFP4 or N5_EXP_FMT_Q233_5L */
    uint32_t   slice_bytes;
    uint32_t   exp_stride;

    n5_tok_t   tok;
    n5_pool_t  pool;
    n5_iopool_t iopool;
    n5_ecache_t ecache;
#ifdef N5_HAS_NPU
    n5_npu_t   npu;
    uint32_t   lm_head_va[4]; /* 4 x 65536-row shards (108 MiB each, 0 contiguous 432 MiB hole) */
#endif

    n5_block_t blocks[N5_N_BLOCKS];
    const float *final_r, *final_norm;
    n5_q4_t    lm_head;

    /* Runtime state (GDP full FP32 24 MiB + conv 6.19 MiB; DSA KV/Idx in BF16 = 2x smaller!) */
    int        max_seq;
    int        pos;
    float     *gdp_conv_state; /* [32][3][16896] FP32 */
    float     *gdp_S;          /* [32][24][64][128] FP32 */
    uint16_t  *dsa_k;          /* [8][max_seq][256] BF16 */
    uint16_t  *dsa_v;          /* [8][max_seq][256] BF16 */
    uint16_t  *idx_k;          /* [8][max_seq][128] BF16 */

    uint8_t   *cold_ptrs[N5_TOP_K];      /* 4096B-aligned swappable cold staging buffers */
    uint8_t   *la_ptrs[N5_LA_TOTAL];     /* 2 rotating banks x 8 slots for 0-stall lookahead! */
    atomic_int la_done[N5_LA_TOTAL];
    atomic_int la_cancel[N5_LA_TOTAL];
    int        la_gexp[N5_LA_TOTAL];
    int        la_bank_cnt[N5_LA_BANKS];
    int        la_bank;                  /* active rotating bank (0 or 1) */
    atomic_int cold_s0[N5_TOP_K];
    atomic_int cold_s1[N5_TOP_K];
    int        cold_gexp_arr[N5_TOP_K];
    float     *logits;
    float     *logits_ptr;               /* points to zero-copy NPU io_buf or m->logits */
    float      last_h_trunk[N5_DIM];     /* post-final_norm vector for MTP (target_activation_layers=-1) */
    float     *prefill_h_ring;           /* optional [n_toks][3072] capture for MTP prefill sync */
    int        prefill_h_cap;
    int        prefill_h_cnt;
    n5_scratch_t *sc;

    /* Telemetry & Config */
    uint64_t   rng;
    uint64_t   tot_w2_nz, tot_w2_calls;
    uint64_t   la_hits, la_launched;
    double     t_npu_dense, t_ufs_wait, t_moe_cpu, t_gdp_dsa, t_lm_head;
    float      tail_skip_eps;
    int        prefill_chunk;
    int        repin_toks;
    float     *parity_streams;
} n5_model_t;

/* ---------------- Helper Dispatch Wrappers ---------------- */
static void n5_q4_gemv(n5_model_t *m, const n5_q4_t *mat, const float *x, float *y) {
#ifdef N5_HAS_NPU
    if (m->npu.enabled && mat->tile32_va) {
        if (n5_npu_tile32_start(&m->npu, mat->tile32_va, mat->M, mat->K, x, Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0 &&
            n5_npu_tile32_finish(&m->npu, mat->M, Q4_NPU_IO_Y_OFF, y) == 0) return;
    }
#endif
    n5_q4_job_t j = { mat, x, y, 0 };
    n5_pool_run(&m->pool, n5_q4_gemv_worker, &j);
}

static void n5_q4_gemm(n5_model_t *m, const n5_q4_t *mat, int B, const float *X, float *Y) {
    if (B == 1) { n5_q4_gemv(m, mat, X, Y); return; }
#ifdef N5_HAS_NPU
    if (m->npu.enabled && mat->tile32_va) {
        if (n5_npu_q4_gemm(&m->npu, mat->tile32_va, mat->M, mat->K, B, X, Y) == 0) return;
    }
#endif
    for (int b = 0; b < B; b++) {
        n5_q4_job_t j = { mat, X + (size_t)b * mat->K, Y + (size_t)b * mat->M, 0 };
        n5_pool_run(&m->pool, n5_q4_gemv_worker, &j);
    }
}

static void n5_q8_gemv(n5_model_t *m, const n5_q8_t *mat, const float *x, float *y) {
#ifdef N5_HAS_ARM_DOT
    n5_quantize_x_g64(x, mat->K, m->sc->q8_xq, m->sc->q8_xsc);
    n5_q8_job_t j = { mat, x, m->sc->q8_xq, m->sc->q8_xsc, y, 1, 0 };
#else
    n5_q8_job_t j = { mat, x, NULL, NULL, y, 1, 0 };
#endif
    n5_pool_run(&m->pool, n5_q8_gemv_worker, &j);
}

static void n5_q8_gemm(n5_model_t *m, const n5_q8_t *mat, int B, const float *X, float *Y,
                       int8_t *xq_buf, float *xsc_buf) {
    if (B == 1) { n5_q8_gemv(m, mat, X, Y); return; }
#ifdef N5_HAS_ARM_DOT
    int ng = mat->K >> 6;
    for (int t = 0; t < B; t++) {
        n5_quantize_x_g64(X + (size_t)t * mat->K, mat->K,
                          xq_buf + (size_t)t * mat->K, xsc_buf + (size_t)t * ng);
    }
    n5_q8_job_t j = { mat, X, xq_buf, xsc_buf, Y, B, 0 };
#else
    (void)xq_buf; (void)xsc_buf;
    n5_q8_job_t j = { mat, X, NULL, NULL, Y, B, 0 };
#endif
    n5_pool_run(&m->pool, n5_q8_gemv_worker, &j);
}

static void n5_bf16_gemv(n5_model_t *m, const n5_bf16_t *mat, const float *x, float *y) {
    const uint16_t *xb = NULL;
#ifdef N5_HAS_ARM_BF16
    if ((mat->K & 7) == 0 && mat->K <= N5_DIM) {
        n5_f32_to_bf16_buf(x, m->sc->bf16_x, (size_t)mat->K);
        xb = m->sc->bf16_x;
    }
#endif
    n5_bf16_job_t j = { mat, x, xb, y, 1, 0 };
    if (mat->M <= 64) { n5_bf16_gemv_worker(0, 1, &j); return; }
    n5_pool_run(&m->pool, n5_bf16_gemv_worker, &j);
}

static void n5_bf16_gemm(n5_model_t *m, const n5_bf16_t *mat, int B, const float *X, float *Y, uint16_t *xb_buf) {
    if (B == 1) { n5_bf16_gemv(m, mat, X, Y); return; }
    const uint16_t *xb = NULL;
#ifdef N5_HAS_ARM_BF16
    if (xb_buf && (mat->K & 7) == 0) {
        n5_f32_to_bf16_buf(X, xb_buf, (size_t)B * (size_t)mat->K);
        xb = xb_buf;
    }
#else
    (void)xb_buf;
#endif
    n5_bf16_job_t j = { mat, X, xb, Y, B, 0 };
    n5_pool_run(&m->pool, n5_bf16_gemv_worker, &j);
}

static void n5_run_expert_w1(n5_model_t *m, const uint8_t *slice0, const float *z_in,
                             const n5_zquant_t *zq, float *h_out, uint16_t *nz_idx, int *out_nnz) {
    n5_w1_job_t w1j = { slice0, z_in, zq, h_out, nz_idx, 0, 0 };
    n5_pool_run(&m->pool, (m->exp_fmt == N5_EXP_FMT_Q233_5L) ? n5_q233_w1_worker : n5_mxfp4_w1_worker, &w1j);
    int nnz = atomic_load_explicit(&w1j.nz_cnt, memory_order_relaxed);
    m->tot_w2_nz += (uint64_t)nnz;
    m->tot_w2_calls++;
    *out_nnz = nnz;
}

static void n5_run_expert_w2(n5_model_t *m, const uint8_t *slice1, const float *h,
                             const uint16_t *nz_idx, int nnz, float rw, float *z_acc) {
    if (nnz <= 0) return;
    n5_w2_job_t w2j = { slice1, h, nz_idx, nnz, rw, z_acc, 0 };
    n5_pool_run(&m->pool, (m->exp_fmt == N5_EXP_FMT_Q233_5L) ? n5_q233_w2_col_worker : n5_mxfp4_w2_col_worker, &w2j);
}

/* Adaptive Expert Wave: when n_exps < nt (1..5 ready experts), run each expert row/strip-parallel
 * across ALL cores so ZERO cores ever sit idle! When n_exps >= nt (6+ experts), run whole-expert wave! */
static void n5_run_expert_wave(n5_model_t *m, const uint8_t *const *ptrs, const float *rws, int n_exps,
                               const float *z_in, const n5_zquant_t *zq, float *z_acc) {
    if (n_exps <= 0) return;
    if (n_exps < m->pool.nt) {
        for (int i = 0; i < n_exps; i++) {
            int nnz = 0;
            n5_run_expert_w1(m, ptrs[i], z_in, zq, m->sc->exp_h, m->sc->exp_nz, &nnz);
            n5_run_expert_w2(m, ptrs[i] + m->slice_bytes, m->sc->exp_h, m->sc->exp_nz, nnz, rws[i], z_acc);
        }
        return;
    }
    n5_wave_job_t wj;
    wj.exp_ptrs = ptrs; wj.exp_rw = rws; wj.n_exps = n_exps;
    wj.is_q233 = (m->exp_fmt == N5_EXP_FMT_Q233_5L);
    wj.z_f32 = z_in; wj.zq = zq;
    atomic_store_explicit(&wj.next_exp, 0, memory_order_relaxed);
    n5_pool_run(&m->pool, n5_expert_wave_worker, &wj);
    int nt = m->pool.nt;
    for (int t = 0; t < nt; t++) {
        m->tot_w2_nz += wj.thread_nz[t];
        const float *zt = wj.thread_z[t];
        for (int i = 0; i < N5_LATENT_DIM; i++) z_acc[i] += zt[i];
    }
    m->tot_w2_calls += (uint64_t)n_exps;
}

/* ---------------- Model Loading, Reset, Free & .n5pc State Save/Load ---------------- */
static const void *n5_find_tensor(const n5_model_t *m, const char *name, int *err_flag) {
    for (uint32_t i = 0; i < m->n_dents; i++) {
        if (strcmp(m->dents[i].name, name) == 0) return m->dense_map.base + m->dents[i].off;
    }
    fprintf(stderr, "[N5] Missing tensor in dense container: %s\n", name);
    if (err_flag) *err_flag = 1;
    return NULL;
}

static void n5_load_q4(n5_model_t *m, n5_q4_t *dst, const char *prefix, int M, int K,
                       int stage_npu, int *err_flag) {
    char n1[96], n2[96], n3[96];
    snprintf(n1, sizeof(n1), "%s.w", prefix);
    snprintf(n2, sizeof(n2), "%s.s", prefix);
    snprintf(n3, sizeof(n3), "%s.b", prefix);
    dst->w = (const uint32_t *)n5_find_tensor(m, n1, err_flag);
    dst->s = (const uint16_t *)n5_find_tensor(m, n2, err_flag);
    dst->b = (const uint16_t *)n5_find_tensor(m, n3, err_flag);
    dst->M = M; dst->K = K; dst->tile32_va = 0;
#ifdef N5_HAS_NPU
    if (stage_npu && m->npu.enabled && dst->w && dst->s && dst->b) {
        dst->tile32_va = n5_npu_stage_tile32_rows(&m->npu, (const uint8_t *)dst->w, dst->s, dst->b, M, K, 224);
    }
#else
    (void)stage_npu;
#endif
}

static void n5_load_q8(n5_model_t *m, n5_q8_t *dst, const char *prefix, int M, int K, int *err_flag) {
    char n1[96], n2[96];
    snprintf(n1, sizeof(n1), "%s.w", prefix);
    snprintf(n2, sizeof(n2), "%s.s", prefix);
    dst->w = (const int8_t *)n5_find_tensor(m, n1, err_flag);
    dst->s = (const uint16_t *)n5_find_tensor(m, n2, err_flag);
    dst->M = M; dst->K = K;
}

static void n5_state_reset(n5_model_t *m) {
    if (!m) return;
    m->pos = 0;
    if (m->gdp_conv_state) memset(m->gdp_conv_state, 0, (size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM * sizeof(float));
    if (m->gdp_S) memset(m->gdp_S, 0, (size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM * sizeof(float));
}

#define N5PC_MAGIC 0x4350354Eu /* "N5PC" */
static int n5_state_save(const n5_model_t *m, const char *path) {
    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    uint32_t hdr[8] = { N5PC_MAGIC, 1u, (uint32_t)m->pos, (uint32_t)m->max_seq, 0, 0, 0, 0 };
    fwrite(hdr, 4, 8, f);
    fwrite(m->gdp_S, sizeof(float), (size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM, f);
    fwrite(m->gdp_conv_state, sizeof(float), (size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM, f);
    if (m->pos > 0) {
        for (int d = 0; d < N5_N_DSA; d++) {
            fwrite(m->dsa_k + (size_t)d * (size_t)m->max_seq * N5_DSA_HD, sizeof(uint16_t), (size_t)m->pos * N5_DSA_HD, f);
            fwrite(m->dsa_v + (size_t)d * (size_t)m->max_seq * N5_DSA_HD, sizeof(uint16_t), (size_t)m->pos * N5_DSA_HD, f);
            fwrite(m->idx_k + (size_t)d * (size_t)m->max_seq * N5_IDX_HD, sizeof(uint16_t), (size_t)m->pos * N5_IDX_HD, f);
        }
    }
    int err = ferror(f) || fflush(f) != 0;
#ifndef _WIN32
    if (!err) fsync(fileno(f));
#endif
    fclose(f);
    if (err) { remove(tmp); return -2; }
#ifdef _WIN32
    remove(path);
#endif
    if (rename(tmp, path) != 0) { remove(tmp); return -3; }
    return 0;
}

static int n5_state_load(n5_model_t *m, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[8] = {0};
    if (fread(hdr, 4, 8, f) != 8 || hdr[0] != N5PC_MAGIC || hdr[1] != 1u || (int)hdr[2] > m->max_seq) {
        fclose(f); return -2;
    }
    int pos = (int)hdr[2];
    size_t s_cnt = (size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM;
    size_t c_cnt = (size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM;
    if (fread(m->gdp_S, sizeof(float), s_cnt, f) != s_cnt ||
        fread(m->gdp_conv_state, sizeof(float), c_cnt, f) != c_cnt) { fclose(f); return -3; }
    for (int d = 0; d < N5_N_DSA; d++) {
        if (pos > 0) {
            if (fread(m->dsa_k + (size_t)d * (size_t)m->max_seq * N5_DSA_HD, sizeof(uint16_t), (size_t)pos * N5_DSA_HD, f) != (size_t)pos * N5_DSA_HD ||
                fread(m->dsa_v + (size_t)d * (size_t)m->max_seq * N5_DSA_HD, sizeof(uint16_t), (size_t)pos * N5_DSA_HD, f) != (size_t)pos * N5_DSA_HD ||
                fread(m->idx_k + (size_t)d * (size_t)m->max_seq * N5_IDX_HD, sizeof(uint16_t), (size_t)pos * N5_IDX_HD, f) != (size_t)pos * N5_IDX_HD) {
                fclose(f); return -4;
            }
        }
    }
    fclose(f);
    m->pos = pos;
    return 0;
}

static void n5_model_free(n5_model_t *m) {
    if (!m) return;
    if (m->iopool.exp_file) n5_iopool_destroy(&m->iopool);
    if (m->pool.nt > 0) n5_pool_destroy(&m->pool);
    n5_ecache_free(&m->ecache);
    for (int i = 0; i < N5_TOP_K; i++) n5_aligned_free(m->cold_ptrs[i]);
    for (int i = 0; i < N5_LA_TOTAL; i++) n5_aligned_free(m->la_ptrs[i]);
    free(m->prefill_h_ring);
    if (m->sc) {
        free(m->sc->idx_ents); free(m->sc->samp_ids); free(m->sc->samp_probs);
        free(m->sc);
    }
    free(m->parity_streams);
    free(m->logits); free(m->idx_k); free(m->dsa_v); free(m->dsa_k);
    free(m->gdp_S); free(m->gdp_conv_state); free(m->dents);
#ifdef N5_HAS_NPU
    n5_npu_shutdown(&m->npu);
#endif
    n5_mmap_close(&m->dense_map);
    n5_file_close(&m->exp_file);
    n5_file_close(&m->embed_file);
    n5_tok_free(&m->tok);
    memset(m, 0, sizeof(*m));
}

static int n5_model_load(n5_model_t *m, const char *dir, const char *exp_override,
                         int nthreads, int cache_mb, int max_seq, int use_npu, const char *skel_dir) {
    n5_init_lut5();
    memset(m, 0, sizeof(*m));
    m->max_seq = max_seq > 0 ? max_seq : 4096;
    m->rng = 0x9e3779b97f4a7c15ULL;
    m->prefill_chunk = 64;

    char p_tok[512], p_emb[512], p_den[512], p_exp[512];
    snprintf(p_tok, sizeof(p_tok), "%s/nemo5_tok.bin", dir);
    snprintf(p_emb, sizeof(p_emb), "%s/nemo5_embed_bf16.bin", dir);
    snprintf(p_den, sizeof(p_den), "%s/nemo5_dense_q4.bin", dir);
    if (exp_override && exp_override[0]) snprintf(p_exp, sizeof(p_exp), "%s", exp_override);
    else snprintf(p_exp, sizeof(p_exp), "%s/nemo5_experts.bin", dir);

    if (n5_tok_load(&m->tok, p_tok) != 0) goto fail;
    if (n5_file_open(&m->embed_file, p_emb, 0) != 0) { perror("open embed"); goto fail; }
    if (m->embed_file.size < (uint64_t)N5_VOCAB * (uint64_t)N5_DIM * 2ULL) {
        fprintf(stderr, "[N5] Truncated embed file (%llu bytes)\n", (unsigned long long)m->embed_file.size);
        goto fail;
    }
    if (n5_file_open(&m->exp_file, p_exp, 1) != 0) { perror("open experts"); goto fail; }
    if (n5_mmap_open(&m->dense_map, p_den) != 0) { perror("mmap dense"); goto fail; }

    /* Auto-detect Profil A (MXFP4) vs Profil B (Q2.33_5L_g24_u4) by exact file size! */
    uint64_t sz_mx   = (uint64_t)N5_TOTAL_EXPERTS * (uint64_t)N5K_MX_EXP_STRIDE;
    uint64_t sz_q233 = (uint64_t)N5_TOTAL_EXPERTS * (uint64_t)N5K_Q233_EXP_STRIDE;
    if (m->exp_file.size == sz_q233) {
        m->exp_fmt = N5_EXP_FMT_Q233_5L;
        m->slice_bytes = N5K_Q233_SLICE_BYTES;
        m->exp_stride  = N5K_Q233_EXP_STRIDE;
    } else if (m->exp_file.size == sz_mx) {
        m->exp_fmt = N5_EXP_FMT_MXFP4;
        m->slice_bytes = N5K_MX_SLICE_BYTES;
        m->exp_stride  = N5K_MX_EXP_STRIDE;
    } else {
        fprintf(stderr, "[N5] Unexpected experts file size %llu (expected MXFP4=%llu or Q2.33=%llu)\n",
                (unsigned long long)m->exp_file.size, (unsigned long long)sz_mx, (unsigned long long)sz_q233);
        goto fail;
    }

    if (m->dense_map.size < 16 || memcmp(m->dense_map.base, "Q4DENSE1", 8) != 0) goto fail;
    uint32_t cnt = 0;
    memcpy(&cnt, m->dense_map.base + 8, 4);
    if (cnt == 0 || cnt > 16384u || 16ULL + (uint64_t)cnt * 112ULL > (uint64_t)m->dense_map.size) goto fail;
    m->n_dents = cnt;
    m->dents = (n5_dent_t *)malloc((size_t)cnt * sizeof(n5_dent_t));
    if (!m->dents) goto fail;
    const uint8_t *tp = m->dense_map.base + 16;
    for (uint32_t i = 0; i < cnt; i++) {
        memcpy(m->dents[i].name, tp, 96);
        m->dents[i].name[95] = 0;
        memcpy(&m->dents[i].off, tp + 96, 8);
        memcpy(&m->dents[i].size, tp + 104, 8);
        if (m->dents[i].off > (uint64_t)m->dense_map.size ||
            m->dents[i].size > (uint64_t)m->dense_map.size - m->dents[i].off) goto fail;
        tp += 112;
    }

#ifdef N5_HAS_NPU
    if (use_npu) {
        if (n5_npu_init(&m->npu, skel_dir) != 0) {
            fprintf(stderr, "[N5] NPU init failed, falling back to CPU-only\n");
        }
    }
#else
    (void)use_npu; (void)skel_dir;
#endif

    static const char *PAT = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    int bi = 0, pi = 0, g_i = 0, d_i = 0, e_i = 0, miss_err = 0;
    while (PAT[pi]) {
        n5_block_t *b = &m->blocks[bi];
        b->bidx = bi;
        b->mkind = PAT[pi++];
        b->fkind = ' ';
        if (PAT[pi] == '-' || PAT[pi] == 'E') b->fkind = PAT[pi++];
        b->gdp_idx = (b->mkind == 'M') ? g_i++ : -1;
        b->dsa_idx = (b->mkind == '*') ? d_i++ : -1;
        b->moe_idx = (b->fkind == 'E') ? e_i++ : -1;

        char k[96];
        snprintf(k, sizeof(k), "b%d.att_r", bi);    b->att_r    = (const float *)n5_find_tensor(m, k, &miss_err);
        snprintf(k, sizeof(k), "b%d.att_w", bi);    b->att_w    = (const float *)n5_find_tensor(m, k, &miss_err);
        snprintf(k, sizeof(k), "b%d.att_ret", bi);  b->att_ret  = (const float *)n5_find_tensor(m, k, &miss_err);
        snprintf(k, sizeof(k), "b%d.att_norm", bi); b->att_norm = (const float *)n5_find_tensor(m, k, &miss_err);

        if (b->mkind == 'M') {
            snprintf(k, sizeof(k), "b%d.gdp_qkvg", bi); n5_load_q4(m, &b->gdp_qkvg, k, N5_GDP_QKVG_DIM, N5_DIM, 1, &miss_err);
            snprintf(k, sizeof(k), "b%d.gdp_wo", bi);   n5_load_q4(m, &b->gdp_wo, k, N5_DIM, N5_GDP_OUT_DIM, 1, &miss_err);
            snprintf(k, sizeof(k), "b%d.gdp_db", bi);   b->gdp_db = (n5_bf16_t){ (const uint16_t *)n5_find_tensor(m, k, &miss_err), 96, N5_DIM };
            snprintf(k, sizeof(k), "b%d.gdp_conv", bi); b->gdp_conv   = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.gdp_alog", bi); b->gdp_alog   = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.gdp_dtbias", bi); b->gdp_dtbias = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.gdp_onorm", bi);  b->gdp_onorm  = (const float *)n5_find_tensor(m, k, &miss_err);
        } else {
            snprintf(k, sizeof(k), "b%d.dsa_qkv", bi);  n5_load_q4(m, &b->dsa_qkv, k, N5_DSA_QKV_DIM, N5_DIM, 1, &miss_err);
            snprintf(k, sizeof(k), "b%d.dsa_wo", bi);   n5_load_q4(m, &b->dsa_wo, k, N5_DIM, N5_DSA_Q_DIM, 1, &miss_err);
            snprintf(k, sizeof(k), "b%d.idx_qn_w", bi); b->idx_qn_w = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.idx_qn_b", bi); b->idx_qn_b = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.idx_wqb", bi);  b->idx_wqb  = (n5_bf16_t){ (const uint16_t *)n5_find_tensor(m, k, &miss_err), 512, N5_DIM };
            snprintf(k, sizeof(k), "b%d.idx_wkw", bi);  b->idx_wkw  = (n5_bf16_t){ (const uint16_t *)n5_find_tensor(m, k, &miss_err), 132, N5_DIM };
            snprintf(k, sizeof(k), "b%d.idx_kn_w", bi); b->idx_kn_w = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.idx_kn_b", bi); b->idx_kn_b = (const float *)n5_find_tensor(m, k, &miss_err);
        }

        if (b->fkind == '-') {
            snprintf(k, sizeof(k), "b%d.ffn_r", bi);    b->ffn_r    = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_w", bi);    b->ffn_w    = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_ret", bi);  b->ffn_ret  = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_norm", bi); b->ffn_norm = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_w1", bi);   n5_load_q4(m, &b->ffn_w1,  k, N5_FFN_DIM, N5_DIM, 1, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_w2a", bi);  n5_load_q4(m, &b->ffn_w2a, k, N5_DIM, 6144, 1, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_w2b", bi);  n5_load_q4(m, &b->ffn_w2b, k, N5_DIM, 6144, 1, &miss_err);
        } else if (b->fkind == 'E') {
            snprintf(k, sizeof(k), "b%d.ffn_r", bi);    b->ffn_r    = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_w", bi);    b->ffn_w    = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_ret", bi);  b->ffn_ret  = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_norm", bi); b->ffn_norm = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.sc_r", bi);     b->sc_r     = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.sc_norm", bi);  b->sc_norm  = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.gate", bi);     b->gate     = (n5_bf16_t){ (const uint16_t *)n5_find_tensor(m, k, &miss_err), N5_N_EXPERTS, N5_DIM };
            snprintf(k, sizeof(k), "b%d.rbias", bi);    b->rbias    = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.down", bi);     n5_load_q8(m, &b->down, k, N5_LATENT_DIM, N5_DIM, &miss_err);
            snprintf(k, sizeof(k), "b%d.rnorm", bi);    b->rnorm    = (const float *)n5_find_tensor(m, k, &miss_err);
            snprintf(k, sizeof(k), "b%d.up", bi);       n5_load_q8(m, &b->up, k, N5_DIM, N5_LATENT_DIM, &miss_err);
            snprintf(k, sizeof(k), "b%d.sh_w1", bi);    n5_load_q4(m, &b->sh_w1, k, N5_EXP_HIDDEN, N5_DIM, 1, &miss_err);
            snprintf(k, sizeof(k), "b%d.sh_w2", bi);    n5_load_q4(m, &b->sh_w2, k, N5_DIM, N5_EXP_HIDDEN, 1, &miss_err);
        }
        bi++;
    }

    m->final_r    = (const float *)n5_find_tensor(m, "final_r", &miss_err);
    m->final_norm = (const float *)n5_find_tensor(m, "final_norm", &miss_err);
    n5_load_q4(m, &m->lm_head, "lm_head", N5_VOCAB, N5_DIM, 0, &miss_err);
    if (miss_err) goto fail;

#ifdef N5_HAS_NPU
    /* Stage lm_head in 4 x 65536-row shards (108 MiB each, packed into 2 x 216 MiB chunks = 0 dead slack!) */
    if (m->npu.enabled && m->lm_head.w && m->lm_head.s && m->lm_head.b) {
        int all_ok = 1;
        for (int s = 0; s < 4; s++) {
            const uint8_t  *ws = (const uint8_t *)m->lm_head.w + (size_t)s * 65536u * (N5_DIM / 2u);
            const uint16_t *ss = m->lm_head.s + (size_t)s * 65536u * (N5_DIM / 64u);
            const uint16_t *bs = m->lm_head.b + (size_t)s * 65536u * (N5_DIM / 64u);
            m->lm_head_va[s] = n5_npu_stage_tile32_rows(&m->npu, ws, ss, bs, 65536, N5_DIM, 216);
            if (!m->lm_head_va[s]) all_ok = 0;
        }
        if (!all_ok) memset(m->lm_head_va, 0, sizeof(m->lm_head_va));
        n5_npu_flush_all_chunks(&m->npu);
        size_t tot_npu = 0;
        for (int i = 0; i < m->npu.n_chunks; i++) tot_npu += m->npu.chunks[i].size;
        fprintf(stderr, "[N5-NPU] Staged %.2f GiB across %d chunks (lm_head_4shard=%s)\n",
                tot_npu / (1024.0 * 1024.0 * 1024.0), m->npu.n_chunks, all_ok ? "ON" : "CPU");
    }
#endif

    /* Allocate states + scratch BEFORE reading MemAvailable so MagicOS LMK guard sees real post-NPU free RAM! */
    m->gdp_conv_state = (float *)calloc((size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM, sizeof(float));
    m->gdp_S          = (float *)calloc((size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM, sizeof(float));
    m->dsa_k          = (uint16_t *)calloc((size_t)N5_N_DSA * (size_t)m->max_seq * N5_DSA_HD, sizeof(uint16_t));
    m->dsa_v          = (uint16_t *)calloc((size_t)N5_N_DSA * (size_t)m->max_seq * N5_DSA_HD, sizeof(uint16_t));
    m->idx_k          = (uint16_t *)calloc((size_t)N5_N_DSA * (size_t)m->max_seq * N5_IDX_HD, sizeof(uint16_t));
    m->logits         = (float *)malloc((size_t)N5_VOCAB * sizeof(float));
    m->logits_ptr     = m->logits;
    m->sc             = (n5_scratch_t *)calloc(1, sizeof(n5_scratch_t));
    if (!m->gdp_conv_state || !m->gdp_S || !m->dsa_k || !m->dsa_v || !m->idx_k || !m->logits || !m->sc) goto fail;
    m->sc->idx_ents   = (n5_idx_ent_t *)malloc((size_t)m->max_seq * sizeof(n5_idx_ent_t));
    m->sc->samp_ids   = (int32_t *)malloc((size_t)N5_VOCAB * sizeof(int32_t));
    m->sc->samp_probs = (float *)malloc((size_t)N5_VOCAB * sizeof(float));
    if (!m->sc->idx_ents || !m->sc->samp_ids || !m->sc->samp_probs) goto fail;
    for (int i = 0; i < N5_TOP_K; i++) {
        m->cold_ptrs[i] = (uint8_t *)n5_aligned_alloc(4096, m->exp_stride);
        if (!m->cold_ptrs[i]) goto fail;
    }
    for (int i = 0; i < N5_LA_TOTAL; i++) {
        m->la_ptrs[i] = (uint8_t *)n5_aligned_alloc(4096, m->exp_stride);
        atomic_store_explicit(&m->la_done[i], 1, memory_order_relaxed);
        atomic_store_explicit(&m->la_cancel[i], 0, memory_order_relaxed);
        if (!m->la_ptrs[i]) goto fail;
    }

    /* Self-calibrating MagicOS LMK safety guard on Linux/Android */
    int avail_mb = n5_mem_available_mb();
    int eff_cache_mb = cache_mb;
    if (avail_mb > 0) {
        int safe_max = avail_mb - 1100;
        if (safe_max < 512) safe_max = 512;
        if (eff_cache_mb <= 0 || eff_cache_mb > safe_max) {
            fprintf(stderr, "[N5] MemAvailable=%d MiB -> elastic expert cache capped to %d MiB (asked %d)\n",
                    avail_mb, safe_max, cache_mb);
            eff_cache_mb = safe_max;
        }
    } else if (eff_cache_mb <= 0) {
        eff_cache_mb = 2048;
    }

    if (n5_ecache_init(&m->ecache, eff_cache_mb, m->exp_stride) != 0) goto fail;
    n5_pool_init(&m->pool, nthreads);
    n5_iopool_init(&m->iopool, &m->exp_file, &m->pool, m->slice_bytes, m->exp_stride);
    fprintf(stderr, "[N5] Ready: %s (%.2f MiB/exp), %d CPU threads, %d Host-RAM slots (%.2f GiB), max_seq=%d\n",
            m->exp_fmt == N5_EXP_FMT_Q233_5L ? "Profil B Q2.33_5L" : "Profil A MXFP4",
            m->exp_stride / (1024.0 * 1024.0), m->pool.nt, m->ecache.n_slots,
            (m->ecache.n_slots * (double)m->exp_stride) / (1024.0 * 1024.0 * 1024.0), m->max_seq);
    return 0;
fail:
    n5_model_free(m);
    return -1;
}

/* ---------------- Router Top-10 & DSA Step (Parallel NEON + BF16 KV + O(N) Quickselect) ---------------- */
static void n5_route_top10(n5_model_t *m, const n5_block_t *b, const float *x_sc,
                           int top_ids[N5_TOP_K], float top_w[N5_TOP_K]) {
    float logits[N5_N_EXPERTS], scores[N5_N_EXPERTS], keys[N5_N_EXPERTS];
    n5_bf16_gemv(m, &b->gate, x_sc, logits);
    for (int e = 0; e < N5_N_EXPERTS; e++) {
        scores[e] = n5_sigmoid(logits[e]);
        keys[e]   = scores[e] + b->rbias[e];
    }
    uint8_t used[N5_N_EXPERTS];
    memset(used, 0, sizeof(used));
    float wsum = 0.0f;
    for (int k = 0; k < N5_TOP_K; k++) {
        int best = 0; float bv = -1e30f;
        for (int e = 0; e < N5_N_EXPERTS; e++) {
            if (!used[e] && keys[e] > bv) { bv = keys[e]; best = e; }
        }
        used[best] = 1;
        top_ids[k] = best;
        top_w[k]   = scores[best];
        wsum += scores[best];
    }
    float inv = (wsum > 1e-12f) ? (N5_ROUTED_SCALE / wsum) : 0.0f;
    for (int k = 0; k < N5_TOP_K; k++) top_w[k] *= inv;
}

static void n5_dsa_prepare_indexer(n5_model_t *m, const n5_block_t *b, const float *x_norm,
                                   int pos, int *sel_buf, int *out_n_sel, const int **out_sel) {
    int d = b->dsa_idx;
    uint16_t *ik_cache = m->idx_k + (size_t)d * (size_t)m->max_seq * N5_IDX_HD;
    float ikw[132], ik_f32[N5_IDX_HD];
    n5_bf16_gemv(m, &b->idx_wkw, x_norm, ikw);
    n5_layernorm(ikw, b->idx_kn_w, b->idx_kn_b, ik_f32, N5_IDX_HD, N5_IDX_EPS);
    uint16_t *ik_dst = ik_cache + (size_t)pos * N5_IDX_HD;
    for (int i = 0; i < N5_IDX_HD; i++) ik_dst[i] = n5_f32_to_bf16(ik_f32[i]);

    int seq_len = pos + 1;
    if (seq_len <= N5_IDX_TOPK) {
        *out_n_sel = seq_len;
        *out_sel = NULL;
        return;
    }
    float q_in[N5_DIM], iq[512];
    n5_layernorm(x_norm, b->idx_qn_w, b->idx_qn_b, q_in, N5_DIM, N5_IDX_EPS);
    n5_bf16_gemv(m, &b->idx_wqb, q_in, iq);
    float w_scale = 1.0f / sqrtf((float)(N5_IDX_HD * N5_IDX_HEADS));
    n5_idx_score_job_t sj;
    sj.ik_cache = ik_cache; sj.iq = iq; sj.seq_len = seq_len; sj.sc_out = m->sc->idx_ents;
    atomic_store_explicit(&sj.next_t, 0, memory_order_relaxed);
    for (int h = 0; h < 4; h++) sj.iw[h] = ikw[128 + h] * w_scale;
    n5_pool_run(&m->pool, n5_idx_score_worker, &sj);
    n5_quickselect_topk(m->sc->idx_ents, seq_len, N5_IDX_TOPK);
    for (int i = 0; i < N5_IDX_TOPK; i++) sel_buf[i] = m->sc->idx_ents[i].pos;
    *out_n_sel = N5_IDX_TOPK;
    *out_sel = sel_buf;
}

static void n5_dsa_attend(n5_model_t *m, const n5_block_t *b, int pos, const float *qkv,
                          int n_sel, const int *sel, float *attn_out) {
    int d = b->dsa_idx;
    uint16_t *k_cache = m->dsa_k + (size_t)d * (size_t)m->max_seq * N5_DSA_HD;
    uint16_t *v_cache = m->dsa_v + (size_t)d * (size_t)m->max_seq * N5_DSA_HD;
    const float *k = qkv + N5_DSA_Q_DIM;
    const float *v = qkv + N5_DSA_Q_DIM + N5_DSA_HD;
    uint16_t *kd = k_cache + (size_t)pos * N5_DSA_HD;
    uint16_t *vd = v_cache + (size_t)pos * N5_DSA_HD;
    for (int i = 0; i < N5_DSA_HD; i++) { kd[i] = n5_f32_to_bf16(k[i]); vd[i] = n5_f32_to_bf16(v[i]); }

    n5_dsa_attn_job_t aj = { qkv, k_cache, v_cache, sel, n_sel, m->sc->dsa_scores, attn_out, 0 };
    n5_pool_run(&m->pool, n5_dsa_attn_worker, &aj);
}

/* Helper: sort (gexp, idx) ascending by gexp for peak sequential UFS 4.0 LBA throughput */
static inline void n5_sort_u32_pairs(int *keys, int *vals, int n) {
    for (int i = 1; i < n; i++) {
        int k = keys[i], v = vals[i], j = i - 1;
        while (j >= 0 && keys[j] > k) { keys[j + 1] = keys[j]; vals[j + 1] = vals[j]; j--; }
        keys[j + 1] = k; vals[j + 1] = v;
    }
}

/* ---------------- Single-Token Forward Pass v3.0 (Non-Blocking 2-Bank Lookahead + Whole-Expert Waves!) ---------------- */
static int n5_forward_token(n5_model_t *m, int32_t tok_id, int compute_logits) {
    if (m->pos >= m->max_seq) {
        fprintf(stderr, "[N5] Context overflow: pos=%d >= max_seq=%d\n", m->pos, m->max_seq);
        return -1;
    }
    if (tok_id < 0 || tok_id >= N5_VOCAB) tok_id = N5_TOK_UNK;
    if ((++m->repin_toks & 31) == 0) n5_pool_repin(&m->pool, 0);

    uint16_t emb_bf16[N5_DIM];
    if (n5_file_pread(&m->embed_file, emb_bf16, sizeof(emb_bf16), (uint64_t)tok_id * sizeof(emb_bf16)) != 0)
        return -2;
    float streams[N5_N_STREAMS][N5_DIM];
    for (int i = 0; i < N5_DIM; i++) {
        float v = n5_bf16_to_f32(emb_bf16[i]);
        streams[0][i] = v; streams[1][i] = v; streams[2][i] = v;
    }

    n5_scratch_t *sc = m->sc;
    int la_active = 0;
    int la_bank_cur = 0;
    int la_n = 0;

    for (int bi = 0; bi < N5_N_BLOCKS; bi++) {
        const n5_block_t *b = &m->blocks[bi];
        n5_wide_read_norm(streams, b->att_r, b->att_norm, sc->x_att);

        /* === PHASE A: Kick off NPU mixer QKV ASYNC FIRST (t = 0.00 ms)! === */
        int npu_qkv_async = 0;
#ifdef N5_HAS_NPU
        if (m->npu.enabled) {
            const n5_q4_t *qm = (b->mkind == 'M') ? &b->gdp_qkvg : &b->dsa_qkv;
            if (qm->tile32_va && n5_npu_tile32_start(&m->npu, qm->tile32_va, qm->M, qm->K, sc->x_att,
                                                     Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
                npu_qkv_async = 1;
            }
        }
#endif
        int top_ids[N5_TOP_K];
        float top_w[N5_TOP_K];
        int hit_slots[N5_TOP_K], n_hits = 0, hit_done = 0;
        float hit_rw[N5_TOP_K];
        int cold_la_slot[N5_TOP_K], cold_la_gexp[N5_TOP_K];
        float cold_la_rw[N5_TOP_K];
        int n_cold_new = 0, n_cold_la = 0;
        float cold_new_rw[N5_TOP_K];
        n5_zquant_t zq;
        int dsa_sel_buf[N5_IDX_TOPK];
        int dsa_n_sel = 0;
        const int *dsa_sel = NULL;

        /* 1. Solo-M 2-block lookahead prefetch into rotating bank (0-stall!) */
        if (b->fkind == ' ' && bi + 1 < N5_N_BLOCKS && m->blocks[bi + 1].fkind == 'E') {
            const n5_block_t *bn = &m->blocks[bi + 1];
            n5_wide_read_norm(streams, bn->sc_r, bn->sc_norm, sc->x_sc);
            int p_ids[N5_TOP_K]; float p_w[N5_TOP_K];
            n5_route_top10(m, bn, sc->x_sc, p_ids, p_w);
            int bank = m->la_bank;
            int base = bank * N5_LA_SLOTS;
            /* Ensure any cancelled lookahead from 2 solo-M pairs (~40ms) ago has drained */
            for (int li = 0; li < m->la_bank_cnt[bank]; li++) {
                while (atomic_load_explicit(&m->la_done[base + li], memory_order_acquire) == 0) n5_cpu_relax();
            }
            int cand_g[N5_TOP_K], cand_i[N5_TOP_K];
            la_n = 0;
            for (int k = 0; k < 6; k++) {
                int gexp = bn->moe_idx * N5_N_EXPERTS + p_ids[k];
                if (m->ecache.exp_to_slot[gexp] < 0) {
                    cand_g[la_n] = gexp;
                    cand_i[la_n] = la_n;
                    la_n++;
                }
            }
            if (la_n > 0) {
                n5_sort_u32_pairs(cand_g, cand_i, la_n);
                for (int li = 0; li < la_n; li++) {
                    int sidx = base + li;
                    m->la_gexp[sidx] = cand_g[li];
                    atomic_store_explicit(&m->la_done[sidx], 0, memory_order_relaxed);
                    atomic_store_explicit(&m->la_cancel[sidx], 0, memory_order_relaxed);
                    n5_iopool_enqueue(&m->iopool, cand_g[li], 1, 0, m->la_ptrs[sidx],
                                      &m->la_done[sidx], &m->la_cancel[sidx]);
                }
                n5_iopool_wake(&m->iopool);
                m->la_bank_cnt[bank] = la_n;
                m->la_launched += (uint64_t)la_n;
                la_bank_cur = bank;
                la_active = 1;
            }
        }

        /* 2. Shortcut MoE Prologue (exact top-10 + non-blocking lookahead harvest + immediate cold enqueue!) */
        if (b->fkind == 'E') {
            n5_wide_read_norm(streams, b->sc_r, b->sc_norm, sc->x_sc);
            n5_route_top10(m, b, sc->x_sc, top_ids, top_w);
            n5_q8_gemv(m, &b->down, sc->x_sc, sc->z_in);
            n5_quantize_z768(sc->z_in, m->exp_fmt == N5_EXP_FMT_Q233_5L, &zq);
            memset(sc->z_acc, 0, sizeof(sc->z_acc));

            /* Cancel mismatched lookahead slots in 0 ns (NO n5_iopool_wait_all stall!) */
            int la_base = la_bank_cur * N5_LA_SLOTS;
            uint8_t la_keep[N5_LA_SLOTS];
            memset(la_keep, 0, sizeof(la_keep));
            if (la_active) {
                for (int li = 0; li < la_n; li++) {
                    int g = m->la_gexp[la_base + li];
                    int keep = 0;
                    for (int k = 0; k < N5_TOP_K; k++) {
                        if (b->moe_idx * N5_N_EXPERTS + top_ids[k] == g) { keep = 1; break; }
                    }
                    la_keep[li] = (uint8_t)keep;
                    if (!keep) atomic_store_explicit(&m->la_cancel[la_base + li], 1, memory_order_relaxed);
                }
                m->la_bank ^= 1; /* rotate bank so cancelled slots drain cleanly without blocking! */
            }

            float renorm_sum = 0.0f;
            int active_k = 0;
            int new_g[N5_TOP_K], new_k[N5_TOP_K];
            for (int k = 0; k < N5_TOP_K; k++) {
                int gexp = b->moe_idx * N5_N_EXPERTS + top_ids[k];
                n5_ecache_touch(&m->ecache, gexp);
                int slot = m->ecache.exp_to_slot[gexp];
                if (slot >= 0) {
                    m->ecache.last_use[slot] = m->ecache.tick;
                    m->ecache.pinned[slot] = 1;
                    m->ecache.hits++;
                    hit_slots[n_hits] = slot;
                    hit_rw[n_hits] = top_w[k];
                    n_hits++;
                    renorm_sum += top_w[k];
                    active_k++;
                    continue;
                }
                int found_sidx = -1;
                if (la_active) {
                    for (int li = 0; li < la_n; li++) {
                        if (la_keep[li] && m->la_gexp[la_base + li] == gexp) {
                            found_sidx = la_base + li;
                            break;
                        }
                    }
                }
                if (found_sidx >= 0) {
                    m->ecache.misses++;
                    m->la_hits++;
                    cold_la_gexp[n_cold_la] = gexp;
                    cold_la_slot[n_cold_la] = found_sidx;
                    cold_la_rw[n_cold_la] = top_w[k];
                    n_cold_la++;
                    renorm_sum += top_w[k];
                    active_k++;
                    continue;
                }
                if (m->tail_skip_eps > 0.0f && (top_w[k] / N5_ROUTED_SCALE) < m->tail_skip_eps && active_k >= 6) {
                    continue;
                }
                m->ecache.misses++;
                new_g[n_cold_new] = gexp;
                new_k[n_cold_new] = k;
                n_cold_new++;
                renorm_sum += top_w[k];
                active_k++;
            }
            la_active = 0; la_n = 0;
            if (active_k < N5_TOP_K && renorm_sum > 1e-12f) {
                float rsc = N5_ROUTED_SCALE / renorm_sum;
                for (int k = 0; k < N5_TOP_K; k++) top_w[k] *= rsc;
                for (int i = 0; i < n_hits; i++) hit_rw[i] *= rsc;
                for (int i = 0; i < n_cold_la; i++) cold_la_rw[i] *= rsc;
            }
            if (n_cold_new > 0) {
                n5_sort_u32_pairs(new_g, new_k, n_cold_new);
                /* Enqueue whole-expert reads ascending LBA right into lock-free ring (0-stall!) */
                for (int ci = 0; ci < n_cold_new; ci++) {
                    m->cold_gexp_arr[ci] = new_g[ci];
                    cold_new_rw[ci] = top_w[new_k[ci]];
                    atomic_store_explicit(&m->cold_s0[ci], 0, memory_order_relaxed);
                    atomic_store_explicit(&m->cold_s1[ci], 1, memory_order_relaxed);
                    n5_iopool_enqueue(&m->iopool, new_g[ci], 1, 0, m->cold_ptrs[ci], &m->cold_s0[ci], NULL);
                }
                n5_iopool_wake(&m->iopool);
            }
        }

        /* 3. Overlap small CPU mixer prologue behind NPU QKV! */
        double tg_aux = n5_now_s();
        if (b->mkind == 'M') {
            n5_bf16_gemv(m, &b->gdp_db, sc->x_att, sc->gdp_db);
        } else {
            n5_dsa_prepare_indexer(m, b, sc->x_att, m->pos, dsa_sel_buf, &dsa_n_sel, &dsa_sel);
        }
        m->t_gdp_dsa += n5_now_s() - tg_aux;

        /* 4. While Hexagon computes gdp_qkvg (30.4 MiB), run up to 2 cache-hit experts on Oryon! */
        if (npu_qkv_async && b->fkind == 'E' && b->mkind == 'M' && n_hits > 0) {
            double tc0 = n5_now_s();
            int run_now = (n_hits < 2) ? n_hits : 2;
            const uint8_t *ptrs[2]; float rws[2];
            for (int i = 0; i < run_now; i++) { ptrs[i] = m->ecache.slot_ptrs[hit_slots[i]]; rws[i] = hit_rw[i]; }
            n5_run_expert_wave(m, ptrs, rws, run_now, sc->z_in, &zq, sc->z_acc);
            hit_done = run_now;
            m->t_moe_cpu += n5_now_s() - tc0;
        }

        /* === PHASE B: Finish NPU QKV (measured cleanly!), Preload wo -> VTCM, Fused Head-Outer GDP / DSA === */
        double tm_wait = n5_now_s();
#ifdef N5_HAS_NPU
        if (npu_qkv_async) {
            int M_q = (b->mkind == 'M') ? N5_GDP_QKVG_DIM : N5_DSA_QKV_DIM;
            if (n5_npu_tile32_finish(&m->npu, M_q, Q4_NPU_IO_Y_OFF, sc->qkvg) != 0) {
                n5_q4_gemv(m, (b->mkind == 'M') ? &b->gdp_qkvg : &b->dsa_qkv, sc->x_att, sc->qkvg);
            } else if (b->mkind == 'M' && b->gdp_wo.tile32_va) {
                n5_npu_preload_vtcm(&m->npu, b->gdp_wo.tile32_va,
                                    (uint32_t)q4_tile32_mat_bytes(N5_DIM, N5_GDP_OUT_DIM));
            }
            m->t_npu_dense += n5_now_s() - tm_wait;
        } else
#endif
        {
            n5_q4_gemv(m, (b->mkind == 'M') ? &b->gdp_qkvg : &b->dsa_qkv, sc->x_att, sc->qkvg);
            m->t_npu_dense += n5_now_s() - tm_wait;
        }

        double tg0 = n5_now_s();
        if (b->mkind == 'M') {
            int gi = b->gdp_idx;
            n5_gdp_batch_job_t gj = {
                sc->qkvg, sc->gdp_db, b->gdp_conv, b->gdp_alog, b->gdp_dtbias, b->gdp_onorm,
                m->gdp_conv_state + (size_t)gi * 3u * N5_GDP_QKV_DIM,
                m->gdp_S + (size_t)gi * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM,
                sc->gdp_y, NULL, NULL, 1, 0
            };
            n5_pool_run(&m->pool, n5_gdp_fused_worker, &gj);
        } else {
            n5_dsa_attend(m, b, m->pos, sc->qkvg, dsa_n_sel, dsa_sel, sc->dsa_o);
        }
        m->t_gdp_dsa += n5_now_s() - tg0;

        /* Fire mixer wo (gdp_wo runs from VTCM!) async while running remaining hits if small */
        int npu_wo_async = 0;
#ifdef N5_HAS_NPU
        if (m->npu.enabled) {
            const n5_q4_t *wm = (b->mkind == 'M') ? &b->gdp_wo : &b->dsa_wo;
            const float *wi   = (b->mkind == 'M') ? sc->gdp_y  : sc->dsa_o;
            if (wm->tile32_va && n5_npu_tile32_start(&m->npu, wm->tile32_va, wm->M, wm->K, wi,
                                                     Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
                npu_wo_async = 1;
            }
        }
#endif
        if (npu_wo_async && b->fkind == 'E' && hit_done < n_hits) {
            double tc0 = n5_now_s();
            int rem_h = n_hits - hit_done;
            const uint8_t *ptrs[N5_TOP_K]; float rws[N5_TOP_K];
            for (int i = 0; i < rem_h; i++) { ptrs[i] = m->ecache.slot_ptrs[hit_slots[hit_done + i]]; rws[i] = hit_rw[hit_done + i]; }
            n5_run_expert_wave(m, ptrs, rws, rem_h, sc->z_in, &zq, sc->z_acc);
            hit_done = n_hits;
            m->t_moe_cpu += n5_now_s() - tc0;
        }
        tm_wait = n5_now_s();
#ifdef N5_HAS_NPU
        if (npu_wo_async) {
            if (n5_npu_tile32_finish(&m->npu, N5_DIM, Q4_NPU_IO_Y_OFF, sc->mix_out) != 0) {
                n5_q4_gemv(m, (b->mkind == 'M') ? &b->gdp_wo : &b->dsa_wo,
                           (b->mkind == 'M') ? sc->gdp_y : sc->dsa_o, sc->mix_out);
            }
        } else
#endif
        {
            n5_q4_gemv(m, (b->mkind == 'M') ? &b->gdp_wo : &b->dsa_wo,
                       (b->mkind == 'M') ? sc->gdp_y : sc->dsa_o, sc->mix_out);
        }
        m->t_npu_dense += n5_now_s() - tm_wait;
        n5_wide_write(streams, b->att_w, b->att_ret, sc->mix_out);

        /* === PHASE C: Dense FFN ('-') OR Shared + Shortcut MoE ('E') === */
        if (b->fkind == '-') {
            n5_wide_read_norm(streams, b->ffn_r, b->ffn_norm, sc->x_ffn);
            double tf0 = n5_now_s();
            n5_q4_gemv(m, &b->ffn_w1, sc->x_ffn, sc->ffn_h);
            n5_clamped_relu2_buf(sc->ffn_h, N5_FFN_DIM);
            int pipe_ok = 0;
#ifdef N5_HAS_NPU
            if (m->npu.enabled && b->ffn_w2a.tile32_va && b->ffn_w2b.tile32_va) {
                if (n5_npu_tile32_start(&m->npu, b->ffn_w2a.tile32_va, N5_DIM, 6144, sc->ffn_h,
                                        0u, Q4_NPU_IO_Y_OFF) == 0) {
                    if (n5_npu_tile32_start(&m->npu, b->ffn_w2b.tile32_va, N5_DIM, 6144, sc->ffn_h + 6144,
                                            6144u * 4u, Q4_NPU_IO_Y_OFF + N5_DIM * 4u) == 0) {
                        int r1 = n5_npu_tile32_finish(&m->npu, N5_DIM, Q4_NPU_IO_Y_OFF, sc->ffn_o1);
                        int r2 = n5_npu_tile32_finish(&m->npu, N5_DIM, Q4_NPU_IO_Y_OFF + N5_DIM * 4u, sc->ffn_o2);
                        if (r1 == 0 && r2 == 0) pipe_ok = 1;
                    } else {
                        (void)n5_npu_tile32_finish(&m->npu, N5_DIM, Q4_NPU_IO_Y_OFF, sc->ffn_o1);
                    }
                }
            }
#endif
            if (!pipe_ok) {
                n5_q4_gemv(m, &b->ffn_w2a, sc->ffn_h, sc->ffn_o1);
                n5_q4_gemv(m, &b->ffn_w2b, sc->ffn_h + 6144, sc->ffn_o2);
            }
            for (int i = 0; i < N5_DIM; i++) sc->ffn_o1[i] += sc->ffn_o2[i];
            m->t_npu_dense += n5_now_s() - tf0;
            n5_wide_write(streams, b->ffn_w, b->ffn_ret, sc->ffn_o1);
        } else if (b->fkind == 'E') {
            n5_wide_read_norm(streams, b->ffn_r, b->ffn_norm, sc->x_ffn);

            /* Fire sh_w1 async on NPU while Oryon runs any remaining hits! */
            int sh1_async = 0;
            (void)sh1_async;
#ifdef N5_HAS_NPU
            if (m->npu.enabled && b->sh_w1.tile32_va &&
                n5_npu_tile32_start(&m->npu, b->sh_w1.tile32_va, N5_EXP_HIDDEN, N5_DIM, sc->x_ffn,
                                    Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
                sh1_async = 1;
            }
#endif
            if (hit_done < n_hits) {
                double tc0 = n5_now_s();
                int rem_h = n_hits - hit_done;
                const uint8_t *ptrs[N5_TOP_K]; float rws[N5_TOP_K];
                for (int i = 0; i < rem_h; i++) { ptrs[i] = m->ecache.slot_ptrs[hit_slots[hit_done + i]]; rws[i] = hit_rw[hit_done + i]; }
                n5_run_expert_wave(m, ptrs, rws, rem_h, sc->z_in, &zq, sc->z_acc);
                hit_done = n_hits;
                m->t_moe_cpu += n5_now_s() - tc0;
            }

            tm_wait = n5_now_s();
#ifdef N5_HAS_NPU
            if (sh1_async) {
                if (n5_npu_tile32_finish(&m->npu, N5_EXP_HIDDEN, Q4_NPU_IO_Y_OFF, sc->sh_h) != 0)
                    n5_q4_gemv(m, &b->sh_w1, sc->x_ffn, sc->sh_h);
            } else
#endif
            {
                n5_q4_gemv(m, &b->sh_w1, sc->x_ffn, sc->sh_h);
            }
            n5_clamped_relu2_buf(sc->sh_h, N5_EXP_HIDDEN);

            /* Fire sh_w2 async on NPU while Oryon drains matched lookahead + cold UFS experts in waves! */
            int sh2_async = 0;
            (void)sh2_async;
#ifdef N5_HAS_NPU
            if (m->npu.enabled && b->sh_w2.tile32_va &&
                n5_npu_tile32_start(&m->npu, b->sh_w2.tile32_va, N5_DIM, N5_EXP_HIDDEN, sc->sh_h,
                                    Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
                sh2_async = 1;
            }
#endif
            m->t_npu_dense += n5_now_s() - tm_wait;

            /* Unified non-blocking drain over BOTH matched lookahead slots AND new cold slots! */
            int tot_pending = n_cold_la + n_cold_new;
            if (tot_pending > 0) {
                uint8_t done_la[N5_TOP_K], done_new[N5_TOP_K];
                memset(done_la, 0, sizeof(done_la));
                memset(done_new, 0, sizeof(done_new));
                int rem = tot_pending;
                while (rem > 0) {
                    const uint8_t *w_ptrs[N5_TOP_K];
                    float w_rws[N5_TOP_K];
                    int w_is_la[N5_TOP_K], w_idx[N5_TOP_K];
                    int wn = 0;
                    for (int li = 0; li < n_cold_la; li++) {
                        if (done_la[li]) continue;
                        int st = atomic_load_explicit(&m->la_done[cold_la_slot[li]], memory_order_acquire);
                        if (st != 0) {
                            done_la[li] = 1; rem--;
                            if (st == 1) {
                                w_ptrs[wn] = m->la_ptrs[cold_la_slot[li]];
                                w_rws[wn] = cold_la_rw[li];
                                w_is_la[wn] = 1; w_idx[wn] = li; wn++;
                            }
                        }
                    }
                    for (int ci = 0; ci < n_cold_new; ci++) {
                        if (done_new[ci]) continue;
                        int st = atomic_load_explicit(&m->cold_s0[ci], memory_order_acquire);
                        if (st != 0) {
                            done_new[ci] = 1; rem--;
                            if (st == 1) {
                                w_ptrs[wn] = m->cold_ptrs[ci];
                                w_rws[wn] = cold_new_rw[ci];
                                w_is_la[wn] = 0; w_idx[wn] = ci; wn++;
                            }
                        }
                    }
                    if (wn > 0) {
                        double tmc = n5_now_s();
                        n5_run_expert_wave(m, w_ptrs, w_rws, wn, sc->z_in, &zq, sc->z_acc);
                        for (int i = 0; i < wn; i++) {
                            if (w_is_la[i]) {
                                int li = w_idx[i];
                                n5_ecache_maybe_admit_swap(&m->ecache, cold_la_gexp[li], &m->la_ptrs[cold_la_slot[li]]);
                            } else {
                                int ci = w_idx[i];
                                n5_ecache_maybe_admit_swap(&m->ecache, m->cold_gexp_arr[ci], &m->cold_ptrs[ci]);
                            }
                        }
                        m->t_moe_cpu += n5_now_s() - tmc;
                    } else {
                        double tw0 = n5_now_s();
                        while (1) {
                            int any = 0;
                            for (int li = 0; li < n_cold_la && !any; li++)
                                if (!done_la[li] && atomic_load_explicit(&m->la_done[cold_la_slot[li]], memory_order_acquire) != 0) any = 1;
                            for (int ci = 0; ci < n_cold_new && !any; ci++)
                                if (!done_new[ci] && atomic_load_explicit(&m->cold_s0[ci], memory_order_acquire) != 0) any = 1;
                            if (any) break;
                            n5_cpu_relax();
                        }
                        m->t_ufs_wait += n5_now_s() - tw0;
                    }
                }
            }

            for (int i = 0; i < n_hits; i++) m->ecache.pinned[hit_slots[i]] = 0;

            double ts2 = n5_now_s();
#ifdef N5_HAS_NPU
            if (sh2_async) {
                if (n5_npu_tile32_finish(&m->npu, N5_DIM, Q4_NPU_IO_Y_OFF, sc->sh_out) != 0)
                    n5_q4_gemv(m, &b->sh_w2, sc->sh_h, sc->sh_out);
            } else
#endif
            {
                n5_q4_gemv(m, &b->sh_w2, sc->sh_h, sc->sh_out);
            }
            m->t_npu_dense += n5_now_s() - ts2;

            n5_rmsnorm(sc->z_acc, b->rnorm, sc->z_norm, N5_LATENT_DIM, N5_RMS_EPS);
            n5_q8_gemv(m, &b->up, sc->z_norm, sc->routed_out);
            for (int i = 0; i < N5_DIM; i++) sc->sh_out[i] += sc->routed_out[i];
            n5_wide_write(streams, b->ffn_w, b->ffn_ret, sc->sh_out);
        }

        if (m->parity_streams) {
            memcpy(m->parity_streams + (size_t)bi * N5_N_STREAMS * N5_DIM, streams, sizeof(streams));
        }
    }

    m->pos++;
    if (m->prefill_h_ring && m->prefill_h_cnt < m->prefill_h_cap) {
        n5_wide_read_norm(streams, m->final_r, m->final_norm, sc->x_att);
        memcpy(m->prefill_h_ring + (size_t)m->prefill_h_cnt * N5_DIM, sc->x_att, N5_DIM * sizeof(float));
        m->prefill_h_cnt++;
    }
    if (!compute_logits) return 0;

    double tl0 = n5_now_s();
    n5_wide_read_norm(streams, m->final_r, m->final_norm, sc->x_att);
    memcpy(m->last_h_trunk, sc->x_att, sizeof(m->last_h_trunk));
#ifdef N5_HAS_NPU
    if (m->npu.enabled && m->lm_head_va[0]) {
        float *zc = NULL;
        if (n5_npu_lm_head_b1(&m->npu, m->lm_head_va, sc->x_att, &zc) == 0 && zc) {
            m->logits_ptr = zc;
            m->t_lm_head += n5_now_s() - tl0;
            return 0;
        }
    }
#endif
    n5_q4_gemv(m, &m->lm_head, sc->x_att, m->logits);
    m->logits_ptr = m->logits;
    m->t_lm_head += n5_now_s() - tl0;
    return 0;
}

/* ---------------- Phase 2 v3.0: Batched Layer-Outer Macro-MoE Prefill (Continuous 16-Slot UFS + Multi-Token GEMM!) ---------------- */
typedef struct {
    int        is_q233;
    int        B;
    int        n_exps;
    const uint8_t *const *exp_ptrs;
    const uint8_t *exp_cnt;
    const uint8_t (*exp_toks)[N5_PREFILL_MAX_C];
    const float   (*exp_ws)[N5_PREFILL_MAX_C];
    const int *exp_ids;
    const float *B_zin;
    const n5_zquant_t *B_zq;
    float     *tzacc; /* [nt][B][768] */
    atomic_int next_e;
} n5_pf_wave_t;

static void n5_pf_wave_worker(int tid, int nt, void *ctx) {
    (void)nt;
    n5_pf_wave_t *j = (n5_pf_wave_t *)ctx;
    float *zl = j->tzacc + (size_t)tid * (size_t)j->B * N5_LATENT_DIM;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&j->next_e, 1, memory_order_relaxed);
        if (idx >= j->n_exps) break;
        int e = j->exp_ids[idx];
        const uint8_t *eb = j->exp_ptrs[idx];
        int cnt = j->exp_cnt[e];
        for (int c0 = 0; c0 < cnt; c0 += 4) {
            int nb = (cnt - c0 < 4) ? (cnt - c0) : 4;
            const float *zf[4]; const n5_zquant_t *zq[4]; float rw[4]; float *zd[4];
            for (int k = 0; k < nb; k++) {
                int t = j->exp_toks[e][c0 + k];
                zf[k] = j->B_zin + (size_t)t * N5_LATENT_DIM;
                zq[k] = &j->B_zq[t];
                rw[k] = j->exp_ws[e][c0 + k];
                zd[k] = zl + (size_t)t * N5_LATENT_DIM;
            }
            n5_expert_multi_b4(eb, j->is_q233, nb, zf, zq, rw, zd, NULL, NULL);
        }
    }
}

#define N5_PF_RING 16

static int n5_prefill_batch(n5_model_t *m, const int32_t *toks, int n_toks, int compute_last_logits) {
    if (n_toks <= 0) return 0;
    if (m->pos + n_toks > m->max_seq) return -1;
    if (n_toks <= 3) {
        for (int i = 0; i < n_toks; i++) {
            int rc = n5_forward_token(m, toks[i], compute_last_logits && (i == n_toks - 1));
            if (rc != 0) return rc;
        }
        return 0;
    }

    int C_max = m->prefill_chunk > 0 ? m->prefill_chunk : 64;
    if (C_max > N5_PREFILL_MAX_C) C_max = N5_PREFILL_MAX_C;
    int nt = m->pool.nt > 0 ? m->pool.nt : 1;

    float *B_streams = (float *)malloc((size_t)C_max * N5_N_STREAMS * N5_DIM * sizeof(float));
    float *B_x       = (float *)malloc((size_t)C_max * N5_DIM * sizeof(float));
    float *B_xsc     = (float *)malloc((size_t)C_max * N5_DIM * sizeof(float));
    float *B_qkvg    = (float *)malloc((size_t)C_max * N5_GDP_QKVG_DIM * sizeof(float));
    float *B_mid     = (float *)malloc((size_t)C_max * N5_FFN_DIM * sizeof(float));
    float *B_out     = (float *)malloc((size_t)C_max * N5_DIM * sizeof(float));
    float *B_out2    = (float *)malloc((size_t)C_max * N5_DIM * sizeof(float));
    float *B_zin     = (float *)malloc((size_t)C_max * N5_LATENT_DIM * sizeof(float));
    float *B_zacc    = (float *)malloc((size_t)C_max * N5_LATENT_DIM * sizeof(float));
    float *B_znorm   = (float *)malloc((size_t)C_max * N5_LATENT_DIM * sizeof(float));
    float *B_tzacc   = (float *)malloc((size_t)nt * (size_t)C_max * N5_LATENT_DIM * sizeof(float));
    float *B_gate    = (float *)malloc((size_t)C_max * N5_N_EXPERTS * sizeof(float));
    float *B_db      = (float *)malloc((size_t)C_max * 96u * sizeof(float));
    int8_t *B_q8q    = (int8_t *)malloc((size_t)C_max * N5_DIM);
    float *B_q8s     = (float *)malloc((size_t)C_max * (N5_DIM / 64u) * sizeof(float));
    uint16_t *B_bf16 = (uint16_t *)malloc((size_t)C_max * N5_DIM * sizeof(uint16_t));
    n5_zquant_t *B_zq = (n5_zquant_t *)malloc((size_t)C_max * sizeof(n5_zquant_t));
    uint8_t *ring_buf[N5_PF_RING];
    int ring_ok = 1;
    for (int i = 0; i < N5_PF_RING; i++) {
        ring_buf[i] = (uint8_t *)n5_aligned_alloc(4096, m->exp_stride);
        if (!ring_buf[i]) ring_ok = 0;
    }
    if (!B_streams || !B_x || !B_xsc || !B_qkvg || !B_mid || !B_out || !B_out2 || !B_zin || !B_zacc ||
        !B_znorm || !B_tzacc || !B_gate || !B_db || !B_q8q || !B_q8s || !B_bf16 || !B_zq || !ring_ok) {
        free(B_streams); free(B_x); free(B_xsc); free(B_qkvg); free(B_mid); free(B_out); free(B_out2);
        free(B_zin); free(B_zacc); free(B_znorm); free(B_tzacc); free(B_gate); free(B_db);
        free(B_q8q); free(B_q8s); free(B_bf16); free(B_zq);
        for (int i = 0; i < N5_PF_RING; i++) n5_aligned_free(ring_buf[i]);
        return -2;
    }

    int rc_all = 0;
    double pf_t_npu = 0.0, pf_t_gdp = 0.0, pf_t_moe = 0.0, pf_t_ufs = 0.0;
    uint64_t pf_n_hits = 0, pf_n_cold = 0;
#ifdef N5_HAS_NPU
    uint64_t hmx_ok0 = m->npu.hmx_ok, hmx_fb0 = m->npu.hmx_fb;
#endif
    for (int off = 0; off < n_toks; off += C_max) {
        int B = (n_toks - off < C_max) ? (n_toks - off) : C_max;
        if (B <= 3) {
            /* Tail chunk B=1..3 delegates directly to 3-way overlapped n5_forward_token! */
            for (int t = 0; t < B; t++) {
                rc_all = n5_forward_token(m, toks[off + t], compute_last_logits && (off + t == n_toks - 1));
                if (rc_all != 0) goto done;
            }
            continue;
        }
        int base_pos = m->pos;

        uint16_t emb[N5_DIM];
        for (int t = 0; t < B; t++) {
            int32_t tid = toks[off + t];
            if (tid < 0 || tid >= N5_VOCAB) tid = N5_TOK_UNK;
            if (n5_file_pread(&m->embed_file, emb, sizeof(emb), (uint64_t)tid * sizeof(emb)) != 0) {
                rc_all = -3; goto done;
            }
            float *st = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
            for (int i = 0; i < N5_DIM; i++) {
                float v = n5_bf16_to_f32(emb[i]);
                st[i] = st[N5_DIM + i] = st[2 * N5_DIM + i] = v;
            }
        }

        uint8_t exp_cnt[N5_N_EXPERTS];
        uint8_t exp_toks[N5_N_EXPERTS][N5_PREFILL_MAX_C];
        float   exp_ws[N5_N_EXPERTS][N5_PREFILL_MAX_C];

        for (int bi = 0; bi < N5_N_BLOCKS; bi++) {
            const n5_block_t *b = &m->blocks[bi];

            for (int t = 0; t < B; t++) {
                n5_wide_read_norm((const float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                  b->att_r, b->att_norm, B_x + (size_t)t * N5_DIM);
            }

            /* Shortcut MoE Prologue: batched gate + IMMEDIATE 16-slot UFS kick-off BEFORE NPU mixer! */
            int hit_ids[N5_N_EXPERTS], hit_slots[N5_N_EXPERTS], n_hits = 0;
            const uint8_t *hit_ptrs[N5_N_EXPERTS];
            int cold_list[N5_N_EXPERTS], n_cold = 0;
            atomic_int ring_done[N5_PF_RING];
            int ring_exp[N5_PF_RING];
            int ring_submitted = 0;

            if (b->fkind == 'E') {
                memset(exp_cnt, 0, sizeof(exp_cnt));
                for (int t = 0; t < B; t++) {
                    n5_wide_read_norm((const float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                      b->sc_r, b->sc_norm, B_xsc + (size_t)t * N5_DIM);
                }
                /* Single batched BF16 GEMM for all B router gates! */
                n5_bf16_gemm(m, &b->gate, B, B_xsc, B_gate, B_bf16);
                for (int t = 0; t < B; t++) {
                    const float *gl = B_gate + (size_t)t * N5_N_EXPERTS;
                    float scores[N5_N_EXPERTS], keys[N5_N_EXPERTS];
                    uint8_t used[N5_N_EXPERTS]; memset(used, 0, sizeof(used));
                    for (int e = 0; e < N5_N_EXPERTS; e++) { scores[e] = n5_sigmoid(gl[e]); keys[e] = scores[e] + b->rbias[e]; }
                    int tids[N5_TOP_K]; float tw[N5_TOP_K], wsum = 0.0f;
                    for (int k = 0; k < N5_TOP_K; k++) {
                        int best = 0; float bv = -1e30f;
                        for (int e = 0; e < N5_N_EXPERTS; e++) if (!used[e] && keys[e] > bv) { bv = keys[e]; best = e; }
                        used[best] = 1; tids[k] = best; tw[k] = scores[best]; wsum += scores[best];
                    }
                    float inv = (wsum > 1e-12f) ? (N5_ROUTED_SCALE / wsum) : 0.0f;
                    for (int k = 0; k < N5_TOP_K; k++) {
                        int e = tids[k];
                        int c = exp_cnt[e]++;
                        exp_toks[e][c] = (uint8_t)t;
                        exp_ws[e][c] = tw[k] * inv;
                    }
                }
                /* Classify hits vs ascending-LBA cold_list and launch first 16 cold experts NOW! */
                for (int e = 0; e < N5_N_EXPERTS; e++) {
                    if (exp_cnt[e] == 0) continue;
                    int gexp = b->moe_idx * N5_N_EXPERTS + e;
                    for (int c = 0; c < exp_cnt[e]; c++) n5_ecache_touch(&m->ecache, gexp);
                    int slot = m->ecache.exp_to_slot[gexp];
                    if (slot >= 0) {
                        m->ecache.last_use[slot] = m->ecache.tick;
                        m->ecache.pinned[slot] = 1;
                        m->ecache.hits += (uint64_t)exp_cnt[e];
                        hit_ids[n_hits] = e;
                        hit_slots[n_hits] = slot;
                        hit_ptrs[n_hits] = m->ecache.slot_ptrs[slot];
                        n_hits++;
                    } else {
                        m->ecache.misses += (uint64_t)exp_cnt[e];
                        cold_list[n_cold++] = e;
                    }
                }
                for (int s = 0; s < N5_PF_RING; s++) {
                    if (ring_submitted < n_cold) {
                        int e = cold_list[ring_submitted++];
                        ring_exp[s] = e;
                        atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                        n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + e, 1, 0, ring_buf[s], &ring_done[s], NULL);
                    } else {
                        ring_exp[s] = -1;
                        atomic_store_explicit(&ring_done[s], 2, memory_order_relaxed);
                    }
                }
                if (ring_submitted > 0) n5_iopool_wake(&m->iopool);

                /* Single batched Q8 GEMM for all B down projections! */
                n5_q8_gemm(m, &b->down, B, B_xsc, B_zin, B_q8q, B_q8s);
                for (int t = 0; t < B; t++) {
                    n5_quantize_z768(B_zin + (size_t)t * N5_LATENT_DIM, m->exp_fmt == N5_EXP_FMT_Q233_5L, &B_zq[t]);
                }
            }

                /* Batched Mixer (HMX FP16 + Head-Outer L1D GDP!) — UFS 4.0 is streaming behind all of this! */
            pf_n_hits += (uint64_t)n_hits;
            pf_n_cold += (uint64_t)n_cold;
            if (b->mkind == 'M') {
                double t0 = n5_now_s();
                n5_q4_gemm(m, &b->gdp_qkvg, B, B_x, B_qkvg);
                pf_t_npu += n5_now_s() - t0;
                double t1 = n5_now_s();
                n5_bf16_gemm(m, &b->gdp_db, B, B_x, B_db, B_bf16);
                int gi = b->gdp_idx;
                n5_gdp_batch_job_t gj = {
                    B_qkvg, B_db, b->gdp_conv, b->gdp_alog, b->gdp_dtbias, b->gdp_onorm,
                    m->gdp_conv_state + (size_t)gi * 3u * N5_GDP_QKV_DIM,
                    m->gdp_S + (size_t)gi * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM,
                    B_mid, NULL, NULL, B, 0
                };
                n5_pool_run(&m->pool, n5_gdp_fused_worker, &gj);
                pf_t_gdp += n5_now_s() - t1;
                double t2 = n5_now_s();
                n5_q4_gemm(m, &b->gdp_wo, B, B_mid, B_out);
                pf_t_npu += n5_now_s() - t2;
            } else {
                double t0 = n5_now_s();
                n5_q4_gemm(m, &b->dsa_qkv, B, B_x, B_qkvg);
                pf_t_npu += n5_now_s() - t0;
                double t1 = n5_now_s();
                int sel_buf[N5_IDX_TOPK];
                for (int t = 0; t < B; t++) {
                    int n_sel = 0; const int *sel = NULL;
                    n5_dsa_prepare_indexer(m, b, B_x + (size_t)t * N5_DIM, base_pos + t, sel_buf, &n_sel, &sel);
                    n5_dsa_attend(m, b, base_pos + t, B_qkvg + (size_t)t * N5_DSA_QKV_DIM,
                                  n_sel, sel, B_mid + (size_t)t * N5_DSA_Q_DIM);
                }
                pf_t_gdp += n5_now_s() - t1;
                double t2 = n5_now_s();
                n5_q4_gemm(m, &b->dsa_wo, B, B_mid, B_out);
                pf_t_npu += n5_now_s() - t2;
            }
            for (int t = 0; t < B; t++) {
                n5_wide_write((float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                              b->att_w, b->att_ret, B_out + (size_t)t * N5_DIM);
            }

            /* FFN / Macro-MoE */
            if (b->fkind == '-') {
                for (int t = 0; t < B; t++) {
                    n5_wide_read_norm((const float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                      b->ffn_r, b->ffn_norm, B_x + (size_t)t * N5_DIM);
                }
                n5_q4_gemm(m, &b->ffn_w1, B, B_x, B_mid);
                n5_clamped_relu2_buf(B_mid, (size_t)B * N5_FFN_DIM);
                /* Reuse dead B_qkvg (B * 18432 floats >= 2 * B * 6144 floats!) -> zero malloc/free! */
                float *ha = B_qkvg;
                float *hb = B_qkvg + (size_t)B * 6144u;
                for (int t = 0; t < B; t++) {
                    memcpy(ha + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM, 6144u * sizeof(float));
                    memcpy(hb + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM + 6144u, 6144u * sizeof(float));
                }
                n5_q4_gemm(m, &b->ffn_w2a, B, ha, B_out);
                n5_q4_gemm(m, &b->ffn_w2b, B, hb, B_out2);
                for (int t = 0; t < B; t++) {
                    float *o1 = B_out + (size_t)t * N5_DIM, *o2 = B_out2 + (size_t)t * N5_DIM;
                    for (int i = 0; i < N5_DIM; i++) o1[i] += o2[i];
                    n5_wide_write((float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                  b->ffn_w, b->ffn_ret, o1);
                }
            } else if (b->fkind == 'E') {
                for (int t = 0; t < B; t++) {
                    n5_wide_read_norm((const float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                      b->ffn_r, b->ffn_norm, B_x + (size_t)t * N5_DIM);
                }
                double t_sh0 = n5_now_s();
                n5_q4_gemm(m, &b->sh_w1, B, B_x, B_mid);
                n5_clamped_relu2_buf(B_mid, (size_t)B * N5_EXP_HIDDEN);
                n5_q4_gemm(m, &b->sh_w2, B, B_mid, B_out);
                pf_t_npu += n5_now_s() - t_sh0;

                memset(B_tzacc, 0, (size_t)nt * (size_t)B * N5_LATENT_DIM * sizeof(float));

                /* 1. Whole-Expert Multi-Token Wave over ALL RAM-hit experts (1 single barrier!) */
                if (n_hits > 0) {
                    double tm0 = n5_now_s();
                    n5_pf_wave_t pw = {
                        m->exp_fmt == N5_EXP_FMT_Q233_5L, B, n_hits, hit_ptrs, exp_cnt,
                        exp_toks, exp_ws, hit_ids, B_zin, B_zq, B_tzacc, 0
                    };
                    n5_pool_run(&m->pool, n5_pf_wave_worker, &pw);
                    pf_t_moe += n5_now_s() - tm0;
                }

                /* 2. Continuous 16-Slot Streaming Cold Wave (6-core parallel for small waves, zero idle cores!) */
                int cold_rem = n_cold;
                while (cold_rem > 0) {
                    const uint8_t *w_ptrs[N5_PF_RING];
                    int w_ids[N5_PF_RING], w_slots[N5_PF_RING];
                    int wn = 0;
                    for (int s = 0; s < N5_PF_RING; s++) {
                        if (ring_exp[s] < 0) continue;
                        int st = atomic_load_explicit(&ring_done[s], memory_order_acquire);
                        if (st != 0) {
                            if (st == 1) {
                                w_ptrs[wn] = ring_buf[s];
                                w_ids[wn]  = ring_exp[s];
                                w_slots[wn] = s;
                                wn++;
                            } else {
                                cold_rem--;
                                if (ring_submitted < n_cold) {
                                    int ne = cold_list[ring_submitted++];
                                    ring_exp[s] = ne;
                                    atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                                    n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + ne, 1, 0, ring_buf[s], &ring_done[s], NULL);
                                    n5_iopool_wake(&m->iopool);
                                } else {
                                    ring_exp[s] = -1;
                                }
                            }
                        }
                    }
                    /* When >= nt cold experts remain, wait briefly for a full nt-expert wave so ALL cores
                     * run multi-token weight-sharing n5_pf_wave_worker in 1 barrier instead of splitting! */
                    int want_wn = (cold_rem >= nt) ? nt : cold_rem;
                    if (wn >= want_wn) {
                        double tm0 = n5_now_s();
                        if (wn < nt) {
                            for (int i = 0; i < wn; i++) {
                                int e = w_ids[i];
                                int cnt = exp_cnt[e];
                                for (int c = 0; c < cnt; c++) {
                                    int t = exp_toks[e][c];
                                    int nnz = 0;
                                    n5_run_expert_w1(m, w_ptrs[i], B_zin + (size_t)t * N5_LATENT_DIM, &B_zq[t],
                                                     m->sc->exp_h, m->sc->exp_nz, &nnz);
                                    n5_run_expert_w2(m, w_ptrs[i] + m->slice_bytes, m->sc->exp_h, m->sc->exp_nz, nnz,
                                                     exp_ws[e][c], B_tzacc + (size_t)t * N5_LATENT_DIM);
                                }
                            }
                        } else {
                            n5_pf_wave_t pw = {
                                m->exp_fmt == N5_EXP_FMT_Q233_5L, B, wn, w_ptrs, exp_cnt,
                                exp_toks, exp_ws, w_ids, B_zin, B_zq, B_tzacc, 0
                            };
                            n5_pool_run(&m->pool, n5_pf_wave_worker, &pw);
                        }
                        pf_t_moe += n5_now_s() - tm0;
                        int refilled = 0;
                        for (int i = 0; i < wn; i++) {
                            int s = w_slots[i], e = w_ids[i];
                            int gexp = b->moe_idx * N5_N_EXPERTS + e;
                            if (m->ecache.used_slots < m->ecache.n_slots || exp_cnt[e] >= 2) {
                                n5_ecache_maybe_admit_swap(&m->ecache, gexp, &ring_buf[s]);
                            }
                            cold_rem--;
                            if (ring_submitted < n_cold) {
                                int ne = cold_list[ring_submitted++];
                                ring_exp[s] = ne;
                                atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                                n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + ne, 1, 0, ring_buf[s], &ring_done[s], NULL);
                                refilled = 1;
                            } else {
                                ring_exp[s] = -1;
                            }
                        }
                        if (refilled) n5_iopool_wake(&m->iopool);
                    } else {
                        double tw0 = n5_now_s();
                        while (1) {
                            int ready_now = 0;
                            for (int s = 0; s < N5_PF_RING; s++) {
                                if (ring_exp[s] >= 0 && atomic_load_explicit(&ring_done[s], memory_order_acquire) != 0) ready_now++;
                            }
                            if (ready_now >= want_wn) break;
                            n5_cpu_relax();
                        }
                        pf_t_ufs += n5_now_s() - tw0;
                    }
                }
                for (int i = 0; i < n_hits; i++) m->ecache.pinned[hit_slots[i]] = 0;

                /* Reduce thread-local z_acc -> B_zacc -> RMSNorm -> Batched Q8 up GEMM! */
                memset(B_zacc, 0, (size_t)B * N5_LATENT_DIM * sizeof(float));
                for (int tid = 0; tid < nt; tid++) {
                    const float *src = B_tzacc + (size_t)tid * (size_t)B * N5_LATENT_DIM;
                    size_t n_el = (size_t)B * N5_LATENT_DIM;
                    for (size_t i = 0; i < n_el; i++) B_zacc[i] += src[i];
                }
                for (int t = 0; t < B; t++) {
                    n5_rmsnorm(B_zacc + (size_t)t * N5_LATENT_DIM, b->rnorm,
                               B_znorm + (size_t)t * N5_LATENT_DIM, N5_LATENT_DIM, N5_RMS_EPS);
                }
                n5_q8_gemm(m, &b->up, B, B_znorm, B_out2, B_q8q, B_q8s);
                for (int t = 0; t < B; t++) {
                    float *so = B_out + (size_t)t * N5_DIM, *ro = B_out2 + (size_t)t * N5_DIM;
                    for (int i = 0; i < N5_DIM; i++) so[i] += ro[i];
                    n5_wide_write((float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                  b->ffn_w, b->ffn_ret, so);
                }
            }
            if (m->parity_streams && (off + B == n_toks)) {
                memcpy(m->parity_streams + (size_t)bi * N5_N_STREAMS * N5_DIM,
                       B_streams + (size_t)(B - 1) * N5_N_STREAMS * N5_DIM,
                       (size_t)N5_N_STREAMS * N5_DIM * sizeof(float));
            }
        }
        m->pos += B;

        /* Capture post-final_norm hidden states for MTP KV prefill sync if requested! */
        if (m->prefill_h_ring) {
            for (int t = 0; t < B && m->prefill_h_cnt < m->prefill_h_cap; t++) {
                n5_wide_read_norm((const float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                  m->final_r, m->final_norm,
                                  m->prefill_h_ring + (size_t)m->prefill_h_cnt * N5_DIM);
                m->prefill_h_cnt++;
            }
        }

        if (compute_last_logits && (off + B == n_toks)) {
            double tl0 = n5_now_s();
            n5_wide_read_norm((const float (*)[N5_DIM])(B_streams + (size_t)(B - 1) * N5_N_STREAMS * N5_DIM),
                              m->final_r, m->final_norm, m->sc->x_att);
            memcpy(m->last_h_trunk, m->sc->x_att, sizeof(m->last_h_trunk));
#ifdef N5_HAS_NPU
            if (m->npu.enabled && m->lm_head_va[0]) {
                float *zc = NULL;
                if (n5_npu_lm_head_b1(&m->npu, m->lm_head_va, m->sc->x_att, &zc) == 0 && zc) {
                    m->logits_ptr = zc;
                    m->t_lm_head += n5_now_s() - tl0;
                    goto done;
                }
            }
#endif
            n5_q4_gemv(m, &m->lm_head, m->sc->x_att, m->logits);
            m->logits_ptr = m->logits;
            m->t_lm_head += n5_now_s() - tl0;
        }
    }
done:
#ifdef N5_HAS_NPU
    fprintf(stderr, "[N5-PF] npu=%.2fs gdp_dsa=%.2fs moe_cpu=%.2fs ufs_wait=%.2fs | uniq_hits=%llu uniq_cold=%llu | hmx=%llu/%llu\n",
            pf_t_npu, pf_t_gdp, pf_t_moe, pf_t_ufs,
            (unsigned long long)pf_n_hits, (unsigned long long)pf_n_cold,
            (unsigned long long)(m->npu.hmx_ok - hmx_ok0),
            (unsigned long long)((m->npu.hmx_ok - hmx_ok0) + (m->npu.hmx_fb - hmx_fb0)));
#else
    fprintf(stderr, "[N5-PF] npu=%.2fs gdp_dsa=%.2fs moe_cpu=%.2fs ufs_wait=%.2fs | uniq_hits=%llu uniq_cold=%llu\n",
            pf_t_npu, pf_t_gdp, pf_t_moe, pf_t_ufs,
            (unsigned long long)pf_n_hits, (unsigned long long)pf_n_cold);
#endif
    free(B_streams); free(B_x); free(B_xsc); free(B_qkvg); free(B_mid); free(B_out); free(B_out2);
    free(B_zin); free(B_zacc); free(B_znorm); free(B_tzacc); free(B_gate); free(B_db);
    free(B_q8q); free(B_q8s); free(B_bf16); free(B_zq);
    for (int i = 0; i < N5_PF_RING; i++) n5_aligned_free(ring_buf[i]);
    return rc_all;
}

/* ---------------- Full-Vocab Zero-Truncation min_p + temp Sampling ---------------- */
static inline float n5_randf(uint64_t *rng) {
    uint64_t x = *rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *rng = x;
    return (float)((x >> 40) * (1.0 / 16777216.0));
}

static int32_t n5_sample(n5_model_t *m, const float *logits, float temp, float min_p) {
    int32_t best = 0;
    float max_l = logits[0];
    for (int i = 1; i < N5_VOCAB; i++) {
        if (logits[i] > max_l) { max_l = logits[i]; best = i; }
    }
    if (temp <= 1e-4f) return best;
    float inv_t = 1.0f / temp;
    float thr = (min_p > 0.0f) ? (max_l + temp * logf(min_p)) : -1e30f;

    int32_t *ids = m->sc->samp_ids;
    float *probs = m->sc->samp_probs;
    int cnt = 0;
    double sum = 0.0;
    for (int i = 0; i < N5_VOCAB; i++) {
        if (logits[i] >= thr) {
            float p = expf((logits[i] - max_l) * inv_t);
            ids[cnt] = i; probs[cnt] = p; sum += p; cnt++;
        }
    }
    if (cnt <= 1 || sum <= 0.0) return best;
    float r = n5_randf(&m->rng) * (float)sum;
    float acc = 0.0f;
    for (int i = 0; i < cnt; i++) {
        acc += probs[i];
        if (acc >= r) return ids[i];
    }
    return ids[cnt - 1];
}

#include "nemo5_spec.h"

#ifndef N5_EMBEDDED
/* ---------------- Comprehensive Self-Tests (Zero Weights Needed) ---------------- */
static int n5_run_self_test(void) {
    n5_init_lut5();
    n5_pool_t pool; n5_pool_init(&pool, 4);

    /* Test 1: Fused Head-Outer NEON GDP Rank-3 Algebraic WY vs Sequential Reference */
    float *S_ref   = (float *)malloc((size_t)(24 * 64 * 128) * sizeof(float));
    float *S_fast  = (float *)malloc((size_t)(24 * 64 * 128) * sizeof(float));
    float *cs_ref  = (float *)malloc((size_t)(3 * N5_GDP_QKV_DIM) * sizeof(float));
    float *cs_fast = (float *)malloc((size_t)(3 * N5_GDP_QKV_DIM) * sizeof(float));
    float *qkvg    = (float *)malloc((size_t)N5_GDP_QKVG_DIM * sizeof(float));
    float *cw      = (float *)malloc((size_t)(N5_GDP_QKV_DIM * 4) * sizeof(float));
    float *cy      = (float *)malloc((size_t)N5_GDP_QKV_DIM * sizeof(float));
    float db[96], alog[24], dtb[24], onw[N5_GDP_OUT_DIM];
    float y_ref[N5_GDP_OUT_DIM], y_fast[N5_GDP_OUT_DIM];
    uint32_t s = 12345u;
    #define NEXTF() (s = s * 1664525u + 1013904223u, ((float)(int32_t)s) * 2e-10f)
    for (int i = 0; i < 24 * 64 * 128; i++) S_ref[i] = S_fast[i] = NEXTF() * 0.2f;
    for (int i = 0; i < 3 * N5_GDP_QKV_DIM; i++) cs_ref[i] = cs_fast[i] = NEXTF();
    for (int i = 0; i < N5_GDP_QKVG_DIM; i++) qkvg[i] = NEXTF();
    for (int i = 0; i < N5_GDP_QKV_DIM * 4; i++) cw[i] = NEXTF() * 0.3f;
    for (int i = 0; i < N5_GDP_OUT_DIM; i++) onw[i] = 0.8f + fabsf(NEXTF());
    for (int i = 0; i < 96; i++) db[i] = NEXTF();
    for (int i = 0; i < 24; i++) { alog[i] = -2.0f + NEXTF(); dtb[i] = NEXTF(); }
    #undef NEXTF

    n5_gdp_batch_job_t gj = { qkvg, db, cw, alog, dtb, onw, cs_fast, S_fast, y_fast, NULL, NULL, 1, 0 };
    n5_pool_run(&pool, n5_gdp_fused_worker, &gj);

    for (int c = 0; c < N5_GDP_QKV_DIM; c++) {
        float *c0 = cs_ref + c, *c1 = cs_ref + N5_GDP_QKV_DIM + c, *c2 = cs_ref + 2 * N5_GDP_QKV_DIM + c;
        float sum = cw[c*4]*(*c0) + cw[c*4+1]*(*c1) + cw[c*4+2]*(*c2) + cw[c*4+3]*qkvg[c];
        *c0 = *c1; *c1 = *c2; *c2 = qkvg[c];
        cy[c] = n5_silu(sum);
    }
    const float qsc = 1.0f / sqrtf(128.0f);
    for (int h = 0; h < 24; h++) {
        float dx = db[h] + dtb[h];
        float gamma = expf(-expf(alog[h]) * ((dx <= 20.0f) ? logf(1.0f + expf(dx)) : dx));
        float *Sh = S_ref + h * 64 * 128;
        for (int i = 0; i < 64 * 128; i++) Sh[i] *= gamma;
        for (int m = 0; m < 3; m++) {
            float bh = n5_sigmoid(db[24 + h * 3 + m]);
            const float *ks = cy + N5K_GDP_Q_DIM + (h * 3 + m) * 128;
            const float *vs = cy + N5K_GDP_Q_DIM + N5K_GDP_K_TOT + (h * 3 + m) * 64;
            float kn[128], sk = 0.0f;
            for (int i = 0; i < 128; i++) sk += ks[i] * ks[i];
            float ik = 1.0f / sqrtf(sk + 1e-6f);
            for (int i = 0; i < 128; i++) kn[i] = ks[i] * ik;
            for (int r = 0; r < 64; r++) {
                float pred = 0.0f;
                for (int i = 0; i < 128; i++) pred += Sh[r * 128 + i] * kn[i];
                float d = bh * (vs[r] - pred);
                for (int i = 0; i < 128; i++) Sh[r * 128 + i] += d * kn[i];
            }
        }
        const float *qs = cy + h * 128;
        float qn[128], sq = 0.0f;
        for (int i = 0; i < 128; i++) sq += qs[i] * qs[i];
        float iq = qsc / sqrtf(sq + 1e-6f);
        for (int i = 0; i < 128; i++) qn[i] = qs[i] * iq;
        float ss = 0.0f;
        for (int r = 0; r < 64; r++) {
            float dot = 0.0f;
            for (int i = 0; i < 128; i++) dot += Sh[r * 128 + i] * qn[i];
            float yg = dot * n5_silu(qkvg[N5_GDP_QKV_DIM + h * 64 + r]);
            y_ref[h * 64 + r] = yg; ss += yg * yg;
        }
        float inv = 1.0f / sqrtf(ss / 64.0f + N5_RMS_EPS);
        for (int r = 0; r < 64; r++) y_ref[h * 64 + r] *= inv * onw[h * 64 + r];
    }
    float max_y = 0.0f, max_s = 0.0f;
    for (int i = 0; i < N5_GDP_OUT_DIM; i++) { float e = fabsf(y_ref[i] - y_fast[i]); if (e > max_y) max_y = e; }
    for (int i = 0; i < 24 * 64 * 128; i++) { float e = fabsf(S_ref[i] - S_fast[i]); if (e > max_s) max_s = e; }
    printf("[SELF-TEST 1] Fused Head-Outer NEON GDP WY vs Seq: max_y=%.2e max_S=%.2e %s\n",
           max_y, max_s, (max_y < 1e-5f && max_s < 1e-5f) ? "PASS" : "FAIL");
    free(S_ref); free(S_fast); free(cs_ref); free(cs_fast); free(qkvg); free(cw); free(cy);
    if (max_y >= 1e-5f || max_s >= 1e-5f) { n5_pool_destroy(&pool); return 1; }

    /* Test 2: Profil A MXFP4 4-Row W1 + Block-Scale W2_col vs Dense FP32 Reference */
    uint8_t *mx_s0 = (uint8_t *)malloc(N5K_MX_SLICE_BYTES);
    uint8_t *mx_s1 = (uint8_t *)malloc(N5K_MX_SLICE_BYTES);
    for (size_t i = 0; i < N5K_MX_W1_Q_BYTES; i++) { mx_s0[i] = (uint8_t)(i * 73u + 19u); mx_s1[i] = (uint8_t)(i * 41u + 7u); }
    for (size_t i = 0; i < N5K_MX_W1_S_BYTES; i++) {
        mx_s0[N5K_MX_W1_Q_BYTES + i] = (i % 97 == 0) ? 1u : (122u + (uint8_t)(i & 3u));
        mx_s1[N5K_MX_W1_Q_BYTES + i] = (i % 97 == 0) ? 1u : (121u + (uint8_t)(i & 3u));
    }
    float z[N5_LATENT_DIM], h[N5_EXP_HIDDEN], y_col[N5_LATENT_DIM], y_ref2[N5_LATENT_DIM];
    uint16_t nz[N5_EXP_HIDDEN];
    for (int i = 0; i < N5_LATENT_DIM; i++) z[i] = sinf((float)i * 0.13f) * 0.4f;
    n5_zquant_t zq; n5_quantize_z768(z, 0, &zq);
    n5_w1_job_t w1j = { mx_s0, z, &zq, h, nz, 0, 0 };
    n5_pool_run(&pool, n5_mxfp4_w1_worker, &w1j);
    int nnz = atomic_load(&w1j.nz_cnt);
    memset(y_col, 0, sizeof(y_col));
    n5_w2_job_t w2j = { mx_s1, h, nz, nnz, 0.316f, y_col, 0 };
    n5_pool_run(&pool, n5_mxfp4_w2_col_worker, &w2j);
    memset(y_ref2, 0, sizeof(y_ref2));
    for (int col = 0; col < N5_EXP_HIDDEN; col++) {
        if (h[col] == 0.0f) continue;
        float hj = h[col] * 0.316f;
        for (int r = 0; r < N5_LATENT_DIM; r++) {
            uint8_t byte = mx_s1[(size_t)col * 384u + (r >> 1)];
            uint8_t nib = (r & 1) ? (byte >> 4) : (byte & 0x0Fu);
            y_ref2[r] += hj * (float)N5K_E2M1_X2[nib] * n5_e8m0_half_to_f32(mx_s1[N5K_MX_W1_Q_BYTES + (size_t)(col >> 5) * 768u + r]);
        }
    }
    float max_e2 = 0.0f, max_v2 = 1e-6f;
    for (int r = 0; r < N5_LATENT_DIM; r++) {
        float e = fabsf(y_col[r] - y_ref2[r]); if (e > max_e2) max_e2 = e;
        float av = fabsf(y_ref2[r]); if (av > max_v2) max_v2 = av;
    }
    float rel_e2 = max_e2 / max_v2;
    printf("[SELF-TEST 2] MXFP4 4-Row W1 + Block-Scale W2_col (nnz=%d): max_err=%.2e rel_err=%.2e %s\n",
           nnz, max_e2, rel_e2, rel_e2 < 5e-5f ? "PASS" : "FAIL");
    free(mx_s0); free(mx_s1);
    if (rel_e2 >= 5e-5f) { n5_pool_destroy(&pool); return 2; }

    /* Test 3: Profil B Q2.33_5L_g24_u4 LUT32 W1 + FP32-LUT W2_col vs Scalar Reference */
    uint8_t *q2_s0 = (uint8_t *)calloc(1, N5K_Q233_SLICE_BYTES);
    uint8_t *q2_s1 = (uint8_t *)calloc(1, N5K_Q233_SLICE_BYTES);
    for (int r = 0; r < N5_EXP_HIDDEN; r++) {
        for (int g = 0; g < 32; g++) {
            uint64_t u0 = 0, u1 = 0;
            for (int t = 0; t < 8; t++) {
                u0 |= (uint64_t)(((r * 7 + g * 13 + t * 19) % 125u)) << (7 * t);
                u1 |= (uint64_t)(((r * 11 + g * 5 + t * 23) % 125u)) << (7 * t);
            }
            memcpy(q2_s0 + (size_t)r * 224u + g * 7, &u0, 7);
            memcpy(q2_s1 + (size_t)r * 224u + g * 7, &u1, 7);
        }
        for (int p = 0; p < 16; p++) {
            q2_s0[N5K_Q233_Q_BYTES + (size_t)r * 16u + p] = (uint8_t)(((r + p) & 0x0Fu) | (((r + p + 3) & 0x0Fu) << 4));
            q2_s1[N5K_Q233_Q_BYTES + (size_t)r * 16u + p] = (uint8_t)(((r + p + 1) & 0x0Fu) | (((r + p + 5) & 0x0Fu) << 4));
        }
        ((uint16_t *)(q2_s0 + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES))[r] = n5_f32_to_fp16(0.0008f);
        ((uint16_t *)(q2_s1 + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES))[r] = n5_f32_to_fp16(0.0007f);
    }
    n5_quantize_z768(z, 1, &zq);
    n5_w1_job_t qw1 = { q2_s0, z, &zq, h, nz, 0, 0 };
    n5_pool_run(&pool, n5_q233_w1_worker, &qw1);
    int qnnz = atomic_load(&qw1.nz_cnt);
    memset(y_col, 0, sizeof(y_col));
    n5_w2_job_t qw2 = { q2_s1, h, nz, qnnz, 0.316f, y_col, 0 };
    n5_pool_run(&pool, n5_q233_w2_col_worker, &qw2);
    memset(y_ref2, 0, sizeof(y_ref2));
    for (int col = 0; col < N5_EXP_HIDDEN; col++) {
        if (h[col] == 0.0f) continue;
        float csc = h[col] * 0.316f * n5_fp16_to_f32(((uint16_t *)(q2_s1 + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES))[col]);
        for (int g = 0; g < 32; g++) {
            uint8_t sb = q2_s1[N5K_Q233_Q_BYTES + (size_t)col * 16u + (g >> 1)];
            uint8_t s4 = (g & 1) ? (sb >> 4) : (sb & 0x0Fu);
            int8_t w24[24];
            n5_q233_unpack24(q2_s1 + (size_t)col * 224u + g * 7, w24);
            for (int k = 0; k < 24; k++) y_ref2[g * 24 + k] += csc * (float)s4 * (float)w24[k];
        }
    }
    float max_e3 = 0.0f;
    for (int r = 0; r < N5_LATENT_DIM; r++) { float e = fabsf(y_col[r] - y_ref2[r]); if (e > max_e3) max_e3 = e; }
    printf("[SELF-TEST 3] Profil B Q2.33_5L LUT32 W1 + FP32-LUT W2_col (nnz=%d): max_err=%.2e %s\n",
           qnnz, max_e3, max_e3 < 1e-4f ? "PASS" : "FAIL");
    free(q2_s0); free(q2_s1);
    if (max_e3 >= 1e-4f) { n5_pool_destroy(&pool); return 3; }

    /* Test 4: O(N) Hoare Quickselect Top-2048 over 8192 elements */
    n5_idx_ent_t *ents = (n5_idx_ent_t *)malloc(8192 * sizeof(n5_idx_ent_t));
    for (int i = 0; i < 8192; i++) {
        ents[i].pos = i;
        ents[i].score = sinf((float)i * 1.71f) + cosf((float)i * 0.37f);
    }
    n5_quickselect_topk(ents, 8192, 2048);
    float min_top = 1e30f, max_bot = -1e30f;
    for (int i = 0; i < 2048; i++) if (ents[i].score < min_top) min_top = ents[i].score;
    for (int i = 2048; i < 8192; i++) if (ents[i].score > max_bot) max_bot = ents[i].score;
    int ok4 = (min_top >= max_bot - 1e-6f);
    printf("[SELF-TEST 4] O(N) Quickselect Top-2048/8192: min_top=%.5f >= max_bot=%.5f %s\n",
           min_top, max_bot, ok4 ? "PASS" : "FAIL");
    free(ents);
    n5_pool_destroy(&pool);
    return ok4 ? 0 : 4;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) return n5_run_self_test();

    const char *dir = NULL, *exp_path = NULL, *hot_path = NULL;
    const char *save_state = NULL, *load_state = NULL;
    const char *prompt = "Merhaba! Kendini tek cumlede tanit.";
    const char *effort = "low";
    const char *skel_dir = "/data/local/tmp/v15";
    const char *raw_tokens = NULL, *dump_parity = NULL;
    const char *spec_mode = "off"; /* off | sam | mtp */
    int nthreads = 6, cache_mb = 2500, max_seq = 4096, gen_tokens = 64, use_npu = 1;
    int prefill_chunk = 64, batch_prefill = 1, mtp_k = 2, trunc_budget = -1, mtp_pin = 1, raw_prompt = 0;
    float temp = 1.0f, min_p = 0.005f, tail_skip = 0.0f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
        else if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) exp_path = argv[++i];
        else if (strcmp(argv[i], "--hot") == 0 && i + 1 < argc) hot_path = argv[++i];
        else if (strcmp(argv[i], "--save-state") == 0 && i + 1 < argc) save_state = argv[++i];
        else if (strcmp(argv[i], "--load-state") == 0 && i + 1 < argc) load_state = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--raw") == 0) raw_prompt = 1;
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) raw_tokens = argv[++i];
        else if (strcmp(argv[i], "--dump-parity") == 0 && i + 1 < argc) dump_parity = argv[++i];
        else if (strcmp(argv[i], "--effort") == 0 && i + 1 < argc) effort = argv[++i];
        else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) spec_mode = argv[++i];
        else if (strcmp(argv[i], "--mtp-k") == 0 && i + 1 < argc) mtp_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trunc-budget") == 0 && i + 1 < argc) trunc_budget = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mtp-no-pin") == 0) mtp_pin = 0;
        else if (strcmp(argv[i], "--skel") == 0 && i + 1 < argc) skel_dir = argv[++i];
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if ((strcmp(argv[i], "--cache-mb") == 0 || strcmp(argv[i], "--cache") == 0) && i + 1 < argc) cache_mb = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) max_seq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen_tokens = atoi(argv[++i]);
        else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) prefill_chunk = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-batch-prefill") == 0) batch_prefill = 0;
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) temp = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) min_p = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--tail-skip") == 0 && i + 1 < argc) tail_skip = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--greedy") == 0) temp = 0.0f;
        else if (strcmp(argv[i], "--no-npu") == 0) use_npu = 0;
    }
    if (!dir) {
        fprintf(stderr, "Usage: %s --dir <packed-nemo5> [--experts <path>] [--spec off|sam|mtp] [--mtp-k 2] [--trunc-budget 55|85] [--hot <m5hot>] [--prompt ...] [--effort low|high|max|none] [--gen 64] [--greedy] [--no-npu] [--self-test]\n", argv[0]);
        return 1;
    }

    int use_sam = (strcmp(spec_mode, "sam") == 0 || strcmp(spec_mode, "mtp") == 0);
    int use_mtp = (strcmp(spec_mode, "mtp") == 0);

    /* If MTP pinned RAM is requested on Android, reserve 1.1 GiB so elastic cache + MTP both fit cleanly! */
    int req_cache = cache_mb;
    if (use_mtp && mtp_pin) {
        int avail0 = n5_mem_available_mb();
        if (avail0 > 0) {
            int max_with_mtp = avail0 - 2450 - 1100; /* 2.45 GiB NPU + 1.1 GiB MTP/spec + 1.1 GiB OS */
            if (max_with_mtp < 512) max_with_mtp = 512;
            if (req_cache > max_with_mtp) req_cache = max_with_mtp;
        }
    }

    static n5_model_t model;
    if (n5_model_load(&model, dir, exp_path, nthreads, req_cache, max_seq, use_npu, skel_dir) != 0) {
        fprintf(stderr, "[N5] Model load failed!\n");
        return 1;
    }
    model.tail_skip_eps = tail_skip;
    model.prefill_chunk = prefill_chunk;
    if (trunc_budget < 0) {
        trunc_budget = (model.exp_fmt == N5_EXP_FMT_Q233_5L) ? 160 : 110;
    }
    if (hot_path) n5_ec_prewarm(&model.ecache, &model.iopool, hot_path);
    if (load_state) {
        double ts0 = n5_now_s();
        if (n5_state_load(&model, load_state) == 0)
            fprintf(stderr, "[N5] Loaded .n5pc state (%s) pos=%d in %.1f ms\n", load_state, model.pos, (n5_now_s() - ts0) * 1e3);
    }

    n5_sam_t sam; memset(&sam, 0, sizeof(sam));
    n5_mtp_t mtp; memset(&mtp, 0, sizeof(mtp));
    n5_spec_bufs_t sbuf; memset(&sbuf, 0, sizeof(sbuf));
    if (use_sam) n5_sam_init(&sam, 3);
    if (use_mtp) {
        if (n5_mtp_load(&model, &mtp, dir, mtp_pin) != 0) {
            fprintf(stderr, "[N5] MTP load failed, continuing with SAM only\n");
            use_mtp = 0;
        }
    }

    int32_t ids[4096];
    int n_ids = 0;
    if (raw_tokens) {
        const char *p = raw_tokens;
        while (*p && n_ids < 4096) {
            ids[n_ids++] = (int32_t)strtol(p, (char **)&p, 10);
            if (*p == ',') p++;
        }
    } else if (raw_prompt) {
        if (model.pos == 0) ids[n_ids++] = N5_TOK_BOS;
        n_ids += n5_tok_encode(&model.tok, prompt, ids + n_ids, 4094 - n_ids);
    } else {
        if (model.pos == 0) {
            ids[n_ids++] = N5_TOK_BOS;
            n_ids += n5_tok_append_model_settings(&model.tok, effort, ids + n_ids, 4090 - n_ids);
        }
        ids[n_ids++] = N5_TOK_INST;
        n_ids += n5_tok_encode(&model.tok, prompt, ids + n_ids, 4094 - n_ids);
        ids[n_ids++] = N5_TOK_INST_END;
    }

    fprintf(stderr, "[N5] Prompt tokens: %d (pos=%d, effort=%s, temp=%.2f, min_p=%.4f)\n",
            n_ids, model.pos, effort, temp, min_p);
    if (dump_parity) {
        model.parity_streams = (float *)calloc((size_t)N5_N_BLOCKS * N5_N_STREAMS * N5_DIM, sizeof(float));
    }
    /* Capture prefill post-final_norm hidden states if MTP is active so MTP's KV cache is 100% synced! */
    if (use_mtp && mtp.loaded && n_ids >= 2 && n_ids <= 2048) {
        model.prefill_h_ring = (float *)malloc((size_t)n_ids * N5_DIM * sizeof(float));
        model.prefill_h_cap = model.prefill_h_ring ? n_ids : 0;
        model.prefill_h_cnt = 0;
    }

    n5_pool_set_active(&model.pool, 1);
    double tp0 = n5_now_s();
    int prc = 0;
    if (batch_prefill && n_ids >= 4) {
        prc = n5_prefill_batch(&model, ids, n_ids, 1);
    } else {
        for (int i = 0; i < n_ids && prc == 0; i++) prc = n5_forward_token(&model, ids[i], i == n_ids - 1);
    }
    double dt_p = n5_now_s() - tp0;
    if (prc != 0) { fprintf(stderr, "[N5] Prefill failed (%d)\n", prc); n5_model_free(&model); return 2; }
    fprintf(stderr, "[N5] Prefill %d tok in %.2fs (%.2f tok/s, batch=%d)\n",
            n_ids, dt_p, n_ids / (dt_p > 1e-6 ? dt_p : 1e-6), batch_prefill && n_ids >= 4);

    /* Populate MTP Sparse-MQA KV cache over prompt pairs (tok[i], h_trunk[i-1])! */
    if (use_mtp && mtp.loaded && model.prefill_h_ring && model.prefill_h_cnt == n_ids && n_ids >= 2) {
        double tm0 = n5_now_s();
        float h_tmp[N5_DIM];
        for (int i = 1; i < n_ids; i++) {
            n5_mtp_step(&model, &mtp, ids[i], model.prefill_h_ring + (size_t)(i - 1) * N5_DIM, h_tmp, 0);
        }
        fprintf(stderr, "[N5-MTP] Synced %d prompt KV entries in %.2fs (mtp.pos=%d)\n",
                n_ids - 1, n5_now_s() - tm0, mtp.pos);
    }
    free(model.prefill_h_ring); model.prefill_h_ring = NULL; model.prefill_h_cap = model.prefill_h_cnt = 0;

    if (dump_parity && model.parity_streams) {
        char ps[512], pl[512];
        snprintf(ps, sizeof(ps), "%s/eng_streams.bin", dump_parity);
        snprintf(pl, sizeof(pl), "%s/eng_logits.bin", dump_parity);
        FILE *fs = fopen(ps, "wb");
        if (fs) { fwrite(model.parity_streams, sizeof(float), (size_t)N5_N_BLOCKS * N5_N_STREAMS * N5_DIM, fs); fclose(fs); }
        FILE *fl = fopen(pl, "wb");
        if (fl) { fwrite(model.logits_ptr, sizeof(float), N5_VOCAB, fl); fclose(fl); }
        free(model.parity_streams); model.parity_streams = NULL;
    }
    if (save_state) {
        double ts0 = n5_now_s();
        if (n5_state_save(&model, save_state) == 0)
            fprintf(stderr, "[N5] Saved .n5pc state (%s) pos=%d in %.1f ms\n", save_state, model.pos, (n5_now_s() - ts0) * 1e3);
    }

    if (use_sam) { for (int i = 0; i < n_ids; i++) n5_sam_feed(&sam, ids[i]); }

    /* Reset decode telemetry cleanly after prefill + MTP sync */
    model.ecache.hits = model.ecache.misses = 0;
    model.tot_w2_nz = model.tot_w2_calls = 0;
    model.la_hits = model.la_launched = 0;
    model.t_npu_dense = model.t_ufs_wait = model.t_moe_cpu = model.t_gdp_dsa = model.t_lm_head = 0.0;
    mtp.t_draft = 0.0;

    double td0 = n5_now_s();
    int generated = 0;
    int32_t cur = n5_sample(&model, model.logits_ptr, temp, min_p);
    while (generated < gen_tokens && cur != N5_TOK_EOS) {
        if (cur >= 0 && cur < model.tok.max_id && model.tok.len[cur] > 0) {
            fwrite(model.tok.blob + model.tok.off[cur], 1, model.tok.len[cur], stdout);
            fflush(stdout);
        }
        if (use_sam) n5_sam_feed(&sam, cur);
        generated++;
        if (generated >= gen_tokens) break;

        int32_t drafts[3];
        int nd = 0, from_sam = 0, mtp_saved_pos = mtp.pos;
        int rem_gen = gen_tokens - generated;
        int avail_ctx = model.max_seq - model.pos - 1;
        int want_k = (rem_gen < 3) ? rem_gen : 3;
        if (want_k > avail_ctx) want_k = avail_ctx;
        if (use_sam && want_k >= 1) {
            nd = n5_sam_draft(&sam, drafts, want_k);
            if (nd > 0) from_sam = 1;
        }
        if (nd == 0 && use_mtp && mtp.loaded && want_k >= 1) {
            int mk = (mtp_k < want_k) ? mtp_k : want_k;
            nd = n5_mtp_draft_k(&model, &mtp, cur, model.last_h_trunk, mk, drafts, &mtp_saved_pos);
            if (nd == 0) mtp.pos = mtp_saved_pos; /* rollback if k=0 predicted EOS! */
        }

        if (nd > 0 && model.pos + 1 + nd <= model.max_seq) {
            int n_acc = 0;
            int32_t bonus = N5_TOK_EOS;
            float next_h[N5_DIM];
            float prev_h[N5_DIM];
            memcpy(prev_h, model.last_h_trunk, sizeof(prev_h));
            if (n5_verify_batch(&model, &sbuf, cur, drafts, nd, temp, min_p, trunc_budget,
                                &n_acc, &bonus, next_h) != 0) break;
            memcpy(model.last_h_trunk, next_h, sizeof(next_h));
            if (from_sam) {
                sam.rounds++; sam.drafts += (uint64_t)nd; sam.accepted += (uint64_t)n_acc;
                if (n_acc == 0) { sam.streak = 0; sam.cooldown = 4; }
                else sam.streak++;
                /* Keep MTP KV 100% synced even when SAM handled this round! */
                if (use_mtp && mtp.loaded) {
                    float h_tmp[N5_DIM];
                    n5_mtp_step(&model, &mtp, cur, prev_h, h_tmp, 0);
                    for (int k = 0; k < n_acc; k++) {
                        n5_mtp_step(&model, &mtp, drafts[k], sbuf.b_h_trunk + (size_t)k * N5_DIM, h_tmp, 0);
                    }
                }
            } else if (use_mtp && mtp.loaded) {
                mtp.rounds++; mtp.drafts += (uint64_t)nd; mtp.accepted += (uint64_t)n_acc;
                /* Exact MTP KV sync: steps 0..min(n_acc, nd-1) already written during draft;
                 * if ALL nd drafts accepted, also feed the final accepted draft[nd-1] with true h_trunk! */
                int kept = (n_acc < nd) ? (n_acc + 1) : nd;
                mtp.pos = mtp_saved_pos + kept;
                if (n_acc == nd && nd >= 1) {
                    float h_tmp[N5_DIM];
                    n5_mtp_step(&model, &mtp, drafts[nd - 1], sbuf.b_h_trunk + (size_t)(nd - 1) * N5_DIM, h_tmp, 0);
                }
            }
            for (int k = 0; k < n_acc && generated < gen_tokens; k++) {
                int32_t dt = drafts[k];
                if (dt == N5_TOK_EOS) { cur = N5_TOK_EOS; goto gen_done; }
                if (dt >= 0 && dt < model.tok.max_id && model.tok.len[dt] > 0) {
                    fwrite(model.tok.blob + model.tok.off[dt], 1, model.tok.len[dt], stdout);
                    fflush(stdout);
                }
                if (use_sam) n5_sam_feed(&sam, dt);
                generated++;
            }
            cur = bonus;
        } else {
            float prev_h[N5_DIM];
            memcpy(prev_h, model.last_h_trunk, sizeof(prev_h));
            if (n5_forward_token(&model, cur, 1) != 0) break;
            if (use_mtp && mtp.loaded) {
                float h_tmp[N5_DIM];
                n5_mtp_step(&model, &mtp, cur, prev_h, h_tmp, 0);
            }
            cur = n5_sample(&model, model.logits_ptr, temp, min_p);
        }
    }
gen_done: ;
    n5_pool_set_active(&model.pool, 0);
    double dt_d = n5_now_s() - td0;
    printf("\n");
    uint64_t tot_e = model.ecache.hits + model.ecache.misses;
    double hit_pct = tot_e ? (100.0 * model.ecache.hits / (double)tot_e) : 0.0;
    double zero_pct = model.tot_w2_calls ? (100.0 * (1.0 - (double)model.tot_w2_nz / (model.tot_w2_calls * 4096.0))) : 0.0;
    double la_pct = model.la_launched ? (100.0 * model.la_hits / (double)model.la_launched) : 0.0;
    fprintf(stderr,
        "[N5] Decode %d tok in %.2fs = %.2f tok/s | Cache hit=%.1f%% (%llu/%llu) | ReLU^2 zeros=%.1f%% | Lookahead=%.1f%% (%llu/%llu)\n"
        "[N5] Breakdown: npu_dense=%.2fs ufs_wait=%.2fs moe_cpu=%.2fs gdp_dsa=%.2fs lm_head=%.2fs\n",
        generated, dt_d, generated / (dt_d > 1e-6 ? dt_d : 1e-6),
        hit_pct, (unsigned long long)model.ecache.hits, (unsigned long long)tot_e, zero_pct,
        la_pct, (unsigned long long)model.la_hits, (unsigned long long)model.la_launched,
        model.t_npu_dense, model.t_ufs_wait, model.t_moe_cpu, model.t_gdp_dsa, model.t_lm_head);
    if (sbuf.total_verify_rounds > 0) {
        double acc_pct = sbuf.total_draft_verified ? (100.0 * sbuf.total_draft_accepted / (double)sbuf.total_draft_verified) : 0.0;
        fprintf(stderr,
            "[N5-SPEC] rounds=%llu verified=%llu accepted=%llu (%.1f%%) trunc=%llu | SAM=%llu/%llu | MTP=%llu/%llu (draft=%.2fs)\n",
            (unsigned long long)sbuf.total_verify_rounds,
            (unsigned long long)sbuf.total_draft_verified,
            (unsigned long long)sbuf.total_draft_accepted, acc_pct,
            (unsigned long long)sbuf.truncations,
            (unsigned long long)sam.accepted, (unsigned long long)sam.drafts,
            (unsigned long long)mtp.accepted, (unsigned long long)mtp.drafts, mtp.t_draft);
    }

    if (hot_path) n5_ec_save_hot(&model.ecache, hot_path);
    n5_spec_bufs_free(&sbuf);
    n5_mtp_free(&mtp);
    n5_sam_free(&sam);
    n5_model_free(&model);
    (void)n5_state_reset;
    return 0;
}
#endif
