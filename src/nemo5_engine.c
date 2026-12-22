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

#define N5_PREFILL_MAX_C    128
#define N5_IO_THREADS       4
#define N5_IO_MAX_JOBS      512

#ifdef __ANDROID__
#define N5_SHARED_BASE_DIR  "/data/local/tmp/nemo5"
#else
#define N5_SHARED_BASE_DIR  ""
#endif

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

static int n5_file_readable(const char *path) {
#ifdef _WIN32
    return (path && path[0] && _access(path, 4) == 0);
#else
    return (path && path[0] && access(path, R_OK) == 0);
#endif
}

static void n5_resolve_asset(const char *dir, const char *name, char *out, size_t cap) {
    if (!dir || !name || !out || cap == 0) {
        if (out && cap > 0) out[0] = 0;
        return;
    }
    snprintf(out, cap, "%s/%s", dir, name);
    if (n5_file_readable(out)) return;
    if (N5_SHARED_BASE_DIR[0] && strcmp(N5_SHARED_BASE_DIR, dir) != 0) {
        char fb[512];
        snprintf(fb, sizeof(fb), "%s/%s", N5_SHARED_BASE_DIR, name);
        if (n5_file_readable(fb)) {
            snprintf(out, cap, "%s", fb);
            return;
        }
    }
}

static const char *n5_resolve_asset_dir(const char *dir, const char *name) {
    if (!dir || !name) return dir;
    char p[512];
    snprintf(p, sizeof(p), "%s/%s", dir, name);
    if (n5_file_readable(p)) return dir;
    if (N5_SHARED_BASE_DIR[0] && strcmp(N5_SHARED_BASE_DIR, dir) != 0) {
        snprintf(p, sizeof(p), "%s/%s", N5_SHARED_BASE_DIR, name);
        if (n5_file_readable(p)) return N5_SHARED_BASE_DIR;
    }
    return dir;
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
#if defined(__linux__) && defined(POSIX_FADV_RANDOM)
        posix_fadvise(f->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    }
    struct stat st;
    if (fstat(f->fd, &st) == 0) f->size = (uint64_t)st.st_size;
    f->is_open = 1;
    return 0;
#endif
}

static inline void n5_file_drop_cache(const n5_file_t *f) {
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (f && f->is_open && !f->direct && f->fd >= 0) {
        posix_fadvise(f->fd, 0, 0, POSIX_FADV_DONTNEED);
    }
#else
    (void)f;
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

/* Drop page-aligned interior of an mmap range from RAM & OS page cache (frees ~2.1 GiB post-NPU upload!) */
static void n5_mmap_dontneed_range(const n5_mmap_t *m, const void *ptr, size_t len) {
#if defined(__linux__)
    if (!m || !m->is_open || !m->base || !ptr || len < 8192u) return;
    const uint8_t *p = (const uint8_t *)ptr;
    if (p < m->base || (size_t)(p - m->base) >= m->size) return;
    size_t off = (size_t)(p - m->base);
    if (off + len > m->size) len = m->size - off;
    size_t a0 = (off + 4095u) & ~4095u;
    size_t a1 = (off + len) & ~4095u;
    if (a1 > a0) {
        madvise(m->base + a0, a1 - a0, MADV_DONTNEED);
#ifdef POSIX_FADV_DONTNEED
        if (m->fd >= 0) posix_fadvise(m->fd, (off_t)a0, (off_t)(a1 - a0), POSIX_FADV_DONTNEED);
#endif
    }
#else
    (void)m; (void)ptr; (void)len;
#endif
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
            uint32_t slim = atomic_load_explicit(&p->active, memory_order_relaxed) ? 3000u : 500u;
            if (++spins < slim) {
                n5_cpu_relax();
            } else {
                atomic_fetch_or_explicit(&p->sleeping, my_bit, memory_order_seq_cst);
                if (atomic_load_explicit(&p->gen, memory_order_seq_cst) == last &&
                    !atomic_load_explicit(&p->stop, memory_order_acquire)) {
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
    atomic_fetch_add_explicit(&p->gen, 1u, memory_order_seq_cst); /* prevents futex lost-wakeup deadlock! */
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

/* ---------------- Two-Priority Lock-Free O_DIRECT I/O Rings (Urgent > Lookahead!) ---------------- */
#define N5_IO_RING_CAP        256u
#define N5_IO_RING_MASK       (N5_IO_RING_CAP - 1u)
#define N5_IO_MAX_ION_RANGES  16

typedef struct {
    const uint8_t *base;
    size_t         size;
} n5_ion_range_t;

typedef struct {
    int         global_exp;
    uint8_t     whole;      /* 1 = read exp_stride, 0 = read slice_bytes */
    uint8_t     is_s1;      /* when whole==0: 0=W1 slice, 1=W2 slice */
    uint8_t    *dst;        /* base buffer (4096B-aligned or FastRPC ION) */
    atomic_int *done_ptr;   /* set to 1 (OK), -1 (err), or 2 (cancelled) */
    atomic_int *cancel_ptr; /* optional non-blocking cancel flag */
} n5_io_desc_t;

typedef struct n5_iopool_s n5_iopool_t;
typedef struct { n5_iopool_t *io; int tid; } n5_io_warg_t;

struct n5_iopool_s {
    const n5_file_t *exp_file;
    const n5_pool_t *cpu_pool; /* for pinning I/O workers to non-compute cores! */
    uint32_t         slice_bytes;
    uint32_t         exp_stride;
    uint8_t         *bounce[N5_IO_THREADS]; /* Dalga 4: 4 x 1.98 MiB O_DIRECT bounce buffers for ION targets! */
    n5_ion_range_t   ion_ranges[N5_IO_MAX_ION_RANGES];
    int              n_ion_ranges;
    n5_io_warg_t     wargs[N5_IO_THREADS];
    n5_io_desc_t     ring[N5_IO_RING_CAP];    /* High-priority urgent reads */
    atomic_uint      head;
    atomic_uint      tail;
    n5_io_desc_t     la_ring[N5_IO_RING_CAP]; /* Low-priority speculative lookahead reads */
    atomic_uint      la_head;
    atomic_uint      la_tail;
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
};

static inline int n5_iopool_has_work(n5_iopool_t *io) {
    return (atomic_load_explicit(&io->head, memory_order_seq_cst) !=
            atomic_load_explicit(&io->tail, memory_order_seq_cst)) ||
           (atomic_load_explicit(&io->la_head, memory_order_seq_cst) !=
            atomic_load_explicit(&io->la_tail, memory_order_seq_cst));
}

#ifdef _WIN32
static DWORD WINAPI n5_io_worker(LPVOID arg)
#else
static void *n5_io_worker(void *arg)
#endif
{
    n5_io_warg_t *wa = (n5_io_warg_t *)arg;
    n5_iopool_t *io = wa->io;
    int tid = wa->tid;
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
        n5_io_desc_t d;
        int popped = 0;
        /* Always drain urgent queue BEFORE speculative lookahead (zero head-of-line blocking!) */
        uint32_t h = atomic_load_explicit(&io->head, memory_order_acquire);
        uint32_t t = atomic_load_explicit(&io->tail, memory_order_acquire);
        if (h != t) {
            if (atomic_compare_exchange_weak_explicit(&io->head, &h, h + 1u,
                                                      memory_order_acq_rel, memory_order_relaxed)) {
                d = io->ring[h & N5_IO_RING_MASK];
                popped = 1;
            } else {
                continue;
            }
        } else {
            uint32_t lh = atomic_load_explicit(&io->la_head, memory_order_acquire);
            uint32_t lt = atomic_load_explicit(&io->la_tail, memory_order_acquire);
            if (lh != lt) {
                if (atomic_compare_exchange_weak_explicit(&io->la_head, &lh, lh + 1u,
                                                          memory_order_acq_rel, memory_order_relaxed)) {
                    d = io->la_ring[lh & N5_IO_RING_MASK];
                    popped = 1;
                } else {
                    continue;
                }
            }
        }
        if (!popped) {
            if (atomic_load_explicit(&io->stop, memory_order_acquire)) break;
            int got_work = 0;
            for (int sp = 0; sp < 16000; sp++) {
                if (n5_iopool_has_work(io) || atomic_load_explicit(&io->stop, memory_order_relaxed)) {
                    got_work = 1; break;
                }
                n5_cpu_relax();
            }
            if (got_work) continue;
#ifdef _WIN32
            EnterCriticalSection(&io->cs);
            atomic_fetch_add_explicit(&io->sleeping, 1, memory_order_seq_cst);
            while (!n5_iopool_has_work(io) && !atomic_load_explicit(&io->stop, memory_order_acquire)) {
                SleepConditionVariableCS(&io->cv, &io->cs, INFINITE);
            }
            atomic_fetch_sub_explicit(&io->sleeping, 1, memory_order_relaxed);
            LeaveCriticalSection(&io->cs);
#else
            pthread_mutex_lock(&io->mu);
            atomic_fetch_add_explicit(&io->sleeping, 1, memory_order_seq_cst);
            while (!n5_iopool_has_work(io) && !atomic_load_explicit(&io->stop, memory_order_acquire)) {
                pthread_cond_wait(&io->cv, &io->mu);
            }
            atomic_fetch_sub_explicit(&io->sleeping, 1, memory_order_relaxed);
            pthread_mutex_unlock(&io->mu);
#endif
            continue;
        }
        if (d.cancel_ptr && atomic_load_explicit(d.cancel_ptr, memory_order_relaxed)) {
            if (d.done_ptr) atomic_store_explicit(d.done_ptr, 2, memory_order_release);
        } else {
            uint64_t off = (uint64_t)d.global_exp * (uint64_t)io->exp_stride +
                           ((!d.whole && d.is_s1) ? (uint64_t)io->slice_bytes : 0ULL);
            uint8_t *dst = d.dst + ((!d.whole && d.is_s1) ? io->slice_bytes : 0u);
            size_t   len = d.whole ? (size_t)io->exp_stride : (size_t)io->slice_bytes;
            int use_bounce = 0;
            if (io->exp_file->direct && io->bounce[tid] && len <= (size_t)io->exp_stride) {
                for (int ri = 0; ri < io->n_ion_ranges; ri++) {
                    const uint8_t *rb = io->ion_ranges[ri].base;
                    if (dst >= rb && (size_t)(dst - rb) < io->ion_ranges[ri].size) {
                        use_bounce = 1;
                        break;
                    }
                }
            }
            int rc;
            if (use_bounce) {
                /* Dalga 4: Avoid Android 16 O_DIRECT -> rpcmem DMA-BUF EFAULT on I/O core (zero main-thread stall!) */
                rc = n5_file_pread(io->exp_file, io->bounce[tid], len, off);
                if (rc == 0) memcpy(dst, io->bounce[tid], len);
            } else {
                rc = n5_file_pread(io->exp_file, dst, len, off);
            }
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

static void n5_iopool_init_ex(n5_iopool_t *io, const n5_file_t *ef, const n5_pool_t *cp,
                              uint32_t slice_bytes, uint32_t exp_stride,
                              const n5_ion_range_t *ranges, int n_ranges) {
    memset(io, 0, sizeof(*io));
    io->exp_file = ef;
    io->cpu_pool = cp;
    io->slice_bytes = slice_bytes;
    io->exp_stride = exp_stride;
    if (ranges && n_ranges > 0) {
        int nr = (n_ranges < N5_IO_MAX_ION_RANGES) ? n_ranges : N5_IO_MAX_ION_RANGES;
        for (int i = 0; i < nr; i++) io->ion_ranges[i] = ranges[i];
        io->n_ion_ranges = nr;
        if (ef && ef->direct) {
            for (int t = 0; t < N5_IO_THREADS; t++) {
                io->bounce[t] = (uint8_t *)n5_aligned_alloc(4096, exp_stride);
            }
        }
    }
    for (int t = 0; t < N5_IO_THREADS; t++) {
        io->wargs[t].io  = io;
        io->wargs[t].tid = t;
    }
#ifdef _WIN32
    InitializeCriticalSection(&io->cs);
    InitializeConditionVariable(&io->cv);
    for (int t = 0; t < N5_IO_THREADS; t++)
        io->th[t] = CreateThread(NULL, 0, n5_io_worker, &io->wargs[t], 0, NULL);
#else
    pthread_mutex_init(&io->mu, NULL);
    pthread_cond_init(&io->cv, NULL);
    /* Benchmarked on Honor Magic7 Pro f2fs O_DIRECT: 4 pread threads achieve 2.5x lower decode ufs_wait
     * (0.38s vs 0.95s) than 1-thread Linux kernel AIO and stay pinned off the 6 active compute cores. */
    for (int t = 0; t < N5_IO_THREADS; t++)
        pthread_create(&io->th[t], NULL, n5_io_worker, &io->wargs[t]);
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

/* Append a high-priority urgent descriptor (always served before speculative lookahead!) */
static inline void n5_iopool_enqueue(n5_iopool_t *io, int global_exp, uint8_t whole, uint8_t is_s1,
                                     uint8_t *dst, atomic_int *done_ptr, atomic_int *cancel_ptr) {
    uint32_t t = atomic_load_explicit(&io->tail, memory_order_relaxed);
    while ((t - atomic_load_explicit(&io->head, memory_order_acquire)) >= (N5_IO_RING_CAP - 1u)) {
        n5_cpu_relax();
    }
    io->ring[t & N5_IO_RING_MASK] = (n5_io_desc_t){ global_exp, whole, is_s1, dst, done_ptr, cancel_ptr };
    atomic_fetch_add_explicit(&io->in_flight, 1, memory_order_relaxed);
    atomic_store_explicit(&io->tail, t + 1u, memory_order_seq_cst);
}

/* Append a low-priority speculative lookahead descriptor */
static inline void n5_iopool_enqueue_la(n5_iopool_t *io, int global_exp, uint8_t whole, uint8_t is_s1,
                                        uint8_t *dst, atomic_int *done_ptr, atomic_int *cancel_ptr) {
    uint32_t t = atomic_load_explicit(&io->la_tail, memory_order_relaxed);
    while ((t - atomic_load_explicit(&io->la_head, memory_order_acquire)) >= (N5_IO_RING_CAP - 1u)) {
        n5_cpu_relax();
    }
    io->la_ring[t & N5_IO_RING_MASK] = (n5_io_desc_t){ global_exp, whole, is_s1, dst, done_ptr, cancel_ptr };
    atomic_fetch_add_explicit(&io->in_flight, 1, memory_order_relaxed);
    atomic_store_explicit(&io->la_tail, t + 1u, memory_order_seq_cst);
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
    for (int t = 0; t < N5_IO_THREADS; t++) {
        n5_aligned_free(io->bounce[t]);
        io->bounce[t] = NULL;
    }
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
    size_t     chunk_used[28];
    int        n_chunks;
    n5_chunk_t stage_chunk;     /* Dalga 2A: single persistent 16 MiB ION staging chunk (0 g_maps leaks!) */
    const void *stage_last_w;   /* skip redundant memcpy when same linear matrix repeats */
    uint64_t   hmx_ok;
    uint64_t   hmx_fb;
} n5_npu_t;

static int n5_npu_dq_try_read(n5_npu_t *n, q4_npu_resp_t *resp) {
    if (!n->dq_read_nb) return 0;
    uint32_t rf = 0, nb = 0, ml = 0;
    struct q4_dq_buffer rxb[4];
    memset(resp, 0, sizeof(*resp));
    return (n->dq_read_nb(n->dq, &rf, 4, &nb, rxb, sizeof(*resp), &ml, (uint8_t *)resp) == 0) ? 1 : 0;
}

static int n5_npu_dq_read_fast(n5_npu_t *n, q4_npu_resp_t *resp) {
    uint32_t rf = 0, nb = 0, ml = 0;
    struct q4_dq_buffer rxb[4];
    memset(resp, 0, sizeof(*resp));
    if (n->dq_read_nb) {
        for (int spin = 0; spin < 1000; spin++) {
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
    {
        char eb[1024];
        if (skel_dir && skel_dir[0]) {
            snprintf(eb, sizeof(eb), "%s;/data/local/tmp;/data/local/tmp/v15;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp", skel_dir);
            setenv("ADSP_LIBRARY_PATH", eb, 1);
            setenv("DSP_LIBRARY_PATH", eb, 1);
        } else {
            const char *cur_env = getenv("ADSP_LIBRARY_PATH");
            if (cur_env && cur_env[0]) {
                snprintf(eb, sizeof(eb), "%s;/data/local/tmp;/data/local/tmp/v15;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp", cur_env);
            } else {
                struct stat st_tmp, st_v15;
                int ok_tmp = (stat("/data/local/tmp/libqwen4_skel.so", &st_tmp) == 0);
                int ok_v15 = (stat("/data/local/tmp/v15/libqwen4_skel.so", &st_v15) == 0);
                if (ok_v15 && (!ok_tmp || st_v15.st_mtime > st_tmp.st_mtime)) {
                    snprintf(eb, sizeof(eb), "/data/local/tmp/v15;/data/local/tmp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp");
                } else {
                    snprintf(eb, sizeof(eb), "/data/local/tmp;/data/local/tmp/v15;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp");
                }
            }
            setenv("ADSP_LIBRARY_PATH", eb, 1);
            setenv("DSP_LIBRARY_PATH", eb, 1);
        }
    }
#ifdef HEXA_JNI_LIB
    n->lib = dlopen("libcdsprpc.so", RTLD_NOW);
    if (!n->lib) n->lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
#else
    n->lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!n->lib) n->lib = dlopen("libcdsprpc.so", RTLD_NOW);
#endif
    int fail_step = 0;
    if (!n->lib) { fail_step = 1; goto fail; }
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
        { fail_step = 2; goto fail; }

    struct n5_umod umod = { N5_CDSP_DOMAIN, 1 };
    if (sess_ctrl(N5_DSPRPC_UNSIGNED, &umod, sizeof(umod)) != 0) { fail_step = 3; goto fail; }
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &n->handle) != 0) { fail_step = 4; goto fail; }
    rpcmem_init();
    n->ctrl_in  = (uint32_t *)n->rpcmem_alloc(25, 1, 64);
    n->ctrl_out = (uint32_t *)n->rpcmem_alloc(25, 1, 64);
    n->io_buf   = (uint8_t  *)n->rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    if (!n->ctrl_in || !n->ctrl_out || !n->io_buf) { fail_step = 5; goto fail; }
    n->io_fd = n->rpcmem_to_fd(n->io_buf);
    if (n->fastrpc_mmap(N5_CDSP_DOMAIN, n->io_fd, n->io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) { fail_step = 6; goto fail; }
    n->io_mapped = 1;
    uint64_t qid = 0;
    if (n->dq_create(N5_CDSP_DOMAIN, 0, 16384, 16384, NULL, NULL, NULL, &n->dq) != 0) { fail_step = 7; goto fail; }
    if (n->dq_export(n->dq, &qid) != 0) { fail_step = 8; goto fail; }

    /* Enable Direct FP16 HMX (0x484d5803u): preserves 4.6875 MiB VTCM for ALL 32x gdp_wo (2.53 MiB)
     * preloads AND unlocks Q4_OP_HMX_FP16_GEMM directly on Tile32 weights for B=16..64 prefill! */
    n->ctrl_in[0] = (uint32_t)(qid & 0xffffffffu);
    n->ctrl_in[1] = (uint32_t)(qid >> 32);
    n->ctrl_in[2] = (uint32_t)n->io_fd;
    n->ctrl_in[3] = Q4_NPU_IO_TOTAL;
    n->ctrl_in[4] = Q4_HMX_FP16;
    n5_rarg pa[2] = { {.buf={n->ctrl_in, 32}}, {.buf={n->ctrl_out, 32}} };
    int inv_rc = n->h_invoke(n->handle, N5_SCALARS(2, 1, 1), pa);
    if (inv_rc != 0 || n->ctrl_out[3] != 0 || n->ctrl_out[4] == 0) {
        fprintf(stderr, "[N5-NPU] init invoke fail: rc=%d out=[%u,%u,%u,%u,0x%x,0x%x]\n",
                inv_rc, n->ctrl_out[0], n->ctrl_out[1], n->ctrl_out[2], n->ctrl_out[3], n->ctrl_out[4], n->ctrl_out[5]);
        fail_step = 9; goto fail;
    }
    n->io_va = n->ctrl_out[4];
    n->hmx_enabled = (n->ctrl_out[5] == Q4_HMX_FP16) ? 1 : 0;
    n->enabled = 1;
    fprintf(stderr, "[N5-NPU] Hexagon v79 ready: threads=%u vtcm=%.1f MiB pwr=0x%x hmx=%d noblock=%d io_va=0x%08x\n",
            n->ctrl_out[0], n->ctrl_out[1] / (1024.0 * 1024.0), n->ctrl_out[2], n->hmx_enabled,
            n->dq_read_nb ? 1 : 0, n->io_va);
    return 0;
fail:
    fprintf(stderr, "[N5-NPU] init failed at step=%d (skel_dir=%s)\n", fail_step, skel_dir ? skel_dir : "(null)");
    n5_npu_shutdown(n);
    return -1;
}

/* Best-Fit Tile32 Staging across ALL open ION chunks (eliminates ~308 MiB chunk fragmentation!) */
static uint32_t n5_npu_stage_tile32_rows(n5_npu_t *n, const uint8_t *w_bytes, const uint16_t *s,
                                         const uint16_t *b, int M, int K, size_t pref_chunk_mb) {
    if (!n->enabled || (M & 31) != 0 || (K & 255) != 0 || K < 256 || K > 8192) return 0;
    size_t need = q4_tile32_mat_bytes((uint32_t)M, (uint32_t)K);
    size_t aligned = (need + 127u) & ~127u;
    int best_i = -1;
    size_t best_slack = (size_t)-1;
    for (int i = 0; i < n->n_chunks; i++) {
        if (n->chunks[i].size >= n->chunk_used[i] + aligned) {
            size_t slack = n->chunks[i].size - (n->chunk_used[i] + aligned);
            if (slack < best_slack) { best_slack = slack; best_i = i; }
        }
    }
    if (best_i < 0) {
        size_t pref = pref_chunk_mb * 1024u * 1024u;
        size_t chunk_sz = aligned > pref ? aligned : pref;
        n5_chunk_t c; memset(&c, 0, sizeof(c));
        if (n5_npu_map_chunk(n, chunk_sz, &c) != 0) {
            if (chunk_sz <= aligned || n5_npu_map_chunk(n, aligned, &c) != 0) return 0;
        }
        best_i = n->n_chunks - 1;
        n->chunk_used[best_i] = 0;
    }
    size_t uoff = n->chunk_used[best_i];
    uint8_t *dst = n->chunks[best_i].host + uoff;
    uint32_t va  = n->chunks[best_i].dsp_va + (uint32_t)uoff;
    q4_tile32_pack_matrix(w_bytes, s, b, (uint32_t)M, (uint32_t)K, dst);
    n->chunk_used[best_i] = uoff + aligned;
    return va;
}

static inline int n5_npu_set_power(n5_npu_t *n, int turbo) {
    if (!n || !n->enabled) return 0;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.pwr.op = Q4_OP_PWR_VOTE;
    cmd.pwr.mode = turbo ? 1u : 0u;
    return n5_npu_dq_call(n, &cmd, NULL, 0);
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

/* Single 50 ns non-blocking poll: returns 1 if finished & copied, 0 if still running, -1 on error */
static int n5_npu_tile32_poll(n5_npu_t *n, int M, uint32_t y_off, float *y) {
    q4_npu_resp_t resp;
    if (!n5_npu_dq_try_read(n, &resp)) return 0;
    if (resp.status != 0) return -1;
    if (y) memcpy(y, n->io_buf + y_off, (size_t)M * sizeof(float));
    return 1;
}

static int n5_npu_tile32_finish(n5_npu_t *n, int M, uint32_t y_off, float *y) {
    q4_npu_resp_t resp;
    if (n5_npu_dq_read_fast(n, &resp) != 0) return -1;
    if (resp.status != 0) return resp.status;
    if (y) memcpy(y, n->io_buf + y_off, (size_t)M * sizeof(float));
    return 0;
}

/* Async-start n_shards (3 or 4) of lm_head on NPU so CPU can compute Shard 3 concurrently! */
static int n5_npu_lm_head_start(n5_npu_t *n, const uint32_t lm_va[4], int n_shards, int B, const float *x) {
    size_t x_bytes = (size_t)B * N5_DIM * sizeof(float);
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, x, x_bytes);
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q4_TILE32_DMA;
    cmd.gemv.seq = ++n->seq;
    cmd.gemv.in_dim = N5_DIM;
    cmd.gemv.group_size = 64u;
    cmd.gemv.n_mats = (uint32_t)n_shards;
    cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.batch = (uint32_t)B;
    for (int s = 0; s < n_shards; s++) {
        cmd.gemv.mats[s].w_va = lm_va[s];
        cmd.gemv.mats[s].out_dim = 65536u;
        cmd.gemv.mats[s].y_off = Q4_NPU_IO_Y_OFF + (uint32_t)s * (uint32_t)B * 65536u * 4u;
    }
    struct q4_dq_buffer txb = { (uint32_t)n->io_fd, (uint32_t)x_bytes, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    return n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 1, &txb,
                       sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE);
}

static int n5_npu_lm_head_b1(n5_npu_t *n, const uint32_t lm_va[4], int n_shards, const float *x, float **out_zero_copy) {
    if (n5_npu_lm_head_start(n, lm_va, n_shards, 1, x) != 0) return -1;
    q4_npu_resp_t resp;
    if (n5_npu_dq_read_fast(n, &resp) != 0 || resp.status != 0) return -2;
    *out_zero_copy = (float *)(n->io_buf + Q4_NPU_IO_Y_OFF);
    return 0;
}

/* Batched Q4 Tile32 / Direct FP16 HMX GEMM for prefill (unlocked up to B = 128 via Q4_HMX_FP16_MAX_B!) */
static int n5_npu_q4_gemm(n5_npu_t *n, uint32_t w_va, int M, int K, int B, const float *X, float *Y) {
    if (!n->enabled || !w_va || B <= 0) return -1;
    /* Use Direct FP16 HMX for B >= 16 (reads exact Tile32 weights when s_va=b_va=0, chunked safely up to B=128!) */
    if (n->hmx_enabled && B >= 16 && (K & 255) == 0 && K <= 8192 && (M & 31) == 0) {
        size_t per_tok = 2u * (size_t)(K + M);
        int max_b = (int)((Q4_NPU_IO_TOTAL - 256u) / (per_tok > 0 ? per_tok : 1u));
        if (max_b > Q4_HMX_FP16_MAX_B) max_b = Q4_HMX_FP16_MAX_B;
        if (max_b >= 32) max_b &= ~31;
        if (max_b >= 16) {
            int all_ok = 1;
            for (int b0 = 0; b0 < B; b0 += max_b) {
                int nb = (B - b0 < max_b) ? (B - b0) : max_b;
                uint32_t x_bytes = (uint32_t)((size_t)nb * (size_t)K * 2u);
                uint32_t y_off   = (x_bytes + 127u) & ~127u;
                uint32_t y_bytes = (uint32_t)((size_t)nb * (size_t)M * 2u);
                if (y_off + y_bytes > Q4_NPU_IO_TOTAL) { all_ok = 0; break; }
                uint16_t *xh = (uint16_t *)(n->io_buf);
                n5_f32_to_fp16_buf(X + (size_t)b0 * K, xh, (size_t)nb * (size_t)K);
                q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
                cmd.gemv.op = Q4_OP_HMX_FP16_GEMM;
                cmd.gemv.seq = ++n->seq;
                cmd.gemv.in_dim = (uint32_t)K;
                cmd.gemv.group_size = Q4_HMX_GS_PACK(64, 4, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16 | Q4_HMX_F_USE_DMA);
                cmd.gemv.n_mats = 1u;
                cmd.gemv.x_off = 0u;
                cmd.gemv.batch = (uint32_t)nb;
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
                        n5_fp16_to_f32_buf((const uint16_t *)(n->io_buf + y_off), Y + (size_t)b0 * M, (size_t)nb * (size_t)M);
                        n->hmx_ok++;
                        continue;
                    }
                }
                n->hmx_fb++;
                all_ok = 0;
                break;
            }
            if (all_ok) return 0;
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

/* Dalga 2A: Zero-SDK Direct FP16 HMX Linear Q4_g64 GEMM via ONE persistent 16 MiB ION staging chunk!
 * Powers: (1) ALL 123 Pixtral Vision matrices (4.26s -> ~0.40s!), (2) B>=16 prefill sh_w2 / ffn_w2a,b!
 * Zero g_maps leaks: stage_chunk is mapped ONCE and reused forever! */
static int n5_npu_q4_linear_hmx(void *ctx, const n5_q4_t *mat, int B, const float *X, float *Y) {
    n5_npu_t *n = (n5_npu_t *)ctx;
    if (!n || !n->enabled || !n->hmx_enabled || !mat || !mat->w || !mat->s || !mat->b) return -1;
    int M = mat->M, K = mat->K;
    if (B < 16 || K < 256 || K > 8192 || (K & 255) != 0 || (M & 31) != 0) return -1;

    size_t w_sz  = (size_t)M * (size_t)(K >> 1);
    size_t s_sz  = (size_t)M * (size_t)(K >> 6) * 2u;
    size_t s_off = (w_sz + 127u) & ~127u;
    size_t b_off = (s_off + s_sz + 127u) & ~127u;
    size_t tot   = (b_off + s_sz + 127u) & ~127u;
    const size_t STAGE_CAP = 16u * 1024u * 1024u;
    if (tot > STAGE_CAP) return -1;

    if (!n->stage_chunk.host) {
        if (n5_npu_map_chunk(n, STAGE_CAP, &n->stage_chunk) != 0) return -2;
        /* Reserve full chunk so later n5_npu_stage_tile32_rows (e.g. live MTP toggle) never overwrites stage_chunk! */
        if (n->n_chunks > 0) n->chunk_used[n->n_chunks - 1] = n->stage_chunk.size;
        n->stage_last_w = NULL;
    }
    int need_w_flush = (n->stage_last_w != (const void *)mat->w);
    if (need_w_flush) {
        memcpy(n->stage_chunk.host,         mat->w, w_sz);
        memcpy(n->stage_chunk.host + s_off, mat->s, s_sz);
        memcpy(n->stage_chunk.host + b_off, mat->b, s_sz);
        n->stage_last_w = NULL; /* commit only after chunk-0 DSP flush succeeds! */
    }

    size_t per_tok = 2u * (size_t)(K + M);
    int max_b = (int)((Q4_NPU_IO_TOTAL - 256u) / (per_tok > 0 ? per_tok : 1u));
    if (max_b > Q4_HMX_FP16_MAX_B) max_b = Q4_HMX_FP16_MAX_B;
    if (max_b >= 32) max_b &= ~31;
    if (max_b < 16) return -3;

    uint32_t w_va = n->stage_chunk.dsp_va;
    uint32_t s_va = n->stage_chunk.dsp_va + (uint32_t)s_off;
    uint32_t b_va = n->stage_chunk.dsp_va + (uint32_t)b_off;

    for (int b0 = 0; b0 < B; b0 += max_b) {
        int nb = (B - b0 < max_b) ? (B - b0) : max_b;
        uint32_t x_bytes = (uint32_t)((size_t)nb * (size_t)K * 2u);
        uint32_t y_off   = (x_bytes + 127u) & ~127u;
        uint32_t y_bytes = (uint32_t)((size_t)nb * (size_t)M * 2u);
        if (y_off + y_bytes > Q4_NPU_IO_TOTAL) return -4;
        n5_f32_to_fp16_buf(X + (size_t)b0 * K, (uint16_t *)n->io_buf, (size_t)nb * (size_t)K);

        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.gemv.op = Q4_OP_HMX_FP16_GEMM;
        cmd.gemv.seq = ++n->seq;
        cmd.gemv.in_dim = (uint32_t)K;
        cmd.gemv.group_size = Q4_HMX_GS_PACK(64, 4, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16 | Q4_HMX_F_USE_DMA);
        cmd.gemv.n_mats = 1u;
        cmd.gemv.x_off = 0u;
        cmd.gemv.batch = (uint32_t)nb;
        cmd.gemv.mats[0].w_va = w_va;
        cmd.gemv.mats[0].s_va = s_va;
        cmd.gemv.mats[0].b_va = b_va;
        cmd.gemv.mats[0].out_dim = (uint32_t)M;
        cmd.gemv.mats[0].y_off = y_off;

        struct q4_dq_buffer txb[2];
        memset(txb, 0, sizeof(txb));
        txb[0].fd    = (uint32_t)n->io_fd;
        txb[0].size  = (x_bytes + 127u) & ~127u;
        txb[0].offset = 0u;
        txb[0].flags = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
        uint32_t n_txb = 1u;
        int did_w_flush = 0;
        if (need_w_flush) {
            txb[1].fd    = (uint32_t)n->stage_chunk.fd;
            txb[1].size  = (uint32_t)tot;
            txb[1].offset = 0u;
            txb[1].flags = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            n_txb = 2u;
            did_w_flush = 1;
        }
        if (n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, n_txb, txb,
                        sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE) != 0) {
            n->stage_last_w = NULL;
            n->hmx_fb++;
            return -5;
        }
        q4_npu_resp_t resp;
        if (n5_npu_dq_read_fast(n, &resp) != 0 || resp.status != 0) {
            n->stage_last_w = NULL;
            n->hmx_fb++;
            return -6;
        }
        if (did_w_flush) {
            need_w_flush = 0;
            n->stage_last_w = (const void *)mat->w;
        }
        n5_fp16_to_f32_buf((const uint16_t *)(n->io_buf + y_off), Y + (size_t)b0 * M, (size_t)nb * (size_t)M);
        n->hmx_ok++;
    }
    return 0;
}
#endif

/* ---------------- Zero-Copy O(1) Pointer-Swap W-TinyLFU Cache + .m5hot ---------------- */
#define N5_MAX_CACHE_SLOTS 4096

typedef struct {
    int       n_slots;
    int       n_t1;                                /* Dalga 3B: Tier-1 ION slots [0..n_t1-1] accessible by Hexagon v79 + CPU! */
    int       t1_used;
    int       t2_used;
    int       used_slots;
    uint32_t  exp_stride;
    int       slot_exp[N5_MAX_CACHE_SLOTS];
    uint8_t  *slot_ptrs[N5_MAX_CACHE_SLOTS];
    uint32_t  slot_va[N5_MAX_CACHE_SLOTS];         /* 32-bit DSP VA for [0..n_t1-1], 0 for Tier-2 Host-RAM */
    int       slot_fd[N5_MAX_CACHE_SLOTS];         /* ION dmabuf fd for [0..n_t1-1] */
    uint32_t  slot_fd_off[N5_MAX_CACHE_SLOTS];     /* byte offset inside ION chunk */
    uint8_t   slot_dirty[N5_MAX_CACHE_SLOTS];      /* 1 = CPU wrote to Tier-1 ION slot; flush to DDR before DSP! */
    uint8_t   pinned[N5_MAX_CACHE_SLOTS];
    uint8_t   temp_spec[N5_MAX_CACHE_SLOTS];       /* 1 = temp draft-prefetched slot (victim-first after verify!) */
    int       temp_spec_last;                      /* O(1) hint to most recent unpinned temp_spec T2 slot (-1=none) */
    int16_t   exp_to_slot[N5_TOTAL_EXPERTS];
    uint8_t   freq[N5_TOTAL_EXPERTS];
    uint32_t  last_use[N5_MAX_CACHE_SLOTS];
    uint8_t  *backing_pool; /* contiguous pool split into n_slots pointers for clean free */
    const uint8_t *t1_chunk_hosts[8];
    int       t1_chunk_fds[8];
    size_t    t1_chunk_szs[8];
    int       t1_n_chunks;
    n5_ion_range_t ion_ranges[N5_IO_MAX_ION_RANGES];
    int       n_ion_ranges;
    void     *npu_ref;      /* optional n5_npu_t* for bulk Tier-1 flush after prewarm */
    uint32_t  tick;
    uint64_t  hits;
    uint64_t  misses;
} n5_ecache_t;

static int n5_ecache_init_ex(n5_ecache_t *ec, int cache_mb, uint32_t exp_stride, void *npu_ptr, int enable_t1_ion) {
    memset(ec, 0, sizeof(*ec));
    ec->exp_stride = exp_stride;
    ec->npu_ref    = npu_ptr;
    ec->temp_spec_last = -1;
    int slots = (int)(((uint64_t)cache_mb * 1024ULL * 1024ULL) / (uint64_t)exp_stride);
    if (slots > N5_MAX_CACHE_SLOTS) slots = N5_MAX_CACHE_SLOTS;
    if (slots < 16) slots = 16;
    ec->n_slots = slots;
    for (int i = 0; i < N5_TOTAL_EXPERTS; i++) ec->exp_to_slot[i] = -1;
    for (int i = 0; i < slots; i++) ec->slot_exp[i] = -1;

    int t1_built = 0;
#ifdef N5_HAS_NPU
    n5_npu_t *npu = (n5_npu_t *)npu_ptr;
    if (enable_t1_ion && npu && npu->enabled && slots >= 128) {
        /* Place ~50% of cache (up to 675 slots = 5 x 256 MiB ION chunks) in Tier-1 ION -> 0 extra RAM! */
        int t1_cap = 675;
        const char *env_t1 = getenv("N5_T1_MAX");
        if (env_t1 && env_t1[0]) {
            int v = atoi(env_t1);
            if (v >= 0 && v <= 945) t1_cap = v;
        }
        int t1_target = (slots * 50) / 100;
        if (t1_target > t1_cap) t1_target = t1_cap;
        int per_chunk = (int)((256ULL * 1024ULL * 1024ULL) / (uint64_t)exp_stride);
        if (per_chunk < 16) per_chunk = 16;
        while (t1_built < t1_target && ec->t1_n_chunks < 8 && npu->n_chunks < 26) {
            int want = t1_target - t1_built;
            if (want > per_chunk) want = per_chunk;
            size_t cbytes = (size_t)want * (size_t)exp_stride;
            n5_chunk_t c; memset(&c, 0, sizeof(c));
            if (n5_npu_map_chunk(npu, cbytes, &c) != 0) break;
            /* Mark entire chunk used so Tile32 staging never overwrites Tier-1 expert slots! */
            if (npu->n_chunks > 0) npu->chunk_used[npu->n_chunks - 1] = c.size;
            ec->t1_chunk_hosts[ec->t1_n_chunks] = c.host;
            ec->t1_chunk_fds[ec->t1_n_chunks]   = c.fd;
            ec->t1_chunk_szs[ec->t1_n_chunks]   = c.size;
            if (ec->n_ion_ranges < N5_IO_MAX_ION_RANGES) {
                ec->ion_ranges[ec->n_ion_ranges++] = (n5_ion_range_t){ c.host, c.size };
            }
            ec->t1_n_chunks++;
            for (int k = 0; k < want; k++) {
                uint32_t off = (uint32_t)((size_t)k * (size_t)exp_stride);
                ec->slot_ptrs[t1_built]   = c.host + off;
                ec->slot_va[t1_built]     = c.dsp_va + off;
                ec->slot_fd[t1_built]     = c.fd;
                ec->slot_fd_off[t1_built] = off;
                ec->slot_dirty[t1_built]  = 0;
                t1_built++;
            }
        }
    }
#else
    (void)enable_t1_ion;
#endif
    ec->n_t1 = t1_built;

    /* Allocate Tier-2 Host-RAM slots individually 4096B-aligned for 0-copy O(1) O_DIRECT pointer swaps! */
    for (int i = t1_built; i < slots; i++) {
        ec->slot_ptrs[i] = (uint8_t *)n5_aligned_alloc(4096, exp_stride);
        if (!ec->slot_ptrs[i]) {
            ec->n_slots = i;
            break;
        }
    }
    return (ec->n_slots >= 16) ? 0 : -1;
}

static inline int n5_ecache_init(n5_ecache_t *ec, int cache_mb, uint32_t exp_stride) {
    return n5_ecache_init_ex(ec, cache_mb, exp_stride, NULL, 0);
}

static void n5_ecache_free(n5_ecache_t *ec) {
    /* Only free Tier-2 Host-RAM slots; Tier-1 ION chunks belong to m->npu.chunks[]! */
    for (int i = ec->n_t1; i < ec->n_slots; i++) {
        n5_aligned_free(ec->slot_ptrs[i]);
        ec->slot_ptrs[i] = NULL;
    }
    for (int i = 0; i < ec->n_t1; i++) ec->slot_ptrs[i] = NULL;
    ec->n_slots = 0;
    ec->n_t1    = 0;
    ec->t1_used = 0;
    ec->t2_used = 0;
    ec->used_slots = 0;
}

static inline void n5_ecache_touch(n5_ecache_t *ec, int gexp) {
    if (ec->freq[gexp] < 255) ec->freq[gexp]++;
    if ((++ec->tick & 0x7FFFu) == 0u) { /* fast ~117-token half-life adapts quickly on topic switches */
        for (int i = 0; i < N5_TOTAL_EXPERTS; i++) ec->freq[i] >>= 1;
    }
}

static inline void n5_ecache_add_ion_range(n5_ecache_t *ec, const uint8_t *base, size_t size) {
    if (ec && base && size > 0 && ec->n_ion_ranges < N5_IO_MAX_ION_RANGES) {
        ec->ion_ranges[ec->n_ion_ranges++] = (n5_ion_range_t){ base, size };
    }
}

static inline int n5_ecache_is_ion_ptr(const n5_ecache_t *ec, const uint8_t *p) {
    if (!ec || !p) return 0;
    for (int i = 0; i < ec->n_ion_ranges; i++) {
        const uint8_t *rb = ec->ion_ranges[i].base;
        if (p >= rb && (size_t)(p - rb) < ec->ion_ranges[i].size) return 1;
    }
    return 0;
}

/* Dalga 4: Zero-copy O(1) pointer-swap admission & promotion for BOTH Tier-1 ION (when src is ION-backed!)
 * AND Tier-2 Host-RAM (when src is Host-RAM), strictly preserving ION vs posix_memalign ownership worlds! */
static void n5_ecache_maybe_admit_swap_ion(n5_ecache_t *ec, int gexp,
                                           uint8_t **src_ptr_io, uint32_t *src_va_io,
                                           int *src_fd_io, uint32_t *src_off_io,
                                           uint8_t *src_dirty_io) {
    if (ec->exp_to_slot[gexp] >= 0) return;
    int src_is_ion = (src_va_io && *src_va_io != 0u && src_fd_io && src_off_io && src_dirty_io);
    int src_in_ion_range = src_is_ion || n5_ecache_is_ion_ptr(ec, *src_ptr_io);

    #define N5_EC_SWAP_T1_ION(S_) do { \
        uint8_t *_tp = ec->slot_ptrs[(S_)];   ec->slot_ptrs[(S_)]   = *src_ptr_io;   *src_ptr_io   = _tp; \
        uint32_t _tv = ec->slot_va[(S_)];     ec->slot_va[(S_)]     = *src_va_io;    *src_va_io    = _tv; \
        int      _tf = ec->slot_fd[(S_)];     ec->slot_fd[(S_)]     = *src_fd_io;    *src_fd_io    = _tf; \
        uint32_t _to = ec->slot_fd_off[(S_)]; ec->slot_fd_off[(S_)] = *src_off_io;   *src_off_io   = _to; \
        uint8_t  _td = ec->slot_dirty[(S_)];  ec->slot_dirty[(S_)]  = *src_dirty_io; *src_dirty_io = _td; \
    } while (0)

    if (ec->t1_used < ec->n_t1 || ec->t2_used < (ec->n_slots - ec->n_t1)) {
        int victim;
        int t2_cap = ec->n_slots - ec->n_t1;
        /* Keep ~50/50 balance across layers while filling cold cache from scratch */
        int pick_t1 = (ec->t1_used < ec->n_t1) &&
                      (ec->t2_used >= t2_cap || ((ec->used_slots & 1) == 0));
        if (pick_t1) {
            victim = ec->t1_used++;
            if (src_is_ion) {
                /* O(1) ION <-> ION swap: ZERO 1.98 MiB memcpy on decode/prefill critical path! */
                N5_EC_SWAP_T1_ION(victim);
            } else {
                memcpy(ec->slot_ptrs[victim], *src_ptr_io, ec->exp_stride);
                ec->slot_dirty[victim] = 1;
            }
        } else {
            victim = ec->n_t1 + ec->t2_used++;
            if (src_in_ion_range) {
                /* Preserve ownership worlds: Tier-2 stays posix_memalign, src stays ION! */
                memcpy(ec->slot_ptrs[victim], *src_ptr_io, ec->exp_stride);
            } else {
                uint8_t *old_buf = ec->slot_ptrs[victim];
                ec->slot_ptrs[victim] = *src_ptr_io;
                *src_ptr_io = old_buf;
            }
        }
        ec->used_slots++;
        ec->slot_exp[victim] = gexp;
        ec->exp_to_slot[gexp] = (int16_t)victim;
        ec->last_use[victim] = ec->tick;
        ec->temp_spec[victim] = 0;
        #undef N5_EC_SWAP_T1_ION
        return;
    }
    if (ec->freq[gexp] < 2) return; /* 2-hit admission filter */

    #define N5_EC_SWAP_T1_ION(S_) do { \
        uint8_t *_tp = ec->slot_ptrs[(S_)];   ec->slot_ptrs[(S_)]   = *src_ptr_io;   *src_ptr_io   = _tp; \
        uint32_t _tv = ec->slot_va[(S_)];     ec->slot_va[(S_)]     = *src_va_io;    *src_va_io    = _tv; \
        int      _tf = ec->slot_fd[(S_)];     ec->slot_fd[(S_)]     = *src_fd_io;    *src_fd_io    = _tf; \
        uint32_t _to = ec->slot_fd_off[(S_)]; ec->slot_fd_off[(S_)] = *src_off_io;   *src_off_io   = _to; \
        uint8_t  _td = ec->slot_dirty[(S_)];  ec->slot_dirty[(S_)]  = *src_dirty_io; *src_dirty_io = _td; \
    } while (0)

    int t2_n = ec->n_slots - ec->n_t1;
    if (t2_n > 0) {
        int victim = -1;
        uint32_t oldest = 0xFFFFFFFFu;
        if (ec->temp_spec_last >= ec->n_t1 && ec->temp_spec_last < ec->n_slots &&
            !ec->pinned[ec->temp_spec_last] && ec->temp_spec[ec->temp_spec_last]) {
            victim = ec->temp_spec_last;
            ec->temp_spec_last = -1;
        } else {
            int base = (int)(ec->tick % (uint32_t)t2_n);
            for (int k = 0; k < 12; k++) {
                int s = ec->n_t1 + ((base + k * 97) % t2_n);
                if (ec->pinned[s]) continue;
                if (ec->temp_spec[s]) { victim = s; break; } /* reclaim temp spec-prefetch slot first! */
                if (ec->last_use[s] < oldest) { oldest = ec->last_use[s]; victim = s; }
            }
        }
        /* Tier-1 promotion: if gexp is very hot (>= 6) and beats a cold Tier-1 slot by +3,
         * O(1) ION-swap straight into Tier-1! Demote t1_e -> Tier-2 ONLY if t1_e beats Tier-2 victim! */
        if (ec->n_t1 > 0 && ec->freq[gexp] >= 6) {
            int t1v = -1;
            uint32_t t1_old = 0xFFFFFFFFu;
            int t1b = (int)(ec->tick % (uint32_t)ec->n_t1);
            for (int k = 0; k < 4; k++) {
                int s = (t1b + k * 37) % ec->n_t1;
                if (ec->pinned[s]) continue;
                if (ec->last_use[s] < t1_old) { t1_old = ec->last_use[s]; t1v = s; }
            }
            if (t1v >= 0) {
                int t1_e = ec->slot_exp[t1v];
                if (t1_e < 0 || ec->freq[gexp] >= (int)ec->freq[t1_e] + 3) {
                    if (t1_e >= 0) {
                        int t2_old = (victim >= 0) ? ec->slot_exp[victim] : -2;
                        if (victim >= 0 && (t2_old < 0 || ec->freq[t1_e] > ec->freq[t2_old])) {
                            if (t2_old >= 0) ec->exp_to_slot[t2_old] = -1;
                            memcpy(ec->slot_ptrs[victim], ec->slot_ptrs[t1v], ec->exp_stride);
                            ec->slot_exp[victim] = t1_e;
                            ec->exp_to_slot[t1_e] = (int16_t)victim;
                            ec->last_use[victim] = ec->last_use[t1v];
                        } else {
                            ec->exp_to_slot[t1_e] = -1; /* 0-memcpy pure T1 replacement! */
                        }
                    }
                    if (src_is_ion) {
                        N5_EC_SWAP_T1_ION(t1v);
                    } else {
                        memcpy(ec->slot_ptrs[t1v], *src_ptr_io, ec->exp_stride);
                        ec->slot_dirty[t1v] = 1;
                    }
                    ec->slot_exp[t1v] = gexp;
                    ec->exp_to_slot[gexp] = (int16_t)t1v;
                    ec->last_use[t1v] = ec->tick;
                    #undef N5_EC_SWAP_T1_ION
                    return;
                }
            }
        }
        if (victim < 0) return;
        int old_e = ec->slot_exp[victim];
        if (old_e >= 0 && !ec->temp_spec[victim] && ec->freq[gexp] < ec->freq[old_e]) return;
        if (old_e >= 0) ec->exp_to_slot[old_e] = -1;
        if (src_in_ion_range) {
            memcpy(ec->slot_ptrs[victim], *src_ptr_io, ec->exp_stride);
        } else {
            uint8_t *old_buf = ec->slot_ptrs[victim];
            ec->slot_ptrs[victim] = *src_ptr_io;
            *src_ptr_io = old_buf;
        }
        ec->slot_exp[victim] = gexp;
        ec->exp_to_slot[gexp] = (int16_t)victim;
        ec->last_use[victim] = ec->tick;
        ec->temp_spec[victim] = 0;
    } else if (ec->n_t1 > 0) {
        int victim = -1;
        uint32_t oldest = 0xFFFFFFFFu;
        int base = (int)(ec->tick % (uint32_t)ec->n_t1);
        for (int k = 0; k < 12; k++) {
            int s = (base + k * 97) % ec->n_t1;
            if (ec->pinned[s]) continue;
            if (ec->last_use[s] < oldest) { oldest = ec->last_use[s]; victim = s; }
        }
        if (victim < 0) return;
        int old_e = ec->slot_exp[victim];
        if (old_e >= 0 && ec->freq[gexp] < ec->freq[old_e]) return;
        if (old_e >= 0) ec->exp_to_slot[old_e] = -1;
        if (src_is_ion) {
            uint8_t *tp = ec->slot_ptrs[victim]; ec->slot_ptrs[victim] = *src_ptr_io; *src_ptr_io = tp;
            uint32_t tv = ec->slot_va[victim]; ec->slot_va[victim] = *src_va_io; *src_va_io = tv;
            int tf = ec->slot_fd[victim]; ec->slot_fd[victim] = *src_fd_io; *src_fd_io = tf;
            uint32_t to = ec->slot_fd_off[victim]; ec->slot_fd_off[victim] = *src_off_io; *src_off_io = to;
            uint8_t td = ec->slot_dirty[victim]; ec->slot_dirty[victim] = *src_dirty_io; *src_dirty_io = td;
        } else {
            memcpy(ec->slot_ptrs[victim], *src_ptr_io, ec->exp_stride);
            ec->slot_dirty[victim] = 1;
        }
        ec->slot_exp[victim] = gexp;
        ec->exp_to_slot[gexp] = (int16_t)victim;
        ec->last_use[victim] = ec->tick;
    }
}

static inline void n5_ecache_maybe_admit_swap(n5_ecache_t *ec, int gexp, uint8_t **src_ptr_io) {
    n5_ecache_maybe_admit_swap_ion(ec, gexp, src_ptr_io, NULL, NULL, NULL, NULL);
}

/* Temporary zero-pollution admission for draft-time UFS union prefetch:
 * Accepts freq==1 experts into the coldest unpinned Tier-2 slot marked temp_spec=1 so they survive
 * until n5_verify_batch consumes them and then become victim-first (0 long-term W-TinyLFU pollution!). */
static int n5_ecache_admit_spec_temp_ion(n5_ecache_t *ec, int gexp,
                                         uint8_t **src_ptr_io, uint32_t *src_va_io,
                                         int *src_fd_io, uint32_t *src_off_io,
                                         uint8_t *src_dirty_io) {
    if (!ec || gexp < 0 || gexp >= N5_TOTAL_EXPERTS || !src_ptr_io || !*src_ptr_io) return -1;
    int cur = ec->exp_to_slot[gexp];
    if (cur >= 0) return cur;
    int t2_cap = ec->n_slots - ec->n_t1;
    if (ec->t1_used < ec->n_t1 || ec->t2_used < t2_cap || ec->freq[gexp] >= 2) {
        n5_ecache_maybe_admit_swap_ion(ec, gexp, src_ptr_io, src_va_io, src_fd_io, src_off_io, src_dirty_io);
        cur = ec->exp_to_slot[gexp];
        if (cur >= 0) return cur;
    }
    if (t2_cap <= 0) return -1;
    int victim = -1;
    int best_is_temp = 0;
    int best_freq = 1000000;
    uint32_t best_lru = 0xFFFFFFFFu;
    int base = (int)(ec->tick % (uint32_t)t2_cap);
    for (int k = 0; k < 16; k++) {
        int s = ec->n_t1 + ((base + k * 89) % t2_cap);
        if (ec->pinned[s]) continue;
        int e = ec->slot_exp[s];
        int f = (e >= 0) ? (int)ec->freq[e] : 0;
        int is_t = ec->temp_spec[s] ? 1 : 0;
        if (!is_t && f >= 6) continue; /* never evict genuinely hot experts for a freq<2 prefetch */
        if (victim < 0 || (is_t > best_is_temp) ||
            (is_t == best_is_temp && (f < best_freq || (f == best_freq && ec->last_use[s] < best_lru)))) {
            victim = s;
            best_is_temp = is_t;
            best_freq = f;
            best_lru = ec->last_use[s];
        }
    }
    if (victim < 0) return -1;
    int old_e = ec->slot_exp[victim];
    if (old_e >= 0) ec->exp_to_slot[old_e] = -1;
    int src_is_ion = (src_va_io && *src_va_io != 0u && src_fd_io && src_off_io && src_dirty_io);
    int src_in_ion_range = src_is_ion || n5_ecache_is_ion_ptr(ec, *src_ptr_io);
    if (src_in_ion_range) {
        memcpy(ec->slot_ptrs[victim], *src_ptr_io, ec->exp_stride);
    } else {
        uint8_t *old_buf = ec->slot_ptrs[victim];
        ec->slot_ptrs[victim] = *src_ptr_io;
        *src_ptr_io = old_buf;
    }
    ec->slot_exp[victim] = gexp;
    ec->exp_to_slot[gexp] = (int16_t)victim;
    ec->last_use[victim] = ec->tick;
    ec->temp_spec[victim] = (ec->freq[gexp] < 2) ? 1 : 0;
    if (ec->temp_spec[victim]) ec->temp_spec_last = victim;
    return victim;
}

/* Dynamically shrink Tier-2 Host-RAM expert slots under Android onTrimMemory / /v1/trim pressure.
 * Caller MUST guarantee exclusive engine access (!busy). Tier-1 ION slots [0..n_t1-1] are untouched. */
static int n5_ecache_shrink_t2_raw(n5_ecache_t *ec, int drop_slots) {
    if (!ec || drop_slots <= 0) return 0;
    int min_slots = (ec->n_t1 >= 16) ? ec->n_t1 : 16;
    if (ec->n_slots <= min_slots) return 0;
    int freed = 0;

    /* 1. Release already-empty Tier-2 tail slots first (zero eviction cost!) */
    while (freed < drop_slots && ec->n_slots > min_slots && ec->n_slots > ec->n_t1 + ec->t2_used) {
        int last = ec->n_slots - 1;
        if (ec->slot_exp[last] >= 0) break;
        n5_aligned_free(ec->slot_ptrs[last]);
        ec->slot_ptrs[last] = NULL;
        ec->slot_exp[last]  = -1;
        ec->last_use[last]  = 0;
        ec->pinned[last]    = 0;
        ec->n_slots--;
        freed++;
    }

    /* 2. Evict coldest unpinned Tier-2 slots (lowest freq, oldest LRU) and compact dense tail */
    while (freed < drop_slots && ec->n_slots > min_slots) {
        int best = -1;
        int best_freq = 1000000;
        uint32_t best_lru = 0xFFFFFFFFu;
        for (int s = ec->n_t1; s < ec->n_slots; s++) {
            if (ec->pinned[s]) continue;
            int e = ec->slot_exp[s];
            int f = (e >= 0) ? (int)ec->freq[e] : -1;
            uint32_t lu = ec->last_use[s];
            if (best < 0 || f < best_freq || (f == best_freq && lu < best_lru)) {
                best = s; best_freq = f; best_lru = lu;
            }
        }
        if (best < 0) break;
        int ev_exp = ec->slot_exp[best];
        if (ev_exp >= 0 && ev_exp < N5_TOTAL_EXPERTS) ec->exp_to_slot[ev_exp] = -1;
        n5_aligned_free(ec->slot_ptrs[best]);

        int last = ec->n_slots - 1;
        if (best != last) {
            ec->slot_ptrs[best] = ec->slot_ptrs[last];
            ec->slot_exp[best]  = ec->slot_exp[last];
            ec->last_use[best]  = ec->last_use[last];
            ec->pinned[best]    = ec->pinned[last];
            ec->temp_spec[best] = ec->temp_spec[last];
            int mv_exp = ec->slot_exp[best];
            if (mv_exp >= 0 && mv_exp < N5_TOTAL_EXPERTS) ec->exp_to_slot[mv_exp] = (int16_t)best;
        }
        ec->slot_ptrs[last] = NULL;
        ec->slot_exp[last]  = -1;
        ec->last_use[last]  = 0;
        ec->pinned[last]    = 0;
        ec->temp_spec[last] = 0;
        ec->n_slots--;
        freed++;
    }

    /* 3. Keep occupied Tier-2 slots packed into [n_t1 .. n_t1 + t2_used - 1] */
    int w = ec->n_t1;
    for (int s = ec->n_t1; s < ec->n_slots; s++) {
        if (ec->slot_exp[s] >= 0) {
            if (s != w) {
                uint8_t *tmp_p = ec->slot_ptrs[w];
                ec->slot_ptrs[w] = ec->slot_ptrs[s];
                ec->slot_ptrs[s] = tmp_p;
                ec->slot_exp[w]  = ec->slot_exp[s];
                ec->last_use[w]  = ec->last_use[s];
                ec->pinned[w]    = ec->pinned[s];
                ec->temp_spec[w] = ec->temp_spec[s];
                ec->slot_exp[s]  = -1;
                ec->last_use[s]  = 0;
                ec->pinned[s]    = 0;
                ec->temp_spec[s] = 0;
                if (ec->slot_exp[w] >= 0 && ec->slot_exp[w] < N5_TOTAL_EXPERTS)
                    ec->exp_to_slot[ec->slot_exp[w]] = (int16_t)w;
            }
            w++;
        }
    }
    ec->t2_used = w - ec->n_t1;
    ec->used_slots = ec->t1_used + ec->t2_used;
    if (freed > 0) {
        fprintf(stderr, "[N5-TRIM] Shrunk Tier-2 cache by %d slots (%.1f MiB freed; T1=%d, T2=%d)\n",
                freed, (freed * (double)ec->exp_stride) / (1024.0 * 1024.0),
                ec->n_t1, ec->n_slots - ec->n_t1);
    }
    return freed;
}

static int n5_ec_save_hot(const n5_ecache_t *ec, const char *path) {
    int32_t ids[N5_MAX_CACHE_SLOTS];
    int cnt = 0;
    for (int i = 0; i < ec->n_slots && cnt < N5_MAX_CACHE_SLOTS; i++) {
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

    /* Dalga 4: When iopool has ION range bounce active, I/O workers handle O_DIRECT -> bounce[tid] -> T1 ION
     * directly on I/O cores with ZERO 31.7 MiB temporary allocation and ZERO main-thread memcpy! */
    int io_has_bounce = (io->n_ion_ranges > 0);
    uint8_t *t1_bounce[16];
    int n_bounce = 0;
    if (ec->n_t1 > 0 && !io_has_bounce) {
        for (int i = 0; i < 16; i++) {
            t1_bounce[i] = (uint8_t *)n5_aligned_alloc(4096, ec->exp_stride);
            if (!t1_bounce[i]) break;
            n_bounce++;
        }
    }

    double t0 = n5_now_s();
    int loaded = 0;
    int t1_loaded = 0;
    atomic_int done_flags[64];
    int idx_pos = 0;
    int t1_acc = 0;
    int t2_cap = ec->n_slots - ec->n_t1;
    int can_t1 = (ec->n_t1 > 0 && (io_has_bounce || n_bounce > 0));
    /* Uniform Bresenham stride across all 28 MoE layers while reading ascending LBA at >3 GB/s! */
    while (idx_pos < got && ((can_t1 && ec->t1_used < ec->n_t1) || ec->t2_used < t2_cap)) {
        int b_slots[16];
        int b_cnt = 0;
        int jc = 0;
        while (idx_pos < got && ((can_t1 && ec->t1_used < ec->n_t1) || ec->t2_used < t2_cap) && jc < 64) {
            int gexp = ids[idx_pos];
            if (gexp < 0 || gexp >= N5_TOTAL_EXPERTS || ec->exp_to_slot[gexp] >= 0) {
                idx_pos++;
                continue;
            }
            int want_t1 = 0;
            if (can_t1 && ec->t1_used < ec->n_t1) {
                if (ec->t2_used >= t2_cap) {
                    want_t1 = 1;
                } else {
                    int next_acc = t1_acc + ec->n_t1;
                    if (next_acc >= got) want_t1 = 1;
                }
            }
            if (!want_t1 && ec->t2_used >= t2_cap) break;
            if (want_t1 && !io_has_bounce && b_cnt >= n_bounce) break;
            idx_pos++;
            if (ec->t2_used < t2_cap && can_t1 && ec->t1_used < ec->n_t1) {
                t1_acc += ec->n_t1;
                if (t1_acc >= got) t1_acc -= got;
            }
            int slot;
            uint8_t *dst;
            if (want_t1) {
                slot = ec->t1_used++;
                if (io_has_bounce) {
                    dst = ec->slot_ptrs[slot];
                    ec->slot_dirty[slot] = 1;
                } else {
                    dst = t1_bounce[b_cnt];
                    b_slots[b_cnt++] = slot;
                }
                t1_loaded++;
            } else {
                slot = ec->n_t1 + ec->t2_used++;
                dst = ec->slot_ptrs[slot];
            }
            ec->used_slots++;
            ec->slot_exp[slot] = gexp;
            ec->exp_to_slot[gexp] = (int16_t)slot;
            ec->freq[gexp] = 4;
            ec->last_use[slot] = ++ec->tick;
            atomic_store_explicit(&done_flags[jc], 0, memory_order_relaxed);
            n5_iopool_enqueue(io, gexp, 1, 0, dst, &done_flags[jc], NULL);
            jc++;
            loaded++;
            if ((jc & 7) == 4) n5_iopool_wake(io);
        }
        if (jc > 0) {
            n5_iopool_wake(io);
            n5_iopool_wait_all(io);
            for (int i = 0; i < b_cnt; i++) {
                memcpy(ec->slot_ptrs[b_slots[i]], t1_bounce[i], ec->exp_stride);
                ec->slot_dirty[b_slots[i]] = 1;
            }
        }
    }
    for (int i = 0; i < n_bounce; i++) n5_aligned_free(t1_bounce[i]);
    free(ids);

#ifdef N5_HAS_NPU
    /* Flush Tier-1 ION chunks ONCE to DDR after prewarm -> 0 dirty flushes during decode! */
    if (t1_loaded > 0 && ec->npu_ref) {
        n5_npu_t *npu = (n5_npu_t *)ec->npu_ref;
        if (npu->enabled) {
            int all_ok = 1;
            for (int c = 0; c < ec->t1_n_chunks; c++) {
                q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
                cmd.hdr.op = Q4_OP_NOP;
                struct q4_dq_buffer b = { (uint32_t)ec->t1_chunk_fds[c], (uint32_t)ec->t1_chunk_szs[c], 0,
                                          Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                if (n5_npu_dq_call(npu, &cmd, &b, 1) != 0) all_ok = 0;
            }
            if (all_ok) {
                for (int i = 0; i < ec->n_t1; i++) ec->slot_dirty[i] = 0;
            }
        }
    }
#endif
    double dt = n5_now_s() - t0;
    fprintf(stderr, "[N5] Prewarmed %d hot experts (T1-ION=%d, T2-RAM=%d, %.2f GiB) in %.2fs (%.2f GB/s)\n",
            loaded, t1_loaded, loaded - t1_loaded,
            (loaded * (double)ec->exp_stride) / (1024.0 * 1024.0 * 1024.0),
            dt, (loaded * (double)ec->exp_stride) / (1e9 * (dt > 1e-6 ? dt : 1e-6)));
    return loaded;
}

#ifdef N5_HAS_NPU
typedef struct {
    uint32_t va;
    int      fd;
    uint32_t fd_off;
    uint8_t *dirty_ptr; /* points to ec->slot_dirty[s], &m->la_dirty[s], or &m->cold_dirty[c] */
} n5_npu_exp_ref_t;

/* Dalga 4: Unified Multi-Expert Q2.33_5L (Op 30, B=1..16, n_exp=1..10) async launch!
 * Supports BOTH Tier-1 ION cache slots AND cold/lookahead ION pool slots via n5_npu_exp_ref_t.
 * - B == 1: rw_mat points to float[n_exp] routing weights (rw_off = 0).
 * - B = 2..16: rw_mat points to float[n_exp][B] (e*B + b; 0.0f skips token b for expert e!).
 * - accum_y: 0 = overwrite y_off, 1 = Q4_N5Q_F_ACCUM_Y (chain >10 experts with zero CPU copy!). */
static int n5_npu_q233_batch_start(n5_npu_t *n, uint32_t exp_stride,
                                   const n5_npu_exp_ref_t *exps, int n_exp,
                                   int B, const float *z_in, const float *rw_mat,
                                   int accum_y) {
    if (!n || !n->enabled || n_exp < 1 || n_exp > (int)Q4_N5_Q233_MAX_EXP ||
        B < 1 || B > (int)Q4_N5_Q233_MAX_B) return -1;
    uint32_t x_bytes = (uint32_t)((size_t)B * N5_LATENT_DIM * sizeof(float));
    if (z_in) memcpy(n->io_buf + Q4_NPU_IO_X_OFF, z_in, x_bytes);
    uint32_t rw_off = 0u;
    uint32_t flush_bytes = (x_bytes + 127u) & ~127u;
    if (B > 1 && rw_mat) {
        rw_off = (Q4_NPU_IO_X_OFF + x_bytes + 127u) & ~127u;
        uint32_t rw_bytes = (uint32_t)((size_t)n_exp * (size_t)B * sizeof(float));
        if (rw_off + rw_bytes > Q4_NPU_IO_Y_OFF) return -2;
        memcpy(n->io_buf + rw_off, rw_mat, rw_bytes);
        flush_bytes = (rw_off + rw_bytes - Q4_NPU_IO_X_OFF + 127u) & ~127u;
    }
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.n5_q233.op     = Q4_OP_N5_Q233_EXPERT;
    cmd.n5_q233.seq    = ++n->seq;
    cmd.n5_q233.x_off  = Q4_NPU_IO_X_OFF;
    cmd.n5_q233.y_off  = Q4_NPU_IO_Y_OFF;
    cmd.n5_q233.n_exp  = (uint32_t)n_exp;
    cmd.n5_q233.batch  = (uint32_t)B;
    cmd.n5_q233.rw_off = rw_off;
    cmd.n5_q233.flags  = accum_y ? Q4_N5Q_F_ACCUM_Y : 0u;
    struct q4_dq_buffer txb[1 + Q4_N5_Q233_MAX_EXP];
    memset(txb, 0, sizeof(txb));
    txb[0].fd     = (uint32_t)n->io_fd;
    txb[0].size   = flush_bytes;
    txb[0].offset = Q4_NPU_IO_X_OFF;
    txb[0].flags  = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
    uint32_t n_txb = 1u;
    uint8_t *dirty_ptrs[Q4_N5_Q233_MAX_EXP];
    int n_dirty = 0;
    for (int i = 0; i < n_exp; i++) {
        if (!exps[i].va) return -3;
        cmd.n5_q233.exp_va[i]  = exps[i].va;
        cmd.n5_q233.route_w[i] = (B == 1 && rw_mat) ? rw_mat[i] : 1.0f;
        if (exps[i].dirty_ptr && *exps[i].dirty_ptr) {
            cmd.n5_q233.flags |= (1u << (Q4_N5Q_F_DIRTY_SHIFT + (uint32_t)i));
            txb[n_txb].fd     = (uint32_t)exps[i].fd;
            txb[n_txb].size   = exp_stride;
            txb[n_txb].offset = exps[i].fd_off;
            txb[n_txb].flags  = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            n_txb++;
            dirty_ptrs[n_dirty++] = exps[i].dirty_ptr;
        }
    }
    int wrc = n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, n_txb, txb,
                          sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE);
    if (wrc == 0) {
        for (int i = 0; i < n_dirty; i++) *dirty_ptrs[i] = 0;
    }
    return wrc;
}

/* Non-blocking poll for Q4_OP_N5_Q233_EXPERT: returns 1 if done & added, 0 if still running, -1 on error */
static int n5_npu_q233_batch_poll_add(n5_npu_t *n, int B, float *z_acc_all) {
    q4_npu_resp_t resp;
    if (!n5_npu_dq_try_read(n, &resp)) return 0;
    if (resp.status != 0) return -1;
    if (z_acc_all) {
        const float *zy = (const float *)(n->io_buf + Q4_NPU_IO_Y_OFF);
        size_t n_el = (size_t)B * N5_LATENT_DIM;
        for (size_t i = 0; i < n_el; i++) z_acc_all[i] += zy[i];
    }
    return 1;
}

static int n5_npu_q233_batch_finish_add(n5_npu_t *n, int B, float *z_acc_all) {
    q4_npu_resp_t resp;
    if (n5_npu_dq_read_fast(n, &resp) != 0 || resp.status != 0) return -1;
    if (z_acc_all) {
        const float *zy = (const float *)(n->io_buf + Q4_NPU_IO_Y_OFF);
        size_t n_el = (size_t)B * N5_LATENT_DIM;
        for (size_t i = 0; i < n_el; i++) z_acc_all[i] += zy[i];
    }
    return 0;
}

/* Dalga 4: Multi-Expert Dual-Chip Prefill MoE async Hexagon v79 pipeline!
 * Packs up to Q4_N5_Q233_MAX_EXP (10) experts whose token union <= 16 into 1 single Op 30 RPC
 * (cuts RPC overhead 5-10x!) AND streams BOTH Tier-1 ION hits AND Cold ION ring experts! */
typedef struct {
    n5_npu_t    *npu;
    n5_ecache_t *ec;
    int          is_csr;
    const uint8_t  *cnt_u8;
    const uint8_t (*toks_u8)[N5_PREFILL_MAX_C];
    const float   (*ws_2d)[N5_PREFILL_MAX_C];
    const int      *cnt_i32;
    const int      *off_i32;
    const uint16_t *csr_toks;
    const float    *csr_ws;
    const float    *z_in_all;
    float          *tzacc0;
    int          t1_ids[N5_N_EXPERTS];
    int          t1_slots[N5_N_EXPERTS];
    int          n_t1;
    int          front;
    int          back;
    int          cur_is_cold;
    int          cur_n_exp;
    int          cur_exps[Q4_N5_Q233_MAX_EXP];
    int          cur_slots[Q4_N5_Q233_MAX_EXP];
    int          cur_heavy_c0; /* >= 0 when chunking a single cnt>16 expert; -1 for packed 1-shot batch */
    int          cur_heavy_cnt;
    int          cur_nb;
    int          cur_toks[Q4_N5_Q233_MAX_B];
    int          in_flight;
    int          failed;
    uint64_t     exp_done;
    uint64_t     tok_done;
} n5_pf_npu_t;

static inline int n5_pf_npu_exp_cnt(const n5_pf_npu_t *st, int e) {
    return st->is_csr ? st->cnt_i32[e] : (int)st->cnt_u8[e];
}

static inline void n5_pf_npu_get_tok(const n5_pf_npu_t *st, int e, int k, int *out_t, float *out_w) {
    if (st->is_csr) {
        int p = st->off_i32[e] + k;
        *out_t = (int)st->csr_toks[p];
        *out_w = st->csr_ws[p];
    } else {
        *out_t = (int)st->toks_u8[e][k];
        *out_w = st->ws_2d[e][k];
    }
}

/* Pack 1 heavy (cnt>16) OR up to 10 normal (union <= 16) experts directly into io_buf and launch Op 30! */
static int n5_pf_npu_submit_wave(n5_pf_npu_t *st, const int *cand_exps, const int *cand_slots,
                                 const n5_npu_exp_ref_t *cand_refs, int n_cand,
                                 int is_cold, int heavy_c0, int *out_consumed) {
    *out_consumed = 0;
    if (st->in_flight || st->failed || n_cand <= 0) return -1;

    int e0 = cand_exps[0];
    int cnt0 = n5_pf_npu_exp_cnt(st, e0);
    if (cnt0 <= 0) return -1;

    float *xb = (float *)(st->npu->io_buf + Q4_NPU_IO_X_OFF);
    float rw_mat[Q4_N5_Q233_MAX_EXP * Q4_N5_Q233_MAX_B];

    if (cnt0 > (int)Q4_N5_Q233_MAX_B || heavy_c0 > 0) {
        /* Heavy single-expert slice (up to 16 tokens per RPC) */
        int nb = cnt0 - heavy_c0;
        if (nb > (int)Q4_N5_Q233_MAX_B) nb = (int)Q4_N5_Q233_MAX_B;
        for (int k = 0; k < nb; k++) {
            int t; float w;
            n5_pf_npu_get_tok(st, e0, heavy_c0 + k, &t, &w);
            st->cur_toks[k] = t;
            rw_mat[k] = w;
            memcpy(xb + (size_t)k * N5_LATENT_DIM, st->z_in_all + (size_t)t * N5_LATENT_DIM,
                   N5_LATENT_DIM * sizeof(float));
        }
        if (n5_npu_q233_batch_start(st->npu, st->ec->exp_stride, &cand_refs[0], 1, nb, NULL, rw_mat, 0) != 0) {
            st->failed = 1;
            return -2;
        }
        st->cur_is_cold   = is_cold;
        st->cur_n_exp     = 1;
        st->cur_exps[0]   = e0;
        st->cur_slots[0]  = cand_slots[0];
        st->cur_heavy_c0  = heavy_c0 + nb;
        st->cur_heavy_cnt = cnt0;
        st->cur_nb        = nb;
        st->in_flight     = 1;
        *out_consumed     = 1;
        return 0;
    }

    /* Multi-expert packing: greedily merge up to 10 experts whose token union fits in <= 16 tokens! */
    int u_toks[Q4_N5_Q233_MAX_B];
    int n_u = 0;
    int packed = 0;
    int max_p = (n_cand < (int)Q4_N5_Q233_MAX_EXP) ? n_cand : (int)Q4_N5_Q233_MAX_EXP;
    for (int i = 0; i < max_p; i++) {
        int ei = cand_exps[i];
        int ci = n5_pf_npu_exp_cnt(st, ei);
        if (ci <= 0 || ci > (int)Q4_N5_Q233_MAX_B) break;
        int add = 0;
        for (int k = 0; k < ci; k++) {
            int t; float w;
            n5_pf_npu_get_tok(st, ei, k, &t, &w);
            int seen = 0;
            for (int u = 0; u < n_u; u++) { if (u_toks[u] == t) { seen = 1; break; } }
            if (!seen) add++;
        }
        if (n_u + add > (int)Q4_N5_Q233_MAX_B) break;
        for (int k = 0; k < ci; k++) {
            int t; float w;
            n5_pf_npu_get_tok(st, ei, k, &t, &w);
            int seen = 0;
            for (int u = 0; u < n_u; u++) { if (u_toks[u] == t) { seen = 1; break; } }
            if (!seen) u_toks[n_u++] = t;
        }
        packed++;
    }
    if (packed <= 0 || n_u <= 0) return -1;

    for (int u = 0; u < n_u; u++) {
        st->cur_toks[u] = u_toks[u];
        memcpy(xb + (size_t)u * N5_LATENT_DIM, st->z_in_all + (size_t)u_toks[u] * N5_LATENT_DIM,
               N5_LATENT_DIM * sizeof(float));
    }
    memset(rw_mat, 0, (size_t)packed * (size_t)n_u * sizeof(float));
    for (int i = 0; i < packed; i++) {
        int ei = cand_exps[i];
        int ci = n5_pf_npu_exp_cnt(st, ei);
        for (int k = 0; k < ci; k++) {
            int t; float w;
            n5_pf_npu_get_tok(st, ei, k, &t, &w);
            for (int u = 0; u < n_u; u++) {
                if (u_toks[u] == t) { rw_mat[i * n_u + u] = w; break; }
            }
        }
    }
    if (n5_npu_q233_batch_start(st->npu, st->ec->exp_stride, cand_refs, packed, n_u, NULL, rw_mat, 0) != 0) {
        st->failed = 1;
        return -2;
    }
    st->cur_is_cold   = is_cold;
    st->cur_n_exp     = packed;
    for (int i = 0; i < packed; i++) {
        st->cur_exps[i]  = cand_exps[i];
        st->cur_slots[i] = cand_slots[i];
    }
    st->cur_heavy_c0  = -1;
    st->cur_heavy_cnt = 0;
    st->cur_nb        = n_u;
    st->in_flight     = 1;
    *out_consumed     = packed;
    return 0;
}

/* Continue current heavy expert OR launch next packed Tier-1 ION hit batch on Hexagon v79! */
static void n5_pf_npu_launch(n5_pf_npu_t *st, const uint32_t *la_va, const int *la_fd,
                             const uint32_t *la_fd_off, uint8_t *la_dirty) {
    if (st->in_flight || st->failed) return;
    /* 1. Continue an in-progress heavy (>16 tok) expert first (either T1 or cold ION!) */
    if (st->cur_heavy_c0 >= 0 && st->cur_heavy_c0 < st->cur_heavy_cnt && st->cur_n_exp == 1) {
        int e0 = st->cur_exps[0];
        int s0 = st->cur_slots[0];
        n5_npu_exp_ref_t ref;
        if (st->cur_is_cold) {
            ref = (n5_npu_exp_ref_t){ la_va[s0], la_fd[s0], la_fd_off[s0], &la_dirty[s0] };
        } else {
            ref = (n5_npu_exp_ref_t){ st->ec->slot_va[s0], st->ec->slot_fd[s0], st->ec->slot_fd_off[s0], &st->ec->slot_dirty[s0] };
        }
        int cons = 0;
        (void)n5_pf_npu_submit_wave(st, &e0, &s0, &ref, 1, st->cur_is_cold, st->cur_heavy_c0, &cons);
        return;
    }
    /* 2. Launch next packed batch from Tier-1 ION hit queue */
    while (st->front < st->back) {
        int n_cand = st->back - st->front;
        if (n_cand > (int)Q4_N5_Q233_MAX_EXP) n_cand = (int)Q4_N5_Q233_MAX_EXP;
        int exps[Q4_N5_Q233_MAX_EXP], slots[Q4_N5_Q233_MAX_EXP];
        n5_npu_exp_ref_t refs[Q4_N5_Q233_MAX_EXP];
        int valid = 0;
        for (int i = 0; i < n_cand; i++) {
            int idx = st->front + i;
            int e = st->t1_ids[idx], s = st->t1_slots[idx];
            if (n5_pf_npu_exp_cnt(st, e) <= 0) { if (i == 0) { st->front++; valid = -1; } break; }
            exps[valid]  = e;
            slots[valid] = s;
            refs[valid]  = (n5_npu_exp_ref_t){ st->ec->slot_va[s], st->ec->slot_fd[s], st->ec->slot_fd_off[s], &st->ec->slot_dirty[s] };
            valid++;
        }
        if (valid < 0) continue;
        if (valid == 0) return;
        int cons = 0;
        if (n5_pf_npu_submit_wave(st, exps, slots, refs, valid, 0, 0, &cons) == 0) {
            st->front += cons;
        }
        return;
    }
}

/* Launch ready cold ION ring slots on Hexagon v79 when T1 queue is empty (returns count taken by NPU) */
static int n5_pf_npu_launch_cold(n5_pf_npu_t *st, const int *cold_exps, const int *cold_slots, int n_cand,
                                 const uint32_t *la_va, const int *la_fd,
                                 const uint32_t *la_fd_off, uint8_t *la_dirty) {
    if (st->in_flight || st->failed || n_cand <= 0) return 0;
    if (st->cur_heavy_c0 >= 0 && st->cur_heavy_c0 < st->cur_heavy_cnt) return 0;
    if (st->front < st->back) return 0;
    int nc = (n_cand < (int)Q4_N5_Q233_MAX_EXP) ? n_cand : (int)Q4_N5_Q233_MAX_EXP;
    n5_npu_exp_ref_t refs[Q4_N5_Q233_MAX_EXP];
    for (int i = 0; i < nc; i++) {
        int s = cold_slots[i];
        if (!la_va[s]) { nc = i; break; }
        refs[i] = (n5_npu_exp_ref_t){ la_va[s], la_fd[s], la_fd_off[s], &la_dirty[s] };
    }
    if (nc <= 0) return 0;
    int cons = 0;
    if (n5_pf_npu_submit_wave(st, cold_exps, cold_slots, refs, nc, 1, 0, &cons) == 0) {
        return cons;
    }
    return 0;
}

/* Poll/finish in-flight Op 30 prefill wave. If a cold ION wave fully completed, fills done_cold_slots[0..*n_done_cold-1]! */
static void n5_pf_npu_poll(n5_pf_npu_t *st, int wait_blocking,
                           const uint32_t *la_va, const int *la_fd,
                           const uint32_t *la_fd_off, uint8_t *la_dirty,
                           int *done_cold_slots, int *done_cold_exps, int *n_done_cold) {
    if (n_done_cold) *n_done_cold = 0;
    if (!st->in_flight) {
        if (!st->failed) n5_pf_npu_launch(st, la_va, la_fd, la_fd_off, la_dirty);
        return;
    }
    q4_npu_resp_t resp;
    int got = wait_blocking ? ((n5_npu_dq_read_fast(st->npu, &resp) == 0) ? 1 : -1)
                            : n5_npu_dq_try_read(st->npu, &resp);
    if (got == 0) return;
    st->in_flight = 0;
    if (got < 0 || resp.status != 0) {
        st->failed = 1;
        return;
    }
    const float *yout = (const float *)(st->npu->io_buf + Q4_NPU_IO_Y_OFF);
    for (int k = 0; k < st->cur_nb; k++) {
        float *dst = st->tzacc0 + (size_t)st->cur_toks[k] * N5_LATENT_DIM;
        const float *src = yout + (size_t)k * N5_LATENT_DIM;
        for (int i = 0; i < N5_LATENT_DIM; i++) dst[i] += src[i];
    }
    st->tok_done += (uint64_t)st->cur_nb;
    int wave_finished = (st->cur_heavy_c0 < 0 || st->cur_heavy_c0 >= st->cur_heavy_cnt);
    if (wave_finished) {
        st->exp_done += (uint64_t)st->cur_n_exp;
        if (st->cur_is_cold && done_cold_slots && done_cold_exps && n_done_cold) {
            for (int i = 0; i < st->cur_n_exp; i++) {
                done_cold_slots[i] = st->cur_slots[i];
                done_cold_exps[i]  = st->cur_exps[i];
            }
            *n_done_cold = st->cur_n_exp;
        }
        st->cur_n_exp     = 0;
        st->cur_heavy_c0  = -1;
        st->cur_heavy_cnt = 0;
        st->cur_is_cold   = 0;
    }
    if (!wait_blocking && !st->failed) n5_pf_npu_launch(st, la_va, la_fd, la_fd_off, la_dirty);
}
#endif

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
    uint32_t  gdp_conv_va, gdp_alog_va, gdp_dtbias_va, gdp_onorm_va; /* Dalga 4: CDSP Op 31 ION VAs */

    n5_q4_t   dsa_qkv, dsa_wo;
    const float *idx_qn_w, *idx_qn_b, *idx_kn_w, *idx_kn_b;
    n5_bf16_t idx_wqb, idx_wkw;

    const float *ffn_r, *ffn_w, *ffn_ret, *ffn_norm;
    n5_q4_t   ffn_w1, ffn_w2a, ffn_w2b, ffn_w2_col;

    const float *sc_r, *sc_norm, *rbias, *rnorm;
    n5_bf16_t gate;
    n5_q8_t   gate_q8;  /* Dalga 2B: in-RAM Q8_g64 router gate (42 MB vs 84 MB BF16, 4-row vdotq!) */
    n5_q4_t   gate_q4;  /* Dalga 2B: in-RAM Q4_g64 lookahead gate (22 MB vs 84 MB BF16 = 4x less BW!) */
    n5_q8_t   down, up;
    n5_q4_t   sh_w1, sh_w2, sh_w2_col;
} n5_block_t;

typedef struct { char name[96]; uint64_t off; uint64_t size; } n5_dent_t;

/* Dalga 1B: 100% Lossless Cauchy-Schwarz Hierarchical lm_head sidecar (N5LMCS01) */
typedef struct {
    int             loaded;
    n5_mmap_t       map;
    uint32_t        n_hot;
    uint32_t        n_tail;
    uint32_t        n_clusters;
    uint32_t        dim;
    const uint16_t *mu_bf16;
    const float    *radii;
    const uint32_t *offs;
    const int32_t  *tok_ids;
    const uint8_t  *wq_bytes;
    const uint16_t *sb;
    const uint16_t *bb;
    uint32_t        hot_npu_va;
    uint64_t        calls;
    uint64_t        clusters_eval;
    uint64_t        clusters_total;
    uint64_t        rows_eval;
} n5_lm_cs_t;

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
    n5_q4x_t q4x;           /* pre-quantized Q4_g64 input for vectorized ARM64 lm_head/fallback */
    float    exp_h_multi[4][N5_EXP_HIDDEN]; /* scratch for row-parallel B=2..4 small waves */
    uint16_t exp_nz_multi[4][N5_EXP_HIDDEN];
    uint16_t sp_nz[N5_FFN_DIM]; /* Dalga 1A: nonzero column indices for sparse W2 */
    float    cs_ub[2048];       /* Dalga 1B: Cauchy-Schwarz per-cluster upper bounds */
    int      cs_order[2048];    /* Dalga 1B: surviving cluster indices sorted descending by ub */
} n5_scratch_t;

#define N5_LA_BANKS 4
#define N5_LA_SLOTS 10
#define N5_LA_TOTAL (N5_LA_BANKS * N5_LA_SLOTS) /* 40 slots (+10 cold = 50-slot 94.5 MiB unified ION pool!) */
#define N5_MAX_KV_PAGES 1024 /* Dalga 2B: 1024 * 256 = 262,144 (256K context!) with 0 MiB upfront RAM! */

typedef struct {
    char       dir_path[512];
    n5_mmap_t  dense_map;
    n5_dent_t *dents;
    uint32_t   n_dents;

    /* Dalga 1A: optional Column-Sparse Q4_g64 W2 sidecar (nemo5_sparse_w2.bin, 0 B ION RAM!) */
    n5_mmap_t  sparse_map;
    n5_dent_t *sparse_dents;
    uint32_t   n_sparse_dents;
    int        has_sparse_w2;

    /* Dalga 1B: optional Cauchy-Schwarz Hierarchical lm_head sidecar (nemo5_lm_cs.bin) */
    n5_lm_cs_t lm_cs;
    float      cs_margin;
    int        disable_sparse_w2;
    int        disable_lm_cs;
    int        no_npu_moe;
    int        disable_fused_gdp; /* Dalga 4: --no-fused-gdp / N5_NO_FUSED_GDP=1 kill switch */
    int        disable_self_spec; /* Phase 2: N5_NO_SELF_SPEC=1 kill switch */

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
    uint32_t   lm_head_va[4]; /* Shards staged on NPU (3 with CPU row-split, or 4) */
    int        lm_head_n_npu; /* 3 = Shards 0..2 NPU || Shard 3 CPU; 4 = all NPU */
    n5_chunk_t cold_la_chunk;   /* Dalga 4: 50-slot unified ION pool (10 cold + 40 la/pf_ring) */
    n5_chunk_t gdp_state_chunk; /* Dalga 4: 30.19 MiB ION Bank 0 gdp_S + gdp_conv_state */
    n5_chunk_t gdp_alt_chunk;   /* Phase 2: 30.19 MiB ION Bank 1 (lazy, replaces malloc gdp_S_b0/conv_b0!) */
    n5_chunk_t gdp_rep_chunk;   /* Phase 2: 11.25 MiB ION CDSP-local qkvg[32][5][18432] replay buffer */
    n5_chunk_t gdp_const_chunk; /* Dalga 4: 8.45 MiB ION per-layer GDP constants */
    uint32_t   gdp_S_va;
    uint32_t   gdp_conv_va;
    uint32_t   gdp_alt_S_va;
    uint32_t   gdp_alt_conv_va;
    uint32_t   gdp_rep_qkvg_va;
#endif

    n5_block_t blocks[N5_N_BLOCKS];
    const float *final_r, *final_norm;
    n5_q4_t    lm_head;

    /* Runtime state (GDP FP32 24 MiB + conv 6.19 MiB; Lazy Paged Q8 DSA KV/Idx = 0 MiB at pos=0!) */
    int        max_seq;
    int        max_kv_pages;
    int        pos;
    float     *gdp_conv_state; /* Bank 0: [32][3][16896] FP32 (ION-backed when gdp_ion_ok==1!) */
    float     *gdp_S;          /* Bank 0: [32][24][64][128] FP32 (ION-backed when gdp_ion_ok==1!) */
    float     *gdp_conv_alt;   /* Bank 1: [32][3][16896] FP32 (lazy, ION if gdp_ion_ok else malloc) */
    float     *gdp_S_alt;      /* Bank 1: [32][24][64][128] FP32 (lazy, ION if gdp_ion_ok else malloc) */
    int        gdp_ion_ok;     /* 1 = gdp_S & gdp_conv_state live in FastRPC ION (NEVER free/swap!) */
    int        gdp_alt_ok;     /* 1 = Bank 1 (+ CDSP replay chunk if ION) allocated */
    int        gdp_cdsp_spec_ok; /* 1 = active libqwen4_skel.so verified Phase-2 Op 31 REPLAY_ONLY/EXPORT_QKVG */
    int        use_fused_gdp;  /* 1 = active Q4_OP_N5_GDP_BLOCK decode path */
    int        gdp_state_owner;    /* 0 = CPU up-to-date, 1 = CDSP L2 up-to-date (sync before CPU read!) */
    uint32_t   gdp_active_bank_mask;     /* bit gi: 0 = Bank 0 live, 1 = Bank 1 live (O(1) rollback flip!) */
    uint32_t   gdp_cpu_dirty_mask;       /* bit gi=1: CPU mutated Bank 0 layer gi -> flush+CDSP L2 inval! */
    uint32_t   gdp_bank1_cpu_dirty_mask; /* bit gi=1: CPU mutated Bank 1 layer gi -> flush+CDSP L2 inval! */
    int        gdp_parity_chk; /* N5_PARITY_CHK=1: live CDSP vs CPU 32-layer GDP parity check */
    int        gdp_parity_done;
    n5_dsa_page_t *dsa_pages[N5_N_DSA][N5_MAX_KV_PAGES];

    /* Dalga 4: 50-slot Unified ION (or Host-RAM fallback) cold + lookahead/prefill staging pool */
    int        cold_la_ion;
    uint8_t   *cold_ptrs[N5_TOP_K];
    uint32_t   cold_va[N5_TOP_K];
    int        cold_fd[N5_TOP_K];
    uint32_t   cold_fd_off[N5_TOP_K];
    uint8_t    cold_dirty[N5_TOP_K];
    uint8_t   *la_ptrs[N5_LA_TOTAL];
    uint32_t   la_va[N5_LA_TOTAL];
    int        la_fd[N5_LA_TOTAL];
    uint32_t   la_fd_off[N5_LA_TOTAL];
    uint8_t    la_dirty[N5_LA_TOTAL];
    atomic_int la_done[N5_LA_TOTAL];
    atomic_int la_cancel[N5_LA_TOTAL];
    int        la_gexp[N5_LA_TOTAL];
    int        la_bank_cnt[N5_LA_BANKS];
    int        la_bank;                  /* active rotating bank (0..N5_LA_BANKS-1) */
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
    uint64_t   npu_exp_cnt;
    double     t_npu_dense, t_ufs_wait, t_moe_cpu, t_moe_npu, t_gdp_dsa, t_lm_head;
    float      tail_skip_eps;
    int        prefill_chunk;
    int        repin_toks;
    uint32_t   state_effort_code; /* persisted in .n5pc hdr[5]: 0=unknown,1=none,2=low,3=high,4=max */
    uint32_t   state_model_fp;    /* persisted/verified in .n5pc hdr[6] */
    uint64_t   kv_gen_id;         /* Dalga 2B: unique session generation ID for append-only .n5kv sidecar */
    int        kv_synced_pos;     /* Highest pos verified synced to kv_synced_path (prevents stale rewind tail!) */
    char       kv_synced_path[600];
    float     *parity_streams;
} n5_model_t;

static inline void n5_admit_cold_slot(n5_model_t *m, int gexp, int ci) {
    if (m->cold_la_ion) {
        n5_ecache_maybe_admit_swap_ion(&m->ecache, gexp, &m->cold_ptrs[ci],
                                       &m->cold_va[ci], &m->cold_fd[ci], &m->cold_fd_off[ci], &m->cold_dirty[ci]);
    } else {
        n5_ecache_maybe_admit_swap(&m->ecache, gexp, &m->cold_ptrs[ci]);
    }
}

static inline void n5_admit_la_slot(n5_model_t *m, int gexp, int sidx) {
    if (m->cold_la_ion) {
        n5_ecache_maybe_admit_swap_ion(&m->ecache, gexp, &m->la_ptrs[sidx],
                                       &m->la_va[sidx], &m->la_fd[sidx], &m->la_fd_off[sidx], &m->la_dirty[sidx]);
    } else {
        n5_ecache_maybe_admit_swap(&m->ecache, gexp, &m->la_ptrs[sidx]);
    }
}

static inline int n5_admit_la_slot_spec_temp(n5_model_t *m, int gexp, int sidx) {
    if (m->cold_la_ion) {
        return n5_ecache_admit_spec_temp_ion(&m->ecache, gexp, &m->la_ptrs[sidx],
                                            &m->la_va[sidx], &m->la_fd[sidx], &m->la_fd_off[sidx], &m->la_dirty[sidx]);
    }
    return n5_ecache_admit_spec_temp_ion(&m->ecache, gexp, &m->la_ptrs[sidx], NULL, NULL, NULL, NULL);
}

/* Phase 2 Dual-Bank GDP layer accessors (bank bit gi: 0=Bank 0, 1=Bank 1) */
static inline float *n5_gdp_layer_s_host(const n5_model_t *m, int gi) {
    size_t off = (size_t)gi * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM;
    int b1 = (m->gdp_alt_ok && ((m->gdp_active_bank_mask >> (uint32_t)gi) & 1u) != 0u);
    return (b1 ? m->gdp_S_alt : m->gdp_S) + off;
}
static inline float *n5_gdp_layer_conv_host(const n5_model_t *m, int gi) {
    size_t off = (size_t)gi * 3u * N5_GDP_QKV_DIM;
    int b1 = (m->gdp_alt_ok && ((m->gdp_active_bank_mask >> (uint32_t)gi) & 1u) != 0u);
    return (b1 ? m->gdp_conv_alt : m->gdp_conv_state) + off;
}
static inline float *n5_gdp_layer_alt_s_host(const n5_model_t *m, int gi) {
    size_t off = (size_t)gi * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM;
    int live_b1 = (m->gdp_alt_ok && ((m->gdp_active_bank_mask >> (uint32_t)gi) & 1u) != 0u);
    return (live_b1 ? m->gdp_S : m->gdp_S_alt) + off;
}
static inline float *n5_gdp_layer_alt_conv_host(const n5_model_t *m, int gi) {
    size_t off = (size_t)gi * 3u * N5_GDP_QKV_DIM;
    int live_b1 = (m->gdp_alt_ok && ((m->gdp_active_bank_mask >> (uint32_t)gi) & 1u) != 0u);
    return (live_b1 ? m->gdp_conv_state : m->gdp_conv_alt) + off;
}

/* Lazily allocate Bank 1 (30.19 MiB) + CDSP replay chunk (11.25 MiB for K<=5) on first speculative round. */
static int n5_gdp_ensure_alt_bank(n5_model_t *m) {
    if (!m) return -1;
    if (m->gdp_alt_ok) return 0;
    size_t gdp_s_bytes = (size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM * sizeof(float);
    size_t gdp_c_bytes = (size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM * sizeof(float);
#ifdef N5_HAS_NPU
    size_t st_sz       = gdp_s_bytes + gdp_c_bytes;
    if (m->gdp_ion_ok && m->npu.enabled) {
        size_t rep_sz = (size_t)N5_N_GDP * 5u * N5_GDP_QKVG_DIM * sizeof(float); /* 11.25 MiB (128B aligned) */
        if (n5_npu_map_chunk(&m->npu, st_sz, &m->gdp_alt_chunk) == 0) {
            if (m->npu.n_chunks > 0) m->npu.chunk_used[m->npu.n_chunks - 1] = m->gdp_alt_chunk.size;
            memset(m->gdp_alt_chunk.host, 0, st_sz);
            m->gdp_S_alt       = (float *)(m->gdp_alt_chunk.host);
            m->gdp_conv_alt    = (float *)(m->gdp_alt_chunk.host + gdp_s_bytes);
            m->gdp_alt_S_va    = m->gdp_alt_chunk.dsp_va;
            m->gdp_alt_conv_va = m->gdp_alt_chunk.dsp_va + (uint32_t)gdp_s_bytes;
            if (n5_npu_map_chunk(&m->npu, rep_sz, &m->gdp_rep_chunk) == 0) {
                if (m->npu.n_chunks > 0) m->npu.chunk_used[m->npu.n_chunks - 1] = m->gdp_rep_chunk.size;
                m->gdp_rep_qkvg_va = m->gdp_rep_chunk.dsp_va;
            }
            q4_npu_cmd_t fcmd; memset(&fcmd, 0, sizeof(fcmd));
            fcmd.hdr.op = Q4_OP_NOP;
            struct q4_dq_buffer fb[2];
            uint32_t nfb = 1u;
            fb[0] = (struct q4_dq_buffer){ (uint32_t)m->gdp_alt_chunk.fd, (uint32_t)m->gdp_alt_chunk.size, 0u,
                                           Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
            if (m->gdp_rep_qkvg_va) {
                memset(m->gdp_rep_chunk.host, 0, (size_t)N5_GDP_QKVG_DIM * sizeof(float));
                fb[1] = (struct q4_dq_buffer){ (uint32_t)m->gdp_rep_chunk.fd, (uint32_t)m->gdp_rep_chunk.size, 0u,
                                               Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                nfb = 2u;
            }
            (void)n5_npu_dq_call(&m->npu, &fcmd, fb, nfb);

            /* Probe Phase-2 Op 31 REPLAY_ONLY support on loaded libqwen4_skel.so (detects stale skel cleanly!) */
            m->gdp_cdsp_spec_ok = 0;
            const n5_block_t *b0 = NULL;
            for (int bi = 0; bi < N5_N_BLOCKS; bi++) {
                if (m->blocks[bi].mkind == 'M' && m->blocks[bi].gdp_conv_va) { b0 = &m->blocks[bi]; break; }
            }
            if (b0 && m->gdp_rep_qkvg_va) {
                uint32_t db_probe_sz = 384u; /* 1 * 96 * sizeof(float), 128B aligned */
                memset(m->npu.io_buf + Q4_NPU_IO_X_OFF, 0, db_probe_sz);
                q4_npu_cmd_t pcmd; memset(&pcmd, 0, sizeof(pcmd));
                pcmd.n5_gdp.op          = Q4_OP_N5_GDP_BLOCK;
                pcmd.n5_gdp.seq         = ++m->npu.seq;
                pcmd.n5_gdp.batch       = 1u;
                pcmd.n5_gdp.flags       = Q4_N5_GDP_F_REPLAY_ONLY | Q4_N5_GDP_F_FLUSH_STATE;
                pcmd.n5_gdp.db_off      = Q4_NPU_IO_X_OFF;
                pcmd.n5_gdp.qkvg_va     = 0u; /* Stale pre-Phase-2 Op 31 rejects qkvg_va==0; Phase-2 REPLAY_ONLY succeeds! */
                pcmd.n5_gdp.wo_va       = 0u;
                pcmd.n5_gdp.gdp_s_va    = m->gdp_alt_S_va;
                pcmd.n5_gdp.conv_s_va   = m->gdp_alt_conv_va;
                pcmd.n5_gdp.conv_w_va   = b0->gdp_conv_va;
                pcmd.n5_gdp.alog_va     = b0->gdp_alog_va;
                pcmd.n5_gdp.dtbias_va   = b0->gdp_dtbias_va;
                pcmd.n5_gdp.norm_w_va   = b0->gdp_onorm_va;
                pcmd.n5_gdp.rep_qkvg_va = m->gdp_rep_qkvg_va;
                struct q4_dq_buffer ptx = { (uint32_t)m->npu.io_fd, db_probe_sz, Q4_NPU_IO_X_OFF,
                                            Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
                int prc = n5_npu_dq_call(&m->npu, &pcmd, &ptx, 1);
                memset(m->gdp_S_alt,    0, gdp_s_bytes / (size_t)N5_N_GDP);
                memset(m->gdp_conv_alt, 0, gdp_c_bytes / (size_t)N5_N_GDP);
                memset(&fcmd, 0, sizeof(fcmd));
                fcmd.hdr.op = Q4_OP_NOP;
                (void)n5_npu_dq_call(&m->npu, &fcmd, fb, 1u);
                if (prc == 0) {
                    m->gdp_cdsp_spec_ok = 1;
                } else {
                    m->gdp_rep_qkvg_va = 0u;
                    fprintf(stderr, "[N5-GDP] WARN: Loaded libqwen4_skel.so lacks Phase-2 Op 31 REPLAY_ONLY (rc=%d); "
                                    "routing spec draft/verify to bit-exact Host-CPU Dual-Bank GDP!\n", prc);
                }
            } else {
                m->gdp_rep_qkvg_va = 0u;
            }
            m->gdp_alt_ok = 1;
            m->gdp_bank1_cpu_dirty_mask = 0u;
            return 0;
        }
        return -2;
    }
#endif
    m->gdp_S_alt    = (float *)calloc(1, gdp_s_bytes);
    m->gdp_conv_alt = (float *)calloc(1, gdp_c_bytes);
    if (!m->gdp_S_alt || !m->gdp_conv_alt) {
        free(m->gdp_S_alt); free(m->gdp_conv_alt);
        m->gdp_S_alt = NULL; m->gdp_conv_alt = NULL;
        return -3;
    }
    m->gdp_alt_ok = 1;
    return 0;
}

/* Dalga 4 + Phase 2: Fused CDSP GDP (Op 31) Dual-Bank ION state coherency helpers (safe no-ops when !gdp_ion_ok) */
static void n5_gdp_sync_to_cpu(n5_model_t *m) {
#ifdef N5_HAS_NPU
    if (!m || !m->gdp_ion_ok || m->gdp_state_owner == 0 || !m->npu.enabled) return;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.n5_gdp.op           = Q4_OP_N5_GDP_BLOCK;
    cmd.n5_gdp.batch        = 0u;
    cmd.n5_gdp.flags        = Q4_N5_GDP_F_SYNC_ONLY;
    cmd.n5_gdp.gdp_s_va     = m->gdp_state_chunk.dsp_va;
    cmd.n5_gdp.state_fd     = (uint32_t)m->gdp_state_chunk.fd;
    cmd.n5_gdp.state_fd_off = 0u;
    cmd.n5_gdp.state_fd_sz  = (uint32_t)m->gdp_state_chunk.size;
    (void)n5_npu_dq_call(&m->npu, &cmd, NULL, 0);
    if (m->gdp_alt_ok && m->gdp_active_bank_mask != 0u && m->gdp_alt_chunk.dsp_va) {
        memset(&cmd, 0, sizeof(cmd));
        cmd.n5_gdp.op           = Q4_OP_N5_GDP_BLOCK;
        cmd.n5_gdp.batch        = 0u;
        cmd.n5_gdp.flags        = Q4_N5_GDP_F_SYNC_ONLY;
        cmd.n5_gdp.gdp_s_va     = m->gdp_alt_chunk.dsp_va;
        cmd.n5_gdp.state_fd     = (uint32_t)m->gdp_alt_chunk.fd;
        cmd.n5_gdp.state_fd_off = 0u;
        cmd.n5_gdp.state_fd_sz  = (uint32_t)m->gdp_alt_chunk.size;
        (void)n5_npu_dq_call(&m->npu, &cmd, NULL, 0);
    }
    m->gdp_state_owner = 0;
#else
    (void)m;
#endif
}

static const float *n5_gdp_sync_rep_to_cpu(n5_model_t *m) {
#ifdef N5_HAS_NPU
    if (!m || !m->gdp_ion_ok || !m->gdp_rep_chunk.host || !m->gdp_rep_chunk.dsp_va || !m->npu.enabled)
        return NULL;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.n5_gdp.op           = Q4_OP_N5_GDP_BLOCK;
    cmd.n5_gdp.batch        = 0u;
    cmd.n5_gdp.flags        = Q4_N5_GDP_F_SYNC_ONLY;
    cmd.n5_gdp.gdp_s_va     = m->gdp_rep_chunk.dsp_va;
    cmd.n5_gdp.state_fd     = (uint32_t)m->gdp_rep_chunk.fd;
    cmd.n5_gdp.state_fd_off = 0u;
    cmd.n5_gdp.state_fd_sz  = (uint32_t)m->gdp_rep_chunk.size;
    (void)n5_npu_dq_call(&m->npu, &cmd, NULL, 0);
    return (const float *)m->gdp_rep_chunk.host;
#else
    (void)m;
    return NULL;
#endif
}

static inline void n5_gdp_mark_cpu_dirty(n5_model_t *m) {
    if (!m) return;
    m->gdp_state_owner = 0;
    if (m->gdp_ion_ok) {
        m->gdp_cpu_dirty_mask       = 0xFFFFFFFFu;
        m->gdp_bank1_cpu_dirty_mask = 0xFFFFFFFFu;
    }
}

#ifdef N5_HAS_NPU
/* Generalized Fused CDSP GDP Op 31 launcher (B=1..8, dual-bank aware, supports SNAP_B0 / STATE_OUT_ALT / EXPORT_QKVG!) */
static int n5_npu_gdp_batch_start(n5_model_t *m, const n5_block_t *b, int B,
                                  const float *x_att, const float *gdp_db,
                                  uint32_t extra_flags, int use_alt_as_in, uint32_t rep_va) {
    n5_npu_t *n = &m->npu;
    if (!n->enabled || !m->gdp_ion_ok || !b->gdp_qkvg.tile32_va || !b->gdp_wo.tile32_va || !b->gdp_conv_va)
        return -1;
    if (B < 1 || B > 8) return -2;
    int gi = b->gdp_idx;
    if (gi < 0 || gi >= N5_N_GDP) return -2;

    uint32_t x_off    = Q4_NPU_IO_X_OFF;
    uint32_t x_sz     = (uint32_t)((size_t)B * N5_DIM * sizeof(float));
    uint32_t db_off   = x_off + x_sz;
    uint32_t db_sz    = (uint32_t)((size_t)B * 96u * sizeof(float));
    uint32_t in_flush = (x_sz + db_sz + 127u) & ~127u;
    if (x_off + in_flush > Q4_NPU_IO_Y_OFF) return -3;
    memcpy(n->io_buf + x_off,  x_att,  x_sz);
    memcpy(n->io_buf + db_off, gdp_db, db_sz);

    uint32_t s_lsz = (uint32_t)((size_t)N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM * sizeof(float));
    uint32_t c_lsz = (uint32_t)(3u * N5_GDP_QKV_DIM * sizeof(float));
    uint32_t lbit  = 1u << (uint32_t)gi;
    int live_b1 = (m->gdp_alt_ok && ((m->gdp_active_bank_mask >> (uint32_t)gi) & 1u) != 0u);
    int in_b1   = use_alt_as_in ? (1 - live_b1) : live_b1;
    int alt_b1  = 1 - in_b1;

    uint32_t in_s_va  = (in_b1 ? m->gdp_alt_S_va    : m->gdp_S_va)    + (uint32_t)gi * s_lsz;
    uint32_t in_c_va  = (in_b1 ? m->gdp_alt_conv_va : m->gdp_conv_va) + (uint32_t)gi * c_lsz;
    int      in_fd    = in_b1  ? m->gdp_alt_chunk.fd : m->gdp_state_chunk.fd;
    size_t   in_fsz   = in_b1  ? m->gdp_alt_chunk.size : m->gdp_state_chunk.size;
    uint32_t *dirty_p = in_b1  ? &m->gdp_bank1_cpu_dirty_mask : &m->gdp_cpu_dirty_mask;
    int layer_dirty   = ((*dirty_p) & lbit) != 0u;

    int need_alt = (extra_flags & (Q4_N5_GDP_F_SNAP_B0 | Q4_N5_GDP_F_STATE_OUT_ALT)) != 0u;
    if (need_alt && !m->gdp_alt_ok) return -4;
    uint32_t alt_s_va = need_alt ? ((alt_b1 ? m->gdp_alt_S_va    : m->gdp_S_va)    + (uint32_t)gi * s_lsz) : 0u;
    uint32_t alt_c_va = need_alt ? ((alt_b1 ? m->gdp_alt_conv_va : m->gdp_conv_va) + (uint32_t)gi * c_lsz) : 0u;

    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.n5_gdp.op           = Q4_OP_N5_GDP_BLOCK;
    cmd.n5_gdp.seq          = ++n->seq;
    cmd.n5_gdp.batch        = (uint32_t)B;
    cmd.n5_gdp.flags        = extra_flags | (layer_dirty ? Q4_N5_GDP_F_INVAL_STATE : 0u);
    cmd.n5_gdp.x_off        = x_off;
    cmd.n5_gdp.db_off       = db_off;
    cmd.n5_gdp.y_off        = Q4_NPU_IO_Y_OFF;
    cmd.n5_gdp.scratch_off  = 0u;
    cmd.n5_gdp.qkvg_va      = b->gdp_qkvg.tile32_va;
    cmd.n5_gdp.wo_va        = b->gdp_wo.tile32_va;
    cmd.n5_gdp.gdp_s_va     = in_s_va;
    cmd.n5_gdp.conv_s_va    = in_c_va;
    cmd.n5_gdp.conv_w_va    = b->gdp_conv_va;
    cmd.n5_gdp.alog_va      = b->gdp_alog_va;
    cmd.n5_gdp.dtbias_va    = b->gdp_dtbias_va;
    cmd.n5_gdp.norm_w_va    = b->gdp_onorm_va;
    cmd.n5_gdp.snap_s_va    = alt_s_va;
    cmd.n5_gdp.snap_conv_va = alt_c_va;
    cmd.n5_gdp.rep_qkvg_va  = rep_va;
    if (extra_flags & Q4_N5_GDP_F_FLUSH_STATE) {
        cmd.n5_gdp.state_fd     = (uint32_t)in_fd;
        cmd.n5_gdp.state_fd_off = 0u;
        cmd.n5_gdp.state_fd_sz  = (uint32_t)in_fsz;
    }

    struct q4_dq_buffer txb[3];
    memset(txb, 0, sizeof(txb));
    txb[0].fd     = (uint32_t)n->io_fd;
    txb[0].size   = in_flush;
    txb[0].offset = x_off;
    txb[0].flags  = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
    uint32_t n_txb = 1u;
    if (layer_dirty) {
        txb[1].fd     = (uint32_t)in_fd;
        txb[1].size   = s_lsz;
        txb[1].offset = (uint32_t)gi * s_lsz;
        txb[1].flags  = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
        txb[2].fd     = (uint32_t)in_fd;
        txb[2].size   = c_lsz;
        txb[2].offset = (uint32_t)N5_N_GDP * s_lsz + (uint32_t)gi * c_lsz;
        txb[2].flags  = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
        n_txb = 3u;
    }
    int wrc = n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, n_txb, txb,
                          sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE);
    if (wrc == 0) {
        if (layer_dirty) *dirty_p &= ~lbit;
        if (extra_flags & Q4_N5_GDP_F_STATE_OUT_ALT) {
            uint32_t *alt_dp = alt_b1 ? &m->gdp_bank1_cpu_dirty_mask : &m->gdp_cpu_dirty_mask;
            *alt_dp &= ~lbit; /* CDSP just overwrote alt bank cleanly */
        }
        if (!(extra_flags & Q4_N5_GDP_F_STATE_OUT_ALT) && !use_alt_as_in) {
            m->gdp_state_owner = (extra_flags & Q4_N5_GDP_F_FLUSH_STATE) ? 0 : 1;
        }
        if (extra_flags & Q4_N5_GDP_F_SNAP_B0) {
            uint32_t *alt_dp = alt_b1 ? &m->gdp_bank1_cpu_dirty_mask : &m->gdp_cpu_dirty_mask;
            *alt_dp &= ~lbit;
        }
    }
    return wrc;
}

static inline int n5_npu_gdp_start(n5_model_t *m, const n5_block_t *b, const float *x_att,
                                   const float *gdp_db, int flush_state_back) {
    return n5_npu_gdp_batch_start(m, b, 1, x_att, gdp_db,
                                  flush_state_back ? Q4_N5_GDP_F_FLUSH_STATE : 0u, 0, 0u);
}

/* CDSP-local partial rollback replay (0 CPU sync, skips qkvg/wo GEMMs!) */
static int n5_npu_gdp_replay(n5_model_t *m, const n5_block_t *b, int n_acc,
                             const float *rep_db, uint32_t rep_va) {
    n5_npu_t *n = &m->npu;
    if (!n->enabled || !m->gdp_ion_ok || !m->gdp_alt_ok || !rep_va || n_acc < 1 || n_acc > 8) return -1;
    int gi = b->gdp_idx;
    if (gi < 0 || gi >= N5_N_GDP) return -2;
    uint32_t db_sz    = (uint32_t)((size_t)n_acc * 96u * sizeof(float));
    uint32_t in_flush = (db_sz + 127u) & ~127u;
    memcpy(n->io_buf + Q4_NPU_IO_X_OFF, rep_db, db_sz);

    uint32_t s_lsz = (uint32_t)((size_t)N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM * sizeof(float));
    uint32_t c_lsz = (uint32_t)(3u * N5_GDP_QKV_DIM * sizeof(float));
    int live_b1 = ((m->gdp_active_bank_mask >> (uint32_t)gi) & 1u) != 0u;

    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.n5_gdp.op          = Q4_OP_N5_GDP_BLOCK;
    cmd.n5_gdp.seq         = ++n->seq;
    cmd.n5_gdp.batch       = (uint32_t)n_acc;
    cmd.n5_gdp.flags       = Q4_N5_GDP_F_REPLAY_ONLY;
    cmd.n5_gdp.db_off      = Q4_NPU_IO_X_OFF;
    cmd.n5_gdp.gdp_s_va    = (live_b1 ? m->gdp_alt_S_va    : m->gdp_S_va)    + (uint32_t)gi * s_lsz;
    cmd.n5_gdp.conv_s_va   = (live_b1 ? m->gdp_alt_conv_va : m->gdp_conv_va) + (uint32_t)gi * c_lsz;
    cmd.n5_gdp.conv_w_va   = b->gdp_conv_va;
    cmd.n5_gdp.alog_va     = b->gdp_alog_va;
    cmd.n5_gdp.dtbias_va   = b->gdp_dtbias_va;
    cmd.n5_gdp.norm_w_va   = b->gdp_onorm_va;
    cmd.n5_gdp.rep_qkvg_va = rep_va;

    struct q4_dq_buffer txb = { (uint32_t)n->io_fd, in_flush, Q4_NPU_IO_X_OFF,
                                Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    int rc = n5_npu_dq_call(n, &cmd, &txb, 1);
    if (rc == 0) m->gdp_state_owner = 1;
    return rc;
}

static int n5_npu_gdp_poll(n5_npu_t *n, float *mix_out) {
    q4_npu_resp_t resp;
    if (!n5_npu_dq_try_read(n, &resp)) return 0;
    if (resp.status != 0) return -1;
    if (mix_out) memcpy(mix_out, n->io_buf + Q4_NPU_IO_Y_OFF, N5_DIM * sizeof(float));
    return 1;
}

static int n5_npu_gdp_finish_batch(n5_npu_t *n, int B, float *mix_out) {
    q4_npu_resp_t resp;
    if (n5_npu_dq_read_fast(n, &resp) != 0) return -1;
    if (resp.status != 0) return resp.status;
    if (mix_out) memcpy(mix_out, n->io_buf + Q4_NPU_IO_Y_OFF, (size_t)B * N5_DIM * sizeof(float));
    return 0;
}

static inline int n5_npu_gdp_finish(n5_npu_t *n, float *mix_out) {
    return n5_npu_gdp_finish_batch(n, 1, mix_out);
}
#endif

static int n5_ecache_shrink_t2(n5_model_t *m, int drop_slots) {
    if (!m) return 0;
    return n5_ecache_shrink_t2_raw(&m->ecache, drop_slots);
}

/* ---------------- Helper Dispatch Wrappers ---------------- */
static void n5_q4_gemv_range(n5_model_t *m, const n5_q4_t *mat, const float *x, float *y, int row0, int row1) {
    const n5_q4x_t *qx = NULL;
#ifdef N5_HAS_ARM_DOT
    if (mat->K <= 8192 && (mat->K & 63) == 0) {
        n5_quantize_x_q4g64(x, mat->K, &m->sc->q4x);
        qx = &m->sc->q4x;
    }
#endif
    n5_q4_job_t j = { mat, x, qx, y, row0, row1, 0 };
    n5_pool_run(&m->pool, n5_q4_gemv_worker, &j);
}

static void n5_q4_gemv(n5_model_t *m, const n5_q4_t *mat, const float *x, float *y) {
#ifdef N5_HAS_NPU
    if (m->npu.enabled && mat->tile32_va) {
        if (n5_npu_tile32_start(&m->npu, mat->tile32_va, mat->M, mat->K, x, Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0 &&
            n5_npu_tile32_finish(&m->npu, mat->M, Q4_NPU_IO_Y_OFF, y) == 0) return;
    }
#endif
    n5_q4_gemv_range(m, mat, x, y, 0, mat->M);
}

/* Dalga 1A: 100% Lossless Column-Sparse Q4_g64 W2 dispatch (skips ~88% exact ClampedReLU^2 zeros!) */
static inline void n5_advise_q4_dontneed(const n5_model_t *m, const n5_q4_t *q, int row0, int row1);
static void n5_q4_col_sparse_gemv(n5_model_t *m, const n5_q4_t *mat_col, const float *h, float *y) {
    uint16_t *nz = m->sc->sp_nz;
    int M = mat_col->M, nnz = 0;
    for (int c = 0; c < M; c++) {
        if (h[c] != 0.0f) nz[nnz++] = (uint16_t)c;
    }
    n5_q4_col_sparse_job_t j = { mat_col, h, nz, nnz, y, 0 };
    n5_pool_run(&m->pool, n5_q4_col_sparse_worker, &j);
}

/* Dalga 2B: Batched Sparse W2 GEMM (B>=16 -> Hexagon HMX FP16 linear Q4_g64; B=2..15 -> column-outer batched CPU!) */
static void n5_q4_col_sparse_gemm(n5_model_t *m, const n5_q4_t *mat_col, const n5_q4_t *mat_lin,
                                  int B, const float *H, float *Y) {
    if (B == 1) { n5_q4_col_sparse_gemv(m, mat_col, H, Y); return; }
#ifdef N5_HAS_NPU
    if (B >= 16 && mat_lin && mat_lin->w && mat_lin->s && mat_lin->b &&
        n5_npu_q4_linear_hmx(&m->npu, mat_lin, B, H, Y) == 0) {
        n5_advise_q4_dontneed(m, mat_lin, 0, mat_lin->M);
        return;
    }
#else
    (void)mat_lin;
#endif
    n5_q4_col_sparse_gemm_job_t j = { mat_col, H, B, Y, 0 };
    n5_pool_run(&m->pool, n5_q4_col_sparse_gemm_worker, &j);
}

/* Dalga 1B: Update Cauchy-Schwarz exact pruning margin from active (temp, min_p) sampling params */
static inline void n5_set_sampling_margin(n5_model_t *m, float temp, float min_p) {
    if (!m) return;
    if (temp <= 1e-4f) {
        m->cs_margin = 0.05f;
    } else if (min_p > 0.0f) {
        m->cs_margin = -temp * logf(min_p) + 0.15f;
    } else {
        m->cs_margin = 1e30f; /* min_p == 0 -> full vocab needed */
    }
}

/* Dalga 1B: 100% Mathematically Lossless Cauchy-Schwarz Hierarchical lm_head!
 * Runs 54 MiB NPU Hot Head (32K rows) || 6 MiB CPU BF16 Centroids concurrently, then dynamically prunes >94% of tail! */
static void n5_compute_lm_head_cs(n5_model_t *m, const float *x, float margin, float *dst_logits) {
    n5_lm_cs_t *cs = &m->lm_cs;
    int n_hot = (int)cs->n_hot;
    int C = (int)cs->n_clusters;
    int force_all = (m->parity_streams != NULL || margin >= 1e20f);

    /* 1. Compute ||x||_2 and pre-quantize x for ARM64 vdotq_s32 */
    float ss = 0.0f;
#if defined(__aarch64__)
    float32x4_t vss = vdupq_n_f32(0.0f);
    for (int i = 0; i < N5_DIM; i += 4) { float32x4_t v = vld1q_f32(x + i); vss = vfmaq_f32(vss, v, v); }
    ss = vaddvq_f32(vss);
#else
    for (int i = 0; i < N5_DIM; i++) ss += x[i] * x[i];
#endif
    float x_norm = sqrtf(ss);
    const n5_q4x_t *qx = NULL;
#ifdef N5_HAS_ARM_DOT
    n5_quantize_x_q4g64(x, N5_DIM, &m->sc->q4x);
    qx = &m->sc->q4x;
    float slack = 0.008f * x_norm + 0.05f;
#else
    float slack = 1e-3f;
#endif

    /* 2. Kick off single 54 MiB NPU Hot Head (rows 0..32767) ASYNC while CPU scores 1024 centroids! */
    int hot_npu_async = 0;
    (void)hot_npu_async;
#ifdef N5_HAS_NPU
    if (m->npu.enabled && cs->hot_npu_va &&
        n5_npu_tile32_start(&m->npu, cs->hot_npu_va, n_hot, N5_DIM, x, Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
        hot_npu_async = 1;
    }
#endif
    /* Initialize pruned tail slots to -1e30f while NPU computes hot head */
    for (int i = n_hot; i < N5_VOCAB; i++) dst_logits[i] = -1e30f;

    float *ub = m->sc->cs_ub;
    if (!force_all) {
        n5_cs_centroid_job_t cj = { cs->mu_bf16, cs->radii, x, x_norm, slack, C, N5_DIM, ub, 0 };
        n5_pool_run(&m->pool, n5_cs_centroid_worker, &cj);
    }

    /* 3. Finish NPU Hot Head (or CPU fallback on host/no-NPU) */
#ifdef N5_HAS_NPU
    if (hot_npu_async) {
        if (n5_npu_tile32_finish(&m->npu, n_hot, Q4_NPU_IO_Y_OFF, dst_logits) != 0) {
            n5_q4_gemv_range(m, &m->lm_head, x, dst_logits, 0, n_hot);
        }
    } else
#endif
    {
        n5_q4_gemv_range(m, &m->lm_head, x, dst_logits, 0, n_hot);
    }

    int *ord = m->sc->cs_order;
    int n_surv = 0;
    float max_l = -1e30f;
    if (force_all) {
        for (int c = 0; c < C; c++) ord[n_surv++] = c;
    } else {
#if defined(__aarch64__)
        float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vdupq_n_f32(-1e30f);
        for (int i = 0; i < n_hot; i += 8) {
            vm0 = vmaxq_f32(vm0, vld1q_f32(dst_logits + i));
            vm1 = vmaxq_f32(vm1, vld1q_f32(dst_logits + i + 4));
        }
        max_l = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#else
        for (int i = 0; i < n_hot; i++) if (dst_logits[i] > max_l) max_l = dst_logits[i];
#endif
        float tau = max_l - margin;
        for (int c = 0; c < C; c++) {
            if (ub[c] >= tau) ord[n_surv++] = c;
        }
        /* Sort surviving clusters DESCENDING by ub[c] so highest-potential clusters tighten tau first! */
        for (int i = 1; i < n_surv; i++) {
            int kc = ord[i]; float ku = ub[kc]; int k = i - 1;
            while (k >= 0 && ub[ord[k]] < ku) { ord[k + 1] = ord[k]; k--; }
            ord[k + 1] = kc;
        }
    }

    /* 4. Dynamic Two-Wave Tail Evaluation: Wave 1 (top nt clusters) tightens max_l -> prunes Wave 2! */
    int eval_cl = 0;
    uint64_t eval_rows = 0;
    if (n_surv > 0) {
        int nt = m->pool.nt > 0 ? m->pool.nt : 1;
        int w1 = (!force_all && n_surv > nt) ? nt : n_surv;
        n5_cs_tail_job_t tj;
        tj.wq_bytes = cs->wq_bytes; tj.sb = cs->sb; tj.bb = cs->bb;
        tj.tok_ids = cs->tok_ids; tj.offs = cs->offs;
        tj.c_list = ord; tj.n_cl = w1; tj.dim = N5_DIM;
        tj.x = x; tj.qx = qx; tj.dst_logits = dst_logits;
        for (int t = 0; t < 8; t++) tj.thread_max[t] = -1e30f;
        atomic_store_explicit(&tj.next_ci, 0, memory_order_relaxed);
        n5_pool_run(&m->pool, n5_cs_tail_worker, &tj);
        for (int i = 0; i < w1; i++) eval_rows += (uint64_t)(cs->offs[ord[i] + 1] - cs->offs[ord[i]]);
        eval_cl += w1;
        for (int t = 0; t < nt; t++) if (tj.thread_max[t] > max_l) max_l = tj.thread_max[t];

        if (w1 < n_surv) {
            float tau2 = max_l - margin;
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

/* Explicit force_all hook (e.g. JSON-guarded tool-arg sampling) so forbidden hot tokens never prune valid tail! */
static void n5_compute_lm_head_cs_ex(n5_model_t *m, const float *x, float *logits, int force_all) {
    n5_compute_lm_head_cs(m, x, force_all ? 1e30f : m->cs_margin, logits);
}

/* Balanced Parallel NPU (2 or 3 shards) || CPU (2 or 1 shards) OR Cauchy-Schwarz lm_head! */
static void n5_compute_lm_head_b1(n5_model_t *m, const float *x) {
    double tl0 = n5_now_s();
    if (m->lm_cs.loaded) {
        n5_compute_lm_head_cs_ex(m, x, m->logits, 0);
        m->logits_ptr = m->logits;
        m->t_lm_head += n5_now_s() - tl0;
        return;
    }
#ifdef N5_HAS_NPU
    if (m->npu.enabled && m->lm_head_va[0] && m->lm_head_n_npu >= 2) {
        int ns = m->lm_head_n_npu;
        if (ns < 4) {
            int npu_rows = ns * 65536;
            if (n5_npu_lm_head_start(&m->npu, m->lm_head_va, ns, 1, x) == 0) {
                /* Compute remaining rows on 6 Oryon cores concurrently while Hexagon runs shards 0..ns-1! */
                n5_q4_gemv_range(m, &m->lm_head, x, m->logits + npu_rows, npu_rows, N5_VOCAB);
                q4_npu_resp_t resp;
                if (n5_npu_dq_read_fast(&m->npu, &resp) == 0 && resp.status == 0) {
                    memcpy(m->logits, m->npu.io_buf + Q4_NPU_IO_Y_OFF, (size_t)npu_rows * sizeof(float));
                    m->logits_ptr = m->logits;
                    m->t_lm_head += n5_now_s() - tl0;
                    return;
                }
            }
        } else {
            float *zc = NULL;
            if (n5_npu_lm_head_b1(&m->npu, m->lm_head_va, 4, x, &zc) == 0 && zc) {
                m->logits_ptr = zc;
                m->t_lm_head += n5_now_s() - tl0;
                return;
            }
        }
    }
#endif
    n5_q4_gemv(m, &m->lm_head, x, m->logits);
    m->logits_ptr = m->logits;
    m->t_lm_head += n5_now_s() - tl0;
}

static void n5_q4_gemm(n5_model_t *m, const n5_q4_t *mat, int B, const float *X, float *Y) {
    if (B == 1) { n5_q4_gemv(m, mat, X, Y); return; }
#ifdef N5_HAS_NPU
    if (m->npu.enabled && mat->tile32_va) {
        if (n5_npu_q4_gemm(&m->npu, mat->tile32_va, mat->M, mat->K, B, X, Y) == 0) return;
    }
#endif
    for (int b = 0; b < B; b++) {
        n5_q4_gemv_range(m, mat, X + (size_t)b * mat->K, Y + (size_t)b * mat->M, 0, mat->M);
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
    const uint16_t *w2_wrs = (m->exp_fmt == N5_EXP_FMT_Q233_5L)
        ? (const uint16_t *)(slice0 + N5K_Q233_SLICE_BYTES + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES) : NULL;
    n5_w1_job_t w1j = { slice0, w2_wrs, z_in, zq, h_out, nz_idx, 0, 0 };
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

/* Row-Parallel Multi-Token B=2..4 single expert: reads W1 ONCE for up to 4 tokens across all cores! */
static void n5_run_expert_multi_parallel(n5_model_t *m, const uint8_t *eb, int ntok,
                                         const float *const z_f32[4], const n5_zquant_t *const zq[4],
                                         const float route_w[4], float *const z_acc_dst[4]) {
    if (ntok <= 0) return;
    if (ntok == 1) {
        int nnz = 0;
        n5_run_expert_w1(m, eb, z_f32[0], zq[0], m->sc->exp_h, m->sc->exp_nz, &nnz);
        n5_run_expert_w2(m, eb + m->slice_bytes, m->sc->exp_h, m->sc->exp_nz, nnz, route_w[0], z_acc_dst[0]);
        return;
    }
    n5_w1_multi_job_t mj;
    memset(&mj, 0, sizeof(mj));
    mj.eb = eb; mj.is_q233 = (m->exp_fmt == N5_EXP_FMT_Q233_5L); mj.ntok = ntok;
    for (int t = 0; t < ntok; t++) { mj.z_f32[t] = z_f32[t]; mj.zq[t] = zq[t]; }
    mj.h_out = m->sc->exp_h_multi;
    mj.nz_out = m->sc->exp_nz_multi;
    n5_pool_run(&m->pool, n5_w1_multi_worker, &mj);
    for (int t = 0; t < ntok; t++) {
        int nnz = atomic_load_explicit(&mj.nz_cnt[t], memory_order_relaxed);
        m->tot_w2_nz += (uint64_t)nnz;
        m->tot_w2_calls++;
        if (nnz > 0) n5_run_expert_w2(m, eb + m->slice_bytes, m->sc->exp_h_multi[t], m->sc->exp_nz_multi[t], nnz, route_w[t], z_acc_dst[t]);
    }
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
        /* 216 MiB chunks match 8 x 216 = 1728 MiB vs 1707.75 MiB dense total (~20 MiB slack vs 308 MiB!) */
        dst->tile32_va = n5_npu_stage_tile32_rows(&m->npu, (const uint8_t *)dst->w, dst->s, dst->b, M, K, 216);
    }
#else
    (void)stage_npu;
#endif
}

static inline void n5_advise_q4_dontneed(const n5_model_t *m, const n5_q4_t *q, int row0, int row1) {
    if (!q || !q->w || !q->s || !q->b || row1 <= row0) return;
    size_t nr = (size_t)(row1 - row0);
    size_t ng = (size_t)(q->K >> 6);
    n5_mmap_dontneed_range(&m->dense_map, (const uint8_t *)q->w + (size_t)row0 * (size_t)(q->K >> 1), nr * (size_t)(q->K >> 1));
    n5_mmap_dontneed_range(&m->dense_map, q->s + (size_t)row0 * ng, nr * ng * 2u);
    n5_mmap_dontneed_range(&m->dense_map, q->b + (size_t)row0 * ng, nr * ng * 2u);
}

static void n5_load_q8(n5_model_t *m, n5_q8_t *dst, const char *prefix, int M, int K, int *err_flag) {
    char n1[96], n2[96];
    snprintf(n1, sizeof(n1), "%s.w", prefix);
    snprintf(n2, sizeof(n2), "%s.s", prefix);
    dst->w = (const int8_t *)n5_find_tensor(m, n1, err_flag);
    dst->s = (const uint16_t *)n5_find_tensor(m, n2, err_flag);
    dst->M = M; dst->K = K;
}

static inline n5_dsa_page_t *n5_dsa_ensure_page(n5_model_t *m, int d, int pos) {
    int pi = pos >> N5K_KV_PAGE_SHIFT;
    if (pi < 0 || pi >= m->max_kv_pages) return NULL;
    n5_dsa_page_t *pg = m->dsa_pages[d][pi];
    if (!pg) {
        pg = (n5_dsa_page_t *)calloc(1, sizeof(n5_dsa_page_t));
        m->dsa_pages[d][pi] = pg;
    }
    return pg;
}

static void n5_dsa_free_pages(n5_model_t *m) {
    for (int d = 0; d < N5_N_DSA; d++) {
        for (int p = 0; p < N5_MAX_KV_PAGES; p++) {
            if (m->dsa_pages[d][p]) {
                free(m->dsa_pages[d][p]);
                m->dsa_pages[d][p] = NULL;
            }
        }
    }
}

static inline uint64_t n5_new_kv_gen_id(uint64_t prev) {
    uint64_t g = (prev * 6364136223846793005ULL + 1442695040888963407ULL) ^ (uint64_t)(n5_now_s() * 1e6);
    return g ? g : 0x5A5A12349876CDEFULL;
}

static void n5_state_reset(n5_model_t *m) {
    if (!m) return;
    m->pos = 0;
    m->kv_gen_id = n5_new_kv_gen_id(m->kv_gen_id);
    m->kv_synced_pos = 0;
    m->kv_synced_path[0] = 0;
    m->gdp_active_bank_mask = 0u;
    if (m->gdp_conv_state) memset(m->gdp_conv_state, 0, (size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM * sizeof(float));
    if (m->gdp_S) memset(m->gdp_S, 0, (size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM * sizeof(float));
    n5_gdp_mark_cpu_dirty(m);
    n5_dsa_free_pages(m);
}

#define N5PC_MAGIC 0x4350354Eu /* "N5PC" */
#define N5PC_VER_V2 2u         /* v2: Inline Paged Q8 DSA KV/Idx */
#define N5PC_VER    3u         /* v3 (Dalga 2B): Append-Only .n5kv sidecar (500x less UFS writes on long chats!) */
#define N5KV_MAGIC 0x564B354Eu /* "N5KV" */
#define N5CART_MAGIC 0x54524335u /* "5CRT" — NoPE DSA KV Cartridge */

/* Packed per-token DSA record across all 8 layers = 8 * (256+4+256+4+128+4) = 5,216 bytes/tok */
typedef struct {
    int8_t k[N5_DSA_HD];
    float  k_sc;
    int8_t v[N5_DSA_HD];
    float  v_sc;
    int8_t ik[N5_IDX_HD];
    float  ik_sc;
} n5_kv_tok_layer_t;

typedef struct {
    uint32_t magic;
    uint32_t ver;
    uint64_t gen_id;
    uint32_t n_toks;
    uint32_t pad;
} n5_kv_hdr_t;

static int n5_kv_append_sync(n5_model_t *m, const char *kv_path) {
    if (m->pos <= 0) { remove(kv_path); m->kv_synced_pos = 0; m->kv_synced_path[0] = 0; return 0; }
    int existing_pos = 0;
    int can_append = 0;
    uint32_t old_file_ntoks = 0;
    const long rec_bytes = (long)(N5_N_DSA * sizeof(n5_kv_tok_layer_t));
    if (m->kv_gen_id != 0ULL && m->kv_synced_pos > 0 && strcmp(m->kv_synced_path, kv_path) == 0) {
        FILE *fr = fopen(kv_path, "rb");
        if (fr) {
            n5_kv_hdr_t kh;
            if (fread(&kh, sizeof(kh), 1, fr) == 1 &&
                kh.magic == N5KV_MAGIC && kh.ver == 1u &&
                kh.gen_id == m->kv_gen_id) {
                int safe_pos = ((int)kh.n_toks < m->kv_synced_pos) ? (int)kh.n_toks : m->kv_synced_pos;
                if (safe_pos > m->pos) safe_pos = m->pos;
                fseek(fr, 0, SEEK_END);
                long fsz = ftell(fr);
                long want_sz = (long)sizeof(kh) + (long)safe_pos * rec_bytes;
                if (safe_pos >= 0 && fsz >= want_sz) {
                    existing_pos = safe_pos;
                    old_file_ntoks = kh.n_toks;
                    can_append = 1;
                }
            }
            fclose(fr);
        }
    }
    FILE *f = fopen(kv_path, can_append ? "r+b" : "wb");
    if (!f) return -1;
    n5_kv_hdr_t kh = { N5KV_MAGIC, 1u, m->kv_gen_id, (uint32_t)m->pos, 0u };
    if (!can_append) {
        existing_pos = 0;
        if (fwrite(&kh, sizeof(kh), 1, f) != 1) { fclose(f); return -2; }
    } else {
        long seek_off = (long)sizeof(kh) + (long)existing_pos * rec_bytes;
        if (fseek(f, seek_off, SEEK_SET) != 0) { fclose(f); return -2; }
    }
    n5_kv_tok_layer_t rec[N5_N_DSA];
    for (int t = existing_pos; t < m->pos; t++) {
        int pi = t >> N5K_KV_PAGE_SHIFT, lt = t & N5K_KV_PAGE_MASK;
        for (int d = 0; d < N5_N_DSA; d++) {
            const n5_dsa_page_t *pg = m->dsa_pages[d][pi];
            if (!pg) { fclose(f); return -3; }
            memcpy(rec[d].k,  pg->k[lt],  N5_DSA_HD); rec[d].k_sc  = pg->k_sc[lt];
            memcpy(rec[d].v,  pg->v[lt],  N5_DSA_HD); rec[d].v_sc  = pg->v_sc[lt];
            memcpy(rec[d].ik, pg->ik[lt], N5_IDX_HD); rec[d].ik_sc = pg->ik_sc[lt];
        }
        if (fwrite(rec, sizeof(rec), 1, f) != 1) { fclose(f); return -4; }
    }
    /* Commit updated n_toks header */
    if (fseek(f, 0, SEEK_SET) != 0 || fwrite(&kh, sizeof(kh), 1, f) != 1) { fclose(f); return -5; }
    int err = ferror(f) || fflush(f) != 0;
#ifndef _WIN32
    if (!err && can_append && (int)old_file_ntoks > m->pos) {
        off_t final_sz = (off_t)((long)sizeof(kh) + (long)m->pos * rec_bytes);
        if (ftruncate(fileno(f), final_sz) != 0) err = 1;
    }
    if (!err) fsync(fileno(f));
#else
    (void)old_file_ntoks;
#endif
    fclose(f);
    if (!err) {
        m->kv_synced_pos = m->pos;
        snprintf(m->kv_synced_path, sizeof(m->kv_synced_path), "%s", kv_path);
    }
    return err ? -6 : 0;
}

static int n5_state_save_ex(n5_model_t *m, const char *path, const int32_t *sam_hist, int sam_len) {
    /* Dalga 4: Sync CDSP-resident Fused GDP state back to Host before writing .n5pc! */
    n5_gdp_sync_to_cpu(m);
    char kv_path[600];
    snprintf(kv_path, sizeof(kv_path), "%s.kv", path);
    int use_v3 = (m->kv_gen_id != 0ULL && n5_kv_append_sync(m, kv_path) == 0);

    char tmp[600];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    if (!sam_hist || sam_len < 0) sam_len = 0;
    if (sam_len > 8192) { sam_hist += (sam_len - 8192); sam_len = 8192; }
    uint32_t hdr[10] = {
        N5PC_MAGIC, use_v3 ? N5PC_VER : N5PC_VER_V2, (uint32_t)m->pos, (uint32_t)m->max_seq,
        (uint32_t)sam_len, m->state_effort_code, m->state_model_fp, 0u,
        (uint32_t)(m->kv_gen_id & 0xFFFFFFFFu), (uint32_t)(m->kv_gen_id >> 32)
    };
    fwrite(hdr, 4, use_v3 ? 10 : 8, f);
    for (int g = 0; g < N5_N_GDP; g++) {
        fwrite(n5_gdp_layer_s_host(m, g), sizeof(float), (size_t)N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM, f);
    }
    for (int g = 0; g < N5_N_GDP; g++) {
        fwrite(n5_gdp_layer_conv_host(m, g), sizeof(float), (size_t)3u * N5_GDP_QKV_DIM, f);
    }
    if (!use_v3 && m->pos > 0) {
        int n_pages = (m->pos + N5K_KV_PAGE_TOKS - 1) >> N5K_KV_PAGE_SHIFT;
        for (int d = 0; d < N5_N_DSA; d++) {
            for (int pi = 0; pi < n_pages; pi++) {
                int cnt = (pi == n_pages - 1) ? (m->pos - pi * N5K_KV_PAGE_TOKS) : N5K_KV_PAGE_TOKS;
                const n5_dsa_page_t *pg = m->dsa_pages[d][pi];
                if (!pg) { fclose(f); remove(tmp); return -4; }
                fwrite(pg->k,     1, (size_t)cnt * N5_DSA_HD, f);
                fwrite(pg->k_sc,  4, (size_t)cnt, f);
                fwrite(pg->v,     1, (size_t)cnt * N5_DSA_HD, f);
                fwrite(pg->v_sc,  4, (size_t)cnt, f);
                fwrite(pg->ik,    1, (size_t)cnt * N5_IDX_HD, f);
                fwrite(pg->ik_sc, 4, (size_t)cnt, f);
            }
        }
    }
    if (sam_len > 0) fwrite(sam_hist, sizeof(int32_t), (size_t)sam_len, f);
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

static int n5_state_load_ex(n5_model_t *m, const char *path, int32_t *sam_out, int sam_cap, int *out_sam_len) {
    if (out_sam_len) *out_sam_len = 0;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    uint32_t hdr[10] = {0};
    if (fread(hdr, 4, 8, f) != 8 || hdr[0] != N5PC_MAGIC ||
        (hdr[1] != N5PC_VER_V2 && hdr[1] != N5PC_VER) || hdr[2] > (uint32_t)m->max_seq) {
        fclose(f); return -2;
    }
    int is_v3 = (hdr[1] == N5PC_VER);
    uint64_t kv_gen = 0ULL;
    if (is_v3) {
        if (fread(hdr + 8, 4, 2, f) != 2) { fclose(f); return -2; }
        kv_gen = (uint64_t)hdr[8] | ((uint64_t)hdr[9] << 32);
    }
    if (m->state_model_fp != 0u && hdr[6] != 0u && hdr[6] != m->state_model_fp) {
        fclose(f); return -2;
    }
    int pos = (int)hdr[2];
    int sam_len = (int)hdr[4];
    size_t s_cnt = (size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM;
    size_t c_cnt = (size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM;
    m->gdp_active_bank_mask = 0u;
    if (fread(m->gdp_S, sizeof(float), s_cnt, f) != s_cnt ||
        fread(m->gdp_conv_state, sizeof(float), c_cnt, f) != c_cnt) {
        n5_state_reset(m);
        fclose(f); return -3;
    }
    n5_gdp_mark_cpu_dirty(m);
    n5_dsa_free_pages(m);
    char loaded_kv_path[600] = {0};
    if (pos > 0) {
        if (is_v3) {
            /* Resolve companion .kv file (also supports .prev.n5pc sharing the live session's .kv log!) */
            char kv_path[600];
            snprintf(kv_path, sizeof(kv_path), "%s.kv", path);
            FILE *kf = fopen(kv_path, "rb");
            if (!kf) {
                /* If loading <base>.prev.n5pc, check <base>.n5pc.kv (same kv_gen_id!) */
                const char *pv = strstr(path, ".prev.n5pc");
                if (pv) {
                    size_t pref = (size_t)(pv - path);
                    if (pref + 16 < sizeof(kv_path)) {
                        memcpy(kv_path, path, pref);
                        strcpy(kv_path + pref, ".n5pc.kv");
                        kf = fopen(kv_path, "rb");
                    }
                }
            }
            n5_kv_hdr_t kh;
            if (!kf || fread(&kh, sizeof(kh), 1, kf) != 1 ||
                kh.magic != N5KV_MAGIC || kh.ver != 1u || kh.gen_id != kv_gen || (int)kh.n_toks < pos) {
                if (kf) fclose(kf);
                n5_state_reset(m);
                fclose(f);
                return -4;
            }
            n5_kv_tok_layer_t rec[N5_N_DSA];
            for (int t = 0; t < pos; t++) {
                if (fread(rec, sizeof(rec), 1, kf) != 1) {
                    fclose(kf); n5_state_reset(m); fclose(f); return -4;
                }
                int lt = t & N5K_KV_PAGE_MASK;
                for (int d = 0; d < N5_N_DSA; d++) {
                    n5_dsa_page_t *pg = n5_dsa_ensure_page(m, d, t);
                    if (!pg) { fclose(kf); n5_state_reset(m); fclose(f); return -4; }
                    memcpy(pg->k[lt],  rec[d].k,  N5_DSA_HD); pg->k_sc[lt]  = rec[d].k_sc;
                    memcpy(pg->v[lt],  rec[d].v,  N5_DSA_HD); pg->v_sc[lt]  = rec[d].v_sc;
                    memcpy(pg->ik[lt], rec[d].ik, N5_IDX_HD); pg->ik_sc[lt] = rec[d].ik_sc;
                }
            }
            fclose(kf);
            snprintf(loaded_kv_path, sizeof(loaded_kv_path), "%s", kv_path);
        } else {
            int n_pages = (pos + N5K_KV_PAGE_TOKS - 1) >> N5K_KV_PAGE_SHIFT;
            for (int d = 0; d < N5_N_DSA; d++) {
                for (int pi = 0; pi < n_pages; pi++) {
                    int cnt = (pi == n_pages - 1) ? (pos - pi * N5K_KV_PAGE_TOKS) : N5K_KV_PAGE_TOKS;
                    n5_dsa_page_t *pg = n5_dsa_ensure_page(m, d, pi * N5K_KV_PAGE_TOKS);
                    if (!pg ||
                        fread(pg->k,     1, (size_t)cnt * N5_DSA_HD, f) != (size_t)cnt * N5_DSA_HD ||
                        fread(pg->k_sc,  4, (size_t)cnt, f)             != (size_t)cnt ||
                        fread(pg->v,     1, (size_t)cnt * N5_DSA_HD, f) != (size_t)cnt * N5_DSA_HD ||
                        fread(pg->v_sc,  4, (size_t)cnt, f)             != (size_t)cnt ||
                        fread(pg->ik,    1, (size_t)cnt * N5_IDX_HD, f) != (size_t)cnt * N5_IDX_HD ||
                        fread(pg->ik_sc, 4, (size_t)cnt, f)             != (size_t)cnt) {
                        n5_state_reset(m);
                        fclose(f);
                        return -4;
                    }
                }
            }
        }
    }
    if (sam_len > 0 && sam_out && sam_cap > 0) {
        int want = sam_len < sam_cap ? sam_len : sam_cap;
        if (fread(sam_out, sizeof(int32_t), (size_t)want, f) == (size_t)want && out_sam_len) {
            *out_sam_len = want;
        }
    }
    fclose(f);
    m->pos = pos;
    m->state_effort_code = hdr[5];
    m->kv_gen_id = is_v3 ? kv_gen : n5_new_kv_gen_id(m->kv_gen_id);
    if (is_v3 && loaded_kv_path[0]) {
        m->kv_synced_pos = pos;
        snprintf(m->kv_synced_path, sizeof(m->kv_synced_path), "%s", loaded_kv_path);
    } else {
        m->kv_synced_pos = 0;
        m->kv_synced_path[0] = 0;
    }
    return 0;
}

/* Dalga 2B: NoPE DSA KV Cartridge Save/Mount (.n5cart) — instant <30ms plug-in of precomputed legal/doc memory!
 * Because Mistral 5 Nano's 8 DSA layers are NoPE (position-invariant), saved K/V/IK entries mount at ANY m->pos! */
static int n5_cartridge_save(const n5_model_t *m, const char *path, int start_pos, int n_toks) {
    if (!m || !path || start_pos < 0 || n_toks <= 0 || start_pos + n_toks > m->pos) return -1;
    FILE *f = fopen(path, "wb");
    if (!f) return -2;
    uint32_t hdr[4] = { N5CART_MAGIC, 1u, (uint32_t)n_toks, m->state_model_fp };
    if (fwrite(hdr, 4, 4, f) != 4) { fclose(f); return -3; }
    n5_kv_tok_layer_t rec[N5_N_DSA];
    for (int i = 0; i < n_toks; i++) {
        int t = start_pos + i;
        int pi = t >> N5K_KV_PAGE_SHIFT, lt = t & N5K_KV_PAGE_MASK;
        for (int d = 0; d < N5_N_DSA; d++) {
            const n5_dsa_page_t *pg = m->dsa_pages[d][pi];
            if (!pg) { fclose(f); return -4; }
            memcpy(rec[d].k,  pg->k[lt],  N5_DSA_HD); rec[d].k_sc  = pg->k_sc[lt];
            memcpy(rec[d].v,  pg->v[lt],  N5_DSA_HD); rec[d].v_sc  = pg->v_sc[lt];
            memcpy(rec[d].ik, pg->ik[lt], N5_IDX_HD); rec[d].ik_sc = pg->ik_sc[lt];
        }
        if (fwrite(rec, sizeof(rec), 1, f) != 1) { fclose(f); return -5; }
    }
    fclose(f);
    return 0;
}

static int n5_cartridge_mount(n5_model_t *m, const char *path) {
    if (!m || !path) return -1;
    FILE *f = fopen(path, "rb");
    if (!f) return -2;
    uint32_t hdr[4] = {0};
    if (fread(hdr, 4, 4, f) != 4 || hdr[0] != N5CART_MAGIC || hdr[1] != 1u) { fclose(f); return -3; }
    if (m->state_model_fp != 0u && hdr[3] != 0u && hdr[3] != m->state_model_fp) { fclose(f); return -3; }
    int n_toks = (int)hdr[2];
    if (n_toks <= 0 || m->pos + n_toks >= m->max_seq) { fclose(f); return -4; }
    n5_kv_tok_layer_t rec[N5_N_DSA];
    for (int i = 0; i < n_toks; i++) {
        if (fread(rec, sizeof(rec), 1, f) != 1) { fclose(f); return -5; }
        int t = m->pos + i;
        int lt = t & N5K_KV_PAGE_MASK;
        for (int d = 0; d < N5_N_DSA; d++) {
            n5_dsa_page_t *pg = n5_dsa_ensure_page(m, d, t);
            if (!pg) { fclose(f); return -6; }
            memcpy(pg->k[lt],  rec[d].k,  N5_DSA_HD); pg->k_sc[lt]  = rec[d].k_sc;
            memcpy(pg->v[lt],  rec[d].v,  N5_DSA_HD); pg->v_sc[lt]  = rec[d].v_sc;
            memcpy(pg->ik[lt], rec[d].ik, N5_IDX_HD); pg->ik_sc[lt] = rec[d].ik_sc;
        }
    }
    fclose(f);
    m->pos += n_toks;
    return n_toks;
}

static inline int n5_state_save(n5_model_t *m, const char *path) { return n5_state_save_ex(m, path, NULL, 0); }
static inline int n5_state_load(n5_model_t *m, const char *path) { return n5_state_load_ex(m, path, NULL, 0, NULL); }

/* Rewind helper: truncate <n5_path>.kv to match <prev_path>'s pos so even unloaded rewinds stay exact! */
static int n5_state_rewind_kv_sidecar(const char *prev_path, const char *live_path, int *out_pos) {
    if (out_pos) *out_pos = 0;
    FILE *pf = fopen(prev_path, "rb");
    if (!pf) return -1;
    uint32_t hdr[10] = {0};
    int ok = (fread(hdr, 4, 8, pf) == 8 && hdr[0] == N5PC_MAGIC &&
              (hdr[1] == N5PC_VER_V2 || hdr[1] == N5PC_VER));
    int is_v3 = (ok && hdr[1] == N5PC_VER);
    uint64_t kv_gen = 0ULL;
    if (is_v3) {
        if (fread(hdr + 8, 4, 2, pf) != 2) ok = 0;
        else kv_gen = (uint64_t)hdr[8] | ((uint64_t)hdr[9] << 32);
    }
    fclose(pf);
    if (!ok) return -2;
    int prev_pos = (int)hdr[2];
    if (out_pos) *out_pos = prev_pos;
    if (!is_v3) return 0;
    char kv_path[600];
    snprintf(kv_path, sizeof(kv_path), "%s.kv", live_path);
    FILE *kf = fopen(kv_path, "r+b");
    if (!kf) return -3;
    n5_kv_hdr_t kh;
    if (fread(&kh, sizeof(kh), 1, kf) != 1 || kh.magic != N5KV_MAGIC || kh.ver != 1u ||
        kh.gen_id != kv_gen || (int)kh.n_toks < prev_pos) {
        fclose(kf);
        return -4;
    }
    if ((int)kh.n_toks > prev_pos) {
        kh.n_toks = (uint32_t)prev_pos;
        if (fseek(kf, 0, SEEK_SET) != 0 || fwrite(&kh, sizeof(kh), 1, kf) != 1 || fflush(kf) != 0) {
            fclose(kf);
            return -5;
        }
#ifndef _WIN32
        off_t sz = (off_t)((long)sizeof(kh) + (long)prev_pos * (long)(N5_N_DSA * sizeof(n5_kv_tok_layer_t)));
        (void)ftruncate(fileno(kf), sz);
        fsync(fileno(kf));
#endif
    }
    fclose(kf);
    return 0;
}

static void n5_model_free(n5_model_t *m) {
    if (!m) return;
    if (m->iopool.exp_file) n5_iopool_destroy(&m->iopool);
    if (m->pool.nt > 0) n5_pool_destroy(&m->pool);
    n5_ecache_free(&m->ecache);
    if (!m->cold_la_ion) {
        for (int i = 0; i < N5_TOP_K; i++) n5_aligned_free(m->cold_ptrs[i]);
        for (int i = 0; i < N5_LA_TOTAL; i++) n5_aligned_free(m->la_ptrs[i]);
    }
    free(m->prefill_h_ring);
    if (m->sc) {
        free(m->sc->idx_ents); free(m->sc->samp_ids); free(m->sc->samp_probs);
        free(m->sc);
    }
    free(m->parity_streams);
    n5_dsa_free_pages(m);
    free(m->logits);
    if (!m->gdp_ion_ok) {
        free(m->gdp_S); free(m->gdp_conv_state);
        free(m->gdp_S_alt); free(m->gdp_conv_alt);
    }
    free(m->dents);
    free(m->sparse_dents);
    for (int i = 0; i < N5_N_BLOCKS; i++) {
        free((void *)m->blocks[i].gate_q8.w);
        free((void *)m->blocks[i].gate_q8.s);
        free((void *)m->blocks[i].gate_q4.w);
        free((void *)m->blocks[i].gate_q4.s);
        free((void *)m->blocks[i].gate_q4.b);
    }
#ifdef N5_HAS_NPU
    n5_npu_shutdown(&m->npu);
#endif
    n5_mmap_close(&m->lm_cs.map);
    n5_mmap_close(&m->sparse_map);
    n5_mmap_close(&m->dense_map);
    n5_file_close(&m->exp_file);
    n5_file_close(&m->embed_file);
    n5_tok_free(&m->tok);
    memset(m, 0, sizeof(*m));
}

static const void *n5_find_sparse_tensor(const n5_model_t *m, const char *name) {
    if (!m->sparse_map.is_open || !m->sparse_dents) return NULL;
    for (uint32_t i = 0; i < m->n_sparse_dents; i++) {
        if (strcmp(m->sparse_dents[i].name, name) == 0) return m->sparse_map.base + m->sparse_dents[i].off;
    }
    return NULL;
}

static int n5_load_sparse_q4(n5_model_t *m, n5_q4_t *dst, const char *prefix, int M_col, int K_out) {
    char n1[96], n2[96], n3[96];
    snprintf(n1, sizeof(n1), "%s.w", prefix);
    snprintf(n2, sizeof(n2), "%s.s", prefix);
    snprintf(n3, sizeof(n3), "%s.b", prefix);
    const uint32_t *w = (const uint32_t *)n5_find_sparse_tensor(m, n1);
    const uint16_t *s = (const uint16_t *)n5_find_sparse_tensor(m, n2);
    const uint16_t *b = (const uint16_t *)n5_find_sparse_tensor(m, n3);
    if (!w || !s || !b) return -1;
    dst->w = w; dst->s = s; dst->b = b; dst->M = M_col; dst->K = K_out; dst->tile32_va = 0;
    return 0;
}

static int n5_lm_cs_load(n5_lm_cs_t *cs, const char *path) {
    memset(cs, 0, sizeof(*cs));
    if (n5_mmap_open(&cs->map, path) != 0) return -1;
    if (cs->map.size < 64 || memcmp(cs->map.base, "N5LMCS01", 8) != 0) {
        n5_mmap_close(&cs->map); return -2;
    }
    uint32_t hdr[4];
    memcpy(hdr, cs->map.base + 8, 16);
    cs->n_hot = hdr[0]; cs->n_tail = hdr[1]; cs->n_clusters = hdr[2]; cs->dim = hdr[3];
    if (cs->dim != N5_DIM || cs->n_hot + cs->n_tail != N5_VOCAB || cs->n_clusters == 0 || cs->n_clusters > 2048u) {
        n5_mmap_close(&cs->map); return -3;
    }
    size_t pos = 64u;
    #define N5_CS_ALIGN(SZ_) do { pos = (pos + 63u) & ~63u; if (pos + (SZ_) > cs->map.size) { n5_mmap_close(&cs->map); return -4; } } while (0)
    size_t sz_mu  = (size_t)cs->n_clusters * (size_t)cs->dim * 2u;
    N5_CS_ALIGN(sz_mu);  cs->mu_bf16 = (const uint16_t *)(cs->map.base + pos); pos += sz_mu;
    size_t sz_rad = (size_t)cs->n_clusters * 4u;
    N5_CS_ALIGN(sz_rad); cs->radii   = (const float    *)(cs->map.base + pos); pos += sz_rad;
    size_t sz_off = (size_t)(cs->n_clusters + 1u) * 4u;
    N5_CS_ALIGN(sz_off); cs->offs    = (const uint32_t *)(cs->map.base + pos); pos += sz_off;
    size_t sz_tid = (size_t)cs->n_tail * 4u;
    N5_CS_ALIGN(sz_tid); cs->tok_ids = (const int32_t  *)(cs->map.base + pos); pos += sz_tid;
    size_t sz_wq  = (size_t)cs->n_tail * (size_t)(cs->dim >> 1);
    N5_CS_ALIGN(sz_wq);  cs->wq_bytes = (const uint8_t *)(cs->map.base + pos); pos += sz_wq;
    size_t sz_sb  = (size_t)cs->n_tail * (size_t)(cs->dim >> 6) * 2u;
    N5_CS_ALIGN(sz_sb);  cs->sb      = (const uint16_t *)(cs->map.base + pos); pos += sz_sb;
    N5_CS_ALIGN(sz_sb);  cs->bb      = (const uint16_t *)(cs->map.base + pos); pos += sz_sb;
    #undef N5_CS_ALIGN
    cs->loaded = 1;
    return 0;
}

static int n5_model_load(n5_model_t *m, const char *dir, const char *exp_override,
                         int nthreads, int cache_mb, int max_seq, int use_npu, const char *skel_dir) {
    n5_init_lut5();
    int keep_no_sp   = m->disable_sparse_w2;
    int keep_no_cs   = m->disable_lm_cs;
    int keep_no_gdp  = m->disable_fused_gdp;
    int keep_no_self = m->disable_self_spec;
    memset(m, 0, sizeof(*m));
    m->disable_sparse_w2 = keep_no_sp;
    m->disable_lm_cs     = keep_no_cs;
    m->disable_fused_gdp = keep_no_gdp;
    m->disable_self_spec = keep_no_self;
    {
        const char *env_nogdp = getenv("N5_NO_FUSED_GDP");
        if (env_nogdp && atoi(env_nogdp) != 0) m->disable_fused_gdp = 1;
        const char *env_noself = getenv("N5_NO_SELF_SPEC");
        if (env_noself && atoi(env_noself) != 0) m->disable_self_spec = 1;
        const char *env_pchk = getenv("N5_PARITY_CHK");
        if (env_pchk && atoi(env_pchk) != 0) m->gdp_parity_chk = 1;
        const char *env_nomoe = getenv("N5_NO_NPU_MOE");
        if (env_nomoe && atoi(env_nomoe) != 0) m->no_npu_moe = 1;
    }
    snprintf(m->dir_path, sizeof(m->dir_path), "%s", dir);
    m->cs_margin = 6.0f;
    m->max_seq = max_seq > 0 ? max_seq : 4096;
    if (m->max_seq > N5_MAX_KV_PAGES * N5K_KV_PAGE_TOKS) m->max_seq = N5_MAX_KV_PAGES * N5K_KV_PAGE_TOKS;
    m->max_kv_pages = (m->max_seq + N5K_KV_PAGE_TOKS - 1) >> N5K_KV_PAGE_SHIFT;
    m->rng = 0x9e3779b97f4a7c15ULL;
    m->kv_gen_id = 0xA5A55A5A12345678ULL ^ (uint64_t)(n5_now_s() * 1e6);
    m->prefill_chunk = 96;

    char p_tok[512], p_emb[512], p_den[512], p_exp[512];
    n5_resolve_asset(dir, "nemo5_tok.bin", p_tok, sizeof(p_tok));
    n5_resolve_asset(dir, "nemo5_embed_bf16.bin", p_emb, sizeof(p_emb));
    snprintf(p_den, sizeof(p_den), "%s/nemo5_dense_q4.bin", dir); /* local mandatory: no fallback */
    if (exp_override && exp_override[0]) {
        snprintf(p_exp, sizeof(p_exp), "%s", exp_override);
    } else {
        n5_resolve_asset(dir, "nemo5_experts.bin", p_exp, sizeof(p_exp));
        if (!n5_file_readable(p_exp))
            n5_resolve_asset(dir, "nemo5_experts_q233.bin", p_exp, sizeof(p_exp));
    }

    if (n5_tok_load(&m->tok, p_tok) != 0) goto fail;
    if (n5_file_open(&m->embed_file, p_emb, 0) != 0) { perror("open embed"); goto fail; }
    if (m->embed_file.size < (uint64_t)N5_VOCAB * (uint64_t)N5_DIM * 2ULL) {
        fprintf(stderr, "[N5] Truncated embed file (%llu bytes)\n", (unsigned long long)m->embed_file.size);
        goto fail;
    }
    if (n5_file_open(&m->exp_file, p_exp, 1) != 0) { perror("open experts"); goto fail; }
    if (n5_mmap_open(&m->dense_map, p_den) != 0) { perror("mmap dense"); goto fail; }

    /* Dalga 1A: Auto-detect optional Column-Sparse Q4_g64 W2 sidecar (frees 262.5 MiB ION RAM!) */
    if (!m->disable_sparse_w2) {
        char p_sp[512];
        n5_resolve_asset(dir, "nemo5_sparse_w2.bin", p_sp, sizeof(p_sp));
        if (n5_mmap_open(&m->sparse_map, p_sp) == 0) {
            if (m->sparse_map.size >= 16 && memcmp(m->sparse_map.base, "Q4DENSE1", 8) == 0) {
                uint32_t scnt = 0;
                memcpy(&scnt, m->sparse_map.base + 8, 4);
                if (scnt > 0 && scnt <= 4096u && 16ULL + (uint64_t)scnt * 112ULL <= (uint64_t)m->sparse_map.size) {
                    m->sparse_dents = (n5_dent_t *)malloc((size_t)scnt * sizeof(n5_dent_t));
                    if (m->sparse_dents) {
                        const uint8_t *stp = m->sparse_map.base + 16;
                        int ok_sp = 1;
                        for (uint32_t i = 0; i < scnt; i++) {
                            memcpy(m->sparse_dents[i].name, stp, 96); m->sparse_dents[i].name[95] = 0;
                            memcpy(&m->sparse_dents[i].off,  stp + 96, 8);
                            memcpy(&m->sparse_dents[i].size, stp + 104, 8);
                            if (m->sparse_dents[i].off > (uint64_t)m->sparse_map.size ||
                                m->sparse_dents[i].size > (uint64_t)m->sparse_map.size - m->sparse_dents[i].off) { ok_sp = 0; break; }
                            stp += 112;
                        }
                        if (ok_sp) { m->n_sparse_dents = scnt; m->has_sparse_w2 = 1; }
                    }
                }
            }
            if (!m->has_sparse_w2) { free(m->sparse_dents); m->sparse_dents = NULL; n5_mmap_close(&m->sparse_map); }
        }
    }

    /* Dalga 1B: Auto-detect optional Cauchy-Schwarz Hierarchical lm_head sidecar (frees 270 MiB ION RAM!) */
    if (!m->disable_lm_cs) {
        char p_cs[512];
        n5_resolve_asset(dir, "nemo5_lm_cs.bin", p_cs, sizeof(p_cs));
        if (n5_lm_cs_load(&m->lm_cs, p_cs) == 0) {
            fprintf(stderr, "[N5-CS] Loaded Cauchy-Schwarz lm_head sidecar: hot=%u tail=%u clusters=%u (0 B tail ION!)\n",
                    m->lm_cs.n_hot, m->lm_cs.n_tail, m->lm_cs.n_clusters);
        }
    }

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
            int use_sp_ffn = 0;
            if (m->has_sparse_w2) {
                snprintf(k, sizeof(k), "b%d.ffn_w2_col", bi);
                if (n5_load_sparse_q4(m, &b->ffn_w2_col, k, N5_FFN_DIM, N5_DIM) == 0) use_sp_ffn = 1;
            }
            snprintf(k, sizeof(k), "b%d.ffn_w2a", bi);  n5_load_q4(m, &b->ffn_w2a, k, N5_DIM, 6144, use_sp_ffn ? 0 : 1, &miss_err);
            snprintf(k, sizeof(k), "b%d.ffn_w2b", bi);  n5_load_q4(m, &b->ffn_w2b, k, N5_DIM, 6144, use_sp_ffn ? 0 : 1, &miss_err);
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
            int use_sp_sh = 0;
            if (m->has_sparse_w2) {
                snprintf(k, sizeof(k), "b%d.sh_w2_col", bi);
                if (n5_load_sparse_q4(m, &b->sh_w2_col, k, N5_EXP_HIDDEN, N5_DIM) == 0) use_sp_sh = 1;
            }
            snprintf(k, sizeof(k), "b%d.sh_w2", bi);    n5_load_q4(m, &b->sh_w2, k, N5_DIM, N5_EXP_HIDDEN, use_sp_sh ? 0 : 1, &miss_err);
        }
        bi++;
    }

    m->final_r    = (const float *)n5_find_tensor(m, "final_r", &miss_err);
    m->final_norm = (const float *)n5_find_tensor(m, "final_norm", &miss_err);
    n5_load_q4(m, &m->lm_head, "lm_head", N5_VOCAB, N5_DIM, 0, &miss_err);
    if (miss_err) goto fail;

#ifdef N5_HAS_NPU
    /* Stage lm_head on NPU:
     *   - Dalga 1B (Cauchy-Schwarz): ONLY Hot Head 32,768 rows (54 MiB!) -> saves 270 MiB ION (+143 slots!)
     *   - Legacy fallback: 3 shards (324 MiB) + Shard 3 on CPU */
    if (m->npu.enabled && m->lm_head.w && m->lm_head.s && m->lm_head.b) {
        if (m->lm_cs.loaded) {
            m->lm_cs.hot_npu_va = n5_npu_stage_tile32_rows(&m->npu, (const uint8_t *)m->lm_head.w,
                                                           m->lm_head.s, m->lm_head.b,
                                                           (int)m->lm_cs.n_hot, N5_DIM, 64u);
            m->lm_head_n_npu = 0;
        } else {
#ifdef N5_HAS_ARM_DOT
            /* Balanced 2-Shard NPU (216 MiB = 1 exact ION chunk!) || 2-Shard CPU (216 MiB NEON vdotq)!
             * Saves 216 MiB ION vs 4-shard (108 MiB vs 3-shard = +57 slots!) AND balances Hexagon ~4.8ms || Oryon ~5.2ms! */
            int want_shards = 2;
#else
            int want_shards = 4;
#endif
            int all_ok = 1;
            for (int s = 0; s < want_shards; s++) {
                const uint8_t  *ws = (const uint8_t *)m->lm_head.w + (size_t)s * 65536u * (N5_DIM / 2u);
                const uint16_t *ss = m->lm_head.s + (size_t)s * 65536u * (N5_DIM / 64u);
                const uint16_t *bs = m->lm_head.b + (size_t)s * 65536u * (N5_DIM / 64u);
                size_t pref_mb = 216u;
                m->lm_head_va[s] = n5_npu_stage_tile32_rows(&m->npu, ws, ss, bs, 65536, N5_DIM, pref_mb);
                if (!m->lm_head_va[s]) all_ok = 0;
            }
            if (all_ok) {
                m->lm_head_n_npu = want_shards;
            } else {
                memset(m->lm_head_va, 0, sizeof(m->lm_head_va));
                m->lm_head_n_npu = 0;
            }
        }
        n5_npu_flush_all_chunks(&m->npu);
        /* Drop ~2.1 GiB of NPU-uploaded & sparse-offloaded dense_map page-cache pages BEFORE reading MemAvailable! */
        for (int b_i = 0; b_i < N5_N_BLOCKS; b_i++) {
            const n5_block_t *blk = &m->blocks[b_i];
            if (blk->mkind == 'M') {
                if (blk->gdp_qkvg.tile32_va) n5_advise_q4_dontneed(m, &blk->gdp_qkvg, 0, blk->gdp_qkvg.M);
                if (blk->gdp_wo.tile32_va)   n5_advise_q4_dontneed(m, &blk->gdp_wo,   0, blk->gdp_wo.M);
            } else {
                if (blk->dsa_qkv.tile32_va)  n5_advise_q4_dontneed(m, &blk->dsa_qkv,  0, blk->dsa_qkv.M);
                if (blk->dsa_wo.tile32_va)   n5_advise_q4_dontneed(m, &blk->dsa_wo,   0, blk->dsa_wo.M);
            }
            if (blk->fkind == '-') {
                if (blk->ffn_w1.tile32_va)   n5_advise_q4_dontneed(m, &blk->ffn_w1,   0, blk->ffn_w1.M);
                if (blk->ffn_w2a.tile32_va || blk->ffn_w2_col.w) n5_advise_q4_dontneed(m, &blk->ffn_w2a, 0, blk->ffn_w2a.M);
                if (blk->ffn_w2b.tile32_va || blk->ffn_w2_col.w) n5_advise_q4_dontneed(m, &blk->ffn_w2b, 0, blk->ffn_w2b.M);
            } else if (blk->fkind == 'E') {
                if (blk->sh_w1.tile32_va)    n5_advise_q4_dontneed(m, &blk->sh_w1,    0, blk->sh_w1.M);
                if (blk->sh_w2.tile32_va || blk->sh_w2_col.w)    n5_advise_q4_dontneed(m, &blk->sh_w2, 0, blk->sh_w2.M);
            }
        }
        if (m->lm_cs.loaded) {
            n5_advise_q4_dontneed(m, &m->lm_head, 0, N5_VOCAB);
        } else if (m->lm_head_n_npu > 0) {
            n5_advise_q4_dontneed(m, &m->lm_head, 0, m->lm_head_n_npu * 65536);
        }
        size_t tot_npu = 0, tot_used = 0;
        for (int i = 0; i < m->npu.n_chunks; i++) {
            tot_npu  += m->npu.chunks[i].size;
            tot_used += m->npu.chunk_used[i];
        }
        fprintf(stderr, "[N5-NPU] Staged %.2f/%.2f GiB across %d chunks (lm_head=%s, sparse_w2=%d, MADV_DONTNEED applied)\n",
                tot_used / (1024.0 * 1024.0 * 1024.0), tot_npu / (1024.0 * 1024.0 * 1024.0),
                m->npu.n_chunks,
                m->lm_cs.loaded ? "CS-32K-NPU+1024C" : (m->lm_head_n_npu == 2 ? "2NPU+2CPU" : (m->lm_head_n_npu == 3 ? "3NPU+1CPU" : "4NPU")),
                m->has_sparse_w2);
    }
#endif
    if (m->has_sparse_w2) {
        fprintf(stderr, "[N5-SPW2] Column-Sparse Q4_g64 W2 active (28x shared + 4x dense FFN, ~88%% zero skip!)\n");
    }

    /* Build 28 MoE router gates in ONE pass:
     *   - gate_q8 (Q8_g64, 43.3 MiB, 4-row vdotq / I8MM) for real routing (-44 MB/tok vs 84 MiB BF16!)
     *   - gate_q4 (Q4_g64, 23.6 MiB) for speculative lookahead
     *   - MADV_DONTNEED the 84 MiB BF16 b->gate.w pages BEFORE reading MemAvailable (+40.7 MiB net RAM!) */
    {
        double tq0 = n5_now_s();
        int q4_ok = 0, q8_ok = 0;
        const int M = N5_N_EXPERTS, K = N5_DIM, ng = K >> 6;
        for (int bi2 = 0; bi2 < N5_N_BLOCKS; bi2++) {
            n5_block_t *blk = &m->blocks[bi2];
            if (blk->fkind != 'E' || !blk->gate.w) continue;
            int8_t   *q8w = (int8_t   *)malloc((size_t)M * (size_t)K);
            uint16_t *q8s = (uint16_t *)malloc((size_t)M * (size_t)ng * 2u);
            if (!q8w || !q8s) { free(q8w); free(q8s); q8w = NULL; q8s = NULL; }
            uint8_t  *q4w = (uint8_t  *)malloc((size_t)M * (size_t)(K >> 1));
            uint16_t *q4s = (uint16_t *)malloc((size_t)M * (size_t)ng * 2u);
            uint16_t *q4b = (uint16_t *)malloc((size_t)M * (size_t)ng * 2u);
            if (!q4w || !q4s || !q4b) { free(q4w); free(q4s); free(q4b); q4w = NULL; q4s = NULL; q4b = NULL; }
            if (!q8w && !q4w) break;
            for (int r = 0; r < M; r++) {
                const uint16_t *br = blk->gate.w + (size_t)r * (size_t)K;
                int8_t   *w8r = q8w ? (q8w + (size_t)r * (size_t)K) : NULL;
                uint16_t *s8r = q8s ? (q8s + (size_t)r * (size_t)ng) : NULL;
                uint8_t  *w4r = q4w ? (q4w + (size_t)r * (size_t)(K >> 1)) : NULL;
                uint16_t *s4r = q4s ? (q4s + (size_t)r * (size_t)ng) : NULL;
                uint16_t *b4r = q4b ? (q4b + (size_t)r * (size_t)ng) : NULL;
                for (int g = 0; g < ng; g++) {
                    float vf[64], mn = 1e30f, mx = -1e30f, amax = 0.0f;
                    const uint16_t *bg = br + g * 64;
                    for (int k = 0; k < 64; k++) {
                        float v = n5_bf16_to_f32(bg[k]);
                        vf[k] = v;
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                        float av = fabsf(v);
                        if (av > amax) amax = av;
                    }
                    if (w8r) {
                        float sc8 = amax / 127.0f;
                        uint16_t sc8_bf = n5_f32_to_bf16(sc8);
                        float sc8_q = n5_bf16_to_f32(sc8_bf);
                        float inv8 = (sc8_q > 1e-12f) ? (1.0f / sc8_q) : 0.0f;
                        s8r[g] = sc8_bf;
                        int8_t *w8g = w8r + g * 64;
                        for (int k = 0; k < 64; k++) {
                            float qv = vf[k] * inv8;
                            int iv = (int)(qv >= 0.0f ? (qv + 0.5f) : (qv - 0.5f));
                            if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
                            w8g[k] = (int8_t)iv;
                        }
                    }
                    if (w4r) {
                        float sc4 = (mx - mn) / 15.0f;
                        float inv4 = sc4 > 1e-12f ? (1.0f / sc4) : 0.0f;
                        s4r[g] = n5_f32_to_bf16(sc4);
                        b4r[g] = n5_f32_to_bf16(mn);
                        uint8_t *w4g = w4r + g * 32;
                        for (int k = 0; k < 32; k++) {
                            int q0 = (int)((vf[2 * k]     - mn) * inv4 + 0.5f);
                            int q1 = (int)((vf[2 * k + 1] - mn) * inv4 + 0.5f);
                            if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                            if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                            w4g[k] = (uint8_t)(q0 | (q1 << 4));
                        }
                    }
                }
            }
            if (q8w) {
                blk->gate_q8 = (n5_q8_t){ q8w, q8s, M, K };
                n5_mmap_dontneed_range(&m->dense_map, blk->gate.w, (size_t)M * (size_t)K * 2u);
                q8_ok++;
            }
            if (q4w) {
                blk->gate_q4 = (n5_q4_t){ (const uint32_t *)q4w, q4s, q4b, M, K, 0u };
                q4_ok++;
            }
        }
        if (q8_ok == N5_N_MOE || q4_ok == N5_N_MOE) {
            fprintf(stderr, "[N5-GATE] Built %d Q8_g64 real + %d Q4_g64 lookahead gates in %.0f ms (BF16 gate evicted!)\n",
                    q8_ok, q4_ok, (n5_now_s() - tq0) * 1e3);
        }
    }

    /* Allocate states + scratch + 50-slot unified ION cold/la pool BEFORE reading MemAvailable
     * so MagicOS LMK guard sees real post-NPU free RAM! */
    size_t gdp_s_bytes = (size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM * sizeof(float);
    size_t gdp_c_bytes = (size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM * sizeof(float);
#ifdef N5_HAS_NPU
    if (m->npu.enabled && !m->disable_fused_gdp) {
        /* Dalga 4: Stage 30.19 MiB GDP state (S + conv_state) & 8.45 MiB per-layer constants in FastRPC ION! */
        size_t st_sz = gdp_s_bytes + gdp_c_bytes;
        const size_t CW_SZ = (size_t)N5_GDP_QKV_DIM * 4u * sizeof(float); /* 270,336 B (128B-aligned) */
        const size_t ON_SZ = (size_t)N5_GDP_OUT_DIM * sizeof(float);      /*   6,144 B (128B-aligned) */
        const size_t AL_SZ = 128u; /* 96 B padded to 128 B */
        const size_t DT_SZ = 128u; /* 96 B padded to 128 B */
        const size_t LAYER_CSZ = CW_SZ + ON_SZ + AL_SZ + DT_SZ;           /* 276,736 B */
        size_t const_sz = (size_t)N5_N_GDP * LAYER_CSZ;
        if (n5_npu_map_chunk(&m->npu, st_sz, &m->gdp_state_chunk) == 0) {
            if (m->npu.n_chunks > 0) m->npu.chunk_used[m->npu.n_chunks - 1] = m->gdp_state_chunk.size;
            if (n5_npu_map_chunk(&m->npu, const_sz, &m->gdp_const_chunk) == 0) {
                if (m->npu.n_chunks > 0) m->npu.chunk_used[m->npu.n_chunks - 1] = m->gdp_const_chunk.size;
                memset(m->gdp_state_chunk.host, 0, st_sz);
                memset(m->gdp_const_chunk.host, 0, const_sz);
                m->gdp_S          = (float *)(m->gdp_state_chunk.host);
                m->gdp_conv_state = (float *)(m->gdp_state_chunk.host + gdp_s_bytes);
                m->gdp_S_va       = m->gdp_state_chunk.dsp_va;
                m->gdp_conv_va    = m->gdp_state_chunk.dsp_va + (uint32_t)gdp_s_bytes;
                for (int bi2 = 0; bi2 < N5_N_BLOCKS; bi2++) {
                    n5_block_t *blk = &m->blocks[bi2];
                    if (blk->mkind != 'M' || blk->gdp_idx < 0) continue;
                    size_t loff = (size_t)blk->gdp_idx * LAYER_CSZ;
                    uint8_t *lh = m->gdp_const_chunk.host + loff;
                    uint32_t lv = m->gdp_const_chunk.dsp_va + (uint32_t)loff;
                    memcpy(lh,                         blk->gdp_conv,   CW_SZ);
                    memcpy(lh + CW_SZ,                 blk->gdp_onorm,  ON_SZ);
                    memcpy(lh + CW_SZ + ON_SZ,         blk->gdp_alog,   N5_GDP_HEADS * sizeof(float));
                    memcpy(lh + CW_SZ + ON_SZ + AL_SZ, blk->gdp_dtbias, N5_GDP_HEADS * sizeof(float));
                    blk->gdp_conv_va   = lv;
                    blk->gdp_onorm_va  = lv + (uint32_t)CW_SZ;
                    blk->gdp_alog_va   = lv + (uint32_t)(CW_SZ + ON_SZ);
                    blk->gdp_dtbias_va = lv + (uint32_t)(CW_SZ + ON_SZ + AL_SZ);
                }
                q4_npu_cmd_t fcmd; memset(&fcmd, 0, sizeof(fcmd));
                fcmd.hdr.op = Q4_OP_NOP;
                struct q4_dq_buffer fb[2] = {
                    { (uint32_t)m->gdp_state_chunk.fd, (uint32_t)m->gdp_state_chunk.size, 0u,
                      Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
                    { (uint32_t)m->gdp_const_chunk.fd, (uint32_t)m->gdp_const_chunk.size, 0u,
                      Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} }
                };
                if (n5_npu_dq_call(&m->npu, &fcmd, fb, 2) == 0) {
                    m->gdp_ion_ok         = 1;
                    m->use_fused_gdp      = 1;
                    m->gdp_state_owner    = 0;
                    m->gdp_cpu_dirty_mask = 0xFFFFFFFFu;
                    fprintf(stderr, "[N5-GDP] Fused CDSP Op 31 ready: state=%.2f MiB + const=%.2f MiB ION (parity_chk=%d)\n",
                            st_sz / (1024.0 * 1024.0), const_sz / (1024.0 * 1024.0), m->gdp_parity_chk);
                }
            }
        }
    }
#endif
    if (!m->gdp_ion_ok) {
        m->gdp_conv_state = (float *)calloc(1, gdp_c_bytes);
        m->gdp_S          = (float *)calloc(1, gdp_s_bytes);
    }
    m->logits         = (float *)malloc((size_t)N5_VOCAB * sizeof(float));
    m->logits_ptr     = m->logits;
    m->sc             = (n5_scratch_t *)calloc(1, sizeof(n5_scratch_t));
    if (!m->gdp_conv_state || !m->gdp_S || !m->logits || !m->sc) goto fail;
    m->sc->idx_ents   = (n5_idx_ent_t *)malloc((size_t)m->max_seq * sizeof(n5_idx_ent_t));
    m->sc->samp_ids   = (int32_t *)malloc((size_t)N5_VOCAB * sizeof(int32_t));
    m->sc->samp_probs = (float *)malloc((size_t)N5_VOCAB * sizeof(float));
    if (!m->sc->idx_ents || !m->sc->samp_ids || !m->sc->samp_probs) goto fail;

    /* Dalga 4: 50-slot (94.5 MiB) unified ION pool for cold_ptrs[10] + la_ptrs[40] (zero-copy O(1) T1 swap
     * + Dual-Chip cold expert streaming on Hexagon v79 + 40-slot prefill ring with 0 temp malloc!) */
#ifdef N5_HAS_NPU
    if (m->npu.enabled && m->exp_fmt == N5_EXP_FMT_Q233_5L && !m->no_npu_moe) {
        size_t pool_slots = (size_t)(N5_TOP_K + N5_LA_TOTAL); /* 50 slots */
        size_t pool_bytes = pool_slots * (size_t)m->exp_stride;
        if (n5_npu_map_chunk(&m->npu, pool_bytes, &m->cold_la_chunk) == 0) {
            if (m->npu.n_chunks > 0) m->npu.chunk_used[m->npu.n_chunks - 1] = m->cold_la_chunk.size;
            for (int i = 0; i < N5_TOP_K; i++) {
                uint32_t off = (uint32_t)((size_t)i * (size_t)m->exp_stride);
                m->cold_ptrs[i]   = m->cold_la_chunk.host + off;
                m->cold_va[i]     = m->cold_la_chunk.dsp_va + off;
                m->cold_fd[i]     = m->cold_la_chunk.fd;
                m->cold_fd_off[i] = off;
                m->cold_dirty[i]  = 1;
            }
            for (int i = 0; i < N5_LA_TOTAL; i++) {
                uint32_t off = (uint32_t)((size_t)(N5_TOP_K + i) * (size_t)m->exp_stride);
                m->la_ptrs[i]   = m->cold_la_chunk.host + off;
                m->la_va[i]     = m->cold_la_chunk.dsp_va + off;
                m->la_fd[i]     = m->cold_la_chunk.fd;
                m->la_fd_off[i] = off;
                m->la_dirty[i]  = 1;
                atomic_store_explicit(&m->la_done[i], 1, memory_order_relaxed);
                atomic_store_explicit(&m->la_cancel[i], 0, memory_order_relaxed);
            }
            m->cold_la_ion = 1;
            fprintf(stderr, "[N5-ION] Unified %zu-slot cold+la ION pool mapped (%.1f MiB, 0-copy T1 swap + NPU cold!)\n",
                    pool_slots, pool_bytes / (1024.0 * 1024.0));
        }
    }
#endif
    if (!m->cold_la_ion) {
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
    }

    /* Self-calibrating MagicOS LMK safety guard (+56 MiB lazy B=6 Dual-Bank n5_spec_bufs + 8 MiB O_DIRECT bounce) */
    int avail_mb = n5_mem_available_mb();
    int eff_cache_mb = cache_mb;
    if (avail_mb > 0) {
        int safe_max = avail_mb - (1100 + 64);
        if (safe_max < 512) safe_max = 512;
        if (eff_cache_mb <= 0 || eff_cache_mb > safe_max) {
            fprintf(stderr, "[N5] MemAvailable=%d MiB -> elastic expert cache capped to %d MiB (asked %d)\n",
                    avail_mb, safe_max, cache_mb);
            eff_cache_mb = safe_max;
        }
    } else if (eff_cache_mb <= 0) {
        eff_cache_mb = 2048;
    }

    int want_t1_ion = (m->exp_fmt == N5_EXP_FMT_Q233_5L && !m->no_npu_moe) ? 1 : 0;
#ifdef N5_HAS_NPU
    if (n5_ecache_init_ex(&m->ecache, eff_cache_mb, m->exp_stride, &m->npu, want_t1_ion) != 0) goto fail;
    if (m->cold_la_ion) {
        n5_ecache_add_ion_range(&m->ecache, m->cold_la_chunk.host, m->cold_la_chunk.size);
    }
#else
    (void)want_t1_ion;
    if (n5_ecache_init(&m->ecache, eff_cache_mb, m->exp_stride) != 0) goto fail;
#endif
    n5_pool_init(&m->pool, nthreads);
    /* Register all ION expert ranges (T1 chunks + 50-slot cold/la pool) into iopool for 4-thr O_DIRECT bounce */
    n5_iopool_init_ex(&m->iopool, &m->exp_file, &m->pool, m->slice_bytes, m->exp_stride,
                      m->ecache.ion_ranges, m->ecache.n_ion_ranges);
    fprintf(stderr, "[N5] Ready: %s (%.2f MiB/exp), %d CPU threads, %d slots (T1-ION=%d, T2-RAM=%d, %.2f GiB), max_seq=%d, cold_ion=%d, fused_gdp=%d\n",
            m->exp_fmt == N5_EXP_FMT_Q233_5L ? "Profil B Q2.33_5L" : "Profil A MXFP4",
            m->exp_stride / (1024.0 * 1024.0), m->pool.nt, m->ecache.n_slots,
            m->ecache.n_t1, m->ecache.n_slots - m->ecache.n_t1,
            (m->ecache.n_slots * (double)m->exp_stride) / (1024.0 * 1024.0 * 1024.0),
            m->max_seq, m->cold_la_ion, m->use_fused_gdp);
    return 0;
fail:
    n5_model_free(m);
    return -1;
}

/* ---------------- Router Top-10 & DSA Step (Dalga 2B: Q8 real / Q4 lookahead + NEON sigmoid!) ---------------- */
static void n5_route_top10_ex(n5_model_t *m, const n5_block_t *b, const float *x_sc, int is_lookahead,
                              int top_ids[N5_TOP_K], float top_w[N5_TOP_K]) {
    float logits[N5_N_EXPERTS], scores[N5_N_EXPERTS], keys[N5_N_EXPERTS];
    if (is_lookahead && b->gate_q4.w) {
        n5_q4_gemv_range(m, &b->gate_q4, x_sc, logits, 0, N5_N_EXPERTS);
    } else if (!m->parity_streams && b->gate_q8.w) {
        n5_q8_gemv(m, &b->gate_q8, x_sc, logits);
    } else {
        n5_bf16_gemv(m, &b->gate, x_sc, logits);
    }
#if defined(__aarch64__)
    for (int e = 0; e < N5_N_EXPERTS; e += 4) {
        float32x4_t sc = n5_vfast_sigmoid_f32(vld1q_f32(logits + e));
        vst1q_f32(scores + e, sc);
        vst1q_f32(keys + e, vaddq_f32(sc, vld1q_f32(b->rbias + e)));
    }
#else
    for (int e = 0; e < N5_N_EXPERTS; e++) {
        scores[e] = n5_sigmoid(logits[e]);
        keys[e]   = scores[e] + b->rbias[e];
    }
#endif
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

static void n5_route_top10(n5_model_t *m, const n5_block_t *b, const float *x_sc,
                           int top_ids[N5_TOP_K], float top_w[N5_TOP_K]) {
    n5_route_top10_ex(m, b, x_sc, 0, top_ids, top_w);
}

static void n5_dsa_prepare_indexer_ex2(n5_model_t *m, const n5_block_t *b, const float *x_norm,
                                       const float *precomp_ikw, const float *precomp_iq, int pos, int *sel_buf,
                                       int *out_n_sel, const int **out_sel) {
    int d = b->dsa_idx;
    n5_dsa_page_t *pg = n5_dsa_ensure_page(m, d, pos);
    if (!pg) { *out_n_sel = 0; *out_sel = NULL; return; }
    int lt = pos & N5K_KV_PAGE_MASK;
    float ikw_local[132], ik_f32[N5_IDX_HD];
    const float *ikw = precomp_ikw;
    if (!ikw) {
        n5_bf16_gemv(m, &b->idx_wkw, x_norm, ikw_local);
        ikw = ikw_local;
    }
    n5_layernorm(ikw, b->idx_kn_w, b->idx_kn_b, ik_f32, N5_IDX_HD, N5_IDX_EPS);
    pg->ik_sc[lt] = n5_quant_sym_i8(ik_f32, pg->ik[lt], N5_IDX_HD);

    int seq_len = pos + 1;
    if (seq_len <= N5_IDX_TOPK) {
        *out_n_sel = seq_len;
        *out_sel = NULL;
        return;
    }
    float iq_local[512];
    const float *iq = precomp_iq;
    if (!iq) {
        float q_in[N5_DIM];
        n5_layernorm(x_norm, b->idx_qn_w, b->idx_qn_b, q_in, N5_DIM, N5_IDX_EPS);
        n5_bf16_gemv(m, &b->idx_wqb, q_in, iq_local);
        iq = iq_local;
    }
    float w_scale = 1.0f / sqrtf((float)(N5_IDX_HD * N5_IDX_HEADS));
    n5_idx_score_job_t sj;
    sj.pages = m->dsa_pages[d];
    sj.iq = iq; sj.seq_len = seq_len; sj.sc_out = m->sc->idx_ents;
    atomic_store_explicit(&sj.next_t, 0, memory_order_relaxed);
    for (int h = 0; h < 4; h++) {
        sj.iw[h] = ikw[128 + h] * w_scale;
#ifdef N5_HAS_ARM_DOT
        sj.iq_sc[h] = n5_quant_sym_i8(iq + h * N5_IDX_HD, sj.iq_q[h], N5_IDX_HD);
#else
        sj.iq_sc[h] = 0.0f;
#endif
    }
    n5_pool_run(&m->pool, n5_idx_score_worker, &sj);
    n5_quickselect_topk(m->sc->idx_ents, seq_len, N5_IDX_TOPK);
    for (int i = 0; i < N5_IDX_TOPK; i++) sel_buf[i] = m->sc->idx_ents[i].pos;
    *out_n_sel = N5_IDX_TOPK;
    *out_sel = sel_buf;
}

static void n5_dsa_prepare_indexer_ex(n5_model_t *m, const n5_block_t *b, const float *x_norm,
                                      const float *precomp_ikw, int pos, int *sel_buf,
                                      int *out_n_sel, const int **out_sel) {
    n5_dsa_prepare_indexer_ex2(m, b, x_norm, precomp_ikw, NULL, pos, sel_buf, out_n_sel, out_sel);
}

static void n5_dsa_prepare_indexer(n5_model_t *m, const n5_block_t *b, const float *x_norm,
                                   int pos, int *sel_buf, int *out_n_sel, const int **out_sel) {
    n5_dsa_prepare_indexer_ex(m, b, x_norm, NULL, pos, sel_buf, out_n_sel, out_sel);
}

static void n5_dsa_attend(n5_model_t *m, const n5_block_t *b, int pos, const float *qkv,
                          int n_sel, const int *sel, float *attn_out) {
    int d = b->dsa_idx;
    n5_dsa_page_t *pg = n5_dsa_ensure_page(m, d, pos);
    if (!pg) { memset(attn_out, 0, N5_DSA_Q_DIM * sizeof(float)); return; }
    int lt = pos & N5K_KV_PAGE_MASK;
    const float *k = qkv + N5_DSA_Q_DIM;
    const float *v = qkv + N5_DSA_Q_DIM + N5_DSA_HD;
    pg->k_sc[lt] = n5_quant_sym_i8(k, pg->k[lt], N5_DSA_HD);
    pg->v_sc[lt] = n5_quant_sym_i8(v, pg->v[lt], N5_DSA_HD);

    n5_dsa_attn_job_t aj = { qkv, m->dsa_pages[d], sel, n_sel, m->sc->dsa_scores, attn_out, 0 };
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
static int n5_forward_token_emb(n5_model_t *m, int32_t tok_id, const float *opt_emb, int compute_logits) {
    if (m->pos >= m->max_seq) {
        fprintf(stderr, "[N5] Context overflow: pos=%d >= max_seq=%d\n", m->pos, m->max_seq);
        return -1;
    }
    if (tok_id < 0 || tok_id >= N5_VOCAB) tok_id = N5_TOK_UNK;
    if ((++m->repin_toks & 31) == 0) n5_pool_repin(&m->pool, 0);
    if ((m->repin_toks & 127) == 0) n5_file_drop_cache(&m->embed_file);

    float streams[N5_N_STREAMS][N5_DIM];
    if (opt_emb) {
        memcpy(streams[0], opt_emb, N5_DIM * sizeof(float));
        memcpy(streams[1], opt_emb, N5_DIM * sizeof(float));
        memcpy(streams[2], opt_emb, N5_DIM * sizeof(float));
    } else {
        uint16_t emb_bf16[N5_DIM];
        if (n5_file_pread(&m->embed_file, emb_bf16, sizeof(emb_bf16), (uint64_t)tok_id * sizeof(emb_bf16)) != 0)
            return -2;
        for (int i = 0; i < N5_DIM; i++) {
            float v = n5_bf16_to_f32(emb_bf16[i]);
            streams[0][i] = v; streams[1][i] = v; streams[2][i] = v;
        }
    }

    n5_scratch_t *sc = m->sc;
    int la_active = 0;
    int la_bank_cur = 0;
    int la_n = 0;

    for (int bi = 0; bi < N5_N_BLOCKS; bi++) {
        const n5_block_t *b = &m->blocks[bi];
        n5_wide_read_norm(streams, b->att_r, b->att_norm, sc->x_att);

        /* === PHASE A: Kick off Fused CDSP GDP (Op 31) OR NPU mixer QKV ASYNC FIRST! === */
        int npu_fused_gdp_async = 0, npu_fused_gdp_done = 0;
        int npu_qkv_async = 0;
        (void)npu_fused_gdp_async; (void)npu_fused_gdp_done; (void)npu_qkv_async;
#ifdef N5_HAS_NPU
        if (b->mkind == 'M' && m->use_fused_gdp && m->npu.enabled && m->gdp_ion_ok && !m->parity_streams) {
            double tg_db = n5_now_s();
            n5_bf16_gemv(m, &b->gdp_db, sc->x_att, sc->gdp_db);
            m->t_gdp_dsa += n5_now_s() - tg_db;

            if (m->gdp_parity_chk && m->gdp_parity_done < N5_N_GDP) {
                /* Live on-device N5_PARITY_CHK=1: compare CDSP Op 31 vs NPU Tile32 + CPU FP32 GDP! */
                int gi = b->gdp_idx;
                size_t s_cnt = (size_t)N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM;
                size_t c_cnt = (size_t)3u * N5_GDP_QKV_DIM;
                n5_gdp_sync_to_cpu(m);
                float *s_ref = (float *)malloc(s_cnt * sizeof(float));
                float *c_ref = (float *)malloc(c_cnt * sizeof(float));
                float  mix_ref[N5_DIM];
                if (s_ref && c_ref) {
                    memcpy(s_ref, n5_gdp_layer_s_host(m, gi), s_cnt * sizeof(float));
                    memcpy(c_ref, n5_gdp_layer_conv_host(m, gi), c_cnt * sizeof(float));
                }
                if (n5_npu_gdp_start(m, b, sc->x_att, sc->gdp_db, 1) == 0 &&
                    n5_npu_gdp_finish(&m->npu, sc->mix_out) == 0) {
                    npu_fused_gdp_async = 1;
                    npu_fused_gdp_done  = 1;
                    if (s_ref && c_ref) {
                        n5_q4_gemv(m, &b->gdp_qkvg, sc->x_att, sc->qkvg);
                        n5_gdp_batch_job_t gj = {
                            sc->qkvg, sc->gdp_db, b->gdp_conv, b->gdp_alog, b->gdp_dtbias, b->gdp_onorm,
                            c_ref, s_ref, sc->gdp_y, NULL, NULL, 1, 0
                        };
                        n5_pool_run(&m->pool, n5_gdp_fused_worker, &gj);
                        n5_q4_gemv(m, &b->gdp_wo, sc->gdp_y, mix_ref);
                        double me_o = 0.0, dot_o = 0.0, na_o = 0.0, nb_o = 0.0;
                        for (int i = 0; i < N5_DIM; i++) {
                            double a = sc->mix_out[i], r = mix_ref[i], e = fabs(a - r);
                            if (e > me_o) me_o = e;
                            dot_o += a * r; na_o += a * a; nb_o += r * r;
                        }
                        double cos_o = (na_o > 0.0 && nb_o > 0.0) ? (dot_o / sqrt(na_o * nb_o)) : 1.0;
                        const float *s_dsp = n5_gdp_layer_s_host(m, gi);
                        const float *c_dsp = n5_gdp_layer_conv_host(m, gi);
                        double me_s = 0.0, dot_s = 0.0, na_s = 0.0, nb_s = 0.0, me_c = 0.0;
                        for (size_t i = 0; i < s_cnt; i++) {
                            double a = s_dsp[i], r = s_ref[i], e = fabs(a - r);
                            if (e > me_s) me_s = e;
                            dot_s += a * r; na_s += a * a; nb_s += r * r;
                        }
                        double cos_s = (na_s > 0.0 && nb_s > 0.0) ? (dot_s / sqrt(na_s * nb_s)) : 1.0;
                        for (size_t i = 0; i < c_cnt; i++) {
                            double e = fabs((double)c_dsp[i] - (double)c_ref[i]);
                            if (e > me_c) me_c = e;
                        }
                        fprintf(stderr, "[N5-GDP-PARITY] B%02d(G%02d): out max_err=%.2e cos=%.8f | S max_err=%.2e cos=%.8f | conv max_err=%.2e\n",
                                bi, gi, me_o, cos_o, me_s, cos_s, me_c);
                    }
                    m->gdp_parity_done++;
                }
                free(s_ref); free(c_ref);
            } else {
                /* Production fast path: 1 single async CDSP RPC = gdp_qkvg + Conv1D + Rank-3 WY + GatedNorm + gdp_wo! */
                if (n5_npu_gdp_start(m, b, sc->x_att, sc->gdp_db, 0) == 0) {
                    npu_fused_gdp_async = 1;
                }
            }
        }
        if (!npu_fused_gdp_async && m->npu.enabled) {
            const n5_q4_t *qm = (b->mkind == 'M') ? &b->gdp_qkvg : &b->dsa_qkv;
            if (qm->tile32_va && n5_npu_tile32_start(&m->npu, qm->tile32_va, qm->M, qm->K, sc->x_att,
                                                     Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
                npu_qkv_async = 1;
            }
        }
#endif
        int top_ids[N5_TOP_K];
        float top_w[N5_TOP_K];
        int hit_slots[N5_TOP_K], n_hits = 0, hit_done = 0, n_t2_hits = 0;
        float hit_rw[N5_TOP_K];
        int cold_la_slot[N5_TOP_K], cold_la_gexp[N5_TOP_K];
        float cold_la_rw[N5_TOP_K];
        int n_cold_new = 0, n_cold_la = 0;
        float cold_new_rw[N5_TOP_K];
        n5_zquant_t zq;
        int dsa_sel_buf[N5_IDX_TOPK];
        int dsa_n_sel = 0;
        const int *dsa_sel = NULL;

        /* 1. Solo-M 2-block lookahead prefetch into low-priority la_ring (0-stall!) */
        if (b->fkind == ' ' && bi + 1 < N5_N_BLOCKS && m->blocks[bi + 1].fkind == 'E') {
            const n5_block_t *bn = &m->blocks[bi + 1];
            n5_wide_read_norm(streams, bn->sc_r, bn->sc_norm, sc->x_sc);
            int p_ids[N5_TOP_K]; float p_w[N5_TOP_K];
            n5_route_top10_ex(m, bn, sc->x_sc, 1, p_ids, p_w);
            int bank = m->la_bank;
            int base = bank * N5_LA_SLOTS;
            for (int li = 0; li < m->la_bank_cnt[bank]; li++) {
                while (atomic_load_explicit(&m->la_done[base + li], memory_order_acquire) == 0) n5_cpu_relax();
            }
            int cand_g[N5_TOP_K], cand_i[N5_TOP_K];
            la_n = 0;
            for (int k = 0; k < N5_TOP_K; k++) {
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
                    m->la_gexp[sidx]  = cand_g[li];
                    m->la_dirty[sidx] = 1;
                    atomic_store_explicit(&m->la_done[sidx], 0, memory_order_relaxed);
                    atomic_store_explicit(&m->la_cancel[sidx], 0, memory_order_relaxed);
                    n5_iopool_enqueue_la(&m->iopool, cand_g[li], 1, 0, m->la_ptrs[sidx],
                                         &m->la_done[sidx], &m->la_cancel[sidx]);
                }
                n5_iopool_wake(&m->iopool);
                m->la_bank_cnt[bank] = la_n;
                m->la_launched += (uint64_t)la_n;
                la_bank_cur = bank;
                la_active = 1;
            }
        }

        /* 2. Shortcut MoE Prologue: route_top10 -> IMMEDIATE urgent UFS enqueue BEFORE b->down! */
        if (b->fkind == 'E') {
            n5_wide_read_norm(streams, b->sc_r, b->sc_norm, sc->x_sc);
            n5_route_top10(m, b, sc->x_sc, top_ids, top_w);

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
                m->la_bank = (m->la_bank + 1) % N5_LA_BANKS; /* 4 rotating banks -> zero bank-busy stalls! */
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
                /* Enqueue whole-expert reads ascending LBA into HIGH-PRIORITY urgent ring FIRST! */
                for (int ci = 0; ci < n_cold_new; ci++) {
                    m->cold_gexp_arr[ci] = new_g[ci];
                    cold_new_rw[ci]      = top_w[new_k[ci]];
                    m->cold_dirty[ci]    = 1;
                    atomic_store_explicit(&m->cold_s0[ci], 0, memory_order_relaxed);
                    atomic_store_explicit(&m->cold_s1[ci], 1, memory_order_relaxed);
                    n5_iopool_enqueue(&m->iopool, new_g[ci], 1, 0, m->cold_ptrs[ci], &m->cold_s0[ci], NULL);
                }
                n5_iopool_wake(&m->iopool);
            }
            /* Partition hit_slots so Tier-2 Host-RAM hits come FIRST (for CPU overlap during
             * NPU dense/fused-GDP) and Tier-1 ION hits come LAST (for Dual-Chip Q4_OP_N5_Q233_EXPERT)! */
            n_t2_hits = 0;
            if (m->ecache.n_t1 > 0 && n_hits > 1) {
                int t2_s[N5_TOP_K], t1_s[N5_TOP_K], n1 = 0;
                float t2_w[N5_TOP_K], t1_w[N5_TOP_K];
                for (int i = 0; i < n_hits; i++) {
                    if (hit_slots[i] >= m->ecache.n_t1) { t2_s[n_t2_hits] = hit_slots[i]; t2_w[n_t2_hits] = hit_rw[i]; n_t2_hits++; }
                    else { t1_s[n1] = hit_slots[i]; t1_w[n1] = hit_rw[i]; n1++; }
                }
                for (int i = 0; i < n_t2_hits; i++) { hit_slots[i] = t2_s[i]; hit_rw[i] = t2_w[i]; }
                for (int i = 0; i < n1; i++) { hit_slots[n_t2_hits + i] = t1_s[i]; hit_rw[n_t2_hits + i] = t1_w[i]; }
            } else {
                for (int i = 0; i < n_hits; i++) if (hit_slots[i] >= m->ecache.n_t1) n_t2_hits++;
            }
            /* Now compute b->down + quantize_z768 while UFS 4.0 & CDSP are both running concurrently! */
            n5_q8_gemv(m, &b->down, sc->x_sc, sc->z_in);
            n5_quantize_z768(sc->z_in, m->exp_fmt == N5_EXP_FMT_Q233_5L, &zq);
            memset(sc->z_acc, 0, sizeof(sc->z_acc));
        }

        /* 3. Overlap small CPU mixer prologue behind NPU QKV (already done when npu_fused_gdp_async==1!) */
        if (!npu_fused_gdp_async) {
            double tg_aux = n5_now_s();
            if (b->mkind == 'M') {
                n5_bf16_gemv(m, &b->gdp_db, sc->x_att, sc->gdp_db);
            } else {
                n5_dsa_prepare_indexer(m, b, sc->x_att, m->pos, dsa_sel_buf, &dsa_n_sel, &dsa_sel);
            }
            m->t_gdp_dsa += n5_now_s() - tg_aux;
        }

        /* 4. Dynamic dq_read_nb overlap: run Tier-2 RAM hits behind Fused GDP OR QKV until NPU completes!
         * Preserve Tier-1 ION hits for Hexagon v79 Dual-Chip Q4_OP_N5_Q233_EXPERT when available. */
        int npu_q233_avail = 0;
#ifdef N5_HAS_NPU
        if (b->fkind == 'E') {
            npu_q233_avail = (m->npu.enabled && !m->no_npu_moe && m->exp_fmt == N5_EXP_FMT_Q233_5L &&
                              (m->ecache.n_t1 > 0 || m->cold_la_ion) && !b->sh_w2.tile32_va) ? 1 : 0;
        }
#endif
        int npu_qkv_done = 0;
        (void)npu_qkv_done;
#ifdef N5_HAS_NPU
        if (npu_fused_gdp_async && !npu_fused_gdp_done && b->fkind == 'E' && n_hits > 0) {
            int qkv_lim = npu_q233_avail ? n_t2_hits : n_hits;
            while (hit_done < qkv_lim) {
                int pstat = n5_npu_gdp_poll(&m->npu, sc->mix_out);
                if (pstat > 0) { npu_fused_gdp_done = 1; break; }
                if (pstat < 0) { npu_fused_gdp_async = 0; m->use_fused_gdp = 0; n5_gdp_sync_to_cpu(m); break; }
                double tc0 = n5_now_s();
                const uint8_t *ptrs[1] = { m->ecache.slot_ptrs[hit_slots[hit_done]] };
                float rws[1] = { hit_rw[hit_done] };
                n5_run_expert_wave(m, ptrs, rws, 1, sc->z_in, &zq, sc->z_acc);
                hit_done++;
                m->t_moe_cpu += n5_now_s() - tc0;
            }
        } else if (npu_qkv_async && b->fkind == 'E' && n_hits > 0) {
            int M_q = (b->mkind == 'M') ? N5_GDP_QKVG_DIM : N5_DSA_QKV_DIM;
            int qkv_lim = npu_q233_avail ? n_t2_hits : n_hits;
            while (hit_done < qkv_lim) {
                int pstat = n5_npu_tile32_poll(&m->npu, M_q, Q4_NPU_IO_Y_OFF, sc->qkvg);
                if (pstat > 0) { npu_qkv_done = 1; break; }
                if (pstat < 0) { npu_qkv_async = 0; break; }
                double tc0 = n5_now_s();
                const uint8_t *ptrs[1] = { m->ecache.slot_ptrs[hit_slots[hit_done]] };
                float rws[1] = { hit_rw[hit_done] };
                n5_run_expert_wave(m, ptrs, rws, 1, sc->z_in, &zq, sc->z_acc);
                hit_done++;
                m->t_moe_cpu += n5_now_s() - tc0;
            }
        }
#endif

        /* === PHASE B: Finish Fused CDSP GDP (1 RPC!) OR Fallback Separate QKV -> CPU GDP/DSA -> wo === */
        double tm_wait = n5_now_s();
        int mix_done_fused = 0;
#ifdef N5_HAS_NPU
        if (npu_fused_gdp_async) {
            int ok = npu_fused_gdp_done ? 0 : n5_npu_gdp_finish(&m->npu, sc->mix_out);
            m->t_npu_dense += n5_now_s() - tm_wait;
            if (ok == 0) {
                mix_done_fused = 1;
            } else {
                fprintf(stderr, "[N5-GDP] Op 31 fallback to CPU GDP (rc=%d, bi=%d)\n", ok, bi);
                m->use_fused_gdp = 0;
                n5_gdp_sync_to_cpu(m);
            }
        }
#endif
        if (!mix_done_fused) {
#ifdef N5_HAS_NPU
            if (npu_qkv_async) {
                int M_q = (b->mkind == 'M') ? N5_GDP_QKVG_DIM : N5_DSA_QKV_DIM;
                int ok = npu_qkv_done ? 0 : n5_npu_tile32_finish(&m->npu, M_q, Q4_NPU_IO_Y_OFF, sc->qkvg);
                if (ok != 0) {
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
                n5_gdp_sync_to_cpu(m);
                int gi = b->gdp_idx;
                n5_gdp_batch_job_t gj = {
                    sc->qkvg, sc->gdp_db, b->gdp_conv, b->gdp_alog, b->gdp_dtbias, b->gdp_onorm,
                    n5_gdp_layer_conv_host(m, gi),
                    n5_gdp_layer_s_host(m, gi),
                    sc->gdp_y, NULL, NULL, 1, 0
                };
                n5_pool_run(&m->pool, n5_gdp_fused_worker, &gj);
                n5_gdp_mark_cpu_dirty(m);
            } else {
                n5_dsa_attend(m, b, m->pos, sc->qkvg, dsa_n_sel, dsa_sel, sc->dsa_o);
            }
            m->t_gdp_dsa += n5_now_s() - tg0;

            /* Fire mixer wo (gdp_wo runs from VTCM!) async while running remaining hits */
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
                int wo_lim = npu_q233_avail ? n_t2_hits : n_hits;
                if (hit_done < wo_lim) {
                    double tc0 = n5_now_s();
                    int rem_h = wo_lim - hit_done;
                    if (rem_h > 2) rem_h = 2; /* keep wo_finish crisp so sh_w1 + Dual-Chip MoE fire ASAP! */
                    const uint8_t *ptrs[N5_TOP_K]; float rws[N5_TOP_K];
                    for (int i = 0; i < rem_h; i++) { ptrs[i] = m->ecache.slot_ptrs[hit_slots[hit_done + i]]; rws[i] = hit_rw[hit_done + i]; }
                    n5_run_expert_wave(m, ptrs, rws, rem_h, sc->z_in, &zq, sc->z_acc);
                    hit_done += rem_h;
                    m->t_moe_cpu += n5_now_s() - tc0;
                }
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
        }
        n5_wide_write(streams, b->att_w, b->att_ret, sc->mix_out);

        /* 28/28 FULL-LAYER WIDE-RESIDUAL LOOKAHEAD: on all 20 ME->ME / *E->ME transitions,
         * enqueue next block's cold experts into LOW-PRIORITY la_ring (4 rotating ION banks!) */
        if (b->fkind == 'E' && bi + 1 < N5_N_BLOCKS && m->blocks[bi + 1].fkind == 'E') {
            const n5_block_t *bn = &m->blocks[bi + 1];
            float x_la[N5_DIM];
            n5_wide_read_norm(streams, bn->sc_r, bn->sc_norm, x_la);
            int p_ids[N5_TOP_K]; float p_w[N5_TOP_K];
            n5_route_top10_ex(m, bn, x_la, 1, p_ids, p_w);
            int bank = m->la_bank;
            int base = bank * N5_LA_SLOTS;
            int bank_busy = 0;
            for (int li = 0; li < m->la_bank_cnt[bank]; li++) {
                if (atomic_load_explicit(&m->la_done[base + li], memory_order_acquire) == 0) { bank_busy = 1; break; }
            }
            if (!bank_busy) {
                int cand_g[N5_TOP_K], cand_i[N5_TOP_K];
                la_n = 0;
                for (int k = 0; k < N5_TOP_K; k++) {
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
                        m->la_gexp[sidx]  = cand_g[li];
                        m->la_dirty[sidx] = 1;
                        atomic_store_explicit(&m->la_done[sidx], 0, memory_order_relaxed);
                        atomic_store_explicit(&m->la_cancel[sidx], 0, memory_order_relaxed);
                        n5_iopool_enqueue_la(&m->iopool, cand_g[li], 1, 0, m->la_ptrs[sidx],
                                             &m->la_done[sidx], &m->la_cancel[sidx]);
                    }
                    n5_iopool_wake(&m->iopool);
                    m->la_bank_cnt[bank] = la_n;
                    m->la_launched += (uint64_t)la_n;
                    la_bank_cur = bank;
                    la_active = 1;
                }
            }
        }

        /* === PHASE C: Dense FFN ('-') OR Shared + Shortcut MoE ('E') === */
        if (b->fkind == '-') {
            n5_wide_read_norm(streams, b->ffn_r, b->ffn_norm, sc->x_ffn);
            double tf0 = n5_now_s();
            n5_q4_gemv(m, &b->ffn_w1, sc->x_ffn, sc->ffn_h);
            n5_clamped_relu2_buf(sc->ffn_h, N5_FFN_DIM);
            if (b->ffn_w2_col.w && !b->ffn_w2a.tile32_va) {
                n5_q4_col_sparse_gemv(m, &b->ffn_w2_col, sc->ffn_h, sc->ffn_o1);
            } else {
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
            }
            m->t_npu_dense += n5_now_s() - tf0;
            n5_wide_write(streams, b->ffn_w, b->ffn_ret, sc->ffn_o1);
        } else if (b->fkind == 'E') {
            n5_wide_read_norm(streams, b->ffn_r, b->ffn_norm, sc->x_ffn);

            /* Fire sh_w1 async on NPU while Oryon runs remaining Tier-2 hits (preserve Tier-1 ION for Dual-Chip!) */
            int sh1_async = 0;
            (void)sh1_async;
#ifdef N5_HAS_NPU
            if (m->npu.enabled && b->sh_w1.tile32_va &&
                n5_npu_tile32_start(&m->npu, b->sh_w1.tile32_va, N5_EXP_HIDDEN, N5_DIM, sc->x_ffn,
                                    Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
                sh1_async = 1;
            }
#endif
            int sh1_lim = npu_q233_avail ? n_t2_hits : n_hits;
            if (hit_done < sh1_lim) {
                double tc0 = n5_now_s();
                int rem_h = sh1_lim - hit_done;
                const uint8_t *ptrs[N5_TOP_K]; float rws[N5_TOP_K];
                for (int i = 0; i < rem_h; i++) { ptrs[i] = m->ecache.slot_ptrs[hit_slots[hit_done + i]]; rws[i] = hit_rw[hit_done + i]; }
                n5_run_expert_wave(m, ptrs, rws, rem_h, sc->z_in, &zq, sc->z_acc);
                hit_done = sh1_lim;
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

            /* Dalga 2A: Defer CPU sparse sh_w2_col into UFS wait window (0 serialization bubble!), OR fire NPU async! */
            int sh2_done = 0, sh2_async = 0, sh2_defer_sp = 0;
            (void)sh2_async;
            if (b->sh_w2_col.w && !b->sh_w2.tile32_va) {
                sh2_defer_sp = 1;
            }
#ifdef N5_HAS_NPU
            else if (m->npu.enabled && b->sh_w2.tile32_va &&
                n5_npu_tile32_start(&m->npu, b->sh_w2.tile32_va, N5_DIM, N5_EXP_HIDDEN, sc->sh_h,
                                    Q4_NPU_IO_X_OFF, Q4_NPU_IO_Y_OFF) == 0) {
                sh2_async = 1;
            }
#endif
            m->t_npu_dense += n5_now_s() - tm_wait;

            /* Dalga 4: Dual-Chip Heterogeneous MoE (Tier-1 ION hits + Cold/Lookahead ION experts on Hexagon v79!) */
            int npu_moe_async = 0, n_npu_moe = 0;
            int npu_kind[N5_TOP_K]; /* 0 = T1 hit slot, 1 = LA ION slot, 2 = COLD ION slot */
            int npu_idx[N5_TOP_K];  /* T1 slot OR cold_la_slot[li] OR ci */
            int npu_gexp[N5_TOP_K];
            const uint8_t *npu_fb_ptr[N5_TOP_K];
            float npu_rws[N5_TOP_K];
            (void)npu_moe_async; (void)n_npu_moe; (void)npu_kind; (void)npu_idx;
            (void)npu_gexp; (void)npu_fb_ptr; (void)npu_rws;
            int tot_pending = n_cold_la + n_cold_new;
#ifdef N5_HAS_NPU
            #define N5_DEC_REAP_NPU_MOE(BLOCKING_) do { \
                if (npu_moe_async) { \
                    double _tmn = n5_now_s(); \
                    int _rc = (BLOCKING_) ? ((n5_npu_q233_batch_finish_add(&m->npu, 1, sc->z_acc) == 0) ? 1 : -1) \
                                          : n5_npu_q233_batch_poll_add(&m->npu, 1, sc->z_acc); \
                    if (_rc != 0) { \
                        if (BLOCKING_) m->t_moe_npu += n5_now_s() - _tmn; \
                        npu_moe_async = 0; \
                        if (_rc < 0) { \
                            n5_run_expert_wave(m, npu_fb_ptr, npu_rws, n_npu_moe, sc->z_in, &zq, sc->z_acc); \
                        } else { \
                            m->npu_exp_cnt += (uint64_t)n_npu_moe; \
                        } \
                        for (int _ni = 0; _ni < n_npu_moe; _ni++) { \
                            if (npu_kind[_ni] == 1) n5_admit_la_slot(m, npu_gexp[_ni], npu_idx[_ni]); \
                            else if (npu_kind[_ni] == 2) n5_admit_cold_slot(m, npu_gexp[_ni], npu_idx[_ni]); \
                        } \
                        n_npu_moe = 0; \
                    } \
                } \
            } while (0)
#endif
            int npu_t1_slots[N5_TOP_K], n_npu_t1 = 0;
            (void)npu_t1_slots; (void)n_npu_t1;
#ifdef N5_HAS_NPU
            if (npu_q233_avail && !sh2_async && hit_done < n_hits) {
                int rem_t1 = 0;
                int t1_s[N5_TOP_K]; float t1_w[N5_TOP_K];
                for (int i = hit_done; i < n_hits; i++) {
                    if (hit_slots[i] < m->ecache.n_t1) {
                        t1_s[rem_t1] = hit_slots[i];
                        t1_w[rem_t1] = hit_rw[i];
                        rem_t1++;
                    }
                }
                if (rem_t1 > 0) {
                    int cpu_pending = tot_pending + (sh2_defer_sp ? 1 : 0);
                    int want_npu = rem_t1;
                    if (cpu_pending < rem_t1) {
                        /* Hexagon v79 runs Q2.33 ~1.8-2.3x faster than Oryon -> assign 3/4 of excess to NPU! */
                        want_npu = cpu_pending + ((rem_t1 - cpu_pending) * 3 + 3) / 4;
                    }
                    if (want_npu > (int)Q4_N5_Q233_MAX_EXP) want_npu = (int)Q4_N5_Q233_MAX_EXP;
                    if (want_npu > rem_t1) want_npu = rem_t1;
                    if (want_npu > 0) {
                        n5_npu_exp_ref_t refs[Q4_N5_Q233_MAX_EXP];
                        for (int i = 0; i < want_npu; i++) {
                            int s = t1_s[i];
                            refs[i]       = (n5_npu_exp_ref_t){ m->ecache.slot_va[s], m->ecache.slot_fd[s],
                                                                m->ecache.slot_fd_off[s], &m->ecache.slot_dirty[s] };
                            npu_kind[i]   = 0;
                            npu_idx[i]    = s;
                            npu_gexp[i]   = m->ecache.slot_exp[s];
                            npu_fb_ptr[i] = m->ecache.slot_ptrs[s];
                            npu_rws[i]    = t1_w[i];
                            npu_t1_slots[i] = s;
                        }
                        if (n5_npu_q233_batch_start(&m->npu, m->ecache.exp_stride, refs, want_npu, 1,
                                                    sc->z_in, npu_rws, 0) == 0) {
                            npu_moe_async = 1;
                            n_npu_moe = want_npu;
                            n_npu_t1  = want_npu;
                        }
                    }
                }
            }
#endif
            /* Run any leftover hits NOT dispatched to Hexagon v79 right here on Oryon CPU IN PARALLEL! */
            if (hit_done < n_hits) {
                const uint8_t *ptrs[N5_TOP_K]; float rws[N5_TOP_K];
                int cn = 0;
                for (int i = hit_done; i < n_hits; i++) {
                    int s = hit_slots[i], on_npu = 0;
                    for (int j = 0; j < n_npu_t1; j++) { if (npu_t1_slots[j] == s) { on_npu = 1; break; } }
                    if (!on_npu) { ptrs[cn] = m->ecache.slot_ptrs[s]; rws[cn] = hit_rw[i]; cn++; }
                }
                if (cn > 0) {
                    double tc0 = n5_now_s();
                    n5_run_expert_wave(m, ptrs, rws, cn, sc->z_in, &zq, sc->z_acc);
                    m->t_moe_cpu += n5_now_s() - tc0;
                }
                hit_done = n_hits;
            }

            /* Unified non-blocking drain over BOTH matched lookahead slots AND new cold slots!
             * Dalga 4: Streams cold & lookahead ION experts to Hexagon v79 concurrently with Oryon CPU! */
            if (tot_pending > 0) {
                uint8_t done_la[N5_TOP_K], done_new[N5_TOP_K];
                memset(done_la, 0, sizeof(done_la));
                memset(done_new, 0, sizeof(done_new));
                int rem = tot_pending;
                while (rem > 0) {
#ifdef N5_HAS_NPU
                    N5_DEC_REAP_NPU_MOE(0);
#endif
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
                        int n_sent_npu = 0;
#ifdef N5_HAS_NPU
                        if (m->cold_la_ion && npu_q233_avail && !sh2_async && !npu_moe_async &&
                            (wn >= 2 || rem > 0 || (sh2_defer_sp && !sh2_done))) {
                            int want_n = (wn == 1) ? 1 : ((wn * 2 + 1) / 3);
                            if (want_n > (int)Q4_N5_Q233_MAX_EXP) want_n = (int)Q4_N5_Q233_MAX_EXP;
                            n5_npu_exp_ref_t refs[Q4_N5_Q233_MAX_EXP];
                            for (int i = 0; i < want_n; i++) {
                                if (w_is_la[i]) {
                                    int li = w_idx[i], sidx = cold_la_slot[li];
                                    refs[i]       = (n5_npu_exp_ref_t){ m->la_va[sidx], m->la_fd[sidx],
                                                                        m->la_fd_off[sidx], &m->la_dirty[sidx] };
                                    npu_kind[i]   = 1;
                                    npu_idx[i]    = sidx;
                                    npu_gexp[i]   = cold_la_gexp[li];
                                } else {
                                    int ci = w_idx[i];
                                    refs[i]       = (n5_npu_exp_ref_t){ m->cold_va[ci], m->cold_fd[ci],
                                                                        m->cold_fd_off[ci], &m->cold_dirty[ci] };
                                    npu_kind[i]   = 2;
                                    npu_idx[i]    = ci;
                                    npu_gexp[i]   = m->cold_gexp_arr[ci];
                                }
                                npu_fb_ptr[i] = w_ptrs[i];
                                npu_rws[i]    = w_rws[i];
                            }
                            if (n5_npu_q233_batch_start(&m->npu, m->ecache.exp_stride, refs, want_n, 1,
                                                        sc->z_in, npu_rws, 0) == 0) {
                                npu_moe_async = 1;
                                n_npu_moe     = want_n;
                                n_sent_npu    = want_n;
                            }
                        }
#endif
                        int cpu_n = wn - n_sent_npu;
                        if (cpu_n > 0) {
                            double tmc = n5_now_s();
                            n5_run_expert_wave(m, w_ptrs + n_sent_npu, w_rws + n_sent_npu, cpu_n, sc->z_in, &zq, sc->z_acc);
                            for (int i = n_sent_npu; i < wn; i++) {
                                if (w_is_la[i]) {
                                    int li = w_idx[i];
                                    n5_admit_la_slot(m, cold_la_gexp[li], cold_la_slot[li]);
                                } else {
                                    int ci = w_idx[i];
                                    n5_admit_cold_slot(m, m->cold_gexp_arr[ci], ci);
                                }
                            }
                            m->t_moe_cpu += n5_now_s() - tmc;
                        }
                    } else if (sh2_defer_sp && !sh2_done) {
                        /* Hide CPU sparse sh_w2_col right inside the UFS wait window! */
                        double ts2 = n5_now_s();
                        n5_q4_col_sparse_gemv(m, &b->sh_w2_col, sc->sh_h, sc->sh_out);
                        sh2_done = 1;
                        m->t_npu_dense += n5_now_s() - ts2;
                    } else {
                        double tw0 = n5_now_s();
                        while (1) {
#ifdef N5_HAS_NPU
                            N5_DEC_REAP_NPU_MOE(0);
#endif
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

            /* Overlap CPU sh_w2_col BEFORE waiting on async Hexagon v79 Dual-Chip MoE! */
            if (!sh2_done && sh2_defer_sp) {
                double ts2 = n5_now_s();
                n5_q4_col_sparse_gemv(m, &b->sh_w2_col, sc->sh_h, sc->sh_out);
                sh2_done = 1;
                m->t_npu_dense += n5_now_s() - ts2;
            }

#ifdef N5_HAS_NPU
            N5_DEC_REAP_NPU_MOE(1);
            #undef N5_DEC_REAP_NPU_MOE
#endif
            for (int i = 0; i < n_hits; i++) m->ecache.pinned[hit_slots[i]] = 0;

            /* Overlap rmsnorm(z_acc) + b->up Q8 GEMV behind NPU sh_w2 BEFORE calling tile32_finish! */
            n5_rmsnorm(sc->z_acc, b->rnorm, sc->z_norm, N5_LATENT_DIM, N5_RMS_EPS);
            n5_q8_gemv(m, &b->up, sc->z_norm, sc->routed_out);

            if (!sh2_done) {
                double ts2 = n5_now_s();
                if (sh2_defer_sp) {
                    n5_q4_col_sparse_gemv(m, &b->sh_w2_col, sc->sh_h, sc->sh_out);
                }
#ifdef N5_HAS_NPU
                else if (sh2_async) {
                    if (n5_npu_tile32_finish(&m->npu, N5_DIM, Q4_NPU_IO_Y_OFF, sc->sh_out) != 0)
                        n5_q4_gemv(m, &b->sh_w2, sc->sh_h, sc->sh_out);
                }
#endif
                else {
                    n5_q4_gemv(m, &b->sh_w2, sc->sh_h, sc->sh_out);
                }
                m->t_npu_dense += n5_now_s() - ts2;
            }

            for (int i = 0; i < N5_DIM; i++) sc->sh_out[i] += sc->routed_out[i];
            n5_wide_write(streams, b->ffn_w, b->ffn_ret, sc->sh_out);
        }

        if (m->parity_streams) {
            memcpy(m->parity_streams + (size_t)bi * N5_N_STREAMS * N5_DIM, streams, sizeof(streams));
        }
    }

    m->pos++;
    n5_wide_read_norm(streams, m->final_r, m->final_norm, sc->x_att);
    memcpy(m->last_h_trunk, sc->x_att, sizeof(m->last_h_trunk));
    if (m->prefill_h_ring && m->prefill_h_cnt < m->prefill_h_cap) {
        memcpy(m->prefill_h_ring + (size_t)m->prefill_h_cnt * N5_DIM, sc->x_att, N5_DIM * sizeof(float));
        m->prefill_h_cnt++;
    }
    if (!compute_logits) return 0;

    n5_compute_lm_head_b1(m, sc->x_att);
    return 0;
}

static int n5_forward_token(n5_model_t *m, int32_t tok_id, int compute_logits) {
    return n5_forward_token_emb(m, tok_id, NULL, compute_logits);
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

#define N5_PF_RING N5_LA_TOTAL /* Dalga 4: 40-slot ION ring (reuses unified 50-slot ION pool, 0 temp malloc!) */

/* CSR Layer-Outer Wave Worker: processes ALL tokens assigned to each unique expert in 4-token bursts! */
typedef struct {
    int            is_q233;
    int            N;
    int            n_exps;
    const uint8_t *const *exp_ptrs;
    const int     *exp_ids;
    const int     *exp_off;
    const int     *exp_cnt;
    const uint16_t *csr_toks;
    const float   *csr_ws;
    const float   *L_zin;
    const n5_zquant_t *L_zq;
    float         *tzacc; /* [nt][N][768] */
    atomic_int     next_e;
} n5_lo_wave_t;

static void n5_lo_wave_worker(int tid, int nt, void *ctx) {
    (void)nt;
    n5_lo_wave_t *j = (n5_lo_wave_t *)ctx;
    float *zl = j->tzacc + (size_t)tid * (size_t)j->N * N5_LATENT_DIM;
    for (;;) {
        int idx = atomic_fetch_add_explicit(&j->next_e, 1, memory_order_relaxed);
        if (idx >= j->n_exps) break;
        int e = j->exp_ids[idx];
        const uint8_t *eb = j->exp_ptrs[idx];
        int base = j->exp_off[e];
        int cnt  = j->exp_cnt[e];
        for (int c0 = 0; c0 < cnt; c0 += 4) {
            int nb = (cnt - c0 < 4) ? (cnt - c0) : 4;
            const float *zf[4]; const n5_zquant_t *zq[4]; float rw[4]; float *zd[4];
            for (int k = 0; k < nb; k++) {
                int t = (int)j->csr_toks[base + c0 + k];
                zf[k] = j->L_zin + (size_t)t * N5_LATENT_DIM;
                zq[k] = &j->L_zq[t];
                rw[k] = j->csr_ws[base + c0 + k];
                zd[k] = zl + (size_t)t * N5_LATENT_DIM;
            }
            n5_expert_multi_b4(eb, j->is_q233, nb, zf, zq, rw, zd, NULL, NULL);
        }
    }
}

/* True Layer-Outer Full-Prompt Prefill (N >= 96, macro-windows up to 1024 tokens):
 * Holds Wide-Residual 3-stream activations in BF16 (18 KB/tok = 18 MiB @ 1024 tok) and sweeps each
 * MoE layer's unique experts AT MOST ONCE in strictly ascending LBA order (<= 26.47 GiB total vs 300 GiB!). */
static int n5_prefill_layer_outer_vis(n5_model_t *m, const int32_t *toks, int n_toks,
                                      const float *vis_embs, int n_vis,
                                      int compute_last_logits, const _Atomic int *abort_ptr) {
    int nt = m->pool.nt > 0 ? m->pool.nt : 1;
    int W_max = 1024;
    int C_max = N5_PREFILL_MAX_C;
    int W_alloc = (n_toks < W_max) ? n_toks : W_max;

    /* Drain lookahead cleanly so we can reuse all 40 ION m->la_ptrs[0..39] with 0 extra ring allocation! */
    n5_iopool_wait_all(&m->iopool);
    for (int bk = 0; bk < N5_LA_BANKS; bk++) m->la_bank_cnt[bk] = 0;
    for (int i = 0; i < N5_LA_TOTAL; i++) atomic_store_explicit(&m->la_done[i], 1, memory_order_relaxed);
    n5_gdp_sync_to_cpu(m);

    uint16_t    *L_streams = (uint16_t *)malloc((size_t)W_alloc * N5_N_STREAMS * N5_DIM * sizeof(uint16_t));
    float       *L_zin     = (float *)malloc((size_t)W_alloc * N5_LATENT_DIM * sizeof(float));
    float       *L_zacc    = (float *)malloc((size_t)W_alloc * N5_LATENT_DIM * sizeof(float));
    float       *L_tzacc   = (float *)malloc((size_t)nt * (size_t)W_alloc * N5_LATENT_DIM * sizeof(float));
    n5_zquant_t *L_zq      = (n5_zquant_t *)malloc((size_t)W_alloc * sizeof(n5_zquant_t));
    uint16_t    *tok_exp   = (uint16_t *)malloc((size_t)W_alloc * N5_TOP_K * sizeof(uint16_t));
    float       *tok_w     = (float *)malloc((size_t)W_alloc * N5_TOP_K * sizeof(float));
    uint16_t    *csr_toks  = (uint16_t *)malloc((size_t)W_alloc * N5_TOP_K * sizeof(uint16_t));
    float       *csr_ws    = (float *)malloc((size_t)W_alloc * N5_TOP_K * sizeof(float));

    float       *B_streams = (float *)malloc((size_t)C_max * N5_N_STREAMS * N5_DIM * sizeof(float));
    float       *B_x       = (float *)malloc((size_t)C_max * N5_DIM * sizeof(float));
    float       *B_xsc     = (float *)malloc((size_t)C_max * N5_DIM * sizeof(float));
    float       *B_qkvg    = (float *)malloc((size_t)C_max * N5_GDP_QKVG_DIM * sizeof(float));
    float       *B_mid     = (float *)malloc((size_t)C_max * N5_FFN_DIM * sizeof(float));
    float       *B_out     = (float *)malloc((size_t)C_max * N5_DIM * sizeof(float));
    float       *B_out2    = (float *)malloc((size_t)C_max * N5_DIM * sizeof(float));
    float       *B_znorm   = (float *)malloc((size_t)C_max * N5_LATENT_DIM * sizeof(float));
    float       *B_gate    = (float *)malloc((size_t)C_max * N5_N_EXPERTS * sizeof(float));
    float       *B_db      = (float *)malloc((size_t)C_max * 96u * sizeof(float));
    float       *B_ikw     = (float *)malloc((size_t)C_max * 132u * sizeof(float));
    float       *B_iq      = (float *)malloc((size_t)C_max * 512u * sizeof(float));
    int8_t      *B_q8q     = (int8_t *)malloc((size_t)C_max * N5_DIM);
    float       *B_q8s     = (float *)malloc((size_t)C_max * (N5_DIM / 64u) * sizeof(float));
    uint16_t    *B_bf16    = (uint16_t *)malloc((size_t)C_max * N5_DIM * sizeof(uint16_t));

    if (!L_streams || !L_zin || !L_zacc || !L_tzacc || !L_zq || !tok_exp || !tok_w || !csr_toks || !csr_ws ||
        !B_streams || !B_x || !B_xsc || !B_qkvg || !B_mid || !B_out || !B_out2 || !B_znorm || !B_gate ||
        !B_db || !B_ikw || !B_iq || !B_q8q || !B_q8s || !B_bf16) {
        free(L_streams); free(L_zin); free(L_zacc); free(L_tzacc); free(L_zq); free(tok_exp); free(tok_w);
        free(csr_toks); free(csr_ws); free(B_streams); free(B_x); free(B_xsc); free(B_qkvg); free(B_mid);
        free(B_out); free(B_out2); free(B_znorm); free(B_gate); free(B_db); free(B_ikw); free(B_iq);
        free(B_q8q); free(B_q8s); free(B_bf16);
        return -2;
    }

    int rc_all = 0;
    double pf_t_npu = 0.0, pf_t_gdp = 0.0, pf_t_moe = 0.0, pf_t_ufs = 0.0;
    uint64_t pf_n_hits = 0, pf_n_cold = 0, pf_npu_exp = 0;
#ifdef N5_HAS_NPU
    uint64_t hmx_ok0 = m->npu.hmx_ok, hmx_fb0 = m->npu.hmx_fb;
#endif
    int vis_idx = 0;
    for (int woff = 0; woff < n_toks; woff += W_max) {
        int N = (n_toks - woff < W_max) ? (n_toks - woff) : W_max;
        int base_pos = m->pos;

        uint16_t emb[N5_DIM];
        for (int t = 0; t < N; t++) {
            int32_t tid = toks[woff + t];
            if (tid == N5_TOK_IMG && vis_embs && vis_idx < n_vis) {
                n5_f32_to_bf16_buf(vis_embs + (size_t)(vis_idx++) * N5_DIM, emb, N5_DIM);
            } else {
                if (tid < 0 || tid >= N5_VOCAB) tid = N5_TOK_UNK;
                if (n5_file_pread(&m->embed_file, emb, sizeof(emb), (uint64_t)tid * sizeof(emb)) != 0) {
                    rc_all = -3; goto lo_done;
                }
            }
            uint16_t *dst = L_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
            memcpy(dst,              emb, sizeof(emb));
            memcpy(dst + N5_DIM,     emb, sizeof(emb));
            memcpy(dst + 2 * N5_DIM, emb, sizeof(emb));
        }

        int exp_cnt[N5_N_EXPERTS], exp_off[N5_N_EXPERTS + 1], exp_cur[N5_N_EXPERTS];
        for (int bi = 0; bi < N5_N_BLOCKS; bi++) {
            if (abort_ptr && atomic_load(abort_ptr)) { rc_all = 1; goto lo_done; }
            const n5_block_t *b = &m->blocks[bi];

            int hit_ids[N5_N_EXPERTS], hit_slots[N5_N_EXPERTS], n_hits = 0;
            const uint8_t *hit_ptrs[N5_N_EXPERTS];
            int cold_list[N5_N_EXPERTS], n_cold = 0;
            atomic_int ring_done[N5_PF_RING];
            int ring_exp[N5_PF_RING];
            int ring_sub = 0;

            /* 1. Shortcut MoE Prologue over ALL N tokens BEFORE Mixer -> starts UFS sweep immediately! */
            if (b->fkind == 'E') {
                memset(exp_cnt, 0, sizeof(exp_cnt));
                for (int s0 = 0; s0 < N; s0 += C_max) {
                    int B = (N - s0 < C_max) ? (N - s0) : C_max;
                    for (int t = 0; t < B; t++) {
                        const uint16_t *ls = L_streams + (size_t)(s0 + t) * N5_N_STREAMS * N5_DIM;
                        float *bs = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                        for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) bs[i] = n5_bf16_to_f32(ls[i]);
                        n5_wide_read_norm((const float (*)[N5_DIM])bs, b->sc_r, b->sc_norm, B_xsc + (size_t)t * N5_DIM);
                    }
                    if (!m->parity_streams && b->gate_q8.w) n5_q8_gemm(m, &b->gate_q8, B, B_xsc, B_gate, B_q8q, B_q8s);
                    else n5_bf16_gemm(m, &b->gate, B, B_xsc, B_gate, B_bf16);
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
                        int gt = s0 + t;
                        for (int k = 0; k < N5_TOP_K; k++) {
                            int e = tids[k];
                            tok_exp[(size_t)gt * N5_TOP_K + k] = (uint16_t)e;
                            tok_w[(size_t)gt * N5_TOP_K + k]   = tw[k] * inv;
                            exp_cnt[e]++;
                        }
                    }
                    n5_q8_gemm(m, &b->down, B, B_xsc, L_zin + (size_t)s0 * N5_LATENT_DIM, B_q8q, B_q8s);
                    for (int t = 0; t < B; t++) {
                        n5_quantize_z768(L_zin + (size_t)(s0 + t) * N5_LATENT_DIM, m->exp_fmt == N5_EXP_FMT_Q233_5L, &L_zq[s0 + t]);
                    }
                }
                int run_off = 0;
                for (int e = 0; e < N5_N_EXPERTS; e++) { exp_off[e] = run_off; exp_cur[e] = run_off; run_off += exp_cnt[e]; }
                exp_off[N5_N_EXPERTS] = run_off;
                for (int gt = 0; gt < N; gt++) {
                    for (int k = 0; k < N5_TOP_K; k++) {
                        int e = (int)tok_exp[(size_t)gt * N5_TOP_K + k];
                        int p = exp_cur[e]++;
                        csr_toks[p] = (uint16_t)gt;
                        csr_ws[p]   = tok_w[(size_t)gt * N5_TOP_K + k];
                    }
                }
                for (int e = 0; e < N5_N_EXPERTS; e++) {
                    if (exp_cnt[e] == 0) continue;
                    int gexp = b->moe_idx * N5_N_EXPERTS + e;
                    int touches = exp_cnt[e] < 4 ? exp_cnt[e] : 4;
                    for (int c = 0; c < touches; c++) n5_ecache_touch(&m->ecache, gexp);
                    int slot = m->ecache.exp_to_slot[gexp];
                    if (slot >= 0) {
                        m->ecache.last_use[slot] = m->ecache.tick;
                        m->ecache.pinned[slot] = 1;
                        m->ecache.hits += (uint64_t)exp_cnt[e];
                        hit_ids[n_hits] = e; hit_slots[n_hits] = slot;
                        hit_ptrs[n_hits] = m->ecache.slot_ptrs[slot];
                        n_hits++;
                    } else {
                        m->ecache.misses += (uint64_t)exp_cnt[e];
                        cold_list[n_cold++] = e;
                    }
                }
                for (int s = 0; s < N5_PF_RING; s++) {
                    if (ring_sub < n_cold) {
                        int e = cold_list[ring_sub++];
                        ring_exp[s] = e;
                        m->la_dirty[s] = 1;
                        atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                        n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + e, 1, 0, m->la_ptrs[s], &ring_done[s], NULL);
                    } else {
                        ring_exp[s] = -1;
                        atomic_store_explicit(&ring_done[s], 2, memory_order_relaxed);
                    }
                }
                if (ring_sub > 0) n5_iopool_wake(&m->iopool);
                pf_n_hits += (uint64_t)n_hits;
                pf_n_cold += (uint64_t)n_cold;
            }

            /* 2. Mixer (GDP / DSA) across ALL N tokens in C=64 HMX slices (UFS streaming behind this!) */
            for (int s0 = 0; s0 < N; s0 += C_max) {
                int B = (N - s0 < C_max) ? (N - s0) : C_max;
                for (int t = 0; t < B; t++) {
                    const uint16_t *ls = L_streams + (size_t)(s0 + t) * N5_N_STREAMS * N5_DIM;
                    float *bs = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                    for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) bs[i] = n5_bf16_to_f32(ls[i]);
                    n5_wide_read_norm((const float (*)[N5_DIM])bs, b->att_r, b->att_norm, B_x + (size_t)t * N5_DIM);
                }
                if (b->mkind == 'M') {
                    double t0 = n5_now_s();
                    n5_q4_gemm(m, &b->gdp_qkvg, B, B_x, B_qkvg);
                    pf_t_npu += n5_now_s() - t0;
                    double t1 = n5_now_s();
                    n5_bf16_gemm(m, &b->gdp_db, B, B_x, B_db, B_bf16);
                    int gi = b->gdp_idx;
                    n5_gdp_batch_job_t gj = {
                        B_qkvg, B_db, b->gdp_conv, b->gdp_alog, b->gdp_dtbias, b->gdp_onorm,
                        n5_gdp_layer_conv_host(m, gi),
                        n5_gdp_layer_s_host(m, gi),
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
                    n5_bf16_gemm(m, &b->idx_wkw, B, B_x, B_ikw, B_bf16);
                    /* Dalga 4: Batched DSA idx_wqb GEMM (reads 24 MiB ONCE per chunk vs 3.07 GiB @ N=128!) */
                    int pos0 = base_pos + s0;
                    int t_idx0 = (pos0 + B > N5_IDX_TOPK) ? ((N5_IDX_TOPK > pos0) ? (N5_IDX_TOPK - pos0) : 0) : B;
                    if (t_idx0 < B) {
                        int n_idx = B - t_idx0;
                        for (int k = 0; k < n_idx; k++) {
                            n5_layernorm(B_x + (size_t)(t_idx0 + k) * N5_DIM, b->idx_qn_w, b->idx_qn_b,
                                         B_out + (size_t)k * N5_DIM, N5_DIM, N5_IDX_EPS);
                        }
                        n5_bf16_gemm(m, &b->idx_wqb, n_idx, B_out, B_iq + (size_t)t_idx0 * 512u, B_bf16);
                    }
                    int sel_buf[N5_IDX_TOPK];
                    for (int t = 0; t < B; t++) {
                        int n_sel = 0; const int *sel = NULL;
                        const float *piq = (t >= t_idx0) ? (B_iq + (size_t)t * 512u) : NULL;
                        n5_dsa_prepare_indexer_ex2(m, b, B_x + (size_t)t * N5_DIM, B_ikw + (size_t)t * 132u,
                                                   piq, base_pos + s0 + t, sel_buf, &n_sel, &sel);
                        n5_dsa_attend(m, b, base_pos + s0 + t, B_qkvg + (size_t)t * N5_DSA_QKV_DIM,
                                      n_sel, sel, B_mid + (size_t)t * N5_DSA_Q_DIM);
                    }
                    pf_t_gdp += n5_now_s() - t1;
                    double t2 = n5_now_s();
                    n5_q4_gemm(m, &b->dsa_wo, B, B_mid, B_out);
                    pf_t_npu += n5_now_s() - t2;
                }
                for (int t = 0; t < B; t++) {
                    float *bs = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                    n5_wide_write((float (*)[N5_DIM])bs, b->att_w, b->att_ret, B_out + (size_t)t * N5_DIM);
                    uint16_t *ls = L_streams + (size_t)(s0 + t) * N5_N_STREAMS * N5_DIM;
                    for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) ls[i] = n5_f32_to_bf16(bs[i]);
                }
            }

            /* 3. FFN ('-' or Layer-Outer Single-Sweep MoE 'E') */
            if (b->fkind == '-') {
                for (int s0 = 0; s0 < N; s0 += C_max) {
                    int B = (N - s0 < C_max) ? (N - s0) : C_max;
                    for (int t = 0; t < B; t++) {
                        const uint16_t *ls = L_streams + (size_t)(s0 + t) * N5_N_STREAMS * N5_DIM;
                        float *bs = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                        for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) bs[i] = n5_bf16_to_f32(ls[i]);
                        n5_wide_read_norm((const float (*)[N5_DIM])bs, b->ffn_r, b->ffn_norm, B_x + (size_t)t * N5_DIM);
                    }
                    double tf0 = n5_now_s();
                    n5_q4_gemm(m, &b->ffn_w1, B, B_x, B_mid);
                    n5_clamped_relu2_buf(B_mid, (size_t)B * N5_FFN_DIM);
                    if (b->ffn_w2_col.w && !b->ffn_w2a.tile32_va) {
                        /* Dalga 2B: HMX linear Q4_g64 for B>=16 (2x 6144 halves) or column-outer batched CPU GEMM! */
                        int did_hmx_ffn = 0;
#ifdef N5_HAS_NPU
                        if (B >= 16 && m->npu.enabled && m->npu.hmx_enabled && b->ffn_w2a.w && b->ffn_w2b.w) {
                            float *ha = B_qkvg, *hb = B_qkvg + (size_t)B * 6144u;
                            for (int t = 0; t < B; t++) {
                                memcpy(ha + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM, 6144u * sizeof(float));
                                memcpy(hb + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM + 6144u, 6144u * sizeof(float));
                            }
                            if (n5_npu_q4_linear_hmx(&m->npu, &b->ffn_w2a, B, ha, B_out) == 0 &&
                                n5_npu_q4_linear_hmx(&m->npu, &b->ffn_w2b, B, hb, B_out2) == 0) {
                                n5_advise_q4_dontneed(m, &b->ffn_w2a, 0, b->ffn_w2a.M);
                                n5_advise_q4_dontneed(m, &b->ffn_w2b, 0, b->ffn_w2b.M);
                                for (int t = 0; t < B; t++) {
                                    float *o1 = B_out + (size_t)t * N5_DIM, *o2 = B_out2 + (size_t)t * N5_DIM;
                                    for (int i = 0; i < N5_DIM; i++) o1[i] += o2[i];
                                }
                                did_hmx_ffn = 1;
                            }
                        }
#endif
                        if (!did_hmx_ffn) {
                            n5_q4_col_sparse_gemm(m, &b->ffn_w2_col, NULL, B, B_mid, B_out);
                        }
                        pf_t_npu += n5_now_s() - tf0;
                        for (int t = 0; t < B; t++) {
                            float *bs = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                            n5_wide_write((float (*)[N5_DIM])bs, b->ffn_w, b->ffn_ret, B_out + (size_t)t * N5_DIM);
                            uint16_t *ls = L_streams + (size_t)(s0 + t) * N5_N_STREAMS * N5_DIM;
                            for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) ls[i] = n5_f32_to_bf16(bs[i]);
                        }
                    } else {
                        float *ha = B_qkvg, *hb = B_qkvg + (size_t)B * 6144u;
                        for (int t = 0; t < B; t++) {
                            memcpy(ha + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM, 6144u * sizeof(float));
                            memcpy(hb + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM + 6144u, 6144u * sizeof(float));
                        }
                        n5_q4_gemm(m, &b->ffn_w2a, B, ha, B_out);
                        n5_q4_gemm(m, &b->ffn_w2b, B, hb, B_out2);
                        pf_t_npu += n5_now_s() - tf0;
                        for (int t = 0; t < B; t++) {
                            float *o1 = B_out + (size_t)t * N5_DIM, *o2 = B_out2 + (size_t)t * N5_DIM;
                            for (int i = 0; i < N5_DIM; i++) o1[i] += o2[i];
                            float *bs = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                            n5_wide_write((float (*)[N5_DIM])bs, b->ffn_w, b->ffn_ret, o1);
                            uint16_t *ls = L_streams + (size_t)(s0 + t) * N5_N_STREAMS * N5_DIM;
                            for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) ls[i] = n5_f32_to_bf16(bs[i]);
                        }
                    }
                }
            } else if (b->fkind == 'E') {
                memset(L_tzacc, 0, (size_t)nt * (size_t)N * N5_LATENT_DIM * sizeof(float));
                /* Dalga 4: Dual-Chip Multi-Expert Prefill MoE — pipelines BOTH Tier-1 ION hits AND ~50%
                 * of incoming cold ION ring experts on Hexagon v79 concurrently with 6 Oryon cores! */
                int t2_ids[N5_N_EXPERTS], n_t2 = 0;
                const uint8_t *t2_ptrs[N5_N_EXPERTS];
                uint8_t ring_on_npu[N5_PF_RING];
                memset(ring_on_npu, 0, sizeof(ring_on_npu));
                int npu_cold_busy = 0;
                (void)ring_on_npu; (void)npu_cold_busy;
#ifdef N5_HAS_NPU
                n5_pf_npu_t pf_npu; memset(&pf_npu, 0, sizeof(pf_npu));
                pf_npu.npu = &m->npu; pf_npu.ec = &m->ecache; pf_npu.is_csr = 1;
                pf_npu.cnt_i32 = exp_cnt; pf_npu.off_i32 = exp_off;
                pf_npu.csr_toks = csr_toks; pf_npu.csr_ws = csr_ws;
                pf_npu.z_in_all = L_zin; pf_npu.tzacc0 = L_tzacc; pf_npu.cur_heavy_c0 = -1;
                int use_pf_npu = (m->npu.enabled && !m->no_npu_moe && m->exp_fmt == N5_EXP_FMT_Q233_5L &&
                                  (m->ecache.n_t1 > 0 || m->cold_la_ion));
                for (int i = 0; i < n_hits; i++) {
                    if (use_pf_npu && hit_slots[i] < m->ecache.n_t1) {
                        pf_npu.t1_ids[pf_npu.n_t1]   = hit_ids[i];
                        pf_npu.t1_slots[pf_npu.n_t1] = hit_slots[i];
                        pf_npu.n_t1++;
                    } else {
                        t2_ids[n_t2]  = hit_ids[i];
                        t2_ptrs[n_t2] = hit_ptrs[i];
                        n_t2++;
                    }
                }
                pf_npu.back = pf_npu.n_t1;
                if (pf_npu.n_t1 > 0) n5_pf_npu_launch(&pf_npu, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty);
                #define N5_LO_REAP_NPU(BLK_) do { \
                    int _dc_s[Q4_N5_Q233_MAX_EXP], _dc_e[Q4_N5_Q233_MAX_EXP], _dc_n = 0; \
                    n5_pf_npu_poll(&pf_npu, (BLK_), m->la_va, m->la_fd, m->la_fd_off, m->la_dirty, \
                                   _dc_s, _dc_e, &_dc_n); \
                    if (_dc_n > 0) { \
                        int _rf = 0; \
                        for (int _di = 0; _di < _dc_n; _di++) { \
                            int _s = _dc_s[_di], _e = _dc_e[_di]; \
                            if (ring_on_npu[_s]) { ring_on_npu[_s] = 0; npu_cold_busy--; } \
                            int _gexp = b->moe_idx * N5_N_EXPERTS + _e; \
                            if (m->ecache.used_slots < m->ecache.n_slots || exp_cnt[_e] >= 3) { \
                                n5_admit_la_slot(m, _gexp, _s); \
                            } \
                            cold_rem--; \
                            if (ring_sub < n_cold) { \
                                int _ne = cold_list[ring_sub++]; \
                                ring_exp[_s] = _ne; \
                                m->la_dirty[_s] = 1; \
                                atomic_store_explicit(&ring_done[_s], 0, memory_order_relaxed); \
                                n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + _ne, 1, 0, m->la_ptrs[_s], &ring_done[_s], NULL); \
                                _rf = 1; \
                            } else ring_exp[_s] = -1; \
                        } \
                        if (_rf) n5_iopool_wake(&m->iopool); \
                    } \
                    if (pf_npu.failed && npu_cold_busy > 0) { \
                        if (pf_npu.cur_is_cold && pf_npu.cur_n_exp == 1 && pf_npu.cur_heavy_c0 > pf_npu.cur_nb) { \
                            int _fs = pf_npu.cur_slots[0], _fe = pf_npu.cur_exps[0]; \
                            int _fb = exp_off[_fe], _fc = exp_cnt[_fe]; \
                            int _cs = pf_npu.cur_heavy_c0 - pf_npu.cur_nb; \
                            for (int _c0 = _cs; _c0 < _fc; _c0 += 4) { \
                                int _nb = (_fc - _c0 < 4) ? (_fc - _c0) : 4; \
                                const float *_zf[4]; const n5_zquant_t *_zq[4]; float _rw[4]; float *_zd[4]; \
                                for (int _k = 0; _k < _nb; _k++) { \
                                    int _t = (int)csr_toks[_fb + _c0 + _k]; \
                                    _zf[_k] = L_zin + (size_t)_t * N5_LATENT_DIM; \
                                    _zq[_k] = &L_zq[_t]; _rw[_k] = csr_ws[_fb + _c0 + _k]; \
                                    _zd[_k] = L_tzacc + (size_t)_t * N5_LATENT_DIM; \
                                } \
                                n5_run_expert_multi_parallel(m, m->la_ptrs[_fs], _nb, _zf, _zq, _rw, _zd); \
                            } \
                            ring_on_npu[_fs] = 0; npu_cold_busy--; cold_rem--; \
                            if (ring_sub < n_cold) { \
                                int _ne = cold_list[ring_sub++]; ring_exp[_fs] = _ne; m->la_dirty[_fs] = 1; \
                                atomic_store_explicit(&ring_done[_fs], 0, memory_order_relaxed); \
                                n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + _ne, 1, 0, m->la_ptrs[_fs], &ring_done[_fs], NULL); \
                                n5_iopool_wake(&m->iopool); \
                            } else ring_exp[_fs] = -1; \
                        } \
                        for (int _rs = 0; _rs < N5_PF_RING; _rs++) ring_on_npu[_rs] = 0; \
                        npu_cold_busy = 0; \
                    } \
                } while (0)
#else
                for (int i = 0; i < n_hits; i++) { t2_ids[n_t2] = hit_ids[i]; t2_ptrs[n_t2] = hit_ptrs[i]; n_t2++; }
#endif
                if (n_t2 > 0) {
                    double tm0 = n5_now_s();
                    n5_lo_wave_t lw = { m->exp_fmt == N5_EXP_FMT_Q233_5L, N, n_t2, t2_ptrs, t2_ids,
                                        exp_off, exp_cnt, csr_toks, csr_ws, L_zin, L_zq, L_tzacc, 0 };
                    n5_pool_run(&m->pool, n5_lo_wave_worker, &lw);
                    pf_t_moe += n5_now_s() - tm0;
#ifdef N5_HAS_NPU
                    if (pf_npu.n_t1 > 0) {
                        int _ds[Q4_N5_Q233_MAX_EXP], _de[Q4_N5_Q233_MAX_EXP], _dn = 0;
                        n5_pf_npu_poll(&pf_npu, 0, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty, _ds, _de, &_dn);
                    }
#endif
                }
                int cold_rem = n_cold;
                while (cold_rem > 0) {
#ifdef N5_HAS_NPU
                    if (use_pf_npu) N5_LO_REAP_NPU(0);
                    if (cold_rem <= 0) break;
#endif
                    const uint8_t *w_ptrs[N5_PF_RING];
                    int w_ids[N5_PF_RING], w_slots[N5_PF_RING];
                    int wn = 0;
                    for (int s = 0; s < N5_PF_RING; s++) {
                        if (ring_exp[s] < 0 || ring_on_npu[s]) continue;
                        int st = atomic_load_explicit(&ring_done[s], memory_order_acquire);
                        if (st != 0) {
                            if (st == 1) { w_ptrs[wn] = m->la_ptrs[s]; w_ids[wn] = ring_exp[s]; w_slots[wn] = s; wn++; }
                            else {
                                cold_rem--;
                                if (ring_sub < n_cold) {
                                    int ne = cold_list[ring_sub++];
                                    ring_exp[s] = ne;
                                    m->la_dirty[s] = 1;
                                    atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                                    n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + ne, 1, 0, m->la_ptrs[s], &ring_done[s], NULL);
                                    n5_iopool_wake(&m->iopool);
                                } else ring_exp[s] = -1;
                            }
                        }
                    }
#ifdef N5_HAS_NPU
                    /* Dispatch ~50% of ready cold ION ring slots to Hexagon v79 once T1 queue is drained! */
                    if (m->cold_la_ion && use_pf_npu && !pf_npu.in_flight && !pf_npu.failed &&
                        pf_npu.front >= pf_npu.back && pf_npu.cur_heavy_c0 < 0 && wn >= 2) {
                        int n_offer = (wn + 1) / 2;
                        int taken = n5_pf_npu_launch_cold(&pf_npu, w_ids, w_slots, n_offer,
                                                          m->la_va, m->la_fd, m->la_fd_off, m->la_dirty);
                        if (taken > 0) {
                            for (int i = 0; i < taken; i++) { ring_on_npu[w_slots[i]] = 1; npu_cold_busy++; }
                            for (int i = taken; i < wn; i++) {
                                w_ptrs[i - taken]  = w_ptrs[i];
                                w_ids[i - taken]   = w_ids[i];
                                w_slots[i - taken] = w_slots[i];
                            }
                            wn -= taken;
                        }
                    }
#endif
                    int cpu_avail_cold = cold_rem - npu_cold_busy;
                    if (cpu_avail_cold <= 0) {
#ifdef N5_HAS_NPU
                        N5_LO_REAP_NPU(1);
#endif
                        continue;
                    }
                    int want_wn = (cpu_avail_cold >= nt) ? nt : cpu_avail_cold;
                    if (wn >= want_wn) {
                        double tm0 = n5_now_s();
                        if (wn < nt) {
                            for (int i = 0; i < wn; i++) {
                                int e = w_ids[i], base = exp_off[e], cnt = exp_cnt[e];
                                for (int c0 = 0; c0 < cnt; c0 += 4) {
                                    int nb = (cnt - c0 < 4) ? (cnt - c0) : 4;
                                    const float *zf[4]; const n5_zquant_t *zq[4]; float rw[4]; float *zd[4];
                                    for (int k = 0; k < nb; k++) {
                                        int t = (int)csr_toks[base + c0 + k];
                                        zf[k] = L_zin + (size_t)t * N5_LATENT_DIM;
                                        zq[k] = &L_zq[t];
                                        rw[k] = csr_ws[base + c0 + k];
                                        zd[k] = L_tzacc + (size_t)t * N5_LATENT_DIM;
                                    }
                                    n5_run_expert_multi_parallel(m, w_ptrs[i], nb, zf, zq, rw, zd);
                                }
                            }
                        } else {
                            n5_lo_wave_t lw = { m->exp_fmt == N5_EXP_FMT_Q233_5L, N, wn, w_ptrs, w_ids,
                                                exp_off, exp_cnt, csr_toks, csr_ws, L_zin, L_zq, L_tzacc, 0 };
                            n5_pool_run(&m->pool, n5_lo_wave_worker, &lw);
                        }
                        pf_t_moe += n5_now_s() - tm0;
                        int refilled = 0;
                        for (int i = 0; i < wn; i++) {
                            int s = w_slots[i], e = w_ids[i];
                            int gexp = b->moe_idx * N5_N_EXPERTS + e;
                            if (m->ecache.used_slots < m->ecache.n_slots || exp_cnt[e] >= 3) {
                                n5_admit_la_slot(m, gexp, s);
                            }
                            cold_rem--;
                            if (ring_sub < n_cold) {
                                int ne = cold_list[ring_sub++];
                                ring_exp[s] = ne;
                                m->la_dirty[s] = 1;
                                atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                                n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + ne, 1, 0, m->la_ptrs[s], &ring_done[s], NULL);
                                refilled = 1;
                            } else ring_exp[s] = -1;
                        }
                        if (refilled) n5_iopool_wake(&m->iopool);
                    } else {
                        double tw0 = n5_now_s();
                        while (1) {
#ifdef N5_HAS_NPU
                            if (use_pf_npu) {
                                int prev_rem = cold_rem;
                                N5_LO_REAP_NPU(0);
                                if (cold_rem != prev_rem || pf_npu.failed) break;
                            }
#endif
                            int ready_now = 0;
                            for (int s = 0; s < N5_PF_RING; s++)
                                if (ring_exp[s] >= 0 && !ring_on_npu[s] &&
                                    atomic_load_explicit(&ring_done[s], memory_order_acquire) != 0) ready_now++;
                            if (ready_now >= want_wn) break;
                            n5_cpu_relax();
                        }
                        pf_t_ufs += n5_now_s() - tw0;
                    }
                }
#ifdef N5_HAS_NPU
                if (use_pf_npu) {
                    /* Work-steal remaining Tier-1 hits from back on Oryon CPU while Hexagon v79 finishes front! */
                    while (pf_npu.front < pf_npu.back) {
                        int _ds[Q4_N5_Q233_MAX_EXP], _de[Q4_N5_Q233_MAX_EXP], _dn = 0;
                        n5_pf_npu_poll(&pf_npu, 0, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty, _ds, _de, &_dn);
                        if (pf_npu.front >= pf_npu.back) break;
                        int st_i = --pf_npu.back;
                        int e = pf_npu.t1_ids[st_i];
                        const uint8_t *ep = m->ecache.slot_ptrs[pf_npu.t1_slots[st_i]];
                        int base = exp_off[e], cnt = exp_cnt[e];
                        double tm0 = n5_now_s();
                        for (int c0 = 0; c0 < cnt; c0 += 4) {
                            int nb = (cnt - c0 < 4) ? (cnt - c0) : 4;
                            const float *zf[4]; const n5_zquant_t *zq[4]; float rw[4]; float *zd[4];
                            for (int k = 0; k < nb; k++) {
                                int t = (int)csr_toks[base + c0 + k];
                                zf[k] = L_zin + (size_t)t * N5_LATENT_DIM;
                                zq[k] = &L_zq[t];
                                rw[k] = csr_ws[base + c0 + k];
                                zd[k] = L_tzacc + (size_t)t * N5_LATENT_DIM;
                            }
                            n5_run_expert_multi_parallel(m, ep, nb, zf, zq, rw, zd);
                        }
                        pf_t_moe += n5_now_s() - tm0;
                    }
                    while (pf_npu.in_flight || (!pf_npu.failed && (pf_npu.cur_heavy_c0 >= 0 && pf_npu.cur_heavy_c0 < pf_npu.cur_heavy_cnt))) {
                        int _ds[Q4_N5_Q233_MAX_EXP], _de[Q4_N5_Q233_MAX_EXP], _dn = 0;
                        n5_pf_npu_poll(&pf_npu, 1, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty, _ds, _de, &_dn);
                        if (!pf_npu.in_flight && !pf_npu.failed)
                            n5_pf_npu_launch(&pf_npu, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty);
                        if (pf_npu.failed) break;
                    }
                    if (pf_npu.failed && !pf_npu.cur_is_cold && pf_npu.cur_n_exp > 0) {
                        for (int fi = 0; fi < pf_npu.cur_n_exp; fi++) {
                            int e = pf_npu.cur_exps[fi];
                            const uint8_t *ep = m->ecache.slot_ptrs[pf_npu.cur_slots[fi]];
                            int base = exp_off[e], cnt = exp_cnt[e];
                            int c_start = (pf_npu.cur_heavy_c0 >= 0) ? (pf_npu.cur_heavy_c0 - pf_npu.cur_nb) : 0;
                            if (c_start < 0) c_start = 0;
                            for (int c0 = c_start; c0 < cnt; c0 += 4) {
                                int nb = (cnt - c0 < 4) ? (cnt - c0) : 4;
                                const float *zf[4]; const n5_zquant_t *zq[4]; float rw[4]; float *zd[4];
                                for (int k = 0; k < nb; k++) {
                                    int t = (int)csr_toks[base + c0 + k];
                                    zf[k] = L_zin + (size_t)t * N5_LATENT_DIM;
                                    zq[k] = &L_zq[t];
                                    rw[k] = csr_ws[base + c0 + k];
                                    zd[k] = L_tzacc + (size_t)t * N5_LATENT_DIM;
                                }
                                n5_run_expert_multi_parallel(m, ep, nb, zf, zq, rw, zd);
                            }
                        }
                    }
                    pf_npu_exp += pf_npu.exp_done;
                    m->npu_exp_cnt += pf_npu.exp_done;
                }
                #undef N5_LO_REAP_NPU
#endif
                for (int i = 0; i < n_hits; i++) m->ecache.pinned[hit_slots[i]] = 0;

                /* Reduce thread-local z_acc -> L_zacc */
                memset(L_zacc, 0, (size_t)N * N5_LATENT_DIM * sizeof(float));
                for (int tid = 0; tid < nt; tid++) {
                    const float *src = L_tzacc + (size_t)tid * (size_t)N * N5_LATENT_DIM;
                    size_t n_el = (size_t)N * N5_LATENT_DIM;
                    for (size_t i = 0; i < n_el; i++) L_zacc[i] += src[i];
                }
                /* Shared expert + b->up Q8 GEMM + residual write in C=64 HMX slices */
                for (int s0 = 0; s0 < N; s0 += C_max) {
                    int B = (N - s0 < C_max) ? (N - s0) : C_max;
                    for (int t = 0; t < B; t++) {
                        const uint16_t *ls = L_streams + (size_t)(s0 + t) * N5_N_STREAMS * N5_DIM;
                        float *bs = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                        for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) bs[i] = n5_bf16_to_f32(ls[i]);
                        n5_wide_read_norm((const float (*)[N5_DIM])bs, b->ffn_r, b->ffn_norm, B_x + (size_t)t * N5_DIM);
                        n5_rmsnorm(L_zacc + (size_t)(s0 + t) * N5_LATENT_DIM, b->rnorm,
                                   B_znorm + (size_t)t * N5_LATENT_DIM, N5_LATENT_DIM, N5_RMS_EPS);
                    }
                    double tsh0 = n5_now_s();
                    n5_q4_gemm(m, &b->sh_w1, B, B_x, B_mid);
                    n5_clamped_relu2_buf(B_mid, (size_t)B * N5_EXP_HIDDEN);
                    if (b->sh_w2_col.w && !b->sh_w2.tile32_va) {
                        n5_q4_col_sparse_gemm(m, &b->sh_w2_col, &b->sh_w2, B, B_mid, B_out);
                    } else {
                        n5_q4_gemm(m, &b->sh_w2, B, B_mid, B_out);
                    }
                    pf_t_npu += n5_now_s() - tsh0;
                    n5_q8_gemm(m, &b->up, B, B_znorm, B_out2, B_q8q, B_q8s);
                    for (int t = 0; t < B; t++) {
                        float *so = B_out + (size_t)t * N5_DIM, *ro = B_out2 + (size_t)t * N5_DIM;
                        for (int i = 0; i < N5_DIM; i++) so[i] += ro[i];
                        float *bs = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                        n5_wide_write((float (*)[N5_DIM])bs, b->ffn_w, b->ffn_ret, so);
                        uint16_t *ls = L_streams + (size_t)(s0 + t) * N5_N_STREAMS * N5_DIM;
                        for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) ls[i] = n5_f32_to_bf16(bs[i]);
                    }
                }
            }
        }
        m->pos += N;

        if (m->prefill_h_ring) {
            float tmp_s[N5_N_STREAMS][N5_DIM];
            for (int t = 0; t < N && m->prefill_h_cnt < m->prefill_h_cap; t++) {
                const uint16_t *ls = L_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
                for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) ((float *)tmp_s)[i] = n5_bf16_to_f32(ls[i]);
                n5_wide_read_norm(tmp_s, m->final_r, m->final_norm,
                                  m->prefill_h_ring + (size_t)m->prefill_h_cnt * N5_DIM);
                m->prefill_h_cnt++;
            }
        }
        if (compute_last_logits && (woff + N == n_toks)) {
            float tmp_s[N5_N_STREAMS][N5_DIM];
            const uint16_t *ls = L_streams + (size_t)(N - 1) * N5_N_STREAMS * N5_DIM;
            for (int i = 0; i < N5_N_STREAMS * N5_DIM; i++) ((float *)tmp_s)[i] = n5_bf16_to_f32(ls[i]);
            n5_wide_read_norm(tmp_s, m->final_r, m->final_norm, m->sc->x_att);
            memcpy(m->last_h_trunk, m->sc->x_att, sizeof(m->last_h_trunk));
            n5_compute_lm_head_b1(m, m->sc->x_att);
        }
    }
lo_done:
    n5_gdp_mark_cpu_dirty(m);
    n5_iopool_wait_all(&m->iopool);
    for (int i = 0; i < N5_LA_TOTAL; i++) atomic_store_explicit(&m->la_done[i], 1, memory_order_relaxed);
#ifdef N5_HAS_NPU
    fprintf(stderr, "[N5-PF-LO] N=%d npu=%.2fs gdp_dsa=%.2fs moe_cpu=%.2fs ufs_wait=%.2fs | uniq_hits=%llu(npu=%llu) uniq_cold=%llu | hmx=%llu/%llu\n",
            n_toks, pf_t_npu, pf_t_gdp, pf_t_moe, pf_t_ufs,
            (unsigned long long)pf_n_hits, (unsigned long long)pf_npu_exp, (unsigned long long)pf_n_cold,
            (unsigned long long)(m->npu.hmx_ok - hmx_ok0),
            (unsigned long long)((m->npu.hmx_ok - hmx_ok0) + (m->npu.hmx_fb - hmx_fb0)));
#else
    (void)pf_npu_exp;
    fprintf(stderr, "[N5-PF-LO] N=%d npu=%.2fs gdp_dsa=%.2fs moe_cpu=%.2fs ufs_wait=%.2fs | uniq_hits=%llu uniq_cold=%llu\n",
            n_toks, pf_t_npu, pf_t_gdp, pf_t_moe, pf_t_ufs,
            (unsigned long long)pf_n_hits, (unsigned long long)pf_n_cold);
#endif
    free(L_streams); free(L_zin); free(L_zacc); free(L_tzacc); free(L_zq); free(tok_exp); free(tok_w);
    free(csr_toks); free(csr_ws); free(B_streams); free(B_x); free(B_xsc); free(B_qkvg); free(B_mid);
    free(B_out); free(B_out2); free(B_znorm); free(B_gate); free(B_db); free(B_ikw); free(B_iq);
    free(B_q8q); free(B_q8s); free(B_bf16);
    return rc_all;
}

static int n5_prefill_batch_vis(n5_model_t *m, const int32_t *toks, int n_toks,
                                const float *vis_embs, int n_vis,
                                int compute_last_logits, const _Atomic int *abort_ptr) {
    if (n_toks <= 0) return 0;
    if (m->pos + n_toks > m->max_seq) return -1;
    if (n_toks <= 3) {
        int vi = 0;
        for (int i = 0; i < n_toks; i++) {
            if (abort_ptr && atomic_load(abort_ptr)) return 1;
            const float *ve = (toks[i] == N5_TOK_IMG && vis_embs && vi < n_vis) ? (vis_embs + (size_t)(vi++) * N5_DIM) : NULL;
            int rc = n5_forward_token_emb(m, toks[i], ve, compute_last_logits && (i == n_toks - 1));
            if (rc != 0) return rc;
        }
        return 0;
    }
    if (n_toks >= 96 && !m->parity_streams) {
        return n5_prefill_layer_outer_vis(m, toks, n_toks, vis_embs, n_vis, compute_last_logits, abort_ptr);
    }

    /* Drain any pending decode lookahead so we reuse all 40 ION m->la_ptrs[0..39] with 0 extra malloc! */
    n5_iopool_wait_all(&m->iopool);
    for (int bk = 0; bk < N5_LA_BANKS; bk++) m->la_bank_cnt[bk] = 0;
    for (int i = 0; i < N5_LA_TOTAL; i++) atomic_store_explicit(&m->la_done[i], 1, memory_order_relaxed);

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
    float *B_ikw     = (float *)malloc((size_t)C_max * 132u * sizeof(float));
    float *B_iq      = (float *)malloc((size_t)C_max * 512u * sizeof(float));
    int8_t *B_q8q    = (int8_t *)malloc((size_t)C_max * N5_DIM);
    float *B_q8s     = (float *)malloc((size_t)C_max * (N5_DIM / 64u) * sizeof(float));
    uint16_t *B_bf16 = (uint16_t *)malloc((size_t)C_max * N5_DIM * sizeof(uint16_t));
    n5_zquant_t *B_zq = (n5_zquant_t *)malloc((size_t)C_max * sizeof(n5_zquant_t));
    uint8_t (*exp_toks)[N5_PREFILL_MAX_C] = (uint8_t (*)[N5_PREFILL_MAX_C])malloc((size_t)N5_N_EXPERTS * sizeof(*exp_toks));
    float   (*exp_ws)[N5_PREFILL_MAX_C]   = (float   (*)[N5_PREFILL_MAX_C])malloc((size_t)N5_N_EXPERTS * sizeof(*exp_ws));
    if (!B_streams || !B_x || !B_xsc || !B_qkvg || !B_mid || !B_out || !B_out2 || !B_zin || !B_zacc ||
        !B_znorm || !B_tzacc || !B_gate || !B_db || !B_ikw || !B_iq || !B_q8q || !B_q8s || !B_bf16 || !B_zq ||
        !exp_toks || !exp_ws) {
        free(B_streams); free(B_x); free(B_xsc); free(B_qkvg); free(B_mid); free(B_out); free(B_out2);
        free(B_zin); free(B_zacc); free(B_znorm); free(B_tzacc); free(B_gate); free(B_db); free(B_ikw); free(B_iq);
        free(B_q8q); free(B_q8s); free(B_bf16); free(B_zq); free(exp_toks); free(exp_ws);
        return -2;
    }

    int rc_all = 0;
    double pf_t_npu = 0.0, pf_t_gdp = 0.0, pf_t_moe = 0.0, pf_t_ufs = 0.0;
    uint64_t pf_n_hits = 0, pf_n_cold = 0, pf_npu_exp = 0;
#ifdef N5_HAS_NPU
    uint64_t hmx_ok0 = m->npu.hmx_ok, hmx_fb0 = m->npu.hmx_fb;
#endif
    int vis_idx = 0;
    for (int off = 0; off < n_toks; off += C_max) {
        int B = (n_toks - off < C_max) ? (n_toks - off) : C_max;
        if (B <= 3) {
            /* Tail chunk B=1..3 delegates directly to 3-way overlapped n5_forward_token_emb! */
            for (int t = 0; t < B; t++) {
                int32_t tid = toks[off + t];
                const float *ve = (tid == N5_TOK_IMG && vis_embs && vis_idx < n_vis)
                                  ? (vis_embs + (size_t)(vis_idx++) * N5_DIM) : NULL;
                rc_all = n5_forward_token_emb(m, tid, ve, compute_last_logits && (off + t == n_toks - 1));
                if (rc_all != 0) goto done;
            }
            continue;
        }
        int base_pos = m->pos;
        n5_gdp_sync_to_cpu(m);

        uint16_t emb[N5_DIM];
        for (int t = 0; t < B; t++) {
            int32_t tid = toks[off + t];
            float *st = B_streams + (size_t)t * N5_N_STREAMS * N5_DIM;
            if (tid == N5_TOK_IMG && vis_embs && vis_idx < n_vis) {
                const float *ve = vis_embs + (size_t)(vis_idx++) * N5_DIM;
                memcpy(st,              ve, N5_DIM * sizeof(float));
                memcpy(st + N5_DIM,     ve, N5_DIM * sizeof(float));
                memcpy(st + 2 * N5_DIM, ve, N5_DIM * sizeof(float));
            } else {
                if (tid < 0 || tid >= N5_VOCAB) tid = N5_TOK_UNK;
                if (n5_file_pread(&m->embed_file, emb, sizeof(emb), (uint64_t)tid * sizeof(emb)) != 0) {
                    rc_all = -3; goto done;
                }
                for (int i = 0; i < N5_DIM; i++) {
                    float v = n5_bf16_to_f32(emb[i]);
                    st[i] = st[N5_DIM + i] = st[2 * N5_DIM + i] = v;
                }
            }
        }

        uint8_t exp_cnt[N5_N_EXPERTS];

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
                /* Single batched Q8 (I8MM, BF16 evicted!) or BF16 GEMM for all B router gates! */
                if (!m->parity_streams && b->gate_q8.w) n5_q8_gemm(m, &b->gate_q8, B, B_xsc, B_gate, B_q8q, B_q8s);
                else n5_bf16_gemm(m, &b->gate, B, B_xsc, B_gate, B_bf16);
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
                        m->la_dirty[s] = 1;
                        atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                        n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + e, 1, 0, m->la_ptrs[s], &ring_done[s], NULL);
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
                    n5_gdp_layer_conv_host(m, gi),
                    n5_gdp_layer_s_host(m, gi),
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
                n5_bf16_gemm(m, &b->idx_wkw, B, B_x, B_ikw, B_bf16);
                /* Dalga 4: Batched DSA idx_wqb GEMM (reads 24 MiB ONCE per chunk vs B x 24 MiB!) */
                int t_idx0 = (base_pos + B > N5_IDX_TOPK) ? ((N5_IDX_TOPK > base_pos) ? (N5_IDX_TOPK - base_pos) : 0) : B;
                if (t_idx0 < B) {
                    int n_idx = B - t_idx0;
                    for (int k = 0; k < n_idx; k++) {
                        n5_layernorm(B_x + (size_t)(t_idx0 + k) * N5_DIM, b->idx_qn_w, b->idx_qn_b,
                                     B_out + (size_t)k * N5_DIM, N5_DIM, N5_IDX_EPS);
                    }
                    n5_bf16_gemm(m, &b->idx_wqb, n_idx, B_out, B_iq + (size_t)t_idx0 * 512u, B_bf16);
                }
                int sel_buf[N5_IDX_TOPK];
                for (int t = 0; t < B; t++) {
                    int n_sel = 0; const int *sel = NULL;
                    const float *piq = (t >= t_idx0) ? (B_iq + (size_t)t * 512u) : NULL;
                    n5_dsa_prepare_indexer_ex2(m, b, B_x + (size_t)t * N5_DIM, B_ikw + (size_t)t * 132u,
                                               piq, base_pos + t, sel_buf, &n_sel, &sel);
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
                if (b->ffn_w2_col.w && !b->ffn_w2a.tile32_va) {
                    int did_hmx_ffn = 0;
#ifdef N5_HAS_NPU
                    if (B >= 16 && m->npu.enabled && m->npu.hmx_enabled && b->ffn_w2a.w && b->ffn_w2b.w) {
                        float *ha = B_qkvg, *hb = B_qkvg + (size_t)B * 6144u;
                        for (int t = 0; t < B; t++) {
                            memcpy(ha + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM, 6144u * sizeof(float));
                            memcpy(hb + (size_t)t * 6144u, B_mid + (size_t)t * N5_FFN_DIM + 6144u, 6144u * sizeof(float));
                        }
                        if (n5_npu_q4_linear_hmx(&m->npu, &b->ffn_w2a, B, ha, B_out) == 0 &&
                            n5_npu_q4_linear_hmx(&m->npu, &b->ffn_w2b, B, hb, B_out2) == 0) {
                            n5_advise_q4_dontneed(m, &b->ffn_w2a, 0, b->ffn_w2a.M);
                            n5_advise_q4_dontneed(m, &b->ffn_w2b, 0, b->ffn_w2b.M);
                            for (int t = 0; t < B; t++) {
                                float *o1 = B_out + (size_t)t * N5_DIM, *o2 = B_out2 + (size_t)t * N5_DIM;
                                for (int i = 0; i < N5_DIM; i++) o1[i] += o2[i];
                            }
                            did_hmx_ffn = 1;
                        }
                    }
#endif
                    if (!did_hmx_ffn) {
                        n5_q4_col_sparse_gemm(m, &b->ffn_w2_col, NULL, B, B_mid, B_out);
                    }
                    for (int t = 0; t < B; t++) {
                        n5_wide_write((float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                      b->ffn_w, b->ffn_ret, B_out + (size_t)t * N5_DIM);
                    }
                } else {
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
                }
            } else if (b->fkind == 'E') {
                for (int t = 0; t < B; t++) {
                    n5_wide_read_norm((const float (*)[N5_DIM])(B_streams + (size_t)t * N5_N_STREAMS * N5_DIM),
                                      b->ffn_r, b->ffn_norm, B_x + (size_t)t * N5_DIM);
                }
                double t_sh0 = n5_now_s();
                n5_q4_gemm(m, &b->sh_w1, B, B_x, B_mid);
                n5_clamped_relu2_buf(B_mid, (size_t)B * N5_EXP_HIDDEN);
                if (b->sh_w2_col.w && !b->sh_w2.tile32_va) {
                    n5_q4_col_sparse_gemm(m, &b->sh_w2_col, &b->sh_w2, B, B_mid, B_out);
                } else {
                    n5_q4_gemm(m, &b->sh_w2, B, B_mid, B_out);
                }
                pf_t_npu += n5_now_s() - t_sh0;

                memset(B_tzacc, 0, (size_t)nt * (size_t)B * N5_LATENT_DIM * sizeof(float));

                /* Dalga 4: Dual-Chip Multi-Expert Prefill MoE — pipelines Tier-1 ION hits AND ~50%
                 * of incoming cold ION ring experts on Hexagon v79 concurrently with 6 Oryon cores! */
                int t2_ids[N5_N_EXPERTS], n_t2 = 0;
                const uint8_t *t2_ptrs[N5_N_EXPERTS];
                uint8_t ring_on_npu[N5_PF_RING];
                memset(ring_on_npu, 0, sizeof(ring_on_npu));
                int npu_cold_busy = 0;
                (void)ring_on_npu; (void)npu_cold_busy;
#ifdef N5_HAS_NPU
                n5_pf_npu_t pf_npu; memset(&pf_npu, 0, sizeof(pf_npu));
                pf_npu.npu = &m->npu; pf_npu.ec = &m->ecache; pf_npu.is_csr = 0;
                pf_npu.cnt_u8 = exp_cnt; pf_npu.toks_u8 = exp_toks; pf_npu.ws_2d = exp_ws;
                pf_npu.z_in_all = B_zin; pf_npu.tzacc0 = B_tzacc; pf_npu.cur_heavy_c0 = -1;
                int use_pf_npu = (m->npu.enabled && !m->no_npu_moe && m->exp_fmt == N5_EXP_FMT_Q233_5L &&
                                  (m->ecache.n_t1 > 0 || m->cold_la_ion));
                for (int i = 0; i < n_hits; i++) {
                    if (use_pf_npu && hit_slots[i] < m->ecache.n_t1) {
                        pf_npu.t1_ids[pf_npu.n_t1]   = hit_ids[i];
                        pf_npu.t1_slots[pf_npu.n_t1] = hit_slots[i];
                        pf_npu.n_t1++;
                    } else {
                        t2_ids[n_t2]  = hit_ids[i];
                        t2_ptrs[n_t2] = hit_ptrs[i];
                        n_t2++;
                    }
                }
                pf_npu.back = pf_npu.n_t1;
                if (pf_npu.n_t1 > 0) n5_pf_npu_launch(&pf_npu, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty);
                #define N5_PF_REAP_NPU(BLK_) do { \
                    int _dc_s[Q4_N5_Q233_MAX_EXP], _dc_e[Q4_N5_Q233_MAX_EXP], _dc_n = 0; \
                    n5_pf_npu_poll(&pf_npu, (BLK_), m->la_va, m->la_fd, m->la_fd_off, m->la_dirty, \
                                   _dc_s, _dc_e, &_dc_n); \
                    if (_dc_n > 0) { \
                        int _rf = 0; \
                        for (int _di = 0; _di < _dc_n; _di++) { \
                            int _s = _dc_s[_di], _e = _dc_e[_di]; \
                            if (ring_on_npu[_s]) { ring_on_npu[_s] = 0; npu_cold_busy--; } \
                            int _gexp = b->moe_idx * N5_N_EXPERTS + _e; \
                            if (m->ecache.used_slots < m->ecache.n_slots || exp_cnt[_e] >= 2) { \
                                n5_admit_la_slot(m, _gexp, _s); \
                            } \
                            cold_rem--; \
                            if (ring_submitted < n_cold) { \
                                int _ne = cold_list[ring_submitted++]; \
                                ring_exp[_s] = _ne; \
                                m->la_dirty[_s] = 1; \
                                atomic_store_explicit(&ring_done[_s], 0, memory_order_relaxed); \
                                n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + _ne, 1, 0, m->la_ptrs[_s], &ring_done[_s], NULL); \
                                _rf = 1; \
                            } else ring_exp[_s] = -1; \
                        } \
                        if (_rf) n5_iopool_wake(&m->iopool); \
                    } \
                    if (pf_npu.failed && npu_cold_busy > 0) { \
                        if (pf_npu.cur_is_cold && pf_npu.cur_n_exp == 1 && pf_npu.cur_heavy_c0 > pf_npu.cur_nb) { \
                            int _fs = pf_npu.cur_slots[0], _fe = pf_npu.cur_exps[0]; \
                            int _fc = exp_cnt[_fe], _cs = pf_npu.cur_heavy_c0 - pf_npu.cur_nb; \
                            for (int _c0 = _cs; _c0 < _fc; _c0 += 4) { \
                                int _nb = (_fc - _c0 < 4) ? (_fc - _c0) : 4; \
                                const float *_zf[4]; const n5_zquant_t *_zq[4]; float _rw[4]; float *_zd[4]; \
                                for (int _k = 0; _k < _nb; _k++) { \
                                    int _t = exp_toks[_fe][_c0 + _k]; \
                                    _zf[_k] = B_zin + (size_t)_t * N5_LATENT_DIM; \
                                    _zq[_k] = &B_zq[_t]; _rw[_k] = exp_ws[_fe][_c0 + _k]; \
                                    _zd[_k] = B_tzacc + (size_t)_t * N5_LATENT_DIM; \
                                } \
                                n5_run_expert_multi_parallel(m, m->la_ptrs[_fs], _nb, _zf, _zq, _rw, _zd); \
                            } \
                            ring_on_npu[_fs] = 0; npu_cold_busy--; cold_rem--; \
                            if (ring_submitted < n_cold) { \
                                int _ne = cold_list[ring_submitted++]; ring_exp[_fs] = _ne; m->la_dirty[_fs] = 1; \
                                atomic_store_explicit(&ring_done[_fs], 0, memory_order_relaxed); \
                                n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + _ne, 1, 0, m->la_ptrs[_fs], &ring_done[_fs], NULL); \
                                n5_iopool_wake(&m->iopool); \
                            } else ring_exp[_fs] = -1; \
                        } \
                        for (int _rs = 0; _rs < N5_PF_RING; _rs++) ring_on_npu[_rs] = 0; \
                        npu_cold_busy = 0; \
                    } \
                } while (0)
#else
                for (int i = 0; i < n_hits; i++) { t2_ids[n_t2] = hit_ids[i]; t2_ptrs[n_t2] = hit_ptrs[i]; n_t2++; }
#endif

                /* 1. Whole-Expert Multi-Token Wave over Tier-2 RAM-hit experts (1 single barrier!) */
                if (n_t2 > 0) {
                    double tm0 = n5_now_s();
                    n5_pf_wave_t pw = {
                        m->exp_fmt == N5_EXP_FMT_Q233_5L, B, n_t2, t2_ptrs, exp_cnt,
                        exp_toks, exp_ws, t2_ids, B_zin, B_zq, B_tzacc, 0
                    };
                    n5_pool_run(&m->pool, n5_pf_wave_worker, &pw);
                    pf_t_moe += n5_now_s() - tm0;
#ifdef N5_HAS_NPU
                    if (pf_npu.n_t1 > 0) {
                        int _ds[Q4_N5_Q233_MAX_EXP], _de[Q4_N5_Q233_MAX_EXP], _dn = 0;
                        n5_pf_npu_poll(&pf_npu, 0, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty, _ds, _de, &_dn);
                    }
#endif
                }

                /* 2. Continuous 40-Slot ION Streaming Cold Wave (Dual-Chip Hexagon v79 || 6 Oryon cores!) */
                int cold_rem = n_cold;
                while (cold_rem > 0) {
#ifdef N5_HAS_NPU
                    if (use_pf_npu) N5_PF_REAP_NPU(0);
                    if (cold_rem <= 0) break;
#endif
                    const uint8_t *w_ptrs[N5_PF_RING];
                    int w_ids[N5_PF_RING], w_slots[N5_PF_RING];
                    int wn = 0;
                    for (int s = 0; s < N5_PF_RING; s++) {
                        if (ring_exp[s] < 0 || ring_on_npu[s]) continue;
                        int st = atomic_load_explicit(&ring_done[s], memory_order_acquire);
                        if (st != 0) {
                            if (st == 1) {
                                w_ptrs[wn] = m->la_ptrs[s];
                                w_ids[wn]  = ring_exp[s];
                                w_slots[wn] = s;
                                wn++;
                            } else {
                                cold_rem--;
                                if (ring_submitted < n_cold) {
                                    int ne = cold_list[ring_submitted++];
                                    ring_exp[s] = ne;
                                    m->la_dirty[s] = 1;
                                    atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                                    n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + ne, 1, 0, m->la_ptrs[s], &ring_done[s], NULL);
                                    n5_iopool_wake(&m->iopool);
                                } else {
                                    ring_exp[s] = -1;
                                }
                            }
                        }
                    }
#ifdef N5_HAS_NPU
                    if (m->cold_la_ion && use_pf_npu && !pf_npu.in_flight && !pf_npu.failed &&
                        pf_npu.front >= pf_npu.back && pf_npu.cur_heavy_c0 < 0 && wn >= 2) {
                        int n_offer = (wn + 1) / 2;
                        int taken = n5_pf_npu_launch_cold(&pf_npu, w_ids, w_slots, n_offer,
                                                          m->la_va, m->la_fd, m->la_fd_off, m->la_dirty);
                        if (taken > 0) {
                            for (int i = 0; i < taken; i++) { ring_on_npu[w_slots[i]] = 1; npu_cold_busy++; }
                            for (int i = taken; i < wn; i++) {
                                w_ptrs[i - taken]  = w_ptrs[i];
                                w_ids[i - taken]   = w_ids[i];
                                w_slots[i - taken] = w_slots[i];
                            }
                            wn -= taken;
                        }
                    }
#endif
                    int cpu_avail_cold = cold_rem - npu_cold_busy;
                    if (cpu_avail_cold <= 0) {
#ifdef N5_HAS_NPU
                        N5_PF_REAP_NPU(1);
#endif
                        continue;
                    }
                    int want_wn = (cpu_avail_cold >= nt) ? nt : cpu_avail_cold;
                    if (wn >= want_wn) {
                        double tm0 = n5_now_s();
                        if (wn < nt) {
                            for (int i = 0; i < wn; i++) {
                                int e = w_ids[i];
                                int cnt = exp_cnt[e];
                                for (int c0 = 0; c0 < cnt; c0 += 4) {
                                    int nb = (cnt - c0 < 4) ? (cnt - c0) : 4;
                                    const float *zf[4]; const n5_zquant_t *zq[4]; float rw[4]; float *zd[4];
                                    for (int k = 0; k < nb; k++) {
                                        int t = exp_toks[e][c0 + k];
                                        zf[k] = B_zin + (size_t)t * N5_LATENT_DIM;
                                        zq[k] = &B_zq[t];
                                        rw[k] = exp_ws[e][c0 + k];
                                        zd[k] = B_tzacc + (size_t)t * N5_LATENT_DIM;
                                    }
                                    n5_run_expert_multi_parallel(m, w_ptrs[i], nb, zf, zq, rw, zd);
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
                                n5_admit_la_slot(m, gexp, s);
                            }
                            cold_rem--;
                            if (ring_submitted < n_cold) {
                                int ne = cold_list[ring_submitted++];
                                ring_exp[s] = ne;
                                m->la_dirty[s] = 1;
                                atomic_store_explicit(&ring_done[s], 0, memory_order_relaxed);
                                n5_iopool_enqueue(&m->iopool, b->moe_idx * N5_N_EXPERTS + ne, 1, 0, m->la_ptrs[s], &ring_done[s], NULL);
                                refilled = 1;
                            } else {
                                ring_exp[s] = -1;
                            }
                        }
                        if (refilled) n5_iopool_wake(&m->iopool);
                    } else {
                        double tw0 = n5_now_s();
                        while (1) {
#ifdef N5_HAS_NPU
                            if (use_pf_npu) {
                                int prev_rem = cold_rem;
                                N5_PF_REAP_NPU(0);
                                if (cold_rem != prev_rem || pf_npu.failed) break;
                            }
#endif
                            int ready_now = 0;
                            for (int s = 0; s < N5_PF_RING; s++) {
                                if (ring_exp[s] >= 0 && !ring_on_npu[s] &&
                                    atomic_load_explicit(&ring_done[s], memory_order_acquire) != 0) ready_now++;
                            }
                            if (ready_now >= want_wn) break;
                            n5_cpu_relax();
                        }
                        pf_t_ufs += n5_now_s() - tw0;
                    }
                }
#ifdef N5_HAS_NPU
                if (use_pf_npu) {
                    while (pf_npu.front < pf_npu.back) {
                        int _ds[Q4_N5_Q233_MAX_EXP], _de[Q4_N5_Q233_MAX_EXP], _dn = 0;
                        n5_pf_npu_poll(&pf_npu, 0, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty, _ds, _de, &_dn);
                        if (pf_npu.front >= pf_npu.back) break;
                        int st_i = --pf_npu.back;
                        int e = pf_npu.t1_ids[st_i];
                        const uint8_t *ep = m->ecache.slot_ptrs[pf_npu.t1_slots[st_i]];
                        int cnt = exp_cnt[e];
                        double tm0 = n5_now_s();
                        for (int c0 = 0; c0 < cnt; c0 += 4) {
                            int nb = (cnt - c0 < 4) ? (cnt - c0) : 4;
                            const float *zf[4]; const n5_zquant_t *zq[4]; float rw[4]; float *zd[4];
                            for (int k = 0; k < nb; k++) {
                                int t = exp_toks[e][c0 + k];
                                zf[k] = B_zin + (size_t)t * N5_LATENT_DIM;
                                zq[k] = &B_zq[t];
                                rw[k] = exp_ws[e][c0 + k];
                                zd[k] = B_tzacc + (size_t)t * N5_LATENT_DIM;
                            }
                            n5_run_expert_multi_parallel(m, ep, nb, zf, zq, rw, zd);
                        }
                        pf_t_moe += n5_now_s() - tm0;
                    }
                    while (pf_npu.in_flight || (!pf_npu.failed && (pf_npu.cur_heavy_c0 >= 0 && pf_npu.cur_heavy_c0 < pf_npu.cur_heavy_cnt))) {
                        int _ds[Q4_N5_Q233_MAX_EXP], _de[Q4_N5_Q233_MAX_EXP], _dn = 0;
                        n5_pf_npu_poll(&pf_npu, 1, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty, _ds, _de, &_dn);
                        if (!pf_npu.in_flight && !pf_npu.failed)
                            n5_pf_npu_launch(&pf_npu, m->la_va, m->la_fd, m->la_fd_off, m->la_dirty);
                        if (pf_npu.failed) break;
                    }
                    if (pf_npu.failed && !pf_npu.cur_is_cold && pf_npu.cur_n_exp > 0) {
                        for (int fi = 0; fi < pf_npu.cur_n_exp; fi++) {
                            int e = pf_npu.cur_exps[fi];
                            const uint8_t *ep = m->ecache.slot_ptrs[pf_npu.cur_slots[fi]];
                            int cnt = exp_cnt[e];
                            int c_start = (pf_npu.cur_heavy_c0 >= 0) ? (pf_npu.cur_heavy_c0 - pf_npu.cur_nb) : 0;
                            if (c_start < 0) c_start = 0;
                            for (int c0 = c_start; c0 < cnt; c0 += 4) {
                                int nb = (cnt - c0 < 4) ? (cnt - c0) : 4;
                                const float *zf[4]; const n5_zquant_t *zq[4]; float rw[4]; float *zd[4];
                                for (int k = 0; k < nb; k++) {
                                    int t = exp_toks[e][c0 + k];
                                    zf[k] = B_zin + (size_t)t * N5_LATENT_DIM;
                                    zq[k] = &B_zq[t];
                                    rw[k] = exp_ws[e][c0 + k];
                                    zd[k] = B_tzacc + (size_t)t * N5_LATENT_DIM;
                                }
                                n5_run_expert_multi_parallel(m, ep, nb, zf, zq, rw, zd);
                            }
                        }
                    }
                    pf_npu_exp += pf_npu.exp_done;
                    m->npu_exp_cnt += pf_npu.exp_done;
                }
                #undef N5_PF_REAP_NPU
#endif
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
        n5_gdp_mark_cpu_dirty(m);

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
            n5_wide_read_norm((const float (*)[N5_DIM])(B_streams + (size_t)(B - 1) * N5_N_STREAMS * N5_DIM),
                              m->final_r, m->final_norm, m->sc->x_att);
            memcpy(m->last_h_trunk, m->sc->x_att, sizeof(m->last_h_trunk));
            n5_compute_lm_head_b1(m, m->sc->x_att);
        }
    }
done:
    n5_iopool_wait_all(&m->iopool);
    for (int i = 0; i < N5_LA_TOTAL; i++) atomic_store_explicit(&m->la_done[i], 1, memory_order_relaxed);
#ifdef N5_HAS_NPU
    fprintf(stderr, "[N5-PF] npu=%.2fs gdp_dsa=%.2fs moe_cpu=%.2fs ufs_wait=%.2fs | uniq_hits=%llu(npu=%llu) uniq_cold=%llu | hmx=%llu/%llu\n",
            pf_t_npu, pf_t_gdp, pf_t_moe, pf_t_ufs,
            (unsigned long long)pf_n_hits, (unsigned long long)pf_npu_exp, (unsigned long long)pf_n_cold,
            (unsigned long long)(m->npu.hmx_ok - hmx_ok0),
            (unsigned long long)((m->npu.hmx_ok - hmx_ok0) + (m->npu.hmx_fb - hmx_fb0)));
#else
    (void)pf_npu_exp;
    fprintf(stderr, "[N5-PF] npu=%.2fs gdp_dsa=%.2fs moe_cpu=%.2fs ufs_wait=%.2fs | uniq_hits=%llu uniq_cold=%llu\n",
            pf_t_npu, pf_t_gdp, pf_t_moe, pf_t_ufs,
            (unsigned long long)pf_n_hits, (unsigned long long)pf_n_cold);
#endif
    free(B_streams); free(B_x); free(B_xsc); free(B_qkvg); free(B_mid); free(B_out); free(B_out2);
    free(B_zin); free(B_zacc); free(B_znorm); free(B_tzacc); free(B_gate); free(B_db); free(B_ikw); free(B_iq);
    free(B_q8q); free(B_q8s); free(B_bf16); free(B_zq); free(exp_toks); free(exp_ws);
    return rc_all;
}

static inline int n5_prefill_batch_ex(n5_model_t *m, const int32_t *toks, int n_toks,
                                      int compute_last_logits, const _Atomic int *abort_ptr) {
    return n5_prefill_batch_vis(m, toks, n_toks, NULL, 0, compute_last_logits, abort_ptr);
}

static inline int n5_prefill_batch(n5_model_t *m, const int32_t *toks, int n_toks, int compute_last_logits) {
    return n5_prefill_batch_vis(m, toks, n_toks, NULL, 0, compute_last_logits, NULL);
}

/* ---------------- Full-Vocab Zero-Truncation min_p + temp Sampling (NEON Accelerated!) ---------------- */
static inline float n5_randf(uint64_t *rng) {
    uint64_t x = *rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    *rng = x;
    return (float)((x >> 40) * (1.0 / 16777216.0));
}

static int32_t n5_sample(n5_model_t *m, const float *logits, float temp, float min_p) {
    int32_t best = 0;
    float max_l = logits[0];
#if defined(__aarch64__)
    float32x4_t vmax0 = vdupq_n_f32(-1e30f), vmax1 = vdupq_n_f32(-1e30f);
    for (int i = 0; i < N5_VOCAB; i += 8) {
        vmax0 = vmaxq_f32(vmax0, vld1q_f32(logits + i));
        vmax1 = vmaxq_f32(vmax1, vld1q_f32(logits + i + 4));
    }
    max_l = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
    for (int i = 0; i < N5_VOCAB; i++) {
        if (logits[i] >= max_l) { best = i; break; }
    }
#else
    for (int i = 1; i < N5_VOCAB; i++) {
        if (logits[i] > max_l) { max_l = logits[i]; best = i; }
    }
#endif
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

#include "nemo5_vision.h"

/* Convenience wrappers: automatically use Hexagon v79 HMX FP16 linear Q4_g64 when NPU is active! */
static inline int n5_vision_encode_model_ex(n5_model_t *m, const char *vis_path,
                                            const uint8_t *rgb, int src_w, int src_h,
                                            const _Atomic int *abort_ptr,
                                            float **out_embs, int *out_hm, int *out_wm) {
    if (!m) return -1;
#ifdef N5_HAS_NPU
    n5v_hmx_fn_t v_hmx = (m->npu.enabled && m->npu.hmx_enabled) ? n5_npu_q4_linear_hmx : NULL;
    void *v_ctx = v_hmx ? (void *)&m->npu : NULL;
#else
    n5v_hmx_fn_t v_hmx = NULL; void *v_ctx = NULL;
#endif
    return n5_vision_encode_rgb_ex(&m->pool, vis_path, rgb, src_w, src_h, v_hmx, v_ctx, abort_ptr, out_embs, out_hm, out_wm);
}

static inline int n5_vision_encode_model(n5_model_t *m, const char *vis_path,
                                         const uint8_t *rgb, int src_w, int src_h,
                                         float **out_embs, int *out_hm, int *out_wm) {
    return n5_vision_encode_model_ex(m, vis_path, rgb, src_w, src_h, NULL, out_embs, out_hm, out_wm);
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
    n5_w1_job_t w1j = { mx_s0, NULL, z, &zq, h, nz, 0, 0 };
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
    /* Also zero out 10% of w2_wrs to test dead-neuron skipping end-to-end! */
    for (int r = 0; r < N5_EXP_HIDDEN; r += 10) {
        ((uint16_t *)(q2_s1 + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES))[r] = 0;
    }
    n5_quantize_z768(z, 1, &zq);
    const uint16_t *w2_wrs_t = (const uint16_t *)(q2_s1 + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES);
    n5_w1_job_t qw1 = { q2_s0, w2_wrs_t, z, &zq, h, nz, 0, 0 };
    n5_pool_run(&pool, n5_q233_w1_worker, &qw1);
    int qnnz = atomic_load(&qw1.nz_cnt);
    memset(y_col, 0, sizeof(y_col));
    n5_w2_job_t qw2 = { q2_s1, h, nz, qnnz, 0.316f, y_col, 0 };
    n5_pool_run(&pool, n5_q233_w2_col_worker, &qw2);
    memset(y_ref2, 0, sizeof(y_ref2));
    /* Reference W1 (scalar unpack) + W2 (scalar unpack) to validate pure-NEON vqtbl4q_s8 W1 AND 16-reg W2! */
    float h_ref[N5_EXP_HIDDEN];
    for (int r = 0; r < N5_EXP_HIDDEN; r++) {
        float acc = 0.0f;
        for (int g = 0; g < 32; g++) {
            uint8_t sb = q2_s0[N5K_Q233_Q_BYTES + (size_t)r * 16u + (g >> 1)];
            uint8_t s4 = (g & 1) ? (sb >> 4) : (sb & 0x0Fu);
            if (!s4) continue;
            int8_t w24[24];
            n5_q233_unpack24(q2_s0 + (size_t)r * 224u + g * 7, w24);
#ifdef N5_HAS_ARM_DOT
            int32_t dot = 0;
            for (int t = 0; t < 8; t++) {
                dot += (int32_t)w24[t*3+0] * zq.q24_pad[g][t*4+0]
                     + (int32_t)w24[t*3+1] * zq.q24_pad[g][t*4+1]
                     + (int32_t)w24[t*3+2] * zq.q24_pad[g][t*4+2];
            }
            acc += (float)dot * (float)s4 * zq.sc24[g];
#else
            float dot = 0.0f;
            for (int k = 0; k < 24; k++) dot += (float)w24[k] * z[g * 24 + k];
            acc += dot * (float)s4;
#endif
        }
        h_ref[r] = n5_clamped_relu2(acc * n5_fp16_to_f32(((uint16_t *)(q2_s0 + N5K_Q233_Q_BYTES + N5K_Q233_S4_BYTES))[r]));
    }
    for (int col = 0; col < N5_EXP_HIDDEN; col++) {
        if (h_ref[col] == 0.0f) continue;
        float csc = h_ref[col] * 0.316f * n5_fp16_to_f32(w2_wrs_t[col]);
        if (csc == 0.0f) continue;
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
    printf("[SELF-TEST 3] Q2.33_5L vqtbl4q W1 + Dead-Skip + 16-Reg W2 (nnz=%d): max_err=%.2e %s\n",
           qnnz, max_e3, max_e3 < 2e-3f ? "PASS" : "FAIL");
    free(q2_s0); free(q2_s1);
    if (max_e3 >= 2e-3f) { n5_pool_destroy(&pool); return 3; }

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

    /* Test 5: Vectorized Q4_g64 GEMV (vdotq_s32) vs Scalar Reference */
    int q4M = 128, q4K = 512, q4ng = q4K >> 6;
    uint8_t  *q4w = (uint8_t *)malloc((size_t)q4M * (q4K >> 1));
    uint16_t *q4s = (uint16_t *)malloc((size_t)q4M * q4ng * 2u);
    uint16_t *q4b = (uint16_t *)malloc((size_t)q4M * q4ng * 2u);
    float q4x_f[512], q4y_v[128], q4y_r[128];
    for (int i = 0; i < q4K; i++) q4x_f[i] = sinf((float)i * 0.19f) * 0.5f;
    for (int i = 0; i < q4M * (q4K >> 1); i++) q4w[i] = (uint8_t)((i * 37 + 13) & 0xFFu);
    for (int i = 0; i < q4M * q4ng; i++) { q4s[i] = n5_f32_to_bf16(0.02f); q4b[i] = n5_f32_to_bf16(-0.15f); }
    n5_q4_t q4mat = { (const uint32_t *)q4w, q4s, q4b, q4M, q4K, 0 };
    n5_q4x_t q4xq; n5_quantize_x_q4g64(q4x_f, q4K, &q4xq);
    n5_q4_job_t q4jv = { &q4mat, q4x_f, &q4xq, q4y_v, 0, q4M, 0 };
    n5_q4_job_t q4jr = { &q4mat, q4x_f, NULL,  q4y_r, 0, q4M, 0 };
    n5_pool_run(&pool, n5_q4_gemv_worker, &q4jv);
    n5_pool_run(&pool, n5_q4_gemv_worker, &q4jr);
    float max_e5 = 0.0f;
    for (int i = 0; i < q4M; i++) { float e = fabsf(q4y_v[i] - q4y_r[i]); if (e > max_e5) max_e5 = e; }
    int ok5 = (max_e5 < 2e-2f);
    printf("[SELF-TEST 5] NEON Q4_g64 GEMV vs Scalar: max_err=%.2e %s\n", max_e5, ok5 ? "PASS" : "FAIL");
    free(q4w); free(q4s); free(q4b);

    /* Test 6: Paged Q8 DSA Attention vs FP32 Reference */
    n5_dsa_page_t *pg0 = (n5_dsa_page_t *)calloc(1, sizeof(n5_dsa_page_t));
    n5_dsa_page_t *pgs[1] = { pg0 };
    float k_ref[32][N5_DSA_HD], v_ref[32][N5_DSA_HD], q_test[N5_DSA_Q_DIM];
    for (int i = 0; i < N5_DSA_Q_DIM; i++) q_test[i] = sinf((float)i * 0.07f);
    for (int t = 0; t < 32; t++) {
        for (int i = 0; i < N5_DSA_HD; i++) {
            k_ref[t][i] = cosf((float)(t * 17 + i) * 0.11f);
            v_ref[t][i] = sinf((float)(t * 23 + i) * 0.09f);
        }
        pg0->k_sc[t] = n5_quant_sym_i8(k_ref[t], pg0->k[t], N5_DSA_HD);
        pg0->v_sc[t] = n5_quant_sym_i8(v_ref[t], pg0->v[t], N5_DSA_HD);
    }
    float dsa_sc_buf[N5_DSA_HQ * N5_IDX_TOPK], dsa_o_fast[N5_DSA_Q_DIM], dsa_o_ref[N5_DSA_Q_DIM];
    n5_dsa_attn_job_t daj = { q_test, pgs, NULL, 32, dsa_sc_buf, dsa_o_fast, 0 };
    n5_pool_run(&pool, n5_dsa_attn_worker, &daj);
    for (int hh = 0; hh < N5_DSA_HQ; hh++) {
        float scs[32], ms = -1e30f, se = 0.0f;
        for (int t = 0; t < 32; t++) {
            float d = 0.0f; for (int i = 0; i < N5_DSA_HD; i++) d += q_test[hh*N5_DSA_HD+i] * k_ref[t][i];
            scs[t] = d / 16.0f; if (scs[t] > ms) ms = scs[t];
        }
        for (int t = 0; t < 32; t++) { scs[t] = expf(scs[t] - ms); se += scs[t]; }
        for (int i = 0; i < N5_DSA_HD; i++) {
            float acc = 0.0f; for (int t = 0; t < 32; t++) acc += (scs[t] / se) * v_ref[t][i];
            dsa_o_ref[hh * N5_DSA_HD + i] = acc;
        }
    }
    float max_e6 = 0.0f;
    for (int i = 0; i < N5_DSA_Q_DIM; i++) { float e = fabsf(dsa_o_fast[i] - dsa_o_ref[i]); if (e > max_e6) max_e6 = e; }
    int ok6 = (max_e6 < 2e-2f);
    printf("[SELF-TEST 6] Paged Q8 DSA Attention vs FP32: max_err=%.2e %s\n", max_e6, ok6 ? "PASS" : "FAIL");
    free(pg0);

    /* Test 7: Dalga 1A Column-Sparse Q4_g64 GEMV (88% zero activation) vs Dense Q4 Reference */
    int spM = 512, spK = 256, spng = spK >> 6;
    uint8_t  *sp_w = (uint8_t  *)malloc((size_t)spM * (spK >> 1));
    uint16_t *sp_s = (uint16_t *)malloc((size_t)spM * spng * 2u);
    uint16_t *sp_b = (uint16_t *)malloc((size_t)spM * spng * 2u);
    float sp_h[512], sp_y_fast[256], sp_y_ref[256];
    uint16_t sp_nz[512]; int sp_nnz = 0;
    for (int i = 0; i < spM * (spK >> 1); i++) sp_w[i] = (uint8_t)((i * 53 + 7) & 0xFFu);
    for (int i = 0; i < spM * spng; i++) { sp_s[i] = n5_f32_to_bf16(0.015f); sp_b[i] = n5_f32_to_bf16(-0.11f); }
    for (int c = 0; c < spM; c++) {
        if ((c % 8) == 0) { sp_h[c] = 0.5f + 0.3f * sinf((float)c); sp_nz[sp_nnz++] = (uint16_t)c; }
        else sp_h[c] = 0.0f;
    }
    n5_q4_t sp_mat = { (const uint32_t *)sp_w, sp_s, sp_b, spM, spK, 0 };
    n5_q4_col_sparse_job_t spj = { &sp_mat, sp_h, sp_nz, sp_nnz, sp_y_fast, 0 };
    n5_pool_run(&pool, n5_q4_col_sparse_worker, &spj);
    memset(sp_y_ref, 0, sizeof(sp_y_ref));
    for (int c = 0; c < spM; c++) {
        if (sp_h[c] == 0.0f) continue;
        for (int g = 0; g < spng; g++) {
            float sc = n5_bf16_to_f32(sp_s[c * spng + g]);
            float bi = n5_bf16_to_f32(sp_b[c * spng + g]);
            const uint8_t *wg = sp_w + (size_t)c * (spK >> 1) + g * 32;
            for (int k = 0; k < 32; k++) {
                sp_y_ref[g * 64 + 2 * k]     += sp_h[c] * ((float)(wg[k] & 0x0Fu) * sc + bi);
                sp_y_ref[g * 64 + 2 * k + 1] += sp_h[c] * ((float)(wg[k] >> 4)    * sc + bi);
            }
        }
    }
    float max_e7 = 0.0f;
    for (int i = 0; i < spK; i++) { float e = fabsf(sp_y_fast[i] - sp_y_ref[i]); if (e > max_e7) max_e7 = e; }
    int ok7 = (max_e7 < 1e-4f);
    printf("[SELF-TEST 7] Dalga 1A Column-Sparse Q4_g64 W2 (nnz=%d/%d): max_err=%.2e %s\n",
           sp_nnz, spM, max_e7, ok7 ? "PASS" : "FAIL");
    free(sp_w); free(sp_s); free(sp_b);

    /* Test 8: Dalga 1B Cauchy-Schwarz Upper Bound & Tail Cluster Evaluator vs Brute-Force Reference */
    int csC = 16, csR = 32, csN = csC * csR, csD = 256, csng = csD >> 6;
    uint8_t  *cs_w   = (uint8_t  *)malloc((size_t)csN * (csD >> 1));
    uint16_t *cs_s   = (uint16_t *)malloc((size_t)csN * csng * 2u);
    uint16_t *cs_b   = (uint16_t *)malloc((size_t)csN * csng * 2u);
    uint16_t *cs_mu  = (uint16_t *)malloc((size_t)csC * csD * 2u);
    float    *cs_rad = (float    *)malloc((size_t)csC * sizeof(float));
    uint32_t *cs_off = (uint32_t *)malloc((size_t)(csC + 1) * sizeof(uint32_t));
    int32_t  *cs_tid = (int32_t  *)malloc((size_t)csN * sizeof(int32_t));
    float    *cs_deq = (float    *)malloc((size_t)csN * csD * sizeof(float));
    float    *cs_y    = (float    *)malloc((size_t)csN * sizeof(float));
    float    *cs_yref = (float    *)malloc((size_t)csN * sizeof(float));
    float    cs_x[256], cs_ub[16];
    int      cs_cl[16];
    float cs_xn2 = 0.0f;
    for (int k = 0; k < csD; k++) { cs_x[k] = sinf((float)k * 0.23f) * 1.5f; cs_xn2 += cs_x[k] * cs_x[k]; }
    float cs_xn = sqrtf(cs_xn2);
    for (int i = 0; i < csN; i++) {
        cs_tid[i] = i;
        int c = i / csR;
        for (int g = 0; g < csng; g++) {
            cs_s[i * csng + g] = n5_f32_to_bf16(0.01f);
            cs_b[i * csng + g] = n5_f32_to_bf16((c == 5) ? 0.08f : -0.07f);
        }
        for (int k = 0; k < csD / 2; k++) {
            uint8_t lo = (uint8_t)((c + k + (i & 3)) & 0x0Fu);
            uint8_t hi = (uint8_t)((c + k + 1 + (i & 3)) & 0x0Fu);
            cs_w[i * (csD / 2) + k] = (uint8_t)(lo | (hi << 4));
            float sc = n5_bf16_to_f32(cs_s[i * csng + (k >> 5)]);
            float bi = n5_bf16_to_f32(cs_b[i * csng + (k >> 5)]);
            cs_deq[i * csD + 2 * k]     = (float)lo * sc + bi;
            cs_deq[i * csD + 2 * k + 1] = (float)hi * sc + bi;
        }
    }
    for (int c = 0; c < csC; c++) {
        cs_off[c] = (uint32_t)(c * csR);
        float mf[256]; memset(mf, 0, sizeof(mf));
        for (int r = 0; r < csR; r++) for (int k = 0; k < csD; k++) mf[k] += cs_deq[(c * csR + r) * csD + k];
        for (int k = 0; k < csD; k++) cs_mu[c * csD + k] = n5_f32_to_bf16(mf[k] / (float)csR);
        float max_d2 = 0.0f;
        for (int r = 0; r < csR; r++) {
            float d2 = 0.0f;
            for (int k = 0; k < csD; k++) {
                float df = cs_deq[(c * csR + r) * csD + k] - n5_bf16_to_f32(cs_mu[c * csD + k]);
                d2 += df * df;
            }
            if (d2 > max_d2) max_d2 = d2;
        }
        cs_rad[c] = sqrtf(max_d2) + 1e-4f;
    }
    cs_off[csC] = (uint32_t)csN;
    n5_cs_centroid_job_t ccj = { cs_mu, cs_rad, cs_x, cs_xn, 0.01f * cs_xn + 0.05f, csC, csD, cs_ub, 0 };
    n5_pool_run(&pool, n5_cs_centroid_worker, &ccj);
    int cs_viol = 0, cs_best_ref = 0; float cs_max_ref = -1e30f;
    for (int i = 0; i < csN; i++) {
        float dot = 0.0f; for (int k = 0; k < csD; k++) dot += cs_deq[i * csD + k] * cs_x[k];
        cs_yref[i] = dot;
        if (dot > cs_max_ref) { cs_max_ref = dot; cs_best_ref = i; }
        if (dot > cs_ub[i / csR]) cs_viol++;
        cs_y[i] = -1e30f;
    }
    int n_cs_surv = 0;
    for (int c = 0; c < csC; c++) if (cs_ub[c] >= cs_max_ref - 0.5f) cs_cl[n_cs_surv++] = c;
    n5_q4x_t cs_qx; n5_quantize_x_q4g64(cs_x, csD, &cs_qx);
    n5_cs_tail_job_t ctj = { cs_w, cs_s, cs_b, cs_tid, cs_off, cs_cl, n_cs_surv, csD, cs_x, &cs_qx, cs_y, {-1e30f}, 0 };
    n5_pool_run(&pool, n5_cs_tail_worker, &ctj);
    int cs_best_got = 0; float cs_max_got = -1e30f;
    for (int i = 0; i < csN; i++) if (cs_y[i] > cs_max_got) { cs_max_got = cs_y[i]; cs_best_got = i; }
    int ok8 = (cs_viol == 0 && cs_best_got == cs_best_ref && fabsf(cs_max_got - cs_max_ref) < 2e-2f);
    printf("[SELF-TEST 8] Dalga 1B Cauchy-Schwarz lm_head (surv=%d/%d, viol=%d, argmax=%d==%d): %s\n",
           n_cs_surv, csC, cs_viol, cs_best_got, cs_best_ref, ok8 ? "PASS" : "FAIL");
    free(cs_w); free(cs_s); free(cs_b); free(cs_mu); free(cs_rad); free(cs_off); free(cs_tid);
    free(cs_deq); free(cs_y); free(cs_yref);

    /* Test 9: Dalga 2B Batched Column-Sparse Q4 GEMM + 4-row/I8MM Q8 GEMM parity */
    int ok9 = 1;
    {
        const int M9 = 64, K9 = 256, B9 = 6, ng9 = K9 >> 6;
        uint8_t *w9 = (uint8_t *)malloc((size_t)M9 * (K9 >> 1));
        uint16_t *s9 = (uint16_t *)malloc((size_t)M9 * ng9 * 2u);
        uint16_t *b9 = (uint16_t *)malloc((size_t)M9 * ng9 * 2u);
        float *H9 = (float *)malloc((size_t)B9 * M9 * sizeof(float));
        float *Y9 = (float *)malloc((size_t)B9 * K9 * sizeof(float));
        float *Y9r = (float *)malloc((size_t)B9 * K9 * sizeof(float));
        uint32_t rs9 = 999111u;
        for (int i = 0; i < M9 * (K9 >> 1); i++) { rs9 = rs9 * 1664525u + 1013904223u; w9[i] = (uint8_t)(rs9 >> 24); }
        for (int i = 0; i < M9 * ng9; i++) {
            rs9 = rs9 * 1664525u + 1013904223u; s9[i] = n5_f32_to_bf16(((float)(rs9 & 255u) / 255.0f) * 0.05f);
            rs9 = rs9 * 1664525u + 1013904223u; b9[i] = n5_f32_to_bf16((((float)(rs9 & 255u) / 255.0f) - 0.5f) * 0.1f);
        }
        for (int i = 0; i < B9 * M9; i++) {
            rs9 = rs9 * 1664525u + 1013904223u;
            H9[i] = ((rs9 & 7u) == 0u) ? ((float)((rs9 >> 8) & 255u) * 0.02f) : 0.0f;
        }
        n5_q4_t mat9 = { (const uint32_t *)w9, s9, b9, M9, K9, 0u };
        n5_q4_col_sparse_gemm_job_t sj9 = { &mat9, H9, B9, Y9, 0 };
        n5_pool_run(&pool, n5_q4_col_sparse_gemm_worker, &sj9);
        memset(Y9r, 0, (size_t)B9 * K9 * sizeof(float));
        for (int t = 0; t < B9; t++) {
            for (int c = 0; c < M9; c++) {
                float hv = H9[t * M9 + c];
                if (hv == 0.0f) continue;
                for (int g = 0; g < ng9; g++) {
                    float sc = n5_bf16_to_f32(s9[c * ng9 + g]), bi = n5_bf16_to_f32(b9[c * ng9 + g]);
                    const uint8_t *wp = w9 + (size_t)c * (K9 >> 1) + g * 32;
                    for (int k = 0; k < 32; k++) {
                        Y9r[t * K9 + g * 64 + 2 * k]     += hv * ((float)(wp[k] & 15u) * sc + bi);
                        Y9r[t * K9 + g * 64 + 2 * k + 1] += hv * ((float)(wp[k] >> 4)  * sc + bi);
                    }
                }
            }
        }
        float me9 = 0.0f;
        for (int i = 0; i < B9 * K9; i++) { float e = fabsf(Y9[i] - Y9r[i]); if (e > me9) me9 = e; }
        /* Also test Q8 GEMM (I8MM on ARM64!) */
        int8_t *q8w = (int8_t *)malloc((size_t)M9 * K9);
        uint16_t *q8s = (uint16_t *)malloc((size_t)M9 * ng9 * 2u);
        float *X8 = (float *)malloc((size_t)B9 * K9 * sizeof(float));
        int8_t *Xq8 = (int8_t *)malloc((size_t)B9 * K9);
        float *Xs8 = (float *)malloc((size_t)B9 * ng9 * sizeof(float));
        float *Y8 = (float *)malloc((size_t)B9 * M9 * sizeof(float));
        for (int i = 0; i < M9 * K9; i++) { rs9 = rs9 * 1664525u + 1013904223u; q8w[i] = (int8_t)((int)(rs9 % 251u) - 125); }
        for (int i = 0; i < M9 * ng9; i++) q8s[i] = n5_f32_to_bf16(0.01f);
        for (int i = 0; i < B9 * K9; i++) { rs9 = rs9 * 1664525u + 1013904223u; X8[i] = (((float)(rs9 & 255u) / 128.0f) - 1.0f); }
        for (int t = 0; t < B9; t++) n5_quantize_x_g64(X8 + (size_t)t * K9, K9, Xq8 + (size_t)t * K9, Xs8 + (size_t)t * ng9);
        n5_q8_t m8 = { q8w, q8s, M9, K9 };
        n5_q8_job_t j8 = { &m8, X8, Xq8, Xs8, Y8, B9, 0 };
        n5_pool_run(&pool, n5_q8_gemv_worker, &j8);
        float me8 = 0.0f;
        for (int t = 0; t < B9; t++) {
            for (int r = 0; r < M9; r++) {
                float ref = 0.0f;
                for (int g = 0; g < ng9; g++) {
                    float wsc = n5_bf16_to_f32(q8s[r * ng9 + g]);
                    int32_t dot = 0;
                    for (int k = 0; k < 64; k++) dot += (int32_t)q8w[r * K9 + g * 64 + k] * (int32_t)Xq8[t * K9 + g * 64 + k];
                    ref += (float)dot * wsc * Xs8[t * ng9 + g];
                }
                float e = fabsf(Y8[t * M9 + r] - ref);
                if (e > me8) me8 = e;
            }
        }
        ok9 = (me9 < 1e-4f && me8 < 0.08f);
        printf("[SELF-TEST 9] Dalga 2B Sparse-W2 GEMM (err=%.2e) + Q8 I8MM GEMM (err=%.2e): %s\n",
               me9, me8, ok9 ? "PASS" : "FAIL");
        free(w9); free(s9); free(b9); free(H9); free(Y9); free(Y9r);
        free(q8w); free(q8s); free(X8); free(Xq8); free(Xs8); free(Y8);
    }

    /* Test 10: gate_q8 BF16->Q8_g64 quantization & Top-10 routing parity + n5_ecache_shrink_t2 invariants */
    int ok10 = 1;
    {
        const int M10 = N5_N_EXPERTS, K10 = 256, ng10 = K10 >> 6;
        uint16_t *g_bf = (uint16_t *)malloc((size_t)M10 * K10 * 2u);
        int8_t   *g_q8 = (int8_t   *)malloc((size_t)M10 * K10);
        uint16_t *g_s8 = (uint16_t *)malloc((size_t)M10 * ng10 * 2u);
        float     gx[256], y_bf[N5_N_EXPERTS], y_q8[N5_N_EXPERTS];
        int8_t    gxq[256]; float gxs[4];
        uint32_t rs10 = 24681357u;
        for (int i = 0; i < M10 * K10; i++) {
            rs10 = rs10 * 1664525u + 1013904223u;
            float v = (((float)(rs10 & 1023u) / 512.0f) - 1.0f) * 0.25f;
            g_bf[i] = n5_f32_to_bf16(v);
        }
        for (int k = 0; k < K10; k++) {
            rs10 = rs10 * 1664525u + 1013904223u;
            gx[k] = (((float)(rs10 & 1023u) / 512.0f) - 1.0f) * 1.2f;
        }
        for (int r = 0; r < M10; r++) {
            for (int g = 0; g < ng10; g++) {
                float vf[64], amax = 0.0f;
                for (int k = 0; k < 64; k++) {
                    vf[k] = n5_bf16_to_f32(g_bf[(size_t)r * K10 + g * 64 + k]);
                    float av = fabsf(vf[k]); if (av > amax) amax = av;
                }
                uint16_t sc_bf = n5_f32_to_bf16(amax / 127.0f);
                float sc_q = n5_bf16_to_f32(sc_bf);
                float inv = (sc_q > 1e-12f) ? (1.0f / sc_q) : 0.0f;
                g_s8[(size_t)r * ng10 + g] = sc_bf;
                for (int k = 0; k < 64; k++) {
                    float qv = vf[k] * inv;
                    int iv = (int)(qv >= 0.0f ? (qv + 0.5f) : (qv - 0.5f));
                    if (iv > 127) iv = 127; else if (iv < -127) iv = -127;
                    g_q8[(size_t)r * K10 + g * 64 + k] = (int8_t)iv;
                }
            }
        }
        for (int r = 0; r < M10; r++) {
            float s = 0.0f;
            for (int k = 0; k < K10; k++) s += n5_bf16_to_f32(g_bf[(size_t)r * K10 + k]) * gx[k];
            y_bf[r] = s;
        }
        n5_quantize_x_g64(gx, K10, gxq, gxs);
        n5_q8_t gm8 = { g_q8, g_s8, M10, K10 };
        n5_q8_job_t gj8 = { &gm8, gx, gxq, gxs, y_q8, 1, 0 };
        n5_pool_run(&pool, n5_q8_gemv_worker, &gj8);
        float max_ge = 0.0f;
        for (int r = 0; r < M10; r++) {
            float e = fabsf(y_q8[r] - y_bf[r]); if (e > max_ge) max_ge = e;
        }
        int top_bf[N5_TOP_K], top_q8[N5_TOP_K];
        uint8_t u1[N5_N_EXPERTS] = {0}, u2[N5_N_EXPERTS] = {0};
        for (int k = 0; k < N5_TOP_K; k++) {
            int b1 = 0, b2 = 0; float v1 = -1e30f, v2 = -1e30f;
            for (int r = 0; r < M10; r++) {
                if (!u1[r] && y_bf[r] > v1) { v1 = y_bf[r]; b1 = r; }
                if (!u2[r] && y_q8[r] > v2) { v2 = y_q8[r]; b2 = r; }
            }
            u1[b1] = 1; top_bf[k] = b1; u2[b2] = 1; top_q8[k] = b2;
        }
        int top_match = 0;
        for (int i = 0; i < N5_TOP_K; i++) for (int j = 0; j < N5_TOP_K; j++) if (top_bf[i] == top_q8[j]) top_match++;
        free(g_bf); free(g_q8); free(g_s8);

        /* Verify n5_ecache_shrink_t2 compaction, pin preservation, and reverse-lookup invariants */
        n5_model_t *dm = (n5_model_t *)calloc(1, sizeof(n5_model_t));
        int sh_ok = 0;
        if (dm) {
            n5_ecache_t *ec = &dm->ecache;
            ec->exp_stride = 4096u;
            ec->n_slots = 32;
            ec->n_t1 = 8;
            for (int i = 0; i < N5_TOTAL_EXPERTS; i++) ec->exp_to_slot[i] = -1;
            for (int i = 0; i < 32; i++) ec->slot_exp[i] = -1;
            uint8_t dummy_t1[8][16];
            for (int i = 0; i < 8; i++) {
                ec->slot_ptrs[i] = dummy_t1[i];
                ec->slot_exp[i] = i; ec->exp_to_slot[i] = (int16_t)i;
                ec->freq[i] = 20; ec->last_use[i] = (uint32_t)(100 + i);
            }
            ec->t1_used = 8;
            for (int i = 8; i < 32; i++) ec->slot_ptrs[i] = (uint8_t *)n5_aligned_alloc(4096, 4096);
            for (int i = 8; i < 28; i++) {
                int ge = 100 + i;
                ec->slot_exp[i] = ge; ec->exp_to_slot[ge] = (int16_t)i;
                ec->freq[ge] = (uint8_t)(1 + ((i - 8) % 10));
                ec->last_use[i] = (uint32_t)(200 + i);
            }
            ec->t2_used = 20; ec->used_slots = 28;
            ec->pinned[10] = 1; /* cold freq=3 slot pinned -> must survive shrink! */
            int pinned_exp = ec->slot_exp[10];
            int f1 = n5_ecache_shrink_t2(dm, 10); /* drops 4 empty + 6 coldest unpinned */
            int inv_ok = (f1 == 10 && ec->n_slots == 22 && ec->n_t1 == 8 && ec->t2_used == 14 && ec->used_slots == 22);
            if (ec->exp_to_slot[pinned_exp] < 8 || ec->exp_to_slot[pinned_exp] >= ec->n_slots) inv_ok = 0;
            for (int s = 0; s < ec->n_slots && inv_ok; s++) {
                if (!ec->slot_ptrs[s]) inv_ok = 0;
                int e = ec->slot_exp[s];
                if (e >= 0 && ec->exp_to_slot[e] != s) inv_ok = 0;
            }
            for (int e = 0; e < N5_TOTAL_EXPERTS && inv_ok; e++) {
                int s = ec->exp_to_slot[e];
                if (s >= 0 && (s >= ec->n_slots || ec->slot_exp[s] != e)) inv_ok = 0;
            }
            ec->pinned[ec->exp_to_slot[pinned_exp]] = 0;
            int f2 = n5_ecache_shrink_t2(dm, 100); /* floor = max(n_t1, 16) = 16 -> drops 6 more */
            if (f2 != 6 || ec->n_slots != 16 || ec->t2_used != 8) inv_ok = 0;
            n5_ecache_free(ec);
            free(dm);
            sh_ok = inv_ok;
        }
        ok10 = (max_ge < 0.03f && top_match >= 9 && sh_ok);
        printf("[SELF-TEST 10] gate_q8 parity (err=%.2e, top10=%d/10) + ecache_shrink_t2 (%s): %s\n",
               max_ge, top_match, sh_ok ? "OK" : "FAIL", ok10 ? "PASS" : "FAIL");
    }

    /* Test 11: Dalga 4 O(1) ION pointer-swap Tier-1 admission & promotion + ION/Host-RAM world isolation */
    int ok11 = 0;
    {
        n5_model_t *dm = (n5_model_t *)calloc(1, sizeof(n5_model_t));
        uint8_t *ion_arena = (uint8_t *)n5_aligned_alloc(4096, 16u * 4096u);
        if (dm && ion_arena) {
            n5_ecache_t *ec = &dm->ecache;
            ec->exp_stride = 4096u;
            ec->n_slots = 16;
            ec->n_t1 = 8;
            for (int i = 0; i < N5_TOTAL_EXPERTS; i++) ec->exp_to_slot[i] = -1;
            for (int i = 0; i < 16; i++) ec->slot_exp[i] = -1;
            n5_ecache_add_ion_range(ec, ion_arena, 16u * 4096u);
            for (int i = 0; i < 8; i++) {
                ec->slot_ptrs[i]   = ion_arena + (size_t)i * 4096u;
                ec->slot_va[i]     = 0x10000000u + (uint32_t)i * 4096u;
                ec->slot_fd[i]     = 77;
                ec->slot_fd_off[i] = (uint32_t)i * 4096u;
                ec->slot_dirty[i]  = 0;
            }
            for (int i = 8; i < 16; i++) {
                ec->slot_ptrs[i] = (uint8_t *)n5_aligned_alloc(4096, 4096);
            }
            dm->cold_la_ion = 1;
            for (int i = 0; i < 8; i++) {
                dm->la_ptrs[i]   = ion_arena + (size_t)(8 + i) * 4096u;
                dm->la_va[i]     = 0x10000000u + (uint32_t)(8 + i) * 4096u;
                dm->la_fd[i]     = 77;
                dm->la_fd_off[i] = (uint32_t)(8 + i) * 4096u;
                dm->la_dirty[i]  = 1;
                memset(dm->la_ptrs[i], (uint8_t)(0x40 + i), 4096);
            }
            int inv = 1;
            /* 1. Cold warmup: fill all 8 T1 ION + 8 T2 Host-RAM slots; T1 MUST do O(1) pointer swap! */
            uint8_t *orig_la0 = dm->la_ptrs[0];
            uint32_t orig_va0 = dm->la_va[0];
            n5_admit_la_slot(dm, 10, 0); /* used_slots==0 -> pick_t1 -> O(1) swap! */
            if (ec->exp_to_slot[10] != 0 || ec->slot_ptrs[0] != orig_la0 || ec->slot_va[0] != orig_va0 ||
                ec->slot_dirty[0] != 1 || dm->la_ptrs[0] == orig_la0 || !n5_ecache_is_ion_ptr(ec, dm->la_ptrs[0])) {
                inv = 0;
            }
            for (int k = 1; k < 16; k++) {
                int s = k % 8;
                dm->la_dirty[s] = (uint8_t)(k & 1);
                memset(dm->la_ptrs[s], (uint8_t)(0x80 + k), 4096);
                n5_admit_la_slot(dm, 10 + k, s);
            }
            /* Verify Tier-1 slots are 100% ION, Tier-2 slots are 0% ION, la_ptrs are 100% ION! */
            for (int i = 0; i < 8; i++) {
                if (!n5_ecache_is_ion_ptr(ec, ec->slot_ptrs[i]) || ec->slot_va[i] == 0u) inv = 0;
                if (!n5_ecache_is_ion_ptr(ec, dm->la_ptrs[i]) || dm->la_va[i] == 0u) inv = 0;
            }
            for (int i = 8; i < 16; i++) {
                if (n5_ecache_is_ion_ptr(ec, ec->slot_ptrs[i]) || ec->slot_va[i] != 0u) inv = 0;
            }
            /* 2. Hot T1 promotion (freq>=6 beats T1 by +3): MUST O(1) ION swap into T1 & preserve payload! */
            for (int i = 0; i < 8; i++) ec->freq[ec->slot_exp[i]] = 2;
            for (int i = 8; i < 16; i++) ec->freq[ec->slot_exp[i]] = 1;
            ec->freq[500] = 10;
            uint8_t *promo_ptr = dm->la_ptrs[3];
            uint32_t promo_va  = dm->la_va[3];
            dm->la_dirty[3] = 0; /* already flushed by CDSP */
            memset(promo_ptr, 0xAB, 4096);
            n5_admit_la_slot(dm, 500, 3);
            int ps = ec->exp_to_slot[500];
            if (ps < 0 || ps >= 8 || ec->slot_ptrs[ps] != promo_ptr || ec->slot_va[ps] != promo_va ||
                ec->slot_dirty[ps] != 0 || ec->slot_ptrs[ps][0] != 0xAB ||
                !n5_ecache_is_ion_ptr(ec, dm->la_ptrs[3])) inv = 0;
            /* 3. Legacy 3-arg n5_ecache_maybe_admit_swap on ION ptr MUST NOT leak ION into T2! */
            ec->freq[501] = 3;
            memset(dm->la_ptrs[4], 0xCD, 4096);
            n5_ecache_maybe_admit_swap(ec, 501, &dm->la_ptrs[4]);
            for (int i = 8; i < 16; i++) {
                if (n5_ecache_is_ion_ptr(ec, ec->slot_ptrs[i])) inv = 0;
            }
            if (!n5_ecache_is_ion_ptr(ec, dm->la_ptrs[4])) inv = 0;
            /* Clean free (Tier-2 posix_memalign only; ION freed separately) */
            n5_ecache_free(ec);
            ok11 = inv;
        }
        n5_aligned_free(ion_arena);
        free(dm);
        printf("[SELF-TEST 11] Dalga 4 O(1) ION T1 swap + promotion + world isolation: %s\n",
               ok11 ? "PASS" : "FAIL");
    }

    /* Test 12: Dalga 4 Batched DSA idx_wqb GEMM vs token-by-token GEMV parity + GDP sync state machine */
    int ok12 = 0;
    {
        const int B12 = 12, M12 = 512, K12 = 256;
        uint16_t *w12  = (uint16_t *)malloc((size_t)M12 * K12 * 2u);
        float    *qn_w = (float *)malloc((size_t)K12 * sizeof(float));
        float    *qn_b = (float *)malloc((size_t)K12 * sizeof(float));
        float    *X12  = (float *)malloc((size_t)B12 * K12 * sizeof(float));
        float    *Q12  = (float *)malloc((size_t)B12 * K12 * sizeof(float));
        float    *Y_b  = (float *)malloc((size_t)B12 * M12 * sizeof(float));
        float    *Y_r  = (float *)malloc((size_t)B12 * M12 * sizeof(float));
        uint16_t *xb12 = (uint16_t *)malloc((size_t)B12 * K12 * sizeof(uint16_t));
        uint32_t rs12 = 773311u;
        for (int i = 0; i < M12 * K12; i++) { rs12 = rs12 * 1664525u + 1013904223u; w12[i] = n5_f32_to_bf16((((float)(rs12 & 1023u) / 512.0f) - 1.0f) * 0.2f); }
        for (int i = 0; i < K12; i++) { rs12 = rs12 * 1664525u + 1013904223u; qn_w[i] = 0.8f + ((float)(rs12 & 255u) / 512.0f); qn_b[i] = ((float)((rs12 >> 8) & 255u) / 512.0f) - 0.25f; }
        for (int i = 0; i < B12 * K12; i++) { rs12 = rs12 * 1664525u + 1013904223u; X12[i] = (((float)(rs12 & 1023u) / 512.0f) - 1.0f) * 1.5f; }
        n5_bf16_t mat12 = { w12, M12, K12 };
        /* Batched path (identical to Dalga 4 prefill DSA idx_wqb) */
        for (int t = 0; t < B12; t++) n5_layernorm(X12 + (size_t)t * K12, qn_w, qn_b, Q12 + (size_t)t * K12, K12, N5_IDX_EPS);
        n5_f32_to_bf16_buf(Q12, xb12, (size_t)B12 * K12);
        n5_bf16_job_t jb12 = { &mat12, Q12, xb12, Y_b, B12, 0 };
        n5_pool_run(&pool, n5_bf16_gemv_worker, &jb12);
        /* Token-by-token reference path */
        for (int t = 0; t < B12; t++) {
            float q_one[256]; uint16_t q_bf[256];
            n5_layernorm(X12 + (size_t)t * K12, qn_w, qn_b, q_one, K12, N5_IDX_EPS);
            n5_f32_to_bf16_buf(q_one, q_bf, (size_t)K12);
            n5_bf16_job_t jr12 = { &mat12, q_one, q_bf, Y_r + (size_t)t * M12, 1, 0 };
            n5_pool_run(&pool, n5_bf16_gemv_worker, &jr12);
        }
        float me12 = 0.0f;
        for (int i = 0; i < B12 * M12; i++) { float e = fabsf(Y_b[i] - Y_r[i]); if (e > me12) me12 = e; }
        /* Verify GDP coherency state transitions */
        n5_model_t gm12; memset(&gm12, 0, sizeof(gm12));
        gm12.gdp_ion_ok = 1; gm12.gdp_state_owner = 1; gm12.gdp_cpu_dirty_mask = 0u;
        n5_gdp_mark_cpu_dirty(&gm12);
        int sm_ok = (gm12.gdp_state_owner == 0 && gm12.gdp_cpu_dirty_mask == 0xFFFFFFFFu);
        ok12 = (me12 < 1e-5f && sm_ok);
        printf("[SELF-TEST 12] Dalga 4 Batched DSA idx_wqb GEMM parity (err=%.2e) + GDP state (%s): %s\n",
               me12, sm_ok ? "OK" : "FAIL", ok12 ? "PASS" : "FAIL");
        free(w12); free(qn_w); free(qn_b); free(X12); free(Q12); free(Y_b); free(Y_r); free(xb12);
    }

    /* Test 13: Phase 2 Dual-Bank GDP accessors + temp_spec victim-first admission + draft dist Leviathan sampling */
    int ok13 = 0;
    {
        n5_model_t *dm = (n5_model_t *)calloc(1, sizeof(n5_model_t));
        int inv = 1;
        if (dm) {
            dm->rng = 0x123456789ABCDEFULL;
            dm->gdp_S          = (float *)calloc(1, (size_t)N5_N_GDP * N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM * sizeof(float));
            dm->gdp_conv_state = (float *)calloc(1, (size_t)N5_N_GDP * 3u * N5_GDP_QKV_DIM * sizeof(float));
            if (n5_gdp_ensure_alt_bank(dm) != 0 || !dm->gdp_alt_ok) inv = 0;
            if (inv) {
                /* Bank flip invariance: layer 3 flips to Bank 1, layer 4 stays Bank 0 */
                n5_gdp_layer_s_host(dm, 3)[0] = 1.25f;
                n5_gdp_layer_alt_s_host(dm, 3)[0] = 7.50f;
                n5_gdp_layer_s_host(dm, 4)[0] = 2.50f;
                dm->gdp_active_bank_mask ^= (1u << 3u);
                if (n5_gdp_layer_s_host(dm, 3)[0] != 7.50f || n5_gdp_layer_alt_s_host(dm, 3)[0] != 1.25f ||
                    n5_gdp_layer_s_host(dm, 4)[0] != 2.50f) inv = 0;
            }
            /* temp_spec zero-pollution admission test */
            n5_ecache_t *ec = &dm->ecache;
            ec->exp_stride = 4096u; ec->n_slots = 16; ec->n_t1 = 0; ec->t2_used = 16; ec->used_slots = 16;
            ec->temp_spec_last = -1;
            for (int i = 0; i < N5_TOTAL_EXPERTS; i++) ec->exp_to_slot[i] = -1;
            for (int i = 0; i < 16; i++) {
                ec->slot_ptrs[i] = (uint8_t *)n5_aligned_alloc(4096, 4096);
                ec->slot_exp[i] = 100 + i; ec->exp_to_slot[100 + i] = (int16_t)i;
                ec->freq[100 + i] = (i < 14) ? 10 : 2; /* 14 hot (freq=10), 2 cold (freq=2) */
                ec->last_use[i] = (uint32_t)(10 + i);
            }
            uint8_t *tmp_b = (uint8_t *)n5_aligned_alloc(4096, 4096);
            ec->freq[500] = 1; /* freq=1 prefetch must enter one of the 2 cold slots, NEVER evict freq=10! */
            int sl_t = n5_ecache_admit_spec_temp_ion(ec, 500, &tmp_b, NULL, NULL, NULL, NULL);
            if (sl_t < 14 || sl_t >= 16 || ec->temp_spec[sl_t] != 1 || ec->exp_to_slot[500] != sl_t) inv = 0;
            /* Next normal freq=5 admission MUST reclaim temp_spec slot first and clear temp_spec! */
            ec->freq[501] = 5;
            n5_ecache_maybe_admit_swap(ec, 501, &tmp_b);
            if (ec->exp_to_slot[501] != sl_t || ec->temp_spec[sl_t] != 0) inv = 0;
            n5_aligned_free(tmp_b);
            n5_ecache_free(ec);
            /* Draft top-64 distribution normalization check */
            float *lg13 = (float *)malloc((size_t)N5_VOCAB * sizeof(float));
            if (lg13) {
                for (int i = 0; i < N5_VOCAB; i++) lg13[i] = -10.0f;
                lg13[42] = 5.0f; lg13[100000] = 5.0f; lg13[200000] = 3.0f;
                n5_draft_dist_t dd; float top2 = 0.0f, cp = 0.0f;
                int32_t st = n5_build_draft_dist_and_sample(dm, lg13, 1.0f, 0.005f, &dd, &top2, &cp);
                float p42 = n5_draft_dist_prob(&dd, 42), p100k = n5_draft_dist_prob(&dd, 100000);
                if (dd.n != 3 || fabsf(p42 - p100k) > 1e-5f || top2 < 0.80f ||
                    (st != 42 && st != 100000 && st != 200000)) inv = 0;
                free(lg13);
            } else inv = 0;
            free(dm->gdp_S); free(dm->gdp_conv_state);
            free(dm->gdp_S_alt); free(dm->gdp_conv_alt);
            free(dm);
            ok13 = inv;
        }
        printf("[SELF-TEST 13] Phase 2 Dual-Bank GDP + temp_spec ecache + top-64 draft dist: %s\n",
               ok13 ? "PASS" : "FAIL");
    }

    /* Test 14: Multi-round Partial-Acceptance (B=4, n_acc=1,0,2,3) Dual-Bank GDP Snapshot + Bank Flip + Replay Parity */
    int ok14 = 0;
    {
        const size_t s_one = (size_t)N5_GDP_HEADS * N5_GDP_V_DIM * N5_GDP_K_DIM;
        const size_t c_one = 3u * (size_t)N5_GDP_QKV_DIM;
        float *cw14   = (float *)malloc((size_t)N5_GDP_QKV_DIM * 4u * sizeof(float));
        float *al14   = (float *)malloc((size_t)N5_GDP_HEADS * sizeof(float));
        float *dtb14  = (float *)malloc((size_t)N5_GDP_HEADS * sizeof(float));
        float *onw14  = (float *)malloc((size_t)N5_GDP_OUT_DIM * sizeof(float));
        float *bqkvg  = (float *)malloc(4u * (size_t)N5_GDP_QKVG_DIM * sizeof(float));
        float *bdb    = (float *)malloc(4u * 96u * sizeof(float));
        float *rqkvg  = (float *)malloc(3u * (size_t)N5_GDP_QKVG_DIM * sizeof(float));
        float *rdb    = (float *)malloc(3u * 96u * sizeof(float));
        float *ymid   = (float *)malloc(4u * (size_t)N5_GDP_OUT_DIM * sizeof(float));
        float *yref   = (float *)malloc((size_t)N5_GDP_OUT_DIM * sizeof(float));
        float *yspec  = (float *)malloc((size_t)N5_GDP_OUT_DIM * sizeof(float));
        n5_model_t *ref_m  = (n5_model_t *)calloc(1, sizeof(n5_model_t));
        n5_model_t *spec_m = (n5_model_t *)calloc(1, sizeof(n5_model_t));
        n5_model_t *bad_m  = (n5_model_t *)calloc(1, sizeof(n5_model_t));
        if (cw14 && al14 && dtb14 && onw14 && bqkvg && bdb && rqkvg && rdb && ymid && yref && yspec &&
            ref_m && spec_m && bad_m) {
            ref_m->gdp_S           = (float *)calloc(s_one, sizeof(float));
            ref_m->gdp_conv_state  = (float *)calloc(c_one, sizeof(float));
            spec_m->gdp_S          = (float *)calloc(s_one, sizeof(float));
            spec_m->gdp_conv_state = (float *)calloc(c_one, sizeof(float));
            spec_m->gdp_S_alt      = (float *)calloc(s_one, sizeof(float));
            spec_m->gdp_conv_alt   = (float *)calloc(c_one, sizeof(float));
            spec_m->gdp_alt_ok     = 1;
            bad_m->gdp_S           = (float *)calloc(s_one, sizeof(float));
            bad_m->gdp_conv_state  = (float *)calloc(c_one, sizeof(float));
            bad_m->gdp_S_alt       = (float *)calloc(s_one, sizeof(float));
            bad_m->gdp_conv_alt    = (float *)calloc(c_one, sizeof(float));
            bad_m->gdp_alt_ok      = 1;
            if (ref_m->gdp_S && ref_m->gdp_conv_state && spec_m->gdp_S && spec_m->gdp_conv_state &&
                spec_m->gdp_S_alt && spec_m->gdp_conv_alt && bad_m->gdp_S && bad_m->gdp_conv_state &&
                bad_m->gdp_S_alt && bad_m->gdp_conv_alt) {
                uint32_t r14 = 0x5A17C0DEu;
                for (size_t i = 0; i < (size_t)N5_GDP_QKV_DIM * 4u; i++) {
                    r14 = r14 * 1664525u + 1013904223u;
                    cw14[i] = (((float)(r14 & 1023u) / 512.0f) - 1.0f) * 0.35f;
                }
                for (int h = 0; h < N5_GDP_HEADS; h++) {
                    r14 = r14 * 1664525u + 1013904223u;
                    al14[h] = -1.5f + ((float)(r14 & 255u) / 256.0f);
                    dtb14[h] = -0.5f + ((float)((r14 >> 8) & 255u) / 256.0f);
                }
                for (int i = 0; i < N5_GDP_OUT_DIM; i++) {
                    r14 = r14 * 1664525u + 1013904223u;
                    onw14[i] = 0.75f + ((float)(r14 & 255u) / 512.0f);
                }
                const int n_acc_sched[4] = { 1, 0, 2, 3 };
                float bad_s_err = 0.0f;
                for (int rd = 0; rd < 4; rd++) {
                    const int B14 = 4;
                    const int n_acc = n_acc_sched[rd];
                    for (size_t i = 0; i < 4u * (size_t)N5_GDP_QKVG_DIM; i++) {
                        r14 = r14 * 1664525u + 1013904223u;
                        bqkvg[i] = (((float)(r14 & 1023u) / 512.0f) - 1.0f) * 0.8f;
                    }
                    for (size_t i = 0; i < 4u * 96u; i++) {
                        r14 = r14 * 1664525u + 1013904223u;
                        bdb[i] = (((float)(r14 & 1023u) / 512.0f) - 1.0f) * 0.6f;
                    }
                    memcpy(rqkvg, bqkvg + N5_GDP_QKVG_DIM, 3u * (size_t)N5_GDP_QKVG_DIM * sizeof(float));
                    memcpy(rdb,   bdb   + 96u,             3u * 96u * sizeof(float));

                    /* Speculative B=4 verify batch with post-b=0 snapshot into alt bank */
                    n5_gdp_batch_job_t j_spec = {
                        bqkvg, bdb, cw14, al14, dtb14, onw14,
                        n5_gdp_layer_conv_host(spec_m, 0), n5_gdp_layer_s_host(spec_m, 0),
                        ymid,
                        n5_gdp_layer_alt_s_host(spec_m, 0), n5_gdp_layer_alt_conv_host(spec_m, 0),
                        B14, 0
                    };
                    n5_pool_run(&pool, n5_gdp_fused_worker, &j_spec);
                    if (B14 - 1 > n_acc) {
                        spec_m->gdp_active_bank_mask ^= 1u;
                        if (n_acc > 0) {
                            n5_gdp_batch_job_t j_rep = {
                                rqkvg, rdb, cw14, al14, dtb14, onw14,
                                n5_gdp_layer_conv_host(spec_m, 0), n5_gdp_layer_s_host(spec_m, 0),
                                ymid, NULL, NULL, n_acc, 0
                            };
                            n5_pool_run(&pool, n5_gdp_fused_worker, &j_rep);
                        }
                    }

                    /* Reference sequential B=1 ground truth over accepted tokens 0..n_acc */
                    for (int t = 0; t <= n_acc; t++) {
                        n5_gdp_batch_job_t j_ref = {
                            bqkvg + (size_t)t * N5_GDP_QKVG_DIM, bdb + (size_t)t * 96u,
                            cw14, al14, dtb14, onw14,
                            ref_m->gdp_conv_state, ref_m->gdp_S,
                            yref, NULL, NULL, 1, 0
                        };
                        n5_pool_run(&pool, n5_gdp_fused_worker, &j_ref);
                    }

                    /* Negative control on rd==0 (n_acc=1): skipping replay MUST diverge significantly */
                    if (rd == 0) {
                        n5_gdp_batch_job_t j_bad = {
                            bqkvg, bdb, cw14, al14, dtb14, onw14,
                            n5_gdp_layer_conv_host(bad_m, 0), n5_gdp_layer_s_host(bad_m, 0),
                            ymid,
                            n5_gdp_layer_alt_s_host(bad_m, 0), n5_gdp_layer_alt_conv_host(bad_m, 0),
                            B14, 0
                        };
                        n5_pool_run(&pool, n5_gdp_fused_worker, &j_bad);
                        bad_m->gdp_active_bank_mask ^= 1u; /* flip WITHOUT replay (simulates P0-A bug) */
                        const float *bs = n5_gdp_layer_s_host(bad_m, 0);
                        for (size_t i = 0; i < s_one; i++) {
                            float e = fabsf(bs[i] - ref_m->gdp_S[i]);
                            if (e > bad_s_err) bad_s_err = e;
                        }
                    }
                }
                /* Final post-rollback probe token (B=1) comparing S, conv_state, and mixer output y */
                for (size_t i = 0; i < (size_t)N5_GDP_QKVG_DIM; i++) {
                    r14 = r14 * 1664525u + 1013904223u;
                    bqkvg[i] = (((float)(r14 & 1023u) / 512.0f) - 1.0f) * 0.8f;
                }
                for (size_t i = 0; i < 96u; i++) {
                    r14 = r14 * 1664525u + 1013904223u;
                    bdb[i] = (((float)(r14 & 1023u) / 512.0f) - 1.0f) * 0.6f;
                }
                n5_gdp_batch_job_t jf_spec = {
                    bqkvg, bdb, cw14, al14, dtb14, onw14,
                    n5_gdp_layer_conv_host(spec_m, 0), n5_gdp_layer_s_host(spec_m, 0),
                    yspec, NULL, NULL, 1, 0
                };
                n5_gdp_batch_job_t jf_ref = {
                    bqkvg, bdb, cw14, al14, dtb14, onw14,
                    ref_m->gdp_conv_state, ref_m->gdp_S,
                    yref, NULL, NULL, 1, 0
                };
                n5_pool_run(&pool, n5_gdp_fused_worker, &jf_spec);
                n5_pool_run(&pool, n5_gdp_fused_worker, &jf_ref);

                float max_s_e = 0.0f, max_c_e = 0.0f, max_y_e = 0.0f;
                const float *ss = n5_gdp_layer_s_host(spec_m, 0);
                const float *sc = n5_gdp_layer_conv_host(spec_m, 0);
                for (size_t i = 0; i < s_one; i++) { float e = fabsf(ss[i] - ref_m->gdp_S[i]); if (e > max_s_e) max_s_e = e; }
                for (size_t i = 0; i < c_one; i++) { float e = fabsf(sc[i] - ref_m->gdp_conv_state[i]); if (e > max_c_e) max_c_e = e; }
                for (int i = 0; i < N5_GDP_OUT_DIM; i++) { float e = fabsf(yspec[i] - yref[i]); if (e > max_y_e) max_y_e = e; }
                ok14 = (max_s_e < 1e-5f && max_c_e < 1e-5f && max_y_e < 1e-5f && bad_s_err > 1e-2f);
                printf("[SELF-TEST 14] Partial-accept GDP rollback+replay (S=%.2e conv=%.2e y=%.2e, no_rep_div=%.2e): %s\n",
                       max_s_e, max_c_e, max_y_e, bad_s_err, ok14 ? "PASS" : "FAIL");
            }
            free(ref_m->gdp_S); free(ref_m->gdp_conv_state);
            free(spec_m->gdp_S); free(spec_m->gdp_conv_state); free(spec_m->gdp_S_alt); free(spec_m->gdp_conv_alt);
            free(bad_m->gdp_S); free(bad_m->gdp_conv_state); free(bad_m->gdp_S_alt); free(bad_m->gdp_conv_alt);
        }
        free(cw14); free(al14); free(dtb14); free(onw14);
        free(bqkvg); free(bdb); free(rqkvg); free(rdb); free(ymid); free(yref); free(yspec);
        free(ref_m); free(spec_m); free(bad_m);
    }

    n5_pool_destroy(&pool);
    return (ok4 && ok5 && ok6 && ok7 && ok8 && ok9 && ok10 && ok11 && ok12 && ok13 && ok14) ? 0 : 4;
}

/* Minimal binary P6 PPM image loader for zero-dependency CLI Dalga 1C Pixtral Vision testing */
static uint8_t *n5_load_ppm_rgb(const char *path, int *out_w, int *out_h) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char magic[8] = {0};
    int w = 0, h = 0, maxv = 0;
    if (fscanf(f, "%7s", magic) != 1 || strcmp(magic, "P6") != 0) { fclose(f); return NULL; }
    int c;
    while ((c = fgetc(f)) != EOF) {
        if (c == '#') { while ((c = fgetc(f)) != EOF && c != '\n') {} }
        else if (c > ' ') { ungetc(c, f); break; }
    }
    if (fscanf(f, "%d %d %d", &w, &h, &maxv) != 3 || w <= 0 || h <= 0 || maxv != 255) { fclose(f); return NULL; }
    if (fgetc(f) == EOF) { fclose(f); return NULL; } /* single whitespace byte before binary RGB payload */
    size_t nb = (size_t)w * (size_t)h * 3u;
    uint8_t *rgb = (uint8_t *)malloc(nb);
    if (!rgb || fread(rgb, 1, nb, f) != nb) { free(rgb); fclose(f); return NULL; }
    fclose(f);
    *out_w = w; *out_h = h;
    return rgb;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) return n5_run_self_test();

    const char *dir = NULL, *exp_path = NULL, *hot_path = NULL;
    const char *save_state = NULL, *load_state = NULL, *save_cart = NULL, *mount_cart = NULL;
    const char *prompt = "Merhaba! Kendini tek cumlede tanit.";
    const char *effort = "low";
    const char *skel_dir = NULL;
    const char *raw_tokens = NULL, *dump_parity = NULL, *image_ppm = NULL;
    const char *spec_mode = "off"; /* off | sam | mtp | mtp-zero | self | auto */
    int nthreads = 6, cache_mb = 2500, max_seq = 4096, gen_tokens = 64, use_npu = 1;
    int prefill_chunk = 96, batch_prefill = 1, mtp_k = 2, trunc_budget = -1, mtp_pin = 1, raw_prompt = 0;
    int no_sparse = 0, no_cs = 0, no_fused_gdp = 0;
    float temp = 1.0f, min_p = 0.005f, tail_skip = 0.0f;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
        else if (strcmp(argv[i], "--experts") == 0 && i + 1 < argc) exp_path = argv[++i];
        else if (strcmp(argv[i], "--hot") == 0 && i + 1 < argc) hot_path = argv[++i];
        else if (strcmp(argv[i], "--save-state") == 0 && i + 1 < argc) save_state = argv[++i];
        else if (strcmp(argv[i], "--load-state") == 0 && i + 1 < argc) load_state = argv[++i];
        else if (strcmp(argv[i], "--save-cart") == 0 && i + 1 < argc) save_cart = argv[++i];
        else if (strcmp(argv[i], "--mount-cart") == 0 && i + 1 < argc) mount_cart = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt = argv[++i];
        else if (strcmp(argv[i], "--image") == 0 && i + 1 < argc) image_ppm = argv[++i];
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
        else if (strcmp(argv[i], "--no-sparse") == 0) no_sparse = 1;
        else if (strcmp(argv[i], "--no-cs") == 0) no_cs = 1;
        else if (strcmp(argv[i], "--no-fused-gdp") == 0) no_fused_gdp = 1;
    }
    if (!dir) {
        fprintf(stderr, "Usage: %s --dir <packed-nemo5> [--experts <path>] [--spec off|sam|mtp|mtp-zero|self|auto] [--mtp-k 2] [--trunc-budget 55|85] [--hot <m5hot>] [--prompt ...] [--effort low|high|max|none] [--gen 64] [--greedy] [--no-npu] [--self-test]\n", argv[0]);
        return 1;
    }

    int use_sam = (strcmp(spec_mode, "sam") == 0 || strcmp(spec_mode, "mtp") == 0 ||
                   strcmp(spec_mode, "mtp-zero") == 0 || strcmp(spec_mode, "self") == 0 ||
                   strcmp(spec_mode, "auto") == 0);
    int use_mtp = (strcmp(spec_mode, "mtp") == 0 || strcmp(spec_mode, "mtp-zero") == 0 ||
                   strcmp(spec_mode, "auto") == 0);
    int use_self_spec = (strcmp(spec_mode, "self") == 0) ? 2 : ((strcmp(spec_mode, "auto") == 0) ? 1 : 0);
    if (strcmp(spec_mode, "mtp-zero") == 0) mtp_pin = 2;

    /* If MTP pinned RAM is requested on Android, reserve 1.1 GiB so elastic cache + MTP both fit cleanly! */
    int req_cache = cache_mb;
    if (use_mtp && mtp_pin == 1) {
        int avail0 = n5_mem_available_mb();
        if (avail0 > 0) {
            int max_with_mtp = avail0 - 2450 - 1100; /* 2.45 GiB NPU + 1.1 GiB MTP/spec + 1.1 GiB OS */
            if (max_with_mtp < 512) max_with_mtp = 512;
            if (req_cache > max_with_mtp) req_cache = max_with_mtp;
        }
    }

    static n5_model_t model;
    memset(&model, 0, sizeof(model));
    model.disable_sparse_w2 = no_sparse;
    model.disable_lm_cs = no_cs;
    model.disable_fused_gdp = no_fused_gdp;
    if (n5_model_load(&model, dir, exp_path, nthreads, req_cache, max_seq, use_npu, skel_dir) != 0) {
        fprintf(stderr, "[N5] Model load failed!\n");
        return 1;
    }
    n5_set_sampling_margin(&model, temp, min_p);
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

    if (mount_cart) {
        double tc0 = n5_now_s();
        int mt = n5_cartridge_mount(&model, mount_cart);
        if (mt > 0)
            fprintf(stderr, "[N5] Mounted .n5cart (%s) +%d tok -> pos=%d in %.1f ms\n", mount_cart, mt, model.pos, (n5_now_s() - tc0) * 1e3);
    }

    n5_sam_t sam; memset(&sam, 0, sizeof(sam));
    n5_mtp_t mtp; memset(&mtp, 0, sizeof(mtp));
    n5_spec_bufs_t sbuf; memset(&sbuf, 0, sizeof(sbuf));
    if (use_sam) n5_sam_init(&sam, N5_SAM_MAX_DRAFT);
    if (use_mtp) {
        if (n5_mtp_load(&model, &mtp, n5_resolve_asset_dir(dir, "nemo5_mtp_dense_q4.bin"), mtp_pin) != 0) {
            fprintf(stderr, "[N5] MTP load failed, continuing with SAM only\n");
            use_mtp = 0;
        }
    }

    float *vis_embs = NULL;
    int vis_hm = 0, vis_wm = 0, n_vis = 0;
    if (image_ppm) {
        int iw = 0, ih = 0;
        uint8_t *rgb = n5_load_ppm_rgb(image_ppm, &iw, &ih);
        if (!rgb) { fprintf(stderr, "[N5-VIS] Failed to load PPM %s\n", image_ppm); n5_model_free(&model); return 2; }
        char vpath[512];
        n5_resolve_asset(dir, "nemo5_vision_q4.bin", vpath, sizeof(vpath));
        if (n5_vision_encode_model(&model, vpath, rgb, iw, ih, &vis_embs, &vis_hm, &vis_wm) != 0) {
            fprintf(stderr, "[N5-VIS] Vision encode failed (%s)\n", vpath);
            free(rgb); n5_model_free(&model); return 2;
        }
        free(rgb);
        n_vis = vis_hm * vis_wm;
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
        if (n_vis > 0) {
            for (int r = 0; r < vis_hm; r++) {
                for (int c = 0; c < vis_wm && n_ids < 4000; c++) ids[n_ids++] = N5_TOK_IMG;
                if (n_ids < 4000) ids[n_ids++] = (r + 1 < vis_hm) ? N5_TOK_IMG_BREAK : N5_TOK_IMG_END;
            }
        }
        n_ids += n5_tok_encode(&model.tok, prompt, ids + n_ids, 4094 - n_ids);
        ids[n_ids++] = N5_TOK_INST_END;
        if (strcmp(effort, "none") == 0 && n_ids + 2 < 4096) {
            ids[n_ids++] = N5_TOK_THINK;
            ids[n_ids++] = N5_TOK_THINK_END;
        }
    }

    fprintf(stderr, "[N5] Prompt tokens: %d (pos=%d, vis=%d, effort=%s, temp=%.2f, min_p=%.4f)\n",
            n_ids, model.pos, n_vis, effort, temp, min_p);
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
        prc = n5_prefill_batch_vis(&model, ids, n_ids, vis_embs, n_vis, 1, NULL);
    } else {
        int vi = 0;
        for (int i = 0; i < n_ids && prc == 0; i++) {
            const float *ve = (ids[i] == N5_TOK_IMG && vis_embs && vi < n_vis) ? (vis_embs + (size_t)(vi++) * N5_DIM) : NULL;
            prc = n5_forward_token_emb(&model, ids[i], ve, i == n_ids - 1);
        }
    }
    free(vis_embs); vis_embs = NULL;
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
    if (save_cart && model.pos > 0) {
        double tc0 = n5_now_s();
        if (n5_cartridge_save(&model, save_cart, 0, model.pos) == 0)
            fprintf(stderr, "[N5] Saved .n5cart (%s) %d tok in %.1f ms\n", save_cart, model.pos, (n5_now_s() - tc0) * 1e3);
    }

    if (use_sam) { for (int i = 0; i < n_ids; i++) n5_sam_feed(&sam, ids[i]); }

    /* Reset decode telemetry cleanly after prefill + MTP sync */
    model.ecache.hits = model.ecache.misses = 0;
    model.tot_w2_nz = model.tot_w2_calls = 0;
    model.la_hits = model.la_launched = 0;
    model.t_npu_dense = model.t_ufs_wait = model.t_moe_cpu = model.t_gdp_dsa = model.t_lm_head = 0.0;
    model.lm_cs.calls = model.lm_cs.clusters_eval = model.lm_cs.clusters_total = model.lm_cs.rows_eval = 0;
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

        int32_t drafts[N5_SPEC_MAX_DRAFT];
        n5_draft_dist_t draft_q[N5_SPEC_MAX_DRAFT];
        int nd = 0, has_q = 0, draft_src = N5_DRAFT_SRC_NONE, mtp_saved_pos = mtp.pos;
        int rem_gen = gen_tokens - generated;
        int avail_ctx = model.max_seq - model.pos - 1;
        int want_k = (rem_gen < N5_SPEC_MAX_DRAFT) ? rem_gen : N5_SPEC_MAX_DRAFT;
        if (want_k > avail_ctx) want_k = avail_ctx;
        if ((use_sam || (use_mtp && mtp.loaded) || use_self_spec) && want_k >= 1) {
            nd = n5_spec_draft_cascade(&model, &sbuf, &sam, &mtp,
                                       use_sam, use_mtp && mtp.loaded, mtp_k, use_self_spec,
                                       cur, want_k, temp, min_p,
                                       drafts, draft_q, &has_q, &draft_src, &mtp_saved_pos);
        }

        if (nd > 0 && model.pos + 1 + nd <= model.max_seq) {
            int n_acc = 0;
            int32_t bonus = N5_TOK_EOS;
            float next_h[N5_DIM];
            float prev_h[N5_DIM];
            memcpy(prev_h, model.last_h_trunk, sizeof(prev_h));
            if (n5_verify_batch_ex(&model, &sbuf, cur, drafts, nd, has_q ? draft_q : NULL,
                                   temp, min_p, trunc_budget, &n_acc, &bonus, next_h) != 0) break;
            memcpy(model.last_h_trunk, next_h, sizeof(next_h));
            if (draft_src == N5_DRAFT_SRC_SAM) {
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
            } else if (draft_src == N5_DRAFT_SRC_SELF) {
                /* sbuf.self_rounds/drafts/accepted are updated automatically inside n5_verify_batch_ex! */
                if (use_mtp && mtp.loaded) {
                    float h_tmp[N5_DIM];
                    n5_mtp_step(&model, &mtp, cur, prev_h, h_tmp, 0);
                    for (int k = 0; k < n_acc; k++) {
                        n5_mtp_step(&model, &mtp, drafts[k], sbuf.b_h_trunk + (size_t)k * N5_DIM, h_tmp, 0);
                    }
                }
            } else if (draft_src == N5_DRAFT_SRC_MTP && use_mtp && mtp.loaded) {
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
        "[N5] Breakdown: npu_dense=%.2fs ufs_wait=%.2fs moe_cpu=%.2fs moe_npu=%.2fs(%llu exp) gdp_dsa=%.2fs lm_head=%.2fs\n",
        generated, dt_d, generated / (dt_d > 1e-6 ? dt_d : 1e-6),
        hit_pct, (unsigned long long)model.ecache.hits, (unsigned long long)tot_e, zero_pct,
        la_pct, (unsigned long long)model.la_hits, (unsigned long long)model.la_launched,
        model.t_npu_dense, model.t_ufs_wait, model.t_moe_cpu, model.t_moe_npu,
        (unsigned long long)model.npu_exp_cnt, model.t_gdp_dsa, model.t_lm_head);
    if (model.lm_cs.loaded && model.lm_cs.calls > 0) {
        double pr_pct = 100.0 * (1.0 - (double)model.lm_cs.clusters_eval / (double)(model.lm_cs.clusters_total > 0 ? model.lm_cs.clusters_total : 1));
        double avg_rows = (double)model.lm_cs.rows_eval / (double)model.lm_cs.calls;
        fprintf(stderr, "[N5-CS] Cauchy-Schwarz lm_head: pruned=%.2f%% clusters (avg %.0f/%u tail rows/tok, %.2f ms/tok)\n",
                pr_pct, avg_rows, model.lm_cs.n_tail, 1e3 * model.t_lm_head / (double)model.lm_cs.calls);
    }
    if (sbuf.total_verify_rounds > 0) {
        double acc_pct = sbuf.total_draft_verified ? (100.0 * sbuf.total_draft_accepted / (double)sbuf.total_draft_verified) : 0.0;
        fprintf(stderr,
            "[N5-SPEC] rounds=%llu verified=%llu accepted=%llu (%.1f%%) trunc=%llu | SAM=%llu/%llu | MTP=%llu/%llu (draft=%.2fs) | SELF=%llu/%llu (draft=%.2fs, pref=%llu/%llu)\n",
            (unsigned long long)sbuf.total_verify_rounds,
            (unsigned long long)sbuf.total_draft_verified,
            (unsigned long long)sbuf.total_draft_accepted, acc_pct,
            (unsigned long long)sbuf.truncations,
            (unsigned long long)sam.accepted, (unsigned long long)sam.drafts,
            (unsigned long long)mtp.accepted, (unsigned long long)mtp.drafts, mtp.t_draft,
            (unsigned long long)sbuf.self_accepted, (unsigned long long)sbuf.self_drafts, sbuf.t_self_draft,
            (unsigned long long)sbuf.pref_hits, (unsigned long long)sbuf.pref_enqueued);
    }

    if (hot_path) n5_ec_save_hot(&model.ecache, hot_path);
    n5_spec_bufs_free(&sbuf);
    n5_mtp_free(&mtp);
    n5_sam_free(&sam);
    n5_model_free(&model);
    (void)n5_state_reset;
    (void)n5_state_rewind_kv_sidecar;
    (void)n5_sam_save_ring;
    (void)n5_sam_load_ring;
    (void)n5_advise_q4_dontneed;
    (void)n5_prefill_batch_ex;
    (void)n5_prefill_batch;
    return 0;
}
#endif
