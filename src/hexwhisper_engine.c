/*
 * hexwhisper_engine.c — Standalone compilation unit for `libhexwhisper.so` (`hexwhisper_api.h`).
 *
 * Compiles ONLY Whisper-Large-v3-Turbo (`n5_whisper.h`) + Hexagon v79 HMX Lite (`Q4_HMX_FP16_LITE`,
 * 4.5 MiB VTCM, 5 ms non-stalling acquire, CDSP 0 W idle sleep) + 6-core Oryon ARMv8.4 FP16/BF16/SDOT.
 * Zero 95B/35B LLM server bloat.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "hexwhisper_api.h"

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

#if defined(__aarch64__)
#include <arm_neon.h>
#if defined(__ARM_FEATURE_DOTPROD)
#define N5_HAS_ARM_DOT 1
#endif
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define N5_HAS_ARM_FP16 1
#endif
#endif

#if defined(__ANDROID__) || defined(Q4_LINUX_NPU)
#define HW_HAS_NPU 1
#ifndef Q4_EXPERIMENTAL_HMX
#define Q4_EXPERIMENTAL_HMX 1
#endif
#include <dlfcn.h>
#include "q4_npu_cmd.h"
#endif

/* ---- Minimal Portable Timing, Mmap, FP16/BF16, Thread-Pool & Batched Q4 SDOT Helpers ---- */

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

static inline float n5_bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)b) << 16;
    return v.f;
}

static inline uint16_t n5_f32_to_fp16(float x) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 fh = (__fp16)x;
    uint16_t h;
    memcpy(&h, &fh, 2);
    return h;
#else
    union { uint32_t u; float f; } v;
    v.f = x;
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
#endif
}

static inline float n5_fp16_to_f32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 fh;
    memcpy(&fh, &h, 2);
    return (float)fh;
#else
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    union { uint32_t u; float f; } v;
    if (exp == 0) {
        if (mant == 0) { v.u = sign; return v.f; }
        exp = 1;
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        mant &= 0x03FFu;
        v.u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        return v.f;
    } else if (exp == 31) {
        v.u = sign | 0x7F800000u | (mant << 13);
        return v.f;
    }
    v.u = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    return v.f;
#endif
}

static inline void n5_f32_to_fp16_buf(const float *src, uint16_t *dst, size_t n) {
    size_t i = 0;
#ifdef N5_HAS_ARM_FP16
    for (; i + 8 <= n; i += 8) {
        float16x4_t h0 = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t h1 = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
    }
#endif
    for (; i < n; i++) dst[i] = n5_f32_to_fp16(src[i]);
}

static inline void n5_fp16_to_f32_buf(const uint16_t *src, float *dst, size_t n) {
    size_t i = 0;
#ifdef N5_HAS_ARM_FP16
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(src + i));
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
#endif
    for (; i < n; i++) dst[i] = n5_fp16_to_f32(src[i]);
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

#define N5_MAX_THREADS 8
typedef void (*n5_fn_t)(int tid, int nt, void *ctx);
typedef struct n5_pool_s n5_pool_t;
typedef struct { n5_pool_t *p; int tid; } n5_parg_t;

struct n5_pool_s {
    int nt;
    int core_map[N5_MAX_THREADS];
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
            if (++spins < 1500u) {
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
            if (++spins < 100000u) n5_cpu_relax();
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
#if defined(__linux__)
    int order[8], freqs[8], ncpu = 0;
    n5_compute_core_order(order, freqs, &ncpu);
    if (ncpu >= 2 && freqs[order[0]] > 0) {
        for (int t = 0; t < p->nt; t++) p->core_map[t] = order[t % ncpu];
        atomic_fetch_add_explicit(&p->pin_epoch, 1u, memory_order_release);
        n5_pin_this_thread_one(p->core_map[0]);
    }
#endif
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
    atomic_fetch_add_explicit(&p->gen, 1u, memory_order_seq_cst);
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

typedef struct {
    const uint32_t *w;
    const uint16_t *s;
    const uint16_t *b;
    int M, K;
    uint32_t tile32_va;
} n5_q4_t;

typedef struct {
    char     name[96];
    uint64_t off;
    uint64_t size;
} n5_dent_t;

#define N5V_MAX_PATCHES 1600
typedef int (*n5v_hmx_fn_t)(void *ctx, const n5_q4_t *mat, int N, const float *X, float *Y);

typedef struct {
    int8_t *ev;
    int8_t *od;
    float  *sc;
    float  *sx;
    int     N;
    int     ng;
} n5v_q4x_gm_t;

static inline int n5v_q4x_gm_alloc(n5v_q4x_gm_t *q, int max_N, int max_K) {
    int max_ng = max_K >> 6;
    q->ev = (int8_t *)malloc((size_t)max_ng * (size_t)max_N * 32u);
    q->od = (int8_t *)malloc((size_t)max_ng * (size_t)max_N * 32u);
    q->sc = (float  *)malloc((size_t)max_ng * (size_t)max_N * sizeof(float));
    q->sx = (float  *)malloc((size_t)max_ng * (size_t)max_N * sizeof(float));
    q->N = 0; q->ng = 0;
    return (q->ev && q->od && q->sc && q->sx) ? 0 : -1;
}

static inline void n5v_q4x_gm_free(n5v_q4x_gm_t *q) {
    free(q->ev); free(q->od); free(q->sc); free(q->sx);
    memset(q, 0, sizeof(*q));
}

static inline void n5v_quantize_batch_gm(const float *X, int N, int K, n5v_q4x_gm_t *out) {
    int ng = K >> 6;
    out->N = N;
    out->ng = ng;
    for (int t = 0; t < N; t++) {
        const float *xt = X + (size_t)t * (size_t)K;
        for (int g = 0; g < ng; g++) {
            const float *xg = xt + g * 64;
            float amax = 0.0f, sx = 0.0f;
            for (int k = 0; k < 64; k++) {
                float v = xg[k];
                sx += v;
                float a = fabsf(v);
                if (a > amax) amax = a;
            }
            float sc = amax / 127.0f;
            float inv = sc > 1e-12f ? (1.0f / sc) : 0.0f;
            size_t idx = (size_t)g * (size_t)N + (size_t)t;
            out->sc[idx] = sc;
            out->sx[idx] = sx;
            int8_t *evp = out->ev + idx * 32u;
            int8_t *odp = out->od + idx * 32u;
            for (int k = 0; k < 32; k++) {
                float v0 = xg[2 * k] * inv, v1 = xg[2 * k + 1] * inv;
                int i0 = (int)(v0 >= 0.0f ? (v0 + 0.5f) : (v0 - 0.5f));
                int i1 = (int)(v1 >= 0.0f ? (v1 + 0.5f) : (v1 - 0.5f));
                if (i0 > 127) i0 = 127; else if (i0 < -127) i0 = -127;
                if (i1 > 127) i1 = 127; else if (i1 < -127) i1 = -127;
                evp[k] = (int8_t)i0;
                odp[k] = (int8_t)i1;
            }
        }
    }
}

typedef struct {
    const n5_q4_t      *mat;
    const float        *X;
    const n5v_q4x_gm_t *qx;
    float              *Y;
    int                 N;
    atomic_int          next_r;
} n5v_gemm_job_t;

static void n5v_q4_gemm_worker(int tid, int nt, void *ctx) {
    (void)tid; (void)nt;
    n5v_gemm_job_t *j = (n5v_gemm_job_t *)ctx;
    int M = j->mat->M, K = j->mat->K, ng = K >> 6, N = j->N;
    const uint8_t  *wb = (const uint8_t *)j->mat->w;
    const uint16_t *sb = j->mat->s;
    const uint16_t *bb = j->mat->b;
    size_t row_w = (size_t)(K >> 1);
    float acc[N5V_MAX_PATCHES];

#ifdef N5_HAS_ARM_DOT
    const n5v_q4x_gm_t *qx = j->qx;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 16, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + 16; if (r1 > M) r1 = M;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = wb + (size_t)r * row_w;
            const uint16_t *sr = sb + (size_t)r * (size_t)ng;
            const uint16_t *br = bb + (size_t)r * (size_t)ng;
            memset(acc, 0, (size_t)N * sizeof(float));
            for (int g = 0; g < ng; g++) {
                float wsc = n5_bf16_to_f32(sr[g]);
                float wbi = n5_bf16_to_f32(br[g]);
                uint8x16_t pa = vld1q_u8(wr + g * 32);
                uint8x16_t pb = vld1q_u8(wr + g * 32 + 16);
                int8x16_t we0 = vreinterpretq_s8_u8(vandq_u8(pa, m0f));
                int8x16_t wo0 = vreinterpretq_s8_u8(vshrq_n_u8(pa, 4));
                int8x16_t we1 = vreinterpretq_s8_u8(vandq_u8(pb, m0f));
                int8x16_t wo1 = vreinterpretq_s8_u8(vshrq_n_u8(pb, 4));
                size_t gbase = (size_t)g * (size_t)N;
                const int8_t *evg = qx->ev + gbase * 32u;
                const int8_t *odg = qx->od + gbase * 32u;
                const float  *scg = qx->sc + gbase;
                const float  *sxg = qx->sx + gbase;
                float32x4_t vwsc = vdupq_n_f32(wsc);
                float32x4_t vwbi = vdupq_n_f32(wbi);
                int t = 0;
                for (; t + 4 <= N; t += 4) {
                    const int8_t *e0 = evg + (size_t)(t + 0) * 32u, *o0 = odg + (size_t)(t + 0) * 32u;
                    const int8_t *e1 = evg + (size_t)(t + 1) * 32u, *o1 = odg + (size_t)(t + 1) * 32u;
                    const int8_t *e2 = evg + (size_t)(t + 2) * 32u, *o2 = odg + (size_t)(t + 2) * 32u;
                    const int8_t *e3 = evg + (size_t)(t + 3) * 32u, *o3 = odg + (size_t)(t + 3) * 32u;
                    int32x4_t d0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(e0)), wo0, vld1q_s8(o0));
                    d0 = vdotq_s32(vdotq_s32(d0, we1, vld1q_s8(e0 + 16)), wo1, vld1q_s8(o0 + 16));
                    int32x4_t d1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(e1)), wo0, vld1q_s8(o1));
                    d1 = vdotq_s32(vdotq_s32(d1, we1, vld1q_s8(e1 + 16)), wo1, vld1q_s8(o1 + 16));
                    int32x4_t d2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(e2)), wo0, vld1q_s8(o2));
                    d2 = vdotq_s32(vdotq_s32(d2, we1, vld1q_s8(e2 + 16)), wo1, vld1q_s8(o2 + 16));
                    int32x4_t d3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(e3)), wo0, vld1q_s8(o3));
                    d3 = vdotq_s32(vdotq_s32(d3, we1, vld1q_s8(e3 + 16)), wo1, vld1q_s8(o3 + 16));
                    int32x4_t id = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                    float32x4_t va = vld1q_f32(acc + t);
                    va = vfmaq_f32(va, vmulq_f32(vcvtq_f32_s32(id), vld1q_f32(scg + t)), vwsc);
                    va = vfmaq_f32(va, vld1q_f32(sxg + t), vwbi);
                    vst1q_f32(acc + t, va);
                }
                for (; t < N; t++) {
                    const int8_t *et = evg + (size_t)t * 32u, *ot = odg + (size_t)t * 32u;
                    int32x4_t d = vdotq_s32(vdotq_s32(vdupq_n_s32(0), we0, vld1q_s8(et)), wo0, vld1q_s8(ot));
                    d = vdotq_s32(vdotq_s32(d, we1, vld1q_s8(et + 16)), wo1, vld1q_s8(ot + 16));
                    acc[t] += (float)vaddvq_s32(d) * scg[t] * wsc + sxg[t] * wbi;
                }
            }
            for (int t = 0; t < N; t++) j->Y[(size_t)t * (size_t)M + (size_t)r] = acc[t];
        }
    }
#else
    (void)j->qx;
    float w_deq[64];
    for (;;) {
        int r0 = atomic_fetch_add_explicit(&j->next_r, 16, memory_order_relaxed);
        if (r0 >= M) break;
        int r1 = r0 + 16; if (r1 > M) r1 = M;
        for (int r = r0; r < r1; r++) {
            const uint8_t  *wr = wb + (size_t)r * row_w;
            const uint16_t *sr = sb + (size_t)r * (size_t)ng;
            const uint16_t *br = bb + (size_t)r * (size_t)ng;
            memset(acc, 0, (size_t)N * sizeof(float));
            for (int g = 0; g < ng; g++) {
                float wsc = n5_bf16_to_f32(sr[g]);
                float wbi = n5_bf16_to_f32(br[g]);
                const uint8_t *wg = wr + g * 32;
                for (int k = 0; k < 32; k++) {
                    uint8_t byte = wg[k];
                    w_deq[2 * k]     = (float)(byte & 0x0Fu) * wsc + wbi;
                    w_deq[2 * k + 1] = (float)(byte >> 4)    * wsc + wbi;
                }
                for (int t = 0; t < N; t++) {
                    const float *xg = j->X + (size_t)t * (size_t)K + g * 64;
                    float dot = 0.0f;
                    for (int k = 0; k < 64; k++) dot += w_deq[k] * xg[k];
                    acc[t] += dot;
                }
            }
            for (int t = 0; t < N; t++) j->Y[(size_t)t * (size_t)M + (size_t)r] = acc[t];
        }
    }
#endif
}

static void n5v_q4_gemm(n5_pool_t *pool, const n5_q4_t *mat, int N, const float *X, float *Y,
                        n5v_q4x_gm_t *qx, n5v_hmx_fn_t hmx_fn, void *hmx_ctx, int *hmx_hits) {
    if (hmx_fn && N >= 16 && (mat->K & 255) == 0 && (mat->M & 31) == 0 && mat->K <= 8192) {
        if (hmx_fn(hmx_ctx, mat, N, X, Y) == 0) {
            if (hmx_hits) (*hmx_hits)++;
            return;
        }
    }
#ifdef N5_HAS_ARM_DOT
    if (!qx->ev) {
        if (n5v_q4x_gm_alloc(qx, N5V_MAX_PATCHES, 8192) != 0) return;
    }
    n5v_quantize_batch_gm(X, N, mat->K, qx);
#else
    (void)qx;
#endif
    n5v_gemm_job_t j = { mat, X, qx, Y, N, 0 };
    n5_pool_run(pool, n5v_q4_gemm_worker, &j);
}

#include "n5_whisper.h"

/* ---- Hexagon v79 HMX Lite Client (4.5 MiB VTCM, 5 ms Non-Stalling Acquire, Optional ION Stage) ---- */

#ifdef HW_HAS_NPU
#define HW_CDSP_DOMAIN     3
#define HW_DSPRPC_UNSIGNED 2
#define HW_SCALARS(m,i,o)  ((((uint32_t)(m))<<24)|(((uint32_t)(i))<<16)|(((uint32_t)(o))<<8))
typedef uint64_t hw_handle64;
typedef union { struct { void *pv; size_t nLen; } buf; uint32_t h; } hw_rarg;
struct hw_umod { int domain; int enable; };

typedef struct {
    uint8_t *host;
    size_t   size;
    int      fd;
    uint32_t dsp_va;
} hw_chunk_t;

typedef struct {
    int enabled;
    int hmx_enabled;
    void *lib;
    hw_handle64 handle;
    void *dq;
    int (*h_invoke)(hw_handle64, uint32_t, hw_rarg *);
    int (*h_close)(hw_handle64);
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
    hw_chunk_t chunks[24];
    size_t     chunk_used[24];
    int        n_chunks;
    hw_chunk_t stage_chunk;
    const void *stage_last_w;
} hw_npu_t;

static int hw_npu_dq_read_fast(hw_npu_t *n, q4_npu_resp_t *resp) {
    uint32_t rf = 0, nb = 0, ml = 0;
    struct q4_dq_buffer rxb[4];
    memset(resp, 0, sizeof(*resp));
    if (n->dq_read_nb) {
        for (int spin = 0; spin < 1000; spin++) {
            if (n->dq_read_nb(n->dq, &rf, 4, &nb, rxb, sizeof(*resp), &ml, (uint8_t *)resp) == 0) return 0;
            n5_cpu_relax();
        }
    }
    return n->dq_read(n->dq, &rf, 4, &nb, rxb, sizeof(*resp), &ml, (uint8_t *)resp, Q4_DQ_TIMEOUT_NONE);
}

static int hw_npu_dq_call(hw_npu_t *n, q4_npu_cmd_t *cmd, struct q4_dq_buffer *txb, uint32_t n_txb) {
    cmd->hdr.seq = ++n->seq;
    uint32_t wf = Q4_DQ_PKT_MESSAGE | (n_txb ? Q4_DQ_PKT_BUFFERS : 0u);
    if (n->dq_write(n->dq, wf, n_txb, txb, sizeof(*cmd), (const uint8_t *)cmd, Q4_DQ_TIMEOUT_NONE) != 0) return -1;
    q4_npu_resp_t resp;
    if (hw_npu_dq_read_fast(n, &resp) != 0) return -2;
    return resp.status;
}

static int hw_npu_set_power(hw_npu_t *n, int turbo) {
    if (!n || !n->enabled) return 0;
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.pwr.op = Q4_OP_PWR_VOTE;
    cmd.pwr.mode = turbo ? 1u : 0u;
    return hw_npu_dq_call(n, &cmd, NULL, 0);
}

static int hw_npu_map_chunk(hw_npu_t *n, size_t bytes, hw_chunk_t *out) {
    if (n->n_chunks >= 24) return -1;
    size_t sz = (bytes + 4095u) & ~4095u;
    void *p = n->rpcmem_alloc(25, 1, (int)sz);
    if (!p) return -2;
    int fd = n->rpcmem_to_fd(p);
    if (n->fastrpc_mmap(HW_CDSP_DOMAIN, fd, p, 0, sz, 3) != 0) { n->rpcmem_free(p); return -3; }
    n->ctrl_in[0] = (uint32_t)fd;
    n->ctrl_in[1] = (uint32_t)sz;
    hw_rarg pa[2] = { {.buf={n->ctrl_in, 16}}, {.buf={n->ctrl_out, 16}} };
    if (n->h_invoke(n->handle, HW_SCALARS(3, 1, 1), pa) != 0 || n->ctrl_out[0] != 0 || n->ctrl_out[1] == 0) {
        n->fastrpc_munmap(HW_CDSP_DOMAIN, fd, p, sz);
        n->rpcmem_free(p);
        return -4;
    }
    hw_chunk_t c = { (uint8_t *)p, sz, fd, n->ctrl_out[1] };
    n->chunk_used[n->n_chunks] = 0;
    n->chunks[n->n_chunks++] = c;
    if (out) *out = c;
    return 0;
}

static void *g_hw_cdsprpc_lib = NULL;
static pthread_mutex_t g_hw_cdsprpc_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_hw_rpcmem_inited = 0;

static void hw_npu_shutdown(hw_npu_t *n) {
    if (!n) return;
    if (n->enabled) {
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.hdr.op = Q4_OP_STOP;
        hw_npu_dq_call(n, &cmd, NULL, 0);
        n->h_invoke(n->handle, HW_SCALARS(4, 0, 0), NULL);
    }
    if (n->dq && n->dq_close) n->dq_close(n->dq);
    for (int i = 0; i < n->n_chunks; i++) {
        n->fastrpc_munmap(HW_CDSP_DOMAIN, n->chunks[i].fd, n->chunks[i].host, n->chunks[i].size);
        n->rpcmem_free(n->chunks[i].host);
    }
    if (n->io_buf && n->fastrpc_munmap && n->io_mapped) n->fastrpc_munmap(HW_CDSP_DOMAIN, n->io_fd, n->io_buf, Q4_NPU_IO_TOTAL);
    if (n->io_buf && n->rpcmem_free) n->rpcmem_free(n->io_buf);
    if (n->ctrl_in && n->rpcmem_free) n->rpcmem_free(n->ctrl_in);
    if (n->ctrl_out && n->rpcmem_free) n->rpcmem_free(n->ctrl_out);
    if (n->handle && n->h_close) n->h_close(n->handle);
    /* Keep libcdsprpc.so & rpcmem_init alive across trim/re-open cycles (Qualcomm FastRPC TLS requirement) */
    memset(n, 0, sizeof(*n));
}

static int hw_npu_init(hw_npu_t *n, const char *skel_dir) {
    memset(n, 0, sizeof(*n));
    char eb[1024];
    if (skel_dir && skel_dir[0]) {
        snprintf(eb, sizeof(eb), "%s;/data/local/tmp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp", skel_dir);
    } else {
        snprintf(eb, sizeof(eb), "/data/local/tmp;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp");
    }
    setenv("ADSP_LIBRARY_PATH", eb, 1);
    setenv("DSP_LIBRARY_PATH", eb, 1);

    pthread_mutex_lock(&g_hw_cdsprpc_mu);
    if (!g_hw_cdsprpc_lib) {
        g_hw_cdsprpc_lib = dlopen("libcdsprpc.so", RTLD_NOW);
        if (!g_hw_cdsprpc_lib) g_hw_cdsprpc_lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    }
    n->lib = g_hw_cdsprpc_lib;
    pthread_mutex_unlock(&g_hw_cdsprpc_mu);
    if (!n->lib) goto fail;

    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(n->lib, "remote_session_control");
    int (*h_open)(const char *, hw_handle64 *)   = dlsym(n->lib, "remote_handle64_open");
    n->h_invoke        = dlsym(n->lib, "remote_handle64_invoke");
    n->h_close         = dlsym(n->lib, "remote_handle64_close");
    void (*rpcmem_init)(void) = dlsym(n->lib, "rpcmem_init");
    n->rpcmem_deinit   = dlsym(n->lib, "rpcmem_deinit");
    n->rpcmem_alloc    = dlsym(n->lib, "rpcmem_alloc");
    n->rpcmem_free     = dlsym(n->lib, "rpcmem_free");
    n->rpcmem_to_fd    = dlsym(n->lib, "rpcmem_to_fd");
    n->fastrpc_mmap    = dlsym(n->lib, "fastrpc_mmap");
    n->fastrpc_munmap  = dlsym(n->lib, "fastrpc_munmap");
    n->dq_create       = dlsym(n->lib, "dspqueue_create");
    n->dq_export       = dlsym(n->lib, "dspqueue_export");
    n->dq_close        = dlsym(n->lib, "dspqueue_close");
    n->dq_write        = dlsym(n->lib, "dspqueue_write");
    n->dq_read         = dlsym(n->lib, "dspqueue_read");
    n->dq_read_nb      = dlsym(n->lib, "dspqueue_read_noblock");
    if (!sess_ctrl || !h_open || !n->h_invoke || !rpcmem_init || !n->dq_create || !n->dq_write || !n->dq_read) goto fail;

    struct hw_umod umod = { HW_CDSP_DOMAIN, 1 };
    if (sess_ctrl(HW_DSPRPC_UNSIGNED, &umod, sizeof(umod)) != 0) goto fail;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &n->handle) != 0) goto fail;
    pthread_mutex_lock(&g_hw_cdsprpc_mu);
    if (!g_hw_rpcmem_inited) {
        rpcmem_init();
        g_hw_rpcmem_inited = 1;
    }
    pthread_mutex_unlock(&g_hw_cdsprpc_mu);
    n->ctrl_in  = (uint32_t *)n->rpcmem_alloc(25, 1, 64);
    n->ctrl_out = (uint32_t *)n->rpcmem_alloc(25, 1, 64);
    n->io_buf   = (uint8_t  *)n->rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    if (!n->ctrl_in || !n->ctrl_out || !n->io_buf) goto fail;
    n->io_fd = n->rpcmem_to_fd(n->io_buf);
    if (n->fastrpc_mmap(HW_CDSP_DOMAIN, n->io_fd, n->io_buf, 0, Q4_NPU_IO_TOTAL, 3) != 0) goto fail;
    n->io_mapped = 1;
    uint64_t qid = 0;
    if (n->dq_create(HW_CDSP_DOMAIN, 0, 16384, 16384, NULL, NULL, NULL, &n->dq) != 0) goto fail;
    if (n->dq_export(n->dq, &qid) != 0) goto fail;

    /* Request Q4_HMX_FP16_LITE (4.5 MiB VTCM + 5 ms non-stalling acquire); fallback to Q4_HMX_FP16 on older skel */
    n->ctrl_in[0] = (uint32_t)(qid & 0xffffffffu);
    n->ctrl_in[1] = (uint32_t)(qid >> 32);
    n->ctrl_in[2] = (uint32_t)n->io_fd;
    n->ctrl_in[3] = Q4_NPU_IO_TOTAL;
    n->ctrl_in[4] = Q4_HMX_FP16_LITE;
    hw_rarg pa[2] = { {.buf={n->ctrl_in, 32}}, {.buf={n->ctrl_out, 32}} };
    if (n->h_invoke(n->handle, HW_SCALARS(2, 1, 1), pa) != 0 || n->ctrl_out[3] != 0 || n->ctrl_out[4] == 0) goto fail;
    n->io_va = n->ctrl_out[4];
    n->hmx_enabled = (n->ctrl_out[5] == Q4_HMX_FP16) ? 1 : 0;
    n->enabled = 1;
    if (!n->hmx_enabled) {
        /* VTCM held by another process (e.g. Hexa 95B/35B LLM): close PD immediately so 0 CDSP overhead remains! */
        hw_npu_shutdown(n);
        return -2;
    }
    hw_npu_set_power(n, 0); /* park in 0 W idle sleep until transcribe() runs */
    return 0;
fail:
    hw_npu_shutdown(n);
    return -1;
}

static void hw_clear_staged_vas(n5w_session_t *ws) {
    for (int l = 0; l < N5W_ENC_LAYERS; l++) {
        ws->enc[l].qkv.w_va = ws->enc[l].qkv.s_va = ws->enc[l].qkv.b_va = 0;
        ws->enc[l].out.w_va = ws->enc[l].out.s_va = ws->enc[l].out.b_va = 0;
        ws->enc[l].fc1.w_va = ws->enc[l].fc1.s_va = ws->enc[l].fc1.b_va = 0;
        ws->enc[l].fc2.w_va = ws->enc[l].fc2.s_va = ws->enc[l].fc2.b_va = 0;
    }
    for (int l = 0; l < N5W_DEC_LAYERS; l++) {
        ws->dec[l].ckv.w_va  = ws->dec[l].ckv.s_va  = ws->dec[l].ckv.b_va  = 0;
        ws->dec[l].sqkv.w_va = ws->dec[l].sqkv.s_va = ws->dec[l].sqkv.b_va = 0;
        ws->dec[l].sout.w_va = ws->dec[l].sout.s_va = ws->dec[l].sout.b_va = 0;
        ws->dec[l].cq.w_va   = ws->dec[l].cq.s_va   = ws->dec[l].cq.b_va   = 0;
        ws->dec[l].cout.w_va = ws->dec[l].cout.s_va = ws->dec[l].cout.b_va = 0;
        ws->dec[l].fc1.w_va  = ws->dec[l].fc1.s_va  = ws->dec[l].fc1.b_va  = 0;
        ws->dec[l].fc2.w_va  = ws->dec[l].fc2.s_va  = ws->dec[l].fc2.b_va  = 0;
    }
}

static int hw_stage_one_mat(hw_npu_t *n, n5w_mat_t *m) {
    int M = m->q.M, K = m->q.K;
    size_t w_sz  = (m->w_bits == 8) ? ((size_t)M * (size_t)K) : ((size_t)M * (size_t)(K >> 1));
    size_t s_sz  = (size_t)M * (size_t)(K >> 6) * 2u;
    size_t s_off = (w_sz + 127u) & ~127u;
    size_t b_off = (s_off + s_sz + 127u) & ~127u;
    size_t tot   = (b_off + s_sz + 127u) & ~127u;

    int ci = -1;
    for (int i = 0; i < n->n_chunks; i++) {
        if (&n->chunks[i] == &n->stage_chunk || n->chunks[i].host == n->stage_chunk.host) continue;
        if (n->chunks[i].size >= n->chunk_used[i] + tot) { ci = i; break; }
    }
    if (ci < 0) {
        size_t csz = 32u * 1024u * 1024u;
        if (tot > csz) csz = (tot + 4095u) & ~4095u;
        if (hw_npu_map_chunk(n, csz, NULL) != 0) return -1;
        ci = n->n_chunks - 1;
    }
    size_t base_off = n->chunk_used[ci];
    uint8_t *dst = n->chunks[ci].host + base_off;
    memcpy(dst,         m->q.w, w_sz);
    memcpy(dst + s_off, m->q.s, s_sz);
    memcpy(dst + b_off, m->q.b, s_sz);
    uint32_t base_va = n->chunks[ci].dsp_va + (uint32_t)base_off;
    m->w_va = base_va;
    m->s_va = base_va + (uint32_t)s_off;
    m->b_va = base_va + (uint32_t)b_off;
    n->chunk_used[ci] += tot;
    return 0;
}

static void hw_stage_all_ion(hw_npu_t *n, n5w_session_t *ws) {
    if (!n || !n->enabled || !n->hmx_enabled) return;
    for (int l = 0; l < N5W_ENC_LAYERS; l++) {
        if (hw_stage_one_mat(n, &ws->enc[l].qkv) != 0) break;
        if (hw_stage_one_mat(n, &ws->enc[l].out) != 0) break;
        if (hw_stage_one_mat(n, &ws->enc[l].fc1) != 0) break;
        if (hw_stage_one_mat(n, &ws->enc[l].fc2) != 0) break;
    }
    for (int l = 0; l < N5W_DEC_LAYERS; l++) {
        (void)hw_stage_one_mat(n, &ws->dec[l].ckv);
    }
    /* Flush all pre-staged ION chunks to DDR/DSP once */
    for (int i = 0; i < n->n_chunks; i++) {
        if (n->chunk_used[i] == 0) continue;
        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.hdr.op = Q4_OP_NOP;
        struct q4_dq_buffer b = { (uint32_t)n->chunks[i].fd, (uint32_t)((n->chunk_used[i] + 127u) & ~127u), 0u,
                                  Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
        (void)hw_npu_dq_call(n, &cmd, &b, 1u);
    }
}

static int hw_npu_linear_hmx_ex(void *ctx, const n5w_mat_t *mat, int B, const float *X, float *Y) {
    hw_npu_t *n = (hw_npu_t *)ctx;
    if (!n || !n->enabled || !n->hmx_enabled || !mat || !mat->q.w || !mat->q.s || !mat->q.b) return -1;
    int M = mat->q.M, K = mat->q.K, w_bits = mat->w_bits;
    if (B < 16 || K < 256 || K > 8192 || (M & 31) != 0) return -1;
    if (w_bits == 4 && (K & 255) != 0) return -1;
    if (w_bits == 8 && (K & 127) != 0) return -1;

    uint32_t w_va = mat->w_va, s_va = mat->s_va, b_va = mat->b_va;
    int need_w_flush = 0;
    size_t tot = 0;

    if (!w_va) {
        size_t w_sz  = (w_bits == 8) ? ((size_t)M * (size_t)K) : ((size_t)M * (size_t)(K >> 1));
        size_t s_sz  = (size_t)M * (size_t)(K >> 6) * 2u;
        size_t s_off = (w_sz + 127u) & ~127u;
        size_t b_off = (s_off + s_sz + 127u) & ~127u;
        tot          = (b_off + s_sz + 127u) & ~127u;
        const size_t STAGE_CAP = 16u * 1024u * 1024u;
        if (tot > STAGE_CAP) return -1;
        if (!n->stage_chunk.host) {
            if (hw_npu_map_chunk(n, STAGE_CAP, &n->stage_chunk) != 0) return -2;
            n->chunk_used[n->n_chunks - 1] = n->stage_chunk.size;
            n->stage_last_w = NULL;
        }
        need_w_flush = (n->stage_last_w != (const void *)mat->q.w);
        if (need_w_flush) {
            memcpy(n->stage_chunk.host,         mat->q.w, w_sz);
            memcpy(n->stage_chunk.host + s_off, mat->q.s, s_sz);
            memcpy(n->stage_chunk.host + b_off, mat->q.b, s_sz);
            n->stage_last_w = NULL;
        }
        w_va = n->stage_chunk.dsp_va;
        s_va = n->stage_chunk.dsp_va + (uint32_t)s_off;
        b_va = n->stage_chunk.dsp_va + (uint32_t)b_off;
    }

    size_t per_tok = 2u * (size_t)(K + M);
    int max_b = (int)((Q4_NPU_IO_TOTAL - 256u) / (per_tok > 0 ? per_tok : 1u));
    if (max_b > Q4_HMX_FP16_MAX_B) max_b = Q4_HMX_FP16_MAX_B;
    if (max_b >= 32) max_b &= ~31;
    if (max_b < 16) return -3;

    for (int b0 = 0; b0 < B; b0 += max_b) {
        int nb = (B - b0 < max_b) ? (B - b0) : max_b;
        uint32_t x_bytes = (uint32_t)((size_t)nb * (size_t)K * 2u);
        uint32_t y_off   = (x_bytes + 127u) & ~127u;
        uint32_t y_bytes = (uint32_t)((size_t)nb * (size_t)M * 2u);
        if (y_off + y_bytes > Q4_NPU_IO_TOTAL) return -4;
        n5_f32_to_fp16_buf(X + (size_t)b0 * (size_t)K, (uint16_t *)n->io_buf, (size_t)nb * (size_t)K);

        q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
        cmd.gemv.op = Q4_OP_HMX_FP16_GEMM;
        cmd.gemv.seq = ++n->seq;
        cmd.gemv.in_dim = (uint32_t)K;
        cmd.gemv.group_size = Q4_HMX_GS_PACK(64, w_bits, Q4_HMX_F_X_FP16 | Q4_HMX_F_Y_FP16 | Q4_HMX_F_USE_DMA);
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
        txb[0].fd     = (uint32_t)n->io_fd;
        txb[0].size   = (x_bytes + 127u) & ~127u;
        txb[0].offset = 0u;
        txb[0].flags  = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
        uint32_t n_txb = 1u;
        int did_w_flush = 0;
        if (need_w_flush) {
            txb[1].fd     = (uint32_t)n->stage_chunk.fd;
            txb[1].size   = (uint32_t)tot;
            txb[1].offset = 0u;
            txb[1].flags  = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            n_txb = 2u;
            did_w_flush = 1;
        }
        if (n->dq_write(n->dq, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, n_txb, txb,
                        sizeof(cmd), (const uint8_t *)&cmd, Q4_DQ_TIMEOUT_NONE) != 0) {
            n->stage_last_w = NULL;
            return -5;
        }
        q4_npu_resp_t resp;
        if (hw_npu_dq_read_fast(n, &resp) != 0 || resp.status != 0) {
            n->stage_last_w = NULL;
            return -6;
        }
        if (did_w_flush) {
            need_w_flush = 0;
            n->stage_last_w = (const void *)mat->q.w;
        }
        n5_fp16_to_f32_buf((const uint16_t *)(n->io_buf + y_off), Y + (size_t)b0 * (size_t)M, (size_t)nb * (size_t)M);
    }
    return 0;
}
#endif /* HW_HAS_NPU */

/* ---- Session Implementation ---- */

struct hexwhisper_session {
    char             model_path[512];
    char             skel_dir[512];
    int              n_threads;
    int              use_npu;
    int              stage_ion;
    int              int8_lmhead;
    n5_pool_t        pool;
    n5w_session_t    w_sess;
#ifdef HW_HAS_NPU
    hw_npu_t         npu;
    int              ion_staged;
#endif
    _Atomic int      in_flight;
    _Atomic int      in_flight_abort;
    _Atomic int      trim_pending;
#ifndef _WIN32
    pthread_mutex_t  mu;
    pthread_mutex_t  abort_mu;
#else
    CRITICAL_SECTION mu;
    CRITICAL_SECTION abort_mu;
#endif
    int64_t          active_req_id;
    int64_t          aborted_ids[8];
    uint32_t         aborted_cursor;
};

static int hw_req_is_aborted(hexwhisper_session_t *s, int64_t req_id) {
    if (req_id <= 0) return 0;
    int hit = 0;
#ifndef _WIN32
    pthread_mutex_lock(&s->abort_mu);
#else
    EnterCriticalSection(&s->abort_mu);
#endif
    for (int i = 0; i < 8; i++) {
        if (s->aborted_ids[i] == req_id) { hit = 1; break; }
    }
#ifndef _WIN32
    pthread_mutex_unlock(&s->abort_mu);
#else
    LeaveCriticalSection(&s->abort_mu);
#endif
    return hit;
}

static void hw_trim_locked(hexwhisper_session_t *s) {
    atomic_store_explicit(&s->trim_pending, 0, memory_order_relaxed);
#ifdef HW_HAS_NPU
    if (s->npu.enabled) {
        hw_clear_staged_vas(&s->w_sess);
        hw_npu_shutdown(&s->npu);
        s->ion_staged = 0;
    }
#endif
    n5_whisper_session_drop_pages(&s->w_sess);
}

void hexwhisper_default_config(hexwhisper_config_t *cfg) {
    if (!cfg) return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_threads   = 6; /* 6 fastest Oryon cores avoids background-daemon interference on cores 6-7 */
    cfg->use_npu     = 1;
    cfg->stage_ion   = 0;
    cfg->int8_lmhead = 0; /* exact BF16 vbfdotq_f32 by default */
}

hexwhisper_session_t *hexwhisper_open(const hexwhisper_config_t *cfg, int *out_err) {
    if (out_err) *out_err = HEXWHISPER_OK;
    if (!cfg || !cfg->model_path || !cfg->model_path[0]) {
        if (out_err) *out_err = HEXWHISPER_ERR_BAD_ARG;
        return NULL;
    }
    hexwhisper_session_t *s = (hexwhisper_session_t *)calloc(1, sizeof(*s));
    if (!s) {
        if (out_err) *out_err = HEXWHISPER_ERR_OOM;
        return NULL;
    }
    snprintf(s->model_path, sizeof(s->model_path), "%s", cfg->model_path);
    if (cfg->skel_dir) snprintf(s->skel_dir, sizeof(s->skel_dir), "%s", cfg->skel_dir);
    s->n_threads   = (cfg->n_threads > 0 && cfg->n_threads <= 8) ? cfg->n_threads : 6;
    s->use_npu     = cfg->use_npu ? 1 : 0;
    s->stage_ion   = cfg->stage_ion ? 1 : 0;
    s->int8_lmhead = cfg->int8_lmhead ? 1 : 0;

#ifndef _WIN32
    pthread_mutex_init(&s->mu, NULL);
    pthread_mutex_init(&s->abort_mu, NULL);
#else
    InitializeCriticalSection(&s->mu);
    InitializeCriticalSection(&s->abort_mu);
#endif
    n5_pool_init(&s->pool, s->n_threads);

    int warm_mode = s->int8_lmhead ? 2 : 1;
    int rc = n5_whisper_session_init(&s->w_sess, &s->pool, s->model_path, warm_mode);
    if (rc != N5W_OK) {
        n5_pool_destroy(&s->pool);
#ifndef _WIN32
        pthread_mutex_destroy(&s->mu);
        pthread_mutex_destroy(&s->abort_mu);
#else
        DeleteCriticalSection(&s->mu);
        DeleteCriticalSection(&s->abort_mu);
#endif
        free(s);
        if (out_err) *out_err = rc;
        return NULL;
    }

#ifdef HW_HAS_NPU
    /* Only keep persistent CDSP/VTCM open across idle periods when stage_ion==1 is explicitly requested.
     * Default IME mode (stage_ion==0) acquires 8 MiB VTCM/HMX strictly per transcribe() and releases on exit
     * so Hexa LLM and camera/system CDSP clients never see VTCM contention during KEEP_MS idle windows (#39)! */
    if (s->use_npu && s->stage_ion) {
        if (hw_npu_init(&s->npu, s->skel_dir) == 0) {
            hw_npu_set_power(&s->npu, 1);
            hw_stage_all_ion(&s->npu, &s->w_sess);
            hw_npu_set_power(&s->npu, 0);
            s->ion_staged = 1;
        }
    }
#endif
    return s;
}

int hexwhisper_transcribe_id(hexwhisper_session_t *s, int64_t request_id,
                             const int16_t *pcm16, int n_samples,
                             const char *lang, const char *initial_prompt,
                             const volatile int *abort_flag,
                             char *out_text, size_t out_cap,
                             hexwhisper_stats_t *out_stats) {
    if (out_stats) memset(out_stats, 0, sizeof(*out_stats));
    if (out_text && out_cap > 0) out_text[0] = '\0';
    if (!s || !pcm16 || n_samples <= 0 || !out_text || out_cap < 4) {
        if (out_stats) out_stats->rc = HEXWHISPER_ERR_BAD_ARG;
        return HEXWHISPER_ERR_BAD_ARG;
    }
    if ((abort_flag && *abort_flag != 0) || hw_req_is_aborted(s, request_id)) {
        if (out_stats) out_stats->rc = HEXWHISPER_ERR_ABORTED;
        return HEXWHISPER_ERR_ABORTED;
    }

#ifndef _WIN32
    pthread_mutex_lock(&s->mu);
#else
    EnterCriticalSection(&s->mu);
#endif

    /* Re-check request_id cancellation after acquiring session mutex (zero early-cancel race!) */
    if ((abort_flag && *abort_flag != 0) || hw_req_is_aborted(s, request_id)) {
        if (atomic_load_explicit(&s->trim_pending, memory_order_acquire)) hw_trim_locked(s);
#ifndef _WIN32
        pthread_mutex_unlock(&s->mu);
#else
        LeaveCriticalSection(&s->mu);
#endif
        if (out_stats) out_stats->rc = HEXWHISPER_ERR_ABORTED;
        return HEXWHISPER_ERR_ABORTED;
    }

#ifndef _WIN32
    pthread_mutex_lock(&s->abort_mu);
#else
    EnterCriticalSection(&s->abort_mu);
#endif
    s->active_req_id = request_id;
    atomic_store_explicit(&s->in_flight_abort, 0, memory_order_relaxed);
    atomic_store_explicit(&s->in_flight, 1, memory_order_release);
#ifndef _WIN32
    pthread_mutex_unlock(&s->abort_mu);
#else
    LeaveCriticalSection(&s->abort_mu);
#endif

    n5w_hmx_ex_fn_t hmx_ex = NULL;
    void *hmx_ctx = NULL;
#ifdef HW_HAS_NPU
    if (s->use_npu && !s->npu.enabled) {
        /* Re-open lazy/trimmed HMX session (~8 ms; fails in <=8 ms if Hexa holds 8 MiB VTCM!) */
        if (hw_npu_init(&s->npu, s->skel_dir) == 0 && s->stage_ion && !s->ion_staged) {
            hw_npu_set_power(&s->npu, 1);
            hw_stage_all_ion(&s->npu, &s->w_sess);
            s->ion_staged = 1;
        }
    }
    if (s->npu.enabled && s->npu.hmx_enabled) {
        hw_npu_set_power(&s->npu, 1);
        hmx_ex  = hw_npu_linear_hmx_ex;
        hmx_ctx = &s->npu;
    }
#endif

    n5w_abort_t ab = { &s->in_flight_abort, abort_flag };
    n5w_stats_t nst;
    int rc = n5_whisper_session_transcribe(&s->w_sess, &s->pool, pcm16, n_samples,
                                           lang, initial_prompt,
                                           hmx_ex, NULL, hmx_ctx, &ab,
                                           out_text, out_cap, &nst);

#ifdef HW_HAS_NPU
    if (s->npu.enabled) {
        if (!s->stage_ion) {
            /* Release 8 MiB VTCM, HMX & CDSP PD immediately after transcribe so 0 DSP resources are held idle! */
            hw_clear_staged_vas(&s->w_sess);
            hw_npu_shutdown(&s->npu);
            s->ion_staged = 0;
        } else {
            hw_npu_set_power(&s->npu, 0); /* 0 W idle CDSP sleep for persistent ION server mode */
        }
    }
#endif

#ifndef _WIN32
    pthread_mutex_lock(&s->abort_mu);
#else
    EnterCriticalSection(&s->abort_mu);
#endif
    s->active_req_id = 0;
    atomic_store_explicit(&s->in_flight, 0, memory_order_release);
    atomic_store_explicit(&s->in_flight_abort, 0, memory_order_relaxed);
#ifndef _WIN32
    pthread_mutex_unlock(&s->abort_mu);
#else
    LeaveCriticalSection(&s->abort_mu);
#endif

    if (atomic_load_explicit(&s->trim_pending, memory_order_acquire)) {
        hw_trim_locked(s);
    }

#ifndef _WIN32
    pthread_mutex_unlock(&s->mu);
#else
    LeaveCriticalSection(&s->mu);
#endif

    if (out_stats) {
        out_stats->rc                = nst.rc;
        out_stats->hmx_hits          = nst.hmx_hits;
        out_stats->n_segments        = nst.n_segments;
        out_stats->enc_T             = nst.enc_T;
        out_stats->n_gen             = nst.n_gen;
        out_stats->retried_no_prompt = nst.retried_no_prompt;
        out_stats->no_speech_prob    = nst.no_speech_prob;
        out_stats->avg_logprob       = nst.avg_logprob;
        out_stats->total_ms          = nst.total_ms;
        out_stats->mel_conv_ms       = nst.mel_conv_ms;
        out_stats->enc_hmx_ms        = nst.enc_hmx_ms;
        out_stats->enc_attn_ms       = nst.enc_attn_ms;
        out_stats->enc_other_ms      = nst.enc_other_ms;
        out_stats->dec_ms            = nst.dec_ms;
    }
    return rc;
}

int hexwhisper_transcribe(hexwhisper_session_t *s,
                          const int16_t *pcm16, int n_samples,
                          const char *lang, const char *initial_prompt,
                          const volatile int *abort_flag,
                          char *out_text, size_t out_cap,
                          hexwhisper_stats_t *out_stats) {
    return hexwhisper_transcribe_id(s, 0, pcm16, n_samples, lang, initial_prompt,
                                    abort_flag, out_text, out_cap, out_stats);
}

void hexwhisper_abort_id(hexwhisper_session_t *s, int64_t request_id) {
    if (!s) return;
#ifndef _WIN32
    pthread_mutex_lock(&s->abort_mu);
#else
    EnterCriticalSection(&s->abort_mu);
#endif
    if (request_id > 0) {
        s->aborted_ids[s->aborted_cursor++ & 7u] = request_id;
        if (s->active_req_id == request_id && atomic_load_explicit(&s->in_flight, memory_order_relaxed)) {
            atomic_store_explicit(&s->in_flight_abort, 1, memory_order_release);
        }
    } else if (atomic_load_explicit(&s->in_flight, memory_order_relaxed)) {
        atomic_store_explicit(&s->in_flight_abort, 1, memory_order_release);
    }
#ifndef _WIN32
    pthread_mutex_unlock(&s->abort_mu);
#else
    LeaveCriticalSection(&s->abort_mu);
#endif
}

void hexwhisper_abort(hexwhisper_session_t *s) {
    hexwhisper_abort_id(s, 0);
}

void hexwhisper_trim(hexwhisper_session_t *s) {
    if (!s) return;
    atomic_store_explicit(&s->trim_pending, 1, memory_order_release);
#ifndef _WIN32
    if (pthread_mutex_trylock(&s->mu) == 0) {
        hw_trim_locked(s);
        pthread_mutex_unlock(&s->mu);
    }
#else
    if (TryEnterCriticalSection(&s->mu)) {
        hw_trim_locked(s);
        LeaveCriticalSection(&s->mu);
    }
#endif
}

void hexwhisper_close(hexwhisper_session_t *s) {
    if (!s) return;
    hexwhisper_abort(s);
#ifndef _WIN32
    pthread_mutex_lock(&s->mu);
#else
    EnterCriticalSection(&s->mu);
#endif
#ifdef HW_HAS_NPU
    hw_npu_shutdown(&s->npu);
#endif
    n5_whisper_session_free(&s->w_sess);
    n5_pool_destroy(&s->pool);
#ifndef _WIN32
    pthread_mutex_unlock(&s->mu);
    pthread_mutex_destroy(&s->mu);
    pthread_mutex_destroy(&s->abort_mu);
#else
    LeaveCriticalSection(&s->mu);
    DeleteCriticalSection(&s->mu);
    DeleteCriticalSection(&s->abort_mu);
#endif
    free(s);
}

/* CheckJNI-safe RFC-8259 JSON string escaper (encodes 4-byte UTF-8 >= U+10000 as ASCII \uD8xx\uDCxx) */
static void hw_json_escape_utf8(const char *src, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    size_t w = 0;
    const uint8_t *s = (const uint8_t *)(src ? src : "");
    for (size_t i = 0; s[i] && w + 2 < cap; ) {
        uint8_t c = s[i];
        if (c == '"' || c == '\\') {
            if (w + 2 >= cap) break;
            dst[w++] = '\\'; dst[w++] = (char)c; i++;
        } else if (c == '\n') {
            if (w + 2 >= cap) break;
            dst[w++] = '\\'; dst[w++] = 'n'; i++;
        } else if (c == '\r') {
            if (w + 2 >= cap) break;
            dst[w++] = '\\'; dst[w++] = 'r'; i++;
        } else if (c == '\t') {
            if (w + 2 >= cap) break;
            dst[w++] = '\\'; dst[w++] = 't'; i++;
        } else if (c < 0x20u) {
            if (w + 6 >= cap) break;
            w += (size_t)snprintf(dst + w, cap - w, "\\u%04x", (unsigned)c);
            i++;
        } else if (c >= 0xF0u && c <= 0xF4u && s[i+1] && s[i+2] && s[i+3]) {
            uint32_t cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)(s[i+1] & 0x3Fu) << 12) |
                          ((uint32_t)(s[i+2] & 0x3Fu) << 6) | (uint32_t)(s[i+3] & 0x3Fu);
            if (cp >= 0x10000u && cp <= 0x10FFFFu) {
                if (w + 12 >= cap) break;
                uint32_t u = cp - 0x10000u;
                unsigned hi = 0xD800u | ((u >> 10) & 0x3FFu);
                unsigned lo = 0xDC00u | (u & 0x3FFu);
                w += (size_t)snprintf(dst + w, cap - w, "\\u%04x\\u%04x", hi, lo);
                i += 4;
            } else {
                i++;
            }
        } else {
            dst[w++] = (char)c;
            i++;
        }
    }
    dst[w] = '\0';
}

int hexwhisper_format_json(const char *text, const hexwhisper_stats_t *st, char *out_json, size_t json_cap) {
    if (!out_json || json_cap < 32) return -1;
    hexwhisper_stats_t zero_st;
    if (!st) { memset(&zero_st, 0, sizeof(zero_st)); st = &zero_st; }
    char esc[8192];
    hw_json_escape_utf8(text ? text : "", esc, sizeof(esc));
    const char *err_field = (st->rc == HEXWHISPER_ERR_ABORTED) ? ",\"error\":\"aborted\"" : "";
    int n = snprintf(out_json, json_cap,
                     "{\"ok\":%s,\"text\":\"%s\",\"hmx_hits\":%d,\"ms\":%.1f,\"rc\":%d,"
                     "\"enc_T\":%d,\"n_gen\":%d,\"segments\":%d,\"no_speech_prob\":%.3f,\"avg_logprob\":%.3f,"
                     "\"retried\":%d,\"mel_ms\":%.1f,\"hmx_ms\":%.1f,\"attn_ms\":%.1f,\"other_ms\":%.1f,\"dec_ms\":%.1f%s}",
                     st->rc == 0 ? "true" : "false", esc, st->hmx_hits, st->total_ms, st->rc,
                     st->enc_T, st->n_gen, st->n_segments, st->no_speech_prob, st->avg_logprob,
                     st->retried_no_prompt, st->mel_conv_ms, st->enc_hmx_ms, st->enc_attn_ms, st->enc_other_ms, st->dec_ms,
                     err_field);
    return (n > 0 && (size_t)n < json_cap) ? n : -1;
}

#ifdef HEXWHISPER_CLI_MAIN
int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <whisper_q4.bin> <skel_dir> [--stage-ion] [--cpu] [--int8-lm] [--prompt STR] [--lang tr|en|auto] <wav1> [wav2...]\n", argv[0]);
        return 1;
    }
    hexwhisper_config_t cfg;
    hexwhisper_default_config(&cfg);
    cfg.model_path = argv[1];
    cfg.skel_dir   = argv[2];
    const char *lang = "tr";
    const char *prompt = "";
    int first_wav = 3;
    while (first_wav < argc && strncmp(argv[first_wav], "--", 2) == 0) {
        if (strcmp(argv[first_wav], "--stage-ion") == 0) { cfg.stage_ion = 1; first_wav++; }
        else if (strcmp(argv[first_wav], "--cpu") == 0) { cfg.use_npu = 0; first_wav++; }
        else if (strcmp(argv[first_wav], "--int8-lm") == 0) { cfg.int8_lmhead = 1; first_wav++; }
        else if (strcmp(argv[first_wav], "--prompt") == 0 && first_wav + 1 < argc) { prompt = argv[first_wav + 1]; first_wav += 2; }
        else if (strcmp(argv[first_wav], "--lang") == 0 && first_wav + 1 < argc) { lang = argv[first_wav + 1]; first_wav += 2; }
        else break;
    }
    double t_open0 = n5_now_s();
    int err = 0;
    hexwhisper_session_t *sess = hexwhisper_open(&cfg, &err);
    if (!sess) {
        fprintf(stderr, "hexwhisper_open failed: err=%d\n", err);
        return 2;
    }
    fprintf(stderr, "[HEXWHISPER-OPEN] ready in %.1f ms (npu=%d stage_ion=%d int8_lm=%d threads=%d)\n",
            (n5_now_s() - t_open0) * 1000.0, cfg.use_npu, cfg.stage_ion, cfg.int8_lmhead, cfg.n_threads);

    for (int wi = first_wav; wi < argc; wi++) {
        FILE *wf = fopen(argv[wi], "rb");
        if (!wf) { fprintf(stderr, "Cannot open %s\n", argv[wi]); continue; }
        fseek(wf, 0, SEEK_END);
        long fsz = ftell(wf);
        fseek(wf, 0, SEEK_SET);
        uint8_t *raw = (uint8_t *)malloc((size_t)fsz);
        if (!raw || (long)fread(raw, 1, (size_t)fsz, wf) != fsz) { free(raw); fclose(wf); continue; }
        fclose(wf);
        const int16_t *pcm = (const int16_t *)raw;
        int n_samp = (int)(fsz / 2);
        if (fsz >= 44 && memcmp(raw, "RIFF", 4) == 0 && memcmp(raw + 8, "WAVE", 4) == 0) {
            size_t off = 12;
            while (off + 8 <= (size_t)fsz) {
                uint32_t csz = 0;
                memcpy(&csz, raw + off + 4, 4);
                if (memcmp(raw + off, "data", 4) == 0) {
                    pcm = (const int16_t *)(raw + off + 8);
                    size_t avail = (size_t)fsz - (off + 8);
                    if (csz < avail) avail = csz;
                    n_samp = (int)(avail / 2);
                    break;
                }
                off += 8 + ((csz + 1u) & ~1u);
            }
        }
        char txt[8192];
        char js[12288];
        hexwhisper_stats_t st;
        hexwhisper_transcribe(sess, pcm, n_samp, lang, prompt, NULL, txt, sizeof(txt), &st);
        hexwhisper_format_json(txt, &st, js, sizeof(js));
        printf("%s\n", js);
        free(raw);
    }
    hexwhisper_trim(sess);
    hexwhisper_close(sess);
    return 0;
}
#endif
