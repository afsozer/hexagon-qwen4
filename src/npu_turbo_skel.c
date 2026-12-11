#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;

#define REMOTE_SCALARS_METHOD(sc)     (((sc) >> 24) & 0x1f)
#define REMOTE_SCALARS_INBUFS(sc)     (((sc) >> 16) & 0xff)
#define REMOTE_SCALARS_OUTBUFS(sc)    (((sc) >> 8)  & 0xff)
#define REMOTE_SCALARS_INHANDLES(sc)  (((sc) >> 4)  & 0x0f)
#define REMOTE_SCALARS_OUTHANDLES(sc) ((sc) & 0x0f)

typedef struct {
    char name[16]; uint8_t tcb_partition, affinity; uint16_t priority;
    uint8_t asid_flags, bus_priority; uint16_t timetest_id;
    uint32_t stack_size; void *stack_addr; uint16_t detachstate, pad;
} qurt_thread_attr_t;

static inline void my_attr_init(qurt_thread_attr_t *a) {
    a->name[0]=0; a->tcb_partition=0; a->affinity=0; a->priority=0xfe;
    a->asid_flags=0; a->bus_priority=0xff; a->timetest_id=0xfffe;
    a->stack_size=0; a->stack_addr=0; a->detachstate=0; a->pad=0;
}

extern int HAP_power_set(void *ctx, void *req) __attribute__((weak));
extern void *HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, int32_t off) __attribute__((weak));
extern int HAP_munmap2(void *addr, size_t len) __attribute__((weak));
extern int qurt_thread_create(unsigned int *tid, qurt_thread_attr_t *attr, void (*entry)(void *), void *arg) __attribute__((weak));
extern int qurt_thread_join(unsigned int tid, int *status) __attribute__((weak));
extern void qurt_thread_exit(int status) __attribute__((weak));
extern unsigned int qurt_thread_get_id(void) __attribute__((weak));
extern int qurt_thread_get_priority(unsigned int tid) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

typedef int32_t hvx_v32i __attribute__((__vector_size__(128), __aligned__(128)));

static int g_pwr_ctx = 1;
#define MAX_MAPS 16
static void *g_maps[MAX_MAPS];
static size_t g_map_szs[MAX_MAPS];
static int g_nmaps = 0;

static inline uint64_t hex_get_cycles(void) {
    uint64_t c = 0;
    __asm__ volatile("%0 = c15:14" : "=r"(c));
    return c;
}

static inline void hex_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    uint64_t ctrl = ((uint64_t)stride << 32) | ((uint64_t)(width & 0xffffu) << 16) | (uint64_t)(height & 0xffffu);
    __asm__ volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctrl) : "memory");
}

#define N_THREADS 6
static uint8_t g_stacks[N_THREADS][16384] __attribute__((aligned(64)));
static unsigned int g_tids[N_THREADS];
static atomic_uint g_seqn, g_pending, g_stop;
static int g_pool_up = 0;

static const uint8_t *g_w;
static const int8_t  *g_xev;
static const int8_t  *g_xod;
static int32_t       *g_y;
static int g_M, g_K;

static void run_slice(int tid) {
    const int M = g_M, K = g_K;
    const int K_half = K >> 1;
    const int nblocks = K >> 8;
    const int r0 = (M * tid) / N_THREADS;
    const int r1 = (M * (tid + 1)) / N_THREADS;
    const hvx_v32i mask0f = __builtin_HEXAGON_V6_lvsplatw_128B(0x0f0f0f0f);
    const hvx_v32i *xev = (const hvx_v32i *)g_xev;
    const hvx_v32i *xod = (const hvx_v32i *)g_xod;

    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t *w0 = g_w + (size_t)r * (size_t)K_half;
        const uint8_t *w1 = w0 + K_half;
        if (r + 8 < r1) hex_l2fetch(w0 + 8 * K_half, (uint32_t)K_half, (uint32_t)K_half, 2);
        const hvx_v32i *p0 = (const hvx_v32i *)w0;
        const hvx_v32i *p1 = (const hvx_v32i *)w1;
        hvx_v32i a0 = __builtin_HEXAGON_V6_vd0_128B();
        hvx_v32i a1 = __builtin_HEXAGON_V6_vd0_128B();
        for (int b = 0; b < nblocks; b++) {
            hvx_v32i xe = xev[b], xo = xod[b];
            hvx_v32i raw0 = p0[b];
            hvx_v32i raw1 = p1[b];
            a0 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(a0, __builtin_HEXAGON_V6_vand_128B(raw0, mask0f), xe);
            a0 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(a0, __builtin_HEXAGON_V6_vand_128B(__builtin_HEXAGON_V6_vlsrw_128B(raw0, 4), mask0f), xo);
            a1 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(a1, __builtin_HEXAGON_V6_vand_128B(raw1, mask0f), xe);
            a1 = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(a1, __builtin_HEXAGON_V6_vand_128B(__builtin_HEXAGON_V6_vlsrw_128B(raw1, 4), mask0f), xo);
        }
        a0 = __builtin_HEXAGON_V6_vaddw_128B(a0, __builtin_HEXAGON_V6_vror_128B(a0, 64));
        a0 = __builtin_HEXAGON_V6_vaddw_128B(a0, __builtin_HEXAGON_V6_vror_128B(a0, 32));
        a0 = __builtin_HEXAGON_V6_vaddw_128B(a0, __builtin_HEXAGON_V6_vror_128B(a0, 16));
        a0 = __builtin_HEXAGON_V6_vaddw_128B(a0, __builtin_HEXAGON_V6_vror_128B(a0, 8));
        a0 = __builtin_HEXAGON_V6_vaddw_128B(a0, __builtin_HEXAGON_V6_vror_128B(a0, 4));
        a1 = __builtin_HEXAGON_V6_vaddw_128B(a1, __builtin_HEXAGON_V6_vror_128B(a1, 64));
        a1 = __builtin_HEXAGON_V6_vaddw_128B(a1, __builtin_HEXAGON_V6_vror_128B(a1, 32));
        a1 = __builtin_HEXAGON_V6_vaddw_128B(a1, __builtin_HEXAGON_V6_vror_128B(a1, 16));
        a1 = __builtin_HEXAGON_V6_vaddw_128B(a1, __builtin_HEXAGON_V6_vror_128B(a1, 8));
        a1 = __builtin_HEXAGON_V6_vaddw_128B(a1, __builtin_HEXAGON_V6_vror_128B(a1, 4));
        g_y[r]     = __builtin_HEXAGON_V6_extractw_128B(a0, 0);
        g_y[r + 1] = __builtin_HEXAGON_V6_extractw_128B(a1, 0);
    }
}

static void worker_fn(void *arg) {
    int tid = (int)(uintptr_t)arg;
    if (qurt_hvx_lock) qurt_hvx_lock(2);
    unsigned int last = 0;
    for (;;) {
        unsigned int s = atomic_load_explicit(&g_seqn, memory_order_acquire);
        if (s == last) {
            if (atomic_load_explicit(&g_stop, memory_order_acquire)) break;
            __asm__ volatile("pause(#16)" ::: "memory");
            continue;
        }
        last = s;
        if (atomic_load_explicit(&g_stop, memory_order_acquire)) break;
        run_slice(tid);
        atomic_fetch_sub_explicit(&g_pending, 1, memory_order_release);
    }
    if (qurt_hvx_unlock) qurt_hvx_unlock();
    if (qurt_thread_exit) qurt_thread_exit(0);
}

static void ensure_pool(void) {
    if (g_pool_up) return;
    atomic_init(&g_seqn, 0); atomic_init(&g_pending, 0); atomic_init(&g_stop, 0);
    int prio = (qurt_thread_get_id && qurt_thread_get_priority) ? qurt_thread_get_priority(qurt_thread_get_id()) : 100;
    for (int t = 1; t < N_THREADS; t++) {
        qurt_thread_attr_t attr; my_attr_init(&attr);
        attr.name[0]='t'; attr.name[1]=(char)('0'+t); attr.name[2]=0;
        attr.stack_addr = g_stacks[t]; attr.stack_size = sizeof(g_stacks[t]); attr.priority = (uint16_t)prio;
        qurt_thread_create(&g_tids[t], &attr, worker_fn, (void *)(uintptr_t)t);
    }
    g_pool_up = 1;
}

typedef struct {
    int32_t  rc;
    uint32_t mapped_va;
    uint64_t alu_ticks;
    uint64_t alu_cycles;
    uint64_t ddr_ticks;
    uint64_t ddr_cycles;
    int32_t  sink;
    int32_t  pad;
} diag_out_t;

/* Method 2: pass raw 128-byte HAP_power_set request directly from host! */
static int do_raw_power(uint32_t sc, remote_arg *pra) {
    (void)sc;
    uint8_t req[128] __attribute__((aligned(8)));
    const uint8_t *in = (const uint8_t *)pra[0].buf.pv;
    for (int i = 0; i < 128; i++) req[i] = in[i];
    diag_out_t *out = (diag_out_t *)pra[1].buf.pv;
    out->rc = HAP_power_set ? HAP_power_set(&g_pwr_ctx, req) : -999;
    return 0;
}

/* Method 3: map (op=0) or unmap_all (op=1) */
static int do_map(uint32_t sc, remote_arg *pra) {
    (void)sc;
    const uint32_t *in = (const uint32_t *)pra[0].buf.pv;
    diag_out_t *out = (diag_out_t *)pra[1].buf.pv;
    if (in[0] == 1) {
        for (int i = 0; i < g_nmaps; i++) {
            if (g_maps[i] && HAP_munmap2) HAP_munmap2(g_maps[i], g_map_szs[i]);
            g_maps[i] = 0;
        }
        g_nmaps = 0;
        out->rc = 0; out->mapped_va = 0;
        return 0;
    }
    int fd = (int)in[1];
    size_t sz = (size_t)in[2];
    void *va = HAP_mmap2 ? HAP_mmap2(0, sz, 3, 0, fd, 0) : (void *)-1;
    if (va != (void *)-1 && va != 0) {
        if (g_nmaps < MAX_MAPS) { g_maps[g_nmaps] = va; g_map_szs[g_nmaps] = sz; g_nmaps++; }
        out->rc = 0; out->mapped_va = (uint32_t)(uintptr_t)va;
        return 0;
    }
    out->rc = -1; out->mapped_va = 0;
    return 0;
}

/* Method 4: Measure BOTH pure scalar ALU clock (4M loop) AND 6-thread HVX cold DDR BW */
static int do_bench(uint32_t sc, remote_arg *pra) {
    (void)sc;
    diag_out_t *out = (diag_out_t *)pra[1].buf.pv;

    /* A. Pure dependent scalar ALU loop: 4,000,000 serial adds (1 cycle each on 1 HW thread) */
    uint64_t at0 = qurt_sysclock_get_hw_ticks();
    uint64_t ac0 = hex_get_cycles();
    uint32_t x = 1;
    __asm__ volatile(
        "loop0(1f, %1)\n"
        "1:\n"
        "{ %0 = add(%0, #1) }:endloop0\n"
        : "+r"(x) : "r"(4000000) : "lc0", "sa0"
    );
    uint64_t ac1 = hex_get_cycles();
    uint64_t at1 = qurt_sysclock_get_hw_ticks();
    out->alu_ticks = at1 - at0;
    out->alu_cycles = ac1 - ac0;
    out->sink = (int32_t)x;

    /* B. 6-thread HVX cold DDR bench on g_maps[0] */
    if (g_nmaps > 0 && g_maps[0]) {
        ensure_pool();
        static int8_t xev[1024] __attribute__((aligned(128)));
        static int8_t xod[1024] __attribute__((aligned(128)));
        static int32_t ybuf[16384] __attribute__((aligned(128)));
        for (int i = 0; i < 1024; i++) { xev[i] = (int8_t)((i % 7) - 3); xod[i] = (int8_t)((i % 5) - 2); }
        g_xev = xev; g_xod = xod; g_y = ybuf;
        g_M = 12288; g_K = 2048;
        int iters = 20;
        size_t stride_bytes = (size_t)g_M * (size_t)(g_K / 2);

        uint64_t dt0 = qurt_sysclock_get_hw_ticks();
        uint64_t dc0 = hex_get_cycles();
        for (int it = 0; it < iters; it++) {
            size_t off = ((size_t)it * stride_bytes) % (g_map_szs[0] - stride_bytes);
            off &= ~(size_t)127;
            g_w = (const uint8_t *)g_maps[0] + off;
            atomic_store_explicit(&g_pending, N_THREADS - 1, memory_order_release);
            atomic_fetch_add_explicit(&g_seqn, 1, memory_order_release);
            if (qurt_hvx_lock) qurt_hvx_lock(2);
            run_slice(0);
            if (qurt_hvx_unlock) qurt_hvx_unlock();
            while (atomic_load_explicit(&g_pending, memory_order_acquire) != 0) __asm__ volatile("pause(#8)" ::: "memory");
        }
        uint64_t dc1 = hex_get_cycles();
        uint64_t dt1 = qurt_sysclock_get_hw_ticks();
        out->ddr_ticks = dt1 - dt0;
        out->ddr_cycles = dc1 - dc0;
        out->sink ^= ybuf[0];
    }
    return 0;
}

static void shutdown_all(void) {
    if (g_pool_up) {
        atomic_store_explicit(&g_stop, 1, memory_order_release);
        atomic_fetch_add_explicit(&g_seqn, 1, memory_order_release);
        for (int t = 1; t < N_THREADS; t++) { int st = 0; qurt_thread_join(g_tids[t], &st); }
        g_pool_up = 0;
    }
    for (int i = 0; i < g_nmaps; i++) {
        if (g_maps[i] && HAP_munmap2) HAP_munmap2(g_maps[i], g_map_szs[i]);
        g_maps[i] = 0;
    }
    g_nmaps = 0;
}

__attribute__((visibility("default")))
int npu_turbo_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {
    (void)_h;
    switch (REMOTE_SCALARS_METHOD(_sc)) {
        case 0: {
            uint32_t idx = REMOTE_SCALARS_INBUFS(_sc) + REMOTE_SCALARS_OUTBUFS(_sc) + REMOTE_SCALARS_INHANDLES(_sc);
            if (REMOTE_SCALARS_OUTHANDLES(_sc) >= 1) _pra[idx].h64 = 0xCAFE7901ULL;
            return 0;
        }
        case 1: shutdown_all(); return 0;
        case 2: return do_raw_power(_sc, _pra);
        case 3: return do_map(_sc, _pra);
        case 4: return do_bench(_sc, _pra);
        default: return -1;
    }
}
