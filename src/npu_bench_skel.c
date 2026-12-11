#include <stdint.h>
#include <stddef.h>

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union {
    remote_buf buf;
    remote_handle h;
    remote_handle64 h64;
    remote_dma_handle dma;
} remote_arg;

#define REMOTE_SCALARS_METHOD(sc)     (((sc) >> 24) & 0x1f)
#define REMOTE_SCALARS_INBUFS(sc)     (((sc) >> 16) & 0xff)
#define REMOTE_SCALARS_OUTBUFS(sc)    (((sc) >> 8)  & 0xff)
#define REMOTE_SCALARS_INHANDLES(sc)  (((sc) >> 4)  & 0x0f)
#define REMOTE_SCALARS_OUTHANDLES(sc) ((sc) & 0x0f)

/* Exact qurt_thread_attr_t verified from Qualcomm v75 libmultithreading_skel.so */
typedef struct {
    char     name[16];      /* +0x00 */
    uint8_t  tcb_partition; /* +0x10 */
    uint8_t  affinity;      /* +0x11 */
    uint16_t priority;      /* +0x12 */
    uint8_t  asid_flags;    /* +0x14 */
    uint8_t  bus_priority;  /* +0x15 */
    uint16_t timetest_id;   /* +0x16 */
    uint32_t stack_size;    /* +0x18 */
    void    *stack_addr;    /* +0x1c */
    uint16_t detachstate;   /* +0x20 */
    uint16_t pad;           /* +0x22 */
} qurt_thread_attr_t;

static inline void my_qurt_thread_attr_init(qurt_thread_attr_t *a) {
    a->name[0] = 0;
    a->tcb_partition = 0;
    a->affinity = 0;
    a->priority = 0xfe;
    a->asid_flags = 0;
    a->bus_priority = 0xff;
    a->timetest_id = 0xfffe;
    a->stack_size = 0;
    a->stack_addr = 0;
    a->detachstate = 0;
    a->pad = 0;
}

/* CDSP runtime symbols (verified from official v75 skels) */
extern int HAP_power_set(void *ctx, void *req) __attribute__((weak));
extern int HAP_power_get(void *ctx, void *req) __attribute__((weak));
extern int compute_resource_query_VTCM(unsigned int id, unsigned int *total_sz, void *total_layout, unsigned int *avail_sz, void *avail_layout) __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(void *attr, unsigned int size, unsigned int min_size, unsigned int single_page_size) __attribute__((weak));
extern int compute_resource_attr_set_serialize(void *attr, unsigned char serialize) __attribute__((weak));
extern unsigned int compute_resource_acquire(void *attr, unsigned int timeout_us) __attribute__((weak));
extern int compute_resource_attr_get_vtcm_ptr_v2(void *attr, void **vtcm_ptr, unsigned int *vtcm_size) __attribute__((weak));
extern int compute_resource_release(unsigned int ctx_id) __attribute__((weak));

extern int qurt_thread_create(unsigned int *tid, qurt_thread_attr_t *attr, void (*entry)(void *), void *arg) __attribute__((weak));
extern int qurt_thread_join(unsigned int tid, int *status) __attribute__((weak));
extern void qurt_thread_exit(int status) __attribute__((weak));
extern unsigned int qurt_thread_get_id(void) __attribute__((weak));
extern int qurt_thread_get_priority(unsigned int tid) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));

typedef int32_t hvx_v32i __attribute__((__vector_size__(128), __aligned__(128)));

/* HAP_power_request_t for DCVS_v3 (type = 8 = HAP_power_set_DCVS_v3, or MIPS/BUS/DCVS_v2) */
typedef struct {
    uint32_t type; /* 6 = DCVS_v2, 8 = DCVS_v3, 4 = HVX */
    uint32_t payload[32];
} hap_power_req_raw_t;

typedef struct {
    uint32_t sym_mask;
    uint32_t vtcm_total;
    uint32_t vtcm_avail;
    uint32_t vtcm_ptr;
    uint32_t vtcm_ctx;
    int32_t  power_hvx_rc;
    int32_t  power_dcvs_rc;
    int32_t  thread_prio;
} probe_out_t;

typedef struct {
    const uint8_t *w_q4;
    const int8_t  *x_q8;
    int32_t       *y_out;
    int M_start;
    int M_end;
    int K;
} gemv_job_t;

static void gemv_run_slice(const gemv_job_t *j) {
    const int K = j->K;
    const int K_half = K / 2;
    const hvx_v32i mask0f = __builtin_HEXAGON_V6_lvsplatw_128B(0x0f0f0f0f);

    if (qurt_hvx_lock) qurt_hvx_lock(2);

    for (int m = j->M_start; m < j->M_end; m++) {
        const hvx_v32i *wp = (const hvx_v32i *)(j->w_q4 + (size_t)m * (size_t)K_half);
        const hvx_v32i *xp = (const hvx_v32i *)(j->x_q8);
        hvx_v32i acc = __builtin_HEXAGON_V6_vd0_128B();

        int nblocks = K / 256;
        for (int b = 0; b < nblocks; b++) {
            hvx_v32i w_raw = wp[b];
            hvx_v32i w_lo = __builtin_HEXAGON_V6_vand_128B(w_raw, mask0f);
            hvx_v32i w_hi = __builtin_HEXAGON_V6_vand_128B(__builtin_HEXAGON_V6_vlsrw_128B(w_raw, 4), mask0f);
            acc = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc, w_lo, xp[2 * b]);
            acc = __builtin_HEXAGON_V6_vrmpybusv_acc_128B(acc, w_hi, xp[2 * b + 1]);
        }

        int32_t tmp[32] __attribute__((aligned(128)));
        *(hvx_v32i *)tmp = acc;
        int32_t sum = 0;
        for (int i = 0; i < 32; i++) sum += tmp[i];
        j->y_out[m] = sum;
    }

    if (qurt_hvx_unlock) qurt_hvx_unlock();
}

static void gemv_worker_entry(void *arg) {
    gemv_run_slice((const gemv_job_t *)arg);
    if (qurt_thread_exit) qurt_thread_exit(0);
}

static int g_power_ctx = 1;

static int boost_power(int32_t *out_hvx_rc, int32_t *out_dcvs_rc) {
    if (!HAP_power_set) return -1;
    /* 1. Enable HVX power: HAP_power_set_HVX = 4, power_up = 1 */
    hap_power_req_raw_t req;
    for (int i = 0; i < 32; i++) req.payload[i] = 0;
    req.type = 4; /* HAP_power_set_HVX */
    req.payload[0] = 1; /* power_up = TRUE */
    int rc1 = HAP_power_set(&g_power_ctx, &req);
    if (out_hvx_rc) *out_hvx_rc = rc1;

    /* 2. DCVS_v3 (type = 8): disable DCVS, set core/bus corners to MAX, disable sleep */
    for (int i = 0; i < 32; i++) req.payload[i] = 0;
    req.type = 8; /* HAP_power_set_DCVS_v3 */
    uint8_t *p = (uint8_t *)req.payload;
    p[0] = 1; /* set_dcvs_enable = 1 */
    p[1] = 0; /* dcvs_enable = 0 (fixed turbo) */
    *(uint32_t *)(p + 4) = 2; /* HAP_DCVS_V2_PERFORMANCE_MODE */
    p[8] = 1; /* set_bus_params = 1 */
    *(uint32_t *)(p + 12) = 0x100; /* HAP_DCVS_VCORNER_MAX */
    *(uint32_t *)(p + 16) = 0x100;
    *(uint32_t *)(p + 20) = 0x100;
    p[24] = 1; /* set_core_params = 1 */
    *(uint32_t *)(p + 28) = 0x100; /* HAP_DCVS_VCORNER_MAX */
    *(uint32_t *)(p + 32) = 0x100;
    *(uint32_t *)(p + 36) = 0x100;
    p[40] = 1; /* set_sleep_disable */
    p[41] = 1; /* sleep_disable = 1 */
    int rc2 = HAP_power_set(&g_power_ctx, &req);
    if (out_dcvs_rc) *out_dcvs_rc = rc2;
    return rc2;
}

static int do_probe(uint32_t sc, remote_arg *pra) {
    if (REMOTE_SCALARS_OUTBUFS(sc) < 1 || pra[0].buf.nLen < sizeof(probe_out_t))
        return -1;
    probe_out_t *o = (probe_out_t *)pra[0].buf.pv;
    uint32_t m = 0;
    if (HAP_power_set)                             m |= (1u << 0);
    if (compute_resource_query_VTCM)               m |= (1u << 1);
    if (compute_resource_attr_init)                m |= (1u << 2);
    if (compute_resource_attr_set_vtcm_param_v2)   m |= (1u << 3);
    if (compute_resource_acquire)                  m |= (1u << 4);
    if (compute_resource_attr_get_vtcm_ptr_v2)     m |= (1u << 5);
    if (compute_resource_release)                  m |= (1u << 6);
    if (qurt_thread_create)                        m |= (1u << 7);
    if (qurt_thread_join)                          m |= (1u << 8);
    if (qurt_thread_exit)                          m |= (1u << 9);
    if (qurt_thread_get_id)                        m |= (1u << 10);
    if (qurt_thread_get_priority)                  m |= (1u << 11);
    o->sym_mask = m;

    o->thread_prio = (qurt_thread_get_id && qurt_thread_get_priority)
        ? qurt_thread_get_priority(qurt_thread_get_id()) : -1;

    boost_power(&o->power_hvx_rc, &o->power_dcvs_rc);

    o->vtcm_total = 0; o->vtcm_avail = 0; o->vtcm_ptr = 0; o->vtcm_ctx = 0;
    if (compute_resource_query_VTCM) {
        uint8_t lay1[64] = {0}, lay2[64] = {0};
        compute_resource_query_VTCM(0, &o->vtcm_total, lay1, &o->vtcm_avail, lay2);
    }
    if (compute_resource_attr_init && compute_resource_attr_set_vtcm_param_v2 &&
        compute_resource_acquire && compute_resource_attr_get_vtcm_ptr_v2 && compute_resource_release) {
        uint8_t attr[256] __attribute__((aligned(8)));
        for (int i = 0; i < 256; i++) attr[i] = 0;
        compute_resource_attr_init(attr);
        if (compute_resource_attr_set_serialize) compute_resource_attr_set_serialize(attr, 0);
        unsigned int req_sz = o->vtcm_avail ? o->vtcm_avail : (8 * 1024 * 1024);
        compute_resource_attr_set_vtcm_param_v2(attr, req_sz, 1024 * 1024, req_sz);
        unsigned int ctx = compute_resource_acquire(attr, 1000000);
        o->vtcm_ctx = ctx;
        if (ctx != 0) {
            void *vp = 0;
            unsigned int got_sz = 0;
            compute_resource_attr_get_vtcm_ptr_v2(attr, &vp, &got_sz);
            o->vtcm_ptr = (uint32_t)(uintptr_t)vp;
            o->vtcm_avail = got_sz;
            compute_resource_release(ctx);
        }
    }
    return 0;
}

static uint8_t thread_stacks[6][16384] __attribute__((aligned(64)));

static int do_gemv_bench(uint32_t sc, remote_arg *pra) {
    if (REMOTE_SCALARS_INBUFS(sc) != 3 || REMOTE_SCALARS_OUTBUFS(sc) != 2)
        return -1;
    const uint32_t *params = (const uint32_t *)pra[0].buf.pv;
    int M = (int)params[0];
    int K = (int)params[1];
    int nthreads = (int)params[2];
    int iters = (int)params[3];
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 6) nthreads = 6;

    const uint8_t *w_q4 = (const uint8_t *)pra[1].buf.pv;
    const int8_t  *x_q8 = (const int8_t  *)pra[2].buf.pv;
    int32_t *y_out = (int32_t *)pra[3].buf.pv;
    uint64_t *ticks_out = (uint64_t *)pra[4].buf.pv;

    int prio = (qurt_thread_get_id && qurt_thread_get_priority)
        ? qurt_thread_get_priority(qurt_thread_get_id()) : 100;
    if (prio < 1) prio = 1;
    if (prio > 254) prio = 254;

    uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;

    for (int it = 0; it < iters; it++) {
        if (nthreads == 1 || !qurt_thread_create || !qurt_thread_join) {
            gemv_job_t j = { w_q4, x_q8, y_out, 0, M, K };
            gemv_run_slice(&j);
        } else {
            unsigned int tids[6];
            gemv_job_t jobs[6];
            int chunk = (M + nthreads - 1) / nthreads;
            int active = 0;
            for (int t = 0; t < nthreads; t++) {
                int s = t * chunk;
                int e = s + chunk;
                if (e > M) e = M;
                if (s >= e) break;
                jobs[t] = (gemv_job_t){ w_q4, x_q8, y_out, s, e, K };
                if (t == 0) continue;
                qurt_thread_attr_t attr;
                my_qurt_thread_attr_init(&attr);
                attr.name[0] = 'w'; attr.name[1] = (char)('0' + t); attr.name[2] = 0;
                attr.stack_addr = thread_stacks[t];
                attr.stack_size = sizeof(thread_stacks[t]);
                attr.priority = (uint16_t)prio;
                qurt_thread_create(&tids[t], &attr, gemv_worker_entry, &jobs[t]);
                active = t;
            }
            gemv_run_slice(&jobs[0]);
            for (int t = 1; t <= active; t++) {
                int st = 0;
                qurt_thread_join(tids[t], &st);
            }
        }
    }

    uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
    ticks_out[0] = t1 - t0;
    ticks_out[1] = (uint64_t)nthreads;
    return 0;
}

__attribute__((visibility("default")))
int npu_bench_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {
    (void)_h;
    switch (REMOTE_SCALARS_METHOD(_sc)) {
        case 0: {
            uint32_t idx = REMOTE_SCALARS_INBUFS(_sc) + REMOTE_SCALARS_OUTBUFS(_sc) + REMOTE_SCALARS_INHANDLES(_sc);
            if (REMOTE_SCALARS_OUTHANDLES(_sc) >= 1) _pra[idx].h64 = 0xCAFE0002ULL;
            return 0;
        }
        case 1: return 0;
        case 2: return do_probe(_sc, _pra);
        case 3: return do_gemv_bench(_sc, _pra);
        default: return -1;
    }
}
