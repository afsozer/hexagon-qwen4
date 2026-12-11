#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2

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

struct remote_rpc_control_unsigned_module { int domain; int enable; };

#define REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut) \
    ((((uint32_t)(nAttr) & 0x7) << 29) | (((uint32_t)(nMethod) & 0x1f) << 24) | \
     (((uint32_t)(nIn) & 0xff) << 16) | (((uint32_t)(nOut) & 0xff) << 8) | \
     (((uint32_t)(noIn) & 0x0f) << 4) | ((uint32_t)(noOut) & 0x0f))
#define REMOTE_SCALARS_MAKE(nMethod, nIn, nOut) REMOTE_SCALARS_MAKEX(0, nMethod, nIn, nOut, 0, 0)

typedef int (*fn_remote_session_control)(uint32_t, void *, uint32_t);
typedef int (*fn_remote_handle64_open)(const char *, remote_handle64 *);
typedef int (*fn_remote_handle64_invoke)(remote_handle64, uint32_t, remote_arg *);
typedef int (*fn_remote_handle64_close)(remote_handle64);
typedef void (*fn_rpcmem_init)(void);
typedef void (*fn_rpcmem_deinit)(void);
typedef void *(*fn_rpcmem_alloc)(int, uint32_t, int);
typedef void (*fn_rpcmem_free)(void *);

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

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(void) {
    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }

    fn_remote_session_control sess_ctrl = dlsym(lib, "remote_session_control");
    fn_remote_handle64_open h_open = dlsym(lib, "remote_handle64_open");
    fn_remote_handle64_invoke h_invoke = dlsym(lib, "remote_handle64_invoke");
    fn_remote_handle64_close h_close = dlsym(lib, "remote_handle64_close");
    fn_rpcmem_init rpcmem_init = dlsym(lib, "rpcmem_init");
    fn_rpcmem_deinit rpcmem_deinit = dlsym(lib, "rpcmem_deinit");
    fn_rpcmem_alloc rpcmem_alloc = dlsym(lib, "rpcmem_alloc");
    fn_rpcmem_free rpcmem_free = dlsym(lib, "rpcmem_free");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    int rc = sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod));
    if (rc != 0) { printf("unsigned PD err 0x%x\n", rc); return 2; }

    remote_handle64 h = 0;
    rc = h_open("file:///libnpu_bench_skel.so?npu_bench_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    if (rc != 0) { printf("open err 0x%x\n", rc); return 3; }

    rpcmem_init();

    /* 1. Probe CDSP symbols, VTCM, HVX, HMX */
    probe_out_t *po = rpcmem_alloc(25, 1, 4096);
    memset(po, 0, sizeof(*po));
    remote_arg pa[1];
    pa[0].buf.pv = po;
    pa[0].buf.nLen = sizeof(*po);
    rc = h_invoke(h, REMOTE_SCALARS_MAKE(2, 0, 1), pa);
    printf("=== CDSP RUNTIME PROBE (rc=0x%x) ===\n", rc);
    const char *names[] = {
        "HAP_power_set", "compute_resource_query_VTCM", "compute_resource_attr_init",
        "compute_resource_set_vtcm_v2", "compute_resource_acquire", "compute_resource_get_vtcm_ptr_v2",
        "compute_resource_release", "qurt_thread_create", "qurt_thread_join",
        "qurt_thread_exit", "qurt_thread_get_id", "qurt_thread_get_priority"
    };
    for (int i = 0; i < 12; i++) {
        printf("  %-32s: %s\n", names[i], (po->sym_mask & (1u << i)) ? "AVAILABLE" : "missing");
    }
    printf("  VTCM: total=%.1f MB  avail=%.1f MB  acquired_ptr=0x%08x  ctx=0x%x\n",
           po->vtcm_total / (1024.0 * 1024.0), po->vtcm_avail / (1024.0 * 1024.0),
           po->vtcm_ptr, po->vtcm_ctx);
    printf("  POWER: hvx_rc=0x%x  dcvs_rc=0x%x  thread_prio=%d\n\n",
           (unsigned)po->power_hvx_rc, (unsigned)po->power_dcvs_rc, po->thread_prio);
    rpcmem_free(po);

    /* 2. Benchmark Qwen4 Expert Q4 GEMV: M=1536 (gate+up+down equivalent = 3x512=1536 rows), K=2048 -> 1.5 MB weight! */
    const int M = 1536;
    const int K = 2048;
    const size_t W_BYTES = (size_t)M * (size_t)(K / 2); /* 1.5 MB = 1 Qwen4 expert! */
    uint8_t *w_q4 = rpcmem_alloc(25, 1, (int)W_BYTES);
    int8_t  *x_q8 = rpcmem_alloc(25, 1, K);
    int32_t *y_out = rpcmem_alloc(25, 1, M * (int)sizeof(int32_t));
    uint32_t *params = rpcmem_alloc(25, 1, 64);
    uint64_t *ticks = rpcmem_alloc(25, 1, 64);

    for (size_t i = 0; i < W_BYTES; i++) w_q4[i] = (uint8_t)((i * 17 + 3) & 0xff);
    for (int i = 0; i < K; i++) x_q8[i] = (int8_t)((i % 7) - 3);

    /* CPU reference for row 0 */
    int32_t ref0 = 0;
    for (int b = 0; b < K / 256; b++) {
        for (int j = 0; j < 128; j++) {
            uint8_t byte = w_q4[b * 128 + j];
            ref0 += (int32_t)(byte & 0xf) * (int32_t)x_q8[b * 256 + j];
            ref0 += (int32_t)(byte >> 4)  * (int32_t)x_q8[b * 256 + 128 + j];
        }
    }

    printf("=== HEXAGON v79 HVX-128B Q4 GEMV (1.5 MB = 1 Qwen4 Expert: %dx%d) ===\n", M, K);
    int thread_counts[] = { 1, 2, 4, 6 };
    const int ITERS = 40; /* 40 experts = 5 layers worth! */
    for (int ti = 0; ti < 4; ti++) {
        int nt = thread_counts[ti];
        params[0] = M; params[1] = K; params[2] = nt; params[3] = ITERS;
        remote_arg ga[5];
        ga[0].buf.pv = params; ga[0].buf.nLen = 16;
        ga[1].buf.pv = w_q4;   ga[1].buf.nLen = W_BYTES;
        ga[2].buf.pv = x_q8;   ga[2].buf.nLen = K;
        ga[3].buf.pv = y_out;  ga[3].buf.nLen = M * sizeof(int32_t);
        ga[4].buf.pv = ticks;  ga[4].buf.nLen = 16;

        double t0 = now_ms();
        rc = h_invoke(h, REMOTE_SCALARS_MAKE(3, 3, 2), ga);
        double dt = now_ms() - t0;
        double dsp_ms = (double)ticks[0] / 19200.0; /* 19.2 MHz XO clock */
        double gb_s = (W_BYTES * (double)ITERS / 1e9) / (dsp_ms / 1000.0);
        printf("  threads=%d  rc=0x%x  match=%d (y0=%d ref=%d)  wall=%.2fms  dsp=%.2fms  per_expert=%.3fms  eff_BW=%.1f GB/s\n",
               nt, rc, (y_out[0] == ref0), y_out[0], ref0, dt, dsp_ms, dsp_ms / ITERS, gb_s);
    }

    rpcmem_free(w_q4); rpcmem_free(x_q8); rpcmem_free(y_out);
    rpcmem_free(params); rpcmem_free(ticks);
    rpcmem_deinit();
    h_close(h);
    dlclose(lib);
    return 0;
}
