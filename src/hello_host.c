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

typedef struct {
    void *pv;
    size_t nLen;
} remote_buf;

typedef struct {
    int fd;
    uint32_t offset;
} remote_dma_handle;

typedef union {
    remote_buf buf;
    remote_handle h;
    remote_handle64 h64;
    remote_dma_handle dma;
} remote_arg;

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

#define REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut) \
    ((((uint32_t)(nAttr) & 0x7) << 29) | \
     (((uint32_t)(nMethod) & 0x1f) << 24) | \
     (((uint32_t)(nIn) & 0xff) << 16) | \
     (((uint32_t)(nOut) & 0xff) << 8) | \
     (((uint32_t)(noIn) & 0x0f) << 4) | \
     ((uint32_t)(noOut) & 0x0f))

#define REMOTE_SCALARS_MAKE(nMethod, nIn, nOut) REMOTE_SCALARS_MAKEX(0, nMethod, nIn, nOut, 0, 0)

typedef int (*fn_remote_session_control)(uint32_t req, void *data, uint32_t datalen);
typedef int (*fn_remote_handle64_open)(const char *name, remote_handle64 *ph);
typedef int (*fn_remote_handle64_invoke)(remote_handle64 h, uint32_t sc, remote_arg *pra);
typedef int (*fn_remote_handle64_close)(remote_handle64 h);
typedef void (*fn_rpcmem_init)(void);
typedef void (*fn_rpcmem_deinit)(void);
typedef void *(*fn_rpcmem_alloc)(int heapid, uint32_t flags, int size);
typedef void (*fn_rpcmem_free)(void *po);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    const char *uri = (argc > 1) ? argv[1]
        : "file:///libhello_skel.so?hello_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }

    fn_remote_session_control sess_ctrl = (fn_remote_session_control)dlsym(lib, "remote_session_control");
    fn_remote_handle64_open h_open = (fn_remote_handle64_open)dlsym(lib, "remote_handle64_open");
    fn_remote_handle64_invoke h_invoke = (fn_remote_handle64_invoke)dlsym(lib, "remote_handle64_invoke");
    fn_remote_handle64_close h_close = (fn_remote_handle64_close)dlsym(lib, "remote_handle64_close");
    fn_rpcmem_init rpcmem_init = (fn_rpcmem_init)dlsym(lib, "rpcmem_init");
    fn_rpcmem_deinit rpcmem_deinit = (fn_rpcmem_deinit)dlsym(lib, "rpcmem_deinit");
    fn_rpcmem_alloc rpcmem_alloc = (fn_rpcmem_alloc)dlsym(lib, "rpcmem_alloc");
    fn_rpcmem_free rpcmem_free = (fn_rpcmem_free)dlsym(lib, "rpcmem_free");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    int rc = sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod));
    printf("[1] unsigned PD enable: rc=0x%08x\n", (unsigned)rc);
    if (rc != 0) return 2;

    remote_handle64 h = 0;
    rc = h_open(uri, &h);
    printf("[2] remote_handle64_open(%s): rc=0x%08x handle=0x%llx\n", uri, (unsigned)rc, (unsigned long long)h);
    if (rc != 0) return 3;
    if (argc > 1) {
        h_close(h);
        dlclose(lib);
        return 0;
    }

    rpcmem_init();
    const size_t N = 1024 * 1024; /* 1M int32 = 4 MB per vector */
    const size_t BYTES = N * sizeof(int32_t);
    int32_t *a = (int32_t *)rpcmem_alloc(25, 1, (int)BYTES);
    int32_t *b = (int32_t *)rpcmem_alloc(25, 1, (int)BYTES);
    int32_t *out = (int32_t *)rpcmem_alloc(25, 1, (int)BYTES);
    if (!a || !b || !out) {
        fprintf(stderr, "rpcmem_alloc failed\n");
        return 4;
    }

    for (size_t i = 0; i < N; i++) {
        a[i] = (int32_t)i;
        b[i] = (int32_t)(i * 2);
        out[i] = -1;
    }

    remote_arg pra[3];
    pra[0].buf.pv = a;   pra[0].buf.nLen = BYTES;
    pra[1].buf.pv = b;   pra[1].buf.nLen = BYTES;
    pra[2].buf.pv = out; pra[2].buf.nLen = BYTES;

    /* Test 1: Scalar on Hexagon v79 */
    double t0 = now_ms();
    rc = h_invoke(h, REMOTE_SCALARS_MAKE(2, 2, 1), pra);
    double t1 = now_ms();
    int scalar_ok = 1;
    for (size_t i = 0; i < N; i++) {
        if (out[i] != (int32_t)(a[i] + b[i] + 1000)) { scalar_ok = 0; break; }
    }
    printf("[3] Hexagon v79 SCALAR 1M int32 add: rc=0x%08x ok=%d time=%.2f ms (out[0]=%d, out[42]=%d)\n",
           (unsigned)rc, scalar_ok, t1 - t0, out[0], out[42]);

    /* Test 2: HVX 128-byte (1024-bit) on Hexagon v79 */
    memset(out, 0, BYTES);
    t0 = now_ms();
    rc = h_invoke(h, REMOTE_SCALARS_MAKE(3, 2, 1), pra);
    t1 = now_ms();
    int hvx_ok = 1;
    for (size_t i = 0; i < N; i++) {
        if (out[i] != (int32_t)(a[i] + b[i])) { hvx_ok = 0; break; }
    }
    printf("[4] Hexagon v79 HVX-128B 1M int32 add: rc=0x%08x ok=%d time=%.2f ms (out[0]=%d, out[42]=%d)\n",
           (unsigned)rc, hvx_ok, t1 - t0, out[0], out[42]);

    rpcmem_free(a);
    rpcmem_free(b);
    rpcmem_free(out);
    rpcmem_deinit();

    rc = h_close(h);
    printf("[5] remote_handle64_close: rc=0x%08x\n", (unsigned)rc);
    dlclose(lib);
    return (scalar_ok && hvx_ok) ? 0 : 5;
}
