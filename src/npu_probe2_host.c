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
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;
struct remote_rpc_control_unsigned_module { int domain; int enable; };
#define REMOTE_SCALARS_MAKEX(a,m,i,o,ni,no) \
    ((((uint32_t)(a)&7)<<29)|(((uint32_t)(m)&0x1f)<<24)|(((uint32_t)(i)&0xff)<<16)| \
     (((uint32_t)(o)&0xff)<<8)|(((uint32_t)(ni)&0xf)<<4)|((uint32_t)(no)&0xf))
#define REMOTE_SCALARS_MAKE(m,i,o) REMOTE_SCALARS_MAKEX(0,m,i,o,0,0)

typedef struct dspqueue *dspqueue_t;
typedef void (*dspqueue_cb_t)(dspqueue_t, int, void *);
struct dspqueue_buffer { uint32_t fd, size, offset, flags; union { void *ptr; uint64_t address; }; };

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static long mem_avail_mb(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return -1;
    char line[128]; long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) break;
    }
    fclose(f);
    return kb / 1024;
}

int main(void) {
    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    int (*sess_ctrl)(uint32_t, void *, uint32_t) = dlsym(lib, "remote_session_control");
    int (*h_open)(const char *, remote_handle64 *) = dlsym(lib, "remote_handle64_open");
    int (*h_invoke)(remote_handle64, uint32_t, remote_arg *) = dlsym(lib, "remote_handle64_invoke");
    int (*h_close)(remote_handle64) = dlsym(lib, "remote_handle64_close");
    void (*rpcmem_init)(void) = dlsym(lib, "rpcmem_init");
    void *(*rpcmem_alloc)(int, uint32_t, int) = dlsym(lib, "rpcmem_alloc");
    void (*rpcmem_free)(void *) = dlsym(lib, "rpcmem_free");
    int (*rpcmem_to_fd)(void *) = dlsym(lib, "rpcmem_to_fd");
    int (*fastrpc_mmap)(int, int, void *, int, size_t, int) = dlsym(lib, "fastrpc_mmap");
    int (*fastrpc_munmap)(int, int, void *, size_t) = dlsym(lib, "fastrpc_munmap");

    int (*dq_create)(int, uint32_t, uint32_t, uint32_t, dspqueue_cb_t, dspqueue_cb_t, void *, dspqueue_t *) = dlsym(lib, "dspqueue_create");
    int (*dq_export)(dspqueue_t, uint64_t *) = dlsym(lib, "dspqueue_export");
    int (*dq_close)(dspqueue_t) = dlsym(lib, "dspqueue_close");
    int (*dq_write)(dspqueue_t, uint32_t, uint32_t, struct dspqueue_buffer *, uint32_t, const uint8_t *, uint32_t) = dlsym(lib, "dspqueue_write");
    int (*dq_read)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct dspqueue_buffer *, uint32_t, uint32_t *, uint8_t *, uint32_t) = dlsym(lib, "dspqueue_read");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return 1;
    remote_handle64 h = 0;
    if (h_open("file:///libnpu_probe2_skel.so?npu_probe2_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) return 2;

    rpcmem_init();
    uint32_t *in = rpcmem_alloc(25, 1, 64);
    uint32_t *out = rpcmem_alloc(25, 1, 64);
    remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };

    /* 1. FastRPC ping-pong latency (200x) */
    for (int i = 0; i < 10; i++) { in[0] = i; h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa); }
    double t0 = now_us();
    for (int i = 0; i < 200; i++) { in[0] = i; h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa); }
    double rpc_us = (now_us() - t0) / 200.0;
    printf("[LATENCY] FastRPC invoke: %.1f us/call (120 calls = %.2f ms)\n", rpc_us, rpc_us * 120.0 / 1000.0);

    /* 2. dspqueue ping-pong latency (200x) */
    dspqueue_t q = NULL;
    uint64_t qid = 0;
    int qrc = dq_create ? dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &q) : -1;
    int erc = (qrc == 0) ? dq_export(q, &qid) : -1;
    printf("[DSPQUEUE] create=0x%x export=0x%x qid=0x%llx\n", qrc, erc, (unsigned long long)qid);
    if (qrc == 0 && erc == 0) {
        *(uint64_t *)in = qid;
        h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
        printf("[DSPQUEUE] dsp import=0x%x\n", out[0]);
        if (out[0] == 0) {
            uint32_t req_v = 0, resp_v = 0, fl = 0, nb = 0, ml = 0;
            for (int i = 0; i < 10; i++) {
                req_v = i;
                dq_write(q, 1, 0, NULL, 4, (uint8_t *)&req_v, 0xffffffffu);
                dq_read(q, &fl, 0, &nb, NULL, 4, &ml, (uint8_t *)&resp_v, 0xffffffffu);
            }
            double qt0 = now_us();
            for (int i = 0; i < 200; i++) {
                req_v = i;
                dq_write(q, 1, 0, NULL, 4, (uint8_t *)&req_v, 0xffffffffu);
                dq_read(q, &fl, 0, &nb, NULL, 4, &ml, (uint8_t *)&resp_v, 0xffffffffu);
            }
            double dq_us = (now_us() - qt0) / 200.0;
            printf("[LATENCY] dspqueue: %.1f us/call (120 calls = %.2f ms) last=%u\n", dq_us, dq_us * 120.0 / 1000.0, resp_v);
            req_v = 0xDEADu;
            dq_write(q, 1, 0, NULL, 4, (uint8_t *)&req_v, 0xffffffffu);
            dq_read(q, &fl, 0, &nb, NULL, 4, &ml, (uint8_t *)&resp_v, 0xffffffffu);
        }
        dq_close(q);
    }

    /* 3. Multi-chunk 256MB ceiling (up to 14 x 256MB = 3584 MB, stop if MemAvailable < 700 MB!) */
    printf("[RAM] Start MemAvailable = %ld MB\n", mem_avail_mb());
    void *chunks[14] = {0};
    int cfds[14]; for (int i = 0; i < 14; i++) cfds[i] = -1;
    size_t sz256 = 256ULL * 1024 * 1024;
    int ok = 0;
    for (int i = 0; i < 14; i++) {
        long ma = mem_avail_mb();
        if (ma < 700) { printf("[STOP] MemAvailable=%ld MB (<700MB safety floor)\n", ma); break; }
        chunks[i] = rpcmem_alloc(25, 1, (int)sz256);
        if (!chunks[i]) { printf("[CHUNK %d] rpcmem_alloc FAIL\n", i); break; }
        /* Touch pages so physical RAM is actually committed */
        for (size_t off = 0; off < sz256; off += 4096) ((volatile uint8_t *)chunks[i])[off] = (uint8_t)i;
        cfds[i] = rpcmem_to_fd(chunks[i]);
        int mrc = fastrpc_mmap(CDSP_DOMAIN_ID, cfds[i], chunks[i], 0, sz256, 3);
        in[0] = 0; in[1] = (uint32_t)cfds[i]; in[2] = (uint32_t)sz256;
        h_invoke(h, REMOTE_SCALARS_MAKE(4, 1, 1), pa);
        printf("[CHUNK %2d -> %4dMB] fastrpc=0x%x mmap2=0x%x va=0x%08x MemAvail=%ldMB\n",
               i, (i+1)*256, mrc, out[0], out[1], mem_avail_mb());
        if (mrc == 0 && out[0] == 0) ok++; else break;
    }
    in[0] = 1; h_invoke(h, REMOTE_SCALARS_MAKE(4, 1, 1), pa);
    for (int i = 0; i < 14; i++) {
        if (chunks[i]) {
            if (cfds[i] >= 0) fastrpc_munmap(CDSP_DOMAIN_ID, cfds[i], chunks[i], sz256);
            rpcmem_free(chunks[i]);
        }
    }
    printf("[SUMMARY] Mapped %d x 256MB = %d MB safely!\n", ok, ok * 256);
    h_close(h);
    rpcmem_free(in); rpcmem_free(out);
    return 0;
}
