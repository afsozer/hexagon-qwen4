#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static void run_case(const char *label, int (*h_invoke)(remote_handle64, uint32_t, remote_arg *),
                     remote_handle64 h, uint8_t *req, diag_out_t *out, int do_vote) {
    remote_arg pa[2] = { {.buf = {req, 128}}, {.buf = {out, sizeof(*out)}} };
    int vrc = 0;
    if (do_vote) {
        memset(out, 0, sizeof(*out));
        h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa);
        vrc = out->rc;
    }
    memset(out, 0, sizeof(*out));
    h_invoke(h, REMOTE_SCALARS_MAKE(4, 1, 1), pa);
    double alu_ms = (double)out->alu_ticks / 19200.0;
    double alu_ips_mhz = 4.0 / (alu_ms / 1000.0); /* 4M serial ops -> MHz! */
    double c15_mhz = (double)out->alu_cycles / (alu_ms * 1000.0);
    double ddr_ms = (double)out->ddr_ticks / 19200.0;
    double bw = (20.0 * 12288.0 * 1024.0 / 1e9) / (ddr_ms / 1000.0);
    printf("[%-26s] rc=0x%x | ALU=%.0f MHz (c15=%.0f) | 1L=%.2fms (40L=%.1fms) | BW=%.1f GB/s\n",
           label, (unsigned)vrc, alu_ips_mhz, c15_mhz, ddr_ms / 20.0, (ddr_ms / 20.0) * 40.0, bw);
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

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return 1;
    remote_handle64 h = 0;
    if (h_open("file:///libnpu_turbo_skel.so?npu_turbo_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) return 2;

    rpcmem_init();
    uint8_t *req = rpcmem_alloc(25, 1, 128);
    diag_out_t *out = rpcmem_alloc(25, 1, 256);
    remote_arg pa[2] = { {.buf = {req, 128}}, {.buf = {out, sizeof(*out)}} };

    /* Map 256 MB */
    size_t sz256 = 256ULL * 1024 * 1024;
    void *b0 = rpcmem_alloc(25, 1, (int)sz256);
    int fd0 = rpcmem_to_fd(b0);
    memset(b0, 0x37, sz256);
    fastrpc_mmap(CDSP_DOMAIN_ID, fd0, b0, 0, sz256, 3);
    uint32_t *u32 = (uint32_t *)req;
    u32[0] = 0; u32[1] = (uint32_t)fd0; u32[2] = (uint32_t)sz256;
    h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
    printf("[MAP 256MB] rc=0x%x va=0x%08x\n", out->rc, out->mapped_va);

    /* 0. Baseline: NO power vote */
    run_case("0. NO VOTE (baseline)", h_invoke, h, req, out, 0);

    /* 1. DCVS_v3 (0x0c) core=TURBO_PLUS(7) ONLY, dcvs_enable=0 */
    memset(req, 0, 128);
    req[0x00] = 0x0c; req[0x08] = 0; req[0x09] = 1; req[0x0a] = 0x10;
    req[0x0b] = 1; *(uint32_t *)(req + 0x0c) = 100;
    req[0x24] = 1; req[0x28] = 7; req[0x29] = 7; req[0x2a] = 7;
    req[0x54] = 1; req[0x55] = 1; /* exact sleep_disable from 0x9458! */
    run_case("1. DCVSv3 core=7 + sleep", h_invoke, h, req, out, 1);

    /* 2. DCVS_v3 (0x0c) core=7 + bus @ +0x38 = 7 (TURBO_PLUS) */
    memset(req, 0, 128);
    req[0x00] = 0x0c; req[0x08] = 0; req[0x09] = 1; req[0x0a] = 0x10;
    req[0x24] = 1; req[0x28] = 7; req[0x29] = 7; req[0x2a] = 7;
    req[0x38] = 1; req[0x3c] = 7; req[0x3d] = 7; req[0x3e] = 7;
    req[0x54] = 1; req[0x55] = 1;
    run_case("2. DCVSv3 core=7 bus@38=7", h_invoke, h, req, out, 1);

    /* 3. DCVS_v3 (0x0c) core=7 + bus @ +0x3c = 7 */
    memset(req, 0, 128);
    req[0x00] = 0x0c; req[0x08] = 0; req[0x09] = 1; req[0x0a] = 0x10;
    req[0x24] = 1; req[0x28] = 7; req[0x29] = 7; req[0x2a] = 7;
    req[0x3c] = 1; req[0x40] = 7; req[0x41] = 7; req[0x42] = 7;
    req[0x54] = 1; req[0x55] = 1;
    run_case("3. DCVSv3 core=7 bus@3c=7", h_invoke, h, req, out, 1);

    /* 4. DCVS_v3 (0x0c) core=8 + bus @ +0x10 = 8 (TURBO_L2) + dcvs_en=1 at +0x08? */
    memset(req, 0, 128);
    req[0x00] = 0x0c; req[0x08] = 1; req[0x09] = 0; /* set_dcvs_enable=1, dcvs_enable=0! */
    req[0x10] = 1; req[0x14] = 7; req[0x15] = 7; req[0x16] = 7;
    req[0x24] = 1; req[0x28] = 7; req[0x29] = 7; req[0x2a] = 7;
    req[0x3c] = 1; req[0x40] = 7; req[0x41] = 7; req[0x42] = 7;
    req[0x54] = 1; req[0x55] = 1;
    run_case("4. DCVSv3 +08=1 +10/+24/+3c", h_invoke, h, req, out, 1);

    /* 5. HAP_power_set_mips_bw (type = 0): mipsPerThread=2000, mipsTotal=2000, bw=60GB/s, usage=100 */
    memset(req, 0, 128);
    req[0x00] = 0x00;
    req[0x08] = 1; /* set_mips */
    *(uint32_t *)(req + 0x0c) = 2000; /* mipsPerThread */
    *(uint32_t *)(req + 0x10) = 2000; /* mipsTotal */
    req[0x14] = 1; /* set_bus_bw */
    *(uint64_t *)(req + 0x18) = 60000000000ULL; /* 60 GB/s */
    *(uint16_t *)(req + 0x20) = 100; /* busbwUsagePercentage */
    run_case("5. mips_bw(type=0) 60GB/s", h_invoke, h, req, out, 1);

    /* 6. HAP_power_set_mips_bw (type = 1) just in case 1-indexed */
    req[0x00] = 0x01;
    run_case("6. mips_bw(type=1) 60GB/s", h_invoke, h, req, out, 1);

    /* 7. Test multi-chunk 256MB maps simultaneously (up to 6 x 256MB = 1536MB!) */
    void *chunks[6] = { b0, 0, 0, 0, 0, 0 };
    int cfds[6] = { fd0, -1, -1, -1, -1, -1 };
    int mapped_ok = 1;
    for (int i = 1; i < 6; i++) {
        chunks[i] = rpcmem_alloc(25, 1, (int)sz256);
        if (!chunks[i]) { printf("[CHUNK %d] rpcmem_alloc FAIL\n", i); break; }
        cfds[i] = rpcmem_to_fd(chunks[i]);
        int mrc = fastrpc_mmap(CDSP_DOMAIN_ID, cfds[i], chunks[i], 0, sz256, 3);
        u32[0] = 0; u32[1] = (uint32_t)cfds[i]; u32[2] = (uint32_t)sz256;
        h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
        printf("[CHUNK %d (+256MB -> %dMB total)] fastrpc=0x%x HAP_mmap2=0x%x va=0x%08x\n",
               i, (i + 1) * 256, mrc, out->rc, out->mapped_va);
        if (mrc == 0 && out->rc == 0) mapped_ok++; else break;
    }
    /* Cleanly unmap DSP first, then host! */
    u32[0] = 1;
    h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
    for (int i = 0; i < 6; i++) {
        if (chunks[i]) {
            if (cfds[i] >= 0) fastrpc_munmap(CDSP_DOMAIN_ID, cfds[i], chunks[i], sz256);
            rpcmem_free(chunks[i]);
        }
    }
    printf("[MULTI-CHUNK SUMMARY] Successfully mapped %d x 256MB = %d MB simultaneously!\n",
           mapped_ok, mapped_ok * 256);

    h_close(h);
    rpcmem_free(req); rpcmem_free(out);
    return 0;
}
