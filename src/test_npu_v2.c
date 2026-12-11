#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "q4_npu_cmd.h"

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

static double now_us(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16);
}
static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

/* CPU golden references */
static void cpu_q8(const uint8_t *W, const uint16_t *S, const uint16_t *B, int M, int K, int gs, const float *x, float *y) {
    int ng = K / gs;
    for (int r = 0; r < M; r++) {
        float acc = 0.0f;
        const uint8_t *wr = W + (size_t)r * K;
        const uint16_t *sr = S + (size_t)r * ng;
        const uint16_t *br = B + (size_t)r * ng;
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0, sx = 0;
            for (int i = 0; i < gs; i++) { sw += (float)wr[g*gs + i] * x[g*gs + i]; sx += x[g*gs + i]; }
            acc += sc * sw + bi * sx;
        }
        y[r] = acc;
    }
}

static void cpu_q6(const uint32_t *W, const uint16_t *S, const uint16_t *B, int M, int K, const float *x, float *y) {
    int ng = K / 64, ru = (K * 6) / 32;
    for (int r = 0; r < M; r++) {
        float acc = 0.0f;
        const uint32_t *wr = W + (size_t)r * ru;
        const uint16_t *sr = S + (size_t)r * ng;
        const uint16_t *br = B + (size_t)r * ng;
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0, sx = 0;
            const uint32_t *wg = wr + g * 12;
            const float *xg = x + g * 64;
            for (int k = 0; k < 4; k++) {
                uint32_t w0 = wg[3*k], w1 = wg[3*k+1], w2 = wg[3*k+2];
                uint32_t q[16] = {
                    w0&63, (w0>>6)&63, (w0>>12)&63, (w0>>18)&63, (w0>>24)&63, ((w0>>30)|(w1<<2))&63,
                    (w1>>4)&63, (w1>>10)&63, (w1>>16)&63, (w1>>22)&63, ((w1>>28)|(w2<<4))&63,
                    (w2>>2)&63, (w2>>8)&63, (w2>>14)&63, (w2>>20)&63, (w2>>26)&63
                };
                for (int j = 0; j < 16; j++) { sw += (float)q[j] * xg[k*16+j]; sx += xg[k*16+j]; }
            }
            acc += sc * sw + bi * sx;
        }
        y[r] = acc;
    }
}

static void cpu_q4_mat(const uint8_t *base, int M, int K, const float *x, float *y) {
    int ng = K / 64;
    const uint8_t *W = base;
    const uint16_t *S = (const uint16_t *)(base + 524288u);
    const uint16_t *B = (const uint16_t *)(base + 524288u + 32768u);
    for (int r = 0; r < M; r++) {
        float acc = 0.0f;
        const uint8_t *wr = W + (size_t)r * (K / 2);
        const uint16_t *sr = S + (size_t)r * ng;
        const uint16_t *br = B + (size_t)r * ng;
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(sr[g]), bi = bf16_to_f32(br[g]), sw = 0, sx = 0;
            for (int i = 0; i < 32; i++) {
                uint8_t b = wr[g*32 + i];
                sw += (float)(b & 0xf) * x[g*64 + 2*i] + (float)(b >> 4) * x[g*64 + 2*i + 1];
                sx += x[g*64 + 2*i] + x[g*64 + 2*i + 1];
            }
            acc += sc * sw + bi * sx;
        }
        y[r] = acc;
    }
}

static void check_err(const char *name, const float *ref, const float *got, int n) {
    float max_e = 0, max_r = 0;
    for (int i = 0; i < n; i++) {
        float e = fabsf(ref[i] - got[i]);
        float a = fabsf(ref[i]);
        if (e > max_e) max_e = e;
        if (a > max_r) max_r = a;
    }
    printf("  [ACC %-16s] max_err=%.5f  max_ref=%.4f  rel=%.3f%%\n",
           name, max_e, max_r, (max_r > 1e-6f) ? (100.0f * max_e / max_r) : 0.0f);
}

static int (*dq_write_fn)(dspqueue_t, uint32_t, uint32_t, struct q4_dq_buffer *, uint32_t, const uint8_t *, uint32_t);
static int (*dq_read_fn)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *, uint32_t);
static int (*dq_read_nb_fn)(dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct q4_dq_buffer *, uint32_t, uint32_t *, uint8_t *);

static q4_npu_resp_t dq_call(dspqueue_t q, const q4_npu_cmd_t *cmd, int io_fd, uint32_t x_off, uint32_t x_sz) {
    struct q4_dq_buffer txb = { (uint32_t)io_fd, x_sz, x_off, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} };
    uint32_t fl = Q4_DQ_PKT_MESSAGE | (x_sz ? Q4_DQ_PKT_BUFFERS : 0u);
    dq_write_fn(q, fl, x_sz ? 1 : 0, x_sz ? &txb : NULL, sizeof(*cmd), cmd->raw, Q4_DQ_TIMEOUT_NONE);

    q4_npu_resp_t resp = {0};
    struct q4_dq_buffer rxb[4];
    uint32_t rfl = 0, rnb = 0, rml = 0;
    int rc = -1;
    if (dq_read_nb_fn) {
        for (int spin = 0; spin < 50000; spin++) {
            rc = dq_read_nb_fn(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp);
            if (rc == 0) break;
            __asm__ volatile("yield" ::: "memory");
        }
    }
    if (rc != 0) dq_read_fn(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
    return resp;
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
    dq_write_fn = dlsym(lib, "dspqueue_write");
    dq_read_fn = dlsym(lib, "dspqueue_read");
    dq_read_nb_fn = dlsym(lib, "dspqueue_read_noblock");

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return 1;
    remote_handle64 h = 0;
    if (h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h) != 0) return 2;

    rpcmem_init();
    uint8_t *io_buf = rpcmem_alloc(25, 1, Q4_NPU_IO_TOTAL);
    int io_fd = rpcmem_to_fd(io_buf);
    fastrpc_mmap(CDSP_DOMAIN_ID, io_fd, io_buf, 0, Q4_NPU_IO_TOTAL, 3);

    dspqueue_t q = NULL; uint64_t qid = 0;
    dq_create(CDSP_DOMAIN_ID, 0, 16384, 16384, NULL, NULL, NULL, &q);
    dq_export(q, &qid);

    uint32_t *in = rpcmem_alloc(25, 1, 64);
    uint32_t *out = rpcmem_alloc(25, 1, 64);
    in[0] = (uint32_t)(qid & 0xffffffffu);
    in[1] = (uint32_t)(qid >> 32);
    in[2] = (uint32_t)io_fd;
    in[3] = Q4_NPU_IO_TOTAL;
    remote_arg pa[2] = { {.buf = {in, 32}}, {.buf = {out, 32}} };
    h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), pa);
    printf("[INIT] threads=%u vtcm=%.1fMB pwr_rc=0x%x dq_rc=0x%x io_va=0x%08x\n",
           out[0], out[1] / (1024.0 * 1024.0), out[2], out[3], out[4]);

    /* 1. Spin-poll dspqueue NOP latency (200x) */
    q4_npu_cmd_t cmd; memset(&cmd, 0, sizeof(cmd));
    cmd.hdr.op = Q4_OP_NOP;
    for (int i = 0; i < 10; i++) { cmd.hdr.seq = i; dq_call(q, &cmd, io_fd, 0, 0); }
    double t0 = now_us();
    for (int i = 0; i < 200; i++) { cmd.hdr.seq = i; dq_call(q, &cmd, io_fd, 0, 0); }
    double nop_us = (now_us() - t0) / 200.0;
    printf("[1. SPIN-POLL DSPQUEUE] %.1f us/call (120 calls = %.2f ms)\n", nop_us, nop_us * 120.0 / 1000.0);

    /* Allocate 128 MB test weight buffer and map persistently */
    size_t wsz = 128ULL * 1024 * 1024;
    uint8_t *wbuf = rpcmem_alloc(25, 1, (int)wsz);
    int wfd = rpcmem_to_fd(wbuf);
    srand(42);
    for (size_t i = 0; i < wsz; i += 4) *(uint32_t *)(wbuf + i) = (uint32_t)rand();
    /* Initialize scales/biases regions with reasonable small BF16 values */
    fastrpc_mmap(CDSP_DOMAIN_ID, wfd, wbuf, 0, wsz, 3);
    in[0] = (uint32_t)wfd; in[1] = (uint32_t)wsz;
    h_invoke(h, REMOTE_SCALARS_MAKE(3, 1, 1), pa);
    uint32_t wva = out[1];
    printf("[MAP 128MB WEIGHTS] rc=0x%x va=0x%08x\n", out[0], wva);

    /* Helper: populate x */
    float *x = (float *)(io_buf + Q4_NPU_IO_X_OFF);
    for (int i = 0; i < 2048; i++) x[i] = sinf((float)i * 0.13f) * 0.5f;

    /* 2. Test Q8_G64 batched (8192x2048 + 4096x2048 = 25.17 MB = in_proj_qkv + in_proj_z!) */
    size_t off = 0;
    size_t off_w0 = off; off += 8192ULL * 2048;
    size_t off_s0 = off; off += 8192ULL * 32 * 2;
    size_t off_b0 = off; off += 8192ULL * 32 * 2;
    size_t off_w1 = off; off += 4096ULL * 2048;
    size_t off_s1 = off; off += 4096ULL * 32 * 2;
    size_t off_b1 = off; off += 4096ULL * 32 * 2;
    uint16_t *s0 = (uint16_t *)(wbuf + off_s0), *b0 = (uint16_t *)(wbuf + off_b0);
    uint16_t *s1 = (uint16_t *)(wbuf + off_s1), *b1 = (uint16_t *)(wbuf + off_b1);
    for (int i = 0; i < 8192 * 32; i++) { s0[i] = f32_to_bf16(0.002f); b0[i] = f32_to_bf16(-0.25f); }
    for (int i = 0; i < 4096 * 32; i++) { s1[i] = f32_to_bf16(0.002f); b1[i] = f32_to_bf16(-0.25f); }
    /* Flush weight buffer once to RAM via dspqueue_buffer! */
    memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q8_GEMV; cmd.gemv.seq = 100; cmd.gemv.in_dim = 2048; cmd.gemv.group_size = 64;
    cmd.gemv.n_mats = 2; cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ wva + (uint32_t)off_w0, wva + (uint32_t)off_s0, wva + (uint32_t)off_b0, 8192, Q4_NPU_IO_Y_OFF };
    cmd.gemv.mats[1] = (q4_mat_desc_t){ wva + (uint32_t)off_w1, wva + (uint32_t)off_s1, wva + (uint32_t)off_b1, 4096, Q4_NPU_IO_Y_OFF + 8192 * 4 };
    struct q4_dq_buffer flb[2] = {
        { (uint32_t)io_fd, 2048 * 4, Q4_NPU_IO_X_OFF, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} },
        { (uint32_t)wfd, (uint32_t)wsz, 0, Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0} }
    };
    dq_write_fn(q, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 2, flb, sizeof(cmd), cmd.raw, Q4_DQ_TIMEOUT_NONE);
    q4_npu_resp_t resp; struct q4_dq_buffer rxb[4]; uint32_t rfl, rnb, rml;
    dq_read_fn(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);

    float *ref0 = malloc(8192 * 4), *ref1 = malloc(4096 * 4);
    cpu_q8(wbuf + off_w0, s0, b0, 256, 2048, 64, x, ref0);
    cpu_q8(wbuf + off_w1, s1, b1, 256, 2048, 64, x, ref1);
    check_err("Q8_G64 qkv[256]", ref0, (float *)(io_buf + Q4_NPU_IO_Y_OFF), 256);
    check_err("Q8_G64 z[256]",   ref1, (float *)(io_buf + Q4_NPU_IO_Y_OFF + 8192 * 4), 256);
    double qt0 = now_us();
    for (int it = 0; it < 20; it++) resp = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, 2048 * 4);
    double q8_ms = (now_us() - qt0) / (20.0 * 1000.0);
    printf("  [PERF Q8_G64 25.2MB] wall=%.2f ms  dsp=%.2f ms  BW=%.1f GB/s (40L dense est=%.1f ms)\n",
           q8_ms, resp.dsp_us / 1000.0, (25.17 / 1e3) / (q8_ms / 1000.0), (1940.0 / 25.17) * q8_ms);

    /* 3. Test Q6P_G64 planar 6-bit (65536 x 2048 = 109 MB -> 1/3.79 of full lm_head!) */
    size_t q6_w_sz = 65536ULL * 1536;
    size_t q6_s_off = (q6_w_sz + 127) & ~127ULL;
    size_t q6_b_off = q6_s_off + 65536ULL * 32 * 2;
    uint16_t *qs = (uint16_t *)(wbuf + q6_s_off), *qb = (uint16_t *)(wbuf + q6_b_off);
    for (int i = 0; i < 65536 * 32; i++) { qs[i] = f32_to_bf16(0.008f); qb[i] = f32_to_bf16(-0.25f); }
    /* Compute CPU reference BEFORE planar repack of wbuf, then repack in-place to planar 6-bit! */
    cpu_q6((const uint32_t *)wbuf, qs, qb, 256, 2048, x, ref0);
    for (int r = 0; r < 65536; r++) {
        uint32_t *row = (uint32_t *)(wbuf + (size_t)r * 1536u);
        for (int c = 0; c < 4; c++) {
            uint32_t *blk = row + c * 96;
            uint32_t tmp[96];
            for (int j = 0; j < 32; j++) {
                tmp[0  + j] = blk[3 * j + 0];
                tmp[32 + j] = blk[3 * j + 1];
                tmp[64 + j] = blk[3 * j + 2];
            }
            memcpy(blk, tmp, sizeof(tmp));
        }
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.gemv.op = Q4_OP_Q6_GEMV; cmd.gemv.seq = 200; cmd.gemv.in_dim = 2048; cmd.gemv.group_size = 64;
    cmd.gemv.n_mats = 1; cmd.gemv.x_off = Q4_NPU_IO_X_OFF;
    cmd.gemv.mats[0] = (q4_mat_desc_t){ wva, wva + (uint32_t)q6_s_off, wva + (uint32_t)q6_b_off, 65536, Q4_NPU_IO_Y_OFF };
    flb[1].size = (uint32_t)(q6_b_off + 65536ULL * 32 * 2);
    dq_write_fn(q, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 2, flb, sizeof(cmd), cmd.raw, Q4_DQ_TIMEOUT_NONE);
    dq_read_fn(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
    check_err("Q6P_G64 lm[256]", ref0, (float *)(io_buf + Q4_NPU_IO_Y_OFF), 256);
    qt0 = now_us();
    for (int it = 0; it < 10; it++) resp = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, 2048 * 4);
    double q6_ms = (now_us() - qt0) / (10.0 * 1000.0);
    printf("  [PERF Q6P_G64 65K rows] wall=%.2f ms  dsp=%.2f ms  -> full 248K lm_head est=%.1f ms (BW=%.1f GB/s)\n",
           q6_ms, resp.dsp_us / 1000.0, q6_ms * (248320.0 / 65536.0), (109.0 / 1e3) / (q6_ms / 1000.0));

    /* 4. Test MOE_Q4 (8 experts x 1,769,472 B = 14.15 MB) */
    const size_t ESTRIDE = 1769472;
    for (int e = 0; e < 8; e++) {
        uint8_t *eb = wbuf + (size_t)e * ESTRIDE;
        for (int p = 0; p < 3; p++) {
            uint16_t *es = (uint16_t *)(eb + p * 589824u + 524288u);
            uint16_t *eb_ = (uint16_t *)(eb + p * 589824u + 524288u + 32768u);
            for (int i = 0; i < 16384; i++) { es[i] = f32_to_bf16(0.02f); eb_[i] = f32_to_bf16(-0.15f); }
        }
    }
    memset(&cmd, 0, sizeof(cmd));
    cmd.moe.op = Q4_OP_MOE_Q4; cmd.moe.seq = 300; cmd.moe.n_exp = 8; cmd.moe.accumulate = 0;
    cmd.moe.x_off = Q4_NPU_IO_X_OFF; cmd.moe.y_off = Q4_NPU_IO_Y_OFF;
    for (int e = 0; e < 8; e++) { cmd.moe.exp_va[e] = wva + (uint32_t)(e * ESTRIDE); cmd.moe.weights[e] = 0.125f; }
    flb[1].size = (uint32_t)(8 * ESTRIDE);
    dq_write_fn(q, Q4_DQ_PKT_MESSAGE | Q4_DQ_PKT_BUFFERS, 2, flb, sizeof(cmd), cmd.raw, Q4_DQ_TIMEOUT_NONE);
    dq_read_fn(q, &rfl, 4, &rnb, rxb, sizeof(resp), &rml, (uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);

    float ref_moe[2048] = {0};
    for (int e = 0; e < 8; e++) {
        uint8_t *eb = wbuf + (size_t)e * ESTRIDE;
        float g[512], u[512], hbuf[512], d[2048];
        cpu_q4_mat(eb, 512, 2048, x, g);
        cpu_q4_mat(eb + 589824u, 512, 2048, x, u);
        for (int i = 0; i < 512; i++) hbuf[i] = silu_f(g[i]) * u[i];
        cpu_q4_mat(eb + 2 * 589824u, 2048, 512, hbuf, d);
        for (int i = 0; i < 2048; i++) ref_moe[i] += 0.125f * d[i];
    }
    check_err("MOE_Q4 8-exp", ref_moe, (float *)(io_buf + Q4_NPU_IO_Y_OFF), 2048);
    qt0 = now_us();
    for (int it = 0; it < 20; it++) resp = dq_call(q, &cmd, io_fd, Q4_NPU_IO_X_OFF, 2048 * 4);
    double moe_ms = (now_us() - qt0) / (20.0 * 1000.0);
    printf("  [PERF MOE_Q4 8-exp 14.2MB] wall=%.2f ms  dsp=%.2f ms  (40L=%.1f ms!)\n",
           moe_ms, resp.dsp_us / 1000.0, moe_ms * 40.0);

    /* Clean stop */
    memset(&cmd, 0, sizeof(cmd)); cmd.hdr.op = Q4_OP_STOP;
    dq_call(q, &cmd, io_fd, 0, 0);
    h_invoke(h, REMOTE_SCALARS_MAKE(4, 0, 0), NULL);
    dq_close(q);
    fastrpc_munmap(CDSP_DOMAIN_ID, wfd, wbuf, wsz);
    fastrpc_munmap(CDSP_DOMAIN_ID, io_fd, io_buf, Q4_NPU_IO_TOTAL);
    rpcmem_free(wbuf); rpcmem_free(io_buf); rpcmem_free(in); rpcmem_free(out);
    h_close(h);
    free(ref0); free(ref1);
    return 0;
}
