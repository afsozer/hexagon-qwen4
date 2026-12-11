#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CDSP_DOMAIN_ID 3
#define DSPRPC_CONTROL_UNSIGNED_MODULE 2
#define Q4_D 2048
#define Q4_INTER 512
#define Q4_TOP_K 8
#define Q4_EXPERT_PROJ_W 524288
#define Q4_EXPERT_PROJ_S 32768
#define Q4_EXPERT_PROJ_B 32768
#define Q4_EXPERT_ONE 589824
#define Q4_EXPERT_STRIDE 1769472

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

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16);
}
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void cpu_q4_gemv(const uint8_t *ep, int M, int K, const float *x, float *y) {
    int ng = K / 64;
    const uint8_t *w = ep;
    const uint16_t *s = (const uint16_t *)(ep + Q4_EXPERT_PROJ_W);
    const uint16_t *b = (const uint16_t *)(ep + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S);
    for (int r = 0; r < M; r++) {
        float acc = 0.0f;
        const uint8_t *wr = w + (size_t)r * (K / 2);
        for (int g = 0; g < ng; g++) {
            float sc = bf16_to_f32(s[r * ng + g]);
            float bi = bf16_to_f32(b[r * ng + g]);
            for (int i = 0; i < 32; i++) {
                uint8_t byte = wr[g * 32 + i];
                acc += ((float)(byte & 0xf) * sc + bi) * x[g * 64 + 2 * i];
                acc += ((float)(byte >> 4)  * sc + bi) * x[g * 64 + 2 * i + 1];
            }
        }
        y[r] = acc;
    }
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

    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    if (sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod)) != 0) return 1;
    remote_handle64 h = 0;
    int rc = h_open("file:///libqwen4_skel.so?qwen4_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    printf("open rc=0x%x\n", rc);
    if (rc != 0) return 2;

    rpcmem_init();
    uint8_t *stage = rpcmem_alloc(25, 1, Q4_TOP_K * Q4_EXPERT_STRIDE);
    float *x = rpcmem_alloc(25, 1, Q4_D * 4);
    float *w = rpcmem_alloc(25, 1, 64);
    float *y = rpcmem_alloc(25, 1, Q4_D * 4);
    uint32_t *params = rpcmem_alloc(25, 1, 64);

    params[0] = 6;
    remote_arg ia[2] = { {.buf = {params, 16}}, {.buf = {y, 64}} };
    rc = h_invoke(h, REMOTE_SCALARS_MAKE(2, 1, 1), ia);
    uint32_t *info = (uint32_t *)y;
    printf("init rc=0x%x  threads=%u  vtcm=%.1f MB  dcvs_rc=0x%x\n",
           rc, info[0], info[1] / (1024.0 * 1024.0), info[2]);

    /* Deterministic realistic weights & input */
    uint32_t rng = 1234567;
    for (int i = 0; i < Q4_D; i++) {
        rng = rng * 1664525u + 1013904223u;
        x[i] = ((float)(int32_t)(rng >> 16) / 32768.0f - 0.5f) * 0.5f;
    }
    for (int e = 0; e < Q4_TOP_K; e++) {
        w[e] = 1.0f / Q4_TOP_K;
        uint8_t *ep = stage + (size_t)e * Q4_EXPERT_STRIDE;
        for (int p = 0; p < 3; p++) {
            uint8_t *pp = ep + (size_t)p * Q4_EXPERT_ONE;
            for (int i = 0; i < Q4_EXPERT_PROJ_W; i++) {
                rng = rng * 1664525u + 1013904223u;
                pp[i] = (uint8_t)(rng >> 24);
            }
            uint16_t *sc = (uint16_t *)(pp + Q4_EXPERT_PROJ_W);
            uint16_t *bi = (uint16_t *)(pp + Q4_EXPERT_PROJ_W + Q4_EXPERT_PROJ_S);
            for (int i = 0; i < Q4_EXPERT_PROJ_S / 2; i++) {
                sc[i] = f32_to_bf16(0.01f);
                bi[i] = f32_to_bf16(-0.075f);
            }
        }
    }

    /* CPU reference */
    float y_ref[Q4_D];
    memset(y_ref, 0, sizeof(y_ref));
    for (int e = 0; e < Q4_TOP_K; e++) {
        const uint8_t *ep = stage + (size_t)e * Q4_EXPERT_STRIDE;
        float fg[Q4_INTER], fu[Q4_INTER], ye[Q4_D];
        cpu_q4_gemv(ep, Q4_INTER, Q4_D, x, fg);
        cpu_q4_gemv(ep + Q4_EXPERT_ONE, Q4_INTER, Q4_D, x, fu);
        for (int i = 0; i < Q4_INTER; i++) fg[i] = (fg[i] / (1.0f + expf(-fg[i]))) * fu[i];
        cpu_q4_gemv(ep + 2 * Q4_EXPERT_ONE, Q4_D, Q4_INTER, fg, ye);
        for (int d = 0; d < Q4_D; d++) y_ref[d] += w[e] * ye[d];
    }

    /* Warmup + Benchmark 20 layers of 8-expert fused MoE on Hexagon v79 */
    remote_arg ma[4] = {
        {.buf = {stage, Q4_TOP_K * Q4_EXPERT_STRIDE}},
        {.buf = {x, Q4_D * 4}},
        {.buf = {w, 8 * 4}},
        {.buf = {y, Q4_D * 4}}
    };
    rc = h_invoke(h, REMOTE_SCALARS_MAKE(3, 3, 1), ma);
    float max_err = 0.0f, max_ref = 0.0f;
    for (int d = 0; d < Q4_D; d++) {
        float e = fabsf(y[d] - y_ref[d]);
        if (e > max_err) max_err = e;
        if (fabsf(y_ref[d]) > max_ref) max_ref = fabsf(y_ref[d]);
    }
    printf("Accuracy: rc=0x%x  max_err=%.5f  max_ref=%.5f  rel_err=%.4f%%\n",
           rc, max_err, max_ref, (max_ref > 0) ? (100.0f * max_err / max_ref) : 0.0f);
    printf("  y_npu[0..3]=%.4f %.4f %.4f %.4f\n", y[0], y[1], y[2], y[3]);
    printf("  y_ref[0..3]=%.4f %.4f %.4f %.4f\n", y_ref[0], y_ref[1], y_ref[2], y_ref[3]);

    const int N_LAYERS = 20;
    double t0 = now_ms();
    for (int i = 0; i < N_LAYERS; i++) {
        rc = h_invoke(h, REMOTE_SCALARS_MAKE(3, 3, 1), ma);
    }
    double dt = now_ms() - t0;
    double ms_per_layer = dt / N_LAYERS;
    double gb_s = ((double)Q4_TOP_K * Q4_EXPERT_STRIDE / 1e9) / (ms_per_layer / 1000.0);
    printf("Speed (%d layers x 8 experts = %.1f MB): %.2f ms/layer (40 layers = %.1f ms) -> eff_BW = %.1f GB/s\n",
           N_LAYERS, N_LAYERS * Q4_TOP_K * Q4_EXPERT_STRIDE / 1e6, ms_per_layer, ms_per_layer * 40.0, gb_s);

    h_close(h);
    rpcmem_free(stage); rpcmem_free(x); rpcmem_free(w); rpcmem_free(y); rpcmem_free(params);
    return 0;
}
