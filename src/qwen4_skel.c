/*
 * Bare-metal Hexagon v79 NPU v2.1 Skel for Qwen4-35B-A3B-OBLITERATED
 * 100% Pure-HVX-128B SIMD kernels (vdeal(-4) reduction + native v79 HVX IEEE FP32).
 * Zero per-group scalar extracts, zero inner-loop scalar FP32, zero SDK, zero root.
 */
#include <stdint.h>
#include <stddef.h>
#include <stdatomic.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include "q4_npu_cmd.h"
#include "q4_tile32.h"

/* ---------------- FastRPC & QuRT ABI ---------------- */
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

typedef struct dspqueue *dspqueue_t;
typedef void (*dspqueue_cb_t)(dspqueue_t, int, void *);

#include <HAP_power.h>
#pragma weak HAP_power_set
#ifdef Q4_EXPERIMENTAL_HMX
extern int compute_resource_attr_set_hmx_param(void *, unsigned char) __attribute__((weak));
extern int compute_resource_hmx_lock(uint32_t) __attribute__((weak));
extern int compute_resource_hmx_unlock(uint32_t) __attribute__((weak));
#endif
extern void *HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, int32_t off) __attribute__((weak));
extern int HAP_munmap2(void *addr, size_t len) __attribute__((weak));
extern int compute_resource_attr_init(void *attr) __attribute__((weak));
extern int compute_resource_attr_set_vtcm_param_v2(void *attr, uint32_t size, uint32_t min_size, uint32_t single_page) __attribute__((weak));
extern uint32_t compute_resource_acquire(void *attr, uint32_t timeout_us) __attribute__((weak));
extern int compute_resource_attr_get_vtcm_ptr_v2(void *attr, void **ptr, uint32_t *size) __attribute__((weak));
extern int compute_resource_release(uint32_t ctx_id) __attribute__((weak));
extern int qurt_thread_create(unsigned int *tid, qurt_thread_attr_t *attr, void (*entry)(void *), void *arg) __attribute__((weak));
extern int qurt_thread_join(unsigned int tid, int *status) __attribute__((weak));
extern void qurt_thread_exit(int status) __attribute__((weak));
extern unsigned int qurt_thread_get_id(void) __attribute__((weak));
extern int qurt_thread_get_priority(unsigned int tid) __attribute__((weak));
extern int qurt_hvx_lock(int mode) __attribute__((weak));
extern int qurt_hvx_unlock(void) __attribute__((weak));
extern int qurt_futex_wait(void *lock, int val) __attribute__((weak));
extern int qurt_futex_wake(void *lock, int n_to_wake) __attribute__((weak));
extern uint64_t qurt_sysclock_get_hw_ticks(void) __attribute__((weak));
extern int dspqueue_import(uint64_t id, dspqueue_cb_t pkt_cb, dspqueue_cb_t err_cb, void *ctx, dspqueue_t *q) __attribute__((weak));
extern int dspqueue_close(dspqueue_t q) __attribute__((weak));
extern int dspqueue_read(dspqueue_t q, uint32_t *flags, uint32_t max_b, uint32_t *num_b, struct q4_dq_buffer *bufs, uint32_t max_m, uint32_t *len_m, uint8_t *msg, uint32_t timeout_us) __attribute__((weak));
extern int dspqueue_read_noblock(dspqueue_t q, uint32_t *flags, uint32_t max_b, uint32_t *num_b, struct q4_dq_buffer *bufs, uint32_t max_m, uint32_t *len_m, uint8_t *msg) __attribute__((weak));
extern int dspqueue_write(dspqueue_t q, uint32_t flags, uint32_t num_b, struct q4_dq_buffer *bufs, uint32_t len_m, const uint8_t *msg, uint32_t timeout_us) __attribute__((weak));
extern int qurt_user_dma_dmsyncht(void) __attribute__((weak));
extern int qurt_mem_cache_clean(uint32_t addr, uint32_t size, int opcode, int type) __attribute__((weak));

/* QuRT computev79 cache opcodes & type (verified against qurt_types.h + libqurt.a disassembly) */
#define Q4_QURT_CACHE_FLUSH      0
#define Q4_QURT_CACHE_INVALIDATE 1
#define Q4_QURT_DCACHE           1

static inline void q4_dcache_inval(uint32_t va, uint32_t sz) {
    if (!va || !sz) return;
    if (qurt_mem_cache_clean) {
        (void)qurt_mem_cache_clean(va, sz, Q4_QURT_CACHE_INVALIDATE, Q4_QURT_DCACHE);
    } else {
        uint32_t p = va & ~63u;
        uint32_t n = ((va + sz - p) + 63u) >> 6;
        for (uint32_t i = 0; i < n; i++, p += 64u) {
            __asm__ volatile("dcinva(%0)" :: "r"(p) : "memory");
        }
    }
    /* Ensure all dcinva transactions complete in L2 BEFORE waking 6 HVX worker threads! */
    __asm__ volatile("syncht" ::: "memory");
}

static inline void q4_dcache_flush(uint32_t va, uint32_t sz) {
    if (!va || !sz) return;
    if (qurt_mem_cache_clean) {
        (void)qurt_mem_cache_clean(va, sz, Q4_QURT_CACHE_FLUSH, Q4_QURT_DCACHE);
    } else {
        uint32_t p = va & ~63u;
        uint32_t n = ((va + sz - p) + 63u) >> 6;
        for (uint32_t i = 0; i < n; i++, p += 64u) {
            __asm__ volatile("dccleana(%0)" :: "r"(p) : "memory");
        }
    }
    __asm__ volatile("syncht" ::: "memory");
}

typedef int32_t hvx_u32i __attribute__((__vector_size__(128), __aligned__(1)));

/* ---------------- Fast Scalar & HVX Math Helpers ---------------- */
static inline float bf16_to_f32(uint16_t b) {
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)b << 16;
    return v.f;
}

static inline float fast_fabsf(float x) {
    union { float f; uint32_t u; } v;
    v.f = x; v.u &= 0x7fffffffu;
    return v.f;
}

static inline float fast_inv_sqrtf(float x) {
    union { float f; uint32_t u; } v;
    v.f = x;
    v.u = 0x5f375a86u - (v.u >> 1);
    float y = v.f;
    float hx = 0.5f * x;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

static inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x >  88.0f) x = 88.0f;
    const float inv_ln2 = 1.4426950408889634f;
    const float ln2_hi  = 0.693359375f;
    const float ln2_lo  = -2.12194440e-4f;
    float kf = x * inv_ln2;
    int k = (kf >= 0.0f) ? (int)(kf + 0.5f) : (int)(kf - 0.5f);
    float r = (x - (float)k * ln2_hi) - (float)k * ln2_lo;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * 0.00833333f))));
    union { uint32_t u; float f; } s;
    s.u = (uint32_t)(k + 127) << 23;
    return p * s.f;
}

static inline float fast_sigmoid(float x) {
    return 1.0f / (1.0f + fast_expf(-x));
}

static inline float fast_silu(float x) {
    return x / (1.0f + fast_expf(-x));
}

static inline int fast_round_i8(float v) {
    int iv = (v >= 0.0f) ? (int)(v + 0.5f) : (int)(v - 0.5f);
    if (iv > 127) iv = 127;
    if (iv < -127) iv = -127;
    return iv;
}

static inline void hex_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    uint64_t ctrl = ((uint64_t)stride << 32) | ((uint64_t)(width & 0xffffu) << 16) | (uint64_t)(height & 0xffffu);
    __asm__ volatile("l2fetch(%0, %1)" :: "r"(p), "r"(ctrl) : "memory");
}

/* Pairwise sum of adjacent 32-bit int32 words across two HVX vectors:
 * [a0+a1, a2+a3, ..., a30+a31, b0+b1, b2+b3, ..., b30+b31] in 2 cycles! */
static inline HVX_Vector hvx_pair_sum_w(HVX_Vector lo_in, HVX_Vector hi_in) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(hi_in, lo_in, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline HVX_Vector hvx_pair_sum_sf(HVX_Vector lo_in, HVX_Vector hi_in) {
    HVX_VectorPair p = Q6_W_vdeal_VVR(hi_in, lo_in, -4);
    return Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(p), Q6_V_hi_W(p));
}

static inline HVX_Vector hvx_load_32_bf16_as_sf(const uint16_t *p) {
    HVX_Vector raw = *(const hvx_u32i *)p;
    HVX_VectorPair up = Q6_Wuw_vunpack_Vuh(raw);
    return Q6_Vw_vasl_VwR(Q6_V_lo_W(up), 16);
}

static inline void hvx_load_64_bf16_as_2sf(const uint16_t *p, HVX_Vector *lo_sf, HVX_Vector *hi_sf) {
    HVX_Vector raw = *(const hvx_u32i *)p;
    HVX_VectorPair up = Q6_Wuw_vunpack_Vuh(raw);
    *lo_sf = Q6_Vw_vasl_VwR(Q6_V_lo_W(up), 16);
    *hi_sf = Q6_Vw_vasl_VwR(Q6_V_hi_W(up), 16);
}

/* Horizontal sum of 32 IEEE FP32 lanes -> scalar float (5 HVX adds + 1 extractw) */
static inline float hvx_reduce_sf32(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    union { int32_t i; float f; } u;
    u.i = __builtin_HEXAGON_V6_extractw_128B(v, 0);
    return u.f;
}

/* Horizontal sum of 16 lower IEEE FP32 lanes (lanes 0..15) -> scalar float */
static inline float hvx_reduce_sf16(HVX_Vector v) {
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
    union { int32_t i; float f; } u;
    u.i = __builtin_HEXAGON_V6_extractw_128B(v, 0);
    return u.f;
}

/* Horizontal max of 32 IEEE FP32 lanes -> scalar float */
static inline float hvx_reduce_max_sf32(HVX_Vector v) {
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    union { int32_t i; float f; } u;
    u.i = __builtin_HEXAGON_V6_extractw_128B(v, 0);
    return u.f;
}

/* Pure-HVX 32-lane FP32 sigmoid(x) = 1 / (1 + exp(-x)), <1e-6 accuracy across [-80, 80] */
static inline HVX_Vector hvx_fast_sigmoid_sf(HVX_Vector x) {
    const HVX_Vector vsign = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_lo  = Q6_V_vsplat_R((int32_t)0xc2a00000u); /* -80.0f */
    const HVX_Vector v_hi  = Q6_V_vsplat_R((int32_t)0x42a00000u); /* +80.0f */
    const HVX_Vector v_half   = Q6_V_vsplat_R((int32_t)0x3f000000u); /* 0.5f */
    const HVX_Vector v_one    = Q6_V_vsplat_R((int32_t)0x3f800000u); /* 1.0f */
    const HVX_Vector v_two    = Q6_V_vsplat_R((int32_t)0x40000000u); /* 2.0f */
    const HVX_Vector v_invln2 = Q6_V_vsplat_R((int32_t)0x3fb8aa3bu); /* 1.44269504f */
    const HVX_Vector v_ln2hi  = Q6_V_vsplat_R((int32_t)0x3f318000u); /* 0.693359375f */
    const HVX_Vector v_ln2lo  = Q6_V_vsplat_R((int32_t)0xb95e8083u); /* -2.1219444e-4f */
    const HVX_Vector v_c2     = Q6_V_vsplat_R((int32_t)0x3f000000u); /* 0.5f */
    const HVX_Vector v_c3     = Q6_V_vsplat_R((int32_t)0x3e2aaaabu); /* 1/6 */
    const HVX_Vector v_c4     = Q6_V_vsplat_R((int32_t)0x3d2aaaabu); /* 1/24 */
    const HVX_Vector v_c5     = Q6_V_vsplat_R((int32_t)0x3c088889u); /* 1/120 */
    const HVX_Vector v_127    = Q6_V_vsplat_R(127);
    const HVX_Vector v_rcp    = Q6_V_vsplat_R((int32_t)0x7ef311c2u);

    HVX_Vector nx = Q6_V_vxor_VV(x, vsign);
    nx = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(nx, v_lo), v_hi);

    HVX_Vector kf = Q6_Vsf_vmpy_VsfVsf(nx, v_invln2);
    HVX_Vector rnd = Q6_V_vor_VV(Q6_V_vand_VV(kf, vsign), v_half);
    HVX_Vector vk = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(kf, rnd));
    HVX_Vector vkf = Q6_Vsf_equals_Vw(vk);

    HVX_Vector r = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vsub_VsfVsf(nx, Q6_Vsf_vmpy_VsfVsf(vkf, v_ln2hi)),
                                      Q6_Vsf_vmpy_VsfVsf(vkf, v_ln2lo));
    HVX_Vector p = Q6_Vsf_vadd_VsfVsf(v_c4, Q6_Vsf_vmpy_VsfVsf(r, v_c5));
    p = Q6_Vsf_vadd_VsfVsf(v_c3, Q6_Vsf_vmpy_VsfVsf(r, p));
    p = Q6_Vsf_vadd_VsfVsf(v_c2, Q6_Vsf_vmpy_VsfVsf(r, p));
    p = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r, p));
    p = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(r, p));

    HVX_Vector sc = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(vk, v_127), 23);
    HVX_Vector d  = Q6_Vsf_vadd_VsfVsf(v_one, Q6_Vsf_vmpy_VsfVsf(p, sc));

    /* IEEE fast reciprocal + 3 Newton-Raphson iterations -> full 24-bit FP32 accuracy */
    HVX_Vector inv = Q6_Vw_vsub_VwVw(v_rcp, d);
    inv = Q6_Vsf_vmpy_VsfVsf(inv, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d, inv)));
    inv = Q6_Vsf_vmpy_VsfVsf(inv, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d, inv)));
    inv = Q6_Vsf_vmpy_VsfVsf(inv, Q6_Vsf_vsub_VsfVsf(v_two, Q6_Vsf_vmpy_VsfVsf(d, inv)));
    return inv;
}

/* Pure-HVX quantize 1 group of 64 floats -> q0[0..31], q1[32..63] (int32 in [-127, 127]) + sc/sx */
static inline void hvx_quant_group64(const float *xg, HVX_Vector *q0_out, HVX_Vector *q1_out,
                                     float *sc_out, float *sx_out) {
    const HVX_Vector vsign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half = Q6_V_vsplat_R((int32_t)0x3f000000u);
    const HVX_Vector v_p127 = Q6_V_vsplat_R(127);
    const HVX_Vector v_m127 = Q6_V_vsplat_R(-127);

    HVX_Vector f0 = *(const hvx_u32i *)(xg + 0);
    HVX_Vector f1 = *(const hvx_u32i *)(xg + 32);
    float sum_x = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(f0, f1));
    float max_a = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vabs_Vsf(f0), Q6_Vsf_vabs_Vsf(f1)));
    float sc  = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
    float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
    *sc_out = sc;
    *sx_out = sum_x;

    union { float f; int32_t i; } u;
    u.f = inv;
    HVX_Vector vinv = Q6_V_vsplat_R(u.i);
    HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(f0, vinv);
    HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(f1, vinv);
    HVX_Vector r0 = Q6_V_vor_VV(Q6_V_vand_VV(s0, vsign), v_half);
    HVX_Vector r1 = Q6_V_vor_VV(Q6_V_vand_VV(s1, vsign), v_half);
    HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s0, r0));
    HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s1, r1));
    *q0_out = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i0, v_p127), v_m127);
    *q1_out = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i1, v_p127), v_m127);
}

static inline int32_t hvx_reduce_all32_i32(HVX_Vector a) {
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 64));
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 32));
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 16));
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 8));
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 4));
    return __builtin_HEXAGON_V6_extractw_128B(a, 0);
}

static inline void hvx_reduce_2x16_i32(HVX_Vector a, int32_t *out0, int32_t *out1) {
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 32));
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 16));
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 8));
    a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, 4));
    *out0 = __builtin_HEXAGON_V6_extractw_128B(a, 0);
    *out1 = __builtin_HEXAGON_V6_extractw_128B(a, 64);
}

/* ---------------- Persistent State & VTCM Scratchpad ---------------- */
#ifndef N_HVX_THREADS
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ < 79)
#define N_HVX_THREADS 4
#else
#define N_HVX_THREADS 6
#endif
#endif
#define MAX_MAPS      32
#define Q4_D          2048
#define Q4_MOE_INTER  512
#define Q4_EXPERT_ONE 589824u
#define Q4_MOE_DOWN_MAX_ROWS ((((Q4_D + N_HVX_THREADS - 1) / N_HVX_THREADS) + 31) & ~31)

/* 32-row aligned thread partitioning so 128B HVX vector stores stay 100% aligned for BOTH 4 and 6 HVX threads */
static inline void hvx_split_rows32(int M, int tid, int *r0, int *r1) {
    int nb = M >> 5;
    *r0 = ((nb * tid) / N_HVX_THREADS) << 5;
    *r1 = (tid + 1 == N_HVX_THREADS) ? M : (((nb * (tid + 1)) / N_HVX_THREADS) << 5);
}

typedef struct {
    /* Quantized activation for Q8 / Q6P GEMV (up to K=8192) */
    int8_t  xq[8192] __attribute__((aligned(128)));
    /* Transposed activation for Planar 6-bit LM Head (4 chunks x 4 sub-vecs x 128B = 2048B) */
    int8_t  xq6p[4][4][128] __attribute__((aligned(128)));
    float   xsc[128] __attribute__((aligned(128)));
    float   xsx[128] __attribute__((aligned(128)));

    /* Zero-shuffle deinterleaved activation for Q4 Dense & MoE (up to K=8192) */
    int8_t  xev[4096] __attribute__((aligned(128)));
    int8_t  xod[4096] __attribute__((aligned(128)));

    /* MoE intermediates for up to 9 experts (8 routed + 1 shared_expert) */
    float   moe_gate[Q4_MOE_MAX_EXP][Q4_MOE_INTER] __attribute__((aligned(128)));
    float   moe_up[Q4_MOE_MAX_EXP][Q4_MOE_INTER]   __attribute__((aligned(128)));
    int8_t  hev[Q4_MOE_MAX_EXP][256]               __attribute__((aligned(128)));
    int8_t  hod[Q4_MOE_MAX_EXP][256]               __attribute__((aligned(128)));
    /* Pre-weighted scales & biases for down_proj: hsc_w[e][8], hsx_w[e][8] laid out contiguously! */
    float   hsc_w[Q4_MOE_MAX_EXP][8]               __attribute__((aligned(128)));
    float   hsx_w[Q4_MOE_MAX_EXP][8]               __attribute__((aligned(128)));

    /* Fused mHC scratch buffers in VTCM (33 KB) */
    float   hc_z[256]                 __attribute__((aligned(128)));
    float   hc_mv[8192]               __attribute__((aligned(128)));

    /* Batched GEMM (B=2..4) activation buffers in VTCM (72 KB total out of 8,192 KB VTCM) */
    int8_t  xev_b[4][4096]            __attribute__((aligned(128)));
    int8_t  xod_b[4][4096]            __attribute__((aligned(128)));
    float   xsc_b[4][128]             __attribute__((aligned(128)));
    float   xsx_b[4][128]             __attribute__((aligned(128)));
    int8_t  xq6p_b[4][4][4][128]      __attribute__((aligned(128)));

    /* Batched mHC (B=2..4) scratch in VTCM (165 KB) */
    int8_t  xq_b[4][8192]             __attribute__((aligned(128)));
    float   hc_z_b[4][256]            __attribute__((aligned(128)));
    float   hc_mv_b[4][8192]          __attribute__((aligned(128)));
    float   hc_xsc_rep[4][32]         __attribute__((aligned(128)));
    float   hc_xsx_rep[4][32]         __attribute__((aligned(128)));

    /* Batched MoE (up to 36 active expert-token pairs: 32 routed + 4 shared) scratch in VTCM (173 KB) */
    float   moe_gate_b[Q4_MOE_BATCH_MAX_PAIRS][Q4_MOE_INTER] __attribute__((aligned(128)));
    float   moe_up_b[Q4_MOE_BATCH_MAX_PAIRS][Q4_MOE_INTER]   __attribute__((aligned(128)));
    int8_t  hev_b[Q4_MOE_BATCH_MAX_PAIRS][256]               __attribute__((aligned(128)));
    int8_t  hod_b[Q4_MOE_BATCH_MAX_PAIRS][256]               __attribute__((aligned(128)));
    float   hsc_wb[Q4_MOE_BATCH_MAX_PAIRS][8]                __attribute__((aligned(128)));
    float   hsx_wb[Q4_MOE_BATCH_MAX_PAIRS][8]                __attribute__((aligned(128)));
    float   moe_hsc_rep[Q4_MOE_BATCH_MAX_PAIRS][32]          __attribute__((aligned(128)));
    float   moe_hsx_rep[Q4_MOE_BATCH_MAX_PAIRS][32]          __attribute__((aligned(128)));

    /* Per-thread top-2 argmax results for Q4_OP_Q6_GEMV_ARGMAX */
    struct {
        int32_t best1_id;
        int32_t best2_id;
        float   best1_val;
        float   best2_val;
    } argmax_res[N_HVX_THREADS]       __attribute__((aligned(64)));

    /* Per-thread Top-48 results for Q4_OP_Q6_TOP48 (9 KB in VTCM) */
    q4_top_ent_t lm_top[N_HVX_THREADS][4][Q4_LM_TOPK] __attribute__((aligned(128)));

    /* F2a-5: VTCM-resident out_proj + residual + rmsnorm buffers for Q4_OP_OUT_RES_HC_BATCH (160 KB) */
    float   y_sub_b[4][Q4_D]          __attribute__((aligned(128)));
    float   hn_b[4][8192]             __attribute__((aligned(128)));

    /* F2b-1: Large-batch VTCM Q4/Q8 GEMM (B=1..64, K<=8192) activation + pre-unpacked row buffers (630 KB / 8 MB VTCM) */
    union {
        struct {
            int8_t  xev_l[Q4_GEMM_L_MAX_B][4096] __attribute__((aligned(128)));
            int8_t  xod_l[Q4_GEMM_L_MAX_B][4096] __attribute__((aligned(128)));
        };
        int8_t  xq_l[Q4_GEMM_L_MAX_B][8192] __attribute__((aligned(128)));
    };
    float   xsc_l[Q4_GEMM_L_MAX_B][128]  __attribute__((aligned(128)));
    float   xsx_l[Q4_GEMM_L_MAX_B][128]  __attribute__((aligned(128)));
    union {
        struct {
            uint8_t wl_t[N_HVX_THREADS][32 * 128] __attribute__((aligned(128)));
            uint8_t wh_t[N_HVX_THREADS][32 * 128] __attribute__((aligned(128)));
        };
        uint8_t wq8_t[N_HVX_THREADS][64 * 128] __attribute__((aligned(128)));
    };
    float   ws_t[N_HVX_THREADS][128]      __attribute__((aligned(128)));
    float   wb_t[N_HVX_THREADS][128]      __attribute__((aligned(128)));

    /* F3-2: Large-batch VTCM Fused Macro-MoE intermediate buffers (256 KB / 8 MB VTCM) */
    float   macro_g[Q4_GEMM_L_MAX_B][Q4_MOE_INTER] __attribute__((aligned(128)));
    float   macro_u[Q4_GEMM_L_MAX_B][Q4_MOE_INTER] __attribute__((aligned(128)));

    /* F4-2: Zero-mv VTCM 32-ch HVX tile scratch for Q4_OP_HC_COLLAPSE_LARGE (96 KB / 8 MB VTCM) */
    float   hc_mv_t[N_HVX_THREADS][Q4_GEMM_L_MAX_B][32]  __attribute__((aligned(128)));
    float   hc_acc_t[N_HVX_THREADS][Q4_GEMM_L_MAX_B][32] __attribute__((aligned(128)));
} vtcm_scratch_t;

static vtcm_scratch_t g_fallback_scratch __attribute__((aligned(128)));
static vtcm_scratch_t *g_sc = &g_fallback_scratch;

static int g_pwr_ctx = 1;
static uint32_t g_vtcm_rctx = 0;
static uint32_t g_vtcm_sz = 0;

static void *g_maps[MAX_MAPS];
static size_t g_map_szs[MAX_MAPS];
static int g_nmaps = 0;
static uint8_t *g_io_base = 0;
static uint32_t g_io_fd = 0;

static dspqueue_t g_dq = 0;
static unsigned int g_qtid = 0;
static uint8_t g_qstack[24576] __attribute__((aligned(64)));

static uint8_t g_hvx_stacks[N_HVX_THREADS][32768] __attribute__((aligned(64)));
static unsigned int g_hvx_tids[N_HVX_THREADS];
static atomic_uint g_job_seq, g_job_pending, g_job_stop, g_q_stop;
static atomic_int  g_futex_park, g_park_ack;
static int g_pool_up = 0;
static int g_pool_parked = 0;
static int g_q0_hvx_locked = 0;

enum {
    JOB_NONE        = 0,
    JOB_Q8_G64      = 1,
    JOB_Q8_G128     = 2,
    JOB_Q6P_G64     = 3,
    JOB_MOE_GU      = 4,
    JOB_MOE_SILU    = 5,
    JOB_MOE_DOWN    = 6,
    JOB_Q4_G64      = 7,
    JOB_QUANT_Q4    = 8,
    JOB_QUANT_HC    = 9,
    JOB_HC_DOWN     = 10,
    JOB_HC_UP       = 11,
    JOB_HC_COLLAPSE = 12,
    JOB_Q4_GEMM     = 13,
    JOB_Q6P_GEMM    = 14,
    JOB_QUANT_Q4_B  = 15,
    JOB_QUANT_Q6P   = 16,
    JOB_QUANT_Q6P_B = 17,
    JOB_Q6P_ARGMAX  = 18,
    JOB_QUANT_HC_B  = 19,
    JOB_HC_DOWN_B   = 20,
    JOB_HC_UP_B     = 21,
    JOB_HC_COLL_B   = 22,
    JOB_MOE_B_GU    = 23,
    JOB_MOE_B_SILU  = 24,
    JOB_MOE_B_DOWN   = 25,
    JOB_Q6P_TOP48    = 26,
    JOB_RES_RMS_HC_B = 27,
    JOB_QUANT_Q4_L   = 28,
    JOB_Q4_GEMM_L    = 29,
    JOB_MOE_L_GU     = 30,
    JOB_MOE_L_SILU   = 31,
    JOB_MOE_L_DOWN   = 32,
    JOB_MOE_L_GATHER = 33,
    JOB_HC_L_DOWN    = 34,
    JOB_HC_L_SILU    = 35,
    JOB_HC_L_UP_COLL = 36,
    JOB_QUANT_Q8_L   = 37,
    JOB_Q8_GEMM_L    = 38,
    JOB_DMA_PROBE    = 39,
    JOB_Q4_TILE32    = 40,
    JOB_QUANT_T32    = 41,
    JOB_HC_INJ_T32   = 42,
    JOB_Q6_TILE32     = 43,
    JOB_N5_Q233_W1    = 44,
    JOB_N5_Q233_W2    = 45,
    JOB_PARK          = 46,
    JOB_N5_Q233_W2_B4 = 47,
    JOB_N5_GDP        = 48,
    JOB_Q4_GDN        = 49,
#ifdef Q4_EXPERIMENTAL_HMX
    JOB_HMX_PACK, JOB_HMX_PIPE,
    JOB_HMX_F16_XSCALE, JOB_HMX_F16_PACKX, JOB_HMX_F16_PIPE,
    JOB_HMX_F16_HC_INJW, JOB_HMX_F16_HC_PRE, JOB_HMX_F16_HC_PACKX,
    JOB_HMX_F16_HC_SILU, JOB_HMX_F16_HC_STORE, JOB_HMX_F16_MOE_SILU,
    JOB_HMX_DN_CONV, JOB_HMX_DN_STEP1, JOB_HMX_DN_STEP3, JOB_HMX_DN_STEP5, JOB_HMX_DN_STEP7,
    JOB_HMX_FA_INIT, JOB_HMX_FA_PACK_KV, JOB_HMX_FA_SOFTMAX, JOB_HMX_FA_FINISH,
#endif
};

typedef struct __attribute__((aligned(64))) {
    hexagon_udma_descriptor_type0_t d;
    uint32_t pad[12]; /* 64B = 1 exclusive L1D cache line per descriptor */
} hvx_dma_desc0_t;

static q4_cmd_dma_probe_t g_cur_dma_probe;
static uint32_t           g_dma_probe_out[N_HVX_THREADS][8];
static hvx_dma_desc0_t    g_dma_bss_descs[N_HVX_THREADS][4] __attribute__((aligned(64)));

static uint8_t *vtcm_dma_scratch(size_t *out_sz);

static inline void dma_fill_desc0(hvx_dma_desc0_t *desc, const void *src, void *dst, uint32_t len, uint32_t bypass) {
    desc->d.next      = 0;
    desc->d.length    = len & 0xffffffu;
    desc->d.desctype  = HEXAGON_UDMA_DESC_DESCTYPE_TYPE0;
    desc->d.dstcomp   = HEXAGON_UDMA_DESC_COMP_NONE;
    desc->d.srccomp   = HEXAGON_UDMA_DESC_COMP_NONE;
    desc->d.dstbypass = HEXAGON_UDMA_DESC_BYPASS_OFF;
    desc->d.srcbypass = bypass ? HEXAGON_UDMA_DESC_BYPASS_ON : HEXAGON_UDMA_DESC_BYPASS_OFF;
    desc->d.order     = HEXAGON_UDMA_DESC_ORDER_NOORDER;
    desc->d.dstate    = HEXAGON_UDMA_DESC_DSTATE_INCOMPLETE;
    desc->d.src       = (void *)src;
    desc->d.dst       = dst;
    __asm__ volatile("dccleana(%0)" :: "r"(desc) : "memory");
}

static inline uint32_t dma_wait_desc(hvx_dma_desc0_t *desc) {
    volatile uint32_t *w1 = ((volatile uint32_t *)&desc->d) + 1;
    while (1) {
        __asm__ volatile("dcinva(%0)" :: "r"(desc) : "memory");
        if (((*w1) & 0x80000000u) != 0u) return 0u;
        uint32_t st = Q6_R_dmpoll();
        if ((st & 3u) == HEXAGON_UDMA_DM0_STATUS_ERROR) return st;
        if ((st & 3u) == HEXAGON_UDMA_DM0_STATUS_IDLE) {
            __asm__ volatile("dcinva(%0)" :: "r"(desc) : "memory");
            return 0u;
        }
        __asm__ volatile("pause(#32)" ::: "memory");
    }
}

static q4_cmd_moe_macro_t g_cur_moe_macro;
#ifdef Q4_EXPERIMENTAL_HMX
static q4_cmd_hmx_dn_t    g_cur_dn;
static q4_cmd_hmx_fa_t    g_cur_fa;
#endif

static q4_cmd_out_hc_t g_cur_out_hc;
static float          *g_q4_gemm_y_override = 0;
static const float    *g_hc_hn_override     = 0;
static const float    *g_quant_x_b_override = 0;
static int             g_mb_gu_start_exp    = 0;
static int             g_sh_pre_valid       = 0;
static uint32_t        g_sh_pre_va          = 0;
static int             g_sh_pre_batch       = 0;

static q4_cmd_moe_batch_t g_cur_moe_b;
static q4_moe_batch_exp_t g_mb_exps[Q4_MOE_BATCH_MAX_EXP];
static uint8_t g_mb_pair_base[Q4_MOE_BATCH_MAX_EXP];
static uint8_t g_mb_ntoks[Q4_MOE_BATCH_MAX_EXP];
static uint8_t g_mb_toks[Q4_MOE_BATCH_MAX_EXP][4];
static uint8_t g_mb_pair_tok[Q4_MOE_BATCH_MAX_PAIRS];
static float   g_mb_pair_w[Q4_MOE_BATCH_MAX_PAIRS];
static int     g_mb_n_pairs;

static int g_job_type = JOB_NONE;
static q4_cmd_gemv_t g_cur_gemv;
static q4_cmd_moe_t  g_cur_moe;
static q4_cmd_hc_t   g_cur_hc;
static const float  *g_quant_x = 0;
static int           g_quant_K = 0;

/* ---------------- Quantization Helpers ---------------- */
static void quantize_x_linear(const float *x, int K, int gs, int8_t *xq, float *xsc, float *xsx) {
    int ng = K / gs;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + g * gs;
        float max_a = 0.0f, sum_x = 0.0f;
        for (int i = 0; i < gs; i++) {
            float v = xg[i]; sum_x += v;
            float a = fast_fabsf(v); if (a > max_a) max_a = a;
        }
        float sc = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
        float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
        xsc[g] = sc; xsx[g] = sum_x;
        int8_t *qg = xq + g * gs;
        for (int i = 0; i < gs; i++) qg[i] = (int8_t)fast_round_i8(xg[i] * inv);
    }
}

static void quantize_x_deinterleaved_g64(const float *x, int K, int8_t *xev, int8_t *xod, float *xsc, float *xsx) {
    int ng = K >> 6;
    for (int g = 0; g < ng; g++) {
        const float *xg = x + (g << 6);
        float max_a = 0.0f, sum_x = 0.0f;
        for (int i = 0; i < 64; i++) {
            float v = xg[i]; sum_x += v;
            float a = fast_fabsf(v); if (a > max_a) max_a = a;
        }
        float sc = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
        float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
        xsc[g] = sc; xsx[g] = sum_x;
        int8_t *eg = xev + (g << 5);
        int8_t *og = xod + (g << 5);
        for (int i = 0; i < 32; i++) {
            eg[i] = (int8_t)fast_round_i8(xg[2 * i]     * inv);
            og[i] = (int8_t)fast_round_i8(xg[2 * i + 1] * inv);
        }
    }
}

/* ---------------- Kernel 1: Pure-HVX 8-bit g64 GEMV (vdeal(-4) + Vsf) ---------------- */
/* Reduces 16 HVX vrmpybusv outputs (= 2048 elements = 32 groups) into 1 HVX_Vector vdot[0..31] */
static inline HVX_Vector q8_reduce_32groups(const HVX_Vector *pw, const HVX_Vector *px) {
    HVX_Vector s0 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[0],  px[0]),  Q6_Vw_vrmpy_VubVb(pw[1],  px[1]));
    HVX_Vector s1 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[2],  px[2]),  Q6_Vw_vrmpy_VubVb(pw[3],  px[3]));
    HVX_Vector s2 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[4],  px[4]),  Q6_Vw_vrmpy_VubVb(pw[5],  px[5]));
    HVX_Vector s3 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[6],  px[6]),  Q6_Vw_vrmpy_VubVb(pw[7],  px[7]));
    HVX_Vector t0 = hvx_pair_sum_w(s0, s1);
    HVX_Vector t1 = hvx_pair_sum_w(s2, s3);
    HVX_Vector u0 = hvx_pair_sum_w(t0, t1);

    HVX_Vector s4 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[8],  px[8]),  Q6_Vw_vrmpy_VubVb(pw[9],  px[9]));
    HVX_Vector s5 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[10], px[10]), Q6_Vw_vrmpy_VubVb(pw[11], px[11]));
    HVX_Vector s6 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[12], px[12]), Q6_Vw_vrmpy_VubVb(pw[13], px[13]));
    HVX_Vector s7 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[14], px[14]), Q6_Vw_vrmpy_VubVb(pw[15], px[15]));
    HVX_Vector t2 = hvx_pair_sum_w(s4, s5);
    HVX_Vector t3 = hvx_pair_sum_w(s6, s7);
    HVX_Vector u1 = hvx_pair_sum_w(t2, t3);

    return hvx_pair_sum_w(u0, u1);
}

__attribute__((noinline))
static void exec_q8_g64(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int ng = K >> 6;
    const HVX_Vector *xv = (const HVX_Vector *)g_sc->xq;
    const HVX_Vector *vxsc_arr = (const HVX_Vector *)g_sc->xsc;
    const HVX_Vector *vxsx_arr = (const HVX_Vector *)g_sc->xsx;

    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        float *Y = (float *)(g_io_base + g_cur_gemv.mats[m].y_off);

        int r0, r1;
        if ((K == 256 || K == 512) && (M & 31) == 0) {
            hvx_split_rows32(M, tid, &r0, &r1);
        } else {
            r0 = (M * tid) / N_HVX_THREADS;
            r1 = (M * (tid + 1)) / N_HVX_THREADS;
        }

        if ((K & 2047) == 0) {
            /* Fast 32-group pure-HVX path for K = 2048, 4096, 8192 (95% of all dense bytes!) */
            const int nchunks = K >> 11; /* K / 2048 */
            int r = r0;
            for (; r + 1 < r1; r += 2) {
                const uint8_t *w0 = W + (size_t)r * (size_t)K;
                const uint8_t *w1 = w0 + K;
                if (r + 8 < r1) hex_l2fetch(w0 + 8 * K, (uint32_t)K, (uint32_t)K, 2);
                const uint16_t *s0 = S + (size_t)r * (size_t)ng;
                const uint16_t *b0 = B + (size_t)r * (size_t)ng;
                const uint16_t *s1 = s0 + ng;
                const uint16_t *b1 = b0 + ng;
                const HVX_Vector *p0 = (const HVX_Vector *)w0;
                const HVX_Vector *p1 = (const HVX_Vector *)w1;

                HVX_Vector acc0 = Q6_V_vzero();
                HVX_Vector acc1 = Q6_V_vzero();
                for (int c = 0; c < nchunks; c++) {
                    HVX_Vector xsc = vxsc_arr[c];
                    HVX_Vector xsx = vxsx_arr[c];
                    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(q8_reduce_32groups(p0 + c * 16, xv + c * 16));
                    HVX_Vector d1_sf = Q6_Vsf_equals_Vw(q8_reduce_32groups(p1 + c * 16, xv + c * 16));
                    HVX_Vector s0_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
                    HVX_Vector b0_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
                    HVX_Vector s1_sf = hvx_load_32_bf16_as_sf(s1 + c * 32);
                    HVX_Vector b1_sf = hvx_load_32_bf16_as_sf(b1 + c * 32);
                    HVX_Vector t0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s0_sf, xsc)),
                                                       Q6_Vsf_vmpy_VsfVsf(b0_sf, xsx));
                    HVX_Vector t1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s1_sf, xsc)),
                                                       Q6_Vsf_vmpy_VsfVsf(b1_sf, xsx));
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, t0);
                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, t1);
                }
                Y[r]     = hvx_reduce_sf32(acc0);
                Y[r + 1] = hvx_reduce_sf32(acc1);
            }
            for (; r < r1; r++) {
                const uint8_t *w0 = W + (size_t)r * (size_t)K;
                const uint16_t *s0 = S + (size_t)r * (size_t)ng;
                const uint16_t *b0 = B + (size_t)r * (size_t)ng;
                const HVX_Vector *p0 = (const HVX_Vector *)w0;
                HVX_Vector acc0 = Q6_V_vzero();
                for (int c = 0; c < nchunks; c++) {
                    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(q8_reduce_32groups(p0 + c * 16, xv + c * 16));
                    HVX_Vector s0_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
                    HVX_Vector b0_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
                    HVX_Vector t0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s0_sf, vxsc_arr[c])),
                                                       Q6_Vsf_vmpy_VsfVsf(b0_sf, vxsx_arr[c]));
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, t0);
                }
                Y[r] = hvx_reduce_sf32(acc0);
            }
        } else if (K == 256) {
            /* 8-row Pure-HVX path for hc_up (8192 x 256, ng=4 groups/row -> 8 rows = 32 contiguous BF16 S/B!) */
            float xsc_rep[32] __attribute__((aligned(128)));
            float xsx_rep[32] __attribute__((aligned(128)));
            for (int k = 0; k < 32; k++) { xsc_rep[k] = g_sc->xsc[k & 3]; xsx_rep[k] = g_sc->xsx[k & 3]; }
            HVX_Vector vxsc = *(const HVX_Vector *)xsc_rep;
            HVX_Vector vxsx = *(const HVX_Vector *)xsx_rep;
            HVX_Vector x0 = xv[0], x1 = xv[1];

            int r = r0;
            for (; r + 7 < r1; r += 8) {
                const uint8_t *wr = W + (size_t)r * 256u;
                if (r + 16 < r1) hex_l2fetch(wr + 16 * 256u, 2048u, 2048u, 1);
                const HVX_Vector *pw = (const HVX_Vector *)wr;
                /* 16 vrmpybusv (2 per row x 8 rows) -> 4-stage vdeal(-4) -> 32 group dots (4 per row x 8 rows)! */
                HVX_Vector s0 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[0],  x0), Q6_Vw_vrmpy_VubVb(pw[1],  x1));
                HVX_Vector s1 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[2],  x0), Q6_Vw_vrmpy_VubVb(pw[3],  x1));
                HVX_Vector s2 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[4],  x0), Q6_Vw_vrmpy_VubVb(pw[5],  x1));
                HVX_Vector s3 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[6],  x0), Q6_Vw_vrmpy_VubVb(pw[7],  x1));
                HVX_Vector s4 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[8],  x0), Q6_Vw_vrmpy_VubVb(pw[9],  x1));
                HVX_Vector s5 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[10], x0), Q6_Vw_vrmpy_VubVb(pw[11], x1));
                HVX_Vector s6 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[12], x0), Q6_Vw_vrmpy_VubVb(pw[13], x1));
                HVX_Vector s7 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[14], x0), Q6_Vw_vrmpy_VubVb(pw[15], x1));
                HVX_Vector u0 = hvx_pair_sum_w(hvx_pair_sum_w(s0, s1), hvx_pair_sum_w(s2, s3));
                HVX_Vector u1 = hvx_pair_sum_w(hvx_pair_sum_w(s4, s5), hvx_pair_sum_w(s6, s7));
                HVX_Vector vdot = hvx_pair_sum_w(u0, u1); /* lanes 4*k..4*k+3 = 4 groups of row r+k! */

                HVX_Vector d_sf = Q6_Vsf_equals_Vw(vdot);
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 4u);
                HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                                  Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
                /* Sum every 4 adjacent floats into lanes 0..7! */
                HVX_Vector p16 = hvx_pair_sum_sf(t, Q6_V_vzero());
                HVX_Vector p8  = hvx_pair_sum_sf(p16, Q6_V_vzero());
                float out8[32] __attribute__((aligned(128)));
                *(HVX_Vector *)out8 = p8;
                for (int k = 0; k < 8; k++) Y[r + k] = out8[k];
            }
            for (; r < r1; r++) {
                const HVX_Vector *p0 = (const HVX_Vector *)(W + (size_t)r * 256u);
                const uint16_t *s0 = S + (size_t)r * 4u, *b0 = B + (size_t)r * 4u;
                float acc0 = 0.0f;
                for (int v = 0; v < 2; v++) {
                    int32_t d0, d1; hvx_reduce_2x16_i32(Q6_Vw_vrmpy_VubVb(p0[v], xv[v]), &d0, &d1);
                    int g = v << 1;
                    acc0 += (bf16_to_f32(s0[g])     * g_sc->xsc[g])     * (float)d0 + bf16_to_f32(b0[g])     * g_sc->xsx[g];
                    acc0 += (bf16_to_f32(s0[g + 1]) * g_sc->xsc[g + 1]) * (float)d1 + bf16_to_f32(b0[g + 1]) * g_sc->xsx[g + 1];
                }
                Y[r] = acc0;
            }
        } else {
            /* Generic small-K fallback */
            const int nv = K >> 7;
            const float *xsc = g_sc->xsc, *xsx = g_sc->xsx;
            for (int r = r0; r < r1; r++) {
                const uint8_t *w0 = W + (size_t)r * (size_t)K;
                const uint16_t *s0 = S + (size_t)r * (size_t)ng, *b0 = B + (size_t)r * (size_t)ng;
                const HVX_Vector *p0 = (const HVX_Vector *)w0;
                float acc0 = 0.0f;
                for (int v = 0; v < nv; v++) {
                    int32_t d0, d1; hvx_reduce_2x16_i32(Q6_Vw_vrmpy_VubVb(p0[v], xv[v]), &d0, &d1);
                    int g = v << 1;
                    acc0 += (bf16_to_f32(s0[g])     * xsc[g])     * (float)d0 + bf16_to_f32(b0[g])     * xsx[g];
                    acc0 += (bf16_to_f32(s0[g + 1]) * xsc[g + 1]) * (float)d1 + bf16_to_f32(b0[g + 1]) * xsx[g + 1];
                }
                Y[r] = acc0;
            }
        }
    }
}

/* ---------------- Kernel 2: Pure-HVX 8-bit g128 GEMV (shared_expert) ---------------- */
__attribute__((noinline))
static void exec_q8_g128(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int ng = K >> 7;
    const HVX_Vector *xv = (const HVX_Vector *)g_sc->xq;
    const float *xsc = g_sc->xsc;
    const float *xsx = g_sc->xsx;

    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        float *Y = (float *)(g_io_base + g_cur_gemv.mats[m].y_off);

        int r0, r1;
        if ((K == 256 || K == 512) && (M & 31) == 0) {
            hvx_split_rows32(M, tid, &r0, &r1);
        } else {
            r0 = (M * tid) / N_HVX_THREADS;
            r1 = (M * (tid + 1)) / N_HVX_THREADS;
        }

        if (K == 2048) {
            /* 16 groups = 16 HVX vectors -> 5 stages of pairwise sum -> lanes 0..15 = groups 0..15! */
            HVX_Vector vxsc = *(const HVX_Vector *)g_sc->xsc;
            HVX_Vector vxsx = *(const HVX_Vector *)g_sc->xsx;
            for (int r = r0; r < r1; r++) {
                const uint8_t *w0 = W + (size_t)r * 2048u;
                if (r + 4 < r1) hex_l2fetch(w0 + 4 * 2048u, 2048u, 2048u, 1);
                const HVX_Vector *p = (const HVX_Vector *)w0;
                HVX_Vector v32 = q8_reduce_32groups(p, xv); /* 16 groups x 2 lanes each */
                HVX_Vector v16 = hvx_pair_sum_w(v32, Q6_V_vzero()); /* lanes 0..15 = groups 0..15! */
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(v16);
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 16u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 16u);
                HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                                  Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
                Y[r] = hvx_reduce_sf16(t);
            }
        } else if (K == 512) {
            /* 8-row Pure-HVX path for sh_down (2048 x 512, g128 -> ng=4 groups/row, 8 rows = 32 contiguous BF16 S/B!) */
            float xsc_rep[32] __attribute__((aligned(128)));
            float xsx_rep[32] __attribute__((aligned(128)));
            for (int k = 0; k < 32; k++) { xsc_rep[k] = g_sc->xsc[k & 3]; xsx_rep[k] = g_sc->xsx[k & 3]; }
            HVX_Vector vxsc = *(const HVX_Vector *)xsc_rep;
            HVX_Vector vxsx = *(const HVX_Vector *)xsx_rep;
            HVX_Vector x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];

            int r = r0;
            for (; r + 7 < r1; r += 8) {
                const uint8_t *wr = W + (size_t)r * 512u;
                if (r + 16 < r1) hex_l2fetch(wr + 16 * 512u, 4096u, 4096u, 1);
                const HVX_Vector *pw = (const HVX_Vector *)wr;
                /* Each row = 4 vectors (4 groups of 128). Reduce 4 rows (16 vecs) -> 16 groups in lanes 0..15! */
                HVX_Vector r03_32 = q8_reduce_32groups(pw + 0, (const HVX_Vector[]){
                    x0,x1,x2,x3, x0,x1,x2,x3, x0,x1,x2,x3, x0,x1,x2,x3
                });
                HVX_Vector r47_32 = q8_reduce_32groups(pw + 16, (const HVX_Vector[]){
                    x0,x1,x2,x3, x0,x1,x2,x3, x0,x1,x2,x3, x0,x1,x2,x3
                });
                HVX_Vector vdot = hvx_pair_sum_w(r03_32, r47_32); /* 32 exact group dots: 4 groups x 8 rows! */
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(vdot);
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 4u);
                HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                                  Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
                HVX_Vector p16 = hvx_pair_sum_sf(t, Q6_V_vzero());
                HVX_Vector p8  = hvx_pair_sum_sf(p16, Q6_V_vzero());
                float out8[32] __attribute__((aligned(128)));
                *(HVX_Vector *)out8 = p8;
                for (int k = 0; k < 8; k++) Y[r + k] = out8[k];
            }
            for (; r < r1; r++) {
                const uint8_t *w0 = W + (size_t)r * 512u;
                const uint16_t *s0 = S + (size_t)r * 4u, *b0 = B + (size_t)r * 4u;
                const HVX_Vector *p0 = (const HVX_Vector *)w0;
                float acc = 0.0f;
                for (int g = 0; g < 4; g++) {
                    int32_t dot = hvx_reduce_all32_i32(Q6_Vw_vrmpy_VubVb(p0[g], xv[g]));
                    acc += (bf16_to_f32(s0[g]) * xsc[g]) * (float)dot + bf16_to_f32(b0[g]) * xsx[g];
                }
                Y[r] = acc;
            }
        } else {
            for (int r = r0; r < r1; r++) {
                const uint8_t *w0 = W + (size_t)r * (size_t)K;
                if (r + 8 < r1) hex_l2fetch(w0 + 8 * K, (uint32_t)K, (uint32_t)K, 2);
                const uint16_t *s0 = S + (size_t)r * (size_t)ng;
                const uint16_t *b0 = B + (size_t)r * (size_t)ng;
                const HVX_Vector *p0 = (const HVX_Vector *)w0;
                float acc = 0.0f;
                for (int g = 0; g < ng; g++) {
                    int32_t dot = hvx_reduce_all32_i32(Q6_Vw_vrmpy_VubVb(p0[g], xv[g]));
                    acc += (bf16_to_f32(s0[g]) * xsc[g]) * (float)dot + bf16_to_f32(b0[g]) * xsx[g];
                }
                Y[r] = acc;
            }
        }
    }
}

/* ---------------- Kernel 3: Pure-HVX Planar 6-bit g64 LM Head (ZERO HVX SPILLS!) ----------------
 * Each row = 4 chunks of 384 bytes = 4 x (vw0[32], vw1[32], vw2[32]).
 * Consumes u0, u1, u2, u3 immediately in-register and reads xq6p directly from 1-cycle VTCM! */
static inline HVX_Vector q6p_chunk8_dot(const HVX_Vector *pw, const HVX_Vector *xq,
                                        HVX_Vector m3f, HVX_Vector m3f00, HVX_Vector m3f0000, HVX_Vector m3f000000) {
    HVX_Vector w0 = pw[0];
    HVX_Vector u0 = Q6_V_vand_VV(w0, m3f);
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 2), m3f00));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 4), m3f0000));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 6), m3f000000));
    HVX_Vector d = Q6_Vw_vrmpy_VubVb(u0, xq[0]);

    HVX_Vector w1 = pw[1];
    HVX_Vector b5 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w0, 30), Q6_Vw_vasl_VwR(w1, 2));
    HVX_Vector u1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 24), m3f);
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b5, 8), m3f00));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 12), m3f0000));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 14), m3f000000));
    d = Q6_Vw_vrmpyacc_VwVubVb(d, u1, xq[1]);

    HVX_Vector w2 = pw[2];
    HVX_Vector b10 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w1, 28), Q6_Vw_vasl_VwR(w2, 4));
    HVX_Vector u2 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 16), m3f);
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 14), m3f00));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b10, 16), m3f0000));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w2, 22), m3f000000));
    d = Q6_Vw_vrmpyacc_VwVubVb(d, u2, xq[2]);

    HVX_Vector u3 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 8), m3f);
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m3f00));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 4), m3f0000));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 2), m3f000000));
    d = Q6_Vw_vrmpyacc_VwVubVb(d, u3, xq[3]);

    return d;
}

__attribute__((noinline))
static void exec_q6p_g64(int tid) {
    const int M = (int)g_cur_gemv.mats[0].out_dim;
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[0].w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[0].s_va;
    const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[0].b_va;
    float *Y = (float *)(g_io_base + g_cur_gemv.mats[0].y_off);

    const HVX_Vector m3f       = Q6_V_vsplat_R(0x0000003f);
    const HVX_Vector m3f00     = Q6_V_vsplat_R(0x00003f00);
    const HVX_Vector m3f0000   = Q6_V_vsplat_R(0x003f0000);
    const HVX_Vector m3f000000 = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector vxsc      = *(const HVX_Vector *)g_sc->xsc;
    const HVX_Vector vxsx      = *(const HVX_Vector *)g_sc->xsx;

    const int r0 = (M * tid) / N_HVX_THREADS;
    const int r1 = (M * (tid + 1)) / N_HVX_THREADS;

    const HVX_Vector *xq_vtcm = (const HVX_Vector *)g_sc->xq6p;
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = W + (size_t)r * 1536u;
        if (r + 8 < r1) hex_l2fetch(wr + 8 * 1536u, 1536u, 1536u, 1);
        const HVX_Vector *pw = (const HVX_Vector *)wr;
        HVX_Vector d_prev = Q6_V_vzero(), p_lo = Q6_V_vzero(), vdot = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 4; c++) {
            HVX_Vector d = q6p_chunk8_dot(pw + c * 3, xq_vtcm + c * 4, m3f, m3f00, m3f0000, m3f000000);
            if ((c & 1) == 0) d_prev = d;
            else if (c == 1) p_lo = hvx_pair_sum_w(d_prev, d);
            else vdot = hvx_pair_sum_w(p_lo, hvx_pair_sum_w(d_prev, d));
        }
        HVX_Vector d_sf = Q6_Vsf_equals_Vw(vdot);
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 32u);
        HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                          Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
        Y[r] = hvx_reduce_sf32(t);
    }
}

/* Pure-HVX Planar 6-bit GEMV + DSP-side Top-2 Argmax (ZERO HVX SPILLS, zero logit DMA!) */
__attribute__((noinline))
static void exec_q6p_argmax(int tid) {
    const int M = (int)g_cur_gemv.mats[0].out_dim;
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[0].w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[0].s_va;
    const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[0].b_va;

    const HVX_Vector m3f       = Q6_V_vsplat_R(0x0000003f);
    const HVX_Vector m3f00     = Q6_V_vsplat_R(0x00003f00);
    const HVX_Vector m3f0000   = Q6_V_vsplat_R(0x003f0000);
    const HVX_Vector m3f000000 = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector vxsc      = *(const HVX_Vector *)g_sc->xsc;
    const HVX_Vector vxsx      = *(const HVX_Vector *)g_sc->xsx;

    const int r0 = (M * tid) / N_HVX_THREADS;
    const int r1 = (M * (tid + 1)) / N_HVX_THREADS;
    int32_t best1_id = r0, best2_id = r0;
    float best1_val = -1e30f, best2_val = -1e30f;

    const HVX_Vector *xq_vtcm = (const HVX_Vector *)g_sc->xq6p;
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = W + (size_t)r * 1536u;
        if (r + 12 < r1) hex_l2fetch(wr + 12u * 1536u, 1536u, 1536u, 1);
        if (((r - r0) & 3) == 0 && r + 16 < r1) {
            uint32_t rem_rows = (uint32_t)(r1 - (r + 16));
            uint32_t sb_bytes = (rem_rows < 4u ? rem_rows : 4u) * 64u;
            hex_l2fetch(S + (size_t)(r + 16) * 32u, sb_bytes, sb_bytes, 1);
            hex_l2fetch(B + (size_t)(r + 16) * 32u, sb_bytes, sb_bytes, 1);
        }
        const HVX_Vector *pw = (const HVX_Vector *)wr;
        HVX_Vector d_prev = Q6_V_vzero(), p_lo = Q6_V_vzero(), vdot = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 4; c++) {
            HVX_Vector d = q6p_chunk8_dot(pw + c * 3, xq_vtcm + c * 4, m3f, m3f00, m3f0000, m3f000000);
            if ((c & 1) == 0) d_prev = d;
            else if (c == 1) p_lo = hvx_pair_sum_w(d_prev, d);
            else vdot = hvx_pair_sum_w(p_lo, hvx_pair_sum_w(d_prev, d));
        }
        HVX_Vector d_sf = Q6_Vsf_equals_Vw(vdot);
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 32u);
        HVX_Vector tv = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                           Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
        float val = hvx_reduce_sf32(tv);
        if (val > best1_val) {
            best2_val = best1_val; best2_id = best1_id;
            best1_val = val;       best1_id = r;
        } else if (val > best2_val) {
            best2_val = val;       best2_id = r;
        }
    }
    g_sc->argmax_res[tid].best1_id  = best1_id;
    g_sc->argmax_res[tid].best2_id  = best2_id;
    g_sc->argmax_res[tid].best1_val = best1_val;
    g_sc->argmax_res[tid].best2_val = best2_val;
}

/* Parallel 6-thread HVX quantize + 4-cycle vdeal(-4) transpose for Q6P LM head (B=1 or B=2..4) */
static inline void hvx_quant_q6p_chunk(const float *xc, float *xsc_c, float *xsx_c, int8_t dst[4][128]) {
    HVX_Vector bvec[4];
    for (int p = 0; p < 4; p++) {
        HVX_Vector q0a, q1a, q0b, q1b;
        hvx_quant_group64(xc + (p * 2 + 0) * 64, &q0a, &q1a, &xsc_c[p * 2 + 0], &xsx_c[p * 2 + 0]);
        hvx_quant_group64(xc + (p * 2 + 1) * 64, &q0b, &q1b, &xsc_c[p * 2 + 1], &xsx_c[p * 2 + 1]);
        HVX_Vector ha = Q6_Vh_vpacke_VwVw(q1a, q0a);
        HVX_Vector hb = Q6_Vh_vpacke_VwVw(q1b, q0b);
        bvec[p] = Q6_Vb_vpacke_VhVh(hb, ha);
    }
    /* 4 vdeal(-4) instructions transpose 512 bytes into 4x128B Q6P planar layout! */
    HVX_VectorPair p01 = Q6_W_vdeal_VVR(bvec[1], bvec[0], -4);
    HVX_VectorPair p23 = Q6_W_vdeal_VVR(bvec[3], bvec[2], -4);
    HVX_VectorPair ev  = Q6_W_vdeal_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -4);
    HVX_VectorPair od  = Q6_W_vdeal_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -4);
    *(HVX_Vector *)dst[0] = Q6_V_lo_W(ev);
    *(HVX_Vector *)dst[1] = Q6_V_lo_W(od);
    *(HVX_Vector *)dst[2] = Q6_V_hi_W(ev);
    *(HVX_Vector *)dst[3] = Q6_V_hi_W(od);
}

__attribute__((noinline))
static void exec_quant_q6p(int tid) {
    if (tid >= 4) return;
    const float *x = (const float *)(g_io_base + g_cur_gemv.x_off);
    hvx_quant_q6p_chunk(x + tid * 512, g_sc->xsc + tid * 8, g_sc->xsx + tid * 8, g_sc->xq6p[tid]);
}

__attribute__((noinline))
static void exec_quant_q6p_batch(int tid) {
    const int B = (int)g_cur_gemv.batch;
    const int total = B * 4;
    const float *x_all = (const float *)(g_io_base + g_cur_gemv.x_off);
    for (int job = tid; job < total; job += N_HVX_THREADS) {
        int b = job >> 2;
        int c = job & 3;
        hvx_quant_q6p_chunk(x_all + (size_t)b * 2048u + c * 512,
                            g_sc->xsc_b[b] + c * 8, g_sc->xsx_b[b] + c * 8, g_sc->xq6p_b[b][c]);
    }
}

/* ---------------- Kernel 4: Pure-HVX 3-Barrier 4-bit g64 MoE SwiGLU ---------------- */
static inline HVX_Vector q4_block_dot(HVX_Vector raw, HVX_Vector xe, HVX_Vector xo, HVX_Vector mask0f) {
    HVX_Vector lo = Q6_V_vand_VV(raw, mask0f);
    HVX_Vector hi = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(raw, 4), mask0f);
    HVX_Vector d  = Q6_Vw_vrmpy_VubVb(lo, xe);
    return Q6_Vw_vrmpyacc_VwVubVb(d, hi, xo);
}

/* ---------------- Kernel 5: Pure-HVX Batched 4-bit g64 Dense GEMV ---------------- */
__attribute__((noinline))
#define hvx_extract_f32(v, lane) __extension__ ({ \
    union { int32_t _i; float _f; } _u; \
    _u._i = __builtin_HEXAGON_V6_extractw_128B((v), (lane) * 4); \
    _u._f; \
})

#define hvx_store4_sf(dst, v) do { \
    HVX_Vector _vv = (v); float *_dp = (dst); \
    _dp[0] = hvx_extract_f32(_vv, 0); _dp[1] = hvx_extract_f32(_vv, 1); \
    _dp[2] = hvx_extract_f32(_vv, 2); _dp[3] = hvx_extract_f32(_vv, 3); \
} while (0)

#define hvx_store8_sf(dst, v) do { \
    HVX_Vector _vv = (v); float *_dp = (dst); \
    _dp[0] = hvx_extract_f32(_vv, 0); _dp[1] = hvx_extract_f32(_vv, 1); \
    _dp[2] = hvx_extract_f32(_vv, 2); _dp[3] = hvx_extract_f32(_vv, 3); \
    _dp[4] = hvx_extract_f32(_vv, 4); _dp[5] = hvx_extract_f32(_vv, 5); \
    _dp[6] = hvx_extract_f32(_vv, 6); _dp[7] = hvx_extract_f32(_vv, 7); \
} while (0)

#define hvx_add4_sf(dst, v) do { \
    HVX_Vector _vv = (v); float *_dp = (dst); \
    _dp[0] += hvx_extract_f32(_vv, 0); _dp[1] += hvx_extract_f32(_vv, 1); \
    _dp[2] += hvx_extract_f32(_vv, 2); _dp[3] += hvx_extract_f32(_vv, 3); \
} while (0)

static void exec_q4_g64(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int K_half = K >> 1;
    const int ng = K >> 6;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector *xev = (const HVX_Vector *)g_sc->xev;
    const HVX_Vector *xod = (const HVX_Vector *)g_sc->xod;
    const HVX_Vector *vxsc_arr = (const HVX_Vector *)g_sc->xsc;
    const HVX_Vector *vxsx_arr = (const HVX_Vector *)g_sc->xsx;

    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        float *Y = (float *)(g_io_base + g_cur_gemv.mats[m].y_off);

        int r0, r1;
        if ((K == 256 || K == 512) && (M & 31) == 0) {
            hvx_split_rows32(M, tid, &r0, &r1);
        } else {
            r0 = (M * tid) / N_HVX_THREADS;
            r1 = (M * (tid + 1)) / N_HVX_THREADS;
        }

        if ((K & 2047) == 0) {
            /* K = 2048, 4096, 8192: 2-row unrolled Pure-HVX zero-shuffle 4-bit (37+ GB/s path!) */
            const int nchunks = K >> 11; /* K / 2048 (each chunk = 8 HVX loads = 32 groups!) */
            const int w_pf = (K <= 2048) ? 12 : 6;
            const uint32_t sb_bytes = (uint32_t)(ng * 2 * 4);
            int r = r0;
            for (; r + 1 < r1; r += 2) {
                const uint8_t *w0 = W + (size_t)r * (size_t)K_half;
                const uint8_t *w1 = w0 + K_half;
                if (r + w_pf + 1 < r1) hex_l2fetch(w0 + (size_t)w_pf * (size_t)K_half, (uint32_t)K_half, (uint32_t)K_half, 2);
                const uint16_t *s0 = S + (size_t)r * (size_t)ng;
                const uint16_t *b0 = B + (size_t)r * (size_t)ng;
                if (((r - r0) & 3) == 0 && r + 16 < r1) {
                    hex_l2fetch(s0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
                    hex_l2fetch(b0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
                }
                const uint16_t *s1 = s0 + ng;
                const uint16_t *b1 = b0 + ng;
                const HVX_Vector *p0 = (const HVX_Vector *)w0;
                const HVX_Vector *p1 = (const HVX_Vector *)w1;

                HVX_Vector acc0 = Q6_V_vzero();
                HVX_Vector acc1 = Q6_V_vzero();
                for (int c = 0; c < nchunks; c++) {
                    const HVX_Vector *xe = xev + c * 8;
                    const HVX_Vector *xo = xod + c * 8;
                    const HVX_Vector *q0 = p0 + c * 8;
                    const HVX_Vector *q1 = p1 + c * 8;

                    HVX_Vector a00 = hvx_pair_sum_w(q4_block_dot(q0[0], xe[0], xo[0], mask0f), q4_block_dot(q0[1], xe[1], xo[1], mask0f));
                    HVX_Vector a10 = hvx_pair_sum_w(q4_block_dot(q1[0], xe[0], xo[0], mask0f), q4_block_dot(q1[1], xe[1], xo[1], mask0f));
                    HVX_Vector a01 = hvx_pair_sum_w(q4_block_dot(q0[2], xe[2], xo[2], mask0f), q4_block_dot(q0[3], xe[3], xo[3], mask0f));
                    HVX_Vector a11 = hvx_pair_sum_w(q4_block_dot(q1[2], xe[2], xo[2], mask0f), q4_block_dot(q1[3], xe[3], xo[3], mask0f));
                    HVX_Vector a02 = hvx_pair_sum_w(q4_block_dot(q0[4], xe[4], xo[4], mask0f), q4_block_dot(q0[5], xe[5], xo[5], mask0f));
                    HVX_Vector a12 = hvx_pair_sum_w(q4_block_dot(q1[4], xe[4], xo[4], mask0f), q4_block_dot(q1[5], xe[5], xo[5], mask0f));
                    HVX_Vector a03 = hvx_pair_sum_w(q4_block_dot(q0[6], xe[6], xo[6], mask0f), q4_block_dot(q0[7], xe[7], xo[7], mask0f));
                    HVX_Vector a13 = hvx_pair_sum_w(q4_block_dot(q1[6], xe[6], xo[6], mask0f), q4_block_dot(q1[7], xe[7], xo[7], mask0f));

                    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a00, a01), hvx_pair_sum_w(a02, a03)));
                    HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a10, a11), hvx_pair_sum_w(a12, a13)));
                    HVX_Vector xsc = vxsc_arr[c], xsx = vxsx_arr[c];
                    HVX_Vector s0_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
                    HVX_Vector b0_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
                    HVX_Vector s1_sf = hvx_load_32_bf16_as_sf(s1 + c * 32);
                    HVX_Vector b1_sf = hvx_load_32_bf16_as_sf(b1 + c * 32);
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s0_sf, xsc)),
                                                                       Q6_Vsf_vmpy_VsfVsf(b0_sf, xsx)));
                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s1_sf, xsc)),
                                                                       Q6_Vsf_vmpy_VsfVsf(b1_sf, xsx)));
                }
                Y[r]     = hvx_reduce_sf32(acc0);
                Y[r + 1] = hvx_reduce_sf32(acc1);
            }
            for (; r < r1; r++) {
                const HVX_Vector *p0 = (const HVX_Vector *)(W + (size_t)r * (size_t)K_half);
                const uint16_t *s0 = S + (size_t)r * (size_t)ng;
                const uint16_t *b0 = B + (size_t)r * (size_t)ng;
                HVX_Vector acc0 = Q6_V_vzero();
                for (int c = 0; c < nchunks; c++) {
                    const HVX_Vector *xe = xev + c * 8, *xo = xod + c * 8, *q0 = p0 + c * 8;
                    HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(q0[0], xe[0], xo[0], mask0f), q4_block_dot(q0[1], xe[1], xo[1], mask0f));
                    HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(q0[2], xe[2], xo[2], mask0f), q4_block_dot(q0[3], xe[3], xo[3], mask0f));
                    HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(q0[4], xe[4], xo[4], mask0f), q4_block_dot(q0[5], xe[5], xo[5], mask0f));
                    HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(q0[6], xe[6], xo[6], mask0f), q4_block_dot(q0[7], xe[7], xo[7], mask0f));
                    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                    HVX_Vector s0_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
                    HVX_Vector b0_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s0_sf, vxsc_arr[c])),
                                                                       Q6_Vsf_vmpy_VsfVsf(b0_sf, vxsx_arr[c])));
                }
                Y[r] = hvx_reduce_sf32(acc0);
            }
        } else if (K == 256) {
            /* 32-row (4x8) Pure-HVX for hc_up (8192 x 256, 4-bit -> 128B/row, 1x 128B store) */
            float xsc_rep[32] __attribute__((aligned(128))), xsx_rep[32] __attribute__((aligned(128)));
            for (int k = 0; k < 32; k++) { xsc_rep[k] = g_sc->xsc[k & 3]; xsx_rep[k] = g_sc->xsx[k & 3]; }
            HVX_Vector vxsc = *(const HVX_Vector *)xsc_rep, vxsx = *(const HVX_Vector *)xsx_rep;
            HVX_Vector xe0 = xev[0], xo0 = xod[0];
            int r = r0;
            for (; r + 31 < r1; r += 32) {
                if (r + 64 < r1) {
                    uint32_t rem_r = (uint32_t)(r1 - (r + 64));
                    uint32_t sb_b = (rem_r < 32u ? rem_r : 32u) * 8u;
                    hex_l2fetch(S + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
                    hex_l2fetch(B + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
                }
                HVX_Vector p_lo = Q6_V_vzero(), t_prev = Q6_V_vzero();
                HVX_Vector s_hi = Q6_V_vzero(), b_hi = Q6_V_vzero();
                for (int sub = 0; sub < 4; sub++) {
                    int rr = r + sub * 8;
                    const uint8_t *wr = W + (size_t)rr * 128u;
                    if (rr + 48 < r1) hex_l2fetch(wr + 48u * 128u, 1024u, 1024u, 1);
                    const HVX_Vector *pw = (const HVX_Vector *)wr;
                    HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe0, xo0, mask0f), q4_block_dot(pw[1], xe0, xo0, mask0f));
                    HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], xe0, xo0, mask0f), q4_block_dot(pw[3], xe0, xo0, mask0f));
                    HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], xe0, xo0, mask0f), q4_block_dot(pw[5], xe0, xo0, mask0f));
                    HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], xe0, xo0, mask0f), q4_block_dot(pw[7], xe0, xo0, mask0f));
                    HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                    HVX_Vector s_sf, b_sf;
                    if ((sub & 1) == 0) {
                        hvx_load_64_bf16_as_2sf(S + (size_t)rr * 4u, &s_sf, &s_hi);
                        hvx_load_64_bf16_as_2sf(B + (size_t)rr * 4u, &b_sf, &b_hi);
                    } else {
                        s_sf = s_hi; b_sf = b_hi;
                    }
                    HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                                      Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
                    if ((sub & 1) == 0) t_prev = t;
                    else if (sub == 1)  p_lo = hvx_pair_sum_sf(t_prev, t);
                    else                *(hvx_u32i *)(Y + r) = hvx_pair_sum_sf(p_lo, hvx_pair_sum_sf(t_prev, t));
                }
            }
            for (; r + 7 < r1; r += 8) {
                const uint8_t *wr = W + (size_t)r * 128u;
                const HVX_Vector *pw = (const HVX_Vector *)wr;
                HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe0, xo0, mask0f), q4_block_dot(pw[1], xe0, xo0, mask0f));
                HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], xe0, xo0, mask0f), q4_block_dot(pw[3], xe0, xo0, mask0f));
                HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], xe0, xo0, mask0f), q4_block_dot(pw[5], xe0, xo0, mask0f));
                HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], xe0, xo0, mask0f), q4_block_dot(pw[7], xe0, xo0, mask0f));
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 4u);
                HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                                  Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
                hvx_store8_sf(Y + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t, Q6_V_vzero()), Q6_V_vzero()));
            }
            for (; r < r1; r++) {
                HVX_Vector d = q4_block_dot(*(const HVX_Vector *)(W + (size_t)r * 128u), xe0, xo0, mask0f);
                HVX_Vector v4 = hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(d, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero());
                const uint16_t *sr = S + (size_t)r * 4u, *br = B + (size_t)r * 4u;
                float acc = 0.0f;
                for (int g = 0; g < 4; g++) {
                    int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v4, g * 4);
                    acc += (bf16_to_f32(sr[g]) * g_sc->xsc[g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx[g];
                }
                Y[r] = acc;
            }
        } else if (K == 512) {
            /* 32-row (8x4) Pure-HVX for sh_down (2048 x 512, 4-bit -> 256B/row, 1x 128B store) */
            float xsc_rep[32] __attribute__((aligned(128))), xsx_rep[32] __attribute__((aligned(128)));
            for (int k = 0; k < 32; k++) { xsc_rep[k] = g_sc->xsc[k & 7]; xsx_rep[k] = g_sc->xsx[k & 7]; }
            HVX_Vector vxsc = *(const HVX_Vector *)xsc_rep, vxsx = *(const HVX_Vector *)xsx_rep;
            HVX_Vector xe0 = xev[0], xo0 = xod[0], xe1 = xev[1], xo1 = xod[1];
            int r = r0;
            for (; r + 31 < r1; r += 32) {
                HVX_Vector q03 = Q6_V_vzero(), p_lo = Q6_V_vzero(), t_prev = Q6_V_vzero();
                HVX_Vector s_hi = Q6_V_vzero(), b_hi = Q6_V_vzero();
                for (int sub = 0; sub < 8; sub++) {
                    int rr = r + sub * 4;
                    const uint8_t *wr = W + (size_t)rr * 256u;
                    if (rr + 24 < r1) hex_l2fetch(wr + 24u * 256u, 1024u, 1024u, 1);
                    if ((sub & 3) == 0 && rr + 32 < r1) {
                        uint32_t rem_r = (uint32_t)(r1 - (rr + 32));
                        uint32_t sb_b = (rem_r < 16u ? rem_r : 16u) * 16u;
                        hex_l2fetch(S + (size_t)(rr + 32) * 8u, sb_b, sb_b, 1);
                        hex_l2fetch(B + (size_t)(rr + 32) * 8u, sb_b, sb_b, 1);
                    }
                    const HVX_Vector *pw = (const HVX_Vector *)wr;
                    HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe0, xo0, mask0f), q4_block_dot(pw[1], xe1, xo1, mask0f));
                    HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], xe0, xo0, mask0f), q4_block_dot(pw[3], xe1, xo1, mask0f));
                    HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], xe0, xo0, mask0f), q4_block_dot(pw[5], xe1, xo1, mask0f));
                    HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], xe0, xo0, mask0f), q4_block_dot(pw[7], xe1, xo1, mask0f));
                    HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                    HVX_Vector s_sf, b_sf;
                    if ((sub & 1) == 0) {
                        hvx_load_64_bf16_as_2sf(S + (size_t)rr * 8u, &s_sf, &s_hi);
                        hvx_load_64_bf16_as_2sf(B + (size_t)rr * 8u, &b_sf, &b_hi);
                    } else {
                        s_sf = s_hi; b_sf = b_hi;
                    }
                    HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                                      Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
                    if ((sub & 1) == 0)     t_prev = t;
                    else if ((sub & 3) == 1) p_lo = hvx_pair_sum_sf(t_prev, t);
                    else if (sub == 3)      q03 = hvx_pair_sum_sf(p_lo, hvx_pair_sum_sf(t_prev, t));
                    else                    *(hvx_u32i *)(Y + r) = hvx_pair_sum_sf(q03, hvx_pair_sum_sf(p_lo, hvx_pair_sum_sf(t_prev, t)));
                }
            }
            for (; r + 3 < r1; r += 4) {
                const uint8_t *wr = W + (size_t)r * 256u;
                const HVX_Vector *pw = (const HVX_Vector *)wr;
                HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe0, xo0, mask0f), q4_block_dot(pw[1], xe1, xo1, mask0f));
                HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], xe0, xo0, mask0f), q4_block_dot(pw[3], xe1, xo1, mask0f));
                HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], xe0, xo0, mask0f), q4_block_dot(pw[5], xe1, xo1, mask0f));
                HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], xe0, xo0, mask0f), q4_block_dot(pw[7], xe1, xo1, mask0f));
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 8u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 8u);
                HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                                  Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
                hvx_store4_sf(Y + r, hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero()));
            }
            for (; r < r1; r++) {
                const HVX_Vector *pw = (const HVX_Vector *)(W + (size_t)r * 256u);
                HVX_Vector s0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe0, xo0, mask0f), q4_block_dot(pw[1], xe1, xo1, mask0f));
                HVX_Vector v8 = hvx_pair_sum_w(hvx_pair_sum_w(s0, Q6_V_vzero()), Q6_V_vzero());
                const uint16_t *sr = S + (size_t)r * 8u, *br = B + (size_t)r * 8u;
                float acc = 0.0f;
                for (int g = 0; g < 8; g++) {
                    int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v8, g * 4);
                    acc += (bf16_to_f32(sr[g]) * g_sc->xsc[g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx[g];
                }
                Y[r] = acc;
            }
        }
    }
}

/* Stage 1: Gate + Up for all n_exp experts (K=2048 = 8 HVX vectors = 32 groups -> 3-stage vdeal(-4)!) */
__attribute__((noinline))
static void exec_moe_gu(int tid) {
    const int n_exp = (int)g_cur_moe.n_exp;
    const int total_rows = n_exp * 2 * Q4_MOE_INTER;
    const int idx0 = (total_rows * tid) / N_HVX_THREADS;
    const int idx1 = (total_rows * (tid + 1)) / N_HVX_THREADS;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector *xev = (const HVX_Vector *)g_sc->xev;
    const HVX_Vector *xod = (const HVX_Vector *)g_sc->xod;
    const HVX_Vector vxsc = *(const HVX_Vector *)g_sc->xsc;
    const HVX_Vector vxsx = *(const HVX_Vector *)g_sc->xsx;

    int idx = idx0;
    for (; idx + 1 < idx1; idx += 2) {
        int e0 = idx >> 10, is_up0 = (idx >> 9) & 1, r0_ = idx & 511;
        int e1 = (idx + 1) >> 10, is_up1 = ((idx + 1) >> 9) & 1, r1_ = (idx + 1) & 511;
        const uint8_t *base0 = (const uint8_t *)(uintptr_t)g_cur_moe.exp_va[e0] + (is_up0 ? Q4_EXPERT_ONE : 0u);
        const uint8_t *base1 = (const uint8_t *)(uintptr_t)g_cur_moe.exp_va[e1] + (is_up1 ? Q4_EXPERT_ONE : 0u);
        const uint8_t *wr0 = base0 + (size_t)r0_ * 1024u;
        const uint8_t *wr1 = base1 + (size_t)r1_ * 1024u;
        if (r0_ + 8 < Q4_MOE_INTER) hex_l2fetch(wr0 + 8192u, 1024u, 1024u, 2);
        if (base1 != base0 && r1_ + 8 < Q4_MOE_INTER) hex_l2fetch(wr1 + 8192u, 1024u, 1024u, 1);
        const HVX_Vector *pw0 = (const HVX_Vector *)wr0;
        const HVX_Vector *pw1 = (const HVX_Vector *)wr1;

        HVX_Vector xe0 = xev[0], xo0 = xod[0], xe1 = xev[1], xo1 = xod[1];
        HVX_Vector s00 = hvx_pair_sum_w(q4_block_dot(pw0[0], xe0, xo0, mask0f), q4_block_dot(pw0[1], xe1, xo1, mask0f));
        HVX_Vector s10 = hvx_pair_sum_w(q4_block_dot(pw1[0], xe0, xo0, mask0f), q4_block_dot(pw1[1], xe1, xo1, mask0f));

        HVX_Vector xe2 = xev[2], xo2 = xod[2], xe3 = xev[3], xo3 = xod[3];
        HVX_Vector s01 = hvx_pair_sum_w(q4_block_dot(pw0[2], xe2, xo2, mask0f), q4_block_dot(pw0[3], xe3, xo3, mask0f));
        HVX_Vector s11 = hvx_pair_sum_w(q4_block_dot(pw1[2], xe2, xo2, mask0f), q4_block_dot(pw1[3], xe3, xo3, mask0f));

        HVX_Vector xe4 = xev[4], xo4 = xod[4], xe5 = xev[5], xo5 = xod[5];
        HVX_Vector s02 = hvx_pair_sum_w(q4_block_dot(pw0[4], xe4, xo4, mask0f), q4_block_dot(pw0[5], xe5, xo5, mask0f));
        HVX_Vector s12 = hvx_pair_sum_w(q4_block_dot(pw1[4], xe4, xo4, mask0f), q4_block_dot(pw1[5], xe5, xo5, mask0f));

        HVX_Vector xe6 = xev[6], xo6 = xod[6], xe7 = xev[7], xo7 = xod[7];
        HVX_Vector s03 = hvx_pair_sum_w(q4_block_dot(pw0[6], xe6, xo6, mask0f), q4_block_dot(pw0[7], xe7, xo7, mask0f));
        HVX_Vector s13 = hvx_pair_sum_w(q4_block_dot(pw1[6], xe6, xo6, mask0f), q4_block_dot(pw1[7], xe7, xo7, mask0f));

        HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(s00, s01), hvx_pair_sum_w(s02, s03)));
        HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(s10, s11), hvx_pair_sum_w(s12, s13)));
        HVX_Vector s0_sf = hvx_load_32_bf16_as_sf((const uint16_t *)(base0 + 524288u) + (size_t)r0_ * 32u);
        HVX_Vector b0_sf = hvx_load_32_bf16_as_sf((const uint16_t *)(base0 + 524288u + 32768u) + (size_t)r0_ * 32u);
        HVX_Vector s1_sf = hvx_load_32_bf16_as_sf((const uint16_t *)(base1 + 524288u) + (size_t)r1_ * 32u);
        HVX_Vector b1_sf = hvx_load_32_bf16_as_sf((const uint16_t *)(base1 + 524288u + 32768u) + (size_t)r1_ * 32u);
        HVX_Vector t0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s0_sf, vxsc)),
                                           Q6_Vsf_vmpy_VsfVsf(b0_sf, vxsx));
        HVX_Vector t1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s1_sf, vxsc)),
                                           Q6_Vsf_vmpy_VsfVsf(b1_sf, vxsx));
        float v0 = hvx_reduce_sf32(t0), v1 = hvx_reduce_sf32(t1);
        if (!is_up0) g_sc->moe_gate[e0][r0_] = v0; else g_sc->moe_up[e0][r0_] = v0;
        if (!is_up1) g_sc->moe_gate[e1][r1_] = v1; else g_sc->moe_up[e1][r1_] = v1;
    }
    for (; idx < idx1; idx++) {
        int e = idx >> 10, is_up = (idx >> 9) & 1, r = idx & 511;
        const uint8_t *base = (const uint8_t *)(uintptr_t)g_cur_moe.exp_va[e] + (is_up ? Q4_EXPERT_ONE : 0u);
        const HVX_Vector *pw = (const HVX_Vector *)(base + (size_t)r * 1024u);
        HVX_Vector s0 = hvx_pair_sum_w(q4_block_dot(pw[0], xev[0], xod[0], mask0f), q4_block_dot(pw[1], xev[1], xod[1], mask0f));
        HVX_Vector s1 = hvx_pair_sum_w(q4_block_dot(pw[2], xev[2], xod[2], mask0f), q4_block_dot(pw[3], xev[3], xod[3], mask0f));
        HVX_Vector s2 = hvx_pair_sum_w(q4_block_dot(pw[4], xev[4], xod[4], mask0f), q4_block_dot(pw[5], xev[5], xod[5], mask0f));
        HVX_Vector s3 = hvx_pair_sum_w(q4_block_dot(pw[6], xev[6], xod[6], mask0f), q4_block_dot(pw[7], xev[7], xod[7], mask0f));
        HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(s0, s1), hvx_pair_sum_w(s2, s3)));
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf((const uint16_t *)(base + 524288u) + (size_t)r * 32u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf((const uint16_t *)(base + 524288u + 32768u) + (size_t)r * 32u);
        HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                          Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
        float val = hvx_reduce_sf32(t);
        if (!is_up) g_sc->moe_gate[e][r] = val; else g_sc->moe_up[e][r] = val;
    }
}

/* Stage 2: Pure-HVX SwiGLU + quantize h[e][512], load-balanced across all 6 HVX threads! */
__attribute__((noinline))
static void exec_moe_silu(int tid) {
    const int n_exp = (int)g_cur_moe.n_exp;
    const int total_pairs = n_exp * 2; /* 2 x 256-elem (4-group) halves per expert -> 16 jobs for 8 experts! */
    const HVX_Vector vsign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half = Q6_V_vsplat_R((int32_t)0x3f000000u);
    const HVX_Vector v_p127 = Q6_V_vsplat_R(127);
    const HVX_Vector v_m127 = Q6_V_vsplat_R(-127);

    for (int job = tid; job < total_pairs; job += N_HVX_THREADS) {
        int e = job >> 1;
        int half = job & 1; /* 0 -> groups 0..3, 1 -> groups 4..7 */
        int g_base = half * 4;
        float rw = g_cur_moe.weights[e];
        const float *fg = g_sc->moe_gate[e] + half * 256;
        const float *fu = g_sc->moe_up[e]   + half * 256;

        HVX_Vector ev[4], od[4];
        for (int k = 0; k < 4; k++) {
            HVX_Vector g0 = *(const HVX_Vector *)(fg + k * 64 + 0);
            HVX_Vector g1 = *(const HVX_Vector *)(fg + k * 64 + 32);
            HVX_Vector u0 = *(const HVX_Vector *)(fu + k * 64 + 0);
            HVX_Vector u1 = *(const HVX_Vector *)(fu + k * 64 + 32);
            HVX_Vector f0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, hvx_fast_sigmoid_sf(g0)), u0);
            HVX_Vector f1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g1, hvx_fast_sigmoid_sf(g1)), u1);

            float sum_x = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(f0, f1));
            float max_a = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vabs_Vsf(f0), Q6_Vsf_vabs_Vsf(f1)));
            float sc  = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
            float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
            g_sc->hsc_w[e][g_base + k] = sc * rw;
            g_sc->hsx_w[e][g_base + k] = sum_x * rw;

            union { float f; int32_t i; } ui; ui.f = inv;
            HVX_Vector vinv = Q6_V_vsplat_R(ui.i);
            HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(f0, vinv);
            HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(f1, vinv);
            HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s0, Q6_V_vor_VV(Q6_V_vand_VV(s0, vsign), v_half)));
            HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s1, Q6_V_vor_VV(Q6_V_vand_VV(s1, vsign), v_half)));
            i0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i0, v_p127), v_m127);
            i1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i1, v_p127), v_m127);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(i1, i0, -4);
            ev[k] = Q6_V_lo_W(eo);
            od[k] = Q6_V_hi_W(eo);
        }
        *(HVX_Vector *)(g_sc->hev[e] + half * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(ev[3], ev[2]), Q6_Vh_vpacke_VwVw(ev[1], ev[0]));
        *(HVX_Vector *)(g_sc->hod[e] + half * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(od[3], od[2]), Q6_Vh_vpacke_VwVw(od[1], od[0]));
    }
}

/* Pure-HVX 6-thread deinterleaved activation quantization for Q4 (and optional linear xq for HC inject) */
__attribute__((noinline))
static void exec_quant_q4(int tid, int also_linear) {
    const int n4 = g_quant_K >> 8; /* chunks of 4 groups = 256 floats = 128B xev + 128B xod */
    const int c0 = (n4 * tid) / N_HVX_THREADS;
    const int c1 = (n4 * (tid + 1)) / N_HVX_THREADS;
    const float *x = g_quant_x;
    for (int c = c0; c < c1; c++) {
        int g0 = c * 4;
        HVX_Vector ev[4], od[4], q0v[4], q1v[4];
        for (int k = 0; k < 4; k++) {
            hvx_quant_group64(x + (g0 + k) * 64, &q0v[k], &q1v[k], &g_sc->xsc[g0 + k], &g_sc->xsx[g0 + k]);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(q1v[k], q0v[k], -4);
            ev[k] = Q6_V_lo_W(eo);
            od[k] = Q6_V_hi_W(eo);
        }
        *(HVX_Vector *)(g_sc->xev + c * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(ev[3], ev[2]), Q6_Vh_vpacke_VwVw(ev[1], ev[0]));
        *(HVX_Vector *)(g_sc->xod + c * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(od[3], od[2]), Q6_Vh_vpacke_VwVw(od[1], od[0]));
        if (also_linear) {
            *(HVX_Vector *)(g_sc->xq + c * 256 +   0) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q1v[1], q0v[1]), Q6_Vh_vpacke_VwVw(q1v[0], q0v[0]));
            *(HVX_Vector *)(g_sc->xq + c * 256 + 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q1v[3], q0v[3]), Q6_Vh_vpacke_VwVw(q1v[2], q0v[2]));
        }
    }
}

/* Fused mHC Stage 1: hc_down (256 x 8192 Q4) + optional hc_inject (4 x 8192 Q8) */
__attribute__((noinline))
static void exec_hc_down(int tid) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector *xev = (const HVX_Vector *)g_sc->xev;
    const HVX_Vector *xod = (const HVX_Vector *)g_sc->xod;
    HVX_Vector vxsc_arr[4], vxsx_arr[4];
    for (int c = 0; c < 4; c++) {
        vxsc_arr[c] = *(const HVX_Vector *)(g_sc->xsc + c * 32);
        vxsx_arr[c] = *(const HVX_Vector *)(g_sc->xsx + c * 32);
    }

    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.down_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.down_s_va;
    const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_hc.down_b_va;
    const int r0 = (256 * tid) / N_HVX_THREADS;
    const int r1 = (256 * (tid + 1)) / N_HVX_THREADS;

    int r = r0;
    for (; r + 1 < r1; r += 2) {
        const uint8_t *w0 = W + (size_t)r * 4096u;
        const uint8_t *w1 = w0 + 4096u;
        if (r + 6 < r1) hex_l2fetch(w0 + 6u * 4096u, 4096u, 4096u, 2);
        const uint16_t *s0 = S + (size_t)r * 128u, *b0 = B + (size_t)r * 128u;
        if (r + 8 < r1) {
            hex_l2fetch(s0 + 8u * 128u, 512u, 512u, 1);
            hex_l2fetch(b0 + 8u * 128u, 512u, 512u, 1);
        }
        const uint16_t *s1 = s0 + 128u, *b1 = b0 + 128u;
        const HVX_Vector *p0 = (const HVX_Vector *)w0, *p1 = (const HVX_Vector *)w1;
        HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
        for (int c = 0; c < 4; c++) {
            const HVX_Vector *xe = xev + c * 8, *xo = xod + c * 8;
            const HVX_Vector *q0 = p0 + c * 8, *q1 = p1 + c * 8;
            HVX_Vector a00 = hvx_pair_sum_w(q4_block_dot(q0[0], xe[0], xo[0], mask0f), q4_block_dot(q0[1], xe[1], xo[1], mask0f));
            HVX_Vector a10 = hvx_pair_sum_w(q4_block_dot(q1[0], xe[0], xo[0], mask0f), q4_block_dot(q1[1], xe[1], xo[1], mask0f));
            HVX_Vector a01 = hvx_pair_sum_w(q4_block_dot(q0[2], xe[2], xo[2], mask0f), q4_block_dot(q0[3], xe[3], xo[3], mask0f));
            HVX_Vector a11 = hvx_pair_sum_w(q4_block_dot(q1[2], xe[2], xo[2], mask0f), q4_block_dot(q1[3], xe[3], xo[3], mask0f));
            HVX_Vector a02 = hvx_pair_sum_w(q4_block_dot(q0[4], xe[4], xo[4], mask0f), q4_block_dot(q0[5], xe[5], xo[5], mask0f));
            HVX_Vector a12 = hvx_pair_sum_w(q4_block_dot(q1[4], xe[4], xo[4], mask0f), q4_block_dot(q1[5], xe[5], xo[5], mask0f));
            HVX_Vector a03 = hvx_pair_sum_w(q4_block_dot(q0[6], xe[6], xo[6], mask0f), q4_block_dot(q0[7], xe[7], xo[7], mask0f));
            HVX_Vector a13 = hvx_pair_sum_w(q4_block_dot(q1[6], xe[6], xo[6], mask0f), q4_block_dot(q1[7], xe[7], xo[7], mask0f));
            HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a00, a01), hvx_pair_sum_w(a02, a03)));
            HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a10, a11), hvx_pair_sum_w(a12, a13)));
            HVX_Vector s0_sf = hvx_load_32_bf16_as_sf(s0 + c * 32), b0_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
            HVX_Vector s1_sf = hvx_load_32_bf16_as_sf(s1 + c * 32), b1_sf = hvx_load_32_bf16_as_sf(b1 + c * 32);
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s0_sf, vxsc_arr[c])),
                                                               Q6_Vsf_vmpy_VsfVsf(b0_sf, vxsx_arr[c])));
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s1_sf, vxsc_arr[c])),
                                                               Q6_Vsf_vmpy_VsfVsf(b1_sf, vxsx_arr[c])));
        }
        g_sc->hc_z[r]     = hvx_reduce_sf32(acc0);
        g_sc->hc_z[r + 1] = hvx_reduce_sf32(acc1);
    }
    for (; r < r1; r++) {
        const HVX_Vector *p0 = (const HVX_Vector *)(W + (size_t)r * 4096u);
        const uint16_t *s0 = S + (size_t)r * 128u, *b0 = B + (size_t)r * 128u;
        HVX_Vector acc0 = Q6_V_vzero();
        for (int c = 0; c < 4; c++) {
            const HVX_Vector *xe = xev + c * 8, *xo = xod + c * 8, *q0 = p0 + c * 8;
            HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(q0[0], xe[0], xo[0], mask0f), q4_block_dot(q0[1], xe[1], xo[1], mask0f));
            HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(q0[2], xe[2], xo[2], mask0f), q4_block_dot(q0[3], xe[3], xo[3], mask0f));
            HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(q0[4], xe[4], xo[4], mask0f), q4_block_dot(q0[5], xe[5], xo[5], mask0f));
            HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(q0[6], xe[6], xo[6], mask0f), q4_block_dot(q0[7], xe[7], xo[7], mask0f));
            HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
            HVX_Vector s0_sf = hvx_load_32_bf16_as_sf(s0 + c * 32), b0_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s0_sf, vxsc_arr[c])),
                                                               Q6_Vsf_vmpy_VsfVsf(b0_sf, vxsx_arr[c])));
        }
        g_sc->hc_z[r] = hvx_reduce_sf32(acc0);
    }

    /* Threads 0..3 also compute the 4 rows of hc_inject (4 x 8192 Q8 g64) in parallel! */
    if (g_cur_hc.inj_w_va && tid < 4) {
        const HVX_Vector *pw = (const HVX_Vector *)((const uint8_t *)(uintptr_t)g_cur_hc.inj_w_va + (size_t)tid * 8192u);
        const HVX_Vector *px = (const HVX_Vector *)g_sc->xq;
        const uint16_t *si = (const uint16_t *)(uintptr_t)g_cur_hc.inj_s_va + (size_t)tid * 128u;
        const uint16_t *bi = (const uint16_t *)(uintptr_t)g_cur_hc.inj_b_va + (size_t)tid * 128u;
        HVX_Vector acc = Q6_V_vzero();
        for (int c = 0; c < 4; c++) {
            HVX_Vector vdot = q8_reduce_32groups(pw + c * 16, px + c * 16);
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(vdot);
            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(si + c * 32);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(bi + c * 32);
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc_arr[c])),
                                                             Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx_arr[c])));
        }
        float raw_inj = hvx_reduce_sf32(acc);
        float *Y_inj = (float *)(g_io_base + g_cur_hc.y_off + Q4_D * 4u);
        Y_inj[tid] = 2.0f * fast_sigmoid(raw_inj * 0.25f);
    }
}

/* Fused mHC Stage 2: hc_up (8192 x 256 Q4) -> VTCM hc_mv[8192] */
__attribute__((noinline))
static void exec_hc_up(int tid) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.up_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.up_s_va;
    const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_hc.up_b_va;
    float *Y = g_sc->hc_mv;

    float xsc_rep[32] __attribute__((aligned(128))), xsx_rep[32] __attribute__((aligned(128)));
    for (int k = 0; k < 32; k++) { xsc_rep[k] = g_sc->xsc[k & 3]; xsx_rep[k] = g_sc->xsx[k & 3]; }
    HVX_Vector vxsc = *(const HVX_Vector *)xsc_rep, vxsx = *(const HVX_Vector *)xsx_rep;
    HVX_Vector xe0 = *(const HVX_Vector *)g_sc->xev, xo0 = *(const HVX_Vector *)g_sc->xod;

    int r0, r1;
    hvx_split_rows32(8192, tid, &r0, &r1);
    int r = r0;
    for (; r + 31 < r1; r += 32) {
        if (r + 64 < r1) {
            uint32_t rem_r = (uint32_t)(r1 - (r + 64));
            uint32_t sb_b = (rem_r < 32u ? rem_r : 32u) * 8u;
            hex_l2fetch(S + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
            hex_l2fetch(B + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
        }
        HVX_Vector p_lo = Q6_V_vzero(), t_prev = Q6_V_vzero();
        HVX_Vector s_hi = Q6_V_vzero(), b_hi = Q6_V_vzero();
        for (int sub = 0; sub < 4; sub++) {
            int rr = r + sub * 8;
            const uint8_t *wr = W + (size_t)rr * 128u;
            if (rr + 48 < r1) hex_l2fetch(wr + 48u * 128u, 1024u, 1024u, 1);
            const HVX_Vector *pw = (const HVX_Vector *)wr;
            HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe0, xo0, mask0f), q4_block_dot(pw[1], xe0, xo0, mask0f));
            HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], xe0, xo0, mask0f), q4_block_dot(pw[3], xe0, xo0, mask0f));
            HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], xe0, xo0, mask0f), q4_block_dot(pw[5], xe0, xo0, mask0f));
            HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], xe0, xo0, mask0f), q4_block_dot(pw[7], xe0, xo0, mask0f));
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
            HVX_Vector s_sf, b_sf;
            if ((sub & 1) == 0) {
                hvx_load_64_bf16_as_2sf(S + (size_t)rr * 4u, &s_sf, &s_hi);
                hvx_load_64_bf16_as_2sf(B + (size_t)rr * 4u, &b_sf, &b_hi);
            } else {
                s_sf = s_hi; b_sf = b_hi;
            }
            HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                              Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
            if ((sub & 1) == 0) t_prev = t;
            else if (sub == 1)  p_lo = hvx_pair_sum_sf(t_prev, t);
            else                *(HVX_Vector *)(Y + r) = hvx_pair_sum_sf(p_lo, hvx_pair_sum_sf(t_prev, t));
        }
    }
    for (; r + 7 < r1; r += 8) {
        const uint8_t *wr = W + (size_t)r * 128u;
        const HVX_Vector *pw = (const HVX_Vector *)wr;
        HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe0, xo0, mask0f), q4_block_dot(pw[1], xe0, xo0, mask0f));
        HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], xe0, xo0, mask0f), q4_block_dot(pw[3], xe0, xo0, mask0f));
        HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], xe0, xo0, mask0f), q4_block_dot(pw[5], xe0, xo0, mask0f));
        HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], xe0, xo0, mask0f), q4_block_dot(pw[7], xe0, xo0, mask0f));
        HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 4u);
        HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                          Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
        hvx_store8_sf(Y + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t, Q6_V_vzero()), Q6_V_vzero()));
    }
    for (; r < r1; r++) {
        HVX_Vector d = q4_block_dot(*(const HVX_Vector *)(W + (size_t)r * 128u), xe0, xo0, mask0f);
        HVX_Vector v4 = hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(d, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero());
        const uint16_t *sr = S + (size_t)r * 4u, *br = B + (size_t)r * 4u;
        float acc = 0.0f;
        for (int g = 0; g < 4; g++) {
            int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v4, g * 4);
            acc += (bf16_to_f32(sr[g]) * g_sc->xsc[g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx[g];
        }
        Y[r] = acc;
    }
}

/* Fused mHC Stage 3: Pure-HVX x_in[d] = 0.25 * sum_{s=0..3} sigmoid(mv[s*2048+d]) * Hn[s*2048+d] */
__attribute__((noinline))
static void exec_hc_collapse(int tid) {
    const float *Hn = (const float *)(g_io_base + g_cur_hc.x_off);
    const float *mv = g_sc->hc_mv;
    float *Y = (float *)(g_io_base + g_cur_hc.y_off);
    const int nvec = Q4_D >> 5; /* 64 HVX vectors of 32 floats */
    const int v0 = (nvec * tid) / N_HVX_THREADS;
    const int v1 = (nvec * (tid + 1)) / N_HVX_THREADS;
    const HVX_Vector v_q = Q6_V_vsplat_R((int32_t)0x3e800000u); /* 0.25f */
    for (int v = v0; v < v1; v++) {
        int d = v << 5;
        HVX_Vector acc = Q6_Vsf_vmpy_VsfVsf(hvx_fast_sigmoid_sf(*(const HVX_Vector *)(mv + d)),
                                            *(const HVX_Vector *)(Hn + d));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(hvx_fast_sigmoid_sf(*(const HVX_Vector *)(mv + Q4_D + d)),
                                                         *(const HVX_Vector *)(Hn + Q4_D + d)));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(hvx_fast_sigmoid_sf(*(const HVX_Vector *)(mv + 2 * Q4_D + d)),
                                                         *(const HVX_Vector *)(Hn + 2 * Q4_D + d)));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(hvx_fast_sigmoid_sf(*(const HVX_Vector *)(mv + 3 * Q4_D + d)),
                                                         *(const HVX_Vector *)(Hn + 3 * Q4_D + d)));
        *(HVX_Vector *)(Y + d) = Q6_Vsf_vmpy_VsfVsf(acc, v_q);
    }
}

/* Stage 3: Down projection across all n_exp experts (K=512 = 8 groups/expert).
 * Sequential 1-expert-at-a-time 4-row Pure-HVX streaming into a 1.4 KB L1 accumulator!
 * Eliminates 72-way scatter DDR thrashing and scalar scale/bias gathers. */
__attribute__((noinline))
static void exec_moe_down(int tid) {
    const int n_exp = (int)g_cur_moe.n_exp;
    int r0, r1;
    hvx_split_rows32(Q4_D, tid, &r0, &r1);
    const int nrows = r1 - r0;
    float *Y = (float *)(g_io_base + g_cur_moe.y_off);
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);

    float y_acc[Q4_MOE_DOWN_MAX_ROWS] __attribute__((aligned(64)));
    if (g_cur_moe.accumulate) {
        for (int i = 0; i < nrows; i++) y_acc[i] = Y[r0 + i];
    } else {
        for (int i = 0; i < nrows; i++) y_acc[i] = 0.0f;
    }

    for (int e = 0; e < n_exp; e++) {
        const uint8_t  *base = (const uint8_t *)(uintptr_t)g_cur_moe.exp_va[e] + 2u * Q4_EXPERT_ONE;
        const uint16_t *S    = (const uint16_t *)(base + 524288u);
        const uint16_t *B    = (const uint16_t *)(base + 524288u + 32768u);

        float xsc_rep[32] __attribute__((aligned(128))), xsx_rep[32] __attribute__((aligned(128)));
        for (int k = 0; k < 32; k++) { xsc_rep[k] = g_sc->hsc_w[e][k & 7]; xsx_rep[k] = g_sc->hsx_w[e][k & 7]; }
        HVX_Vector vxsc = *(const HVX_Vector *)xsc_rep, vxsx = *(const HVX_Vector *)xsx_rep;
        const HVX_Vector *he = (const HVX_Vector *)g_sc->hev[e];
        const HVX_Vector *ho = (const HVX_Vector *)g_sc->hod[e];
        HVX_Vector he0 = he[0], ho0 = ho[0], he1 = he[1], ho1 = ho[1];

        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t *wr = base + (size_t)r * 256u;
            if (r + 8 < r1) hex_l2fetch(wr + 8u * 256u, 1024u, 1024u, 1);
            const HVX_Vector *pw = (const HVX_Vector *)wr;
            HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], he0, ho0, mask0f), q4_block_dot(pw[1], he1, ho1, mask0f));
            HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], he0, ho0, mask0f), q4_block_dot(pw[3], he1, ho1, mask0f));
            HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], he0, ho0, mask0f), q4_block_dot(pw[5], he1, ho1, mask0f));
            HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], he0, ho0, mask0f), q4_block_dot(pw[7], he1, ho1, mask0f));
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 8u);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 8u);
            HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                              Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
            HVX_Vector p4 = hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero());
            float out4[32] __attribute__((aligned(128)));
            *(HVX_Vector *)out4 = p4;
            int idx = r - r0;
            y_acc[idx + 0] += out4[0];
            y_acc[idx + 1] += out4[1];
            y_acc[idx + 2] += out4[2];
            y_acc[idx + 3] += out4[3];
        }
        for (; r < r1; r++) {
            const HVX_Vector *pw = (const HVX_Vector *)(base + (size_t)r * 256u);
            HVX_Vector s0 = hvx_pair_sum_w(q4_block_dot(pw[0], he0, ho0, mask0f), q4_block_dot(pw[1], he1, ho1, mask0f));
            HVX_Vector v8 = hvx_pair_sum_w(hvx_pair_sum_w(s0, Q6_V_vzero()), Q6_V_vzero());
            const uint16_t *sr = S + (size_t)r * 8u, *br = B + (size_t)r * 8u;
            float acc = 0.0f;
            for (int g = 0; g < 8; g++) {
                int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v8, g * 4);
                acc += (bf16_to_f32(sr[g]) * g_sc->hsc_w[e][g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->hsx_w[e][g];
            }
            y_acc[r - r0] += acc;
        }
    }

    for (int i = 0; i < nrows; i++) Y[r0 + i] = y_acc[i];
}

/* Pure-HVX 6-thread deinterleaved activation quantization for Batched Q4 GEMM (B=2..4) */
__attribute__((noinline))
static void exec_quant_q4_batch(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int B = (int)g_cur_gemv.batch;
    const int n4 = K >> 8; /* chunks of 4 groups = 256 floats */
    const int total = B * n4;
    const int j0 = (total * tid) / N_HVX_THREADS;
    const int j1 = (total * (tid + 1)) / N_HVX_THREADS;
    const float *x_all = g_quant_x_b_override ? g_quant_x_b_override : (const float *)(g_io_base + g_cur_gemv.x_off);
    for (int j = j0; j < j1; j++) {
        int b = j / n4;
        int c = j % n4;
        int g0 = c * 4;
        const float *xb = x_all + (size_t)b * (size_t)K;
        HVX_Vector ev[4], od[4];
        for (int k = 0; k < 4; k++) {
            HVX_Vector q0, q1;
            hvx_quant_group64(xb + (g0 + k) * 64, &q0, &q1, &g_sc->xsc_b[b][g0 + k], &g_sc->xsx_b[b][g0 + k]);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(q1, q0, -4);
            ev[k] = Q6_V_lo_W(eo);
            od[k] = Q6_V_hi_W(eo);
        }
        *(HVX_Vector *)(g_sc->xev_b[b] + c * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(ev[3], ev[2]), Q6_Vh_vpacke_VwVw(ev[1], ev[0]));
        *(HVX_Vector *)(g_sc->xod_b[b] + c * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(od[3], od[2]), Q6_Vh_vpacke_VwVw(od[1], od[0]));
    }
}

/* ---------------- Kernel 5: Pure-HVX Batched Q4 g64 GEMM (User DMA VTCM Streaming + Zero-Spill B=2/3/4!) ---------------- */
static inline void q4_gemm_row_b2(const HVX_Vector *p0, const uint16_t *s0, const uint16_t *b0,
                                  int nchunks, HVX_Vector mask0f,
                                  const HVX_Vector *xe0_base, const HVX_Vector *xo0_base,
                                  const HVX_Vector *xe1_base, const HVX_Vector *xo1_base,
                                  float *y0_out, float *y1_out) {
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
    for (int c = 0; c < nchunks; c++) {
        const HVX_Vector *q0  = p0 + c * 8;
        const HVX_Vector *xe0 = xe0_base + c * 8, *xo0 = xo0_base + c * 8;
        const HVX_Vector *xe1 = xe1_base + c * 8, *xo1 = xo1_base + c * 8;

        HVX_Vector wp0 = q0[0], wp1 = q0[1];
        HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[0]), h0, xo0[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[1]), h1, xo0[1]));
        HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[0]), h0, xo1[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[1]), h1, xo1[1]));
        wp0 = q0[2]; wp1 = q0[3];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[2]), h0, xo0[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[3]), h1, xo0[3])));
        HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[2]), h0, xo1[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[3]), h1, xo1[3])));

        wp0 = q0[4]; wp1 = q0[5];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[4]), h0, xo0[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[5]), h1, xo0[5]));
        HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[4]), h0, xo1[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[5]), h1, xo1[5]));
        wp0 = q0[6]; wp1 = q0[7];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[6]), h0, xo0[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[7]), h1, xo0[7])))));
        HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[6]), h0, xo1[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[7]), h1, xo1[7])))));

        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
        acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[0] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[0] + c * 32))));
        acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[1] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[1] + c * 32))));
    }
    *y0_out = hvx_reduce_sf32(acc0);
    *y1_out = hvx_reduce_sf32(acc1);
}

__attribute__((noinline))
static void exec_q4_gemm_b2(int tid, int r0, int r1, int M, int K,
                            const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float *Y) {
    const int ng = K >> 6;
    const int K_half = K >> 1;
    const int nchunks = K >> 11;
    const int w_pf = (K <= 2048) ? 12 : 6;
    const uint32_t sb_bytes = (uint32_t)(ng * 2 * 4);
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector *xe0_base = (const HVX_Vector *)g_sc->xev_b[0];
    const HVX_Vector *xo0_base = (const HVX_Vector *)g_sc->xod_b[0];
    const HVX_Vector *xe1_base = (const HVX_Vector *)g_sc->xev_b[1];
    const HVX_Vector *xo1_base = (const HVX_Vector *)g_sc->xod_b[1];

    (void)tid;
    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * (size_t)K_half;
        if (r + w_pf < r1) hex_l2fetch(w0 + (size_t)w_pf * (size_t)K_half, (uint32_t)K_half, (uint32_t)K_half, 1);
        const uint16_t *s0 = S + (size_t)r * (size_t)ng;
        const uint16_t *b0 = Bptr + (size_t)r * (size_t)ng;
        if (((r - r0) & 3) == 0 && r + 16 < r1) {
            hex_l2fetch(s0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
            hex_l2fetch(b0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
        }
        q4_gemm_row_b2((const HVX_Vector *)w0, s0, b0, nchunks, mask0f,
                       xe0_base, xo0_base, xe1_base, xo1_base,
                       &Y[(size_t)r], &Y[(size_t)M + (size_t)r]);
    }
}

static inline void q4_gemm_row_b3(const HVX_Vector *p0, const uint16_t *s0, const uint16_t *b0,
                                  int nchunks, HVX_Vector mask0f,
                                  float *y0_out, float *y1_out, float *y2_out) {
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero();
    for (int c = 0; c < nchunks; c++) {
        const HVX_Vector *q0  = p0 + c * 8;
        const HVX_Vector *xe0 = (const HVX_Vector *)g_sc->xev_b[0] + c * 8, *xo0 = (const HVX_Vector *)g_sc->xod_b[0] + c * 8;
        const HVX_Vector *xe1 = (const HVX_Vector *)g_sc->xev_b[1] + c * 8, *xo1 = (const HVX_Vector *)g_sc->xod_b[1] + c * 8;
        const HVX_Vector *xe2 = (const HVX_Vector *)g_sc->xev_b[2] + c * 8, *xo2 = (const HVX_Vector *)g_sc->xod_b[2] + c * 8;

        HVX_Vector wp0 = q0[0], wp1 = q0[1];
        HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[0]), h0, xo0[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[1]), h1, xo0[1]));
        HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[0]), h0, xo1[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[1]), h1, xo1[1]));
        HVX_Vector a20 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[0]), h0, xo2[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[1]), h1, xo2[1]));

        wp0 = q0[2]; wp1 = q0[3];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[2]), h0, xo0[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[3]), h1, xo0[3])));
        HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[2]), h0, xo1[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[3]), h1, xo1[3])));
        HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[2]), h0, xo2[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[3]), h1, xo2[3])));

        wp0 = q0[4]; wp1 = q0[5];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[4]), h0, xo0[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[5]), h1, xo0[5]));
        HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[4]), h0, xo1[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[5]), h1, xo1[5]));
        HVX_Vector a22 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[4]), h0, xo2[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[5]), h1, xo2[5]));

        wp0 = q0[6]; wp1 = q0[7];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[6]), h0, xo0[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[7]), h1, xo0[7])))));
        HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[6]), h0, xo1[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[7]), h1, xo1[7])))));
        HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[6]), h0, xo2[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[7]), h1, xo2[7])))));

        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
        acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[0] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[0] + c * 32))));
        acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[1] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[1] + c * 32))));
        acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[2] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[2] + c * 32))));
    }
    *y0_out = hvx_reduce_sf32(acc0);
    *y1_out = hvx_reduce_sf32(acc1);
    *y2_out = hvx_reduce_sf32(acc2);
}

__attribute__((noinline))
static void exec_q4_gemm_b3(int tid, int r0, int r1, int M, int K,
                            const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float *Y) {
    const int ng = K >> 6;
    const int K_half = K >> 1;
    const int nchunks = K >> 11;
    const int w_pf = (K <= 2048) ? 12 : 6;
    const uint32_t sb_bytes = (uint32_t)(ng * 2 * 4);
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);

    (void)tid;
    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * (size_t)K_half;
        if (r + w_pf < r1) hex_l2fetch(w0 + (size_t)w_pf * (size_t)K_half, (uint32_t)K_half, (uint32_t)K_half, 1);
        const uint16_t *s0 = S + (size_t)r * (size_t)ng;
        const uint16_t *b0 = Bptr + (size_t)r * (size_t)ng;
        if (((r - r0) & 3) == 0 && r + 16 < r1) {
            hex_l2fetch(s0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
            hex_l2fetch(b0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
        }
        q4_gemm_row_b3((const HVX_Vector *)w0, s0, b0, nchunks, mask0f,
                       &Y[(size_t)r], &Y[(size_t)M + (size_t)r], &Y[(size_t)2 * (size_t)M + (size_t)r]);
    }
}

static inline void q4_gemm_row_b4(const HVX_Vector *p0, const uint16_t *s0, const uint16_t *b0,
                                  int nchunks, HVX_Vector mask0f,
                                  float *y0_out, float *y1_out, float *y2_out, float *y3_out) {
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    for (int c = 0; c < nchunks; c++) {
        const HVX_Vector *q0  = p0 + c * 8;
        const HVX_Vector *xe0 = (const HVX_Vector *)g_sc->xev_b[0] + c * 8, *xo0 = (const HVX_Vector *)g_sc->xod_b[0] + c * 8;
        const HVX_Vector *xe1 = (const HVX_Vector *)g_sc->xev_b[1] + c * 8, *xo1 = (const HVX_Vector *)g_sc->xod_b[1] + c * 8;
        const HVX_Vector *xe2 = (const HVX_Vector *)g_sc->xev_b[2] + c * 8, *xo2 = (const HVX_Vector *)g_sc->xod_b[2] + c * 8;
        const HVX_Vector *xe3 = (const HVX_Vector *)g_sc->xev_b[3] + c * 8, *xo3 = (const HVX_Vector *)g_sc->xod_b[3] + c * 8;

        HVX_Vector wp0 = q0[0], wp1 = q0[1];
        HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[0]), h0, xo0[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[1]), h1, xo0[1]));
        HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[0]), h0, xo1[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[1]), h1, xo1[1]));
        HVX_Vector a20 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[0]), h0, xo2[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[1]), h1, xo2[1]));
        HVX_Vector a30 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3[0]), h0, xo3[0]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3[1]), h1, xo3[1]));

        wp0 = q0[2]; wp1 = q0[3];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[2]), h0, xo0[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[3]), h1, xo0[3])));
        HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[2]), h0, xo1[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[3]), h1, xo1[3])));
        HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[2]), h0, xo2[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[3]), h1, xo2[3])));
        HVX_Vector p3_lo = hvx_pair_sum_w(a30, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3[2]), h0, xo3[2]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3[3]), h1, xo3[3])));

        wp0 = q0[4]; wp1 = q0[5];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[4]), h0, xo0[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[5]), h1, xo0[5]));
        HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[4]), h0, xo1[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[5]), h1, xo1[5]));
        HVX_Vector a22 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[4]), h0, xo2[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[5]), h1, xo2[5]));
        HVX_Vector a32 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3[4]), h0, xo3[4]),
                                        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3[5]), h1, xo3[5]));

        wp0 = q0[6]; wp1 = q0[7];
        l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
        l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
        HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[6]), h0, xo0[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[7]), h1, xo0[7])))));
        HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[6]), h0, xo1[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[7]), h1, xo1[7])))));
        HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[6]), h0, xo2[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[7]), h1, xo2[7])))));
        HVX_Vector d3_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p3_lo, hvx_pair_sum_w(a32, hvx_pair_sum_w(
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3[6]), h0, xo3[6]),
            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3[7]), h1, xo3[7])))));

        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
        acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[0] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[0] + c * 32))));
        acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[1] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[1] + c * 32))));
        acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[2] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[2] + c * 32))));
        acc3 = Q6_Vsf_vadd_VsfVsf(acc3, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d3_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[3] + c * 32))),
                                                           Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[3] + c * 32))));
    }
    *y0_out = hvx_reduce_sf32(acc0);
    *y1_out = hvx_reduce_sf32(acc1);
    *y2_out = hvx_reduce_sf32(acc2);
    *y3_out = hvx_reduce_sf32(acc3);
}

__attribute__((noinline))
static void exec_q4_gemm_b4(int tid, int r0, int r1, int M, int K,
                            const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float *Y) {
    const int ng = K >> 6;
    const int K_half = K >> 1;
    const int nchunks = K >> 11;
    const int w_pf = (K <= 2048) ? 12 : 6;
    const uint32_t sb_bytes = (uint32_t)(ng * 2 * 4);
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);

    (void)tid;
    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * (size_t)K_half;
        if (r + w_pf < r1) hex_l2fetch(w0 + (size_t)w_pf * (size_t)K_half, (uint32_t)K_half, (uint32_t)K_half, 1);
        const uint16_t *s0 = S + (size_t)r * (size_t)ng;
        const uint16_t *b0 = Bptr + (size_t)r * (size_t)ng;
        if (((r - r0) & 3) == 0 && r + 16 < r1) {
            hex_l2fetch(s0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
            hex_l2fetch(b0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
        }
        q4_gemm_row_b4((const HVX_Vector *)w0, s0, b0, nchunks, mask0f,
                       &Y[(size_t)r], &Y[(size_t)M + (size_t)r],
                       &Y[(size_t)2 * (size_t)M + (size_t)r], &Y[(size_t)3 * (size_t)M + (size_t)r]);
    }
}

__attribute__((noinline))
static void exec_q4_gemm_gen(int r0, int r1, int M, int K, int B,
                             const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float *Y) {
    const int ng = K >> 6;
    const int K_half = K >> 1;
    const int nchunks = K >> 11;
    const int w_pf = (K <= 2048) ? 12 : 6;
    const uint32_t sb_bytes = (uint32_t)(ng * 2 * 4);
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);

    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * (size_t)K_half;
        if (r + w_pf < r1) hex_l2fetch(w0 + (size_t)w_pf * (size_t)K_half, (uint32_t)K_half, (uint32_t)K_half, 1);
        const uint16_t *s0 = S + (size_t)r * (size_t)ng;
        const uint16_t *b0 = Bptr + (size_t)r * (size_t)ng;
        if (((r - r0) & 3) == 0 && r + 16 < r1) {
            hex_l2fetch(s0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
            hex_l2fetch(b0 + 16u * (size_t)ng, sb_bytes, sb_bytes, 1);
        }
        const HVX_Vector *p0 = (const HVX_Vector *)w0;

        for (int b = 0; b < B; b++) {
            HVX_Vector acc = Q6_V_vzero();
            const HVX_Vector *xe_b = (const HVX_Vector *)g_sc->xev_b[b];
            const HVX_Vector *xo_b = (const HVX_Vector *)g_sc->xod_b[b];
            for (int c = 0; c < nchunks; c++) {
                const HVX_Vector *q0 = p0 + c * 8;
                const HVX_Vector *xe = xe_b + c * 8, *xo = xo_b + c * 8;
                HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(q0[0], xe[0], xo[0], mask0f), q4_block_dot(q0[1], xe[1], xo[1], mask0f));
                HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(q0[2], xe[2], xo[2], mask0f), q4_block_dot(q0[3], xe[3], xo[3], mask0f));
                HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(q0[4], xe[4], xo[4], mask0f), q4_block_dot(q0[5], xe[5], xo[5], mask0f));
                HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(q0[6], xe[6], xo[6], mask0f), q4_block_dot(q0[7], xe[7], xo[7], mask0f));
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[b] + c * 32))),
                                                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[b] + c * 32))));
            }
            Y[(size_t)b * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc);
        }
    }
}

__attribute__((noinline))
static void exec_q4_gemm(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int B = (int)g_cur_gemv.batch;

    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        float *Y = g_q4_gemm_y_override ? g_q4_gemm_y_override : (float *)(g_io_base + g_cur_gemv.mats[m].y_off);
        int r0, r1;
        if ((K == 256 || K == 512) && (M & 31) == 0) {
            hvx_split_rows32(M, tid, &r0, &r1);
        } else {
            r0 = (M * tid) / N_HVX_THREADS;
            r1 = (M * (tid + 1)) / N_HVX_THREADS;
        }

        if (B == 2) exec_q4_gemm_b2(tid, r0, r1, M, K, W, S, Bptr, Y);
        else if (B == 3) exec_q4_gemm_b3(tid, r0, r1, M, K, W, S, Bptr, Y);
        else if (B == 4) exec_q4_gemm_b4(tid, r0, r1, M, K, W, S, Bptr, Y);
        else exec_q4_gemm_gen(r0, r1, M, K, B, W, S, Bptr, Y);
    }
}

/* ---------------- F2b-1: Large-Batch VTCM Q4 g64 GEMM (B=1..64, K=256/512/2048+, 0 HVX Spills!) ---------------- */
static inline HVX_Vector q4_unpacked_dot(HVX_Vector lo, HVX_Vector hi, HVX_Vector xe, HVX_Vector xo) {
    return Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(lo, xe), hi, xo);
}

__attribute__((noinline))
static void quant_q4_chunk4(const float *xb, int g0, int8_t *dst_ev, int8_t *dst_od, float *dst_sc, float *dst_sx) {
    HVX_Vector q0, q1;
    hvx_quant_group64(xb + (g0 + 0) * 64, &q0, &q1, &dst_sc[g0 + 0], &dst_sx[g0 + 0]);
    HVX_VectorPair eo0 = Q6_W_vdeal_VVR(q1, q0, -4);
    HVX_Vector e0 = Q6_V_lo_W(eo0), o0 = Q6_V_hi_W(eo0);
    hvx_quant_group64(xb + (g0 + 1) * 64, &q0, &q1, &dst_sc[g0 + 1], &dst_sx[g0 + 1]);
    HVX_VectorPair eo1 = Q6_W_vdeal_VVR(q1, q0, -4);
    HVX_Vector pe01 = Q6_Vh_vpacke_VwVw(Q6_V_lo_W(eo1), e0);
    HVX_Vector po01 = Q6_Vh_vpacke_VwVw(Q6_V_hi_W(eo1), o0);

    hvx_quant_group64(xb + (g0 + 2) * 64, &q0, &q1, &dst_sc[g0 + 2], &dst_sx[g0 + 2]);
    HVX_VectorPair eo2 = Q6_W_vdeal_VVR(q1, q0, -4);
    HVX_Vector e2 = Q6_V_lo_W(eo2), o2 = Q6_V_hi_W(eo2);
    hvx_quant_group64(xb + (g0 + 3) * 64, &q0, &q1, &dst_sc[g0 + 3], &dst_sx[g0 + 3]);
    HVX_VectorPair eo3 = Q6_W_vdeal_VVR(q1, q0, -4);
    HVX_Vector pe23 = Q6_Vh_vpacke_VwVw(Q6_V_lo_W(eo3), e2);
    HVX_Vector po23 = Q6_Vh_vpacke_VwVw(Q6_V_hi_W(eo3), o2);

    *(HVX_Vector *)dst_ev = Q6_Vb_vpacke_VhVh(pe23, pe01);
    *(HVX_Vector *)dst_od = Q6_Vb_vpacke_VhVh(po23, po01);
}

__attribute__((noinline))
static void exec_quant_q4_large(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int B = (int)g_cur_gemv.batch;
    const int n4 = K >> 8; /* 1 for K=256, 2 for K=512, 8/16/32 for K=2048/4096/8192 */
    const float *x_all = (const float *)(g_io_base + g_cur_gemv.x_off);

    if (K <= 512) {
        /* Split by token b so each thread owns full xsc_l[b]/xsx_l[b] and replicates for 4/8-row SIMD! */
        const int b0 = (B * tid) / N_HVX_THREADS;
        const int b1 = (B * (tid + 1)) / N_HVX_THREADS;
        for (int b = b0; b < b1; b++) {
            const float *xb = x_all + (size_t)b * (size_t)K;
            for (int c = 0; c < n4; c++) {
                quant_q4_chunk4(xb, c * 4, g_sc->xev_l[b] + c * 128, g_sc->xod_l[b] + c * 128,
                                g_sc->xsc_l[b], g_sc->xsx_l[b]);
            }
            if (K == 256) {
                for (int k = 4; k < 32; k++) {
                    g_sc->xsc_l[b][k] = g_sc->xsc_l[b][k & 3];
                    g_sc->xsx_l[b][k] = g_sc->xsx_l[b][k & 3];
                }
            } else if (K == 512) {
                for (int k = 8; k < 32; k++) {
                    g_sc->xsc_l[b][k] = g_sc->xsc_l[b][k & 7];
                    g_sc->xsx_l[b][k] = g_sc->xsx_l[b][k & 7];
                }
            }
        }
        return;
    }

    const int total = B * n4;
    const int j0 = (total * tid) / N_HVX_THREADS;
    const int j1 = (total * (tid + 1)) / N_HVX_THREADS;
    for (int j = j0; j < j1; j++) {
        int b = j / n4;
        int c = j % n4;
        const float *xb = x_all + (size_t)b * (size_t)K;
        quant_q4_chunk4(xb, c * 4, g_sc->xev_l[b] + c * 128, g_sc->xod_l[b] + c * 128,
                        g_sc->xsc_l[b], g_sc->xsx_l[b]);
    }
    const int ng = K >> 6;
    const int pad_ng = (ng + 31) & ~31;
    if (pad_ng > ng) {
        const int b0 = (B * tid) / N_HVX_THREADS;
        const int b1 = (B * (tid + 1)) / N_HVX_THREADS;
        for (int b = b0; b < b1; b++) {
            for (int g = ng; g < pad_ng; g++) {
                g_sc->xsc_l[b][g] = 0.0f;
                g_sc->xsx_l[b][g] = 0.0f;
            }
        }
    }
}

__attribute__((noinline))
static void exec_q4_gemm_large_kge2048(int tid, int r0, int r1, int M, int K, int B,
                                       const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float *Y) {
    const int ng = K >> 6;
    const int K_half = K >> 1;
    const int nchunks = K >> 11;
    const int nvecs = nchunks << 3;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    HVX_Vector *wl = (HVX_Vector *)g_sc->wl_t[tid];
    HVX_Vector *wh = (HVX_Vector *)g_sc->wh_t[tid];
    HVX_Vector *ws = (HVX_Vector *)g_sc->ws_t[tid];
    HVX_Vector *wb = (HVX_Vector *)g_sc->wb_t[tid];

    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * (size_t)K_half;
        if (r + 6 < r1) hex_l2fetch(w0 + 6u * (size_t)K_half, (uint32_t)K_half, (uint32_t)K_half, 1);
        const uint16_t *s0 = S + (size_t)r * (size_t)ng;
        const uint16_t *b0 = Bptr + (size_t)r * (size_t)ng;
        if (((r - r0) & 3) == 0 && r + 8 < r1) {
            uint32_t sb = (uint32_t)(ng * 2 * 4);
            hex_l2fetch(s0 + 8u * (size_t)ng, sb, sb, 1);
            hex_l2fetch(b0 + 8u * (size_t)ng, sb, sb, 1);
        }
        const HVX_Vector *p0 = (const HVX_Vector *)w0;

        /* Unpack row r nibbles + BF16 scales/biases ONCE into single-cycle VTCM for all B tokens! */
        for (int v = 0; v < nvecs; v++) {
            HVX_Vector wp = p0[v];
            wl[v] = Q6_V_vand_VV(wp, mask0f);
            wh[v] = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 4), mask0f);
        }
        for (int c = 0; c < nchunks; c++) {
            ws[c] = hvx_load_32_bf16_as_sf(s0 + c * 32);
            wb[c] = hvx_load_32_bf16_as_sf(b0 + c * 32);
        }

        int b = 0;
        for (; b + 2 < B; b += 3) {
            HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero();
            for (int c = 0; c < nchunks; c++) {
                const HVX_Vector *lw = wl + c * 8, *hw = wh + c * 8;
                const HVX_Vector *xe0 = (const HVX_Vector *)g_sc->xev_l[b + 0] + c * 8;
                const HVX_Vector *xo0 = (const HVX_Vector *)g_sc->xod_l[b + 0] + c * 8;
                const HVX_Vector *xe1 = (const HVX_Vector *)g_sc->xev_l[b + 1] + c * 8;
                const HVX_Vector *xo1 = (const HVX_Vector *)g_sc->xod_l[b + 1] + c * 8;
                const HVX_Vector *xe2 = (const HVX_Vector *)g_sc->xev_l[b + 2] + c * 8;
                const HVX_Vector *xo2 = (const HVX_Vector *)g_sc->xod_l[b + 2] + c * 8;

                HVX_Vector l0 = lw[0], h0 = hw[0], l1 = lw[1], h1 = hw[1];
                HVX_Vector a00 = hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe0[0], xo0[0]), q4_unpacked_dot(l1, h1, xe0[1], xo0[1]));
                HVX_Vector a10 = hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe1[0], xo1[0]), q4_unpacked_dot(l1, h1, xe1[1], xo1[1]));
                HVX_Vector a20 = hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe2[0], xo2[0]), q4_unpacked_dot(l1, h1, xe2[1], xo2[1]));

                l0 = lw[2]; h0 = hw[2]; l1 = lw[3]; h1 = hw[3];
                HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe0[2], xo0[2]), q4_unpacked_dot(l1, h1, xe0[3], xo0[3])));
                HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe1[2], xo1[2]), q4_unpacked_dot(l1, h1, xe1[3], xo1[3])));
                HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe2[2], xo2[2]), q4_unpacked_dot(l1, h1, xe2[3], xo2[3])));

                l0 = lw[4]; h0 = hw[4]; l1 = lw[5]; h1 = hw[5];
                HVX_Vector a02 = hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe0[4], xo0[4]), q4_unpacked_dot(l1, h1, xe0[5], xo0[5]));
                HVX_Vector a12 = hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe1[4], xo1[4]), q4_unpacked_dot(l1, h1, xe1[5], xo1[5]));
                HVX_Vector a22 = hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe2[4], xo2[4]), q4_unpacked_dot(l1, h1, xe2[5], xo2[5]));

                l0 = lw[6]; h0 = hw[6]; l1 = lw[7]; h1 = hw[7];
                HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe0[6], xo0[6]), q4_unpacked_dot(l1, h1, xe0[7], xo0[7])))));
                HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe1[6], xo1[6]), q4_unpacked_dot(l1, h1, xe1[7], xo1[7])))));
                HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe2[6], xo2[6]), q4_unpacked_dot(l1, h1, xe2[7], xo2[7])))));

                HVX_Vector s_sf = ws[c], b_sf = wb[c];
                acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 0] + c * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 0] + c * 32))));
                acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 1] + c * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 1] + c * 32))));
                acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 2] + c * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 2] + c * 32))));
            }
            Y[(size_t)(b + 0) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc0);
            Y[(size_t)(b + 1) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc1);
            Y[(size_t)(b + 2) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc2);
        }
        for (; b < B; b++) {
            HVX_Vector acc = Q6_V_vzero();
            for (int c = 0; c < nchunks; c++) {
                const HVX_Vector *lw = wl + c * 8, *hw = wh + c * 8;
                const HVX_Vector *xe = (const HVX_Vector *)g_sc->xev_l[b] + c * 8;
                const HVX_Vector *xo = (const HVX_Vector *)g_sc->xod_l[b] + c * 8;
                HVX_Vector a0 = hvx_pair_sum_w(q4_unpacked_dot(lw[0], hw[0], xe[0], xo[0]), q4_unpacked_dot(lw[1], hw[1], xe[1], xo[1]));
                HVX_Vector a1 = hvx_pair_sum_w(q4_unpacked_dot(lw[2], hw[2], xe[2], xo[2]), q4_unpacked_dot(lw[3], hw[3], xe[3], xo[3]));
                HVX_Vector a2 = hvx_pair_sum_w(q4_unpacked_dot(lw[4], hw[4], xe[4], xo[4]), q4_unpacked_dot(lw[5], hw[5], xe[5], xo[5]));
                HVX_Vector a3 = hvx_pair_sum_w(q4_unpacked_dot(lw[6], hw[6], xe[6], xo[6]), q4_unpacked_dot(lw[7], hw[7], xe[7], xo[7]));
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(ws[c], *(const HVX_Vector *)(g_sc->xsc_l[b] + c * 32))),
                                                                 Q6_Vsf_vmpy_VsfVsf(wb[c], *(const HVX_Vector *)(g_sc->xsx_l[b] + c * 32))));
            }
            Y[(size_t)b * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc);
        }
    }
}

__attribute__((noinline))
static void exec_q4_gemm_large_k512(int tid, int r0, int r1, int M, int B,
                                    const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float *Y) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector vzero  = Q6_V_vzero();
    HVX_Vector *wl = (HVX_Vector *)g_sc->wl_t[tid];
    HVX_Vector *wh = (HVX_Vector *)g_sc->wh_t[tid];

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t *wr = W + (size_t)r * 256u;
        if (r + 8 < r1) hex_l2fetch(wr + 8u * 256u, 1024u, 1024u, 1);
        const HVX_Vector *pw = (const HVX_Vector *)wr;
        for (int v = 0; v < 8; v++) {
            HVX_Vector wp = pw[v];
            wl[v] = Q6_V_vand_VV(wp, mask0f);
            wh[v] = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 4), mask0f);
        }
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 8u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 8u);

        for (int b = 0; b < B; b++) {
            const HVX_Vector *xe = (const HVX_Vector *)g_sc->xev_l[b];
            const HVX_Vector *xo = (const HVX_Vector *)g_sc->xod_l[b];
            HVX_Vector xe0 = xe[0], xo0 = xo[0], xe1 = xe[1], xo1 = xo[1];
            HVX_Vector a0 = hvx_pair_sum_w(q4_unpacked_dot(wl[0], wh[0], xe0, xo0), q4_unpacked_dot(wl[1], wh[1], xe1, xo1));
            HVX_Vector a1 = hvx_pair_sum_w(q4_unpacked_dot(wl[2], wh[2], xe0, xo0), q4_unpacked_dot(wl[3], wh[3], xe1, xo1));
            HVX_Vector a2 = hvx_pair_sum_w(q4_unpacked_dot(wl[4], wh[4], xe0, xo0), q4_unpacked_dot(wl[5], wh[5], xe1, xo1));
            HVX_Vector a3 = hvx_pair_sum_w(q4_unpacked_dot(wl[6], wh[6], xe0, xo0), q4_unpacked_dot(wl[7], wh[7], xe1, xo1));
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
            HVX_Vector vxsc = *(const HVX_Vector *)g_sc->xsc_l[b];
            HVX_Vector vxsx = *(const HVX_Vector *)g_sc->xsx_l[b];
            HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                              Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
            HVX_Vector p4 = hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t, vzero), vzero), vzero);
            float *yb = Y + (size_t)b * (size_t)M + (size_t)r;
            yb[0] = hvx_extract_f32(p4, 0);
            yb[1] = hvx_extract_f32(p4, 1);
            yb[2] = hvx_extract_f32(p4, 2);
            yb[3] = hvx_extract_f32(p4, 3);
        }
    }
    for (; r < r1; r++) {
        const HVX_Vector *pw = (const HVX_Vector *)(W + (size_t)r * 256u);
        HVX_Vector l0 = Q6_V_vand_VV(pw[0], mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[0], 4), mask0f);
        HVX_Vector l1 = Q6_V_vand_VV(pw[1], mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[1], 4), mask0f);
        const uint16_t *sr = S + (size_t)r * 8u, *br = Bptr + (size_t)r * 8u;
        for (int b = 0; b < B; b++) {
            const HVX_Vector *xe = (const HVX_Vector *)g_sc->xev_l[b];
            const HVX_Vector *xo = (const HVX_Vector *)g_sc->xod_l[b];
            HVX_Vector s0 = hvx_pair_sum_w(q4_unpacked_dot(l0, h0, xe[0], xo[0]), q4_unpacked_dot(l1, h1, xe[1], xo[1]));
            HVX_Vector v8 = hvx_pair_sum_w(hvx_pair_sum_w(s0, vzero), vzero);
            float acc = 0.0f;
            for (int g = 0; g < 8; g++) {
                int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v8, g * 4);
                acc += (bf16_to_f32(sr[g]) * g_sc->xsc_l[b][g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx_l[b][g];
            }
            Y[(size_t)b * (size_t)M + (size_t)r] = acc;
        }
    }
}

__attribute__((noinline))
static void exec_q4_gemm_large_k256(int tid, int r0, int r1, int M, int B,
                                    const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float *Y) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector vzero  = Q6_V_vzero();
    HVX_Vector *wl = (HVX_Vector *)g_sc->wl_t[tid];
    HVX_Vector *wh = (HVX_Vector *)g_sc->wh_t[tid];

    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const uint8_t *wr = W + (size_t)r * 128u;
        if (r + 16 < r1) hex_l2fetch(wr + 16u * 128u, 1024u, 1024u, 1);
        const HVX_Vector *pw = (const HVX_Vector *)wr;
        for (int v = 0; v < 8; v++) {
            HVX_Vector wp = pw[v];
            wl[v] = Q6_V_vand_VV(wp, mask0f);
            wh[v] = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 4), mask0f);
        }
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 4u);

        for (int b = 0; b < B; b++) {
            HVX_Vector xe0 = *(const HVX_Vector *)g_sc->xev_l[b];
            HVX_Vector xo0 = *(const HVX_Vector *)g_sc->xod_l[b];
            HVX_Vector a0 = hvx_pair_sum_w(q4_unpacked_dot(wl[0], wh[0], xe0, xo0), q4_unpacked_dot(wl[1], wh[1], xe0, xo0));
            HVX_Vector a1 = hvx_pair_sum_w(q4_unpacked_dot(wl[2], wh[2], xe0, xo0), q4_unpacked_dot(wl[3], wh[3], xe0, xo0));
            HVX_Vector a2 = hvx_pair_sum_w(q4_unpacked_dot(wl[4], wh[4], xe0, xo0), q4_unpacked_dot(wl[5], wh[5], xe0, xo0));
            HVX_Vector a3 = hvx_pair_sum_w(q4_unpacked_dot(wl[6], wh[6], xe0, xo0), q4_unpacked_dot(wl[7], wh[7], xe0, xo0));
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
            HVX_Vector vxsc = *(const HVX_Vector *)g_sc->xsc_l[b];
            HVX_Vector vxsx = *(const HVX_Vector *)g_sc->xsx_l[b];
            HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                              Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
            HVX_Vector p8 = hvx_pair_sum_sf(hvx_pair_sum_sf(t, vzero), vzero);
            float *yb = Y + (size_t)b * (size_t)M + (size_t)r;
            yb[0] = hvx_extract_f32(p8, 0); yb[1] = hvx_extract_f32(p8, 1);
            yb[2] = hvx_extract_f32(p8, 2); yb[3] = hvx_extract_f32(p8, 3);
            yb[4] = hvx_extract_f32(p8, 4); yb[5] = hvx_extract_f32(p8, 5);
            yb[6] = hvx_extract_f32(p8, 6); yb[7] = hvx_extract_f32(p8, 7);
        }
    }
    for (; r < r1; r++) {
        HVX_Vector wp = *(const HVX_Vector *)(W + (size_t)r * 128u);
        HVX_Vector l0 = Q6_V_vand_VV(wp, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 4), mask0f);
        const uint16_t *sr = S + (size_t)r * 4u, *br = Bptr + (size_t)r * 4u;
        for (int b = 0; b < B; b++) {
            HVX_Vector d = q4_unpacked_dot(l0, h0, *(const HVX_Vector *)g_sc->xev_l[b], *(const HVX_Vector *)g_sc->xod_l[b]);
            HVX_Vector v4 = hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(d, vzero), vzero), vzero);
            float acc = 0.0f;
            for (int g = 0; g < 4; g++) {
                int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v4, g * 4);
                acc += (bf16_to_f32(sr[g]) * g_sc->xsc_l[b][g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx_l[b][g];
            }
            Y[(size_t)b * (size_t)M + (size_t)r] = acc;
        }
    }
}

static inline HVX_Vector q4_reduce_tail_vecs(const HVX_Vector *lw, const HVX_Vector *hw,
                                             const HVX_Vector *xe, const HVX_Vector *xo, int rem) {
    HVX_Vector z = Q6_V_vzero();
    if (rem == 5) {
        HVX_Vector a0 = hvx_pair_sum_w(q4_unpacked_dot(lw[0], hw[0], xe[0], xo[0]), q4_unpacked_dot(lw[1], hw[1], xe[1], xo[1]));
        HVX_Vector a1 = hvx_pair_sum_w(q4_unpacked_dot(lw[2], hw[2], xe[2], xo[2]), q4_unpacked_dot(lw[3], hw[3], xe[3], xo[3]));
        HVX_Vector a2 = hvx_pair_sum_w(q4_unpacked_dot(lw[4], hw[4], xe[4], xo[4]), z);
        return hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, z));
    }
    if (rem == 1) {
        HVX_Vector a0 = hvx_pair_sum_w(q4_unpacked_dot(lw[0], hw[0], xe[0], xo[0]), z);
        return hvx_pair_sum_w(hvx_pair_sum_w(a0, z), z);
    }
    if (rem == 2) {
        HVX_Vector a0 = hvx_pair_sum_w(q4_unpacked_dot(lw[0], hw[0], xe[0], xo[0]), q4_unpacked_dot(lw[1], hw[1], xe[1], xo[1]));
        return hvx_pair_sum_w(hvx_pair_sum_w(a0, z), z);
    }
    HVX_Vector d0 = (rem > 0) ? q4_unpacked_dot(lw[0], hw[0], xe[0], xo[0]) : z;
    HVX_Vector d1 = (rem > 1) ? q4_unpacked_dot(lw[1], hw[1], xe[1], xo[1]) : z;
    HVX_Vector d2 = (rem > 2) ? q4_unpacked_dot(lw[2], hw[2], xe[2], xo[2]) : z;
    HVX_Vector d3 = (rem > 3) ? q4_unpacked_dot(lw[3], hw[3], xe[3], xo[3]) : z;
    HVX_Vector d4 = (rem > 4) ? q4_unpacked_dot(lw[4], hw[4], xe[4], xo[4]) : z;
    HVX_Vector d5 = (rem > 5) ? q4_unpacked_dot(lw[5], hw[5], xe[5], xo[5]) : z;
    HVX_Vector d6 = (rem > 6) ? q4_unpacked_dot(lw[6], hw[6], xe[6], xo[6]) : z;
    HVX_Vector p0 = hvx_pair_sum_w(hvx_pair_sum_w(d0, d1), hvx_pair_sum_w(d2, d3));
    HVX_Vector p1 = hvx_pair_sum_w(hvx_pair_sum_w(d4, d5), hvx_pair_sum_w(d6, z));
    return hvx_pair_sum_w(p0, p1);
}

__attribute__((noinline))
static void exec_q4_gemm_large_k256m(int tid, int r0, int r1, int M, int K, int B,
                                     const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float *Y) {
    const int ng = K >> 6;
    const int K_half = K >> 1;
    const int nvecs = K >> 8; /* K / 256 (each packed 128B HVX vec = 256 nibbles = 4 groups of 64) */
    const int nfull = nvecs >> 3;
    const int rem   = nvecs & 7;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    HVX_Vector *wl = (HVX_Vector *)g_sc->wl_t[tid];
    HVX_Vector *wh = (HVX_Vector *)g_sc->wh_t[tid];
    HVX_Vector *ws = (HVX_Vector *)g_sc->ws_t[tid];
    HVX_Vector *wb = (HVX_Vector *)g_sc->wb_t[tid];

    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * (size_t)K_half;
        if (r + 6 < r1) hex_l2fetch(w0 + 6u * (size_t)K_half, (uint32_t)K_half, (uint32_t)K_half, 1);
        const uint16_t *s0 = S + (size_t)r * (size_t)ng;
        const uint16_t *b0 = Bptr + (size_t)r * (size_t)ng;
        if (((r - r0) & 3) == 0 && r + 8 < r1) {
            uint32_t sb = (uint32_t)(ng * 2 * 4);
            hex_l2fetch(s0 + 8u * (size_t)ng, sb, sb, 1);
            hex_l2fetch(b0 + 8u * (size_t)ng, sb, sb, 1);
        }
        const HVX_Vector *p0 = (const HVX_Vector *)w0;

        for (int v = 0; v < nvecs; v++) {
            HVX_Vector wp = p0[v];
            wl[v] = Q6_V_vand_VV(wp, mask0f);
            wh[v] = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 4), mask0f);
        }
        for (int c = 0; c < nfull; c++) {
            ws[c] = hvx_load_32_bf16_as_sf(s0 + c * 32);
            wb[c] = hvx_load_32_bf16_as_sf(b0 + c * 32);
        }
        if (rem > 0) {
            uint16_t ts[32] __attribute__((aligned(64)));
            uint16_t tb[32] __attribute__((aligned(64)));
            int rg = rem * 4, bg = nfull * 32;
            for (int i = 0; i < rg; i++) { ts[i] = s0[bg + i]; tb[i] = b0[bg + i]; }
            for (int i = rg; i < 32; i++) { ts[i] = 0; tb[i] = 0; }
            ws[nfull] = hvx_load_32_bf16_as_sf(ts);
            wb[nfull] = hvx_load_32_bf16_as_sf(tb);
        }

        int b = 0;
        for (; b + 2 < B; b += 3) {
            HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero();
            for (int c = 0; c < nfull; c++) {
                const HVX_Vector *lw = wl + c * 8, *hw = wh + c * 8;
                const HVX_Vector *xe0 = (const HVX_Vector *)g_sc->xev_l[b + 0] + c * 8;
                const HVX_Vector *xo0 = (const HVX_Vector *)g_sc->xod_l[b + 0] + c * 8;
                const HVX_Vector *xe1 = (const HVX_Vector *)g_sc->xev_l[b + 1] + c * 8;
                const HVX_Vector *xo1 = (const HVX_Vector *)g_sc->xod_l[b + 1] + c * 8;
                const HVX_Vector *xe2 = (const HVX_Vector *)g_sc->xev_l[b + 2] + c * 8;
                const HVX_Vector *xo2 = (const HVX_Vector *)g_sc->xod_l[b + 2] + c * 8;
                HVX_Vector a00 = hvx_pair_sum_w(q4_unpacked_dot(lw[0], hw[0], xe0[0], xo0[0]), q4_unpacked_dot(lw[1], hw[1], xe0[1], xo0[1]));
                HVX_Vector a10 = hvx_pair_sum_w(q4_unpacked_dot(lw[0], hw[0], xe1[0], xo1[0]), q4_unpacked_dot(lw[1], hw[1], xe1[1], xo1[1]));
                HVX_Vector a20 = hvx_pair_sum_w(q4_unpacked_dot(lw[0], hw[0], xe2[0], xo2[0]), q4_unpacked_dot(lw[1], hw[1], xe2[1], xo2[1]));
                HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(q4_unpacked_dot(lw[2], hw[2], xe0[2], xo0[2]), q4_unpacked_dot(lw[3], hw[3], xe0[3], xo0[3])));
                HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(q4_unpacked_dot(lw[2], hw[2], xe1[2], xo1[2]), q4_unpacked_dot(lw[3], hw[3], xe1[3], xo1[3])));
                HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(q4_unpacked_dot(lw[2], hw[2], xe2[2], xo2[2]), q4_unpacked_dot(lw[3], hw[3], xe2[3], xo2[3])));
                HVX_Vector a02 = hvx_pair_sum_w(q4_unpacked_dot(lw[4], hw[4], xe0[4], xo0[4]), q4_unpacked_dot(lw[5], hw[5], xe0[5], xo0[5]));
                HVX_Vector a12 = hvx_pair_sum_w(q4_unpacked_dot(lw[4], hw[4], xe1[4], xo1[4]), q4_unpacked_dot(lw[5], hw[5], xe1[5], xo1[5]));
                HVX_Vector a22 = hvx_pair_sum_w(q4_unpacked_dot(lw[4], hw[4], xe2[4], xo2[4]), q4_unpacked_dot(lw[5], hw[5], xe2[5], xo2[5]));
                HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(q4_unpacked_dot(lw[6], hw[6], xe0[6], xo0[6]), q4_unpacked_dot(lw[7], hw[7], xe0[7], xo0[7])))));
                HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(q4_unpacked_dot(lw[6], hw[6], xe1[6], xo1[6]), q4_unpacked_dot(lw[7], hw[7], xe1[7], xo1[7])))));
                HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(q4_unpacked_dot(lw[6], hw[6], xe2[6], xo2[6]), q4_unpacked_dot(lw[7], hw[7], xe2[7], xo2[7])))));
                HVX_Vector s_sf = ws[c], b_sf = wb[c];
                acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 0] + c * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 0] + c * 32))));
                acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 1] + c * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 1] + c * 32))));
                acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 2] + c * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 2] + c * 32))));
            }
            if (rem > 0) {
                int off = nfull * 8;
                HVX_Vector d0_sf = Q6_Vsf_equals_Vw(q4_reduce_tail_vecs(wl + off, wh + off, (const HVX_Vector *)g_sc->xev_l[b + 0] + off, (const HVX_Vector *)g_sc->xod_l[b + 0] + off, rem));
                HVX_Vector d1_sf = Q6_Vsf_equals_Vw(q4_reduce_tail_vecs(wl + off, wh + off, (const HVX_Vector *)g_sc->xev_l[b + 1] + off, (const HVX_Vector *)g_sc->xod_l[b + 1] + off, rem));
                HVX_Vector d2_sf = Q6_Vsf_equals_Vw(q4_reduce_tail_vecs(wl + off, wh + off, (const HVX_Vector *)g_sc->xev_l[b + 2] + off, (const HVX_Vector *)g_sc->xod_l[b + 2] + off, rem));
                HVX_Vector s_sf = ws[nfull], b_sf = wb[nfull];
                acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 0] + nfull * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 0] + nfull * 32))));
                acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 1] + nfull * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 1] + nfull * 32))));
                acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 2] + nfull * 32))),
                                                                   Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 2] + nfull * 32))));
            }
            Y[(size_t)(b + 0) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc0);
            Y[(size_t)(b + 1) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc1);
            Y[(size_t)(b + 2) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc2);
        }
        for (; b < B; b++) {
            HVX_Vector acc = Q6_V_vzero();
            for (int c = 0; c < nfull; c++) {
                const HVX_Vector *lw = wl + c * 8, *hw = wh + c * 8;
                const HVX_Vector *xe = (const HVX_Vector *)g_sc->xev_l[b] + c * 8;
                const HVX_Vector *xo = (const HVX_Vector *)g_sc->xod_l[b] + c * 8;
                HVX_Vector a0 = hvx_pair_sum_w(q4_unpacked_dot(lw[0], hw[0], xe[0], xo[0]), q4_unpacked_dot(lw[1], hw[1], xe[1], xo[1]));
                HVX_Vector a1 = hvx_pair_sum_w(q4_unpacked_dot(lw[2], hw[2], xe[2], xo[2]), q4_unpacked_dot(lw[3], hw[3], xe[3], xo[3]));
                HVX_Vector a2 = hvx_pair_sum_w(q4_unpacked_dot(lw[4], hw[4], xe[4], xo[4]), q4_unpacked_dot(lw[5], hw[5], xe[5], xo[5]));
                HVX_Vector a3 = hvx_pair_sum_w(q4_unpacked_dot(lw[6], hw[6], xe[6], xo[6]), q4_unpacked_dot(lw[7], hw[7], xe[7], xo[7]));
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(ws[c], *(const HVX_Vector *)(g_sc->xsc_l[b] + c * 32))),
                                                                 Q6_Vsf_vmpy_VsfVsf(wb[c], *(const HVX_Vector *)(g_sc->xsx_l[b] + c * 32))));
            }
            if (rem > 0) {
                int off = nfull * 8;
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(q4_reduce_tail_vecs(wl + off, wh + off, (const HVX_Vector *)g_sc->xev_l[b] + off, (const HVX_Vector *)g_sc->xod_l[b] + off, rem));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(ws[nfull], *(const HVX_Vector *)(g_sc->xsc_l[b] + nfull * 32))),
                                                                 Q6_Vsf_vmpy_VsfVsf(wb[nfull], *(const HVX_Vector *)(g_sc->xsx_l[b] + nfull * 32))));
            }
            Y[(size_t)b * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc);
        }
    }
}

__attribute__((noinline))
static void exec_q4_gemm_large(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int B = (int)g_cur_gemv.batch;
    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W    = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S    = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        float *Y = (float *)(g_io_base + g_cur_gemv.mats[m].y_off);
        if (K == 256) {
            int r0 = ((M & 7) == 0) ? ((((M >> 3) * tid) / N_HVX_THREADS) << 3) : ((M * tid) / N_HVX_THREADS);
            int r1 = ((M & 7) == 0) ? ((((M >> 3) * (tid + 1)) / N_HVX_THREADS) << 3) : ((M * (tid + 1)) / N_HVX_THREADS);
            exec_q4_gemm_large_k256(tid, r0, r1, M, B, W, S, Bptr, Y);
        } else if (K == 512) {
            int r0 = ((M & 3) == 0) ? ((((M >> 2) * tid) / N_HVX_THREADS) << 2) : ((M * tid) / N_HVX_THREADS);
            int r1 = ((M & 3) == 0) ? ((((M >> 2) * (tid + 1)) / N_HVX_THREADS) << 2) : ((M * (tid + 1)) / N_HVX_THREADS);
            exec_q4_gemm_large_k512(tid, r0, r1, M, B, W, S, Bptr, Y);
        } else if ((K & 2047) == 0) {
            int r0 = (M * tid) / N_HVX_THREADS;
            int r1 = (M * (tid + 1)) / N_HVX_THREADS;
            exec_q4_gemm_large_kge2048(tid, r0, r1, M, K, B, W, S, Bptr, Y);
        } else if ((K & 255) == 0 && K <= 8192) {
            int r0 = (M * tid) / N_HVX_THREADS;
            int r1 = (M * (tid + 1)) / N_HVX_THREADS;
            exec_q4_gemm_large_k256m(tid, r0, r1, M, K, B, W, S, Bptr, Y);
        }
    }
}

/* ---------------- Large-Batch VTCM Q8 g64 GEMM (B=1..64, K%128==0, K<=8192, e.g. Qwen4-VL ViT!) ---------------- */
static inline void quant_q8_vec128(const float *xb, int g0, int8_t *dst_q, float *dst_sc, float *dst_sx) {
    HVX_Vector q0, q1, q2, q3;
    hvx_quant_group64(xb + (g0 + 0) * 64, &q0, &q1, &dst_sc[g0 + 0], &dst_sx[g0 + 0]);
    hvx_quant_group64(xb + (g0 + 1) * 64, &q2, &q3, &dst_sc[g0 + 1], &dst_sx[g0 + 1]);
    HVX_Vector p01 = Q6_Vh_vpacke_VwVw(q1, q0);
    HVX_Vector p23 = Q6_Vh_vpacke_VwVw(q3, q2);
    *(HVX_Vector *)dst_q = Q6_Vb_vpacke_VhVh(p23, p01);
}

static inline HVX_Vector q8_reduce_9vecs(const HVX_Vector *pw, const HVX_Vector *px) {
    HVX_Vector z  = Q6_V_vzero();
    HVX_Vector s0 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[0], px[0]), Q6_Vw_vrmpy_VubVb(pw[1], px[1]));
    HVX_Vector s1 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[2], px[2]), Q6_Vw_vrmpy_VubVb(pw[3], px[3]));
    HVX_Vector s2 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[4], px[4]), Q6_Vw_vrmpy_VubVb(pw[5], px[5]));
    HVX_Vector s3 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[6], px[6]), Q6_Vw_vrmpy_VubVb(pw[7], px[7]));
    HVX_Vector u0 = hvx_pair_sum_w(hvx_pair_sum_w(s0, s1), hvx_pair_sum_w(s2, s3));
    HVX_Vector s4 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[8], px[8]), z);
    HVX_Vector u1 = hvx_pair_sum_w(hvx_pair_sum_w(s4, z), z);
    return hvx_pair_sum_w(u0, u1);
}

static inline HVX_Vector q8_reduce_2vecs(const HVX_Vector *pw, const HVX_Vector *px) {
    HVX_Vector z  = Q6_V_vzero();
    HVX_Vector s0 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[0], px[0]), Q6_Vw_vrmpy_VubVb(pw[1], px[1]));
    return hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(s0, z), z), z);
}

static inline HVX_Vector q8_reduce_4vecs(const HVX_Vector *pw, const HVX_Vector *px) {
    HVX_Vector z  = Q6_V_vzero();
    HVX_Vector s0 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[0], px[0]), Q6_Vw_vrmpy_VubVb(pw[1], px[1]));
    HVX_Vector s1 = hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[2], px[2]), Q6_Vw_vrmpy_VubVb(pw[3], px[3]));
    return hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(s0, s1), z), z);
}

static inline HVX_Vector q8_reduce_tail_groups(const HVX_Vector *pw, const HVX_Vector *px, int rem) {
    if (rem == 9) return q8_reduce_9vecs(pw, px);
    if (rem == 2) return q8_reduce_2vecs(pw, px);
    if (rem == 4) return q8_reduce_4vecs(pw, px);
    HVX_Vector z = Q6_V_vzero();
    HVX_Vector p0 = (rem > 0) ? Q6_Vw_vrmpy_VubVb(pw[0], px[0]) : z;
    HVX_Vector p1 = (rem > 1) ? Q6_Vw_vrmpy_VubVb(pw[1], px[1]) : z;
    HVX_Vector s0 = hvx_pair_sum_w(p0, p1);
    HVX_Vector t0;
    if (rem > 2) {
        HVX_Vector p2 = Q6_Vw_vrmpy_VubVb(pw[2], px[2]);
        HVX_Vector p3 = (rem > 3) ? Q6_Vw_vrmpy_VubVb(pw[3], px[3]) : z;
        t0 = hvx_pair_sum_w(s0, hvx_pair_sum_w(p2, p3));
    } else {
        t0 = hvx_pair_sum_w(s0, z);
    }
    HVX_Vector u0;
    if (rem > 4) {
        HVX_Vector p4 = Q6_Vw_vrmpy_VubVb(pw[4], px[4]);
        HVX_Vector p5 = (rem > 5) ? Q6_Vw_vrmpy_VubVb(pw[5], px[5]) : z;
        HVX_Vector s2 = hvx_pair_sum_w(p4, p5);
        HVX_Vector t1;
        if (rem > 6) {
            HVX_Vector p6 = Q6_Vw_vrmpy_VubVb(pw[6], px[6]);
            HVX_Vector p7 = (rem > 7) ? Q6_Vw_vrmpy_VubVb(pw[7], px[7]) : z;
            t1 = hvx_pair_sum_w(s2, hvx_pair_sum_w(p6, p7));
        } else {
            t1 = hvx_pair_sum_w(s2, z);
        }
        u0 = hvx_pair_sum_w(t0, t1);
    } else {
        u0 = hvx_pair_sum_w(t0, z);
    }
    if (rem <= 8) return hvx_pair_sum_w(u0, z);

    HVX_Vector p8 = Q6_Vw_vrmpy_VubVb(pw[8], px[8]);
    HVX_Vector p9 = (rem > 9) ? Q6_Vw_vrmpy_VubVb(pw[9], px[9]) : z;
    HVX_Vector s4 = hvx_pair_sum_w(p8, p9);
    HVX_Vector t2;
    if (rem > 10) {
        HVX_Vector p10 = Q6_Vw_vrmpy_VubVb(pw[10], px[10]);
        HVX_Vector p11 = (rem > 11) ? Q6_Vw_vrmpy_VubVb(pw[11], px[11]) : z;
        t2 = hvx_pair_sum_w(s4, hvx_pair_sum_w(p10, p11));
    } else {
        t2 = hvx_pair_sum_w(s4, z);
    }
    HVX_Vector u1;
    if (rem > 12) {
        HVX_Vector p12 = Q6_Vw_vrmpy_VubVb(pw[12], px[12]);
        HVX_Vector p13 = (rem > 13) ? Q6_Vw_vrmpy_VubVb(pw[13], px[13]) : z;
        HVX_Vector s6  = hvx_pair_sum_w(p12, p13);
        HVX_Vector t3  = (rem > 14) ? hvx_pair_sum_w(s6, hvx_pair_sum_w(Q6_Vw_vrmpy_VubVb(pw[14], px[14]), z))
                                    : hvx_pair_sum_w(s6, z);
        u1 = hvx_pair_sum_w(t2, t3);
    } else {
        u1 = hvx_pair_sum_w(t2, z);
    }
    return hvx_pair_sum_w(u0, u1);
}

__attribute__((noinline))
static void exec_quant_q8_large(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int B = (int)g_cur_gemv.batch;
    const int nv = K >> 7;
    const int ng = K >> 6;
    const int pad_ng = ((ng + 31) & ~31);
    const float *x_all = (const float *)(g_io_base + g_cur_gemv.x_off);
    const int b0 = (B * tid) / N_HVX_THREADS;
    const int b1 = (B * (tid + 1)) / N_HVX_THREADS;
    for (int b = b0; b < b1; b++) {
        const float *xb = x_all + (size_t)b * (size_t)K;
        int8_t *dq = g_sc->xq_l[b];
        float  *ds = g_sc->xsc_l[b];
        float  *dx = g_sc->xsx_l[b];
        for (int v = 0; v < nv; v++) {
            quant_q8_vec128(xb, v * 2, dq + v * 128, ds, dx);
        }
        for (int g = ng; g < pad_ng; g++) { ds[g] = 0.0f; dx[g] = 0.0f; }
    }
}

__attribute__((noinline))
static void exec_q8_gemm_large(int tid) {
    const int K = (int)g_cur_gemv.in_dim;
    const int B = (int)g_cur_gemv.batch;
    if ((K & 127) != 0 || K <= 0 || K > 8192) return;
    const int nv = K >> 7;
    const int ng = K >> 6;
    const int nfull = nv >> 4;
    const int rem   = nv & 15;
    HVX_Vector *wq = (HVX_Vector *)g_sc->wq8_t[tid];
    HVX_Vector *ws = (HVX_Vector *)g_sc->ws_t[tid];
    HVX_Vector *wb = (HVX_Vector *)g_sc->wb_t[tid];

    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W    = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S    = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        float *Y = (float *)(g_io_base + g_cur_gemv.mats[m].y_off);
        int r0, r1;
        if ((K == 256 || K == 512) && (M & 31) == 0) {
            hvx_split_rows32(M, tid, &r0, &r1);
        } else {
            r0 = (M * tid) / N_HVX_THREADS;
            r1 = (M * (tid + 1)) / N_HVX_THREADS;
        }

        for (int r = r0; r < r1; r++) {
            const uint8_t *w0 = W + (size_t)r * (size_t)K;
            if (r + 6 < r1) hex_l2fetch(w0 + 6u * (size_t)K, (uint32_t)K, (uint32_t)K, 1);
            const uint16_t *s0 = S + (size_t)r * (size_t)ng;
            const uint16_t *b0 = Bptr + (size_t)r * (size_t)ng;
            if (((r - r0) & 3) == 0 && r + 8 < r1) {
                uint32_t sb = (uint32_t)(ng * 2 * 4);
                hex_l2fetch(s0 + 8u * (size_t)ng, sb, sb, 1);
                hex_l2fetch(b0 + 8u * (size_t)ng, sb, sb, 1);
            }
            const HVX_Vector *pw = (const HVX_Vector *)w0;
            for (int v = 0; v < nv; v++) wq[v] = pw[v];
            for (int c = 0; c < nfull; c++) {
                ws[c] = hvx_load_32_bf16_as_sf(s0 + c * 32);
                wb[c] = hvx_load_32_bf16_as_sf(b0 + c * 32);
            }
            if (rem > 0) {
                uint16_t ts[32] __attribute__((aligned(64)));
                uint16_t tb[32] __attribute__((aligned(64)));
                int rg = rem * 2;
                int base_g = nfull * 32;
                for (int i = 0; i < rg; i++) { ts[i] = s0[base_g + i]; tb[i] = b0[base_g + i]; }
                for (int i = rg; i < 32; i++) { ts[i] = 0; tb[i] = 0; }
                ws[nfull] = hvx_load_32_bf16_as_sf(ts);
                wb[nfull] = hvx_load_32_bf16_as_sf(tb);
            }

            int b = 0;
            for (; b + 2 < B; b += 3) {
                HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero();
                const HVX_Vector *x0 = (const HVX_Vector *)g_sc->xq_l[b + 0];
                const HVX_Vector *x1 = (const HVX_Vector *)g_sc->xq_l[b + 1];
                const HVX_Vector *x2 = (const HVX_Vector *)g_sc->xq_l[b + 2];
                for (int c = 0; c < nfull; c++) {
                    HVX_Vector d0 = Q6_Vsf_equals_Vw(q8_reduce_32groups(wq + c * 16, x0 + c * 16));
                    HVX_Vector d1 = Q6_Vsf_equals_Vw(q8_reduce_32groups(wq + c * 16, x1 + c * 16));
                    HVX_Vector d2 = Q6_Vsf_equals_Vw(q8_reduce_32groups(wq + c * 16, x2 + c * 16));
                    HVX_Vector s_sf = ws[c], b_sf = wb[c];
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 0] + c * 32))),
                                                                       Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 0] + c * 32))));
                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 1] + c * 32))),
                                                                       Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 1] + c * 32))));
                    acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 2] + c * 32))),
                                                                       Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 2] + c * 32))));
                }
                if (rem > 0) {
                    int off = nfull * 16;
                    HVX_Vector d0 = Q6_Vsf_equals_Vw(q8_reduce_tail_groups(wq + off, x0 + off, rem));
                    HVX_Vector d1 = Q6_Vsf_equals_Vw(q8_reduce_tail_groups(wq + off, x1 + off, rem));
                    HVX_Vector d2 = Q6_Vsf_equals_Vw(q8_reduce_tail_groups(wq + off, x2 + off, rem));
                    HVX_Vector s_sf = ws[nfull], b_sf = wb[nfull];
                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 0] + nfull * 32))),
                                                                       Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 0] + nfull * 32))));
                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 1] + nfull * 32))),
                                                                       Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 1] + nfull * 32))));
                    acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_l[b + 2] + nfull * 32))),
                                                                       Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_l[b + 2] + nfull * 32))));
                }
                Y[(size_t)(b + 0) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc0);
                Y[(size_t)(b + 1) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc1);
                Y[(size_t)(b + 2) * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc2);
            }
            for (; b < B; b++) {
                HVX_Vector acc = Q6_V_vzero();
                const HVX_Vector *x0 = (const HVX_Vector *)g_sc->xq_l[b];
                for (int c = 0; c < nfull; c++) {
                    HVX_Vector d0 = Q6_Vsf_equals_Vw(q8_reduce_32groups(wq + c * 16, x0 + c * 16));
                    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, Q6_Vsf_vmpy_VsfVsf(ws[c], *(const HVX_Vector *)(g_sc->xsc_l[b] + c * 32))),
                                                                     Q6_Vsf_vmpy_VsfVsf(wb[c], *(const HVX_Vector *)(g_sc->xsx_l[b] + c * 32))));
                }
                if (rem > 0) {
                    int off = nfull * 16;
                    HVX_Vector d0 = Q6_Vsf_equals_Vw(q8_reduce_tail_groups(wq + off, x0 + off, rem));
                    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, Q6_Vsf_vmpy_VsfVsf(ws[nfull], *(const HVX_Vector *)(g_sc->xsc_l[b] + nfull * 32))),
                                                                     Q6_Vsf_vmpy_VsfVsf(wb[nfull], *(const HVX_Vector *)(g_sc->xsx_l[b] + nfull * 32))));
                }
                Y[(size_t)b * (size_t)M + (size_t)r] = hvx_reduce_sf32(acc);
            }
        }
    }
}

/* ---------------- F3-2 + F4-1: Large-Batch VTCM Fused Single-Expert MoE (B=1..64, 0 HVX Spills!) ---------------- */
__attribute__((noinline))
static void exec_moe_l_gather(int tid) {
    const int B = (int)g_cur_moe_macro.batch;
    const uint16_t *idx = (const uint16_t *)(g_io_base + g_cur_moe_macro.x_off);
    const q4_moe_qx_t *qx_base = (const q4_moe_qx_t *)(uintptr_t)g_cur_moe_macro.qx_va;
    const int b0 = (B * tid) / N_HVX_THREADS;
    const int b1 = (B * (tid + 1)) / N_HVX_THREADS;
    for (int b = b0; b < b1; b++) {
        const q4_moe_qx_t *src = qx_base + (size_t)idx[b];
        const HVX_Vector *sev = (const HVX_Vector *)src->xev;
        const HVX_Vector *sod = (const HVX_Vector *)src->xod;
        HVX_Vector *dev = (HVX_Vector *)g_sc->xev_l[b];
        HVX_Vector *dod = (HVX_Vector *)g_sc->xod_l[b];
        for (int v = 0; v < 8; v++) {
            dev[v] = sev[v];
            dod[v] = sod[v];
        }
        *(HVX_Vector *)g_sc->xsc_l[b] = *(const HVX_Vector *)src->xsc;
        *(HVX_Vector *)g_sc->xsx_l[b] = *(const HVX_Vector *)src->xsx;
    }
}

__attribute__((noinline))
static void exec_moe_l_gu(int tid) {
    const int B = (int)g_cur_moe_macro.batch;
    const uint8_t *base = (const uint8_t *)(uintptr_t)g_cur_moe_macro.exp_va;
    const int r0 = (Q4_MOE_INTER * tid) / N_HVX_THREADS;
    const int r1 = (Q4_MOE_INTER * (tid + 1)) / N_HVX_THREADS;

    const uint8_t  *wg = base;
    const uint16_t *sg = (const uint16_t *)(wg + 524288u);
    const uint16_t *bg = (const uint16_t *)(wg + 524288u + 32768u);
    exec_q4_gemm_large_kge2048(tid, r0, r1, Q4_MOE_INTER, Q4_D, B, wg, sg, bg, g_sc->macro_g[0]);

    const uint8_t  *wu = base + Q4_EXPERT_ONE;
    const uint16_t *su = (const uint16_t *)(wu + 524288u);
    const uint16_t *bu = (const uint16_t *)(wu + 524288u + 32768u);
    exec_q4_gemm_large_kge2048(tid, r0, r1, Q4_MOE_INTER, Q4_D, B, wu, su, bu, g_sc->macro_u[0]);
}

__attribute__((noinline))
static void silu_mul_512_inplace(float *fg, const float *fu) {
    for (int v = 0; v < 16; v++) {
        HVX_Vector g = *(const HVX_Vector *)(fg + v * 32);
        HVX_Vector u = *(const HVX_Vector *)(fu + v * 32);
        HVX_Vector h = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g, hvx_fast_sigmoid_sf(g)), u);
        *(HVX_Vector *)(fg + v * 32) = h;
    }
}

__attribute__((noinline))
static void exec_moe_l_silu(int tid) {
    const int B = (int)g_cur_moe_macro.batch;
    const int b0 = (B * tid) / N_HVX_THREADS;
    const int b1 = (B * (tid + 1)) / N_HVX_THREADS;
    for (int b = b0; b < b1; b++) {
        silu_mul_512_inplace(g_sc->macro_g[b], g_sc->macro_u[b]);
        quant_q4_chunk4(g_sc->macro_g[b], 0, g_sc->xev_l[b] +   0, g_sc->xod_l[b] +   0,
                        g_sc->xsc_l[b], g_sc->xsx_l[b]);
        quant_q4_chunk4(g_sc->macro_g[b], 4, g_sc->xev_l[b] + 128, g_sc->xod_l[b] + 128,
                        g_sc->xsc_l[b], g_sc->xsx_l[b]);
        for (int k = 8; k < 32; k++) {
            g_sc->xsc_l[b][k] = g_sc->xsc_l[b][k & 7];
            g_sc->xsx_l[b][k] = g_sc->xsx_l[b][k & 7];
        }
    }
}

__attribute__((noinline))
static void exec_moe_l_down(int tid) {
    const int B = (int)g_cur_moe_macro.batch;
    const uint8_t  *wd = (const uint8_t *)(uintptr_t)g_cur_moe_macro.exp_va + 2u * Q4_EXPERT_ONE;
    const uint16_t *sd = (const uint16_t *)(wd + 524288u);
    const uint16_t *bd = (const uint16_t *)(wd + 524288u + 32768u);
    float *Y = (float *)(g_io_base + g_cur_moe_macro.y_off);
    const int r0 = (((Q4_D >> 2) * tid) / N_HVX_THREADS) << 2;
    const int r1 = (((Q4_D >> 2) * (tid + 1)) / N_HVX_THREADS) << 2;
    exec_q4_gemm_large_k512(tid, r0, r1, Q4_D, B, wd, sd, bd, Y);
}

/* ---------------- F4-2: Large-Batch VTCM Fused mHC Collapse (B=1..64, 0 mv_all DMA, 0 HVX Spills!) ---------------- */
__attribute__((noinline))
static void exec_hc_l_down(int tid) {
    const int B = (int)g_cur_hc.batch;
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.down_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.down_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.down_b_va;
    const int r0 = (256 * tid) / N_HVX_THREADS;
    const int r1 = (256 * (tid + 1)) / N_HVX_THREADS;
    /* Reuses g_sc->macro_g[0] contiguously as float[B][256] (64 KB <= 128 KB)! */
    exec_q4_gemm_large_kge2048(tid, r0, r1, 256, 8192, B, W, S, Bptr, g_sc->macro_g[0]);
}

__attribute__((noinline))
static void silu_q25_256_inplace(float *z) {
    const HVX_Vector vq = Q6_V_vsplat_R((int32_t)0x3e800000u); /* 0.25f */
    #pragma clang loop unroll(disable)
    for (int v = 0; v < 8; v++) {
        HVX_Vector x = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(z + v * 32), vq);
        *(HVX_Vector *)(z + v * 32) = Q6_Vsf_vmpy_VsfVsf(x, hvx_fast_sigmoid_sf(x));
    }
}

__attribute__((noinline))
static void exec_hc_l_silu(int tid) {
    const int B = (int)g_cur_hc.batch;
    const int b0 = (B * tid) / N_HVX_THREADS;
    const int b1 = (B * (tid + 1)) / N_HVX_THREADS;
    float *z_all = g_sc->macro_g[0];
    for (int b = b0; b < b1; b++) {
        float *zb = z_all + (size_t)b * 256u;
        silu_q25_256_inplace(zb);
        quant_q4_chunk4(zb, 0, g_sc->xev_l[b], g_sc->xod_l[b], g_sc->xsc_l[b], g_sc->xsx_l[b]);
        for (int k = 4; k < 32; k++) {
            g_sc->xsc_l[b][k] = g_sc->xsc_l[b][k & 3];
            g_sc->xsx_l[b][k] = g_sc->xsx_l[b][k & 3];
        }
    }
}

__attribute__((noinline))
static void hc_l_up8_tile(int tid, int r, int col, int B,
                          const uint8_t *W, const uint16_t *S, const uint16_t *Bptr, float (*mv_out)[32]) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const HVX_Vector vzero  = Q6_V_vzero();
    HVX_Vector *wl = (HVX_Vector *)g_sc->wl_t[tid];
    HVX_Vector *wh = (HVX_Vector *)g_sc->wh_t[tid];
    const uint8_t *wr = W + (size_t)r * 128u;
    const HVX_Vector *pw = (const HVX_Vector *)wr;
    for (int v = 0; v < 8; v++) {
        HVX_Vector wp = pw[v];
        wl[v] = Q6_V_vand_VV(wp, mask0f);
        wh[v] = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp, 4), mask0f);
    }
    HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
    HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 4u);
    for (int b = 0; b < B; b++) {
        HVX_Vector xe0 = *(const HVX_Vector *)g_sc->xev_l[b];
        HVX_Vector xo0 = *(const HVX_Vector *)g_sc->xod_l[b];
        HVX_Vector a0 = hvx_pair_sum_w(q4_unpacked_dot(wl[0], wh[0], xe0, xo0), q4_unpacked_dot(wl[1], wh[1], xe0, xo0));
        HVX_Vector a1 = hvx_pair_sum_w(q4_unpacked_dot(wl[2], wh[2], xe0, xo0), q4_unpacked_dot(wl[3], wh[3], xe0, xo0));
        HVX_Vector a2 = hvx_pair_sum_w(q4_unpacked_dot(wl[4], wh[4], xe0, xo0), q4_unpacked_dot(wl[5], wh[5], xe0, xo0));
        HVX_Vector a3 = hvx_pair_sum_w(q4_unpacked_dot(wl[6], wh[6], xe0, xo0), q4_unpacked_dot(wl[7], wh[7], xe0, xo0));
        HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
        HVX_Vector vxsc = *(const HVX_Vector *)g_sc->xsc_l[b];
        HVX_Vector vxsx = *(const HVX_Vector *)g_sc->xsx_l[b];
        HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                          Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
        HVX_Vector p8 = hvx_pair_sum_sf(hvx_pair_sum_sf(t, vzero), vzero);
        float *dst = mv_out[b] + col;
        dst[0] = hvx_extract_f32(p8, 0); dst[1] = hvx_extract_f32(p8, 1);
        dst[2] = hvx_extract_f32(p8, 2); dst[3] = hvx_extract_f32(p8, 3);
        dst[4] = hvx_extract_f32(p8, 4); dst[5] = hvx_extract_f32(p8, 5);
        dst[6] = hvx_extract_f32(p8, 6); dst[7] = hvx_extract_f32(p8, 7);
    }
}

__attribute__((noinline))
static void hc_l_sig_accum_tile32(int B, int d, int s, const float *Hn_all,
                                  float (*mv_in)[32], float (*acc)[32], float *Y) {
    /* 100% 32-lane full-HVX sigmoid + multiply-accumulate over L2-prefetched 128 B Hn_all vectors (0 spills!) */
    const size_t s_off = (size_t)s * Q4_D + (size_t)d;
    if (s == 0) {
        #pragma clang loop unroll(disable)
        for (int b = 0; b < B; b++) {
            HVX_Vector vsg = hvx_fast_sigmoid_sf(*(const HVX_Vector *)mv_in[b]);
            HVX_Vector vhn = *(const HVX_Vector *)(Hn_all + (size_t)b * 8192u + s_off);
            *(HVX_Vector *)acc[b] = Q6_Vsf_vmpy_VsfVsf(vsg, vhn);
        }
    } else if (s < 3) {
        #pragma clang loop unroll(disable)
        for (int b = 0; b < B; b++) {
            HVX_Vector vsg = hvx_fast_sigmoid_sf(*(const HVX_Vector *)mv_in[b]);
            HVX_Vector vhn = *(const HVX_Vector *)(Hn_all + (size_t)b * 8192u + s_off);
            HVX_Vector cur = *(const HVX_Vector *)acc[b];
            *(HVX_Vector *)acc[b] = Q6_Vsf_vadd_VsfVsf(cur, Q6_Vsf_vmpy_VsfVsf(vsg, vhn));
        }
    } else {
        const HVX_Vector vq = Q6_V_vsplat_R((int32_t)0x3e800000u); /* 0.25f */
        #pragma clang loop unroll(disable)
        for (int b = 0; b < B; b++) {
            HVX_Vector vsg = hvx_fast_sigmoid_sf(*(const HVX_Vector *)mv_in[b]);
            HVX_Vector vhn = *(const HVX_Vector *)(Hn_all + (size_t)b * 8192u + s_off);
            HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)acc[b], Q6_Vsf_vmpy_VsfVsf(vsg, vhn));
            *(HVX_Vector *)(Y + (size_t)b * Q4_D + (size_t)d) = Q6_Vsf_vmpy_VsfVsf(sum, vq);
        }
    }
}

__attribute__((noinline))
static void exec_hc_l_up_coll(int tid) {
    const int B = (int)g_cur_hc.batch;
    const uint8_t  *W    = (const uint8_t  *)(uintptr_t)g_cur_hc.up_w_va;
    const uint16_t *S    = (const uint16_t *)(uintptr_t)g_cur_hc.up_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.up_b_va;
    const float *Hn_all  = (const float *)(g_io_base + g_cur_hc.x_off);
    float *Y             = (float *)(g_io_base + g_cur_hc.y_off);
    float (*mv_t)[32]    = g_sc->hc_mv_t[tid];
    float (*acc_t)[32]   = g_sc->hc_acc_t[tid];

    /* 2048 / 32 = 64 tiles of 32 channels (1 full 128 B HVX vector per token, 2D L2-prefetched!) */
    const int t0 = (64 * tid) / N_HVX_THREADS;
    const int t1 = (64 * (tid + 1)) / N_HVX_THREADS;
    for (int tile = t0; tile < t1; tile++) {
        int d = tile << 5;
        for (int s = 0; s < 4; s++) {
            int r = s * Q4_D + d;
            /* Hardware 2D strided L2 prefetch of Hn_all[0..B-1][s][d..d+31] (B x 128 B = <=8 KB) behind up8! */
            hex_l2fetch(Hn_all + (size_t)s * Q4_D + (size_t)d, 128u, 32768u, (uint32_t)B);
            hex_l2fetch(W + (size_t)r * 128u, 4096u, 4096u, 1);
            hc_l_up8_tile(tid, r +  0,  0, B, W, S, Bptr, mv_t);
            hc_l_up8_tile(tid, r +  8,  8, B, W, S, Bptr, mv_t);
            hc_l_up8_tile(tid, r + 16, 16, B, W, S, Bptr, mv_t);
            hc_l_up8_tile(tid, r + 24, 24, B, W, S, Bptr, mv_t);
            hc_l_sig_accum_tile32(B, d, s, Hn_all, mv_t, acc_t, Y);
        }
    }
}

/* Helper: unpack one 512-weight (384B) Q6P chunk into 4 byte vectors u0..u3 */
static inline void q6p_unpack_chunk(const HVX_Vector *pw, HVX_Vector m3f, HVX_Vector m3f00,
                                    HVX_Vector m3f0000, HVX_Vector m3f000000,
                                    HVX_Vector *u0o, HVX_Vector *u1o, HVX_Vector *u2o, HVX_Vector *u3o) {
    HVX_Vector w0 = pw[0], w1 = pw[1], w2 = pw[2];
    HVX_Vector u0 = Q6_V_vand_VV(w0, m3f);
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 2), m3f00));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 4), m3f0000));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 6), m3f000000));

    HVX_Vector b5 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w0, 30), Q6_Vw_vasl_VwR(w1, 2));
    HVX_Vector u1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 24), m3f);
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b5, 8), m3f00));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 12), m3f0000));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 14), m3f000000));

    HVX_Vector b10 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w1, 28), Q6_Vw_vasl_VwR(w2, 4));
    HVX_Vector u2 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 16), m3f);
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 14), m3f00));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b10, 16), m3f0000));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w2, 22), m3f000000));

    HVX_Vector u3 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 8), m3f);
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m3f00));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 4), m3f0000));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 2), m3f000000));
    *u0o = u0; *u1o = u1; *u2o = u2; *u3o = u3;
}

/* Streaming B=2 chunk helper: consumes u0..u3 immediately -> max ~8 temp regs, ZERO HVX spills! */
static inline void q6p_chunk8_dot_b2(const HVX_Vector *pw, const HVX_Vector *xq0, const HVX_Vector *xq1,
                                     HVX_Vector m3f, HVX_Vector m3f00, HVX_Vector m3f0000, HVX_Vector m3f000000,
                                     HVX_Vector *d0o, HVX_Vector *d1o) {
    HVX_Vector w0 = pw[0];
    HVX_Vector u0 = Q6_V_vand_VV(w0, m3f);
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 2), m3f00));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 4), m3f0000));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 6), m3f000000));
    HVX_Vector d0 = Q6_Vw_vrmpy_VubVb(u0, xq0[0]);
    HVX_Vector d1 = Q6_Vw_vrmpy_VubVb(u0, xq1[0]);

    HVX_Vector w1 = pw[1];
    HVX_Vector b5 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w0, 30), Q6_Vw_vasl_VwR(w1, 2));
    HVX_Vector u1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 24), m3f);
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b5, 8), m3f00));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 12), m3f0000));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 14), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u1, xq0[1]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u1, xq1[1]);

    HVX_Vector w2 = pw[2];
    HVX_Vector b10 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w1, 28), Q6_Vw_vasl_VwR(w2, 4));
    HVX_Vector u2 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 16), m3f);
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 14), m3f00));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b10, 16), m3f0000));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w2, 22), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u2, xq0[2]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u2, xq1[2]);

    HVX_Vector u3 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 8), m3f);
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m3f00));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 4), m3f0000));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 2), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u3, xq0[3]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u3, xq1[3]);
    *d0o = d0; *d1o = d1;
}

/* Streaming B=3 chunk helper: consumes u0..u3 immediately -> ZERO HVX spills! */
static inline void q6p_chunk8_dot_b3(const HVX_Vector *pw,
                                     const HVX_Vector *xq0, const HVX_Vector *xq1, const HVX_Vector *xq2,
                                     HVX_Vector m3f, HVX_Vector m3f00, HVX_Vector m3f0000, HVX_Vector m3f000000,
                                     HVX_Vector *d0o, HVX_Vector *d1o, HVX_Vector *d2o) {
    HVX_Vector w0 = pw[0];
    HVX_Vector u0 = Q6_V_vand_VV(w0, m3f);
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 2), m3f00));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 4), m3f0000));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 6), m3f000000));
    HVX_Vector d0 = Q6_Vw_vrmpy_VubVb(u0, xq0[0]);
    HVX_Vector d1 = Q6_Vw_vrmpy_VubVb(u0, xq1[0]);
    HVX_Vector d2 = Q6_Vw_vrmpy_VubVb(u0, xq2[0]);

    HVX_Vector w1 = pw[1];
    HVX_Vector b5 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w0, 30), Q6_Vw_vasl_VwR(w1, 2));
    HVX_Vector u1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 24), m3f);
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b5, 8), m3f00));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 12), m3f0000));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 14), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u1, xq0[1]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u1, xq1[1]);
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, u1, xq2[1]);

    HVX_Vector w2 = pw[2];
    HVX_Vector b10 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w1, 28), Q6_Vw_vasl_VwR(w2, 4));
    HVX_Vector u2 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 16), m3f);
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 14), m3f00));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b10, 16), m3f0000));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w2, 22), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u2, xq0[2]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u2, xq1[2]);
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, u2, xq2[2]);

    HVX_Vector u3 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 8), m3f);
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m3f00));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 4), m3f0000));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 2), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u3, xq0[3]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u3, xq1[3]);
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, u3, xq2[3]);
    *d0o = d0; *d1o = d1; *d2o = d2;
}

static inline void q6p_chunk8_dot_b4(const HVX_Vector *pw,
                                     const HVX_Vector *xq0, const HVX_Vector *xq1,
                                     const HVX_Vector *xq2, const HVX_Vector *xq3,
                                     HVX_Vector m3f, HVX_Vector m3f00, HVX_Vector m3f0000, HVX_Vector m3f000000,
                                     HVX_Vector *d0o, HVX_Vector *d1o, HVX_Vector *d2o, HVX_Vector *d3o) {
    HVX_Vector w0 = pw[0];
    HVX_Vector u0 = Q6_V_vand_VV(w0, m3f);
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 2), m3f00));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 4), m3f0000));
    u0 = Q6_V_vor_VV(u0, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w0, 6), m3f000000));
    HVX_Vector d0 = Q6_Vw_vrmpy_VubVb(u0, xq0[0]);
    HVX_Vector d1 = Q6_Vw_vrmpy_VubVb(u0, xq1[0]);
    HVX_Vector d2 = Q6_Vw_vrmpy_VubVb(u0, xq2[0]);
    HVX_Vector d3 = Q6_Vw_vrmpy_VubVb(u0, xq3[0]);

    HVX_Vector w1 = pw[1];
    HVX_Vector b5 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w0, 30), Q6_Vw_vasl_VwR(w1, 2));
    HVX_Vector u1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w0, 24), m3f);
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b5, 8), m3f00));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 12), m3f0000));
    u1 = Q6_V_vor_VV(u1, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w1, 14), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u1, xq0[1]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u1, xq1[1]);
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, u1, xq2[1]);
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, u1, xq3[1]);

    HVX_Vector w2 = pw[2];
    HVX_Vector b10 = Q6_V_vor_VV(Q6_Vuw_vlsr_VuwR(w1, 28), Q6_Vw_vasl_VwR(w2, 4));
    HVX_Vector u2 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 16), m3f);
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w1, 14), m3f00));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(b10, 16), m3f0000));
    u2 = Q6_V_vor_VV(u2, Q6_V_vand_VV(Q6_Vw_vasl_VwR(w2, 22), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u2, xq0[2]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u2, xq1[2]);
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, u2, xq2[2]);
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, u2, xq3[2]);

    HVX_Vector u3 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 8), m3f);
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 6), m3f00));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 4), m3f0000));
    u3 = Q6_V_vor_VV(u3, Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(w2, 2), m3f000000));
    d0 = Q6_Vw_vrmpyacc_VwVubVb(d0, u3, xq0[3]);
    d1 = Q6_Vw_vrmpyacc_VwVubVb(d1, u3, xq1[3]);
    d2 = Q6_Vw_vrmpyacc_VwVubVb(d2, u3, xq2[3]);
    d3 = Q6_Vw_vrmpyacc_VwVubVb(d3, u3, xq3[3]);
    *d0o = d0; *d1o = d1; *d2o = d2; *d3o = d3;
}

/* Cold-branch Top-48 min-replace (scalar-only inline so LLVM preserves all HVX regs with 0 spills!) */
static inline void top48_insert(q4_top_ent_t *arr, float *thresh, int *min_idx, int32_t id, float val) {
    arr[*min_idx].id  = id;
    arr[*min_idx].val = val;
    float mv = arr[0].val;
    int   mi = 0;
    for (int k = 1; k < Q4_LM_TOPK; k++) {
        if (arr[k].val < mv) { mv = arr[k].val; mi = k; }
    }
    *thresh  = mv;
    *min_idx = mi;
}

__attribute__((noinline))
static void exec_q6p_top48_b1(int tid) {
    const HVX_Vector m3f       = Q6_V_vsplat_R(0x0000003f);
    const HVX_Vector m3f00     = Q6_V_vsplat_R(0x00003f00);
    const HVX_Vector m3f0000   = Q6_V_vsplat_R(0x003f0000);
    const HVX_Vector m3f000000 = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector vxsc      = *(const HVX_Vector *)g_sc->xsc;
    const HVX_Vector vxsx      = *(const HVX_Vector *)g_sc->xsx;
    const HVX_Vector *xq_vtcm  = (const HVX_Vector *)g_sc->xq6p;

    q4_top_ent_t *arr0 = g_sc->lm_top[tid][0];
    for (int k = 0; k < Q4_LM_TOPK; k++) { arr0[k].id = -1; arr0[k].val = -1e30f; }
    float th0 = -1e30f;
    int   mi0 = 0;

    int32_t row_base = 0;
    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        const int r0 = (M * tid) / N_HVX_THREADS;
        const int r1 = (M * (tid + 1)) / N_HVX_THREADS;
        for (int r = r0; r < r1; r++) {
            const uint8_t *wr = W + (size_t)r * 1536u;
            if (r + 12 < r1) hex_l2fetch(wr + 12u * 1536u, 1536u, 1536u, 1);
            if (((r - r0) & 3) == 0 && r + 16 < r1) {
                hex_l2fetch(S + (size_t)(r + 16) * 32u, 256u, 256u, 1);
                hex_l2fetch(B + (size_t)(r + 16) * 32u, 256u, 256u, 1);
            }
            const HVX_Vector *pw = (const HVX_Vector *)wr;
            HVX_Vector d_prev = Q6_V_vzero(), p_lo = Q6_V_vzero(), vdot = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 4; c++) {
                HVX_Vector d = q6p_chunk8_dot(pw + c * 3, xq_vtcm + c * 4, m3f, m3f00, m3f0000, m3f000000);
                if ((c & 1) == 0) d_prev = d;
                else if (c == 1) p_lo = hvx_pair_sum_w(d_prev, d);
                else vdot = hvx_pair_sum_w(p_lo, hvx_pair_sum_w(d_prev, d));
            }
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(vdot);
            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 32u);
            HVX_Vector tv = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                               Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
            float val = hvx_reduce_sf32(tv);
            if (__builtin_expect(val > th0, 0)) top48_insert(arr0, &th0, &mi0, row_base + r, val);
        }
        row_base += M;
    }
}

__attribute__((noinline))
static void exec_q6p_top48_b2(int tid) {
    const HVX_Vector m3f       = Q6_V_vsplat_R(0x0000003f);
    const HVX_Vector m3f00     = Q6_V_vsplat_R(0x00003f00);
    const HVX_Vector m3f0000   = Q6_V_vsplat_R(0x003f0000);
    const HVX_Vector m3f000000 = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector *xq0      = (const HVX_Vector *)g_sc->xq6p_b[0];
    const HVX_Vector *xq1      = (const HVX_Vector *)g_sc->xq6p_b[1];

    q4_top_ent_t *arr0 = g_sc->lm_top[tid][0], *arr1 = g_sc->lm_top[tid][1];
    for (int k = 0; k < Q4_LM_TOPK; k++) {
        arr0[k].id = -1; arr0[k].val = -1e30f;
        arr1[k].id = -1; arr1[k].val = -1e30f;
    }
    float th0 = -1e30f, th1 = -1e30f;
    int   mi0 = 0,      mi1 = 0;

    int32_t row_base = 0;
    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        const int r0 = (M * tid) / N_HVX_THREADS;
        const int r1 = (M * (tid + 1)) / N_HVX_THREADS;
        for (int r = r0; r < r1; r++) {
            const uint8_t *wr = W + (size_t)r * 1536u;
            if (r + 12 < r1) hex_l2fetch(wr + 12u * 1536u, 1536u, 1536u, 1);
            if (((r - r0) & 3) == 0 && r + 16 < r1) {
                hex_l2fetch(S + (size_t)(r + 16) * 32u, 256u, 256u, 1);
                hex_l2fetch(B + (size_t)(r + 16) * 32u, 256u, 256u, 1);
            }
            const HVX_Vector *pw = (const HVX_Vector *)wr;
            HVX_Vector d0_p = Q6_V_vzero(), d1_p = Q6_V_vzero();
            HVX_Vector p0_lo = Q6_V_vzero(), p1_lo = Q6_V_vzero();
            HVX_Vector vdot0 = Q6_V_vzero(), vdot1 = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 4; c++) {
                HVX_Vector d0, d1;
                q6p_chunk8_dot_b2(pw + c * 3, xq0 + c * 4, xq1 + c * 4, m3f, m3f00, m3f0000, m3f000000, &d0, &d1);
                if ((c & 1) == 0) { d0_p = d0; d1_p = d1; }
                else if (c == 1) { p0_lo = hvx_pair_sum_w(d0_p, d0); p1_lo = hvx_pair_sum_w(d1_p, d1); }
                else { vdot0 = hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(d0_p, d0)); vdot1 = hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(d1_p, d1)); }
            }
            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 32u);
            float v0 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot0), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[0])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[0])));
            float v1 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot1), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[1])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[1])));
            int32_t gid = row_base + r;
            if (__builtin_expect(v0 > th0, 0)) top48_insert(arr0, &th0, &mi0, gid, v0);
            if (__builtin_expect(v1 > th1, 0)) top48_insert(arr1, &th1, &mi1, gid, v1);
        }
        row_base += M;
    }
}

__attribute__((noinline))
static void exec_q6p_top48_b3(int tid) {
    const HVX_Vector m3f       = Q6_V_vsplat_R(0x0000003f);
    const HVX_Vector m3f00     = Q6_V_vsplat_R(0x00003f00);
    const HVX_Vector m3f0000   = Q6_V_vsplat_R(0x003f0000);
    const HVX_Vector m3f000000 = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector *xq0      = (const HVX_Vector *)g_sc->xq6p_b[0];
    const HVX_Vector *xq1      = (const HVX_Vector *)g_sc->xq6p_b[1];
    const HVX_Vector *xq2      = (const HVX_Vector *)g_sc->xq6p_b[2];

    q4_top_ent_t *arr0 = g_sc->lm_top[tid][0], *arr1 = g_sc->lm_top[tid][1], *arr2 = g_sc->lm_top[tid][2];
    for (int k = 0; k < Q4_LM_TOPK; k++) {
        arr0[k].id = -1; arr0[k].val = -1e30f;
        arr1[k].id = -1; arr1[k].val = -1e30f;
        arr2[k].id = -1; arr2[k].val = -1e30f;
    }
    float th0 = -1e30f, th1 = -1e30f, th2 = -1e30f;
    int   mi0 = 0,      mi1 = 0,      mi2 = 0;

    int32_t row_base = 0;
    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        const int r0 = (M * tid) / N_HVX_THREADS;
        const int r1 = (M * (tid + 1)) / N_HVX_THREADS;
        for (int r = r0; r < r1; r++) {
            const uint8_t *wr = W + (size_t)r * 1536u;
            if (r + 12 < r1) hex_l2fetch(wr + 12u * 1536u, 1536u, 1536u, 1);
            if (((r - r0) & 3) == 0 && r + 16 < r1) {
                hex_l2fetch(S + (size_t)(r + 16) * 32u, 256u, 256u, 1);
                hex_l2fetch(B + (size_t)(r + 16) * 32u, 256u, 256u, 1);
            }
            const HVX_Vector *pw = (const HVX_Vector *)wr;
            HVX_Vector d0_p = Q6_V_vzero(), d1_p = Q6_V_vzero(), d2_p = Q6_V_vzero();
            HVX_Vector p0_lo = Q6_V_vzero(), p1_lo = Q6_V_vzero(), p2_lo = Q6_V_vzero();
            HVX_Vector vdot0 = Q6_V_vzero(), vdot1 = Q6_V_vzero(), vdot2 = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 4; c++) {
                HVX_Vector d0, d1, d2;
                q6p_chunk8_dot_b3(pw + c * 3, xq0 + c * 4, xq1 + c * 4, xq2 + c * 4,
                                  m3f, m3f00, m3f0000, m3f000000, &d0, &d1, &d2);
                if ((c & 1) == 0) { d0_p = d0; d1_p = d1; d2_p = d2; }
                else if (c == 1) {
                    p0_lo = hvx_pair_sum_w(d0_p, d0);
                    p1_lo = hvx_pair_sum_w(d1_p, d1);
                    p2_lo = hvx_pair_sum_w(d2_p, d2);
                } else {
                    vdot0 = hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(d0_p, d0));
                    vdot1 = hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(d1_p, d1));
                    vdot2 = hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(d2_p, d2));
                }
            }
            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 32u);
            float v0 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot0), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[0])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[0])));
            float v1 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot1), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[1])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[1])));
            float v2 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot2), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[2])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[2])));
            int32_t gid = row_base + r;
            if (__builtin_expect(v0 > th0, 0)) top48_insert(arr0, &th0, &mi0, gid, v0);
            if (__builtin_expect(v1 > th1, 0)) top48_insert(arr1, &th1, &mi1, gid, v1);
            if (__builtin_expect(v2 > th2, 0)) top48_insert(arr2, &th2, &mi2, gid, v2);
        }
        row_base += M;
    }
}

__attribute__((noinline))
static void exec_q6p_top48_b4(int tid) {
    const HVX_Vector m3f       = Q6_V_vsplat_R(0x0000003f);
    const HVX_Vector m3f00     = Q6_V_vsplat_R(0x00003f00);
    const HVX_Vector m3f0000   = Q6_V_vsplat_R(0x003f0000);
    const HVX_Vector m3f000000 = Q6_V_vsplat_R(0x3f000000);
    const HVX_Vector *xq0      = (const HVX_Vector *)g_sc->xq6p_b[0];
    const HVX_Vector *xq1      = (const HVX_Vector *)g_sc->xq6p_b[1];
    const HVX_Vector *xq2      = (const HVX_Vector *)g_sc->xq6p_b[2];
    const HVX_Vector *xq3      = (const HVX_Vector *)g_sc->xq6p_b[3];

    q4_top_ent_t *arr0 = g_sc->lm_top[tid][0], *arr1 = g_sc->lm_top[tid][1];
    q4_top_ent_t *arr2 = g_sc->lm_top[tid][2], *arr3 = g_sc->lm_top[tid][3];
    for (int k = 0; k < Q4_LM_TOPK; k++) {
        arr0[k].id = -1; arr0[k].val = -1e30f;
        arr1[k].id = -1; arr1[k].val = -1e30f;
        arr2[k].id = -1; arr2[k].val = -1e30f;
        arr3[k].id = -1; arr3[k].val = -1e30f;
    }
    float th0 = -1e30f, th1 = -1e30f, th2 = -1e30f, th3 = -1e30f;
    int   mi0 = 0,      mi1 = 0,      mi2 = 0,      mi3 = 0;

    int32_t row_base = 0;
    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *B = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        const int r0 = (M * tid) / N_HVX_THREADS;
        const int r1 = (M * (tid + 1)) / N_HVX_THREADS;
        for (int r = r0; r < r1; r++) {
            const uint8_t *wr = W + (size_t)r * 1536u;
            if (r + 12 < r1) hex_l2fetch(wr + 12u * 1536u, 1536u, 1536u, 1);
            if (((r - r0) & 3) == 0 && r + 16 < r1) {
                hex_l2fetch(S + (size_t)(r + 16) * 32u, 256u, 256u, 1);
                hex_l2fetch(B + (size_t)(r + 16) * 32u, 256u, 256u, 1);
            }
            const HVX_Vector *pw = (const HVX_Vector *)wr;
            HVX_Vector d0_p = Q6_V_vzero(), d1_p = Q6_V_vzero(), d2_p = Q6_V_vzero(), d3_p = Q6_V_vzero();
            HVX_Vector p0_lo = Q6_V_vzero(), p1_lo = Q6_V_vzero(), p2_lo = Q6_V_vzero(), p3_lo = Q6_V_vzero();
            HVX_Vector vdot0 = Q6_V_vzero(), vdot1 = Q6_V_vzero(), vdot2 = Q6_V_vzero(), vdot3 = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 4; c++) {
                HVX_Vector d0, d1, d2, d3;
                q6p_chunk8_dot_b4(pw + c * 3, xq0 + c * 4, xq1 + c * 4, xq2 + c * 4, xq3 + c * 4,
                                  m3f, m3f00, m3f0000, m3f000000, &d0, &d1, &d2, &d3);
                if ((c & 1) == 0) { d0_p = d0; d1_p = d1; d2_p = d2; d3_p = d3; }
                else if (c == 1) {
                    p0_lo = hvx_pair_sum_w(d0_p, d0);
                    p1_lo = hvx_pair_sum_w(d1_p, d1);
                    p2_lo = hvx_pair_sum_w(d2_p, d2);
                    p3_lo = hvx_pair_sum_w(d3_p, d3);
                } else {
                    vdot0 = hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(d0_p, d0));
                    vdot1 = hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(d1_p, d1));
                    vdot2 = hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(d2_p, d2));
                    vdot3 = hvx_pair_sum_w(p3_lo, hvx_pair_sum_w(d3_p, d3));
                }
            }
            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(B + (size_t)r * 32u);
            float v0 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot0), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[0])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[0])));
            float v1 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot1), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[1])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[1])));
            float v2 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot2), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[2])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[2])));
            float v3 = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vdot3), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[3])),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[3])));
            int32_t gid = row_base + r;
            if (__builtin_expect(v0 > th0, 0)) top48_insert(arr0, &th0, &mi0, gid, v0);
            if (__builtin_expect(v1 > th1, 0)) top48_insert(arr1, &th1, &mi1, gid, v1);
            if (__builtin_expect(v2 > th2, 0)) top48_insert(arr2, &th2, &mi2, gid, v2);
            if (__builtin_expect(v3 > th3, 0)) top48_insert(arr3, &th3, &mi3, gid, v3);
        }
        row_base += M;
    }
}

__attribute__((noinline))
static void exec_q6p_top48_gen(int tid, int B) {
    const HVX_Vector m3f       = Q6_V_vsplat_R(0x0000003f);
    const HVX_Vector m3f00     = Q6_V_vsplat_R(0x00003f00);
    const HVX_Vector m3f0000   = Q6_V_vsplat_R(0x003f0000);
    const HVX_Vector m3f000000 = Q6_V_vsplat_R(0x3f000000);

    float th[4];
    int   mi[4];
    for (int b = 0; b < B; b++) {
        for (int k = 0; k < Q4_LM_TOPK; k++) { g_sc->lm_top[tid][b][k].id = -1; g_sc->lm_top[tid][b][k].val = -1e30f; }
        th[b] = -1e30f; mi[b] = 0;
    }

    int32_t row_base = 0;
    for (uint32_t m = 0; m < g_cur_gemv.n_mats; m++) {
        const int M = (int)g_cur_gemv.mats[m].out_dim;
        const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[m].w_va;
        const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].s_va;
        const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[m].b_va;
        const int r0 = (M * tid) / N_HVX_THREADS;
        const int r1 = (M * (tid + 1)) / N_HVX_THREADS;
        for (int r = r0; r < r1; r++) {
            const uint8_t *wr = W + (size_t)r * 1536u;
            if (r + 8 < r1) hex_l2fetch(wr + 8u * 1536u, 1536u, 1536u, 1);
            const HVX_Vector *pw = (const HVX_Vector *)wr;
            HVX_Vector plo[4], phi[4], tmp[4];
            for (int half = 0; half < 2; half++) {
                for (int sub = 0; sub < 2; sub++) {
                    int c = half * 2 + sub;
                    HVX_Vector u0, u1, u2, u3;
                    q6p_unpack_chunk(pw + c * 3, m3f, m3f00, m3f0000, m3f000000, &u0, &u1, &u2, &u3);
                    for (int b = 0; b < B; b++) {
                        HVX_Vector d = Q6_Vw_vrmpy_VubVb(u0, *(const HVX_Vector *)g_sc->xq6p_b[b][c][0]);
                        d = Q6_Vw_vrmpyacc_VwVubVb(d, u1, *(const HVX_Vector *)g_sc->xq6p_b[b][c][1]);
                        d = Q6_Vw_vrmpyacc_VwVubVb(d, u2, *(const HVX_Vector *)g_sc->xq6p_b[b][c][2]);
                        d = Q6_Vw_vrmpyacc_VwVubVb(d, u3, *(const HVX_Vector *)g_sc->xq6p_b[b][c][3]);
                        if (sub == 0) tmp[b] = d;
                        else if (half == 0) plo[b] = hvx_pair_sum_w(tmp[b], d);
                        else phi[b] = hvx_pair_sum_w(tmp[b], d);
                    }
                }
            }
            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 32u);
            int32_t gid = row_base + r;
            for (int b = 0; b < B; b++) {
                float val = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hvx_pair_sum_w(plo[b], phi[b])), Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[b])),
                    Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[b])));
                if (__builtin_expect(val > th[b], 0)) top48_insert(g_sc->lm_top[tid][b], &th[b], &mi[b], gid, val);
            }
        }
        row_base += M;
    }
}

__attribute__((noinline))
static void exec_q6p_top48(int tid) {
    const int B = (int)g_cur_gemv.batch;
    if (B == 1) exec_q6p_top48_b1(tid);
    else if (B == 2) exec_q6p_top48_b2(tid);
    else if (B == 3) exec_q6p_top48_b3(tid);
    else if (B == 4) exec_q6p_top48_b4(tid);
    else exec_q6p_top48_gen(tid, B);
}

/* ---------------- Kernel 6: Pure-HVX Batched Planar 6-bit LM Head (ZERO-SPILL B=2 Fast Path + B=3..4!) ---------------- */
__attribute__((noinline))
static void exec_q6p_gemm(int tid) {
    const int M = (int)g_cur_gemv.mats[0].out_dim;
    const int B = (int)g_cur_gemv.batch;
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_gemv.mats[0].w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[0].s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_gemv.mats[0].b_va;
    float *Y = (float *)(g_io_base + g_cur_gemv.mats[0].y_off);

    const HVX_Vector m3f       = Q6_V_vsplat_R(0x0000003f);
    const HVX_Vector m3f00     = Q6_V_vsplat_R(0x00003f00);
    const HVX_Vector m3f0000   = Q6_V_vsplat_R(0x003f0000);
    const HVX_Vector m3f000000 = Q6_V_vsplat_R(0x3f000000);

    const int r0 = (M * tid) / N_HVX_THREADS;
    const int r1 = (M * (tid + 1)) / N_HVX_THREADS;

    if (B == 2) {
        /* ZERO-SPILL B=2 LM Head: streams u0..u3 + reads xq6p_b directly from 1-cycle VTCM! */
        const HVX_Vector vxsc0 = *(const HVX_Vector *)g_sc->xsc_b[0];
        const HVX_Vector vxsx0 = *(const HVX_Vector *)g_sc->xsx_b[0];
        const HVX_Vector vxsc1 = *(const HVX_Vector *)g_sc->xsc_b[1];
        const HVX_Vector vxsx1 = *(const HVX_Vector *)g_sc->xsx_b[1];

        const HVX_Vector *xq0 = (const HVX_Vector *)g_sc->xq6p_b[0];
        const HVX_Vector *xq1 = (const HVX_Vector *)g_sc->xq6p_b[1];
        for (int r = r0; r < r1; r++) {
            const uint8_t *wr = W + (size_t)r * 1536u;
            if (r + 8 < r1) hex_l2fetch(wr + 8u * 1536u, 1536u, 1536u, 1);
            const HVX_Vector *pw = (const HVX_Vector *)wr;

            HVX_Vector d0_p = Q6_V_vzero(), d1_p = Q6_V_vzero();
            HVX_Vector p0_lo = Q6_V_vzero(), p1_lo = Q6_V_vzero();
            HVX_Vector vdot0 = Q6_V_vzero(), vdot1 = Q6_V_vzero();
            #pragma clang loop unroll(disable)
            for (int c = 0; c < 4; c++) {
                HVX_Vector d0, d1;
                q6p_chunk8_dot_b2(pw + c * 3, xq0 + c * 4, xq1 + c * 4, m3f, m3f00, m3f0000, m3f000000, &d0, &d1);
                if ((c & 1) == 0) { d0_p = d0; d1_p = d1; }
                else if (c == 1) { p0_lo = hvx_pair_sum_w(d0_p, d0); p1_lo = hvx_pair_sum_w(d1_p, d1); }
                else { vdot0 = hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(d0_p, d0)); vdot1 = hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(d1_p, d1)); }
            }

            HVX_Vector d0_sf = Q6_Vsf_equals_Vw(vdot0);
            HVX_Vector d1_sf = Q6_Vsf_equals_Vw(vdot1);
            HVX_Vector s_sf  = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
            HVX_Vector b_sf  = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 32u);
            HVX_Vector t0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc0)), Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx0));
            HVX_Vector t1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc1)), Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx1));
            Y[(size_t)r]             = hvx_reduce_sf32(t0);
            Y[(size_t)M + (size_t)r] = hvx_reduce_sf32(t1);
        }
        return;
    }

    /* Generic B=3..4 path: eager pair merge cuts live vectors from 16 to 8! */
    for (int r = r0; r < r1; r++) {
        const uint8_t *wr = W + (size_t)r * 1536u;
        if (r + 8 < r1) hex_l2fetch(wr + 8u * 1536u, 1536u, 1536u, 1);
        const HVX_Vector *pw = (const HVX_Vector *)wr;
        HVX_Vector plo[4], phi[4], tmp[4];
        for (int half = 0; half < 2; half++) {
            for (int sub = 0; sub < 2; sub++) {
                int c = half * 2 + sub;
                HVX_Vector u0, u1, u2, u3;
                q6p_unpack_chunk(pw + c * 3, m3f, m3f00, m3f0000, m3f000000, &u0, &u1, &u2, &u3);
                for (int b = 0; b < B; b++) {
                    HVX_Vector d = Q6_Vw_vrmpy_VubVb(u0, *(const HVX_Vector *)g_sc->xq6p_b[b][c][0]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, u1, *(const HVX_Vector *)g_sc->xq6p_b[b][c][1]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, u2, *(const HVX_Vector *)g_sc->xq6p_b[b][c][2]);
                    d = Q6_Vw_vrmpyacc_VwVubVb(d, u3, *(const HVX_Vector *)g_sc->xq6p_b[b][c][3]);
                    if (sub == 0) tmp[b] = d;
                    else if (half == 0) plo[b] = hvx_pair_sum_w(tmp[b], d);
                    else phi[b] = hvx_pair_sum_w(tmp[b], d);
                }
            }
        }
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 32u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 32u);
        for (int b = 0; b < B; b++) {
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(plo[b], phi[b]));
            HVX_Vector vxsc = *(const HVX_Vector *)g_sc->xsc_b[b];
            HVX_Vector vxsx = *(const HVX_Vector *)g_sc->xsx_b[b];
            HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                                              Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
            Y[(size_t)b * (size_t)M + (size_t)r] = hvx_reduce_sf32(t);
        }
    }
}

/* ---------------- Kernel 7: Batched Fused mHC (B=2..4, 1x DDR Read for hc_down/up/inject!) ---------------- */
__attribute__((noinline))
static void exec_quant_hc_batch(int tid) {
    const int B = (int)g_cur_hc.batch;
    const int also_linear = (g_cur_hc.inj_w_va != 0u);
    const int n4 = 8192 >> 8; /* 32 chunks of 4 groups = 256 floats */
    const int total = B * n4;
    const int j0 = (total * tid) / N_HVX_THREADS;
    const int j1 = (total * (tid + 1)) / N_HVX_THREADS;
    const float *x_all = g_hc_hn_override ? g_hc_hn_override : (const float *)(g_io_base + g_cur_hc.x_off);
    for (int j = j0; j < j1; j++) {
        int b = j / n4;
        int c = j % n4;
        int g0 = c * 4;
        const float *xb = x_all + (size_t)b * 8192u;
        HVX_Vector ev[4], od[4], q0v[4], q1v[4];
        for (int k = 0; k < 4; k++) {
            hvx_quant_group64(xb + (g0 + k) * 64, &q0v[k], &q1v[k], &g_sc->xsc_b[b][g0 + k], &g_sc->xsx_b[b][g0 + k]);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(q1v[k], q0v[k], -4);
            ev[k] = Q6_V_lo_W(eo);
            od[k] = Q6_V_hi_W(eo);
        }
        *(HVX_Vector *)(g_sc->xev_b[b] + c * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(ev[3], ev[2]), Q6_Vh_vpacke_VwVw(ev[1], ev[0]));
        *(HVX_Vector *)(g_sc->xod_b[b] + c * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(od[3], od[2]), Q6_Vh_vpacke_VwVw(od[1], od[0]));
        if (also_linear) {
            *(HVX_Vector *)(g_sc->xq_b[b] + c * 256 +   0) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q1v[1], q0v[1]), Q6_Vh_vpacke_VwVw(q1v[0], q0v[0]));
            *(HVX_Vector *)(g_sc->xq_b[b] + c * 256 + 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(q1v[3], q0v[3]), Q6_Vh_vpacke_VwVw(q1v[2], q0v[2]));
        }
    }
}

/* Pure-HVX SiLU(0.25*z) + Q4 deinterleaved quantize + 8x scale replicate for 256-dim hc_z_b[b] */
static inline void hvx_hc_silu_quant_256(int b) {
    const HVX_Vector vsign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half = Q6_V_vsplat_R((int32_t)0x3f000000u);
    const HVX_Vector v_q    = Q6_V_vsplat_R((int32_t)0x3e800000u); /* 0.25f */
    const HVX_Vector v_p127 = Q6_V_vsplat_R(127);
    const HVX_Vector v_m127 = Q6_V_vsplat_R(-127);
    const float *z = g_sc->hc_z_b[b];

    HVX_Vector ev[4], od[4];
    for (int k = 0; k < 4; k++) {
        HVX_Vector z0 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(z + k * 64 +  0), v_q);
        HVX_Vector z1 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(z + k * 64 + 32), v_q);
        HVX_Vector f0 = Q6_Vsf_vmpy_VsfVsf(z0, hvx_fast_sigmoid_sf(z0));
        HVX_Vector f1 = Q6_Vsf_vmpy_VsfVsf(z1, hvx_fast_sigmoid_sf(z1));

        float sum_x = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(f0, f1));
        float max_a = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vabs_Vsf(f0), Q6_Vsf_vabs_Vsf(f1)));
        float sc  = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
        float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
        g_sc->xsc_b[b][k] = sc;
        g_sc->xsx_b[b][k] = sum_x;
        for (int j = k; j < 32; j += 4) {
            g_sc->hc_xsc_rep[b][j] = sc;
            g_sc->hc_xsx_rep[b][j] = sum_x;
        }

        union { float f; int32_t i; } u; u.f = inv;
        HVX_Vector vinv = Q6_V_vsplat_R(u.i);
        HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(f0, vinv);
        HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(f1, vinv);
        HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s0, Q6_V_vor_VV(Q6_V_vand_VV(s0, vsign), v_half)));
        HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s1, Q6_V_vor_VV(Q6_V_vand_VV(s1, vsign), v_half)));
        i0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i0, v_p127), v_m127);
        i1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i1, v_p127), v_m127);
        HVX_VectorPair eo = Q6_W_vdeal_VVR(i1, i0, -4);
        ev[k] = Q6_V_lo_W(eo);
        od[k] = Q6_V_hi_W(eo);
    }
    *(HVX_Vector *)g_sc->xev_b[b] = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(ev[3], ev[2]), Q6_Vh_vpacke_VwVw(ev[1], ev[0]));
    *(HVX_Vector *)g_sc->xod_b[b] = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(od[3], od[2]), Q6_Vh_vpacke_VwVw(od[1], od[0]));
}

__attribute__((noinline))
static void exec_hc_down_batch_b2(int r0, int r1) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.down_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.down_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.down_b_va;
    const HVX_Vector *xe0_base = (const HVX_Vector *)g_sc->xev_b[0];
    const HVX_Vector *xo0_base = (const HVX_Vector *)g_sc->xod_b[0];
    const HVX_Vector *xe1_base = (const HVX_Vector *)g_sc->xev_b[1];
    const HVX_Vector *xo1_base = (const HVX_Vector *)g_sc->xod_b[1];
    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * 4096u;
        if (r + 6 < r1) hex_l2fetch(w0 + 6u * 4096u, 4096u, 4096u, 1);
        const uint16_t *s0 = S + (size_t)r * 128u, *b0 = Bptr + (size_t)r * 128u;
        if (r + 8 < r1) {
            hex_l2fetch(s0 + 8u * 128u, 256u, 256u, 1);
            hex_l2fetch(b0 + 8u * 128u, 256u, 256u, 1);
        }
        const HVX_Vector *p0 = (const HVX_Vector *)w0;
        HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
        for (int c = 0; c < 4; c++) {
            const HVX_Vector *q0  = p0 + c * 8;
            const HVX_Vector *xe0 = xe0_base + c * 8, *xo0 = xo0_base + c * 8;
            const HVX_Vector *xe1 = xe1_base + c * 8, *xo1 = xo1_base + c * 8;

            HVX_Vector wp0 = q0[0], wp1 = q0[1];
            HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[0]), h0, xo0[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[1]), h1, xo0[1]));
            HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[0]), h0, xo1[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[1]), h1, xo1[1]));
            wp0 = q0[2]; wp1 = q0[3];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a01 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[2]), h0, xo0[2]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[3]), h1, xo0[3]));
            HVX_Vector a11 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[2]), h0, xo1[2]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[3]), h1, xo1[3]));
            HVX_Vector p0_lo = hvx_pair_sum_w(a00, a01), p1_lo = hvx_pair_sum_w(a10, a11);

            wp0 = q0[4]; wp1 = q0[5];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[4]), h0, xo0[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[5]), h1, xo0[5]));
            HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[4]), h0, xo1[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[5]), h1, xo1[5]));
            wp0 = q0[6]; wp1 = q0[7];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a03 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[6]), h0, xo0[6]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[7]), h1, xo0[7]));
            HVX_Vector a13 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[6]), h0, xo1[6]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[7]), h1, xo1[7]));

            HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, a03)));
            HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, a13)));
            HVX_Vector s_sf  = hvx_load_32_bf16_as_sf(s0 + c * 32);
            HVX_Vector b_sf  = hvx_load_32_bf16_as_sf(b0 + c * 32);
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[0] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[0] + c * 32))));
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[1] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[1] + c * 32))));
        }
        g_sc->hc_z_b[0][r] = hvx_reduce_sf32(acc0);
        g_sc->hc_z_b[1][r] = hvx_reduce_sf32(acc1);
    }
}

__attribute__((noinline))
static void exec_hc_down_batch_b3(int r0, int r1) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.down_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.down_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.down_b_va;
    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * 4096u;
        if (r + 6 < r1) hex_l2fetch(w0 + 6u * 4096u, 4096u, 4096u, 1);
        const uint16_t *s0 = S + (size_t)r * 128u, *b0 = Bptr + (size_t)r * 128u;
        if (r + 8 < r1) {
            hex_l2fetch(s0 + 8u * 128u, 256u, 256u, 1);
            hex_l2fetch(b0 + 8u * 128u, 256u, 256u, 1);
        }
        const HVX_Vector *p0 = (const HVX_Vector *)w0;
        HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero();
        for (int c = 0; c < 4; c++) {
            const HVX_Vector *q0 = p0 + c * 8;
            const HVX_Vector *xe0 = (const HVX_Vector *)g_sc->xev_b[0] + c * 8, *xo0 = (const HVX_Vector *)g_sc->xod_b[0] + c * 8;
            const HVX_Vector *xe1 = (const HVX_Vector *)g_sc->xev_b[1] + c * 8, *xo1 = (const HVX_Vector *)g_sc->xod_b[1] + c * 8;
            const HVX_Vector *xe2 = (const HVX_Vector *)g_sc->xev_b[2] + c * 8, *xo2 = (const HVX_Vector *)g_sc->xod_b[2] + c * 8;

            HVX_Vector wp0 = q0[0], wp1 = q0[1];
            HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[0]), h0, xo0[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[1]), h1, xo0[1]));
            HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[0]), h0, xo1[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[1]), h1, xo1[1]));
            HVX_Vector a20 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[0]), h0, xo2[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[1]), h1, xo2[1]));
            wp0 = q0[2]; wp1 = q0[3];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[2]), h0, xo0[2]),
                                                                  Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[3]), h1, xo0[3])));
            HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[2]), h0, xo1[2]),
                                                                  Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[3]), h1, xo1[3])));
            HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[2]), h0, xo2[2]),
                                                                  Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[3]), h1, xo2[3])));

            wp0 = q0[4]; wp1 = q0[5];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[4]), h0, xo0[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[5]), h1, xo0[5]));
            HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[4]), h0, xo1[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[5]), h1, xo1[5]));
            HVX_Vector a22 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[4]), h0, xo2[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[5]), h1, xo2[5]));
            wp0 = q0[6]; wp1 = q0[7];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[6]), h0, xo0[6]),
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[7]), h1, xo0[7])))));
            HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[6]), h0, xo1[6]),
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[7]), h1, xo1[7])))));
            HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[6]), h0, xo2[6]),
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[7]), h1, xo2[7])))));

            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[0] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[0] + c * 32))));
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[1] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[1] + c * 32))));
            acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[2] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[2] + c * 32))));
        }
        g_sc->hc_z_b[0][r] = hvx_reduce_sf32(acc0);
        g_sc->hc_z_b[1][r] = hvx_reduce_sf32(acc1);
        g_sc->hc_z_b[2][r] = hvx_reduce_sf32(acc2);
    }
}

__attribute__((noinline))
static void exec_hc_down_batch_b4(int r0, int r1) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.down_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.down_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.down_b_va;
    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * 4096u;
        if (r + 6 < r1) hex_l2fetch(w0 + 6u * 4096u, 4096u, 4096u, 1);
        const uint16_t *s0 = S + (size_t)r * 128u, *b0 = Bptr + (size_t)r * 128u;
        if (r + 8 < r1) {
            hex_l2fetch(s0 + 8u * 128u, 256u, 256u, 1);
            hex_l2fetch(b0 + 8u * 128u, 256u, 256u, 1);
        }
        const HVX_Vector *p0 = (const HVX_Vector *)w0;
        HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
        for (int c = 0; c < 4; c++) {
            const HVX_Vector *q0 = p0 + c * 8;
            const HVX_Vector *xe0 = (const HVX_Vector *)g_sc->xev_b[0] + c * 8, *xo0 = (const HVX_Vector *)g_sc->xod_b[0] + c * 8;
            const HVX_Vector *xe1 = (const HVX_Vector *)g_sc->xev_b[1] + c * 8, *xo1 = (const HVX_Vector *)g_sc->xod_b[1] + c * 8;
            const HVX_Vector *xe2 = (const HVX_Vector *)g_sc->xev_b[2] + c * 8, *xo2 = (const HVX_Vector *)g_sc->xod_b[2] + c * 8;
            const HVX_Vector *xe3 = (const HVX_Vector *)g_sc->xev_b[3] + c * 8, *xo3 = (const HVX_Vector *)g_sc->xod_b[3] + c * 8;

            HVX_Vector wp0 = q0[0], wp1 = q0[1];
            HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[0]), h0, xo0[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[1]), h1, xo0[1]));
            HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[0]), h0, xo1[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[1]), h1, xo1[1]));
            HVX_Vector a20 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[0]), h0, xo2[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[1]), h1, xo2[1]));
            HVX_Vector a30 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3[0]), h0, xo3[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3[1]), h1, xo3[1]));

            wp0 = q0[2]; wp1 = q0[3];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[2]), h0, xo0[2]),
                                                                  Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[3]), h1, xo0[3])));
            HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[2]), h0, xo1[2]),
                                                                  Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[3]), h1, xo1[3])));
            HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[2]), h0, xo2[2]),
                                                                  Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[3]), h1, xo2[3])));
            HVX_Vector p3_lo = hvx_pair_sum_w(a30, hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3[2]), h0, xo3[2]),
                                                                  Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3[3]), h1, xo3[3])));

            wp0 = q0[4]; wp1 = q0[5];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[4]), h0, xo0[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[5]), h1, xo0[5]));
            HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[4]), h0, xo1[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[5]), h1, xo1[5]));
            HVX_Vector a22 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[4]), h0, xo2[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[5]), h1, xo2[5]));
            HVX_Vector a32 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3[4]), h0, xo3[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3[5]), h1, xo3[5]));

            wp0 = q0[6]; wp1 = q0[7];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[6]), h0, xo0[6]),
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[7]), h1, xo0[7])))));
            HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[6]), h0, xo1[6]),
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[7]), h1, xo1[7])))));
            HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2[6]), h0, xo2[6]),
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2[7]), h1, xo2[7])))));
            HVX_Vector d3_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p3_lo, hvx_pair_sum_w(a32, hvx_pair_sum_w(
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3[6]), h0, xo3[6]),
                Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3[7]), h1, xo3[7])))));

            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[0] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[0] + c * 32))));
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[1] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[1] + c * 32))));
            acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[2] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[2] + c * 32))));
            acc3 = Q6_Vsf_vadd_VsfVsf(acc3, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d3_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[3] + c * 32))),
                                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[3] + c * 32))));
        }
        g_sc->hc_z_b[0][r] = hvx_reduce_sf32(acc0);
        g_sc->hc_z_b[1][r] = hvx_reduce_sf32(acc1);
        g_sc->hc_z_b[2][r] = hvx_reduce_sf32(acc2);
        g_sc->hc_z_b[3][r] = hvx_reduce_sf32(acc3);
    }
}

__attribute__((noinline))
static void exec_hc_down_batch_gen(int r0, int r1, int B) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.down_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.down_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.down_b_va;
    for (int r = r0; r < r1; r++) {
        const uint8_t *w0 = W + (size_t)r * 4096u;
        if (r + 4 < r1) hex_l2fetch(w0 + 4u * 4096u, 4096u, 4096u, 1);
        const uint16_t *s0 = S + (size_t)r * 128u, *b0 = Bptr + (size_t)r * 128u;
        const HVX_Vector *p0 = (const HVX_Vector *)w0;
        for (int b = 0; b < B; b++) {
            HVX_Vector acc = Q6_V_vzero();
            const HVX_Vector *xe_b = (const HVX_Vector *)g_sc->xev_b[b];
            const HVX_Vector *xo_b = (const HVX_Vector *)g_sc->xod_b[b];
            for (int c = 0; c < 4; c++) {
                const HVX_Vector *q0 = p0 + c * 8;
                const HVX_Vector *xe = xe_b + c * 8, *xo = xo_b + c * 8;
                HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(q0[0], xe[0], xo[0], mask0f), q4_block_dot(q0[1], xe[1], xo[1], mask0f));
                HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(q0[2], xe[2], xo[2], mask0f), q4_block_dot(q0[3], xe[3], xo[3], mask0f));
                HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(q0[4], xe[4], xo[4], mask0f), q4_block_dot(q0[5], xe[5], xo[5], mask0f));
                HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(q0[6], xe[6], xo[6], mask0f), q4_block_dot(q0[7], xe[7], xo[7], mask0f));
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(s0 + c * 32);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(b0 + c * 32);
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[b] + c * 32))),
                                                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[b] + c * 32))));
            }
            g_sc->hc_z_b[b][r] = hvx_reduce_sf32(acc);
        }
    }
}

__attribute__((noinline))
static void exec_hc_down_batch(int tid) {
    const int B = (int)g_cur_hc.batch;
    const int r0 = (256 * tid) / N_HVX_THREADS;
    const int r1 = (256 * (tid + 1)) / N_HVX_THREADS;
    if (B == 2) exec_hc_down_batch_b2(r0, r1);
    else if (B == 3) exec_hc_down_batch_b3(r0, r1);
    else if (B == 4) exec_hc_down_batch_b4(r0, r1);
    else exec_hc_down_batch_gen(r0, r1, B);

    /* Threads 0..3 compute all B tokens of hc_inject (4 x 8192 Q8 g64) with 1x DDR weight read! */
    if (g_cur_hc.inj_w_va && tid < 4) {
        const HVX_Vector *pw = (const HVX_Vector *)((const uint8_t *)(uintptr_t)g_cur_hc.inj_w_va + (size_t)tid * 8192u);
        const uint16_t *si = (const uint16_t *)(uintptr_t)g_cur_hc.inj_s_va + (size_t)tid * 128u;
        const uint16_t *bi = (const uint16_t *)(uintptr_t)g_cur_hc.inj_b_va + (size_t)tid * 128u;
        float *Y_inj = (float *)(g_io_base + g_cur_hc.y_off + (size_t)B * Q4_D * 4u);
        for (int b = 0; b < B; b++) {
            const HVX_Vector *px = (const HVX_Vector *)g_sc->xq_b[b];
            HVX_Vector acc = Q6_V_vzero();
            for (int c = 0; c < 4; c++) {
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(si + c * 32);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(bi + c * 32);
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(q8_reduce_32groups(pw + c * 16, px + c * 16));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[b] + c * 32))),
                                                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[b] + c * 32))));
            }
            Y_inj[b * 4 + tid] = 2.0f * fast_sigmoid(hvx_reduce_sf32(acc) * 0.25f);
        }
    }
}

static inline void hc_up_tile8_b2(
    const HVX_Vector *pw, HVX_Vector mask0f,
    HVX_Vector xe0, HVX_Vector xo0, HVX_Vector xe1, HVX_Vector xo1,
    HVX_Vector s_sf, HVX_Vector b_sf, HVX_Vector *t0_out, HVX_Vector *t1_out) {
    HVX_Vector wp0 = pw[0], wp1 = pw[1];
    HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0));
    HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1));

    wp0 = pw[2]; wp1 = pw[3];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0)));
    HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1)));

    wp0 = pw[4]; wp1 = pw[5];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0));
    HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1));

    wp0 = pw[6]; wp1 = pw[7];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0)))));
    HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1)))));

    *t0_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[0])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[0]));
    *t1_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[1])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[1]));
}

__attribute__((noinline))
static void exec_hc_up_batch_b2(int r0, int r1) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.up_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.up_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.up_b_va;
    const HVX_Vector xe0 = *(const HVX_Vector *)g_sc->xev_b[0];
    const HVX_Vector xo0 = *(const HVX_Vector *)g_sc->xod_b[0];
    const HVX_Vector xe1 = *(const HVX_Vector *)g_sc->xev_b[1];
    const HVX_Vector xo1 = *(const HVX_Vector *)g_sc->xod_b[1];
    float *Y0 = g_sc->hc_mv_b[0], *Y1 = g_sc->hc_mv_b[1];

    int r = r0;
    for (; (r & 31) == 0 && r + 31 < r1; r += 32) {
        if (r + 64 < r1) {
            uint32_t rem_r = (uint32_t)(r1 - (r + 64));
            uint32_t sb_b = (rem_r < 32u ? rem_r : 32u) * 8u;
            hex_l2fetch(S + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
            hex_l2fetch(Bptr + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
        }
        HVX_Vector p0_lo = Q6_V_vzero(), p1_lo = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (int half = 0; half < 2; half++) {
            int rh = r + half * 16;
            HVX_Vector s0, s1, b0, b1, t0a, t1a, t0b, t1b;
            hvx_load_64_bf16_as_2sf(S + (size_t)rh * 4u, &s0, &s1);
            hvx_load_64_bf16_as_2sf(Bptr + (size_t)rh * 4u, &b0, &b1);
            if (rh + 48 < r1) hex_l2fetch(W + (size_t)(rh + 48) * 128u, 1024u, 1024u, 1);
            hc_up_tile8_b2((const HVX_Vector *)(W + (size_t)rh * 128u), mask0f, xe0, xo0, xe1, xo1, s0, b0, &t0a, &t1a);
            if (rh + 56 < r1) hex_l2fetch(W + (size_t)(rh + 56) * 128u, 1024u, 1024u, 1);
            hc_up_tile8_b2((const HVX_Vector *)(W + (size_t)(rh + 8) * 128u), mask0f, xe0, xo0, xe1, xo1, s1, b1, &t0b, &t1b);
            HVX_Vector p0 = hvx_pair_sum_sf(t0a, t0b);
            HVX_Vector p1 = hvx_pair_sum_sf(t1a, t1b);
            if (half == 0) { p0_lo = p0; p1_lo = p1; }
            else {
                *(HVX_Vector *)(Y0 + r) = hvx_pair_sum_sf(p0_lo, p0);
                *(HVX_Vector *)(Y1 + r) = hvx_pair_sum_sf(p1_lo, p1);
            }
        }
    }
    for (; r + 7 < r1; r += 8) {
        HVX_Vector t0, t1;
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 4u);
        hc_up_tile8_b2((const HVX_Vector *)(W + (size_t)r * 128u), mask0f, xe0, xo0, xe1, xo1, s_sf, b_sf, &t0, &t1);
        hvx_store8_sf(Y0 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t0, Q6_V_vzero()), Q6_V_vzero()));
        hvx_store8_sf(Y1 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t1, Q6_V_vzero()), Q6_V_vzero()));
    }
    for (; r < r1; r++) {
        HVX_Vector wp = *(const HVX_Vector *)(W + (size_t)r * 128u);
        const uint16_t *sr = S + (size_t)r * 4u, *br = Bptr + (size_t)r * 4u;
        for (int b = 0; b < 2; b++) {
            HVX_Vector d = q4_block_dot(wp, *(const HVX_Vector *)g_sc->xev_b[b], *(const HVX_Vector *)g_sc->xod_b[b], mask0f);
            HVX_Vector v4 = hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(d, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero());
            float acc = 0.0f;
            for (int g = 0; g < 4; g++) {
                int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v4, g * 4);
                acc += (bf16_to_f32(sr[g]) * g_sc->xsc_b[b][g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx_b[b][g];
            }
            g_sc->hc_mv_b[b][r] = acc;
        }
    }
}

static inline void hc_up_tile8_b3(
    const HVX_Vector *pw, HVX_Vector mask0f,
    HVX_Vector xe0, HVX_Vector xo0, HVX_Vector xe1, HVX_Vector xo1, HVX_Vector xe2, HVX_Vector xo2,
    HVX_Vector s_sf, HVX_Vector b_sf, HVX_Vector *t0_out, HVX_Vector *t1_out, HVX_Vector *t2_out) {
    HVX_Vector wp0 = pw[0], wp1 = pw[1];
    HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0));
    HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1));
    HVX_Vector a20 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2), h0, xo2),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2), h1, xo2));

    wp0 = pw[2]; wp1 = pw[3];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0)));
    HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1)));
    HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2), h0, xo2),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2), h1, xo2)));

    wp0 = pw[4]; wp1 = pw[5];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0));
    HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1));
    HVX_Vector a22 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2), h0, xo2),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2), h1, xo2));

    wp0 = pw[6]; wp1 = pw[7];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0)))));
    HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1)))));
    HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2), h0, xo2),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2), h1, xo2)))));

    *t0_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[0])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[0]));
    *t1_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[1])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[1]));
    *t2_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[2])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[2]));
}

__attribute__((noinline))
static void exec_hc_up_batch_b3(int r0, int r1) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.up_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.up_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.up_b_va;
    float *Y0 = g_sc->hc_mv_b[0], *Y1 = g_sc->hc_mv_b[1], *Y2 = g_sc->hc_mv_b[2];
    const HVX_Vector xe0 = *(const HVX_Vector *)g_sc->xev_b[0], xo0 = *(const HVX_Vector *)g_sc->xod_b[0];
    const HVX_Vector xe1 = *(const HVX_Vector *)g_sc->xev_b[1], xo1 = *(const HVX_Vector *)g_sc->xod_b[1];
    const HVX_Vector xe2 = *(const HVX_Vector *)g_sc->xev_b[2], xo2 = *(const HVX_Vector *)g_sc->xod_b[2];

    int r = r0;
    for (; (r & 31) == 0 && r + 31 < r1; r += 32) {
        if (r + 64 < r1) {
            uint32_t rem_r = (uint32_t)(r1 - (r + 64));
            uint32_t sb_b = (rem_r < 32u ? rem_r : 32u) * 8u;
            hex_l2fetch(S + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
            hex_l2fetch(Bptr + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
        }
        HVX_Vector p0_lo = Q6_V_vzero(), p1_lo = Q6_V_vzero(), p2_lo = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (int half = 0; half < 2; half++) {
            int rh = r + half * 16;
            HVX_Vector s0, s1, b0, b1, t0a, t1a, t2a, t0b, t1b, t2b;
            hvx_load_64_bf16_as_2sf(S + (size_t)rh * 4u, &s0, &s1);
            hvx_load_64_bf16_as_2sf(Bptr + (size_t)rh * 4u, &b0, &b1);
            if (rh + 48 < r1) hex_l2fetch(W + (size_t)(rh + 48) * 128u, 1024u, 1024u, 1);
            hc_up_tile8_b3((const HVX_Vector *)(W + (size_t)rh * 128u), mask0f, xe0, xo0, xe1, xo1, xe2, xo2, s0, b0, &t0a, &t1a, &t2a);
            if (rh + 56 < r1) hex_l2fetch(W + (size_t)(rh + 56) * 128u, 1024u, 1024u, 1);
            hc_up_tile8_b3((const HVX_Vector *)(W + (size_t)(rh + 8) * 128u), mask0f, xe0, xo0, xe1, xo1, xe2, xo2, s1, b1, &t0b, &t1b, &t2b);
            HVX_Vector p0 = hvx_pair_sum_sf(t0a, t0b);
            HVX_Vector p1 = hvx_pair_sum_sf(t1a, t1b);
            HVX_Vector p2 = hvx_pair_sum_sf(t2a, t2b);
            if (half == 0) { p0_lo = p0; p1_lo = p1; p2_lo = p2; }
            else {
                *(HVX_Vector *)(Y0 + r) = hvx_pair_sum_sf(p0_lo, p0);
                *(HVX_Vector *)(Y1 + r) = hvx_pair_sum_sf(p1_lo, p1);
                *(HVX_Vector *)(Y2 + r) = hvx_pair_sum_sf(p2_lo, p2);
            }
        }
    }
    for (; r + 7 < r1; r += 8) {
        HVX_Vector t0, t1, t2;
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 4u);
        hc_up_tile8_b3((const HVX_Vector *)(W + (size_t)r * 128u), mask0f, xe0, xo0, xe1, xo1, xe2, xo2, s_sf, b_sf, &t0, &t1, &t2);
        hvx_store8_sf(Y0 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t0, Q6_V_vzero()), Q6_V_vzero()));
        hvx_store8_sf(Y1 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t1, Q6_V_vzero()), Q6_V_vzero()));
        hvx_store8_sf(Y2 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t2, Q6_V_vzero()), Q6_V_vzero()));
    }
    for (; r < r1; r++) {
        HVX_Vector wp = *(const HVX_Vector *)(W + (size_t)r * 128u);
        const uint16_t *sr = S + (size_t)r * 4u, *br = Bptr + (size_t)r * 4u;
        for (int b = 0; b < 3; b++) {
            HVX_Vector d = q4_block_dot(wp, *(const HVX_Vector *)g_sc->xev_b[b], *(const HVX_Vector *)g_sc->xod_b[b], mask0f);
            HVX_Vector v4 = hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(d, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero());
            float acc = 0.0f;
            for (int g = 0; g < 4; g++) {
                int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v4, g * 4);
                acc += (bf16_to_f32(sr[g]) * g_sc->xsc_b[b][g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx_b[b][g];
            }
            g_sc->hc_mv_b[b][r] = acc;
        }
    }
}

static inline void hc_up_tile8_b4(
    const HVX_Vector *pw, HVX_Vector mask0f,
    HVX_Vector s_sf, HVX_Vector b_sf,
    HVX_Vector *t0_out, HVX_Vector *t1_out, HVX_Vector *t2_out, HVX_Vector *t3_out) {
    const HVX_Vector xe0 = *(const HVX_Vector *)g_sc->xev_b[0], xo0 = *(const HVX_Vector *)g_sc->xod_b[0];
    const HVX_Vector xe1 = *(const HVX_Vector *)g_sc->xev_b[1], xo1 = *(const HVX_Vector *)g_sc->xod_b[1];
    const HVX_Vector xe2 = *(const HVX_Vector *)g_sc->xev_b[2], xo2 = *(const HVX_Vector *)g_sc->xod_b[2];
    const HVX_Vector xe3 = *(const HVX_Vector *)g_sc->xev_b[3], xo3 = *(const HVX_Vector *)g_sc->xod_b[3];

    HVX_Vector wp0 = pw[0], wp1 = pw[1];
    HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0));
    HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1));
    HVX_Vector a20 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2), h0, xo2),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2), h1, xo2));
    HVX_Vector a30 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3), h0, xo3),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3), h1, xo3));

    wp0 = pw[2]; wp1 = pw[3];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0)));
    HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1)));
    HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2), h0, xo2),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2), h1, xo2)));
    HVX_Vector p3_lo = hvx_pair_sum_w(a30, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3), h0, xo3),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3), h1, xo3)));

    wp0 = pw[4]; wp1 = pw[5];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0));
    HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1));
    HVX_Vector a22 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2), h0, xo2),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2), h1, xo2));
    HVX_Vector a32 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3), h0, xo3),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3), h1, xo3));

    wp0 = pw[6]; wp1 = pw[7];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0), h0, xo0),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0), h1, xo0)))));
    HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1), h0, xo1),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1), h1, xo1)))));
    HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe2), h0, xo2),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe2), h1, xo2)))));
    HVX_Vector d3_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p3_lo, hvx_pair_sum_w(a32, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe3), h0, xo3),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe3), h1, xo3)))));

    *t0_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[0])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[0]));
    *t1_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[1])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[1]));
    *t2_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[2])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[2]));
    *t3_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d3_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[3])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[3]));
}

__attribute__((noinline))
static void exec_hc_up_batch_b4(int r0, int r1) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.up_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.up_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.up_b_va;
    float *Y0 = g_sc->hc_mv_b[0], *Y1 = g_sc->hc_mv_b[1];
    float *Y2 = g_sc->hc_mv_b[2], *Y3 = g_sc->hc_mv_b[3];

    int r = r0;
    for (; (r & 31) == 0 && r + 31 < r1; r += 32) {
        if (r + 64 < r1) {
            uint32_t rem_r = (uint32_t)(r1 - (r + 64));
            uint32_t sb_b = (rem_r < 32u ? rem_r : 32u) * 8u;
            hex_l2fetch(S + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
            hex_l2fetch(Bptr + (size_t)(r + 64) * 4u, sb_b, sb_b, 1);
        }
        HVX_Vector p0_lo = Q6_V_vzero(), p1_lo = Q6_V_vzero(), p2_lo = Q6_V_vzero(), p3_lo = Q6_V_vzero();
        #pragma clang loop unroll(disable)
        for (int half = 0; half < 2; half++) {
            int rh = r + half * 16;
            HVX_Vector s0, s1, b0, b1, t0a, t1a, t2a, t3a, t0b, t1b, t2b, t3b;
            hvx_load_64_bf16_as_2sf(S + (size_t)rh * 4u, &s0, &s1);
            hvx_load_64_bf16_as_2sf(Bptr + (size_t)rh * 4u, &b0, &b1);
            if (rh + 48 < r1) hex_l2fetch(W + (size_t)(rh + 48) * 128u, 1024u, 1024u, 1);
            hc_up_tile8_b4((const HVX_Vector *)(W + (size_t)rh * 128u), mask0f, s0, b0, &t0a, &t1a, &t2a, &t3a);
            if (rh + 56 < r1) hex_l2fetch(W + (size_t)(rh + 56) * 128u, 1024u, 1024u, 1);
            hc_up_tile8_b4((const HVX_Vector *)(W + (size_t)(rh + 8) * 128u), mask0f, s1, b1, &t0b, &t1b, &t2b, &t3b);
            HVX_Vector p0 = hvx_pair_sum_sf(t0a, t0b);
            HVX_Vector p1 = hvx_pair_sum_sf(t1a, t1b);
            HVX_Vector p2 = hvx_pair_sum_sf(t2a, t2b);
            HVX_Vector p3 = hvx_pair_sum_sf(t3a, t3b);
            if (half == 0) { p0_lo = p0; p1_lo = p1; p2_lo = p2; p3_lo = p3; }
            else {
                *(HVX_Vector *)(Y0 + r) = hvx_pair_sum_sf(p0_lo, p0);
                *(HVX_Vector *)(Y1 + r) = hvx_pair_sum_sf(p1_lo, p1);
                *(HVX_Vector *)(Y2 + r) = hvx_pair_sum_sf(p2_lo, p2);
                *(HVX_Vector *)(Y3 + r) = hvx_pair_sum_sf(p3_lo, p3);
            }
        }
    }
    for (; r + 7 < r1; r += 8) {
        HVX_Vector t0, t1, t2, t3;
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 4u);
        hc_up_tile8_b4((const HVX_Vector *)(W + (size_t)r * 128u), mask0f, s_sf, b_sf, &t0, &t1, &t2, &t3);
        hvx_store8_sf(Y0 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t0, Q6_V_vzero()), Q6_V_vzero()));
        hvx_store8_sf(Y1 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t1, Q6_V_vzero()), Q6_V_vzero()));
        hvx_store8_sf(Y2 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t2, Q6_V_vzero()), Q6_V_vzero()));
        hvx_store8_sf(Y3 + r, hvx_pair_sum_sf(hvx_pair_sum_sf(t3, Q6_V_vzero()), Q6_V_vzero()));
    }
    for (; r < r1; r++) {
        HVX_Vector wp = *(const HVX_Vector *)(W + (size_t)r * 128u);
        const uint16_t *sr = S + (size_t)r * 4u, *br = Bptr + (size_t)r * 4u;
        for (int b = 0; b < 4; b++) {
            HVX_Vector d = q4_block_dot(wp, *(const HVX_Vector *)g_sc->xev_b[b], *(const HVX_Vector *)g_sc->xod_b[b], mask0f);
            HVX_Vector v4 = hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(d, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero());
            float acc = 0.0f;
            for (int g = 0; g < 4; g++) {
                int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v4, g * 4);
                acc += (bf16_to_f32(sr[g]) * g_sc->xsc_b[b][g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx_b[b][g];
            }
            g_sc->hc_mv_b[b][r] = acc;
        }
    }
}

__attribute__((noinline))
static void exec_hc_up_batch_gen(int r0, int r1, int B) {
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);
    const uint8_t  *W = (const uint8_t  *)(uintptr_t)g_cur_hc.up_w_va;
    const uint16_t *S = (const uint16_t *)(uintptr_t)g_cur_hc.up_s_va;
    const uint16_t *Bptr = (const uint16_t *)(uintptr_t)g_cur_hc.up_b_va;
    float out8[32] __attribute__((aligned(128)));

    int r = r0;
    for (; r + 7 < r1; r += 8) {
        const uint8_t *wr = W + (size_t)r * 128u;
        if (r + 16 < r1) hex_l2fetch(wr + 16u * 128u, 1024u, 1024u, 1);
        const HVX_Vector *pw = (const HVX_Vector *)wr;
        HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 4u);
        HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 4u);
        for (int b = 0; b < B; b++) {
            HVX_Vector xe0 = *(const HVX_Vector *)g_sc->xev_b[b];
            HVX_Vector xo0 = *(const HVX_Vector *)g_sc->xod_b[b];
            HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe0, xo0, mask0f), q4_block_dot(pw[1], xe0, xo0, mask0f));
            HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], xe0, xo0, mask0f), q4_block_dot(pw[3], xe0, xo0, mask0f));
            HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], xe0, xo0, mask0f), q4_block_dot(pw[5], xe0, xo0, mask0f));
            HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], xe0, xo0, mask0f), q4_block_dot(pw[7], xe0, xo0, mask0f));
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
            HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->hc_xsc_rep[b])),
                                              Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->hc_xsx_rep[b]));
            *(HVX_Vector *)out8 = hvx_pair_sum_sf(hvx_pair_sum_sf(t, Q6_V_vzero()), Q6_V_vzero());
            float *Yb = g_sc->hc_mv_b[b];
            for (int k = 0; k < 8; k++) Yb[r + k] = out8[k];
        }
    }
    for (; r < r1; r++) {
        HVX_Vector wp = *(const HVX_Vector *)(W + (size_t)r * 128u);
        const uint16_t *sr = S + (size_t)r * 4u, *br = Bptr + (size_t)r * 4u;
        for (int b = 0; b < B; b++) {
            HVX_Vector d = q4_block_dot(wp, *(const HVX_Vector *)g_sc->xev_b[b], *(const HVX_Vector *)g_sc->xod_b[b], mask0f);
            HVX_Vector v4 = hvx_pair_sum_w(hvx_pair_sum_w(hvx_pair_sum_w(d, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero());
            float acc = 0.0f;
            for (int g = 0; g < 4; g++) {
                int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v4, g * 4);
                acc += (bf16_to_f32(sr[g]) * g_sc->xsc_b[b][g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->xsx_b[b][g];
            }
            g_sc->hc_mv_b[b][r] = acc;
        }
    }
}

__attribute__((noinline))
static void exec_hc_up_batch(int tid) {
    const int B = (int)g_cur_hc.batch;
    int r0, r1;
    hvx_split_rows32(8192, tid, &r0, &r1);
    if (B == 2) exec_hc_up_batch_b2(r0, r1);
    else if (B == 3) exec_hc_up_batch_b3(r0, r1);
    else if (B == 4) exec_hc_up_batch_b4(r0, r1);
    else exec_hc_up_batch_gen(r0, r1, B);
}

__attribute__((noinline))
static void exec_hc_collapse_batch(int tid) {
    const int B = (int)g_cur_hc.batch;
    const float *Hn_all = g_hc_hn_override ? g_hc_hn_override : (const float *)(g_io_base + g_cur_hc.x_off);
    float *Y_all = (float *)(g_io_base + g_cur_hc.y_off);
    const int nvec = Q4_D >> 5;
    const int total = B * nvec;
    const int j0 = (total * tid) / N_HVX_THREADS;
    const int j1 = (total * (tid + 1)) / N_HVX_THREADS;
    const HVX_Vector v_q = Q6_V_vsplat_R((int32_t)0x3e800000u);
    for (int j = j0; j < j1; j++) {
        int b = j / nvec;
        int d = (j % nvec) << 5;
        const float *Hn = Hn_all + (size_t)b * 8192u;
        const float *mv = g_sc->hc_mv_b[b];
        HVX_Vector acc = Q6_Vsf_vmpy_VsfVsf(hvx_fast_sigmoid_sf(*(const HVX_Vector *)(mv + d)),
                                            *(const HVX_Vector *)(Hn + d));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(hvx_fast_sigmoid_sf(*(const HVX_Vector *)(mv + Q4_D + d)),
                                                         *(const HVX_Vector *)(Hn + Q4_D + d)));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(hvx_fast_sigmoid_sf(*(const HVX_Vector *)(mv + 2 * Q4_D + d)),
                                                         *(const HVX_Vector *)(Hn + 2 * Q4_D + d)));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(hvx_fast_sigmoid_sf(*(const HVX_Vector *)(mv + 3 * Q4_D + d)),
                                                         *(const HVX_Vector *)(Hn + 3 * Q4_D + d)));
        HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(acc, v_q);
        *(HVX_Vector *)(Y_all + (size_t)b * Q4_D + d) = res;
        if (g_cur_hc.sh_exp_va) *(HVX_Vector *)(g_sc->y_sub_b[b] + d) = res;
    }
}

/* ---------------- Kernel 8: Batched Deduplicated Tier-1 HIT MoE (up to 24 experts x B=2..4, 1x DDR read!) ---------------- */
__attribute__((noinline))
static void exec_moe_b_gu(int tid) {
    const int e_start = g_mb_gu_start_exp;
    const int n_exp = (int)g_cur_moe_b.n_exp;
    const int rem_exp = n_exp - e_start;
    if (rem_exp <= 0) return;
    const int total_rows = rem_exp * 2 * Q4_MOE_INTER;
    const int idx0 = (total_rows * tid) / N_HVX_THREADS;
    const int idx1 = (total_rows * (tid + 1)) / N_HVX_THREADS;
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);

    for (int idx = idx0; idx < idx1; idx++) {
        int e = e_start + (idx >> 10), is_up = (idx >> 9) & 1, r = idx & 511;
        const uint8_t *base = (const uint8_t *)(uintptr_t)g_mb_exps[e].exp_va + (is_up ? Q4_EXPERT_ONE : 0u);
        const uint8_t *wr = base + (size_t)r * 1024u;
        if (r + 12 < Q4_MOE_INTER) hex_l2fetch(wr + 12u * 1024u, 1024u, 1024u, 1);
        const uint16_t *s_base = (const uint16_t *)(base + 524288u);
        const uint16_t *b_base = (const uint16_t *)(base + 524288u + 32768u);
        if ((r & 3) == 0 && r + 16 < Q4_MOE_INTER) {
            hex_l2fetch(s_base + (size_t)(r + 16) * 32u, 256u, 256u, 1);
            hex_l2fetch(b_base + (size_t)(r + 16) * 32u, 256u, 256u, 1);
        }
        const HVX_Vector *pw = (const HVX_Vector *)wr;
        const HVX_Vector s_sf = hvx_load_32_bf16_as_sf(s_base + (size_t)r * 32u);
        const HVX_Vector b_sf = hvx_load_32_bf16_as_sf(b_base + (size_t)r * 32u);
        const int cnt = g_mb_ntoks[e];
        const int pbase = g_mb_pair_base[e];

        if (cnt == 1) {
            int b = g_mb_toks[e][0];
            const HVX_Vector *xe = (const HVX_Vector *)g_sc->xev_b[b];
            const HVX_Vector *xo = (const HVX_Vector *)g_sc->xod_b[b];
            HVX_Vector s0 = hvx_pair_sum_w(q4_block_dot(pw[0], xe[0], xo[0], mask0f), q4_block_dot(pw[1], xe[1], xo[1], mask0f));
            HVX_Vector s1 = hvx_pair_sum_w(q4_block_dot(pw[2], xe[2], xo[2], mask0f), q4_block_dot(pw[3], xe[3], xo[3], mask0f));
            HVX_Vector s2 = hvx_pair_sum_w(q4_block_dot(pw[4], xe[4], xo[4], mask0f), q4_block_dot(pw[5], xe[5], xo[5], mask0f));
            HVX_Vector s3 = hvx_pair_sum_w(q4_block_dot(pw[6], xe[6], xo[6], mask0f), q4_block_dot(pw[7], xe[7], xo[7], mask0f));
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(s0, s1), hvx_pair_sum_w(s2, s3)));
            HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[b])),
                                              Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[b]));
            float val = hvx_reduce_sf32(t);
            if (!is_up) g_sc->moe_gate_b[pbase][r] = val; else g_sc->moe_up_b[pbase][r] = val;
        } else if (cnt == 2) {
            int b0 = g_mb_toks[e][0], b1 = g_mb_toks[e][1];
            const HVX_Vector *xe0 = (const HVX_Vector *)g_sc->xev_b[b0], *xo0 = (const HVX_Vector *)g_sc->xod_b[b0];
            const HVX_Vector *xe1 = (const HVX_Vector *)g_sc->xev_b[b1], *xo1 = (const HVX_Vector *)g_sc->xod_b[b1];

            HVX_Vector wp0 = pw[0], wp1 = pw[1];
            HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[0]), h0, xo0[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[1]), h1, xo0[1]));
            HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[0]), h0, xo1[0]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[1]), h1, xo1[1]));
            wp0 = pw[2]; wp1 = pw[3];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a01 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[2]), h0, xo0[2]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[3]), h1, xo0[3]));
            HVX_Vector a11 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[2]), h0, xo1[2]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[3]), h1, xo1[3]));
            HVX_Vector p0_lo = hvx_pair_sum_w(a00, a01), p1_lo = hvx_pair_sum_w(a10, a11);

            wp0 = pw[4]; wp1 = pw[5];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[4]), h0, xo0[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[5]), h1, xo0[5]));
            HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[4]), h0, xo1[4]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[5]), h1, xo1[5]));
            wp0 = pw[6]; wp1 = pw[7];
            l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
            l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
            HVX_Vector a03 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe0[6]), h0, xo0[6]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe0[7]), h1, xo0[7]));
            HVX_Vector a13 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe1[6]), h0, xo1[6]),
                                            Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe1[7]), h1, xo1[7]));

            HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, a03)));
            HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, a13)));
            HVX_Vector t0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[b0])),
                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[b0]));
            HVX_Vector t1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[b1])),
                                               Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[b1]));
            float v0 = hvx_reduce_sf32(t0), v1 = hvx_reduce_sf32(t1);
            if (!is_up) { g_sc->moe_gate_b[pbase + 0][r] = v0; g_sc->moe_gate_b[pbase + 1][r] = v1; }
            else        { g_sc->moe_up_b[pbase + 0][r]   = v0; g_sc->moe_up_b[pbase + 1][r]   = v1; }
        } else {
            HVX_Vector plo[4], phi[4];
            {
                HVX_Vector l0 = Q6_V_vand_VV(pw[0], mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[0], 4), mask0f);
                HVX_Vector l1 = Q6_V_vand_VV(pw[1], mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[1], 4), mask0f);
                HVX_Vector l2 = Q6_V_vand_VV(pw[2], mask0f), h2 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[2], 4), mask0f);
                HVX_Vector l3 = Q6_V_vand_VV(pw[3], mask0f), h3 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[3], 4), mask0f);
                for (int k = 0; k < cnt; k++) {
                    int b = g_mb_toks[e][k];
                    const HVX_Vector *xe = (const HVX_Vector *)g_sc->xev_b[b], *xo = (const HVX_Vector *)g_sc->xod_b[b];
                    HVX_Vector a0 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe[0]), h0, xo[0]),
                                                   Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe[1]), h1, xo[1]));
                    HVX_Vector a1 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l2, xe[2]), h2, xo[2]),
                                                   Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l3, xe[3]), h3, xo[3]));
                    plo[k] = hvx_pair_sum_w(a0, a1);
                }
            }
            {
                HVX_Vector l0 = Q6_V_vand_VV(pw[4], mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[4], 4), mask0f);
                HVX_Vector l1 = Q6_V_vand_VV(pw[5], mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[5], 4), mask0f);
                HVX_Vector l2 = Q6_V_vand_VV(pw[6], mask0f), h2 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[6], 4), mask0f);
                HVX_Vector l3 = Q6_V_vand_VV(pw[7], mask0f), h3 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(pw[7], 4), mask0f);
                for (int k = 0; k < cnt; k++) {
                    int b = g_mb_toks[e][k];
                    const HVX_Vector *xe = (const HVX_Vector *)g_sc->xev_b[b], *xo = (const HVX_Vector *)g_sc->xod_b[b];
                    HVX_Vector a2 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, xe[4]), h0, xo[4]),
                                                   Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, xe[5]), h1, xo[5]));
                    HVX_Vector a3 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l2, xe[6]), h2, xo[6]),
                                                   Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l3, xe[7]), h3, xo[7]));
                    phi[k] = hvx_pair_sum_w(a2, a3);
                }
            }
            for (int k = 0; k < cnt; k++) {
                int b = g_mb_toks[e][k];
                HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(plo[k], phi[k]));
                HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->xsc_b[b])),
                                                  Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->xsx_b[b]));
                float val = hvx_reduce_sf32(t);
                if (!is_up) g_sc->moe_gate_b[pbase + k][r] = val; else g_sc->moe_up_b[pbase + k][r] = val;
            }
        }
    }
}

__attribute__((noinline))
static void exec_moe_b_silu(int tid) {
    const int total_pairs = g_mb_n_pairs * 2;
    const HVX_Vector vsign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half = Q6_V_vsplat_R((int32_t)0x3f000000u);
    const HVX_Vector v_p127 = Q6_V_vsplat_R(127);
    const HVX_Vector v_m127 = Q6_V_vsplat_R(-127);

    for (int job = tid; job < total_pairs; job += N_HVX_THREADS) {
        int p = job >> 1;
        int half = job & 1;
        int g_base = half * 4;
        float rw = g_mb_pair_w[p];
        const float *fg = g_sc->moe_gate_b[p] + half * 256;
        const float *fu = g_sc->moe_up_b[p]   + half * 256;

        HVX_Vector ev[4], od[4];
        for (int k = 0; k < 4; k++) {
            HVX_Vector g0 = *(const HVX_Vector *)(fg + k * 64 + 0);
            HVX_Vector g1 = *(const HVX_Vector *)(fg + k * 64 + 32);
            HVX_Vector u0 = *(const HVX_Vector *)(fu + k * 64 + 0);
            HVX_Vector u1 = *(const HVX_Vector *)(fu + k * 64 + 32);
            HVX_Vector f0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g0, hvx_fast_sigmoid_sf(g0)), u0);
            HVX_Vector f1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(g1, hvx_fast_sigmoid_sf(g1)), u1);

            float sum_x = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(f0, f1));
            float max_a = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vabs_Vsf(f0), Q6_Vsf_vabs_Vsf(f1)));
            float sc  = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
            float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
            float sc_w = sc * rw;
            float sx_w = sum_x * rw;
            g_sc->hsc_wb[p][g_base + k] = sc_w;
            g_sc->hsx_wb[p][g_base + k] = sx_w;
            /* Disjoint lanes per half (0..3 vs 4..7) -> race-free 4x VTCM replicate for zero-spill exec_moe_b_down! */
            for (int j = g_base + k; j < 32; j += 8) {
                g_sc->moe_hsc_rep[p][j] = sc_w;
                g_sc->moe_hsx_rep[p][j] = sx_w;
            }

            union { float f; int32_t i; } ui; ui.f = inv;
            HVX_Vector vinv = Q6_V_vsplat_R(ui.i);
            HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(f0, vinv);
            HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(f1, vinv);
            HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s0, Q6_V_vor_VV(Q6_V_vand_VV(s0, vsign), v_half)));
            HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s1, Q6_V_vor_VV(Q6_V_vand_VV(s1, vsign), v_half)));
            i0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i0, v_p127), v_m127);
            i1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i1, v_p127), v_m127);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(i1, i0, -4);
            ev[k] = Q6_V_lo_W(eo);
            od[k] = Q6_V_hi_W(eo);
        }
        *(HVX_Vector *)(g_sc->hev_b[p] + half * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(ev[3], ev[2]), Q6_Vh_vpacke_VwVw(ev[1], ev[0]));
        *(HVX_Vector *)(g_sc->hod_b[p] + half * 128) = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(od[3], od[2]), Q6_Vh_vpacke_VwVw(od[1], od[0]));
    }
}

static inline HVX_Vector moe_down_tile4_cnt1(
    const HVX_Vector *pw, HVX_Vector mask0f,
    HVX_Vector he0, HVX_Vector ho0, HVX_Vector he1, HVX_Vector ho1,
    HVX_Vector vxsc, HVX_Vector vxsx, HVX_Vector s_sf, HVX_Vector b_sf) {
    HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], he0, ho0, mask0f), q4_block_dot(pw[1], he1, ho1, mask0f));
    HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], he0, ho0, mask0f), q4_block_dot(pw[3], he1, ho1, mask0f));
    HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], he0, ho0, mask0f), q4_block_dot(pw[5], he1, ho1, mask0f));
    HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], he0, ho0, mask0f), q4_block_dot(pw[7], he1, ho1, mask0f));
    HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
    return Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, vxsc)),
                              Q6_Vsf_vmpy_VsfVsf(b_sf, vxsx));
}

static inline void moe_down_tile4_cnt2(
    const HVX_Vector *pw, HVX_Vector mask0f,
    const HVX_Vector *he_0, const HVX_Vector *ho_0,
    const HVX_Vector *he_1, const HVX_Vector *ho_1,
    int p0, int p1, HVX_Vector s_sf, HVX_Vector b_sf,
    HVX_Vector *t0_out, HVX_Vector *t1_out) {
    HVX_Vector wp0 = pw[0], wp1 = pw[1];
    HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_0[0]), h0, ho_0[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_0[1]), h1, ho_0[1]));
    HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_1[0]), h0, ho_1[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_1[1]), h1, ho_1[1]));

    wp0 = pw[2]; wp1 = pw[3];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_0[0]), h0, ho_0[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_0[1]), h1, ho_0[1])));
    HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_1[0]), h0, ho_1[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_1[1]), h1, ho_1[1])));

    wp0 = pw[4]; wp1 = pw[5];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_0[0]), h0, ho_0[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_0[1]), h1, ho_0[1]));
    HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_1[0]), h0, ho_1[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_1[1]), h1, ho_1[1]));

    wp0 = pw[6]; wp1 = pw[7];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_0[0]), h0, ho_0[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_0[1]), h1, ho_0[1])))));
    HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_1[0]), h0, ho_1[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_1[1]), h1, ho_1[1])))));

    *t0_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->moe_hsc_rep[p0])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->moe_hsx_rep[p0]));
    *t1_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->moe_hsc_rep[p1])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->moe_hsx_rep[p1]));
}

static inline void moe_down_tile4_cnt3(
    const HVX_Vector *pw, HVX_Vector mask0f,
    const HVX_Vector *he_0, const HVX_Vector *ho_0,
    const HVX_Vector *he_1, const HVX_Vector *ho_1,
    const HVX_Vector *he_2, const HVX_Vector *ho_2,
    int p0, int p1, int p2, HVX_Vector s_sf, HVX_Vector b_sf,
    HVX_Vector *t0_out, HVX_Vector *t1_out, HVX_Vector *t2_out) {
    HVX_Vector wp0 = pw[0], wp1 = pw[1];
    HVX_Vector l0 = Q6_V_vand_VV(wp0, mask0f), h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    HVX_Vector l1 = Q6_V_vand_VV(wp1, mask0f), h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a00 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_0[0]), h0, ho_0[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_0[1]), h1, ho_0[1]));
    HVX_Vector a10 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_1[0]), h0, ho_1[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_1[1]), h1, ho_1[1]));
    HVX_Vector a20 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_2[0]), h0, ho_2[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_2[1]), h1, ho_2[1]));

    wp0 = pw[2]; wp1 = pw[3];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector p0_lo = hvx_pair_sum_w(a00, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_0[0]), h0, ho_0[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_0[1]), h1, ho_0[1])));
    HVX_Vector p1_lo = hvx_pair_sum_w(a10, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_1[0]), h0, ho_1[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_1[1]), h1, ho_1[1])));
    HVX_Vector p2_lo = hvx_pair_sum_w(a20, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_2[0]), h0, ho_2[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_2[1]), h1, ho_2[1])));

    wp0 = pw[4]; wp1 = pw[5];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector a02 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_0[0]), h0, ho_0[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_0[1]), h1, ho_0[1]));
    HVX_Vector a12 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_1[0]), h0, ho_1[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_1[1]), h1, ho_1[1]));
    HVX_Vector a22 = hvx_pair_sum_w(Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_2[0]), h0, ho_2[0]),
                                    Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_2[1]), h1, ho_2[1]));

    wp0 = pw[6]; wp1 = pw[7];
    l0 = Q6_V_vand_VV(wp0, mask0f); h0 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp0, 4), mask0f);
    l1 = Q6_V_vand_VV(wp1, mask0f); h1 = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(wp1, 4), mask0f);
    HVX_Vector d0_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p0_lo, hvx_pair_sum_w(a02, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_0[0]), h0, ho_0[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_0[1]), h1, ho_0[1])))));
    HVX_Vector d1_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p1_lo, hvx_pair_sum_w(a12, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_1[0]), h0, ho_1[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_1[1]), h1, ho_1[1])))));
    HVX_Vector d2_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(p2_lo, hvx_pair_sum_w(a22, hvx_pair_sum_w(
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l0, he_2[0]), h0, ho_2[0]),
        Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpy_VubVb(l1, he_2[1]), h1, ho_2[1])))));

    *t0_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->moe_hsc_rep[p0])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->moe_hsx_rep[p0]));
    *t1_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->moe_hsc_rep[p1])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->moe_hsx_rep[p1]));
    *t2_out = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->moe_hsc_rep[p2])),
                                 Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->moe_hsx_rep[p2]));
}

__attribute__((noinline))
static void exec_moe_b_down(int tid) {
    const int B = (int)g_cur_moe_b.batch;
    const int n_exp = (int)g_cur_moe_b.n_exp;
    int r0, r1;
    hvx_split_rows32(Q4_D, tid, &r0, &r1);
    const int nrows = r1 - r0;
    float *Y_all = (float *)(g_io_base + g_cur_moe_b.y_off);
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f);

    float y_acc[4][Q4_MOE_DOWN_MAX_ROWS] __attribute__((aligned(128)));
    if (g_cur_moe_b.accumulate) {
        for (int b = 0; b < B; b++) {
            const float *Yb = Y_all + (size_t)b * Q4_D;
            int i = 0;
            for (; i + 31 < nrows; i += 32) *(HVX_Vector *)(y_acc[b] + i) = *(const hvx_u32i *)(Yb + r0 + i);
            for (; i < nrows; i++) y_acc[b][i] = Yb[r0 + i];
        }
    } else {
        for (int b = 0; b < B; b++) {
            int i = 0;
            for (; i + 31 < nrows; i += 32) *(HVX_Vector *)(y_acc[b] + i) = Q6_V_vzero();
            for (; i < nrows; i++) y_acc[b][i] = 0.0f;
        }
    }

    for (int e = 0; e < n_exp; e++) {
        const uint8_t  *base = (const uint8_t *)(uintptr_t)g_mb_exps[e].exp_va + 2u * Q4_EXPERT_ONE;
        const uint16_t *S    = (const uint16_t *)(base + 524288u);
        const uint16_t *Bptr = (const uint16_t *)(base + 524288u + 32768u);
        const int cnt = g_mb_ntoks[e];
        const int pbase = g_mb_pair_base[e];

        int r = r0;
        if (cnt == 1) {
            int p = pbase;
            int b = g_mb_toks[e][0];
            const HVX_Vector *he = (const HVX_Vector *)g_sc->hev_b[p];
            const HVX_Vector *ho = (const HVX_Vector *)g_sc->hod_b[p];
            const HVX_Vector he0 = he[0], ho0 = ho[0], he1 = he[1], ho1 = ho[1];
            const HVX_Vector vxsc = *(const HVX_Vector *)g_sc->moe_hsc_rep[p];
            const HVX_Vector vxsx = *(const HVX_Vector *)g_sc->moe_hsx_rep[p];
            float *ya = y_acc[b];
            for (; r + 31 < r1; r += 32) {
                HVX_Vector q03 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int half = 0; half < 2; half++) {
                    int rh = r + half * 16;
                    if (rh + 32 < r1) {
                        uint32_t rem_r = (uint32_t)(r1 - (rh + 32));
                        uint32_t sb_b = (rem_r < 16u ? rem_r : 16u) * 16u;
                        hex_l2fetch(S + (size_t)(rh + 32) * 8u, sb_b, sb_b, 1);
                        hex_l2fetch(Bptr + (size_t)(rh + 32) * 8u, sb_b, sb_b, 1);
                    }
                    HVX_Vector s0, s1, b0, b1;
                    hvx_load_64_bf16_as_2sf(S + (size_t)rh * 8u, &s0, &s1);
                    hvx_load_64_bf16_as_2sf(Bptr + (size_t)rh * 8u, &b0, &b1);
                    if (rh + 24 < r1) hex_l2fetch(base + (size_t)(rh + 24) * 256u, 1024u, 1024u, 1);
                    HVX_Vector ta = moe_down_tile4_cnt1((const HVX_Vector *)(base + (size_t)rh * 256u), mask0f, he0, ho0, he1, ho1, vxsc, vxsx, s0, b0);
                    if (rh + 28 < r1) hex_l2fetch(base + (size_t)(rh + 28) * 256u, 1024u, 1024u, 1);
                    HVX_Vector tb = moe_down_tile4_cnt1((const HVX_Vector *)(base + (size_t)(rh + 4) * 256u), mask0f, he0, ho0, he1, ho1, vxsc, vxsx, s1, b1);
                    HVX_Vector p_lo = hvx_pair_sum_sf(ta, tb);

                    hvx_load_64_bf16_as_2sf(S + (size_t)(rh + 8) * 8u, &s0, &s1);
                    hvx_load_64_bf16_as_2sf(Bptr + (size_t)(rh + 8) * 8u, &b0, &b1);
                    if (rh + 32 < r1) hex_l2fetch(base + (size_t)(rh + 32) * 256u, 1024u, 1024u, 1);
                    ta = moe_down_tile4_cnt1((const HVX_Vector *)(base + (size_t)(rh + 8) * 256u), mask0f, he0, ho0, he1, ho1, vxsc, vxsx, s0, b0);
                    if (rh + 36 < r1) hex_l2fetch(base + (size_t)(rh + 36) * 256u, 1024u, 1024u, 1);
                    tb = moe_down_tile4_cnt1((const HVX_Vector *)(base + (size_t)(rh + 12) * 256u), mask0f, he0, ho0, he1, ho1, vxsc, vxsx, s1, b1);
                    HVX_Vector qh = hvx_pair_sum_sf(p_lo, hvx_pair_sum_sf(ta, tb));
                    if (half == 0) q03 = qh;
                    else {
                        int idx = r - r0;
                        *(HVX_Vector *)(ya + idx) = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)(ya + idx), hvx_pair_sum_sf(q03, qh));
                    }
                }
            }
            for (; r + 3 < r1; r += 4) {
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 8u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 8u);
                HVX_Vector t = moe_down_tile4_cnt1((const HVX_Vector *)(base + (size_t)r * 256u), mask0f, he0, ho0, he1, ho1, vxsc, vxsx, s_sf, b_sf);
                hvx_add4_sf(ya + (r - r0), hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero()));
            }
        } else if (cnt == 2) {
            int p0 = pbase, p1 = pbase + 1;
            int b0 = g_mb_toks[e][0], b1 = g_mb_toks[e][1];
            const HVX_Vector *he_0 = (const HVX_Vector *)g_sc->hev_b[p0], *ho_0 = (const HVX_Vector *)g_sc->hod_b[p0];
            const HVX_Vector *he_1 = (const HVX_Vector *)g_sc->hev_b[p1], *ho_1 = (const HVX_Vector *)g_sc->hod_b[p1];
            float *ya0 = y_acc[b0], *ya1 = y_acc[b1];
            for (; r + 31 < r1; r += 32) {
                HVX_Vector q0_03 = Q6_V_vzero(), q1_03 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int half = 0; half < 2; half++) {
                    int rh = r + half * 16;
                    if (rh + 32 < r1) {
                        uint32_t rem_r = (uint32_t)(r1 - (rh + 32));
                        uint32_t sb_b = (rem_r < 16u ? rem_r : 16u) * 16u;
                        hex_l2fetch(S + (size_t)(rh + 32) * 8u, sb_b, sb_b, 1);
                        hex_l2fetch(Bptr + (size_t)(rh + 32) * 8u, sb_b, sb_b, 1);
                    }
                    HVX_Vector s0, s1, bv0, bv1, t0a, t1a, t0b, t1b;
                    hvx_load_64_bf16_as_2sf(S + (size_t)rh * 8u, &s0, &s1);
                    hvx_load_64_bf16_as_2sf(Bptr + (size_t)rh * 8u, &bv0, &bv1);
                    if (rh + 24 < r1) hex_l2fetch(base + (size_t)(rh + 24) * 256u, 1024u, 1024u, 1);
                    moe_down_tile4_cnt2((const HVX_Vector *)(base + (size_t)rh * 256u), mask0f, he_0, ho_0, he_1, ho_1, p0, p1, s0, bv0, &t0a, &t1a);
                    if (rh + 28 < r1) hex_l2fetch(base + (size_t)(rh + 28) * 256u, 1024u, 1024u, 1);
                    moe_down_tile4_cnt2((const HVX_Vector *)(base + (size_t)(rh + 4) * 256u), mask0f, he_0, ho_0, he_1, ho_1, p0, p1, s1, bv1, &t0b, &t1b);
                    HVX_Vector p0_lo = hvx_pair_sum_sf(t0a, t0b);
                    HVX_Vector p1_lo = hvx_pair_sum_sf(t1a, t1b);

                    hvx_load_64_bf16_as_2sf(S + (size_t)(rh + 8) * 8u, &s0, &s1);
                    hvx_load_64_bf16_as_2sf(Bptr + (size_t)(rh + 8) * 8u, &bv0, &bv1);
                    if (rh + 32 < r1) hex_l2fetch(base + (size_t)(rh + 32) * 256u, 1024u, 1024u, 1);
                    moe_down_tile4_cnt2((const HVX_Vector *)(base + (size_t)(rh + 8) * 256u), mask0f, he_0, ho_0, he_1, ho_1, p0, p1, s0, bv0, &t0a, &t1a);
                    if (rh + 36 < r1) hex_l2fetch(base + (size_t)(rh + 36) * 256u, 1024u, 1024u, 1);
                    moe_down_tile4_cnt2((const HVX_Vector *)(base + (size_t)(rh + 12) * 256u), mask0f, he_0, ho_0, he_1, ho_1, p0, p1, s1, bv1, &t0b, &t1b);
                    HVX_Vector q0_h = hvx_pair_sum_sf(p0_lo, hvx_pair_sum_sf(t0a, t0b));
                    HVX_Vector q1_h = hvx_pair_sum_sf(p1_lo, hvx_pair_sum_sf(t1a, t1b));
                    if (half == 0) { q0_03 = q0_h; q1_03 = q1_h; }
                    else {
                        int idx = r - r0;
                        *(HVX_Vector *)(ya0 + idx) = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)(ya0 + idx), hvx_pair_sum_sf(q0_03, q0_h));
                        *(HVX_Vector *)(ya1 + idx) = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)(ya1 + idx), hvx_pair_sum_sf(q1_03, q1_h));
                    }
                }
            }
            for (; r + 3 < r1; r += 4) {
                HVX_Vector t0, t1;
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 8u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 8u);
                int idx = r - r0;
                moe_down_tile4_cnt2((const HVX_Vector *)(base + (size_t)r * 256u), mask0f, he_0, ho_0, he_1, ho_1, p0, p1, s_sf, b_sf, &t0, &t1);
                hvx_add4_sf(ya0 + idx, hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t0, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero()));
                hvx_add4_sf(ya1 + idx, hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t1, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero()));
            }
        } else if (cnt == 3) {
            int p0 = pbase, p1 = pbase + 1, p2 = pbase + 2;
            int b0 = g_mb_toks[e][0], b1 = g_mb_toks[e][1], b2 = g_mb_toks[e][2];
            const HVX_Vector *he_0 = (const HVX_Vector *)g_sc->hev_b[p0], *ho_0 = (const HVX_Vector *)g_sc->hod_b[p0];
            const HVX_Vector *he_1 = (const HVX_Vector *)g_sc->hev_b[p1], *ho_1 = (const HVX_Vector *)g_sc->hod_b[p1];
            const HVX_Vector *he_2 = (const HVX_Vector *)g_sc->hev_b[p2], *ho_2 = (const HVX_Vector *)g_sc->hod_b[p2];
            float *ya0 = y_acc[b0], *ya1 = y_acc[b1], *ya2 = y_acc[b2];
            for (; r + 31 < r1; r += 32) {
                HVX_Vector q0_03 = Q6_V_vzero(), q1_03 = Q6_V_vzero(), q2_03 = Q6_V_vzero();
                #pragma clang loop unroll(disable)
                for (int half = 0; half < 2; half++) {
                    int rh = r + half * 16;
                    if (rh + 32 < r1) {
                        uint32_t rem_r = (uint32_t)(r1 - (rh + 32));
                        uint32_t sb_b = (rem_r < 16u ? rem_r : 16u) * 16u;
                        hex_l2fetch(S + (size_t)(rh + 32) * 8u, sb_b, sb_b, 1);
                        hex_l2fetch(Bptr + (size_t)(rh + 32) * 8u, sb_b, sb_b, 1);
                    }
                    HVX_Vector s0, s1, bv0, bv1, t0a, t1a, t2a, t0b, t1b, t2b;
                    hvx_load_64_bf16_as_2sf(S + (size_t)rh * 8u, &s0, &s1);
                    hvx_load_64_bf16_as_2sf(Bptr + (size_t)rh * 8u, &bv0, &bv1);
                    if (rh + 24 < r1) hex_l2fetch(base + (size_t)(rh + 24) * 256u, 1024u, 1024u, 1);
                    moe_down_tile4_cnt3((const HVX_Vector *)(base + (size_t)rh * 256u), mask0f, he_0, ho_0, he_1, ho_1, he_2, ho_2, p0, p1, p2, s0, bv0, &t0a, &t1a, &t2a);
                    if (rh + 28 < r1) hex_l2fetch(base + (size_t)(rh + 28) * 256u, 1024u, 1024u, 1);
                    moe_down_tile4_cnt3((const HVX_Vector *)(base + (size_t)(rh + 4) * 256u), mask0f, he_0, ho_0, he_1, ho_1, he_2, ho_2, p0, p1, p2, s1, bv1, &t0b, &t1b, &t2b);
                    HVX_Vector p0_lo = hvx_pair_sum_sf(t0a, t0b);
                    HVX_Vector p1_lo = hvx_pair_sum_sf(t1a, t1b);
                    HVX_Vector p2_lo = hvx_pair_sum_sf(t2a, t2b);

                    hvx_load_64_bf16_as_2sf(S + (size_t)(rh + 8) * 8u, &s0, &s1);
                    hvx_load_64_bf16_as_2sf(Bptr + (size_t)(rh + 8) * 8u, &bv0, &bv1);
                    if (rh + 32 < r1) hex_l2fetch(base + (size_t)(rh + 32) * 256u, 1024u, 1024u, 1);
                    moe_down_tile4_cnt3((const HVX_Vector *)(base + (size_t)(rh + 8) * 256u), mask0f, he_0, ho_0, he_1, ho_1, he_2, ho_2, p0, p1, p2, s0, bv0, &t0a, &t1a, &t2a);
                    if (rh + 36 < r1) hex_l2fetch(base + (size_t)(rh + 36) * 256u, 1024u, 1024u, 1);
                    moe_down_tile4_cnt3((const HVX_Vector *)(base + (size_t)(rh + 12) * 256u), mask0f, he_0, ho_0, he_1, ho_1, he_2, ho_2, p0, p1, p2, s1, bv1, &t0b, &t1b, &t2b);
                    HVX_Vector q0_h = hvx_pair_sum_sf(p0_lo, hvx_pair_sum_sf(t0a, t0b));
                    HVX_Vector q1_h = hvx_pair_sum_sf(p1_lo, hvx_pair_sum_sf(t1a, t1b));
                    HVX_Vector q2_h = hvx_pair_sum_sf(p2_lo, hvx_pair_sum_sf(t2a, t2b));
                    if (half == 0) { q0_03 = q0_h; q1_03 = q1_h; q2_03 = q2_h; }
                    else {
                        int idx = r - r0;
                        *(HVX_Vector *)(ya0 + idx) = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)(ya0 + idx), hvx_pair_sum_sf(q0_03, q0_h));
                        *(HVX_Vector *)(ya1 + idx) = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)(ya1 + idx), hvx_pair_sum_sf(q1_03, q1_h));
                        *(HVX_Vector *)(ya2 + idx) = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)(ya2 + idx), hvx_pair_sum_sf(q2_03, q2_h));
                    }
                }
            }
            for (; r + 3 < r1; r += 4) {
                HVX_Vector t0, t1, t2;
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 8u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 8u);
                int idx = r - r0;
                moe_down_tile4_cnt3((const HVX_Vector *)(base + (size_t)r * 256u), mask0f, he_0, ho_0, he_1, ho_1, he_2, ho_2, p0, p1, p2, s_sf, b_sf, &t0, &t1, &t2);
                hvx_add4_sf(ya0 + idx, hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t0, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero()));
                hvx_add4_sf(ya1 + idx, hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t1, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero()));
                hvx_add4_sf(ya2 + idx, hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t2, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero()));
            }
        } else {
            for (; r + 3 < r1; r += 4) {
                const uint8_t *wr = base + (size_t)r * 256u;
                if (r + 24 < r1) hex_l2fetch(wr + 24u * 256u, 1024u, 1024u, 1);
                if (((r - r0) & 15) == 0 && r + 32 < r1) {
                    hex_l2fetch(S + (size_t)(r + 32) * 8u, 256u, 256u, 1);
                    hex_l2fetch(Bptr + (size_t)(r + 32) * 8u, 256u, 256u, 1);
                }
                const HVX_Vector *pw = (const HVX_Vector *)wr;
                HVX_Vector s_sf = hvx_load_32_bf16_as_sf(S + (size_t)r * 8u);
                HVX_Vector b_sf = hvx_load_32_bf16_as_sf(Bptr + (size_t)r * 8u);
                int idx = r - r0;
                for (int k = 0; k < cnt; k++) {
                    int p = pbase + k;
                    int b = g_mb_toks[e][k];
                    const HVX_Vector *he = (const HVX_Vector *)g_sc->hev_b[p];
                    const HVX_Vector *ho = (const HVX_Vector *)g_sc->hod_b[p];
                    HVX_Vector he0 = he[0], ho0 = ho[0], he1 = he[1], ho1 = ho[1];
                    HVX_Vector a0 = hvx_pair_sum_w(q4_block_dot(pw[0], he0, ho0, mask0f), q4_block_dot(pw[1], he1, ho1, mask0f));
                    HVX_Vector a1 = hvx_pair_sum_w(q4_block_dot(pw[2], he0, ho0, mask0f), q4_block_dot(pw[3], he1, ho1, mask0f));
                    HVX_Vector a2 = hvx_pair_sum_w(q4_block_dot(pw[4], he0, ho0, mask0f), q4_block_dot(pw[5], he1, ho1, mask0f));
                    HVX_Vector a3 = hvx_pair_sum_w(q4_block_dot(pw[6], he0, ho0, mask0f), q4_block_dot(pw[7], he1, ho1, mask0f));
                    HVX_Vector d_sf = Q6_Vsf_equals_Vw(hvx_pair_sum_w(hvx_pair_sum_w(a0, a1), hvx_pair_sum_w(a2, a3)));
                    HVX_Vector t = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)g_sc->moe_hsc_rep[p])),
                                                      Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)g_sc->moe_hsx_rep[p]));
                    hvx_add4_sf(y_acc[b] + idx, hvx_pair_sum_sf(hvx_pair_sum_sf(hvx_pair_sum_sf(t, Q6_V_vzero()), Q6_V_vzero()), Q6_V_vzero()));
                }
            }
        }
        for (; r < r1; r++) {
            const HVX_Vector *pw = (const HVX_Vector *)(base + (size_t)r * 256u);
            const uint16_t *sr = S + (size_t)r * 8u, *br = Bptr + (size_t)r * 8u;
            for (int k = 0; k < cnt; k++) {
                int p = pbase + k;
                int b = g_mb_toks[e][k];
                const HVX_Vector *he = (const HVX_Vector *)g_sc->hev_b[p];
                const HVX_Vector *ho = (const HVX_Vector *)g_sc->hod_b[p];
                HVX_Vector s0 = hvx_pair_sum_w(q4_block_dot(pw[0], he[0], ho[0], mask0f), q4_block_dot(pw[1], he[1], ho[1], mask0f));
                HVX_Vector v8 = hvx_pair_sum_w(hvx_pair_sum_w(s0, Q6_V_vzero()), Q6_V_vzero());
                float acc = 0.0f;
                for (int g = 0; g < 8; g++) {
                    int32_t gv = __builtin_HEXAGON_V6_extractw_128B(v8, g * 4);
                    acc += (bf16_to_f32(sr[g]) * g_sc->hsc_wb[p][g]) * (float)gv + bf16_to_f32(br[g]) * g_sc->hsx_wb[p][g];
                }
                y_acc[b][r - r0] += acc;
            }
        }
    }

    for (int b = 0; b < B; b++) {
        float *Yb = Y_all + (size_t)b * Q4_D;
        int i = 0;
        for (; i + 31 < nrows; i += 32) *(hvx_u32i *)(Yb + r0 + i) = *(const HVX_Vector *)(y_acc[b] + i);
        for (; i < nrows; i++) Yb[r0 + i] = y_acc[b][i];
    }
}

/* F2a-5: Parallel 6-thread VTCM residual inject + 0-centered RMSNorm across B*4 streams (zero HVX spills!) */
__attribute__((noinline))
static void exec_res_rms_hc_batch(int tid) {
    const int B = (int)g_cur_out_hc.batch;
    const int total = B * 4;
    const float *H_in   = (const float *)(g_io_base + g_cur_out_hc.h_off);
    const float *inj_in = (const float *)(g_io_base + g_cur_out_hc.inj_in_off);
    const uint16_t *nw  = (const uint16_t *)(uintptr_t)g_cur_out_hc.hc_norm_va;
    float *H_out = (float *)(g_io_base + g_cur_out_hc.y_off + (uint32_t)B * Q4_D * 4u + 128u);
    const HVX_Vector vone = Q6_V_vsplat_R((int32_t)0x3f800000u); /* 1.0f */

    for (int job = tid; job < total; job += N_HVX_THREADS) {
        int b = job >> 2;
        int s = job & 3;
        union { float f; int32_t i; } uw;
        uw.f = inj_in[job];
        HVX_Vector vw = Q6_V_vsplat_R(uw.i);

        const float *hi = H_in  + (size_t)b * 8192u + (size_t)s * Q4_D;
        const float *ys = g_sc->y_sub_b[b];
        float       *ho = H_out + (size_t)b * 8192u + (size_t)s * Q4_D;
        float       *hn = g_sc->hn_b[b] + (size_t)s * Q4_D;

        HVX_Vector vss0 = Q6_V_vzero(), vss1 = Q6_V_vzero();
        for (int d = 0; d < Q4_D; d += 64) {
            HVX_Vector h0 = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)(hi + d),      Q6_Vsf_vmpy_VsfVsf(vw, *(const HVX_Vector *)(ys + d)));
            HVX_Vector h1 = Q6_Vsf_vadd_VsfVsf(*(const HVX_Vector *)(hi + d + 32), Q6_Vsf_vmpy_VsfVsf(vw, *(const HVX_Vector *)(ys + d + 32)));
            *(HVX_Vector *)(ho + d)      = h0;
            *(HVX_Vector *)(ho + d + 32) = h1;
            *(HVX_Vector *)(hn + d)      = h0;
            *(HVX_Vector *)(hn + d + 32) = h1;
            vss0 = Q6_Vsf_vadd_VsfVsf(vss0, Q6_Vsf_vmpy_VsfVsf(h0, h0));
            vss1 = Q6_Vsf_vadd_VsfVsf(vss1, Q6_Vsf_vmpy_VsfVsf(h1, h1));
        }
        float ss = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(vss0, vss1));
        union { float f; int32_t i; } ui;
        ui.f = fast_inv_sqrtf(ss * (1.0f / 2048.0f) + 1e-6f);
        HVX_Vector vinv = Q6_V_vsplat_R(ui.i);
        const uint16_t *nws = nw + (size_t)s * Q4_D;
        for (int d = 0; d < Q4_D; d += 32) {
            HVX_Vector wn = Q6_Vsf_vadd_VsfVsf(vone, hvx_load_32_bf16_as_sf(nws + d));
            HVX_Vector h  = *(const HVX_Vector *)(hn + d);
            *(HVX_Vector *)(hn + d) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(h, vinv), wn);
        }
    }
}

/* ---------------- Persistent 6-Thread HVX Worker Pool ---------------- */
#ifdef Q4_EXPERIMENTAL_HMX
static void dispatch_hvx(int job_type);
#include "qwen4_hmx.h"
#include "qwen4_hmx_fp16.h"
#include "qwen4_hmx_dn_fa.h"
#endif

static uint8_t *vtcm_dma_scratch(size_t *out_sz) {
    if (!g_vtcm_rctx || !g_sc || g_vtcm_sz < sizeof(vtcm_scratch_t)) { if (out_sz) *out_sz = 0; return 0; }
    /* Union DMA scratch over the unused large-batch tail of vtcm_scratch_t (xev_l..end) up to g_hmx->bias (~5.65 MiB) */
    uintptr_t base = ((uintptr_t)g_sc + offsetof(vtcm_scratch_t, xev_l) + 4095u) & ~4095u;
    uintptr_t end  = (uintptr_t)g_sc + (uintptr_t)g_vtcm_sz;
#ifdef Q4_EXPERIMENTAL_HMX
    if (g_hmx) {
        end = (uintptr_t)g_hmx->bias; /* preserves bias & digits */
    }
#endif
    if (end <= base) { if (out_sz) *out_sz = 0; return 0; }
    if (out_sz) *out_sz = (size_t)(end - base);
    return (uint8_t *)base;
}

static uint32_t dma_stream_slice(const uint8_t *src_base, uint32_t slice_sz, uint32_t tile_sz,
                                 uint32_t iters, uint32_t bypass,
                                 hvx_dma_desc0_t *descs, uint8_t *ring_base) {
    const uint32_t n_chunks = slice_sz / tile_sz;
    uint32_t total_sub = 0;
    uint32_t err = 0;
    for (uint32_t it = 0; it < iters && !err; it++) {
        for (uint32_t c = 0; c < n_chunks; c++) {
            uint32_t slot = total_sub & 3u;
            if (total_sub >= 4u) {
                err = dma_wait_desc(&descs[slot]);
                if (err) break;
            }
            dma_fill_desc0(&descs[slot], src_base + (size_t)c * tile_sz,
                           ring_base + (size_t)slot * tile_sz, tile_sz, bypass);
            if (total_sub == 0u) Q6_dmstart_A(&descs[slot].d);
            else                 Q6_dmlink_AA(&descs[(total_sub - 1u) & 3u].d, &descs[slot].d);
            total_sub++;
        }
    }
    uint32_t wst = Q6_R_dmwait();
    return err ? err : wst;
}

__attribute__((noinline))
static void exec_dma_probe(int tid) {
    size_t v_sz = 0;
    uint8_t *v_base = vtcm_dma_scratch(&v_sz);
    uint32_t *out = g_dma_probe_out[tid];
    for (int i = 0; i < 8; i++) out[i] = 0;
    if (!v_base || v_sz < 65536u) { out[2] = 0xdead0001u; return; }

    const uint8_t *src = (const uint8_t *)(uintptr_t)g_cur_dma_probe.src_va;
    const uint32_t total_sz = g_cur_dma_probe.total_sz;
    const uint32_t tile_sz  = g_cur_dma_probe.tile_sz;
    const uint32_t mode     = g_cur_dma_probe.mode;
    const uint32_t iters    = g_cur_dma_probe.iters ? g_cur_dma_probe.iters : 1u;

    hvx_dma_desc0_t *all_descs = &g_dma_bss_descs[0][0]; /* L2-cached .bss descriptors (NOT VTCM!) */
    uint8_t *v_data = v_base;
    size_t   v_data_sz = v_sz;

    if (mode == 11u) {
        /* Step A: NO dm* instructions, verify Q4_OP_DMA_PROBE + vtcm_dma_scratch + qurt_user_dma_dmsyncht */
        if (tid != 0) return;
        out[0] = (uint32_t)(uintptr_t)v_base;
        out[1] = (uint32_t)v_sz;
        out[2] = g_cur_dma_probe.src_va;
        out[3] = 0x12345678u;
        out[4] = qurt_user_dma_dmsyncht ? 1u : 0u;
        out[5] = qurt_user_dma_dmsyncht ? (uint32_t)qurt_user_dma_dmsyncht() : 0xdeadbeefu;
        return;
    }

    if (mode == 12u) {
        /* Step B: ONLY Q6_R_dmpoll() + Q6_R_dmwait() */
        if (tid != 0) return;
        out[0] = 0xCAFE0012u;
        out[1] = (uint32_t)Q6_R_dmpoll();
        out[2] = (uint32_t)Q6_R_dmwait();
        return;
    }

    if (mode == 13u || mode == 14u) {
        /* Test desc in L2/.bss (not VTCM): mode 13 = DDR->DDR (io_buf), mode 14 = DDR(dva)->VTCM */
        if (tid != 0) return;
        uint32_t xfer = tile_sz ? tile_sz : 4096u;
        const uint8_t *s_ptr = (mode == 13u) ? (const uint8_t *)(g_io_base + 16384u) : (src + (12u << 20));
        uint8_t       *d_ptr = (mode == 13u) ? (uint8_t *)(g_io_base + 32768u) : v_data;
        if (mode == 13u) {
            uint32_t *sw = (uint32_t *)(g_io_base + 16384u);
            for (uint32_t i = 0; i < xfer / 4u; i++) sw[i] = (i * 2654435761u) ^ 0xA5A55A5Au;
        } else {
            volatile uint8_t tsum = 0;
            for (uint32_t off = 0; off < xfer; off += 4096u) tsum += s_ptr[off];
            out[7] = (uint32_t)tsum;
        }
        uint32_t *dst32 = (uint32_t *)d_ptr;
        for (uint32_t i = 0; i < xfer / 4u; i++) dst32[i] = 0x13579bdfu;
        hvx_dma_desc0_t *desc = &g_dma_bss_descs[0][0];
        dma_fill_desc0(desc, s_ptr, d_ptr, xfer, 0u);
        __asm__ volatile("dccleana(%0)" :: "r"(desc) : "memory");
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        Q6_dmstart_A(&desc->d);
        uint32_t st = Q6_R_dmwait();
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : t0;
        uint32_t mis = 0, first_bad = 0xffffffffu;
        uint32_t base_w = (mode == 13u) ? 0u : ((12u << 20) / 4u);
        for (uint32_t i = 0; i < xfer / 4u; i++) {
            uint32_t exp = ((base_w + i) * 2654435761u) ^ 0xA5A55A5Au;
            if (dst32[i] != exp) {
                if (first_bad == 0xffffffffu) first_bad = i;
                mis++;
            }
        }
        out[0] = mis; out[1] = first_bad; out[2] = st;
        out[3] = (uint32_t)(((t1 - t0) * 1000u) / 19200u);
        out[4] = (uint32_t)(uintptr_t)&desc->d;
        out[5] = (uint32_t)(uintptr_t)d_ptr;
        out[6] = xfer;
        return;
    }

    if (mode == 10u) {
        /* Step C: tiny 4 KiB touched DMA from offset +12 MiB -> VTCM (NO dmcfgrd) */
        if (tid != 0) return;
        uint32_t xfer = tile_sz ? tile_sz : 4096u;
        uint32_t off10 = (total_sz >= (12u << 20) + xfer) ? (12u << 20) : 0u;
        const uint8_t *s10 = src + off10;
        volatile uint8_t tsum = 0;
        for (uint32_t off = 0; off < xfer; off += 4096u) tsum += s10[off];
        uint32_t *dst32 = (uint32_t *)v_data;
        for (uint32_t i = 0; i < xfer / 4u; i++) dst32[i] = 0x13579bdfu;
        dma_fill_desc0(&all_descs[0], s10, v_data, xfer, 0u);
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        Q6_dmstart_A(&all_descs[0].d);
        uint32_t st = Q6_R_dmwait();
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : t0;
        uint32_t mis = 0, first_bad = 0xffffffffu;
        uint32_t base_w = off10 / 4u;
        for (uint32_t i = 0; i < xfer / 4u; i++) {
            uint32_t exp = ((base_w + i) * 2654435761u) ^ 0xA5A55A5Au;
            if (dst32[i] != exp) {
                if (first_bad == 0xffffffffu) first_bad = i;
                mis++;
            }
        }
        out[0] = mis;
        out[1] = first_bad;
        out[2] = st;
        out[3] = (uint32_t)(((t1 - t0) * 1000u) / 19200u);
        out[4] = (uint32_t)(uintptr_t)&all_descs[0].d;
        out[5] = (uint32_t)(uintptr_t)v_data;
        out[6] = xfer;
        out[7] = (uint32_t)tsum;
        return;
    }

    if (mode == 0u || mode == 1u) {
        if (tid != 0) return;
        uint32_t touch_sum = 0;
        if (mode == 1u) {
            for (uint32_t off = 0; off < total_sz; off += 4096u) touch_sum += src[off];
        }
        uint32_t xfer = tile_sz;
        if (xfer > (uint32_t)v_data_sz) xfer = (uint32_t)v_data_sz;
        xfer &= ~3u;
        /* Poison VTCM destination first so stale data cannot pass */
        uint32_t *dst32 = (uint32_t *)v_data;
        for (uint32_t i = 0; i < xfer / 4u; i++) dst32[i] = 0x13579bdfu;
        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        dma_fill_desc0(&all_descs[0], src, v_data, xfer, 0u);
        Q6_dmstart_A(&all_descs[0].d);
        uint32_t st = Q6_R_dmwait();
        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : t0;
        uint32_t mis = 0, first_bad = 0xffffffffu;
        for (uint32_t i = 0; i < xfer / 4u; i++) {
            uint32_t exp = (i * 2654435761u) ^ 0xA5A55A5Au;
            if (dst32[i] != exp) {
                if (first_bad == 0xffffffffu) first_bad = i;
                mis++;
            }
        }
        if (mode == 1u && total_sz >= (8u << 20) + 65920u && v_data_sz >= 65920u) {
            /* Odd-sized cross-page tail test: 65536 + 384 = 65920 bytes from offset 8 MiB */
            uint32_t off2 = 8u << 20;
            uint32_t len2 = 65536u + 384u;
            for (uint32_t i = 0; i < len2 / 4u; i++) dst32[i] = 0x2468ace0u;
            dma_fill_desc0(&all_descs[0], src + off2, v_data, len2, 1u);
            Q6_dmstart_A(&all_descs[0].d);
            uint32_t st2 = Q6_R_dmwait();
            if (st == 0u) st = st2;
            uint32_t base_w = off2 / 4u;
            for (uint32_t i = 0; i < len2 / 4u; i++) {
                uint32_t exp = ((base_w + i) * 2654435761u) ^ 0xA5A55A5Au;
                if (dst32[i] != exp) {
                    if (first_bad == 0xffffffffu) first_bad = base_w + i;
                    mis++;
                }
            }
        }
        out[0] = mis;
        out[1] = first_bad;
        out[2] = st;
        out[3] = (uint32_t)(((t1 - t0) * 1000u) / 19200u);
        out[4] = (uint32_t)(v_sz >> 10);
        out[5] = touch_sum;
        out[6] = xfer;
        return;
    }

    if (mode == 2u) {
        /* 4x HVX l2fetch DDR read bandwidth baseline */
        uint32_t slice = (total_sz / N_HVX_THREADS) & ~1023u;
        const uint8_t *sp = src + (size_t)tid * slice;
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t it = 0; it < iters; it++) {
            for (uint32_t off = 0; off < slice; off += 1024u) {
                if (off + 8192u < slice) hex_l2fetch(sp + off + 8192u, 1024u, 1024u, 1);
                const HVX_Vector *pv = (const HVX_Vector *)(sp + off);
                acc = Q6_V_vxor_VV(acc, pv[0]); acc = Q6_V_vxor_VV(acc, pv[1]);
                acc = Q6_V_vxor_VV(acc, pv[2]); acc = Q6_V_vxor_VV(acc, pv[3]);
                acc = Q6_V_vxor_VV(acc, pv[4]); acc = Q6_V_vxor_VV(acc, pv[5]);
                acc = Q6_V_vxor_VV(acc, pv[6]); acc = Q6_V_vxor_VV(acc, pv[7]);
            }
        }
        out[4] = (uint32_t)__builtin_HEXAGON_V6_extractw_128B(acc, 0);
        return;
    }

    if (mode == 3u || mode == 4u) {
        /* 1x User DMA producer (tid 0) streaming total_sz x iters in tile_sz chunks */
        if (tid != 0) return;
        uint32_t bypass = (mode == 4u) ? 1u : 0u;
        uint32_t tsz = tile_sz ? tile_sz : 65536u;
        if (tsz * 4u > v_data_sz) tsz = (uint32_t)(v_data_sz / 4u) & ~1023u;
        out[2] = dma_stream_slice(src, total_sz, tsz, iters, bypass, &all_descs[0], v_data);
        out[6] = tsz;
        return;
    }

    if (mode == 5u || mode == 6u) {
        /* 4x User DMA producers (1 ring per HVX worker) */
        uint32_t bypass = (mode == 6u) ? 1u : 0u;
        uint32_t tsz = tile_sz ? tile_sz : 65536u;
        uint32_t per_thr_ring = (uint32_t)(v_data_sz / N_HVX_THREADS) & ~4095u;
        if (tsz * 4u > per_thr_ring) tsz = (per_thr_ring / 4u) & ~1023u;
        uint32_t slice = ((total_sz / N_HVX_THREADS) / tsz) * tsz;
        out[2] = dma_stream_slice(src + (size_t)tid * slice, slice, tsz, iters, bypass,
                                  &all_descs[tid * 4], v_data + (size_t)tid * per_thr_ring);
        out[6] = tsz;
        return;
    }

    if (mode == 7u || mode == 8u) {
        /* 1x User DMA single large projection transfer (e.g. 4.5 MiB la_out/fa_o) x iters */
        if (tid != 0) return;
        uint32_t bypass = (mode == 8u) ? 1u : 0u;
        uint32_t xfer = tile_sz;
        if (xfer > (uint32_t)v_data_sz) xfer = (uint32_t)v_data_sz;
        uint32_t n_slots = total_sz / xfer;
        if (n_slots == 0u) n_slots = 1u;
        uint32_t st = 0;
        for (uint32_t it = 0; it < iters && !st; it++) {
            uint32_t off = (it % n_slots) * xfer;
            dma_fill_desc0(&all_descs[0], src + off, v_data, xfer, bypass);
            Q6_dmstart_A(&all_descs[0].d);
            st = Q6_R_dmwait();
        }
        out[2] = st;
        out[6] = xfer;
        return;
    }
}

static void exec_q4_tile32(int tid);
static void exec_quant_t32(int tid);
static void exec_hc_inj_t32(int tid);
static void exec_q6_tile32(int tid);
static void exec_n5_q233_w1(int tid);
static void exec_n5_q233_w2(int tid);
static void exec_n5_q233_w2_b4(int tid);
static void exec_n5_gdp(int tid);
static void exec_q4_gdn(int tid);

static void run_job_slice(int tid) {
    switch (g_job_type) {
        case JOB_Q8_G64:      exec_q8_g64(tid);           break;
        case JOB_Q8_G128:     exec_q8_g128(tid);          break;
        case JOB_Q6P_G64:     exec_q6p_g64(tid);          break;
        case JOB_MOE_GU:      exec_moe_gu(tid);           break;
        case JOB_MOE_SILU:    exec_moe_silu(tid);         break;
        case JOB_MOE_DOWN:    exec_moe_down(tid);         break;
        case JOB_Q4_G64:      exec_q4_g64(tid);           break;
        case JOB_QUANT_Q4:    exec_quant_q4(tid, 0);      break;
        case JOB_QUANT_HC:    exec_quant_q4(tid, 1);      break;
        case JOB_HC_DOWN:     exec_hc_down(tid);          break;
        case JOB_HC_UP:       exec_hc_up(tid);            break;
        case JOB_HC_COLLAPSE: exec_hc_collapse(tid);      break;
        case JOB_Q4_GEMM:     exec_q4_gemm(tid);          break;
        case JOB_Q6P_GEMM:    exec_q6p_gemm(tid);         break;
        case JOB_QUANT_Q4_B:  exec_quant_q4_batch(tid);   break;
        case JOB_QUANT_Q6P:   exec_quant_q6p(tid);        break;
        case JOB_QUANT_Q6P_B: exec_quant_q6p_batch(tid);  break;
        case JOB_Q6P_ARGMAX:  exec_q6p_argmax(tid);       break;
        case JOB_QUANT_HC_B:  exec_quant_hc_batch(tid);   break;
        case JOB_HC_DOWN_B:   exec_hc_down_batch(tid);    break;
        case JOB_HC_UP_B:     exec_hc_up_batch(tid);      break;
        case JOB_HC_COLL_B:   exec_hc_collapse_batch(tid);break;
        case JOB_MOE_B_GU:    exec_moe_b_gu(tid);         break;
        case JOB_MOE_B_SILU:  exec_moe_b_silu(tid);       break;
        case JOB_MOE_B_DOWN:   exec_moe_b_down(tid);       break;
        case JOB_Q6P_TOP48:    exec_q6p_top48(tid);        break;
        case JOB_RES_RMS_HC_B: exec_res_rms_hc_batch(tid); break;
        case JOB_QUANT_Q4_L:   exec_quant_q4_large(tid);   break;
        case JOB_Q4_GEMM_L:    exec_q4_gemm_large(tid);    break;
        case JOB_MOE_L_GU:     exec_moe_l_gu(tid);         break;
        case JOB_MOE_L_SILU:   exec_moe_l_silu(tid);       break;
        case JOB_MOE_L_DOWN:   exec_moe_l_down(tid);       break;
        case JOB_MOE_L_GATHER: exec_moe_l_gather(tid);     break;
        case JOB_HC_L_DOWN:    exec_hc_l_down(tid);        break;
        case JOB_HC_L_SILU:    exec_hc_l_silu(tid);        break;
        case JOB_HC_L_UP_COLL: exec_hc_l_up_coll(tid);     break;
        case JOB_QUANT_Q8_L:   exec_quant_q8_large(tid);   break;
        case JOB_Q4_TILE32:    exec_q4_tile32(tid);        break;
        case JOB_QUANT_T32:    exec_quant_t32(tid);        break;
        case JOB_HC_INJ_T32:   exec_hc_inj_t32(tid);       break;
        case JOB_Q6_TILE32:    exec_q6_tile32(tid);        break;
        case JOB_N5_Q233_W1:    exec_n5_q233_w1(tid);       break;
        case JOB_N5_Q233_W2:    exec_n5_q233_w2(tid);       break;
        case JOB_N5_Q233_W2_B4: exec_n5_q233_w2_b4(tid);    break;
        case JOB_N5_GDP:        exec_n5_gdp(tid);           break;
        case JOB_Q4_GDN:        exec_q4_gdn(tid);           break;
#ifdef Q4_EXPERIMENTAL_HMX
        case JOB_HMX_PACK:        hmx_pack_x(tid);            break;
        case JOB_HMX_PIPE:        hmx_pipeline(tid);          break;
        case JOB_HMX_F16_XSCALE:  hmx_f16_xscale(tid);        break;
        case JOB_HMX_F16_PACKX:   hmx_f16_pack_x(tid);        break;
        case JOB_HMX_F16_PIPE:    hmx_f16_pipeline(tid);      break;
        case JOB_HMX_F16_HC_INJW:  hmx_f16_hc_deq_inj(tid);    break;
        case JOB_HMX_F16_HC_PRE:   hmx_f16_hc_pre_bt(tid);     break;
        case JOB_HMX_F16_HC_PACKX: hmx_f16_hc_packx_bt(tid);   break;
        case JOB_HMX_F16_HC_SILU:  hmx_f16_hc_silu_inj(tid);   break;
        case JOB_HMX_F16_HC_STORE: hmx_f16_hc_store(tid);      break;
        case JOB_HMX_F16_MOE_SILU: hmx_f16_moe_silu(tid);      break;
        case JOB_HMX_DN_CONV:      hmx_dn_conv_hvx(tid);       break;
        case JOB_HMX_DN_STEP1:     hmx_dn_step1_hvx(tid);      break;
        case JOB_HMX_DN_STEP3:     hmx_dn_step3_hvx(tid);      break;
        case JOB_HMX_DN_STEP5:     hmx_dn_step5_hvx(tid);      break;
        case JOB_HMX_DN_STEP7:     hmx_dn_step7_hvx(tid);      break;
        case JOB_HMX_FA_INIT:      hmx_fa_init_hvx(tid);       break;
        case JOB_HMX_FA_PACK_KV:   hmx_fa_pack_kv_hvx(tid);    break;
        case JOB_HMX_FA_SOFTMAX:   hmx_fa_softmax_hvx(tid);    break;
        case JOB_HMX_FA_FINISH:    hmx_fa_finish_hvx(tid);     break;
#endif
        case JOB_Q8_GEMM_L:    exec_q8_gemm_large(tid);    break;
        case JOB_DMA_PROBE:    exec_dma_probe(tid);        break;
        default: break;
    }
}

static void hvx_worker_fn(void *arg) {
    int tid = (int)(uintptr_t)arg;
    int hvx_locked = 0;
    if (qurt_hvx_lock) { qurt_hvx_lock(2); hvx_locked = 1; }
    unsigned int last = 0;
    for (;;) {
        unsigned int s = atomic_load_explicit(&g_job_seq, memory_order_acquire);
        if (s == last) {
            if (atomic_load_explicit(&g_job_stop, memory_order_acquire)) break;
            __asm__ volatile("pause(#16)" ::: "memory");
            continue;
        }
        last = s;
        if (atomic_load_explicit(&g_job_stop, memory_order_acquire)) break;
        if (__builtin_expect(g_job_type == JOB_PARK, 0)) {
            if (hvx_locked && qurt_hvx_unlock) { qurt_hvx_unlock(); hvx_locked = 0; }
            atomic_fetch_sub_explicit(&g_job_pending, 1, memory_order_release);
            if (qurt_futex_wait) {
                while (atomic_load_explicit(&g_futex_park, memory_order_acquire) == 1 &&
                       !atomic_load_explicit(&g_job_stop, memory_order_acquire)) {
                    qurt_futex_wait((void *)&g_futex_park, 1);
                }
            }
            if (atomic_load_explicit(&g_job_stop, memory_order_acquire)) break;
            if (!hvx_locked && qurt_hvx_lock) { qurt_hvx_lock(2); hvx_locked = 1; }
            atomic_fetch_sub_explicit(&g_park_ack, 1, memory_order_release);
            continue;
        }
        run_job_slice(tid);
        atomic_fetch_sub_explicit(&g_job_pending, 1, memory_order_release);
    }
    if (hvx_locked && qurt_hvx_unlock) qurt_hvx_unlock();
    if (qurt_thread_exit) qurt_thread_exit(0);
}

static void hvx_pool_park(void) {
    if (!g_pool_up || g_pool_parked || !qurt_futex_wait || !qurt_futex_wake) return;
    atomic_store_explicit(&g_futex_park, 1, memory_order_seq_cst);
    g_job_type = JOB_PARK;
    atomic_store_explicit(&g_job_pending, N_HVX_THREADS - 1, memory_order_release);
    atomic_fetch_add_explicit(&g_job_seq, 1, memory_order_release);
    while (atomic_load_explicit(&g_job_pending, memory_order_acquire) != 0) {
        __asm__ volatile("pause(#8)" ::: "memory");
    }
    if (g_q0_hvx_locked) {
        if (qurt_hvx_unlock) qurt_hvx_unlock();
        g_q0_hvx_locked = 0;
    }
    g_pool_parked = 1;
}

static void hvx_pool_unpark(void) {
    if (!g_pool_parked) {
        if (!g_q0_hvx_locked && qurt_hvx_lock) {
            qurt_hvx_lock(2);
            g_q0_hvx_locked = 1;
        }
        return;
    }
    if (!g_pool_up) {
        g_pool_parked = 0;
        if (!g_q0_hvx_locked && qurt_hvx_lock) {
            qurt_hvx_lock(2);
            g_q0_hvx_locked = 1;
        }
        return;
    }
    atomic_store_explicit(&g_park_ack, N_HVX_THREADS - 1, memory_order_seq_cst);
    atomic_store_explicit(&g_futex_park, 0, memory_order_seq_cst);
    if (qurt_futex_wake) qurt_futex_wake((void *)&g_futex_park, N_HVX_THREADS);
    if (!g_q0_hvx_locked && qurt_hvx_lock) {
        qurt_hvx_lock(2);
        g_q0_hvx_locked = 1;
    }
    while (atomic_load_explicit(&g_park_ack, memory_order_acquire) != 0) {
        if (qurt_futex_wake) qurt_futex_wake((void *)&g_futex_park, N_HVX_THREADS);
        __asm__ volatile("pause(#16)" ::: "memory");
    }
    g_pool_parked = 0;
}

static void dispatch_hvx(int job_type) {
    g_job_type = job_type;
    atomic_store_explicit(&g_job_pending, N_HVX_THREADS - 1, memory_order_release);
    atomic_fetch_add_explicit(&g_job_seq, 1, memory_order_release);
    run_job_slice(0);
    while (atomic_load_explicit(&g_job_pending, memory_order_acquire) != 0) {
        __asm__ volatile("pause(#8)" ::: "memory");
    }
}

static void ensure_hvx_pool(int prio) {
    if (g_pool_up) {
        if (g_pool_parked) {
            atomic_store_explicit(&g_park_ack, N_HVX_THREADS - 1, memory_order_seq_cst);
            atomic_store_explicit(&g_futex_park, 0, memory_order_seq_cst);
            if (qurt_futex_wake) qurt_futex_wake((void *)&g_futex_park, N_HVX_THREADS);
            while (atomic_load_explicit(&g_park_ack, memory_order_acquire) != 0) {
                if (qurt_futex_wake) qurt_futex_wake((void *)&g_futex_park, N_HVX_THREADS);
                __asm__ volatile("pause(#16)" ::: "memory");
            }
            g_pool_parked = 0;
        }
        return;
    }
    atomic_init(&g_job_seq, 0);
    atomic_init(&g_job_pending, 0);
    atomic_init(&g_job_stop, 0);
    atomic_init(&g_futex_park, 0);
    atomic_init(&g_park_ack, 0);
    g_pool_parked = 0;
    for (int t = 1; t < N_HVX_THREADS; t++) {
        qurt_thread_attr_t attr; my_attr_init(&attr);
        attr.name[0]='h'; attr.name[1]='v'; attr.name[2]='x'; attr.name[3]=(char)('0'+t); attr.name[4]=0;
        attr.stack_addr = g_hvx_stacks[t];
        attr.stack_size = sizeof(g_hvx_stacks[t]);
        attr.priority   = (uint16_t)prio;
        qurt_thread_create(&g_hvx_tids[t], &attr, hvx_worker_fn, (void *)(uintptr_t)t);
    }
    g_pool_up = 1;
}

#ifdef Q4_EXPERIMENTAL_HMX
enum { Q4_DMA_ROWS = 2048, Q4_DMA_W_BYTES = 1024, Q4_DMA_SB_BYTES = 64 };
/* Each slab ends with a vector of padding for the unaligned BF16 loader. */
#define Q4_DMA_SLAB_BYTES (Q4_DMA_ROWS * (Q4_DMA_W_BYTES + 2u * Q4_DMA_SB_BYTES) + 128u)

static void start_q4_gemv_slab(unsigned slot, uint8_t *dst, const q4_mat_desc_t *mat, uint32_t row) {
    hvx_dma_desc0_t *desc = g_dma_bss_descs[slot];
    const uint32_t w_size = Q4_DMA_ROWS * Q4_DMA_W_BYTES;
    const uint32_t sb_size = Q4_DMA_ROWS * Q4_DMA_SB_BYTES;
    const void *w = (const void *)(uintptr_t)(mat->w_va + row * Q4_DMA_W_BYTES);
    const void *s = (const void *)(uintptr_t)(mat->s_va + row * Q4_DMA_SB_BYTES);
    const void *b = (const void *)(uintptr_t)(mat->b_va + row * Q4_DMA_SB_BYTES);

    hmx_dma_fill_link(&desc[2], 0, b, dst + w_size + sb_size, sb_size, 1u);
    hmx_dma_fill_link(&desc[1], &desc[2], s, dst + w_size, sb_size, 1u);
    hmx_dma_fill_link(&desc[0], &desc[1], w, dst, w_size, 1u);
    Q6_dmstart_A(&desc[0].d);
}

/* Keep compressed weights in DDR and overlap the next slab transfer with HVX on the current slab. */
static int run_q4_gemv_dma(const q4_cmd_gemv_t *original) {
    size_t scratch_size = 0;
    uint8_t *scratch = vtcm_dma_scratch(&scratch_size);
    if (scratch_size < 2u * Q4_DMA_SLAB_BYTES || original->in_dim != 2048u ||
        original->group_size != 64u || original->batch > 1u || original->n_mats < 1u || original->n_mats > 2u)
        return 0;
    for (uint32_t mat = 0; mat < original->n_mats; mat++) {
        uint32_t rows = original->mats[mat].out_dim;
        if (!rows || rows % Q4_DMA_ROWS != 0) return 0;
    }

    unsigned slot = 0;
    uint32_t mat = 0, row = 0;
    g_cur_gemv = *original;
    start_q4_gemv_slab(slot, scratch, &original->mats[mat], row);
    g_quant_x = (const float *)(g_io_base + original->x_off);
    g_quant_K = (int)original->in_dim;
    dispatch_hvx(JOB_QUANT_Q4);
    g_cur_gemv.n_mats = 1;

    while (mat < original->n_mats) {
        if (Q6_R_dmwait() != 0) return 0;
        const q4_mat_desc_t *current = &original->mats[mat];
        const uint32_t va = (uint32_t)(uintptr_t)(scratch + slot * Q4_DMA_SLAB_BYTES);
        g_cur_gemv.mats[0] = (q4_mat_desc_t){
            va, va + Q4_DMA_ROWS * Q4_DMA_W_BYTES, va + Q4_DMA_ROWS * (Q4_DMA_W_BYTES + Q4_DMA_SB_BYTES),
            Q4_DMA_ROWS, current->y_off + row * sizeof(float)
        };

        row += Q4_DMA_ROWS;
        if (row == current->out_dim) { mat++; row = 0; }
        slot ^= 1u;
        if (mat < original->n_mats)
            start_q4_gemv_slab(slot, scratch + slot * Q4_DMA_SLAB_BYTES, &original->mats[mat], row);
        dispatch_hvx(JOB_Q4_G64);
    }
    return 1;
}
#endif

/* ---------------- Output-Lane-Parallel 32-Row Q4 g64 Kernel + VTCM DMA (B=1..8+) ---------------- */
typedef int32_t q4_i32a_t __attribute__((__may_alias__));

/* Group-major L1D-cached activation table: 72 B per (group, batch).
 * Lives in L1D-cached .bss (NOT uncached VTCM!) so scalar memw loads for vrmpybus
 * take 1 cycle instead of ~30 cycles, with 1 single base pointer (0 stack spills). */
typedef struct {
    int32_t xe[8];
    int32_t xo[8];
    int32_t xsc;
    int32_t xsx;
} q4_t32_xgrp_t;

static q4_t32_xgrp_t g_t32_xg[128 * 8] __attribute__((aligned(64)));

static uint32_t g_vtcm_pre_va    = 0u;
static uint32_t g_vtcm_pre_bytes = 0u;

static inline void vtcm_preload_drain(void) {
    if (g_vtcm_pre_va) {
        (void)Q6_R_dmwait();
        g_vtcm_pre_va    = 0u;
        g_vtcm_pre_bytes = 0u;
    }
}

static struct {
    const uint8_t *slab_ptr;
    const float   *x_override;
    float         *y_base;
    int            tile_off;
    int            n_tiles;
    int            M;
    int            K;
    int            B;
    int            b0;
    int            nb;
    int            no_dma;
    int            also_linear;
} g_t32;

static void exec_quant_t32(int tid) {
    const int K = g_t32.K;
    const int n4 = K >> 8;
    const int b0 = g_t32.b0;
    const int nb = g_t32.nb;
    const int also_lin = g_t32.also_linear;
    const int total = nb * n4;
    const int j0 = (total * tid) / N_HVX_THREADS;
    const int j1 = (total * (tid + 1)) / N_HVX_THREADS;
    const float *x_all = g_t32.x_override ? g_t32.x_override : (const float *)(g_io_base + g_cur_gemv.x_off);
    int32_t ev_buf[32] __attribute__((aligned(128)));
    int32_t od_buf[32] __attribute__((aligned(128)));
    float   sc_buf[4], sx_buf[4];

    for (int j = j0; j < j1; j++) {
        int i = j / n4;
        int c = j % n4;
        int g0 = c * 4;
        const float *xb = x_all + (size_t)(b0 + i) * (size_t)K;
        HVX_Vector ev[4], od[4];
        HVX_Vector ql[4], qh[4];
        for (int k = 0; k < 4; k++) {
            HVX_Vector q0, q1;
            hvx_quant_group64(xb + (g0 + k) * 64, &q0, &q1, &sc_buf[k], &sx_buf[k]);
            if (also_lin) {
                ql[k] = Q6_Vh_vpacke_VwVw(q1, q0);
                g_sc->xsc_b[b0 + i][g0 + k] = sc_buf[k];
                g_sc->xsx_b[b0 + i][g0 + k] = sx_buf[k];
            }
            HVX_VectorPair eo = Q6_W_vdeal_VVR(q1, q0, -4);
            ev[k] = Q6_V_lo_W(eo);
            od[k] = Q6_V_hi_W(eo);
        }
        if (also_lin) {
            *(HVX_Vector *)(g_sc->xq_b[b0 + i] + c * 256)       = Q6_Vb_vpacke_VhVh(ql[1], ql[0]);
            *(HVX_Vector *)(g_sc->xq_b[b0 + i] + c * 256 + 128) = Q6_Vb_vpacke_VhVh(ql[3], ql[2]);
        }
        (void)qh;
        *(HVX_Vector *)ev_buf = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(ev[3], ev[2]), Q6_Vh_vpacke_VwVw(ev[1], ev[0]));
        *(HVX_Vector *)od_buf = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(od[3], od[2]), Q6_Vh_vpacke_VwVw(od[1], od[0]));
        for (int k = 0; k < 4; k++) {
            q4_t32_xgrp_t *dst = &g_t32_xg[(g0 + k) * nb + i];
            for (int p = 0; p < 8; p++) {
                dst->xe[p] = ev_buf[k * 8 + p];
                dst->xo[p] = od_buf[k * 8 + p];
            }
            dst->xsc = *(const q4_i32a_t *)&sc_buf[k];
            dst->xsx = *(const q4_i32a_t *)&sx_buf[k];
        }
    }
}

static void exec_hc_inj_t32(int tid) {
    if (!g_cur_hc.inj_w_va || tid >= 4) return;
    const int B = (int)g_cur_hc.batch;
    const HVX_Vector *pw = (const HVX_Vector *)((const uint8_t *)(uintptr_t)g_cur_hc.inj_w_va + (size_t)tid * 8192u);
    const uint16_t *si = (const uint16_t *)(uintptr_t)g_cur_hc.inj_s_va + (size_t)tid * 128u;
    const uint16_t *bi = (const uint16_t *)(uintptr_t)g_cur_hc.inj_b_va + (size_t)tid * 128u;
    float *Y_inj = (float *)(g_io_base + g_cur_hc.y_off + (size_t)B * Q4_D * 4u);
    for (int b = 0; b < B; b++) {
        const HVX_Vector *px = (const HVX_Vector *)g_sc->xq_b[b];
        HVX_Vector acc = Q6_V_vzero();
        for (int c = 0; c < 4; c++) {
            HVX_Vector s_sf = hvx_load_32_bf16_as_sf(si + c * 32);
            HVX_Vector b_sf = hvx_load_32_bf16_as_sf(bi + c * 32);
            HVX_Vector d_sf = Q6_Vsf_equals_Vw(q8_reduce_32groups(pw + c * 16, px + c * 16));
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_vmpy_VsfVsf(s_sf, *(const HVX_Vector *)(g_sc->xsc_b[b] + c * 32))),
                Q6_Vsf_vmpy_VsfVsf(b_sf, *(const HVX_Vector *)(g_sc->xsx_b[b] + c * 32))));
        }
        Y_inj[b * 4 + tid] = 2.0f * fast_sigmoid(hvx_reduce_sf32(acc) * 0.25f);
    }
}

#define Q4_T32_ACC_SCALE(acc, dv, s_sf, b_sf, xsc_r, xsx_r) do { \
    HVX_Vector _dsf = Q6_Vsf_equals_Vw((dv)); \
    HVX_Vector _sc  = Q6_Vsf_vmpy_VsfVsf((s_sf), Q6_V_vsplat_R((xsc_r))); \
    HVX_Vector _bi  = Q6_Vsf_vmpy_VsfVsf((b_sf), Q6_V_vsplat_R((xsx_r))); \
    (acc) = Q6_Vsf_vadd_VsfVsf((acc), Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(_dsf, _sc), _bi)); \
} while (0)

#define DEFINE_Q4_T32_SLICE(NB) \
__attribute__((noinline)) \
static void q4_tile32_slice_b##NB(int t0, int t1, int b0) { \
    const int ng = g_t32.K >> 6; \
    const size_t tile_bytes = (size_t)ng * (size_t)Q4_T32_GRP_BYTES; \
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f); \
    const int M = g_t32.M; \
    const int tile_off = g_t32.tile_off; \
    const int do_pf = g_t32.no_dma; \
    float *Y = g_t32.y_base; \
    for (int t = t0; t < t1; t++) { \
        const uint8_t *grp = g_t32.slab_ptr + (size_t)t * tile_bytes; \
        if (do_pf && t + 2 < t1) { \
            const uint8_t *pf = g_t32.slab_ptr + (size_t)(t + 2) * tile_bytes; \
            hex_l2fetch(pf, (uint32_t)(tile_bytes < 65535u ? tile_bytes : 65535u), \
                        (uint32_t)(tile_bytes < 65535u ? tile_bytes : 65535u), 1u); \
        } \
        const q4_t32_xgrp_t *xg = g_t32_xg; \
        HVX_Vector acc[NB]; \
        for (int i = 0; i < (NB); i++) acc[i] = Q6_V_vzero(); \
        for (int g = 0; g < ng; g++, xg += (NB)) { \
            const HVX_Vector *wp = (const HVX_Vector *)grp; \
            HVX_Vector d[NB]; \
            { \
                HVX_Vector w  = wp[0]; \
                HVX_Vector lo = Q6_V_vand_VV(w, mask0f); \
                HVX_Vector hi = Q6_Vub_vlsr_VubR(w, 4); \
                for (int i = 0; i < (NB); i++) { \
                    d[i] = Q6_Vw_vrmpy_VubRb(lo, xg[i].xe[0]); \
                    d[i] = Q6_Vw_vrmpyacc_VwVubRb(d[i], hi, xg[i].xo[0]); \
                } \
            } \
            _Pragma("clang loop unroll(full)") \
            for (int p = 1; p < 8; p++) { \
                HVX_Vector w  = wp[p]; \
                HVX_Vector lo = Q6_V_vand_VV(w, mask0f); \
                HVX_Vector hi = Q6_Vub_vlsr_VubR(w, 4); \
                for (int i = 0; i < (NB); i++) { \
                    d[i] = Q6_Vw_vrmpyacc_VwVubRb(d[i], lo, xg[i].xe[p]); \
                    d[i] = Q6_Vw_vrmpyacc_VwVubRb(d[i], hi, xg[i].xo[p]); \
                } \
            } \
            HVX_VectorPair up = Q6_Wuw_vunpack_Vuh(wp[8]); \
            HVX_Vector s_sf = Q6_Vw_vasl_VwR(Q6_V_lo_W(up), 16); \
            HVX_Vector b_sf = Q6_Vw_vasl_VwR(Q6_V_hi_W(up), 16); \
            for (int i = 0; i < (NB); i++) { \
                Q4_T32_ACC_SCALE(acc[i], d[i], s_sf, b_sf, xg[i].xsc, xg[i].xsx); \
            } \
            grp += Q4_T32_GRP_BYTES; \
        } \
        const int row0 = (tile_off + t) << 5; \
        for (int i = 0; i < (NB); i++) { \
            *(hvx_u32i *)(Y + (size_t)(b0 + i) * (size_t)M + (size_t)row0) = acc[i]; \
        } \
    } \
}

DEFINE_Q4_T32_SLICE(1)
DEFINE_Q4_T32_SLICE(2)
DEFINE_Q4_T32_SLICE(3)
DEFINE_Q4_T32_SLICE(4)
DEFINE_Q4_T32_SLICE(5)
DEFINE_Q4_T32_SLICE(6)
DEFINE_Q4_T32_SLICE(7)
DEFINE_Q4_T32_SLICE(8)

static void exec_q4_tile32(int tid) {
    const int n_tiles = g_t32.n_tiles;
    const int t0 = (n_tiles * tid) / N_HVX_THREADS;
    const int t1 = (n_tiles * (tid + 1)) / N_HVX_THREADS;
    if (t0 >= t1) return;
    switch (g_t32.nb) {
        case 1: q4_tile32_slice_b1(t0, t1, g_t32.b0); break;
        case 2: q4_tile32_slice_b2(t0, t1, g_t32.b0); break;
        case 3: q4_tile32_slice_b3(t0, t1, g_t32.b0); break;
        case 4: q4_tile32_slice_b4(t0, t1, g_t32.b0); break;
        case 5: q4_tile32_slice_b5(t0, t1, g_t32.b0); break;
        case 6: q4_tile32_slice_b6(t0, t1, g_t32.b0); break;
        case 7: q4_tile32_slice_b7(t0, t1, g_t32.b0); break;
        default: q4_tile32_slice_b8(t0, t1, g_t32.b0); break;
    }
}

static int run_q4_tile32_dma(const q4_cmd_gemv_t *original) {
    const uint32_t gs = original->group_size & 0xffu;
    const int no_dma  = (original->group_size & Q4_T32_F_NO_DMA) != 0u;
    const uint32_t K  = original->in_dim;
    const uint32_t B  = original->batch ? original->batch : 1u;
    if (gs != 64u || K < 256u || K > 8192u || (K & 255u) != 0u ||
        B < 1u || B > Q4_GEMM_L_MAX_B || original->n_mats < 1u || original->n_mats > 4u)
        return 0;
    for (uint32_t m = 0; m < original->n_mats; m++) {
        if (original->mats[m].out_dim == 0u || (original->mats[m].out_dim & 31u) != 0u || !original->mats[m].w_va)
            return 0;
    }

    const uint32_t tile_bytes = (K >> 6) * Q4_T32_GRP_BYTES;
    g_cur_gemv = *original;
    g_cur_gemv.batch = B;
    g_t32.K = (int)K;
    g_t32.B = (int)B;
    g_t32.x_override = 0;
    g_t32.also_linear = 0;

    if (no_dma) {
        vtcm_preload_drain();
        g_t32.no_dma = 1;
        for (int b0 = 0; b0 < (int)B; b0 += 8) {
            int nb = ((int)B - b0 > 8) ? 8 : ((int)B - b0);
            g_t32.b0 = b0;
            g_t32.nb = nb;
            dispatch_hvx(JOB_QUANT_T32);
            for (uint32_t m = 0; m < original->n_mats; m++) {
                g_t32.slab_ptr = (const uint8_t *)(uintptr_t)original->mats[m].w_va;
                g_t32.y_base   = (float *)(g_io_base + original->mats[m].y_off);
                g_t32.tile_off = 0;
                g_t32.n_tiles  = (int)(original->mats[m].out_dim >> 5);
                g_t32.M        = (int)original->mats[m].out_dim;
                dispatch_hvx(JOB_Q4_TILE32);
            }
        }
        return 1;
    }

    size_t scratch_size = 0;
    uint8_t *scratch = vtcm_dma_scratch(&scratch_size);
    if (!scratch) { vtcm_preload_drain(); return 0; }

    /* Fast path: entire single matrix was already preloaded asynchronously into VTCM (e.g. la_out/fa_o)! */
    if (original->n_mats == 1u && g_vtcm_pre_va == original->mats[0].w_va) {
        const uint32_t mat_tiles = original->mats[0].out_dim >> 5;
        const uint32_t mat_bytes = mat_tiles * tile_bytes;
        if (mat_bytes <= g_vtcm_pre_bytes && mat_bytes <= (uint32_t)scratch_size) {
            g_t32.no_dma = 0;
            g_t32.slab_ptr = scratch;
            g_t32.y_base   = (float *)(g_io_base + original->mats[0].y_off);
            g_t32.tile_off = 0;
            g_t32.n_tiles  = (int)mat_tiles;
            g_t32.M        = (int)original->mats[0].out_dim;
            if (B <= 8u) {
                g_t32.b0 = 0;
                g_t32.nb = (int)B;
                dispatch_hvx(JOB_QUANT_T32);
                uint32_t wst = Q6_R_dmwait();
                g_vtcm_pre_va = 0u; g_vtcm_pre_bytes = 0u;
                if (wst != 0u) return 0;
                dispatch_hvx(JOB_Q4_TILE32);
                return 2;
            } else {
                uint32_t wst = Q6_R_dmwait();
                g_vtcm_pre_va = 0u; g_vtcm_pre_bytes = 0u;
                if (wst != 0u) return 0;
                for (int b0 = 0; b0 < (int)B; b0 += 8) {
                    int nb = ((int)B - b0 > 8) ? 8 : ((int)B - b0);
                    g_t32.b0 = b0; g_t32.nb = nb;
                    dispatch_hvx(JOB_QUANT_T32);
                    dispatch_hvx(JOB_Q4_TILE32);
                }
                return 2;
            }
        }
    }
    vtcm_preload_drain();

    uint32_t max_slab_tiles = (uint32_t)((scratch_size / 2u) / tile_bytes);
    max_slab_tiles = (max_slab_tiles / (uint32_t)N_HVX_THREADS) * (uint32_t)N_HVX_THREADS;
    if (!scratch || max_slab_tiles < (uint32_t)N_HVX_THREADS) return 0;

    /* Target ~576 KiB per slab (12-18 tiles, exact multiple of N_HVX_THREADS=6!) for balanced 6-thread DMA */
    uint32_t slab_tiles = (576u * 1024u) / tile_bytes;
    slab_tiles = ((slab_tiles + (uint32_t)N_HVX_THREADS - 1u) / (uint32_t)N_HVX_THREADS) * (uint32_t)N_HVX_THREADS;
    if (slab_tiles < (uint32_t)N_HVX_THREADS) slab_tiles = (uint32_t)N_HVX_THREADS;
    if (slab_tiles > max_slab_tiles) slab_tiles = max_slab_tiles;
    const uint32_t slab_stride = (slab_tiles * tile_bytes + 127u) & ~127u;

    uint32_t mat = 0, tile = 0;
    unsigned slot = 0;

    /* Kick off Slab 0 single-descriptor DMA BEFORE L1D-direct 4-thread quantization so both overlap! */
    uint32_t mat_tiles = original->mats[0].out_dim >> 5;
    uint32_t cur_tiles = (mat_tiles < slab_tiles) ? mat_tiles : slab_tiles;
    dma_fill_desc0(&g_dma_bss_descs[0][slot],
                   (const void *)(uintptr_t)original->mats[0].w_va,
                   scratch, cur_tiles * tile_bytes, 1u);
    Q6_dmstart_A(&g_dma_bss_descs[0][slot].d);

    g_t32.no_dma = 0;
    const int fast_b = ((int)B <= 8);
    if (fast_b) {
        g_t32.b0 = 0;
        g_t32.nb = (int)B;
        dispatch_hvx(JOB_QUANT_T32);
    }

    while (mat < original->n_mats) {
        if (Q6_R_dmwait() != 0) return 0;

        const uint32_t cur_mat = mat;
        const uint32_t cur_tile = tile;
        const uint32_t cur_nt = cur_tiles;
        const uint8_t *cur_slab = scratch + (size_t)slot * slab_stride;

        tile += cur_tiles;
        if (tile >= mat_tiles) {
            mat++;
            tile = 0;
            if (mat < original->n_mats) mat_tiles = original->mats[mat].out_dim >> 5;
        }
        slot ^= 1u;
        if (mat < original->n_mats) {
            uint32_t rem_tiles = mat_tiles - tile;
            cur_tiles = (rem_tiles < slab_tiles) ? rem_tiles : slab_tiles;
            const void *src = (const void *)(uintptr_t)(original->mats[mat].w_va + tile * tile_bytes);
            dma_fill_desc0(&g_dma_bss_descs[0][slot], src,
                           scratch + (size_t)slot * slab_stride,
                           cur_tiles * tile_bytes, 1u);
            Q6_dmstart_A(&g_dma_bss_descs[0][slot].d);
        }

        g_t32.slab_ptr = cur_slab;
        g_t32.y_base   = (float *)(g_io_base + original->mats[cur_mat].y_off);
        g_t32.tile_off = (int)cur_tile;
        g_t32.n_tiles  = (int)cur_nt;
        g_t32.M        = (int)original->mats[cur_mat].out_dim;
        if (fast_b) {
            dispatch_hvx(JOB_Q4_TILE32);
        } else {
            for (int b0 = 0; b0 < (int)B; b0 += 8) {
                int nb = ((int)B - b0 > 8) ? 8 : ((int)B - b0);
                g_t32.b0 = b0;
                g_t32.nb = nb;
                dispatch_hvx(JOB_QUANT_T32);
                dispatch_hvx(JOB_Q4_TILE32);
            }
        }
    }
    return 1;
}

/* Vectorized HVX SiLU(0.25*z) + direct L1D g_t32_xg quantizer for K=256 (B=1..4) during hc.up DMA! */
static inline void hvx_hc_silu_quant_t32(int B) {
    const HVX_Vector vsign  = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_half = Q6_V_vsplat_R((int32_t)0x3f000000u);
    const HVX_Vector v_q    = Q6_V_vsplat_R((int32_t)0x3e800000u);
    const HVX_Vector v_p127 = Q6_V_vsplat_R(127);
    const HVX_Vector v_m127 = Q6_V_vsplat_R(-127);
    int32_t ev_buf[32] __attribute__((aligned(128)));
    int32_t od_buf[32] __attribute__((aligned(128)));
    float   sc_buf[4], sx_buf[4];

    for (int b = 0; b < B; b++) {
        const float *z = g_sc->hc_z_b[b];
        HVX_Vector ev[4], od[4];
        for (int k = 0; k < 4; k++) {
            HVX_Vector z0 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(z + k * 64 +  0), v_q);
            HVX_Vector z1 = Q6_Vsf_vmpy_VsfVsf(*(const HVX_Vector *)(z + k * 64 + 32), v_q);
            HVX_Vector f0 = Q6_Vsf_vmpy_VsfVsf(z0, hvx_fast_sigmoid_sf(z0));
            HVX_Vector f1 = Q6_Vsf_vmpy_VsfVsf(z1, hvx_fast_sigmoid_sf(z1));

            float sum_x = hvx_reduce_sf32(Q6_Vsf_vadd_VsfVsf(f0, f1));
            float max_a = hvx_reduce_max_sf32(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vabs_Vsf(f0), Q6_Vsf_vabs_Vsf(f1)));
            float sc  = (max_a > 1e-12f) ? (max_a / 127.0f) : 1.0f;
            float inv = (max_a > 1e-12f) ? (127.0f / max_a) : 0.0f;
            sc_buf[k] = sc;
            sx_buf[k] = sum_x;

            union { float f; int32_t i; } u; u.f = inv;
            HVX_Vector vinv = Q6_V_vsplat_R(u.i);
            HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(f0, vinv);
            HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(f1, vinv);
            HVX_Vector i0 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s0, Q6_V_vor_VV(Q6_V_vand_VV(s0, vsign), v_half)));
            HVX_Vector i1 = Q6_Vw_equals_Vsf(Q6_Vsf_vadd_VsfVsf(s1, Q6_V_vor_VV(Q6_V_vand_VV(s1, vsign), v_half)));
            i0 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i0, v_p127), v_m127);
            i1 = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(i1, v_p127), v_m127);
            HVX_VectorPair eo = Q6_W_vdeal_VVR(i1, i0, -4);
            ev[k] = Q6_V_lo_W(eo);
            od[k] = Q6_V_hi_W(eo);
        }
        *(HVX_Vector *)ev_buf = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(ev[3], ev[2]), Q6_Vh_vpacke_VwVw(ev[1], ev[0]));
        *(HVX_Vector *)od_buf = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(od[3], od[2]), Q6_Vh_vpacke_VwVw(od[1], od[0]));
        for (int k = 0; k < 4; k++) {
            q4_t32_xgrp_t *dst = &g_t32_xg[k * B + b];
            for (int p = 0; p < 8; p++) {
                dst->xe[p] = ev_buf[k * 8 + p];
                dst->xo[p] = od_buf[k * 8 + p];
            }
            dst->xsc = *(const q4_i32a_t *)&sc_buf[k];
            dst->xsx = *(const q4_i32a_t *)&sx_buf[k];
        }
    }
}

/* Fused mHC Collapse (B=1..4) with both hc.down (1.125 MiB) and hc.up (1.125 MiB) streamed
 * via single-descriptor User DMA into VTCM, overlapping DMA with quantization, inject, and down+SiLU! */
static int run_hc_tile32_dma(const q4_cmd_hc_t *hc) {
    const uint32_t B = hc->batch ? hc->batch : 1u;
    if (B < 1u || B > 4u || !hc->down_w_va || !hc->up_w_va) return 0;
    const uint32_t down_bytes = 8u * 128u * Q4_T32_GRP_BYTES;  /* 256 x 8192 = 1,179,648 B */
    const uint32_t up_bytes   = 256u * 4u * Q4_T32_GRP_BYTES;  /* 8192 x 256 = 1,179,648 B */
    const uint32_t up_off     = (down_bytes + 127u) & ~127u;
    size_t scratch_size = 0;
    uint8_t *scratch = vtcm_dma_scratch(&scratch_size);
    if (!scratch || scratch_size < (size_t)up_off + (size_t)up_bytes) return 0;

    vtcm_preload_drain();
    g_cur_hc = *hc;
    g_cur_hc.batch = B;

    /* 1. Start hc.down (1.125 MiB) DMA into scratch[0] BEFORE quantizing Hn[B][8192]! */
    dma_fill_desc0(&g_dma_bss_descs[0][0], (const void *)(uintptr_t)hc->down_w_va, scratch, down_bytes, 1u);
    Q6_dmstart_A(&g_dma_bss_descs[0][0].d);

    /* 2. Quantize Hn[B][8192] directly into L1D g_t32_xg (+ linear xq_b if inject needed) || hc.down DMA */
    g_t32.K           = 8192;
    g_t32.B           = (int)B;
    g_t32.b0          = 0;
    g_t32.nb          = (int)B;
    g_t32.no_dma      = 0;
    g_t32.also_linear = (hc->inj_w_va != 0u) ? 1 : 0;
    g_t32.x_override  = (const float *)(g_io_base + hc->x_off);
    dispatch_hvx(JOB_QUANT_T32);
    if (hc->inj_w_va) dispatch_hvx(JOB_HC_INJ_T32);

    /* 3. Wait hc.down DMA, IMMEDIATELY kick off hc.up (1.125 MiB) DMA into scratch[up_off]! */
    if (Q6_R_dmwait() != 0u) return 0;
    dma_fill_desc0(&g_dma_bss_descs[0][1], (const void *)(uintptr_t)hc->up_w_va, scratch + up_off, up_bytes, 1u);
    Q6_dmstart_A(&g_dma_bss_descs[0][1].d);

    /* 4. Compute hc.down (256 x 8192) + vectorized HVX SiLU(0.25*z) + direct L1D quant || hc.up DMA! */
    g_t32.slab_ptr = scratch;
    g_t32.y_base   = &g_sc->hc_z_b[0][0];
    g_t32.tile_off = 0;
    g_t32.n_tiles  = 8;
    g_t32.M        = 256;
    dispatch_hvx(JOB_Q4_TILE32);

    hvx_hc_silu_quant_t32((int)B);
    g_t32.K           = 256;
    g_t32.also_linear = 0;
    g_t32.x_override  = 0;

    /* 5. Wait hc.up DMA, compute hc.up (8192 x 256) in VTCM, then collapse! */
    if (Q6_R_dmwait() != 0u) return 0;
    g_t32.slab_ptr = scratch + up_off;
    g_t32.y_base   = &g_sc->hc_mv_b[0][0];
    g_t32.tile_off = 0;
    g_t32.n_tiles  = 256;
    g_t32.M        = 8192;
    dispatch_hvx(JOB_Q4_TILE32);

    dispatch_hvx(JOB_HC_COLL_B);
    return 1;
}

/* ---------------- Exact 6-bit g64 32-Row Lane-Parallel VTCM DMA + Top-K (Q4_OP_Q6_TILE32_DMA) ----------------
 * Streams Q6_Tile32 (8x hi4 + 4x lo2 + 1x BF16 S6/B6 = 1664 B/group, 0B overhead) via double-buffered
 * User DMA into idle HMX VTCM at 42-44 GB/s for B=1..8 (chunked by <=4), computing 32 output rows in
 * parallel with zero horizontal lane reductions and global-threshold-pruned exact Top-K tracking. */
#define Q6_T32_MAX_B 8

static struct {
    int32_t      row_base;
    int          topk;
    int          B;
    int          b0;
    int          nb;
    float        th_glob[Q6_T32_MAX_B];
    int          dirty[Q6_T32_MAX_B];
    q4_top_ent_t top[N_HVX_THREADS][Q6_T32_MAX_B][Q4_LM_TOPK];
    float        tmin[N_HVX_THREADS][Q6_T32_MAX_B];
    int          tmi[N_HVX_THREADS][Q6_T32_MAX_B];
    int          tfill[N_HVX_THREADS][Q6_T32_MAX_B];
} g_q6t;

__attribute__((noinline))
static void q6_t32_update_top(int tid, int b, int32_t row0, HVX_Vector v_acc, float *th_io) {
    float f[32] __attribute__((aligned(128)));
    *(HVX_Vector *)f = v_acc;

    const int K = g_q6t.topk;
    q4_top_ent_t *arr = g_q6t.top[tid][b];
    float lmin = g_q6t.tmin[tid][b];
    int   lmi  = g_q6t.tmi[tid][b];
    float th   = *th_io;

    if (K <= 2) {
        for (int r = 0; r < 32; r++) {
            float v = f[r];
            if (v > th) {
                if (v > arr[0].val) {
                    if (K == 2) arr[1] = arr[0];
                    arr[0].id = row0 + r; arr[0].val = v;
                } else if (K == 2 && v > arr[1].val) {
                    arr[1].id = row0 + r; arr[1].val = v;
                }
                lmin = arr[K - 1].val;
                if (lmin > th) th = lmin;
            }
        }
        g_q6t.tmin[tid][b] = lmin;
        g_q6t.tmi[tid][b]  = K - 1;
        g_q6t.dirty[b]     = 1;
        *th_io = th;
        return;
    }

    int fill = g_q6t.tfill[tid][b];
    for (int r = 0; r < 32; r++) {
        float v = f[r];
        if (v > th) {
            if (fill < K) {
                arr[fill].id  = row0 + r;
                arr[fill].val = v;
                fill++;
                if (fill == K) {
                    float mv = arr[0].val; int mi = 0;
                    for (int k = 1; k < K; k++) {
                        if (arr[k].val < mv) { mv = arr[k].val; mi = k; }
                    }
                    lmin = mv; lmi = mi;
                    if (lmin > th) th = lmin;
                }
            } else {
                arr[lmi].id  = row0 + r;
                arr[lmi].val = v;
                float mv = arr[0].val;
                int   mi = 0;
                for (int k = 1; k < K; k++) {
                    if (arr[k].val < mv) { mv = arr[k].val; mi = k; }
                }
                lmin = mv;
                lmi  = mi;
                if (lmin > th) th = lmin;
            }
        }
    }
    g_q6t.tfill[tid][b] = fill;
    g_q6t.tmin[tid][b]  = lmin;
    g_q6t.tmi[tid][b]   = lmi;
    g_q6t.dirty[b]      = 1;
    *th_io = th;
}

#define DEFINE_Q6_T32_SLICE(NB) \
__attribute__((noinline)) \
static void q6_t32_slice_b##NB(int tid, int t0, int t1, int b0) { \
    const int ng = 32; /* K = 2048 -> 32 groups of 64 */ \
    const size_t tile_bytes = (size_t)ng * (size_t)Q6_T32_GRP_BYTES; \
    const HVX_Vector mask0f = Q6_V_vsplat_R(0x0f0f0f0f); \
    const HVX_Vector mask03 = Q6_V_vsplat_R(0x03030303); \
    const int tile_off = g_t32.tile_off; \
    const int32_t row_base = g_q6t.row_base; \
    float th[NB]; \
    for (int i = 0; i < (NB); i++) { \
        th[i] = g_q6t.th_glob[b0 + i]; \
        if (g_q6t.tmin[tid][b0 + i] > th[i]) th[i] = g_q6t.tmin[tid][b0 + i]; \
    } \
    for (int t = t0; t < t1; t++) { \
        const uint8_t *grp = g_t32.slab_ptr + (size_t)t * tile_bytes; \
        const q4_t32_xgrp_t *xg = g_t32_xg; \
        HVX_Vector acc[NB]; \
        for (int i = 0; i < (NB); i++) acc[i] = Q6_V_vzero(); \
        for (int g = 0; g < ng; g++, xg += (NB)) { \
            const HVX_Vector *wp = (const HVX_Vector *)grp; \
            HVX_Vector dh[NB], dl[NB]; \
            { \
                HVX_Vector w  = wp[0]; \
                HVX_Vector lo = Q6_V_vand_VV(w, mask0f); \
                HVX_Vector hi = Q6_Vub_vlsr_VubR(w, 4); \
                for (int i = 0; i < (NB); i++) { \
                    dh[i] = Q6_Vw_vrmpy_VubRb(lo, xg[i].xe[0]); \
                    dh[i] = Q6_Vw_vrmpyacc_VwVubRb(dh[i], hi, xg[i].xo[0]); \
                } \
            } \
            _Pragma("clang loop unroll(full)") \
            for (int p = 1; p < 8; p++) { \
                HVX_Vector w  = wp[p]; \
                HVX_Vector lo = Q6_V_vand_VV(w, mask0f); \
                HVX_Vector hi = Q6_Vub_vlsr_VubR(w, 4); \
                for (int i = 0; i < (NB); i++) { \
                    dh[i] = Q6_Vw_vrmpyacc_VwVubRb(dh[i], lo, xg[i].xe[p]); \
                    dh[i] = Q6_Vw_vrmpyacc_VwVubRb(dh[i], hi, xg[i].xo[p]); \
                } \
            } \
            { \
                HVX_Vector l  = wp[8]; \
                HVX_Vector c0 = Q6_V_vand_VV(l, mask03); \
                HVX_Vector c1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(l, 2), mask03); \
                HVX_Vector c2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(l, 4), mask03); \
                HVX_Vector c3 = Q6_Vub_vlsr_VubR(l, 6); \
                for (int i = 0; i < (NB); i++) { \
                    dl[i] = Q6_Vw_vrmpy_VubRb(c0, xg[i].xe[0]); \
                    dl[i] = Q6_Vw_vrmpyacc_VwVubRb(dl[i], c1, xg[i].xo[0]); \
                    dl[i] = Q6_Vw_vrmpyacc_VwVubRb(dl[i], c2, xg[i].xe[1]); \
                    dl[i] = Q6_Vw_vrmpyacc_VwVubRb(dl[i], c3, xg[i].xo[1]); \
                } \
            } \
            _Pragma("clang loop unroll(full)") \
            for (int q = 1; q < 4; q++) { \
                HVX_Vector l  = wp[8 + q]; \
                HVX_Vector c0 = Q6_V_vand_VV(l, mask03); \
                HVX_Vector c1 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(l, 2), mask03); \
                HVX_Vector c2 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(l, 4), mask03); \
                HVX_Vector c3 = Q6_Vub_vlsr_VubR(l, 6); \
                for (int i = 0; i < (NB); i++) { \
                    dl[i] = Q6_Vw_vrmpyacc_VwVubRb(dl[i], c0, xg[i].xe[2 * q]); \
                    dl[i] = Q6_Vw_vrmpyacc_VwVubRb(dl[i], c1, xg[i].xo[2 * q]); \
                    dl[i] = Q6_Vw_vrmpyacc_VwVubRb(dl[i], c2, xg[i].xe[2 * q + 1]); \
                    dl[i] = Q6_Vw_vrmpyacc_VwVubRb(dl[i], c3, xg[i].xo[2 * q + 1]); \
                } \
            } \
            HVX_VectorPair up = Q6_Wuw_vunpack_Vuh(wp[12]); \
            HVX_Vector s_sf = Q6_Vw_vasl_VwR(Q6_V_lo_W(up), 16); \
            HVX_Vector b_sf = Q6_Vw_vasl_VwR(Q6_V_hi_W(up), 16); \
            for (int i = 0; i < (NB); i++) { \
                HVX_Vector d6 = Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(dh[i], 2), dl[i]); \
                Q4_T32_ACC_SCALE(acc[i], d6, s_sf, b_sf, xg[i].xsc, xg[i].xsx); \
            } \
            grp += Q6_T32_GRP_BYTES; \
        } \
        const int32_t r0 = row_base + ((tile_off + t) << 5); \
        for (int i = 0; i < (NB); i++) { \
            float mx = hvx_reduce_max_sf32(acc[i]); \
            if (__builtin_expect(mx > th[i], 0)) { \
                q6_t32_update_top(tid, b0 + i, r0, acc[i], &th[i]); \
            } \
        } \
    } \
}

DEFINE_Q6_T32_SLICE(1)
DEFINE_Q6_T32_SLICE(2)
DEFINE_Q6_T32_SLICE(3)
DEFINE_Q6_T32_SLICE(4)

static void exec_q6_tile32(int tid) {
    const int n_tiles = g_t32.n_tiles;
    const int t0 = (n_tiles * tid) / N_HVX_THREADS;
    const int t1 = (n_tiles * (tid + 1)) / N_HVX_THREADS;
    if (t0 >= t1) return;
    switch (g_q6t.nb) {
        case 1: q6_t32_slice_b1(tid, t0, t1, g_q6t.b0); break;
        case 2: q6_t32_slice_b2(tid, t0, t1, g_q6t.b0); break;
        case 3: q6_t32_slice_b3(tid, t0, t1, g_q6t.b0); break;
        default: q6_t32_slice_b4(tid, t0, t1, g_q6t.b0); break;
    }
}

static inline float q6_t32_global_kth(int b, int K) {
    float top[Q4_LM_TOPK];
    for (int k = 0; k < K; k++) top[k] = -1e30f;
    float tmin = -1e30f;
    int   tmi  = 0;
    for (int t = 0; t < N_HVX_THREADS; t++) {
        for (int k = 0; k < K; k++) {
            float v = g_q6t.top[t][b][k].val;
            if (v > tmin) {
                top[tmi] = v;
                float mv = top[0]; int mi = 0;
                for (int j = 1; j < K; j++) { if (top[j] < mv) { mv = top[j]; mi = j; } }
                tmin = mv; tmi = mi;
            }
        }
    }
    return tmin;
}

static int run_q6_tile32_dma(const q4_cmd_gemv_t *cmd, uint32_t *out_flush_bytes) {
    const uint32_t gs = cmd->group_size & 0xffu;
    const uint32_t k_req = (cmd->group_size >> 8) & 0xffu;
    const uint32_t Ktop = (k_req >= 1u && k_req <= Q4_LM_TOPK) ? k_req : Q4_LM_TOPK;
    const uint32_t B  = cmd->batch ? cmd->batch : 1u;
    const uint32_t nm = cmd->n_mats;
    if (gs != 64u || cmd->in_dim != Q4_D || B < 1u || B > Q6_T32_MAX_B || nm < 1u || nm > 2u) return 0;
    for (uint32_t m = 0; m < nm; m++) {
        if (!cmd->mats[m].w_va || cmd->mats[m].out_dim == 0u || (cmd->mats[m].out_dim & 31u) != 0u) return 0;
    }
    size_t scratch_size = 0;
    uint8_t *scratch = vtcm_dma_scratch(&scratch_size);
    if (!scratch) return 0;
    vtcm_preload_drain();

    const uint32_t tile_bytes = 32u * Q6_T32_GRP_BYTES; /* K=2048 -> 53,248 B/tile */
    uint32_t max_slab_tiles = (uint32_t)((scratch_size / 2u) / tile_bytes);
    max_slab_tiles = (max_slab_tiles / (uint32_t)N_HVX_THREADS) * (uint32_t)N_HVX_THREADS;
    uint32_t slab_tiles = ((16u + (uint32_t)N_HVX_THREADS - 1u) / (uint32_t)N_HVX_THREADS) * (uint32_t)N_HVX_THREADS; /* 18 tiles on v79 (6x3), 16 on v75 (4x4) */
    if (slab_tiles > max_slab_tiles) slab_tiles = max_slab_tiles;
    if (slab_tiles < (uint32_t)N_HVX_THREADS) return 0;
    const uint32_t slab_stride = (slab_tiles * tile_bytes + 127u) & ~127u;

    for (uint32_t b = 0; b < B; b++) {
        g_q6t.th_glob[b] = -1e30f;
        g_q6t.dirty[b]   = 0;
        for (int t = 0; t < N_HVX_THREADS; t++) {
            for (uint32_t k = 0; k < Ktop; k++) {
                g_q6t.top[t][b][k].id  = -1;
                g_q6t.top[t][b][k].val = -1e30f;
            }
            g_q6t.tmin[t][b]  = -1e30f;
            g_q6t.tmi[t][b]   = 0;
            g_q6t.tfill[t][b] = 0;
        }
    }

    g_q6t.topk = (int)Ktop;
    g_q6t.B    = (int)B;
    g_t32.K           = Q4_D;
    g_t32.B           = (int)B;
    g_t32.no_dma      = 0;
    g_t32.also_linear = 0;
    g_t32.x_override  = (const float *)(g_io_base + cmd->x_off);

    for (int b0 = 0; b0 < (int)B; b0 += 4) {
        int nb = ((int)B - b0 > 4) ? 4 : ((int)B - b0);
        g_t32.b0 = b0;
        g_t32.nb = nb;
        g_q6t.b0 = b0;
        g_q6t.nb = nb;

        uint32_t mat = 0u, tile = 0u;
        unsigned slot = 0u;
        uint32_t mat_tiles = cmd->mats[0].out_dim >> 5;
        uint32_t cur_tiles = (mat_tiles < slab_tiles) ? mat_tiles : slab_tiles;
        dma_fill_desc0(&g_dma_bss_descs[0][slot],
                       (const void *)(uintptr_t)cmd->mats[0].w_va,
                       scratch, cur_tiles * tile_bytes, 1u);
        Q6_dmstart_A(&g_dma_bss_descs[0][slot].d);
        dispatch_hvx(JOB_QUANT_T32);

        uint32_t slab_idx = 0u;
        while (mat < nm) {
            if (Q6_R_dmwait() != 0u) { g_t32.x_override = 0; return 0; }

            const uint32_t cur_mat  = mat;
            const uint32_t cur_tile = tile;
            const uint32_t cur_nt   = cur_tiles;
            const uint8_t *cur_slab = scratch + (size_t)slot * slab_stride;

            tile += cur_tiles;
            if (tile >= mat_tiles) {
                mat++;
                tile = 0u;
                if (mat < nm) mat_tiles = cmd->mats[mat].out_dim >> 5;
            }
            slot ^= 1u;
            if (mat < nm) {
                uint32_t rem_tiles = mat_tiles - tile;
                cur_tiles = (rem_tiles < slab_tiles) ? rem_tiles : slab_tiles;
                const void *src = (const void *)(uintptr_t)(cmd->mats[mat].w_va + tile * tile_bytes);
                dma_fill_desc0(&g_dma_bss_descs[0][slot], src,
                               scratch + (size_t)slot * slab_stride,
                               cur_tiles * tile_bytes, 1u);
                Q6_dmstart_A(&g_dma_bss_descs[0][slot].d);
            }

            g_t32.slab_ptr = cur_slab;
            g_t32.tile_off = (int)cur_tile;
            g_t32.n_tiles  = (int)cur_nt;
            g_q6t.row_base = (int32_t)cmd->mats[cur_mat].s_va; /* mats[m].s_va carries global row_base */
            dispatch_hvx(JOB_Q6_TILE32);

            for (int i = 0; i < nb; i++) {
                if (g_q6t.dirty[b0 + i] && (slab_idx < 4u || (slab_idx & 3u) == 0u)) {
                    g_q6t.dirty[b0 + i] = 0;
                    float kth = q6_t32_global_kth(b0 + i, (int)Ktop);
                    if (kth > g_q6t.th_glob[b0 + i]) g_q6t.th_glob[b0 + i] = kth;
                }
            }
            slab_idx++;
        }
    }
    g_t32.x_override = 0;

    /* Merge 4 per-thread Top-K heaps into descending q4_top_ent_t[B][Q4_LM_TOPK] */
    q4_top_ent_t *out_all = (q4_top_ent_t *)(g_io_base + cmd->mats[0].y_off);
    for (uint32_t b = 0; b < B; b++) {
        q4_top_ent_t *dst = out_all + (size_t)b * Q4_LM_TOPK;
        for (uint32_t k = 0; k < Q4_LM_TOPK; k++) { dst[k].id = -1; dst[k].val = -1e30f; }
        float th = -1e30f;
        int   mi = 0;
        for (int t = 0; t < N_HVX_THREADS; t++) {
            for (uint32_t k = 0; k < Ktop; k++) {
                float v = g_q6t.top[t][b][k].val;
                int32_t id = g_q6t.top[t][b][k].id;
                if (id >= 0 && v > th) {
                    dst[mi].id  = id;
                    dst[mi].val = v;
                    float mv = dst[0].val; int mmi = 0;
                    for (uint32_t j = 1; j < Ktop; j++) { if (dst[j].val < mv) { mv = dst[j].val; mmi = (int)j; } }
                    th = mv; mi = mmi;
                }
            }
        }
        for (uint32_t i = 1; i < Ktop; i++) {
            q4_top_ent_t key = dst[i];
            int j = (int)i - 1;
            while (j >= 0 && dst[j].val < key.val) { dst[j + 1] = dst[j]; j--; }
            dst[j + 1] = key;
        }
    }
    *out_flush_bytes = (B * Q4_LM_TOPK * (uint32_t)sizeof(q4_top_ent_t) + 127u) & ~127u;
    return 1;
}

#include "qwen4_n5_q233.h"
#include "qwen4_n5_gdp.h"
#include "qwen4_gdn_step.h"

/* ---------------- Main dspqueue Command Dispatch Loop ---------------- */
static uint32_t g_cur_pwr_mode = Q4_PWR_PREFILL_TURBO;
#ifdef Q4_EXPERIMENTAL_HMX
static int g_hmx_clk_on = 0;
#endif
static int set_power_mode(uint32_t mode);
static int set_turbo_power(void);

static void dsp_queue_loop(void *arg) {
    (void)arg;
    g_q0_hvx_locked = 0;
    if (qurt_hvx_lock) { qurt_hvx_lock(2); g_q0_hvx_locked = 1; }
    if (g_pool_parked) hvx_pool_unpark();
    q4_npu_cmd_t cmd;
    struct q4_dq_buffer rx_bufs[32];
    struct q4_dq_buffer tx_bufs[4];
    int active_spins = 0;

    for (;;) {
        if (atomic_load_explicit(&g_q_stop, memory_order_acquire)) break;
        uint32_t fl = 0, nb = 0, ml = 0;
        int rc = -1;
        if (dspqueue_read_noblock && active_spins > 0) {
            while (active_spins > 0) {
                if (atomic_load_explicit(&g_q_stop, memory_order_acquire)) break;
                rc = dspqueue_read_noblock(g_dq, &fl, 32, &nb, rx_bufs, sizeof(cmd), &ml, cmd.raw);
                if (rc == 0) break;
                __asm__ volatile("pause(#32)" ::: "memory");
                active_spins--;
            }
        }
        if (atomic_load_explicit(&g_q_stop, memory_order_acquire)) break;
        if (rc != 0) {
            /* Bounded 50 ms wait (instead of infinite Q4_DQ_TIMEOUT_NONE) so host SIGKILL teardown never deadlocks! */
            rc = dspqueue_read(g_dq, &fl, 32, &nb, rx_bufs, sizeof(cmd), &ml, cmd.raw, 50000u);
            if (atomic_load_explicit(&g_q_stop, memory_order_acquire)) break;
            if (rc == 12 || rc == (int)0x8000040Cu) { /* AEE_EEXPIRED */
                active_spins = 0;
                continue;
            }
            if (rc != 0) break;
        }
        active_spins = g_pool_parked ? 0 : ((g_cur_pwr_mode == Q4_PWR_PREFILL_TURBO) ? 40000 : 12000);
        if (__builtin_expect(g_pool_parked, 0) &&
            cmd.hdr.op != Q4_OP_PWR_VOTE && cmd.hdr.op != Q4_OP_STOP && cmd.hdr.op != Q4_OP_NOP) {
            (void)set_power_mode(Q4_PWR_PREFILL_TURBO);
            hvx_pool_unpark();
            active_spins = 40000;
        }
#ifdef Q4_EXPERIMENTAL_HMX
        if (__builtin_expect(g_hmx_mode && !g_hmx_clk_on &&
            ((cmd.hdr.op >= Q4_OP_HMX_FP16_GEMM && cmd.hdr.op <= Q4_OP_MOE_MACRO_LIST) ||
             (cmd.hdr.op >= Q4_OP_Q4_GEMM_LARGE && cmd.hdr.op <= Q4_OP_HC_COLLAPSE_LARGE)), 0)) {
            (void)set_power_mode(Q4_PWR_PREFILL_TURBO);
        }
#endif

        uint64_t t0 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : 0;
        q4_npu_resp_t resp = { cmd.hdr.seq, 0, 0, 0 };
        uint32_t n_tx_bufs = 0;
        uint32_t post_sh_va = 0u;
        int      post_sh_B  = 0;

        if (cmd.hdr.op != Q4_OP_MOE_Q4_BATCH) g_sh_pre_valid = 0;
        if (g_vtcm_pre_va && cmd.hdr.op != Q4_OP_Q4_TILE32_DMA &&
            cmd.hdr.op != Q4_OP_PRELOAD_VTCM && cmd.hdr.op != Q4_OP_N5_GDP_BLOCK) {
            vtcm_preload_drain();
        }

        if (cmd.hdr.op == Q4_OP_STOP) {
            dspqueue_write(g_dq, Q4_DQ_PKT_MESSAGE, 0, 0, sizeof(resp), (const uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);
            break;
        } else if (cmd.hdr.op == Q4_OP_Q8_GEMV && g_io_base) {
            g_cur_gemv = cmd.gemv;
            const float *x = (const float *)(g_io_base + g_cur_gemv.x_off);
            quantize_x_linear(x, (int)g_cur_gemv.in_dim, (int)g_cur_gemv.group_size, g_sc->xq, g_sc->xsc, g_sc->xsx);
            dispatch_hvx((g_cur_gemv.group_size == 128) ? JOB_Q8_G128 : JOB_Q8_G64);
            /* Single merged cache flush covering all contiguous batched outputs in g_io_base! */
            uint32_t y_start = g_cur_gemv.mats[0].y_off;
            uint32_t last_m  = (g_cur_gemv.n_mats > 0 && g_cur_gemv.n_mats <= 4) ? (g_cur_gemv.n_mats - 1u) : 0u;
            uint32_t y_end   = g_cur_gemv.mats[last_m].y_off + g_cur_gemv.mats[last_m].out_dim * 4u;
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = y_start;
            tx_bufs[0].size    = (y_end > y_start) ? (y_end - y_start) : 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if ((cmd.hdr.op == Q4_OP_Q4_GEMV || cmd.hdr.op == Q4_OP_Q4_GEMV_DMA) && g_io_base) {
#ifdef Q4_EXPERIMENTAL_HMX
            resp.reserved = cmd.hdr.op == Q4_OP_Q4_GEMV_DMA && run_q4_gemv_dma(&cmd.gemv);
#endif
            g_cur_gemv = cmd.gemv;
            if (!resp.reserved) {
                const float *x = (const float *)(g_io_base + g_cur_gemv.x_off);
                if (g_cur_gemv.in_dim >= 2048u) {
                    g_quant_x = x; g_quant_K = (int)g_cur_gemv.in_dim;
                    dispatch_hvx(JOB_QUANT_Q4);
                } else {
                    quantize_x_deinterleaved_g64(x, (int)g_cur_gemv.in_dim, g_sc->xev, g_sc->xod, g_sc->xsc, g_sc->xsx);
                }
                dispatch_hvx(JOB_Q4_G64);
            }
            uint32_t y_start = g_cur_gemv.mats[0].y_off;
            uint32_t last_m  = (g_cur_gemv.n_mats > 0 && g_cur_gemv.n_mats <= 4) ? (g_cur_gemv.n_mats - 1u) : 0u;
            uint32_t y_end   = g_cur_gemv.mats[last_m].y_off + g_cur_gemv.mats[last_m].out_dim * 4u;
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = y_start;
            tx_bufs[0].size    = (y_end > y_start) ? (y_end - y_start) : 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_Q4_TILE32_DMA && g_io_base) {
            int ok = run_q4_tile32_dma(&cmd.gemv);
            resp.reserved = (uint32_t)ok;
            resp.status   = ok ? 0 : -1;
            if (ok) {
                uint32_t y_start = g_cur_gemv.mats[0].y_off;
                uint32_t last_m  = (g_cur_gemv.n_mats > 0 && g_cur_gemv.n_mats <= 4) ? (g_cur_gemv.n_mats - 1u) : 0u;
                uint32_t y_end   = g_cur_gemv.mats[last_m].y_off +
                                   g_cur_gemv.mats[last_m].out_dim * g_cur_gemv.batch * 4u;
                tx_bufs[0].fd      = g_io_fd;
                tx_bufs[0].offset  = y_start;
                tx_bufs[0].size    = (y_end > y_start) ? (y_end - y_start) : 64u;
                tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                tx_bufs[0].address = 0;
                n_tx_bufs = 1;
            }
        } else if (cmd.hdr.op == Q4_OP_HC_TILE32_DMA && g_io_base) {
            int ok = run_hc_tile32_dma(&cmd.hc);
            resp.reserved = ok ? 1u : 0u;
            resp.status   = ok ? 0 : -1;
            if (ok) {
                uint32_t B = g_cur_hc.batch;
                tx_bufs[0].fd      = g_io_fd;
                tx_bufs[0].offset  = g_cur_hc.y_off;
                tx_bufs[0].size    = B * Q4_D * 4u + 64u;
                tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                tx_bufs[0].address = 0;
                n_tx_bufs = 1;
                if (g_cur_hc.sh_exp_va && B >= 2u && B <= 4u) {
                    post_sh_va = g_cur_hc.sh_exp_va;
                    post_sh_B  = (int)B;
                }
            }
        } else if (cmd.hdr.op == Q4_OP_PRELOAD_VTCM) {
            size_t scratch_size = 0;
            uint8_t *scratch = vtcm_dma_scratch(&scratch_size);
            vtcm_preload_drain();
            if (scratch && cmd.preload.src_va && cmd.preload.bytes > 0u &&
                cmd.preload.bytes <= (uint32_t)scratch_size) {
                dma_fill_desc0(&g_dma_bss_descs[0][0],
                               (const void *)(uintptr_t)cmd.preload.src_va,
                               scratch, cmd.preload.bytes, 1u);
                Q6_dmstart_A(&g_dma_bss_descs[0][0].d);
                g_vtcm_pre_va    = cmd.preload.src_va;
                g_vtcm_pre_bytes = cmd.preload.bytes;
                resp.reserved    = 1u;
            } else {
                resp.reserved = 0u;
            }
        } else if (cmd.hdr.op == Q4_OP_Q6_TILE32_DMA && g_io_base) {
            uint32_t fl_sz = 0u;
            int ok = run_q6_tile32_dma(&cmd.gemv, &fl_sz);
            resp.reserved = ok ? 1u : 0u;
            resp.status   = ok ? 0 : -1;
            if (ok) {
                tx_bufs[0].fd      = g_io_fd;
                tx_bufs[0].offset  = cmd.gemv.mats[0].y_off;
                tx_bufs[0].size    = fl_sz;
                tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                tx_bufs[0].address = 0;
                n_tx_bufs = 1;
            }
        } else if (cmd.hdr.op == Q4_OP_HC_COLLAPSE && g_io_base) {
            g_cur_hc = cmd.hc;
            g_quant_x = (const float *)(g_io_base + g_cur_hc.x_off);
            g_quant_K = 8192;
            dispatch_hvx(g_cur_hc.inj_w_va ? JOB_QUANT_HC : JOB_QUANT_Q4);
            dispatch_hvx(JOB_HC_DOWN);
            for (int i = 0; i < 256; i++) g_sc->hc_z[i] = fast_silu(g_sc->hc_z[i] * 0.25f);
            quantize_x_deinterleaved_g64(g_sc->hc_z, 256, g_sc->xev, g_sc->xod, g_sc->xsc, g_sc->xsx);
            dispatch_hvx(JOB_HC_UP);
            dispatch_hvx(JOB_HC_COLLAPSE);
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_hc.y_off;
            tx_bufs[0].size    = Q4_D * 4u + 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_Q6_GEMV && g_io_base) {
            g_cur_gemv = cmd.gemv;
            dispatch_hvx(JOB_QUANT_Q6P);
            dispatch_hvx(JOB_Q6P_G64);
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_gemv.mats[0].y_off;
            tx_bufs[0].size    = g_cur_gemv.mats[0].out_dim * 4u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_Q6_GEMV_ARGMAX && g_io_base) {
            g_cur_gemv = cmd.gemv;
            dispatch_hvx(JOB_QUANT_Q6P);
            dispatch_hvx(JOB_Q6P_ARGMAX);
            int32_t b1_id = 0, b2_id = 0;
            float b1_val = -1e30f, b2_val = -1e30f;
            for (int t = 0; t < N_HVX_THREADS; t++) {
                float v1 = g_sc->argmax_res[t].best1_val;
                int32_t i1 = g_sc->argmax_res[t].best1_id;
                float v2 = g_sc->argmax_res[t].best2_val;
                int32_t i2 = g_sc->argmax_res[t].best2_id;
                if (v1 > b1_val) { b2_val = b1_val; b2_id = b1_id; b1_val = v1; b1_id = i1; }
                else if (v1 > b2_val) { b2_val = v1; b2_id = i1; }
                if (v2 > b1_val) { b2_val = b1_val; b2_id = b1_id; b1_val = v2; b1_id = i2; }
                else if (v2 > b2_val) { b2_val = v2; b2_id = i2; }
            }
            uint32_t *out4 = (uint32_t *)(g_io_base + g_cur_gemv.mats[0].y_off);
            union { float f; uint32_t u; } u1, u2;
            u1.f = b1_val; u2.f = b2_val;
            out4[0] = (uint32_t)b1_id;
            out4[1] = (uint32_t)b2_id;
            out4[2] = u1.u;
            out4[3] = u2.u;
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_gemv.mats[0].y_off;
            tx_bufs[0].size    = 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_Q4_GEMM && g_io_base) {
            g_cur_gemv = cmd.gemv;
            int B = (int)g_cur_gemv.batch;
            if (B < 1) B = 1; if (B > 4) B = 4;
            g_cur_gemv.batch = (uint32_t)B;
            dispatch_hvx(JOB_QUANT_Q4_B);
            dispatch_hvx(JOB_Q4_GEMM);
            uint32_t y_start = g_cur_gemv.mats[0].y_off;
            uint32_t last_m  = (g_cur_gemv.n_mats > 0 && g_cur_gemv.n_mats <= 4) ? (g_cur_gemv.n_mats - 1u) : 0u;
            uint32_t y_end   = g_cur_gemv.mats[last_m].y_off + g_cur_gemv.mats[last_m].out_dim * (uint32_t)B * 4u;
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = y_start;
            tx_bufs[0].size    = (y_end > y_start) ? (y_end - y_start) : 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_Q6_GEMM && g_io_base) {
            g_cur_gemv = cmd.gemv;
            int B = (int)g_cur_gemv.batch;
            if (B < 1) B = 1; if (B > 4) B = 4;
            g_cur_gemv.batch = (uint32_t)B;
            dispatch_hvx(JOB_QUANT_Q6P_B);
            dispatch_hvx(JOB_Q6P_GEMM);
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_gemv.mats[0].y_off;
            tx_bufs[0].size    = g_cur_gemv.mats[0].out_dim * (uint32_t)B * 4u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_Q6_TOP48 && g_io_base) {
            g_cur_gemv = cmd.gemv;
            int B = (int)g_cur_gemv.batch;
            if (B < 1) B = 1; if (B > 4) B = 4;
            g_cur_gemv.batch = (uint32_t)B;
            if (g_cur_gemv.n_mats > 2u) g_cur_gemv.n_mats = 2u;
            dispatch_hvx(B == 1 ? JOB_QUANT_Q6P : JOB_QUANT_Q6P_B);
            dispatch_hvx(JOB_Q6P_TOP48);
            q4_top_ent_t *out_all = (q4_top_ent_t *)(g_io_base + g_cur_gemv.mats[0].y_off);
            for (int b = 0; b < B; b++) {
                q4_top_ent_t *dst = out_all + (size_t)b * Q4_LM_TOPK;
                float th = 1e30f;
                int mi = 0;
                for (int k = 0; k < Q4_LM_TOPK; k++) {
                    dst[k] = g_sc->lm_top[0][b][k];
                    if (dst[k].val < th) { th = dst[k].val; mi = k; }
                }
                for (int t = 1; t < N_HVX_THREADS; t++) {
                    for (int k = 0; k < Q4_LM_TOPK; k++) {
                        float v = g_sc->lm_top[t][b][k].val;
                        if (v > th) top48_insert(dst, &th, &mi, g_sc->lm_top[t][b][k].id, v);
                    }
                }
                for (int i = 1; i < Q4_LM_TOPK; i++) {
                    q4_top_ent_t key = dst[i];
                    int j = i - 1;
                    while (j >= 0 && dst[j].val < key.val) { dst[j + 1] = dst[j]; j--; }
                    dst[j + 1] = key;
                }
            }
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_gemv.mats[0].y_off;
            tx_bufs[0].size    = ((uint32_t)B * Q4_LM_TOPK * (uint32_t)sizeof(q4_top_ent_t) + 63u) & ~63u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_MOE_Q4 && g_io_base) {
            g_cur_moe = cmd.moe;
            if (g_cur_moe.n_exp > Q4_MOE_MAX_EXP) g_cur_moe.n_exp = Q4_MOE_MAX_EXP;
            if (g_cur_moe.dirty_mask) {
                for (uint32_t e = 0; e < g_cur_moe.n_exp; e++) {
                    if ((g_cur_moe.dirty_mask >> e) & 1u) {
                        q4_dcache_inval(g_cur_moe.exp_va[e], 3u * Q4_EXPERT_ONE);
                    }
                }
            }
            if (g_cur_moe.accumulate) {
                q4_dcache_inval((uint32_t)(uintptr_t)(g_io_base + g_cur_moe.y_off), Q4_D * 4u);
            }
            g_quant_x = (const float *)(g_io_base + g_cur_moe.x_off);
            g_quant_K = Q4_D;
            dispatch_hvx(JOB_QUANT_Q4);
            dispatch_hvx(JOB_MOE_GU);
            dispatch_hvx(JOB_MOE_SILU);
            dispatch_hvx(JOB_MOE_DOWN);
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_moe.y_off;
            tx_bufs[0].size    = Q4_D * 4u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_HC_COLLAPSE_BATCH && g_io_base) {
            g_cur_hc = cmd.hc;
            int B = (int)g_cur_hc.batch;
            if (B < 1) B = 1; if (B > 4) B = 4;
            g_cur_hc.batch = (uint32_t)B;
            dispatch_hvx(JOB_QUANT_HC_B);
            dispatch_hvx(JOB_HC_DOWN_B);
            for (int b = 0; b < B; b++) hvx_hc_silu_quant_256(b);
            dispatch_hvx(JOB_HC_UP_B);
            dispatch_hvx(JOB_HC_COLL_B);
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_hc.y_off;
            tx_bufs[0].size    = (uint32_t)B * Q4_D * 4u + 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
            if (g_cur_hc.sh_exp_va && B >= 2 && B <= 4) {
                post_sh_va = g_cur_hc.sh_exp_va;
                post_sh_B  = B;
            }
        } else if (cmd.hdr.op == Q4_OP_MOE_Q4_BATCH && g_io_base) {
            g_cur_moe_b = cmd.moe_b;
            int B = (int)g_cur_moe_b.batch;
            if (B < 1) B = 1; if (B > 4) B = 4;
            int ne = (int)g_cur_moe_b.n_exp;
            if (ne > Q4_MOE_BATCH_MAX_EXP) ne = Q4_MOE_BATCH_MAX_EXP;
            g_cur_moe_b.batch = (uint32_t)B;
            g_cur_moe_b.n_exp = (uint32_t)ne;
            const q4_moe_batch_exp_t *src_e = (const q4_moe_batch_exp_t *)(g_io_base + g_cur_moe_b.desc_off);
            int np = 0;
            for (int e = 0; e < ne; e++) {
                g_mb_exps[e] = src_e[e];
                g_mb_pair_base[e] = (uint8_t)np;
                uint32_t msk = src_e[e].tok_mask;
                int cnt = 0;
                for (int b = 0; b < B; b++) {
                    if ((msk & (1u << b)) && np < Q4_MOE_BATCH_MAX_PAIRS) {
                        g_mb_toks[e][cnt++] = (uint8_t)b;
                        g_mb_pair_tok[np] = (uint8_t)b;
                        g_mb_pair_w[np]   = src_e[e].w[b];
                        np++;
                    }
                }
                g_mb_ntoks[e] = (uint8_t)cnt;
            }
            g_mb_n_pairs = np;
            int sh_pre_hit = (g_sh_pre_valid && ne >= 1 && B == g_sh_pre_batch &&
                              !(g_cur_moe_b.dirty_mask & 1u) &&
                              g_mb_exps[0].exp_va == g_sh_pre_va &&
                              g_mb_ntoks[0] == (uint8_t)B && g_mb_pair_base[0] == 0u);
            if (g_cur_moe_b.dirty_mask) {
                for (int e = 0; e < ne; e++) {
                    if ((g_cur_moe_b.dirty_mask >> e) & 1u) {
                        q4_dcache_inval(g_mb_exps[e].exp_va, 3u * Q4_EXPERT_ONE);
                    }
                }
            }
            if (g_cur_moe_b.accumulate) {
                q4_dcache_inval((uint32_t)(uintptr_t)(g_io_base + g_cur_moe_b.y_off), (uint32_t)B * Q4_D * 4u);
            }
            if (sh_pre_hit) {
                const float *x_in = (const float *)(g_io_base + g_cur_moe_b.x_off);
                for (int b = 0; b < B; b++) {
                    if (g_mb_toks[0][b] != (uint8_t)b ||
                        x_in[(size_t)b * Q4_D] != g_sc->y_sub_b[b][0] ||
                        x_in[(size_t)b * Q4_D + Q4_D - 1] != g_sc->y_sub_b[b][Q4_D - 1]) {
                        sh_pre_hit = 0;
                        break;
                    }
                }
            }
            g_sh_pre_valid = 0;
            if (sh_pre_hit) {
                g_mb_gu_start_exp = 1;
                if (ne > 1) dispatch_hvx(JOB_MOE_B_GU);
                g_mb_gu_start_exp = 0;
            } else {
                g_cur_gemv.in_dim = Q4_D;
                g_cur_gemv.batch  = (uint32_t)B;
                g_cur_gemv.x_off  = g_cur_moe_b.x_off;
                dispatch_hvx(JOB_QUANT_Q4_B);
                g_mb_gu_start_exp = 0;
                dispatch_hvx(JOB_MOE_B_GU);
            }
            dispatch_hvx(JOB_MOE_B_SILU);
            dispatch_hvx(JOB_MOE_B_DOWN);
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_moe_b.y_off;
            tx_bufs[0].size    = (uint32_t)B * Q4_D * 4u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_OUT_RES_HC_BATCH && g_io_base) {
            g_cur_out_hc = cmd.out_hc;
            int B = (int)g_cur_out_hc.batch;
            if (B < 1) B = 1; if (B > 4) B = 4;
            g_cur_out_hc.batch = (uint32_t)B;

            /* Stage 1: out_proj (4096 -> 2048 Q4 GEMM) directly into VTCM g_sc->y_sub_b[B][2048] */
            g_cur_gemv.in_dim = g_cur_out_hc.in_dim;
            g_cur_gemv.group_size = 64u;
            g_cur_gemv.n_mats = 1u;
            g_cur_gemv.x_off  = g_cur_out_hc.x_off;
            g_cur_gemv.batch  = (uint32_t)B;
            g_cur_gemv.mats[0].w_va    = g_cur_out_hc.out_w_va;
            g_cur_gemv.mats[0].s_va    = g_cur_out_hc.out_s_va;
            g_cur_gemv.mats[0].b_va    = g_cur_out_hc.out_b_va;
            g_cur_gemv.mats[0].out_dim = Q4_D;
            g_cur_gemv.mats[0].y_off   = 0u;
            g_q4_gemm_y_override = g_sc->y_sub_b[0];
            dispatch_hvx(JOB_QUANT_Q4_B);
            dispatch_hvx(JOB_Q4_GEMM);
            g_q4_gemm_y_override = 0;

            /* Stage 2: Parallel VTCM residual inject + 0-centered RMSNorm -> H_out + VTCM g_sc->hn_b[B][8192] */
            dispatch_hvx(JOB_RES_RMS_HC_B);

            /* Stage 3: Batched mlp_hc reading directly from VTCM g_sc->hn_b[B][8192] -> x_in + inj_mlp */
            g_cur_hc.batch     = (uint32_t)B;
            g_cur_hc.down_w_va = g_cur_out_hc.down_w_va;
            g_cur_hc.down_s_va = g_cur_out_hc.down_s_va;
            g_cur_hc.down_b_va = g_cur_out_hc.down_b_va;
            g_cur_hc.up_w_va   = g_cur_out_hc.up_w_va;
            g_cur_hc.up_s_va   = g_cur_out_hc.up_s_va;
            g_cur_hc.up_b_va   = g_cur_out_hc.up_b_va;
            g_cur_hc.inj_w_va  = g_cur_out_hc.inj_w_va;
            g_cur_hc.inj_s_va  = g_cur_out_hc.inj_s_va;
            g_cur_hc.inj_b_va  = g_cur_out_hc.inj_b_va;
            g_cur_hc.x_off     = 0u;
            g_cur_hc.y_off     = g_cur_out_hc.y_off;
            g_hc_hn_override   = g_sc->hn_b[0];
            dispatch_hvx(JOB_QUANT_HC_B);
            dispatch_hvx(JOB_HC_DOWN_B);
            for (int b = 0; b < B; b++) hvx_hc_silu_quant_256(b);
            dispatch_hvx(JOB_HC_UP_B);
            dispatch_hvx(JOB_HC_COLL_B);
            g_hc_hn_override   = 0;

            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_out_hc.y_off;
            tx_bufs[0].size    = (uint32_t)B * Q4_D * 4u + 128u + (uint32_t)B * 8192u * 4u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_Q4_GEMM_LARGE && g_io_base) {
            g_cur_gemv = cmd.gemv;
            int B = (int)g_cur_gemv.batch;
            if (B < 1) B = 1; if (B > Q4_GEMM_L_MAX_B) B = Q4_GEMM_L_MAX_B;
            g_cur_gemv.batch = (uint32_t)B;
            if (g_cur_gemv.n_mats > 4u) g_cur_gemv.n_mats = 4u;
            dispatch_hvx(JOB_QUANT_Q4_L);
#ifdef Q4_EXPERIMENTAL_HMX
            if (!hmx_gemm(&resp))
#endif
                dispatch_hvx(JOB_Q4_GEMM_L);
            uint32_t y_start = g_cur_gemv.mats[0].y_off;
            uint32_t last_m  = (g_cur_gemv.n_mats > 0u) ? (g_cur_gemv.n_mats - 1u) : 0u;
            uint32_t y_end   = g_cur_gemv.mats[last_m].y_off + g_cur_gemv.mats[last_m].out_dim * (uint32_t)B * 4u;
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = y_start;
            tx_bufs[0].size    = (y_end > y_start) ? (y_end - y_start) : 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_Q8_GEMM_LARGE && g_io_base) {
            g_cur_gemv = cmd.gemv;
            int B = (int)g_cur_gemv.batch;
            if (B < 1) B = 1; if (B > Q4_GEMM_L_MAX_B) B = Q4_GEMM_L_MAX_B;
            g_cur_gemv.batch = (uint32_t)B;
            if (g_cur_gemv.n_mats > 4u) g_cur_gemv.n_mats = 4u;
            dispatch_hvx(JOB_QUANT_Q8_L);
            dispatch_hvx(JOB_Q8_GEMM_L);
            uint32_t y_start = g_cur_gemv.mats[0].y_off;
            uint32_t last_m  = (g_cur_gemv.n_mats > 0u) ? (g_cur_gemv.n_mats - 1u) : 0u;
            uint32_t y_end   = g_cur_gemv.mats[last_m].y_off + g_cur_gemv.mats[last_m].out_dim * (uint32_t)B * 4u;
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = y_start;
            tx_bufs[0].size    = (y_end > y_start) ? (y_end - y_start) : 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_MOE_Q4_MACRO && g_io_base) {
            g_cur_moe_macro = cmd.moe_macro;
            int B = (int)g_cur_moe_macro.batch;
            if (B < 1) B = 1; if (B > Q4_GEMM_L_MAX_B) B = Q4_GEMM_L_MAX_B;
            g_cur_moe_macro.batch = (uint32_t)B;
            if (g_cur_moe_macro.qx_va) {
                dispatch_hvx(JOB_MOE_L_GATHER);
            } else {
                g_cur_gemv.in_dim = Q4_D;
                g_cur_gemv.batch  = (uint32_t)B;
                g_cur_gemv.x_off  = g_cur_moe_macro.x_off;
                dispatch_hvx(JOB_QUANT_Q4_L);
            }
#ifdef Q4_EXPERIMENTAL_HMX
            if (!hmx_moe_macro(&resp)) {
                dispatch_hvx(JOB_MOE_L_GU);
                dispatch_hvx(JOB_MOE_L_SILU);
                dispatch_hvx(JOB_MOE_L_DOWN);
            }
#else
            dispatch_hvx(JOB_MOE_L_GU);
            dispatch_hvx(JOB_MOE_L_SILU);
            dispatch_hvx(JOB_MOE_L_DOWN);
#endif
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_moe_macro.y_off;
            tx_bufs[0].size    = (uint32_t)B * Q4_D * 4u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_HC_COLLAPSE_LARGE && g_io_base) {
            g_cur_hc = cmd.hc;
            int B = (int)g_cur_hc.batch;
            if (B < 1) B = 1; if (B > Q4_GEMM_L_MAX_B) B = Q4_GEMM_L_MAX_B;
            g_cur_hc.batch = (uint32_t)B;
            g_cur_gemv.in_dim = 8192u;
            g_cur_gemv.batch  = (uint32_t)B;
            g_cur_gemv.x_off  = g_cur_hc.x_off;
            dispatch_hvx(JOB_QUANT_Q4_L);
#ifdef Q4_EXPERIMENTAL_HMX
            if (!hmx_hc_collapse(&resp)) {
                dispatch_hvx(JOB_HC_L_DOWN);
                dispatch_hvx(JOB_HC_L_SILU);
                dispatch_hvx(JOB_HC_L_UP_COLL);
            }
#else
            dispatch_hvx(JOB_HC_L_DOWN);
            dispatch_hvx(JOB_HC_L_SILU);
            dispatch_hvx(JOB_HC_L_UP_COLL);
#endif
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_hc.y_off;
            tx_bufs[0].size    = (uint32_t)B * Q4_D * 4u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op == Q4_OP_HMX_FP16_GEMM && g_io_base) {
#ifdef Q4_EXPERIMENTAL_HMX
            g_cur_gemv = cmd.gemv;
            if (hmx_f16_gemm_cmd(&resp)) {
                uint32_t fl = g_cur_gemv.group_size >> 16;
                if (!(fl & Q4_HMX_F_NO_Y_FLUSH)) {
                    uint32_t B       = g_cur_gemv.batch;
                    uint32_t y_elem  = (fl & Q4_HMX_F_Y_FP16) ? 2u : 4u;
                    uint32_t y_start = g_cur_gemv.mats[0].y_off;
                    uint32_t last_m  = g_cur_gemv.n_mats - 1u;
                    uint32_t y_end   = g_cur_gemv.mats[last_m].y_off + g_cur_gemv.mats[last_m].out_dim * B * y_elem;
                    tx_bufs[0].fd      = g_io_fd;
                    tx_bufs[0].offset  = y_start;
                    tx_bufs[0].size    = (y_end > y_start) ? ((y_end - y_start + 63u) & ~63u) : 64u;
                    tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[0].address = 0;
                    n_tx_bufs = 1;
                }
            }
#else
            resp.status = -1;
#endif
        } else if (cmd.hdr.op == Q4_OP_HMX_FP16_HC && g_io_base) {
#ifdef Q4_EXPERIMENTAL_HMX
            g_cur_hc = cmd.hc;
            if (hmx_f16_hc_collapse_cmd(&resp)) {
                uint32_t B      = g_cur_hc.batch;
                uint32_t fl     = g_cur_hc.sh_exp_va;
                uint32_t y_elem = (fl & Q4_HMX_F_Y_FP16) ? 2u : 4u;
                uint32_t y_sz   = B * Q4_D * y_elem;
                uint32_t inj_sz = g_cur_hc.inj_w_va ? ((B * 16u + 63u) & ~63u) : 0u;
                uint32_t prof_sz = (fl & 0x80u) ? 64u : 0u;
                if (!(fl & Q4_HMX_F_NO_Y_FLUSH)) {
                    tx_bufs[0].fd      = g_io_fd;
                    tx_bufs[0].offset  = g_cur_hc.y_off;
                    tx_bufs[0].size    = y_sz + inj_sz + prof_sz;
                    tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[0].address = 0;
                    n_tx_bufs = 1;
                } else if (inj_sz) {
                    tx_bufs[0].fd      = g_io_fd;
                    tx_bufs[0].offset  = g_cur_hc.y_off + y_sz;
                    tx_bufs[0].size    = inj_sz;
                    tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[0].address = 0;
                    n_tx_bufs = 1;
                }
            }
#else
            resp.status = -1;
#endif
        } else if (cmd.hdr.op == Q4_OP_HMX_FP16_MOE && g_io_base) {
#ifdef Q4_EXPERIMENTAL_HMX
            g_cur_moe_macro = cmd.moe_macro;
            if (hmx_f16_moe_macro_cmd(&resp)) {
                tx_bufs[0].fd      = g_io_fd;
                tx_bufs[0].offset  = g_cur_moe_macro.y_off;
                tx_bufs[0].size    = g_cur_moe_macro.batch * Q4_D * 4u;
                tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                tx_bufs[0].address = 0;
                n_tx_bufs = 1;
            }
#else
            resp.status = -1;
#endif
        } else if (cmd.hdr.op == Q4_OP_MOE_MACRO_LIST && g_io_base) {
#ifdef Q4_EXPERIMENTAL_HMX
            uint32_t y_size = hmx_f16_moe_list(&cmd.moe_list, &resp);
            if (y_size) {
                tx_bufs[0] = (struct q4_dq_buffer){g_io_fd, y_size, cmd.moe_list.y_off,
                    Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP, {0}};
                n_tx_bufs = 1;
            }
#else
            resp.status = -1;
#endif
        } else if (cmd.hdr.op == Q4_OP_HMX_DELTANET && g_io_base) {
#ifdef Q4_EXPERIMENTAL_HMX
            g_cur_dn = cmd.dn;
            if (hmx_dn_cmd(&resp)) {
                if (!(g_cur_dn.flags & Q4_DN_F_NO_Y_FLUSH)) {
                    uint32_t y_elem = (g_cur_dn.flags & Q4_DN_F_Y_FP16) ? 2u : 4u;
                    tx_bufs[n_tx_bufs].fd      = g_io_fd;
                    tx_bufs[n_tx_bufs].offset  = g_cur_dn.y_off;
                    tx_bufs[n_tx_bufs].size    = g_cur_dn.batch * 4096u * y_elem;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                }
                if (g_cur_dn.flags & Q4_DN_F_EXPORT_S) {
                    tx_bufs[n_tx_bufs].fd      = g_io_fd;
                    tx_bufs[n_tx_bufs].offset  = g_cur_dn.s_out_io_off;
                    tx_bufs[n_tx_bufs].size    = 32u * 128u * 128u * 2u + 64u;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                    if (g_cur_dn.flags & Q4_DN_F_DSP_CONV) {
                        tx_bufs[n_tx_bufs].fd      = g_io_fd;
                        tx_bufs[n_tx_bufs].offset  = g_cur_dn.conv_out_off;
                        tx_bufs[n_tx_bufs].size    = 3u * 8192u * 4u;
                        tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                        tx_bufs[n_tx_bufs].address = 0;
                        n_tx_bufs++;
                    }
                }
            }
#else
            resp.status = -1;
#endif
        } else if (cmd.hdr.op == Q4_OP_HMX_FA && g_io_base) {
#ifdef Q4_EXPERIMENTAL_HMX
            g_cur_fa = cmd.fa;
            if (hmx_fa_cmd(&resp)) {
                if (!(g_cur_fa.flags & Q4_FA_F_NO_O_FLUSH)) {
                    uint32_t o_elem = (g_cur_fa.flags & Q4_FA_F_O_FP16) ? 2u : 4u;
                    tx_bufs[n_tx_bufs].fd      = g_io_fd;
                    tx_bufs[n_tx_bufs].offset  = g_cur_fa.o_off;
                    tx_bufs[n_tx_bufs].size    = g_cur_fa.batch * 4096u * o_elem;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                }
            }
#else
            resp.status = -1;
#endif
        } else if (cmd.hdr.op == Q4_OP_PWR_VOTE) {
            uint32_t mode = cmd.pwr.mode;
            int prc;
            if (mode == Q4_PWR_IDLE) {
                g_sh_pre_valid = 0;
                hvx_pool_park();
                prc = set_power_mode(Q4_PWR_IDLE);
                active_spins = 0;
            } else {
                prc = set_power_mode(mode);
                hvx_pool_unpark();
                active_spins = (mode == Q4_PWR_PREFILL_TURBO) ? 40000 : 12000;
            }
            resp.status   = (prc == 0) ? 0 : prc;
            resp.reserved = mode;
        } else if (cmd.hdr.op == Q4_OP_N5_Q233_EXPERT && g_io_base) {
            uint32_t y_bytes = 0u;
            int ok = run_n5_q233_expert(&cmd.n5_q233, &y_bytes);
            resp.reserved = ok ? cmd.n5_q233.n_exp : 0u;
            resp.status   = ok ? 0 : -1;
            if (ok && y_bytes > 0u) {
                tx_bufs[0].fd      = g_io_fd;
                tx_bufs[0].offset  = cmd.n5_q233.y_off;
                tx_bufs[0].size    = (y_bytes + 63u) & ~63u;
                tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                tx_bufs[0].address = 0;
                n_tx_bufs = 1;
            }
        } else if (cmd.hdr.op == Q4_OP_N5_GDP_BLOCK && g_io_base) {
            uint32_t y_bytes = 0u;
            int ok = run_n5_gdp_block(&cmd.n5_gdp, &y_bytes);
            if (g_vtcm_pre_va) vtcm_preload_drain();
            resp.reserved = ok ? cmd.n5_gdp.batch : 0u;
            resp.status   = ok ? 0 : -1;
            if (ok) {
                if (y_bytes > 0u) {
                    tx_bufs[n_tx_bufs].fd      = g_io_fd;
                    tx_bufs[n_tx_bufs].offset  = cmd.n5_gdp.y_off;
                    tx_bufs[n_tx_bufs].size    = (y_bytes + 63u) & ~63u;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                }
                if ((cmd.n5_gdp.flags & (Q4_N5_GDP_F_FLUSH_STATE | Q4_N5_GDP_F_SYNC_ONLY)) &&
                    cmd.n5_gdp.state_fd != 0u && cmd.n5_gdp.state_fd_sz > 0u) {
                    tx_bufs[n_tx_bufs].fd      = cmd.n5_gdp.state_fd;
                    tx_bufs[n_tx_bufs].offset  = cmd.n5_gdp.state_fd_off;
                    tx_bufs[n_tx_bufs].size    = cmd.n5_gdp.state_fd_sz;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                }
                if ((cmd.n5_gdp.flags & Q4_N5_GDP_F_SNAP_B0) && cmd.n5_gdp.snap_s_va) {
                    uintptr_t io0 = (uintptr_t)g_io_base;
                    uintptr_t sv  = (uintptr_t)cmd.n5_gdp.snap_s_va;
                    if (sv >= io0 && sv + 786432u <= io0 + Q4_NPU_IO_TOTAL && n_tx_bufs < 4u) {
                        tx_bufs[n_tx_bufs].fd      = g_io_fd;
                        tx_bufs[n_tx_bufs].offset  = (uint32_t)(sv - io0);
                        tx_bufs[n_tx_bufs].size    = 786432u;
                        tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                        tx_bufs[n_tx_bufs].address = 0;
                        n_tx_bufs++;
                    }
                }
                if ((cmd.n5_gdp.flags & Q4_N5_GDP_F_SNAP_B0) && cmd.n5_gdp.snap_conv_va) {
                    uintptr_t io0 = (uintptr_t)g_io_base;
                    uintptr_t cv  = (uintptr_t)cmd.n5_gdp.snap_conv_va;
                    if (cv >= io0 && cv + 202752u <= io0 + Q4_NPU_IO_TOTAL && n_tx_bufs < 4u) {
                        tx_bufs[n_tx_bufs].fd      = g_io_fd;
                        tx_bufs[n_tx_bufs].offset  = (uint32_t)(cv - io0);
                        tx_bufs[n_tx_bufs].size    = 202752u;
                        tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                        tx_bufs[n_tx_bufs].address = 0;
                        n_tx_bufs++;
                    }
                }
            }
        } else if (cmd.hdr.op == Q4_OP_Q4_GDN_STEP && g_io_base) {
            uint32_t y_bytes = 0u, rep_bytes = 0u;
            int ok = run_q4_gdn_step(&cmd.q4_gdn, &y_bytes, &rep_bytes);
            if (g_vtcm_pre_va) vtcm_preload_drain();
            resp.reserved = ok ? cmd.q4_gdn.batch : 0u;
            resp.status   = ok ? 0 : -1;
            if (ok) {
                if (y_bytes > 0u && n_tx_bufs < 4u) {
                    tx_bufs[n_tx_bufs].fd      = g_io_fd;
                    tx_bufs[n_tx_bufs].offset  = cmd.q4_gdn.y_off;
                    tx_bufs[n_tx_bufs].size    = (y_bytes + 63u) & ~63u;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                }
                if ((cmd.q4_gdn.flags & (Q4_GDN_F_FLUSH_STATE | Q4_GDN_F_SYNC_ONLY)) &&
                    cmd.q4_gdn.state_fd != 0u && cmd.q4_gdn.state_fd_sz > 0u && n_tx_bufs < 4u) {
                    tx_bufs[n_tx_bufs].fd      = cmd.q4_gdn.state_fd;
                    tx_bufs[n_tx_bufs].offset  = cmd.q4_gdn.state_fd_off;
                    tx_bufs[n_tx_bufs].size    = cmd.q4_gdn.state_fd_sz;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                }
                if (rep_bytes > 0u && cmd.q4_gdn.replay_off != 0u && n_tx_bufs < 4u) {
                    tx_bufs[n_tx_bufs].fd      = g_io_fd;
                    tx_bufs[n_tx_bufs].offset  = cmd.q4_gdn.replay_off;
                    tx_bufs[n_tx_bufs].size    = (rep_bytes + 63u) & ~63u;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                }
                if (rep_bytes > 0u && cmd.q4_gdn.snap_s_off != 0u && n_tx_bufs < 4u) {
                    tx_bufs[n_tx_bufs].fd      = g_io_fd;
                    tx_bufs[n_tx_bufs].offset  = cmd.q4_gdn.snap_s_off;
                    tx_bufs[n_tx_bufs].size    = Q4_GDN_S_BYTES;
                    tx_bufs[n_tx_bufs].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
                    tx_bufs[n_tx_bufs].address = 0;
                    n_tx_bufs++;
                }
            }
        } else if (cmd.hdr.op == Q4_OP_DMA_PROBE && g_io_base) {
            g_cur_dma_probe = cmd.dma_probe;
            dispatch_hvx(JOB_DMA_PROBE);
            uint32_t *dst_out = (uint32_t *)(g_io_base + g_cur_dma_probe.y_off);
            for (int i = 0; i < 8; i++) dst_out[i] = g_dma_probe_out[0][i];
            for (int t = 1; t < N_HVX_THREADS; t++) {
                if (g_dma_probe_out[t][2] && !dst_out[2]) dst_out[2] = g_dma_probe_out[t][2];
                dst_out[4] ^= g_dma_probe_out[t][4];
            }
            tx_bufs[0].fd      = g_io_fd;
            tx_bufs[0].offset  = g_cur_dma_probe.y_off;
            tx_bufs[0].size    = 64u;
            tx_bufs[0].flags   = Q4_DQ_BUF_FLUSH_SENDER | Q4_DQ_BUF_INVAL_RECIP;
            tx_bufs[0].address = 0;
            n_tx_bufs = 1;
        } else if (cmd.hdr.op != Q4_OP_NOP) {
            resp.status = -1;
        }

        uint64_t t1 = qurt_sysclock_get_hw_ticks ? qurt_sysclock_get_hw_ticks() : t0;
        resp.dsp_us = (uint32_t)(((t1 - t0) * 1000u) / 19200u);
        uint32_t tx_flags = Q4_DQ_PKT_MESSAGE | (n_tx_bufs ? Q4_DQ_PKT_BUFFERS : 0u);
        dspqueue_write(g_dq, tx_flags, n_tx_bufs, n_tx_bufs ? tx_bufs : 0, sizeof(resp), (const uint8_t *)&resp, Q4_DQ_TIMEOUT_NONE);

        if (post_sh_va) {
            /* Overlap shared_expert activation quant + gate/up behind CPU router & cache lookup! */
            g_cur_gemv.in_dim    = Q4_D;
            g_cur_gemv.batch     = (uint32_t)post_sh_B;
            g_quant_x_b_override = g_sc->y_sub_b[0];
            dispatch_hvx(JOB_QUANT_Q4_B);
            g_quant_x_b_override = 0;

            g_cur_moe_b.batch    = (uint32_t)post_sh_B;
            g_cur_moe_b.n_exp    = 1u;
            g_mb_exps[0].exp_va  = post_sh_va;
            g_mb_pair_base[0]    = 0u;
            g_mb_ntoks[0]        = (uint8_t)post_sh_B;
            for (int b = 0; b < post_sh_B; b++) g_mb_toks[0][b] = (uint8_t)b;
            g_mb_gu_start_exp    = 0;
            dispatch_hvx(JOB_MOE_B_GU);

            g_sh_pre_valid = 1;
            g_sh_pre_va    = post_sh_va;
            g_sh_pre_batch = post_sh_B;
        }
    }

    if (g_q0_hvx_locked && qurt_hvx_unlock) {
        qurt_hvx_unlock();
        g_q0_hvx_locked = 0;
    }
    if (qurt_thread_exit) qurt_thread_exit(0);
}

/* ---------------- Dynamic CDSP Power Modes (0=Idle, 1=Prefill Turbo+, 2..4=Decode HMX-OFF) ---------------- */
static int set_power_mode(uint32_t mode) {
    if (!HAP_power_set) return -999;

    if (mode == Q4_PWR_IDLE) {
#ifdef Q4_EXPERIMENTAL_HMX
        if (g_hmx_mode) {
            HAP_power_request_t hp = {0};
            hp.type = HAP_power_set_HMX_v2;
            hp.hmx_v2.set_clock = TRUE;
            hp.hmx_v2.min_corner = hp.hmx_v2.target_corner = hp.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_DISABLE;
            (void)HAP_power_set(&g_pwr_ctx, &hp);
            g_hmx_clk_on = 0;
        }
#endif
        /* Release MIPS/BW floor first, then re-enable DCVS power-saver and CDSP APCR/LPM sleep */
        HAP_power_request_t mb = {0};
        mb.type = HAP_power_set_mips_bw;
        mb.mips_bw.set_mips   = TRUE;
        mb.mips_bw.set_bus_bw = TRUE;
        int rc2 = HAP_power_set(&g_pwr_ctx, &mb);

        HAP_power_request_t dcvs = {0};
        dcvs.type = HAP_power_set_DCVS_v3;
        dcvs.dcvs_v3.set_dcvs_enable = TRUE;
        dcvs.dcvs_v3.dcvs_enable     = TRUE;
        dcvs.dcvs_v3.dcvs_option     = HAP_DCVS_V2_POWER_SAVER_AGGRESSIVE_MODE;
        dcvs.dcvs_v3.set_latency     = TRUE;
        dcvs.dcvs_v3.latency         = 65535u;
        dcvs.dcvs_v3.set_core_params = TRUE;
        dcvs.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_DISABLE;
        dcvs.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_DISABLE;
        dcvs.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_DISABLE;
        dcvs.dcvs_v3.set_bus_params  = TRUE;
        dcvs.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_DISABLE;
        dcvs.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_DISABLE;
        dcvs.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_DISABLE;
        dcvs.dcvs_v3.set_sleep_disable = TRUE;
        dcvs.dcvs_v3.sleep_disable     = HAP_DCVS_LPM_ENABLE_ALL;
        int rc1 = HAP_power_set(&g_pwr_ctx, &dcvs);
        g_cur_pwr_mode = Q4_PWR_IDLE;
        return (rc1 == 0) ? rc2 : rc1;
    }

    HAP_power_request_t dcvs = {0};
    dcvs.type = HAP_power_set_DCVS_v3;
    dcvs.dcvs_v3.set_dcvs_enable   = TRUE;
    dcvs.dcvs_v3.set_latency       = TRUE;
    dcvs.dcvs_v3.latency           = 100u;
    dcvs.dcvs_v3.set_core_params   = TRUE;
    dcvs.dcvs_v3.set_bus_params    = TRUE;
    dcvs.dcvs_v3.set_sleep_disable = TRUE;

    HAP_power_request_t mb = {0};
    mb.type = HAP_power_set_mips_bw;
    mb.mips_bw.set_mips             = TRUE;
    mb.mips_bw.set_bus_bw           = TRUE;
    mb.mips_bw.busbwUsagePercentage = 100u;

    int want_hmx = 0;
    (void)want_hmx;
    if (mode == Q4_PWR_DECODE_BALANCED) {
        dcvs.dcvs_v3.dcvs_enable              = TRUE;
        dcvs.dcvs_v3.dcvs_option              = HAP_DCVS_V2_PERFORMANCE_MODE;
        dcvs.dcvs_v3.core_params.min_corner   = HAP_DCVS_VCORNER_NOM_PLUS;
        dcvs.dcvs_v3.core_params.target_corner= HAP_DCVS_VCORNER_TURBO;
        dcvs.dcvs_v3.core_params.max_corner   = HAP_DCVS_VCORNER_TURBO;
        dcvs.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_NOM_PLUS;
        dcvs.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO;
        dcvs.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_TURBO;
        dcvs.dcvs_v3.sleep_disable            = HAP_DCVS_LPM_LEVEL2;
        mb.mips_bw.mipsPerThread              = 1600u;
        mb.mips_bw.mipsTotal                  = 1600u;
        mb.mips_bw.bwBytePerSec               = 40000000000ULL;
    } else if (mode == Q4_PWR_DECODE_COOL) {
        dcvs.dcvs_v3.dcvs_enable              = TRUE;
        dcvs.dcvs_v3.dcvs_option              = HAP_DCVS_V2_ADJUST_UP_DOWN;
        dcvs.dcvs_v3.core_params.min_corner   = HAP_DCVS_VCORNER_NOM;
        dcvs.dcvs_v3.core_params.target_corner= HAP_DCVS_VCORNER_NOM_PLUS;
        dcvs.dcvs_v3.core_params.max_corner   = HAP_DCVS_VCORNER_NOM_PLUS;
        dcvs.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_NOM;
        dcvs.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_NOM_PLUS;
        dcvs.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_NOM_PLUS;
        dcvs.dcvs_v3.sleep_disable            = HAP_DCVS_LPM_LEVEL2;
        mb.mips_bw.mipsPerThread              = 1200u;
        mb.mips_bw.mipsTotal                  = 1200u;
        mb.mips_bw.bwBytePerSec               = 28000000000ULL;
    } else if (mode == Q4_PWR_DECODE_ECO) {
        dcvs.dcvs_v3.dcvs_enable              = TRUE;
        dcvs.dcvs_v3.dcvs_option              = HAP_DCVS_V2_POWER_SAVER_MODE;
        dcvs.dcvs_v3.core_params.min_corner   = HAP_DCVS_VCORNER_SVS_PLUS;
        dcvs.dcvs_v3.core_params.target_corner= HAP_DCVS_VCORNER_NOM;
        dcvs.dcvs_v3.core_params.max_corner   = HAP_DCVS_VCORNER_NOM;
        dcvs.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_SVS_PLUS;
        dcvs.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_NOM;
        dcvs.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_NOM;
        dcvs.dcvs_v3.sleep_disable            = HAP_DCVS_LPM_LEVEL2;
        mb.mips_bw.mipsPerThread              = 900u;
        mb.mips_bw.mipsTotal                  = 900u;
        mb.mips_bw.bwBytePerSec               = 20000000000ULL;
    } else {
        /* Q4_PWR_PREFILL_TURBO (1) or default: full Turbo+ + HMX TURBO */
        mode = Q4_PWR_PREFILL_TURBO;
        want_hmx = 1;
        dcvs.dcvs_v3.dcvs_enable              = FALSE;
        dcvs.dcvs_v3.core_params.min_corner   = HAP_DCVS_VCORNER_TURBO_PLUS;
        dcvs.dcvs_v3.core_params.target_corner= HAP_DCVS_VCORNER_TURBO_PLUS;
        dcvs.dcvs_v3.core_params.max_corner   = HAP_DCVS_VCORNER_TURBO_PLUS;
        dcvs.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_TURBO_PLUS;
        dcvs.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
        dcvs.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_TURBO_PLUS;
        dcvs.dcvs_v3.sleep_disable            = HAP_DCVS_LPM_LEVEL1;
        mb.mips_bw.mipsPerThread              = 2000u;
        mb.mips_bw.mipsTotal                  = 2000u;
        mb.mips_bw.bwBytePerSec               = 60000000000ULL;
    }

#ifdef Q4_EXPERIMENTAL_HMX
    if (g_hmx_mode && !want_hmx) {
        HAP_power_request_t hp = {0};
        hp.type = HAP_power_set_HMX_v2;
        hp.hmx_v2.set_clock = TRUE;
        hp.hmx_v2.min_corner = hp.hmx_v2.target_corner = hp.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_DISABLE;
        (void)HAP_power_set(&g_pwr_ctx, &hp);
        g_hmx_clk_on = 0;
    }
#endif

    int rc1 = HAP_power_set(&g_pwr_ctx, &dcvs);
    int rc2 = HAP_power_set(&g_pwr_ctx, &mb);

#ifdef Q4_EXPERIMENTAL_HMX
    if (g_hmx_mode && want_hmx) {
        HAP_power_request_t hp = {0};
        hp.type = HAP_power_set_HMX_v2;
        hp.hmx_v2.set_clock = TRUE;
        hp.hmx_v2.min_corner = hp.hmx_v2.target_corner = hp.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_TUR;
        hp.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
        (void)HAP_power_set(&g_pwr_ctx, &hp);
        g_hmx_clk_on = 1;
    }
#endif
    g_cur_pwr_mode = mode;
    return (rc2 == 0) ? rc1 : rc2;
}

static int set_turbo_power(void) {
    return set_power_mode(Q4_PWR_PREFILL_TURBO);
}

static int do_init(uint32_t sc, remote_arg *pra) {
    (void)sc;
    const uint32_t *in = (const uint32_t *)pra[0].buf.pv;
    uint32_t *out = (uint32_t *)pra[1].buf.pv;
    uint64_t qid = (uint64_t)in[0] | ((uint64_t)in[1] << 32);
    uint32_t io_fd = in[2];
    uint32_t io_sz = in[3];

    int pwr_rc = set_turbo_power();

    uint32_t req_hmx = (pra[0].buf.nLen >= 20) ? in[4] : 0u;
    uint32_t acq_us  = 500000u;
#ifdef Q4_EXPERIMENTAL_HMX
    if (req_hmx == Q4_HMX_FP16_LITE) {
        req_hmx = Q4_HMX_FP16; /* Preserve exact proven 8 MiB VTCM 4 MiB-page TLB layout! */
        acq_us  = 8000u;       /* Fast 8 ms non-stalling acquire for standalone Whisper IME */
    }
#endif

    if (!g_vtcm_rctx && compute_resource_attr_init && compute_resource_attr_set_vtcm_param_v2 &&
        compute_resource_acquire && compute_resource_attr_get_vtcm_ptr_v2) {
        uint8_t attr[128] __attribute__((aligned(8)));
        for (int i = 0; i < 128; i++) attr[i] = 0;
        compute_resource_attr_init(attr);
        compute_resource_attr_set_vtcm_param_v2(attr, 8u * 1024u * 1024u, 256u * 1024u, 0);
#ifdef Q4_EXPERIMENTAL_HMX
        hmx_request(attr, req_hmx);
#endif
        uint32_t rctx = compute_resource_acquire(attr, acq_us);
        if (rctx) {
            void *vp = 0; uint32_t vs = 0;
            if (compute_resource_attr_get_vtcm_ptr_v2(attr, &vp, &vs) == 0 && vp && vs >= sizeof(vtcm_scratch_t)) {
                g_vtcm_rctx = rctx; g_vtcm_sz = vs;
                g_sc = (vtcm_scratch_t *)vp;
            } else if (compute_resource_release) {
                compute_resource_release(rctx);
            }
        }
    }

#ifdef Q4_EXPERIMENTAL_HMX
    hmx_init(io_sz);
    g_hmx_clk_on = (g_hmx_mode != 0u) ? 1 : 0;
#endif
    if (io_sz > 0 && HAP_mmap2 && !g_io_base) {
        void *va = HAP_mmap2(0, (size_t)io_sz, 3, 0, (int)io_fd, 0);
        if (va != (void *)-1 && va != 0) {
            g_io_base = (uint8_t *)va;
            g_io_fd   = io_fd;
            if (g_nmaps < MAX_MAPS) { g_maps[g_nmaps] = va; g_map_szs[g_nmaps] = (size_t)io_sz; g_nmaps++; }
        }
    }

    int base_prio = (qurt_thread_get_id && qurt_thread_get_priority) ? qurt_thread_get_priority(qurt_thread_get_id()) : 100;
    int work_prio = (base_prio > 10) ? (base_prio - 10) : base_prio;
    ensure_hvx_pool(work_prio);

    int dq_rc = -1;
    atomic_init(&g_q_stop, 0);
    if (qid != 0 && dspqueue_import && !g_dq) {
        dq_rc = dspqueue_import(qid, 0, 0, 0, &g_dq);
        if (dq_rc == 0) {
            qurt_thread_attr_t attr; my_attr_init(&attr);
            attr.name[0]='q'; attr.name[1]='4'; attr.name[2]='q'; attr.name[3]=0;
            attr.stack_addr = g_qstack; attr.stack_size = sizeof(g_qstack); attr.priority = (uint16_t)work_prio;
            qurt_thread_create(&g_qtid, &attr, dsp_queue_loop, 0);
        }
    }

    out[0] = N_HVX_THREADS;
    out[1] = g_vtcm_sz;
    out[2] = (uint32_t)pwr_rc;
    out[3] = (uint32_t)dq_rc;
    out[4] = (uint32_t)(uintptr_t)g_io_base;
#ifdef Q4_EXPERIMENTAL_HMX
    out[5] = g_hmx_mode;
    if (pra[1].buf.nLen >= 28) out[6] = Q4_HMX_QSA_MASK_CAP;
#else
    out[5] = 0;
#endif
    return 0;
}

static int do_map_chunk(uint32_t sc, remote_arg *pra) {
    (void)sc;
    const uint32_t *in = (const uint32_t *)pra[0].buf.pv;
    uint32_t *out = (uint32_t *)pra[1].buf.pv;
    if (g_nmaps >= MAX_MAPS) { out[0] = 0xffffffffu; out[1] = 0; return 0; }
    void *va = HAP_mmap2 ? HAP_mmap2(0, (size_t)in[1], 3, 0, (int)in[0], 0) : (void *)-1;
    if (va != (void *)-1 && va != 0) {
        g_maps[g_nmaps] = va; g_map_szs[g_nmaps] = (size_t)in[1]; g_nmaps++;
        out[0] = 0; out[1] = (uint32_t)(uintptr_t)va;
    } else {
        out[0] = 0xffffffffu; out[1] = 0;
    }
    return 0;
}

static int do_unmap_chunk(uint32_t sc, remote_arg *pra) {
    if (((sc >> 16) & 0xffu) < 1u || ((sc >> 8) & 0xffu) < 1u ||
        !pra[0].buf.pv || !pra[1].buf.pv || pra[0].buf.nLen < 4u || pra[1].buf.nLen < 4u)
        return -1;
    const uint32_t *in = (const uint32_t *)pra[0].buf.pv;
    uint32_t *out = (uint32_t *)pra[1].buf.pv;
    uint32_t target_va = in[0];
    if (!target_va || target_va == (uint32_t)(uintptr_t)g_io_base) { out[0] = 0xffffffffu; return 0; }
    for (int i = 0; i < g_nmaps; i++) {
        if ((uint32_t)(uintptr_t)g_maps[i] == target_va) {
            uint32_t end_va = target_va + (uint32_t)g_map_szs[i];
            if (g_vtcm_pre_va >= target_va && g_vtcm_pre_va < end_va) vtcm_preload_drain();
            if (g_sh_pre_va >= target_va && g_sh_pre_va < end_va) { g_sh_pre_valid = 0; g_sh_pre_va = 0u; }
            if (HAP_munmap2) HAP_munmap2(g_maps[i], g_map_szs[i]);
            for (int j = i + 1; j < g_nmaps; j++) {
                g_maps[j - 1] = g_maps[j];
                g_map_szs[j - 1] = g_map_szs[j];
            }
            g_nmaps--;
            g_maps[g_nmaps] = 0;
            g_map_szs[g_nmaps] = 0;
            out[0] = 0u;
            return 0;
        }
    }
    out[0] = 0xffffffffu;
    return 0;
}

static void shutdown_all(void) {
    /* Signal stop FIRST; dsp_queue_loop wakes within <=50 ms (AEE_EEXPIRED) without calling dspqueue_close
     * concurrently against an active blocking reader (prevents host SIGKILL teardown deadlock!). */
    atomic_store_explicit(&g_q_stop, 1, memory_order_seq_cst);
    if (g_qtid && qurt_thread_join) { int st = 0; qurt_thread_join(g_qtid, &st); g_qtid = 0; }
    if (g_dq && dspqueue_close) { dspqueue_close(g_dq); g_dq = 0; }
    if (g_pool_up) {
        atomic_store_explicit(&g_job_stop, 1, memory_order_seq_cst);
        atomic_store_explicit(&g_futex_park, 0, memory_order_seq_cst);
        if (qurt_futex_wake) qurt_futex_wake((void *)&g_futex_park, N_HVX_THREADS);
        atomic_fetch_add_explicit(&g_job_seq, 1, memory_order_seq_cst);
        for (int t = 1; t < N_HVX_THREADS; t++) { int st = 0; qurt_thread_join(g_hvx_tids[t], &st); }
        g_pool_up = 0;
        g_pool_parked = 0;
    }
    for (int i = 0; i < g_nmaps; i++) {
        if (g_maps[i] && HAP_munmap2) HAP_munmap2(g_maps[i], g_map_szs[i]);
        g_maps[i] = 0;
    }
    g_nmaps = 0; g_io_base = 0;
#ifdef Q4_EXPERIMENTAL_HMX
    hmx_shutdown();
#endif
    if (g_vtcm_rctx && compute_resource_release) {
        compute_resource_release(g_vtcm_rctx);
        g_vtcm_rctx = 0; g_vtcm_sz = 0; g_sc = &g_fallback_scratch;
    }
}

__attribute__((visibility("default")))
int qwen4_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {
    (void)_h;
    switch (REMOTE_SCALARS_METHOD(_sc)) {
        case 0: {
            uint32_t idx = REMOTE_SCALARS_INBUFS(_sc) + REMOTE_SCALARS_OUTBUFS(_sc) + REMOTE_SCALARS_INHANDLES(_sc);
            if (REMOTE_SCALARS_OUTHANDLES(_sc) >= 1) _pra[idx].h64 = 0xCAFE7904ULL;
            return 0;
        }
        case 1: shutdown_all(); return 0;
        case 2: return do_init(_sc, _pra);
        case 3: return do_map_chunk(_sc, _pra);
        case 4: shutdown_all(); return 0;
        case 5: return do_unmap_chunk(_sc, _pra);
        default: return -1;
    }
}
