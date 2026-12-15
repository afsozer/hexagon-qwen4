#ifndef Q4_NPU_CMD_H
#define Q4_NPU_CMD_H

#include <stdint.h>

/* Shared command protocol between qwen4_engine.c (ARM64) and qwen4_skel.c (Hexagon v79)
 * Dispatched via dspqueue (message <= 128 bytes, zero weight copies via HAP_mmap2 32-bit DSP VAs).
 */

#define Q4_NPU_IO_X_OFF   0u               /* up to 256 KB (8 x 8192 floats) */
#define Q4_NPU_IO_Y_OFF   262144u          /* up to 4.25 MB (4 x 248320 floats for batched lm_head) */
#define Q4_NPU_IO_TOTAL   (4608u * 1024u)  /* 4.5 MB shared I/O scratch buffer */

enum q4_npu_op {
    Q4_OP_NOP         = 0,
    Q4_OP_Q8_GEMV     = 1, /* 1..4 batched 8-bit affine matrices sharing same input x */
    Q4_OP_Q6_GEMV     = 2, /* Planar 6-bit g64 affine GEMV (lm_head: 248320 x 2048) */
    Q4_OP_MOE_Q4      = 3, /* 1..8 routed 4-bit g64 experts (fused SwiGLU + weighted sum) */
    Q4_OP_Q4_GEMV     = 4, /* 1..4 batched 4-bit g64 dense matrices sharing same input x */
    Q4_OP_HC_COLLAPSE = 5, /* Fused mHC: down(256x8192)+inject(4x8192)+silu+up(8192x256)+sigmoid collapse */
    Q4_OP_Q4_GEMM     = 6, /* 1..2 4-bit g64 dense matrices x B tokens (B=2..4), 1x DDR weight read */
    Q4_OP_Q6_GEMM        = 7, /* Planar 6-bit g64 lm_head x B tokens (B=2..4), 1x DDR weight read */
    Q4_OP_Q6_GEMV_ARGMAX    = 8,  /* Planar 6-bit g64 GEMV + DSP-side top-2 argmax (writes 16B: id1,id2,v1,v2) */
    Q4_OP_HC_COLLAPSE_BATCH = 9,  /* Batched Fused mHC (B=2..4), 1x DDR read for hc_down/up/inject */
    Q4_OP_MOE_Q4_BATCH      = 10, /* Batched deduplicated Tier-1 HIT MoE (up to 32 unique experts x B=2..4) */
    Q4_OP_Q6_TOP48          = 11, /* Planar 6-bit g64 GEMV/GEMM (1..2 mats x B=1..4) + DSP-side Top-48 merge */
    Q4_OP_OUT_RES_HC_BATCH  = 12, /* F2a-5: Fused VTCM out_proj(4096->2048) + res + rmsnorm + mlp_hc (B=2..4) */
    Q4_OP_Q4_GEMM_LARGE     = 13, /* F2b-1: Large-batch VTCM Q4 g64 GEMM (B=1..64, K=256/512/2048+, 1x DDR weight read!) */
    Q4_OP_MOE_Q4_MACRO      = 14, /* F3-2/F4-1: Large-batch VTCM Fused Single-Expert MoE (B=1..64, Gate+Up+SwiGLU+Down!) */
    Q4_OP_HC_COLLAPSE_LARGE = 15, /* F4-2: Large-batch VTCM Fused mHC (B=1..64, down+silu+up+collapse, 0 mv_all DMA!) */
    Q4_OP_STOP              = 99
};

#define Q4_GEMM_L_MAX_B 64

#define Q4_LM_TOPK 48

typedef struct {
    int32_t id;
    float   val;
} q4_top_ent_t;

typedef struct {
    uint32_t w_va;
    uint32_t s_va;
    uint32_t b_va;
    uint32_t out_dim;
    uint32_t y_off;    /* byte offset into g_io_va for this matrix's float output */
} q4_mat_desc_t;

typedef struct {
    uint32_t op;
    uint32_t seq;
    uint32_t in_dim;
    uint32_t group_size; /* 64 or 128 */
    uint32_t n_mats;     /* 1..4 for GEMV, 1..2 for GEMM */
    uint32_t x_off;      /* byte offset into g_io_va for input float[batch][in_dim] */
    uint32_t batch;      /* 1 for GEMV, 2..4 for Q4_GEMM / Q6_GEMM */
    q4_mat_desc_t mats[4];
} q4_cmd_gemv_t;

#define Q4_MOE_MAX_EXP         9
#define Q4_MOE_BATCH_MAX_EXP   32
#define Q4_MOE_BATCH_MAX_PAIRS 36

typedef struct {
    uint32_t op;         /* Q4_OP_MOE_Q4 */
    uint32_t seq;
    uint32_t n_exp;      /* 1..9 (up to 8 routed + 1 shared_expert) */
    uint32_t accumulate; /* 0 = overwrite y, 1 = add to existing y */
    uint32_t x_off;      /* byte offset in g_io_va for x[2048] */
    uint32_t y_off;      /* byte offset in g_io_va for y[2048] */
    uint32_t exp_va[Q4_MOE_MAX_EXP];  /* 32-bit DSP VA of each expert (1,769,472 bytes each) */
    float    weights[Q4_MOE_MAX_EXP]; /* routing weights */
} q4_cmd_moe_t;

typedef struct {
    uint32_t op;         /* Q4_OP_HC_COLLAPSE or Q4_OP_HC_COLLAPSE_BATCH */
    uint32_t seq;
    uint32_t down_w_va, down_s_va, down_b_va; /* 256 x 8192 (4-bit g64) */
    uint32_t up_w_va,   up_s_va,   up_b_va;   /* 8192 x 256 (4-bit g64) */
    uint32_t inj_w_va,  inj_s_va,  inj_b_va;  /* optional 4 x 8192 (8-bit g64), 0 if final_hc */
    uint32_t x_off;      /* input Hn[B][8192] in g_io_base */
    uint32_t y_off;      /* output x_in[B][2048] + inj[B][4] at y_off + B*8192 in g_io_base */
    uint32_t batch;      /* 1 for Q4_OP_HC_COLLAPSE, 2..4 for Q4_OP_HC_COLLAPSE_BATCH */
    uint32_t sh_exp_va;  /* optional: if !=0 on HC_COLLAPSE_BATCH, overlap sh_gate+sh_up after reply */
} q4_cmd_hc_t;

typedef struct {
    uint32_t exp_va;     /* 32-bit DSP VA of unique Tier-1 expert (1,769,472 bytes) */
    uint32_t tok_mask;   /* bitmask of tokens b in 0..B-1 routing to this expert */
    float    w[4];       /* routing weights per token b */
} q4_moe_batch_exp_t;

typedef struct {
    uint32_t op;         /* Q4_OP_MOE_Q4_BATCH */
    uint32_t seq;
    uint32_t batch;      /* B = 2..4 */
    uint32_t n_exp;      /* 1..32 unique Tier-1 HIT experts (+ shared_expert) */
    uint32_t x_off;      /* g_io_base offset for x_all[B][2048] */
    uint32_t desc_off;   /* g_io_base offset for q4_moe_batch_exp_t[n_exp] */
    uint32_t y_off;      /* g_io_base offset for y_all[B][2048] */
} q4_cmd_moe_batch_t;

typedef struct {
    uint32_t op;         /* Q4_OP_OUT_RES_HC_BATCH */
    uint32_t seq;
    uint32_t batch;      /* B = 2..4 */
    uint32_t in_dim;     /* 4096 (la_out / fa_o input dim) */
    uint32_t out_w_va, out_s_va, out_b_va;    /* 2048 x 4096 (4-bit g64) */
    uint32_t hc_norm_va;                      /* mlp_hc.hc_norm (8192 BF16) */
    uint32_t down_w_va, down_s_va, down_b_va; /* 256 x 8192 (4-bit g64) */
    uint32_t up_w_va,   up_s_va,   up_b_va;   /* 8192 x 256 (4-bit g64) */
    uint32_t inj_w_va,  inj_s_va,  inj_b_va;  /* 4 x 8192 (8-bit g64) */
    uint32_t x_off;      /* input y_norm/o_in[B][4096] in g_io_base */
    uint32_t h_off;      /* input H_all[B][8192] in g_io_base */
    uint32_t inj_in_off; /* input inj_attn[B][4] in g_io_base */
    uint32_t y_off;      /* output x_in[B][2048] + inj_mlp[B][4] + pad + H_out[B][8192] in g_io_base */
} q4_cmd_out_hc_t;

/* F4-1: Pre-quantized deinterleaved token activation (K=2048, 32 groups of 64) = 2304 B (18 x 128B HVX vecs) */
typedef struct {
    int8_t xev[1024]; /* 8 x 128B HVX vectors */
    int8_t xod[1024]; /* 8 x 128B HVX vectors */
    float  xsc[32];   /* 1 x 128B HVX vector  */
    float  xsx[32];   /* 1 x 128B HVX vector  */
} q4_moe_qx_t;
_Static_assert(sizeof(q4_moe_qx_t) == 2304, "q4_moe_qx_t must be 2304 bytes (18x128B)");

typedef struct {
    uint32_t op;         /* Q4_OP_MOE_Q4_MACRO */
    uint32_t seq;
    uint32_t exp_va;     /* 32-bit DSP VA of Tier-1 / miss_buf expert (1,769,472 bytes: gate + up + down) */
    uint32_t batch;      /* B = 1..64 */
    uint32_t x_off;      /* byte offset in g_io_base: FP32 x[B][2048] (if qx_va==0) OR uint16_t idx[B] (if qx_va!=0) */
    uint32_t y_off;      /* byte offset in g_io_base for y[B][2048] */
    uint32_t qx_va;      /* F4-1: 32-bit DSP VA of pre-quantized q4_moe_qx_t[M] table (0 = legacy FP32 x_off) */
} q4_cmd_moe_macro_t;

typedef union {
    struct { uint32_t op; uint32_t seq; } hdr;
    q4_cmd_gemv_t      gemv;
    q4_cmd_moe_t       moe;
    q4_cmd_hc_t        hc;
    q4_cmd_moe_batch_t moe_b;
    q4_cmd_out_hc_t    out_hc;
    q4_cmd_moe_macro_t moe_macro;
    uint8_t            raw[128];
} q4_npu_cmd_t;

typedef struct {
    uint32_t seq;
    int32_t  status;
    uint32_t dsp_us;
    uint32_t reserved;
} q4_npu_resp_t;

/* dspqueue constants (from qualcomm/fastrpc inc/dspqueue.h) */
#define Q4_DQ_TIMEOUT_NONE       0xffffffffu
#define Q4_DQ_PKT_MESSAGE        0x0001u
#define Q4_DQ_PKT_BUFFERS        0x0002u
#define Q4_DQ_BUF_FLUSH_SENDER   0x00000010u
#define Q4_DQ_BUF_INVAL_SENDER   0x00000020u
#define Q4_DQ_BUF_FLUSH_RECIP    0x00000040u
#define Q4_DQ_BUF_INVAL_RECIP    0x00000080u

struct q4_dq_buffer {
    uint32_t fd;
    uint32_t size;
    uint32_t offset;
    uint32_t flags;
    union {
        void *ptr;
        uint64_t address;
    };
};

#endif /* Q4_NPU_CMD_H */
