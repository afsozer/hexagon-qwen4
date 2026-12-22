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
    Q4_OP_Q8_GEMM_LARGE     = 16, /* Large-batch VTCM Q8 g64 GEMM (B=1..64, K%128==0, K<=8192, e.g. Qwen4-VL ViT) */
    Q4_OP_DMA_PROBE         = 17, /* Hexagon v75 User DMA correctness & bandwidth probe (DDR -> VTCM) */
    Q4_OP_HMX_FP16_GEMM     = 18, /* Direct FP16 HMX GEMM (B=1..128, Q4 g64 / Q8 g64|128 / BF16, 1..4 mats) */
    Q4_OP_HMX_FP16_HC       = 19, /* Direct FP16 HMX Fused mHC (B=1..128, down+inj+silu+up+collapse!) */
    Q4_OP_HMX_FP16_MOE      = 20, /* Direct FP16 HMX Fused Macro-MoE (B=1..128, gate+up+silu+down, indirect FP16 X!) */
    Q4_OP_HMX_DELTANET      = 21, /* Direct FP16 HMX Chunked WY Gated DeltaNet (B=1..128, C=64, 32 heads) */
    Q4_OP_HMX_FA            = 22, /* Direct FP16 HMX Causal FlashAttention (B=1..128, HQ=16, HKV=2, HD=256) */
    Q4_OP_MOE_MACRO_LIST    = 23, /* Up to four indexed Direct FP16 macro-MoE slices */
    Q4_OP_Q4_GEMV_DMA      = 24, /* Single-column Q4 g64 projection with double-buffered VTCM weights */
    Q4_OP_Q4_TILE32_DMA    = 25, /* 32-row lane-parallel Q4 g64 GEMV/GEMM (B=1..8+) with double-buffered VTCM DMA */
    Q4_OP_HC_TILE32_DMA    = 26, /* Fused mHC (B=1..4) using 32-row lane-parallel VTCM DMA down/up + inject + collapse */
    Q4_OP_PRELOAD_VTCM     = 27, /* Async non-blocking DMA preload of a contiguous tile32 matrix into VTCM scratch */
    Q4_OP_Q6_TILE32_DMA    = 28, /* Exact 6-bit g64 32-row lane-parallel VTCM DMA + Top-K (lm_head & 65K shortlist) */
    Q4_OP_PWR_VOTE         = 29, /* Dynamic CDSP DCVS/MIPS/BW power vote (mode: 0=idle/sleep, 1=Turbo+) */
    Q4_OP_N5_Q233_EXPERT   = 30, /* Native Hexagon v79 HVX + W1-only User DMA Q2.33_5L MoE (B=1..16, n_exp=1..10) */
    Q4_OP_N5_GDP_BLOCK     = 31, /* Fused CDSP Nemo5 GDP Block: qkvg(Tile32)->Conv1D+WY(FP32 S)+RMSNorm->wo(Tile32) */
    Q4_OP_Q4_GDN_STEP      = 32, /* Fused CDSP Qwen4 DeltaNet Decode (B=1..4): qkv+z->Conv1D+DeltaNet(FP16 S)+RMSNorm*sig(z)->la_out */
    Q4_OP_STOP             = 99
};

#define Q4_GEMM_L_MAX_B    64
#define Q4_HMX_FP16_MAX_B  128

/* Flags packed into q4_cmd_gemv_t.group_size for Q4_OP_HMX_FP16_GEMM:
 *   bits[7:0]   = group_size (64 or 128, 0 for BF16)
 *   bits[15:8]  = weight bits (4=Q4, 8=Q8, 16=BF16; 0 defaults to 4)
 *   bits[23:16] = flags (Q4_HMX_F_*) */
#define Q4_HMX_F_X_FP16     0x01u
#define Q4_HMX_F_Y_FP16     0x02u
#define Q4_HMX_F_USE_DMA    0x04u
#define Q4_HMX_F_NO_Y_FLUSH   0x08u
#define Q4_HMX_F_Y_TILE_MAJOR 0x10u
#define Q4_DN_F_Y_FP16        0x01u  /* write y_norm as __fp16[B][4096] instead of float */
#define Q4_DN_F_EXPORT_S      0x02u  /* copy updated S_out[32][128][128] FP16 to g_io_base + s_out_io_off & flush */
#define Q4_DN_F_NO_Y_FLUSH    0x04u  /* keep y_norm on DSP (for back-to-back la_out) without flushing back to CPU */
#define Q4_DN_F_DSP_CONV      0x08u  /* run conv1d+SiLU+L2norm+head-major pack on DSP from io_buf qkv_f16 & z_f16 */
#define Q4_DN_F_CONV_TILE_MAJ 0x10u  /* qkv_f16 & z_f16 are tile-major [ntiles][B][32] FP16 in L2-hot g_io_base */
#define Q4_FA_F_O_FP16     0x01u  /* write gated O as __fp16[B][4096] instead of float */
#define Q4_FA_F_NO_O_FLUSH 0x02u  /* keep gated O on DSP (for back-to-back fa_o) without flushing back to CPU */
#define Q4_FA_F_QSA_MASK   0x04u  /* one 16-bit mask per 64-key tile and query */
#define Q4_FA_QSA_GROUP    4u
#define Q4_FA_QSA_MAX_KV   4096u
#define Q4_HMX_GS_PACK(gs, bits, flags) \
    (((uint32_t)(gs) & 0xffu) | (((uint32_t)(bits) & 0xffu) << 8) | (((uint32_t)(flags) & 0xffu) << 16))

#ifdef Q4_EXPERIMENTAL_HMX
/* ctrl_in[4] and ctrl_out[5]. The queue packet layout is unchanged. */
#define Q4_HMX_RUN   0x484d5801u
#define Q4_HMX_CHECK 0x484d5802u
#define Q4_HMX_FP16  0x484d5803u
/* ctrl_out[6] advertises support for Q4_FA_F_QSA_MASK. */
#define Q4_HMX_QSA_MASK_CAP 0x51534131u
/* v75 uses 32 columns per HMX tile. With pure-HVX balanced-base-7 X-packing,
 * 1-tile HMX (B=20..32) and 2-tile HMX (B=33..64) both beat HVX across Q4 g64 shapes. */
static inline int q4_hmx_batch(uint32_t b) {
    return b >= 20u && b <= Q4_GEMM_L_MAX_B;
}
static inline int q4_hmx_shape(uint32_t in_dim, uint32_t out_dim) {
    return in_dim >= 256u && in_dim <= 4608u && (in_dim & 255u) == 0u &&
           out_dim >= 32u && (out_dim & 15u) == 0u;
}
#endif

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
#define Q4_MOE_BATCH_MAX_PAIRS 40

typedef struct {
    uint32_t op;         /* Q4_OP_MOE_Q4 */
    uint32_t seq;
    uint32_t n_exp;      /* 1..9 (up to 8 routed + 1 shared_expert) */
    uint32_t accumulate; /* 0 = overwrite y, 1 = add to existing y */
    uint32_t x_off;      /* byte offset in g_io_va for x[2048] */
    uint32_t y_off;      /* byte offset in g_io_va for y[2048] */
    uint32_t exp_va[Q4_MOE_MAX_EXP];  /* 32-bit DSP VA of each expert (1,769,472 bytes each) */
    float    weights[Q4_MOE_MAX_EXP]; /* routing weights */
    uint32_t dirty_mask; /* bits 0..8: host wrote exp_va[e] -> DSP invalidates CDSP L2 */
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
    uint32_t batch;      /* B = 1..4 */
    uint32_t n_exp;      /* 1..32 unique Tier-1 / miss_buf experts (+ shared_expert) */
    uint32_t x_off;      /* g_io_base offset for x_all[B][2048] */
    uint32_t desc_off;   /* g_io_base offset for q4_moe_batch_exp_t[n_exp] */
    uint32_t y_off;      /* g_io_base offset for y_all[B][2048] */
    uint32_t dirty_mask; /* bits 0..31: host wrote exps[e].exp_va -> DSP invalidates CDSP L2 */
    uint32_t accumulate; /* 0 = overwrite y_all, 1 = accumulate onto existing y_all */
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
    uint32_t flags;      /* Q4_HMX_F_USE_DMA for Direct FP16 */
} q4_cmd_moe_macro_t;

#define Q4_MOE_LIST_MAX 4u
#define Q4_MOE_LIST_MAX_TOKENS (2u * Q4_HMX_FP16_MAX_B)
#define Q4_MOE_LIST_INDEX_STRIDE (Q4_HMX_FP16_MAX_B * sizeof(uint16_t))

typedef struct {
    uint32_t op;        /* Q4_OP_MOE_MACRO_LIST */
    uint32_t seq;
    uint32_t qx_va;     /* DSP VA of FP16 activations [qx_rows][2048] */
    uint32_t qx_rows;
    uint32_t x_off;     /* one padded token index array per item */
    uint32_t y_off;     /* contiguous FP32 output rows in list order */
    uint32_t count;
    uint32_t flags;      /* Q4_HMX_F_USE_DMA */
    struct {
        uint32_t exp_va;
        uint32_t batch;
    } items[Q4_MOE_LIST_MAX];
} q4_cmd_moe_list_t;

typedef struct {
    uint32_t op;       /* Q4_OP_DMA_PROBE */
    uint32_t seq;
    uint32_t src_va;   /* 32-bit DSP VA of rpcmem DDR buffer */
    uint32_t total_sz; /* bytes in src_va */
    uint32_t tile_sz;  /* transfer size per descriptor */
    uint32_t mode;     /* 0..8 probe mode */
    uint32_t iters;    /* number of passes */
    uint32_t y_off;    /* output offset in g_io_base for uint32_t results[8] */
} q4_cmd_dma_probe_t;

typedef struct {
    uint32_t op;           /* Q4_OP_HMX_DELTANET */
    uint32_t seq;
    uint32_t batch;        /* B = 1..128 (1 or 2 WY chunks of C=64) */
    uint32_t base_va;      /* DSP VA of staging buffer (e.g. ec->miss_va) */
    uint32_t q_off;        /* offset in base_va: __fp16 Q[B][16][128] */
    uint32_t k_off;        /* offset in base_va: __fp16 K[B][16][128] */
    uint32_t v_off;        /* offset in base_va: __fp16 V[B][32][128] */
    uint32_t z_off;        /* offset in base_va: __fp16 Z[B][32][128] */
    uint32_t s_off;        /* offset in base_va: __fp16 S[32][128][128] (updated in-place!) */
    uint32_t meta_off;     /* offset in base_va: a[128][32], b[128][32], A_exp[32], dt_bias[32], la_norm[128] */
    uint32_t y_off;        /* offset in g_io_base: y_norm[B][4096] (FP16 or FP32) */
    uint32_t s_out_io_off; /* offset in g_io_base: optional S_out[32][128][128] FP16 when Q4_DN_F_EXPORT_S */
    uint32_t flags;        /* Q4_DN_F_* */
    uint32_t head_range;   /* (h1 << 16) | h0; 0 -> [0..32) */
    uint32_t qkv_io_off;   /* offset in g_io_base: __fp16 qkv[B][8192] when Q4_DN_F_DSP_CONV */
    uint32_t z_io_off;     /* offset in g_io_base: __fp16 z[B][4096] when Q4_DN_F_DSP_CONV */
    uint32_t conv_w_off;   /* offset in base_va: float conv_w[4][8192] when Q4_DN_F_DSP_CONV */
    uint32_t conv_s_off;   /* offset in base_va: float conv_s[3][8192] (updated in-place!) */
    uint32_t conv_out_off; /* offset in g_io_base: exported conv_s[3][8192] when Q4_DN_F_EXPORT_S|Q4_DN_F_DSP_CONV */
} q4_cmd_hmx_dn_t;

typedef struct {
    uint32_t op;         /* Q4_OP_HMX_FA */
    uint32_t seq;
    uint32_t batch;      /* B = 1..128 query tokens */
    uint32_t base_pos;   /* causal position of query token 0 */
    uint32_t kv_len;     /* total valid KV tokens (= base_pos + B) */
    uint32_t base_va;    /* DSP VA of staging buffer (ec->miss_va) */
    uint32_t q_off;      /* offset in base_va: __fp16 Q[16][B][256] (head-major) */
    uint32_t gate_off;   /* offset in base_va: __fp16 Gate[16][B][256] (head-major) */
    uint32_t k_off;      /* offset in base_va: __fp16 K[n_blk][2][64][256] (64-tok block-major) */
    uint32_t v_off;      /* offset in base_va: __fp16 V[n_blk][2][64][256] (64-tok block-major) */
    uint32_t o_off;      /* offset in g_io_base: gated O[B][4096] (FP16 or FP32) */
    uint32_t flags;      /* Q4_FA_F_* */
    uint32_t mask_off;   /* [ceil(kv_len/64)][B] uint16_t, one bit per 4 keys */
} q4_cmd_hmx_fa_t;

typedef struct {
    uint32_t op;         /* Q4_OP_PRELOAD_VTCM */
    uint32_t seq;
    uint32_t src_va;     /* DSP VA of contiguous tile32 matrix */
    uint32_t bytes;      /* byte length (<= vtcm_dma_scratch size, e.g. 4.5 MiB la_out/fa_o) */
} q4_cmd_preload_t;

/* CDSP dynamic power modes (backward compatible: 0=idle, 1=prefill Turbo+ with HMX) */
#define Q4_PWR_IDLE            0u /* DCVS on, HMX OFF, LPM sleep enabled */
#define Q4_PWR_PREFILL_TURBO   1u /* HMX_TUR + TURBO_PLUS + dcvs=FALSE + 60 GB/s */
#define Q4_PWR_DECODE_BALANCED 2u /* HMX OFF, TURBO, DCVS_ENABLE=TRUE, 40 GB/s */
#define Q4_PWR_DECODE_COOL     3u /* HMX OFF, NOM_PLUS, DCVS_ENABLE=TRUE, 28 GB/s */
#define Q4_PWR_DECODE_ECO      4u /* HMX OFF, NOM, DCVS_ENABLE=TRUE, 20 GB/s */

typedef struct {
    uint32_t op;         /* Q4_OP_PWR_VOTE */
    uint32_t seq;
    uint32_t mode;       /* Q4_PWR_IDLE..Q4_PWR_DECODE_ECO (0..4) */
} q4_cmd_pwr_t;

#define Q4_N5_Q233_MAX_EXP 10u
#define Q4_N5_Q233_MAX_B   16u

/* Flags for Q4_OP_N5_Q233_EXPERT (q4_cmd_n5_q233_t.flags) */
#define Q4_N5Q_F_ACCUM_Y     0x01u /* accumulate onto existing float z_out[B][768] at y_off instead of zeroing */
#define Q4_N5Q_F_DIRTY_SHIFT 8u    /* bits [17:8]: host wrote exp_va[e] -> CDSP invalidates W2 slice1 L2 lines */
#define Q4_N5Q_F_DIRTY_BIT(e) (1u << (Q4_N5Q_F_DIRTY_SHIFT + (uint32_t)(e)))

typedef struct {
    uint32_t op;                          /* Q4_OP_N5_Q233_EXPERT = 30 */
    uint32_t seq;
    uint32_t x_off;                       /* g_io_base offset: float z_in[B][768] */
    uint32_t y_off;                       /* g_io_base offset: float z_out[B][768] */
    uint32_t n_exp;                       /* 1..10 experts (supported for BOTH B==1 and B=2..16!) */
    uint32_t batch;                       /* B = 1..16 tokens */
    uint32_t exp_va[Q4_N5_Q233_MAX_EXP];  /* 32-bit DSP VA of each Q2.33_5L expert (1,982,464 B; W1 DMA + W2 L2) */
    float    route_w[Q4_N5_Q233_MAX_EXP]; /* routing weights when B==1 (or legacy B>1 && n_exp==1 && rw_off==0) */
    uint32_t rw_off;                      /* when B>1 && rw_off!=0: g_io_base offset of float rw_mat[n_exp][B]
                                           * (rw_mat[e*B + b] == 0.0f skips token b for expert e) */
    uint32_t flags;                       /* 0 or Q4_N5Q_F_ACCUM_Y */
} q4_cmd_n5_q233_t;

/* Flags for Q4_OP_N5_GDP_BLOCK (q4_cmd_n5_gdp_t.flags) */
#define Q4_N5_GDP_F_FLUSH_STATE   0x01u /* flush state_fd [state_fd_off..+state_fd_sz] DSP->Host via tx_bufs */
#define Q4_N5_GDP_F_SYNC_ONLY     0x02u /* skip compute (batch==0); only flush state_fd DSP->Host via tx_bufs */
#define Q4_N5_GDP_F_SNAP_B0       0x04u /* after token b==0, copy updated gdp_S->snap_s_va & conv_s->snap_conv_va */
#define Q4_N5_GDP_F_INVAL_STATE   0x08u /* host mutated gdp_S/conv_state -> CDSP invalidates L2 before HVX read */
#define Q4_N5_GDP_F_STATE_OUT_ALT 0x10u /* read gdp_s_va/conv_s_va READ-ONLY, write updated state to snap_s_va/snap_conv_va */
#define Q4_N5_GDP_F_EXPORT_QKVG   0x20u /* when B>1 & rep_qkvg_va!=0, copy qkvg[1..B-1] into rep_qkvg_va in CDSP */
#define Q4_N5_GDP_F_REPLAY_ONLY   0x40u /* skip qkvg/wo GEMMs; replay Stage 3 HVX Conv1D+WY over batch from rep_qkvg_va */

/* Nemo5 GDP dimensions (24 heads, K_dim=128, V_dim=64, Rank-3 WY -> gdp_S is 768 KiB/layer FP32) */
#define Q4_N5_GDP_DIM       3072u
#define Q4_N5_GDP_HEADS     24u
#define Q4_N5_GDP_K_DIM     128u
#define Q4_N5_GDP_V_DIM     64u
#define Q4_N5_GDP_Q_DIM     3072u   /* 24 * 128 */
#define Q4_N5_GDP_K_TOT     9216u   /* 24 * 3 * 128 */
#define Q4_N5_GDP_V_TOT     4608u   /* 24 * 3 * 64 */
#define Q4_N5_GDP_QKV_DIM   16896u  /* 3072 + 9216 + 4608 */
#define Q4_N5_GDP_OUT_DIM   1536u   /* 24 * 64 */
#define Q4_N5_GDP_QKVG_DIM  18432u  /* 16896 + 1536 */
#define Q4_N5_GDP_DB_DIM    96u     /* decay[24] + beta[72] */

typedef struct {
    uint32_t op;            /* Q4_OP_N5_GDP_BLOCK = 31 */
    uint32_t seq;
    uint32_t batch;         /* B = 1..16 tokens (or 0 when Q4_N5_GDP_F_SYNC_ONLY) */
    uint32_t flags;         /* Q4_N5_GDP_F_* */
    uint32_t x_off;         /* g_io_base offset: float x_att[B][3072] */
    uint32_t db_off;        /* g_io_base offset: float db[B][96] (decay[24] + beta[72] per token) */
    uint32_t y_off;         /* g_io_base offset: float mix_out[B][3072] (final output of gdp_wo) */
    uint32_t scratch_off;   /* g_io_base scratch offset for qkvg[B][18432] + gdp_y[B][1536] (0 = auto after y_off) */
    uint32_t qkvg_va;       /* 32-bit DSP VA: Tile32 Q4_g64 gdp_qkvg [18432 x 3072] */
    uint32_t wo_va;         /* 32-bit DSP VA: Tile32 Q4_g64 gdp_wo   [3072  x 1536] */
    uint32_t gdp_s_va;      /* 32-bit DSP VA: float gdp_S[24][64][128] (786,432 B, updated in-place, L2-coherent!) */
    uint32_t conv_s_va;     /* 32-bit DSP VA: float conv_state[3][16896] (202,752 B, updated in-place, L2-coherent!) */
    uint32_t conv_w_va;     /* 32-bit DSP VA: float gdp_conv[16896][4] (270,336 B, [ch][4] tap-interleaved) */
    uint32_t alog_va;       /* 32-bit DSP VA: float gdp_alog[24] (96 B) */
    uint32_t dtbias_va;     /* 32-bit DSP VA: float gdp_dtbias[24] (96 B) */
    uint32_t norm_w_va;     /* 32-bit DSP VA: float gdp_onorm[1536] (6,144 B) */
    uint32_t snap_s_va;     /* optional 32-bit DSP VA: float snap_S[24][64][128] when Q4_N5_GDP_F_SNAP_B0 */
    uint32_t snap_conv_va;  /* optional 32-bit DSP VA: float snap_conv[3][16896] when Q4_N5_GDP_F_SNAP_B0 */
    uint32_t state_fd;      /* ION fd of state buffer when Q4_N5_GDP_F_FLUSH_STATE | Q4_N5_GDP_F_SYNC_ONLY */
    uint32_t state_fd_off;  /* byte offset in state_fd to flush DSP->Host */
    uint32_t state_fd_sz;   /* byte length in state_fd to flush DSP->Host */
    uint32_t rep_qkvg_va;   /* optional 128B-aligned DSP VA: float[B-1][18432] for EXPORT_QKVG / REPLAY_ONLY */
} q4_cmd_n5_gdp_t;

/* Flags for Q4_OP_Q4_GDN_STEP (q4_cmd_q4_gdn_t.flags) */
#define Q4_GDN_F_FLUSH_STATE   0x01u /* flush state_fd [state_fd_off..+state_fd_sz] DSP->Host via tx_bufs */
#define Q4_GDN_F_SYNC_ONLY     0x02u /* skip compute (batch==0); only flush state_fd DSP->Host via tx_bufs */
#define Q4_GDN_F_INVAL_STATE   0x04u /* host mutated S/conv_state -> CDSP invalidates L2 before HVX read */
#define Q4_GDN_F_READONLY      0x08u /* do NOT write back updated S or conv_state (e.g. Loop extra pass) */
#define Q4_GDN_F_SKIP_OUT_PROJ 0x10u /* write y_norm[B][4096] to y_off, skip la_out (for fused out_hc) */
#define Q4_GDN_F_EXPORT_REPLAY 0x20u /* export replay_qkv[B-1][8192]+conv_snaps[B-1][3][8192] (+optional snap_s_off) */
#define Q4_GDN_F_S_SEPARATE    0x40u /* write updated S to s_out_va instead of in-place s_in_va */
#define Q4_GDN_F_MULTI_BRANCH  0x80u /* Phase 3 Council: B=1..3 shared qkv/z/out, per-slot branch_state_va[0..B-1] */

/* Qwen4 GDN dimensions (30 layers, 16 K-heads x 128, 32 V-heads x 128, FP16 S = 1.0 MiB/layer) */
#define Q4_GDN_LAYERS          30u
#define Q4_GDN_DIM             2048u
#define Q4_GDN_HK              16u
#define Q4_GDN_HV              32u
#define Q4_GDN_DK              128u
#define Q4_GDN_DV              128u
#define Q4_GDN_QKV_DIM         8192u
#define Q4_GDN_Z_DIM           4096u
#define Q4_GDN_AB_DIM          64u   /* per-token a[32] + b[32] */
#define Q4_GDN_S_BYTES         (Q4_GDN_HV * Q4_GDN_DV * Q4_GDN_DK * 2u) /* 1,048,576 B = 1.0 MiB FP16 */
#define Q4_GDN_CONV_BYTES      (3u * Q4_GDN_QKV_DIM * 4u)               /*    98,304 B = 96 KiB FP32 */
#define Q4_GDN_STATE_STRIDE    (Q4_GDN_S_BYTES + Q4_GDN_CONV_BYTES)     /* 1,146,880 B (280 x 4 KiB) */
#define Q4_GDN_CONST_CONV_OFF  0u
#define Q4_GDN_CONST_AEXP_OFF  65536u /* float A_exp[32] = -expf(A_log) (128 B) */
#define Q4_GDN_CONST_DTB_OFF   65664u /* float dt_bias[32] (128 B) */
#define Q4_GDN_CONST_NORM_OFF  65792u /* uint16_t la_norm[128] BF16 (256 B) */
#define Q4_GDN_CONST_STRIDE    66560u /* 520 x 128 B per layer */

typedef struct {
    uint32_t op;            /* Q4_OP_Q4_GDN_STEP = 32 */
    uint32_t seq;
    uint32_t batch;         /* B = 1..4 tokens (or 0 when Q4_GDN_F_SYNC_ONLY) */
    uint32_t flags;         /* Q4_GDN_F_* */
    uint32_t x_off;         /* g_io_base offset: float x_in[B][2048] (128B aligned) */
    uint32_t ab_off;        /* g_io_base offset: float ab[B][64] (a[32], b[32] per tok, 128B aligned) */
    uint32_t y_off;         /* g_io_base offset: float out[B][2048] (or y_norm[B][4096] if SKIP_OUT_PROJ) */
    uint32_t scratch_off;   /* g_io_base scratch offset for qkv+z+ynorm (0 = auto after y_off) */
    uint32_t qkv_va;        /* 32-bit DSP VA: Tile32 Q4_g64 la_qkv [8192 x 2048] */
    uint32_t z_va;          /* 32-bit DSP VA: Tile32 Q4_g64 la_z   [4096 x 2048] */
    uint32_t out_va;        /* 32-bit DSP VA: Tile32 Q4_g64 la_out [2048 x 4096] (0 allowed if SKIP_OUT_PROJ) */
    uint32_t s_in_va;       /* 32-bit DSP VA: __fp16 S[32][128][128] (1,048,576 B, 128B aligned, L2-coherent) */
    uint32_t s_out_va;      /* 32-bit DSP VA: output S (== s_in_va unless Q4_GDN_F_S_SEPARATE) */
    uint32_t conv_s_va;     /* 32-bit DSP VA: float conv_state[3][8192] (98,304 B, 128B aligned, L2-coherent) */
    uint32_t const_va;      /* 32-bit DSP VA: packed layer consts (Q4_GDN_CONST_STRIDE bytes) */
    uint32_t replay_off;    /* optional g_io_base offset (128B aligned) when Q4_GDN_F_EXPORT_REPLAY & B>1 */
    uint32_t snap_s_off;    /* optional g_io_base offset (128B aligned) for pre-step __fp16 S_in copy */
    uint32_t state_fd;      /* ION fd of state buffer when Q4_GDN_F_FLUSH_STATE | Q4_GDN_F_SYNC_ONLY */
    uint32_t state_fd_off;  /* byte offset in state_fd to flush DSP->Host */
    uint32_t state_fd_sz;   /* byte length in state_fd to flush DSP->Host */
    uint32_t branch_state_va[3]; /* Q4_GDN_F_MULTI_BRANCH: 128B-aligned DSP VA of [S + conv] per compact slot 0..B-1 */
    uint32_t active_mask;        /* Q4_GDN_F_MULTI_BRANCH + INVAL_STATE: bit t=1 invalidates slot t L2 (0=all B) */
} q4_cmd_q4_gdn_t;

typedef union {
    struct { uint32_t op; uint32_t seq; } hdr;
    q4_cmd_gemv_t      gemv;
    q4_cmd_moe_t       moe;
    q4_cmd_hc_t        hc;
    q4_cmd_moe_batch_t moe_b;
    q4_cmd_out_hc_t    out_hc;
    q4_cmd_moe_macro_t moe_macro;
    q4_cmd_moe_list_t  moe_list;
    q4_cmd_dma_probe_t dma_probe;
    q4_cmd_hmx_dn_t    dn;
    q4_cmd_hmx_fa_t    fa;
    q4_cmd_preload_t   preload;
    q4_cmd_pwr_t       pwr;
    q4_cmd_n5_q233_t   n5_q233;
    q4_cmd_n5_gdp_t    n5_gdp;
    q4_cmd_q4_gdn_t    q4_gdn;
    uint8_t            raw[128];
} q4_npu_cmd_t;
_Static_assert(sizeof(q4_npu_cmd_t) == 128, "FastRPC command packet size");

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
