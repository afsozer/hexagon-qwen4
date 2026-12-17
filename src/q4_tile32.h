#ifndef Q4_TILE32_H
#define Q4_TILE32_H

#include <stddef.h>
#include <stdint.h>

/*
 * Output-lane-parallel 32-row Q4_g64 weight layout for Hexagon HVX + User DMA.
 *
 * Layout: [M / 32][K / 64][1152 bytes]
 * Each (32-row tile, 64-input group) occupies exactly 9 x 128B HVX vectors (1152 B),
 * matching the exact byte size of separate row-major W + S + B (0 bytes overhead):
 *   bytes [   0 .. 1023]: 8 HVX vectors wp[0..7].
 *     For p in 0..7, r in 0..31, j in 0..3:
 *       wp[p][r * 4 + j] = W_orig[(tile * 32 + r) * (K / 2) + g * 32 + p * 4 + j]
 *     where low nibble = even input k = 64*g + 8*p + 2*j,
 *           high nibble = odd input k = 64*g + 8*p + 2*j + 1.
 *   bytes [1024 .. 1087]: uint16_t S[32] (BF16 group scale for rows tile*32 + 0..31).
 *   bytes [1088 .. 1151]: uint16_t B[32] (BF16 group bias  for rows tile*32 + 0..31).
 *
 * A single 128B aligned vector load + Q6_Wuw_vunpack_Vuh decodes both S and B for all
 * 32 rows, while Q6_Vw_vrmpyacc_VwVubRb computes 32 output rows per instruction with
 * zero horizontal lane reductions and zero HVX register spills across B = 1..8.
 */

#define Q4_T32_ROWS         32u
#define Q4_T32_GS           64u
#define Q4_T32_W_PER_GRP    1024u
#define Q4_T32_SB_PER_GRP   128u
#define Q4_T32_GRP_BYTES    1152u

/* 6-bit g64 32-row lane-parallel layout: 13 x 128B HVX vectors per (32 rows x 64 cols) group (0B overhead):
 *   bytes [   0 .. 1023]: wp[0..7] high-4-bit nibbles (identical to Q4_T32!)
 *   bytes [1024 .. 1535]: lp[0..3] low-2-bit crumbs (4 values/byte: p=2q even/odd, p=2q+1 even/odd)
 *   bytes [1536 .. 1663]: uint16_t S6[32] + uint16_t B6[32] (BF16) */
#define Q6_T32_HI_PER_GRP   1024u
#define Q6_T32_LO_PER_GRP   512u
#define Q6_T32_SB_PER_GRP   128u
#define Q6_T32_GRP_BYTES    1664u

/* Optional flag in q4_cmd_gemv_t.group_size >> 8 to bypass DMA (debug/A/B only). */
#define Q4_T32_F_NO_DMA     0x0100u

static inline size_t q4_tile32_tile_bytes(uint32_t K) {
    return (size_t)(K >> 6) * (size_t)Q4_T32_GRP_BYTES;
}

static inline size_t q4_tile32_mat_bytes(uint32_t M, uint32_t K) {
    return (size_t)(M >> 5) * q4_tile32_tile_bytes(K);
}

static inline size_t q6_tile32_tile_bytes(uint32_t K) {
    return (size_t)(K >> 6) * (size_t)Q6_T32_GRP_BYTES;
}

static inline size_t q6_tile32_mat_bytes(uint32_t M, uint32_t K) {
    return (size_t)(M >> 5) * q6_tile32_tile_bytes(K);
}

static inline void q6_tile32_pack_row(const uint32_t *src_w, const uint16_t *src_s,
                                      const uint16_t *src_b, uint32_t K, uint32_t rr,
                                      uint8_t *tile_dst) {
    const uint32_t ng = K >> 6;
    uint8_t q6[64];
    for (uint32_t g = 0; g < ng; g++) {
        const uint32_t *wg = src_w + (size_t)g * 12u;
        for (uint32_t k = 0; k < 4u; k++) {
            uint32_t w0 = wg[3u * k + 0u], w1 = wg[3u * k + 1u], w2 = wg[3u * k + 2u];
            uint32_t b = k * 16u;
            q6[b +  0u] = (uint8_t)( w0        & 63u); q6[b +  1u] = (uint8_t)((w0 >>  6) & 63u);
            q6[b +  2u] = (uint8_t)((w0 >> 12) & 63u); q6[b +  3u] = (uint8_t)((w0 >> 18) & 63u);
            q6[b +  4u] = (uint8_t)((w0 >> 24) & 63u); q6[b +  5u] = (uint8_t)(((w0 >> 30) | (w1 << 2)) & 63u);
            q6[b +  6u] = (uint8_t)((w1 >>  4) & 63u); q6[b +  7u] = (uint8_t)((w1 >> 10) & 63u);
            q6[b +  8u] = (uint8_t)((w1 >> 16) & 63u); q6[b +  9u] = (uint8_t)((w1 >> 22) & 63u);
            q6[b + 10u] = (uint8_t)(((w1 >> 28) | (w2 << 4)) & 63u); q6[b + 11u] = (uint8_t)((w2 >>  2) & 63u);
            q6[b + 12u] = (uint8_t)((w2 >>  8) & 63u); q6[b + 13u] = (uint8_t)((w2 >> 14) & 63u);
            q6[b + 14u] = (uint8_t)((w2 >> 20) & 63u); q6[b + 15u] = (uint8_t)((w2 >> 26) & 63u);
        }
        uint8_t *grp = tile_dst + (size_t)g * Q6_T32_GRP_BYTES;
        for (uint32_t p = 0; p < 8u; p++) {
            uint8_t *w4 = grp + (size_t)p * 128u + (size_t)rr * 4u;
            const uint8_t *q8 = q6 + p * 8u;
            w4[0] = (uint8_t)((q8[0] >> 2) | ((q8[1] >> 2) << 4));
            w4[1] = (uint8_t)((q8[2] >> 2) | ((q8[3] >> 2) << 4));
            w4[2] = (uint8_t)((q8[4] >> 2) | ((q8[5] >> 2) << 4));
            w4[3] = (uint8_t)((q8[6] >> 2) | ((q8[7] >> 2) << 4));
        }
        for (uint32_t q = 0; q < 4u; q++) {
            uint8_t *l4 = grp + Q6_T32_HI_PER_GRP + (size_t)q * 128u + (size_t)rr * 4u;
            const uint8_t *qa = q6 + (2u * q) * 8u;
            const uint8_t *qb = q6 + (2u * q + 1u) * 8u;
            for (uint32_t j = 0; j < 4u; j++) {
                l4[j] = (uint8_t)((qa[2u * j] & 3u) |
                                  ((qa[2u * j + 1u] & 3u) << 2) |
                                  ((qb[2u * j] & 3u) << 4) |
                                  ((qb[2u * j + 1u] & 3u) << 6));
            }
        }
        uint16_t *sb_out = (uint16_t *)(grp + Q6_T32_HI_PER_GRP + Q6_T32_LO_PER_GRP);
        sb_out[rr]       = src_s[g];
        sb_out[32u + rr] = src_b[g];
    }
}

static inline void q4_tile32_pack_matrix(const uint8_t *W, const uint16_t *S, const uint16_t *B,
                                         uint32_t M, uint32_t K, uint8_t *dst) {
    const uint32_t n_tiles = M >> 5;
    const uint32_t ng = K >> 6;
    const size_t row_w_stride = (size_t)(K >> 1);
    const size_t row_sb_stride = (size_t)ng;

    for (uint32_t t = 0; t < n_tiles; t++) {
        const uint32_t row0 = t << 5;
        for (uint32_t g = 0; g < ng; g++) {
            uint8_t *grp = dst + ((size_t)t * ng + g) * Q4_T32_GRP_BYTES;
            uint16_t *sb_out = (uint16_t *)(grp + Q4_T32_W_PER_GRP);
            for (uint32_t r = 0; r < 32u; r++) {
                const uint32_t row = row0 + r;
                const uint8_t *w_src = W + (size_t)row * row_w_stride + (size_t)g * 32u;
                for (uint32_t p = 0; p < 8u; p++) {
                    uint8_t *w_dst = grp + (size_t)p * 128u + (size_t)r * 4u;
                    const uint8_t *src4 = w_src + (size_t)p * 4u;
                    w_dst[0] = src4[0];
                    w_dst[1] = src4[1];
                    w_dst[2] = src4[2];
                    w_dst[3] = src4[3];
                }
                sb_out[r]       = S[(size_t)row * row_sb_stride + g];
                sb_out[32u + r] = B[(size_t)row * row_sb_stride + g];
            }
        }
    }
}

#endif /* Q4_TILE32_H */
