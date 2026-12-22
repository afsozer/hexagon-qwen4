/*
 * pack_nemo5_q233.c — Ultra-fast 8-thread C packer for Mistral 5 Nano Profil B (Winner P1)
 *   Format: Symmetric Q2.33_5L_g24_u4 (5-level Gaussian Lloyd-Max {-9,-4,0,+4,+9},
 *   3 weights packed per 7 bits [5^3=125<=128], 24-weight groups [7 B/group],
 *   4-bit superblock sub-scales + FP16 row/col super-scale).
 *
 * Exact zero-padding 4096 B O_DIRECT alignment:
 *   Slice 0 (W1 [4096, 768]):      917,504 + 65,536 + 8,192 = 991,232 B = 242 x 4096 B
 *   Slice 1 (W2_col [4096, 768]):  917,504 + 65,536 + 8,192 = 991,232 B = 242 x 4096 B
 *   Total Stride / Expert:         1,982,464 B = 484 x 4096 B = 1.890625 MiB (0 padding!)
 *
 * Works with ANY N5EXMAP1 descriptor file:
 *   - 14,336 trunk experts -> nemo5_experts_q233.bin     (26.469 GiB)
 *   -    512 MTP experts   -> nemo5_mtp_experts_q233.bin (968.0 MiB, 0-UFS RAM-pinned!)
 *
 * Build: clang -O3 -Wall -Wextra -o build/pack_nemo5_q233.exe scripts/pack_nemo5_q233.c -lm
 */
#define _FILE_OFFSET_BITS 64
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>
#endif

#define MX_W1_Q_BYTES    (4096u * 384u)
#define MX_W1_S_BYTES    (4096u * 24u)

#define Q233_Q_BYTES     (4096u * 224u)
#define Q233_S4_BYTES    (4096u * 16u)
#define Q233_RS_BYTES    (4096u * 2u)
#define Q233_SLICE_BYTES (Q233_Q_BYTES + Q233_S4_BYTES + Q233_RS_BYTES) /* 991,232 = 242 * 4096 */
#define Q233_EXP_STRIDE  (2u * Q233_SLICE_BYTES)                        /* 1,982,464 = 484 * 4096 */

static const int8_t  E2M1_X2[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
static const float   C5_NORM[5]  = { -1.0f, -4.0f / 9.0f, 0.0f, 4.0f / 9.0f, 1.0f };
static const int8_t  C5_INT[5]   = { -9, -4, 0, 4, 9 };

static inline float e8m0_half_to_f32(uint8_t e) {
    if (e == 0u) return 2.938735877e-39f;
    if (e == 1u) return 5.877471754e-39f;
    union { uint32_t u; float f; } v;
    v.u = (uint32_t)(e - 1u) << 23;
    return v.f;
}

static inline uint16_t f32_to_fp16(float x) {
    union { uint32_t u; float f; } v;
    v.f = x;
    uint32_t sign = (v.u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((v.u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = v.u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    union { uint32_t u; float f; } v;
    if (exp == 0u) {
        if (mant == 0u) { v.u = sign; return v.f; }
        float f = (float)mant * (1.0f / 16777216.0f);
        return sign ? -f : f;
    } else if (exp == 31u) {
        v.u = sign | 0x7F800000u | (mant << 13);
        return v.f;
    }
    v.u = sign | ((exp + 112u) << 23) | (mant << 13);
    return v.f;
}

static inline uint8_t snap_c5(float v) {
    if (v < -0.72222222f) return 0u;
    if (v < -0.22222222f) return 1u;
    if (v <= 0.22222222f) return 2u; /* exact 0 ALWAYS maps to exact 0! */
    if (v <= 0.72222222f) return 3u;
    return 4u;
}

/* Quantize one 768-float vector (row of W1 OR column of W2_col) into Q2.33_5L_g24_u4 */
static void quant_row_q233(const float x[768], uint8_t w_out[224], uint8_t s4_out[16], uint16_t *rs_out) {
    float sg[32];
    float smax = 0.0f;
    for (int g = 0; g < 32; g++) {
        const float *xg = x + g * 24;
        float amax = 0.0f;
        for (int k = 0; k < 24; k++) { float a = fabsf(xg[k]); if (a > amax) amax = a; }
        if (amax < 1e-12f) { sg[g] = 0.0f; continue; }
        float s = 0.90f * amax;
        for (int it = 0; it < 2; it++) {
            float inv = 1.0f / s;
            float num = 0.0f, den = 0.0f;
            for (int k = 0; k < 24; k++) {
                uint8_t q = snap_c5(xg[k] * inv);
                float c = C5_NORM[q];
                num += xg[k] * c;
                den += c * c;
            }
            if (den > 1e-12f && num > 1e-12f) s = num / den;
        }
        sg[g] = s;
        if (s > smax) smax = s;
    }

    uint16_t rs_f16 = f32_to_fp16(smax / 135.0f);
    *rs_out = rs_f16;
    float s_row_eff = fp16_to_f32(rs_f16) * 135.0f;
    float inv_srow = (s_row_eff > 1e-12f) ? (15.0f / s_row_eff) : 0.0f;

    memset(s4_out, 0, 16);
    for (int g = 0; g < 32; g++) {
        int s4 = (int)lrintf(sg[g] * inv_srow);
        if (s4 < 0) s4 = 0; else if (s4 > 15) s4 = 15;
        if (g & 1) s4_out[g >> 1] |= (uint8_t)(s4 << 4);
        else       s4_out[g >> 1] |= (uint8_t)s4;

        uint8_t q[24];
        if (s4 == 0) {
            for (int k = 0; k < 24; k++) q[k] = 2u; /* exact 0 */
        } else {
            float inv_seff = 15.0f / (s_row_eff * (float)s4);
            const float *xg = x + g * 24;
            for (int k = 0; k < 24; k++) q[k] = snap_c5(xg[k] * inv_seff);
        }
        uint64_t u56 = 0;
        for (int t = 0; t < 8; t++) {
            uint64_t code = (uint64_t)(q[t * 3 + 0] + 5u * q[t * 3 + 1] + 25u * q[t * 3 + 2]);
            u56 |= (code << (7 * t));
        }
        memcpy(w_out + g * 7, &u56, 7);
    }
}

static void pack_w1_mxfp4_to_q233(const uint8_t *w1_q, const uint8_t *w1_s, uint8_t *slice_out) {
    uint8_t  *out_q  = slice_out;
    uint8_t  *out_s4 = slice_out + Q233_Q_BYTES;
    uint16_t *out_rs = (uint16_t *)(slice_out + Q233_Q_BYTES + Q233_S4_BYTES);
    float row[768];
    for (int r = 0; r < 4096; r++) {
        const uint8_t *wr = w1_q + (size_t)r * 384u;
        const uint8_t *sr = w1_s + (size_t)r * 24u;
        for (int g = 0; g < 24; g++) {
            float sc = e8m0_half_to_f32(sr[g]);
            const uint8_t *wg = wr + g * 16;
            float *dst = row + g * 32;
            for (int k = 0; k < 16; k++) {
                uint8_t b = wg[k];
                dst[2 * k]     = (float)E2M1_X2[b & 0x0Fu] * sc;
                dst[2 * k + 1] = (float)E2M1_X2[b >> 4]    * sc;
            }
        }
        quant_row_q233(row, out_q + (size_t)r * 224u, out_s4 + (size_t)r * 16u, &out_rs[r]);
    }
}

/* Dequantize W2 [768][4096] directly into column-major W2_col [4096][768] in 64-col L1 blocks & quantize! */
static void pack_w2_mxfp4_to_q233_col(const uint8_t *w2_q, const uint8_t *w2_s, uint8_t *slice_out) {
    uint8_t  *out_q  = slice_out;
    uint8_t  *out_s4 = slice_out + Q233_Q_BYTES;
    uint16_t *out_rs = (uint16_t *)(slice_out + Q233_Q_BYTES + Q233_S4_BYTES);
    /* Block by 32 columns (= 1 MXFP4 scale block!): 32 * 768 * 4 = 96 KiB L2-hot! */
    float cols32[32][768];
    for (int blk = 0; blk < 128; blk++) {
        int c0 = blk * 32;
        for (int r = 0; r < 768; r++) {
            float sc = e8m0_half_to_f32(w2_s[(size_t)r * 128u + blk]);
            const uint8_t *wp = w2_q + (size_t)r * 2048u + blk * 16;
            for (int k = 0; k < 16; k++) {
                uint8_t b = wp[k];
                cols32[2 * k][r]     = (float)E2M1_X2[b & 0x0Fu] * sc;
                cols32[2 * k + 1][r] = (float)E2M1_X2[b >> 4]    * sc;
            }
        }
        for (int j = 0; j < 32; j++) {
            int col = c0 + j;
            quant_row_q233(cols32[j], out_q + (size_t)col * 224u, out_s4 + (size_t)col * 16u, &out_rs[col]);
        }
    }
}

typedef struct { uint32_t s_w1, s_w1s, s_w2, s_w2s; uint64_t o_w1, o_w1s, o_w2, o_w2s; } exp_desc_t;

static int pread_exact(
#ifdef _WIN32
    HANDLE h,
#else
    int fd,
#endif
    void *buf, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
#ifdef _WIN32
        OVERLAPPED ov; memset(&ov, 0, sizeof(ov));
        uint64_t cur = off + done;
        ov.Offset = (DWORD)(cur & 0xFFFFFFFFu); ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD want = (DWORD)((n - done) > 0x40000000u ? 0x40000000u : (n - done)), got = 0;
        if (!ReadFile(h, p + done, want, &got, &ov) || got == 0) return -1;
        done += got;
#else
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
#endif
    }
    return 0;
}

static int pwrite_exact(
#ifdef _WIN32
    HANDLE h,
#else
    int fd,
#endif
    const void *buf, size_t n, uint64_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
#ifdef _WIN32
        OVERLAPPED ov; memset(&ov, 0, sizeof(ov));
        uint64_t cur = off + done;
        ov.Offset = (DWORD)(cur & 0xFFFFFFFFu); ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD want = (DWORD)((n - done) > 0x40000000u ? 0x40000000u : (n - done)), put = 0;
        if (!WriteFile(h, p + done, want, &put, &ov) || put == 0) return -1;
        done += put;
#else
        ssize_t r = pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
#endif
    }
    return 0;
}

typedef struct {
    int tid, nt, total_exp;
    const exp_desc_t *descs;
#ifdef _WIN32
    HANDLE shard_h[16];
    HANDLE out_h;
    volatile LONG *progress;
    volatile LONG *err_flag;
#else
    int shard_fd[16];
    int out_fd;
    int *progress;
    int *err_flag;
#endif
} wctx_t;

#ifdef _WIN32
static DWORD WINAPI worker_fn(LPVOID arg)
#else
static void *worker_fn(void *arg)
#endif
{
    wctx_t *c = (wctx_t *)arg;
    uint8_t *w_q = (uint8_t *)malloc(MX_W1_Q_BYTES);
    uint8_t *w_s = (uint8_t *)malloc(MX_W1_S_BYTES);
    uint8_t *out = (uint8_t *)malloc(Q233_EXP_STRIDE);
    if (!w_q || !w_s || !out) {
        free(w_q); free(w_s); free(out);
#ifdef _WIN32
        InterlockedExchange(c->err_flag, 1);
        return 1;
#else
        *c->err_flag = 1;
        return NULL;
#endif
    }
    for (int idx = c->tid; idx < c->total_exp; idx += c->nt) {
#ifdef _WIN32
        if (InterlockedCompareExchange(c->err_flag, 0, 0)) break;
#else
        if (*c->err_flag) break;
#endif
        const exp_desc_t *d = &c->descs[idx];
        if (pread_exact(
#ifdef _WIN32
                c->shard_h[d->s_w1],
#else
                c->shard_fd[d->s_w1],
#endif
                w_q, MX_W1_Q_BYTES, d->o_w1) != 0 ||
            pread_exact(
#ifdef _WIN32
                c->shard_h[d->s_w1s],
#else
                c->shard_fd[d->s_w1s],
#endif
                w_s, MX_W1_S_BYTES, d->o_w1s) != 0) {
#ifdef _WIN32
            InterlockedExchange(c->err_flag, 1);
#else
            *c->err_flag = 1;
#endif
            break;
        }
        pack_w1_mxfp4_to_q233(w_q, w_s, out);

        if (pread_exact(
#ifdef _WIN32
                c->shard_h[d->s_w2],
#else
                c->shard_fd[d->s_w2],
#endif
                w_q, MX_W1_Q_BYTES, d->o_w2) != 0 ||
            pread_exact(
#ifdef _WIN32
                c->shard_h[d->s_w2s],
#else
                c->shard_fd[d->s_w2s],
#endif
                w_s, MX_W1_S_BYTES, d->o_w2s) != 0) {
#ifdef _WIN32
            InterlockedExchange(c->err_flag, 1);
#else
            *c->err_flag = 1;
#endif
            break;
        }
        pack_w2_mxfp4_to_q233_col(w_q, w_s, out + Q233_SLICE_BYTES);

        if (pwrite_exact(
#ifdef _WIN32
                c->out_h,
#else
                c->out_fd,
#endif
                out, Q233_EXP_STRIDE, (uint64_t)idx * (uint64_t)Q233_EXP_STRIDE) != 0) {
#ifdef _WIN32
            InterlockedExchange(c->err_flag, 1);
#else
            *c->err_flag = 1;
#endif
            break;
        }
#ifdef _WIN32
        LONG done = InterlockedIncrement(c->progress);
        if ((done & 255) == 0 || done == c->total_exp) {
            printf("  [q233] %ld / %d (%.1f%%)\n", done, c->total_exp, 100.0 * done / c->total_exp);
            fflush(stdout);
        }
#endif
    }
    free(w_q); free(w_s); free(out);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static int run_self_test(void) {
    float x[768], xr[768];
    uint32_t s = 42u;
    for (int i = 0; i < 768; i++) {
        /* Gaussian-like Box-Muller + 9% zeros */
        s = s * 1664525u + 1013904223u;
        float u1 = ((s >> 8) + 1.0f) / 16777217.0f;
        s = s * 1664525u + 1013904223u;
        float u2 = ((s >> 8) + 1.0f) / 16777217.0f;
        float z = sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2) * 0.03f;
        x[i] = (i % 11 == 0) ? 0.0f : z;
    }
    uint8_t wq[224], s4[16]; uint16_t rs = 0;
    quant_row_q233(x, wq, s4, &rs);
    float rsf = fp16_to_f32(rs);
    double sig = 0, err = 0, dot = 0, nr = 0;
    for (int g = 0; g < 32; g++) {
        uint8_t sc = (g & 1) ? (s4[g >> 1] >> 4) : (s4[g >> 1] & 0x0Fu);
        uint64_t u = 0; memcpy(&u, wq + g * 7, 7);
        for (int t = 0; t < 8; t++) {
            int c = (int)((u >> (7 * t)) & 0x7Fu);
            int q0 = c % 5; c /= 5; int q1 = c % 5; c /= 5; int q2 = c % 5;
            int8_t v[3] = { C5_INT[q0], C5_INT[q1], C5_INT[q2] };
            for (int k = 0; k < 3; k++) {
                int idx = g * 24 + t * 3 + k;
                xr[idx] = rsf * (float)sc * (float)v[k];
                sig += (double)x[idx] * x[idx];
                err += (double)(x[idx] - xr[idx]) * (x[idx] - xr[idx]);
                dot += (double)x[idx] * xr[idx];
                nr  += (double)xr[idx] * xr[idx];
            }
        }
    }
    double sqnr = 10.0 * log10(sig / (err + 1e-18));
    double cos_s = dot / (sqrt(sig * nr) + 1e-18);
    printf("[Q233 SELF-TEST] SQNR=%.2f dB cos=%.5f stride=%u B (%u x 4096 B) %s\n",
           sqnr, cos_s, Q233_EXP_STRIDE, Q233_EXP_STRIDE / 4096u, (sqnr > 11.0 && cos_s > 0.96) ? "PASS" : "FAIL");
    return (sqnr > 11.0 && cos_s > 0.96) ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) return run_self_test();
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <raw_dir> <exp_map.bin> <out_q233.bin> [threads]\n", argv[0]);
        return 1;
    }
    const char *raw_dir = argv[1], *map_path = argv[2], *out_path = argv[3];
    int nt = (argc >= 5) ? atoi(argv[4]) : 8;
    if (nt < 1) nt = 1; if (nt > 16) nt = 16;

    FILE *mf = fopen(map_path, "rb");
    if (!mf) { perror("open map"); return 2; }
    char magic[8]; uint32_t hdr[3];
    if (fread(magic, 1, 8, mf) != 8 || memcmp(magic, "N5EXMAP1", 8) != 0 || fread(hdr, 4, 3, mf) != 3) {
        fclose(mf); return 3;
    }
    int total_exp = (int)(hdr[0] * hdr[1]);
    int n_shards = (int)hdr[2];
    char shard_paths[16][512];
    for (int i = 0; i < n_shards; i++) {
        uint16_t l = 0; char name[256] = {0};
        if (fread(&l, 2, 1, mf) != 1 || fread(name, 1, l, mf) != l) { fclose(mf); return 4; }
        snprintf(shard_paths[i], sizeof(shard_paths[i]), "%s/%s", raw_dir, name);
    }
    exp_desc_t *descs = (exp_desc_t *)malloc((size_t)total_exp * sizeof(exp_desc_t));
    if (fread(descs, sizeof(exp_desc_t), (size_t)total_exp, mf) != (size_t)total_exp) { fclose(mf); return 5; }
    fclose(mf);

    uint64_t total_bytes = (uint64_t)total_exp * (uint64_t)Q233_EXP_STRIDE;
    printf("[q233] Packing %d x %u B = %.3f GiB using %d threads...\n",
           total_exp, Q233_EXP_STRIDE, total_bytes / (1024.0 * 1024.0 * 1024.0), nt);
    fflush(stdout);

    time_t t0 = time(NULL);
#ifdef _WIN32
    HANDLE shard_h[16];
    for (int i = 0; i < n_shards; i++) {
        shard_h[i] = CreateFileA(shard_paths[i], GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                                 FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
        if (shard_h[i] == INVALID_HANDLE_VALUE) { fprintf(stderr, "open %s fail\n", shard_paths[i]); return 6; }
    }
    HANDLE out_h = CreateFileA(out_path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (out_h == INVALID_HANDLE_VALUE) { fprintf(stderr, "create %s fail\n", out_path); return 7; }
    LARGE_INTEGER li; li.QuadPart = (LONGLONG)total_bytes;
    SetFilePointerEx(out_h, li, NULL, FILE_BEGIN);
    SetEndOfFile(out_h);

    volatile LONG progress = 0, err_flag = 0;
    HANDLE th[16]; wctx_t ctx[16];
    for (int t = 0; t < nt; t++) {
        ctx[t].tid = t; ctx[t].nt = nt; ctx[t].total_exp = total_exp; ctx[t].descs = descs;
        memcpy(ctx[t].shard_h, shard_h, sizeof(shard_h));
        ctx[t].out_h = out_h; ctx[t].progress = &progress; ctx[t].err_flag = &err_flag;
        th[t] = CreateThread(NULL, 0, worker_fn, &ctx[t], 0, NULL);
    }
    WaitForMultipleObjects((DWORD)nt, th, TRUE, INFINITE);
    for (int t = 0; t < nt; t++) CloseHandle(th[t]);
    CloseHandle(out_h);
    for (int i = 0; i < n_shards; i++) CloseHandle(shard_h[i]);
    printf("[q233] Done in %lds (err=%ld)\n", (long)(time(NULL) - t0), (long)err_flag);
    free(descs);
    return err_flag ? 8 : 0;
#else
    int shard_fd[16];
    for (int i = 0; i < n_shards; i++) {
        shard_fd[i] = open(shard_paths[i], O_RDONLY);
        if (shard_fd[i] < 0) {
            fprintf(stderr, "open %s fail\n", shard_paths[i]);
            for (int j = 0; j < i; j++) close(shard_fd[j]);
            free(descs); return 6;
        }
    }
    int out_fd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) {
        fprintf(stderr, "create %s fail\n", out_path);
        for (int i = 0; i < n_shards; i++) close(shard_fd[i]);
        free(descs); return 7;
    }
    if (ftruncate(out_fd, (off_t)total_bytes) != 0) perror("ftruncate");
    int err_flag = 0;
    pthread_t th[16]; wctx_t ctx[16];
    for (int t = 0; t < nt; t++) {
        ctx[t].tid = t; ctx[t].nt = nt; ctx[t].total_exp = total_exp; ctx[t].descs = descs;
        memcpy(ctx[t].shard_fd, shard_fd, sizeof(shard_fd));
        ctx[t].out_fd = out_fd; ctx[t].err_flag = &err_flag;
        pthread_create(&th[t], NULL, worker_fn, &ctx[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
    close(out_fd);
    for (int i = 0; i < n_shards; i++) close(shard_fd[i]);
    printf("[q233] Done in %lds (err=%d)\n", (long)(time(NULL) - t0), err_flag);
    free(descs);
    return err_flag ? 8 : 0;
#endif
}
