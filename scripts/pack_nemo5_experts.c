/*
 * pack_nemo5_experts.c — Ultra-fast multi-threaded C packer for Mistral 5 Nano routed experts.
 *
 * Reads all 28 x 512 = 14,336 native MXFP4 experts directly from raw safetensors shards
 * using nemo5_exp_map.bin and writes nemo5_experts.bin (44.625 GiB, 0-byte padding,
 * exact 3,342,336 B = 816 x 4096 B stride per expert for O_DIRECT):
 *
 *   Slice 0 (1,671,168 B = 408 x 4096 B) — W1 [4096, 768] (bit-exact original layout):
 *     - w1_q [4096][384]  (1,572,864 B, 2x E2M1 nibbles/byte)
 *     - w1_s [4096][24]   (   98,304 B, UE8M0 block-32 scales)
 *
 *   Slice 1 (1,671,168 B = 408 x 4096 B) — W2_col [4096, 768] (bit-exact column-major transpose!):
 *     Original W2 is [768 rows][4096 cols] -> w2_q[768][2048], w2_s[768][128].
 *     We transpose the 4-bit nibbles into column-major w2_col[4096][384] (so every active
 *     Clamped ReLU^2 neuron j in 0..4095 has its 768 output weights contiguous in 384 B!)
 *     and transpose scales into w2_s_blk[128][768] (so block j>>5 has its 768 scales contiguous!).
 *     Total size is IDENTICAL (1,671,168 B) and 100% BIT-EXACT (zero requantization)!
 *
 * Build (Windows MinGW / Linux / macOS):
 *   clang -O3 -Wall -Wextra -o pack_nemo5_experts scripts/pack_nemo5_experts.c -pthread
 */
#define _FILE_OFFSET_BITS 64
#include <errno.h>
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

#define N5_W1_Q_BYTES   (4096u * 384u)   /* 1,572,864 */
#define N5_W1_S_BYTES   (4096u * 24u)    /*    98,304 */
#define N5_SLICE_BYTES  (N5_W1_Q_BYTES + N5_W1_S_BYTES) /* 1,671,168 = 408 * 4096 */
#define N5_EXP_STRIDE   (2u * N5_SLICE_BYTES)           /* 3,342,336 = 816 * 4096 */

typedef struct {
    uint32_t s_w1, s_w1s, s_w2, s_w2s;
    uint64_t o_w1, o_w1s, o_w2, o_w2s;
} exp_desc_t;

/* Bit-exact transpose of W2 MXFP4 nibbles [768][2048] -> W2_col [4096][384]
 * and scales [768][128] -> W2_s_blk [128][768].
 * For neuron j in 0..4095, pair p in 0..383 (rows r0=2*p, r1=2*p+1):
 *   low nibble  = nibble(row=2*p,   col=j)
 *   high nibble = nibble(row=2*p+1, col=j)
 */
static void transpose_w2_mxfp4(const uint8_t *w2_q, const uint8_t *w2_s,
                               uint8_t *out_col, uint8_t *out_s) {
    /* Transpose scales: [768][128] -> [128][768] */
    for (int r = 0; r < 768; r++) {
        const uint8_t *sr = w2_s + r * 128;
        for (int b = 0; b < 128; b++) {
            out_s[b * 768 + r] = sr[b];
        }
    }
    /* Transpose 4-bit nibbles in 2-row x 2-col tiles (cache-friendly 32-col blocking) */
    for (int jb = 0; jb < 2048; jb += 32) {
        int jb_end = jb + 32;
        for (int p = 0; p < 384; p++) {
            const uint8_t *r0 = w2_q + (size_t)(2 * p)     * 2048u + jb;
            const uint8_t *r1 = w2_q + (size_t)(2 * p + 1) * 2048u + jb;
            for (int k = 0; k < (jb_end - jb); k++) {
                uint8_t a = r0[k]; /* low=col 2*(jb+k), high=col 2*(jb+k)+1 for row 2*p */
                uint8_t b = r1[k]; /* low=col 2*(jb+k), high=col 2*(jb+k)+1 for row 2*p+1 */
                int j_even = 2 * (jb + k);
                out_col[(size_t)j_even       * 384u + p] = (uint8_t)((a & 0x0Fu) | ((b & 0x0Fu) << 4));
                out_col[(size_t)(j_even + 1) * 384u + p] = (uint8_t)((a >> 4)    | (b & 0xF0u));
            }
        }
    }
}

static int pread_exact(const char *path,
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
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        uint64_t cur = off + done;
        ov.Offset = (DWORD)(cur & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD want = (DWORD)((n - done) > 0x40000000u ? 0x40000000u : (n - done));
        DWORD got = 0;
        if (!ReadFile(h, p + done, want, &got, &ov) || got == 0) {
            fprintf(stderr, "ReadFile failed on %s at %llu (err=%lu)\n",
                    path, (unsigned long long)cur, (unsigned long)GetLastError());
            return -1;
        }
        done += got;
#else
        ssize_t r = pread(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) {
            fprintf(stderr, "pread failed on %s at %llu: %s\n",
                    path, (unsigned long long)(off + done), strerror(errno));
            return -1;
        }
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
        OVERLAPPED ov;
        memset(&ov, 0, sizeof(ov));
        uint64_t cur = off + done;
        ov.Offset = (DWORD)(cur & 0xFFFFFFFFu);
        ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD want = (DWORD)((n - done) > 0x40000000u ? 0x40000000u : (n - done));
        DWORD put = 0;
        if (!WriteFile(h, p + done, want, &put, &ov) || put == 0) {
            fprintf(stderr, "WriteFile failed at %llu (err=%lu)\n",
                    (unsigned long long)cur, (unsigned long)GetLastError());
            return -1;
        }
        done += put;
#else
        ssize_t r = pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) {
            fprintf(stderr, "pwrite failed at %llu: %s\n",
                    (unsigned long long)(off + done), strerror(errno));
            return -1;
        }
        done += (size_t)r;
#endif
    }
    return 0;
}

typedef struct {
    int tid, nt;
    int total_exp;
    const exp_desc_t *descs;
    char shard_paths[16][512];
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
} worker_ctx_t;

#ifdef _WIN32
static DWORD WINAPI worker_fn(LPVOID arg)
#else
static void *worker_fn(void *arg)
#endif
{
    worker_ctx_t *c = (worker_ctx_t *)arg;
    uint8_t *out_buf = (uint8_t *)malloc(N5_EXP_STRIDE);
    uint8_t *w2_q    = (uint8_t *)malloc(N5_W1_Q_BYTES);
    uint8_t *w2_s    = (uint8_t *)malloc(N5_W1_S_BYTES);
    if (!out_buf || !w2_q || !w2_s) {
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
        uint8_t *w1_q_dst   = out_buf;
        uint8_t *w1_s_dst   = out_buf + N5_W1_Q_BYTES;
        uint8_t *w2_col_dst = out_buf + N5_SLICE_BYTES;
        uint8_t *w2_s_dst   = out_buf + N5_SLICE_BYTES + N5_W1_Q_BYTES;

        if (pread_exact(c->shard_paths[d->s_w1],
#ifdef _WIN32
                        c->shard_h[d->s_w1],
#else
                        c->shard_fd[d->s_w1],
#endif
                        w1_q_dst, N5_W1_Q_BYTES, d->o_w1) != 0 ||
            pread_exact(c->shard_paths[d->s_w1s],
#ifdef _WIN32
                        c->shard_h[d->s_w1s],
#else
                        c->shard_fd[d->s_w1s],
#endif
                        w1_s_dst, N5_W1_S_BYTES, d->o_w1s) != 0 ||
            pread_exact(c->shard_paths[d->s_w2],
#ifdef _WIN32
                        c->shard_h[d->s_w2],
#else
                        c->shard_fd[d->s_w2],
#endif
                        w2_q, N5_W1_Q_BYTES, d->o_w2) != 0 ||
            pread_exact(c->shard_paths[d->s_w2s],
#ifdef _WIN32
                        c->shard_h[d->s_w2s],
#else
                        c->shard_fd[d->s_w2s],
#endif
                        w2_s, N5_W1_S_BYTES, d->o_w2s) != 0) {
#ifdef _WIN32
            InterlockedExchange(c->err_flag, 1);
#else
            *c->err_flag = 1;
#endif
            break;
        }

        transpose_w2_mxfp4(w2_q, w2_s, w2_col_dst, w2_s_dst);

        uint64_t out_off = (uint64_t)idx * (uint64_t)N5_EXP_STRIDE;
        if (pwrite_exact(
#ifdef _WIN32
                         c->out_h,
#else
                         c->out_fd,
#endif
                         out_buf, N5_EXP_STRIDE, out_off) != 0) {
#ifdef _WIN32
            InterlockedExchange(c->err_flag, 1);
#else
            *c->err_flag = 1;
#endif
            break;
        }

#ifdef _WIN32
        LONG done = InterlockedIncrement(c->progress);
        if ((done % 512) == 0 || done == c->total_exp) {
            printf("  [experts] %ld / %d (%.1f%%)\n", (long)done, c->total_exp, 100.0 * done / c->total_exp);
            fflush(stdout);
        }
#else
        int done = __sync_add_and_fetch(c->progress, 1);
        if ((done % 512) == 0 || done == c->total_exp) {
            printf("  [experts] %d / %d (%.1f%%)\n", done, c->total_exp, 100.0 * done / c->total_exp);
            fflush(stdout);
        }
#endif
    }

    free(w2_s);
    free(w2_q);
    free(out_buf);
#ifdef _WIN32
    return 0;
#else
    return NULL;
#endif
}

static int run_self_test(void) {
    uint8_t *w2_q = (uint8_t *)malloc(N5_W1_Q_BYTES);
    uint8_t *w2_s = (uint8_t *)malloc(N5_W1_S_BYTES);
    uint8_t *col  = (uint8_t *)malloc(N5_W1_Q_BYTES);
    uint8_t *sc   = (uint8_t *)malloc(N5_W1_S_BYTES);
    for (size_t i = 0; i < N5_W1_Q_BYTES; i++) w2_q[i] = (uint8_t)((i * 37u + 11u) & 0xFFu);
    for (size_t i = 0; i < N5_W1_S_BYTES; i++) w2_s[i] = (uint8_t)((i * 13u + 5u) & 0xFFu);
    transpose_w2_mxfp4(w2_q, w2_s, col, sc);
    for (int r = 0; r < 768; r++) {
        for (int j = 0; j < 4096; j++) {
            uint8_t orig_b = w2_q[(size_t)r * 2048u + (j >> 1)];
            uint8_t orig_n = (j & 1) ? (orig_b >> 4) : (orig_b & 0x0Fu);
            uint8_t new_b  = col[(size_t)j * 384u + (r >> 1)];
            uint8_t new_n  = (r & 1) ? (new_b >> 4) : (new_b & 0x0Fu);
            if (orig_n != new_n) {
                fprintf(stderr, "SELF-TEST FAIL at r=%d j=%d: orig=%u new=%u\n", r, j, orig_n, new_n);
                return 1;
            }
        }
        for (int b = 0; b < 128; b++) {
            if (w2_s[r * 128 + b] != sc[b * 768 + r]) {
                fprintf(stderr, "SCALE SELF-TEST FAIL at r=%d b=%d\n", r, b);
                return 1;
            }
        }
    }
    free(sc); free(col); free(w2_s); free(w2_q);
    printf("pack_nemo5_experts self-test OK (768x4096 = 3,145,728 nibbles + 98,304 scales bit-exact!)\n");
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--self-test") == 0) {
        return run_self_test();
    }
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <raw_dir> <nemo5_exp_map.bin> <out_nemo5_experts.bin> [threads]\n", argv[0]);
        return 1;
    }
    const char *raw_dir = argv[1];
    const char *map_path = argv[2];
    const char *out_path = argv[3];
    int nt = (argc >= 5) ? atoi(argv[4]) : 8;
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;

    FILE *mf = fopen(map_path, "rb");
    if (!mf) { perror("open map"); return 1; }
    char magic[8];
    uint32_t hdr[3];
    if (fread(magic, 1, 8, mf) != 8 || memcmp(magic, "N5EXMAP1", 8) != 0 || fread(hdr, 4, 3, mf) != 3) {
        fprintf(stderr, "Invalid map file\n"); return 1;
    }
    uint32_t n_moe = hdr[0], n_exp = hdr[1], n_shards = hdr[2];
    int total_exp = (int)(n_moe * n_exp);
    char shard_paths[16][512];
    for (uint32_t i = 0; i < n_shards; i++) {
        uint16_t sl = 0;
        char sn[256];
        if (fread(&sl, 2, 1, mf) != 1 || sl >= sizeof(sn) || fread(sn, 1, sl, mf) != sl) return 1;
        sn[sl] = 0;
        snprintf(shard_paths[i], sizeof(shard_paths[i]), "%s/%s", raw_dir, sn);
    }
    exp_desc_t *descs = (exp_desc_t *)malloc((size_t)total_exp * sizeof(exp_desc_t));
    for (int i = 0; i < total_exp; i++) {
        if (fread(&descs[i].s_w1, 4, 4, mf) != 4 || fread(&descs[i].o_w1, 8, 4, mf) != 4) {
            fprintf(stderr, "Truncated map at %d\n", i); return 1;
        }
    }
    fclose(mf);

    uint64_t total_out = (uint64_t)total_exp * (uint64_t)N5_EXP_STRIDE;
    printf("[experts] Packing %d x %u B = %.3f GiB using %d threads...\n",
           total_exp, N5_EXP_STRIDE, total_out / (1024.0 * 1024.0 * 1024.0), nt);
    fflush(stdout);

#ifdef _WIN32
    HANDLE shard_h[16];
    for (uint32_t i = 0; i < n_shards; i++) {
        shard_h[i] = CreateFileA(shard_paths[i], GENERIC_READ, FILE_SHARE_READ, NULL,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, NULL);
        if (shard_h[i] == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "Failed to open shard %s\n", shard_paths[i]); return 1;
        }
    }
    HANDLE out_h = CreateFileA(out_path, GENERIC_READ | GENERIC_WRITE, 0, NULL,
                               CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (out_h == INVALID_HANDLE_VALUE) { fprintf(stderr, "Failed to create %s\n", out_path); return 1; }
    LARGE_INTEGER li; li.QuadPart = (LONGLONG)total_out;
    SetFilePointerEx(out_h, li, NULL, FILE_BEGIN);
    SetEndOfFile(out_h);
    volatile LONG progress = 0, err_flag = 0;
    worker_ctx_t ctxs[16];
    HANDLE ths[16];
    time_t t0 = time(NULL);
    for (int t = 0; t < nt; t++) {
        ctxs[t].tid = t; ctxs[t].nt = nt; ctxs[t].total_exp = total_exp;
        ctxs[t].descs = descs; ctxs[t].out_h = out_h;
        ctxs[t].progress = &progress; ctxs[t].err_flag = &err_flag;
        memcpy(ctxs[t].shard_paths, shard_paths, sizeof(shard_paths));
        memcpy(ctxs[t].shard_h, shard_h, sizeof(shard_h));
        ths[t] = CreateThread(NULL, 0, worker_fn, &ctxs[t], 0, NULL);
    }
    WaitForMultipleObjects((DWORD)nt, ths, TRUE, INFINITE);
    for (int t = 0; t < nt; t++) CloseHandle(ths[t]);
    CloseHandle(out_h);
    for (uint32_t i = 0; i < n_shards; i++) CloseHandle(shard_h[i]);
    free(descs);
    printf("[experts] Done in %lds (err=%ld)\n", (long)(time(NULL) - t0), (long)err_flag);
    return err_flag ? 1 : 0;
#else
    int shard_fd[16];
    for (uint32_t i = 0; i < n_shards; i++) {
        shard_fd[i] = open(shard_paths[i], O_RDONLY);
        if (shard_fd[i] < 0) { perror(shard_paths[i]); return 1; }
    }
    int out_fd = open(out_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) { perror(out_path); return 1; }
    if (ftruncate(out_fd, (off_t)total_out) != 0) perror("ftruncate");
    int progress = 0, err_flag = 0;
    worker_ctx_t ctxs[16];
    pthread_t ths[16];
    time_t t0 = time(NULL);
    for (int t = 0; t < nt; t++) {
        ctxs[t].tid = t; ctxs[t].nt = nt; ctxs[t].total_exp = total_exp;
        ctxs[t].descs = descs; ctxs[t].out_fd = out_fd;
        ctxs[t].progress = &progress; ctxs[t].err_flag = &err_flag;
        memcpy(ctxs[t].shard_paths, shard_paths, sizeof(shard_paths));
        memcpy(ctxs[t].shard_fd, shard_fd, sizeof(shard_fd));
        pthread_create(&ths[t], NULL, worker_fn, &ctxs[t]);
    }
    for (int t = 0; t < nt; t++) pthread_join(ths[t], NULL);
    close(out_fd);
    for (uint32_t i = 0; i < n_shards; i++) close(shard_fd[i]);
    free(descs);
    printf("[experts] Done in %lds (err=%d)\n", (long)(time(NULL) - t0), err_flag);
    return err_flag ? 1 : 0;
#endif
}
