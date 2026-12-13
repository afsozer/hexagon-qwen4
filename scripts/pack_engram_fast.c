/*
 * Fast zero-dependency C interleaver for qwen4_engram.bin (128 shards x 1,250,028 rows x 80 B).
 * Originally contributed by @mingyeye in zenodante/hexagon-qwen4-v75 (MIT License).
 *
 * Reads a TSV manifest on stdin (one line per shard):
 *   <w_path>\t<w_off>\t<s_path>\t<s_off>\t<b_path>\t<b_off>
 * Writes interleaved [64B w | 8B s | 8B b] rows to argv[1].
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define ROWS_PER_SHARD 1250028ULL
#define W_BYTES (ROWS_PER_SHARD * 64ULL)
#define S_BYTES (ROWS_PER_SHARD * 8ULL)
#define B_BYTES (ROWS_PER_SHARD * 8ULL)
#define OUT_BYTES (ROWS_PER_SHARD * 80ULL)

static int pread_all(int fd, void *buf, size_t n, off_t off) {
    uint8_t *p = (uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, off + (off_t)done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < n) {
        ssize_t r = write(fd, p + done, n - done);
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int read_file_slice(const char *path, off_t off, void *buf, size_t n) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    int rc = pread_all(fd, buf, n, off);
    close(fd);
    return rc;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <out_qwen4_engram.bin> < manifest.tsv\n", argv[0]);
        return 1;
    }
    int out_fd = open(argv[1], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (out_fd < 0) { perror(argv[1]); return 1; }

    uint8_t *w = (uint8_t *)malloc(W_BYTES);
    uint8_t *s = (uint8_t *)malloc(S_BYTES);
    uint8_t *b = (uint8_t *)malloc(B_BYTES);
    uint8_t *out = (uint8_t *)malloc(OUT_BYTES);
    if (!w || !s || !b || !out) {
        fprintf(stderr, "OOM allocating shard buffers\n");
        return 1;
    }

    char line[4096];
    int shard = 0;
    double t0 = now_s();
    while (fgets(line, sizeof(line), stdin)) {
        char wp[1024], sp[1024], bp[1024];
        unsigned long long wo, so, bo;
        if (sscanf(line, "%1023[^\t]\t%llu\t%1023[^\t]\t%llu\t%1023[^\t]\t%llu",
                   wp, &wo, sp, &so, bp, &bo) != 6) {
            fprintf(stderr, "Bad manifest line %d: %s\n", shard, line);
            return 1;
        }
        if (read_file_slice(wp, (off_t)wo, w, W_BYTES) != 0 ||
            read_file_slice(sp, (off_t)so, s, S_BYTES) != 0 ||
            read_file_slice(bp, (off_t)bo, b, B_BYTES) != 0) {
            fprintf(stderr, "Read failed on shard %d\n", shard);
            return 1;
        }
        for (uint64_t r = 0; r < ROWS_PER_SHARD; r++) {
            uint8_t *dst = out + r * 80ULL;
            memcpy(dst,      w + r * 64ULL, 64);
            memcpy(dst + 64, s + r * 8ULL,  8);
            memcpy(dst + 72, b + r * 8ULL,  8);
        }
        if (write_all(out_fd, out, OUT_BYTES) != 0) {
            perror("write");
            return 1;
        }
        shard++;
        if (shard == 1 || (shard % 16) == 0) {
            printf("  [engram-c] shard %d/128 (%.1fs)\n", shard, now_s() - t0);
            fflush(stdout);
        }
    }
    close(out_fd);
    free(w); free(s); free(b); free(out);
    if (shard != 128) {
        fprintf(stderr, "Expected 128 shards, got %d\n", shard);
        return 1;
    }
    printf("[engram-c] Done 128 shards (%.3f GB) in %.1fs\n",
           (double)(128ULL * OUT_BYTES) / 1e9, now_s() - t0);
    return 0;
}
