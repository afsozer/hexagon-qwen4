#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Benchmark UFS 4.0 random 1.5 MB expert reads (O_DIRECT & cached-bypassed pread) */
static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    int fd;
    size_t file_size;
    size_t chunk;
    int count;
    int tid;
    uint64_t bytes_read;
} worker_t;

static void *read_worker(void *arg) {
    worker_t *w = (worker_t *)arg;
    void *buf = NULL;
    if (posix_memalign(&buf, 4096, w->chunk) != 0) return NULL;
    uint64_t seed = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(w->tid + 1) * 1315423911ULL;
    size_t nblocks = w->file_size / w->chunk;
    uint64_t tot = 0;
    for (int i = 0; i < w->count; i++) {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        off_t off = (off_t)((seed % nblocks) * w->chunk);
        ssize_t r = pread(w->fd, buf, w->chunk, off);
        if (r > 0) tot += (uint64_t)r;
    }
    w->bytes_read = tot;
    free(buf);
    return NULL;
}

static void run_bench(const char *path, int use_direct, size_t chunk, int nthreads, int per_thread) {
    int flags = O_RDONLY | (use_direct ? O_DIRECT : 0);
    int fd = open(path, flags);
    if (fd < 0) {
        printf("  open(%s, direct=%d) failed: %s\n", path, use_direct, strerror(errno));
        return;
    }
    off_t fsz = lseek(fd, 0, SEEK_END);
    if (!use_direct) {
        posix_fadvise(fd, 0, fsz, POSIX_FADV_DONTNEED);
    }
    pthread_t th[16];
    worker_t w[16];
    double t0 = now_s();
    for (int i = 0; i < nthreads; i++) {
        w[i] = (worker_t){ fd, (size_t)fsz, chunk, per_thread, i, 0 };
        pthread_create(&th[i], NULL, read_worker, &w[i]);
    }
    uint64_t total = 0;
    for (int i = 0; i < nthreads; i++) {
        pthread_join(th[i], NULL);
        total += w[i].bytes_read;
    }
    double dt = now_s() - t0;
    close(fd);
    printf("  direct=%d chunk=%4zuKB threads=%d reads=%3d -> %.1f MB in %.3fs = %.0f MB/s (%.2f ms/expert)\n",
           use_direct, chunk / 1024, nthreads, nthreads * per_thread,
           total / 1e6, dt, (total / 1e6) / dt,
           (dt * 1000.0) / (nthreads * per_thread));
}

int main(void) {
    const char *path = "/data/local/tmp/ufs_bench.bin";
    const size_t FILE_MB = 512;
    const size_t FILE_SZ = FILE_MB * 1024 * 1024;
    printf("Creating %zu MB test file on UFS...\n", FILE_MB);
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { perror("create"); return 1; }
    size_t blk = 4 * 1024 * 1024;
    uint8_t *buf = malloc(blk);
    for (size_t i = 0; i < blk; i++) buf[i] = (uint8_t)(i * 31 + 7);
    double tw0 = now_s();
    for (size_t off = 0; off < FILE_SZ; off += blk) {
        buf[0] = (uint8_t)(off >> 22);
        if (write(fd, buf, blk) != (ssize_t)blk) { perror("write"); return 1; }
    }
    fsync(fd);
    posix_fadvise(fd, 0, FILE_SZ, POSIX_FADV_DONTNEED);
    close(fd);
    free(buf);
    printf("Write+fsync %zu MB in %.2fs (%.0f MB/s)\n\n", FILE_MB, now_s() - tw0, FILE_MB / (now_s() - tw0));

    printf("=== UFS 4.0 RANDOM EXPERT (1536 KB) READS ===\n");
    run_bench(path, 1, 1536 * 1024, 1, 64);
    run_bench(path, 1, 1536 * 1024, 4, 32);
    run_bench(path, 1, 1536 * 1024, 8, 16);
    run_bench(path, 0, 1536 * 1024, 8, 16);

    printf("\n=== UFS 4.0 RANDOM ENGRAM (4 KB) READS ===\n");
    run_bench(path, 1, 4096, 1, 2000);
    run_bench(path, 1, 4096, 8, 500);

    unlink(path);
    return 0;
}
