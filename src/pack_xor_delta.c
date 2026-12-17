/*
 * pack_xor_delta.c — Multi-threaded lossless Q4XD0001 per-expert XOR delta packer.
 *
 * Packs a sibling MoE `target_experts.bin` (e.g. Swift-Qwen4-35B) as a compressed
 * per-expert XOR delta against `base_experts.bin` (e.g. Cyber-Frost-35B).
 * Compiles natively on both macOS and Android (zero external deps beyond -lz -lpthread)
 * so packing runs directly on-device at UFS 4.0 speed (~15-20s for 18.1 GB!).
 *
 * Usage:
 *   pack_xor_delta <base_experts.bin> <target_experts.bin> <out.q4xd> [level=3] [threads=8] [--verify]
 *
 * MIT License.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
#include <zlib.h>

#include "qwen4_xor_delta.h"

#define DEFAULT_STRIDE 1769472u /* 3 * (512*1024 + 512*32*2*2) = Q4_EXPERT_STRIDE */

static double now_s(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec + (double)tv.tv_usec * 1e-6;
}

typedef struct {
    int            base_fd;
    int            tgt_fd;
    int            out_fd;
    uint32_t       n_experts;
    uint32_t       stride;
    int            level;
    int            use_sparse;
    int            verify;
    atomic_uint    next_k;
    atomic_uint    done_k;
    atomic_ulong   total_comp;
    atomic_uint    cnt_ident;
    atomic_uint    cnt_sparse;
    atomic_uint    cnt_zlib;
    atomic_uint    cnt_raw;
    atomic_int     err;
    pthread_mutex_t wr_mu;
    uint64_t       wr_off;
    q4_xd_entry_t *entries;
} pack_ctx_t;

static void *pack_worker(void *arg) {
    pack_ctx_t *c = (pack_ctx_t *)arg;
    const size_t stride = c->stride;
    const size_t zbound = (size_t)compressBound((uLong)stride);
    uint8_t *base_buf = (uint8_t *)malloc(stride);
    uint8_t *tgt_buf  = (uint8_t *)malloc(stride);
    uint8_t *xor_buf  = (uint8_t *)malloc(stride);
    uint8_t *comp_buf = (uint8_t *)malloc(zbound);
    uint8_t *ver_buf  = c->verify ? (uint8_t *)malloc(stride) : NULL;
    if (!base_buf || !tgt_buf || !xor_buf || !comp_buf || (c->verify && !ver_buf)) {
        atomic_store(&c->err, 1);
        goto out;
    }

    for (;;) {
        if (atomic_load(&c->err)) break;
        uint32_t k = atomic_fetch_add(&c->next_k, 1u);
        if (k >= c->n_experts) break;

        off_t off = (off_t)k * (off_t)stride;
        if (q4_xd_pread_all(c->base_fd, base_buf, stride, off) != 0 ||
            q4_xd_pread_all(c->tgt_fd,  tgt_buf,  stride, off) != 0) {
            fprintf(stderr, "FATAL: pread failed at expert %u (errno=%d)\n", k, errno);
            atomic_store(&c->err, 2);
            break;
        }

        size_t nz = 0;
        for (size_t i = 0; i < stride; i++) {
            uint8_t v = base_buf[i] ^ tgt_buf[i];
            xor_buf[i] = v;
            nz += (v != 0u);
        }

        uint8_t  mode = Q4_XD_RAW_FULL;
        const uint8_t *payload = tgt_buf;
        uint32_t plen = (uint32_t)stride;

        if (nz == 0) {
            mode = Q4_XD_IDENTICAL;
            payload = NULL;
            plen = 0;
            atomic_fetch_add(&c->cnt_ident, 1u);
        } else if (c->use_sparse) {
            size_t mask_bytes = (stride + 7u) >> 3;
            size_t sparse_sz = mask_bytes + nz;
            if (sparse_sz < (stride * 95u) / 100u) {
                memset(comp_buf, 0, mask_bytes);
                uint8_t *vp = comp_buf + mask_bytes;
                for (size_t i = 0; i < stride; i++) {
                    if (xor_buf[i]) {
                        comp_buf[i >> 3] |= (uint8_t)(1u << (i & 7u));
                        *vp++ = xor_buf[i];
                    }
                }
                mode = Q4_XD_SPARSE_MASK;
                payload = comp_buf;
                plen = (uint32_t)sparse_sz;
                atomic_fetch_add(&c->cnt_sparse, 1u);
            } else {
                atomic_fetch_add(&c->cnt_raw, 1u);
            }
        } else {
            uLongf clen = (uLongf)zbound;
            int zrc = compress2(comp_buf, &clen, xor_buf, (uLong)stride, c->level);
            if (zrc == Z_OK && clen < (uLongf)((stride * 95u) / 100u)) {
                mode = Q4_XD_ZLIB_XOR;
                payload = comp_buf;
                plen = (uint32_t)clen;
                atomic_fetch_add(&c->cnt_zlib, 1u);
            } else {
                atomic_fetch_add(&c->cnt_raw, 1u);
            }
        }

        if (c->verify && mode == Q4_XD_ZLIB_XOR) {
            uLongf vlen = (uLongf)stride;
            int zrc = uncompress(ver_buf, &vlen, payload, (uLong)plen);
            if (zrc != Z_OK || vlen != (uLongf)stride) {
                fprintf(stderr, "FATAL: verify uncompress failed at expert %u\n", k);
                atomic_store(&c->err, 3);
                break;
            }
            q4_xd_xor_inplace(ver_buf, base_buf, stride);
            if (memcmp(ver_buf, tgt_buf, stride) != 0) {
                fprintf(stderr, "FATAL: verify bit-mismatch at expert %u!\n", k);
                atomic_store(&c->err, 4);
                break;
            }
        }

        uint64_t my_off = 0;
        pthread_mutex_lock(&c->wr_mu);
        my_off = c->wr_off;
        c->wr_off += (uint64_t)plen;
        c->entries[k].offset    = my_off;
        c->entries[k].comp_size = plen;
        c->entries[k].mode      = mode;
        c->entries[k].pad[0] = c->entries[k].pad[1] = c->entries[k].pad[2] = 0;
        pthread_mutex_unlock(&c->wr_mu);

        if (plen > 0) {
            size_t wd = 0;
            while (wd < plen) {
                ssize_t w = pwrite(c->out_fd, payload + wd, plen - wd, (off_t)(my_off + wd));
                if (w <= 0) {
                    if (w < 0 && errno == EINTR) continue;
                    fprintf(stderr, "FATAL: pwrite failed at expert %u (errno=%d)\n", k, errno);
                    atomic_store(&c->err, 5);
                    break;
                }
                wd += (size_t)w;
            }
        }

        atomic_fetch_add(&c->total_comp, (unsigned long)plen);
        uint32_t done = atomic_fetch_add(&c->done_k, 1u) + 1u;
        if ((done % 512u) == 0u || done == c->n_experts) {
            double pct = 100.0 * (double)done / (double)c->n_experts;
            double cur_gb = (double)atomic_load(&c->total_comp) / (1024.0 * 1024.0 * 1024.0);
            double raw_gb = (double)done * (double)stride / (1024.0 * 1024.0 * 1024.0);
            fprintf(stderr, "  [pack_xor_delta] %5u/%u (%5.1f%%) | %.2f GiB / %.2f GiB (%.1f%%)\n",
                    done, c->n_experts, pct, cur_gb, raw_gb,
                    raw_gb > 0.0 ? (100.0 * cur_gb / raw_gb) : 0.0);
        }
    }

out:
    free(base_buf); free(tgt_buf); free(xor_buf); free(comp_buf); free(ver_buf);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <base_experts.bin> <target_experts.bin> <out.q4xd> [level=3|sparse] [threads=8] [--verify]\n", argv[0]);
        return 1;
    }
    const char *base_path = argv[1];
    const char *tgt_path  = argv[2];
    const char *out_path  = argv[3];
    int level = 3;
    int use_sparse = 0;
    int nthreads = 8;
    int verify = 0;
    for (int i = 4; i < argc; i++) {
        if (strcmp(argv[i], "--verify") == 0) verify = 1;
        else if (strcmp(argv[i], "sparse") == 0) use_sparse = 1;
        else if (i == 4) level = atoi(argv[i]);
        else if (i == 5) nthreads = atoi(argv[i]);
    }
    if (nthreads < 1) nthreads = 1;
    if (nthreads > 16) nthreads = 16;

    int bfd = open(base_path, O_RDONLY);
    if (bfd < 0) { perror("open base"); return 2; }
    int tfd = open(tgt_path, O_RDONLY);
    if (tfd < 0) { perror("open target"); close(bfd); return 2; }

    struct stat bst, tst;
    if (fstat(bfd, &bst) != 0 || fstat(tfd, &tst) != 0) { perror("fstat"); return 3; }
    if (bst.st_size != tst.st_size || (bst.st_size % DEFAULT_STRIDE) != 0) {
        fprintf(stderr, "Size mismatch or non-multiple of stride: base=%lld tgt=%lld stride=%u\n",
                (long long)bst.st_size, (long long)tst.st_size, DEFAULT_STRIDE);
        return 4;
    }
    uint32_t n_experts = (uint32_t)(bst.st_size / DEFAULT_STRIDE);

    char tmp_path[1024];
    snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", out_path, (int)getpid());
    int ofd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) { perror("open out"); return 5; }

    double t0 = now_s();
    uint64_t base_fp = q4_xd_fnv1a_fd(bfd);
    uint64_t tgt_fp  = q4_xd_fnv1a_fd(tfd);
    size_t hdr_and_tbl = sizeof(q4_xd_hdr_t) + (size_t)n_experts * sizeof(q4_xd_entry_t);

    q4_xd_entry_t *entries = (q4_xd_entry_t *)calloc(n_experts, sizeof(q4_xd_entry_t));
    if (!entries) return 6;

    pack_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.base_fd    = bfd;
    ctx.tgt_fd     = tfd;
    ctx.out_fd     = ofd;
    ctx.n_experts  = n_experts;
    ctx.stride     = DEFAULT_STRIDE;
    ctx.level      = level;
    ctx.use_sparse = use_sparse;
    ctx.verify     = verify;
    ctx.wr_off     = (uint64_t)hdr_and_tbl;
    ctx.entries    = entries;
    pthread_mutex_init(&ctx.wr_mu, NULL);

    fprintf(stderr, "[pack_xor_delta] Packing %u experts (%.2f GiB) using %s (threads=%d, verify=%d)...\n",
            n_experts, (double)bst.st_size / (1024.0 * 1024.0 * 1024.0),
            use_sparse ? "SPARSE_MASK" : "ZLIB_XOR", nthreads, verify);

    pthread_t th[16];
    for (int t = 0; t < nthreads; t++) pthread_create(&th[t], NULL, pack_worker, &ctx);
    for (int t = 0; t < nthreads; t++) pthread_join(th[t], NULL);
    pthread_mutex_destroy(&ctx.wr_mu);

    if (atomic_load(&ctx.err)) {
        unlink(tmp_path);
        return 7;
    }

    q4_xd_hdr_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, Q4_XD_MAGIC, 8);
    hdr.version       = Q4_XD_VERSION;
    hdr.n_experts     = n_experts;
    hdr.expert_stride = DEFAULT_STRIDE;
    hdr.base_fp       = base_fp;
    hdr.target_fp     = tgt_fp;

    if (pwrite(ofd, &hdr, sizeof(hdr), 0) != (ssize_t)sizeof(hdr) ||
        pwrite(ofd, entries, (size_t)n_experts * sizeof(q4_xd_entry_t), (off_t)sizeof(hdr)) !=
        (ssize_t)((size_t)n_experts * sizeof(q4_xd_entry_t))) {
        perror("pwrite header/table");
        unlink(tmp_path);
        return 8;
    }
    fsync(ofd);
    close(ofd);
    close(bfd);
    close(tfd);
    free(entries);

    if (rename(tmp_path, out_path) != 0) {
        perror("rename");
        unlink(tmp_path);
        return 9;
    }

    double dt = now_s() - t0;
    double raw_gib = (double)bst.st_size / (1024.0 * 1024.0 * 1024.0);
    double out_gib = (double)ctx.wr_off / (1024.0 * 1024.0 * 1024.0);
    fprintf(stderr, "[pack_xor_delta] DONE in %.2fs: %.2f GiB -> %.2f GiB (%.1f%%, saved %.2f GiB) | ident=%u sparse=%u zlib=%u raw=%u\n",
            dt, raw_gib, out_gib, 100.0 * out_gib / raw_gib, raw_gib - out_gib,
            atomic_load(&ctx.cnt_ident), atomic_load(&ctx.cnt_sparse),
            atomic_load(&ctx.cnt_zlib), atomic_load(&ctx.cnt_raw));
    return 0;
}
