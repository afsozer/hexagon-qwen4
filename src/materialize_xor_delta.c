/*
 * materialize_xor_delta.c — Probe and lossless bit-exact materializer for Q4XD0001 (.q4xd).
 *
 * Reconstructs a standalone flat `qwen4_experts.bin` from `<base_experts.bin> + <swift.q4xd>`
 * so Swift runs with zero runtime zlib/XOR CPU burn, 1x UFS IOPS, and full 3-piece Step-3
 * Gate/Up/Down streaming overlap + Wave-2 NPU `miss_va` offload.
 *
 * Safety & low-RAM design (safe on live 16 GB Android device):
 *   - `--probe <delta.q4xd>`: inspects header, fingerprints, per-mode histogram (IDENTICAL /
 *     SPARSE_MASK / ZLIB_XOR / RAW_FULL), byte totals, and compression ratio without writing.
 *   - Never truncates in-place: refuses if `--out` aliases `--base` or `--delta`, streams into
 *     `<out>.part`, applies `POSIX_FADV_DONTNEED` every 32 experts (< 16 MiB page-cache footprint),
 *     verifies exact size + target FNV-1a fingerprint + spot/full bit-exact read-back parity,
 *     `fsync()`s, and atomically `rename(<out>.part, <out>)`.
 *
 * Build (Android NDK or Linux/WSL):
 *   clang -O3 -Wall -Wextra src/materialize_xor_delta.c -lz -pthread -o materialize_xor_delta
 */
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

#include "qwen4_xor_delta.h"

#define MAT_MAX_THREADS 8

static double mat_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int mat_pwrite_full(int fd, const void *buf, size_t len, off_t off) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < len) {
        ssize_t w = pwrite(fd, p + done, len - done, off + (off_t)done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (w == 0) return -1;
        done += (size_t)w;
    }
    return 0;
}

static const char *mat_mode_name(uint32_t m) {
    switch (m) {
        case Q4_XD_IDENTICAL:   return "IDENTICAL";
        case Q4_XD_SPARSE_MASK: return "SPARSE_MASK";
        case Q4_XD_ZLIB_XOR:    return "ZLIB_XOR";
        case Q4_XD_RAW_FULL:    return "RAW_FULL";
        default:                return "UNKNOWN";
    }
}

static int mat_same_file(const char *p1, const char *p2) {
    struct stat s1, s2;
    if (!p1 || !p2) return 0;
    if (strcmp(p1, p2) == 0) return 1;
    if (stat(p1, &s1) == 0 && stat(p2, &s2) == 0) {
        if (s1.st_dev == s2.st_dev && s1.st_ino == s2.st_ino) return 1;
    }
    return 0;
}

static void mat_fsync_parent_dir(const char *path) {
    if (!path || !path[0]) return;
    char dir_buf[PATH_MAX];
    const char *slash = strrchr(path, '/');
    if (!slash) {
        strcpy(dir_buf, ".");
    } else if (slash == path) {
        strcpy(dir_buf, "/");
    } else {
        size_t dlen = (size_t)(slash - path);
        if (dlen >= sizeof(dir_buf)) return;
        memcpy(dir_buf, path, dlen);
        dir_buf[dlen] = '\0';
    }
    int dfd = open(dir_buf, O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void)fsync(dfd);
        close(dfd);
    }
}

static inline int mat_reconstruct_expert(const q4_xd_t *xd, int base_fd, uint32_t key, uint8_t *dst) {
    if (!xd || !xd->enabled || key >= xd->n_experts) return -1;
    const size_t stride = (size_t)xd->expert_stride;
    if (xd->entries[key].mode != Q4_XD_RAW_FULL) {
        off_t boff = (off_t)key * (off_t)stride;
        if (q4_xd_pread_all(base_fd, dst, stride, boff) != 0) return -2;
    }
    return q4_xd_apply(xd, (int)key, dst);
}

static int run_probe(const char *delta_path) {
    int fd = open(delta_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open delta '%s': %s\n", delta_path, strerror(errno));
        return 1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        perror("fstat delta");
        close(fd);
        return 1;
    }
    q4_xd_hdr_t hdr;
    if (q4_xd_pread_all(fd, &hdr, sizeof(hdr), 0) != 0) {
        fprintf(stderr, "ERROR: failed reading 64B Q4XD header from '%s'\n", delta_path);
        close(fd);
        return 1;
    }
    if (memcmp(hdr.magic, Q4_XD_MAGIC, 8) != 0 || hdr.version != Q4_XD_VERSION) {
        fprintf(stderr, "ERROR: invalid magic/version in '%s' (expected Q4XD0001 v1)\n", delta_path);
        close(fd);
        return 1;
    }
    if (hdr.n_experts == 0 || hdr.expert_stride == 0 ||
        (uint64_t)hdr.n_experts > UINT64_MAX / (uint64_t)hdr.expert_stride) {
        fprintf(stderr, "ERROR: invalid header geometry (n_experts=%u, stride=%u)\n",
                hdr.n_experts, hdr.expert_stride);
        close(fd);
        return 1;
    }

    size_t idx_bytes = (size_t)hdr.n_experts * sizeof(q4_xd_entry_t);
    q4_xd_entry_t *ents = (q4_xd_entry_t *)malloc(idx_bytes);
    if (!ents) {
        fprintf(stderr, "ERROR: OOM allocating index (%zu bytes)\n", idx_bytes);
        close(fd);
        return 1;
    }
    if (q4_xd_pread_all(fd, ents, idx_bytes, (off_t)sizeof(q4_xd_hdr_t)) != 0) {
        fprintf(stderr, "ERROR: truncated index table in '%s'\n", delta_path);
        free(ents);
        close(fd);
        return 1;
    }

    uint64_t mode_cnt[5] = {0};
    uint64_t mode_bytes[5] = {0};
    uint64_t tot_comp = 0;
    uint32_t min_comp = UINT32_MAX, max_comp = 0;
    int bad_entries = 0;

    for (uint32_t i = 0; i < hdr.n_experts; i++) {
        uint32_t m = ents[i].mode;
        uint32_t cb = ents[i].comp_size;
        uint64_t end_off = ents[i].offset + (uint64_t)cb;
        if (end_off < ents[i].offset || end_off > (uint64_t)st.st_size || m > Q4_XD_RAW_FULL) {
            bad_entries++;
            mode_cnt[4]++;
            mode_bytes[4] += cb;
        } else {
            mode_cnt[m]++;
            mode_bytes[m] += cb;
        }
        tot_comp += cb;
        if (cb < min_comp) min_comp = cb;
        if (cb > max_comp) max_comp = cb;
    }

    uint64_t flat_bytes = (uint64_t)hdr.n_experts * (uint64_t)hdr.expert_stride;
    printf("=== Q4XD0001 Probe: %s ===\n", delta_path);
    printf("  File size     : %" PRIu64 " bytes (%.2f GiB)\n",
           (uint64_t)st.st_size, (double)st.st_size / (1024.0 * 1024.0 * 1024.0));
    printf("  n_experts     : %u (%u layers x 256)\n", hdr.n_experts, hdr.n_experts / 256u);
    printf("  expert_stride : %u bytes (%.4f MiB)\n",
           hdr.expert_stride, (double)hdr.expert_stride / (1024.0 * 1024.0));
    printf("  base_fp       : 0x%016" PRIx64 "\n", hdr.base_fp);
    printf("  target_fp     : 0x%016" PRIx64 "\n", hdr.target_fp);
    printf("  flags         : 0x%08x\n", hdr.flags);
    printf("  Flat target   : %" PRIu64 " bytes (%.2f GiB)\n",
           flat_bytes, (double)flat_bytes / (1024.0 * 1024.0 * 1024.0));
    printf("  Payload ratio : %.2f%% of flat (avg %.1f KiB / min %.1f KiB / max %.1f KiB)\n",
           flat_bytes ? (100.0 * (double)tot_comp / (double)flat_bytes) : 0.0,
           (double)tot_comp / ((double)hdr.n_experts * 1024.0),
           min_comp == UINT32_MAX ? 0.0 : (double)min_comp / 1024.0,
           (double)max_comp / 1024.0);
    printf("  Mode breakdown:\n");
    for (uint32_t m = 0; m <= Q4_XD_RAW_FULL; m++) {
        if (mode_cnt[m] == 0) continue;
        printf("    %-14s (%u): %6" PRIu64 " experts (%5.1f%%) | %8.2f MiB\n",
               mat_mode_name(m), m, mode_cnt[m],
               100.0 * (double)mode_cnt[m] / (double)hdr.n_experts,
               (double)mode_bytes[m] / (1024.0 * 1024.0));
    }
    if (bad_entries > 0) {
        printf("    INVALID/OOB       : %d entries!\n", bad_entries);
    }

    free(ents);
    close(fd);
    return bad_entries == 0 ? 0 : 2;
}

typedef struct {
    q4_xd_t *xd;
    int out_fd;
    int base_fd;
    int full_verify;
    uint32_t n_experts;
    uint32_t stride;
    _Atomic uint32_t next_key;
    _Atomic int err_flag;
    _Atomic uint32_t verified_cnt;
} mat_ctx_t;

static void *mat_worker(void *arg) {
    mat_ctx_t *c = (mat_ctx_t *)arg;
    uint8_t *buf = NULL;
    uint8_t *vbuf = NULL;
    size_t alloc_sz = ((size_t)c->stride + 4095u) & ~4095u;
    if (posix_memalign((void **)&buf, 4096, alloc_sz) != 0 || !buf) {
        atomic_store(&c->err_flag, -10);
        return NULL;
    }
    if (posix_memalign((void **)&vbuf, 4096, alloc_sz) != 0 || !vbuf) {
        free(buf);
        atomic_store(&c->err_flag, -10);
        return NULL;
    }

    for (;;) {
        if (atomic_load_explicit(&c->err_flag, memory_order_relaxed) != 0) break;
        uint32_t key = atomic_fetch_add_explicit(&c->next_key, 1u, memory_order_relaxed);
        if (key >= c->n_experts) break;

        int rrc = mat_reconstruct_expert(c->xd, c->base_fd, key, buf);
        if (rrc != 0) {
            fprintf(stderr, "\nERROR: reconstruct failed (rc=%d) at key=%u (L%u E%u)\n",
                    rrc, key, key / 256u, key % 256u);
            atomic_store(&c->err_flag, -1);
            break;
        }

        off_t off = (off_t)key * (off_t)c->stride;
        if (mat_pwrite_full(c->out_fd, buf, c->stride, off) != 0) {
            fprintf(stderr, "\nERROR: pwrite failed at key=%u off=%" PRId64 ": %s\n",
                    key, (int64_t)off, strerror(errno));
            atomic_store(&c->err_flag, -2);
            break;
        }

        /* Always spot-verify every 256th expert (1 per layer), or 100% of experts under --verify */
        if (c->full_verify || (key & 255u) == 0u || key + 1u == c->n_experts) {
            if (q4_xd_pread_all(c->out_fd, vbuf, c->stride, off) != 0 ||
                memcmp(buf, vbuf, c->stride) != 0) {
                fprintf(stderr, "\nERROR: read-back parity mismatch at key=%u!\n", key);
                atomic_store(&c->err_flag, -3);
                break;
            }
            atomic_fetch_add_explicit(&c->verified_cnt, 1u, memory_order_relaxed);
        }

#ifdef POSIX_FADV_DONTNEED
        /* Keep Android/Linux page-cache footprint tiny (< 16 MiB) throughout 17.3 GiB write! */
        if ((key & 31u) == 31u) {
            off_t win_start = (off_t)(key - 31u) * (off_t)c->stride;
            off_t win_len   = (off_t)32u * (off_t)c->stride;
            (void)posix_fadvise(c->out_fd,  win_start, win_len, POSIX_FADV_DONTNEED);
            (void)posix_fadvise(c->base_fd, win_start, win_len, POSIX_FADV_DONTNEED);
        }
#endif

        if ((key & 255u) == 255u || key + 1u == c->n_experts) {
            fprintf(stderr, "\r[materialize] %u / %u experts (%.1f%%)",
                    key + 1u, c->n_experts, 100.0 * (double)(key + 1u) / (double)c->n_experts);
            fflush(stderr);
        }
    }

    free(vbuf);
    free(buf);
    return NULL;
}

static int run_verify_only(const char *base_path, const char *delta_path, const char *out_path, int step) {
    int base_fd = open(base_path, O_RDONLY);
    if (base_fd < 0) { perror("open base"); return 1; }
    int out_fd = open(out_path, O_RDONLY);
    if (out_fd < 0) { perror("open out"); close(base_fd); return 1; }

    struct stat b_st, o_st;
    if (fstat(base_fd, &b_st) != 0 || fstat(out_fd, &o_st) != 0) {
        perror("fstat");
        close(out_fd); close(base_fd);
        return 1;
    }

    int probe_fd = open(delta_path, O_RDONLY);
    if (probe_fd < 0) { perror("open delta"); close(out_fd); close(base_fd); return 1; }
    q4_xd_hdr_t hdr;
    if (q4_xd_pread_all(probe_fd, &hdr, sizeof(hdr), 0) != 0 || memcmp(hdr.magic, Q4_XD_MAGIC, 8) != 0) {
        fprintf(stderr, "ERROR: invalid delta header\n");
        close(probe_fd); close(out_fd); close(base_fd);
        return 1;
    }
    close(probe_fd);

    q4_xd_t xd;
    if (q4_xd_open(&xd, delta_path, base_fd, hdr.n_experts, hdr.expert_stride) != 0) {
        fprintf(stderr, "ERROR: q4_xd_open failed\n");
        close(out_fd); close(base_fd);
        return 1;
    }

    uint64_t expected_sz = (uint64_t)hdr.n_experts * (uint64_t)hdr.expert_stride;
    if ((uint64_t)o_st.st_size != expected_sz) {
        fprintf(stderr, "ERROR: size mismatch on '%s': got %" PRIu64 ", expected %" PRIu64 "\n",
                out_path, (uint64_t)o_st.st_size, expected_sz);
        q4_xd_close(&xd); close(out_fd); close(base_fd);
        return 2;
    }
    if (hdr.target_fp != 0ULL) {
        uint64_t got_fp = q4_xd_fnv1a_fd(out_fd);
        if (got_fp != hdr.target_fp) {
            fprintf(stderr, "ERROR: target_fp mismatch: got 0x%016" PRIx64 ", expected 0x%016" PRIx64 "\n",
                    got_fp, hdr.target_fp);
            q4_xd_close(&xd); close(out_fd); close(base_fd);
            return 2;
        }
    }

    uint8_t *ref = (uint8_t *)malloc(hdr.expert_stride);
    uint8_t *got = (uint8_t *)malloc(hdr.expert_stride);
    if (!ref || !got) {
        free(ref); free(got); q4_xd_close(&xd); close(out_fd); close(base_fd);
        return 1;
    }

    if (step < 1) step = 1;
    uint32_t checked = 0;
    double t0 = mat_now_s();
    for (uint32_t k = 0; k < hdr.n_experts; k += (uint32_t)step) {
        off_t off = (off_t)k * (off_t)hdr.expert_stride;
        if (mat_reconstruct_expert(&xd, base_fd, k, ref) != 0 ||
            q4_xd_pread_all(out_fd, got, hdr.expert_stride, off) != 0 ||
            memcmp(ref, got, hdr.expert_stride) != 0) {
            fprintf(stderr, "FAIL: bit-exact mismatch at expert %u (L%u E%u)\n", k, k / 256u, k % 256u);
            free(ref); free(got); q4_xd_close(&xd); close(out_fd); close(base_fd);
            return 3;
        }
        checked++;
    }
    printf("VERIFY OK: %u / %u experts bit-identical (%.2fs)\n", checked, hdr.n_experts, mat_now_s() - t0);
    free(ref); free(got);
    q4_xd_close(&xd);
    close(out_fd);
    close(base_fd);
    return 0;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage:\n"
        "  %s --probe <swift.q4xd>\n"
        "  %s --base <base_experts.bin> --delta <swift.q4xd> --out <out_experts.bin> [--threads 4] [--verify]\n"
        "  %s --verify-only --base <base_experts.bin> --delta <swift.q4xd> --out <out_experts.bin> [--step 1]\n",
        prog, prog, prog);
}

int main(int argc, char **argv) {
    const char *probe_path = NULL;
    const char *base_path  = NULL;
    const char *delta_path = NULL;
    const char *out_path   = NULL;
    int nthreads    = 4;
    int full_verify = 0;
    int verify_only = 0;
    int verify_step = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--probe") == 0 && i + 1 < argc) {
            probe_path = argv[++i];
        } else if (strcmp(argv[i], "--base") == 0 && i + 1 < argc) {
            base_path = argv[++i];
        } else if (strcmp(argv[i], "--delta") == 0 && i + 1 < argc) {
            delta_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            nthreads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--verify") == 0) {
            full_verify = 1;
        } else if (strcmp(argv[i], "--verify-only") == 0) {
            verify_only = 1;
        } else if (strcmp(argv[i], "--step") == 0 && i + 1 < argc) {
            verify_step = atoi(argv[++i]);
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    if (probe_path) {
        return run_probe(probe_path);
    }
    if (!base_path || !delta_path || !out_path) {
        usage(argv[0]);
        return 1;
    }
    if (verify_only) {
        return run_verify_only(base_path, delta_path, out_path, verify_step);
    }

    if (mat_same_file(out_path, base_path) || mat_same_file(out_path, delta_path)) {
        fprintf(stderr, "ERROR: --out '%s' must NOT alias --base or --delta (in-place overwrite refused)!\n", out_path);
        return 1;
    }
    if (nthreads < 1) nthreads = 1;
    if (nthreads > MAT_MAX_THREADS) nthreads = MAT_MAX_THREADS;

    /* 1. Probe delta header first */
    if (run_probe(delta_path) != 0) return 1;

    int dprobe = open(delta_path, O_RDONLY);
    if (dprobe < 0) { perror("open delta"); return 1; }
    q4_xd_hdr_t hdr;
    if (q4_xd_pread_all(dprobe, &hdr, sizeof(hdr), 0) != 0) {
        close(dprobe);
        return 1;
    }
    close(dprobe);

    int base_fd = open(base_path, O_RDONLY);
    if (base_fd < 0) {
        fprintf(stderr, "ERROR: cannot open base '%s': %s\n", base_path, strerror(errno));
        return 1;
    }

    q4_xd_t xd;
    if (q4_xd_open(&xd, delta_path, base_fd, hdr.n_experts, hdr.expert_stride) != 0) {
        fprintf(stderr, "ERROR: q4_xd_open failed against base '%s'\n", base_path);
        close(base_fd);
        return 1;
    }

    char part_path[PATH_MAX];
    int plen = snprintf(part_path, sizeof(part_path), "%s.part", out_path);
    if (plen <= 0 || (size_t)plen >= sizeof(part_path)) {
        fprintf(stderr, "ERROR: output path too long\n");
        q4_xd_close(&xd);
        close(base_fd);
        return 1;
    }
    if (mat_same_file(part_path, base_path) || mat_same_file(part_path, delta_path)) {
        fprintf(stderr, "ERROR: temp path aliases input\n");
        q4_xd_close(&xd);
        close(base_fd);
        return 1;
    }

    unlink(part_path);
    int out_fd = open(part_path, O_RDWR | O_CREAT | O_EXCL, 0644);
    if (out_fd < 0) {
        fprintf(stderr, "ERROR: cannot create temp output '%s': %s\n", part_path, strerror(errno));
        q4_xd_close(&xd);
        close(base_fd);
        return 1;
    }

    uint64_t total_bytes = (uint64_t)hdr.n_experts * (uint64_t)hdr.expert_stride;
    {
        struct statvfs vfs;
        if (fstatvfs(out_fd, &vfs) == 0) {
            uint64_t bsz = vfs.f_frsize ? (uint64_t)vfs.f_frsize : (uint64_t)vfs.f_bsize;
            uint64_t avail_bytes = (uint64_t)vfs.f_bavail * bsz;
            uint64_t reserve = (total_bytes >= (1ULL << 30)) ? (64ULL << 20) : 0ULL;
            if (avail_bytes < total_bytes + reserve) {
                fprintf(stderr,
                        "ERROR: insufficient free disk space for '%s': need %.2f GiB (+%u MiB reserve), available %.2f GiB\n",
                        out_path,
                        (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
                        (unsigned)(reserve >> 20),
                        (double)avail_bytes / (1024.0 * 1024.0 * 1024.0));
                close(out_fd);
                unlink(part_path);
                q4_xd_close(&xd);
                close(base_fd);
                return 1;
            }
        }
    }
    printf("[materialize] Streaming %u experts (%.2f GiB) -> %s (%d threads, RAM ~%.1f MiB, verify=%s)...\n",
           hdr.n_experts, (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
           part_path, nthreads, (double)(nthreads * 2u * hdr.expert_stride) / (1024.0 * 1024.0),
           full_verify ? "FULL-100%" : "SPOT-1/256");

    mat_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.xd          = &xd;
    ctx.out_fd      = out_fd;
    ctx.base_fd     = base_fd;
    ctx.full_verify = full_verify;
    ctx.n_experts   = hdr.n_experts;
    ctx.stride      = hdr.expert_stride;
    atomic_init(&ctx.next_key, 0u);
    atomic_init(&ctx.err_flag, 0);
    atomic_init(&ctx.verified_cnt, 0u);

    double t0 = mat_now_s();
    pthread_t th[MAT_MAX_THREADS];
    for (int t = 0; t < nthreads; t++) {
        if (pthread_create(&th[t], NULL, mat_worker, &ctx) != 0) {
            atomic_store(&ctx.err_flag, -20);
            nthreads = t;
            break;
        }
    }
    for (int t = 0; t < nthreads; t++) {
        pthread_join(th[t], NULL);
    }
    fprintf(stderr, "\n");

    int err = atomic_load(&ctx.err_flag);
    if (err != 0) {
        fprintf(stderr, "ERROR: materialization aborted (rc=%d), removing '%s'\n", err, part_path);
        close(out_fd);
        unlink(part_path);
        q4_xd_close(&xd);
        close(base_fd);
        return 2;
    }

    struct stat ost;
    if (fstat(out_fd, &ost) != 0 || (uint64_t)ost.st_size != total_bytes) {
        fprintf(stderr, "ERROR: final size mismatch on '%s' (got %" PRIu64 ", expected %" PRIu64 ")\n",
                part_path, (uint64_t)ost.st_size, total_bytes);
        close(out_fd);
        unlink(part_path);
        q4_xd_close(&xd);
        close(base_fd);
        return 3;
    }
    if (hdr.target_fp != 0ULL) {
        uint64_t got_fp = q4_xd_fnv1a_fd(out_fd);
        if (got_fp != hdr.target_fp) {
            fprintf(stderr, "ERROR: final target_fp mismatch on '%s' (got 0x%016" PRIx64 ", expected 0x%016" PRIx64 ")\n",
                    part_path, got_fp, hdr.target_fp);
            close(out_fd);
            unlink(part_path);
            q4_xd_close(&xd);
            close(base_fd);
            return 3;
        }
    }

    if (fsync(out_fd) != 0) {
        perror("fsync part_path");
        close(out_fd);
        unlink(part_path);
        q4_xd_close(&xd);
        close(base_fd);
        return 4;
    }
#ifdef POSIX_FADV_DONTNEED
    (void)posix_fadvise(out_fd,  0, 0, POSIX_FADV_DONTNEED);
    (void)posix_fadvise(base_fd, 0, 0, POSIX_FADV_DONTNEED);
    if (xd.fd >= 0) (void)posix_fadvise(xd.fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    close(out_fd);
    q4_xd_close(&xd);
    close(base_fd);

    if (rename(part_path, out_path) != 0) {
        fprintf(stderr, "ERROR: atomic rename('%s' -> '%s') failed: %s\n",
                part_path, out_path, strerror(errno));
        return 5;
    }
    mat_fsync_parent_dir(out_path);

    double dt = mat_now_s() - t0;
    printf("[materialize] SUCCESS: %s (%" PRIu64 " bytes, %u experts verified bit-exact) in %.1fs (%.0f MB/s)\n",
           out_path, total_bytes, atomic_load(&ctx.verified_cnt), dt,
           (double)total_bytes / (dt * 1024.0 * 1024.0 + 1e-9));
    return 0;
}
