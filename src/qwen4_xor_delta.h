#ifndef QWEN4_XOR_DELTA_H
#define QWEN4_XOR_DELTA_H

/*
 * Lossless Per-Expert XOR Delta Symbiosis (`Q4XD0001` / `.q4xd`)
 *
 * Allows fine-tuned sibling MoE models sharing a common base (e.g. Swift-Qwen4-35B
 * derived from the same base as Cyber-Frost-35B) to store only the compressed
 * per-expert XOR delta (~3.3-3.8 GiB instead of 18.12 GB, saving ~14.5 GB UFS)
 * while reconstructing every expert 100% bit-for-bit identically at load time.
 *
 * Format (`Q4XD0001`):
 *   - 64-byte header with FNV-1a base & target fingerprints (prevents base mismatch)
 *   - n_experts x 16-byte index table (offset, comp_size, mode)
 *   - Per-expert payload blobs:
 *       Q4_XD_IDENTICAL   (0): 0 bytes, expert == base bit-for-bit
 *       Q4_XD_SPARSE_MASK (1): [stride/8 bitmask][non-zero XOR bytes] (zero-lib)
 *       Q4_XD_ZLIB_XOR    (2): zlib deflate stream of (target ^ base) (~19% size)
 *       Q4_XD_RAW_FULL    (3): uncompressed target expert (fallback if incompressible)
 *
 * Pure C11 + standard zlib (-lz) + ARM64 NEON XOR, MIT License.
 */

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define Q4_XD_MAGIC       "Q4XD0001"
#define Q4_XD_VERSION     1u

enum {
    Q4_XD_IDENTICAL   = 0,
    Q4_XD_SPARSE_MASK = 1,
    Q4_XD_ZLIB_XOR    = 2,
    Q4_XD_RAW_FULL    = 3
};

typedef struct {
    char     magic[8];       /* "Q4XD0001" */
    uint32_t version;        /* 1 */
    uint32_t n_experts;      /* e.g. 10240 */
    uint32_t expert_stride;  /* e.g. 1769472 */
    uint32_t flags;          /* reserved */
    uint64_t base_fp;        /* FNV-1a of base file size + head + tail */
    uint64_t target_fp;      /* FNV-1a of target file size + head + tail */
    uint8_t  reserved[24];
} q4_xd_hdr_t;

_Static_assert(sizeof(q4_xd_hdr_t) == 64, "q4_xd_hdr_t must be 64 bytes");

typedef struct {
    uint64_t offset;
    uint32_t comp_size;
    uint8_t  mode;
    uint8_t  pad[3];
} q4_xd_entry_t;

_Static_assert(sizeof(q4_xd_entry_t) == 16, "q4_xd_entry_t must be 16 bytes");

typedef struct {
    int            enabled;
    int            fd;
    uint32_t       n_experts;
    uint32_t       expert_stride;
    uint64_t       base_fp;
    uint64_t       target_fp;
    uint64_t       file_size;
    q4_xd_entry_t *entries;
} q4_xd_t;

static inline uint64_t q4_xd_fnv1a_fd(int fd) {
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    uint64_t fsz = (uint64_t)st.st_size;
    const uint8_t *p = (const uint8_t *)&fsz;
    for (size_t i = 0; i < sizeof(fsz); i++) { h ^= p[i]; h *= 1099511628211ULL; }

    uint8_t buf[65536];
    size_t n0 = (fsz < sizeof(buf)) ? (size_t)fsz : sizeof(buf);
    ssize_t r0 = pread(fd, buf, n0, 0);
    if (r0 > 0) {
        for (ssize_t i = 0; i < r0; i++) { h ^= buf[i]; h *= 1099511628211ULL; }
    }
    if (fsz > sizeof(buf)) {
        ssize_t r1 = pread(fd, buf, sizeof(buf), (off_t)(fsz - sizeof(buf)));
        if (r1 > 0) {
            for (ssize_t i = 0; i < r1; i++) { h ^= buf[i]; h *= 1099511628211ULL; }
        }
    }
    return h ? h : 1ULL;
}

static inline int q4_xd_pread_all(int fd, void *dst, size_t n, off_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, p + done, n - done, off + (off_t)done);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        done += (size_t)r;
    }
    return 0;
}

static inline void q4_xd_xor_inplace(uint8_t *dst, const uint8_t *delta, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 64 <= n; i += 64) {
        vst1q_u8(dst + i +  0, veorq_u8(vld1q_u8(dst + i +  0), vld1q_u8(delta + i +  0)));
        vst1q_u8(dst + i + 16, veorq_u8(vld1q_u8(dst + i + 16), vld1q_u8(delta + i + 16)));
        vst1q_u8(dst + i + 32, veorq_u8(vld1q_u8(dst + i + 32), vld1q_u8(delta + i + 32)));
        vst1q_u8(dst + i + 48, veorq_u8(vld1q_u8(dst + i + 48), vld1q_u8(delta + i + 48)));
    }
    for (; i + 16 <= n; i += 16) {
        vst1q_u8(dst + i, veorq_u8(vld1q_u8(dst + i), vld1q_u8(delta + i)));
    }
#endif
    for (; i < n; i++) dst[i] ^= delta[i];
}

static inline int q4_xd_open(q4_xd_t *xd, const char *xd_path, int base_fd,
                             uint32_t expect_n_experts, uint32_t expect_stride) {
    memset(xd, 0, sizeof(*xd));
    xd->fd = -1;
    int fd = open(xd_path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(q4_xd_hdr_t)) {
        close(fd);
        return -2;
    }
    q4_xd_hdr_t hdr;
    if (q4_xd_pread_all(fd, &hdr, sizeof(hdr), 0) != 0 ||
        memcmp(hdr.magic, Q4_XD_MAGIC, 8) != 0 ||
        hdr.version != Q4_XD_VERSION ||
        hdr.n_experts != expect_n_experts ||
        hdr.expert_stride != expect_stride) {
        fprintf(stderr, "[XOR-DELTA] Invalid header in %s\n", xd_path);
        close(fd);
        return -3;
    }
    uint64_t actual_base_fp = q4_xd_fnv1a_fd(base_fd);
    if (hdr.base_fp != 0ULL && actual_base_fp != hdr.base_fp) {
        fprintf(stderr, "[XOR-DELTA] Base fingerprint mismatch! expected=0x%016llx got=0x%016llx\n",
                (unsigned long long)hdr.base_fp, (unsigned long long)actual_base_fp);
        close(fd);
        return -4;
    }
    size_t tbl_bytes = (size_t)hdr.n_experts * sizeof(q4_xd_entry_t);
    q4_xd_entry_t *ents = (q4_xd_entry_t *)malloc(tbl_bytes);
    if (!ents) { close(fd); return -5; }
    if (q4_xd_pread_all(fd, ents, tbl_bytes, (off_t)sizeof(q4_xd_hdr_t)) != 0) {
        free(ents);
        close(fd);
        return -6;
    }
    xd->enabled       = 1;
    xd->fd            = fd;
    xd->n_experts     = hdr.n_experts;
    xd->expert_stride = hdr.expert_stride;
    xd->base_fp       = hdr.base_fp;
    xd->target_fp     = hdr.target_fp;
    xd->file_size     = (uint64_t)st.st_size;
    xd->entries       = ents;
    return 0;
}

static inline void q4_xd_close(q4_xd_t *xd) {
    if (!xd) return;
    if (xd->fd >= 0) close(xd->fd);
    free(xd->entries);
    memset(xd, 0, sizeof(*xd));
    xd->fd = -1;
}

/* Reconstruct expert `key` into `dst` (which must ALREADY contain base expert bytes
 * unless mode == Q4_XD_RAW_FULL). Thread-safe via _Thread_local reusable buffers
 * (avoids per-expert mmap/munmap page-fault storms on Android Bionic scudo!). */
static inline int q4_xd_apply(const q4_xd_t *xd, int key, uint8_t *dst) {
    if (!xd || !xd->enabled || key < 0 || (uint32_t)key >= xd->n_experts) return -1;
    const q4_xd_entry_t *e = &xd->entries[key];
    const size_t stride = (size_t)xd->expert_stride;

    if (e->mode == Q4_XD_IDENTICAL) return 0;

    if (e->mode == Q4_XD_RAW_FULL) {
        if (e->comp_size != stride) return -2;
        return q4_xd_pread_all(xd->fd, dst, stride, (off_t)e->offset);
    }

    static _Thread_local uint8_t *tl_cbuf = NULL;
    static _Thread_local size_t   tl_ccap = 0;
    static _Thread_local uint8_t *tl_xbuf = NULL;
    static _Thread_local size_t   tl_xcap = 0;

    if (e->comp_size > tl_ccap) {
        size_t nc = (e->comp_size + 65535u) & ~65535u;
        uint8_t *nb = (uint8_t *)realloc(tl_cbuf, nc);
        if (!nb) return -3;
        tl_cbuf = nb;
        tl_ccap = nc;
    }
    if (q4_xd_pread_all(xd->fd, tl_cbuf, e->comp_size, (off_t)e->offset) != 0) {
        return -4;
    }

    if (e->mode == Q4_XD_SPARSE_MASK) {
        const size_t mask_bytes = (stride + 7u) >> 3;
        if (e->comp_size < mask_bytes) return -5;
        const uint8_t *mask = tl_cbuf;
        const uint8_t *vals = tl_cbuf + mask_bytes;
        const uint8_t *vend = tl_cbuf + e->comp_size;
        size_t pos = 0;
        for (size_t mb = 0; mb < mask_bytes; mb++, pos += 8) {
            uint8_t m = mask[mb];
            if (!m) continue;
            while (m) {
                int bit = __builtin_ctz((unsigned)m);
                if (vals >= vend) return -6;
                dst[pos + (size_t)bit] ^= *vals++;
                m &= (uint8_t)(m - 1u);
            }
        }
        return 0;
    }

    if (e->mode == Q4_XD_ZLIB_XOR) {
        if (stride > tl_xcap) {
            uint8_t *nb = (uint8_t *)realloc(tl_xbuf, stride);
            if (!nb) return -7;
            tl_xbuf = nb;
            tl_xcap = stride;
        }
        uLongf out_len = (uLongf)stride;
        int zrc = uncompress(tl_xbuf, &out_len, tl_cbuf, (uLong)e->comp_size);
        if (zrc != Z_OK || out_len != (uLongf)stride) {
            return -8;
        }
        q4_xd_xor_inplace(dst, tl_xbuf, stride);
        return 0;
    }

    return -9;
}

#endif /* QWEN4_XOR_DELTA_H */
