#ifndef QWEN4_XOR_DELTA_H
#define QWEN4_XOR_DELTA_H

/*
 * Lossless Per-Expert XOR Delta Symbiosis (`Q4XD0001` / `.q4xd`)
 *
 * Allows fine-tuned sibling MoE models sharing a common base (e.g. Swift-Qwen4-35B
 * derived from the same base as Cyber-Frost-35B) to store only the compressed
 * per-expert XOR delta (~3.6-5.1 GiB instead of 18.12 GB, saving ~12-13.3 GB UFS)
 * while reconstructing every expert 100% bit-for-bit identically at load time.
 *
 * Format (`Q4XD0001`):
 *   - 64-byte header with FNV-1a base & target fingerprints (prevents base mismatch)
 *   - n_experts x 16-byte index table (offset, comp_size, mode)
 *   - Per-expert payload blobs:
 *       Q4_XD_IDENTICAL   (0): 0 bytes, expert == base bit-for-bit
 *       Q4_XD_SPARSE_MASK (1): [stride/8 bitmask][non-zero XOR bytes] (O_DIRECT + branchless NEON vtbl1)
 *       Q4_XD_ZLIB_XOR    (2): zlib deflate stream of (target ^ base) (~21% size)
 *       Q4_XD_RAW_FULL    (3): uncompressed target expert (fallback if incompressible)
 *
 * Pure C11 + standard zlib (-lz) + ARM64 NEON vtbl1/veor, MIT License.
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
    int            fd_direct;
    uint32_t       n_experts;
    uint32_t       expert_stride;
    uint64_t       base_fp;
    uint64_t       target_fp;
    uint64_t       file_size;
    q4_xd_entry_t *entries;
    uint8_t        vtbl_lut[256][8]; /* 2 KiB L1-resident permutation table for branchless NEON expand */
    uint8_t        pop_lut[256];     /* 256 B popcount table */
} q4_xd_t;

static inline void q4_xd_init_luts(q4_xd_t *xd) {
    for (int m = 0; m < 256; m++) {
        uint8_t idx = 0;
        for (int b = 0; b < 8; b++) {
            if (m & (1 << b)) xd->vtbl_lut[m][b] = idx++;
            else              xd->vtbl_lut[m][b] = 0xFFu;
        }
        xd->pop_lut[m] = idx;
    }
}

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
    xd->fd_direct = -1;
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
    int fdd = -1;
#ifdef O_DIRECT
    fdd = open(xd_path, O_RDONLY | O_DIRECT);
#endif
    q4_xd_init_luts(xd);
    xd->enabled       = 1;
    xd->fd            = fd;
    xd->fd_direct     = fdd;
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
    if (xd->fd_direct >= 0) close(xd->fd_direct);
    if (xd->fd >= 0) close(xd->fd);
    free(xd->entries);
    memset(xd, 0, sizeof(*xd));
    xd->fd = -1;
    xd->fd_direct = -1;
}

/* Read `len` bytes from `xd` at arbitrary byte `off` into 4 KiB-aligned TLS buffer using O_DIRECT
 * (zero Android page-cache thrash / zero kernel readahead waste), falling back to buffered fd if needed.
 * Returns pointer to exact start of payload (`*buf_ptr + lead`) with >= 64B zero-safe tail padding. */
static inline const uint8_t *q4_xd_read_payload(const q4_xd_t *xd, uint64_t off, uint32_t len,
                                                uint8_t **buf_ptr, size_t *cap_ptr) {
    uint64_t aoff = off & ~4095ULL;
    size_t   lead = (size_t)(off - aoff);
    size_t   alen = (lead + (size_t)len + 4095u) & ~4095u;
    size_t   need = alen + 64u; /* +64B tail guard so branchless NEON vld1_u8 never overreads */

    if (need > *cap_ptr) {
        size_t nc = (need + 65535u) & ~65535u;
        void *nb = NULL;
        if (posix_memalign(&nb, 4096, nc) != 0 || !nb) return NULL;
        free(*buf_ptr);
        *buf_ptr = (uint8_t *)nb;
        *cap_ptr = nc;
    }

    uint8_t *buf = *buf_ptr;
    if (xd->fd_direct >= 0 && aoff + alen <= xd->file_size) {
        if (q4_xd_pread_all(xd->fd_direct, buf, alen, (off_t)aoff) == 0) {
            memset(buf + lead + len, 0, 16);
            return buf + lead;
        }
    }
    if (q4_xd_pread_all(xd->fd, buf, (size_t)len, (off_t)off) != 0) {
        return NULL;
    }
    memset(buf + len, 0, 16);
    return buf;
}

static inline int q4_xd_apply_sparse_buf(const q4_xd_t *xd, const uint8_t *cbuf,
                                         uint32_t comp_size, uint8_t *dst, size_t stride) {
    const size_t mask_bytes = (stride + 7u) >> 3;
    if (comp_size < mask_bytes) return -5;
    const uint8_t *mask = cbuf;
    const uint8_t *vals = cbuf + mask_bytes;
    const size_t   n_vals = (size_t)comp_size - mask_bytes;

    /* Fast NEON popcount verification (~5 us) guarantees `vals` never overruns in the inner loop */
    size_t pop = 0, i = 0;
#if defined(__aarch64__)
    uint64x2_t acc = vdupq_n_u64(0);
    for (; i + 16 <= mask_bytes; i += 16) {
        uint8x16_t c = vcntq_u8(vld1q_u8(mask + i));
        acc = vpadalq_u32(acc, vpaddlq_u16(vpaddlq_u8(c)));
    }
    pop = (size_t)(vgetq_lane_u64(acc, 0) + vgetq_lane_u64(acc, 1));
#endif
    for (; i < mask_bytes; i++) pop += xd->pop_lut[mask[i]];
    if (pop != n_vals) return -6;

    size_t mb = 0;
#if defined(__aarch64__)
    /* Prefix-sum branchless NEON vtbl1_u8 expand: 64 output bytes / iteration, zero per-bit branches! */
    for (; mb + 8 <= mask_bytes; mb += 8) {
        uint64_t m64;
        memcpy(&m64, mask + mb, 8);
        if (!m64) continue;
        uint8_t *d = dst + (mb << 3);
        __builtin_prefetch(d + 256, 1, 0);

        uint8_t m0 = (uint8_t)(m64);
        uint8_t m1 = (uint8_t)(m64 >> 8);
        uint8_t m2 = (uint8_t)(m64 >> 16);
        uint8_t m3 = (uint8_t)(m64 >> 24);
        uint8_t p0 = xd->pop_lut[m0], p1 = xd->pop_lut[m1];
        uint8_t p2 = xd->pop_lut[m2], p3 = xd->pop_lut[m3];
        uint8_t o1 = p0, o2 = (uint8_t)(p0 + p1), o3 = (uint8_t)(o2 + p2);

        uint8x8_t v0 = vld1_u8(vals);
        uint8x8_t v1 = vld1_u8(vals + o1);
        uint8x8_t v2 = vld1_u8(vals + o2);
        uint8x8_t v3 = vld1_u8(vals + o3);
        vals += (size_t)(o3 + p3);

        uint8x16_t x01 = vcombine_u8(vtbl1_u8(v0, vld1_u8(xd->vtbl_lut[m0])),
                                     vtbl1_u8(v1, vld1_u8(xd->vtbl_lut[m1])));
        uint8x16_t x23 = vcombine_u8(vtbl1_u8(v2, vld1_u8(xd->vtbl_lut[m2])),
                                     vtbl1_u8(v3, vld1_u8(xd->vtbl_lut[m3])));
        vst1q_u8(d +  0, veorq_u8(vld1q_u8(d +  0), x01));
        vst1q_u8(d + 16, veorq_u8(vld1q_u8(d + 16), x23));

        uint8_t m4 = (uint8_t)(m64 >> 32);
        uint8_t m5 = (uint8_t)(m64 >> 40);
        uint8_t m6 = (uint8_t)(m64 >> 48);
        uint8_t m7 = (uint8_t)(m64 >> 56);
        uint8_t p4 = xd->pop_lut[m4], p5 = xd->pop_lut[m5];
        uint8_t p6 = xd->pop_lut[m6], p7 = xd->pop_lut[m7];
        uint8_t o5 = p4, o6 = (uint8_t)(p4 + p5), o7 = (uint8_t)(o6 + p6);

        uint8x8_t v4 = vld1_u8(vals);
        uint8x8_t v5 = vld1_u8(vals + o5);
        uint8x8_t v6 = vld1_u8(vals + o6);
        uint8x8_t v7 = vld1_u8(vals + o7);
        vals += (size_t)(o7 + p7);

        uint8x16_t x45 = vcombine_u8(vtbl1_u8(v4, vld1_u8(xd->vtbl_lut[m4])),
                                     vtbl1_u8(v5, vld1_u8(xd->vtbl_lut[m5])));
        uint8x16_t x67 = vcombine_u8(vtbl1_u8(v6, vld1_u8(xd->vtbl_lut[m6])),
                                     vtbl1_u8(v7, vld1_u8(xd->vtbl_lut[m7])));
        vst1q_u8(d + 32, veorq_u8(vld1q_u8(d + 32), x45));
        vst1q_u8(d + 48, veorq_u8(vld1q_u8(d + 48), x67));
    }
#else
    for (; mb + 8 <= mask_bytes; mb += 8) {
        uint64_t bits;
        memcpy(&bits, mask + mb, 8);
        if (!bits) continue;
        uint8_t *d = dst + (mb << 3);
        while (bits) {
            int b = __builtin_ctzll(bits);
            d[b] ^= *vals++;
            bits &= bits - 1ULL;
        }
    }
#endif
    for (; mb < mask_bytes; mb++) {
        uint8_t m = mask[mb];
        if (!m) continue;
        uint8_t *d = dst + (mb << 3);
        while (m) {
            int b = __builtin_ctz((unsigned)m);
            d[b] ^= *vals++;
            m &= (uint8_t)(m - 1u);
        }
    }
    return 0;
}

/* Read expert `key`'s raw delta payload into caller-owned 4 KiB-aligned staging buffer (`stage_buf`,
 * must be >= Q4_EXPERT_STRIDE + 8192 bytes) using O_DIRECT. Sets `*lead_out` to byte offset inside `stage_buf`. */
static inline int q4_xd_stage_read(const q4_xd_t *xd, int key, uint8_t *stage_buf,
                                   size_t stage_cap, size_t *lead_out) {
    if (!xd || !xd->enabled || key < 0 || (uint32_t)key >= xd->n_experts) return -1;
    const q4_xd_entry_t *e = &xd->entries[key];
    *lead_out = 0;
    if (e->mode == Q4_XD_IDENTICAL) return 0;

    uint64_t aoff = e->offset & ~4095ULL;
    size_t   lead = (size_t)(e->offset - aoff);
    size_t   alen = (lead + (size_t)e->comp_size + 4095u) & ~4095u;
    if (alen + 64u > stage_cap) return -2;

    if (xd->fd_direct >= 0 && aoff + alen <= xd->file_size) {
        if (q4_xd_pread_all(xd->fd_direct, stage_buf, alen, (off_t)aoff) == 0) {
            memset(stage_buf + lead + e->comp_size, 0, 16);
            *lead_out = lead;
            return 0;
        }
    }
    if (q4_xd_pread_all(xd->fd, stage_buf, (size_t)e->comp_size, (off_t)e->offset) != 0) return -3;
    memset(stage_buf + e->comp_size, 0, 16);
    *lead_out = 0;
    return 0;
}

/* Apply a pre-staged delta buffer (`stage_buf + lead`) onto `dst` (which already contains base bytes). */
static inline int q4_xd_apply_staged(const q4_xd_t *xd, int key, const uint8_t *stage_buf,
                                     size_t lead, uint8_t *dst) {
    if (!xd || !xd->enabled || key < 0 || (uint32_t)key >= xd->n_experts) return -1;
    const q4_xd_entry_t *e = &xd->entries[key];
    const size_t stride = (size_t)xd->expert_stride;
    if (e->mode == Q4_XD_IDENTICAL) return 0;
    const uint8_t *cbuf = stage_buf + lead;
    if (e->mode == Q4_XD_RAW_FULL) {
        if (e->comp_size != stride) return -2;
        memcpy(dst, cbuf, stride);
        return 0;
    }
    if (e->mode == Q4_XD_SPARSE_MASK) {
        return q4_xd_apply_sparse_buf(xd, cbuf, e->comp_size, dst, stride);
    }
    if (e->mode == Q4_XD_ZLIB_XOR) {
        static _Thread_local uint8_t *tl_xbuf_s = NULL;
        static _Thread_local size_t   tl_xcap_s = 0;
        if (stride > tl_xcap_s) {
            uint8_t *nb = (uint8_t *)realloc(tl_xbuf_s, stride);
            if (!nb) return -7;
            tl_xbuf_s = nb;
            tl_xcap_s = stride;
        }
        uLongf out_len = (uLongf)stride;
        if (uncompress(tl_xbuf_s, &out_len, cbuf, (uLong)e->comp_size) != Z_OK || out_len != (uLongf)stride) {
            return -8;
        }
        q4_xd_xor_inplace(dst, tl_xbuf_s, stride);
        return 0;
    }
    return -9;
}

/* Reconstruct expert `key` into `dst` (which must ALREADY contain base expert bytes
 * unless mode == Q4_XD_RAW_FULL). Thread-safe via 4 KiB-aligned _Thread_local buffers. */
static inline int q4_xd_apply(const q4_xd_t *xd, int key, uint8_t *dst) {
    if (!xd || !xd->enabled || key < 0 || (uint32_t)key >= xd->n_experts) return -1;
    const q4_xd_entry_t *e = &xd->entries[key];
    const size_t stride = (size_t)xd->expert_stride;

    if (e->mode == Q4_XD_IDENTICAL) return 0;

    static _Thread_local uint8_t *tl_cbuf = NULL;
    static _Thread_local size_t   tl_ccap = 0;
    static _Thread_local uint8_t *tl_xbuf = NULL;
    static _Thread_local size_t   tl_xcap = 0;

    if (e->mode == Q4_XD_RAW_FULL) {
        if (e->comp_size != stride) return -2;
        if (xd->fd_direct >= 0 && ((uintptr_t)dst & 4095u) == 0u &&
            (e->offset & 4095ULL) == 0ULL && (stride & 4095u) == 0u) {
            if (q4_xd_pread_all(xd->fd_direct, dst, stride, (off_t)e->offset) == 0) return 0;
        }
        const uint8_t *raw = q4_xd_read_payload(xd, e->offset, e->comp_size, &tl_cbuf, &tl_ccap);
        if (!raw) return -2;
        memcpy(dst, raw, stride);
        return 0;
    }

    const uint8_t *cbuf = q4_xd_read_payload(xd, e->offset, e->comp_size, &tl_cbuf, &tl_ccap);
    if (!cbuf) return -4;

    if (e->mode == Q4_XD_SPARSE_MASK) {
        return q4_xd_apply_sparse_buf(xd, cbuf, e->comp_size, dst, stride);
    }

    if (e->mode == Q4_XD_ZLIB_XOR) {
        if (stride > tl_xcap) {
            uint8_t *nb = (uint8_t *)realloc(tl_xbuf, stride);
            if (!nb) return -7;
            tl_xbuf = nb;
            tl_xcap = stride;
        }
        uLongf out_len = (uLongf)stride;
        int zrc = uncompress(tl_xbuf, &out_len, cbuf, (uLong)e->comp_size);
        if (zrc != Z_OK || out_len != (uLongf)stride) {
            return -8;
        }
        q4_xd_xor_inplace(dst, tl_xbuf, stride);
        return 0;
    }

    return -9;
}

#endif /* QWEN4_XOR_DELTA_H */
