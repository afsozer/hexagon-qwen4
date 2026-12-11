/*
 * Bare-metal C offline requantizer: qwen4_dense.bin (8-bit) -> qwen4_dense_q4.bin (4-bit g64)
 * Converts ONLY the large 8-bit dense projections (in_proj_qkv, in_proj_z, out_proj, q_proj,
 * o_proj, input_mix_weight_down/up, shared_expert.{gate,up,down}_proj) from 8-bit to 4-bit g64.
 * Keeps lm_head (6-bit) and small/sensitive tensors (in_proj_a/b, k/v_proj, block_inject_weight,
 * ple.*, norms, conv1d, router) untouched for full model quality.
 *
 * Runs directly on Honor Magic7 Pro (8-core Oryon + UFS 4.0) in ~2 seconds — zero network push!
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    char name[144];
    uint64_t offset;
    uint64_t size;
    uint64_t new_offset;
    uint64_t new_size;
} ent_t;

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    /* Round-to-nearest-even BF16 */
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static int pread_all(int fd, void *buf, size_t n, off_t off) {
    uint8_t *p = (uint8_t *)buf; size_t d = 0;
    while (d < n) { ssize_t r = pread(fd, p + d, n - d, off + (off_t)d); if (r <= 0) return -1; d += (size_t)r; }
    return 0;
}
static int pwrite_all(int fd, const void *buf, size_t n, off_t off) {
    const uint8_t *p = (const uint8_t *)buf; size_t d = 0;
    while (d < n) { ssize_t r = pwrite(fd, p + d, n - d, off + (off_t)d); if (r <= 0) return -1; d += (size_t)r; }
    return 0;
}

static int should_q4_prefix(const char *prefix) {
    if (strstr(prefix, "in_proj_qkv")) return 1;
    if (strstr(prefix, "in_proj_z")) return 1;
    if (strstr(prefix, "out_proj")) return 1;
    if (strstr(prefix, ".self_attn.q_proj")) return 1;
    if (strstr(prefix, ".self_attn.o_proj")) return 1;
    if (strstr(prefix, "input_mix_weight_down")) return 1;
    if (strstr(prefix, "input_mix_weight_up")) return 1;
    if (strstr(prefix, "shared_expert.gate_proj")) return 1;
    if (strstr(prefix, "shared_expert.up_proj")) return 1;
    if (strstr(prefix, "shared_expert.down_proj")) return 1;
    if (strstr(prefix, "fc_embedding")) return 1;
    if (strstr(prefix, "fc_hidden")) return 1;
    return 0;
}

static int find_ent(const ent_t *ents, int n, const char *name) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int m = (lo + hi) >> 1;
        int c = strcmp(ents[m].name, name);
        if (c == 0) return m;
        if (c < 0) lo = m + 1; else hi = m - 1;
    }
    return -1;
}

static void requant_8_to_4_g64(const uint8_t *w8, const uint16_t *s8, const uint16_t *b8,
                               uint64_t total_elems, int src_gs,
                               uint8_t *w4_out, uint16_t *s4_out, uint16_t *b4_out) {
    /* Every 64 elements -> 32 bytes packed 4-bit + 1 BF16 scale + 1 BF16 bias */
    uint64_t ng4 = total_elems / 64ULL;
    int ratio = src_gs / 64; /* 1 for g64, 2 for g128 */
    for (uint64_t g = 0; g < ng4; g++) {
        uint64_t sg = g / (uint64_t)ratio;
        float sc8 = bf16_to_f32(s8[sg]);
        float bi8 = bf16_to_f32(b8[sg]);
        const uint8_t *wg = w8 + g * 64ULL;
        float vals[64];
        float vmin = 1e30f, vmax = -1e30f;
        for (int i = 0; i < 64; i++) {
            float v = (float)wg[i] * sc8 + bi8;
            vals[i] = v;
            if (v < vmin) vmin = v;
            if (v > vmax) vmax = v;
        }
        float range = vmax - vmin;
        float sc4 = (range > 1e-12f) ? (range / 15.0f) : 0.0f;
        float inv4 = (range > 1e-12f) ? (15.0f / range) : 0.0f;
        uint16_t s_bf = f32_to_bf16(sc4);
        uint16_t b_bf = f32_to_bf16(vmin);
        s4_out[g] = s_bf;
        b4_out[g] = b_bf;
        /* Quantize using the rounded BF16 scale/bias to minimize rounding error! */
        float sc4_q = bf16_to_f32(s_bf);
        float bi4_q = bf16_to_f32(b_bf);
        inv4 = (sc4_q > 1e-12f) ? (1.0f / sc4_q) : 0.0f;
        uint8_t *dst = w4_out + g * 32ULL;
        for (int i = 0; i < 32; i++) {
            int q0 = (int)lrintf((vals[2 * i]     - bi4_q) * inv4);
            int q1 = (int)lrintf((vals[2 * i + 1] - bi4_q) * inv4);
            if (q0 < 0) q0 = 0; if (q0 > 15) q0 = 15;
            if (q1 < 0) q1 = 0; if (q1 > 15) q1 = 15;
            dst[i] = (uint8_t)(q0 | (q1 << 4));
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <in_qwen4_dense.bin> <out_qwen4_dense_q4.bin>\n", argv[0]);
        return 1;
    }
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);

    int fin = open(argv[1], O_RDONLY);
    if (fin < 0) { perror("open in"); return 2; }
    uint8_t hdr[16];
    if (pread_all(fin, hdr, 16, 0) != 0 || memcmp(hdr, "Q4DENSE1", 8) != 0) {
        fprintf(stderr, "bad magic\n"); return 3;
    }
    uint64_t hlen = 0; memcpy(&hlen, hdr + 8, 8);
    char *js = (char *)malloc((size_t)hlen + 1);
    pread_all(fin, js, (size_t)hlen, 16);
    js[hlen] = 0;

    int cap = 2500, n = 0;
    ent_t *ents = (ent_t *)calloc((size_t)cap, sizeof(ent_t));
    const char *p = js, *end = js + hlen;
    while (p < end) {
        const char *nk = strstr(p, "\"name\":\""); if (!nk || nk >= end) break; nk += 8;
        const char *nq = strchr(nk, '"'); if (!nq) break;
        const char *ok = strstr(nq, "\"offset\":");
        const char *sk = strstr(ok, "\"size\":"); if (!ok || !sk) break;
        if (n >= cap) { cap *= 2; ents = (ent_t *)realloc(ents, (size_t)cap * sizeof(ent_t)); }
        ent_t *e = &ents[n++]; memset(e, 0, sizeof(*e));
        size_t nl = (size_t)(nq - nk); if (nl >= sizeof(e->name)) nl = sizeof(e->name) - 1;
        memcpy(e->name, nk, nl);
        e->offset = strtoull(ok + 9, NULL, 10);
        e->size   = strtoull(sk + 7, NULL, 10);
        e->new_size = e->size;
        p = sk + 7;
    }
    free(js);

    /* Mark converted tensors & compute new sizes */
    uint8_t *kind = (uint8_t *)calloc((size_t)n, 1); /* 0=copy, 1=q4_weight, 2=q4_scales, 3=q4_biases */
    int *pair_s = (int *)malloc((size_t)n * sizeof(int));
    int *pair_b = (int *)malloc((size_t)n * sizeof(int));
    int n_conv = 0;
    for (int i = 0; i < n; i++) {
        pair_s[i] = pair_b[i] = -1;
        size_t l = strlen(ents[i].name);
        if (l > 7 && strcmp(ents[i].name + l - 7, ".weight") == 0) {
            char pref[144]; memcpy(pref, ents[i].name, l - 7); pref[l - 7] = 0;
            if (should_q4_prefix(pref)) {
                char ns[160], nb[160];
                snprintf(ns, sizeof(ns), "%s.scales", pref);
                snprintf(nb, sizeof(nb), "%s.biases", pref);
                int is = find_ent(ents, n, ns);
                int ib = find_ent(ents, n, nb);
                if (is >= 0 && ib >= 0) {
                    kind[i]  = 1;
                    kind[is] = 2;
                    kind[ib] = 3;
                    pair_s[i] = is;
                    pair_b[i] = ib;
                    /* New 4-bit g64 sizes: W = elems/2, S = (elems/64)*2, B = (elems/64)*2 */
                    uint64_t elems = ents[i].size;
                    ents[i].new_size  = elems / 2ULL;
                    ents[is].new_size = (elems / 64ULL) * 2ULL;
                    ents[ib].new_size = (elems / 64ULL) * 2ULL;
                    n_conv++;
                }
            }
        }
    }

    /* Build new JSON header (exact same sorted order!) with placeholder offsets, then compute exact offsets */
    size_t hdr_cap = (size_t)n * 220 + 4096;
    char *new_js = (char *)malloc(hdr_cap);
    /* First compute data start (align up to 4096 past max possible header size) */
    uint64_t data_start = 512ULL * 1024ULL; /* 512 KB header area > 2104 entries */
    uint64_t cur = data_start;
    for (int i = 0; i < n; i++) {
        cur = (cur + 127ULL) & ~127ULL;
        ents[i].new_offset = cur;
        cur += ents[i].new_size;
    }

    size_t pos = 0;
    pos += (size_t)snprintf(new_js + pos, hdr_cap - pos, "[");
    for (int i = 0; i < n; i++) {
        pos += (size_t)snprintf(new_js + pos, hdr_cap - pos, "%s{\"name\":\"%s\",\"offset\":%llu,\"size\":%llu}",
                                i ? "," : "", ents[i].name,
                                (unsigned long long)ents[i].new_offset,
                                (unsigned long long)ents[i].new_size);
    }
    pos += (size_t)snprintf(new_js + pos, hdr_cap - pos, "]");
    if (16 + pos > data_start) { fprintf(stderr, "header overflow\n"); return 4; }

    int fout = open(argv[2], O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fout < 0) { perror("open out"); return 5; }
    uint8_t out_hdr[16];
    memcpy(out_hdr, "Q4DENSE1", 8);
    uint64_t new_hlen = (uint64_t)pos;
    memcpy(out_hdr + 8, &new_hlen, 8);
    pwrite_all(fout, out_hdr, 16, 0);
    pwrite_all(fout, new_js, pos, 16);
    free(new_js);

    /* Process all tensors */
    size_t max_buf = 64ULL * 1024 * 1024;
    uint8_t *buf = (uint8_t *)malloc(max_buf);
    for (int i = 0; i < n; i++) {
        if (kind[i] == 2 || kind[i] == 3) continue; /* written together with weight */
        if (kind[i] == 0) {
            /* Direct copy in chunks */
            uint64_t rem = ents[i].size, off_r = ents[i].offset, off_w = ents[i].new_offset;
            while (rem > 0) {
                size_t chunk = (rem > max_buf) ? max_buf : (size_t)rem;
                pread_all(fin, buf, chunk, (off_t)off_r);
                pwrite_all(fout, buf, chunk, (off_t)off_w);
                rem -= chunk; off_r += chunk; off_w += chunk;
            }
        } else if (kind[i] == 1) {
            int is = pair_s[i], ib = pair_b[i];
            uint64_t elems = ents[i].size;
            int src_gs = (int)(elems / (ents[is].size / 2ULL));
            uint8_t  *w8 = (uint8_t  *)malloc((size_t)ents[i].size);
            uint16_t *s8 = (uint16_t *)malloc((size_t)ents[is].size);
            uint16_t *b8 = (uint16_t *)malloc((size_t)ents[ib].size);
            uint8_t  *w4 = (uint8_t  *)malloc((size_t)ents[i].new_size);
            uint16_t *s4 = (uint16_t *)malloc((size_t)ents[is].new_size);
            uint16_t *b4 = (uint16_t *)malloc((size_t)ents[ib].new_size);
            pread_all(fin, w8, (size_t)ents[i].size,  (off_t)ents[i].offset);
            pread_all(fin, s8, (size_t)ents[is].size, (off_t)ents[is].offset);
            pread_all(fin, b8, (size_t)ents[ib].size, (off_t)ents[ib].offset);
            requant_8_to_4_g64(w8, s8, b8, elems, src_gs, w4, s4, b4);
            pwrite_all(fout, w4, (size_t)ents[i].new_size,  (off_t)ents[i].new_offset);
            pwrite_all(fout, s4, (size_t)ents[is].new_size, (off_t)ents[is].new_offset);
            pwrite_all(fout, b4, (size_t)ents[ib].new_size, (off_t)ents[ib].new_offset);
            free(w8); free(s8); free(b8); free(w4); free(s4); free(b4);
        }
    }
    /* Pad final 256 bytes so trailing HVX unaligned loads are always safe */
    uint8_t zpad[256] = {0};
    pwrite_all(fout, zpad, sizeof(zpad), (off_t)cur);

    close(fin); close(fout);
    free(buf); free(ents); free(kind); free(pair_s); free(pair_b);

    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
    printf("Requantized %d dense projections to 4-bit g64 in %.2fs -> %.1f MB (%s)\n",
           n_conv, dt, cur / (1024.0 * 1024.0), argv[2]);
    return 0;
}
