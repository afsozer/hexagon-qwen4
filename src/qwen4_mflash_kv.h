/*
 * qwen4_mflash_kv.h — Clean-room MIT implementation of QSA + MFlashKV-Edge
 * Scan-Resistant Exact-LRU-K 4 KiB-aligned KV Block Pool for hexagon-qwen4.
 *
 * Adapted from zenodante/hexagon-qwen4-v75 (MIT), extended to 32-bit page indices
 * for 512K+ paged contexts (Q4_KV_MAX_PAGES = 16384 -> 524,288 tokens).
 *
 * Keeps QSA block keys resident in RAM while bounding the 10-layer 20 KiB
 * Asymmetric-g64 KV pages to a fixed Exact-LRU hot pool (default 160 MiB =
 * 8,192 pages = ~26K hot tokens/layer), spilling cold pages to an immediately-
 * unlinked 4 KiB-aligned file with POSIX_FADV_DONTNEED (zero page-cache bloat,
 * zero clean-page rewrite wear, zero orphan files on crash/LMK).
 */
#ifndef QWEN4_MFLASH_KV_H
#define QWEN4_MFLASH_KV_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>

#define Q4_MFLASH_CHUNK_SLOTS  256  /* 256 x 20 KiB = 5 MiB lazy growth quantum */
#define Q4_MFLASH_MAX_CHUNKS   256  /* up to 65,536 slots = 1.28 GiB */
#define Q4_MFLASH_PIN_RECENT   16   /* keep recent 16 pages (512 tokens) + page 0 pinned */
#define Q4_MFLASH_MAX_PIN_LIST 1024

typedef struct {
    int32_t prev;
    int32_t next;
    int32_t pg;     /* 32-bit page index for 512K..1M+ contexts */
    int16_t fi;
    uint8_t dirty;
    uint8_t pinned;
    uint8_t freq;   /* saturating hit counter (0..15) for scan-resistant LRU-K eviction */
    uint8_t _pad[3];
} q4_mflash_slot_t;

typedef struct {
    int enabled;
    int budget_mb;
    int max_slots;
    int alloc_slots;
    int used_slots;
    int free_head;
    int lru_head; /* MRU */
    int lru_tail; /* LRU */

    int n_chunks;
    kv_page_t *chunks[Q4_MFLASH_MAX_CHUNKS];
    q4_mflash_slot_t *slots;

    int32_t  page_to_slot[Q4_FA_NUM][Q4_KV_MAX_PAGES];
    uint64_t on_disk[Q4_FA_NUM][(Q4_KV_MAX_PAGES + 63) / 64];

    int  swap_fd;
    char swap_dir[256];
    int32_t active_pins[Q4_MFLASH_MAX_PIN_LIST];
    int     n_active_pins;

    /* Telemetry */
    int      n_evicted; /* exact count of pages currently evicted to disk (not in RAM) */
    uint64_t hits;
    uint64_t misses;
    uint64_t evicts_dirty;
    uint64_t evicts_clean;
    uint64_t bytes_written;
    uint64_t bytes_read;
    double   io_s;
} q4_mflash_pool_t;

static inline double q4_mflash_now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline kv_page_t *q4_mflash_slot_ptr(const q4_mflash_pool_t *p, int32_t slot) {
    int ci = slot / Q4_MFLASH_CHUNK_SLOTS;
    int oi = slot % Q4_MFLASH_CHUNK_SLOTS;
    return &p->chunks[ci][oi];
}

static inline int q4_mflash_is_on_disk(const q4_mflash_pool_t *p, int fi, int pg) {
    return (p->swap_fd >= 0 && ((p->on_disk[fi][pg >> 6] >> (pg & 63)) & 1ULL) != 0ULL);
}

static inline void q4_mflash_set_on_disk(q4_mflash_pool_t *p, int fi, int pg) {
    p->on_disk[fi][pg >> 6] |= (1ULL << (pg & 63));
}

static inline void q4_mflash_lru_unlink(q4_mflash_pool_t *p, int32_t s) {
    q4_mflash_slot_t *sl = &p->slots[s];
    if (sl->prev >= 0) p->slots[sl->prev].next = sl->next;
    else if (p->lru_head == s) p->lru_head = sl->next;
    if (sl->next >= 0) p->slots[sl->next].prev = sl->prev;
    else if (p->lru_tail == s) p->lru_tail = sl->prev;
    sl->prev = -1;
    sl->next = -1;
}

static inline void q4_mflash_lru_push_front(q4_mflash_pool_t *p, int32_t s) {
    q4_mflash_slot_t *sl = &p->slots[s];
    sl->prev = -1;
    sl->next = p->lru_head;
    if (p->lru_head >= 0) p->slots[p->lru_head].prev = s;
    else p->lru_tail = s;
    p->lru_head = s;
}

static inline void q4_mflash_lru_promote(q4_mflash_pool_t *p, int32_t s) {
    if (p->lru_head == s) return;
    q4_mflash_lru_unlink(p, s);
    q4_mflash_lru_push_front(p, s);
}

static int q4_mflash_ensure_swap_fd(q4_mflash_pool_t *p, uint64_t epoch) {
    if (p->swap_fd >= 0) return 0;
    const char *dir = (p->swap_dir[0]) ? p->swap_dir :
#ifdef __ANDROID__
        "/data/local/tmp";
#else
        "/tmp";
#endif
    char spath[320];
    snprintf(spath, sizeof(spath), "%s/.q4_mflash_%d_%llu.tmp",
             dir, (int)getpid(), (unsigned long long)epoch);
    int fd = open(spath, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    unlink(spath); /* auto-reclaimed on close, exit, or SIGKILL */
    p->swap_fd = fd;
    return 0;
}

static int q4_mflash_io_pwrite(q4_mflash_pool_t *p, int fi, int pg, const kv_page_t *src) {
    off_t off = (off_t)((size_t)fi * Q4_KV_MAX_PAGES + (size_t)pg) * (off_t)sizeof(kv_page_t);
    const uint8_t *buf = (const uint8_t *)src;
    size_t put = 0;
    double t0 = q4_mflash_now_s();
    while (put < sizeof(kv_page_t)) {
        ssize_t w = pwrite(p->swap_fd, buf + put, sizeof(kv_page_t) - put, off + (off_t)put);
        if (w <= 0) return -1;
        put += (size_t)w;
    }
#if defined(POSIX_FADV_DONTNEED) && !defined(__APPLE__)
    (void)posix_fadvise(p->swap_fd, off, (off_t)sizeof(kv_page_t), POSIX_FADV_DONTNEED);
#endif
    p->io_s += q4_mflash_now_s() - t0;
    p->bytes_written += sizeof(kv_page_t);
    return 0;
}

static int q4_mflash_io_pread(const q4_mflash_pool_t *p, int fi, int pg, kv_page_t *dst) {
    off_t off = (off_t)((size_t)fi * Q4_KV_MAX_PAGES + (size_t)pg) * (off_t)sizeof(kv_page_t);
    uint8_t *buf = (uint8_t *)dst;
    size_t got = 0;
    while (got < sizeof(kv_page_t)) {
        ssize_t r = pread(p->swap_fd, buf + got, sizeof(kv_page_t) - got, off + (off_t)got);
        if (r <= 0) return -1;
        got += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED) && !defined(__APPLE__)
    (void)posix_fadvise(p->swap_fd, off, (off_t)sizeof(kv_page_t), POSIX_FADV_DONTNEED);
#endif
    return 0;
}

static int q4_mflash_grow_chunk(q4_mflash_pool_t *p) {
    if (p->alloc_slots >= p->max_slots || p->n_chunks >= Q4_MFLASH_MAX_CHUNKS) return -1;
    int remain = p->max_slots - p->alloc_slots;
    int n_new = (remain < Q4_MFLASH_CHUNK_SLOTS) ? remain : Q4_MFLASH_CHUNK_SLOTS;
    void *mem = NULL;
    if (posix_memalign(&mem, 4096, (size_t)n_new * sizeof(kv_page_t)) != 0 || !mem) return -1;
    int ci = p->n_chunks++;
    p->chunks[ci] = (kv_page_t *)mem;
    int base = p->alloc_slots;
    for (int i = 0; i < n_new; i++) {
        int32_t s = base + i;
        p->slots[s].fi = -1;
        p->slots[s].pg = -1;
        p->slots[s].dirty = 0;
        p->slots[s].pinned = 0;
        p->slots[s].freq = 0;
        p->slots[s].prev = -1;
        p->slots[s].next = p->free_head;
        p->free_head = s;
    }
    p->alloc_slots += n_new;
    return 0;
}

static int q4_mflash_init(q4_mflash_pool_t *p, int budget_mb, const char *swap_dir) {
    memset(p, 0, sizeof(*p));
    p->swap_fd = -1;
    p->free_head = -1;
    p->lru_head = -1;
    p->lru_tail = -1;
    if (swap_dir && swap_dir[0]) snprintf(p->swap_dir, sizeof(p->swap_dir), "%s", swap_dir);
    if (budget_mb <= 0) return 0;

    int max_slots = (int)(((size_t)budget_mb * 1024ULL * 1024ULL) / sizeof(kv_page_t));
    if (max_slots < 512) max_slots = 512; /* >= 10 MiB floor so sink + recent + active QSA batch fit */
    int cap_max = Q4_MFLASH_CHUNK_SLOTS * Q4_MFLASH_MAX_CHUNKS;
    if (max_slots > cap_max) max_slots = cap_max;

    p->slots = (q4_mflash_slot_t *)malloc((size_t)max_slots * sizeof(q4_mflash_slot_t));
    if (!p->slots) return -1;
    for (int f = 0; f < Q4_FA_NUM; f++) {
        for (int pg = 0; pg < Q4_KV_MAX_PAGES; pg++) p->page_to_slot[f][pg] = -1;
    }
    p->budget_mb = budget_mb;
    p->max_slots = max_slots;
    p->enabled = 1;
    return 0;
}

static void q4_mflash_reset(q4_mflash_pool_t *p, kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES]) {
    if (!p || !p->enabled) return;
    for (int f = 0; f < Q4_FA_NUM; f++) {
        for (int pg = 0; pg < Q4_KV_MAX_PAGES; pg++) {
            p->page_to_slot[f][pg] = -1;
            if (fa_pages) fa_pages[f][pg] = NULL;
        }
    }
    memset(p->on_disk, 0, sizeof(p->on_disk));
    if (p->swap_fd >= 0) { close(p->swap_fd); p->swap_fd = -1; }
    for (int i = 0; i < p->n_chunks; i++) {
        free(p->chunks[i]);
        p->chunks[i] = NULL;
    }
    p->n_chunks = 0;
    p->alloc_slots = 0;
    p->used_slots = 0;
    p->free_head = -1;
    p->lru_head = -1;
    p->lru_tail = -1;
    p->n_active_pins = 0;
    p->n_evicted = 0;
    p->hits = p->misses = p->evicts_dirty = p->evicts_clean = 0;
    p->bytes_written = p->bytes_read = 0;
    p->io_s = 0.0;
}

static void q4_mflash_destroy(q4_mflash_pool_t *p, kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES]) {
    if (!p) return;
    q4_mflash_reset(p, fa_pages);
    free(p->slots);
    p->slots = NULL;
    p->enabled = 0;
}

/* Acquire a free slot or evict the least-recently-used unpinned cold page */
static int32_t q4_mflash_alloc_or_evict(q4_mflash_pool_t *p,
                                        kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES],
                                        int cur_pos, uint64_t epoch) {
    if (p->free_head < 0 && p->alloc_slots < p->max_slots) {
        (void)q4_mflash_grow_chunk(p);
    }
    if (p->free_head >= 0) {
        int32_t s = p->free_head;
        p->free_head = p->slots[s].next;
        p->slots[s].next = -1;
        p->slots[s].prev = -1;
        p->used_slots++;
        return s;
    }

    int cur_pg = (cur_pos > 0) ? ((cur_pos - 1) / Q4_KV_PAGE_TOKENS) : 0;
    int recent_min = cur_pg - Q4_MFLASH_PIN_RECENT;
    int32_t victim = -1;
    uint8_t best_freq = 255;
    int scanned = 0;
    /* Pass 1: Scan-resistant LRU-K tail scan (up to 32 cold candidates) */
    for (int32_t s = p->lru_tail; s >= 0; s = p->slots[s].prev) {
        q4_mflash_slot_t *sl = &p->slots[s];
        if (sl->pinned) continue;
        if (sl->pg == 0 || sl->pg >= recent_min) continue;
        if (sl->freq < best_freq) {
            best_freq = sl->freq;
            victim = s;
            if (best_freq == 0) break;
        } else if (sl->freq > 0) {
            sl->freq >>= 1;
        }
        if (++scanned >= 32) break;
    }
    /* Pass 2: fallback if pool is smaller than recent window (never evict pinned or page 0) */
    if (victim < 0) {
        for (int32_t s = p->lru_tail; s >= 0; s = p->slots[s].prev) {
            const q4_mflash_slot_t *sl = &p->slots[s];
            if (sl->pinned || sl->pg == 0) continue;
            victim = s;
            break;
        }
    }
    if (victim < 0) return -1;

    q4_mflash_slot_t *vs = &p->slots[victim];
    int vfi = vs->fi, vpg = vs->pg;
    kv_page_t *vptr = q4_mflash_slot_ptr(p, victim);
    if (vs->dirty) {
        if (q4_mflash_ensure_swap_fd(p, epoch) != 0 || q4_mflash_io_pwrite(p, vfi, vpg, vptr) != 0) {
            return -1;
        }
        q4_mflash_set_on_disk(p, vfi, vpg);
        p->evicts_dirty++;
    } else {
        p->evicts_clean++;
    }

    q4_mflash_lru_unlink(p, victim);
    p->page_to_slot[vfi][vpg] = -1;
    fa_pages[vfi][vpg] = NULL;
    p->n_evicted++;
    vs->fi = -1;
    vs->pg = -1;
    vs->dirty = 0;
    vs->pinned = 0;
    vs->freq = 0;
    return victim;
}

/* Ensure page (fi, pg) is resident in RAM for writing (marks dirty=1, promotes MRU) */
static kv_page_t *q4_mflash_ensure_write(q4_mflash_pool_t *p,
                                         kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES],
                                         int fi, int pg, int cur_pos, uint64_t epoch) {
    int32_t s = p->page_to_slot[fi][pg];
    if (s >= 0) {
        p->slots[s].dirty = 1;
        if (p->slots[s].freq < 15) p->slots[s].freq++;
        q4_mflash_lru_promote(p, s);
        return q4_mflash_slot_ptr(p, s);
    }
    s = q4_mflash_alloc_or_evict(p, fa_pages, cur_pos, epoch);
    if (s < 0) return NULL;

    kv_page_t *ptr = q4_mflash_slot_ptr(p, s);
    if (q4_mflash_is_on_disk(p, fi, pg)) {
        double t0 = q4_mflash_now_s();
        if (q4_mflash_io_pread(p, fi, pg, ptr) != 0) memset(ptr, 0, sizeof(kv_page_t));
        p->io_s += q4_mflash_now_s() - t0;
        p->bytes_read += sizeof(kv_page_t);
        p->misses++;
        if (p->n_evicted > 0) p->n_evicted--;
    } else {
        memset(ptr, 0, sizeof(kv_page_t));
    }
    p->slots[s].fi = (int16_t)fi;
    p->slots[s].pg = (int32_t)pg;
    p->slots[s].dirty = 1;
    p->slots[s].pinned = 0;
    p->slots[s].freq = 1;
    q4_mflash_lru_push_front(p, s);
    p->page_to_slot[fi][pg] = s;
    fa_pages[fi][pg] = ptr;
    return ptr;
}

typedef struct {
    const q4_mflash_pool_t *p;
    int fi;
    const int *pgs;
    kv_page_t **ptrs;
    int n;
} q4_mflash_par_read_ctx_t;

static void q4_mflash_par_read_worker(int tid, int nt, void *vctx) {
    const q4_mflash_par_read_ctx_t *c = (const q4_mflash_par_read_ctx_t *)vctx;
    for (int i = tid; i < c->n; i += nt) {
        if (q4_mflash_io_pread(c->p, c->fi, c->pgs[i], c->ptrs[i]) != 0) {
            memset(c->ptrs[i], 0, sizeof(kv_page_t));
        }
    }
}

/* Prefetch & pin a set of QSA-selected pages for layer fi BEFORE multi-threaded fa_attn_worker! */
static void q4_mflash_prefetch_pages_ex(q4_mflash_pool_t *p,
                                        kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES],
                                        int fi, const int *pg_list, int n_pgs,
                                        int cur_pos, uint64_t epoch,
                                        void (*par_run)(void *, void (*)(int, int, void *), void *),
                                        void *par_ud) {
    if (!p || !p->enabled || n_pgs <= 0) return;

    int miss_pgs[Q4_MFLASH_MAX_PIN_LIST];
    int n_miss = 0;

    for (int i = 0; i < n_pgs; i++) {
        int pg = pg_list[i];
        if (pg < 0 || pg >= Q4_KV_MAX_PAGES) continue;
        int32_t s = p->page_to_slot[fi][pg];
        if (s >= 0) {
            if (!p->slots[s].pinned) {
                p->slots[s].pinned = 1;
                if (p->slots[s].freq < 15) p->slots[s].freq++;
                if (p->n_active_pins < Q4_MFLASH_MAX_PIN_LIST) p->active_pins[p->n_active_pins++] = s;
                q4_mflash_lru_promote(p, s);
                p->hits++;
            }
        } else if (q4_mflash_is_on_disk(p, fi, pg)) {
            int dup = 0;
            for (int j = 0; j < n_miss; j++) { if (miss_pgs[j] == pg) { dup = 1; break; } }
            if (!dup && n_miss < Q4_MFLASH_MAX_PIN_LIST) miss_pgs[n_miss++] = pg;
        }
    }
    if (n_miss == 0) return;

    int        load_pgs[Q4_MFLASH_MAX_PIN_LIST];
    kv_page_t *load_ptrs[Q4_MFLASH_MAX_PIN_LIST];
    int n_load = 0;
    for (int i = 0; i < n_miss; i++) {
        int pg = miss_pgs[i];
        int32_t s = q4_mflash_alloc_or_evict(p, fa_pages, cur_pos, epoch);
        if (s < 0) break;
        kv_page_t *ptr = q4_mflash_slot_ptr(p, s);
        p->slots[s].fi = (int16_t)fi;
        p->slots[s].pg = (int32_t)pg;
        p->slots[s].dirty = 0;
        p->slots[s].pinned = 1;
        p->slots[s].freq = 0;
        if (p->n_active_pins < Q4_MFLASH_MAX_PIN_LIST) p->active_pins[p->n_active_pins++] = s;
        q4_mflash_lru_push_front(p, s);
        p->page_to_slot[fi][pg] = s;
        fa_pages[fi][pg] = ptr;
        if (p->n_evicted > 0) p->n_evicted--;
        load_pgs[n_load]  = pg;
        load_ptrs[n_load] = ptr;
        n_load++;
    }
    if (n_load == 0) return;

    double t0 = q4_mflash_now_s();
    q4_mflash_par_read_ctx_t rc = { p, fi, load_pgs, load_ptrs, n_load };
    if (par_run && n_load >= 4) par_run(par_ud, q4_mflash_par_read_worker, &rc);
    else q4_mflash_par_read_worker(0, 1, &rc);
    p->io_s += q4_mflash_now_s() - t0;
    p->bytes_read += (uint64_t)n_load * sizeof(kv_page_t);
    p->misses += (uint64_t)n_load;
}

static inline void q4_mflash_prefetch_pages(q4_mflash_pool_t *p,
                                            kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES],
                                            int fi, const int *pg_list, int n_pgs,
                                            int cur_pos, uint64_t epoch) {
    q4_mflash_prefetch_pages_ex(p, fa_pages, fi, pg_list, n_pgs, cur_pos, epoch, NULL, NULL);
}

static inline void q4_mflash_unpin_all(q4_mflash_pool_t *p) {
    if (!p || !p->enabled) return;
    for (int i = 0; i < p->n_active_pins; i++) {
        int32_t s = p->active_pins[i];
        if (s >= 0 && s < p->alloc_slots) p->slots[s].pinned = 0;
    }
    p->n_active_pins = 0;
}

static void q4_mflash_prefetch_qsa_blocks_ex(q4_mflash_pool_t *p,
                                             kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES],
                                             int fi, const int32_t *sel_blocks, int n_blocks,
                                             int cur_pos, uint64_t epoch,
                                             void (*par_run)(void *, void (*)(int, int, void *), void *),
                                             void *par_ud) {
    if (!p || !p->enabled || !sel_blocks || n_blocks <= 0) return;
    uint8_t seen[(Q4_KV_MAX_PAGES + 7) / 8];
    memset(seen, 0, sizeof(seen));
    int pg_list[Q4_MFLASH_MAX_PIN_LIST];
    int n_pg = 0;

    int cur_pg = (cur_pos > 0) ? ((cur_pos - 1) / Q4_KV_PAGE_TOKENS) : 0;
    if (cur_pg >= Q4_KV_MAX_PAGES) cur_pg = Q4_KV_MAX_PAGES - 1;
    seen[0] |= 1u;
    pg_list[n_pg++] = 0;
    if (cur_pg > 0) {
        seen[cur_pg >> 3] |= (uint8_t)(1u << (cur_pg & 7));
        pg_list[n_pg++] = cur_pg;
    }

    int cap = p->max_slots / 3;
    if (cap > Q4_MFLASH_MAX_PIN_LIST) cap = Q4_MFLASH_MAX_PIN_LIST;
    if (cap < 64) cap = 64;

    for (int i = 0; i < n_blocks; i++) {
        int blk = sel_blocks[i];
        if (blk < 0) continue;
        int pg = blk >> 3; /* 4-tok QSA block -> 32-tok KV page */
        if (pg >= Q4_KV_MAX_PAGES) continue;
        if (!(seen[pg >> 3] & (1u << (pg & 7)))) {
            seen[pg >> 3] |= (uint8_t)(1u << (pg & 7));
            if (n_pg < cap) pg_list[n_pg++] = pg;
        }
    }
    q4_mflash_prefetch_pages_ex(p, fa_pages, fi, pg_list, n_pg, cur_pos, epoch, par_run, par_ud);
}

static inline void q4_mflash_prefetch_qsa_blocks(q4_mflash_pool_t *p,
                                                 kv_page_t *fa_pages[Q4_FA_NUM][Q4_KV_MAX_PAGES],
                                                 int fi, const int32_t *sel_blocks, int n_blocks,
                                                 int cur_pos, uint64_t epoch) {
    q4_mflash_prefetch_qsa_blocks_ex(p, fa_pages, fi, sel_blocks, n_blocks, cur_pos, epoch, NULL, NULL);
}

#endif /* QWEN4_MFLASH_KV_H */
