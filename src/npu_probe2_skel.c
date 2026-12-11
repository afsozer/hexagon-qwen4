#include <stdint.h>
#include <stddef.h>

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;
typedef struct { void *pv; size_t nLen; } remote_buf;
typedef struct { int fd; uint32_t offset; } remote_dma_handle;
typedef union { remote_buf buf; remote_handle h; remote_handle64 h64; remote_dma_handle dma; } remote_arg;

#define REMOTE_SCALARS_METHOD(sc)     (((sc) >> 24) & 0x1f)
#define REMOTE_SCALARS_INBUFS(sc)     (((sc) >> 16) & 0xff)
#define REMOTE_SCALARS_OUTBUFS(sc)    (((sc) >> 8)  & 0xff)
#define REMOTE_SCALARS_INHANDLES(sc)  (((sc) >> 4)  & 0x0f)
#define REMOTE_SCALARS_OUTHANDLES(sc) ((sc) & 0x0f)

typedef struct dspqueue *dspqueue_t;
typedef void (*dspqueue_cb_t)(dspqueue_t, int, void *);
struct dspqueue_buffer { uint32_t fd, size, offset, flags; union { void *ptr; uint64_t address; }; };

typedef struct {
    char name[16]; uint8_t tcb_partition, affinity; uint16_t priority;
    uint8_t asid_flags, bus_priority; uint16_t timetest_id;
    uint32_t stack_size; void *stack_addr; uint16_t detachstate, pad;
} qurt_thread_attr_t;

static inline void my_attr_init(qurt_thread_attr_t *a) {
    a->name[0]=0; a->tcb_partition=0; a->affinity=0; a->priority=0xfe;
    a->asid_flags=0; a->bus_priority=0xff; a->timetest_id=0xfffe;
    a->stack_size=0; a->stack_addr=0; a->detachstate=0; a->pad=0;
}

extern void *HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, int32_t off) __attribute__((weak));
extern int HAP_munmap2(void *addr, size_t len) __attribute__((weak));
extern int dspqueue_import(uint64_t id, dspqueue_cb_t pkt_cb, dspqueue_cb_t err_cb, void *ctx, dspqueue_t *q) __attribute__((weak));
extern int dspqueue_close(dspqueue_t q) __attribute__((weak));
extern int dspqueue_read(dspqueue_t q, uint32_t *flags, uint32_t max_b, uint32_t *num_b, struct dspqueue_buffer *bufs, uint32_t max_m, uint32_t *len_m, uint8_t *msg, uint32_t timeout_us) __attribute__((weak));
extern int dspqueue_write(dspqueue_t q, uint32_t flags, uint32_t num_b, struct dspqueue_buffer *bufs, uint32_t len_m, const uint8_t *msg, uint32_t timeout_us) __attribute__((weak));
extern int qurt_thread_create(unsigned int *tid, qurt_thread_attr_t *attr, void (*entry)(void *), void *arg) __attribute__((weak));
extern int qurt_thread_join(unsigned int tid, int *status) __attribute__((weak));
extern void qurt_thread_exit(int status) __attribute__((weak));
extern unsigned int qurt_thread_get_id(void) __attribute__((weak));
extern int qurt_thread_get_priority(unsigned int tid) __attribute__((weak));

#define MAX_MAPS 20
static void *g_maps[MAX_MAPS];
static size_t g_szs[MAX_MAPS];
static int g_nmaps = 0;

static dspqueue_t g_q = 0;
static unsigned int g_qtid = 0;
static uint8_t g_qstack[16384] __attribute__((aligned(64)));

static void q_loop(void *arg) {
    (void)arg;
    uint8_t msg[64];
    for (;;) {
        uint32_t fl = 0, nb = 0, ml = 0;
        int rc = dspqueue_read(g_q, &fl, 0, &nb, 0, sizeof(msg), &ml, msg, 0xffffffffu);
        if (rc != 0) break;
        if (ml >= 4 && *(uint32_t *)msg == 0xDEADu) {
            dspqueue_write(g_q, 1 /*MESSAGE*/, 0, 0, 4, msg, 0xffffffffu);
            break;
        }
        uint32_t resp = (*(uint32_t *)msg) + 1u;
        dspqueue_write(g_q, 1 /*MESSAGE*/, 0, 0, 4, (const uint8_t *)&resp, 0xffffffffu);
    }
    if (qurt_thread_exit) qurt_thread_exit(0);
}

__attribute__((visibility("default")))
int npu_probe2_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {
    (void)_h;
    switch (REMOTE_SCALARS_METHOD(_sc)) {
        case 0: {
            uint32_t idx = REMOTE_SCALARS_INBUFS(_sc) + REMOTE_SCALARS_OUTBUFS(_sc) + REMOTE_SCALARS_INHANDLES(_sc);
            if (REMOTE_SCALARS_OUTHANDLES(_sc) >= 1) _pra[idx].h64 = 0xCAFE7902ULL;
            return 0;
        }
        case 1: {
            if (g_qtid && qurt_thread_join) { int st = 0; qurt_thread_join(g_qtid, &st); g_qtid = 0; }
            if (g_q && dspqueue_close) { dspqueue_close(g_q); g_q = 0; }
            for (int i = 0; i < g_nmaps; i++) {
                if (g_maps[i] && HAP_munmap2) HAP_munmap2(g_maps[i], g_szs[i]);
                g_maps[i] = 0;
            }
            g_nmaps = 0;
            return 0;
        }
        case 2: { /* noop ping */
            uint32_t *in = (uint32_t *)_pra[0].buf.pv;
            uint32_t *out = (uint32_t *)_pra[1].buf.pv;
            out[0] = in[0] + 1;
            return 0;
        }
        case 3: { /* import dspqueue and start thread */
            uint64_t qid = *(uint64_t *)_pra[0].buf.pv;
            uint32_t *out = (uint32_t *)_pra[1].buf.pv;
            if (!dspqueue_import) { out[0] = 0xdead0001u; return 0; }
            int rc = dspqueue_import(qid, 0, 0, 0, &g_q);
            out[0] = (uint32_t)rc;
            if (rc == 0) {
                int prio = (qurt_thread_get_id && qurt_thread_get_priority) ? qurt_thread_get_priority(qurt_thread_get_id()) : 100;
                if (prio > 10) prio -= 10;
                qurt_thread_attr_t attr; my_attr_init(&attr);
                attr.name[0]='q'; attr.name[1]=0;
                attr.stack_addr = g_qstack; attr.stack_size = sizeof(g_qstack); attr.priority = (uint16_t)prio;
                qurt_thread_create(&g_qtid, &attr, q_loop, 0);
            }
            return 0;
        }
        case 4: { /* map/unmap */
            uint32_t *in = (uint32_t *)_pra[0].buf.pv;
            uint32_t *out = (uint32_t *)_pra[1].buf.pv;
            if (in[0] == 1) {
                for (int i = 0; i < g_nmaps; i++) {
                    if (g_maps[i] && HAP_munmap2) HAP_munmap2(g_maps[i], g_szs[i]);
                    g_maps[i] = 0;
                }
                g_nmaps = 0; out[0] = 0; out[1] = 0; return 0;
            }
            void *va = HAP_mmap2 ? HAP_mmap2(0, (size_t)in[2], 3, 0, (int)in[1], 0) : (void *)-1;
            if (va != (void *)-1 && va != 0) {
                if (g_nmaps < MAX_MAPS) { g_maps[g_nmaps] = va; g_szs[g_nmaps] = (size_t)in[2]; g_nmaps++; }
                out[0] = 0; out[1] = (uint32_t)(uintptr_t)va;
            } else {
                out[0] = 0xffffffffu; out[1] = 0;
            }
            return 0;
        }
        default: return -1;
    }
}
