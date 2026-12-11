#include <stdint.h>
#include <stddef.h>

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;

typedef struct {
    void *pv;
    size_t nLen;
} remote_buf;

typedef struct {
    int fd;
    uint32_t offset;
} remote_dma_handle;

typedef union {
    remote_buf buf;
    remote_handle h;
    remote_handle64 h64;
    remote_dma_handle dma;
} remote_arg;

#define REMOTE_SCALARS_METHOD(sc)    (((sc) >> 24) & 0x1f)
#define REMOTE_SCALARS_INBUFS(sc)    (((sc) >> 16) & 0xff)
#define REMOTE_SCALARS_OUTBUFS(sc)   (((sc) >> 8)  & 0xff)
#define REMOTE_SCALARS_INHANDLES(sc) (((sc) >> 4)  & 0x0f)
#define REMOTE_SCALARS_OUTHANDLES(sc)((sc) & 0x0f)

typedef int32_t hvx_v32i __attribute__((__vector_size__(128), __aligned__(128)));

/* Method 2: scalar int32 vector add (out[i] = a[i] + b[i]) */
static int do_vec_add_scalar(uint32_t sc, remote_arg *pra) {
    if (REMOTE_SCALARS_INBUFS(sc) != 2 || REMOTE_SCALARS_OUTBUFS(sc) != 1)
        return -1;
    const int32_t *a = (const int32_t *)pra[0].buf.pv;
    const int32_t *b = (const int32_t *)pra[1].buf.pv;
    int32_t *out = (int32_t *)pra[2].buf.pv;
    size_t n = pra[0].buf.nLen / sizeof(int32_t);
    if (pra[1].buf.nLen / sizeof(int32_t) < n) n = pra[1].buf.nLen / sizeof(int32_t);
    if (pra[2].buf.nLen / sizeof(int32_t) < n) n = pra[2].buf.nLen / sizeof(int32_t);
    for (size_t i = 0; i < n; i++) {
        out[i] = a[i] + b[i] + 1000; /* +1000 watermark proving Hexagon ran it */
    }
    return 0;
}

/* Method 3: HVX 128-byte (1024-bit = 32x int32 per instruction!) vector add */
static int do_vec_add_hvx(uint32_t sc, remote_arg *pra) {
    if (REMOTE_SCALARS_INBUFS(sc) != 2 || REMOTE_SCALARS_OUTBUFS(sc) != 1)
        return -1;
    const uint8_t *pa = (const uint8_t *)pra[0].buf.pv;
    const uint8_t *pb = (const uint8_t *)pra[1].buf.pv;
    uint8_t *po = (uint8_t *)pra[2].buf.pv;
    size_t bytes = pra[0].buf.nLen;
    if (pra[1].buf.nLen < bytes) bytes = pra[1].buf.nLen;
    if (pra[2].buf.nLen < bytes) bytes = pra[2].buf.nLen;

    size_t nvec = bytes / 128;
    const hvx_v32i *va = (const hvx_v32i *)pa;
    const hvx_v32i *vb = (const hvx_v32i *)pb;
    hvx_v32i *vo = (hvx_v32i *)po;
    for (size_t i = 0; i < nvec; i++) {
        vo[i] = __builtin_HEXAGON_V6_vaddw_128B(va[i], vb[i]);
    }
    return 0;
}

__attribute__((visibility("default")))
int hello_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {
    (void)_h;
    uint32_t method = REMOTE_SCALARS_METHOD(_sc);
    switch (method) {
        case 0: { /* open */
            uint32_t in_total = REMOTE_SCALARS_INBUFS(_sc) + REMOTE_SCALARS_OUTBUFS(_sc) + REMOTE_SCALARS_INHANDLES(_sc);
            if (REMOTE_SCALARS_OUTHANDLES(_sc) >= 1) {
                _pra[in_total].h64 = 0xCAFE0001ULL;
            }
            return 0;
        }
        case 1: /* close */
            return 0;
        case 2:
            return do_vec_add_scalar(_sc, _pra);
        case 3:
            return do_vec_add_hvx(_sc, _pra);
        default:
            return -1;
    }
}
