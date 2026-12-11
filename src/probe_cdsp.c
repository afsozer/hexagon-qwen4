#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CDSP_DOMAIN_ID 3

enum handle_control_req_id {
    DSPRPC_RESERVED = 0,
    DSPRPC_CONTROL_LATENCY = 1,
    DSPRPC_GET_DSP_INFO = 2,
    DSPRPC_CONTROL_WAKELOCK = 3,
    DSPRPC_GET_DOMAIN = 4,
};

enum session_control_req_id {
    FASTRPC_RESERVED_1 = 0,
    FASTRPC_THREAD_PARAMS = 1,
    DSPRPC_CONTROL_UNSIGNED_MODULE = 2,
};

enum remote_dsp_attributes {
    DOMAIN_SUPPORT = 0,
    UNSIGNED_PD_SUPPORT = 1,
    HVX_SUPPORT_64B = 2,
    HVX_SUPPORT_128B = 3,
    VTCM_PAGE = 4,
    VTCM_COUNT = 5,
    ARCH_VER = 6,
    HMX_SUPPORT_DEPTH = 7,
    HMX_SUPPORT_SPATIAL = 8,
    ASYNC_FASTRPC_SUPPORT = 9,
    STATUS_NOTIFICATION_SUPPORT = 10,
    MCID_MULTICAST = 11,
    DSP_IMAGE_CONFIG = 14,
};

typedef struct remote_dsp_capability {
    uint32_t domain;
    uint32_t attribute_ID;
    uint32_t capability;
} remote_dsp_capability_t;

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

typedef int (*fn_remote_handle_control)(uint32_t req, void *data, uint32_t datalen);
typedef int (*fn_remote_session_control)(uint32_t req, void *data, uint32_t datalen);
typedef void (*fn_rpcmem_init)(void);
typedef void (*fn_rpcmem_deinit)(void);
typedef void *(*fn_rpcmem_alloc)(int heapid, uint32_t flags, int size);
typedef void (*fn_rpcmem_free)(void *po);
typedef int (*fn_rpcmem_to_fd)(void *po);

static const char *attr_name(uint32_t id) {
    switch (id) {
        case DOMAIN_SUPPORT: return "DOMAIN_SUPPORT";
        case UNSIGNED_PD_SUPPORT: return "UNSIGNED_PD_SUPPORT";
        case HVX_SUPPORT_64B: return "HVX_SUPPORT_64B";
        case HVX_SUPPORT_128B: return "HVX_SUPPORT_128B";
        case VTCM_PAGE: return "VTCM_PAGE";
        case VTCM_COUNT: return "VTCM_COUNT";
        case ARCH_VER: return "ARCH_VER";
        case HMX_SUPPORT_DEPTH: return "HMX_SUPPORT_DEPTH";
        case HMX_SUPPORT_SPATIAL: return "HMX_SUPPORT_SPATIAL";
        case ASYNC_FASTRPC_SUPPORT: return "ASYNC_FASTRPC_SUPPORT";
        case STATUS_NOTIFICATION_SUPPORT: return "STATUS_NOTIFICATION_SUPPORT";
        case MCID_MULTICAST: return "MCID_MULTICAST";
        case DSP_IMAGE_CONFIG: return "DSP_IMAGE_CONFIG";
        default: return "UNKNOWN";
    }
}

int main(void) {
    void *lib = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW);
    if (!lib) {
        fprintf(stderr, "dlopen failed: %s\n", dlerror());
        return 1;
    }
    printf("Loaded /vendor/lib64/libcdsprpc.so OK\n");

    fn_remote_handle_control handle_ctrl = (fn_remote_handle_control)dlsym(lib, "remote_handle_control");
    fn_remote_session_control sess_ctrl = (fn_remote_session_control)dlsym(lib, "remote_session_control");
    fn_rpcmem_init rpcmem_init = (fn_rpcmem_init)dlsym(lib, "rpcmem_init");
    fn_rpcmem_deinit rpcmem_deinit = (fn_rpcmem_deinit)dlsym(lib, "rpcmem_deinit");
    fn_rpcmem_alloc rpcmem_alloc = (fn_rpcmem_alloc)dlsym(lib, "rpcmem_alloc");
    fn_rpcmem_free rpcmem_free = (fn_rpcmem_free)dlsym(lib, "rpcmem_free");
    fn_rpcmem_to_fd rpcmem_to_fd = (fn_rpcmem_to_fd)dlsym(lib, "rpcmem_to_fd");

    if (!handle_ctrl || !sess_ctrl) {
        fprintf(stderr, "dlsym failed\n");
        return 2;
    }

    uint32_t attrs[] = {
        DOMAIN_SUPPORT, UNSIGNED_PD_SUPPORT, HVX_SUPPORT_64B, HVX_SUPPORT_128B,
        VTCM_PAGE, VTCM_COUNT, ARCH_VER, HMX_SUPPORT_DEPTH, HMX_SUPPORT_SPATIAL,
        ASYNC_FASTRPC_SUPPORT, STATUS_NOTIFICATION_SUPPORT, DSP_IMAGE_CONFIG
    };

    printf("\n=== CDSP CAPABILITIES (domain=%d) ===\n", CDSP_DOMAIN_ID);
    for (size_t i = 0; i < sizeof(attrs) / sizeof(attrs[0]); i++) {
        remote_dsp_capability_t cap = { CDSP_DOMAIN_ID, attrs[i], 0 };
        int rc = handle_ctrl(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
        printf("  %-28s rc=0x%08x  val=%u (0x%x)\n",
               attr_name(attrs[i]), (unsigned)rc, cap.capability, cap.capability);
    }

    printf("\n=== ENABLE UNSIGNED PD ===\n");
    struct remote_rpc_control_unsigned_module umod = { CDSP_DOMAIN_ID, 1 };
    int rc = sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &umod, sizeof(umod));
    printf("  DSPRPC_CONTROL_UNSIGNED_MODULE(CDSP, 1) -> rc=0x%08x (%d)\n", (unsigned)rc, rc);

    if (rpcmem_init && rpcmem_alloc && rpcmem_free && rpcmem_to_fd) {
        printf("\n=== RPCMEM TEST ===\n");
        rpcmem_init();
        void *p = rpcmem_alloc(25 /* RPCMEM_HEAP_ID_SYSTEM */, 1 /* RPCMEM_DEFAULT_FLAGS */, 4096);
        printf("  rpcmem_alloc(4096) -> ptr=%p fd=%d\n", p, p ? rpcmem_to_fd(p) : -1);
        if (p) rpcmem_free(p);
        rpcmem_deinit();
    }

    dlclose(lib);
    return 0;
}
