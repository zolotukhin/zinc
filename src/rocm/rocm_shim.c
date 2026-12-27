// ROCm/HIP implementation of ZINC's accelerator C ABI.
//
// The Zig CUDA orchestration is intentionally API-agnostic above cuda_shim.h:
// buffers, pipelines, commands, and graph handles are opaque. Implementing the
// same ABI here lets ROCm reuse the mature model loader and forward scheduler
// while hipRTC compiles the portable subset of src/shaders/cuda/kernels.cu.

#include "cuda_shim.h"

#include <hip/hip_version.h>

// ROCm 10.2.0's HIP calls itself 7.17. ZINC refuses to run on an older one by
// the same rule (hipTooOld in cuda/device.zig).
#if HIP_VERSION < 71700000
#error "ZINC needs ROCm 10.2.0 or newer. Set ROCM_PATH to it, or build with -Dbackend=vulkan."
#endif

#include <hip/hip_runtime_api.h>
#include <hip/hip_ext.h>
#include <hipblas/hipblas.h>

#include "rocm_compile.h"

#include <dlfcn.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <threads.h>

#define MAX_DISPATCH_BUFS 32

// The kernel sources of rocm_create_pipeline: kernels.cu with its companions, and
// the engines that have a file of their own.
#define ROCM_MODULES 4

typedef struct LtState LtState;
static void lt_free(CudaCtx* ctx);
typedef struct DirectQueue DirectQueue; // rocm_direct.h

struct CudaCtx {
    int device;
    // NULL until something needs them (open_stream, open_blas).
    hipStream_t stream;
    hipblasHandle_t hipblas;
    hipDeviceProp_t props;
    hipModule_t modules[ROCM_MODULES]; // loaded or compiled when their first pipeline is created
    atomic_int execution_failed;
    LtState* lt; // tuned hipBLASLt GEMMs (rocm_hgemm_tuned), NULL when off
    // rocm_dispatch_beside: its stream, and the events that order it with `stream`.
    hipStream_t beside;
    hipEvent_t beside_start, beside_done;
    // rocm_direct_launches: whether launches take the direct queue, that
    // queue (NULL until it is needed), and whether opening it failed before.
    int direct;
    DirectQueue* dq;
    int dq_refused;
    int hip_busy;  // work may be left on HIP's streams
    int capturing; // a HIP graph records the stream
};

// What one rocm_map_pages put at byte `at` of its buffer.
typedef struct {
    hipMemGenericAllocationHandle_t memory;
    size_t at, size;
} Pages;

struct CudaBuf {
    void* dptr;
    size_t size;
    void* host;
    int owns;
    int owns_host;
    // rocm_reserve_buffer: dptr is only addresses; the memory behind them.
    int reserved;
    Pages* pages;
    uint32_t n_pages, cap_pages;
    // Behind those: unmapped, but not free yet (rocm_unmap_ranges).
    uint32_t n_leaving;
};

struct CudaPipe {
    hipFunction_t fn;
    hipModule_t owned_module;
    char* name;
    uint32_t static_shared;
    // For the direct queue: 0 not looked up yet, 1 found, -1 HIP only.
    int direct;
    uint64_t object;
    uint32_t group_size, private_size, args_size;
};

struct CudaCmd {
    CudaCtx* ctx;
    hipStream_t stream;
    hipEvent_t event;
    uint64_t ticket; // the direct queue's completion packet, 0 for none
};

struct CudaGraph {
    hipGraphExec_t exec;
    int have_exec;
};

static _Thread_local char g_err[2048];

static void set_err(const char* where, const char* what) {
    snprintf(g_err, sizeof g_err, "%s: %s", where, what ? what : "(null)");
    fprintf(stderr, "[rocm_shim] %s\n", g_err);
}

static int hip_ok(hipError_t result, const char* where) {
    if (result == hipSuccess) return 1;
    set_err(where, hipGetErrorString(result));
    return 0;
}

uint32_t rocm_runtime_version(void) {
    int version = 0;
    return hipRuntimeGetVersion(&version) == hipSuccess ? (uint32_t)version : 0;
}

const char* cuda_last_error(void) {
    return g_err;
}

int cuda_execution_failed(CudaCtx* ctx) {
    return !ctx || ctx->execution_failed;
}

static int execution_ok(CudaCtx* ctx, hipError_t result, const char* where) {
    if (hip_ok(result, where)) return 1;
    if (ctx) ctx->execution_failed = 1;
    return 0;
}

#include "rocm_direct.h"

static int open_stream(CudaCtx* ctx) {
    return ctx->stream || (execution_ok(ctx, hipSetDevice(ctx->device), "hipSetDevice") &&
                           execution_ok(ctx, hipStreamCreateWithFlags(&ctx->stream, hipStreamNonBlocking), "hipStreamCreateWithFlags"));
}

static hipblasHandle_t open_blas(CudaCtx* ctx) {
    if (!ctx->hipblas && open_stream(ctx)) {
        if (hipblasCreate(&ctx->hipblas) == HIPBLAS_STATUS_SUCCESS) hipblasSetStream(ctx->hipblas, ctx->stream);
        else ctx->hipblas = NULL;
    }
    return ctx->hipblas;
}

// Wait for the direct queue.
static void direct_idle(void) {
#ifdef ZINC_ROCM_DIRECT
    if (direct_ctx) direct_wait(direct_ctx, direct_ticket(direct_ctx));
#endif
}

// Call before anything goes on one of HIP's streams: the launches on the
// direct queue come first.
static void hip_turn(CudaCtx* ctx) {
    direct_idle();
    open_stream(ctx);
    ctx->hip_busy = 1;
}

// Wait for HIP's streams.
static int hip_idle(CudaCtx* ctx, const char* where) {
    if (ctx->stream && !execution_ok(ctx, hipStreamSynchronize(ctx->stream), where)) return 0;
    if (ctx->beside && !execution_ok(ctx, hipStreamSynchronize(ctx->beside), where)) return 0;
    ctx->hip_busy = 0;
    return 1;
}

// Whether the next launch or copy takes the direct queue; HIP's streams are
// idle then.
static int direct_turn(CudaCtx* ctx) {
#ifdef ZINC_ROCM_DIRECT
    if (!ctx->direct || ctx->capturing || !direct_open(ctx)) return 0;
    if (ctx->hip_busy) {
        if (!hip_idle(ctx, "hipStreamSynchronize(direct)")) return 0;
        ctx->dq->fresh = 1;
    }
    return 1;
#else
    (void)ctx;
    return 0;
#endif
}

int rocm_direct_launches(CudaCtx* ctx, int on) {
    if (!ctx) return 0;
    static int forced = -2; // ZINC_ROCM_DIRECT: 0 never, 2 always
    if (forced == -2) {
        const char* env = getenv("ZINC_ROCM_DIRECT");
        forced = env && env[0] ? atoi(env) : 1;
    }
    ctx->direct = forced == 0 ? 0 : forced == 2 ? 1 : on;
#ifdef ZINC_ROCM_DIRECT
    return ctx->direct && direct_open(ctx);
#else
    return 0;
#endif
}

uint64_t rocm_fill(CudaCtx* ctx, CudaBuf* buf, const void* src, size_t size, uint64_t after) {
#ifdef ZINC_ROCM_DIRECT
    if (ctx && buf && size <= buf->size && !ctx->execution_failed && direct_turn(ctx)) return direct_fill(ctx, buf->dptr, src, size, after);
#endif
    return 0;
}

void rocm_first_read(CudaCtx* ctx, uint64_t number) {
#ifdef ZINC_ROCM_DIRECT
    if (ctx && ctx->dq && number) ctx->dq->arriving = &ctx->dq->fill[number % DIRECT_FILLS];
#endif
}

void rocm_last_read(CudaCtx* ctx, uint64_t number) {
#ifdef ZINC_ROCM_DIRECT
    if (ctx && ctx->dq && number) ctx->dq->reading = &ctx->dq->fill[number % DIRECT_FILLS];
#endif
}

void rocm_read_fill(CudaCtx* ctx, uint64_t number) {
    rocm_first_read(ctx, number);
    rocm_last_read(ctx, number);
}

void rocm_end_fills(CudaCtx* ctx) {
#ifdef ZINC_ROCM_DIRECT
    if (!ctx || !ctx->dq) return;
    direct_idle();
    direct_end_fills(ctx);
#endif
}

// ---- Device lifecycle -------------------------------------------------------

CudaCtx* cuda_init(int device_index) {
    g_err[0] = 0;

    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || device_index < 0 || device_index >= count) {
        return NULL; // callers probe ascending ordinals; out-of-range is normal
    }
    if (!hip_ok(hipSetDevice(device_index), "hipSetDevice")) return NULL;

    CudaCtx* ctx = (CudaCtx*)calloc(1, sizeof *ctx);
    if (!ctx) {
        set_err("cuda_init", "out of memory");
        return NULL;
    }
    ctx->device = device_index;
    atomic_init(&ctx->execution_failed, 0);
    if (!hip_ok(hipGetDeviceProperties(&ctx->props, device_index), "hipGetDeviceProperties")) {
        free(ctx);
        return NULL;
    }
    ctx->hip_busy = 1;
    rocm_direct_launches(ctx, 0);
    return ctx;
}

void rocm_open(CudaCtx* ctx) {
    // Without hipBLAS, prefill takes portable kernels.
    if (ctx) open_blas(ctx);
}

// Give back rocBLAS's workspace, 32 MiB at the start. A call that needs more
// than is left makes it larger again.
static void shrink_blas_workspace(CudaCtx* ctx) {
    typedef int (*GetSize)(void*, size_t*);
    typedef int (*SetSize)(void*, size_t);
    GetSize get = (GetSize)dlsym(RTLD_DEFAULT, "rocblas_get_device_memory_size");
    SetSize set = (SetSize)dlsym(RTLD_DEFAULT, "rocblas_set_device_memory_size");
    size_t bytes = 0;
    if (ctx->hipblas && get && set && get(ctx->hipblas, &bytes) == 0 && bytes == (size_t)32 << 20) set(ctx->hipblas, (size_t)1 << 20);
}

void rocm_open_small(CudaCtx* ctx, int blas) {
    if (!ctx || hipSetDevice(ctx->device) != hipSuccess) return;
    if (ctx->hipblas && !blas) {
        hipblasDestroy(ctx->hipblas);
        ctx->hipblas = NULL;
    }
    // The first queue that sees more than 8 times 140 MiB free makes the
    // runtime set that much aside for scratch memory, for good. So the queues
    // open here, while something else holds the rest of the card. HIP does not
    // see what a desktop has there: do not push that out.
    void* rest = NULL;
    size_t free_bytes = 0, total_bytes = 0;
    const size_t leave = (size_t)1080 << 20;
    if (!ctx->stream && hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess && free_bytes > leave) {
        // Linux takes up to 0.2 s after a server's end to free its memory, and
        // the next one often starts sooner. Other programs keep theirs.
        int waits = 0;
        while (free_bytes - leave + rocm_memory_in_use(ctx) > total_bytes && waits < 50) {
            thrd_sleep(&(struct timespec){.tv_nsec = 20 * 1000 * 1000}, NULL);
            ++waits;
        }
        if (waits < 50 && hipMalloc(&rest, free_bytes - leave) != hipSuccess) rest = NULL;
    }
    open_stream(ctx);
    if (blas && open_blas(ctx)) shrink_blas_workspace(ctx);
#ifdef ZINC_ROCM_DIRECT
    if (!blas) direct_open(ctx);
#endif
    if (!rest) return;
    // The driver gets memory back a little after HIP. Weights that need it
    // sooner would push a desktop's memory out of the card.
    const uint64_t held = rocm_memory_in_use(ctx);
    hipFree(rest);
    for (int waits = 0; waits < 100 && rocm_memory_in_use(ctx) + (free_bytes - leave) / 2 > held; ++waits)
        thrd_sleep(&(struct timespec){.tv_nsec = 5 * 1000 * 1000}, NULL);
}

void cuda_destroy(CudaCtx* ctx) {
    if (!ctx) return;
    hipSetDevice(ctx->device);
    direct_idle();
#ifdef ZINC_ROCM_DIRECT
    direct_free(ctx);
#endif
    if (ctx->stream) hipStreamSynchronize(ctx->stream);
    if (ctx->beside) hipStreamSynchronize(ctx->beside);
    if (ctx->beside_start) hipEventDestroy(ctx->beside_start);
    if (ctx->beside_done) hipEventDestroy(ctx->beside_done);
    if (ctx->beside) hipStreamDestroy(ctx->beside);
    for (int i = 0; i < ROCM_MODULES; ++i)
        if (ctx->modules[i]) hipModuleUnload(ctx->modules[i]);
    lt_free(ctx);
    if (ctx->hipblas) hipblasDestroy(ctx->hipblas);
    if (ctx->stream) hipStreamDestroy(ctx->stream);
    free(ctx);
}

uint64_t cuda_total_memory(CudaCtx* ctx) {
    return ctx ? (uint64_t)ctx->props.totalGlobalMem : 0;
}

uint64_t cuda_free_memory(CudaCtx* ctx) {
    if (!ctx) return 0;
    hipSetDevice(ctx->device);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) return 0;
    return (uint64_t)free_bytes;
}

uint64_t rocm_memory_in_use(CudaCtx* ctx) {
    char bus[32], path[96];
    if (!ctx || hipDeviceGetPCIBusId(bus, sizeof bus, ctx->device) != hipSuccess) return 0;
    snprintf(path, sizeof path, "/sys/bus/pci/devices/%s/mem_info_vram_used", bus);
    FILE* f = fopen(path, "r");
    if (!f) return 0;
    unsigned long long used = 0;
    if (fscanf(f, "%llu", &used) != 1) used = 0;
    fclose(f);
    return used;
}

uint32_t cuda_sm_count(CudaCtx* ctx) {
    return ctx ? (uint32_t)ctx->props.multiProcessorCount : 0;
}

// Whether the kernel module builds for this GPU. Its integer matrix GEMMs are
// RDNA4 instructions, and it compiles as one, so on any other target nothing
// would run. Zig's side of the rule: rocmKernelsBuildFor (src/cuda/device.zig).
static int kernels_build_for(const CudaCtx* ctx) {
    return strncmp(ctx->props.gcnArchName, "gfx120", 6) == 0;
}

uint32_t cuda_compute_capability(CudaCtx* ctx) {
    if (!ctx) return 0;
    if (!kernels_build_for(ctx)) return 1; // below any card that can run ZINC
    // CudaDevice.initBest ranks this value. CU count selects the discrete GPU
    // over an integrated adapter, while the cap keeps NVIDIA cubin loading off.
    uint32_t cus = (uint32_t)ctx->props.multiProcessorCount;
    return cus > 88 ? 88 : (cus ? cus : 1);
}

uint32_t cuda_max_threads_per_block(CudaCtx* ctx) {
    return ctx ? (uint32_t)ctx->props.maxThreadsPerBlock : 0;
}

uint32_t cuda_max_shared_mem_per_block(CudaCtx* ctx) {
    if (!ctx) return 0;
    int value = 0;
    if (hipDeviceGetAttribute(&value, hipDeviceAttributeMaxSharedMemoryPerBlock, ctx->device) != hipSuccess) {
        return (uint32_t)ctx->props.sharedMemPerBlock;
    }
    return (uint32_t)value;
}

uint32_t cuda_warp_size(CudaCtx* ctx) {
    return ctx ? (uint32_t)ctx->props.warpSize : 0;
}

void cuda_device_name(CudaCtx* ctx, char* out, size_t cap) {
    if (!out || cap == 0) return;
    if (!ctx) {
        out[0] = 0;
        return;
    }
    snprintf(out, cap, "%s [%s]", ctx->props.name, ctx->props.gcnArchName);
    out[cap - 1] = 0;
}

void cuda_device_arch(CudaCtx* ctx, char* out, size_t cap) {
    if (!out || cap == 0) return;
    if (!ctx) {
        out[0] = 0;
        return;
    }
    snprintf(out, cap, "%s", ctx->props.gcnArchName);
    out[cap - 1] = 0;
}

// ---- Buffer management ------------------------------------------------------

CudaBuf* cuda_create_buffer(CudaCtx* ctx, size_t size) {
    if (!ctx) return NULL;
    hipSetDevice(ctx->device);
    CudaBuf* buf = (CudaBuf*)calloc(1, sizeof *buf);
    if (!buf) {
        set_err("cuda_create_buffer", "out of memory");
        return NULL;
    }
    if (!hip_ok(hipMalloc(&buf->dptr, size ? size : 1), "hipMalloc")) {
        size_t free_bytes = 0, total_bytes = 0;
        if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
            fprintf(stderr, "[rocm_shim] allocation failed: requested=%zu bytes, free=%zu bytes, total=%zu bytes\n",
                    size, free_bytes, total_bytes);
        }
        free(buf);
        return NULL;
    }
    buf->size = size;
    buf->owns = 1;
    return buf;
}

CudaBuf* cuda_create_buffer_staged(CudaCtx* ctx, size_t size, void** cpu_ptr) {
    CudaBuf* buf = cuda_create_buffer(ctx, size);
    if (!buf) return NULL;
    if (!hip_ok(hipHostMalloc(&buf->host, size ? size : 1, hipHostMallocDefault), "hipHostMalloc")) {
        cuda_free_buffer(buf);
        return NULL;
    }
    buf->owns_host = 1;
    if (cpu_ptr) *cpu_ptr = buf->host;
    return buf;
}

CudaBuf* cuda_upload_mmap(CudaCtx* ctx, const void* host_ptr, size_t size) {
    CudaBuf* buf = cuda_create_buffer(ctx, size);
    if (!buf) return NULL;
    if (!cuda_copy_mmap(ctx, buf, host_ptr, size)) {
        cuda_free_buffer(buf);
        return NULL;
    }
    return buf;
}

CudaBuf* cuda_upload_host_weights(CudaCtx* ctx, const void* host_ptr, size_t size) {
    if (!ctx || !host_ptr) return NULL;
    hipSetDevice(ctx->device);
    CudaBuf* buf = (CudaBuf*)calloc(1, sizeof *buf);
    if (!buf) {
        set_err("cuda_upload_host_weights", "out of memory");
        return NULL;
    }
    // Non-coherent: the weights never change after this copy, so the GPU may
    // cache them between the reads of one kernel.
    if (!hip_ok(hipHostMalloc(&buf->host, size ? size : 1, hipHostMallocMapped | hipHostMallocNonCoherent), "hipHostMalloc(weights)")) {
        free(buf);
        return NULL;
    }
    buf->owns_host = 1;
    if (!hip_ok(hipHostGetDevicePointer(&buf->dptr, buf->host, 0), "hipHostGetDevicePointer(weights)")) {
        cuda_free_buffer(buf);
        return NULL;
    }
    memcpy(buf->host, host_ptr, size);
    buf->size = size;
    return buf;
}

CudaBuf* rocm_reserve_buffer(CudaCtx* ctx, size_t size) {
    if (!ctx || !hip_ok(hipSetDevice(ctx->device), "hipSetDevice")) return NULL;
    CudaBuf* buf = (CudaBuf*)calloc(1, sizeof *buf);
    if (!buf) {
        set_err("rocm_reserve_buffer", "out of memory");
        return NULL;
    }
    if (!hip_ok(hipMemAddressReserve(&buf->dptr, size, 0, NULL, 0), "hipMemAddressReserve")) {
        free(buf);
        return NULL;
    }
    buf->size = size;
    buf->reserved = 1;
    return buf;
}

int rocm_map_pages(CudaCtx* ctx, CudaBuf* buf, size_t at, size_t size, void** cpu_ptr) {
    if (!ctx || !buf || !buf->reserved || at > buf->size || size > buf->size - at) {
        set_err("rocm_map_pages", "outside the reserved buffer");
        return 0;
    }
    if (!hip_ok(hipSetDevice(ctx->device), "hipSetDevice")) return 0;
    if (buf->n_pages == buf->cap_pages) {
        const uint32_t cap = buf->cap_pages ? 2 * buf->cap_pages : 4;
        Pages* pages = (Pages*)realloc(buf->pages, cap * sizeof *pages);
        if (!pages) {
            set_err("rocm_map_pages", "out of memory");
            return 0;
        }
        buf->pages = pages;
        buf->cap_pages = cap;
    }
    char* const where = (char*)buf->dptr + at;
    hipMemAllocationProp prop = {0};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = cpu_ptr ? hipMemLocationTypeHost : hipMemLocationTypeDevice;
    prop.location.id = cpu_ptr ? 0 : ctx->device;
    Pages part = {.at = at, .size = size};
    if (!hip_ok(hipMemCreate(&part.memory, size, &prop, 0), "hipMemCreate")) return 0;
    if (!hip_ok(hipMemMap(where, size, 0, part.memory, 0), "hipMemMap")) {
        hipMemRelease(part.memory);
        return 0;
    }
    buf->pages[buf->n_pages++] = part;
    // The device reads both kinds of memory, and the CPU fills its own.
    for (int by_cpu = 0; by_cpu <= (cpu_ptr != NULL); by_cpu++) {
        hipMemAccessDesc access = {0};
        access.location.type = by_cpu ? hipMemLocationTypeHost : hipMemLocationTypeDevice;
        access.location.id = by_cpu ? 0 : ctx->device;
        access.flags = hipMemAccessFlagsProtReadWrite;
        if (!hip_ok(hipMemSetAccess(where, size, &access, 1), "hipMemSetAccess")) {
            hipMemUnmap(where, size);
            hipMemRelease(part.memory);
            buf->n_pages--;
            return 0;
        }
    }
    if (cpu_ptr) *cpu_ptr = where;
    return 1;
}

// Make the GPU forget where unmapped pages were.
//
// hipMemUnmap clears their entries in the page table, but on Linux before 7.4
// the GPU keeps the translations it has cached (amdgpu_vm_tlb_flush in the
// amdgpu driver does nothing for page tables that the CPU writes, as it does
// where it reaches all of the video memory). The next pages at the same
// addresses would then be read and written in the old ones' memory. An
// ordinary allocation takes the compute driver's own way to map memory, which
// flushes what is due and waits for it. (Registering one page of ours again
// and again does not: the driver sees that it is mapped already.)
static int flush_translations(void) {
    void* page = NULL;
    if (!hip_ok(hipHostMalloc(&page, 4096, hipHostMallocDefault), "hipHostMalloc(flush)")) return 0;
    hipHostFree(page);
    return 1;
}

void rocm_unmap_ranges(CudaCtx* ctx, const RocmRange* ranges, uint32_t n) {
    if (ctx && !hip_ok(hipSetDevice(ctx->device), "hipSetDevice")) return;
    direct_idle();
    // As hipFree does, and hipMemUnmap does not.
    hip_ok(hipDeviceSynchronize(), "hipDeviceSynchronize");
    int any = 0;
    for (uint32_t r = 0; r < n; r++) {
        CudaBuf* buf = ranges[r].buf;
        if (!buf) continue;
        uint32_t kept = 0;
        for (uint32_t i = 0; i < buf->n_pages; i++) {
            const Pages part = buf->pages[i];
            if (part.at >= ranges[r].at && part.at < ranges[r].end) {
                hip_ok(hipMemUnmap((char*)buf->dptr + part.at, part.size), "hipMemUnmap");
                continue;
            }
            // Swapped, not overwritten: the unmapped ones gather behind the kept ones, and in
            // front of those that an earlier range of the same buffer has left there.
            buf->pages[i] = buf->pages[kept];
            buf->pages[kept++] = part;
        }
        buf->n_leaving += buf->n_pages - kept;
        any |= kept < buf->n_pages;
        buf->n_pages = kept;
    }
    if (!any) return;
    const int flushed = flush_translations();
    // Without that the memory stays allocated: nobody else may get it now.
    if (!flushed && ctx) ctx->execution_failed = 1;
    for (uint32_t r = 0; r < n; r++) {
        CudaBuf* buf = ranges[r].buf;
        if (!buf) continue;
        for (uint32_t i = 0; flushed && i < buf->n_leaving; i++) hip_ok(hipMemRelease(buf->pages[buf->n_pages + i].memory), "hipMemRelease");
        buf->n_leaving = 0;
    }
}

void rocm_unmap_pages(CudaCtx* ctx, CudaBuf* buf, size_t at, size_t end) {
    const RocmRange range = {buf, at, end};
    rocm_unmap_ranges(ctx, &range, 1);
}

int cuda_copy_mmap(CudaCtx* ctx, CudaBuf* buf, const void* host_ptr, size_t size) {
    if (!ctx || !buf || size > buf->size) return 0;
    if (!hip_ok(hipSetDevice(ctx->device), "hipSetDevice")) return 0;
    hip_turn(ctx);
    // Not plain hipMemcpy, whose stream would open a hardware queue of its own.
    return hip_ok(hipMemcpyWithStream(buf->dptr, host_ptr, size, hipMemcpyHostToDevice, ctx->stream), "hipMemcpyWithStream(mmap)");
}

CudaBuf* cuda_alias_buffer(CudaBuf* base, size_t offset, size_t size) {
    if (!base || offset > base->size || size > base->size - offset) {
        set_err("cuda_alias_buffer", "view exceeds parent buffer");
        return NULL;
    }
    CudaBuf* buf = (CudaBuf*)calloc(1, sizeof *buf);
    if (!buf) {
        set_err("cuda_alias_buffer", "out of memory");
        return NULL;
    }
    buf->dptr = (void*)((unsigned char*)base->dptr + offset);
    buf->size = size;
    // calloc left owns and owns_host at zero: only the view wrapper is owned.
    return buf;
}

uint64_t cuda_buffer_device_ptr(CudaBuf* buf) {
    return buf ? (uint64_t)(uintptr_t)buf->dptr : 0;
}

void cuda_upload(CudaCtx* ctx, CudaBuf* buf, const void* src, size_t size) {
    if (!ctx || !buf || ctx->execution_failed) return;
#ifdef ZINC_ROCM_DIRECT
    if (direct_turn(ctx) && direct_upload(ctx, buf->dptr, src, size)) return;
#endif
    hip_turn(ctx);
    if (!execution_ok(ctx, hipMemcpyAsync(buf->dptr, src, size, hipMemcpyHostToDevice, ctx->stream), "hipMemcpyAsync(H2D)")) return;
    execution_ok(ctx, hipStreamSynchronize(ctx->stream), "hipStreamSynchronize(H2D)");
}

void cuda_download(CudaCtx* ctx, CudaBuf* buf, void* dst, size_t size) {
    if (!ctx || !buf || ctx->execution_failed) return;
#ifdef ZINC_ROCM_DIRECT
    if (direct_turn(ctx) && direct_download(ctx, ctx->dq->landing, buf->dptr, size)) {
        if (direct_wait(ctx, direct_ticket(ctx))) memcpy(dst, ctx->dq->landing, size);
        return;
    }
#endif
    hip_turn(ctx);
    if (!execution_ok(ctx, hipMemcpyAsync(dst, buf->dptr, size, hipMemcpyDeviceToHost, ctx->stream), "hipMemcpyAsync(D2H)")) return;
    execution_ok(ctx, hipStreamSynchronize(ctx->stream), "hipStreamSynchronize(D2H)");
}

void cuda_upload_async(CudaCtx* ctx, CudaBuf* buf, const void* src, size_t size) {
    if (!ctx || !buf || ctx->execution_failed) return;
#ifdef ZINC_ROCM_DIRECT
    if (direct_turn(ctx) && direct_upload(ctx, buf->dptr, src, size)) return;
#endif
    hip_turn(ctx);
    execution_ok(ctx, hipMemcpyAsync(buf->dptr, src, size, hipMemcpyHostToDevice, ctx->stream), "hipMemcpyAsync(H2D)");
}

void cuda_download_async(CudaCtx* ctx, CudaBuf* buf, void* dst, size_t size) {
    if (!ctx || !buf || ctx->execution_failed) return;
#ifdef ZINC_ROCM_DIRECT
    if (direct_turn(ctx) && direct_download(ctx, dst, buf->dptr, size)) return;
#endif
    hip_turn(ctx);
    execution_ok(ctx, hipMemcpyAsync(dst, buf->dptr, size, hipMemcpyDeviceToHost, ctx->stream), "hipMemcpyAsync(D2H)");
}

void* cuda_alloc_host(size_t size) {
    void* ptr = NULL;
    if (!hip_ok(hipHostMalloc(&ptr, size ? size : 1, hipHostMallocDefault), "hipHostMalloc")) return NULL;
    return ptr;
}

void cuda_free_host(void* ptr) {
    if (!ptr) return;
    direct_idle();
    hipHostFree(ptr);
}

void cuda_free_buffer(CudaBuf* buf) {
    if (!buf) return;
    // hipFree waits for HIP's streams only.
    if ((buf->owns && buf->dptr) || (buf->owns_host && buf->host)) direct_idle();
    // Alias handles leave the production allocation alive when released.
    if (buf->owns && buf->dptr) hipFree(buf->dptr);
    if (buf->owns_host && buf->host) hipHostFree(buf->host);
    if (buf->reserved) {
        rocm_unmap_pages(NULL, buf, 0, buf->size);
        hipMemAddressFree(buf->dptr, buf->size);
        free(buf->pages);
    }
    free(buf);
}

// ---- Pipeline management (hipRTC) ------------------------------------------

// Kernels that were compiled when ZINC was built (rocm_offer_kernels).
typedef struct {
    const char* arch;
    const char* kernels;
    size_t size;
} Offer;
static Offer offers[4 * ROCM_MODULES];
static int n_offers;

void rocm_offer_kernels(const char* arch, const void* kernels, size_t size) {
    if (size <= sizeof(uint64_t) || n_offers == (int)(sizeof offers / sizeof offers[0])) return;
    offers[n_offers++] = (Offer){.arch = arch, .kernels = kernels, .size = size};
}

// The built-in code object for `source` on this GPU, or NULL. A copy to free: in the
// binary it has no alignment.
static char* offered_code(const CudaCtx* ctx, const char* source, size_t* size) {
    const char* compile = getenv("ZINC_ROCM_COMPILE_KERNELS");
    if (n_offers == 0 || (compile && strcmp(compile, "1") == 0)) return NULL;
    const uint64_t hash = rocm_source_hash(source);
    for (int i = 0; i < n_offers; i++) {
        if (strcmp(offers[i].arch, ctx->props.gcnArchName) != 0 || memcmp(offers[i].kernels, &hash, sizeof hash) != 0) continue;
        *size = offers[i].size - sizeof hash;
        char* code = (char*)malloc(*size);
        if (code) memcpy(code, offers[i].kernels + sizeof hash, *size);
        return code;
    }
    return NULL;
}

// While the compiler works for longer than its cache takes to answer, say so once.
typedef struct {
    mtx_t lock;
    cnd_t ended;
    int over;
} CompileNotice;

static int compile_notice(void* arg) {
    CompileNotice* n = arg;
    struct timespec until;
    timespec_get(&until, TIME_UTC);
    until.tv_sec += 3;
    mtx_lock(&n->lock);
    while (!n->over && cnd_timedwait(&n->ended, &n->lock, &until) == thrd_success) {}
    if (!n->over) fprintf(stderr, "info(rocm): Compiling the GPU kernels. This takes a minute or more, at the first start of a version only.\n");
    mtx_unlock(&n->lock);
    return 0;
}

static char* compile_with_notice(const char* source, const char* arch, const char* const* opts, uint32_t n_opts, size_t* size) {
    CompileNotice notice = {.over = 0};
    thrd_t thread;
    mtx_init(&notice.lock, mtx_plain);
    cnd_init(&notice.ended);
    const int noticed = thrd_create(&thread, compile_notice, &notice) == thrd_success;
    char* code = rocm_compile(source, arch, opts, n_opts, size, set_err);
    if (noticed) {
        mtx_lock(&notice.lock);
        notice.over = 1;
        cnd_signal(&notice.ended);
        mtx_unlock(&notice.lock);
        thrd_join(thread, NULL);
    }
    cnd_destroy(&notice.ended);
    mtx_destroy(&notice.lock);
    return code;
}

static int load_kernel_module(CudaCtx* ctx, hipModule_t* module, const char* source,
                              const char* const* extra_opts, uint32_t n_extra_opts) {
    if (*module) return 1;
    if (!kernels_build_for(ctx)) {
        char what[256];
        snprintf(what, sizeof what, "they need RDNA4 (gfx1200 or gfx1201) and this GPU is %s; use ZINC's Vulkan build on it", ctx->props.gcnArchName);
        set_err("ROCm kernels", what);
        return 0;
    }

    size_t code_size = 0;
    char* code = n_extra_opts ? NULL : offered_code(ctx, source, &code_size);
    if (code) {
        const hipError_t loaded = hipModuleLoadData(module, code);
        free(code);
        if (loaded == hipSuccess) return 1;
        *module = NULL;
        fprintf(stderr, "warning(rocm): the built-in GPU kernels do not load (%s); compiling them instead\n", hipGetErrorString(loaded));
    }
    code = compile_with_notice(source, ctx->props.gcnArchName, extra_opts, n_extra_opts, &code_size);
    if (!code) return 0;
    const char* dump_path = getenv("ZINC_ROCM_DUMP_CODE");
    if (dump_path && dump_path[0]) {
        FILE* dump = fopen(dump_path, "wb");
        if (dump) {
            fwrite(code, 1, code_size, dump);
            fclose(dump);
        }
    }
    hipError_t load_result = hipModuleLoadData(module, code);
    free(code);
    return hip_ok(load_result, "hipModuleLoadData");
}

static CudaPipe* create_pipeline(CudaCtx* ctx, hipModule_t* module, const char* source, const char* fn_name,
                                 const char* const* opts, uint32_t n_opts) {
    hipSetDevice(ctx->device);
    if (!load_kernel_module(ctx, module, source, opts, n_opts)) return NULL;

    CudaPipe* pipe = (CudaPipe*)calloc(1, sizeof *pipe);
    if (!pipe) {
        set_err("cuda_create_pipeline", "out of memory");
        return NULL;
    }
    if (!hip_ok(hipModuleGetFunction(&pipe->fn, *module, fn_name), fn_name)) {
        free(pipe);
        return NULL;
    }
    pipe->name = (char*)malloc(strlen(fn_name) + 1);
    int static_shared = 0;
    hipFuncGetAttribute(&static_shared, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, pipe->fn);
    pipe->static_shared = (uint32_t)static_shared;
    if (pipe->name) strcpy(pipe->name, fn_name);
    if (getenv("ZINC_ROCM_KERNEL_ATTRS") && strstr(fn_name, "wmma_i8")) {
        int regs = 0, local = 0, shared = 0, max_threads = 0;
        hipFuncGetAttribute(&regs, HIP_FUNC_ATTRIBUTE_NUM_REGS, pipe->fn);
        hipFuncGetAttribute(&local, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, pipe->fn);
        hipFuncGetAttribute(&shared, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, pipe->fn);
        hipFuncGetAttribute(&max_threads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, pipe->fn);
        fprintf(stderr, "[rocm_shim] %s: regs=%d local=%d shared=%d max_threads=%d\n",
                fn_name, regs, local, shared, max_threads);
    }
    return pipe;
}

CudaPipe* cuda_create_pipeline(CudaCtx* ctx, const char* source, const char* fn_name,
                               const char* const* opts, uint32_t n_opts) {
    if (!ctx || !source || !fn_name) return NULL;
    return create_pipeline(ctx, &ctx->modules[0], source, fn_name, opts, n_opts);
}

CudaPipe* rocm_create_pipeline(CudaCtx* ctx, uint32_t module, const char* source, const char* fn_name) {
    if (!ctx || module >= ROCM_MODULES || !source || !fn_name) return NULL;
    return create_pipeline(ctx, &ctx->modules[module], source, fn_name, NULL, 0);
}

CudaPipe* cuda_create_pipeline_from_image(CudaCtx* ctx, const void* image, size_t image_size,
                                          const char* fn_name) {
    (void)image_size;
    if (!ctx || !image || !fn_name) return NULL;
    hipModule_t module = NULL;
    if (!hip_ok(hipModuleLoadData(&module, image), "hipModuleLoadData(image)")) return NULL;
    CudaPipe* pipe = (CudaPipe*)calloc(1, sizeof *pipe);
    if (!pipe) {
        hipModuleUnload(module);
        return NULL;
    }
    if (!hip_ok(hipModuleGetFunction(&pipe->fn, module, fn_name), fn_name)) {
        hipModuleUnload(module);
        free(pipe);
        return NULL;
    }
    pipe->owned_module = module;
    int static_shared = 0;
    hipFuncGetAttribute(&static_shared, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, pipe->fn);
    pipe->static_shared = (uint32_t)static_shared;
    pipe->name = (char*)malloc(strlen(fn_name) + 1);
    if (pipe->name) strcpy(pipe->name, fn_name);
    return pipe;
}

static uint32_t function_attribute(CudaPipe* pipe, hipFunction_attribute attr) {
    if (!pipe) return 0;
    int value = 0;
    if (hipFuncGetAttribute(&value, attr, pipe->fn) != hipSuccess) return 0;
    return (uint32_t)value;
}

uint32_t cuda_pipeline_max_threads(CudaPipe* pipe) {
    return function_attribute(pipe, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
}

uint32_t cuda_pipeline_shared_mem(CudaPipe* pipe) {
    return function_attribute(pipe, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES);
}

void cuda_pipeline_set_max_dynamic_shared(CudaPipe* pipe, uint32_t bytes) {
    if (pipe) hipFuncSetAttribute(pipe->fn, (hipFuncAttribute)HIP_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)bytes);
}

void cuda_free_pipeline(CudaPipe* pipe) {
    if (!pipe) return;
    if (pipe->owned_module) hipModuleUnload(pipe->owned_module);
    free(pipe->name);
    free(pipe); // hipRTC module ownership belongs to CudaCtx
}

// ---- Command submission -----------------------------------------------------

CudaCmd* cuda_begin_command(CudaCtx* ctx) {
    if (!ctx || ctx->execution_failed) return NULL;
    CudaCmd* cmd = (CudaCmd*)calloc(1, sizeof *cmd);
    if (!cmd) {
        set_err("cuda_begin_command", "out of memory");
        return NULL;
    }
    if (!open_stream(ctx)) {
        free(cmd);
        return NULL;
    }
    cmd->stream = ctx->stream;
    cmd->ctx = ctx;
    return cmd;
}

static void dispatch_launch(CudaCmd* cmd, CudaPipe* pipe,
                            const uint32_t grid[3], const uint32_t block[3],
                            CudaBuf** bufs, uint32_t n_bufs,
                            const void* push_data, size_t push_size, uint32_t shared_bytes,
                            int unordered) {
    if (!cmd || !pipe || n_bufs > MAX_DISPATCH_BUFS) {
        set_err("cuda_dispatch", "invalid dispatch");
        if (cmd) cmd->ctx->execution_failed = 1;
        return;
    }
    if (cmd->ctx->execution_failed) return;
    const size_t shared_limit = cmd->ctx->props.sharedMemPerBlock;
    if ((size_t)pipe->static_shared + shared_bytes > shared_limit) {
        set_err(pipe->name, "static plus dynamic shared memory exceeds device limit");
        cmd->ctx->execution_failed = 1;
        return;
    }
    void* device_ptrs[MAX_DISPATCH_BUFS];
    void* args[MAX_DISPATCH_BUFS + 1];
    for (uint32_t i = 0; i < n_bufs; ++i) {
        device_ptrs[i] = bufs[i]->dptr;
        args[i] = &device_ptrs[i];
    }
    uint32_t n_args = n_bufs;
    if (push_data) args[n_args++] = (void*)push_data;
    (void)n_args;
#ifdef ZINC_ROCM_DIRECT
    // A launch beside the stream (rocm_dispatch_beside) has a stream of its own.
    if (cmd->stream == cmd->ctx->stream && direct_turn(cmd->ctx) &&
        direct_launch(cmd->ctx, pipe, grid, block, device_ptrs, n_bufs, push_data, push_size, shared_bytes, !unordered))
        return;
    if (cmd->ctx->dq && (cmd->ctx->dq->arriving || cmd->ctx->dq->reading)) { // HIP's stream does not wait for a fill
        set_err(pipe->name, "a launch that reads a fill has to take the direct queue");
        cmd->ctx->execution_failed = 1;
        return;
    }
#endif
    hip_turn(cmd->ctx);

    const char* timing_filter = getenv("ZINC_ROCM_TIME_KERNEL");
    const int time_kernel = timing_filter && pipe->name && strstr(pipe->name, timing_filter);
    hipEvent_t start = NULL, stop = NULL;
    if (time_kernel && hipEventCreate(&start) == hipSuccess && hipEventCreate(&stop) == hipSuccess)
        hipEventRecord(start, cmd->stream);

    // hipExtAnyOrderLaunch clears the dispatch packet's barrier bit, so the
    // kernel may start while the launches since the last ordered one still
    // run. Global sizes are in work-items.
    const hipError_t launch_result = unordered
        ? hipExtModuleLaunchKernel(pipe->fn,
                                   grid[0] * block[0], grid[1] * block[1], grid[2] * block[2],
                                   block[0], block[1], block[2],
                                   shared_bytes, cmd->stream, args, NULL, NULL, NULL, hipExtAnyOrderLaunch)
        : hipModuleLaunchKernel(pipe->fn,
                                grid[0], grid[1], grid[2],
                                block[0], block[1], block[2],
                                shared_bytes, cmd->stream, args, NULL);
    if (!execution_ok(cmd->ctx, launch_result, unordered ? "hipExtModuleLaunchKernel" : "hipModuleLaunchKernel")) {
        fprintf(stderr, "[rocm_shim] kernel=%s grid=%u,%u,%u block=%u,%u,%u shared=%u\n",
                pipe->name ? pipe->name : "unknown", grid[0], grid[1], grid[2],
                block[0], block[1], block[2], shared_bytes);
    }

    if (start && stop) {
        hipEventRecord(stop, cmd->stream);
        execution_ok(cmd->ctx, hipEventSynchronize(stop), "hipEventSynchronize(timing)");
        float ms = 0.0f;
        hipEventElapsedTime(&ms, start, stop);
        fprintf(stderr, "[rocm_time] %s %.4f ms grid=%ux%u\n",
                pipe->name, ms, grid[0], grid[1]);
    }
    if (start) hipEventDestroy(start);
    if (stop) hipEventDestroy(stop);
}

void cuda_dispatch(CudaCmd* cmd, CudaPipe* pipe,
                   const uint32_t grid[3], const uint32_t block[3],
                   CudaBuf** bufs, uint32_t n_bufs,
                   const void* push_data, size_t push_size,
                   uint32_t shared_bytes) {
    dispatch_launch(cmd, pipe, grid, block, bufs, n_bufs, push_data, push_size, shared_bytes, 0);
}

void rocm_dispatch_unordered(CudaCmd* cmd, CudaPipe* pipe,
                             const uint32_t grid[3], const uint32_t block[3],
                             CudaBuf** bufs, uint32_t n_bufs,
                             const void* push_data, size_t push_size,
                             uint32_t shared_bytes) {
    // A captured stream keeps the ordinary launch: graphs order their nodes.
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    const int capturing = cmd && hipStreamIsCapturing(cmd->stream, &capture) == hipSuccess &&
                          capture != hipStreamCaptureStatusNone;
    dispatch_launch(cmd, pipe, grid, block, bufs, n_bufs, push_data, push_size, shared_bytes, !capturing);
}

void rocm_dispatch_beside(CudaCmd* cmd, CudaPipe* pipe,
                          const uint32_t grid[3], const uint32_t block[3],
                          CudaBuf** bufs, uint32_t n_bufs,
                          const void* push_data, size_t push_size,
                          uint32_t shared_bytes) {
    if (!cmd || cmd->ctx->execution_failed) return;
    CudaCtx* ctx = cmd->ctx;
    if (!ctx->beside) {
        // Open the direct queue before this stream makes its own: RDNA4 has four
        // hardware slots for compute queues, and a process with both has five.
        // The other way round, every prompt that copies Qwen4's experts beside
        // its launches took 5% longer (R9700), until the process ended.
        const int direct = ctx->direct;
        rocm_direct_launches(ctx, 1);
        ctx->direct = direct;
    }
    hip_turn(ctx);
    if ((!ctx->beside && !execution_ok(ctx, hipStreamCreateWithFlags(&ctx->beside, hipStreamNonBlocking), "hipStreamCreateWithFlags(beside)")) ||
        (!ctx->beside_start && !execution_ok(ctx, hipEventCreateWithFlags(&ctx->beside_start, hipEventDisableTiming), "hipEventCreateWithFlags(beside)")) ||
        (!ctx->beside_done && !execution_ok(ctx, hipEventCreateWithFlags(&ctx->beside_done, hipEventDisableTiming), "hipEventCreateWithFlags(beside)")) ||
        !execution_ok(ctx, hipEventRecord(ctx->beside_start, cmd->stream), "hipEventRecord(beside)") ||
        !execution_ok(ctx, hipStreamWaitEvent(ctx->beside, ctx->beside_start, 0), "hipStreamWaitEvent(beside)"))
        return;
    CudaCmd beside = *cmd;
    beside.stream = ctx->beside;
    dispatch_launch(&beside, pipe, grid, block, bufs, n_bufs, push_data, push_size, shared_bytes, 0);
    execution_ok(ctx, hipEventRecord(ctx->beside_done, ctx->beside), "hipEventRecord(beside)");
}

void rocm_join_beside(CudaCmd* cmd) {
    if (cmd && cmd->ctx->beside_done && !cmd->ctx->execution_failed) {
        hip_turn(cmd->ctx);
        execution_ok(cmd->ctx, hipStreamWaitEvent(cmd->stream, cmd->ctx->beside_done, 0), "hipStreamWaitEvent(join)");
    }
}

void cuda_barrier(CudaCmd* cmd) {
    (void)cmd; // a single HIP stream is ordered
}

int rocm_commit_and_wait_checked(CudaCmd* cmd) {
    if (!cmd) return 0;
    CudaCtx* ctx = cmd->ctx;
    int ok = 1;
#ifdef ZINC_ROCM_DIRECT
    if (ctx->dq) ok = direct_wait(ctx, direct_ticket(ctx));
#endif
    if (ctx->hip_busy) ok = hip_idle(ctx, "hipStreamSynchronize(command)") && ok;
    ok = ok && !ctx->execution_failed;
    if (cmd->event) hipEventDestroy(cmd->event);
    free(cmd);
    return ok;
}

void cuda_commit_and_wait(CudaCmd* cmd) {
    (void)rocm_commit_and_wait_checked(cmd);
}

void cuda_commit_async(CudaCmd* cmd) {
    if (!cmd) return;
#ifdef ZINC_ROCM_DIRECT
    if (cmd->ctx->dq) cmd->ticket = direct_ticket(cmd->ctx);
#endif
    if (!cmd->ctx->hip_busy) return;
    if (!cmd->event &&
        !execution_ok(cmd->ctx, hipEventCreateWithFlags(&cmd->event, hipEventDisableTiming), "hipEventCreateWithFlags"))
        return;
    execution_ok(cmd->ctx, hipEventRecord(cmd->event, cmd->stream), "hipEventRecord");
}

void cuda_wait(CudaCmd* cmd) {
    if (!cmd) return;
#ifdef ZINC_ROCM_DIRECT
    if (cmd->ticket) direct_wait(cmd->ctx, cmd->ticket);
#endif
    if (cmd->event) {
        execution_ok(cmd->ctx, hipEventSynchronize(cmd->event), "hipEventSynchronize");
        hipEventDestroy(cmd->event);
    } else if (!cmd->ticket || cmd->ctx->hip_busy) {
        // Preserve correctness if event creation failed in commit_async.
        execution_ok(cmd->ctx, hipStreamSynchronize(cmd->stream), "hipStreamSynchronize(wait)");
    }
    free(cmd);
}

void cuda_release_completed(CudaCmd* cmd) {
    if (!cmd) return;
    if (cmd->event) hipEventDestroy(cmd->event);
    free(cmd);
}

// ---- Tuned hipBLASLt algorithms for Qwen4's prefill GEMMs -------------------
//
// hipblasGemmEx takes one algorithm per shape from hipBLASLt's heuristic. For
// the F16 projections of Qwen4's prefill (y[N,M] = x[N,K] . w[M,K]^T, F32 out,
// beta 0) a faster algorithm exists at most token counts N. Over N 16-400 the
// survey measured 16-31% less time for 8192x2048, 17-23% for 4096x2048 and
// 33-38% for the shared expert's 2048x512 (still 55-62% at N 400-4096).
// lt_table (below) names it per (M, K, N range), measured on gfx1201 with
// ROCm 10.2's hipBLASLt by tools/rocm_lt_gemm_survey.cpp and checked at every
// N it covers, against hipblasGemmEx and for bit-identical repeats, by
// tools/validate_rocm_lt_gemm.c.
//
// Deliberate numerics change: these algorithms sum in a different order than
// hipblasGemmEx's choice, so prefill logits move in the last bits, as any
// other GEMM blocking would. The choice is a fixed function of (M, K, N) and
// the library build, never timed at run time, so a prompt runs the same
// kernels every time. No workspace (so no split-K reduction across
// workgroups); every row was checked for identical repeats. Off another GPU or
// hipBLASLt build, or for a shape, beta or N outside the table, the GEMM is
// hipblasGemmEx's as before. Only engines that ask for it (Qwen4) use it.
//
// hipBLASLt comes in with dlopen: hipBLAS already loads it, so this adds no
// build or link dependency (dlopen is in glibc's libc.so.6 since 2.34; the
// ROCm build already needs GLIBC_2.36 symbols). rocm_lt_abi.h declares the
// calls, copied from ROCm 10.2.0's hipblaslt.h and checked against it at
// compile time by tools/check_rocm_lt_abi.cpp. rocm_hgemm_tuned refuses any
// other hipBLASLt version or git revision before calling anything that takes
// one of those structures.

#include "rocm_lt_abi.h"
#include "rocm_lt_table.h" // LtRow, LT_TABLE_VERSION, LT_TABLE_REVISION, LT_TABLE_ARCH, lt_table[]

// The pool a row's index is looked up in: the union of the heuristic's top
// LT_POOL_COUNT algorithms at these N, as the survey built it.
static const unsigned lt_pool_ns[] = {16, 32, 64, 128, 256, 512, 1024, 2048, 4096};
enum { LT_POOL_COUNT = 64, LT_POOL_MAX = 384, LT_MIN_N = 16, LT_MAX_N = 4096, LT_FAMILIES = 16 };

typedef struct {
    unsigned M, K, n;
    LtLayout a, b, c;
    int count;
    int32_t index[LT_POOL_MAX];
    LtAlgo algo[LT_POOL_MAX];
} LtFamily;

#define LT_FIELD(field, type, symbol) type field;
struct LtState {
    void* lib;
    LT_API(LT_FIELD)
    LtHandle handle;
    LtDesc desc;
    LtPref pref;
    uint64_t calls;
    int families;
    LtFamily family[LT_FAMILIES];
};
#undef LT_FIELD

static void lt_free(CudaCtx* ctx) {
    LtState* lt = ctx ? ctx->lt : NULL;
    if (!lt) return;
    for (int i = 0; i < lt->families; ++i) {
        LtFamily* f = &lt->family[i];
        if (f->a) lt->layout_destroy(f->a);
        if (f->b) lt->layout_destroy(f->b);
        if (f->c) lt->layout_destroy(f->c);
    }
    if (lt->pref) lt->pref_destroy(lt->pref);
    if (lt->desc) lt->desc_destroy(lt->desc);
    if (lt->handle) lt->destroy(lt->handle);
    if (lt->lib) dlclose(lt->lib);
    free(lt);
    ctx->lt = NULL;
}

// Build the pool of family (M, K): every algorithm the heuristic returns at
// the pool N. The heuristic is deterministic for one hipBLASLt build, so this
// is the set the survey timed. Returns 0 if any call fails.
static int lt_build_family(LtState* lt, LtFamily* f, unsigned M, unsigned K) {
    memset(f, 0, sizeof *f);
    f->M = M;
    f->K = K;
    if (lt->layout_create(&f->a, HIP_R_16F, K, M, K) != HIPBLAS_STATUS_SUCCESS) { f->a = NULL; return 0; }
    LtHeuristic h[LT_POOL_COUNT];
    for (size_t p = 0; p < sizeof lt_pool_ns / sizeof lt_pool_ns[0]; ++p) {
        const unsigned n = lt_pool_ns[p];
        LtLayout b = NULL, c = NULL;
        int got = 0;
        const int ok = lt->layout_create(&b, HIP_R_16F, K, n, K) == HIPBLAS_STATUS_SUCCESS &&
                       lt->layout_create(&c, HIP_R_32F, M, n, M) == HIPBLAS_STATUS_SUCCESS &&
                       lt->heuristic(lt->handle, lt->desc, f->a, b, c, c, lt->pref, LT_POOL_COUNT, h, &got) ==
                           HIPBLAS_STATUS_SUCCESS;
        for (int r = 0; ok && r < got && f->count < LT_POOL_MAX; ++r) {
            if (h[r].state != HIPBLAS_STATUS_SUCCESS) continue;
            int32_t index;
            memcpy(&index, h[r].algo.data, sizeof index); // hipblaslt_ext::getIndexFromAlgo
            int seen = 0;
            for (int j = 0; j < f->count && !seen; ++j) seen = f->index[j] == index;
            if (seen) continue;
            f->index[f->count] = index;
            f->algo[f->count] = h[r].algo;
            f->count++;
        }
        if (b) lt->layout_destroy(b);
        if (c) lt->layout_destroy(c);
        if (!ok) return 0;
    }
    return 1;
}

static LtFamily* lt_family(LtState* lt, unsigned M, unsigned K) {
    for (int i = 0; i < lt->families; ++i)
        if (lt->family[i].M == M && lt->family[i].K == K) return &lt->family[i];
    return NULL;
}

static const LtAlgo* lt_pool_algo(const LtFamily* f, int32_t index) {
    for (int j = 0; j < f->count; ++j)
        if (f->index[j] == index) return &f->algo[j];
    return NULL;
}

// Turn the table on (enable != 0) or off for this context. Returns 1 when it
// is on; 0 when off or unavailable. *library_version gets the loaded
// hipBLASLt's version (0 when it could not be loaded).
int rocm_hgemm_tuned(CudaCtx* ctx, int enable, int* library_version) {
    if (library_version) *library_version = 0;
    if (!ctx) return 0;
    lt_free(ctx);
    if (!enable) return 0;
    LtState* lt = (LtState*)calloc(1, sizeof *lt);
    if (!lt) return 0;
    ctx->lt = lt;
    lt->lib = dlopen("libhipblaslt.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lt->lib) { lt_free(ctx); return 0; }
    // POSIX dlsym returns object pointers that may be converted to function
    // pointers; memcpy keeps strict C compilers quiet about it.
#define LT_LOAD(field, type, symbol)         \
    {                                        \
        void* fn = dlsym(lt->lib, #symbol);  \
        if (!fn) { lt_free(ctx); return 0; } \
        memcpy(&lt->field, &fn, sizeof fn);  \
    }
    LT_API(LT_LOAD)
#undef LT_LOAD
    // The table and rocm_lt_abi.h hold for the hipBLASLt build and GPU they
    // were taken from only: check those first, with calls that take nothing
    // but the handle and a plain pointer.
    if (lt->create(&lt->handle) != HIPBLAS_STATUS_SUCCESS) { lt->handle = NULL; lt_free(ctx); return 0; }
    int version = 0;
    char revision[256] = {0};
    if (lt->version(lt->handle, &version) != HIPBLAS_STATUS_SUCCESS) version = 0;
    if (library_version) *library_version = version;
    if (version != LT_TABLE_VERSION || lt->revision(lt->handle, revision) != HIPBLAS_STATUS_SUCCESS ||
        strcmp(revision, LT_TABLE_REVISION) != 0 ||
        strncmp(ctx->props.gcnArchName, LT_TABLE_ARCH, strlen(LT_TABLE_ARCH)) != 0) {
        lt_free(ctx);
        return 0;
    }
    const int32_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N; // attribute data: int32_t
    const uint64_t no_workspace = 0;                   // attribute data: uint64_t
    if (lt->desc_create(&lt->desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
        lt->desc_set(lt->desc, LT_DESC_TRANSA, &ta, sizeof ta) != HIPBLAS_STATUS_SUCCESS ||
        lt->desc_set(lt->desc, LT_DESC_TRANSB, &tb, sizeof tb) != HIPBLAS_STATUS_SUCCESS ||
        lt->pref_create(&lt->pref) != HIPBLAS_STATUS_SUCCESS ||
        lt->pref_set(lt->pref, LT_PREF_MAX_WORKSPACE_BYTES, &no_workspace, sizeof no_workspace) !=
            HIPBLAS_STATUS_SUCCESS) {
        lt_free(ctx);
        return 0;
    }
    // Every family's pool now, and every row's algorithm found in it: all of
    // the table or none of it, so whether a GEMM runs from the table never
    // depends on a later failure.
    for (size_t i = 0; i < sizeof lt_table / sizeof lt_table[0]; ++i) {
        const LtRow* r = &lt_table[i];
        LtFamily* f = lt_family(lt, r->M, r->K);
        if (!f) {
            if (lt->families == LT_FAMILIES) { lt_free(ctx); return 0; }
            f = &lt->family[lt->families++];
            if (!lt_build_family(lt, f, r->M, r->K)) { lt_free(ctx); return 0; }
        }
        if (!lt_pool_algo(f, r->index)) { lt_free(ctx); return 0; }
    }
    return 1;
}

static const LtRow* lt_row(unsigned M, unsigned K, unsigned N) {
    for (size_t i = 0; i < sizeof lt_table / sizeof lt_table[0]; ++i) {
        const LtRow* r = &lt_table[i];
        if (r->M == M && r->K == K && N >= r->n_lo && N <= r->n_hi) return r;
    }
    return NULL;
}

// The table's GEMM, or 0 to leave it to hipblasGemmEx. The b and c layouts
// are kept for the last N: a prefill chunk's GEMMs of one shape share it, so
// they are remade at most once per chunk.
static int lt_hgemm(CudaCtx* ctx, unsigned M, unsigned N, unsigned K, CudaBuf* W, CudaBuf* A, CudaBuf* Y, float beta) {
    LtState* lt = ctx->lt;
    if (!lt || beta != 0.0f || N < LT_MIN_N || N > LT_MAX_N) return 0;
    const LtRow* row = lt_row(M, K, N);
    if (!row) return 0;
    LtFamily* f = lt_family(lt, M, K);
    const LtAlgo* algo = f ? lt_pool_algo(f, row->index) : NULL;
    if (!algo) return 0;
    if (f->n != N) {
        if (f->b) lt->layout_destroy(f->b);
        if (f->c) lt->layout_destroy(f->c);
        f->b = f->c = NULL;
        f->n = 0;
        if (lt->layout_create(&f->b, HIP_R_16F, K, N, K) != HIPBLAS_STATUS_SUCCESS) { f->b = NULL; return 0; }
        if (lt->layout_create(&f->c, HIP_R_32F, M, N, M) != HIPBLAS_STATUS_SUCCESS) { f->c = NULL; return 0; }
        f->n = N;
    }
    const float one = 1.0f, zero = 0.0f;
    if (lt->matmul(lt->handle, lt->desc, &one, W->dptr, f->a, A->dptr, f->b, &zero, Y->dptr, f->c, Y->dptr, f->c,
                   algo, NULL, 0, ctx->stream) != HIPBLAS_STATUS_SUCCESS)
        return 0;
    lt->calls++;
    return 1;
}

uint64_t rocm_hgemm_tuned_calls(CudaCtx* ctx) {
    return ctx && ctx->lt ? ctx->lt->calls : 0;
}

// ---- hipBLAS ---------------------------------------------------------------

void cuda_cublas_hgemm(CudaCtx* ctx, unsigned M, unsigned N, unsigned K,
                       CudaBuf* W, CudaBuf* A, CudaBuf* Y, float beta) {
    if (ctx && ctx->execution_failed) return;
    if (!ctx || !open_blas(ctx) || !W || !A || !Y) {
        if (ctx) ctx->execution_failed = 1;
        set_err("cuda_cublas_hgemm", "hipBLAS unavailable");
        return;
    }
    hip_turn(ctx);
    if (lt_hgemm(ctx, M, N, K, W, A, Y, beta)) return;
    const float alpha = 1.0f;
    hipblasStatus_t status = hipblasGemmEx(
        ctx->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        (int)M, (int)N, (int)K,
        &alpha, W->dptr, HIP_R_16F, (int)K,
        A->dptr, HIP_R_16F, (int)K,
        &beta, Y->dptr, HIP_R_32F, (int)M,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    if (status != HIPBLAS_STATUS_SUCCESS) { ctx->execution_failed = 1; set_err("hipblasGemmEx", "failed"); }
}

void cuda_cublas_hgemm_strided_batched(CudaCtx* ctx, unsigned trans_a, unsigned trans_b,
                                       unsigned M, unsigned N, unsigned K,
                                       CudaBuf* A, size_t a_offset, unsigned lda, int64_t stride_a,
                                       CudaBuf* B, size_t b_offset, unsigned ldb, int64_t stride_b,
                                       CudaBuf* C, size_t c_offset, unsigned ldc, int64_t stride_c,
                                       unsigned batch_count, float beta) {
    if (ctx && ctx->execution_failed) return;
    if (!ctx || !open_blas(ctx) || !A || !B || !C) {
        if (ctx) ctx->execution_failed = 1;
        set_err("cuda_cublas_hgemm_strided_batched", "hipBLAS unavailable");
        return;
    }
    hip_turn(ctx);
    const float alpha = 1.0f;
    const void* ap = (const void*)((const char*)A->dptr + a_offset);
    const void* bp = (const void*)((const char*)B->dptr + b_offset);
    void* cp = (void*)((char*)C->dptr + c_offset);
    hipblasStatus_t status = hipblasGemmStridedBatchedEx(
        ctx->hipblas,
        trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N,
        trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N,
        (int)M, (int)N, (int)K,
        &alpha, ap, HIP_R_16F, (int)lda, (hipblasStride)stride_a,
        bp, HIP_R_16F, (int)ldb, (hipblasStride)stride_b,
        &beta, cp, HIP_R_32F, (int)ldc, (hipblasStride)stride_c,
        (int)batch_count, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    if (status != HIPBLAS_STATUS_SUCCESS) { ctx->execution_failed = 1; set_err("hipblasGemmStridedBatchedEx", "failed"); }
}

void cuda_cublas_sgemm_strided_batched(CudaCtx* ctx, unsigned trans_a, unsigned trans_b,
                                       unsigned M, unsigned N, unsigned K,
                                       CudaBuf* A, size_t a_offset, unsigned lda, int64_t stride_a,
                                       CudaBuf* B, size_t b_offset, unsigned ldb, int64_t stride_b,
                                       CudaBuf* C, size_t c_offset, unsigned ldc, int64_t stride_c,
                                       unsigned batch_count, float beta) {
    if (ctx && ctx->execution_failed) return;
    if (!ctx || !open_blas(ctx) || !A || !B || !C) {
        if (ctx) ctx->execution_failed = 1;
        set_err("cuda_cublas_sgemm_strided_batched", "hipBLAS unavailable");
        return;
    }
    hip_turn(ctx);
    const float alpha = 1.0f;
    const float* ap = (const float*)((const char*)A->dptr + a_offset);
    const float* bp = (const float*)((const char*)B->dptr + b_offset);
    float* cp = (float*)((char*)C->dptr + c_offset);
    hipblasStatus_t status = hipblasSgemmStridedBatched(
        ctx->hipblas,
        trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N,
        trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N,
        (int)M, (int)N, (int)K,
        &alpha, ap, (int)lda, (hipblasStride)stride_a,
        bp, (int)ldb, (hipblasStride)stride_b,
        &beta, cp, (int)ldc, (hipblasStride)stride_c,
        (int)batch_count);
    if (status != HIPBLAS_STATUS_SUCCESS) { ctx->execution_failed = 1; set_err("hipblasSgemmStridedBatched", "failed"); }
}

int rocm_try_sgemm(CudaCtx* ctx, unsigned rows, unsigned cols, unsigned count, unsigned panel,
                   CudaBuf* weights, CudaBuf* input, CudaBuf* output) {
    if (!ctx || !open_blas(ctx) || !weights || !input || !output || !panel) return 0;
    hip_turn(ctx);
    const float one = 1.0f, zero = 0.0f;
    // Keep the GEMM shape for each panel. The selected hipBLAS kernel and
    // the order of FP32 accumulation can change with the number of columns.
    unsigned first = 0;
    while (first < count) {
        const unsigned n = count - first < panel ? count - first : panel;
        const float* x = (const float*)input->dptr + (size_t)first * cols;
        float* y = (float*)output->dptr + (size_t)first * rows;
        if (hipblasSgemm(ctx->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, (int)rows, (int)n, (int)cols,
                        &one, (const float*)weights->dptr, (int)cols, x, (int)cols, &zero, y,
                        (int)rows) != HIPBLAS_STATUS_SUCCESS) return 0;
        first += n;
    }
    return 1;
}

// ---- HIP graphs (decode capture/replay) -------------------------------------
// The CUDA scheduler records an invariant per-token kernel chain and updates
// only its node parameters on subsequent tokens. HIP exposes the same capture,
// exec-update, and launch primitives, including async copies from pinned host
// memory, so the orchestration can be shared without a ROCm-specific graph path.
int cuda_graph_supported(void) { return 1; }

CudaGraph* cuda_graph_create(void) {
    CudaGraph* graph = (CudaGraph*)calloc(1, sizeof *graph);
    if (!graph) set_err("cuda_graph_create", "out of memory");
    return graph;
}

int cuda_graph_begin(CudaCtx* ctx) {
    if (!ctx || ctx->execution_failed) return 0;
    hipSetDevice(ctx->device);
    hip_turn(ctx);
    ctx->capturing = execution_ok(ctx, hipStreamBeginCapture(ctx->stream, hipStreamCaptureModeRelaxed),
                  "hipStreamBeginCapture");
    return ctx->capturing;
}

static int rocm_graph_end_capture(CudaCtx* ctx, CudaGraph* cached) {
    if (!ctx || !cached) return 0;
    hipGraph_t graph = NULL;
    ctx->capturing = 0;
    if (!execution_ok(ctx, hipStreamEndCapture(ctx->stream, &graph), "hipStreamEndCapture")) return 0;

    if (cached->have_exec) {
        hipGraphNode_t error_node = NULL;
        hipGraphExecUpdateResult update_result = hipGraphExecUpdateError;
        if (hipGraphExecUpdate(cached->exec, graph, &error_node, &update_result) != hipSuccess ||
            update_result != hipGraphExecUpdateSuccess) {
            hipGraphExecDestroy(cached->exec);
            cached->exec = NULL;
            cached->have_exec = 0;
        }
    }
    if (!cached->have_exec) {
        if (!execution_ok(ctx, hipGraphInstantiate(&cached->exec, graph, NULL, NULL, 0),
                    "hipGraphInstantiate")) {
            hipGraphDestroy(graph);
            return 0;
        }
        cached->have_exec = 1;
    }
    hipGraphDestroy(graph);
    return !ctx->execution_failed;
}

int rocm_graph_replay(CudaCtx* ctx, CudaGraph* graph) {
    if (!ctx || ctx->execution_failed || !graph || !graph->have_exec) return 0;
    hip_turn(ctx);
    if (!execution_ok(ctx, hipGraphLaunch(graph->exec, ctx->stream), "hipGraphLaunch")) return 0;
    return execution_ok(ctx, hipStreamSynchronize(ctx->stream), "hipStreamSynchronize(graph)");
}

int cuda_graph_end_launch(CudaCtx* ctx, CudaGraph* graph) {
    return rocm_graph_end_capture(ctx, graph) && rocm_graph_replay(ctx, graph);
}

int rocm_graph_end_recorded(CudaCtx* ctx, CudaGraph* graph, CudaCmd* cmd) {
    const int failed = ctx->execution_failed;
    cuda_release_completed(cmd);
    if (failed) {
        hipGraph_t discarded = NULL;
        ctx->capturing = 0;
        (void)hipStreamEndCapture(ctx->stream, &discarded);
        if (discarded) hipGraphDestroy(discarded);
        return -1;
    }
    if (!rocm_graph_end_capture(ctx, graph)) return ctx->execution_failed ? -1 : 0;
    return rocm_graph_replay(ctx, graph) ? 1 : -1;
}

void cuda_graph_free(CudaGraph* graph) {
    if (!graph) return;
    if (graph->have_exec) hipGraphExecDestroy(graph->exec);
    free(graph);
}
