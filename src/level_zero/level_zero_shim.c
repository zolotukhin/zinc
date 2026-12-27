// Intel Level Zero implementation of ZINC's accelerator C ABI (cuda_shim.h).
//
// The Zig CUDA orchestration (forward_cuda.zig) drives the GPU only through
// cuda_shim.h. ROCm implements that ABI on HIP; this file implements it on the
// oneAPI Level Zero driver for Intel Arc (Xe2) GPUs. src/shaders/cuda/kernels.cu
// is compiled at build time in its HIP dialect with ZINC_INTEL defined
// (clang HIP -> SPIR-V -> ocloc), see build.zig; the shim loads the resulting
// native binary, or the SPIR-V when the binary does not match the device.
//
// Bring-up scope, deliberately left out for now:
//   - Graphs: cuda_graph_supported() returns 0, so forward_cuda launches every
//     kernel itself. An in-order immediate command list already keeps launch
//     gaps near 0.1 us on the B70; replaying a regular command list is a later
//     optimization.
//   - BLAS: there is no vendor BLAS in ZINC's dependency set for Intel, so the
//     cuBLAS/hipBLAS entry points run two simple tiled GEMM kernels
//     (zinc_intel_hgemm / zinc_intel_sgemm in kernels.cu). They are correct for
//     every shape and transpose forward_cuda uses, not fast; prefill speed is
//     not a goal of the bring-up.
//   - Kernels kernels.cu leaves out under ZINC_INTEL (the gfx12 WMMA GEMMs and
//     ssm_delta_net, which IGC cannot compile) are absent from the module.
//     Creating their pipelines succeeds so the forward can be built, but
//     dispatching one fails the context with the kernel's name instead of
//     running nothing.

#define _POSIX_C_SOURCE 200809L // readlink, PATH_MAX

#include "cuda_shim.h"

#include <level_zero/ze_api.h>
#include <level_zero/zes_api.h>

#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_DISPATCH_BUFS 32
#define MAX_DEVICES 16
#define STAGING_BYTES ((size_t)64 << 20)
#define PROFILE_EVENTS 4096u
#define PROFILE_SLOTS 1024u

// ---- process-wide driver state ---------------------------------------------
// cuda_alloc_host has no context argument, so every CudaCtx shares one Level
// Zero context on the first driver that exposes GPUs.
static pthread_once_t g_once = PTHREAD_ONCE_INIT;
static ze_result_t g_init_result = ZE_RESULT_ERROR_UNINITIALIZED;
static ze_driver_handle_t g_driver;
static ze_context_handle_t g_context;
static ze_device_handle_t g_devices[MAX_DEVICES];
static uint32_t g_device_count;

static _Thread_local char g_err[2048];

typedef struct {
    char name[96];
    uint64_t ns;
    uint64_t calls;
} ProfileStat;

struct CudaCtx {
    int device_index;
    ze_device_handle_t device;
    ze_command_list_handle_t list;
    ze_module_handle_t module;
    ze_device_properties_t props;
    ze_device_compute_properties_t compute;
    uint32_t ip_version;
    uint64_t total_memory;
    atomic_uint_fast64_t allocated;
    atomic_int execution_failed;
    atomic_int device_lost; // the driver reset the queue: nothing on the list will ever finish
    void* staging;
    CudaPipe* gemm_f16;
    CudaPipe* gemm_f32;
    // Sysman memory modules located on this device (free-memory queries).
    int sysman_state; // 0 = not probed, 1 = ready, -1 = unavailable
    zes_mem_handle_t mem_modules[8];
    uint32_t n_mem_modules;
    // ZINC_L0_PROFILE: one kernel-timestamp event per launch, harvested at
    // each host synchronization and summarized when the context is destroyed.
    int profile;
    double ns_per_tick;
    uint64_t ts_mask;
    ze_event_pool_handle_t profile_pool;
    ze_event_handle_t profile_events[PROFILE_EVENTS];
    uint32_t profile_owner[PROFILE_EVENTS];
    uint32_t profile_used;
    ProfileStat profile_stats[PROFILE_SLOTS];
    uint32_t profile_slots;
    uint64_t profile_syncs;
    uint64_t profile_every; // ZINC_L0_PROFILE=N > 1: also report every N host syncs
};

struct CudaBuf {
    CudaCtx* ctx;
    void* dptr;
    size_t size;
    void* host;
    int owns;
    int owns_host;
};

struct CudaPipe {
    CudaCtx* ctx;
    ze_kernel_handle_t kernel; // NULL: the kernel is not part of the Level Zero module
    char* name;
    uint32_t n_args;
    uint32_t static_shared;
    uint32_t max_threads;
    uint32_t profile_slot;
    uint32_t group[3];
};

struct CudaCmd {
    CudaCtx* ctx;
};

struct CudaGraph {
    int unused;
};

// ---- errors -------------------------------------------------------------------

static void set_err(const char* where, const char* what) {
    snprintf(g_err, sizeof g_err, "%s: %s", where, what ? what : "(null)");
    fprintf(stderr, "[level_zero_shim] %s\n", g_err);
}

static int ze_ok(ze_result_t result, const char* where) {
    if (result == ZE_RESULT_SUCCESS) return 1;
    const char* description = NULL;
    if (g_driver) zeDriverGetLastErrorDescription(g_driver, &description);
    char what[512];
    snprintf(what, sizeof what, "ze_result_t 0x%x%s%s", (unsigned)result,
             description && description[0] ? " " : "", description ? description : "");
    set_err(where, what);
    return 0;
}

const char* cuda_last_error(void) {
    return g_err;
}

int cuda_execution_failed(CudaCtx* ctx) {
    return !ctx || ctx->execution_failed;
}

static int execution_ok(CudaCtx* ctx, ze_result_t result, const char* where) {
    if (ze_ok(result, where)) return 1;
    if (ctx) ctx->execution_failed = 1;
    if (ctx && result == ZE_RESULT_ERROR_DEVICE_LOST && !atomic_exchange(&ctx->device_lost, 1)) {
        fprintf(stderr, "[level_zero_shim] The GPU driver reset this process's queue (device lost). Nothing it queued will "
                        "finish: restart ZINC. The kernel log names the reason (sudo dmesg | grep -i xe). It has been seen "
                        "while the system was short of memory: with less free memory than the model's size, close other "
                        "programs before loading.\n");
    }
    return 0;
}

static void fail_context(CudaCtx* ctx, const char* where, const char* what) {
    set_err(where, what);
    if (ctx) ctx->execution_failed = 1;
}

static int env_on(const char* name) {
    const char* v = getenv(name);
    return v && v[0] && strcmp(v, "0") != 0;
}

// ---- driver initialization ------------------------------------------------------

static void init_driver(void) {
    g_init_result = zeInit(ZE_INIT_FLAG_GPU_ONLY);
    if (g_init_result != ZE_RESULT_SUCCESS) return;
    uint32_t n_drivers = 0;
    g_init_result = zeDriverGet(&n_drivers, NULL);
    if (g_init_result != ZE_RESULT_SUCCESS) return;
    ze_driver_handle_t drivers[8];
    if (n_drivers > 8) n_drivers = 8;
    g_init_result = zeDriverGet(&n_drivers, drivers);
    if (g_init_result != ZE_RESULT_SUCCESS) return;
    for (uint32_t d = 0; d < n_drivers && !g_driver; ++d) {
        uint32_t n = 0;
        if (zeDeviceGet(drivers[d], &n, NULL) != ZE_RESULT_SUCCESS || n == 0) continue;
        ze_device_handle_t devices[MAX_DEVICES];
        if (n > MAX_DEVICES) n = MAX_DEVICES;
        if (zeDeviceGet(drivers[d], &n, devices) != ZE_RESULT_SUCCESS) continue;
        for (uint32_t i = 0; i < n; ++i) {
            ze_device_properties_t props = {ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
            if (zeDeviceGetProperties(devices[i], &props) == ZE_RESULT_SUCCESS && props.type == ZE_DEVICE_TYPE_GPU)
                g_devices[g_device_count++] = devices[i];
        }
        if (g_device_count) g_driver = drivers[d];
    }
    if (!g_driver) {
        g_init_result = ZE_RESULT_ERROR_UNINITIALIZED;
        return;
    }
    ze_context_desc_t desc = {ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    g_init_result = zeContextCreate(g_driver, &desc, &g_context);
}

static int driver_ready(void) {
    pthread_once(&g_once, init_driver);
    return g_init_result == ZE_RESULT_SUCCESS;
}

// ---- profiling -------------------------------------------------------------------

static uint32_t profile_slot(CudaCtx* ctx, const char* name) {
    for (uint32_t i = 0; i < ctx->profile_slots; ++i)
        if (strcmp(ctx->profile_stats[i].name, name) == 0) return i;
    if (ctx->profile_slots == PROFILE_SLOTS) return PROFILE_SLOTS - 1u;
    const uint32_t i = ctx->profile_slots++;
    snprintf(ctx->profile_stats[i].name, sizeof ctx->profile_stats[i].name, "%s", name);
    return i;
}

static void profile_init(CudaCtx* ctx) {
    ctx->profile = env_on("ZINC_L0_PROFILE");
    if (!ctx->profile) return;
    // Servers are stopped by a signal and never destroy their context, so a
    // count asks for running reports instead of only the one at teardown.
    const long long every = atoll(getenv("ZINC_L0_PROFILE"));
    ctx->profile_every = every > 1 ? (uint64_t)every : 0;
    ze_event_pool_desc_t pool = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, NULL,
                                 ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP | ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
                                 PROFILE_EVENTS};
    if (!ze_ok(zeEventPoolCreate(g_context, &pool, 1, &ctx->device, &ctx->profile_pool), "zeEventPoolCreate(profile)")) {
        ctx->profile = 0;
        return;
    }
    for (uint32_t i = 0; i < PROFILE_EVENTS; ++i) {
        ze_event_desc_t desc = {ZE_STRUCTURE_TYPE_EVENT_DESC, NULL, i, 0, ZE_EVENT_SCOPE_FLAG_HOST};
        if (!ze_ok(zeEventCreate(ctx->profile_pool, &desc, &ctx->profile_events[i]), "zeEventCreate(profile)")) {
            ctx->profile = 0;
            return;
        }
    }
    (void)profile_slot(ctx, "(slots full)");
    fprintf(stderr, "[level_zero_shim] ZINC_L0_PROFILE: timing every kernel launch\n");
}

static void profile_report(CudaCtx* ctx);

// Every profiled launch before the last host synchronization has completed.
static void profile_harvest(CudaCtx* ctx) {
    if (!ctx->profile) return;
    for (uint32_t i = 0; i < ctx->profile_used; ++i) {
        ze_kernel_timestamp_result_t ts;
        if (zeEventQueryKernelTimestamp(ctx->profile_events[i], &ts) == ZE_RESULT_SUCCESS) {
            const uint64_t ticks = ((ts.global.kernelEnd & ctx->ts_mask) - (ts.global.kernelStart & ctx->ts_mask)) & ctx->ts_mask;
            ProfileStat* stat = &ctx->profile_stats[ctx->profile_owner[i]];
            stat->ns += (uint64_t)((double)ticks * ctx->ns_per_tick);
            stat->calls += 1;
        }
        zeEventHostReset(ctx->profile_events[i]);
    }
    ctx->profile_used = 0;
    ctx->profile_syncs += 1;
    if (ctx->profile_every && ctx->profile_syncs % ctx->profile_every == 0) profile_report(ctx);
}

static int compare_stats(const void* a, const void* b) {
    const ProfileStat* x = (const ProfileStat*)a;
    const ProfileStat* y = (const ProfileStat*)b;
    return (x->ns < y->ns) - (x->ns > y->ns);
}

static void profile_report(CudaCtx* ctx) {
    if (!ctx->profile) return;
    uint64_t total_ns = 0, total_calls = 0;
    for (uint32_t i = 0; i < ctx->profile_slots; ++i) {
        total_ns += ctx->profile_stats[i].ns;
        total_calls += ctx->profile_stats[i].calls;
    }
    // Sort a copy: pipelines keep their slot index for later launches.
    ProfileStat* sorted = malloc(ctx->profile_slots * sizeof *sorted);
    if (!sorted) return;
    memcpy(sorted, ctx->profile_stats, ctx->profile_slots * sizeof *sorted);
    qsort(sorted, ctx->profile_slots, sizeof *sorted, compare_stats);
    fprintf(stderr, "[level_zero_profile] %llu launches, %.3f ms of kernel time, %llu host syncs\n",
            (unsigned long long)total_calls, (double)total_ns / 1e6, (unsigned long long)ctx->profile_syncs);
    fprintf(stderr, "[level_zero_profile] %-48s %10s %12s %10s %7s\n", "kernel", "calls", "total ms", "avg us", "share");
    for (uint32_t i = 0; i < ctx->profile_slots; ++i) {
        const ProfileStat* s = &sorted[i];
        if (!s->calls) continue;
        fprintf(stderr, "[level_zero_profile] %-48s %10llu %12.3f %10.2f %6.1f%%\n", s->name,
                (unsigned long long)s->calls, (double)s->ns / 1e6, (double)s->ns / 1e3 / (double)s->calls,
                total_ns ? 100.0 * (double)s->ns / (double)total_ns : 0.0);
    }
    free(sorted);
}

// Wait for everything appended to the context's in-order list. After a lost
// device there is nothing to wait for, and each attempt takes the driver about
// half a second: a model's buffers would hold the VRAM for a minute.
static int synchronize(CudaCtx* ctx, const char* where) {
    if (ctx->device_lost) return 0;
    const int ok = execution_ok(ctx, zeCommandListHostSynchronize(ctx->list, UINT64_MAX), where);
    profile_harvest(ctx);
    return ok;
}

// ---- device lifecycle -----------------------------------------------------------

CudaCtx* cuda_init(int device_index) {
    g_err[0] = 0;
    if (!driver_ready()) {
        if (device_index == 0) ze_ok(g_init_result, "zeInit");
        return NULL;
    }
    if (device_index < 0 || (uint32_t)device_index >= g_device_count) return NULL; // callers probe ascending ordinals

    CudaCtx* ctx = (CudaCtx*)calloc(1, sizeof *ctx);
    if (!ctx) {
        set_err("cuda_init", "out of memory");
        return NULL;
    }
    ctx->device_index = device_index;
    ctx->device = g_devices[device_index];
    atomic_init(&ctx->execution_failed, 0);
    atomic_init(&ctx->allocated, 0);

    // DEVICE_PROPERTIES_1_2 reports timerResolution in cycles per second.
    ze_device_ip_version_ext_t ip = {ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT};
    ctx->props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    ctx->props.pNext = &ip;
    ctx->compute.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
    if (!ze_ok(zeDeviceGetProperties(ctx->device, &ctx->props), "zeDeviceGetProperties") ||
        !ze_ok(zeDeviceGetComputeProperties(ctx->device, &ctx->compute), "zeDeviceGetComputeProperties")) {
        free(ctx);
        return NULL;
    }
    ctx->props.pNext = NULL;
    ctx->ip_version = ip.ipVersion;
    ctx->ns_per_tick = ctx->props.timerResolution ? 1e9 / (double)ctx->props.timerResolution : 1.0;
    ctx->ts_mask = ctx->props.kernelTimestampValidBits >= 64 ? ~0ull : ((1ull << ctx->props.kernelTimestampValidBits) - 1ull);

    uint32_t n_mem = 0;
    if (zeDeviceGetMemoryProperties(ctx->device, &n_mem, NULL) == ZE_RESULT_SUCCESS && n_mem) {
        ze_device_memory_properties_t mem[8];
        if (n_mem > 8) n_mem = 8;
        for (uint32_t i = 0; i < n_mem; ++i) mem[i] = (ze_device_memory_properties_t){ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES};
        if (zeDeviceGetMemoryProperties(ctx->device, &n_mem, mem) == ZE_RESULT_SUCCESS)
            for (uint32_t i = 0; i < n_mem; ++i)
                if (mem[i].totalSize > ctx->total_memory) ctx->total_memory = mem[i].totalSize;
    }
    // For tests: refuse memory as a smaller card would, without filling this one.
    const char* cap_mb = getenv("ZINC_L0_MEMORY_MB");
    const uint64_t cap = cap_mb ? strtoull(cap_mb, NULL, 10) : 0;
    if (cap && cap < ctx->total_memory >> 20) ctx->total_memory = cap << 20;

    uint32_t n_groups = 0;
    ze_command_queue_group_properties_t groups[16];
    if (!ze_ok(zeDeviceGetCommandQueueGroupProperties(ctx->device, &n_groups, NULL), "zeDeviceGetCommandQueueGroupProperties")) {
        free(ctx);
        return NULL;
    }
    if (n_groups > 16) n_groups = 16;
    for (uint32_t i = 0; i < n_groups; ++i) groups[i] = (ze_command_queue_group_properties_t){ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES};
    zeDeviceGetCommandQueueGroupProperties(ctx->device, &n_groups, groups);
    uint32_t ordinal = UINT32_MAX;
    for (uint32_t i = 0; i < n_groups && ordinal == UINT32_MAX; ++i)
        if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) ordinal = i;
    if (ordinal == UINT32_MAX) {
        set_err("cuda_init", "device has no compute queue group");
        free(ctx);
        return NULL;
    }
    // One in-order immediate list carries every launch, copy and GEMM, which
    // gives the single-stream ordering forward_cuda relies on.
    ze_command_queue_desc_t queue = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, NULL, ordinal, 0,
                                     ZE_COMMAND_QUEUE_FLAG_IN_ORDER, ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
                                     ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
    if (!ze_ok(zeCommandListCreateImmediate(g_context, ctx->device, &queue, &ctx->list), "zeCommandListCreateImmediate")) {
        free(ctx);
        return NULL;
    }
    profile_init(ctx);
    return ctx;
}

void cuda_destroy(CudaCtx* ctx) {
    if (!ctx) return;
    if (ctx->list) synchronize(ctx, "zeCommandListHostSynchronize(destroy)");
    profile_report(ctx);
    if (ctx->gemm_f16) cuda_free_pipeline(ctx->gemm_f16);
    if (ctx->gemm_f32) cuda_free_pipeline(ctx->gemm_f32);
    if (ctx->profile_pool) {
        for (uint32_t i = 0; i < PROFILE_EVENTS; ++i)
            if (ctx->profile_events[i]) zeEventDestroy(ctx->profile_events[i]);
        zeEventPoolDestroy(ctx->profile_pool);
    }
    if (ctx->staging) zeMemFree(g_context, ctx->staging);
    if (ctx->module) zeModuleDestroy(ctx->module);
    if (ctx->list) zeCommandListDestroy(ctx->list);
    free(ctx);
}

uint64_t cuda_total_memory(CudaCtx* ctx) {
    return ctx ? ctx->total_memory : 0;
}

// Sysman reports the device's physical free memory, which includes other
// processes' allocations. Without Sysman, subtract this context's own.
static void sysman_probe(CudaCtx* ctx) {
    ctx->sysman_state = -1;
    if (zesInit(0) != ZE_RESULT_SUCCESS) return;
    uint32_t n_drivers = 0;
    if (zesDriverGet(&n_drivers, NULL) != ZE_RESULT_SUCCESS || n_drivers == 0) return;
    zes_driver_handle_t drivers[4];
    if (n_drivers > 4) n_drivers = 4;
    if (zesDriverGet(&n_drivers, drivers) != ZE_RESULT_SUCCESS) return;
    for (uint32_t d = 0; d < n_drivers; ++d) {
        uint32_t n = 0;
        if (zesDeviceGet(drivers[d], &n, NULL) != ZE_RESULT_SUCCESS || n == 0) continue;
        zes_device_handle_t devices[MAX_DEVICES];
        if (n > MAX_DEVICES) n = MAX_DEVICES;
        if (zesDeviceGet(drivers[d], &n, devices) != ZE_RESULT_SUCCESS) continue;
        for (uint32_t i = 0; i < n; ++i) {
            zes_device_properties_t props = {ZES_STRUCTURE_TYPE_DEVICE_PROPERTIES};
            if (zesDeviceGetProperties(devices[i], &props) != ZE_RESULT_SUCCESS) continue;
            if (memcmp(props.core.uuid.id, ctx->props.uuid.id, ZE_MAX_DEVICE_UUID_SIZE) != 0) continue;
            uint32_t n_modules = 0;
            if (zesDeviceEnumMemoryModules(devices[i], &n_modules, NULL) != ZE_RESULT_SUCCESS || n_modules == 0) return;
            zes_mem_handle_t modules[8];
            if (n_modules > 8) n_modules = 8;
            if (zesDeviceEnumMemoryModules(devices[i], &n_modules, modules) != ZE_RESULT_SUCCESS) return;
            for (uint32_t m = 0; m < n_modules; ++m) {
                zes_mem_properties_t mp = {ZES_STRUCTURE_TYPE_MEM_PROPERTIES};
                if (zesMemoryGetProperties(modules[m], &mp) == ZE_RESULT_SUCCESS && mp.location == ZES_MEM_LOC_DEVICE)
                    ctx->mem_modules[ctx->n_mem_modules++] = modules[m];
            }
            if (ctx->n_mem_modules) ctx->sysman_state = 1;
            return;
        }
    }
}

// What is left of the driver's allowance for allocations (98% of the B70's
// memory) after what every program holds; without Sysman, after what this
// context allocated. Sysman's own `free` counts from the physical size, so it
// can exceed the allowance.
uint64_t cuda_free_memory(CudaCtx* ctx) {
    if (!ctx) return 0;
    if (ctx->sysman_state == 0) sysman_probe(ctx);
    uint64_t used = atomic_load(&ctx->allocated);
    if (ctx->sysman_state == 1) {
        uint64_t held = 0;
        uint32_t i = 0;
        for (; i < ctx->n_mem_modules; ++i) {
            zes_mem_state_t state = {ZES_STRUCTURE_TYPE_MEM_STATE};
            if (zesMemoryGetState(ctx->mem_modules[i], &state) != ZE_RESULT_SUCCESS) break;
            if (state.size > state.free) held += state.size - state.free;
        }
        if (i == ctx->n_mem_modules) used = held;
    }
    return used < ctx->total_memory ? ctx->total_memory - used : 0;
}

uint32_t cuda_sm_count(CudaCtx* ctx) {
    return ctx ? ctx->props.numSlices * ctx->props.numSubslicesPerSlice : 0; // Xe cores
}

uint32_t cuda_compute_capability(CudaCtx* ctx) {
    if (!ctx) return 0;
    // CudaDevice.initBest ranks devices by this value. As on ROCm, the core
    // count picks the discrete GPU, and the cap stays below the NVIDIA
    // compute capabilities that gate cubin loading in forward_cuda.
    const uint32_t cores = cuda_sm_count(ctx);
    return cores > 88 ? 88 : (cores ? cores : 1);
}

uint32_t cuda_max_threads_per_block(CudaCtx* ctx) {
    return ctx ? ctx->compute.maxTotalGroupSize : 0;
}

uint32_t cuda_max_shared_mem_per_block(CudaCtx* ctx) {
    return ctx ? ctx->compute.maxSharedLocalMemory : 0;
}

uint32_t cuda_warp_size(CudaCtx* ctx) {
    // kernels.cu's warp algorithms need 32 lanes; zinc_intel_hip.h requires a
    // sub-group size of 32 on every kernel.
    return ctx ? 32u : 0u;
}

void cuda_device_arch(CudaCtx* ctx, char* out, size_t cap) {
    if (!out || cap == 0) return;
    if (!ctx) {
        out[0] = 0;
        return;
    }
    snprintf(out, cap, "intel-ip-0x%08x", ctx->ip_version);
}

void cuda_device_name(CudaCtx* ctx, char* out, size_t cap) {
    if (!out || cap == 0) return;
    if (!ctx) {
        out[0] = 0;
        return;
    }
    char arch[64];
    cuda_device_arch(ctx, arch, sizeof arch);
    snprintf(out, cap, "%s [0x%04x, %s]", ctx->props.name, ctx->props.deviceId, arch);
}

// ---- buffers ----------------------------------------------------------------------

// Level Zero does not refuse memory the card lacks: the kernel driver evicts
// other buffers to make room, the desktop's or this process's, and suspends our
// queue to move ours. A run that filled a 32 GB card lost its queue
// (2026-12-26). So this refuses, as HIP and CUDA do, and its callers free their
// caches or take smaller chunks.
//
// A freed buffer may count for 10 s more: the driver keeps up to 8% of the card
// for reuse, but nothing while the process holds over 80% of it
// (Device::initUsmReuseLimits in compute-runtime), so that alone never leaves
// less than 12% free.
CudaBuf* cuda_create_buffer(CudaCtx* ctx, size_t size) {
    if (!ctx) return NULL;
    CudaBuf* buf = (CudaBuf*)calloc(1, sizeof *buf);
    if (!buf) {
        set_err("cuda_create_buffer", "out of memory");
        return NULL;
    }
    ze_device_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    const size_t bytes = size ? size : 1;
    int ok = size <= cuda_free_memory(ctx);
    if (!ok) set_err("cuda_create_buffer", "not enough free device memory");
    ok = ok && ze_ok(zeMemAllocDevice(g_context, &desc, bytes, 256, ctx->device, &buf->dptr), "zeMemAllocDevice");
    // Once a process holds half the card, zeMemAllocDevice takes no memory: the
    // first launch that uses the buffer does. Take it here, so that a shortage
    // shows here and cuda_free_memory counts the buffer.
    if (ok && !ze_ok(zeContextMakeMemoryResident(g_context, ctx->device, buf->dptr, bytes), "zeContextMakeMemoryResident")) {
        zeMemFree(g_context, buf->dptr);
        ok = 0;
    }
    if (!ok) {
        fprintf(stderr, "[level_zero_shim] allocation failed: requested=%zu bytes, free=%llu bytes, total=%llu bytes\n",
                size, (unsigned long long)cuda_free_memory(ctx), (unsigned long long)ctx->total_memory);
        free(buf);
        return NULL;
    }
    buf->ctx = ctx;
    buf->size = size;
    buf->owns = 1;
    atomic_fetch_add(&ctx->allocated, (uint64_t)size);
    return buf;
}

void* cuda_alloc_host(size_t size) {
    if (!driver_ready()) {
        set_err("cuda_alloc_host", "Level Zero is not initialized");
        return NULL;
    }
    ze_host_mem_alloc_desc_t desc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    void* ptr = NULL;
    if (!ze_ok(zeMemAllocHost(g_context, &desc, size ? size : 1, 64, &ptr), "zeMemAllocHost")) return NULL;
    return ptr;
}

void cuda_free_host(void* ptr) {
    if (ptr && g_context) zeMemFree(g_context, ptr);
}

CudaBuf* cuda_create_buffer_staged(CudaCtx* ctx, size_t size, void** cpu_ptr) {
    CudaBuf* buf = cuda_create_buffer(ctx, size);
    if (!buf) return NULL;
    buf->host = cuda_alloc_host(size);
    if (!buf->host) {
        cuda_free_buffer(buf);
        return NULL;
    }
    buf->owns_host = 1;
    if (cpu_ptr) *cpu_ptr = buf->host;
    return buf;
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
    buf->ctx = base->ctx;
    buf->dptr = (void*)((unsigned char*)base->dptr + offset);
    buf->size = size;
    return buf; // calloc left owns at zero: only the view wrapper is owned
}

uint64_t cuda_buffer_device_ptr(CudaBuf* buf) {
    return buf ? (uint64_t)(uintptr_t)buf->dptr : 0;
}

void cuda_free_buffer(CudaBuf* buf) {
    if (!buf) return;
    // hipFree and cuMemFree wait for work that may still use the memory;
    // zeMemFree does not, so drain the context's list first.
    if ((buf->owns && buf->dptr) || (buf->owns_host && buf->host)) {
        if (buf->ctx && buf->ctx->list) synchronize(buf->ctx, "zeCommandListHostSynchronize(free)");
    }
    if (buf->owns && buf->dptr) {
        zeMemFree(g_context, buf->dptr);
        if (buf->ctx) atomic_fetch_sub(&buf->ctx->allocated, (uint64_t)buf->size);
    }
    if (buf->owns_host && buf->host) zeMemFree(g_context, buf->host);
    free(buf);
}

static int ensure_staging(CudaCtx* ctx) {
    if (ctx->staging) return 1;
    ctx->staging = cuda_alloc_host(STAGING_BYTES);
    if (!ctx->staging) ctx->execution_failed = 1;
    return ctx->staging != NULL;
}

// Copies from arbitrary host memory (including mmap'd weights) go through a
// USM host staging buffer, so the driver never pins pageable memory.
static int upload_bytes(CudaCtx* ctx, void* dst, const void* src, size_t size, const char* where) {
    if (!size) return 1;
    if (!ensure_staging(ctx)) return 0;
    size_t done = 0;
    while (done < size) {
        const size_t n = size - done < STAGING_BYTES ? size - done : STAGING_BYTES;
        memcpy(ctx->staging, (const unsigned char*)src + done, n);
        if (!execution_ok(ctx, zeCommandListAppendMemoryCopy(ctx->list, (unsigned char*)dst + done, ctx->staging, n, NULL, 0, NULL), where)) return 0;
        if (!synchronize(ctx, where)) return 0;
        done += n;
    }
    return 1;
}

static int download_bytes(CudaCtx* ctx, void* dst, const void* src, size_t size, const char* where) {
    if (!size) return 1;
    if (!ensure_staging(ctx)) return 0;
    size_t done = 0;
    while (done < size) {
        const size_t n = size - done < STAGING_BYTES ? size - done : STAGING_BYTES;
        if (!execution_ok(ctx, zeCommandListAppendMemoryCopy(ctx->list, ctx->staging, (const unsigned char*)src + done, n, NULL, 0, NULL), where)) return 0;
        if (!synchronize(ctx, where)) return 0;
        memcpy((unsigned char*)dst + done, ctx->staging, n);
        done += n;
    }
    return 1;
}

int cuda_copy_mmap(CudaCtx* ctx, CudaBuf* buf, const void* host_ptr, size_t size) {
    if (!ctx || !buf || size > buf->size || ctx->execution_failed) return 0;
    return upload_bytes(ctx, buf->dptr, host_ptr, size, "zeCommandListAppendMemoryCopy(mmap)");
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

void cuda_upload(CudaCtx* ctx, CudaBuf* buf, const void* src, size_t size) {
    if (!ctx || !buf || ctx->execution_failed) return;
    upload_bytes(ctx, buf->dptr, src, size, "zeCommandListAppendMemoryCopy(H2D)");
}

void cuda_download(CudaCtx* ctx, CudaBuf* buf, void* dst, size_t size) {
    if (!ctx || !buf || ctx->execution_failed) return;
    download_bytes(ctx, dst, buf->dptr, size, "zeCommandListAppendMemoryCopy(D2H)");
}

static int is_usm_host(const void* ptr) {
    ze_memory_allocation_properties_t props = {ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES};
    ze_device_handle_t device = NULL;
    return zeMemGetAllocProperties(g_context, ptr, &props, &device) == ZE_RESULT_SUCCESS && props.type == ZE_MEMORY_TYPE_HOST;
}

// Ordered on the list without a host wait when the host side is USM host
// memory (cuda_alloc_host), as the ABI asks; otherwise a synchronous copy.
void cuda_upload_async(CudaCtx* ctx, CudaBuf* buf, const void* src, size_t size) {
    if (!ctx || !buf || ctx->execution_failed || !size) return;
    if (is_usm_host(src)) execution_ok(ctx, zeCommandListAppendMemoryCopy(ctx->list, buf->dptr, src, size, NULL, 0, NULL), "zeCommandListAppendMemoryCopy(H2D async)");
    else upload_bytes(ctx, buf->dptr, src, size, "zeCommandListAppendMemoryCopy(H2D)");
}

void cuda_download_async(CudaCtx* ctx, CudaBuf* buf, void* dst, size_t size) {
    if (!ctx || !buf || ctx->execution_failed || !size) return;
    if (is_usm_host(dst)) execution_ok(ctx, zeCommandListAppendMemoryCopy(ctx->list, dst, buf->dptr, size, NULL, 0, NULL), "zeCommandListAppendMemoryCopy(D2H async)");
    else download_bytes(ctx, dst, buf->dptr, size, "zeCommandListAppendMemoryCopy(D2H)");
}

// ---- kernel module -------------------------------------------------------------------
// build.zig installs, under share/zinc/level_zero:
//   kernels.bin          ocloc native binary for the configured device
//   kernels.spv          the same module as SPIR-V, for any other Xe device
//   kernels.cu.fnv1a64   FNV-1a hash of the kernels.cu they were built from
// The hash stops a binary from running kernels whose push-constant layouts
// no longer match the forward pass it was built with.

static uint64_t fnv1a64(const char* text) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (const unsigned char* p = (const unsigned char*)text; *p; ++p) {
        h ^= *p;
        h *= 0x100000001b3ull;
    }
    return h;
}

static unsigned char* read_file(const char* path, size_t* size) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    unsigned char* data = NULL;
    if (fseek(f, 0, SEEK_END) == 0) {
        const long n = ftell(f);
        if (n > 0 && fseek(f, 0, SEEK_SET) == 0) {
            data = (unsigned char*)malloc((size_t)n + 1);
            if (data && fread(data, 1, (size_t)n, f) == (size_t)n) {
                data[n] = 0;
                *size = (size_t)n;
            } else {
                free(data);
                data = NULL;
            }
        }
    }
    fclose(f);
    return data;
}

static int dir_has_kernels(const char* dir) {
    char path[PATH_MAX];
    snprintf(path, sizeof path, "%s/kernels.cu.fnv1a64", dir);
    return access(path, R_OK) == 0;
}

// ZINC_L0_KERNEL_DIR, then the installed layout beside the executable, then
// a development tree's zig-out.
static int kernel_dir(char* out, size_t cap) {
    const char* env = getenv("ZINC_L0_KERNEL_DIR");
    if (env && env[0]) {
        snprintf(out, cap, "%s", env);
        return dir_has_kernels(out);
    }
    char exe[PATH_MAX];
    const ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n > 0) {
        exe[n] = 0;
        char* slash = strrchr(exe, '/');
        if (slash) {
            *slash = 0;
            snprintf(out, cap, "%s/../share/zinc/level_zero", exe);
            if (dir_has_kernels(out)) return 1;
        }
    }
    snprintf(out, cap, "zig-out/share/zinc/level_zero");
    return dir_has_kernels(out);
}

static int create_module(CudaCtx* ctx, const unsigned char* image, size_t size, ze_module_format_t format,
                         const char* flags, const char* path) {
    ze_module_desc_t desc = {ZE_STRUCTURE_TYPE_MODULE_DESC, NULL, format, size, image, flags, NULL};
    ze_module_build_log_handle_t log = NULL;
    const ze_result_t result = zeModuleCreate(g_context, ctx->device, &desc, &ctx->module, &log);
    if (result != ZE_RESULT_SUCCESS) {
        size_t log_size = 0;
        if (log && zeModuleBuildLogGetString(log, &log_size, NULL) == ZE_RESULT_SUCCESS && log_size > 1) {
            char* text = (char*)malloc(log_size);
            if (text && zeModuleBuildLogGetString(log, &log_size, text) == ZE_RESULT_SUCCESS)
                fprintf(stderr, "[level_zero_shim] %s build log:\n%.4000s\n", path, text);
            free(text);
        }
        ctx->module = NULL;
    }
    if (log) zeModuleBuildLogDestroy(log);
    return result == ZE_RESULT_SUCCESS;
}

static int load_module(CudaCtx* ctx, const char* source) {
    if (ctx->module) return 1;
    char dir[PATH_MAX];
    if (!kernel_dir(dir, sizeof dir)) {
        set_err("Level Zero kernels",
                "share/zinc/level_zero/kernels.cu.fnv1a64 not found beside the executable or under zig-out; "
                "build with -Dbackend=level_zero or set ZINC_L0_KERNEL_DIR");
        return 0;
    }
    char path[PATH_MAX];
    if (source) {
        snprintf(path, sizeof path, "%s/kernels.cu.fnv1a64", dir);
        size_t n = 0;
        unsigned char* stamp = read_file(path, &n);
        char want[32];
        snprintf(want, sizeof want, "%016llx", (unsigned long long)fnv1a64(source));
        const int match = stamp && n >= 16 && memcmp(stamp, want, 16) == 0;
        free(stamp);
        if (!match) {
            set_err(path, "the Level Zero kernels were built from a different kernels.cu than this binary carries; rebuild them");
            return 0;
        }
    }
    // Native first: it loads in tens of milliseconds. ocloc built it for one
    // device, so another device rejects it and gets the SPIR-V, which the
    // driver compiles once (about 50 s) and then serves from its cache.
    snprintf(path, sizeof path, "%s/kernels.bin", dir);
    size_t size = 0;
    unsigned char* image = read_file(path, &size);
    int ok = 0;
    if (image) ok = create_module(ctx, image, size, ZE_MODULE_FORMAT_NATIVE, "", path);
    free(image);
    if (ok) return 1;
    snprintf(path, sizeof path, "%s/kernels.spv", dir);
    image = read_file(path, &size);
    if (!image) {
        set_err(path, "missing Level Zero SPIR-V module");
        return 0;
    }
    fprintf(stderr, "[level_zero_shim] native kernels do not match this device; compiling %s (slow on first use)\n", path);
    ok = create_module(ctx, image, size, ZE_MODULE_FORMAT_IL_SPIRV, "-ze-intel-enable-auto-large-GRF-mode", path);
    free(image);
    if (!ok) set_err(path, "zeModuleCreate failed for the SPIR-V module");
    return ok;
}

static CudaPipe* make_pipe(CudaCtx* ctx, const char* fn_name) {
    CudaPipe* pipe = (CudaPipe*)calloc(1, sizeof *pipe);
    char* name = (char*)malloc(strlen(fn_name) + 1);
    if (!pipe || !name) {
        free(pipe);
        free(name);
        set_err("cuda_create_pipeline", "out of memory");
        return NULL;
    }
    strcpy(name, fn_name);
    pipe->ctx = ctx;
    pipe->name = name;
    if (ctx->profile) pipe->profile_slot = profile_slot(ctx, fn_name);
    ze_kernel_desc_t desc = {ZE_STRUCTURE_TYPE_KERNEL_DESC, NULL, 0, fn_name};
    const ze_result_t result = zeKernelCreate(ctx->module, &desc, &pipe->kernel);
    if (result == ZE_RESULT_ERROR_INVALID_KERNEL_NAME) {
        // Left out of the Level Zero build (see the file comment).
        pipe->kernel = NULL;
        if (env_on("ZINC_L0_DEBUG")) fprintf(stderr, "[level_zero_shim] %s is not in the module\n", fn_name);
        return pipe;
    }
    if (!ze_ok(result, fn_name)) {
        free(pipe->name);
        free(pipe);
        return NULL;
    }
    ze_kernel_max_group_size_properties_ext_t max_group = {ZE_STRUCTURE_TYPE_KERNEL_MAX_GROUP_SIZE_EXT_PROPERTIES};
    ze_kernel_properties_t props = {ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES, &max_group};
    if (zeKernelGetProperties(pipe->kernel, &props) != ZE_RESULT_SUCCESS) {
        props.pNext = NULL;
        max_group.maxGroupSize = 0;
        if (!ze_ok(zeKernelGetProperties(pipe->kernel, &props), "zeKernelGetProperties")) {
            zeKernelDestroy(pipe->kernel);
            free(pipe->name);
            free(pipe);
            return NULL;
        }
    }
    pipe->n_args = props.numKernelArgs;
    pipe->static_shared = props.localMemSize;
    pipe->max_threads = max_group.maxGroupSize ? max_group.maxGroupSize : ctx->compute.maxTotalGroupSize;
    if (env_on("ZINC_L0_DEBUG"))
        fprintf(stderr, "[level_zero_shim] %s: args=%u slm=%u private=%u spill=%u sg=%u max_threads=%u\n", fn_name,
                props.numKernelArgs, props.localMemSize, props.privateMemSize, props.spillMemSize,
                props.requiredSubgroupSize, pipe->max_threads);
    return pipe;
}

CudaPipe* cuda_create_pipeline(CudaCtx* ctx, const char* source, const char* fn_name,
                               const char* const* opts, uint32_t n_opts) {
    // Kernels are compiled ahead of time; per-pipeline options have no
    // counterpart here (forward_cuda passes none).
    (void)opts;
    (void)n_opts;
    if (!ctx || !source || !fn_name) return NULL;
    if (!load_module(ctx, source)) return NULL;
    return make_pipe(ctx, fn_name);
}

CudaPipe* cuda_create_pipeline_from_image(CudaCtx* ctx, const void* image, size_t image_size,
                                          const char* fn_name) {
    // The only images forward_cuda loads are NVIDIA cubins.
    (void)ctx;
    (void)image;
    (void)image_size;
    set_err(fn_name ? fn_name : "cuda_create_pipeline_from_image", "precompiled images are not supported on Level Zero");
    return NULL;
}

uint32_t cuda_pipeline_max_threads(CudaPipe* pipe) {
    return pipe ? pipe->max_threads : 0;
}

uint32_t cuda_pipeline_shared_mem(CudaPipe* pipe) {
    return pipe ? pipe->static_shared : 0;
}

void cuda_pipeline_set_max_dynamic_shared(CudaPipe* pipe, uint32_t bytes) {
    // Level Zero sizes dynamic SLM per launch; nothing to opt into.
    (void)pipe;
    (void)bytes;
}

void cuda_free_pipeline(CudaPipe* pipe) {
    if (!pipe) return;
    if (pipe->kernel) zeKernelDestroy(pipe->kernel);
    free(pipe->name);
    free(pipe);
}

// ---- dispatch ---------------------------------------------------------------------------

// Arguments follow the HIP launch ABI that kernels.cu is written to: the bound
// pointers, then the push struct by value, then (Intel only) the dynamic
// shared-memory argument that zinc_intel_hip.h's ZINC_DYN_SMEM_PARAM adds to
// kernels that declared `extern __shared__`.
static void launch(CudaCtx* ctx, CudaPipe* pipe, const uint32_t grid[3], const uint32_t block[3],
                   void* const* ptrs, uint32_t n_ptrs, const void* push_data, size_t push_size, uint32_t shared_bytes) {
    if (ctx->execution_failed) return;
    if (!pipe->kernel) {
        fail_context(ctx, pipe->name, "kernel is not built for Level Zero (left out of kernels.cu under ZINC_INTEL)");
        return;
    }
    if (grid[0] == 0 || grid[1] == 0 || grid[2] == 0) return;
    // HIP ignores launch arguments past the kernel's parameter list; Level
    // Zero needs every parameter set exactly, so a mismatch fails by name.
    const uint32_t fixed = n_ptrs + (push_data && pipe->n_args > n_ptrs ? 1u : 0u);
    if (pipe->n_args != fixed && pipe->n_args != fixed + 1u) {
        char what[160];
        snprintf(what, sizeof what, "kernel takes %u arguments, dispatch passed %u buffers%s", pipe->n_args, n_ptrs,
                 push_data ? " and a push struct" : "");
        fail_context(ctx, pipe->name, what);
        return;
    }
    if ((size_t)pipe->static_shared + shared_bytes > ctx->compute.maxSharedLocalMemory) {
        fail_context(ctx, pipe->name, "static plus dynamic shared memory exceeds device limit");
        return;
    }
    for (uint32_t i = 0; i < n_ptrs; ++i) {
        if (!execution_ok(ctx, zeKernelSetArgumentValue(pipe->kernel, i, sizeof(void*), &ptrs[i]), pipe->name)) return;
    }
    if (fixed > n_ptrs) {
        const ze_result_t result = zeKernelSetArgumentValue(pipe->kernel, n_ptrs, push_size, push_data);
        if (result == ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE) {
            // hipModuleLaunchKernel would copy the kernel's own struct size
            // from push_data; a size mismatch is a stale Zig push struct.
            char what[160];
            snprintf(what, sizeof what, "push struct of %zu bytes does not match the kernel's parameter", push_size);
            fail_context(ctx, pipe->name, what);
            return;
        }
        if (!execution_ok(ctx, result, pipe->name)) return;
    }
    if (pipe->n_args == fixed + 1u) {
        // A kernel that sizes its scratch per launch may be dispatched with no
        // dynamic memory; Level Zero still needs the local argument set.
        const size_t slm = shared_bytes ? shared_bytes : 4u;
        if (!execution_ok(ctx, zeKernelSetArgumentValue(pipe->kernel, fixed, slm, NULL), pipe->name)) return;
    }
    if (pipe->group[0] != block[0] || pipe->group[1] != block[1] || pipe->group[2] != block[2]) {
        if (!execution_ok(ctx, zeKernelSetGroupSize(pipe->kernel, block[0], block[1], block[2]), pipe->name)) {
            fprintf(stderr, "[level_zero_shim] kernel=%s block=%u,%u,%u max_threads=%u\n", pipe->name, block[0], block[1],
                    block[2], pipe->max_threads);
            return;
        }
        memcpy(pipe->group, block, sizeof pipe->group);
    }
    ze_event_handle_t event = NULL;
    if (ctx->profile) {
        if (ctx->profile_used == PROFILE_EVENTS && !synchronize(ctx, "zeCommandListHostSynchronize(profile)")) return;
        ctx->profile_owner[ctx->profile_used] = pipe->profile_slot;
        event = ctx->profile_events[ctx->profile_used++];
    }
    const ze_group_count_t count = {grid[0], grid[1], grid[2]};
    if (!execution_ok(ctx, zeCommandListAppendLaunchKernel(ctx->list, pipe->kernel, &count, event, 0, NULL), "zeCommandListAppendLaunchKernel")) {
        fprintf(stderr, "[level_zero_shim] kernel=%s grid=%u,%u,%u block=%u,%u,%u shared=%u\n", pipe->name, grid[0], grid[1],
                grid[2], block[0], block[1], block[2], shared_bytes);
    }
}

CudaCmd* cuda_begin_command(CudaCtx* ctx) {
    if (!ctx || ctx->execution_failed) return NULL;
    CudaCmd* cmd = (CudaCmd*)calloc(1, sizeof *cmd);
    if (!cmd) {
        set_err("cuda_begin_command", "out of memory");
        return NULL;
    }
    cmd->ctx = ctx;
    return cmd;
}

void cuda_dispatch(CudaCmd* cmd, CudaPipe* pipe,
                   const uint32_t grid[3], const uint32_t block[3],
                   CudaBuf** bufs, uint32_t n_bufs,
                   const void* push_data, size_t push_size,
                   uint32_t shared_bytes) {
    if (!cmd || !pipe || n_bufs > MAX_DISPATCH_BUFS) {
        set_err("cuda_dispatch", "invalid dispatch");
        if (cmd) cmd->ctx->execution_failed = 1;
        return;
    }
    void* ptrs[MAX_DISPATCH_BUFS];
    for (uint32_t i = 0; i < n_bufs; ++i) ptrs[i] = bufs[i] ? bufs[i]->dptr : NULL;
    launch(cmd->ctx, pipe, grid, block, ptrs, n_bufs, push_data, push_size, shared_bytes);
}

void cuda_barrier(CudaCmd* cmd) {
    (void)cmd; // one in-order list
}

void rocm_dispatch_unordered(CudaCmd* cmd, CudaPipe* pipe,
                             const uint32_t grid[3], const uint32_t block[3],
                             CudaBuf** bufs, uint32_t n_bufs,
                             const void* push_data, size_t push_size,
                             uint32_t shared_bytes) {
    cuda_dispatch(cmd, pipe, grid, block, bufs, n_bufs, push_data, push_size, shared_bytes);
}

int rocm_commit_and_wait_checked(CudaCmd* cmd) {
    if (!cmd) return 0;
    const int ok = synchronize(cmd->ctx, "zeCommandListHostSynchronize(command)") && !cmd->ctx->execution_failed;
    free(cmd);
    return ok;
}

void cuda_commit_and_wait(CudaCmd* cmd) {
    (void)rocm_commit_and_wait_checked(cmd);
}

// The launches are already submitted in order. Waiting for one command waits
// for the whole list, which covers it and anything appended after it.
void cuda_commit_async(CudaCmd* cmd) {
    (void)cmd;
}

void cuda_wait(CudaCmd* cmd) {
    if (!cmd) return;
    synchronize(cmd->ctx, "zeCommandListHostSynchronize(wait)");
    free(cmd);
}

void cuda_release_completed(CudaCmd* cmd) {
    free(cmd);
}

// ---- GEMMs ------------------------------------------------------------------------------
// cuBLAS conventions (column-major, element strides and leading dimensions,
// alpha = 1) on the simple tiled kernels in kernels.cu.

typedef struct {
    uint32_t M, N, K, trans_a, trans_b, lda, ldb, ldc;
    uint64_t stride_a, stride_b, stride_c;
    float beta;
    uint32_t pad;
} IntelGemmPush;

static CudaPipe* gemm_pipe(CudaCtx* ctx, int f16) {
    CudaPipe** slot = f16 ? &ctx->gemm_f16 : &ctx->gemm_f32;
    if (*slot) return *slot;
    if (!load_module(ctx, NULL)) {
        ctx->execution_failed = 1;
        return NULL;
    }
    *slot = make_pipe(ctx, f16 ? "zinc_intel_hgemm" : "zinc_intel_sgemm");
    if (!*slot) ctx->execution_failed = 1;
    return *slot;
}

static void gemm(CudaCtx* ctx, int f16, unsigned trans_a, unsigned trans_b, unsigned M, unsigned N, unsigned K,
                 const void* a, unsigned lda, int64_t stride_a, const void* b, unsigned ldb, int64_t stride_b,
                 void* c, unsigned ldc, int64_t stride_c, unsigned batch, float beta) {
    if (!ctx || ctx->execution_failed) return;
    if (stride_a < 0 || stride_b < 0 || stride_c < 0) {
        fail_context(ctx, "zinc_intel_gemm", "negative batch stride");
        return;
    }
    CudaPipe* pipe = gemm_pipe(ctx, f16);
    if (!pipe || !M || !N || !batch) return;
    const IntelGemmPush push = {M, N, K, trans_a ? 1u : 0u, trans_b ? 1u : 0u, lda, ldb, ldc,
                                (uint64_t)stride_a, (uint64_t)stride_b, (uint64_t)stride_c, beta, 0};
    const uint32_t grid[3] = {(M + 63u) / 64u, (N + 63u) / 64u, batch};
    const uint32_t block[3] = {256u, 1u, 1u};
    void* ptrs[3] = {(void*)a, (void*)b, c};
    launch(ctx, pipe, grid, block, ptrs, 3, &push, sizeof push, 0);
}

static const unsigned char* at(CudaBuf* buf, size_t offset) {
    return (const unsigned char*)buf->dptr + offset;
}

void cuda_cublas_hgemm(CudaCtx* ctx, unsigned M, unsigned N, unsigned K,
                       CudaBuf* W, CudaBuf* A, CudaBuf* Y, float beta) {
    if (!W || !A || !Y) {
        fail_context(ctx, "cuda_cublas_hgemm", "missing buffer");
        return;
    }
    gemm(ctx, 1, 1, 0, M, N, K, W->dptr, K, 0, A->dptr, K, 0, Y->dptr, M, 0, 1, beta);
}

void cuda_cublas_hgemm_strided_batched(CudaCtx* ctx, unsigned trans_a, unsigned trans_b,
                                       unsigned M, unsigned N, unsigned K,
                                       CudaBuf* A, size_t a_offset, unsigned lda, int64_t stride_a,
                                       CudaBuf* B, size_t b_offset, unsigned ldb, int64_t stride_b,
                                       CudaBuf* C, size_t c_offset, unsigned ldc, int64_t stride_c,
                                       unsigned batch_count, float beta) {
    if (!A || !B || !C) {
        fail_context(ctx, "cuda_cublas_hgemm_strided_batched", "missing buffer");
        return;
    }
    gemm(ctx, 1, trans_a, trans_b, M, N, K, at(A, a_offset), lda, stride_a, at(B, b_offset), ldb, stride_b,
         (void*)at(C, c_offset), ldc, stride_c, batch_count, beta);
}

void cuda_cublas_sgemm_strided_batched(CudaCtx* ctx, unsigned trans_a, unsigned trans_b,
                                       unsigned M, unsigned N, unsigned K,
                                       CudaBuf* A, size_t a_offset, unsigned lda, int64_t stride_a,
                                       CudaBuf* B, size_t b_offset, unsigned ldb, int64_t stride_b,
                                       CudaBuf* C, size_t c_offset, unsigned ldc, int64_t stride_c,
                                       unsigned batch_count, float beta) {
    if (!A || !B || !C) {
        fail_context(ctx, "cuda_cublas_sgemm_strided_batched", "missing buffer");
        return;
    }
    gemm(ctx, 0, trans_a, trans_b, M, N, K, at(A, a_offset), lda, stride_a, at(B, b_offset), ldb, stride_b,
         (void*)at(C, c_offset), ldc, stride_c, batch_count, beta);
}

int rocm_try_sgemm(CudaCtx* ctx, unsigned rows, unsigned cols, unsigned count, unsigned panel,
                   CudaBuf* weights, CudaBuf* input, CudaBuf* output) {
    // hipBLAS runs this in column panels because its kernel choice depends on
    // the width; every output of the tiled kernel sums K in the same order
    // whatever the width, so one launch covers all panels.
    if (!ctx || ctx->execution_failed || !weights || !input || !output || !panel) return 0;
    gemm(ctx, 0, 1, 0, rows, count, cols, weights->dptr, cols, 0, input->dptr, cols, 0, output->dptr, rows, 0, 1, 0.0f);
    return !ctx->execution_failed;
}

// ---- graphs (not implemented; see the file comment) ----------------------------------------

int cuda_graph_supported(void) { return 0; }

CudaGraph* cuda_graph_create(void) {
    CudaGraph* graph = (CudaGraph*)calloc(1, sizeof *graph);
    if (!graph) set_err("cuda_graph_create", "out of memory");
    return graph;
}

int cuda_graph_begin(CudaCtx* ctx) {
    (void)ctx;
    set_err("cuda_graph_begin", "graphs are not implemented on Level Zero");
    return 0;
}

int cuda_graph_end_launch(CudaCtx* ctx, CudaGraph* graph) {
    (void)ctx;
    (void)graph;
    return 0;
}

int rocm_graph_end_recorded(CudaCtx* ctx, CudaGraph* graph, CudaCmd* cmd) {
    (void)graph;
    cuda_release_completed(cmd);
    return ctx && ctx->execution_failed ? -1 : 0;
}

int rocm_graph_replay(CudaCtx* ctx, CudaGraph* graph) {
    (void)ctx;
    (void)graph;
    return 0;
}

void cuda_graph_free(CudaGraph* graph) {
    free(graph);
}

// ---- ROCm-only entries ----------------------------------------------------------------------
// The Zig side prunes most callers of these for Level Zero, but not all: a path
// that only a refused model takes still has to link. Each one gives the answer
// cuda_shim.h documents for a runtime without the feature, so that a new caller
// takes its fallback instead of breaking this build.

uint32_t rocm_runtime_version(void) { return 0; }

CudaBuf* cuda_upload_host_weights(CudaCtx* ctx, const void* host_ptr, size_t size) {
    (void)ctx;
    (void)host_ptr;
    (void)size;
    set_err("cuda_upload_host_weights", "weights in system memory are not implemented on Level Zero");
    return NULL;
}

CudaBuf* rocm_reserve_buffer(CudaCtx* ctx, size_t size) {
    (void)ctx;
    (void)size;
    set_err("rocm_reserve_buffer", "address reservations are not implemented on Level Zero");
    return NULL;
}

int rocm_map_pages(CudaCtx* ctx, CudaBuf* buf, size_t at, size_t size, void** cpu_ptr) {
    (void)ctx;
    (void)buf;
    (void)at;
    (void)size;
    (void)cpu_ptr;
    return 0;
}

void rocm_unmap_pages(CudaCtx* ctx, CudaBuf* buf, size_t at, size_t end) {
    (void)ctx;
    (void)buf;
    (void)at;
    (void)end;
}

void rocm_open(CudaCtx* ctx) { (void)ctx; }

void rocm_open_small(CudaCtx* ctx, int blas) {
    (void)ctx;
    (void)blas;
}

// cuda_free_memory already counts every program's memory where Sysman answers.
uint64_t rocm_memory_in_use(CudaCtx* ctx) {
    (void)ctx;
    return 0;
}

CudaPipe* rocm_create_pipeline(CudaCtx* ctx, uint32_t module, const char* source, const char* fn_name) {
    if (module == 0) return cuda_create_pipeline(ctx, source, fn_name, NULL, 0);
    set_err(fn_name ? fn_name : "rocm_create_pipeline", "only the kernels of kernels.cu are built for Level Zero");
    return NULL;
}

void rocm_offer_kernels(const char* arch, const void* kernels, size_t size) {
    (void)arch;
    (void)kernels;
    (void)size;
}

// In order: a launch that may overlap its neighbours may also not.
void rocm_dispatch_beside(CudaCmd* cmd, CudaPipe* pipe,
                          const uint32_t grid[3], const uint32_t block[3],
                          CudaBuf** bufs, uint32_t n_bufs,
                          const void* push_data, size_t push_size,
                          uint32_t shared_bytes) {
    cuda_dispatch(cmd, pipe, grid, block, bufs, n_bufs, push_data, push_size, shared_bytes);
}

void rocm_join_beside(CudaCmd* cmd) { (void)cmd; }

int rocm_direct_launches(CudaCtx* ctx, int on) {
    (void)ctx;
    (void)on;
    return 0;
}

uint64_t rocm_fill(CudaCtx* ctx, CudaBuf* buf, const void* src, size_t size, uint64_t after) {
    (void)ctx;
    (void)buf;
    (void)src;
    (void)size;
    (void)after;
    return 0;
}

void rocm_read_fill(CudaCtx* ctx, uint64_t number) {
    (void)ctx;
    (void)number;
}

void rocm_end_fills(CudaCtx* ctx) { (void)ctx; }

int rocm_hgemm_tuned(CudaCtx* ctx, int enable, int* library_version) {
    (void)ctx;
    (void)enable;
    if (library_version) *library_version = 0;
    return 0;
}

uint64_t rocm_hgemm_tuned_calls(CudaCtx* ctx) {
    (void)ctx;
    return 0;
}
