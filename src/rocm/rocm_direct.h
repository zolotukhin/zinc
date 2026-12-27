// Launches through an HSA queue of the shim's own, for passes made of many
// short kernels (a Qwen4 decode step has about 380 in a row). Included by
// rocm_shim.c only.
//
// Between two dependent kernels on RDNA4, much of the time goes to HIP's
// packet, not to the order of the launches. HIP (10.2, gfx12.0) gives every
// packet a system-scope acquire fence and keeps kernel arguments in host
// memory, so each launch waits for a cache invalidation and then for reads
// over PCIe. Here the arguments sit in video memory, which the CPU writes
// through the PCIe aperture, and the fence covers this GPU only. On an R9700
// two dependent kernels follow each other in 2.4 us instead of 4.3.
//
// The argument memory is cached, so the L2 may hold what a block of the ring
// held a lap ago, and an agent-scope acquire keeps the L2. The first launch of
// every lap therefore acquires at system scope, behind everything before it
// (fresh); a block is written once a lap. After that a line of the L2 must
// not come in before the CPU has written all of it, so each block has lines
// of its own (DIRECT_ALIGN).
//
// The queue runs next to HIP's stream, and nothing orders the two but the
// host: whichever is used next first waits until the other is idle
// (direct_turn, hip_turn). So the launches of a pass should all go one way.
// Like the rest of the shim, it takes work from one thread at a time.
//
// The HSA functions come from the libhsa-runtime64 that HIP has loaded
// already. Without them, without an aperture over the video memory, or for a
// kernel this file cannot describe, launches stay on HIP's stream.

#if defined(__has_include)
#if __has_include(<hsa/hsa.h>) && __has_include(<hsa/hsa_ext_amd.h>) && __has_include(<hsa/hsa_ven_amd_loader.h>)
#define ZINC_ROCM_DIRECT 1
#endif
#endif

#ifdef ZINC_ROCM_DIRECT
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <hsa/hsa_ven_amd_loader.h>

#define DIRECT_API(X)                       \
    X(hsa_init)                             \
    X(hsa_shut_down)                        \
    X(hsa_status_string)                    \
    X(hsa_iterate_agents)                   \
    X(hsa_agent_get_info)                   \
    X(hsa_system_get_major_extension_table) \
    X(hsa_executable_get_symbol_by_name)    \
    X(hsa_executable_symbol_get_info)       \
    X(hsa_queue_create)                     \
    X(hsa_queue_destroy)                    \
    X(hsa_queue_load_read_index_scacquire)  \
    X(hsa_queue_add_write_index_relaxed)    \
    X(hsa_signal_create)                    \
    X(hsa_signal_destroy)                   \
    X(hsa_amd_signal_create)                \
    X(hsa_amd_memory_async_copy)            \
    X(hsa_signal_store_relaxed)             \
    X(hsa_signal_store_screlease)           \
    X(hsa_signal_wait_scacquire)            \
    X(hsa_amd_agent_iterate_memory_pools)   \
    X(hsa_amd_memory_pool_get_info)         \
    X(hsa_amd_agent_memory_pool_get_info)   \
    X(hsa_amd_memory_pool_allocate)         \
    X(hsa_amd_memory_pool_free)             \
    X(hsa_amd_agents_allow_access)          \
    X(hsa_amd_register_system_event_handler) \
    X(hsa_amd_pointer_info)

enum {
    DIRECT_PACKETS = 4096,
    DIRECT_TICKETS = 64,
    DIRECT_ARGS = 1 << 20,     // the ring of argument blocks and small uploads
    DIRECT_ARGS_MAX = 1024,    // one launch's arguments
    DIRECT_COPY_MAX = 1 << 17, // larger copies take HIP's stream
    DIRECT_ALIGN = 256,        // an L2 line of gfx12, so no two launches share one
    DIRECT_FILLS = 256,        // copies whose launch may still be to come
};

// One rocm_fill: a copy from host memory by the GPU's copy engine, and the
// last launch that reads it. Each signal is 1 until that is done.
typedef struct {
    hsa_signal_t copied, read;
} DirectFill;

struct DirectQueue {
#define DIRECT_FIELD(name) __typeof__(&name) name;
    DIRECT_API(DIRECT_FIELD)
#undef DIRECT_FIELD
    void* lib;
    int inited;
    hsa_ven_amd_loader_1_03_pfn_t loader;
    hsa_agent_t gpu, cpu;
    hsa_amd_memory_pool_t vram;
    hsa_queue_t* queue;
    // The ring: bytes handed out since the start, and how many of those
    // belong to launches known to have finished.
    char* args;
    uint64_t args_at, args_done;
    // Completion packets put so far, and how many are known to have run.
    hsa_signal_t ticket[DIRECT_TICKETS];
    uint64_t ticket_args[DIRECT_TICKETS];
    uint64_t issued, done;
    int open;  // launches since the last completion packet
    int fresh; // the next packet needs a system-scope acquire
    int after_copy; // the next launch waits for a copy, whatever its order
    char* landing; // pinned memory for cuda_download
    CudaPipe copy; // copy_f32, which every module has
    DirectFill fill[DIRECT_FILLS]; // number n has the signals of n % DIRECT_FILLS
    uint64_t fills;
    const DirectFill* arriving; // whose copy the next launch waits for
    DirectFill* reading;        // which the next launch is the last to read
};

// The context whose queue is open. One at a time: freeing memory waits for it.
// Atomic, because direct_event reads it on a thread of the runtime.
static _Atomic(CudaCtx*) direct_ctx;

// hidden_* kernel arguments of code object version 5 (LLVM's AMDGPUUsage,
// "Code Object V5 Metadata"), after the explicit ones at a multiple of 8.
typedef struct {
    uint32_t block_count[3];
    uint16_t group_size[3], remainder[3];
    uint8_t reserved0[16];
    int64_t global_offset[3];
    uint16_t grid_dims;
    uint8_t reserved1[54];
    uint32_t dynamic_lds_size;
    uint8_t reserved2[132];
} DirectHidden;
_Static_assert(offsetof(DirectHidden, global_offset) == 40 && offsetof(DirectHidden, grid_dims) == 64 &&
                   offsetof(DirectHidden, dynamic_lds_size) == 120 && sizeof(DirectHidden) == 256,
               "code object v5 hidden arguments");

static int direct_ok(DirectQueue* dq, hsa_status_t status, const char* where) {
    if (status == HSA_STATUS_SUCCESS || status == HSA_STATUS_INFO_BREAK) return 1;
    const char* what = NULL;
    dq->hsa_status_string(status, &what);
    set_err(where, what);
    return 0;
}

static void direct_queue_error(hsa_status_t status, hsa_queue_t* queue, void* data) {
    (void)queue;
    CudaCtx* ctx = (CudaCtx*)data;
    direct_ok(ctx->dq, status, "direct queue");
    ctx->execution_failed = 1;
}

// ROCm 10.2 calls no queue's error callback for a memory fault, which stops all queues of
// the process. It tells those who asked for system events, and HIP then ends the waits on
// its own streams only. Without this one, the waits for the queue here would never end.
static hsa_status_t direct_event(const hsa_amd_event_t* event, void* data) {
    (void)data;
    CudaCtx* ctx = direct_ctx;
    if (ctx && event->event_type != HSA_AMD_SYSTEM_SHUTDOWN_EVENT) {
        set_err("direct queue", event->event_type == HSA_AMD_GPU_MEMORY_FAULT_EVENT ? "a kernel used memory that is not mapped" : "the GPU failed");
        ctx->execution_failed = 1;
    }
    return HSA_STATUS_ERROR; // not handled: whether the process ends is up to HIP's handler
}

static hsa_status_t direct_on_agent(hsa_agent_t agent, void* data) {
    DirectQueue* dq = (DirectQueue*)data;
    hsa_device_type_t type;
    if (dq->hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type) != HSA_STATUS_SUCCESS || type != HSA_DEVICE_TYPE_CPU)
        return HSA_STATUS_SUCCESS;
    dq->cpu = agent;
    return HSA_STATUS_INFO_BREAK;
}

static hsa_status_t direct_on_pool(hsa_amd_memory_pool_t pool, void* data) {
    DirectQueue* dq = (DirectQueue*)data;
    hsa_amd_segment_t segment;
    uint32_t flags = 0;
    bool allowed = false;
    if (dq->hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment) != HSA_STATUS_SUCCESS ||
        segment != HSA_AMD_SEGMENT_GLOBAL ||
        dq->hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags) != HSA_STATUS_SUCCESS ||
        !(flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) ||
        dq->hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &allowed) != HSA_STATUS_SUCCESS ||
        !allowed)
        return HSA_STATUS_SUCCESS;
    dq->vram = pool;
    return HSA_STATUS_INFO_BREAK;
}

static void direct_end_fills(CudaCtx* ctx);

static void direct_free(CudaCtx* ctx) {
    DirectQueue* dq = ctx->dq;
    if (!dq) return;
    if (dq->fills) direct_end_fills(ctx);
    if (dq->queue) dq->hsa_queue_destroy(dq->queue);
    for (int i = 0; i < DIRECT_FILLS; ++i) {
        if (dq->fill[i].copied.handle) dq->hsa_signal_destroy(dq->fill[i].copied);
        if (dq->fill[i].read.handle) dq->hsa_signal_destroy(dq->fill[i].read);
    }
    for (int i = 0; i < DIRECT_TICKETS; ++i)
        if (dq->ticket[i].handle) dq->hsa_signal_destroy(dq->ticket[i]);
    if (dq->args) dq->hsa_amd_memory_pool_free(dq->args);
    if (dq->landing) hipHostFree(dq->landing);
    if (dq->inited) dq->hsa_shut_down();
    if (dq->lib) dlclose(dq->lib);
    free(dq);
    ctx->dq = NULL;
    if (direct_ctx == ctx) direct_ctx = NULL;
}

static int direct_open(CudaCtx* ctx) {
    if (ctx->dq) return 1;
    if (ctx->dq_refused || direct_ctx) return 0;
    ctx->dq_refused = 1; // until everything below has worked
    DirectQueue* dq = (DirectQueue*)calloc(1, sizeof *dq);
    if (!dq) return 0;
    ctx->dq = dq;
    void* probe = NULL;
    dq->lib = dlopen("libhsa-runtime64.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!dq->lib) goto refused;
#define DIRECT_LOAD(name)                    \
    {                                        \
        void* fn = dlsym(dq->lib, #name);    \
        if (!fn) goto refused;               \
        memcpy(&dq->name, &fn, sizeof fn);   \
    }
    DIRECT_API(DIRECT_LOAD)
#undef DIRECT_LOAD
    if (dq->hsa_init() != HSA_STATUS_SUCCESS) goto refused;
    dq->inited = 1;
    if (dq->hsa_system_get_major_extension_table(HSA_EXTENSION_AMD_LOADER, 1, sizeof dq->loader, &dq->loader) != HSA_STATUS_SUCCESS ||
        !dq->loader.hsa_ven_amd_loader_iterate_executables)
        goto refused;
    // The HSA agent of HIP's device is the one that owns HIP's memory. HIP
    // keeps a current device for each thread, and this may be a new one.
    if (hipSetDevice(ctx->device) != hipSuccess || hipMalloc(&probe, 256) != hipSuccess) goto refused;
    hsa_amd_pointer_info_t info = {.size = sizeof info};
    const hsa_status_t known = dq->hsa_amd_pointer_info(probe, &info, NULL, NULL, NULL);
    hipFree(probe);
    if (known != HSA_STATUS_SUCCESS || info.type != HSA_EXT_POINTER_TYPE_HSA) goto refused;
    dq->gpu = info.agentOwner;
    dq->hsa_iterate_agents(direct_on_agent, dq);
    dq->hsa_amd_agent_iterate_memory_pools(dq->gpu, direct_on_pool, dq);
    if (!dq->cpu.handle || !dq->vram.handle) goto refused;
    // No aperture over the whole video memory: the CPU cannot write there.
    hsa_amd_memory_pool_access_t access = HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED;
    dq->hsa_amd_agent_memory_pool_get_info(dq->cpu, dq->vram, HSA_AMD_AGENT_MEMORY_POOL_INFO_ACCESS, &access);
    if (access == HSA_AMD_MEMORY_POOL_ACCESS_NEVER_ALLOWED) goto refused;
    // Cached: see the note on laps at the top. Uncached memory
    // (HSA_AMD_MEMORY_POOL_UNCACHED_FLAG) costs every launch 0.5 us more.
    if (dq->hsa_amd_memory_pool_allocate(dq->vram, DIRECT_ARGS, 0, (void**)&dq->args) != HSA_STATUS_SUCCESS ||
        dq->hsa_amd_agents_allow_access(1, &dq->cpu, NULL, dq->args) != HSA_STATUS_SUCCESS)
        goto refused;
    if (hipHostMalloc((void**)&dq->landing, DIRECT_COPY_MAX, hipHostMallocDefault) != hipSuccess) goto refused;
    for (int i = 0; i < DIRECT_TICKETS; ++i)
        if (dq->hsa_signal_create(0, 0, NULL, &dq->ticket[i]) != HSA_STATUS_SUCCESS) goto refused;
    if (dq->hsa_queue_create(dq->gpu, DIRECT_PACKETS, HSA_QUEUE_TYPE_SINGLE, direct_queue_error, ctx, UINT32_MAX, UINT32_MAX, &dq->queue) !=
        HSA_STATUS_SUCCESS)
        goto refused;
    dq->fresh = 1;
    dq->copy.name = (char*)"copy_f32";
    ctx->dq_refused = 0;
    direct_ctx = ctx;
    // Once for the process: the runtime cannot take a handler back.
    static int watching;
    if (!watching) watching = dq->hsa_amd_register_system_event_handler(direct_event, NULL) == HSA_STATUS_SUCCESS;
    return 1;
refused:
    direct_free(ctx);
    return 0;
}

// ---- Packets ----------------------------------------------------------------

// The packet ring may be video memory too (HSA_ALLOCATE_QUEUE_DEV_MEM=1),
// where the CPU's stores are write-combined and only a fence orders them.
static void direct_fence(void) {
#if defined(__x86_64__)
    __builtin_ia32_sfence();
#else
    atomic_thread_fence(memory_order_seq_cst);
#endif
}

static void direct_put(CudaCtx* ctx, const void* packet, uint16_t header) {
    DirectQueue* dq = ctx->dq;
    const uint64_t at = dq->hsa_queue_add_write_index_relaxed(dq->queue, 1);
    while (at - dq->hsa_queue_load_read_index_scacquire(dq->queue) >= dq->queue->size)
        if (ctx->execution_failed) return; // a queue in error takes no more packets
    char* slot = (char*)dq->queue->base_address + 64 * (at & (dq->queue->size - 1));
    uint32_t first;
    memcpy(&first, packet, sizeof first);
    memcpy(slot + 4, (const char*)packet + 4, 60);
    // The header goes last: it makes the packet valid.
    direct_fence();
    atomic_store_explicit((_Atomic uint32_t*)slot, (first & 0xffff0000u) | header, memory_order_release);
    direct_fence();
    dq->hsa_signal_store_screlease(dq->queue->doorbell_signal, (hsa_signal_value_t)at);
}

static uint16_t direct_header(int type, int barrier, int acquire, int release) {
    return (uint16_t)(type << HSA_PACKET_HEADER_TYPE | barrier << HSA_PACKET_HEADER_BARRIER |
                      acquire << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE | release << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
}

// Wait until completion packet `ticket` (1 is the first) has run, and with it
// every launch before it.
static int direct_wait(CudaCtx* ctx, uint64_t ticket) {
    DirectQueue* dq = ctx->dq;
    if (ticket <= dq->done) return !ctx->execution_failed;
    const hsa_signal_t signal = dq->ticket[ticket % DIRECT_TICKETS];
    while (dq->hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, 1000000000ull, HSA_WAIT_STATE_ACTIVE) >= 1)
        if (ctx->execution_failed) return 0;
    dq->done = ticket;
    dq->args_done = dq->ticket_args[ticket % DIRECT_TICKETS];
    return !ctx->execution_failed;
}

// A completion packet behind the launches so far. Its release makes their
// writes visible to the host.
static uint64_t direct_ticket(CudaCtx* ctx) {
    DirectQueue* dq = ctx->dq;
    if (!dq->open) return dq->issued;
    const uint64_t ticket = dq->issued + 1;
    if (ticket > DIRECT_TICKETS) direct_wait(ctx, ticket - DIRECT_TICKETS);
    dq->hsa_signal_store_relaxed(dq->ticket[ticket % DIRECT_TICKETS], 1);
    dq->ticket_args[ticket % DIRECT_TICKETS] = dq->args_at;
    hsa_barrier_and_packet_t packet;
    memset(&packet, 0, sizeof packet);
    packet.completion_signal = dq->ticket[ticket % DIRECT_TICKETS];
    direct_put(ctx, &packet, direct_header(HSA_PACKET_TYPE_BARRIER_AND, 1, HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_SYSTEM));
    dq->issued = ticket;
    dq->open = 0;
    return ticket;
}

// `size` bytes of the ring (at most a quarter of it), free of earlier
// launches' data.
static char* direct_block(CudaCtx* ctx, size_t size) {
    DirectQueue* dq = ctx->dq;
    uint64_t at = (dq->args_at + DIRECT_ALIGN - 1) & ~(uint64_t)(DIRECT_ALIGN - 1);
    if (at % DIRECT_ARGS + size > DIRECT_ARGS) at += DIRECT_ARGS - at % DIRECT_ARGS;
    // The caches may still hold what an earlier lap left here.
    if (at % DIRECT_ARGS == 0) dq->fresh = 1;
    while (at + size > dq->args_done + DIRECT_ARGS)
        if (!direct_wait(ctx, dq->done < dq->issued ? dq->done + 1 : direct_ticket(ctx))) return NULL;
    dq->args_at = at + size;
    return dq->args + at % DIRECT_ARGS;
}

// Copy into the ring, and make sure it got there: a posted write may still
// sit in the bridge when the GPU's queue sees the packet; a read back from
// the same device waits for it.
static void direct_write(char* to, const void* from, size_t size) {
    memcpy(to, from, size);
    atomic_thread_fence(memory_order_seq_cst);
    (void)*(volatile const uint32_t*)(to + ((size - 1) & ~(size_t)3));
}

typedef struct {
    DirectQueue* dq;
    const char* name;
    hsa_executable_symbol_t symbol;
    int found;
} DirectFind;

static hsa_status_t direct_in_executable(hsa_executable_t executable, void* data) {
    DirectFind* find = (DirectFind*)data;
    hsa_executable_symbol_t symbol;
    if (find->dq->hsa_executable_get_symbol_by_name(executable, find->name, &find->dq->gpu, &symbol) == HSA_STATUS_SUCCESS) {
        find->symbol = symbol;
        find->found++;
    }
    return HSA_STATUS_SUCCESS;
}

// Look the kernel up in the code HIP has loaded. A name that two modules
// define is ambiguous, so that kernel stays with HIP; copy_f32 is the same in
// all of them.
static int direct_kernel(CudaCtx* ctx, CudaPipe* pipe) {
    if (pipe->direct) return pipe->direct > 0;
    pipe->direct = -1;
    DirectQueue* dq = ctx->dq;
    char name[256];
    if (!pipe->name || pipe->owned_module || snprintf(name, sizeof name, "%s.kd", pipe->name) >= (int)sizeof name) return 0;
    DirectFind find = {.dq = dq, .name = name};
    dq->loader.hsa_ven_amd_loader_iterate_executables(direct_in_executable, &find);
    if (find.found < 1 || (find.found > 1 && pipe != &dq->copy) ||
        dq->hsa_executable_symbol_get_info(find.symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &pipe->object) != HSA_STATUS_SUCCESS ||
        dq->hsa_executable_symbol_get_info(find.symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &pipe->group_size) != HSA_STATUS_SUCCESS ||
        dq->hsa_executable_symbol_get_info(find.symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &pipe->private_size) != HSA_STATUS_SUCCESS ||
        dq->hsa_executable_symbol_get_info(find.symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &pipe->args_size) != HSA_STATUS_SUCCESS)
        return 0;
    pipe->direct = 1;
    return 1;
}

// Launch `pipe` on the direct queue: behind every launch before it, or
// (`ordered` 0) as soon as those have started. Returns 0 without launching
// when the kernel's arguments are not the pointers and the push constants.
static int direct_launch(CudaCtx* ctx, CudaPipe* pipe, const uint32_t grid[3], const uint32_t block[3],
                         void* const* pointers, uint32_t n_pointers, const void* push, size_t push_size,
                         uint32_t shared_bytes, int ordered) {
    DirectQueue* dq = ctx->dq;
    if (!direct_kernel(ctx, pipe)) return 0;
    const size_t explicit_size = 8 * (size_t)n_pointers + (push ? push_size : 0);
    const size_t hidden_at = (explicit_size + 7) & ~(size_t)7;
    const int hidden = pipe->args_size == hidden_at + sizeof(DirectHidden);
    if ((!hidden && pipe->args_size != ((explicit_size + 3) & ~(size_t)3)) || pipe->args_size > DIRECT_ARGS_MAX) return 0;
    _Alignas(8) char args[DIRECT_ARGS_MAX];
    memset(args, 0, pipe->args_size);
    memcpy(args, pointers, 8 * (size_t)n_pointers);
    if (push) memcpy(args + 8 * (size_t)n_pointers, push, push_size);
    if (hidden) {
        DirectHidden* h = (DirectHidden*)(args + hidden_at);
        for (int i = 0; i < 3; ++i) {
            h->block_count[i] = grid[i];
            h->group_size[i] = (uint16_t)block[i];
        }
        h->grid_dims = 3;
        h->dynamic_lds_size = shared_bytes;
    }
    char* const at = direct_block(ctx, pipe->args_size ? pipe->args_size : 4);
    if (!at) return 1; // the queue failed: ctx->execution_failed says so
    if (pipe->args_size) direct_write(at, args, pipe->args_size);

    hsa_kernel_dispatch_packet_t packet;
    memset(&packet, 0, sizeof packet);
    packet.setup = 3 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    packet.workgroup_size_x = (uint16_t)block[0];
    packet.workgroup_size_y = (uint16_t)block[1];
    packet.workgroup_size_z = (uint16_t)block[2];
    packet.grid_size_x = grid[0] * block[0];
    packet.grid_size_y = grid[1] * block[1];
    packet.grid_size_z = grid[2] * block[2];
    packet.private_segment_size = pipe->private_size;
    packet.group_segment_size = shared_bytes ? ((pipe->group_size + 15) & ~15u) + shared_bytes : pipe->group_size;
    packet.kernel_object = pipe->object;
    packet.kernarg_address = at;
    const DirectFill* const arriving = dq->arriving;
    if (arriving) {
        // The queue goes no further until the copy is done.
        hsa_barrier_and_packet_t wait;
        memset(&wait, 0, sizeof wait);
        wait.dep_signal[0] = arriving->copied;
        direct_put(ctx, &wait, direct_header(HSA_PACKET_TYPE_BARRIER_AND, 0, HSA_FENCE_SCOPE_NONE, HSA_FENCE_SCOPE_NONE));
    }
    if (dq->reading) packet.completion_signal = dq->reading->read;
    dq->arriving = dq->reading = NULL;
    const int fresh = dq->fresh, behind = ordered || fresh || dq->after_copy;
    dq->fresh = dq->after_copy = 0;
    // The L2 may hold what a launch read there before a fill, too.
    direct_put(ctx, &packet,
               direct_header(HSA_PACKET_TYPE_KERNEL_DISPATCH, behind, fresh || arriving ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT,
                             HSA_FENCE_SCOPE_NONE));
    dq->open = 1;
    return 1;
}

static int direct_copy(CudaCtx* ctx, void* dst, const void* src, size_t size) {
    const uint32_t n = (uint32_t)(size / 4), push[3] = {n, 0, 0}; // CopyPush
    const uint32_t grid[3] = {(n + 255) / 256, 1, 1}, block[3] = {256, 1, 1};
    void* const pointers[2] = {(void*)(uintptr_t)src, dst};
    const int launched = direct_launch(ctx, &ctx->dq->copy, grid, block, pointers, 2, push, sizeof push, 0, 1);
    ctx->dq->after_copy = launched; // HIP's uploads are over on return, too
    return launched;
}

// Copies of whole words, up to DIRECT_COPY_MAX bytes. They return 0 when the
// copy has to take HIP's stream.
static int direct_upload(CudaCtx* ctx, void* dst, const void* src, size_t size) {
    if (size == 0) return 1;
    if (size > DIRECT_COPY_MAX || size % 4 != 0 || !direct_kernel(ctx, &ctx->dq->copy)) return 0;
    char* const at = direct_block(ctx, size);
    if (!at) return 1;
    direct_write(at, src, size);
    return direct_copy(ctx, dst, at, size);
}

// `dst` must be memory the GPU can write (cuda_alloc_host's).
static int direct_download(CudaCtx* ctx, void* dst, const void* src, size_t size) {
    if (size == 0) return 1;
    if (size > DIRECT_COPY_MAX || size % 4 != 0) return 0;
    hsa_amd_pointer_info_t info = {.size = sizeof info};
    if (ctx->dq->hsa_amd_pointer_info(dst, &info, NULL, NULL, NULL) != HSA_STATUS_SUCCESS || info.type != HSA_EXT_POINTER_TYPE_HSA ||
        info.agentBaseAddress != info.hostBaseAddress)
        return 0;
    return direct_copy(ctx, dst, src, size);
}

// ---- Copies beside the launches ---------------------------------------------
//
// A matrix that has no video memory of its own is copied into a buffer ahead
// of each launch that reads it, while the launches before that one run. Such
// a fill begins once the launch that read the buffer last is done, and the
// first launch that reads it waits for the copy. The signals do all of that,
// so the host can put a whole pass of launches and fills at once.

// Wait until `signal` is 0.
static int direct_signalled(CudaCtx* ctx, hsa_signal_t signal) {
    while (ctx->dq->hsa_signal_wait_scacquire(signal, HSA_SIGNAL_CONDITION_LT, 1, 1000000000ull, HSA_WAIT_STATE_ACTIVE) >= 1)
        if (ctx->execution_failed) return 0;
    return 1;
}

static uint64_t direct_fill(CudaCtx* ctx, void* dst, const void* src, size_t size, uint64_t after) {
    DirectQueue* dq = ctx->dq;
    const uint64_t number = dq->fills + 1;
    DirectFill* const f = &dq->fill[number % DIRECT_FILLS];
    if (after && number - after >= DIRECT_FILLS) return 0;
    // Only the queues wait for these signals.
    if (!f->copied.handle && dq->hsa_amd_signal_create(0, 0, NULL, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &f->copied) != HSA_STATUS_SUCCESS) return 0;
    if (!f->read.handle && dq->hsa_amd_signal_create(0, 0, NULL, HSA_AMD_SIGNAL_AMD_GPU_ONLY, &f->read) != HSA_STATUS_SUCCESS) return 0;
    if (!direct_signalled(ctx, f->copied) || !direct_signalled(ctx, f->read)) return 0;
    dq->hsa_signal_store_screlease(f->copied, 1);
    dq->hsa_signal_store_screlease(f->read, 1);
    if (!direct_ok(dq, dq->hsa_amd_memory_async_copy(dst, dq->gpu, src, dq->cpu, size, after != 0, after ? &dq->fill[after % DIRECT_FILLS].read : NULL, f->copied),
                   "hsa_amd_memory_async_copy")) {
        dq->hsa_signal_store_screlease(f->copied, 0);
        dq->hsa_signal_store_screlease(f->read, 0);
        return 0;
    }
    return dq->fills = number;
}

// All launches are done, or never will be: let every fill end, those too that
// no launch has read.
static void direct_end_fills(CudaCtx* ctx) {
    DirectQueue* dq = ctx->dq;
    dq->arriving = dq->reading = NULL;
    for (int i = 0; i < DIRECT_FILLS; ++i)
        if (dq->fill[i].read.handle) dq->hsa_signal_store_screlease(dq->fill[i].read, 0);
    for (int i = 0; i < DIRECT_FILLS; ++i)
        if (dq->fill[i].copied.handle)
            for (int tries = 0; tries < 10; ++tries) // seconds, should the GPU be gone
                if (dq->hsa_signal_wait_scacquire(dq->fill[i].copied, HSA_SIGNAL_CONDITION_LT, 1, 1000000000ull, HSA_WAIT_STATE_ACTIVE) < 1) break;
}
#endif // ZINC_ROCM_DIRECT
