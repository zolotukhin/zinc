// Check the ROCm shim's direct queue (src/rocm/rocm_direct.h) against HIP's stream.
//
// 1. Random work on one buffer: copies between its two halves with new push
//    constants every time, launches that share nothing and need no order,
//    uploads and downloads of all sizes, half of the uploads read at once by
//    a launch without order, and now and then a change from one queue to the
//    other. A model on the CPU does the same; every download and the whole
//    buffer at the end must match it. Many times more launches than the
//    argument ring holds, so stale arguments or lost order show up.
// 2. Commands committed asynchronously and waited for later.
// 3. The time of a launch in a chain of dependent ones, on both queues.
//
// Build and run on the ROCm node (docs/ROCM_NATIVE_CONTEXT.md has the line):
//   validate_rocm_direct [launches [seed]]
//
// Or only this, with a word instead of the numbers:
//   validate_rocm_direct fault
// A launch writes far outside its buffer. The wait for it must end within seconds, with
// the context marked as failed, so that a server says so instead of hanging. The kernel
// logs a page fault of this process.
#include "cuda_shim.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { HALF = 1 << 16, WORDS = 2 * HALF, WINDOW = 4096 };
typedef struct { uint32_t n, src_offset, dst_offset; } CopyPush;

static uint64_t rng;
static uint32_t next(uint32_t below) {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return (uint32_t)((rng >> 11) % below);
}
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static char* read_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    rewind(f);
    char* s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) exit(2);
    s[n] = 0;
    fclose(f);
    return s;
}

static CudaCtx* ctx;
static CudaPipe* copy;
static CudaBuf* buf;
static uint32_t model[WORDS], got[WORDS];

static void launch(CudaCmd* cmd, uint32_t from, uint32_t to, uint32_t n, int ordered) {
    const uint32_t grid[3] = {(n + 255) / 256, 1, 1}, block[3] = {256, 1, 1};
    const CopyPush push = {n, from, to};
    CudaBuf* bufs[2] = {buf, buf};
    (ordered ? cuda_dispatch : rocm_dispatch_unordered)(cmd, copy, grid, block, bufs, 2, &push, sizeof push, 0);
}

static int same(uint32_t at, uint32_t n, const char* what, uint32_t step) {
    for (uint32_t i = 0; i < n; ++i)
        if (got[i] != model[at + i]) {
            printf("FAIL: %s after launch %u: word %u is %08x, expected %08x\n", what, step, at + i, got[i], model[at + i]);
            return 0;
        }
    return 1;
}

// A launch that writes 8 GiB past the buffer.
static int fault(void) {
    alarm(60);
    CudaCmd* cmd = cuda_begin_command(ctx);
    launch(cmd, 0, HALF, 256, 1);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) return 1;
    cmd = cuda_begin_command(ctx);
    launch(cmd, 0, 1u << 31, 256, 1);
    launch(cmd, 0, HALF, 256, 1);
    const double t0 = seconds();
    cuda_commit_and_wait(cmd);
    const double t1 = seconds();
    const int noticed = cuda_execution_failed(ctx);
    printf("a launch outside its buffer: %s after %.2f s\n", noticed ? "noticed" : "not noticed", t1 - t0);
    fflush(stdout);
    // Nothing on the way out may wait for the queue either.
    cuda_free_buffer(buf);
    cuda_free_pipeline(copy);
    cuda_destroy(ctx);
    printf("closed after another %.2f s\n%s\n", seconds() - t1, noticed ? "PASS" : "FAIL");
    return !noticed;
}

int main(int argc, char** argv) {
    const int only_fault = argc > 1 && !strcmp(argv[1], "fault");
    const uint32_t launches = argc > 1 && !only_fault ? (uint32_t)atoi(argv[1]) : 100000;
    rng = argc > 2 ? strtoull(argv[2], NULL, 0) : 0x9e3779b97f4a7c15ull;
    if (!rng) rng = 1;
    ctx = cuda_init(0);
    if (!ctx) { fprintf(stderr, "no GPU: %s\n", cuda_last_error()); return 2; }
    char* source = read_file("src/shaders/cuda/kernels.cu");
    copy = cuda_create_pipeline(ctx, source, "copy_f32", NULL, 0);
    buf = cuda_create_buffer(ctx, sizeof model);
    uint32_t* host = cuda_alloc_host(sizeof model);
    if (!copy || !buf || !host) { fprintf(stderr, "setup: %s\n", cuda_last_error()); return 2; }
    const int direct = rocm_direct_launches(ctx, 1);
    printf("direct queue: %s\n", direct ? "open" : "not available, HIP's stream only");
    if (only_fault) return fault();

    for (uint32_t i = 0; i < WORDS; ++i) model[i] = (uint32_t)i * 2654435761u;
    cuda_upload(ctx, buf, model, sizeof model);
    uint32_t moves = 0, uploads = 0, downloads = 0, free_order = 0, changes = 0;
    CudaCmd* cmd = cuda_begin_command(ctx);
    int on = 1;
    for (uint32_t step = 0; step < launches && !cuda_execution_failed(ctx); ++step) {
        const uint32_t kind = next(1000), n = 1 + next(next(8) ? 600 : WINDOW);
        const uint32_t half = next(2) * HALF, from = half + next(HALF - WINDOW), to = (HALF - half) + next(HALF - WINDOW);
        if (kind < 40) { // two launches without order on parts of their own, behind an ordered one
            launch(cmd, from, to, n, 1);
            memcpy(model + to, model + from, 4 * n);
            const uint32_t a = next(HALF / 2 - WINDOW), b = HALF / 2 + next(HALF / 2 - WINDOW);
            launch(cmd, a, HALF + a, 256, 1);
            memcpy(model + HALF + a, model + a, 4 * 256);
            launch(cmd, b, HALF + b, 256, 0);
            memcpy(model + HALF + b, model + b, 4 * 256);
            free_order++;
        } else if (kind < 60) {
            const uint32_t words = 1 + next(next(4) ? 2048 : 40000), at = next(WORDS - words);
            for (uint32_t i = 0; i < words; ++i) host[i] = model[at + i] = (uint32_t)rng * (i + 1) + step;
            CudaBuf* view = cuda_alias_buffer(buf, 4 * (size_t)at, 4 * (size_t)words);
            cuda_upload(ctx, view, host, 4 * (size_t)words);
            cuda_free_buffer(view);
            uploads++;
            if (next(2)) {
                const uint32_t most = words < WINDOW ? words : WINDOW, m = at < HALF && at + most > HALF ? HALF - at : most;
                const uint32_t dst = (at < HALF ? HALF : 0) + next(HALF - WINDOW);
                launch(cmd, at, dst, m, 0);
                memcpy(model + dst, model + at, 4 * m);
            }
        } else if (kind < 70) {
            const uint32_t words = 1 + next(next(4) ? 2048 : 40000), at = next(WORDS - words);
            CudaBuf* view = cuda_alias_buffer(buf, 4 * (size_t)at, 4 * (size_t)words);
            if (next(2)) {
                cuda_download(ctx, view, got, 4 * (size_t)words);
            } else {
                cuda_download_async(ctx, view, host, 4 * (size_t)words);
                cuda_commit_and_wait(cmd);
                cmd = cuda_begin_command(ctx);
                memcpy(got, host, 4 * (size_t)words);
            }
            cuda_free_buffer(view);
            downloads++;
            if (!same(at, words, "download", step)) return 1;
        } else if (kind < 73) {
            on = !on;
            rocm_direct_launches(ctx, on);
            changes++;
        } else {
            launch(cmd, from, to, n, 1);
            memcpy(model + to, model + from, 4 * n);
            moves++;
        }
    }
    cuda_commit_and_wait(cmd);
    cuda_download(ctx, buf, got, sizeof got);
    if (cuda_execution_failed(ctx) || !same(0, WORDS, "the buffer", launches)) return 1;
    printf("random work: %u copies, %u groups without order, %u uploads, %u downloads, %u changes of queue\n", moves, free_order,
           uploads, downloads, changes);

    // Commands waited for out of step, as the slots' overlapping passes do.
    rocm_direct_launches(ctx, 1);
    CudaCmd* open[8] = {0};
    for (uint32_t i = 0; i < 4000; ++i) {
        const uint32_t slot = i % 8;
        if (open[slot]) {
            cuda_wait(open[slot]);
            const uint32_t value = host[slot * 1024];
            if (value != i - 8) { printf("FAIL: command %u left %u\n", i - 8, value); return 1; }
        }
        host[8192 + slot] = i;
        open[slot] = cuda_begin_command(ctx);
        CudaBuf* one = cuda_alias_buffer(buf, 4 * (size_t)slot, 4);
        cuda_upload_async(ctx, one, &host[8192 + slot], 4);
        for (int k = 0; k < 20; ++k) launch(open[slot], slot, HALF + slot, 1, 1);
        CudaBuf* out = cuda_alias_buffer(buf, 4 * (size_t)(HALF + slot), 4);
        cuda_download_async(ctx, out, &host[slot * 1024], 4);
        cuda_commit_async(open[slot]);
        cuda_free_buffer(one);
        cuda_free_buffer(out);
    }
    for (int i = 0; i < 8; ++i) cuda_wait(open[i]);
    if (cuda_execution_failed(ctx)) return 1;
    printf("4000 commands waited for later: right values\n");

    for (int mode = 0; mode <= direct; ++mode) for (uint32_t blocks = 1; blocks <= 256; blocks *= 16) {
        rocm_direct_launches(ctx, mode);
        double best = 1e9, record = 0;
        for (int r = 0; r < 12; ++r) {
            cmd = cuda_begin_command(ctx);
            launch(cmd, 0, HALF, 256, 1);
            cuda_commit_and_wait(cmd);
            cmd = cuda_begin_command(ctx);
            const double t0 = seconds();
            for (uint32_t i = 0; i < 2000; ++i) launch(cmd, i % 2 ? HALF : 0, i % 2 ? 0 : HALF, 256 * blocks, 1);
            const double t1 = seconds();
            cuda_commit_and_wait(cmd);
            const double t2 = seconds();
            if (t2 - t0 < best) { best = t2 - t0; record = t1 - t0; }
        }
        printf("%-12s %3u blocks: %.3f us a launch in a chain of 2000, %.3f us to record one\n", mode ? "direct queue" : "HIP's stream",
               blocks, best / 2000 * 1e6, record / 2000 * 1e6);
    }
    cuda_free_buffer(buf);
    cuda_free_host(host);
    cuda_free_pipeline(copy);
    cuda_destroy(ctx);
    puts("PASS");
    return 0;
}
