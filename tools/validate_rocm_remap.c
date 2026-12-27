// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_remap.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-remap
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-remap [rounds]
// System memory that leaves a reserved buffer and other memory that comes to
// the same addresses, as in a Qwen4 K/V cache whose rows shrink and grow
// (paged_rows.zig): the GPU must read what the CPU wrote to the new memory,
// not the old pages (flush_translations). It only reads, so that a failure
// does not write to memory that was freed.
#include "cuda_shim.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MB = 1 << 20, SIZE = 64 * MB, WORDS = SIZE / 4 };
static const char *kernel =
    "struct Push { unsigned n; };\n"
    "extern \"C\" __global__ void copy_words(const unsigned* from, unsigned* to, Push p) {\n"
    "    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n"
    "    if (i < p.n) to[i] = from[i];\n"
    "}\n";

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error() ? cuda_last_error() : "");
    exit(1);
}
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static uint32_t word(unsigned round, unsigned i) { return round * 2654435761u + i; }

int main(int argc, char **argv) {
    const int rounds = argc > 1 ? atoi(argv[1]) : 40;
    CudaCtx *ctx = cuda_init(0);
    if (!ctx) fail("device");
    CudaPipe *copy = cuda_create_pipeline(ctx, kernel, "copy_words", NULL, 0);
    CudaBuf *out = cuda_create_buffer(ctx, SIZE), *in = NULL;
    uint32_t *got = malloc(SIZE);
    if (!copy || !out || !got) fail("setup");
    size_t wrong = 0;
    double unmapping = 0;
    int bad = 0;
    for (int round = 0; round < rounds; round++) {
        // Also give the addresses back now and then: a new buffer gets them again.
        if (round % 4 == 0) {
            if (in) cuda_free_buffer(in);
            in = rocm_reserve_buffer(ctx, SIZE);
            if (!in) fail("addresses");
        }
        // In two parts of changing sizes, as a cache grows.
        const size_t first = (size_t)(1 + round % 31) * 2 * MB;
        void *a, *b;
        if (!rocm_map_pages(ctx, in, 0, first, &a) || !rocm_map_pages(ctx, in, first, SIZE - first, &b)) fail("mapping");
        for (unsigned i = 0; i < WORDS; i++) (i < first / 4 ? (uint32_t *)a + i : (uint32_t *)b + (i - first / 4))[0] = word(round, i);
        const uint32_t grid[3] = {WORDS / 256, 1, 1}, block[3] = {256, 1, 1}, n = WORDS;
        CudaCmd *cmd = cuda_begin_command(ctx);
        cuda_dispatch(cmd, copy, grid, block, (CudaBuf *[]){in, out}, 2, &n, sizeof n, 0);
        cuda_commit_and_wait(cmd);
        cuda_download(ctx, out, got, SIZE);
        if (cuda_execution_failed(ctx)) fail("launch");
        size_t here = 0;
        for (unsigned i = 0; i < WORDS; i++) here += got[i] != word(round, i);
        wrong += here;
        bad += here != 0;
        // All of it leaves, or the second part and then the rest, or both parts together.
        const double t = now();
        const RocmRange both[2] = {{in, first, SIZE}, {in, 0, first}};
        if (round % 3 == 2) rocm_unmap_ranges(ctx, both, 2);
        else {
            if (round % 3 == 1) rocm_unmap_pages(ctx, in, first, SIZE);
            rocm_unmap_pages(ctx, in, 0, SIZE);
        }
        unmapping += now() - t;
    }
    cuda_free_buffer(in);
    printf("%s: %d rounds, %d with old memory, %zu words of %zu; unmapping 64 MiB %.2f ms\n", wrong ? "FAIL" : "PASS", rounds, bad, wrong, (size_t)rounds * WORDS, unmapping / rounds);
    return wrong != 0;
}
