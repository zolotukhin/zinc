// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_inkling_q4.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-inkling-q4
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-inkling-q4
//
// Inkling's 4-bit prompt products with a tile's activations fetched once for
// 256 rows (inkling_q4_0_panel) against inkling_q4_0_wmma4, whose waves fetch
// them again and again. Every word must match, those of columns without a
// route included, which neither may write: projections and routed experts, in
// both layouts of the weights, with 1 to 1,024 tokens. Then it times both at
// the sizes of the model.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { float scale; int8_t x[32]; } Q8Block;
typedef struct { unsigned rows, cols, count, routes, per_route, blocked; } Tile;
enum { ROUTES = 8, MISSING = -1 };

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static char *source(void) {
    static const char *names[] = {"src/shaders/cuda/kernels.cu", "src/shaders/cuda/inkling.cu"};
    char *s = NULL;
    size_t used = 0;
    for (int i = 0; i < 2; i++) {
        FILE *f = fopen(names[i], "rb");
        if (!f || fseek(f, 0, SEEK_END)) fail("open kernel source");
        const long n = ftell(f);
        if (n < 0 || fseek(f, 0, SEEK_SET)) fail("kernel source size");
        s = realloc(s, used + (size_t)n + 2);
        if (!s || fread(s + used, 1, (size_t)n, f) != (size_t)n) fail("read kernel source");
        fclose(f);
        used += (size_t)n;
        s[used++] = '\n';
        s[used] = 0;
    }
    return s;
}
static uint64_t g_rng = 0x6a09e667f3bcc909ull;
static uint64_t rnd64(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return g_rng;
}
static uint32_t rnd(void) { return (uint32_t)(rnd64() >> 32); }
static unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

typedef struct { CudaCtx *ctx; CudaPipe *waves, *panel; } Gpu;
static CudaPipe *pipe(CudaCtx *ctx, const char *src, const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) { fprintf(stderr, "compile %s\n", name); fail("compile"); }
    return p;
}
static CudaBuf *upload(CudaCtx *ctx, const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, data, bytes);
    return b;
}

// Random weights with half scales between 2^-9 and 2^-3, as Q4_0 rows (blocks
// of a scale and 16 bytes) or in the experts' tiles of four rows and four
// blocks (256 bytes of weights, then the 16 scales).
static unsigned short half_scale(void) {
    const uint32_t r = rnd();
    return (unsigned short)((r & 0x83ff) | ((6 + (r >> 16) % 7) << 10));
}
static unsigned char *weights(size_t bytes, int blocked) {
    unsigned char *w = host(bytes + 8);
    for (size_t i = 0; i < bytes; i += 8) {
        const uint64_t v = rnd64() * 0x9e3779b97f4a7c15ull;
        memcpy(w + i, &v, 8);
    }
    const size_t apart = blocked ? 288 : 18, scales = blocked ? 16 : 1, at = blocked ? 256 : 0;
    for (size_t i = 0; i < bytes; i += apart) for (size_t s = 0; s < scales; s++) {
        const unsigned short h = half_scale();
        memcpy(w + i + at + 2 * s, &h, 2);
    }
    return w;
}
static Q8Block *activations(size_t n) {
    Q8Block *x = host(n * sizeof(Q8Block));
    for (size_t i = 0; i < n; i++) {
        x[i].scale = rnd() % 64 ? ldexpf(1.0f + (float)(rnd() >> 9) / 8388608.0f, -6 - (int)(rnd() % 6)) : 0.0f;
        const int full = rnd() % 16 == 0;
        for (int b = 0; b < 32; b++) x[i].x[b] = (int8_t)(full ? (rnd() & 1 ? 127 : -127) : (int)(rnd() % 255) - 127);
    }
    return x;
}

// Every token takes ROUTES different experts, some far more often than others;
// an expert's routes fill tiles of 64 (build_expert_order_padded).
static unsigned route(unsigned count, unsigned experts, unsigned *order, unsigned *groups) {
    unsigned *ids = host((size_t)count * ROUTES * 4), tiles = 0;
    for (unsigned t = 0; t < count; t++) for (unsigned s = 0; s < ROUTES; s++) {
        int again;
        do {
            ids[t * ROUTES + s] = (unsigned)((double)experts * pow(rnd() / 4294967296.0, 1.35));
            again = 0;
            for (unsigned q = 0; q < s; q++) again |= ids[t * ROUTES + q] == ids[t * ROUTES + s];
        } while (again);
    }
    for (unsigned e = 0; e < experts; e++) {
        unsigned n = 0;
        for (unsigned r = 0; r < count * ROUTES; r++) if (ids[r] == e) {
            if (n % 64 == 0) groups[tiles + n / 64] = e;
            order[tiles * 64 + n++] = (r / ROUTES) << 16 | r % ROUTES;
        }
        tiles += (n + 63) / 64;
    }
    free(ids);
    return tiles;
}

static void run(Gpu *g, int panel, unsigned tiles, CudaBuf *const *args, const Tile *p, unsigned times) {
    const uint32_t grid[3] = {panel ? (p->rows + 255) / 256 : (p->rows + 31) / 32, tiles, 1}, block[3] = {panel ? 512 : 64, 1, 1};
    CudaCmd *cmd = cuda_begin_command(g->ctx);
    for (unsigned i = 0; i < times; i++) cuda_dispatch(cmd, panel ? g->panel : g->waves, grid, block, args, 5, p, sizeof *p, 0);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(g->ctx)) fail("run");
}

static unsigned long long g_words;
static int check(Gpu *g, Tile p, unsigned experts, int timed) {
    const unsigned blocks = p.cols / 32, slots = p.routes ? p.count * p.routes : p.count, inputs = p.per_route ? slots : p.count;
    const unsigned tiles = p.routes ? (slots + 63 * smaller(slots, experts)) / 64 : (p.count + 63) / 64;
    const size_t weight_bytes = (size_t)experts * p.rows * blocks * 18, words = (size_t)slots * p.rows;
    unsigned char *w = weights(weight_bytes, (int)p.blocked);
    Q8Block *x = activations((size_t)inputs * blocks);
    unsigned *order = host((size_t)tiles * 256), *groups = host((size_t)tiles * 4);
    memset(order, MISSING, (size_t)tiles * 256);
    memset(groups, MISSING, (size_t)tiles * 4);
    const unsigned filled = p.routes ? route(p.count, experts, order, groups) : tiles;
    float *none = host(words * 4), *a = host(words * 4), *b = host(words * 4);
    for (size_t i = 0; i < words; i++) none[i] = -7.5f;
    CudaBuf *args[] = {upload(g->ctx, w, weight_bytes), upload(g->ctx, x, (size_t)inputs * blocks * sizeof *x),
                       upload(g->ctx, order, (size_t)tiles * 256), upload(g->ctx, groups, (size_t)tiles * 4), upload(g->ctx, none, words * 4)};
    run(g, 0, tiles, args, &p, 1);
    cuda_download(g->ctx, args[4], a, words * 4);
    cuda_upload(g->ctx, args[4], none, words * 4);
    run(g, 1, tiles, args, &p, 1);
    cuda_download(g->ctx, args[4], b, words * 4);
    g_words += words;
    size_t differ = 0, first = 0;
    for (size_t i = 0; i < words; i++) if (memcmp(a + i, b + i, 4)) { if (!differ++) first = i; }
    if (differ) {
        printf("%u x %u, %u tokens, routes %u, per route %u, tiled %u: %zu of %zu words differ, first in column %zu, row %zu: %.9g and %.9g\n",
               p.rows, p.cols, p.count, p.routes, p.per_route, p.blocked, differ, words, first / p.rows, first % p.rows, a[first], b[first]);
    }
    if (timed) {
        double best[2] = {1e9, 1e9};
        for (int round = 0; round < 5; round++) for (int k = 0; k < 2; k++) {
            const double t = seconds();
            run(g, k, tiles, args, &p, 30);
            best[k] = fmin(best[k], (seconds() - t) / 30);
        }
        printf("%-7s %4u x %4u, %4u tokens, %3u tiles: %7.1f us before, %7.1f us now, %.2fx\n",
               p.routes ? "experts" : "dense", p.rows, p.cols, p.count, filled, 1e6 * best[0], 1e6 * best[1], best[0] / best[1]);
        fflush(stdout);
    }
    for (int i = 0; i < 5; i++) cuda_free_buffer(args[i]);
    free(w); free(x); free(order); free(groups); free(none); free(a); free(b);
    return differ != 0;
}

int main(void) {
    Gpu g = {.ctx = cuda_init(0)};
    if (!g.ctx) fail("no device");
    char *src = source();
    g.waves = pipe(g.ctx, src, "inkling_q4_0_wmma4");
    g.panel = pipe(g.ctx, src, "inkling_q4_0_panel");
    static const unsigned rows[] = {16, 240, 384, 1024, 2304, 3072}, cols[] = {128, 1152, 2304, 3072};
    static const unsigned counts[] = {1, 15, 16, 17, 33, 48, 63, 64, 65, 130, 301, 1024};
    int bad = 0, panels = 0;
    for (unsigned r = 0; r < 6; r++) for (unsigned c = 0; c < 4; c++) for (unsigned n = 0; n < 12; n++) {
        bad += check(&g, (Tile){rows[r], cols[c], counts[n], 0, 0, 0}, 1, 0);
        panels++;
        if (rows[r] * cols[c] > 2304 * 1152 || counts[n] > 301) continue;
        for (unsigned kind = 0; kind < 4; kind++) {
            bad += check(&g, (Tile){rows[r], cols[c], counts[n], ROUTES, kind & 1, kind >> 1}, 24, 0);
            panels++;
        }
    }
    printf("%d matrices, %llu words: %s\n", panels, g_words, bad ? "DIFFERENT" : "no difference");
    bad += check(&g, (Tile){3072, 2304, 1024, 0, 0, 0}, 1, 1);
    bad += check(&g, (Tile){2304, 3072, 1024, 0, 0, 0}, 1, 1);
    bad += check(&g, (Tile){1024, 2304, 1024, 0, 0, 0}, 1, 1);
    bad += check(&g, (Tile){384, 2304, 1024, 0, 0, 0}, 1, 1);
    bad += check(&g, (Tile){2304, 2304, 1024, ROUTES, 0, 1}, 128, 1);
    bad += check(&g, (Tile){2304, 1152, 1024, ROUTES, 1, 1}, 128, 1);
    bad += check(&g, (Tile){2304, 2304, 200, ROUTES, 0, 1}, 128, 1);
    bad += check(&g, (Tile){2304, 1152, 200, ROUTES, 1, 1}, 128, 1);
    puts(bad ? "FAILED" : "PASSED");
    free(src);
    return bad != 0;
}
