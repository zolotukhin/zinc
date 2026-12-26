// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_inkling_attention.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-inkling-attention
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-inkling-attention
//
// Inkling's prompt attention with keys read once for 24 queries
// (inkling_attention_far, inkling_attention_near) against inkling_attention,
// which reads them for every head and row. Every word must match, in the
// tiles' partial results and after both merges: sliding and global visits, at
// positions around the window, the end of the ring and the tiles' borders, in
// panels of 1 to 64 rows. Keys and values that no row may use are NaN.
// Then it times a full panel of each.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { DIM = 128, HEADS = 24, KV = 8, REL = 16, EXTENT = 1024, TILE = 128, PANEL = 64, STRIDE = DIM + 2 };
typedef struct {
    unsigned dim, heads, kv_heads, capacity, window, rel_dim, rel_extent, tiles, first_row;
    unsigned rows, first_tile, split;
} Attention;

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
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    const float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static unsigned smaller(unsigned a, unsigned b) { return a < b ? a : b; }

typedef struct { CudaCtx *ctx; CudaPipe *old, *lanes, *far, *near, *merge, *merge_long; } Gpu;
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
static float *floats(size_t n, float scale) {
    float *x = host(n * 4);
    for (size_t i = 0; i < n; i++) x[i] = scale * normal();
    return x;
}

typedef struct { CudaBuf *q, *rel, *bias, *k, *v, *step, *sink, *gate, *part, *out; Attention p; unsigned position; } Case;
static size_t part_words(const Case *c) { return (size_t)c->p.rows * HEADS * c->p.tiles * STRIDE; }

// A panel of `rows` tokens from `position` on, as first_row of a chunk.
static Case make(Gpu *g, unsigned window, unsigned capacity, unsigned position, unsigned rows, unsigned first_row) {
    Case c;
    memset(&c, 0, sizeof c);
    c.position = position;
    const unsigned end = position + rows, tiles = (end + TILE - 1) / TILE;
    c.p = (Attention){DIM, HEADS, KV, capacity, window, REL, EXTENT, window ? smaller(tiles, window / TILE) : tiles, first_row, rows, 0, 0};
    const size_t queries = (size_t)(first_row + rows) * HEADS, row = KV * DIM;
    _Float16 *k = host(capacity * row * 2), *v = host(capacity * row * 2);
    const unsigned oldest = window && position + 1 > window ? position + 1 - window : 0;
    for (size_t i = 0; i < capacity * row; i++) k[i] = v[i] = (_Float16)NAN;
    for (unsigned at = oldest; at < end; at++)
        for (size_t d = 0; d < row; d++) {
            k[(at % capacity) * row + d] = (_Float16)normal();
            v[(at % capacity) * row + d] = (_Float16)normal();
        }
    float *q = floats(queries * DIM, 1.5f), *rel = floats(queries * REL, 1.0f), *bias = floats((size_t)EXTENT * REL, 0.5f);
    float *sink = floats(queries, 1.0f), *gate = floats(queries * DIM, 2.0f);
    const unsigned step = position - first_row;
    c.q = upload(g->ctx, q, queries * DIM * 4); c.rel = upload(g->ctx, rel, queries * REL * 4);
    c.bias = upload(g->ctx, bias, (size_t)EXTENT * REL * 4); c.k = upload(g->ctx, k, capacity * row * 2);
    c.v = upload(g->ctx, v, capacity * row * 2); c.step = upload(g->ctx, &step, 4);
    c.sink = upload(g->ctx, sink, queries * 4); c.gate = upload(g->ctx, gate, queries * DIM * 4);
    c.part = cuda_create_buffer(g->ctx, part_words(&c) * 4); c.out = cuda_create_buffer(g->ctx, queries * DIM * 4);
    if (!c.part || !c.out) fail("device allocation");
    free(q); free(rel); free(bias); free(k); free(v); free(sink); free(gate);
    return c;
}
static void release(Case *c) {
    CudaBuf *b[] = {c->q, c->rel, c->bias, c->k, c->v, c->step, c->sink, c->gate, c->part, c->out};
    for (unsigned i = 0; i < sizeof b / sizeof *b; i++) cuda_free_buffer(b[i]);
}

static const uint32_t block[3] = {64, 1, 1};
static void each_query(CudaCmd *cmd, CudaPipe *kernel, Case *c) {
    CudaBuf *b[] = {c->q, c->rel, c->bias, c->k, c->v, c->part, c->step, c->sink, c->gate, c->out};
    const uint32_t grid[3] = {HEADS, c->p.rows, c->p.tiles};
    cuda_dispatch(cmd, kernel, grid, block, b, 10, &c->p, sizeof c->p, 0);
}
// As a prompt's panel launches them (ForwardInkling.attention).
static void shared(CudaCmd *cmd, Gpu *g, Case *c, unsigned far) {
    Attention p = c->p;
    for (p.first_tile = 0; p.first_tile < far; p.first_tile += 64) {
        CudaBuf *b[] = {c->q, c->k, c->v, c->part, c->step};
        const uint32_t grid[3] = {KV, (p.rows + 7) / 8, far - p.first_tile < 64 ? far - p.first_tile : 64};
        (p.first_tile ? rocm_dispatch_unordered : cuda_dispatch)(cmd, g->far, grid, block, b, 5, &p, sizeof p, 0);
    }
    p.first_tile = far;
    CudaBuf *b[] = {c->q, c->rel, c->bias, c->k, c->v, c->part, c->step};
    const uint32_t grid[3] = {KV, (p.rows + 7) / 8, p.tiles - far};
    (far ? rocm_dispatch_unordered : cuda_dispatch)(cmd, g->near, grid, block, b, 7, &p, sizeof p, 0);
}
static void merge(CudaCmd *cmd, CudaPipe *kernel, Case *c) {
    CudaBuf *b[] = {c->part, c->sink, c->gate, c->out};
    const uint32_t grid[3] = {HEADS, c->p.rows, 1};
    cuda_dispatch(cmd, kernel, grid, block, b, 4, &c->p, sizeof c->p, 0);
}

static unsigned g_cases;
static size_t g_words;
static void same(const Case *c, const char *what, const float *a, const float *b, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (memcmp(a + i, b + i, 4)) {
            fprintf(stderr, "FAIL window %u position %u rows %u tiles %u: %s differs at word %zu, %a against %a\n",
                    c->p.window, c->position, c->p.rows, c->p.tiles, what, i, (double)a[i], (double)b[i]);
            exit(1);
        }
    g_words += n;
}
static void run(Gpu *g, Case *c, int kind, unsigned far, float *part, float *out) {
    const size_t bytes = part_words(c) * 4, from = (size_t)c->p.first_row * HEADS * DIM * 4, answers = (size_t)c->p.rows * HEADS * DIM * 4;
    float *before = host(bytes);
    // What a kernel leaves alone, the channels of a tile without keys, is zero.
    memset(before, 0, bytes);
    cuda_upload(g->ctx, c->part, before, bytes);
    CudaCmd *cmd = cuda_begin_command(g->ctx);
    if (kind == 2) shared(cmd, g, c, far); else each_query(cmd, kind ? g->lanes : g->old, c);
    merge(cmd, kind == 2 ? g->merge_long : g->merge, c);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(g->ctx)) fail("run");
    float *all = host(from + answers);
    cuda_download(g->ctx, c->part, part, bytes);
    cuda_download(g->ctx, c->out, all, from + answers);
    memcpy(out, (char *)all + from, answers);
    free(all); free(before);
}
static void check(Gpu *g, unsigned window, unsigned capacity, unsigned position, unsigned rows, unsigned first_row) {
    Case c = make(g, window, capacity, position, rows, first_row);
    if (c.p.tiles > 1) {
        const size_t words = part_words(&c), answers = (size_t)rows * HEADS * DIM;
        const unsigned far = !window && position + 1 > EXTENT ? (position + 1 - EXTENT) / TILE : 0;
        float *a = host(words * 4), *b = host(words * 4), *x = host(answers * 4), *y = host(answers * 4);
        run(g, &c, 0, 0, a, x);
        for (size_t i = 0; i < answers; i++) if (!isfinite(x[i])) fail("the reference used a key that no row may use");
        for (int kind = 1; kind < 3; kind++) {
            run(g, &c, kind, far, b, y);
            same(&c, kind == 1 ? "lanes' tiles" : "shared tiles", a, b, words);
            same(&c, kind == 1 ? "lanes' output" : "shared output", x, y, answers);
        }
        free(a); free(b); free(x); free(y);
        g_cases++;
    }
    release(&c);
}
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static void measure(Gpu *g, unsigned window, unsigned capacity, unsigned position) {
    Case c = make(g, window, capacity, position, PANEL, 0);
    const unsigned far = !window && position + 1 > EXTENT ? (position + 1 - EXTENT) / TILE : 0, launches = 400;
    const double keys = (double)launches * PANEL * HEADS * (window ? smaller(window, position + 1) : position + 32);
    for (int kind = 1; kind < 3; kind++) {
        double best = 1e9;
        for (int round = 0; round < 5; round++) {
            CudaCmd *cmd = cuda_begin_command(g->ctx);
            for (unsigned i = 0; i < launches; i++) { if (kind == 2) shared(cmd, g, &c, far); else each_query(cmd, g->lanes, &c); }
            const double start = seconds();
            cuda_commit_and_wait(cmd);
            const double took = seconds() - start;
            if (took < best) best = took;
        }
        if (cuda_execution_failed(g->ctx)) fail("timing");
        printf("%s visit at %u, %s: %.1f us a panel, %.1f billion keys a second\n", window ? "sliding" : "global", position,
               kind == 1 ? "a launch block for every query" : "keys read once for 24 queries", 1e6 * best / launches, 1e-9 * keys / best);
    }
    release(&c);
}

int main(void) {
    Gpu g;
    memset(&g, 0, sizeof g);
    char *src = source();
    g.ctx = cuda_init(0);
    if (!g.ctx) fail("GPU init");
    g.old = pipe(g.ctx, src, "inkling_attention");
    g.lanes = pipe(g.ctx, src, "inkling_attention_lanes");
    g.far = pipe(g.ctx, src, "inkling_attention_far");
    g.near = pipe(g.ctx, src, "inkling_attention_near");
    g.merge = pipe(g.ctx, src, "inkling_attention_merge");
    g.merge_long = pipe(g.ctx, src, "inkling_attention_merge_long");

    const unsigned window = EXTENT, ring = EXTENT + PANEL;
    static const unsigned rows[] = {64, 1, 3, 8, 9, 28, 63};
    static const unsigned sliding[] = {66, 100, 127, 128, 200, 961, 1000, 1023, 1024, 1025, 1060, 1087, 1088, 1151, 2175, 5000, 100003, 258001};
    static const unsigned global[] = {66, 127, 128, 500, 1000, 1023, 1024, 1100, 1151, 1152, 1279, 2047, 3003, 4090};
    for (unsigned r = 0; r < sizeof rows / sizeof *rows; r++) {
        for (unsigned i = 0; i < sizeof sliding / sizeof *sliding; i++) check(&g, window, ring, sliding[i], rows[r], i % 3 ? 0 : 64);
        for (unsigned i = 0; i < sizeof global / sizeof *global; i++) check(&g, 0, 4224, global[i], rows[r], i % 3 ? 0 : 64);
    }
    printf("%u panels, %zu words: every word matches\n", g_cases, g_words);
    measure(&g, window, ring, 5000);
    measure(&g, 0, 4224, 1000);
    measure(&g, 0, 4224, 4096);
    free(src);
    return 0;
}
