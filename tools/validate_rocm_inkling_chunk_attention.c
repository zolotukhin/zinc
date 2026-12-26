// Run only on a GPU test host. No model is loaded.
// cc -O3 -march=x86-64-v3 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_inkling_chunk_attention.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-inkling-chunk-attention
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-inkling-chunk-attention
//
// Inkling's prompt attention for a whole chunk on the matrix units
// (inkling_attention_far_chunk, inkling_attention_near_chunk) and the kernels
// that take 64 rows at a time (inkling_attention_far, inkling_attention_near and
// the merges), both against the same attention in double precision. The two add
// in another order, so this is about the size of the error, not about equal
// words: over a query's 128 results it must stay below 2e-6 of their root mean
// square, and no result may be off by 3e-5 of it. Sliding and global visits, at
// positions around the window, the end of the ring and the borders of the
// parts, with 16 to 1,024 rows. Keys and values that no row may use are NaN.
// Then it times whole chunks with both.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { DIM = 128, HEADS = 24, KV = 8, REL = 16, EXTENT = 1024, RING = 1087, TILE = 128, STRIDE = DIM + 2, ROW = KV * DIM, PAD = 64 };
typedef struct { unsigned heads, position, rows, slots; } Far;
typedef struct { unsigned heads, position, rows, capacity, sliding, slots; } Near;
typedef struct {
    unsigned dim, heads, kv_heads, capacity, window, rel_dim, rel_extent, tiles, first_row;
    unsigned rows, first_tile, split;
} Attention;
typedef _Float16 half;

static CudaCtx *g_ctx;
static CudaPipe *g_far, *g_near, *g_single, *g_tiles_far, *g_tiles_near, *g_merge, *g_merge_long;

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
static float *normals(size_t n, float scale) {
    float *x = host(n * 4);
    for (size_t i = 0; i < n; i++) x[i] = scale * normal();
    return x;
}
static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}
static CudaPipe *pipe(const char *src, const char *name) {
    CudaPipe *p = cuda_create_pipeline(g_ctx, src, name, NULL, 0);
    if (!p) { fprintf(stderr, "compile %s\n", name); fail("compile"); }
    return p;
}
static CudaBuf *upload(const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(g_ctx, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(g_ctx, b, data, bytes);
    return b;
}

// One visit's inputs: `rows` rows from `position` on, and every key before them.
typedef struct {
    unsigned position, rows;
    int sliding;
    float *q, *rel, *bias, *sink, *gate;
    half *keys, *values;
} Visit;

static half g_normals[1 << 20];
static Visit visit(unsigned position, unsigned rows, int sliding) {
    Visit v = {.position = position, .rows = rows, .sliding = sliding};
    const size_t queries = (size_t)rows * HEADS, total = (size_t)(position + rows) * ROW;
    v.q = normals(queries * DIM, 1.5f);
    v.rel = normals(queries * REL, 0.8f);
    v.bias = normals(EXTENT * REL, 0.6f);
    v.sink = normals(queries, 2.0f);
    v.gate = normals(queries * DIM, 1.0f);
    v.keys = host(total * 2);
    v.values = host(total * 2);
    for (size_t i = 0; i < total; i += 512) {
        memcpy(v.keys + i, g_normals + (rnd() & 0xffdff), 1024);
        memcpy(v.values + i, g_normals + (rnd() & 0xffdff), 1024);
    }
    // Every third row's queries have a key that nearly takes all, near or far.
    for (unsigned r = 1; r < rows; r += 3) for (unsigned h = 0; h < HEADS; h++) {
        const unsigned at = position + r, low = sliding && at > 1000 ? at - 1000 : 0;
        half *key = v.keys + ((size_t)(low + rnd() % (at + 1 - low)) * KV + h / 3) * DIM;
        const float *query = v.q + ((size_t)r * HEADS + h) * DIM;
        for (int d = 0; d < DIM; d++) key[d] = (half)(0.7f * query[d]);
    }
    return v;
}
// One query's results in double precision.
static void reference(const Visit *v, unsigned r, unsigned h, double *out) {
    const size_t query = (size_t)r * HEADS + h;
    const unsigned at = v->position + r, low = v->sliding && at >= EXTENT ? at - EXTENT + 1 : 0;
    double *score = host((size_t)(at + 1 - low) * sizeof *score), top = v->sink[query];
    for (unsigned t = low; t <= at; t++) {
        const half *key = v->keys + ((size_t)t * KV + h / 3) * DIM;
        double x = 0;
        for (int d = 0; d < DIM; d++) x += (double)v->q[query * DIM + d] * (double)key[d];
        x /= sqrt(DIM);
        if (at - t < EXTENT) for (int c = 0; c < REL; c++) x += (double)v->rel[query * REL + c] * (double)v->bias[(at - t) * REL + c];
        score[t - low] = x;
        top = fmax(top, x);
    }
    double mass = exp(v->sink[query] - top);
    memset(out, 0, DIM * sizeof *out);
    for (unsigned t = low; t <= at; t++) {
        const double weight = exp(score[t - low] - top);
        const half *value = v->values + ((size_t)t * KV + h / 3) * DIM;
        mass += weight;
        for (int d = 0; d < DIM; d++) out[d] += weight * (double)value[d];
    }
    for (int d = 0; d < DIM; d++) out[d] /= mass * (1 + exp(-(double)v->gate[query * DIM + d]));
    free(score);
}

// The errors of one way to compute a visit, as shares of a query's root mean
// square: over all results seen, and the worst single one.
typedef struct { double squares, worst; size_t seen; } Error;
static void add(Error *e, const double *want, const float *got) {
    double size = 0;
    for (int d = 0; d < DIM; d++) size += want[d] * want[d];
    size = sqrt(size / DIM);
    for (int d = 0; d < DIM; d++) {
        const double off = fabs(got[d] - want[d]) / size;
        if (!(off <= e->worst)) e->worst = off; // NaN counts as the worst
        e->squares += off * off;
        e->seen++;
    }
}
static double rms(const Error *e) { return sqrt(e->squares / (double)e->seen); }
static int bad(const Error *e) { return !(rms(e) < 2e-6 && e->worst < 3e-5); }

// The keys and values that a visit finds in its cache once it holds `end`
// tokens; what a ring has not seen is NaN.
static void cache_until(const Visit *v, unsigned end, size_t capacity, half *keys, half *values) {
    memset(keys, 0x7f, capacity * ROW * 2);
    memset(values, 0x7f, capacity * ROW * 2);
    for (size_t t = end > capacity ? end - capacity : 0; t < end; t++) {
        memcpy(keys + t % capacity * ROW, v->keys + t * ROW, ROW * 2);
        memcpy(values + t % capacity * ROW, v->values + t * ROW, ROW * 2);
    }
}

typedef struct {
    const Visit *v;
    size_t capacity;
    half *cache_keys, *cache_values;
    CudaBuf *q, *rel, *bias, *offsets, *keys, *values, *fresh_keys, *fresh_values, *sink, *gate, *out, *step;
    CudaBuf *shares, *tiles; // partial results: whole chunks', panels'
    unsigned slots;
} Device;
static void finish(CudaCmd *cmd) {
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(g_ctx)) fail("run");
}

// As ForwardInkling.chunkAttention launches them.
static void chunk(CudaCmd *cmd, const Device *d, int kinds) {
    const Visit *v = d->v;
    const unsigned panels = (v->rows + 63) / 64;
    const uint32_t block[3] = {384, 1, 1}, far_grid[3] = {KV, panels, d->slots}, near_grid[3] = {KV, panels, 1};
    const Far far = {HEADS, v->position, v->rows, d->slots};
    const Near near = {HEADS, v->position, v->rows, RING, (unsigned)v->sliding, d->slots};
    CudaBuf *a[] = {d->q, d->keys, d->values, d->shares};
    CudaBuf *b[] = {d->q, d->rel, d->offsets, d->keys, d->values, d->fresh_keys, d->fresh_values, d->shares, d->sink, d->gate, d->out};
    if (kinds & 1 && d->slots) cuda_dispatch(cmd, g_far, far_grid, block, a, 4, &far, sizeof far, 0);
    if (kinds & 2) cuda_dispatch(cmd, g_near, near_grid, block, b, 11, &near, sizeof near, 0);
}
// As ForwardInkling.attention launches them for the 64 rows from `first` on.
static void panel(CudaCmd *cmd, const Device *d, unsigned first) {
    const Visit *v = d->v;
    const unsigned rows = v->rows - first < 64 ? v->rows - first : 64, start = v->position + first, all = (start + rows + TILE - 1) / TILE;
    const unsigned tiles = v->sliding && all > EXTENT / TILE ? EXTENT / TILE : all, far = !v->sliding && start + 1 > EXTENT ? (start + 1 - EXTENT) / TILE : 0;
    Attention p = {DIM, HEADS, KV, (unsigned)d->capacity, v->sliding ? EXTENT : 0, REL, EXTENT, tiles, first, rows, 0, 0};
    const uint32_t block[3] = {64, 1, 1};
    if (tiles == 1) { // its own result, without a merge
        CudaBuf *a[] = {d->q, d->rel, d->bias, d->keys, d->values, d->tiles, d->step, d->sink, d->gate, d->out};
        cuda_dispatch(cmd, g_single, (uint32_t[3]){HEADS, rows, 1}, block, a, 10, &p, sizeof p, 0);
        return;
    }
    CudaBuf *a[] = {d->q, d->keys, d->values, d->tiles, d->step};
    for (; p.first_tile < far; p.first_tile += 64) {
        const unsigned part = far - p.first_tile < 64 ? far - p.first_tile : 64;
        (p.first_tile ? rocm_dispatch_unordered : cuda_dispatch)(cmd, g_tiles_far, (uint32_t[3]){KV, (rows + 7) / 8, part}, block, a, 5, &p, sizeof p, 0);
    }
    p.first_tile = far;
    CudaBuf *b[] = {d->q, d->rel, d->bias, d->keys, d->values, d->tiles, d->step};
    (far ? rocm_dispatch_unordered : cuda_dispatch)(cmd, g_tiles_near, (uint32_t[3]){KV, (rows + 7) / 8, tiles - far}, block, b, 7, &p, sizeof p, 0);
    CudaBuf *m[] = {d->tiles, d->sink, d->gate, d->out};
    cuda_dispatch(cmd, tiles > 32 ? g_merge_long : g_merge, (uint32_t[3]){HEADS, rows, 1}, block, m, 4, &p, sizeof p, 0);
}

static double g_rms[2], g_worst[2];
static int check(unsigned position, unsigned rows, int sliding, int timed) {
    const Visit v = visit(position, rows, sliding);
    const size_t queries = (size_t)rows * HEADS, results = queries * DIM, fresh = (size_t)rows * ROW;
    const unsigned last_panel = (rows - 1) / 64 * 64, tiles = sliding ? EXTENT / TILE : (position + rows + TILE - 1) / TILE;
    Device d = {.v = &v, .capacity = sliding ? RING : (size_t)position + rows};
    // ForwardInkling.chunkAttention's choice.
    d.slots = sliding || position + last_panel <= EXTENT ? 0 : rows > 512 ? 1 : rows > 128 ? 2 : 4;
    d.cache_keys = host(d.capacity * ROW * 2);
    d.cache_values = host(d.capacity * ROW * 2);
    // A sliding visit has the chunk's own keys apart, a global one in its cache.
    cache_until(&v, sliding ? position : position + rows, d.capacity, d.cache_keys, d.cache_values);
    half *none = host(fresh * 2), *offsets = host((EXTENT + 2 * PAD) * 2 * REL * 2);
    memset(none, 0x7f, fresh * 2);
    // inkling_split_offsets' table.
    memset(offsets, 0, (EXTENT + 2 * PAD) * 2 * REL * 2);
    for (unsigned r = 0; r < EXTENT; r++) for (unsigned c = 0; c < REL; c++) {
        const float x = v.bias[r * REL + c];
        const half high = (half)x;
        offsets[(r + PAD) * 2 * REL + c] = high;
        offsets[(r + PAD) * 2 * REL + REL + c] = (half)(x - (float)high);
    }
    d.q = upload(v.q, results * 4);
    d.rel = upload(v.rel, queries * REL * 4);
    d.bias = upload(v.bias, EXTENT * REL * 4);
    d.offsets = upload(offsets, (EXTENT + 2 * PAD) * 2 * REL * 2);
    d.keys = upload(d.cache_keys, d.capacity * ROW * 2);
    d.values = upload(d.cache_values, d.capacity * ROW * 2);
    d.fresh_keys = upload(sliding ? v.keys + (size_t)position * ROW : none, fresh * 2);
    d.fresh_values = upload(sliding ? v.values + (size_t)position * ROW : none, fresh * 2);
    d.sink = upload(v.sink, queries * 4);
    d.gate = upload(v.gate, results * 4);
    d.step = upload(&position, 4);
    d.out = upload(NULL, results * 4);
    d.shares = upload(NULL, queries * (d.slots ? d.slots : 1) * STRIDE * 4);
    d.tiles = upload(NULL, (size_t)64 * HEADS * tiles * STRIDE * 4);

    float *got[2] = {host(results * 4), host(results * 4)};
    double best[4] = {1e9, 1e9, 1e9, 1e9}; // far, near, both, panels
    CudaCmd *cmd = cuda_begin_command(g_ctx);
    chunk(cmd, &d, 3);
    finish(cmd);
    cuda_download(g_ctx, d.out, got[0], results * 4);
    for (int round = 0; timed && round < 5; round++) for (int kinds = 1; kinds < 4; kinds++) {
        const unsigned times = kinds == 2 ? 60 : position > 100000 ? 2 : 40;
        cmd = cuda_begin_command(g_ctx);
        for (unsigned i = 0; i < times; i++) chunk(cmd, &d, kinds);
        const double t = seconds();
        finish(cmd);
        best[kinds - 1] = fmin(best[kinds - 1], (seconds() - t) / times);
    }
    for (unsigned first = 0; first < rows; first += 64) {
        if (sliding) { // the ring takes a panel's keys before its attention
            cache_until(&v, position + (rows - first < 64 ? rows : first + 64), d.capacity, d.cache_keys, d.cache_values);
            cuda_upload(g_ctx, d.keys, d.cache_keys, d.capacity * ROW * 2);
            cuda_upload(g_ctx, d.values, d.cache_values, d.capacity * ROW * 2);
        }
        cmd = cuda_begin_command(g_ctx);
        panel(cmd, &d, first);
        finish(cmd);
    }
    cuda_download(g_ctx, d.out, got[1], results * 4);
    for (int round = 0; timed && round < 3; round++) {
        const unsigned times = position > 100000 ? 1 : 4;
        cmd = cuda_begin_command(g_ctx);
        for (unsigned i = 0; i < times; i++) for (unsigned first = 0; first < rows; first += 64) panel(cmd, &d, first);
        const double t = seconds();
        finish(cmd);
        best[3] = fmin(best[3], (seconds() - t) / times);
    }

    // The reference is slow: all results of up to 100 rows, else a sample of
    // rows and heads, the last row included.
    const unsigned step = position > 20000 ? 201 : rows > 200 ? 37 : 1, heads = step == 1 ? 1 : 5;
    Error e[2];
    memset(e, 0, sizeof e);
    for (unsigned at = 0; at < rows + step; at += step) {
        const unsigned r = at < rows ? at : rows - 1;
        for (unsigned h = r % heads; h < HEADS; h += heads) {
            double want[DIM];
            reference(&v, r, h, want);
            for (int i = 0; i < 2; i++) add(&e[i], want, got[i] + ((size_t)r * HEADS + h) * DIM);
        }
    }
    for (int i = 0; i < 2; i++) {
        if (!(rms(&e[i]) <= g_rms[i])) g_rms[i] = rms(&e[i]);
        if (!(e[i].worst <= g_worst[i])) g_worst[i] = e[i].worst;
    }
    const int wrong = bad(&e[0]) || bad(&e[1]);
    if (timed || wrong) {
        printf("%s at %6u, %4u rows: error %.1e, worst %.1e; 64 rows at a time %.1e, %.1e%s\n", sliding ? "sliding" : "global ", position, rows,
               rms(&e[0]), e[0].worst, rms(&e[1]), e[1].worst, wrong ? "  BAD" : "");
    }
    if (timed) {
        printf("    far %.1f us, near %.1f us, both %.1f us; 64 rows at a time %.1f us: %.1fx\n", d.slots ? 1e6 * best[0] : 0.0, 1e6 * best[1],
               1e6 * best[2], 1e6 * best[3], best[3] / best[2]);
    }
    fflush(stdout);
    CudaBuf *all[] = {d.q, d.rel, d.bias, d.offsets, d.keys, d.values, d.fresh_keys, d.fresh_values, d.sink, d.gate, d.step, d.out, d.shares, d.tiles};
    for (size_t i = 0; i < sizeof all / sizeof *all; i++) cuda_free_buffer(all[i]);
    free(d.cache_keys); free(d.cache_values); free(none); free(offsets); free(got[0]); free(got[1]);
    free(v.q); free(v.rel); free(v.bias); free(v.sink); free(v.gate); free(v.keys); free(v.values);
    return wrong;
}

int main(void) {
    g_ctx = cuda_init(0);
    if (!g_ctx) fail("no device");
    char *src = source();
    g_far = pipe(src, "inkling_attention_far_chunk");
    g_near = pipe(src, "inkling_attention_near_chunk");
    g_single = pipe(src, "inkling_attention");
    g_tiles_far = pipe(src, "inkling_attention_far");
    g_tiles_near = pipe(src, "inkling_attention_near");
    g_merge = pipe(src, "inkling_attention_merge");
    g_merge_long = pipe(src, "inkling_attention_merge_long");
    for (size_t i = 0; i < sizeof g_normals / sizeof *g_normals; i++) g_normals[i] = (half)normal();
    static const unsigned positions[] = {0, 64, 960, 1024, 1088, 2048, 5120}, rows[] = {16, 37, 64, 100, 300, 1024};
    int wrong = 0, visits = 0;
    for (int sliding = 0; sliding < 2; sliding++) for (int i = 0; i < 7; i++) for (int j = 0; j < 6; j++) {
        wrong += check(positions[i], rows[j], sliding, 0);
        visits++;
    }
    printf("%d visits, whole chunks: error at most %.1e of a query's results, worst single result %.1e\n", visits, g_rms[0], g_worst[0]);
    printf("%d visits, 64 rows at a time: error at most %.1e, worst single result %.1e\n", visits, g_rms[1], g_worst[1]);
    wrong += check(8192, 1024, 1, 1);
    wrong += check(8192, 200, 1, 1);
    wrong += check(8192, 1024, 0, 1);
    wrong += check(8192, 200, 0, 1);
    wrong += check(130048, 1024, 0, 1);
    puts(wrong ? "FAILED" : "PASSED");
    free(src);
    return wrong != 0;
}
