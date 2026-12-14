// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-qkv-multi-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qkv_multi.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qkv-multi
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qkv-multi /tmp/zinc-qkv-multi-reference.cu
//
// Qwen4 decode's Q8_0 Q (with its gate), K and V projections in one
// dmmv_multi4 launch, against the three launches decode made before: the
// reference source's dmmv_q8_0_fast at 64 threads, one per matrix. Every
// output word must match, and the words around each output (guards) must
// keep their values. Shapes: Qwen4's (2,048 inputs; 8,192, 512 and 512
// rows) and wider inputs; activations of mixed scale with exact zeros,
// weights with zero, subnormal and large scales. Then it times both.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned K; unsigned rows[4]; unsigned types[4]; } MultiPush;
enum { GUARD = 64 };
static const uint32_t guard = 0x7FC0DEADu;

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static char *source(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("source size");
    char *s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) fail("read source");
    fclose(f); s[n] = 0; return s;
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static uint64_t g_rng = 0x853c49e6748fea9bull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
// Q8_0 rows: per 32 values an F16 scale and 32 signed bytes. Scales are
// mostly 2^-9..2^-6, with some zero, subnormal and large ones.
static void fill_q8_0(unsigned char *w, size_t blocks) {
    for (size_t b = 0; b < blocks; b++) {
        unsigned char *blk = w + b * 34;
        const uint32_t pick = rnd() % 64;
        uint16_t h;
        if (pick == 0) h = 0;
        else if (pick == 1) h = (uint16_t)(rnd() & 0x3ffu);           // subnormal
        else if (pick == 2) h = (uint16_t)((20u << 10) | (rnd() & 0x3ffu)); // 32..64
        else h = (uint16_t)(((6u + rnd() % 4u) << 10) | (rnd() & 0x3ffu));
        if (rnd() & 1u) h |= 0x8000u;
        blk[0] = (unsigned char)(h & 0xffu);
        blk[1] = (unsigned char)(h >> 8);
        for (unsigned i = 0; i < 32; i++) blk[2 + i] = (unsigned char)(rnd() & 0xffu);
    }
}
static void fill_x(float *x, unsigned n) {
    for (unsigned i = 0; i < n; i++) {
        const uint32_t pick = rnd() % 32;
        x[i] = pick == 0 ? 0.0f : pick == 1 ? 40.0f * normal() : normal();
    }
}

typedef struct { CudaCtx *ctx; CudaPipe *fast, *multi; } Side;

static unsigned g_cases;

// Each matrix's output into a buffer with guards on both sides.
typedef struct { CudaBuf *w[3], *x, *y[3]; } Dev;
static Dev upload(CudaCtx *ctx, unsigned char *const w[3], const unsigned rows[3], unsigned K, const float *x) {
    Dev d;
    const unsigned most = rows[0] > rows[1] ? (rows[0] > rows[2] ? rows[0] : rows[2]) : (rows[1] > rows[2] ? rows[1] : rows[2]);
    uint32_t *init = host(((size_t)most + 2 * GUARD) * 4);
    for (int s = 0; s < 3; s++) {
        const size_t wb = (size_t)rows[s] * (K / 32) * 34, yb = ((size_t)rows[s] + 2 * GUARD) * 4;
        d.w[s] = cuda_create_buffer(ctx, wb);
        d.y[s] = cuda_create_buffer(ctx, yb);
        if (!d.w[s] || !d.y[s]) fail("device allocation");
        cuda_upload(ctx, d.w[s], w[s], wb);
        for (size_t i = 0; i < yb / 4; i++) init[i] = guard;
        cuda_upload(ctx, d.y[s], init, yb);
    }
    d.x = cuda_create_buffer(ctx, (size_t)K * 4);
    if (!d.x) fail("device allocation");
    cuda_upload(ctx, d.x, x, (size_t)K * 4);
    free(init);
    return d;
}
static void release(Dev *d) {
    for (int s = 0; s < 3; s++) { cuda_free_buffer(d->w[s]); cuda_free_buffer(d->y[s]); }
    cuda_free_buffer(d->x);
}

// The outputs start GUARD words into each buffer: views for the launches.
static void record_fast(CudaCmd *cmd, Side *sd, Dev *d, const unsigned rows[3], unsigned K, CudaBuf **views) {
    const uint32_t blk[3] = {64, 1, 1};
    for (int s = 0; s < 3; s++) {
        const DmmvPush p = {rows[s], K, 0, 0, 0, 0};
        const uint32_t grid[3] = {rows[s], 1, 1};
        CudaBuf *a[] = {d->w[s], d->x, views[s]};
        cuda_dispatch(cmd, sd->fast, grid, blk, a, 3, &p, sizeof p, 0);
    }
}
static void record_multi(CudaCmd *cmd, Side *sd, Dev *d, const unsigned rows[3], unsigned K, CudaBuf **views) {
    const MultiPush p = {K, {rows[0], rows[1], rows[2], 0}, {0, 0, 0, 0}};
    const uint32_t grid[3] = {rows[0] + rows[1] + rows[2], 1, 1}, blk[3] = {64, 1, 1};
    CudaBuf *a[] = {d->w[0], d->w[1], d->w[2], d->w[2], d->x, views[0], views[1], views[2], views[2]};
    cuda_dispatch(cmd, sd->multi, grid, blk, a, 9, &p, sizeof p, 0);
}
static void make_views(Dev *d, const unsigned rows[3], CudaBuf **views) {
    for (int s = 0; s < 3; s++) {
        views[s] = cuda_alias_buffer(d->y[s], GUARD * 4, (size_t)rows[s] * 4);
        if (!views[s]) fail("alias");
    }
}
static void free_views(CudaBuf **views) { for (int s = 0; s < 3; s++) cuda_free_buffer(views[s]); }

static void check(Side *ref, Side *cur, const unsigned rows[3], unsigned K) {
    unsigned char *w[3];
    for (int s = 0; s < 3; s++) { w[s] = host((size_t)rows[s] * (K / 32) * 34); fill_q8_0(w[s], (size_t)rows[s] * (K / 32)); }
    float *x = host((size_t)K * 4);
    fill_x(x, K);
    Dev a = upload(ref->ctx, w, rows, K, x), b = upload(cur->ctx, w, rows, K, x);
    CudaBuf *va[3], *vb[3];
    make_views(&a, rows, va);
    make_views(&b, rows, vb);
    CudaCmd *cmd = cuda_begin_command(ref->ctx);
    record_fast(cmd, ref, &a, rows, K, va);
    cuda_commit_and_wait(cmd);
    cmd = cuda_begin_command(cur->ctx);
    record_multi(cmd, cur, &b, rows, K, vb);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
    for (int s = 0; s < 3; s++) {
        const size_t n = (size_t)rows[s] + 2 * GUARD;
        uint32_t *ya = host(n * 4), *yb = host(n * 4);
        cuda_download(ref->ctx, a.y[s], ya, n * 4);
        cuda_download(cur->ctx, b.y[s], yb, n * 4);
        for (size_t i = 0; i < n; i++) {
            const int in_guard = i < GUARD || i >= GUARD + rows[s];
            if (ya[i] != yb[i] || (in_guard && yb[i] != guard)) {
                fprintf(stderr, "FAIL K=%u rows %u/%u/%u: matrix %d word %zu: dmmv_multi4 %08x, dmmv_q8_0_fast %08x\n",
                        K, rows[0], rows[1], rows[2], s, i, yb[i], ya[i]);
                exit(1);
            }
            if (!in_guard && !isfinite(*(float *)&ya[i])) fail("an output is not finite");
        }
        free(ya); free(yb);
    }
    free_views(va); free_views(vb);
    release(&a); release(&b);
    for (int s = 0; s < 3; s++) free(w[s]);
    free(x);
    g_cases++;
}

static double time_us(Side *sd, const unsigned rows[3], unsigned K, int multi) {
    enum { LAYERS = 10, CALLS = 400 };
    unsigned char *w[3];
    for (int s = 0; s < 3; s++) { w[s] = host((size_t)rows[s] * (K / 32) * 34); fill_q8_0(w[s], (size_t)rows[s] * (K / 32)); }
    float *x = host((size_t)K * 4);
    fill_x(x, K);
    Dev d[LAYERS];
    CudaBuf *v[LAYERS][3];
    for (int l = 0; l < LAYERS; l++) { d[l] = upload(sd->ctx, w, rows, K, x); make_views(&d[l], rows, v[l]); }
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        struct timespec t0, t1;
        CudaCmd *cmd = cuda_begin_command(sd->ctx);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (unsigned i = 0; i < CALLS; i++) {
            if (multi) record_multi(cmd, sd, &d[i % LAYERS], rows, K, v[i % LAYERS]);
            else record_fast(cmd, sd, &d[i % LAYERS], rows, K, v[i % LAYERS]);
        }
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / CALLS;
        if (k > 0 && us < best) best = us;
    }
    if (*cuda_last_error()) fail("timed launch");
    for (int l = 0; l < LAYERS; l++) { free_views(v[l]); release(&d[l]); }
    for (int s = 0; s < 3; s++) free(w[s]);
    free(x);
    return best;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side ref, cur;
    ref.ctx = cuda_init(0);
    cur.ctx = cuda_init(0);
    if (!ref.ctx || !cur.ctx) fail("GPU init");
    ref.fast = cuda_create_pipeline(ref.ctx, original, "dmmv_q8_0_fast", NULL, 0);
    cur.multi = cuda_create_pipeline(cur.ctx, current, "dmmv_multi4", NULL, 0);
    if (!ref.fast || !cur.multi) fail("compile");

    // Qwen4's attention (2 x 16 x 256 Q and gate rows, 2 x 256 K and V rows),
    // then wider inputs and uneven row counts.
    static const unsigned shapes[][4] = {
        {2048, 8192, 512, 512}, {2048, 8192, 512, 512}, {2048, 8192, 512, 512},
        {4096, 8192, 1024, 1024}, {5120, 12288, 1024, 1024}, {32, 7, 3, 1}, {96, 129, 65, 33}, {2080, 4097, 257, 255},
    };
    for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        const unsigned rows[3] = {shapes[i][1], shapes[i][2], shapes[i][3]};
        check(&ref, &cur, rows, shapes[i][0]);
    }
    printf("PASS: %u cases; dmmv_multi4's Q, K and V rows match the reference's three dmmv_q8_0_fast launches word for word, guards kept\n", g_cases);

    printf("\nmicroseconds per attention layer, Qwen4's shape (2,048 inputs; 8,192 + 512 + 512 rows):\n");
    const unsigned rows[3] = {8192, 512, 512};
    const double three = time_us(&ref, rows, 2048, 0), one = time_us(&cur, rows, 2048, 1);
    printf("three dmmv_q8_0_fast launches %.2f -> one dmmv_multi4 launch %.2f  (%.2fx)\n", three, one, three / one);
    return 0;
}
