// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-qsa-score-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qsa_score.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qsa-score
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qsa-score /tmp/zinc-qsa-score-reference.cu
//
// Runs the reference source's qwen4_qsa_score (one row per grid row) and this
// tree's qwen4_qsa_score_rows (up to 8 rows per grid row) on the same queries
// and pooled keys: verify batches of 1 to 16 rows, with 1 to 4 indexer heads,
// rows that straddle the first selecting position and the split selection's
// 16,384 blocks, and rows that start past t0. Every word of the scores
// buffer, unwritten guards included, must match. Then it times both per call.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned t0, base, heads, stride, kpool, n_top; float scale; } Push;
typedef struct { unsigned t0, base, heads, stride, kpool, n_top; float scale; unsigned rows; } RowsPush;
enum { KPOOL = 4, N_TOP = 512, MAX_BLOCKS = 65536, DIM = 128 };
static const unsigned guard = 0x7FC0DEADu;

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
    void *p = malloc(bytes);
    if (!p) fail("host allocation");
    return p;
}
static CudaBuf *buffer(CudaCtx *ctx, const void *data, size_t bytes) {
    CudaBuf *p = cuda_create_buffer(ctx, bytes);
    if (!p) fail("device allocation");
    if (data) cuda_upload(ctx, p, data, bytes);
    return p;
}

static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static float normal(void) {
    const float u1 = ((rnd() >> 8) + 0.5f) / 16777216.0f, u2 = ((rnd() >> 8) + 0.5f) / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
// Round-to-nearest F16 of a value well inside F16's range; tiny values flush to zero.
static uint16_t to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int e = (int)((u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return sign;
    uint32_t m = u & 0x7fffffu, h = ((uint32_t)e << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

typedef struct { CudaCtx *ctx; CudaPipe *pipe; } Side;

// The keys, uploaded once per side; queries and scores per call.
static CudaBuf *g_pooled[2];

static void run(Side s, int rows_kernel, CudaBuf *pooled, const float *q, size_t qn, unsigned t0, unsigned base,
                unsigned heads, unsigned rows, unsigned *out, unsigned times, double *us) {
    const float scale = 1.0f / sqrtf((float)DIM);
    const unsigned blocks = (base + t0 + rows) / KPOOL;
    const size_t sn = (size_t)rows * MAX_BLOCKS;
    unsigned *init = host(sn * 4);
    for (size_t i = 0; i < sn; i++) init[i] = guard;
    CudaBuf *bq = buffer(s.ctx, q, qn * 4), *bs = buffer(s.ctx, init, sn * 4);
    CudaBuf *b[] = {bq, pooled, bs};
    unsigned grid[3] = {(blocks + 31) / 32, rows_kernel ? (rows + 7) / 8 : rows, 1}, block[] = {256, 1, 1};
    Push p = {t0, base, heads, MAX_BLOCKS, KPOOL, N_TOP, scale};
    RowsPush rp = {t0, base, heads, MAX_BLOCKS, KPOOL, N_TOP, scale, rows};
    double best = 1e30;
    for (int k = 0; k < (times > 1 ? 4 : 1); k++) {
        struct timespec a, z;
        clock_gettime(CLOCK_MONOTONIC, &a);
        CudaCmd *cmd = cuda_begin_command(s.ctx);
        for (unsigned i = 0; i < times; i++) {
            if (rows_kernel) cuda_dispatch(cmd, s.pipe, grid, block, b, 3, &rp, sizeof rp, 0);
            else cuda_dispatch(cmd, s.pipe, grid, block, b, 3, &p, sizeof p, 0);
        }
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &z);
        if (*cuda_last_error()) fail("launch");
        const double per = ((z.tv_sec - a.tv_sec) * 1e6 + (z.tv_nsec - a.tv_nsec) / 1e3) / times;
        if ((k > 0 || times == 1) && per < best) best = per; // the first of four warms up
    }
    if (us) *us = best;
    if (out) cuda_download(s.ctx, bs, out, sn * 4);
    cuda_free_buffer(bq); cuda_free_buffer(bs);
    free(init);
}

static float *make_q(size_t n) {
    float *q = host(n * 4);
    for (size_t i = 0; i < n; i++) q[i] = normal();
    return q;
}

static unsigned g_cases;
static void check(Side ref, Side cur, unsigned t0, unsigned base, unsigned heads, unsigned rows) {
    const size_t qn = (size_t)(t0 + rows) * heads * DIM, sn = (size_t)rows * MAX_BLOCKS;
    float *q = make_q(qn);
    unsigned *a = host(sn * 4), *b = host(sn * 4);
    run(ref, 0, g_pooled[0], q, qn, t0, base, heads, rows, a, 1, NULL);
    run(cur, 1, g_pooled[1], q, qn, t0, base, heads, rows, b, 1, NULL);
    if (memcmp(a, b, sn * 4)) {
        size_t i = 0;
        while (a[i] == b[i]) i++;
        fprintf(stderr, "t0=%u base=%u heads=%u rows=%u: first difference at row %zu block %zu (%08x vs %08x)\n",
                t0, base, heads, rows, i / MAX_BLOCKS, i % MAX_BLOCKS, a[i], b[i]);
        fail("qwen4_qsa_score_rows differs from qwen4_qsa_score");
    }
    // Sanity: the reference wrote the scores of every selecting row.
    for (unsigned r = 0; r < rows; r++) {
        const unsigned nv = (base + t0 + r + 1) / KPOOL;
        if (nv > N_TOP && a[(size_t)r * MAX_BLOCKS + nv - 1] == guard) fail("the reference left a selecting row unscored");
        if (nv < MAX_BLOCKS && a[(size_t)r * MAX_BLOCKS + nv] != guard) fail("a score was written past a row's blocks");
    }
    g_cases++;
    free(q); free(a); free(b);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side ref = {cuda_init(0), NULL}, cur = {cuda_init(0), NULL};
    if (!ref.ctx || !cur.ctx) fail("GPU init");
    ref.pipe = cuda_create_pipeline(ref.ctx, original, "qwen4_qsa_score", NULL, 0);
    cur.pipe = cuda_create_pipeline(cur.ctx, current, "qwen4_qsa_score_rows", NULL, 0);
    if (!ref.pipe || !cur.pipe) fail("compile kernels");
    {
        const size_t pn = (size_t)MAX_BLOCKS * DIM;
        uint16_t *pooled = host(pn * 2);
        for (size_t i = 0; i < pn; i++) pooled[i] = to_f16(0.7f * normal());
        g_pooled[0] = buffer(ref.ctx, pooled, pn * 2);
        g_pooled[1] = buffer(cur.ctx, pooled, pn * 2);
        free(pooled);
    }
    for (unsigned heads = 1; heads <= 4; heads++) {
        for (unsigned rows = 1; rows <= 16; rows++) check(ref, cur, 0, 239133, heads, rows); // 239K verify
        check(ref, cur, 0, 2045, heads, 8);      // rows straddle the first selecting position
        check(ref, cur, 3, 2045, heads, 5);      // the same, from t0 = 3
        check(ref, cur, 0, 4095, heads, 4);      // 4K
        check(ref, cur, 0, 65530, heads, 8);     // rows straddle 16,384 blocks (the split selection's threshold)
        check(ref, cur, 2, 65529, heads, 6);
        check(ref, cur, 0, 262136, heads, 8);    // the last positions of a 256K window
        check(ref, cur, 0, 100, heads, 3);       // no row selects: nothing written
        check(ref, cur, 5, 150000, heads, 11);   // two row groups from t0
    }
    printf("PASS: %u cases; every word of the scores, guards included, matches qwen4_qsa_score\n", g_cases);

    printf("\nmicroseconds per call, 200 back to back (4 heads): qwen4_qsa_score (one grid row per row) -> qwen4_qsa_score_rows\n");
    const struct { const char *what; unsigned base, rows; } timed[] = {
        {"1 row, 239K", 239133, 1},
        {"2 rows, 239K", 239133, 2},
        {"3 rows, 239K", 239133, 3},
        {"4 rows, 239K", 239133, 4},
        {"5 rows, 239K", 239133, 5},
        {"8 rows, 239K", 239133, 8},
        {"4 rows, 64K", 65530, 4},
        {"4 rows, 4K", 4090, 4},
    };
    for (unsigned i = 0; i < sizeof timed / sizeof timed[0]; i++) {
        const size_t qn = (size_t)timed[i].rows * 4 * DIM;
        float *q = make_q(qn);
        double a, b;
        run(ref, 0, g_pooled[0], q, qn, 0, timed[i].base, 4, timed[i].rows, NULL, 200, &a);
        run(cur, 1, g_pooled[1], q, qn, 0, timed[i].base, 4, timed[i].rows, NULL, 200, &b);
        printf("  %-14s %8.1f -> %8.1f  (%.2fx)\n", timed[i].what, a, b, a / b);
        free(q);
    }
    cuda_free_buffer(g_pooled[0]); cuda_free_buffer(g_pooled[1]);
    cuda_free_pipeline(ref.pipe); cuda_free_pipeline(cur.pipe);
    cuda_destroy(ref.ctx); cuda_destroy(cur.ctx);
    free(current); free(original);
    return 0;
}
