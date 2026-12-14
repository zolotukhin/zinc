// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-btok-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_btok_rows.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-btok-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-btok-rows /tmp/zinc-btok-reference.cu
//
// The B-token, four-row matvecs of a Qwen4 verify (dmmv_multi4_btok<B> and
// dmmv_q8_0_btok<B>_r4, B = 2..8) from this tree, built as it is and with
// other ZINC_BTOK_JB/ZINC_BTOK_JU settings, against the reference source's:
// every output word, guards included, must match the reference's B-token
// kernel and, token by token, its one-token kernel (dmmv_multi4,
// dmmv_q8_0_fast at 64 threads). Then it times every build per call.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned K; unsigned rows[4]; unsigned types[4]; } MultiPush;
enum { BMAX = 8, GUARD = 64 };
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
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static CudaBuf *buffer(CudaCtx *ctx, const void *data, size_t bytes) {
    CudaBuf *p = cuda_create_buffer(ctx, bytes);
    if (!p) fail("device allocation");
    if (data) cuda_upload(ctx, p, data, bytes);
    return p;
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static float normal(void) {
    const float u1 = ((rnd() >> 8) + 0.5f) / 16777216.0f, u2 = ((rnd() >> 8) + 0.5f) / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
static uint16_t to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int e = (int)((u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return sign;
    uint32_t m = u & 0x7fffffu, h = ((uint32_t)e << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}
// rows x K weights: Q8_0 (34-byte blocks of 32) or BF16.
static unsigned char *weights(unsigned rows, unsigned K, int bf16, size_t *bytes) {
    *bytes = bf16 ? (size_t)rows * K * 2 : (size_t)rows * (K / 32) * 34;
    unsigned char *w = host(*bytes);
    if (bf16) {
        for (size_t i = 0; i < (size_t)rows * K; i++) {
            float f = 0.05f * normal(); uint32_t u; memcpy(&u, &f, 4);
            w[2 * i] = (unsigned char)(u >> 16); w[2 * i + 1] = (unsigned char)(u >> 24);
        }
    } else {
        for (size_t b = 0; b < (size_t)rows * (K / 32); b++) {
            const uint16_t d = to_f16(0.002f + 0.02f * (rnd() & 0xffff) / 65536.0f);
            w[34 * b] = (unsigned char)d; w[34 * b + 1] = (unsigned char)(d >> 8);
            for (int k = 0; k < 32; k++) w[34 * b + 2 + k] = (unsigned char)(int8_t)((int)(rnd() % 255) - 127);
        }
    }
    return w;
}
static float *activations(size_t n) {
    float *x = host(n * 4);
    for (size_t i = 0; i < n; i++) x[i] = normal();
    return x;
}

// A build of kernels.cu in its own context (the shim compiles one module per context).
typedef struct {
    const char *name;
    CudaCtx *ctx;
    CudaPipe *m4[BMAX + 1], *r4[BMAX + 1], *m1, *q1;
} Build;

static Build build(const char *name, const char *src, const char **opts, unsigned n_opts, int reference) {
    Build b = {name, cuda_init(0), {0}, {0}, NULL, NULL};
    if (!b.ctx) fail("GPU init");
    for (unsigned B = 2; B <= BMAX; B++) {
        char n[64];
        snprintf(n, sizeof n, "dmmv_multi4_btok%u", B);
        b.m4[B] = cuda_create_pipeline(b.ctx, src, n, opts, n_opts);
        snprintf(n, sizeof n, "dmmv_q8_0_btok%u_r4", B);
        b.r4[B] = cuda_create_pipeline(b.ctx, src, n, opts, n_opts);
        if (!b.m4[B] || !b.r4[B]) fail("compile the B-token kernels");
    }
    if (reference) {
        b.m1 = cuda_create_pipeline(b.ctx, src, "dmmv_multi4", NULL, 0);
        b.q1 = cuda_create_pipeline(b.ctx, src, "dmmv_q8_0_fast", NULL, 0);
        if (!b.m1 || !b.q1) fail("compile the one-token kernels");
    }
    return b;
}

static double launch_timed(Build *b, CudaPipe *p, unsigned gx, unsigned gy, CudaBuf **bufs, unsigned nb, const void *push,
                           size_t psize, unsigned times) {
    unsigned grid[3] = {gx, gy, 1}, block[3] = {64, 1, 1};
    double best = 1e30;
    for (int k = 0; k < (times > 1 ? 4 : 1); k++) {
        struct timespec a, z;
        clock_gettime(CLOCK_MONOTONIC, &a);
        CudaCmd *cmd = cuda_begin_command(b->ctx);
        for (unsigned i = 0; i < times; i++) cuda_dispatch(cmd, p, grid, block, bufs, nb, push, psize, 0);
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &z);
        if (*cuda_last_error()) fail("launch");
        const double per = ((z.tv_sec - a.tv_sec) * 1e6 + (z.tv_nsec - a.tv_nsec) / 1e3) / times;
        if ((k > 0 || times == 1) && per < best) best = per; // the first of four warms up
    }
    return best;
}

// ---- dmmv_multi4_btok<B> ---------------------------------------------------
typedef struct { unsigned K, rows[4], types[4]; unsigned char *w[4]; size_t wb[4]; } MultiCase;

// Runs pipe p of build b for B tokens of x (token-major [B, K]); out gets the
// four token-major outputs back to back, each followed by GUARD guards.
static double run_multi(Build *b, CudaPipe *p, int one_token, const MultiCase *c, unsigned B, const float *x,
                        unsigned *out, unsigned times) {
    size_t yn[4], total = 0;
    for (int s = 0; s < 4; s++) { yn[s] = (size_t)B * c->rows[s] + GUARD; total += yn[s]; }
    unsigned *init = host(total * 4);
    for (size_t i = 0; i < total; i++) init[i] = guard;
    CudaBuf *w[4], *y[4], *bx = buffer(b->ctx, x, (size_t)B * c->K * 4);
    size_t off = 0;
    for (int s = 0; s < 4; s++) {
        w[s] = buffer(b->ctx, c->w[s], c->wb[s]);
        y[s] = buffer(b->ctx, init + off, yn[s] * 4);
        off += yn[s];
    }
    MultiPush mp = {c->K, {c->rows[0], c->rows[1], c->rows[2], c->rows[3]}, {c->types[0], c->types[1], c->types[2], c->types[3]}};
    const unsigned rows = c->rows[0] + c->rows[1] + c->rows[2] + c->rows[3];
    double us = 0;
    if (one_token) {
        // dmmv_multi4 per token, each into its slice of the token-major outputs.
        for (unsigned t = 0; t < B; t++) {
            CudaBuf *x1 = buffer(b->ctx, x + (size_t)t * c->K, (size_t)c->K * 4), *y1[4];
            for (int s = 0; s < 4; s++) y1[s] = buffer(b->ctx, NULL, (size_t)c->rows[s] * 4 + 4);
            CudaBuf *bufs[] = {w[0], w[1], w[2], w[3], x1, y1[0], y1[1], y1[2], y1[3]};
            launch_timed(b, p, rows, 1, bufs, 9, &mp, sizeof mp, 1);
            off = 0;
            for (int s = 0; s < 4; s++) {
                if (c->rows[s]) cuda_download(b->ctx, y1[s], out + off + (size_t)t * c->rows[s], (size_t)c->rows[s] * 4);
                off += yn[s];
                cuda_free_buffer(y1[s]);
            }
            cuda_free_buffer(x1);
        }
        off = 0;
        for (int s = 0; s < 4; s++) { for (size_t i = (size_t)B * c->rows[s]; i < yn[s]; i++) out[off + i] = guard; off += yn[s]; }
    } else {
        CudaBuf *bufs[] = {w[0], w[1], w[2], w[3], bx, y[0], y[1], y[2], y[3]};
        us = launch_timed(b, p, rows / 4, 1, bufs, 9, &mp, sizeof mp, times);
        if (out) {
            off = 0;
            for (int s = 0; s < 4; s++) { cuda_download(b->ctx, y[s], out + off, yn[s] * 4); off += yn[s]; }
        }
    }
    for (int s = 0; s < 4; s++) { cuda_free_buffer(w[s]); cuda_free_buffer(y[s]); }
    cuda_free_buffer(bx);
    free(init);
    return us;
}

// ---- dmmv_q8_0_btok<B>_r4 --------------------------------------------------
typedef struct { unsigned M, K, x_off, y_off, acc; unsigned char *w; size_t wb; } Q8Case;

static double run_q8(Build *b, CudaPipe *p, int one_token, const Q8Case *c, unsigned B, const float *x, const float *y0,
                     unsigned *out, unsigned times) {
    const size_t xn = c->x_off / 4 + (size_t)B * c->K, yn = c->y_off / 4 + (size_t)B * c->M + GUARD;
    float *xh = host(xn * 4);
    for (size_t i = 0; i < c->x_off / 4; i++) xh[i] = 1e30f; // never read
    memcpy(xh + c->x_off / 4, x, (size_t)B * c->K * 4);
    unsigned *yh = host(yn * 4);
    for (size_t i = 0; i < yn; i++) yh[i] = guard;
    memcpy(yh + c->y_off / 4, y0, (size_t)B * c->M * 4);
    CudaBuf *w = buffer(b->ctx, c->w, c->wb), *bx = buffer(b->ctx, xh, xn * 4), *by = buffer(b->ctx, yh, yn * 4);
    CudaBuf *bufs[] = {w, bx, by};
    DmmvPush push = {c->M, c->K, 0, c->x_off, c->y_off, c->acc};
    const double us = one_token ? launch_timed(b, p, c->M, B, bufs, 3, &push, sizeof push, times)
                                : launch_timed(b, p, (c->M + 3) / 4, 1, bufs, 3, &push, sizeof push, times);
    if (out) cuda_download(b->ctx, by, out, yn * 4);
    cuda_free_buffer(w); cuda_free_buffer(bx); cuda_free_buffer(by);
    free(xh); free(yh);
    return us;
}

static void same(const unsigned *a, const unsigned *b, size_t n, const char *what, const char *build_name, unsigned B) {
    if (!memcmp(a, b, n * 4)) return;
    size_t i = 0;
    while (a[i] == b[i]) i++;
    fprintf(stderr, "%s, build %s, B=%u: first difference at word %zu (%08x vs %08x)\n", what, build_name, B, i, a[i], b[i]);
    fail("outputs differ");
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    static const char *ju8[] = {"-DZINC_BTOK_JB=2", "-DZINC_BTOK_JU=8"}, *ju4[] = {"-DZINC_BTOK_JB=2", "-DZINC_BTOK_JU=4"},
                      *ju2[] = {"-DZINC_BTOK_JB=2", "-DZINC_BTOK_JU=2"}, *ju1[] = {"-DZINC_BTOK_JB=2", "-DZINC_BTOK_JU=1"};
    Build ref = build("main", original, NULL, 0, 1);
    Build builds[] = {
        build("tree", current, NULL, 0, 0),
        build("full", current, ju8, 2, 0),
        build("u4", current, ju4, 2, 0),
        build("u2", current, ju2, 2, 0),
        build("u1", current, ju1, 2, 0),
    };
    const unsigned nbuilds = sizeof builds / sizeof builds[0];

    // Qwen4's SSM projections (qkv, z Q8_0; alpha, beta BF16) and a mixed small case.
    MultiCase mc[2] = {{.K = 2048, .rows = {8192, 4096, 32, 32}, .types = {0, 0, 1, 1}},
                       {.K = 1024, .rows = {128, 256, 64, 64}, .types = {1, 0, 0, 1}}};
    for (int i = 0; i < 2; i++)
        for (int s = 0; s < 4; s++) mc[i].w[s] = weights(mc[i].rows[s], mc[i].K, (int)mc[i].types[s], &mc[i].wb[s]);
    Q8Case qc[4] = {{.M = 2048, .K = 8192}, {.M = 8192, .K = 2048, .acc = 1},             // acc: y += the product
                    {.M = 2050, .K = 2048, .x_off = 256, .y_off = 128}, {.M = 2048, .K = 4096}}; // a partial last block
    for (int i = 0; i < 4; i++) qc[i].w = weights(qc[i].M, qc[i].K, 0, &qc[i].wb);

    unsigned checks = 0;
    for (unsigned B = 2; B <= BMAX; B++) {
        for (int i = 0; i < 2; i++) {
            const MultiCase *c = &mc[i];
            float *x = activations((size_t)B * c->K);
            size_t n = 0;
            for (int s = 0; s < 4; s++) n += (size_t)B * c->rows[s] + GUARD;
            unsigned *a = host(n * 4), *o = host(n * 4), *t = host(n * 4);
            run_multi(&ref, ref.m4[B], 0, c, B, x, a, 1);
            run_multi(&ref, ref.m1, 1, c, B, x, o, 1);
            same(a, o, n, "reference dmmv_multi4_btok against reference dmmv_multi4", "main", B);
            for (unsigned k = 0; k < nbuilds; k++) {
                run_multi(&builds[k], builds[k].m4[B], 0, c, B, x, t, 1);
                same(a, t, n, "dmmv_multi4_btok against the reference", builds[k].name, B);
                checks++;
            }
            free(x); free(a); free(o); free(t);
        }
        for (int i = 0; i < 4; i++) {
            const Q8Case *c = &qc[i];
            float *x = activations((size_t)B * c->K), *y0 = activations((size_t)B * c->M);
            const size_t n = c->y_off / 4 + (size_t)B * c->M + GUARD;
            unsigned *a = host(n * 4), *o = host(n * 4), *t = host(n * 4);
            run_q8(&ref, ref.r4[B], 0, c, B, x, y0, a, 1);
            run_q8(&ref, ref.q1, 1, c, B, x, y0, o, 1);
            same(a, o, n, "reference dmmv_q8_0_btok_r4 against reference dmmv_q8_0_fast", "main", B);
            for (unsigned k = 0; k < nbuilds; k++) {
                run_q8(&builds[k], builds[k].r4[B], 0, c, B, x, y0, t, 1);
                same(a, t, n, "dmmv_q8_0_btok_r4 against the reference", builds[k].name, B);
                checks++;
            }
            free(x); free(y0); free(a); free(o); free(t);
        }
    }
    printf("PASS: %u checks; every build's dmmv_multi4_btok<B> and dmmv_q8_0_btok<B>_r4 (B = 2..8) match the reference word for word, "
           "and the reference's match its one-token kernels token by token\n", checks);

    printf("\nmicroseconds per call, 200 back to back (u<N>: activation loop unrolled N times from B = 2)\n");
    printf("  %-36s %8s", "kernel", "main");
    for (unsigned k = 0; k < nbuilds; k++) printf(" %8s", builds[k].name);
    printf("\n");
    const unsigned Bs[] = {2, 4, 5, 6, 7, 8};
    for (unsigned bi = 0; bi < sizeof Bs / sizeof Bs[0]; bi++) {
        const unsigned B = Bs[bi];
        float *x = activations((size_t)B * 8192), *y0 = activations((size_t)B * 8192);
        char label[64];
        snprintf(label, sizeof label, "multi4_btok%u 2048x(8192,4096,32,32)", B);
        printf("  %-36s %8.1f", label, run_multi(&ref, ref.m4[B], 0, &mc[0], B, x, NULL, 200));
        for (unsigned k = 0; k < nbuilds; k++) printf(" %8.1f", run_multi(&builds[k], builds[k].m4[B], 0, &mc[0], B, x, NULL, 200));
        printf("\n");
        const int qi[] = {0, 1, 3};
        for (int j = 0; j < 3; j++) {
            const Q8Case *c = &qc[qi[j]];
            snprintf(label, sizeof label, "q8_0_btok%u_r4 M=%u K=%u", B, c->M, c->K);
            printf("  %-36s %8.1f", label, run_q8(&ref, ref.r4[B], 0, c, B, x, y0, NULL, 200));
            for (unsigned k = 0; k < nbuilds; k++) printf(" %8.1f", run_q8(&builds[k], builds[k].r4[B], 0, c, B, x, y0, NULL, 200));
            printf("\n");
        }
        free(x); free(y0);
    }
    return 0;
}
