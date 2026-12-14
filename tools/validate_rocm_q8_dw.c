// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-q8dw-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_q8_dw.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-q8-dw
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-q8-dw /tmp/zinc-q8dw-reference.cu
//
// dmmv_q8_0_dw (ZINC_Q8_DW, Qwen4 decode's Q8_0 matvecs) and this tree's
// dmmv_q8_0_fast against the reference's dmmv_q8_0_fast: every output word.
// Shapes with K % 64 == 0 (Qwen4's 260 x 8192 HC down, 2048 x 4096, 8192 x
// 2048 and small and odd row counts, one and two superblocks a thread, up to
// 514 blocks a row), several tokens, nonzero a_offset (multiple of 4),
// x_offset and y_offset, and acc_mode 1. Scales zero, subnormal and large;
// quants include -128; activations include zeros. Then it times both at the
// HC down and the attention output shapes, weights streamed from DRAM.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } Push;
static void die(const char *w) { fprintf(stderr, "FAIL: %s (%s)\n", w, cuda_last_error()); exit(1); }
static char *slurp(const char *p, size_t *len) {
    FILE *f = fopen(p, "rb"); if (!f) die(p);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    char *s = malloc(n + 1); if (fread(s, 1, n, f) != (size_t)n) die("read"); s[n] = 0; fclose(f); *len = n; return s;
}
static uint64_t g = 0x3c6ef372fe94f82bull;
static uint32_t rnd(void) { g ^= g << 13; g ^= g >> 7; g ^= g << 17; return (uint32_t)(g >> 16); }
static float uni(void) { return (rnd() & 0xffffff) / 16777216.0f; }
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }
static uint16_t half_scale(void) {
    uint32_t p = rnd() % 32;
    if (p == 0) return 0;                 // zero
    if (p == 1) return 0x0001 + rnd() % 0x3ff;  // subnormal
    if (p == 2) return 0x7000 + rnd() % 0x3ff;  // large
    return 0x1800 + rnd() % 0x1000;       // ~1e-4 .. 1e-2
}
static void fill_q8(uint8_t *a, size_t blocks) {  // ~1/16 of quants -128
    for (size_t i = 0; i < blocks; i++) {
        uint8_t *b = a + i * 34; uint16_t h = half_scale(); b[0] = h & 0xff; b[1] = h >> 8;
        for (int j = 0; j < 32; j++) { uint32_t r = rnd(); b[2 + j] = (r % 16 == 0) ? 0x80 : (uint8_t)r; }
    }
}
#define NV 3
static const char *names[NV] = {"dmmv_q8_0_fast (reference)", "dmmv_q8_0_fast", "dmmv_q8_0_dw"};
static CudaPipe *p[NV];
static CudaCtx *pctx[NV];  // the shim compiles one module per context: the reference gets its own
static CudaCtx *ctx;
static int fail;
static unsigned g_cases;
static void check(unsigned M, unsigned K, unsigned T, unsigned a_off, unsigned x_off, unsigned y_off, unsigned acc) {
    const size_t abytes = a_off + (size_t)M * (K / 32) * 34, xn = x_off / 4 + (size_t)T * K, yn = y_off / 4 + (size_t)T * M;
    uint8_t *a = malloc(abytes); memset(a, 0x5a, a_off); fill_q8(a + a_off, (size_t)M * (K / 32));
    float *x = malloc(xn * 4); for (size_t i = 0; i < xn; i++) x[i] = (i % 97 == 0) ? 0.0f : (uni() - 0.5f) * 8.0f;
    float *y0 = malloc(yn * 4); for (size_t i = 0; i < yn; i++) y0[i] = (uni() - 0.5f);
    CudaBuf *ba = cuda_create_buffer(ctx, abytes), *bx = cuda_create_buffer(ctx, xn * 4);
    cuda_upload(ctx, ba, a, abytes); cuda_upload(ctx, bx, x, xn * 4);
    uint32_t *out[NV];
    Push pc = {M, K, a_off, x_off, y_off, acc};
    for (int v = 0; v < NV; v++) {
        CudaBuf *by = cuda_create_buffer(ctx, yn * 4); cuda_upload(ctx, by, y0, yn * 4);
        uint32_t gr[3] = {M, T, 1}, bl[3] = {64, 1, 1};
        CudaBuf *bb[3] = {ba, bx, by};
        CudaCmd *cm = cuda_begin_command(pctx[v]); cuda_dispatch(cm, p[v], gr, bl, bb, 3, &pc, sizeof pc, 0); cuda_commit_and_wait(cm);
        if (*cuda_last_error()) die("launch");
        out[v] = malloc(yn * 4); cuda_download(ctx, by, out[v], yn * 4); cuda_free_buffer(by);
    }
    for (int v = 1; v < NV; v++) if (memcmp(out[0], out[v], yn * 4)) {
        size_t i = 0; while (out[0][i] == out[v][i]) i++;
        printf("MISMATCH %s M %u K %u T %u a_off %u acc %u at word %zu: %08x vs %08x\n", names[v], M, K, T, a_off, acc, i, out[0][i], out[v][i]); fail = 1;
    }
    for (int v = 0; v < NV; v++) free(out[v]);
    g_cases++;
    cuda_free_buffer(ba); cuda_free_buffer(bx); free(a); free(x); free(y0);
}
static void timeit(unsigned M, unsigned K) {
    enum { COPIES = 48, CALLS = 960 };
    const size_t abytes = (size_t)M * (K / 32) * 34;
    uint8_t *a = malloc(abytes); fill_q8(a, (size_t)M * (K / 32));
    float *x = malloc((size_t)K * 4); for (unsigned i = 0; i < K; i++) x[i] = uni() - 0.5f;
    CudaBuf *ba[COPIES]; for (int c = 0; c < COPIES; c++) { ba[c] = cuda_create_buffer(ctx, abytes); if (!ba[c]) die("alloc"); cuda_upload(ctx, ba[c], a, abytes); }
    CudaBuf *bx = cuda_create_buffer(ctx, (size_t)K * 4), *by = cuda_create_buffer(ctx, (size_t)M * 4);
    cuda_upload(ctx, bx, x, (size_t)K * 4);
    double best[NV]; for (int v = 0; v < NV; v++) best[v] = 1e30;
    Push pc = {M, K, 0, 0, 0, 0};
    uint32_t gr[3] = {M, 1, 1}, bl[3] = {64, 1, 1};
    for (int rep = 0; rep < 6; rep++) for (int v = 0; v < NV; v++) {
        const double t0 = now_us();
        CudaCmd *cm = cuda_begin_command(pctx[v]);
        for (int k = 0; k < CALLS; k++) { CudaBuf *bb[3] = {ba[k % COPIES], bx, by}; cuda_dispatch(cm, p[v], gr, bl, bb, 3, &pc, sizeof pc, 0); }
        cuda_commit_and_wait(cm);
        const double per = (now_us() - t0) / CALLS;
        if (rep > 0 && per < best[v]) best[v] = per;
    }
    printf("M %5u K %5u (%.2f MB):", M, K, abytes / 1e6);
    for (int v = 0; v < NV; v++) printf("  %s %.2f us (%.0f GB/s)", names[v], best[v], abytes / best[v] / 1e3);
    printf("\n"); fflush(stdout);
    for (int c = 0; c < COPIES; c++) cuda_free_buffer(ba[c]);
    cuda_free_buffer(bx); cuda_free_buffer(by); free(a); free(x);
}
int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    size_t la, lb; char *cur = slurp("src/shaders/cuda/kernels.cu", &la), *ref = slurp(argv[1], &lb);
    (void)la; (void)lb;
    ctx = cuda_init(0); pctx[0] = cuda_init(0); if (!ctx || !pctx[0]) die("init");
    pctx[1] = pctx[2] = ctx;
    if (!(p[0] = cuda_create_pipeline(pctx[0], ref, "dmmv_q8_0_fast", NULL, 0))) die("reference dmmv_q8_0_fast");
    if (!(p[1] = cuda_create_pipeline(ctx, cur, "dmmv_q8_0_fast", NULL, 0))) die("dmmv_q8_0_fast");
    if (!(p[2] = cuda_create_pipeline(ctx, cur, "dmmv_q8_0_dw", NULL, 0))) die("dmmv_q8_0_dw");
    static const unsigned shapes[][2] = {{260, 8192}, {2048, 4096}, {2048, 2048}, {512, 2048}, {8192, 2048}, {100, 64}, {33, 128}, {7, 4160}, {1, 8192}, {65, 192}, {3, 64 * 257}};
    for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; i++) check(shapes[i][0], shapes[i][1], 1, 0, 0, 0, 0);
    check(260, 8192, 3, 4 * 37, 4 * 8192, 4 * 5, 0);
    check(260, 8192, 2, 8, 0, 0, 1);
    check(129, 2048, 1, 4 * 1001, 4 * 3, 4 * 260, 1);
    printf(fail ? "FAIL\n" : "PASS: %u cases; dmmv_q8_0_dw and this tree's dmmv_q8_0_fast match the reference's dmmv_q8_0_fast word for word\n", g_cases); fflush(stdout);
    if (fail) return 1;
    timeit(260, 8192); timeit(2048, 4096);
    return 0;
}
