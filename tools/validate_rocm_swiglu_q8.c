// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_swiglu_q8.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-swiglu-q8
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-swiglu-q8   (from the repository root)
//
// The hybrids' dense FFN prefill on ROCm writes the down projection's Q8
// activation rows with swiglu_quantize_act_q8_0 when that projection reads Q8
// rows (forward_cuda.zig, ZINC_FFN_SWIGLU_Q8), in place of swiglu into F32
// rows and quantize_act_q8_0 over them. This runs both on the same gate and up
// rows, with forward_cuda.zig's grids, and compares the packed output byte for
// byte, every byte of the allocation and a guard region after it (both start
// from the same sentinel bytes, so a byte only one side writes shows up). Row
// widths include the FFN widths of Qwen 3.5 9B, Qwen 3.6 / 3.8 27B and others,
// and widths that end inside a 128-value tile or a 256-value block; values
// include zeros, zero blocks, large magnitudes and ties at the block maximum.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned N; } SwigluPush;
typedef struct { unsigned K, T; } QuantActPush;
enum { GUARD = 4096 };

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
static CudaBuf *buffer(CudaCtx *c, const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(c, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(c, b, data, bytes);
    return b;
}
static uint64_t g_rng = 0x2545f4914f6cdd1dull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

static CudaCtx *ctx;
static CudaPipe *p_swiglu, *p_quant, *p_fused;

static void run(unsigned K, unsigned T) {
    const size_t n = (size_t)K * T;
    float *gate = host(n * 4), *up = host(n * 4);
    for (size_t i = 0; i < n; i++) {
        const uint32_t p = rnd() % 64;
        gate[i] = p == 0 ? 0.0f : p == 1 ? 12.0f * normal() : p == 2 ? -0.0f : 2.0f * normal();
        up[i] = p == 3 ? 0.0f : p == 4 ? 30.0f * normal() : normal();
    }
    // Some all-zero 32-value blocks (scale 0) and some blocks whose maximum is tied.
    for (size_t b = 0; b + 32 <= n; b += 32 * 37) {
        for (unsigned j = 0; j < 32; j++) up[b + j] = 0.0f;
        if (b + 32 * 19 + 32 <= n) {
            gate[b + 32 * 19 + 3] = gate[b + 32 * 19 + 17] = 5.0f;
            up[b + 32 * 19 + 3] = 2.0f; up[b + 32 * 19 + 17] = 2.0f;
        }
    }
    const size_t out_bytes = (size_t)ceil_div(K, 128) * T * 144u + GUARD;
    unsigned char *fill = host(out_bytes);
    for (size_t i = 0; i < out_bytes; i++) fill[i] = (unsigned char)(0xa5 ^ (i * 7));

    CudaBuf *g = buffer(ctx, gate, n * 4), *u = buffer(ctx, up, n * 4), *y = buffer(ctx, NULL, n * 4);
    CudaBuf *two = buffer(ctx, fill, out_bytes), *one = buffer(ctx, fill, out_bytes);
    CudaCmd *cmd = cuda_begin_command(ctx);
    // forward_cuda.zig: swiglu over T * K with 64-thread blocks, then quantize_act_q8_0 over (ceil(K / 256), T)...
    const SwigluPush sp = {(unsigned)n};
    const uint32_t sg_grid[3] = {ceil_div((uint32_t)n, 64), 1, 1}, sg_blk[3] = {64, 1, 1};
    CudaBuf *sa[] = {g, u, y};
    cuda_dispatch(cmd, p_swiglu, sg_grid, sg_blk, sa, 3, &sp, sizeof sp, 0);
    const QuantActPush qp = {K, T};
    const uint32_t q_grid[3] = {ceil_div(K, 256), T, 1}, q_blk[3] = {256, 1, 1};
    CudaBuf *qa[] = {y, two};
    cuda_dispatch(cmd, p_quant, q_grid, q_blk, qa, 2, &qp, sizeof qp, 0);
    // ...against swiglu_quantize_act_q8_0 over the same grid.
    CudaBuf *fa[] = {g, u, one};
    cuda_dispatch(cmd, p_fused, q_grid, q_blk, fa, 3, &qp, sizeof qp, 0);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("dispatch");

    unsigned char *a = host(out_bytes), *b = host(out_bytes);
    cuda_download(ctx, two, a, out_bytes);
    cuda_download(ctx, one, b, out_bytes);
    for (size_t i = 0; i < out_bytes; i++)
        if (a[i] != b[i]) {
            fprintf(stderr, "FAIL: K %u T %u: byte %zu (%s) differs: swiglu + quantize_act_q8_0 %02x, swiglu_quantize_act_q8_0 %02x\n", K, T,
                    i, i >= out_bytes - GUARD ? "guard" : "packed rows", a[i], b[i]);
            exit(1);
        }
    for (size_t i = out_bytes - GUARD; i < out_bytes; i++)
        if (a[i] != fill[i]) {
            fprintf(stderr, "FAIL: K %u T %u: guard byte %zu written\n", K, T, i);
            exit(1);
        }
    printf("PASS: K %u, T %u: %zu packed bytes match\n", K, T, out_bytes - GUARD);
    cuda_free_buffer(g); cuda_free_buffer(u); cuda_free_buffer(y); cuda_free_buffer(two); cuda_free_buffer(one);
    free(gate); free(up); free(fill); free(a); free(b);
}

int main(void) {
    char *src = source("src/shaders/cuda/kernels.cu");
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    if (!(p_swiglu = cuda_create_pipeline(ctx, src, "swiglu", NULL, 0)) || !(p_quant = cuda_create_pipeline(ctx, src, "quantize_act_q8_0", NULL, 0)) ||
        !(p_fused = cuda_create_pipeline(ctx, src, "swiglu_quantize_act_q8_0", NULL, 0)))
        fail("compile");
    // FFN widths: Qwen 3.5 9B 12,288, Qwen 3.6 / 3.8 27B 17,408, 18,944 and 4,864; and widths that end inside a
    // 128-value tile (160, 4,128 + 32) or a 256-value block (384).
    const unsigned widths[] = {12288, 17408, 18944, 4864, 160, 384, 4160};
    const unsigned rows[] = {32, 33, 100, 257, 4096};
    unsigned cases = 0;
    for (unsigned w = 0; w < sizeof widths / sizeof widths[0]; w++)
        for (unsigned t = 0; t < sizeof rows / sizeof rows[0]; t++) {
            if (rows[t] == 4096 && widths[w] < 4096) continue;
            run(widths[w], rows[t]);
            cases++;
        }
    printf("PASS: %u shapes; swiglu_quantize_act_q8_0 writes the bytes swiglu then quantize_act_q8_0 write, guard untouched\n", cases);
    return 0;
}
