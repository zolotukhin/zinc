// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_short_prompt.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-short-prompt
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-short-prompt   (from the repository root)
//
// A dense Qwen 3.5-3.8 multiplies the 2 to 31 tokens of a short prompt with
// gemm_*_short_t8 and _t16 (ForwardCuda.short_prompts), which read a weight
// once for 8 or 16 tokens. They promise the bits of the matvecs that they
// replace, one launch of dmmv_*_fast a token. This compares every word of the
// two for 2 to 31 tokens, on random Q4_K, Q5_K and Q6_K rows, with and without
// acc_mode, and checks that nothing is written past the last row and token.
// Then it times both at the shapes of the Qwen 3.8 27B.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned M, K, T, a_offset, x_offset, y_offset, acc_mode, q8_stride; } GemmPush;
enum { GUARD = 4096 };
static const uint32_t SENTINEL = 0x7fc0dead; // a NaN no kernel writes

static CudaCtx *ctx;
static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static char *source(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open source");
    const long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("source size");
    char *s = host((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read source");
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaBuf *buffer(const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(ctx, b, data, bytes);
    return b;
}
static void *fetch(CudaBuf *b, size_t bytes) {
    void *p = host(bytes);
    cuda_download(ctx, b, p, bytes);
    return p;
}
static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}
static float normal(void) {
    const float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
// Values as a layer's: mostly near 1, some large, some zero.
static float *values(size_t n) {
    float *x = host(n * 4);
    for (size_t i = 0; i < n; i++) x[i] = rnd() % 509 == 0 ? 0.0f : normal() * (rnd() % 31 == 0 ? 8.0f : 1.0f);
    return x;
}
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

typedef struct { const char *name; unsigned block; const char *matvec, *t8, *t16; } Kind;
static const Kind kinds[3] = {
    {"Q4_K", 144, "dmmv_q4k_fast", "gemm_q4k_short_t8", "gemm_q4k_short_t16"},
    {"Q5_K", 176, "dmmv_q5k_fast", "gemm_q5k_short_t8", "gemm_q5k_short_t16"},
    {"Q6_K", 210, "dmmv_q6k_fast", "gemm_q6k_short_t8", "gemm_q6k_short_t16"},
};
static CudaPipe *matvec[3], *t8[3], *t16[3];

static uint16_t half_scale(void) { // finite, 2^-10 to 2^-4, either sign
    return (uint16_t)(((rnd() & 1u) << 15) | ((5u + rnd() % 7u) << 10) | (rnd() & 0x3ffu));
}
static unsigned char *weights(int k, unsigned M, unsigned K) {
    const size_t blocks = (size_t)M * (K / 256), bytes = blocks * kinds[k].block;
    unsigned char *w = host(bytes);
    for (size_t i = 0; i < bytes; i++) w[i] = (unsigned char)rnd();
    for (size_t b = 0; b < blocks; b++) {
        const uint16_t d = half_scale(), m = half_scale();
        if (k == 2) { memcpy(w + b * 210 + 208, &d, 2); continue; }
        memcpy(w + b * kinds[k].block, &d, 2);
        memcpy(w + b * kinds[k].block + 2, &m, 2);
    }
    return w;
}

// Today's launch for all tokens.
static void separate(CudaCmd *cmd, int k, CudaBuf **a, unsigned M, unsigned K, unsigned T, unsigned acc) {
    const DmmvPush pc = {M, K, 0, 0, 0, acc};
    const uint32_t grid[3] = {M, T, 1}, block[3] = {64, 1, 1};
    cuda_dispatch(cmd, matvec[k], grid, block, a, 3, &pc, sizeof pc, 0);
}
// The backend's plan (prefill_policy.shortLaunches): 16 tokens at a time, and
// a rest of up to 8 by itself.
static void together(CudaCmd *cmd, int k, CudaBuf **a, unsigned M, unsigned K, unsigned T, unsigned acc) {
    const uint32_t block[3] = {512, 1, 1};
    const unsigned rest = T % 16, eight = rest > 0 && rest <= 8, whole = eight ? T - rest : T;
    if (whole) {
        const GemmPush pc = {M, K, whole, 0, 0, 0, acc, 0};
        const uint32_t grid[3] = {ceil_div(whole, 16), ceil_div(M, 32), 1};
        cuda_dispatch(cmd, t16[k], grid, block, a, 3, &pc, sizeof pc, 0);
    }
    if (eight) {
        const GemmPush pc = {M, K, rest, 0, whole * K * 4, whole * M * 4, acc, 0};
        const uint32_t grid[3] = {1, ceil_div(M, 32), 1};
        cuda_dispatch(cmd, t8[k], grid, block, a, 3, &pc, sizeof pc, 0);
    }
}

static unsigned long long compared;
static unsigned cases;
static void product(int k, unsigned M, unsigned K, unsigned T) {
    const size_t n = (size_t)T * M, words = n + GUARD;
    unsigned char *w = weights(k, M, K);
    float *x = values((size_t)T * K), *first = values(words);
    uint32_t *none = host(words * 4);
    for (size_t i = 0; i < words; i++) none[i] = SENTINEL;
    memcpy(first + n, none, GUARD * 4);
    CudaBuf *bw = buffer(w, (size_t)M * (K / 256) * kinds[k].block), *bx = buffer(x, (size_t)T * K * 4);
    for (unsigned acc = 0; acc < 2; acc++) {
        const void *start = acc ? (const void *)first : none;
        CudaBuf *y = buffer(start, words * 4), *z = buffer(start, words * 4), *a[3] = {bw, bx, y}, *b[3] = {bw, bx, z};
        CudaCmd *cmd = cuda_begin_command(ctx);
        separate(cmd, k, a, M, K, T, acc);
        together(cmd, k, b, M, K, T, acc);
        if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
        uint32_t *want = fetch(y, words * 4), *got = fetch(z, words * 4);
        size_t wrong = 0, at = 0;
        for (size_t i = 0; i < words; i++) if (want[i] != got[i]) { if (!wrong) at = i; wrong++; }
        if (wrong) {
            float u, v;
            memcpy(&u, want + at, 4); memcpy(&v, got + at, 4);
            fprintf(stderr, "FAIL: %s M %u K %u T %u acc %u: %zu of %zu words differ, first at token %zu row %zu: %.9g, want %.9g\n", kinds[k].name, M, K, T, acc, wrong, words, at / M, at % M, v, u);
            exit(1);
        }
        for (size_t i = n; i < words; i++) if (got[i] != SENTINEL) fail("a word past the last token was written");
        for (size_t i = 0; i < n; i++) if (got[i] == SENTINEL) fail("a word was not written");
        compared += n;
        free(want); free(got);
        cuda_free_buffer(y); cuda_free_buffer(z);
    }
    cases++;
    free(w); free(x); free(first); free(none);
    cuda_free_buffer(bw); cuda_free_buffer(bx);
}

static double total[2][32];
static void timing(const char *name, int k, unsigned M, unsigned K) {
    static const unsigned lengths[] = {2, 3, 4, 8, 12, 16, 20, 24, 31};
    unsigned char *w = weights(k, M, K);
    float *x = values((size_t)32 * K);
    CudaBuf *bw = buffer(w, (size_t)M * (K / 256) * kinds[k].block), *bx = buffer(x, (size_t)32 * K * 4), *y = buffer(NULL, (size_t)32 * M * 4);
    CudaBuf *a[3] = {bw, bx, y};
    printf("  %-10s %s %5u rows of %5u, us now and before:", name, kinds[k].name, M, K);
    for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; i++) {
        const unsigned T = lengths[i];
        double best[2] = {1e30, 1e30};
        for (int round = 0; round < 5; round++) for (int now = 0; now < 2; now++) {
            enum { CALLS = 8 };
            const double t0 = now_us();
            CudaCmd *cmd = cuda_begin_command(ctx);
            for (int c = 0; c < CALLS; c++) (now ? together : separate)(cmd, k, a, M, K, T, 0);
            if (!rocm_commit_and_wait_checked(cmd)) fail("timed launch");
            const double us = (now_us() - t0) / CALLS;
            if (us < best[now]) best[now] = us;
        }
        total[0][T] += best[0]; total[1][T] += best[1];
        printf(" %u: %.0f %.0f%s", T, best[1], best[0], i + 1 < sizeof lengths / sizeof lengths[0] ? "," : "\n");
    }
    free(w); free(x);
    cuda_free_buffer(bw); cuda_free_buffer(bx); cuda_free_buffer(y);
}

int main(int argc, char **argv) {
    char *src = source(argc > 1 ? argv[1] : "src/shaders/cuda/kernels.cu");
    if (!(ctx = cuda_init(0))) fail("GPU init");
    for (int k = 0; k < 3; k++) {
        if (!(matvec[k] = cuda_create_pipeline(ctx, src, kinds[k].matvec, NULL, 0))) fail(kinds[k].matvec);
        if (!(t8[k] = cuda_create_pipeline(ctx, src, kinds[k].t8, NULL, 0))) fail(kinds[k].t8);
        if (!(t16[k] = cuda_create_pipeline(ctx, src, kinds[k].t16, NULL, 0))) fail(kinds[k].t16);
    }
    for (int k = 0; k < 3; k++) {
        for (unsigned T = 1; T <= 32; T++) { product(k, 1024, 1024, T); product(k, 1000 + T, 2048, T); }
        static const unsigned lengths[] = {2, 7, 8, 9, 16, 17, 24, 25, 31}, shapes[][2] = {{5120, 17408}, {5120, 6144}, {17408, 5120}, {1024, 5120}, {48, 4096}};
        for (size_t s = 0; s < 5; s++) for (size_t i = 0; i < 9; i++) product(k, shapes[s][0], shapes[s][1], lengths[i]);
        printf("  %s: the same bits\n", kinds[k].name);
    }
    printf("PASS: %u products, %llu words\n", cases, compared);
    fflush(stdout);
    // An attention block and three of the mixer's kind, as the model has them.
    timing("gate", 0, 17408, 5120);
    timing("up", 0, 17408, 5120);
    timing("down", 2, 5120, 17408);
    timing("mixer in", 2, 10240, 5120);
    timing("mixer gate", 0, 6144, 5120);
    timing("mixer out", 1, 5120, 6144);
    printf("  a layer of the 27B, us now and before:");
    for (unsigned T = 2; T < 32; T++) if (total[1][T] > 0) printf(" %u: %.0f %.0f,", T, total[1][T], total[0][T]);
    printf("\n");
    return 0;
}
