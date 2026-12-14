// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-hc-up-mix-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_hc_up_mix.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-hc-up-mix
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-hc-up-mix /tmp/zinc-hc-up-mix-reference.cu
//
// Runs this tree's qwen4_hc_up_mix and qwen4_hc_up_mix_tok2..8 and the
// reference source's on the same inputs: Qwen4 35B-A3B's n 2048 and rank
// 256, with 4 streams as the model has and 3, 5 and 8 for the kernels' other
// paths, Q8_0 and BF16 up weights, and the attention/FFN (rank + streams) and
// head (rank) strides. The mixed output, the zeroed accumulator and the
// in-place inject scaling must match the reference word for word, and each
// token of a tok<B> launch must match the one-token kernel's T-row launch,
// as speculative verify relies on. Then it times one call of each at 4
// streams.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned n, hc, rank, stride, wtype; } Push;
enum { N = 2048, RANK = 256, MAX_T = 8 };
static unsigned HC = 4; // streams of the case being run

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

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static float normal(void) {
    const float u1 = ((rnd() >> 8) + 0.5f) / 16777216.0f, u2 = ((rnd() >> 8) + 0.5f) / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
static uint16_t f32_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
static uint16_t f32_to_f16(float f) {
    // Scales here are positive normals well inside F16's range.
    uint32_t u; memcpy(&u, &f, 4);
    const int e = (int)((u >> 23) & 0xff) - 127 + 15;
    return (uint16_t)((e << 10) | ((u >> 13) & 0x3ff));
}

// The up weight: HC * N rows of RANK values, Q8_0 (34-byte blocks of 32) or BF16.
static size_t weight_bytes(unsigned wtype) { return wtype ? (size_t)HC * N * RANK * 2 : (size_t)HC * N * (RANK / 32) * 34; }
static unsigned char *make_weight(unsigned wtype) {
    unsigned char *w = host(weight_bytes(wtype));
    if (wtype) {
        uint16_t *b = (uint16_t *)w;
        for (size_t i = 0; i < (size_t)HC * N * RANK; i++) b[i] = f32_to_bf16(0.05f * normal());
    } else {
        for (size_t blk = 0; blk < (size_t)HC * N * (RANK / 32); blk++) {
            unsigned char *p = w + blk * 34;
            const uint16_t d = f32_to_f16(0.0005f + 0.002f * ((rnd() >> 8) / 16777216.0f));
            memcpy(p, &d, 2);
            for (unsigned k = 0; k < 32; k++) p[2 + k] = (unsigned char)(signed char)((int)(rnd() % 255u) - 127);
        }
    }
    return w;
}

typedef struct { CudaCtx *ctx; CudaPipe *one, *tok[MAX_T + 1]; } Side;
typedef struct { unsigned *mixed, *acc, *lo; } Out;

// One launch: the one-token kernel over T rows (tok 0) or tok<T>.
static Out run(Side s, int tok, const unsigned char *w, unsigned wtype, const float *lo, const float *xn, unsigned T, unsigned stride) {
    const Push p = {N, HC, RANK, stride, wtype};
    CudaBuf *bw = buffer(s.ctx, w, weight_bytes(wtype)), *bl = buffer(s.ctx, lo, (size_t)T * stride * 4),
            *bx = buffer(s.ctx, xn, (size_t)T * HC * N * 4);
    unsigned *guard = host((size_t)T * N * 4);
    for (size_t i = 0; i < (size_t)T * N; i++) guard[i] = 0xA5A5A5A5u;
    CudaBuf *bm = buffer(s.ctx, guard, (size_t)T * N * 4), *ba = buffer(s.ctx, guard, (size_t)T * N * 4);
    unsigned grid[] = {N / 8, tok ? 1u : T, 1}, block[] = {256, 1, 1};
    CudaBuf *b[] = {bw, bl, bx, bm, ba};
    CudaCmd *cmd = cuda_begin_command(s.ctx);
    cuda_dispatch(cmd, tok ? s.tok[T] : s.one, grid, block, b, 5, &p, sizeof p, 0);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
    Out o = {host((size_t)T * N * 4), host((size_t)T * N * 4), host((size_t)T * stride * 4)};
    cuda_download(s.ctx, bm, o.mixed, (size_t)T * N * 4);
    cuda_download(s.ctx, ba, o.acc, (size_t)T * N * 4);
    cuda_download(s.ctx, bl, o.lo, (size_t)T * stride * 4);
    cuda_free_buffer(bw); cuda_free_buffer(bl); cuda_free_buffer(bx); cuda_free_buffer(bm); cuda_free_buffer(ba);
    free(guard);
    return o;
}
static int same(Out a, Out b, unsigned T, unsigned stride) {
    return !memcmp(a.mixed, b.mixed, (size_t)T * N * 4) && !memcmp(a.acc, b.acc, (size_t)T * N * 4) &&
           !memcmp(a.lo, b.lo, (size_t)T * stride * 4);
}
static void drop(Out o) { free(o.mixed); free(o.acc); free(o.lo); }

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
// Microseconds per launch, 400 launches back to back in one submission, best
// of 3. The inject scaling runs in place each time, as in a real call.
static double time_side(Side s, int tok, const unsigned char *w, unsigned wtype, unsigned T) {
    const unsigned stride = RANK + HC;
    const Push p = {N, HC, RANK, stride, wtype};
    float *lo = host((size_t)T * stride * 4), *xn = host((size_t)T * HC * N * 4);
    for (size_t i = 0; i < (size_t)T * stride; i++) lo[i] = normal();
    for (size_t i = 0; i < (size_t)T * HC * N; i++) xn[i] = normal();
    CudaBuf *bw = buffer(s.ctx, w, weight_bytes(wtype)), *bl = buffer(s.ctx, lo, (size_t)T * stride * 4),
            *bx = buffer(s.ctx, xn, (size_t)T * HC * N * 4), *bm = buffer(s.ctx, NULL, (size_t)T * N * 4),
            *ba = buffer(s.ctx, NULL, (size_t)T * N * 4);
    unsigned grid[] = {N / 8, tok ? 1u : T, 1}, block[] = {256, 1, 1};
    CudaBuf *b[] = {bw, bl, bx, bm, ba};
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        const unsigned times = k ? 400 : 20;
        const double t0 = now_us();
        CudaCmd *cmd = cuda_begin_command(s.ctx);
        for (unsigned i = 0; i < times; i++) cuda_dispatch(cmd, tok ? s.tok[T] : s.one, grid, block, b, 5, &p, sizeof p, 0);
        cuda_commit_and_wait(cmd);
        if (*cuda_last_error()) fail("timed launch");
        const double us = (now_us() - t0) / times;
        if (k && us < best) best = us;
    }
    cuda_free_buffer(bw); cuda_free_buffer(bl); cuda_free_buffer(bx); cuda_free_buffer(bm); cuda_free_buffer(ba);
    free(lo); free(xn);
    return best;
}

static Side side(const char *src) {
    Side s = {cuda_init(0), NULL, {NULL}};
    if (!s.ctx) fail("GPU init");
    s.one = cuda_create_pipeline(s.ctx, src, "qwen4_hc_up_mix", NULL, 0);
    if (!s.one) fail("compile qwen4_hc_up_mix");
    for (unsigned B = 2; B <= MAX_T; B++) {
        char name[32];
        snprintf(name, sizeof name, "qwen4_hc_up_mix_tok%u", B);
        s.tok[B] = cuda_create_pipeline(s.ctx, src, name, NULL, 0);
        if (!s.tok[B]) fail("compile qwen4_hc_up_mix_tok");
    }
    return s;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side cur = side(current), ref = side(original);
    unsigned count = 0;
    const unsigned streams[] = {4, 3, 5, 8};
    for (unsigned hi = 0; hi < 4; hi++)
    for (unsigned wtype = 0; wtype < 2; wtype++) {
        HC = streams[hi];
        unsigned char *w = make_weight(wtype);
        for (unsigned si = 0; si < 2; si++) {
            const unsigned stride = si ? RANK : RANK + HC;
            for (unsigned rep = 0; rep < 3; rep++) {
                float *lo = host((size_t)MAX_T * stride * 4), *xn = host((size_t)MAX_T * HC * N * 4);
                // rep 0: unit normals; rep 1: large low-rank values (saturating
                // silu and sigmoid); rep 2: small values with exact zeros.
                const float scale = rep == 1 ? 6.0f : rep == 2 ? 0.01f : 1.0f;
                for (size_t i = 0; i < (size_t)MAX_T * stride; i++) lo[i] = rep == 2 && (rnd() & 3u) == 0 ? 0.0f : scale * normal();
                for (size_t i = 0; i < (size_t)MAX_T * HC * N; i++) xn[i] = normal();
                for (unsigned T = 1; T <= MAX_T; T++) {
                    Out a = run(cur, 0, w, wtype, lo, xn, T, stride), b = run(ref, 0, w, wtype, lo, xn, T, stride);
                    if (!same(a, b, T, stride)) {
                        fprintf(stderr, "hc=%u wtype=%u stride=%u rep=%u T=%u\n", HC, wtype, stride, rep, T);
                        fail("qwen4_hc_up_mix differs from the reference");
                    }
                    count++;
                    if (T >= 2) {
                        Out c = run(cur, 1, w, wtype, lo, xn, T, stride), d = run(ref, 1, w, wtype, lo, xn, T, stride);
                        if (!same(c, d, T, stride)) {
                            fprintf(stderr, "hc=%u wtype=%u stride=%u rep=%u B=%u\n", HC, wtype, stride, rep, T);
                            fail("qwen4_hc_up_mix_tok differs from the reference");
                        }
                        if (!same(c, a, T, stride)) {
                            fprintf(stderr, "hc=%u wtype=%u stride=%u rep=%u B=%u\n", HC, wtype, stride, rep, T);
                            fail("qwen4_hc_up_mix_tok differs from qwen4_hc_up_mix over the same tokens");
                        }
                        drop(c); drop(d);
                        count += 2;
                    }
                    drop(a); drop(b);
                }
                free(lo); free(xn);
            }
        }
        free(w);
    }
    printf("PASS: %u launches; mixed, acc and inject scaling match the reference word for word, and tok<B> matches the one-token kernel\n", count);
    printf("\nmicroseconds per launch at 4 streams, 400 back to back: reference -> this tree\n");
    HC = 4;
    for (unsigned wtype = 0; wtype < 2; wtype++) {
        unsigned char *w = make_weight(wtype);
        const char *wn = wtype ? "BF16" : "Q8_0";
        const struct { int tok; unsigned T; } timed[] = {{0, 1}, {1, 2}, {1, 4}, {1, 8}};
        for (unsigned i = 0; i < 4; i++) {
            const double a = time_side(ref, timed[i].tok, w, wtype, timed[i].T);
            const double b = time_side(cur, timed[i].tok, w, wtype, timed[i].T);
            const double gbs = weight_bytes(wtype) / (b * 1e3);
            printf("  %s %-18s %8.2f -> %8.2f  (%.2fx, %.0f GB/s of weight)\n", wn,
                   timed[i].tok ? (timed[i].T == 2 ? "tok2" : timed[i].T == 4 ? "tok4" : "tok8") : "decode, 1 token",
                   a, b, a / b, gbs);
        }
        free(w);
    }
    return 0;
}
