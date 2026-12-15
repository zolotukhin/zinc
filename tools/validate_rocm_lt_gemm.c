// Checks rocm_shim.c's tuned hipBLASLt table (rocm_hgemm_tuned) at every N it
// covers, through cuda_cublas_hgemm itself: each tabled GEMM must run from the
// table (not fall back), agree with hipblasGemmEx's result to summation-order
// precision, and repeat bit for bit. GPU host only; no model is loaded.
//
// tools/check_rocm_lt_abi.cpp checks the declarations it calls hipBLASLt
// through at compile time; this checks the results. Build with one command
// (shown over five lines; -ldl only matters before glibc 2.34):
//   cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//     -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_lt_gemm.c
//     src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//     -lamdhip64 -lhiprtc -lhipblas -lm -ldl
//     -o /tmp/validate-rocm-lt-gemm
//
// Every N up to 512 compares whole outputs; above, the first and last 32
// tokens and 32 others, which hold every partial tile of the token dimension.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N_MIN = 16, N_MAX = 4096, FULL_MAX = 512, EDGE = 32 };
// The (M, K) shapes rocm_lt_table.h tables; one validator run covers them all.
static const unsigned shapes[][2] = {{8192, 2048}, {4096, 2048}, {2048, 512}, {2048, 4096}, {512, 2048}, {32, 2048}, {2048, 2048}};

static uint32_t rng = 0x2f6b31c9;
static uint32_t random_u32(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng;
}
static void fail(const char* what) {
    fprintf(stderr, "FAIL %s: %s\n", what, cuda_last_error()); exit(1);
}
static void* allocate(size_t n) {
    void* p = malloc(n); if (!p) fail("host allocation"); return p;
}
static void put_half(unsigned char* p, float value) {
    _Float16 h = (_Float16)value; memcpy(p, &h, 2);
}
static CudaBuf* random_half(CudaCtx* ctx, size_t count, float scale) {
    unsigned char* h = allocate(count * 2);
    for (size_t i = 0; i < count; ++i) put_half(h + 2 * i, ((float)(random_u32() >> 8) / 16777216.0f - 0.5f) * scale);
    CudaBuf* b = cuda_create_buffer(ctx, count * 2);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, h, count * 2);
    free(h);
    return b;
}
// Token rows [first, first + count) of y (M floats each) into host.
static void tokens(CudaCtx* ctx, CudaBuf* y, unsigned M, unsigned first, unsigned count, float* host) {
    CudaBuf* view = cuda_alias_buffer(y, (size_t)first * M * 4, (size_t)count * M * 4);
    if (!view) fail("alias");
    cuda_download(ctx, view, host, (size_t)count * M * 4);
    cuda_free_buffer(view);
    if (cuda_execution_failed(ctx)) fail("download");
}

int main(void) {
    CudaCtx* tuned = cuda_init(0);
    CudaCtx* ref = cuda_init(0);
    if (!tuned || !ref) fail("GPU init");
    int version = 0;
    if (!rocm_hgemm_tuned(tuned, 1, &version)) {
        fprintf(stderr, "FAIL no tuned table for hipBLASLt %d on this GPU\n", version); return 1;
    }
    printf("hipBLASLt %d: tuned table on\n", version);
    unsigned long long checks = 0, tabled = 0;
    double worst = 0;
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; ++s) {
        const unsigned M = shapes[s][0], K = shapes[s][1];
        CudaBuf* w = random_half(tuned, (size_t)M * K, 0.1f);
        CudaBuf* x = random_half(tuned, (size_t)N_MAX * K, 4.0f);
        CudaBuf* y0 = cuda_create_buffer(tuned, (size_t)M * N_MAX * 4);
        CudaBuf* y1 = cuda_create_buffer(tuned, (size_t)M * N_MAX * 4);
        CudaBuf* yr = cuda_create_buffer(tuned, (size_t)M * N_MAX * 4);
        if (!y0 || !y1 || !yr) fail("device allocation");
        float* a = allocate((size_t)M * FULL_MAX * 4);
        float* b = allocate((size_t)M * FULL_MAX * 4);
        float* r = allocate((size_t)M * FULL_MAX * 4);
        unsigned shape_tabled = 0;
        for (unsigned N = N_MIN; N <= N_MAX; ++N) {
            const uint64_t before = rocm_hgemm_tuned_calls(tuned);
            cuda_cublas_hgemm(tuned, M, N, K, w, x, y0, 0.0f);
            cuda_cublas_hgemm(tuned, M, N, K, w, x, y1, 0.0f);
            cuda_cublas_hgemm(ref, M, N, K, w, x, yr, 0.0f);
            const uint64_t ran = rocm_hgemm_tuned_calls(tuned) - before;
            if (ran == 1) fail("one of two identical calls ran from the table");
            if (ran == 0) continue; // not tabled: hipblasGemmEx, as before
            ++shape_tabled;
            // Token ranges to compare: all of them, or the edges and a sample.
            unsigned ranges[3][2] = {{0, N}, {0, 0}, {0, 0}};
            if (N > FULL_MAX) {
                ranges[0][0] = 0; ranges[0][1] = EDGE;
                ranges[1][0] = N - EDGE; ranges[1][1] = EDGE;
                ranges[2][0] = EDGE + random_u32() % (N - 3 * EDGE); ranges[2][1] = EDGE;
            }
            for (int g = 0; g < 3; ++g) {
                const unsigned first = ranges[g][0], count = ranges[g][1];
                if (!count) continue;
                tokens(tuned, y0, M, first, count, a);
                tokens(tuned, y1, M, first, count, b);
                tokens(ref, yr, M, first, count, r);
                const size_t n = (size_t)count * M;
                if (memcmp(a, b, n * 4) != 0) {
                    fprintf(stderr, "FAIL M=%u K=%u N=%u: repeat differs\n", M, K, N); return 1;
                }
                double err = 0, mag = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (!isfinite(a[i])) { fprintf(stderr, "FAIL M=%u K=%u N=%u: non-finite\n", M, K, N); return 1; }
                    err = fmax(err, fabs((double)a[i] - r[i]));
                    mag = fmax(mag, fabs((double)r[i]));
                }
                const double rel = err / (mag > 0 ? mag : 1);
                if (rel > worst) worst = rel;
                // F16 products summed in F32 in another order: ~1e-6 of the
                // magnitude. A wrong kernel is off by far more.
                if (rel > 1e-4) {
                    fprintf(stderr, "FAIL M=%u K=%u N=%u tokens %u+%u: relative error %.3g\n", M, K, N, first, count, rel); return 1;
                }
                ++checks;
            }
        }
        tabled += shape_tabled;
        printf("M=%u K=%u: %u of %u N ran from the table, all repeat and agree\n", M, K, shape_tabled, N_MAX - N_MIN + 1);
        free(a); free(b); free(r);
        cuda_free_buffer(w); cuda_free_buffer(x); cuda_free_buffer(y0); cuda_free_buffer(y1); cuda_free_buffer(yr);
    }
    if (!tabled) { fprintf(stderr, "FAIL nothing ran from the table\n"); return 1; }
    printf("PASS %llu tabled GEMMs, %llu comparisons, worst relative error %.3g\n", tabled, checks, worst);
    cuda_destroy(tuned);
    cuda_destroy(ref);
    return 0;
}
