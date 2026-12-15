// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_gemma_split.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-gemma-split
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-gemma-split [--long]
//
// Checks the Gemma/Muse split-key decode kernels (gemma_attention_split_*)
// against double-precision CPU attention: single-sequence and per-slot rows,
// Gemma's global-layer shapes (head_dim 512, 8 query heads per KV head) and
// Muse's (head_dim 128, 16), key counts that leave partial tiles and empty
// splits. Where the per-head kernel still fits, it is compared as well.
// --long adds one 262,144-key case. Run it from the repository root.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned hd, heads, kv_heads, seq_len, slot_ctx, scale_bits, chunk, splits; } SplitPush;
typedef struct { unsigned hd, heads, kv_heads, seq_len, scale_bits, window, ring; } AttnPush;
static CudaCtx *ctx;
static uint32_t rng = 0x2b1d93c7;
static unsigned checked;
static double worst;

static void fail(const char *what) {
    fprintf(stderr, "FAIL %s: %s\n", what, cuda_last_error());
    exit(1);
}
static void *allocate(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) fail("host allocation");
    return p;
}
static float random_value(void) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return ((int)(rng % 4097) - 2048) / 1024.0f;
}
static float *random_array(size_t n) {
    float *p = allocate(n * sizeof(float));
    for (size_t i = 0; i < n; i++) p[i] = random_value();
    return p;
}
static char *read_source(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail(path);
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail(path);
    char *s = allocate((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail(path);
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaBuf *upload(const void *p, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, p, bytes);
    return b;
}
static void run(CudaPipe *pipe, unsigned gx, unsigned gy, unsigned gz, CudaBuf **args, unsigned n,
                const void *push, size_t push_size, unsigned shared) {
    const uint32_t grid[3] = {gx, gy, gz}, block[3] = {256, 1, 1};
    CudaCmd *cmd = cuda_begin_command(ctx);
    cuda_dispatch(cmd, pipe, grid, block, args, n, push, push_size, shared);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) fail("kernel launch");
}
// The host's plan (forward_cuda_gemma.zig splitPlan): about 256 keys a block.
static void plan(unsigned n, unsigned *chunk, unsigned *splits) {
    unsigned want = (n + 255) / 256;
    if (want > 256) want = 256;
    if (want < 1) want = 1;
    *chunk = ((n + want - 1) / want + 31) / 32 * 32;
    *splits = (n + *chunk - 1) / *chunk;
}
static void close_value(double expected, float actual, const char *what) {
    double error = fabs(expected - actual) / (1.0 + fabs(expected));
    if (error > worst) worst = error;
    if (!isfinite(actual) || error > 3e-4) {
        fprintf(stderr, "%s: expected=%.12g actual=%.9g\n", what, expected, actual);
        fail("numerical reference");
    }
    checked++;
}
// One row: q [heads, hd] against n keys of a [*, kv_heads, hd] cache.
static void cpu_check(const float *q, const float *k, const float *v, const float *out,
                      unsigned hd, unsigned heads, unsigned kv_heads, unsigned n, const char *what) {
    double *s = allocate((size_t)n * sizeof(double)), *acc = allocate(hd * sizeof(double));
    const double scale = 1.0 / sqrt((double)hd);
    for (unsigned h = 0; h < heads; h++) {
        unsigned kh = h / (heads / kv_heads);
        double m = -INFINITY, sum = 0;
        for (unsigned i = 0; i < n; i++) {
            double dot = 0;
            const float *kr = k + ((size_t)i * kv_heads + kh) * hd;
            for (unsigned d = 0; d < hd; d++) dot += (double)q[(size_t)h * hd + d] * kr[d];
            s[i] = dot * scale;
            if (s[i] > m) m = s[i];
        }
        memset(acc, 0, hd * sizeof(double));
        for (unsigned i = 0; i < n; i++) {
            double w = exp(s[i] - m);
            sum += w;
            const float *vr = v + ((size_t)i * kv_heads + kh) * hd;
            for (unsigned d = 0; d < hd; d++) acc[d] += w * vr[d];
        }
        for (unsigned d = 0; d < hd; d++) close_value(acc[d] / sum, out[(size_t)h * hd + d], what);
    }
    free(s); free(acc);
}

static CudaPipe *split1, *split_seq, *combine1, *combine_seq, *per_head;

// One sequence: split decode, then the per-head kernel when it fits.
static void single_case(unsigned hd, unsigned heads, unsigned kv_heads, unsigned n) {
    const size_t kv = (size_t)n * kv_heads * hd, qn = (size_t)heads * hd;
    float *k = random_array(kv), *v = random_array(kv), *q = random_array(qn), *out = allocate(qn * 4);
    unsigned chunk, splits;
    plan(n, &chunk, &splits);
    CudaBuf *qb = upload(q, qn * 4), *kb = upload(k, kv * 4), *vb = upload(v, kv * 4), *ob = upload(out, qn * 4);
    CudaBuf *part = cuda_create_buffer(ctx, (size_t)heads * splits * (hd + 2) * 4);
    if (!part) fail("partials allocation");
    SplitPush pc = {hd, heads, kv_heads, n, 0, 0, chunk, splits};
    CudaBuf *a[] = {qb, kb, vb, part}, *c[] = {part, ob};
    run(split1, kv_heads, splits, 1, a, 4, &pc, sizeof pc, 0);
    run(combine1, heads, 1, 1, c, 2, &pc, sizeof pc, 0);
    cuda_download(ctx, ob, out, qn * 4);
    cpu_check(q, k, v, out, hd, heads, kv_heads, n, "split");
    if (n * 4u + 64u <= cuda_max_shared_mem_per_block(ctx)) {
        AttnPush ap = {hd, heads, kv_heads, n, 0, 0, 0};
        CudaBuf *pa[] = {qb, kb, vb, ob};
        run(per_head, heads, 1, 1, pa, 4, &ap, sizeof ap, n * 4);
        cuda_download(ctx, ob, out, qn * 4);
        cpu_check(q, k, v, out, hd, heads, kv_heads, n, "per-head");
    }
    free(k); free(v); free(q); free(out);
    cuda_free_buffer(qb); cuda_free_buffer(kb); cuda_free_buffer(vb); cuda_free_buffer(ob); cuda_free_buffer(part);
}

// Rows in their own slots at different lengths, sharing the longest's plan.
static void seq_case(unsigned hd, unsigned heads, unsigned kv_heads, const unsigned *lengths, unsigned rows) {
    unsigned slot_ctx = 0;
    for (unsigned r = 0; r < rows; r++) if (lengths[r] > slot_ctx) slot_ctx = lengths[r];
    const size_t kv = (size_t)rows * slot_ctx * kv_heads * hd, qn = (size_t)rows * heads * hd;
    float *k = random_array(kv), *v = random_array(kv), *q = random_array(qn), *out = allocate(qn * 4);
    unsigned *positions = allocate(rows * 4), *slots = allocate(rows * 4);
    // Row r in slot rows - 1 - r, so a row's slot is not its index.
    for (unsigned r = 0; r < rows; r++) { positions[r] = lengths[r] - 1; slots[r] = rows - 1 - r; }
    unsigned chunk, splits;
    plan(slot_ctx, &chunk, &splits);
    CudaBuf *qb = upload(q, qn * 4), *kb = upload(k, kv * 4), *vb = upload(v, kv * 4), *ob = upload(out, qn * 4);
    CudaBuf *pb = upload(positions, rows * 4), *sb = upload(slots, rows * 4);
    CudaBuf *part = cuda_create_buffer(ctx, (size_t)rows * heads * splits * (hd + 2) * 4);
    if (!part) fail("partials allocation");
    SplitPush pc = {hd, heads, kv_heads, slot_ctx, slot_ctx, 0, chunk, splits};
    CudaBuf *a[] = {qb, kb, vb, part, pb, sb}, *c[] = {part, ob, pb};
    run(split_seq, kv_heads, splits, rows, a, 6, &pc, sizeof pc, 0);
    run(combine_seq, heads, rows, 1, c, 3, &pc, sizeof pc, 0);
    cuda_download(ctx, ob, out, qn * 4);
    for (unsigned r = 0; r < rows; r++) {
        const size_t slot = (size_t)slots[r] * slot_ctx * kv_heads * hd;
        cpu_check(q + (size_t)r * heads * hd, k + slot, v + slot, out + (size_t)r * heads * hd,
                  hd, heads, kv_heads, lengths[r], "split rows");
    }
    free(k); free(v); free(q); free(out); free(positions); free(slots);
    cuda_free_buffer(qb); cuda_free_buffer(kb); cuda_free_buffer(vb); cuda_free_buffer(ob);
    cuda_free_buffer(pb); cuda_free_buffer(sb); cuda_free_buffer(part);
}

int main(int argc, char **argv) {
    const int long_case = argc == 2 && !strcmp(argv[1], "--long");
    if (argc > 2 || (argc == 2 && !long_case)) fail("usage: [--long]");
    char *src = read_source("src/shaders/cuda/kernels.cu");
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    combine1 = cuda_create_pipeline(ctx, src, "gemma_attention_split_combine", NULL, 0);
    combine_seq = cuda_create_pipeline(ctx, src, "gemma_attention_split_combine_seq", NULL, 0);
    per_head = cuda_create_pipeline(ctx, src, "gemma_attention", NULL, 0);
    if (!combine1 || !combine_seq || !per_head) fail("kernel compile");
    // Gemma 4 31B and 26B-A4B global layers, then Muse Glimmer's.
    const unsigned shapes[][3] = {{512, 32, 4}, {512, 16, 2}, {128, 32, 2}};
    for (unsigned si = 0; si < 3; si++) {
        const unsigned hd = shapes[si][0], heads = shapes[si][1], kv_heads = shapes[si][2];
        const int g16 = heads / kv_heads > 8;
        split1 = cuda_create_pipeline(ctx, src, g16 ? "gemma_attention_split_g16" : "gemma_attention_split_g8", NULL, 0);
        split_seq = cuda_create_pipeline(ctx, src, g16 ? "gemma_attention_split_g16_seq" : "gemma_attention_split_g8_seq", NULL, 0);
        if (!split1 || !split_seq) fail("split kernel compile");
        const unsigned lengths[] = {1, 31, 32, 33, 257, 1000, 4097, 16384, 16385, 20000, 65537};
        for (unsigned li = 0; li < sizeof lengths / sizeof lengths[0]; li++) single_case(hd, heads, kv_heads, lengths[li]);
        const unsigned rows[] = {20000, 1, 16385, 300};
        seq_case(hd, heads, kv_heads, rows, 4);
        if (long_case && si == 0) single_case(hd, heads, kv_heads, 262144);
        printf("hd=%u heads=%u kv_heads=%u: pass (worst relative error %.3g)\n", hd, heads, kv_heads, worst);
        fflush(stdout);
        cuda_free_pipeline(split1);
        cuda_free_pipeline(split_seq);
    }
    printf("GEMMA_SPLIT_VALIDATE: PASS (%u values)\n", checked);
    return 0;
}
