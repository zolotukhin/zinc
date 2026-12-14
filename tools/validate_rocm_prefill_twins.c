// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_prefill_twins.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-prefill-twins
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-prefill-twins
// Prefill kernels that do the work of other launches, each run here against
// those launches on the same inputs. The results must be the same bytes:
// - softmax_topk_batched_wave against softmax_topk_batched, on random router
//   logits and on rows built to hit the selection's tie order (equal values,
//   -0 and +0), +inf, and the rows the wave form hands to its serial replica
//   (NaN, -inf, fewer experts than k);
// - moe_combine_shared_batched against moe_weighted_acc_batched followed by
//   sigmoid_scale_acc_batched.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned n_experts, k; } TopkPush;
typedef struct { unsigned n_experts, k, T; } TopkBatchPush;
typedef struct { unsigned N, n_used, src_stride, a_tok_stride, b_tok_stride, routing_stride; } AccPush;
typedef struct { unsigned N, n_used, src_stride, a_tok_stride, b_tok_stride, routing_stride, s_tok_stride; } CombinePush;

static CudaCtx *ctx;
static char *src;
static unsigned cases;
static uint32_t rng = 0x70b8e5u;

static uint32_t next(void) {
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}
static float random_value(void) { return (float)(next() & 0xffffff) / 8388608.0f - 1.0f; }
static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
}
static void *allocate(size_t n) {
    void *p = malloc(n);
    if (!p) fail("host allocation");
    return p;
}
static char *source(void) {
    FILE *f = fopen("src/shaders/cuda/kernels.cu", "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open kernel source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("kernel source size");
    char *s = allocate((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read kernel source");
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaBuf *upload(const void *p, size_t n) {
    CudaBuf *b = cuda_create_buffer(ctx, n);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, p, n);
    if (cuda_execution_failed(ctx)) fail("upload");
    return b;
}
static void download(CudaBuf *b, void *p, size_t n) {
    cuda_download(ctx, b, p, n);
    if (cuda_execution_failed(ctx)) fail("download");
}
static CudaPipe *pipeline(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) fail(name);
    return p;
}
static void run(CudaPipe *p, unsigned gx, unsigned gy, unsigned threads, CudaBuf **args, unsigned n, const void *push, size_t push_size) {
    unsigned grid[] = {gx, gy, 1}, block[] = {threads, 1, 1};
    CudaCmd *cmd = cuda_begin_command(ctx);
    if (!cmd) fail("command begin");
    cuda_dispatch(cmd, p, grid, block, args, n, push, push_size, 0);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) fail("kernel launch");
}
static void same_bytes(const char *what, const void *a, const void *b, size_t n) {
    if (!memcmp(a, b, n)) return;
    const uint32_t *x = a, *y = b;
    for (size_t i = 0; i < n / 4; i++)
        if (x[i] != y[i]) {
            fprintf(stderr, "%s: word %zu is %08x, the launches it replaces give %08x\n", what, i, y[i], x[i]);
            break;
        }
    fail(what);
}

// Router logits [T, E] of one kind; row r of kind 2 takes the special case r % 6.
static float logit(unsigned kind, unsigned r, unsigned e, unsigned E, unsigned k) {
    const float v = random_value() * 8.0f;
    if (kind == 0) return v;
    if (kind == 1) { // five levels, so most picks tie; zeros signed at random
        const float level = (float)(next() % 5u) - 2.0f;
        return level == 0.0f && (next() & 1u) ? -0.0f : level;
    }
    switch (r % 6u) {
    case 0: return e % 37u == 5u ? INFINITY : v;                 // +inf, tied with each other
    case 1: return e % 41u == 7u ? NAN : v;                      // NaN: serial replica
    case 2: return e % 29u == 3u ? -INFINITY : v;                // -inf: serial replica
    case 3: return e < k - 1u ? v : -INFINITY;                   // fewer than k pickable
    case 4: return (next() & 1u) ? -0.0f : 0.0f;                 // every value zero
    default: return e == E - 1u ? v : (float)(next() % 3u);      // ties across e % 64 and e / 64
    }
}

static void topk(unsigned E, unsigned k, unsigned T, unsigned kind) {
    static CudaPipe *block, *wave;
    if (!block) {
        block = pipeline("softmax_topk_batched");
        wave = pipeline("softmax_topk_batched_wave");
    }
    const size_t in_bytes = (size_t)T * E * 4, out_bytes = (size_t)T * 2u * k * 4;
    float *logits = allocate(in_bytes);
    for (unsigned r = 0; r < T; r++)
        for (unsigned e = 0; e < E; e++) logits[(size_t)r * E + e] = logit(kind, r, e, E, k);
    uint32_t *a = allocate(out_bytes), *b = allocate(out_bytes);
    memset(a, 0xa5, out_bytes);
    CudaBuf *lb = upload(logits, in_bytes), *oa = upload(a, out_bytes), *ob = upload(a, out_bytes);
    const TopkPush pa = {E, k};
    const TopkBatchPush pb = {E, k, T};
    run(block, T, 1, 64, (CudaBuf *[]){lb, oa}, 2, &pa, sizeof pa);
    run(wave, (T + 7u) / 8u, 1, 256, (CudaBuf *[]){lb, ob}, 2, &pb, sizeof pb);
    download(oa, a, out_bytes);
    download(ob, b, out_bytes);
    char what[96];
    snprintf(what, sizeof what, "softmax_topk_batched_wave E=%u k=%u T=%u kind %u", E, k, T, kind);
    same_bytes(what, a, b, out_bytes);
    printf("PASS %s\n", what);
    cases++;
    cuda_free_buffer(lb); cuda_free_buffer(oa); cuda_free_buffer(ob);
    free(logits); free(a); free(b);
}

static void combine(unsigned N, unsigned n_used, unsigned T) {
    static CudaPipe *acc, *gated, *fused;
    if (!acc) {
        acc = pipeline("moe_weighted_acc_batched");
        gated = pipeline("sigmoid_scale_acc_batched");
        fused = pipeline("moe_combine_shared_batched");
    }
    const unsigned rs = 2u * n_used;
    const size_t a_bytes = (size_t)T * N * 4, b_bytes = (size_t)T * n_used * N * 4, r_bytes = (size_t)T * rs * 4;
    float *a = allocate(a_bytes), *b = allocate(b_bytes), *s = allocate(a_bytes), *c = allocate((size_t)T * 4);
    uint32_t *routing = allocate(r_bytes);
    for (size_t i = 0; i < (size_t)T * N; i++) { a[i] = random_value() * 4.0f; s[i] = random_value(); }
    for (size_t i = 0; i < (size_t)T * n_used * N; i++) b[i] = random_value() * 2.0f;
    for (unsigned t = 0; t < T; t++) {
        c[t] = random_value() * 6.0f;
        for (unsigned j = 0; j < n_used; j++) {
            const float w = (float)(next() & 0xffff) / 65536.0f;
            routing[t * rs + j] = next() & 255u;
            memcpy(&routing[t * rs + n_used + j], &w, 4);
        }
    }
    CudaBuf *ha = upload(a, a_bytes), *hb = upload(a, a_bytes), *bb = upload(b, b_bytes), *sb = upload(s, a_bytes);
    CudaBuf *cb = upload(c, (size_t)T * 4), *rb = upload(routing, r_bytes);
    const AccPush routed = {N, n_used, N, N, n_used * N, rs}, shared = {N, n_used, N, N, N, rs};
    const CombinePush both = {N, n_used, N, N, n_used * N, rs, N};
    run(acc, (N + 63u) / 64u, T, 64, (CudaBuf *[]){ha, bb, rb}, 3, &routed, sizeof routed);
    run(gated, (N + 63u) / 64u, T, 64, (CudaBuf *[]){ha, sb, cb}, 3, &shared, sizeof shared);
    run(fused, (N + 255u) / 256u, T, 64, (CudaBuf *[]){hb, bb, rb, sb, cb}, 5, &both, sizeof both);
    float *x = allocate(a_bytes), *y = allocate(a_bytes);
    download(ha, x, a_bytes);
    download(hb, y, a_bytes);
    char what[96];
    snprintf(what, sizeof what, "moe_combine_shared_batched N=%u n_used=%u T=%u", N, n_used, T);
    same_bytes(what, x, y, a_bytes);
    printf("PASS %s\n", what);
    cases++;
    cuda_free_buffer(ha); cuda_free_buffer(hb); cuda_free_buffer(bb); cuda_free_buffer(sb);
    cuda_free_buffer(cb); cuda_free_buffer(rb);
    free(a); free(b); free(s); free(c); free(routing); free(x); free(y);
}

int main(void) {
    src = source();
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    const unsigned shapes[][2] = {{256, 8}, {200, 6}, {64, 4}, {40, 8}, {6, 8}};
    for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; i++)
        for (unsigned kind = 0; kind < 3; kind++) topk(shapes[i][0], shapes[i][1], kind == 0 ? 2049u : 61u, kind);
    combine(2048, 8, 37);
    combine(2048, 8, 1);
    combine(128, 4, 300);
    printf("PASS %u prefill twin cases; every output matches the launches it replaces byte for byte\n", cases);
    return 0;
}
