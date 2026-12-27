// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-frontend-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_attn_frontend_q8.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-attn-frontend-q8
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-attn-frontend-q8 /tmp/zinc-frontend-reference.cu
//
// Runs the reference source's attention front-end for the Q8 cache and this
// tree's qwen_norm_rope_qkv_q8 on the same inputs. For one token (decode) the
// reference is deinterleave_qgate, rms_norm on Q and K, rope on Q and K and
// kv_cache_write_q8; for T tokens (verify) deinterleave_qgate_batched,
// rms_norm, rope_batched and kv_cache_write_batched_q8. Every word of Q, the
// gate, K (normed and rotated in place), V and both whole Q8 caches, guard
// bytes included, must match. Shapes: Qwen4's (head_dim 256, 16 heads, 2 KV
// heads, rope_dim 64) and others with full and partial rotation, 3 to 8
// quantizer groups per head, at positions from 0 to the end of a 256K window,
// with verify rows that cross from one 32-position span into the next.
// Then it times both for Qwen4's shape.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned N; float eps; } RmsPush;
typedef struct { unsigned stride, rope_dim, n_heads, position, freq_base_bits, attn_scale_bits; } RopePush;
typedef struct { unsigned stride, rope_dim, n_heads, base_position, freq_base_bits, attn_scale_bits; } RopeBatchPush;
typedef struct { unsigned head_dim, n_head; } DeintPush;
typedef struct { unsigned head_dim, n_head, T; } DeintBatchPush;
typedef struct { unsigned kv_dim, dst_offset; } KvWritePush;
typedef struct { unsigned kv_dim, dst_base, T; } KvWriteBatchPush;
typedef struct { unsigned head_dim; float eps; unsigned rope_dim, n_head, n_kv_head, position, shift; } FusedPush;
enum { Q8_BLOCK = 36 }; // ZincKvQ8: float scale, 32 signed bytes
static const float EPS = 1e-6f;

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
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, data, bytes);
    return b;
}
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

typedef struct {
    CudaCtx *ctx;
    CudaPipe *deint, *deint_b, *rms, *rope, *rope_b, *kvw, *kvw_b, *fused;
} Side;

typedef struct { unsigned hd, n_head, n_kv, rope_dim; } Shape;

// Inputs of one case, and the buffers a side runs on.
typedef struct {
    Shape s;
    unsigned pos, T;
    size_t qfull_n, q_n, kv_n, cache_bytes;
    float *qfull, *k, *v, *wq, *wk, *inv_freq;
    unsigned char *cache_init;
} Case;

typedef struct { CudaBuf *qfull, *k, *v, *wq, *wk, *inv, *q, *gate, *kc, *vc; } Bufs;

static Bufs upload(Side *sd, const Case *c) {
    Bufs b;
    float *zero = host(c->q_n * 4);
    for (size_t i = 0; i < c->q_n; i++) zero[i] = -1.0f; // overwritten by every path
    b.qfull = buffer(sd->ctx, c->qfull, c->qfull_n * 4);
    b.k = buffer(sd->ctx, c->k, c->kv_n * 4);
    b.v = buffer(sd->ctx, c->v, c->kv_n * 4);
    b.wq = buffer(sd->ctx, c->wq, (size_t)c->s.hd * 4);
    b.wk = buffer(sd->ctx, c->wk, (size_t)c->s.hd * 4);
    b.inv = buffer(sd->ctx, c->inv_freq, (size_t)c->s.hd * 4);
    b.q = buffer(sd->ctx, zero, c->q_n * 4);
    b.gate = buffer(sd->ctx, zero, c->q_n * 4);
    b.kc = buffer(sd->ctx, c->cache_init, c->cache_bytes);
    b.vc = buffer(sd->ctx, c->cache_init, c->cache_bytes);
    free(zero);
    return b;
}
static void release(Bufs *b) {
    CudaBuf *all[] = {b->qfull, b->k, b->v, b->wq, b->wk, b->inv, b->q, b->gate, b->kc, b->vc};
    for (unsigned i = 0; i < 10; i++) cuda_free_buffer(all[i]);
}

static unsigned cdiv(unsigned a, unsigned b) { return (a + b - 1) / b; }

// The reference's six launches: decode's for one token, verify's for more.
static void record_reference(CudaCmd *cmd, Side *sd, Bufs *b, const Case *c) {
    const Shape s = c->s;
    const unsigned q_dim = s.n_head * s.hd, kv_dim = s.n_kv * s.hd, T = c->T;
    const RmsPush rms = {s.hd, EPS};
    unsigned b256[] = {256, 1, 1}, b64[] = {64, 1, 1};
    if (T == 1) {
        DeintPush dp = {s.hd, s.n_head};
        unsigned g0[] = {cdiv(q_dim, 256), 1, 1};
        CudaBuf *a0[] = {b->qfull, b->q, b->gate};
        cuda_dispatch(cmd, sd->deint, g0, b256, a0, 3, &dp, sizeof dp, 0);
        unsigned g1[] = {s.n_head, 1, 1}, g2[] = {s.n_kv, 1, 1};
        CudaBuf *a1[] = {b->q, b->wq, b->q}, *a2[] = {b->k, b->wk, b->k};
        cuda_dispatch(cmd, sd->rms, g1, b256, a1, 3, &rms, sizeof rms, 0);
        cuda_dispatch(cmd, sd->rms, g2, b256, a2, 3, &rms, sizeof rms, 0);
        RopePush rq = {s.hd, s.rope_dim, s.n_head, c->pos, 0, 0}, rk = {s.hd, s.rope_dim, s.n_kv, c->pos, 0, 0};
        CudaBuf *a3[] = {b->q, b->q, b->inv}, *a4[] = {b->k, b->k, b->inv};
        cuda_dispatch(cmd, sd->rope, g1, b256, a3, 3, &rq, sizeof rq, 0);
        cuda_dispatch(cmd, sd->rope, g2, b256, a4, 3, &rk, sizeof rk, 0);
        KvWritePush kw = {kv_dim, c->pos * kv_dim};
        unsigned g5[] = {cdiv(kv_dim, 64), 1, 1};
        CudaBuf *a5[] = {b->k, b->kc, b->v, b->vc};
        cuda_dispatch(cmd, sd->kvw, g5, b64, a5, 4, &kw, sizeof kw, 0);
    } else {
        DeintBatchPush dp = {s.hd, s.n_head, T};
        unsigned g0[] = {cdiv(q_dim, 256), T, 1};
        CudaBuf *a0[] = {b->qfull, b->q, b->gate};
        cuda_dispatch(cmd, sd->deint_b, g0, b256, a0, 3, &dp, sizeof dp, 0);
        unsigned g1[] = {s.n_head * T, 1, 1}, g2[] = {s.n_kv * T, 1, 1};
        CudaBuf *a1[] = {b->q, b->wq, b->q}, *a2[] = {b->k, b->wk, b->k};
        cuda_dispatch(cmd, sd->rms, g1, b256, a1, 3, &rms, sizeof rms, 0);
        cuda_dispatch(cmd, sd->rms, g2, b256, a2, 3, &rms, sizeof rms, 0);
        RopeBatchPush rq = {s.hd, s.rope_dim, s.n_head, c->pos, 0, 0}, rk = {s.hd, s.rope_dim, s.n_kv, c->pos, 0, 0};
        unsigned g3[] = {s.n_head, T, 1}, g4[] = {s.n_kv, T, 1};
        CudaBuf *a3[] = {b->q, b->q, b->inv}, *a4[] = {b->k, b->k, b->inv};
        cuda_dispatch(cmd, sd->rope_b, g3, b256, a3, 3, &rq, sizeof rq, 0);
        cuda_dispatch(cmd, sd->rope_b, g4, b256, a4, 3, &rk, sizeof rk, 0);
        KvWriteBatchPush kw = {kv_dim, c->pos, T};
        unsigned g5[] = {cdiv(kv_dim, 64), T, 1};
        CudaBuf *a5[] = {b->k, b->kc, b->v, b->vc};
        cuda_dispatch(cmd, sd->kvw_b, g5, b64, a5, 4, &kw, sizeof kw, 0);
    }
}

static void record_fused(CudaCmd *cmd, Side *sd, Bufs *b, const Case *c) {
    const Shape s = c->s;
    FusedPush p = {s.hd, EPS, s.rope_dim, s.n_head, s.n_kv, c->pos, 0};
    unsigned g[] = {s.n_head + 2 * s.n_kv, c->T, 1}, blk[] = {256, 1, 1};
    CudaBuf *a[] = {b->qfull, b->k, b->v, b->wq, b->wk, b->inv, b->q, b->gate, b->kc, b->vc};
    cuda_dispatch(cmd, sd->fused, g, blk, a, 10, &p, sizeof p, s.hd * 4);
}

static void make_case(Case *c, Shape s, unsigned pos, unsigned T) {
    c->s = s; c->pos = pos; c->T = T;
    const unsigned q_dim = s.n_head * s.hd, kv_dim = s.n_kv * s.hd;
    c->qfull_n = (size_t)T * 2 * q_dim; c->q_n = (size_t)T * q_dim; c->kv_n = (size_t)T * kv_dim;
    // The cache holds every position up to the last row's, plus one guard row.
    c->cache_bytes = (size_t)(pos + T + 1) * (kv_dim / 32) * Q8_BLOCK;
    c->qfull = host(c->qfull_n * 4); c->k = host(c->kv_n * 4); c->v = host(c->kv_n * 4);
    c->wq = host((size_t)s.hd * 4); c->wk = host((size_t)s.hd * 4); c->inv_freq = host((size_t)s.hd * 4);
    for (size_t i = 0; i < c->qfull_n; i++) c->qfull[i] = 3.0f * normal();
    for (size_t i = 0; i < c->kv_n; i++) { c->k[i] = 3.0f * normal(); c->v[i] = 2.0f * normal(); }
    // A V group of zeros (the quantizer's zero-scale path) and one of equal values.
    if (c->kv_n >= 64) for (unsigned i = 0; i < 32; i++) { c->v[i] = 0.0f; c->v[32 + i] = 1.5f; }
    for (unsigned i = 0; i < s.hd; i++) {
        c->wq[i] = 1.0f + 0.1f * normal(); c->wk[i] = 1.0f + 0.1f * normal();
        c->inv_freq[i] = i < s.rope_dim / 2 ? 1.0f / powf(10000000.0f, (float)(2 * i) / (float)s.rope_dim) : 0.0f;
    }
    c->cache_init = host(c->cache_bytes);
    memset(c->cache_init, 0xA5, c->cache_bytes);
}
static void free_case(Case *c) {
    free(c->qfull); free(c->k); free(c->v); free(c->wq); free(c->wk); free(c->inv_freq); free(c->cache_init);
}

static unsigned g_cases;
static void compare(const char *what, const void *a, const void *b, size_t bytes, const Case *c) {
    if (!memcmp(a, b, bytes)) return;
    size_t i = 0;
    while (((const unsigned char *)a)[i] == ((const unsigned char *)b)[i]) i++;
    fprintf(stderr, "hd=%u heads=%u kv=%u rope=%u pos=%u T=%u: %s differs at byte %zu\n",
            c->s.hd, c->s.n_head, c->s.n_kv, c->s.rope_dim, c->pos, c->T, what, i);
    fail("qwen_norm_rope_qkv_q8 differs from the separate launches");
}

static void check(Side *ref, Side *cur, Shape s, unsigned pos, unsigned T) {
    Case c;
    make_case(&c, s, pos, T);
    Bufs a = upload(ref, &c), b = upload(cur, &c);
    CudaCmd *cmd = cuda_begin_command(ref->ctx);
    record_reference(cmd, ref, &a, &c);
    cuda_commit_and_wait(cmd);
    cmd = cuda_begin_command(cur->ctx);
    record_fused(cmd, cur, &b, &c);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
    struct { const char *name; CudaBuf *x, *y; size_t bytes; } outs[] = {
        {"Q", a.q, b.q, c.q_n * 4}, {"gate", a.gate, b.gate, c.q_n * 4},
        {"K", a.k, b.k, c.kv_n * 4}, {"V", a.v, b.v, c.kv_n * 4},
        {"K cache", a.kc, b.kc, c.cache_bytes}, {"V cache", a.vc, b.vc, c.cache_bytes},
    };
    for (unsigned i = 0; i < 6; i++) {
        unsigned char *x = host(outs[i].bytes), *y = host(outs[i].bytes);
        cuda_download(ref->ctx, outs[i].x, x, outs[i].bytes);
        cuda_download(cur->ctx, outs[i].y, y, outs[i].bytes);
        compare(outs[i].name, x, y, outs[i].bytes, &c);
        if (i >= 4) {
            // Sanity: the rows' blocks were written, and the guard row was not.
            const size_t row = (size_t)(s.n_kv * s.hd / 32) * Q8_BLOCK;
            const unsigned char *last = x + (size_t)(pos + T - 1) * row, *guard_row = x + (size_t)(pos + T) * row;
            size_t changed = 0;
            for (size_t j = 0; j < row; j++) changed += last[j] != 0xA5;
            if (!changed) fail("the reference left the last row's cache blocks unwritten");
            for (size_t j = 0; j < row; j++) if (guard_row[j] != 0xA5) fail("a cache block past the rows was written");
        }
        free(x); free(y);
    }
    release(&a); release(&b);
    free_case(&c);
    g_cases++;
}

static double time_us(Side *sd, Shape s, unsigned pos, unsigned T, int fused) {
    Case c;
    make_case(&c, s, pos, T);
    Bufs b = upload(sd, &c);
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        CudaCmd *cmd = cuda_begin_command(sd->ctx);
        for (int i = 0; i < 200; i++) {
            if (fused) record_fused(cmd, sd, &b, &c);
            else record_reference(cmd, sd, &b, &c);
        }
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / 200;
        if (k > 0 && us < best) best = us; // the first of four warms up
    }
    if (*cuda_last_error()) fail("timed launch");
    release(&b);
    free_case(&c);
    return best;
}

static Side side(const char *src) {
    Side s;
    memset(&s, 0, sizeof s);
    s.ctx = cuda_init(0);
    if (!s.ctx) fail("GPU init");
    s.deint = cuda_create_pipeline(s.ctx, src, "deinterleave_qgate", NULL, 0);
    s.deint_b = cuda_create_pipeline(s.ctx, src, "deinterleave_qgate_batched", NULL, 0);
    s.rms = cuda_create_pipeline(s.ctx, src, "rms_norm", NULL, 0);
    s.rope = cuda_create_pipeline(s.ctx, src, "rope", NULL, 0);
    s.rope_b = cuda_create_pipeline(s.ctx, src, "rope_batched", NULL, 0);
    s.kvw = cuda_create_pipeline(s.ctx, src, "kv_cache_write_q8", NULL, 0);
    s.kvw_b = cuda_create_pipeline(s.ctx, src, "kv_cache_write_batched_q8", NULL, 0);
    if (!s.deint || !s.deint_b || !s.rms || !s.rope || !s.rope_b || !s.kvw || !s.kvw_b) fail("compile the separate kernels");
    return s;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side ref = side(original), cur = side(current);
    cur.fused = cuda_create_pipeline(cur.ctx, current, "qwen_norm_rope_qkv_q8", NULL, 0);
    if (!cur.fused) fail("compile qwen_norm_rope_qkv_q8");

    const Shape qwen4 = {256, 16, 2, 64};
    const Shape shapes[] = {
        qwen4,
        {256, 32, 4, 256}, // full rotation, 4 KV heads
        {128, 8, 1, 128},
        {128, 12, 3, 32},
        {96, 6, 2, 48},    // 3 quantizer groups per head
        {64, 4, 4, 64},
    };
    const unsigned positions[] = {0, 1, 31, 4351, 65535, 239133, 262136};
    const unsigned rows[] = {1, 2, 3, 4, 5, 8};
    for (unsigned si = 0; si < sizeof shapes / sizeof shapes[0]; si++)
        for (unsigned pi = 0; pi < sizeof positions / sizeof positions[0]; pi++)
            for (unsigned ti = 0; ti < sizeof rows / sizeof rows[0]; ti++) {
                // The longest windows only for Qwen4's shape, to keep host memory small.
                if (positions[pi] > 65535 && si != 0 && rows[ti] > 2) continue;
                check(&ref, &cur, shapes[si], positions[pi], rows[ti]);
            }
    // Verify rows from positions 30 and 63, crossing into the next 32 positions.
    for (unsigned T = 2; T <= 8; T++) { check(&ref, &cur, qwen4, 30, T); check(&ref, &cur, qwen4, 63, T); }
    printf("PASS: %u cases; Q, gate, K, V and both whole Q8 caches match the separate launches word for word\n", g_cases);

    printf("\nmicroseconds per call, 200 back to back, Qwen4's shape: separate launches -> qwen_norm_rope_qkv_q8\n");
    const unsigned trows[] = {1, 2, 4, 8};
    for (unsigned i = 0; i < 4; i++) {
        const double a = time_us(&ref, qwen4, 239133, trows[i], 0), b = time_us(&cur, qwen4, 239133, trows[i], 1);
        printf("  %u token%s at 239K   %6.1f -> %6.1f  (%.2fx)\n", trows[i], trows[i] > 1 ? "s" : " ", a, b, a / b);
    }
    free(current); free(original);
    return 0;
}
