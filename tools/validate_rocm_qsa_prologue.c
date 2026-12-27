// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-prologue-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qsa_prologue.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qsa-prologue
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qsa-prologue /tmp/zinc-prologue-reference.cu
//
// Qwen4 decode's QSA indexer prologue past the budget in two launches
// (dmmv_bf16_pair: the K and Q projections; qwen4_qsa_q_store: the query
// heads' norm and RoPE beside the key's store), then the pool, against the
// reference's five: dmmv_bf16 (K), qwen4_qsa_store_keys, qwen4_qsa_pool
// (when the key completes a block), dmmv_bf16 (Q) and qwen4_qsa_q. Every
// word of the projected key, the queries, the raw key cache and the pooled
// cache must match. 1, 2 and 4 indexer heads; positions that complete a
// block and positions that do not.
//
// This tree moves dmmv_bf16's and qwen4_qsa_store_keys's bodies into helpers,
// and every BF16 projection takes dmmv_bf16, so both also run against the
// reference's on their own: dmmv_bf16 over several tokens, with weight,
// input and output offsets, accumulating and not, aligned and unaligned;
// the store over several tokens. check_wrap runs this tree's store, query and
// store, and pool launches over a ring of raw key rows shorter than the
// context (Qsa.ring) and expects the full table's keys and pooled blocks.
// Then it times the prologue both ways, on this tree's kernels.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { DmmvPush a, b; } PairPush;
// ring: raw key rows (Qsa.ring). Except in check_wrap, every position keeps
// its own row.
typedef struct { unsigned dim, base, T, g0, kpool, rope_half; float eps; unsigned ring, shift; } KeyPush;
typedef struct { unsigned dim, base, rope_half; float eps; } QPush;
typedef struct { QPush q; KeyPush key; unsigned heads; } QStorePush;
enum { DIM = 128, KPOOL = 4, ROPE_HALF = 32, N = 2048, CTX = 4096 };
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
static uint64_t g_rng = 0xda3e39cb94b95bdbull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static void fill_f32(float *x, size_t n, float scale) { for (size_t i = 0; i < n; i++) x[i] = scale * normal(); }
// BF16 of N(0, 0.03), the size of a projection's weights.
static void fill_bf16(uint16_t *w, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const float f = 0.03f * normal();
        uint32_t u;
        memcpy(&u, &f, 4);
        w[i] = (uint16_t)(u >> 16);
    }
}
// Finite F16 of either sign, magnitudes 2^-6 to 2^1.
static void fill_f16(uint16_t *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = (uint16_t)(((rnd() & 1u) << 15) | ((9u + rnd() % 8u) << 10) | (rnd() & 0x3ffu));
}

typedef struct { CudaCtx *ctx; CudaPipe *bf16, *store, *pool, *q, *pair, *q_store; } Side;
static CudaPipe *pipe(CudaCtx *ctx, const char *src, const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) { fprintf(stderr, "compile %s\n", name); fail("compile"); }
    return p;
}
static Side side(const char *src, int fused) {
    Side s;
    memset(&s, 0, sizeof s);
    s.ctx = cuda_init(0);
    if (!s.ctx) fail("GPU init");
    s.bf16 = pipe(s.ctx, src, "dmmv_bf16");
    s.store = pipe(s.ctx, src, "qwen4_qsa_store_keys");
    s.pool = pipe(s.ctx, src, "qwen4_qsa_pool");
    s.q = pipe(s.ctx, src, "qwen4_qsa_q");
    if (fused) {
        s.pair = pipe(s.ctx, src, "dmmv_bf16_pair");
        s.q_store = pipe(s.ctx, src, "qwen4_qsa_q_store");
    }
    return s;
}

static unsigned g_cases;
static void compare(const char *what, const void *x, const void *y, size_t bytes, const char *label) {
    const uint32_t *a = x, *b = y;
    for (size_t i = 0; i < bytes / 4; i++)
        if (a[i] != b[i]) {
            fprintf(stderr, "FAIL [%s] %s differs at word %zu: %08x against %08x\n", label, what, i, a[i], b[i]);
            exit(1);
        }
}

// ---- the prologue ----
enum { B_X, B_WK, B_WQ, B_K, B_Q, B_RAW, B_POOLED, B_KN, B_QN, B_FREQ, NBUF };
static const char *const g_names[NBUF] = {"input", "K weights", "Q weights", "projected key", "queries", "raw keys", "pooled keys",
                                          "key norm", "query norm", "inv_freq"};
typedef struct { void *h[NBUF]; size_t bytes[NBUF]; } Host;
typedef struct { CudaBuf *b[NBUF]; } Dev;
static void make_host(Host *h, unsigned heads) {
    h->bytes[B_X] = N * 4;
    h->bytes[B_WK] = (size_t)DIM * N * 2;
    h->bytes[B_WQ] = (size_t)heads * DIM * N * 2;
    h->bytes[B_K] = DIM * 4;
    h->bytes[B_Q] = (size_t)heads * DIM * 4;
    h->bytes[B_RAW] = (size_t)CTX * DIM * 2;
    h->bytes[B_POOLED] = (size_t)CTX / KPOOL * DIM * 2;
    h->bytes[B_KN] = h->bytes[B_QN] = DIM * 4;
    h->bytes[B_FREQ] = ROPE_HALF * 4;
    for (int i = 0; i < NBUF; i++) h->h[i] = host(h->bytes[i]);
    fill_f32(h->h[B_X], N, 1.0f);
    fill_bf16(h->h[B_WK], (size_t)DIM * N);
    fill_bf16(h->h[B_WQ], (size_t)heads * DIM * N);
    memset(h->h[B_K], 0xa5, h->bytes[B_K]);
    memset(h->h[B_Q], 0x5a, h->bytes[B_Q]);
    fill_f16(h->h[B_RAW], h->bytes[B_RAW] / 2);
    fill_f16(h->h[B_POOLED], h->bytes[B_POOLED] / 2);
    float *kn = h->h[B_KN], *qn = h->h[B_QN], *fr = h->h[B_FREQ];
    for (unsigned i = 0; i < DIM; i++) { kn[i] = 1.0f + 0.2f * normal(); qn[i] = 1.0f + 0.2f * normal(); }
    for (unsigned i = 0; i < ROPE_HALF; i++) fr[i] = powf(10000000.0f, -(float)i / ROPE_HALF);
}
static Dev upload(Side *sd, const Host *h) {
    Dev d;
    for (int i = 0; i < NBUF; i++) {
        d.b[i] = cuda_create_buffer(sd->ctx, h->bytes[i]);
        if (!d.b[i]) fail("device allocation");
        cuda_upload(sd->ctx, d.b[i], h->h[i], h->bytes[i]);
    }
    return d;
}
static void release(Dev *d) { for (int i = 0; i < NBUF; i++) cuda_free_buffer(d->b[i]); }
static KeyPush key_push(unsigned pos) { KeyPush p = {DIM, pos, 1, pos / KPOOL, KPOOL, ROPE_HALF, EPS, 0xFFFFFFFFu, 0}; return p; }

static void record_five(CudaCmd *cmd, Side *sd, Dev *d, unsigned heads, unsigned pos) {
    const uint32_t b256[3] = {256, 1, 1}, bdim[3] = {DIM, 1, 1}, one[3] = {1, 1, 1};
    const DmmvPush pk = {DIM, N, 0, 0, 0, 0}, pq = {heads * DIM, N, 0, 0, 0, 0};
    const uint32_t gk[3] = {DIM, 1, 1}, gq[3] = {heads * DIM, 1, 1}, gh[3] = {heads, 1, 1};
    CudaBuf *a0[] = {d->b[B_WK], d->b[B_X], d->b[B_K]};
    cuda_dispatch(cmd, sd->bf16, gk, b256, a0, 3, &pk, sizeof pk, 0);
    const KeyPush kp = key_push(pos);
    CudaBuf *a1[] = {d->b[B_K], d->b[B_RAW]};
    cuda_dispatch(cmd, sd->store, one, bdim, a1, 2, &kp, sizeof kp, 0);
    if ((pos + 1) % KPOOL == 0) {
        CudaBuf *a2[] = {d->b[B_RAW], d->b[B_POOLED], d->b[B_KN], d->b[B_FREQ]};
        cuda_dispatch(cmd, sd->pool, one, bdim, a2, 4, &kp, sizeof kp, 0);
    }
    CudaBuf *a3[] = {d->b[B_WQ], d->b[B_X], d->b[B_Q]};
    cuda_dispatch(cmd, sd->bf16, gq, b256, a3, 3, &pq, sizeof pq, 0);
    const QPush qp = {DIM, pos, ROPE_HALF, EPS};
    CudaBuf *a4[] = {d->b[B_Q], d->b[B_QN], d->b[B_FREQ]};
    cuda_dispatch(cmd, sd->q, gh, bdim, a4, 3, &qp, sizeof qp, 0);
}
static void record_fused(CudaCmd *cmd, Side *sd, Dev *d, unsigned heads, unsigned pos) {
    const uint32_t b256[3] = {256, 1, 1}, bdim[3] = {DIM, 1, 1}, one[3] = {1, 1, 1};
    const PairPush pp = {{DIM, N, 0, 0, 0, 0}, {heads * DIM, N, 0, 0, 0, 0}};
    const uint32_t gp[3] = {DIM + heads * DIM, 1, 1}, gs[3] = {heads + 1, 1, 1};
    CudaBuf *a0[] = {d->b[B_WK], d->b[B_WQ], d->b[B_X], d->b[B_K], d->b[B_Q]};
    cuda_dispatch(cmd, sd->pair, gp, b256, a0, 5, &pp, sizeof pp, 0);
    QStorePush qs;
    memset(&qs, 0, sizeof qs);
    qs.q.dim = DIM; qs.q.base = pos; qs.q.rope_half = ROPE_HALF; qs.q.eps = EPS;
    qs.key = key_push(pos);
    qs.heads = heads;
    CudaBuf *a1[] = {d->b[B_Q], d->b[B_QN], d->b[B_FREQ], d->b[B_K], d->b[B_RAW]};
    cuda_dispatch(cmd, sd->q_store, gs, bdim, a1, 5, &qs, sizeof qs, 0);
    if ((pos + 1) % KPOOL == 0) {
        const KeyPush kp = key_push(pos);
        CudaBuf *a2[] = {d->b[B_RAW], d->b[B_POOLED], d->b[B_KN], d->b[B_FREQ]};
        cuda_dispatch(cmd, sd->pool, one, bdim, a2, 4, &kp, sizeof kp, 0);
    }
}
static void check_prologue(Side *ref, Side *cur, unsigned heads, unsigned pos) {
    Host h;
    make_host(&h, heads);
    Dev d0 = upload(ref, &h), d1 = upload(cur, &h), d2 = upload(cur, &h);
    CudaCmd *cmd = cuda_begin_command(ref->ctx);
    record_five(cmd, ref, &d0, heads, pos);
    cuda_commit_and_wait(cmd);
    cmd = cuda_begin_command(cur->ctx);
    record_five(cmd, cur, &d1, heads, pos);
    record_fused(cmd, cur, &d2, heads, pos);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
    char label[64];
    snprintf(label, sizeof label, "prologue, %u heads, position %u", heads, pos);
    for (int i = 0; i < NBUF; i++) {
        void *a = host(h.bytes[i]), *b = host(h.bytes[i]), *c = host(h.bytes[i]);
        cuda_download(ref->ctx, d0.b[i], a, h.bytes[i]);
        cuda_download(cur->ctx, d1.b[i], b, h.bytes[i]);
        cuda_download(cur->ctx, d2.b[i], c, h.bytes[i]);
        char what[96];
        snprintf(what, sizeof what, "%s (this tree's five launches)", g_names[i]);
        compare(what, a, b, h.bytes[i], label);
        snprintf(what, sizeof what, "%s (two launches and the pool)", g_names[i]);
        compare(what, a, c, h.bytes[i], label);
        if (i == B_RAW && !memcmp(a, h.h[i], h.bytes[i])) fail("no key was stored");
        if (i == B_POOLED && ((pos + 1) % KPOOL == 0) == !memcmp(a, h.h[i], h.bytes[i])) fail("the pool did not run as expected");
        free(a); free(b); free(c);
    }
    release(&d0); release(&d1); release(&d2);
    for (int i = 0; i < NBUF; i++) free(h.h[i]);
    g_cases++;
}

// ---- dmmv_bf16 and the store on their own ----
static void check_bf16(Side *ref, Side *cur, unsigned M, unsigned K, unsigned T, unsigned a_off, unsigned x_off, unsigned y_off, unsigned acc) {
    const size_t wb = (size_t)a_off + (size_t)M * K * 2, xb = (size_t)x_off + (size_t)T * K * 4, yb = (size_t)y_off + (size_t)T * M * 4 + 256;
    uint16_t *w = host(wb);
    float *x = host(xb), *y = host(yb);
    fill_bf16(w, wb / 2);
    fill_f32(x, xb / 4, 1.0f);
    fill_f32(y, yb / 4, 1.0f);
    const DmmvPush p = {M, K, a_off, x_off, y_off, acc};
    const uint32_t g[3] = {M, T, 1}, b256[3] = {256, 1, 1};
    void *out[2];
    Side *sides[2] = {ref, cur};
    for (int s = 0; s < 2; s++) {
        CudaBuf *dw = cuda_create_buffer(sides[s]->ctx, wb), *dx = cuda_create_buffer(sides[s]->ctx, xb), *dy = cuda_create_buffer(sides[s]->ctx, yb);
        if (!dw || !dx || !dy) fail("device allocation");
        cuda_upload(sides[s]->ctx, dw, w, wb);
        cuda_upload(sides[s]->ctx, dx, x, xb);
        cuda_upload(sides[s]->ctx, dy, y, yb);
        CudaCmd *cmd = cuda_begin_command(sides[s]->ctx);
        CudaBuf *a[] = {dw, dx, dy};
        cuda_dispatch(cmd, sides[s]->bf16, g, b256, a, 3, &p, sizeof p, 0);
        cuda_commit_and_wait(cmd);
        if (*cuda_last_error()) fail("dmmv_bf16 launch");
        out[s] = host(yb);
        cuda_download(sides[s]->ctx, dy, out[s], yb);
        cuda_free_buffer(dw); cuda_free_buffer(dx); cuda_free_buffer(dy);
    }
    char label[96];
    snprintf(label, sizeof label, "dmmv_bf16 M=%u K=%u T=%u offsets %u/%u/%u acc %u", M, K, T, a_off, x_off, y_off, acc);
    compare("output", out[0], out[1], yb, label);
    if (!memcmp(out[1], y, yb)) fail("dmmv_bf16 wrote nothing");
    free(out[0]); free(out[1]); free(w); free(x); free(y);
    g_cases++;
}
static void check_store(Side *ref, Side *cur, unsigned T, unsigned base) {
    const size_t kb = (size_t)T * DIM * 4, rb = (size_t)CTX * DIM * 2;
    float *k = host(kb);
    uint16_t *raw = host(rb);
    fill_f32(k, kb / 4, 1.0f);
    fill_f16(raw, rb / 2);
    const KeyPush p = {DIM, base, T, base / KPOOL, KPOOL, ROPE_HALF, EPS, 0xFFFFFFFFu, 0};
    const uint32_t g[3] = {T, 1, 1}, bdim[3] = {DIM, 1, 1};
    void *out[2];
    Side *sides[2] = {ref, cur};
    for (int s = 0; s < 2; s++) {
        CudaBuf *dk = cuda_create_buffer(sides[s]->ctx, kb), *dr = cuda_create_buffer(sides[s]->ctx, rb);
        if (!dk || !dr) fail("device allocation");
        cuda_upload(sides[s]->ctx, dk, k, kb);
        cuda_upload(sides[s]->ctx, dr, raw, rb);
        CudaCmd *cmd = cuda_begin_command(sides[s]->ctx);
        CudaBuf *a[] = {dk, dr};
        cuda_dispatch(cmd, sides[s]->store, g, bdim, a, 2, &p, sizeof p, 0);
        cuda_commit_and_wait(cmd);
        if (*cuda_last_error()) fail("store launch");
        out[s] = host(rb);
        cuda_download(sides[s]->ctx, dr, out[s], rb);
        cuda_free_buffer(dk); cuda_free_buffer(dr);
    }
    char label[64];
    snprintf(label, sizeof label, "store T=%u at %u", T, base);
    compare("raw keys", out[0], out[1], rb, label);
    free(out[0]); free(out[1]); free(k); free(raw);
    g_cases++;
}

// Tokens base .. base + T - 1 stored and the blocks they complete pooled, over
// `ring` raw key rows (position p at row p % ring) and over a row for every
// position: the pooled keys, and the last rows' raw keys, must match word for
// word. With `fused` (one token) the key is stored by qwen4_qsa_q_store.
static void check_wrap(Side *cur, unsigned T, unsigned base, unsigned ring, int fused) {
    enum { HEADS = 4 };
    const unsigned end = base + T, blocks = end / KPOOL - base / KPOOL;
    if (T + KPOOL > ring || end <= ring || end > CTX || ring % KPOOL || (fused && T != 1)) fail("bad check_wrap case");
    Host h;
    make_host(&h, HEADS);
    const size_t kb = (size_t)T * DIM * 4, row = DIM * 2;
    float *k = host(kb);
    fill_f32(k, kb / 4, 1.0f);
    uint8_t *flat = h.h[B_RAW], *wrapped = host((size_t)ring * row);
    // What storing 0 .. base - 1 leaves in the ring: the last rows win.
    for (unsigned p = 0; p < base; p++) memcpy(wrapped + (size_t)(p % ring) * row, flat + (size_t)p * row, row);
    void *raw[2], *pooled[2];
    for (int s = 0; s < 2; s++) {
        const unsigned rows = s ? ring : CTX;
        Dev d = upload(cur, &h);
        CudaBuf *dk = cuda_create_buffer(cur->ctx, kb), *dr = cuda_create_buffer(cur->ctx, (size_t)rows * row);
        if (!dk || !dr) fail("device allocation");
        cuda_upload(cur->ctx, dk, k, kb);
        cuda_upload(cur->ctx, dr, s ? wrapped : flat, (size_t)rows * row);
        const KeyPush kp = {DIM, base, T, base / KPOOL, KPOOL, ROPE_HALF, EPS, rows, 0};
        const uint32_t bdim[3] = {DIM, 1, 1}, gt[3] = {T, 1, 1}, gb[3] = {blocks, 1, 1}, gs[3] = {HEADS + 1, 1, 1};
        CudaCmd *cmd = cuda_begin_command(cur->ctx);
        if (fused) {
            QStorePush qs;
            memset(&qs, 0, sizeof qs);
            qs.q.dim = DIM; qs.q.base = base; qs.q.rope_half = ROPE_HALF; qs.q.eps = EPS;
            qs.key = kp;
            qs.heads = HEADS;
            CudaBuf *a[] = {d.b[B_Q], d.b[B_QN], d.b[B_FREQ], dk, dr};
            cuda_dispatch(cmd, cur->q_store, gs, bdim, a, 5, &qs, sizeof qs, 0);
        } else {
            CudaBuf *a[] = {dk, dr};
            cuda_dispatch(cmd, cur->store, gt, bdim, a, 2, &kp, sizeof kp, 0);
        }
        if (blocks) {
            CudaBuf *a[] = {dr, d.b[B_POOLED], d.b[B_KN], d.b[B_FREQ]};
            cuda_dispatch(cmd, cur->pool, gb, bdim, a, 4, &kp, sizeof kp, 0);
        }
        cuda_commit_and_wait(cmd);
        if (*cuda_last_error()) fail("wrap launch");
        raw[s] = host((size_t)rows * row);
        pooled[s] = host(h.bytes[B_POOLED]);
        cuda_download(cur->ctx, dr, raw[s], (size_t)rows * row);
        cuda_download(cur->ctx, d.b[B_POOLED], pooled[s], h.bytes[B_POOLED]);
        cuda_free_buffer(dk); cuda_free_buffer(dr);
        release(&d);
    }
    char label[80];
    snprintf(label, sizeof label, "ring of %u, T=%u at %u%s", ring, T, base, fused ? ", with the queries" : "");
    compare("pooled keys", pooled[0], pooled[1], h.bytes[B_POOLED], label);
    if (blocks && !memcmp(pooled[1], h.h[B_POOLED], h.bytes[B_POOLED])) fail("no block was pooled");
    for (unsigned p = end - ring; p < end; p++)
        compare("raw keys", (uint8_t *)raw[0] + (size_t)p * row, (uint8_t *)raw[1] + (size_t)(p % ring) * row, row, label);
    for (int s = 0; s < 2; s++) { free(raw[s]); free(pooled[s]); }
    free(k); free(wrapped);
    for (int i = 0; i < NBUF; i++) free(h.h[i]);
    g_cases++;
}

// Both paths on this tree's kernels, alternating, the best of eight rounds
// each, so clock changes between them do not favour either.
static void time_us(Side *sd, unsigned heads, double *five, double *two) {
    enum { LAYERS = 10, CALLS = 400, ROUNDS = 8 };
    Host h;
    make_host(&h, heads);
    Dev d[LAYERS];
    for (int l = 0; l < LAYERS; l++) d[l] = upload(sd, &h);
    double best[2] = {1e30, 1e30};
    for (int k = 0; k < 2 * ROUNDS + 2; k++) {
        const int fused = k & 1;
        struct timespec t0, t1;
        CudaCmd *cmd = cuda_begin_command(sd->ctx);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (unsigned i = 0; i < CALLS; i++) {
            const unsigned pos = 3000 + i;
            if (fused) record_fused(cmd, sd, &d[i % LAYERS], heads, pos);
            else record_five(cmd, sd, &d[i % LAYERS], heads, pos);
        }
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / CALLS;
        if (k >= 2 && us < best[fused]) best[fused] = us;
    }
    if (*cuda_last_error()) fail("timed launch");
    for (int l = 0; l < LAYERS; l++) release(&d[l]);
    for (int i = 0; i < NBUF; i++) free(h.h[i]);
    *five = best[0];
    *two = best[1];
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side ref = side(original, 0), cur = side(current, 1);

    for (unsigned heads = 1; heads <= 4; heads *= 2)
        for (unsigned pos = 2051; pos < 2051 + 6; pos++) check_prologue(&ref, &cur, heads, pos);
    check_prologue(&ref, &cur, 4, CTX - 1);
    check_prologue(&ref, &cur, 4, 3000);

    // dmmv_bf16: decode's shapes, several tokens, offsets, accumulation, and
    // widths and offsets that take its unaligned loop.
    check_bf16(&ref, &cur, 128, 2048, 1, 0, 0, 0, 0);
    check_bf16(&ref, &cur, 512, 2048, 1, 0, 0, 0, 0);
    check_bf16(&ref, &cur, 2048, 4096, 3, 0, 0, 0, 0);
    check_bf16(&ref, &cur, 300, 2048, 2, 4096, 8192, 1024, 1);
    check_bf16(&ref, &cur, 257, 2050, 3, 0, 0, 0, 1);
    check_bf16(&ref, &cur, 64, 2048, 1, 2, 8, 4, 0);
    check_store(&ref, &cur, 1, 2051);
    check_store(&ref, &cur, 7, 2049);
    check_store(&ref, &cur, 16, 0);
    printf("PASS: %u cases; the fused prologue and this tree's dmmv_bf16, store, pool and query launches match the reference's word for word\n", g_cases);
    g_cases = 0;
    // Chunks that cross the wrap from inside a block and from a block's start,
    // the longest one a ring takes, and single tokens after it.
    check_wrap(&cur, 23, 3 * 64 - 5, 64, 0);
    check_wrap(&cur, 32, 5 * 64 - 16, 64, 0);
    check_wrap(&cur, 60, 7 * 64 - 30, 64, 0);
    check_wrap(&cur, 2048, 2048, 2052, 0);
    for (unsigned pos = 1024 - 2; pos < 1024 + 6; pos++) check_wrap(&cur, 1, pos, 512, 1);
    printf("PASS: %u cases; raw keys kept in a wrapping ring store and pool as the full table does, word for word\n", g_cases);

    printf("\nmicroseconds per attention layer, a decode token past the budget (2,048 inputs, 128-wide keys):\n");
    printf("heads  five launches -> two and the pool\n");
    for (unsigned heads = 1; heads <= 4; heads *= 2) {
        double five, two;
        time_us(&cur, heads, &five, &two);
        printf("%5u  %8.2f -> %8.2f  (%.2fx)\n", heads, five, two, five / two);
    }
    return 0;
}
