// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-gate-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_combine_gate.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-combine-gate
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-combine-gate /tmp/zinc-gate-reference.cu
//
// Qwen4 decode's attention gate in the split attention's combine
// (attention_split_combine_gate), against the reference's two launches:
// attention_split_combine, then sigmoid_mul(out, gate) in place at 64
// threads, as decode records them. Every output word must match. Split
// partials of Qwen4's shape (16 heads of 256) over 1 to 256 splits,
// including empty splits; sinks on and off; gates of either sign, zero and
// past sigmoid's saturation.
//
// This tree gives the combine's body a gate argument, so this tree's
// attention_split_combine also runs against the reference's, at decode and
// over verify's rows (row_block_keys set, several rows from row0 > 0). Then
// it times both paths.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset, chunk, splits;
    unsigned row_block_keys, row_max_splits, row0, list_stride;
} SplitPush;
typedef struct { unsigned N; } SigPush;
enum { HD = 256, NH = 16, NKV = 2, LAYERS_SINKS = 4 };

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
static uint64_t g_rng = 0x6a09e667f3bcc909ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

typedef struct { CudaCtx *ctx; CudaPipe *combine, *sig, *gate; } Side;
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
    s.combine = pipe(s.ctx, src, "attention_split_combine");
    s.sig = pipe(s.ctx, src, "sigmoid_mul");
    if (fused) s.gate = pipe(s.ctx, src, "attention_split_combine_gate");
    return s;
}

// Partials of `rows` rows of `splits` splits: per head and split, head_dim
// weighted sums, then the split's max score and sum of weights. Splits
// marked empty keep attention_split's initial max and a zero sum.
static float *make_part(unsigned rows, unsigned splits, unsigned empty_every) {
    const size_t n = (size_t)rows * NH * splits * (HD + 2);
    float *p = host(n * 4);
    for (size_t i = 0; i < (size_t)rows * NH * splits; i++) {
        float *s = p + i * (HD + 2);
        const int empty = empty_every && (i % empty_every) == empty_every - 1;
        for (unsigned j = 0; j < HD; j++) s[j] = empty ? 0.0f : 3.0f * normal();
        s[HD] = empty ? -3.4e38f : 4.0f * normal();
        s[HD + 1] = empty ? 0.0f : 1.0f + 20.0f * (float)rnd() / 4294967296.0f;
    }
    return p;
}
static float *make_gate(unsigned rows) {
    float *g = host((size_t)rows * NH * HD * 4);
    for (size_t i = 0; i < (size_t)rows * NH * HD; i++) {
        const uint32_t pick = rnd() % 64;
        g[i] = pick == 0 ? 0.0f : pick == 1 ? 100.0f : pick == 2 ? -100.0f : pick == 3 ? -0.0f : 3.0f * normal();
    }
    return g;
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

typedef struct { CudaBuf *part, *sinks, *gate, *out; } Dev;
static Dev upload(Side *sd, const float *part, size_t part_bytes, const float *sinks, const float *gate, size_t out_bytes) {
    Dev d;
    d.part = cuda_create_buffer(sd->ctx, part_bytes);
    d.sinks = cuda_create_buffer(sd->ctx, LAYERS_SINKS * NH * 4);
    d.gate = cuda_create_buffer(sd->ctx, out_bytes);
    d.out = cuda_create_buffer(sd->ctx, out_bytes);
    if (!d.part || !d.sinks || !d.gate || !d.out) fail("device allocation");
    cuda_upload(sd->ctx, d.part, part, part_bytes);
    cuda_upload(sd->ctx, d.sinks, sinks, LAYERS_SINKS * NH * 4);
    cuda_upload(sd->ctx, d.gate, gate, out_bytes);
    float *init = host(out_bytes);
    memset(init, 0xa5, out_bytes);
    cuda_upload(sd->ctx, d.out, init, out_bytes);
    free(init);
    return d;
}
static void release(Dev *d) { cuda_free_buffer(d->part); cuda_free_buffer(d->sinks); cuda_free_buffer(d->gate); cuda_free_buffer(d->out); }

static void record_two(CudaCmd *cmd, Side *sd, Dev *d, const SplitPush *p) {
    const uint32_t gc[3] = {NH, 1, 1}, b256[3] = {256, 1, 1}, gs[3] = {NH * HD / 64, 1, 1}, b64[3] = {64, 1, 1};
    CudaBuf *a0[] = {d->part, d->sinks, d->out};
    cuda_dispatch(cmd, sd->combine, gc, b256, a0, 3, p, sizeof *p, 0);
    const SigPush sp = {NH * HD};
    CudaBuf *a1[] = {d->out, d->gate, d->out};
    cuda_dispatch(cmd, sd->sig, gs, b64, a1, 3, &sp, sizeof sp, 0);
}
static void record_one(CudaCmd *cmd, Side *sd, Dev *d, const SplitPush *p) {
    const uint32_t gc[3] = {NH, 1, 1}, b256[3] = {256, 1, 1};
    CudaBuf *a[] = {d->part, d->sinks, d->gate, d->out};
    cuda_dispatch(cmd, sd->gate, gc, b256, a, 4, p, sizeof *p, 0);
}

static void check_gate(Side *ref, Side *cur, unsigned splits, unsigned empty_every, unsigned layer, int sink) {
    float *part = make_part(1, splits, empty_every), *gate = make_gate(1), sinks[LAYERS_SINKS * NH];
    for (unsigned i = 0; i < LAYERS_SINKS * NH; i++) sinks[i] = sink ? normal() : NAN;
    const size_t pb = (size_t)NH * splits * (HD + 2) * 4, ob = (size_t)NH * HD * 4;
    SplitPush p;
    memset(&p, 0, sizeof p);
    p.head_dim = HD; p.n_heads = NH; p.n_kv_heads = NKV; p.seq_len = 2052; p.sink_offset = layer * NH;
    p.splits = splits; p.chunk = (2051 + splits - 1) / splits;
    Dev d0 = upload(ref, part, pb, sinks, gate, ob), d1 = upload(cur, part, pb, sinks, gate, ob), d2 = upload(cur, part, pb, sinks, gate, ob);
    CudaCmd *cmd = cuda_begin_command(ref->ctx);
    record_two(cmd, ref, &d0, &p);
    cuda_commit_and_wait(cmd);
    cmd = cuda_begin_command(cur->ctx);
    record_two(cmd, cur, &d1, &p);
    record_one(cmd, cur, &d2, &p);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
    float *a = host(ob), *b = host(ob), *c = host(ob);
    cuda_download(ref->ctx, d0.out, a, ob);
    cuda_download(cur->ctx, d1.out, b, ob);
    cuda_download(cur->ctx, d2.out, c, ob);
    char label[96];
    snprintf(label, sizeof label, "%u splits, empty every %u, sinks %s", splits, empty_every, sink ? "on" : "off");
    compare("output (this tree's two launches)", a, b, ob, label);
    compare("output (gated combine)", a, c, ob, label);
    unsigned zero = 0;
    for (size_t i = 0; i < ob / 4; i++) zero += a[i] == 0.0f;
    if (zero == ob / 4) fail("every output is zero");
    free(a); free(b); free(c);
    release(&d0); release(&d1); release(&d2);
    free(part); free(gate);
    g_cases++;
}

// The ungated combine over verify's rows: rows row0 .. row0 + rows - 1 of a
// launch whose partials and outputs start at row 0.
static void check_rows(Side *ref, Side *cur, unsigned rows, unsigned row0, unsigned seq_len, unsigned block_keys, unsigned max_splits) {
    const unsigned total = row0 + rows;
    float *part = make_part(total, max_splits, 0), *gate = make_gate(total), sinks[LAYERS_SINKS * NH];
    for (unsigned i = 0; i < LAYERS_SINKS * NH; i++) sinks[i] = normal();
    const size_t pb = (size_t)total * NH * max_splits * (HD + 2) * 4, ob = (size_t)total * NH * HD * 4;
    SplitPush p;
    memset(&p, 0, sizeof p);
    p.head_dim = HD; p.n_heads = NH; p.n_kv_heads = NKV; p.seq_len = seq_len; p.splits = max_splits;
    p.row_block_keys = block_keys; p.row_max_splits = max_splits; p.row0 = row0;
    Dev d0 = upload(ref, part, pb, sinks, gate, ob), d1 = upload(cur, part, pb, sinks, gate, ob);
    const uint32_t g[3] = {NH, rows, 1}, b256[3] = {256, 1, 1};
    Side *sides[2] = {ref, cur};
    Dev *devs[2] = {&d0, &d1};
    for (int s = 0; s < 2; s++) {
        CudaCmd *cmd = cuda_begin_command(sides[s]->ctx);
        CudaBuf *a[] = {devs[s]->part, devs[s]->sinks, devs[s]->out};
        cuda_dispatch(cmd, sides[s]->combine, g, b256, a, 3, &p, sizeof p, 0);
        cuda_commit_and_wait(cmd);
    }
    if (*cuda_last_error()) fail("rows launch");
    float *a = host(ob), *b = host(ob);
    cuda_download(ref->ctx, d0.out, a, ob);
    cuda_download(cur->ctx, d1.out, b, ob);
    char label[96];
    snprintf(label, sizeof label, "verify rows %u from %u at %u", rows, row0, seq_len);
    compare("output (this tree's combine)", a, b, ob, label);
    free(a); free(b);
    release(&d0); release(&d1);
    free(part); free(gate);
    g_cases++;
}

static double time_us(Side *sd, unsigned splits, int fused) {
    enum { LAYERS = 10, CALLS = 1000 };
    float *part = make_part(1, splits, 0), *gate = make_gate(1), sinks[LAYERS_SINKS * NH];
    for (unsigned i = 0; i < LAYERS_SINKS * NH; i++) sinks[i] = normal();
    const size_t pb = (size_t)NH * splits * (HD + 2) * 4, ob = (size_t)NH * HD * 4;
    SplitPush p;
    memset(&p, 0, sizeof p);
    p.head_dim = HD; p.n_heads = NH; p.n_kv_heads = NKV; p.seq_len = 2052; p.splits = splits;
    Dev d[LAYERS];
    for (int l = 0; l < LAYERS; l++) d[l] = upload(sd, part, pb, sinks, gate, ob);
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        struct timespec t0, t1;
        CudaCmd *cmd = cuda_begin_command(sd->ctx);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (unsigned i = 0; i < CALLS; i++) {
            if (fused) record_one(cmd, sd, &d[i % LAYERS], &p);
            else record_two(cmd, sd, &d[i % LAYERS], &p);
        }
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double us = ((t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3) / CALLS;
        if (k > 0 && us < best) best = us;
    }
    if (*cuda_last_error()) fail("timed launch");
    for (int l = 0; l < LAYERS; l++) release(&d[l]);
    free(part); free(gate);
    return best;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    Side ref = side(original, 0), cur = side(current, 1);

    // QSA's 129 splits; dense attention's 16 (256 keys) to 256; 1 split.
    static const unsigned splits[] = {129, 16, 17, 64, 255, 256, 1, 3};
    for (unsigned i = 0; i < sizeof splits / sizeof splits[0]; i++)
        for (int sink = 0; sink < 2; sink++) {
            check_gate(&ref, &cur, splits[i], 0, (unsigned)i % LAYERS_SINKS, sink);
            if (splits[i] > 1) check_gate(&ref, &cur, splits[i], 5, 3, sink);
        }
    check_rows(&ref, &cur, 4, 0, 4096, 16, 256);
    check_rows(&ref, &cur, 3, 2, 300, 16, 32);
    check_rows(&ref, &cur, 8, 1, 2051, 16, 256);
    printf("PASS: %u cases; the gated combine matches the reference's combine and sigmoid_mul, and this tree's combine the reference's, word for word\n", g_cases);

    printf("\nmicroseconds per attention layer, 16 heads of 256:\n");
    printf("splits  combine + sigmoid_mul -> gated combine\n");
    static const unsigned tsplits[] = {129, 256};
    for (unsigned i = 0; i < 2; i++) {
        const double two = time_us(&ref, tsplits[i], 0), one = time_us(&cur, tsplits[i], 1);
        printf("%6u  %8.2f -> %8.2f  (%.2fx)\n", tsplits[i], two, one, two / one);
    }
    return 0;
}
