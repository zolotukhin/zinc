// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-ahead-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_combine_ahead.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-combine-ahead
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-combine-ahead /tmp/zinc-ahead-reference.cu
//
// attention_split_combine_gate_ahead (ZINC_COMBINE_AHEAD, the default)
// against the reference's attention_split_combine_gate. Every output word
// must match. This tree's attention_split_combine_gate (the switch off) and
// attention_split_combine, whose shared body gained the Ahead parameter,
// must match the reference's too.
//
// Split partials of Qwen4's shape (16 heads of 256) over 1 to 256 splits:
// counts below, at and around each multiple of 32, so every mix of
// 32-split steps, 4-wide steps and single splits runs; empty splits; sinks
// on and off (NaN); gates of either sign, zero and past sigmoid's
// saturation. Also rows with row_block_keys, where each row uses fewer
// splits than the partials' stride. Then it times the gated combine with
// and without the loads ahead.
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
static uint64_t g_rng = 0xbb67ae8584caa73bull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}

static CudaPipe *pipe(CudaCtx *ctx, const char *src, const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) { fprintf(stderr, "compile %s\n", name); fail("compile"); }
    return p;
}
typedef struct { CudaCtx *ctx; CudaPipe *combine, *gate, *ahead; } Side;
static Side side(const char *src, int current) {
    Side s;
    memset(&s, 0, sizeof s);
    s.ctx = cuda_init(0);
    if (!s.ctx) fail("GPU init");
    s.combine = pipe(s.ctx, src, "attention_split_combine");
    s.gate = pipe(s.ctx, src, "attention_split_combine_gate");
    if (current) s.ahead = pipe(s.ctx, src, "attention_split_combine_gate_ahead");
    return s;
}

// Partials of `rows` rows of `stride` splits: per head and split, head_dim
// weighted sums, then the split's max score and sum of weights. Splits
// marked empty keep attention_split's initial max and a zero sum.
static float *make_part(unsigned rows, unsigned stride, unsigned empty_every) {
    const size_t n = (size_t)rows * NH * stride * (HD + 2);
    float *p = host(n * 4);
    for (size_t i = 0; i < (size_t)rows * NH * stride; i++) {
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

// One launch of `p` over `rows` rows; gated kernels take the gate buffer.
static void run(Side *sd, CudaPipe *p, int gated, Dev *d, const SplitPush *push, unsigned rows) {
    const uint32_t g[3] = {NH, rows, 1}, b256[3] = {256, 1, 1};
    CudaCmd *cmd = cuda_begin_command(sd->ctx);
    CudaBuf *a4[] = {d->part, d->sinks, d->gate, d->out}, *a3[] = {d->part, d->sinks, d->out};
    if (gated) cuda_dispatch(cmd, p, g, b256, a4, 4, push, sizeof *push, 0);
    else cuda_dispatch(cmd, p, g, b256, a3, 3, push, sizeof *push, 0);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
}

// The reference's gated combine and ungated combine against this tree's
// three kernels, on the same inputs. `rows` rows from `row0`; with
// `block_keys`, each row's split count comes from its own sequence length.
static void check(Side *ref, Side *cur, unsigned stride, unsigned empty_every, unsigned layer, int sink,
                  unsigned rows, unsigned row0, unsigned seq_len, unsigned block_keys) {
    const unsigned total = row0 + rows;
    float *part = make_part(total, stride, empty_every), *gate = make_gate(total), sinks[LAYERS_SINKS * NH];
    for (unsigned i = 0; i < LAYERS_SINKS * NH; i++) sinks[i] = sink ? normal() : NAN;
    const size_t pb = (size_t)total * NH * stride * (HD + 2) * 4, ob = (size_t)total * NH * HD * 4;
    SplitPush p;
    memset(&p, 0, sizeof p);
    p.head_dim = HD; p.n_heads = NH; p.n_kv_heads = NKV; p.seq_len = seq_len; p.sink_offset = layer * NH;
    p.splits = stride; p.chunk = (seq_len + stride - 1) / stride;
    p.row_block_keys = block_keys; p.row_max_splits = block_keys ? stride : 0; p.row0 = row0;
    Dev r_gate = upload(ref, part, pb, sinks, gate, ob), r_comb = upload(ref, part, pb, sinks, gate, ob);
    Dev c_ahead = upload(cur, part, pb, sinks, gate, ob), c_gate = upload(cur, part, pb, sinks, gate, ob),
        c_comb = upload(cur, part, pb, sinks, gate, ob);
    run(ref, ref->gate, 1, &r_gate, &p, rows);
    run(ref, ref->combine, 0, &r_comb, &p, rows);
    run(cur, cur->ahead, 1, &c_ahead, &p, rows);
    run(cur, cur->gate, 1, &c_gate, &p, rows);
    run(cur, cur->combine, 0, &c_comb, &p, rows);
    float *a = host(ob), *b = host(ob), *c = host(ob), *e = host(ob), *f = host(ob);
    cuda_download(ref->ctx, r_gate.out, a, ob);
    cuda_download(ref->ctx, r_comb.out, b, ob);
    cuda_download(cur->ctx, c_ahead.out, c, ob);
    cuda_download(cur->ctx, c_gate.out, e, ob);
    cuda_download(cur->ctx, c_comb.out, f, ob);
    char label[128];
    snprintf(label, sizeof label, "%u splits, empty every %u, sinks %s, %u rows from %u, block keys %u",
             stride, empty_every, sink ? "on" : "off", rows, row0, block_keys);
    compare("gated combine, loads ahead", a, c, ob, label);
    compare("gated combine, switch off", a, e, ob, label);
    compare("ungated combine", b, f, ob, label);
    // Rows before row0 are never written; the rest must not be all zero.
    unsigned zero = 0;
    for (size_t i = (size_t)row0 * NH * HD; i < ob / 4; i++) zero += a[i] == 0.0f;
    if (zero == (size_t)rows * NH * HD) fail("every output is zero");
    free(a); free(b); free(c); free(e); free(f);
    release(&r_gate); release(&r_comb); release(&c_ahead); release(&c_gate); release(&c_comb);
    free(part); free(gate);
    g_cases++;
}

static double time_us(Side *sd, CudaPipe *p, unsigned splits) {
    enum { LAYERS = 10, CALLS = 1000 };
    float *part = make_part(1, splits, 0), *gate = make_gate(1), sinks[LAYERS_SINKS * NH];
    for (unsigned i = 0; i < LAYERS_SINKS * NH; i++) sinks[i] = normal();
    const size_t pb = (size_t)NH * splits * (HD + 2) * 4, ob = (size_t)NH * HD * 4;
    SplitPush push;
    memset(&push, 0, sizeof push);
    push.head_dim = HD; push.n_heads = NH; push.n_kv_heads = NKV; push.seq_len = 2052; push.splits = splits;
    Dev d[LAYERS];
    for (int l = 0; l < LAYERS; l++) d[l] = upload(sd, part, pb, sinks, gate, ob);
    const uint32_t g[3] = {NH, 1, 1}, b256[3] = {256, 1, 1};
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        struct timespec t0, t1;
        CudaCmd *cmd = cuda_begin_command(sd->ctx);
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (unsigned i = 0; i < CALLS; i++) {
            Dev *x = &d[i % LAYERS];
            CudaBuf *a[] = {x->part, x->sinks, x->gate, x->out};
            cuda_dispatch(cmd, p, g, b256, a, 4, &push, sizeof push, 0);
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

    // QSA's 129 splits; dense decode's 16 (256 keys) to 256; around each
    // multiple of 32 and of 4; 1 split.
    static const unsigned splits[] = {129, 1, 3, 4, 7, 16, 17, 31, 32, 33, 35, 36, 63, 64, 65, 96, 97, 127, 128, 160, 255, 256};
    for (unsigned i = 0; i < sizeof splits / sizeof splits[0]; i++)
        for (int sink = 0; sink < 2; sink++) {
            check(&ref, &cur, splits[i], 0, i % LAYERS_SINKS, sink, 1, 0, 2052, 0);
            if (splits[i] > 1) check(&ref, &cur, splits[i], 5, 3, sink, 1, 0, 2052, 0);
        }
    // Rows whose split count comes from their own length (row_block_keys,
    // 16 keys a split, at most 256) inside a 256-split stride: the rows use
    // 128 then 129 splits, 20 then 21, and 254 then 255.
    check(&ref, &cur, 256, 0, 1, 1, 4, 0, 2047, 16);
    check(&ref, &cur, 256, 7, 2, 0, 3, 2, 318, 16);
    check(&ref, &cur, 256, 0, 0, 1, 5, 1, 4063, 16);
    printf("PASS: %u cases; the gated combine with loads ahead, and this tree's gated and ungated combines, "
           "match the reference's word for word\n", g_cases);

    printf("\nmicroseconds per attention layer, 16 heads of 256:\n");
    printf("splits  gated combine -> loads ahead\n");
    static const unsigned tsplits[] = {129, 65, 256};
    for (unsigned i = 0; i < 3; i++) {
        const double before = time_us(&ref, ref.gate, tsplits[i]), after = time_us(&cur, cur.ahead, tsplits[i]);
        printf("%6u  %8.2f -> %8.2f  (%.2fx)\n", tsplits[i], before, after, before / after);
    }
    return 0;
}
