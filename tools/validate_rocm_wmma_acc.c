// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-wmma-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_wmma_acc.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-wmma-acc
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-wmma-acc /tmp/zinc-wmma-reference.cu
//
// On ROCm the dense prefill projections of Q4_K, Q5_K and Q6_K weights (and
// Q8_0 elsewhere) are the int8 WMMA GEMMs, gemm_*_wmma_i8*. A block's output
// projection (attention or delta-net out, FFN down) used to write a scratch
// row that add_inplace then added into the residual; with acc_mode 1 the GEMM
// adds its tiles into the residual itself. This runs the reference source's
// GEMMs, with acc_mode 0 and its add_inplace, and this tree's, with acc_mode 0
// and with acc_mode 1, on the same weights and Q8_1 activations. It compares
// the projection (acc_mode 0) and the residual (acc_mode 1 against the
// reference's GEMM plus add) word for word, each with a guard region after it.
// The backend runs the 112-token tiles of Q4_K, Q5_K and Q6_K weights in
// blocks of 256 rows (gemm_*_wmma_i8_m256) where that is faster, long products
// in several launches, and the tail beside the rest. The reference side runs
// the 128-row forms, one launch after the other.
// Part 1 runs every kernel variant on its own over partial and whole token
// tiles. Part 2 follows the backend's launch plan (one variant, or 112-token
// tiles plus a tail launch at a token offset) at the Qwen 3.5 9B's and the
// Qwen 3.6 / 3.8 27B's output projection shapes, 32 to 4,097 tokens. Part 3
// times one 4,096-token chunk: the GEMM plus add against the adding GEMM.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, T, a_offset, x_offset, y_offset, acc_mode, q8_stride; } GemmPush;
typedef struct { unsigned K, T; } QuantActPush;
typedef struct { unsigned N; } AddPush;
enum { GUARD = 256, KINDS = 4, MAXV = 8, M256 = 7 };
static const uint32_t SENTINEL = 0x7fc0dead; // a NaN no kernel writes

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
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float uniform(void) { return (float)rnd() / 4294967296.0f; }
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = uniform();
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
static void commit(CudaCmd *cmd, const char *what) {
    if (!rocm_commit_and_wait_checked(cmd)) fail(what);
}

// A finite f16 scale between 2^-10 and 2^-4 in magnitude, either sign.
static uint16_t half_scale(void) {
    return (uint16_t)(((rnd() & 1u) << 15) | ((5u + rnd() % 7u) << 10) | (rnd() & 0x3ffu));
}

typedef struct { const char *name, *suffix; unsigned bt, bm, threads; } Variant;
typedef struct {
    const char *name;
    unsigned block_bytes, block_values;
    Variant v[MAXV];
} Kind;
// Variant 0 is the 112-token kernel. Q4_K, Q5_K and Q6_K have a form of it in
// blocks of 256 rows, which the backend's long prompts use: variant M256.
static const Kind kinds[KINDS] = {
    {"Q4_K", 144, 256, {{"gemm_q4k_wmma_i8", "", 112, 128, 256}, {"gemm_q4k_wmma_i8_t48", "_t48", 48, 128, 256},
                        {"gemm_q4k_wmma_i8_t48_direct", "_t48_direct", 48, 128, 256}, {"gemm_q4k_wmma_i8_t64", "_t64", 64, 128, 256},
                        {"gemm_q4k_wmma_i8_t80", "_t80", 80, 128, 256}, {"gemm_q4k_wmma_i8_t16", "_t16", 16, 128, 256},
                        [M256] = {"gemm_q4k_wmma_i8_m256", "_m256", 112, 256, 512}}},
    {"Q5_K", 176, 256, {{"gemm_q5k_wmma_i8", "", 112, 128, 256}, {"gemm_q5k_wmma_i8_t48", "_t48", 48, 128, 256},
                        {"gemm_q5k_wmma_i8_t64", "_t64", 64, 128, 256}, {"gemm_q5k_wmma_i8_t80", "_t80", 80, 128, 256},
                        {"gemm_q5k_wmma_i8_t16", "_t16", 16, 128, 256},
                        [M256] = {"gemm_q5k_wmma_i8_m256", "_m256", 112, 256, 512}}},
    {"Q6_K", 210, 256, {{"gemm_q6k_wmma_i8", "", 112, 128, 256}, {"gemm_q6k_wmma_i8_t48", "_t48", 48, 128, 256},
                        {"gemm_q6k_wmma_i8_t64", "_t64", 64, 128, 256}, {"gemm_q6k_wmma_i8_t80", "_t80", 80, 128, 256},
                        {"gemm_q6k_wmma_i8_t16", "_t16", 16, 128, 256},
                        [M256] = {"gemm_q6k_wmma_i8_m256", "_m256", 112, 256, 512}}},
    {"Q8_0", 34, 32, {{"gemm_q8_0_wmma_i8", "", 112, 128, 256}, {"gemm_q8_0_wmma_i8_t48", "_t48", 48, 128, 256},
                      {"gemm_q8_0_wmma_i8_t64", "_t64", 64, 128, 256}, {"gemm_q8_0_wmma_i8_t64_m64", "_t64_m64", 64, 64, 128},
                      {"gemm_q8_0_wmma_i8_t64_m32", "_t64_m32", 64, 32, 64}, {"gemm_q8_0_wmma_i8_t80", "_t80", 80, 128, 256},
                      {"gemm_q8_0_wmma_i8_t16", "_t16", 16, 128, 256}}},
};

static CudaCtx *ctx[2];
static CudaPipe *gemm[2][KINDS][MAXV], *quant[2], *add[2];
static unsigned g_cases, g_launches;

// Random quantized rows with finite scales.
static unsigned char *weights(int k, unsigned M, unsigned K, size_t *bytes) {
    const Kind *kd = &kinds[k];
    const size_t nb = (size_t)M * (K / kd->block_values);
    *bytes = nb * kd->block_bytes;
    unsigned char *w = host(*bytes);
    for (size_t i = 0; i < *bytes; i++) w[i] = (unsigned char)rnd();
    for (size_t b = 0; b < nb; b++) {
        unsigned char *p = w + b * kd->block_bytes;
        uint16_t d = half_scale(), m = half_scale();
        if (k <= 1) { memcpy(p, &d, 2); memcpy(p + 2, &m, 2); }   // Q4_K, Q5_K: d, dmin first
        else if (k == 2) memcpy(p + 208, &d, 2);                  // Q6_K: d last
        else memcpy(p, &d, 2);                                    // Q8_0: d first
    }
    return w;
}

// One launch, except that a long M256 one goes out in parts (launch()).
typedef struct { int v; unsigned tiles, x_tok; } Launch;
// prefill_policy.wmmaWideBlocks: the 112-token tiles' variant for M rows.
static unsigned wgps;
static int whole_tiles(int k, unsigned M, unsigned tiles) {
    const unsigned wide = ceil_div(ceil_div(M, 256) * tiles, wgps), narrow = ceil_div(ceil_div(M, 128) * tiles, wgps);
    return k < 3 && wide * (k == 2 ? 142u : 185u) < narrow * 100u ? M256 : 0;
}
// The backend's plan for T tokens (gemmDispatchPrefillTo, default switches):
// one short-prompt variant up to 80 tokens, else 112-token tiles, with the
// partial last tile handed to a short variant at a token offset.
static int plan(int k, unsigned M, unsigned T, Launch out[2]) {
    const int q4 = k == 0;
    // Variant indices: t48 (Q4_K: the direct one), t64, t80, t16.
    const int t48 = q4 ? 2 : 1, t64 = q4 ? 3 : 2, t80 = q4 ? 4 : (k == 3 ? 5 : 3), t16 = q4 ? 5 : (k == 3 ? 6 : 4);
    if (T <= 48) { out[0] = (Launch){t48, ceil_div(T, 48), 0}; return 1; }
    if (T <= 64) { out[0] = (Launch){t64, ceil_div(T, 64), 0}; return 1; }
    if (T <= 80) { out[0] = (Launch){t80, ceil_div(T, 80), 0}; return 1; }
    const unsigned tail = T % 112;
    const int tv = T > 112 && tail > 0 ? (tail <= 16 ? t16 : tail <= 48 ? t48 : tail <= 64 ? t64 : tail <= 80 ? t80 : -1) : -1;
    if (tv < 0) { out[0] = (Launch){whole_tiles(k, M, ceil_div(T, 112)), ceil_div(T, 112), 0}; return 1; }
    out[0] = (Launch){whole_tiles(k, M, T / 112), T / 112, 0};
    out[1] = (Launch){tv, 1, T - tail};
    return 2;
}

// How a launch waits. ORDERED: for all before it. OVERLAP: a tail launch
// (x_tok > 0) and the later parts of a long M256 launch may run beside the
// launch before them, as the backend's do unless ZINC_PREFILL_WMMA_OVERLAP=0.
// BESIDE: every one may, as a projection's that reads the same activations as
// the one before it (gemmDispatchPrefillNext).
enum { ORDERED, OVERLAP, BESIDE };
static void launch(CudaCmd *cmd, int s, int k, const Launch *l, unsigned M, unsigned K, unsigned T, unsigned acc,
                   CudaBuf *w, CudaBuf *x, CudaBuf *xq, CudaBuf *y, int overlap) {
    const int vi = l->v == M256 && s == 0 ? 0 : l->v;
    const Variant *v = &kinds[k].v[vi];
    // prefill_policy.wmmaTilesPerLaunch
    const uint64_t fit = 450000000u / ((uint64_t)M * K);
    const unsigned share = vi != M256 || fit > l->tiles ? l->tiles : fit ? (unsigned)fit : 1u;
    for (unsigned first = 0; first < l->tiles; first += share) {
        const GemmPush pc = {M, K, T, 0, (l->x_tok + first * v->bt) * K * 4u, 0, acc, K / 32u * 36u};
        const uint32_t grid[3] = {ceil_div(M, v->bm), l->tiles - first < share ? l->tiles - first : share, 1}, blk[3] = {v->threads, 1, 1};
        CudaBuf *a[4] = {w, x, xq, y};
        if (overlap == BESIDE || (overlap == OVERLAP && (first > 0 || l->x_tok > 0))) rocm_dispatch_unordered(cmd, gemm[s][k][vi], grid, blk, a, 4, &pc, sizeof pc, 0);
        else cuda_dispatch(cmd, gemm[s][k][vi], grid, blk, a, 4, &pc, sizeof pc, 0);
        g_launches++;
    }
}

static void same_words(CudaBuf *a, CudaBuf *b, size_t words, const char *what, const char *ctxt) {
    uint32_t *wa = host(words * 4), *wb = host(words * 4);
    cuda_download(ctx[0], a, wa, words * 4);
    cuda_download(ctx[1], b, wb, words * 4);
    for (size_t i = 0; i < words; i++)
        if (wa[i] != wb[i]) {
            float fa, fb;
            memcpy(&fa, &wa[i], 4); memcpy(&fb, &wb[i], 4);
            fprintf(stderr, "FAIL: %s: %s word %zu differs: reference %08x (%g), this tree %08x (%g)\n", ctxt, what, i, wa[i], fa, wb[i], fb);
            exit(1);
        }
    free(wa); free(wb);
}

// Inputs shared by a shape's cases: weights, f32 activations for Tmax tokens
// (a prefix serves any T: rows are token-major) and the residual's values.
typedef struct {
    unsigned M, K, Tmax;
    CudaBuf *w[2], *x[2], *xq[2], *o[2], *h[2];
    float *h_init;
    uint32_t *sent;
} Shape;

static void shape_open(Shape *sh, int k, unsigned M, unsigned K, unsigned Tmax) {
    sh->M = M; sh->K = K; sh->Tmax = Tmax;
    size_t wbytes;
    unsigned char *w = weights(k, M, K, &wbytes);
    float *x = host((size_t)Tmax * K * 4);
    for (size_t i = 0; i < (size_t)Tmax * K; i++) x[i] = (rnd() % 509 == 0) ? 0.0f : normal() * (1.0f + 7.0f * (rnd() % 31 == 0));
    const size_t yw = (size_t)Tmax * M + GUARD;
    sh->h_init = host(yw * 4);
    sh->sent = host(yw * 4);
    for (size_t i = 0; i < yw; i++) {
        const uint32_t p = rnd() % 64;
        sh->h_init[i] = p == 0 ? 0.0f : p == 1 ? -0.0f : 4.0f * normal();
        sh->sent[i] = SENTINEL;
    }
    for (size_t i = (size_t)Tmax * M; i < yw; i++) memcpy(&sh->h_init[i], &SENTINEL, 4);
    // A token tile that runs past T still stages those tokens' activation
    // words (only the store is masked): up to 16,384 - 144 bytes past the last
    // 128-value block's rows. The buffer is sized as the backend sizes act_q8
    // (native_memory_estimate.actQ8Bytes: the rows plus 16 KiB, zeroed).
    const size_t qbytes = (size_t)ceil_div(K, 128) * Tmax * 144u + 16384u;
    unsigned char *qz = calloc(qbytes, 1);
    if (!qz) fail("host allocation");
    for (int s = 0; s < 2; s++) {
        sh->w[s] = buffer(ctx[s], w, wbytes);
        sh->x[s] = buffer(ctx[s], x, (size_t)Tmax * K * 4);
        sh->xq[s] = buffer(ctx[s], qz, qbytes);
        sh->o[s] = buffer(ctx[s], NULL, yw * 4);
        sh->h[s] = buffer(ctx[s], NULL, yw * 4);
    }
    free(w); free(x); free(qz);
}
static void shape_close(Shape *sh) {
    for (int s = 0; s < 2; s++) {
        cuda_free_buffer(sh->w[s]); cuda_free_buffer(sh->x[s]); cuda_free_buffer(sh->xq[s]);
        cuda_free_buffer(sh->o[s]); cuda_free_buffer(sh->h[s]);
    }
    free(sh->h_init); free(sh->sent);
}

static void quantize_launch(CudaCmd *cmd, int s, Shape *sh, unsigned T) {
    const QuantActPush qp = {sh->K, T};
    const uint32_t grid[3] = {ceil_div(sh->K, 256), T, 1}, blk[3] = {256, 1, 1};
    CudaBuf *a[2] = {sh->x[s], sh->xq[s]};
    cuda_dispatch(cmd, quant[s], grid, blk, a, 2, &qp, sizeof qp, 0);
}
// Quantize T rows once (the reference's kernel) and give both sides the bytes.
static void quantize(Shape *sh, unsigned T) {
    CudaCmd *cmd = cuda_begin_command(ctx[0]);
    quantize_launch(cmd, 0, sh, T);
    commit(cmd, "quantize activations");
    const size_t qbytes = (size_t)ceil_div(sh->K, 128) * T * 144u;
    unsigned char *q = host(qbytes);
    cuda_download(ctx[0], sh->xq[0], q, qbytes);
    cuda_upload(ctx[1], sh->xq[1], q, qbytes);
    free(q);
}

// One case: the launches `ls` over T tokens. The reference writes o and adds
// it into h; this tree writes o (acc_mode 0), then adds into h (acc_mode 1).
// Of the two GEMMs of this tree, each waits for the one before it on the first
// pass. On the second the activations are zeroed and quantized again in the
// same queue, and the second GEMM runs beside the first: one that started too
// early would read zeros.
static void run(Shape *sh, int k, const Launch *ls, int nl, unsigned T, const char *label) {
    const size_t yw = (size_t)sh->Tmax * sh->M + GUARD, words = (size_t)T * sh->M;
    // The residual's T rows, then sentinel guard words; o is all sentinels.
    float *hrow = host((words + GUARD) * 4);
    memcpy(hrow, sh->h_init, words * 4);
    memcpy(hrow + words, sh->sent, GUARD * 4);
    cuda_upload(ctx[0], sh->o[0], sh->sent, yw * 4);
    cuda_upload(ctx[0], sh->h[0], hrow, (words + GUARD) * 4);

    CudaCmd *cmd = cuda_begin_command(ctx[0]);
    for (int i = 0; i < nl; i++) launch(cmd, 0, k, &ls[i], sh->M, sh->K, T, 0, sh->w[0], sh->x[0], sh->xq[0], sh->o[0], ORDERED);
    const AddPush ap = {(unsigned)words};
    const uint32_t ag[3] = {ceil_div((uint32_t)words, 256), 1, 1}, ab[3] = {256, 1, 1};
    CudaBuf *aa[2] = {sh->h[0], sh->o[0]};
    cuda_dispatch(cmd, add[0], ag, ab, aa, 2, &ap, sizeof ap, 0);
    commit(cmd, "reference GEMM and add");

    const size_t qbytes = (size_t)ceil_div(sh->K, 128) * T * 144u;
    unsigned char *zeros = calloc(qbytes, 1);
    if (!zeros) fail("host allocation");
    for (int beside = 0; beside < 2; beside++) {
        cuda_upload(ctx[1], sh->o[1], sh->sent, yw * 4);
        cuda_upload(ctx[1], sh->h[1], hrow, (words + GUARD) * 4);
        if (beside) cuda_upload(ctx[1], sh->xq[1], zeros, qbytes);
        cmd = cuda_begin_command(ctx[1]);
        if (beside) quantize_launch(cmd, 1, sh, T);
        for (int i = 0; i < nl; i++) launch(cmd, 1, k, &ls[i], sh->M, sh->K, T, 0, sh->w[1], sh->x[1], sh->xq[1], sh->o[1], OVERLAP);
        for (int i = 0; i < nl; i++)
            launch(cmd, 1, k, &ls[i], sh->M, sh->K, T, 1, sh->w[1], sh->x[1], sh->xq[1], sh->h[1], beside ? BESIDE : OVERLAP);
        commit(cmd, "this tree's GEMMs");

        char ctxt[256];
        snprintf(ctxt, sizeof ctxt, "%s %s M %u K %u T %u%s", kinds[k].name, label, sh->M, sh->K, T, beside ? ", side by side" : "");
        same_words(sh->o[0], sh->o[1], words + GUARD, "projection (acc_mode 0)", ctxt);
        same_words(sh->h[0], sh->h[1], words + GUARD, "residual (acc_mode 1 against GEMM + add_inplace)", ctxt);
        g_cases++;
    }
    free(zeros); free(hrow);
}

// Time one 4,096-token chunk at a shape: the reference's GEMM plus add, this
// tree's GEMM (acc_mode 0) plus add, and this tree's adding GEMM. For the tail
// launch's worth: the 112-token kernel over the whole chunk, and the plan's
// two launches (36 112-token tiles, then a 64-token tail) each on its own.
static void timing(const char *name, int k, unsigned M, unsigned K, unsigned T) {
    enum { CALLS = 4, ROUNDS = 7, WAYS = 7 };
    Shape sh;
    shape_open(&sh, k, M, K, T);
    quantize(&sh, T);
    for (int s = 0; s < 2; s++) cuda_upload(ctx[s], sh.h[s], sh.h_init, (size_t)T * M * 4);
    Launch ls[2];
    const int nl = plan(k, M, T, ls);
    const Launch whole = {whole_tiles(k, M, ceil_div(T, 112)), ceil_div(T, 112), 0};
    static const char *way_name[WAYS] = {"reference GEMM + add", "this tree's GEMM + add", "adding GEMM",
                                         "112-token tiles only, adding", "main launch alone", "tail launch alone",
                                         "adding GEMM, tail unordered"};
    double best[WAYS] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
    const AddPush ap = {T * M};
    const uint32_t ag[3] = {ceil_div(T * M, 256), 1, 1}, ab[3] = {256, 1, 1};
    for (int round = 0; round < ROUNDS; round++)
        for (int ww = 0; ww < WAYS; ww++) {
            const int way = (round & 1) ? WAYS - 1 - ww : ww, s = way == 0 ? 0 : 1;
            const double t0 = now_us();
            CudaCmd *cmd = cuda_begin_command(ctx[s]);
            for (int c = 0; c < CALLS; c++) {
                if (way >= 3 && way <= 5) {
                    const Launch *l = way == 3 ? &whole : &ls[way == 4 ? 0 : nl - 1];
                    launch(cmd, s, k, l, M, K, T, 1, sh.w[s], sh.x[s], sh.xq[s], sh.h[s], ORDERED);
                    continue;
                }
                const int adding = way == 2 || way == 6;
                for (int i = 0; i < nl; i++)
                    launch(cmd, s, k, &ls[i], M, K, T, adding, sh.w[s], sh.x[s], sh.xq[s], adding ? sh.h[s] : sh.o[s], way == 6 ? OVERLAP : ORDERED);
                if (way < 2) {
                    CudaBuf *aa[2] = {sh.h[s], sh.o[s]};
                    cuda_dispatch(cmd, add[s], ag, ab, aa, 2, &ap, sizeof ap, 0);
                }
            }
            commit(cmd, "timed GEMM");
            const double us = (now_us() - t0) / CALLS;
            if (round > 0 && us < best[way]) best[way] = us;
        }
    printf("  %s %s (M %u, K %u), %u tokens, best of %d:", name, kinds[k].name, M, K, T, ROUNDS - 1);
    for (int w = 0; w < WAYS; w++) printf(" %s %.1f us%s", way_name[w], best[w], w + 1 < WAYS ? "," : "\n");
    shape_close(&sh);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    // The shim compiles one module per context: the reference gets its own.
    ctx[0] = cuda_init(0);
    ctx[1] = cuda_init(0);
    if (!ctx[0] || !ctx[1]) fail("GPU init");
    if (!(wgps = cuda_sm_count(ctx[0]))) fail("processor count");
    for (int s = 0; s < 2; s++) {
        const char *src = s == 0 ? original : current;
        for (int k = 0; k < KINDS; k++)
            for (unsigned v = 0; v < MAXV; v++) {
                if (!kinds[k].v[v].name || (v == M256 && s == 0)) continue;
                if (!(gemm[s][k][v] = cuda_create_pipeline(ctx[s], src, kinds[k].v[v].name, NULL, 0))) fail(kinds[k].v[v].name);
            }
        if (!(add[s] = cuda_create_pipeline(ctx[s], src, "add_inplace", NULL, 0))) fail("add_inplace");
        if (!(quant[s] = cuda_create_pipeline(ctx[s], src, "quantize_act_q8_0", NULL, 0))) fail("quantize_act_q8_0");
    }

    printf("Part 1: every variant on its own, partial and whole token tiles\n");
    const unsigned toks1[] = {1, 15, 16, 17, 33, 48, 64, 80, 100, 112, 113, 250, 300};
    for (int k = 0; k < KINDS; k++) {
        // Q8_0 also takes a partial 128-value K tile.
        const unsigned Ks[2] = {512, k == 3 ? 544u : 768u};
        for (int ki = 0; ki < 2; ki++) {
            Shape sh;
            shape_open(&sh, k, 384, Ks[ki], 300); // a block of 256 rows and half of one
            for (unsigned ti = 0; ti < sizeof toks1 / sizeof toks1[0]; ti++) {
                const unsigned T = toks1[ti];
                quantize(&sh, T);
                for (unsigned v = 0; v < MAXV; v++) {
                    if (!kinds[k].v[v].name) continue;
                    const Launch l = {(int)v, ceil_div(T, kinds[k].v[v].bt), 0};
                    char label[64];
                    snprintf(label, sizeof label, "variant%s alone", kinds[k].v[v].suffix);
                    run(&sh, k, &l, 1, T, label);
                }
            }
            shape_close(&sh);
        }
        printf("  %s: %u cases so far match\n", kinds[k].name, g_cases);
    }

    printf("Part 2: the backend's launch plans at the 9B's and the 27B's output projection shapes\n");
    // FFN down (K = n_ff) and the mixers' out (K = q_dim / d_inner).
    const unsigned shapes[4][2] = {{4096, 12288}, {4096, 4096}, {5120, 17408}, {5120, 6144}};
    const unsigned toks2[] = {32, 47, 48, 63, 64, 79, 80, 81, 112, 113, 128, 160, 176, 200, 224, 250, 300, 1000, 4000, 4096, 4097};
    for (int k = 0; k < 3; k++) {
        for (int si = 0; si < 4; si++) {
            Shape sh;
            shape_open(&sh, k, shapes[si][0], shapes[si][1], 4097);
            for (unsigned ti = 0; ti < sizeof toks2 / sizeof toks2[0]; ti++) {
                const unsigned T = toks2[ti];
                Launch ls[2];
                const int nl = plan(k, shapes[si][0], T, ls);
                char label[96];
                snprintf(label, sizeof label, "plan%s%s", kinds[k].v[ls[0].v].suffix[0] ? kinds[k].v[ls[0].v].suffix : "_t112",
                         nl == 2 ? kinds[k].v[ls[1].v].suffix : "");
                quantize(&sh, T);
                run(&sh, k, ls, nl, T, label);
            }
            shape_close(&sh);
        }
        printf("  %s: %u cases so far match\n", kinds[k].name, g_cases);
    }
    printf("PASS: %u cases, %u GEMM launches: projections and residuals word for word, guards untouched\n", g_cases, g_launches);

    printf("Part 3: timing\n");
    const unsigned toks3[] = {4096, 1000, 349, 183, 130};
    for (unsigned ti = 0; ti < sizeof toks3 / sizeof toks3[0]; ti++) {
        const unsigned T = toks3[ti];
        timing("9B FFN down", 0, 4096, 12288, T);
        timing("9B FFN down", 2, 4096, 12288, T);
        timing("9B mixer out", 0, 4096, 4096, T);
        timing("27B FFN gate", 0, 17408, 5120, T);
        timing("27B FFN down", 0, 5120, 17408, T);
        timing("27B FFN down", 2, 5120, 17408, T);
        timing("27B mixer out", 0, 5120, 6144, T);
        timing("27B mixer out", 1, 5120, 6144, T);
    }
    return 0;
}
