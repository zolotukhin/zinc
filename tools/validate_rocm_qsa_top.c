// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qsa_top.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qsa-top
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qsa-top
//
// A Qwen4 prefill chunk's block selection without its scores in memory
// (qwen4_qsa_top_guess, _scan, _list, _rescore, _select, _full) against
// qwen4_qsa_score_wmma_k8 and qwen4_qsa_select on the same queries and keys:
// every word of the selection masks, unwritten ones included, must match. The
// queries and keys are independent, clustered (tokens that agree on some
// blocks), nearly all below zero (fewer than 512 positive scores, so zeros
// tie), copies of a few keys (heavy ties above zero), and two cases that defeat
// the sampled guess, so that qwen4_qsa_top_full must take over: the best
// blocks all outside the sample, and all inside it. One case gives the tiles'
// lists too little room. Then it times both, whole and launch by launch, from
// 32K to 1M tokens.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { KPOOL = 4, N_TOP = 512, HEADS = 4, DIM = 128, QN = HEADS * DIM, CAP = 2048, UCAP = 32768, MAX_T = 2048 };
typedef struct { unsigned t0, base, heads, stride, kpool, n_top; float scale; unsigned rows; } ScorePush;
typedef struct { unsigned t0, base, kpool, n_top, stride, words, with_list, list_stride; } SelectPush;
typedef struct { unsigned t0, rows, base, heads, kpool, n_top, words, cap, ucap; float scale, kmax; } TopPush;

static CudaCtx *ctx;
static char *src;
static unsigned cases;
static unsigned listed_max; // blocks a tile may list, or 0 for ucap's
static uint64_t rng = 0x2545f4914f6cdd1dull;
static CudaPipe *p_score, *p_select, *p_top[6];
static const char *top_names[6] = {"guess", "scan", "list", "rescore", "select", "full"};

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t n) {
    void *p = malloc(n);
    if (!p) fail("host allocation");
    return p;
}
static char *source(void) {
    FILE *f = fopen("src/shaders/cuda/kernels.cu", "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open kernel source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("kernel source size");
    char *s = host((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read kernel source");
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaPipe *pipeline(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) fail(name);
    return p;
}
static CudaBuf *buffer(const void *data, size_t n) {
    CudaBuf *b = cuda_create_buffer(ctx, n);
    if (!b) fail("device allocation");
    if (data) cuda_upload(ctx, b, data, n);
    return b;
}
static uint32_t rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 16);
}
static float normal(void) {
    const float a = ((rnd() >> 8) + 0.5f) / 16777216.0f, b = ((rnd() >> 8) + 0.5f) / 16777216.0f;
    return sqrtf(-2.0f * logf(a)) * cosf(6.2831853f * b);
}
static uint16_t to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int e = (int)((u >> 23) & 0xff) - 112;
    if (e <= 0) return sign;
    uint32_t m = u & 0x7fffffu, h = ((uint32_t)e << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}
static unsigned ceil_div(unsigned a, unsigned b) { return (a + b - 1) / b; }
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

enum { GAUSS, CLUSTERS, NEGATIVE, COPIES, OFF_SAMPLE, ON_SAMPLE, KINDS };
static const char *kind_names[KINDS] = {"independent", "clustered", "mostly below zero", "copied keys", "best outside the sample", "best inside the sample"};
// The largest key weight, and so qwen4_qsa_top_scan's bound on a key's norm.
#define WMAX 1.9f
static const float kmax = 11.3137085f * WMAX * 1.001f;
static unsigned sample(unsigned i) { return i * 16u + ((i * 0x9E3779B1u) >> 28); }

// Fill keys and queries. Keys have an RMS of 1 over their 128 values before
// the weights, as qwen4_qsa_pool leaves them.
static void make_data(int kind, unsigned blocks, unsigned rows, uint16_t *keys, float *q) {
    enum { C = 24 };
    static float centers[C][DIM], weights[DIM];
    for (unsigned d = 0; d < DIM; d++) weights[d] = 0.6f + 1.3f * (float)(rnd() & 1023u) / 1023.0f;
    for (unsigned c = 0; c < C; c++) for (unsigned d = 0; d < DIM; d++) centers[c][d] = normal();
    float table[4096];
    for (unsigned i = 0; i < 4096; i++) table[i] = normal();
    for (unsigned g = 0; g < blocks; g++) {
        float v[DIM], ss = 0;
        const unsigned c = (g / 37u * 2654435761u >> 20) % C, distinct = 300;
        const int top = kind == OFF_SAMPLE ? (g % 11u == 3u && g != sample(g / 16u)) : kind == ON_SAMPLE ? (g % 48u < 16u && g == sample(g / 16u)) : 0;
        uint32_t copy = (g % distinct) * 2246822519u + 77u;
        for (unsigned d = 0; d < DIM; d++) {
            float x;
            if (kind == COPIES) { copy = copy * 1664525u + 1013904223u; x = table[copy >> 20]; }
            else x = table[rnd() & 4095u];
            if (kind == CLUSTERS) x += 0.9f * centers[c][d];
            if (kind == NEGATIVE) x += g % 701u == 5u ? -2.0f * centers[0][d] : 2.0f * centers[0][d];
            if (top) x += 2.0f * centers[1][d];
            v[d] = x;
            ss += x * x;
        }
        const float r = 1.0f / sqrtf(ss / DIM);
        for (unsigned d = 0; d < DIM; d++) keys[(size_t)g * DIM + d] = to_f16(v[d] * r * weights[d]);
    }
    for (unsigned t = 0; t < rows; t++)
        for (unsigned h = 0; h < HEADS; h++) {
            const unsigned c = (t / 5u + h * 7u) % C;
            for (unsigned d = 0; d < DIM; d++) {
                float x = normal();
                if (kind == CLUSTERS) x += 0.8f * centers[c][d];
                if (kind == NEGATIVE) x -= 2.0f * centers[0][d];
                if (kind == OFF_SAMPLE || kind == ON_SAMPLE) x += 1.5f * centers[1][d];
                q[((size_t)t * HEADS + h) * DIM + d] = x;
            }
        }
}

static const unsigned block[] = {256, 1, 1};
typedef struct { unsigned T, base, max_blocks, words, score_rows; CudaBuf *q, *keys, *scores, *mask, *dummy, *ws; TopPush top; } Chunk;
// qwen4_cuda.zig topListed: the blocks a tile may list.
static unsigned ucap(unsigned max_blocks) { return max_blocks > 65536 ? 32768 : 16384; }
static size_t ws_words(unsigned words) { return 3 * 2048 + 128 + (size_t)128 * UCAP + (size_t)128 * words; }

// What qwen4_cuda.zig records: scores and selections of as many tokens at a
// time as 32 MiB of scores hold.
static void record_old(CudaCmd *cmd, const Chunk *c) {
    for (unsigned t0 = 0; t0 < c->T; t0 += c->score_rows) {
        const unsigned rows = c->T - t0 < c->score_rows ? c->T - t0 : c->score_rows, blocks = (c->base + t0 + rows) / KPOOL;
        const ScorePush sp = {t0, c->base, HEADS, c->max_blocks, KPOOL, N_TOP, c->top.scale, rows};
        const SelectPush lp = {t0, c->base, KPOOL, N_TOP, c->max_blocks, c->words, 0, 0};
        const unsigned g1[] = {ceil_div(blocks, 1024), ceil_div(rows, 16), 1}, g2[] = {rows, 1, 1};
        cuda_dispatch(cmd, p_score, g1, block, (CudaBuf *[]){c->q, c->keys, c->scores}, 3, &sp, sizeof sp, 0);
        cuda_dispatch(cmd, p_select, g2, block, (CudaBuf *[]){c->scores, c->mask, c->dummy}, 3, &lp, sizeof lp, 0);
    }
}
static void record_top(CudaCmd *cmd, const Chunk *c, unsigned launch) {
    const TopPush *p = &c->top;
    const unsigned tiles = ceil_div(p->rows, 16), blocks = (p->base + p->t0 + p->rows) / KPOOL;
    const unsigned grids[6][3] = {{tiles, 1, 1}, {ceil_div(blocks, 4096), ceil_div(p->rows, 128), 1}, {tiles, 1, 1}, {ceil_div(p->ucap, 1024), tiles, 1}, {p->rows, 1, 1}, {p->rows, 1, 1}};
    CudaBuf *args[6][4] = {{c->q, c->keys, c->ws}, {c->q, c->keys, c->ws}, {c->ws}, {c->q, c->keys, c->ws, c->scores}, {c->scores, c->ws, c->mask}, {c->q, c->keys, c->ws, c->mask}};
    const unsigned counts[6] = {3, 3, 1, 4, 3, 4};
    cuda_dispatch(cmd, p_top[launch], grids[launch], block, args[launch], counts[launch], p, sizeof *p, 0);
}
static void finish(CudaCmd *cmd) {
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
}
static Chunk make_chunk(unsigned context, unsigned base, unsigned T, CudaBuf *q, CudaBuf *keys, unsigned t0) {
    Chunk c = {.T = T, .base = base, .max_blocks = context / KPOOL, .q = q, .keys = keys};
    c.words = ceil_div(c.max_blocks, 32);
    const size_t rows = ((size_t)32 << 20) / ((size_t)c.max_blocks * 4);
    c.score_rows = rows > 256 ? 256 : (unsigned)rows;
    // The score buffer also holds the pairs: 32 MiB for 2,048 tokens.
    c.scores = buffer(NULL, (size_t)MAX_T * CAP * 8);
    c.mask = buffer(NULL, (size_t)(T + t0) * c.words * 4);
    c.dummy = buffer(NULL, 4096);
    c.ws = buffer(NULL, ws_words(c.words) * 4);
    c.top = (TopPush){t0, T - t0, base, HEADS, KPOOL, N_TOP, c.words, CAP, listed_max ? listed_max : ucap(c.words * 32), 1.0f / sqrtf((float)DIM), kmax};
    return c;
}
static void free_chunk(Chunk *c) {
    cuda_free_buffer(c->scores); cuda_free_buffer(c->mask); cuda_free_buffer(c->dummy); cuda_free_buffer(c->ws);
}

static void check(int kind, unsigned context, unsigned base, unsigned T) {
    uint16_t *keys = host((size_t)(context / KPOOL) * DIM * 2);
    float *q = host((size_t)T * QN * 4);
    make_data(kind, context / KPOOL, T, keys, q);
    CudaBuf *qb = buffer(q, (size_t)T * QN * 4), *kb = buffer(keys, (size_t)(context / KPOOL) * DIM * 2);
    Chunk c = make_chunk(context, base, T, qb, kb, 0);
    const size_t n = (size_t)T * c.words;
    unsigned *want = host(n * 4), *got = host(n * 4), *guard = host(n * 4);
    for (size_t i = 0; i < n; i++) guard[i] = 0x5AA5C33Cu ^ (unsigned)i;
    cuda_upload(ctx, c.mask, guard, n * 4);
    CudaCmd *cmd = cuda_begin_command(ctx);
    record_old(cmd, &c);
    finish(cmd);
    cuda_download(ctx, c.mask, want, n * 4);
    cuda_upload(ctx, c.mask, guard, n * 4);
    cmd = cuda_begin_command(ctx);
    for (unsigned i = 0; i < 6; i++) record_top(cmd, &c, i);
    finish(cmd);
    cuda_download(ctx, c.mask, got, n * 4);
    unsigned *ws = host((3 * 2048 + 128) * 4);
    cuda_download(ctx, c.ws, ws, (3 * 2048 + 128) * 4);
    unsigned flagged = 0, most = 0, longest = 0;
    double pairs = 0, listed = 0;
    for (unsigned t = 0; t < T; t++) { flagged += ws[4096 + t]; pairs += ws[2048 + t]; if (ws[2048 + t] > most) most = ws[2048 + t]; }
    for (unsigned i = 0; i < ceil_div(T, 16); i++) { listed += ws[6144 + i]; if (ws[6144 + i] > longest) longest = ws[6144 + i]; }
    size_t differ = 0, first = 0;
    for (size_t i = 0; i < n; i++) if (want[i] != got[i]) { if (!differ) first = i; differ++; }
    printf("%s %s, context %u, position %u, %u tokens: %.0f pairs a token (most %u), %.0f blocks a tile (most %u), %u tokens in full\n",
           differ ? "FAIL" : "PASS", kind_names[kind], context, base, T, pairs / T, most, listed / ceil_div(T, 16), longest, flagged);
    fflush(stdout);
    if (differ) {
        const unsigned t = (unsigned)(first / c.words);
        fprintf(stderr, "%zu of %zu mask words differ, first token %u word %zu: %08x, was %08x; guess %g, %u pairs, flag %u\n",
                differ, n, t, first % c.words, got[first], want[first], *(float *)&ws[t], ws[2048 + t], ws[4096 + t]);
        fail("the selections differ");
    }
    cases++;
    free_chunk(&c);
    cuda_free_buffer(qb); cuda_free_buffer(kb);
    free(keys); free(q); free(want); free(got); free(guard); free(ws);
}

static double time_launches(const Chunk *c, int launch) { // launch < 0: the old path; 6: every new launch
    double best = 1e30;
    enum { N = 4 };
    for (int rep = 0; rep < 5; rep++) {
        const double t0 = now_us();
        CudaCmd *cmd = cuda_begin_command(ctx);
        for (int k = 0; k < N; k++) {
            if (launch < 0) record_old(cmd, c);
            else if (launch == 6) for (unsigned i = 0; i < 6; i++) record_top(cmd, c, i);
            else record_top(cmd, c, (unsigned)launch);
        }
        finish(cmd);
        const double us = (now_us() - t0) / N;
        if (rep && us < best) best = us;
    }
    return best;
}

int main(int argc, char **argv) {
    src = source();
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    p_score = pipeline("qwen4_qsa_score_wmma_k8");
    p_select = pipeline("qwen4_qsa_select");
    for (unsigned i = 0; i < 6; i++) {
        char name[64];
        snprintf(name, sizeof name, "qwen4_qsa_top_%s", top_names[i]);
        p_top[i] = pipeline(name);
    }
    if (argc < 2 || strcmp(argv[1], "time")) {
        for (int kind = 0; kind < KINDS; kind++) {
            check(kind, 65536, 65536 - 2048, 2048);
            check(kind, 262144, 200001, 515);
        }
        check(GAUSS, 32768, 16000, 16);
        check(CLUSTERS, 65536, 40003, 37);
        check(GAUSS, 393216, 393216 - 2048, 2048);
        check(CLUSTERS, 393216, 380001, 2047);
        check(NEGATIVE, 524288, 524288 - 130, 130);
        check(CLUSTERS, 1048576, 1048576 - 2048, 2048);
        check(COPIES, 1048576, 1000000, 64);
        listed_max = 1024; // too few: every tile that lists more takes qwen4_qsa_top_full
        check(CLUSTERS, 131072, 100001, 200);
        listed_max = 0;
        printf("PASS %u cases: the same selections word for word\n", cases);
    }
    const unsigned contexts[] = {32768, 65536, 131072, 262144, 393216, 524288, 1048576};
    const unsigned most = 1048576 / KPOOL;
    uint16_t *keys = host((size_t)most * DIM * 2);
    float *q = host((size_t)MAX_T * QN * 4);
    make_data(CLUSTERS, most, MAX_T, keys, q);
    CudaBuf *qb = buffer(q, (size_t)MAX_T * QN * 4), *kb = buffer(keys, (size_t)most * DIM * 2);
    printf("\nmicroseconds a layer for a chunk of 2,048 tokens: scores and selection in memory, without; then guess, scan, list, rescore, select, full\n");
    for (unsigned i = 0; i < sizeof contexts / sizeof contexts[0]; i++) {
        Chunk c = make_chunk(contexts[i], contexts[i] - MAX_T, MAX_T, qb, kb, 0);
        const double old = time_launches(&c, -1), top = time_launches(&c, 6);
        printf("%8u tokens: %8.0f %8.0f  %.2fx |", contexts[i], old, top, old / top);
        for (int l = 0; l < 6; l++) {
            // rescore's counters only grow while it repeats alone, so clear them first.
            if (l == 3) { CudaCmd *cmd = cuda_begin_command(ctx); record_top(cmd, &c, 2); finish(cmd); }
            printf(" %6.0f", time_launches(&c, l));
            if (l == 3) { CudaCmd *cmd = cuda_begin_command(ctx); record_top(cmd, &c, 2); record_top(cmd, &c, 3); finish(cmd); }
        }
        printf("\n");
        fflush(stdout);
        free_chunk(&c);
    }
    return 0;
}
