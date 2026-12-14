// Run only on a GPU test host, from the tree root. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-qkv-select-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qkv_select.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qkv-select
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qkv-select /tmp/zinc-qkv-select-reference.cu [calls]
//
// qwen4_qkv_select: a decode token's Q8_0 Q (with its gate), K and V
// projections and its QSA selection in one launch, against the launches
// decode made before, from the reference source: dmmv_q8_0_fast at 64
// threads for each matrix (and dmmv_multi4 for the three), then
// qwen4_qsa_select. Every word of Q, K, V, the token's mask row and key
// list must match; the guard words after each projection and the next
// token's mask and list rows must keep their values. Also the kernel with
// select = 0 followed by the reference selection. Cases: Qwen4's shape
// (2,048 inputs; 8,192, 512 and 512 rows) at selections from keep-all to the
// split threshold, with many tied scores and with distinct ones; row tails
// and a K loop that ends part-way; activations of mixed scale with exact
// zeros, weights with zero, subnormal and large scales. Then us per decode
// step for Qwen4's shape, separate against merged, the weights cycled past
// the cache.
#include "cuda_shim.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned t0, base, kpool, n_top, stride, words, with_list, list_stride; } SelPush;
typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned K; unsigned rows[4]; unsigned types[4]; } MultiPush;
typedef struct { unsigned K; unsigned rows[3]; unsigned select; SelPush sel; } QkvSelPush;
enum { KPOOL = 4, NTOP = 512, STRIDE = 65536, WORDS = STRIDE / 32, LSTRIDE = 1 + NTOP * KPOOL + KPOOL - 1, COPIES = 6, GUARD = 64 };

static void die(const char *w) { fprintf(stderr, "FAIL: %s (%s)\n", w, cuda_last_error()); exit(1); }
static char *slurp(const char *p) {
    FILE *f = fopen(p, "rb");
    if (!f) die(p);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc(n + 1);
    if (!s || fread(s, 1, n, f) != (size_t)n) die("read");
    s[n] = 0;
    fclose(f);
    return s;
}
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) { g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17; return (uint32_t)(g_rng >> 16); }
static float normal(void) { float s = 0; for (int i = 0; i < 12; i++) s += (rnd() & 0xffff) / 65536.0f; return s - 6.0f; }
// Activations of mixed scale, one in eight an exact zero (signed).
static float activation(void) {
    const uint32_t r = rnd() % 8;
    if (r == 0) return (rnd() & 1) ? -0.0f : 0.0f;
    static const float scale[4] = {1.0f / 4096, 1.0f / 16, 1.0f, 64.0f};
    return normal() * scale[rnd() % 4];
}
// Block scales: mostly ordinary, some zero, subnormal or large halves.
static uint16_t block_scale(void) {
    const uint32_t r = rnd() % 32;
    if (r == 0) return 0;
    if (r == 1) return (uint16_t)(1 + rnd() % 0x3ff);                 // subnormal
    if (r == 2) return (uint16_t)(0x5800 + rnd() % 0x800);            // 128 .. 512
    return (uint16_t)((rnd() & 0x8000) | (0x1400 + rnd() % 0x1000)); // 2^-10 .. 2^-6, either sign
}
static void *host(size_t n) { void *p = malloc(n ? n : 1); if (!p) die("host"); return p; }
static unsigned char *q8(unsigned rows, unsigned K, size_t *bytes) {
    *bytes = (size_t)rows * (K / 32) * 34;
    unsigned char *w = host(*bytes);
    for (size_t b = 0; b < (size_t)rows * (K / 32); b++) {
        const uint16_t d = block_scale();
        memcpy(w + b * 34, &d, 2);
        for (int k = 0; k < 32; k++) w[b * 34 + 2 + k] = (unsigned char)(signed char)((int)(rnd() % 255) - 127);
    }
    return w;
}
static CudaBuf *buf(CudaCtx *c, const void *h, size_t n) {
    CudaBuf *b = cuda_create_buffer(c, n);
    if (!b) die("alloc");
    if (h) cuda_upload(c, b, h, n);
    return b;
}
static double now_us(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e6 + t.tv_nsec / 1e3; }

typedef struct { CudaCtx *ctx; CudaPipe *fast, *multi, *sel, *merged; } Build;
typedef struct { CudaBuf *w[3][COPIES], *x, *y[3], *scores, *mask, *list; } Dev;
typedef struct { unsigned K, rows[3]; } Shape;

static void upload_all(Build *b, Dev *d, const Shape *sh, unsigned char *const w[3][COPIES], const size_t wb[3], const float *x, const float *scores) {
    for (int s = 0; s < 3; s++)
        for (int c = 0; c < COPIES; c++) d->w[s][c] = w[s][c] ? buf(b->ctx, w[s][c], wb[s]) : NULL;
    d->x = buf(b->ctx, x, (size_t)sh->K * 4);
    for (int s = 0; s < 3; s++) d->y[s] = buf(b->ctx, NULL, ((size_t)sh->rows[s] + GUARD) * 4);
    d->scores = buf(b->ctx, scores, (size_t)STRIDE * 4);
    d->mask = buf(b->ctx, NULL, (size_t)2 * WORDS * 4);  // rows t and t + 1: the second must stay untouched
    d->list = buf(b->ctx, NULL, (size_t)2 * LSTRIDE * 4);
}
static void free_all(Dev *d) {
    for (int s = 0; s < 3; s++)
        for (int c = 0; c < COPIES; c++) if (d->w[s][c]) cuda_free_buffer(d->w[s][c]);
    cuda_free_buffer(d->x);
    for (int s = 0; s < 3; s++) cuda_free_buffer(d->y[s]);
    cuda_free_buffer(d->scores); cuda_free_buffer(d->mask); cuda_free_buffer(d->list);
}
static void fill(Build *b, Dev *d, const Shape *sh) {
    const size_t n = (size_t)2 * LSTRIDE * 4 + (size_t)2 * WORDS * 4 + ((size_t)8192 + GUARD) * 4;
    unsigned char *junk = host(n);
    memset(junk, 0x5a, n);
    for (int s = 0; s < 3; s++) cuda_upload(b->ctx, d->y[s], junk, ((size_t)sh->rows[s] + GUARD) * 4);
    cuda_upload(b->ctx, d->mask, junk, (size_t)2 * WORDS * 4);
    cuda_upload(b->ctx, d->list, junk, (size_t)2 * LSTRIDE * 4);
    free(junk);
}
static size_t snap(Build *b, Dev *d, const Shape *sh, unsigned *o) {
    size_t k = 0;
    for (int s = 0; s < 3; s++) { cuda_download(b->ctx, d->y[s], o + k, ((size_t)sh->rows[s] + GUARD) * 4); k += sh->rows[s] + GUARD; }
    cuda_download(b->ctx, d->mask, o + k, (size_t)2 * WORDS * 4); k += 2 * WORDS;
    cuda_download(b->ctx, d->list, o + k, (size_t)2 * LSTRIDE * 4); k += 2 * LSTRIDE;
    return k;
}
// mode 0: dmmv_q8_0_fast x 3 + select; 1: dmmv_multi4 + select; 2: qwen4_qkv_select; 3: qwen4_qkv_select rows + select.
static void record(Build *b, CudaCmd *cm, Dev *d, const Shape *sh, const SelPush *sp, int mode, int c) {
    if (mode == 0) {
        for (int s = 0; s < 3; s++) {
            DmmvPush p = {sh->rows[s], sh->K, 0, 0, 0, 0};
            uint32_t g[3] = {sh->rows[s], 1, 1}, bl[3] = {64, 1, 1};
            CudaBuf *bb[3] = {d->w[s][c], d->x, d->y[s]};
            cuda_dispatch(cm, b->fast, g, bl, bb, 3, &p, sizeof p, 0);
        }
    } else if (mode == 1) {
        MultiPush p = {sh->K, {sh->rows[0], sh->rows[1], sh->rows[2], 0}, {0, 0, 0, 0}};
        uint32_t g[3] = {sh->rows[0] + sh->rows[1] + sh->rows[2], 1, 1}, bl[3] = {64, 1, 1};
        CudaBuf *bb[9] = {d->w[0][c], d->w[1][c], d->w[2][c], d->w[2][c], d->x, d->y[0], d->y[1], d->y[2], d->y[2]};
        cuda_dispatch(cm, b->multi, g, bl, bb, 9, &p, sizeof p, 0);
    } else {
        const unsigned select = mode == 2;
        QkvSelPush p = {sh->K, {sh->rows[0], sh->rows[1], sh->rows[2]}, select, *sp};
        const unsigned total = sh->rows[0] + sh->rows[1] + sh->rows[2];
        uint32_t g[3] = {select + (total + 3) / 4, 1, 1}, bl[3] = {256, 1, 1};
        CudaBuf *bb[10] = {d->w[0][c], d->w[1][c], d->w[2][c], d->x, d->y[0], d->y[1], d->y[2], d->scores, d->mask, d->list};
        cuda_dispatch(cm, b->merged, g, bl, bb, 10, &p, sizeof p, 0);
        if (select) return;
    }
    uint32_t g[3] = {1, 1, 1}, bl[3] = {256, 1, 1};
    CudaBuf *bb[3] = {d->scores, d->mask, d->list};
    cuda_dispatch(cm, b->sel, g, bl, bb, 3, sp, sizeof *sp, 0);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: validate-rocm-qkv-select <reference kernels.cu> [calls]\n"); return 2; }
    const unsigned calls = argc > 2 ? (unsigned)atoi(argv[2]) : 600;
    char *rsrc = slurp(argv[1]), *csrc = slurp("src/shaders/cuda/kernels.cu");
    Build ref = {cuda_init(0), 0, 0, 0, 0}, cur = {cuda_init(0), 0, 0, 0, 0};
    if (!ref.ctx || !cur.ctx) die("init");
    if (!(ref.fast = cuda_create_pipeline(ref.ctx, rsrc, "dmmv_q8_0_fast", NULL, 0))) die("dmmv_q8_0_fast");
    if (!(ref.multi = cuda_create_pipeline(ref.ctx, rsrc, "dmmv_multi4", NULL, 0))) die("dmmv_multi4");
    if (!(ref.sel = cuda_create_pipeline(ref.ctx, rsrc, "qwen4_qsa_select", NULL, 0))) die("qwen4_qsa_select");
    if (!(cur.sel = cuda_create_pipeline(cur.ctx, csrc, "qwen4_qsa_select", NULL, 0))) die("qwen4_qsa_select (this tree)");
    if (!(cur.merged = cuda_create_pipeline(cur.ctx, csrc, "qwen4_qkv_select", NULL, 0))) die("qwen4_qkv_select");
    const Shape shapes[] = {
        {2048, {8192, 512, 512}},  // Qwen4: Q with its gate, K, V
        {1056, {8190, 510, 514}},  // row tails, and a K loop that ends mid-way (33 blocks)
        {4096, {64, 4, 8}},
    };
    // Positions: keep-all (512 blocks), just past it, r4-like, longer, the split threshold's edge.
    const unsigned positions[] = {2051, 2100, 4095, 16383, 65535};
    int fail = 0;
    unsigned compared = 0;
    for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        const Shape *sh = &shapes[si];
        unsigned char *w[3][COPIES];
        size_t wb[3];
        for (int s = 0; s < 3; s++)
            for (int c = 0; c < COPIES; c++) w[s][c] = si == 0 || c < 2 ? q8(sh->rows[s], sh->K, &wb[s]) : NULL;
        float *x = host((size_t)sh->K * 4);
        for (unsigned i = 0; i < sh->K; i++) x[i] = activation();
        for (size_t pi = 0; pi < sizeof positions / sizeof positions[0]; pi++)
            for (int ties = 0; ties < 2; ties++) {
                if (si > 0 && pi != 1 && pi != 3) continue;
                const unsigned pos = positions[pi], nv = (pos + 1) / KPOOL;
                float *scores = host((size_t)STRIDE * 4);
                for (unsigned i = 0; i < STRIDE; i++)
                    scores[i] = i < nv ? (ties ? (float)(rnd() % 1024) / 64.0f : (float)(rnd() % 8000000) / 1000.0f) : 0.0f;
                SelPush sp = {0, pos, KPOOL, NTOP, STRIDE, WORDS, 1, LSTRIDE};
                Dev dr, dc;
                upload_all(&ref, &dr, sh, w, wb, x, scores);
                upload_all(&cur, &dc, sh, w, wb, x, scores);
                const size_t words = (size_t)sh->rows[0] + sh->rows[1] + sh->rows[2] + 3 * GUARD + 2 * WORDS + 2 * LSTRIDE;
                unsigned *want = host(words * 4), *got = host(words * 4);
                for (int c = 0; c < 2; c++) {
                    fill(&ref, &dr, sh);
                    CudaCmd *cm = cuda_begin_command(ref.ctx);
                    record(&ref, cm, &dr, sh, &sp, 0, c);
                    cuda_commit_and_wait(cm);
                    if (*cuda_last_error()) die("reference launch");
                    snap(&ref, &dr, sh, want);
                    // The reference's dmmv_multi4, then this tree's merged kernel with and without the selection.
                    for (int mode = 1; mode <= 3; mode++) {
                        Build *b = mode == 1 ? &ref : &cur;
                        Dev *d = mode == 1 ? &dr : &dc;
                        fill(b, d, sh);
                        cm = cuda_begin_command(b->ctx);
                        record(b, cm, d, sh, &sp, mode, c);
                        cuda_commit_and_wait(cm);
                        if (*cuda_last_error()) die("launch");
                        snap(b, d, sh, got);
                        compared++;
                        if (memcmp(want, got, words * 4)) {
                            size_t i = 0;
                            while (want[i] == got[i]) i++;
                            fprintf(stderr, "MISMATCH K %u rows %u/%u/%u pos %u ties %d copy %d mode %d: word %zu (%08x vs %08x)\n", sh->K,
                                    sh->rows[0], sh->rows[1], sh->rows[2], pos, ties, c, mode, i, want[i], got[i]);
                            fail = 1;
                        }
                    }
                }
                free(want); free(got);
                // Timing: Qwen4's shape, separate (dmmv_multi4 + select) against merged.
                if (si == 0 && ties == 0 && (pi == 1 || pi == 3 || pi == 4)) {
                    double best[2] = {1e30, 1e30};
                    for (int rep = 0; rep < 4; rep++)
                        for (int f = 0; f < 2; f++) {
                            Build *b = f ? &cur : &ref;
                            Dev *d = f ? &dc : &dr;
                            const double t0 = now_us();
                            CudaCmd *cm = cuda_begin_command(b->ctx);
                            for (unsigned k = 0; k < calls; k++) record(b, cm, d, sh, &sp, f ? 2 : 1, (int)(k % COPIES));
                            cuda_commit_and_wait(cm);
                            if (*cuda_last_error()) die("timed launch");
                            const double per = (now_us() - t0) / calls;
                            if (rep > 0 && per < best[f]) best[f] = per;
                        }
                    printf("  position %u (%u blocks): us per step, dmmv_multi4 + qwen4_qsa_select %.2f, qwen4_qkv_select %.2f\n", pos, nv, best[0], best[1]);
                }
                free_all(&dr); free_all(&dc); free(scores);
            }
        printf("K %u, rows %u/%u/%u: compared\n", sh->K, sh->rows[0], sh->rows[1], sh->rows[2]);
        fflush(stdout);
        for (int s = 0; s < 3; s++)
            for (int c = 0; c < COPIES; c++) free(w[s][c]);
        free(x);
    }
    if (fail) { printf("FAIL\n"); return 1; }
    printf("PASS: %u comparisons, word for word, against the reference's dmmv_q8_0_fast launches and qwen4_qsa_select\n", compared);
    return 0;
}
