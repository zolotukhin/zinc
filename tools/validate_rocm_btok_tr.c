// Run only on a GPU test host. No model is loaded. From the tree root:
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-btok-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_btok_tr.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-btok-tr
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-btok-tr /tmp/zinc-btok-reference.cu [calls]
//
// The B-token kernels' _tr entry points (ZINC_BTOK_TR): dmmv_q8_0_btok<B>_tr,
// dmmv_q8_0_btok<B>_r4_tr, dmmv_multi4_btok<B>_tr, dmmv_bf16_btok<B>_tr (at
// 64 and 256 threads) and qwen4_hc_up_mix_tok<B>_tr for B = 2..8, and their
// templates at B = 1, instantiated here. Every output word, guards included,
// must match the reference source's one-token kernel token by token
// (dmmv_q8_0_fast, dmmv_multi4, dmmv_bf16 at the same block size,
// qwen4_hc_up_mix) and, from B = 2, its B-token kernel. This tree's B-token
// kernels without _tr must match the reference's as well. Then it times the
// reference's B-token kernels against the _tr ones on Qwen4's shapes,
// alternating them, with the weights cycled over copies past 160 MB.
// The eight-token kernels over activations in LDS (dmmv_q8_0_btok8_r4x4,
// dmmv_multi4_btok8_x4; ZINC_BTOK_LDS) are checked the same way at B = 8
// and timed against the reference's and the _tr four-row kernels.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned K; unsigned rows[4]; unsigned types[4]; } MultiPush;
typedef struct { unsigned n, hc, rank, stride, wtype; } UpMixPush;
enum { BMAX = 8, GUARD = 64 };
static const unsigned guard = 0x7FC0DEADu;
static int g_fail = 0;
static unsigned g_checks = 0;

// The _tr templates at one token.
static const char *one_token_entries =
    "\nextern \"C\" __global__ void btok_tr1_q8(const unsigned char* a, const float* x, float* y, DmmvPush pc) {"
    " dmmv_q8_0_btok_impl<1, true>(a, x, y, pc); }\n"
    "extern \"C\" __global__ void __launch_bounds__(64) btok_tr1_r4(const unsigned char* a, const float* x, float* y, DmmvPush pc) {"
    " dmmv_q8_0_btok_rows_impl<1, 4, true>(a, x, y, pc); }\n"
    "extern \"C\" __global__ void __launch_bounds__(64) btok_tr1_m4(const unsigned char* w0, const unsigned char* w1,"
    " const unsigned char* w2, const unsigned char* w3, const float* x, float* y0, float* y1, float* y2, float* y3,"
    " DmmvMultiPush pc) { dmmv_multi4_btok_impl<1, true>(w0, w1, w2, w3, x, y0, y1, y2, y3, pc); }\n"
    "extern \"C\" __global__ void btok_tr1_bf16(const unsigned short* w, const float* x, float* y, DmmvPush pc) {"
    " dmmv_bf16_btok_impl<1, true>(w, x, y, pc); }\n"
    "extern \"C\" __global__ void btok_tr1_up_mix(const unsigned char* w, float* lo, const float* xn, float* mixed, float* acc,"
    " Qwen4UpMixPush pc) { qwen4_hc_up_mix_tok_impl<1, true>(w, lo, xn, mixed, acc, pc); }\n";

static void die(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static char *slurp(const char *name, const char *append) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) die("open source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) die("source size");
    const size_t extra = append ? strlen(append) : 0;
    char *s = malloc((size_t)n + extra + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) die("read source");
    fclose(f);
    memcpy(s + n, append ? append : "", extra);
    s[(size_t)n + extra] = 0;
    return s;
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) die("host allocation");
    return p;
}
static CudaBuf *buf(CudaCtx *ctx, const void *data, size_t bytes) {
    CudaBuf *p = cuda_create_buffer(ctx, bytes);
    if (!p) die("device allocation");
    if (data) cuda_upload(ctx, p, data, bytes);
    return p;
}
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static float normal(void) {
    const float u1 = ((rnd() >> 8) + 0.5f) / 16777216.0f, u2 = ((rnd() >> 8) + 0.5f) / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
static uint16_t to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int e = (int)((u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return sign;
    uint32_t m = u & 0x7fffffu, h = ((uint32_t)e << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}
// rows x K weights: Q8_0 (34-byte blocks of 32) or BF16.
static unsigned char *weights(unsigned rows, unsigned K, int bf16, size_t *bytes) {
    *bytes = bf16 ? (size_t)rows * K * 2 : (size_t)rows * (K / 32) * 34;
    unsigned char *w = host(*bytes);
    if (bf16) {
        for (size_t i = 0; i < (size_t)rows * K; i++) {
            float f = 0.05f * normal(); uint32_t u; memcpy(&u, &f, 4);
            w[2 * i] = (unsigned char)(u >> 16); w[2 * i + 1] = (unsigned char)(u >> 24);
        }
    } else {
        for (size_t b = 0; b < (size_t)rows * (K / 32); b++) {
            const uint16_t d = to_f16(0.002f + 0.02f * (rnd() & 0xffff) / 65536.0f);
            w[34 * b] = (unsigned char)d; w[34 * b + 1] = (unsigned char)(d >> 8);
            for (int k = 0; k < 32; k++) w[34 * b + 2 + k] = (unsigned char)(int8_t)((int)(rnd() % 255) - 127);
        }
    }
    return w;
}
static float *acts(size_t n) {
    float *x = host(n * 4);
    for (size_t i = 0; i < n; i++) x[i] = normal();
    return x;
}

typedef struct { CudaCtx *ctx; const char *src; } Build;
static CudaPipe *pipe_of(Build *b, const char *name) {
    CudaPipe *p = cuda_create_pipeline(b->ctx, b->src, name, NULL, 0);
    if (!p) { fprintf(stderr, "no kernel %s\n", name); die("compile"); }
    return p;
}
static double now_us(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static unsigned ncopies(size_t wb) {
    size_t n = (160u << 20) / (wb ? wb : 1) + 1;
    return n > 16 ? 16 : (unsigned)n;
}
// One launch, or `calls` back to back over `nw` weight sets (each nwb
// buffers at bufs[0..nwb)); the best microseconds per call of 3 batches.
static double launch(Build *b, CudaPipe *p, unsigned gx, unsigned gy, unsigned bx, CudaBuf **bufs, unsigned nb,
                     CudaBuf *(*wsets)[4], unsigned nw, unsigned nwb, const void *push, size_t ps, unsigned calls) {
    unsigned grid[3] = {gx, gy, 1}, block[3] = {bx, 1, 1};
    if (calls <= 1) {
        CudaCmd *cmd = cuda_begin_command(b->ctx);
        cuda_dispatch(cmd, p, grid, block, bufs, nb, push, ps, 0);
        cuda_commit_and_wait(cmd);
        if (*cuda_last_error()) die("launch");
        return 0;
    }
    CudaBuf *keep[4];
    memcpy(keep, bufs, nwb * sizeof *bufs);
    double best = 1e30;
    for (int k = 0; k < 4; k++) {
        const double a = now_us();
        CudaCmd *cmd = cuda_begin_command(b->ctx);
        for (unsigned i = 0; i < calls; i++) {
            memcpy(bufs, wsets[i % nw], nwb * sizeof *bufs);
            cuda_dispatch(cmd, p, grid, block, bufs, nb, push, ps, 0);
        }
        cuda_commit_and_wait(cmd);
        const double per = (now_us() - a) / calls;
        if (*cuda_last_error()) die("launch");
        if (k > 0 && per < best) best = per;
    }
    memcpy(bufs, keep, nwb * sizeof *bufs);
    return best;
}
static void same(const unsigned *want, const unsigned *got, size_t n, const char *what) {
    g_checks++;
    if (!memcmp(want, got, n * 4)) return;
    size_t i = 0;
    while (want[i] == got[i]) i++;
    fprintf(stderr, "MISMATCH %s: word %zu of %zu (%08x, want %08x)\n", what, i, n, got[i], want[i]);
    g_fail = 1;
}

// ---- Q8_0 and BF16 matvecs (DmmvPush) ---------------------------------------
// y is token-major [B, M] after y_off bytes, then GUARD words; x after x_off.
typedef struct { unsigned M, K, x_off, y_off, acc; int bf16; unsigned char *w; size_t wb; } MvCase;
static size_t mv_words(const MvCase *c, unsigned B) { return c->y_off / 4 + (size_t)B * c->M + GUARD; }
static double run_mv(Build *b, CudaPipe *p, unsigned gx, unsigned gy, unsigned threads, const MvCase *c, unsigned B,
                     const float *x, const float *y0, unsigned *out, unsigned calls) {
    const size_t xn = c->x_off / 4 + (size_t)B * c->K, yn = mv_words(c, B);
    float *xh = host(xn * 4);
    for (size_t i = 0; i < c->x_off / 4; i++) xh[i] = 1e30f;
    memcpy(xh + c->x_off / 4, x, (size_t)B * c->K * 4);
    unsigned *yh = host(yn * 4);
    for (size_t i = 0; i < yn; i++) yh[i] = guard;
    memcpy(yh + c->y_off / 4, y0, (size_t)B * c->M * 4);
    const unsigned nw = calls > 1 ? ncopies(c->wb) : 1;
    CudaBuf *w[16][4];
    for (unsigned i = 0; i < nw; i++) w[i][0] = buf(b->ctx, c->w, c->wb);
    CudaBuf *bx = buf(b->ctx, xh, xn * 4), *by = buf(b->ctx, yh, yn * 4);
    CudaBuf *bufs[] = {w[0][0], bx, by};
    DmmvPush push = {c->M, c->K, 0, c->x_off, c->y_off, c->acc};
    const double us = launch(b, p, gx, gy, threads, bufs, 3, w, nw, 1, &push, sizeof push, calls);
    if (out) cuda_download(b->ctx, by, out, yn * 4);
    for (unsigned i = 0; i < nw; i++) cuda_free_buffer(w[i][0]);
    cuda_free_buffer(bx); cuda_free_buffer(by); free(xh); free(yh);
    return us;
}

// ---- dmmv_multi4 --------------------------------------------------------------
typedef struct { unsigned K, rows[4], types[4]; unsigned char *w[4]; size_t wb[4]; } M4Case;
static size_t m4_words(const M4Case *c, unsigned B) {
    size_t n = 0;
    for (int s = 0; s < 4; s++) n += (size_t)B * c->rows[s] + GUARD;
    return n;
}
// one_token: dmmv_multi4 per token (grid sum(rows)); else `groups` groups of
// four rows per block (grid ceil(sum(rows) / (4 * groups)), 64 * groups threads).
static double run_m4(Build *b, CudaPipe *p, int one_token, unsigned groups, const M4Case *c, unsigned B, const float *x, unsigned *out,
                     unsigned calls) {
    size_t yn[4], total = m4_words(c, B), wsum = 0, off = 0;
    for (int s = 0; s < 4; s++) { yn[s] = (size_t)B * c->rows[s] + GUARD; wsum += c->wb[s]; }
    unsigned *init = host(total * 4);
    for (size_t i = 0; i < total; i++) init[i] = guard;
    const unsigned nw = calls > 1 ? ncopies(wsum) : 1, rows = c->rows[0] + c->rows[1] + c->rows[2] + c->rows[3];
    CudaBuf *w[16][4], *y[4], *bx = buf(b->ctx, x, (size_t)B * c->K * 4);
    for (unsigned k = 0; k < nw; k++)
        for (int s = 0; s < 4; s++) w[k][s] = buf(b->ctx, c->wb[s] ? c->w[s] : NULL, c->wb[s] ? c->wb[s] : 4);
    for (int s = 0; s < 4; s++) { y[s] = buf(b->ctx, init + off, yn[s] * 4); off += yn[s]; }
    MultiPush mp = {c->K, {c->rows[0], c->rows[1], c->rows[2], c->rows[3]}, {c->types[0], c->types[1], c->types[2], c->types[3]}};
    double us = 0;
    if (one_token) {
        memcpy(out, init, total * 4);
        for (unsigned t = 0; t < B; t++) {
            CudaBuf *x1 = buf(b->ctx, x + (size_t)t * c->K, (size_t)c->K * 4), *y1[4];
            for (int s = 0; s < 4; s++) y1[s] = buf(b->ctx, NULL, (size_t)c->rows[s] * 4 + 4);
            CudaBuf *bufs[] = {w[0][0], w[0][1], w[0][2], w[0][3], x1, y1[0], y1[1], y1[2], y1[3]};
            launch(b, p, rows, 1, 64, bufs, 9, w, 1, 4, &mp, sizeof mp, 1);
            off = 0;
            for (int s = 0; s < 4; s++) {
                if (c->rows[s]) cuda_download(b->ctx, y1[s], out + off + (size_t)t * c->rows[s], (size_t)c->rows[s] * 4);
                off += yn[s];
                cuda_free_buffer(y1[s]);
            }
            cuda_free_buffer(x1);
        }
    } else {
        CudaBuf *bufs[] = {w[0][0], w[0][1], w[0][2], w[0][3], bx, y[0], y[1], y[2], y[3]};
        us = launch(b, p, (rows / 4 + groups - 1) / groups, 1, 64 * groups, bufs, 9, w, nw, 4, &mp, sizeof mp, calls);
        if (out) {
            off = 0;
            for (int s = 0; s < 4; s++) { cuda_download(b->ctx, y[s], out + off, yn[s] * 4); off += yn[s]; }
        }
    }
    for (unsigned k = 0; k < nw; k++)
        for (int s = 0; s < 4; s++) cuda_free_buffer(w[k][s]);
    for (int s = 0; s < 4; s++) cuda_free_buffer(y[s]);
    cuda_free_buffer(bx); free(init);
    return us;
}

// ---- qwen4_hc_up_mix ----------------------------------------------------------
// Outputs mixed [B*n], acc [B*n] and lo [B*stride], each followed by GUARD words.
typedef struct { UpMixPush pc; unsigned char *w; size_t wb; } UmCase;
static size_t um_words(const UmCase *c, unsigned B) { return 2 * ((size_t)B * c->pc.n + GUARD) + (size_t)B * c->pc.stride + GUARD; }
// gy: B for the one-token kernel, else 1.
static double run_um(Build *b, CudaPipe *p, unsigned gy, const UmCase *c, unsigned B, const float *lo, const float *xn,
                     unsigned *out, unsigned calls) {
    const size_t nm = (size_t)B * c->pc.n + GUARD, nl = (size_t)B * c->pc.stride + GUARD, nx = (size_t)B * c->pc.hc * c->pc.n;
    const size_t ng = nm > nl ? nm : nl;
    unsigned *g = host(ng * 4);
    for (size_t i = 0; i < ng; i++) g[i] = guard;
    float *loh = host(nl * 4);
    memcpy(loh, lo, (size_t)B * c->pc.stride * 4);
    for (size_t i = (size_t)B * c->pc.stride; i < nl; i++) memcpy(loh + i, &guard, 4);
    const unsigned nw = calls > 1 ? ncopies(c->wb) : 1;
    CudaBuf *w[16][4];
    for (unsigned i = 0; i < nw; i++) w[i][0] = buf(b->ctx, c->w, c->wb);
    CudaBuf *bl = buf(b->ctx, loh, nl * 4), *bx = buf(b->ctx, xn, nx * 4), *bm = buf(b->ctx, g, nm * 4), *ba = buf(b->ctx, g, nm * 4);
    CudaBuf *bufs[] = {w[0][0], bl, bx, bm, ba};
    const double us = launch(b, p, (c->pc.n + 7) / 8, gy, 256, bufs, 5, w, nw, 1, &c->pc, sizeof c->pc, calls);
    if (out) {
        cuda_download(b->ctx, bm, out, nm * 4);
        cuda_download(b->ctx, ba, out + nm, nm * 4);
        cuda_download(b->ctx, bl, out + 2 * nm, nl * 4);
    }
    for (unsigned i = 0; i < nw; i++) cuda_free_buffer(w[i][0]);
    cuda_free_buffer(bl); cuda_free_buffer(bx); cuda_free_buffer(bm); cuda_free_buffer(ba);
    free(g); free(loh);
    return us;
}

#define N(a) (sizeof(a) / sizeof((a)[0]))
static void name_of(char *nm, size_t n, const char *base, unsigned B, const char *suffix, const char *one) {
    if (B == 1) snprintf(nm, n, "%s", one);
    else snprintf(nm, n, "%s%u%s", base, B, suffix);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: validate-rocm-btok-tr <reference kernels.cu> [calls]\n"); return 2; }
    const unsigned calls = argc > 2 ? (unsigned)atoi(argv[2]) : 100;
    Build ref = {cuda_init(0), slurp(argv[1], NULL)}, cur = {cuda_init(0), slurp("src/shaders/cuda/kernels.cu", one_token_entries)};
    if (!ref.ctx || !cur.ctx) die("GPU init");
    CudaPipe *q1 = pipe_of(&ref, "dmmv_q8_0_fast"), *m1 = pipe_of(&ref, "dmmv_multi4"), *b1 = pipe_of(&ref, "dmmv_bf16"),
             *u1 = pipe_of(&ref, "qwen4_hc_up_mix");

    // Qwen4's shapes (Q, wo and SSM out, HC down, K and V), a row count that
    // is not a multiple of 4 with offsets, and a block count with a tail.
    MvCase qc[] = {{.M = 8192, .K = 2048}, {.M = 2048, .K = 4096, .acc = 1}, {.M = 2050, .K = 2048, .x_off = 256, .y_off = 128},
                   {.M = 260, .K = 8192}, {.M = 512, .K = 2048}, {.M = 66, .K = 2080}};
    // HC down, the QSA projections, SSM alpha/beta, and an unaligned shape.
    MvCase bc[] = {{.M = 260, .K = 8192, .bf16 = 1}, {.M = 512, .K = 2048, .bf16 = 1}, {.M = 128, .K = 2048, .acc = 1, .bf16 = 1},
                   {.M = 32, .K = 2048, .bf16 = 1}, {.M = 67, .K = 1030, .x_off = 8, .y_off = 16, .bf16 = 1}};
    for (unsigned i = 0; i < N(qc); i++) qc[i].w = weights(qc[i].M, qc[i].K, 0, &qc[i].wb);
    for (unsigned i = 0; i < N(bc); i++) bc[i].w = weights(bc[i].M, bc[i].K, 1, &bc[i].wb);
    // SSM-in (qkv, z, alpha, beta), mixed types, and a missing segment.
    M4Case mc[] = {{.K = 2048, .rows = {8192, 4096, 32, 32}, .types = {0, 0, 1, 1}},
                   {.K = 1024, .rows = {128, 256, 64, 64}, .types = {1, 0, 0, 1}},
                   {.K = 2048, .rows = {8, 4, 0, 4}, .types = {0, 0, 0, 1}}};
    for (unsigned i = 0; i < N(mc); i++)
        for (int s = 0; s < 4; s++) mc[i].w[s] = weights(mc[i].rows[s], mc[i].K, (int)mc[i].types[s], &mc[i].wb[s]);
    UmCase uc[] = {{.pc = {2048, 4, 256, 260, 0}}, {.pc = {2048, 4, 256, 260, 1}}};
    for (unsigned i = 0; i < N(uc); i++) uc[i].w = weights(uc[i].pc.hc * uc[i].pc.n, 256, (int)uc[i].pc.wtype, &uc[i].wb);

    for (unsigned B = 1; B <= BMAX; B++) {
        char nm[96], what[192];
        for (unsigned i = 0; i < N(qc); i++) {
            const MvCase *c = &qc[i];
            float *x = acts((size_t)B * c->K), *y0 = acts((size_t)B * c->M);
            const size_t n = mv_words(c, B);
            unsigned *one = host(n * 4), *got = host(n * 4), *want = host(n * 4);
            run_mv(&ref, q1, c->M, B, 64, c, B, x, y0, one, 1);
            // kind 0: one row per block; 1: four.
            for (int kind = 0; kind < 2; kind++) {
                const unsigned gx = kind ? (c->M + 3) / 4 : c->M;
                name_of(nm, sizeof nm, "dmmv_q8_0_btok", B, kind ? "_r4_tr" : "_tr", kind ? "btok_tr1_r4" : "btok_tr1_q8");
                run_mv(&cur, pipe_of(&cur, nm), gx, 1, 64, c, B, x, y0, got, 1);
                snprintf(what, sizeof what, "%s M=%u K=%u against dmmv_q8_0_fast", nm, c->M, c->K);
                same(one, got, n, what);
                if (B == 1) continue;
                char base[96];
                name_of(base, sizeof base, "dmmv_q8_0_btok", B, kind ? "_r4" : "", "");
                run_mv(&ref, pipe_of(&ref, base), gx, 1, 64, c, B, x, y0, want, 1);
                snprintf(what, sizeof what, "%s M=%u K=%u against the reference's", nm, c->M, c->K);
                same(want, got, n, what);
                run_mv(&cur, pipe_of(&cur, base), gx, 1, 64, c, B, x, y0, got, 1);
                snprintf(what, sizeof what, "this tree's %s M=%u K=%u", base, c->M, c->K);
                same(want, got, n, what);
            }
            if (B == 8) {
                run_mv(&cur, pipe_of(&cur, "dmmv_q8_0_btok8_r4x4"), (c->M + 15) / 16, 1, 256, c, B, x, y0, got, 1);
                snprintf(what, sizeof what, "dmmv_q8_0_btok8_r4x4 M=%u K=%u against dmmv_q8_0_fast", c->M, c->K);
                same(one, got, n, what);
                run_mv(&ref, pipe_of(&ref, "dmmv_q8_0_btok8_r4"), (c->M + 3) / 4, 1, 64, c, B, x, y0, want, 1);
                snprintf(what, sizeof what, "dmmv_q8_0_btok8_r4x4 M=%u K=%u against the reference's r4", c->M, c->K);
                same(want, got, n, what);
            }
            free(x); free(y0); free(one); free(got); free(want);
        }
        for (unsigned i = 0; i < N(bc); i++) {
            const MvCase *c = &bc[i];
            float *x = acts((size_t)B * c->K), *y0 = acts((size_t)B * c->M);
            const size_t n = mv_words(c, B);
            unsigned *one = host(n * 4), *got = host(n * 4), *want = host(n * 4);
            for (unsigned threads = 64; threads <= 256; threads *= 4) {
                run_mv(&ref, b1, c->M, B, threads, c, B, x, y0, one, 1);
                name_of(nm, sizeof nm, "dmmv_bf16_btok", B, "_tr", "btok_tr1_bf16");
                run_mv(&cur, pipe_of(&cur, nm), c->M, 1, threads, c, B, x, y0, got, 1);
                snprintf(what, sizeof what, "%s M=%u K=%u, %u threads, against dmmv_bf16", nm, c->M, c->K, threads);
                same(one, got, n, what);
                if (B == 1) continue;
                char base[96];
                name_of(base, sizeof base, "dmmv_bf16_btok", B, "", "");
                run_mv(&ref, pipe_of(&ref, base), c->M, 1, threads, c, B, x, y0, want, 1);
                snprintf(what, sizeof what, "%s M=%u K=%u, %u threads, against the reference's", nm, c->M, c->K, threads);
                same(want, got, n, what);
                run_mv(&cur, pipe_of(&cur, base), c->M, 1, threads, c, B, x, y0, got, 1);
                snprintf(what, sizeof what, "this tree's %s M=%u K=%u, %u threads", base, c->M, c->K, threads);
                same(want, got, n, what);
            }
            free(x); free(y0); free(one); free(got); free(want);
        }
        for (unsigned i = 0; i < N(mc); i++) {
            const M4Case *c = &mc[i];
            float *x = acts((size_t)B * c->K);
            const size_t n = m4_words(c, B);
            unsigned *one = host(n * 4), *got = host(n * 4), *want = host(n * 4);
            run_m4(&ref, m1, 1, 1, c, B, x, one, 1);
            name_of(nm, sizeof nm, "dmmv_multi4_btok", B, "_tr", "btok_tr1_m4");
            run_m4(&cur, pipe_of(&cur, nm), 0, 1, c, B, x, got, 1);
            snprintf(what, sizeof what, "%s case %u against dmmv_multi4", nm, i);
            same(one, got, n, what);
            if (B > 1) {
                char base[96];
                name_of(base, sizeof base, "dmmv_multi4_btok", B, "", "");
                run_m4(&ref, pipe_of(&ref, base), 0, 1, c, B, x, want, 1);
                snprintf(what, sizeof what, "%s case %u against the reference's", nm, i);
                same(want, got, n, what);
                run_m4(&cur, pipe_of(&cur, base), 0, 1, c, B, x, got, 1);
                snprintf(what, sizeof what, "this tree's %s case %u", base, i);
                same(want, got, n, what);
            }
            if (B == 8) {
                run_m4(&cur, pipe_of(&cur, "dmmv_multi4_btok8_x4"), 0, 4, c, B, x, got, 1);
                snprintf(what, sizeof what, "dmmv_multi4_btok8_x4 case %u against dmmv_multi4", i);
                same(one, got, n, what);
                run_m4(&ref, pipe_of(&ref, "dmmv_multi4_btok8"), 0, 1, c, B, x, want, 1);
                snprintf(what, sizeof what, "dmmv_multi4_btok8_x4 case %u against the reference's", i);
                same(want, got, n, what);
            }
            free(x); free(one); free(got); free(want);
        }
        for (unsigned i = 0; i < N(uc); i++) {
            const UmCase *c = &uc[i];
            float *lo = acts((size_t)B * c->pc.stride), *xn = acts((size_t)B * c->pc.hc * c->pc.n);
            const size_t n = um_words(c, B);
            unsigned *one = host(n * 4), *got = host(n * 4), *want = host(n * 4);
            run_um(&ref, u1, B, c, B, lo, xn, one, 1);
            name_of(nm, sizeof nm, "qwen4_hc_up_mix_tok", B, "_tr", "btok_tr1_up_mix");
            run_um(&cur, pipe_of(&cur, nm), 1, c, B, lo, xn, got, 1);
            snprintf(what, sizeof what, "%s wtype %u against qwen4_hc_up_mix", nm, c->pc.wtype);
            same(one, got, n, what);
            if (B > 1) {
                char base[96];
                name_of(base, sizeof base, "qwen4_hc_up_mix_tok", B, "", "");
                run_um(&ref, pipe_of(&ref, base), 1, c, B, lo, xn, want, 1);
                snprintf(what, sizeof what, "%s wtype %u against the reference's", nm, c->pc.wtype);
                same(want, got, n, what);
                run_um(&cur, pipe_of(&cur, base), 1, c, B, lo, xn, got, 1);
                snprintf(what, sizeof what, "this tree's %s wtype %u", base, c->pc.wtype);
                same(want, got, n, what);
            }
            free(lo); free(xn); free(one); free(got); free(want);
        }
    }
    printf("%s: %u word-for-word comparisons (B = 1..%d)\n", g_fail ? "FAIL" : "PASS", g_checks, BMAX);
    if (g_fail || calls <= 1) return g_fail;

    printf("\nmicroseconds per call (reference B-token kernel -> _tr), %u back to back, best of two alternating runs\n", calls);
    for (unsigned B = 2; B <= BMAX; B++) {
        char base[96], nm[112];
        float *x = acts((size_t)B * 8192), *y0 = acts((size_t)B * 8192);
        printf("B=%u", B);
        // Four-row Q8_0 (M >= 2048), one-row Q8_0, BF16 at 256 and 64 threads.
        struct { const MvCase *c; const char *base, *suffix; unsigned rows, threads; } mv[] = {
            {&qc[0], "dmmv_q8_0_btok", "_r4", 4, 64},  {&qc[1], "dmmv_q8_0_btok", "_r4", 4, 64}, {&qc[3], "dmmv_q8_0_btok", "", 1, 64},
            {&qc[4], "dmmv_q8_0_btok", "", 1, 64},     {&bc[0], "dmmv_bf16_btok", "", 1, 256},  {&bc[1], "dmmv_bf16_btok", "", 1, 256},
            {&bc[2], "dmmv_bf16_btok", "", 1, 256},    {&bc[3], "dmmv_bf16_btok", "", 1, 64}};
        for (unsigned k = 0; k < N(mv); k++) {
            const MvCase *c = mv[k].c;
            const unsigned gx = (c->M + mv[k].rows - 1) / mv[k].rows;
            snprintf(base, sizeof base, "%s%u%s", mv[k].base, B, mv[k].suffix);
            snprintf(nm, sizeof nm, "%s_tr", base);
            CudaPipe *pr = pipe_of(&ref, base), *pt = pipe_of(&cur, nm);
            double a = 1e30, t = 1e30;
            for (int r = 0; r < 2; r++) {
                const double ar = run_mv(&ref, pr, gx, 1, mv[k].threads, c, B, x, y0, NULL, calls);
                const double tr = run_mv(&cur, pt, gx, 1, mv[k].threads, c, B, x, y0, NULL, calls);
                if (ar < a) a = ar;
                if (tr < t) t = tr;
            }
            printf(" | %s%s %ux%u/%u %.1f->%.1f", c->bf16 ? "bf16" : "q8", mv[k].rows == 4 ? "r4" : "", c->M, c->K, mv[k].threads, a, t);
        }
        {
            snprintf(base, sizeof base, "dmmv_multi4_btok%u", B);
            snprintf(nm, sizeof nm, "%s_tr", base);
            CudaPipe *pr = pipe_of(&ref, base), *pt = pipe_of(&cur, nm);
            double a = 1e30, t = 1e30;
            for (int r = 0; r < 2; r++) {
                const double ar = run_m4(&ref, pr, 0, 1, &mc[0], B, x, NULL, calls), tr = run_m4(&cur, pt, 0, 1, &mc[0], B, x, NULL, calls);
                if (ar < a) a = ar;
                if (tr < t) t = tr;
            }
            printf(" | multi4 %.1f->%.1f", a, t);
        }
        for (unsigned k = 0; k < N(uc); k++) {
            const UmCase *c = &uc[k];
            float *lo = acts((size_t)B * c->pc.stride), *xn = acts((size_t)B * c->pc.hc * c->pc.n);
            snprintf(base, sizeof base, "qwen4_hc_up_mix_tok%u", B);
            snprintf(nm, sizeof nm, "%s_tr", base);
            CudaPipe *pr = pipe_of(&ref, base), *pt = pipe_of(&cur, nm);
            double a = 1e30, t = 1e30;
            for (int r = 0; r < 2; r++) {
                const double ar = run_um(&ref, pr, 1, c, B, lo, xn, NULL, calls), tr = run_um(&cur, pt, 1, c, B, lo, xn, NULL, calls);
                if (ar < a) a = ar;
                if (tr < t) t = tr;
            }
            printf(" | up_mix w%u %.1f->%.1f", c->pc.wtype, a, t);
            free(lo); free(xn);
        }
        printf("\n");
        fflush(stdout);
        free(x); free(y0);
    }
    {
        // Eight tokens: reference four-row -> _tr four-row -> LDS, alternating.
        const unsigned B = 8;
        float *x = acts((size_t)B * 8192), *y0 = acts((size_t)B * 8192);
        printf("B=8 LDS (reference -> _tr -> LDS)");
        for (unsigned k = 0; k < 2; k++) {
            const MvCase *c = &qc[k];
            CudaPipe *pr = pipe_of(&ref, "dmmv_q8_0_btok8_r4"), *pt = pipe_of(&cur, "dmmv_q8_0_btok8_r4_tr"), *pl = pipe_of(&cur, "dmmv_q8_0_btok8_r4x4");
            double a = 1e30, t = 1e30, l = 1e30;
            for (int r = 0; r < 2; r++) {
                const double ar = run_mv(&ref, pr, (c->M + 3) / 4, 1, 64, c, B, x, y0, NULL, calls);
                const double tr = run_mv(&cur, pt, (c->M + 3) / 4, 1, 64, c, B, x, y0, NULL, calls);
                const double lr = run_mv(&cur, pl, (c->M + 15) / 16, 1, 256, c, B, x, y0, NULL, calls);
                if (ar < a) a = ar;
                if (tr < t) t = tr;
                if (lr < l) l = lr;
            }
            printf(" | q8r4 %ux%u %.1f->%.1f->%.1f", c->M, c->K, a, t, l);
        }
        {
            CudaPipe *pr = pipe_of(&ref, "dmmv_multi4_btok8"), *pt = pipe_of(&cur, "dmmv_multi4_btok8_tr"), *pl = pipe_of(&cur, "dmmv_multi4_btok8_x4");
            double a = 1e30, t = 1e30, l = 1e30;
            for (int r = 0; r < 2; r++) {
                const double ar = run_m4(&ref, pr, 0, 1, &mc[0], B, x, NULL, calls), tr = run_m4(&cur, pt, 0, 1, &mc[0], B, x, NULL, calls);
                const double lr = run_m4(&cur, pl, 0, 4, &mc[0], B, x, NULL, calls);
                if (ar < a) a = ar;
                if (tr < t) t = tr;
                if (lr < l) l = lr;
            }
            printf(" | multi4 %.1f->%.1f->%.1f\n", a, t, l);
        }
        free(x); free(y0);
    }
    return 0;
}
