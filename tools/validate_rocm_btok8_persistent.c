// Run only on a GPU test host. No model is loaded. From the tree root:
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-btok8-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_btok8_persistent.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-btok8-persistent
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-btok8-persistent /tmp/zinc-btok8-reference.cu [calls]
//
// The eight-row persistent kernels of a Qwen4 slot pass: dmmv_multi4_btok8_p
// (ZINC_BTOK8_P) against the reference source's dmmv_multi4_btok8_x4 at
// K = 2048, and dmmv_q8_0_btok8_ph and _ph_chain (ZINC_BTOK8_PH) against its
// dmmv_q8_0_btok8_r4x4 at K = 4096 (offsets, the accumulate mode, a few
// rows), each at the engine's launch and at grids and block sizes that make
// waves take many row groups or none. Every output word, guards included,
// must match; this tree's x4 and r4x4 must match the reference's too. Then
// it times each pair on Qwen4's shapes, alternating them, with the weights
// cycled over copies past 256 MB so every call reads them from memory.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { DmmvPush p; unsigned target, flags; } ChainPush;
typedef struct { unsigned K; unsigned rows[4]; unsigned types[4]; } MultiPush;
typedef struct { MultiPush p; unsigned target, flags; } MultiPPush;
enum { GUARD = 64, P_BLOCK = 448, PH_BLOCK = 256 };
static const unsigned guard = 0x7FC0DEADu;

static void die(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static char *source(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) die("open source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) die("source size");
    char *s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) die("read source");
    fclose(f); s[n] = 0; return s;
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) die("host allocation");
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
static double now_us(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

// Each source in its own context (the shim compiles one module per context).
typedef struct { const char *name; CudaCtx *ctx; CudaPipe *x4, *r4x4, *p, *ph, *phc; CudaBuf *chain; } Build;
static CudaPipe *pipe_of(Build *b, const char *src, const char *fn) {
    CudaPipe *p = cuda_create_pipeline(b->ctx, src, fn, NULL, 0);
    if (!p) { fprintf(stderr, "no kernel %s in %s\n", fn, b->name); die("compile"); }
    return p;
}
static Build build(const char *name, const char *src, int tree) {
    Build b = {name, cuda_init(0), NULL, NULL, NULL, NULL, NULL, NULL};
    if (!b.ctx) die("GPU init");
    b.x4 = pipe_of(&b, src, "dmmv_multi4_btok8_x4");
    b.r4x4 = pipe_of(&b, src, "dmmv_q8_0_btok8_r4x4");
    if (tree) {
        b.p = pipe_of(&b, src, "dmmv_multi4_btok8_p");
        b.ph = pipe_of(&b, src, "dmmv_q8_0_btok8_ph");
        b.phc = pipe_of(&b, src, "dmmv_q8_0_btok8_ph_chain");
    }
    b.chain = cuda_create_buffer(b.ctx, 256);
    unsigned z[64] = {0};
    cuda_upload(b.ctx, b.chain, z, sizeof z);
    return b;
}
static CudaBuf *buf(Build *b, const void *data, size_t bytes) {
    CudaBuf *p = cuda_create_buffer(b->ctx, bytes);
    if (!p) die("device allocation");
    if (data) cuda_upload(b->ctx, p, data, bytes);
    return p;
}

// ---- multi4 at eight tokens, K = 2048 ---------------------------------------
typedef struct { const char *name; unsigned rows[4], types[4]; unsigned char *w[4]; size_t wb[4]; } MCase;
// grid 0 = the x4 kernel (rows / 16 blocks of 256); else dmmv_multi4_btok8_p at grid x block.
static void m_dispatch(CudaCmd *cmd, Build *b, CudaPipe *p, const MCase *c, CudaBuf **w, CudaBuf *x, CudaBuf **y, unsigned grid, unsigned block) {
    const MultiPush mp = {2048, {c->rows[0], c->rows[1], c->rows[2], c->rows[3]}, {c->types[0], c->types[1], c->types[2], c->types[3]}};
    if (grid == 0) {
        CudaBuf *bufs[] = {w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3]};
        const unsigned g[3] = {(c->rows[0] + c->rows[1] + c->rows[2] + c->rows[3] + 15) / 16, 1, 1}, bl[3] = {256, 1, 1};
        cuda_dispatch(cmd, p, g, bl, bufs, 9, &mp, sizeof mp, 0);
    } else {
        const MultiPPush pp = {mp, 0, 0};
        CudaBuf *bufs[] = {w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3], b->chain};
        const unsigned g[3] = {grid, 1, 1}, bl[3] = {block, 1, 1};
        cuda_dispatch(cmd, p, g, bl, bufs, 10, &pp, sizeof pp, 0);
    }
}
// The four token-major outputs back to back, each followed by GUARD guards.
static size_t m_words(const MCase *c) {
    size_t n = 0;
    for (int s = 0; s < 4; s++) n += (size_t)8 * c->rows[s] + GUARD;
    return n;
}
static void m_run(Build *b, CudaPipe *p, const MCase *c, const float *xh, unsigned grid, unsigned block, unsigned *out) {
    CudaBuf *w[4], *y[4], *x = buf(b, xh, (size_t)8 * 2048 * 4);
    size_t off = 0;
    unsigned *init = host(m_words(c) * 4);
    for (size_t i = 0; i < m_words(c); i++) init[i] = guard;
    for (int s = 0; s < 4; s++) {
        w[s] = buf(b, c->w[s], c->wb[s]);
        y[s] = buf(b, init + off, ((size_t)8 * c->rows[s] + GUARD) * 4);
        off += (size_t)8 * c->rows[s] + GUARD;
    }
    CudaCmd *cmd = cuda_begin_command(b->ctx);
    m_dispatch(cmd, b, p, c, w, x, y, grid, block);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) die("multi4 launch");
    off = 0;
    for (int s = 0; s < 4; s++) {
        cuda_download(b->ctx, y[s], out + off, ((size_t)8 * c->rows[s] + GUARD) * 4);
        off += (size_t)8 * c->rows[s] + GUARD;
        cuda_free_buffer(w[s]); cuda_free_buffer(y[s]);
    }
    cuda_free_buffer(x); free(init);
}

// ---- Q8_0 at eight tokens, K = 4096 ------------------------------------------
typedef struct { const char *name; unsigned M, x_off, y_off, acc; unsigned char *w; size_t wb; } QCase;
// grid 0 = r4x4 (rows / 16 blocks of 256); else ph at grid x block, `chain` = 1 for _ph_chain (wait for 0, signal).
static void q_dispatch(CudaCmd *cmd, Build *b, CudaPipe *p, const QCase *c, CudaBuf *w, CudaBuf *x, CudaBuf *y, unsigned grid,
                       unsigned block, int chain) {
    const DmmvPush push = {c->M, 4096, 0, c->x_off, c->y_off, c->acc};
    const unsigned g[3] = {grid ? grid : (c->M + 15) / 16, 1, 1}, bl[3] = {grid ? block : 256u, 1, 1};
    if (chain) {
        const ChainPush cp = {push, 0, 3};
        CudaBuf *bufs[] = {w, x, y, b->chain};
        cuda_dispatch(cmd, p, g, bl, bufs, 4, &cp, sizeof cp, 0);
    } else {
        CudaBuf *bufs[] = {w, x, y};
        cuda_dispatch(cmd, p, g, bl, bufs, 3, &push, sizeof push, 0);
    }
}
static size_t q_words(const QCase *c) { return c->y_off / 4 + (size_t)8 * c->M + GUARD; }
static void q_run(Build *b, CudaPipe *p, const QCase *c, const float *x, const float *y0, unsigned grid, unsigned block, int chain,
                  unsigned *out) {
    const size_t xn = c->x_off / 4 + (size_t)8 * 4096;
    float *xh = host(xn * 4);
    for (size_t i = 0; i < c->x_off / 4; i++) xh[i] = 1e30f; // never read
    memcpy(xh + c->x_off / 4, x, (size_t)8 * 4096 * 4);
    unsigned *yh = host(q_words(c) * 4);
    for (size_t i = 0; i < q_words(c); i++) yh[i] = guard;
    memcpy(yh + c->y_off / 4, y0, (size_t)8 * c->M * 4);
    CudaBuf *w = buf(b, c->w, c->wb), *bx = buf(b, xh, xn * 4), *by = buf(b, yh, q_words(c) * 4);
    CudaCmd *cmd = cuda_begin_command(b->ctx);
    q_dispatch(cmd, b, p, c, w, bx, by, grid, block, chain);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) die("Q8_0 launch");
    cuda_download(b->ctx, by, out, q_words(c) * 4);
    cuda_free_buffer(w); cuda_free_buffer(bx); cuda_free_buffer(by);
    free(xh); free(yh);
}

static unsigned g_checks = 0;
static void same(const unsigned *a, const unsigned *b, size_t n, const char *what) {
    g_checks++;
    if (!memcmp(a, b, n * 4)) return;
    size_t i = 0, d = 0;
    for (size_t k = 0; k < n; k++)
        if (a[k] != b[k]) { if (!d) i = k; d++; }
    fprintf(stderr, "%s: %zu of %zu words differ, first at %zu (%08x vs %08x)\n", what, d, n, i, a[i], b[i]);
    die("outputs differ");
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    const unsigned calls = argc > 2 ? (unsigned)atoi(argv[2]) : 100;
    char *tree_src = source("src/shaders/cuda/kernels.cu"), *ref_src = source(argv[1]);
    Build ref = build("reference", ref_src, 0), tree = build("tree", tree_src, 1);
    // As the engine launches them: two blocks per WGP for p, four for ph (HIP reports WGPs as CUs on RDNA).
    const unsigned grid = 2 * cuda_sm_count(tree.ctx), phgrid = 4 * cuda_sm_count(tree.ctx);
    printf("dmmv_multi4_btok8_p at %u blocks of %u threads, dmmv_q8_0_btok8_ph at %u of %u\n", grid, P_BLOCK, phgrid, PH_BLOCK);

    // Qwen4's SSM (qkv, z Q8_0; alpha, beta BF16) and attention (q, k, v) input projections, and a mixed case.
    MCase mc[] = {{"ssm (8192, 4096, 32 bf16, 32 bf16)", {8192, 4096, 32, 32}, {0, 0, 1, 1}},
                  {"attn (8192, 512, 512, 0)", {8192, 512, 512, 0}, {0, 0, 0, 0}},
                  {"mixed (64 bf16, 132, 8 bf16, 4)", {64, 132, 8, 4}, {1, 0, 1, 0}}};
    const unsigned nmc = sizeof mc / sizeof mc[0];
    for (unsigned i = 0; i < nmc; i++)
        for (int s = 0; s < 4; s++) mc[i].w[s] = weights(mc[i].rows[s] ? mc[i].rows[s] : 4, 2048, (int)mc[i].types[s], &mc[i].wb[s]);
    // The production launch, and grids whose waves take many row groups or none.
    const unsigned pl[][2] = {{grid, P_BLOCK}, {grid / 2 ? grid / 2 : 1, P_BLOCK}, {7, 64}, {3, 480}, {2 * grid, 512}};
    for (unsigned i = 0; i < nmc; i++)
        for (int seed = 0; seed < 2; seed++) {
            const MCase *c = &mc[i];
            float *x = acts((size_t)8 * 2048);
            const size_t n = m_words(c);
            unsigned *a = host(n * 4), *o = host(n * 4);
            char what[192];
            m_run(&ref, ref.x4, c, x, 0, 0, a);
            m_run(&tree, tree.x4, c, x, 0, 0, o);
            snprintf(what, sizeof what, "multi4 %s: this tree's x4", c->name);
            same(a, o, n, what);
            for (unsigned k = 0; k < sizeof pl / sizeof pl[0]; k++) {
                m_run(&tree, tree.p, c, x, pl[k][0], pl[k][1], o);
                snprintf(what, sizeof what, "multi4 %s: dmmv_multi4_btok8_p at %u x %u", c->name, pl[k][0], pl[k][1]);
                same(a, o, n, what);
            }
            free(x); free(a); free(o);
        }

    // The out projections (attn_output, ssm_out: 2048 x 4096), offsets with y += W x, and few rows.
    QCase qc[] = {{"2048 rows", 2048, 0, 0, 0}, {"2050 rows, x/y offsets, acc", 2050, 256, 128, 1}, {"2048 rows, acc", 2048, 0, 0, 1},
                  {"42 rows", 42, 0, 0, 0}};
    const unsigned nqc = sizeof qc / sizeof qc[0];
    for (unsigned i = 0; i < nqc; i++) qc[i].w = weights(qc[i].M, 4096, 0, &qc[i].wb);
    const unsigned hl[][2] = {{phgrid, PH_BLOCK}, {2, PH_BLOCK}, {6, 64}, {2 * phgrid, PH_BLOCK}, {grid, 448}, {grid / 2, 512}};
    for (unsigned i = 0; i < nqc; i++)
        for (int seed = 0; seed < 2; seed++) {
            const QCase *c = &qc[i];
            float *x = acts((size_t)8 * 4096), *y0 = acts((size_t)8 * c->M);
            const size_t n = q_words(c);
            unsigned *a = host(n * 4), *o = host(n * 4);
            char what[192];
            q_run(&ref, ref.r4x4, c, x, y0, 0, 0, 0, a);
            q_run(&tree, tree.r4x4, c, x, y0, 0, 0, 0, o);
            snprintf(what, sizeof what, "Q8_0 %s: this tree's r4x4", c->name);
            same(a, o, n, what);
            for (unsigned k = 0; k < sizeof hl / sizeof hl[0]; k++)
                for (int ch = 0; ch < 2; ch++) {
                    q_run(&tree, ch ? tree.phc : tree.ph, c, x, y0, hl[k][0], hl[k][1], ch, o);
                    snprintf(what, sizeof what, "Q8_0 %s: dmmv_q8_0_btok8_ph%s at %u x %u", c->name, ch ? "_chain" : "", hl[k][0], hl[k][1]);
                    same(a, o, n, what);
                }
            free(x); free(y0); free(a); free(o);
        }
    printf("PASS: %u checks; dmmv_multi4_btok8_p matches the reference dmmv_multi4_btok8_x4 and dmmv_q8_0_btok8_ph (and _chain) "
           "its dmmv_q8_0_btok8_r4x4 word for word, guards included\n", g_checks);

    // Timing: alternate reference and tree, weights cycled over copies past 256 MB.
    printf("\nmicroseconds per call, %u calls back to back, best of 3 batches per kernel, alternating\n", calls);
    for (unsigned i = 0; i < 2; i++) {
        const MCase *c = &mc[i];
        size_t bytes = 0;
        for (int s = 0; s < 4; s++) bytes += c->rows[s] ? c->wb[s] : 0;
        const unsigned nw = (unsigned)((256u << 20) / bytes) + 1;
        CudaBuf *(*wr)[4] = host(nw * sizeof *wr), *(*wt)[4] = host(nw * sizeof *wt);
        for (unsigned k = 0; k < nw; k++)
            for (int s = 0; s < 4; s++) { wr[k][s] = buf(&ref, c->w[s], c->wb[s]); wt[k][s] = buf(&tree, c->w[s], c->wb[s]); }
        float *xh = acts((size_t)8 * 2048);
        CudaBuf *xr = buf(&ref, xh, (size_t)8 * 2048 * 4), *xt = buf(&tree, xh, (size_t)8 * 2048 * 4), *yr[4], *yt[4];
        for (int s = 0; s < 4; s++) {
            yr[s] = buf(&ref, NULL, (size_t)8 * (c->rows[s] ? c->rows[s] : 4) * 4);
            yt[s] = buf(&tree, NULL, (size_t)8 * (c->rows[s] ? c->rows[s] : 4) * 4);
        }
        double best[2] = {1e30, 1e30};
        for (int batch = 0; batch < 4; batch++)
            for (int side = 0; side < 2; side++) {
                Build *b = side ? &tree : &ref;
                CudaCmd *cmd = cuda_begin_command(b->ctx);
                const double t0 = now_us();
                for (unsigned k = 0; k < calls; k++)
                    m_dispatch(cmd, b, side ? tree.p : ref.x4, c, side ? wt[k % nw] : wr[k % nw], side ? xt : xr, side ? yt : yr,
                               side ? grid : 0, P_BLOCK);
                cuda_commit_and_wait(cmd);
                const double us = (now_us() - t0) / calls;
                if (batch > 0 && us < best[side]) best[side] = us; // batch 0 warms up
            }
        printf("  multi4 %-36s x4 %7.1f  p %7.1f  (%.1f MB of weights)\n", c->name, best[0], best[1], bytes / 1e6);
        for (unsigned k = 0; k < nw; k++)
            for (int s = 0; s < 4; s++) { cuda_free_buffer(wr[k][s]); cuda_free_buffer(wt[k][s]); }
        for (int s = 0; s < 4; s++) { cuda_free_buffer(yr[s]); cuda_free_buffer(yt[s]); }
        cuda_free_buffer(xr); cuda_free_buffer(xt); free(wr); free(wt); free(xh);
    }
    {
        const QCase *c = &qc[0];
        const unsigned nw = (unsigned)((256u << 20) / c->wb) + 1;
        CudaBuf **wr = host(nw * sizeof *wr), **wt = host(nw * sizeof *wt);
        for (unsigned k = 0; k < nw; k++) { wr[k] = buf(&ref, c->w, c->wb); wt[k] = buf(&tree, c->w, c->wb); }
        float *xh = acts((size_t)8 * 4096);
        CudaBuf *xr = buf(&ref, xh, (size_t)8 * 4096 * 4), *xt = buf(&tree, xh, (size_t)8 * 4096 * 4);
        CudaBuf *yr = buf(&ref, NULL, (size_t)8 * c->M * 4), *yt = buf(&tree, NULL, (size_t)8 * c->M * 4);
        double best[2] = {1e30, 1e30};
        for (int batch = 0; batch < 4; batch++)
            for (int side = 0; side < 2; side++) {
                Build *b = side ? &tree : &ref;
                CudaCmd *cmd = cuda_begin_command(b->ctx);
                const double t0 = now_us();
                for (unsigned k = 0; k < calls; k++)
                    q_dispatch(cmd, b, side ? tree.ph : ref.r4x4, c, side ? wt[k % nw] : wr[k % nw], side ? xt : xr, side ? yt : yr,
                               side ? phgrid : 0, PH_BLOCK, 0);
                cuda_commit_and_wait(cmd);
                const double us = (now_us() - t0) / calls;
                if (batch > 0 && us < best[side]) best[side] = us;
            }
        printf("  Q8_0 2048 x 4096                             r4x4 %7.1f  ph %7.1f  (%.1f MB of weights)\n", best[0], best[1], c->wb / 1e6);
        for (unsigned k = 0; k < nw; k++) { cuda_free_buffer(wr[k]); cuda_free_buffer(wt[k]); }
        cuda_free_buffer(xr); cuda_free_buffer(xt); cuda_free_buffer(yr); cuda_free_buffer(yt);
        free(wr); free(wt); free(xh);
    }
    return 0;
}
