// Run only on a GPU test host. No model is loaded. From the tree root:
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_btok_persistent_rows.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-btok-persistent-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-btok-persistent-rows [calls]
//
// The persistent kernels of a two- to seven-row Qwen4 slot pass (the row
// counts the engine runs them at): dmmv_multi4_btok<B>_p against
// dmmv_multi4_btok<B>_tr at K = 2048 (Q8_0 and BF16 segments), and
// dmmv_q8_0_btok<B>_ph (and _chain) against dmmv_q8_0_btok<B>_r4_tr at
// K = 4096 (offsets, the accumulate mode, a few rows), at the engine's launch
// and at grids and block sizes that make waves take many row groups or none.
// Every output word, guards included, must match. Then each pair is timed on
// Qwen4's shapes, alternating, the weights cycled over copies past 256 MB so
// every call reads them from memory.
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
enum { GUARD = 64, P_BLOCK = 448, PH_BLOCK = 256, MAX_B = 7 };
static const unsigned guard = 0x7FC0DEADu;
static CudaCtx *ctx;
static char *src;

static void die(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) die("host allocation");
    return p;
}
static char *source(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) die("open source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) die("source size");
    char *s = host((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) die("read source");
    fclose(f); s[n] = 0; return s;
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
static CudaPipe *pipe_of(const char *fn, int required) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, fn, NULL, 0);
    if (!p && required) { fprintf(stderr, "no kernel %s\n", fn); die("compile"); }
    return p;
}
static CudaBuf *buf(const void *data, size_t bytes) {
    CudaBuf *p = cuda_create_buffer(ctx, bytes);
    if (!p) die("device allocation");
    if (data) cuda_upload(ctx, p, data, bytes);
    return p;
}
static CudaBuf *g_chain;

// ---- multi4, K = 2048 -------------------------------------------------------
typedef struct { const char *name; unsigned rows[4], types[4]; unsigned char *w[4]; size_t wb[4]; } MCase;
// grid 0 = the _tr kernel (rows / 4 blocks of 64); else _p at grid x block.
static void m_dispatch(CudaCmd *cmd, CudaPipe *p, const MCase *c, CudaBuf **w, CudaBuf *x, CudaBuf **y, unsigned grid, unsigned block) {
    const MultiPush mp = {2048, {c->rows[0], c->rows[1], c->rows[2], c->rows[3]}, {c->types[0], c->types[1], c->types[2], c->types[3]}};
    if (grid == 0) {
        CudaBuf *bufs[] = {w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3]};
        const unsigned g[3] = {(c->rows[0] + c->rows[1] + c->rows[2] + c->rows[3]) / 4, 1, 1}, bl[3] = {64, 1, 1};
        cuda_dispatch(cmd, p, g, bl, bufs, 9, &mp, sizeof mp, 0);
    } else {
        const MultiPPush pp = {mp, 0, 0};
        CudaBuf *bufs[] = {w[0], w[1], w[2], w[3], x, y[0], y[1], y[2], y[3], g_chain};
        const unsigned g[3] = {grid, 1, 1}, bl[3] = {block, 1, 1};
        cuda_dispatch(cmd, p, g, bl, bufs, 10, &pp, sizeof pp, 0);
    }
}
static size_t m_words(const MCase *c, unsigned B) {
    size_t n = 0;
    for (int s = 0; s < 4; s++) n += (size_t)B * c->rows[s] + GUARD;
    return n;
}
static void m_run(CudaPipe *p, const MCase *c, unsigned B, const float *xh, unsigned grid, unsigned block, unsigned *out) {
    CudaBuf *w[4], *y[4], *x = buf(xh, (size_t)B * 2048 * 4);
    size_t off = 0;
    unsigned *init = host(m_words(c, B) * 4);
    for (size_t i = 0; i < m_words(c, B); i++) init[i] = guard;
    for (int s = 0; s < 4; s++) {
        w[s] = buf(c->w[s], c->wb[s]);
        y[s] = buf(init + off, ((size_t)B * c->rows[s] + GUARD) * 4);
        off += (size_t)B * c->rows[s] + GUARD;
    }
    CudaCmd *cmd = cuda_begin_command(ctx);
    m_dispatch(cmd, p, c, w, x, y, grid, block);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) die("multi4 launch");
    off = 0;
    for (int s = 0; s < 4; s++) {
        cuda_download(ctx, y[s], out + off, ((size_t)B * c->rows[s] + GUARD) * 4);
        off += (size_t)B * c->rows[s] + GUARD;
        cuda_free_buffer(w[s]); cuda_free_buffer(y[s]);
    }
    cuda_free_buffer(x); free(init);
}

// ---- Q8_0, K = 4096 -----------------------------------------------------------
typedef struct { const char *name; unsigned M, x_off, y_off, acc; unsigned char *w; size_t wb; } QCase;
// grid 0 = _r4_tr (rows / 4 blocks of 64); else a ph kernel at grid x block, `chain` = 1 for its _chain (wait for 0, signal).
static void q_dispatch(CudaCmd *cmd, CudaPipe *p, const QCase *c, CudaBuf *w, CudaBuf *x, CudaBuf *y, unsigned grid, unsigned block,
                       int chain) {
    const DmmvPush push = {c->M, 4096, 0, c->x_off, c->y_off, c->acc};
    const unsigned g[3] = {grid ? grid : (c->M + 3) / 4, 1, 1}, bl[3] = {grid ? block : 64u, 1, 1};
    if (chain) {
        const ChainPush cp = {push, 0, 3};
        CudaBuf *bufs[] = {w, x, y, g_chain};
        cuda_dispatch(cmd, p, g, bl, bufs, 4, &cp, sizeof cp, 0);
    } else {
        CudaBuf *bufs[] = {w, x, y};
        cuda_dispatch(cmd, p, g, bl, bufs, 3, &push, sizeof push, 0);
    }
}
static size_t q_words(const QCase *c, unsigned B) { return c->y_off / 4 + (size_t)B * c->M + GUARD; }
static void q_run(CudaPipe *p, const QCase *c, unsigned B, const float *x, const float *y0, unsigned grid, unsigned block, int chain,
                  unsigned *out) {
    const size_t xn = c->x_off / 4 + (size_t)B * 4096;
    float *xh = host(xn * 4);
    for (size_t i = 0; i < c->x_off / 4; i++) xh[i] = 1e30f; // never read
    memcpy(xh + c->x_off / 4, x, (size_t)B * 4096 * 4);
    unsigned *yh = host(q_words(c, B) * 4);
    for (size_t i = 0; i < q_words(c, B); i++) yh[i] = guard;
    memcpy(yh + c->y_off / 4, y0, (size_t)B * c->M * 4);
    CudaBuf *w = buf(c->w, c->wb), *bx = buf(xh, xn * 4), *by = buf(yh, q_words(c, B) * 4);
    CudaCmd *cmd = cuda_begin_command(ctx);
    q_dispatch(cmd, p, c, w, bx, by, grid, block, chain);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) die("Q8_0 launch");
    cuda_download(ctx, by, out, q_words(c, B) * 4);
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
    fprintf(stderr, "FAIL: outputs differ\n");
    exit(1);
}

// The row counts the engine runs each kernel at (forward_cuda.zig's
// btok_p_row_counts and btok_ph_row_counts).
static int p_rows(unsigned B) { return B == 6 || B == 7; }
static int ph_rows(unsigned B) { return B == 2 || B == 3 || B == 5 || B == 6 || B == 7; }

int main(int argc, char **argv) {
    const unsigned calls = argc > 1 ? (unsigned)atoi(argv[1]) : 100;
    src = source("src/shaders/cuda/kernels.cu");
    ctx = cuda_init(0);
    if (!ctx) die("GPU init");
    g_chain = cuda_create_buffer(ctx, 256);
    unsigned z[64] = {0};
    cuda_upload(ctx, g_chain, z, sizeof z);
    const unsigned sm = cuda_sm_count(ctx);
    printf("%u WGPs\n", sm);

    MCase mc[] = {{"ssm (8192, 4096, 32 bf16, 32 bf16)", {8192, 4096, 32, 32}, {0, 0, 1, 1}},
                  {"attn (8192, 512, 512, 0)", {8192, 512, 512, 0}, {0, 0, 0, 0}},
                  {"mixed (64 bf16, 132, 8 bf16, 4)", {64, 132, 8, 4}, {1, 0, 1, 0}}};
    const unsigned nmc = sizeof mc / sizeof mc[0];
    for (unsigned i = 0; i < nmc; i++)
        for (int s = 0; s < 4; s++) mc[i].w[s] = weights(mc[i].rows[s] ? mc[i].rows[s] : 4, 2048, (int)mc[i].types[s], &mc[i].wb[s]);
    QCase qc[] = {{"2048 rows", 2048, 0, 0, 0}, {"2050 rows, x/y offsets, acc", 2050, 256, 128, 1}, {"2048 rows, acc", 2048, 0, 0, 1},
                  {"42 rows", 42, 0, 0, 0}};
    const unsigned nqc = sizeof qc / sizeof qc[0];
    for (unsigned i = 0; i < nqc; i++) qc[i].w = weights(qc[i].M, 4096, 0, &qc[i].wb);

    CudaPipe *tr[MAX_B + 1] = {0}, *pp[MAX_B + 1] = {0}, *r4[MAX_B + 1] = {0}, *ph[MAX_B + 1][2];
    memset(ph, 0, sizeof ph);
    for (unsigned B = 2; B <= MAX_B; B++) {
        char n[96];
        snprintf(n, sizeof n, "dmmv_multi4_btok%u_tr", B); tr[B] = pipe_of(n, 1);
        snprintf(n, sizeof n, "dmmv_q8_0_btok%u_r4_tr", B); r4[B] = pipe_of(n, 1);
        if (p_rows(B)) { snprintf(n, sizeof n, "dmmv_multi4_btok%u_p", B); pp[B] = pipe_of(n, 1); }
        if (ph_rows(B)) {
            snprintf(n, sizeof n, "dmmv_q8_0_btok%u_ph", B); ph[B][0] = pipe_of(n, 1);
            snprintf(n, sizeof n, "dmmv_q8_0_btok%u_ph_chain", B); ph[B][1] = pipe_of(n, 1);
        }
    }
    const unsigned pl[][2] = {{2 * sm, P_BLOCK}, {sm, P_BLOCK}, {7, 64}, {3, 480}, {4 * sm, 256}, {2 * sm, 512}};
    for (unsigned B = 2; B <= MAX_B; B++) {
        for (unsigned i = 0; pp[B] && i < nmc; i++) {
            const MCase *c = &mc[i];
            float *x = acts((size_t)B * 2048);
            const size_t n = m_words(c, B);
            unsigned *a = host(n * 4), *o = host(n * 4);
            char what[192];
            m_run(tr[B], c, B, x, 0, 0, a);
            for (unsigned k = 0; k < sizeof pl / sizeof pl[0]; k++) {
                m_run(pp[B], c, B, x, pl[k][0], pl[k][1], o);
                snprintf(what, sizeof what, "B=%u multi4 %s: dmmv_multi4_btok%u_p at %u x %u", B, c->name, B, pl[k][0], pl[k][1]);
                same(a, o, n, what);
            }
            free(x); free(a); free(o);
        }
        for (unsigned i = 0; ph[B][0] && i < nqc; i++) {
            const QCase *c = &qc[i];
            float *x = acts((size_t)B * 4096), *y0 = acts((size_t)B * c->M);
            const size_t n = q_words(c, B);
            unsigned *a = host(n * 4), *o = host(n * 4);
            char what[192];
            q_run(r4[B], c, B, x, y0, 0, 0, 0, a);
            // Even grids (two blocks a row group above two rows).
            const unsigned hl[][2] = {{2 * sm, PH_BLOCK}, {4 * sm, PH_BLOCK}, {2, PH_BLOCK}, {6, 64}, {2 * sm, 512}, {sm, 448}};
            for (unsigned g = 0; g < sizeof hl / sizeof hl[0]; g++)
                for (int ch = 0; ch < 2; ch++) {
                    q_run(ph[B][ch], c, B, x, y0, hl[g][0], hl[g][1], ch, o);
                    snprintf(what, sizeof what, "B=%u Q8_0 %s: dmmv_q8_0_btok%u_ph%s at %u x %u", B, c->name, B, ch ? "_chain" : "",
                             hl[g][0], hl[g][1]);
                    same(a, o, n, what);
                }
            free(x); free(y0); free(a); free(o);
        }
        printf("B=%u: match\n", B);
    }
    printf("PASS: %u checks; dmmv_multi4_btok<B>_p matches dmmv_multi4_btok<B>_tr (B = 6, 7) and dmmv_q8_0_btok<B>_ph (and _chain) "
           "dmmv_q8_0_btok<B>_r4_tr (B = 2, 3, 5, 6, 7) word for word, guards included\n", g_checks);

    // Timing: alternate, weights cycled over copies past 256 MB.
    printf("\nmicroseconds per call, %u calls back to back, best of 3 batches per kernel, alternating\n", calls);
    {
        const MCase *c = &mc[0];
        size_t bytes = 0;
        for (int s = 0; s < 4; s++) bytes += c->wb[s];
        const unsigned nw = (unsigned)((256u << 20) / bytes) + 1;
        CudaBuf *(*wt)[4] = host(nw * sizeof *wt);
        for (unsigned k = 0; k < nw; k++)
            for (int s = 0; s < 4; s++) wt[k][s] = buf(c->w[s], c->wb[s]);
        float *xh = acts((size_t)8 * 2048);
        CudaBuf *xt = buf(xh, (size_t)8 * 2048 * 4), *yt[4];
        for (int s = 0; s < 4; s++) yt[s] = buf(NULL, (size_t)8 * c->rows[s] * 4);
        const unsigned grids[][2] = {{0, 0}, {2 * sm, P_BLOCK}, {sm, P_BLOCK}, {2 * sm, 256}, {4 * sm, 256}};
        enum { NG = sizeof grids / sizeof grids[0] };
        for (unsigned B = 2; B <= MAX_B; B++) {
            if (!pp[B]) continue;
            double best[NG];
            for (unsigned g = 0; g < NG; g++) best[g] = 1e30;
            for (int batch = 0; batch < 4; batch++)
                for (unsigned gi = 0; gi < NG; gi++) {
                    const unsigned g = batch & 1 ? NG - 1 - gi : gi;
                    CudaCmd *cmd = cuda_begin_command(ctx);
                    const double t0 = now_us();
                    for (unsigned k = 0; k < calls; k++)
                        m_dispatch(cmd, grids[g][0] ? pp[B] : tr[B], c, wt[k % nw], xt, yt, grids[g][0], grids[g][1]);
                    cuda_commit_and_wait(cmd);
                    const double us = (now_us() - t0) / calls;
                    if (batch > 0 && us < best[g]) best[g] = us;
                }
            printf("  multi4 ssm B=%u: tr %6.1f", B, best[0]);
            unsigned bg = 1;
            for (unsigned g = 1; g < NG; g++) {
                printf("  p %ux%u %6.1f", grids[g][0], grids[g][1], best[g]);
                if (best[g] < best[bg]) bg = g;
            }
            printf("  (%.1f MB)\n", bytes / 1e6);
            printf("BEST_P B=%u gridx=%u block=%u %.1f tr %.1f\n", B, grids[bg][0] / sm, grids[bg][1], best[bg], best[0]);
        }
        for (unsigned k = 0; k < nw; k++)
            for (int s = 0; s < 4; s++) cuda_free_buffer(wt[k][s]);
        for (int s = 0; s < 4; s++) cuda_free_buffer(yt[s]);
        cuda_free_buffer(xt); free(wt); free(xh);
    }
    {
        const QCase *c = &qc[0];
        const unsigned nw = (unsigned)((256u << 20) / c->wb) + 1;
        CudaBuf **wt = host(nw * sizeof *wt);
        for (unsigned k = 0; k < nw; k++) wt[k] = buf(c->w, c->wb);
        float *xh = acts((size_t)8 * 4096);
        CudaBuf *xt = buf(xh, (size_t)8 * 4096 * 4), *yt = buf(NULL, (size_t)8 * c->M * 4);
        for (unsigned B = 2; B <= MAX_B; B++) {
            if (!ph[B][0]) continue;
            // r4_tr, then _ph at 2 (the engine's) and 4 blocks a WGP.
            CudaPipe *cand[3] = {r4[B], ph[B][0], ph[B][0]};
            const unsigned cg[3] = {0, 2 * sm, 4 * sm}, nc = 3;
            const char *cn[3] = {"r4_tr", "_ph", "_ph"};
            double best[3];
            for (unsigned g = 0; g < nc; g++) best[g] = 1e30;
            for (int batch = 0; batch < 4; batch++)
                for (unsigned gi = 0; gi < nc; gi++) {
                    const unsigned g = batch & 1 ? nc - 1 - gi : gi;
                    CudaCmd *cmd = cuda_begin_command(ctx);
                    const double t0 = now_us();
                    for (unsigned k = 0; k < calls; k++) q_dispatch(cmd, cand[g], c, wt[k % nw], xt, yt, cg[g], PH_BLOCK, 0);
                    cuda_commit_and_wait(cmd);
                    const double us = (now_us() - t0) / calls;
                    if (batch > 0 && us < best[g]) best[g] = us;
                }
            printf("  Q8_0 2048x4096 B=%u: r4_tr %6.1f", B, best[0]);
            unsigned bg = 1;
            for (unsigned g = 1; g < nc; g++) {
                printf("  %s@%u %6.1f", cn[g], cg[g], best[g]);
                if (best[g] < best[bg]) bg = g;
            }
            printf("  (%.1f MB)\n", c->wb / 1e6);
            if (nc > 1) printf("BEST_PH B=%u kind=%s gridx=%u %.1f r4 %.1f\n", B, cn[bg], cg[bg] / sm, best[bg], best[0]);
        }
        for (unsigned k = 0; k < nw; k++) cuda_free_buffer(wt[k]);
        cuda_free_buffer(xt); cuda_free_buffer(yt); free(wt); free(xh);
    }
    return 0;
}
