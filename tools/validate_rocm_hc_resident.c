// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_hc_resident.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-hc-resident
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-hc-resident [reps]
//
// Qwen4's one-token fused mixer launch (the pending combine and norm, the
// down projection and the up mix, by ticket: qwen4_hc_norm_down_up_{q8,bf16})
// has resident twins: fewer, wider blocks that load their weights before
// they wait, few enough for the whole grid to run at once (the hc_res
// kernels in kernels.cu), qwen4_hc_norm_down_up_{q8,bf16}_res (k = 4: four
// up mix columns a warp, four BF16 down rows a block), and their early forms
// (_xw, drawing tickets from chain[48]). This runs each twin and the plain launch on the same random
// inputs at Qwen4 35B-A3B's shapes (n 2048, hc 4, rank 256, stride 260),
// Q8_0 and BF16 weights, with and without the done signal, from a nonzero
// chain base (an _xw form with its wait met), and compares every word each
// writes: the streams, the norm, the projection, the mixed output and the
// cleared accumulator; and the count each leaves. Then early pairs: a Q8_0
// projection writing the block output and counting its blocks done
// (dmmv_q8_0_btok<B>_r4_tr_chain; at one token its first row) with the
// mixer's _xw form launched beside it (hipExtAnyOrderLaunch), against the
// plain projection and mixer launch in order: at one token the resident
// _xw forms, at B = 2..4 rows the plain B-row _xw launches a short MTP
// verify now sends early (with the F16 norm copy too). A wait that gives up
// fails the run. And a recurrent layer's pair: its out projection (dmmv_q8_0_
// dw_wait, adding into the block output) and the FFN mixer in order, against
// dmmv_q8_0_dw_wait_sig (counting its blocks done) with the resident _xw form
// early beside it. Last, it times each form back to back over 48 copies of
// the weights (cold in the 64 MiB cache), and the pairs.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned n, hc, rank, stride, wtype; } UpMixPush;
typedef struct { unsigned n, hc, rank, stride; float eps; unsigned f16_out; } HcPush;
typedef struct { HcPush c; DmmvPush d; UpMixPush u; unsigned p_blocks, ticket_base, norm_target, done_target, signal; } NormDownUpPush;
typedef struct { NormDownUpPush p; unsigned x_target; } NormDownUpXPush;
typedef struct { DmmvPush p; unsigned target, flags; } DmmvChainPush;
typedef struct { DmmvPush p; unsigned target; } DmmvWaitPush;

enum { NE = 2048, HC = 4, RANK = 256, STRIDE = 260, HN = HC * NE, BMAX = 4, COPIES = 48, DI = 4096, PCOPIES = 8 };

static CudaCtx *ctx;
static const char *src;
static unsigned g_fails, g_checks, g_reps = 3;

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
    fclose(f);
    s[n] = 0;
    return s;
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static CudaBuf *buffer(size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes + 256);
    if (!b) fail("device allocation");
    return b;
}
static void put(CudaBuf *b, const void *data, size_t bytes) { cuda_upload(ctx, b, data, bytes); }
static void fill_byte(CudaBuf *b, int byte, size_t bytes) {
    void *h = host(bytes);
    memset(h, byte, bytes);
    put(b, h, bytes);
    free(h);
}
static CudaPipe *pipe(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) {
        fprintf(stderr, "FAIL: compile %s\n", name);
        exit(1);
    }
    return p;
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float rf(float s) { return (float)((int)(rnd() % 2001u) - 1000) * s; }
static uint16_t half_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    const uint32_t e = ((u >> 23) & 0xffu) - 127u + 15u, m = (u >> 13) & 0x3ffu;
    return (uint16_t)((e << 10) | m);
}
static uint16_t bf16_of(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}
static CudaBuf *bf16_weights(size_t n, float s) {
    uint16_t *h = host(n * 2);
    for (size_t i = 0; i < n; i++) h[i] = bf16_of(rf(s));
    CudaBuf *b = buffer(n * 2);
    put(b, h, n * 2);
    free(h);
    return b;
}
static CudaBuf *q8_weights(size_t blocks, float d0) {
    unsigned char *v = host(blocks * 34);
    for (size_t b = 0; b < blocks; b++) {
        const uint16_t h = half_of(d0 + (float)(rnd() % 1000u) * d0 * 5e-3f);
        v[b * 34] = (unsigned char)(h & 0xff);
        v[b * 34 + 1] = (unsigned char)(h >> 8);
        for (int i = 2; i < 34; i++) v[b * 34 + i] = (unsigned char)rnd();
    }
    CudaBuf *buf = buffer(blocks * 34);
    put(buf, v, blocks * 34);
    free(v);
    return buf;
}

// A set of output words, read back from the device.
typedef struct { uint32_t *w[8]; size_t n[8]; const char *name[8]; unsigned k; } Words;
static void take(Words *o, CudaBuf *b, size_t words, const char *name) {
    o->w[o->k] = host(words * 4);
    cuda_download(ctx, b, o->w[o->k], words * 4);
    o->n[o->k] = words;
    o->name[o->k++] = name;
}
static void drop(Words *o) {
    for (unsigned i = 0; i < o->k; i++) free(o->w[i]);
    o->k = 0;
}

// chain word 0: the done count; 2: set by a wait that gave up; 32: tickets;
// 48: the one-token early launches' tickets.
static CudaBuf *chain;
static void chain_reset(unsigned count, unsigned tickets) {
    uint32_t c[64] = {0};
    c[0] = count;
    c[32] = tickets;
    c[48] = tickets;
    put(chain, c, sizeof c);
}
static uint32_t chain_word(unsigned i) {
    uint32_t c[64];
    cuda_download(ctx, chain, c, sizeof c);
    return c[i];
}
static void report(const char *what, Words *ref, Words *got, unsigned expect_count) {
    unsigned bad = 0;
    char line[512];
    int at = snprintf(line, sizeof line, "%s:", what);
    for (unsigned k = 0; k < ref->k; k++) {
        size_t d = 0;
        for (size_t i = 0; i < ref->n[k]; i++) d += ref->w[k][i] != got->w[k][i];
        if (d && at < (int)sizeof line - 40) at += snprintf(line + at, sizeof line - (size_t)at, " %s %zu/%zu", ref->name[k], d, ref->n[k]);
        bad += d != 0;
    }
    const uint32_t gave = chain_word(2), count = chain_word(0);
    const int count_bad = count != expect_count;
    g_checks++;
    if (bad || gave || count_bad) {
        g_fails++;
        printf("%s%s%s", line, bad ? " MISMATCH" : "", gave ? " WAIT_GAVE_UP" : "");
        if (count_bad) printf(" count %u, expected %u", count, expect_count);
        printf("\n");
    }
}
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

// ---- device state ----
static CudaBuf *q_d[COPIES], *q_u[COPIES], *b_d[COPIES], *b_u[COPIES];
static CudaBuf *res, *hid, *lo, *wn, *xn, *xn16, *mixed, *gn, *wo[PCOPIES];
static float *h_res, *h_lo, *h_hid;

// A form: k = 0 the plain launch, else the resident one of shape k.
static unsigned pblocks(int bf16, unsigned k) { return !bf16 ? (STRIDE + 3) / 4 : k ? (STRIDE + k - 1) / k : STRIDE; }
static unsigned upblocks(unsigned k) { return k ? (NE + 8 * k - 1) / (8 * k) : NE / 8; }
static unsigned grid_of(unsigned B, int bf16, unsigned k) { return 4 * B + pblocks(bf16, k) + upblocks(k); }
static CudaPipe *form_pipe(unsigned B, int bf16, unsigned k, int xw) {
    char name[96], tok[16] = "", suf[40];
    if (B > 1) snprintf(tok, sizeof tok, "tok%u_", B);
    if (!k) snprintf(suf, sizeof suf, "%s", bf16 ? "bf16" : "q8");
    else snprintf(suf, sizeof suf, "%s_res", bf16 ? "bf16" : "q8");
    snprintf(name, sizeof name, "qwen4_hc_norm_down_up_%s%s%s", tok, suf, xw ? "_xw" : "");
    return pipe(name);
}
static CudaPipe *pipes[BMAX + 1][2][5], *xpipes[BMAX + 1][2][5], *proj[BMAX + 1][2], *dw_wait[2];
static NormDownUpPush push_of(unsigned B, int bf16, unsigned k, unsigned base, unsigned tickets, unsigned signal, unsigned f16, unsigned accm) {
    const unsigned pb = pblocks(bf16, k);
    NormDownUpPush p = {{NE, HC, RANK, STRIDE, 1e-6f, f16}, {STRIDE, HN, 0, 0, 0, accm}, {NE, HC, RANK, STRIDE, (unsigned)bf16},
                        pb, tickets, base + 4 * B, base + 4 * B + pb, signal};
    return p;
}
static void launch(CudaCmd *cmd, unsigned B, int bf16, unsigned k, unsigned copy, const NormDownUpPush *p) {
    CudaBuf *wd = bf16 ? b_d[copy] : q_d[copy], *wu = bf16 ? b_u[copy] : q_u[copy];
    CudaBuf *one[] = {res, hid, lo, wn, xn, wd, wu, mixed, hid, chain};
    CudaBuf *tok[] = {res, hid, lo, wn, xn, xn16, wd, wu, mixed, hid, chain};
    const uint32_t grid[3] = {grid_of(B, bf16, k), 1, 1}, blk[3] = {256, 1, 1};
    if (B == 1) cuda_dispatch(cmd, pipes[B][bf16][k], grid, blk, one, 10, p, sizeof *p, 0);
    else cuda_dispatch(cmd, pipes[B][bf16][k], grid, blk, tok, 11, p, sizeof *p, 0);
}
// The _xw form of shape k (k = 0: the plain _xw launch, rr off), early
// (any order) or in order.
static void launch_xw(CudaCmd *cmd, unsigned B, int bf16, unsigned k, unsigned copy, const NormDownUpXPush *p, int early) {
    CudaBuf *wd = bf16 ? b_d[copy] : q_d[copy], *wu = bf16 ? b_u[copy] : q_u[copy];
    CudaBuf *one[] = {res, hid, lo, wn, xn, wd, wu, mixed, hid, chain};
    CudaBuf *tok[] = {res, hid, lo, wn, xn, xn16, wd, wu, mixed, hid, chain};
    const uint32_t grid[3] = {grid_of(B, bf16, k), 1, 1}, blk[3] = {256, 1, 1};
    CudaBuf **b = B == 1 ? one : tok;
    const unsigned n = B == 1 ? 10 : 11;
    if (early) rocm_dispatch_unordered(cmd, xpipes[B][bf16][k], grid, blk, b, n, p, sizeof *p, 0);
    else cuda_dispatch(cmd, xpipes[B][bf16][k], grid, blk, b, n, p, sizeof *p, 0);
}
// The out projection hid = W gn (dmmv_q8_0_btok<B>_r4_tr, or its _chain twin
// with `flags`), NE / 4 blocks of 64 threads.
static unsigned proj_grid(void) { return NE / 4; }
static void launch_proj(CudaCmd *cmd, unsigned B, unsigned copy, unsigned flags, int chain_form) {
    if (B < 2) B = 2;
    const uint32_t grid[3] = {proj_grid(), 1, 1}, blk[3] = {64, 1, 1};
    const DmmvPush p = {NE, DI, 0, 0, 0, 0};
    if (chain_form) {
        const DmmvChainPush cp = {p, 0, flags};
        CudaBuf *b[] = {wo[copy], gn, hid, chain};
        cuda_dispatch(cmd, proj[B][1], grid, blk, b, 4, &cp, sizeof cp, 0);
    } else {
        CudaBuf *b[] = {wo[copy], gn, hid};
        cuda_dispatch(cmd, proj[B][0], grid, blk, b, 3, &p, sizeof p, 0);
    }
}
// The recurrent layer's out projection hid += W gn (dmmv_q8_0_dw_wait, or its
// _sig twin), its wait met at `target`. NE blocks of 64 threads.
static void launch_dw(CudaCmd *cmd, unsigned copy, int sig, unsigned target) {
    const uint32_t grid[3] = {NE, 1, 1}, blk[3] = {64, 1, 1};
    const DmmvWaitPush p = {{NE, DI, 0, 0, 0, 1}, target};
    CudaBuf *b[] = {wo[copy], gn, hid, chain};
    cuda_dispatch(cmd, dw_wait[sig], grid, blk, b, 4, &p, sizeof p, 0);
}
static void random_gn(void) {
    float *h = host((size_t)BMAX * DI * 4);
    for (size_t i = 0; i < (size_t)BMAX * DI; i++) h[i] = rf(1e-3f);
    put(gn, h, (size_t)BMAX * DI * 4);
    free(h);
}
static void inputs(void) {
    for (size_t i = 0; i < (size_t)BMAX * HN; i++) h_res[i] = rf(1e-3f);
    for (size_t i = 0; i < (size_t)BMAX * STRIDE; i++) h_lo[i] = rf(1e-3f);
    for (size_t i = 0; i < (size_t)BMAX * NE; i++) h_hid[i] = rf(1e-3f);
}
static void reset(void) {
    put(res, h_res, (size_t)BMAX * HN * 4);
    put(lo, h_lo, (size_t)BMAX * STRIDE * 4);
    put(hid, h_hid, (size_t)BMAX * NE * 4);
    fill_byte(xn, 0xff, (size_t)BMAX * HN * 4);
    fill_byte(xn16, 0xff, (size_t)BMAX * HN * 2);
    fill_byte(mixed, 0xff, (size_t)BMAX * NE * 4);
}
static void outputs(Words *o, unsigned B) {
    take(o, res, (size_t)B * HN, "res");
    take(o, xn, (size_t)B * HN, "xn");
    take(o, xn16, (size_t)B * HN / 2, "xn16");
    take(o, lo, (size_t)B * STRIDE, "lo");
    take(o, mixed, (size_t)B * NE, "mixed");
    take(o, hid, (size_t)B * NE, "acc");
}
// One form from the current inputs, from chain count `base` and tickets;
// xw: the _xw form with its wait (x_target = base) met.
static void run(unsigned B, int bf16, unsigned k, unsigned copy, unsigned base, unsigned tickets, unsigned signal, unsigned f16, unsigned accm,
                int xw) {
    chain_reset(base, tickets);
    reset();
    const NormDownUpPush p = push_of(B, bf16, k, base, tickets, signal, f16, accm);
    const NormDownUpXPush xp = {p, base};
    CudaCmd *cmd = cuda_begin_command(ctx);
    if (xw) launch_xw(cmd, B, bf16, k, copy, &xp, 0);
    else launch(cmd, B, bf16, k, copy, &p);
    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
}

// The resident shape built (kernels.cu builds only k = 4).
static const unsigned shapes[] = {4};
enum { NSHAPES = 1 };

static void check(void) {
    const unsigned B = 1;
    for (int bf16 = 0; bf16 < 2; bf16++)
        for (unsigned rep = 0; rep < g_reps; rep++) {
            inputs();
            const unsigned copy = rnd() % COPIES;
            // One token: no F16 copy, the projection stored (as fusedDownUp).
            for (unsigned signal = 0; signal < 2; signal++) {
                // A base near the counts' wrap for half the inputs.
                const unsigned base = rep & 1u ? 0xfffffff0u - 7u * rep : 1000u + rep;
                const unsigned tickets = base * 3u + 11u;
                Words ref = {0};
                run(B, bf16, 0, copy, base, tickets, signal, 0, 0, 0);
                outputs(&ref, B);
                for (unsigned si = 0; si < NSHAPES; si++)
                    for (int xw = 0; xw < 2; xw++) {
                        const unsigned k = shapes[si];
                        run(B, bf16, k, copy, base, tickets, signal, 0, 0, xw);
                        Words got = {0};
                        outputs(&got, B);
                        char w[128];
                        snprintf(w, sizeof w, "B=%u %s k=%u%s rep %u signal %u", B, bf16 ? "bf16" : "q8", k, xw ? " xw" : "", rep, signal);
                        report(w, &ref, &got, base + 4 * B + pblocks(bf16, k) + (signal ? upblocks(k) : 0));
                        drop(&got);
                    }
                drop(&ref);
            }
        }
}

// The early pair: the projection (in order) writes hid and counts its
// blocks done, the mixer's _xw form goes early beside it (one token: the
// resident shapes; B rows: the plain launch); against the plain projection
// and the plain mixer launch in order. Several times each, with the signal
// and (B rows) the F16 copy, the counts running on from a nonzero base.
static void check_pairs(void) {
    for (unsigned B = 1; B <= BMAX; B++)
        for (int bf16 = 0; bf16 < 2; bf16++)
            for (unsigned rep = 0; rep < g_reps; rep++) {
                inputs();
                random_gn();
                const unsigned copy = rnd() % COPIES, pc = rnd() % PCOPIES, signal = rep & 1u, f16 = B > 1 ? (rep >> 1) & 1u : 0u;
                const unsigned base = 5000u + 977u * rep, tickets = 300u + rep;
                Words ref = {0};
                chain_reset(base, tickets);
                reset();
                CudaCmd *cmd = cuda_begin_command(ctx);
                launch_proj(cmd, B, pc, 0, 0);
                const NormDownUpPush rp = push_of(B, bf16, 0, base, tickets, signal, f16, 0);
                launch(cmd, B, bf16, 0, copy, &rp);
                if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                outputs(&ref, B);
                for (unsigned si = 0; si < (B == 1 ? NSHAPES : 1u); si++)
                    for (int again = 0; again < 3; again++) {
                        const unsigned k = B == 1 ? shapes[si] : 0u;
                        chain_reset(base, tickets);
                        reset();
                        cmd = cuda_begin_command(ctx);
                        launch_proj(cmd, B, pc, 2u, 1);
                        const unsigned xb = base + proj_grid();
                        const NormDownUpXPush xp = {push_of(B, bf16, k, xb, tickets, signal, f16, 0), xb};
                        launch_xw(cmd, B, bf16, k, copy, &xp, 1);
                        if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                        Words got = {0};
                        outputs(&got, B);
                        char w[128];
                        snprintf(w, sizeof w, "pair B=%u %s k=%u rep %u.%d signal %u f16 %u", B, bf16 ? "bf16" : "q8", k, rep, again, signal, f16);
                        report(w, &ref, &got, xb + 4 * B + pblocks(bf16, k) + (signal ? upblocks(k) : 0));
                        drop(&got);
                    }
                drop(&ref);
            }
}

// The recurrent layer's pair, one token: dmmv_q8_0_dw_wait then the plain
// mixer launch in order, against dmmv_q8_0_dw_wait_sig with each resident
// shape's _xw form early beside it.
static void check_dw_pairs(void) {
    for (int bf16 = 0; bf16 < 2; bf16++)
        for (unsigned rep = 0; rep < g_reps; rep++) {
            inputs();
            random_gn();
            const unsigned copy = rnd() % COPIES, pc = rnd() % PCOPIES, signal = rep & 1u;
            const unsigned base = rep & 1u ? 0xfffffc00u : 7000u + 131u * rep, tickets = 900u + rep;
            Words ref = {0};
            chain_reset(base, tickets);
            reset();
            CudaCmd *cmd = cuda_begin_command(ctx);
            launch_dw(cmd, pc, 0, base);
            const NormDownUpPush rp = push_of(1, bf16, 0, base, tickets, signal, 0, 0);
            launch(cmd, 1, bf16, 0, copy, &rp);
            if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
            outputs(&ref, 1);
            for (unsigned si = 0; si < NSHAPES; si++)
                for (int again = 0; again < 3; again++) {
                    const unsigned k = shapes[si];
                    chain_reset(base, tickets);
                    reset();
                    cmd = cuda_begin_command(ctx);
                    launch_dw(cmd, pc, 1, base);
                    const unsigned xb = base + NE;
                    const NormDownUpXPush xp = {push_of(1, bf16, k, xb, tickets, signal, 0, 0), xb};
                    launch_xw(cmd, 1, bf16, k, copy, &xp, 1);
                    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                    Words got = {0};
                    outputs(&got, 1);
                    char w[128];
                    snprintf(w, sizeof w, "dw pair %s k=%u rep %u.%d signal %u", bf16 ? "bf16" : "q8", k, rep, again, signal);
                    report(w, &ref, &got, xb + 4 + pblocks(bf16, k) + (signal ? upblocks(k) : 0));
                    drop(&got);
                }
            drop(&ref);
        }
}

// Mean microseconds per recurrent-layer pair, n back to back: mode 0
// dmmv_q8_0_dw_wait and the plain mixer in order; 1 the same with resident
// k; 2 dmmv_q8_0_dw_wait_sig with resident k's _xw early beside it.
static double time_dw_pair(int bf16, unsigned k, int mode, int n) {
    unsigned count = 0, tickets = 0;
    chain_reset(0, 0);
    double us = 0;
    for (int pass = 0; pass < 2; pass++) {
        const int m = pass ? n : 24;
        CudaCmd *cmd = cuda_begin_command(ctx);
        const double t0 = now_us();
        for (int i = 0; i < m; i++) {
            const unsigned kk = mode ? k : 0;
            launch_dw(cmd, (unsigned)i % PCOPIES, mode == 2, count);
            if (mode == 2) count += NE;
            const NormDownUpPush p = push_of(1, bf16, kk, count, tickets, 0, 0, 0);
            if (mode == 2) {
                const NormDownUpXPush xp = {p, count};
                launch_xw(cmd, 1, bf16, kk, (unsigned)i % COPIES, &xp, 1);
            } else launch(cmd, 1, bf16, kk, (unsigned)i % COPIES, &p);
            count += 4 + p.p_blocks;
            tickets += grid_of(1, bf16, kk);
        }
        if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
        us = (now_us() - t0) / m;
    }
    if (chain_word(2)) {
        printf("dw pair timing: a wait gave up\n");
        g_fails++;
    }
    return us;
}

// Mean microseconds per pair (projection, then mixer launch), n back to
// back: mode 0 both in order, plain mixer; 1 in order, resident k; 2 the
// projection counting its blocks, the plain _xw early; 3 the same, resident
// k's _xw early.
static double time_pair(unsigned B, int bf16, unsigned k, int mode, int n) {
    unsigned count = 0, tickets = 0;
    chain_reset(0, 0);
    double us = 0;
    for (int pass = 0; pass < 2; pass++) {
        const int m = pass ? n : 24;
        CudaCmd *cmd = cuda_begin_command(ctx);
        const double t0 = now_us();
        for (int i = 0; i < m; i++) {
            const unsigned kk = mode == 1 || mode == 3 ? k : 0;
            launch_proj(cmd, B, (unsigned)i % PCOPIES, mode >= 2 ? 2u : 0u, mode >= 2);
            if (mode >= 2) count += proj_grid();
            const NormDownUpPush p = push_of(B, bf16, kk, count, tickets, 0, 0, 0);
            if (mode >= 2) {
                const NormDownUpXPush xp = {p, count};
                launch_xw(cmd, B, bf16, kk, (unsigned)i % COPIES, &xp, 1);
            } else launch(cmd, B, bf16, kk, (unsigned)i % COPIES, &p);
            count += 4 * B + p.p_blocks;
            tickets += grid_of(B, bf16, kk);
        }
        if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
        us = (now_us() - t0) / m;
    }
    if (chain_word(2)) {
        printf("pair timing: a wait gave up\n");
        g_fails++;
    }
    return us;
}

// Mean microseconds per launch, n back to back in one command over the
// weight copies in turn, the counts running on.
static double time_form(unsigned B, int bf16, unsigned k, int n) {
    unsigned count = 0, tickets = 0;
    chain_reset(0, 0);
    double us = 0;
    for (int pass = 0; pass < 2; pass++) {  // a warm-up pass, then the timed one
        const int m = pass ? n : 24;
        CudaCmd *cmd = cuda_begin_command(ctx);
        const double t0 = now_us();
        for (int i = 0; i < m; i++) {
            const NormDownUpPush p = push_of(B, bf16, k, count, tickets, 0, 0, 0);
            launch(cmd, B, bf16, k, (unsigned)i % COPIES, &p);
            count += 4 * B + p.p_blocks;
            tickets += grid_of(B, bf16, k);
        }
        if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
        us = (now_us() - t0) / m;
    }
    if (chain_word(2)) {
        printf("timing: a wait gave up\n");
        g_fails++;
    }
    return us;
}
static void timing(void) {
    printf("fused mixer launch, microseconds each (median of 5 x 480 back to back, weights cycling over %u copies):\n", COPIES);
    {
        const unsigned B = 1;
        for (int bf16 = 0; bf16 < 2; bf16++) {
            printf("  B=%u %-4s", B, bf16 ? "bf16" : "q8");
            for (unsigned si = 0; si <= NSHAPES; si++) {
                const unsigned k = si ? shapes[si - 1] : 0u;
                double t[5];
                for (int r = 0; r < 5; r++) t[r] = time_form(B, bf16, k, 480);
                for (int i = 0; i < 5; i++)
                    for (int j = i + 1; j < 5; j++)
                        if (t[j] < t[i]) { const double x = t[i]; t[i] = t[j]; t[j] = x; }
                printf("  %s%u %.2f [%.2f-%.2f]", k ? "res" : "plain", k, t[2], t[0], t[4]);
            }
            printf("\n");
        }
    }
    printf("projection + mixer pairs, microseconds each (median of 5 x 240): in order plain | in order res k | early plain _xw | early res k _xw\n");
    for (unsigned B = 1; B <= BMAX; B++)
        for (int bf16 = 0; bf16 < 2; bf16++)
            for (unsigned si = 0; si < (B == 1 ? NSHAPES : 1u); si++) {
                const unsigned k = shapes[si];
                printf("  B=%u %-4s k=%u", B, bf16 ? "bf16" : "q8", B == 1 ? k : 0u);
                for (int mode = 0; mode < 4; mode++) {
                    // No plain one-token _xw launch; no resident B-row one.
                    if ((B == 1 && mode == 2) || (B > 1 && (mode == 1 || mode == 3))) {
                        printf("  -");
                        continue;
                    }
                    double t[5];
                    for (int r = 0; r < 5; r++) t[r] = time_pair(B, bf16, k, mode, 240);
                    for (int i = 0; i < 5; i++)
                        for (int j = i + 1; j < 5; j++)
                            if (t[j] < t[i]) { const double x = t[i]; t[i] = t[j]; t[j] = x; }
                    printf("  %.2f", t[2]);
                }
                printf("\n");
            }
    printf("out projection + mixer pairs, microseconds each (median of 5 x 240): in order plain | in order res k | early res k _xw\n");
    for (int bf16 = 0; bf16 < 2; bf16++)
        for (unsigned si = 0; si < NSHAPES; si++) {
            printf("  %-4s k=%u", bf16 ? "bf16" : "q8", shapes[si]);
            for (int mode = 0; mode < 3; mode++) {
                double t[5];
                for (int r = 0; r < 5; r++) t[r] = time_dw_pair(bf16, shapes[si], mode, 240);
                for (int i = 0; i < 5; i++)
                    for (int j = i + 1; j < 5; j++)
                        if (t[j] < t[i]) { const double x = t[i]; t[i] = t[j]; t[j] = x; }
                printf("  %.2f", t[2]);
            }
            printf("\n");
        }
}

int main(int argc, char **argv) {
    if (argc > 1) g_reps = (unsigned)atoi(argv[1]);
    if (!g_reps) g_reps = 1;
    src = source("src/shaders/cuda/kernels.cu");
    if (!(ctx = cuda_init(0))) fail("GPU init");
    chain = buffer(64 * 4);
    for (unsigned c = 0; c < COPIES; c++) {
        q_d[c] = q8_weights((size_t)STRIDE * (HN / 32), 1e-4f);
        q_u[c] = q8_weights((size_t)HN * (RANK / 32), 2e-4f);
        b_d[c] = bf16_weights((size_t)STRIDE * HN, 5e-5f);
        b_u[c] = bf16_weights((size_t)HN * RANK, 5e-5f);
    }
    res = buffer((size_t)BMAX * HN * 4);
    hid = buffer((size_t)BMAX * NE * 4);
    lo = buffer((size_t)BMAX * STRIDE * 4);
    xn = buffer((size_t)BMAX * HN * 4);
    xn16 = buffer((size_t)BMAX * HN * 2);
    mixed = buffer((size_t)BMAX * NE * 4);
    wn = buffer((size_t)HN * 4);
    {
        float *h = host((size_t)HN * 4);
        for (size_t i = 0; i < HN; i++) h[i] = 1.0f + rf(1e-4f);
        put(wn, h, (size_t)HN * 4);
        free(h);
    }
    h_res = host((size_t)BMAX * HN * 4);
    h_lo = host((size_t)BMAX * STRIDE * 4);
    h_hid = host((size_t)BMAX * NE * 4);
    gn = buffer((size_t)BMAX * DI * 4);
    for (unsigned c = 0; c < PCOPIES; c++) wo[c] = q8_weights((size_t)NE * (DI / 32), 1e-3f);
    for (int bf16 = 0; bf16 < 2; bf16++) {
        for (unsigned B = 1; B <= BMAX; B++) pipes[B][bf16][0] = form_pipe(B, bf16, 0, 0);
        for (unsigned B = 2; B <= BMAX; B++) xpipes[B][bf16][0] = form_pipe(B, bf16, 0, 1);
        for (unsigned si = 0; si < NSHAPES; si++) {
            pipes[1][bf16][shapes[si]] = form_pipe(1, bf16, shapes[si], 0);
            xpipes[1][bf16][shapes[si]] = form_pipe(1, bf16, shapes[si], 1);
        }
    }
    for (unsigned B = 2; B <= BMAX; B++) {  // B = 1 takes the 2-row projection's first row
        char name[64];
        snprintf(name, sizeof name, "dmmv_q8_0_btok%u_r4_tr", B);
        proj[B][0] = pipe(name);
        snprintf(name, sizeof name, "dmmv_q8_0_btok%u_r4_tr_chain", B);
        proj[B][1] = pipe(name);
    }

    dw_wait[0] = pipe("dmmv_q8_0_dw_wait");
    dw_wait[1] = pipe("dmmv_q8_0_dw_wait_sig");

    check();
    check_pairs();
    check_dw_pairs();
    if (g_fails) {
        printf("FAIL: %u of %u checks\n", g_fails, g_checks);
        return 1;
    }
    printf("PASS: %u checks (%u inputs each); every resident form and early pair wrote the plain launches' words and left their count, "
           "no wait gave up\n",
           g_checks, g_reps);
    fflush(stdout);
    if (argc > 2 && !strcmp(argv[2], "notime")) return 0;
    timing();
    return g_fails ? 1 : 0;
}
