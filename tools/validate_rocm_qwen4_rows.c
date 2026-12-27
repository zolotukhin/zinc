// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qwen4_rows.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qwen4-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qwen4-rows [reps]
//
// qwen4_rows.cu's kernels for 2, 3 and 4 rows, qwen4_wide_rows.cu's for 5 to 8, and
// where the card has 32 processors qwen4_resident_rows.cu's for 2 to 8, against the
// launches whose words they write, at Qwen4 35B-A3B's shapes on random weights and
// inputs:
//   mixer   qwen4_hc_combine_norm, dmmv_q8_0_btok<B>_tr or dmmv_bf16_btok<B>_tr,
//           qwen4_hc_up_mix_tok<B>_tr
//   in      dmmv_multi4_btok<B>_tr, for a recurrent block's four matrices and an
//           attention block's three
//   out     dmmv_q8_0_btok<B>_r4_tr
//   router  moe_router_topk_bf16, the expert table too
//   down    dmmv_q4k_experts_down_grouped_v2, also with the places of the expert
//           cache, past 255, in the table, and in the form that runs beside its copies,
//           as gate/up has one too (dmmv_q4k_experts_gu_grouped_v2_wait)
//   step    ssm_decode_fused_pp_replay, and
//   gate/up dmmv_q4k_experts_gu_grouped_v2: resident kernels only
// First each kernel alone, launched in order. Then whole recurrent layers as a
// verify runs them, each launch early beside the one that it waits for
// (hipExtAnyOrderLaunch), with rejected drafts for the recurrent step to replay,
// and the head mixer after them. Every output must agree word for word, no wait
// may give up, and the counts must be the host's. The mixers for 5 rows and more
// run both with roles by the processor that a block lands on, for which the card
// needs 32 of them, and with roles in the order in which blocks start. Last, what a
// layer takes in each form. The kernels come from the engine's own module
// (cuda_kernels.zig).
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { DmmvPush p; unsigned target, flags; } DmmvChainPush;
typedef struct { unsigned n, hc, rank, stride, wtype; } UpMixPush;
typedef struct { unsigned n, hc, rank, stride; float eps; unsigned f16_out; } HcPush;
typedef struct { HcPush c; DmmvPush d; UpMixPush u; unsigned p_blocks, ticket_base, norm_target, done_target, signal, x_target, streams_target; } MixerPush;
typedef struct { unsigned n_experts, K, k, group_t; } RouterPush;
typedef struct { RouterPush r; unsigned target; } RouterWaitPush;
typedef struct { unsigned M, K, slice_a, slice_b, n_used, sh_rows, T; } ExpertsPush;
typedef struct { ExpertsPush p; unsigned first, second, flags; } ResidentExpertsPush; // the counts at which their two inputs are there
typedef struct { ExpertsPush p; unsigned x_target, table_target, copiers; } GateUpWaitPush;
typedef struct { ExpertsPush p; unsigned target, copiers; } DownWaitPush;
typedef struct { unsigned K, rows[4], types[4]; } MultiPush;
typedef struct { MultiPush p; unsigned target, flags; } MultiChainPush;
typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset, dt_rank, d_inner, d_state, n_group, ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok, n_replay, target;
} StepPush;

// Hidden size 2048 in 4 streams, mixers of rank 256 with 4 inject values; 16
// groups of two 128 x 128 states; 256 experts of 512, of which a token uses 8.
enum { NE = 2048, HC = 4, HN = HC * NE, RANK = 256, STRIDE = RANK + HC, CC = 8192, DI = 4096, DTR = 32, NG = 16, DS = 128 };
enum { E = 256, NU = 8, EF = 512, SLICE_GU = EF * (NE / 256) * 144, SLICE_DOWN = NE * (EF / 256) * 144 };
enum { STATE = 2 * NG * DS * DS, CONV = 3 * CC, VEC = 3 * NG * DS + 2 * NG, HIST = 7, LAYERS = 6, BMAX = 8, WIDE = 5, CHAIN = 576, SIGNAL = 2 };
enum { PLAIN, ROWS, RESIDENT, FORMS, BLOCKS = 32, LAST = 1 }; // a launch's forms; the blocks of a resident one, and its flag when none follows

static CudaCtx *ctx;
static unsigned roomy; // whether the card has a processor for each of a wide mixer's 32 down blocks
static char *src;
static unsigned checks, fails;

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
// The engine's module: kernels.cu and the files that only ROCm has.
static char *module(void) {
    static const char *const names[] = {"kernels", "inkling", "inkling_dspark", "qwen4_rows", "qwen4_wide_rows", "qwen4_many_rows", "qwen4_resident_rows", "qwen4_attention_rows", "qwen4_dflash"};
    char *all = NULL;
    size_t n = 0;
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        char file[96];
        snprintf(file, sizeof file, "src/shaders/cuda/%s.cu", names[i]);
        FILE *f = fopen(file, "rb");
        if (!f || fseek(f, 0, SEEK_END)) fail(file);
        const long size = ftell(f);
        rewind(f);
        all = realloc(all, n + (size_t)size + 2);
        if (!all) fail("host allocation");
        if (i) all[n++] = '\n';
        if (fread(all + n, 1, (size_t)size, f) != (size_t)size) fail(file);
        fclose(f);
        n += (size_t)size;
        all[n] = 0;
    }
    return all;
}
static CudaBuf *buffer(size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes + 256);
    if (!b) fail("device allocation");
    return b;
}
static void put(CudaBuf *b, const void *data, size_t bytes) { cuda_upload(ctx, b, data, bytes); }
static CudaBuf *upload(void *data, size_t bytes) { // takes the host copy
    CudaBuf *b = buffer(bytes);
    put(b, data, bytes);
    free(data);
    return b;
}
static void fill(CudaBuf *b, int byte, size_t bytes) {
    void *h = host(bytes);
    memset(h, byte, bytes);
    put(b, h, bytes);
    free(h);
}

static uint64_t rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 32);
}
static float rf(float scale) { return (float)((int)(rnd() % 2001u) - 1000) * scale; }
static uint16_t half_of(float f) { // a normal half
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)(((((u >> 23) & 0xffu) - 112u) << 10) | ((u >> 13) & 0x3ffu));
}
static float *floats(size_t n, float scale) {
    float *h = host(n * 4);
    for (size_t i = 0; i < n; i++) h[i] = rf(scale);
    return h;
}
// BMAX rows of n values that have most of each value in common, so that the
// tokens share experts as those of a text do.
static float *alike(size_t n, float scale) {
    float *h = host(BMAX * n * 4);
    for (size_t i = 0; i < n; i++) {
        const float common = 0.6f * rf(scale);
        for (size_t t = 0; t < BMAX; t++) h[t * n + i] = common + 0.4f * rf(scale);
    }
    return h;
}
static CudaBuf *bf16_weights(size_t n, float scale) {
    uint16_t *h = host(n * 2);
    for (size_t i = 0; i < n; i++) {
        const float f = rf(scale);
        uint32_t u;
        memcpy(&u, &f, 4);
        h[i] = (uint16_t)(u >> 16);
    }
    return upload(h, n * 2);
}
// Some experts are popular: the weights of `popular` rows are four times as large.
static CudaBuf *router_weights(unsigned popular) {
    uint16_t *h = host((size_t)E * NE * 2);
    for (size_t e = 0; e < E; e++)
        for (size_t i = 0; i < NE; i++) {
            const float f = rf(1e-3f) * (e * 59u % E < popular ? 4.0f : 1.0f);
            uint32_t u;
            memcpy(&u, &f, 4);
            h[e * NE + i] = (uint16_t)(u >> 16);
        }
    return upload(h, (size_t)E * NE * 2);
}
static CudaBuf *q8_weights(size_t blocks, float d0) {
    unsigned char *v = host(blocks * 34);
    for (size_t b = 0; b < blocks; b++) {
        const uint16_t d = half_of(d0 * (1.0f + (float)(rnd() % 1000u) * 5e-3f));
        memcpy(v + b * 34, &d, 2);
        for (int i = 2; i < 34; i += 4) { const uint32_t r = rnd(); memcpy(v + b * 34 + i, &r, 4); }
    }
    return upload(v, blocks * 34);
}
// `copies` copies of the same blocks, one after another.
static CudaBuf *q4k_weights(size_t blocks, unsigned copies) {
    const size_t bytes = blocks * 144;
    unsigned char *v = host(bytes * copies);
    for (size_t b = 0; b < blocks; b++) {
        const float df = 1e-4f + (float)(rnd() % 1000u) * 1e-7f;
        const uint16_t d = half_of(df), m = half_of(7.5f * df);
        memcpy(v + b * 144, &d, 2);
        memcpy(v + b * 144 + 2, &m, 2);
        for (int i = 4; i < 144; i += 4) { const uint32_t r = rnd(); memcpy(v + b * 144 + i, &r, 4); }
    }
    for (unsigned c = 1; c < copies; c++) memcpy(v + c * bytes, v, bytes);
    return upload(v, bytes * copies);
}

// ---- Outputs -------------------------------------------------------------------------
typedef struct { uint32_t *w[20]; size_t n[20]; const char *name[20]; unsigned k; } Words;
static void take(Words *o, CudaBuf *b, size_t words, const char *name) {
    o->w[o->k] = host(words * 4);
    cuda_download(ctx, b, o->w[o->k], words * 4);
    o->n[o->k] = words;
    o->name[o->k++] = name;
}

// ---- The launches ----------------------------------------------------------------------
typedef struct {
    CudaBuf *mix_down[2], *mix_up[2], *mix_norm; // the token mixer's (Q8_0) and the FFN mixer's (BF16)
    CudaBuf *qkv, *z, *alpha, *beta, *out, *router, *gate, *up, *down, *sh_gate, *sh_up, *sh_down;
    CudaBuf *state[2], *conv, *vec, *hist[HIST];
    int live; // which state buffer the next step starts from
} Layer;
static Layer layer[LAYERS];
static CudaBuf *conv_kernel, *dt_bias, *ssm_a, *gn_norm, *sh_gi, *plan;
static CudaPipe *gate_up_wait, *down_wait[BMAX + 1];
static CudaBuf *res, *hid, *lo, *xn, *rinv, *mixed, *qkv, *zz, *alpha, *beta, *gn, *logits, *routing, *counter, *group, *act, *gate_scalar, *chain, *parts;
// The counts so far, those once the last mixer's streams, expert table and activations were written, the tickets drawn, and the mixers that count their inject rows apart
static unsigned total, streams, table_there, act_there, tickets[2], injects;
static unsigned spread; // whether the wide mixers' blocks take their roles by processor

typedef struct { CudaPipe *norm, *down[2], *up, *in, *step, *out, *router, *gu, *exps; } Plain;
typedef struct { CudaPipe *mixer[2], *in, *step, *out, *router, *gu, *exps; } Rows;
static Plain plain[BMAX + 1];
static Rows rows[BMAX + 1], resident[BMAX + 1];

static void launch(CudaCmd *c, CudaPipe *p, unsigned gx, unsigned gy, unsigned block, CudaBuf **b, unsigned n, const void *push, size_t size, int early) {
    const uint32_t grid[3] = {gx, gy, 1}, bl[3] = {block, 1, 1};
    if (early) rocm_dispatch_unordered(c, p, grid, bl, b, n, push, size, 0);
    else cuda_dispatch(c, p, grid, bl, b, n, push, size, 0);
}
static void stay(CudaCmd *c, CudaPipe *p, unsigned threads, CudaBuf **b, unsigned n, const void *push, size_t size, int early, unsigned counts) { // a resident launch
    launch(c, p, BLOCKS, 1, threads, b, n, push, size, early);
    total += counts;
}
// A mixer whose down projection has `m` rows: a layer's token mixer (ffn 0) or FFN
// mixer (1) with the inject rows, or the head mixer without them.
static void mixer(CudaCmd *c, unsigned B, int form, const Layer *l, int ffn, unsigned m, int early) {
    const HcPush hp = {NE, HC, RANK, STRIDE, 1e-6f, 0};
    const DmmvPush dp = {m, HN, 0, 0, 0, 0};
    const UpMixPush up = {NE, HC, RANK, m, (unsigned)ffn};
    if (form == RESIDENT) {
        const MixerPush p = {hp, dp, up, BLOCKS, injects++, total + BLOCKS, total + BLOCKS + BLOCKS / 8, B << 8 | (m == RANK ? LAST : 0), total, early ? streams : total};
        CudaBuf *a[] = {res, hid, lo, l->mix_norm, xn, l->mix_down[ffn], l->mix_up[ffn], mixed, hid, chain, parts};
        stay(c, resident[B].mixer[ffn], 512, a, 11, &p, sizeof p, early, BLOCKS + BLOCKS / 8 + BLOCKS);
        streams = total;
        return;
    }
    if (form == ROWS && B >= WIDE) {
        const MixerPush p = {hp, dp, up, 32, injects++, total + 32, total + 64, (ffn ? 1u : 3u) | B << 8 | spread << 16, total, early ? streams : total};
        CudaBuf *a[] = {res, hid, lo, l->mix_norm, xn, l->mix_down[ffn], l->mix_up[ffn], mixed, hid, chain};
        launch(c, rows[B].mixer[ffn], 96, 1, 256, a, 10, &p, sizeof p, early);
        total += 32 + 32 + 64;
        streams = total;
        return;
    }
    if (form == ROWS) {
        const unsigned blocks = 4 * B + 32 + 64;
        const MixerPush p = {hp, dp, up, 32, tickets[!ffn], total + 4 * B, total + 4 * B + 32, ffn ? 1 : 3, total, early ? streams : total};
        CudaBuf *a[] = {res, hid, lo, l->mix_norm, xn, l->mix_down[ffn], l->mix_up[ffn], mixed, hid, chain};
        launch(c, rows[B].mixer[ffn], blocks, 1, 256, a, 10, &p, sizeof p, early);
        tickets[!ffn] += blocks;
        total += blocks + 1;
        streams = total;
        return;
    }
    CudaBuf *a[] = {res, hid, lo, l->mix_norm, xn, xn, rinv}, *d[] = {l->mix_down[ffn], xn, lo}, *u[] = {l->mix_up[ffn], lo, xn, mixed, hid};
    launch(c, plain[B].norm, HC, B, 1024, a, 7, &hp, sizeof hp, 0);
    if (ffn) launch(c, plain[B].down[1], m, 1, 256, d, 3, &dp, sizeof dp, 0);
    else launch(c, plain[B].down[0], m, 1, 64, d, 3, &dp, sizeof dp, 0);
    launch(c, plain[B].up, NE / 8, 1, 256, u, 5, &up, sizeof up, 0);
}
// A recurrent block's input projections, or an attention block's.
static void inputs(CudaCmd *c, unsigned B, int form, const Layer *l, int attention, int early) {
    const MultiPush recurrent = {NE, {CC, DI, DTR, DTR}, {0, 0, 1, 1}}, three = {NE, {CC, 512, 512, 0}, {0, 0, 0, 0}}, mp = attention ? three : recurrent;
    CudaBuf *a[] = {l->qkv, l->z, attention ? l->qkv : l->alpha, l->beta, mixed, qkv, zz, alpha, beta, chain};
    if (form == RESIDENT) {
        const MultiChainPush p = {mp, total, B << 8};
        stay(c, resident[B].in, 512, a, 10, &p, sizeof p, early, BLOCKS);
    } else if (form == ROWS) {
        const MultiChainPush p = {mp, total, SIGNAL | B << 8};
        const unsigned blocks = (mp.rows[0] + mp.rows[1]) / 32 + (attention ? mp.rows[2] / 32 : (mp.rows[2] + mp.rows[3]) / 16);
        launch(c, rows[B].in, blocks, 1, 256, a, 10, &p, sizeof p, early);
        total += blocks;
    } else launch(c, plain[B].in, (mp.rows[0] + mp.rows[1] + mp.rows[2] + mp.rows[3]) / 4, 1, 64, a, 9, &mp, sizeof mp, 0);
}
// The recurrent step, which first replays `replay` tokens of the last one.
static void step(CudaCmd *c, unsigned B, int form, Layer *l, unsigned offset, unsigned replay, int early) {
    const StepPush p = {CC, 4, 0, offset, DTR, DI, DS, NG, 0, 0, 6, B, replay, total};
    if (replay) l->live = !l->live;
    CudaBuf *a[21] = {qkv, conv_kernel, l->conv, dt_bias, alpha, beta, ssm_a, l->state[l->live], zz, gn_norm, gn, l->state[!l->live], l->vec};
    for (int i = 0; i < HIST; i++) a[13 + i] = l->hist[i];
    a[20] = chain;
    if (form == RESIDENT) stay(c, resident[B].step, 256, a, 21, &p, sizeof p, early, BLOCKS);
    else launch(c, form == ROWS ? rows[B].step : plain[B].step, NG, 1, 512, a, form == ROWS ? 21 : 20, &p, form == ROWS ? sizeof p : sizeof p - 4, early);
    if (form == ROWS) total += NG;
    l->live = !l->live;
}
static void output(CudaCmd *c, unsigned B, int form, const Layer *l, int early) {
    const DmmvChainPush p = {{NE, DI, 0, 0, 0, 0}, total, B << 8};
    const unsigned blocks = NE / (B >= WIDE ? 16 : 32);
    CudaBuf *a[] = {l->out, gn, hid, chain};
    if (form == RESIDENT) stay(c, resident[B].out, 512, a, 4, &p, sizeof p, early, BLOCKS);
    else if (form == ROWS) launch(c, rows[B].out, blocks, 1, 256, a, 4, &p, sizeof p, early), total += blocks;
    else launch(c, plain[B].out, NE / 4, 1, 64, a, 3, &p.p, sizeof p.p, 0);
}
static void router(CudaCmd *c, unsigned B, int form, const Layer *l, int early) {
    const RouterWaitPush p = {{E, NE, NU, B}, total};
    CudaBuf *a[] = {l->router, mixed, logits, routing, counter, group, chain};
    if (form == RESIDENT) stay(c, resident[B].router, 256, a, 7, &p, sizeof p, early, 1), table_there = total;
    else if (form == ROWS) launch(c, rows[B].router, E / 16, 1, 256, a, 7, &p, sizeof p, early), total++;
    else launch(c, plain[B].router, E / 4, B, 128, a, 6, &p.r, sizeof p.r, 0);
}
static void gate_up(CudaCmd *c, unsigned B, int form, const Layer *l, int early) {
    const ExpertsPush p = {EF, NE, SLICE_GU, SLICE_GU, NU, EF, B};
    CudaBuf *a[] = {l->gate, l->up, mixed, act, group, l->sh_gate, l->sh_up, sh_gi, gate_scalar, chain};
    if (form == RESIDENT) {
        const ResidentExpertsPush r = {p, early ? table_there - 1 : total, early ? table_there : total, 0};
        stay(c, resident[B].gu, 512, a, 10, &r, sizeof r, early, BLOCKS);
        act_there = total;
    } else launch(c, plain[B].gu, EF / 8 + 1 + B * NU * EF / 8, 1, 256, a, 9, &p, sizeof p, 0);
}
static void down(CudaCmd *c, unsigned B, int form, const Layer *l, int early) {
    const ExpertsPush p = {NE, EF, SLICE_DOWN, 0, NU, 1, B};
    CudaBuf *a[] = {l->down, act, hid, routing, l->sh_down, gate_scalar, group, chain};
    if (form == RESIDENT) {
        const ResidentExpertsPush r = {p, early ? table_there : total, early ? act_there : total, 0};
        stay(c, resident[B].exps, 512, a, 8, &r, sizeof r, early, BLOCKS);
    } else if (form == ROWS) launch(c, rows[B].exps, NE / 16, 1, 256, a, 8, &p, sizeof p, 0), total += NE / 16;
    else launch(c, plain[B].exps, NE / 8, 1, 256, a, 7, &p, sizeof p, 0);
}

// ---- The checks -------------------------------------------------------------------------
static float *h_res, *h_hid, *h_lo, *h_mixed, *h_gn, *h_act, *h_state, *h_conv, *h_in;
static void draw(void) {
    free(h_res); free(h_hid); free(h_lo); free(h_mixed); free(h_gn); free(h_act); free(h_state); free(h_conv); free(h_in);
    h_res = alike(HN, 1e-3f);
    h_hid = alike(NE, 1e-3f);
    h_lo = floats(BMAX * STRIDE, 2e-3f);
    h_mixed = alike(NE, 2e-3f);
    h_gn = floats(BMAX * DI, 1e-3f);
    h_act = floats((size_t)BMAX * (NU + 1) * EF, 1e-3f);
    h_state = floats(STATE, 1e-5f);
    h_conv = floats(CONV, 1e-3f);
    h_in = floats((size_t)BMAX * CC, 1e-2f);
}
static void reset(void) {
    put(res, h_res, (size_t)BMAX * HN * 4);
    put(hid, h_hid, (size_t)BMAX * NE * 4);
    put(lo, h_lo, (size_t)BMAX * STRIDE * 4);
    put(mixed, h_mixed, (size_t)BMAX * NE * 4);
    put(gn, h_gn, (size_t)BMAX * DI * 4);
    put(act, h_act, (size_t)BMAX * (NU + 1) * EF * 4);
    fill(xn, 0xff, (size_t)BMAX * HN * 4);
    fill(qkv, 0xff, (size_t)BMAX * CC * 4);
    fill(zz, 0xff, (size_t)BMAX * DI * 4);
    fill(alpha, 0xff, (size_t)BMAX * DTR * 4);
    fill(beta, 0xff, (size_t)BMAX * DTR * 4);
    for (unsigned l = 0; l < LAYERS; l++) {
        put(layer[l].state[0], h_state, (size_t)STATE * 4);
        put(layer[l].state[1], h_state, (size_t)STATE * 4);
        put(layer[l].conv, h_conv, (size_t)CONV * 4);
        layer[l].live = 0;
    }
    static const uint32_t zero[CHAIN];
    put(chain, zero, sizeof zero);
    put(counter, zero, 32);
    total = streams = table_there = act_there = tickets[0] = tickets[1] = injects = 0;
}
static void finish(CudaCmd *c) {
    if (!rocm_commit_and_wait_checked(c)) fail("launch");
}
// Compare `got` with `ref` and free it; the chain must hold the host's counts.
static void report(const char *what, const Words *ref, Words *got) {
    uint32_t words[64];
    cuda_download(ctx, chain, words, sizeof words);
    const int gave_up = words[2] != 0 || words[3] != 0;
    int bad = words[0] != total || words[1] != injects || gave_up;
    if (bad) printf("%s: counts %u of %u and %u of %u, %s\n", what, words[0], total, words[1], injects, gave_up ? "a wait gave up" : "no wait gave up");
    for (unsigned k = 0; k < ref->k; k++) {
        size_t differ = 0, not_finite = 0;
        for (size_t i = 0; i < ref->n[k]; i++) {
            differ += ref->w[k][i] != got->w[k][i];
            not_finite += (ref->w[k][i] & 0x7f800000u) == 0x7f800000u;
        }
        if (differ) printf("%s: %s, %zu of %zu words differ\n", what, ref->name[k], differ, ref->n[k]);
        if (not_finite) printf("%s: %s, %zu reference values are not finite\n", what, ref->name[k], not_finite);
        bad |= differ != 0 || not_finite != 0;
        checks++;
        free(got->w[k]);
    }
    fails += bad;
}
static void let_go(Words *o) {
    for (unsigned k = 0; k < o->k; k++) free(o->w[k]);
}
static const char *const form_name[FORMS] = {"in order", "rows kernels", "resident kernels"};
static void take_group(Words *o) {
    uint32_t n;
    cuda_download(ctx, group, &n, 4);
    if (n > BMAX * NU) n = BMAX * NU;
    uint32_t *all = host((4 + 4 * (size_t)n) * 4);
    cuda_download(ctx, group, all, (4 + 4 * (size_t)n) * 4);
    all[2] = all[3] = 0; // no router's
    o->w[o->k] = all;
    o->n[o->k] = 4 + 4 * (size_t)n;
    o->name[o->k++] = "expert table";
}

enum { TOKEN_MIXER, FFN_MIXER, HEAD_MIXER, IN, IN_ATTENTION, OUT, ROUTER, DOWN, DOWN_CACHED, BESIDE_COPIES, STEP, STEP_REPLAY, GATE_UP, KINDS };
enum { COPIERS = 5, ARRIVED = 1 + 2 * 256 }; // of the plan of the expert cache
static const char *const kind_name[KINDS] = {"token mixer", "FFN mixer", "head mixer", "recurrent inputs", "attention inputs", "output projection", "router",
                                             "expert down", "expert down, cached places", "gate/up and down beside copies", "recurrent step", "recurrent step with a replay", "gate and up"};
static Words one(unsigned B, unsigned rep, int kind, int form) {
    Layer *l = &layer[rep % LAYERS];
    Words o = {.k = 0}, *w = &o;
    reset();
    spread = roomy && rep % 2 == 0;
    CudaCmd *c = cuda_begin_command(ctx);
    if (kind <= HEAD_MIXER) {
        mixer(c, B, form, l, kind == FFN_MIXER, kind == HEAD_MIXER ? RANK : STRIDE, 0);
        finish(c);
        take(w, res, (size_t)B * HN, "streams");
        take(w, xn, (size_t)B * HN, "norm");
        take(w, lo, (size_t)B * (kind == HEAD_MIXER ? RANK : STRIDE), "low rank");
        take(w, mixed, (size_t)B * NE, "mixed");
        take(w, hid, (size_t)B * NE, "accumulator");
    } else if (kind == IN || kind == IN_ATTENTION) {
        inputs(c, B, form, l, kind == IN_ATTENTION, 0);
        finish(c);
        take(w, qkv, (size_t)B * CC, "first");
        take(w, zz, (size_t)B * (kind == IN ? DI : 512), "second");
        take(w, alpha, (size_t)B * (kind == IN ? DTR : 512), "third");
        if (kind == IN) take(w, beta, (size_t)B * DTR, "fourth");
    } else if (kind == OUT) {
        output(c, B, form, l, 0);
        finish(c);
        take(w, hid, (size_t)B * NE, "output");
    } else if (kind == ROUTER) {
        router(c, B, form, l, 0);
        finish(c);
        take(w, logits, (size_t)B * E, "logits");
        take(w, routing, (size_t)B * 2 * NU, "routing");
        take_group(w);
    } else if (kind == STEP || kind == STEP_REPLAY) { // two verifies, both with the same inputs
        put(qkv, h_in, (size_t)BMAX * CC * 4);
        put(zz, h_in + CC, (size_t)BMAX * DI * 4);
        put(alpha, h_in + 2 * CC, (size_t)BMAX * DTR * 4);
        put(beta, h_in + 3 * CC, (size_t)BMAX * DTR * 4);
        step(c, B, form, l, rep % 3, 0, 0);
        step(c, B, form, l, (rep + 1) % 3, kind == STEP ? 0 : 1 + rep % (B - 1), 0);
        finish(c);
        take(w, gn, (size_t)B * DI, "step output");
        take(w, l->state[0], STATE, "state 0");
        take(w, l->state[1], STATE, "state 1");
        take(w, l->conv, CONV, "convolution");
        take(w, l->vec, (size_t)(B - 1) * VEC, "update vectors");
        for (unsigned h = 0; h + 1 < B; h++) take(w, l->hist[h], CONV, "ring history");
    } else { // on the plain router's table, and gate/up's activations
        router(c, B, PLAIN, l, 0);
        if (kind == BESIDE_COPIES && form == ROWS) {
            // The table's last experts are on their way: the counts say that they arrived,
            // and any other count is one that nobody may wait for.
            finish(c);
            uint32_t head[3], at[ARRIVED + 512] = {0};
            cuda_download(ctx, group, head, sizeof head);
            head[2] = rnd() % (head[0] + 1);
            for (unsigned u = head[2]; u < head[0]; u++) at[ARRIVED + u - head[2]] = at[ARRIVED + 256 + u - head[2]] = COPIERS;
            put(group, head, sizeof head);
            put(plan, at, sizeof at);
            c = cuda_begin_command(ctx);
            const unsigned blocks = EF / 8 + 1 + B * NU * EF / 8;
            const GateUpWaitPush g = {{EF, NE, SLICE_GU, SLICE_GU, NU, EF, B}, total, total, COPIERS};
            CudaBuf *a[] = {l->gate, l->up, mixed, act, group, l->sh_gate, l->sh_up, sh_gi, gate_scalar, plan, chain};
            launch(c, gate_up_wait, blocks, 1, 256, a, 11, &g, sizeof g, 0); // in order behind the uploads
            total += blocks;
            const DownWaitPush d = {{NE, EF, SLICE_DOWN, 0, NU, 1, B}, total, COPIERS};
            CudaBuf *b[] = {l->down, act, hid, routing, l->sh_down, gate_scalar, group, chain, plan};
            launch(c, down_wait[B], NE / 16, 1, 256, b, 9, &d, sizeof d, 1);
            total += NE / 16;
        } else gate_up(c, B, kind == GATE_UP ? form : PLAIN, l, 0);
        if (kind == BESIDE_COPIES) {
            if (form == PLAIN) down(c, B, form, l, 0);
            finish(c);
            take(w, act, (size_t)B * (NU + 1) * EF, "activations");
            take(w, gate_scalar, B, "gate scalars");
            take(w, hid, (size_t)B * NE, "output");
            return o;
        }
        if (kind == GATE_UP) {
            finish(c);
            take(w, act, (size_t)B * (NU + 1) * EF, "activations");
            take(w, gate_scalar, B, "gate scalars");
            return o;
        }
        if (kind == DOWN_CACHED && form != PLAIN) {
            finish(c);
            uint32_t t[4 + 4 * BMAX * NU];
            cuda_download(ctx, group, t, sizeof t);
            for (unsigned u = 0; u < t[0] && u < BMAX * NU; u++) t[4 + 4 * u] += E;
            put(group, t, sizeof t);
            c = cuda_begin_command(ctx);
        }
        down(c, B, form, l, 0);
        finish(c);
        take(w, hid, (size_t)B * NE, "output");
    }
    return o;
}
static void alone(unsigned B, unsigned rep) {
    char what[128];
    draw();
    for (int kind = 0; kind < KINDS; kind++) {
        Words ref = one(B, rep, kind, PLAIN);
        for (int form = ROWS; form < FORMS; form++) {
            if (form == ROWS ? kind >= STEP : !roomy || kind == IN_ATTENTION || kind == BESIDE_COPIES) continue;
            Words got = one(B, rep, kind, form);
            snprintf(what, sizeof what, "%u rows, %s, %s, rep %u", B, form_name[form], kind_name[kind], rep);
            report(what, &ref, &got);
        }
        let_go(&ref);
    }
}
// `cycles` verifies of LAYERS recurrent layers, then the head mixer.
static void layers(CudaCmd *c, unsigned B, int form, unsigned cycles, int replay) {
    const int early = form != PLAIN;
    for (unsigned k = 0; k < cycles; k++)
        for (unsigned i = 0; i < LAYERS; i++) {
            Layer *l = &layer[i];
            mixer(c, B, form, l, 0, STRIDE, early && (k | i) != 0);
            inputs(c, B, form, l, 0, early);
            step(c, B, form, l, k % 3, replay && k ? 1 + i % (B - 1) : 0, early);
            output(c, B, form, l, early);
            mixer(c, B, form, l, 1, STRIDE, early);
            router(c, B, form, l, early);
            gate_up(c, B, form, l, form == RESIDENT);
            down(c, B, form, l, form == RESIDENT);
        }
    mixer(c, B, form, &layer[0], 0, RANK, early);
}
static void whole(unsigned B, unsigned rep) {
    const unsigned cycles = 1 + rep % 4;
    char what[128];
    Words o[FORMS] = {{.k = 0}, {.k = 0}, {.k = 0}};
    draw();
    spread = roomy && rep / 2 % 2 == 0;
    for (int form = 0; form < (roomy ? FORMS : RESIDENT); form++) {
        Words *w = &o[form];
        reset();
        CudaCmd *c = cuda_begin_command(ctx);
        layers(c, B, form, cycles, rep & 1);
        finish(c);
        const Layer *l = &layer[LAYERS - 1];
        take(w, mixed, (size_t)B * NE, "mixed");
        take(w, res, (size_t)B * HN, "streams");
        take(w, lo, (size_t)B * RANK, "low rank");
        take(w, qkv, (size_t)B * CC, "Q, K and V");
        take(w, gn, (size_t)B * DI, "step output");
        take(w, logits, (size_t)B * E, "logits");
        take(w, routing, (size_t)B * 2 * NU, "routing");
        take_group(w);
        take(w, act, (size_t)B * (NU + 1) * EF, "activations");
        for (int s = 0; s < 2; s++) take(w, l->state[s], STATE, s ? "state 1" : "state 0");
        take(w, layer[0].state[0], STATE, "first layer's state");
        take(w, l->conv, CONV, "convolution");
        snprintf(what, sizeof what, "%u rows, %s, %u verifies of %u layers%s", B, form_name[form], cycles, LAYERS, rep & 1 ? ", with replays" : "");
        if (form != PLAIN) report(what, &o[PLAIN], w);
    }
    let_go(&o[PLAIN]);
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static int by_value(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}
// Medians over runs that take turns, after a warm-up.
static void timings(unsigned B) {
    enum { RUNS = 15, CYCLES = 4 };
    const int forms = roomy ? FORMS : RESIDENT;
    double t[FORMS][RUNS];
    draw();
    spread = roomy;
    for (int r = -8; r < RUNS; r++)
        for (int form = 0; form < forms; form++) {
            reset();
            CudaCmd *c = cuda_begin_command(ctx);
            const double t0 = now_us();
            layers(c, B, form, CYCLES, 0);
            finish(c);
            if (r >= 0) t[form][r] = (now_us() - t0) / (CYCLES * LAYERS);
        }
    uint32_t distinct;
    cuda_download(ctx, group, &distinct, 4);
    printf("%u rows (%u experts in the last layer), us a layer:", B, distinct);
    for (int form = 0; form < forms; form++) {
        qsort(t[form], RUNS, sizeof(double), by_value);
        printf("%s %s %.1f (%.1f-%.1f)", form ? "," : "", form_name[form], t[form][RUNS / 2], t[form][0], t[form][RUNS - 1]);
    }
    printf("\n");
}

// Kernel `fmt` for B rows; qwen4_wide_rows.cu's are named after the most rows that they take.
static CudaPipe *pipe_(const char *fmt, unsigned B) {
    char name[96];
    snprintf(name, sizeof name, fmt, B);
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) fail(name);
    return p;
}
int main(int argc, char **argv) {
    const unsigned reps = argc > 1 ? (unsigned)atoi(argv[1]) : 8;
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (!(ctx = cuda_init(0))) fail("GPU init");
    roomy = cuda_sm_count(ctx) >= 32;
    src = module();
    for (unsigned B = 2; B <= BMAX; B++) {
        plain[B] = (Plain){.norm = pipe_("qwen4_hc_combine_norm", B), .down = {pipe_("dmmv_q8_0_btok%u_tr", B), pipe_("dmmv_bf16_btok%u_tr", B)},
                           .up = pipe_("qwen4_hc_up_mix_tok%u_tr", B), .in = pipe_("dmmv_multi4_btok%u_tr", B), .step = pipe_("ssm_decode_fused_pp_replay", B),
                           .out = pipe_("dmmv_q8_0_btok%u_r4_tr", B), .router = pipe_("moe_router_topk_bf16", B),
                           .gu = pipe_("dmmv_q4k_experts_gu_grouped_v2", B), .exps = pipe_("dmmv_q4k_experts_down_grouped_v2", B)};
        const unsigned R = B < WIDE ? B : BMAX;
        rows[B] = (Rows){.mixer = {pipe_("qwen4_rows%u_mixer_q8", R), pipe_("qwen4_rows%u_mixer_bf16", R)}, .in = pipe_("qwen4_rows%u_in", R),
                         .step = pipe_("ssm_decode_fused_pp_wait", R), .out = pipe_("qwen4_rows%u_out", R), .router = pipe_("qwen4_rows%u_router", R),
                         .exps = pipe_("qwen4_rows%u_down", R)};
        down_wait[B] = pipe_("qwen4_rows%u_down_wait", R);
        const unsigned S = B < WIDE ? 4 : BMAX;
        if (roomy)
            resident[B] = (Rows){.mixer = {pipe_("qwen4_resident%u_mixer_q8", S), pipe_("qwen4_resident%u_mixer_bf16", S)}, .in = pipe_("qwen4_resident%u_in", S),
                                 .step = pipe_("qwen4_resident%u_step", S), .out = pipe_("qwen4_resident%u_out", S), .router = pipe_("qwen4_resident%u_router", S),
                                 .gu = pipe_("qwen4_resident%u_gate_up", S), .exps = pipe_("qwen4_resident%u_down", S)};
    }
    gate_up_wait = pipe_("dmmv_q4k_experts_gu_grouped_v2_wait", 0);
    plan = buffer((ARRIVED + 512) * 4);
    rocm_direct_launches(ctx, 1); // as the engine launches a verify

    CudaBuf *gate = q4k_weights((size_t)E * EF * (NE / 256), 1), *up = q4k_weights((size_t)E * EF * (NE / 256), 1);
    CudaBuf *exps = q4k_weights((size_t)E * NE * (EF / 256), 2); // experts 256 to 511 are 0 to 255 again
    for (unsigned i = 0; i < LAYERS; i++) {
        Layer *l = &layer[i];
        float *n = floats(HN, 1e-5f);
        for (int k = 0; k < HN; k++) n[k] += 0.1f;
        l->mix_norm = upload(n, (size_t)HN * 4);
        l->mix_down[0] = q8_weights((size_t)STRIDE * (HN / 32), 1e-4f);
        l->mix_up[0] = q8_weights((size_t)HN * (RANK / 32), 2e-4f);
        l->mix_down[1] = bf16_weights((size_t)STRIDE * HN, 5e-5f);
        l->mix_up[1] = bf16_weights((size_t)HN * RANK, 5e-5f);
        l->qkv = q8_weights((size_t)CC * (NE / 32), 1e-4f);
        l->z = q8_weights((size_t)DI * (NE / 32), 1e-4f);
        l->alpha = bf16_weights((size_t)DTR * NE, 1e-3f);
        l->beta = bf16_weights((size_t)DTR * NE, 1e-3f);
        l->out = q8_weights((size_t)NE * (DI / 32), 1e-4f);
        l->router = router_weights(4 + 5 * i);
        l->gate = gate; l->up = up; l->down = exps;
        l->sh_gate = q8_weights((size_t)EF * (NE / 32), 1e-4f);
        l->sh_up = q8_weights((size_t)EF * (NE / 32), 1e-4f);
        l->sh_down = q8_weights((size_t)NE * (EF / 32), 1e-4f);
        l->state[0] = buffer((size_t)STATE * 4);
        l->state[1] = buffer((size_t)STATE * 4);
        l->conv = buffer((size_t)CONV * 4);
        l->vec = buffer((size_t)BMAX * VEC * 4);
        for (int h = 0; h < HIST; h++) l->hist[h] = buffer((size_t)CONV * 4);
    }
    conv_kernel = upload(floats((size_t)CC * 4, 5e-4f), (size_t)CC * 16);
    dt_bias = upload(floats(DTR, 1e-3f), DTR * 4);
    ssm_a = upload(floats(DTR, 1e-3f), DTR * 4);
    float *ones = floats(DS, 1e-4f);
    for (int i = 0; i < DS; i++) ones[i] += 1.0f;
    gn_norm = upload(ones, DS * 4);
    sh_gi = upload(floats(NE, 1e-3f), NE * 4);
    res = buffer((size_t)BMAX * HN * 4); hid = buffer((size_t)BMAX * NE * 4); lo = buffer((size_t)BMAX * STRIDE * 4);
    xn = buffer((size_t)BMAX * HN * 4); rinv = buffer((size_t)BMAX * HC * 4); mixed = buffer((size_t)BMAX * NE * 4);
    qkv = buffer((size_t)BMAX * CC * 4); zz = buffer((size_t)BMAX * DI * 4); alpha = buffer((size_t)BMAX * 512 * 4); beta = buffer((size_t)BMAX * DTR * 4);
    gn = buffer((size_t)BMAX * DI * 4); logits = buffer((size_t)BMAX * E * 4); routing = buffer((size_t)BMAX * 2 * NU * 4); counter = buffer(32);
    group = buffer((4 + 4 * 64) * 4); act = buffer((size_t)BMAX * (NU + 1) * EF * 4); gate_scalar = buffer(32); chain = buffer(CHAIN * 4);
    parts = buffer((576 + 8 * BMAX * 256) * 4);
    fill(parts, 0, 576 * 4); // the counts, which no launch sets back

    for (unsigned B = 2; B <= BMAX; B++) {
        for (unsigned r = 0; r < reps; r++) alone(B, r);
        for (unsigned r = 0; r < reps; r++) whole(B, r);
    }
    printf("%s: %u outputs compared, %u cases with differences\n", fails ? "FAIL" : "PASS", checks, fails);
    for (unsigned B = 2; B <= BMAX; B++) timings(B);
    return fails != 0;
}
