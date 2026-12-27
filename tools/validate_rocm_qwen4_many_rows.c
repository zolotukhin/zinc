// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qwen4_many_rows.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qwen4-many-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qwen4-many-rows [reps]
//
// qwen4_many_rows.cu's kernels for 9 to 16 rows, and qwen4_resident_rows.cu's, against
// the launches whose words they write, at Qwen4 35B-A3B's shapes on random weights and
// inputs. Those take at most eight rows, so the reference runs a pass's rows in two halves:
//   mixer   qwen4_hc_combine_norm, dmmv_q8_0_btok<B>_tr or dmmv_bf16_btok<B>_tr,
//           qwen4_hc_up_mix_tok<B>_tr
//   in      dmmv_multi4_btok<B>_tr, for a recurrent block's four matrices and an
//           attention block's three
//   out     dmmv_q8_0_btok<B>_r4_tr
//   step    ssm_decode_slot_rows, which qwen4_many_rows.cu's kernels run beside too
//   experts moe_router_topk_bf16, dmmv_q4k_experts_gu_grouped_v2 and
//           dmmv_q4k_experts_down_grouped_v2; the expert table is checked against
//           the routing, since it has a form of its own
// First each kernel alone, launched in order. Then whole recurrent layers as a pass of
// up to eight texts runs them, each launch early beside the one that it waits for
// (hipExtAnyOrderLaunch), with one to eight rows a text for the recurrent step and
// some of them rejected, and the head mixer after them. Every output must agree word
// for word, no wait may give up, and the counts must be the host's. The mixers run
// both with roles by the processor that a block lands on and with roles in the order
// in which blocks start. Last, what a layer takes in each form. The kernels come from
// the engine's own module (cuda_kernels.zig).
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
typedef struct { unsigned K, rows[4], types[4]; } MultiPush;
typedef struct { MultiPush p; unsigned target, flags; } MultiChainPush;
typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset, dt_rank, d_inner, d_state, n_group, ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok;
} StepPush;
enum { TEXTS = 8 };
typedef struct { StepPush base; unsigned state_stride, conv_rows, vec_rows, target, slot[TEXTS], row[TEXTS], pos[TEXTS], flags[TEXTS]; } SlotRowsPush;

// Hidden size 2048 in 4 streams, mixers of rank 256 with 4 inject values; 16
// groups of two 128 x 128 states; 256 experts of 512, of which a token uses 8.
enum { NE = 2048, HC = 4, HN = HC * NE, RANK = 256, STRIDE = RANK + HC, CC = 8192, DI = 4096, DTR = 32, NG = 16, DS = 128 };
enum { E = 256, NU = 8, EF = 512, SLICE_GU = EF * (NE / 256) * 144, SLICE_DOWN = NE * (EF / 256) * 144 };
enum { STATE = 2 * NG * DS * DS, CONV = 3 * CC, CONV_ROWS = 11, VEC = 3 * NG * DS + 2 * NG, VEC_ROWS = 16, PENDING = 8 };
// The expert table: how many experts, where each has its rows in the list, the list.
// The parts of sums: 64 counts, then room for the values.
enum { LAYERS = 4, BMIN = 9, BMAX = 16, CHAIN = 832, SIGNAL = 2, PAIRS = 4 + 4 * E, TABLE = PAIRS + BMAX * NU, PARTS = 64 + 512 + 64 * 512 * 13 };

enum { PLAIN, MANY, RESIDENT, FORMS, BLOCKS = 32, LAST = 1 }; // a launch's forms; the blocks of a resident one, and its flag when none follows

static CudaCtx *ctx;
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
static CudaBuf *q4k_weights(size_t blocks) {
    const size_t bytes = blocks * 144;
    unsigned char *v = host(bytes);
    for (size_t b = 0; b < blocks; b++) {
        const float df = 1e-4f + (float)(rnd() % 1000u) * 1e-7f;
        const uint16_t d = half_of(df), m = half_of(7.5f * df);
        memcpy(v + b * 144, &d, 2);
        memcpy(v + b * 144 + 2, &m, 2);
        for (int i = 4; i < 144; i += 4) { const uint32_t r = rnd(); memcpy(v + b * 144 + i, &r, 4); }
    }
    return upload(v, bytes);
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
    CudaBuf *state, *conv, *conv_ring, *vec_ring; // of all texts
    unsigned base[TEXTS]; // the position that each text's state stands at
} Layer;
static Layer layer[LAYERS];
static CudaBuf *conv_kernel, *dt_bias, *ssm_a, *gn_norm, *sh_gi;
static CudaBuf *res, *hid, *lo, *xn, *rinv, *mixed, *qkv, *zz, *alpha, *beta, *gn, *logits, *routing, *counter, *group, *group2, *act, *gate_scalar, *chain, *parts, *resident_parts;
static unsigned total, streams, injects; // the counts so far, those once the last mixer's streams were written, and the mixers launched
static unsigned spread; // whether the mixers' blocks take their roles by processor

typedef struct { CudaPipe *norm, *down[2], *up, *in, *out, *router, *gu, *exps; } Plain;
static Plain plain[BMAX / 2 + 1];
static CudaPipe *step_pipe;
typedef struct { CudaPipe *mixer[2], *in, *step, *step4, *out, *router, *gu, *exps; } Many;
static Many many, resident;
static unsigned launches; // of the experts' down projection

static void launch(CudaCmd *c, CudaPipe *p, unsigned gx, unsigned gy, unsigned block, CudaBuf **b, unsigned n, const void *push, size_t size, int early) {
    const uint32_t grid[3] = {gx, gy, 1}, bl[3] = {block, 1, 1};
    if (early) rocm_dispatch_unordered(c, p, grid, bl, b, n, push, size, 0);
    else cuda_dispatch(c, p, grid, bl, b, n, push, size, 0);
}
// Rows `first` to `first + n` of a buffer with `width` words a row. The views live as long as the program.
static CudaBuf *part(CudaBuf *b, unsigned first, unsigned n, unsigned width) {
    if (first == 0) return b;
    CudaBuf *a = cuda_alias_buffer(b, (size_t)first * width * 4, (size_t)n * width * 4);
    if (!a) fail("view");
    return a;
}
// The plain launches take B rows in two halves.
#define HALVES(B) for (unsigned at = 0, n = ((B) + 1) / 2; at < (B); at += n, n = (B) - at)

typedef struct { DmmvChainPush p; unsigned pages_a, pages; } OutAheadPush;
typedef struct { ExpertsPush p; unsigned x_target, table_target, copiers; } GateUpWaitPush;
typedef struct { ExpertsPush p; unsigned target, copiers; } DownWaitPush;
enum { COPIERS = 5, ARRIVED = 1 + 2 * 256 }; // of the plan of the expert cache
static CudaPipe *gate_up_wait, *down_wait;
static CudaBuf *arrivals;
// A mixer whose down projection has `m` rows: a layer's token mixer (ffn 0) or FFN
// mixer (1) with the inject rows, or the head mixer without them.
static void mixer(CudaCmd *c, unsigned B, int form, const Layer *l, int ffn, unsigned m, int early, int last) {
    const HcPush hp = {NE, HC, RANK, STRIDE, 1e-6f, 0};
    const DmmvPush dp = {m, HN, 0, 0, 0, 0};
    const UpMixPush up = {NE, HC, RANK, m, (unsigned)ffn};
    if (form == RESIDENT) {
        const MixerPush p = {hp, dp, up, BLOCKS, injects++, total + BLOCKS, total + BLOCKS + BLOCKS / 8, B << 8 | (last ? LAST : 0), total, early ? streams : total};
        CudaBuf *a[] = {res, hid, lo, l->mix_norm, xn, l->mix_down[ffn], l->mix_up[ffn], mixed, hid, chain, resident_parts};
        launch(c, resident.mixer[ffn], BLOCKS, 1, 512, a, 11, &p, sizeof p, early);
        total += BLOCKS + BLOCKS / 8 + BLOCKS;
        streams = total;
        return;
    }
    if (form == MANY) {
        const unsigned groups = ffn ? 4 : 8;
        const MixerPush p = {hp, dp, up, 32, injects++, total + 32, total + 32 + groups, (ffn ? 1u : 3u) | B << 8 | spread << 16, total, early ? streams : total};
        CudaBuf *a[] = {res, hid, lo, l->mix_norm, xn, l->mix_down[ffn], l->mix_up[ffn], mixed, hid, chain, parts};
        launch(c, many.mixer[ffn], 64, 1, 512, a, 11, &p, sizeof p, early);
        total += 32 + groups + 32;
        streams = total;
        return;
    }
    HALVES(B) {
        CudaBuf *r = part(res, at, n, HN), *h = part(hid, at, n, NE), *x = part(xn, at, n, HN), *mi = part(mixed, at, n, NE);
        CudaBuf *in = part(lo, at, n, STRIDE), *o = part(lo, at, n, m);
        CudaBuf *a[] = {r, h, in, l->mix_norm, x, x, rinv}, *d[] = {l->mix_down[ffn], x, o}, *u[] = {l->mix_up[ffn], o, x, mi, h};
        launch(c, plain[n].norm, HC, n, 1024, a, 7, &hp, sizeof hp, 0);
        if (ffn) launch(c, plain[n].down[1], m, 1, 256, d, 3, &dp, sizeof dp, 0);
        else launch(c, plain[n].down[0], m, 1, 64, d, 3, &dp, sizeof dp, 0);
        launch(c, plain[n].up, NE / 8, 1, 256, u, 5, &up, sizeof up, 0);
    }
}
// A recurrent block's input projections, or an attention block's.
static void inputs(CudaCmd *c, unsigned B, int form, const Layer *l, int attention, int early) {
    const MultiPush recurrent = {NE, {CC, DI, DTR, DTR}, {0, 0, 1, 1}}, three = {NE, {CC, 512, 512, 0}, {0, 0, 0, 0}}, mp = attention ? three : recurrent;
    CudaBuf *third = attention ? l->qkv : l->alpha;
    if (form != PLAIN) {
        CudaBuf *a[] = {l->qkv, l->z, third, l->beta, mixed, qkv, zz, alpha, beta, chain, parts};
        const MultiChainPush p = {mp, total, SIGNAL | B << 8};
        if (form == RESIDENT) launch(c, resident.in, BLOCKS, 1, 384, a, 10, &p, sizeof p, early);
        else launch(c, many.in, 64, 1, 512, a, 11, &p, sizeof p, early);
        total += 32;
        return;
    }
    HALVES(B) {
        CudaBuf *a[] = {l->qkv, l->z, third, l->beta, part(mixed, at, n, NE), part(qkv, at, n, CC), part(zz, at, n, mp.rows[1]), part(alpha, at, n, mp.rows[2]), part(beta, at, n, DTR)};
        launch(c, plain[n].in, (mp.rows[0] + mp.rows[1] + mp.rows[2] + mp.rows[3]) / 4, 1, 64, a, 9, &mp, sizeof mp, 0);
    }
}
// The rows of a pass: `n` texts, text i with `tokens[i]` rows from its position `pos[i]` on.
typedef struct { unsigned n, tokens[TEXTS], pos[TEXTS]; } Pass;
// The recurrent step: ssm_decode_slot_rows or its resident twin, with the texts' states
// in rings, as slot_rings.zig drives it.
static void step(CudaCmd *c, int form, Layer *l, const Pass *pass, int early) {
    SlotRowsPush p = {{CC, 4, 0, 0, DTR, DI, DS, NG, 0, 0, 6, 0}, STATE, CONV_ROWS, VEC_ROWS, total, {0}, {0}, {0}, {0}};
    unsigned row = 0;
    for (unsigned i = 0; i < pass->n; i++) {
        const unsigned pos = pass->pos[i], tokens = pass->tokens[i], replay = pos - l->base[i], store = replay > 0 && replay + tokens > PENDING;
        if (store) l->base[i] = pos;
        p.slot[i] = i; p.row[i] = row; p.pos[i] = pos;
        p.flags[i] = tokens | replay << 8 | store << 16 | (pos < 3 ? 3 - pos : 0) << 20 | pos % 3 << 24;
        row += tokens;
    }
    CudaBuf *a[] = {qkv, conv_kernel, l->conv, dt_bias, alpha, beta, ssm_a, l->state, zz, gn_norm, gn, l->conv_ring, l->vec_ring, chain};
    const unsigned blocks = form == RESIDENT && pass->n > 2 ? NG / 2 : NG; // a text
    if (blocks != NG) launch(c, resident.step4, blocks, (pass->n + 3) / 4 * 4, 512, a, 14, &p, sizeof p, early);
    else if (form == RESIDENT) launch(c, resident.step, blocks, 2, 512, a, 14, &p, sizeof p, early);
    else launch(c, step_pipe, blocks, pass->n, 512, a, 14, &p, sizeof p, early);
    total += blocks * pass->n;
}
static void output(CudaCmd *c, unsigned B, int form, const Layer *l, int early) {
    if (form == RESIDENT) {
        const DmmvChainPush p = {{NE, DI, 0, 0, 0, 0}, total, B << 8};
        CudaBuf *a[] = {l->out, gn, hid, chain};
        launch(c, resident.out, BLOCKS, 1, 512, a, 4, &p, sizeof p, early);
        total += BLOCKS;
        return;
    }
    if (form == MANY) {
        const DmmvChainPush p = {{NE, DI, 0, 0, 0, 0}, total, B << 8};
        const OutAheadPush q = {p, 1040, 1040 + 1024}; // whole pages of 4 KB of the FFN mixer's matrices
        CudaBuf *a[] = {l->out, gn, hid, chain, l->mix_down[1], l->mix_up[1]};
        launch(c, many.out, NE / 64, 1, 1024, a, 6, &q, sizeof q, early);
        total += NE / 64;
        return;
    }
    const DmmvPush p = {NE, DI, 0, 0, 0, 0};
    HALVES(B) {
        CudaBuf *a[] = {l->out, part(gn, at, n, DI), part(hid, at, n, NE)};
        launch(c, plain[n].out, NE / 4, 1, 64, a, 3, &p, sizeof p, 0);
    }
}
// Router, gate/up and down: the routed experts and the shared one.
static void experts(CudaCmd *c, unsigned B, int form, const Layer *l, int early, int last) {
    if (form != PLAIN) {
        const RouterWaitPush r = {{E, NE, NU, B}, total};
        const ExpertsPush g = {EF, NE, SLICE_GU, SLICE_GU, NU, EF, B}, d = {NE, EF, SLICE_DOWN, form == RESIDENT && !last ? ++launches : 0, NU, 1, B};
        const Many *k = form == RESIDENT ? &resident : &many;
        CudaBuf *ra[] = {l->router, mixed, logits, routing, counter, group, chain};
        CudaBuf *a[] = {l->gate, l->up, mixed, act, group, l->sh_gate, l->sh_up, sh_gi, gate_scalar};
        CudaBuf *b[] = {l->down, act, hid, routing, l->sh_down, gate_scalar, group, chain};
        launch(c, k->router, 16 * ((B + 7) / 8), 1, 256, ra, 7, &r, sizeof r, early);
        total += form == MANY; // the resident router counts nothing
        launch(c, k->gu, (EF / 8 + 1) * ((B + 7) / 8) + B * NU * EF / 8, 1, 256, a, 9, &g, sizeof g, 0);
        launch(c, k->exps, 64, 1, 512, b, 8, &d, sizeof d, 0);
        total += 64;
        return;
    }
    HALVES(B) {
        const RouterPush r = {E, NE, NU, n};
        const ExpertsPush g = {EF, NE, SLICE_GU, SLICE_GU, NU, EF, n}, d = {NE, EF, SLICE_DOWN, 0, NU, 1, n};
        CudaBuf *x = part(mixed, at, n, NE), *ac = part(act, at, n, (NU + 1) * EF), *ro = part(routing, at, n, 2 * NU), *gs = part(gate_scalar, at, n, 1), *t = at ? group2 : group;
        CudaBuf *ra[] = {l->router, x, part(logits, at, n, E), ro, part(counter, at, n, 1), t};
        CudaBuf *a[] = {l->gate, l->up, x, ac, t, l->sh_gate, l->sh_up, sh_gi, gs}, *b[] = {l->down, ac, part(hid, at, n, NE), ro, l->sh_down, gs, t};
        launch(c, plain[n].router, E / 4, n, 128, ra, 6, &r, sizeof r, 0);
        launch(c, plain[n].gu, EF / 8 + 1 + n * NU * EF / 8, 1, 256, a, 9, &g, sizeof g, 0);
        launch(c, plain[n].exps, NE / 8, 1, 256, b, 7, &d, sizeof d, 0);
    }
}

// Gate/up and down as they run beside the copies of the expert cache, on the router's
// table. Its last experts are on their way: the counts say that they arrived, and any
// other count is one that nobody may wait for.
static void beside_copies(CudaCmd *c, unsigned B, const Layer *l) {
    static uint32_t t[TABLE];
    uint32_t at[ARRIVED + 512] = {0};
    cuda_download(ctx, group, t, sizeof t);
    t[2] = rnd() % (t[0] + 1);
    for (unsigned u = t[2]; u < t[0]; u++) {
        const uint32_t *e = t + 4 + 4 * u;
        for (unsigned k = 0; k < e[1]; k++) t[PAIRS + e[2] + k] |= (u - t[2] + 1) << 24;
        at[ARRIVED + u - t[2]] = at[ARRIVED + 256 + u - t[2]] = COPIERS;
    }
    put(group, t, sizeof t);
    put(arrivals, at, sizeof at);
    const unsigned blocks = (EF / 8 + 1) * ((B + 7) / 8) + B * NU * EF / 8;
    const GateUpWaitPush g = {{EF, NE, SLICE_GU, SLICE_GU, NU, EF, B}, total, total, COPIERS};
    const DownWaitPush d = {{NE, EF, SLICE_DOWN, 0, NU, 1, B}, total + blocks, COPIERS};
    CudaBuf *a[] = {l->gate, l->up, mixed, act, group, l->sh_gate, l->sh_up, sh_gi, gate_scalar, arrivals, chain};
    CudaBuf *b[] = {l->down, act, hid, routing, l->sh_down, gate_scalar, group, chain, arrivals};
    launch(c, gate_up_wait, blocks, 1, 256, a, 11, &g, sizeof g, 0); // in order behind the uploads
    launch(c, down_wait, 64, 1, 512, b, 9, &d, sizeof d, 1);
    total += blocks + 64;
}

// ---- The checks -------------------------------------------------------------------------
static float *h_res, *h_hid, *h_lo, *h_mixed, *h_gn, *h_state, *h_conv;
static void draw(void) {
    free(h_res); free(h_hid); free(h_lo); free(h_mixed); free(h_gn); free(h_state); free(h_conv);
    h_res = alike(HN, 1e-3f);
    h_hid = alike(NE, 1e-3f);
    h_lo = floats(BMAX * STRIDE, 2e-3f);
    h_mixed = alike(NE, 2e-3f);
    h_gn = floats(BMAX * DI, 1e-3f);
    h_state = floats((size_t)TEXTS * STATE, 1e-5f);
    h_conv = floats((size_t)TEXTS * CONV, 1e-3f);
}
static void reset(void) {
    put(res, h_res, (size_t)BMAX * HN * 4);
    put(hid, h_hid, (size_t)BMAX * NE * 4);
    put(lo, h_lo, (size_t)BMAX * STRIDE * 4);
    put(mixed, h_mixed, (size_t)BMAX * NE * 4);
    put(gn, h_gn, (size_t)BMAX * DI * 4);
    fill(act, 0xff, (size_t)BMAX * (NU + 1) * EF * 4);
    fill(xn, 0xff, (size_t)BMAX * HN * 4);
    fill(qkv, 0xff, (size_t)BMAX * CC * 4);
    fill(zz, 0xff, (size_t)BMAX * DI * 4);
    fill(alpha, 0xff, (size_t)BMAX * 512 * 4);
    fill(beta, 0xff, (size_t)BMAX * DTR * 4);
    static const uint32_t zero[CHAIN];
    put(chain, zero, sizeof zero);
    put(counter, zero, BMAX * 4);
    put(parts, zero, 64 * 4);
    put(resident_parts, zero, 64 * 4);
    total = streams = injects = 0;
}
static void reset_states(void) {
    for (unsigned i = 0; i < LAYERS; i++) {
        Layer *l = &layer[i];
        put(l->state, h_state, (size_t)TEXTS * STATE * 4);
        put(l->conv, h_conv, (size_t)TEXTS * CONV * 4);
        fill(l->conv_ring, 0, (size_t)TEXTS * CONV_ROWS * CC * 4);
        fill(l->vec_ring, 0, (size_t)TEXTS * VEC_ROWS * VEC * 4);
        memset(l->base, 0, sizeof l->base);
    }
}
static void finish(CudaCmd *c) {
    if (!rocm_commit_and_wait_checked(c)) fail("launch");
}
static void drop(Words *w) {
    for (unsigned k = 0; k < w->k; k++) free(w->w[k]);
    w->k = 0;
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
    }
    drop(got);
    fails += bad;
}
// The expert table must have each expert of the routing once, with all its rows.
static void check_table(const char *what, unsigned B) {
    static uint32_t t[TABLE], r[BMAX * 2 * NU];
    static unsigned char used[E];
    cuda_download(ctx, group, t, sizeof t);
    cuda_download(ctx, routing, r, sizeof r);
    unsigned bad = 0, seen = 0, distinct = 0;
    memset(used, 0, sizeof used);
    for (unsigned i = 0; i < B * NU; i++) {
        const unsigned id = r[i / NU * 2 * NU + i % NU];
        if (id >= E) bad++;
        else if (!used[id]) used[id] = 1, distinct++;
    }
    if (t[0] != distinct) bad++;
    for (unsigned u = 0; u < t[0] && u < E; u++) {
        const uint32_t *e = t + 4 + 4 * u;
        for (unsigned k = 0; k < e[1]; k++, seen++) {
            if (e[2] + k >= B * NU) { bad++; break; }
            const uint32_t id = t[PAIRS + e[2] + k] & 0xffffu, pair = t[PAIRS + e[2] + k] >> 16;
            if (id != e[0] || pair >= B * NU || r[pair / NU * 2 * NU + pair % NU] != id) bad++;
        }
    }
    if (seen != B * NU) bad++;
    if (bad) printf("%s: the expert table has %u faults (%u experts of %u, %u rows of %u)\n", what, bad, t[0], distinct, seen, B * NU);
    checks++;
    fails += bad != 0;
}
static const char *const form_name[FORMS] = {"in order", "kernels for more rows", "resident kernels"};
static void alone(unsigned B, unsigned rep) {
    const Layer *l = &layer[rep % LAYERS];
    char what[128];
    draw();
    for (int kind = 0; kind < 8; kind++) {
        static const char *const names[] = {"token mixer", "FFN mixer", "head mixer", "recurrent inputs", "attention inputs", "output projection", "router and experts", "experts beside copies"};
        Words o[FORMS] = {{.k = 0}, {.k = 0}, {.k = 0}};
        for (int form = 0; form < (kind == 7 ? RESIDENT : FORMS); form++) {
            Words *w = &o[form];
            snprintf(what, sizeof what, "%u rows, %s, rep %u, %s", B, names[kind], rep, form_name[form]);
            reset();
            if (kind >= 6) fill(hid, 0, (size_t)BMAX * NE * 4);
            spread = rep % 2 == 0;
            CudaCmd *c = cuda_begin_command(ctx);
            if (kind < 3) mixer(c, B, form, l, kind == 1, kind == 2 ? RANK : STRIDE, 0, 1);
            if (kind == 3 || kind == 4) inputs(c, B, form, l, kind == 4, 0);
            if (kind == 5) output(c, B, form, l, 0);
            if (kind >= 6) experts(c, B, form, l, 0, 1);
            finish(c);
            if (kind == 7 && form == MANY) { // once more, with the router's table
                fill(hid, 0, (size_t)BMAX * NE * 4);
                fill(act, 0xff, (size_t)BMAX * (NU + 1) * EF * 4);
                c = cuda_begin_command(ctx);
                beside_copies(c, B, l);
                finish(c);
            }
            if (kind < 3) {
                take(w, res, (size_t)B * HN, "streams");
                take(w, xn, (size_t)B * HN, "norm");
                take(w, lo, (size_t)B * (kind == 2 ? RANK : STRIDE), "low rank");
                take(w, mixed, (size_t)B * NE, "mixed");
            }
            if (kind == 3 || kind == 4) {
                take(w, qkv, (size_t)B * CC, "first");
                take(w, zz, (size_t)B * (kind == 3 ? DI : 512), "second");
                take(w, alpha, (size_t)B * (kind == 3 ? DTR : 512), "third");
                if (kind == 3) take(w, beta, (size_t)B * DTR, "fourth");
            }
            if (kind >= 6) {
                take(w, logits, (size_t)B * E, "logits");
                take(w, routing, (size_t)B * 2 * NU, "routing");
                take(w, gate_scalar, B, "shared expert's gate");
                take(w, act, (size_t)B * (NU + 1) * EF, "activations");
                if (form != PLAIN && kind == 6) check_table(what, B);
            }
            if (kind != 3 && kind != 4) take(w, hid, (size_t)B * NE, "output");
            if (form != PLAIN) report(what, &o[PLAIN], w);
        }
        drop(&o[PLAIN]);
    }
}
// Passes of LAYERS recurrent layers, then the head mixer.
static void layers(CudaCmd *c, unsigned B, int form, unsigned n, const Pass *passes) {
    const int early = form != PLAIN;
    for (unsigned k = 0; k < n; k++)
        for (unsigned i = 0; i < LAYERS; i++) {
            Layer *l = &layer[i];
            mixer(c, B, form, l, 0, STRIDE, early && (k | i) != 0, 0);
            inputs(c, B, form, l, 0, early);
            step(c, form, l, &passes[k], early);
            output(c, B, form, l, early);
            mixer(c, B, form, l, 1, STRIDE, early, 0);
            experts(c, B, form, l, early, 0);
        }
    mixer(c, B, form, &layer[0], 0, RANK, early, 1);
}
// `n` passes of B rows for `texts` texts. Of a text's rows the first counts, and a random number of the others.
enum { PASSES = 4 };
static void plan(Pass *passes, unsigned n, unsigned B, unsigned texts) {
    unsigned pos[TEXTS] = {0};
    for (unsigned k = 0; k < n; k++) {
        Pass *p = &passes[k];
        p->n = texts;
        for (unsigned i = 0; i < texts; i++) p->tokens[i] = 1, p->pos[i] = pos[i];
        for (unsigned left = B - texts; left > 0;) {
            const unsigned i = rnd() % texts;
            if (p->tokens[i] < PENDING) p->tokens[i]++, left--;
        }
        for (unsigned i = 0; i < texts; i++) pos[i] += 1 + rnd() % p->tokens[i];
    }
}
static void whole(unsigned B, unsigned rep) {
    const unsigned n = 1 + rep % PASSES;
    Pass passes[PASSES];
    char what[128];
    Words o[FORMS] = {{.k = 0}, {.k = 0}, {.k = 0}};
    draw();
    plan(passes, n, B, 2 + rnd() % (TEXTS - 1));
    spread = rep / 2 % 2 == 0;
    for (int form = 0; form < FORMS; form++) {
        Words *w = &o[form];
        reset();
        reset_states();
        CudaCmd *c = cuda_begin_command(ctx);
        layers(c, B, form, n, passes);
        finish(c);
        const Layer *l = &layer[LAYERS - 1];
        take(w, mixed, (size_t)B * NE, "mixed");
        take(w, res, (size_t)B * HN, "streams");
        take(w, lo, (size_t)B * RANK, "low rank");
        take(w, qkv, (size_t)B * CC, "Q, K and V");
        take(w, gn, (size_t)B * DI, "step output");
        take(w, logits, (size_t)B * E, "logits");
        take(w, routing, (size_t)B * 2 * NU, "routing");
        take(w, act, (size_t)B * (NU + 1) * EF, "activations");
        take(w, l->state, (size_t)TEXTS * STATE, "states");
        take(w, layer[0].state, (size_t)TEXTS * STATE, "first layer's states");
        take(w, l->conv_ring, (size_t)TEXTS * CONV_ROWS * CC, "convolution");
        take(w, l->vec_ring, (size_t)TEXTS * VEC_ROWS * VEC, "vectors");
        snprintf(what, sizeof what, "%u rows, %u passes of %u layers, %u texts, %s", B, n, LAYERS, passes[0].n, form_name[form]);
        if (form != PLAIN) report(what, &o[PLAIN], w);
    }
    drop(&o[PLAIN]);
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
    enum { RUNS = 15 };
    double t[FORMS][RUNS];
    Pass passes[PASSES];
    draw();
    plan(passes, PASSES, B, TEXTS);
    spread = 1;
    for (int r = -4; r < RUNS; r++)
        for (int form = 0; form < FORMS; form++) {
            reset();
            reset_states();
            CudaCmd *c = cuda_begin_command(ctx);
            const double t0 = now_us();
            layers(c, B, form, PASSES, passes);
            finish(c);
            if (r >= 0) t[form][r] = (now_us() - t0) / (PASSES * LAYERS);
        }
    for (int form = 0; form < FORMS; form++) qsort(t[form], RUNS, sizeof(double), by_value);
    uint32_t distinct;
    cuda_download(ctx, group, &distinct, 4);
    printf("%u rows of %u texts (%u experts in the last layer): the launches in order, half the rows at a time, %.1f us a layer, the kernels for more rows %.1f (%.1f-%.1f), "
           "the resident ones %.1f (%.1f-%.1f)\n",
           B, passes[0].n, distinct, t[PLAIN][RUNS / 2], t[MANY][RUNS / 2], t[MANY][0], t[MANY][RUNS - 1], t[RESIDENT][RUNS / 2], t[RESIDENT][0], t[RESIDENT][RUNS - 1]);
}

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
    if (cuda_sm_count(ctx) < 32) fail("a card with 32 processors is needed");
    src = module();
    for (unsigned B = BMIN / 2; B <= BMAX / 2; B++)
        plain[B] = (Plain){.norm = pipe_("qwen4_hc_combine_norm", B), .down = {pipe_("dmmv_q8_0_btok%u_tr", B), pipe_("dmmv_bf16_btok%u_tr", B)},
                           .up = pipe_("qwen4_hc_up_mix_tok%u_tr", B), .in = pipe_("dmmv_multi4_btok%u_tr", B), .out = pipe_("dmmv_q8_0_btok%u_r4_tr", B),
                           .router = pipe_("moe_router_topk_bf16", B), .gu = pipe_("dmmv_q4k_experts_gu_grouped_v2", B), .exps = pipe_("dmmv_q4k_experts_down_grouped_v2", B)};
    step_pipe = pipe_("ssm_decode_slot_rows", 0);
    many = (Many){.mixer = {pipe_("qwen4_rows16_mixer_q8", 0), pipe_("qwen4_rows16_mixer_bf16", 0)}, .in = pipe_("qwen4_rows16_in", 0), .out = pipe_("qwen4_rows16_out", 0),
                  .router = pipe_("qwen4_rows16_router", 0), .gu = pipe_("qwen4_rows16_gate_up", 0), .exps = pipe_("qwen4_rows16_down", 0)};
    resident = (Many){.mixer = {pipe_("qwen4_resident16_mixer_q8", 0), pipe_("qwen4_resident16_mixer_bf16", 0)}, .in = pipe_("qwen4_resident16_in", 0),
                      .step = pipe_("qwen4_resident_slot_step", 0), .step4 = pipe_("qwen4_resident_slot_step4", 0), .out = pipe_("qwen4_resident16_out", 0), .router = pipe_("qwen4_resident16_router", 0), .gu = many.gu,
                      .exps = pipe_("qwen4_resident16_down", 0)};
    gate_up_wait = pipe_("qwen4_rows16_gate_up_wait", 0); down_wait = pipe_("qwen4_rows16_down_wait", 0);
    arrivals = buffer((ARRIVED + 512) * 4);
    rocm_direct_launches(ctx, 1); // as the engine launches a pass

    CudaBuf *gate = q4k_weights((size_t)E * EF * (NE / 256)), *up = q4k_weights((size_t)E * EF * (NE / 256)), *exps = q4k_weights((size_t)E * NE * (EF / 256));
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
        l->router = router_weights(4 + 12 * i);
        l->gate = gate; l->up = up; l->down = exps;
        l->sh_gate = q8_weights((size_t)EF * (NE / 32), 1e-4f);
        l->sh_up = q8_weights((size_t)EF * (NE / 32), 1e-4f);
        l->sh_down = q8_weights((size_t)NE * (EF / 32), 1e-4f);
        l->state = buffer((size_t)TEXTS * STATE * 4);
        l->conv = buffer((size_t)TEXTS * CONV * 4);
        l->conv_ring = buffer((size_t)TEXTS * CONV_ROWS * CC * 4);
        l->vec_ring = buffer((size_t)TEXTS * VEC_ROWS * VEC * 4);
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
    gn = buffer((size_t)BMAX * DI * 4); logits = buffer((size_t)BMAX * E * 4); routing = buffer((size_t)BMAX * 2 * NU * 4); counter = buffer(BMAX * 4);
    group = buffer(TABLE * 4); group2 = buffer(TABLE * 4); act = buffer((size_t)BMAX * (NU + 1) * EF * 4); gate_scalar = buffer(BMAX * 4);
    chain = buffer(CHAIN * 4); parts = buffer((size_t)PARTS * 4); resident_parts = buffer((size_t)(64 + 2 * 512 + 8 * BMAX * RANK) * 4);

    for (unsigned B = BMIN; B <= BMAX; B++) {
        for (unsigned r = 0; r < reps; r++) alone(B, r);
        for (unsigned r = 0; r < reps; r++) whole(B, r);
    }
    printf("%s: %u outputs compared, %u cases with differences\n", fails ? "FAIL" : "PASS", checks, fails);
    for (unsigned B = BMIN; B <= BMAX; B++) timings(B);
    return fails != 0;
}
