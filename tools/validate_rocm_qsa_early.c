// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_qsa_early.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-qsa-early
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-qsa-early [reps]
//
// Qwen4's sparse-attention indexer for a decode token or a 2..4-row verify,
// launched beside the layer's Q, K and V projections (qwen4_cuda.zig's
// qsaDispatchEarly, the qwen4_qsa_early_* kernels), against the launches in
// order that it stands for (qsaDispatch). Both run behind a launch that
// writes the attention's input, as the engine's mixer does, on the same random
// weights and keys at Qwen4 35B-A3B's shapes. Every word must match: the
// projected and normalized keys and queries, the whole ring of raw keys, the
// pooled keys, the scores, the key lists with their guards, and the Q, K and V
// projections. The positions cover contexts before the indexer selects, the
// first token that does, passes that straddle it, a wrap of the raw keys'
// ring, and up to 1,048,576 tokens. One set of keys has 700 different blocks
// only, so that many scores tie at the threshold.
//
// A long context's selection starts from guesses at multiples of the least
// threshold that the layer's last pass left, so each case runs from eight of
// those: none, its own, others from 0.5 to 2.5 times as high, and two at which
// every block or none reaches the guesses; those two and the first end in the
// full selection.
//
// Then it times a layer's launches from the input's to the end of its
// projections and indexer, in order and early, over four sets of weights and
// keys in turn, so that they come from memory as in a decode step.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { DmmvPush a, b; } PairPush;
typedef struct { unsigned K, rows[4], types[4]; } MultiPush;
typedef struct { MultiPush p; unsigned target; } MultiWaitPush;
typedef struct { unsigned dim, base, T, g0, kpool, rope_half; float eps; unsigned ring, shift; } KeyPush;
typedef struct { unsigned dim, base, rope_half; float eps; } QPush;
typedef struct { QPush q; KeyPush key; unsigned heads; } QStorePush;
typedef struct { unsigned t0, base, heads, stride, kpool, n_top; float scale; } ScorePush;
typedef struct { unsigned t0, base, heads, stride, kpool, n_top; float scale; unsigned rows; } ScoreLanesPush;
typedef struct { unsigned t0, base, kpool, n_top, stride, words, with_list, list_stride; } SelectPush;
typedef struct { unsigned K, rows[3], select; SelectPush sel; } QkvSelectPush;
typedef struct { unsigned t0, base, kpool, n_top, words, list_stride, slice_words, ws_stride, stride, pass; } SplitPush;
typedef struct { unsigned rows_k, rows_q, T, target; } EarlyProjPush;
typedef struct { KeyPush key; unsigned heads, target; } EarlyNormPush;
typedef struct { ScoreLanesPush p; unsigned target, words, layer; } EarlyScorePush;
typedef struct { SelectPush p; unsigned target, layer; } EarlyPickPush;

enum { NE = 2048, DIM = 128, HEADS = 4, KPOOL = 4, N_TOP = 512, RING = 65536, TMAX = 4, SETS = 4 };
enum { BLOCKS = 262144, WORDS = BLOCKS / 32, LIST_STRIDE = 1 + N_TOP * KPOOL + KPOOL - 1, FIRST = (N_TOP + 1) * KPOOL - 1 };
enum { QROWS = 8192, KROWS = 512, SPLIT_MIN = 16384, SCORE_GROUPS = 96, PICK_MAX = 4096 };    // qwen4_cuda.zig
enum { CAND_BITS = 256, LEVELS = 8, CAND_WORDS = CAND_BITS + TMAX * WORDS * 4 };            // kernels.cu, qwen4_cuda.zig
enum { WS_STATE = 5120, WS_HEAD = 5124, WS_STRIDE = (WS_HEAD + WORDS + 63) / 64 * 64 };  // kernels.cu

static CudaCtx *ctx;
static const char *src;
static unsigned g_checks;

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static char *source(const char *name) {
    FILE *f = fopen(name, "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open source");
    const long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("source size");
    char *s = malloc((size_t)n + 1);
    if (!s || fread(s, 1, (size_t)n, f) != (size_t)n) fail("read source");
    fclose(f);
    s[n] = 0;
    return s;
}
static void *host(size_t bytes) {
    void *p = malloc(bytes);
    if (!p) fail("host allocation");
    return p;
}
static CudaBuf *buffer(const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(ctx, b, data, bytes);
    return b;
}
static CudaPipe *pipe(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) {
        fprintf(stderr, "compile %s\n", name);
        fail("kernel");
    }
    return p;
}
static CudaPipe *pipef(const char *fmt, unsigned b) {
    char name[96];
    snprintf(name, sizeof name, fmt, b);
    return pipe(name);
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float rf(float s) { return (float)((int)(rnd() % 20001u) - 10000) * 1e-4f * s; }
static uint32_t bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}
// A normal F16 (or 0) for |f| in [2^-14, 65504).
static uint16_t half_of(float f) {
    const uint32_t u = bits(f), e = (u >> 23) & 0xffu;
    return e < 113u ? (uint16_t)(u >> 16 & 0x8000u) : (uint16_t)((u >> 16 & 0x8000u) | (e - 112u) << 10 | (u >> 13 & 0x3ffu));
}
static CudaBuf *floats(size_t n, float s, float at) {
    float *h = host(n * 4);
    for (size_t i = 0; i < n; i++) h[i] = at + rf(s);
    CudaBuf *b = buffer(h, n * 4);
    free(h);
    return b;
}
static CudaBuf *halves(size_t n, float s, int bf16) {
    uint16_t *h = host(n * 2);
    for (size_t i = 0; i < n; i++) {
        const float f = rf(s);
        h[i] = bf16 ? (uint16_t)(bits(f) >> 16) : half_of(f);
    }
    CudaBuf *b = buffer(h, n * 2);
    free(h);
    return b;
}
static CudaBuf *q8_weights(size_t rows) {
    const size_t blocks = rows * NE / 32;
    unsigned char *v = host(blocks * 34);
    for (size_t b = 0; b < blocks; b++) {
        const uint16_t h = half_of(2e-4f + (float)(rnd() % 1000u) * 1e-6f);
        v[b * 34] = (unsigned char)(h & 0xff);
        v[b * 34 + 1] = (unsigned char)(h >> 8);
        for (int i = 2; i < 34; i++) v[b * 34 + i] = (unsigned char)rnd();
    }
    CudaBuf *buf = buffer(v, blocks * 34);
    free(v);
    return buf;
}

// Kernels: [T] ones are for T = 2..4 rows, T = 1 has its own.
static CudaPipe *p_in[TMAX + 1], *p_multi[TMAX + 1], *p_multi_wait[TMAX + 1], *p_btok[TMAX + 1];
static CudaPipe *p_bf16, *p_pair, *p_q_store, *p_store, *p_pool, *p_q, *p_score, *p_lanes, *p_select, *p_hist, *p_mask, *p_qkv_select;
static CudaPipe *e_proj, *e_norm, *e_score, *e_pick;
// Weights and keys of SETS layers, the shared scratch, and the outputs.
static CudaBuf *w_in, *xin, *w_q[SETS], *w_kk[SETS], *w_v[SETS], *w_ik[SETS], *w_iq[SETS], *raw[SETS], *pooled[SETS];
static CudaBuf *q_norm, *k_norm, *inv_freq, *x, *k, *q, *scores, *mask, *list, *ws, *cand, *yq, *yk, *yv, *chain;
static uint16_t *h_raw, *h_pooled, *h_ties;  // h_ties: the last set's pooled keys
static uint32_t g_total;  // ForwardCuda.chain_total
static uint32_t g_shift;  // what the tokens' rotary positions are ahead of their places

static void launch(CudaCmd *cmd, CudaPipe *p, unsigned gx, unsigned gy, unsigned bx, CudaBuf **bufs, unsigned n, const void *push, size_t size, int early) {
    const uint32_t grid[3] = {gx, gy, 1}, blk[3] = {bx, 1, 1};
    if (early) rocm_dispatch_unordered(cmd, p, grid, blk, bufs, n, push, size, 0);
    else cuda_dispatch(cmd, p, grid, blk, bufs, n, push, size, 0);
}
#define LAUNCH(cmd, p, gx, gy, bx, push, early, ...)                                                  \
    do {                                                                                              \
        CudaBuf *a_[] = {__VA_ARGS__};                                                                \
        launch(cmd, p, gx, gy, bx, a_, sizeof a_ / sizeof a_[0], &(push), sizeof(push), early);       \
    } while (0)
static unsigned ceil_div(unsigned a, unsigned b) { return (a + b - 1) / b; }
static uint32_t count(unsigned blocks) { return g_total += blocks; }

// The attention's input, T (at least 2) rows of x: its blocks count themselves done.
static uint32_t input(CudaCmd *cmd, unsigned T) {
    if (T < 2) T = 2;
    const MultiWaitPush p = {{NE, {NE, 0, 0, 0}, {0, 0, 0, 0}}, g_total};
    LAUNCH(cmd, p_in[T], NE / 4, 1, 64, p, 0, w_in, w_in, w_in, w_in, xin, x, x, x, x, chain);
    return count(NE / 4);
}
static MultiPush qkv_push(int keys_only) { return (MultiPush){NE, {keys_only ? 0 : QROWS, KROWS, KROWS, 0}, {0, 0, 0, 0}}; }
// The Q, K and V projections beside the launches before them, once `target` blocks are done.
static void qkv(CudaCmd *cmd, unsigned s, unsigned T, int keys_only, uint32_t target) {
    const MultiWaitPush p = {qkv_push(keys_only), target};
    const unsigned rows = p.p.rows[0] + p.p.rows[1] + p.p.rows[2];
    LAUNCH(cmd, p_multi_wait[T], T == 1 ? rows : rows / 4, 1, 64, p, 1, w_q[s], w_kk[s], w_v[s], w_v[s], x, yq, yk, yv, yv, chain);
}

static SelectPush select_push(unsigned t0, unsigned base) { return (SelectPush){t0, base, KPOOL, N_TOP, BLOCKS, WORDS, 1, LIST_STRIDE}; }
// Qsa.splitSlices.
static SplitPush split_push(unsigned t0, unsigned base, unsigned blocks, unsigned *slices) {
    const unsigned words = ceil_div(blocks, 32);
    unsigned want = ceil_div(blocks, 2048);
    want = want < 1 ? 1 : want > 32 ? 32 : want;
    const unsigned slice_words = ceil_div(words, want);
    *slices = ceil_div(words, slice_words);
    return (SplitPush){t0, base, KPOOL, N_TOP, WORDS, LIST_STRIDE, slice_words, WS_STRIDE, BLOCKS, 0};
}

// qsaDispatch's launches in order. With `merge`, one token's selection is left
// to its Q, K and V launch (qkvSelectDispatch), as decode runs it in order.
static void indexer(CudaCmd *cmd, unsigned s, unsigned T, unsigned base, int keys_only, int split, int merge) {
    const KeyPush kp = {DIM, base, T, base / KPOOL, KPOOL, 32, 1e-6f, RING, g_shift};
    const QPush qp = {DIM, base + g_shift, 32, 1e-6f};
    const DmmvPush mk = {DIM, NE, 0, 0, 0, 0}, mq = {HEADS * DIM, NE, 0, 0, 0, 0};
    const unsigned done = (base + T) / KPOOL - kp.g0;
    const int selects = !keys_only && base + T > FIRST;
    if (T == 1 && selects) {
        const PairPush pp = {mk, mq};
        LAUNCH(cmd, p_pair, DIM + HEADS * DIM, 1, 256, pp, 0, w_ik[s], w_iq[s], x, k, q);
        const QStorePush qs = {qp, kp, HEADS};
        LAUNCH(cmd, p_q_store, HEADS + 1, 1, DIM, qs, 0, q, q_norm, inv_freq, k, raw[s]);
        if (done) LAUNCH(cmd, p_pool, done, 1, DIM, kp, 0, raw[s], pooled[s], k_norm, inv_freq);
    } else {
        LAUNCH(cmd, T == 1 ? p_bf16 : p_btok[T], DIM, 1, 256, mk, 0, w_ik[s], x, k);
        LAUNCH(cmd, p_store, T, 1, DIM, kp, 0, k, raw[s]);
        if (done) LAUNCH(cmd, p_pool, done, 1, DIM, kp, 0, raw[s], pooled[s], k_norm, inv_freq);
        if (!selects) return;
        LAUNCH(cmd, T == 1 ? p_bf16 : p_btok[T], HEADS * DIM, 1, 256, mq, 0, w_iq[s], x, q);
        LAUNCH(cmd, p_q, HEADS, T, DIM, qp, 0, q, q_norm, inv_freq);
    }
    const unsigned t0 = base >= FIRST ? 0 : FIRST - base, rows = T - t0, blocks = (base + T) / KPOOL;
    const float scale = 1.0f / sqrtf(DIM);
    if (rows >= 2 && blocks >= 2048 && rows * blocks >= 7168) {
        const ScoreLanesPush sp = {t0, base, HEADS, BLOCKS, KPOOL, N_TOP, scale, rows};
        LAUNCH(cmd, p_lanes, ceil_div(blocks, 256), blocks >= 32768 ? ceil_div(rows, 2) : rows, 256, sp, 0, q, pooled[s], scores);
    } else {
        const ScorePush sp = {t0, base, HEADS, BLOCKS, KPOOL, N_TOP, scale};
        LAUNCH(cmd, p_score, ceil_div(blocks, 32), rows, 256, sp, 0, q, pooled[s], scores);
    }
    if (split) {
        unsigned slices;
        SplitPush p = split_push(t0, base, blocks, &slices);
        for (; p.pass < 3; p.pass++) LAUNCH(cmd, p_hist, slices, rows, 256, p, 0, scores, ws);
        LAUNCH(cmd, p_mask, slices, rows, 256, p, 0, scores, mask, list, ws);
    } else if (!merge) {
        const SelectPush p = select_push(t0, base);
        LAUNCH(cmd, p_select, rows, 1, 256, p, 0, scores, mask, list);
    }
}

// qsaDispatchEarly's launches; `target` is the input's, s the layer.
static void early(CudaCmd *cmd, unsigned s, unsigned T, unsigned base, int keys_only, uint32_t target) {
    const int selects = !keys_only && base + T > FIRST;
    const unsigned heads = selects ? HEADS : 0, g0 = base / KPOOL;
    const EarlyProjPush pp = {DIM, heads * DIM, T, target};
    const unsigned proj = (pp.rows_k + pp.rows_q) / 4;
    LAUNCH(cmd, e_proj, proj, 1, 256, pp, 1, w_ik[s], w_iq[s], x, k, q, chain);
    const EarlyNormPush np = {{DIM, base, T, g0, KPOOL, 32, 1e-6f, RING, g_shift}, heads, count(proj)};
    const unsigned norm = (heads + 1) * T + (base + T) / KPOOL - g0;
    LAUNCH(cmd, e_norm, norm, 1, DIM, np, 1, q, q_norm, inv_freq, k, raw[s], pooled[s], k_norm, chain);
    const uint32_t done = count(norm);
    if (!selects) return;
    const unsigned t0 = base >= FIRST ? 0 : FIRST - base, rows = T - t0, blocks = (base + T) / KPOOL;
    const unsigned all = ceil_div(blocks, 256), groups = all < SCORE_GROUPS ? all : SCORE_GROUPS;
    const EarlyScorePush sp = {{t0, base, HEADS, BLOCKS, KPOOL, N_TOP, 1.0f / sqrtf(DIM), rows}, done, blocks > PICK_MAX ? WORDS : 0, s};
    LAUNCH(cmd, e_score, groups, 1, 256, sp, 1, q, pooled[s], scores, cand, chain);
    const EarlyPickPush ep = {select_push(t0, base), count(groups), s};
    LAUNCH(cmd, e_pick, rows, 1, 256, ep, 1, scores, cand, list, chain);
}

static void wait_done(CudaCmd *cmd) {
    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
}
static uint32_t chain_word(unsigned i) {
    uint32_t c[64];
    cuda_download(ctx, chain, c, sizeof c);
    return c[i];
}

// One case's outputs. A score row is compared up to the row's last block. The
// early launches write no masks.
enum { OUTS = 10 };
typedef struct { uint32_t *w[OUTS]; size_t n[OUTS]; } Out;
static const char *out_name[OUTS] = {"input", "keys", "queries", "raw keys", "pooled keys", "scores", "key lists", "Q", "K", "V"};
static Out snapshot(unsigned s, unsigned T, unsigned base) {
    CudaBuf *b[OUTS] = {x, k, q, raw[s], pooled[s], scores, list, yq, yk, yv};
    const size_t n[OUTS] = {(size_t)T * NE, TMAX * DIM, TMAX * HEADS * DIM, RING * DIM / 2, BLOCKS * DIM / 2, (size_t)TMAX * BLOCKS,
                            TMAX * LIST_STRIDE, TMAX * QROWS, TMAX * KROWS, TMAX * KROWS};
    Out o;
    for (int i = 0; i < OUTS; i++) {
        o.n[i] = n[i];
        o.w[i] = host(n[i] * 4);
        cuda_download(ctx, b[i], o.w[i], n[i] * 4);
    }
    const unsigned t0 = base >= FIRST ? 0 : FIRST - base;
    for (unsigned r = 0; r < TMAX; r++) {
        const unsigned nv = r + t0 < T ? (base + t0 + r + 1) / KPOOL : 0;
        for (unsigned g = nv; g < BLOCKS; g++) o.w[5][(size_t)r * BLOCKS + g] = 0;
    }
    return o;
}
static void reset(unsigned s) {
    static uint32_t *guard;
    const size_t most = (size_t)TMAX * BLOCKS * 4;
    if (!guard) {
        guard = host(most);
        for (size_t i = 0; i < most / 4; i++) guard[i] = 0xA5A5A5A5u;
    }
    cuda_upload(ctx, raw[s], h_raw, (size_t)RING * DIM * 2);
    cuda_upload(ctx, pooled[s], s == SETS - 1 ? h_ties : h_pooled, (size_t)BLOCKS * DIM * 2);
    CudaBuf *b[] = {k, q, scores, mask, list, yq, yk, yv};
    const size_t n[] = {TMAX * DIM, TMAX * HEADS * DIM, (size_t)TMAX * BLOCKS, TMAX * WORDS, TMAX * LIST_STRIDE, TMAX * QROWS, TMAX * KROWS, TMAX * KROWS};
    for (int i = 0; i < 8; i++) cuda_upload(ctx, b[i], guard, n[i] * 4);
}

// How many cases ended in the quick selection, from every block or from those
// that reach a guess (by the guess, the highest first), and in the full one
// after too many or too few did.
static unsigned g_all, g_marked[LEVELS], g_many, g_few;
static void tally(unsigned T, unsigned base) {
    static uint32_t c[CAND_WORDS];
    cuda_download(ctx, cand, c, sizeof c);
    const unsigned t0 = base >= FIRST ? 0 : FIRST - base;
    for (unsigned r = 0; r + t0 < T; r++) {
        const unsigned nv = (base + t0 + r + 1) / KPOOL;
        unsigned reach[LEVELS + 1] = {0}; // by the number of guesses a block reaches
        for (unsigned g = 0; g < nv; g++) {
            const uint32_t *w = c + CAND_BITS + ((size_t)r * WORDS + g / 32) * 4;
            unsigned level = 0;
            for (unsigned i = 0; i < 4; i++) level |= (w[i] >> (g % 32) & 1u) << i;
            if (nv > PICK_MAX && level > LEVELS) fail("a block's number of guesses");
            if (nv > PICK_MAX) reach[level]++;
        }
        unsigned n = 0, k = 0;
        for (; k < LEVELS; k++)
            if ((n += reach[LEVELS - k]) >= N_TOP) break;
        if (nv <= PICK_MAX) g_all++;
        else if (n > PICK_MAX) g_many++;
        else if (n < N_TOP) g_few++;
        else g_marked[k]++;
    }
}
static void check(unsigned s, unsigned T, unsigned base, int keys_only, int split) {
    g_shift = g_checks % 2 ? 0u - base / (2 + g_checks % 5) : 0;
    float *in = host((size_t)TMAX * NE * 4);
    for (size_t i = 0; i < (size_t)TMAX * NE; i++) in[i] = rf(3.0f);
    cuda_upload(ctx, xin, in, (size_t)TMAX * NE * 4);
    free(in);
    const int selects = !keys_only && base + T > FIRST;
    // e = 0: in order; the others: early, from another least threshold each.
    static const float share[] = {0, 0, 1.0f, 0.5f, 0.7f, 1.4f, 1.9f, 2.5f, 1e-30f, 1e30f};
    const int runs = !selects || (base + T) / KPOOL <= PICK_MAX ? 2 : (int)(sizeof share / sizeof share[0]);
    float last[4] = {0, 0, 0, 0};
    Out o[2];
    for (int e = 0; e < runs; e++) {
        reset(s);
        if (e) {
            float t[4];
            for (int r = 0; r < 4; r++) t[r] = e == 1 ? 0.0f : last[r] * share[e];
            uint32_t *c = host(CAND_WORDS * 4);
            memset(c, 0xA5, CAND_WORDS * 4);
            memcpy(c + 4 * s, t, sizeof t);
            cuda_upload(ctx, cand, c, CAND_WORDS * 4);
            free(c);
        }
        CudaCmd *cmd = cuda_begin_command(ctx);
        const uint32_t target = input(cmd, T);
        if (e) {
            early(cmd, s, T, base, keys_only, target);
            qkv(cmd, s, T, keys_only, target);
        } else {
            const MultiPush mp = qkv_push(keys_only);
            const unsigned rows = mp.rows[0] + mp.rows[1] + mp.rows[2];
            indexer(cmd, s, T, base, keys_only, split, 0);
            LAUNCH(cmd, p_multi[T], T == 1 ? rows : rows / 4, 1, 64, mp, 0, w_q[s], w_kk[s], w_v[s], w_v[s], x, yq, yk, yv, yv);
        }
        wait_done(cmd);
        if (chain_word(2)) fail("a launch gave up waiting");
        if (chain_word(0) != g_total) fail("the blocks counted are not the host's total");
        o[e != 0] = snapshot(s, T, base);
        if (!e) continue;
        if (selects) {
            static uint32_t c[CAND_WORDS];
            cuda_download(ctx, cand, c, sizeof c);
            memcpy(last, c + 4 * s, sizeof last);
            tally(T, base);
        }
        int bad = 0;
        for (int i = 0; i < OUTS; i++) {
            size_t d = 0, at = 0;
            for (size_t j = 0; j < o[0].n[i]; j++)
                if (o[0].w[i][j] != o[1].w[i][j] && !d++) at = j;
            if (d) fprintf(stderr, "T=%u base=%u keys_only=%d set=%u guess %d: %s differ in %zu words, first %zu (%08x, early %08x)\n", T, base, keys_only, s, e,
                           out_name[i], d, at, o[0].w[i][at], o[1].w[i][at]);
            bad |= d != 0;
            free(o[1].w[i]);
        }
        if (bad) fail("early launches against the launches in order");
        g_checks++;
    }
    for (int i = 0; i < OUTS; i++) free(o[0].w[i]);
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
// Microseconds a layer's input, projections and indexer take: mode 0 the
// input and the projections alone, 1 the engine's launches in order, 2 early.
static double timed(unsigned T, unsigned base, int mode) {
    const int split = (base + T) / KPOOL >= SPLIT_MIN;
    double best = 1e30;
    for (int round = 0; round < 4; round++) {
        const unsigned layers = 160;
        const double t0 = now_us();
        CudaCmd *cmd = cuda_begin_command(ctx);
        for (unsigned l = 0; l < layers; l++) {
            const unsigned s = l % SETS;
            const uint32_t target = input(cmd, T);
            if (mode == 2) early(cmd, s, T, base, 0, target);
            if (mode == 1 && T == 1 && base + T > FIRST && !split) {
                const QkvSelectPush p = {NE, {QROWS, KROWS, KROWS}, 1, select_push(0, base)};
                indexer(cmd, s, T, base, 0, 0, 1);
                LAUNCH(cmd, p_qkv_select, 1 + (QROWS + 2 * KROWS) / 4, 1, 256, p, 0, w_q[s], w_kk[s], w_v[s], x, yq, yk, yv, scores, mask, list);
                continue;
            }
            qkv(cmd, s, T, 0, target);
            if (mode == 1) indexer(cmd, s, T, base, 0, split, 0);
        }
        wait_done(cmd);
        const double us = (now_us() - t0) / layers;
        if (round && us < best) best = us;
    }
    return best;
}

int main(int argc, char **argv) {
    const unsigned reps = argc > 1 ? (unsigned)atoi(argv[1]) : 2;
    src = source("src/shaders/cuda/kernels.cu");
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    for (unsigned T = 2; T <= TMAX; T++) {
        p_in[T] = pipef("dmmv_multi4_btok%u_tr_wait_sig", T);
        p_multi[T] = pipef("dmmv_multi4_btok%u_tr", T);
        p_multi_wait[T] = pipef("dmmv_multi4_btok%u_tr_wait", T);
        p_btok[T] = pipef("dmmv_bf16_btok%u_tr", T);
    }
    p_multi[1] = pipe("dmmv_multi4");
    p_multi_wait[1] = pipe("dmmv_multi4_wait");
    p_bf16 = pipe("dmmv_bf16");
    p_pair = pipe("dmmv_bf16_pair");
    p_q_store = pipe("qwen4_qsa_q_store");
    p_store = pipe("qwen4_qsa_store_keys");
    p_pool = pipe("qwen4_qsa_pool");
    p_q = pipe("qwen4_qsa_q");
    p_score = pipe("qwen4_qsa_score");
    p_lanes = pipe("qwen4_qsa_score_lanes");
    p_select = pipe("qwen4_qsa_select");
    p_hist = pipe("qwen4_qsa_select_hist");
    p_mask = pipe("qwen4_qsa_select_mask");
    p_qkv_select = pipe("qwen4_qkv_select");
    e_proj = pipe("qwen4_qsa_early_proj");
    e_norm = pipe("qwen4_qsa_early_norm");
    e_score = pipe("qwen4_qsa_early_score");
    e_pick = pipe("qwen4_qsa_early_pick");

    w_in = q8_weights(NE);
    xin = buffer(NULL, (size_t)TMAX * NE * 4);
    h_raw = host((size_t)RING * DIM * 2);
    for (size_t i = 0; i < (size_t)RING * DIM; i++) h_raw[i] = half_of(rf(4.0f));
    h_pooled = host((size_t)BLOCKS * DIM * 2);
    for (size_t i = 0; i < (size_t)BLOCKS * DIM; i++) h_pooled[i] = half_of(rf(2.0f));
    h_ties = host((size_t)BLOCKS * DIM * 2);
    for (size_t i = 0; i < (size_t)BLOCKS * DIM; i++) h_ties[i] = h_pooled[i % (700 * DIM)];
    for (int s = 0; s < SETS; s++) {
        w_q[s] = q8_weights(QROWS);
        w_kk[s] = q8_weights(KROWS);
        w_v[s] = q8_weights(KROWS);
        w_ik[s] = halves((size_t)DIM * NE, 0.05f, 1);
        w_iq[s] = halves((size_t)HEADS * DIM * NE, 0.05f, 1);
        raw[s] = buffer(h_raw, (size_t)RING * DIM * 2);
        pooled[s] = buffer(s == SETS - 1 ? h_ties : h_pooled, (size_t)BLOCKS * DIM * 2);
    }
    q_norm = floats(HEADS * DIM, 0.2f, 1.0f);
    k_norm = floats(DIM, 0.2f, 1.0f);
    inv_freq = floats(DIM, 0.4f, 0.5f);
    x = buffer(NULL, (size_t)TMAX * NE * 4);
    k = buffer(NULL, TMAX * DIM * 4);
    q = buffer(NULL, TMAX * HEADS * DIM * 4);
    scores = buffer(NULL, (size_t)TMAX * BLOCKS * 4);
    mask = buffer(NULL, TMAX * WORDS * 4);
    list = buffer(NULL, TMAX * LIST_STRIDE * 4);
    yq = buffer(NULL, TMAX * QROWS * 4);
    yk = buffer(NULL, TMAX * KROWS * 4);
    yv = buffer(NULL, TMAX * KROWS * 4);
    {
        uint32_t *zero = calloc(8u * WS_STRIDE, 4);
        if (!zero) fail("host allocation");
        ws = buffer(zero, 8u * WS_STRIDE * 4);
        chain = buffer(zero, 64 * 4);
        cand = buffer(zero, CAND_WORDS * 4);
        free(zero);
    }

    const unsigned bases[] = {0, 5, 1023, 2046, 2047, 2048, 2049, 2050, 2051, 2052, 4095, 7001, 14000, 30002, 65531, 65533, 65535, 100001, 131070, 200003, 239133, 393209, 393212, 524286, 700001, 1048569, 1048572};
    for (unsigned rep = 0; rep < reps; rep++)
        for (unsigned i = 0; i < sizeof bases / sizeof bases[0]; i++)
            for (unsigned T = 1; T <= TMAX; T++)
                for (unsigned s = 0; s < 2; s++) check(s ? SETS - 1 : rnd() % (SETS - 1), T, bases[i], 0, (int)s);
    for (unsigned T = 1; T <= TMAX; T++)
        for (unsigned i = 0; i < sizeof bases / sizeof bases[0]; i += 3) check(rnd() % SETS, T, bases[i], 1, 0);
    printf("PASS: %u cases, the early indexer and projections match the launches in order word for word\n", g_checks);
    printf("rows picked from every block %u, from those that reach a guess", g_all);
    for (int k = 0; k < LEVELS; k++) printf(" %u", g_marked[k]);
    printf("; selected in full after too many %u, too few %u\n", g_many, g_few);

    printf("\nus a layer, input to projections and indexer: projections alone, in order, early\n");
    const unsigned at[] = {1000, 4000, 14000, 30000, 60000, 100000, 200000, 390000, 1000000};
    for (unsigned T = 1; T <= TMAX; T++) {
        if (T == 2) continue;
        for (unsigned i = 0; i < sizeof at / sizeof at[0]; i++) {
            const double a = timed(T, at[i], 0), b = timed(T, at[i], 1), c = timed(T, at[i], 2);
            printf("  %u rows at %6u: %7.1f %7.1f %7.1f  (%+.1f)\n", T, at[i], a, b, c, c - b);
        }
    }
    cuda_destroy(ctx);
    return 0;
}
