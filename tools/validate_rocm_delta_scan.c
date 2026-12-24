// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-scan-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_delta_scan.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-delta-scan
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-delta-scan /tmp/zinc-scan-reference.cu
//
// The Qwen 3.5-3.8 hybrids' prefill delta-net scan on ROCm is the column scan
// (ssm_delta_net_col_warp, fast_reduce on), or where heads are 128 wide its
// register twin ssm_delta_net_col_regs, and the speculative verifier's is the
// column scan's history twin. This runs the reference source's column scan
// and this tree's kernels on the same inputs and compares the outputs and the
// recurrent state word for word, each with a guard region after it: head layouts with
// n_group == dt_rank and n_group < dt_rank, head widths 128, 96 and 64,
// 1 to 4,096 tokens, both reductions (fast_reduce 0 and 1), fresh and carried
// state (two calls a case, the second continuing the first's state), and
// gates of exactly 1, tiny gates and zero inputs. The history twin also
// compares every history row; ssm_delta_net_col_regs runs every 128-wide
// case with fast_reduce on, in single-wave blocks and in the engine's blocks of
// four waves, which each reserve a share of the LDS (deltaNetScan).
// ssm_delta_net_dpp (Qwen4's scan, another summation order) runs the same way
// against the reference source's, and at Qwen4's layout so does
// ssm_delta_net_sgpr, whose rows hold each group's k right after its q; it then
// repeats one chunk 300 times, since a missed hardware wait would show only
// now and then. ssm_conv1d_prepare_par writes both row layouts. Part 2 times
// the scans over one 4,096-token chunk at the 9B's and the 27B's layouts.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    unsigned dt_rank, head_v_dim, d_state, n_group;
    unsigned n_tok, conv_stride_tok, ab_stride_tok, y_stride_tok, fast_reduce;
} ColPush;
enum { SIDES = 4, GUARD = 256, HIST = 7 };
enum { SCANS, HISTORY, DPP }; // what a case runs
static const uint32_t SENTINEL = 0x7fc0dead; // a NaN no kernel writes
static const char *side_names[2][SIDES] = {
    {"reference col_warp", "this tree's col_warp", "col_regs", "col_regs in blocks of 128"},
    {"reference dpp", "this tree's dpp", "dpp in blocks of 128", "sgpr"}};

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
static uint64_t g_rng = 0x2545f4914f6cdd1dull;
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

static CudaCtx *ctx[2];
static CudaPipe *col[2], *col_hist[2], *regs, *dpp[2], *sgpr, *prepare[2];
static CudaCtx *side_ctx(int s) { return ctx[s == 0 ? 0 : 1]; }
static unsigned g_cases, g_calls, g_regs_calls;

typedef struct { unsigned dt_rank, n_group, hv; } Layout;

// The prepared scan's inputs: per token, q and k of each group (unit-norm k,
// q at the 1/sqrt(d) scale), then v of each head; gate in (0, 1], beta in (0, 1).
static void inputs(const Layout *l, unsigned T, float *conv, float *gate, float *beta) {
    const unsigned qk_dim = l->hv * l->n_group, stride = 2u * qk_dim + l->dt_rank * l->hv;
    for (unsigned t = 0; t < T; t++) {
        float *row = conv + (size_t)t * stride;
        for (unsigned g = 0; g < l->n_group; g++)
            for (unsigned which = 0; which < 2; which++) {
                float *x = row + which * qk_dim + g * l->hv, ss = 0.0f;
                const int zero = rnd() % 97 == 0;
                for (unsigned i = 0; i < l->hv; i++) { x[i] = zero ? 0.0f : normal(); ss += x[i] * x[i]; }
                const float r = ss > 0.0f ? 1.0f / sqrtf(ss) : 0.0f;
                for (unsigned i = 0; i < l->hv; i++) x[i] *= which == 0 ? r / sqrtf((float)l->hv) * 11.0f : r;
            }
        for (unsigned i = 0; i < l->dt_rank * l->hv; i++) row[2u * qk_dim + i] = (rnd() % 211 == 0) ? 0.0f : normal();
        for (unsigned h = 0; h < l->dt_rank; h++) {
            const uint32_t p = rnd() % 64;
            gate[(size_t)t * l->dt_rank + h] = p == 0 ? 1.0f : p == 1 ? 1e-3f * uniform() : 0.5f + 0.5f * uniform();
            beta[(size_t)t * l->dt_rank + h] = p == 2 ? 1.0f : uniform();
        }
    }
}

static void same_words(CudaBuf *x[SIDES], int sides, size_t words, const char *what, const char *ctxt, const char **side_name) {
    uint32_t *w[SIDES];
    for (int s = 0; s < sides; s++) {
        w[s] = host(words * 4);
        cuda_download(side_ctx(s), x[s], w[s], words * 4);
    }
    for (int s = 1; s < sides; s++)
        for (size_t i = 0; i < words; i++)
            if (w[0][i] != w[s][i]) {
                float a, b;
                memcpy(&a, &w[0][i], 4); memcpy(&b, &w[s][i], 4);
                fprintf(stderr, "FAIL: %s: %s word %zu differs: %s %08x (%g), %s %08x (%g)\n", ctxt, what, i, side_name[0], w[0][i], a,
                        side_name[s], w[s][i], b);
                exit(1);
            }
    for (int s = 0; s < sides; s++) free(w[s]);
}

// ssm_delta_net_sgpr's layout, and a token's rows as it reads them: each
// group's k right after its q.
static int sgpr_layout(const Layout *l) { return l->dt_rank == 32 && l->n_group == 16 && l->hv == 128; }
static void pair_rows(const Layout *l, unsigned T, const float *conv, float *pairs) {
    const unsigned ng = l->n_group, hv = l->hv, stride = (2u * ng + l->dt_rank) * hv;
    memcpy(pairs, conv, (size_t)T * stride * 4);
    for (unsigned t = 0; t < T; t++)
        for (unsigned g = 0; g < 2u * ng; g++)
            memcpy(pairs + (size_t)t * stride + (2u * (g % ng) + g / ng) * hv, conv + (size_t)t * stride + g * hv, hv * 4);
}

// The LDS a block of 128 reserves, as scanBlockLds in forward_cuda.zig.
static uint32_t block_lds(const Layout *l) {
    const uint32_t share = ceil_div(2 * l->dt_rank, cuda_sm_count(ctx[1])), even = (128u * 1024u / share) & ~1023u;
    return even < 65536u ? even : 65536u;
}

// The kernel side s runs. SCANS: the reference column scan, this tree's, or
// this tree's register scan in one of its two launch shapes. HISTORY: the
// history twins (sides 0 and 1). DPP: the reference's ssm_delta_net_dpp, then
// this tree's in the same two shapes, then ssm_delta_net_sgpr.
static void dispatch(int s, int kind, const Layout *l, CudaBuf **a, const ColPush *pc) {
    const uint32_t grid_col[3] = {l->dt_rank, ceil_div(l->hv, 4), 1}, blk_col[3] = {32, 4, 1};
    const uint32_t grid_one[3] = {l->dt_rank, 8, 1}, blk_one[3] = {32, 1, 1};
    const uint32_t grid_four[3] = {l->dt_rank, 2, 1}, grid_sgpr[3] = {l->dt_rank, 1, 1}, blk_four[3] = {128, 1, 1};
    CudaCmd *cmd = cuda_begin_command(side_ctx(s));
    CudaPipe *p = kind == DPP ? dpp[s == 0 ? 0 : 1] : regs;
    const int four = kind == DPP ? s == 2 : s == 3; // four waves a block, or one
    if (kind == HISTORY) cuda_dispatch(cmd, col_hist[s], grid_col, blk_col, a, 5 + HIST, pc, sizeof *pc, 0);
    else if (kind == SCANS && s < 2) cuda_dispatch(cmd, col[s], grid_col, blk_col, a, 5, pc, sizeof *pc, 0);
    else if (kind == DPP && s == 3) cuda_dispatch(cmd, sgpr, grid_sgpr, blk_four, a, 5, pc, sizeof *pc, 0);
    else if (four) cuda_dispatch(cmd, p, grid_four, blk_four, a, 5, pc, sizeof *pc, block_lds(l));
    else cuda_dispatch(cmd, p, grid_one, blk_one, a, 5, pc, sizeof *pc, 0);
    if (!rocm_commit_and_wait_checked(cmd)) fail("scan dispatch");
}

// One case: two calls of T and T2 tokens on the same state, through the
// column scans (SCANS; with the register scan where heads are 128 wide and
// fast_reduce is on), the history twins (HISTORY, T and T2 <= 8) or
// ssm_delta_net_dpp (DPP, heads 128 wide; with ssm_delta_net_sgpr at its
// layout).
static void run(const Layout *l, unsigned T, unsigned T2, unsigned fast, int kind, int fresh) {
    const int history = kind == HISTORY;
    const char **side_name = side_names[kind == DPP];
    const unsigned qk_dim = l->hv * l->n_group, d_inner = l->dt_rank * l->hv;
    const unsigned stride = 2u * qk_dim + d_inner;
    const size_t state_words = (size_t)l->dt_rank * l->hv * l->hv;
    const unsigned Tmax = T > T2 ? T : T2;
    const int sides = kind == DPP ? 3 + sgpr_layout(l) : (!history && fast && l->hv == 128) ? 4 : 2;
    float *st = host((state_words + GUARD) * 4);
    for (size_t i = 0; i < state_words; i++) st[i] = fresh ? 0.0f : 0.3f * normal();
    for (size_t i = state_words; i < state_words + GUARD; i++) memcpy(&st[i], &SENTINEL, 4);
    const size_t out_words = (size_t)Tmax * d_inner + GUARD;
    const size_t sent_words = out_words > state_words + GUARD ? out_words : state_words + GUARD;
    uint32_t *sent = host(sent_words * 4);
    for (size_t i = 0; i < sent_words; i++) sent[i] = SENTINEL;

    CudaBuf *conv[SIDES], *gate[SIDES], *beta[SIDES], *state[SIDES], *out[SIDES], *hist[SIDES][HIST];
    for (int s = 0; s < sides; s++) {
        CudaCtx *c = side_ctx(s);
        conv[s] = buffer(c, NULL, (size_t)Tmax * stride * 4);
        gate[s] = buffer(c, NULL, (size_t)Tmax * l->dt_rank * 4);
        beta[s] = buffer(c, NULL, (size_t)Tmax * l->dt_rank * 4);
        state[s] = buffer(c, st, (state_words + GUARD) * 4);
        out[s] = buffer(c, NULL, out_words * 4);
        for (int j = 0; j < HIST; j++) hist[s][j] = history ? buffer(c, sent, (state_words + GUARD) * 4) : NULL;
    }
    float *cv = host((size_t)Tmax * stride * 4), *gv = host((size_t)Tmax * l->dt_rank * 4), *bv = host((size_t)Tmax * l->dt_rank * 4);
    float *pv = host((size_t)Tmax * stride * 4);
    char ctxt[192];
    for (int call = 0; call < 2; call++) {
        const unsigned n = call == 0 ? T : T2;
        inputs(l, n, cv, gv, bv);
        pair_rows(l, n, cv, pv);
        const ColPush pc = {l->dt_rank, l->hv, l->hv, l->n_group, n, stride, l->dt_rank, d_inner, fast};
        for (int s = 0; s < sides; s++) {
            CudaCtx *c = side_ctx(s);
            cuda_upload(c, conv[s], kind == DPP && s == 3 ? pv : cv, (size_t)n * stride * 4);
            cuda_upload(c, gate[s], gv, (size_t)n * l->dt_rank * 4);
            cuda_upload(c, beta[s], bv, (size_t)n * l->dt_rank * 4);
            cuda_upload(c, out[s], sent, out_words * 4);
            CudaBuf *a[5 + HIST] = {conv[s], gate[s], beta[s], state[s], out[s]};
            if (history) for (int j = 0; j < HIST; j++) a[5 + j] = hist[s][j];
            dispatch(s, kind, l, a, &pc);
        }
        snprintf(ctxt, sizeof ctxt, "%s dt_rank %u n_group %u hv %u T %u call %d fast_reduce %u%s",
                 history ? "history twins" : kind == DPP ? "dpp" : "scans", l->dt_rank, l->n_group, l->hv, n, call, fast, fresh ? " fresh state" : "");
        same_words(out, sides, out_words, "output", ctxt, side_name);
        same_words(state, sides, state_words + GUARD, "state", ctxt, side_name);
        if (history)
            for (int j = 0; j < HIST; j++) {
                CudaBuf *h2[SIDES] = {hist[0][j], hist[1][j]};
                same_words(h2, 2, state_words + GUARD, "history row", ctxt, side_name);
            }
        g_calls++;
        if (sides > 2) g_regs_calls++;
    }
    g_cases++;
    for (int s = 0; s < sides; s++) {
        cuda_free_buffer(conv[s]); cuda_free_buffer(gate[s]); cuda_free_buffer(beta[s]); cuda_free_buffer(state[s]); cuda_free_buffer(out[s]);
        for (int j = 0; j < HIST; j++) if (hist[s][j]) cuda_free_buffer(hist[s][j]);
    }
    free(st); free(sent); free(cv); free(gv); free(bv); free(pv);
}

// ssm_delta_net_sgpr many times over: one chunk from one state, each launch's
// output and state against ssm_delta_net_dpp's.
static void repeat(unsigned T, unsigned times) {
    const Layout l = {32, 16, 128};
    const unsigned d_inner = l.dt_rank * l.hv, stride = 2u * l.hv * l.n_group + d_inner;
    const size_t state_words = (size_t)l.dt_rank * l.hv * l.hv, out_words = (size_t)T * d_inner;
    float *cv = host((size_t)T * stride * 4), *pv = host((size_t)T * stride * 4), *gv = host((size_t)T * l.dt_rank * 4), *bv = host((size_t)T * l.dt_rank * 4), *st = host(state_words * 4);
    inputs(&l, T, cv, gv, bv);
    pair_rows(&l, T, cv, pv);
    for (size_t i = 0; i < state_words; i++) st[i] = 0.3f * normal();
    const ColPush pc = {l.dt_rank, l.hv, l.hv, l.n_group, T, stride, l.dt_rank, d_inner, 0};
    CudaBuf *conv = buffer(ctx[1], cv, (size_t)T * stride * 4), *pairs = buffer(ctx[1], pv, (size_t)T * stride * 4), *gate = buffer(ctx[1], gv, (size_t)T * l.dt_rank * 4), *beta = buffer(ctx[1], bv, (size_t)T * l.dt_rank * 4);
    CudaBuf *state = buffer(ctx[1], st, state_words * 4), *out = buffer(ctx[1], NULL, out_words * 4);
    uint32_t *want = host((out_words + state_words) * 4), *got = host((out_words + state_words) * 4);
    for (unsigned i = 0; i <= times; i++) {
        uint32_t *w = i == 0 ? want : got;
        CudaBuf *a[5] = {i == 0 ? conv : pairs, gate, beta, state, out};
        cuda_upload(ctx[1], state, st, state_words * 4);
        dispatch(i == 0 ? 2 : 3, DPP, &l, a, &pc);
        cuda_download(ctx[1], out, w, out_words * 4);
        cuda_download(ctx[1], state, w + out_words, state_words * 4);
        for (size_t j = 0; i > 0 && j < out_words + state_words; j++)
            if (want[j] != got[j]) {
                fprintf(stderr, "FAIL: sgpr launch %u of one %u-token chunk: word %zu is %08x, dpp's %08x\n", i, T, j, got[j], want[j]);
                exit(1);
            }
    }
    printf("  one %u-token chunk %u times over: output and state are ssm_delta_net_dpp's each time\n", T, times);
    cuda_free_buffer(conv); cuda_free_buffer(pairs); cuda_free_buffer(gate); cuda_free_buffer(beta); cuda_free_buffer(state); cuda_free_buffer(out);
    free(cv); free(pv); free(gv); free(bv); free(st); free(want); free(got);
}

typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, n_tok, state_offset;
    unsigned dt_rank, d_state, n_group, ssm_a_is_f16, dt_bias_is_f16, qk_pairs;
} PreparePush;

// The launch that prepares the scan's rows: the reference's, and this tree's
// with both row layouts. A reference from before qk_pairs takes only the
// fields it knows: HIP copies as many bytes as the kernel declares.
static void prepare_rows(const Layout *l, unsigned T, unsigned offset) {
    const unsigned C = (2u * l->n_group + l->dt_rank) * l->hv;
    const size_t words = (size_t)T * C, ab = (size_t)T * l->dt_rank;
    float *in = host(words * 4), *kern = host((size_t)C * 4 * 4), *ring = host((size_t)C * 3 * 4), *bias = host(l->dt_rank * 4), *sa = host(l->dt_rank * 4), *ga = host(ab * 4), *be = host(ab * 4);
    for (size_t i = 0; i < words; i++) in[i] = normal();
    for (size_t i = 0; i < (size_t)C * 4; i++) kern[i] = 0.5f * normal();
    for (size_t i = 0; i < (size_t)C * 3; i++) ring[i] = normal();
    for (unsigned h = 0; h < l->dt_rank; h++) { bias[h] = normal(); sa[h] = -uniform(); }
    for (size_t i = 0; i < ab; i++) { ga[i] = normal(); be[i] = normal(); }
    uint32_t *w[3], *x[3], *y[3];
    for (int s = 0; s < 3; s++) {
        CudaCtx *c = side_ctx(s);
        CudaBuf *a[8] = {buffer(c, in, words * 4), buffer(c, kern, (size_t)C * 4 * 4), buffer(c, ring, (size_t)C * 3 * 4), buffer(c, NULL, words * 4),
                         buffer(c, bias, l->dt_rank * 4), buffer(c, ga, ab * 4), buffer(c, be, ab * 4), buffer(c, sa, l->dt_rank * 4)};
        const PreparePush pc = {C, 4, 0, T, offset, l->dt_rank, l->hv, l->n_group, 0, 0, s == 2};
        const uint32_t grid[3] = {C / 128, ceil_div(T, 8), 1}, blk[3] = {128, 1, 1};
        CudaCmd *cmd = cuda_begin_command(c);
        cuda_dispatch(cmd, prepare[s == 0 ? 0 : 1], grid, blk, a, 8, &pc, sizeof pc, 0);
        if (!rocm_commit_and_wait_checked(cmd)) fail("prepare dispatch");
        w[s] = host(words * 4); x[s] = host(ab * 4); y[s] = host(ab * 4);
        cuda_download(c, a[3], w[s], words * 4); cuda_download(c, a[5], x[s], ab * 4); cuda_download(c, a[6], y[s], ab * 4);
        for (int i = 0; i < 8; i++) cuda_free_buffer(a[i]);
    }
    uint32_t *paired = host(words * 4);
    pair_rows(l, T, (const float *)w[0], (float *)paired);
    for (int s = 1; s < 3; s++)
        if (memcmp(s == 1 ? w[0] : paired, w[s], words * 4) || memcmp(x[0], x[s], ab * 4) || memcmp(y[0], y[s], ab * 4)) {
            fprintf(stderr, "FAIL: ssm_conv1d_prepare_par, dt_rank %u, T %u, %s\n", l->dt_rank, T, s == 1 ? "q rows then k rows" : "k after q");
            exit(1);
        }
    for (int s = 0; s < 3; s++) { free(w[s]); free(x[s]); free(y[s]); }
    free(paired); free(in); free(kern); free(ring); free(bias); free(sa); free(ga); free(be);
}

// Time one 4,096-token chunk: the reference column scan, this tree's column
// scan, and both register scans in single-wave blocks and in the engine's
// blocks of 128 threads.
static void timing(const char *name, const Layout *l) {
    enum { T = 4096, CALLS = 4, ROUNDS = 5, KINDS = 7 };
    const unsigned qk_dim = l->hv * l->n_group, d_inner = l->dt_rank * l->hv, stride = 2u * qk_dim + d_inner;
    const size_t state_words = (size_t)l->dt_rank * l->hv * l->hv;
    float *cv = host((size_t)T * stride * 4), *gv = host((size_t)T * l->dt_rank * 4), *bv = host((size_t)T * l->dt_rank * 4);
    inputs(l, T, cv, gv, bv);
    float *st = host(state_words * 4);
    for (size_t i = 0; i < state_words; i++) st[i] = 0.3f * normal();
    CudaBuf *conv[2], *gate[2], *beta[2], *state[2], *out[2];
    for (int s = 0; s < 2; s++) {
        conv[s] = buffer(ctx[s], cv, (size_t)T * stride * 4);
        gate[s] = buffer(ctx[s], gv, (size_t)T * l->dt_rank * 4);
        beta[s] = buffer(ctx[s], bv, (size_t)T * l->dt_rank * 4);
        state[s] = buffer(ctx[s], st, state_words * 4);
        out[s] = buffer(ctx[s], NULL, (size_t)T * d_inner * 4);
    }
    const ColPush pc = {l->dt_rank, l->hv, l->hv, l->n_group, T, stride, l->dt_rank, d_inner, 1};
    const int kinds = sgpr_layout(l) ? KINDS : KINDS - 1;
    double best[KINDS] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
    static const char *kind_name[KINDS] = {"reference col_warp", "this tree's col_warp", "col_regs", "col_regs in blocks of 128", "dpp", "dpp in blocks of 128", "sgpr"};
    const uint32_t grid_col[3] = {l->dt_rank, ceil_div(l->hv, 4), 1}, blk_col[3] = {32, 4, 1};
    const uint32_t grid_one[3] = {l->dt_rank, 8, 1}, blk_one[3] = {32, 1, 1}, grid_four[3] = {l->dt_rank, 2, 1}, grid_sgpr[3] = {l->dt_rank, 1, 1}, blk_four[3] = {128, 1, 1};
    for (int round = 0; round < ROUNDS; round++)
        for (int kk = 0; kk < kinds; kk++) {
            const int k = (round & 1) ? kinds - 1 - kk : kk, s = k == 0 ? 0 : 1;
            CudaPipe *p = k < 2 ? col[k] : k < 4 ? regs : k < 6 ? dpp[1] : sgpr;
            const int four = k == 3 || k == 5;
            CudaBuf *a[] = {conv[s], gate[s], beta[s], state[s], out[s]};
            cuda_upload(ctx[s], state[s], st, state_words * 4);
            const double t0 = now_us();
            CudaCmd *cmd = cuda_begin_command(ctx[s]);
            for (int i = 0; i < CALLS; i++)
                cuda_dispatch(cmd, p, k < 2 ? grid_col : k == 6 ? grid_sgpr : four ? grid_four : grid_one, k < 2 ? blk_col : four || k == 6 ? blk_four : blk_one, a, 5, &pc, sizeof pc, four ? block_lds(l) : 0);
            if (!rocm_commit_and_wait_checked(cmd)) fail("timed scan");
            const double us = (now_us() - t0) / CALLS;
            if (round > 0 && us < best[k]) best[k] = us;
        }
    printf("  %s (dt_rank %u), one %u-token chunk, best of %d:", name, l->dt_rank, T, ROUNDS - 1);
    for (int k = 0; k < kinds; k++) printf(" %s %.0f us%s", kind_name[k], best[k], k + 1 < kinds ? "," : "\n");
    for (int s = 0; s < 2; s++) {
        cuda_free_buffer(conv[s]); cuda_free_buffer(gate[s]); cuda_free_buffer(beta[s]); cuda_free_buffer(state[s]); cuda_free_buffer(out[s]);
    }
    free(cv); free(gv); free(bv); free(st);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    // The shim compiles one module per context: the reference gets its own.
    ctx[0] = cuda_init(0);
    ctx[1] = cuda_init(0);
    if (!ctx[0] || !ctx[1]) fail("GPU init");
    if (!(col[0] = cuda_create_pipeline(ctx[0], original, "ssm_delta_net_col_warp", NULL, 0)) ||
        !(col_hist[0] = cuda_create_pipeline(ctx[0], original, "ssm_delta_net_col_warp_history", NULL, 0)) ||
        !(prepare[0] = cuda_create_pipeline(ctx[0], original, "ssm_conv1d_prepare_par", NULL, 0)) ||
        !(dpp[0] = cuda_create_pipeline(ctx[0], original, "ssm_delta_net_dpp", NULL, 0)))
        fail("compile the reference");
    if (!(col[1] = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_col_warp", NULL, 0)) ||
        !(col_hist[1] = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_col_warp_history", NULL, 0)) ||
        !(regs = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_col_regs", NULL, 0)) ||
        !(sgpr = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_sgpr", NULL, 0)) ||
        !(prepare[1] = cuda_create_pipeline(ctx[1], current, "ssm_conv1d_prepare_par", NULL, 0)) ||
        !(dpp[1] = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_dpp", NULL, 0)))
        fail("compile this tree");

    printf("Part 1: the reference column scan against this tree's column and register scans, word for word\n");
    // Qwen 3.5 9B / Qwen4 (32 heads, 16 groups), Qwen 3.6 / 3.8 27B (48, 16),
    // n_group == dt_rank, a wider model (64, 16), and narrower heads.
    const Layout layouts[] = {{32, 16, 128}, {48, 16, 128}, {16, 16, 128}, {64, 16, 128}, {12, 4, 96}, {8, 8, 64}};
    const unsigned toks[] = {1, 2, 3, 31, 32, 33, 100, 257, 1000, 4096};
    for (unsigned li = 0; li < sizeof layouts / sizeof layouts[0]; li++) {
        const Layout *l = &layouts[li];
        for (unsigned ti = 0; ti < sizeof toks / sizeof toks[0]; ti++) {
            const unsigned T = toks[ti];
            if (T == 4096 && li >= 2) continue;
            for (unsigned fast = 0; fast < 2; fast++) run(l, T, T / 2 + 1, fast, SCANS, (ti + fast) % 3 == 0);
            if (l->hv == 128) run(l, T, T / 2 + 1, 0, DPP, ti % 3 == 0);
        }
        for (unsigned T = 1; T <= 8; T++)
            for (unsigned fast = 0; fast < 2; fast++) run(l, T, 9 - T, fast, HISTORY, T == 1);
        printf("  dt_rank %u n_group %u hv %u: %u cases so far match\n", l->dt_rank, l->n_group, l->hv, g_cases);
    }
    for (unsigned T = 1; T <= 64; T++) run(&layouts[0], T, 65 - T, 0, DPP, T % 5 == 0);
    for (unsigned li = 0; li < 4; li++)
        for (unsigned ti = 0; ti < 8; ti++) prepare_rows(&layouts[li], toks[ti] + 1, ti % 3);
    printf("  the prepared rows in both layouts: 32 cases match\n");
    repeat(1000, 300);
    printf("PASS: %u cases, %u calls (%u with a register scan): outputs, state and history rows word for word, guards untouched\n", g_cases,
           g_calls, g_regs_calls);

    printf("Part 2: timing\n");
    const Layout l9 = {32, 16, 128}, l27 = {48, 16, 128};
    timing("Qwen 3.5 9B", &l9);
    timing("Qwen 3.6 / 3.8 27B", &l27);
    return 0;
}
