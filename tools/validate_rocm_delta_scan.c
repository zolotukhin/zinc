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
// case with fast_reduce on. Part 2 times the scans over one 4,096-token chunk
// at the 9B's and the 27B's layouts, with ssm_delta_net_dpp (Qwen4's scan,
// another summation order) for scale.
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
enum { SIDES = 3, GUARD = 256, HIST = 7 };
static const uint32_t SENTINEL = 0x7fc0dead; // a NaN no kernel writes
static const char *side_name[SIDES] = {"reference col_warp", "this tree's col_warp", "this tree's col_regs"};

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
static CudaPipe *col[2], *col_hist[2], *regs, *dpp;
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

static void same_words(CudaBuf *x[SIDES], int sides, size_t words, const char *what, const char *ctxt) {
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

// The kernel side s runs: the reference column scan, this tree's, or this
// tree's register scan; or the history twins (history = 1, sides 0 and 1).
static void dispatch(int s, int history, const Layout *l, CudaBuf **a, const ColPush *pc) {
    const uint32_t grid_col[3] = {l->dt_rank, ceil_div(l->hv, 4), 1}, blk_col[3] = {32, 4, 1};
    const uint32_t grid_regs[3] = {l->dt_rank, 8, 1}, blk_regs[3] = {32, 1, 1};
    CudaCmd *cmd = cuda_begin_command(side_ctx(s));
    if (history) cuda_dispatch(cmd, col_hist[s], grid_col, blk_col, a, 5 + HIST, pc, sizeof *pc, 0);
    else if (s == 2) cuda_dispatch(cmd, regs, grid_regs, blk_regs, a, 5, pc, sizeof *pc, 0);
    else cuda_dispatch(cmd, col[s], grid_col, blk_col, a, 5, pc, sizeof *pc, 0);
    if (!rocm_commit_and_wait_checked(cmd)) fail("scan dispatch");
}

// One case: two calls of T and T2 tokens on the same state, through the
// column scans (history = 0; with the register scan where heads are 128 wide
// and fast_reduce is on) or the history twins (history = 1, T and T2 <= 8).
static void run(const Layout *l, unsigned T, unsigned T2, unsigned fast, int history, int fresh) {
    const unsigned qk_dim = l->hv * l->n_group, d_inner = l->dt_rank * l->hv;
    const unsigned stride = 2u * qk_dim + d_inner;
    const size_t state_words = (size_t)l->dt_rank * l->hv * l->hv;
    const unsigned Tmax = T > T2 ? T : T2;
    const int sides = (!history && fast && l->hv == 128) ? 3 : 2;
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
    char ctxt[192];
    for (int call = 0; call < 2; call++) {
        const unsigned n = call == 0 ? T : T2;
        inputs(l, n, cv, gv, bv);
        const ColPush pc = {l->dt_rank, l->hv, l->hv, l->n_group, n, stride, l->dt_rank, d_inner, fast};
        for (int s = 0; s < sides; s++) {
            CudaCtx *c = side_ctx(s);
            cuda_upload(c, conv[s], cv, (size_t)n * stride * 4);
            cuda_upload(c, gate[s], gv, (size_t)n * l->dt_rank * 4);
            cuda_upload(c, beta[s], bv, (size_t)n * l->dt_rank * 4);
            cuda_upload(c, out[s], sent, out_words * 4);
            CudaBuf *a[5 + HIST] = {conv[s], gate[s], beta[s], state[s], out[s]};
            if (history) for (int j = 0; j < HIST; j++) a[5 + j] = hist[s][j];
            dispatch(s, history, l, a, &pc);
        }
        snprintf(ctxt, sizeof ctxt, "%s dt_rank %u n_group %u hv %u T %u call %d fast_reduce %u%s",
                 history ? "history twins" : "scans", l->dt_rank, l->n_group, l->hv, n, call, fast, fresh ? " fresh state" : "");
        same_words(out, sides, out_words, "output", ctxt);
        same_words(state, sides, state_words + GUARD, "state", ctxt);
        if (history)
            for (int j = 0; j < HIST; j++) {
                CudaBuf *h2[SIDES] = {hist[0][j], hist[1][j], NULL};
                same_words(h2, 2, state_words + GUARD, "history row", ctxt);
            }
        g_calls++;
        if (sides == 3) g_regs_calls++;
    }
    g_cases++;
    for (int s = 0; s < sides; s++) {
        cuda_free_buffer(conv[s]); cuda_free_buffer(gate[s]); cuda_free_buffer(beta[s]); cuda_free_buffer(state[s]); cuda_free_buffer(out[s]);
        for (int j = 0; j < HIST; j++) if (hist[s][j]) cuda_free_buffer(hist[s][j]);
    }
    free(st); free(sent); free(cv); free(gv); free(bv);
}

// Time one 4,096-token chunk: the reference column scan, this tree's column
// and register scans, and ssm_delta_net_dpp (this tree) for scale.
static void timing(const char *name, const Layout *l) {
    enum { T = 4096, CALLS = 4, ROUNDS = 5, KINDS = 4 };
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
    double best[KINDS] = {1e30, 1e30, 1e30, 1e30};
    static const char *kind_name[KINDS] = {"reference col_warp", "this tree's col_warp", "col_regs", "ssm_delta_net_dpp"};
    const uint32_t grid_col[3] = {l->dt_rank, ceil_div(l->hv, 4), 1}, blk_col[3] = {32, 4, 1};
    const uint32_t grid_regs[3] = {l->dt_rank, 8, 1}, blk_regs[3] = {32, 1, 1};
    for (int round = 0; round < ROUNDS; round++)
        for (int kk = 0; kk < KINDS; kk++) {
            const int k = (round & 1) ? KINDS - 1 - kk : kk, s = k == 0 ? 0 : 1;
            CudaPipe *p = k == 0 ? col[0] : k == 1 ? col[1] : k == 2 ? regs : dpp;
            CudaBuf *a[] = {conv[s], gate[s], beta[s], state[s], out[s]};
            cuda_upload(ctx[s], state[s], st, state_words * 4);
            const double t0 = now_us();
            CudaCmd *cmd = cuda_begin_command(ctx[s]);
            for (int i = 0; i < CALLS; i++)
                cuda_dispatch(cmd, p, k >= 2 ? grid_regs : grid_col, k >= 2 ? blk_regs : blk_col, a, 5, &pc, sizeof pc, 0);
            if (!rocm_commit_and_wait_checked(cmd)) fail("timed scan");
            const double us = (now_us() - t0) / CALLS;
            if (round > 0 && us < best[k]) best[k] = us;
        }
    printf("  %s (dt_rank %u), one %u-token chunk, best of %d:", name, l->dt_rank, T, ROUNDS - 1);
    for (int k = 0; k < KINDS; k++) printf(" %s %.0f us%s", kind_name[k], best[k], k + 1 < KINDS ? "," : "\n");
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
        !(col_hist[0] = cuda_create_pipeline(ctx[0], original, "ssm_delta_net_col_warp_history", NULL, 0)))
        fail("compile the reference");
    if (!(col[1] = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_col_warp", NULL, 0)) ||
        !(col_hist[1] = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_col_warp_history", NULL, 0)) ||
        !(regs = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_col_regs", NULL, 0)) ||
        !(dpp = cuda_create_pipeline(ctx[1], current, "ssm_delta_net_dpp", NULL, 0)))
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
            for (unsigned fast = 0; fast < 2; fast++) run(l, T, T / 2 + 1, fast, 0, (ti + fast) % 3 == 0);
        }
        for (unsigned T = 1; T <= 8; T++)
            for (unsigned fast = 0; fast < 2; fast++) run(l, T, 9 - T, fast, 1, T == 1);
        printf("  dt_rank %u n_group %u hv %u: %u cases so far match\n", l->dt_rank, l->n_group, l->hv, g_cases);
    }
    printf("PASS: %u cases, %u calls (%u with col_regs): outputs, state and history rows word for word, guards untouched\n", g_cases,
           g_calls, g_regs_calls);

    printf("Part 2: timing\n");
    const Layout l9 = {32, 16, 128}, l27 = {48, 16, 128};
    timing("Qwen 3.5 9B", &l9);
    timing("Qwen 3.6 / 3.8 27B", &l27);
    return 0;
}
