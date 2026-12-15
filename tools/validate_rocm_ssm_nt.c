// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-ssm-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_ssm_nt.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-ssm-nt
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-ssm-nt /tmp/zinc-ssm-reference.cu
//
// ssm_decode_fused_nt is ssm_decode_fused writing the recurrent state with
// non-temporal stores. First, the reference source's ssm_decode_fused and
// this tree's ssm_decode_fused and ssm_decode_fused_nt run on the same
// inputs, three steps a case so the conv ring and the state carry. After
// every step the output, the conv ring and the state, each with a guard
// region after it, must match word for word. The cases cover Qwen4's shape
// and two small ones, F32 and F16 conv kernels, A and dt bias, every
// gated-norm flag with and without the prefetch (d_conv 4), and 1 to 8
// tokens. Then it times Qwen4 decode's SSM layer with each kernel: the SSM
// step between a 22 MB Q8_0 input projection and an 8.9 MB output
// projection, followed by the routed and shared experts' gate/up (the
// warming kernel) and down, over 30 layers, each with its own state, its own
// weights and its experts in one buffer, so nothing stays in the GPU's
// last-level cache from one layer to the next as in a pass.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset;
    unsigned dt_rank, d_inner, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok;
} FusedPush;
enum { D = 128, TOK_MAX = 8, GUARD = 1024, SIDES = 3 };
static const char *side_name[SIDES] = {"reference ssm_decode_fused", "ssm_decode_fused", "ssm_decode_fused_nt"};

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
static CudaBuf *buffer(CudaCtx *ctx, const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(ctx, b, data, bytes);
    return b;
}
static CudaBuf *alias(CudaBuf *base, size_t offset, size_t bytes) {
    CudaBuf *b = cuda_alias_buffer(base, offset, bytes);
    if (!b) fail("alias");
    return b;
}
static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float uni(void) { return (float)(rnd() & 0xffffff) / 16777216.0f; }
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static void fill(float *x, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) x[i] = scale * normal();
}
// An F16 value with the given sign and a binary exponent from lo to hi.
static uint16_t half(unsigned sign, int lo, int hi) {
    const unsigned e = (unsigned)(15 + lo + (int)(rnd() % (unsigned)(hi - lo + 1)));
    return (uint16_t)((sign << 15) | (e << 10) | (rnd() & 0x3ffu));
}
static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

typedef struct { unsigned n_group, d_conv; } Shape;
typedef struct {
    unsigned conv_channels, dt_rank, d_inner, conv_len, state_len;
} Dims;
static Dims dims(Shape s) {
    Dims d;
    d.dt_rank = 2 * s.n_group; // a block steps heads g and g + n_group
    d.d_inner = d.dt_rank * D;
    d.conv_channels = d.d_inner + 2 * s.n_group * D;
    d.conv_len = (s.d_conv - 1) * d.conv_channels;
    d.state_len = d.dt_rank * D * D;
    return d;
}

// One layer's SSM weights, the same on every side.
typedef struct {
    void *kernel, *dt, *a;
    float *norm;
    size_t kernel_bytes, ab_bytes;
} Weights;
static Weights make_weights(Shape s, Dims d, int kernel_f16, int ab_f16) {
    Weights w;
    const size_t nk = (size_t)d.conv_channels * s.d_conv;
    w.kernel_bytes = nk * (kernel_f16 ? 2 : 4);
    w.kernel = host(w.kernel_bytes);
    for (size_t i = 0; i < nk; i++) {
        if (kernel_f16) ((uint16_t *)w.kernel)[i] = half(rnd() & 1, -4, 0);
        else ((float *)w.kernel)[i] = 0.5f * normal();
    }
    w.ab_bytes = (size_t)d.dt_rank * (ab_f16 ? 2 : 4);
    w.dt = host(w.ab_bytes);
    w.a = host(w.ab_bytes);
    for (unsigned h = 0; h < d.dt_rank; h++) {
        if (ab_f16) {
            ((uint16_t *)w.dt)[h] = half(rnd() & 1, -3, 0);
            ((uint16_t *)w.a)[h] = half(1, -2, 1); // negative, so the decay is below 1
        } else {
            ((float *)w.dt)[h] = 0.5f * normal();
            ((float *)w.a)[h] = -(0.2f + 2.0f * (float)rnd() / 4294967296.0f);
        }
    }
    w.norm = host((size_t)d.d_inner * 4);
    for (unsigned i = 0; i < d.d_inner; i++) w.norm[i] = 1.0f + 0.1f * normal();
    return w;
}
static void free_weights(Weights *w) { free(w->kernel); free(w->dt); free(w->a); free(w->norm); }

// One side's device copy of a case: the conv ring and the state each have
// GUARD words after them that no launch may write.
typedef struct {
    CudaBuf *kernel, *dt, *a, *norm, *conv, *state, *qkv, *alpha, *beta, *z, *out;
} Dev;
static Dev upload(CudaCtx *ctx, Dims d, const Weights *w, const float *conv, const float *state, unsigned n_tok) {
    Dev v;
    v.kernel = buffer(ctx, w->kernel, w->kernel_bytes);
    v.dt = buffer(ctx, w->dt, w->ab_bytes);
    v.a = buffer(ctx, w->a, w->ab_bytes);
    v.norm = buffer(ctx, w->norm, (size_t)d.d_inner * 4);
    v.conv = buffer(ctx, conv, ((size_t)d.conv_len + GUARD) * 4);
    v.state = buffer(ctx, state, ((size_t)d.state_len + GUARD) * 4);
    v.qkv = buffer(ctx, NULL, (size_t)n_tok * d.conv_channels * 4);
    v.alpha = buffer(ctx, NULL, (size_t)n_tok * d.dt_rank * 4);
    v.beta = buffer(ctx, NULL, (size_t)n_tok * d.dt_rank * 4);
    v.z = buffer(ctx, NULL, (size_t)n_tok * d.d_inner * 4);
    v.out = buffer(ctx, NULL, (size_t)n_tok * d.d_inner * 4);
    return v;
}
static void release(Dev *v) {
    CudaBuf *all[] = {v->kernel, v->dt, v->a, v->norm, v->conv, v->state, v->qkv, v->alpha, v->beta, v->z, v->out};
    for (unsigned i = 0; i < sizeof all / sizeof all[0]; i++) cuda_free_buffer(all[i]);
}
static void dispatch_ssm(CudaCmd *cmd, CudaPipe *pipe, Dev *v, unsigned n_group, const FusedPush *p) {
    const uint32_t grid[3] = {n_group, 1, 1}, blk[3] = {512, 1, 1};
    CudaBuf *a[] = {v->qkv, v->kernel, v->conv, v->dt, v->alpha, v->beta, v->a, v->state, v->z, v->norm, v->out};
    cuda_dispatch(cmd, pipe, grid, blk, a, 11, p, sizeof *p, 0);
}

static CudaCtx *ctx[SIDES];
static CudaPipe *pipe_of[SIDES];
static unsigned g_cases, g_steps;

static void same(CudaBuf **x, size_t words, const char *what, unsigned step, const float *guard_from) {
    uint32_t *w[SIDES];
    for (int s = 0; s < SIDES; s++) {
        w[s] = host(words * 4);
        cuda_download(ctx[s], x[s], w[s], words * 4);
    }
    for (int s = 1; s < SIDES; s++)
        for (size_t i = 0; i < words; i++)
            if (w[0][i] != w[s][i]) {
                fprintf(stderr, "FAIL: %s differs at word %zu, step %u: %s %08x, %s %08x\n", what, i, step,
                        side_name[0], w[0][i], side_name[s], w[s][i]);
                exit(1);
            }
    for (size_t i = 0; i < words - (guard_from ? GUARD : 0); i++)
        if (!isfinite(((float *)w[0])[i])) {
            fprintf(stderr, "FAIL: %s word %zu is not finite at step %u; the inputs should keep it finite\n", what, i, step);
            exit(1);
        }
    if (guard_from && memcmp(w[0] + (words - GUARD), guard_from, (size_t)GUARD * 4)) {
        fprintf(stderr, "FAIL: %s guard region written at step %u\n", what, step);
        exit(1);
    }
    for (int s = 0; s < SIDES; s++) free(w[s]);
}

static void check(Shape sh, int kernel_f16, int ab_f16, unsigned gn, unsigned n_tok) {
    const Dims d = dims(sh);
    Weights w = make_weights(sh, d, kernel_f16, ab_f16);
    const size_t conv_words = (size_t)d.conv_len + GUARD, state_words = (size_t)d.state_len + GUARD;
    float *conv = host(conv_words * 4), *state = host(state_words * 4);
    fill(conv, conv_words, 1.0f);
    fill(state, state_words, 0.05f);
    Dev v[SIDES];
    for (int s = 0; s < SIDES; s++) v[s] = upload(ctx[s], d, &w, conv, state, n_tok);
    FusedPush p = {d.conv_channels, sh.d_conv, (unsigned)kernel_f16, (gn + n_tok) % (sh.d_conv - 1), d.dt_rank, d.d_inner, D,
                   sh.n_group, (unsigned)ab_f16, (unsigned)ab_f16, gn, n_tok};
    float *qkv = host((size_t)n_tok * d.conv_channels * 4), *alpha = host((size_t)n_tok * d.dt_rank * 4);
    float *beta = host((size_t)n_tok * d.dt_rank * 4), *z = host((size_t)n_tok * d.d_inner * 4);
    for (unsigned step = 0; step < 3; step++) {
        fill(qkv, (size_t)n_tok * d.conv_channels, 1.0f);
        fill(alpha, (size_t)n_tok * d.dt_rank, 1.0f);
        fill(beta, (size_t)n_tok * d.dt_rank, 1.0f);
        fill(z, (size_t)n_tok * d.d_inner, 1.0f);
        for (int s = 0; s < SIDES; s++) {
            cuda_upload(ctx[s], v[s].qkv, qkv, (size_t)n_tok * d.conv_channels * 4);
            cuda_upload(ctx[s], v[s].alpha, alpha, (size_t)n_tok * d.dt_rank * 4);
            cuda_upload(ctx[s], v[s].beta, beta, (size_t)n_tok * d.dt_rank * 4);
            cuda_upload(ctx[s], v[s].z, z, (size_t)n_tok * d.d_inner * 4);
            CudaCmd *cmd = cuda_begin_command(ctx[s]);
            dispatch_ssm(cmd, pipe_of[s], &v[s], sh.n_group, &p);
            cuda_commit_and_wait(cmd);
            if (*cuda_last_error()) fail(side_name[s]);
        }
        CudaBuf *out[SIDES] = {v[0].out, v[1].out, v[2].out}, *cv[SIDES] = {v[0].conv, v[1].conv, v[2].conv},
                *st[SIDES] = {v[0].state, v[1].state, v[2].state};
        same(out, (size_t)n_tok * d.d_inner, "output", step, NULL);
        same(cv, conv_words, "conv ring", step, conv + d.conv_len);
        same(st, state_words, "state", step, state + d.state_len);
        p.state_offset = (p.state_offset + n_tok) % (sh.d_conv - 1);
        g_steps++;
    }
    for (int s = 0; s < SIDES; s++) release(&v[s]);
    free(qkv); free(alpha); free(beta); free(z); free(conv); free(state);
    free_weights(&w);
    g_cases++;
}

// ---- Timing: Qwen4 decode's SSM layer, with each SSM kernel. ----
typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned M, K, slice_a, slice_b, n_used, sh_rows; } WavePush;
typedef struct { WavePush p; unsigned slice_down; } WarmPush;
enum { HID = 2048, EF = 512, NE = 256, NU = 8, IN_M = 10240, OUT_K = 4096, LAYERS = 30, ROUTES = 64 };
static const size_t SLICE = (size_t)EF * (HID / 256) * 144; // a routed expert's gate, up or down: 576 KiB
static const size_t SH = (size_t)EF * (HID / 32) * 34;      // the shared expert's gate, up or down

static uint16_t half_scale(void) {
    const uint32_t p = rnd() % 32;
    if (p == 0) return 0;
    return 0x1800 + rnd() % 0x1000;
}
static void fill_q4k(uint8_t *a, size_t sblocks) {
    for (size_t i = 0; i < sblocks; i++) {
        uint8_t *b = a + i * 144;
        const uint16_t dd = half_scale(), m = half_scale();
        b[0] = dd & 0xff; b[1] = dd >> 8; b[2] = m & 0xff; b[3] = m >> 8;
        for (int j = 4; j < 144; j++) b[j] = (uint8_t)rnd();
    }
}
static void fill_q8(uint8_t *a, size_t blocks) {
    for (size_t i = 0; i < blocks; i++) {
        uint8_t *b = a + i * 34;
        const uint16_t h = half_scale();
        b[0] = h & 0xff; b[1] = h >> 8;
        for (int j = 0; j < 32; j++) b[2 + j] = (uint8_t)rnd();
    }
}

typedef struct {
    CudaBuf *in_w, *out_w, *gate, *up, *down, *sh_gate, *sh_up, *sh_down;
    Dev ssm;
} Layer;
static CudaPipe *p_dw, *p_gu, *p_down;
static CudaBuf *b_x, *b_inproj, *b_ssm_out_k, *b_hidden, *b_gi, *b_act, *b_gs, *b_route[ROUTES];

static void layer(CudaCmd *cmd, Layer *L, CudaPipe *ssm, const FusedPush *fp, unsigned n_group, CudaBuf *route) {
    {   // input projection: 22 MB of Q8_0
        const DmmvPush pc = {IN_M, HID, 0, 0, 0, 0};
        const uint32_t gr[3] = {IN_M, 1, 1}, bl[3] = {64, 1, 1};
        CudaBuf *bb[3] = {L->in_w, b_x, b_inproj};
        cuda_dispatch(cmd, p_dw, gr, bl, bb, 3, &pc, sizeof pc, 0);
    }
    dispatch_ssm(cmd, ssm, &L->ssm, n_group, fp);
    {   // output projection, accumulated into the hidden state
        const DmmvPush pc = {HID, OUT_K, 0, 0, 0, 1};
        const uint32_t gr[3] = {HID, 1, 1}, bl[3] = {64, 1, 1};
        CudaBuf *bb[3] = {L->out_w, b_ssm_out_k, b_hidden};
        cuda_dispatch(cmd, p_dw, gr, bl, bb, 3, &pc, sizeof pc, 0);
    }
    {   // routed and shared experts' gate/up, warming the down slices
        const WarmPush wp = {{EF, HID, (unsigned)SLICE, (unsigned)SLICE, NU, EF}, (unsigned)SLICE};
        const uint32_t gr[3] = {(NU * EF + EF + 2 + 7) / 8, 1, 1}, bl[3] = {256, 1, 1};
        CudaBuf *bb[10] = {L->gate, L->up, b_x, b_act, route, L->sh_gate, L->sh_up, b_gi, b_gs, L->down};
        cuda_dispatch(cmd, p_gu, gr, bl, bb, 10, &wp, sizeof wp, 0);
    }
    {   // their down projections, summed into the hidden state
        const WavePush pc = {HID, EF, (unsigned)SLICE, 0, NU, 1};
        const uint32_t gr[3] = {HID / 8, 1, 1}, bl[3] = {256, 1, 1};
        CudaBuf *bb[6] = {L->down, b_act, b_hidden, route, L->sh_down, b_gs};
        cuda_dispatch(cmd, p_down, gr, bl, bb, 6, &pc, sizeof pc, 0);
    }
}

static void timing(char *cur_src) {
    CudaCtx *c = ctx[1];
    if (!(p_dw = cuda_create_pipeline(c, cur_src, "dmmv_q8_0_dw", NULL, 0)) ||
        !(p_gu = cuda_create_pipeline(c, cur_src, "dmmv_q4k_experts_gu_wave_warm", NULL, 0)) ||
        !(p_down = cuda_create_pipeline(c, cur_src, "dmmv_q4k_experts_down_wave", NULL, 0)))
        fail("compile the layer's other kernels");
    const Shape q4 = {16, 4};
    const Dims d = dims(q4);
    Weights w = make_weights(q4, d, 0, 0);
    const size_t in_bytes = (size_t)IN_M * (HID / 32) * 34, out_bytes = (size_t)HID * (OUT_K / 32) * 34, tensor = SLICE * NE;
    uint8_t *hq = host(in_bytes), *hk = host(tensor), *hs = host(SH);
    fill_q8(hq, in_bytes / 34); fill_q4k(hk, tensor / 144); fill_q8(hs, SH / 34);
    CudaBuf *arena = buffer(c, NULL, tensor * 3 * LAYERS);
    float *conv = host(((size_t)d.conv_len + GUARD) * 4), *state = host(((size_t)d.state_len + GUARD) * 4);
    fill(conv, (size_t)d.conv_len + GUARD, 1.0f);
    fill(state, (size_t)d.state_len + GUARD, 0.05f);
    Layer *L = host(sizeof(Layer) * LAYERS);
    for (unsigned l = 0; l < LAYERS; l++) {
        L[l].in_w = buffer(c, hq, in_bytes);
        L[l].out_w = buffer(c, hq, out_bytes);
        L[l].gate = alias(arena, tensor * (3 * l), tensor);
        L[l].up = alias(arena, tensor * (3 * l + 1), tensor);
        L[l].down = alias(arena, tensor * (3 * l + 2), tensor);
        cuda_upload(c, L[l].gate, hk, tensor); cuda_upload(c, L[l].up, hk, tensor); cuda_upload(c, L[l].down, hk, tensor);
        L[l].sh_gate = buffer(c, hs, SH); L[l].sh_up = buffer(c, hs, SH); L[l].sh_down = buffer(c, hs, SH);
        L[l].ssm = upload(c, d, &w, conv, state, 1);
    }
    float *x = host((size_t)OUT_K * 4);
    for (unsigned i = 0; i < OUT_K; i++) x[i] = (uni() - 0.5f) * 0.5f;
    b_x = buffer(c, x, (size_t)HID * 4);
    b_gi = buffer(c, x, (size_t)HID * 4);
    b_ssm_out_k = buffer(c, x, (size_t)OUT_K * 4);
    b_inproj = buffer(c, NULL, (size_t)IN_M * 4);
    b_hidden = buffer(c, x, (size_t)HID * 4);
    b_act = buffer(c, NULL, ((size_t)(NU + 1) * EF + 64) * 4);
    b_gs = buffer(c, NULL, 4);
    for (unsigned l = 0; l < LAYERS; l++) {
        float *in = host((size_t)d.conv_channels * 4);
        fill(in, d.conv_channels, 1.0f);
        cuda_upload(c, L[l].ssm.qkv, in, (size_t)d.conv_channels * 4);
        cuda_upload(c, L[l].ssm.alpha, in, (size_t)d.dt_rank * 4);
        cuda_upload(c, L[l].ssm.beta, in, (size_t)d.dt_rank * 4);
        cuda_upload(c, L[l].ssm.z, in, (size_t)d.d_inner * 4);
        free(in);
    }
    for (unsigned r = 0; r < ROUTES; r++) {
        uint32_t rt[2 * NU];
        for (unsigned e = 0; e < NU; e++) {
            uint32_t id;
            int dup;
            do { id = rnd() % NE; dup = 0; for (unsigned k = 0; k < e; k++) dup |= rt[k] == id; } while (dup);
            rt[e] = id;
            const float wt = 0.01f + 0.3f * uni();
            memcpy(&rt[NU + e], &wt, 4);
        }
        b_route[r] = buffer(c, rt, sizeof rt);
    }
    const FusedPush fp = {d.conv_channels, q4.d_conv, 0, 0, d.dt_rank, d.d_inner, D, q4.n_group, 0, 0, 7, 1};
    CudaPipe *ssm[2] = {pipe_of[1], pipe_of[2]};
    enum { CALLS = 480, ROUNDS = 6 };
    double layer_best[2] = {1e30, 1e30}, ssm_best[2] = {1e30, 1e30};
    for (int round = 0; round < ROUNDS; round++)
        for (int k = 0; k < 2; k++) {
            const int v = (round & 1) ? 1 - k : k; // A B, then B A
            double t0 = now_us();
            CudaCmd *cmd = cuda_begin_command(c);
            for (unsigned i = 0; i < CALLS; i++)
                layer(cmd, &L[i % LAYERS], ssm[v], &fp, q4.n_group, b_route[(i / LAYERS * 7 + i) % ROUTES]);
            cuda_commit_and_wait(cmd);
            double per = (now_us() - t0) / CALLS;
            if (round > 0 && per < layer_best[v]) layer_best[v] = per;
            t0 = now_us();
            cmd = cuda_begin_command(c);
            for (unsigned i = 0; i < CALLS; i++) dispatch_ssm(cmd, ssm[v], &L[i % LAYERS].ssm, q4.n_group, &fp);
            cuda_commit_and_wait(cmd);
            per = (now_us() - t0) / CALLS;
            if (round > 0 && per < ssm_best[v]) ssm_best[v] = per;
        }
    if (*cuda_last_error()) fail("timed launch");
    printf("\nQwen4 decode SSM layer (22 MB input projection, SSM step, 8.9 MB output projection, experts' gate/up and down),\n"
           "microseconds per layer over %u layers, best of %d A B B A rounds:\n", LAYERS, ROUNDS - 1);
    printf("  layer with ssm_decode_fused %.2f -> with ssm_decode_fused_nt %.2f  (%+.2f us, %+.1f%%)\n", layer_best[0], layer_best[1],
           layer_best[1] - layer_best[0], 100.0 * (layer_best[1] - layer_best[0]) / layer_best[0]);
    printf("  SSM step alone, back to back:  %.2f -> %.2f\n", ssm_best[0], ssm_best[1]);
    free(hq); free(hk); free(hs); free(conv); free(state); free(x);
    free_weights(&w);
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    char *current = source("src/shaders/cuda/kernels.cu"), *original = source(argv[1]);
    // The shim compiles one module per context: the reference gets its own.
    ctx[0] = cuda_init(0);
    ctx[1] = cuda_init(0);
    if (!ctx[0] || !ctx[1]) fail("GPU init");
    ctx[2] = ctx[1];
    if (!(pipe_of[0] = cuda_create_pipeline(ctx[0], original, "ssm_decode_fused", NULL, 0))) fail("compile the reference");
    if (!(pipe_of[1] = cuda_create_pipeline(ctx[1], current, "ssm_decode_fused", NULL, 0))) fail("compile ssm_decode_fused");
    if (!(pipe_of[2] = cuda_create_pipeline(ctx[2], current, "ssm_decode_fused_nt", NULL, 0))) fail("compile ssm_decode_fused_nt");

    const Shape shapes[] = {{16, 4}, {2, 4}, {4, 3}}; // Qwen4: 32 value heads of 128, 8,192 conv channels
    const unsigned toks[] = {1, 2, 5, 8};
    for (unsigned si = 0; si < sizeof shapes / sizeof shapes[0]; si++)
        for (int kf = 0; kf < 2; kf++)
            for (int af = 0; af < 2; af++)
                for (unsigned gn = 0; gn < (shapes[si].d_conv == 4 ? 8u : 4u); gn++)
                    for (unsigned ti = 0; ti < sizeof toks / sizeof toks[0]; ti++)
                        check(shapes[si], kf, af, gn, toks[ti]);
    printf("PASS: %u cases, %u steps; after every step this tree's ssm_decode_fused and ssm_decode_fused_nt match the reference's "
           "output, conv ring and state word for word, guard regions untouched\n", g_cases, g_steps);
    fflush(stdout);
    timing(current);
    return 0;
}
