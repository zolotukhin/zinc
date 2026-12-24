// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_prefill_twins.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-prefill-twins
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-prefill-twins
// Prefill kernels that do the work of other launches, each run here against
// those launches on the same inputs. The results must be the same bytes:
// - softmax_topk_batched_wave against softmax_topk_batched, on random router
//   logits and on rows built to hit the selection's tie order (equal values,
//   -0 and +0), +inf, and the rows the wave form hands to its serial replica
//   (NaN, -inf, fewer experts than k);
// - moe_combine_shared_batched against moe_weighted_acc_batched followed by
//   sigmoid_scale_acc_batched, also with a_zero (an a of +0 it does not read);
// - ssm_gated_norm_batched_wave against ssm_gated_norm_batched, for every
//   flag combination (per-feature or per-state weights, sigmoid or SiLU
//   gate, F32 or F16 output);
// - ssm_prompt_fused against ssm_conv1d_prepare_par, ssm_conv1d_state_tail,
//   ssm_delta_net_sgpr and ssm_gated_norm_batched_wave: the F16 output, the
//   convolution's history and the recurrent state, over runs of chunks of every
//   length class, each from the state the one before leaves. Also with inputs
//   beyond the range its short SiLU and gate take, and over 200 chunks in a row,
//   since a missed wait would show only now and then;
// - build_expert_order_padded(_16)_scan against the loop forms: the same
//   tile_expert, and in each expert's run the same routes. Within a run the
//   routes land in atomicAdd order on both, so the runs are compared sorted;
// - qwen4_ple_conv_par followed by qwen4_ple_rewind in place against
//   qwen4_ple_conv: the residual streams and the history they leave;
// - qwen4_hc_combine_norm with its values kept in registers (f16_out bit 2)
//   against the form that reads them back: the residual streams, the norm in
//   F32 or F16, and 1/rms;
// - the routed experts' down projection and its combine in parts by output row,
//   each projection beside the combine of the part before, as the engine
//   launches them (moeDownCombineParts), against one launch of each;
// - qwen4_hc_mixer(_q8) against the four launches of a prompt chunk's mixer:
//   qwen4_hc_combine_norm, the down projection as four hipBLAS K-slices,
//   qwen4_hc_lo_f16 and qwen4_hc_up_mix_wmma(_q8). Everything that a later
//   launch reads. The order in which hipBLASLt adds up depends on the number of
//   tokens; the engine finds it at start-up and this looks for it too.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned n_experts, k; } TopkPush;
typedef struct { unsigned n_experts, k, T; } TopkBatchPush;
typedef struct { unsigned N, n_used, src_stride, a_tok_stride, b_tok_stride, routing_stride; } AccPush;
typedef struct { unsigned N, n_used, src_stride, a_tok_stride, b_tok_stride, routing_stride, s_tok_stride, a_zero; } CombinePush;
typedef struct { unsigned d_inner, dt_rank, head_v_dim, d_state, flags, n_tok; } GatedNormPush;
typedef struct { unsigned conv_channels, d_conv, kernel_is_f16, n_tok, state_offset; } ConvPush;
typedef struct { ConvPush conv; unsigned dt_rank, d_state, n_group, ssm_a_is_f16, dt_bias_is_f16, qk_pairs; } PreparePush;
typedef struct { unsigned dt_rank, head_v_dim, d_state, n_group, n_tok, conv_stride_tok, ab_stride_tok, y_stride_tok, fast_reduce; } ScanPush;
typedef struct { unsigned n_tok, state_offset, kernel_is_f16, ssm_a_is_f16, dt_bias_is_f16, norm_per_head, seq; } PromptPush;
typedef struct { unsigned T, n_used, n_experts, routing_stride, max_pos; } OrderPush;
typedef struct { unsigned n, hc, T, kern, dil; float eps; unsigned w_f16; } PlePush;
typedef struct { unsigned n, hc, rank, stride; float eps; unsigned f16_out; } HcPush;

typedef struct { unsigned K, T; } QuantPush;
typedef struct { unsigned M, K, T, base, expert_stride, dst_tok_stride, route_stride; } GroupedPush;
typedef struct { unsigned hc, rank, stride, parts, n_tot, act_off; } LoPush;
typedef struct { unsigned n, T, rank, act_off, x16_mode, x16_lo, acc_zero; } UpMixPush;
typedef struct { unsigned n, T, rank, stride; float eps; unsigned lag, k_shift, x16_mode, x16_lo, acc_zero; } MixerPush;

static CudaCtx *ctx;
static char *src;
static unsigned cases;
static uint32_t rng = 0x70b8e5u;

static uint32_t next(void) {
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}
static float random_value(void) { return (float)(next() & 0xffffff) / 8388608.0f - 1.0f; }
static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
}
static void *allocate(size_t n) {
    void *p = malloc(n);
    if (!p) fail("host allocation");
    return p;
}
static char *source(void) {
    FILE *f = fopen("src/shaders/cuda/kernels.cu", "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open kernel source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("kernel source size");
    char *s = allocate((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read kernel source");
    fclose(f);
    s[n] = 0;
    return s;
}
static CudaBuf *upload(const void *p, size_t n) {
    CudaBuf *b = cuda_create_buffer(ctx, n);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, p, n);
    if (cuda_execution_failed(ctx)) fail("upload");
    return b;
}
static void download(CudaBuf *b, void *p, size_t n) {
    cuda_download(ctx, b, p, n);
    if (cuda_execution_failed(ctx)) fail("download");
}
static CudaPipe *pipeline(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) fail(name);
    return p;
}
static void run(CudaPipe *p, unsigned gx, unsigned gy, unsigned threads, CudaBuf **args, unsigned n, const void *push, size_t push_size) {
    unsigned grid[] = {gx, gy, 1}, block[] = {threads, 1, 1};
    CudaCmd *cmd = cuda_begin_command(ctx);
    if (!cmd) fail("command begin");
    cuda_dispatch(cmd, p, grid, block, args, n, push, push_size, 0);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) fail("kernel launch");
}
static void same_bytes(const char *what, const void *a, const void *b, size_t n) {
    if (!memcmp(a, b, n)) return;
    const uint32_t *x = a, *y = b;
    for (size_t i = 0; i < n / 4; i++)
        if (x[i] != y[i]) {
            fprintf(stderr, "%s: word %zu is %08x, the launches it replaces give %08x\n", what, i, y[i], x[i]);
            break;
        }
    fail(what);
}

// Router logits [T, E] of one kind; row r of kind 2 takes the special case r % 6.
static float logit(unsigned kind, unsigned r, unsigned e, unsigned E, unsigned k) {
    const float v = random_value() * 8.0f;
    if (kind == 0) return v;
    if (kind == 1) { // five levels, so most picks tie; zeros signed at random
        const float level = (float)(next() % 5u) - 2.0f;
        return level == 0.0f && (next() & 1u) ? -0.0f : level;
    }
    switch (r % 6u) {
    case 0: return e % 37u == 5u ? INFINITY : v;                 // +inf, tied with each other
    case 1: return e % 41u == 7u ? NAN : v;                      // NaN: serial replica
    case 2: return e % 29u == 3u ? -INFINITY : v;                // -inf: serial replica
    case 3: return e < k - 1u ? v : -INFINITY;                   // fewer than k pickable
    case 4: return (next() & 1u) ? -0.0f : 0.0f;                 // every value zero
    default: return e == E - 1u ? v : (float)(next() % 3u);      // ties across e % 64 and e / 64
    }
}

static void topk(unsigned E, unsigned k, unsigned T, unsigned kind) {
    static CudaPipe *block, *wave;
    if (!block) {
        block = pipeline("softmax_topk_batched");
        wave = pipeline("softmax_topk_batched_wave");
    }
    const size_t in_bytes = (size_t)T * E * 4, out_bytes = (size_t)T * 2u * k * 4;
    float *logits = allocate(in_bytes);
    for (unsigned r = 0; r < T; r++)
        for (unsigned e = 0; e < E; e++) logits[(size_t)r * E + e] = logit(kind, r, e, E, k);
    uint32_t *a = allocate(out_bytes), *b = allocate(out_bytes);
    memset(a, 0xa5, out_bytes);
    CudaBuf *lb = upload(logits, in_bytes), *oa = upload(a, out_bytes), *ob = upload(a, out_bytes);
    const TopkPush pa = {E, k};
    const TopkBatchPush pb = {E, k, T};
    run(block, T, 1, 64, (CudaBuf *[]){lb, oa}, 2, &pa, sizeof pa);
    run(wave, (T + 7u) / 8u, 1, 256, (CudaBuf *[]){lb, ob}, 2, &pb, sizeof pb);
    download(oa, a, out_bytes);
    download(ob, b, out_bytes);
    char what[96];
    snprintf(what, sizeof what, "softmax_topk_batched_wave E=%u k=%u T=%u kind %u", E, k, T, kind);
    same_bytes(what, a, b, out_bytes);
    printf("PASS %s\n", what);
    cases++;
    cuda_free_buffer(lb); cuda_free_buffer(oa); cuda_free_buffer(ob);
    free(logits); free(a); free(b);
}

// a_zero: the two launches run on an a of +0 (as the Qwen4 up mix leaves
// it) and the fused kernel on an a of noise it must not read.
static void combine(unsigned N, unsigned n_used, unsigned T, unsigned a_zero) {
    static CudaPipe *acc, *gated, *fused;
    if (!acc) {
        acc = pipeline("moe_weighted_acc_batched");
        gated = pipeline("sigmoid_scale_acc_batched");
        fused = pipeline("moe_combine_shared_batched");
    }
    const unsigned rs = 2u * n_used;
    const size_t a_bytes = (size_t)T * N * 4, b_bytes = (size_t)T * n_used * N * 4, r_bytes = (size_t)T * rs * 4;
    float *a = allocate(a_bytes), *b = allocate(b_bytes), *s = allocate(a_bytes), *c = allocate((size_t)T * 4);
    uint32_t *routing = allocate(r_bytes);
    for (size_t i = 0; i < (size_t)T * N; i++) { a[i] = a_zero ? 0.0f : random_value() * 4.0f; s[i] = random_value(); }
    for (size_t i = 0; i < (size_t)T * n_used * N; i++) b[i] = random_value() * 2.0f;
    for (unsigned t = 0; t < T; t++) {
        c[t] = random_value() * 6.0f;
        for (unsigned j = 0; j < n_used; j++) {
            const float w = (float)(next() & 0xffff) / 65536.0f;
            routing[t * rs + j] = next() & 255u;
            memcpy(&routing[t * rs + n_used + j], &w, 4);
        }
    }
    CudaBuf *ha = upload(a, a_bytes), *hb = upload(a, a_bytes), *bb = upload(b, b_bytes), *sb = upload(s, a_bytes);
    if (a_zero) {
        float *noise = allocate(a_bytes);
        for (size_t i = 0; i < (size_t)T * N; i++) noise[i] = random_value() * 1e30f;
        cuda_free_buffer(hb);
        hb = upload(noise, a_bytes);
        free(noise);
    }
    CudaBuf *cb = upload(c, (size_t)T * 4), *rb = upload(routing, r_bytes);
    const AccPush routed = {N, n_used, N, N, n_used * N, rs}, shared = {N, n_used, N, N, N, rs};
    const CombinePush both = {N, n_used, N, N, n_used * N, rs, N, a_zero};
    run(acc, (N + 63u) / 64u, T, 64, (CudaBuf *[]){ha, bb, rb}, 3, &routed, sizeof routed);
    run(gated, (N + 63u) / 64u, T, 64, (CudaBuf *[]){ha, sb, cb}, 3, &shared, sizeof shared);
    run(fused, (N + 255u) / 256u, T, 64, (CudaBuf *[]){hb, bb, rb, sb, cb}, 5, &both, sizeof both);
    float *x = allocate(a_bytes), *y = allocate(a_bytes);
    download(ha, x, a_bytes);
    download(hb, y, a_bytes);
    char what[96];
    snprintf(what, sizeof what, "moe_combine_shared_batched N=%u n_used=%u T=%u a_zero=%u", N, n_used, T, a_zero);
    same_bytes(what, x, y, a_bytes);
    printf("PASS %s\n", what);
    cases++;
    cuda_free_buffer(ha); cuda_free_buffer(hb); cuda_free_buffer(bb); cuda_free_buffer(sb);
    cuda_free_buffer(cb); cuda_free_buffer(rb);
    free(a); free(b); free(s); free(c); free(routing); free(x); free(y);
}

static void gated_norm(unsigned T, unsigned flags) {
    static CudaPipe *block, *wave;
    if (!block) {
        block = pipeline("ssm_gated_norm_batched");
        wave = pipeline("ssm_gated_norm_batched_wave");
    }
    const unsigned dt_rank = 32, hv = 128, d_inner = dt_rank * hv, d_state = 128;
    const size_t n = (size_t)T * d_inner, bytes = n * 4;
    float *o = allocate(bytes), *z = allocate(bytes), *w = allocate((size_t)d_inner * 4);
    for (size_t i = 0; i < n; i++) { o[i] = random_value() * (i % 7u == 0u ? 30.0f : 1.0f); z[i] = random_value() * 5.0f; }
    for (unsigned i = 0; i < d_inner; i++) w[i] = 1.0f + random_value() * 0.5f;
    float *a = allocate(bytes), *b = allocate(bytes);
    memset(a, 0x5a, bytes);
    CudaBuf *ob = upload(o, bytes), *zb = upload(z, bytes), *wb = upload(w, (size_t)d_inner * 4);
    CudaBuf *xa = upload(a, bytes), *xb = upload(a, bytes);
    const GatedNormPush pc = {d_inner, dt_rank, hv, d_state, flags, T};
    run(block, dt_rank, T, hv, (CudaBuf *[]){ob, zb, wb, xa}, 4, &pc, sizeof pc);
    run(wave, (dt_rank * T + 7u) / 8u, 1, 256, (CudaBuf *[]){ob, zb, wb, xb}, 4, &pc, sizeof pc);
    download(xa, a, bytes);
    download(xb, b, bytes);
    char what[96];
    snprintf(what, sizeof what, "ssm_gated_norm_batched_wave T=%u flags=%u", T, flags);
    same_bytes(what, a, b, bytes);
    printf("PASS %s\n", what);
    cases++;
    cuda_free_buffer(ob); cuda_free_buffer(zb); cuda_free_buffer(wb); cuda_free_buffer(xa); cuda_free_buffer(xb);
    free(o); free(z); free(w); free(a); free(b);
}

// A chunk of each length, T[0] .. T[n - 1], one after the other from the state
// the last one left. wide: the scale of the convolution's inputs and the gates.
// half: F16 convolution weights, dt bias and A. per_head: a norm weight a channel.
static void random_halves(uint16_t *p, size_t n);
static void ssm_prompt(const unsigned *T, unsigned n, float wide, unsigned half, unsigned per_head) {
    static CudaPipe *prepare, *tail, *scan, *norm, *fused;
    static unsigned seq;
    if (!fused) {
        prepare = pipeline("ssm_conv1d_prepare_par");
        tail = pipeline("ssm_conv1d_state_tail");
        scan = pipeline("ssm_delta_net_sgpr");
        norm = pipeline("ssm_gated_norm_batched_wave");
        fused = pipeline("ssm_prompt_fused");
    }
    enum { C = 8192, DI = 4096, H = 32, HV = 128, NG = 16, STATE = H * HV * HV };
    unsigned most = 0, off = 1;
    for (unsigned i = 0; i < n; i++) if (T[i] > most) most = T[i];
    const size_t xn = (size_t)most * C, zn = (size_t)most * DI, abn = (size_t)most * H, words = half ? 2 : 4;
    float *x = allocate(xn * 4), *z = allocate(zn * 4), *ab = allocate(abn * 4), *history = allocate((size_t)3 * C * 4), *state = allocate((size_t)STATE * 4), *weight = allocate(DI * 4);
    for (size_t i = 0; i < (size_t)3 * C; i++) history[i] = random_value();
    for (size_t i = 0; i < STATE; i++) state[i] = 0.3f * random_value();
    for (unsigned i = 0; i < DI; i++) weight[i] = 1.0f + 0.5f * random_value();
    void *kernel = allocate((size_t)4 * C * 4), *bias = allocate(H * 4), *rate = allocate(H * 4);
    if (half) { random_halves(kernel, (size_t)4 * C); random_halves(bias, H); random_halves(rate, H); }
    else for (size_t i = 0; i < (size_t)4 * C; i++) {
        ((float *)kernel)[i] = 0.7f * random_value();
        if (i < H) { ((float *)bias)[i] = random_value(); ((float *)rate)[i] = 0.5f * random_value(); }
    }
    CudaBuf *kb = upload(kernel, (size_t)4 * C * words), *db = upload(bias, H * words), *rb = upload(rate, H * words), *wb = upload(weight, DI * 4);
    // Two sets of what the launches read and write in place. The rings of the fused launch: 2 MiB and 64 KiB.
    const size_t ringn = xn * 4 > 33u * 65536u ? xn * 4 : 33u * 65536u, outn = zn * 2;
    void *mark = allocate(ringn), *got[2] = {allocate(ringn), allocate(ringn)};
    memset(mark, 0x5a, ringn);
    const uint32_t zeros[H] = {0};
    CudaBuf *hb[2], *sb[2], *ob[2], *conv = upload(mark, ringn), *delta = upload(mark, zn * 4), *seen = upload(zeros, sizeof zeros);
    for (int s = 0; s < 2; s++) { hb[s] = upload(history, (size_t)3 * C * 4); sb[s] = upload(state, (size_t)STATE * 4); ob[s] = upload(mark, outn); }
    for (unsigned i = 0; i < n; i++) {
        const unsigned t = T[i];
        for (size_t j = 0; j < (size_t)t * C; j++) x[j] = next() % 131u == 0u ? 0.0f : wide * random_value();
        for (size_t j = 0; j < (size_t)t * DI; j++) z[j] = wide * random_value();
        CudaBuf *xb = upload(x, (size_t)t * C * 4), *zb = upload(z, (size_t)t * DI * 4), *a[2], *b[2];
        for (size_t j = 0; j < (size_t)t * H; j++) ab[j] = 3.0f * random_value();
        for (int s = 0; s < 2; s++) a[s] = upload(ab, (size_t)t * H * 4);
        for (size_t j = 0; j < (size_t)t * H; j++) ab[j] = 3.0f * random_value();
        for (int s = 0; s < 2; s++) b[s] = upload(ab, (size_t)t * H * 4);
        const ConvPush cp = {C, 4, half, t, off};
        const PreparePush pp = {cp, H, HV, NG, half, half, 1};
        const ScanPush sp = {H, HV, HV, NG, t, C, H, DI, 0};
        const GatedNormPush np = {DI, H, HV, HV, 6u | per_head, t};
        const PromptPush fp = {t, off, half, half, half, per_head, ++seq};
        run(prepare, C / 128, (t + 7u) / 8u, 128, (CudaBuf *[]){xb, kb, hb[0], conv, db, a[0], b[0], rb}, 8, &pp, sizeof pp);
        run(tail, C / 256, 1, 256, (CudaBuf *[]){xb, hb[0]}, 2, &cp, sizeof cp);
        run(scan, H, 1, 128, (CudaBuf *[]){conv, a[0], b[0], sb[0], delta}, 5, &sp, sizeof sp);
        run(norm, (H * t + 7u) / 8u, 1, 256, (CudaBuf *[]){delta, zb, wb, ob[0]}, 4, &np, sizeof np);
        run(fused, H, 1, 384, (CudaBuf *[]){xb, kb, hb[1], db, a[1], b[1], rb, sb[1], zb, wb, ob[1], conv, seen}, 13, &fp, sizeof fp);
        char what[128];
        struct { const char *name; CudaBuf **buf; size_t bytes; } parts[] = {{"output", ob, outn}, {"history", hb, (size_t)3 * C * 4}, {"state", sb, (size_t)STATE * 4}};
        for (int k = 0; k < 3; k++) {
            for (int s = 0; s < 2; s++) download(parts[k].buf[s], got[s], parts[k].bytes);
            snprintf(what, sizeof what, "ssm_prompt_fused %s, chunk %u of T=%u inputs to %g%s%s", parts[k].name, i, t, wide, half ? " F16 weights" : "", per_head ? " norm per head" : "");
            same_bytes(what, got[0], got[1], parts[k].bytes);
        }
        off = (off + t) % 3u;
        cuda_free_buffer(xb); cuda_free_buffer(zb);
        for (int s = 0; s < 2; s++) { cuda_free_buffer(a[s]); cuda_free_buffer(b[s]); }
    }
    printf("PASS ssm_prompt_fused %u chunks of %u to %u tokens, inputs to %g%s%s\n", n, T[0], T[n - 1], wide, half ? " F16 weights" : "", per_head ? " norm per head" : "");
    cases++;
    CudaBuf *all[] = {kb, db, rb, wb, hb[0], hb[1], sb[0], sb[1], ob[0], ob[1], conv, delta, seen};
    for (unsigned i = 0; i < sizeof all / sizeof all[0]; i++) cuda_free_buffer(all[i]);
    free(x); free(z); free(ab); free(history); free(state); free(weight); free(kernel); free(bias); free(rate); free(mark); free(got[0]); free(got[1]);
}

static int by_value(const void *x, const void *y) {
    const uint32_t a = *(const uint32_t *)x, b = *(const uint32_t *)y;
    return a < b ? -1 : a > b;
}
static void order(unsigned T, unsigned R) {
    const unsigned E = 256, k = 8, rs = 2 * k, P = T * k, max_pos = P + R * E, tiles = max_pos / R;
    uint32_t *table = allocate((size_t)T * rs * 4);
    for (unsigned t = 0; t < T; t++)
        for (unsigned j = 0; j < rs; j++) {
            // A third of the routes go to eight experts, so some runs take several tiles.
            const uint32_t r = next();
            table[t * rs + j] = j < k ? (r % 3u == 0u ? (r >> 2) % 8u : (r >> 2) % E) : 0x3e000000u;
        }
    uint32_t *oa = allocate((size_t)max_pos * 4), *ob = allocate((size_t)max_pos * 4);
    uint32_t *ta = allocate((size_t)tiles * 4), *tb = allocate((size_t)tiles * 4);
    CudaBuf *tab = upload(table, (size_t)T * rs * 4);
    CudaBuf *boa = cuda_create_buffer(ctx, (size_t)max_pos * 4), *bob = cuda_create_buffer(ctx, (size_t)max_pos * 4);
    CudaBuf *bta = cuda_create_buffer(ctx, (size_t)tiles * 4), *btb = cuda_create_buffer(ctx, (size_t)tiles * 4);
    if (!boa || !bob || !bta || !btb) fail("device allocation");
    const OrderPush pc = {T, k, E, rs, max_pos};
    static CudaPipe *loop[2], *scan[2];
    const unsigned f = R == 16;
    if (!loop[f]) {
        loop[f] = pipeline(f ? "build_expert_order_padded_16" : "build_expert_order_padded");
        scan[f] = pipeline(f ? "build_expert_order_padded_16_scan" : "build_expert_order_padded_scan");
    }
    run(loop[f], 1, 1, 256, (CudaBuf *[]){tab, boa, bta}, 3, &pc, sizeof pc);
    run(scan[f], 1, 1, 256, (CudaBuf *[]){tab, bob, btb}, 3, &pc, sizeof pc);
    download(boa, oa, (size_t)max_pos * 4);
    download(bob, ob, (size_t)max_pos * 4);
    download(bta, ta, (size_t)tiles * 4);
    download(btb, tb, (size_t)tiles * 4);
    char what[96];
    snprintf(what, sizeof what, "build_expert_order_padded%s_scan tile_expert T=%u", R == 16 ? "_16" : "", T);
    same_bytes(what, ta, tb, (size_t)tiles * 4);
    for (unsigned t0 = 0; t0 < tiles;) {
        unsigned t1 = t0 + 1;
        while (t1 < tiles && ta[t1] == ta[t0] && ta[t0] != 0xFFFFFFFFu) t1++;
        qsort(oa + (size_t)t0 * R, (size_t)(t1 - t0) * R, 4, by_value);
        qsort(ob + (size_t)t0 * R, (size_t)(t1 - t0) * R, 4, by_value);
        t0 = t1;
    }
    snprintf(what, sizeof what, "build_expert_order_padded%s_scan runs T=%u", R == 16 ? "_16" : "", T);
    same_bytes(what, oa, ob, (size_t)max_pos * 4);
    printf("PASS %s\n", what);
    cases++;
    cuda_free_buffer(tab); cuda_free_buffer(boa); cuda_free_buffer(bob); cuda_free_buffer(bta); cuda_free_buffer(btb);
    free(table); free(oa); free(ob); free(ta); free(tb);
}

// The PLE convolution of a chunk of T tokens: 4 taps `dil` tokens apart.
static void ple(unsigned n, unsigned hc, unsigned T, unsigned dil, unsigned w_f16) {
    static CudaPipe *walk, *par, *rewind;
    if (!walk) {
        walk = pipeline("qwen4_ple_conv");
        par = pipeline("qwen4_ple_conv_par");
        rewind = pipeline("qwen4_ple_rewind");
    }
    const unsigned width = hc * n, hist = 3u * dil;
    const size_t rows = (size_t)T * width, hrows = (size_t)hist * width;
    float *normed = allocate(rows * 4), *value = allocate((size_t)T * n * 4), *gate = allocate((size_t)T * hc * 4);
    float *res = allocate(rows * 4), *state = allocate(hrows * 4);
    unsigned short *w = allocate((size_t)width * 8);
    for (size_t i = 0; i < rows; i++) { normed[i] = random_value() * (i % 11u == 0u ? 40.0f : 1.0f); res[i] = random_value() * 4.0f; }
    for (size_t i = 0; i < (size_t)T * n; i++) value[i] = random_value() * 3.0f;
    for (size_t i = 0; i < (size_t)T * hc; i++) gate[i] = 0.5f + 0.5f * random_value();
    for (size_t i = 0; i < hrows; i++) state[i] = random_value();
    for (size_t i = 0; i < (size_t)width * 4; i++) {
        const float v = random_value();
        uint32_t bits;
        memcpy(&bits, &v, 4);
        // BF16: the top half of a float. F16: any sign and mantissa, an exponent of 2^-7 to 2^2.
        w[i] = w_f16 ? (unsigned short)((next() & 0x83ffu) | ((8u + next() % 10u) << 10)) : (unsigned short)(bits >> 16);
    }
    CudaBuf *nb = upload(normed, rows * 4), *vb = upload(value, (size_t)T * n * 4), *gb = upload(gate, (size_t)T * hc * 4);
    CudaBuf *wb = upload(w, (size_t)width * 8);
    CudaBuf *ra = upload(res, rows * 4), *rb = upload(res, rows * 4), *sa = upload(state, hrows * 4), *sb = upload(state, hrows * 4);
    const PlePush pc = {n, hc, T, 4, dil, 1e-6f, w_f16};
    const unsigned gx = (width + 255u) / 256u;
    run(walk, gx, 1, 256, (CudaBuf *[]){nb, vb, gb, wb, sa, ra}, 6, &pc, sizeof pc);
    run(par, gx, (T + 15u) / 16u, 256, (CudaBuf *[]){nb, vb, gb, wb, sb, rb}, 6, &pc, sizeof pc);
    run(rewind, gx, 1, 256, (CudaBuf *[]){sb, nb, sb}, 3, &pc, sizeof pc);
    float *xa = allocate(rows * 4), *xb = allocate(rows * 4), *ha = allocate(hrows * 4), *hb = allocate(hrows * 4);
    download(ra, xa, rows * 4);
    download(rb, xb, rows * 4);
    download(sa, ha, hrows * 4);
    download(sb, hb, hrows * 4);
    char what[96];
    snprintf(what, sizeof what, "qwen4_ple_conv_par n=%u hc=%u T=%u dil=%u %s", n, hc, T, dil, w_f16 ? "F16" : "BF16");
    if (!memcmp(xa, res, rows * 4)) fail("qwen4_ple_conv wrote nothing");
    same_bytes(what, xa, xb, rows * 4);
    snprintf(what, sizeof what, "qwen4_ple_conv_par history n=%u hc=%u T=%u dil=%u %s", n, hc, T, dil, w_f16 ? "F16" : "BF16");
    same_bytes(what, ha, hb, hrows * 4);
    printf("PASS %s\n", what);
    cases++;
    cuda_free_buffer(nb); cuda_free_buffer(vb); cuda_free_buffer(gb); cuda_free_buffer(wb);
    cuda_free_buffer(ra); cuda_free_buffer(rb); cuda_free_buffer(sa); cuda_free_buffer(sb);
    free(normed); free(value); free(gate); free(res); free(state); free(w); free(xa); free(xb); free(ha); free(hb);
}

static void hc_norm(unsigned T, unsigned f16_out) {
    static CudaPipe *p;
    if (!p) p = pipeline("qwen4_hc_combine_norm");
    const unsigned n = 2048, hc = 4, rank = 256, stride = rank + hc;
    const size_t rows = (size_t)T * hc * n;
    float *res = allocate(rows * 4), *out = allocate((size_t)T * n * 4), *lo = allocate((size_t)T * stride * 4), *w = allocate((size_t)hc * n * 4);
    for (size_t i = 0; i < rows; i++) res[i] = random_value() * (i % 13u == 0u ? 50.0f : 2.0f);
    for (size_t i = 0; i < (size_t)T * n; i++) out[i] = random_value() * (i % 17u == 0u ? 9.0f : 0.3f);
    for (size_t i = 0; i < (size_t)T * stride; i++) lo[i] = random_value() * 3.0f;
    for (size_t i = 0; i < (size_t)hc * n; i++) w[i] = 1.0f + 0.5f * random_value();
    CudaBuf *ob = upload(out, (size_t)T * n * 4), *lb = upload(lo, (size_t)T * stride * 4), *wb = upload(w, (size_t)hc * n * 4);
    float *zero = allocate(rows * 4), *a = allocate(rows * 4), *b = allocate(rows * 4);
    memset(zero, 0x5a, rows * 4);
    CudaBuf *r[2], *x[2], *h[2], *ri[2];
    for (unsigned k = 0; k < 2; k++) {
        r[k] = upload(res, rows * 4); x[k] = upload(zero, rows * 4); h[k] = upload(zero, rows * 2); ri[k] = upload(zero, (size_t)T * hc * 4);
        const HcPush pc = {n, hc, rank, stride, 1e-6f, f16_out | (k ? 4u : 0u)};
        run(p, hc, T, 1024, (CudaBuf *[]){r[k], ob, lb, wb, x[k], h[k], ri[k]}, 7, &pc, sizeof pc);
    }
    char what[96];
    const char *names[4] = {"streams", "norm", "norm as F16", "1/rms"};
    CudaBuf **pairs[4] = {r, x, h, ri};
    const size_t sizes[4] = {rows * 4, rows * 4, rows * 2, (size_t)T * hc * 4};
    for (unsigned i = 0; i < 4; i++) {
        download(pairs[i][0], a, sizes[i]);
        download(pairs[i][1], b, sizes[i]);
        snprintf(what, sizeof what, "qwen4_hc_combine_norm kept T=%u f16_out=%u %s", T, f16_out, names[i]);
        if (i == 0 && !memcmp(a, res, sizes[i])) fail("qwen4_hc_combine_norm wrote nothing");
        same_bytes(what, a, b, sizes[i]);
    }
    printf("PASS qwen4_hc_combine_norm kept T=%u f16_out=%u\n", T, f16_out);
    cases++;
    for (unsigned k = 0; k < 2; k++) { cuda_free_buffer(r[k]); cuda_free_buffer(x[k]); cuda_free_buffer(h[k]); cuda_free_buffer(ri[k]); }
    cuda_free_buffer(ob); cuda_free_buffer(lb); cuda_free_buffer(wb);
    free(res); free(out); free(lo); free(w); free(zero); free(a); free(b);
}

static CudaBuf *view(CudaBuf *b, size_t offset, size_t n) {
    CudaBuf *v = cuda_alias_buffer(b, offset, n);
    if (!v) fail("buffer view");
    return v;
}
static void down_parts(unsigned T, unsigned R, unsigned parts) {
    const unsigned E = 32, N = 2048, K = 512, used = 8, rs = 2 * used, P = T * used, max_pos = P + R * E, tiles = max_pos / R;
    const unsigned row_bytes = K / 256 * 144, slice = N * row_bytes;
    CudaPipe *quant = pipeline("quantize_act_q8_0"), *sum = pipeline("moe_combine_shared_batched");
    CudaPipe *order = pipeline(R == 16 ? "build_expert_order_padded_16" : "build_expert_order_padded");
    CudaPipe *gemm = pipeline(R == 16 ? "gemm_q4k_experts_grouped_i8_t16_direct_v2" : "gemm_q4k_experts_grouped_i8_direct_v2");
    // Q4_K weights: any 4-bit values and 6-bit scales, with two small F16 scales a block.
    uint32_t *w = allocate((size_t)E * slice);
    for (size_t i = 0; i < (size_t)E * slice / 4; i++) w[i] = next() ^ next() << 16;
    for (size_t i = 0; i < (size_t)E * slice / 4; i += 36) w[i] = (0x0c00u + next() % 0x800u) | (0x0c00u + next() % 0x800u) << 16;
    const size_t x_bytes = (size_t)P * K * 4, h_bytes = (size_t)T * N * 4, d_bytes = (size_t)P * N * 4;
    float *x = allocate(x_bytes), *s = allocate(h_bytes), *c = allocate((size_t)T * 4), *h = allocate(h_bytes), *got = allocate(h_bytes);
    for (size_t i = 0; i < (size_t)P * K; i++) x[i] = random_value() * (i % 19u == 0u ? 2.0f : 0.2f);
    for (size_t i = 0; i < (size_t)T * N; i++) { s[i] = random_value(); h[i] = random_value() * 4.0f; }
    uint32_t *table = allocate((size_t)T * rs * 4);
    for (unsigned t = 0; t < T; t++) {
        c[t] = random_value() * 6.0f;
        const unsigned first = next(), step = 1u + 2u * (next() % 8u); // distinct experts a token, some likelier
        for (unsigned j = 0; j < used; j++) {
            const float share = (float)(next() & 0xffff) / 65536.0f;
            table[t * rs + j] = t % 3u ? (first + j * step) % E : (first + j) % 12u;
            memcpy(&table[t * rs + used + j], &share, 4);
        }
    }
    CudaBuf *wb = upload(w, (size_t)E * slice), *xb = upload(x, x_bytes), *tb = upload(table, (size_t)T * rs * 4);
    CudaBuf *sb = upload(s, h_bytes), *cb = upload(c, (size_t)T * 4), *whole = upload(h, h_bytes), *split = upload(h, h_bytes);
    CudaBuf *qb = cuda_create_buffer(ctx, (size_t)P * K / 128 * 144), *ob = cuda_create_buffer(ctx, (size_t)max_pos * 4);
    CudaBuf *eb = cuda_create_buffer(ctx, (size_t)tiles * 4), *db = cuda_create_buffer(ctx, d_bytes);
    if (!qb || !ob || !eb || !db) fail("device allocation");
    const QuantPush qp = {K, P};
    const OrderPush op = {T, used, E, rs, max_pos};
    run(quant, (K + 255) / 256, P, 256, (CudaBuf *[]){xb, qb}, 2, &qp, sizeof qp);
    run(order, 1, 1, 256, (CudaBuf *[]){tb, ob, eb}, 3, &op, sizeof op);
    for (unsigned pass = 0; pass < 2; pass++) {
        const unsigned n = pass ? parts : 1, rows = N / n;
        const size_t region = (size_t)P * rows * 4;
        CudaCmd *cmd = cuda_begin_command(ctx);
        if (!cmd) fail("command begin");
        for (unsigned r = 0; r < n; r++) {
            const size_t at = (size_t)r * rows * 4;
            CudaBuf *d = view(db, r * region, region), *hv = view(pass ? split : whole, at, h_bytes - at), *sv = view(sb, at, h_bytes - at);
            const GroupedPush gp = {rows, K, P, r * rows * row_bytes, slice, used * rows, used};
            const CombinePush cp = {rows, used, rows, N, used * rows, rs, N, 0};
            const uint32_t gg[] = {rows / 128, tiles, 1}, gb[] = {256, 1, 1}, cg[] = {(rows + 255) / 256, T, 1}, cl[] = {64, 1, 1};
            (r ? rocm_dispatch_unordered : cuda_dispatch)(cmd, gemm, gg, gb, (CudaBuf *[]){wb, qb, ob, eb, d}, 5, &gp, sizeof gp, 0);
            cuda_dispatch(cmd, sum, cg, cl, (CudaBuf *[]){hv, d, tb, sv, cb}, 5, &cp, sizeof cp, 0);
            cuda_free_buffer(d); cuda_free_buffer(hv); cuda_free_buffer(sv);
        }
        cuda_commit_and_wait(cmd);
        if (cuda_execution_failed(ctx)) fail("kernel launch");
    }
    download(whole, x, h_bytes);
    download(split, got, h_bytes);
    size_t moved = 0;
    for (size_t i = 0; i < (size_t)T * N; i++) {
        if (!isfinite(x[i])) fail("the down projection's test data overflows");
        moved += x[i] != h[i];
    }
    if (moved < (size_t)T * N / 10 * 9) fail("the down projection and combine wrote too little");
    char what[96];
    snprintf(what, sizeof what, "routed down and combine in %u parts, T=%u, tiles of %u routes", parts, T, R);
    same_bytes(what, x, got, h_bytes);
    printf("PASS %s\n", what);
    cases++;
    cuda_free_buffer(wb); cuda_free_buffer(xb); cuda_free_buffer(tb); cuda_free_buffer(sb); cuda_free_buffer(cb);
    cuda_free_buffer(whole); cuda_free_buffer(split); cuda_free_buffer(qb); cuda_free_buffer(ob); cuda_free_buffer(eb); cuda_free_buffer(db);
    free(w); free(x); free(s); free(c); free(h); free(got); free(table);
}

// F16 values of 1/64 to 1, of either sign.
static void random_halves(uint16_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) p[i] = (uint16_t)((next() & 0x8000u) | (9u + next() % 6u) << 10 | (next() & 0x3ffu));
}
// A token mixer (ffn 0: one F16 copy of its output) or an FFN mixer (ffn 1: two
// F16 halves and Q8 rows); acc_zero: it also clears the block accumulator.
// steep: activations so large that many outputs have all four gates below -87,
// where the launch's short sigmoid is not the long one's equal.
static void hc_mixer(unsigned T, unsigned ffn, unsigned acc_zero, unsigned steep) {
    enum { RES, LO, RINV, MIXED, ACC, ACT16, Q8, KINDS };
    static const char *names[KINDS] = {"streams", "inject values", "1/rms", "output", "block accumulator", "F16 output", "Q8 output"};
    const unsigned n = 2048, hc = 4, hn = hc * n, rank = 256, stride = rank + hc, groups = (T + 31) / 32, lag = T > 1536 ? 10 : 24;
    const unsigned x16_mode = ffn ? 2 : 1, act_off = 2 * T * n;
    const size_t rows = T, part_bytes = (size_t)groups * 32 * hc * 272 * 4, sums_bytes = rows * stride * hc * 4;
    const size_t sizes[KINDS] = {rows * hn * 4, rows * stride * 4, rows * hc * 4, rows * n * 4, rows * n * 4, rows * hn * 2, rows * n / 128 * 144};
    // What later launches read of each.
    const size_t used[KINDS] = {sizes[RES], sizes[LO], sizes[RINV], sizes[MIXED], sizes[ACC], rows * n * 2 * x16_mode, ffn ? sizes[Q8] : 0};
    CudaPipe *combine = pipeline("qwen4_hc_combine_norm"), *low = pipeline("qwen4_hc_lo_f16");
    CudaPipe *up = pipeline(ffn ? "qwen4_hc_up_mix_wmma_q8" : "qwen4_hc_up_mix_wmma"), *whole = pipeline(ffn ? "qwen4_hc_mixer_q8" : "qwen4_hc_mixer");
    float *res = allocate(sizes[RES]), *lo = allocate(sizes[LO]), *h = allocate(sizes[MIXED]), *wn = allocate((size_t)hn * 4);
    uint16_t *d = allocate((size_t)stride * hn * 2), *u = allocate((size_t)hn * rank * 2);
    uint32_t *other = allocate(sizes[RES]), *a = allocate(sizes[RES]), *b = allocate(sizes[RES]), zero[160] = {0}, sync_words[160];
    for (size_t i = 0; i < rows * hn; i++) res[i] = random_value() * (i % 13u == 0u ? 50.0f : 2.0f);
    for (size_t i = 0; i < rows * n; i++) h[i] = random_value() * (i % 17u == 0u ? 9.0f : 0.3f);
    for (size_t i = 0; i < rows * stride; i++) lo[i] = random_value() * 3.0f;
    for (size_t i = 0; i < hn; i++) wn[i] = (1.0f + 0.5f * random_value()) * (steep ? 3.0f : 1.0f);
    random_halves(d, (size_t)stride * hn);
    random_halves(u, (size_t)hn * rank);
    memset(other, 0x5a, sizes[RES]);
    CudaBuf *hb = upload(h, sizes[MIXED]), *wb = upload(wn, (size_t)hn * 4), *db = upload(d, (size_t)stride * hn * 2), *ub = upload(u, (size_t)hn * rank * 2);
    CudaBuf *act = cuda_create_buffer(ctx, rows * rank * 4), *sums = cuda_create_buffer(ctx, sums_bytes), *part = cuda_create_buffer(ctx, part_bytes), *sync = upload(zero, sizeof zero);
    if (!act || !sums || !part) fail("device allocation");
    CudaBuf *x[2][KINDS];
    for (unsigned k = 0; k < 2; k++)
        for (unsigned i = 0; i < KINDS; i++) x[k][i] = upload(i == RES ? (void *)res : i == LO ? (void *)lo : (void *)other, sizes[i]);
    const HcPush cp = {n, hc, rank, stride, 1e-6f, 7};
    const LoPush lp = {hc, rank, stride, hc, T * stride, act_off};
    const UpMixPush up_push = {n, T, rank, act_off, x16_mode, T * n, acc_zero};
    run(combine, hc, T, 1024, (CudaBuf *[]){x[0][RES], hb, x[0][LO], wb, x[0][MIXED], x[0][ACT16], x[0][RINV]}, 7, &cp, sizeof cp);
    cuda_cublas_hgemm_strided_batched(ctx, 1, 0, stride, T, n, db, 0, hn, n, x[0][ACT16], 0, hn, n, sums, 0, stride, (long long)stride * T, hc, 0.0f);
    run(low, (stride + 255) / 256, T, 256, (CudaBuf *[]){sums, x[0][LO], act, x[0][ACT16]}, 4, &lp, sizeof lp);
    run(up, n / 128, groups, 256, (CudaBuf *[]){ub, x[0][ACT16], x[0][RES], x[0][RINV], wb, x[0][MIXED], x[0][ACC], x[0][ACT16], x[0][Q8]}, ffn ? 9 : 8, &up_push, sizeof up_push);
    download(sums, a, sums_bytes);
    unsigned shift = 6;
    for (;; shift++) {
        if (shift > 8) fail("hipBLASLt adds up the mixer's down projection in an order that qwen4_hc_mixer does not have");
        cuda_upload(ctx, x[1][RES], res, sizes[RES]);
        cuda_upload(ctx, x[1][LO], lo, sizes[LO]);
        const MixerPush mp = {n, T, rank, stride, 1e-6f, lag, shift, x16_mode, T * n, acc_zero};
        run(whole, 6 * (groups + lag), 1, 1024, (CudaBuf *[]){x[1][RES], hb, x[1][LO], wb, db, ub, x[1][RINV], part, sync, x[1][MIXED], x[1][ACC], x[1][ACT16], x[1][Q8]}, 13, &mp, sizeof mp);
        download(sync, sync_words, sizeof sync_words);
        if (memcmp(sync_words, zero, sizeof zero)) fail("qwen4_hc_mixer left a counter or gave up waiting");
        download(part, b, part_bytes);
        size_t differ = 0;
        for (size_t t = 0; t < rows; t++)
            for (unsigned s = 0; s < hc; s++) differ += memcmp(a + (s * rows + t) * stride, b + ((t / 32 * hc + s) * 32 + t % 32) * 272, (size_t)stride * 4) != 0;
        if (!differ) break;
    }
    char what[112];
    for (unsigned i = 0; i < KINDS; i++) {
        if (!used[i]) continue;
        download(x[0][i], a, sizes[i]);
        download(x[1][i], b, sizes[i]);
        // Of the low-rank rows only the inject values: the launch keeps the rest.
        if (i == LO) for (size_t t = 0; t < rows; t++) { memset(a + t * stride, 0, rank * 4); memset(b + t * stride, 0, rank * 4); }
        snprintf(what, sizeof what, "qwen4_hc_mixer%s T=%u %s", ffn ? "_q8" : "", T, names[i]);
        if (i == ACC) for (size_t w = 0; w < sizes[i] / 4; w++) if (a[w] != (acc_zero ? 0u : 0x5a5a5a5au)) fail(what);
        if (i == MIXED && !memcmp(a, other, sizes[i])) fail("qwen4_hc_up_mix_wmma wrote nothing");
        same_bytes(what, a, b, used[i]);
    }
    size_t tiny = 0;
    download(x[0][MIXED], a, sizes[MIXED]);
    for (size_t w = 0; w < sizes[MIXED] / 4; w++) tiny += fabsf(((float *)a)[w]) < 1e-30f;
    if (steep && tiny < 1000) fail("too few outputs that all four streams shut");
    printf("PASS qwen4_hc_mixer%s T=%u acc_zero=%u (sums start 128 columns on every %u tokens; %zu outputs below 1e-30)\n", ffn ? "_q8" : "", T, acc_zero, 1u << shift, tiny);
    cases++;
    for (unsigned k = 0; k < 2; k++) for (unsigned i = 0; i < KINDS; i++) cuda_free_buffer(x[k][i]);
    cuda_free_buffer(hb); cuda_free_buffer(wb); cuda_free_buffer(db); cuda_free_buffer(ub); cuda_free_buffer(act); cuda_free_buffer(sums); cuda_free_buffer(part); cuda_free_buffer(sync);
    free(res); free(lo); free(h); free(wn); free(d); free(u); free(other); free(a); free(b);
}

int main(void) {
    src = source();
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    const unsigned shapes[][2] = {{256, 8}, {200, 6}, {64, 4}, {40, 8}, {6, 8}};
    for (unsigned i = 0; i < sizeof shapes / sizeof shapes[0]; i++)
        for (unsigned kind = 0; kind < 3; kind++) topk(shapes[i][0], shapes[i][1], kind == 0 ? 2049u : 61u, kind);
    combine(2048, 8, 37, 0);
    combine(2048, 8, 1, 0);
    combine(128, 4, 300, 0);
    combine(2048, 8, 300, 1);
    combine(128, 4, 9, 1);
    for (unsigned flags = 0; flags < 8; flags++) gated_norm(flags & 1u ? 37u : 300u, flags);
    gated_norm(1, 6);
    unsigned lengths[72], over[200];
    for (unsigned i = 0; i < 72; i++) lengths[i] = i + 1u; // every remainder, and short of every ring's length
    ssm_prompt(lengths, 72, 1.0f, 0, 0);
    ssm_prompt(lengths, 72, 90.0f, 1, 1);
    const unsigned chunks[] = {257, 1000, 2047, 2048, 130, 1777, 2048};
    ssm_prompt(chunks, 7, 1.0f, 0, 0);
    ssm_prompt(chunks, 7, 90.0f, 0, 1);
    ssm_prompt(chunks, 7, 4.0f, 1, 0);
    for (unsigned i = 0; i < 200; i++) over[i] = 512;
    ssm_prompt(over, 200, 2.0f, 0, 0);
    order(64, 16);
    order(2048, 16);
    order(64, 64);
    order(2048, 64);
    ple(2048, 4, 2048, 3, 0); // Qwen4 35B-A3B's shape, a full chunk
    ple(2048, 4, 1777, 3, 0);
    ple(2048, 4, 64, 3, 1);
    ple(2048, 4, 9, 3, 0);    // as long as the history
    ple(300, 3, 65, 2, 1);
    ple(300, 3, 33, 5, 0);
    for (unsigned f = 0; f < 4; f++) hc_norm(f == 3 ? 2048u : 61u, f);
    down_parts(2048, 64, 4); // a full chunk as the engine splits it
    down_parts(1100, 64, 4);
    down_parts(300, 64, 16);
    down_parts(61, 16, 2);
    const unsigned mixers[][4] = {{2048, 0, 0, 0}, {2048, 1, 1, 0}, {1537, 1, 0, 0}, {1000, 0, 1, 0}, {960, 1, 0, 0}, {800, 0, 0, 0}, {512, 1, 1, 0}, {257, 0, 0, 0}, {256, 1, 0, 0}, {2048, 0, 0, 1}, {700, 1, 0, 1}};
    for (unsigned i = 0; i < sizeof mixers / sizeof mixers[0]; i++) hc_mixer(mixers[i][0], mixers[i][1], mixers[i][2], mixers[i][3]);
    printf("PASS %u prefill twin cases; every output matches the launches it replaces byte for byte\n", cases);
    return 0;
}
