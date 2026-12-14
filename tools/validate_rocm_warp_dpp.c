// Run only on a GPU test host. No model is loaded.
// git show origin/main:src/shaders/cuda/kernels.cu > /tmp/zinc-dpp-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_warp_dpp.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-warp-dpp
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-warp-dpp /tmp/zinc-dpp-reference.cu
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-warp-dpp --trap-test
//
// Warp exchanges through DPP and v_permlanex16 instead of ds_bpermute must
// not change a bit. This runs kernels of each shape from the reference source
// and from this tree on the same inputs. The kernels that exchange lanes by
// DPP, every whole-warp site that does: qwen4_qsa_score (an xor butterfly
// per head), dmmv_bf16 at 256 threads (zinc_block_reduce_sum_full),
// moe_router_topk (the top-8 merge of 64-bit keys and its softmax in warp 0,
// the expert table), and attention_split and attention_split_list on F32 and
// Q8 caches (sums and maxima). Kernels on the generic zinc_warp_reduce_sum,
// which keeps its shuffles, are checked to be unchanged: qwen4_hc_up_mix,
// dmmv_q8_0_fast at 64 threads, kv_cache_write_q8 and rms_norm. Every word
// of every buffer, in-place ones and guards included, must match. This tree
// runs twice: as built, and with -DZINC_DPP_CHECK, which traps at any lane
// exchange through DPP or v_readlane that runs with an inactive lane. Then it
// times the reference and the plain build. A case can name a twin: a kernel
// of this tree that must reproduce the reference kernel's buffers from its
// own grid and push (a replacement launch, word for word). With --trap-test
// instead, it shows that check fires: dmmv_bf16 at 48 threads (a half-empty
// second warp) must fail to launch in the ZINC_DPP_CHECK build. Run it as its own process,
// since a trapped launch can leave the device unusable to that process.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { unsigned t0, base, heads, stride, kpool, n_top; float scale; } QsaScorePush;
typedef struct { unsigned n, hc, rank, stride, wtype; } UpMixPush;
typedef struct { unsigned M, K, a_offset, x_offset, y_offset, acc_mode; } DmmvPush;
typedef struct { unsigned N; float eps; } RmsPush;
typedef struct { unsigned n_experts, K, k, group_t; } RouterTopkPush;
typedef struct { unsigned n, hc, h0_row, h_row; float eps; } MtpInPush;
typedef struct { unsigned M, K, slice_a, slice_b, n_used, sh_rows; } ExpertsWavePush;
typedef struct { unsigned M, K, slice_a, slice_b, n_used, sh_rows, T; } ExpertsGroupPush;
typedef struct {
    unsigned head_dim, n_heads, n_kv_heads, seq_len, attn_scale_bits, sink_offset, chunk, splits;
    unsigned row_block_keys, row_max_splits, row0, list_stride;
} AttnSplitPush;
typedef struct { unsigned kv_dim, dst_offset; } KvWritePush;
typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset, dt_rank, d_inner, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok;
} SsmFusedPush;
enum { GUARD = 64, MAX_ARGS = 26 };
static const unsigned guard = 0x7FC0DEADu;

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

static uint64_t g_rng = 0x51ed2701f3a5c7b9ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 16);
}
static float normal(void) {
    const float u1 = ((rnd() >> 8) + 0.5f) / 16777216.0f, u2 = ((rnd() >> 8) + 0.5f) / 16777216.0f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
// F16 bits of f, rounded to nearest even. Only for the small normal values
// the cases use (|f| between 2^-14 and 65504): it flushes smaller ones to zero
// and does not saturate larger ones.
static uint16_t to_f16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int e = (int)((u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return sign;
    uint32_t m = u & 0x7fffffu, h = ((uint32_t)e << 10) | (m >> 13);
    if ((m & 0x1fffu) > 0x1000u || ((m & 0x1fffu) == 0x1000u && (h & 1u))) h++;
    return (uint16_t)(sign | h);
}

// A buffer's contents: n floats of scale * normal(), then GUARD guard words.
static void *floats(size_t n, float scale, size_t *bytes) {
    *bytes = (n + GUARD) * 4;
    float *p = host(*bytes);
    for (size_t i = 0; i < n; i++) p[i] = scale * normal();
    for (size_t i = n; i < n + GUARD; i++) memcpy(p + i, &guard, 4);
    return p;
}
static void *zeros(size_t n, size_t *bytes) {
    *bytes = (n + GUARD) * 4;
    unsigned *p = host(*bytes);
    for (size_t i = 0; i < n; i++) p[i] = 0u;
    for (size_t i = n; i < n + GUARD; i++) p[i] = guard;
    return p;
}
// n 36-byte KV blocks (F32 scale, 32 signed values) of a cache.
static void *kv_q8(size_t blocks, size_t *bytes) {
    *bytes = blocks * 36 + GUARD;
    unsigned char *p = host(*bytes);
    for (size_t b = 0; b < blocks; b++) {
        const float sc = 0.01f + 0.05f * (rnd() & 0xffff) / 65536.0f;
        memcpy(p + 36 * b, &sc, 4);
        for (int k = 0; k < 32; k++) p[36 * b + 4 + k] = (unsigned char)(int8_t)((int)(rnd() % 255) - 127);
    }
    memset(p + blocks * 36, 0xA5, GUARD);
    return p;
}
static void *guards(size_t n, size_t *bytes) {
    *bytes = (n + GUARD) * 4;
    unsigned *p = host(*bytes);
    for (size_t i = 0; i < n + GUARD; i++) p[i] = guard;
    return p;
}
static void *q8_0(size_t rows, unsigned K, size_t *bytes) {
    *bytes = rows * (K / 32) * 34 + GUARD;
    unsigned char *w = host(*bytes);
    for (size_t b = 0; b < rows * (K / 32); b++) {
        const uint16_t d = to_f16(0.002f + 0.02f * (rnd() & 0xffff) / 65536.0f);
        w[34 * b] = (unsigned char)d; w[34 * b + 1] = (unsigned char)(d >> 8);
        for (int k = 0; k < 32; k++) w[34 * b + 2 + k] = (unsigned char)(int8_t)((int)(rnd() % 255) - 127);
    }
    memset(w + rows * (K / 32) * 34, 0xA5, GUARD);
    return w;
}
// n Q4_K superblocks: F16 d and dmin, then random scale and quant bytes.
static void *q4k(size_t blocks, size_t *bytes) {
    *bytes = blocks * 144 + GUARD;
    unsigned char *w = host(*bytes);
    for (size_t b = 0; b < blocks; b++) {
        const uint16_t d = to_f16(0.0005f + 0.002f * (rnd() & 0xffff) / 65536.0f), m = to_f16(0.0005f + 0.002f * (rnd() & 0xffff) / 65536.0f);
        w[144 * b] = (unsigned char)d; w[144 * b + 1] = (unsigned char)(d >> 8);
        w[144 * b + 2] = (unsigned char)m; w[144 * b + 3] = (unsigned char)(m >> 8);
        for (int k = 4; k < 144; k++) w[144 * b + k] = (unsigned char)rnd();
    }
    memset(w + blocks * 144, 0xA5, GUARD);
    return w;
}
static void *bf16(size_t n, size_t *bytes) {
    *bytes = n * 2 + GUARD;
    unsigned char *w = host(*bytes);
    for (size_t i = 0; i < n; i++) {
        float f = 0.05f * normal(); uint32_t u; memcpy(&u, &f, 4);
        w[2 * i] = (unsigned char)(u >> 16); w[2 * i + 1] = (unsigned char)(u >> 24);
    }
    memset(w + n * 2, 0xA5, GUARD);
    return w;
}
static void *f16s(size_t n, size_t *bytes) {
    *bytes = n * 2 + GUARD;
    uint16_t *p = host(*bytes);
    for (size_t i = 0; i < n; i++) p[i] = to_f16(0.7f * normal());
    memset((unsigned char *)p + n * 2, 0xA5, GUARD);
    return p;
}

typedef struct {
    char what[96];
    const char *kernel;
    unsigned grid[3], block;
    void *data[MAX_ARGS];
    size_t bytes[MAX_ARGS];
    unsigned nargs;
    unsigned char push[64];
    size_t psize;
    int timed;
    // This tree runs `twin` on twin_grid with twin_push instead, when set;
    // the reference kernel then takes only the first ref_nargs buffers (all
    // with 0).
    const char *twin;
    unsigned ref_nargs;
    unsigned twin_grid[3];
    unsigned char twin_push[64];
    size_t twin_psize;
} Case;

typedef struct {
    CudaCtx *ctx; const char *src; const char **opts; unsigned n_opts;
    const char *names[64]; CudaPipe *pipes[64]; unsigned n;
} Side;
static CudaPipe *pipe_for(Side *s, const char *name) {
    for (unsigned i = 0; i < s->n; i++) if (!strcmp(s->names[i], name)) return s->pipes[i];
    CudaPipe *p = cuda_create_pipeline(s->ctx, s->src, name, s->opts, s->n_opts);
    if (!p || s->n == 64) fail(name);
    s->names[s->n] = name; s->pipes[s->n++] = p;
    return p;
}

// Runs a case `times` times back to back; out (if any) gets every buffer.
// `twin` runs the case's twin kernel, if it has one.
static double run(Side *s, const Case *c, unsigned char **out, unsigned times, int twin) {
    twin = twin && c->twin;
    CudaPipe *p = pipe_for(s, twin ? c->twin : c->kernel);
    const unsigned *grid = twin ? c->twin_grid : c->grid;
    const void *push = twin ? (const void *)c->twin_push : (const void *)c->push;
    const size_t psize = twin ? c->twin_psize : c->psize;
    CudaBuf *b[MAX_ARGS];
    for (unsigned i = 0; i < c->nargs; i++) {
        b[i] = cuda_create_buffer(s->ctx, c->bytes[i]);
        if (!b[i]) fail("device allocation");
        cuda_upload(s->ctx, b[i], c->data[i], c->bytes[i]);
    }
    unsigned block[3] = {c->block, 1, 1};
    double best = 1e30;
    for (int k = 0; k < (times > 1 ? 4 : 1); k++) {
        struct timespec a, z;
        clock_gettime(CLOCK_MONOTONIC, &a);
        CudaCmd *cmd = cuda_begin_command(s->ctx);
        const unsigned nargs = !twin && c->ref_nargs ? c->ref_nargs : c->nargs;
        for (unsigned i = 0; i < times; i++) cuda_dispatch(cmd, p, grid, block, b, nargs, push, psize, 0);
        cuda_commit_and_wait(cmd);
        clock_gettime(CLOCK_MONOTONIC, &z);
        if (*cuda_last_error()) {
            fprintf(stderr, "%s%s\n", c->what, s->n_opts ? " (ZINC_DPP_CHECK build: a lane exchange ran with inactive lanes?)" : "");
            fail("launch");
        }
        const double per = ((z.tv_sec - a.tv_sec) * 1e6 + (z.tv_nsec - a.tv_nsec) / 1e3) / times;
        if ((k > 0 || times == 1) && per < best) best = per; // the first of four warms up
    }
    for (unsigned i = 0; i < c->nargs; i++) {
        if (out) cuda_download(s->ctx, b[i], out[i], c->bytes[i]);
        cuda_free_buffer(b[i]);
    }
    return best;
}

static Case cases[64];
static unsigned ncases;
static Case *add(const char *kernel, unsigned gx, unsigned gy, unsigned block, const void *push, size_t psize, int timed) {
    Case *c = &cases[ncases++];
    memset(c, 0, sizeof *c);
    c->kernel = kernel; c->grid[0] = gx; c->grid[1] = gy; c->grid[2] = 1; c->block = block;
    memcpy(c->push, push, psize); c->psize = psize; c->timed = timed;
    return c;
}
static void arg(Case *c, void *data, size_t bytes) { c->data[c->nargs] = data; c->bytes[c->nargs++] = bytes; }

static void build_cases(void) {
    // qwen4_qsa_score: decode rows at 239K, 4 heads and 1; a verify straddling
    // the first selecting position; a 4K pair.
    const struct { unsigned base, rows, heads; int timed; } qs[] = {
        {239133, 1, 4, 1}, {239133, 4, 4, 1}, {239133, 1, 1, 0}, {2045, 8, 3, 0}, {4090, 2, 2, 0}};
    for (unsigned i = 0; i < sizeof qs / sizeof qs[0]; i++) {
        const unsigned stride = 65536, blocks = (qs[i].base + qs[i].rows) / 4;
        QsaScorePush pc = {0, qs[i].base, qs[i].heads, stride, 4, 512, 1.0f / sqrtf(128.0f)};
        Case *c = add("qwen4_qsa_score", (blocks + 31) / 32, qs[i].rows, 256, &pc, sizeof pc, qs[i].timed);
        size_t by;
        void *d = floats((size_t)qs[i].rows * qs[i].heads * 128, 1.0f, &by); arg(c, d, by);
        d = f16s((size_t)stride * 128, &by); arg(c, d, by);
        d = guards((size_t)qs[i].rows * stride, &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "qsa_score %u row(s) at %u, %u heads", qs[i].rows, qs[i].base, qs[i].heads);
    }
    // qwen4_mtp_input: a draft (one token) and a catch-up (four), eight parts
    // per token. Main's kernel ignores the parts: each writes every value.
    const struct { unsigned T, h0_row, h_row; int timed; } mi[] = {{1, 2, 0, 1}, {4, 1, 3, 1}, {3, 0, 0, 0}};
    for (unsigned i = 0; i < sizeof mi / sizeof mi[0]; i++) {
        const unsigned n = 2048, hc = 4, hn = n * hc, T = mi[i].T;
        MtpInPush pc = {n, hc, mi[i].h0_row, mi[i].h_row, 1e-6f};
        Case *c = add("qwen4_mtp_input", T, 8, 256, &pc, sizeof pc, mi[i].timed);
        size_t by;
        void *d = floats((size_t)T * n, 1.0f, &by); arg(c, d, by);
        d = floats((size_t)(mi[i].h0_row + 1) * hn, 1.0f, &by); arg(c, d, by);
        d = floats((size_t)(mi[i].h_row + T) * hn, 1.0f, &by); arg(c, d, by);
        d = floats(n, 1.0f, &by); arg(c, d, by);
        d = floats(hn, 1.0f, &by); arg(c, d, by);
        d = guards((size_t)T * hn * 2, &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "mtp_input T=%u", T);
    }
    // qwen4_hc_up_mix: decode and a 3-token verify, Q8_0 and BF16, 4 and 5 streams.
    const struct { unsigned T, hc, wtype; int timed; } um[] = {{1, 4, 0, 1}, {1, 4, 1, 1}, {3, 4, 0, 0}, {1, 5, 1, 0}};
    for (unsigned i = 0; i < sizeof um / sizeof um[0]; i++) {
        const unsigned n = 2048, rank = 256, stride = rank + um[i].hc;
        UpMixPush pc = {n, um[i].hc, rank, stride, um[i].wtype};
        Case *c = add("qwen4_hc_up_mix", n / 8, um[i].T, 256, &pc, sizeof pc, um[i].timed);
        size_t by;
        void *d = um[i].wtype ? bf16((size_t)um[i].hc * n * rank, &by) : q8_0((size_t)um[i].hc * n, rank, &by); arg(c, d, by);
        d = floats((size_t)um[i].T * stride, 2.0f, &by); arg(c, d, by);
        d = floats((size_t)um[i].T * um[i].hc * n, 1.0f, &by); arg(c, d, by);
        d = guards((size_t)um[i].T * n, &by); arg(c, d, by);
        d = floats((size_t)um[i].T * n, 1.0f, &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "hc_up_mix %s T=%u hc=%u", um[i].wtype ? "BF16" : "Q8_0", um[i].T, um[i].hc);
    }
    // dmmv_q8_0_fast at 64 threads (decode), acc_mode 1 once.
    const struct { unsigned M, K, T, acc; int timed; } q8[] = {{2048, 8192, 1, 0, 1}, {12288, 2048, 1, 0, 1}, {2048, 2048, 1, 1, 1}, {512, 4096, 3, 0, 0}};
    for (unsigned i = 0; i < sizeof q8 / sizeof q8[0]; i++) {
        DmmvPush pc = {q8[i].M, q8[i].K, 0, 0, 0, q8[i].acc};
        Case *c = add("dmmv_q8_0_fast", q8[i].M, q8[i].T, 64, &pc, sizeof pc, q8[i].timed);
        size_t by;
        void *d = q8_0(q8[i].M, q8[i].K, &by); arg(c, d, by);
        d = floats((size_t)q8[i].T * q8[i].K, 1.0f, &by); arg(c, d, by);
        d = q8[i].acc ? floats((size_t)q8[i].T * q8[i].M, 1.0f, &by) : guards((size_t)q8[i].T * q8[i].M, &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "q8_0_fast M=%u K=%u T=%u%s", q8[i].M, q8[i].K, q8[i].T, q8[i].acc ? " acc" : "");
    }
    // dmmv_bf16 at 256 threads: the aligned path and a K that is not a multiple of 8.
    const struct { unsigned M, K, T; int timed; } bf[] = {{2048, 2048, 1, 1}, {4096, 2048, 1, 1}, {300, 2046, 2, 0}};
    for (unsigned i = 0; i < sizeof bf / sizeof bf[0]; i++) {
        DmmvPush pc = {bf[i].M, bf[i].K, 0, 0, 0, 0};
        Case *c = add("dmmv_bf16", bf[i].M, bf[i].T, 256, &pc, sizeof pc, bf[i].timed);
        size_t by;
        void *d = bf16((size_t)bf[i].M * bf[i].K, &by); arg(c, d, by);
        d = floats((size_t)bf[i].T * bf[i].K, 1.0f, &by); arg(c, d, by);
        d = guards((size_t)bf[i].T * bf[i].M, &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "bf16 M=%u K=%u T=%u", bf[i].M, bf[i].K, bf[i].T);
    }
    // moe_router_topk: decode (one token) and a 4-token verify that also
    // writes the grouped-expert table. counter and group[1] start and end at 0.
    const struct { unsigned T, group_t; int timed; } rt[] = {{1, 0, 1}, {4, 4, 1}, {8, 8, 0}};
    for (unsigned i = 0; i < sizeof rt / sizeof rt[0]; i++) {
        const unsigned E = 256, K = 2048, k = 8;
        RouterTopkPush pc = {E, K, k, rt[i].group_t};
        Case *c = add("moe_router_topk", E / 4, rt[i].T, 128, &pc, sizeof pc, rt[i].timed);
        size_t by;
        void *d = floats((size_t)E * K, 0.03f, &by); arg(c, d, by);
        d = floats((size_t)rt[i].T * K, 1.0f, &by); arg(c, d, by);
        d = guards((size_t)rt[i].T * E, &by); arg(c, d, by);
        d = guards((size_t)rt[i].T * 2 * k, &by); arg(c, d, by);
        d = zeros(rt[i].T, &by); arg(c, d, by);
        d = zeros(4 + 4 * 256, &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "router_topk T=%u group_t=%u", rt[i].T, rt[i].group_t);
    }
    // dmmv_q4k_experts_down_grouped here against dmmv_q4k_experts_down_wave_t
    // in the reference: a verify's rows grouped by expert with the router's
    // table, built here from routing rows that share experts across tokens.
    const struct { unsigned T, E; int timed; } dg[] = {{4, 24, 1}, {3, 12, 0}, {8, 40, 0}, {2, 9, 0}};
    for (unsigned i = 0; i < sizeof dg / sizeof dg[0]; i++) {
        const unsigned M = 2048, K = 512, NU = 8, T = dg[i].T, E = dg[i].E, slice = M * (K / 256) * 144;
        ExpertsWavePush pc = {M, K, slice, 0, NU, 1};
        Case *c = add("dmmv_q4k_experts_down_wave_t", M / 8, T, 256, &pc, sizeof pc, dg[i].timed);
        ExpertsGroupPush tp = {M, K, slice, 0, NU, 1, T};
        c->twin = "dmmv_q4k_experts_down_grouped";
        c->twin_grid[0] = M / 8; c->twin_grid[1] = 1; c->twin_grid[2] = 1;
        memcpy(c->twin_push, &tp, sizeof tp); c->twin_psize = sizeof tp;
        c->ref_nargs = 6;
        size_t by;
        void *d = q4k((size_t)E * M * (K / 256), &by); arg(c, d, by);
        d = floats((size_t)T * (NU + 1) * K, 1.0f, &by); arg(c, d, by);
        d = floats((size_t)T * M, 1.0f, &by); arg(c, d, by);
        // Routing rows: NU distinct experts of E per token, weights after the ids.
        unsigned *rt = zeros((size_t)T * 2 * NU, &by);
        unsigned *tab = NULL; size_t tby;
        tab = zeros(4 + 4 * 64, &tby);
        unsigned cnt[256] = {0}, pairs[256][8];
        for (unsigned t = 0; t < T; t++) {
            for (unsigned s2 = 0; s2 < NU; s2++) {
                unsigned id, dup;
                do { id = rnd() % E; dup = 0; for (unsigned q = 0; q < s2; q++) dup |= rt[t * 2 * NU + q] == id; } while (dup);
                rt[t * 2 * NU + s2] = id;
                const float w = 0.05f + 0.2f * (rnd() & 0xffff) / 65536.0f;
                memcpy(&rt[t * 2 * NU + NU + s2], &w, 4);
                pairs[id][cnt[id]++] = t * NU + s2;
            }
        }
        unsigned U = 0;
        for (unsigned e = 0; e < E; e++) {
            if (!cnt[e]) continue;
            unsigned p0 = 0, p1 = 0;
            for (unsigned q = 0; q < cnt[e]; q++) { if (q < 4) p0 |= pairs[e][q] << (8 * q); else p1 |= pairs[e][q] << (8 * (q - 4)); }
            unsigned *te = tab + 4 + 4 * U++;
            te[0] = e; te[1] = cnt[e]; te[2] = p0; te[3] = p1;
        }
        tab[0] = U;
        arg(c, rt, by);
        d = q8_0(M, K, &by); arg(c, d, by);
        d = floats(T, 1.0f, &by); arg(c, d, by);
        arg(c, tab, tby);
        snprintf(c->what, sizeof c->what, "experts_down_grouped T=%u U=%u (twin)", T, U);
    }
    // attention_split_list over a QSA-style key list, F32 and Q8 caches.
    const struct { unsigned hd, heads, kv, seq, n, splits; int q8, timed; } at[] = {
        {256, 16, 2, 240000, 2560, 20, 1, 1}, {256, 16, 2, 240000, 2560, 20, 0, 1}, {128, 8, 2, 5000, 700, 6, 1, 0}, {256, 16, 2, 3000, 37, 2, 0, 0}};
    for (unsigned i = 0; i < sizeof at / sizeof at[0]; i++) {
        const unsigned chunk = (at[i].n + at[i].splits - 1) / at[i].splits;
        AttnSplitPush pc = {at[i].hd, at[i].heads, at[i].kv, at[i].seq, 0, 0, chunk, at[i].splits, 0, 0, 0, 1 + at[i].n};
        Case *c = add(at[i].q8 ? "attention_split_list_q8kv" : "attention_split_list", at[i].kv, at[i].splits, 256, &pc, sizeof pc, at[i].timed);
        c->grid[2] = 1;
        size_t by;
        void *d = floats((size_t)at[i].heads * at[i].hd, 1.0f, &by); arg(c, d, by);
        const size_t cache = (size_t)at[i].seq * at[i].kv * at[i].hd;
        for (int kv = 0; kv < 2; kv++) { d = at[i].q8 ? kv_q8(cache / 32, &by) : floats(cache, 1.0f, &by); arg(c, d, by); }
        unsigned *list = zeros(1 + at[i].n, &by);
        list[0] = at[i].n;
        for (unsigned j = 0; j < at[i].n; j++) list[1 + j] = (unsigned)(((unsigned long long)j * at[i].seq) / at[i].n) + (rnd() % 3);
        arg(c, list, by);
        d = guards((size_t)at[i].heads * at[i].splits * (at[i].hd + 2), &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "attn_split_list%s hd=%u keys=%u", at[i].q8 ? "_q8kv" : "", at[i].hd, at[i].n);
    }
    // attention_split and its Q8 twin over the first seq_len keys.
    const struct { unsigned hd, heads, kv, seq, splits; int q8, timed; } an[] = {
        {256, 16, 2, 4351, 8, 0, 1}, {256, 16, 2, 4351, 8, 1, 1}, {128, 8, 2, 1000, 3, 0, 0}, {256, 16, 2, 37, 2, 1, 0}};
    for (unsigned i = 0; i < sizeof an / sizeof an[0]; i++) {
        const unsigned chunk = (an[i].seq + an[i].splits - 1) / an[i].splits;
        AttnSplitPush pc = {an[i].hd, an[i].heads, an[i].kv, an[i].seq, 0, 0, chunk, an[i].splits, 0, 0, 0, 0};
        Case *c = add(an[i].q8 ? "attention_split_q8kv" : "attention_split", an[i].kv, an[i].splits, 256, &pc, sizeof pc, an[i].timed);
        size_t by;
        void *d = floats((size_t)an[i].heads * an[i].hd, 1.0f, &by); arg(c, d, by);
        const size_t cache = (size_t)an[i].seq * an[i].kv * an[i].hd;
        for (int kv = 0; kv < 2; kv++) { d = an[i].q8 ? kv_q8(cache / 32, &by) : floats(cache, 1.0f, &by); arg(c, d, by); }
        d = guards((size_t)an[i].heads * an[i].splits * (an[i].hd + 2), &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "attn_split%s hd=%u keys=%u", an[i].q8 ? "_q8kv" : "", an[i].hd, an[i].seq);
    }
    // kv_cache_write_q8: one warp per 32-value block.
    const struct { unsigned kv_dim, dst; int timed; } kw[] = {{512, 0, 1}, {1024, 4096, 0}};
    for (unsigned i = 0; i < sizeof kw / sizeof kw[0]; i++) {
        KvWritePush pc = {kw[i].kv_dim, kw[i].dst};
        Case *c = add("kv_cache_write_q8", (kw[i].kv_dim + 63) / 64, 1, 64, &pc, sizeof pc, kw[i].timed);
        size_t by;
        const size_t blocks = (kw[i].dst + kw[i].kv_dim) / 32;
        void *d = floats(kw[i].kv_dim, 2.0f, &by); arg(c, d, by);
        d = kv_q8(blocks, &by); arg(c, d, by);
        d = floats(kw[i].kv_dim, 2.0f, &by); arg(c, d, by);
        d = kv_q8(blocks, &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "kv_cache_write_q8 kv_dim=%u", kw[i].kv_dim);
    }
    // The fused Qwen4 SSM step, decode (MODE 0), history (1) and ping-pong (2)
    // verifies, with gn_flags bit 2: this tree's scan that loads ahead of use,
    // which the reference ignores. Ring offsets 0-2, F32 and F16 weights.
    const struct { unsigned mode, T, off, f16, per_head; int timed; } sf[] = {
        {0, 1, 2, 0, 0, 1}, {2, 4, 1, 0, 0, 1}, {1, 3, 0, 1, 1, 0}, {0, 4, 0, 1, 0, 0}, {2, 8, 2, 0, 1, 0}};
    for (unsigned i = 0; i < sizeof sf / sizeof sf[0]; i++) {
        const unsigned G = 16, D = 128, H = 2 * G, DI = H * D, CC = 2 * G * D + DI, T = sf[i].T;
        const size_t S = (size_t)H * D * D;
        SsmFusedPush pc = {CC, 4, sf[i].f16, sf[i].off, H, DI, D, G, sf[i].f16, sf[i].f16, 2u | sf[i].per_head | 4u, T};
        static const char *names[] = {"ssm_decode_fused", "ssm_decode_fused_history", "ssm_decode_fused_pp"};
        Case *c = add(names[sf[i].mode], G, 1, 512, &pc, sizeof pc, sf[i].timed);
        size_t by;
        void *d = floats((size_t)T * CC, 1.0f, &by); arg(c, d, by);
        d = sf[i].f16 ? f16s((size_t)CC * 4, &by) : floats((size_t)CC * 4, 0.5f, &by); arg(c, d, by);
        d = floats((size_t)3 * CC, 1.0f, &by); arg(c, d, by);
        d = sf[i].f16 ? f16s(H, &by) : floats(H, 0.5f, &by); arg(c, d, by);
        d = floats((size_t)T * H, 1.0f, &by); arg(c, d, by);
        d = floats((size_t)T * H, 1.0f, &by); arg(c, d, by);
        d = sf[i].f16 ? f16s(H, &by) : floats(H, 0.5f, &by); arg(c, d, by);
        d = floats(S, 0.1f, &by); arg(c, d, by);
        d = floats((size_t)T * DI, 1.0f, &by); arg(c, d, by);
        d = floats(sf[i].per_head ? DI : D, 1.0f, &by); arg(c, d, by);
        d = guards((size_t)T * DI, &by); arg(c, d, by);
        if (sf[i].mode == 2) {
            d = guards(S, &by); arg(c, d, by);
            d = guards((size_t)T * (3 * G * D + 2 * G), &by); arg(c, d, by);
        }
        if (sf[i].mode != 0)
            for (int h = 0; h < 7; h++) { d = guards((size_t)3 * CC, &by); arg(c, d, by); }
        if (sf[i].mode == 1)
            for (int h = 0; h < 7; h++) { d = guards(S, &by); arg(c, d, by); }
        snprintf(c->what, sizeof c->what, "%s T=%u off=%u%s", names[sf[i].mode], T, sf[i].off, sf[i].f16 ? " f16" : "");
    }
    // rms_norm: one block of 256 per token.
    const struct { unsigned N, T; int timed; } rn[] = {{2048, 1, 1}, {2048, 5, 0}, {8192, 2, 0}};
    for (unsigned i = 0; i < sizeof rn / sizeof rn[0]; i++) {
        RmsPush pc = {rn[i].N, 1e-6f};
        Case *c = add("rms_norm", rn[i].T, 1, 256, &pc, sizeof pc, rn[i].timed);
        size_t by;
        void *d = floats((size_t)rn[i].T * rn[i].N, 3.0f, &by); arg(c, d, by);
        d = floats(rn[i].N, 1.0f, &by); arg(c, d, by);
        d = guards((size_t)rn[i].T * rn[i].N, &by); arg(c, d, by);
        snprintf(c->what, sizeof c->what, "rms_norm N=%u T=%u", rn[i].N, rn[i].T);
    }
}

// dmmv_bf16 at 48 threads in the ZINC_DPP_CHECK build: its block sum then
// exchanges lanes with 16 of the second warp's 32 lanes inactive.
static int trap_test(void) {
    static const char *check[] = {"-DZINC_DPP_CHECK"};
    CudaCtx *ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    CudaPipe *p = cuda_create_pipeline(ctx, source("src/shaders/cuda/kernels.cu"), "dmmv_bf16", check, 1);
    if (!p) fail("dmmv_bf16");
    const unsigned M = 64, K = 2048;
    DmmvPush pc = {M, K, 0, 0, 0, 0};
    size_t bytes[3];
    void *data[3] = {bf16((size_t)M * K, &bytes[0]), floats(K, 1.0f, &bytes[1]), guards(M, &bytes[2])};
    CudaBuf *b[3];
    for (int i = 0; i < 3; i++) {
        if (!(b[i] = cuda_create_buffer(ctx, bytes[i]))) fail("device allocation");
        cuda_upload(ctx, b[i], data[i], bytes[i]);
    }
    unsigned grid[3] = {M, 1, 1}, block[3] = {48, 1, 1};
    CudaCmd *cmd = cuda_begin_command(ctx);
    cuda_dispatch(cmd, p, grid, block, b, 3, &pc, sizeof pc, 0);
    cuda_commit_and_wait(cmd);
    if (!*cuda_last_error()) {
        printf("TRAP_TEST FAIL: a 48-thread dmmv_bf16 ran to completion in the ZINC_DPP_CHECK build\n");
        return 1;
    }
    printf("TRAP_TEST PASS: the ZINC_DPP_CHECK build stopped a partial-warp exchange (%s)\n", cuda_last_error());
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--trap-test")) return trap_test();
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path, or --trap-test.\n"); return 2; }
    static const char *check[] = {"-DZINC_DPP_CHECK"};
    char *src = source("src/shaders/cuda/kernels.cu");
    Side ref = {.ctx = cuda_init(0), .src = source(argv[1])}, cur = {.ctx = cuda_init(0), .src = src},
         chk = {.ctx = cuda_init(0), .src = src, .opts = check, .n_opts = 1};
    if (!ref.ctx || !cur.ctx || !chk.ctx) fail("GPU init");
    build_cases();
    for (unsigned i = 0; i < ncases; i++) {
        const Case *c = &cases[i];
        unsigned char *a[MAX_ARGS], *b[MAX_ARGS], *d[MAX_ARGS];
        for (unsigned k = 0; k < c->nargs; k++) { a[k] = host(c->bytes[k]); b[k] = host(c->bytes[k]); d[k] = host(c->bytes[k]); }
        run(&ref, c, a, 1, 0);
        run(&cur, c, b, 1, 1);
        run(&chk, c, d, 1, 1);
        for (unsigned k = 0; k < c->nargs; k++) {
            for (int v = 0; v < 2; v++) {
                const unsigned char *x = v ? d[k] : b[k];
                if (memcmp(a[k], x, c->bytes[k])) {
                    size_t j = 0;
                    while (a[k][j] == x[j]) j++;
                    fprintf(stderr, "%s%s: buffer %u differs first at byte %zu\n", c->what, v ? " (ZINC_DPP_CHECK build)" : "", k, j);
                    fail("this tree differs from the reference");
                }
            }
            free(a[k]); free(b[k]); free(d[k]);
        }
    }
    printf("PASS: %u cases; every buffer matches the reference word for word, as built and with ZINC_DPP_CHECK (no lane exchange ran with inactive lanes)\n", ncases);

    printf("\nmicroseconds per launch, 400 back to back: reference -> this tree\n");
    for (unsigned i = 0; i < ncases; i++) {
        if (!cases[i].timed) continue;
        const double a = run(&ref, &cases[i], NULL, 400, 0), b = run(&cur, &cases[i], NULL, 400, 1);
        printf("  %-40s %8.2f -> %8.2f  (%.2fx)\n", cases[i].what, a, b, a / b);
    }
    return 0;
}
