// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_slot_chain.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-slot-chain
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-slot-chain [reps]
//
// A Qwen4 multi-slot decode pass (2..8 rows) launches several of its
// kernels early, beside the launch that writes their input: the early
// kernel's blocks wait for the producer's blocks to count themselves done
// (zinc_chain_wait / zinc_chain_signal in kernels.cu). Each early or counting
// kernel is a twin of a plain one that computes the same words. This runs
// both on the same random inputs at Qwen4 35B-A3B's shapes and compares every
// output word for word:
//   rows   ssm_decode_fused_rows  /  ssm_decode_fused_rows_nt{,_sig,_wait,_wait_sig},
//          prefetch on and off; the output, every slot's state and conv ring
//   proj   dmmv_q8_0_btok<B>_r4_tr, dmmv_q8_0_btok8_r4x4  /  their _chain forms, each flag
//   router moe_router_topk_bf16  /  _wait
//   down   dmmv_q4k_experts_down_grouped_v2  /  _sig (after the router and gate/up)
//   mixer  qwen4_hc_norm_down_up_tok<B>_{q8,bf16}  /  _xw, the signal, and the
//          BF16 _rr forms (the down projection's rows in registers), _rr_xw
//   multi4 dmmv_multi4_btok<B>_tr_wait, dmmv_multi4_btok8_x4_wait  /  _wait_sig
// with every wait already met, and the counts each signalling kernel leaves.
// Then it runs the pass's real early launches (hipExtAnyOrderLaunch) against
// the same kernels launched in order, several times each at 4 and 8 rows:
//   input projections -> SSM step -> out projection, all early;
//   expert down -> the next (Q8_0) mixer's launch, early;
//   the FFN mixer's launch (plain and _rr) -> the router, early;
//   the FFN sublayer as a pass runs it: the FFN mixer's launch -> router
//   (early) -> gate/up -> down -> the next mixer's launch (early), plain and
//   _rr FFN mixer;
//   a 2..4-row verify's SSM layer: the input projections -> the SSM step,
//   early (ssm_decode_fused_pp_wait).
// A wait that gives up (zinc_chain_wait's flag) fails the run. Last, it times
// the BF16 fused mixer launch per row count, plain against _rr.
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
typedef struct { HcPush c; DmmvPush d; UpMixPush u; unsigned p_blocks, ticket_base, norm_target, done_target, signal; } NormDownUpPush;
typedef struct { NormDownUpPush p; unsigned x_target; } NormDownUpXPush;
typedef struct { unsigned n_experts, K, k, group_t; } RouterTopkPush;
typedef struct { RouterTopkPush r; unsigned target; } RouterTopkWaitPush;
typedef struct { unsigned M, K, slice_a, slice_b, n_used, sh_rows, T; } ExpertsGroupPush;
typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset, dt_rank, d_inner, d_state, n_group, ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok;
} SsmPush;
typedef struct { SsmPush base; unsigned conv_stride, state_stride, slot[8], offset[8]; } SsmRowsPush;
typedef struct { SsmRowsPush r; unsigned target; } SsmRowsChainPush;
typedef struct { unsigned K, rows[4], types[4]; } MultiPush;
typedef struct { MultiPush p; unsigned target; } MultiWaitPush;
typedef struct { SsmPush p; unsigned n_replay, target; } SsmPpWaitPush;

// Qwen4 35B-A3B: hidden 2048, 16 groups of 128 (32 value heads), 8,192 conv
// channels, 256 experts (8 used) of 512, shared expert 512, hc 4 / rank 256.
enum { NE = 2048, NG = 16, DS = 128, DI = 4096, CC = 8192, DTR = 32, SLOTS = 8 };
enum { E = 256, NU = 8, EF = 512, SF = 512, HC = 4, RANK = 256, STRIDE = 260, HN = HC * NE };
enum { SST = 2 * NG * DS * DS, CST = 3 * CC, RR_ROWS = 2 };  // kZincHcRrRows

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
static CudaPipe *pipef(const char *fmt, unsigned b, const char *suffix) {
    char name[96];
    snprintf(name, sizeof name, fmt, b, suffix);
    return pipe(name);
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
static void fill_f32(CudaBuf *b, size_t n, float s) {
    float *h = host(n * 4);
    for (size_t i = 0; i < n; i++) h[i] = rf(s);
    put(b, h, n * 4);
    free(h);
}
static void fill_bf16(CudaBuf *b, size_t n, float s) {
    uint16_t *h = host(n * 2);
    for (size_t i = 0; i < n; i++) h[i] = bf16_of(rf(s));
    put(b, h, n * 2);
    free(h);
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
static CudaBuf *q4k_weights(size_t blocks) {
    unsigned char *v = host(blocks * 144);
    for (size_t b = 0; b < blocks; b++) {
        const uint16_t d = half_of(0.0005f + (float)(rnd() % 1000u) * 2e-6f), m = half_of(0.0002f + (float)(rnd() % 1000u) * 1e-6f);
        v[b * 144] = (unsigned char)(d & 0xff); v[b * 144 + 1] = (unsigned char)(d >> 8);
        v[b * 144 + 2] = (unsigned char)(m & 0xff); v[b * 144 + 3] = (unsigned char)(m >> 8);
        for (int i = 4; i < 144; i++) v[b * 144 + i] = (unsigned char)rnd();
    }
    CudaBuf *buf = buffer(blocks * 144);
    put(buf, v, blocks * 144);
    free(v);
    return buf;
}

// A set of output words, read back from the device.
typedef struct { uint32_t *w[12]; size_t n[12]; const char *name[12]; unsigned k; } Words;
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

static CudaBuf *chain;
static void chain_reset(unsigned count) {
    uint32_t c[64] = {0};
    c[0] = count;
    put(chain, c, sizeof c);
}
static uint32_t chain_word(unsigned i) {
    uint32_t c[64];
    cuda_download(ctx, chain, c, sizeof c);
    return c[i];
}
// Compare got against ref word for word; expect_count, when nonzero, is the
// count the signalling launches must leave. chain word 2 is set by a wait
// that gave up.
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
    const int count_bad = expect_count != 0 && count != expect_count;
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
static void launch(CudaCmd *cmd, CudaPipe *p, unsigned gx, unsigned gy, unsigned bx, CudaBuf **bufs, unsigned n, const void *push, size_t size,
                   int early) {
    const uint32_t grid[3] = {gx, gy, 1}, blk[3] = {bx, 1, 1};
    if (early) rocm_dispatch_unordered(cmd, p, grid, blk, bufs, n, push, size, 0);
    else cuda_dispatch(cmd, p, grid, blk, bufs, n, push, size, 0);
}
static void run1(CudaPipe *p, unsigned gx, unsigned gy, unsigned bx, CudaBuf **bufs, unsigned n, const void *push, size_t size) {
    CudaCmd *cmd = cuda_begin_command(ctx);
    launch(cmd, p, gx, gy, bx, bufs, n, push, size, 0);
    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
}

// ---- shared device state ----
static CudaBuf *ck, *dtb, *sa, *nw, *state, *conv, *qkv, *al, *be, *zz, *gn;
static CudaBuf *wq, *wz, *wa, *wb, *wo, *xin, *yo;
static float *h_state, *h_conv;
static const unsigned slot_perm[8] = {3, 0, 5, 1, 7, 2, 6, 4};

static SsmRowsPush rows_push(unsigned B, unsigned gnf) {
    SsmRowsPush p;
    memset(&p, 0, sizeof p);
    p.base = (SsmPush){CC, 4, 0, 0, DTR, DI, DS, NG, 0, 0, gnf, 1};
    p.conv_stride = CST;
    p.state_stride = SST;
    for (unsigned r = 0; r < B; r++) {
        p.slot[r] = slot_perm[r];
        p.offset[r] = rnd() % 3u;
    }
    return p;
}
static void ssm_inputs(unsigned B) {
    fill_f32(qkv, (size_t)B * CC, 1e-3f);
    fill_f32(al, (size_t)B * DTR, 2e-3f);
    fill_f32(be, (size_t)B * DTR, 2e-3f);
    fill_f32(zz, (size_t)B * DI, 1e-3f);
}
static void ssm_reset(void) {
    put(state, h_state, (size_t)SLOTS * SST * 4);
    put(conv, h_conv, (size_t)SLOTS * CST * 4);
    fill_byte(gn, 0xff, (size_t)8 * DI * 4);
}
static void ssm_take(Words *o, unsigned B) {
    take(o, gn, (size_t)B * DI, "out");
    take(o, state, (size_t)SLOTS * SST, "state");
    take(o, conv, (size_t)SLOTS * CST, "conv");
}

static void check_rows(void) {
    CudaPipe *plain = pipe("ssm_decode_fused_rows");
    const char *names[4] = {"ssm_decode_fused_rows_nt", "ssm_decode_fused_rows_nt_sig", "ssm_decode_fused_rows_nt_wait", "ssm_decode_fused_rows_nt_wait_sig"};
    CudaPipe *twin[4];
    for (int v = 0; v < 4; v++) twin[v] = pipe(names[v]);
    const unsigned bs[3] = {2, 5, 8};
    for (unsigned bi = 0; bi < 3; bi++)
        for (unsigned rep = 0; rep < g_reps; rep++) {
            const unsigned B = bs[bi];
            ssm_inputs(B);
            SsmRowsPush rp = rows_push(B, 2);
            Words ref = {0};
            ssm_reset();
            CudaBuf *a[] = {qkv, ck, conv, dtb, al, be, sa, state, zz, nw, gn};
            run1(plain, NG, B, 512, a, 11, &rp, sizeof rp);
            ssm_take(&ref, B);
            for (int v = 0; v < 8; v++) {  // the four twins, prefetch on (gn_flags 6) and off (2)
                chain_reset(0);
                ssm_reset();
                SsmRowsChainPush cp = {rp, 0};
                cp.r.base.gn_flags = v < 4 ? 6 : 2;
                CudaBuf *b[] = {qkv, ck, conv, dtb, al, be, sa, state, zz, nw, gn, chain};
                run1(twin[v & 3], NG, B, 512, b, 12, &cp, sizeof cp);
                Words got = {0};
                ssm_take(&got, B);
                char w[128];
                snprintf(w, sizeof w, "rows B=%u rep %u %s%s", B, rep, names[v & 3], v < 4 ? "" : " (no prefetch)");
                report(w, &ref, &got, (v & 1) ? NG * B : 0);
                drop(&got);
            }
            drop(&ref);
        }
}

static void proj_pipes(unsigned B, CudaPipe **plain, CudaPipe **twin, unsigned *grid, unsigned *blk) {
    if (B == 8) {
        *plain = pipe("dmmv_q8_0_btok8_r4x4");
        *twin = pipe("dmmv_q8_0_btok8_r4x4_chain");
        *grid = NE / 16;
        *blk = 256;
    } else {
        *plain = pipef("dmmv_q8_0_btok%u_r4_tr%s", B, "");
        *twin = pipef("dmmv_q8_0_btok%u_r4_tr%s", B, "_chain");
        *grid = NE / 4;
        *blk = 64;
    }
}
static void check_proj(void) {
    for (unsigned B = 2; B <= 8; B++) {
        CudaPipe *plain, *twin;
        unsigned grid, blk;
        proj_pipes(B, &plain, &twin, &grid, &blk);
        fill_f32(gn, (size_t)B * DI, 1e-3f);
        DmmvPush p = {NE, DI, 0, 0, 0, 0};
        fill_byte(yo, 0xff, (size_t)8 * NE * 4);
        CudaBuf *a[] = {wo, gn, yo};
        run1(plain, grid, 1, blk, a, 3, &p, sizeof p);
        Words ref = {0};
        take(&ref, yo, (size_t)B * NE, "y");
        for (unsigned fl = 0; fl < 4; fl++) {
            chain_reset(0);
            fill_byte(yo, 0xff, (size_t)8 * NE * 4);
            DmmvChainPush cp = {p, 0, fl};
            CudaBuf *b[] = {wo, gn, yo, chain};
            run1(twin, grid, 1, blk, b, 4, &cp, sizeof cp);
            Words got = {0};
            take(&got, yo, (size_t)B * NE, "y");
            char w[96];
            snprintf(w, sizeof w, "proj B=%u flags %u", B, fl);
            report(w, &ref, &got, (fl & 2) ? grid : 0);
            drop(&got);
        }
        drop(&ref);
    }
}

// ---- MoE ----
static CudaBuf *wg, *wu, *wd, *sg, *su, *sd, *rw, *gi, *logits, *act, *gs, *rout, *counter, *group, *hid;
static CudaPipe *p_router, *p_router_wait, *p_gu, *p_down, *p_down_sig;
static unsigned gu_blocks(unsigned T) { return SF / 8 + 1 + (T * NU * EF + 7) / 8; }
static const unsigned slice_gu = EF * (NE / 256) * 144, slice_d = NE * (EF / 256) * 144;
static void router_reset(void) {
    fill_byte(group, 0, (4 + 4 * 64) * 4);
    fill_byte(rout, 0, (size_t)8 * 2 * NU * 4);
    fill_byte(logits, 0xff, (size_t)8 * E * 4);
}
static void router_take(Words *o, unsigned T) {
    take(o, logits, (size_t)T * E, "logits");
    take(o, rout, (size_t)T * 2 * NU, "routing");
    take(o, group, 4 + 4 * 64, "table");
    // Only the table's used entries are defined.
    const uint32_t used = o->w[o->k - 1][0] < 64u ? o->w[o->k - 1][0] : 64u;
    o->n[o->k - 1] = 4 + 4 * (size_t)used;
}
static void moe_front(unsigned T) {  // router, then gate/up, in order
    RouterTopkPush rp = {E, NE, NU, T};
    ExpertsGroupPush gq = {EF, NE, slice_gu, slice_gu, NU, SF, T};
    router_reset();
    fill_byte(act, 0x3f, (size_t)8 * (NU + 1) * EF * 4);
    CudaBuf *a[] = {rw, xin, logits, rout, counter, group};
    run1(p_router, E / 4, T, 128, a, 6, &rp, sizeof rp);
    CudaBuf *b[] = {wg, wu, xin, act, group, sg, su, gi, gs};
    run1(p_gu, gu_blocks(T), 1, 256, b, 9, &gq, sizeof gq);
}
static void check_router(void) {
    for (unsigned T = 2; T <= 8; T++) {
        fill_f32(xin, (size_t)T * NE, 2e-3f);
        RouterTopkPush rp = {E, NE, NU, T};
        router_reset();
        CudaBuf *a[] = {rw, xin, logits, rout, counter, group};
        run1(p_router, E / 4, T, 128, a, 6, &rp, sizeof rp);
        Words ref = {.k = 0}, got = {.k = 0};
        router_take(&ref, T);
        chain_reset(0);
        router_reset();
        const RouterTopkWaitPush wp = {rp, 0};
        CudaBuf *b[] = {rw, xin, logits, rout, counter, group, chain};
        run1(p_router_wait, E / 4, T, 128, b, 7, &wp, sizeof wp);
        router_take(&got, T);
        char w[64];
        snprintf(w, sizeof w, "router T=%u", T);
        report(w, &ref, &got, 0);
        drop(&ref);
        drop(&got);
    }
}
static void gu_take(Words *o, unsigned T) {
    take(o, act, (size_t)T * (NU + 1) * EF, "act");
    take(o, gs, T, "gate scalar");
}
static void check_down(void) {
    for (unsigned T = 2; T <= 8; T++)
        for (unsigned rep = 0; rep < g_reps; rep++) {
            fill_f32(xin, (size_t)T * NE, 2e-3f);
            float *hy = host((size_t)T * NE * 4);
            for (size_t i = 0; i < (size_t)T * NE; i++) hy[i] = rf(1e-3f);
            moe_front(T);
            ExpertsGroupPush dq = {NE, EF, slice_d, 0, NU, 1, T};
            put(hid, hy, (size_t)T * NE * 4);
            CudaBuf *a[] = {wd, act, hid, rout, sd, gs, group};
            run1(p_down, NE / 8, 1, 256, a, 7, &dq, sizeof dq);
            Words ref = {.k = 0}, got = {.k = 0};
            take(&ref, hid, (size_t)T * NE, "y");
            chain_reset(0);
            put(hid, hy, (size_t)T * NE * 4);
            CudaBuf *b[] = {wd, act, hid, rout, sd, gs, group, chain};
            run1(p_down_sig, NE / 8, 1, 256, b, 8, &dq, sizeof dq);
            take(&got, hid, (size_t)T * NE, "y");
            char w[64];
            snprintf(w, sizeof w, "down T=%u rep %u", T, rep);
            report(w, &ref, &got, NE / 8);
            drop(&ref);
            drop(&got);
            free(hy);
        }
}

// ---- the fused mixer launch ----
static CudaBuf *q_d, *q_u, *b_d, *b_u, *res, *lo, *wn, *xn, *xn16, *mixed;
static float *h_res, *h_lo;
static void hc_inputs(void) {
    for (size_t i = 0; i < (size_t)8 * HN; i++) h_res[i] = rf(1e-3f);
    for (size_t i = 0; i < (size_t)8 * STRIDE; i++) h_lo[i] = rf(1e-3f);
}
static void hc_reset(void) {
    put(res, h_res, (size_t)8 * HN * 4);
    put(lo, h_lo, (size_t)8 * STRIDE * 4);
    fill_byte(xn, 0xff, (size_t)8 * HN * 4);
    fill_byte(xn16, 0xff, (size_t)8 * HN * 2);
    fill_byte(mixed, 0xff, (size_t)8 * NE * 4);
}
static void hc_take(Words *o, unsigned B) {
    take(o, res, (size_t)B * HN, "res");
    take(o, xn, (size_t)B * HN, "xn");
    take(o, xn16, (size_t)B * HN / 2, "xn16");
    take(o, lo, (size_t)B * STRIDE, "lo");
    take(o, mixed, (size_t)B * NE, "mixed");
    take(o, hid, (size_t)B * NE, "acc");
}
// p_blocks: STRIDE / 4 rounded up for Q8_0 down weights, STRIDE for BF16,
// RR_ROWS a block in the BF16 _rr forms (rr only with bf16).
static unsigned hc_pblocks(int bf16, int rr) { return !bf16 ? (STRIDE + 3) / 4 : rr ? (STRIDE + RR_ROWS - 1) / RR_ROWS : STRIDE; }
static unsigned hc_grid(unsigned B, int bf16, int rr) { return 4 * B + hc_pblocks(bf16, rr) + NE / 8; }
static NormDownUpPush hc_push(unsigned B, int bf16, int rr, unsigned base, unsigned ticket_base, unsigned signal) {
    const unsigned pb = hc_pblocks(bf16, rr);
    NormDownUpPush p = {{NE, HC, RANK, STRIDE, 1e-6f, 0}, {STRIDE, HN, 0, 0, 0, 0}, {NE, HC, RANK, STRIDE, (unsigned)bf16},
                        pb, ticket_base, base + 4 * B, base + 4 * B + pb, signal};
    return p;
}
static CudaPipe *hc_pipe(unsigned B, int bf16, const char *form) {
    char suffix[32];
    snprintf(suffix, sizeof suffix, "%s%s", bf16 ? "_bf16" : "_q8", form);
    return pipef("qwen4_hc_norm_down_up_tok%u%s", B, suffix);
}
static void hc_launch(CudaCmd *cmd, CudaPipe *p, unsigned B, int bf16, int rr, const void *push, size_t size, int early) {
    CudaBuf *a[] = {res, hid, lo, wn, xn, xn16, bf16 ? b_d : q_d, bf16 ? b_u : q_u, mixed, hid, chain};
    launch(cmd, p, hc_grid(B, bf16, rr), 1, 256, a, 11, push, size, early);
}
static void check_mixer(void) {
    static const char *form[5] = {"_xw", "", "_rr", "_rr_xw", "_rr"};
    static const char *label[5] = {"x_wait", "signal", "rr", "rr x_wait", "rr signal"};
    for (unsigned B = 2; B <= 8; B++)
        for (int bf16 = 0; bf16 < 2; bf16++)
            for (unsigned rep = 0; rep < g_reps; rep++) {
                float *hh = host((size_t)B * NE * 4);
                for (size_t i = 0; i < (size_t)B * NE; i++) hh[i] = rf(1e-3f);
                hc_inputs();
                Words ref = {0};
                chain_reset(0);
                hc_reset();
                put(hid, hh, (size_t)B * NE * 4);
                NormDownUpPush tp = hc_push(B, bf16, 0, 0, 0, 0);
                CudaCmd *cmd = cuda_begin_command(ctx);
                hc_launch(cmd, hc_pipe(B, bf16, ""), B, bf16, 0, &tp, sizeof tp, 0);
                if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                hc_take(&ref, B);
                for (int m = 0; m < (bf16 ? 5 : 2); m++) {  // Q8_0 has no _rr forms
                    const int rr = m >= 2, xw = m == 0 || m == 3, signal = m == 1 || m == 4;
                    // An x wait with its target met: the count starts at 7.
                    const unsigned base = xw ? 7 : 0;
                    chain_reset(base);
                    hc_reset();
                    put(hid, hh, (size_t)B * NE * 4);
                    NormDownUpPush p = hc_push(B, bf16, rr, base, 0, (unsigned)signal);
                    NormDownUpXPush xp = {p, base};
                    cmd = cuda_begin_command(ctx);
                    if (xw) hc_launch(cmd, hc_pipe(B, bf16, form[m]), B, bf16, rr, &xp, sizeof xp, 0);
                    else hc_launch(cmd, hc_pipe(B, bf16, form[m]), B, bf16, rr, &p, sizeof p, 0);
                    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                    Words got = {0};
                    hc_take(&got, B);
                    char w[96];
                    snprintf(w, sizeof w, "mixer B=%u %s rep %u %s", B, bf16 ? "bf16" : "q8", rep, label[m]);
                    report(w, &ref, &got, base + 4 * B + hc_pblocks(bf16, rr) + (signal ? NE / 8 : 0));
                    drop(&got);
                }
                drop(&ref);
                free(hh);
            }
}

static const MultiPush m4push = {NE, {CC, DI, DTR, DTR}, {0, 0, 1, 1}};
static void multi4_pipes(unsigned B, CudaPipe **plain, CudaPipe **wait, CudaPipe **wait_sig, unsigned *grid, unsigned *blk) {
    const unsigned blocks4 = (CC + DI + 2 * DTR) / 4;
    if (B == 8) {
        if (plain) *plain = pipe("dmmv_multi4_btok8_x4");
        *wait = pipe("dmmv_multi4_btok8_x4_wait");
        *wait_sig = pipe("dmmv_multi4_btok8_x4_wait_sig");
        *grid = (blocks4 + 3) / 4;
        *blk = 256;
    } else {
        if (plain) *plain = pipef("dmmv_multi4_btok%u_tr%s", B, "");
        *wait = pipef("dmmv_multi4_btok%u_tr%s", B, "_wait");
        *wait_sig = pipef("dmmv_multi4_btok%u_tr%s", B, "_wait_sig");
        *grid = blocks4;
        *blk = 64;
    }
}
static void multi4_take(Words *o, unsigned B) {
    take(o, qkv, (size_t)B * CC, "qkv");
    take(o, zz, (size_t)B * DI, "z");
    take(o, al, (size_t)B * DTR, "alpha");
    take(o, be, (size_t)B * DTR, "beta");
}
static void check_multi4(void) {
    for (unsigned B = 2; B <= 8; B++) {
        CudaPipe *wait, *wait_sig;
        unsigned grid, blk;
        multi4_pipes(B, NULL, &wait, &wait_sig, &grid, &blk);
        fill_f32(xin, (size_t)B * NE, 2e-3f);
        Words o[2] = {{.k = 0}, {.k = 0}};
        for (int sig = 0; sig < 2; sig++) {
            chain_reset(0);
            fill_byte(qkv, 0xff, (size_t)8 * CC * 4);
            fill_byte(zz, 0xff, (size_t)8 * DI * 4);
            MultiWaitPush wp = {m4push, 0};
            CudaBuf *a[] = {wq, wz, wa, wb, xin, qkv, zz, al, be, chain};
            run1(sig ? wait_sig : wait, grid, 1, blk, a, 10, &wp, sizeof wp);
            multi4_take(&o[sig], B);
        }
        char w[64];
        snprintf(w, sizeof w, "multi4 B=%u wait_sig", B);
        report(w, &o[0], &o[1], grid);
        drop(&o[0]);
        drop(&o[1]);
    }
}

// A verify's SSM layer (2..4 rows), its step launched early beside the input
// projections, against the layer in order.
static void check_step(void) {
    enum { VEC = 3 * NG * DS + 2 * NG };
    CudaBuf *after = buffer((size_t)SST * 4), *vec = buffer((size_t)4 * VEC * 4), *hist[7];
    for (int i = 0; i < 7; i++) hist[i] = buffer((size_t)CST * 4);
    CudaPipe *step = pipe("ssm_decode_fused_pp"), *step_wait = pipe("ssm_decode_fused_pp_wait");
    for (unsigned T = 2; T <= 4; T++) {
        const unsigned blocks = (CC + DI + 2 * DTR) / 4;
        CudaPipe *in = pipef("dmmv_multi4_btok%u_tr%s", T, ""), *in_sig = pipef("dmmv_multi4_btok%u_tr%s", T, "_wait_sig");
        for (unsigned rep = 0; rep < 4 * g_reps; rep++) {
            fill_f32(xin, (size_t)T * NE, 2e-3f);
            const SsmPush sp = {CC, 4, 0, rnd() % 3u, DTR, DI, DS, NG, 0, 0, 6, T};
            Words o[2] = {{.k = 0}, {.k = 0}};
            for (int early = 0; early < 2; early++) {
                chain_reset(0);
                ssm_reset();
                fill_byte(qkv, 0xff, (size_t)8 * CC * 4);
                fill_byte(zz, 0xff, (size_t)8 * DI * 4);
                fill_byte(after, 0xff, (size_t)SST * 4);
                fill_byte(vec, 0xff, (size_t)4 * VEC * 4);
                for (int i = 0; i < 7; i++) fill_byte(hist[i], 0xff, (size_t)CST * 4);
                CudaBuf *a[] = {wq, wz, wa, wb, xin, qkv, zz, al, be, chain};
                CudaBuf *r[21] = {qkv, ck, conv, dtb, al, be, sa, state, zz, nw, gn, after, vec};
                for (int i = 0; i < 7; i++) r[13 + i] = hist[i];
                r[20] = chain;
                CudaCmd *cmd = cuda_begin_command(ctx);
                if (!early) {
                    launch(cmd, in, blocks, 1, 64, a, 9, &m4push, sizeof m4push, 0);
                    launch(cmd, step, NG, 1, 512, r, 20, &sp, sizeof sp, 0);
                } else {
                    const MultiWaitPush ip = {m4push, 0};
                    const SsmPpWaitPush vp = {sp, 0, blocks};
                    launch(cmd, in_sig, blocks, 1, 64, a, 10, &ip, sizeof ip, 0);
                    launch(cmd, step_wait, NG, 1, 512, r, 21, &vp, sizeof vp, 1);
                }
                if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                multi4_take(&o[early], T);
                take(&o[early], gn, (size_t)T * DI, "out");
                take(&o[early], state, SST, "state");
                take(&o[early], conv, CST, "conv");
                take(&o[early], after, SST, "state after");
                take(&o[early], vec, (size_t)4 * VEC, "vectors");
                for (unsigned i = 0; i + 1 < T; i++) take(&o[early], hist[i], CST, "ring");
            }
            char w[64];
            snprintf(w, sizeof w, "early SSM step T=%u rep %u", T, rep);
            report(w, &o[0], &o[1], blocks + NG);
            drop(&o[0]);
            drop(&o[1]);
        }
    }
}

// The pass's early launches against the same work in order.
static void check_pairs(void) {
    const unsigned bs[2] = {4, 8};
    for (unsigned bi = 0; bi < 2; bi++) {
        const unsigned B = bs[bi];
        // Input projections -> SSM step -> out projection.
        CudaPipe *m4, *m4w, *m4ws, *pl, *pc;
        unsigned mg, mb, pg, pb;
        multi4_pipes(B, &m4, &m4w, &m4ws, &mg, &mb);
        proj_pipes(B, &pl, &pc, &pg, &pb);
        CudaPipe *rows = pipe("ssm_decode_fused_rows"), *rws = pipe("ssm_decode_fused_rows_nt_wait_sig");
        for (unsigned rep = 0; rep < g_reps; rep++) {
            fill_f32(xin, (size_t)B * NE, 2e-3f);
            SsmRowsPush rp = rows_push(B, 2);
            Words o[2] = {{.k = 0}, {.k = 0}};
            for (int mode = 0; mode < 2; mode++) {
                chain_reset(0);
                ssm_reset();
                fill_byte(qkv, 0xff, (size_t)8 * CC * 4);
                fill_byte(yo, 0xff, (size_t)8 * NE * 4);
                const DmmvPush p = {NE, DI, 0, 0, 0, 0};
                CudaCmd *cmd = cuda_begin_command(ctx);
                CudaBuf *a[] = {wq, wz, wa, wb, xin, qkv, zz, al, be, chain};
                CudaBuf *r[] = {qkv, ck, conv, dtb, al, be, sa, state, zz, nw, gn, chain};
                CudaBuf *y[] = {wo, gn, yo, chain};
                if (mode == 0) {
                    launch(cmd, m4, mg, 1, mb, a, 9, &m4push, sizeof m4push, 0);
                    launch(cmd, rows, NG, B, 512, r, 11, &rp, sizeof rp, 0);
                    launch(cmd, pl, pg, 1, pb, y, 3, &p, sizeof p, 0);
                } else {
                    const MultiWaitPush wp = {m4push, 0};
                    SsmRowsChainPush cp = {rp, mg};
                    cp.r.base.gn_flags = 6;
                    const DmmvChainPush dp = {p, mg + NG * B, 3};
                    launch(cmd, m4ws, mg, 1, mb, a, 10, &wp, sizeof wp, 0);
                    launch(cmd, rws, NG, B, 512, r, 12, &cp, sizeof cp, 1);
                    launch(cmd, pc, pg, 1, pb, y, 4, &dp, sizeof dp, 1);
                }
                if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                multi4_take(&o[mode], B);
                ssm_take(&o[mode], B);
                take(&o[mode], yo, (size_t)B * NE, "y");
            }
            char w[64];
            snprintf(w, sizeof w, "early SSM layer B=%u rep %u", B, rep);
            report(w, &o[0], &o[1], mg + NG * B + pg);
            drop(&o[0]);
            drop(&o[1]);
        }
        // Expert down -> the next mixer's launch (Q8_0 down weights; no _rr form).
        for (unsigned rep = 0; rep < g_reps; rep++) {
            float *hy = host((size_t)B * NE * 4);
            for (size_t i = 0; i < (size_t)B * NE; i++) hy[i] = rf(1e-3f);
            fill_f32(xin, (size_t)B * NE, 2e-3f);
            moe_front(B);
            hc_inputs();
            const ExpertsGroupPush dq = {NE, EF, slice_d, 0, NU, 1, B};
            Words o[2] = {{.k = 0}, {.k = 0}};
            for (int mode = 0; mode < 2; mode++) {
                chain_reset(0);
                hc_reset();
                put(hid, hy, (size_t)B * NE * 4);
                CudaCmd *cmd = cuda_begin_command(ctx);
                CudaBuf *a[] = {wd, act, hid, rout, sd, gs, group, chain};
                if (mode == 0) {
                    launch(cmd, p_down, NE / 8, 1, 256, a, 7, &dq, sizeof dq, 0);
                    const NormDownUpPush tp = hc_push(B, 0, 0, 0, 0, 0);
                    hc_launch(cmd, hc_pipe(B, 0, ""), B, 0, 0, &tp, sizeof tp, 0);
                } else {
                    launch(cmd, p_down_sig, NE / 8, 1, 256, a, 8, &dq, sizeof dq, 0);
                    const NormDownUpXPush xp = {hc_push(B, 0, 0, NE / 8, 0, 0), NE / 8};
                    hc_launch(cmd, hc_pipe(B, 0, "_xw"), B, 0, 0, &xp, sizeof xp, 1);
                }
                if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                hc_take(&o[mode], B);
            }
            char w[64];
            snprintf(w, sizeof w, "early mixer B=%u rep %u", B, rep);
            report(w, &o[0], &o[1], NE / 8 + 4 * B + hc_pblocks(0, 0));
            drop(&o[0]);
            drop(&o[1]);
            free(hy);
        }
        // The FFN mixer's launch (BF16, its up mix counting) -> the router, plain and _rr.
        for (int rr = 0; rr < 2; rr++)
            for (unsigned rep = 0; rep < g_reps; rep++) {
                float *hy = host((size_t)B * NE * 4);
                for (size_t i = 0; i < (size_t)B * NE; i++) hy[i] = rf(1e-3f);
                hc_inputs();
                const RouterTopkPush rp = {E, NE, NU, B};
                Words o[2] = {{.k = 0}, {.k = 0}};
                for (int mode = 0; mode < 2; mode++) {
                    chain_reset(0);
                    hc_reset();
                    put(hid, hy, (size_t)B * NE * 4);
                    router_reset();
                    const NormDownUpPush tp = hc_push(B, 1, rr, 0, 0, (unsigned)mode);
                    CudaCmd *cmd = cuda_begin_command(ctx);
                    hc_launch(cmd, hc_pipe(B, 1, rr ? "_rr" : ""), B, 1, rr, &tp, sizeof tp, 0);
                    if (mode == 0) {
                        CudaBuf *a[] = {rw, mixed, logits, rout, counter, group};
                        launch(cmd, p_router, E / 4, B, 128, a, 6, &rp, sizeof rp, 0);
                    } else {
                        const RouterTopkWaitPush wp = {rp, hc_grid(B, 1, rr)};
                        CudaBuf *a[] = {rw, mixed, logits, rout, counter, group, chain};
                        launch(cmd, p_router_wait, E / 4, B, 128, a, 7, &wp, sizeof wp, 1);
                    }
                    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                    hc_take(&o[mode], B);
                    router_take(&o[mode], B);
                }
                char w[64];
                snprintf(w, sizeof w, "early router B=%u%s rep %u", B, rr ? " rr" : "", rep);
                report(w, &o[0], &o[1], hc_grid(B, 1, rr));
                drop(&o[0]);
                drop(&o[1]);
                free(hy);
            }
        // The FFN sublayer as a slot pass runs it: the FFN mixer's launch ->
        // router (early) -> gate/up -> expert down (counting) -> the next
        // (Q8_0) mixer's launch (early), plain and _rr FFN mixer.
        for (int rr = 0; rr < 2; rr++)
            for (unsigned rep = 0; rep < g_reps; rep++) {
                float *hy = host((size_t)B * NE * 4);
                for (size_t i = 0; i < (size_t)B * NE; i++) hy[i] = rf(1e-3f);
                hc_inputs();
                const RouterTopkPush rp = {E, NE, NU, B};
                const ExpertsGroupPush gq = {EF, NE, slice_gu, slice_gu, NU, SF, B};
                const ExpertsGroupPush dq = {NE, EF, slice_d, 0, NU, 1, B};
                const unsigned g1 = hc_grid(B, 1, rr), c4 = g1 + NE / 8;
                Words o[2] = {{.k = 0}, {.k = 0}};
                for (int mode = 0; mode < 2; mode++) {
                    chain_reset(0);
                    hc_reset();
                    put(hid, hy, (size_t)B * NE * 4);
                    router_reset();
                    fill_byte(act, 0x3f, (size_t)8 * (NU + 1) * EF * 4);
                    fill_byte(gs, 0xff, 8 * 4);
                    CudaBuf *ra[] = {rw, mixed, logits, rout, counter, group, chain};
                    CudaBuf *ga[] = {wg, wu, mixed, act, group, sg, su, gi, gs};
                    CudaBuf *da[] = {wd, act, hid, rout, sd, gs, group, chain};
                    CudaCmd *cmd = cuda_begin_command(ctx);
                    if (mode == 0) {
                        const NormDownUpPush fp = hc_push(B, 1, rr, 0, 0, 0);
                        hc_launch(cmd, hc_pipe(B, 1, rr ? "_rr" : ""), B, 1, rr, &fp, sizeof fp, 0);
                        launch(cmd, p_router, E / 4, B, 128, ra, 6, &rp, sizeof rp, 0);
                        launch(cmd, p_gu, gu_blocks(B), 1, 256, ga, 9, &gq, sizeof gq, 0);
                        launch(cmd, p_down, NE / 8, 1, 256, da, 7, &dq, sizeof dq, 0);
                        // The FFN mixer counted its norm and down stages only.
                        const NormDownUpPush np = hc_push(B, 0, 0, 4 * B + hc_pblocks(1, rr), g1, 0);
                        hc_launch(cmd, hc_pipe(B, 0, ""), B, 0, 0, &np, sizeof np, 0);
                    } else {
                        const NormDownUpPush fp = hc_push(B, 1, rr, 0, 0, 1);
                        hc_launch(cmd, hc_pipe(B, 1, rr ? "_rr" : ""), B, 1, rr, &fp, sizeof fp, 0);
                        const RouterTopkWaitPush rc = {rp, g1};
                        launch(cmd, p_router_wait, E / 4, B, 128, ra, 7, &rc, sizeof rc, 1);
                        launch(cmd, p_gu, gu_blocks(B), 1, 256, ga, 9, &gq, sizeof gq, 0);
                        launch(cmd, p_down_sig, NE / 8, 1, 256, da, 8, &dq, sizeof dq, 0);
                        const NormDownUpXPush xp = {hc_push(B, 0, 0, c4, g1, 0), c4};
                        hc_launch(cmd, hc_pipe(B, 0, "_xw"), B, 0, 0, &xp, sizeof xp, 1);
                    }
                    if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                    hc_take(&o[mode], B);
                    router_take(&o[mode], B);
                    gu_take(&o[mode], B);
                }
                char w[64];
                snprintf(w, sizeof w, "early FFN sublayer B=%u%s rep %u", B, rr ? " rr" : "", rep);
                report(w, &o[0], &o[1], c4 + 4 * B + hc_pblocks(0, 0));
                drop(&o[0]);
                drop(&o[1]);
                free(hy);
            }
    }
}

// Mean time per fused mixer launch, back to back in one command, the
// counts running on (no resets).
static void timing(void) {
    printf("fused mixer launch, microseconds each (200 back to back):\n");
    const unsigned bs[4] = {2, 4, 6, 8};
    for (unsigned bi = 0; bi < 4; bi++) {
        const int bf16 = 1;  // Q8_0 has no _rr forms
        const unsigned B = bs[bi];
        double us[2];
        for (int rr = 0; rr < 2; rr++) {
            CudaPipe *p = hc_pipe(B, bf16, rr ? "_rr" : "");
            chain_reset(0);
            hc_inputs();
            hc_reset();
            unsigned count = 0, tickets = 0;
            for (int pass = 0; pass < 2; pass++) {  // a warm-up pass, then the timed one
                const int n = pass ? 200 : 20;
                CudaCmd *cmd = cuda_begin_command(ctx);
                const double t0 = now_us();
                for (int i = 0; i < n; i++) {
                    const NormDownUpPush tp = hc_push(B, bf16, rr, count, tickets, 0);
                    hc_launch(cmd, p, B, bf16, rr, &tp, sizeof tp, 0);
                    count += 4 * B + tp.p_blocks;
                    tickets += hc_grid(B, bf16, rr);
                }
                if (!rocm_commit_and_wait_checked(cmd)) fail("launch");
                us[rr] = (now_us() - t0) / n;
            }
            if (chain_word(2)) {
                printf("timing: a wait gave up\n");
                g_fails++;
            }
        }
        printf("  %u rows %s: plain %.2f, _rr %.2f\n", B, bf16 ? "BF16" : "Q8_0", us[0], us[1]);
    }
}

int main(int argc, char **argv) {
    if (argc > 1) g_reps = (unsigned)atoi(argv[1]);
    if (!g_reps) g_reps = 1;
    src = source("src/shaders/cuda/kernels.cu");
    if (!(ctx = cuda_init(0))) fail("GPU init");
    chain = buffer(64 * 4);
    // SSM step
    ck = buffer((size_t)CC * 4 * 4); fill_f32(ck, (size_t)CC * 4, 5e-4f);
    dtb = buffer(DTR * 4); fill_f32(dtb, DTR, 1e-3f);
    sa = buffer(DTR * 4); fill_f32(sa, DTR, 1e-3f);
    nw = buffer(DS * 4);
    {
        float h[DS];
        for (int i = 0; i < DS; i++) h[i] = 1.0f + rf(1e-4f);
        put(nw, h, sizeof h);
    }
    h_state = host((size_t)SLOTS * SST * 4);
    h_conv = host((size_t)SLOTS * CST * 4);
    for (size_t i = 0; i < (size_t)SLOTS * SST; i++) h_state[i] = rf(1e-5f);
    for (size_t i = 0; i < (size_t)SLOTS * CST; i++) h_conv[i] = rf(1e-3f);
    state = buffer((size_t)SLOTS * SST * 4);
    conv = buffer((size_t)SLOTS * CST * 4);
    qkv = buffer((size_t)8 * CC * 4); al = buffer(8 * DTR * 4); be = buffer(8 * DTR * 4);
    zz = buffer((size_t)8 * DI * 4); gn = buffer((size_t)8 * DI * 4);
    // input projections (qkv, z Q8_0; alpha, beta BF16) and the out projection
    wq = q8_weights((size_t)CC * (NE / 32), 1e-3f);
    wz = q8_weights((size_t)DI * (NE / 32), 1e-3f);
    wo = q8_weights((size_t)NE * (DI / 32), 1e-3f);
    wa = buffer((size_t)DTR * NE * 2); fill_bf16(wa, (size_t)DTR * NE, 1e-3f);
    wb = buffer((size_t)DTR * NE * 2); fill_bf16(wb, (size_t)DTR * NE, 1e-3f);
    xin = buffer((size_t)8 * NE * 4); yo = buffer((size_t)8 * NE * 4);
    // MoE
    wg = q4k_weights((size_t)E * slice_gu / 144);
    wu = q4k_weights((size_t)E * slice_gu / 144);
    wd = q4k_weights((size_t)E * slice_d / 144);
    sg = q8_weights((size_t)SF * (NE / 32), 1e-4f);
    su = q8_weights((size_t)SF * (NE / 32), 1e-4f);
    sd = q8_weights((size_t)NE * (SF / 32), 1e-3f);
    rw = buffer((size_t)E * NE * 2); fill_bf16(rw, (size_t)E * NE, 1e-3f);
    gi = buffer(NE * 4); fill_f32(gi, NE, 1e-3f);
    logits = buffer((size_t)8 * E * 4); act = buffer((size_t)8 * (NU + 1) * EF * 4); gs = buffer(8 * 4);
    rout = buffer((size_t)8 * 2 * NU * 4); counter = buffer(8 * 4); group = buffer((4 + 4 * 64) * 4);
    fill_byte(counter, 0, 8 * 4);
    hid = buffer((size_t)8 * NE * 4);
    p_router = pipe("moe_router_topk_bf16");
    p_router_wait = pipe("moe_router_topk_bf16_wait");
    p_gu = pipe("dmmv_q4k_experts_gu_grouped_v2");
    p_down = pipe("dmmv_q4k_experts_down_grouped_v2");
    p_down_sig = pipe("dmmv_q4k_experts_down_grouped_v2_sig");
    // the fused mixer launch
    q_d = q8_weights((size_t)STRIDE * (HN / 32), 1e-4f);
    q_u = q8_weights((size_t)HN * (RANK / 32), 2e-4f);
    b_d = buffer((size_t)STRIDE * HN * 2); fill_bf16(b_d, (size_t)STRIDE * HN, 5e-5f);
    b_u = buffer((size_t)HN * RANK * 2); fill_bf16(b_u, (size_t)HN * RANK, 5e-5f);
    res = buffer((size_t)8 * HN * 4); lo = buffer((size_t)8 * STRIDE * 4); xn = buffer((size_t)8 * HN * 4);
    xn16 = buffer((size_t)8 * HN * 2); mixed = buffer((size_t)8 * NE * 4);
    wn = buffer((size_t)HN * 4);
    {
        float *h = host((size_t)HN * 4);
        for (size_t i = 0; i < HN; i++) h[i] = 1.0f + rf(1e-4f);
        put(wn, h, (size_t)HN * 4);
        free(h);
    }
    h_res = host((size_t)8 * HN * 4);
    h_lo = host((size_t)8 * STRIDE * 4);

    check_rows();
    check_proj();
    check_router();
    check_down();
    check_mixer();
    check_multi4();
    check_pairs();
    check_step();
    if (g_fails) {
        printf("FAIL: %u of %u checks\n", g_fails, g_checks);
        return 1;
    }
    printf("PASS: %u checks (%u inputs each where repeated); every twin and every early launch wrote the plain launches' words, "
           "every count as expected, no wait gave up\n", g_checks, g_reps);
    fflush(stdout);
    timing();
    return g_fails ? 1 : 0;
}
