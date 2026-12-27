// Run only on a GPU test host. No model is loaded.
// git show <reference>:src/shaders/cuda/kernels.cu > /tmp/zinc-ssm-reference.cu
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_ssm_slot_rows.c
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-ssm-slot-rows
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-ssm-slot-rows /tmp/zinc-ssm-reference.cu
//
// The recurrent step of Qwen4's slot passes, ssm_decode_slot_rows,
// qwen4_resident_slot_step and qwen4_resident_slot_step4, which keep each slot's
// state in rings by position,
// against the reference's ssm_decode_fused, one launch a token on an ordinary
// state and conv ring.
// Each case runs a chain of passes over random slots with one or several rows
// each. A random number of a slot's rows is accepted, and the next pass
// starts after those, as after a verify that rejects drafts. Every row's
// output must match the reference's word for word, rejected rows' too: they
// are what the reference gives from the state before them. Now and then a
// slot goes back to its ordinary state (ssm_slot_rows_home), which must match
// the reference's word for word, and enters the rings again from there. The
// cases cover all three kernels, Qwen4's shape and a small one, F32 and F16 conv kernels, A and
// dt bias, every gated-norm flag, several ring sizes and stores of the
// replayed state at random passes. Regions behind each buffer must stay as
// they were, and every block must count itself done once.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    unsigned conv_channels, d_conv, kernel_is_f16, state_offset;
    unsigned dt_rank, d_inner, d_state, n_group;
    unsigned ssm_a_is_f16, dt_bias_is_f16, gn_flags, n_tok;
} FusedPush;
enum { D = 128, ROWS = 8, SLOTS = 5, REPLAY_MAX = 8, GUARD = 1024, REF = 0, CUR = 1 };
typedef struct {
    FusedPush base;
    unsigned state_stride, conv_rows, vec_rows, target;
    unsigned slot[ROWS], row[ROWS], pos[ROWS], flags[ROWS];
} SlotRowsPush;
typedef struct { unsigned conv_channels, n_group, conv_rows, vec_rows, pos, n_replay, home_taps, home_first; } HomePush;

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
static uint64_t g_rng = 0xbb67ae8584caa73bull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float normal(void) {
    float u = ((float)rnd() + 1.0f) / 4294967296.0f, v = (float)rnd() / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
static void fill(float *x, size_t n, float scale) {
    for (size_t i = 0; i < n; i++) x[i] = scale * normal();
}
static uint16_t half(unsigned sign, int lo, int hi) {
    const unsigned e = (unsigned)(15 + lo + (int)(rnd() % (unsigned)(hi - lo + 1)));
    return (uint16_t)((sign << 15) | (e << 10) | (rnd() & 0x3ffu));
}

static CudaCtx *ctx[2];
enum { KERNELS = 3 };
static CudaPipe *step, *rows_steps[KERNELS], *go_home;
// Of each: how many groups a block has, and what the number of a launch's entries is a multiple of.
static const struct { const char *name; unsigned groups, entries; } kernels[KERNELS] = {
    {"ssm_decode_slot_rows", 1, 1}, {"qwen4_resident_slot_step", 1, 2}, {"qwen4_resident_slot_step4", 2, 4},
};
static unsigned g_cases, g_passes, g_rows, g_rejected, g_homes, g_stores;

static CudaBuf *buffer(CudaCtx *c, const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(c, bytes);
    if (!b) fail("device allocation");
    if (data) cuda_upload(c, b, data, bytes);
    return b;
}
static void compare(const float *a, const float *b, size_t words, const char *what, unsigned pass, unsigned slot) {
    for (size_t i = 0; i < words; i++) {
        uint32_t x, y;
        memcpy(&x, a + i, 4);
        memcpy(&y, b + i, 4);
        if (x != y) {
            fprintf(stderr, "FAIL: %s differs at word %zu, pass %u, slot %u: reference %08x, this tree %08x\n", what, i, pass, slot, x, y);
            exit(1);
        }
        if (!isfinite(a[i])) {
            fprintf(stderr, "FAIL: %s word %zu is not finite, pass %u, slot %u\n", what, i, pass, slot);
            exit(1);
        }
    }
}
static void guard_ok(CudaCtx *c, CudaBuf *b, size_t words, const float *guard, const char *what) {
    float *all = host((words + GUARD) * 4);
    cuda_download(c, b, all, (words + GUARD) * 4);
    if (memcmp(all + words, guard, (size_t)GUARD * 4)) {
        fprintf(stderr, "FAIL: %s written behind its end\n", what);
        exit(1);
    }
    free(all);
}

// The reference's state of one slot, on the host between passes.
typedef struct { float *state, *conv; unsigned offset; } Ref;

static void check(int which, unsigned n_group, int kernel_f16, int ab_f16, unsigned gn, unsigned conv_rows, unsigned vec_rows, unsigned passes) {
    const unsigned dt_rank = 2 * n_group, d_inner = dt_rank * D, C = d_inner + 2 * n_group * D;
    const size_t state_len = (size_t)dt_rank * D * D, conv_len = (size_t)3 * C, vec_len = 3 * n_group * D + 2 * n_group;
    const size_t nk = (size_t)C * 4, kernel_bytes = nk * (kernel_f16 ? 2 : 4), ab_bytes = (size_t)dt_rank * (ab_f16 ? 2 : 4);
    void *kernel = host(kernel_bytes), *dt = host(ab_bytes), *a = host(ab_bytes);
    for (size_t i = 0; i < nk; i++) {
        if (kernel_f16) ((uint16_t *)kernel)[i] = half(rnd() & 1, -4, 0);
        else ((float *)kernel)[i] = 0.5f * normal();
    }
    for (unsigned h = 0; h < dt_rank; h++) {
        if (ab_f16) {
            ((uint16_t *)dt)[h] = half(rnd() & 1, -3, 0);
            ((uint16_t *)a)[h] = half(1, -2, 1);
        } else {
            ((float *)dt)[h] = 0.5f * normal();
            ((float *)a)[h] = -(0.2f + 2.0f * (float)rnd() / 4294967296.0f);
        }
    }
    float *norm = host((size_t)d_inner * 4), *guard = host((size_t)GUARD * 4);
    for (unsigned i = 0; i < d_inner; i++) norm[i] = 1.0f + 0.1f * normal();
    fill(guard, GUARD, 1.0f);
    // Every slot region, then the guard.
    const size_t words[4] = {SLOTS * state_len, SLOTS * conv_len, SLOTS * conv_rows * (size_t)C, SLOTS * vec_rows * vec_len};
    float *init[4];
    CudaBuf *region[4];
    for (int i = 0; i < 4; i++) {
        init[i] = host((words[i] + GUARD) * 4);
        fill(init[i], words[i], i == 0 ? 0.05f : 1.0f);
        memcpy(init[i] + words[i], guard, (size_t)GUARD * 4);
        region[i] = buffer(ctx[CUR], init[i], (words[i] + GUARD) * 4);
    }
    CudaBuf *w[2][4];
    for (int s = 0; s < 2; s++) {
        w[s][0] = buffer(ctx[s], kernel, kernel_bytes);
        w[s][1] = buffer(ctx[s], dt, ab_bytes);
        w[s][2] = buffer(ctx[s], a, ab_bytes);
        w[s][3] = buffer(ctx[s], norm, (size_t)d_inner * 4);
    }
    CudaBuf *qkv[2], *alpha[2], *beta[2], *z[2], *out[2];
    for (int s = 0; s < 2; s++) {
        const size_t n = s == REF ? 1 : ROWS;
        qkv[s] = buffer(ctx[s], NULL, n * C * 4);
        alpha[s] = buffer(ctx[s], NULL, n * dt_rank * 4);
        beta[s] = buffer(ctx[s], NULL, n * dt_rank * 4);
        z[s] = buffer(ctx[s], NULL, n * d_inner * 4);
        out[s] = buffer(ctx[s], NULL, (n * d_inner + GUARD) * 4);
    }
    {
        CudaBuf *tail = cuda_alias_buffer(out[CUR], (size_t)ROWS * d_inner * 4, (size_t)GUARD * 4);
        if (!tail) fail("alias");
        cuda_upload(ctx[CUR], tail, guard, (size_t)GUARD * 4);
        cuda_free_buffer(tail);
    }
    CudaBuf *ref_state = buffer(ctx[REF], NULL, state_len * 4), *ref_conv = buffer(ctx[REF], NULL, conv_len * 4);
    const unsigned zero[64] = {0};
    CudaBuf *chain = buffer(ctx[CUR], zero, sizeof zero);
    unsigned total = 0;
    Ref ref[SLOTS];
    // Where each slot stands: in the rings from `enter` on, its state before `base`.
    struct { int on; unsigned enter, base, pos, offset; } slot[SLOTS];
    for (unsigned s = 0; s < SLOTS; s++) {
        ref[s].state = host(state_len * 4);
        ref[s].conv = host(conv_len * 4);
        memcpy(ref[s].state, init[0] + s * state_len, state_len * 4);
        memcpy(ref[s].conv, init[1] + s * conv_len, conv_len * 4);
        ref[s].offset = rnd() % 3;
        slot[s].on = 0;
        slot[s].pos = 1 + rnd() % 1000;
        slot[s].offset = ref[s].offset;
    }
    float *hq = host((size_t)ROWS * C * 4), *ha = host((size_t)ROWS * dt_rank * 4), *hb = host((size_t)ROWS * dt_rank * 4);
    float *hz = host((size_t)ROWS * d_inner * 4), *got = host((size_t)ROWS * d_inner * 4), *want = host((size_t)d_inner * 4);
    float *ks = host(state_len * 4), *kc = host(conv_len * 4);
    // A slot's rows of one pass: they fit behind three taps, and the next pass can replay them all.
    const unsigned t_max = conv_rows - 3 < REPLAY_MAX ? conv_rows - 3 : REPLAY_MAX;
    for (unsigned p = 0; p < passes; p++) {
        // Random slots, each with 1 to t_max rows, at most ROWS together.
        unsigned order[SLOTS];
        for (unsigned s = 0; s < SLOTS; s++) order[s] = s;
        for (unsigned s = SLOTS - 1; s > 0; s--) { unsigned j = rnd() % (s + 1), t = order[s]; order[s] = order[j]; order[j] = t; }
        SlotRowsPush push = {.base = {C, 4, (unsigned)kernel_f16, 0, dt_rank, d_inner, D, n_group, (unsigned)ab_f16, (unsigned)ab_f16, gn, 0},
                             .state_stride = (unsigned)state_len, .conv_rows = conv_rows, .vec_rows = vec_rows, .target = total};
        unsigned n = 0, B = 0, T[ROWS];
        const unsigned most = 1 + rnd() % SLOTS;
        for (unsigned i = 0; i < most && B < ROWS; i++) {
            const unsigned s = order[i];
            unsigned t = 1 + rnd() % t_max;
            if (t > ROWS - B) t = ROWS - B;
            if (!slot[s].on) {
                slot[s].on = 1;
                slot[s].enter = slot[s].base = slot[s].pos;
            }
            const unsigned replay = slot[s].pos - slot[s].base;
            if (replay > REPLAY_MAX || replay + t > vec_rows) fail("the test's own ring rule");
            // The next pass replays at most replay + t rows and adds t_max.
            const unsigned limit = vec_rows - t_max < REPLAY_MAX ? vec_rows - t_max : REPLAY_MAX;
            const int store = replay + t > limit || rnd() % 3 == 0;
            const unsigned since = slot[s].pos - slot[s].enter, taps = since < 3 ? 3 - since : 0;
            push.slot[n] = s;
            push.row[n] = B;
            push.pos[n] = slot[s].pos;
            push.flags[n] = t | replay << 8 | (unsigned)store << 16 | taps << 20 | ((slot[s].offset + since) % 3) << 24;
            if (store) slot[s].base = slot[s].pos;
            g_stores += (unsigned)store;
            T[n++] = t;
            B += t;
        }
        fill(hq, (size_t)B * C, 1.0f);
        fill(ha, (size_t)B * dt_rank, 1.0f);
        fill(hb, (size_t)B * dt_rank, 1.0f);
        fill(hz, (size_t)B * d_inner, 1.0f);
        cuda_upload(ctx[CUR], qkv[CUR], hq, (size_t)B * C * 4);
        cuda_upload(ctx[CUR], alpha[CUR], ha, (size_t)B * dt_rank * 4);
        cuda_upload(ctx[CUR], beta[CUR], hb, (size_t)B * dt_rank * 4);
        cuda_upload(ctx[CUR], z[CUR], hz, (size_t)B * d_inner * 4);
        {
            const unsigned blocks = n_group / kernels[which].groups, some = kernels[which].entries;
            const uint32_t grid[3] = {blocks, (n + some - 1) / some * some, 1}, blk[3] = {512, 1, 1};
            CudaBuf *args[] = {qkv[CUR], w[CUR][0], region[1], w[CUR][1], alpha[CUR], beta[CUR], w[CUR][2], region[0], z[CUR], w[CUR][3], out[CUR], region[2], region[3], chain};
            CudaCmd *cmd = cuda_begin_command(ctx[CUR]);
            cuda_dispatch(cmd, rows_steps[which], grid, blk, args, 14, &push, sizeof push, 0);
            cuda_commit_and_wait(cmd);
            total += blocks * n;
            if (*cuda_last_error()) fail(kernels[which].name);
        }
        cuda_download(ctx[CUR], out[CUR], got, (size_t)B * d_inner * 4);
        // The reference, a token a launch. It keeps the state after the
        // accepted rows and goes on through the rejected ones.
        for (unsigned e = 0; e < n; e++) {
            const unsigned s = push.slot[e], keep = rnd() % 4 == 0 ? T[e] : 1 + rnd() % T[e];
            cuda_upload(ctx[REF], ref_state, ref[s].state, state_len * 4);
            cuda_upload(ctx[REF], ref_conv, ref[s].conv, conv_len * 4);
            unsigned offset = ref[s].offset;
            for (unsigned t = 0; t < T[e]; t++) {
                const size_t r = push.row[e] + t;
                cuda_upload(ctx[REF], qkv[REF], hq + r * C, (size_t)C * 4);
                cuda_upload(ctx[REF], alpha[REF], ha + r * dt_rank, (size_t)dt_rank * 4);
                cuda_upload(ctx[REF], beta[REF], hb + r * dt_rank, (size_t)dt_rank * 4);
                cuda_upload(ctx[REF], z[REF], hz + r * d_inner, (size_t)d_inner * 4);
                FusedPush fp = push.base;
                fp.state_offset = offset;
                fp.n_tok = 1;
                const uint32_t grid[3] = {n_group, 1, 1}, blk[3] = {512, 1, 1};
                CudaBuf *args[] = {qkv[REF], w[REF][0], ref_conv, w[REF][1], alpha[REF], beta[REF], w[REF][2], ref_state, z[REF], w[REF][3], out[REF]};
                CudaCmd *cmd = cuda_begin_command(ctx[REF]);
                cuda_dispatch(cmd, step, grid, blk, args, 11, &fp, sizeof fp, 0);
                cuda_commit_and_wait(cmd);
                if (*cuda_last_error()) fail("ssm_decode_fused");
                offset = (offset + 1) % 3;
                cuda_download(ctx[REF], out[REF], want, (size_t)d_inner * 4);
                compare(want, got + r * d_inner, d_inner, t < keep ? "an accepted row's output" : "a rejected row's output", p, s);
                if (t + 1 == keep) {
                    cuda_download(ctx[REF], ref_state, ref[s].state, state_len * 4);
                    cuda_download(ctx[REF], ref_conv, ref[s].conv, conv_len * 4);
                    ref[s].offset = offset;
                }
            }
            slot[s].pos += keep;
            g_rows += T[e];
            g_rejected += T[e] - keep;
        }
        g_passes++;
        // Some slots go home, all of them after the last pass.
        for (unsigned s = 0; s < SLOTS; s++) {
            if (!slot[s].on || (p + 1 < passes && rnd() % 8 != 0)) continue;
            const unsigned since = slot[s].pos - slot[s].enter, taps = since < 3 ? 3 - since : 0;
            const HomePush hp = {C, n_group, conv_rows, vec_rows, slot[s].pos, slot[s].pos - slot[s].base, taps, (slot[s].offset + since) % 3};
            CudaBuf *args[4];
            const size_t stride[4] = {state_len, conv_len, conv_rows * (size_t)C, vec_rows * vec_len};
            for (int i = 0; i < 4; i++) {
                args[i] = cuda_alias_buffer(region[i], s * stride[i] * 4, stride[i] * 4);
                if (!args[i]) fail("alias");
            }
            const uint32_t grid[3] = {n_group, 1, 1}, blk[3] = {512, 1, 1};
            CudaCmd *cmd = cuda_begin_command(ctx[CUR]);
            cuda_dispatch(cmd, go_home, grid, blk, args, 4, &hp, sizeof hp, 0);
            cuda_commit_and_wait(cmd);
            if (*cuda_last_error()) fail("ssm_slot_rows_home");
            cuda_download(ctx[CUR], args[0], ks, state_len * 4);
            cuda_download(ctx[CUR], args[1], kc, conv_len * 4);
            compare(ref[s].state, ks, state_len, "the state taken home", p, s);
            for (unsigned k = 0; k < 3; k++)
                compare(ref[s].conv + (size_t)((ref[s].offset + k) % 3) * C, kc + (size_t)k * C, C, "the conv ring taken home", p, s);
            for (int i = 0; i < 4; i++) cuda_free_buffer(args[i]);
            slot[s].on = 0;
            slot[s].offset = 0;
            g_homes++;
        }
    }
    static const char *names[4] = {"the states", "the conv rings at home", "the conv rings", "the update vectors"};
    for (int i = 0; i < 4; i++) guard_ok(ctx[CUR], region[i], words[i], guard, names[i]);
    guard_ok(ctx[CUR], out[CUR], (size_t)ROWS * d_inner, guard, "the output");
    unsigned counts[64];
    cuda_download(ctx[CUR], chain, counts, sizeof counts);
    if (counts[0] != total || counts[2] != 0) {
        fprintf(stderr, "FAIL: %u of %u blocks counted themselves done, gave up %u\n", counts[0], total, counts[2]);
        exit(1);
    }
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 4; i++) cuda_free_buffer(w[s][i]);
        CudaBuf *all[] = {qkv[s], alpha[s], beta[s], z[s], out[s]};
        for (int i = 0; i < 5; i++) cuda_free_buffer(all[i]);
    }
    for (int i = 0; i < 4; i++) { cuda_free_buffer(region[i]); free(init[i]); }
    cuda_free_buffer(ref_state); cuda_free_buffer(ref_conv); cuda_free_buffer(chain);
    for (unsigned s = 0; s < SLOTS; s++) { free(ref[s].state); free(ref[s].conv); }
    free(kernel); free(dt); free(a); free(norm); free(guard);
    free(hq); free(ha); free(hb); free(hz); free(got); free(want); free(ks); free(kc);
    g_cases++;
}

// The engine's module: kernels.cu and the files that only ROCm has.
static char *module(void) {
    static const char *const names[] = {"kernels", "inkling", "inkling_dspark", "qwen4_rows", "qwen4_wide_rows", "qwen4_many_rows", "qwen4_resident_rows", "qwen4_attention_rows", "qwen4_dflash"};
    char *all = NULL;
    size_t n = 0;
    for (size_t i = 0; i < sizeof names / sizeof *names; i++) {
        char file[96];
        snprintf(file, sizeof file, "src/shaders/cuda/%s.cu", names[i]);
        char *one = source(file);
        const size_t size = strlen(one);
        all = realloc(all, n + size + 2);
        if (!all) fail("host allocation");
        if (i) all[n++] = '\n';
        memcpy(all + n, one, size + 1);
        n += size;
        free(one);
    }
    return all;
}

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "Pass the reference kernel source path.\n"); return 2; }
    const char *src[2] = {source(argv[1]), module()};
    for (int s = 0; s < 2; s++) {
        ctx[s] = cuda_init(0);
        if (!ctx[s]) fail("GPU init");
    }
    step = cuda_create_pipeline(ctx[REF], src[REF], "ssm_decode_fused", NULL, 0);
    for (int k = 0; k < KERNELS; k++)
        if (!(rows_steps[k] = cuda_create_pipeline(ctx[CUR], src[CUR], kernels[k].name, NULL, 0))) fail(kernels[k].name);
    go_home = cuda_create_pipeline(ctx[CUR], src[CUR], "ssm_slot_rows_home", NULL, 0);
    if (!step || !go_home) fail("compile ssm_decode_fused or ssm_slot_rows_home");
    // Ring sizes: conv rows (three taps and the most rows of a slot), vector rows.
    static const unsigned rings[][2] = {{5, 8}, {4, 8}, {11, 16}};
    for (int which = 0; which < KERNELS; which++)
        for (int kf = 0; kf < 2; kf++)
            for (int ab = 0; ab < 2; ab++)
                for (unsigned gn = 4; gn < 8; gn++)
                    for (unsigned r = 0; r < 3; r++) {
                        check(which, 2, kf, ab, gn, rings[r][0], rings[r][1], 24);
                        if (gn == 6 || (kf && ab)) check(which, 16, kf, ab, gn, rings[r][0], rings[r][1], 12);
                    }
    printf("PASS: %u cases, %u passes, %u rows (%u rejected), %u states stored, %u taken home; every output and state matches the reference word for word\n",
           g_cases, g_passes, g_rows, g_rejected, g_stores, g_homes);
    return 0;
}
