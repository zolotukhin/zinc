// GPU test host only; no model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_moe_grouped.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-moe-grouped
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-moe-grouped
// A speculative verify of three or more rows runs Qwen4's MoE gate/up through
// dmmv_q4k_experts_gu_grouped, which dequantizes each routed weight once for
// every token sent to that expert. Decode runs dmmv_q4k_experts_gu_wave, one
// token at a time. MTP's output matches plain decode only if the two produce
// the same bytes, so here both run on the same router output, Q4_K experts,
// Q8_0 shared expert and activations, for 2-8 tokens, and every act value and
// gate scalar must match bit for bit. Both are also checked against
// double-precision CPU math, so a pair that is wrong the same way fails too.
// Decode's down kernel and the verify's pointer-offset twin
// (dmmv_q4k_experts_down_wave_t) must likewise agree on every output.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { K = 2048, M = 512, NU = 8, SH = 512, MAX_T = 8, MAX_EXPERTS = 256 };
enum { BPR = K / 256, Q4K_BYTES = 144, Q8_BLOCKS = K / 32, Q8_BYTES = 34 };
enum { SLICE = M * BPR * Q4K_BYTES, SH_ROW = Q8_BLOCKS * Q8_BYTES, STRIDE = (NU + 1) * M };
typedef struct { unsigned n_experts, K, k, group_t; } RouterTopkPush;
typedef struct { unsigned M, K, slice_a, slice_b, n_used, sh_rows; } ExpertsWavePush;
typedef struct { unsigned M, K, slice_a, slice_b, n_used, sh_rows, T; } ExpertsGroupPush;

static CudaCtx *ctx;
static char *src;
static uint32_t rng = 0x6d6f6531;

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s\n", what);
    exit(1);
}
static void *allocate(size_t n) {
    void *p = calloc(1, n);
    if (!p) fail("host allocation");
    return p;
}
static uint32_t next(void) {
    rng = rng * 1664525u + 1013904223u;
    return rng;
}
static float random_value(void) { return (float)((next() >> 8) & 0xffffff) / 8388608.0f - 1.0f; }
static char *source(void) {
    FILE *f = fopen("src/shaders/cuda/kernels.cu", "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open kernel source");
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("kernel source size");
    char *s = allocate((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read kernel source");
    fclose(f);
    return s;
}
static CudaBuf *buffer(size_t n) {
    CudaBuf *b = cuda_create_buffer(ctx, n);
    if (!b) fail("device allocation");
    return b;
}
static CudaBuf *upload(const void *p, size_t n) {
    CudaBuf *b = buffer(n);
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
static void run(CudaPipe *p, unsigned gx, unsigned gy, unsigned threads, CudaBuf **args, unsigned n, const void *push,
                size_t push_size) {
    unsigned grid[] = {gx, gy, 1}, block[] = {threads, 1, 1};
    CudaCmd *cmd = cuda_begin_command(ctx);
    if (!cmd) fail("command begin");
    cuda_dispatch(cmd, p, grid, block, args, n, push, push_size, 0);
    cuda_commit_and_wait(cmd);
    if (cuda_execution_failed(ctx)) fail("kernel launch");
}
static float half_to_float(uint16_t h) {
    const unsigned sign = h >> 15, exponent = (h >> 10) & 31u, mantissa = h & 1023u;
    float value;
    if (exponent == 0) value = ldexpf((float)mantissa, -24);
    else if (exponent == 31) value = mantissa ? NAN : INFINITY;
    else value = ldexpf((float)(mantissa | 1024u), (int)exponent - 25);
    return sign ? -value : value;
}

// ggml's Q4_K: d and dmin (F16), twelve bytes of 6-bit scales and mins, then
// 128 bytes of nibbles, low nibbles first in each 64-value group.
static void q4k_row(const uint8_t *row, float *out) {
    for (unsigned b = 0; b < BPR; b++) {
        const uint8_t *s = row + b * Q4K_BYTES, *sc = s + 4, *q = s + 16;
        const float d = half_to_float((uint16_t)(s[0] | s[1] << 8)), dmin = half_to_float((uint16_t)(s[2] | s[3] << 8));
        for (unsigned j = 0; j < 8; j++) {
            unsigned scale, min;
            if (j < 4) { scale = sc[j] & 63u; min = sc[j + 4] & 63u; }
            else { scale = (sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4); min = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
            for (unsigned l = 0; l < 32; l++) {
                const unsigned nib = j & 1u ? q[32 * (j / 2) + l] >> 4 : q[32 * (j / 2) + l] & 15u;
                out[b * 256 + 32 * j + l] = (float)((double)d * scale * nib - (double)dmin * min);
            }
        }
    }
}
static void q8_row(const uint8_t *row, float *out) {
    for (unsigned b = 0; b < Q8_BLOCKS; b++) {
        const uint8_t *s = row + b * Q8_BYTES;
        const float d = half_to_float((uint16_t)(s[0] | s[1] << 8));
        for (unsigned j = 0; j < 32; j++) out[b * 32 + j] = d * (float)(int8_t)s[2 + j];
    }
}
static double dot(const float *w, const float *x, double *magnitude) {
    double sum = 0, mag = 0;
    for (unsigned k = 0; k < K; k++) { sum += (double)w[k] * x[k]; mag += fabs((double)w[k] * x[k]); }
    *magnitude = mag;
    return sum;
}

// F16 block scales. Normal scales sit near 2^-10 (Q4_K) and 2^-7 (Q8_0), which
// keeps gate and up sums near 10, as in the model; with `denormals`, one block
// in eight instead takes an F16 denormal or zero scale.
static uint16_t scale_bits(uint16_t normal, int denormals) {
    if (denormals && (next() >> 29) == 0) return (uint16_t)((next() >> 22) & 0x3ffu);
    return (uint16_t)(normal + (next() >> 22));
}
static void set_scales(uint8_t *gate, uint8_t *up, uint8_t *sh_gate, uint8_t *sh_up, int denormals) {
    for (unsigned side = 0; side < 2; side++) {
        uint8_t *w = side ? up : gate;
        for (size_t b = 0; b < (size_t)MAX_EXPERTS * M * BPR; b++) {
            const uint16_t d = scale_bits(0x1000u, denormals), dmin = scale_bits(0x1000u, denormals);
            uint8_t *s = w + b * Q4K_BYTES;
            s[0] = d & 255u; s[1] = d >> 8; s[2] = dmin & 255u; s[3] = dmin >> 8;
        }
        uint8_t *v = side ? sh_up : sh_gate;
        for (size_t b = 0; b < (size_t)SH * Q8_BLOCKS; b++) {
            const uint16_t d = scale_bits(0x1400u, denormals);
            v[b * Q8_BYTES] = d & 255u; v[b * Q8_BYTES + 1] = d >> 8;
        }
    }
}

int main(void) {
    ctx = cuda_init(0);
    if (!ctx) fail("GPU context");
    src = source();
    CudaPipe *router = pipeline("moe_router_topk"), *wave = pipeline("dmmv_q4k_experts_gu_wave");
    CudaPipe *grouped = pipeline("dmmv_q4k_experts_gu_grouped");
    CudaPipe *down = pipeline("dmmv_q4k_experts_down_wave"), *down_t = pipeline("dmmv_q4k_experts_down_wave_t");
    // With ZINC_MOE_DUMP=<file>, every case's outputs are written there, so
    // two builds of the kernels can be compared byte for byte.
    const char *dump_path = getenv("ZINC_MOE_DUMP");
    FILE *dump = dump_path ? fopen(dump_path, "wb") : NULL;
    if (dump_path && !dump) fail("open the dump file");

    uint8_t *gate = allocate((size_t)MAX_EXPERTS * SLICE), *up = allocate((size_t)MAX_EXPERTS * SLICE);
    uint8_t *sh_gate = allocate((size_t)SH * SH_ROW), *sh_up = allocate((size_t)SH * SH_ROW);
    for (size_t i = 0; i < (size_t)MAX_EXPERTS * SLICE; i++) { gate[i] = (uint8_t)(next() >> 24); up[i] = (uint8_t)(next() >> 24); }
    for (size_t i = 0; i < (size_t)SH * SH_ROW; i++) { sh_gate[i] = (uint8_t)(next() >> 24); sh_up[i] = (uint8_t)(next() >> 24); }
    float *sh_gi = allocate(K * 4), *router_w = allocate((size_t)MAX_EXPERTS * K * 4), *x = allocate(MAX_T * K * 4);
    for (unsigned k = 0; k < K; k++) sh_gi[k] = random_value() * 0.05f;
    for (size_t i = 0; i < (size_t)MAX_EXPERTS * K; i++) router_w[i] = random_value();
    for (unsigned i = 0; i < MAX_T * K; i++) x[i] = random_value();

    CudaBuf *gate_buf = buffer((size_t)MAX_EXPERTS * SLICE), *up_buf = buffer((size_t)MAX_EXPERTS * SLICE);
    CudaBuf *sh_gate_buf = buffer((size_t)SH * SH_ROW), *sh_up_buf = buffer((size_t)SH * SH_ROW);
    CudaBuf *sh_gi_buf = upload(sh_gi, K * 4), *router_buf = upload(router_w, (size_t)MAX_EXPERTS * K * 4);
    CudaBuf *x_buf = upload(x, MAX_T * K * 4);
    unsigned zeros[4 + 4 * 64] = {0};
    CudaBuf *logits = buffer(MAX_T * MAX_EXPERTS * 4), *routing = buffer(MAX_T * 2 * NU * 4);
    CudaBuf *counter = upload(zeros, MAX_T * 4), *group = upload(zeros, sizeof zeros);
    const size_t act_bytes = (size_t)MAX_T * STRIDE * 4;
    float *act_wave = allocate(act_bytes), *act_grouped = allocate(act_bytes), *wq = allocate(K * 4), *uq = allocate(K * 4);
    float gs_wave[MAX_T], gs_grouped[MAX_T];
    float *act_again = allocate(act_bytes), *nan_fill = allocate(act_bytes);
    memset(nan_fill, 0xff, act_bytes);
    CudaBuf *act_a = buffer(act_bytes), *act_b = buffer(act_bytes), *gs_a = buffer(MAX_T * 4), *gs_b = buffer(MAX_T * 4);
    // The down kernels reuse the up weights as [K rows, M inputs] per expert
    // (the same bytes per expert) and the shared gate as the shared down.
    float *y_wave = allocate(MAX_T * K * 4), *y_t = allocate(MAX_T * K * 4), *y_zero = allocate(MAX_T * K * 4);
    CudaBuf *y_a = buffer(MAX_T * K * 4), *y_b = buffer(MAX_T * K * 4);
    unsigned down_cases = 0, down_failed = 0;

    // Sixteen experts send several tokens to one expert, past four for the
    // grouped kernel's second pass; 256 is Qwen4's own count.
    const unsigned expert_counts[] = {16, 256};
    unsigned cases = 0, failed = 0, second_pass = 0;
    size_t values = 0;
    for (unsigned c = 0; c < 4; c++) {
        const unsigned n_experts = expert_counts[c & 1u];
        const int denormals = c >= 2;
        if ((c & 1u) == 0) {
            set_scales(gate, up, sh_gate, sh_up, denormals);
            cuda_upload(ctx, gate_buf, gate, (size_t)MAX_EXPERTS * SLICE);
            cuda_upload(ctx, up_buf, up, (size_t)MAX_EXPERTS * SLICE);
            cuda_upload(ctx, sh_gate_buf, sh_gate, (size_t)SH * SH_ROW);
            cuda_upload(ctx, sh_up_buf, sh_up, (size_t)SH * SH_ROW);
            if (cuda_execution_failed(ctx)) fail("weight upload");
        }
        for (unsigned T = 2; T <= MAX_T; T++) {
            // Every output starts as NaN, so a value a kernel skips cannot match.
            cuda_upload(ctx, act_a, nan_fill, act_bytes);
            cuda_upload(ctx, act_b, nan_fill, act_bytes);
            const RouterTopkPush rp = {n_experts, K, NU, T};
            CudaBuf *router_args[] = {router_buf, x_buf, logits, routing, counter, group};
            run(router, (n_experts + 3) / 4, T, 128, router_args, 6, &rp, sizeof rp);
            unsigned table[4 + 4 * 64], route[MAX_T * 2 * NU];
            download(group, table, sizeof table);
            download(routing, route, sizeof route);
            if (table[1] != 0 || table[0] == 0 || table[0] > T * NU) fail("router expert table");
            for (unsigned u = 0; u < table[0]; u++) second_pass += table[4 + 4 * u + 1] > 4;

            const ExpertsWavePush wp = {M, K, SLICE, SLICE, NU, SH};
            CudaBuf *wave_args[] = {gate_buf, up_buf, x_buf, act_a, routing, sh_gate_buf, sh_up_buf, sh_gi_buf, gs_a};
            run(wave, (NU * M + SH + 1 + 7) / 8, T, 256, wave_args, 9, &wp, sizeof wp);
            const ExpertsGroupPush gp = {M, K, SLICE, SLICE, NU, SH, T};
            CudaBuf *grouped_args[] = {gate_buf, up_buf, x_buf, act_b, group, sh_gate_buf, sh_up_buf, sh_gi_buf, gs_b};
            run(grouped, SH / 8 + 1 + (T * NU * M + 7) / 8, 1, 256, grouped_args, 9, &gp, sizeof gp);
            download(act_a, act_wave, (size_t)T * STRIDE * 4);
            download(act_b, act_grouped, (size_t)T * STRIDE * 4);
            download(gs_a, gs_wave, T * 4);
            download(gs_b, gs_grouped, T * 4);
            // A second grouped run on the same inputs must repeat itself.
            cuda_upload(ctx, act_b, nan_fill, act_bytes);
            run(grouped, SH / 8 + 1 + (T * NU * M + 7) / 8, 1, 256, grouped_args, 9, &gp, sizeof gp);
            download(act_b, act_again, (size_t)T * STRIDE * 4);
            const unsigned repeat_differs = memcmp(act_again, act_grouped, (size_t)T * STRIDE * 4) != 0;

            // Bit comparison, by what produced the value.
            unsigned diff_routed = 0, diff_shared = 0, diff_gate = 0, first_t = ~0u, first_s = 0, first_row = 0;
            for (unsigned t = 0; t < T; t++) {
                for (unsigned s = 0; s <= NU; s++)
                    for (unsigned row = 0; row < M; row++) {
                        const size_t i = (size_t)t * STRIDE + s * M + row;
                        if (memcmp(&act_wave[i], &act_grouped[i], 4) == 0) continue;
                        if (s < NU) diff_routed++; else diff_shared++;
                        if (first_t == ~0u) { first_t = t; first_s = s; first_row = row; }
                    }
                diff_gate += memcmp(&gs_wave[t], &gs_grouped[t], 4) != 0;
            }
            printf("%s scales, experts %3u, T %u: %2u distinct; differing act: routed %u of %u, shared %u of %u; gate scalars %u of %u%s",
                   denormals ? "denormal" : "normal", n_experts, T, table[0], diff_routed, T * NU * M, diff_shared, T * M,
                   diff_gate, T, repeat_differs ? "; GROUPED RUNS DISAGREE" : "");
            if (first_t != ~0u) {
                const size_t i = (size_t)first_t * STRIDE + first_s * M + first_row;
                printf(" (first: token %u slot %u row %u, %.9g against %.9g)", first_t, first_s, first_row, act_wave[i], act_grouped[i]);
            }
            printf("\n");

            // Double-precision reference for both kernels' output (T 3 and 8
            // keep the GPU window short).
            for (unsigned t = 0; t < (T == 3 || T == MAX_T ? T : 0u); t++) {
                const float *xt = x + (size_t)t * K;
                double mag;
                const double g_ref = dot(sh_gi, xt, &mag);
                for (unsigned which = 0; which < 2; which++) {
                    const float got = which ? gs_grouped[t] : gs_wave[t];
                    if (fabs(got - g_ref) > 1e-4 * mag + 1e-30) fail("gate scalar against the CPU");
                }
                for (unsigned s = 0; s <= NU; s++)
                    for (unsigned row = 0; row < M; row++) {
                        if (s < NU) {
                            const unsigned id = route[t * 2 * NU + s];
                            if (id >= n_experts) fail("router expert id");
                            q4k_row(gate + (size_t)id * SLICE + (size_t)row * BPR * Q4K_BYTES, wq);
                            q4k_row(up + (size_t)id * SLICE + (size_t)row * BPR * Q4K_BYTES, uq);
                        } else {
                            q8_row(sh_gate + (size_t)row * SH_ROW, wq);
                            q8_row(sh_up + (size_t)row * SH_ROW, uq);
                        }
                        double mg, mu;
                        const double g = dot(wq, xt, &mg), u = dot(uq, xt, &mu);
                        const double silu = g / (1.0 + exp(-g)), ref = silu * u;
                        const double tol = 1e-4 * (1.1 * mg * fabs(u) + fabs(silu) * mu) + 1e-30;
                        const size_t i = (size_t)t * STRIDE + s * M + row;
                        if (fabs(act_wave[i] - ref) > tol || fabs(act_grouped[i] - ref) > tol) {
                            fprintf(stderr, "token %u slot %u row %u: %.9g, %.9g, reference %.9g\n", t, s, row, act_wave[i],
                                    act_grouped[i], ref);
                            fail("act against the CPU");
                        }
                        values++;
                    }
            }
            failed += diff_routed + diff_shared + diff_gate + repeat_differs != 0;

            // Decode's down kernel against the verify's pointer-offset twin.
            cuda_upload(ctx, y_a, y_zero, MAX_T * K * 4);
            cuda_upload(ctx, y_b, y_zero, MAX_T * K * 4);
            const ExpertsWavePush dp = {K, M, SLICE, 0, NU, 1};
            CudaBuf *down_a[] = {up_buf, act_a, y_a, routing, sh_gate_buf, gs_a}, *down_b[] = {up_buf, act_a, y_b, routing, sh_gate_buf, gs_a};
            run(down, K / 8, T, 256, down_a, 6, &dp, sizeof dp);
            run(down_t, K / 8, T, 256, down_b, 6, &dp, sizeof dp);
            download(y_a, y_wave, (size_t)T * K * 4);
            download(y_b, y_t, (size_t)T * K * 4);
            unsigned diff_down = 0;
            for (unsigned i = 0; i < T * K; i++) diff_down += memcmp(&y_wave[i], &y_t[i], 4) != 0 || y_wave[i] != y_wave[i];
            if (diff_down) printf("    down: %u of %u outputs differ between dmmv_q4k_experts_down_wave and _t\n", diff_down, T * K);
            down_failed += diff_down != 0;
            down_cases++;
            if (dump) {
                fwrite(act_wave, 4, (size_t)T * STRIDE, dump);
                fwrite(gs_wave, 4, T, dump);
                fwrite(act_grouped, 4, (size_t)T * STRIDE, dump);
                fwrite(y_wave, 4, (size_t)T * K, dump);
                fwrite(y_t, 4, (size_t)T * K, dump);
            }
            cases++;
        }
    }
    if (dump) fclose(dump);
    printf("down: decode's kernel and the verify twin agree bit for bit in %u of %u cases\n", down_cases - down_failed, down_cases);
    if (failed || down_failed) {
        printf("FAIL: gate/up differs in %u of %u cases, down in %u of %u\n", failed, cases, down_failed, down_cases);
        return 1;
    }
    printf("PASS %u cases (%zu act values checked against the CPU, %u experts with a second pass): grouped and per-token gate/up, "
           "and both down kernels, match bit for bit\n", cases, values, second_pass);
    return 0;
}
