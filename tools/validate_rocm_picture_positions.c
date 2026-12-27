// Run only on a GPU test host. No model is loaded.
// cc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -D__HIP_PLATFORM_AMD__=1 \
//   -Isrc/cuda -I/opt/rocm/include tools/validate_rocm_picture_positions.c \
//   src/rocm/rocm_shim.c -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib \
//   -lamdhip64 -lhiprtc -lhipblas -lm -o /tmp/validate-rocm-picture-positions
// ROCR_VISIBLE_DEVICES=<device> /tmp/validate-rocm-picture-positions
//
// Checks where Qwen4's kernels turn the tokens of a prompt with pictures.
// A picture's token has three positions, and pair i of its values turns by
// number i % 3. So each *_pictures kernel must give, pair by pair, the bits
// that its text kernel gives at one of the three, and all of the text
// kernel's bits for a token whose three are the same:
// - rope_batched_pictures and qwen4_qsa_q_pictures, token by token;
// - qwen4_qsa_pool_pictures, block by block, which turn as their first token;
// - qwen4_attn_front_kv_q8_pictures, whose keys and values must be those that
//   rms_norm, rope_batched_pictures and kv_cache_write_batched_q8 leave in the
//   cache, and whose cosines and sines those of qwen4_attn_front_kv_q8.
// Behind a picture, text turns by a position that is not its place in the
// cache: the kernels that take the difference as `shift` must give the bits
// they give without one for a token at that position.
#include "cuda_shim.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { unsigned text, row, column, unused; } Entry; // picture_positions.zig
typedef struct { unsigned N; float eps; } RmsPush;
typedef struct { unsigned stride, rope_dim, n_heads, base_position, freq_base_bits, attn_scale_bits; } RopePush;
typedef struct { unsigned kv_dim, dst_base, T; } KvWritePush;
typedef struct { unsigned dim, base, T, g0, kpool, rope_half; float eps; unsigned ring, shift; } KeyPush;
typedef struct { unsigned dim, base, rope_half; float eps; } QPush;
typedef struct { float eps; unsigned position, shift; } FrontPush;
typedef struct { unsigned head_dim; float eps; unsigned rope_dim, n_head, n_kv_head, position, shift; } QkvPush;

enum { HD = 256, HEADS = 16, KV_HEADS = 2, ROPE = 64, DIM = 128, IDX_HEADS = 4, KPOOL = 4, Q8_BLOCK = 36, NO_RING = 0xFFFFFFFFu };
enum { STRIDE = KV_HEADS * HD, ROW_BYTES = STRIDE / 32 * Q8_BLOCK };
static const float EPS = 1e-6f;

static CudaCtx *ctx;
static char *src;
static unsigned cases;

static void fail(const char *what) {
    fprintf(stderr, "FAIL: %s (%s)\n", what, cuda_last_error());
    exit(1);
}
static void *host(size_t bytes) {
    void *p = calloc(1, bytes ? bytes : 1);
    if (!p) fail("host allocation");
    return p;
}
static char *source(void) {
    FILE *f = fopen("src/shaders/cuda/kernels.cu", "rb");
    if (!f || fseek(f, 0, SEEK_END)) fail("open the kernel source from the repository's root");
    const long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) fail("source size");
    char *s = host((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) fail("read source");
    fclose(f);
    return s;
}
static CudaBuf *upload(const void *data, size_t bytes) {
    CudaBuf *b = cuda_create_buffer(ctx, bytes);
    if (!b) fail("device allocation");
    cuda_upload(ctx, b, data, bytes);
    return b;
}
static void *download(CudaBuf *b, size_t bytes) {
    void *p = host(bytes);
    cuda_download(ctx, b, p, bytes);
    return p;
}
static CudaPipe *pipe_of(const char *name) {
    CudaPipe *p = cuda_create_pipeline(ctx, src, name, NULL, 0);
    if (!p) fail(name);
    return p;
}
static void run(CudaPipe *p, unsigned gx, unsigned gy, unsigned block, CudaBuf **bufs, unsigned n, const void *push, size_t size, unsigned shared) {
    CudaCmd *cmd = cuda_begin_command(ctx);
    if (!cmd) fail("begin command");
    cuda_dispatch(cmd, p, (unsigned[]){gx, gy, 1}, (unsigned[]){block, 1, 1}, bufs, n, push, size, shared);
    cuda_commit_and_wait(cmd);
    if (*cuda_last_error()) fail("launch");
}

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
    return (uint32_t)(g_rng >> 32);
}
static float *values(size_t n) {
    float *v = host(n * 4);
    for (size_t i = 0; i < n; i++) v[i] = ((float)(rnd() % 200001) / 100000.0f - 1.0f) * 3.0f;
    return v;
}
static float *weights(unsigned n) {
    float *v = host((size_t)n * 4);
    for (unsigned i = 0; i < n; i++) v[i] = 1.0f + (float)(rnd() % 1000) / 5000.0f;
    return v;
}
static float to_float(uint16_t h) {
    const unsigned e = h >> 10 & 31, m = h & 1023;
    const float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf((float)(1024 + m), (int)e - 25);
    return h & 0x8000 ? -v : v;
}
static uint16_t to_half(float v) { // of a value in range, to the nearest
    uint16_t best = 0;
    float error = INFINITY;
    int e;
    frexpf(v, &e);
    const int q = e - 11 < -24 ? -24 : e - 11;
    const float scaled = nearbyintf(ldexpf(fabsf(v), -q));
    const unsigned m = (unsigned)scaled;
    for (unsigned h = 0; h < 2; h++) { // the plain and the carried form
        const unsigned bits = q == -24 && m < 1024 ? m : ((unsigned)(q + 25) << 10) + (m - 1024) + h;
        const float d = fabsf(to_float((uint16_t)bits) - fabsf(v));
        if (d < error) { error = d; best = (uint16_t)bits; }
    }
    return v < 0 ? best | 0x8000 : best;
}

// The entries of `n` places, some with pictures' tokens: `text` ones have the
// same position three times.
static Entry *entries(unsigned n, unsigned longest) {
    Entry *e = host((size_t)n * sizeof *e);
    for (unsigned i = 0; i < n; i++) {
        const unsigned at = rnd() % longest;
        e[i] = i % 5 == 4 ? (Entry){at, at, at, 0} : (Entry){at, at + rnd() % 128, at + rnd() % 128, 0};
    }
    return e;
}
static unsigned axis(const Entry *e, unsigned i) { return i % 3 == 0 ? e->text : i % 3 == 1 ? e->row : e->column; }

static void same(const char *what, const void *want, const void *got, size_t bytes, unsigned at) {
    if (!memcmp(want, got, bytes)) return;
    size_t i = 0;
    while (((const unsigned char *)want)[i] == ((const unsigned char *)got)[i]) i++;
    fprintf(stderr, "%s, token or block %u: byte %zu of %zu differs\n", what, at, i, bytes);
    fail("other bits than the text kernel's");
}
// `got` must be the heads of a token as the text kernel makes them at the
// entry's positions, pair by pair: `at[a]` is what it made at number a.
static void same_pairs(const char *what, const void *at[3], const void *got, unsigned heads, unsigned stride, unsigned half, size_t size, unsigned token) {
    for (unsigned h = 0; h < heads; h++) for (unsigned d = 0; d < stride; d++) {
        const unsigned pair = d < half ? d : d - half;
        const size_t i = ((size_t)h * stride + d) * size;
        const char *want = at[d < 2 * half ? pair % 3 : 0];
        if (memcmp(want + i, (const char *)got + i, size)) {
            fprintf(stderr, "%s: token or block %u, head %u, value %u differs\n", what, token, h, d);
            fail("other bits than the text kernel's at that position");
        }
    }
}

static float *frequencies(unsigned rope_dim) {
    float *f = host((size_t)rope_dim * 2);
    for (unsigned i = 0; i < rope_dim / 2; i++) f[i] = (float)pow(1e6, -2.0 * i / rope_dim);
    return f;
}

// rope_batched_pictures and qwen4_qsa_q_pictures: T tokens of which token t
// turns by entry first + t.
static void heads_turn(CudaPipe *text, CudaPipe *pictures, int indexer, unsigned heads, unsigned T, unsigned first, unsigned longest) {
    const unsigned stride = indexer ? DIM : HD, rope_dim = ROPE, block = indexer ? DIM : 256;
    const char *what = indexer ? "qwen4_qsa_q_pictures" : "rope_batched_pictures";
    const size_t row = (size_t)heads * stride;
    float *x = values(row * T), *w = weights(stride), *f = frequencies(rope_dim);
    Entry *e = entries(first + T, longest);
    CudaBuf *xb = upload(x, row * T * 4), *yb = upload(x, row * T * 4), *wb = upload(w, stride * 4), *fb = upload(f, rope_dim * 2), *eb = upload(e, (size_t)(first + T) * sizeof *e);
    if (indexer) {
        const QPush p = {DIM, first, rope_dim / 2, EPS};
        run(pictures, heads, T, block, (CudaBuf *[]){yb, wb, fb, eb}, 4, &p, sizeof p, 0);
    } else {
        const RopePush p = {stride, rope_dim, heads, first, 0, 0};
        run(pictures, heads, T, block, (CudaBuf *[]){xb, yb, fb, eb}, 4, &p, sizeof p, 0);
    }
    float *got = download(yb, row * T * 4);
    for (unsigned t = 0; t < T; t++) {
        float *at[3];
        for (unsigned a = 0; a < 3; a++) {
            CudaBuf *one = upload(x + row * t, row * 4), *out = upload(x + row * t, row * 4);
            const unsigned position = axis(&e[first + t], a);
            if (indexer) {
                const QPush p = {DIM, position, rope_dim / 2, EPS};
                run(text, heads, 1, block, (CudaBuf *[]){out, wb, fb}, 3, &p, sizeof p, 0);
            } else {
                const RopePush p = {stride, rope_dim, heads, position, 0, 0};
                run(text, heads, 1, block, (CudaBuf *[]){one, out, fb}, 3, &p, sizeof p, 0);
            }
            at[a] = download(out, row * 4);
            cuda_free_buffer(one); cuda_free_buffer(out);
        }
        // Without a turn at all, the comparison would say nothing.
        if (!memcmp(at[0], x + row * t, row * 4)) fail("the text kernel left the values alone");
        same_pairs(what, (const void *[]){at[0], at[1], at[2]}, got + row * t, heads, stride, rope_dim / 2, 4, t);
        if (t % 5 == (4 + 5 - first % 5) % 5) same(what, at[0], got + row * t, row * 4, t);
        for (unsigned a = 0; a < 3; a++) free(at[a]);
    }
    printf("PASS %s heads=%u T=%u first=%u longest=%u\n", what, heads, T, first, longest);
    cases++;
    CudaBuf *all[] = {xb, yb, wb, fb, eb};
    for (unsigned i = 0; i < 5; i++) cuda_free_buffer(all[i]);
    free(x); free(w); free(f); free(e); free(got);
}

// qwen4_qsa_pool_pictures: n blocks from g0 on, whose first tokens' entries
// are in a table that begins at place `from`; and qwen4_qsa_pool with a shift.
static void blocks_turn(CudaPipe *text, CudaPipe *pictures, unsigned g0, unsigned n, unsigned from, unsigned longest) {
    const unsigned end = (g0 + n) * KPOOL;
    uint16_t *raw = host((size_t)end * DIM * 2);
    for (size_t i = 0; i < (size_t)end * DIM; i++) raw[i] = to_half(((float)(rnd() % 20001) / 10000.0f - 1.0f) * 2.0f);
    float *w = weights(DIM), *f = frequencies(ROPE);
    Entry *e = entries(end - from, longest);
    const size_t bytes = (size_t)(g0 + n + 1) * DIM * 2;
    unsigned char *empty = host(bytes);
    memset(empty, 0xA5, bytes);
    CudaBuf *rb = upload(raw, (size_t)end * DIM * 2), *pb = upload(empty, bytes), *wb = upload(w, DIM * 4), *fb = upload(f, ROPE * 2), *eb = upload(e, (size_t)(end - from) * sizeof *e);
    const KeyPush p = {DIM, g0 * KPOOL, n * KPOOL, g0, KPOOL, ROPE / 2, EPS, NO_RING, 0u - from};
    run(pictures, n, 1, DIM, (CudaBuf *[]){rb, pb, wb, fb, eb}, 5, &p, sizeof p, 0);
    unsigned char *got = download(pb, bytes);
    same("qwen4_qsa_pool_pictures before its blocks", empty, got, (size_t)g0 * DIM * 2, 0);
    same("qwen4_qsa_pool_pictures behind its blocks", empty, got + (size_t)(g0 + n) * DIM * 2, DIM * 2, 0);
    for (unsigned g = g0; g < g0 + n; g++) {
        unsigned char *at[3];
        for (unsigned a = 0; a < 3; a++) {
            // The shift brings the block to where the picture's number says.
            const KeyPush one = {DIM, g * KPOOL, KPOOL, g, KPOOL, ROPE / 2, EPS, NO_RING, axis(&e[g * KPOOL - from], a) - g * KPOOL};
            run(text, 1, 1, DIM, (CudaBuf *[]){rb, pb, wb, fb}, 4, &one, sizeof one, 0);
            at[a] = download(pb, bytes);
        }
        const size_t row = (size_t)g * DIM * 2;
        same_pairs("qwen4_qsa_pool_pictures", (const void *[]){at[0] + row, at[1] + row, at[2] + row}, got + row, 1, DIM, ROPE / 2, 2, g);
        for (unsigned a = 0; a < 3; a++) free(at[a]);
    }
    // A shift is the same as standing there: the block's keys, further on.
    for (unsigned ahead = 1; ahead <= g0; ahead += g0 / 3 + 1) {
        const unsigned g = g0 - ahead;
        const KeyPush there = {DIM, g0 * KPOOL, KPOOL, g0, KPOOL, ROPE / 2, EPS, NO_RING, 0u - ahead * KPOOL};
        run(text, 1, 1, DIM, (CudaBuf *[]){rb, pb, wb, fb}, 4, &there, sizeof there, 0);
        unsigned char *shifted = download(pb, bytes);
        uint16_t *moved = host((size_t)(g + 1) * KPOOL * DIM * 2);
        memcpy(moved + (size_t)g * KPOOL * DIM, raw + (size_t)g0 * KPOOL * DIM, KPOOL * DIM * 2);
        CudaBuf *mb = upload(moved, (size_t)(g + 1) * KPOOL * DIM * 2);
        const KeyPush here = {DIM, g * KPOOL, KPOOL, g, KPOOL, ROPE / 2, EPS, NO_RING, 0};
        run(text, 1, 1, DIM, (CudaBuf *[]){mb, pb, wb, fb}, 4, &here, sizeof here, 0);
        unsigned char *plain = download(pb, bytes);
        same("qwen4_qsa_pool with a shift", plain + (size_t)g * DIM * 2, shifted + (size_t)g0 * DIM * 2, DIM * 2, g0);
        cuda_free_buffer(mb);
        free(shifted); free(moved); free(plain);
    }
    printf("PASS qwen4_qsa_pool_pictures g0=%u n=%u from=%u longest=%u\n", g0, n, from, longest);
    cases++;
    CudaBuf *all[] = {rb, pb, wb, fb, eb};
    for (unsigned i = 0; i < 5; i++) cuda_free_buffer(all[i]);
    free(raw); free(w); free(f); free(e); free(empty); free(got);
}

typedef struct { CudaPipe *rms, *rope, *write, *front, *front_text, *qkv; } FrontPipes;

// qwen4_attn_front_kv_q8_pictures, and the text front-ends with a shift.
static void keys_turn(const FrontPipes *pipes, unsigned position, unsigned T, unsigned from, unsigned longest) {
    const size_t floats = (size_t)T * STRIDE, cache = (size_t)(position + T + 1) * ROW_BYTES;
    float *k = values(floats), *v = values(floats), *w = weights(HD), *f = frequencies(ROPE);
    Entry *e = entries(position + T - from, longest);
    unsigned char *empty = host(cache);
    memset(empty, 0xA5, cache);
    CudaBuf *kb = upload(k, floats * 4), *vb = upload(v, floats * 4), *wb = upload(w, HD * 4), *fb = upload(f, ROPE * 2), *eb = upload(e, (size_t)(position + T - from) * sizeof *e);
    CudaBuf *kc = upload(empty, cache), *vc = upload(empty, cache), *turn = upload(empty, (size_t)T * 256);
    const FrontPush p = {EPS, position, 0u - from};
    run(pipes->front, 2 * KV_HEADS, T, 256, (CudaBuf *[]){kb, vb, wb, fb, turn, kc, vc, eb}, 8, &p, sizeof p, 0);
    unsigned char *got_k = download(kc, cache), *got_v = download(vc, cache);
    float *got_turn = download(turn, (size_t)T * 256);

    // The separate launches, on a copy that is normed and turned in place.
    CudaBuf *kt = upload(k, floats * 4), *kc2 = upload(empty, cache), *vc2 = upload(empty, cache);
    const RmsPush rms = {HD, EPS};
    const RopePush rope = {HD, ROPE, KV_HEADS, position - from, 0, 0};
    const KvWritePush write = {STRIDE, position, T};
    run(pipes->rms, KV_HEADS * T, 1, 256, (CudaBuf *[]){kt, wb, kt}, 3, &rms, sizeof rms, 0);
    run(pipes->rope, KV_HEADS, T, 256, (CudaBuf *[]){kt, kt, fb, eb}, 4, &rope, sizeof rope, 0);
    run(pipes->write, (STRIDE + 63) / 64, T, 64, (CudaBuf *[]){kt, kc2, vb, vc2}, 4, &write, sizeof write, 0);
    unsigned char *want_k = download(kc2, cache), *want_v = download(vc2, cache);
    same("qwen4_attn_front_kv_q8_pictures, keys", want_k, got_k, cache, position);
    same("qwen4_attn_front_kv_q8_pictures, values", want_v, got_v, cache, position);
    if (!memcmp(got_k + (size_t)position * ROW_BYTES, empty, ROW_BYTES)) fail("no keys were written");

    for (unsigned t = 0; t < T; t += T > 40 ? 7 : 1) {
        CudaBuf *k1 = upload(k + (size_t)t * STRIDE, STRIDE * 4), *v1 = upload(v + (size_t)t * STRIDE, STRIDE * 4);
        for (unsigned a = 0; a < 3; a++) {
            const FrontPush one = {EPS, position + t, axis(&e[position + t - from], a) - (position + t)};
            run(pipes->front_text, 2 * KV_HEADS, 1, 256, (CudaBuf *[]){k1, v1, wb, fb, turn, kc, vc}, 7, &one, sizeof one, 0);
            float *at = download(turn, 256);
            for (unsigned i = a; i < 32; i += 3) same("qwen4_attn_front_kv_q8_pictures, cosine and sine", at + 2 * i, got_turn + (size_t)t * 64 + 2 * i, 8, t);
            free(at);
        }
        cuda_free_buffer(k1); cuda_free_buffer(v1);
    }

    // Text at `position` of the cache that turns to another position: the bits
    // of the same token at that place.
    const unsigned to = e[0].text % (position + 1);
    float *qg = values((size_t)HEADS * HD * 2);
    unsigned char *place[2][2];
    float *q[2], *gate[2], *kn[2];
    for (unsigned s = 0; s < 2; s++) {
        const QkvPush qp = {HD, EPS, ROPE, HEADS, KV_HEADS, s ? position : to, s ? to - position : 0};
        CudaBuf *qb = upload(qg, (size_t)HEADS * HD * 8), *k1 = upload(k, STRIDE * 4), *v1 = upload(v, STRIDE * 4), *qo = upload(qg, (size_t)HEADS * HD * 4), *go = upload(qg, (size_t)HEADS * HD * 4);
        run(pipes->qkv, HEADS + 2 * KV_HEADS, 1, 256, (CudaBuf *[]){qb, k1, v1, wb, wb, fb, qo, go, kc, vc}, 10, &qp, sizeof qp, HD * 4);
        unsigned char *kd = download(kc, cache), *vd = download(vc, cache);
        place[s][0] = host(ROW_BYTES); place[s][1] = host(ROW_BYTES);
        memcpy(place[s][0], kd + (size_t)qp.position * ROW_BYTES, ROW_BYTES);
        memcpy(place[s][1], vd + (size_t)qp.position * ROW_BYTES, ROW_BYTES);
        q[s] = download(qo, (size_t)HEADS * HD * 4); gate[s] = download(go, (size_t)HEADS * HD * 4); kn[s] = download(k1, STRIDE * 4);
        CudaBuf *used[] = {qb, k1, v1, qo, go};
        for (unsigned i = 0; i < 5; i++) cuda_free_buffer(used[i]);
        free(kd); free(vd);
    }
    same("qwen_norm_rope_qkv_q8 with a shift, queries", q[0], q[1], (size_t)HEADS * HD * 4, position);
    same("qwen_norm_rope_qkv_q8 with a shift, gates", gate[0], gate[1], (size_t)HEADS * HD * 4, position);
    same("qwen_norm_rope_qkv_q8 with a shift, turned keys", kn[0], kn[1], STRIDE * 4, position);
    same("qwen_norm_rope_qkv_q8 with a shift, cached keys", place[0][0], place[1][0], ROW_BYTES, position);
    same("qwen_norm_rope_qkv_q8 with a shift, cached values", place[0][1], place[1][1], ROW_BYTES, position);

    printf("PASS qwen4_attn_front_kv_q8_pictures position=%u T=%u from=%u longest=%u\n", position, T, from, longest);
    cases++;
    for (unsigned s = 0; s < 2; s++) { free(place[s][0]); free(place[s][1]); free(q[s]); free(gate[s]); free(kn[s]); }
    CudaBuf *all[] = {kb, vb, wb, fb, eb, kc, vc, turn, kt, kc2, vc2};
    for (unsigned i = 0; i < sizeof all / sizeof all[0]; i++) cuda_free_buffer(all[i]);
    free(k); free(v); free(w); free(f); free(e); free(empty); free(got_k); free(got_v); free(got_turn); free(want_k); free(want_v); free(qg);
}

int main(void) {
    src = source();
    ctx = cuda_init(0);
    if (!ctx) fail("GPU init");
    CudaPipe *rope = pipe_of("rope_batched"), *rope_p = pipe_of("rope_batched_pictures");
    CudaPipe *q = pipe_of("qwen4_qsa_q"), *q_p = pipe_of("qwen4_qsa_q_pictures");
    CudaPipe *pool = pipe_of("qwen4_qsa_pool"), *pool_p = pipe_of("qwen4_qsa_pool_pictures");
    const FrontPipes front = {
        .rms = pipe_of("rms_norm"), .rope = rope_p, .write = pipe_of("kv_cache_write_batched_q8"), .front = pipe_of("qwen4_attn_front_kv_q8_pictures"),
        .front_text = pipe_of("qwen4_attn_front_kv_q8"), .qkv = pipe_of("qwen_norm_rope_qkv_q8"),
    };
    const unsigned longest[] = {300, 262144, 1048000};
    for (unsigned i = 0; i < 3; i++) {
        heads_turn(rope, rope_p, 0, HEADS, 11, 0, longest[i]);
        heads_turn(rope, rope_p, 0, KV_HEADS, 37, 5, longest[i]);
        heads_turn(q, q_p, 1, IDX_HEADS, 23, 0, longest[i]);
        heads_turn(q, q_p, 1, IDX_HEADS, 9, 1003, longest[i]);
        blocks_turn(pool, pool_p, 0, 17, 0, longest[i]);
        blocks_turn(pool, pool_p, 41, 30, 160, longest[i]);
        blocks_turn(pool, pool_p, 5000, 9, 20000, longest[i]);
        keys_turn(&front, 0, 16, 0, longest[i]);
        keys_turn(&front, 517, 128, 516, longest[i]);
        keys_turn(&front, 40003, 33, 39000, longest[i]);
    }
    printf("PASS %u cases\n", cases);
    return 0;
}
