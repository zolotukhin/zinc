// Qwen4's block drafter, DFlash2 (ROCm; compiled in one module after kernels.cu and
// qwen4_rows.cu, whose helpers it uses).
//
// Five small transformer layers propose the seven tokens after the last one in one
// pass over eight positions: that token and seven masks. They also attend to up to
// 2,032 positions before it, whose keys and values come from the target's activations
// there: the inputs of five of its recurrent layers (dflash_mix, dflash_context).
// The launches of a draft take sets of eight rows, one after another in every buffer: a
// set has one text, or the first four rows of two, or the first two of four. No row sees
// those after it, so that a draft can stop before the eighth.
//
// The target checks every proposal, so nothing here has to repeat another kernel's
// words. The weights are a 4-bit copy of the file's 8-bit ones (dflash_quantize) and
// the activations int8, which proposes as well: a verify of seven brought 5.1 tokens
// of code instead of 5.0, and 3.3 of an explanation with either.
//
// A launch's blocks each hold the whole input of the eight positions in shared memory
// and own whole rows of weights. A wave asks for all its weights before anything else.
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
namespace qwen4_dflash {
using qwen4_rows::shared_barrier;

enum { kTokens = 8, kWidth = 2048, kGroups = kWidth / 32, kRecord = kGroups * 18, kHead = 128, kDyn = 512, kFf = 6144 };
typedef _Float16 Half8 __attribute__((ext_vector_type(8)));
typedef float Float8 __attribute__((ext_vector_type(8)));

// ---- Weights ----------------------------------------------------------------------
// A record has 2,048 columns of a row in groups of 32 with a scale each: 16 bytes a
// group, of which byte 4 k + m has column 8 k + m in its low half and 8 k + 4 + m in
// its high one, each plus 8; then the scales as halves, group l's and l + 32's side by
// side. grid = {8, records}, block = 256, from Q8_0 rows: of eight scales the one that
// leaves the smallest squared error, itself the best for the values it rounds to.
extern "C" __global__ __launch_bounds__(256) void dflash_quantize(const unsigned char* q8, unsigned char* out) {
    const unsigned lane = threadIdx.x & 31u, group = blockIdx.x * 8u + (threadIdx.x >> 5);
    const unsigned char* block = q8 + ((size_t)blockIdx.y * kGroups + group) * 34u;
    const float x = (float)((const signed char*)block)[2u + lane] * zinc_half_to_float(*(const unsigned short*)block);
    float peak = x;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = zinc_shfl_xor(peak, o);
        if (fabsf(other) > fabsf(peak) || (fabsf(other) == fabsf(peak) && other > peak)) peak = other;
    }
    float best = 0.0f, scale = 0.0f, code = 0.0f;
    if (peak != 0.0f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float per = (i == 0 ? -8.0f : i == 1 ? -7.5f : i == 2 ? -8.5f : i == 3 ? -9.0f : i == 4 ? -7.0f : i == 5 ? -9.6f : i == 6 ? -10.4f : -11.2f) / peak;
            const float q = fminf(fmaxf(rintf(x * per), -8.0f), 7.0f);
            const float qx = zinc_warp_reduce_sum_full(q * x), qq = zinc_warp_reduce_sum_full(q * q);
            if (qq > 0.0f && qx * qx / qq > best) {
                best = qx * qx / qq;
                scale = qx / qq;
                code = q;
            }
        }
    }
    unsigned char* record = out + (size_t)blockIdx.y * kRecord;
    const unsigned low = (unsigned)((int)code + 8), high = zinc_shfl_xor(low, 4);
    if ((lane & 4u) == 0u) record[group * 16u + (lane >> 3) * 4u + (lane & 3u)] = (unsigned char)(low | high << 4);
    if (lane == 0u) ((_Float16*)(record + kGroups * 16u))[(group & 31u) * 2u + (group >> 5)] = (_Float16)scale;
}

// ---- Activations ------------------------------------------------------------------
// 2,048 columns of eight tokens: bytes 4 j .. of group b at q[t][j][b], each group with
// a scale. `bias` takes back the 8 that the weights have on top.
struct Input {
    unsigned q[kTokens][8][kGroups];
    float scale[kTokens][kGroups];
    union {
        float inverse[kTokens][kGroups];
        int bias[kTokens][kGroups];
    };
};
// A thread's eight columns of each token: 256 k + threadIdx.x at [t][k].
typedef float Columns[kTokens][8];

__device__ __forceinline__ void load_columns(Columns& v, const float* x, unsigned last) {
#pragma unroll
    for (unsigned t = 0; t < kTokens; ++t)
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) v[t][k] = x[(size_t)(t < last ? t : last) * kWidth + 256u * k + threadIdx.x];
}
// Each token over its root mean square, times `w`.
__device__ __forceinline__ void normalize(Columns& v, float (&parts)[kTokens][8], const float* w) {
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    float ss[kTokens], wv[8];
#pragma unroll
    for (unsigned k = 0; k < 8u; ++k) wv[k] = w[256u * k + threadIdx.x];
#pragma unroll
    for (unsigned t = 0; t < kTokens; ++t) {
        ss[t] = 0.0f;
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) ss[t] = fmaf(v[t][k], v[t][k], ss[t]);
    }
    zinc_warp_sums<kTokens>(ss, lane);
    if ((lane & zinc_warp_sums_copies<kTokens>()) == 0u) parts[zinc_warp_sums_base<kTokens>(lane)][wid] = ss[0];
    shared_barrier();
#pragma unroll
    for (unsigned t = 0; t < kTokens; ++t) {
        float s = 0.0f;
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) s += parts[t][i];
        const float inverse = rsqrtf(s * (1.0f / kWidth) + 1e-6f);
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) v[t][k] = v[t][k] * inverse * wv[k];
    }
}
// Mix each token with the one before it. Every 16 columns have two weights of their
// own a token (`dyn`) on top of the layer's (`base`).
// A text's first token has none.
__device__ __forceinline__ void convolve(Columns& v, const float* base, const float* dyn, unsigned length) {
#pragma unroll
    for (unsigned k = 0; k < 8u; ++k) {
        const unsigned c = 256u * k + threadIdx.x;
        const float b0 = base[c], b1 = base[kWidth + c];
        float before = 0.0f;
#pragma unroll
        for (unsigned t = 0; t < kTokens; ++t) {
            const float x = v[t][k];
            v[t][k] = fmaf(b0 + dyn[t * kDyn + (c >> 4)], x, (b1 + dyn[t * kDyn + 128u + (c >> 4)]) * before);
            before = ((t + 1u) & (length - 1u)) != 0u ? x : 0.0f;
        }
    }
}
// zinc_warp_sums with a maximum instead of a sum.
template<int C, unsigned O = 16u> __device__ __forceinline__ void wave_max(float* v, unsigned lane) {
    if constexpr (O != 0u) {
        if constexpr (C % 2 == 0) {
            const bool hi = (lane & O) != 0u;
#pragma unroll
            for (int k = 0; k < C / 2; ++k) v[k] = fmaxf(hi ? v[C / 2 + k] : v[k], zinc_shfl_xor(hi ? v[k] : v[C / 2 + k], (int)O));
            wave_max<C / 2, O / 2u>(v, lane);
        } else {
#pragma unroll
            for (int k = 0; k < C; ++k) v[k] = fmaxf(v[k], zinc_shfl_xor(v[k], (int)O));
            wave_max<C, O / 2u>(v, lane);
        }
    }
}
__device__ __forceinline__ void store_input(Input& in, const Columns& v) {
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5;
    float m[kTokens * 8];
#pragma unroll
    for (unsigned i = 0; i < kTokens * 8u; ++i) m[i] = fabsf(v[i >> 3][i & 7u]);
    wave_max<kTokens * 8>(m, lane);
#pragma unroll
    for (unsigned f = 0; f < 2u; ++f) {
        const unsigned i = zinc_warp_sums_base<kTokens * 8>(lane) + f, b = wid + 8u * (i & 7u);
        const float step = m[f] * (1.0f / 127.0f);
        in.scale[i >> 3][b] = step;
        in.inverse[i >> 3][b] = step > 0.0f ? 1.0f / step : 0.0f;
    }
    shared_barrier();
#pragma unroll
    for (unsigned t = 0; t < kTokens; ++t)
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) {
            const unsigned b = wid + 8u * k;
            ((signed char*)&in.q[t][lane >> 2][b])[lane & 3u] = (signed char)(int)rintf(v[t][k] * in.inverse[t][b]);
        }
    shared_barrier();
#pragma unroll
    for (unsigned f = 0; f < 2u; ++f) {
        const unsigned t = (me + 256u * f) >> 6, b = me & 63u;
        int sum = 0;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) sum = __builtin_amdgcn_sudot4(true, (int)in.q[t][j][b], false, 0x01010101, sum, false);
        in.bias[t][b] = -8 * sum;
    }
    shared_barrier();
}

// ---- Rows times tokens --------------------------------------------------------------
// R rows of 2,048 columns. Lane l has groups l and l + 32 of each.
template<int R> struct Rows {
    unsigned w[2][R][4], scales[R];
    __device__ __forceinline__ void load(int r, const unsigned char* record) {
        const unsigned lane = threadIdx.x & 31u;
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
            const uint4 a = ((const uint4*)record)[lane + 32u * h];
            w[h][r][0] = a.x; w[h][r][1] = a.y; w[h][r][2] = a.z; w[h][r][3] = a.w;
        }
        scales[r] = ((const unsigned*)(record + kGroups * 16u))[lane];
    }
    // sums[8 r + t] += row r times token t
    __device__ __forceinline__ void add(const Input& in, float (&sums)[R * kTokens]) const {
        const unsigned lane = threadIdx.x & 31u;
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
            const unsigned b = lane + 32u * h;
            float d[R];
            unsigned u[R][8];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                d[r] = zinc_half_to_float((unsigned short)(h ? scales[r] >> 16 : scales[r] & 0xffffu));
#pragma unroll
                for (unsigned k = 0; k < 4u; ++k) {
                    u[r][2u * k] = w[h][r][k] & 0x0f0f0f0fu;
                    u[r][2u * k + 1u] = (w[h][r][k] >> 4) & 0x0f0f0f0fu;
                }
            }
#pragma unroll
            for (unsigned t = 0; t < kTokens; ++t) {
                const int bias = in.bias[t][b];
                const float scale = in.scale[t][b];
                int dot[R];
#pragma unroll
                for (int r = 0; r < R; ++r) dot[r] = bias;
#pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    const unsigned x = in.q[t][j][b];
#pragma unroll
                    for (int r = 0; r < R; ++r) dot[r] = __builtin_amdgcn_sudot4(false, (int)u[r][j], true, (int)x, dot[r], false);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) sums[r * kTokens + t] = fmaf((float)dot[r] * scale, d[r], sums[r * kTokens + t]);
            }
        }
    }
};
template<int C> __device__ __forceinline__ void clear(float (&v)[C]) {
#pragma unroll
    for (int i = 0; i < C; ++i) v[i] = 0.0f;
}

// Tokens of each text: 8, 4 or 2.
struct TextPush { unsigned length; };

// x = `norm` times h over its root mean square, and y = w x for `rows` rows of 2,048
// columns. With `skip` = 1 x is without each text's first token.
// grid = {sets, rows / 16: 8 or more}.
struct ProjectPush { unsigned rows, skip, length; };
extern "C" __global__ __launch_bounds__(256) void dflash_project(const float* h, const float* norm, const unsigned char* w, float* x, float* y, ProjectPush pc) {
    __shared__ Input in;
    __shared__ float parts[kTokens][8];
    const unsigned me = threadIdx.x, lane = me & 31u, set = blockIdx.x, row = blockIdx.y * 16u + (me >> 5) * 2u;
    Rows<2> a;
    a.load(0, w + (size_t)row * kRecord);
    a.load(1, w + (size_t)(row + 1u) * kRecord);
    Columns v;
    load_columns(v, h + (size_t)set * (kTokens * kWidth), kTokens - 1u);
    normalize(v, parts, norm);
    const unsigned to = set * kTokens + blockIdx.y, before = pc.skip * ((to >> __builtin_ctz(pc.length)) + 1u);
#pragma unroll
    for (unsigned t = 0; t < kTokens; ++t)
        if (blockIdx.y == t && (t & (pc.length - 1u)) >= pc.skip)
#pragma unroll
            for (unsigned k = 0; k < 8u; ++k) x[(size_t)(to - before) * kWidth + 256u * k + me] = v[t][k];
    store_input(in, v);
    float sums[2 * kTokens];
    clear(sums);
    a.add(in, sums);
    zinc_warp_sums<2 * kTokens>(sums, lane);
    if ((lane & zinc_warp_sums_copies<2 * kTokens>()) != 0u) return;
    const unsigned i = zinc_warp_sums_base<2 * kTokens>(lane);
    y[(set * kTokens + (i & 7u)) * pc.rows + row + (i >> 3)] = sums[0];
}

// The convolved x times Q's 2,048 rows (blocks 0 .. 63), K's and V's 256 (64 .. 79).
// grid = {sets, 80}.
extern "C" __global__ __launch_bounds__(256) void dflash_qkv(const float* x, const float* base, const float* dyn, const unsigned char* wq, const unsigned char* wk,
                                                             const unsigned char* wv, float* q, float* k, float* v, TextPush pc) {
    __shared__ Input in;
    const unsigned lane = threadIdx.x & 31u, set = blockIdx.x, b = blockIdx.y, rows = b < 64u ? 2048u : 256u;
    const unsigned row = (b < 64u ? b : b & 7u) * 32u + (threadIdx.x >> 5) * 4u;
    const unsigned char* w = b < 64u ? wq : b < 72u ? wk : wv;
    float* y = b < 64u ? q : b < 72u ? k : v;
    Rows<4> a;
#pragma unroll
    for (int r = 0; r < 4; ++r) a.load(r, w + (size_t)(row + (unsigned)r) * kRecord);
    Columns c;
    load_columns(c, x + (size_t)set * (kTokens * kWidth), kTokens - 1u);
    convolve(c, base, dyn + set * (kTokens * kDyn), pc.length);
    store_input(in, c);
    float sums[4 * kTokens];
    clear(sums);
    a.add(in, sums);
    zinc_warp_sums<4 * kTokens>(sums, lane);
    const unsigned i = zinc_warp_sums_base<4 * kTokens>(lane);
    y[(set * kTokens + (i & 7u)) * rows + row + (i >> 3)] = sums[0];
}

// h += the convolved products of 32 rows, of which `out` has [row][token].
__device__ __forceinline__ void add_residual(const float (&out)[32][kTokens], float* h, const float* base, const float* dyn, unsigned row0, unsigned set, unsigned length) {
    const unsigned r = threadIdx.x >> 3, t = threadIdx.x & 7u, row = row0 + r;
    const float before = (t & (length - 1u)) != 0u ? out[r][t - 1u] : 0.0f;
    dyn += set * (kTokens * kDyn);
    h[(set * kTokens + t) * kWidth + row] += fmaf(base[row] + dyn[t * kDyn + (row >> 4)], out[r][t], (base[kWidth + row] + dyn[t * kDyn + 128u + (row >> 4)]) * before);
}
// The attention's output projection. grid = {sets, 64}.
extern "C" __global__ __launch_bounds__(256) void dflash_out(const float* a, const unsigned char* w, const float* base, const float* dyn, float* h, TextPush pc) {
    __shared__ Input in;
    __shared__ float out[32][kTokens];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, set = blockIdx.x, row = blockIdx.y * 32u;
    Rows<4> m;
#pragma unroll
    for (int r = 0; r < 4; ++r) m.load(r, w + (size_t)(row + wid * 4u + (unsigned)r) * kRecord);
    Columns v;
    load_columns(v, a + (size_t)set * (kTokens * kWidth), kTokens - 1u);
    store_input(in, v);
    float sums[4 * kTokens];
    clear(sums);
    m.add(in, sums);
    zinc_warp_sums<4 * kTokens>(sums, lane);
    const unsigned i = zinc_warp_sums_base<4 * kTokens>(lane);
    out[wid * 4u + (i >> 3)][i & 7u] = sums[0];
    shared_barrier();
    add_residual(out, h, base, dyn, row, set, pc.length);
}

// silu(gate x) * (up x) of the convolved x, as int8 with a scale and a bias for each 32
// of the 6,144 values. grid = {sets, 96}, 64 rows of both a block: six waves a SIMD hold
// all of one set's at once.
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6))) void dflash_gate_up(const float* x, const float* base, const float* dyn, const unsigned char* wg, const unsigned char* wu,
                                                                 signed char* q, float* scale, int* bias, TextPush pc) {
    __shared__ Input in;
    __shared__ float act[kTokens][64];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, set = blockIdx.x, row0 = blockIdx.y * 64u;
    Rows<4> m[4]; // gate's two rows, then up's
    const auto fetch = [&](unsigned p) {
#pragma unroll
        for (unsigned r = 0; r < 4u; ++r) m[p].load((int)r, (r < 2u ? wg : wu) + (size_t)(row0 + 16u * p + 2u * wid + (r & 1u)) * kRecord);
    };
    fetch(0u);
    fetch(1u);
    {
        Columns c;
        load_columns(c, x + (size_t)set * (kTokens * kWidth), kTokens - 1u);
        convolve(c, base, dyn + set * (kTokens * kDyn), pc.length);
        store_input(in, c);
    }
#pragma unroll
    for (unsigned p = 0; p < 4u; ++p) {
        float sums[4 * kTokens];
        clear(sums);
        m[p].add(in, sums);
        zinc_res_sched_fence();
        if (p < 2u) fetch(p + 2u);
        zinc_warp_sums<4 * kTokens>(sums, lane);
        const unsigned i = zinc_warp_sums_base<4 * kTokens>(lane); // up's values are gate's lanes + 16
        const float up = zinc_shfl_xor(sums[0], 16), gate = sums[0];
        if ((lane & 16u) == 0u) act[i & 7u][16u * p + 2u * wid + (i >> 3)] = gate / (1.0f + expf(-gate)) * up;
    }
    shared_barrier();
    // Wave t finishes token t.
#pragma unroll
    for (unsigned f = 0; f < 2u; ++f) {
        const float value = act[wid][lane + 32u * f];
        float m1[1] = {fabsf(value)};
        wave_max<1>(m1, lane);
        const float step = m1[0] * (1.0f / 127.0f);
        const int code = step > 0.0f ? (int)rintf(value / step) : 0;
        int sum = code;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += zinc_shfl_xor(sum, o);
        const unsigned group = (set * kTokens + wid) * (kFf / 32u) + blockIdx.y * 2u + f;
        q[group * 32u + lane] = (signed char)code;
        if (lane == 0u) {
            scale[group] = step;
            bias[group] = -8 * sum;
        }
    }
}

// The feed-forward's down projection. grid = {sets, 64}.
extern "C" __global__ __launch_bounds__(256) void dflash_down(const signed char* q, const float* scale, const int* bias, const unsigned char* w, const float* base,
                                                              const float* dyn, float* h, TextPush pc) {
    __shared__ Input in[3];
    __shared__ float out[32][kTokens];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, set = blockIdx.x, row = blockIdx.y * 32u;
    Rows<4> m[3];
#pragma unroll
    for (unsigned p = 0; p < 3u; ++p)
#pragma unroll
        for (unsigned r = 0; r < 4u; ++r) m[p].load((int)r, w + ((size_t)(row + wid * 4u + r) * 3u + p) * kRecord);
    // Wave t brings token t.
#pragma unroll
    for (unsigned n = 0; n < 12u; ++n) {
        const unsigned i = lane + 32u * n, group = i >> 1, j = (i & 1u) * 4u;
        const uint4 a = ((const uint4*)(q + (set * kTokens + wid) * kFf))[i];
        Input& part = in[n >> 2];
        part.q[wid][j][group & 63u] = a.x;
        part.q[wid][j + 1u][group & 63u] = a.y;
        part.q[wid][j + 2u][group & 63u] = a.z;
        part.q[wid][j + 3u][group & 63u] = a.w;
    }
#pragma unroll
    for (unsigned n = 0; n < 6u; ++n) {
        const unsigned group = lane + 32u * n;
        in[n >> 1].scale[wid][group & 63u] = scale[(set * kTokens + wid) * (kFf / 32u) + group];
        in[n >> 1].bias[wid][group & 63u] = bias[(set * kTokens + wid) * (kFf / 32u) + group];
    }
    shared_barrier();
    float sums[4 * kTokens];
    clear(sums);
#pragma unroll
    for (unsigned p = 0; p < 3u; ++p) m[p].add(in[p], sums);
    zinc_warp_sums<4 * kTokens>(sums, lane);
    const unsigned i = zinc_warp_sums_base<4 * kTokens>(lane);
    out[wid * 4u + (i >> 3)][i & 7u] = sums[0];
    shared_barrier();
    add_residual(out, h, base, dyn, row, set, pc.length);
}

// ---- Attention ----------------------------------------------------------------------
// cos and sin of `position` times frequency d: from a table of positions 0 .. 1023 and,
// behind it, one of the multiples of 1,024.
__device__ __forceinline__ float2 turn(const float2* turns, unsigned position, unsigned d) {
    const float2 a = turns[(position & 1023u) * 64u + d], b = turns[(size_t)(1024u + (position >> 10)) * 64u + d];
    return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
// A lane's half of one of 16 vectors of 128 values, eight at a time: value 16 j + 8 (lane >> 4) + i
// at [j][i]. Over their root mean square, times `norm`, turned by `position`.
__device__ __forceinline__ void finish_vector(float (&v)[8][8], const float* norm, const float2* turns, unsigned position) {
    const unsigned half = (threadIdx.x >> 4 & 1u) * 8u;
    float ss = 0.0f;
#pragma unroll
    for (unsigned i = 0; i < 64u; ++i) ss = fmaf(v[i >> 3][i & 7u], v[i >> 3][i & 7u], ss);
    ss += zinc_shfl_xor(ss, 16);
    const float inverse = rsqrtf(ss * (1.0f / kHead) + 1e-6f);
#pragma unroll
    for (unsigned j = 0; j < 4u; ++j)
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            const unsigned d = 16u * j + half + i;
            const float2 cs = turn(turns, position, d);
            const float a = v[j][i] * inverse * norm[d], b = v[j + 4u][i] * inverse * norm[d + 64u];
            v[j][i] = fmaf(a, cs.x, -(b * cs.y));
            v[j + 4u][i] = fmaf(a, cs.y, b * cs.x);
        }
}
__device__ __forceinline__ Half8 halves(const float (&v)[8]) {
    return Half8{(_Float16)v[0], (_Float16)v[1], (_Float16)v[2], (_Float16)v[3], (_Float16)v[4], (_Float16)v[5], (_Float16)v[6], (_Float16)v[7]};
}
// The cache: `capacity` positions a layer and slot, the keys as [position][2 heads][128],
// the values as [16 positions][2 heads][128][position of the 16]. A slot's five layers lie
// together.
//
// grid = {2 key heads, pairs of tokens, texts}, block = 512. A block has 16 queries: two
// tokens times the eight heads that share a key head. Its waves split the keys: first
// the text's `length` own, of which a token sees those up to itself, then the cache's
// from `start` to `position`, 16 at a time.
enum { kLayers = 5, kTexts = 8 };
struct Place { unsigned position, start, slot; };
struct AttentionPush { unsigned capacity, length; Place text[kTexts]; };
extern "C" __global__ __launch_bounds__(512) void dflash_attention(const float* q, const float* k, const float* v, const float* q_norm, const float* k_norm, const float2* turns,
                                                                   const _Float16* keys, const _Float16* values, float* out, AttentionPush push) {
    enum { kWaves = 16, kMine = 8 };
    const struct { unsigned position, start, capacity, length; } pc = {push.text[blockIdx.z].position, push.text[blockIdx.z].start, push.capacity, push.length};
    {
        const size_t cache = (size_t)push.text[blockIdx.z].slot * kLayers * pc.capacity * (2u * kHead);
        keys += cache;
        values += cache;
        const unsigned row = blockIdx.z * pc.length;
        q += (size_t)row * kWidth;
        out += (size_t)row * kWidth;
        k += row * (2u * kHead);
        v += row * (2u * kHead);
    }
    __shared__ float peaks[kWaves][16], totals[kWaves][16], swap[kWaves][16][32];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, n = lane & 15u, half = (lane >> 4) * 8u, g = blockIdx.x;
    const unsigned token = blockIdx.y * 2u + (n >> 3), head = g * 8u + (n & 7u);
    const unsigned first = pc.start >> 4, tiles = ((pc.position + 15u) >> 4) - first + 1u;
    Half8 query[8];
    {
        float a[8][8];
        const float* from = q + (size_t)token * kWidth + head * kHead + half;
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            const float4 lo = *(const float4*)(from + 16u * j), hi = *(const float4*)(from + 16u * j + 4u);
            a[j][0] = lo.x; a[j][1] = lo.y; a[j][2] = lo.z; a[j][3] = lo.w; a[j][4] = hi.x; a[j][5] = hi.y; a[j][6] = hi.z; a[j][7] = hi.w;
        }
        finish_vector(a, q_norm, turns, pc.position + token);
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) query[j] = halves(a[j]);
    }
    // score[m][i]: of this lane's query with key half + i of the wave's tile m.
    float score[kMine][8];
    float peak = -3.4e38f;
#pragma unroll
    for (unsigned m = 0; m < kMine; ++m) {
        const unsigned tile = wid + kWaves * m, at = (first + tile - 1u) << 4;
        Float8 c = {0, 0, 0, 0, 0, 0, 0, 0};
        unsigned hidden = 0xffu;
        if (tile == 0u) {
            float a[8][8];
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j)
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) a[j][i] = n < pc.length ? k[(n & 7u) * 256u + g * kHead + 16u * j + half + i] : 0.0f;
            finish_vector(a, k_norm, turns, pc.position + (n & 7u));
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(halves(a[j]), query[j], c);
            hidden = half == 0u ? 0xfeu << token : 0xffu;
        } else if (tile < tiles) {
            const _Float16* from = keys + (size_t)(at % pc.capacity + n) * (2u * kHead) + g * kHead + half;
            Half8 a[8];
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) a[j] = *(const Half8*)(from + 16u * j);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[j], query[j], c);
            const unsigned p = at + half;
            hidden = p < pc.start ? (pc.start - p < 8u ? (1u << (pc.start - p)) - 1u : 0xffu) : 0u;
            if (p + 8u > pc.position) hidden |= p >= pc.position ? 0xffu : 0xffu << (pc.position - p);
        }
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            score[m][i] = (hidden >> i & 1u) != 0u ? -3.4e38f : c[i] * 0.08838834764831845f; // over sqrt(128)
            peak = fmaxf(peak, score[m][i]);
        }
    }
    peak = fmaxf(peak, zinc_shfl_xor(peak, 16));
    if (half == 0u) peaks[wid][n] = peak;
    shared_barrier();
    peak = peaks[0][n];
#pragma unroll
    for (unsigned w = 1; w < kWaves; ++w) peak = fmaxf(peak, peaks[w][n]);
    float total = 0.0f, sum[64];
#pragma unroll
    for (unsigned i = 0; i < 64u; ++i) sum[i] = 0.0f;
#pragma unroll
    for (unsigned m = 0; m < kMine; ++m) {
        const unsigned tile = wid + kWaves * m, at = ((first + tile - 1u) << 4) % pc.capacity;
        float p[8];
#pragma unroll
        for (unsigned i = 0; i < 8u; ++i) {
            p[i] = expf(score[m][i] - peak);
            total += p[i];
        }
        if (tile >= tiles) continue;
        const Half8 a = halves(p);
        Half8 b[8];
        if (tile == 0u) {
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                float c[8];
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) c[i] = half == 0u && i < pc.length ? v[i * 256u + g * kHead + 16u * j + n] : 0.0f;
                b[j] = halves(c);
            }
        } else {
            const _Float16* from = values + (size_t)at * (2u * kHead) + (g * kHead + n) * 16u + half;
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) b[j] = *(const Half8*)(from + 256u * j);
        }
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            Float8 c = {sum[8 * j], sum[8 * j + 1], sum[8 * j + 2], sum[8 * j + 3], sum[8 * j + 4], sum[8 * j + 5], sum[8 * j + 6], sum[8 * j + 7]};
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b[j], c);
#pragma unroll
            for (unsigned i = 0; i < 8u; ++i) sum[8u * j + i] = c[i];
        }
    }
    total += zinc_shfl_xor(total, 16);
    if (half == 0u) totals[wid][n] = total;
    // The waves add their sums up: of 64 a lane, each round gives half to one of two waves.
    // The first round's 32 go in two steps.
    unsigned base = 0u;
#pragma unroll
    for (unsigned r = 0; r < 4u; ++r) {
        const unsigned keep = 32u >> r, with = kWaves / 2u >> r;
        const bool upper = (wid & with) != 0u;
#pragma unroll
        for (unsigned s = 0; s < (r == 0u ? 2u : 1u); ++s) {
            const unsigned part = r == 0u ? 16u : keep, from = s * 16u;
#pragma unroll
            for (unsigned z = 0; z < part; ++z) swap[wid][z][lane] = upper ? sum[from + z] : sum[keep + from + z];
            shared_barrier();
#pragma unroll
            for (unsigned z = 0; z < part; ++z) sum[from + z] = (upper ? sum[keep + from + z] : sum[from + z]) + swap[wid ^ with][z][lane];
            shared_barrier();
        }
        if (upper) base += keep;
    }
#pragma unroll
    for (unsigned z = 0; z < 4u; ++z) { // value base + z: 8 j + i
        const unsigned at = base + z, query_id = half + (at & 7u);
        float all = 0.0f;
#pragma unroll
        for (unsigned w = 0; w < kWaves; ++w) all += totals[w][query_id];
        out[(size_t)(blockIdx.y * 2u + (query_id >> 3)) * kWidth + (g * 8u + (query_id & 7u)) * kHead + (at >> 3) * 16u + n] = sum[z] / all;
    }
}

// ---- The target's activations ---------------------------------------------------------
// y += w x for tokens 0 .. `tokens` and the 2,048 columns of `parts` taps from `first` on, each `stride`
// floats after the other. The first tap of all clears y. grid = {64, tokens / 8}.
struct MixPush { unsigned tokens, first, parts, stride; };
extern "C" __global__ __launch_bounds__(256) void dflash_mix(const float* x, const unsigned char* w, float* y, MixPush pc) {
    __shared__ Input in;
    const unsigned lane = threadIdx.x & 31u, row = blockIdx.x * 32u + (threadIdx.x >> 5) * 4u, t0 = blockIdx.y * 8u;
    const unsigned last = min(7u, pc.tokens - 1u - t0);
    const auto fetch = [&](Rows<4>& m, unsigned part) {
#pragma unroll
        for (unsigned r = 0; r < 4u; ++r) m.load((int)r, w + ((size_t)(row + r) * 5u + part) * kRecord);
    };
    Rows<4> m;
    fetch(m, pc.first);
    float sums[4 * kTokens];
    clear(sums);
#pragma nounroll
    for (unsigned p = 0; p < pc.parts; ++p) {
        Rows<4> next;
        fetch(next, pc.first + min(p + 1u, pc.parts - 1u));
        Columns v;
        load_columns(v, x + (size_t)p * pc.stride + (size_t)t0 * kWidth, last);
        store_input(in, v);
        m.add(in, sums);
        m = next;
        shared_barrier();
    }
    zinc_warp_sums<4 * kTokens>(sums, lane);
    const unsigned i = zinc_warp_sums_base<4 * kTokens>(lane);
    if ((i & 7u) > last) return;
    float* to = y + (size_t)(t0 + (i & 7u)) * kWidth + row + (i >> 3);
    *to = pc.first == 0u ? sums[0] : *to + sums[0];
}

// The keys and values of all five layers for `tokens` tokens, from what dflash_mix left of
// their taps: token t is row[t]'s, or with `run` the t-th of a text from row[0]'s position
// on. A token of no slot is left out. `w` has the K and V rows of a layer after another.
// grid = {20: layer, head, K or V, tokens / 8}.
enum { kContextRows = 32, kNoSlot = 0xffffffffu };
struct ContextPush { unsigned tokens, run, capacity; struct { unsigned slot, position; } row[kContextRows]; };
extern "C" __global__ __launch_bounds__(256) void dflash_context(const float* x, const float* norm, const unsigned char* w, const float* k_norm, const float2* turns,
                                                                 _Float16* keys, _Float16* values, ContextPush pc) {
    __shared__ Input in;
    __shared__ float parts[kTokens][8], out[kHead][kTokens];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, layer = blockIdx.x >> 2, g = blockIdx.x >> 1 & 1u, value = blockIdx.x & 1u;
    const unsigned t0 = blockIdx.y * 8u, last = min(7u, pc.tokens - 1u - t0);
    const unsigned char* rows = w + (size_t)((layer * 2u + value) * 256u + g * kHead + wid * 4u) * kRecord;
    Rows<4> m[4];
    const auto fetch = [&](unsigned p) {
#pragma unroll
        for (unsigned r = 0; r < 4u; ++r) m[p].load((int)r, rows + (size_t)(32u * p + r) * kRecord);
    };
    fetch(0u);
    fetch(1u);
    {
        Columns v;
        load_columns(v, x + (size_t)t0 * kWidth, last);
        normalize(v, parts, norm);
        store_input(in, v);
    }
#pragma unroll
    for (unsigned p = 0; p < 4u; ++p) {
        float sums[4 * kTokens];
        clear(sums);
        m[p].add(in, sums);
        zinc_res_sched_fence();
        if (p < 2u) fetch(p + 2u);
        zinc_warp_sums<4 * kTokens>(sums, lane);
        const unsigned i = zinc_warp_sums_base<4 * kTokens>(lane);
        out[32u * p + 4u * wid + (i >> 3)][i & 7u] = sums[0];
    }
    shared_barrier();
    // Wave t finishes token t.
    const unsigned entry = pc.run != 0u ? 0u : __builtin_amdgcn_readfirstlane((int)min(t0 + wid, (unsigned)kContextRows - 1u)), slot = pc.row[entry].slot;
    if (wid > last || slot == kNoSlot) return;
    const unsigned position = pc.row[entry].position + (pc.run != 0u ? t0 + wid : 0u), at = position % pc.capacity;
    const size_t ring = (size_t)(slot * kLayers + layer) * pc.capacity * (2u * kHead);
    float a[4];
#pragma unroll
    for (unsigned k = 0; k < 4u; ++k) a[k] = out[lane + 32u * k][wid];
    if (value != 0u) {
        _Float16* to = values + ring + (size_t)(at & ~15u) * (2u * kHead) + g * kHead * 16u + (at & 15u);
#pragma unroll
        for (unsigned k = 0; k < 4u; ++k) to[(lane + 32u * k) * 16u] = (_Float16)a[k];
        return;
    }
    float ss = 0.0f;
#pragma unroll
    for (unsigned k = 0; k < 4u; ++k) ss = fmaf(a[k], a[k], ss);
    const float inverse = rsqrtf(zinc_warp_reduce_sum_full(ss) * (1.0f / kHead) + 1e-6f);
    _Float16* to = keys + ring + (size_t)at * (2u * kHead) + g * kHead;
#pragma unroll
    for (unsigned k = 0; k < 2u; ++k) {
        const unsigned d = lane + 32u * k;
        const float2 cs = turn(turns, position, d);
        const float p = a[k] * inverse * k_norm[layer * kHead + d], r = a[k + 2u] * inverse * k_norm[layer * kHead + d + 64u];
        to[d] = (_Float16)fmaf(p, cs.x, -(r * cs.y));
        to[d + 64u] = (_Float16)fmaf(p, cs.y, r * cs.x);
    }
}

// ---- Candidates -------------------------------------------------------------------------
// The 16 best rows of the head for each token, best first, from lmq4_sample_top's `n` a
// token: a wave takes every 32nd of them and scores its best two exactly. grid = tokens,
// block = 1024.
struct TopPush { unsigned n, rows; };
extern "C" __global__ __launch_bounds__(1024) void dflash_top(const float* score, const unsigned* row, const unsigned char* q8, const float* x, uint2* out, TopPush pc) {
    __shared__ float exact[64];
    __shared__ unsigned ids[64];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, t = blockIdx.x;
    float mine[4];
#pragma unroll
    for (unsigned i = 0; i < 4u; ++i) {
        const unsigned e = wid + 32u * (lane + 32u * i);
        mine[i] = e < pc.n ? score[(size_t)t * pc.n + e] : -3.4e38f;
    }
    unsigned taken = 0u;
#pragma unroll
    for (unsigned f = 0; f < 2u; ++f) {
        float best = -3.4e38f;
        unsigned e = 0xffffffffu;
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i)
            if ((taken >> i & 1u) == 0u && mine[i] > best) { best = mine[i]; e = wid + 32u * (lane + 32u * i); }
        const unsigned own = e;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float b = zinc_shfl_xor(best, o);
            const unsigned d = zinc_shfl_xor(e, o);
            if (b > best || (b == best && d < e)) { best = b; e = d; }
        }
        if (own == e && e != 0xffffffffu) taken |= 1u << (e >> 10);
        const unsigned id = e != 0xffffffffu ? __builtin_amdgcn_readfirstlane((int)row[(size_t)t * pc.n + e]) : 0xffffffffu;
        const float s = id < pc.rows ? zinc_lmq4_exact(q8, x + (size_t)t * kWidth, id, kWidth, lane) : -3.4e38f;
        if (lane == 0u) {
            exact[wid * 2u + f] = s;
            ids[wid * 2u + f] = id;
        }
    }
    __syncthreads();
    if (threadIdx.x >= 64u) return;
    const float s = exact[threadIdx.x];
    unsigned rank = 0u;
#pragma unroll
    for (unsigned i = 0; i < 64u; ++i) rank += exact[i] > s || (exact[i] == s && i < threadIdx.x) ? 1u : 0u;
    if (rank < 16u) out[t * 16u + rank] = make_uint2(ids[threadIdx.x], __float_as_uint(s));
}

} // namespace qwen4_dflash
#endif
