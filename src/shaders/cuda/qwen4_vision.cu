// Qwen4's picture encoder on RDNA4 (gfx12, wave32) with the F16 matrix instruction.
//
// 27 transformer layers with rows of 1,152 values, one for each patch of 16 x 16 pixels; then the four patches of a token
// become one row for the text model. The F16 weights stay in system memory, already in the order in which these kernels read
// them, and a layer's are copied to the device when their turn comes. Sums and the hidden rows are F32: a few of their values
// reach 10,000.
//
// Layouts (a "lane" is a thread of a 32-lane wave; h = lane / 16, j = lane % 16; a "tile" is 16 rows)
//   matrices, inputs  [256 rows][16 columns][16 tiles] 512 bytes: lane l, 16 bytes: row j, columns 8 h + 0..7, F16.
//   queries, keys     [head][tile] 5 x 512 bytes, for 16 channels each: lane l, 16 bytes: row j, channels 8 h + 0..7, F16.
//   values            [head][tile] 5 x 512 bytes, for 16 channels each: lane l, 16 bytes: channel j of rows 8 h + 0..7, F16.
// A token's four patches are neighbouring rows: upper left, upper right, lower left, lower right. A picture's `used` rows come
// first, and empty ones fill the last 256. Nothing attends to those.
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
#include <hip/hip_runtime.h>
#pragma clang fp contract(off)

namespace qwen4_vision {

typedef unsigned char u8;
typedef unsigned short u16;
typedef _Float16 F16x8 __attribute__((ext_vector_type(8)));
typedef float F32x8 __attribute__((ext_vector_type(8)));

constexpr unsigned kWidth = 1152u;
constexpr unsigned kHeads = 16u, kChannels = kWidth / kHeads;       // 72 to a head,
constexpr unsigned kHead = 80u, kParts = kHead / 16u;               // which with eight empty ones make 5 matrix instructions
constexpr unsigned kTileBytes = kHead * 32u;                        // a tile of one head's queries, keys or values
constexpr unsigned kTurns = kHead / 4u;                             // pairs of channels that turn by one coordinate
constexpr unsigned kTiles = 16u;                                    // that a product takes at once
constexpr unsigned kPatch = 16u, kPixels = kPatch * kPatch * 3u;
constexpr unsigned kSide = 48u;                                     // places of the position table along each side
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kQueryScale = kLog2E / 8.48528137423857f;           // over the root of 72, for powers of two

__device__ __forceinline__ unsigned uniform(unsigned v) { return (unsigned)__builtin_amdgcn_readfirstlane((int)v); }
__device__ __forceinline__ unsigned float_to_half(float v) { return __builtin_bit_cast(unsigned short, (_Float16)v); }
__device__ __forceinline__ unsigned halves(float a, float b) { return float_to_half(a) | float_to_half(b) << 16; }
__device__ __forceinline__ uint4 eight_halves(const float (&v)[8]) { return make_uint4(halves(v[0], v[1]), halves(v[2], v[3]), halves(v[4], v[5]), halves(v[6], v[7])); }
__device__ __forceinline__ uint4 load4(const void* p) { return *(const uint4*)p; }
__device__ __forceinline__ F16x8 as_halves(uint4 v) { return __builtin_bit_cast(F16x8, v); }
__device__ __forceinline__ float exp2_fast(float v) { return __builtin_amdgcn_exp2f(v); }
// `a` holds 16 result columns of 16 channels, `b` 16 result rows: lane (h, j) gets columns 8 h + 0..7 of row j.
__device__ __forceinline__ F32x8 multiply_add(F16x8 a, F16x8 b, F32x8 sum) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, sum); }

// Lane `sel` of each half of the wave, for the whole half; `sel` is the same in every lane.
__device__ __forceinline__ float pick(float v, unsigned sel) {
    return __uint_as_float(__builtin_amdgcn_permlane16(0u, __float_as_uint(v), sel * 0x11111111u, sel * 0x11111111u, true, false));
}
// The lane 16 away.
__device__ __forceinline__ float across(float v) { return __uint_as_float(__builtin_amdgcn_permlanex16(0u, __float_as_uint(v), 0x76543210u, 0xfedcba98u, true, false)); }
// The lane X away within the half: X = 8, 4, 2 or 1.
template <unsigned X> __device__ __forceinline__ float near(float v) {
    constexpr unsigned lo = X == 8 ? 0xfedcba98u : X == 4 ? 0x32107654u : X == 2 ? 0x54761032u : 0x67452301u;
    constexpr unsigned hi = X == 8 ? 0x76543210u : X == 4 ? 0xba98fedcu : X == 2 ? 0xdcfe98bau : 0xefcdab89u;
    return __uint_as_float(__builtin_amdgcn_permlane16(0u, __float_as_uint(v), lo, hi, true, false));
}
__device__ __forceinline__ float wave_sum(float v) { v += near<8>(v); v += near<4>(v); v += near<2>(v); v += near<1>(v); return v + across(v); }

__device__ __forceinline__ void load8(const float* p, float (&v)[8]) {
    const float4 a = *(const float4*)p, b = *(const float4*)(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void store8(float* p, const float (&v)[8]) {
    *(float4*)p = make_float4(v[0], v[1], v[2], v[3]);
    *(float4*)(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
// Where eight columns of a row lie in a matrix or an input that has `columns` of them.
__device__ __forceinline__ size_t place(unsigned columns, unsigned row, unsigned column) {
    return ((size_t)(row >> 8) * (columns >> 4) + (column >> 4)) * 8192u + (row >> 4 & 15u) * 512u + ((column >> 3 & 1u) * 16u + (row & 15u)) * 16u;
}

// ---- the first layer's rows ----------------------------------------------------------------------------------------------

struct StartPush { unsigned used, rows, columns; }; // patches of the picture, and along its sides

// The pixels of each row's patch, 0 to 255, red, then green, then blue. grid = rows, 96 threads.
__device__ __forceinline__ void patches(const u8* pixels, const unsigned* places, u8* x, StartPush pc) {
    const unsigned at = places[blockIdx.x], column = threadIdx.x * 8u;
    float v[8] = {};
    if (blockIdx.x < pc.used) {
        const unsigned y = (at >> 16) * kPatch + (column >> 4 & 15u), left = (at & 0xffffu) * kPatch + (column & 15u);
        const u8* p = pixels + ((size_t)y * (pc.columns * kPatch) + left) * 3u + (column >> 8);
        for (unsigned i = 0; i < 8; ++i) v[i] = (float)p[i * 3u];
    }
    *(uint4*)(x + place(kPixels, blockIdx.x, column)) = eight_halves(v);
}

// Patch `at` of `n` along a side, on the position table's side: the entry before it, and how far it is to the next one.
__device__ __forceinline__ void along(unsigned at, unsigned n, unsigned& low, float& part) {
    const float f = (float)(at * (kSide - 1u)) / (float)(n > 1u ? n - 1u : 1u), floor = floorf(f);
    low = (unsigned)floor;
    part = f - floor;
}

// Adds the position table's values for each row's place to what the patches' product left there. grid = rows, 144 threads.
__device__ __forceinline__ void start(float* hidden, const unsigned* places, const float* table, StartPush pc) {
    const unsigned at = uniform(places[blockIdx.x]), column = threadIdx.x * 8u;
    float* row = hidden + (size_t)blockIdx.x * kWidth + column;
    float v[8] = {};
    if (blockIdx.x < pc.used) {
        load8(row, v);
        unsigned left, top;
        float right, down;
        along(at & 0xffffu, pc.columns, left, right);
        along(at >> 16, pc.rows, top, down);
        #pragma unroll
        for (unsigned k = 0; k < 4; ++k) {
            const unsigned x = min(left + (k & 1u), kSide - 1u), y = min(top + (k >> 1), kSide - 1u);
            const float by = __fmul_rn(k & 1u ? right : 1.0f - right, k >> 1 ? down : 1.0f - down);
            float entry[8];
            load8(table + (size_t)(y * kSide + x) * kWidth + column, entry);
            for (unsigned i = 0; i < 8; ++i) v[i] = __fmaf_rn(by, entry[i], v[i]);
        }
    }
    store8(row, v);
}

// ---- normalization -------------------------------------------------------------------------------------------------------

struct NormPush { unsigned first, merge; }; // the first row, and how many rows become one

// The sum of `v` over the block's five waves.
__device__ __forceinline__ float row_sum(float v, float* sums) {
    v = wave_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) sums[threadIdx.x >> 5] = v;
    __syncthreads();
    return sums[0] + sums[1] + sums[2] + sums[3] + sums[4];
}

// (v - mean) / sqrt(variance + 1e-6) x scale + offset, as a product's input, which has `merge` patches side by side. The
// offsets follow the scales. grid = rows, 160 threads, of which 144 have eight values each.
__device__ __forceinline__ void norm(const float* hidden, const float* scale, u8* x, NormPush pc) {
    __shared__ float sums[5];
    const unsigned column = threadIdx.x * 8u, row = blockIdx.x;
    const bool used = column < kWidth;
    float v[8] = {};
    if (used) load8(hidden + (size_t)(pc.first + row) * kWidth + column, v);
    float sum = 0.0f;
    for (unsigned i = 0; i < 8; ++i) sum += v[i];
    const float mean = row_sum(sum, sums) * (1.0f / kWidth);
    sum = 0.0f;
    if (used) for (unsigned i = 0; i < 8; ++i) {
        v[i] -= mean;
        sum = __fmaf_rn(v[i], v[i], sum);
    }
    const float inverse = __builtin_amdgcn_rsqf(__fmaf_rn(row_sum(sum, sums), 1.0f / kWidth, 1e-6f));
    if (!used) return;
    float a[8], b[8];
    load8(scale + column, a);
    load8(scale + kWidth + column, b);
    for (unsigned i = 0; i < 8; ++i) v[i] = __fmaf_rn(__fmul_rn(v[i], inverse), a[i], b[i]);
    *(uint4*)(x + place(pc.merge * kWidth, row / pc.merge, row % pc.merge * kWidth + column)) = eight_halves(v);
}

// ---- products ------------------------------------------------------------------------------------------------------------

struct ProductPush {
    unsigned columns; // of the matrix
    unsigned tiles;   // of the matrix: 16 rows each
    unsigned next;    // columns of the matrix that reads what `curve` writes, or the values of a row that `rows` writes
    unsigned first;   // row of the result, or for `curve` the column
    float scale;      // of what `rows` writes
};

// This wave's 16 rows of the matrix, and the first of the eight that a lane has the result for; W: waves of a block.
template <unsigned W> __device__ __forceinline__ unsigned matrix_tile() { return blockIdx.y * W + (threadIdx.x >> 5); }
template <unsigned W> __device__ __forceinline__ unsigned matrix_row() { return matrix_tile<W>() * 16u + (threadIdx.x >> 4 & 1u) * 8u; }
// The first of the rows that a lane has of the input, one in each tile.
__device__ __forceinline__ unsigned input_row() { return blockIdx.x * 256u + (threadIdx.x & 15u); }

// sum[t] = row j of tile t of 256 rows of `x` times rows 8 h + 0..7 of tile `m` of the matrix. The matrix streams once into
// registers; the input goes through shared memory in two alternating parts, for all W waves. Both come G times 16 columns at
// a time, and one part ahead. grid = {rows / 256, matrix tiles / W}, 32 W threads.
template <unsigned W, unsigned G>
__device__ __forceinline__ void product(const u8* __restrict__ w, const u8* __restrict__ x, unsigned columns, unsigned m, F32x8 (&sum)[kTiles]) {
    constexpr unsigned kThreads = W * 32u, kLoads = G * 512u / kThreads;
    static_assert(kLoads * kThreads == G * 512u, "the threads share the input's loads evenly");
    __shared__ unsigned stage[2][G * 2048u];
    const unsigned tid = threadIdx.x, lane = tid & 31u, groups = columns >> 4, parts = groups / G;
    const u8* wp = w + (size_t)(m >> 4) * groups * 8192u + (m & 15u) * 512u + lane * 16u;
    const u8* xp = x + (size_t)blockIdx.x * groups * 8192u + tid * 16u;
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) sum[t] = F32x8{};
    uint4 weights[G], next[kLoads];
    #pragma unroll
    for (unsigned g = 0; g < G; ++g) weights[g] = load4(wp + g * 8192u);
    #pragma unroll
    for (unsigned i = 0; i < kLoads; ++i) *(uint4*)&stage[0][(tid + i * kThreads) * 4u] = load4(xp + i * kThreads * 16u);
    #pragma unroll
    for (unsigned i = 0; i < kLoads; ++i) next[i] = load4(xp + G * 8192u + i * kThreads * 16u);
    #pragma nounroll
    for (unsigned n = 0; n < parts; ++n) {
        __syncthreads();
        F16x8 a[G];
        #pragma unroll
        for (unsigned g = 0; g < G; ++g) a[g] = as_halves(weights[g]);
        if (n + 1u < parts) {
            #pragma unroll
            for (unsigned i = 0; i < kLoads; ++i) *(uint4*)&stage[(n + 1u) & 1u][(tid + i * kThreads) * 4u] = next[i];
            #pragma unroll
            for (unsigned g = 0; g < G; ++g) weights[g] = load4(wp + (size_t)((n + 1u) * G + g) * 8192u);
            if (n + 2u < parts) {
                #pragma unroll
                for (unsigned i = 0; i < kLoads; ++i) next[i] = load4(xp + (size_t)((n + 2u) * G) * 8192u + i * kThreads * 16u);
            }
        }
        const unsigned* from = stage[n & 1u] + lane * 4u;
        #pragma unroll
        for (unsigned g = 0; g < G; ++g) {
            #pragma unroll
            for (unsigned t = 0; t < kTiles; ++t) sum[t] = multiply_add(a[g], as_halves(*(const uint4*)(from + g * 2048u + t * 128u)), sum[t]);
        }
    }
}

// hidden += product + bias
template <unsigned W, unsigned G>
__device__ __forceinline__ void add(const u8* w, const u8* x, const float* bias, float* hidden, ProductPush pc) {
    const unsigned m = matrix_tile<W>(), column = matrix_row<W>();
    F32x8 sum[kTiles];
    product<W, G>(w, x, pc.columns, min(m, pc.tiles - 1u), sum);
    if (m >= pc.tiles) return;
    float b[8], v[8];
    load8(bias + column, b);
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) {
        float* to = hidden + (size_t)(pc.first + input_row() + t * 16u) * kWidth + column;
        load8(to, v);
        for (unsigned i = 0; i < 8; ++i) v[i] = __fadd_rn(v[i], __fadd_rn(sum[t][i], b[i]));
        store8(to, v);
        asm volatile("" : : : "memory"); // or the compiler loads all tiles' rows first, which takes more registers than there are
    }
}

// product x scale + bias
template <unsigned W, unsigned G>
__device__ __forceinline__ void rows(const u8* w, const u8* x, const float* bias, float* out, ProductPush pc) {
    const unsigned m = matrix_tile<W>(), column = matrix_row<W>();
    F32x8 sum[kTiles];
    product<W, G>(w, x, pc.columns, min(m, pc.tiles - 1u), sum);
    if (m >= pc.tiles) return;
    float b[8], v[8];
    load8(bias + column, b);
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) {
        for (unsigned i = 0; i < 8; ++i) v[i] = __fmaf_rn(sum[t][i], pc.scale, b[i]);
        store8(out + (size_t)(input_row() + t * 16u) * pc.next + column, v);
    }
}

// The layers' curve: x (1 + tanh(u)) / 2 = x / (1 + exp(-2 u)), where u = sqrt(2 / pi) (x + 0.044715 x^3).
__device__ __forceinline__ float gelu_tanh(float x) {
    const float u = __fmul_rn(x, __fmaf_rn(__fmul_rn(x, x), -2.0f * kLog2E * 0.0356774081f, -2.0f * kLog2E * 0.7978845608f));
    return __fmul_rn(x, __builtin_amdgcn_rcpf(1.0f + exp2_fast(u)));
}
// The projector's: x (1 + erf(x / sqrt(2))) / 2.
__device__ __forceinline__ float gelu_erf(float x) {
    const float a = __fmul_rn(x, 0.70710678118654752f), t = fabsf(a), s = __fmul_rn(a, a);
    float r = __fmaf_rn(0x1.222900p-16f, t, -0x1.91d2ccp-12f);
    r = __fmaf_rn(r, s, __fmaf_rn(0x1.fd1336p-9f, t, -0x1.8d6300p-6f));
    r = __fmaf_rn(r, t, 0x1.b55cb0p-4f);
    r = __fmaf_rn(r, t, 0x1.450aa0p-1f);
    r = __fmaf_rn(r, t, 0x1.079d0cp-3f);
    r = __fmaf_rn(r, t, t);
    const float far = copysignf(1.0f - exp2_fast(__fmul_rn(r, -kLog2E)), a);
    float n = -0x1.3a1a82p-11f;
    n = __fmaf_rn(n, s, 0x1.473f48p-8f);
    n = __fmaf_rn(n, s, -0x1.b68bd2p-6f);
    n = __fmaf_rn(n, s, 0x1.ce1a46p-4f);
    n = __fmaf_rn(n, s, -0x1.8126e0p-2f);
    n = __fmaf_rn(n, s, 0x1.06eba6p-3f);
    n = __fmaf_rn(n, a, a);
    return __fmul_rn(__fmul_rn(0.5f, x), 1.0f + (t > 0.921875f ? far : n));
}

// curve(product + bias) as the next product's input. The largest feed-forward values are about 700.
template <unsigned W, unsigned G, bool Exact>
__device__ __forceinline__ void curve(const u8* w, const u8* x, const float* bias, u8* out, ProductPush pc) {
    const unsigned m = matrix_tile<W>(), column = matrix_row<W>();
    F32x8 sum[kTiles];
    product<W, G>(w, x, pc.columns, min(m, pc.tiles - 1u), sum);
    if (m >= pc.tiles) return;
    float b[8];
    load8(bias + column, b);
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) {
        float v[8];
        for (unsigned i = 0; i < 8; ++i) {
            const float y = sum[t][i] + b[i];
            v[i] = fminf(Exact ? gelu_erf(y) : gelu_tanh(y), 65504.0f);
        }
        *(uint4*)(out + place(pc.next, input_row() + t * 16u, pc.first + column)) = eight_halves(v);
    }
}

// ---- attention -----------------------------------------------------------------------------------------------------------

struct HeadsPush {
    unsigned used;         // patches of the picture
    unsigned tiles;        // of the keys and of the values of a head
    unsigned some;         // of a head's queries: those of the rows that go through attention together
    unsigned first;        // the first of the launch's rows
    unsigned matrix;       // the launch's first tile of the matrix
    unsigned matrix_tiles; // and the end of them
};

// Queries, keys and values. The matrix has the queries' rows, the keys' and the values', head by head, 80 to a head. For
// queries and keys, a head's channels i and i + 36, which turn together, are neighbours: 18 pairs that turn by the patch's row
// and two empty ones, then 18 that turn by its column and two empty ones. `turns`: 20 cosines and sines for each row or column.
template <unsigned W, unsigned G>
__device__ __forceinline__ void heads(const u8* w, const u8* x, const float* bias, const unsigned* places, const float* turns, u8* queries, u8* keys, u8* values,
                                      HeadsPush pc) {
    const unsigned m = pc.matrix + matrix_tile<W>(), last = pc.matrix_tiles - 1u;
    F32x8 sum[kTiles];
    product<W, G>(w, x, kWidth, min(m, last), sum);
    if (m > last) return;
    const unsigned lane = threadIdx.x & 31u, half = lane >> 4, j = lane & 15u;
    const unsigned kind = m / (kHeads * kParts), head = m % (kHeads * kParts) / kParts, part = m % kParts, eight = part * 2u + half;
    float b[8];
    load8(bias + m * 16u + half * 8u, b);
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) {
        const unsigned row = pc.first + input_row() + t * 16u, tile = blockIdx.x * 16u + t;
        float v[8];
        for (unsigned i = 0; i < 8; ++i) v[i] = row < pc.used ? sum[t][i] + b[i] : 0.0f;
        const size_t before = kind == 0u ? (size_t)head * pc.some + tile : (size_t)head * pc.tiles + (pc.first >> 4) + tile;
        u8* to = (kind == 0u ? queries : kind == 1u ? keys : values) + before * kTileBytes + part * 512u;
        if (kind == 2u) {
            u16* p = (u16*)(to + ((j >> 3) * 16u + half * 8u) * 16u + (j & 7u) * 2u);
            for (unsigned i = 0; i < 8; ++i) p[i * 8u] = (u16)float_to_half(v[i]);
            continue;
        }
        const unsigned at = places[row], by = eight < 5u ? at >> 16 : at & 0xffffu;
        float turn[8];
        load8(turns + (by * (kTurns / 4u) + eight % 5u) * 8u, turn);
        for (unsigned i = 0; i < 8; i += 2) {
            const float a = v[i], c = v[i + 1u];
            v[i] = __fmaf_rn(a, turn[i], -__fmul_rn(c, turn[i + 1u]));
            v[i + 1u] = __fmaf_rn(a, turn[i + 1u], __fmul_rn(c, turn[i]));
        }
        if (kind == 0u) for (unsigned i = 0; i < 8; ++i) v[i] = __fmul_rn(v[i], kQueryScale);
        *(uint4*)(to + lane * 16u) = eight_halves(v);
    }
}

struct AttentionPush {
    unsigned used;  // patches of the picture
    unsigned tiles; // of the keys and of the values of a head
    unsigned some;  // of a head's queries
    unsigned first; // row of the queries
    unsigned head;  // the launch's first
};

constexpr unsigned kStride = 8u, kStrideBytes = kStride * kTileBytes, kUnits = kStrideBytes / 16u; // key tiles in shared memory at a time
__device__ __forceinline__ void load_stride(uint4 (&v)[3], const u8* p) {
    v[0] = load4(p + threadIdx.x * 16u);
    v[1] = load4(p + (threadIdx.x + 512u) * 16u);
    if (threadIdx.x < kUnits - 1024u) v[2] = load4(p + (threadIdx.x + 1024u) * 16u);
}
__device__ __forceinline__ void stage_stride(unsigned* stage, const uint4 (&v)[3]) {
    *(uint4*)(stage + threadIdx.x * 4u) = v[0];
    *(uint4*)(stage + (threadIdx.x + 512u) * 4u) = v[1];
    if (threadIdx.x < kUnits - 1024u) *(uint4*)(stage + (threadIdx.x + 1024u) * 4u) = v[2];
}

// softmax(queries x keys) x values as the input of the output product. The weights are taken against the largest score so
// far, and the sums are scaled down when it grows. grid = {query tiles / 16, heads}, 512 threads: a wave is a tile of queries.
__device__ __forceinline__ void attention(const u8* __restrict__ queries, const u8* __restrict__ keys, const u8* __restrict__ values, u8* __restrict__ x, AttentionPush pc) {
    __shared__ unsigned stage[2][kStrideBytes / 4u];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, head = pc.head + blockIdx.y;
    const unsigned tile = blockIdx.x * 16u + (tid >> 5), blocks = (pc.used + 15u) >> 4, strides = (blocks + kStride - 1u) / kStride;
    const bool used = pc.first + tile * 16u < pc.used;
    const size_t from = (size_t)head * pc.tiles * kTileBytes;
    const u8 *k = keys + from, *v = values + from;
    F16x8 q[kParts];
    if (used) for (unsigned s = 0; s < kParts; ++s) q[s] = as_halves(load4(queries + ((size_t)head * pc.some + tile) * kTileBytes + s * 512u + lane * 16u));
    F32x8 sum[kParts];
    for (unsigned s = 0; s < kParts; ++s) sum[s] = F32x8{};
    float top = -3.4e38f, total = 0.0f;
    uint4 ahead[3];
    load_stride(ahead, k);
    stage_stride(stage[0], ahead);
    load_stride(ahead, v);
    #pragma nounroll
    for (unsigned n = 0; n < strides; ++n) {
        float score[kStride][8];
        F16x8 weight[kStride];
        __syncthreads();
        stage_stride(stage[1], ahead);
        if (n + 1u < strides) load_stride(ahead, k + (size_t)(n + 1u) * kStrideBytes);
        if (used) {
            #pragma unroll
            for (unsigned b = 0; b < kStride; ++b) {
                const unsigned row = (n * kStride + b) * 16u + half * 8u;
                F32x8 z = F32x8{};
                #pragma unroll
                for (unsigned s = 0; s < kParts; ++s) z = multiply_add(as_halves(*(const uint4*)&stage[0][b * (kTileBytes / 4u) + s * 128u + lane * 4u]), q[s], z);
                for (unsigned i = 0; i < 8; ++i) score[b][i] = row + i < pc.used ? z[i] : -__builtin_inff();
            }
            float grown = top;
            for (unsigned b = 0; b < kStride; ++b) for (unsigned i = 0; i < 8; ++i) grown = fmaxf(grown, score[b][i]);
            grown = fmaxf(grown, across(grown));
            if (n != 0u && __builtin_amdgcn_ballot_w32(grown != top) != 0u) {
                const float by = exp2_fast(top - grown), turned = half ? near<8>(by) : by;
                total = __fmul_rn(total, by);
                #pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    const float f = pick(turned, i);
                    for (unsigned s = 0; s < kParts; ++s) sum[s][i] = __fmul_rn(sum[s][i], f);
                }
            }
            top = grown;
            #pragma unroll
            for (unsigned b = 0; b < kStride; ++b) for (unsigned i = 0; i < 8; ++i) {
                weight[b][i] = (_Float16)exp2_fast(score[b][i] - top);
                total = __fadd_rn(total, (float)weight[b][i]);
            }
        }
        __syncthreads();
        if (n + 1u < strides) {
            stage_stride(stage[0], ahead);
            load_stride(ahead, v + (size_t)(n + 1u) * kStrideBytes);
        }
        if (used) {
            #pragma unroll
            for (unsigned b = 0; b < kStride; ++b) {
                #pragma unroll
                for (unsigned s = 0; s < kParts; ++s) sum[s] = multiply_add(weight[b], as_halves(*(const uint4*)&stage[1][b * (kTileBytes / 4u) + s * 128u + lane * 4u]), sum[s]);
            }
        }
    }
    if (!used) return;
    total = __fadd_rn(total, across(total));
    const float inverse = __builtin_amdgcn_rcpf(total), turned = half ? near<8>(inverse) : inverse;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const float by = pick(turned, i);
        #pragma unroll
        for (unsigned s = 0; s < kParts; ++s) {
            const unsigned channel = s * 16u + j, column = head * kChannels + channel;
            if (channel < kChannels) *((u16*)(x + place(kWidth, tile * 16u + half * 8u + i, column)) + (column & 7u)) = (u16)float_to_half(__fmul_rn(sum[s][i], by));
        }
    }
}

} // namespace qwen4_vision

#define VISION_KERNEL(NAME, THREADS, WAVES) extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_waves_per_eu(WAVES))) void NAME
VISION_KERNEL(qwen_vision_patches, 96, 10)(const unsigned char* pixels, const unsigned* places, unsigned char* x, qwen4_vision::StartPush pc) { qwen4_vision::patches(pixels, places, x, pc); }
VISION_KERNEL(qwen_vision_start, 144, 10)(float* hidden, const unsigned* places, const float* table, qwen4_vision::StartPush pc) { qwen4_vision::start(hidden, places, table, pc); }
VISION_KERNEL(qwen_vision_norm, 160, 10)(const float* hidden, const float* scale, unsigned char* x, qwen4_vision::NormPush pc) { qwen4_vision::norm(hidden, scale, x, pc); }
VISION_KERNEL(qwen_vision_heads, 512, 8)(const unsigned char* w, const unsigned char* x, const float* bias, const unsigned* places, const float* turns, unsigned char* queries,
                                         unsigned char* keys, unsigned char* values, qwen4_vision::HeadsPush pc) {
    qwen4_vision::heads<16, 1>(w, x, bias, places, turns, queries, keys, values, pc);
}
VISION_KERNEL(qwen_vision_attention, 512, 8)(const unsigned char* queries, const unsigned char* keys, const unsigned char* values, unsigned char* x, qwen4_vision::AttentionPush pc) {
    qwen4_vision::attention(queries, keys, values, x, pc);
}
VISION_KERNEL(qwen_vision_add, 512, 8)(const unsigned char* w, const unsigned char* x, const float* bias, float* hidden, qwen4_vision::ProductPush pc) {
    qwen4_vision::add<16, 1>(w, x, bias, hidden, pc);
}
VISION_KERNEL(qwen_vision_rows, 512, 8)(const unsigned char* w, const unsigned char* x, const float* bias, float* out, qwen4_vision::ProductPush pc) {
    qwen4_vision::rows<16, 1>(w, x, bias, out, pc);
}
VISION_KERNEL(qwen_vision_curve, 512, 8)(const unsigned char* w, const unsigned char* x, const float* bias, unsigned char* out, qwen4_vision::ProductPush pc) {
    qwen4_vision::curve<16, 1, false>(w, x, bias, out, pc);
}
VISION_KERNEL(qwen_vision_curve_erf, 512, 8)(const unsigned char* w, const unsigned char* x, const float* bias, unsigned char* out, qwen4_vision::ProductPush pc) {
    qwen4_vision::curve<16, 1, true>(w, x, bias, out, pc);
}
#undef VISION_KERNEL
#endif
