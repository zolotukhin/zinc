// Muse Glimmer 1.5's picture encoder on RDNA4 (gfx12, wave32) with the F16 matrix instruction.
//
// 50 transformer layers with rows of 1,536 values, one for each patch of 14 x 14 pixels. The file's 4- and 8-bit weights
// stay in system memory: a layer's are copied to the device when their turn comes, unpacked to F16, and multiplied with
// 256 rows at a time. Sums and the hidden rows are F32, as a few of their values are above 100,000.
//
// Layouts (a "lane" is a thread of a 32-lane wave; h = lane / 16, j = lane % 16; a "tile" is 16 rows)
//   matrices, inputs  [256 rows][16 columns][16 tiles] 512 bytes: lane l, 16 bytes: row j, columns 8 h + 0..7, F16.
//   queries, keys     [head][tile] 6 x 512 bytes, for 16 channels each: lane l, 16 bytes: row j, channels 8 h + 0..7, F16.
//   values            [head][tile] 6 x 512 bytes, for 16 channels each: lane l, 16 bytes: channel j of rows 8 h + 0..7, F16.
// The rows lie window by window. Each window ends with a whole tile, and all of them together with a multiple of 256 rows;
// what that takes are empty rows, which nothing attends to.
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
#include <hip/hip_runtime.h>
#pragma clang fp contract(off)

namespace glimmer_vision {

typedef unsigned char u8;
typedef unsigned short u16;
typedef _Float16 F16x8 __attribute__((ext_vector_type(8)));
typedef float F32x8 __attribute__((ext_vector_type(8)));

constexpr unsigned kWidth = 1536u, kHead = 96u, kParts = kHead / 16u; // a head's channels, and matrix instructions for them
constexpr unsigned kTiles = 16u;                                      // that a product takes at once
constexpr unsigned kPatch = 14u, kPixels = kPatch * kPatch * 3u, kPatchColumns = 592u;
constexpr unsigned kSide = 32u; // places of the position table along each side
constexpr unsigned kEmpty = ~0u;
constexpr float kLog2E = 1.4426950408889634f;
constexpr float kQueryScale = kLog2E / 9.797958971132712f; // over the root of 96, for powers of two

__device__ __forceinline__ unsigned uniform(unsigned v) { return (unsigned)__builtin_amdgcn_readfirstlane((int)v); }
__device__ __forceinline__ float half_to_float(unsigned v) { return (float)__builtin_bit_cast(_Float16, (unsigned short)v); }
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

// ---- what comes from the file and the picture ----------------------------------------------------------------------------

// A matrix of the file: it begins `from` bytes into what was copied, and becomes rows `first` and on of the one that begins
// `to` bytes into the matrices. The launch's blocks before `end` are its, or those of the parts before it. `kind` is the
// file's number for its type: 3 for Q4_1, 8 for Q8_0, 30 for BF16.
struct Part { unsigned from, to, first, rows, columns, kind, end; };
struct UnpackPush { Part parts[6]; };

// Matrices of the file in F16. A part has rows x columns / 2,048 blocks. 256 threads.
__device__ __forceinline__ void unpack(const u8* copied, u8* matrices, const UnpackPush& all) {
    unsigned p = 0u, begin = 0u;
    while (blockIdx.x >= all.parts[p].end) begin = all.parts[p++].end;
    const Part pc = all.parts[p];
    const u8* file = copied + pc.from;
    const unsigned at = (blockIdx.x - begin) * 256u + threadIdx.x, units = pc.columns >> 3, row = at / units, column = at % units * 8u;
    if (row >= pc.rows) return;
    const unsigned weight = row * pc.columns + column, within = weight & 31u;
    float v[8];
    if (pc.kind == 30u) {
        const u16* p = (const u16*)file + weight;
        for (unsigned i = 0; i < 8; ++i) v[i] = __uint_as_float((unsigned)p[i] << 16);
    } else if (pc.kind == 8u) {
        const u16* p = (const u16*)(file + (size_t)(weight >> 5) * 34u);
        const float d = half_to_float(p[0]);
        for (unsigned i = 0; i < 4; ++i) {
            const int two = (short)p[1u + within / 2u + i];
            v[i * 2u] = __fmul_rn(d, (float)(signed char)(two & 255));
            v[i * 2u + 1u] = __fmul_rn(d, (float)(two >> 8));
        }
    } else {
        const u16* p = (const u16*)(file + (size_t)(weight >> 5) * 20u); // codes 0..15 in the low nibbles, 16..31 in the high ones
        const float d = half_to_float(p[0]), least = half_to_float(p[1]);
        const unsigned nibble = within >> 4 << 2;
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned two = (unsigned)p[2u + (within & 8u) / 2u + i] >> nibble;
            v[i * 2u] = __fmaf_rn(d, (float)(two & 15u), least);
            v[i * 2u + 1u] = __fmaf_rn(d, (float)(two >> 8 & 15u), least);
        }
    }
    *(uint4*)(matrices + pc.to + place(pc.columns, pc.first + row, column)) = eight_halves(v);
}

// The pixels of each row's patch, red, then green, then blue, from -1 to 1. `width`: pixels of a line. grid = rows, 96 threads.
__device__ __forceinline__ void patches(const u8* pixels, const unsigned* places, u8* x, unsigned width) {
    const unsigned at = places[blockIdx.x], column = threadIdx.x * 8u;
    if (column >= kPatchColumns) return;
    float v[8];
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned c = column + i;
        v[i] = 0.0f;
        if (c >= kPixels || at == kEmpty) continue;
        const unsigned y = (at >> 16) * kPatch + c % (kPatch * kPatch) / kPatch, left = (at & 0xffffu) * kPatch + c % kPatch;
        v[i] = __fmaf_rn((float)pixels[((size_t)y * width + left) * 3u + c / (kPatch * kPatch)], 2.0f / 255.0f, -1.0f);
    }
    *(uint4*)(x + place(kPatchColumns, blockIdx.x, column)) = eight_halves(v);
}

// ---- normalization -------------------------------------------------------------------------------------------------------

// Eight of a row's 1,536 values in each of 192 threads.
__device__ __forceinline__ float row_sum(float v, float* sums) {
    v = wave_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) sums[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0.0f;
    for (unsigned k = 0; k < kWidth / 256u; ++k) v += sums[k];
    return v;
}
// (v - mean) / sqrt(variance + 1e-5) x scale + offset
__device__ __forceinline__ void normalize(float (&v)[8], const float* scale, const float* offset, float* sums) {
    float sum = 0.0f;
    for (unsigned i = 0; i < 8; ++i) sum += v[i];
    const float mean = row_sum(sum, sums) * (1.0f / kWidth);
    sum = 0.0f;
    for (unsigned i = 0; i < 8; ++i) {
        v[i] -= mean;
        sum = __fmaf_rn(v[i], v[i], sum);
    }
    const float inverse = __builtin_amdgcn_rsqf(__fmaf_rn(row_sum(sum, sums), 1.0f / kWidth, 1e-5f));
    float a[8], b[8];
    load8(scale + threadIdx.x * 8u, a);
    load8(offset + threadIdx.x * 8u, b);
    for (unsigned i = 0; i < 8; ++i) v[i] = __fmaf_rn(__fmul_rn(v[i], inverse), a[i], b[i]);
}

// A place of `n` on the position table's side: the nearest entry below, and how far it is to the next.
__device__ __forceinline__ void along(unsigned at, unsigned n, int& low, float& part) {
    const float f = ((float)at + 0.5f) * (float)kSide / (float)n - 0.5f, floor = floorf(f);
    low = (int)floor;
    part = f - floor;
}

struct StartPush { unsigned rows, columns; }; // patches of the picture

// The first layer's rows: what the patches' product left in `hidden` plus the table's values for their place, which fade to
// nothing outside of it, normalized. grid = rows, 192 threads.
__device__ __forceinline__ void start(float* hidden, const unsigned* places, const float* table, const float* scale, const float* offset, StartPush pc) {
    __shared__ float sums[kWidth / 256u];
    const unsigned at = uniform(places[blockIdx.x]), column = threadIdx.x * 8u;
    float* row = hidden + (size_t)blockIdx.x * kWidth + column;
    float v[8];
    if (at == kEmpty) {
        for (unsigned i = 0; i < 8; ++i) v[i] = 0.0f;
        store8(row, v);
        return;
    }
    load8(row, v);
    int left, top;
    float right, down;
    along(at & 0xffffu, pc.columns, left, right);
    along(at >> 16, pc.rows, top, down);
    for (int k = 0; k < 4; ++k) {
        const int x = left + (k & 1), y = top + (k >> 1);
        if (x < 0 || x >= (int)kSide || y < 0 || y >= (int)kSide) continue;
        const float by = __fmul_rn(k & 1 ? right : 1.0f - right, k >> 1 ? down : 1.0f - down);
        float near_by[8];
        load8(table + (size_t)((unsigned)y * kSide + (unsigned)x) * kWidth + column, near_by);
        for (unsigned i = 0; i < 8; ++i) v[i] = __fmaf_rn(by, near_by[i], v[i]);
    }
    normalize(v, scale, offset, sums);
    store8(row, v);
}

// Normalized rows as a product's input. grid = rows, 192 threads.
__device__ __forceinline__ void norm(const float* hidden, const float* scale, const float* offset, u8* x) {
    __shared__ float sums[kWidth / 256u];
    float v[8];
    load8(hidden + (size_t)blockIdx.x * kWidth + threadIdx.x * 8u, v);
    normalize(v, scale, offset, sums);
    *(uint4*)(x + place(kWidth, blockIdx.x, threadIdx.x * 8u)) = eight_halves(v);
}

// Normalized rows of two by two patches (`four`: upper left, upper right, lower left, lower right) as one input of 6,144
// columns, a channel's four values together. grid = tokens in whole 256s, 192 threads.
__device__ __forceinline__ void merge(const float* hidden, const unsigned* four, const float* scale, const float* offset, u8* x, unsigned tokens) {
    __shared__ float sums[kWidth / 256u];
    const unsigned token = blockIdx.x, column = threadIdx.x * 8u;
    float v[4][8];
    #pragma unroll
    for (unsigned p = 0; p < 4; ++p) {
        for (unsigned i = 0; i < 8; ++i) v[p][i] = 0.0f;
        if (token >= tokens) continue;
        load8(hidden + (size_t)four[token * 4u + p] * kWidth + column, v[p]);
        normalize(v[p], scale, offset, sums);
    }
    for (unsigned m = 0; m < 4; ++m) {
        const unsigned a = m * 2u;
        const uint4 out = make_uint4(halves(v[0][a], v[1][a]), halves(v[2][a], v[3][a]), halves(v[0][a + 1u], v[1][a + 1u]), halves(v[2][a + 1u], v[3][a + 1u]));
        *(uint4*)(x + place(4u * kWidth, token, column * 4u + m * 8u)) = out;
    }
}

// ---- products ------------------------------------------------------------------------------------------------------------

// sum[t] = row j of tile t of 256 rows of `x` times rows 8 h + 0..7 of this wave's 16 matrix rows. The matrix streams once
// into registers, 16 columns ahead; the input goes through shared memory in two alternating parts.
// grid = {rows / 256, matrix rows / 256}, 512 threads.
__device__ __forceinline__ void product(const u8* __restrict__ w, const u8* __restrict__ x, unsigned columns, F32x8 (&sum)[kTiles]) {
    __shared__ unsigned stage[2][2048];
    const unsigned tid = threadIdx.x, lane = tid & 31u, groups = columns >> 4;
    const u8* wp = w + (size_t)blockIdx.y * groups * 8192u + (tid >> 5) * 512u + lane * 16u;
    const u8* xp = x + (size_t)blockIdx.x * groups * 8192u + tid * 16u;
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) sum[t] = F32x8{};
    uint4 weights = load4(wp), next = load4(xp);
    *(uint4*)&stage[0][tid * 4u] = next;
    next = load4(xp + 8192u);
    #pragma nounroll
    for (unsigned g = 0; g < groups; ++g) {
        __syncthreads();
        const F16x8 a = as_halves(weights);
        if (g + 1u < groups) {
            *(uint4*)&stage[(g + 1u) & 1u][tid * 4u] = next;
            weights = load4(wp + (size_t)(g + 1u) * 8192u);
            if (g + 2u < groups) next = load4(xp + (size_t)(g + 2u) * 8192u);
        }
        const unsigned* from = stage[g & 1u] + lane * 4u;
        #pragma unroll
        for (unsigned t = 0; t < kTiles; ++t) sum[t] = multiply_add(a, as_halves(*(const uint4*)(from + t * 128u)), sum[t]);
    }
}
// The first of this lane's eight matrix rows, and the first of the rows it has of `x`, one in each tile.
__device__ __forceinline__ unsigned matrix_row() { return blockIdx.y * 256u + (threadIdx.x >> 5) * 16u + (threadIdx.x >> 4 & 1u) * 8u; }
__device__ __forceinline__ unsigned input_row() { return blockIdx.x * 256u + (threadIdx.x & 15u); }

struct ProductPush {
    unsigned columns; // of the matrix
    unsigned next;    // of the matrix that reads what `gelu` writes, or the values of a row that `rows` writes
    unsigned first;   // row of the result
    float scale;
};

// hidden += scale x product + bias
__device__ __forceinline__ void add(const u8* w, const u8* x, const float* bias, float* hidden, ProductPush pc) {
    F32x8 sum[kTiles];
    product(w, x, pc.columns, sum);
    const unsigned column = matrix_row();
    float b[8], v[8];
    load8(bias + column, b);
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) {
        float* to = hidden + (size_t)(pc.first + input_row() + t * 16u) * kWidth + column;
        load8(to, v);
        for (unsigned i = 0; i < 8; ++i) v[i] = __fadd_rn(v[i], __fmaf_rn(sum[t][i], pc.scale, b[i]));
        store8(to, v);
        asm volatile("" : : : "memory"); // or the compiler loads all tiles' rows first, which takes more registers than there are
    }
}

// The product as it is.
__device__ __forceinline__ void rows(const u8* w, const u8* x, float* out, ProductPush pc) {
    F32x8 sum[kTiles];
    product(w, x, pc.columns, sum);
    const unsigned column = matrix_row();
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) {
        float* to = out + (size_t)(pc.first + input_row() + t * 16u) * pc.next + column;
        *(float4*)to = make_float4(sum[t][0], sum[t][1], sum[t][2], sum[t][3]);
        *(float4*)(to + 4) = make_float4(sum[t][4], sum[t][5], sum[t][6], sum[t][7]);
    }
}

// x (1 + erf(x / sqrt(2))) / 2
__device__ __forceinline__ float gelu(float x) {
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

// gelu(product + bias) x scale as the next product's input. Feed-forward values can be larger than F16 holds, so theirs
// are scaled down here and up again in `add`.
__device__ __forceinline__ void curve(const u8* w, const u8* x, const float* bias, u8* out, ProductPush pc) {
    F32x8 sum[kTiles];
    product(w, x, pc.columns, sum);
    const unsigned column = matrix_row();
    float b[8];
    load8(bias + column, b);
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) {
        float v[8];
        for (unsigned i = 0; i < 8; ++i) v[i] = fminf(__fmul_rn(gelu(sum[t][i] + b[i]), pc.scale), 65504.0f);
        *(uint4*)(out + place(pc.next, input_row() + t * 16u, column)) = eight_halves(v);
    }
}

// ---- attention -----------------------------------------------------------------------------------------------------------

// Queries, keys and values, 1,536 matrix rows each. A head's first 48 channels turn by the patch's column + 1, the others
// by its row + 1, in pairs; `turns` has 24 cosines and sines for each such number. `tiles`: of all rows.
__device__ __forceinline__ void heads(const u8* w, const u8* x, const float* bias, const unsigned* places, const float2* turns, u8* queries, u8* keys, u8* values,
                                      unsigned tiles) {
    F32x8 sum[kTiles];
    product(w, x, kWidth, sum);
    const unsigned lane = threadIdx.x & 31u, half = lane >> 4, j = lane & 15u, panel = blockIdx.y * 16u + (threadIdx.x >> 5);
    const unsigned kind = panel / (kWidth / 16u), head = panel % (kWidth / 16u) / kParts, part = panel % kParts;
    float b[8];
    load8(bias + matrix_row(), b);
    #pragma unroll
    for (unsigned t = 0; t < kTiles; ++t) {
        float v[8];
        for (unsigned i = 0; i < 8; ++i) v[i] = sum[t][i] + b[i];
        u8* to = (kind == 0u ? queries : kind == 1u ? keys : values) + ((size_t)head * tiles + blockIdx.x * 16u + t) * (kHead * 32u) + part * 512u;
        if (kind == 2u) {
            u16* p = (u16*)(to + ((j >> 3) * 16u + half * 8u) * 16u + (j & 7u) * 2u);
            for (unsigned i = 0; i < 8; ++i) p[i * 8u] = (u16)float_to_half(v[i]);
            continue;
        }
        const unsigned at = places[input_row() + t * 16u], by = at == kEmpty ? 0u : (part < 3u ? at & 0xffffu : at >> 16) + 1u;
        float turn[8];
        load8((const float*)(turns + by * (kHead / 4u) + part % 3u * 8u + half * 4u), turn);
        for (unsigned i = 0; i < 8; i += 2) {
            const float a = v[i], c = v[i + 1u];
            v[i] = __fmaf_rn(a, turn[i], -__fmul_rn(c, turn[i + 1u]));
            v[i + 1u] = __fmaf_rn(a, turn[i + 1u], __fmul_rn(c, turn[i]));
        }
        if (kind == 0u) for (unsigned i = 0; i < 8; ++i) v[i] = __fmul_rn(v[i], kQueryScale);
        *(uint4*)(to + lane * 16u) = eight_halves(v);
    }
}

// Up to 16 query tiles from `first` on that attend to the `blocks` tiles from `key` on.
struct Span { unsigned first, tiles, key, blocks; };

constexpr unsigned kStride = 8u, kStrideBytes = kStride * kHead * 32u; // key tiles in shared memory at a time
__device__ __forceinline__ void load_stride(uint4 (&v)[3], const u8* p) { for (unsigned i = 0; i < 3; ++i) v[i] = load4(p + (threadIdx.x + i * 512u) * 16u); }
__device__ __forceinline__ void stage_stride(unsigned* stage, const uint4 (&v)[3]) { for (unsigned i = 0; i < 3; ++i) *(uint4*)(stage + (threadIdx.x + i * 512u) * 4u) = v[i]; }

// softmax(queries x keys) x values as the input of the output product. The weights are taken against the largest score so
// far, and the sums are scaled down when it grows. `counts`: rows of each tile that are not empty, the first ones.
// grid = {spans, 16 heads}, 512 threads: a wave is a tile of queries.
__device__ __forceinline__ void attention(const u8* __restrict__ queries, const u8* __restrict__ keys, const u8* __restrict__ values, const u8* counts, const Span* spans,
                                          u8* __restrict__ x, unsigned tiles) {
    __shared__ unsigned stage[2][kStrideBytes / 4u];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, wave = tid >> 5, head = blockIdx.y;
    const Span span = spans[blockIdx.x];
    const unsigned key = uniform(span.key), blocks = uniform(span.blocks), tile = uniform(span.first + wave), strides = (blocks + kStride - 1u) / kStride;
    const bool used = wave < uniform(span.tiles);
    const size_t from = (size_t)head * tiles;
    const u8 *k = keys + (from + key) * (kHead * 32u), *v = values + (from + key) * (kHead * 32u);
    F16x8 q[kParts];
    if (used) for (unsigned s = 0; s < kParts; ++s) q[s] = as_halves(load4(queries + (from + tile) * (kHead * 32u) + s * 512u + lane * 16u));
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
                const unsigned block = n * kStride + b, count = block < blocks ? uniform(counts[key + block]) : 0u;
                F32x8 z = F32x8{};
                #pragma unroll
                for (unsigned s = 0; s < kParts; ++s) z = multiply_add(as_halves(*(const uint4*)&stage[0][b * (kHead * 8u) + s * 128u + lane * 4u]), q[s], z);
                for (unsigned i = 0; i < 8; ++i) score[b][i] = half * 8u + i < count ? z[i] : -__builtin_inff();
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
                for (unsigned s = 0; s < kParts; ++s) sum[s] = multiply_add(weight[b], as_halves(*(const uint4*)&stage[1][b * (kHead * 8u) + s * 128u + lane * 4u]), sum[s]);
            }
        }
    }
    if (!used) return;
    total = __fadd_rn(total, across(total));
    const float inverse = __builtin_amdgcn_rcpf(total), turned = half ? near<8>(inverse) : inverse;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const float by = pick(turned, i);
        for (unsigned s = 0; s < kParts; ++s) {
            const unsigned channel = head * kHead + s * 16u + j;
            *((u16*)(x + place(kWidth, tile * 16u + half * 8u + i, channel)) + (channel & 7u)) = (u16)float_to_half(__fmul_rn(sum[s][i], by));
        }
    }
}

} // namespace glimmer_vision

#define VISION_KERNEL(NAME, THREADS, WAVES) extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_waves_per_eu(WAVES))) void NAME
VISION_KERNEL(vision_unpack, 256, 10)(const unsigned char* copied, unsigned char* matrices, glimmer_vision::UnpackPush pc) { glimmer_vision::unpack(copied, matrices, pc); }
VISION_KERNEL(vision_patches, 96, 10)(const unsigned char* pixels, const unsigned* places, unsigned char* x, unsigned width) { glimmer_vision::patches(pixels, places, x, width); }
VISION_KERNEL(vision_start, 192, 10)(float* hidden, const unsigned* places, const float* table, const float* scale, const float* offset, glimmer_vision::StartPush pc) {
    glimmer_vision::start(hidden, places, table, scale, offset, pc);
}
VISION_KERNEL(vision_norm, 192, 10)(const float* hidden, const float* scale, const float* offset, unsigned char* x) { glimmer_vision::norm(hidden, scale, offset, x); }
VISION_KERNEL(vision_merge, 192, 10)(const float* hidden, const unsigned* four, const float* scale, const float* offset, unsigned char* x, unsigned tokens) {
    glimmer_vision::merge(hidden, four, scale, offset, x, tokens);
}
VISION_KERNEL(vision_heads, 512, 8)(const unsigned char* w, const unsigned char* x, const float* bias, const unsigned* places, const float2* turns, unsigned char* queries,
                                    unsigned char* keys, unsigned char* values, unsigned tiles) {
    glimmer_vision::heads(w, x, bias, places, turns, queries, keys, values, tiles);
}
VISION_KERNEL(vision_attention, 512, 8)(const unsigned char* queries, const unsigned char* keys, const unsigned char* values, const unsigned char* counts,
                                        const glimmer_vision::Span* spans, unsigned char* x, unsigned tiles) {
    glimmer_vision::attention(queries, keys, values, counts, spans, x, tiles);
}
VISION_KERNEL(vision_add, 512, 8)(const unsigned char* w, const unsigned char* x, const float* bias, float* hidden, glimmer_vision::ProductPush pc) {
    glimmer_vision::add(w, x, bias, hidden, pc);
}
VISION_KERNEL(vision_curve, 512, 8)(const unsigned char* w, const unsigned char* x, const float* bias, unsigned char* out, glimmer_vision::ProductPush pc) {
    glimmer_vision::curve(w, x, bias, out, pc);
}
VISION_KERNEL(vision_rows, 512, 8)(const unsigned char* w, const unsigned char* x, float* out, glimmer_vision::ProductPush pc) { glimmer_vision::rows(w, x, out, pc); }
#undef VISION_KERNEL
#endif
