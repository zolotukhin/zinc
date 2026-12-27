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
// first, and empty ones fill the last 256. Those are copies of the last row, except that their values do not count.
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
constexpr unsigned kTiles = 16u;                                    // of the input that a product's block takes: 256 rows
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

// A barrier for shared memory alone, in two halves: `arrive` says that this wave has done its part, and `meet` waits until all
// have. __syncthreads() would also wait for the loads under way, and empty the first cache.
__device__ __forceinline__ void arrive() { asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1" : : : "memory"); }
__device__ __forceinline__ void meet() { asm volatile("s_barrier_wait -1" : : : "memory"); }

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

struct NormPush { unsigned first, merge, used; }; // the first row, how many rows become one, and the picture's rows

// The sum of `v` over the block's five waves.
__device__ __forceinline__ float row_sum(float v, float* sums) {
    v = wave_sum(v);
    if ((threadIdx.x & 31u) == 0u) sums[threadIdx.x >> 5] = v;
    arrive();
    meet();
    return sums[0] + sums[1] + sums[2] + sums[3] + sums[4];
}

// (v - mean) / sqrt(variance + 1e-6) x scale + offset, as a product's input, which has `merge` patches side by side. The
// offsets follow the scales. An empty row gets the last row's values. grid = rows, 160 threads, of which 144 have eight values.
__device__ __forceinline__ void norm(const float* hidden, const float* scale, u8* x, NormPush pc) {
    __shared__ float sums[2][5];
    const unsigned column = threadIdx.x * 8u, row = blockIdx.x;
    const bool used = column < kWidth;
    float v[8] = {};
    if (used) load8(hidden + (size_t)min(pc.first + row, pc.used - 1u) * kWidth + column, v);
    float sum = 0.0f;
    for (unsigned i = 0; i < 8; ++i) sum += v[i];
    const float mean = row_sum(sum, sums[0]) * (1.0f / kWidth);
    sum = 0.0f;
    if (used) for (unsigned i = 0; i < 8; ++i) {
        v[i] -= mean;
        sum = __fmaf_rn(v[i], v[i], sum);
    }
    const float inverse = __builtin_amdgcn_rsqf(__fmaf_rn(row_sum(sum, sums[1]), 1.0f / kWidth, 1e-6f));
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

// Device memory, by an address in scalar registers: a load then takes no vector instruction besides itself.
typedef const __attribute__((address_space(1))) u8* Global;
typedef unsigned U32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ Global uniform(const u8* p) {
    const unsigned long long v = (unsigned long long)p;
    return (Global)((unsigned long long)uniform((unsigned)(v >> 32)) << 32 | uniform((unsigned)v));
}
// Keeps an address in scalar registers, where the compiler would add up vector ones.
__device__ __forceinline__ Global scalar(Global p) {
    unsigned long long v = (unsigned long long)p;
    asm volatile("" : "+s"(v));
    return (Global)v;
}
__device__ __forceinline__ uint4 load4(Global p, unsigned offset) {
    asm volatile("" : "+v"(offset)); // new here, so that the compiler sees a 32-bit offset beside the scalar address
    p = scalar(p) + offset;
    return __builtin_bit_cast(uint4, *(const __attribute__((address_space(1))) U32x4*)p);
}

// A block multiplies M tiles of the matrix with 16 of the input, and each of its waves K tiles of the one with I of the other.
// Both come from the cache once for the whole block, 16 columns at a time, and through shared memory, where two such parts take
// turns: a wave reads its tiles of one, puts its share of the next into the other, and then multiplies from registers. The share
// after that is under way by then, since memory takes longer than the products of a part. grid = {rows / 256, matrix tiles / M}.
template <unsigned M, unsigned K, unsigned I> struct Product {
    static constexpr unsigned kWaves = M / K * (kTiles / I), kThreads = kWaves * 32u, kOfMatrix = K, kInputs = I, kResults = K * I;
    static constexpr unsigned kUnits = (M + kTiles) * 32u, kLoads = (M + kTiles + kWaves - 1u) / kWaves; // of 16 bytes
    static_assert(M % K == 0u && kTiles % I == 0u, "the waves share the tiles evenly");

    // The first of a wave's K tiles of the matrix, and of its I tiles of the input among all.
    __device__ __forceinline__ static unsigned wave() { return uniform(threadIdx.x >> 5); }
    __device__ __forceinline__ static unsigned matrix_tile() { return blockIdx.y * M + wave() / (kTiles / I) * K; }
    __device__ __forceinline__ static unsigned input_tile() { return blockIdx.x * kTiles + wave() % (kTiles / I) * I; }

    // Where the wave's tiles begin, the input's before the matrix's, and what it has of the parts after those in shared memory.
    Global from[kLoads];
    uint4 next[2][kLoads];
    unsigned first_tile, lane16;
    __device__ __forceinline__ void load(unsigned n, unsigned ring) {
        #pragma unroll
        for (unsigned i = 0; i < kLoads; ++i) if (first_tile + i * kWaves < M + kTiles) next[ring][i] = load4(from[i] + (size_t)n * 8192u, lane16);
    }
    __device__ __forceinline__ void put(unsigned* stage, unsigned ring) {
        #pragma unroll
        for (unsigned i = 0; i < kLoads; ++i) if (first_tile + i * kWaves < M + kTiles) *(uint4*)(stage + (threadIdx.x + i * kThreads) * 4u) = next[ring][i];
    }
    // Loads the first two parts. `tiles` is the matrix's end, and `first` the launch's first tile of it.
    __device__ __forceinline__ void begin(const u8* w, const u8* x, unsigned parts, unsigned first, unsigned tiles) {
        first_tile = wave(), lane16 = (threadIdx.x & 31u) * 16u;
        #pragma unroll
        for (unsigned i = 0; i < kLoads; ++i) {
            const unsigned tile = first_tile + i * kWaves, m = min(first + blockIdx.y * M + tile - kTiles, tiles - 1u), row = blockIdx.x * kTiles + tile;
            from[i] = uniform(tile < kTiles ? x + ((size_t)(row >> 4) * parts * 8192u + (row & 15u) * 512u) : w + ((size_t)(m >> 4) * parts * 8192u + (m & 15u) * 512u));
        }
        load(0u, 0u);
        load(1u, 1u);
    }
    // sum[k * I + i] += row j of input tile i times rows 8 h + 0..7 of matrix tile k, or with `Swap` rows 8 h + 0..7 of the input
    // times row j of the matrix.
    template <bool Swap>
    __device__ __forceinline__ void go(unsigned (&stage)[2][kUnits * 4u], unsigned parts, F32x8 (&sum)[K * I]) {
        const unsigned lane = threadIdx.x & 31u;
        const unsigned mine = (kTiles + wave() / (kTiles / I) * K) * 128u + lane * 4u, others = wave() % (kTiles / I) * I * 128u + lane * 4u;
        put(stage[0], 0u);
        arrive();
        if (parts > 2u) load(2u, 0u);
        unsigned n = 0u;
        #pragma nounroll
        for (;;) {
            #pragma unroll
            for (unsigned slot = 0; slot < 2u; ++slot) { // written out for both places, so that their addresses take no instructions
                meet(); // this part is there, and nobody reads the one before
                uint4 a[K], b[I];
                #pragma unroll
                for (unsigned k = 0; k < K; ++k) a[k] = *(const uint4*)&stage[slot][mine + k * 128u];
                #pragma unroll
                for (unsigned i = 0; i < I; ++i) b[i] = *(const uint4*)&stage[slot][others + i * 128u];
                __builtin_amdgcn_sched_barrier(0);
                if (n + 1u < parts) {
                    put(stage[slot ^ 1u], slot ^ 1u);
                    arrive();
                    if (n + 3u < parts) load(n + 3u, slot ^ 1u);
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (unsigned i = 0; i < I; ++i) {
                    #pragma unroll
                    for (unsigned k = 0; k < K; ++k) {
                        F32x8& to = sum[k * I + i];
                        to = Swap ? multiply_add(as_halves(b[i]), as_halves(a[k]), to) : multiply_add(as_halves(a[k]), as_halves(b[i]), to);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                if (++n == parts) return;
            }
        }
    }
};

// Where result `s` of a wave belongs: its first of eight columns, and the row that this lane has of it.
template <class P> __device__ __forceinline__ unsigned result_column(unsigned s) { return (P::matrix_tile() + s / P::kInputs) * 16u + (threadIdx.x >> 4 & 1u) * 8u; }
template <class P> __device__ __forceinline__ unsigned result_row(unsigned s) { return (P::input_tile() + s % P::kInputs) * 16u + (threadIdx.x & 15u); }

__device__ __forceinline__ F32x8 load_eight(const float* p) {
    float v[8];
    load8(p, v);
    F32x8 r;
    for (unsigned i = 0; i < 8; ++i) r[i] = v[i];
    return r;
}
__device__ __forceinline__ void store_eight(float* p, F32x8 v) {
    *(float4*)p = make_float4(v[0], v[1], v[2], v[3]);
    *(float4*)(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}

// hidden += product + bias. The sums begin with what is there, so that nothing is left to load at the end.
template <class P>
__device__ __forceinline__ void add(const u8* __restrict__ w, const u8* __restrict__ x, const float* __restrict__ bias, float* hidden, ProductPush pc) {
    __shared__ unsigned stage[2][P::kUnits * 4u];
    P product;
    product.begin(w, x, pc.columns >> 4, 0u, pc.tiles);
    F32x8 sum[P::kResults], b[P::kOfMatrix];
    const bool there = result_column<P>(0u) < pc.tiles * 16u;
    #pragma unroll
    for (unsigned s = 0; s < P::kResults; ++s) sum[s] = there ? load_eight(hidden + (size_t)(pc.first + result_row<P>(s)) * kWidth + result_column<P>(s)) : F32x8{};
    #pragma unroll
    for (unsigned k = 0; k < P::kOfMatrix; ++k) b[k] = there ? load_eight(bias + result_column<P>(k * P::kInputs)) : F32x8{};
    #pragma unroll
    for (unsigned s = 0; s < P::kResults; ++s) for (unsigned i = 0; i < 8; ++i) sum[s][i] = __fadd_rn(sum[s][i], b[s / P::kInputs][i]);
    product.template go<false>(stage, pc.columns >> 4, sum);
    if (!there) return;
    #pragma unroll
    for (unsigned s = 0; s < P::kResults; ++s) store_eight(hidden + (size_t)(pc.first + result_row<P>(s)) * kWidth + result_column<P>(s), sum[s]);
}

// product x scale + bias
template <class P>
__device__ __forceinline__ void rows(const u8* __restrict__ w, const u8* __restrict__ x, const float* __restrict__ bias, float* out, ProductPush pc) {
    __shared__ unsigned stage[2][P::kUnits * 4u];
    P product;
    product.begin(w, x, pc.columns >> 4, 0u, pc.tiles);
    F32x8 sum[P::kResults], b[P::kOfMatrix];
    #pragma unroll
    for (unsigned k = 0; k < P::kOfMatrix; ++k) b[k] = result_column<P>(k * P::kInputs) < pc.tiles * 16u ? load_eight(bias + result_column<P>(k * P::kInputs)) : F32x8{};
    #pragma unroll
    for (unsigned s = 0; s < P::kResults; ++s) sum[s] = F32x8{};
    product.template go<false>(stage, pc.columns >> 4, sum);
    #pragma unroll
    for (unsigned s = 0; s < P::kResults; ++s) {
        if (result_column<P>(s) >= pc.tiles * 16u) break;
        for (unsigned i = 0; i < 8; ++i) sum[s][i] = __fmaf_rn(sum[s][i], pc.scale, b[s / P::kInputs][i]);
        store_eight(out + (size_t)result_row<P>(s) * pc.next + result_column<P>(s), sum[s]);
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
template <class P, bool Exact>
__device__ __forceinline__ void curve(const u8* __restrict__ w, const u8* __restrict__ x, const float* __restrict__ bias, u8* out, ProductPush pc) {
    __shared__ unsigned stage[2][P::kUnits * 4u];
    P product;
    product.begin(w, x, pc.columns >> 4, 0u, pc.tiles);
    F32x8 sum[P::kResults];
    #pragma unroll
    for (unsigned k = 0; k < P::kOfMatrix; ++k) {
        const unsigned column = result_column<P>(k * P::kInputs);
        const F32x8 b = column < pc.tiles * 16u ? load_eight(bias + column) : F32x8{};
        for (unsigned i = 0; i < P::kInputs; ++i) sum[k * P::kInputs + i] = b;
    }
    product.template go<false>(stage, pc.columns >> 4, sum);
    #pragma unroll
    for (unsigned s = 0; s < P::kResults; ++s) {
        const unsigned column = result_column<P>(s);
        if (column >= pc.tiles * 16u) break;
        float v[8];
        for (unsigned i = 0; i < 8; ++i) v[i] = fminf(Exact ? gelu_erf(sum[s][i]) : gelu_tanh(sum[s][i]), 65504.0f);
        *(uint4*)(out + place(pc.next, result_row<P>(s), pc.first + column)) = eight_halves(v);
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

// Queries, keys and values. The matrix has the queries' rows, the keys' and the values', head by head, 80 to a head, and a wave
// one head's five tiles of one of them. For queries and keys, a head's channels i and i + 36, which turn together, are
// neighbours: 18 pairs that turn by the patch's row and two empty ones, then 18 that turn by its column and two empty ones.
// `turns`: 20 cosines and sines for each row or column. Two empty channels are 1 by their bias, one of the keys and one of the
// values (attention).
template <class P>
__device__ __forceinline__ void heads(const u8* w, const u8* x, const float* bias, const unsigned* places, const float* turns, u8* queries, u8* keys, u8* values,
                                      HeadsPush pc) {
    constexpr unsigned kKind = kHeads * kParts;
    static_assert(kKind % P::kOfMatrix == 0u, "a wave has queries, keys or values");
    __shared__ unsigned stage[2][P::kUnits * 4u];
    P product;
    product.begin(w, x, kWidth >> 4, pc.matrix, pc.matrix_tiles);
    const unsigned lane = threadIdx.x & 31u, half = lane >> 4, j = lane & 15u, matrix = pc.matrix + P::matrix_tile();
    const unsigned kind = matrix / kKind, tile = P::input_tile();
    const bool there = matrix < pc.matrix_tiles;
    F32x8 sum[P::kResults];
    if (kind == 2u) {
        #pragma unroll
        for (unsigned k = 0; k < P::kOfMatrix; ++k) {
            const float b = bias[(matrix + k) * 16u + j];
            for (unsigned i = 0; i < P::kInputs; ++i) sum[k * P::kInputs + i] = F32x8(b);
        }
        product.template go<true>(stage, kWidth >> 4, sum);
        #pragma unroll
        for (unsigned k = 0; k < P::kOfMatrix; ++k) {
            const unsigned of = (matrix + k) % kKind;
            #pragma unroll
            for (unsigned i = 0; i < P::kInputs; ++i) {
                const unsigned at = (pc.first >> 4) + tile + i, row = at * 16u + half * 8u;
                float v[8];
                for (unsigned r = 0; r < 8; ++r) v[r] = row + r < pc.used ? sum[k * P::kInputs + i][r] : 0.0f;
                *(uint4*)(values + ((size_t)(of / kParts) * pc.tiles + at) * kTileBytes + (of % kParts * 512u + lane * 16u)) = eight_halves(v);
            }
        }
        return;
    }
    unsigned at[P::kInputs];
    #pragma unroll
    for (unsigned i = 0; i < P::kInputs; ++i) at[i] = places[pc.first + (tile + i) * 16u + j];
    #pragma unroll
    for (unsigned k = 0; k < P::kOfMatrix; ++k) {
        const F32x8 b = there ? load_eight(bias + (matrix + k) * 16u + half * 8u) : F32x8{};
        for (unsigned i = 0; i < P::kInputs; ++i) sum[k * P::kInputs + i] = b;
    }
    product.template go<false>(stage, kWidth >> 4, sum);
    if (!there) return;
    // The turns' loads go a few results ahead.
    constexpr unsigned kEarly = 4u;
    const auto turning = [&](unsigned s) {
        const unsigned eight = (matrix + s / P::kInputs) % kParts * 2u + half, by = eight < 5u ? at[s % P::kInputs] >> 16 : at[s % P::kInputs] & 0xffffu;
        return load_eight(turns + (by * (kTurns / 4u) + eight % 5u) * 8u);
    };
    F32x8 turn[kEarly];
    #pragma unroll
    for (unsigned s = 0; s < kEarly; ++s) turn[s] = turning(s);
    #pragma unroll
    for (unsigned s = 0; s < P::kResults; ++s) {
        const F32x8 t = turn[s % kEarly];
        if (s + kEarly < P::kResults) turn[s % kEarly] = turning(s + kEarly);
        const unsigned of = (matrix + s / P::kInputs) % kKind, i = s % P::kInputs;
        float v[8];
        for (unsigned c = 0; c < 8; c += 2) {
            const float y = sum[s][c], z = sum[s][c + 1u];
            v[c] = __fmaf_rn(y, t[c], -__fmul_rn(z, t[c + 1u]));
            v[c + 1u] = __fmaf_rn(y, t[c + 1u], __fmul_rn(z, t[c]));
        }
        if (kind == 0u) for (unsigned c = 0; c < 8; ++c) v[c] = __fmul_rn(v[c], kQueryScale);
        u8* to = kind == 0u ? queries + ((size_t)(of / kParts) * pc.some + tile + i) * kTileBytes : keys + ((size_t)(of / kParts) * pc.tiles + (pc.first >> 4) + tile + i) * kTileBytes;
        *(uint4*)(to + (of % kParts * 512u + lane * 16u)) = eight_halves(v);
        __builtin_amdgcn_sched_barrier(0);
    }
}

struct AttentionPush {
    unsigned used;  // patches of the picture
    unsigned tiles; // of the keys and of the values of a head
    unsigned some;  // of a head's queries
    unsigned first; // row of the queries
    unsigned head;  // the launch's first
};

// The keys are 1 in this empty channel, and the queries minus their largest score so far, which so gets off every score.
constexpr unsigned kTopChannel = 76u;
// How far (in powers of two) a score may lie above that one: weights of 2^15 still fit into F16.
constexpr float kRoom = 15.0f;

// softmax(queries x keys) x values: a softmax over all keys, tile by tile. Weights are powers of two relative to the largest score
// so far, or one little below it; when a score lies far above that, what has been summed up gets smaller. The values are 1 in
// their first empty channel, where the weights sum up for the division at the end.
//
// A block has 32 tiles of a head's queries, and each of its 16 waves two of them, so that it reads each tile of keys and of
// values from shared memory only once for both. Three tiles take turns there: while the slower waves still read the values of
// one, the next is complete, and the first waves bring the one after that. grid = {query tiles / 32, heads}, 512 threads.
__device__ __forceinline__ void attention(const u8* __restrict__ queries, const u8* __restrict__ keys, const u8* __restrict__ values, u8* __restrict__ x, AttentionPush pc) {
    constexpr unsigned kWaves = 16u, kSlots = 3u, kUnits = 2u * kTileBytes / 16u; // of a tile of keys and one of values
    __shared__ unsigned stage[kSlots][kUnits * 4u];
    const unsigned tid = threadIdx.x, lane = tid & 31u, half = lane >> 4, j = lane & 15u, head = pc.head + blockIdx.y;
    const unsigned tile = (blockIdx.x * kWaves + (tid >> 5)) * 2u, parts = (pc.used + 15u) / 16u;
    const bool used = pc.first + tile * 16u < pc.used, loads = uniform(tid >> 5) < kUnits / 32u;
    const Global from = uniform(((tid >> 5) < kParts ? keys + (tid >> 5) * 512u : values + ((tid >> 5) - kParts) * 512u) + (size_t)head * pc.tiles * kTileBytes);
    const unsigned lane16 = lane * 16u;
    const unsigned* at = &stage[0][lane * 4u];
    F16x8 q[2][kParts];
    F32x8 sum[2][kParts];
    float top[2] = {0.0f, 0.0f};
    #pragma unroll
    for (unsigned u = 0; u < 2u; ++u) {
        if (used) for (unsigned s = 0; s < kParts; ++s) q[u][s] = as_halves(load4(queries + ((size_t)head * pc.some + tile + u) * kTileBytes + s * 512u + lane * 16u));
        for (unsigned s = 0; s < kParts; ++s) sum[u][s] = F32x8{};
    }
    uint4 next;
    const auto load = [&](unsigned n) { if (loads) next = load4(from + (size_t)n * kTileBytes, lane16); };
    const auto put = [&](unsigned slot) { if (loads) *(uint4*)&stage[slot][tid * 4u] = next; };
    // The scores of a part, with which the values follow the keys into their registers.
    const auto scores = [&](bool first, unsigned slot, uint4 (&part)[kParts], F32x8 (&z)[2]) {
        z[0] = z[1] = F32x8{};
        #pragma unroll
        for (unsigned s = 0; s < kParts; ++s) {
            #pragma unroll
            for (unsigned u = 0; u < 2u; ++u) z[u] = multiply_add(as_halves(part[s]), q[u][s], z[u]);
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (unsigned s = 0; s < kParts; ++s) part[s] = *(const uint4*)(at + slot * (kUnits * 4u) + kUnits * 2u + s * 128u);
        __builtin_amdgcn_sched_barrier(0);
        float grown[2];
        F32x8 s2[2] = {z[0], z[1]};
        #pragma unroll
        for (unsigned u = 0; u < 2u; ++u) for (unsigned i = 0; i < 8; ++i) z[u][i] = exp2_fast(z[u][i]);
        #pragma unroll
        for (unsigned u = 0; u < 2u; ++u) {
            grown[u] = s2[u][0];
            for (unsigned i = 1; i < 8; ++i) grown[u] = fmaxf(grown[u], s2[u][i]);
        }
        #pragma unroll
        for (unsigned u = 0; u < 2u; ++u) for (unsigned i = 0; i < 8; ++i) {
            float e = z[u][i];
            asm volatile("" : "+v"(e)); // here, beside the comparisons: the compiler would leave the powers for later, alone
            z[u][i] = e;
        }
        if (!first && __builtin_amdgcn_ballot_w32(fmaxf(grown[0], grown[1]) > kRoom) == 0u) return;
        #pragma unroll
        for (unsigned u = 0; u < 2u; ++u) {
            const float largest = fmaxf(grown[u], across(grown[u]));
            const float now = first || largest > kRoom ? (float)(_Float16)(top[u] + largest) : top[u], more = now - top[u];
            for (unsigned i = 0; i < 8; ++i) z[u][i] = exp2_fast(__fsub_rn(s2[u][i], more));
            if (!first) {
                const float by = exp2_fast(-more), turned = half ? near<8>(by) : by;
                #pragma unroll
                for (unsigned i = 0; i < 8; ++i) {
                    const float f = pick(turned, i);
                    for (unsigned s = 0; s < kParts; ++s) sum[u][s][i] = __fmul_rn(sum[u][s][i], f);
                }
            }
            top[u] = now;
            if (half) q[u][kTopChannel / 16u][kTopChannel & 7u] = (_Float16)-now;
        }
    };
    load(0u);
    put(0u);
    arrive();
    load(1u);
    unsigned n = 0u;
    #pragma nounroll
    for (;;) {
        #pragma unroll
        for (unsigned slot = 0; slot < kSlots; ++slot) {
            uint4 part[kParts]; // of the keys, then of the values
            F32x8 z[2];
            meet(); // this part is there, and nobody reads the one before the last
            if (used) {
                #pragma unroll
                for (unsigned s = 0; s < kParts; ++s) part[s] = *(const uint4*)(at + slot * (kUnits * 4u) + s * 128u);
            }
            __builtin_amdgcn_sched_barrier(0);
            if (n + 1u < parts) {
                put((slot + 1u) % kSlots);
                arrive();
                if (n + 2u < parts) load(n + 2u);
            }
            __builtin_amdgcn_sched_barrier(0);
            if (used) {
                scores(n == 0u, slot, part, z);
                __builtin_amdgcn_sched_barrier(0);
                F16x8 weight[2];
                #pragma unroll
                for (unsigned u = 0; u < 2u; ++u) {
                    uint4 p; // rounded towards zero, which never gives an infinity
                    p.x = __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(z[u][0], z[u][1]));
                    p.y = __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(z[u][2], z[u][3]));
                    p.z = __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(z[u][4], z[u][5]));
                    p.w = __builtin_bit_cast(unsigned, __builtin_amdgcn_cvt_pkrtz(z[u][6], z[u][7]));
                    weight[u] = as_halves(p);
                }
                #pragma unroll
                for (unsigned s = 0; s < kParts; ++s) {
                    #pragma unroll
                    for (unsigned u = 0; u < 2u; ++u) {
                        sum[u][s] = multiply_add(weight[u], as_halves(part[s]), sum[u][s]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
            if (++n == parts) goto done;
        }
    }
done:
    if (!used) return;
    #pragma unroll
    for (unsigned u = 0; u < 2u; ++u) {
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float by = __builtin_amdgcn_rcpf(pick(sum[u][kChannels / 16u][i], kChannels & 15u));
            #pragma unroll
            for (unsigned s = 0; s < kParts; ++s) {
                const unsigned channel = s * 16u + j, column = head * kChannels + channel;
                if (channel < kChannels) *((u16*)(x + place(kWidth, (tile + u) * 16u + half * 8u + i, column)) + (column & 7u)) = (u16)float_to_half(__fmul_rn(sum[u][s][i], by));
            }
        }
    }
}

} // namespace qwen4_vision

#define VISION_KERNEL(NAME, THREADS, WAVES) extern "C" __global__ __launch_bounds__(THREADS) __attribute__((amdgpu_waves_per_eu(WAVES))) void NAME
VISION_KERNEL(qwen_vision_patches, 96, 10)(const unsigned char* pixels, const unsigned* places, unsigned char* x, qwen4_vision::StartPush pc) { qwen4_vision::patches(pixels, places, x, pc); }
VISION_KERNEL(qwen_vision_start, 144, 10)(float* hidden, const unsigned* places, const float* table, qwen4_vision::StartPush pc) { qwen4_vision::start(hidden, places, table, pc); }
VISION_KERNEL(qwen_vision_norm, 160, 10)(const float* hidden, const float* scale, unsigned char* x, qwen4_vision::NormPush pc) { qwen4_vision::norm(hidden, scale, x, pc); }
// The products' M and waves are also in qwen4_vision.zig (Kernel.shape).
VISION_KERNEL(qwen_vision_heads, 768, 6)(const unsigned char* w, const unsigned char* x, const float* bias, const unsigned* places, const float* turns, unsigned char* queries,
                                         unsigned char* keys, unsigned char* values, qwen4_vision::HeadsPush pc) {
    qwen4_vision::heads<qwen4_vision::Product<30, 5, 4>>(w, x, bias, places, turns, queries, keys, values, pc);
}
VISION_KERNEL(qwen_vision_attention, 512, 8)(const unsigned char* queries, const unsigned char* keys, const unsigned char* values, unsigned char* x, qwen4_vision::AttentionPush pc) {
    qwen4_vision::attention(queries, keys, values, x, pc);
}
VISION_KERNEL(qwen_vision_add, 768, 6)(const unsigned char* w, const unsigned char* x, const float* bias, float* hidden, qwen4_vision::ProductPush pc) {
    qwen4_vision::add<qwen4_vision::Product<18, 3, 4>>(w, x, bias, hidden, pc);
}
VISION_KERNEL(qwen_vision_rows, 768, 6)(const unsigned char* w, const unsigned char* x, const float* bias, float* out, qwen4_vision::ProductPush pc) {
    qwen4_vision::rows<qwen4_vision::Product<18, 3, 4>>(w, x, bias, out, pc);
}
VISION_KERNEL(qwen_vision_curve, 768, 6)(const unsigned char* w, const unsigned char* x, const float* bias, unsigned char* out, qwen4_vision::ProductPush pc) {
    qwen4_vision::curve<qwen4_vision::Product<27, 9, 2>, false>(w, x, bias, out, pc);
}
VISION_KERNEL(qwen_vision_curve_erf, 768, 6)(const unsigned char* w, const unsigned char* x, const float* bias, unsigned char* out, qwen4_vision::ProductPush pc) {
    qwen4_vision::curve<qwen4_vision::Product<18, 3, 4>, true>(w, x, bias, out, pc);
}
#undef VISION_KERNEL
#endif
