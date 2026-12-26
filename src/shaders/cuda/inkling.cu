// Inkling 2 Mini text decoder on ROCm. This source shares the accelerator
// module with kernels.cu, including its half conversions and reductions.

namespace inkling {

constexpr float negative_infinity = -__builtin_inff();

__device__ __forceinline__ float half_at(const unsigned char* data) {
    return zinc_half_to_float(static_cast<unsigned short>(data[0] | (data[1] << 8)));
}

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

enum Weight : unsigned { F32 = 0, F16 = 1, Q4_0 = 2, Q5_0 = 6, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, BF16 = 30 };

__device__ __forceinline__ unsigned row_bytes(unsigned type, unsigned cols) {
    switch (type) {
        case F32: return cols * 4;
        case F16: case BF16: return cols * 2;
        case Q4_0: return cols / 32 * 18;
        case Q5_0: return cols / 32 * 22;
        case Q8_0: return cols / 32 * 34;
        case Q4_K: return cols / 256 * 144;
        case Q5_K: return cols / 256 * 176;
        case Q6_K: return cols / 256 * 210;
        default: return 0;
    }
}

__device__ __forceinline__ float read_weight(const unsigned char* row, unsigned type, unsigned i) {
    switch (type) {
        case F32: return reinterpret_cast<const float*>(row)[i];
        case F16: return half_at(row + 2 * i);
        case BF16: return __uint_as_float(unsigned(row[2 * i] | (row[2 * i + 1] << 8)) << 16);
        case Q4_0: {
            const auto* block = row + (i / 32) * 18;
            const unsigned packed = block[2 + (i & 15)];
            return half_at(block) * (int((packed >> ((i & 16) ? 4 : 0)) & 15) - 8);
        }
        case Q5_0: {
            // f16 d, 32 high bits, then the low nibbles: values 0-15 low, 16-31 high.
            const auto* block = row + (i / 32) * 22;
            const unsigned k = i & 31;
            const unsigned packed = block[6 + (k & 15)];
            const unsigned q = ((packed >> ((k & 16) ? 4 : 0)) & 15) | (((block[2 + (k >> 3)] >> (k & 7)) & 1) << 4);
            return half_at(block) * (int(q) - 16);
        }
        case Q8_0: {
            const auto* block = row + (i / 32) * 34;
            return half_at(block) * reinterpret_cast<const signed char*>(block)[2 + (i & 31)];
        }
        case Q4_K: case Q5_K: {
            const bool five = type == Q5_K;
            const auto* block = row + (i / 256) * (five ? 176 : 144);
            const unsigned sub = (i & 255) / 32;
            const unsigned lane = i & 31;
            const auto* scale = block + 4;
            const unsigned sc = sub < 4 ? scale[sub] & 63 :
                (scale[sub + 4] & 15) | ((scale[sub - 4] >> 6) << 4);
            const unsigned mn = sub < 4 ? scale[sub + 4] & 63 :
                (scale[sub + 4] >> 4) | ((scale[sub] >> 6) << 4);
            const unsigned packed = block[(five ? 48 : 16) + (sub / 2) * 32 + lane];
            const unsigned q = ((packed >> ((sub & 1) * 4)) & 15) |
                (five ? ((unsigned(block[16 + lane]) >> sub) & 1) << 4 : 0);
            return half_at(block) * sc * q - half_at(block + 2) * mn;
        }
        case Q6_K: {
            const auto* block = row + (i / 256) * 210;
            const unsigned half = (i & 255) / 128;
            const unsigned part = (i & 127) / 32;
            const unsigned lane = i & 31;
            const unsigned lo = block[half * 64 + (part & 1) * 32 + lane];
            const unsigned hi = block[128 + half * 32 + lane];
            const int q = int(((lo >> ((part / 2) * 4)) & 15) | (((hi >> (part * 2)) & 3) << 4)) - 32;
            const auto scale = reinterpret_cast<const signed char*>(block)[192 + half * 8 + part * 2 + lane / 16];
            return half_at(block + 208) * scale * q;
        }
        default: return 0.0f;
    }
}

struct Matrix { unsigned rows, cols, type, routes, per_route, blocked; };

template<unsigned Tokens, bool Grouped = false>
__device__ void matvec(const unsigned char* w, const float* x, const unsigned* ids, float* y, Matrix p,
                       const unsigned* order = nullptr, const unsigned* groups = nullptr) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 16;
    const unsigned lane = threadIdx.x & 15;
    const unsigned item = blockIdx.y * Tokens;
    const unsigned expert = Grouped ? groups[blockIdx.y] : p.routes ? ids[item] : 0;
    if (row >= p.rows || expert == 0xffffffffu) return;
    w += (size_t(expert) * p.rows + row) * row_bytes(p.type, p.cols);

    const float* inputs[Tokens];
    unsigned outputs[Tokens];
    #pragma unroll
    for (unsigned j = 0; j < Tokens; ++j) {
        if constexpr (Grouped) {
            const unsigned packed = order[item + j];
            const unsigned token = packed >> 16;
            const unsigned slot = packed & 0xffffu;
            const unsigned route = token * p.routes + slot;
            outputs[j] = packed == 0xffffffffu ? 0xffffffffu : route;
            const unsigned source = packed == 0xffffffffu ? 0 : p.per_route ? route : token;
            inputs[j] = x + size_t(source) * p.cols;
        } else {
            const unsigned source = p.routes && !p.per_route ? item / p.routes : item + j;
            inputs[j] = x + size_t(source) * p.cols;
            outputs[j] = item + j;
        }
    }
    float values[Tokens] = {};
    if (p.type == Q4_0) {
        // A lane loads a byte once to decode both packed half-blocks.
        for (unsigned b = 0; b < p.cols / 32; ++b) {
            const auto* wb = w + b * 18;
            const unsigned packed = wb[2 + lane];
            const float scale = half_at(wb);
            const float lo = scale * (int(packed & 15) - 8);
            const float hi = scale * (int(packed >> 4) - 8);
            #pragma unroll
            for (unsigned j = 0; j < Tokens; ++j) {
                const float* xb = inputs[j] + b * 32;
                values[j] = fmaf(lo, xb[lane], values[j]);
                values[j] = fmaf(hi, xb[lane + 16], values[j]);
            }
        }
    } else {
        for (unsigned i = lane; i < p.cols; i += 16) {
            const float weight = read_weight(w, p.type, i);
            #pragma unroll
            for (unsigned j = 0; j < Tokens; ++j) {
                values[j] = fmaf(weight, inputs[j][i], values[j]);
            }
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < Tokens; ++j) {
        for (unsigned step = 8; step; step >>= 1) values[j] += __shfl_down(values[j], step, 16);
        if (lane == 0 && outputs[j] != 0xffffffffu) y[size_t(outputs[j]) * p.rows + row] = values[j];
    }
}

extern "C" __global__ void inkling_matvec(
        const unsigned char* w, const float* x, const unsigned* ids, float* y, Matrix p) {
    matvec<1>(w, x, ids, y, p);
}

extern "C" __global__ void inkling_matvec4(
        const unsigned char* w, const float* x, const unsigned* ids, float* y, Matrix p) {
    matvec<4>(w, x, ids, y, p);
}

extern "C" __global__ void inkling_experts4(
        const unsigned char* w, const float* x, const unsigned* order, const unsigned* groups,
        float* y, Matrix p) {
    matvec<4, true>(w, x, nullptr, y, p, order, groups);
}

__device__ __forceinline__ void accumulate4(float4 a, float4 b, float4& sum) {
    sum.x = fmaf(a.x, b.x, sum.x);
    sum.y = fmaf(a.y, b.y, sum.y);
    sum.z = fmaf(a.z, b.z, sum.z);
    sum.w = fmaf(a.w, b.w, sum.w);
}

__device__ __forceinline__ float sum4(float4 v) { return (v.x + v.y) + (v.z + v.w); }

__device__ __forceinline__ void project_f32_rows(
        const float4* w, const float4* x, float* y, unsigned rows, unsigned cols) {
    const unsigned row = blockIdx.x * 2 + threadIdx.x / 32;
    if (row >= rows) return;
    const unsigned lane = threadIdx.x & 31;
    w += size_t(row) * cols;
    float4 dot = {};
    for (unsigned i = lane; i < cols; i += 32) accumulate4(w[i], x[i], dot);
    float result = sum4(dot);
    for (unsigned step = 16; step; step >>= 1) result += __shfl_down(result, step, 32);
    if (lane == 0) y[row] = result;
}

// The router and loop controllers project to a small number of rows. Give
// each row a wave and load aligned vectors to expose more memory parallelism.
extern "C" __global__ void inkling_f32_decode(
        const float4* w, const float4* x, float* y, Matrix p) {
    const unsigned cols = p.cols / 4;
    project_f32_rows(w, x + size_t(blockIdx.y) * cols, y + size_t(blockIdx.y) * p.rows, p.rows, cols);
}

// Packed activations for Q4_0 decode. Each group of 32 channels has its own
// scale, so dot4 accumulation preserves the weight block's scale boundaries.
struct Q8Block { float scale; int words[8]; };
struct Quantize { unsigned cols; };
__device__ __forceinline__ void pack_q8(float value, Q8Block* output) {
    const unsigned lane = threadIdx.x & 31;
    float maximum = fabsf(value);
    for (unsigned step = 16; step; step >>= 1) maximum = fmaxf(maximum, __shfl_xor(maximum, step, 32));
    if (lane == 0) output->scale = maximum / 127.0f;
    reinterpret_cast<signed char*>(output->words)[lane] =
        static_cast<signed char>(maximum > 0 ? __float2int_rn(value * (127.0f / maximum)) : 0);
}

extern "C" __global__ void inkling_quantize(const float* x, Q8Block* y, Quantize p) {
    const unsigned chunk = blockIdx.x * 2 + threadIdx.x / 32;
    if (chunk >= p.cols / 32) return;
    const unsigned lane = threadIdx.x & 31;
    const float value = x[size_t(blockIdx.y) * p.cols + chunk * 32 + lane];
    pack_q8(value, y + size_t(blockIdx.y) * (p.cols / 32) + chunk);
}

struct QuantizeInputs { unsigned cols, tokens, stride, first_input; };

extern "C" __global__ void inkling_quantize_inputs(const float* x, Q8Block* y, QuantizeInputs p) {
    const unsigned chunk = blockIdx.x * 2 + threadIdx.x / 32;
    const unsigned blocks = p.cols / 32;
    if (chunk >= blocks) return;
    const unsigned lane = threadIdx.x & 31;
    const auto* input = x + size_t(p.first_input + blockIdx.z) * p.stride;
    const float value = input[size_t(blockIdx.y) * p.cols + chunk * 32 + lane];
    pack_q8(value, y + (size_t(blockIdx.z) * p.tokens + blockIdx.y) * blocks + chunk);
}

__device__ __forceinline__ int inkling_signed_nibbles(unsigned packed) {
    const unsigned x = (packed & 0x0f0f0f0fu) ^ 0x08080808u;
    return static_cast<int>(x | (x & 0x08080808u) * 30u);
}

__device__ __forceinline__ unsigned inkling_load_q4_word(const unsigned char* address) {
    const auto* pair = reinterpret_cast<const unsigned short*>(address);
    return unsigned(pair[0]) | (unsigned(pair[1]) << 16);
}

struct Repack { unsigned blocks; };
// Reorder four complete rows in place. Each tile consists of 16 aligned
// quant blocks followed by their 16 half scales. No model-sized copy is needed.
extern "C" __global__ void inkling_repack_q4(unsigned short* weights, Repack p) {
    extern __shared__ unsigned short original[];
    const unsigned blocks_per_group = 4 * p.blocks;
    weights += size_t(blockIdx.x) * blocks_per_group * 9;
    for (unsigned i = threadIdx.x; i < blocks_per_group * 9; i += 64) original[i] = weights[i];
    __syncthreads();
    for (unsigned i = threadIdx.x; i < blocks_per_group; i += 64) {
        const unsigned block = i % p.blocks;
        const unsigned row = i / p.blocks;
        const unsigned slot = row * 4 + block % 4;
        unsigned short* tile = weights + (block / 4) * (16 * 9);
        tile[128 + slot] = original[i * 9];
        #pragma unroll
        for (unsigned word = 0; word < 8; ++word) tile[slot * 8 + word] = original[i * 9 + 1 + word];
    }
}

__device__ __forceinline__ const unsigned char* blocked_q4_tile(
        const unsigned char* weights, size_t row, unsigned blocks, unsigned block) {
    return weights + ((row / 4) * blocks + (block & ~3u)) * (4 * 18);
}

template<bool Blocked>
__device__ __forceinline__ float packed_q4_dot(
        const unsigned char* weights, const Q8Block* x, size_t row, unsigned blocks) {
    const unsigned lane = threadIdx.x & 15;
    const unsigned word = lane & 3;
    const auto* weight_data = weights + row * blocks * 18;
    float sum = 0;
    for (unsigned i = lane / 4; i < blocks; i += 4) {
        unsigned packed;
        float scale;
        if constexpr (Blocked) {
            const auto* tile = blocked_q4_tile(weights, row, blocks, i);
            const unsigned slot = (row & 3) * 4 + (i & 3);
            packed = reinterpret_cast<const unsigned*>(tile)[slot * 4 + word];
            scale = zinc_half_to_float(reinterpret_cast<const unsigned short*>(tile + 256)[slot]);
        } else {
            const auto* block = weight_data + i * 18;
            // Q4_0 quants have 16-bit alignment in GGUF.
            packed = inkling_load_q4_word(block + 2 + word * 4);
            scale = half_at(block);
        }
        const int lo = inkling_signed_nibbles(packed);
        const int hi = inkling_signed_nibbles(packed >> 4);
        const int dot = __dp4a(hi, x[i].words[4 + word], __dp4a(lo, x[i].words[word], 0));
        sum = fmaf(scale * x[i].scale, float(dot), sum);
    }
    for (unsigned step = 8; step; step >>= 1) sum += __shfl_down(sum, step, 16);
    return sum;
}

extern "C" __global__ void inkling_q4_0_q8(
        const unsigned char* weights, const Q8Block* x, const unsigned* ids, float* y, Matrix p) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 16;
    if (row >= p.rows) return;
    const unsigned route = blockIdx.y;
    const unsigned expert = p.routes ? ids[route] : 0;
    const unsigned input = p.routes && !p.per_route ? route / p.routes : route;
    const unsigned blocks = p.cols / 32;
    const size_t weight_row = size_t(expert) * p.rows + row;
    x += size_t(input) * blocks;
    const float sum = p.blocked ? packed_q4_dot<true>(weights, x, weight_row, blocks)
                                : packed_q4_dot<false>(weights, x, weight_row, blocks);
    if ((threadIdx.x & 15) == 0) y[size_t(route) * p.rows + row] = sum;
}

// `first_tile` is where a launch starts (inkling_q4_0_panel).
struct MatrixTile { unsigned rows, cols, count, routes, per_route, blocked, first_tile; };

// Map four draft rows to one weight row. Sparse rows are grouped by expert;
// padding is skipped so weights and their scales are loaded just once.
template<bool Routed>
__device__ __forceinline__ void packed_q4_rows4(
        const unsigned char* weights, const Q8Block* x, const unsigned* order,
        const unsigned* groups, float* output, MatrixTile p, unsigned row) {
    constexpr unsigned missing = 0xffffffffu;
    const bool routed = Routed && p.routes;
    const unsigned expert = routed ? groups[blockIdx.y] : 0;
    if (row >= p.rows || expert == missing) return;
    const unsigned lane = threadIdx.x & 15;
    const unsigned word = lane & 3;
    const unsigned blocks = p.cols / 32;
    const size_t weight_row = size_t(expert) * p.rows + row;
    // A padded expert tile often contains one route in verification. Use the
    // same dot and reduction as rowwise decode for that route.
    if (routed && order[blockIdx.y * 4 + 1] == missing) {
        const unsigned packed = order[blockIdx.y * 4];
        const unsigned token = packed >> 16;
        const unsigned route = token * p.routes + (packed & 0xffffu);
        const auto* activation = x + size_t(p.per_route ? route : token) * blocks;
        const float sum = p.blocked ? packed_q4_dot<true>(weights, activation, weight_row, blocks)
                                    : packed_q4_dot<false>(weights, activation, weight_row, blocks);
        if (lane == 0) output[size_t(route) * p.rows + row] = sum;
        return;
    }
    const auto* weight_data = weights + weight_row * blocks * 18;
    const Q8Block* activations[4];
    unsigned offsets[4];
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned slot = blockIdx.y * 4 + j;
        const unsigned packed = routed ? order[slot] : slot;
        const unsigned token = routed ? packed >> 16 : slot;
        const bool valid = routed ? packed != missing : slot < p.count;
        const unsigned route = routed ? token * p.routes + (packed & 0xffffu) : token;
        offsets[j] = valid ? route : missing;
        activations[j] = x + size_t(valid ? (p.per_route ? route : token) : 0) * blocks;
    }
    float sums[4] = {};
    for (unsigned i = lane / 4; i < blocks; i += 4) {
        unsigned packed;
        float scale;
        if (p.blocked) {
            const auto* tile = blocked_q4_tile(weights, weight_row, blocks, i);
            const unsigned slot = (row & 3) * 4 + (i & 3);
            packed = reinterpret_cast<const unsigned*>(tile)[slot * 4 + word];
            scale = zinc_half_to_float(reinterpret_cast<const unsigned short*>(tile + 256)[slot]);
        } else {
            const auto* block = weight_data + i * 18;
            packed = inkling_load_q4_word(block + 2 + word * 4);
            scale = half_at(block);
        }
        const int lo = inkling_signed_nibbles(packed);
        const int hi = inkling_signed_nibbles(packed >> 4);
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            if (offsets[j] == missing) continue;
            const auto* block = activations[j] + i;
            const int dot = __dp4a(hi, block->words[4 + word], __dp4a(lo, block->words[word], 0));
            sums[j] = fmaf(scale * block->scale, float(dot), sums[j]);
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        if (offsets[j] == missing) continue;
        for (unsigned step = 8; step; step >>= 1) sums[j] += __shfl_down(sums[j], step, 16);
        if (lane == 0) output[size_t(offsets[j]) * p.rows + row] = sums[j];
    }
}

extern "C" __global__ void inkling_q4_0_q8_shared4(
        const unsigned char* weights, const Q8Block* x, const unsigned* order,
        const unsigned* groups, float* output, MatrixTile p) {
    packed_q4_rows4<true>(weights, x, order, groups, output, p,
                         blockIdx.x * 4 + threadIdx.x / 16);
}

struct ProjectionRegion {
    const unsigned char* weights;
    float* output;
    unsigned rows, end_group, input_block_offset;
};

struct SharedQ4 {
    ProjectionRegion regions[8];
    unsigned cols, count, tokens;
};

// Give each projection the same groups of four rows as a separate GEMV.
template<bool Verify>
__device__ __forceinline__ void shared_q4_projections(const Q8Block* x, const SharedQ4& p) {
    unsigned start = 0;
    for (unsigned i = 0; i < p.count; ++i) {
        const auto& projection = p.regions[i];
        if (blockIdx.x < projection.end_group) {
            const unsigned row = (blockIdx.x - start) * 4 + threadIdx.x / 16;
            if (row >= projection.rows) return;
            const auto* input = x + projection.input_block_offset;
            if constexpr (Verify) {
                packed_q4_rows4<false>(projection.weights, input, nullptr, nullptr, projection.output,
                                       MatrixTile{projection.rows, p.cols, p.tokens, 0, 0, 0}, row);
            } else {
                const float sum = packed_q4_dot<false>(projection.weights, input, row, p.cols / 32);
                if ((threadIdx.x & 15) == 0) projection.output[row] = sum;
            }
            return;
        }
        start = projection.end_group;
    }
}

extern "C" __global__ void inkling_q4_shared_input(const Q8Block* x, SharedQ4 p) {
    shared_q4_projections<false>(x, p);
}

extern "C" __global__ void inkling_q4_verify_shared_input(const Q8Block* x, SharedQ4 p) {
    shared_q4_projections<true>(x, p);
}

// Each wave computes 16 weight rows by 16 activation rows, sharing an
// expert's weights across its routes during prefill. Dequantize each 32-wide
// integer dot with the corresponding weight and activation scales.
extern "C" __global__ void inkling_q4_0_wmma(
        const unsigned char* weights, const Q8Block* activations, const unsigned* order,
        const unsigned* groups, float* output, MatrixTile p) {
    constexpr unsigned missing = 0xffffffffu;
    const unsigned expert = p.routes ? groups[blockIdx.y] : 0;
    if (expert == missing) return;
    const unsigned wave = threadIdx.x / 32;
    const unsigned lane = threadIdx.x & 31;
    const unsigned half = lane / 16;
    const unsigned row_base = blockIdx.x * 32 + wave * 16;
    const unsigned weight_row = row_base + (lane & 15);
    const unsigned column = blockIdx.y * 16 + (lane & 15);
    const unsigned packed_route = p.routes ? order[column] : 0;
    const bool valid_column = p.routes ? packed_route != missing : column < p.count;
    const unsigned token = p.routes ? packed_route >> 16 : column;
    const unsigned route = p.routes ? token * p.routes + (packed_route & 0xffff) : column;
    const unsigned source = valid_column ? (p.per_route ? route : token) : 0;
    const unsigned blocks = p.cols / 32;
    const size_t row_index = size_t(expert) * p.rows + min(weight_row, p.rows - 1);
    const auto* wr = weights + row_index * blocks * 18;
    const auto* src = activations + size_t(source) * blocks;

    using I32x2 = __attribute__((__vector_size__(8))) int;
    using I32x8 = __attribute__((__vector_size__(32))) int;
    float accum[8] = {};
    for (unsigned block = 0; block < blocks; ++block) {
        float weight_scale;
        unsigned bits0, bits1;
        if (p.blocked) {
            const auto* tile = blocked_q4_tile(weights, row_index, blocks, block);
            const unsigned slot = (row_index & 3) * 4 + (block & 3);
            const auto* words = reinterpret_cast<const unsigned*>(tile) + slot * 4 + half * 2;
            bits0 = words[0];
            bits1 = words[1];
            weight_scale = zinc_half_to_float(reinterpret_cast<const unsigned short*>(tile + 256)[slot]);
        } else {
            const unsigned char* row = wr + block * 18;
            bits0 = inkling_load_q4_word(row + 2 + half * 8);
            bits1 = inkling_load_q4_word(row + 6 + half * 8);
            weight_scale = half_at(row);
        }
        if (weight_row >= p.rows) weight_scale = 0.0f;
        const I32x2 lo = {inkling_signed_nibbles(bits0), inkling_signed_nibbles(bits1)};
        const I32x2 hi = {inkling_signed_nibbles(bits0 >> 4), inkling_signed_nibbles(bits1 >> 4)};
        const Q8Block* x = src + block;
        const I32x2 xlo = {x->words[half * 2], x->words[half * 2 + 1]};
        const I32x2 xhi = {x->words[half * 2 + 4], x->words[half * 2 + 5]};
        I32x8 dot = {};
        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, lo, true, xlo, dot, true);
        dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, hi, true, xhi, dot, true);
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const float d = __shfl(weight_scale, half * 8 + i, 32);
            accum[i] = fmaf(d * x->scale, float(dot[i]), accum[i]);
        }
    }
    if (!valid_column) return;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned row = row_base + half * 8 + i;
        if (row < p.rows) output[size_t(route) * p.rows + row] = accum[i];
    }
}

// inkling_q4_0_wmma for up to four 16-column fragments of one 64-column tile
// (routes padded to 64 per expert). Each weight block is loaded and unpacked
// once for all of them; every output keeps inkling_q4_0_wmma's arithmetic,
// so the two kernels write the same bits. A fragment that starts with
// padding holds no routes and is skipped.
extern "C" __global__ void inkling_q4_0_wmma4(
        const unsigned char* weights, const Q8Block* activations, const unsigned* order,
        const unsigned* groups, float* output, MatrixTile p) {
    constexpr unsigned missing = 0xffffffffu;
    constexpr unsigned fragments = 4;
    const unsigned expert = p.routes ? groups[blockIdx.y] : 0;
    if (expert == missing) return;
    const unsigned wave = threadIdx.x / 32;
    const unsigned lane = threadIdx.x & 31;
    const unsigned half = lane / 16;
    const unsigned row_base = blockIdx.x * 32 + wave * 16;
    const unsigned weight_row = row_base + (lane & 15);
    const unsigned blocks = p.cols / 32;
    unsigned active = 0;
    unsigned routes[fragments];
    bool valid[fragments];
    const Q8Block* sources[fragments];
    #pragma unroll
    for (unsigned f = 0; f < fragments; ++f) {
        const unsigned first = blockIdx.y * 64 + f * 16;
        const bool any = p.routes ? order[first] != missing : first < p.count;
        active += any ? 1 : 0;
        const unsigned column = first + (lane & 15);
        const unsigned packed_route = p.routes ? order[column] : 0;
        valid[f] = p.routes ? packed_route != missing : column < p.count;
        const unsigned token = p.routes ? packed_route >> 16 : column;
        routes[f] = p.routes ? token * p.routes + (packed_route & 0xffff) : column;
        sources[f] = activations + size_t(valid[f] ? (p.per_route ? routes[f] : token) : 0) * blocks;
    }
    const size_t row_index = size_t(expert) * p.rows + min(weight_row, p.rows - 1);
    const auto* wr = weights + row_index * blocks * 18;

    using I32x2 = __attribute__((__vector_size__(8))) int;
    using I32x8 = __attribute__((__vector_size__(32))) int;
    float accum[fragments][8] = {};
    for (unsigned block = 0; block < blocks; ++block) {
        float weight_scale;
        unsigned bits0, bits1;
        if (p.blocked) {
            const auto* tile = blocked_q4_tile(weights, row_index, blocks, block);
            const unsigned slot = (row_index & 3) * 4 + (block & 3);
            const auto* words = reinterpret_cast<const unsigned*>(tile) + slot * 4 + half * 2;
            bits0 = words[0];
            bits1 = words[1];
            weight_scale = zinc_half_to_float(reinterpret_cast<const unsigned short*>(tile + 256)[slot]);
        } else {
            const unsigned char* row = wr + block * 18;
            bits0 = inkling_load_q4_word(row + 2 + half * 8);
            bits1 = inkling_load_q4_word(row + 6 + half * 8);
            weight_scale = half_at(row);
        }
        if (weight_row >= p.rows) weight_scale = 0.0f;
        const I32x2 lo = {inkling_signed_nibbles(bits0), inkling_signed_nibbles(bits1)};
        const I32x2 hi = {inkling_signed_nibbles(bits0 >> 4), inkling_signed_nibbles(bits1 >> 4)};
        float d[8];
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) d[i] = __shfl(weight_scale, half * 8 + i, 32);
        #pragma unroll
        for (unsigned f = 0; f < fragments; ++f) {
            if (f >= active) break;
            const Q8Block* x = sources[f] + block;
            const I32x2 xlo = {x->words[half * 2], x->words[half * 2 + 1]};
            const I32x2 xhi = {x->words[half * 2 + 4], x->words[half * 2 + 5]};
            I32x8 dot = {};
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, lo, true, xlo, dot, true);
            dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, hi, true, xhi, dot, true);
            #pragma unroll
            for (unsigned i = 0; i < 8; ++i) accum[f][i] = fmaf(d[i] * x->scale, float(dot[i]), accum[f][i]);
        }
    }
    #pragma unroll
    for (unsigned f = 0; f < fragments; ++f) {
        if (f >= active || !valid[f]) continue;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned row = row_base + half * 8 + i;
            if (row < p.rows) output[size_t(routes[f]) * p.rows + row] = accum[f][i];
        }
    }
}

// inkling_q4_0_wmma4's products with the activations in shared memory. A block
// computes 256 weight rows of one 64-column tile. Its 16 waves fetch the
// tile's activations once, `panel_step` quant blocks at a time, laid out the
// way the matrix unit takes them; before, every wave fetched them for itself.
// Each output is the same sum in the same order, so both kernels write the
// same bits.
//
// The dot products come out as floats without a conversion: the 4-bit weights
// go in unsigned (8 too much each) on top of `panel_magic`, the bits of the
// float 3 * 2^22, and `bias` is 3 * 2^22 + 8 * (the activations' sum). Both lie
// between 2^23 and 2^24, where the next bit pattern is the next integer, so
// their difference is the signed dot exactly.
constexpr unsigned panel_waves = 16;
constexpr unsigned panel_step = 24;
constexpr unsigned panel_magic = 0x4b400000u;
struct PanelInput { float scale, bias; };
struct __attribute__((packed)) Loose64 { unsigned long long bits; };
struct __attribute__((packed)) Loose32 { unsigned bits; };
struct Words4 { int w[4]; };

// Lane `from` of each 16 lanes, for all of them.
__device__ __forceinline__ float panel_share(float v, unsigned from) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlane16(0u, __builtin_bit_cast(unsigned, v), from * 0x11111111u, from * 0x11111111u, true, false));
}

// Four quant blocks of a wave's 16 rows. A lane has eight columns of each
// block's 16 bytes, and two of the scales: those of blocks 0 and 1 in the
// first eight lanes of a half, of blocks 2 and 3 in the others.
struct PanelWeights { uint2 words[4]; unsigned scales; };

template<bool Blocked>
__device__ __forceinline__ PanelWeights panel_weights(const unsigned char* words, const unsigned char* scales) {
    PanelWeights w;
    constexpr unsigned apart = Blocked ? 16 : 18;
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned long long v = reinterpret_cast<const Loose64*>(words + j * apart)->bits;
        w.words[j] = make_uint2(unsigned(v), unsigned(v >> 32));
    }
    if constexpr (Blocked) w.scales = *reinterpret_cast<const unsigned*>(scales);
    else w.scales = unsigned(*reinterpret_cast<const unsigned short*>(scales)) |
                    unsigned(*reinterpret_cast<const unsigned short*>(scales + 18)) << 16;
    return w;
}

template<unsigned Fragments, bool Blocked>
__device__ __forceinline__ void q4_panel(
        const unsigned char* weights, const Q8Block* const source, const bool filled,
        const unsigned (&routes)[4], const bool (&valid)[4], float* output, MatrixTile p,
        int4 (&x)[4][panel_step][32], PanelInput (&in)[4][panel_step][16]) {
    using I32x2 = __attribute__((__vector_size__(8))) int;
    using I32x8 = __attribute__((__vector_size__(32))) int;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 32), lane = threadIdx.x & 31;
    const unsigned half = lane / 16, column = lane & 15;
    const unsigned blocks = p.cols / 32, row_base = (blockIdx.x * panel_waves + wave) * 16;
    const bool busy = row_base < p.rows;
    constexpr unsigned quad = Blocked ? 4 * 72 : 4 * 18;
    // This lane's part of a row's 16 bytes, and of the row's scales.
    const unsigned char *words = weights, *scales = weights;
    {
        const unsigned row = row_base + column, scale_row = row_base + half * 8 + (lane & 7), later = (lane >> 3) & 1;
        if constexpr (Blocked) {
            words += size_t(row / 4) * blocks * 72 + (row & 3) * 64 + half * 8;
            scales += size_t(scale_row / 4) * blocks * 72 + 256 + (scale_row & 3) * 8 + later * 4;
        } else {
            words += size_t(row) * blocks * 18 + 2 + half * 8;
            scales += size_t(scale_row) * blocks * 18 + later * 36;
        }
    }
    unsigned m = panel_magic;
    asm("" : "+v"(m));
    const I32x8 magic = {int(m), int(m), int(m), int(m), int(m), int(m), int(m), int(m)};
    float accum[Fragments][8] = {};
    PanelWeights next;
    if (busy) next = panel_weights<Blocked>(words, scales);
    #pragma unroll 1
    for (unsigned first = 0; first < blocks; first += panel_step) {
        if (first) __syncthreads();
        // A wave brings four of the tile's columns.
        if (wave / 4 < Fragments && filled) {
            const unsigned slot = wave % 4 * 4 + lane / 8, fragment = wave / 4;
            #pragma unroll
            for (unsigned j = 0; j < panel_step / 8; ++j) {
                const unsigned at = j * 8 + (lane & 7);
                if (first + at >= blocks) break;
                const Q8Block* const from = source + first + at;
                const Words4 a = *reinterpret_cast<const Words4*>(from->words), b = *reinterpret_cast<const Words4*>(from->words + 4);
                int sum = 0;
                #pragma unroll
                for (unsigned k = 0; k < 4; ++k) sum = __dp4a(a.w[k], 0x01010101, __dp4a(b.w[k], 0x01010101, sum));
                x[fragment][at][slot] = make_int4(a.w[0], a.w[1], b.w[0], b.w[1]);
                x[fragment][at][16 + slot] = make_int4(a.w[2], a.w[3], b.w[2], b.w[3]);
                in[fragment][at][slot] = {from->scale, __builtin_bit_cast(float, panel_magic + 8 * sum)};
            }
        }
        __syncthreads();
        if (!busy) continue;
        #pragma unroll 1
        for (unsigned at = 0; at < panel_step && first + at < blocks; at += 4) {
            const PanelWeights w = next;
            words += quad;
            scales += quad;
            if (first + at + 4 < blocks) next = panel_weights<Blocked>(words, scales);
            const float s[2] = {zinc_half_to_float(static_cast<unsigned short>(w.scales)), zinc_half_to_float(static_cast<unsigned short>(w.scales >> 16))};
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const I32x2 lo = {int(w.words[j].x & 0x0f0f0f0fu), int(w.words[j].y & 0x0f0f0f0fu)};
                const I32x2 hi = {int(w.words[j].x >> 4 & 0x0f0f0f0fu), int(w.words[j].y >> 4 & 0x0f0f0f0fu)};
                float d[8];
                #pragma unroll
                for (unsigned i = 0; i < 8; ++i) d[i] = panel_share(s[j & 1], i + 8 * (j >> 1));
                #pragma unroll
                for (unsigned f = 0; f < Fragments; ++f) {
                    const int4 a = x[f][at + j][lane];
                    const PanelInput c = in[f][at + j][column];
                    const I32x2 xlo = {a.x, a.y}, xhi = {a.z, a.w};
                    I32x8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, lo, true, xlo, magic, false);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, hi, true, xhi, dot, false);
                    #pragma unroll
                    for (unsigned i = 0; i < 8; ++i)
                        accum[f][i] = fmaf(d[i] * c.scale, __builtin_bit_cast(float, int(dot[i])) - c.bias, accum[f][i]);
                }
            }
        }
    }
    if (!busy) return;
    #pragma unroll
    for (unsigned f = 0; f < Fragments; ++f) {
        if (!valid[f]) continue;
        float4* const to = reinterpret_cast<float4*>(output + size_t(routes[f]) * p.rows + row_base + half * 8);
        to[0] = make_float4(accum[f][0], accum[f][1], accum[f][2], accum[f][3]);
        to[1] = make_float4(accum[f][4], accum[f][5], accum[f][6], accum[f][7]);
    }
}

// The rows are a multiple of 16 and the columns of 128.
extern "C" __global__ __launch_bounds__(512) void inkling_q4_0_panel(
        const unsigned char* weights, const Q8Block* activations, const unsigned* order,
        const unsigned* groups, float* output, MatrixTile p) {
    constexpr unsigned missing = 0xffffffffu;
    __shared__ __attribute__((aligned(16))) int4 x[4][panel_step][32];
    __shared__ PanelInput in[4][panel_step][16];
    const unsigned tile = p.first_tile + blockIdx.y, expert = p.routes ? groups[tile] : 0;
    if (expert == missing) return;
    const unsigned lane = threadIdx.x & 31, wave = threadIdx.x / 32;
    unsigned active = 0, routes[4];
    bool valid[4];
    const auto route_of = [&](unsigned at, unsigned& token) {
        const unsigned packed = p.routes ? order[at] : 0;
        token = p.routes ? packed >> 16 : at;
        return p.routes ? (packed == missing ? missing : token * p.routes + (packed & 0xffff)) : (at < p.count ? at : missing);
    };
    unsigned token;
    #pragma unroll
    for (unsigned f = 0; f < 4; ++f) {
        const unsigned first = tile * 64 + f * 16;
        active += (p.routes ? order[first] != missing : first < p.count) ? 1 : 0;
        routes[f] = route_of(first + (lane & 15), token);
        valid[f] = routes[f] != missing;
    }
    // The column whose activations this lane fetches.
    const unsigned mine = route_of(tile * 64 + (wave & 15) * 4 + lane / 8, token);
    const bool filled = mine != missing;
    const Q8Block* const source = activations + size_t(filled ? (p.per_route ? mine : token) : 0) * (p.cols / 32);
    weights += size_t(expert) * p.rows * (p.cols / 32) * 18;
    if (p.blocked) {
        switch (active) {
            case 1: q4_panel<1, true>(weights, source, filled, routes, valid, output, p, x, in); break;
            case 2: q4_panel<2, true>(weights, source, filled, routes, valid, output, p, x, in); break;
            case 3: q4_panel<3, true>(weights, source, filled, routes, valid, output, p, x, in); break;
            default: q4_panel<4, true>(weights, source, filled, routes, valid, output, p, x, in);
        }
    } else {
        switch (active) {
            case 1: q4_panel<1, false>(weights, source, filled, routes, valid, output, p, x, in); break;
            case 2: q4_panel<2, false>(weights, source, filled, routes, valid, output, p, x, in); break;
            case 3: q4_panel<3, false>(weights, source, filled, routes, valid, output, p, x, in); break;
            default: q4_panel<4, false>(weights, source, filled, routes, valid, output, p, x, in);
        }
    }
}

struct Embed { unsigned hidden, type; };
extern "C" __global__ void inkling_embed(
        const unsigned char* embeddings, const unsigned* ids, float* out, Embed p) {
    const unsigned channel = blockIdx.x * 64 + threadIdx.x;
    if (channel >= p.hidden) return;
    const auto* row = embeddings + size_t(ids[1 + blockIdx.y]) * row_bytes(p.type, p.hidden);
    out[size_t(blockIdx.y) * p.hidden + channel] = read_weight(row, p.type, channel);
}

struct Norm { unsigned width, offset; float eps; unsigned weighted; };

// Inkling 2 Mini's normalizations share one native width. Keep the input
// vectors in registers through the reduction to avoid re-reading the row.
constexpr unsigned mini_width = 2304;
constexpr unsigned mini_vectors = mini_width / 256;
__device__ __forceinline__ void store_norm_mini(const float4 (&values)[mini_vectors], float4 sum,
                                                const float* weight, float* y, float eps) {
    const auto* w4 = reinterpret_cast<const float4*>(weight);
    auto* out4 = reinterpret_cast<float4*>(y);
    const float inv = rsqrtf(zinc_block_reduce_sum_all(sum4(sum)) / mini_width + eps);
    #pragma unroll
    for (unsigned j = 0; j < mini_vectors; ++j) {
        const unsigned i = threadIdx.x + j * 64;
        const float4 value = values[j];
        const float4 scale = weight ? w4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        out4[i] = make_float4(value.x * inv * scale.x, value.y * inv * scale.y,
                              value.z * inv * scale.z, value.w * inv * scale.w);
    }
}

__device__ __forceinline__ void norm_mini(const float* x, const float* weight, float* y, float eps) {
    const auto* in4 = reinterpret_cast<const float4*>(x);
    float4 values[mini_vectors];
    float4 sum = {};
    #pragma unroll
    for (unsigned j = 0; j < mini_vectors; ++j) {
        values[j] = in4[threadIdx.x + j * 64];
        accumulate4(values[j], values[j], sum);
    }
    store_norm_mini(values, sum, weight, y, eps);
}

extern "C" __global__ void inkling_norm(const float* x, const float* weight, float* y, Norm p) {
    x += size_t(blockIdx.x) * p.width;
    y += size_t(blockIdx.x + p.offset) * p.width;
    if (p.width == mini_width) {
        norm_mini(x, p.weighted ? weight : nullptr, y, p.eps);
        return;
    }
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < p.width; i += 64) sum = fmaf(x[i], x[i], sum);
    const float inv = rsqrtf(zinc_block_reduce_sum_all(sum) / p.width + p.eps);
    for (unsigned i = threadIdx.x; i < p.width; i += 64) {
        y[i] = (x[i] * inv) * (p.weighted ? weight[i] : 1.0f);
    }
}

struct Mix { unsigned hidden, capacity, first_token, blocks; unsigned block_ids[16]; };
struct MixNorm { Mix mix; float eps; };

__device__ __forceinline__ float4 weighted_partial(float4 value, float inv, float weight) {
    return make_float4(value.x * inv * weight, value.y * inv * weight,
                       value.z * inv * weight, value.w * inv * weight);
}

__device__ __forceinline__ float4 mix_vector(const float4* current, const float4* saved, const float* weights,
                                             unsigned token, unsigned width, unsigned i, float inv, const Mix& p) {
    float4 result = weighted_partial(current[i], inv, weights[p.blocks]);
    for (unsigned b = 0; b < p.blocks; ++b) {
        const auto* bank = saved + (size_t(p.block_ids[b]) * p.capacity + token) * width;
        const float w = weights[b];
        accumulate4(bank[i], make_float4(w, w, w, w), result);
    }
    return result;
}

template<bool Normalize>
__device__ __forceinline__ void mix_rows(const float* current, const float* saved, const float* query, float* out,
                                        Mix p, const float* norm_weight, float eps) {
    const unsigned token = p.first_token + blockIdx.x;
    current += size_t(token) * p.hidden;
    query += size_t(blockIdx.y) * p.hidden;
    out += (size_t(blockIdx.y) * p.capacity + blockIdx.x) * p.hidden;

    // Both waves reduce independent residual-state scores. Only the current
    // partial block needs normalization, and one barrier publishes the scores.
    const unsigned lane = threadIdx.x & 31;
    const unsigned wave = threadIdx.x / 32;
    const float scale = rsqrtf(float(p.hidden));
    __shared__ float weights[17];
    __shared__ float inv;
    for (unsigned b = wave; b <= p.blocks; b += 2) {
        const bool partial = b == p.blocks;
        const float* state = partial ? current : saved + (size_t(p.block_ids[b]) * p.capacity + token) * p.hidden;
        float dot = 0.0f, norm = 0.0f;
        if (p.hidden % 4 == 0) {
            const auto* query4 = reinterpret_cast<const float4*>(query);
            const auto* state4 = reinterpret_cast<const float4*>(state);
            float4 d = {}, n = {};
            for (unsigned i = lane; i < p.hidden / 4; i += 32) {
                const float4 value = state4[i];
                accumulate4(value, query4[i], d);
                if (partial) accumulate4(value, value, n);
            }
            dot = sum4(d);
            norm = sum4(n);
        } else {
            for (unsigned i = lane; i < p.hidden; i += 32) {
                dot = fmaf(state[i], query[i], dot);
                if (partial) norm = fmaf(state[i], state[i], norm);
            }
        }
        for (unsigned step = 16; step; step >>= 1) {
            dot += __shfl_down(dot, step, 32);
            if (partial) norm += __shfl_down(norm, step, 32);
        }
        if (lane == 0) {
            if (partial) inv = rsqrtf(norm / p.hidden + 1e-6f);
            weights[b] = (partial ? dot * inv : dot) * scale;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float maximum = weights[0];
        for (unsigned b = 1; b <= p.blocks; ++b) maximum = fmaxf(maximum, weights[b]);
        float sum = 0.0f;
        for (unsigned b = 0; b <= p.blocks; ++b) {
            weights[b] = expf(weights[b] - maximum);
            sum += weights[b];
        }
        for (unsigned b = 0; b <= p.blocks; ++b) weights[b] /= sum;
    }
    __syncthreads();
    if constexpr (Normalize) {
        const auto* current4 = reinterpret_cast<const float4*>(current);
        const auto* saved4 = reinterpret_cast<const float4*>(saved);
        constexpr unsigned width = mini_width / 4;
        float4 values[mini_vectors];
        #pragma unroll
        for (unsigned j = 0; j < mini_vectors; ++j)
            values[j] = weighted_partial(current4[threadIdx.x + j * 64], inv, weights[p.blocks]);
        // Reuse each bank's address and weight across the thread's vectors.
        for (unsigned b = 0; b < p.blocks; ++b) {
            const auto* bank = saved4 + (size_t(p.block_ids[b]) * p.capacity + token) * width;
            const float w = weights[b];
            #pragma unroll
            for (unsigned j = 0; j < mini_vectors; ++j)
                accumulate4(bank[threadIdx.x + j * 64], make_float4(w, w, w, w), values[j]);
        }
        // Match the standalone RMSNorm's accumulation and reduction order.
        float4 sum = {};
        #pragma unroll
        for (unsigned j = 0; j < mini_vectors; ++j) accumulate4(values[j], values[j], sum);
        store_norm_mini(values, sum, norm_weight, out, eps);
        return;
    }
    if (p.hidden % 4 == 0) {
        const unsigned width = p.hidden / 4;
        const auto* current4 = reinterpret_cast<const float4*>(current);
        const auto* saved4 = reinterpret_cast<const float4*>(saved);
        auto* output4 = reinterpret_cast<float4*>(out);
        for (unsigned i = threadIdx.x; i < width; i += 64)
            output4[i] = mix_vector(current4, saved4, weights, token, width, i, inv, p);
        return;
    }
    for (unsigned i = threadIdx.x; i < p.hidden; i += 64) {
        float val = current[i] * inv * weights[p.blocks];
        for (unsigned b = 0; b < p.blocks; ++b) {
            val = fmaf(saved[(size_t(p.block_ids[b]) * p.capacity + token) * p.hidden + i], weights[b], val);
        }
        out[i] = val;
    }
}

extern "C" __global__ void inkling_mix(const float* current, const float* saved, const float* query, float* out, Mix p) {
    mix_rows<false>(current, saved, query, out, p, nullptr, 0.0f);
}

extern "C" __global__ void inkling_mix_norm(const float* current, const float* saved, const float* query, float* out,
        const float* weight0, const float* weight1, const float* weight2, MixNorm p) {
    const float* weight = blockIdx.y == 0 ? weight0 : blockIdx.y == 1 ? weight1 : weight2;
    mix_rows<true>(current, saved, query, out, p.mix, weight, p.eps);
}

struct PairNorm { unsigned hidden; };
extern "C" __global__ void inkling_pair_norm(const float* input, const float* message, float* pair, PairNorm p) {
    const size_t offset = size_t(blockIdx.x) * p.hidden;
    const float* x = (blockIdx.y ? message : input) + offset;
    float* y = pair + offset * 2 + blockIdx.y * p.hidden;
    if (p.hidden == mini_width) {
        norm_mini(x, nullptr, y, 1e-6f);
        return;
    }
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < p.hidden; i += 64) sum = fmaf(x[i], x[i], sum);
    const float inv = rsqrtf(zinc_block_reduce_sum_all(sum) / p.hidden + 1e-6f);
    for (unsigned i = threadIdx.x; i < p.hidden; i += 64) y[i] = x[i] * inv;
}

struct Count { unsigned n; };
extern "C" __global__ void inkling_control(
        float* input, const float* message, const float* gain, const float* forget, Count p) {
    const unsigned i = blockIdx.x * 64 + threadIdx.x;
    if (i < p.n) input[i] = fmaf(tanhf(gain[i]), message[i], (1.0f - tanhf(forget[i])) * input[i]);
}

struct ControlRows { unsigned width, rank; };
__device__ __forceinline__ void control_rows(
        float* input, const float* message, const float* low_rank, const float* gain,
        const float* forget, ControlRows p) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 16;
    if (row >= p.width) return;
    const unsigned lane = threadIdx.x & 15;
    const size_t offset = size_t(row) * p.rank;
    input += size_t(blockIdx.y) * p.width;
    message += size_t(blockIdx.y) * p.width;
    low_rank += size_t(blockIdx.y) * p.rank;
    float g = 0.0f, f = 0.0f;
    for (unsigned i = lane; i < p.rank; i += 16) {
        g = fmaf(gain[offset + i], low_rank[i], g);
        f = fmaf(forget[offset + i], low_rank[i], f);
    }
    for (unsigned step = 8; step; step >>= 1) {
        g += __shfl_down(g, step, 16);
        f += __shfl_down(f, step, 16);
    }
    if (lane == 0) input[row] = fmaf(tanhf(g), message[row], (1.0f - tanhf(f)) * input[row]);
}

extern "C" __global__ void inkling_control_rows(
        float* input, const float* message, const float* low_rank, const float* gain,
        const float* forget, ControlRows p) {
    control_rows(input, message, low_rank, gain, forget, p);
}

struct AttentionControls { unsigned rank, count, stride; float eps; };

template<typename T>
__device__ __forceinline__ const T* attention_weights(const T* q, const T* k, const T* v) {
    return blockIdx.z == 0 ? q : blockIdx.z == 1 ? k : v;
}

extern "C" __global__ void inkling_attention_pair_norm(
        const float* inputs, const float* messages, float* pairs, AttentionControls p) {
    const size_t offset = size_t(blockIdx.z) * p.stride + blockIdx.x * mini_width;
    const size_t dst = (2 * (size_t(blockIdx.z) * p.count + blockIdx.x) + blockIdx.y) * mini_width;
    norm_mini((blockIdx.y == 0 ? inputs : messages) + offset, nullptr, pairs + dst, 1e-6f);
}

extern "C" __global__ void inkling_attention_control_down(
        const float4* pairs, float* ranks, const float4* q, const float4* k, const float4* v,
        AttentionControls p) {
    const size_t row = size_t(blockIdx.z) * p.count + blockIdx.y;
    const unsigned cols = 2 * mini_width / 4;
    project_f32_rows(attention_weights(q, k, v), pairs + row * cols, ranks + row * p.rank, p.rank, cols);
}

extern "C" __global__ void inkling_attention_control_rows(
        float* inputs, const float* messages, const float* ranks,
        const float* gain_q, const float* gain_k, const float* gain_v,
        const float* forget_q, const float* forget_k, const float* forget_v, AttentionControls p) {
    const size_t offset = size_t(blockIdx.z) * p.stride;
    const size_t rank_offset = size_t(blockIdx.z) * p.count * p.rank;
    control_rows(inputs + offset, messages + offset, ranks + rank_offset,
                 attention_weights(gain_q, gain_k, gain_v), attention_weights(forget_q, forget_k, forget_v),
                 {mini_width, p.rank});
}

extern "C" __global__ void inkling_attention_control_norm(
        float* inputs, const float* q, const float* k, const float* v, AttentionControls p) {
    float* row = inputs + size_t(blockIdx.z) * p.stride + blockIdx.x * mini_width;
    norm_mini(row, attention_weights(q, k, v), row, p.eps);
}

extern "C" __global__ void inkling_copy(const float* input, float* out, Count p) {
    const unsigned i = blockIdx.x * 64 + threadIdx.x;
    if (i < p.n) out[i] = input[i];
}

struct Convolution {
    unsigned channels, taps, count, history_offset, dynamic_head_dim, residual, trace_offset, trace_stride;
    float scale;
};

extern "C" __global__ void inkling_conv(
        const float* raw, const float* taps, const float* dynamic_taps, float* history,
        const float* residual, float* output, const unsigned* step, float* trace, Convolution p) {
    const unsigned c = blockIdx.x * 64 + threadIdx.x;
    if (c >= p.channels) return;
    history += (size_t(p.history_offset) + c) * (p.taps - 1);
    const unsigned dynamic_stride = p.dynamic_head_dim ? (p.channels / p.dynamic_head_dim) * p.taps : 0;
    const unsigned dynamic_channel = p.dynamic_head_dim ? (c / p.dynamic_head_dim) * p.taps : 0;
    const float* kernel = taps + c * p.taps;
    const unsigned position = step[0];
    if (p.trace_stride) {
        trace += size_t(p.trace_offset) + c;
        for (unsigned i = 0; i + 1 < p.taps; ++i) {
            const bool valid = position + i + 1 >= p.taps;
            trace[size_t(i) * p.trace_stride] = valid ? history[i] : 0.0f;
        }
    }
    for (int t = 0; t < int(p.count); ++t) {
        const size_t idx = size_t(t) * p.channels + c;
        if (p.trace_stride) trace[size_t(t + p.taps - 1) * p.trace_stride] = raw[idx];
        float out = raw[idx];
        for (unsigned lag = 0; lag < p.taps && lag <= position + t; ++lag) {
            const int src = t - int(lag);
            const float x = src >= 0 ? raw[size_t(src) * p.channels + c] : history[int(p.taps - 1) + src];
            const float tap = kernel[p.taps - 1 - lag] +
                (dynamic_stride ? dynamic_taps[size_t(t) * dynamic_stride + dynamic_channel + lag] : 0.0f);
            out = fmaf(x, tap, out);
        }
        output[idx] = out * p.scale + (p.residual ? residual[idx] : 0.0f);
    }

    // Shift towards the oldest entry. When the chunk is shorter than the
    // history, the retained entries have not yet been overwritten.
    for (unsigned i = 0; i + 1 < p.taps; ++i) {
        const int src = int(p.count + i) - int(p.taps - 1);
        if (src >= 0) history[i] = raw[size_t(src) * p.channels + c];
        else if (int(position) + src >= 0) history[i] = history[p.count + i];
        else history[i] = 0.0f;
    }
}

// inkling_conv for a prompt chunk and four taps. A block takes 64 channels, which
// are one line of memory a row, and up to conv_rows rows. Each thread walks down
// its channel with the last inputs in registers, so that a row is read once. The
// sums are inkling_conv's, in the same order.
constexpr unsigned conv_rows = 64;

template<bool Dynamic, bool Residual>
__device__ __forceinline__ void convolve_rows(
        const float* raw, const float* kernel, const float* dynamic_taps, const float* residual, float* output,
        float (&before)[3], int first, int end, unsigned position, unsigned dynamic_stride, Convolution p) {
    constexpr int step = 16;
    #pragma unroll 1
    for (int t = first; t < end; t += step) {
        float x[3 + step], rest[step];
        float4 taps[step];
        #pragma unroll
        for (int i = 0; i < 3; ++i) x[i] = before[i];
        #pragma unroll
        for (int i = 0; i < step; ++i) {
            // Past the last row the last one stands in, and nothing is stored.
            const size_t row = size_t(min(t + i, end - 1));
            x[3 + i] = raw[row * p.channels];
            if constexpr (Residual) rest[i] = residual[row * p.channels];
            if constexpr (Dynamic) taps[i] = *reinterpret_cast<const float4*>(dynamic_taps + row * dynamic_stride);
        }
        #pragma unroll
        for (int i = 0; i < step; ++i) {
            const float4 d = Dynamic ? taps[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float out = fmaf(x[3 + i], kernel[3] + d.x, x[3 + i]);
            const float one = fmaf(x[2 + i], kernel[2] + d.y, out);
            out = position + t + i >= 1 ? one : out;
            const float two = fmaf(x[1 + i], kernel[1] + d.z, out);
            out = position + t + i >= 2 ? two : out;
            const float three = fmaf(x[i], kernel[0] + d.w, out);
            out = position + t + i >= 3 ? three : out;
            if (t + i < end) output[size_t(t + i) * p.channels] = fmaf(out, p.scale, Residual ? rest[i] : 0.0f);
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i) before[i] = x[step + i];
    }
}

extern "C" __global__ void inkling_conv_prefill(
        const float* raw, const float* taps, const float* dynamic_taps, float* history,
        const float* residual, float* output, const unsigned* step, float*, Convolution p) {
    const unsigned c = blockIdx.x * 64 + threadIdx.x;
    const int first = int(blockIdx.y * conv_rows), end = min(first + int(conv_rows), int(p.count));
    history += (size_t(p.history_offset) + c) * 3;
    const unsigned dynamic_stride = p.dynamic_head_dim ? p.channels / p.dynamic_head_dim * 4 : 0;
    if (p.dynamic_head_dim) dynamic_taps += c / p.dynamic_head_dim * 4;
    raw += c;
    residual += c;
    output += c;
    float kernel[4], before[3];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) kernel[i] = taps[size_t(c) * 4 + i];
    #pragma unroll
    for (int i = 0; i < 3; ++i) before[i] = first ? raw[size_t(first - 3 + i) * p.channels] : history[i];
    // The history is read: a chunk of at least 32 rows leaves only its own there.
    if (first == 0) {
        #pragma unroll
        for (unsigned i = 0; i < 3; ++i) history[i] = raw[size_t(p.count - 3 + i) * p.channels];
    }
    const unsigned position = step[0];
    if (dynamic_stride) convolve_rows<true, false>(raw, kernel, dynamic_taps, residual, output, before, first, end, position, dynamic_stride, p);
    else if (p.residual) convolve_rows<false, true>(raw, kernel, dynamic_taps, residual, output, before, first, end, position, 0, p);
    else convolve_rows<false, false>(raw, kernel, dynamic_taps, residual, output, before, first, end, position, 0, p);
}

struct RestoreConv { unsigned channels, history_rows, offset, committed; };
extern "C" __global__ void inkling_restore_conv(float* history, const float* trace, RestoreConv p) {
    const unsigned c = blockIdx.x * 64 + threadIdx.x;
    if (c >= p.channels) return;
    trace += size_t(p.offset) + c;
    for (unsigned i = 0; i < p.history_rows; ++i)
        history[size_t(c) * p.history_rows + i] = trace[size_t(p.committed + i) * p.channels];
}

struct Clip { unsigned dim, heads, scale_floor; float limit, alpha; };
__device__ __forceinline__ void clip_projection(
        float* x, const float* weights, unsigned dim, float limit, float tau) {
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < dim; i += 64) {
        const float value = x[i] * weights[i];
        sum = fmaf(value, value, sum);
    }
    const float norm = sqrtf(zinc_block_reduce_sum_all(sum));
    const float scale = tau * limit / fmaxf(norm, limit);
    for (unsigned i = threadIdx.x; i < dim; i += 64) x[i] = x[i] * weights[i] * scale;
}

__device__ __forceinline__ float clip_temperature(unsigned position, unsigned floor, float alpha) {
    return alpha == 0 ? 1.0f : 1.0f + alpha * logf(fmaxf(1.0f, float(position + 1) / floor));
}

extern "C" __global__ void inkling_clip(float* x, const float* weights, const unsigned* step, Clip p) {
    x += (size_t(blockIdx.y) * p.heads + blockIdx.x) * p.dim;
    weights += blockIdx.x * p.dim;
    clip_projection(x, weights, p.dim, p.limit, clip_temperature(step[0] + blockIdx.y, p.scale_floor, p.alpha));
}

struct KvWrite {
    unsigned dim, heads, capacity;
    float clip, eps;
    unsigned first_row;
};
extern "C" __global__ void inkling_kv(
        const float* k, const float* v, __half* key_cache, __half* val_cache,
        const unsigned* step, KvWrite p) {
    const unsigned width = p.dim * p.heads;
    const unsigned row = p.first_row + blockIdx.y;
    const size_t input = size_t(row) * width + blockIdx.x * p.dim;
    // Without a ring (capacity 0) the rows go one after another.
    const size_t output = size_t(p.capacity ? (step[0] + row) % p.capacity : row) * width + blockIdx.x * p.dim;
    float sum_k = 0.0f, sum_v = 0.0f;
    for (unsigned i = threadIdx.x; i < p.dim; i += 64) {
        sum_k = fmaf(k[input + i], k[input + i], sum_k);
        sum_v = fmaf(v[input + i], v[input + i], sum_v);
    }
    const float k_scale = p.clip / fmaxf(p.clip, sqrtf(zinc_block_reduce_sum_all(sum_k)));
    const float v_scale = rsqrtf(zinc_block_reduce_sum_all(sum_v) / p.dim + p.eps);
    for (unsigned i = threadIdx.x; i < p.dim; i += 64) {
        key_cache[output + i] = __float2half_rn(k[input + i] * k_scale);
        val_cache[output + i] = __float2half_rn(v[input + i] * v_scale);
    }
}

__device__ __forceinline__ float convolve_one(
        float raw, const float* kernel, const float* dynamic, float* history,
        unsigned taps, unsigned position) {
    float out = fmaf(raw, kernel[taps - 1] + (dynamic ? dynamic[0] : 0.0f), raw);
    for (unsigned lag = 1; lag < taps && lag <= position; ++lag) {
        const float tap = kernel[taps - 1 - lag] + (dynamic ? dynamic[lag] : 0.0f);
        out = fmaf(history[taps - 1 - lag], tap, out);
    }
    for (unsigned i = 0; i + 2 < taps; ++i) history[i] = position + i + 2 >= taps ? history[i + 1] : 0.0f;
    history[taps - 2] = raw;
    return out;
}

struct DecodeKv {
    unsigned dim, heads, kv_heads, rel_dim, taps, scale_floor, capacity, dynamic;
    float q_clip, rel_clip, alpha, eps, conv_scale;
};

// Query clipping and key/value convolution are independent after projection.
// Publish both in one decode launch, normalizing K and V in the cache writer.
extern "C" __global__ void inkling_qkv_decode(
        float* q, float* relative, const float* q_weight, const float* rel_weight,
        const float* k, const float* v, const float* k_kernel, const float* v_kernel,
        const float* k_dynamic, const float* v_dynamic, float* history,
        __half* keys, __half* values, const unsigned* step, DecodeKv p) {
    const unsigned position = step[0];
    const unsigned block = blockIdx.x;
    if (block < p.heads * 2) {
        const float tau = clip_temperature(position, p.scale_floor, p.alpha);
        if (block < p.heads) {
            clip_projection(q + block * p.dim, q_weight + block * p.dim, p.dim, p.q_clip, tau);
        } else {
            const unsigned head = block - p.heads;
            clip_projection(relative + head * p.rel_dim, rel_weight + head * p.rel_dim, p.rel_dim, p.rel_clip, tau);
        }
        return;
    }

    const unsigned head = block - p.heads * 2;
    const unsigned input = head * p.dim;
    const unsigned width = p.kv_heads * p.dim;
    const size_t output = size_t(position % p.capacity) * width + input;
    float data_k[2] = {}, data_v[2] = {};
    float sum_k = 0.0f, sum_v = 0.0f;
    for (unsigned i = threadIdx.x; i < p.dim; i += 64) {
        const unsigned channel = input + i;
        const float* kd = p.dynamic ? k_dynamic + head * p.taps : nullptr;
        const float* vd = p.dynamic ? v_dynamic + head * p.taps : nullptr;
        const float cv_k = convolve_one(k[channel], k_kernel + channel * p.taps, kd,
            history + size_t(channel) * (p.taps - 1), p.taps, position) * p.conv_scale;
        const float cv_v = convolve_one(v[channel], v_kernel + channel * p.taps, vd,
            history + size_t(width + channel) * (p.taps - 1), p.taps, position) * p.conv_scale;
        data_k[i / 64] = cv_k;
        data_v[i / 64] = cv_v;
        sum_k = fmaf(cv_k, cv_k, sum_k);
        sum_v = fmaf(cv_v, cv_v, sum_v);
    }
    const float k_scale = p.q_clip / fmaxf(p.q_clip, sqrtf(zinc_block_reduce_sum_all(sum_k)));
    const float v_scale = rsqrtf(zinc_block_reduce_sum_all(sum_v) / p.dim + p.eps);
    for (unsigned i = threadIdx.x; i < p.dim; i += 64) {
        keys[output + i] = __float2half_rn(data_k[i / 64] * k_scale);
        values[output + i] = __float2half_rn(data_v[i / 64] * v_scale);
    }
}

constexpr unsigned attention_tile = 128;
struct Attention {
    unsigned dim, heads, kv_heads, capacity, window, rel_dim, rel_extent, tiles, first_row;
    // The panel's rows, and the first tile of a launch. With `split`, the
    // launches of a recorded graph cover its whole budget of tiles, and each
    // block finds out whether its tile is far, for inkling_attention_far.
    unsigned rows, first_tile, split;

    // Tiles whose keys all lie at least rel_extent tokens before the panel's
    // first row, so that they are there for every row and no relative offset
    // applies to them.
    __device__ __forceinline__ unsigned far_tiles(const unsigned* step) const {
        const unsigned next = step[0] + first_row + 1;
        return next > rel_extent ? (next - rel_extent) / 128 : 0;
    }
};

extern "C" __global__ void inkling_attention(
        const float* q, const float* rel, const float* bias, const __half* keys, const __half* values,
        float* partial, const unsigned* step, const float* sink, const float* gate, float* output, Attention p) {
    const unsigned head = blockIdx.x;
    const unsigned row = p.first_row + blockIdx.y;
    const unsigned query_pos = step[0] + row;
    const unsigned history = p.window ? min(p.window, query_pos + 1) : query_pos + 1;
    const unsigned tile = p.first_tile + blockIdx.z;
    if (p.split && tile < p.far_tiles(step)) return;
    const unsigned first = query_pos + 1 - history + tile * attention_tile;
    const unsigned len = first <= query_pos ? min(attention_tile, query_pos + 1 - first) : 0;
    const unsigned kv_head = head / (p.heads / p.kv_heads);
    const unsigned kv_width = p.dim * p.kv_heads;
    const size_t query_idx = size_t(row) * p.heads + head;
    const size_t partial_idx = size_t(blockIdx.y) * p.heads + head;
    const unsigned lane = threadIdx.x & 15;
    q += query_idx * p.dim;
    rel += query_idx * p.rel_dim;
    partial += (partial_idx * p.tiles + tile) * (p.dim + 2);
    if (!len) {
        if (threadIdx.x == 0) { partial[p.dim] = negative_infinity; partial[p.dim + 1] = 0.0f; }
        return;
    }

    // A tile visits consecutive cache rows and can cross the ring end once.
    const unsigned first_slot = first < p.capacity ? first : first % p.capacity;
    const unsigned contiguous = min(len, p.capacity - first_slot);
    const size_t head_offset = kv_head * p.dim;
    const size_t first_row = size_t(first_slot) * kv_width + head_offset;

    // Each lane reuses the same query elements across all keys in the tile.
    const bool full_head = p.dim == 128;
    float query_fragment[8];
    if (full_head) {
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) query_fragment[i] = q[lane + 16 * i];
    }

    __shared__ float scores[attention_tile];
    const float scale = rsqrtf(float(p.dim));
    for (unsigned i = threadIdx.x / 16; i < len; i += 4) {
        const unsigned pos = first + i;
        const unsigned distance = query_pos - pos;
        const size_t row = i < contiguous ? first_row + size_t(i) * kv_width
                                          : head_offset + size_t(i - contiguous) * kv_width;
        const __half* key = keys + row;
        float dot = 0.0f, offset = 0.0f;
        if (full_head) {
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j)
                dot = fmaf(query_fragment[j], __half2float(key[lane + 16 * j]), dot);
        } else {
            for (unsigned d = lane; d < p.dim; d += 16) dot = fmaf(q[d], __half2float(key[d]), dot);
        }
        if (distance < p.rel_extent) {
            const float* tap = bias + size_t(distance) * p.rel_dim;
            for (unsigned d = lane; d < p.rel_dim; d += 16) offset = fmaf(rel[d], tap[d], offset);
        }
        float score = dot * scale + offset;
        for (unsigned step = 8; step; step >>= 1) score += __shfl_down(score, step, 16);
        if (lane == 0) scores[i] = score;
    }
    __syncthreads();
    float maximum = negative_infinity;
    for (unsigned i = threadIdx.x; i < len; i += 64) maximum = fmaxf(maximum, scores[i]);
    const float max0 = zinc_block_reduce_max(maximum);
    __shared__ float max_score;
    if (threadIdx.x == 0) max_score = max0;
    __syncthreads();
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < len; i += 64) {
        scores[i] = expf(scores[i] - max_score);
        sum += scores[i];
    }
    const float mass = zinc_block_reduce_sum(sum);
    __shared__ float tile_weight, inv_mass;
    if (p.tiles == 1 && threadIdx.x == 0) {
        const float sink_score = sink[query_idx];
        const float highest = fmaxf(max_score, sink_score);
        tile_weight = expf(max_score - highest);
        inv_mass = 1.0f / fmaf(tile_weight, mass, expf(sink_score - highest));
    }
    __syncthreads();
    for (unsigned d = threadIdx.x; d < p.dim; d += 64) {
        float out = 0.0f;
        for (unsigned i = 0; i < contiguous; ++i) {
            out = fmaf(scores[i], __half2float(values[first_row + size_t(i) * kv_width + d]), out);
        }
        for (unsigned i = contiguous; i < len; ++i) {
            out = fmaf(scores[i], __half2float(values[head_offset + size_t(i - contiguous) * kv_width + d]), out);
        }
        if (p.tiles == 1) {
            const size_t idx = query_idx * p.dim + d;
            output[idx] = out * tile_weight * inv_mass * sigmoid(gate[idx]);
        } else {
            partial[d] = out;
        }
    }
    if (p.tiles != 1 && threadIdx.x == 0) {
        partial[p.dim] = max_score;
        partial[p.dim + 1] = mass;
    }
}

// inkling_attention for 128-wide heads with one key per lane. In
// inkling_attention, 16 lanes split a key's dot product: lane l chains the
// products of channels l, l + 16, ..., l + 112, adds its relative offset,
// and the 16 lanes sum with a shfl_down tree (8, 4, 2, 1). Here each lane
// takes the same chains for its own key and sums them in the same tree, and
// each thread takes two adjacent channels of the weighted values; every
// score and output takes the same operations in the same order, so the two
// kernels write the same bits. Inkling 2 Mini's shape only: 128 channels
// and 16 relative channels per head.
constexpr unsigned lane_head = 128, lane_rel = 16;
__device__ __forceinline__ float tree16(const float (&x)[16]) {
    float s8[8];
    #pragma unroll
    for (unsigned l = 0; l < 8; ++l) s8[l] = x[l] + x[l + 8];
    return ((s8[0] + s8[4]) + (s8[2] + s8[6])) + ((s8[1] + s8[5]) + (s8[3] + s8[7]));
}

extern "C" __global__ void inkling_attention_lanes(
        const float* q, const float* rel, const float* bias, const __half* keys, const __half* values,
        float* partial, const unsigned* step, const float* sink, const float* gate, float* output, Attention p) {
    const unsigned head = blockIdx.x;
    const unsigned row = p.first_row + blockIdx.y;
    const unsigned query_pos = step[0] + row;
    const unsigned history = p.window ? min(p.window, query_pos + 1) : query_pos + 1;
    const unsigned tile = p.first_tile + blockIdx.z;
    if (p.split && tile < p.far_tiles(step)) return;
    const unsigned first = query_pos + 1 - history + tile * attention_tile;
    const unsigned len = first <= query_pos ? min(attention_tile, query_pos + 1 - first) : 0;
    const unsigned kv_head = head / (p.heads / p.kv_heads);
    const unsigned kv_width = lane_head * p.kv_heads;
    const size_t query_idx = size_t(row) * p.heads + head;
    const size_t partial_idx = size_t(blockIdx.y) * p.heads + head;
    q += query_idx * lane_head;
    rel += query_idx * p.rel_dim;
    partial += (partial_idx * p.tiles + tile) * (lane_head + 2);
    if (!len) {
        if (threadIdx.x == 0) { partial[lane_head] = negative_infinity; partial[lane_head + 1] = 0.0f; }
        return;
    }

    const unsigned first_slot = first < p.capacity ? first : first % p.capacity;
    const unsigned contiguous = min(len, p.capacity - first_slot);
    const size_t head_offset = kv_head * lane_head;
    const size_t first_row = size_t(first_slot) * kv_width + head_offset;

    __shared__ float4 query[lane_head / 4];
    __shared__ float scores[attention_tile];
    for (unsigned i = threadIdx.x; i < lane_head / 4; i += 64) query[i] = reinterpret_cast<const float4*>(q)[i];
    __syncthreads();
    const float scale = rsqrtf(float(lane_head));
    // A thread takes keys threadIdx.x and threadIdx.x + 64 together, a
    // 16-channel group (one product for each chain) per step.
    const auto key_row = [&](unsigned i) {
        i = min(i, len - 1);
        return i < contiguous ? first_row + size_t(i) * kv_width : head_offset + size_t(i - contiguous) * kv_width;
    };
    const unsigned key0 = threadIdx.x, key1 = threadIdx.x + 64;
    const auto* k0 = reinterpret_cast<const uint4*>(keys + key_row(key0));
    const auto* k1 = reinterpret_cast<const uint4*>(keys + key_row(key1));
    float dot0[16], dot1[16];
    #pragma unroll
    for (unsigned l = 0; l < 16; ++l) dot0[l] = dot1[l] = 0.0f;
    #pragma unroll 1
    for (unsigned j = 0; j < lane_head / 16; ++j) {
        const uint4 a0 = k0[2 * j], b0 = k0[2 * j + 1], a1 = k1[2 * j], b1 = k1[2 * j + 1];
        const unsigned w0[8] = {a0.x, a0.y, a0.z, a0.w, b0.x, b0.y, b0.z, b0.w};
        const unsigned w1[8] = {a1.x, a1.y, a1.z, a1.w, b1.x, b1.y, b1.z, b1.w};
        #pragma unroll
        for (unsigned v = 0; v < 4; ++v) {
            const float4 x = query[4 * j + v];
            const float xs[4] = {x.x, x.y, x.z, x.w};
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                const unsigned l = 4 * v + c;
                const unsigned short h0 = static_cast<unsigned short>(w0[l / 2] >> (16 * (l % 2)));
                const unsigned short h1 = static_cast<unsigned short>(w1[l / 2] >> (16 * (l % 2)));
                dot0[l] = fmaf(xs[c], __half2float(__ushort_as_half(h0)), dot0[l]);
                dot1[l] = fmaf(xs[c], __half2float(__ushort_as_half(h1)), dot1[l]);
            }
        }
    }
    // With 16 relative channels, lane l's offset is the one product of
    // channel l.
    float4 rel4[4];
    #pragma unroll
    for (unsigned v = 0; v < 4; ++v) rel4[v] = reinterpret_cast<const float4*>(rel)[v];
    const auto finish = [&](unsigned i, const float (&dot)[16]) {
        if (i >= len) return;
        const unsigned distance = query_pos - (first + i);
        const bool near = distance < p.rel_extent;
        const auto* tap = reinterpret_cast<const float4*>(bias + size_t(near ? distance : 0) * lane_rel);
        float score[16];
        #pragma unroll
        for (unsigned v = 0; v < 4; ++v) {
            const float4 t = tap[v];
            const float rs[4] = {rel4[v].x, rel4[v].y, rel4[v].z, rel4[v].w};
            const float ts[4] = {t.x, t.y, t.z, t.w};
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                const float offset = near ? fmaf(rs[c], ts[c], 0.0f) : 0.0f;
                score[4 * v + c] = fmaf(dot[4 * v + c], scale, offset);
            }
        }
        scores[i] = tree16(score);
    };
    finish(key0, dot0);
    finish(key1, dot1);
    __syncthreads();
    float maximum = negative_infinity;
    for (unsigned i = threadIdx.x; i < len; i += 64) maximum = fmaxf(maximum, scores[i]);
    const float max0 = zinc_block_reduce_max(maximum);
    __shared__ float max_score;
    if (threadIdx.x == 0) max_score = max0;
    __syncthreads();
    float sum = 0.0f;
    for (unsigned i = threadIdx.x; i < len; i += 64) {
        scores[i] = expf(scores[i] - max_score);
        sum += scores[i];
    }
    const float mass = zinc_block_reduce_sum(sum);
    __shared__ float tile_weight, inv_mass;
    if (p.tiles == 1 && threadIdx.x == 0) {
        const float sink_score = sink[query_idx];
        const float highest = fmaxf(max_score, sink_score);
        tile_weight = expf(max_score - highest);
        inv_mass = 1.0f / fmaf(tile_weight, mass, expf(sink_score - highest));
    }
    __syncthreads();
    const unsigned d = 2 * threadIdx.x;
    const auto value_at = [&](unsigned i) {
        const unsigned slot = i < contiguous ? first_slot + i : i - contiguous;
        return *reinterpret_cast<const __half2*>(values + size_t(slot) * kv_width + head_offset + d);
    };
    float out0 = 0.0f, out1 = 0.0f;
    // Load eight keys' values ahead of their products, which stay in order.
    unsigned i = 0;
    for (; i + 8 <= len; i += 8) {
        __half2 value[8];
        #pragma unroll
        for (unsigned u = 0; u < 8; ++u) value[u] = value_at(i + u);
        #pragma unroll
        for (unsigned u = 0; u < 8; ++u) {
            out0 = fmaf(scores[i + u], __low2float(value[u]), out0);
            out1 = fmaf(scores[i + u], __high2float(value[u]), out1);
        }
    }
    for (; i < len; ++i) {
        const __half2 value = value_at(i);
        out0 = fmaf(scores[i], __low2float(value), out0);
        out1 = fmaf(scores[i], __high2float(value), out1);
    }
    if (p.tiles == 1) {
        const size_t idx = query_idx * lane_head + d;
        output[idx] = out0 * tile_weight * inv_mass * sigmoid(gate[idx]);
        output[idx + 1] = out1 * tile_weight * inv_mass * sigmoid(gate[idx + 1]);
    } else {
        partial[d] = out0;
        partial[d + 1] = out1;
    }
    if (p.tiles != 1 && threadIdx.x == 0) {
        partial[lane_head] = max_score;
        partial[lane_head + 1] = mass;
    }
}

// The far tiles (Attention::far_tiles) of a panel in a global visit. The
// kernels above read a tile's keys and values again for each head and row; a
// block here reads them once for the three heads of a K/V head and eight
// rows. A score still chains the products of channels l, l + 16, ..., l + 112
// and sums the 16 chains in tree16's order, a tile's mass adds what
// zinc_block_reduce_sum adds in the same order, and the values follow in the
// order of their keys: the same bits.
constexpr unsigned far_rows = 8, far_heads = 3, far_queries = far_rows * far_heads, kv_width = 8 * lane_head;

// sum + x * a half of w, rounded once. In assembly because the compiler, left to
// convert the halves, does that ahead of the loops and runs out of registers.
typedef float Query16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) Query16* ScalarQuery16;
__device__ __forceinline__ float add_low(float sum, float x, unsigned w) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel_hi:[0,1,0]" : "+v"(sum) : "v"(x), "v"(w));
    return sum;
}
__device__ __forceinline__ float add_high(float sum, float x, unsigned w) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,1,0] op_sel_hi:[0,1,0]" : "+v"(sum) : "v"(x), "v"(w));
    return sum;
}

// The same for an x that all threads share, in a scalar register. Only the
// compiler's own instructions get the waits that reading one takes, so this is
// plain C++. The empty assembly makes w a new value, which keeps the conversion
// here; w stays in its register.
__device__ __forceinline__ void add_pair_same(float& low, float& high, float x0, float x1, unsigned& w) {
    asm volatile("" : "+v"(w));
    low = fmaf(x0, __half2float(__ushort_as_half(static_cast<unsigned short>(w))), low);
    high = fmaf(x1, __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 16))), high);
}

extern "C" __global__ __launch_bounds__(64) void inkling_attention_far(
        const float* q, const __half* keys, const __half* values, float* partial, const unsigned* step, Attention p) {
    #pragma clang fp contract(off)
    const unsigned tile = p.first_tile + blockIdx.z;
    // A recorded graph has room for later positions' tiles.
    if (p.split && tile >= p.far_tiles(step)) return;
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned top = blockIdx.y * far_rows, count = min(far_rows, p.rows - top) * far_heads;
    const size_t at = size_t(tile) * attention_tile * kv_width + blockIdx.x * lane_head;
    keys += at;
    values += at;
    // Query s: row top + s / 3 of the panel, head 3 * blockIdx.x + s % 3.
    const auto place = [&](unsigned s) { return size_t(top + s / far_heads) * p.heads + blockIdx.x * far_heads + s % far_heads; };

    // A thread scores keys threadIdx.x and threadIdx.x + 64 for every query.
    unsigned key0[lane_head / 2], key1[lane_head / 2];
    #pragma unroll
    for (unsigned v = 0; v < lane_head / 8; ++v) {
        const uint4 a = reinterpret_cast<const uint4*>(keys + size_t(threadIdx.x) * kv_width)[v];
        const uint4 b = reinterpret_cast<const uint4*>(keys + size_t(threadIdx.x + 64) * kv_width)[v];
        key0[4 * v] = a.x; key0[4 * v + 1] = a.y; key0[4 * v + 2] = a.z; key0[4 * v + 3] = a.w;
        key1[4 * v] = b.x; key1[4 * v + 1] = b.y; key1[4 * v + 2] = b.z; key1[4 * v + 3] = b.w;
    }
    __shared__ float4 score4[far_queries][attention_tile / 4];
    // A query is the same for all threads: it comes through the scalar cache,
    // thirty-two channels while the products of the thirty-two before run.
    const float* const queries = q + (size_t(p.first_row) * p.heads + place(0)) * lane_head;
    const auto ask = [&](unsigned s, unsigned g) {
        return reinterpret_cast<ScalarQuery16>(reinterpret_cast<unsigned long long>(queries + (size_t(s / far_heads) * p.heads + s % far_heads) * lane_head))[g];
    };
    const float scale = rsqrtf(float(lane_head));
    Query16 now[2] = {ask(0, 0), ask(0, 1)};
    #pragma unroll 1
    for (unsigned s = 0; s < count; ++s) {
        float dot0[16], dot1[16];
        #pragma unroll
        for (unsigned l = 0; l < 16; ++l) dot0[l] = dot1[l] = 0.0f;
        #pragma unroll
        for (unsigned g = 0; g < lane_head / 16; g += 2) {
            asm volatile("" :: "s"(now[0]), "s"(now[1]));
            const bool last = g + 2 == lane_head / 16;
            const unsigned from = last ? min(s + 1, count - 1) : s;
            const Query16 next[2] = {ask(from, last ? 0 : g + 2), ask(from, last ? 1 : g + 3)};
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                #pragma unroll
                for (unsigned l = 0; l < 16; l += 2) {
                    const unsigned word = 8 * (g + h) + l / 2;
                    add_pair_same(dot0[l], dot0[l + 1], now[h][l], now[h][l + 1], key0[word]);
                    add_pair_same(dot1[l], dot1[l + 1], now[h][l], now[h][l + 1], key1[word]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            now[0] = next[0];
            now[1] = next[1];
        }
        // inkling_attention_lanes adds an offset of zero to each product.
        #pragma unroll
        for (unsigned l = 0; l < 16; ++l) {
            dot0[l] = fmaf(dot0[l], scale, 0.0f);
            dot1[l] = fmaf(dot1[l], scale, 0.0f);
        }
        float* score = reinterpret_cast<float*>(score4[s]);
        score[threadIdx.x] = tree16(dot0);
        score[threadIdx.x + 64] = tree16(dot1);
    }
    __syncthreads();

    // A thread weighs channels 2 * threadIdx.x and the next for every query.
    const unsigned channel = 2 * threadIdx.x;
    unsigned value[attention_tile];
    #pragma unroll
    for (unsigned i = 0; i < attention_tile; ++i) value[i] = *reinterpret_cast<const unsigned*>(values + size_t(i) * kv_width + channel);

    // The waves take turns with the queries' softmax.
    for (unsigned s = wave; s < count; s += 2) {
        float* score = reinterpret_cast<float*>(score4[s]);
        float e[4];
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) e[u] = score[lane + 32 * u];
        float highest = fmaxf(fmaxf(e[0], e[1]), fmaxf(e[2], e[3]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) highest = fmaxf(highest, zinc_shfl_xor(highest, o));
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) score[lane + 32 * u] = e[u] = expf(e[u] - highest);
        const float low = zinc_warp_reduce_sum_full(e[0] + e[2]), high = zinc_warp_reduce_sum_full(e[1] + e[3]);
        if (lane == 0) *reinterpret_cast<float2*>(partial + (place(s) * p.tiles + tile) * (lane_head + 2) + lane_head) = make_float2(highest, low + high);
    }
    __syncthreads();
    // Four queries at a time, four keys a step, with the weights of the next
    // eight keys on their way.
    #pragma unroll 1
    for (unsigned first = 0; first < count; first += 4) {
        constexpr unsigned steps = attention_tile / 4;
        float low[4], high[4];
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) low[u] = high[u] = 0.0f;
        float4 e4[steps][4];
        #pragma unroll
        for (unsigned i = 0; i < steps + 2; ++i) {
            if (i < steps) {
                #pragma unroll
                for (unsigned u = 0; u < 4; ++u) e4[i][u] = score4[first + u][i];
            }
            if (i < 2) continue;
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                #pragma unroll
                for (unsigned u = 0; u < 4; ++u) {
                    const float e[4] = {e4[i - 2][u].x, e4[i - 2][u].y, e4[i - 2][u].z, e4[i - 2][u].w};
                    low[u] = add_low(low[u], e[k], value[4 * (i - 2) + k]);
                    high[u] = add_high(high[u], e[k], value[4 * (i - 2) + k]);
                }
            }
        }
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            if (first + u < count) *reinterpret_cast<float2*>(partial + (place(first + u) * p.tiles + tile) * (lane_head + 2) + channel) = make_float2(low[u], high[u]);
        }
    }
}

// The other tiles of a panel: a global visit's keys that take a relative offset,
// and a sliding visit's, where each row's tiles start one key after those of the
// row before. A block covers one tile of eight rows, which is up to seven keys
// more than a tile, and reads these keys once for the 24 queries. Every row
// keeps its own 128 keys in the order of inkling_attention_lanes, the others
// get no weight: the same bits.
constexpr unsigned near_keys = attention_tile + far_rows, near_taps = near_keys + far_rows;

// The compiler may not move what computes these sums past this place.
__device__ __forceinline__ void keep(const float (&x)[16]) {
    asm volatile("" :: "v"(x[0]), "v"(x[1]), "v"(x[2]), "v"(x[3]), "v"(x[4]), "v"(x[5]), "v"(x[6]), "v"(x[7]),
                       "v"(x[8]), "v"(x[9]), "v"(x[10]), "v"(x[11]), "v"(x[12]), "v"(x[13]), "v"(x[14]), "v"(x[15]));
}

extern "C" __global__ __launch_bounds__(64) void inkling_attention_near(
        const float* q, const float* rel, const float* bias, const __half* keys, const __half* values,
        float* partial, const unsigned* step, Attention p) {
    #pragma clang fp contract(off)
    const unsigned wave = threadIdx.x / 32, lane = threadIdx.x % 32, tile = p.first_tile + blockIdx.z;
    if (p.split && tile < p.far_tiles(step)) return;
    const unsigned top = blockIdx.y * far_rows, rows = min(far_rows, p.rows - top), count = rows * far_heads;
    // Query s: row top + s / 3 of the panel, head 3 * blockIdx.x + s % 3.
    const auto place = [&](unsigned s) { return size_t(top + s / far_heads) * p.heads + blockIdx.x * far_heads + s % far_heads; };
    const auto result = [&](unsigned s) { return partial + (place(s) * p.tiles + tile) * (lane_head + 2); };
    // The tokens before the block's first row, that one included, and the
    // panel's last token, whose keys are in the cache already.
    const unsigned seen = step[0] + p.first_row + top + 1, end = step[0] + p.first_row + p.rows;
    // The first key of row r in this tile.
    const auto begin = [&](unsigned r) { return (p.window && seen + r > p.window ? seen + r - p.window : 0) + tile * attention_tile; };
    const unsigned base = begin(0);
    if (begin(rows - 1) >= seen + rows - 1) {
        for (unsigned s = threadIdx.x; s < count; s += 64) *reinterpret_cast<float2*>(result(s) + lane_head) = make_float2(negative_infinity, 0.0f);
        return;
    }
    // Where key base + k is, in a cache that starts again at its end. Keys
    // after the panel's last count as that one, without weight.
    const unsigned first = base < p.capacity ? base : base % p.capacity, last = end - 1 - base;
    const auto at = [&](unsigned k) {
        const unsigned slot = first + min(k, last);
        return size_t(slot < p.capacity ? slot : slot - p.capacity) * kv_width + blockIdx.x * lane_head;
    };

    // A thread scores keys threadIdx.x and threadIdx.x + 64. As the rows go on,
    // the first keys leave the tile, and the threads that have scored them take
    // over the ones that enter it, from here.
    __shared__ uint4 entering[far_rows * lane_head / 8];
    for (unsigned i = threadIdx.x; i < far_rows * lane_head / 8; i += 64) {
        entering[i] = reinterpret_cast<const uint4*>(keys + at(attention_tile + i / (lane_head / 8)))[i % (lane_head / 8)];
    }
    // The offsets' factors by distance: entry j is for a key that lies
    // seen - 1 - base + j - (near_keys - 1) tokens back.
    __shared__ float4 taps[4][near_taps];
    for (unsigned j = threadIdx.x; j < near_taps; j += 64) {
        const unsigned distance = seen - 1 - base + j - (near_keys - 1);
        const bool counts = distance < p.rel_extent;
        const auto* tap = reinterpret_cast<const float4*>(bias + size_t(counts ? distance : 0) * lane_rel);
        #pragma unroll
        for (unsigned v = 0; v < 4; ++v) {
            const float4 t = tap[v];
            taps[v][j] = counts ? t : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    unsigned key0[lane_head / 2], key1[lane_head / 2];
    const auto* const from0 = reinterpret_cast<const uint4*>(keys + at(threadIdx.x));
    const auto* const from1 = reinterpret_cast<const uint4*>(keys + at(threadIdx.x + 64));
    #pragma unroll
    for (unsigned v = 0; v < lane_head / 8; ++v) {
        const uint4 a = from0[v], b = from1[v];
        key0[4 * v] = a.x; key0[4 * v + 1] = a.y; key0[4 * v + 2] = a.z; key0[4 * v + 3] = a.w;
        key1[4 * v] = b.x; key1[4 * v + 1] = b.y; key1[4 * v + 2] = b.z; key1[4 * v + 3] = b.w;
    }
    __syncthreads();

    __shared__ float4 score4[far_queries][near_keys / 4];
    const float* const queries = q + (size_t(p.first_row) * p.heads + place(0)) * lane_head;
    const float* const offsets = rel + (size_t(p.first_row) * p.heads + place(0)) * lane_rel;
    const auto ask = [&](const float* values, unsigned s, unsigned width, unsigned g) {
        return reinterpret_cast<ScalarQuery16>(reinterpret_cast<unsigned long long>(values + (size_t(s / far_heads) * p.heads + s % far_heads) * width))[g];
    };
    const float scale = rsqrtf(float(lane_head));
    float4 tap0[4], tap1[4];
    const auto take_taps = [&](unsigned r, unsigned shift) {
        const unsigned slot = threadIdx.x < shift ? threadIdx.x + attention_tile : threadIdx.x;
        #pragma unroll
        for (unsigned v = 0; v < 4; ++v) {
            tap0[v] = taps[v][r + near_keys - 1 - slot];
            tap1[v] = taps[v][r + near_keys - 1 - 64 - threadIdx.x];
        }
    };
    take_taps(0, 0);
    // The queries come through the scalar cache, sixteen channels while the
    // products of the sixteen before run, and after a query's last its offsets.
    Query16 now = ask(queries, 0, lane_head, 0);
    #pragma unroll 1
    for (unsigned s = 0; s < count; ++s) {
        const unsigned r = s / far_heads, shift = begin(r) - base;
        // After the row's last head.
        const bool turn = s % far_heads == far_heads - 1;
        const bool leaves = turn && begin(r + 1) - base > shift && threadIdx.x == shift;
        float dot0[16], dot1[16];
        #pragma unroll
        for (unsigned l = 0; l < 16; ++l) dot0[l] = dot1[l] = 0.0f;
        #pragma unroll
        for (unsigned g = 0; g < lane_head / 16; ++g) {
            asm volatile("" :: "s"(now));
            const Query16 next = g + 1 < lane_head / 16 ? ask(queries, s, lane_head, g + 1) : ask(offsets, s, lane_rel, 0);
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (unsigned l = 0; l < 16; l += 2) {
                const unsigned word = 8 * g + l / 2;
                add_pair_same(dot0[l], dot0[l + 1], now[l], now[l + 1], key0[word]);
                add_pair_same(dot1[l], dot1[l + 1], now[l], now[l + 1], key1[word]);
            }
            keep(dot0);
            keep(dot1);
            __builtin_amdgcn_sched_barrier(0);
            if (leaves) {
                #pragma unroll
                for (unsigned v = 0; v < 2; ++v) {
                    const uint4 a = entering[threadIdx.x * (lane_head / 8) + 2 * g + v];
                    key0[8 * g + 4 * v] = a.x; key0[8 * g + 4 * v + 1] = a.y; key0[8 * g + 4 * v + 2] = a.z; key0[8 * g + 4 * v + 3] = a.w;
                }
            }
            now = next;
        }
        asm volatile("" :: "s"(now));
        const Query16 following = ask(queries, min(s + 1, count - 1), lane_head, 0);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (unsigned v = 0; v < 4; ++v) {
            const float t0[4] = {tap0[v].x, tap0[v].y, tap0[v].z, tap0[v].w}, t1[4] = {tap1[v].x, tap1[v].y, tap1[v].z, tap1[v].w};
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                const unsigned l = 4 * v + c;
                dot0[l] = fmaf(dot0[l], scale, now[l] * t0[c]);
                dot1[l] = fmaf(dot1[l], scale, now[l] * t1[c]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        now = following;
        // The row's keys end with its own token, which may lie before the tile.
        const unsigned stop = seen + r > base ? seen + r - base : 0;
        const unsigned slot = threadIdx.x < shift ? threadIdx.x + attention_tile : threadIdx.x;
        float* score = reinterpret_cast<float*>(score4[s]);
        score[slot] = slot < stop ? tree16(dot0) : negative_infinity;
        score[threadIdx.x + 64] = threadIdx.x + 64 < stop ? tree16(dot1) : negative_infinity;
        if (threadIdx.x < far_rows) score[slot ^ attention_tile] = 0.0f;
        if (turn) take_taps(r + 1, begin(r + 1) - base);
    }
    __syncthreads();

    // A thread weighs channels 2 * threadIdx.x and the next for every query.
    const unsigned channel = 2 * threadIdx.x;
    unsigned value[near_keys];
    if (last >= near_keys - 1 && first + near_keys <= p.capacity) {
        const __half* const from = values + size_t(first) * kv_width + blockIdx.x * lane_head + channel;
        #pragma unroll
        for (unsigned i = 0; i < near_keys; ++i) value[i] = *reinterpret_cast<const unsigned*>(from + size_t(i) * kv_width);
        // Keeps the compiler from merging the two branches' loads into one of
        // 136 addresses.
        asm volatile("" : "+v"(value[0]));
    } else {
        #pragma unroll
        for (unsigned i = 0; i < near_keys; ++i) {
            value[i] = *reinterpret_cast<const unsigned*>(values + at(i) + channel);
            if (i % 8 == 7) __builtin_amdgcn_sched_barrier(0);
        }
    }

    // The waves take turns with the queries' softmax.
    for (unsigned s = wave; s < count; s += 2) {
        float* score = reinterpret_cast<float*>(score4[s]) + (begin(s / far_heads) - base);
        float e[4];
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) e[u] = score[lane + 32 * u];
        float highest = fmaxf(fmaxf(e[0], e[1]), fmaxf(e[2], e[3]));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) highest = fmaxf(highest, zinc_shfl_xor(highest, o));
        // A row without keys in the tile has no weights either.
        const float ceiling = fmaxf(highest, -3.4028234663852886e+38f);
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) score[lane + 32 * u] = e[u] = expf(e[u] - ceiling);
        const float low = zinc_warp_reduce_sum_full(e[0] + e[2]), high = zinc_warp_reduce_sum_full(e[1] + e[3]);
        if (lane == 0) *reinterpret_cast<float2*>(result(s) + lane_head) = make_float2(highest, low + high);
    }
    __syncthreads();
    // As in inkling_attention_far.
    #pragma unroll 1
    for (unsigned group = 0; group < count; group += 4) {
        constexpr unsigned steps = near_keys / 4;
        float low[4], high[4];
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) low[u] = high[u] = 0.0f;
        float4 e4[steps][4];
        #pragma unroll
        for (unsigned i = 0; i < steps + 2; ++i) {
            if (i < steps) {
                #pragma unroll
                for (unsigned u = 0; u < 4; ++u) e4[i][u] = score4[group + u][i];
            }
            if (i < 2) continue;
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (unsigned k = 0; k < 4; ++k) {
                #pragma unroll
                for (unsigned u = 0; u < 4; ++u) {
                    const float e[4] = {e4[i - 2][u].x, e4[i - 2][u].y, e4[i - 2][u].z, e4[i - 2][u].w};
                    low[u] = add_low(low[u], e[k], value[4 * (i - 2) + k]);
                    high[u] = add_high(high[u], e[k], value[4 * (i - 2) + k]);
                }
            }
        }
        #pragma unroll
        for (unsigned u = 0; u < 4; ++u) {
            if (group + u < count) *reinterpret_cast<float2*>(result(group + u) + channel) = make_float2(low[u], high[u]);
        }
    }
}

extern "C" __global__ void inkling_attention_merge(
        const float* partial, const float* sink, const float* gate, float* out, Attention p) {
    const size_t partial_idx = size_t(blockIdx.y) * p.heads + blockIdx.x;
    const size_t query_idx = size_t(p.first_row + blockIdx.y) * p.heads + blockIdx.x;
    partial += partial_idx * p.tiles * (p.dim + 2);
    unsigned stride = p.dim + 2;
    __shared__ float maximum, inv_mass;
    if (threadIdx.x == 0) {
        float highest = sink[query_idx];
        for (unsigned i = 0; i < p.tiles; ++i) highest = fmaxf(highest, partial[i * stride + p.dim]);
        maximum = highest;
        float denom = expf(sink[query_idx] - highest);
        for (unsigned i = 0; i < p.tiles; ++i) {
            denom = fmaf(expf(partial[i * stride + p.dim] - highest), partial[i * stride + p.dim + 1], denom);
        }
        inv_mass = 1.0f / denom;
    }
    __syncthreads();
    for (unsigned d = threadIdx.x; d < p.dim; d += 64) {
        float weighted = 0.0f;
        for (unsigned i = 0; i < p.tiles; ++i) {
            const float* tile = partial + i * stride;
            if (tile[p.dim + 1] > 0) weighted = fmaf(expf(tile[p.dim] - maximum), tile[d], weighted);
        }
        const size_t idx = query_idx * p.dim + d;
        out[idx] = weighted * inv_mass * sigmoid(gate[idx]);
    }
}

// inkling_attention_merge for up to 4,096 tiles of 128 channels: the tiles'
// weights are computed once, and a thread loads its two channels of sixteen
// tiles before it adds them, in the same order. Tiles without keys, which a
// recorded graph's budget may end with, have no mass.
constexpr unsigned long_tiles = 4096;
extern "C" __global__ void inkling_attention_merge_long(
        const float* partial, const float* sink, const float* gate, float* out, Attention p) {
    #pragma clang fp contract(off)
    constexpr unsigned stride = lane_head + 2, ahead = 16;
    const size_t query_idx = size_t(p.first_row + blockIdx.y) * p.heads + blockIdx.x;
    partial += (size_t(blockIdx.y) * p.heads + blockIdx.x) * p.tiles * stride;
    __shared__ float4 weight4[long_tiles / 4];
    __shared__ float mass[long_tiles];
    __shared__ float maximum, inv_mass;
    __shared__ unsigned filled;
    float* weight = reinterpret_cast<float*>(weight4);
    float highest = negative_infinity;
    unsigned held = 0;
    for (unsigned i = threadIdx.x; i < p.tiles; i += 64) {
        const float2 tile = *reinterpret_cast<const float2*>(partial + i * stride + lane_head);
        weight[i] = tile.x;
        mass[i] = tile.y;
        highest = fmaxf(highest, tile.x);
        held += tile.y > 0.0f;
    }
    highest = zinc_block_reduce_max(highest);
    const float total = zinc_block_reduce_sum(float(held));
    if (threadIdx.x == 0) {
        maximum = fmaxf(highest, sink[query_idx]);
        filled = unsigned(total);
    }
    __syncthreads();
    const float top = maximum;
    const unsigned tiles = filled;
    for (unsigned i = threadIdx.x; i < tiles; i += 64) weight[i] = expf(weight[i] - top);
    __syncthreads();
    if (threadIdx.x == 0) {
        float denom = expf(sink[query_idx] - top);
        for (unsigned i = 0; i < tiles; ++i) denom = fmaf(weight[i], mass[i], denom);
        inv_mass = 1.0f / denom;
    }
    const unsigned channel = 2 * threadIdx.x;
    float low = 0.0f, high = 0.0f;
    unsigned i = 0;
    for (; i + ahead <= tiles; i += ahead) {
        float2 value[ahead];
        #pragma unroll
        for (unsigned u = 0; u < ahead; ++u) value[u] = *reinterpret_cast<const float2*>(partial + (i + u) * stride + channel);
        #pragma unroll
        for (unsigned v = 0; v < ahead / 4; ++v) {
            const float4 w4 = weight4[i / 4 + v];
            const float w[4] = {w4.x, w4.y, w4.z, w4.w};
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                low = fmaf(w[c], value[4 * v + c].x, low);
                high = fmaf(w[c], value[4 * v + c].y, high);
            }
        }
    }
    for (; i < tiles; ++i) {
        const float2 value = *reinterpret_cast<const float2*>(partial + i * stride + channel);
        low = fmaf(weight[i], value.x, low);
        high = fmaf(weight[i], value.y, high);
    }
    __syncthreads();
    const size_t idx = query_idx * lane_head + channel;
    out[idx] = low * inv_mass * sigmoid(gate[idx]);
    out[idx + 1] = high * inv_mass * sigmoid(gate[idx + 1]);
}

// ---- a whole prompt chunk's attention on the matrix units ----
//
// inkling_attention_far_chunk and inkling_attention_near_chunk do the prompt
// attention of up to 1,024 rows in two launches. A block of 12 waves takes one
// K/V head and a panel of 64 rows whose first position is a multiple of 64;
// each wave has 16 rows of one of the three heads that share the K/V head. 64
// keys at a time go through shared memory, a part: the keys as they are and
// the values turned over, channels first.
//
// The matrix instruction multiplies F16 by F16 and adds in F32. The keys and
// values are F16 already. Queries, relative factors, offsets and weights go in
// as two halves each, x = high + low, so that the products keep the accuracy
// of F32. Only the order of the additions differs from inkling_attention, and
// with it the last bits.
typedef _Float16 Halves8 __attribute__((ext_vector_type(8)));
typedef float Floats8 __attribute__((ext_vector_type(8)));
constexpr unsigned part_keys = 64, chunk_rows = 64, chunk_reach = 1024;
constexpr float log2_e = 1.4426950408889634f;
// Weights are scaled so that the F16 halves hold them down to 2^-39 of the
// highest.
constexpr float weight_up = 32768.0f;

__device__ __forceinline__ float other_half(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0u, __builtin_bit_cast(unsigned, x), 0x76543210u, 0xfedcba98u, false, false));
}
__device__ __forceinline__ void split_halves(const Floats8& x, Halves8& high, Halves8& low) {
    #pragma unroll
    for (unsigned e = 0; e < 8; ++e) {
        const _Float16 h = static_cast<_Float16>(x[e]);
        high[e] = h;
        low[e] = static_cast<_Float16>(x[e] - static_cast<float>(h));
    }
}
__device__ __forceinline__ Floats8 floats8(const float* from) {
    const float4 a = reinterpret_cast<const float4*>(from)[0], b = reinterpret_cast<const float4*>(from)[1];
    return Floats8{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
}
__device__ __forceinline__ void put8(float* to, const Floats8& x) {
    reinterpret_cast<float4*>(to)[0] = make_float4(x[0], x[1], x[2], x[3]);
    reinterpret_cast<float4*>(to)[1] = make_float4(x[4], x[5], x[6], x[7]);
}
// acc + a * b for 16 x 16 x 16. Lane (c, hh) of a wave, lane = 16 * hh + c, has
// channels 8 * hh and the seven after it: of result column c in `a`, of row c
// in `b`. It gets row c's columns 8 * hh and the seven after it.
__device__ __forceinline__ Floats8 product16(const Halves8& a, const Halves8& b, const Floats8& acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
}
// The instruction rounds once for every four products, and always a little
// downwards: by about a ninth of the last bit on average. Over 4,096 products
// that is an error of 6e-6, nearly all of it in one direction. So the sums
// change their sign now and then and the errors cancel. A score does so after
// five of its eight steps, when half of its error is made: chunk_queries turns
// the last three steps' channels. A row's sum of values does so with every
// part (ChunkSum::up). The signs are turned within multiplications that are
// there anyway: a sign on the instruction's own third operand would make it
// wait for the one before.
constexpr unsigned turned = 5;

// Threads 0 to 255 bring a part of 64 keys: thread id brings the key in row
// `row`, its id % 64th, channels 32 * (id / 64) and the 31 after it.
__device__ __forceinline__ void put_key(_Float16* kt, _Float16* vt, unsigned u, const uint4& a, const Halves8& b) {
    const unsigned k = threadIdx.x % part_keys, ch = 32 * (threadIdx.x / part_keys) + 8 * u;
    *reinterpret_cast<uint4*>(kt + (k / 16 * 8 + ch / 16) * 256 + k % 16 * 16 + ch % 16) = a;
    _Float16* const to = vt + (ch / 16 * 4 + k / 16) * 256 + ch % 16 * 16 + k % 16;
    #pragma unroll
    for (unsigned e = 0; e < 8; ++e) to[16 * e] = b[e];
}
__device__ __forceinline__ void bring_key(const __half* keys, const __half* values, size_t row, unsigned head, _Float16* kt, _Float16* vt) {
    const size_t at = row * kv_width + head * lane_head + 32 * (threadIdx.x / part_keys);
    const uint4* const k = reinterpret_cast<const uint4*>(keys + at);
    const Halves8* const v = reinterpret_cast<const Halves8*>(values + at);
    const uint4 k0 = k[0], k1 = k[1], k2 = k[2], k3 = k[3];
    const Halves8 v0 = v[0], v1 = v[1], v2 = v[2], v3 = v[3];
    put_key(kt, vt, 0, k0, v0);
    put_key(kt, vt, 1, k1, v1);
    put_key(kt, vt, 2, k2, v2);
    put_key(kt, vt, 3, k3, v3);
}

// A wave's running softmax over the parts it has seen: its rows' sums of the
// values, weighted by exp(score - highest) * up, and the weights' sum. The
// highest score starts as a finite number, so that rows without keys stay
// clear of infinity minus infinity.
struct ChunkSum {
    Floats8 sum[8];
    float highest, mass, up; // up is weight_up or its negative
    __device__ __forceinline__ void clear() {
        #pragma unroll
        for (unsigned r = 0; r < 8; ++r) sum[r] = 0.0f;
        highest = -3.4028234663852886e+38f;
        mass = 0.0f;
        up = weight_up;
    }
    // The factor that takes `up` out of the sums.
    __device__ __forceinline__ float down() const { return up * (1.0f / (weight_up * weight_up)); }
    // Adds a part. Lane (c, hh) has row c's scores for keys 16 * t + 8 * hh and
    // the seven after it.
    __device__ __forceinline__ void add(const Floats8 (&score)[4], const _Float16* vt, unsigned c, unsigned hh) {
        float m = highest;
        #pragma unroll
        for (unsigned t = 0; t < 4; ++t) {
            #pragma unroll
            for (unsigned e = 0; e < 8; ++e) m = fmaxf(m, score[t][e]);
        }
        m = fmaxf(m, other_half(m));
        const float keep_share = __builtin_amdgcn_exp2f((highest - m) * log2_e);
        highest = m;
        up = -up;
        float added = 0.0f;
        Halves8 high[4], low[4];
        #pragma unroll
        for (unsigned t = 0; t < 4; ++t) {
            Floats8 x;
            #pragma unroll
            for (unsigned e = 0; e < 8; ++e) {
                const float w = __builtin_amdgcn_exp2f((score[t][e] - m) * log2_e);
                added += w;
                x[e] = w * up;
            }
            split_halves(x, high[t], low[t]);
        }
        mass = mass * keep_share + (added + other_half(added));
        // Lane (c, hh) has channels 16 * r + 8 * hh and the seven after it.
        #pragma unroll
        for (unsigned r = 0; r < 8; ++r) {
            Floats8 acc = sum[r] * -keep_share;
            #pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                const Halves8 v = *reinterpret_cast<const Halves8*>(vt + (r * 4 + t) * 256 + c * 16 + hh * 8);
                acc = product16(v, high[t], acc);
                acc = product16(v, low[t], acc);
            }
            sum[r] = acc;
        }
    }
};

// A wave's queries as halves, the channels from step `turned` on negated.
__device__ __forceinline__ void chunk_queries(const float* q, size_t row, unsigned heads, unsigned head, unsigned hh, Halves8 (&high)[8], Halves8 (&low)[8]) {
    const float* const from = q + (row * heads + head) * lane_head + 8 * hh;
    #pragma unroll
    for (unsigned s = 0; s < 8; ++s) {
        split_halves(floats8(from + 16 * s), high[s], low[s]);
        if (s >= turned) high[s] = -high[s], low[s] = -low[s];
    }
}
// Minus the products of 16 rows' queries with keys 16 * t to 16 * t + 15 of a
// part.
__device__ __forceinline__ Floats8 turned_products(const _Float16* kt, unsigned t, unsigned c, unsigned hh, const Halves8 (&high)[8], const Halves8 (&low)[8]) {
    Floats8 acc = 0.0f;
    #pragma unroll
    for (unsigned g = 0; g < 8; ++g) {
        const Halves8 k = *reinterpret_cast<const Halves8*>(kt + (t * 8 + g) * 256 + c * 16 + hh * 8);
        acc = product16(k, high[g], g == turned ? -acc : acc);
        acc = product16(k, low[g], acc);
    }
    return acc;
}

// A global visit's keys at least 1,024 tokens before a panel's first row: all
// its rows see them, and no relative offset applies. The blocks with the same
// panel and head share them out (`slots`), and each writes one partial result
// a query: the sums, the highest score and the weights' sum. After every 4,096
// keys a block adds what it has to its result in memory, so that no sum grows
// long.
struct FarChunk { unsigned heads, position, rows, slots; };
extern "C" __global__ __launch_bounds__(384) void inkling_attention_far_chunk(
        const float* q, const __half* keys, const __half* values, float* partial, FarChunk p) {
    const unsigned id = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(id / 32), lane = id % 32, c = lane % 16, hh = lane / 16;
    const unsigned head = blockIdx.x * 3 + wave % 3, first_row = blockIdx.y * chunk_rows, rows = min(chunk_rows, p.rows - first_row), top = wave / 3 * 16;
    const unsigned start = p.position + first_row, parts = start > chunk_reach ? (start - chunk_reach) / part_keys : 0;
    const unsigned each = (parts + p.slots - 1) / p.slots, first = min(parts, blockIdx.z * each), last = min(parts, first + each);
    const bool busy = top < rows, mine = top + c < rows;
    // Two parts: the next one comes while the waves work on this one.
    __shared__ __attribute__((aligned(16))) _Float16 kt[2][part_keys * lane_head], vt[2][lane_head * part_keys];
    float* const to = partial + ((size_t(first_row + top + c) * p.heads + head) * p.slots + blockIdx.z) * (lane_head + 2);
    if (first == last) {
        if (mine && hh == 0) *reinterpret_cast<float2*>(to + lane_head) = make_float2(negative_infinity, 0.0f);
        return;
    }
    const auto bring = [&](unsigned part) {
        if (id < 256) bring_key(keys, values, size_t(part) * part_keys + id % part_keys, blockIdx.x, kt[part & 1], vt[part & 1]);
    };
    Halves8 high[8], low[8];
    if (busy) chunk_queries(q, first_row + min(top + c, rows - 1), p.heads, head, hh, high, low);
    const float scale = rsqrtf(float(lane_head));
    ChunkSum s;
    s.clear();
    constexpr unsigned stretch = 4096 / part_keys;
    bring(first);
    __syncthreads();
    #pragma unroll 1
    for (unsigned part = first; part < last; ++part) {
        if (part + 1 < last) bring(part + 1);
        if (busy) {
            Floats8 score[4];
            #pragma unroll
            for (unsigned t = 0; t < 4; ++t) score[t] = turned_products(kt[part & 1], t, c, hh, high, low) * -scale;
            s.add(score, vt[part & 1], c, hh);
            const unsigned done = part + 1 - first;
            if (mine && (done % stretch == 0 || part + 1 == last)) {
                const bool begun = done > stretch;
                float2 before = make_float2(negative_infinity, 0.0f);
                if (begun) before = *reinterpret_cast<const float2*>(to + lane_head);
                const float m = fmaxf(before.x, s.highest), old_share = begun ? __builtin_amdgcn_exp2f((before.x - m) * log2_e) : 0.0f;
                const float share = __builtin_amdgcn_exp2f((s.highest - m) * log2_e), down = share * s.down();
                #pragma unroll
                for (unsigned r = 0; r < 8; ++r) {
                    float* const at = to + 16 * r + 8 * hh;
                    Floats8 x = s.sum[r] * down;
                    if (begun) x += floats8(at) * old_share;
                    put8(at, x);
                }
                if (hh == 0) *reinterpret_cast<float2*>(to + lane_head) = make_float2(m, s.mass * share + before.y * old_share);
                s.clear();
            }
        }
        __syncthreads();
    }
}

// The last 1,024 keys before each panel and the panel's own, 17 parts, with the
// relative offsets; then the far partial results, the sink and the gate. A
// sliding visit takes the keys before the chunk from its ring and the chunk's
// own from `fresh`, and each row sees 1,024 of them. A global visit has them
// all in its cache, and `slots` partial results a query.
//
// The offset term for row r and the key d tokens before it is rel[r] . bias[d].
// The matrix instruction gives it for 16 rows and 16 distances, but the same 16
// keys lie at other distances for each row. So a wave keeps the terms of two
// blocks of 16 distances in shared memory, and each lane picks its own keys'.
struct NearChunk { unsigned heads, position, rows, capacity, sliding, slots; };
extern "C" __global__ __launch_bounds__(384) void inkling_attention_near_chunk(
        const float* q, const float* rel, const _Float16* bias, const __half* keys, const __half* values,
        const __half* fresh_keys, const __half* fresh_values, const float* partial, const float* sink, const float* gate,
        float* out, NearChunk p) {
    const unsigned id = threadIdx.x, wave = __builtin_amdgcn_readfirstlane(id / 32), lane = id % 32, c = lane % 16, hh = lane / 16;
    const unsigned head = blockIdx.x * 3 + wave % 3, first_row = blockIdx.y * chunk_rows, rows = min(chunk_rows, p.rows - first_row), top = wave / 3 * 16;
    const unsigned start = p.position + first_row;
    const bool busy = top < rows;
    __shared__ __attribute__((aligned(16))) _Float16 kt[part_keys * lane_head], vt[lane_head * part_keys];
    __shared__ __attribute__((aligned(16))) float terms[12][16][32];
    const size_t row = first_row + min(top + c, rows - 1);
    Halves8 high[8], low[8], rel_high, rel_low;
    if (busy) {
        chunk_queries(q, row, p.heads, head, hh, high, low);
        split_halves(floats8(rel + (row * p.heads + head) * lane_rel + 8 * hh), rel_high, rel_low);
    }
    const float scale = rsqrtf(float(lane_head));
    // The terms of distances 16 * m to 16 * m + 15, for m from -4 to 67: the
    // table has 64 rows of zeros at both ends (inkling_split_offsets).
    float* const mine = terms[wave][c];
    const auto offset_terms = [&](int m) {
        const _Float16* const from = bias + size_t((m + 4) * 16 + int(c)) * (2 * lane_rel) + 8 * hh;
        const Halves8 bh = *reinterpret_cast<const Halves8*>(from), bl = *reinterpret_cast<const Halves8*>(from + lane_rel);
        Floats8 acc = 0.0f;
        acc = product16(bh, rel_low, acc);
        acc = product16(bl, rel_high, acc);
        acc = product16(bh, rel_high, acc);
        put8(mine + (m & 1) * 16 + 8 * hh, acc);
        asm volatile("" ::: "memory");
    };
    // Where they are: key j of 16 lies c - j tokens beyond distance 16 * m, for
    // even and for odd m.
    unsigned slot[2][8];
    #pragma unroll
    for (unsigned e = 0; e < 8; ++e) {
        slot[0][e] = (c - 8 * hh - e) & 31;
        slot[1][e] = 16 + c - 8 * hh - e;
    }
    ChunkSum s;
    s.clear();
    const unsigned skipped = start < chunk_reach ? (chunk_reach - start) / part_keys : 0;
    constexpr unsigned near_parts = chunk_reach / part_keys + 1;
    if (busy) offset_terms(int(chunk_reach / 16) - 4 * int(skipped) + int(top / 16));
    #pragma unroll 1
    for (unsigned part = skipped; part < near_parts; ++part) {
        const unsigned base = start + part * part_keys - chunk_reach;
        if (id < 256) {
            const bool fresh = p.sliding && base >= p.position;
            // Keys after the chunk's last count as that one, and get no weight.
            const unsigned k = min(id % part_keys, p.position + p.rows - 1 - base);
            const size_t at = fresh ? base - p.position + k : p.sliding ? (base + k) % p.capacity : base + k;
            bring_key(fresh ? fresh_keys : keys, fresh ? fresh_values : values, at, blockIdx.x, kt, vt);
        }
        __syncthreads();
        if (busy) {
            const bool newest = part + 1 == near_parts, oldest = p.sliding && part == 0;
            Floats8 score[4];
            #pragma unroll
            for (unsigned t = 0; t < 4; ++t) {
                const int m = int(chunk_reach / 16) - 4 * int(part) + int(top / 16) - int(t);
                offset_terms(m - 1);
                Floats8 term;
                #pragma unroll
                for (unsigned e = 0; e < 8; ++e) term[e] = mine[m & 1 ? slot[1][e] : slot[0][e]];
                score[t] = turned_products(kt, t, c, hh, high, low) * -scale + term;
                if (newest || oldest) {
                    // The newest part ends with each row's own key; a sliding
                    // row's oldest key comes after that place.
                    #pragma unroll
                    for (unsigned e = 0; e < 8; ++e) {
                        const bool reached = 16 * t + 8 * hh + e <= top + c;
                        if (reached != newest) score[t][e] = negative_infinity;
                    }
                }
            }
            s.add(score, vt, c, hh);
        }
        __syncthreads();
    }
    if (!busy || top + c >= rows) return;
    const size_t query = row * p.heads + head;
    partial += query * p.slots * (lane_head + 2);
    float most = fmaxf(s.highest, sink[query]);
    #pragma unroll 1
    for (unsigned i = 0; i < p.slots; ++i) most = fmaxf(most, partial[i * (lane_head + 2) + lane_head]);
    const float share = __builtin_amdgcn_exp2f((s.highest - most) * log2_e);
    float mass = s.mass * share + __builtin_amdgcn_exp2f((sink[query] - most) * log2_e);
    #pragma unroll
    for (unsigned r = 0; r < 8; ++r) s.sum[r] = s.sum[r] * (share * s.down());
    #pragma unroll 1
    for (unsigned i = 0; i < p.slots; ++i) {
        const float* const from = partial + i * (lane_head + 2);
        const float2 end = *reinterpret_cast<const float2*>(from + lane_head);
        if (end.y <= 0.0f) continue;
        const float w = __builtin_amdgcn_exp2f((end.x - most) * log2_e);
        mass += end.y * w;
        #pragma unroll
        for (unsigned r = 0; r < 8; ++r) s.sum[r] += floats8(from + 16 * r + 8 * hh) * w;
    }
    const float down = 1.0f / mass;
    #pragma unroll
    for (unsigned r = 0; r < 8; ++r) {
        const size_t at = query * lane_head + 16 * r + 8 * hh;
        const Floats8 g = floats8(gate + at);
        Floats8 x;
        #pragma unroll
        for (unsigned e = 0; e < 8; ++e) x[e] = s.sum[r][e] * down * sigmoid(g[e]);
        put8(out + at, x);
    }
}

// A layer's relative offsets as two halves each, high then low, with 64 rows of
// zeros before and after them, for inkling_attention_near_chunk.
struct SplitOffsets { unsigned rows; };
extern "C" __global__ void inkling_split_offsets(const float* bias, _Float16* out, SplitOffsets p) {
    const unsigned i = blockIdx.x * 64 + threadIdx.x, row = i / lane_rel, c = i % lane_rel;
    const float x = row >= 64 && row < 64 + p.rows ? bias[size_t(row - 64) * lane_rel + c] : 0.0f;
    const _Float16 high = static_cast<_Float16>(x);
    out[(2 * row) * lane_rel + c] = high;
    out[(2 * row + 1) * lane_rel + c] = static_cast<_Float16>(x - static_cast<float>(high));
}

// A chunk's keys and values go into a sliding visit's ring once the attention
// has read what they replace: one row a block.
struct RingStore { unsigned capacity; };
extern "C" __global__ void inkling_ring_store(
        const __half* fresh_keys, const __half* fresh_values, __half* keys, __half* values, const unsigned* step, RingStore p) {
    const size_t from = size_t(blockIdx.x) * kv_width + threadIdx.x * 16, to = size_t((step[0] + blockIdx.x) % p.capacity) * kv_width + threadIdx.x * 16;
    #pragma unroll
    for (unsigned u = 0; u < 2; ++u) {
        reinterpret_cast<uint4*>(keys + to)[u] = reinterpret_cast<const uint4*>(fresh_keys + from)[u];
        reinterpret_cast<uint4*>(values + to)[u] = reinterpret_cast<const uint4*>(fresh_values + from)[u];
    }
}

struct Route { unsigned experts, active, biased; float scale; };
extern "C" __global__ void inkling_route(
        const float* logits, const float* bias, unsigned* ids, float* weights, Route p) {
    const unsigned lane = threadIdx.x;
    if (lane >= 32) return;
    logits += size_t(blockIdx.x) * p.experts;
    ids += size_t(blockIdx.x) * p.active;
    weights += size_t(blockIdx.x) * p.active;
    float probs[8], scores[8];
    const unsigned rounds = (p.experts + 31) / 32;
    for (unsigned j = 0; j < rounds; ++j) {
        const unsigned e = j * 32 + lane;
        probs[j] = e < p.experts ? sigmoid(logits[e]) : 0.0f;
        scores[j] = e < p.experts ? probs[j] + (p.biased ? bias[e] : 0.0f) : negative_infinity;
    }
    float sum = 1e-20f;
    for (unsigned k = 0; k < p.active; ++k) {
        unsigned id = lane;
        float best = scores[0];
        for (unsigned j = 1; j < rounds; ++j) {
            if (scores[j] > best) { best = scores[j]; id = j * 32 + lane; }
        }
        for (unsigned step = 16; step; step >>= 1) {
            const float other = __shfl_xor(best, step, 32);
            const unsigned other_id = __shfl_xor(id, step, 32);
            if (other > best || (other == best && other_id < id)) { best = other; id = other_id; }
        }
        const unsigned j = id / 32;
        const unsigned winner = id & 31;
        const float probability = __shfl(probs[j], winner, 32);
        if (lane == winner) scores[j] = negative_infinity;
        if (lane == 0) {
            ids[k] = id;
            weights[k] = probability;
            sum += probability;
        }
    }
    if (lane == 0) {
        const float scale = (p.scale == 0 ? 1.0f : p.scale) / sum;
        for (unsigned k = 0; k < p.active; ++k) weights[k] *= scale;
    }
}

struct Situ { unsigned width; float beta, linear_beta; };
__device__ __forceinline__ float situ(const float* gate_up, size_t base, unsigned i, Situ p) {
    const float gate = gate_up[2 * base + i];
    const float up = gate_up[2 * base + p.width + i];
    return (p.beta * tanhf(gate / p.beta) * sigmoid(gate)) *
           (p.linear_beta * tanhf(up / p.linear_beta));
}

extern "C" __global__ void inkling_situ(const float* gate_up, float* out, Situ p) {
    const unsigned i = blockIdx.x * 64 + threadIdx.x;
    if (i >= p.width) return;
    const size_t base = size_t(blockIdx.y) * p.width;
    out[base + i] = situ(gate_up, base, i, p);
}

extern "C" __global__ void inkling_situ_q8(const float* gate_up, Q8Block* y, Situ p) {
    const unsigned chunk = blockIdx.x * 2 + threadIdx.x / 32;
    if (chunk >= p.width / 32) return;
    const unsigned i = blockIdx.x * 64 + threadIdx.x;
    const size_t base = size_t(blockIdx.y) * p.width;
    pack_q8(situ(gate_up, base, i, p), y + base / 32 + chunk);
}

struct Combine { unsigned hidden, active; };
__device__ __forceinline__ float combine_experts(const float* values, const float* weights, unsigned i, Combine p) {
    float sum = 0.0f;
    for (unsigned k = 0; k < p.active; ++k) sum = fmaf(values[k * p.hidden + i], weights[k], sum);
    return sum;
}

extern "C" __global__ void inkling_combine(const float* values, const float* weights, float* out, Combine p) {
    const unsigned i = blockIdx.x * 64 + threadIdx.x;
    if (i >= p.hidden) return;
    const size_t route = size_t(blockIdx.y) * p.active;
    out[size_t(blockIdx.y) * p.hidden + i] = combine_experts(values + route * p.hidden, weights + route, i, p);
}

struct CombineConv { Combine combine; unsigned taps, offset; float scale; };
extern "C" __global__ void inkling_combine_conv(
        const float* values, const float* weights, const float* kernel, float* history,
        const float* residual, float* out, const unsigned* step, CombineConv p) {
    const unsigned i = blockIdx.x * 64 + threadIdx.x;
    if (i >= p.combine.hidden) return;
    const float raw = combine_experts(values, weights, i, p.combine);
    const float conv = convolve_one(raw, kernel + i * p.taps, nullptr,
        history + size_t(p.offset + i) * (p.taps - 1), p.taps, step[0]);
    out[i] = conv * p.scale + residual[i];
}

struct Argmax { unsigned vocab, partials; float cap; };
extern "C" __global__ void inkling_argmax_partial(const float* logits, uint2* partial, Argmax p) {
    logits += size_t(blockIdx.y) * p.vocab;
    partial += size_t(blockIdx.y) * p.partials;
    float best = negative_infinity;
    unsigned id = 0;
    for (unsigned i = blockIdx.x * 64 + threadIdx.x; i < p.vocab; i += p.partials * 64) {
        const float value = p.cap > 0 ? p.cap * tanhf(logits[i] / p.cap) : logits[i];
        if (value > best) { best = value; id = i; }
    }
    __shared__ float scores[64];
    __shared__ unsigned ids[64];
    scores[threadIdx.x] = best;
    ids[threadIdx.x] = id;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned i = 1; i < 64; ++i) {
            if (scores[i] > best || (scores[i] == best && ids[i] < id)) { best = scores[i]; id = ids[i]; }
        }
        partial[blockIdx.x] = make_uint2(__float_as_uint(best), id);
    }
}

extern "C" __global__ void inkling_argmax(const uint2* partial, unsigned* out, Argmax p) {
    if (threadIdx.x != 0) return;
    partial += size_t(blockIdx.y) * p.partials;
    out += blockIdx.y;
    float best = negative_infinity;
    unsigned id = 0;
    for (unsigned i = 0; i < p.partials; ++i) {
        const float value = __uint_as_float(partial[i].x);
        const unsigned token = partial[i].y;
        if (value > best || (value == best && token < id)) { best = value; id = token; }
    }
    *out = id;
}

} // namespace inkling

// Share the head's weight reads without changing the scalar decoder's
// accumulation order between Q6_K superblocks.
#define ZINC_INKLING_VERIFY_HEAD(n) \
    extern "C" __global__ void inkling_verify_q6_##n( \
            const unsigned char* weights, const float* x, float* y, DmmvPush p) { \
        dmmv_q6k_btok_impl<n, true>(weights, x, y, p); \
    }
ZINC_INKLING_VERIFY_HEAD(2)
ZINC_INKLING_VERIFY_HEAD(3)
ZINC_INKLING_VERIFY_HEAD(4)
ZINC_INKLING_VERIFY_HEAD(5)
ZINC_INKLING_VERIFY_HEAD(6)
ZINC_INKLING_VERIFY_HEAD(7)
ZINC_INKLING_VERIFY_HEAD(8)
#undef ZINC_INKLING_VERIFY_HEAD

// dmmv_q6k_btok_impl for `Rows` weight rows per workgroup. With several token
// rows the single-row kernel spends its time re-reading the activations from
// cache for every weight row; here each lane loads its activation slice once
// per superblock and uses it for all `Rows` rows. Every (row, token) keeps the
// lane mapping, the per-lane order across superblocks, the products and sums
// inside a superblock and the block reduction of
// dmmv_q6k_btok_impl<B, ScalarOrder>, so the results are bit-identical to it.
//
// The sums inside a superblock are spelled out with fmaf. Built with -O3 for
// gfx1201, dmmv_q6k_btok_impl contracts every one of them the same way, for
// every token count and both orders: the second product is rounded on its
// own, then the first, third and fourth are fused onto it in that order.
// Written as plain expressions, the four-row layout let the compiler fuse the
// first product instead in some draft slots, which moved the draft's logits
// in the last bits; the explicit form leaves the compiler no such choice.
template<int B, int Rows, bool ScalarOrder>
__device__ __forceinline__ void inkling_q6_rows_impl(const unsigned char* a, const float* x, float* y, DmmvPush pc) {
    const unsigned first = blockIdx.x * Rows;
    const unsigned bpr = pc.K >> 8;
    const unsigned tid = threadIdx.x, itid = tid & 15u, ix = tid >> 4;
    const unsigned half_id = itid >> 3, local_id = itid & 7u, e_start = local_id * 4u, is = e_start >> 4;
    const unsigned xvib = (half_id * 128u + e_start) >> 2, ngrp = blockDim.x >> 4;
    const unsigned xo = pc.x_offset >> 2;
    const unsigned rows = min(unsigned(Rows), pc.M - first);
    float sum[Rows][B];
    #pragma unroll
    for (int r = 0; r < Rows; r++)
        #pragma unroll
        for (int t = 0; t < B; t++) sum[r][t] = 0.0f;
    for (unsigned bi = ix; bi < bpr; bi += ngrp) {
        float ds[Rows][4], q1[Rows][4], q2[Rows][4], q3[Rows][4], q4[Rows][4];
        #pragma unroll
        for (int r = 0; r < Rows; r++) {
            if (unsigned(r) >= rows) break;
            const unsigned char* bb = a + pc.a_offset + ((size_t)(first + r) * bpr + bi) * 210u;
            const float d = zinc_half_to_float((unsigned short)((unsigned)bb[208] | ((unsigned)bb[209] << 8)));
            const unsigned char* ql = bb + half_id * 64u;
            const unsigned char* qh = bb + 128u + half_id * 32u;
            const signed char* sc = (const signed char*)(bb + 192u + half_id * 8u);
            ds[r][0] = d * (float)sc[is]; ds[r][1] = d * (float)sc[is + 2];
            ds[r][2] = d * (float)sc[is + 4]; ds[r][3] = d * (float)sc[is + 6];
            #pragma unroll
            for (unsigned li = 0; li < 4u; li++) {
                const unsigned l = e_start + li, qllo = ql[l], qlhi = ql[l + 32u], qhv = qh[l];
                q1[r][li] = (float)((qllo & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32.0f;
                q2[r][li] = (float)((qlhi & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32.0f;
                q3[r][li] = (float)((qllo >> 4) | (((qhv >> 4) & 3u) << 4)) - 32.0f;
                q4[r][li] = (float)((qlhi >> 4) | (((qhv >> 6) & 3u) << 4)) - 32.0f;
            }
        }
        const unsigned xb = (bi * 256u) / 4u + xvib;
        #pragma unroll
        for (int t = 0; t < B; t++) {
            const float4* xv = (const float4*)(x + (unsigned)t * pc.K + xo);
            const float4 bx0 = xv[xb], bx32 = xv[xb + 8u], bx64 = xv[xb + 16u], bx96 = xv[xb + 24u];
            #pragma unroll
            for (int r = 0; r < Rows; r++) {
                if (unsigned(r) >= rows) break;
                float s = ScalarOrder ? sum[r][t] : 0.0f;
                #pragma unroll
                for (unsigned li = 0; li < 4u; li++) {
                    const float second = ds[r][1] * q2[r][li] * (&bx32.x)[li];
                    s += fmaf(ds[r][3] * q4[r][li], (&bx96.x)[li],
                              fmaf(ds[r][2] * q3[r][li], (&bx64.x)[li], fmaf(ds[r][0] * q1[r][li], (&bx0.x)[li], second)));
                }
                if constexpr (ScalarOrder) sum[r][t] = s;
                else sum[r][t] += s;
            }
        }
    }
    // zinc_block_reduce_sum for each (row, token), with one barrier for all.
    __shared__ float partial[Rows * B][2];
    const unsigned lane = tid & 31u, wave = tid >> 5, waves = (blockDim.x + 31u) >> 5;
    #pragma unroll
    for (int r = 0; r < Rows; r++)
        #pragma unroll
        for (int t = 0; t < B; t++) {
            const float v = zinc_warp_reduce_sum(sum[r][t]);
            if (lane == 0) partial[r * B + t][wave] = v;
        }
    __syncthreads();
    if (wave != 0) return;
    #pragma unroll
    for (int r = 0; r < Rows; r++) {
        if (unsigned(r) >= rows) break;
        #pragma unroll
        for (int t = 0; t < B; t++) {
            float v = lane < waves ? partial[r * B + t][lane] : 0.0f;
            v = zinc_warp_reduce_sum(v);
            if (lane == 0) {
                const unsigned yi = (pc.y_offset >> 2) + (unsigned)t * pc.M + first + r;
                if (pc.acc_mode != 0u) y[yi] += v; else y[yi] = v;
            }
        }
    }
}

// Verification head (inkling_verify_q6_N's order) for 2-8 rows and draft head
// (dmmv_q6k_btokN's order) for 1-7 rows: the draft head skips the anchor row.
// Four weight rows per 64-thread workgroup.
#define ZINC_INKLING_Q6_ROWS_VERIFY(n) \
    extern "C" __global__ void inkling_q6_rows_verify_##n( \
            const unsigned char* weights, const float* x, float* y, DmmvPush p) { \
        inkling_q6_rows_impl<n, 4, true>(weights, x, y, p); \
    }
#define ZINC_INKLING_Q6_ROWS_DRAFT(n) \
    extern "C" __global__ void inkling_q6_rows_draft_##n( \
            const unsigned char* weights, const float* x, float* y, DmmvPush p) { \
        inkling_q6_rows_impl<n, 4, false>(weights, x, y, p); \
    }
ZINC_INKLING_Q6_ROWS_VERIFY(2)
ZINC_INKLING_Q6_ROWS_VERIFY(3)
ZINC_INKLING_Q6_ROWS_VERIFY(4)
ZINC_INKLING_Q6_ROWS_VERIFY(5)
ZINC_INKLING_Q6_ROWS_VERIFY(6)
ZINC_INKLING_Q6_ROWS_VERIFY(7)
ZINC_INKLING_Q6_ROWS_VERIFY(8)
ZINC_INKLING_Q6_ROWS_DRAFT(1)
ZINC_INKLING_Q6_ROWS_DRAFT(2)
ZINC_INKLING_Q6_ROWS_DRAFT(3)
ZINC_INKLING_Q6_ROWS_DRAFT(4)
ZINC_INKLING_Q6_ROWS_DRAFT(5)
ZINC_INKLING_Q6_ROWS_DRAFT(6)
ZINC_INKLING_Q6_ROWS_DRAFT(7)
#undef ZINC_INKLING_Q6_ROWS_VERIFY
#undef ZINC_INKLING_Q6_ROWS_DRAFT
