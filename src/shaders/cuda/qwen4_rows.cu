// Qwen4's layers for a few rows at once: a speculative verify's, or the rows of
// a pass over request slots (ROCm; compiled in one module with kernels.cu).
//
// Such a pass runs each layer as a chain of short launches that need one
// another's results, and nearly all of it is weights to read: 93 MB for three
// rows of a recurrent layer that use 18 experts, 148 us of the R9700's memory. The
// plain kernels take 213 us, these 181. A plain one reads most of its weights when
// the results that it needs are ready, so the memory idles whenever one launch
// ends and the next begins.
//
// A wave here owns whole rows of a weight matrix. It reads all their weights into
// registers first and only then waits (zinc_chain_wait) for the launch that
// writes its input, which it multiplies for all B tokens. The host starts these
// launches early, so a launch's weights stream in while the ones before it still
// compute. Launched in order, a kernel gets a target that is already reached. Most
// count their blocks done in turn, which the launch after them waits for.
//
// Each kernel names the launches whose words it writes, bit for bit: it takes the
// same products and adds them in the same order, a tree's levels spread over
// other lanes (tools/validate_rocm_qwen4_rows.c compares them).
#if defined(ZINC_ROCM) && !defined(ZINC_INTEL)
namespace qwen4_rows {

// Bring the next KB kilobytes of this kernel's code into the instruction cache.
// The first instruction lets the scalar cache's prefetches through (MODE.SCALAR_PREFETCH_EN).
template<int KB> __device__ __forceinline__ void prefetch_code() {
    asm volatile("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 24, 1), 1");
#pragma unroll
    for (int k = 0; k < KB / 4; ++k) asm volatile("s_prefetch_inst_pc_rel %0, null, 31" :: "n"(k * 4096));
}
// zinc_chain_wait in a mixer or input projection of B rows.
template<int B> __device__ __forceinline__ void wait_for(unsigned* chain, unsigned target) {
    if (B == 3) prefetch_code<8>();
    zinc_chain_wait(chain, target);
}

// A compute unit works its loads off in order, whichever wave they are from. With
// every weight load of a wave issued at once, a wave whose input is ready waits
// for hundreds of others' weights before it gets it. So a wave has at most three
// loads of weights on the way when it issues the next few.
__device__ __forceinline__ void pace() { asm volatile("s_wait_loadcnt 3" ::: "memory"); }
// A barrier for shared memory alone: loads from the GPU's memory stay in flight.
__device__ __forceinline__ void shared_barrier() {
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait 0xffff" ::: "memory");
}
__device__ __forceinline__ float bf16_lo(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16_hi(unsigned u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float int8(unsigned u, unsigned k) { return (float)(signed char)((u >> (8u * k)) & 0xffu); }
// Four weights times four values, the second product first (dmmv_q8_0's order).
__device__ __forceinline__ float dot4(float a, float b, float c, float d, float4 v) {
    float p = __fmul_rn(b, v.y);
    p = __fmaf_rn(a, v.x, p);
    p = __fmaf_rn(c, v.z, p);
    return __fmaf_rn(d, v.w, p);
}
__device__ __forceinline__ float dot8(uint4 u, float4 a, float4 b) {
    float p = dot4(bf16_lo(u.x), bf16_hi(u.x), bf16_lo(u.y), bf16_hi(u.y), a);
    p = __fmaf_rn(bf16_lo(u.z), b.x, p);
    p = __fmaf_rn(bf16_hi(u.z), b.y, p);
    p = __fmaf_rn(bf16_lo(u.w), b.z, p);
    return __fmaf_rn(bf16_hi(u.w), b.w, p);
}
template<int C> __device__ __forceinline__ void clear(float (&v)[C]) {
#pragma unroll
    for (int i = 0; i < C; ++i) v[i] = 0.0f;
}

// ---- A mixer: the block combine and norm, the down projection, the up mix ---------
// The words of qwen4_hc_norm_down_up_tok<B>_* in one launch whose blocks all fit
// on the GPU at once. They take their roles in the order in which they start:
//   4 B     combine and norm: a stream of a token each
//   32      down projection: eight of its 256 rows each
//   64      up mix: 32 of the 2048 outputs each
// The combine waits for `x_target`, the launch that wrote the block output, with
// the streams already read, for which it waits for `streams_target`, the mixer
// before this one. The down projection waits for the norms, the up mix for the
// down projection. The first norm block goes on to the projection's rows
// 256..259, the inject values, which only the next mixer reads, so it counts
// itself done a second time with the up mix, never in a down block's place.
// n = 2048, four streams, K = 8192, rank 256.
struct MixerPush { Qwen4NormDownUpPush p; unsigned x_target, streams_target; };
enum { kDownRows = 8, kDownBlocks = 256 / kDownRows, kUpColumns = 4 };

// zinc_hc_combine_norm_1024_t for stream s of token t, without its F16 copy, which
// no launch of these passes reads. The combined values stay in registers for the
// second pass.
template<int B> __device__ __forceinline__ void combine_norm(float* res, const float* out, const float* lo, const float* w, float* xn, const Qwen4HcPush& pc,
                                             unsigned s, unsigned t, unsigned* chain, unsigned streams_target, unsigned x_target) {
    __shared__ float shs[32];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    const size_t base = (size_t)t * 8192u + (size_t)s * 2048u + threadIdx.x;
    const float* wr = w + (size_t)s * 2048u + threadIdx.x;
    const float* o = out + (size_t)t * 2048u + threadIdx.x;
    float wv[8], rv[8], ov[8], ss[4];
    wait_for<B>(chain, streams_target);
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) { rv[j] = res[base + 256u * j]; wv[j] = wr[256u * j]; }
    const float inj = lo[(size_t)t * pc.stride + 256u + s];
    wait_for<B>(chain, x_target);
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) ov[j] = o[256u * j];
    const float scale = (1.0f / (1.0f + expf(-inj))) * 2.0f;
#pragma unroll
    for (unsigned v = 0; v < 4u; ++v) {
        ss[v] = 0.0f;
#pragma unroll
        for (unsigned e = v; e < 8u; e += 4u) {
            rv[e] = __fmaf_rn(ov[e], scale, rv[e]);
            ss[v] = __fmaf_rn(rv[e], rv[e], ss[v]);
        }
    }
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) res[base + 256u * j] = rv[j];
    zinc_warp_sums<4>(ss, lane);
    if ((lane & zinc_warp_sums_copies<4>()) == 0u) shs[wid + 8u * zinc_warp_sums_base<4>(lane)] = ss[0];
    shared_barrier();
    const float rinv = rsqrtf(zinc_warp_reduce_sum_full(shs[lane]) / 2048.0f + pc.eps);
#pragma unroll
    for (unsigned j = 0; j < 8u; ++j) xn[base + 256u * j] = (rv[j] * rinv) * wv[j];
}

// The last step of a down block: `part` has eight partial sums of each result, a
// wave's each, `rows` rows of P tokens after one another.
template<int B, int C, bool Q8>
__device__ __forceinline__ void down_store(const float (&part)[8][C], float* lo, unsigned M, unsigned row0, bool inject) {
    constexpr int P = zinc_btok_pad<B>();
    const unsigned i = threadIdx.x, row = row0 + i / P, t = i % P;
    if (i >= (unsigned)C || t >= (unsigned)B || row >= M) return;
    float z[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) z[k] = part[k][i];
    float y;
    if constexpr (Q8) { // wave = 4 (half of the row) + the low two bits of the plain kernel's lane
        const float a = (z[0] + z[2]) + (z[1] + z[3]), b = (z[4] + z[6]) + (z[5] + z[7]);
        y = (a + 0.0f) + (b + 0.0f);
    } else { // wave = the plain kernel's
#pragma unroll
        for (int k = 0; k < 8; ++k) z[k] = z[k] + 0.0f;
        y = ((z[0] + z[4]) + (z[2] + z[6])) + ((z[1] + z[5]) + (z[3] + z[7]));
    }
    lo[(size_t)t * M + row] = inject ? y * 0.25f : y;
}
// Q8_0 (dmmv_q8_0_btok<B>_tr at 64 threads): eight lanes a pair of rows. Weight
// block v of a row starts at byte 34 v, so a wave takes blocks of one parity and
// reads them as words.
template<int B>
__device__ __forceinline__ void down_q8(const unsigned char* wd, const float* xn, float* lo, unsigned M, unsigned q, bool inject,
                                        unsigned* chain, unsigned target) {
    constexpr int P = zinc_btok_pad<B>(), C = 2 * P;
    __shared__ float part[8][4 * C];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, g = lane >> 3, row0 = q * 8u;
    const unsigned v = (wid >> 2) * 32u + (wid & 3u) + 4u * (lane & 7u);
    const bool odd = (wid & 1u) != 0u;
    unsigned w[2][4][9];
#pragma unroll
    for (unsigned r = 0; r < 2u; ++r) {
        const unsigned row = row0 + g * 2u + r;
        const unsigned* p = (const unsigned*)(wd + (size_t)(row < M ? row : 0u) * (256u * 34u)) + ((17u * v) >> 1);
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
#pragma unroll
            for (unsigned i = 0; i < 9u; ++i) w[r][s][i] = p[s * 544u + i];
            pace();
        }
    }
    wait_for<B>(chain, target);
    const float4* x4 = (const float4*)xn + 8u * v;
    float sum[C];
    clear(sum);
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
        float4 x[B][8];
#pragma unroll
        for (int t = 0; t < B; ++t)
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) x[t][j] = x4[(unsigned)t * 2048u + s * 512u + j];
        zinc_res_sched_fence();
#pragma unroll
        for (unsigned r = 0; r < 2u; ++r) {
            const unsigned* ws = w[r][s];
            const float d = zinc_half_to_float((unsigned short)(odd ? (ws[0] >> 16) : (ws[0] & 0xffffu)));
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                const unsigned u = odd ? ws[j + 1u] : __builtin_amdgcn_alignbit(ws[j + 1u], ws[j], 16u);
                const float f0 = int8(u, 0u), f1 = int8(u, 1u), f2 = int8(u, 2u), f3 = (float)((int)u >> 24);
#pragma unroll
                for (int t = 0; t < B; ++t) sum[r * P + t] = __fmaf_rn(dot4(f0, f1, f2, f3, x[t][j]), d, sum[r * P + t]);
            }
        }
        zinc_res_sched_fence();
    }
    zinc_warp_sums<C, 4u>(sum, lane);
    if ((lane & zinc_warp_sums_copies<C, 4u>()) == 0u) {
        const unsigned base = g * C + zinc_warp_sums_base<C, 4u>(lane);
#pragma unroll
        for (int f = 0; f < zinc_warp_sums_left<C, 4u>(); ++f) part[wid][base + (unsigned)f] = sum[f];
    }
    __syncthreads();
    down_store<B, 4 * C, true>(part, lo, M, row0, inject);
}
// BF16 (dmmv_bf16_btok<B>_tr at 256 threads): a thread has its share of all eight
// rows of the block.
template<int B>
__device__ __forceinline__ void down_bf16(const unsigned short* wd, const float* xn, float* lo, unsigned M, unsigned q, bool inject,
                                          unsigned* chain, unsigned target) {
    constexpr int P = zinc_btok_pad<B>(), R = kDownRows, C = R * P;
    __shared__ float part[8][C];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, row0 = q * (unsigned)R;
    uint4 w[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const unsigned row = row0 + (unsigned)r;
        const uint4* p = (const uint4*)(wd + (size_t)(row < M ? row : 0u) * 8192u) + threadIdx.x;
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) w[r][s] = p[256u * s];
        pace();
    }
    wait_for<B>(chain, target);
    const float4* x4 = (const float4*)xn + 2u * threadIdx.x;
    float sum[C];
    clear(sum);
    float4 x[4][B][2]; // the step in use, and the next one on its way
    const auto fetch = [&](unsigned s) {
#pragma unroll
        for (int t = 0; t < B; ++t) { x[s][t][0] = x4[(unsigned)t * 2048u + s * 512u]; x[s][t][1] = x4[(unsigned)t * 2048u + s * 512u + 1u]; }
        zinc_res_sched_fence();
    };
    fetch(0u);
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int t = 0; t < B; ++t) sum[r * P + t] = sum[r * P + t] + dot8(w[r][s], x[s][t][0], x[s][t][1]);
            if (r == R / 2 - 1 || r == R - 1) zinc_res_sched_fence();
        }
        if (s < 3u) fetch(s + 1u);
    }
    zinc_warp_sums_store<C>(sum, part[wid], lane);
    __syncthreads();
    down_store<B, C, false>(part, lo, M, row0, inject);
}

// qwen4_hc_up_mix_tok<B>_tr, kUpColumns outputs a wave: a gate for each stream
// from the low rank values, then the gated sum of the four streams.
template<int B, bool BF16>
__device__ __forceinline__ void up_mix(const unsigned char* w, const float* lo, const float* xn, float* mixed, float* acc,
                                       unsigned* chain, unsigned stride, unsigned q, unsigned target) {
    constexpr int P = zinc_btok_pad<B>(), CPW = kUpColumns, C = CPW * P, F = zinc_warp_sums_left<C>();
    __shared__ float act[B][256];
    const unsigned lane = threadIdx.x & 31u, i0 = (q * 8u + (threadIdx.x >> 5)) * (unsigned)CPW, k0 = lane * 8u;
    uint4 wb[CPW][4];
    uint2 wq[CPW][4];
    unsigned short wh[CPW][4];
#pragma unroll
    for (int c = 0; c < CPW; ++c) {
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) {
            const size_t row = (size_t)s * 2048u + i0 + (unsigned)c;
            if constexpr (BF16) wb[c][s] = *(const uint4*)(w + row * 512u + k0 * 2u);
            else {
                const unsigned char* blk = w + row * (8u * 34u) + (k0 >> 5) * 34u;
                wh[c][s] = *(const unsigned short*)blk;
                __builtin_memcpy(&wq[c][s], blk + 2u + (k0 & 31u), 8);
            }
        }
        pace();
    }
    wait_for<B>(chain, target);
    const unsigned base = zinc_warp_sums_base<C>(lane);
    float xv[F][4], la[B], a[B][8], sum[F];
#pragma unroll
    for (int t = 0; t < B; ++t) la[t] = lo[(size_t)t * stride + threadIdx.x];
#pragma unroll
    for (int f = 0; f < F; ++f) { // this lane's results: output idx / P of token idx % P
        const unsigned idx = base + (unsigned)f, t = idx % P < (unsigned)B ? idx % P : 0u;
#pragma unroll
        for (unsigned s = 0; s < 4u; ++s) xv[f][s] = xn[(size_t)t * 8192u + s * 2048u + i0 + idx / P];
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float z = la[t] * 0.25f;
        act[t][threadIdx.x] = z / (1.0f + expf(-z));
    }
    shared_barrier();
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (unsigned k = 0; k < 8u; ++k) a[t][k] = act[t][k0 + k];
    clear(sum);
#pragma unroll
    for (unsigned s = 0; s < 4u; ++s) {
        float dots[C];
        clear(dots);
#pragma unroll
        for (int c = 0; c < CPW; ++c) {
            if constexpr (BF16) {
                const unsigned u[4] = {wb[c][s].x, wb[c][s].y, wb[c][s].z, wb[c][s].w};
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    float dot = 0.0f;
#pragma unroll
                    for (unsigned k = 0; k < 4u; ++k) dot = dot + __fmaf_rn(bf16_lo(u[k]), a[t][2u * k], __fmul_rn(bf16_hi(u[k]), a[t][2u * k + 1u]));
                    dots[c * P + t] = dot;
                }
            } else {
                const float d = zinc_half_to_float(wh[c][s]);
                float qv[8];
#pragma unroll
                for (unsigned k = 0; k < 8u; ++k) qv[k] = int8(k < 4u ? wq[c][s].x : wq[c][s].y, k & 3u);
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    float dot = 0.0f;
#pragma unroll
                    for (unsigned k = 0; k < 8u; ++k) dot = __fmaf_rn(qv[k], a[t][k], dot);
                    dots[c * P + t] = __fmul_rn(dot, d);
                }
            }
        }
        zinc_warp_sums<C>(dots, lane);
#pragma unroll
        for (int f = 0; f < F; ++f) sum[f] = __fmaf_rn(xv[f][s], 1.0f / (1.0f + expf(-dots[f])), sum[f]);
        zinc_res_sched_fence();
    }
    if ((lane & zinc_warp_sums_copies<C>()) != 0u) return;
#pragma unroll
    for (int f = 0; f < F; ++f) {
        const unsigned idx = base + (unsigned)f, t = idx % P;
        if (t >= (unsigned)B) continue;
        const size_t at = (size_t)t * 2048u + i0 + idx / P;
        mixed[at] = sum[f] * 0.25f;
        acc[at] = 0.0f;
    }
}

// grid = 4 B + p_blocks + 64, block = 256; 4 B + p_blocks + 65 counts. Tickets come
// from chain[32], or from chain[48] with bit 1 of `signal`: a launch still waiting
// may not have drawn all of its own when the next mixer's blocks start.
template<int B, bool Q8>
__device__ __forceinline__ void mixer(float* res, const float* hid, float* lo, const float* wn, float* xn, const unsigned char* wd,
                                      const unsigned char* wu, float* mixed, float* acc, unsigned* chain, const MixerPush& px) {
    const Qwen4NormDownUpPush& pc = px.p;
    const unsigned r = zinc_chain_ticket((pc.signal & 2u) != 0u ? chain + 16 : chain, pc.ticket_base);
    const bool norm = r < 4u * (unsigned)B;
    unsigned q = r - 4u * (unsigned)B;
    if (norm) {
        combine_norm<B>(res, hid, lo, wn, xn, pc.c, r & 3u, r >> 2, chain, px.streams_target, px.x_target);
        zinc_chain_signal(chain);
        if (r != 0u) return;
        q = kDownBlocks;
    }
    if (norm || q < pc.p_blocks) {
        if constexpr (Q8) down_q8<B>(wd, xn, lo, pc.d.M, q, norm, chain, pc.norm_target);
        else down_bf16<B>((const unsigned short*)wd, xn, lo, pc.d.M, q, norm, chain, pc.norm_target);
        if (norm) wait_for<B>(chain, pc.done_target);
    } else {
        up_mix<B, !Q8>(wu, lo, xn, mixed, acc, chain, pc.u.stride, q - pc.p_blocks, pc.done_target);
    }
    zinc_chain_signal(chain);
}

// ---- A block's input projections -------------------------------------------------------
// dmmv_multi4_btok<B>_tr's words, K = 2048: up to four matrices over one input,
// Q8_0 (type 0) or BF16 (type 1). A block has 8 R rows of a Q8_0 matrix or 16 of a
// BF16 one, a multiple of which each has, and reads x once for its eight waves.
// grid = the blocks of all four, block = 256. Counts itself done if `flags` say so.
//
// Value 4 j of block b of x is at [j][b], in rows of 66: neither the store (lanes
// one after another in x) nor the load (a block a lane) meets itself in a bank.
template<int B>
__device__ __forceinline__ void stage_blocks(float4 (*xs)[8][66], const float* x) {
    float4 v[B][2];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (unsigned k = 0; k < 2u; ++k) v[t][k] = ((const float4*)x)[(unsigned)t * 512u + 256u * k + threadIdx.x];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (unsigned k = 0; k < 2u; ++k) xs[t][threadIdx.x & 7u][32u * k + (threadIdx.x >> 3)] = v[t][k];
    shared_barrier();
}
// The two halves of a row, of which each has its own tree, added and handed out.
template<int B, int C, typename Put>
__device__ __forceinline__ void two_halves(float (&sum)[2][C], Put put) {
    constexpr int P = zinc_btok_pad<B>();
    const unsigned lane = threadIdx.x & 31u;
    zinc_warp_sums<C>(sum[0], lane);
    zinc_warp_sums<C>(sum[1], lane);
    if ((lane & zinc_warp_sums_copies<C>()) != 0u) return;
    const unsigned base = zinc_warp_sums_base<C>(lane);
#pragma unroll
    for (int f = 0; f < zinc_warp_sums_left<C>(); ++f) {
        const unsigned i = base + (unsigned)f;
        if (i % P < (unsigned)B) put(i / P, i % P, sum[0][f] + sum[1][f]);
    }
}
template<int B, int R>
__device__ __forceinline__ void projections(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3,
                                            const float* x, float* y0, float* y1, float* y2, float* y3, unsigned* chain, const DmmvMultiPPush& pc) {
    constexpr int P = zinc_btok_pad<B>();
    __shared__ __align__(16) float4 xs[B][8][66];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    unsigned m = 0u, q0 = blockIdx.x; // the block's matrix, and its number in it
#pragma unroll
    for (unsigned i = 0; i < 3u; ++i) {
        const unsigned blocks = pc.p.rows[i] / (pc.p.types[i] == 0u ? 8u * (unsigned)R : 16u);
        if (m == i && q0 >= blocks) { q0 -= blocks; ++m; }
    }
    const unsigned char* w = m == 0u ? w0 : m == 1u ? w1 : m == 2u ? w2 : w3;
    float* y = m == 0u ? y0 : m == 1u ? y1 : m == 2u ? y2 : y3;
    const unsigned M = pc.p.rows[m];
    if (pc.p.types[m] == 0u) {
        constexpr int C = R * P;
        const unsigned row0 = (q0 * 8u + wid) * (unsigned)R;
        uint4 q[2][R][2];
        unsigned short dh[2][R];
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h)
#pragma unroll
            for (unsigned r = 0; r < (unsigned)R; ++r) {
                const unsigned char* blk = w + (size_t)(row0 + r) * 2176u + (lane + 32u * h) * 34u;
                dh[h][r] = *(const unsigned short*)blk;
                __builtin_memcpy(&q[h][r][0], blk + 2, 16);
                __builtin_memcpy(&q[h][r][1], blk + 18, 16);
                pace();
            }
        wait_for<B>(chain, pc.target);
        stage_blocks<B>(xs, x);
        float sum[2][C];
        clear(sum[0]);
        clear(sum[1]);
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h) {
            float d[R];
#pragma unroll
            for (int r = 0; r < R; ++r) d[r] = zinc_half_to_float(dh[h][r]);
#pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                float4 xx[B];
#pragma unroll
                for (int t = 0; t < B; ++t) xx[t] = xs[t][j][lane + 32u * h];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint4 u4 = q[h][r][j >> 2];
                    const unsigned u = (j & 3u) == 0u ? u4.x : (j & 3u) == 1u ? u4.y : (j & 3u) == 2u ? u4.z : u4.w;
                    const float f0 = int8(u, 0u), f1 = int8(u, 1u), f2 = int8(u, 2u), f3 = (float)((int)u >> 24);
#pragma unroll
                    for (int t = 0; t < B; ++t) sum[h][r * P + t] = __fmaf_rn(d[r], dot4(f0, f1, f2, f3, xx[t]), sum[h][r * P + t]);
                }
                if ((j & 1u) == 1u) zinc_res_sched_fence();
            }
        }
        two_halves<B, C>(sum, [&](unsigned r, unsigned t, float v) { y[(size_t)t * M + row0 + r] = v; });
    } else {
        constexpr int C = 2 * P; // two rows a wave
        const unsigned row0 = q0 * 16u + wid * 2u;
        uint4 q[2][2][4];
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h)
#pragma unroll
            for (unsigned r = 0; r < 2u; ++r) {
#pragma unroll
                for (unsigned c = 0; c < 4u; ++c) q[h][r][c] = ((const uint4*)w)[(size_t)(row0 + r) * 256u + lane + 32u * h + 64u * c];
                pace();
            }
        wait_for<B>(chain, pc.target);
        stage_blocks<B>(xs, x);
        float sum[2][C];
        clear(sum[0]);
        clear(sum[1]);
#pragma unroll
        for (unsigned h = 0; h < 2u; ++h)
#pragma unroll
            for (unsigned c = 0; c < 4u; ++c) {
                const unsigned b = (lane >> 2) + 8u * h + 16u * c, j = 2u * (lane & 3u);
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float4 x0 = xs[t][j][b], x1 = xs[t][j + 1u][b];
#pragma unroll
                    for (int r = 0; r < 2; ++r) sum[h][r * P + t] = sum[h][r * P + t] + dot8(q[h][r][c], x0, x1);
                }
            }
        two_halves<B, C>(sum, [&](unsigned r, unsigned t, float v) { y[(size_t)t * M + row0 + r] = v; });
    }
    if ((pc.flags & ZINC_CHAIN_SIGNAL) != 0u) zinc_chain_signal(chain);
}

// ---- The recurrent block's output projection --------------------------------------------
// dmmv_q8_0_btok<B>_ph_chain's words: M rows of K = 4096. There lane l adds up
// blocks l and l + 64 of a row, then l + 32 and l + 96, and adds the two trees'
// sums. Here wave w has the blocks 4 m + w % 4 of half w / 4, eight lanes a group
// of R rows. grid = M / (4 R), block = 256.
template<int B, int R>
__device__ __forceinline__ void out_projection(const unsigned char* a, const float* x, float* y, unsigned* chain, const DmmvPush& pc, unsigned target) {
    constexpr int P = zinc_btok_pad<B>(), C = R * P;
    __shared__ float part[8][4 * C];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, g = lane >> 3, row0 = blockIdx.x * 4u * (unsigned)R;
    const unsigned b0 = (wid >> 2) * 32u + (wid & 3u) + 4u * (lane & 7u);
    const bool odd = (wid & 1u) != 0u;
    unsigned w[2][R][9];
#pragma unroll
    for (unsigned c = 0; c < 2u; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned* p = (const unsigned*)(a + (size_t)(row0 + g * R + (unsigned)r) * (128u * 34u)) + ((17u * b0) >> 1) + c * 544u;
#pragma unroll
            for (unsigned i = 0; i < 9u; ++i) w[c][r][i] = p[i];
            pace();
        }
    zinc_chain_wait(chain, target);
    const float4* x4 = (const float4*)x + 8u * b0;
    float sum[C];
    clear(sum);
    float4 xx[2][B][2]; // eight values a token: those in use, and the next ones on their way
    const auto fetch = [&](unsigned k) {
#pragma unroll
        for (int t = 0; t < B; ++t) {
            xx[k & 1u][t][0] = x4[(unsigned)t * 1024u + (k >> 2) * 512u + 2u * (k & 3u)];
            xx[k & 1u][t][1] = x4[(unsigned)t * 1024u + (k >> 2) * 512u + 2u * (k & 3u) + 1u];
        }
        zinc_res_sched_fence();
    };
    fetch(0u);
    fetch(1u);
#pragma unroll
    for (unsigned k = 0; k < 8u; ++k) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned* ws = w[k >> 2][r];
            const float d = zinc_half_to_float((unsigned short)(odd ? (ws[0] >> 16) : (ws[0] & 0xffffu)));
#pragma unroll
            for (unsigned i = 0; i < 2u; ++i) {
                const unsigned j = 2u * (k & 3u) + i, u = odd ? ws[j + 1u] : __builtin_amdgcn_alignbit(ws[j + 1u], ws[j], 16u);
                const float f0 = int8(u, 0u), f1 = int8(u, 1u), f2 = int8(u, 2u), f3 = (float)((int)u >> 24);
#pragma unroll
                for (int t = 0; t < B; ++t) sum[r * P + t] = __fmaf_rn(d, dot4(f0, f1, f2, f3, xx[k & 1u][t][i]), sum[r * P + t]);
            }
            if (r == R / 2 - 1) zinc_res_sched_fence();
        }
        zinc_res_sched_fence();
        if (k < 6u) fetch(k + 2u);
    }
    zinc_warp_sums<C, 4u>(sum, lane);
    if ((lane & zinc_warp_sums_copies<C, 4u>()) == 0u) {
        const unsigned base = g * C + zinc_warp_sums_base<C, 4u>(lane);
#pragma unroll
        for (int f = 0; f < zinc_warp_sums_left<C, 4u>(); ++f) part[wid][base + (unsigned)f] = sum[f];
    }
    __syncthreads();
    const unsigned i = threadIdx.x;
    if (i < 4u * C && i % P < (unsigned)B) {
        float p[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) p[k] = part[k][i];
        const float v = ((p[0] + p[2]) + (p[1] + p[3])) + ((p[4] + p[6]) + (p[5] + p[7]));
        float* o = y + (i % P) * pc.M + row0 + i / P;
        if (pc.acc_mode != 0u) *o += v; else *o = v;
    }
    zinc_chain_signal(chain);
}

// ---- The router ------------------------------------------------------------------------
// moe_router_topk_bf16's logits, routing and expert table. There a block has four
// experts for one token. Here a wave has R experts for all of them, and the last
// block to finish picks every token's top eight, a wave each, and groups them by
// expert. K = 2048, 256 experts, 8 used, group_t = B. grid = 32 / R, block = 256.
template<int B, int R>
__device__ __forceinline__ void router(const unsigned short* w, const float* x, float* logits, unsigned* out, unsigned* counter,
                                       unsigned* group, unsigned* chain, unsigned target) {
    constexpr int P = zinc_btok_pad<B>(), C = R * P;
    constexpr unsigned K = 2048u, E = 256u, NU = 8u, NB = E / (8u * (unsigned)R), NP = (unsigned)B * NU;
    __shared__ __align__(16) float4 xs[B][512];
    __shared__ unsigned last;
    __shared__ unsigned ids[32];
    const unsigned lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, e0 = (blockIdx.x * 8u + wid) * (unsigned)R;
    uint2 q[R][16];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (unsigned i = 0; i < 16u; ++i) {
            q[r][i] = *(const uint2*)(w + (size_t)(e0 + (unsigned)r) * K + lane * 4u + 128u * i);
            if ((i & 7u) == 7u) pace();
        }
    zinc_chain_wait(chain, target);
    {
        float4 v[B][2];
#pragma unroll
        for (int t = 0; t < B; ++t)
#pragma unroll
            for (unsigned k = 0; k < 2u; ++k) v[t][k] = ((const float4*)x)[(unsigned)t * 512u + 256u * k + threadIdx.x];
#pragma unroll
        for (int t = 0; t < B; ++t)
#pragma unroll
            for (unsigned k = 0; k < 2u; ++k) xs[t][256u * k + threadIdx.x] = v[t][k];
        shared_barrier();
    }
    float sum[C];
    clear(sum);
#pragma unroll
    for (unsigned i = 0; i < 16u; ++i) {
        float4 xx[B];
#pragma unroll
        for (int t = 0; t < B; ++t) xx[t] = xs[t][lane + 32u * i];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 u = q[r][i];
#pragma unroll
            for (int t = 0; t < B; ++t) sum[r * P + t] = sum[r * P + t] + dot4(bf16_lo(u.x), bf16_hi(u.x), bf16_lo(u.y), bf16_hi(u.y), xx[t]);
        }
        if ((i & 1u) == 1u) zinc_res_sched_fence();
    }
    zinc_warp_sums<C>(sum, lane);
    if ((lane & zinc_warp_sums_copies<C>()) == 0u) {
        const unsigned base = zinc_warp_sums_base<C>(lane);
#pragma unroll
        for (int f = 0; f < zinc_warp_sums_left<C>(); ++f) {
            const unsigned i = base + (unsigned)f, t = i % P;
            if (t < (unsigned)B) logits[t * E + e0 + i / P] = sum[f];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        last = atomicAdd(counter, 1u) == NB - 1u;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    if (last == 0u) return;
    if (wid < (unsigned)B) {
        const float* lg = logits + wid * E;
        unsigned* o = out + wid * 2u * NU;
        unsigned long long s[8];
#pragma unroll
        for (unsigned j = 0; j < 8u; ++j) { const unsigned e = lane + 32u * j; s[j] = zinc_topk_key(lg[e], e); }
        zinc_top8_sort(s);
        unsigned long long mine = s[0];
#pragma unroll
        for (unsigned j = 1; j < 8u; ++j)
            if (lane == j) mine = s[j];
        const float picked = lane < NU ? zinc_topk_key_value(mine) : __int_as_float(0xff800000);
        if (lane < NU) { o[lane] = ~(unsigned)mine; ids[wid * NU + lane] = ~(unsigned)mine; }
        // zinc_softmax_topk_wave's softmax
        const float maxl = zinc_shfl_uniform(picked, 0u);
        float wt = lane < NU ? expf(picked - maxl) : 0.0f;
        float wsum = wt;
#pragma unroll
        for (int b = 16; b > 0; b >>= 1) wsum += zinc_shfl_xor(wsum, b);
        const float inv = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
        if (lane < NU) o[NU + lane] = __float_as_uint(wt * inv);
    }
    if (threadIdx.x == 0u) *counter = 0u;
    __syncthreads(); // behind the stores to `out` too: the other waves end here
    if (wid != 0u) return;
    // Lane p has pair p, slot p % 8 of token p / 8: the pairs with its expert in
    // order, whether it is their first, and how many experts have a smaller id.
    uint4 a[8];
#pragma unroll
    for (unsigned j = 0; j < (NP + 3u) / 4u; ++j) a[j] = ((const uint4*)ids)[j];
    const auto at = [&](unsigned p) -> unsigned { const uint4 u = a[p >> 2]; return (p & 3u) == 0u ? u.x : (p & 3u) == 1u ? u.y : (p & 3u) == 2u ? u.z : u.w; };
    const unsigned id = lane < NP ? ids[lane] : 0xffffffffu;
    unsigned n = 0u, before = 0u;
    unsigned long long list = 0ull;
#pragma unroll
    for (unsigned p = 0; p < NP; ++p) {
        const bool eq = at(p) == id;
        if (eq) { list |= (unsigned long long)p << (8u * n); ++n; }
        if (p < lane) before |= eq ? 1u : 0u;
    }
    const unsigned firsts = (unsigned)__ballot(lane < NP && before == 0u);
    unsigned rank = 0u;
#pragma unroll
    for (unsigned p = 0; p < NP; ++p) rank += ((firsts >> p) & 1u) & (at(p) < id ? 1u : 0u);
    if (lane < NP && before == 0u) *(uint4*)(group + 4u + 4u * rank) = make_uint4(id, n, (unsigned)list, (unsigned)(list >> 32));
    if (lane == 0u) group[0] = __popc(firsts);
    zinc_chain_signal(chain); // no other block counts
}

// ---- The experts' down projection ---------------------------------------------------
// dmmv_q4k_experts_down_grouped_v2's words. There a wave has one row and reads a
// pair's activations when it gets to the pair (an expert and a token that uses
// it). Here it has R rows, and always the next two pairs on their way. The list of
// pairs is laid out in shared memory first, while the shared expert runs, which
// every layer needs. K = 512, 8 experts used, T = B. grid = M / (8 R), block = 256.
//
// EARLY: beside the expert cache, launched while gate/up runs (dmmv_q4k_experts_gu_grouped_v2_wait),
// whose blocks it waits for, and perhaps the copies too. The table has the experts that
// were on the card first, and the wave that gets to another one waits for its slice.
struct DownWaitPush { ExpertsGroupPush p; unsigned target, copiers; };
template<int B, int R, bool EARLY = false>
__device__ __forceinline__ void experts_down(const unsigned* a_down, const float* act, float* y, const unsigned* routing, const unsigned char* sh_down,
                                             const float* gate_scalar, const unsigned* group, unsigned* chain, const ExpertsGroupPush& pc,
                                             const unsigned* plan = nullptr, unsigned target = 0u, unsigned copiers = 0u) {
    constexpr unsigned NU = 8u, NP = (unsigned)B * NU, K = 512u;
    constexpr int P = zinc_btok_pad<B>();
    __shared__ float dots[8 * R][NP + B];
    __shared__ unsigned ents[NP][4], plist[NP];
    const unsigned me = threadIdx.x, lane = me & 31u, wid = me >> 5, row0 = (blockIdx.x * 8u + wid) * (unsigned)R;
    const unsigned stride = (NU + 1u) * K, sub = (lane & 3u) * 8u;
    // The shared expert's weights and activations.
    unsigned short sd[R][2];
    uint2 sq[R][2];
    float4 sx[B][4];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (unsigned b = 0; b < 2u; ++b) {
            const unsigned char* blk = sh_down + (size_t)(row0 + (unsigned)r) * (16u * 34u) + ((lane >> 2) + 8u * b) * 34u;
            sd[r][b] = *(const unsigned short*)blk;
            __builtin_memcpy(&sq[r][b], blk + 2u + sub, 8);
        }
    if (EARLY) {
        prefetch_code<8>();
        zinc_chain_wait(chain, target);
        a_down = zinc_after_wait(a_down); act = zinc_after_wait(act); routing = zinc_after_wait(routing);
        gate_scalar = zinc_after_wait(gate_scalar); group = zinc_after_wait(group);
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float* xs = act + (unsigned)t * stride + NU * K + (lane >> 2) * 32u + sub;
        sx[t][0] = *(const float4*)xs; sx[t][1] = *(const float4*)(xs + 4);
        sx[t][2] = *(const float4*)(xs + 256); sx[t][3] = *(const float4*)(xs + 260);
    }
    // The pairs in the order of their experts: expert (or its slot in the expert
    // cache) | pair << 16. EARLY: and 1 + its place in the plan << 24 for one on its way.
    if (me < NP) {
        uint4 e = make_uint4(0u, 0u, 0u, 0u);
        if (me < group[0]) e = ((const uint4*)(group + 4))[me];
        if (EARLY && me < group[0] && me >= group[2]) e.x |= (me - group[2] + 1u) << 24;
        ents[me][0] = e.x; ents[me][1] = e.y; ents[me][2] = e.z; ents[me][3] = e.w;
    }
    shared_barrier();
    if (me < NP) {
        unsigned start = 0u;
#pragma unroll
        for (unsigned v = 0; v < NP - 1u; ++v) { const unsigned c = ents[v][1]; start += v < me ? c : 0u; }
        const unsigned id = ents[me][0], n = ents[me][1], pz = ents[me][2];
        const unsigned pw = ents[me][3];
#pragma unroll
        for (unsigned m = 0; m < (unsigned)B; ++m)
            if (m < n) plist[start + m] = id | (((m < 4u ? pz >> (8u * m) : pw >> (8u * (m - 4u))) & 255u) << 16);
    }
    shared_barrier();
    const unsigned itid = lane & 15u, half = lane >> 4;
    const unsigned il = itid >> 2, ir = itid & 3u, v_im = il >> 1, v_in = il & 1u;
    const unsigned l0 = 4u * (2u * ir + v_in), q_off = 32u * v_im + l0, y_loc = 64u * v_im + l0, shift = v_im * 16u;
    const ZincQ4kScaleLane sc = zinc_q4k_scale_lane(lane);
    const char* const wbase = (const char*)a_down + (size_t)(row0 * 2u + half) * 144u;
    const float* const xbase = act + half * 256u + y_loc;
    struct Slot { uint4 h[R]; unsigned q0[R], q1[R]; float4 x[4]; unsigned pair; } sl[3];
    const auto fetch = [&](Slot& s, unsigned k) {
        const unsigned info = __builtin_amdgcn_readfirstlane(plist[k < NP ? k : NP - 1u]);
        s.pair = EARLY ? info >> 16 & 255u : info >> 16;
        if (EARLY && info >> 24 != 0u) zinc_wave_wait(plan + plan_arrived_down + (info >> 24) - 1u, copiers, chain);
        const char* p = wbase + (size_t)(info & 0xffffu) * pc.slice_a;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            s.h[r] = *(const uint4*)(p + 288u * (unsigned)r);
            s.q0[r] = *(const unsigned*)(p + 288u * (unsigned)r + 16u + (q_off & ~3u));
            s.q1[r] = *(const unsigned*)(p + 288u * (unsigned)r + 80u + (q_off & ~3u));
        }
        const float* xp = xbase + (s.pair / NU) * stride + (s.pair % NU) * K;
        s.x[0] = *(const float4*)xp; s.x[1] = *(const float4*)(xp + 32); s.x[2] = *(const float4*)(xp + 128); s.x[3] = *(const float4*)(xp + 160);
        zinc_res_sched_fence();
    };
    fetch(sl[0], 0u);
    fetch(sl[1], 1u);
    {
        constexpr int C = R * P;
        float s[C];
        clear(s);
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float d = zinc_half_to_float(sd[r][b]);
                float q[8];
#pragma unroll
                for (unsigned i = 0; i < 8u; ++i) q[i] = int8(i < 4u ? sq[r][b].x : sq[r][b].y, i & 3u);
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float4 x1 = sx[t][2 * b + 1];
                    float p = dot4(q[0], q[1], q[2], q[3], sx[t][2 * b]);
                    p = __fmaf_rn(q[4], x1.x, p); p = __fmaf_rn(q[5], x1.y, p); p = __fmaf_rn(q[6], x1.z, p); p = __fmaf_rn(q[7], x1.w, p);
                    s[r * P + t] = __fmaf_rn(d, p, s[r * P + t]);
                }
            }
        zinc_warp_sums<C>(s, lane);
        if ((lane & zinc_warp_sums_copies<C>()) == 0u) {
            const unsigned base = zinc_warp_sums_base<C>(lane);
#pragma unroll
            for (int f = 0; f < zinc_warp_sums_left<C>(); ++f) {
                const unsigned i = base + (unsigned)f;
                if (i % P < (unsigned)B) dots[wid * R + i / P][NP + i % P] = s[f];
            }
        }
    }
    zinc_res_sched_fence();
    fetch(sl[2], 2u);
    const auto use = [&](Slot& s, unsigned k) { // pair k, then pair k + 3 on its way in its place
        float v[R];
        const unsigned pair = s.pair;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const ZincQ4kWords w = {s.h[r].x, s.h[r].y, s.h[r].z, s.h[r].w, s.q0[r], s.q1[r]};
            float o[16];
            zinc_q4k_deq16_any(w, shift, sc, o);
            v[r] = 0.0f + zinc_q4k_dot16<false>(o, s.x[0], s.x[1], s.x[2], s.x[3]);
        }
        zinc_res_sched_fence();
        fetch(s, k + 3u);
        zinc_warp_sums<R>(v, lane);
        if ((lane & zinc_warp_sums_copies<R>()) == 0u) dots[wid * R + zinc_warp_sums_base<R>(lane)][pair] = v[0];
    };
    for (unsigned k = 0; k < NP; k += 3u) {
        use(sl[0], k);
        if (k + 1u < NP) use(sl[1], k + 1u);
        if (k + 2u < NP) use(sl[2], k + 2u);
    }
    __syncthreads();
    if (me < 8u * R * B) { // the routed experts by their weights, then the shared one by its gate
        const unsigned r = me / (unsigned)B, t = me % (unsigned)B;
        const float4* rw = (const float4*)(routing + t * 2u * NU + NU);
        const float4 wa = rw[0], wb = rw[1];
        const float gs = gate_scalar[t], w[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        float* o = y + (size_t)t * pc.M + blockIdx.x * 8u * R + r;
        const float y0 = *o;
        float sum = 0.0f;
#pragma unroll
        for (unsigned e = 0; e < NU; ++e) sum = __fmaf_rn(w[e], dots[r][t * NU + e], sum);
        sum = __fmaf_rn(1.0f / (1.0f + expf(-gs)), dots[r][NP + t], sum);
        *o = y0 + sum;
    }
    zinc_chain_signal(chain);
}

// Kernels for B rows. The W's are the waves a SIMD is to hold, which sets how many
// registers the compiler may use.
#define ZINC_QWEN4_ROWS(NAME, W) extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(W))) void NAME
#define ZINC_QWEN4_ROWS_SET(B, WQ, WM, IN, WI, OUT, WO, RT, WR, DN, WD) \
    ZINC_QWEN4_ROWS(qwen4_rows##B##_mixer_q8, WQ)(float* res, const float* hid, float* lo, const float* wn, float* xn, \
        const unsigned char* wd, const unsigned char* wu, float* mixed, float* acc, unsigned* chain, MixerPush pc) { \
        mixer<B, true>(res, hid, lo, wn, xn, wd, wu, mixed, acc, chain, pc); } \
    ZINC_QWEN4_ROWS(qwen4_rows##B##_mixer_bf16, WM)(float* res, const float* hid, float* lo, const float* wn, float* xn, \
        const unsigned char* wd, const unsigned char* wu, float* mixed, float* acc, unsigned* chain, MixerPush pc) { \
        mixer<B, false>(res, hid, lo, wn, xn, wd, wu, mixed, acc, chain, pc); } \
    ZINC_QWEN4_ROWS(qwen4_rows##B##_in, WI)(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const unsigned char* w3, \
        const float* x, float* y0, float* y1, float* y2, float* y3, unsigned* chain, DmmvMultiPPush pc) { \
        projections<B, IN>(w0, w1, w2, w3, x, y0, y1, y2, y3, chain, pc); } \
    ZINC_QWEN4_ROWS(qwen4_rows##B##_out, WO)(const unsigned char* a, const float* x, float* y, unsigned* chain, DmmvChainPush pc) { \
        out_projection<B, OUT>(a, x, y, chain, pc.p, pc.target); } \
    ZINC_QWEN4_ROWS(qwen4_rows##B##_router, WR)(const unsigned short* w, const float* x, float* logits, unsigned* out, unsigned* counter, \
        unsigned* group, unsigned* chain, RouterTopkWaitPush pc) { router<B, RT>(w, x, logits, out, counter, group, chain, pc.target); } \
    ZINC_QWEN4_ROWS(qwen4_rows##B##_down, WD)(const unsigned* a_down, const float* act, float* y, const unsigned* routing, \
        const unsigned char* sh_down, const float* gate_scalar, const unsigned* group, unsigned* chain, ExpertsGroupPush pc) { \
        experts_down<B, DN>(a_down, act, y, routing, sh_down, gate_scalar, group, chain, pc); } \
    ZINC_QWEN4_ROWS(qwen4_rows##B##_down_wait, WD)(const unsigned* a_down, const float* act, float* y, const unsigned* routing, \
        const unsigned char* sh_down, const float* gate_scalar, const unsigned* group, unsigned* chain, const unsigned* plan, DownWaitPush pc) { \
        experts_down<B, DN, true>(a_down, act, y, routing, sh_down, gate_scalar, group, chain, pc.p, plan, pc.target, pc.copiers); }
// Rows a wave (a lane group for the output projection): qwen4_cuda.zig, rows_*.
ZINC_QWEN4_ROWS_SET(2, 8, 8, 4, 11, 8, 8, 2, 9, 2, 12)
ZINC_QWEN4_ROWS_SET(3, 8, 8, 4, 10, 8, 6, 2, 9, 2, 12)
ZINC_QWEN4_ROWS_SET(4, 7, 6, 4, 9, 8, 5, 2, 8, 2, 10)

} // namespace qwen4_rows
#endif
