// zinc_intel_hip.h - device layer that lets clang's HIP front end compile
// kernels.cu for spirv64 (Intel Level Zero + IGC) without a HIP or ROCm
// install. kernels.cu includes it when ZINC_INTEL is defined; build.zig
// defines ZINC_ROCM and ZINC_INTEL together, so the Intel build follows the
// kernels' HIP branches (wave32 algorithms, sudot4/DPP paths emulated below).
//
// Device compile, as build.zig runs it:
//   clang -x hip --offload=spirv64 -nogpulib -nogpuinc --cuda-device-only \
//         -DZINC_ROCM=1 -DZINC_INTEL=1 -O3 -S -emit-llvm kernels.cu
//   -> zinc_l0_ir_fix (kernel-argument address spaces, FP contraction)
//   -> opt infer-address-spaces -> llc -mtriple=spirv64 -> spirv-val -> ocloc
//
// OpenCL builtins are declared as ordinary C++ functions in the global
// namespace: Itanium mangling of e.g. get_local_id(unsigned) is
// _Z12get_local_idj, exactly the OpenCL C builtin name that LLVM's SPIR-V
// backend lowers (or IGC's builtin library resolves).
#pragma once

// ---- CUDA/HIP keywords ------------------------------------------------------
// Every kernel runs as a 32-wide subgroup: the CUDA warp algorithms assume it.
#define __global__ __attribute__((global)) __attribute__((intel_reqd_sub_group_size(32)))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __restrict__ __restrict
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)

typedef unsigned long size_t;
typedef long ptrdiff_t;

// ---- OpenCL work-item / sub-group builtins (mangled names) -------------------
__device__ size_t get_local_id(unsigned);
__device__ size_t get_group_id(unsigned);
__device__ size_t get_local_size(unsigned);
__device__ size_t get_num_groups(unsigned);
__device__ unsigned get_sub_group_local_id(void);
__device__ unsigned get_sub_group_id(void);
__device__ void barrier(unsigned);

__device__ unsigned sub_group_shuffle(unsigned, unsigned);
__device__ unsigned sub_group_shuffle_xor(unsigned, unsigned);
__device__ unsigned sub_group_shuffle_down(unsigned, unsigned);
__device__ unsigned sub_group_broadcast(unsigned, unsigned);
typedef unsigned __zinc_u32x4 __attribute__((ext_vector_type(4)));
__device__ __zinc_u32x4 sub_group_ballot(int);

__device__ int dot_4x8packed_ss_int(unsigned, unsigned);
__device__ int dot_4x8packed_us_int(unsigned, unsigned);
__device__ int dot_4x8packed_su_int(unsigned, unsigned);
__device__ unsigned dot_4x8packed_uu_uint(unsigned, unsigned);

__device__ float rsqrt(float);
__device__ float erf(float);
__device__ float native_exp(float);

struct __zinc_dim3 { unsigned x, y, z; };
__device__ __forceinline__ __zinc_dim3 __zinc_tid() { return {(unsigned)get_local_id(0), (unsigned)get_local_id(1), (unsigned)get_local_id(2)}; }
__device__ __forceinline__ __zinc_dim3 __zinc_bid() { return {(unsigned)get_group_id(0), (unsigned)get_group_id(1), (unsigned)get_group_id(2)}; }
__device__ __forceinline__ __zinc_dim3 __zinc_bdim() { return {(unsigned)get_local_size(0), (unsigned)get_local_size(1), (unsigned)get_local_size(2)}; }
__device__ __forceinline__ __zinc_dim3 __zinc_gdim() { return {(unsigned)get_num_groups(0), (unsigned)get_num_groups(1), (unsigned)get_num_groups(2)}; }
#define threadIdx (__zinc_tid())
#define blockIdx (__zinc_bid())
#define blockDim (__zinc_bdim())
#define gridDim (__zinc_gdim())
#define warpSize 32

// CUDA __syncthreads orders shared and global memory within the block.
#define __syncthreads() barrier(3u /* CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE */)
// LLVM `fence` lowers to OpMemoryBarrier with no storage-class bits, which IGC
// drops. Name the storage classes explicitly: Device scope (1), SeqCst (0x10) |
// WorkgroupMemory (0x100) | CrossWorkgroupMemory (0x200).
__device__ void __spirv_MemoryBarrier(unsigned scope, unsigned semantics);
#define __threadfence() __spirv_MemoryBarrier(1u, 0x310u)
#define __threadfence_block() __spirv_MemoryBarrier(2u, 0x310u)

// ---- vector and half types ---------------------------------------------------
typedef _Float16 __half;
typedef _Float16 half;
// CUDA vector types are plain structs (so &v.x is legal), not ext vectors.
struct __align__(4) __half2 { __half x, y; };
typedef __half2 half2;
struct __align__(8) float2 { float x, y; };
struct __align__(16) float4 { float x, y, z, w; };
struct __align__(8) int2 { int x, y; };
struct __align__(16) int4 { int x, y, z, w; };
struct __align__(8) uint2 { unsigned x, y; };
struct __align__(16) uint4 { unsigned x, y, z, w; };
struct __align__(4) char4 { signed char x, y, z, w; };
__device__ __forceinline__ float2 make_float2(float a, float b) { return float2{a, b}; }
__device__ __forceinline__ float4 make_float4(float a, float b, float c, float d) { return float4{a, b, c, d}; }
__device__ __forceinline__ int4 make_int4(int a, int b, int c, int d) { return int4{a, b, c, d}; }
__device__ __forceinline__ uint2 make_uint2(unsigned a, unsigned b) { return uint2{a, b}; }
__device__ __forceinline__ uint4 make_uint4(unsigned a, unsigned b, unsigned c, unsigned d) { return uint4{a, b, c, d}; }

__device__ __forceinline__ float __half2float(__half h) { return (float)h; }
__device__ __forceinline__ __half __float2half(float f) { return (__half)f; }
__device__ __forceinline__ __half __float2half_rn(float f) { return (__half)f; }
__device__ __forceinline__ unsigned short __half_as_ushort(__half h) { return __builtin_bit_cast(unsigned short, h); }
__device__ __forceinline__ __half __ushort_as_half(unsigned short u) { return __builtin_bit_cast(__half, u); }
__device__ __forceinline__ float2 __half22float2(__half2 h) { return float2{(float)h.x, (float)h.y}; }
__device__ __forceinline__ __half2 __floats2half2_rn(float a, float b) { return __half2{(__half)a, (__half)b}; }
__device__ __forceinline__ __half __low2half(__half2 h) { return h.x; }
__device__ __forceinline__ float __low2float(__half2 h) { return (float)h.x; }
__device__ __forceinline__ float __high2float(__half2 h) { return (float)h.y; }
__device__ __forceinline__ __half2 __hmul2(__half2 a, __half2 b) { return __half2{(__half)(a.x * b.x), (__half)(a.y * b.y)}; }

// ---- bit casts, integer intrinsics, math ---------------------------------------
__device__ __forceinline__ float __uint_as_float(unsigned u) { return __builtin_bit_cast(float, u); }
__device__ __forceinline__ float __int_as_float(int u) { return __builtin_bit_cast(float, u); }
__device__ __forceinline__ unsigned __float_as_uint(float f) { return __builtin_bit_cast(unsigned, f); }
__device__ __forceinline__ int __float_as_int(float f) { return __builtin_bit_cast(int, f); }
__device__ __forceinline__ int __popc(unsigned u) { return __builtin_popcount(u); }
__device__ __forceinline__ int __ffs(int u) { return __builtin_ffs(u); }
__device__ __forceinline__ int __float2int_rn(float f) { return (int)__builtin_rintf(f); }

__device__ __forceinline__ float expf(float x) { return __builtin_expf(x); }
__device__ __forceinline__ float __expf(float x) { return native_exp(x); }
__device__ __forceinline__ float logf(float x) { return __builtin_logf(x); }
__device__ __forceinline__ float sqrtf(float x) { return __builtin_sqrtf(x); }
__device__ __forceinline__ float rsqrtf(float x) { return rsqrt(x); }
__device__ __forceinline__ float sinf(float x) { return __builtin_sinf(x); }
__device__ __forceinline__ float cosf(float x) { return __builtin_cosf(x); }
__device__ __forceinline__ float tanhf(float x) { return __builtin_tanhf(x); }
__device__ __forceinline__ float powf(float x, float y) { return __builtin_powf(x, y); }
__device__ __forceinline__ float erff(float x) { return erf(x); }
__device__ __forceinline__ float fabsf(float x) { return __builtin_fabsf(x); }
__device__ __forceinline__ float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__device__ __forceinline__ float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ float fminf(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ float rintf(float x) { return __builtin_rintf(x); }
__device__ __forceinline__ float floorf(float x) { return __builtin_floorf(x); }
__device__ __forceinline__ float ceilf(float x) { return __builtin_ceilf(x); }
__device__ __forceinline__ float nearbyintf(float x) { return __builtin_nearbyintf(x); }
__device__ __forceinline__ void* memset(void* p, int v, size_t n) { return __builtin_memset(p, v, n); }
__device__ __forceinline__ void* memcpy(void* d, const void* s, size_t n) { return __builtin_memcpy(d, s, n); }

#define ZINC_MINMAX(T) \
    __device__ __forceinline__ T min(T a, T b) { return a < b ? a : b; } \
    __device__ __forceinline__ T max(T a, T b) { return a > b ? a : b; }
ZINC_MINMAX(int)
ZINC_MINMAX(unsigned)
ZINC_MINMAX(long long)
ZINC_MINMAX(unsigned long long)
ZINC_MINMAX(unsigned long)
#undef ZINC_MINMAX
__device__ __forceinline__ float min(float a, float b) { return __builtin_fminf(a, b); }
__device__ __forceinline__ float max(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ __forceinline__ unsigned min(int a, unsigned b) { return min((unsigned)a, b); }
__device__ __forceinline__ unsigned min(unsigned a, int b) { return min(a, (unsigned)b); }
__device__ __forceinline__ unsigned max(int a, unsigned b) { return max((unsigned)a, b); }
__device__ __forceinline__ unsigned max(unsigned a, int b) { return max(a, (unsigned)b); }

// ---- warp shuffles with CUDA semantics (width 32) ------------------------------
// Shuffle any 4- or 8-byte value as 32-bit words.
template <class T, class F> __device__ __forceinline__ T __zinc_shfl_words(T v, F f) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8, "32/64-bit shuffle");
    if constexpr (sizeof(T) == 4) {
        return __builtin_bit_cast(T, f(__builtin_bit_cast(unsigned, v)));
    } else {
        const unsigned long long u = __builtin_bit_cast(unsigned long long, v);
        const unsigned long long lo = f((unsigned)u), hi = f((unsigned)(u >> 32));
        return __builtin_bit_cast(T, lo | (hi << 32));
    }
}
template <class T> __device__ __forceinline__ T __shfl_xor_sync(unsigned, T v, int m) {
    return __zinc_shfl_words(v, [=](unsigned w) { return sub_group_shuffle_xor(w, (unsigned)m); });
}
template <class T> __device__ __forceinline__ T __shfl_sync(unsigned, T v, int lane) {
    return __zinc_shfl_words(v, [=](unsigned w) { return sub_group_shuffle(w, (unsigned)lane & 31u); });
}
template <class T> __device__ __forceinline__ T __shfl_down_sync(unsigned, T v, unsigned d) {
    const T r = __zinc_shfl_words(v, [=](unsigned w) { return sub_group_shuffle_down(w, d); });
    return (get_sub_group_local_id() + d < 32u) ? r : v;
}
template <class T> __device__ __forceinline__ T __shfl_xor(T v, int m) { return __shfl_xor_sync(0u, v, m); }
template <class T> __device__ __forceinline__ T __shfl(T v, int l) { return __shfl_sync(0u, v, l); }
template <class T> __device__ __forceinline__ T __shfl_down(T v, unsigned d) { return __shfl_down_sync(0u, v, d); }
__device__ __forceinline__ unsigned __ballot_sync(unsigned, int p) { return sub_group_ballot(p).x; }
__device__ __forceinline__ unsigned long long __ballot(int p) { return sub_group_ballot(p).x; }

// ---- atomics -------------------------------------------------------------------
#define ZINC_ATOMIC(NAME, OP, T) \
    __device__ __forceinline__ T NAME(T* p, T v) { return OP(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
ZINC_ATOMIC(atomicAdd, __hip_atomic_fetch_add, float)
ZINC_ATOMIC(atomicAdd, __hip_atomic_fetch_add, int)
ZINC_ATOMIC(atomicAdd, __hip_atomic_fetch_add, unsigned)
ZINC_ATOMIC(atomicAdd, __hip_atomic_fetch_add, unsigned long long)
ZINC_ATOMIC(atomicMax, __hip_atomic_fetch_max, int)
ZINC_ATOMIC(atomicMax, __hip_atomic_fetch_max, unsigned)
ZINC_ATOMIC(atomicMax, __hip_atomic_fetch_max, unsigned long long)
ZINC_ATOMIC(atomicMin, __hip_atomic_fetch_min, int)
ZINC_ATOMIC(atomicMin, __hip_atomic_fetch_min, unsigned)
ZINC_ATOMIC(atomicOr, __hip_atomic_fetch_or, unsigned)
ZINC_ATOMIC(atomicAnd, __hip_atomic_fetch_and, unsigned)
ZINC_ATOMIC(atomicExch, __hip_atomic_exchange, unsigned)
#undef ZINC_ATOMIC

// ---- int8 dot products (Xe2 dp4a) -------------------------------------------------
__device__ __forceinline__ int __dp4a(int a, int b, int c) { return dot_4x8packed_ss_int((unsigned)a, (unsigned)b) + c; }
__device__ __forceinline__ unsigned __dp4a(unsigned a, unsigned b, unsigned c) { return dot_4x8packed_uu_uint(a, b) + c; }

// ---- AMDGCN builtins used by kernels.cu's ROCm branches ---------------------------
// sudot4(signA, a, signB, b, c, clamp): packed 4x8 dot with per-operand sign.
__device__ __forceinline__ int __zinc_sudot4(bool sa, int a, bool sb, int b, int c) {
    if (sa && sb) return dot_4x8packed_ss_int((unsigned)a, (unsigned)b) + c;
    if (!sa && sb) return dot_4x8packed_us_int((unsigned)a, (unsigned)b) + c;
    if (sa && !sb) return dot_4x8packed_su_int((unsigned)a, (unsigned)b) + c;
    return (int)dot_4x8packed_uu_uint((unsigned)a, (unsigned)b) + c;
}
#define __builtin_amdgcn_sudot4(sa, a, sb, b, c, clamp) __zinc_sudot4((sa), (a), (sb), (b), (c))
// DPP: quad_perm (ctrl < 0x100), row_share (0x150 + n), row_xmask (0x160 + n).
__device__ __forceinline__ int __zinc_mov_dpp(int v, unsigned ctrl) {
    const unsigned u = (unsigned)v;
    if (ctrl == 0x4Eu) return (int)sub_group_shuffle_xor(u, 2u);
    if (ctrl == 0xB1u) return (int)sub_group_shuffle_xor(u, 1u);
    if (ctrl == 0x1Bu) return (int)sub_group_shuffle_xor(u, 3u);
    const unsigned lane = get_sub_group_local_id();
    if (ctrl >= 0x160u && ctrl < 0x170u) return (int)sub_group_shuffle_xor(u, ctrl & 15u);
    if (ctrl >= 0x150u && ctrl < 0x160u) return (int)sub_group_shuffle(u, (lane & ~15u) | (ctrl & 15u));
    const unsigned src = (lane & ~3u) | ((ctrl >> (2u * (lane & 3u))) & 3u); // quad_perm
    return (int)sub_group_shuffle(u, src);
}
#define __builtin_amdgcn_mov_dpp(v, ctrl, rm, bm, bc) __zinc_mov_dpp((v), (ctrl))
// permlanex16(old, src, sel_lo, sel_hi): each lane reads the other 16-lane row.
__device__ __forceinline__ int __zinc_permlanex16(int v, unsigned s0, unsigned s1) {
    if (s0 == 0x76543210u && s1 == 0xfedcba98u) return (int)sub_group_shuffle_xor((unsigned)v, 16u);
    const unsigned lane = get_sub_group_local_id(), l = lane & 15u;
    const unsigned sel = ((l < 8u ? s0 >> (4u * l) : s1 >> (4u * (l - 8u))) & 15u);
    return (int)sub_group_shuffle((unsigned)v, ((lane ^ 16u) & ~15u) | sel);
}
#define __builtin_amdgcn_permlanex16(old, src, s0, s1, fi, bc) __zinc_permlanex16((src), (s0), (s1))
#define __builtin_amdgcn_readfirstlane(x) sub_group_broadcast((unsigned)(x), 0u)
// v_readlane: every lane gets the value of one lane, named by the same index in all of them.
#define __builtin_amdgcn_readlane(x, lane) ((int)sub_group_shuffle((unsigned)(x), (unsigned)(lane)))
// v_perm_b32: byte i of the result is byte sel.i of {a:b} (selectors 0-7, 12 = 0x00, >= 13 = 0xFF).
__device__ __forceinline__ unsigned __zinc_perm(unsigned a, unsigned b, unsigned sel) {
    const unsigned long long ab = ((unsigned long long)a << 32) | b;
    unsigned r = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned s = (sel >> (8u * i)) & 0xFFu;
        const unsigned byte = s < 8u ? (unsigned)(ab >> (8u * s)) & 0xFFu : (s == 12u ? 0u : 0xFFu);
        r |= byte << (8u * i);
    }
    return r;
}
#define __builtin_amdgcn_perm(a, b, sel) __zinc_perm((a), (b), (sel))

// ---- dynamic shared memory ------------------------------------------------------
// OpenCL/SPIR-V has no `extern __shared__`: dynamic SLM is a trailing __local
// kernel argument whose size Level Zero takes from zeKernelSetArgumentValue(
// kernel, idx, bytes, NULL). Kernels that used `extern __shared__ float x[]`
// get ZINC_DYN_SMEM_PARAM appended and ZINC_DYN_SMEM(float, x) in the body.
#define ZINC_DYN_SMEM_PARAM , __attribute__((address_space(3))) float* zinc_dyn_smem
#define ZINC_DYN_SMEM(T, name) T* name = (T*)zinc_dyn_smem
#define ZINC_DYN_SMEM_HPARAM , __attribute__((address_space(3))) float* zinc_dyn_smem
#define ZINC_DYN_SMEM_HARG , zinc_dyn_smem

// ---- 32-bit loads at 2-byte alignment ----------------------------------------------
// Q8_0 blocks are 34 bytes and Q6_K blocks 210 bytes, so the 32-bit quant words
// kernels.cu reads with `*(const unsigned*)` are only 2-byte aligned in every
// other block. AMD reads those at full speed; on Xe2 the same matvec ran at
// 0.4x of Vulkan until it read two 16-bit halves instead (1.35-1.6x).
__device__ __forceinline__ unsigned zinc_intel_load_u32_a2(const unsigned char* p) {
    const unsigned short* h = (const unsigned short*)p;
    return (unsigned)h[0] | ((unsigned)h[1] << 16);
}
