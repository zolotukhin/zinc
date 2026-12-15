// Compile-time proof that src/rocm/rocm_lt_abi.h, which rocm_shim.c uses to
// call hipBLASLt through dlopen, matches the real hipblaslt.h: struct sizes,
// alignments and field offsets, the attribute constants, the symbol names and
// every function's parameter list. It runs nothing; if it compiles, the ABI
// matches. Build it against the ROCm whose hipBLASLt the table names
// (rocm_lt_table.h: LT_TABLE_VERSION, LT_TABLE_REVISION):
//   c++ -std=c++17 -fsyntax-only -D__HIP_PLATFORM_AMD__=1 -isystem /opt/rocm/include
//     -Isrc/rocm tools/check_rocm_lt_abi.cpp   (one command)
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-version.h>

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <type_traits>
#include <utility>

#include "rocm_lt_abi.h"
#include "rocm_lt_table.h"

// The header is the build the table names: hipblasLtGetVersion's number
// (major * 100000 + minor * 100 + patch: 1.5.0 is 100500) and git revision.
#define LT_STR2(x) #x
#define LT_STR(x) LT_STR2(x)
constexpr bool same_text(const char* a, const char* b) { return *a == *b && (*a == 0 || same_text(a + 1, b + 1)); }
static_assert(HIPBLASLT_VERSION_MAJOR * 100000 + HIPBLASLT_VERSION_MINOR * 100 + HIPBLASLT_VERSION_PATCH == LT_TABLE_VERSION,
              "this hipblaslt.h is not the version rocm_lt_table.h was measured with");
static_assert(same_text(LT_STR(HIPBLASLT_VERSION_TWEAK), LT_TABLE_REVISION),
              "this hipblaslt.h is not the git revision rocm_lt_table.h was measured with");

// Structures, field by field.
static_assert(sizeof(LtAlgo) == sizeof(hipblasLtMatmulAlgo_t), "LtAlgo size");
static_assert(alignof(LtAlgo) == alignof(hipblasLtMatmulAlgo_t), "LtAlgo alignment");
static_assert(offsetof(LtAlgo, data) == offsetof(hipblasLtMatmulAlgo_t, data), "LtAlgo.data");
static_assert(sizeof(LtAlgo::data) == sizeof(hipblasLtMatmulAlgo_t::data), "LtAlgo.data size");
static_assert(offsetof(LtAlgo, max_workspace_bytes) == offsetof(hipblasLtMatmulAlgo_t, max_workspace_bytes),
              "LtAlgo.max_workspace_bytes");
static_assert(std::is_same_v<decltype(LtAlgo::max_workspace_bytes), decltype(hipblasLtMatmulAlgo_t::max_workspace_bytes)>,
              "LtAlgo.max_workspace_bytes type");
static_assert(sizeof(LtHeuristic) == sizeof(hipblasLtMatmulHeuristicResult_t), "LtHeuristic size");
static_assert(alignof(LtHeuristic) == alignof(hipblasLtMatmulHeuristicResult_t), "LtHeuristic alignment");
static_assert(offsetof(LtHeuristic, algo) == offsetof(hipblasLtMatmulHeuristicResult_t, algo), "LtHeuristic.algo");
static_assert(offsetof(LtHeuristic, workspace_size) == offsetof(hipblasLtMatmulHeuristicResult_t, workspaceSize),
              "LtHeuristic.workspace_size");
static_assert(offsetof(LtHeuristic, state) == offsetof(hipblasLtMatmulHeuristicResult_t, state), "LtHeuristic.state");
static_assert(offsetof(LtHeuristic, waves) == offsetof(hipblasLtMatmulHeuristicResult_t, wavesCount), "LtHeuristic.waves");
static_assert(offsetof(LtHeuristic, reserved) == offsetof(hipblasLtMatmulHeuristicResult_t, reserved),
              "LtHeuristic.reserved");
static_assert(std::is_same_v<decltype(LtHeuristic::workspace_size), decltype(hipblasLtMatmulHeuristicResult_t::workspaceSize)> &&
                  std::is_same_v<decltype(LtHeuristic::state), decltype(hipblasLtMatmulHeuristicResult_t::state)> &&
                  std::is_same_v<decltype(LtHeuristic::waves), decltype(hipblasLtMatmulHeuristicResult_t::wavesCount)> &&
                  std::is_same_v<decltype(LtHeuristic::reserved), decltype(hipblasLtMatmulHeuristicResult_t::reserved)>,
              "LtHeuristic field types");

// Attribute constants, and the attribute enums the shim passes as int.
static_assert((int)LT_DESC_TRANSA == (int)HIPBLASLT_MATMUL_DESC_TRANSA, "LT_DESC_TRANSA");
static_assert((int)LT_DESC_TRANSB == (int)HIPBLASLT_MATMUL_DESC_TRANSB, "LT_DESC_TRANSB");
static_assert((int)LT_PREF_MAX_WORKSPACE_BYTES == (int)HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, "LT_PREF_MAX_WORKSPACE_BYTES");
static_assert(sizeof(hipblasLtMatmulDescAttributes_t) == sizeof(int), "desc attribute enum passed as int");
static_assert(sizeof(hipblasLtMatmulPreferenceAttributes_t) == sizeof(int), "preference attribute enum passed as int");

// Function signatures: each declared pointer type against the real
// prototype, parameter by parameter. Allowed differences: an opaque handle
// declared as void* (the real one is a pointer), an attribute enum declared
// as int (same size, checked above), and the two structures checked above.
template <class F> struct Sig;
template <class R, class... A> struct Sig<R (*)(A...)> {
    using Ret = R;
    using Args = std::tuple<A...>;
};
template <class Mine, class Real> constexpr bool same_param() {
    if constexpr (std::is_same_v<Mine, Real>) return true;
    else if constexpr (std::is_same_v<Mine, void*>) return std::is_pointer_v<Real>;
    else if constexpr (std::is_same_v<Mine, void**>)
        return std::is_pointer_v<Real> && std::is_pointer_v<std::remove_pointer_t<Real>>;
    else if constexpr (std::is_same_v<Mine, int>) return std::is_enum_v<Real> && sizeof(Real) == sizeof(int);
    else if constexpr (std::is_same_v<Mine, LtHeuristic*>) return std::is_same_v<Real, hipblasLtMatmulHeuristicResult_t*>;
    else if constexpr (std::is_same_v<Mine, const LtAlgo*>) return std::is_same_v<Real, const hipblasLtMatmulAlgo_t*>;
    else return false;
}
template <class Mine, class Real, std::size_t... I> constexpr bool same_params(std::index_sequence<I...>) {
    return (same_param<std::tuple_element_t<I, typename Sig<Mine>::Args>, std::tuple_element_t<I, typename Sig<Real>::Args>>() && ...);
}
template <class Mine, class Real> constexpr bool same_signature() {
    using M = Sig<Mine>;
    using R = Sig<Real>;
    constexpr std::size_t n = std::tuple_size_v<typename M::Args>;
    if constexpr (n != std::tuple_size_v<typename R::Args>) return false;
    else return std::is_same_v<typename M::Ret, typename R::Ret> && same_params<Mine, Real>(std::make_index_sequence<n>{});
}
// The symbol name the shim passes to dlsym is the stringified third field,
// so naming the real function here also checks the name.
#define LT_CHECK(field, type, symbol)                                                           \
    static_assert(same_signature<type, decltype(&symbol)>(), #symbol " does not match " #type);
LT_API(LT_CHECK)

int main() { return lt_table[0].index == 0; }
