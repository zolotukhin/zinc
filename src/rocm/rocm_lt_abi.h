// The part of hipBLASLt's C API that rocm_shim.c calls through dlopen for its
// tuned GEMM table (rocm_lt_table.h). hipblaslt.h itself is C++ only (it
// includes <memory>), so the shim declares these instead.
//
// Source: /opt/rocm-10.2.0/include/hipblaslt/hipblaslt.h of hipBLASLt 1.5.0
// (hipblasLtGetVersion 100500, git revision 8faffed0f), the one build the
// table was measured on and the only one rocm_hgemm_tuned accepts:
//   LtAlgo       hipblasLtMatmulAlgo_t, its C branch:
//                { uint8_t data[16]; size_t max_workspace_bytes; }
//   LtHeuristic  hipblasLtMatmulHeuristicResult_t:
//                { algo; size_t workspaceSize; hipblasStatus_t state;
//                  float wavesCount; int reserved[4]; }
//   LT_DESC_TRANSA, LT_DESC_TRANSB   HIPBLASLT_MATMUL_DESC_TRANSA = 0 and
//                HIPBLASLT_MATMUL_DESC_TRANSB = 1, data int32_t
//   LT_PREF_MAX_WORKSPACE_BYTES      HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
//                = 1, data uint64_t
//   LT_API       the 14 functions, with their prototypes; opaque handles as
//                void*, attribute enums as int.
// tools/check_rocm_lt_abi.cpp compiles against that header and
// static_asserts every size, alignment, field offset, constant, symbol name
// and parameter list here; it must compile before the table is used with a
// new hipBLASLt.
#ifndef ZINC_ROCM_LT_ABI_H
#define ZINC_ROCM_LT_ABI_H

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>
#include <stddef.h>
#include <stdint.h>

typedef void* LtHandle;
typedef void* LtDesc;
typedef void* LtLayout;
typedef void* LtPref;
typedef struct {
    uint8_t data[16];
    size_t max_workspace_bytes;
} LtAlgo;
typedef struct {
    LtAlgo algo;
    size_t workspace_size;
    hipblasStatus_t state;
    float waves;
    int reserved[4];
} LtHeuristic;
enum { LT_DESC_TRANSA = 0, LT_DESC_TRANSB = 1, LT_PREF_MAX_WORKSPACE_BYTES = 1 };

typedef hipblasStatus_t (*LtCreateFn)(LtHandle*);
typedef hipblasStatus_t (*LtDestroyFn)(LtHandle);
typedef hipblasStatus_t (*LtVersionFn)(LtHandle, int*);
typedef hipblasStatus_t (*LtRevisionFn)(LtHandle, char*);
typedef hipblasStatus_t (*LtDescCreateFn)(LtDesc*, hipblasComputeType_t, hipDataType);
typedef hipblasStatus_t (*LtDescDestroyFn)(LtDesc);
typedef hipblasStatus_t (*LtDescSetFn)(LtDesc, int, const void*, size_t);
typedef hipblasStatus_t (*LtLayoutCreateFn)(LtLayout*, hipDataType, uint64_t, uint64_t, int64_t);
typedef hipblasStatus_t (*LtLayoutDestroyFn)(LtLayout);
typedef hipblasStatus_t (*LtPrefCreateFn)(LtPref*);
typedef hipblasStatus_t (*LtPrefDestroyFn)(LtPref);
typedef hipblasStatus_t (*LtPrefSetFn)(LtPref, int, const void*, size_t);
typedef hipblasStatus_t (*LtHeuristicFn)(LtHandle, LtDesc, LtLayout, LtLayout, LtLayout, LtLayout, LtPref, int,
                                         LtHeuristic*, int*);
typedef hipblasStatus_t (*LtMatmulFn)(LtHandle, LtDesc, const void*, const void*, LtLayout, const void*, LtLayout,
                                      const void*, const void*, LtLayout, void*, LtLayout, const LtAlgo*, void*,
                                      size_t, hipStream_t);

// X(field in LtState, pointer type, exported symbol)
#define LT_API(X)                                                      \
    X(create, LtCreateFn, hipblasLtCreate)                             \
    X(destroy, LtDestroyFn, hipblasLtDestroy)                          \
    X(version, LtVersionFn, hipblasLtGetVersion)                       \
    X(revision, LtRevisionFn, hipblasLtGetGitRevision)                 \
    X(desc_create, LtDescCreateFn, hipblasLtMatmulDescCreate)          \
    X(desc_destroy, LtDescDestroyFn, hipblasLtMatmulDescDestroy)       \
    X(desc_set, LtDescSetFn, hipblasLtMatmulDescSetAttribute)          \
    X(layout_create, LtLayoutCreateFn, hipblasLtMatrixLayoutCreate)    \
    X(layout_destroy, LtLayoutDestroyFn, hipblasLtMatrixLayoutDestroy) \
    X(pref_create, LtPrefCreateFn, hipblasLtMatmulPreferenceCreate)    \
    X(pref_destroy, LtPrefDestroyFn, hipblasLtMatmulPreferenceDestroy) \
    X(pref_set, LtPrefSetFn, hipblasLtMatmulPreferenceSetAttribute)    \
    X(heuristic, LtHeuristicFn, hipblasLtMatmulAlgoGetHeuristic)       \
    X(matmul, LtMatmulFn, hipblasLtMatmul)

#endif
