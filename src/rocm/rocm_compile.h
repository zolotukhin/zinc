// The one way ZINC compiles its HIP kernels: when a model starts (rocm_shim.c) and,
// for builds that carry them, when ZINC is built (tools/rocm_kernels.c). Both give
// the same code with the same ROCm.
#ifndef ZINC_ROCM_COMPILE_H
#define ZINC_ROCM_COMPILE_H

#include <hip/hiprtc.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// Built-in kernels start with this fingerprint (FNV-1a) of their source text, so
// that a build never runs kernels of another source.
static uint64_t rocm_source_hash(const char* source) {
    uint64_t hash = 0xcbf29ce484222325;
    for (const unsigned char* at = (const unsigned char*)source; *at; at++) hash = (hash ^ *at) * 0x100000001b3;
    return hash;
}

// Compiles `source` for a GPU architecture such as gfx1201. Returns the code
// object, which the caller frees, or NULL once `failed` has the reason.
static char* rocm_compile(const char* source, const char* arch, const char* const* extra_opts, uint32_t n_extra_opts,
                          size_t* size, void (*failed)(const char* where, const char* what)) {
    hiprtcProgram program;
    hiprtcResult result = hiprtcCreateProgram(&program, source, "zinc_kernels.hip", 0, NULL, NULL);
    if (result != HIPRTC_SUCCESS) {
        failed("hiprtcCreateProgram", hiprtcGetErrorString(result));
        return NULL;
    }

    char arch_opt[192];
    snprintf(arch_opt, sizeof arch_opt, "--offload-arch=%s", arch);
    const char* rocm_path = getenv("ROCM_PATH");
    if (!rocm_path || !rocm_path[0]) rocm_path = getenv("ROCM_HOME");
    if (!rocm_path || !rocm_path[0]) rocm_path = "/opt/rocm";
    char include_opt[1024];
    snprintf(include_opt, sizeof include_opt, "-I%s/include", rocm_path);

    char* code = NULL;
    const uint32_t base_count = 5;
    const char** opts = (const char**)calloc(base_count + n_extra_opts, sizeof *opts);
    if (!opts) {
        failed("rocm_compile", "out of memory");
        goto done;
    }
    opts[0] = arch_opt;
    opts[1] = "--std=c++17";
    opts[2] = "-DZINC_ROCM=1";
    opts[3] = include_opt;
    opts[4] = "-O3";
    for (uint32_t i = 0; i < n_extra_opts; ++i) opts[base_count + i] = extra_opts[i];

    result = hiprtcCompileProgram(program, (int)(base_count + n_extra_opts), opts);
    free(opts);
    if (result != HIPRTC_SUCCESS) {
        size_t log_size = 0;
        hiprtcGetProgramLogSize(program, &log_size);
        char* log = (char*)malloc(log_size + 1);
        if (log) {
            hiprtcGetProgramLog(program, log);
            log[log_size] = 0;
            fprintf(stderr, "[rocm] hipRTC log:\n%s\n", log);
            free(log);
        }
        failed("hiprtcCompileProgram", hiprtcGetErrorString(result));
        goto done;
    }

    result = hiprtcGetCodeSize(program, size);
    if (result != HIPRTC_SUCCESS || *size == 0) {
        failed("hiprtcGetCodeSize", hiprtcGetErrorString(result));
        goto done;
    }
    code = (char*)malloc(*size);
    if (!code) {
        failed("rocm_compile", "out of memory for the code object");
        goto done;
    }
    result = hiprtcGetCode(program, code);
    if (result != HIPRTC_SUCCESS) {
        failed("hiprtcGetCode", hiprtcGetErrorString(result));
        free(code);
        code = NULL;
    }
done:
    hiprtcDestroyProgram(&program);
    return code;
}

#endif
