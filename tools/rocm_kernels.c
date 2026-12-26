// rocm_kernels ARCH OUT SOURCE...: compile ZINC's HIP kernels ahead of time, for
// builds that carry them (-Dembed-kernels=true). Joins the sources as
// src/compute/cuda_kernels.zig does, compiles them for a GPU architecture such as
// gfx1201 the way a first start would, and writes the source's fingerprint and the
// code object, which rocm_offer_kernels takes. Needs ROCm's hipRTC and no GPU.
#include "../src/rocm/rocm_compile.h"

#include <string.h>

static void failed(const char* where, const char* what) { fprintf(stderr, "rocm_kernels: %s: %s\n", where, what); }

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: rocm_kernels ARCH OUT SOURCE...\n");
        return 2;
    }
    char* source = NULL;
    size_t length = 0;
    for (int i = 3; i < argc; i++) {
        FILE* file = fopen(argv[i], "rb");
        if (!file || fseek(file, 0, SEEK_END) != 0) return failed(argv[i], "cannot read it"), 1;
        const long bytes = ftell(file);
        rewind(file);
        source = realloc(source, length + (size_t)bytes + 2);
        if (!source) return failed(argv[i], "out of memory"), 1;
        if (i > 3) source[length++] = '\n';
        if (fread(source + length, 1, (size_t)bytes, file) != (size_t)bytes) return failed(argv[i], "cannot read it"), 1;
        fclose(file);
        length += (size_t)bytes;
        source[length] = 0;
    }
    if (strlen(source) != length) return failed("sources", "a zero byte in the text"), 1;

    size_t size = 0;
    char* code = rocm_compile(source, argv[1], NULL, 0, &size, failed);
    if (!code) return 1;
    const uint64_t hash = rocm_source_hash(source);
    FILE* out = fopen(argv[2], "wb");
    if (!out || fwrite(&hash, sizeof hash, 1, out) != 1 || fwrite(code, 1, size, out) != size || fclose(out) != 0)
        return failed(argv[2], "cannot write it"), 1;
    return 0;
}
