//! The source files of the accelerator kernels, in the order they are joined.
//! src/compute/cuda_kernels.zig hands them to the runtime compilers, and build.zig
//! compiles them ahead of time with -Dembed-kernels=true.
//! @section CUDA Runtime

/// All engines but the packed Muse Glimmer one. CUDA takes the first file only.
pub const shared = [_][]const u8{
    "kernels.cu",             "inkling.cu",              "inkling_dspark.cu",
    "qwen4_rows.cu",          "qwen4_wide_rows.cu",      "qwen4_many_rows.cu",
    "qwen4_resident_rows.cu", "qwen4_attention_rows.cu", "qwen4_dflash.cu",
};

/// The packed Muse Glimmer engine, a module of its own.
pub const glimmer = [_][]const u8{ "glimmer_loops.cu", "glimmer.cu" };

/// Its picture encoder, one more module.
pub const vision = [_][]const u8{"glimmer_vision.cu"};

/// Qwen4's picture encoder, a module too.
pub const qwen4_vision = [_][]const u8{"qwen4_vision.cu"};
