//! Kernel source shared by accelerator forwards because the context caches one module.
//! @section CUDA Runtime
//!
//! The HIP compiler resolves the common kernels, Inkling's text kernels, and
//! Qwen4's kernels for a few rows and for its block drafter from this module,
//! including after a server model switch.
const std = @import("std");
const is_rocm = std.mem.eql(u8, @import("build_options").backend, "rocm");

/// Files that only the ROCm module has.
const rocm_only = "\n" ++ @embedFile("../shaders/cuda/inkling.cu") ++
    "\n" ++ @embedFile("../shaders/cuda/inkling_dspark.cu") ++
    "\n" ++ @embedFile("../shaders/cuda/qwen4_rows.cu") ++
    "\n" ++ @embedFile("../shaders/cuda/qwen4_wide_rows.cu") ++
    "\n" ++ @embedFile("../shaders/cuda/qwen4_dflash.cu");

pub const source = @embedFile("../shaders/cuda/kernels.cu") ++ if (is_rocm) rocm_only else "";
