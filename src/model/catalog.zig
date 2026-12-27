//! Curated catalog of ZINC-supported managed GGUF models.
//! @section Managed Models
//! Supported entries list validated GPU profiles. Experimental entries may be
//! included for release qualification without claiming hardware coverage.
const std = @import("std");
const gpu_detect = @import("../vulkan/gpu_detect.zig");
const model_config = @import("config.zig");
const Architecture = model_config.Architecture;

/// Lifecycle status of a catalog entry, controlling visibility and UI treatment.
pub const CatalogStatus = enum {
    supported,
    experimental,
    hidden,
    deprecated,
};

/// Runtime backend scope for a catalog model, independent of its GPU profile.
pub const CatalogBackend = enum { vulkan, metal, cuda, rocm };

/// One pinned upstream file: a split GGUF part or a companion GGUF.
pub const DownloadArtifact = struct {
    url: []const u8,
    sha256: []const u8,
    size_bytes: u64,
};

/// A single managed-model entry describing its identity, download location,
/// hardware requirements, and tested GPU profiles.
pub const CatalogEntry = struct {
    id: []const u8,
    display_name: []const u8,
    /// Upstream model-family release date in YYYY-MM-DD format.
    release_date: []const u8,
    family: []const u8,
    format: []const u8,
    quantization: []const u8,
    file_name: []const u8,
    homepage_url: []const u8,
    download_url: []const u8,
    sha256: []const u8,
    size_bytes: u64,
    required_vram_bytes: u64,
    /// Bytes of MoE expert tensors that move to host RAM when
    /// `ZINC_OFFLOAD_MOE_EXPERTS=1`. Zero for dense models (no benefit
    /// from offload). For MoE entries this is a catalog estimate; the
    /// loader/inspector will overwrite with the exact tensor sum once
    /// the model is installed.
    offloadable_vram_bytes: u64 = 0,
    default_context_length: u32,
    /// Context the ROCm runtime gives this model when the operator sets none,
    /// lowered in 4,096-token steps to what the card's memory holds where the
    /// forward pass's memory is modelled (native_memory_estimate.fitContext).
    /// Null keeps the runtime's 2,048 tokens. Never more than the model's own
    /// trained window.
    rocm_context_length: ?u32 = null,
    /// Tested per-slot context for the reduced-memory ROCm path.
    rocm_16gb_context_length: ?u32 = null,
    recommended_for_chat: bool,
    /// Whether the model produces stable, useful output when thinking is enabled.
    /// Small models may loop or fail to separate reasoning from answers.
    thinking_stable: bool,
    status: CatalogStatus,
    tested_profiles: []const []const u8,
    /// Scope the recorded GPU qualification to one backend when necessary.
    /// A board's Vulkan qualification does not imply ROCm support.
    tested_backend: ?CatalogBackend = null,
    /// Upstream split parts (`*-0000i-of-0000N.gguf`), in order. `zinc model
    /// pull` merges them into one `model.gguf` exactly as `llama-gguf-split
    /// --merge` writes it, so `sha256` and `size_bytes` describe the merged
    /// file; `download_url` names the first part. Empty for single files.
    split_parts: []const DownloadArtifact = &.{},
    /// A NextN/MTP draft block published as its own GGUF. It is installed
    /// beside the model as `mtp.gguf` and attached when the model loads.
    mtp_sidecar: ?DownloadArtifact = null,
    /// A block drafter published as its own GGUF, installed beside the model as
    /// `dflash.gguf`. It drafts in place of the MTP block where it can.
    block_drafter: ?DownloadArtifact = null,
    /// The model's picture encoder, published as its own GGUF and installed
    /// beside it as `vision.gguf`. With it, requests can hold pictures.
    vision: ?DownloadArtifact = null,

    /// The files installed beside `model.gguf`, in the order of `companion_file_names`.
    pub fn companions(self: *const CatalogEntry) [companion_file_names.len]?Companion {
        return .{
            if (self.mtp_sidecar) |file| .{ .what = "MTP draft block", .file_name = mtp_sidecar_file_name, .artifact = file } else null,
            if (self.block_drafter) |file| .{ .what = "Block drafter", .file_name = block_drafter_file_name, .artifact = file } else null,
            if (self.vision) |file| .{ .what = "Picture encoder", .file_name = vision_file_name, .artifact = file } else null,
        };
    }

    pub fn hasCompanions(self: *const CatalogEntry) bool {
        for (self.companions()) |companion| if (companion != null) return true;
        return false;
    }
};

/// A file that is installed beside an entry's `model.gguf`.
pub const Companion = struct { what: []const u8, file_name: []const u8, artifact: DownloadArtifact };

/// Inkling 2 Mini's ROCm default context, fitted to the card at load
/// (native_memory_estimate.fitInklingContext). Vulkan keeps
/// inkling.default_context_length.
const inkling_rocm_context: u32 = 262144;

/// File name of an installed entry's `mtp_sidecar`, beside `model.gguf`.
pub const mtp_sidecar_file_name = "mtp.gguf";
/// File name of a block drafter for the model beside it (qwen4_dflash.zig).
pub const block_drafter_file_name = "dflash.gguf";
/// File name of the picture encoder for the model beside it (glimmer_vision.zig,
/// qwen4_vision.zig).
pub const vision_file_name = "vision.gguf";
/// None of them can be loaded as a model.
pub const companion_file_names = [_][]const u8{ mtp_sidecar_file_name, block_drafter_file_name, vision_file_name };

/// VRAM-fit assessment for a catalog entry against a specific GPU budget.
pub const FitState = enum {
    /// Model fits in VRAM with no special configuration.
    fits,
    /// Model fits only when `ZINC_OFFLOAD_MOE_EXPERTS=1` moves MoE expert
    /// tensors to host RAM. Requires a recent driver and willingness to
    /// pay PCIe latency on expert reads.
    fits_with_offload,
    /// Model is too large for this GPU even with offload.
    does_not_fit,
};

/// Shared GPU profile string used for all Apple Silicon (Metal) devices.
pub const apple_silicon_profile = "apple-silicon";
/// Nominal 16 GiB RDNA4 VRAM after the device's firmware reservation.
pub const rocm_16gb_board_min_bytes: u64 = (16 * 1024 - 128) * 1024 * 1024;
/// Catalog fit budget for the tested single-slot reduced-memory path.
pub const rocm_16gb_required_free_bytes: u64 = 15_900 * 1024 * 1024;

/// Managed downloads, with per-entry validation status and hardware profiles.
pub const entries = [_]CatalogEntry{
    .{
        .id = "qwen38-27b-q4k-m",
        .display_name = "Qwen3.8 27B Dense Q4_K_M",
        .release_date = "2026-08-14",
        .family = "qwen3.8",
        .format = "gguf",
        .quantization = "Q4_K_M",
        .file_name = "Qwen3.8-27B-Q4_K_M.gguf",
        .homepage_url = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF",
        .download_url = "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4121cb19390a7984a0e6dc0f46bea9177b846f15/Qwen3.8-27B-Q4_K_M.gguf?download=true",
        .sha256 = "7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169",
        .size_bytes = 17_106_775_008,
        // Qwen3.8-27B retains Qwen3.6-27B's qwen35 text architecture and
        // dimensions. Validated 32 GB-class RDNA4 and Apple Silicon systems
        // have enough headroom for weights, the capped context, and scratch.
        .required_vram_bytes = 20 * 1024 * 1024 * 1024,
        .default_context_length = 4096,
        // The model's own window; Q8 KV past 131,072 tokens (kv_storage.f32_max_context).
        .rocm_context_length = 262144,
        // What fits beside the weights of an RX 9070 XT without a desktop; the
        // server lowers it to the memory it finds (main.zig fitLoadedContext).
        .rocm_16gb_context_length = 12288,
        .recommended_for_chat = true,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{
            "amd-rdna4-32gb",
            apple_silicon_profile,
            // The packaged Intel CLI/HTTP matrix and all three OpenCode tasks
            // pass with ordinary decode; MTP remains disabled by default.
            "intel-arc",
        },
    },
    .{
        // Muse Glimmer 1.5 (2026-12-18) replaces 1.0 under the same id: same
        // muse-glimmer architecture (52 blocks, GQA 32/2, head_dim 128, SWA 2048,
        // vocab 202048; checked against the GGUF header), retrained INT4 QAD
        // weights shipped as Q4_K. The id is kept so existing selections keep
        // resolving. An installed 1.0 file loads until the next `model pull`
        // replaces it (checksum mismatch), with a warning that names the
        // command (managed.warnIfOutdated) and, on a 16 GB card, from 2,048
        // tokens (rocm16GbFileContext).
        //
        // Re-qualified 2026-12-18 on Radeon AI PRO R9700 (ROCm, ZINC b9258db9,
        // F32 K/V). Performance suite at 4096: decode 35.4-35.8 tok/s, prefill
        // 827-1121 tok/s, three runs each within 1%. A 104,140-token prompt at
        // 131072: prefill 431 tok/s, decode 23 tok/s, and a two-needle request
        // recalled both codes in its reasoning trace (still thinking at the
        // 512-token cap). On the same build and context 1.0 decodes 6% slower
        // and peaks 0.97 GiB higher.
        .id = "muse-glimmer-30b-q4k-m",
        .display_name = "Muse Glimmer 1.5 30B Q4_K",
        .release_date = "2026-12-18",
        .family = "muse-glimmer",
        .format = "gguf",
        .quantization = "Q4_K",
        .file_name = "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
        .homepage_url = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF",
        .download_url = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf?download=true",
        .sha256 = "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91",
        .size_bytes = 15_686_273_440,
        // 20 GiB admits the model at its default context with margin: 15.97 GiB
        // measured there, 16.28 GiB at 4096. A 104k-token prefill at 131072
        // peaks at 22.32 GiB; smaller cards get a shorter context from the
        // runtime's memory fitting. Same figure as the other ~16 GiB dense
        // entries.
        .required_vram_bytes = 20 * 1024 * 1024 * 1024,
        // Conservative default carried over from the 1.0 entry: the context its
        // 16 GB profile was qualified at.
        .default_context_length = 2048,
        // What each of four request slots gets on a 32 GB card
        // (forward_glimmer.zig): three codes were recalled from a
        // 255,955-token prompt. The ordinary engine, which 1.0 files take,
        // starts with 131,072 (main.zig ordinaryContext).
        .rocm_context_length = 262144,
        // One slot on an RX 9070 XT, where matrices move to host memory as the
        // text grows (glimmer_memory.zig): three codes recalled from 255,856
        // tokens on 2026-12-26. The ordinary engine starts with 114,688 there,
        // of which it was measured with 101,856, in Q8 (main.zig ordinaryContext).
        .rocm_16gb_context_length = 262144,
        .recommended_for_chat = true,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{ "amd-rdna4-32gb", "amd-rdna4-16gb" },
        .tested_backend = .rocm,
        // Meta's own drafter (Apache 2.0), from the model's repository.
        .block_drafter = .{
            .url = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf?download=true",
            .sha256 = "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2",
            .size_bytes = 1_883_980_192,
        },
        // The picture encoder that goes with this file's weights.
        .vision = .{
            .url = "https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf?download=true",
            .sha256 = "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827",
            .size_bytes = 1_664_293_760,
        },
    },
    .{
        .id = "qwen36-27b-q4k-m",
        .display_name = "Qwen3.6 27B Dense Q4_K_M",
        .release_date = "2026-04-22",
        .family = "qwen3.6",
        .format = "gguf",
        .quantization = "Q4_K_M",
        .file_name = "Qwen3.6-27B-Q4_K_M.gguf",
        .homepage_url = "https://huggingface.co/unsloth/Qwen3.6-27B-GGUF",
        .download_url = "https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/resolve/82d411acf4a06cfb8d9b073a5211bf410bfc29bf/Qwen3.6-27B-Q4_K_M.gguf?download=true",
        .sha256 = "5ed60d0af4650a854b1755bd392f9aef4872643dc25a254bc68043fa638392a0",
        .size_bytes = 16_817_244_384,
        .required_vram_bytes = 20 * 1024 * 1024 * 1024,
        .default_context_length = 4096,
        // The model's own window; Q8 KV past 131,072 tokens (kv_storage.f32_max_context).
        .rocm_context_length = 262144,
        .recommended_for_chat = true,
        .thinking_stable = true,
        .status = .experimental,
        .tested_profiles = &.{
            "amd-rdna4-32gb",
            apple_silicon_profile,
            "intel-arc",
            nvidia_cuda_profile,
        },
    },
    .{
        .id = "qwen35-9b-q4k-m",
        .display_name = "Qwen 3.5 9B Q4_K_M",
        .release_date = "2026-02-28",
        .family = "qwen3.5",
        .format = "gguf",
        .quantization = "Q4_K_M",
        .file_name = "Qwen3.5-9B-Q4_K_M.gguf",
        .homepage_url = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF",
        .download_url = "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf?download=true",
        .sha256 = "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8",
        .size_bytes = 5_680_522_464,
        .required_vram_bytes = 7 * 1024 * 1024 * 1024,
        .default_context_length = 4096,
        // The model's own window; Q8 KV past 131,072 tokens (kv_storage.f32_max_context).
        // Its plan is 12.6 GiB at 262,144 tokens, peaking 0.3 GiB above that
        // on a 32 GB card, so a 16 GB card keeps it with about 2 GiB spare
        // (computed, not measured on one); the fit lowers it on a card with
        // less free memory.
        .rocm_context_length = 262144,
        .recommended_for_chat = true,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{
            "amd-rdna4-32gb",
            "amd-rdna4-16gb",
            apple_silicon_profile,
            "intel-arc",
            nvidia_cuda_profile,
        },
    },
    .{
        .id = "gemma4-31b-q4k-m",
        .display_name = "Gemma 4 31B Q4_K_M",
        .release_date = "2026-04-02",
        .family = "gemma4",
        .format = "gguf",
        .quantization = "Q4_K_M",
        .file_name = "gemma-4-31B-it-Q4_K_M.gguf",
        .homepage_url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF",
        .download_url = "https://huggingface.co/unsloth/gemma-4-31B-it-GGUF/resolve/c1ac76e99d5513b141e8adde7288b85c3f9c32ec/gemma-4-31B-it-Q4_K_M.gguf?download=true",
        .sha256 = "38bd64c852c4b460434cc7162fa9bdcf242faf86502581a754cb72956bb17f84",
        .size_bytes = 18_323_733_440,
        .required_vram_bytes = 21 * 1024 * 1024 * 1024,
        .default_context_length = 4096,
        // One sequence, fitted to the card. Its F32 cache holds 69,632
        // tokens on a 32 GB card, so past 131,072 it takes the Q8 cache:
        // 253,952 tokens there, and -c 262144 runs with a warning.
        .rocm_context_length = 262144,
        .recommended_for_chat = true,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{
            "amd-rdna4-32gb",
            apple_silicon_profile,
            "intel-arc",
            nvidia_cuda_profile,
        },
    },
    .{
        .id = "gemma4-26b-a4b-q4k-m",
        .display_name = "Gemma 4 26B-A4B MoE Q4_K_M",
        .release_date = "2026-04-02",
        .family = "gemma4",
        .format = "gguf",
        .quantization = "Q4_K_M",
        .file_name = "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
        .homepage_url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF",
        .download_url = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/1e1a26411a88d189e28a068a62e31a44ea0e3dae/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf?download=true",
        .sha256 = "52de2d7c8efde0a3c99825440e1fb23d6075168978dc6d31f8e6fa5a29f49f4c",
        .size_bytes = 16_868_236_288,
        .required_vram_bytes = 16 * 1024 * 1024 * 1024,
        // Gemma4 26B-A4B MoE (~4B active, ~22B inactive experts) at Q4_K_M ≈ 11 GiB.
        .offloadable_vram_bytes = 11 * 1024 * 1024 * 1024,
        .default_context_length = 4096,
        // One sequence with F32 K/V, fitted to the card: 262,144 tokens on a
        // 32 GB card. -c past what F32 holds, up to 262,144, takes Q8.
        .rocm_context_length = 262144,
        .recommended_for_chat = true,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{
            "amd-rdna4-32gb",
            apple_silicon_profile,
            "intel-arc",
            nvidia_cuda_profile,
        },
    },
    .{
        .id = "inkling-2-mini-q4-0",
        .display_name = "Inkling 2 Mini Q4_0",
        .release_date = "2026-11-20",
        .family = "inkling2",
        .format = "gguf",
        .quantization = "Q4_0",
        .file_name = "Inkling-2-Mini-Q4_0.gguf",
        .homepage_url = "https://thinkingmachines.ai/model-card/inkling-2-mini/",
        .download_url = "https://huggingface.co/codegood/Inkling-2-Mini-GGUF/resolve/7d95146e8e432955d714c17db9a3d9703cd53263/Inkling-2-Mini-Q4_0.gguf?download=true",
        .sha256 = "105a8cac3cc74f772484f105e49da2717bfa040735f2bfd69b72f09d94b4a76e",
        .size_bytes = 14_922_755_456,
        .required_vram_bytes = 15 * 1024 * 1024 * 1024,
        .default_context_length = @import("inkling.zig").default_context_length,
        // Trained for 1,048,576. Its 8 global-attention visits keep an F16
        // cache of the whole context (8 GiB at 262,144); the sliding ones
        // keep 1,087 rows each.
        .rocm_context_length = inkling_rocm_context,
        .recommended_for_chat = true,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{ "amd-rdna4-32gb", "amd-rdna4-16gb" },
    },
    // Not in config/release/targets.json: a release policy model pins one
    // upstream file whose LFS sha256 and size are the qualified bytes
    // (`release.py upstream_check`), and this model's merged file has no
    // upstream counterpart. Qualifying it in releases needs policy support
    // for split parts and a sidecar first.
    .{
        .id = "qwen4-35b-a3b-q4k-m",
        .display_name = "Qwen4 35B-A3B Q4_K_M",
        .release_date = "2026-12-03",
        .family = "qwen4",
        .format = "gguf",
        .quantization = "Q4_K_M",
        .file_name = "Qwen4-35B-A3B-Q4_K_M.gguf",
        .homepage_url = "https://huggingface.co/Qwen/Qwen4-35B-A3B",
        .download_url = qwen4_35b_parts[0].url,
        // The merged file, as llama-gguf-split --merge writes it.
        .sha256 = "ba9bb68792a0fbe7217234c00dd7b81bd7254da29b19d282a0641cffbbf163a0",
        .size_bytes = 32_897_838_240,
        // On the R9700 with the MTP sidecar at the default context: 27.8 GiB
        // after loading, then the prefill F16 weight cache takes free memory
        // up to a 31.4 GiB peak.
        .required_vram_bytes = 31 * 1024 * 1024 * 1024,
        // The model's whole window. The Q8 cache of its first 262,144 tokens
        // stays on a 32 GB card, and a longer conversation keeps the rest in
        // system memory, up to 9.3 GiB. Where the host has less available, the
        // server starts with a shorter context
        // (native_memory_estimate.fitDefaultQwen4Context). Three codes planted
        // in a 1,015,125-token prompt were all recalled.
        .default_context_length = 1048576,
        .rocm_context_length = 1048576,
        // A 16 GB card keeps every routed expert in pinned host memory and the
        // ones used last in VRAM (loader_cuda.ExpertPool). K/V memory is taken
        // from those as a conversation grows, so the whole default costs a
        // short one nothing. Measured 2026-12-24 on an RX 9070 XT, drafting
        // on: three codes recalled from a 384,970-token prompt. More would
        // take system memory from the experts.
        .rocm_16gb_context_length = 393216,
        .recommended_for_chat = true,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{"amd-rdna4-32gb"},
        .tested_backend = .rocm,
        .split_parts = &qwen4_35b_parts,
        .mtp_sidecar = .{
            .url = "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/mtp-Qwen4-35B-A3B-Q8_0.gguf?download=true",
            .sha256 = "26cf4dec3de9cbca3ed3f5a72278b091f86ab90320d4eaffc2b1557b744f7eb2",
            .size_bytes = 2_006_806_176,
        },
        // RadixArk's DFlash2 drafter (Apache 2.0) with its tensors in Q8_0.
        .block_drafter = .{
            .url = "https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/resolve/90c21e219ee542ceaf02bb5e55adaf34688e7c56/dflash2-Qwen4-35B-A3B-Q8_0.gguf?download=true",
            .sha256 = "1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a",
            .size_bytes = 431_124_512,
        },
        // The model's own picture encoder, in F16.
        .vision = .{
            .url = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/mmproj-F16.gguf?download=true",
            .sha256 = "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6",
            .size_bytes = 899_283_200,
        },
    },
    // Community fine-tunes, kept for users who want them. They run on ROCm
    // only and are not benchmarked or recommended; their greedy output was
    // checked against the reference implementation on the R9700.
    .{
        .id = "qwen4-35b-a3b-abliterated-ud-q4k-m",
        .display_name = "Qwen4 35B-A3B Abliterated UD-Q4_K_M",
        .release_date = "2026-12-04",
        .family = "qwen4",
        .format = "gguf",
        .quantization = "UD-Q4_K_M",
        .file_name = "Qwen4-35B-A3B-abliterated-UD-Q4_K_M.gguf",
        .homepage_url = "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        .download_url = qwen4_35b_abliterated_parts[0].url,
        // The merged file, as llama-gguf-split --merge writes it. Its MTP
        // block is inside the model, so there is no sidecar.
        .sha256 = "4470edc1c0ee69b4be6e529f7a4b11a1e9dc8db9761c2c51a6de0325dd02fde6",
        .size_bytes = 35_184_586_912,
        // At the default context 29.2 GiB is held after loading, and a
        // 1,015,125-token prompt recalled three planted codes and peaked at
        // 31.49 GiB; most of the peak is the elastic F16 weight cache. At
        // 65,536 tokens (F32 KV) a 65,299-token prompt peaked at 31.52.
        .required_vram_bytes = 31 * 1024 * 1024 * 1024 + 512 * 1024 * 1024,
        .default_context_length = 1048576,
        .rocm_context_length = 1048576,
        .recommended_for_chat = false,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{"amd-rdna4-32gb"},
        .tested_backend = .rocm,
        .split_parts = &qwen4_35b_abliterated_parts,
    },
    .{
        .id = "inkling-2-mini-uncensored-ad-q4k",
        .display_name = "Inkling 2 Mini Uncensored AD-Q4_K",
        .release_date = "2026-11-20",
        .family = "inkling2",
        .format = "gguf",
        .quantization = "AD-Q4_K",
        .file_name = "Inkling-2-Mini-Uncensored-AD-Q4_K.gguf",
        .homepage_url = "https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF",
        .download_url = "https://huggingface.co/AtomicChat/Inkling-2-Mini-Uncensored-GGUF/resolve/30af1f5812a3230151f1cf1be93938dc1cb71478/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf?download=true",
        .sha256 = "36e99f1f56ca33cb356f19d7e3822938f65af1cde978ad13170238928d4c955f",
        .size_bytes = 16_525_559_776,
        // Peaked at 16.26 GiB at 4,096 tokens.
        .required_vram_bytes = 17 * 1024 * 1024 * 1024,
        .default_context_length = @import("inkling.zig").default_context_length,
        // Trained for 1,048,576. Its 8 global-attention visits keep an F16
        // cache of the whole context (8 GiB at 262,144); the sliding ones
        // keep 1,087 rows each.
        .rocm_context_length = inkling_rocm_context,
        .recommended_for_chat = false,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{"amd-rdna4-32gb"},
        // Its routed down experts are Q5_0, which the Vulkan Inkling engine rejects.
        .tested_backend = .rocm,
    },
    .{
        .id = "swift-qwen4-35b-a3b-q4k-m",
        .display_name = "Swift Qwen4 35B-A3B Q4_K_M",
        .release_date = "2026-12-07",
        .family = "qwen4",
        .format = "gguf",
        .quantization = "Q4_K_M",
        .file_name = "Swift-Qwen4-35B-A3B-Q4_K_M.gguf",
        .homepage_url = "https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF",
        .download_url = swift_qwen4_35b_parts[0].url,
        // The merged file, as llama-gguf-split --merge writes it. Its MTP
        // block is inside the model, so there is no sidecar.
        .sha256 = "1b2d9c19ebd01d0574cf1f98ab1c5f835e88f3fecf341bac3da39a89af3b1c76",
        .size_bytes = 35_184_586_784,
        // At the default context 29.2 GiB is held after loading, and a
        // 1,015,125-token prompt recalled three planted codes and peaked at
        // 31.50 GiB; most of the peak is the elastic F16 weight cache. At
        // 65,536 tokens (F32 KV) a 65,308-token prompt peaked at 31.55.
        .required_vram_bytes = 31 * 1024 * 1024 * 1024 + 576 * 1024 * 1024,
        .default_context_length = 1048576,
        .rocm_context_length = 1048576,
        .recommended_for_chat = false,
        .thinking_stable = true,
        .status = .supported,
        .tested_profiles = &.{"amd-rdna4-32gb"},
        .tested_backend = .rocm,
        .split_parts = &swift_qwen4_35b_parts,
    },
};

const qwen4_35b_parts = [_]DownloadArtifact{
    .{
        .url = "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf?download=true",
        .sha256 = "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
        .size_bytes = 10_948_032,
    },
    .{
        .url = "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf?download=true",
        .sha256 = "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
        .size_bytes = 27_989_660_224,
    },
    .{
        .url = "https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf?download=true",
        .sha256 = "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7",
        .size_bytes = 4_897_230_240,
    },
};

const qwen4_35b_abliterated_parts = [_]DownloadArtifact{
    .{
        .url = "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/8e83888d9935112e126c806a859fa32c17a6cba7/UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf?download=true",
        .sha256 = "93808e18f16e4b34ed3a40d016f1eaa4464e520ccc4b247cba1d842d71137f4a",
        .size_bytes = 23_664_328_800,
    },
    .{
        .url = "https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF/resolve/8e83888d9935112e126c806a859fa32c17a6cba7/UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf?download=true",
        .sha256 = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        .size_bytes = 11_520_258_240,
    },
};

// Part 2 is the per-layer n-gram table, byte-identical to the abliterated build's.
const swift_qwen4_35b_parts = [_]DownloadArtifact{
    .{
        .url = "https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/660ec6cb76afef682697c24d03c331ee2d9c0d05/Q4_K_M/Swift-Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf?download=true",
        .sha256 = "0ff258f1acaa79f95d713c1e2b9fdb20bbe8d149ec5928cb4d30a5882916961a",
        .size_bytes = 23_664_328_672,
    },
    .{
        .url = "https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GGUF/resolve/660ec6cb76afef682697c24d03c331ee2d9c0d05/Q4_K_M/Swift-Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf?download=true",
        .sha256 = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4",
        .size_bytes = 11_520_258_240,
    },
};

/// Look up a catalog entry by its short identifier, returning null if not found.
pub fn find(id: []const u8) ?*const CatalogEntry {
    for (&entries) |*entry| {
        if (std.mem.eql(u8, entry.id, id)) return entry;
    }
    return null;
}

fn eqlCompactAsciiCaseInsensitive(a: []const u8, b: []const u8) bool {
    var ia: usize = 0;
    var ib: usize = 0;

    while (true) {
        while (ia < a.len and !std.ascii.isAlphanumeric(a[ia])) ia += 1;
        while (ib < b.len and !std.ascii.isAlphanumeric(b[ib])) ib += 1;

        const done_a = ia >= a.len;
        const done_b = ib >= b.len;
        if (done_a or done_b) return done_a and done_b;

        if (std.ascii.toLower(a[ia]) != std.ascii.toLower(b[ib])) return false;
        ia += 1;
        ib += 1;
    }
}

/// Match a loaded model back to a catalog entry, even when it was opened from a
/// raw path instead of a managed-model id. Resolution order: managed id → parent
/// directory name (for managed-cache `model.gguf` paths) → file-name exact match
/// → file-name compact-case-insensitive match → display-name fuzzy match.
/// @param managed_id Optional catalog id previously recorded for this model; tried first.
/// @param model_path Absolute filesystem path to the GGUF file being loaded.
/// @param display_name Human-readable name used as a last-resort fuzzy key.
/// @returns Pointer into `entries`, or null when no catalog entry matches.
pub fn findForLoadedModel(managed_id: ?[]const u8, model_path: []const u8, display_name: []const u8) ?*const CatalogEntry {
    if (managed_id) |id| {
        if (find(id)) |entry| return entry;
    }

    const base_name = std.fs.path.basename(model_path);
    if (std.mem.eql(u8, base_name, "model.gguf")) {
        if (std.fs.path.dirname(model_path)) |parent_path| {
            const parent_name = std.fs.path.basename(parent_path);
            if (find(parent_name)) |entry| return entry;
        }
    }

    for (&entries) |*entry| {
        if (std.mem.eql(u8, base_name, entry.file_name) or eqlCompactAsciiCaseInsensitive(base_name, entry.file_name)) {
            return entry;
        }
        if (eqlCompactAsciiCaseInsensitive(display_name, entry.display_name) or
            eqlCompactAsciiCaseInsensitive(display_name, entry.file_name))
        {
            return entry;
        }
    }

    return null;
}

/// Map a detected Vulkan GPU configuration to its catalog profile string.
/// RDNA4 is split by VRAM tier (≥28 GiB → "amd-rdna4-32gb", ≥14 GiB →
/// "amd-rdna4-16gb", otherwise "amd-rdna4-small"); RDNA3 is split by VRAM
/// tier (≥14 GiB → "amd-rdna3-16gb", otherwise "amd-rdna3-small"); all
/// other vendors map to a single string each.
/// @param config GPU vendor/VRAM description produced by `gpu_detect`.
/// @returns Catalog profile key that can be matched against `CatalogEntry.tested_profiles`.
pub fn profileForGpu(config: gpu_detect.GpuConfig) []const u8 {
    return switch (config.vendor) {
        .amd_rdna4 => rdna4VramProfile(@as(u64, config.vram_mb) * 1024 * 1024),
        .amd_rdna4_apu => "amd-rdna4-apu",
        .amd_rdna3 => if (config.vram_mb >= 14 * 1024) "amd-rdna3-16gb" else "amd-rdna3-small",
        .amd_other => "amd-other",
        .nvidia => "nvidia",
        .intel_arc_xe2 => "intel-arc",
        .intel_arc => "intel-arc",
        .unknown => "unknown",
    };
}

fn rdna4VramProfile(total_vram_bytes: u64) []const u8 {
    // Preserve the existing Vulkan sizing buckets across native ROCm probes.
    // These are catalog fit classes, not certificates for additional boards;
    // release qualification separately checks the actual GPU and archive.
    return if (total_vram_bytes >= 28 * 1024 * 1024 * 1024)
        "amd-rdna4-32gb"
    else if (total_vram_bytes >= 14 * 1024 * 1024 * 1024)
        "amd-rdna4-16gb"
    else
        "amd-rdna4-small";
}

/// Return the catalog profile string for Apple Silicon Metal devices.
pub fn profileForMetal() []const u8 {
    return apple_silicon_profile;
}

/// Derive a ROCm catalog profile from the native gfx target and total VRAM.
/// Only the known RDNA4 targets are mapped; other AMD hardware stays unqualified.
/// The fit budget may use free memory, but GPU identity must use total memory.
pub fn profileForRocm(arch: []const u8, total_vram_bytes: u64) []const u8 {
    const base = arch[0 .. std.mem.indexOfScalar(u8, arch, ':') orelse arch.len];
    if (std.mem.eql(u8, base, "gfx1200") or std.mem.eql(u8, base, "gfx1201")) {
        return rdna4VramProfile(total_vram_bytes);
    }
    return "amd-other";
}

/// Shared GPU profile string used for all NVIDIA (CUDA) devices.
pub const nvidia_cuda_profile = "nvidia-cuda";

/// Return the catalog profile string for NVIDIA CUDA devices. The CUDA backend
/// does not split by VRAM tier the way Vulkan/RDNA4 does — fit is decided by the
/// live `freeMemory()` budget — so a single profile string is sufficient.
pub fn profileForCuda() []const u8 {
    return nvidia_cuda_profile;
}

/// Return whether the entry has been tested on the given GPU profile.
/// @param entry Catalog entry to check.
/// @param profile Profile string such as `"amd-rdna4-32gb"` or `apple_silicon_profile`.
/// @returns true if `profile` appears in `entry.tested_profiles`.
pub fn supportsProfile(entry: CatalogEntry, profile: []const u8) bool {
    for (entry.tested_profiles) |tested| {
        if (std.mem.eql(u8, tested, profile)) return true;
    }
    return false;
}

/// Whether this entry's recorded qualification covers the selected backend.
/// Explicit preview model loads still use the runtime's architecture checks.
pub fn supportsBackend(entry: CatalogEntry, backend: CatalogBackend) bool {
    if (entry.tested_backend) |tested| return tested == backend;
    if (std.mem.eql(u8, entry.family, "inkling2")) return backend == .rocm or backend == .vulkan;
    return true;
}

/// Require both the GPU profile and the backend of its qualification evidence.
pub fn supportsProfileForBackend(entry: CatalogEntry, profile: []const u8, backend: CatalogBackend) bool {
    return supportsBackend(entry, backend) and
        (supportsProfile(entry, profile) or rocm16GbContext(entry, profile, backend) != null);
}

/// Context a native runtime gives this entry when the operator sets none: on
/// ROCm the entry's `rocm_context_length`, else null for the runtime's
/// 2,048-token default. CUDA keeps 2,048 for every model: no entry's long
/// context is qualified there, and its KV cache is F32 only.
pub fn nativeDefaultContext(entry: CatalogEntry, backend: CatalogBackend) ?u32 {
    return if (backend == .rocm) entry.rocm_context_length else null;
}

pub fn rocm16GbContext(entry: CatalogEntry, profile: []const u8, backend: CatalogBackend) ?u32 {
    if (backend != .rocm or !std.mem.eql(u8, profile, "amd-rdna4-16gb")) return null;
    return entry.rocm_16gb_context_length;
}

/// The context a 16 GB ROCm board starts from with a file of `file_bytes` for
/// `entry`. Muse Glimmer's is the longest that fits beside the file it was
/// measured with, and nothing fits it to the card at load. A larger file, such
/// as the 1.0 weights an earlier version installed under the same id, starts
/// from the entry's `default_context_length`.
pub fn rocm16GbFileContext(entry: CatalogEntry, file_bytes: u64) ?u32 {
    const tested = entry.rocm_16gb_context_length orelse return null;
    if (entryArchitecture(entry) == .muse_glimmer and file_bytes > entry.size_bytes) return @min(tested, entry.default_context_length);
    return tested;
}

/// Return whether the model's VRAM requirement fits within the given budget
/// without enabling MoE offload. Strict — does not consider the offload escape
/// hatch. Use `fitState` for the offload-aware tri-state assessment.
pub fn fitsGpu(entry: CatalogEntry, vram_budget_bytes: u64) bool {
    return entry.required_vram_bytes <= vram_budget_bytes;
}

/// VRAM required when MoE expert tensors are offloaded to host RAM. Equal to
/// `required_vram_bytes` for dense models (no offloadable tensors).
pub fn requiredVramWithOffload(entry: CatalogEntry) u64 {
    if (entry.offloadable_vram_bytes >= entry.required_vram_bytes) return 0;
    return entry.required_vram_bytes - entry.offloadable_vram_bytes;
}

/// Tri-state fit assessment that distinguishes "fits as-is" from "fits only
/// with `ZINC_OFFLOAD_MOE_EXPERTS=1`". Use this to surface the offload escape
/// hatch to users when a model would otherwise look unsupported.
pub fn fitState(entry: CatalogEntry, vram_budget_bytes: u64) FitState {
    if (entry.required_vram_bytes <= vram_budget_bytes) return .fits;
    if (entry.offloadable_vram_bytes > 0 and requiredVramWithOffload(entry) <= vram_budget_bytes) return .fits_with_offload;
    return .does_not_fit;
}

/// Return true when the model needs `ZINC_OFFLOAD_MOE_EXPERTS=1` to fit
/// (does not fit by itself but does fit with offload enabled).
pub fn requiresOffloadToFit(entry: CatalogEntry, vram_budget_bytes: u64) bool {
    return fitState(entry, vram_budget_bytes) == .fits_with_offload;
}

/// Return whether the model is both tested on the given profile and fits in VRAM
/// without MoE offload. Equivalent to `supportsProfile and fitsGpu`.
/// @param entry Catalog entry to evaluate.
/// @param profile Detected GPU profile string (e.g. from `profileForGpu`).
/// @param vram_budget_bytes Available VRAM budget in bytes.
/// @returns true only when both conditions hold; does not consider offload.
pub fn supportedOnCurrentGpu(entry: CatalogEntry, profile: []const u8, vram_budget_bytes: u64) bool {
    return supportsProfile(entry, profile) and fitsGpu(entry, vram_budget_bytes);
}

/// Map a catalog family string to the GGUF architecture string that models in
/// that family use. Returns null for unrecognized families — the caller should
/// treat that as an error (a catalog entry with no known architecture mapping).
/// Note that Qwen 3.5, 3.6, and 3.8 all map to `"qwen35"` because their GGUFs
/// declare the SSM+attention hybrid text architecture under that name.
/// @param family Value of `CatalogEntry.family` (e.g. `"gemma4"`, `"qwen3.6"`).
/// @returns GGUF architecture identifier, or null if the family is not recognized.
pub fn ggufArchForFamily(family: []const u8) ?[]const u8 {
    const families = .{
        .{ "qwen3.8", "qwen35" },
        .{ "muse-glimmer", "muse-glimmer" },
        .{ "qwen3.6", "qwen35" },
        // Qwen 3.5 is a dense SSM+attention hybrid (the GGUF declares the
        // "qwen35" architecture), the same family ZINC drives for Qwen 3.6 —
        // not a plain transformer.
        .{ "qwen3.5", "qwen35" },
        .{ "qwen3", "qwen3" },
        .{ "qwen2.5", "qwen2" },
        .{ "qwen2", "qwen2" },
        .{ "mistral", "mistral" },
        .{ "gemma4", "gemma4" },
        .{ "gemma2", "gemma2" },
        .{ "gemma", "gemma" },
        .{ "mamba", "mamba" },
        .{ "jamba", "jamba" },
        .{ "inkling2", @import("inkling.zig").architecture },
        .{ "qwen4", @import("qwen4.zig").architecture },
    };
    inline for (families) |pair| {
        if (std.mem.eql(u8, family, pair[0])) return pair[1];
    }
    return null;
}

/// Runtime architecture of a catalog entry, derived from its family through the
/// same GGUF architecture string the loader parses. Null for an unmapped family.
pub fn entryArchitecture(entry: CatalogEntry) ?Architecture {
    const arch = model_config.parseArchitecture(ggufArchForFamily(entry.family) orelse return null);
    return if (arch == .unknown) null else arch;
}

/// Whether a build for `backend` has a forward path for `arch` at all. This is
/// load capability, not GPU qualification (see `supportsProfileForBackend`).
/// It summarizes the runtime gates and must stay in step with them:
/// - ROCm/CUDA: `AcceleratorManager.validate` in main.zig calls this. The native
///   forwards cover the Qwen hybrid family, Gemma and Muse Glimmer; only ROCm
///   has the Inkling loop and Qwen4 forwards.
/// - Vulkan: `architecture.buildDecodeGraphDetailed` rejects Qwen4; Inkling has
///   its own loop engine (`compute/vulkan_inference.zig`).
/// - Metal: `loader_metal.zig` rejects Inkling, and there is no Metal Qwen4 forward.
pub fn backendLoadsArchitecture(backend: CatalogBackend, arch: Architecture) bool {
    return switch (arch) {
        .unknown => false,
        .qwen35, .qwen2_moe, .gemma, .muse_glimmer => true,
        .mistral, .qwen2, .mamba, .jamba, .gpt_oss => backend == .vulkan or backend == .metal,
        .inkling2_loop => backend == .rocm or backend == .vulkan,
        .qwen4 => backend == .rocm,
    };
}

/// Whether a build for `backend` can load this entry at all, whatever the GPU.
/// An entry whose architecture is unknown here is left to the loader.
pub fn backendLoadsEntry(entry: CatalogEntry, backend: CatalogBackend) bool {
    const arch = entryArchitecture(entry) orelse return true;
    return backendLoadsArchitecture(backend, arch);
}

test "every catalog entry maps to a supported architecture" {
    const config_mod = @import("config.zig");
    for (&entries) |entry| {
        const gguf_arch = ggufArchForFamily(entry.family) orelse {
            std.debug.print("FAIL: catalog entry '{s}' has family '{s}' with no known GGUF architecture mapping\n", .{ entry.id, entry.family });
            return error.TestExpectedEqual;
        };
        const arch = config_mod.parseArchitecture(gguf_arch);
        if (arch == .unknown) {
            std.debug.print("FAIL: catalog entry '{s}' (family '{s}') maps to GGUF arch '{s}' which parseArchitecture returns .unknown\n", .{ entry.id, entry.family, gguf_arch });
            return error.TestExpectedEqual;
        }
    }
}

test "a backend qualified for an entry can always load its architecture" {
    const backends = [_]CatalogBackend{ .vulkan, .metal, .cuda, .rocm };
    for (&entries) |entry| {
        var loadable_somewhere = false;
        for (backends) |backend| {
            const loads = backendLoadsEntry(entry, backend);
            loadable_somewhere = loadable_somewhere or loads;
            if (supportsBackend(entry, backend) and !loads) {
                std.debug.print("FAIL: '{s}' is qualified for {s}, which cannot load its architecture\n", .{ entry.id, @tagName(backend) });
                return error.TestExpectedEqual;
            }
        }
        try std.testing.expect(loadable_somewhere);
    }
}

test "backend load capability follows the entry architecture, not its id" {
    const Case = struct { id: []const u8, vulkan: bool, metal: bool, cuda: bool, rocm: bool };
    const cases = [_]Case{
        .{ .id = "qwen4-35b-a3b-q4k-m", .vulkan = false, .metal = false, .cuda = false, .rocm = true },
        .{ .id = "inkling-2-mini-q4-0", .vulkan = true, .metal = false, .cuda = false, .rocm = true },
        // Plain Qwen3 (the `qwen2` runtime architecture) has no native forward.
        .{ .id = "qwen35-9b-q4k-m", .vulkan = true, .metal = true, .cuda = true, .rocm = true },
        .{ .id = "gemma4-26b-a4b-q4k-m", .vulkan = true, .metal = true, .cuda = true, .rocm = true },
        .{ .id = "muse-glimmer-30b-q4k-m", .vulkan = true, .metal = true, .cuda = true, .rocm = true },
    };
    for (cases) |case| {
        const entry = (find(case.id) orelse return error.TestExpectedEqual).*;
        try std.testing.expectEqual(case.vulkan, backendLoadsEntry(entry, .vulkan));
        try std.testing.expectEqual(case.metal, backendLoadsEntry(entry, .metal));
        try std.testing.expectEqual(case.cuda, backendLoadsEntry(entry, .cuda));
        try std.testing.expectEqual(case.rocm, backendLoadsEntry(entry, .rocm));
    }
    // A future Qwen4 checkpoint inherits the refusal through its family alone.
    var future = find("qwen35-9b-q4k-m").?.*;
    future.id = "qwen4-9b-future";
    future.family = "qwen4";
    try std.testing.expectEqual(@as(?Architecture, .qwen4), entryArchitecture(future));
    try std.testing.expect(!backendLoadsEntry(future, .vulkan) and backendLoadsEntry(future, .rocm));
    // An unmapped family is left to the loader rather than refused.
    future.family = "not-a-family";
    try std.testing.expect(entryArchitecture(future) == null);
    try std.testing.expect(backendLoadsEntry(future, .metal));
    for ([_]CatalogBackend{ .vulkan, .metal, .cuda, .rocm }) |backend|
        try std.testing.expect(!backendLoadsArchitecture(backend, .unknown));
}

test "catalog IDs are unique" {
    for (&entries, 0..) |a, i| {
        for (entries[i + 1 ..]) |b| {
            if (std.mem.eql(u8, a.id, b.id)) {
                std.debug.print("FAIL: duplicate catalog ID '{s}'\n", .{a.id});
                return error.TestExpectedEqual;
            }
        }
    }
}

test "find returns null for unknown model" {
    try std.testing.expect(find("nonexistent-model-id") == null);
}

test "find returns known entry" {
    const entry = find("qwen35-9b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("Qwen 3.5 9B Q4_K_M", entry.display_name);
    try std.testing.expectEqualStrings("2026-02-28", entry.release_date);
}

test "Qwen4 replaces the retired Qwen3.6 35B-A3B entry" {
    try std.testing.expect(find("qwen36-35b-a3b-q4k-xl") == null);
    try std.testing.expect(find("qwen4-35b-a3b-q4k-m") != null);
}

test "ROCm profiles use AMD gfx identity and total VRAM rather than CUDA or free memory" {
    try std.testing.expectEqualStrings("amd-rdna4-32gb", profileForRocm("gfx1201", 32 * 1024 * 1024 * 1024));
    try std.testing.expectEqualStrings("amd-rdna4-32gb", profileForRocm("gfx1201:sramecc-:xnack-", 32 * 1024 * 1024 * 1024));
    try std.testing.expectEqualStrings("amd-rdna4-16gb", profileForRocm("gfx1201", 16 * 1024 * 1024 * 1024));
    try std.testing.expectEqualStrings("amd-rdna4-small", profileForRocm("gfx1200", 8 * 1024 * 1024 * 1024));
    for ([_][]const u8{ "gfx1100", "gfx1151", "gfx12010", "sm_120", "" }) |arch| {
        try std.testing.expectEqualStrings("amd-other", profileForRocm(arch, 32 * 1024 * 1024 * 1024));
    }
}

test "ROCm and Vulkan retain identical RDNA4 sizing boundaries" {
    const gib: u64 = 1024 * 1024 * 1024;
    try std.testing.expectEqualStrings("amd-rdna4-small", profileForRocm("gfx1201", 14 * gib - 1));
    try std.testing.expectEqualStrings("amd-rdna4-16gb", profileForRocm("gfx1201", 14 * gib));
    try std.testing.expectEqualStrings("amd-rdna4-16gb", profileForRocm("gfx1201", 24 * gib));
    try std.testing.expectEqualStrings("amd-rdna4-16gb", profileForRocm("gfx1201", 28 * gib - 1));
    try std.testing.expectEqualStrings("amd-rdna4-32gb", profileForRocm("gfx1201", 28 * gib));
    try std.testing.expectEqualStrings("amd-rdna4-32gb", profileForRocm("gfx1201", 32624 * 1024 * 1024));
    var config = std.mem.zeroes(gpu_detect.GpuConfig);
    config.vendor = .amd_rdna4;
    for ([_]u32{ 14335, 14336, 24576, 28671, 28672, 32624 }) |mb| {
        config.vram_mb = mb;
        try std.testing.expectEqualStrings(profileForGpu(config), profileForRocm("gfx1201", @as(u64, mb) * 1024 * 1024));
    }
}

test "find returns qwen3.6 27b dense entry" {
    const entry = find("qwen36-27b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("Qwen3.6 27B Dense Q4_K_M", entry.display_name);
    try std.testing.expectEqualStrings("2026-04-22", entry.release_date);
    try std.testing.expectEqualStrings("qwen3.6", entry.family);
    try std.testing.expectEqualStrings("Qwen3.6-27B-Q4_K_M.gguf", entry.file_name);
    try std.testing.expect(entry.recommended_for_chat);
    try std.testing.expect(entry.thinking_stable);
    try std.testing.expect(entry.status == .experimental);
}

test "find returns qwen3.8 27b dense entry" {
    const entry = find("qwen38-27b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("Qwen3.8 27B Dense Q4_K_M", entry.display_name);
    try std.testing.expectEqualStrings("2026-08-14", entry.release_date);
    try std.testing.expectEqualStrings("qwen3.8", entry.family);
    try std.testing.expectEqualStrings("Qwen3.8-27B-Q4_K_M.gguf", entry.file_name);
    try std.testing.expectEqualStrings("7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169", entry.sha256);
    try std.testing.expectEqual(@as(u64, 17_106_775_008), entry.size_bytes);
    try std.testing.expect(entry.recommended_for_chat);
    try std.testing.expect(entry.thinking_stable);
    try std.testing.expect(entry.status == .supported);
    try std.testing.expect(supportsProfile(entry.*, "amd-rdna4-32gb"));
    try std.testing.expect(supportsProfile(entry.*, apple_silicon_profile));
}

test "the existing release matrix remains selectable on an Intel Vulkan 32 GB board" {
    // The CLI and model manager reject models without a matching profile even
    // when native inference qualification passed. Keep the complete 0.1.0 Intel
    // matrix available, including Qwen 3.8's ordinary-decode qualification.
    // See docs/INTEL_OPENCODE_VALIDATION.md for the frozen package evidence.
    // Iterate the catalog so newly added models cannot evade this contract by
    // being absent from a second, independently maintained list of model IDs.
    for (entries) |entry| {
        // Inkling is AMD-qualified and Muse's managed build is ROCm-qualified.
        if (std.mem.eql(u8, entry.family, "inkling2") or entry.tested_backend == .rocm) continue;
        if (!supportsProfileForBackend(entry, "intel-arc", .vulkan)) {
            std.debug.print("FAIL: managed Intel Vulkan model '{s}' is unavailable in the catalog\n", .{entry.id});
            return error.TestExpectedEqual;
        }
        try std.testing.expect(entry.status != .hidden and entry.status != .deprecated);
        try std.testing.expect(fitState(entry, 32 * 1024 * 1024 * 1024) == .fits);
    }
}

test "16 GB qualification is scoped to ROCm and the tested checkpoints" {
    const qwen = find("qwen38-27b-q4k-m").?.*;
    const muse = find("muse-glimmer-30b-q4k-m").?.*;
    const small = find("qwen35-9b-q4k-m").?.*;
    const qwen4 = find("qwen4-35b-a3b-q4k-m").?.*;
    for ([_]CatalogEntry{ qwen, muse, qwen4 }, [_]u32{ 12288, 262144, 393216 }) |entry, context| {
        try std.testing.expect(supportsProfileForBackend(entry, "amd-rdna4-16gb", .rocm));
        try std.testing.expect(!supportsProfileForBackend(entry, "amd-rdna4-16gb", .vulkan));
        try std.testing.expectEqual(@as(?u32, context), rocm16GbContext(entry, "amd-rdna4-16gb", .rocm));
        try std.testing.expect(rocm16GbContext(entry, "amd-rdna4-32gb", .rocm) == null);
    }
    try std.testing.expect(rocm16GbContext(small, "amd-rdna4-16gb", .rocm) == null);
    // An installed Glimmer 1.0 is 1 GiB larger than 1.5: no room for its context.
    try std.testing.expectEqual(@as(?u32, 262144), rocm16GbFileContext(muse, muse.size_bytes));
    try std.testing.expectEqual(@as(?u32, 2048), rocm16GbFileContext(muse, 16_756_683_904));
    // Qwen4's experts and K/V rows share what is left of the card.
    try std.testing.expectEqual(@as(?u32, 393216), rocm16GbFileContext(qwen4, qwen4.size_bytes + 1));
    try std.testing.expect(rocm16GbFileContext(small, small.size_bytes) == null);
}

test "Qwen4 35B-A3B is a ROCm-qualified split download with an MTP sidecar and a block drafter" {
    const entry = find("qwen4-35b-a3b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("qwen4exp", ggufArchForFamily(entry.family).?);
    try std.testing.expect(entry.status == .supported and entry.recommended_for_chat);
    try std.testing.expect(supportsProfileForBackend(entry.*, "amd-rdna4-32gb", .rocm));
    for ([_]CatalogBackend{ .vulkan, .metal, .cuda }) |backend|
        try std.testing.expect(!supportsBackend(entry.*, backend));
    try std.testing.expectEqual(@as(?u32, 393216), rocm16GbContext(entry.*, "amd-rdna4-16gb", .rocm));
    try std.testing.expectEqual(@as(?u32, 1048576), nativeDefaultContext(entry.*, .rocm));
    try std.testing.expectEqual(@as(usize, 3), entry.split_parts.len);
    try std.testing.expectEqualStrings(entry.split_parts[0].url, entry.download_url);
    for (entry.split_parts, 1..) |part, i| {
        var name_buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "-{d:0>5}-of-00003.gguf", .{i});
        try std.testing.expect(std.mem.indexOf(u8, part.url, name) != null);
        try std.testing.expectEqual(@as(usize, 64), part.sha256.len);
    }
    // The merged file holds every part's tensor bytes plus one combined header.
    var parts_total: u64 = 0;
    for (entry.split_parts) |part| parts_total += part.size_bytes;
    try std.testing.expect(entry.size_bytes < parts_total and entry.size_bytes > parts_total - entry.split_parts[0].size_bytes);
    const companions = entry.companions();
    try std.testing.expectEqualStrings(mtp_sidecar_file_name, companions[0].?.file_name);
    try std.testing.expectEqualStrings(block_drafter_file_name, companions[1].?.file_name);
    try std.testing.expectEqualStrings(vision_file_name, companions[2].?.file_name);
    for (companions) |companion| try std.testing.expectEqual(@as(usize, 64), companion.?.artifact.sha256.len);
    // Installed as <id>/model.gguf; a by-path file with the upstream merged name also matches.
    try std.testing.expectEqualStrings(entry.id, findForLoadedModel(null, "/cache/models/qwen4-35b-a3b-q4k-m/model.gguf", "").?.id);
    try std.testing.expectEqualStrings(entry.id, findForLoadedModel(null, "/models/Qwen4-35B-A3B-Q4_K_M.gguf", "").?.id);
}

test "community Qwen4 and Inkling fine-tunes are ROCm-only and not recommended" {
    const abliterated = find("qwen4-35b-a3b-abliterated-ud-q4k-m") orelse return error.TestExpectedEqual;
    const uncensored = find("inkling-2-mini-uncensored-ad-q4k") orelse return error.TestExpectedEqual;
    const swift = find("swift-qwen4-35b-a3b-q4k-m") orelse return error.TestExpectedEqual;
    for ([_]*const CatalogEntry{ abliterated, uncensored, swift }) |entry| {
        try std.testing.expect(entry.status == .supported and !entry.recommended_for_chat);
        try std.testing.expect(supportsProfileForBackend(entry.*, "amd-rdna4-32gb", .rocm));
        for ([_]CatalogBackend{ .vulkan, .metal, .cuda }) |backend|
            try std.testing.expect(!supportsBackend(entry.*, backend));
        try std.testing.expect(fitState(entry.*, 34_208_743_424) == .fits);
        for (entry.companions()) |companion| try std.testing.expect(companion == null);
    }
    // The Q4_0 Inkling stays qualified on Vulkan.
    try std.testing.expect(supportsBackend(find("inkling-2-mini-q4-0").?.*, .vulkan));
    for ([_]*const CatalogEntry{ abliterated, swift }) |entry| {
        try std.testing.expectEqual(@as(?u32, 1048576), nativeDefaultContext(entry.*, .rocm));
        try std.testing.expectEqual(@as(usize, 2), entry.split_parts.len);
        try std.testing.expectEqualStrings(entry.split_parts[0].url, entry.download_url);
        var parts_total: u64 = 0;
        for (entry.split_parts, 1..) |part, i| {
            var name_buf: [64]u8 = undefined;
            const name = try std.fmt.bufPrint(&name_buf, "-{d:0>5}-of-00002.gguf", .{i});
            try std.testing.expect(std.mem.indexOf(u8, part.url, name) != null);
            parts_total += part.size_bytes;
        }
        try std.testing.expect(entry.size_bytes < parts_total and entry.size_bytes > parts_total - entry.split_parts[0].size_bytes);
    }
    try std.testing.expectEqualStrings(abliterated.id, findForLoadedModel(null, "/models/Qwen4-35B-A3B-abliterated-UD-Q4_K_M.gguf", "").?.id);
    // Swift's upstream name ends with the base model's file name; it must not load as the base.
    try std.testing.expectEqualStrings(swift.id, findForLoadedModel(null, "/models/Swift-Qwen4-35B-A3B-Q4_K_M.gguf", "").?.id);
    try std.testing.expectEqualStrings(swift.id, findForLoadedModel(null, "/cache/models/swift-qwen4-35b-a3b-q4k-m/model.gguf", "").?.id);
    try std.testing.expectEqualStrings("qwen4-35b-a3b-q4k-m", findForLoadedModel(null, "/models/Qwen4-35B-A3B-Q4_K_M.gguf", "").?.id);
    try std.testing.expectEqualStrings(uncensored.id, findForLoadedModel(null, "/models/Inkling-2-Mini-Uncensored-AD-Q4_K.gguf", "").?.id);
}

test "native default contexts are ROCm-only and multiples of 4,096 tokens" {
    for (entries) |entry| {
        try std.testing.expectEqual(entry.rocm_context_length, nativeDefaultContext(entry, .rocm));
        for ([_]CatalogBackend{ .vulkan, .metal, .cuda }) |backend|
            try std.testing.expect(nativeDefaultContext(entry, backend) == null);
        const native = entry.rocm_context_length orelse continue;
        try std.testing.expect(native % 4096 == 0 and supportsBackend(entry, .rocm));
    }
    for ([_][]const u8{ "inkling-2-mini-q4-0", "inkling-2-mini-uncensored-ad-q4k" }) |id|
        try std.testing.expectEqual(@as(?u32, 262144), nativeDefaultContext(find(id).?.*, .rocm));
    // Gemma 4 serves its trained length, fitted to the card, and Muse Glimmer
    // 1.5 what each of four slots gets: it is trained for 1,048,576.
    try std.testing.expectEqual(@as(?u32, 262144), nativeDefaultContext(find("gemma4-31b-q4k-m").?.*, .rocm));
    try std.testing.expectEqual(@as(?u32, 262144), nativeDefaultContext(find("gemma4-26b-a4b-q4k-m").?.*, .rocm));
    try std.testing.expectEqual(@as(?u32, 262144), nativeDefaultContext(find("muse-glimmer-30b-q4k-m").?.*, .rocm));
}

test "qwen3.6 family reuses qwen35 gguf architecture mapping" {
    try std.testing.expectEqualStrings("qwen35", ggufArchForFamily("qwen3.6") orelse return error.TestExpectedEqual);
}

test "qwen3.8 family reuses qwen35 gguf architecture mapping" {
    try std.testing.expectEqualStrings("qwen35", ggufArchForFamily("qwen3.8") orelse return error.TestExpectedEqual);
}

test "findForLoadedModel matches managed-cache qwen4 path" {
    const entry = findForLoadedModel(
        null,
        "/Users/test/Library/Caches/zinc/models/models/qwen4-35b-a3b-q4k-m/model.gguf",
        "model",
    ) orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("qwen4-35b-a3b-q4k-m", entry.id);
}

test "findForLoadedModel matches raw filename and loose display name" {
    const by_file = findForLoadedModel(
        null,
        "/tmp/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf",
        "gemma-4-26B-A4B-it-UD-Q4_K_M",
    ) orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("gemma4-26b-a4b-q4k-m", by_file.id);
    const by_name = findForLoadedModel(
        null,
        "/tmp/renamed.gguf",
        "Gemma 4 26B A4B MoE Q4 K M",
    ) orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("gemma4-26b-a4b-q4k-m", by_name.id);
}

test "findForLoadedModel matches qwen36 27b dense filename" {
    const entry = findForLoadedModel(
        null,
        "/root/models/Qwen3.6-27B-Q4_K_M.gguf",
        "Qwen3.6 27B Q4 K M",
    ) orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("qwen36-27b-q4k-m", entry.id);
}

test "findForLoadedModel matches qwen38 27b dense filename" {
    const entry = findForLoadedModel(
        null,
        "/root/models/Qwen3.8-27B-Q4_K_M.gguf",
        "Qwen3.8 27B Q4 K M",
    ) orelse return error.TestExpectedEqual;
    try std.testing.expectEqualStrings("qwen38-27b-q4k-m", entry.id);
}

test "profileForGpu maps RDNA4 32 GB boards" {
    const config = gpu_detect.GpuConfig{
        .vendor = .amd_rdna4,
        .device_name = undefined,
        .device_name_len = 0,
        .vram_mb = 32624,
        .bandwidth_gbps = 576,
        .compute_units = 64,
        .wave_size = 64,
        .coopmat_support = true,
        .l1_cache_kb = 32,
        .l2_cache_mb = 6,
        .max_workgroup_size = 1024,
        .dmmv_workgroup_size = 64,
        .dmmv_rows_per_workgroup = 2,
        .matmul_tile_m = 16,
        .matmul_tile_n = 16,
        .flash_attn_block_size = 256,
    };
    try std.testing.expectEqualStrings("amd-rdna4-32gb", profileForGpu(config));
}

test "profileForMetal returns apple silicon profile" {
    try std.testing.expectEqualStrings(apple_silicon_profile, profileForMetal());
}

test "fitsGpu compares against required vram" {
    const entry = find("qwen4-35b-a3b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expect(fitsGpu(entry.*, 32 * 1024 * 1024 * 1024));
    try std.testing.expect(!fitsGpu(entry.*, 24 * 1024 * 1024 * 1024));
}

test "fitState distinguishes fits, fits_with_offload, does_not_fit" {
    const moe = find("gemma4-26b-a4b-q4k-m") orelse return error.TestExpectedEqual;
    // 32 GiB: fits everything, no offload needed.
    try std.testing.expectEqual(FitState.fits, fitState(moe.*, 32 * 1024 * 1024 * 1024));
    // 8 GiB: doesn't fit straight (needs 16 GiB) but fits with offload (5 GiB).
    try std.testing.expectEqual(FitState.fits_with_offload, fitState(moe.*, 8 * 1024 * 1024 * 1024));
    // 2 GiB: too small even with offload.
    try std.testing.expectEqual(FitState.does_not_fit, fitState(moe.*, 2 * 1024 * 1024 * 1024));
}

test "fitState for dense model never returns fits_with_offload" {
    const dense = find("qwen35-9b-q4k-m") orelse return error.TestExpectedEqual;
    // Fits in 8 GiB.
    try std.testing.expectEqual(FitState.fits, fitState(dense.*, 8 * 1024 * 1024 * 1024));
    // Doesn't fit in 4 GiB and can't be helped by offload (no expert tensors).
    try std.testing.expectEqual(FitState.does_not_fit, fitState(dense.*, 4 * 1024 * 1024 * 1024));
}

test "requiresOffloadToFit only true when straight fit fails but offload fits" {
    const moe = find("gemma4-26b-a4b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expect(!requiresOffloadToFit(moe.*, 32 * 1024 * 1024 * 1024)); // straight fit
    try std.testing.expect(requiresOffloadToFit(moe.*, 8 * 1024 * 1024 * 1024)); // offload-only
    try std.testing.expect(!requiresOffloadToFit(moe.*, 2 * 1024 * 1024 * 1024)); // too small either way
}

test "requiredVramWithOffload subtracts offloadable share" {
    const moe = find("gemma4-26b-a4b-q4k-m") orelse return error.TestExpectedEqual;
    const without = moe.required_vram_bytes;
    const with = requiredVramWithOffload(moe.*);
    try std.testing.expect(with < without);
    try std.testing.expectEqual(without - moe.offloadable_vram_bytes, with);
}

test "requiredVramWithOffload returns required_vram_bytes for dense models" {
    const dense = find("qwen35-9b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expectEqual(dense.required_vram_bytes, requiredVramWithOffload(dense.*));
}

test "supportedOnCurrentGpu requires both tested profile and fit" {
    const entry = find("qwen4-35b-a3b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expect(supportedOnCurrentGpu(entry.*, "amd-rdna4-32gb", 32 * 1024 * 1024 * 1024));
    try std.testing.expect(!supportedOnCurrentGpu(entry.*, "amd-rdna4-16gb", 32 * 1024 * 1024 * 1024));
    try std.testing.expect(!supportedOnCurrentGpu(entry.*, "amd-rdna4-32gb", 24 * 1024 * 1024 * 1024));
}

test "qwen3.8 27b is visible on validated RDNA and Apple Silicon profiles" {
    const entry = find("qwen38-27b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expect(entry.status == .supported);
    try std.testing.expect(supportedOnCurrentGpu(entry.*, "amd-rdna4-32gb", 32 * 1024 * 1024 * 1024));
    try std.testing.expect(!supportedOnCurrentGpu(entry.*, "amd-rdna4-16gb", 32 * 1024 * 1024 * 1024));
    try std.testing.expect(supportedOnCurrentGpu(entry.*, apple_silicon_profile, 32 * 1024 * 1024 * 1024));
}

test "qwen thinking stability flags track validated chat behavior" {
    const qwen3 = find("qwen35-9b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expect(qwen3.recommended_for_chat);
    try std.testing.expect(qwen3.thinking_stable);

    const qwen4 = find("qwen4-35b-a3b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expect(qwen4.recommended_for_chat);
    try std.testing.expect(qwen4.thinking_stable);

    const qwen36_dense = find("qwen36-27b-q4k-m") orelse return error.TestExpectedEqual;
    try std.testing.expect(qwen36_dense.thinking_stable);
}

test "supported chat-recommended qwen entries expose validated thinking toggles" {
    // A chat recommendation requires the existing validated thinking path.
    // Inference-only entries carry a separate, narrower qualification.
    for (&entries) |entry| {
        if (entry.status == .supported and entry.recommended_for_chat and std.mem.startsWith(u8, entry.family, "qwen")) {
            try std.testing.expect(entry.thinking_stable);
        }
    }
}

test "inference support does not imply validated chat or thinking" {
    // Successful native inference cannot promote a model's chat/thinking
    // quality. Keep those recommendations tied to their own evidence.
    for (&entries) |entry| {
        if (entry.status == .supported and !entry.thinking_stable) {
            // Native inference checks can pass even when reasoning/coding
            // outcomes do not justify recommendations.
            try std.testing.expect(!entry.recommended_for_chat);
        }
    }
}

test "Inkling 2 Mini is listed for both validated RDNA4 memory tiers" {
    const entry = find("inkling-2-mini-q4-0") orelse return error.TestExpectedEqual;
    try std.testing.expectEqual(CatalogStatus.supported, entry.status);
    for ([_]u64{ 16, 32 }) |gib| {
        const bytes = gib * 1024 * 1024 * 1024;
        const profile = profileForRocm("gfx1201", bytes);
        try std.testing.expect(supportedOnCurrentGpu(entry.*, profile, bytes));
        try std.testing.expect(supportsProfileForBackend(entry.*, profile, .rocm));
        try std.testing.expect(supportsProfileForBackend(entry.*, profile, .vulkan));
    }
    try std.testing.expect(!supportsProfileForBackend(entry.*, "intel-arc", .vulkan));
    try std.testing.expect(!supportsProfile(entry.*, profileForCuda()));
    try std.testing.expect(!supportsProfile(entry.*, profileForMetal()));
}
