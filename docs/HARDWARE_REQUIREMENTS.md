# Hardware and memory

Choose a GPU/backend using the table below, then follow
[installation and first run](GETTING_STARTED.md). This page distinguishes
published release qualification from broader source support.

## Supported platforms

| Platform and GPU                      | Backend                                   | Evidence and limits                                                                                                                                                                                                       |
| ------------------------------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Linux x86_64, AMD Radeon AI PRO R9700 | **HIP / ROCm**; Vulkan is the legacy path | The stable 0.7.0 HIP and Vulkan archives have qualified model/context rows on the R9700.                                                                                                                                  |
| Linux x86_64, Intel Arc Pro B70 / Xe2 | Vulkan                                    | 0.4.0 is the latest Vulkan archive qualified on the Arc Pro B70; no Intel hardware checked 0.7.0. Qwen 3.6 and 3.8 27B need `ZINC_BATCHED_PREFILL=0` in every version so far. Other Arc cards need fit and driver checks. |
| Other AMD RDNA4 (RX 9000 series)      | HIP / ROCm; Vulkan is the legacy path     | Outside the stable launch matrix. Check the runtime target and model fit on the actual card.                                                                                                                              |
| AMD RDNA3 and older, Strix Halo       | Vulkan, the legacy path                   | Outside the stable launch matrix. The HIP kernels need RDNA4, so `zinc --check` fails with the ROCm archive.                                                                                                              |
| Apple Silicon M1–M5                   | Metal                                     | Source backend and unsigned preview.                                                                                                                                                                                      |
| NVIDIA RTX 4090/5090, Linux or WSL2   | CUDA                                      | Experimental source backend; outside stable qualification.                                                                                                                                                                |

The [release requirements](GETTING_STARTED.md#choose-your-backend) specify OS/ABI
floors. The [published validation](/zinc/validation/release-candidate-0.7.0.json)
records tested drivers, model files, contexts and precision. An OS meeting an
archive's glibc floor does not establish GPU driver compatibility.

## Driver checks

Run the check for your backend, then `zinc --check`:

| Backend             | Check                                | What must be present                                                                                                       |
| ------------------- | ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- |
| ROCm                | `rocminfo`                           | ROCm 10.2.0 or newer with a supported native `gfx*` target; matching HIP/hipRTC/hipBLAS libraries and HIP/rocWMMA headers. |
| Intel Vulkan        | `vulkaninfo --summary`               | The intended Intel Arc GPU with ANV/Mesa. Enable Resizable BAR for comparable performance.                                 |
| AMD Vulkan (legacy) | `vulkaninfo --summary`               | The intended AMD GPU and Vulkan 1.3 driver; the legacy path is tested with RADV.                                           |
| Metal preview       | `system_profiler SPDisplaysDataType` | Native Apple Silicon; preview archives require macOS 15+ and the Mac's factory OS minimum.                                 |
| CUDA source         | `nvidia-smi`                         | A working NVIDIA driver plus the CUDA Driver API, NVRTC, cuBLAS and runtime libraries.                                     |

```bash
zinc --version
zinc --check
```

Vulkan and ROCm use independent device lists and driver stacks. Set
`RADV_PERFTEST=coop_matrix` only on the legacy AMD RDNA4 Vulkan path. For ROCm runtime setup,
GPU selection and failures, use the [ROCm guide](ROCM.md). Missing a compiler
is not a reason to install development tools for a prebuilt Vulkan archive.

## Model memory

Model weights, KV cache, runtime scratch and other GPU users share the memory
budget. A parameter count alone is not a reliable fit test. On Apple Silicon,
the OS and applications also share unified memory with the GPU.

```bash
zinc model list
zinc model list --all
zinc --check --model-id qwen35-9b-q4k-m -c 4096
```

The default list filters by tested GPU profile and estimated fit. `--all` shows
entries that may be unsupported or too large; it is not a list of models you
can necessarily run. For an exact local file, use `zinc --check -m
/path/to/model.gguf -c 4096`.

### Starting points

The memory column is the catalog's fit floor: `zinc model list` hides an entry
when the GPU has less. It covers the entry's default context only. These are
starting points, not release-qualification rows: 0.7.0 qualified Qwen 3.8 27B at
4,096 tokens on both archives (and, on the Vulkan archive, Gemma 4 26B-A4B and
31B), while Qwen4 35B-A3B at 1,048,576 tokens and the other models at
their default contexts are validated on `main`.

| GPU and build                                         | Start with                                                         | Download                   | Memory                                    | Default context                       |
| ----------------------------------------------------- | ------------------------------------------------------------------ | -------------------------- | ----------------------------------------- | ------------------------------------- |
| 32 GB Radeon AI PRO R9700, 0.7.0 HIP archive          | [Qwen4 35B-A3B Q4_K_M](ROCM.md#qwen4-35b-a3b), ZINC's main model   | 36.2 GB, with its drafters | 31 GiB VRAM, plus 11.5 GB host page cache | 1,048,576                             |
| 16 GB RX 9070 XT, 0.7.0 HIP archive                   | [Qwen4 35B-A3B Q4_K_M](ROCM.md#qwen4-on-16-gb)                     | 36.2 GB, with its drafters | 16 GB VRAM, plus 26 GiB of free RAM       | 1,048,576                             |
| RX 9070 XT or R9700, HIP archive                      | [Inkling 2 Mini Q4_0](RUNNING_ZINC.md#inkling-2-mini-on-amd-rdna4) | 14.9 GB                    | 15 GiB VRAM; 24.1 GiB at 262,144          | 24,576 on 16 GB, 262,144 on the R9700 |
| Intel Arc Pro B70, Apple Silicon, or less free memory | Qwen 3.5 9B Q4_K_M                                                 | 5.7 GB                     | 7 GiB                                     | 4,096                                 |

RDNA3 and RDNA4 cards under 16 GB have no tested catalog entries, so the
default list is empty there. Use `zinc model list --all` and check fit with
`zinc --check` before downloading, or load a GGUF you already have with `-m`.

Start at 4K context for chat. Most client guides use 16K for tools and history,
and Hermes Agent needs 64K; both require more memory. The 32 GB R9700 and Arc
Pro B70 are the recorded large-model targets; do not infer the same capacity
for a smaller card or a Mac with the same total memory. Increase context or request slots only after checking fit
and successfully running the intended workload. Preflight estimates can omit
lazy allocations and driver overhead.

Use an SSD with enough free space for each GGUF and future downloads. Reserve
system RAM for the OS, tokenizer and host allocations as well as GPU memory.
For agent work, consult the [OpenClaw](OPENCLAW.md#tested-scope) and
[OpenCode](OPENCODE.md#tested-scope) task results: a model that fits or generates
text may still fail file edits and tests.

## Hardware and source references

- [AMD GPU reference](AMD_GPU_REFERENCE.md) and [RDNA4 tuning](RDNA4_TUNING.md).
- [Intel GPU reference](INTEL_GPU_REFERENCE.md) and [matched benchmarks](/zinc/benchmarks/#intel).
- [Apple Silicon reference](APPLE_SILICON_REFERENCE.md) and [Metal reference](APPLE_METAL_REFERENCE.md).
- [NVIDIA GPU reference](NVIDIA_GPU_REFERENCE.md).
- [Build from source](DEVELOPMENT.md#build), including experimental CUDA.
