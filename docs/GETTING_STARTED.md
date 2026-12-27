# Install ZINC and run your first model

Install a Linux binary, download a model, and get a response. No Zig compiler,
Python environment, or source checkout is needed for the stable release.
GPU drivers and model weights are installed separately.

Already installed? Continue to [Run models and connect apps](RUNNING_ZINC.md).
Using a terminal agent? Start with [headless installation and verification](#install-with-a-terminal-agent).
Returning to maintain an installation? Jump to [upgrade and rollback](#upgrade-or-roll-back)
or [manual verification](#verify-a-manual-download).

## Choose your backend

[Stable 0.7.0](https://github.com/zolotukhin/zinc/releases/tag/v0.7.0)
provides two **Linux x86_64** downloads: HIP / ROCm for AMD, and Vulkan for
Intel Arc, which also runs on AMD as the legacy path. 0.7.0's Vulkan archive
was qualified on the R9700, not on Intel hardware; the latest release
qualified on the Intel Arc Pro B70 is
[0.4.0](https://github.com/zolotukhin/zinc/releases/tag/v0.4.0). Each
executable contains one backend.

| Choose                                   | Qualified release hardware                               | Runtime requirements                                                                | Interfaces                  |
| ---------------------------------------- | -------------------------------------------------------- | ----------------------------------------------------------------------------------- | --------------------------- |
| **HIP / ROCm** (AMD RDNA4), 0.7.0        | AMD Radeon AI PRO R9700 (`gfx1201`)                      | glibc 2.39+, ROCm 10.2.0 or newer with HIP, hipRTC, hipBLAS and HIP/rocWMMA headers | CLI, browser chat, HTTP API |
| **Vulkan** (Intel; legacy on AMD), 0.7.0 | AMD Radeon AI PRO R9700 (0.4.0: Intel Arc Pro B70 / Xe2) | glibc 2.35+, Vulkan 1.3 loader and compatible GPU driver                            | CLI, browser chat, HTTP API |

Vulkan archives include compiled shaders, so `glslc` is unnecessary. HIP archives
include compiled kernels as well since 0.6.0, so the first start takes seconds
instead of a minute or more. The installer still asks for ROCm's development
libraries and headers; use the
[ROCm prerequisites](ROCM.md#runtime-prerequisites).

These are the release's tested GPU profiles, not a promise for every card with
the same architecture. Other AMD GPUs, Metal previews and experimental CUDA
have separate [hardware and release limits](HARDWARE_REQUIREMENTS.md).
Apple Silicon users should follow [preview or source installation](#build-from-source).

## Install ZINC

Download the release installer and review it:

```bash
curl -fL https://github.com/zolotukhin/zinc/releases/download/v0.7.0/install.sh -o install.sh
```

For **AMD RDNA4** (RX 9000 series, R9700), select the native **HIP / ROCm**
archive. Its kernels do not build for older Radeon cards: those take the Vulkan
archive below.

```bash
ZINC_VERSION=v0.7.0 ZINC_BACKEND=rocm bash install.sh
```

For **Intel Arc**, select the **Vulkan** archive. On AMD it is the legacy
path. 0.7.0's Vulkan archive was qualified on the R9700, not on Intel
hardware. To install 0.4.0, the latest release qualified on the Intel Arc Pro
B70, download
[its installer](https://github.com/zolotukhin/zinc/releases/download/v0.4.0/install.sh)
and run it with `ZINC_VERSION=v0.4.0 ZINC_BACKEND=vulkan`. For 0.7.0:

```bash
ZINC_VERSION=v0.7.0 ZINC_BACKEND=vulkan bash install.sh
```

On Intel cards 0.7.0 and earlier versions, 0.4.0 included, read prompts of 16 tokens
or more inaccurately with Qwen 3.6 and 3.8 27B. Set `ZINC_BATCHED_PREFILL=0` for these
two. They then read a prompt one token at a time, which is slower.

Then make the command available in this shell:

```bash
export PATH="$HOME/.local/bin:$PATH"
zinc --version
```

Add that PATH line to your shell startup file to keep it for future terminals.
The installer needs Bash, curl, tar and standard system utilities. It checks
file integrity, architecture and runtime compatibility before activating the
installation. The version output identifies the selected backend.

Pass the chosen backend explicitly for reproducible installs. The published
installer can also select it: HIP on AMD-only Linux machines, and Vulkan on Intel
or when the machine's only Radeons predate RDNA4.
It requires an explicit choice when it detects AMD and another GPU vendor.
Every HIP install checks for runtime-compilation headers. Install the GPU
driver and runtime separately. Rollback uses the saved installation receipt.

The default command is `~/.local/bin/zinc`; its matching runtime assets live
under `~/.local/share/zinc`. `ZINC_BIN_DIR` and `ZINC_INSTALL_DIR` override these
locations. Reinstalling identical bytes is safe.

## Check your GPU

On the legacy **AMD Vulkan** path on RDNA4, set this in the shell that will run ZINC:

```bash
export RADV_PERFTEST=coop_matrix
```

Intel Vulkan, ROCm and Metal do not use that setting. Now check the installation:

```bash
zinc --check
```

Proceed only when the check exits successfully with a ready verdict; read
any warnings first. A failed check exits nonzero. This checks readiness,
not model output quality. If it fails, use the
[troubleshooting table](RUNNING_ZINC.md#troubleshooting) before downloading a model.

## Choose a model

```bash
zinc model list
```

This lists models tested for the detected GPU profile and estimated to fit its
memory. For the full catalog, use `zinc model list --all`; for scripts, use
`zinc model list --json`.

On an RX 9070 XT, or for a smaller download on the R9700, choose
**Inkling 2 Mini Q4_0** when it appears in your supported list.

```bash
model_id=inkling-2-mini-q4-0
```

For Intel Arc or a setup with less free memory, choose **Qwen 3.5 9B Q4_K_M**
when it appears in that list.

```bash
model_id=qwen35-9b-q4k-m
```

> **Qwen4 35B-A3B is ZINC's main model on a 32 GB card.** The ROCm archive
> runs `qwen4-35b-a3b-q4k-m` on cards such as the R9700; follow
> [Qwen4 on HIP](ROCM.md#qwen4-35b-a3b). It is a 36.2 GB download with a
> 1,048,576-token default context (393,216 up to 0.6.0), so leave out `-c 4096` below. With 26 GiB of free
> system memory it also runs [on a 16 GB card](ROCM.md#qwen4-on-16-gb).

Pull the model you chose and check its fit at 4,096 tokens.

```bash
zinc model pull "$model_id"
zinc --check --model-id "$model_id" -c 4096
```

Downloads use pinned upstream revisions and SHA256 checks and stay in ZINC's
managed cache. Leave space for the model and future downloads. Larger context
windows need additional memory; see [model sizing](HARDWARE_REQUIREMENTS.md#model-memory).

## Run your first prompt

```bash
zinc --model-id "$model_id" -c 4096 \
  --chat --prompt "What is the capital of France? Answer with the city name only." -n 512
```

Expect a response identifying Paris and a normal process exit. If output is
missing or corrupt, preserve the version, check output and command for
[troubleshooting](RUNNING_ZINC.md#troubleshooting).

## Install with a terminal agent

Run these steps on the GPU host. This flow targets the published Linux build.

1. Run `uname -s` and `uname -m`. On Linux `x86_64`, compare
   `getconf GNU_LIBC_VERSION` to the backend's minimum and check the intended
   GPU's driver/runtime. Use `rocm` on AMD RDNA4 and `vulkan`
   on Intel Arc or an older Radeon; `vulkan` on AMD is the legacy path. On mixed-GPU hosts,
   check the actual device selected by the runtime. If a prerequisite is
   missing, report it before downloading model weights. For Apple Silicon use
   the [preview or source guide](#build-from-source). [Backend table](#choose-your-backend) ·
   [Driver checks](HARDWARE_REQUIREMENTS.md#driver-checks).
2. [Install the pinned release](#install-zinc) with the selected `ZINC_BACKEND`.
   Run the installed binary by its absolute path so commands also work in
   fresh shell sessions. Check that `build.version` and `build.backend` match
   the intended release and backend. Set `RADV_PERFTEST=coop_matrix` on the
   legacy AMD RDNA4 Vulkan path and use the same environment for all later commands.

   ```bash
   zinc_cli="${ZINC_BIN_DIR:-$HOME/.local/bin}/zinc"
   "$zinc_cli" --version --json
   "$zinc_cli" --check --json
   "$zinc_cli" model list --json
   ```

3. Check the diagnostics exit code and `result`. Continue on `ready`. On
   `ready_with_warnings`, inspect the warnings before proceeding. Resolve a
   failed check with the [troubleshooting table](RUNNING_ZINC.md#troubleshooting).
   The JSON catalog can return rows even if GPU detection fails. Choose a
   model only when both `supported_on_current_gpu` and `fits_gpu` are `true`.
   Use `size_bytes` to check space for the download. For a first chat on the
   RX 9070 XT or R9700, prefer `inkling-2-mini-q4-0`. On other compatible
   setups or with less free memory, try `qwen35-9b-q4k-m`.
4. Set `model_id` to the chosen ID. Pull it, then recheck fit for the context
   and slot count you intend to use. Start with 4K context and one slot for
   either of the chat models above. Run the commands in order and stop if one
   fails. Expect a completed answer of `4` and a zero exit code.

   ```bash
   "$zinc_cli" model pull "$model_id"
   "$zinc_cli" --check --json --model-id "$model_id" -c 4096 --parallel 1
   "$zinc_cli" --model-id "$model_id" -c 4096 --parallel 1 --chat \
     --prompt "What is 2 + 2? Reply with just the number." -n 512
   ```

5. If the user wants an API, start the checked configuration.

   ```bash
   "$zinc_cli" serve --model-id "$model_id" -c 4096 --parallel 1 --port 9090
   ```

   Verify the intended `active_model` and live `context_length` via
   `/v1/capabilities`, then verify the answer from a non-streaming chat
   request. Report the version, backend, selected GPU, model, context and
   result. [Server and request examples](RUNNING_ZINC.md#start-the-api).

## What to do next

- [Open browser chat](RUNNING_ZINC.md#browser-chat) on HIP, Vulkan or the Metal preview.
- [Start the API and connect an app](RUNNING_ZINC.md#start-the-api) on any backend.
- Connect [OpenClaw](OPENCLAW.md), [OpenCode](OPENCODE.md), [Hermes Agent](HERMES.md) or
  [Pi](PI.md) with their standalone helpers.
- [Choose another model or use an existing GGUF](RUNNING_ZINC.md#models-and-cache).
- [Run Qwen4 35B-A3B on AMD RDNA4](RUNNING_ZINC.md#qwen4-35b-a3b-on-amd-rdna4).
- [Run Inkling 2 Mini on AMD RDNA4](RUNNING_ZINC.md#inkling-2-mini-on-amd-rdna4).

## Upgrade or roll back

Stop your running ZINC processes before switching versions. Releases from
0.4.0 on can upgrade themselves:

```bash
zinc upgrade --check      # is a newer stable release out?
zinc upgrade              # install the latest stable release for this backend
zinc upgrade v0.4.0       # install a specific release instead
zinc upgrade --rollback   # return to the release that was active before
```

`zinc upgrade` downloads the chosen release's `install.sh` over HTTPS and
runs it with this installation's backend and directories, so it verifies and
switches versions exactly as below. It keeps that installer beside the
installation, so `zinc upgrade --rollback` works offline. It only changes
installations made by the installer; a source build or Nix profile prints how
to update it instead.

On 0.3.1 and earlier, or without `zinc upgrade`, rerun the installer with the
next published `ZINC_VERSION`; omitting it selects the latest stable release.
Explicit versions keep installations reproducible. RCs require an explicit
version and have their own validation records.

Restore the previous installation with:

```bash
bash install.sh --rollback
```

The installer switches the executable and matching runtime assets together and
keeps cached models. The v0.7.0 publication workflow verified a clean install
of both archives from the [certified release](/zinc/validation/release-candidate-0.7.0.json).

## Verify a manual download

Download the chosen archive and `SHA256SUMS.txt` from the
[same release](https://github.com/zolotukhin/zinc/releases/tag/v0.7.0).
Compare the archive's `sha256sum` with its entry, then extract it into its own
directory. Keep `bin/` and `share/` together: the Vulkan executable needs the
matching `share/zinc/shaders/` assets.

The release also publishes `release-manifest.json`, `release-policy.json`,
`validation.json` and `provenance.jsonl`. For independent provenance verification
(substitute the archive you downloaded):

```bash
gh attestation verify zinc-v0.7.0-linux-x86_64-rocm.tar.gz \
  --bundle provenance.jsonl --repo zolotukhin/zinc \
  --signer-workflow zolotukhin/zinc/.github/workflows/release-candidate.yml \
  --source-ref refs/heads/main --deny-self-hosted-runners
```

The [published validation](/zinc/validation/release-candidate-0.7.0.json)
records exact GPU, driver, model and context combinations. See
[release engineering](RELEASING.md) for the publishing process.

## Build from source

Use the [Development guide](DEVELOPMENT.md#prerequisites) for prerequisites,
backend selection and the build command. It is also the path for unreleased
features and experimental CUDA. A source build produces `./zig-out/bin/zinc`;
add its `bin` directory to PATH to follow the usage guides.

Apple Silicon also has unsigned Metal archives in the
[macOS workflow's artifacts](https://github.com/zolotukhin/zinc/actions/workflows/macos.yml).
They require native ARM64, macOS 15+ and the Mac's factory OS minimum. These
previews are separate from stable Linux assets and have no notarization or
stable hardware qualification claim.
