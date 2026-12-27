# Contributing to ZINC

ZINC is still moving quickly. The most useful contributions are the ones that make the project easier to run, easier to debug, and easier to trust on real hardware.

## Before you start

- Read [README.md](./README.md) for the current project scope.
- Read [docs/GETTING_STARTED.md](./docs/GETTING_STARTED.md) if you are setting up the project for the first time.
- Read [docs/ROADMAP.md](./docs/ROADMAP.md) if you want to understand where help is most useful.
- If you are touching runtime behavior, read the relevant docs in [docs/](./docs/).

## Good first contributions

These are usually the easiest ways to help:

- documentation fixes and missing examples
- test coverage for parser, scheduler, API, and graph code
- bug reproduction cases with exact hardware and commands
- build fixes for Metal, Vulkan, and ROCm, and reproducible reports on other GPUs
- benchmark tooling and better diagnostics
- small API or UX improvements that do not change core architecture

If you want a good first issue, look for `good first issue` or `help wanted` labels once they are available.

## Development setup

Core tools:

- Zig 0.17.1, pinned in `.zig-version` and selected by `scripts/zig.sh`
- Bun 1.5.0 or newer for tooling, tests, `bun fmt` and `bun compile`
- Python 3 for the initial compiler download and release tooling
- Backend dependencies from [Getting started](docs/GETTING_STARTED.md) or the [ROCm guide](docs/ROCM.md)

Typical local workflow:

```bash
git clone https://github.com/zolotukhin/zinc.git
cd zinc
bun install --frozen-lockfile
./scripts/zig.sh build
./scripts/zig.sh build test --summary all
```

The wrapper downloads and verifies the pinned compiler if necessary. Without
`-Dbackend`, the build picks Metal on macOS, ROCm on x86_64 Linux when the ROCm
development headers (HIP, hipRTC, hipBLAS, rocWMMA) are installed, and Vulkan
otherwise. Vulkan builds also compile the GLSL shaders.

## Making changes

Keep pull requests focused. A small, well-explained fix lands faster than a broad refactor with unclear impact.

For code changes:

1. reproduce the bug or baseline behavior first
2. make the smallest change that actually fixes the problem
3. run the relevant tests
4. include the exact commands you used in the PR

For performance changes:

1. include the baseline measurement
2. include the new measurement
3. include hardware, driver, model, quantization, and command
4. call out tradeoffs such as memory usage, complexity, or reduced portability

## Testing expectations

Before opening a PR, run at minimum:

```bash
./scripts/zig.sh build test --summary all
```

The default test target runs CPU-only Zig and Bun tests. It explicitly skips
Metal hardware cases, model-loading tests, and live API smoke tests. On a
dedicated Metal worker, `./scripts/zig.sh build test -Dgpu-tests=true` adds GPU
unit tests. Full mode also requires the model/API integration environment.
Format changed files with `bun run format`; CI checks them with `bun fmt`.

Compile the standalone metadata inspectors, tokenizer tools, struct-layout
tool and available Vulkan validators without opening models or GPU devices:

```bash
./scripts/zig.sh build check-tools
./scripts/zig.sh build check-cuda
```

Run integration tests on a dedicated GPU worker with the required models and
server. Full mode fails if their environment is missing:

```bash
ZINC_QWEN3_8B_MODEL=/path/to/Qwen3.5-9B-Q4_K_M.gguf \
ZINC_QWEN38_27B_MODEL=/path/to/Qwen3.8-27B-Q4_K_M.gguf \
ZINC_API_BASE_URL=http://localhost:8080/v1 \
./scripts/zig.sh build test --summary all -Dfull-tests=true
```

To run the CPU-only Bun suites by themselves:

```bash
bun test tools/ site/src/ tests/chat_ui_markdown.test.ts
```

The Bun suite does not depend on `-Doptimize`, so CI runs it in one mode.
Pass `-Dbun-tests=false` to run only the Zig tests:

```bash
./scripts/zig.sh build test -Doptimize=ReleaseFast -Dbun-tests=false
```

A change to shared code can break the Metal build. CI has few Macs, so it checks
that build's Zig code on Linux, and you can too:

```bash
./scripts/zig.sh build check-metal
```

If you changed build logic, Vulkan setup, shaders, or platform support, include the exact build command and platform you validated.

## Privacy before publishing

Keep credentials, worker endpoints, SSH aliases, personal home paths, GPU UUIDs,
and device serials out of source, documentation, screenshots, and saved logs.
Use environment variables and placeholders for worker configuration. Public
project URLs, author credits, standard system paths, and loopback addresses are
expected. Preserve benchmark results and provenance when removing machine details.

Run the CPU-only check before committing:

```bash
python3 tools/check_repository_privacy.py
python3 -m unittest discover -s tools -p test_repository_privacy.py
```

Optionally pass `--private-env .env` to check for configured host values locally;
the checker never prints the values. CI also runs Gitleaks 8.30.1 on the public
tree and Git history, including compressed evidence. Its exceptions cover named
checksums and exact public model/benchmark labels, not whole evidence files.

Review image pixels for terminal paths, addresses, and serial stickers. Strip
photo metadata before adding images; this preserves JPEG pixels, orientation,
color profiles, PNG pixels, and GIF animation:

```bash
python3 tools/image_metadata.py --write photo.jpg screenshot.png demo.gif
```

Deleting or sanitizing a file does not erase its previous copies from Git tags,
history, forks, caches, or old site deployments. A history rewrite requires a
separate coordinated migration because release attestations pin source commits.

## Reporting bugs well

The fastest way to get help is to make the issue reproducible.

Please include:

- operating system and version
- GPU model
- backend and driver/runtime versions (Metal, Vulkan, ROCm, or CUDA)
- `zinc --version` output and Zig version for source builds
- exact command you ran
- exact model file and quantization
- relevant error output, with credentials, private endpoints, and personal paths removed
- whether the issue reproduces on the latest `main`

For performance bugs, include both expected and actual tok/s.

## Pull request guidelines

- explain what changed and why
- link the issue if one exists
- keep unrelated cleanup out of the PR
- note any architectural tradeoffs explicitly
- include screenshots only when they help explain behavior

## Communication

The README links to the project Discord. Use GitHub issues for actionable bugs and feature requests, and use Discord for faster discussion, early feedback, and testing coordination.

## Code of conduct

By participating, you agree to the expectations in [CODE_OF_CONDUCT.md](./CODE_OF_CONDUCT.md).

## Project boundaries

Please ask before making changes that alter core architecture or project direction, especially:

- compute graph IR shape
- model architecture support
- GGUF parsing behavior
- Vulkan device initialization and selection

These areas tend to have wider compatibility and maintenance impact than they first appear to.
