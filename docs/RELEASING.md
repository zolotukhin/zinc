# Releasing ZINC

Linux releases qualify AMD on ROCm (Radeon AI PRO R9700) and Intel on Vulkan (Xe2). The workflow builds two release archives, certifies those exact bytes on those two hardware profiles, and promotes them after protected publication approval. The AMD Vulkan profiles (RDNA3, RDNA4, Strix Halo) remain registered as legacy, non-blocking checks; the Vulkan archive still runs on AMD as the legacy path. Metal remains an unsigned preview. The target registry, selected `release` scope, model pins and ABI requirements live in [config/release/targets.json](https://github.com/zolotukhin/zinc/blob/main/config/release/targets.json).

**0.3.0 shipped the ROCm archive only**, because the Intel host that qualifies
the Vulkan archive was offline when it was cut. Its `release` scope selected
`linux-x86_64-rocm` and `rocm-rdna4` alone. 0.3.1 restores the two-archive
launch, but the Intel host was still unreachable, so its Vulkan archive is
qualified on the R9700's `vulkan-rdna4` profile instead of `vulkan-intel-xe2`:
no Intel hardware checked 0.3.1. [Linux 0.3.1 is published](https://github.com/zolotukhin/zinc/releases/tag/v0.3.1),
and its [validation report](/zinc/validation/release-candidate-0.3.1.json)
identifies the certified archive bytes and hardware checks.

**0.4.0 qualifies the Vulkan archive on Intel again** (`vulkan-intel-xe2`,
beside `rocm-rdna4`). [Linux 0.4.0 is published](https://github.com/zolotukhin/zinc/releases/tag/v0.4.0),
and its [validation report](/zinc/validation/release-candidate-0.4.0.json)
identifies the certified archive bytes and hardware checks. Its model rows are
Qwen 3.5 9B, Qwen 3.6 27B and Qwen 3.8 27B at 4,096 tokens on both profiles,
plus Qwen3 0.6B at 2,048 tokens on Intel. Qwen4 35B-A3B and its 262,144-token default are
validated on `main` and are not release-qualification rows.

**0.5.0 qualifies the Vulkan archive on the R9700 again**, because the Intel
host was unreachable when it was cut: its scope selects `vulkan-rdna4` beside
`rocm-rdna4`, as 0.3.1's did, and no Intel hardware checked 0.5.0. 0.5.0
changes no Vulkan inference code. [Linux 0.5.0 is published](https://github.com/zolotukhin/zinc/releases/tag/v0.5.0),
and its [validation report](/zinc/validation/release-candidate-0.5.0.json)
identifies the certified archive bytes and hardware checks. Its model rows are
Qwen 3.5 9B, Qwen 3.6 27B and Qwen 3.8 27B at 4,096 tokens on both profiles,
plus Gemma 4 26B-A4B and Gemma 4 31B at 4,096 tokens and Qwen3 0.6B at 2,048
tokens on `vulkan-rdna4`. Qwen4 35B-A3B and the 262,144-token defaults are validated on `main` and are
not release-qualification rows.

**0.5.0 also qualifies without the allocation failure probe.** The probe
started the ROCm server with Qwen 3.5 9B and switched to Qwen 3.8 27B at
262,144 tokens, expecting the load to fail (HTTP 500) so it could check the
server's recovery. 0.5.0 takes the Q8 cache past 131,072 tokens, so the 27B
now fits there, and the first 0.5.0 candidate failed the probe for that
reason alone. At 131,072 tokens or fewer the server refuses the 27B before
loading it (HTTP 400) and the 9B's reply is unchanged, but the probe does not
accept a refusal, because it never reaches the cleanup after a failed
allocation. No context the probe allows reaches a failed load on 0.5.0, so
`allocation_failure_probes` is empty. Reaching one another way, for example by
injecting a failed allocation, is still to be done.

**0.5.1 keeps 0.5.0's scope.** The Intel host was still unreachable when it was
cut, so its Vulkan archive is qualified on `vulkan-rdna4` and no Intel hardware
checked it: 0.4.0's Vulkan archive is the last one qualified on Intel. 0.5.1
changes no Vulkan inference code. [Linux 0.5.1 is published](https://github.com/zolotukhin/zinc/releases/tag/v0.5.1),
and its [validation report](/zinc/validation/release-candidate-0.5.1.json)
identifies the certified archive bytes and hardware checks. Its model rows are Qwen 3.8 27B at 4,096
tokens on both profiles, plus Gemma 4 26B-A4B and Gemma 4 31B at 4,096 tokens on
`vulkan-rdna4`. Qwen 3.5 9B and Qwen 3.6 27B left the matrix with the published
benchmarks, and Qwen3 0.6B left the catalog. Qwen4 35B-A3B and its 393,216-token
default are validated on `main` and are not release-qualification rows. 0.5.1
has no allocation failure probe either: the probe replaces one resident model
with another, and one ROCm model is left.

**0.6.0 keeps 0.5.1's scope.** The Intel host was unreachable again when it was
cut, so its Vulkan archive is qualified on `vulkan-rdna4` and no Intel hardware
checked it. 0.6.0 changes no Vulkan inference code. [Linux 0.6.0 is published](https://github.com/zolotukhin/zinc/releases/tag/v0.6.0),
and its [validation report](/zinc/validation/release-candidate-0.6.0.json)
identifies the certified archive bytes and hardware checks. Its model rows are those of
0.5.1: Qwen 3.8 27B at 4,096 tokens on both profiles, plus Gemma 4 26B-A4B and
Gemma 4 31B at 4,096 tokens on `vulkan-rdna4`. Qwen4 35B-A3B at up to 1,048,576
tokens and Muse Glimmer 1.5 are validated on `main` and are not
release-qualification rows. ROCm 10.2.0 becomes the minimum: the installer and
the program refuse an older one, on which 0.5.1 only printed a warning.

**0.7.0 keeps 0.6.0's scope.** The Intel host was unreachable again when it was
cut, so its Vulkan archive is qualified on `vulkan-rdna4` and no Intel hardware
checked it. 0.7.0 changes no Vulkan inference code. [Linux 0.7.0 is published](https://github.com/zolotukhin/zinc/releases/tag/v0.7.0),
and its [validation report](/zinc/validation/release-candidate-0.7.0.json)
identifies the certified archive bytes and hardware checks. The model rows are those of
0.6.0: Qwen 3.8 27B at 4,096 tokens on both profiles, plus Gemma 4 26B-A4B and
Gemma 4 31B at 4,096 tokens on `vulkan-rdna4`. Qwen4 35B-A3B at up to 1,048,576
tokens and Muse Glimmer 1.5, both with pictures, are validated on `main` and are not
release-qualification rows. The Level Zero source build was checked on an Arc Pro B70
on 2026-12-27, before the last changes to `main`; no archive has it.

A scope without a Vulkan profile is still
supported: the release notes then leave out the Vulkan install and Intel
sections.

[Linux 0.3.0 is published](https://github.com/zolotukhin/zinc/releases/tag/v0.3.0)
with Qwen4 35B-A3B on ROCm and the move to ROCm 10.2.0. The [v0.3.0 validation report](/zinc/validation/release-candidate-0.3.0.json)
identifies the certified archive bytes and hardware checks.

The [0.1.2 release record](releases/0.1.2-plan.md) covers the certified Radeon
and Intel archives, the lifecycle, client and upgrade checks, and the
successful public downloads and clean installations.

The [0.1.1 record](releases/0.1.1-plan.md) retains its preparation, publication
and earlier failed attempts. Version-specific `docs/releases/<version>-changes.md` files supply
reviewed change notes; the finalizer freezes them beside the generated hardware
table. RCs share their base version's change notes and keep their own archive
version and qualification.
Change files contain Markdown body fragments (bullets, paragraphs, or headings
at level three and deeper). The finalizer owns the release title, section
headings, downloads, and certified hardware table.

## Version policy

Versions are `MAJOR.MINOR.PATCH`, tags are `vMAJOR.MINOR.PATCH`. Before 1.0, MINOR covers new features/models/backends, performance work and breaking changes; PATCH covers fixes/docs without client-visible contract changes. From 1.0, breaking changes require a MAJOR bump. Call out breaking CLI/API/cache changes in the release preparation PR.

Land implementation changes through ordinary reviewed PRs. A later release preparation PR contains the agreed version, scope/known limitations, and user-facing documentation changes. Merge it before freezing the final candidate. Actual hardware/model tables and download names are generated from candidate evidence, not hand-filled placeholders.

## Workflows

| Workflow                   | Trigger                            | Result                                                                                                                                                                                                                                         |
| -------------------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `release-preview.yml`      | Relevant PRs/main changes, manual  | Unsigned CPU-only packages for Vulkan and ROCm, and for Metal in a manual run, with ABI/dependency audits and actual archive installation outside the checkout. No GPU coverage or publication.                                                |
| `macos.yml`                | Manual, PRs that change Metal code | Everything that needs a Mac, in one job: CPU-only tests, builds in every mode and the unsigned Metal package. macOS runners are scarce, so no other check waits for one; on Linux, `check-metal` type-checks the Metal build for every change. |
| `release-worker-check.yml` | Manual from main                   | Readiness of one configured worker against a successful trusted main preview under the same policy. Optional full model/API exercise; cannot certify or publish a release.                                                                     |
| `release-candidate.yml`    | Manual from main; opt-in nightly   | Frozen full SHA/version, host tests, baseline builds, signing when selected, mandatory GPU reports, generated notes, attestation and a `release-candidate` artifact.                                                                           |
| `release.yml`              | Manual candidate run ID from main  | Read-only preflight summary, protected approval, re-verification, final tag, draft/upload/read-back/publish, then public-download and clean-install checks. No rebuild.                                                                        |

PR code never runs on GPU/signing workers. Actions use commit pins, checkout credentials are not retained, and only the publisher has release-write permission. Nightly runs cannot be promoted. Enable them with repository variable `ZINC_ENABLE_RELEASE_NIGHTLY=true` after provisioning the selected workers. Signing configuration is required only when a selected release target requires it.

The nightly schedule runs the full correctness/model matrix. Performance baselines and broader optional-feature qualifications remain separate work; this pipeline makes no TPS claims. ZINC checks use greedy decoding, one slot and the backend's default KV/MTP settings at the policy's context limits; the native reference uses F32 KV.

Both Linux 0.1.2 archives include browser chat and installed-model switching
and unload. HIP provides per-request MTP controls for eligible models. The
[release record](releases/0.1.2-plan.md) includes lifecycle, repeated-reference
and failed-load recovery results. Metal remains an unsigned preview.

## Build environments and package format

The repository pins Zig and Bun. Linux builds export the frozen Git tree, excluding untracked files, credentials, models and caches. Vulkan links inside a digest-pinned Ubuntu 22.04 image (glibc 2.35), using commit/hash-pinned Vulkan headers and versioned shaderc. ROCm uses a digest-pinned Ubuntu 24.04 image; `scripts/rocm_userspace.sh` installs the policy's exact ROCm 10.2.0 HIP, hipRTC, hipBLAS and rocWMMA development packages from AMD's apt repository behind a checksum-pinned key. Both build for baseline x86_64 with explicit glibc targets.

Metal builds for baseline ARM64 with a macOS 15.0 deployment target and the hosted worker's SDK. The hosted image/SDK can change: inspect and retain its build log; the archive does not claim bit-for-bit reproducibility across SDK updates. Mach-O deployment target/system dependencies and ELF architecture/glibc/DT_NEEDED/RPATH are audited. Native `--version` must succeed before packaging and installation.

Archives contain `bin/zinc`, CPU-only `bin/zinc-tokenize`, matching runtime assets, `VERSION.json`, `INSTALL-METADATA`, `FILES.sha256`, binary usage instructions and license. The packaged README comes from `docs/releases/BINARY_README.md`, rather than the source-checkout setup guide. The build emits a complete shader inventory; missing assets fail packaging. Owners/timestamps/order are normalized. Apple timestamped signatures are final content, frozen before hardware certification. Python 3 is a development/CI tool only; the installed binary and Bash installer add no Python/Node dependency.

## Provision GPU workers

Use dedicated workers with generic role labels. Set these repository variables to JSON arrays of labels, without hostnames, addresses, serials or private machine names:

Only `ZINC_RUNNER_RDNA4` (ROCm) and `ZINC_RUNNER_INTEL_XE2` (Vulkan) block this
launch; for 0.3.1 and 0.5.0 to 0.7.0, `ZINC_RUNNER_RDNA4` alone qualifies both archives. The RDNA4
role also serves the legacy Vulkan profile with one shared reservation. The other roles below, including the legacy AMD Vulkan profiles,
remain available for preview readiness checks and do not block a release; adding
one to the release scope requires its complete packaged qualification. Missing preview
roles and Apple signing credentials do not block a Linux-only candidate.

Candidates queue one job per worker role. A role with several selected profiles,
such as the R9700 when its legacy Vulkan profile runs beside ROCm, checks them
sequentially and uploads an individual report for each profile. This avoids
losing one backend's pending job to GitHub's concurrency-group queue limit.
The group reserves the worker once, before its first profile, and releases it
after its last: each child inherits that reservation instead of taking its own,
so no other job or GPU session can take the card between two profiles. A
profile run on its own reserves the worker itself, as before. Each child owns
its GPU processes; a failed profile stops the group and prevents certification. Each profile has a 150-minute budget. The
job budget includes every sequential profile plus 15 minutes for checkout,
artifact transfer and report upload: 165 minutes per role in the release scope,
or 315 for the R9700 when its legacy Vulkan profile also runs.
The group allows 30 seconds for a cancelled profile helper to stop and reap its
own server groups before escalating; server processes retain their shorter
termination grace period.

| Variable                    | Required role                                      | Practical allocation for this matrix                 |
| --------------------------- | -------------------------------------------------- | ---------------------------------------------------- |
| `ZINC_RUNNER_METAL_APPLE7`  | M1 / Apple7, macOS 15                              | 24 GB+ UMA; Gemma 4 26B-A4B                          |
| `ZINC_RUNNER_METAL_APPLE8`  | M2 / Apple8                                        | 24 GB+ UMA; Gemma 4 26B-A4B                          |
| `ZINC_RUNNER_METAL_APPLE9`  | M3 or M4 / Apple9                                  | Large-memory worker, 48 GB+; all listed models       |
| `ZINC_RUNNER_METAL_APPLE10` | M5 / Apple10                                       | 24 GB+; Gemma 4 26B-A4B                              |
| `ZINC_RUNNER_RDNA3`         | AMD RDNA3 Vulkan (legacy, non-blocking)            | 20 GB+; Gemma 4 26B-A4B                              |
| `ZINC_RUNNER_RDNA4`         | AMD `gfx1201`, ROCm; legacy Vulkan (non-blocking)  | 32 GB; Ubuntu 24.04/ROCm 10.2.0; shared reservation  |
| `ZINC_RUNNER_STRIX_HALO`    | RDNA 3.5 / `gfx1151` Vulkan (legacy, non-blocking) | Enough assigned UMA for Gemma 4 26B-A4B              |
| `ZINC_RUNNER_INTEL_XE2`     | Intel Battlemage Vulkan                            | 32 GB for the Qwen gate and Gemma 4 benchmark models |

A generic label array is `["self-hosted", "linux", "x64", "zinc-rdna4"]`. Missing/empty assignments fail resolution. The packaged executable verifies the actual selected family; software Vulkan implementations and device-index fallbacks fail.

For Linux administrators, the [worker container kit](https://github.com/zolotukhin/zinc/blob/main/scripts/release_worker/README.md)
provides a pinned runner image, a non-root launcher and administrator-owned job
hooks. Create `release-workers` with a main-only deployment branch policy before
dispatching readiness or candidate hardware jobs. Keep private configuration,
registration credentials and host mount sources outside Git.

Once a role is configured, dispatch `release-worker-check.yml` on main with its
profile and a successful `release-preview.yml` run ID from main. An older preview
must be a verified ancestor of the workflow's frozen main commit and contain the
same release policy bytes. Workers check out the frozen workflow commit for
validation, test the original archive's version/source, and record both commits
plus validation-helper hashes. Advancing documentation on main therefore does
not require rebuilding an otherwise usable preview. A changed policy requires
a new preview.
This permits diagnostics on older engine code with newer checks; the recorded
archive source identifies the tested build. Qualification of a final candidate
still requires that candidate's own complete selected-artifact matrix.
Keep `exercise_models=true` for actual tokenizer, reference, API and cleanup
checks. Set it to false only to diagnose package/hardware/configuration startup.
Its artifact uses a separate schema and is rejected by candidate aggregation;
even a full readiness pass does not qualify release candidate bytes.

Each runner service sets `ZINC_RELEASE_WORKER_CONFIG` to a private JSON file outside the checkout. Replace these placeholders locally; `device` must become an integer:

```json
{
  "device": "<GPU index as integer>",
  "lock_directory": "<absolute shared reservation directory>",
  "reference_source": "<absolute pinned llama.cpp source directory>",
  "reference_bin": "<absolute llama.cpp binary directory>",
  "reference_args": ["-ngl", "99", "--device", "<reference GPU selector>"],
  "models": {
    "<required model id>": "<absolute verified managed or canonical model path>"
  }
}
```

Populate every model assigned to that profile in the policy. On Metal, use `zinc model pull <id>` into `~/Library/Caches/zinc/models/models/<id>/model.gguf`. Configure canonical paths on existing Linux workers without relocating other users' models. Every run rechecks model size and SHA256. Qwen3.8 uses the historical revision matching its existing digest. Gemma 31B now has an exact upstream pin instead of an estimated size; old local files with different bytes need qualification against this pin before release.

For a worker serving multiple profiles, an optional `profiles` object maps profile IDs to overrides for `device`, `reference_args`, `reference_bin`, `reference_source` or `models`. Vulkan and HIP often assign different indices to the same card, so configure each backend's observed index/reference flags separately. Model-path overrides merge with the base model map. The shared `lock_directory` cannot be overridden by profile.

Build the exact llama.cpp commit in the policy. The harness checks clean Git source, executable version and hashes. Workers need Python 3, Git and the supported backend runtime. A ROCm worker's `/opt/rocm` must be the policy's `toolchain.rocm.version`, read from `.info/version` at its root or under `core/`; rebuild the ROCm reference against that runtime. ROCm workers also need `cc`, the HIP, hipRTC and hipBLAS headers and libraries under `/opt/rocm`, and the reference's shared `libggml-base` for the packaged ROCm kernel reference cases. Vulkan workers also need `cc`, Vulkan headers, `vulkaninfo`, and matching shared `libggml-base` beside the reference tools for the 376 numerical shader cases: 84 cache-boundary, 36 router, and 256 sliding-window cases.

Use a reference build matching the tested backend: Metal for Metal, Vulkan for
Vulkan, and HIP/ROCm for ROCm. Set one explicit `--device` selector in
`reference_args`: `Metal`, `Vulkan<N>`, or `ROCm<N>`. The gate rejects a different
backend before probing the reference or starting model work, and aggregation
requires the recorded `reference.device_backend` to match the target. Quantized
backends can make different greedy choices even with identical GGUFs. The worker
uses each backend's default KV format (Vulkan defaults to F16) and records
`kv_cache: backend-default`; it does not force F32. Older diagnostic reports
labelled this setting F32 even though they also used the backend defaults.
A cross-backend disagreement is a separate diagnostic, not a reason to loosen
the native reference agreement policy.

Gemma qualification additionally compares three complete native continuations
from prompts beyond its pinned sliding window, through both CLI and HTTP.
The report records measured token bounds and reference agreement. A missing
mask is invisible to the short continuations; missing, unexercised or failed
window evidence blocks aggregation. See the [Vulkan correction](VULKAN_GEMMA_SLIDING_WINDOW.md).
Readiness with `exercise_models=true` also preserves the pinned window and
runs these extended checks. Historical readiness reports without that evidence
establish only their recorded short-prompt results.

Reports also inventory the reference's ggml/llama libraries. Their hashes and
both executable hashes must remain unchanged from the version probe through
validation; rebuilding a tool can replace shared libraries without changing
the server executable. Keep the reference's ggml libraries beside its tools;
empty inventories and inventories without ggml entries fail validation.
Only library basenames and digests are published. Library search overrides from
the worker's shell are excluded from packaged execution. Reference processes
select their own sibling libraries; that explicit search path is never passed
to ZINC. The readiness workflow applies these same reference checks.

The policy also freezes reference generation: one slot, a 512-token logical
batch, one-token microbatches, F32 K/V, and flash attention disabled. The harness
applies these settings after worker arguments and records them in the report;
aggregation rejects missing or different settings. Quantized batched and serial
paths can choose different greedy tokens within the reference engine itself.
Explicit settings make continuation comparisons reproducible. Throughput
measurements use the performance suite and its matched scenario settings.

Reference agreement must be at least 97.5% exact across each model's cases.
One differing choice per case can qualify only when it is the reference's
second choice within 0.05 log probability. The harness checks the complete
rendered prompt's tokenization, teacher-forces that choice, requires the entire
remaining suffix to match, and verifies the complete detokenized CLI text. HTTP
responses must match the original reference or that qualified continuation.
Reports retain the original reference and record every accepted choice, gap,
and exact-token count. Aggregation checks these measurements against policy.

Vulkan/ROCm jobs share workflow concurrency and the same configured host reservation. Its parent must exist. A kernel file lock protects the reservation and is released even after a hard kill. The harness can reuse its own marked, unlocked reservation; unknown legacy directories or unexpected contents remain busy for manual inspection. Keep the persistent `.flock` file in place. Visible ZINC/llama processes still block new work; unrelated processes are never interrupted. Owned servers are stopped/reaped on errors, timeouts and normal cancellation before the command returns, and successful evidence is written after reservation cleanup.

Only sanitized JSON is uploaded: source/archive/binary/model digests, public GPU/OS/driver data and results. Private paths, endpoints, process arguments, serials and UUIDs are excluded. Temporary worker logs are removed. Checks cover packaged asset discovery, diagnostics, tokenizer corpus, reference continuations, HTTP health/models/raw/chat SSE, cancellation/recovery and context boundaries. Missing, duplicate, failed or stale reports cannot certify a candidate.

## Configure release approval and optional Apple signing

The Linux-only launch does not use Apple signing. Before adding Metal to the
release scope, create `release-signing`, restricted to main, with these
environment secrets:

- `ZINC_APPLE_CERTIFICATE_BASE64`: Developer ID Application certificate/private key exported as PKCS#12, base64 encoded.
- `ZINC_APPLE_CERTIFICATE_PASSWORD`: PKCS#12 password.
- `ZINC_APPLE_SIGNING_IDENTITY`: matching Developer ID Application identity.
- `ZINC_APPLE_API_KEY_BASE64`, `ZINC_APPLE_API_KEY_ID`, `ZINC_APPLE_API_ISSUER`: App Store Connect notarization API credentials.

The disposable macOS job imports into a temporary keychain, signs both executables with hardened runtime/timestamps, submits a ZIP to Apple, requires `Accepted`, then packages the signed files once. It restores the original keychain search list and deletes temporary keychain/credentials in `finally`. Hardware jobs run `codesign` and `spctl` against the package. Unsigned PR archives cannot pass candidate notarization. Command-line executables do not receive an app-bundle stapling step.

Create `release` with at least one required reviewer, restricted to main. The publisher reads its configuration and refuses a missing/unprotected environment; naming an environment in YAML is insufficient. Decide whether self-review is permitted for the maintainer setup. Preflight presents the candidate run, full source SHA and archive hashes before approval.

Publication rechecks the live reviewer configuration and the complete main-only
branch policy both before approval and in the protected publishing job. Wildcard
rules, tag rules, broader protected-branch access, incomplete policy responses
and malformed reviewer identities fail before candidate downloads or release
writes. A candidate's earlier configuration snapshot cannot substitute for
these checks after an environment change.

## Check configuration before dispatch

Intel may use the [restricted SSH qualification path](RELEASE_SSH_WORKER.md)
without Docker or a GitHub runner on the compute node. Its isolated controller
fills the same required Intel role. This changes transport and the documented
compute-account trust boundary; all package/model/reference gates remain
mandatory. Provision the controller and pass full readiness before dispatch.

From a current main checkout, use the maintainer's authenticated GitHub CLI:

```bash
python3 tools/release.py preflight --repo zolotukhin/zinc
python3 tools/release.py preflight --repo zolotukhin/zinc --json
```

The default command only reads configuration and exits nonzero when blocked or
unable to inspect it. It checks the selected release profiles: two runner roles
covering the two selected Linux profiles. Each needs an online matching worker.
It verifies the worker/publication environments allow only main, and publication
has a required reviewer. If the release scope includes a signed target, it also
checks the signing environment and six Apple secret names. Preview-only roles
and signing configuration are excluded from a Linux-only audit.
Busy online workers count as eligible and can queue normally. Missing pages,
inconsistent counts, duplicate entries, unreadable APIs and malformed responses
fail the check. Paginated inventories are not atomic: same-count replacements
can evade these checks, and workers can change after the audit. Reports contain public
role names and counts, with runner names, label values, unrelated secret names,
reviewer identities and raw CLI errors excluded.

This uses local `gh` authentication with repository administration read access
for runner inventory, variables read access, and environment/secret metadata
read access. It adds no administrator token to CI. See GitHub's
[runner API permissions](https://docs.github.com/en/rest/actions/self-hosted-runners#list-self-hosted-runners-for-a-repository),
[label matching](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/apply-labels),
and [environment API](https://docs.github.com/en/rest/deployments/environments).
Only secret names are requested; their values cannot be read through this API.

To dispatch only after this snapshot passes, add `--dispatch` (also requires
Actions write access). The workflow always runs from main. The helper resolves
main once to a full SHA. `--source` optionally selects an older full source SHA;
the helper verifies that it exists and is an ancestor of that frozen main commit
before dispatch. The candidate job rechecks ancestry against main.

```bash
python3 tools/release.py preflight --repo zolotukhin/zinc --dispatch 0.1.2-rc.1
```

Passing configuration does not certify the hardware, private worker files,
model/reference pins or Apple credentials. The protected candidate jobs still
check these and qualify the actual selected archives. Dispatch uses GitHub's
[run-details response](https://docs.github.com/en/rest/actions/workflows?apiVersion=2022-11-28#create-a-workflow-dispatch-event)
to retain the exact `candidate_run_id`, without matching unrelated concurrent
runs. Confirmation means GitHub created that run; execution and input validation
can still fail. Empty/malformed responses and dispatch failures are not retried
automatically; inspect Actions runs before retrying to avoid duplicate candidates.

## Qualify, freeze and publish

After workflows merge to main and infrastructure is configured:

1. Run the configuration preflight above, then dispatch `release-candidate.yml` on main with an explicit nightly/RC version first. Preparation checks out the immutable dispatched workflow SHA. `main` selects that snapshot; an explicit older full SHA must be its ancestor and have identical release qualification inputs. Changed policy, build/installer inputs, toolchain pins, catalog, release helpers or validation code require a fresh candidate. Dirty source and incomplete hardware assignments fail before outputs/builds.
2. Review both Linux reports and model results. All shipped model sizes must match the policy and default contexts must stay within the qualified limits. Catalog changes require a fresh candidate.
3. Dispatch the final candidate with the intended stable version, such as `version=0.1.1`. An RC cannot be renamed. Every final archive already embeds the selected version and the full SHA.
4. Review the `release-candidate` artifact: two Linux archives, policy, checksums, validation, generated notes, installer and offline provenance. Artifacts expire after 14 days; rebuild/requalify if unavailable.
5. Dispatch `release.yml` on main with the successful manual candidate run ID. Preflight verifies workflow identity, source ancestry, provenance, complete model/report matrix and protected environment. Review its summary, then approve `release`.
6. Publication re-verifies, refreshes main immediately before writes, and requires the candidate source, candidate workflow and publisher to share the same qualification inputs. Documentation-only advancement remains valid; changed gates during approval require a fresh candidate. It creates the final tag at the tested SHA, creates/resumes only this candidate's draft, uploads missing assets without overwriting, downloads/verifies every byte, then publishes. Dependent jobs verify public downloads/installs without relying on token-created tag events to trigger another workflow.
7. Review all public checks and backend/model/download documentation before closing the release's tracking issue.

### Chat-template check

Packaged qualification checks generation, not whether the prompt is the one
the model's template would render. ZINC renders chat templates in Zig, so a
template-detection change can alter a model's prompts without failing any
qualification check. 0.3.0-rc.1 rendered Qwen 3.8 27B chats with Qwen4's
template and passed both GPU profiles. Before approving a candidate, run
`tools/chat_template_parity.py` on the test node. It needs no GPU:

```bash
./scripts/zig.sh build chat-render-tool          # zig-out/bin/zinc-chat-render
python3 -I tools/chat_template_parity.py \
  --zinc-render zig-out/bin/zinc-chat-render \
  --baseline-render <previous-release>/zig-out/bin/zinc-chat-render \
  --out out/release-vs-previous.json id=path/to/model.gguf [...]
```

It renders each request as both servers do: the Vulkan/Metal API and the
ROCm/CUDA serve path shape chat requests differently. Run it once against the
previous release's `zinc-chat-render` (build one from that release's source
with this tool added if it predates it), which must match for every model
that release served, and once with
`--reference-server` (a CPU-only `llama-server` built with GPU backends off)
to see where ZINC still differs from each GGUF's own template. Known
differences are ZINC's documented defaults: thinking off unless enabled, the
[default system turn](API.md#post-v1-chat-completions), and no
`reasoning_effort`.

The same published candidate can be rechecked without writes. Different bytes or another candidate under an existing version fail. A partially uploaded draft for this candidate can resume. An orphan tag without its candidate draft requires manual inspection. Failed public checks remain visible; the workflow does not delete or silently replace a release.

The CPU release contracts rehearse an upload accepted by GitHub whose reply is
lost. Retrying skips accepted assets, verifies the complete downloaded inventory
and bytes before publishing, and makes no writes when retried after publication.
Changed uploaded bytes, another candidate under the same version and orphan
tags fail. Installer fixtures also exercise upgrade and explicit rollback while
preserving the model cache; configuration/report fixtures reject unavailable
workers and failed or missing hardware results. Run these without a model/GPU:

```bash
python3 -m unittest discover -s tools -p release_test.py
```

The same contracts run through the normal Bun/Zig CI suite. These local
fixtures test failure handling. The first Linux RC is now
[published](https://github.com/zolotukhin/zinc/releases/tag/v0.1.0-rc.1);
its [protected publisher](https://github.com/zolotukhin/zinc/actions/runs/41712364015)
passes verification of the real public downloads and clean installation on
both Linux backends.

## Published 0.1.0

The Intel SSH endpoint/controller and R9700 worker are configured and have
qualified the final Linux `0.1.0` in
[candidate run 41712528792](https://github.com/zolotukhin/zinc/actions/runs/41712528792).
All three selected profiles pass on source `c3d4c0a2`; the
[candidate validation report](/zinc/validation/release-candidate-0.1.0-2026-11-03.json)
retains the exact archive/model/reference identities and cleanup results.
The [RC publication rehearsal](https://github.com/zolotukhin/zinc/actions/runs/41712364015)
passes verification of its separate RC bytes and both public install jobs.
The final bundle also passes independent provenance and stable catalog checks.
The [protected stable publisher](https://github.com/zolotukhin/zinc/actions/runs/41720058647)
passes publication and both public-install jobs. All nine anonymous downloads
match the certified bundle. The [isolated upgrade/rollback report](/zinc/validation/public-install-upgrade-0.1.0-2026-11-03.json)
also verifies RC-to-stable upgrades, rollback, reinstall, default stable
selection, command links and cache sentinels on both backends. These complete
the launch checks for issue #10. Metal stays an unsigned preview;
the other hardware profiles can be qualified later. Broader optional-feature,
memory-rejection and performance-regression qualification remains necessary
before advertising those features. Future releases follow the same
candidate-to-publication process; existing published bytes are preserved.

## Published 0.1.1

[Candidate run 43941111324](https://github.com/zolotukhin/zinc/actions/runs/43941111324)
is the certified source of the published release, from commit
`4ab52f7d2d0ed595ef4199cc7680ba64e1915af5`. All three selected Linux GPU profiles
and 20 model/backend rows passed, including installed model diagnostics.
Independent verification recomputed the qualification gates, verified eight
assets against `provenance.jsonl` (the ninth bundle file), and checked the stable
catalog. The [preparation record](releases/0.1.1-plan.md) links exact
archive identities, installation controls, supplementary actual-client checks
and retained failures. The [protected publisher](https://github.com/zolotukhin/zinc/actions/runs/43992810248)
passed publication and both public-install jobs. All nine anonymous downloads
match the certified files. The [public installation rehearsal](/zinc/validation/public-install-upgrade-0.1.1-2026-11-17.json)
passed 12 controls across the two backends, including upgrade from 0.1.0,
rollback, reinstall, command-link repair and default stable selection, with
cache sentinels preserved.

## Model lifecycle qualification

Linux candidates now require the lifecycle soak frozen in
`config/release/targets.json`, in addition to the numerical, tokenizer, native
continuation and API checks. Each hardware profile uses the final installed
archive and all its pinned models in one owned server. Warm up every model
before sampling repeated unloaded states; compare process RSS, GPU resident
VRAM/host memory and open descriptors with the frozen budgets. Missing or
partial evidence blocks certification. See the
[0.1.2 plan](releases/0.1.2-plan.md) for the scope and longer development run.

The soak creates a private managed-cache namespace linked to verified model
files. Managed selections take precedence over stale same-named siblings;
explicit startup selections retain their identity. The source weights and
user's cache remain unchanged. Only sanitized JSON reports are public.
