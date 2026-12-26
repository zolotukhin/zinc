---
name: perf-suite
description: Use to measure ZINC with its public benchmark tools (`tools/performance_suite.mjs`, `tools/benchmark_matched_mtp.py`) and publish the numbers on zolotukhin.ai. Covers the RDNA, Intel and Metal targets, drafting off and on, the site data, the README tables and charts, and the publish path.
---

# Perf Suite

Use this when the user asks to "run the perf suite", "benchmark and publish", "refresh the benchmark page", or anything that should end with new numbers on https://zolotukhin.ai/zinc/benchmarks/.

Published numbers are ZINC's own: each rate names its machine, backend, commit, date and prompt size. A run needs no other engine.

Read these first:

- `docs/BENCHMARKING.md`: the measurement rules, every command, and how to publish.
- "GPU Workload Placement" in `AGENTS.md`: where a model may be loaded, and the preflight checks.

## Where it runs

- **RDNA and Intel targets** run on remote nodes over SSH. `bun` on the workstation only drives them. They need `ZINC_HOST`/`ZINC_USER`/`ZINC_PORT` (or `ZINC_RDNA1_*`, `ZINC_RDNA2_*`, `ZINC_INTEL_*`) from `.env`.
- **The Metal target** loads models on the Mac that starts it. It needs the user's explicit go-ahead for that run.
- Other work may share a node. Check for existing GPU processes, ask before you interrupt one, and stop only what you started.

## Which tool

| Goal                                     | Tool                                                                                                       |
| ---------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Compare two commits or settings          | `tools/performance_suite.mjs` with `--no-site-write`, both runs in one session                             |
| ROCm rows for the website and the README | `tools/benchmark_matched_mtp.py` on the GPU host, one report per model; then `tools/merge_matched_mtp.mjs` |
| Metal or Intel rows                      | `tools/performance_suite.mjs --target metal` or `--target intel`                                           |
| README charts                            | `tools/render_benchmark_svg.mjs --readme`, with `--target rdna-rx9070xt-rocm` for the RX 9070 XT           |

Every model runs four workloads: `core`, `context-medium`, `context-long` and `decode-extended`. The default RDNA models are Inkling 2 Mini, Muse Glimmer 1.5, Qwen 3.8 27B and, on ROCm, Qwen4 35B-A3B. Gemma runs only when `--models` names it.

## Run the suite

```bash
source .env
ZINC_PROMPT_CACHE=0 bun tools/performance_suite.mjs \
  --target rdna --rdna-backend rocm --mtp off --rdna-sync --rdna-build \
  --runs 3 --warmup 1 --no-site-write --output /tmp/zinc-rdna-suite.json
```

- `--models <a,b>` and `--scenarios <ids>` measure a part. When such a run publishes, the rest of the target keeps its own date and source.
- `--mtp on` measures with drafting. `tools/merge_mtp_variant.mjs` attaches a drafting-off run to a published row.
- `--no-site-write` leaves `site/src/data/zinc-performance.json` alone. Without it, a run of all models replaces the whole target.
- `bun tools/performance_suite.mjs --help` lists the rest. Options under "Internal" are not part of a published run.

Run it in the background and read its log.

## Publish

1. Commit first. A `-dirty` version in the provenance means that nobody can rebuild what was measured, and the ROCm merge checks the runner's files against a commit.

2. Check that only the target you ran changed, and that the source is recorded:

   ```bash
   git diff --stat site/src/data/zinc-performance.json
   jq '.targets[] | {id, generated_at, zinc: .provenance.zinc}' site/src/data/zinc-performance.json
   ```

3. Check the numbers: no zero rates, and no `unavailable_reason` on a row that should have run.

   ```bash
   jq '.targets[] | {id, models: [.models[] | {id, decode: .zinc.decode_tps.median, drafting_off: .scenarios[0].variants.mtp_off.zinc.decode_tps.median}]}' \
     site/src/data/zinc-performance.json
   ```

4. Draw the charts again and update the README tables by hand.

5. Run `bun test tools site`, then `bun run build && bun run check:benchmarks` in `site/`.

6. Open a pull request with the data, the evidence files under `site/public/zinc/benchmarks/`, the charts and the README. Pushing to `main` does not deploy the site: `site/README.md` has the manual upload, which needs the user's go-ahead.

Never edit a recorded measurement by hand. Do not commit the `/tmp` artifact.

## Common failure modes

- **`Could not parse ZINC CLI output`**: a run crashed during decode. The error shows the end of its log; fix the engine first, do not retry the suite.
- **`output differs between repeated requests`**: the ROCm runner needs the same text from every repeat. Find the nondeterminism before measuring speed.
- **`output differs between MTP modes`**: drafting changed the text. `--record-output-drift` keeps the run, and the merge needs `--include-diagnostics`; the row then carries a caution.
- **`GPU worker is busy`**: another `zinc` process runs on the host. Do not stop it unless it is yours.
- **`model pin differs`**: the GGUF is not the file that the catalog names.
- **The page still shows old numbers**: the run used `--no-site-write`, or the site was not uploaded.

## Where to look in the code

- `tools/performance_suite.mjs`: `runRdnaTarget()`, `runIntelTarget()`, `runMetalTarget()`; `defaultRdnaCases()` and `defaultScenarioDefsForModel()` hold the models and prompts; `mergeArtifacts()` decides what a run replaces in the site data.
- `tools/mtp_workloads.mjs`: the requests that the ROCm runner sends, with the raw prompts of Inkling and Muse Glimmer.
- `site/src/lib/benchmark-view.ts` and `site/src/components/zinc/BenchmarksDashboard.astro`: the page. Renaming a field in the JSON changes the page too.
