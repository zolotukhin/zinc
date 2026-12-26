# Agent benchmark reference

Read [AGENTS.md](https://github.com/zolotukhin/zinc/blob/main/AGENTS.md) first. Its workload placement, process ownership,
and permission rules apply to every recipe here.

## Running Benchmarks

Headline RDNA numbers come from `tools/performance_suite.mjs`, or from the
[ROCm runner](BENCHMARKING.md#measure-rocm-rows-for-the-website) for the rows of
a release. Both start one reusable ZINC server per model and use the same GGUF,
the same four workloads, the same warmup and run count, and server-side
prefill/decode timings. CLI runs are diagnostics only: do not put a one-shot CLI
run beside a warmed server's numbers when deciding whether a change is faster.
The [measurement rules](BENCHMARKING.md#measurement-rules) say what must stay the
same between two runs.

### Run comparable measurements

The suite owns the servers it starts and records the model, source, warmups, run
counts, and per-scenario timings. It measures ZINC and needs no other engine:

```bash
source .env
ZINC_PROMPT_CACHE=0 bun tools/performance_suite.mjs \
  --target rdna --rdna-backend rocm --rdna-sync --rdna-build \
  --runs 3 --warmup 1 --no-site-write --output /tmp/zinc-rdna-suite.json
```

To judge a change, run the same command on `main` and on your branch in one
session, on a quiet host, each with its own `--output`. Add `--mtp on` to measure with
[drafting](BENCHMARKING.md#drafting-off-and-on).

HIP / ROCm is the AMD backend. Vulkan on AMD is the legacy path: for a Vulkan
investigation, explicitly select `--rdna-backend vulkan`. The source-level Vulkan
diagnostics below remain specific to that backend.

For HTTP latency diagnostics, run the following as one shell command **on the
remote node**, with `ZINC_WORKDIR` and `ZINC_MODEL` set to your checkout and GGUF.
Inspect existing GPU users first; stop only processes owned by your task.
Do not restart another workload or a long-running shared service.

```bash
set -eu
for name in zinc llama-server llama-cli llama-bench; do
  if pgrep -x "$name" >/dev/null; then
    printf 'A GPU process is already running; inspect it before continuing.\n'
    exit 1
  fi
done
cd "${ZINC_WORKDIR:?Set your remote checkout}"
./scripts/zig.sh build -Dbackend=rocm -Doptimize=ReleaseFast
server_pid=
cleanup() {
  if [ -n "$server_pid" ]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
./zig-out/bin/zinc \
  -m "${ZINC_MODEL:?Set your remote GGUF path}" --port 9090 \
  > /tmp/zinc-api-benchmark.log 2>&1 &
server_pid=$!
for attempt in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:9090/health >/dev/null; then break; fi
  kill -0 "$server_pid"
  sleep 1
done
curl -fsS http://127.0.0.1:9090/health
bun tools/benchmark_api.mjs --base http://127.0.0.1:9090/v1 \
  --mode chat --output /tmp/zinc-api-chat.json
bun tools/benchmark_api.mjs --base http://127.0.0.1:9090/v1 \
  --mode raw --output /tmp/zinc-api-raw.json
```

Chat requests include templates and stop handling and often end after a few
tokens. Use raw completions for sustained decode diagnostics. Queueing and
batching depend on the backend; report latency and aggregate throughput
separately. A one-shot CLI run is a diagnostic, not a server measurement.

### Measure hot decode kernels directly

Use the dedicated microbenchmark when whole-model decode says “MoE”, “shared
expert”, or `ssm_delta_net` is hot and you need exact per-kernel numbers plus
`RADV_DEBUG=shaderstats` feedback. Hot-bench measures the Vulkan kernels (the legacy AMD
path); build it with `-Dbackend=vulkan`, which also compiles the SPIR-V shaders
it loads.

Important caveat:

- the current hot-bench path rotates across multiple buffer sets to reduce the
  worst cache-hot bias
- still treat its reported GB/s as a kernel-comparison signal, not as the final
  whole-model DRAM bandwidth number

```bash
source .env

ssh -p $ZINC_PORT $ZINC_USER@$ZINC_HOST "\
  cd \"${ZINC_WORKDIR:?Set ZINC_WORKDIR}\" && \
  ./scripts/zig.sh build hot-bench -Dbackend=vulkan -Doptimize=ReleaseFast -- \
    --model model.gguf \
    --iterations 200 --warmup 25"
```

Focused single-case runs:

```bash
source .env

ssh -p $ZINC_PORT $ZINC_USER@$ZINC_HOST "\
  cd \"${ZINC_WORKDIR:?Set ZINC_WORKDIR}\" && \
  ./scripts/zig.sh build hot-bench -Dbackend=vulkan -Doptimize=ReleaseFast -- \
    --model model.gguf \
    --case q8_router"

ssh -p $ZINC_PORT $ZINC_USER@$ZINC_HOST "\
  cd \"${ZINC_WORKDIR:?Set ZINC_WORKDIR}\" && \
  ./scripts/zig.sh build hot-bench -Dbackend=vulkan -Doptimize=ReleaseFast -- \
    --model model.gguf \
    --case q8_shared_gate_up"

ssh -p $ZINC_PORT $ZINC_USER@$ZINC_HOST "\
  cd \"${ZINC_WORKDIR:?Set ZINC_WORKDIR}\" && \
  RADV_DEBUG=shaderstats ./scripts/zig.sh build hot-bench -Dbackend=vulkan -Doptimize=ReleaseFast -- \
    --model model.gguf \
    --case ssm_delta"
```

Available cases right now:

- `q8_router`
- `q8_shared_gate_up`
- `q8_shared_down`
- `q8_ssm_out`
- `ssm_delta`

### Troubleshooting performance

If a rate drops without a code change, go through the
[checklist in BENCHMARKING.md](BENCHMARKING.md#troubleshooting): other work on
the node, GPU clocks, ECC, device selection, driver version, and the endpoint
that fits the question.
