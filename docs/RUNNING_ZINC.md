# Run models and connect apps

After [installing ZINC and running a first prompt](GETTING_STARTED.md), choose
[browser chat](#browser-chat), a [terminal prompt](#terminal-prompts), or the
[HTTP API](#start-the-api). Use [structured discovery](#structured-discovery)
to check the installed build and the features available on your running server.

## Browser chat

Open the browser interface on HIP, Vulkan, or the Metal preview.

```bash
zinc chat --model-id qwen35-9b-q4k-m -c 4096 --port 9090
```

Keep that terminal running. Open [localhost:9090](http://localhost:9090/) if the
browser does not open automatically. Press Ctrl-C in the server terminal to
stop it.
Stop this server before starting another ZINC command on the same GPU or port.

Since 0.2.0, the composer shows the active context limit and,
after a completed reply, the server-reported tokens used and percentage.

With a model that [reads pictures](API.md#pictures), since 0.7.0 Qwen4
35B-A3B and Muse Glimmer 1.5 on ROCm, the composer has a button to add some. You can
also paste them or drop them on the page. The page keeps a chat's pictures in the browser and
deletes them with **Clear chat**. Formats that the server does not read, such as
AVIF, are converted first.

### HIP browser chat

HIP supports switching among installed models and unloading or reloading them.
It streams responses and shows thinking and MTP controls when the active model
advertises them. Qwen4 answers at temperature 1, other models greedily. See
[context and KV choices](ROCM.md#context-kv-cache-and-mtp) before increasing the
window. Over SSH, use `--no-browser` and forward port 9090.

## Qwen4 35B-A3B on AMD RDNA4

Qwen4 35B-A3B is the main model for HIP on a 32 GB card such as the Radeon AI
PRO R9700. It runs on the 0.7.0 ROCm archive and on source builds with
`-Dbackend=rocm`. [Install ZINC](GETTING_STARTED.md#install-zinc).

```bash
zinc model pull qwen4-35b-a3b-q4k-m
zinc chat --model-id qwen4-35b-a3b-q4k-m
```

The managed id defaults to a 1,048,576-token context (393,216 up to 0.6.0), and
drafts with the block drafter that the pull installs beside it. Greedy output is
the same with and without drafting. After 0.7.0 it answers up to eight requests at
once, each in a slot with that context. Up to 0.7.0 that takes `--parallel 8 -c 1048576`.
It drafts for all requests that decode (up to 0.6.0 for at most six). For an API-only
server, use `zinc serve` with the same arguments. Memory, context and MTP controls are in the
[HIP guide](ROCM.md#qwen4-35b-a3b).

## Inkling 2 Mini on AMD RDNA4

Inkling is available in stable ZINC for Linux ROCm, the AMD backend. The
16 GB Radeon RX 9070 XT and 32 GB Radeon AI PRO R9700 both ran the Q4_0 text
checkpoint at 4,096 tokens. Start with one request slot. Without `--context`,
ROCm starts it at 262,144 tokens on the R9700 and at what fits beside the weights
on a smaller card: 24,576 on an RX 9070 XT
([measurements](ROCM_NATIVE_CONTEXT.md#inkling-2-mini-the-262144-token-default)).

The final v0.2.0 archives completed chat and processed a 4,064-token prompt on
the R9700 with ROCm and with the legacy Vulkan path. ROCm DSpark kept the same greedy answer and token
count on the write-ahead log probe. The 32-token chat probe reached its limit
before either backend produced a visible answer. Both returned the expected
answer with a 512-token budget. [R9700 archive checks](/zinc/validation/inkling-0.2.0-r9700.json).

### Run the managed checkpoint

```bash
zinc model pull inkling-2-mini-q4-0
zinc chat --model-id inkling-2-mini-q4-0 --context 4096 --parallel 1
```

The same commands work with the legacy Vulkan archive. [Installation and prerequisites](GETTING_STARTED.md).

On ROCm, download the [matching Q8_0 DSpark drafter](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/blob/8078d149286eec7193795413b9e0643da6d11fa1/dspark-Inkling-2-Mini-Q8_0.gguf)
and set its path before launching the server. A five-token draft window was
faster in the RX 9070 XT measurements.

```bash
ZINC_INKLING_DRAFT_MODEL=/path/to/dspark-Inkling-2-Mini-Q8_0.gguf \
  ZINC_INKLING_DRAFT_WINDOW=5 \
  zinc chat --model-id inkling-2-mini-q4-0 --context 4096 --parallel 1
```

ZINC verifies only the leading drafts that the drafter itself rates likely:
their combined draft probability must stay at or above
`ZINC_INKLING_DRAFT_CONFIDENCE` (default 0.6). When even the first draft
falls below it, that step runs as ordinary decoding, and so do the next 1, 2,
4 or up to `ZINC_INKLING_DRAFT_PAUSE` (default 8, `0` to never pause) steps
while that repeats. The threshold and the pause change speed only; greedy
output is the same with drafting on or off. Set the threshold to `0` to verify
every draft. For comparisons, these switches restore the earlier
paths with the same output: `ZINC_INKLING_DSPARK_GRAPH=0` records each
drafting-mode step instead of replaying a HIP graph,
`ZINC_INKLING_VERIFY_GROUPED_FROM=3` verifies one or two drafts row by row,
and `ZINC_INKLING_DSPARK_HEAD=0` selects the previous output-head kernels.

Decode speed on an R9700 at the defaults (five drafts per cycle), one greedy
request at a time, medians of nine (2026-12-26). The replies are the same with
and without drafting:

| Benchmark prompt | Prompt tokens | Drafting off |          On | Change |
| ---------------- | ------------: | -----------: | ----------: | -----: |
| core             |            53 |   87.0 tok/s |  90.7 tok/s |    +4% |
| context-medium   |           213 |   89.9 tok/s | 102.3 tok/s |   +14% |
| context-long     |           336 |   89.6 tok/s |  96.9 tok/s |    +8% |
| decode-extended  |            73 |   88.8 tok/s | 102.8 tok/s |   +16% |

On a translation prompt, where most drafts fail, drafting costs 11%. 0.5.1
verified every draft, and was slower with drafting on three of these four prompts.

Select MTP in browser chat or set `enable_mtp: true` on an API request.
Use `ZINC_INKLING_DSPARK_DEFAULT=1` to enable it by default or to use it for
terminal prompts. [Long-context measurements of November](/blog/2026-11-26-inkling-2-mini-amd-rx-9070-xt-radeon-ai-pro-r9700-benchmarks/).

### Long conversations on ROCm

The next turn of a conversation reads only what is new, from the last multiple of
1,024 tokens on, also when other requests came in between: the second turn of a
33,000-token conversation starts after 0.7 seconds on an R9700 instead of 15.
[How that works](ROCM_AGENT_CONTEXT.md#reuse-repeated-prompt-prefixes).

### Prompt chunk size on ROCm

On ROCm, Inkling reads a prompt in chunks of up to 1,024 tokens. If free VRAM
is short at load time, it uses smaller chunks and logs the size it chose.
`ZINC_INKLING_PREFILL_BATCH` sets the largest chunk: a multiple of 64 from 64
to 1,024. Every size gives the same output. Earlier releases used 64-token
chunks, which hold about 0.5 GiB less VRAM; a smaller size keeps that memory
free:

```bash
ZINC_INKLING_PREFILL_BATCH=256 \
  zinc chat --model-id inkling-2-mini-q4-0 --context 8192 --parallel 1
```

`ZINC_INKLING_WHOLE_CHUNKS=1` reads prompts 1.6 to 3.1 times as fast. Its logits differ
from the default's in the last bits, so a reply can take another word where two are
nearly as likely.
[Measurements and accuracy](ROCM_NATIVE_CONTEXT.md#inkling-2-mini-the-262144-token-default).

## Terminal prompts

Run one prompt and exit:

```bash
zinc --model-id qwen35-9b-q4k-m -c 4096 --chat \
  --prompt "Explain KV caching in three sentences." -n 128
```

`--chat` applies the model's conversation template. Add `--system-prompt
"Answer directly."` when you need a system instruction. Use `--raw` for a
plain text continuation instead. `-n` limits generated tokens; `-c` sets the
context capacity, including the prompt and output. See `zinc --help` for the
installed version's options.

## Start the API

This is the common starting point for apps and agent clients. With the model
already downloaded, start one server and leave it running:

```bash
zinc serve --model-id qwen35-9b-q4k-m -c 16384 --parallel 1 --port 9090
```

The 16K context leaves room for tools and conversation history. Check its
[memory requirements](HARDWARE_REQUIREMENTS.md#model-memory) first; increase it
only when the model and GPU can support it. A model's advertised native window
does not reserve that much memory on your machine.

In another terminal, check readiness and discover the loaded model:

```bash
curl --fail http://localhost:9090/health
curl --fail http://localhost:9090/v1/capabilities
```

Expect HTTP 200, the intended `active_model`, and the live `context_length`
for one request slot. The `active_model` value is the request ID and matches
its row in `/v1/models`. A healthy idle server can return `null` for both fields.

## Connect an app

| Client setting      | Value                                                                  |
| ------------------- | ---------------------------------------------------------------------- |
| Provider / protocol | OpenAI-compatible **Chat Completions**                                 |
| API base URL        | `http://localhost:9090/v1`                                             |
| Model               | The loaded `id` from `/v1/models`                                      |
| Context             | The loaded model's `context_length`, not its advertised maximum        |
| API key             | `unused` if the client requires a nonempty value for this local server |

The server listens on all interfaces and has no built-in API authentication.
Keep its port private; for remote access, use an [SSH tunnel](OPENCODE.md#use-your-own-endpoint)
or an authenticated gateway. A placeholder API key does not protect the server.

To try a request directly, replace `LOADED_MODEL_ID` with `active_model` from
discovery. The other fields work across backends.

```bash
curl --fail-with-body http://localhost:9090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "LOADED_MODEL_ID",
    "messages": [{"role": "user", "content": "What is 2 + 2? Reply with just the number."}],
    "enable_thinking": false,
    "max_tokens": 64,
    "stream": false
  }'
```

Expect `choices[0].message.content` to answer `4` and `choices[0].finish_reason`
to be `stop`. For streaming, set
`"stream": true` and add `-N` to curl. Every backend replies with one JSON
response when `stream` is omitted; ROCm and CUDA servers up to 0.2.0 streamed
instead, so set `stream` explicitly if a client may reach an older server. The [HTTP API reference](API.md) covers
request fields, tool calls, error responses and backend differences. An
OpenAI-compatible client must support Chat Completions; compatibility with
other OpenAI endpoints is not implied.

## Connect an agent

ZINC generates responses; the client runs file and shell tools on the client
machine. Start with a small task and verify the files and project tests yourself.

| Client       | Follow this guide                   | What its check proves                                           |
| ------------ | ----------------------------------- | --------------------------------------------------------------- |
| OpenClaw     | [Setup, check and run](OPENCLAW.md) | Client configuration, server health and context; no generation  |
| OpenCode     | [Setup, check and run](OPENCODE.md) | Live text, tool-call and streaming protocol requests            |
| Hermes Agent | [Install and connect](HERMES.md)    | Hermes config, live model and context of at least 64,000 tokens |
| Pi           | [Install and connect](PI.md)        | Pi model registration, server health, model ID and live context |

The guides use standalone helpers and an existing project directory.
OpenClaw, Hermes and Pi discover the loaded model and context. OpenCode takes
an explicit model ID and can discover its context. Repeat setup when the
server model or context changes, and use the client's guide to check recorded
model and hardware results. Verify the outcome of each task independently.

## Models and cache

Use managed IDs for routine downloads and runs, including on Metal:

```bash
zinc model list
zinc model list --all
zinc model list --json
zinc model pull qwen35-9b-q4k-m
zinc model use qwen35-9b-q4k-m
zinc model active
```

`use` sets the default for future launches. To switch a running server, use
[model activation](API.md#post-v1-models-activate). Stable Linux HIP and Vulkan,
the Metal preview, and current experimental CUDA advertise activation and
unload through capability discovery.

For a GGUF you already have, replace `--model-id` with `-m`:

```bash
zinc --check -m /path/to/model.gguf -c 4096
zinc -m /path/to/model.gguf -c 4096 --chat --prompt "Hello" -n 64
```

A GGUF outside the catalog still needs a supported architecture, quantization
and enough memory. A framework checkpoint or model directory is not a GGUF file.

The 16 GB RX 9070 XT runs Qwen4 35B-A3B, Muse Glimmer 30B and Qwen 3.8 27B with
[part of the model in system memory](ROCM.md#larger-models-on-the-rx-9070-xt).

To remove cached weights after stopping the process that uses them:

```bash
zinc model rm qwen35-9b-q4k-m
```

Vulkan/Metal can refuse removal while a local server has the model loaded.
`--force` requests that server unload it first; for a custom server port, use
`zinc --port 9090 model rm --force <id>`. On HIP and CUDA, stop the running
server before removing the model from the local cache.

Qwen4 35B-A3B replaced Qwen3.6 35B-A3B (`qwen36-35b-a3b-q4k-xl`) in the
catalog. An installed copy keeps loading by its cached path and can still be
removed with `zinc model rm qwen36-35b-a3b-q4k-xl`, which frees 22 GB.

## Device, context and KV settings

| Setting                              | Use                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `-d <index>`                         | Override Vulkan GPU selection; inspect `vulkaninfo --summary` and `zinc --check`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `ROCR_VISIBLE_DEVICES`               | Select visible ROCm devices before launch; native HIP indices differ from Vulkan.                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `CUDA_VISIBLE_DEVICES`               | Select visible CUDA devices before launch.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `-c <tokens>` / `--context <tokens>` | Explicit context capacity. Vulkan/Metal otherwise auto-size; ROCm/CUDA default to 2,048 per slot, including with `-c 0`, except Qwen4 (1,048,576, or 393,216 up to 0.6.0; less where the card or system memory is short), Qwen 3.5-3.8 and Inkling 2 Mini (262,144, fitted to the card), Gemma 4 (262,144, fitted to the card: the 26B with F32, the 31B with Q8 where F32 cannot fit, 253,952 on a 32 GB card) and Muse Glimmer 1.5 (524,288 in each of four slots, which share the memory of a 16 GB card; 262,144 in 0.6.0, and one slot there). |
| `--parallel 1`                       | One request slot. Vulkan/Metal serialize generation; a higher value does not multiply decode throughput. Native backends can batch, subject to model and memory limits.                                                                                                                                                                                                                                                                                                                                                                             |
| `--port <port>`                      | Explicit port. Plain server mode defaults to 8080; `chat` defaults to 9090.                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |

ROCm/CUDA ignore `-d`; confirm the selected native device with `zinc --check`.
`--kv-quant` is a reserved compatibility option with **no runtime effect**.
For opt-in ROCm Q8 KV storage, use the [native-context guide](ROCM_NATIVE_CONTEXT.md);
keep default precision for release qualification comparisons.

## Troubleshooting

| Symptom                               | Next check                                                                                                                                         |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `zinc: command not found`             | Add `~/.local/bin` to PATH; rerun `zinc --version`.                                                                                                |
| No GPU / runtime initialization fails | Run `zinc --check`; use the relevant [driver check](HARDWARE_REQUIREMENTS.md#driver-checks).                                                       |
| Missing Vulkan shaders                | Keep the installed `bin/` and `share/` directories together, or rerun the installer.                                                               |
| Wrong GPU                             | Check the backend and use the device controls above. Vulkan and native device indices are independent.                                             |
| Out of memory                         | Stop your other model processes, reduce `-c`, use one slot or choose a smaller model. `--check` is an estimate, not proof of successful inference. |
| Address in use / GPU reserved         | Stop the earlier server you started before launching its replacement.                                                                              |
| API returns SSE instead of JSON       | ROCm servers up to 0.2.0 stream when a request omits `stream`; set `"stream": false` explicitly.                                                   |
| Client cannot find a model            | Copy the loaded ID from `/v1/models`; native backends use a GGUF filename. Rerun client setup after model changes.                                 |
| Agent exceeds context                 | Match the live context, shorten instructions/tool output, and use the client helper's bounded settings.                                            |
| Slow, missing or corrupt output       | Capture version, command and server logs. On legacy AMD RDNA4 Vulkan, confirm `RADV_PERFTEST=coop_matrix`; then check model/backend qualification. |

If it still fails, [file an issue](https://github.com/zolotukhin/zinc/issues) with
`zinc --version`, `zinc --check`, GPU/driver, model ID, context and a reproducing
prompt. Remove local credentials and private machine details from shared logs.

## Structured discovery

Available in ZINC 0.1.1 and later. Check the installed `zinc --version` and
`zinc --help` before applying these commands to an older installation:

```bash
zinc --version --json
zinc --check --json --model-id qwen35-9b-q4k-m -c 16384 --parallel 1
zinc serve --model-id qwen35-9b-q4k-m -c 16384 --parallel 1 --port 9090
```

`serve` never opens a browser. `zinc chat --no-browser` keeps the HIP, Vulkan
or Metal browser UI available without opening it automatically. Port defaults remain
8080 for `serve` and 9090 for `chat`.

JSON diagnostics write one document to stdout and runtime logs to stderr.
`result` is `ready`, `ready_with_warnings` or `not_ready`; exit codes are 0
without failures and 1 on failure. Native memory estimates include context and
serving slots, but lazy runtime allocations can exceed the stated reserve.
Use the same `-c` value you intend to serve. For an installed model, Vulkan
estimates its declared window when `-c` is omitted. Follow the metadata/GPU
preflight with a real request to validate allocation and inference.

```bash
curl --fail http://localhost:9090/v1/capabilities
```

Schema version 1 reports build identity, backend, `active_model`,
`context_length` and capability flags, also included in healthy `/health`
responses. Idle Vulkan/Metal servers report null model/context. Tool support is
model-dependent. See [capability fields](API.md#capability-discovery).

On older 0.1.0 servers this endpoint returns 404: use `/health` and `/v1/models` instead.
Treat absent capability flags as unknown. In particular, only use chat session
reuse when the loaded server explicitly advertises it.

## Working on ZINC itself

Use [Development](DEVELOPMENT.md) for building, testing, graph exports and
remote deployment, plus the repository
[AGENTS.md](https://github.com/zolotukhin/zinc/blob/main/AGENTS.md) and
[codebase map](CODEBASE_MAP.md) for source changes. Those tools are unnecessary
for installing a release or connecting an app.
