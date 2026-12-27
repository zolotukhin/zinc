# Pi with ZINC

Pi runs the coding session and its tools on your client machine. ZINC serves
the model over streaming Chat Completions. The helper gives each project its
own Pi profile and reads the loaded model and live context from ZINC.

## Start a model server

Start a tool-capable model with room for Pi's instructions, tool results and
reply. This example uses a 16,384-token context and one slot.

```bash
zinc model pull qwen35-9b-q4k-m
zinc --check --model-id qwen35-9b-q4k-m -c 16384 --parallel 1
zinc serve --model-id qwen35-9b-q4k-m -c 16384 --parallel 1 --port 9090
```

On a 32 GB R9700 with the HIP archive, you can serve ZINC's main model
[Qwen4 35B-A3B](ROCM.md#qwen4-35b-a3b) instead. It defaults to 393,216 tokens
(1,048,576 in builds after 0.6.0) on one slot, and the helper reads that from the server.

```bash
zinc model pull qwen4-35b-a3b-q4k-m
zinc serve --model-id qwen4-35b-a3b-q4k-m --parallel 1 --port 9090
```

Choose the model and context for your GPU using the [hardware guide](HARDWARE_REQUIREMENTS.md).
See [model discovery](RUNNING_ZINC.md) for checking a running server.

## Install and connect Pi

Install the tested Pi client with Node.js 22.19 or newer.
[Pi v1.7.0](https://github.com/earendil-works/pi/releases/tag/v1.7.0)

```bash
npm install --global --ignore-scripts @earendil-works/pi-coding-agent@1.7.0
curl -fL https://zolotukhin.ai/zinc/harnesses/setup-pi.mjs -o setup-pi.mjs
node setup-pi.mjs setup --project ../my-project
node setup-pi.mjs check --project ../my-project
node setup-pi.mjs run --project ../my-project
```

Use an existing project directory. The helper prints the profile path under
`$XDG_STATE_HOME/zinc/pi/` or `~/.local/state/zinc/pi/`. Each profile contains
a `models.json` provider for ZINC and compaction settings sized for the
discovered context. Interactive sessions use that profile. A one-shot task
uses a temporary session.

`check` compares the model ID and context against the live server and checks
that Pi registers the model. Where the model [reads pictures](API.md#pictures), the
profile lets Pi send them. If you change the server's model or context, run
`setup --force` for the project and check it again. Use `--output` during
setup to override the default budget per reply: a quarter of the context up to
4,096 tokens or, if that is more, an eighth up to 32,768. Pi compacts a conversation
once less than one such reply fits behind it.

## Run a first task

```bash
node setup-pi.mjs run --project ../my-project -- \
  "Read README.md and summarize how to run the project."
```

For editing tasks, review the diff and run the project's checks separately.

## Connect to a remote server

Use the forwarded loopback address from an SSH tunnel or the base URL of an
authenticated HTTPS gateway. Pass the key as an environment variable name.

```bash
node setup-pi.mjs setup --project ../my-project \
  --base-url https://inference.example.com/v1 --api-key-env ZINC_API_KEY
node setup-pi.mjs check --project ../my-project
```

Keep `ZINC_API_KEY` set when running Pi. The provider stores the variable
reference. For manual setup in an existing Pi profile, use the
`openai-completions` API, the ZINC base ending in `/v1`, the active model ID
and its discovered context. [Pi model configuration](https://github.com/earendil-works/pi/blob/v1.7.0/packages/coding-agent/docs/models.md#configure-a-compatible-endpoint)

## Tested scope

The Pi 1.7.0 protocol test streams a file-read tool call, runs Pi's tool in a
fixture project, and verifies the result in the next request. Tool behavior
on a live server depends on the checkpoint and context.
[Protocol test](https://github.com/zolotukhin/zinc/blob/main/tools/setup_pi.test.ts)
