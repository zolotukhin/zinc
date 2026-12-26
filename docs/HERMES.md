# Hermes Agent with ZINC

Use Nous Research Hermes Agent for local chat and project tasks. Hermes runs on
the client machine and sends model requests to ZINC over Chat Completions.
Install ZINC on the GPU machine and use Node.js 22 or newer for the setup helper.

## Start ZINC with a 64K context

Hermes requires at least **64,000 tokens per request slot**. The helper checks
the running server's capacity. The 4K Inkling chat quickstart and the 16K
OpenClaw and OpenCode examples are below that floor. Use a tool-capable model
that has room for a 65,536-token KV cache on your GPU.
[Hermes context requirements](https://hermes-agent.nousresearch.com/docs/getting-started/quickstart/)

Start with Qwen 3.5 9B on the RX 9070 XT. The 32 GB Radeon AI PRO R9700 also
has a recorded 64K ROCm configuration with Qwen 3.8 27B.
[ROCm context and memory guide](ROCM.md#context-kv-cache-and-mtp)

```bash
zinc model pull qwen35-9b-q4k-m
zinc serve --model-id qwen35-9b-q4k-m -c 65536 --parallel 1 --port 9090
```

On a 32 GB R9700 with the HIP archive, ZINC's main model
[Qwen4 35B-A3B](ROCM.md#qwen4-35b-a3b) defaults to 393,216 tokens (262,144
before 0.5.1) on one slot, which meets the Hermes floor without `-c`.

```bash
zinc model pull qwen4-35b-a3b-q4k-m
zinc serve --model-id qwen4-35b-a3b-q4k-m --parallel 1 --port 9090
```

For one Hermes session, keep `--parallel 1`: that one slot has the whole
context, drafts and samples at the request's temperature. For up to eight
sessions on one card, serve as many slots. Each takes up to 262,144 tokens
(in 0.5.1, four slots had 65,536 each, and more had less than the floor):

```bash
zinc serve --model-id qwen4-35b-a3b-q4k-m --parallel 4 --port 9090
```

The four slots decode together, each session at its own sampling settings
and without drafting. In builds after 0.5.1 the sessions draft while only
one or two of them decode. Each slot keeps its session's conversation between turns, so a
turn prefills only what it adds. On the R9700, four 52K to 56K-token
conversations took 35 s for their first turn together and 1.4 s for the
next, then decoded at 57 tok/s each, against 110 for one alone. Sessions of
more than 262,144 tokens together use system memory for the rest
([serving](ROCM.md#qwen4-35b-a3b)).

## Install Hermes and connect the project

On the client machine, install Hermes Agent if you need it.
[Nous Research installation guide](https://hermes-agent.nousresearch.com/docs/getting-started/installation/)

```bash
curl -fL https://hermes-agent.nousresearch.com/install.sh -o hermes-install.sh
bash hermes-install.sh --non-interactive --skip-browser --skip-computer-use
export PATH="$HOME/.local/bin:$PATH"
```

In the directory where you downloaded the helper, point `--project` at the
existing directory Hermes should work in.

```bash
curl -fL https://zolotukhin.ai/zinc/harnesses/setup-hermes.mjs -o setup-hermes.mjs
node setup-hermes.mjs setup --project ../my-project
node setup-hermes.mjs check --project ../my-project
node setup-hermes.mjs run --project ../my-project
```

`setup` discovers the loaded model ID and live context and prints the new
configuration path. Hermes stores sessions and memory for this project under
`~/.local/state/zinc/hermes/` or `$XDG_STATE_HOME/zinc/hermes/`. `check` has Hermes
read that configuration and verifies that the model and capacity still match
the server. Both commands run without model generation. If you switch models
or resize the window, use `setup --force` to refresh this project's config.

Pass a prompt after `run --` for a one-shot turn.

```bash
node setup-hermes.mjs run --project ../my-project -- \
  "Read the README and list the commands for running its tests."
```

File, terminal, skills, and memory tools run in the Hermes client profile.
Local tools have the permissions of your account. If you ask for a change,
review the diff and run the project's tests yourself.
Hermes starts a project gateway for chat. Allow time for the first launch.
An auto-started gateway exits after clients disconnect and it has been idle
for 30 seconds. The profile uses installed dependencies for the local toolsets.

## Connect to a remote GPU

Use an [SSH tunnel](OPENCODE.md#use-your-own-endpoint) to keep the default
loopback address. For a protected gateway, pass its URL and the name of the
environment variable holding its API key. The profile stores the variable
name.

```bash
node setup-hermes.mjs setup --project ../my-project \
  --base-url "$ZINC_API_BASE_URL" --api-key-env ZINC_API_KEY
```

Use `--hermes-bin <path>` with `check` or `run` if Hermes is installed outside
your PATH.

## Validation

The released Hermes Agent v0.23.5 client completed a streamed tool-call round
against a CPU ZINC API fixture. It read a project file, returned its contents
with the matching tool-call ID, then consumed the final streamed answer.
[Hermes Agent v0.23.5](https://github.com/NousResearch/hermes-agent/releases/tag/v0.23.5)

On the 16 GB RX 9070 XT, Hermes completed a live `read_file` task against each
ZINC v0.1.3 binary, ROCm and Vulkan, with Qwen 3.5 9B Q4_K_M and a 65,536-token
slot. Both answers contained the file's independently generated contents
and both servers passed a health check afterwards. The ROCm run used 7.2.1
with an isolated Ubuntu 24.04 userspace.

These checks cover one tool round. Model accuracy across several tools and
long sessions needs its own task evaluation. ZINC's current Inkling 2 Mini
integration covers text inference. Use the tested Qwen checkpoint for tools.
