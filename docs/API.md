# ZINC Serving API Reference

ZINC exposes a local OpenAI-compatible HTTP API. Point OpenAI-style clients at
the server by changing the base URL.

For a first connection, follow [Run models and connect apps](RUNNING_ZINC.md#start-the-api).
This page is the request/response reference. Examples use port 9090 and the
installed `zinc` command. Use the loaded model ID from `/v1/models` when copying
requests; older ROCm/CUDA builds use GGUF filenames, and 0.1.2 native serving
uses catalog IDs for known installed models.

Jump to [backend coverage](#backend-coverage), [endpoints](#endpoints),
[chat requests](#post-v1-chat-completions), [model discovery](#get-v1-models)
or [errors](#error-responses). Client recipes are in [OpenClaw](/zinc/docs/openclaw/),
[OpenCode](/zinc/docs/opencode/), [Hermes Agent](/zinc/docs/hermes/) and
[Pi](/zinc/docs/pi/).

## Backend coverage

Each executable contains one backend. Check `zinc --version` before selecting
an interface or copying server settings. HIP / ROCm is the AMD RDNA backend;
Vulkan serves Intel Arc and remains the legacy AMD path. Metal is a macOS
preview, and CUDA is experimental. The table describes the current source
tree, including the Metal preview and experimental CUDA. On an installed
release, confirm with `zinc --help` and `GET /v1/capabilities`.

| Feature           | Vulkan / Metal                  | ROCm / CUDA                                                                                                                                                      |
| ----------------- | ------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Chat responses    | JSON default; SSE optional      | JSON default; SSE optional (SSE default up to 0.2.0)                                                                                                             |
| Raw responses     | JSON default; SSE optional      | JSON default; SSE optional (SSE default up to 0.2.0)                                                                                                             |
| Chat sampling     | Supported                       | Qwen4 and Muse Glimmer 1.5 on HIP; other models greedy                                                                                                           |
| Serving           | Serialized; requests queue      | Batched; Gemma MoE and Inkling use one slot, Qwen 3.5-3.8 and Gemma 4 31B too past 131,072 tokens, and Qwen4 up to 0.7.0 (later eight on a 32 GB card)           |
| Default context   | Auto-sized                      | 2,048 per slot; managed Qwen4 1,048,576, Muse Glimmer 1.5 524,288, Qwen 3.5-3.8, Inkling and Gemma 4 262,144 (Gemma 4 31B fitted on Q8: 253,952 on a 32 GB card) |
| Models            | Catalog and hot switching       | Installed-model switching                                                                                                                                        |
| Browser chat      | Included                        | HIP only                                                                                                                                                         |
| Prefix reuse      | Eligible Vulkan models          | HIP: Qwen4, Muse Glimmer 1.5, and one-slot Qwen 3.5-3.8 and Inkling ([which](ROCM_AGENT_CONTEXT.md#reuse-repeated-prompt-prefixes))                              |
| Chat stop strings | Applied                         | Ignored                                                                                                                                                          |
| Health details    | Model, queue, uptime and memory | Status, backend, context, queue and uptime                                                                                                                       |

Both chat APIs accept `max_completion_tokens` and `max_tokens`; tools depend on
the model template. A chat that sets neither gets the model's whole reply on
ROCm/CUDA ([limits](#post-v1chatcompletions)) and at most 256 tokens on
Vulkan/Metal. On ROCm/CUDA, `-c 0` selects the default context: 2,048 tokens per
slot, or 1,048,576 for managed Qwen4 (393,216 up to 0.6.0; less where the card
or system memory is short), 262,144 for managed Qwen 3.5-3.8 and Inkling (fitted
to the card), Gemma 4 26B-A4B (F32, fitted to the card) and Gemma 4 31B (Q8
where F32 cannot fit, fitted to the card: 253,952 on a 32 GB card), and 524,288
for Muse Glimmer 1.5 (262,144 in 0.6.0). Native health returns 503 after GPU
execution failure. On ROCm/CUDA, a zero output limit uses the remaining context
budget; send a positive limit for bounded portable requests.

ROCm setup, runtime dependencies and optional KV/MTP controls are documented in
the [ROCm guide](ROCM.md). Vulkan and ROCm use independent device lists, driver
stacks and benchmark results. Release qualification is narrower than source
compatibility; consult the [binary release guide](GETTING_STARTED.md).

See [HIP browser chat and model lifecycle](#hip-browser-chat-and-model-lifecycle)
for details. For portable clients, set `stream` explicitly, get the loaded model
from `/v1/models`, and check `/v1/capabilities` for optional behavior.

## Capability discovery

The Linux 0.1.1 releases include `GET /v1/capabilities` and the additional
health fields below. Current Metal/CUDA source builds implement this schema
too, while remaining preview/experimental backends. These fields are absent
in 0.1.0. Check `zinc --version`; on older servers, fall back to `/health` and
`/v1/models` when the endpoint returns 404.

```bash
curl --fail http://localhost:9090/v1/capabilities
```

All four backends return the same schema:

| Field            | Meaning                                                                                                                                                                                                                          |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `schema_version` | `1`; clients must tolerate additive fields.                                                                                                                                                                                      |
| `build`          | `version`, `commit`, `target`, `optimize`, and compiled `backend`.                                                                                                                                                               |
| `backend`        | `vulkan`, `metal`, `rocm`, or `cuda`.                                                                                                                                                                                            |
| `active_model`   | Loaded ID matching `/v1/models`, or null when idle. HIP 0.1.2 uses catalog IDs for known models. Older native builds use GGUF basenames.                                                                                         |
| `context_length` | Live capacity per request/slot, or null when idle.                                                                                                                                                                               |
| `capabilities`   | Boolean `chat_completions`, `text_completions`, `chat_streaming`, `text_streaming`, `model_management`, `model_switching`, `browser_ui`, `sampling`, `image_input`, and `chat_session_reuse`; `tool_calls` is `model_dependent`. |

Healthy `/health` responses include these fields and preserve their existing
backend-specific fields. Vulkan/Metal's legacy `model` remains a display name;
use `active_model` as the request ID. An unloaded server can be
healthy while `active_model` and `context_length` are null. Native execution
failure still returns HTTP 503. Discovery describes features; it does not
execute a request or qualify a model's output quality.

`chat_session_reuse` reflects the currently loaded eligible model and is false
when absent or unqualified. On older servers, use the existing `/health` and
`/v1/models` fields, set `stream` explicitly, and treat missing capability flags
as unknown. See [Run models and connect apps](RUNNING_ZINC.md) for the complete workflow.

## Status and compatibility limits

- Vulkan/Metal serialize generation behind one engine lock. `--parallel` bounds
  requests in flight; it does not multiply decode throughput. ROCm/CUDA use their
  batched worker; model and memory constraints still apply.
- `/v1/embeddings`, `/v1/audio/*`, fine-tuning and the OpenAI batch
  API are not implemented. Batched GPU decode is separate from the batch API.
- Qwen4 35B-A3B and Muse Glimmer 1.5 on ROCm read [pictures](#pictures), since
  0.7.0. Every other model answers a request that has some with a 400.
- On Vulkan/Metal the raw `/v1/completions` route ignores sampling controls;
  use chat there. On HIP, Qwen4 samples on both routes; other ROCm/CUDA models
  are greedy on both.
- `/health` advertises `capabilities.chat_session_reuse` only on Vulkan with an
  eligible attention-only model. Clients may send a per-conversation
  `session_id` when this is true. Missing or false capability means full
  requests without assumed cache support; changed or displaced prefixes fall
  back to full prefill.
- Vulkan 0.1.1 uses canonical prefix replay by default for Intel
  Xe2 Gemma MoE. `ZINC_CHAT_PREFIX_ROLLBACK=0` disables it; `=1` opts other
  eligible attention-only models into this control. It preserves only the exact
  shared prefix and recomputes the changed suffix, including a dropped Gemma
  thinking header. It requires the same resident session/model and live KV
  pages, excludes recurrent and MTP state, and leaves at least one prompt token
  to refresh logits. Other models keep their existing transcript-reuse default.
- Tool calling depends on the model's chat template and output quality. Qwen
  uses ChatML/JSON tool envelopes; Gemma uses its native tool protocol. ZINC
  returns tool calls and accepts tool results; the client executes the tools.

## Endpoints

| Method | Path                   | Available on                            |
| ------ | ---------------------- | --------------------------------------- |
| POST   | `/v1/chat/completions` | All four backends                       |
| POST   | `/v1/completions`      | All four backends                       |
| GET    | `/v1/capabilities`     | Linux 0.1.1+; current Metal/CUDA source |
| GET    | `/v1/models`           | All four backends; different detail     |
| GET    | `/health`              | All four backends; different detail     |
| POST   | `/v1/models/pull`      | Vulkan / Metal                          |
| POST   | `/v1/models/activate`  | Vulkan, HIP, Metal, experimental CUDA   |
| POST   | `/v1/models/unload`    | Vulkan, HIP, Metal, experimental CUDA   |
| POST   | `/v1/models/remove`    | Vulkan / Metal                          |
| GET    | `/` or `/chat`         | Vulkan, HIP and Metal                   |
| GET    | `/stats`               | ROCm / CUDA                             |
| POST   | `/generate`            | ROCm / CUDA; raw completion alias       |

Unavailable endpoints return 404; native endpoint coverage is version-specific.
Set `stream` explicitly for both
completion routes. The coverage matrix above describes their response defaults.

## HIP browser chat and model lifecycle

HIP 0.1.2 serves browser chat at `GET /` and `GET /chat`. HIP 0.1.2 and current
experimental CUDA support switching among installed models from the startup
model's directory and managed cache. It never accepts an arbitrary path
from an HTTP client. Known files use catalog IDs; generation also accepts the
previous GGUF-basename alias. Unknown siblings remain unavailable for activation.

`/health` and `/v1/capabilities` preserve the versioned discovery schema and
advertise model switching/unload. `/v1/models` retains `created: 0` and `owned_by`
and lists installed candidates, with context/thinking/MTP details for the active
model only. When unloaded, `active_model` and `context_length` are null and the
legacy `model` alias is empty. Generation then returns 503 until a model is loaded.

A switch releases the old model before allocating its replacement. Invalid
metadata, incompatible cache settings and conservative context/slot memory bounds
are checked first. Load failures attempt to restore the previous model; a failed
restore leaves the server unloaded. Active/queued generation holds a lifecycle
lease, so conflicting native management requests return 409 instead of freeing
in-use resources. The built-in UI keeps a draft across unload/reload and offers
these operations only when the running server advertises them.

On HIP, Qwen4 honors `temperature`, `top_p`, `top_k`, `seed` and
`repetition_penalty`; other HIP and CUDA models decode greedily, and
`capabilities.sampling` says which applies to the loaded model. Use the
`zinc model` CLI to download or remove cached weights on HIP and CUDA.

## POST /v1/chat/completions

Generate a chat completion from a message list.

### Request

```json
{
  "model": "qwen35-9b-q4k-m",
  "session_id": "chat-123",
  "messages": [
    { "role": "system", "content": "You are a helpful assistant." },
    { "role": "user", "content": "What is the capital of France?" }
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "enable_thinking": false,
  "stream": true
}
```

| Field                   | Type             | Default       | Description                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ----------------------- | ---------------- | ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `model`                 | string           | current model | Activates an installed model if different, when the server advertises model switching.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `session_id`            | string           | empty         | Optional prompt-reuse key only when `/health` advertises `capabilities.chat_session_reuse`; other backends ignore it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `messages`              | array            | required      | OpenAI-style messages. `content` may be a string, `null`, or an array of text and [picture](#pictures) blocks. Other blocks are ignored.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `max_completion_tokens` | integer or null  | see below     | Maximum generated tokens before context-budget clamping. Supported by modern OpenAI-compatible clients, including OpenCode 2.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `max_tokens`            | integer or null  | see below     | Legacy alias of `max_completion_tokens`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `temperature`           | float            | 0.0           | Sampling temperature. `0` uses greedy decoding. Values are clamped to `0..2`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `top_p`                 | float            | 1.0           | Nucleus sampling threshold, clamped to `0..1`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `top_k`                 | integer          | 64            | Samples among the k most likely tokens. On HIP, 0 or a negative value uses 128, the most kept; Vulkan always uses 64.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `seed`                  | integer          | random        | HIP Qwen4: the same seed, prompt and settings give the same text, with MTP drafting on or off, except after a prompt-lookup draft of more than 7 tokens (`ZINC_MTP_LOOKUP_MAX=7` avoids them). Vulkan ignores it.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `repetition_penalty`    | float            | 1.0           | HIP Qwen4: lowers the logits of tokens this reply already generated, clamped to `1..2`. Vulkan applies 1.08 whenever it samples.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `enable_thinking`       | boolean          | model default | Controls reasoning for compatible templates. Vulkan/Metal also apply the managed catalog's stability policy. Tool requests normally suppress thinking unless explicitly enabled; Muse Glimmer 1.5 and Inkling 2 keep it on. Model/template behavior still varies.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `chat_template_kwargs`  | object           | none          | Template switches sent by clients of other OpenAI-compatible servers. `enable_thinking` here applies when the top-level field is unset and the model's template reads it (Qwen); `reasoning_effort` here applies when the top-level field is unset; Qwen4 reads `preserve_thinking` (see [Reasoning](#reasoning)); other keys are ignored.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `reasoning_effort`      | string           | none          | Qwen4: `xhigh`, `high`, `low` or `off`, and OpenAI's `medium` (as `high`), `minimal` (as `low`) and `none` (as `off`). `off` turns thinking off and the others turn it on at that effort, tool requests included; another value, or one that contradicts `enable_thinking`, is a 400. Muse Glimmer 1.5: `xhigh` (its default), `high`, `medium` or `low`, the reasoning strengths it was trained with (512, 256, 32 and 8); `minimal`, `none` and `off` count as `low`, since it always reasons, and the last two also leave the reasoning out of the reply, as `enable_thinking: false` does. Inkling 2 (since 0.6.0): `max` or `xhigh` (0.99), `high` (0.9, its default), `medium` (0.7), `low` (0.2), `minimal` (0.1) and `none` or `off` (0), the levels of its chat template; it reasons a little even at 0, and then the reply leaves that out. All three take `max` as `xhigh`. Other models ignore it. |
| `reasoning_format`      | string           | `auto`        | ROCm/CUDA: `none` keeps a reply's reasoning inline in `content`, ahead of its `</think>`; `auto` (or `deepseek`) returns it in `reasoning_content`. Another value is a 400. See [Reasoning](#reasoning).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `stream`                | boolean          | `false`       | Enable Server-Sent Events streaming. Defaults to `false` on every backend; ROCm/CUDA servers up to 0.2.0 defaulted to `true`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `tools`                 | array            | empty         | OpenAI function-tool definitions. Rendered in the model's own tool format: Qwen/ChatML, Gemma or, on ROCm and CUDA, that of Muse Glimmer 1.5 and Inkling 2.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `tool_choice`           | string or object | `auto`        | `"none"` suppresses tool injection. `"auto"` allows tool selection. `"required"` prefills a single tool where the template supports it, and otherwise asks for a call in the prompt. Function-object choices currently fall back to automatic choice.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

Both chat token-limit names use the same budget. If both are non-null, their
values must agree; conflicting limits return HTTP 400 before inference. Without
either, a ROCm/CUDA reply goes on until the model ends it or the context is full
since 0.7.0; before, it stopped after 256 tokens. Start the server
with `-n` to set another limit for such requests. Vulkan/Metal stop after 256.
Raw `/v1/completions` uses `max_tokens`, or else `-n`, or else 256.

ROCm/CUDA also retain legacy `n_predict` as a fallback when neither standard
chat limit is set, or when raw `max_tokens` is absent. Standard token-limit
fields take precedence over `n_predict`; it is not a third consistency alias.
Vulkan/Metal do not use this native compatibility field.

Supported message roles:

| Role        | Description                                                                                                                                    |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `system`    | System prompt.                                                                                                                                 |
| `user`      | User message.                                                                                                                                  |
| `assistant` | Previous assistant response. May include historical `tool_calls`, and its reasoning in `reasoning_content` (or `reasoning`, `reasoning_text`). |
| `tool`      | Tool result message with `tool_call_id`; rendered in the model's native tool-response format.                                                  |

On Vulkan and Metal, a request with no `system` or `developer` message and
thinking not enabled gets a default system turn, `You are a helpful
assistant. Answer directly. Do not show analysis.`, ahead of the first
message. ROCm and CUDA add it only to tool requests. Gemma, Inkling and, on
ROCm and CUDA, Muse Glimmer skip it, since their templates write their own.
Send any system message, even a short one, to replace it.

### Pictures

Since 0.7.0, two models read pictures on ROCm: Qwen4 35B-A3B
([setup, sizes and speed](ROCM.md#pictures)) and Muse Glimmer 1.5
([the same for it](ROCM_GLIMMER.md#pictures)). A picture is a block in a message's
`content`, in the place where the model shall see it, also in a tool's result:

```json
{
  "messages": [
    {
      "role": "user",
      "content": [
        { "type": "text", "text": "What does this invoice add up to?" },
        { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw0KGgo..." } }
      ]
    }
  ]
}
```

- **Where it is.** In the request itself, as base64 in a `data:` URL. The server
  fetches nothing from the web and opens no files, so another URL gets a 400.
- **Files.** PNG, JPEG, WebP and GIF, of up to 64 million pixels and 30,000 along a
  side. An animation counts as its first frame. A request can have 256 MiB, and a
  larger one gets a 413. Another format, a damaged file and pictures that do not fit
  the context get a 400 that says which picture it was.
- **Tokens.** Qwen4 reads a token for every 32 by 32 pixels, Glimmer for every 28 by
  28, 4,096 for a picture at the most, and a larger one is made smaller. `"detail"`
  beside the `url` changes that: `"low"` limits it to 256, and `"high"` lets Qwen4 read
  up to 16,384. They count as prompt tokens in `usage` and take their place in the
  context.
- **Turns.** Send earlier pictures again with the conversation, like its text. What
  the slot still holds is not read again.
- Blocks of the types `input_image` and `image` work too, and `image_url` may be the
  URL itself.

`capabilities.image_input` in `/health` and `/v1/capabilities` says whether the
loaded model reads pictures, and since 0.7.0 its `input_modalities` in
`/v1/models` lists `image`. A model that does not answers with a 400 instead of
leaving them out.

### Tool Calling

Tool calling is enabled by default and can be disabled with:

```bash
ZINC_TOOL_CALLING=0 zinc --model-id qwen35-9b-q4k-m
```

ZINC never executes tools. It only renders tool definitions into the prompt,
parses the calls a model writes in its own format, returns structured
`tool_calls`, and accepts subsequent `role: "tool"` result messages from the
client. The [JSON-prefill tool guide](JSON_PREFILL_TOOL_CALLS.md) documents
required-single-tool prefixes, their CPU regressions and verified API controls.

| Model                       | Tool calls                                 |
| --------------------------- | ------------------------------------------ |
| Qwen 3.x, Qwen4, Gemma      | Every backend that runs the model          |
| Muse Glimmer 1.5, Inkling 2 | ROCm and CUDA, since 0.6.0                 |
| Other chat formats          | No: the definitions stay out of the prompt |

Muse Glimmer 1.5 and Inkling 2 write each call as a message of its own, often
after reasoning and a short update for the user. A reply can therefore have
`reasoning_content`, `content` and `tool_calls` together. They reason in tool
requests unless `enable_thinking` is `false`. A call that is cut off or
malformed is not repaired: its text stays in `content`. Only the model's own
control tokens separate messages, so a reply or a call may quote them from a
file. Send a turn's `reasoning_content` back with its `tool_calls`: both
chat templates keep it in the history, where the model sees why it made a call.

Example request:

```json
{
  "model": "qwen35-9b-q4k-m",
  "messages": [{ "role": "user", "content": "What time is it in UTC?" }],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_time",
        "description": "Return the current time for a timezone.",
        "parameters": {
          "type": "object",
          "properties": {
            "timezone": { "type": "string" }
          },
          "required": ["timezone"]
        }
      }
    }
  ],
  "tool_choice": "auto",
  "stream": false
}
```

Non-streaming tool-call response shape:

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1711500000,
  "model": "Qwen 3.5 9B Q4_K_M",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": null,
        "tool_calls": [
          {
            "id": "call_0",
            "type": "function",
            "function": {
              "name": "get_time",
              "arguments": "{\"timezone\":\"UTC\"}"
            }
          }
        ]
      },
      "finish_reason": "tool_calls"
    }
  ],
  "usage": {
    "prompt_tokens": 128,
    "completion_tokens": 12,
    "total_tokens": 140
  }
}
```

### Response

Non-streaming responses use the OpenAI chat-completion shape:

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1711500000,
  "model": "Qwen 3.5 9B Q4_K_M",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The capital of France is Paris."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 24,
    "completion_tokens": 8,
    "total_tokens": 32
  }
}
```

The ROCm and CUDA servers add `prompt_tokens_details.cached_tokens` to `usage`, the
prompt tokens that an earlier request had read already, as in the next turn of a
conversation. `prompt_tokens` counts them too.

When `stream: true`, the server responds with `Content-Type:
text/event-stream`. The first chunk includes the assistant role, content chunks
follow, and the final chunk carries `finish_reason`.

```text
data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1711500000,"model":"Qwen 3.5 9B Q4_K_M","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1711500000,"model":"Qwen 3.5 9B Q4_K_M","choices":[{"index":0,"delta":{"content":"Paris"},"finish_reason":null}]}

data: {"id":"chatcmpl-abc123","object":"chat.completion.chunk","created":1711500000,"model":"Qwen 3.5 9B Q4_K_M","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

Streaming tool calls are emitted atomically as `delta.tool_calls` chunks, with
`finish_reason: "tool_calls"` in the final chunk when a tool call was produced.
Text that a model writes ahead of a call comes in `content`; a complete reply
from the Vulkan/Metal server, and from ROCm and CUDA up to 0.5.1, leaves it out.

#### Reasoning

In 0.5.1 and later, when the chat prompt opens the model's
reasoning (Qwen with thinking on, which ends the prompt on `<think>`), the
ROCm and CUDA servers return that reasoning apart from the answer, as other
OpenAI-compatible servers do: in `message.reasoning_content`, with the answer
after `</think>` in `content`. A stream sends it as `delta.reasoning_content`
chunks before the `delta.content` ones; together the chunks add up to the
same split, without the whitespace around the tag. The field is left out when
a reply has no reasoning. A reply that ends before it closes its reasoning
(a token limit, a loop cut) has all of it in `reasoning_content` and an empty
`content`. On a tool-call turn the calls are parsed from the answer only, and
the reasoning comes with them. `"reasoning_format": "none"` keeps the earlier
form: the reasoning inline in `content`, ending in a bare `</think>`.

Since 0.6.0 they also do this for Muse Glimmer and Inkling, which write their
reasoning to a channel of its own; there `none` puts it in a `<think>` block.
Such a model can reason, tell the user something and reason again: the parts of
each field are joined with a blank line. Vulkan and Metal still return
reasoning inline, as Gemma and OpenAI's MoE format do on every backend.

On both servers, an assistant turn in the request may carry its reasoning in
`reasoning_content`, `reasoning` or `reasoning_text`, the first that is a
non-empty string. Qwen4 renders it inside that turn's think block, as its
template does, and Muse Glimmer 1.5 and Inkling 2 as a message ahead of the
answer or the calls. Qwen4 also reads reasoning that a client replays inline: a
leading `<think>...</think>` block, or text ahead of a bare `</think>`, as a
client stores a reply streamed in the inline form. A field wins over inline
reasoning. Qwen4 keeps every turn's reasoning in the prompt unless
`chat_template_kwargs.preserve_thinking` is `false`, which keeps it only on
the turns from the last user message on.

#### Loops the server ends

A chat request without tools ends early when the model falls into a loop. The
server looks at the end of the open reasoning, or of the visible answer, as
the model writes: the Vulkan and Metal server after every token, the ROCm and
CUDA server after every batch of tokens that ends a line, and at least every 16
tokens. The built-in chat UI does not check for loops itself; it shows the
server's `zinc_finish_detail`. Set `ZINC_LOOP_CHECK=0` in the server's
environment to turn the check off. The reasoning and the answer are judged
differently:

The check on ROCm and CUDA, the check of Inkling 2 Mini's chats and
`ZINC_LOOP_CHECK` came with 0.5.1. The 0.5.0 archives check only on the Vulkan
and Metal server, and not Inkling's chats.

- **Reasoning** is cut when one block of at least 16 bytes and 8 letters
  repeats back to back at least four times over at least 2 KiB, or when a
  3 KiB stretch is made mostly (75%) of prose lines it already wrote in that
  stretch. A model that thinks before answering drafts what it was asked for
  in its reasoning, so a draft up to about 2 KiB is kept. A numbered list that
  cycles the same items while its counter rises counts too, once its block is
  64 bytes, spans two or more lines, and its numbers only count up; rows of
  data, whose numbers vary, do not.
- **The visible answer** needs much more: eight copies over at least 2 KiB, or
  a 3 KiB stretch made mostly (75%) of prose lines it already wrote in that
  stretch, which catches a model cycling a few phrasings. Only prose lines
  count there (three or more words, mostly words), so the repeated lines of
  code, JSON, YAML and tables do not. A request for one line ten times, a
  table of identical rows, or a config file of numbered workers is kept; a
  request to repeat output past about 2 KiB is cut, and a loop runs on and is
  cut a few KiB in.

Separately from loops, the Vulkan and Metal server ends a non-streamed answer
with thinking on where the model restarts it: where its first 96 bytes come
again at the start of a line, the rest is dropped (assistant turns sent back as
history are trimmed the same way). An answer whose first line comes again right
away, such as one line asked for ten times, is kept; a block of several lines
asked for more than once is cut to its first copy.

The server then ends generation, logs a warning, and reports the cut beside
`finish_reason: "stop"`, in the non-streaming choice and in the final
streaming chunk. A non-streaming reply keeps the text up to the end of the
block's first copy (for repeated lines, up to the first line repeated). A
stream has already delivered what was generated before the loop was found.

```json
{
  "index": 0,
  "message": { "role": "assistant", "content": "" },
  "finish_reason": "stop",
  "zinc_finish_detail": "reasoning_loop"
}
```

`zinc_finish_detail` is `reasoning_loop` for a loop inside the reasoning, which
leaves no answer, and `answer_loop` for one in the visible answer. Without it,
`stop` means the model ended or a stop sequence matched. Output that is meant
to repeat past about 2 KiB is cut like a loop. Inkling 2 Mini's reasoning is
checked whether or not the request shows it. Requests with tools and raw
`/v1/completions` are not checked.

### curl

```bash
curl http://localhost:9090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen35-9b-q4k-m",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "max_tokens": 64,
    "stream": false
  }'

curl -N http://localhost:9090/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen35-9b-q4k-m",
    "messages": [{"role": "user", "content": "Explain gravity briefly."}],
    "max_tokens": 128,
    "stream": true
  }'
```

---

### MTP capability and execution status

Per-request MTP control and completion metadata are available in HIP 0.1.2
and current experimental CUDA.

Native HIP/ROCm and experimental CUDA serving report `supports_mtp`,
`mtp_default_enabled`, `mtp_request_control`, and `mtp_unavailable_reason` on
`/health` and the active `/v1/models` entry. Support requires a model with a
compatible NextN/MTP block (Qwen 3.8 27B, Qwen4 35B-A3B) or, for Qwen4, its block
drafter, one request slot (Qwen4 drafts with 2 to 8 slots too since 0.6.0), and
successfully prepared GPU state. ROCm defaults
on; CUDA defaults off. An explicit `ZINC_MTP=0` remains an operator kill switch.

ROCm builds from ZINC 0.1.3 onward also expose this control for
[Inkling 2 Mini DSpark](RUNNING_ZINC.md#inkling-2-mini-on-amd-rdna4)
when the server loads its companion GGUF. Inkling drafting defaults off.

When `mtp_request_control` is true, chat and raw completions accept nullable
`enable_mtp`: `true` requests MTP and returns 400 if unavailable; `false` selects
ordinary decode for this request; omission or `null` follows the server default.
Each queued request keeps its own choice. Vulkan/Metal report request control as
false and reject explicit overrides. Vulkan retains its existing global MTP
policy and verifier; a missing support/default flag is unknown, not false.

Capability describes the initialized model/runtime, not a claim that a reply
used MTP. The chat UI uses `mtp_default_enabled` until the user chooses a mode;
unsupported or unreported capability never silently becomes an opt-in.

On native HIP/ROCm and CUDA, the final SSE chunk (before `[DONE]`) and
non-streaming completion contain an
`mtp` object:

```json
{
  "mtp": {
    "requested": null,
    "enabled": true,
    "used": true,
    "drafted": 24,
    "accepted": 18,
    "cycles": 12,
    "fallback_reason": null
  }
}
```

`requested` preserves the nullable request option; `enabled` is the resolved
policy. `used` and the counters describe execution, so enabling MTP does not by
itself justify showing it as active. A request that falls back to ordinary
decoding reports `used: false` and a `fallback_reason`. No speedup is implied by
support, activation, or draft acceptance alone.

With several Qwen4 slots all requests draft since 0.7.0. With the MTP block instead
of the block drafter, and up to 0.6.0, they draft while at most six decode, so the
counters may cover a part of the reply. One that never drafted reports `used: false`
and `Decoded together with other requests, without drafts.`

## POST /v1/completions

The request/JSON example below applies to all backends. Every backend replies
with JSON unless `stream` is `true`; ROCm/CUDA up to 0.2.0 defaulted to SSE. Linux Vulkan 0.1.1 and
current Metal source support raw SSE; the 0.1.0 Vulkan archives return JSON there.

Generate from a raw text prompt without applying a chat template.

### Request

```json
{
  "model": "qwen35-9b-q4k-m",
  "prompt": "The capital of France is",
  "max_tokens": 64,
  "stream": false
}
```

| Field                          | Type    | Default       | Description                                                                    |
| ------------------------------ | ------- | ------------- | ------------------------------------------------------------------------------ |
| `model`                        | string  | current model | May activate an installed model when the server advertises model switching.    |
| `prompt`                       | string  | required      | Raw text prompt.                                                               |
| `max_tokens`                   | integer | 256           | Maximum generated tokens before context-budget clamping.                       |
| `temperature`                  | float   | accepted      | Parsed for compatibility but not applied by this endpoint yet.                 |
| `stream`                       | boolean | `false`       | Enable SSE text chunks. ROCm/CUDA up to 0.2.0 defaulted to `true`.             |
| `stream_options.include_usage` | boolean | `false`       | On Vulkan/Metal, append a separate usage event before `[DONE]` when streaming. |

### Response

```json
{
  "id": "cmpl-abc123",
  "object": "text_completion",
  "created": 1711500000,
  "model": "Qwen 3.5 9B Q4_K_M",
  "choices": [
    {
      "index": 0,
      "text": " Paris.",
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 6,
    "completion_tokens": 2,
    "total_tokens": 8
  }
}
```

With `stream: true`, raw chunks use `choices[].text` and object
`text_completion`. They do not add assistant-role deltas or apply chat templates.
The final choice has empty text and a `stop` or `length` finish reason. When
`stream_options.include_usage` is true, a following event has empty `choices`
and total token usage. The stream ends with `data: [DONE]`.

Vulkan/Metal stream the same greedy continuation as their JSON route, including
safe handling of Unicode characters split across tokens. EOG tokens count toward
usage but are omitted from text. An unfinished Unicode character at the output
budget is omitted in both formats. Vulkan checks for a disconnected reader
during prefill and between decode tokens, then releases the generation slot.
The Metal preview checks during decode; it does not interrupt active prefill.

---

## GET /v1/models

Stable 0.1.1 CUDA/ROCm builds return a minimal list containing the loaded model:

```json
{
  "object": "list",
  "data": [
    {
      "id": "model.gguf",
      "object": "model",
      "created": 0,
      "owned_by": "zinc",
      "context_length": 32768
    }
  ]
}
```

In 0.1.1 native builds, `id` is the file basename including its extension,
and `context_length` is the capacity of one request slot. HIP 0.1.2 lists the
installed candidates and exposes activation and unload as described under
[HIP browser chat and model lifecycle](#hip-browser-chat-and-model-lifecycle).

Vulkan/Metal builds provide the fuller response below.

List the managed catalog for the server's current GPU profile, including install
state, active model, fit decisions, download progress, and active GPU memory
usage. ZINC loads one model into memory at a time.

The top-level `supports_model_management`, `supports_model_unload`, and
`supports_model_pull` flags describe the available controls. The built-in UI
uses these capabilities rather than assuming every server can download or swap
models. CUDA/ROCm serving lists its startup model and installed catalog models;
it can load or unload them, while `supports_model_pull: false` means downloads
must be installed with the model CLI first.

### Response

```json
{
  "object": "list",
  "supports_model_management": true,
  "supports_model_unload": true,
  "supports_model_pull": true,
  "profile": "amd-rdna4-32gb",
  "active_memory_used_bytes": 7100000000,
  "active_memory_budget_bytes": 34359738368,
  "active_memory_weights_bytes": 5600000000,
  "active_memory_runtime_bytes": 1500000000,
  "active_context_reserved_bytes": 536870912,
  "active_context_active_bytes": 131072,
  "active_context_tokens": 128,
  "active_context_capacity_tokens": 32768,
  "data": [
    {
      "id": "qwen35-9b-q4k-m",
      "object": "model",
      "created": 1711500000,
      "owned_by": "zinc",
      "context_length": 32768,
      "display_name": "Qwen 3.5 9B Q4_K_M",
      "release_date": "2026-02-28",
      "homepage_url": "https://huggingface.co/unsloth/Qwen3.5-9B-GGUF",
      "family": "qwen3.5",
      "quantization": "Q4_K_M",
      "size_bytes": 5680522464,
      "installed": true,
      "active": true,
      "managed": true,
      "supported_on_current_gpu": true,
      "fits_current_gpu": true,
      "required_vram_bytes": 7516192768,
      "required_vram_with_offload_bytes": 7516192768,
      "requires_offload_to_fit": false,
      "fit_source": "catalog",
      "status": "supported",
      "supports_thinking_toggle": true,
      "downloading": false,
      "download_phase": "idle",
      "downloaded_bytes": 0,
      "download_total_bytes": 0,
      "download_error": ""
    }
  ]
}
```

---

## POST /v1/models/pull

Download a supported managed model into the local cache. Downloads run in a
background thread; poll `GET /v1/models` for progress.

### Request

```json
{
  "model": "qwen35-9b-q4k-m"
}
```

### Responses

Already installed:

```json
{
  "object": "model.pull",
  "id": "qwen35-9b-q4k-m",
  "state": "installed"
}
```

Started download:

```json
{
  "object": "model.pull",
  "id": "qwen35-9b-q4k-m",
  "state": "downloading",
  "downloaded_bytes": 0,
  "download_total_bytes": 0
}
```

If the same model is already downloading, the server returns `202` with the
current `state`, `downloaded_bytes`, and `download_total_bytes`.

---

## POST /v1/models/activate

Activate an installed managed model in a running server. The model must exist in
the local managed cache and fit the current GPU budget.

### Request

```json
{
  "model": "qwen35-9b-q4k-m"
}
```

### Response

```json
{
  "object": "model.activation",
  "id": "qwen35-9b-q4k-m",
  "active": true
}
```

---

## POST /v1/models/unload

Release the current model, tokenizer, and inference buffers from GPU memory.
Downloaded model files and the persisted active selection remain available.
This operation is separate from removing a model from the cache.

### Request

```json
{
  "model": "qwen35-9b-q4k-m"
}
```

The optional `model` identifies the model the caller expects to be active.
If another client activated a different model, the server returns
`409 Conflict` and leaves that model loaded. An empty request object unloads
the current model. Repeating an unload while idle succeeds.

### Response

```json
{
  "object": "model.unload",
  "unloaded_from_gpu": true,
  "active": false,
  "deleted_model": false
}
```

Prompt-reuse state and active-context counters are cleared. Generation returns
`503` until a model is activated again. Vulkan/Metal unload waits for generation
to finish; CUDA/ROCm returns `409` while requests are active or queued so a
model change cannot interrupt their use of GPU resources.

---

## POST /v1/models/remove

Remove an installed managed model from the local cache. If the target model is
currently loaded, the request fails by default. Set `force: true` to unload it
first and then remove the cached files.

### Request

```json
{
  "model": "qwen35-9b-q4k-m",
  "force": false
}
```

### Response

```json
{
  "object": "model.remove",
  "id": "qwen35-9b-q4k-m",
  "removed": true,
  "unloaded_from_gpu": false,
  "cleared_active_selection": true,
  "deleted_model": true,
  "deleted_manifest": true,
  "removed_dir": true
}
```

Without `force`, a loaded target returns `409 Conflict` and the cached files
remain untouched. After a forced remove, the server may have no model loaded;
generation endpoints then return `503` until another model is activated or the
server is restarted with a model.

---

## GET /health

Server health check for monitoring and local UI state.

### Response

```json
{
  "status": "ok",
  "model": "Qwen 3.5 9B Q4_K_M",
  "supports_model_management": true,
  "supports_model_unload": true,
  "supports_model_pull": true,
  "active_requests": 1,
  "queued_requests": 0,
  "uptime_seconds": 3600,
  "gpu_memory_used_bytes": 10100000000,
  "gpu_memory_budget_bytes": 34359738368,
  "gpu_memory_weights_bytes": 8900000000,
  "gpu_memory_runtime_bytes": 1200000000,
  "gpu_context_reserved_bytes": 536870912,
  "gpu_context_active_bytes": 131072,
  "gpu_context_tokens": 128,
  "gpu_context_capacity_tokens": 4096
}
```

`model` is `"none"` when the server is running without a loaded model.

---

## Error Responses

Errors use an OpenAI-style envelope:

```json
{
  "error": {
    "message": "Field 'messages' is required",
    "type": "invalid_request_error",
    "code": 400
  }
}
```

| Status | Type                            | When                                                                                                                                                  |
| ------ | ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| 400    | `invalid_request_error`         | Malformed JSON, missing required fields, invalid parameters, unknown model id for management operations, unsupported or non-fitting model activation. |
| 400    | `context_length_exceeded`       | Prompt exceeds the active model context capacity.                                                                                                     |
| 404    | `model_not_found`               | Generation requested an unknown or not-installed managed model.                                                                                       |
| 404    | `not_found`                     | Unknown endpoint.                                                                                                                                     |
| 409    | `invalid_request_error`         | GPU already reserved, another model download is in progress, or removing the loaded model without `force: true`.                                      |
| 409    | `model_changed` or `model_busy` | Unload targeted a model that is no longer active, or CUDA/ROCm model management was requested with generation active or queued.                       |
| 501    | `unsupported_operation`         | Model-management endpoint used on a build/backend without management support.                                                                         |
| 503    | `service_unavailable`           | Generation requested while no model is loaded.                                                                                                        |
| 500    | `internal_error`                | Tokenization, GPU, inference, or response-size failure.                                                                                               |

## CORS And Connection Handling

- All endpoints include `Access-Control-Allow-Origin: *`.
- `OPTIONS` requests return `200 {}` for CORS preflight.
- Streaming responses use HTTP/1.1 chunked transfer encoding (`Content-Type: text/event-stream`, `Cache-Control: no-cache`, `Connection: keep-alive`, `Transfer-Encoding: chunked`).
- Client disconnection during streaming stops generation promptly.
- Non-streaming JSON responses send `Connection: close`. The HTML routes (`/`, `/chat`) also send `Connection: close`.

## Server Configuration

```text
zinc [options]
  -m, --model <path>       Path to GGUF model file
  --model-id <id>          Managed model id from the built-in catalog/cache
  -p, --port <port>        Server port (default: 8080; `zinc chat` defaults to 9090)
  -d, --device <id>        Vulkan/Metal index; ROCm/CUDA use native visibility environment variables
  -c, --context <size>     Vulkan/Metal: auto; ROCm/CUDA: 2048 tokens per slot (managed Qwen4 1048576, Muse Glimmer 1.5 524288, Qwen 3.5-3.8, Inkling and Gemma 4 262144; the Gemma 4 31B takes 253952 with Q8 K/V on a 32 GB card)
  --parallel <n>           Requests in flight / native request slots (default: 4; Gemma MoE and Inkling use 1; Qwen 3.5-3.8 and Gemma 4 31B use 1 past 131072 tokens unless given more; Qwen4 uses 8 on a 32 GB card and 1 on a 16 GB card, up to 0.7.0 1 everywhere; Muse Glimmer 1.5 uses 4, which share the memory of a 16 GB card)
  --kv-quant <bits>        Reserved compatibility option; no runtime effect
  --prompt <text>          Single prompt mode (CLI only; does not start the server)
  -n, --max-tokens <n>     CLI generation token cap (default: 256); ROCm/CUDA server: the limit of requests that set none (default: 256; a chat reply goes to its own end)
  --chat                   Apply the model chat template in CLI prompt mode
  --raw                    Do not auto-apply chat templates in CLI prompt mode
```

## Supported Models

ZINC loads GGUF models and supports the quantization families used by the
managed catalog:

| Format | Supported | Notes                                |
| ------ | --------- | ------------------------------------ |
| Q4_0   | Yes       | Inkling 2 Mini                       |
| Q4_K   | Yes       | Primary K-quant path                 |
| Q5_K   | Yes       | K-quant path                         |
| Q6_K   | Yes       | K-quant path                         |
| Q8_0   | Yes       | Common attention and projection path |
| F16    | Yes       | Small tensors and some model data    |
| BF16   | Yes       | Token embeddings                     |
| Q5_0   | Yes       | Uncensored Inkling experts (ROCm)    |
| IQ4_XS | Yes       | Abliterated Qwen4 experts (ROCm)     |
| F32    | Yes       | Baseline/scalar tensor path          |

Run `zinc model list` for catalog entries and fit checks. Vulkan/Metal
also expose the catalog through `GET /v1/models`; ROCm/CUDA list the loaded and
installed models.
Use the backend's qualification report for the exact model, context and cache settings tested.
