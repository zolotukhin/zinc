#!/usr/bin/env bun
import { spawn, spawnSync } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { constants } from 'node:fs';
import { lstat, mkdir, open, readFile } from 'node:fs/promises';
import path from 'node:path';

export function parseOpenCodeVersion(text) {
  const match = String(text)
    .trim()
    .match(/^(?:opencode\s+)?v?(\d+\.\d+\.\d+(?:[-+][\w.-]+)?)$/);
  if (!match) throw new Error('OpenCode returned an invalid version');
  return match[1];
}

// OpenCode 1 runs privately already. OpenCode 2 defaults to a background
// service and offers --standalone instead; discover that capability without
// starting an agent or depending on the spelling of a version string.
export function openCodeRunFlags({
  env = process.env,
  spawnSyncImpl = spawnSync,
  allowMissing = false,
} = {}) {
  const result = spawnSyncImpl(env.OPENCODE_BIN || 'opencode', ['run', '--help'], {
    env,
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    timeout: 10000,
    maxBuffer: 64 * 1024,
    killSignal: 'SIGKILL',
  });
  const help = `${result.stdout ?? ''}\n${result.stderr ?? ''}`;
  if (allowMissing && result.error?.code === 'ENOENT') return [];
  if (
    result.error ||
    result.status !== 0 ||
    !help.includes('--model') ||
    !help.includes('--format')
  )
    throw new Error('OpenCode run help failed; check the installed OpenCode executable');
  return /(?:^|\s)--standalone(?:\s|,|$)/m.test(help) ? ['--standalone'] : [];
}

export const DEFAULT_BASE_URL = 'http://127.0.0.1:9090/v1';
export const CONFIG_NAME = 'opencode.zinc.json';

// From this context on, the preset leaves OpenCode's own limits on file reads
// and tool output (2,000 lines, 50 KB), keeps what the agent has read, and
// allows longer replies and more steps. Below it, a few such reads would fill
// the context, and the hook that follows bounds them.
export const LONG_CONTEXT = 65536;

// Greedy without thinking is quick and repeats exactly, and it suits short tasks.
// In a large project Qwen4 then ends up repeating one tool call without end. With
// thinking and the sampling of its model card it finished the same work, so in a
// long context Qwen4 thinks unless --thinking off says otherwise.
const GREEDY = { temperature: 0, top_p: 1, enable_thinking: false };
const THINKING = { temperature: 1, top_p: 0.95, top_k: 20, enable_thinking: true };

function checkThinking(choice) {
  if (![undefined, 'on', 'off'].includes(choice)) throw new Error('--thinking takes on or off');
}

function thinks(model, context, choice) {
  checkThinking(choice);
  return choice ? choice === 'on' : context >= LONG_CONTEXT && model.startsWith('qwen4-');
}

function modelContext(config) {
  return Object.values(config.provider?.zinc?.models ?? {})[0]?.limit?.context ?? 0;
}

// Self-contained so the standalone helper can install this local OpenCode hook
// without fetching a package or embedding any machine-specific configuration.
export async function contextPlugin() {
  return {
    'tool.execute.before': async (input, output) => {
      if (input.tool === 'read') {
        const requested = output.args.limit;
        output.args.limit = Number.isSafeInteger(requested)
          ? Math.min(80, Math.max(0, requested))
          : 80;
      }
    },
    'tool.execute.after': async (_input, output) => {
      if (typeof output.output !== 'string' || output.output.length <= 6000) return;
      const text = output.output;
      output.output =
        text.slice(0, 4000).replace(/[\uD800-\uDBFF]$/, '') +
        '\n[ZINC context limit: output shortened. Read smaller ranges with offset/limit, or narrow the command.]\n' +
        text.slice(-1500).replace(/^[\uDC00-\uDFFF]/, '');
      output.metadata = { ...output.metadata, truncated: true, zinc_context_truncated: true };
    },
  };
}

const CONTEXT_PLUGIN_SOURCE = `export default ${contextPlugin.toString()};\n`;
const CONTEXT_PLUGIN_HASH = createHash('sha256')
  .update(CONTEXT_PLUGIN_SOURCE)
  .digest('hex')
  .slice(0, 16);
export const CONTEXT_PLUGIN_PATH = `.zinc/opencode-context-${CONTEXT_PLUGIN_HASH}.js`;

// OpenCode 2 registers hooks through a plugin definition instead of returning
// the legacy hook map. Keep both packages immutable and portable.
export async function contextPluginV2(context) {
  const shorten = (text) =>
    text.slice(0, 4000).replace(/[\uD800-\uDBFF]$/, '') +
    '\n[ZINC context limit: output shortened. Read smaller ranges with offset/limit, or narrow the command.]\n' +
    text.slice(-1500).replace(/^[\uDC00-\uDFFF]/, '');
  await context.tool.hook('execute.before', async (event) => {
    if (event.tool !== 'read' || !event.input || typeof event.input !== 'object') return;
    const requested = event.input.limit;
    event.input.limit = Number.isSafeInteger(requested) ? Math.min(80, Math.max(0, requested)) : 80;
  });
  await context.tool.hook('execute.after', async (event) => {
    if (event.status !== 'completed') return;
    const result = event.result;
    const text =
      typeof result.content === 'string'
        ? result.content
        : Array.isArray(result.content)
          ? result.content
              .filter((item) => item.type === 'text')
              .map((item) => item.text)
              .join('\n')
          : '';
    if (text.length <= 6000) return;
    let written = false;
    const content =
      typeof result.content === 'string'
        ? shorten(text)
        : result.content.flatMap((item) => {
            if (item.type !== 'text') return [item];
            if (written) return [];
            written = true;
            return [{ ...item, text: shorten(text) }];
          });
    event.result = {
      ...result,
      content,
      metadata: { ...result.metadata, truncated: true, zinc_context_truncated: true },
    };
  });
}

const CONTEXT_PLUGIN_V2_SOURCE = `export default { id: 'zinc.context', setup: ${contextPluginV2.toString()} };\n`;
const CONTEXT_PLUGIN_V2_PACKAGE =
  '{"name":"zinc-context-hook","type":"module","exports":"./index.js"}\n';
const CONTEXT_PLUGIN_V2_HASH = createHash('sha256')
  .update(CONTEXT_PLUGIN_V2_SOURCE)
  .update(CONTEXT_PLUGIN_V2_PACKAGE)
  .digest('hex')
  .slice(0, 16);
export const CONTEXT_PLUGIN_V2_PATH = `.zinc/opencode-context-v2-${CONTEXT_PLUGIN_V2_HASH}/index.js`;
const CONTEXT_PLUGIN_V2_ENTRY = `./${path.posix.dirname(CONTEXT_PLUGIN_V2_PATH)}`;

// The hook of any version of this helper and of OpenCode.
function isContextHook(entry) {
  return (
    typeof entry === 'string' &&
    /^\.\/\.zinc\/opencode-context-(?:v2-)?[0-9a-f]{16}(?:\.js)?$/.test(entry)
  );
}

export function configForOpenCode(config, runFlags) {
  const copy = structuredClone(config);
  const modern = runFlags.includes('--standalone');
  if (modern && copy.agent?.zinc) {
    // Local Gemma trials repeatedly import tools inside Code Mode's restricted
    // runtime instead of calling the advertised file tools. Keep the coding
    // preset on direct tools; an explicit user permission still takes priority.
    copy.agent.zinc.permission = { execute: 'deny', ...copy.agent.zinc.permission };
  }
  if (
    !modern &&
    !copy.plugins &&
    copy.plugin?.length === 1 &&
    copy.plugin[0] === `./${CONTEXT_PLUGIN_PATH}`
  )
    return copy;
  if (
    modern &&
    !copy.plugin &&
    copy.plugins?.length === 1 &&
    copy.plugins[0] === CONTEXT_PLUGIN_V2_ENTRY
  )
    return copy;
  const entries = [...(copy.plugin ?? []), ...(copy.plugins ?? [])];
  const other = entries.filter((entry) => !isContextHook(entry));
  // A config for a long context has no hook, unless an earlier setup wrote it.
  const bounded = other.length < entries.length || modelContext(copy) < LONG_CONTEXT;
  delete copy.plugin;
  delete copy.plugins;
  const plugins = modern
    ? other.map((entry) =>
        Array.isArray(entry) ? { package: entry[0], options: entry[1] } : entry,
      )
    : other.map((entry) =>
        entry && typeof entry === 'object' && !Array.isArray(entry) && entry.package
          ? entry.options === undefined
            ? entry.package
            : [entry.package, entry.options]
          : entry,
      );
  if (bounded) plugins.push(modern ? CONTEXT_PLUGIN_V2_ENTRY : `./${CONTEXT_PLUGIN_PATH}`);
  if (plugins.length) copy[modern ? 'plugins' : 'plugin'] = plugins;
  return copy;
}

function contextPluginFiles(config) {
  if (config.plugins?.includes(CONTEXT_PLUGIN_V2_ENTRY))
    return {
      [CONTEXT_PLUGIN_V2_PATH]: CONTEXT_PLUGIN_V2_SOURCE,
      [path.posix.join(path.posix.dirname(CONTEXT_PLUGIN_V2_PATH), 'package.json')]:
        CONTEXT_PLUGIN_V2_PACKAGE,
    };
  if (config.plugin?.includes(`./${CONTEXT_PLUGIN_PATH}`))
    return { [CONTEXT_PLUGIN_PATH]: CONTEXT_PLUGIN_SOURCE };
  return {};
}

export function contextPluginPaths(config) {
  return Object.keys(contextPluginFiles(config));
}

async function ensureContextPlugin(dir, config) {
  const files = contextPluginFiles(config);
  if (!Object.keys(files).length) return;
  const pluginDir = path.join(dir, '.zinc');
  await mkdir(pluginDir, { mode: 0o700 }).catch((error) => {
    if (error.code !== 'EEXIST') throw error;
  });
  const stat = await lstat(pluginDir);
  if (!stat.isDirectory() || stat.isSymbolicLink())
    throw new Error('ZINC context hook directory must be a directory, not a symlink');
  if (files[CONTEXT_PLUGIN_V2_PATH]) {
    const nested = path.join(dir, path.posix.dirname(CONTEXT_PLUGIN_V2_PATH));
    await mkdir(nested, { mode: 0o700 }).catch((error) => {
      if (error.code !== 'EEXIST') throw error;
    });
    const stat = await lstat(nested);
    if (!stat.isDirectory() || stat.isSymbolicLink())
      throw new Error('ZINC context hook directory must be a directory, not a symlink');
  }
  for (const [relative, source] of Object.entries(files)) {
    const file = path.join(dir, relative);
    let handle;
    try {
      handle = await open(
        file,
        constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | constants.O_NOFOLLOW,
        0o600,
      );
      await handle.writeFile(source);
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
      const existing = await open(file, constants.O_RDONLY | constants.O_NOFOLLOW);
      try {
        if ((await existing.readFile('utf8')) !== source)
          throw new Error(
            'ZINC context hook conflicts with an existing file; no file was replaced',
          );
      } finally {
        await existing.close();
      }
    } finally {
      await handle?.close();
    }
  }
}

function requireTask(opts) {
  if (!Array.isArray(opts.prompt) || !opts.prompt.join(' ').trim())
    throw new Error('Pass a task after --');
}

function timeoutValue(value, label = 'Timeout') {
  // Node-compatible timers overflow beyond this limit and can fire immediately.
  if (!Number.isSafeInteger(value) || value <= 0 || value > 2147483647)
    throw new Error(`${label} must be a positive integer (maximum: 2147483647 ms)`);
  return value;
}

export function parseArgs(argv = process.argv.slice(2)) {
  const opts = {
    command: 'setup',
    project: '.',
    model: 'qwen38-27b-q4k-m',
    context: 16384,
    output: undefined,
    steps: undefined,
    force: false,
    dryRun: false,
    prompt: [],
    auto: false,
    timeoutMs: 900000,
  };
  const args = [...argv];
  if (['setup', 'check', 'run'].includes(args[0])) opts.command = args.shift();
  for (let i = 0; i < args.length; i++) {
    const arg = args[i];
    if (arg === '--') {
      opts.prompt = args.slice(i + 1);
      break;
    }
    if (arg === '--help' || arg === '-h') {
      opts.help = true;
      continue;
    }
    if (arg === '--force') {
      opts.force = true;
      continue;
    }
    if (arg === '--dry-run') {
      opts.dryRun = true;
      continue;
    }
    if (arg === '--auto') {
      opts.auto = true;
      continue;
    }
    if (arg === '--pictures') {
      opts.pictures = true;
      continue;
    }
    const key = {
      '--project': 'project',
      '--model': 'model',
      '--context': 'context',
      '--output': 'output',
      '--steps': 'steps',
      '--timeout-ms': 'timeoutMs',
      '--round-timeout-ms': 'roundTimeoutMs',
      '--session': 'session',
      '--thinking': 'thinking',
      '--verify': 'verify',
      '--attempts': 'attempts',
    }[arg];
    if (!key) throw new Error(`Unknown option: ${arg}`);
    const value = args[++i];
    if (!value || value.startsWith('--')) throw new Error(`Missing value for ${arg}`);
    if (key === 'context' && value === 'auto') {
      opts.context = 'auto';
      continue;
    }
    opts[key] = ['context', 'output', 'steps', 'timeoutMs', 'roundTimeoutMs', 'attempts'].includes(
      key,
    )
      ? Number(value)
      : value;
  }
  checkThinking(opts.thinking);
  return opts;
}

export function buildConfig(opts = {}) {
  const { model = 'qwen38-27b-q4k-m', context = 16384, pictures = false } = opts;
  const long = context >= LONG_CONTEXT;
  const steps = opts.steps ?? (long ? 200 : 24);
  // A quarter of a small context, up to 4,096, and an eighth of a long one, up
  // to 32,768: a file as long as that can be written in one call.
  const output =
    opts.output ??
    Math.max(Math.min(4096, Math.floor(context / 4)), Math.min(32768, Math.floor(context / 8)));
  if (!/^[a-zA-Z0-9][a-zA-Z0-9_.:-]*$/.test(model))
    throw new Error('Use a model ID, not a file path or URL');
  if (!Number.isSafeInteger(context) || context < 8192)
    throw new Error('Context must be an integer of at least 8192 tokens');
  if (!Number.isSafeInteger(output) || output < 1 || output >= context / 2)
    throw new Error('Output must be positive and less than half the context');
  if (!Number.isSafeInteger(steps) || steps < 1 || steps > 1000)
    throw new Error('Steps must be between 1 and 1000');
  const thinking = thinks(model, context, opts.thinking);
  const { temperature, top_p, ...options } = thinking ? THINKING : GREEDY;
  return {
    $schema: 'https://opencode.ai/config.json',
    model: `zinc/${model}`,
    small_model: `zinc/${model}`,
    enabled_providers: ['zinc'],
    default_agent: 'zinc',
    autoupdate: false,
    share: 'disabled',
    formatter: false,
    lsp: false,
    ...(!long && { plugin: [`./${CONTEXT_PLUGIN_PATH}`] }),
    // OpenCode 2 migrates reserved to its compaction buffer, which already
    // includes the next reply. Reserving another quarter-window made the 8K
    // Gemma preset compact after two reads, discarding the inspected source
    // before it could edit. Keep the configured reply plus a small count margin.
    // https://github.com/anomalyco/opencode/blob/v2.0.21/packages/core/src/session/compaction.ts
    // Pruning takes old tool output out of the conversation. A small context
    // needs that; in a long one the server would have to read everything after
    // the gap again.
    compaction: {
      auto: true,
      prune: !long,
      reserved: Math.min(Math.floor(context / 2), output + 256),
    },
    provider: {
      zinc: {
        npm: '@ai-sdk/openai-compatible',
        name: 'ZINC',
        options: {
          baseURL: DEFAULT_BASE_URL,
          apiKey: '{env:ZINC_API_KEY}',
          // OpenCode 2 applies provider body overlays; the legacy SDK uses
          // the agent options below. Require the same coding settings in both.
          body: { temperature, top_p, ...options },
        },
        models: {
          [model]: {
            name: model,
            tool_call: true,
            limit: { context, output },
            // OpenCode shows the model's thoughts and sends them back with its reply.
            ...(thinking && { reasoning: true, interleaved: { field: 'reasoning_content' } }),
            // OpenCode sends pictures only to a model that is said to read them.
            ...(pictures && {
              attachment: true,
              modalities: { input: ['text', 'image'], output: ['text'] },
            }),
          },
        },
      },
    },
    agent: {
      zinc: {
        description: 'Local coding with ZINC',
        mode: 'primary',
        temperature,
        top_p,
        options,
        steps,
        prompt: `Complete the coding task using the available tools. ${long ? 'The context has room for whole files: read the ones that matter in full, then make a focused edit and run the requested tests.' : 'File reads return at most 80 lines: use offset and limit to read the relevant ranges, then make a focused edit and run the requested tests before exploring further.'} Use compiler and test output to correct failures. ${long ? '' : 'Tool output is bounded: save verbose build/test logs to a temporary file and show only failure diagnostics and a short summary. '}Never change tests just to make them pass. Use portable paths in source, tests, and examples; do not copy this workspace path or private endpoints into them. Finish with a short report of the changes and actual test results.`,
        permission: { task: 'deny', question: 'deny', webfetch: 'deny', websearch: 'deny' },
      },
    },
  };
}

export async function writeConfig(project, config, { force = false } = {}) {
  const dir = path.resolve(project);
  await mkdir(dir, { recursive: true });
  const file = path.join(dir, CONFIG_NAME);
  // Check before installing the hook so a refused setup leaves existing
  // projects alone. The final open still enforces no-follow/exclusive writes.
  const existing = await lstat(file).catch((error) => {
    if (error.code === 'ENOENT') return undefined;
    throw error;
  });
  if (existing && !force) throw Object.assign(new Error('Config exists'), { code: 'EEXIST' });
  if (existing?.isSymbolicLink())
    throw new Error('ZINC context hook setup refuses config symlinks');
  await ensureContextPlugin(dir, config);
  // O_NOFOLLOW also protects an existing symlink when explicitly replacing a
  // generated config. Other OpenCode config/auth files are never written.
  const flags =
    constants.O_WRONLY |
    constants.O_CREAT |
    constants.O_NOFOLLOW |
    (force ? constants.O_TRUNC : constants.O_EXCL);
  const handle = await open(file, flags, 0o600);
  try {
    await handle.writeFile(`${JSON.stringify(config, null, 2)}\n`);
  } finally {
    await handle.close();
  }
  return file;
}

export function runtimeConfig(config, env = process.env, { project } = {}) {
  const copy = structuredClone(config);
  const baseURL = env.ZINC_API_BASE_URL || DEFAULT_BASE_URL;
  let url;
  try {
    url = new URL(baseURL);
  } catch {
    throw new Error('ZINC_API_BASE_URL must be an HTTP(S) URL ending in /v1');
  }
  if (
    !['http:', 'https:'].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    !/\/v1\/?$/.test(url.pathname)
  ) {
    throw new Error(
      'ZINC_API_BASE_URL must be an HTTP(S) URL ending in /v1 without credentials, query or fragment',
    );
  }
  copy.provider.zinc.options.baseURL = baseURL.replace(/\/$/, '');
  // Keep the actual key in the environment, including in inline config. No
  // runtime URL or secret is written to the portable configuration on disk.
  copy.provider.zinc.options.apiKey = '{env:ZINC_API_KEY}';
  // OpenCode 2 resolves inline plugin paths against the user's home. Resolve
  // only at launch; the saved config remains portable and contains no paths.
  if (project && copy.plugins)
    copy.plugins = copy.plugins.map((entry) =>
      entry === CONTEXT_PLUGIN_V2_ENTRY ? path.resolve(project, entry) : entry,
    );
  return copy;
}

// A stable key within one client run lets successive tool turns reuse their
// common prompt. Never persist it in the portable config or infer support from
// a backend name: older servers and unqualified backends omit the capability.
export async function sessionRuntimeConfig(
  config,
  env = process.env,
  { project, fetchImpl = fetch, sessionId = randomUUID, lookupTimeoutMs = 2000 } = {},
) {
  const live = runtimeConfig(config, env, { project });
  const provider = live.provider.zinc;
  const model = provider.models?.[live.model?.replace(/^zinc\//, '')];
  const bodies = [provider.options.body, model?.options?.body, live.agent?.zinc?.options];
  // Explicit empty/null keys are an opt-out too. Preserve caller precedence.
  if (bodies.some((body) => body && Object.hasOwn(body, 'session_id'))) return live;
  try {
    const response = await fetchImpl(provider.options.baseURL.replace(/\/v1\/?$/, '/health'), {
      headers: { authorization: `Bearer ${env.ZINC_API_KEY || 'local'}` },
      signal: AbortSignal.timeout(lookupTimeoutMs),
    });
    if (!response.ok) return live;
    const health = await response.json();
    if (health?.status !== 'ok' || health?.capabilities?.chat_session_reuse !== true) return live;
  } catch {
    // Discovery is optional; its failure must not prevent a normal launch.
    return live;
  }
  const key = `opencode-${sessionId()}`;
  provider.options.body = { ...provider.options.body, session_id: key };
  // The legacy SDK uses agent options; OpenCode 2 uses provider body overlays.
  if (live.agent?.zinc) live.agent.zinc.options = { ...live.agent.zinc.options, session_id: key };
  return live;
}

// Find the server's context for `--context auto`, and whether its model reads
// pictures, with a single GET to the runtime /v1/models endpoint. The endpoint
// and key come from the same validated runtime configuration as check/run, and
// neither value is ever included in an error message.
export const AUTO_CONTEXT_LOOKUP_TIMEOUT_MS = 10000;

export async function discoverModel(
  { model = 'qwen38-27b-q4k-m' } = {},
  { env = process.env, fetchImpl = fetch, timeoutMs = AUTO_CONTEXT_LOOKUP_TIMEOUT_MS } = {},
) {
  const live = runtimeConfig({ provider: { zinc: { options: {} } } }, env);
  const base = live.provider.zinc.options.baseURL;
  const signal = AbortSignal.timeout(timeoutMs);
  let response;
  try {
    response = await fetchImpl(`${base}/models`, {
      headers: { authorization: `Bearer ${env.ZINC_API_KEY || 'local'}` },
      signal,
    });
  } catch {
    throw new Error('ZINC model discovery request failed or timed out');
  }
  if (!response.ok) throw new Error(`ZINC model discovery returned HTTP ${response.status}`);
  let data;
  try {
    data = await response.json();
  } catch {
    if (signal.aborted) throw new Error('ZINC model discovery lookup timed out');
    throw new Error('ZINC model discovery returned malformed JSON');
  }
  const models = data?.data;
  if (!Array.isArray(models) || models.length === 0)
    throw new Error('ZINC model discovery returned no loaded models');
  const ids = new Set();
  for (const item of models) {
    if (
      !item ||
      typeof item !== 'object' ||
      Array.isArray(item) ||
      typeof item.id !== 'string' ||
      !item.id.length ||
      ids.has(item.id)
    )
      throw new Error('ZINC model discovery returned invalid or duplicate model IDs');
    ids.add(item.id);
  }
  const entry =
    models.find((item) => item.id === model) ?? (models.length === 1 ? models[0] : undefined);
  if (!entry)
    throw new Error(
      'ZINC model discovery is ambiguous: the requested model is not loaded and multiple models are available',
    );
  const context = entry?.context_length;
  if (!Number.isSafeInteger(context) || context < 8192)
    throw new Error('ZINC model discovery returned a missing or invalid context length');
  const inputs = entry.input_modalities;
  return { context, pictures: Array.isArray(inputs) && inputs.includes('image') };
}

export async function checkServer(config, { env = process.env, fetchImpl = fetch } = {}) {
  const live = runtimeConfig(config, env);
  const base = live.provider.zinc.options.baseURL;
  const headers = { authorization: `Bearer ${env.ZINC_API_KEY || 'local'}` };
  const health = await fetchImpl(`${base.slice(0, -3)}/health`, {
    headers,
    signal: AbortSignal.timeout(10000),
  });
  if (!health.ok) throw new Error(`ZINC health check returned HTTP ${health.status}`);
  const healthData = await health.json();
  if (healthData.status !== 'ok') throw new Error('ZINC returned an unhealthy status');
  const limit = Object.values(live.provider.zinc.models)[0].limit.context;
  if (Number.isFinite(healthData.context_length) && limit > healthData.context_length) {
    throw new Error(
      'ZINC returned a smaller context than configured; rerun setup with the actual server context',
    );
  }
  const request = {
    model: live.model.slice('zinc/'.length),
    messages: [{ role: 'user', content: 'Reply with OK.' }],
    max_tokens: 8,
    temperature: 0,
    stream: false,
    enable_thinking: false,
  };
  const response = await fetchImpl(`${base}/chat/completions`, {
    method: 'POST',
    headers: { ...headers, 'content-type': 'application/json' },
    body: JSON.stringify(request),
    signal: AbortSignal.timeout(120000),
  });
  if (!response.ok) throw new Error(`ZINC chat check returned HTTP ${response.status}`);
  const result = await response.json();
  if (!result.choices?.[0]?.message || !result.choices?.[0]?.finish_reason)
    throw new Error('ZINC returned an invalid chat completion');
  if (!String(result.choices[0].message.content || '').includes('OK'))
    throw new Error('ZINC returned an unexpected probe answer');
  const toolRequest = {
    ...request,
    max_tokens: 64,
    messages: [{ role: 'user', content: 'Call zinc_probe with message OK.' }],
    tools: [
      {
        type: 'function',
        function: {
          name: 'zinc_probe',
          description: 'Return a diagnostic message; this probe does not execute a tool.',
          parameters: {
            type: 'object',
            properties: { message: { type: 'string' } },
            required: ['message'],
          },
        },
      },
    ],
    tool_choice: 'required',
  };
  const toolResponse = await fetchImpl(`${base}/chat/completions`, {
    method: 'POST',
    headers: { ...headers, 'content-type': 'application/json' },
    body: JSON.stringify(toolRequest),
    signal: AbortSignal.timeout(120000),
  });
  if (!toolResponse.ok) throw new Error(`ZINC tool check returned HTTP ${toolResponse.status}`);
  const toolResult = await toolResponse.json();
  const call = toolResult.choices?.[0]?.message?.tool_calls?.[0];
  if (
    toolResult.choices?.[0]?.finish_reason !== 'tool_calls' ||
    call?.function?.name !== 'zinc_probe' ||
    JSON.parse(call.function.arguments).message !== 'OK'
  ) {
    throw new Error(
      'ZINC returned an invalid tool completion; use a Qwen model and a server with tool support',
    );
  }
  const streamResponse = await fetchImpl(`${base}/chat/completions`, {
    method: 'POST',
    headers: { ...headers, 'content-type': 'application/json' },
    body: JSON.stringify({ ...toolRequest, stream: true }),
    signal: AbortSignal.timeout(120000),
  });
  if (!streamResponse.ok)
    throw new Error(`ZINC streaming check returned HTTP ${streamResponse.status}`);
  const text = await streamResponse.text();
  const events = text
    .split(/\r?\n/)
    .filter((line) => line.startsWith('data: ') && line !== 'data: [DONE]')
    .map((line) => JSON.parse(line.slice(6)));
  const toolEvents = events.flatMap((event) => event.choices?.[0]?.delta?.tool_calls || []);
  const args = toolEvents.map((event) => event.function?.arguments || '').join('');
  if (
    !text.includes('data: [DONE]') ||
    !events.some((event) => event.choices?.[0]?.finish_reason === 'tool_calls') ||
    !toolEvents.some((event) => event.function?.name === 'zinc_probe') ||
    JSON.parse(args).message !== 'OK'
  ) {
    throw new Error('ZINC returned an invalid streaming tool completion');
  }
  return {
    model: request.model,
    health: 'pass',
    chat: 'pass',
    tools: 'pass',
    streaming_tools: 'pass',
  };
}

export async function runOpenCode(
  config,
  opts,
  {
    env = process.env,
    spawnImpl = spawn,
    stdout = process.stdout,
    stderr = process.stderr,
    onEvent,
    runFlags,
    fetchImpl = fetch,
  } = {},
) {
  requireTask(opts);
  const timeoutMs = timeoutValue(opts.timeoutMs ?? 900000);
  const launchStarted = performance.now();
  const flags = runFlags ?? openCodeRunFlags({ env });
  const portable = configForOpenCode(config, flags);
  await ensureContextPlugin(path.resolve(opts.project), portable);
  const live = await sessionRuntimeConfig(portable, env, {
    project: opts.project,
    fetchImpl,
    lookupTimeoutMs: Math.min(2000, timeoutMs),
  });
  const args = ['run', ...flags, '--format', 'json', '--model', live.model, '--agent', 'zinc'];
  if (opts.auto) args.push('--auto');
  if (opts.session) args.push('--session', opts.session);
  args.push('--', opts.prompt.join(' '));
  const child = spawnImpl(env.OPENCODE_BIN || 'opencode', args, {
    cwd: path.resolve(opts.project),
    env: {
      ...env,
      // OpenCode 2 selects its workspace from PWD before process.cwd(). Keep
      // both aligned when the helper launches from another project directory.
      PWD: path.resolve(opts.project),
      ZINC_API_KEY: env.ZINC_API_KEY || 'local',
      OPENCODE_CONFIG_CONTENT: JSON.stringify(live),
      OPENCODE_DISABLE_AUTOUPDATE: 'true',
      // --pure disables the local context hook, including explicit plugins.
      OPENCODE_PURE: 'false',
    },
    stdio: ['inherit', 'pipe', 'pipe'],
    detached: process.platform !== 'win32',
  });
  let agentError = false;
  let stopping = false;
  let closed = false;
  let timedOut = false;
  let interruptedCode;
  let timer;
  let killTimer;
  const stop = (signal) => {
    if (child.pid && process.platform !== 'win32') {
      try {
        process.kill(-child.pid, signal);
      } catch (error) {
        if (error.code !== 'ESRCH') throw error;
      }
    } else child.kill(signal);
  };
  const terminate = (signal) => {
    stopping = true;
    clearTimeout(timer);
    clearTimeout(killTimer);
    killTimer = setTimeout(() => stop('SIGKILL'), 5000);
    stop(signal);
  };
  let pending = '';
  const decoder = new TextDecoder();
  child.stderr?.on('data', (chunk) => stderr.write(chunk));
  const inspectLine = (line) => {
    try {
      const event = JSON.parse(line);
      // Stopping OpenCode 2's private server can close its own client socket.
      // Preserve genuine API errors, including those received after a timeout.
      const expectedTimeoutShutdown =
        timedOut &&
        stopping &&
        event.type === 'error' &&
        event.error?.type === 'unknown' &&
        /^Transport: The socket connection was closed unexpectedly\./.test(
          event.error?.message ?? '',
        );
      if (event.type === 'error' && !expectedTimeoutShutdown) {
        agentError = true;
        if (!stopping && !closed) terminate('SIGTERM');
      }
      onEvent?.(event, { expectedTimeoutShutdown });
    } catch {
      /* Other CLI output is forwarded verbatim. */
    }
  };
  child.stdout?.on('data', (chunk) => {
    stdout.write(chunk);
    pending += decoder.decode(chunk, { stream: true });
    let newline;
    while ((newline = pending.indexOf('\n')) !== -1) {
      inspectLine(pending.slice(0, newline));
      pending = pending.slice(newline + 1);
    }
  });
  timer = setTimeout(
    () => {
      timedOut = true;
      terminate('SIGTERM');
    },
    Math.max(1, timeoutMs - (performance.now() - launchStarted)),
  );
  const interrupt = (signal, code) => {
    interruptedCode = code;
    terminate(signal);
  };
  const onInt = () => interrupt('SIGINT', 130);
  const onTerm = () => interrupt('SIGTERM', 143);
  process.on('SIGINT', onInt);
  process.on('SIGTERM', onTerm);
  try {
    return await new Promise((resolve, reject) => {
      child.once('error', reject);
      child.once('close', (code, signal) => {
        closed = true;
        inspectLine(pending + decoder.decode());
        resolve(
          interruptedCode ??
            (agentError
              ? 1
              : timedOut
                ? 124
                : (code ?? (signal === 'SIGINT' ? 130 : signal === 'SIGTERM' ? 143 : 1))),
        );
      });
    });
  } finally {
    closed = true;
    process.off('SIGINT', onInt);
    process.off('SIGTERM', onTerm);
    clearTimeout(timer);
    clearTimeout(killTimer);
    // A CLI can exit while an owned background tool ignores SIGTERM and has
    // already closed its pipes. Do not leave that detached group alive.
    if (child.pid && process.platform !== 'win32') stop('SIGKILL');
  }
}

export async function runVerification(
  command,
  opts,
  { env = process.env, spawnImpl = spawn, stderr = process.stderr } = {},
) {
  const timeoutMs = timeoutValue(opts.timeoutMs ?? 900000);
  const shell = process.platform === 'win32' ? env.ComSpec || 'cmd.exe' : '/bin/sh';
  const args = process.platform === 'win32' ? ['/d', '/s', '/c', command] : ['-c', command];
  const child = spawnImpl(shell, args, {
    cwd: path.resolve(opts.project),
    env: { ...env, PWD: path.resolve(opts.project) },
    detached: process.platform !== 'win32',
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  let head = '',
    tail = '',
    truncated = false,
    diagnostics = '';
  const decoders = [new TextDecoder(), new TextDecoder()];
  const pendingLines = ['', ''];
  const contextLines = [0, 0];
  const inspect = (line, stream) => {
    const plain = line.replace(/\x1b\[[0-9;]*m/g, '');
    if (/^\s*\((pass|skip)\)/.test(plain)) {
      contextLines[stream] = 0;
      return;
    }
    if (
      /\berror:|\b(AssertionError|SyntaxError|TypeError|ReferenceError|panic)\b|^\s*(\(fail\)|FAIL(ED)?\b)|expected:|received:/i.test(
        plain,
      )
    )
      contextLines[stream] = 5;
    if (contextLines[stream] > 0) {
      diagnostics = (diagnostics + line.slice(0, 500) + '\n').slice(-3000);
      contextLines[stream]--;
    }
  };
  const append = (text, stream) => {
    pendingLines[stream] += text;
    let newline;
    while ((newline = pendingLines[stream].indexOf('\n')) !== -1) {
      inspect(pendingLines[stream].slice(0, newline), stream);
      pendingLines[stream] = pendingLines[stream].slice(newline + 1);
    }
    pendingLines[stream] = pendingLines[stream].slice(-8000);
    if (!truncated) {
      head += text;
      if (head.length > 8000) {
        tail = head.slice(-2500);
        head = head.slice(0, 2000);
        truncated = true;
      }
    } else tail = (tail + text).slice(-2500);
  };
  for (const [i, stream] of [child.stdout, child.stderr].entries())
    stream?.on('data', (chunk) => {
      stderr.write(chunk);
      append(decoders[i].decode(chunk, { stream: true }), i);
    });
  const stop = (signal) => {
    if (child.pid && process.platform !== 'win32') {
      try {
        process.kill(-child.pid, signal);
      } catch (error) {
        if (error.code !== 'ESRCH') throw error;
      }
    } else child.kill(signal);
  };
  let timedOut = false,
    killTimer,
    interruptedCode;
  const timer = setTimeout(() => {
    timedOut = true;
    stop('SIGTERM');
    killTimer = setTimeout(() => stop('SIGKILL'), 5000);
  }, timeoutMs);
  const interrupt = (signal, code) => {
    interruptedCode = code;
    clearTimeout(timer);
    clearTimeout(killTimer);
    stop(signal);
    killTimer = setTimeout(() => stop('SIGKILL'), 5000);
  };
  const onInt = () => interrupt('SIGINT', 130);
  const onTerm = () => interrupt('SIGTERM', 143);
  process.on('SIGINT', onInt);
  process.on('SIGTERM', onTerm);
  try {
    const code = await new Promise((resolve, reject) => {
      child.once('error', reject);
      child.once('close', (code, signal) =>
        resolve(
          interruptedCode ??
            (timedOut
              ? 124
              : (code ?? (signal === 'SIGINT' ? 130 : signal === 'SIGTERM' ? 143 : 1))),
        ),
      );
    });
    for (const [i, decoder] of decoders.entries()) {
      append(decoder.decode(), i);
      inspect(pendingLines[i], i);
    }
    return {
      code,
      output: truncated
        ? `${head}\n[verification output truncated; selected diagnostics]\n${diagnostics}\n[final output]\n${tail}`
        : head,
    };
  } finally {
    process.off('SIGINT', onInt);
    process.off('SIGTERM', onTerm);
    clearTimeout(timer);
    clearTimeout(killTimer);
    if (child.pid && process.platform !== 'win32') stop('SIGKILL');
  }
}

export async function runVerifiedOpenCode(config, opts, deps = {}) {
  requireTask(opts);
  if (!opts.verify?.trim()) throw new Error('Verification requires a nonempty command');
  const attempts = opts.attempts ?? 3;
  if (!Number.isSafeInteger(attempts) || attempts < 1 || attempts > 10)
    throw new Error('Attempts must be between 1 and 10');
  const timeout = timeoutValue(opts.timeoutMs ?? 900000);
  const roundTimeout = timeoutValue(opts.roundTimeoutMs ?? 300000, 'Round timeout');
  const now = deps.now ?? (() => performance.now());
  const deadline = now() + timeout;
  const roundConfig = structuredClone(config);
  roundConfig.agent.zinc.steps = Math.min(
    roundConfig.agent.zinc.steps,
    modelContext(config) >= LONG_CONTEXT ? 40 : 8,
  );
  let session = opts.session;
  const roundInstructions =
    'The wrapper runs the full verification command outside the agent after this editing round. Make focused edits, then end the round promptly for that independent check. Do not run the full verification command yourself or paste its log into the conversation. Short targeted diagnostics are fine when needed. Report changes without claiming checks the wrapper has not run.';
  let prompt = [
    `${opts.prompt.join(' ')}\n\n${roundInstructions}\nVerification command:\n${opts.verify}`,
  ];
  let last = 1;
  const executeModel = deps.runModel ?? runOpenCode;
  const executeVerification = deps.runCheck ?? runVerification;
  const stderr = deps.stderr ?? process.stderr;
  for (let attempt = 1; attempt <= attempts; attempt++) {
    const remaining = Math.floor(deadline - now());
    if (remaining <= 1) return 124;
    // Leave part of the overall budget for an independent check even when a
    // model never ends its turn. Five minutes also bounds slow/repeated tools.
    const checkReserve = Math.min(60000, Math.max(1, Math.floor(remaining / 4)));
    const modelBudget = Math.min(roundTimeout, remaining - checkReserve);
    stderr.write(`Editing round ${attempt}/${attempts}: budget ${modelBudget} ms\n`);
    const code = await executeModel(
      roundConfig,
      { ...opts, session, prompt, timeoutMs: modelBudget },
      {
        ...deps,
        onEvent: (event, details) => {
          if (event.sessionID) session = event.sessionID;
          deps.onEvent?.(event, details);
        },
      },
    );
    if (code !== 0 && code !== 124) return code;
    if (code === 124)
      stderr.write(`Editing round ${attempt}/${attempts}: timed out; checking partial work\n`);
    const checkBudget = Math.floor(deadline - now());
    if (checkBudget <= 0) return 124;
    stderr.write(`Verification round ${attempt}/${attempts}: started\n`);
    const checked = await executeVerification(
      opts.verify,
      { project: opts.project, timeoutMs: checkBudget },
      deps,
    );
    const checkCode = [130, 143].includes(checked.code)
      ? checked.code
      : now() >= deadline
        ? 124
        : checked.code;
    const status = checkCode === 0 ? 'passed' : checkCode === 124 ? 'timed out' : 'failed';
    stderr.write(`Verification round ${attempt}/${attempts}: ${status}\n`);
    if (checkCode === 0) return 0;
    last = code === 124 ? 124 : checkCode;
    if ([124, 130, 143].includes(checkCode)) return checkCode;
    if (!session) return last;
    prompt = [
      `Continue the coding task.${code === 124 ? ' The previous editing round reached its time limit.' : ''} Independent verification failed with exit ${checked.code}. Fix the implementation using these actual diagnostics; do not weaken tests or remove checks. ${roundInstructions}\n\nOriginal task:\n${opts.prompt.join(' ')}\n\nVerification command:\n${opts.verify}\n\nActual output:\n${checked.output}`,
    ];
  }
  return last;
}

async function main() {
  const version = globalThis.Bun?.version || '0.0.0';
  const [major, minor, patch] = version.split('.').map(Number.parseFloat);
  if (
    major < 1 ||
    (major === 1 &&
      (minor < 4 || (minor === 4 && (patch < 4 || (patch === 4 && version.includes('-'))))))
  ) {
    throw new Error('Bun 1.4.4 or newer is required');
  }
  const opts = parseArgs();
  if (opts.help) {
    console.log(`Usage: bun setup-opencode.mjs [setup|check|run] [options] [-- task]

  --project DIR     Project directory (default: current directory)
  --model ID        Loaded model ID (default: qwen38-27b-q4k-m)
  --context N|auto  Actual server context (default: 16384; minimum: 8192).
                    auto queries the running server's /v1/models once (setup only)
                    and lets OpenCode send pictures to a model that reads them
  --output N        Output budget per turn (default: a quarter of the context up
                    to 4096, or an eighth up to 32768 if that is more)
  --steps N         Maximum agent steps (default: 24; 200 from a context of
                    65536 tokens on)
  --thinking on|off Whether the model thinks before it acts, with sampled replies
                    (default: on for Qwen4 from a context of 65536 tokens on,
                    otherwise off and greedy; setup only)
  --pictures        The same without auto: the model reads pictures (setup only)
  --timeout-ms N    Task timeout (default: 900000; timeout exits 124)
  --round-timeout-ms N  Editing round timeout with --verify (default: 300000)
  --session ID      Continue the session ID from a previous JSON event
  --verify CMD      Run this shell command between short editing rounds (run only)
  --attempts N      Maximum verified editing rounds (default: 3; maximum: 10)
  --force           Replace only opencode.zinc.json
  --dry-run         Setup only: print the config JSON without writing anything
  --auto            Approve headless tool requests; explicit denies still apply

Setup writes opencode.zinc.json and, for a context under 65536 tokens, a
portable local hook in .zinc/ that bounds file reads and tool output. Existing
configs are left alone.
Run/check read it. Override the endpoint with ZINC_API_BASE_URL and the key
with ZINC_API_KEY; their values are never saved by this script.
Install OpenCode first: bun add --global --trust @opencode/cli@2.2.6

  bun setup-opencode.mjs --project ./my-project --model qwen35-9b-q4k-m --context auto
  bun setup-opencode.mjs --dry-run --context 32768
  bun setup-opencode.mjs check --project ./my-project
  bun setup-opencode.mjs run --project ./my-project --auto -- "Fix the failing tests"

Interactive: OPENCODE_CONFIG=./opencode.zinc.json opencode
`);
    return;
  }
  if (
    (opts.verify || opts.attempts !== undefined || opts.roundTimeoutMs !== undefined) &&
    opts.command !== 'run'
  )
    throw new Error('Verification options are only available for run');
  if (opts.attempts !== undefined && !opts.verify) throw new Error('Attempts requires --verify');
  if (opts.roundTimeoutMs !== undefined && !opts.verify)
    throw new Error('Round timeout requires --verify');
  if (opts.dryRun && opts.command !== 'setup')
    throw new Error('--dry-run is only available for setup');
  if (opts.context === 'auto' && opts.command !== 'setup')
    throw new Error('--context auto is setup-only; run setup first, then check or run');
  if (opts.thinking && opts.command !== 'setup')
    throw new Error('--thinking is setup-only; run setup with it, then check or run');
  if (opts.pictures && opts.command !== 'setup')
    throw new Error('--pictures is setup-only; run setup with it, then check or run');
  if (opts.command === 'run') requireTask(opts);
  if (opts.command === 'setup') {
    const found = opts.context === 'auto' ? await discoverModel(opts) : {};
    const config = buildConfig({
      ...opts,
      ...found,
      pictures: opts.pictures || found.pictures,
    });
    const portable = configForOpenCode(config, openCodeRunFlags({ allowMissing: true }));
    if (opts.dryRun) {
      console.log(JSON.stringify(portable, null, 2));
      return;
    }
    await writeConfig(opts.project, portable, opts);
    console.log(
      `Created ${CONFIG_NAME}. Start ZINC with the same context limit, then use check or run.`,
    );
    return;
  }
  const config = JSON.parse(
    await readFile(path.join(path.resolve(opts.project), CONFIG_NAME), 'utf8'),
  );
  if (opts.command === 'check') {
    console.log(JSON.stringify(await checkServer(config)));
  } else {
    process.exitCode = await (opts.verify
      ? runVerifiedOpenCode(config, opts)
      : runOpenCode(config, opts));
  }
}

if (import.meta.main)
  main().catch((error) => {
    // Do not print fetch/child errors that could include a private URL or token.
    const known =
      /^(Bun 1\.4\.4|Unknown option:|Missing value for|Use a model ID|Context must|Output must|Steps must|Timeout must|Round timeout |Verification |Attempts |ZINC_API_BASE_URL|ZINC .*check|ZINC returned|ZINC context hook|ZINC model discovery|Pass a task|--dry-run is only available for setup|--context auto is setup-only|--pictures is setup-only)/.test(
        error.message,
      );
    console.error(
      known
        ? error.message
        : error.code === 'EEXIST'
          ? `${CONFIG_NAME} already exists; use --force to replace it.`
          : 'OpenCode setup/run failed. Check the project, runtime, and ZINC connection.',
    );
    process.exitCode = 1;
  });
