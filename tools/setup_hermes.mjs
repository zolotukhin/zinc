#!/usr/bin/env node
import { execFile, spawn } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import {
  link,
  lstat,
  mkdir,
  readFile,
  realpath,
  rename,
  rm,
  stat,
  writeFile,
} from 'node:fs/promises';
import { constants, homedir } from 'node:os';
import path from 'node:path';
import { parseArgs, promisify } from 'node:util';

const DEFAULT_BASE_URL = 'http://127.0.0.1:9090/v1';
const MIN_CONTEXT = 64_000;
const LOCAL_KEY = 'zinc-local';
const exec = promisify(execFile);

const help = `ZINC → Hermes Agent

node setup-hermes.mjs [setup|check|run] --project DIR [options] [-- task]
  --project DIR        Existing working directory (default current directory)
  --hermes-bin PATH    Hermes executable (default hermes on PATH)
  --base-url URL       Setup only, ZINC API base (default ${DEFAULT_BASE_URL})
  --api-key-env NAME   Setup only, environment variable for the endpoint key
  --force             Setup only, replace this project's Hermes config

Start ZINC with at least ${MIN_CONTEXT} context tokens per slot before setup.
Run opens interactive Hermes chat. Pass a task after -- for a one-shot turn.`;

function normalizeBaseUrl(input) {
  const url = new URL(input);
  url.pathname = url.pathname.replace(/\/+$/, '');
  if (
    !['http:', 'https:'].includes(url.protocol) ||
    url.username ||
    url.password ||
    url.search ||
    url.hash ||
    !url.pathname.endsWith('/v1')
  )
    throw new Error(
      'Use an HTTP(S) ZINC API base URL ending in /v1 without credentials or query parameters',
    );
  return url.href;
}

function apiKey(keyEnv) {
  if (keyEnv === undefined) return LOCAL_KEY;
  if (typeof keyEnv !== 'string' || !/^[A-Z][A-Z0-9_]*$/.test(keyEnv))
    throw new Error('Use an environment variable name for the API key');
  const key = process.env[keyEnv]?.trim();
  if (!key) throw new Error(`Set ${keyEnv} to the ZINC API key before continuing`);
  return key;
}

async function discoveryRequest(base, suffix, key) {
  const url = suffix === '/health' ? base.slice(0, -3) + suffix : base + suffix;
  let response;
  try {
    response = await fetch(url, {
      headers: { authorization: `Bearer ${key}` },
      redirect: 'error',
      signal: AbortSignal.timeout(10_000),
    });
  } catch {
    throw new Error(`Could not reach ZINC ${suffix}. Check the server address and health.`);
  }
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(
      `ZINC ${suffix} returned HTTP ${response.status}. Check server health and credentials.`,
    );
  }
  try {
    return await response.json();
  } catch {
    throw new Error(`ZINC ${suffix} did not return a complete JSON response`);
  }
}

async function discover(base, key) {
  const [health, models] = await Promise.all([
    discoveryRequest(base, '/health', key),
    discoveryRequest(base, '/models', key),
  ]);
  if (health?.status !== 'ok') throw new Error('ZINC is not healthy');
  if (
    health.capabilities?.chat_completions === false ||
    health.capabilities?.chat_streaming === false
  )
    throw new Error('Hermes needs a ZINC server with streaming Chat Completions');

  const rows = Array.isArray(models?.data) ? models.data.filter(Boolean) : [];
  const active = rows.filter((row) => row.active !== false && row.id === health.active_model);
  const [model] = active;
  if (active.length !== 1 || typeof model?.id !== 'string' || !model.id.trim())
    throw new Error('Start ZINC with one loaded model listed in /health and /v1/models');
  if (/[\x00-\x1f\x7f]|\$\{/.test(model.id))
    throw new Error(
      'The loaded model ID contains characters Hermes cannot handle in configuration',
    );

  const context = health.context_length;
  if (!Number.isSafeInteger(context) || context !== model.context_length)
    throw new Error('ZINC health and model discovery must report the same live per-slot context');
  if (context < MIN_CONTEXT)
    throw new Error(
      `ZINC is serving ${context} tokens per slot. Hermes requires at least ${MIN_CONTEXT}. Restart ZINC with -c 65536 --parallel 1 on a GPU that fits the model and KV cache.`,
    );
  return { id: model.id, context };
}

function profileFor(project) {
  const state = process.env.XDG_STATE_HOME;
  const root = state && path.isAbsolute(state) ? state : path.join(homedir(), '.local', 'state');
  const id = createHash('sha256').update(project).digest('hex').slice(0, 24);
  return path.join(root, 'zinc', 'hermes', id);
}

function buildConfig(base, model, keyEnv) {
  return {
    // Schema used by the tested Hermes v0.23.5 client.
    _config_version: 54,
    model: {
      provider: 'custom',
      default: model.id,
      base_url: base,
      api_mode: 'chat_completions',
      context_length: model.context,
      ...(keyEnv ? { key_env: keyEnv } : { api_key: LOCAL_KEY }),
    },
    terminal: { backend: 'local', cwd: '.' },
    platform_toolsets: { cli: ['file', 'terminal', 'skills', 'memory'] },
    gateway: { unmanaged_idle_exit_seconds: 30 },
    security: { allow_lazy_installs: false },
    auxiliary: {
      compression: { provider: 'main' },
      title_generation: { enabled: false },
    },
  };
}

async function writeConfig(profile, filename, config, force) {
  // JSON is valid YAML. Atomically publish the complete config, even when two setups race.
  const content = JSON.stringify(config, null, 2) + '\n';
  await mkdir(profile, { recursive: true, mode: 0o700 });
  const pending = path.join(profile, `.zinc-config-${randomUUID()}`);
  try {
    await writeFile(pending, content, { flag: 'wx', mode: 0o600 });
    if (force) {
      await rename(pending, filename);
      return;
    }
    try {
      await link(pending, filename);
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
      if (!(await lstat(filename)).isFile() || (await readFile(filename, 'utf8')) !== content)
        throw new Error(
          'This project already has a different Hermes config. Review it or rerun setup with --force.',
        );
    }
  } finally {
    await rm(pending, { force: true });
  }
}

async function readHermesModel(binary, env, project, filename) {
  if (!(await lstat(filename).catch(() => null))?.isFile())
    throw new Error('Run setup for this project first');
  try {
    const { stdout } = await exec(binary, ['config', 'get', 'model', '--json'], {
      cwd: project,
      env,
      timeout: 15_000,
      maxBuffer: 1024 * 1024,
    });
    return JSON.parse(stdout);
  } catch (error) {
    if (error.code === 'ENOENT')
      throw new Error('Install Hermes Agent and put hermes on PATH, or pass --hermes-bin');
    throw new Error(
      'Hermes could not read this project’s model config. Check the Hermes installation and config.',
    );
  }
}

function run(binary, env, project, model, task) {
  const args = ['chat', '--cli', '--provider', 'custom', `--model=${model}`];
  if (task) args.push('--oneshot', `--query=${task}`);
  return new Promise((resolve, reject) => {
    const child = spawn(binary, args, { cwd: project, env, stdio: 'inherit' });
    child.once('error', reject);
    child.once('close', (code, signal) => resolve(code ?? 128 + constants.signals[signal]));
  });
}

async function main() {
  const argv = process.argv.slice(2);
  const separator = argv.indexOf('--');
  const hasTask = separator !== -1;
  const task = hasTask
    ? argv
        .slice(separator + 1)
        .join(' ')
        .trim()
    : '';
  const { values, positionals } = parseArgs({
    args: hasTask ? argv.slice(0, separator) : argv,
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      project: { type: 'string', default: '.' },
      'base-url': { type: 'string' },
      'api-key-env': { type: 'string' },
      'hermes-bin': { type: 'string', default: 'hermes' },
      force: { type: 'boolean' },
    },
  });
  const [command = 'setup'] = positionals;
  if (values.help) {
    console.log(help);
    return;
  }
  if (
    !['setup', 'check', 'run'].includes(command) ||
    positionals.length > 1 ||
    (hasTask && (command !== 'run' || !task))
  )
    throw new Error('Use setup, check or run. Pass a one-shot task after run --');
  if (command !== 'setup' && (values['base-url'] || values['api-key-env'] || values.force))
    throw new Error('Use setup to change the endpoint or key environment variable');

  const project = await realpath(values.project);
  if (!(await stat(project)).isDirectory())
    throw new Error('--project must be an existing directory');
  const profile = profileFor(project);
  const filename = path.join(profile, 'config.yaml');
  if (command === 'setup') {
    const base = normalizeBaseUrl(values['base-url'] ?? DEFAULT_BASE_URL);
    const model = await discover(base, apiKey(values['api-key-env']));
    await writeConfig(
      profile,
      filename,
      buildConfig(base, model, values['api-key-env']),
      values.force,
    );
    console.log(`Configured ${model.id} at ${model.context} tokens\nHermes config ${filename}`);
    return;
  }

  const configuredBinary = values['hermes-bin'];
  const binary = configuredBinary.includes(path.sep)
    ? path.resolve(configuredBinary)
    : configuredBinary;
  const env = { ...process.env, HERMES_HOME: profile };
  // A launcher inherited from another Hermes session must use this project's profile.
  for (const key of ['HERMES_PROFILE', 'HERMES_TUI_GATEWAY_URL', 'HERMES_IGNORE_USER_CONFIG'])
    delete env[key];
  const config = await readHermesModel(binary, env, project, filename);
  if (config?.provider !== 'custom' || config.api_mode !== 'chat_completions')
    throw new Error('Rerun setup to configure Hermes for ZINC Chat Completions');
  const base = normalizeBaseUrl(config.base_url);
  const model = await discover(base, apiKey(config.key_env));
  if (model.id !== config.default || model.context !== config.context_length)
    throw new Error('ZINC model or context changed. Rerun setup with --force for this project.');
  if (command === 'check')
    console.log(`Hermes configuration matches ${model.id} at ${model.context} tokens`);
  else process.exitCode = await run(binary, env, project, model.id, task);
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
