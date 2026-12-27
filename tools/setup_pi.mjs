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
const LOCAL_KEY = 'zinc-local';
const exec = promisify(execFile);

const help = `ZINC → Pi coding agent

node setup-pi.mjs [setup|check|run] [options] [-- task]
  --project DIR        Existing working directory (default current directory)
  --pi-bin PATH        Pi executable (default pi on PATH)
  --base-url URL       Setup only, ZINC API base (default ${DEFAULT_BASE_URL})
  --api-key-env NAME   Setup only, environment variable for the endpoint key
  --output TOKENS      Setup only, Pi's output budget (default a quarter of the
                       context up to 4096, or an eighth up to 32768 if more)
  --force              Setup only, refresh this project's ZINC provider and context

Start ZINC with a loaded model. Run opens Pi. Pass a task after run -- for a one-shot turn.`;

function baseUrl(input) {
  try {
    const url = new URL(input);
    url.pathname = url.pathname.replace(/\/+$/, '');
    if (
      ['http:', 'https:'].includes(url.protocol) &&
      !url.username &&
      !url.password &&
      !url.search &&
      !url.hash &&
      url.pathname.endsWith('/v1')
    )
      return url.href;
  } catch {
    // Use the same message for malformed URLs and unsupported endpoint shapes.
  }
  throw new Error(
    'Use an HTTP(S) ZINC API base ending in /v1, without credentials or query parameters',
  );
}

function keyReference(name) {
  if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(name))
    throw new Error('Use an environment variable name for the ZINC API key');
  return '$' + name;
}

function resolveKey(reference) {
  if (reference === LOCAL_KEY) return LOCAL_KEY;
  if (typeof reference !== 'string' || !reference.startsWith('$'))
    throw new Error('Run setup with --api-key-env NAME to configure an endpoint key');
  const name = reference.slice(1);
  keyReference(name);
  const key = process.env[name];
  if (!key?.trim()) throw new Error(`Set ${name} to the ZINC API key before continuing`);
  return key;
}

async function discoveryRequest(url, route, key) {
  let response;
  try {
    response = await fetch(url, {
      headers: { authorization: `Bearer ${key}` },
      redirect: 'error',
      signal: AbortSignal.timeout(10_000),
    });
  } catch {
    throw new Error(`Could not reach ZINC ${route}. Check the server address and health.`);
  }
  if (!response.ok) {
    await response.body?.cancel();
    throw new Error(
      `ZINC ${route} returned HTTP ${response.status}. Check health and credentials.`,
    );
  }
  try {
    return await response.json();
  } catch {
    throw new Error(`ZINC ${route} did not return a complete JSON response`);
  }
}

async function discover(base, reference) {
  const key = resolveKey(reference);
  const [health, models] = await Promise.all([
    discoveryRequest(base.slice(0, -3) + '/health', '/health', key),
    discoveryRequest(base + '/models', '/v1/models', key),
  ]);
  if (health?.status !== 'ok') throw new Error('ZINC is not healthy');
  if (
    health.capabilities?.chat_completions === false ||
    health.capabilities?.chat_streaming === false
  )
    throw new Error('Pi requires streaming ZINC Chat Completions');

  const rows = Array.isArray(models?.data) ? models.data.filter(Boolean) : [];
  const active =
    typeof health.active_model === 'string'
      ? rows.filter((row) => row.id === health.active_model && row.active !== false)
      : rows.filter((row) => row.active === true);
  const [model] = active;
  if (
    active.length !== 1 ||
    typeof model?.id !== 'string' ||
    model.id.trim() !== model.id ||
    !model.id ||
    /[\x00-\x1f\x7f]/.test(model.id)
  )
    throw new Error('Start ZINC with one loaded model listed in /health and /v1/models');

  const healthContext = health.context_length ?? health.gpu_context_capacity_tokens;
  const context = healthContext ?? model.context_length;
  if (
    !Number.isSafeInteger(context) ||
    context < 2 ||
    (model.context_length !== undefined && model.context_length !== context)
  )
    throw new Error('ZINC health and model discovery must agree on the live per-slot context');
  return { id: model.id, context, pictures: health.capabilities?.image_input === true };
}

function profileFor(project) {
  const state = process.env.XDG_STATE_HOME;
  const root = state && path.isAbsolute(state) ? state : path.join(homedir(), '.local', 'state');
  const id = createHash('sha256').update(project).digest('hex').slice(0, 24);
  return path.join(root, 'zinc', 'pi', id);
}

function isObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

async function readConfig(filename) {
  const entry = await lstat(filename).catch((error) => {
    if (error.code === 'ENOENT') return null;
    throw error;
  });
  if (!entry) return null;
  if (!entry.isFile()) throw new Error(`Expected a regular file at ${filename}`);
  const text = await readFile(filename, 'utf8');
  let value;
  try {
    value = JSON.parse(text);
  } catch {
    throw new Error(`Invalid JSON in ${filename}`);
  }
  if (!isObject(value)) throw new Error(`Expected a JSON object in ${filename}`);
  return { text, value };
}

async function writeConfig(filename, original, value) {
  const text = JSON.stringify(value, null, 2) + '\n';
  if (text === original?.text) return;
  const pending = path.join(path.dirname(filename), `.zinc-config-${randomUUID()}`);
  try {
    await writeFile(pending, text, { flag: 'wx', mode: 0o600 });
    const current = await readConfig(filename);
    if (current?.text === text) return;
    if (current?.text !== original?.text)
      throw new Error(`${filename} changed during setup. Rerun setup to apply the configuration.`);
    if (current) await rename(pending, filename);
    else await link(pending, filename);
  } finally {
    await rm(pending, { force: true });
  }
}

function outputBudget(input, context) {
  const limit =
    input === undefined
      ? Math.max(
          Math.min(4096, Math.floor(context / 4)),
          Math.min(32768, Math.floor(context / 8)),
          1,
        )
      : Number(input);
  if (!Number.isSafeInteger(limit) || limit < 1 || limit >= context)
    throw new Error(`Use an integer --output between 1 and ${context - 1}`);
  return limit;
}

async function setup(profile, base, reference, output, force) {
  const model = await discover(base, reference);
  const maxTokens = outputBudget(output, model.context);
  const provider = {
    baseUrl: base,
    api: 'openai-completions',
    apiKey: reference,
    compat: { supportsDeveloperRole: false, supportsStore: false, maxTokensField: 'max_tokens' },
    models: [
      {
        id: model.id,
        name: model.id,
        input: model.pictures ? ['text', 'image'] : ['text'],
        contextWindow: model.context,
        maxTokens,
        reasoning: false,
      },
    ],
  };
  const modelPath = path.join(profile, 'models.json');
  const settingsPath = path.join(profile, 'settings.json');
  const [models, settings] = await Promise.all([readConfig(modelPath), readConfig(settingsPath)]);
  const providers = models?.value.providers ?? {};
  if (!isObject(providers)) throw new Error(`Expected a providers object in ${modelPath}`);
  if (
    providers.zinc !== undefined &&
    JSON.stringify(providers.zinc) !== JSON.stringify(provider) &&
    !force
  )
    throw new Error(
      'This project already has a different ZINC provider. Rerun setup with --force to refresh it.',
    );

  // Pi's default compaction reserve is 16K. This model's holds one reply.
  const compaction = settings?.value.compaction ?? {};
  const overrides = compaction.modelOverrides ?? {};
  if (!isObject(compaction) || !isObject(overrides))
    throw new Error(`Expected compaction settings to be objects in ${settingsPath}`);
  const modelKey = `zinc/${model.id}`;
  const limits = {
    ...overrides[modelKey],
    reserveTokens: Math.min(maxTokens, Math.floor(model.context / 2)),
    keepRecentTokens: Math.min(20_000, Math.floor(model.context / 2)),
  };
  await mkdir(profile, { recursive: true, mode: 0o700 });
  await writeConfig(settingsPath, settings, {
    ...settings?.value,
    compaction: { ...compaction, modelOverrides: { ...overrides, [modelKey]: limits } },
  });
  await writeConfig(modelPath, models, {
    ...models?.value,
    providers: { ...providers, zinc: provider },
  });
  console.log(
    `Configured ${model.id} at ${model.context} tokens with a ${maxTokens}-token output budget\nPi profile ${profile}`,
  );
}

async function verify(binary, env, project, profile) {
  const config = (await readConfig(path.join(profile, 'models.json')))?.value.providers?.zinc;
  const model = config?.models?.[0];
  if (config?.api !== 'openai-completions' || config.models?.length !== 1 || !model?.id)
    throw new Error('Run setup for this project first');
  const live = await discover(baseUrl(config.baseUrl), config.apiKey);
  if (model.id !== live.id || model.contextWindow !== live.context)
    throw new Error('ZINC model or context changed. Rerun setup with --force for this project.');
  if (!Number.isSafeInteger(model.maxTokens))
    throw new Error('Rerun setup to configure Pi’s output budget');
  outputBudget(model.maxTokens, live.context);
  let stdout;
  try {
    ({ stdout } = await exec(binary, ['--offline', '--list-models', 'zinc'], {
      cwd: project,
      env,
      timeout: 15_000,
      maxBuffer: 1024 * 1024,
    }));
  } catch (error) {
    if (error.code === 'ENOENT') throw new Error('Install Pi and put pi on PATH, or pass --pi-bin');
    throw new Error('Pi could not read this project’s model registry');
  }
  if (
    !stdout.split('\n').some(
      (line) =>
        /^zinc\s/.test(line) &&
        line
          .slice(4)
          .trimStart()
          .startsWith(model.id + ' '),
    )
  )
    throw new Error(
      'Pi did not register the loaded ZINC model. Check the Pi installation and configuration.',
    );
  return live;
}

function run(binary, env, project, model, task) {
  const args = ['--offline', '--provider', 'zinc', '--model', model];
  if (task) args.push('--print', '--no-session', '--', task);
  return new Promise((resolve, reject) => {
    const child = spawn(binary, args, { cwd: project, env, stdio: 'inherit' });
    child.once('error', reject);
    child.once('close', (code, signal) => resolve(code ?? 128 + constants.signals[signal]));
  });
}

async function main() {
  const argv = process.argv.slice(2);
  const separator = argv.indexOf('--');
  const task =
    separator === -1
      ? ''
      : argv
          .slice(separator + 1)
          .join(' ')
          .trim();
  const { values, positionals } = parseArgs({
    args: separator === -1 ? argv : argv.slice(0, separator),
    allowPositionals: true,
    options: {
      help: { type: 'boolean', short: 'h' },
      project: { type: 'string', default: '.' },
      'base-url': { type: 'string' },
      'api-key-env': { type: 'string' },
      'pi-bin': { type: 'string', default: 'pi' },
      output: { type: 'string' },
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
    (separator !== -1 && (command !== 'run' || !task))
  )
    throw new Error('Use setup, check or run. Pass a one-shot task after run --');
  if (
    command !== 'setup' &&
    ['base-url', 'api-key-env', 'output', 'force'].some((key) => key in values)
  )
    throw new Error('Use setup to change the endpoint, key or output budget');

  const project = await realpath(values.project);
  if (!(await stat(project)).isDirectory())
    throw new Error('--project must be an existing directory');
  const profile = profileFor(project);
  if (command === 'setup') {
    await setup(
      profile,
      baseUrl(values['base-url'] ?? DEFAULT_BASE_URL),
      values['api-key-env'] === undefined ? LOCAL_KEY : keyReference(values['api-key-env']),
      values.output,
      values.force,
    );
    return;
  }

  const configuredBinary = values['pi-bin'];
  const binary = configuredBinary.includes(path.sep)
    ? path.resolve(configuredBinary)
    : configuredBinary;
  const env = { ...process.env, PI_CODING_AGENT_DIR: profile };
  delete env.PI_CODING_AGENT_SESSION_DIR;
  const model = await verify(binary, env, project, profile);
  if (command === 'check')
    console.log(`Pi configuration matches ${model.id} at ${model.context} tokens`);
  else process.exitCode = await run(binary, env, project, model.id, task);
}

main().catch((error) => {
  console.error(`setup-pi: ${error.message}`);
  process.exitCode = 1;
});
