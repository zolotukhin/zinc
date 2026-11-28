import { expect, test } from 'bun:test';
import { randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';

const helper = path.join(import.meta.dir, 'setup_hermes.mjs');
const id = 'qwen38-27b-q4k-m';
const context = 65536;
const envKey = 'ZINC_TEST_HERMES_KEY';
const token = 'fixture-token';

async function withEndpoint(
  check: (fixture: {
    root: string;
    project: string;
    state: string;
    api: { model: string | null; context: number; listedContext: number };
    base: string;
    cli: (...args: string[]) => Promise<{ exit: number; stdout: string; stderr: string }>;
    rounds: () => number;
    errors: string[];
  }) => Promise<void>,
) {
  const root = await mkdtemp(path.join(tmpdir(), 'zinc-hermes-test-'));
  const project = path.join(root, 'test project');
  const state = path.join(root, 'state');
  const api = { model: id as string | null, context, listedContext: context };
  const receipt = randomUUID();
  const errors: string[] = [];
  let rounds = 0;
  const server = Bun.serve({
    hostname: '127.0.0.1',
    port: 0,
    async fetch(request) {
      try {
        const url = new URL(request.url);
        expect(request.headers.get('authorization')).toBe(`Bearer ${token}`);
        if (url.pathname === '/health') {
          return Response.json({
            status: 'ok',
            active_model: api.model,
            context_length: api.model ? api.context : null,
            capabilities: { chat_completions: true, chat_streaming: true },
          });
        }
        if (url.pathname === '/v1/models') {
          return Response.json({
            object: 'list',
            data: [
              { id: 'unloaded-model', active: false, context_length: 0 },
              ...(api.model
                ? [{ id: api.model, active: true, context_length: api.listedContext }]
                : []),
            ],
          });
        }
        // Hermes probes some local-server metadata routes that ZINC does not expose.
        if (request.method === 'GET') return new Response(null, { status: 404 });
        expect(url.pathname).toBe('/v1/chat/completions');
        expect(request.method).toBe('POST');
        const body = await request.json();
        expect(body.model).toBe(id);
        expect(body.stream).toBe(true);
        expect(
          body.tools.map((tool: { function: { name: string } }) => tool.function.name),
        ).toContain('read_file');
        const messages = body.messages as {
          role: string;
          content: string;
          tool_call_id?: string;
        }[];
        expect(messages.some((message) => message.role === 'developer')).toBe(false);
        const callId = 'call_zinc_read_receipt';
        const role = { role: 'assistant', content: '' };
        if (++rounds === 1) {
          expect(
            messages.some(
              (message) => message.role === 'user' && message.content.includes('read receipt.txt'),
            ),
          ).toBe(true);
          return stream([
            { role },
            {
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    id: callId,
                    type: 'function',
                    function: { name: 'read_file', arguments: '{"path":' },
                  },
                ],
              },
            },
            { delta: { tool_calls: [{ index: 0, function: { arguments: '"receipt.txt"}' } }] } },
            { finish: 'tool_calls' },
          ]);
        }
        expect(rounds).toBe(2);
        const tool = messages.find((message) => message.role === 'tool');
        expect(tool?.tool_call_id).toBe(callId);
        expect(tool?.content).toContain(receipt);
        return stream([
          { role },
          { delta: { content: 'ZINC_HERMES_TOOL_OK' } },
          { finish: 'stop' },
        ]);
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        errors.push(message);
        return Response.json(
          { error: { message, type: 'invalid_request_error' } },
          { status: 400 },
        );
      }
    },
  });
  const base = `http://127.0.0.1:${server.port}/v1`;
  const cli = async (...args: string[]) => {
    const child = Bun.spawn(['node', helper, ...args], {
      cwd: root,
      env: {
        PATH: process.env.PATH,
        XDG_STATE_HOME: state,
        XDG_CACHE_HOME: path.join(root, 'cache'),
        HERMES_HOME: path.join(root, 'other-hermes'),
        HERMES_PROFILE: 'other-profile',
        [envKey]: token,
      },
      stdin: 'ignore',
      stdout: 'pipe',
      stderr: 'pipe',
      timeout: 45_000,
    });
    const [exit, stdout, stderr] = await Promise.all([
      child.exited,
      child.stdout.text(),
      child.stderr.text(),
    ]);
    return { exit, stdout, stderr };
  };
  try {
    await mkdir(project);
    await writeFile(path.join(project, 'receipt.txt'), receipt + '\n');
    await check({ root, project, state, api, base, cli, rounds: () => rounds, errors });
  } finally {
    server.stop(true);
    const profiles = path.join(state, 'zinc', 'hermes');
    if (hermes) {
      for (const name of await readdir(profiles).catch(() => [])) {
        const home = path.join(profiles, name);
        if (!(await Bun.file(path.join(home, 'gateway.pid')).exists())) continue;
        const stop = Bun.spawn([hermes, 'gateway', 'stop', '--interrupt'], {
          env: { PATH: process.env.PATH, HERMES_HOME: home },
          stdin: 'ignore',
          stdout: 'ignore',
          stderr: 'ignore',
          timeout: 15_000,
        });
        await stop.exited;
      }
    }
    await rm(root, { recursive: true, force: true });
  }
}

function stream(chunks: { role?: object; delta?: object; finish?: string }[]) {
  const events = chunks.map(
    ({ role, delta, finish }) =>
      `data: ${JSON.stringify({
        id: 'chatcmpl-zinc-fixture',
        object: 'chat.completion.chunk',
        created: 0,
        model: id,
        choices: [{ index: 0, delta: delta ?? role ?? {}, finish_reason: finish ?? null }],
      })}\n\n`,
  );
  return new Response(events.join('') + 'data: [DONE]\n\n', {
    headers: { 'content-type': 'text/event-stream' },
  });
}

test('Hermes setup uses live context and preserves the isolated config across retries', async () => {
  await withEndpoint(async ({ base, project, api, cli, state, root, errors }) => {
    const args = ['setup', '--project', project, '--base-url', base, '--api-key-env', envKey];
    const [first, repeated] = await Promise.all([cli(...args), cli(...args)]);
    expect([first.exit, repeated.exit]).toEqual([0, 0]);
    const config = first.stdout.trim().split('Hermes config ')[1];
    expect(config).toStartWith(state + path.sep);
    const content = await readFile(config, 'utf8');
    expect(JSON.parse(content).model).toEqual({
      provider: 'custom',
      default: id,
      base_url: base,
      api_mode: 'chat_completions',
      context_length: context,
      key_env: envKey,
    });
    expect(content).not.toContain(token);
    expect(await readdir(project)).toEqual(['receipt.txt']);
    expect(await readdir(root)).not.toContain('other-hermes');

    api.context = api.listedContext = 4096;
    const tooSmall = await cli(...args);
    expect(tooSmall.exit).toBe(1);
    expect(tooSmall.stderr).toContain('Hermes requires at least 64000');

    api.context = 131072;
    const inconsistent = await cli(...args);
    expect(inconsistent.exit).toBe(1);
    expect(inconsistent.stderr).toContain('same live per-slot context');

    api.model = null;
    const unloaded = await cli(...args);
    expect(unloaded.exit).toBe(1);
    expect(unloaded.stderr).toContain('one loaded model');

    api.model = id;
    api.listedContext = api.context;
    const changed = await cli(...args);
    expect(changed.exit).toBe(1);
    expect(changed.stderr).toContain('already has a different Hermes config');
    expect(await readFile(config, 'utf8')).toBe(content);
    expect((await cli(...args, '--force')).exit).toBe(0);
    expect(JSON.parse(await readFile(config, 'utf8')).model.context_length).toBe(api.context);
    expect(await readdir(path.dirname(config))).toEqual(['config.yaml']);
    expect(errors).toEqual([]);
  });
});

const hermes = process.env.ZINC_HERMES_BIN;
test.skipIf(!hermes)(
  'Hermes v0.23.5 reads a project file through streamed ZINC tool calls',
  async () => {
    await withEndpoint(async ({ base, project, api, cli, rounds, errors, root }) => {
      const projectArgs = ['--project', project, '--hermes-bin', hermes!];
      const setup = await cli('setup', ...projectArgs, '--base-url', base, '--api-key-env', envKey);
      expect(setup.exit, setup.stderr).toBe(0);
      const check = await cli('check', ...projectArgs);
      expect(check.exit, check.stderr).toBe(0);
      expect(check.stdout).toContain(id);
      expect(rounds()).toBe(0);

      api.context = api.listedContext = 131072;
      const stale = await cli('check', ...projectArgs);
      expect(stale.exit).toBe(1);
      expect(stale.stderr).toContain('model or context changed');
      api.context = api.listedContext = context;

      const run = await cli(
        'run',
        ...projectArgs,
        '--',
        'Use read_file to read receipt.txt and report it.',
      );
      expect(errors).toEqual([]);
      expect(run.exit, run.stdout + run.stderr).toBe(0);
      expect(run.stdout).toContain('ZINC_HERMES_TOOL_OK');
      expect(rounds()).toBe(2);
      expect((await cli('check', ...projectArgs)).exit).toBe(0);
      expect(await readdir(root)).not.toContain('other-hermes');
    });
  },
  90_000,
);
