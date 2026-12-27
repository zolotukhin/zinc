import { expect, test } from 'bun:test';
import { randomUUID } from 'node:crypto';
import { mkdir, mkdtemp, readdir, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';

const helper = path.join(import.meta.dir, 'setup_pi.mjs');
const pi = process.env.ZINC_PI_BIN;
const id = 'qwen35-9b-q4k-m';
const keyEnv = 'ZINC_TEST_PI_KEY';
const token = 'fixture-token';

interface Message {
  role: string;
  content: unknown;
  tool_call_id?: string;
}

interface Chat {
  model: string;
  stream: boolean;
  max_tokens: number;
  messages: Message[];
  tools: { function: { name: string } }[];
}

function stream(chunks: { delta?: object; finish?: string }[]) {
  const frames = chunks.map(({ delta = {}, finish = null }) =>
    JSON.stringify({
      id: 'cmpl-pi-fixture',
      object: 'chat.completion.chunk',
      created: 1,
      model: id,
      choices: [{ index: 0, delta, finish_reason: finish }],
    }),
  );
  return new Response(frames.map((frame) => `data: ${frame}\n\n`).join('') + 'data: [DONE]\n\n', {
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

async function withEndpoint(
  check: (fixture: {
    project: string;
    base: string;
    api: {
      model: string | null;
      context: number;
      listedContext: number;
      streaming: boolean;
      pictures?: boolean;
    };
    cli: (...args: string[]) => Promise<{ exit: number; stdout: string; stderr: string }>;
    profile: () => Promise<string>;
    rounds: () => number;
    errors: string[];
  }) => Promise<void>,
) {
  const root = await mkdtemp(path.join(tmpdir(), 'zinc-pi-test-'));
  const project = path.join(root, 'test project ✓');
  const state = path.join(root, 'state');
  const api = {
    model: id as string | null,
    context: 16384,
    listedContext: 16384,
    streaming: true,
    pictures: undefined as boolean | undefined,
  };
  const receipt = randomUUID();
  const errors: string[] = [];
  let rounds = 0;
  const server = Bun.serve({
    hostname: '127.0.0.1',
    port: 0,
    async fetch(request) {
      try {
        expect(request.headers.get('authorization')).toBe(`Bearer ${token}`);
        const { pathname } = new URL(request.url);
        if (pathname === '/gateway/health') {
          return Response.json({
            status: 'ok',
            active_model: api.model,
            context_length: api.context,
            capabilities: {
              chat_completions: true,
              chat_streaming: api.streaming,
              image_input: api.pictures,
            },
          });
        }
        if (pathname === '/gateway/v1/models') {
          return Response.json({
            data: [
              { id: 'unloaded-model', active: false, context_length: 0 },
              ...(api.model
                ? [{ id: api.model, active: true, context_length: api.listedContext }]
                : []),
            ],
          });
        }
        expect(pathname).toBe('/gateway/v1/chat/completions');
        expect(request.method).toBe('POST');
        const body = (await request.json()) as Chat;
        expect(body.model).toBe(id);
        expect(body.stream).toBe(true);
        expect(body.max_tokens).toBe(4096);
        expect(body.tools.map((tool) => tool.function.name)).toContain('read');
        expect(body.messages.some((message) => message.role === 'developer')).toBe(false);
        const callId = 'call_pi_read_receipt';
        const role = { delta: { role: 'assistant' } };
        if (++rounds === 1) {
          expect(
            body.messages.some(
              (message) =>
                message.role === 'user' &&
                JSON.stringify(message.content).includes('Read receipt.txt'),
            ),
          ).toBe(true);
          return stream([
            role,
            {
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    id: callId,
                    type: 'function',
                    function: { name: 'read', arguments: '{"path":' },
                  },
                ],
              },
            },
            { delta: { tool_calls: [{ index: 0, function: { arguments: '"receipt.txt"}' } }] } },
            { finish: 'tool_calls' },
          ]);
        }
        expect(rounds).toBe(2);
        const tool = body.messages.find((message) => message.role === 'tool');
        expect(tool?.tool_call_id).toBe(callId);
        expect(JSON.stringify(tool?.content)).toContain(receipt);
        return stream([role, { delta: { content: 'ZINC_PI_TOOL_OK' } }, { finish: 'stop' }]);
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
  const base = `http://127.0.0.1:${server.port}/gateway/v1`;
  const cli = async (...args: string[]) => {
    const child = Bun.spawn(['node', helper, '--project', project, ...args], {
      cwd: root,
      env: {
        PATH: process.env.PATH,
        HOME: root,
        XDG_STATE_HOME: state,
        XDG_CACHE_HOME: path.join(root, 'cache'),
        PI_CODING_AGENT_DIR: path.join(root, 'other-pi'),
        PI_CODING_AGENT_SESSION_DIR: path.join(root, 'other-sessions'),
        [keyEnv]: token,
      },
      stdin: 'ignore',
      stdout: 'pipe',
      stderr: 'pipe',
      timeout: 35_000,
    });
    const [exit, stdout, stderr] = await Promise.all([
      child.exited,
      child.stdout.text(),
      child.stderr.text(),
    ]);
    return { exit, stdout, stderr };
  };
  const profile = async () => {
    const profiles = path.join(state, 'zinc', 'pi');
    const names = await readdir(profiles);
    expect(names).toHaveLength(1);
    return path.join(profiles, names[0]);
  };
  try {
    await mkdir(project);
    await writeFile(path.join(project, 'receipt.txt'), receipt + '\n');
    await check({ project, base, api, cli, profile, rounds: () => rounds, errors });
    expect(await Bun.file(path.join(root, 'other-pi', 'models.json')).exists()).toBe(false);
    expect(await Bun.file(path.join(root, 'other-sessions')).exists()).toBe(false);
  } finally {
    server.stop(true);
    await rm(root, { recursive: true, force: true });
  }
}

test('Pi setup uses the live context and preserves other settings when refreshed', async () => {
  await withEndpoint(async ({ base, api, cli, profile }) => {
    const setup = ['setup', '--base-url', base + '/', '--api-key-env', keyEnv];
    expect((await cli(...setup)).exit).toBe(0);
    const dir = await profile();
    const modelPath = path.join(dir, 'models.json');
    const settingsPath = path.join(dir, 'settings.json');
    const source = await readFile(modelPath, 'utf8');
    const models = JSON.parse(source);
    const settings = JSON.parse(await readFile(settingsPath, 'utf8'));
    expect(models.providers.zinc.baseUrl).toBe(base);
    expect(models.providers.zinc.apiKey).toBe('$' + keyEnv);
    expect(source).not.toContain(token);
    expect(models.providers.zinc.models[0]).toMatchObject({
      id,
      input: ['text'],
      contextWindow: 16384,
      maxTokens: 4096,
    });
    expect(settings.compaction.modelOverrides[`zinc/${id}`]).toEqual({
      reserveTokens: 4096,
      keepRecentTokens: 8192,
    });
    expect((await cli(...setup)).exit).toBe(0);
    expect(await readFile(modelPath, 'utf8')).toBe(source);

    models.providers.other = { baseUrl: 'https://example.test/v1' };
    await writeFile(modelPath, JSON.stringify(models));
    await writeFile(settingsPath, JSON.stringify({ ...settings, quietStartup: true }));
    api.context = api.listedContext = 8192;
    api.pictures = true;
    const stale = await cli('check', '--pi-bin', 'unused');
    expect(stale.exit).toBe(1);
    expect(stale.stderr).toContain('model or context changed');
    expect((await cli(...setup)).stderr).toContain('--force');
    expect((await cli(...setup, '--force', '--output', '1024')).exit).toBe(0);
    const refreshed = JSON.parse(await readFile(modelPath, 'utf8'));
    expect(refreshed.providers.other).toEqual(models.providers.other);
    expect(refreshed.providers.zinc.models[0]).toMatchObject({
      input: ['text', 'image'],
      contextWindow: 8192,
      maxTokens: 1024,
    });
    expect(JSON.parse(await readFile(settingsPath, 'utf8')).quietStartup).toBe(true);

    // A long context has room for long replies, which the reserve then holds.
    api.context = api.listedContext = 1048576;
    expect((await cli(...setup, '--force')).exit).toBe(0);
    const long = JSON.parse(await readFile(modelPath, 'utf8')).providers.zinc.models[0];
    expect(long).toMatchObject({ contextWindow: 1048576, maxTokens: 32768 });
    expect(
      JSON.parse(await readFile(settingsPath, 'utf8')).compaction.modelOverrides[`zinc/${id}`],
    ).toEqual({ reserveTokens: 32768, keepRecentTokens: 20000 });
  });
});

test('Pi setup rejects unresolved model context, unavailable streaming and invalid output limits', async () => {
  await withEndpoint(async ({ base, api, cli }) => {
    const setup = ['setup', '--base-url', base, '--api-key-env', keyEnv];
    api.model = null;
    expect((await cli(...setup)).stderr).toContain('one loaded model');
    api.model = id;
    api.listedContext = 4096;
    expect((await cli(...setup)).stderr).toContain('live per-slot context');
    api.listedContext = api.context;
    api.streaming = false;
    expect((await cli(...setup)).stderr).toContain('streaming ZINC Chat Completions');
    api.streaming = true;
    expect((await cli(...setup, '--output', '16384')).stderr).toContain('integer --output');
  });
});

test.skipIf(!pi)(
  'Pi reads a project file through streamed ZINC tools and replays the result',
  async () => {
    await withEndpoint(async ({ base, cli, rounds, errors }) => {
      const setup = await cli('setup', '--base-url', base, '--api-key-env', keyEnv);
      expect(setup.exit, setup.stderr).toBe(0);
      const check = await cli('check', '--pi-bin', pi!);
      expect(check.exit, check.stderr).toBe(0);
      expect(check.stdout).toContain('Pi configuration matches');
      const run = await cli(
        'run',
        '--pi-bin',
        pi!,
        '--',
        'Read receipt.txt and report the result.',
      );
      expect(run.exit, run.stderr + errors.join('\n')).toBe(0);
      expect(run.stdout).toContain('ZINC_PI_TOOL_OK');
      expect(rounds()).toBe(2);
      expect(errors).toEqual([]);
    });
  },
  45_000,
);
