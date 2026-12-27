import { expect, test } from 'bun:test';
import { mkdir, mkdtemp, readdir, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';

const root = path.resolve(import.meta.dir, '..');
const model = 'qwen4-35b-a3b-q4k-m';
const context = 65536; // the least that Hermes Agent takes

/** Every file below `dir`, by its path. */
async function filesIn(dir: string) {
  const files: Record<string, string> = {};
  for (const entry of await readdir(dir, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const file = path.join(entry.parentPath, entry.name);
    files[path.relative(dir, file)] = await readFile(file, 'utf8');
  }
  return files;
}

// `bun run compile:setup` compiles the helpers that users download. The programs have to do what
// the scripts do on a computer that has neither Bun nor Node.
test('compiled setup helpers write what the scripts write, without Bun or Node', async () => {
  const dir = await mkdtemp(path.join(tmpdir(), 'zinc-compiled-setup-'));
  const server = Bun.serve({
    hostname: '127.0.0.1',
    port: 0,
    fetch(request) {
      const { pathname } = new URL(request.url);
      if (pathname === '/health')
        return Response.json({
          status: 'ok',
          active_model: model,
          context_length: context,
          capabilities: { chat_completions: true, chat_streaming: true, image_input: true },
        });
      if (pathname === '/v1/models')
        return Response.json({
          object: 'list',
          data: [
            {
              id: model,
              active: true,
              context_length: context,
              input_modalities: ['text', 'image'],
            },
          ],
        });
      return new Response(null, { status: 404 });
    },
  });
  const base = `http://127.0.0.1:${server.port}/v1`;
  const options: Record<string, string[]> = {
    opencode: ['--model', model, '--context', 'auto'],
    openclaw: ['--base-url', base],
    hermes: ['--base-url', base],
    pi: ['--base-url', base],
  };
  try {
    const compiled = path.join(dir, 'compiled');
    const build = Bun.spawnSync([process.execPath, 'run', 'compile:setup'], {
      cwd: root,
      env: { ...process.env, ZINC_SETUP_DIR: compiled },
    });
    expect(build.exitCode, build.stderr.toString()).toBe(0);

    const nothing = path.join(dir, 'nothing on this PATH');
    await mkdir(nothing);
    const home = path.join(dir, 'home');
    const project = path.join(home, 'test project ✓'); // some profiles are named after its path
    async function setup(command: string[], client: string) {
      await rm(home, { recursive: true, force: true });
      await mkdir(project, { recursive: true });
      const child = Bun.spawn([...command, 'setup', '--project', project, ...options[client]], {
        cwd: home,
        env: {
          HOME: home,
          PATH: nothing,
          ZINC_API_BASE_URL: base,
          // Bun would keep what it compiled of a script in this home.
          BUN_RUNTIME_TRANSPILER_CACHE_PATH: '0',
        },
        stdout: 'pipe',
        stderr: 'pipe',
      });
      const [exit, stdout, stderr] = await Promise.all([
        child.exited,
        child.stdout.text(),
        child.stderr.text(),
      ]);
      return { exit, stdout, stderr, files: await filesIn(home) };
    }
    for (const client of Object.keys(options)) {
      const script = path.join(root, 'tools', `setup_${client}.mjs`);
      const expected = await setup([process.execPath, script], client);
      expect(expected.exit, `${client}: ${expected.stderr}`).toBe(0);
      expect(JSON.stringify(expected.files)).toContain(model);
      expect(await setup([path.join(compiled, `setup-${client}`)], client)).toEqual(expected);
    }
  } finally {
    server.stop(true);
    await rm(dir, { recursive: true, force: true });
  }
}, 60_000);
