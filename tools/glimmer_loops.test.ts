import { expect, test } from 'bun:test';
import { spawnSync } from 'node:child_process';

test("Glimmer's product loops are what their generator writes, and it proves them on made-up numbers", () => {
  const result = spawnSync('python3', ['tools/glimmer_loops.py', '--check'], {
    cwd: new URL('..', import.meta.url),
    encoding: 'utf8',
    timeout: 90_000,
  });
  const diagnostic = [result.stdout, result.stderr, result.error?.message, result.signal]
    .filter(Boolean)
    .join('\n');
  expect(result.status, diagnostic).toBe(0);
}, 100_000);
