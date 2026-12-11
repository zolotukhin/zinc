import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { QWEN_SMOKE_CASES, managedModelRoot } from '../tests/test_qwen_smoke';

// Every Qwen smoke model, plus the first OpenAI API smoke server model.
const MODELS = [
  ...new Set([...QWEN_SMOKE_CASES.map((entry) => entry.managedId), 'qwen35-9b-q4k-m']),
];

function install(root: string) {
  for (const id of MODELS) {
    mkdirSync(join(root, id), { recursive: true });
    writeFileSync(join(root, id, 'model.gguf'), '');
  }
}

function summary(env: Record<string, string>) {
  const result = Bun.spawnSync(['bun', join(import.meta.dir, 'print_test_summary.ts')], {
    env: { PATH: process.env.PATH ?? '', ...env },
  });
  expect(result.exitCode).toBe(0);
  return result.stdout.toString();
}

test('smoke status follows the model root the smoke tests use, XDG_CACHE_HOME included', () => {
  const dir = mkdtempSync(join(tmpdir(), 'zinc-summary-'));
  try {
    const home = join(dir, 'home');
    const emptyXdg = join(dir, 'empty-xdg');
    const fullXdg = join(dir, 'full-xdg');
    // Models in the platform default cache must not count when XDG_CACHE_HOME
    // points elsewhere: the smoke tests would skip, so the summary must too.
    install(managedModelRoot({}, process.platform, home));
    mkdirSync(emptyXdg);
    const skipped = summary({ HOME: home, XDG_CACHE_HOME: emptyXdg });
    expect(skipped).toContain('Qwen smoke: skipped');
    expect(skipped).toContain('OpenAI API smoke: skipped');

    install(managedModelRoot({ XDG_CACHE_HOME: fullXdg }));
    const ran = summary({ HOME: home, XDG_CACHE_HOME: fullXdg });
    expect(ran).toContain('Qwen smoke: ran');
    expect(ran).toContain('OpenAI API smoke: ran');
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
