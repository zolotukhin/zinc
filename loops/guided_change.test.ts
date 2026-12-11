import { describe, expect, test } from 'bun:test';
import { resolve } from 'node:path';

import {
  detectRegressions,
  parseOutputText,
  parseTokPerSec,
  type ModelBaseline,
} from './guided_change';

describe('parseTokPerSec', () => {
  test("parses 'Generated N tokens in Xs' format", () => {
    expect(parseTokPerSec('Generated 32 tokens in 0.88s')).toBeCloseTo(36.36, 1);
  });

  test('parses milliseconds', () => {
    expect(parseTokPerSec('Generated 32 tokens in 880ms')).toBeCloseTo(36.36, 1);
  });

  test('parses tok/s format', () => {
    expect(parseTokPerSec('decode: 42.5 tok/s')).toBeCloseTo(42.5, 1);
  });

  test('returns null for no match', () => {
    expect(parseTokPerSec('no tokens here')).toBeNull();
  });
});

describe('parseOutputText', () => {
  test('extracts output text', () => {
    expect(parseOutputText('Output (32 tokens): Paris. The capital')).toBe('Paris. The capital');
  });

  test('handles single token', () => {
    expect(parseOutputText('Output (1 token): Paris')).toBe('Paris');
  });

  test('returns empty for no match', () => {
    expect(parseOutputText('no output line')).toBe('');
  });
});

// ── regression detection ────────────────────────────────────────────

function makeBaseline(overrides: Partial<ModelBaseline> = {}): ModelBaseline {
  return {
    id: 'test-model',
    path: '/tmp/test.gguf',
    tokPerSec: 36,
    tokPerSecSamples: [35.8, 36, 36.2],
    promptTokens: 6,
    promptTokenSamples: [6, 6, 6],
    correct: true,
    outputPreview: 'Paris. The capital of France',
    ...overrides,
  };
}

describe('detectRegressions', () => {
  test('no regression when performance is stable', () => {
    const baselines = [makeBaseline({ id: 'm1', tokPerSec: 36 })];
    const after = [makeBaseline({ id: 'm1', tokPerSec: 35.5 })];
    const reports = detectRegressions(baselines, after);
    expect(reports.length).toBe(1);
    expect(reports[0].regressed).toBe(false);
  });

  test('detects regression beyond threshold', () => {
    const baselines = [makeBaseline({ id: 'm1', tokPerSec: 36 })];
    const after = [makeBaseline({ id: 'm1', tokPerSec: 34 })]; // -2 tok/s = -5.5%
    const reports = detectRegressions(baselines, after);
    expect(reports[0].regressed).toBe(true);
    expect(reports[0].deltaTps).toBeCloseTo(-2, 1);
  });

  test('detects correctness regression', () => {
    const baselines = [makeBaseline({ id: 'm1', correct: true })];
    const after = [makeBaseline({ id: 'm1', correct: false, tokPerSec: 40 })];
    const reports = detectRegressions(baselines, after);
    expect(reports[0].regressed).toBe(true);
  });

  test('handles multiple models independently', () => {
    const baselines = [
      makeBaseline({ id: 'small', tokPerSec: 120 }),
      makeBaseline({ id: 'large', tokPerSec: 36 }),
    ];
    const after = [
      makeBaseline({ id: 'small', tokPerSec: 110 }), // -8.3% → regressed
      makeBaseline({ id: 'large', tokPerSec: 37 }), // +2.8% → ok
    ];
    const reports = detectRegressions(baselines, after);
    const small = reports.find((r) => r.model.id === 'small')!;
    const large = reports.find((r) => r.model.id === 'large')!;
    expect(small.regressed).toBe(true);
    expect(large.regressed).toBe(false);
  });

  test('respects floor threshold for slow models', () => {
    // At 5 tok/s, 3% = 0.15, but floor is 0.5
    const baselines = [makeBaseline({ id: 'm1', tokPerSec: 5 })];
    const after = [makeBaseline({ id: 'm1', tokPerSec: 4.6 })]; // -0.4 < 0.5 floor
    const reports = detectRegressions(baselines, after);
    expect(reports[0].regressed).toBe(false);
  });

  test('uses floor threshold when it exceeds percentage', () => {
    const baselines = [makeBaseline({ id: 'm1', tokPerSec: 5 })];
    const after = [makeBaseline({ id: 'm1', tokPerSec: 4.4 })]; // -0.6 > 0.5 floor
    const reports = detectRegressions(baselines, after);
    expect(reports[0].regressed).toBe(true);
  });

  test('skips models with null baseline', () => {
    const baselines = [makeBaseline({ id: 'm1', tokPerSec: null })];
    const after = [makeBaseline({ id: 'm1', tokPerSec: 30 })];
    const reports = detectRegressions(baselines, after);
    expect(reports.length).toBe(0);
  });

  test('handles missing model in after results', () => {
    const baselines = [makeBaseline({ id: 'm1' }), makeBaseline({ id: 'm2' })];
    const after = [makeBaseline({ id: 'm1' })]; // m2 missing
    const reports = detectRegressions(baselines, after);
    expect(reports.length).toBe(1);
    expect(reports[0].model.id).toBe('m1');
  });

  test('improvement is not a regression', () => {
    const baselines = [makeBaseline({ id: 'm1', tokPerSec: 36 })];
    const after = [makeBaseline({ id: 'm1', tokPerSec: 42 })];
    const reports = detectRegressions(baselines, after);
    expect(reports[0].regressed).toBe(false);
    expect(reports[0].deltaTps).toBeCloseTo(6, 1);
  });
});

// ── script compiles ─────────────────────────────────────────────────

describe('guided_change.ts', () => {
  test('transpiles without errors', async () => {
    const result = Bun.spawnSync(
      ['bun', 'build', resolve(import.meta.dir, 'guided_change.ts'), '--outdir', '/tmp/gc-test'],
      {
        cwd: resolve(import.meta.dir, '..'),
      },
    );
    expect(result.exitCode).toBe(0);
  });

  test('--help exits cleanly', async () => {
    const proc = Bun.spawn(['bun', resolve(import.meta.dir, 'guided_change.ts'), '--help'], {
      cwd: resolve(import.meta.dir, '..'),
      stdout: 'pipe',
      stderr: 'pipe',
    });
    const exitCode = await proc.exited;
    const stdout = await new Response(proc.stdout).text();
    expect(exitCode).toBe(0);
    expect(stdout).toContain('--prompt');
    expect(stdout).toContain('--agent');
    expect(stdout).toContain('--models');
  });
});
