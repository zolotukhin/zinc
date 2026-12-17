import { expect, test } from 'bun:test';
import { spawnSync } from 'node:child_process';
import policy from '../config/release/targets.json' with { type: 'json' };
import { intelModelIds, intelWorkloads } from './intel_workloads.mjs';
import { RETIRED_BENCHMARK_MODEL_IDS } from './performance_suite.mjs';

test('Intel matrix covers the qualified Intel catalog using the four canonical workloads', () => {
  // Compile the actual data: source formatting and nonliteral IDs must not
  // hide a model. The exporter only serializes constants, without GPU access.
  const exported = spawnSync('./scripts/zig.sh', ['run', 'src/catalog_manifest.zig', '-lc'], {
    cwd: new URL('..', import.meta.url),
    encoding: 'utf8',
    timeout: 120_000,
  });
  expect(exported.status, exported.stderr).toBe(0);
  const entries: { id: string; tested_profiles: string[] }[] = JSON.parse(exported.stdout);
  // Retired benchmark models stay Intel-tested in the catalog but are not benchmarked.
  const catalogIds = entries
    .filter((entry) => entry.tested_profiles.includes('intel-arc'))
    .map((entry) => entry.id)
    .filter((id) => !RETIRED_BENCHMARK_MODEL_IDS.has(id));
  expect(catalogIds.length).toBeGreaterThan(0);
  expect([...intelModelIds].sort()).toEqual(catalogIds.sort());
  // Release-qualified Intel models are a subset of the listed, benchmarked ones.
  const releaseIds = policy.gpu_profiles.find((row) => row.id === 'vulkan-intel-xe2').models;
  expect(releaseIds.filter((id: string) => !intelModelIds.includes(id))).toEqual([]);
  for (const id of intelModelIds) {
    const scenarios = intelWorkloads(id);
    expect(scenarios.map((row) => row.id)).toEqual([
      'core',
      'context-medium',
      'context-long',
      'decode-extended',
    ]);
    for (const row of scenarios) {
      expect(row.body.cache_prompt).toBe(false);
      expect(row.body.top_p).toBe(1);
      expect(row.body.seed).toBe(0);
      expect(row.body.messages.length).toBeGreaterThan(0);
    }
  }
  expect(() => intelWorkloads('unknown')).toThrow();
}, 120_000);

test('Intel timing/memory and GPU-only-baseline failure contracts use CPU fixtures', () => {
  const result = spawnSync(
    'python3',
    ['-m', 'unittest', 'discover', '-s', 'tools', '-p', 'benchmark_intel_test.py'],
    { cwd: new URL('..', import.meta.url), encoding: 'utf8', timeout: 30_000 },
  );
  expect(result.status, result.stdout + result.stderr).toBe(0);
});
