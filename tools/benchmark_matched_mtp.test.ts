import { expect, test } from 'bun:test';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import published from '../site/src/data/zinc-performance.json';
import { rowsFor } from '../site/src/lib/benchmark-view';
import { mergeMatchedReports } from './merge_matched_mtp.mjs';

test('the runner measures ZINC alone by default, and its report merges into the published data', () => {
  const folder = mkdtempSync(path.join(tmpdir(), 'matched-mtp-'));
  try {
    const file = path.join(folder, 'report.json');
    const result = spawnSync(
      'python3',
      ['-m', 'unittest', 'discover', '-s', 'tools', '-p', 'benchmark_matched_mtp_test.py'],
      {
        cwd: new URL('..', import.meta.url),
        encoding: 'utf8',
        timeout: 60_000,
        env: { ...process.env, MATCHED_MTP_REPORT: file },
      },
    );
    expect(result.status, result.stdout + result.stderr).toBe(0);

    const report = JSON.parse(readFileSync(file, 'utf8'));
    const merged = mergeMatchedReports(published, [
      { ...report, harness_source_commit: '7'.repeat(40) },
    ]);
    const target = merged.targets.find((entry) => entry.id === 'rdna-rocm');
    for (const mode of ['off', 'on'] as const) {
      const row = rowsFor(target, 'core', mode).find(
        (entry) => entry.model.id === report.model.id,
      )!;
      expect(row.measured_at).toBe(report.completed_at);
      expect(row.zinc.speculative_decoding.enabled).toBe(mode === 'on');
      expect(row.zinc.decode_tps.samples).toHaveLength(9);
    }
  } finally {
    rmSync(folder, { recursive: true, force: true });
  }
});
