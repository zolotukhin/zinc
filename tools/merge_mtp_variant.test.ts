import { expect, test } from 'bun:test';

import { mergeMtpVariant } from './merge_mtp_variant.mjs';

function metric(median: number) {
  return {
    min: median,
    max: median,
    avg: median,
    median,
    p95: median,
    stddev: 0,
    samples: [median],
  };
}

function siteFixture() {
  return {
    targets: [
      {
        id: 'rdna',
        models: [
          {
            id: 'qwen38-27b-q4k-m',
            scenarios: [
              {
                id: 'core',
                zinc: {
                  name: 'ZINC',
                  decode_tps: metric(55),
                  prefill_tps: metric(260),
                  speculative_decoding: { enabled: true },
                },
                baseline: {
                  name: 'llama.cpp',
                  speculative_decoding: { enabled: false },
                  decode_tps: metric(31),
                  prefill_tps: metric(184),
                },
                comparison: { pct_of_baseline: 177 },
              },
            ],
          },
        ],
      },
    ],
  };
}

function offFixture(overrides: Record<string, unknown> = {}) {
  return {
    targets: [
      {
        id: 'rdna',
        generated_at: '2026-09-19T20:42:00.000Z',
        provenance: { zinc: { version: '03a1d912b793' } },
        models: [
          {
            id: 'qwen38-27b-q4k-m',
            scenarios: [
              {
                id: 'core',
                zinc: {
                  name: 'ZINC',
                  speculative_decoding: { enabled: false },
                  decode_tps: metric(32.8),
                  prefill_tps: metric(249),
                  ...overrides,
                },
              },
            ],
          },
        ],
      },
    ],
  };
}

test('mergeMtpVariant attaches the off run alone, without the published baseline', () => {
  const site = siteFixture();
  const { merged, skipped } = mergeMtpVariant(site, offFixture(), 'rdna');

  expect(merged).toEqual(['qwen38-27b-q4k-m/core']);
  expect(skipped).toEqual([]);

  const variant = site.targets[0].models[0].scenarios[0].variants.mtp_off;
  expect(variant.zinc.decode_tps.median).toBe(32.8);
  expect(variant.provenance.zinc.version).toBe('03a1d912b793');
  expect(variant.measured_at).toBe('2026-09-19T20:42:00.000Z');
  // The published baseline comes from another run.
  expect(Object.keys(variant)).not.toContain('baseline');
  expect(Object.keys(variant)).not.toContain('comparison');

  // The MTP-on row itself is untouched.
  const row: any = site.targets[0].models[0].scenarios[0];
  expect(row.zinc.decode_tps.median).toBe(55);
  expect(row.correctness_review).toBeUndefined();
});

test('mergeMtpVariant keeps a baseline from the same off run', () => {
  const site = siteFixture();
  const off: any = offFixture();
  const baseline = (enabled?: boolean) => ({
    name: 'llama.cpp',
    decode_tps: metric(31),
    prefill_tps: metric(184),
    ...(enabled === undefined ? {} : { speculative_decoding: { enabled } }),
  });
  const variant = () => (site.targets[0].models[0].scenarios[0] as any).variants.mtp_off;
  off.targets[0].models[0].scenarios[0].baseline = baseline(false);
  mergeMtpVariant(site, off, 'rdna');
  expect(Math.round(variant().comparison.pct_of_baseline)).toBe(106);
  // An unrecorded drafting mode gives no ratio.
  off.targets[0].models[0].scenarios[0].baseline = baseline();
  mergeMtpVariant(site, off, 'rdna');
  expect(variant().comparison).toBeNull();
});

test('mergeMtpVariant flags a drafting run whose greedy text differs', () => {
  const site: any = siteFixture();
  const row = site.targets[0].models[0].scenarios[0];
  row.zinc.output_preview = 'The same reply.';
  mergeMtpVariant(site, offFixture({ output_preview: 'The same reply.' }), 'rdna');
  expect(row.correctness_review).toBeUndefined();
  mergeMtpVariant(site, offFixture({ output_preview: 'Another reply.' }), 'rdna');
  expect(row.correctness_review).toEqual({
    tone: 'caution',
    note: 'Drafting changed the greedy output in ZINC.',
  });
});

test('mergeMtpVariant refuses an artifact that still had speculation enabled', () => {
  expect(() =>
    mergeMtpVariant(siteFixture(), offFixture({ speculative_decoding: { enabled: true } }), 'rdna'),
  ).toThrow(/still reports speculative decoding/);
});

test('mergeMtpVariant reports rows that have no published counterpart', () => {
  const site = siteFixture();
  site.targets[0].models[0].id = 'some-other-model';
  const { merged, skipped } = mergeMtpVariant(site, offFixture(), 'rdna');
  expect(merged).toEqual([]);
  expect(skipped).toEqual(['qwen38-27b-q4k-m (no published row)']);
});

test('mergeMtpVariant rejects a target that is not published', () => {
  expect(() => mergeMtpVariant(siteFixture(), offFixture(), 'metal')).toThrow(/no target 'metal'/);
});
