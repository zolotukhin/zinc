import { expect, test } from 'bun:test';
import data from '../data/zinc-performance.json';
import { buildComparison } from '../../../tools/performance_suite.mjs';
import {
  aggregate,
  formatDate,
  hasMtpVariants,
  isLegacyTarget,
  metric,
  overallRatio,
  phaseSeconds,
  promptParity,
  qualityStatus,
  rateRatio,
  rowNotes,
  rowsFor,
  scenarioOrder,
} from './benchmark-view';

test('AMD Vulkan targets are legacy while ROCm, Intel Vulkan and other backends are current', () => {
  const legacy = data.targets.filter((target) => isLegacyTarget(target)).map((target) => target.id);
  expect(legacy.sort()).toEqual(['rdna', 'rdna-rx9070xt']);
  for (const id of ['rdna-rocm', 'rdna-rx9070xt-rocm', 'intel', 'metal', 'cuda'])
    expect(isLegacyTarget({ id, models: [] })).toBe(false);
});

test('the main model leads each benchmark table and the rest follow by label', () => {
  const target = data.targets.find((target) => target.id === 'rdna-rocm')!;
  for (const scenarioId of scenarioOrder) {
    const ids = rowsFor(target, scenarioId, 'off').map((row) => row.model.id);
    expect(ids[0]).toBe('qwen4-35b-a3b-q4k-m');
    const labels = rowsFor(target, scenarioId, 'off')
      .slice(1)
      .map((row) => row.model.label);
    expect(labels).toEqual(
      [...labels].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })),
    );
  }
});

test('MTP off selects the entire measured variant without changing the artifact', () => {
  const target = data.targets.find((target) => target.id === 'rdna-rocm')!;
  const selected = target.models.find((model) => model.scenarios[0].variants?.mtp_off)!;
  const original = selected.scenarios[0];
  const snapshot = JSON.stringify(target);
  const off = rowsFor(target, 'core', 'off').find((row) => row.model.id === selected.id)!;
  const on = rowsFor(target, 'core', 'on').find((row) => row.model.id === selected.id)!;
  expect(off.zinc).toEqual(original.variants!.mtp_off.zinc);
  expect(off.measured_at).toBe(
    original.variants!.mtp_off.measured_at ?? selected.generated_at ?? target.generated_at,
  );
  expect(off.provenance.zinc).toEqual(
    original.variants!.mtp_off.provenance?.zinc ??
      original.variants!.mtp_off.provenance ??
      on.provenance.zinc,
  );
  expect(off.baseline).toEqual(original.variants!.mtp_off.baseline ?? on.baseline);
  expect(metric(off.zinc.decode_tps)).toBe(metric(original.variants!.mtp_off.zinc.decode_tps));
  expect(metric(on.zinc.decode_tps)).toBe(metric(original.zinc.decode_tps));
  expect(off.zinc.speculative_decoding.enabled).toBe(false);
  expect(on.zinc.speculative_decoding.enabled).toBe(true);
  expect(JSON.stringify(target)).toBe(snapshot);
});

test('displayed phase times agree with the harness across every published target and MTP mode', () => {
  let compared = 0;
  for (const target of data.targets) {
    for (const mode of hasMtpVariants(target) ? (['off', 'on'] as const) : (['off'] as const)) {
      for (const scenarioId of scenarioOrder) {
        for (const row of rowsFor(target, scenarioId, mode)) {
          const reference = buildComparison(row.zinc, row.baseline, {
            expectedGeneratedTokens: row.max_tokens,
          });
          if (reference?.zinc_overall_seconds != null) {
            expect(phaseSeconds(row.zinc)).toBeCloseTo(reference.zinc_overall_seconds, 10);
          }
          const ratio = overallRatio(row);
          if (ratio != null) {
            expect(ratio).toBeCloseTo(reference.overall_pct_of_baseline / 100, 10);
            expect(promptParity(row)).toBe(true);
            compared++;
          }
        }
      }
    }
  }
  expect(compared).toBeGreaterThan(50);
});

// The R9700's December 12 refresh measured Qwen4 with each engine's MTP head
// drafting and with drafting off. Drafting left ZINC's greedy text unchanged
// and changed llama.cpp's on every prompt, so the drafting-on rows carry a
// caution and no ratio (their top-level `comparison` is null, as for the
// flagged Inkling rows below); the drafting-off rows compare. Repeated greedy
// requests draft and accept the same tokens, so acceptance samples agree.
test('Qwen4 ROCm drafting-on rows give no ratio and its drafting-off rows compare', () => {
  const target = data.targets.find(({ id }) => id === 'rdna-rocm')!;
  for (const scenarioId of scenarioOrder) {
    const pick = (mode: 'on' | 'off') =>
      rowsFor(target, scenarioId, mode).find(({ model }) => model.id === 'qwen4-35b-a3b-q4k-m')!;
    const on = pick('on');
    expect(on.zinc.speculative_decoding.enabled).toBe(true);
    expect(on.baseline.speculative_decoding.enabled).toBe(true);
    expect(qualityStatus(on).tone).toBe('caution');
    expect(on.comparison).toBeNull();
    expect(rateRatio(on, 'decode_tps')).toBeNull();
    expect(rateRatio(on, 'prefill_tps')).toBeNull();
    expect(overallRatio(on)).toBeNull();
    expect(new Set(on.zinc.speculative_decoding.acceptance_pct.samples).size).toBe(1);
    const off = pick('off');
    expect(off.zinc.speculative_decoding.enabled).toBe(false);
    expect(off.baseline.speculative_decoding?.enabled ?? false).toBe(false);
    expect(off.zinc.prefill_timing_scope ?? 'target-prefill').toBe('target-prefill');
    expect(off.baseline.prefill_timing_scope ?? 'target-prefill').toBe('target-prefill');
    expect(rateRatio(off, 'decode_tps')).toBeGreaterThan(1.5);
    expect(rateRatio(off, 'prefill_tps')).toBeGreaterThan(2);
  }
});

// At llama.cpp 2ce91a90 (the R9700's December 12 refresh) DSpark changed the
// greedy output on all four prompts; the RX 9070 XT rows predate it.
const inklingPassing: Record<string, string[]> = {
  'rdna-rocm': [],
  'rdna-rx9070xt-rocm': ['context-long'],
};

test('the Inkling ROCm scope correction only qualifies workloads with passing output controls', () => {
  for (const target of data.targets.filter(({ id }) => id in inklingPassing)) {
    for (const scenarioId of scenarioOrder) {
      const row = rowsFor(target, scenarioId, 'on').find(
        ({ model }) => model.id === 'inkling-2-mini-q4-0',
      )!;
      expect(row.zinc.prefill_timing_scope).toBe('target-and-draft-prefill');
      expect(row.baseline.prefill_timing_scope).toBe(row.zinc.prefill_timing_scope);
      expect(rowNotes(row).some(({ text }) => text.includes('timers cover different'))).toBe(false);
      if (inklingPassing[target.id].includes(scenarioId)) {
        expect(rateRatio(row, 'prefill_tps')).toBeGreaterThan(0);
        expect(overallRatio(row)).toBeGreaterThan(0);
        expect(row.comparison.overall_comparable).toBe(true);
      } else {
        expect(qualityStatus(row).tone).toBe('caution');
        expect(rateRatio(row, 'prefill_tps')).toBeNull();
        expect(overallRatio(row)).toBeNull();
        expect(row.comparison).toBeNull();
      }
    }
  }
});

const engine = (decode: number, generated = 10) => ({
  speculative_decoding: { enabled: false },
  prompt_tokens: 10,
  prefill_tokens: 10,
  generated_tokens: generated,
  prefill_tps: { median: 10 },
  decode_tps: { median: decode },
});
const row = (zinc = engine(10), baseline = engine(20)) => ({ zinc, baseline, max_tokens: 10 });

test('overall summary compares summed times, not the average of speed ratios', () => {
  const rows = [row(engine(10), engine(20)), row(engine(20), engine(10))];
  expect(aggregate(rows).overall).toBe(1);
  expect(overallRatio(rows[0])).toBe(0.75);
  expect(overallRatio(rows[1])).toBeCloseTo(4 / 3);
});

test('missing data, early stops, mismatched prompts, and flagged output cannot win the overall comparison', () => {
  const missing = row();
  delete (missing.zinc as any).decode_tps;
  const mismatch = row();
  mismatch.zinc.prompt_tokens = 15;
  const flagged = { ...row(), output_quality: { tone: 'caution', note: 'Repeated output.' } };
  const rows = [missing, mismatch, row(engine(10, 4)), flagged];
  for (const item of rows) expect(overallRatio(item)).toBeNull();
  expect(aggregate(rows).overall).toBeNull();
  expect(aggregate(rows).comparable).toBe(0);
  expect(metric({ median: NaN })).toBeNull();
  expect(metric({ median: Infinity })).toBeNull();
  expect(phaseSeconds({})).toBeNull();
});

test('a later correctness finding excludes every variant while preserving recorded rates', () => {
  const reviewed = {
    ...row(engine(1000)),
    model: { correctness_review: { tone: 'caution', note: 'Known incorrect prefill.' } },
    output_quality: { tone: 'positive', note: 'Fluent preview.' },
  };
  expect(qualityStatus(reviewed).tone).toBe('caution');
  expect(metric(reviewed.zinc.decode_tps)).toBe(1000);
  expect(overallRatio(reviewed)).toBeNull();
  expect(rateRatio(reviewed, 'prefill_tps')).toBeNull();
  expect(rateRatio(reviewed, 'decode_tps')).toBeNull();
  expect(aggregate([reviewed, row()])).toMatchObject({ completed: 1, comparable: 1, decode: 10 });

  const before = JSON.stringify(data);
  let reviewedModels = 0;
  for (const target of data.targets) {
    for (const model of target.models) {
      if (!(model as any).correctness_review) continue;
      reviewedModels++;
      for (const mode of ['off', 'on'] as const) {
        for (const scenario of scenarioOrder) {
          const selected = rowsFor(target, scenario, mode).find((r) => r.model.id === model.id);
          if (!selected) continue;
          expect(qualityStatus(selected).tone).toBe('caution');
          expect(qualityStatus(selected).source_url).toMatch(/^\/zinc\/docs\//);
          expect(overallRatio(selected)).toBeNull();
          expect(aggregate([selected]).completed).toBe(0);
        }
      }
    }
  }
  // Only validated replacement measurements can retire a historical caution.
  expect(reviewedModels).toBe(data.correctness_review.affected_model_rows);
  expect(data.correctness_review.initial_affected_model_rows).toBeGreaterThan(0);
  expect(JSON.stringify(data)).toBe(before);
});

test('a model review excludes both MTP variants even when published revalidations are complete', () => {
  const model = {
    id: 'reviewed',
    label: 'Reviewed model',
    scenarios: [
      {
        ...row(
          {
            ...engine(1000),
            speculative_decoding: { enabled: true },
            prefill_timing_scope: 'target-and-draft-prefill',
          },
          {
            ...engine(500),
            speculative_decoding: { enabled: true },
            prefill_timing_scope: 'target-and-draft-prefill',
          },
        ),
        id: 'core',
        variants: { mtp_off: row(engine(2000), engine(1000)) },
      },
    ],
  };
  const flagged = {
    ...model,
    correctness_review: { tone: 'caution', note: 'Failed reference continuation.' },
  };
  for (const mode of ['off', 'on'] as const) {
    expect(overallRatio(rowsFor({ models: [model] }, 'core', mode)[0])).not.toBeNull();
    const selected = rowsFor({ models: [flagged] }, 'core', mode)[0];
    expect(qualityStatus(selected).tone).toBe('caution');
    expect(overallRatio(selected)).toBeNull();
    expect(aggregate([selected]).comparable).toBe(0);
  }
});

test('unavailable measurements retain their correctness note and investigation link', () => {
  const reviewed = {
    ...row(),
    zinc: {
      speculative_decoding: { enabled: false },
      unavailable_reason: 'Earlier run could not finish.',
    },
    model: {
      correctness_review: {
        tone: 'caution',
        note: 'Known incorrect prefill.',
        source_url: '/zinc/docs/vulkan-gemma-sliding-window/',
      },
    },
  };
  expect(rowNotes(reviewed)).toHaveLength(2);
  expect(rowNotes(reviewed)[0].text).toContain('unavailable');
  expect(rowNotes(reviewed)[1]).toEqual({
    text: 'Known incorrect prefill. The chart retains the recorded rates. This run is excluded from speed comparisons.',
    href: '/zinc/docs/vulkan-gemma-sliding-window/',
  });
  // A positive model review must not suppress a separately flagged output.
  expect(
    qualityStatus({
      ...row(),
      model: { correctness_review: { tone: 'positive' } },
      output_quality: { tone: 'caution', note: 'Repetitive output.' },
    }).tone,
  ).toBe('caution');
});

test('the dashboard covers every current RX 9070 XT and Intel Arc model and workload', () => {
  const radeonModels = [
    'inkling-2-mini-q4-0',
    'muse-glimmer-30b-q4k-m',
    'qwen35-9b-q4k-m',
    'qwen38-27b-q4k-m',
  ];
  const intelModels = ['qwen3-0.6b-q8-0', 'qwen35-9b-q4k-m', 'qwen38-27b-q4k-m'];
  expect(
    data.targets.flatMap((target) => target.models).some((model) => model.id.startsWith('gemma')),
  ).toBe(false);
  for (const [id, gpu, expected] of [
    ['rdna-rx9070xt-rocm', 'RX 9070 XT', radeonModels],
    ['rdna-rx9070xt', 'RX 9070 XT', [...radeonModels, 'qwen3-0.6b-q8-0']],
    ['intel', 'Intel Arc Pro B70', intelModels],
  ] as const) {
    const target = data.targets.find((entry) => entry.id === id)!;
    expect(target.machine.gpu).toContain(gpu);
    for (const workload of scenarioOrder) {
      const rows = rowsFor(target, workload, 'off');
      expect(rows.map((row) => row.model.id).sort()).toEqual([...expected].sort());
      for (const row of rows) {
        expect(rowNotes(row)).toEqual([]);
        expect(overallRatio(row)).toBeGreaterThan(0);
        for (const engine of [row.zinc, row.baseline]) {
          expect(engine?.speculative_decoding?.enabled).toBe(false);
          expect(engine?.prefill_tps?.samples).toHaveLength(3);
          expect(engine?.decode_tps?.samples).toHaveLength(3);
        }
      }
    }
  }
  for (const id of ['rdna', 'rdna-rocm']) {
    const target = data.targets.find((entry) => entry.id === id)!;
    expect(target.machine.gpu).toContain('Radeon AI PRO R9700');
    for (const workload of scenarioOrder) {
      expect(rowsFor(target, workload, 'off').some((row) => row.model.id === radeonModels[0])).toBe(
        true,
      );
    }
  }
});

test('the drafting-on view includes only recorded speculative runs', () => {
  const offOnly = { id: 'off', label: 'Off', scenarios: [{ ...row(), id: 'core' }] };
  const paired = {
    id: 'paired',
    label: 'Paired',
    scenarios: [
      {
        ...row(),
        id: 'core',
        zinc: { ...engine(10), speculative_decoding: { enabled: true } },
        baseline: { ...engine(20), speculative_decoding: { enabled: true } },
        variants: { mtp_off: row() },
      },
    ],
  };
  const target = { models: [offOnly, paired] };
  expect(rowsFor(target, 'core', 'on').map((item) => item.model.id)).toEqual(['paired']);
  expect(rowsFor(target, 'core', 'off').map((item) => item.model.id)).toEqual(['off', 'paired']);
});

test('MTP off never silently displays an unpaired speculative measurement', () => {
  const target = {
    models: [
      {
        label: 'Unpaired',
        scenarios: [
          {
            ...row(),
            id: 'core',
            zinc: { ...engine(100), speculative_decoding: { enabled: true } },
          },
        ],
      },
    ],
  };
  expect(hasMtpVariants(target)).toBe(false);
  const off = rowsFor(target, 'core', 'off')[0];
  expect(metric(off.zinc.decode_tps)).toBeNull();
  expect(off.zinc.unavailable_reason).toContain('MTP off');
  expect(metric(rowsFor(target, 'core', 'on')[0].zinc.decode_tps)).toBe(100);
});

test('each MTP mode uses its own output quality and preserves baseline provenance', () => {
  const target = {
    provenance: { llama_cpp: { commit: 'baseline' } },
    models: [
      {
        label: 'Variant',
        provenance: { zinc: { commit: 'zinc' } },
        scenarios: [
          {
            ...row(),
            id: 'core',
            zinc: { ...engine(100), speculative_decoding: { enabled: true } },
            output_quality: { tone: 'caution', note: 'Flagged original run.' },
            variants: { mtp_off: { zinc: { ...engine(10), output_preview: 'A useful answer.' } } },
          },
        ],
      },
    ],
  };
  const off = rowsFor(target, 'core', 'off')[0];
  expect(qualityStatus(off).tone).toBe('positive');
  expect(overallRatio(off)).not.toBeNull();
  expect(off.provenance.llama_cpp.commit).toBe('baseline');
  expect(qualityStatus(rowsFor(target, 'core', 'on')[0]).tone).toBe('caution');
  off.zinc = { ...off.zinc, output_preview: 'Repeat this. '.repeat(20) };
  expect(qualityStatus(off).tone).toBe('caution');
  expect(overallRatio(off)).toBeNull();
});

test('dates use a fixed UTC calendar regardless of the build machine timezone', () => {
  expect(formatDate('2026-09-25T00:05:00Z')).toBe('Sep 25, 2026');
  expect(formatDate('invalid')).toBe('Not recorded');
});

test('historical flat model records normalize to a usable core workload', () => {
  const target = { models: [{ id: 'legacy', label: 'Legacy model', ...row() }] };
  const legacy = rowsFor(target, 'core', 'off');
  expect(legacy).toHaveLength(1);
  expect(legacy[0].id).toBe('core');
  expect(metric(legacy[0].zinc.decode_tps)).toBe(10);
  expect(overallRatio(legacy[0])).toBe(0.75);
});

test('MTP mismatch and missing telemetry hide ratios without altering raw rates', () => {
  const on = { ...engine(200), speculative_decoding: { enabled: true } };
  for (const baseline of [engine(10), { ...engine(10), speculative_decoding: undefined }]) {
    const value = row(on, baseline);
    expect(overallRatio(value)).toBeNull();
    expect(rateRatio(value, 'decode_tps')).toBeNull();
    expect(aggregate([value]).comparable).toBe(0);
    expect(metric(value.zinc.decode_tps)).toBe(200);
    expect(metric(value.baseline.decode_tps)).toBe(10);
    expect(
      rowNotes(value)
        .map((note) => note.text)
        .join(' '),
    ).toContain('Excluded from comparisons');
  }
});
