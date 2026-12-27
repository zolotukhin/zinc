import { expect, test } from 'bun:test';
import data from '../data/zinc-performance.json';
import {
  aggregate,
  barWidth,
  draftingLabel,
  formatDate,
  formatDuration,
  hasDraftingRuns,
  hasZincNote,
  isLegacyTarget,
  metric,
  namesOtherEngine,
  pairAverages,
  pairNotes,
  pairsFor,
  phaseSeconds,
  phaseWork,
  protocolLabel,
  qualityStatus,
  recordedNotes,
  rowNotes,
  rowsFor,
  sampleRange,
  scenarioOrder,
  speedup,
  tokenSpan,
  zincNote,
} from './benchmark-view';

const target = (id: string) => data.targets.find((entry) => entry.id === id)!;
const pick = (id: string, scenario: string, mode: 'on' | 'off', model: string) =>
  rowsFor(target(id), scenario, mode).find((row) => row.model.id === model)!;

test('AMD Vulkan targets are legacy while ROCm, Intel Vulkan and other backends are current', () => {
  const legacy = data.targets.filter((entry) => isLegacyTarget(entry)).map((entry) => entry.id);
  expect(legacy.sort()).toEqual(['rdna', 'rdna-rx9070xt']);
  for (const id of ['rdna-rocm', 'rdna-rx9070xt-rocm', 'intel', 'metal', 'cuda'])
    expect(isLegacyTarget({ id, models: [] })).toBe(false);
});

test('the main model leads each benchmark table and the rest follow by label', () => {
  for (const scenarioId of scenarioOrder) {
    const rows = rowsFor(target('rdna-rocm'), scenarioId, 'off');
    expect(rows[0].model.id).toBe('qwen4-35b-a3b-q4k-m');
    const labels = rows.slice(1).map((row) => row.model.label);
    expect(labels).toEqual(
      [...labels].sort((a, b) => a.localeCompare(b, undefined, { numeric: true })),
    );
  }
});

test('drafting off selects the entire measured variant without changing the artifact', () => {
  const recorded = target('rdna-rocm');
  const selected = recorded.models.find((model) => model.scenarios[0].variants?.mtp_off)!;
  const original = selected.scenarios[0];
  const snapshot = JSON.stringify(recorded);
  const off = pick('rdna-rocm', 'core', 'off', selected.id);
  const on = pick('rdna-rocm', 'core', 'on', selected.id);
  expect(off.zinc).toEqual(original.variants!.mtp_off.zinc);
  expect(on.zinc).toEqual(original.zinc);
  const source = [original.variants!.mtp_off, original, selected].find((entry) => entry.provenance);
  expect(off.measured_at).toBe(selected.generated_at ?? recorded.generated_at);
  expect(off.provenance.zinc).toEqual((source ?? recorded).provenance.zinc);
  expect(off.zinc.speculative_decoding.enabled).toBe(false);
  expect(on.zinc.speculative_decoding.enabled).toBe(true);
  expect(JSON.stringify(recorded)).toBe(snapshot);
});

test("every published row is ZINC's run with its machine, commit, date and prompt size", () => {
  let rows = 0;
  let recordedRuns = 0;
  for (const entry of data.targets) {
    expect(entry.machine.gpu).toBeTruthy();
    for (const scenario of entry.models.flatMap((model) => model.scenarios))
      recordedRuns += scenario.variants?.mtp_off ? 2 : 1;
    for (const mode of hasDraftingRuns(entry) ? (['off', 'on'] as const) : (['off'] as const)) {
      for (const scenarioId of scenarioOrder) {
        for (const row of rowsFor(entry, scenarioId, mode)) {
          if (row.zinc.unavailable_reason) continue;
          expect(Object.keys(row).sort()).toEqual([
            'correctness_review',
            'id',
            'max_tokens',
            'measured_at',
            'model',
            'output_quality',
            'prompt',
            'prompt_mode',
            'provenance',
            'zinc',
          ]);
          expect(row.zinc.name).toBe('ZINC');
          expect(Object.keys(row.provenance).sort()).toEqual(['harness', 'zinc']);
          expect(row.provenance.zinc.commit).toMatch(/^[0-9a-f]{40}$/);
          expect(Date.parse(row.measured_at)).toBeGreaterThan(0);
          expect(row.zinc.prompt_tokens).toBeGreaterThan(0);
          expect(row.zinc.generated_tokens).toBeGreaterThan(0);
          expect(row.zinc.generated_tokens).toBeLessThanOrEqual(row.max_tokens);
          // The displayed time follows from the two rates and tracks the
          // recorded phase timers of the same runs.
          const recorded = (metric(row.zinc.prefill_ms)! + metric(row.zinc.decode_ms)!) / 1000;
          expect(Math.abs(phaseSeconds(row.zinc)! / recorded - 1)).toBeLessThan(0.01);
          rows++;
        }
      }
    }
  }
  expect(rows).toBe(recordedRuns);
  expect(rows).toBeGreaterThan(0);
});

const engine = (decode: number, generated = 10) => ({
  speculative_decoding: { enabled: false } as Record<string, any>,
  prompt_tokens: 10,
  prefill_tokens: 10,
  generated_tokens: generated,
  prefill_tps: { median: 10 },
  decode_tps: { median: decode },
});
const drafting = (decode: number) => ({
  ...engine(decode),
  speculative_decoding: { enabled: true },
});
const row = (zinc = engine(10)) => ({ zinc, max_tokens: 10 });

test("a finding about another server's output leaves ZINC's row and average alone", () => {
  const otherOnly = 'Drafting changed the greedy output in llama.cpp.';
  for (const review of [
    { model: { correctness_review: { tone: 'caution', note: otherOnly } } },
    { correctness_review: { tone: 'caution', note: otherOnly } },
    { output_quality: { tone: 'caution', note: otherOnly } },
  ]) {
    const reviewed = { ...row(), ...review };
    expect(qualityStatus(reviewed).tone).not.toBe('caution');
    expect(rowNotes(reviewed)).toEqual([]);
    expect(aggregate([reviewed]).completed).toBe(1);
  }
  for (const note of [
    'Drafting changed the greedy output in ZINC.',
    'Drafting changed the greedy output in both ZINC and llama.cpp.',
    'Both engines repeated a sentence; llama.cpp stopped early.',
    'The reply repeats itself.',
    undefined,
  ]) {
    const reviewed = { ...row(), correctness_review: { tone: 'caution', note } };
    expect(qualityStatus(reviewed).tone).toBe('caution');
    expect(aggregate([reviewed])).toMatchObject({ completed: 0, total: 1, decode: null });
  }
});

test('published reviews flag only the rows where ZINC changed its own output', () => {
  const flagged: string[] = [];
  for (const entry of data.targets)
    for (const mode of hasDraftingRuns(entry) ? (['off', 'on'] as const) : (['off'] as const))
      for (const scenarioId of scenarioOrder)
        for (const item of rowsFor(entry, scenarioId, mode)) {
          const notes = rowNotes(item);
          if (!notes.length || item.zinc.unavailable_reason) continue;
          expect(notes[0].text).toContain('ZINC');
          expect(notes[0].text).toContain('left out of the averages');
          flagged.push(`${entry.id}/${item.model.id}/${scenarioId}/${mode}`);
        }
  // ROCm rows are measured again for each release. The others keep these.
  expect(flagged.filter((id) => !id.includes('rocm/')).sort()).toEqual([
    'metal/qwen38-27b-q4k-m/context-long/off',
    'metal/qwen38-27b-q4k-m/context-medium/off',
    'metal/qwen38-27b-q4k-m/core/off',
    'metal/qwen38-27b-q4k-m/decode-extended/off',
  ]);
});

test('every published drafting run names its method and acceptance beside the plain run', () => {
  let drafted = 0;
  for (const entry of data.targets)
    for (const scenarioId of scenarioOrder)
      for (const on of rowsFor(entry, scenarioId, 'on')) {
        drafted++;
        expect(draftingLabel(on.zinc)).toMatch(/^Drafting on · (MTP|DSpark|block drafter)$/);
        const acceptance = metric(on.zinc.speculative_decoding.acceptance_pct)!;
        expect(acceptance).toBeGreaterThan(0);
        expect(acceptance).toBeLessThanOrEqual(100);
        const off = pick(entry.id, scenarioId, 'off', on.model.id);
        if (off.zinc.unavailable_reason) continue;
        expect(draftingLabel(off.zinc)).toBe('Drafting off');
        expect(off.zinc.prefill_timing_scope ?? 'target-prefill').toBe('target-prefill');
      }
  expect(drafted).toBeGreaterThan(0);
  expect(
    ['nextn', 'dspark', 'dflash'].map((method) =>
      draftingLabel({ speculative_decoding: { enabled: true, method } }),
    ),
  ).toEqual(['Drafting on · MTP', 'Drafting on · DSpark', 'Drafting on · block drafter']);
});

test('missing data and flagged output stay out of the averages', () => {
  const missing = row();
  delete (missing.zinc as any).decode_tps;
  const flagged = { ...row(engine(1000)), output_quality: { tone: 'caution', note: 'Repeated.' } };
  expect(aggregate([missing, flagged, row(engine(20)), row(engine(40))])).toEqual({
    prefill: 10,
    decode: 30,
    completed: 2,
    total: 4,
  });
  expect(aggregate([missing])).toEqual({ prefill: null, decode: null, completed: 0, total: 1 });
  expect(metric({ median: NaN })).toBeNull();
  expect(metric({ median: Infinity })).toBeNull();
  expect(phaseSeconds({})).toBeNull();
});

test('phase times, durations, token spans and bars come from the recorded medians', () => {
  const run = { ...engine(20, 40), prompt_tokens: 30, prefill_tokens: 25 };
  expect(phaseWork(run, 'prefill_tps')).toEqual({ tokens: 25, seconds: 2.5 });
  expect(phaseWork(run, 'decode_tps')).toEqual({ tokens: 40, seconds: 2 });
  expect(phaseSeconds(run)).toBe(4.5);
  expect(phaseSeconds({ ...run, prefill_tokens: 0 })).toBe(2);
  expect(phaseSeconds({ ...run, prefill_tps: undefined })).toBeNull();
  expect(phaseWork({ ...run, decode_tps: { median: 0 } }, 'decode_tps')).toBeNull();
  expect([0.0349, 0.9994, 0.9996, 2.861, null].map((seconds) => formatDuration(seconds))).toEqual([
    '35 ms',
    '999 ms',
    '1.00 s',
    '2.86 s',
    '—',
  ]);
  expect(tokenSpan([row(run), row()], 'prompt_tokens')).toBe('10–30');
  expect(tokenSpan([row(), row()], 'prompt_tokens')).toBe('10');
  expect(tokenSpan([{ zinc: { unavailable_reason: 'Not run.' } }], 'prompt_tokens')).toBeNull();
  expect(sampleRange({ min: 136.94, median: 137.33, max: 137.46 })).toBe('136.9–137.5');
  expect(sampleRange({ median: 137.33 })).toBe('Not recorded');
  expect(barWidth(5, 20)).toBe(25);
  expect(barWidth(null, 20)).toBe(0);
  expect(barWidth(5, 0)).toBe(0);
});

test('a later correctness finding flags every drafting mode while preserving recorded rates', () => {
  const model = {
    id: 'reviewed',
    label: 'Reviewed model',
    correctness_review: { tone: 'caution', note: 'Known incorrect prefill.' },
    scenarios: [
      {
        id: 'core',
        ...row(drafting(1000)),
        output_quality: { tone: 'positive', note: 'Fluent preview.' },
        variants: { mtp_off: row(engine(500)) },
      },
    ],
  };
  for (const [mode, rate] of [
    ['on', 1000],
    ['off', 500],
  ] as const) {
    const [selected] = rowsFor({ models: [model] }, 'core', mode);
    expect(qualityStatus(selected).tone).toBe('caution');
    expect(metric(selected.zinc.decode_tps)).toBe(rate);
    expect(aggregate([selected]).completed).toBe(0);
    const clean = { ...model, correctness_review: { tone: 'positive' } };
    expect(aggregate(rowsFor({ models: [clean] }, 'core', mode)).completed).toBe(1);
  }

  const before = JSON.stringify(data);
  let reviewedModels = 0;
  for (const entry of data.targets) {
    for (const published of entry.models) {
      if (!(published as any).correctness_review) continue;
      reviewedModels++;
      for (const mode of ['off', 'on'] as const) {
        for (const scenario of scenarioOrder) {
          const selected = rowsFor(entry, scenario, mode).find((r) => r.model.id === published.id);
          if (!selected) continue;
          expect(qualityStatus(selected).tone).toBe('caution');
          expect(qualityStatus(selected).source_url).toMatch(/^\/zinc\/docs\//);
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

test('unavailable measurements retain their correctness note and investigation link', () => {
  const reviewed = {
    zinc: { unavailable_reason: 'Earlier run could not finish.' },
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
    text: 'Known incorrect prefill. The recorded rates are shown and left out of the averages.',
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
  const radeonModels = ['inkling-2-mini-q4-0', 'muse-glimmer-30b-q4k-m', 'qwen38-27b-q4k-m'];
  const intelModels = ['qwen38-27b-q4k-m'];
  expect(
    data.targets.flatMap((entry) => entry.models).some((model) => model.id.startsWith('gemma')),
  ).toBe(false);
  for (const [id, gpu, expected] of [
    ['rdna-rx9070xt-rocm', 'RX 9070 XT', [...radeonModels, 'qwen4-35b-a3b-q4k-m']],
    ['rdna-rx9070xt', 'RX 9070 XT', radeonModels],
    ['intel', 'Intel Arc Pro B70', intelModels],
  ] as const) {
    expect(target(id).machine.gpu).toContain(gpu);
    for (const workload of scenarioOrder) {
      const rows = rowsFor(target(id), workload, 'off');
      expect(rows.map((item) => item.model.id)).toEqual(expect.arrayContaining([...expected]));
      for (const item of rows.filter((item) => !item.zinc.unavailable_reason)) {
        expect(phaseSeconds(item.zinc)).toBeGreaterThan(0);
        expect(item.zinc.speculative_decoding.enabled).toBe(false);
        expect(item.zinc.prefill_tps.samples.length).toBeGreaterThanOrEqual(3);
        expect(item.zinc.decode_tps.samples.length).toBeGreaterThanOrEqual(3);
      }
    }
  }
  for (const id of ['rdna', 'rdna-rocm']) {
    expect(target(id).machine.gpu).toContain('Radeon AI PRO R9700');
    for (const workload of scenarioOrder)
      expect(pick(id, workload, 'off', radeonModels[0])).toBeDefined();
  }
});

test('rows need no second engine and take models with one drafting mode or both', () => {
  const model = (id: string, scenario: any) => ({
    id,
    label: id,
    scenarios: [{ id: 'core', ...scenario }],
  });
  const offOnly = model('off', { ...row(), baseline: drafting(20) });
  const paired = model('paired', { ...row(drafting(30)), variants: { mtp_off: row() } });
  const onOnly = model('on', row(drafting(40)));
  const recorded = { models: [offOnly, paired, onOnly] };
  const rates = (mode: 'on' | 'off') =>
    rowsFor(recorded, 'core', mode).map((item) => [item.model.id, metric(item.zinc.decode_tps)]);
  expect(rates('off')).toEqual([
    ['off', 10],
    ['on', null],
    ['paired', 10],
  ]);
  expect(rates('on')).toEqual([
    ['on', 40],
    ['paired', 30],
  ]);
  expect(aggregate(rowsFor(recorded, 'core', 'off'))).toMatchObject({ completed: 2, total: 3 });
  expect(hasDraftingRuns({ models: [onOnly] })).toBe(true);
  expect(hasDraftingRuns({ models: [offOnly] })).toBe(false);
});

test('drafting off never silently displays an unpaired speculative measurement', () => {
  const recorded = {
    models: [
      {
        label: 'Unpaired',
        scenarios: [
          {
            ...row(drafting(100)),
            id: 'core',
            correctness_review: { tone: 'caution', note: 'Drafting changed the output.' },
          },
        ],
      },
    ],
  };
  const [off] = rowsFor(recorded, 'core', 'off');
  expect(metric(off.zinc.decode_tps)).toBeNull();
  // The review belongs to the drafting-on run.
  expect(qualityStatus(off).tone).not.toBe('caution');
  const [on] = rowsFor(recorded, 'core', 'on');
  expect(metric(on.zinc.decode_tps)).toBe(100);
  expect(qualityStatus(on).tone).toBe('caution');
  // Side by side, the model has the one run that was measured.
  const [pair] = pairsFor(recorded, 'core');
  expect(pair.runs.map(({ mode, row }) => [mode, metric(row.zinc.decode_tps)])).toEqual([
    ['on', 100],
  ]);
  expect(speedup(pair, 'decode_tps')).toBeNull();
});

test('a model shows its runs with drafting off and on side by side', () => {
  const model = (id: string, scenario: any) => ({
    id,
    label: id,
    scenarios: [{ id: 'core', ...scenario }],
  });
  const paired = (id: string, off: number, on: number) =>
    model(id, { ...row(drafting(on)), variants: { mtp_off: row(engine(off)) } });
  const recorded = {
    models: [
      paired('a', 10, 25),
      paired('b', 30, 35),
      model('c', row(engine(1000))),
      model('d', row(drafting(2000))),
    ],
  };
  const pairs = pairsFor(recorded, 'core');
  const rates = (list: typeof pairs) =>
    list.map((pair) => pair.runs.map(({ mode, row }) => [mode, metric(row.zinc.decode_tps)]));
  expect(rates(pairs)).toEqual([
    [
      ['off', 10],
      ['on', 25],
    ],
    [
      ['off', 30],
      ['on', 35],
    ],
    [['off', 1000]],
    [['on', 2000]],
  ]);
  expect(pairs.map((pair) => speedup(pair, 'decode_tps'))).toEqual([2.5, 35 / 30, null, null]);
  // Both averages are of the two models that have both runs.
  expect(pairAverages(pairs)).toMatchObject({
    off: { decode: 20 },
    on: { decode: 30 },
    both: true,
    models: 2,
    total: 4,
  });
  // Without such a model, they are of the runs there are.
  expect(pairAverages(pairs.slice(2, 3))).toMatchObject({
    off: { decode: 1000 },
    on: { decode: null },
    both: false,
    models: 1,
    total: 1,
  });
});

test('a flagged run takes its model out of the averages and names its drafting mode', () => {
  const flagged = { tone: 'caution', note: 'Repeated a sentence.' };
  const scenario = (on: any, off: any) => ({
    models: [
      {
        id: 'm',
        label: 'm',
        scenarios: [
          { id: 'core', ...row(drafting(30)), ...on, variants: { mtp_off: { ...row(), ...off } } },
        ],
      },
    ],
  });
  const [one] = pairsFor(scenario({ output_quality: flagged }, {}), 'core');
  expect(speedup(one, 'decode_tps')).toBeNull();
  expect(pairNotes(one)).toEqual([
    {
      text: 'Drafting on: Repeated a sentence. The recorded rates are shown and left out of the averages.',
      href: undefined,
    },
  ]);
  // A finding about both runs is said once.
  const [all] = pairsFor(
    scenario({ output_quality: flagged }, { output_quality: flagged }),
    'core',
  );
  expect(pairNotes(all).map((note) => note.text)).toEqual([
    'Repeated a sentence. The recorded rates are shown and left out of the averages.',
  ]);
  expect(pairAverages([one])).toMatchObject({ off: { decode: 10 }, both: false, models: 1 });
  expect(pairAverages([all])).toMatchObject({ off: { decode: null }, models: 0, total: 1 });
});

test('every published drafting run stands beside its plain one on ROCm', () => {
  for (const scenarioId of scenarioOrder) {
    const pairs = pairsFor(target('rdna-rocm'), scenarioId);
    expect(pairs.length).toBe(target('rdna-rocm').models.length);
    for (const pair of pairs) {
      expect(pair.runs.map((run) => run.mode)).toEqual(['off', 'on']);
      expect(pair.runs[0].row.prompt).toBe(pair.runs[1].row.prompt);
      expect(speedup(pair, 'decode_tps')).toBeGreaterThan(1);
    }
    expect(pairAverages(pairs)).toMatchObject({ both: true, models: pairs.length });
  }
});

test('each drafting mode uses its own output quality, date and source', () => {
  const scenario = {
    ...row(drafting(100)),
    id: 'core',
    output_quality: { tone: 'caution', note: 'Flagged original run.' },
    variants: { mtp_off: { zinc: { ...engine(10), output_preview: 'A useful answer.' } } } as any,
  };
  const recorded = {
    generated_at: '2026-01-01T00:00:00Z',
    provenance: { zinc: { commit: 'target' }, harness: { commit: 'target-harness' } } as any,
    models: [
      {
        label: 'Variant',
        generated_at: '2026-01-02T00:00:00Z',
        provenance: { zinc: { commit: 'model' } },
        scenarios: [scenario] as any[],
      },
    ],
  };
  const [off] = rowsFor(recorded, 'core', 'off');
  expect(qualityStatus(off).tone).toBe('positive');
  expect(off.measured_at).toBe('2026-01-02T00:00:00Z');
  expect(off.provenance).toEqual({ zinc: { commit: 'model' }, harness: null });
  expect(qualityStatus(rowsFor(recorded, 'core', 'on')[0]).tone).toBe('caution');
  off.zinc = { ...off.zinc, output_preview: 'Repeat this. '.repeat(20) };
  expect(qualityStatus(off).tone).toBe('caution');

  // A run measured on its own carries its own date and commit; the rest of the
  // model keeps the model's.
  recorded.models[0].scenarios[0] = {
    ...scenario,
    measured_at: '2026-01-03T00:00:00Z',
    provenance: { zinc: { commit: 'run' } },
    variants: {
      mtp_off: {
        ...scenario.variants.mtp_off,
        measured_at: '2026-01-02T00:00:00Z',
        provenance: { zinc: { commit: 'model' } },
      },
    },
  };
  const [on] = rowsFor(recorded, 'core', 'on');
  expect([on.measured_at, on.provenance.zinc.commit]).toEqual(['2026-01-03T00:00:00Z', 'run']);
  const [kept] = rowsFor(recorded, 'core', 'off');
  expect([kept.measured_at, kept.provenance.zinc.commit]).toEqual([
    '2026-01-02T00:00:00Z',
    'model',
  ]);
  // Without a model source, the target's applies, with its harness.
  delete (recorded.models[0] as any).provenance;
  recorded.models[0].scenarios[0] = scenario;
  expect(rowsFor(recorded, 'core', 'on')[0].provenance).toEqual(recorded.provenance);
});

test('dates use a fixed UTC calendar regardless of the build machine timezone', () => {
  expect(formatDate('2026-09-25T00:05:00Z')).toBe('Sep 25, 2026');
  expect(formatDate('invalid')).toBe('Not recorded');
});

test('historical flat model records normalize to a usable core workload', () => {
  const recorded = { models: [{ id: 'legacy', label: 'Legacy model', ...row() }] };
  const legacy = rowsFor(recorded, 'core', 'off');
  expect(legacy).toHaveLength(1);
  expect(legacy[0].id).toBe('core');
  expect(metric(legacy[0].zinc.decode_tps)).toBe(10);
  expect(phaseSeconds(legacy[0].zinc)).toBe(2);
});

test('missing drafting telemetry is labelled as unknown, not as off', () => {
  expect(draftingLabel({ ...engine(10), speculative_decoding: undefined })).toBe(
    'Drafting not recorded',
  );
  expect(draftingLabel(undefined)).toBe('Drafting not recorded');
  expect(draftingLabel(engine(10))).toBe('Drafting off');
});

test('every recorded protocol note has a reading that describes only ZINC', () => {
  let translated = 0;
  for (const entry of data.targets) {
    const recorded = [
      entry.methodology.runner,
      ...entry.methodology.notes,
      ...entry.models.flatMap((model) => model.notes),
    ];
    for (const text of recorded) {
      // A note about another server needs an explicit reading; the fallback
      // that drops it is for artifacts recorded later.
      if (namesOtherEngine(text)) {
        expect(hasZincNote(text), text).toBe(true);
        translated++;
      }
      expect(namesOtherEngine(zincNote(text) ?? '')).toBe(false);
    }
    expect(zincNote(entry.methodology.runner)).toBe('Persistent ZINC server, no CLI fallback');
    expect(protocolLabel(entry.methodology.runner)).toBe('Persistent server');
    expect(recordedNotes(entry.methodology.notes).length).toBeGreaterThanOrEqual(3);
  }
  expect(translated).toBeGreaterThan(0);
  expect(recordedNotes(['Both engines used one slot.', 'One warmup is discarded.', null])).toEqual([
    'One warmup is discarded.',
  ]);
  expect(recordedNotes(undefined)).toEqual([]);
  expect(protocolLabel('Median of repeated ZINC CLI runs')).toBe('ZINC command line');
  expect(protocolLabel(undefined)).toBe('Protocol not recorded');
});
