import { expect, test } from 'bun:test';
import { execFileSync } from 'node:child_process';
import reference from '../config/benchmark-reference.json';
import policy from '../config/release/targets.json';
import recordedData from '../site/src/data/zinc-performance.json';
import { catalogPin, mtpModelId, mtpWorkloads, workloadsFor } from './mtp_workloads.mjs';
import {
  mergeMatchedReports,
  requestDigest,
  validateHarnessSources,
  validateMatchedReport,
} from './merge_matched_mtp.mjs';
import { rowNotes, rowsFor } from '../site/src/lib/benchmark-view';

const [R9700, RX9070XT] = ['AMD Radeon AI PRO R9700', 'AMD Radeon RX 9070 XT'];
const muse = 'muse-glimmer-30b-q4k-m';

function fixture(): any {
  const model = policy.models.find((model) => model.id === mtpModelId)!;
  const report = {
    schema_version: 'zinc-matched-mtp-v1',
    backend: 'vulkan',
    protocol_passed: true,
    passed: true,
    completed_at: '2026-11-02T03:00:00Z',
    output_drift: [],
    samples: [],
    model: { id: model.id, sha256: model.sha256, size_bytes: model.size_bytes },
    reference: {
      commit: reference.commit,
      version: 'version: 0.8.0-dev (build 12033, commit ' + reference.commit.slice(0, 9) + ')',
      server_sha256: '1'.repeat(64),
      tokenizer_sha256: '2'.repeat(64),
      library_sha256: { 'libggml.so': '3'.repeat(64) },
    },
    zinc: { commit: '4'.repeat(40), sha256: '5'.repeat(64) },
    harness_source_commit: '7'.repeat(40),
    harness_sha256: Object.fromEntries(
      [
        'tools/benchmark_matched_mtp.py',
        'tools/mtp_workloads.mjs',
        'tools/parse_mtp_sample.mjs',
        'tools/performance_suite.mjs',
        'tools/benchmark_speculation.mjs',
        'tools/release_gpu.py',
        'tools/release_lib.py',
        'config/benchmark-reference.json',
      ].map((name) => [name, '6'.repeat(64)]),
    ),
    settings: {
      context: 4096,
      slots: 1,
      kv_cache: 'f32',
      temperature: 0,
      seed: 0,
      top_p: 1,
      prompt_cache: false,
      rounds: 3,
      runs: 3,
      warmup: 1,
      drafts: 3,
    },
    scenarios: mtpWorkloads.map((scenario) => ({
      id: scenario.id,
      request_sha256: requestDigest(scenario.body),
    })),
  } as any;
  report.samples = samplesFor(['zinc', 'llama'], ['off', 'on'], mtpWorkloads);
  return report;
}

function samplesFor(engines: string[], modes: string[], workloads: any[]) {
  const samples: any[] = [];
  for (const engine of engines)
    for (const mtp of modes)
      for (const scenario of workloads)
        for (let round = 1; round <= 3; round++)
          for (let iteration = 0; iteration < 4; iteration++) {
            const rate = engine === 'zinc' ? (mtp === 'on' ? 100 : 40) : mtp === 'on' ? 80 : 30;
            samples.push({
              engine,
              mtp,
              scenario: scenario.id,
              round,
              warmup: iteration === 0,
              promptTokens: 58,
              prefillTokens: 58,
              generatedTokens: scenario.max_tokens,
              finish_reason: 'length',
              prefillTps: 100,
              decodeTps: rate,
              msPerToken: 1000 / rate,
              totalLatencyMs: 2000,
              content_sha256: 'a'.repeat(64),
              content_bytes: 100,
              speculative:
                mtp === 'on'
                  ? { kind: 'nextn', drafted: 50, accepted: 30, acceptancePct: 60 }
                  : null,
            });
          }
  return samples;
}

/** A ROCm report of ZINC alone, as the runner writes it by default. */
function zincOnly(id = mtpModelId, modes = ['off', 'on'], gpu = R9700): any {
  const { reference: _, ...report } = fixture();
  const workloads = workloadsFor(id);
  return {
    ...report,
    backend: 'rocm',
    model: catalogPin(id),
    hardware: { gpu, os: 'Linux 7.3 · ROCm 10.2.1' },
    switches: {},
    drafting: 'nextn',
    settings: { ...report.settings, drafts: null, engines: ['zinc'], modes },
    scenarios: workloads.map((scenario) => ({
      id: scenario.id,
      request_sha256: requestDigest(scenario.body),
    })),
    samples: samplesFor(['zinc'], modes, workloads),
  };
}

/** Two AMD cards with a row each, recorded when two engines were measured. */
function publishedCards(): any {
  const target = (id: string, chip: string) => ({
    id,
    generated_at: '2026-09-01T00:00:00Z',
    machine: { chip, gpu: chip, os: 'Linux 6.8 · ROCm 7.2.1' },
    methodology: { runner: 'ZINC server vs llama.cpp server', llama_backend: 'HIP / ROCm' },
    provenance: { zinc: { commit: 'old-zinc' }, llama_cpp: { commit: 'old-llama' } },
    models: [mtpModelId, 'retained'].map((id) => ({
      id,
      label: id,
      gguf_sha256: 'old-file',
      scenarios: [
        {
          id: 'core',
          zinc: { decode_tps: { median: 1 }, speculative_decoding: { enabled: false } },
          baseline: { decode_tps: { median: 1 }, speculative_decoding: { enabled: false } },
        },
      ],
    })),
  });
  return { targets: [target('rdna-rocm', R9700), target('rdna-rx9070xt-rocm', RX9070XT)] };
}

function published(): any {
  return {
    targets: [
      {
        id: 'rdna',
        generated_at: '2026-09-01T00:00:00Z',
        provenance: { zinc: { commit: 'old-zinc' }, llama_cpp: { commit: 'old-llama' } },
        models: [
          { id: mtpModelId, label: 'Qwen 3.8 27B', scenarios: [] },
          {
            id: 'retained',
            label: 'Retained',
            generated_at: '2026-09-01T00:00:00Z',
            scenarios: [],
          },
        ],
      },
    ],
  };
}

/** The merged record of one workload: its main row, and the one with drafting off beside it. */
function recorded(target: any, scenarioId: string) {
  const on = target.models
    .find((model: any) => model.id === mtpModelId)
    .scenarios.find((scenario: any) => scenario.id === scenarioId);
  return { on, off: on.variants?.mtp_off };
}

/** The same workload as the benchmark page shows it. */
function shown(target: any, scenarioId: string, mode: 'on' | 'off') {
  return rowsFor(target, scenarioId, mode).find((row) => row.model.id === mtpModelId)!;
}

test('a run of ZINC alone publishes both drafting modes and nothing of a second engine', () => {
  const report = zincOnly();
  report.switches = {
    ZINC_KV_CACHE: 'f32',
    ZINC_MTP_SIDECAR: { sha256: '8'.repeat(64), size_bytes: 5 },
  };
  const result = mergeMatchedReports(publishedCards(), [report], {
    evidenceUrls: ['/zinc/benchmarks/run.json'],
  });
  const target = result.targets.find((entry) => entry.id === 'rdna-rocm');
  const { measurement_history: history, ...model } = target.models.find(
    (entry) => entry.id === mtpModelId,
  );
  const { on, off } = recorded(target, 'core');
  expect(on.zinc.decode_tps.median).toBe(100);
  expect(on.zinc.speculative_decoding).toMatchObject({ enabled: true, method: 'nextn' });
  expect(off.zinc.decode_tps.median).toBe(40);
  expect(off.zinc.speculative_decoding).toEqual({ enabled: false, method: 'nextn' });
  expect(on.correctness_controls).toEqual({
    repeated_outputs_identical: true,
    mtp_output_identical: true,
  });
  expect(model).toMatchObject({
    label: 'Qwen 3.8 27B Dense Q4_K_M',
    gguf_sha256: catalogPin(mtpModelId).sha256,
    mtp_gguf: { gguf_bytes: 5, gguf_sha256: '8'.repeat(64) },
    drafting: 'nextn',
    notes: ['Set for every run: ZINC_KV_CACHE=f32.'],
    server_context_tokens: 4096,
    server_kv_cache: { zinc: 'f32' },
    matched_mtp_evidence: { url: '/zinc/benchmarks/run.json' },
  });
  // The old pair stays in the history only. Two of the prompts name llama.cpp.
  const record = JSON.stringify({ ...target, summary: null, models: [model] }, (key, value) =>
    key === 'prompt' ? undefined : value,
  );
  expect(record.match(/llama|"baseline":\{|old-/g)).toBeNull();
  expect(history[0].scenarios[0].baseline.decode_tps.median).toBe(1);
  expect(target.provenance.zinc.commit).toBe('4'.repeat(40));
  expect(target.machine).toMatchObject({ chip: R9700, os: 'Linux 7.3 · ROCm 10.2.1' });
  expect(target.models.find((entry) => entry.id === 'retained').provenance.zinc.commit).toBe(
    'old-zinc',
  );
});

test('a model measured in one drafting mode is published as that row alone', () => {
  for (const mode of ['off', 'on'] as const) {
    const result = mergeMatchedReports(publishedCards(), [zincOnly(mtpModelId, [mode])]);
    const { on: row } = recorded(result.targets[0], 'core');
    expect(row.variants).toBeUndefined();
    expect(row.zinc.speculative_decoding.enabled).toBe(mode === 'on');
    expect(shown(result.targets[0], 'core', mode).zinc.decode_tps.median).toBe(
      mode === 'on' ? 100 : 40,
    );
  }
});

test('a second card keeps its own target, and a report cannot land under another card', () => {
  const report = zincOnly(mtpModelId, ['off'], RX9070XT);
  report.settings.context = 2048;
  expect(() => mergeMatchedReports(publishedCards(), [report])).toThrow(
    `rdna-rocm holds results of the ${R9700}; this run used the ${RX9070XT} (--target rdna-rx9070xt-rocm)`,
  );
  const target = 'rdna-rx9070xt-rocm';
  const result = mergeMatchedReports(publishedCards(), [report], { target });
  const [r9700, rx9070xt] = ['rdna-rocm', target].map((id) =>
    result.targets.find((entry) => entry.id === id),
  );
  expect(shown(rx9070xt, 'core', 'off').model.server_context_tokens).toBe(2048);
  expect(shown(rx9070xt, 'core', 'off').zinc.decode_tps.median).toBe(40);
  expect(shown(r9700, 'core', 'off').zinc.decode_tps.median).toBe(1);
  for (const id of ['rdna-rx9070xt', 'unknown'])
    expect(() => mergeMatchedReports(publishedCards(), [report], { target: id })).toThrow(
      'No published rocm target',
    );
});

test('a model without a published row is added under its suite name, with its raw prompt', () => {
  const report = zincOnly(muse);
  report.drafting = 'dflash';
  report.settings.kv_cache = 'f16';
  report.switches = {
    ZINC_GLIMMER_PACKED: '1',
    ZINC_DFLASH: { sha256: '9'.repeat(64), size_bytes: 7 },
  };
  const result = mergeMatchedReports(publishedCards(), [report, zincOnly()]);
  const row = rowsFor(result.targets[0], 'core', 'on').find((entry) => entry.model.id === muse)!;
  expect(row.prompt_mode).toBe('raw');
  expect(row.zinc.speculative_decoding.method).toBe('dflash');
  expect(row.model).toMatchObject({
    label: 'Muse Glimmer 1.5 30B Q4_K',
    draft_gguf: { gguf_bytes: 7, gguf_sha256: '9'.repeat(64) },
    notes: ['Set for every run: ZINC_GLIMMER_PACKED=1.'],
    server_kv_cache: { zinc: 'f16' },
    measurement_history: [],
  });
  expect(() => mergeMatchedReports(publishedCards(), [report, zincOnly(muse)])).toThrow(
    'the same model',
  );
});

test('ZINC may end a reply early, and text that changes with drafting is flagged', () => {
  const report = zincOnly();
  for (const sample of report.samples.filter((sample) => sample.scenario === 'core'))
    Object.assign(sample, { generatedTokens: 20, finish_reason: 'stop' });
  for (const sample of report.samples)
    if (sample.scenario === 'context-long' && sample.mtp === 'on')
      sample.content_sha256 = 'b'.repeat(64);
  const [off_sha256, on_sha256] = ['a'.repeat(64), 'b'.repeat(64)];
  report.output_drift = [{ engine: 'zinc', scenario: 'context-long', off_sha256, on_sha256 }];
  report.passed = false;
  expect(() => mergeMatchedReports(publishedCards(), [report])).toThrow('explicit diagnostic');
  const [target] = mergeMatchedReports(publishedCards(), [report], { includeDrift: true }).targets;
  expect(shown(target, 'core', 'off').zinc.generated_tokens).toBe(20);
  expect(rowNotes(shown(target, 'core', 'on'))).toEqual([]);
  expect(rowNotes(shown(target, 'context-long', 'on'))[0].text).toStartWith(
    'Drafting changed the greedy output in ZINC.',
  );
  expect(rowNotes(shown(target, 'context-long', 'off'))).toEqual([]);

  const paired = fixture();
  Object.assign(paired.samples[0], { generatedTokens: 20, finish_reason: 'stop' });
  expect(() => validateMatchedReport(paired)).toThrow('Output budgets differ');
});

test('a run of ZINC alone needs its whole matrix, its card and the catalog file', () => {
  for (const alter of [
    (report: any) => report.samples.pop(),
    (report: any) => delete report.hardware,
    (report: any) => (report.model.sha256 = 'f'.repeat(64)),
    (report: any) => (report.model.id = 'unknown'),
    (report: any) => (report.settings.engines = ['llama']),
    (report: any) => (report.settings.modes = []),
    (report: any) => (report.settings.kv_cache = null),
    (report: any) => (report.settings.rounds = 1),
  ]) {
    const report = zincOnly();
    alter(report);
    expect(() => validateMatchedReport(report)).toThrow();
  }
  expect(validateMatchedReport(zincOnly()).size).toBe(4);
});

test('the runner sends the published prompts of every ROCm model', () => {
  const target = recordedData.targets.find((entry) => entry.id === 'rdna-rocm')!;
  // Muse Glimmer 1.5 has another system turn than 1.0, which some recorded rows are from.
  const question = (prompt: string) => prompt.replace(/^<\|start\|>system.*?<\|eot\|>/s, '');
  const request = (row: any) => [row.id, row.prompt_mode, question(row.prompt), row.max_tokens];
  for (const model of target.models)
    expect(workloadsFor(model.id).map(request)).toEqual(model.scenarios.map(request));
  const pinned = policy.models.find((model) => model.id === mtpModelId)!;
  expect(catalogPin(mtpModelId)).toMatchObject({
    sha256: pinned.sha256,
    size_bytes: pinned.size_bytes,
  });
});

test('canonical payload hashes agree with the frozen Python serializer', () => {
  for (const scenario of mtpWorkloads) {
    const expected = execFileSync(
      'python3',
      [
        '-c',
        'import sys,json,hashlib; print(hashlib.sha256(json.dumps(json.load(sys.stdin),sort_keys=True).encode()).hexdigest())',
      ],
      { input: JSON.stringify(scenario.body), encoding: 'utf8' },
    ).trim();
    expect(requestDigest(scenario.body)).toBe(expected);
  }
});

test('matched publication switches both engines and preserves other models sources and dates', () => {
  const result = mergeMatchedReports(published(), [fixture()]);
  const { on, off } = recorded(result.targets[0], 'core');
  expect(on.baseline.speculative_decoding.enabled).toBe(true);
  expect(off.baseline.speculative_decoding.enabled).toBe(false);
  expect(on.baseline.decode_tps.median).toBe(80);
  expect(off.baseline.decode_tps.median).toBe(30);
  expect(on.baseline.speculative_decoding.drafted_tokens).toBe(450);
  expect(on.comparison.pct_of_baseline).toBe(125);
  expect(on.comparison.overall_pct_of_baseline).toBeNull();
  expect(on.comparison.latency_pct_of_baseline).toBe(100);
  expect(on.comparison.prompt_pct_of_baseline).toBeNull();
  expect(off.comparison.pct_of_baseline).toBeCloseTo(400 / 3);
  expect(shown(result.targets[0], 'core', 'off').zinc.decode_tps.median).toBe(40);
  const page = shown(result.targets[0], 'core', 'on');
  expect(page.zinc.decode_tps.median).toBe(100);
  expect(page.zinc.decode_tps.samples).toHaveLength(9);
  const retained = result.targets[0].models.find((model) => model.id === 'retained');
  expect(retained.generated_at).toBe('2026-09-01T00:00:00Z');
  expect(retained.provenance.llama_cpp.commit).toBe('old-llama');
  const old = rowsFor(result.targets[0], 'core', 'off').find((row) => row.model.id === 'retained')!;
  expect(old.provenance.harness).toBeNull();
  expect(rowsFor(result.targets[0], 'core', 'on').some((row) => row.model.id === 'retained')).toBe(
    false,
  );
  expect(page.provenance.harness.path).toBe('tools/benchmark_matched_mtp.py');
  expect(page.model.measurement_history[0].provenance.llama_cpp.commit).toBe('old-llama');
  const again = mergeMatchedReports(result, [fixture()]);
  expect(
    again.targets[0].models.find((model) => model.id === mtpModelId).measurement_history,
  ).toHaveLength(1);
});

test('incomplete matrices, stale references, disabled drafts and changed payloads cannot publish', () => {
  for (const alter of [
    (report: any) => report.samples.pop(),
    (report: any) => {
      report.reference.commit = '5f436dddb';
    },
    (report: any) => {
      report.samples.find((sample) => sample.mtp === 'on').speculative = null;
    },
    (report: any) => {
      report.scenarios[0].request_sha256 = 'f'.repeat(64);
    },
    (report: any) => {
      report.samples[0].prefillTokens = 1;
    },
    (report: any) => {
      report.samples[0].content_sha256 = 'b'.repeat(64);
    },
    (report: any) => {
      report.reference.library_sha256 = {};
    },
  ]) {
    const report = fixture();
    alter(report);
    expect(() => validateMatchedReport(report, { includeDrift: true })).toThrow();
  }
});

test('a failed exact-output control remains excluded only in its affected mode and workload', () => {
  const report = fixture();
  report.passed = false;
  report.output_drift = [
    {
      engine: 'llama',
      scenario: 'context-long',
      off_sha256: 'a'.repeat(64),
      on_sha256: 'b'.repeat(64),
    },
  ];
  for (const sample of report.samples)
    if (sample.engine === 'llama' && sample.scenario === 'context-long' && sample.mtp === 'on')
      sample.content_sha256 = 'b'.repeat(64);
  expect(() => mergeMatchedReports(published(), [report])).toThrow('explicit diagnostic');
  const result = mergeMatchedReports(published(), [report], {
    includeDrift: true,
    evidenceUrls: ['/zinc/benchmarks/control.json'],
  });
  const target = result.targets[0];
  const { on, off } = recorded(target, 'context-long');
  const { on: core } = recorded(target, 'core');
  expect(on.comparison).toBeNull();
  expect(off.correctness_review).toBeUndefined();
  expect(off.comparison.overall_pct_of_baseline).not.toBeNull();
  expect(core.comparison.pct_of_baseline).toBe(125);
  expect(core.comparison.overall_pct_of_baseline).toBeNull();
  expect(core.comparison.overall_unavailable_reason).toContain('prefill timers');
  const page = shown(target, 'context-long', 'on');
  expect(page.zinc.decode_tps.median).toBe(100);
  expect(rowNotes(page).some((note) => note.href === '/zinc/benchmarks/control.json')).toBe(true);
  expect(rowNotes(shown(target, 'context-long', 'off'))).toEqual([]);
});

test('unrecorded output drift and mismatched frozen harness files are rejected', () => {
  const report = fixture();
  report.output_drift = [
    { engine: 'llama', scenario: 'core', off_sha256: 'a'.repeat(64), on_sha256: 'b'.repeat(64) },
  ];
  expect(() => validateMatchedReport(report, { includeDrift: true })).toThrow('accurately');
  const commit = execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
  expect(() => validateHarnessSources(fixture(), commit)).toThrow('Frozen harness source differs');
  expect(() => validateHarnessSources(fixture(), 'HEAD')).toThrow('full frozen');
});
