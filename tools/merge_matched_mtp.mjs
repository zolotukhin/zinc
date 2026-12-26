#!/usr/bin/env bun
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import referencePin from '../config/benchmark-reference.json' with { type: 'json' };
import { catalogPin, mtpModelId, workloadsFor } from './mtp_workloads.mjs';
import {
  createStats,
  defaultRdnaCases,
  mergeArtifacts,
  parseLlamaCppVersionOutput,
  requireObservedMtp,
} from './performance_suite.mjs';
import { requireBenchmarkReference } from './benchmark_speculation.mjs';

const requiredHarness = [
  'tools/benchmark_matched_mtp.py',
  'tools/parse_mtp_sample.mjs',
  'tools/mtp_workloads.mjs',
  'tools/performance_suite.mjs',
  'tools/benchmark_speculation.mjs',
  'tools/release_gpu.py',
  'tools/release_lib.py',
  'config/benchmark-reference.json',
];
const digest = (value) => /^[a-f0-9]{64}$/.test(value ?? '');
const requireValue = (condition, message) => {
  if (!condition) throw new Error(message);
};

// Match the frozen Python runner's json.dumps(body, sort_keys=True).
export function requestDigest(body) {
  const canonical = (value) => {
    if (Array.isArray(value)) return '[' + value.map(canonical).join(', ') + ']';
    if (value && typeof value === 'object')
      return (
        '{' +
        Object.keys(value)
          .sort()
          .map((key) => JSON.stringify(key) + ': ' + canonical(value[key]))
          .join(', ') +
        '}'
      );
    return JSON.stringify(value).replace(
      /[\u007f-\uffff]/g,
      (character) => '\\u' + character.charCodeAt(0).toString(16).padStart(4, '0'),
    );
  };
  return createHash('sha256').update(canonical(body)).digest('hex');
}

export function validateHarnessSources(report, commit) {
  requireValue(/^[a-f0-9]{40}$/.test(commit ?? ''), 'Supply the full frozen --harness-commit');
  const root = fileURLToPath(new URL('../', import.meta.url));
  for (const [name, expected] of Object.entries(report.harness_sha256 ?? {})) {
    requireValue(
      /^(?:tools\/[a-z_]+\.(?:mjs|py)|config\/benchmark-reference\.json)$/.test(name),
      'Unknown harness source path',
    );
    const source = execFileSync('git', ['show', commit + ':' + name], { cwd: root });
    requireValue(
      createHash('sha256').update(source).digest('hex') === expected,
      'Frozen harness source differs: ' + name,
    );
  }
}

// Reports from before the runner had a choice hold both engines and both modes.
function treatmentsOf(report) {
  const { engines = ['zinc', 'llama'], modes = ['off', 'on'] } = report.settings ?? {};
  return { engines, modes, paired: engines.includes('llama') };
}

export function validateMatchedReport(report, { includeDrift = false } = {}) {
  requireValue(report.schema_version === 'zinc-matched-mtp-v1', 'Unknown campaign schema');
  const { engines, modes, paired } = treatmentsOf(report);
  requireValue(
    ['zinc', 'zinc,llama'].includes(engines.join()) &&
      ['off', 'on', 'off,on'].includes(modes.join()),
    'Unknown engines or drafting modes',
  );
  requireValue(
    report.protocol_passed === true && !report.error,
    'The complete protocol did not pass',
  );
  requireValue(
    report.passed === true || (includeDrift && report.output_drift?.length > 0),
    'A failed output control needs explicit diagnostic inclusion',
  );
  requireValue(['vulkan', 'rocm'].includes(report.backend), 'Unknown native backend');
  const pin = catalogPin(report.model?.id);
  requireValue(
    report.model.sha256 === pin.sha256 && report.model.size_bytes === pin.size_bytes,
    'Model identity differs',
  );
  if (paired) {
    requireValue(pin.id === mtpModelId && modes.length === 2, 'Unknown reference campaign');
    requireBenchmarkReference(
      { commit: report.reference?.commit, sha256: report.reference?.server_sha256 },
      referencePin.commit,
    );
    requireValue(
      digest(report.reference?.tokenizer_sha256) &&
        Object.keys(report.reference.library_sha256 ?? {}).some((key) =>
          key.startsWith('libggml'),
        ) &&
        Object.values(report.reference.library_sha256).every(digest),
      'Reference libraries were not identified',
    );
  }
  requireValue(
    /^[a-f0-9]{40}$/.test(report.zinc?.commit ?? '') &&
      digest(report.zinc?.sha256) &&
      (paired || report.hardware?.gpu),
    'ZINC and its GPU were not identified',
  );
  requireValue(
    requiredHarness.every((name) => digest(report.harness_sha256?.[name])) &&
      Object.keys(report.harness_sha256 ?? {}).length === requiredHarness.length &&
      /^[a-f0-9]{40}$/.test(report.harness_source_commit ?? '') &&
      Object.values(report.harness_sha256).every(digest),
    'Harness was not identified',
  );
  requireValue(
    Number.isFinite(Date.parse(report.completed_at)),
    'Campaign completion date is missing',
  );
  const settings = report.settings;
  requireValue(
    settings?.slots === 1 &&
      Number.isSafeInteger(settings.context) &&
      ['f32', 'f16', 'q8'].includes(settings.kv_cache) &&
      settings.temperature === 0 &&
      settings.seed === 0 &&
      settings.top_p === 1 &&
      settings.prompt_cache === false &&
      (!paired ||
        (settings.context === 4096 && settings.kv_cache === 'f32' && settings.drafts === 3)),
    'Campaign settings differ from the controlled protocol',
  );
  requireValue(
    [settings.rounds, settings.runs, settings.warmup].every(Number.isSafeInteger) &&
      settings.rounds >= 3 &&
      settings.runs >= 3 &&
      settings.warmup >= 1,
    'The campaign lacks the full repeated matrix',
  );
  const workloads = workloadsFor(pin.id);
  requireValue(
    report.scenarios?.length === workloads.length,
    'A diagnostic subset cannot be published as a full campaign',
  );
  for (const scenario of workloads)
    requireValue(
      report.scenarios.find((row) => row.id === scenario.id)?.request_sha256 ===
        requestDigest(scenario.body),
      'A workload request differs from the canonical payload',
    );
  const expectedCount =
    engines.length *
    modes.length *
    workloads.length *
    settings.rounds *
    (settings.warmup + settings.runs);
  requireValue(report.samples?.length === expectedCount, 'The sample matrix is incomplete');
  const identities = new Map();
  const observedDrift = [];
  for (const scenario of workloads) {
    const promptCounts = [];
    for (const engine of engines) {
      const hashes = {};
      for (const mode of modes) {
        const rows = report.samples.filter(
          (sample) =>
            sample.engine === engine && sample.mtp === mode && sample.scenario === scenario.id,
        );
        requireValue(
          rows.length === settings.rounds * (settings.runs + settings.warmup),
          'A treatment is incomplete',
        );
        for (let round = 1; round <= settings.rounds; round++) {
          const group = rows.filter((sample) => sample.round === round);
          requireValue(
            group.filter((sample) => sample.warmup === true).length === settings.warmup &&
              group.filter((sample) => sample.warmup === false).length === settings.runs,
            'A round is incomplete',
          );
        }
        for (const sample of rows) {
          requireObservedMtp(sample, mode);
          // ZINC alone may end a reply early. Two engines need equal budgets.
          requireValue(
            sample.finish_reason === 'length'
              ? sample.generatedTokens === scenario.max_tokens
              : !paired &&
                  sample.finish_reason === 'stop' &&
                  sample.generatedTokens > 0 &&
                  sample.generatedTokens <= scenario.max_tokens,
            'Output budgets differ',
          );
          requireValue(
            Number.isSafeInteger(sample.promptTokens) &&
              sample.promptTokens > 0 &&
              sample.prefillTokens >= sample.promptTokens - 1,
            'Prompt prefill was reduced or unrecorded',
          );
          requireValue(
            [sample.prefillTps, sample.decodeTps, sample.totalLatencyMs].every(
              (value) => typeof value === 'number' && Number.isFinite(value) && value > 0,
            ),
            'Timing telemetry is incomplete',
          );
          requireValue(
            digest(sample.content_sha256) && sample.content_bytes > 0,
            'Output was not captured',
          );
          if (mode === 'on')
            requireValue(
              sample.speculative.accepted >= 0 &&
                sample.speculative.accepted <= sample.speculative.drafted,
              'Invalid acceptance counts',
            );
          promptCounts.push(sample.promptTokens);
        }
        requireValue(
          new Set(rows.map((sample) => sample.content_sha256)).size === 1,
          'Repeated outputs were not deterministic',
        );
        hashes[mode] = rows[0].content_sha256;
      }
      identities.set(engine + '/' + scenario.id, hashes);
      if (modes.length === 2 && hashes.off !== hashes.on)
        observedDrift.push({
          engine,
          scenario: scenario.id,
          off_sha256: hashes.off,
          on_sha256: hashes.on,
        });
    }
    requireValue(
      Math.max(...promptCounts) - Math.min(...promptCounts) <= 1,
      'Prompt counts differ',
    );
  }
  const sorted = (values) =>
    values
      .map((item) => JSON.stringify([item.engine, item.scenario, item.off_sha256, item.on_sha256]))
      .sort()
      .join('\n');
  requireValue(
    sorted(observedDrift) === sorted(report.output_drift ?? []),
    'Output-control failures were not recorded accurately',
  );
  requireValue(
    report.passed === (observedDrift.length === 0),
    'Campaign pass flag contradicts its output controls',
  );
  return identities;
}

/** The published target a report belongs to: --target, else the backend's R9700. */
export function publishedTarget(data, report, id) {
  const rocm = report.backend === 'rocm';
  const targetId = id ?? (rocm ? 'rdna-rocm' : 'rdna');
  const target = data.targets.find((entry) => entry.id === targetId);
  requireValue(
    target && targetId.endsWith('-rocm') === rocm,
    'No published ' + report.backend + ' target ' + targetId,
  );
  // Another card's numbers must not land under this one's name.
  const gpu = report.hardware?.gpu;
  const chip = target.machine?.chip;
  if (gpu && chip && !gpu.includes(chip)) {
    const right = data.targets.find(
      (entry) =>
        entry.id.endsWith('-rocm') === rocm &&
        entry.machine?.chip &&
        gpu.includes(entry.machine.chip),
    );
    throw new Error(
      targetId +
        ' holds results of the ' +
        chip +
        '; this run used the ' +
        gpu +
        (right ? ' (--target ' + right.id + ')' : ''),
    );
  }
  return target;
}

/** The model's own facts: its name, its file, its drafter and how it was served. */
function modelRecord(report, original) {
  const { model, settings, switches = {} } = report;
  const { modes, paired } = treatmentsOf(report);
  const names = defaultRdnaCases('').find((entry) => entry.id === model.id) ?? original;
  requireValue(names?.label, 'No published name for ' + model.id);
  const file = (name) =>
    switches[name]?.sha256
      ? { gguf_bytes: switches[name].size_bytes, gguf_sha256: switches[name].sha256 }
      : undefined;
  const set = Object.entries(switches).filter(([, value]) => typeof value === 'string');
  return {
    id: model.id,
    label: names.label,
    family: names.family,
    quant: names.quant,
    gguf_bytes: model.size_bytes,
    gguf_sha256: model.sha256,
    mtp_gguf: file('ZINC_MTP_SIDECAR'),
    draft_gguf: file('ZINC_INKLING_DRAFT_MODEL') ?? file('ZINC_DFLASH'),
    drafting: modes.includes('on') ? (report.drafting ?? 'nextn') : undefined,
    notes: [
      ...(set.length
        ? ['Set for every run: ' + set.map((entry) => entry.join('=')).join(', ') + '.']
        : []),
      ...(settings.drafts && modes.includes('on')
        ? ['Drafting on: up to ' + settings.drafts + ' drafts per step.']
        : []),
    ],
    server_context_tokens: settings.context,
    server_kv_cache: { zinc: settings.kv_cache, ...(paired ? { llama_cpp: 'f32' } : {}) },
  };
}

function methodologyOf(report, original = {}) {
  const { rounds, runs, warmup } = report.settings;
  const shared = { ...original, runs: rounds * runs, warmup_runs: warmup };
  if (treatmentsOf(report).paired)
    return {
      ...shared,
      runner: 'Persistent server vs persistent server; no CLI fallback (matched 27B MTP refresh)',
      zinc_backend: report.backend,
      llama_backend: report.backend === 'rocm' ? 'ROCm (HIP)' : 'Vulkan',
      notes: [
        'The Qwen 3.8 27B refresh uses matched MTP on/on and off/off, F32 K/V, one slot, 4K context and nine measured requests per treatment. Other models retain their own original dates and provenance.',
      ],
    };
  const { llama_backend, llama_device, ...zincOnly } = shared;
  return {
    ...zincOnly,
    runner: 'Persistent ZINC server, no CLI fallback',
    benchmark_style: 'Four workloads, one server per model and drafting mode',
    zinc_backend: report.backend === 'rocm' ? 'HIP / ROCm' : 'Vulkan',
    notes: [
      `One single-slot server per model and drafting mode serves all four workloads. Each of the ${rounds} rounds starts new servers and has its own warmup.`,
      'Temperature zero, seed zero, the listed prompt and output budgets, and prompt caching disabled.',
      'Repeated requests gave the same text. The output check compares the texts with drafting on and off.',
    ],
  };
}

export function mergeMatchedReports(
  existing,
  reports,
  { includeDrift = false, evidenceUrls = [], target: targetId } = {},
) {
  requireValue(
    new Set(reports.map((report) => report.backend + '/' + report.model?.id)).size ===
      reports.length,
    'Two reports measure the same model on the same backend',
  );
  let result = existing;
  for (const [index, report] of reports.entries()) {
    const identities = validateMatchedReport(report, { includeDrift });
    const { modes, paired } = treatmentsOf(report);
    const originalTarget = publishedTarget(result, report, targetId);
    const originalModel = originalTarget.models.find((model) => model.id === report.model.id);
    const { measurement_history: history = [], ...previousMeasurement } = originalModel ?? {};
    const sameCampaign =
      previousMeasurement.generated_at === report.completed_at &&
      previousMeasurement.provenance?.zinc?.sha256 === report.zinc.sha256;
    const measurementHistory =
      !originalModel || sameCampaign
        ? history
        : [
            ...history,
            {
              ...previousMeasurement,
              generated_at: previousMeasurement.generated_at ?? originalTarget.generated_at,
              provenance: previousMeasurement.provenance ?? originalTarget.provenance,
            },
          ];
    const provenance = {
      harness: { commit: report.harness_source_commit, path: 'tools/benchmark_matched_mtp.py' },
      zinc: {
        commit: report.zinc.commit,
        version: report.zinc.commit.slice(0, 12),
        sha256: report.zinc.sha256,
      },
      ...(paired
        ? {
            llama_cpp: {
              commit: report.reference.commit,
              version: parseLlamaCppVersionOutput(report.reference.version)?.version ?? null,
              sha256: report.reference.server_sha256,
              library_sha256: report.reference.library_sha256,
            },
          }
        : {}),
    };
    const scenarios = workloadsFor(report.model.id).map(({ body, ...scenario }) => {
      const measurement = (mode) => {
        const stats = (engine) => {
          const samples = report.samples.filter(
            (sample) =>
              !sample.warmup &&
              sample.engine === engine &&
              sample.mtp === mode &&
              sample.scenario === scenario.id,
          );
          const summary = createStats(engine === 'zinc' ? 'ZINC' : 'llama.cpp', samples);
          summary.speculative_decoding.method = report.drafting ?? 'nextn';
          if (samples.some((sample) => sample.prefillTimingScope != null)) return summary;
          if (mode === 'off') summary.prefill_timing_scope = 'target-prefill';
          else if (engine === 'llama') summary.prefill_timing_scope = 'target-and-draft-prefill';
          // This historical ZINC campaign finalized its timer before explicit priming.
          else if (report.zinc.commit.startsWith('34f33b900969'))
            summary.prefill_timing_scope = 'target-prefill';
          return summary;
        };
        const drift =
          mode === 'on' && report.output_drift.some((entry) => entry.scenario === scenario.id);
        return {
          zinc: stats('zinc'),
          ...(paired ? { baseline: stats('llama') } : {}),
          measured_at: report.completed_at,
          provenance,
          correctness_review: drift
            ? {
                tone: 'caution',
                label: 'MTP output differs',
                note: paired
                  ? 'At least one engine changed its complete greedy response between MTP modes. Raw timings are diagnostic; the exact-output control failed.'
                  : 'Drafting changed the greedy output in ZINC.',
                source_url: evidenceUrls[index],
              }
            : undefined,
          correctness_controls: {
            repeated_outputs_identical: true,
            ...(modes.length === 2 ? { mtp_output_identical: !drift } : {}),
            ...(paired
              ? {
                  cross_engine_output_identical:
                    identities.get('zinc/' + scenario.id)[mode] ===
                    identities.get('llama/' + scenario.id)[mode],
                }
              : {}),
          },
        };
      };
      // The page's main row has drafting on, if that was measured.
      return modes.length === 2
        ? { ...scenario, ...measurement('on'), variants: { mtp_off: measurement('off') } }
        : { ...scenario, ...measurement(modes[0]) };
    });
    const { machine, description, methodology } = originalTarget;
    const os = report.hardware?.os;
    const incoming = {
      ...originalTarget,
      generated_at: report.completed_at,
      source: 'tools/benchmark_matched_mtp.py',
      description: paired ? description : 'ZINC server measurements on ' + machine?.chip + '.',
      machine: os ? { ...machine, os, machine_model: os } : machine,
      provenance,
      methodology: methodologyOf(report, methodology),
      models: [
        {
          ...modelRecord(report, originalModel),
          measurement_history: measurementHistory,
          scenarios,
          provenance,
          generated_at: report.completed_at,
          matched_mtp_evidence: {
            url: evidenceUrls[index],
            protocol_passed: true,
            output_controls_passed: report.passed,
            release_qualification: false,
            drafts: report.settings.drafts,
          },
        },
      ],
    };
    result = mergeArtifacts(result, [incoming], { preserveMissingPhases: true });
  }
  return result;
}

if (import.meta.main) {
  const args = {
    reports: [],
    site: 'site/src/data/zinc-performance.json',
    evidence: 'site/public/zinc/benchmarks',
    includeDrift: false,
    harnessCommit: null,
    target: undefined,
  };
  for (let i = 2; i < process.argv.length; i++) {
    const flag = process.argv[i];
    if (flag === '--report') args.reports.push(process.argv[++i]);
    else if (flag === '--site') args.site = process.argv[++i];
    else if (flag === '--evidence-dir') args.evidence = process.argv[++i];
    else if (flag === '--include-diagnostics') args.includeDrift = true;
    else if (flag === '--harness-commit') args.harnessCommit = process.argv[++i];
    else if (flag === '--target') args.target = process.argv[++i];
    else throw new Error('Unknown argument: ' + flag);
  }
  requireValue(args.reports.length > 0, 'Supply --report for each completed campaign');
  const reports = await Promise.all(
    args.reports.map(async (file) => JSON.parse(await readFile(file, 'utf8'))),
  );
  for (const report of reports) {
    validateHarnessSources(report, args.harnessCommit);
    report.harness_source_commit = args.harnessCommit;
  }
  const existing = JSON.parse(await readFile(args.site, 'utf8'));
  const names = reports.map((report) =>
    [
      report.completed_at.slice(0, 19).replaceAll(':', '-'),
      publishedTarget(existing, report, args.target).id,
      report.model.id + '.json',
    ].join('-'),
  );
  const evidenceUrls = names.map((name) => '/zinc/benchmarks/' + name);
  const merged = mergeMatchedReports(existing, reports, {
    includeDrift: args.includeDrift,
    evidenceUrls,
    target: args.target,
  });
  // Logs, argv, hosts and source paths never enter this public report schema.
  const serialized = JSON.stringify({ reports, merged });
  requireValue(
    !/\/(?:Users|home|root)\/|192\.168\.\d+\.\d+|\.ts\.net\b/.test(serialized),
    'Public evidence contains host-specific data',
  );
  await mkdir(args.evidence, { recursive: true });
  for (const [index, report] of reports.entries())
    await writeFile(path.join(args.evidence, names[index]), JSON.stringify(report, null, 2) + '\n');
  await writeFile(args.site, JSON.stringify(merged, null, 2) + '\n');
  console.log(
    `Merged ${reports.length} report(s) into ${args.site}. A row whose text changed with drafting is flagged.`,
  );
}
