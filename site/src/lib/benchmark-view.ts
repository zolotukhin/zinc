import { outputQualityStatus } from '../../../tools/benchmark_quality.mjs';

// Presentation helpers for ZINC's recorded runs. Published measurements stay
// immutable; each view selects a complete recorded run before deriving any
// chart, summary, or timing.
export type BenchmarkRecord = Record<string, any>;
export type DraftingMode = 'off' | 'on';
export type Phase = 'prefill_tps' | 'decode_tps';

export const scenarioOrder = ['core', 'context-medium', 'context-long', 'decode-extended'];
export const scenarioNames: Record<string, string> = {
  core: 'Quick chat',
  'context-medium': 'Coding review',
  'context-long': 'Incident context',
  'decode-extended': 'Long coding draft',
};

export function metric(summary: any): number | null {
  const value = summary?.median ?? summary?.avg;
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

export function formatNumber(value: number | null | undefined, digits = 1) {
  return typeof value === 'number' && Number.isFinite(value)
    ? value.toFixed(digits)
    : 'Not recorded';
}

export function formatDuration(seconds: number | null | undefined) {
  if (typeof seconds !== 'number' || !Number.isFinite(seconds)) return '—';
  const milliseconds = Math.round(seconds * 1000);
  return milliseconds < 1000 ? `${milliseconds} ms` : `${seconds.toFixed(2)} s`;
}

export function formatDate(iso: string | null | undefined) {
  if (!iso || !Number.isFinite(Date.parse(iso))) return 'Not recorded';
  return new Intl.DateTimeFormat('en-US', {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    timeZone: 'UTC',
  }).format(new Date(iso));
}

export function sourceUrl(commit: string | null | undefined, path: string) {
  return `https://github.com/zolotukhin/zinc/blob/${commit || 'main'}/${path}`;
}

export function commitUrl(commit: string) {
  return `https://github.com/zolotukhin/zinc/commit/${commit}`;
}

export function scenarios(model: BenchmarkRecord): BenchmarkRecord[] {
  return model.scenarios?.length ? model.scenarios : [{ ...model, id: 'core' }];
}

function drafts(run: BenchmarkRecord | undefined) {
  return run?.speculative_decoding?.enabled === true;
}

/** Whether any recorded run of the target drafted. */
export function hasDraftingRuns(target: BenchmarkRecord) {
  return target.models.some((model: BenchmarkRecord) =>
    scenarios(model).some((scenario) => drafts(scenario.zinc)),
  );
}

// Missing telemetry is unknown, never evidence that drafting was off.
export function draftingLabel(run: BenchmarkRecord | undefined) {
  const drafting = run?.speculative_decoding;
  if (typeof drafting?.enabled !== 'boolean') return 'Drafting not recorded';
  if (!drafting.enabled) return 'Drafting off';
  return `Drafting on · ${drafting.method === 'dflash' ? 'block drafter' : draftingMethod(run)}`;
}

// Short enough for a chart's bar, and for "... drafting" and "... draft acceptance".
export function draftingMethod(run: BenchmarkRecord | undefined) {
  const names: Record<string, string> = { dspark: 'DSpark', dflash: 'Block' };
  return names[run?.speculative_decoding?.method] ?? 'MTP';
}

export function backendLabel(target: BenchmarkRecord) {
  const labels: Record<string, string> = {
    'rdna-rocm': 'HIP / ROCm',
    'rdna-rx9070xt-rocm': 'HIP / ROCm',
    rdna: 'Vulkan',
    'rdna-rx9070xt': 'Vulkan',
    'rdna-zinc-rt': 'ZINC_RT',
    intel: 'Vulkan',
    metal: 'Metal',
    cuda: 'CUDA',
  };
  return labels[target.id] ?? target.methodology?.zinc_backend ?? 'Not recorded';
}

// ROCm is the AMD backend. AMD Vulkan results stay published from their last
// recorded run under a legacy heading and are not re-measured.
export function isLegacyTarget(target: BenchmarkRecord) {
  return target.id.startsWith('rdna') && backendLabel(target) === 'Vulkan';
}

export function platformLabel(target: BenchmarkRecord) {
  if (target.id.startsWith('rdna')) return 'AMD Radeon';
  return (
    ({ intel: 'Intel Arc', metal: 'Apple Silicon', cuda: 'NVIDIA RTX' } as Record<string, string>)[
      target.id
    ] ?? target.label
  );
}

export function protocolLabel(runner: string | null | undefined) {
  if (/model-specific/i.test(runner ?? '')) return 'Protocol recorded per model';
  if (/ZINC CLI/i.test(runner ?? '')) return 'ZINC command line';
  if (/server/i.test(runner ?? '')) return 'Persistent server';
  return 'Protocol not recorded';
}

// Some recorded protocol notes describe a second server that ran on the same
// machine. The artifact keeps them as collected; these are the parts that
// describe ZINC. A null entry says nothing about ZINC's run.
const zincNotes: Record<string, string | null> = {
  'Persistent ZINC server vs persistent llama.cpp server, no CLI fallback':
    'Persistent ZINC server, no CLI fallback',
  'Each engine serves all four workloads through one reusable single-slot server per model and drafting mode, with the same original GGUF and configured context.':
    'One reusable single-slot server per model and drafting mode serves all four workloads, with the original GGUF and the configured context.',
  'Temperature zero, seed zero, matched prompt and output budgets, and prompt caching disabled.':
    'Temperature zero, seed zero, the listed prompt and output budgets, and prompt caching disabled.',
  'The llama.cpp prompt slot is cleared before each measured request and warmup.': null,
  'llama.cpp startup logs at verbosity 4 confirm that all model layers are on the GPU.': null,
  'Both engines received the same pre-rendered Inkling final-answer prompt at thinking effort zero.':
    'The server received a pre-rendered Inkling final-answer prompt at thinking effort zero.',
  'Both engines received the same pre-rendered Muse Glimmer final-answer prompt at low reasoning strength.':
    'The server received a pre-rendered Muse Glimmer final-answer prompt at low reasoning strength.',
  "Qwen4 is measured at a 4,096-token context with F32 KV on both engines. ZINC's default serves 262,144 tokens with the Q8 cache.":
    'Qwen4 is measured at a 4,096-token context with an F32 K/V cache.',
  "Drafting on: both engines draft 3 tokens per step with the model's Q8_0 MTP block (llama.cpp loads it as the draft model).":
    "Drafting on: 3 tokens are drafted per step with the model's Q8_0 MTP block.",
  'Drafting off: both engines decode without speculation.':
    'Drafting off: decoding runs without speculation.',
  'Both servers used F16 K/V and ran with drafting disabled. All timed repeats were checked for consistent greedy output.':
    'The server used an F16 K/V cache and ran with drafting disabled. All timed repeats were checked for consistent greedy output.',
  'Both engines use F32 K/V storage. ZINC explicitly disables its Metal Q8 cache for this comparison.':
    'The run uses an F32 K/V cache. The Metal Q8 cache is disabled.',
  'The two larger models use 2,048-token contexts. Both engines use the original catalog weights.':
    'The two larger models use 2,048-token contexts. All models use the original catalog weights.',
  'The ZINC Vulkan rerun used ZINC_BATCHED_PREFILL=0, ZINC_MUSE_BATCHED=0, ZINC_PREFILL_SCRATCH_MB=96. Both engines used a 1,024-token context and the same GGUF.':
    'This run used ZINC_BATCHED_PREFILL=0, ZINC_MUSE_BATCHED=0, ZINC_PREFILL_SCRATCH_MB=96 and a 1,024-token context.',
  'ZINC reduced a 2,048-token request to 1,182 tokens on this Vulkan card. Both engines were rerun with a fixed 1,024-token window.':
    'ZINC reduced a 2,048-token request to 1,182 tokens on this Vulkan card, so the run uses a fixed 1,024-token window.',
};

export function namesOtherEngine(text: string) {
  return /llama[.-]?(?:cpp|cli|server)|\b(?:both|each) (?:engine|server)s?\b/i.test(text);
}

export function hasZincNote(text: string) {
  return Object.hasOwn(zincNotes, text);
}

/** The part of a recorded note that describes ZINC's run, or null. */
export function zincNote(text: string | null | undefined): string | null {
  if (!text) return null;
  if (hasZincNote(text)) return zincNotes[text];
  return namesOtherEngine(text) ? null : text;
}

export function recordedNotes(notes: unknown): string[] {
  return (Array.isArray(notes) ? notes : [])
    .map((note) => zincNote(note))
    .filter((note): note is string => note != null);
}

// A model can have a run with drafting on and none with it off.
const onlyDrafted = 'Only a run with drafting on was recorded.';

// ZINC's main model leads every benchmark table; the others follow by label.
export const leadModelIds = ['qwen4-35b-a3b-q4k-m'];

function leadRank(id: string) {
  const index = leadModelIds.indexOf(id);
  return index === -1 ? leadModelIds.length : index;
}

/**
 * ZINC's recorded runs for one workload and drafting mode. Each row carries its
 * own date and source: the run's, else its model's, else the target's.
 */
export function rowsFor(
  target: BenchmarkRecord,
  scenarioId: string,
  mode: DraftingMode,
): BenchmarkRecord[] {
  return target.models
    .flatMap((model: BenchmarkRecord) => {
      const scenario = scenarios(model).find((entry) => entry.id === scenarioId);
      if (!scenario) return [];
      const drafted = drafts(scenario.zinc);
      if (mode === 'on' && !drafted) return [];
      const variant = mode === 'off' && drafted ? scenario.variants?.mtp_off : null;
      const missingOff = mode === 'off' && drafted && !variant?.zinc;
      const run = missingOff
        ? { zinc: { unavailable_reason: onlyDrafted } }
        : (variant ?? scenario);
      const recorded = variant?.provenance ?? scenario.provenance;
      const source = recorded
        ? recorded.zinc
          ? recorded
          : { zinc: recorded }
        : (model.provenance ?? target.provenance);
      return [
        {
          id: scenario.id,
          prompt: scenario.prompt,
          prompt_mode: scenario.prompt_mode,
          max_tokens: scenario.max_tokens,
          zinc: run.zinc,
          output_quality: run.output_quality,
          correctness_review: run.correctness_review,
          model,
          provenance: {
            zinc: source?.zinc ?? target.provenance?.zinc,
            harness: source?.harness ?? null,
          },
          measured_at:
            variant?.measured_at ??
            scenario.measured_at ??
            model.generated_at ??
            target.generated_at,
        },
      ];
    })
    .sort(
      (a: BenchmarkRecord, b: BenchmarkRecord) =>
        leadRank(a.model.id) - leadRank(b.model.id) ||
        a.model.label.localeCompare(b.model.label, undefined, { numeric: true }),
    );
}

export interface DraftingPair {
  model: BenchmarkRecord;
  /** The recorded runs, drafting off first. */
  runs: { mode: DraftingMode; row: BenchmarkRecord }[];
}

/** One workload's models, each with its runs side by side: drafting off and on. */
export function pairsFor(target: BenchmarkRecord, scenarioId: string): DraftingPair[] {
  const drafted = rowsFor(target, scenarioId, 'on');
  return rowsFor(target, scenarioId, 'off').map((off) => {
    const on = drafted.find((row) => row.model.id === off.model.id);
    const runs: DraftingPair['runs'] = [];
    if (off.zinc?.unavailable_reason !== onlyDrafted) runs.push({ mode: 'off', row: off });
    if (on) runs.push({ mode: 'on', row: on });
    return { model: off.model, runs };
  });
}

function counts(row: BenchmarkRecord) {
  return (metric(row.zinc?.decode_tps) ?? 0) > 0 && qualityStatus(row).tone !== 'caution';
}

/** How many times the speed with drafting off a phase has with it on, or null. */
export function speedup(pair: DraftingPair, phase: Phase): number | null {
  if (pair.runs.length < 2 || !pair.runs.every(({ row }) => counts(row))) return null;
  const [off, on] = pair.runs.map(({ row }) => metric(row.zinc?.[phase]));
  return off && on ? on / off : null;
}

/**
 * Mean rates with drafting off and on. Both are of the same models: those with a
 * run of each. Where no model has both, the means are of the runs there are.
 */
export function pairAverages(pairs: DraftingPair[]) {
  const both = pairs.filter(
    (pair) => pair.runs.length === 2 && pair.runs.every(({ row }) => counts(row)),
  );
  const used = both.length
    ? both
    : pairs.filter((pair) => pair.runs.some(({ row }) => counts(row)));
  const mean = (mode: DraftingMode) =>
    aggregate(
      used.flatMap((pair) => pair.runs.filter((run) => run.mode === mode)).map((run) => run.row),
    );
  return {
    off: mean('off'),
    on: mean('on'),
    both: both.length > 0,
    models: used.length,
    total: pairs.length,
  };
}

/** Tokens and seconds behind one phase rate, from the recorded medians. */
export function phaseWork(run: BenchmarkRecord | undefined, phase: Phase) {
  const tokens =
    phase === 'prefill_tps' ? (run?.prefill_tokens ?? run?.prompt_tokens) : run?.generated_tokens;
  const rate = metric(run?.[phase]);
  if (!Number.isFinite(tokens) || tokens <= 0 || rate == null || rate <= 0) return null;
  return { tokens: tokens as number, seconds: tokens / rate };
}

/** Prefill plus decode time. A fully cached prompt has no prefill work. */
export function phaseSeconds(run: BenchmarkRecord | undefined): number | null {
  const decode = phaseWork(run, 'decode_tps');
  const prefill =
    (run?.prefill_tokens ?? run?.prompt_tokens) === 0 ? 0 : phaseWork(run, 'prefill_tps')?.seconds;
  return decode && prefill != null ? prefill + decode.seconds : null;
}

export function aggregate(rows: BenchmarkRecord[]) {
  const completed = rows.filter(counts);
  const mean = (phase: Phase) => {
    const values = completed
      .map((row) => metric(row.zinc?.[phase]))
      .filter((value): value is number => value != null);
    return values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null;
  };
  return {
    prefill: mean('prefill_tps'),
    decode: mean('decode_tps'),
    completed: completed.length,
    total: rows.length,
  };
}

/** Smallest and largest recorded token count: "53–70", or "96" when equal. */
export function tokenSpan(rows: BenchmarkRecord[], field: 'prompt_tokens' | 'generated_tokens') {
  const counts = rows.map((row) => row.zinc?.[field]).filter((count) => Number.isFinite(count));
  if (!counts.length) return null;
  const smallest = Math.min(...counts);
  const largest = Math.max(...counts);
  return smallest === largest ? String(smallest) : `${smallest}–${largest}`;
}

export function sampleCount(summary: any): number | null {
  return Array.isArray(summary?.samples) ? summary.samples.length : null;
}

/** Slowest and fastest measured run behind a median: "136.9–137.5". */
export function sampleRange(summary: any) {
  return Number.isFinite(summary?.min) && Number.isFinite(summary?.max)
    ? `${formatNumber(summary.min)}–${formatNumber(summary.max)}`
    : 'Not recorded';
}

export function barWidth(value: number | null, maximum: number) {
  return value != null && value > 0 && maximum > 0 ? (100 * value) / maximum : 0;
}

// A review can cover either server of a recorded run. A finding flags a ZINC row
// unless it is only about the other server's output.
function flagsZinc(review: BenchmarkRecord | undefined) {
  if (review?.tone !== 'caution') return false;
  const note = review.note ?? '';
  return !/llama\.?cpp/i.test(note) || /\b(?:ZINC|both)\b/i.test(note);
}

export function qualityStatus(row: BenchmarkRecord) {
  // A later correctness finding applies to the whole recorded model run,
  // including every scenario and drafting mode; fluent previews cannot clear it.
  if (flagsZinc(row.model?.correctness_review)) return row.model.correctness_review;
  if (flagsZinc(row.correctness_review)) return row.correctness_review;
  const observed = outputQualityStatus(row.zinc?.output_preview, row.zinc?.generated_tokens);
  return flagsZinc(row.output_quality) ? row.output_quality : observed;
}

export type RowNote = { text: string; href?: string };

export function rowNotes(row: BenchmarkRecord): RowNote[] {
  const notes: RowNote[] = [];
  if (row.zinc?.unavailable_reason)
    notes.push({
      text: 'This measurement is unavailable. The details below give the recorded reason.',
    });
  // Missing telemetry must not hide a later correctness review of the same run.
  const quality = qualityStatus(row);
  if (quality.tone === 'caution')
    notes.push({
      text: `${quality.note} The recorded rates are shown and left out of the averages.`,
      href: quality.source_url,
    });
  return notes;
}

/** A pair's notes. One that not every run has names its drafting mode. */
export function pairNotes(pair: DraftingPair): RowNote[] {
  const byRun = pair.runs.map(({ mode, row }) => ({ mode, notes: rowNotes(row) }));
  const all = new Map(byRun.flatMap(({ notes }) => notes).map((note) => [note.text, note]));
  return [...all.values()].map((note) => {
    const modes = byRun
      .filter(({ notes }) => notes.some((other) => other.text === note.text))
      .map(({ mode }) => mode);
    return modes.length === byRun.length
      ? note
      : { ...note, text: `Drafting ${modes.join(' and ')}: ${note.text}` };
  });
}
