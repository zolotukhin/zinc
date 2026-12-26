#!/usr/bin/env bun
/**
 * Render the README's benchmark chart from the published artifact.
 *
 * The chart used to be hand-drawn SVG, so its numbers drifted from
 * site/src/data/zinc-performance.json every time the suite ran. This reads the
 * artifact and draws the quick-chat results of one target:
 *
 *   bun tools/render_benchmark_svg.mjs --target rdna-rocm --out assets/rocm-r9700-benchmark.svg
 *
 *   bun tools/render_benchmark_svg.mjs --readme
 *
 * Each model has one bar per phase for each recorded drafting mode. A phase has
 * one absolute tokens/s scale across all models and both modes.
 * --readme writes light/dark and wide/compact variants for GitHub's <picture>.
 * With --target rdna-rx9070xt-rocm it writes those of the RX 9070 XT.
 *
 * The benchmark page's own helpers select the runs, their dates, their sources
 * and their output checks. A run flagged there never becomes a bar.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  backendLabel,
  draftingMethod,
  formatDate,
  metric,
  qualityStatus,
  rowsFor,
  sampleCount,
  tokenSpan,
} from '../site/src/lib/benchmark-view.ts';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DEFAULT_DATA = path.join(ROOT, 'site/src/data/zinc-performance.json');
const README_CHARTS = {
  'rdna-rocm': 'assets/rocm-r9700-benchmark',
  'rdna-rx9070xt-rocm': 'assets/rocm-rx9070xt-benchmark',
};

// Two steps of ZINC's orange: drafting off, and drafting on.
const THEMES = {
  light: {
    bg: '#ffffff',
    ink: '#1f2328',
    muted: '#59636e',
    faint: '#d1d9e0',
    panel: '#f6f8fa',
    track: '#e5eaf0',
    accent: '#bc4c00',
    off: '#bc4c00',
    on: '#e58a3c',
  },
  dark: {
    bg: '#0d1117',
    ink: '#f0f6fc',
    muted: '#9da7b3',
    faint: '#30363d',
    panel: '#151b23',
    track: '#252e3b',
    accent: '#ffa657',
    off: '#ffa657',
    on: '#c4651a',
  },
};

function escapeXml(text) {
  return String(text).replace(
    /[<>&"]/g,
    (c) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;' })[c],
  );
}

function shortModelLabel(model) {
  return (model.label ?? model.id).replace(/\s+(?:UD\s+)?Q\d\w*$/i, '').trim();
}

/**
 * One drawable run, or null when a rate is missing or its output was flagged. An
 * unrecorded drafting setting is unknown, never evidence that it was off.
 */
function drawableRun(row, mode) {
  const prefill = metric(row?.zinc?.prefill_tps);
  const decode = metric(row?.zinc?.decode_tps);
  if (!prefill || !decode || qualityStatus(row).tone === 'caution') return null;
  if (row.zinc.speculative_decoding?.enabled !== (mode === 'on')) return null;
  return {
    mode,
    name: mode === 'on' ? draftingMethod(row.zinc) : 'Off',
    prefill,
    decode,
    source: `ZINC ${zincBuildLabel(row.provenance.zinc)} · ${formatDate(row.measured_at)}`,
  };
}

/** Why a model has no bar with drafting on. */
function missingDraftNote(row) {
  if (!row) return 'Only measured with drafting off';
  const changed = /changed the greedy output/i.test(qualityStatus(row).note ?? '');
  return `${draftingMethod(row.zinc)} run not drawn: ${changed ? 'it changed the text' : 'its output was flagged'}`;
}

/** Quick-chat rows for a target, fastest token generation first. */
export function collectRows(data, targetId) {
  const target = data.targets?.find((t) => t.id === targetId);
  if (!target) throw new Error(`No target '${targetId}' in the artifact`);
  const drafted = new Map(rowsFor(target, 'core', 'on').map((row) => [row.model.id, row]));
  const rows = [];
  for (const row of rowsFor(target, 'core', 'off')) {
    const off = drawableRun(row, 'off');
    const draftedRow = drafted.get(row.model.id);
    const on = drawableRun(draftedRow, 'on');
    // A model may have a drafting-on run alone. An off run that cannot be drawn
    // takes the whole model out.
    if (!off && !(on && row.zinc?.unavailable_reason)) continue;
    rows.push({
      id: row.model.id,
      label: shortModelLabel(row.model),
      quant: row.model.quant ?? 'GGUF',
      zinc: (off ? row : draftedRow).zinc,
      runs: [off, on].filter(Boolean),
      note: !off ? 'Only measured with drafting on' : on ? null : missingDraftNote(draftedRow),
    });
  }
  rows.sort((a, b) => b.runs[0].decode - a.runs[0].decode);
  return { target, rows };
}

// A source build reports "zinc dev" with its commit on a separate line; label
// it by that commit, as older builds put it in the version itself.
function zincBuildLabel(build) {
  const label = String(build?.version ?? '')
    .replace(/^zinc\s+/i, '')
    .trim();
  if (build?.commit && (!label || /^(dev|development|unknown)$/i.test(label)))
    return String(build.commit).slice(0, 12);
  return label || 'unknown';
}

function rect(x, y, width, height, fill, radius = 0) {
  return `<rect x="${x}" y="${y}" width="${width}" height="${height}" rx="${radius}" fill="${fill}"/>`;
}

function text(x, y, value, size, fill, attributes = '') {
  return `<text x="${x}" y="${y}" font-size="${size}" fill="${fill}" ${attributes}>${escapeXml(value)}</text>`;
}

function describeRow(row) {
  const runs = row.runs.map(
    ({ mode, name, prefill, decode }) =>
      `${mode === 'on' ? `${name} drafting` : 'drafting off'} ${prefill.toFixed(1)} prompt processing, ${decode.toFixed(1)} token generation`,
  );
  const sources = [...new Set(row.runs.map((run) => run.source))].join(' and ');
  return `${row.label}: ${runs.join('; ')}${row.note ? `; ${row.note}` : ''}. ${sources}.`;
}

export function renderSvg(data, targetId, { theme = 'light', layout = 'wide' } = {}) {
  const colors = THEMES[theme];
  if (!colors) throw new Error(`Unknown theme '${theme}'`);
  if (!['wide', 'compact'].includes(layout)) throw new Error(`Unknown layout '${layout}'`);
  const { target, rows } = collectRows(data, targetId);
  if (rows.length === 0) throw new Error(`Target '${targetId}' has no complete quick-chat rows`);

  // Rows name their source by number when the runs span several builds or dates.
  const runs = rows.flatMap((row) => row.runs);
  const sources = [...new Set(runs.map((run) => run.source))];
  const mixed = sources.length > 1;
  const reference = (row) =>
    [...new Set(row.runs.map((run) => sources.indexOf(run.source) + 1))].join(', ');
  const methods = [...new Set(runs.filter((run) => run.mode === 'on').map((run) => run.name))];
  const onLabel = `Drafting on: ${methods.join(', ')}`;

  const compact = layout === 'compact';
  const width = compact ? 420 : 1080;
  const pad = compact ? 24 : 32;
  const headerH = compact ? 204 : 210;
  const columns = compact ? [pad, pad] : [328, 714];
  const columnW = compact ? width - pad * 2 : 334;
  // Compact rows stack both phases under the model; wide rows sit beside it.
  const phaseH = (row) => 28 + row.runs.length * 25;
  const phasesTop = (row) => (row.note ? 90 : 70);
  const rowH = (row) => (compact ? phasesTop(row) + phaseH(row) * 2 + 4 : 96);
  const rowsBottom = rows.reduce((sum, row) => sum + rowH(row), headerH);
  const sourceLines = mixed ? (compact ? sources.length : Math.ceil(sources.length / 2)) + 1 : 1;
  const height = rowsBottom + 104 + sourceLines * 20;
  const phases = [
    { name: 'Prompt processing', key: 'prefill' },
    { name: 'Token generation', key: 'decode' },
  ].map((phase) => ({ ...phase, maximum: Math.max(...runs.map((run) => run[phase.key])) }));
  const gpu = target.machine?.gpu ?? 'GPU';
  const backend = backendLabel(target);

  const out = [
    `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" role="img" aria-labelledby="title desc">`,
    `<title id="title">ZINC speed · ${escapeXml(gpu)} · ${escapeXml(backend)}</title>`,
    `<desc id="desc">Quick-chat medians in tokens per second; higher is faster. Each phase uses one absolute scale across all models and both drafting modes. ${escapeXml(rows.map(describeRow).join(' '))}</desc>`,
    `<rect x="0.5" y="0.5" width="${width - 1}" height="${height - 1}" rx="16" fill="${colors.bg}" stroke="${colors.faint}"/>`,
    `<g font-family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif" fill="${colors.ink}" style="font-variant-numeric:tabular-nums">`,
  ];
  const label = (x, y, value, size = 14, fill = colors.ink, attributes = '') =>
    out.push(text(x, y, value, size, fill, attributes));
  const line = (y) => out.push(`<path d="M${pad} ${y}H${width - pad}" stroke="${colors.faint}"/>`);

  // Name, bar and value per run. The first bar's text sits on baseline y.
  function bars(phase, runs, x, y) {
    const barX = x + 58;
    const barW = columnW - 58 - 64;
    runs.forEach((run, i) => {
      const baseline = y + i * 25;
      const value = run[phase.key];
      label(x, baseline, run.name, 12, colors.muted, 'font-weight="600"');
      out.push(rect(barX, baseline - 10, barW, 10, colors.track, 3));
      const filled = Number(((value / phase.maximum) * barW).toFixed(2));
      out.push(rect(barX, baseline - 10, filled, 10, colors[run.mode], 3));
      label(
        x + columnW,
        baseline + 1,
        value.toFixed(1),
        16,
        colors.ink,
        'text-anchor="end" font-weight="600"',
      );
    });
  }

  function legend(x, y) {
    const entry = (mode, left, name) => {
      out.push(rect(left, y - 10, 11, 11, colors[mode], 3));
      label(left + 18, y, name, 13, colors.muted);
    };
    entry('off', x, 'Drafting off');
    if (methods.length) entry('on', x + 122, onLabel);
  }

  label(
    pad,
    35,
    'ZINC  /  BENCHMARKS',
    11,
    colors.accent,
    'font-weight="700" letter-spacing="1.6"',
  );
  label(
    pad,
    compact ? 73 : 82,
    'Tokens per second',
    compact ? 30 : 36,
    colors.ink,
    'font-weight="700" letter-spacing="-0.8"',
  );
  label(pad, compact ? 101 : 113, gpu, compact ? 16 : 18, colors.muted);
  label(
    pad,
    compact ? 126 : 143,
    `${backend} · Quick chat, ${tokenSpan(rows, 'prompt_tokens') ?? 'unrecorded'} prompt tokens`,
    compact ? 13 : 14,
    colors.muted,
  );
  if (compact) {
    label(pad, 151, 'Medians · higher is faster', 13, colors.muted);
    legend(pad, 181);
  } else {
    label(
      width - pad,
      37,
      `${rows.length} MODEL${rows.length === 1 ? '' : 'S'}`,
      11,
      colors.muted,
      'text-anchor="end" font-weight="600" letter-spacing="1.2"',
    );
    // Under the second column, or further left where three methods need the room.
    legend(Math.min(columns[1], Math.floor(width - pad - 140 - onLabel.length * 6.7)), 143);
    label(pad, 188, 'MODEL', 11, colors.muted, 'font-weight="600" letter-spacing="1"');
    phases.forEach(({ name }, i) => {
      label(columns[i], 182, name, 18, colors.ink, 'font-weight="600"');
      label(columns[i], 199, 'Tokens/s · higher is faster', 12, colors.muted);
    });
  }
  line(headerH);

  let top = headerH;
  rows.forEach((row, i) => {
    if (i % 2 === 0) out.push(rect(12, top + 1, width - 24, rowH(row) - 2, colors.panel, 8));
    const nameY = top + (compact ? 30 : row.note ? 34 : 43);
    label(pad, nameY, row.label, compact ? 19 : 18, colors.ink, 'font-weight="600"');
    label(
      pad,
      nameY + 23,
      [
        row.quant,
        `${row.zinc.prompt_tokens ?? '?'} → ${row.zinc.generated_tokens ?? '?'} tokens`,
        ...(mixed ? [`[${reference(row)}]`] : []),
      ].join(' · '),
      12.5,
      colors.muted,
    );
    if (row.note) label(pad, nameY + 43, row.note, 12.5, colors.muted);
    phases.forEach((phase, column) => {
      if (compact) {
        const y = top + phasesTop(row) + column * phaseH(row);
        label(pad, y + 14, phase.name, 14, colors.ink, 'font-weight="600"');
        bars(phase, row.runs, pad, y + 40);
      } else {
        // Center one or two bars in the row.
        bars(phase, row.runs, columns[column], top + 53 - (row.runs.length - 1) * 12.5);
      }
    });
    top += rowH(row);
  });

  line(rowsBottom);
  let footY = rowsBottom + 30;
  const samples = [
    ...new Set(
      rows
        .flatMap(({ zinc }) => [zinc.prefill_tps, zinc.decode_tps])
        .map((rate) => sampleCount(rate)),
    ),
  ];
  label(
    pad,
    footY,
    `Medians of ${samples.length === 1 && samples[0] > 1 ? `${samples[0]} requests` : 'repeated requests'} after warmup${compact ? '' : ' · Each column uses one absolute scale.'}`,
    compact ? 12 : 13,
    colors.ink,
    'font-weight="600"',
  );
  footY += 22;
  if (mixed) {
    label(pad, footY, 'Mixed measurement dates and builds:', 12, colors.muted);
    footY += 20;
  }
  sources.forEach((source, i) => {
    label(
      pad + (!compact && i % 2 ? 514 : 0),
      footY + (compact ? i : Math.floor(i / 2)) * 20,
      `${mixed ? `[${i + 1}] ` : ''}${source}`,
      12,
      colors.muted,
      'font-family="ui-monospace, SFMono-Regular, Consolas, monospace"',
    );
  });
  footY = height - 40;
  label(
    pad,
    footY,
    compact
      ? 'All workloads, settings & raw samples →'
      : 'All GPUs, workloads, settings & raw samples →',
    compact ? 13 : 14,
    colors.ink,
    'font-weight="600"',
  );
  label(pad, footY + 22, 'zolotukhin.ai/zinc/benchmarks', compact ? 13 : 14, colors.accent);
  out.push('</g></svg>');
  return out.join('\n');
}

function parseArgs(argv) {
  const args = {
    target: 'rdna-rocm',
    data: DEFAULT_DATA,
    out: null,
    theme: 'light',
    layout: 'wide',
    readme: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--target') args.target = argv[++i];
    else if (argv[i] === '--data') args.data = argv[++i];
    else if (argv[i] === '--out') args.out = argv[++i];
    else if (argv[i] === '--theme') args.theme = argv[++i];
    else if (argv[i] === '--layout') args.layout = argv[++i];
    else if (argv[i] === '--readme') args.readme = true;
    else throw new Error(`Unknown argument '${argv[i]}'`);
  }
  return args;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const data = JSON.parse(fs.readFileSync(args.data, 'utf8'));
  if (args.readme) {
    const chart = README_CHARTS[args.target];
    if (!chart) throw new Error(`No README chart for target '${args.target}'`);
    for (const layout of ['wide', 'compact']) {
      for (const theme of ['light', 'dark']) {
        const suffix = `${layout === 'compact' ? '-mobile' : ''}${theme === 'dark' ? '-dark' : ''}`;
        const output = path.join(ROOT, `${chart}${suffix}.svg`);
        fs.writeFileSync(output, `${renderSvg(data, args.target, { theme, layout })}\n`);
        console.log(`Rendered ${path.relative(ROOT, output)}`);
      }
    }
    return;
  }
  const svg = renderSvg(data, args.target, args);
  if (!args.out) {
    process.stdout.write(`${svg}\n`);
    return;
  }
  fs.writeFileSync(args.out, `${svg}\n`);
  const { rows } = collectRows(data, args.target);
  console.log(`Rendered ${rows.length} model rows to ${path.relative(ROOT, args.out)}`);
  for (const row of rows) console.log(`  ${describeRow(row)}`);
}

if (import.meta.main) {
  await main();
}
