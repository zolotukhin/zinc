import { expect, test } from 'bun:test';

import { collectRows, renderSvg } from './render_benchmark_svg.mjs';

function metric(median: number) {
  return {
    min: median,
    max: median,
    avg: median,
    median,
    p95: median,
    stddev: 0,
    samples: [median, median, median],
  };
}

function run(prefill: number, decode: number, method: 'mtp' | 'dspark' | null = null) {
  return {
    zinc: {
      prompt_tokens: 69,
      generated_tokens: 96,
      prefill_tps: metric(prefill),
      decode_tps: metric(decode),
      speculative_decoding: method ? { enabled: true, method } : { enabled: false },
    },
  };
}

function artifact(): any {
  return {
    targets: [
      {
        id: 'rdna-rocm',
        generated_at: '2026-09-21T01:23:40.356Z',
        machine: { gpu: 'Radeon AI PRO R9700' },
        provenance: { zinc: { version: 'abc123' } },
        models: [
          {
            id: 'plain',
            label: 'Plain Model Q4_K_M',
            quant: 'Q4_K_M',
            scenarios: [{ id: 'core', ...run(500, 50) }],
          },
          {
            id: 'drafted',
            label: 'Drafted Model Q4_0',
            quant: 'Q4_0',
            scenarios: [
              { id: 'core', ...run(900, 150, 'mtp'), variants: { mtp_off: run(1000, 100) } },
            ],
          },
          {
            id: 'incomplete',
            label: 'No Prefill',
            scenarios: [
              {
                id: 'core',
                zinc: { decode_tps: metric(70), speculative_decoding: { enabled: false } },
              },
            ],
          },
        ],
      },
    ],
  };
}

const drafted = (data: any) => data.targets[0].models[1].scenarios[0];

/** Bars as [colour, width], without tracks, panels and legend swatches. */
function barWidths(svg: string) {
  return [...svg.matchAll(/<rect [^>]*width="([\d.]+)" height="10" rx="3" fill="(#\w+)"/g)]
    .filter(([, , fill]) => fill !== '#e5eaf0')
    .map(([, width, fill]) => [fill, Number(width)]);
}

test('collectRows keeps complete quick-chat rows, fastest token generation first', () => {
  const { rows } = collectRows(artifact(), 'rdna-rocm');
  expect(rows.map((row) => row.label)).toEqual(['Drafted Model', 'Plain Model']);
  expect(rows[0].runs.map(({ name, prefill, decode }) => [name, prefill, decode])).toEqual([
    ['Off', 1000, 100],
    ['MTP', 900, 150],
  ]);
  expect(rows[1].runs.map(({ name }) => name)).toEqual(['Off']);
  expect(rows[1].note).toBe('Only measured with drafting off');
});

test('renderSvg draws the recorded drafting modes on one scale per phase', () => {
  const svg = renderSvg(artifact(), 'rdna-rocm');
  expect(svg.startsWith('<svg')).toBe(true);
  for (const text of [
    'Radeon AI PRO R9700',
    'HIP / ROCm · Quick chat, 69 prompt tokens',
    'Q4_0 · 69 → 96 tokens',
    'Drafting on: MTP',
    'Medians of 3 requests after warmup',
    'ZINC abc123 · Sep 21, 2026',
    '>1000.0<',
    '>900.0<',
    '>150.0<',
    '>50.0<',
  ])
    expect(svg).toContain(text);
  // Prefill off and on, decode off and on, then the plain model's two bars.
  expect(barWidths(svg)).toEqual([
    ['#bc4c00', 212],
    ['#e58a3c', 190.8],
    ['#bc4c00', 141.33],
    ['#e58a3c', 212],
    ['#bc4c00', 106],
    ['#bc4c00', 70.67],
  ]);
  expect(svg).not.toMatch(/llama|×|baseline/i);
});

test('a flagged drafting run is left out and named; a flagged off run drops the model', () => {
  const data = artifact();
  drafted(data).correctness_review = {
    tone: 'caution',
    note: 'Drafting changed the greedy output in ZINC.',
  };
  expect(collectRows(data, 'rdna-rocm').rows[0]).toMatchObject({
    runs: [{ name: 'Off' }],
    note: 'MTP run not drawn: it changed the text',
  });
  const svg = renderSvg(data, 'rdna-rocm');
  expect(svg).toContain('MTP run not drawn: it changed the text');
  expect(svg).not.toContain('>150.0<');
  expect(svg).not.toContain('Drafting on');

  drafted(data).variants.mtp_off.correctness_review = {
    tone: 'caution',
    note: 'ZINC returned different greedy outputs across timed repeats.',
  };
  expect(collectRows(data, 'rdna-rocm').rows.map((row) => row.id)).toEqual(['plain']);
});

test('a model recorded with drafting on alone gets that one bar and says so', () => {
  const data = artifact();
  const core = drafted(data);
  delete core.variants;
  core.zinc.speculative_decoding.method = 'dflash';
  const [row] = collectRows(data, 'rdna-rocm').rows;
  expect(row).toMatchObject({
    id: 'drafted',
    runs: [{ mode: 'on', name: 'Block', prefill: 900, decode: 150 }],
    note: 'Only measured with drafting on',
  });
  const svg = renderSvg(data, 'rdna-rocm');
  expect(svg).toContain('Drafting on: Block');
  expect(svg).toContain('Q4_0 · 69 → 96 tokens');
  expect(barWidths(svg)).toEqual([
    ['#e58a3c', 212],
    ['#e58a3c', 212],
    ['#bc4c00', 117.78],
    ['#bc4c00', 70.67],
  ]);
});

test('the legend has room for three drafting methods', () => {
  const data = artifact();
  const [, model] = data.targets[0].models;
  for (const method of ['dspark', 'dflash']) {
    const other = structuredClone(model);
    other.id = method;
    other.scenarios[0].zinc.speculative_decoding.method = method;
    data.targets[0].models.push(other);
  }
  const name = 'Drafting on: MTP, DSpark, Block';
  for (const layout of ['wide', 'compact']) {
    const svg = renderSvg(data, 'rdna-rocm', { layout });
    const [, x] = svg.match(new RegExp(`<text x="(\\d+)"[^>]*>${name}<`))!;
    const width = layout === 'wide' ? 1080 - 32 : 420 - 24;
    expect(Number(x) + name.length * 6.5).toBeLessThanOrEqual(width);
  }
});

test('a second card gets its own chart', () => {
  const data = artifact();
  data.targets.push({
    ...data.targets[0],
    id: 'rdna-rx9070xt-rocm',
    machine: { gpu: 'AMD Radeon RX 9070 XT' },
    models: data.targets[0].models.slice(0, 1),
  });
  const svg = renderSvg(data, 'rdna-rx9070xt-rocm');
  expect(svg).toContain('AMD Radeon RX 9070 XT');
  expect(svg).toContain('HIP / ROCm · Quick chat, 69 prompt tokens');
  expect(svg).toContain('1 MODEL<');
  expect(svg).not.toContain('Drafting on');
  expect(renderSvg(data, 'rdna-rocm')).toContain('Radeon AI PRO R9700');
});

test('unknown drafting settings never become bars', () => {
  for (const change of [
    (core: any) => {
      delete core.variants.mtp_off.zinc.speculative_decoding;
    },
    (core: any) => {
      core.variants.mtp_off.zinc.speculative_decoding.enabled = true;
    },
  ]) {
    const data = artifact();
    change(drafted(data));
    expect(collectRows(data, 'rdna-rocm').rows.map((row) => row.id)).toEqual(['plain']);
    expect(renderSvg(data, 'rdna-rocm')).not.toContain('Drafted Model');
  }
});

test('renderSvg keeps every bar and label inside the card', () => {
  const mixed = artifact();
  mixed.targets[0].models[0].provenance = { zinc: { version: 'aaa111' } };
  for (const data of [artifact(), mixed]) {
    for (const layout of ['wide', 'compact']) {
      for (const theme of ['light', 'dark']) {
        const svg = renderSvg(data, 'rdna-rocm', { layout, theme });
        const [, width, height] = svg.match(/viewBox="0 0 (\d+) (\d+)"/)!;
        const bars = [
          ...svg.matchAll(/<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/g),
        ];
        expect(bars.length).toBeGreaterThan(12);
        for (const [, x, y, w, h] of bars) {
          expect(Number(x) + Number(w)).toBeLessThanOrEqual(Number(width));
          expect(Number(y) + Number(h)).toBeLessThanOrEqual(Number(height));
        }
        for (const [, x, y] of svg.matchAll(/<text x="([\d.]+)" y="([\d.]+)"/g)) {
          expect(Number(x)).toBeLessThan(Number(width));
          expect(Number(y)).toBeLessThan(Number(height));
        }
      }
    }
  }
});

test('renderSvg rejects a target that is not in the artifact', () => {
  expect(() => renderSvg(artifact(), 'metal')).toThrow(/No target 'metal'/);
});

test('renderSvg names every ZINC build and date when rows come from more than one run', () => {
  const data = artifact();
  data.targets[0].models[0].provenance = { zinc: { version: 'aaa111' } };
  data.targets[0].models[0].generated_at = '2026-10-02T00:00:00Z';
  // A drafting-off rerun published beside an older drafting-on run.
  drafted(data).variants.mtp_off.provenance = { version: 'bbb222' };
  drafted(data).variants.mtp_off.measured_at = '2026-11-05T00:00:00Z';
  const svg = renderSvg(data, 'rdna-rocm');
  expect(svg).toContain('Mixed measurement dates and builds');
  expect(svg).toContain('[1] ZINC bbb222 · Nov 5, 2026');
  expect(svg).toContain('[2] ZINC abc123 · Sep 21, 2026');
  expect(svg).toContain('[3] ZINC aaa111 · Oct 2, 2026');
  expect(svg).toContain('Q4_0 · 69 → 96 tokens · [1, 2]');
  expect(svg).toContain('Q4_K_M · 69 → 96 tokens · [3]');
});

test('a source build is labelled by its recorded commit', () => {
  const source = (zinc: any) => {
    const data = artifact();
    data.targets[0].provenance.zinc = zinc;
    return collectRows(data, 'rdna-rocm').rows.map((row) => row.runs[0].source);
  };
  const commit = '10a53dfdb40fb0d625edc467dc644e0828ee4a39';
  expect(source({ version: 'zinc dev', commit })).toEqual([
    'ZINC 10a53dfdb40f · Sep 21, 2026',
    'ZINC 10a53dfdb40f · Sep 21, 2026',
  ]);
  expect(source({ version: 'zinc 8e4845c8f54e', commit })[0]).toBe(
    'ZINC 8e4845c8f54e · Sep 21, 2026',
  );
});
