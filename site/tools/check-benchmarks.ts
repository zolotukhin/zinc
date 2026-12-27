import assert from 'node:assert/strict';
import { mkdir } from 'node:fs/promises';
import { resolve, sep } from 'node:path';
import { chromium } from 'playwright';
import axe from 'axe-core';
import data from '../src/data/zinc-performance.json';
import inklingPrefill from '../src/data/inkling-rx9070xt-prefill.json';
import {
  formatDate,
  formatDuration,
  formatNumber,
  hasDraftingRuns,
  metric,
  pairAverages,
  pairNotes,
  pairsFor,
  phaseSeconds,
  phaseWork,
  scenarioOrder,
  speedup,
  tokenSpan,
} from '../src/lib/benchmark-view';

// Run against a dev or production-preview server. External services are blocked
// so this verifies the page and its local resources without analytics/network noise.
const dist = resolve(import.meta.dir, '../dist');
const server = process.env.BENCHMARK_BASE_URL
  ? null
  : Bun.serve({
      hostname: '127.0.0.1',
      port: 0,
      async fetch(request) {
        const pathname = decodeURIComponent(new URL(request.url).pathname);
        const filePath = resolve(dist, `.${pathname}${pathname.endsWith('/') ? 'index.html' : ''}`);
        if (!filePath.startsWith(`${dist}${sep}`))
          return new Response('Not found', { status: 404 });
        const file = Bun.file(filePath);
        return (await file.exists())
          ? new Response(file)
          : new Response('Not found', { status: 404 });
      },
    });
const base = process.env.BENCHMARK_BASE_URL ?? `http://127.0.0.1:${server!.port}`;
const screenshots = process.env.BENCHMARK_SCREENSHOTS;
const browser = await chromium.launch();
let views = 0;
try {
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    permissions: ['clipboard-read', 'clipboard-write'],
  });
  await context.route('**/*', (route) =>
    new URL(route.request().url()).origin === new URL(base).origin
      ? route.continue()
      : route.abort(),
  );
  const page = await context.newPage();
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  const response = await page.goto(`${base}/zinc/benchmarks/`);
  assert.equal(response?.status(), 200);
  await page.waitForSelector('[data-benchmarks][data-initialized="true"]');
  assert.equal(await page.locator('[data-benchmarks] h1').textContent(), 'Benchmarks');
  assert.equal(await page.locator('[data-bench-target-panel]:visible').count(), 1);

  // The page presents ZINC's own runs. Recorded prompts and replies are shown
  // verbatim and may name other software.
  assert.match(await page.title(), /^ZINC Benchmarks\b/);
  const ownText = await page.evaluate(() => {
    const copy = document.documentElement.cloneNode(true) as HTMLElement;
    copy
      .querySelectorAll('[data-benchmarks] .prompt, [data-benchmarks] .preview')
      .forEach((el) => el.remove());
    return copy.outerHTML;
  });
  assert.doesNotMatch(ownText, /llama\.?cpp|llama-server/i);

  const jsonResponse = await context.request.get(`${base}/zinc/benchmarks.json`);
  assert.equal(jsonResponse.status(), 200);
  assert.match(jsonResponse.headers()['content-type'], /application\/json/);
  assert.deepEqual(await jsonResponse.json(), data);
  const scripts = await page.locator('script[type="application/ld+json"]').allTextContents();
  const dataset = scripts
    .flatMap((script) => JSON.parse(script)['@graph'] ?? [])
    .find((item) => item['@type'] === 'Dataset');
  assert.equal(new URL(dataset.distribution.contentUrl).pathname, '/zinc/benchmarks.json');

  await page.getByRole('link', { name: 'Inkling 2 Mini RX 9070 XT follow-up' }).click();
  await page.getByRole('heading', { name: 'Inkling 2 Mini ROCm follow-up' }).waitFor();
  const followUp = page.getByRole('region', {
    name: 'Inkling 2 Mini ROCm follow-up',
    exact: true,
  });
  const followUpText = await followUp.innerText();
  assert.match(followUpText, /925\.37 tok\/s.*915\.74 tok\/s/s);
  const controllerRuns = inklingPrefill.experiments.filter(
    ({ change }) => change === 'Batched loop controllers',
  );
  assert.equal(controllerRuns.length, 2);
  for (const run of controllerRuns) {
    const incident = run.workloads.find(({ id }) => id === 'incident-long')!;
    assert.ok(followUpText.includes(`${formatNumber(incident.decode_tps[1], 2)} tok/s`));
  }
  const rawLink = await followUp
    .getByRole('link', { name: 'All four prompts, build IDs and GGUF hashes' })
    .getAttribute('href');
  const raw = await context.request.get(new URL(rawLink!, base).href);
  assert.equal(raw.status(), 200);
  assert.deepEqual(await raw.json(), inklingPrefill);

  for (const target of data.targets) {
    await page.locator(`[data-bench-target-tab="${target.id}"]`).click();
    const panel = page.locator(`[data-bench-target-panel="${target.id}"]`);
    assert.equal(await panel.isVisible(), true);
    // Machine, backend, commit and date lead every panel.
    const heading = await panel.locator('.panel-header').innerText();
    for (const text of [
      target.machine.gpu,
      target.machine.memory,
      target.machine.os,
      `${target.methodology.zinc_backend} backend`,
      target.provenance.zinc.commit.slice(0, 12),
      formatDate(target.generated_at),
    ])
      assert.ok(heading.includes(text), `${target.id}: ${text}`);
    for (const scenarioId of scenarioOrder) {
      const button = panel.locator(`[data-bench-scenario="${scenarioId}"]`);
      if ((await button.count()) === 0) continue;
      await button.click();
      const visible = panel.locator('[data-bench-scenario-panel]:visible');
      assert.equal(await visible.count(), 1);
      const pairs = pairsFor(target, scenarioId);
      const rows = pairs.flatMap((pair) => pair.runs.map((run) => run.row));
      const summary = pairAverages(pairs);
      for (const phase of ['prefill', 'decode'] as const) {
        const tile = visible.locator(`[data-summary="${phase}"]`);
        for (const mode of ['off', 'on'] as const) {
          const average = mode === 'off' || summary.both ? summary[mode][phase] : null;
          assert.deepEqual(
            await tile.locator(`[data-average="${mode}"]`).allInnerTexts(),
            average == null ? [] : [formatNumber(average)],
          );
        }
      }
      const promptTokens = tokenSpan(rows, 'prompt_tokens');
      assert.equal(
        (await visible.locator('[data-summary="tokens"] strong').innerText()).replace(/\s+/g, ' '),
        promptTokens ? `${promptTokens} → ${tokenSpan(rows, 'generated_tokens')} tokens` : '—',
      );
      // Drafting off and on have a legend wherever both are shown.
      assert.equal(
        await visible.locator('.legend').count(),
        pairs.some((pair) => pair.runs.length > 1) ? 1 : 0,
      );
      assert.deepEqual(
        await visible
          .locator('[data-bench-model]')
          .evaluateAll((cards) => cards.map((card) => card.getAttribute('data-bench-model'))),
        pairs.map((pair) => pair.model.id),
      );
      // Bars share one scale per phase across every model, drafting off and on.
      const scale = Object.fromEntries(
        (['prefill_tps', 'decode_tps'] as const).map((phase) => [
          phase,
          Math.max(...rows.map((row) => row.zinc?.[phase]?.median ?? 0)),
        ]),
      );
      for (const pair of pairs) {
        const card = visible.locator(`[data-bench-model="${pair.model.id}"]`);
        const notes = pairNotes(pair);
        const recorded = card.locator('[data-row-notes]');
        assert.equal(await recorded.count(), notes.length ? 1 : 0);
        if (notes.length) {
          const text = await recorded.innerText();
          for (const note of notes) assert.ok(text.includes(note.text));
          const notesAboveRates = await card.evaluate((model) => {
            const note = model.querySelector('[data-row-notes]');
            const phase = model.querySelector('[data-phase]');
            return (
              note != null &&
              phase != null &&
              note.getBoundingClientRect().bottom <= phase.getBoundingClientRect().top + 1
            );
          });
          assert.ok(notesAboveRates, 'row notes must appear above rates');
        }
        const factor = speedup(pair, 'decode_tps');
        assert.deepEqual(
          await card.locator('[data-speedup]').allInnerTexts(),
          factor == null ? [] : [`${factor.toFixed(2)}×`],
        );
        const badge = await card.locator('.drafting-badge').innerText();
        const drafted = pair.runs.find((run) => run.mode === 'on');
        assert.match(
          badge,
          drafted ? /^Drafts: (MTP|DSpark|block drafter)$/ : /^Measured with drafting off$/,
        );
        await card.locator('.row-evidence > summary').click();
        for (const { mode, row } of pair.runs) {
          for (const phase of ['prefill_tps', 'decode_tps'] as const) {
            const value = metric(row.zinc?.[phase]);
            const cell = card.locator(`[data-phase="${phase}"] [data-run="${mode}"]`);
            assert.equal(
              await cell.locator('[data-rate]').innerText(),
              value == null ? '—' : value.toFixed(1),
            );
            const work = phaseWork(row.zinc, phase);
            if (work) {
              const text = await cell.locator('.phase-work').innerText();
              assert.ok(text.startsWith(`${work.tokens} `), text);
              assert.ok(text.endsWith(` in ${formatDuration(work.seconds)}`), text);
            }
            const width = await cell
              .locator('.bar-fill')
              .evaluate((bar) => parseFloat((bar as HTMLElement).style.width));
            assert.ok(Math.abs(width - (100 * (value ?? 0)) / scale[phase]) < 0.01, `${width}%`);
          }
          assert.equal(
            await card.locator(`.total-time [data-run="${mode}"] [data-total]`).innerText(),
            formatDuration(phaseSeconds(row.zinc)),
          );
          const evidence = (label: string) =>
            card
              .locator('tbody tr')
              .filter({ has: page.getByRole('rowheader', { name: label, exact: true }) })
              .locator(`td[data-run="${mode}"]`);
          assert.equal(
            await evidence('Measured runs').innerText(),
            String(row.zinc?.decode_tps?.samples?.length ?? 'Not recorded'),
          );
          const ms = metric(row.zinc?.ms_per_token);
          assert.equal(
            await evidence('Decode time per token (ms)').innerText(),
            ms == null ? 'Not recorded' : ms.toFixed(1),
          );
          if (pair.model.server_kv_cache)
            assert.equal(
              await evidence('K/V cache').innerText(),
              pair.model.server_kv_cache.zinc ?? 'Not recorded',
            );
          if (mode === 'on')
            assert.equal(
              await evidence('Draft acceptance (%)').innerText(),
              formatNumber(metric(row.zinc.speculative_decoding.acceptance_pct)),
            );
        }
        assert.deepEqual(await card.locator('.evidence-body thead th').allInnerTexts(), [
          'Recorded metric',
          ...pair.runs.map((run) => `Drafting ${run.mode}`),
        ]);
        assert.equal(await card.locator('.preview').count(), pair.runs.length);
        assert.equal(
          await card.locator('.prompt code').textContent(),
          pair.runs[0].row.prompt ?? 'Not recorded',
        );
        await card.locator('.row-evidence > summary').click();
      }
      const url = new URL(page.url());
      assert.equal(url.hash, `#${target.id}`);
      assert.equal(url.searchParams.get('workload') ?? 'core', scenarioId);
      assert.equal(url.searchParams.has('mtp'), false);
      views++;
    }
  }

  // Shared URLs, history, invalid parameters, and the original #rdna links.
  await page.goto(`${base}/zinc/benchmarks/#rdna`);
  await page.waitForSelector('[data-benchmarks][data-initialized="true"]');
  assert.equal(await page.locator('[data-bench-target-panel="rdna"]').isVisible(), true);

  const draftingTarget = data.targets.find(hasDraftingRuns);
  assert.ok(draftingTarget, 'at least one published target has drafting measurements');
  // Links from when drafting had a switch still lead to their platform and workload.
  await page.goto(`${base}/zinc/benchmarks/?workload=context-long&mtp=on#${draftingTarget.id}`);
  await page.waitForSelector('[data-benchmarks][data-initialized="true"]');
  const amd = page.locator(`[data-bench-target-panel="${draftingTarget.id}"]`);
  assert.equal((await amd.locator('[data-run="off"]:visible').count()) > 0, true);
  assert.equal((await amd.locator('[data-run="on"]:visible').count()) > 0, true);
  assert.equal(
    await amd.locator('[data-bench-scenario="context-long"]').getAttribute('aria-pressed'),
    'true',
  );
  await amd.locator('[data-bench-scenario="core"]').click();
  await page.goBack();
  assert.equal(
    await amd.locator('[data-bench-scenario="context-long"]').getAttribute('aria-pressed'),
    'true',
  );
  await amd.locator('[data-bench-share]').click();
  assert.equal(await page.evaluate(() => navigator.clipboard.readText()), page.url());
  await page.goto(`${base}/zinc/benchmarks/?workload=invalid&mtp=invalid#invalid`);
  await page.waitForSelector('[data-benchmarks][data-initialized="true"]');
  assert.equal(await page.locator('[data-bench-target-panel]:visible').count(), 1);
  // Current targets and legacy AMD Vulkan targets are separate tablists: arrow
  // keys stay inside the focused list, and each list keeps one tab stop.
  const tabLists = page.locator('[role="tablist"]');
  assert.equal(await tabLists.count(), 2);
  const currentTabs = tabLists.first().locator('[data-bench-target-tab]');
  const legacyTabs = page.locator('.legacy-tabs [data-bench-target-tab]');
  await currentTabs.first().focus();
  await page.keyboard.press('End');
  assert.equal(await currentTabs.last().getAttribute('aria-selected'), 'true');
  await page.keyboard.press('Home');
  await page.keyboard.press('ArrowRight');
  assert.equal(await currentTabs.nth(1).getAttribute('aria-selected'), 'true');
  for (const list of await tabLists.all())
    assert.equal(await list.locator('[data-bench-target-tab][tabindex="0"]').count(), 1);
  assert.deepEqual(
    await legacyTabs.evaluateAll((tabs) =>
      tabs.map((tab) => tab.getAttribute('data-bench-target-tab')),
    ),
    ['rdna', 'rdna-rx9070xt'],
  );
  await legacyTabs.first().focus();
  await page.keyboard.press('ArrowRight');
  assert.equal(await legacyTabs.nth(1).getAttribute('aria-selected'), 'true');
  await page.keyboard.press('ArrowRight');
  assert.equal(await legacyTabs.first().getAttribute('aria-selected'), 'true');
  assert.match(
    await page.locator('[data-bench-target-panel="rdna"]').innerText(),
    /Legacy AMD path/,
  );

  // Every internal resource link resolves, including the rendered guide.
  const localLinks = await page
    .locator('[data-benchmarks] a[href^="/"]')
    .evaluateAll((links) => [
      ...new Set(links.map((link) => (link as HTMLAnchorElement).getAttribute('href')!)),
    ]);
  for (const href of localLinks)
    assert.equal((await context.request.get(new URL(href, base).href)).status(), 200, href);

  if (screenshots) await mkdir(screenshots, { recursive: true });
  await page.goto(`${base}/zinc/benchmarks/#rdna-rocm`);
  await page.waitForSelector('[data-benchmarks][data-initialized="true"]');
  await page.addScriptTag({ content: axe.source });
  for (const colorScheme of ['light', 'dark'] as const) {
    await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
    for (const width of [1440, 1024, 768, 390, 320]) {
      await page.setViewportSize({ width, height: 1000 });
      for (const target of data.targets) {
        await page.locator(`[data-bench-target-tab="${target.id}"]`).click();
        const current = page.locator(`[data-bench-target-panel="${target.id}"]`);
        // Coding review also exercises a row without an average (Metal).
        await current.locator('[data-bench-scenario="context-medium"]').click();
        const overflow = await page.evaluate(
          () => document.documentElement.scrollWidth > innerWidth,
        );
        assert.equal(overflow, false, `${target.id} ${width}px ${colorScheme}: page overflows`);
        if (screenshots && target.id === 'rdna-rocm' && [1440, 390].includes(width))
          await page.screenshot({
            path: `${screenshots}/${width}-${colorScheme}.png`,
            fullPage: true,
          });
        const panel = page.locator('[data-bench-target-panel]:visible');
        await panel.locator('.configuration > summary').click();
        await panel.locator('.row-evidence > summary:visible').first().click();
        assert.equal(
          await page.evaluate(() => document.documentElement.scrollWidth > innerWidth),
          false,
          `${target.id} ${width}px ${colorScheme}: expanded evidence overflows`,
        );
        const accessibility = await page.evaluate(async () =>
          (window as any).axe.run(document, {
            runOnly: { type: 'tag', values: ['wcag2a', 'wcag2aa', 'wcag21aa', 'best-practice'] },
          }),
        );
        assert.deepEqual(
          accessibility.violations.map((issue: any) => ({
            id: issue.id,
            nodes: issue.nodes.map((node: any) => ({
              target: node.target,
              reason: node.failureSummary,
            })),
          })),
          [],
          `${target.id} ${width}px ${colorScheme}: accessibility violations`,
        );
        if (screenshots && target.id === 'rdna-rocm' && width === 390)
          await page.screenshot({
            path: `${screenshots}/390-${colorScheme}-evidence.png`,
            fullPage: true,
          });
        await panel.locator('.configuration > summary').click();
        await panel.locator('.row-evidence > summary:visible').first().click();
      }
    }
  }
  assert.deepEqual(errors, []);

  const noJs = await browser.newContext({ javaScriptEnabled: false });
  const plain = await noJs.newPage();
  await plain.goto(`${base}/zinc/benchmarks/`);
  assert.equal(
    await plain.locator('[data-bench-target-panel]:visible').count(),
    data.targets.length,
  );
  assert.equal(await plain.locator('noscript .notice').isVisible(), true);
  await noJs.close();
  console.log(
    `Benchmarks verified: ${views} workload views with drafting off and on, exact fixture data, source details, links, sharing, keyboard controls, no-JS content, and 50 responsive/theme/accessibility layouts.`,
  );
} finally {
  await browser.close();
  server?.stop(true);
}
