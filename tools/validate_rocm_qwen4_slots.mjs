#!/usr/bin/env bun
// Run on the Linux GPU test host. Owns one model server at a time.
//
// Qwen4's request slots must decode each request bit for bit as it decodes
// alone. Three servers answer the same N requests, which have different prompt
// lengths so the slots hold different histories:
//   solo     --parallel 1 at the slots' context, one request at a time
//   serial   --parallel N with ZINC_QWEN4_SLOTS=serial, all N at once
//   batched  --parallel N, the default, all N at once
// Every server logs a hash of each decoded row's head input and 4-bit head
// scores (ZINC_LOGITS_HASH). The serial and batched hash multisets must equal
// solo's, and every reply must equal solo's. Slot servers run without other
// settings, so the serving policy alone must pick the context, the F32 cache,
// no drafting and no prompt cache; --sidecar attaches a NextN block to check
// that drafting stays off with one present.
import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';
import { once } from 'node:events';

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const hash = (value) => createHash('sha256').update(value).digest('hex');

export const slotBudget = 98304; // kv_storage.qwen4_slot_budget
export const maxSlots = 8; // kv_storage.qwen4_max_slots

/** Each slot's context when --parallel asks for `slots` (main.zig qwen4SlotContextLimit). */
export function slotContext(slots) {
  return Math.floor(slotBudget / slots / 4096) * 4096;
}

export function parseArgs(argv) {
  const opts = { zinc: './zig-out/bin/zinc', slots: '4', tokens: '32' };
  for (let i = 0; i < argv.length; i++) {
    const key = {
      '--zinc': 'zinc',
      '--model': 'model',
      '--gpu': 'gpu',
      '--output': 'output',
      '--slots': 'slots',
      '--tokens': 'tokens',
      '--sidecar': 'sidecar',
    }[argv[i]];
    if (!key || !argv[i + 1] || argv[i + 1].startsWith('--'))
      throw new Error(
        'Use --model FILE --gpu DEVICE --output DIR [--zinc BIN --slots 2-8 --tokens N --sidecar FILE]',
      );
    opts[key] = argv[++i];
  }
  opts.gpu ??= process.env.ZINC_GPU;
  opts.slots = Number(opts.slots);
  opts.tokens = Number(opts.tokens);
  if (
    !opts.model ||
    !opts.gpu ||
    !opts.output ||
    !Number.isSafeInteger(opts.slots) ||
    opts.slots < 2 ||
    opts.slots > maxSlots ||
    !Number.isSafeInteger(opts.tokens) ||
    opts.tokens < 2 ||
    opts.tokens > 256
  )
    throw new Error(
      'A model, GPU, fresh output directory, 2 to 8 slots and 2 to 256 tokens are required',
    );
  return opts;
}

const hashLine =
  /logits hash pos=(\d+) slot=(\d+) rows=(\d+) token=(\d+) x=([0-9a-f]{16}) scores=([0-9a-f]{16})/;

/** The logged row hashes, in order. */
export function parseHashes(text) {
  const rows = [];
  for (const line of text.split('\n')) {
    const m = hashLine.exec(line);
    if (m) rows.push({ pos: +m[1], slot: +m[2], rows: +m[3], token: +m[4], x: m[5], scores: m[6] });
  }
  return rows;
}

/** A row's identity without the slot and pass it ran in. */
const rowKey = (r) => `${r.pos} ${r.token} ${r.x} ${r.scores}`;

function multiset(rows) {
  const counts = new Map();
  for (const r of rows) counts.set(rowKey(r), (counts.get(rowKey(r)) ?? 0) + 1);
  return counts;
}

/** Throws unless `rows` holds exactly `reference`'s row hashes, in any order. */
export function compareHashes(name, reference, rows) {
  if (reference.length === 0) throw new Error(`${name}: the reference logged no row hashes`);
  const want = multiset(reference);
  const got = multiset(rows);
  let missing = 0;
  for (const [key, n] of want) missing += Math.max(0, n - (got.get(key) ?? 0));
  let extra = 0;
  for (const [key, n] of got) extra += Math.max(0, n - (want.get(key) ?? 0));
  if (missing || extra)
    throw new Error(
      `${name}: ${missing} of ${reference.length} solo row hashes missing, ${extra} unexpected`,
    );
}

/** Throws unless the run looks as its mode must: batched rows ran together, serial and solo alone. */
export function checkPasses(name, rows, mode) {
  if (rows.length === 0) throw new Error(`${name}: the server logged no row hashes`);
  const widest = Math.max(0, ...rows.map((r) => r.rows));
  if (mode === 'batched' && widest < 2)
    throw new Error(`${name}: no row decoded in a batched pass`);
  if (mode !== 'batched' && widest !== 1) throw new Error(`${name}: rows decoded together`);
}

/** Throws unless every reply equals solo's for the same prompt. */
export function compareReplies(name, reference, replies) {
  if (replies.length !== reference.length) throw new Error(`${name}: missing replies`);
  replies.forEach((reply, i) => {
    if (reply !== reference[i]) throw new Error(`${name}: reply ${i} differs from solo`);
  });
}

/**
 * N prompts of clearly different lengths, so each slot holds its own history.
 * The first stays under 32 tokens with the chat template, where the server's
 * prefill routing once depended on the slot count.
 */
export function prompts(n) {
  const topics = [
    'rivers',
    'bridges',
    'volcanoes',
    'lighthouses',
    'glaciers',
    'deserts',
    'orchards',
    'harbors',
  ];
  return Array.from({ length: n }, (_, i) => {
    const padding = ' The weather was unremarkable that day.'.repeat(i * 60);
    return `Write a short paragraph about ${topics[i]}.${padding}`;
  });
}

function request(content, tokens) {
  return {
    messages: [{ role: 'user', content }],
    max_tokens: tokens,
    stream: false,
    temperature: 0,
    enable_thinking: false,
  };
}

export async function validate(opts) {
  if (process.platform !== 'linux')
    throw new Error('Run this model-loading validator on the Linux GPU test host');
  const output = path.resolve(opts.output);
  await mkdir(output, { mode: 0o700 }); // fresh directory; never overwrite an earlier run
  const binary = path.resolve(opts.zinc);
  const model = path.resolve(opts.model);
  const context = slotContext(opts.slots);
  const probe = net.createServer();
  probe.listen(0, '127.0.0.1');
  await once(probe, 'listening');
  const port = probe.address().port;
  await new Promise((resolve, reject) =>
    probe.close((error) => (error ? reject(error) : resolve())),
  );
  const base = `http://127.0.0.1:${port}`;
  const texts = prompts(opts.slots);
  const report = {
    model: path.basename(model),
    slots: opts.slots,
    slot_context: context,
    tokens: opts.tokens,
    sidecar: Boolean(opts.sidecar),
    binary_sha256: hash(await readFile(binary)),
    runs: [],
  };
  let server;
  let serverClosed;
  let interrupted = false;
  async function stop() {
    if (!server) return;
    const child = server;
    if (child.exitCode === null && child.signalCode === null) child.kill('SIGTERM');
    let timer;
    await Promise.race([
      serverClosed,
      new Promise((resolve) => {
        timer = setTimeout(resolve, 15000);
      }),
    ]);
    clearTimeout(timer);
    if (child.exitCode === null && child.signalCode === null) {
      child.kill('SIGKILL');
      await serverClosed;
    }
  }
  const onSignal = () => {
    interrupted = true;
    void stop();
  };
  process.on('SIGINT', onSignal);
  process.on('SIGTERM', onSignal);
  async function call(route, payload, timeout = 900000) {
    if (interrupted) throw new Error('Interrupted');
    const response = await fetch(base + route, {
      method: payload ? 'POST' : 'GET',
      headers: { 'content-type': 'application/json' },
      body: payload ? JSON.stringify(payload) : undefined,
      signal: AbortSignal.timeout(timeout),
    });
    if (!response.ok) throw new Error(`API check failed with HTTP ${response.status}`);
    return response.json();
  }
  // solo: the plain one-slot decode, at the slots' context (so the F32 cache)
  // and without drafting or the prompt cache, which slots do not use either.
  const modes = [
    {
      mode: 'solo',
      args: ['--parallel', '1', '-c', String(context)],
      env: { ZINC_MTP: '0', ZINC_PROMPT_CACHE: '0' },
    },
    {
      mode: 'serial',
      args: ['--parallel', String(opts.slots)],
      env: { ZINC_QWEN4_SLOTS: 'serial' },
    },
    { mode: 'batched', args: ['--parallel', String(opts.slots)], env: {} },
  ];
  try {
    for (const { mode, args, env } of modes) {
      if (interrupted) throw new Error('Interrupted');
      for (const name of ['zinc', 'llama-server', 'llama-cli', 'llama-bench']) {
        try {
          execFileSync('pgrep', ['-x', name], { stdio: 'ignore' });
          throw new Error('A GPU process is already running');
        } catch (error) {
          if (error.status !== 1)
            throw new Error('GPU preflight failed; inspect existing workloads');
        }
      }
      const logPath = path.join(output, `server-${mode}.log`);
      const logFile = Bun.file(logPath);
      const log = logFile.writer();
      const inherited = { ...process.env };
      for (const key of [
        'ZINC_MTP',
        'ZINC_PROMPT_CACHE',
        'ZINC_QWEN4_SLOTS',
        'ZINC_KV_CACHE',
        'ZINC_MTP_SIDECAR',
      ])
        delete inherited[key];
      server = spawn(binary, ['-m', model, '-d', '0', '-p', String(port), ...args], {
        env: {
          ...inherited,
          ROCR_VISIBLE_DEVICES: opts.gpu,
          ZINC_LOGITS_HASH: '1',
          ...(opts.sidecar ? { ZINC_MTP_SIDECAR: path.resolve(opts.sidecar) } : {}),
          ...env,
        },
        stdio: ['ignore', 'pipe', 'pipe'],
      });
      const child = server;
      serverClosed = once(child, 'close').catch(() => {});
      const writeLog = (chunk) => {
        try {
          log.write(chunk);
        } catch {
          interrupted = true;
          void stop();
        }
      };
      child.stdout.on('data', writeLog);
      child.stderr.on('data', writeLog);
      const run = { mode, replies: [] };
      report.runs.push(run);
      try {
        let health;
        for (let i = 0; i < 300; i++) {
          if (interrupted || !child.pid || child.exitCode !== null || child.signalCode !== null)
            throw new Error(`${mode}: server exited during startup`);
          try {
            health = await call('/health', undefined, 2000);
          } catch {
            /* startup */
          }
          if (health) break;
          await sleep(1000);
        }
        if (!health) throw new Error(`${mode}: server startup check failed`);
        if (health.context_length !== context)
          throw new Error(`${mode}: slots hold ${health.context_length} tokens, not ${context}`);
        const ask = (text) =>
          call('/v1/chat/completions', request(text, opts.tokens)).then(
            (r) => r.choices?.[0]?.message?.content ?? null,
          );
        if (mode === 'solo') for (const text of texts) run.replies.push(await ask(text));
        else run.replies = await Promise.all(texts.map(ask));
        console.log(`${mode}: ${run.replies.length} replies`);
      } finally {
        await stop();
        await log.end();
        run.owned_server_stopped =
          !child.pid || child.exitCode !== null || child.signalCode !== null;
      }
      const diagnostics = await logFile.text();
      if (
        /\[rocm_shim\].*(?:error|failed|invalid|exceed)|illegal memory|Tensile host|panic/i.test(
          diagnostics,
        )
      )
        throw new Error(`${mode}: GPU diagnostics failed`);
      if (mode !== 'solo') {
        const pass = mode === 'batched' ? 'together' : 'one after another';
        if (
          !diagnostics.includes(`${opts.slots} request slots of ${context} tokens, decoded ${pass}`)
        )
          throw new Error(
            `${mode}: the server did not report ${opts.slots} slots of ${context} tokens decoded ${pass}`,
          );
        // ForwardCuda logs this when a prefill primes drafting.
        if (diagnostics.includes('Qwen4 MTP enabled'))
          throw new Error(`${mode}: a slot primed drafting`);
      }
      run.hashes = parseHashes(diagnostics);
      run.replies_sha256 = run.replies.map((reply) => hash(String(reply)));
    }
    const [solo, ...slots] = report.runs;
    checkPasses('solo', solo.hashes, 'solo');
    for (const run of slots) {
      checkPasses(run.mode, run.hashes, run.mode);
      compareReplies(run.mode, solo.replies, run.replies);
      compareHashes(run.mode, solo.hashes, run.hashes);
    }
    report.status = 'passed';
    return report;
  } catch (error) {
    report.status = 'failed';
    report.error = String(error?.message ?? error);
    throw error;
  } finally {
    await stop();
    process.off('SIGINT', onSignal);
    process.off('SIGTERM', onSignal);
    for (const run of report.runs) {
      run.row_hashes = run.hashes?.length ?? 0;
      delete run.hashes;
      delete run.replies; // the hashes above keep the evidence without the text
    }
    await writeFile(path.join(output, 'result.json'), JSON.stringify(report, null, 2) + '\n', {
      mode: 0o600,
    });
  }
}

if (import.meta.main) {
  try {
    if (!globalThis.Bun || !Bun.semver.satisfies(Bun.version, '>=1.4.4'))
      throw new Error('Bun 1.4.4 or newer is required');
    const report = await validate(parseArgs(process.argv.slice(2)));
    console.log(
      JSON.stringify({
        status: report.status,
        slots: report.slots,
        slot_context: report.slot_context,
        row_hashes: report.runs.map((run) => run.row_hashes),
        bit_identical_to_solo: true,
      }),
    );
  } catch (error) {
    console.error(
      `Qwen4 slot validation failed (${error?.message ?? error}); inspect the private server logs and result.json. Run with --model FILE --gpu DEVICE --output FRESH_DIR.`,
    );
    process.exitCode = 1;
  }
}
