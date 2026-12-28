#!/usr/bin/env bun
// Run on the Linux GPU test host. Owns one model server at a time.
//
// Qwen4's request slots must decode each request bit for bit as it decodes
// alone. Three servers answer the same N requests, which have different prompt
// lengths so the slots hold different histories:
//   solo     --parallel 1 at the slots' context and KV cache format, one
//            request at a time
//   serial   --parallel N with ZINC_QWEN4_SLOTS=serial, all N at once
//   batched  --parallel N, the default, all N at once
// Every server logs a hash of each decoded row's head input and of its scores
// from the head's compressed copy (ZINC_LOGITS_HASH). The serial and batched
// hash multisets must equal solo's, and every reply must equal solo's. Only the
// scores of a pass of more than eight rows may differ: another kernel makes them,
// and they only choose which rows of the head get exact logits. Slot
// servers run without other settings, so the serving policy alone must pick the
// context, the Q8 cache and no prompt cache; --kv-cache f32 checks the F32
// slots ZINC_KV_CACHE=f32 asks for instead.
//
// --sidecar attaches a NextN block, with which one request drafts, and two that
// decode together; a dflash.gguf beside the model drafts in its place. Serial
// must not draft, batched runs with ZINC_SLOT_MTP=0, and a fourth server drafts:
//   drafting --parallel N, the requests 150 ms apart, so that they decode alone
//            and together by turns
// Its replies must equal solo's too, and solo's row hashes must all be among
// its own, which also hold the rows of drafts that were rejected.
//
// --fill fills every slot at once: each prompt takes 85 to 95% of its slot's
// context, so all N caches are nearly full together, the case that needs the
// most device memory. It runs solo and batched only. Any server that logs a
// device allocation after the F16 weight cache took the memory left, or a
// scratch it could not make, fails.
//
// --turns runs two turns of N conversations long enough to leave a prompt
// checkpoint: the second turn resends each conversation with its reply and a
// follow-up, in reverse order, so each request must find the slot that holds
// its prefix. Solo prefills every request in full (ZINC_PROMPT_CACHE=0); the
// slot server must reuse a checkpoint for every second turn and still answer
// both turns as solo does, row for row. It runs solo and batched only.
//
// --conversations M runs M conversations, more than there are slots, that begin
// with the same instructions. Second turns come when other conversations have
// had the slots, and third turns come in pairs that go on from one
// conversation at the same time. Each must find what the server read before
// (checkReuse): its own turn in a slot or among the prompts set aside, a
// neighbor's in another slot, or the instructions.
//
// --lengths a,b,... gives each prompt's length in tokens, about, instead of
// the default set: for example prompts whose decode crosses a position where
// a kernel changes path, or prompts long enough to pause between two chunks
// while other requests decode. A long prompt is then still being read while
// the shorter ones' replies are written, so these ask for an essay, and
// --tokens (32, or 512 with --lengths) must let two replies overlap.
//
// --context gives each slot that many tokens instead of the default. The Q8
// slots share GPU memory for 262,144 positions: past it their K/V moves to
// system memory and back as requests come and go, which must not change a bit.
// On a card that the experts do not fit, they take turns in that memory too: a
// change of the passes needs this check there as well, or with
// ZINC_EXPERT_CACHE=6500 on a larger card, and with --sidecar, as only drafts fill
// passes of more than eight rows.
// --device-tokens lowers that number for the slot servers, so that short
// prompts are enough to make rows move.
//
// --vram-file names a file that reads as
// the device's used memory in bytes (amdgpu's mem_info_vram_used): each run
// then reports what its server held once ready and the most it reached.
import { spawn, execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import net from 'node:net';
import path from 'node:path';
import { once } from 'node:events';

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const hash = (value) => createHash('sha256').update(value).digest('hex');

export const maxSlots = 8; // kv_storage.qwen4_max_slots
const maxTokens = 2048; // of a reply
const sharedContext = 262144; // what each Q8 slot gets here without --context
const f32Budget = 98304; // kv_storage.qwen4_f32_slot_budget

/**
 * Each slot's context without --context. Q8 slots share their memory, and any
 * context would do; the servers get this one as -c. F32 slots split theirs
 * (main.zig qwen4SlotPlan).
 */
export function slotContext(slots, kv = 'q8') {
  return kv === 'q8' ? sharedContext : Math.floor(f32Budget / slots / 4096) * 4096;
}

export function parseArgs(argv) {
  const opts = {
    zinc: './zig-out/bin/zinc',
    slots: '4',
    kvCache: 'q8',
    fill: false,
    turns: false,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--fill' || argv[i] === '--turns') {
      opts[argv[i].slice(2)] = true;
      continue;
    }
    const key = {
      '--zinc': 'zinc',
      '--model': 'model',
      '--gpu': 'gpu',
      '--output': 'output',
      '--slots': 'slots',
      '--tokens': 'tokens',
      '--sidecar': 'sidecar',
      '--kv-cache': 'kvCache',
      '--vram-file': 'vramFile',
      '--lengths': 'lengths',
      '--context': 'context',
      '--device-tokens': 'deviceTokens',
      '--conversations': 'conversations',
    }[argv[i]];
    if (!key || !argv[i + 1] || argv[i + 1].startsWith('--'))
      throw new Error(
        'Use --model FILE --gpu DEVICE --output DIR [--zinc BIN --slots 2-8 --tokens N --kv-cache q8|f32 --fill|--turns|--conversations M --lengths A,B,... --context N --device-tokens N --sidecar FILE --vram-file FILE]',
      );
    opts[key] = argv[++i];
  }
  opts.gpu ??= process.env.ZINC_GPU;
  opts.slots = Number(opts.slots);
  opts.tokens = Number(opts.tokens ?? (opts.lengths === undefined ? 32 : 512));
  if (opts.lengths !== undefined) opts.lengths = opts.lengths.split(',').map(Number);
  for (const key of ['context', 'deviceTokens', 'conversations'])
    if (opts[key] !== undefined) opts[key] = Number(opts[key]);
  if (
    !opts.model ||
    !opts.gpu ||
    !opts.output ||
    !Number.isSafeInteger(opts.slots) ||
    opts.slots < 2 ||
    opts.slots > maxSlots ||
    !Number.isSafeInteger(opts.tokens) ||
    opts.tokens < 2 ||
    opts.tokens > maxTokens ||
    !['q8', 'f32'].includes(opts.kvCache) ||
    ![opts.context, opts.deviceTokens].every(
      (n) => n === undefined || (Number.isSafeInteger(n) && n >= 4096),
    ) ||
    [opts.fill, opts.turns, opts.conversations !== undefined].filter(Boolean).length > 1 ||
    (opts.conversations !== undefined &&
      !(
        Number.isSafeInteger(opts.conversations) &&
        opts.conversations > opts.slots &&
        opts.conversations <= 64
      )) ||
    (opts.lengths !== undefined &&
      (opts.fill ||
        opts.turns ||
        opts.conversations !== undefined ||
        opts.lengths.length !== opts.slots ||
        !opts.lengths.every((n) => Number.isSafeInteger(n) && n >= 30)))
  )
    throw new Error(
      'A model, GPU, fresh output directory, 2 to 8 slots, 2 to 2048 tokens, a q8 or f32 cache, at most one of --fill, --turns, --conversations (more than the slots, 64 at most) and --lengths, one length of 30 or more per slot, and at least 4096 tokens for --context and --device-tokens are required',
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

/** The most rows of a pass whose scores are the same words as those of a row alone. */
const sameScoresRows = 8;

/** A row's identity without the slot and pass it ran in. */
const rowKey = (r) => `${r.pos} ${r.token} ${r.x}`;

function multiset(rows) {
  const counts = new Map();
  for (const r of rows) counts.set(rowKey(r), (counts.get(rowKey(r)) ?? 0) + 1);
  return counts;
}

/**
 * Throws unless `rows` holds exactly `reference`'s row hashes, in any order;
 * with `rejected`, it may hold more: the rows of rejected drafts.
 */
export function compareHashes(name, reference, rows, rejected = false) {
  if (reference.length === 0) throw new Error(`${name}: the reference logged no row hashes`);
  const want = multiset(reference);
  const got = multiset(rows);
  let missing = 0;
  for (const [key, n] of want) missing += Math.max(0, n - (got.get(key) ?? 0));
  let extra = 0;
  for (const [key, n] of got) extra += Math.max(0, n - (want.get(key) ?? 0));
  if (missing || (extra && !rejected))
    throw new Error(
      `${name}: ${missing} of ${reference.length} solo row hashes missing, ${extra} unexpected`,
    );
  const scores = new Set(reference.map((r) => `${rowKey(r)} ${r.scores}`));
  const others = rows.filter(
    (r) =>
      r.rows <= sameScoresRows && want.has(rowKey(r)) && !scores.has(`${rowKey(r)} ${r.scores}`),
  );
  if (others.length)
    throw new Error(`${name}: ${others.length} rows have other scores than solo's`);
}

/**
 * Throws unless the run looks as its mode must: batched rows ran together,
 * serial and solo alone, and drafting did both, with one request's drafts and
 * with two requests'.
 */
export function checkPasses(name, rows, mode) {
  if (rows.length === 0) throw new Error(`${name}: the server logged no row hashes`);
  const widest = Math.max(0, ...rows.map((r) => r.rows));
  if (mode === 'batched' || mode === 'drafting') {
    if (widest < 2)
      throw new Error(`${name}: no row decoded in a batched pass; longer --tokens may overlap`);
  } else if (widest !== 1) throw new Error(`${name}: rows decoded together`);
  if (mode !== 'drafting') return;
  // Each pass logs its rows one after another. A verify's are all of one slot,
  // and a slot that drafts in a shared pass has two.
  let verifies = 0;
  let pairs = 0;
  for (let i = 0; i < rows.length; i += rows[i].rows) {
    const slots = new Set(rows.slice(i, i + rows[i].rows).map((r) => r.slot));
    if (rows[i].rows === slots.size) continue;
    if (slots.size > 1) pairs++;
    else verifies++;
  }
  if (!verifies || !pairs)
    throw new Error(`${name}: ${verifies} verifies and ${pairs} passes with several slots' drafts`);
}

/** Throws unless the replies' `mtp` results show drafting only where the mode drafts. */
export function checkDrafts(name, results, mode) {
  const cycles = results.reduce((sum, r) => sum + (r?.cycles ?? 0), 0);
  if (mode === 'drafting' ? cycles === 0 : cycles > 0)
    throw new Error(`${name}: ${cycles} drafting cycles`);
}

/**
 * Lines where a server allocated after the F16 weight cache took the memory
 * left, freed the cache to retry an allocation, or went without a scratch.
 */
export function memoryFallbacks(text) {
  return text
    .split('\n')
    .filter((line) =>
      /ran out of device memory|unavailable \(|out of memory|cached F16 weights for a device allocation/i.test(
        line,
      ),
    );
}

/** MiB the F16 weight cache held when it stopped for device memory, or null. A stop is by design. */
export function weightCacheFull(text) {
  const m = /F16 weight cache full at (\d+) MiB/.exec(text);
  return m ? +m[1] : null;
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

/** Tokens one padding sentence adds to a prompt with Qwen4's tokenizer. */
export const paddingTokens = 9;

/**
 * N prompts that each fill 85 to 95% of a `context`-token slot, the longest
 * first, so every slot's cache is nearly full at once and no two match.
 */
export function fillPrompts(n, context) {
  const topics = prompts(n).map((p) => p.split('.')[0]);
  return topics.map((head, i) => {
    const share = 0.95 - (0.1 * i) / Math.max(1, n - 1);
    const repeats = Math.floor((Math.floor(context * share) - 40) / paddingTokens);
    return `${head}.${' The weather was unremarkable that day.'.repeat(repeats)}`;
  });
}

/**
 * N conversations of about 3,000 to 13,000 tokens, each long enough that its
 * prefill leaves a checkpoint (a whole 2,048-token chunk 64 tokens short of
 * the end), in different lengths.
 */
export function turnPrompts(n) {
  return prompts(n).map(
    (p, i) =>
      `${p.split('.')[0]}.${' The weather was unremarkable that day.'.repeat(330 + i * 160)}`,
  );
}

/** Prompts of about `lengths` tokens each (30 at least, the opening alone). */
export function lengthPrompts(lengths) {
  const heads = prompts(lengths.length).map((p) =>
    p.split('.')[0].replace('a short paragraph', 'a long essay'),
  );
  return lengths.map(
    (n, i) =>
      `${heads[i]}.${' The weather was unremarkable that day.'.repeat(Math.max(0, Math.floor((n - 30) / paddingTokens)))}`,
  );
}

/**
 * N conversations that begin with the same instructions of about 4,500 tokens
 * and go on with 30 to 4,000 of their own, the last the longest.
 */
export function conversationPrompts(n) {
  const rules = Array.from(
    { length: 300 },
    (_, i) => `Rule ${i + 1}: keep to the facts and be brief.`,
  ).join(' ');
  const topics = prompts(8).map((p) => p.split('.')[0].replace('Write a', 'a'));
  return Array.from({ length: n }, (_, i) => [
    { role: 'system', content: `You are a careful writer. ${rules}` },
    {
      role: 'user',
      content: `Text ${i + 1}: write ${topics[i % topics.length]}.${' The weather was unremarkable that day.'.repeat(Math.round((440 * i) / (n - 1)))}`,
    },
  ]);
}

/** A conversation's next turn: what it said so far, the reply, and a follow-up. */
export function followUp(said, reply, next = 'Now say that in one sentence.') {
  return [
    ...(typeof said === 'string' ? [{ role: 'user', content: said }] : said),
    { role: 'assistant', content: reply ?? '' },
    { role: 'user', content: next },
  ];
}

/** Tokens per chunk of a prompt; a checkpoint lies behind whole ones. */
const chunkTokens = 2048;

/** The tokens of a prompt that its checkpoint holds: whole chunks, 64 short of the end. */
export const checkpointed = (tokens) =>
  Math.max(0, Math.floor((tokens - 64) / chunkTokens)) * chunkTokens;

/**
 * Throws unless a server that runs `conversations` found what it had read.
 * `turns` has a row { prompt, cached, after } for each reply, `after` the
 * number of the one whose prompt it goes on from. First turns must find the
 * instructions, two chunks, except the two that first read them.
 */
export function checkReuse(name, turns) {
  const cold = turns.filter((t) => t.after === undefined && t.cached < 2 * chunkTokens).length;
  if (cold > 2) throw new Error(`${name}: ${cold} conversations read the instructions themselves`);
  turns.forEach((t, i) => {
    if (t.after === undefined) return;
    const want = checkpointed(turns[t.after].prompt);
    if (t.cached < want)
      throw new Error(`${name}: reply ${i} read ${want - t.cached} of ${want} tokens again`);
  });
}

const reuseLine = /Reused (\d+)\/(\d+) prompt tokens/g;

/** The prompt checkpoint reuses a server logged, as [reused, prompt] token pairs. */
export function parseReuse(text) {
  return [...text.matchAll(reuseLine)].map((m) => [+m[1], +m[2]]);
}

const moveLine =
  /K\/V of (\d+) tokens moved to system memory, that of (\d+) back, (\d+) conversations dropped, in ([\d.]+) ms/g;

/** What the slots' memory pool logged: rows moved each way, and conversations it dropped. */
export function parseMoves(text) {
  const sum = { holds: 0, to_system: 0, to_device: 0, dropped: 0, ms: 0 };
  for (const m of text.matchAll(moveLine)) {
    sum.holds++;
    sum.to_system += +m[1];
    sum.to_device += +m[2];
    sum.dropped += +m[3];
    sum.ms += +m[4];
  }
  return sum;
}

const pauseLine = /(\d+) prompt tokens read, with (\d+) pauses for other requests/g;

/** The prompts a server read with pauses, as [tokens, pauses] pairs. */
export function parsePauses(text) {
  return [...text.matchAll(pauseLine)].map((m) => [+m[1], +m[2]]);
}

/**
 * The third turns of the conversations `texts` after `replies` to the first
 * two: every other conversation goes on in two ways at the same time.
 */
export function pairs(texts, replies) {
  const n = texts.length;
  const questions = ['Now say it in five words.', 'Now name its most important word.'];
  return texts.flatMap((text, i) =>
    i % 2 === 0
      ? []
      : questions.map((next) => ({
          after: n + i,
          messages: followUp(followUp(text, replies[i]), replies[n + i], next),
        })),
  );
}

function request(messages, tokens) {
  return {
    messages: typeof messages === 'string' ? [{ role: 'user', content: messages }] : messages,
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
  const kv = opts.kvCache;
  const context = opts.context ?? slotContext(opts.slots, kv);
  const probe = net.createServer();
  probe.listen(0, '127.0.0.1');
  await once(probe, 'listening');
  const port = probe.address().port;
  await new Promise((resolve, reject) =>
    probe.close((error) => (error ? reject(error) : resolve())),
  );
  const base = `http://127.0.0.1:${port}`;
  const texts = opts.fill
    ? fillPrompts(opts.slots, context)
    : opts.turns
      ? turnPrompts(opts.slots)
      : opts.conversations
        ? conversationPrompts(opts.conversations)
        : opts.lengths
          ? lengthPrompts(opts.lengths)
          : prompts(opts.slots);
  const report = {
    model: path.basename(model),
    slots: opts.slots,
    slot_context: context,
    device_tokens: opts.deviceTokens ?? null,
    kv_cache: kv,
    fill: opts.fill,
    turns: opts.turns,
    conversations: opts.conversations ?? null,
    tokens: opts.tokens,
    sidecar: Boolean(opts.sidecar),
    binary_sha256: hash(await readFile(binary)),
    runs: [],
  };
  let server;
  let serverClosed;
  let vramTimer;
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
  // solo: the plain one-slot decode, at the slots' context and cache format
  // (one slot at these contexts would otherwise resolve to F32), without
  // drafting or the prompt cache, which slots do not use either. The slot
  // servers name a format only for F32, which is not their default. Batched turns
  // off the drafter that lies beside the model or comes with --sidecar.
  const slotEnv = {
    ...(kv === 'f32' ? { ZINC_KV_CACHE: 'f32' } : {}),
    ...(opts.deviceTokens ? { ZINC_KV_DEVICE_TOKENS: String(opts.deviceTokens) } : {}),
  };
  const slotArgs = [
    '--parallel',
    String(opts.slots),
    ...(opts.context || kv === 'q8' ? ['-c', String(context)] : []),
  ];
  const modes = [
    {
      mode: 'solo',
      args: ['--parallel', '1', '-c', String(context)],
      env: { ZINC_MTP: '0', ZINC_PROMPT_CACHE: '0', ZINC_KV_CACHE: kv },
    },
    {
      mode: 'serial',
      args: slotArgs,
      env: { ZINC_QWEN4_SLOTS: 'serial', ...slotEnv },
    },
    {
      mode: 'batched',
      args: slotArgs,
      env: { ...slotEnv, ZINC_SLOT_MTP: '0' },
    },
    { mode: 'drafting', args: slotArgs, env: slotEnv },
  ].filter(
    (m) =>
      !((opts.fill || opts.turns || opts.conversations) && m.mode === 'serial') &&
      (opts.sidecar || m.mode !== 'drafting'),
  );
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
        'ZINC_KV_DEVICE_TOKENS',
        'ZINC_MTP_SIDECAR',
        'ZINC_SLOT_MTP',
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
        if (opts.vramFile) {
          const used = () => Number(readFileSync(opts.vramFile, 'utf8').trim()) / 2 ** 30;
          await sleep(2000);
          run.vram_held_gib = used();
          run.vram_peak_gib = run.vram_held_gib;
          vramTimer = setInterval(() => {
            run.vram_peak_gib = Math.max(run.vram_peak_gib, used());
          }, 200);
        }
        const asked = [];
        const cached = [];
        const drafts = [];
        const ask = (messages, i) =>
          call('/v1/chat/completions', request(messages, opts.tokens)).then((r) => {
            asked[i] = r.usage?.prompt_tokens ?? null;
            cached[i] = r.usage?.prompt_tokens_details?.cached_tokens ?? null;
            drafts[i] = r.mtp ?? null;
            return r.choices?.[0]?.message?.content ?? null;
          });
        const n = texts.length;
        const started = performance.now();
        if (mode === 'solo') {
          for (const [i, text] of texts.entries()) run.replies.push(await ask(text, i));
          if (opts.turns || opts.conversations)
            for (const [i, text] of texts.entries())
              run.replies.push(await ask(followUp(text, run.replies[i]), n + i));
          if (opts.conversations)
            for (const [k, t] of pairs(texts, run.replies).entries())
              run.replies.push(await ask(t.messages, 2 * n + k));
        } else {
          const apart = mode === 'drafting' ? 150 : 0;
          run.replies = await Promise.all(
            texts.map((text, i) => sleep(i * apart).then(() => ask(text, i))),
          );
          if (opts.turns || opts.conversations) {
            // Last conversation first, 100 ms apart, so admission order
            // differs from the first turn's.
            const second = [];
            for (let i = n - 1; i >= 0; i--) {
              second[i] = ask(followUp(texts[i], run.replies[i]), n + i);
              await sleep(100);
            }
            run.replies.push(...(await Promise.all(second)));
          }
          if (opts.conversations)
            run.replies.push(
              ...(await Promise.all(
                pairs(texts, run.replies).map((t, k) => ask(t.messages, 2 * n + k)),
              )),
            );
        }
        run.seconds = Math.round(performance.now() - started) / 1000;
        run.prompt_tokens = asked;
        run.cached_tokens = cached;
        run.mtp = drafts;
        console.log(`${mode}: ${run.replies.length} replies in ${run.seconds} s`);
      } finally {
        clearInterval(vramTimer);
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
      if (!diagnostics.includes(`KV cache: ${kv},`))
        throw new Error(`${mode}: the server did not use the ${kv} KV cache`);
      run.reused = parseReuse(diagnostics);
      if (opts.conversations && mode !== 'solo')
        checkReuse(
          mode,
          run.prompt_tokens.map((prompt, i) => ({
            prompt,
            cached: run.cached_tokens[i],
            after:
              i < texts.length
                ? undefined
                : i < 2 * texts.length
                  ? i - texts.length
                  : pairs(texts, run.replies)[i - 2 * texts.length].after,
          })),
        );
      if ((opts.turns || opts.conversations) && mode === 'solo' && run.reused.length)
        throw new Error('solo: reused a prompt checkpoint with ZINC_PROMPT_CACHE=0');
      if (opts.turns && mode !== 'solo') {
        const reusedAll = run.reused.length === opts.slots && run.reused.every(([r]) => r > 0);
        if (!reusedAll)
          throw new Error(
            `${mode}: ${run.reused.length} of ${opts.slots} second turns reused a checkpoint`,
          );
      }
      run.prefill_fit =
        /prefill chunks of \d+ tokens, fitted at load \(\d+ MiB were free\)/.exec(
          diagnostics,
        )?.[0] ?? null;
      run.memory_fallbacks = memoryFallbacks(diagnostics);
      run.weight_cache_full_mib = weightCacheFull(diagnostics);
      run.moves = parseMoves(diagnostics);
      run.pauses = parsePauses(diagnostics);
      if (run.memory_fallbacks.length)
        throw new Error(`${mode}: ${run.memory_fallbacks.length} device memory fallbacks logged`);
      if (mode !== 'solo') {
        const pass = mode === 'serial' ? 'one after another' : 'together';
        const want = `${opts.slots} request slots of ${context} tokens, ${kv} KV cache, decoded ${pass}`;
        if (!diagnostics.includes(want))
          throw new Error(`${mode}: the server did not report ${want}`);
        // ForwardCuda logs this when a prefill primes drafting.
        if (mode !== 'drafting' && diagnostics.includes('Qwen4 MTP enabled'))
          throw new Error(`${mode}: a slot primed drafting`);
      }
      checkDrafts(mode, run.mtp, mode);
      run.hashes = parseHashes(diagnostics);
      run.replies_sha256 = run.replies.map((reply) => hash(String(reply)));
    }
    const [solo, ...slots] = report.runs;
    checkPasses('solo', solo.hashes, 'solo');
    for (const run of slots) {
      checkPasses(run.mode, run.hashes, run.mode);
      compareReplies(run.mode, solo.replies, run.replies);
      compareHashes(run.mode, solo.hashes, run.hashes, run.mode === 'drafting');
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
        kv_cache: report.kv_cache,
        fill: report.fill,
        turns: report.turns,
        conversations: report.conversations,
        reused: report.runs.map((run) => run.reused ?? []),
        pauses: report.runs.map((run) => run.pauses ?? []),
        seconds: report.runs.map((run) => run.seconds),
        vram_gib: report.runs.map((run) =>
          run.vram_held_gib === undefined
            ? null
            : [run.vram_held_gib, run.vram_peak_gib].map((g) => Math.round(g * 100) / 100),
        ),
        row_hashes: report.runs.map((run) => run.row_hashes),
        mtp_cycles: report.runs.map((run) => run.mtp.reduce((n, r) => n + (r?.cycles ?? 0), 0)),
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
