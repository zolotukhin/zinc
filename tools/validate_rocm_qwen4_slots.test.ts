import { expect, test } from 'bun:test';
import {
  checkDrafts,
  checkPasses,
  checkpointed,
  checkReuse,
  compareHashes,
  compareReplies,
  conversationPrompts,
  fillPrompts,
  lengthPrompts,
  followUp,
  memoryFallbacks,
  weightCacheFull,
  paddingTokens,
  pairs,
  parseArgs,
  parseHashes,
  parseMoves,
  parsePauses,
  parseReuse,
  prompts,
  slotContext,
  turnPrompts,
} from './validate_rocm_qwen4_slots.mjs';

const line = (pos: number, slot: number, rows: number, token: number, x: string, scores: string) =>
  `info(cuda_fwd): logits hash pos=${pos} slot=${slot} rows=${rows} token=${token} x=${x} scores=${scores}`;

test('Q8 slots share their memory, and F32 slots split theirs, rounded down to 4096', () => {
  const n = [2, 3, 4, 5, 6, 7, 8];
  expect(n.map((s) => slotContext(s))).toEqual(n.map(() => 262144));
  expect(n.map((s) => slotContext(s, 'f32'))).toEqual([
    49152, 32768, 24576, 16384, 16384, 12288, 12288,
  ]);
});

test('model-loading validator requires explicit inputs and 2 to 8 slots', () => {
  const args = ['--model', 'model.gguf', '--gpu', 'selected-device', '--output', 'fresh-results'];
  expect(parseArgs(args).slots).toBe(4);
  expect(parseArgs(args).kvCache).toBe('q8');
  expect(parseArgs(args).fill).toBe(false);
  expect(parseArgs([...args, '--kv-cache', 'f32']).kvCache).toBe('f32');
  expect(parseArgs([...args, '--fill', '--slots', '2']).fill).toBe(true);
  expect(parseArgs([...args, '--turns']).turns).toBe(true);
  expect(parseArgs([...args, '--context', '65536']).context).toBe(65536);
  expect(parseArgs([...args, '--device-tokens', '32768']).deviceTokens).toBe(32768);
  expect(() => parseArgs([...args, '--context', '100'])).toThrow();
  expect(() => parseArgs([...args, '--fill', '--turns'])).toThrow();
  expect(parseArgs([...args, '--conversations', '12']).conversations).toBe(12);
  expect(() => parseArgs([...args, '--conversations', '4'])).toThrow();
  expect(() => parseArgs([...args, '--conversations', '65'])).toThrow();
  expect(() => parseArgs([...args, '--conversations', '12', '--turns'])).toThrow();
  expect(() => parseArgs([...args, '--conversations', '12', '--lengths', '40,50,60,70'])).toThrow();
  expect(parseArgs([...args, '--slots', '2', '--lengths', '1960,70000']).lengths).toEqual([
    1960, 70000,
  ]);
  expect(() => parseArgs([...args, '--slots', '2', '--lengths', '1960'])).toThrow();
  expect(() => parseArgs([...args, '--slots', '2', '--lengths', '10,70000'])).toThrow();
  expect(() => parseArgs([...args, '--slots', '2', '--lengths', '1960,70000', '--fill'])).toThrow();
  expect(() => parseArgs([...args, '--kv-cache', 'q4'])).toThrow();
  expect(parseArgs([...args, '--vram-file', 'used']).vramFile).toBe('used');
  expect(parseArgs([...args, '--slots', '8']).slots).toBe(8);
  expect(parseArgs([...args, '--sidecar', 'mtp.gguf']).sidecar).toBe('mtp.gguf');
  expect(() => parseArgs([...args, '--slots', '1'])).toThrow();
  expect(() => parseArgs([...args, '--slots', '9'])).toThrow();
  expect(() => parseArgs([...args, '--tokens', '1'])).toThrow();
  expect(() => parseArgs([...args, '--tokens', '2049'])).toThrow();
  expect(parseArgs(args).tokens).toBe(32);
  expect(parseArgs([...args, '--lengths', '40,50,60,70']).tokens).toBe(512);
  expect(parseArgs([...args, '--lengths', '40,50,60,70', '--tokens', '64']).tokens).toBe(64);
  expect(() => parseArgs([...args, '--model'])).toThrow();
  expect(() => parseArgs(['--gpu', 'selected-device', '--output', 'fresh-results'])).toThrow();
});

test('row hashes parse from server logs and compare as multisets', () => {
  const a = 'aaaaaaaaaaaaaaaa';
  const b = 'bbbbbbbbbbbbbbbb';
  const solo = parseHashes(
    ['noise', line(10, 0, 1, 7, a, b), line(11, 0, 1, 8, b, a), line(40, 0, 1, 9, a, a)].join('\n'),
  );
  expect(solo).toHaveLength(3);
  expect(solo[0]).toEqual({ pos: 10, slot: 0, rows: 1, token: 7, x: a, scores: b });
  // The same rows from other slots, in another order and in a batched pass, match.
  const batched = parseHashes(
    [line(40, 2, 2, 9, a, a), line(10, 1, 2, 7, a, b), line(11, 1, 1, 8, b, a)].join('\n'),
  );
  expect(() => compareHashes('batched', solo, batched)).not.toThrow();
  const changed = parseHashes(
    [line(40, 2, 2, 9, a, a), line(10, 1, 2, 7, b, b), line(11, 1, 1, 8, b, a)].join('\n'),
  );
  expect(() => compareHashes('batched', solo, changed)).toThrow(
    '1 of 3 solo row hashes missing, 1 unexpected',
  );
  // Scores count too, but not those of a pass of more than eight rows.
  const scored = (rows: number) =>
    parseHashes(
      [line(40, 2, 2, 9, a, a), line(10, 1, rows, 7, a, a), line(11, 1, 1, 8, b, a)].join('\n'),
    );
  expect(() => compareHashes('batched', solo, scored(8))).toThrow('1 rows have other scores');
  expect(() => compareHashes('batched', solo, scored(9))).not.toThrow();
  expect(() => compareHashes('batched', solo, batched.slice(1))).toThrow('missing');
  expect(() => compareHashes('batched', [], batched)).toThrow('no row hashes');
  // A drafting run also logs the rows of rejected drafts, but misses none.
  const rejected = parseHashes(line(12, 0, 3, 5, b, b));
  expect(() => compareHashes('drafting', solo, [...batched, ...rejected], true)).not.toThrow();
  expect(() => compareHashes('batched', solo, [...batched, ...rejected])).toThrow('1 unexpected');
  expect(() => compareHashes('drafting', solo, [...changed, ...rejected], true)).toThrow(
    '1 of 3 solo row hashes missing',
  );
});

test('a batched run must show a batched pass and the others none', () => {
  const a = 'aaaaaaaaaaaaaaaa';
  const single = parseHashes(line(1, 0, 1, 1, a, a));
  const pair = parseHashes([line(1, 0, 2, 1, a, a), line(1, 1, 2, 1, a, a)].join('\n'));
  expect(() => checkPasses('batched', pair, 'batched')).not.toThrow();
  expect(() => checkPasses('batched', single, 'batched')).toThrow('batched pass');
  expect(() => checkPasses('serial', single, 'serial')).not.toThrow();
  expect(() => checkPasses('serial', pair, 'serial')).toThrow('together');
  expect(() => checkPasses('serial', [], 'serial')).toThrow('no row hashes');
  expect(() => checkPasses('batched', [], 'batched')).toThrow('no row hashes');
  const verify = parseHashes([line(1, 1, 2, 1, a, a), line(2, 1, 2, 1, a, a)].join('\n'));
  // Two requests of which one drafts, then both.
  const drafts = parseHashes(
    [
      ...[line(1, 0, 3, 1, a, a), line(2, 0, 3, 1, a, a), line(1, 1, 3, 1, a, a)],
      ...[0, 1].flatMap((slot) => [line(3, slot, 4, 1, a, a), line(4, slot, 4, 1, a, a)]),
    ].join('\n'),
  );
  const mixed = [...single, ...pair, ...verify, ...drafts];
  expect(() => checkPasses('drafting', mixed, 'drafting')).not.toThrow();
  expect(() => checkPasses('drafting', [...pair, ...verify], 'drafting')).toThrow(
    '1 verifies and 0',
  );
  expect(() => checkPasses('drafting', [...pair, ...drafts], 'drafting')).toThrow(
    '0 verifies and 2',
  );
  expect(() => checkPasses('drafting', single, 'drafting')).toThrow('batched pass');
});

test('only the drafting run may report drafting cycles, and it must', () => {
  const drafted = { cycles: 3 };
  const shared = { cycles: 0 };
  expect(() => checkDrafts('drafting', [drafted, shared], 'drafting')).not.toThrow();
  expect(() => checkDrafts('drafting', [shared, null], 'drafting')).toThrow('0 drafting cycles');
  expect(() => checkDrafts('batched', [shared, null], 'batched')).not.toThrow();
  expect(() => checkDrafts('batched', [drafted], 'batched')).toThrow('3 drafting cycles');
});

test('replies must equal solo for each prompt, and prompts differ in length', () => {
  expect(() => compareReplies('serial', ['x', 'y'], ['x', 'y'])).not.toThrow();
  expect(() => compareReplies('serial', ['x', 'y'], ['x', 'z'])).toThrow('reply 1');
  expect(() => compareReplies('serial', ['x', 'y'], ['x'])).toThrow('missing');
  const texts = prompts(8);
  expect(new Set(texts.map((t) => t.length)).size).toBe(8);
});

test('fill prompts take 85 to 95% of each slot and differ', () => {
  for (const [n, context] of [
    [2, 131072],
    [4, 65536],
    [8, 32768],
  ]) {
    const texts = fillPrompts(n, context);
    expect(texts).toHaveLength(n);
    expect(new Set(texts.map((t) => t.length)).size).toBe(n);
    // About paddingTokens per sentence, plus the ~30-token opening and template.
    const tokens = texts.map((t) => (t.split('.').length - 2) * paddingTokens + 30);
    expect(Math.max(...tokens)).toBeLessThanOrEqual(0.95 * context);
    expect(Math.min(...tokens)).toBeGreaterThan(0.84 * context);
  }
});

test('device memory fallbacks are found in a server log', () => {
  const log = [
    'info(cuda_fwd): Qwen4: prefill chunks of 4096 tokens, fitted at load (900 MiB were free)',
    'warning(buffer): device allocation of 64 KiB after the F16 weight cache ran out of device memory',
    'warning(cuda_fwd): FITQ scratch for 4096 tokens unavailable (OutOfMemory)',
  ].join('\n');
  expect(memoryFallbacks(log)).toHaveLength(2);
  expect(memoryFallbacks('info(cuda_fwd): KV cache: q8, 1 bytes')).toHaveLength(0);
  const evicted =
    'warning(cuda_fwd): freeing 3348 MiB of cached F16 weights for a device allocation';
  expect(memoryFallbacks(evicted)).toHaveLength(1);
  // The cache stopping for memory is by design, not a fallback.
  const full =
    'info(cuda_fwd): F16 weight cache full at 3348 MiB: device memory is short, so further weights convert on each use';
  expect(memoryFallbacks(full)).toHaveLength(0);
  expect(weightCacheFull(full)).toBe(3348);
  expect(weightCacheFull(log)).toBeNull();
});

test('second turns resend each conversation long enough to leave a checkpoint', () => {
  const texts = turnPrompts(8);
  expect(new Set(texts.map((t) => t.length)).size).toBe(8);
  // About paddingTokens per sentence: the shortest passes one 2,048-token
  // chunk plus 64, the longest fits the 32,768-token slots of N = 8.
  const tokens = texts.map((t) => (t.split('.').length - 2) * paddingTokens + 30);
  expect(Math.min(...tokens)).toBeGreaterThan(2048 + 64 + 500);
  expect(Math.max(...tokens)).toBeLessThan(32768 / 2);
  expect(followUp('q', 'a').map((m) => m.role)).toEqual(['user', 'assistant', 'user']);
  expect(followUp('q', null)[1].content).toBe('');
});

test('checkpoint reuses are read from a server log', () => {
  const log = [
    'info(cuda_fwd): Reused 6144/7012 prompt tokens from a recurrent checkpoint',
    'noise',
    'info(cuda_fwd): Reused 2048/3101 prompt tokens from a recurrent checkpoint',
  ].join('\n');
  expect(parseReuse(log)).toEqual([
    [6144, 7012],
    [2048, 3101],
  ]);
  expect(parseReuse('nothing')).toEqual([]);
});

test('prompts of given lengths come out near them', () => {
  const texts = lengthPrompts([30, 1950, 70000]);
  const tokens = texts.map((t) => (t.split('.').length - 2) * paddingTokens + 30);
  expect(tokens[0]).toBe(30);
  for (const [i, n] of [1950, 70000].entries()) {
    expect(tokens[i + 1]).toBeLessThanOrEqual(n);
    expect(tokens[i + 1]).toBeGreaterThan(n - paddingTokens);
  }
});

test('prompts that paused are read from the server log', () => {
  const log = [
    'info(cuda_serve): request 3: 70012 prompt tokens read, with 5 pauses for other requests',
    'info(cuda_serve): request 1: 110034 prompt tokens read, with 12 pauses for other requests',
  ].join('\n');
  expect(parsePauses(log)).toEqual([
    [70012, 5],
    [110034, 12],
  ]);
  expect(parsePauses('Reused 2048/3101 prompt tokens')).toEqual([]);
});

test('rows the slot pool moved are read from its log lines', () => {
  const log = [
    'info(forward): Qwen4: slot 2 has memory for 49152 tokens: the K/V of 32768 tokens moved to system memory, that of 0 back, 0 conversations dropped, in 81.4 ms; the slots use 396 MiB of system memory',
    'info(forward): Qwen4: slot 0 has memory for 16384 tokens: the K/V of 16384 tokens moved to system memory, that of 16384 back, 1 conversations dropped, in 60.1 ms; the slots use 396 MiB of system memory',
  ].join('\n');
  expect(parseMoves(log)).toEqual({
    holds: 2,
    to_system: 49152,
    to_device: 16384,
    dropped: 1,
    ms: 141.5,
  });
  expect(parseMoves('').holds).toBe(0);
});

test('conversations begin alike and go on in different ways', () => {
  const texts = conversationPrompts(12);
  expect(new Set(texts.map((t) => t[0].content)).size).toBe(1);
  expect(new Set(texts.map((t) => t[1].content)).size).toBe(12);
  const replies = Array.from({ length: 24 }, (_, i) => `reply ${i}`);
  const third = pairs(texts, replies);
  expect(third).toHaveLength(12);
  expect(third.map((t) => t.after)).toEqual([13, 13, 15, 15, 17, 17, 19, 19, 21, 21, 23, 23]);
  expect(third[0].messages.slice(0, 5)).toEqual(third[1].messages.slice(0, 5));
  expect(third[0].messages.map((m) => m.content).slice(2, 5)).toEqual([
    'reply 1',
    'Now say that in one sentence.',
    'reply 13',
  ]);
  expect(third[0].messages).toHaveLength(6);
  expect(third[0].messages[5]).not.toEqual(third[1].messages[5]);
});

test('every turn must find what the server read before it', () => {
  expect([63, 2111, 2112, 8000].map(checkpointed)).toEqual([0, 0, 2048, 6144]);
  const first = (cached: number) => ({ prompt: 5000, cached, after: undefined });
  const good = [first(0), first(0), first(4096), { prompt: 5100, cached: 4096, after: 2 }];
  expect(() => checkReuse('batched', good)).not.toThrow();
  expect(() => checkReuse('batched', [...good, first(0)])).toThrow('3 conversations read');
  expect(() => checkReuse('batched', [...good, { prompt: 5100, cached: 2048, after: 0 }])).toThrow(
    'reply 4 read 2048 of 4096 tokens again',
  );
});
