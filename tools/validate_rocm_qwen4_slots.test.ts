import { expect, test } from 'bun:test';
import {
  checkPasses,
  compareHashes,
  compareReplies,
  parseArgs,
  parseHashes,
  prompts,
  slotContext,
} from './validate_rocm_qwen4_slots.mjs';

const line = (pos: number, slot: number, rows: number, token: number, x: string, scores: string) =>
  `info(cuda_fwd): logits hash pos=${pos} slot=${slot} rows=${rows} token=${token} x=${x} scores=${scores}`;

test('slot contexts split the F32 budget, rounded down to 4096', () => {
  expect([2, 3, 4, 5, 6, 7, 8].map(slotContext)).toEqual([
    49152, 32768, 24576, 16384, 16384, 12288, 12288,
  ]);
});

test('model-loading validator requires explicit inputs and 2 to 8 slots', () => {
  const args = ['--model', 'model.gguf', '--gpu', 'selected-device', '--output', 'fresh-results'];
  expect(parseArgs(args).slots).toBe(4);
  expect(parseArgs([...args, '--slots', '8']).slots).toBe(8);
  expect(parseArgs([...args, '--sidecar', 'mtp.gguf']).sidecar).toBe('mtp.gguf');
  expect(() => parseArgs([...args, '--slots', '1'])).toThrow();
  expect(() => parseArgs([...args, '--slots', '9'])).toThrow();
  expect(() => parseArgs([...args, '--tokens', '1'])).toThrow();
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
    [line(40, 2, 2, 9, a, a), line(10, 1, 2, 7, a, a), line(11, 1, 1, 8, b, a)].join('\n'),
  );
  expect(() => compareHashes('batched', solo, changed)).toThrow(
    '1 of 3 solo row hashes missing, 1 unexpected',
  );
  expect(() => compareHashes('batched', solo, batched.slice(1))).toThrow('missing');
  expect(() => compareHashes('batched', [], batched)).toThrow('no row hashes');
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
});

test('replies must equal solo for each prompt, and prompts differ in length', () => {
  expect(() => compareReplies('serial', ['x', 'y'], ['x', 'y'])).not.toThrow();
  expect(() => compareReplies('serial', ['x', 'y'], ['x', 'z'])).toThrow('reply 1');
  expect(() => compareReplies('serial', ['x', 'y'], ['x'])).toThrow('missing');
  const texts = prompts(8);
  expect(new Set(texts.map((t) => t.length)).size).toBe(8);
});
