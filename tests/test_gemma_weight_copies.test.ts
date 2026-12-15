import { expect, test } from 'bun:test';

import { runSmokeCase, smokeTimeoutMs } from './test_qwen_smoke';

// On ROCm, Gemma 4 26B-A4B's prefill copies its Q8_0 attention and shared-expert
// weights to F16 as far as the prefill plan and ZINC_PRE_DEQUANT_MB allow. Q, K
// and V share one converted activation, as do the shared expert's gate and up,
// so the copies come a whole group at a time (forward_cuda_gemma.zig,
// weightCacheGroups). Each cap below stops the copies partway: 30 MiB holds a
// layer's 22 MiB Q but not its 44 MiB Q/K/V group, which used to send K and V
// to the Q8 path with a stale activation.
//
// The F16 and Q8 paths round differently, so the check is narrow on purpose.
// After one batched prefill of this prompt's first 30 tokens (the debug tool's
// topk mode, R9700), every valid run keeps the top token of the run without
// copies and shares 8 to 16 of its top 16 tokens, with a KL over them of at
// most 0.063 (every copy: 8, 0.022). Main's splits kept 1 of 16; at 30 MiB its
// top token changed (KL 4.4). The CLI prints no logits, so each run here must
// give the first generated token of the run without copies (ZINC_PRE_DEQUANT=0).
// That rounding leaves it alone is specific to this model and prompt, not a
// bound for others. Main fails it at 30 MiB (818, "The city is **Paris**.",
// for 1018, "**Paris**") and passes at 300 and 2,000, where its splits moved
// only the tail.
//
// The prompt is over 16 tokens: shorter prefills never take the copies. Runs
// only with ZINC_GEMMA26B_MODEL set (a GGUF path), on the GPU node.
const binary = process.env.ZINC_CLI_BIN ?? './zig-out/bin/zinc';
const modelPath = process.env.ZINC_GEMMA26B_MODEL;
const prompt =
  'The Eiffel Tower, the Louvre and the Arc de Triomphe all stand in one European capital city, which is called';

const runs: Array<{ label: string; env: Record<string, string> }> = [
  { label: 'without F16 weight copies', env: { ZINC_PRE_DEQUANT: '0' } },
  { label: 'with every F16 weight copy', env: { ZINC_PRE_DEQUANT: '1' } },
  ...['30', '300', '2000'].map((cap) => ({
    label: `with the F16 weight copies capped at ${cap} MiB`,
    env: { ZINC_PRE_DEQUANT: '1', ZINC_PRE_DEQUANT_MB: cap },
  })),
];

let reference: number | undefined;
for (const run of runs) {
  const label = `Gemma 4 26B answers ${run.label}`;
  if (!modelPath) {
    test.skip(`${label} requires ZINC_GEMMA26B_MODEL`, () => {});
    continue;
  }
  test(
    label,
    async () => {
      // Every run after the first compares against the first's token, so a
      // failed first run fails them too rather than leaving them unchecked.
      if (run !== runs[0]) expect(reference).toBeDefined();
      const token = await runSmokeCase(
        binary,
        {
          label,
          modelPath,
          prompt,
          expectedFirstToken: reference,
          expectedTextSubstrings: ['Paris'],
          env: run.env,
        },
        smokeTimeoutMs(),
      );
      reference ??= token;
      expect(token).toBe(reference);
    },
    300_000,
  );
}
