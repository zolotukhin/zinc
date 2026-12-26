import { expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  requireObservedMtp,
  createStats,
  buildArtifact,
  buildRdnaCreds,
  buildComparison,
  buildMeasurementPhases,
  buildZincOpenAiPayload,
  buildOpenAiPayload,
  BENCH_SYSTEM_PROMPT,
  promptTokensMatch,
  provenanceDirtyCommand,
  appendLoadavgProbe,
  splitLoadavgProbe,
  benchmarkStatisticsNote,
  benchmarkFailureReason,
  benchmarkIncludesModel,
  canonicalModelIdFromPath,
  collectRemoteZincTuningEnv,
  compareModelsByName,
  cudaMethodology,
  detectRdnaServerStartupFailure,
  DEFAULT_LOCAL_MODEL_ROOT,
  defaultCudaCases,
  defaultIntelCases,
  defaultMetalCases,
  discoverMetalCases,
  engineRecord,
  defaultMaxTokensForModelId,
  defaultPromptForModelId,
  defaultRdnaCases,
  defaultScenarioDefsForModel,
  guessFamily,
  intelMethodology,
  llamaBackendLabel,
  llamaDeviceArgs,
  localZincCommand,
  mergeArtifacts,
  measuredRunRange,
  measuresBaseline,
  metalMethodology,
  outputQualityStatus,
  parseArgs,
  parseDotEnv,
  parseLlamaCliOutput,
  parseLlamaCppVersionOutput,
  parseOpenAiCompletionOutput,
  parseRocmDevices,
  parseZincCliOutput,
  parseZincSpeculative,
  parseZincServerOutput,
  parseZincVersionOutput,
  prefersChatPrompt,
  remoteSshFailureSummary,
  RETIRED_BENCHMARK_MODEL_IDS,
  rdnaEnvValue,
  rdnaMethodology,
  rdnaNodeEnvKey,
  rdnaTargetIdentity,
  intelZincCommand,
  rdnaZincCommand,
  rdnaLlamaCommand,
  rdnaLlamaKvArgs,
  rdnaLlamaServerArgs,
  rdnaZincServerArgs,
  resolveLocalLlamaServer,
  rdnaDpmNormalizeScript,
  summarizeValues,
  usage,
  validateZincBackend,
  verifyRemoteRocmDevice,
  zincServerTimingWaitSeconds,
} from './performance_suite.mjs';

const rocmGpu = `*******
Agent 2
*******
  Name:                    gfx1201
  Marketing Name:          AMD Radeon AI PRO R9700
  Device Type:             GPU
  Memory Properties:
    Features:              KERNEL_DISPATCH
`;
const rocmApu = `*******
Agent 3
*******
  Name:                    gfx1036
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
  Memory Properties:
    Features:              APU
`;
const rocmCreds = {
  host: 'node.example.invalid',
  user: 'benchmark',
  port: '22',
  workdir: '/workspace/zinc',
  vkDevice: 0,
  env: { ROCR_VISIBLE_DEVICES: '0' },
};

test('ROCm inventory parses GPU properties without retaining CPU or device identifiers', () => {
  const cpu = 'Agent 1\n  Name: CPU\n  Marketing Name: CPU\n  Device Type: CPU\n';
  const result = parseRocmDevices(
    `\u001b[37mROCk module is loaded\u001b[0m\n${cpu}${rocmGpu}${rocmApu}`.replaceAll('\n', '\r\n'),
  );
  expect(result).toEqual([
    { name: 'AMD Radeon AI PRO R9700', architecture: 'gfx1201', integrated: false },
    { name: 'AMD Radeon Graphics', architecture: 'gfx1036', integrated: true },
  ]);
});

test('ROCm preflight uses filtered ROCr inventory without consulting Vulkan ordinals', async () => {
  let command = '',
    output = '';
  const device = await verifyRemoteRocmDevice(rocmCreds, 'GFX1201', {
    runCommand: async (cmd) => {
      command = cmd;
      return { stdout: rocmGpu };
    },
    write: (line) => {
      output += line;
    },
  });
  expect(command).toContain('rocminfo');
  expect(command).toContain('ROCR_VISIBLE_DEVICES');
  expect(command).not.toContain('vulkaninfo');
  expect(device.name).toBe('AMD Radeon AI PRO R9700');
  expect(output).toContain('ROCm device 0');
});

test('ROCm preflight rejects integrated, ambiguous and malformed device inventories', async () => {
  for (const stdout of [
    rocmApu,
    rocmGpu + rocmApu,
    '',
    rocmGpu.replace('AMD Radeon AI PRO R9700', ''),
    rocmGpu.replace('gfx1201', ''),
  ]) {
    await expect(
      verifyRemoteRocmDevice(rocmCreds, null, {
        runCommand: async () => ({ stdout }),
        write: () => {},
      }),
    ).rejects.toThrow();
  }
});

test('ROCm preflight enforces requested hardware and sanitizes probe failures', async () => {
  await expect(
    verifyRemoteRocmDevice(rocmCreds, 'different GPU', {
      runCommand: async () => ({ stdout: rocmGpu }),
      write: () => {},
    }),
  ).rejects.toThrow('does not match');
  await expect(
    verifyRemoteRocmDevice(rocmCreds, null, {
      runCommand: async () => {
        throw new Error('fixture-secret-should-not-escape');
      },
    }),
  ).rejects.toThrow('Could not query ROCm devices');
});

test('ROCr visibility remaps ZINC and the HIP baseline to logical device zero', async () => {
  const args = {
    ...parseArgs(['--target', 'rdna', '--rdna-backend', 'rocm', '--rdna-vk-device', '3']),
    envMap: { ZINC_RDNA_HOST: 'node.example.invalid', ZINC_RDNA_USER: 'benchmark' },
  };
  const rocm = await buildRdnaCreds(args);
  expect(rocm.env.ROCR_VISIBLE_DEVICES).toBe('3');
  expect(rocm.zincDevice).toBe(0);
  expect(rocm.serverDeviceArgs).toEqual(['--device', 'ROCm0']);
  expect(rocm.cliDeviceArgs).toEqual(['--device', 'ROCm0']);
  const command = rdnaZincCommand(
    { model_path: '/path/to/model.gguf', max_tokens: 8, prompt_mode: 'raw', prompt: 'Hello' },
    rocm,
  );
  expect(command).toContain('-d 0');
  expect(command).not.toContain('-d 3');
  const vulkan = await buildRdnaCreds({ ...args, rdnaBackend: 'vulkan' });
  expect(vulkan.zincDevice).toBe(3);
  expect(vulkan.env.ROCR_VISIBLE_DEVICES).toBeUndefined();
});

test('benchmark methodology reports the configured sample counts', () => {
  expect(benchmarkStatisticsNote(5, 1)).toBe(
    'Statistics: one warmup pass is discarded, then 5 measured runs are collected. Published prefill, decode, end-to-end throughput, and latency values are medians.',
  );
  expect(benchmarkStatisticsNote(1, 2)).toContain(
    '2 warmup passes are discarded, then one measured run is collected',
  );
});

test('published methodology reports mixed run counts after a partial model refresh', () => {
  const range = measuredRunRange([
    { scenarios: [{ zinc: { decode_tps: { samples: [1, 2, 3] } } }] },
    { scenarios: [{ zinc: { decode_tps: { samples: [1, 2, 3, 4, 5] } } }] },
  ]);
  expect(range).toEqual({ min: 3, max: 5 });

  const merged = mergeArtifacts({ targets: [] }, [
    {
      id: 'rdna-rocm',
      methodology: {
        runs: 5,
        warmup_runs: 1,
        notes: [benchmarkStatisticsNote(5, 1)],
      },
      models: [
        {
          id: 'three',
          scenarios: [{ id: 'core', zinc: { decode_tps: { median: 3, samples: [3, 3, 3] } } }],
        },
        {
          id: 'five',
          scenarios: [
            { id: 'core', zinc: { decode_tps: { median: 5, samples: [5, 5, 5, 5, 5] } } },
          ],
        },
      ],
    },
  ]);
  expect(merged.targets[0]?.methodology.runs_min).toBe(3);
  expect(merged.targets[0]?.methodology.runs_max).toBe(5);
  expect(merged.targets[0]?.methodology.notes[0]).toContain('3–5 measured runs');
});

test('parseArgs reads suite options', () => {
  const args = parseArgs([
    '--target',
    'metal',
    '--runs',
    '5',
    '--warmup',
    '2',
    '--models',
    'gemma4-26b-a4b-q4k-m,qwen35-9b-q4k-m',
    '--llama-cli',
    '/tmp/llama-cli',
    '--llama-server',
    '/tmp/llama-server',
    '--phase',
    'zinc',
    '--scenarios',
    'core,decode-extended',
    '--no-site-write',
  ]);

  expect(args.target).toBe('metal');
  expect(args.runs).toBe(5);
  expect(args.warmupRuns).toBe(2);
  expect(args.llamaCli).toBe('/tmp/llama-cli');
  expect(args.llamaServer).toBe('/tmp/llama-server');
  expect(args.phase).toBe('zinc');
  expect(args.writeSiteData).toBe(false);
  expect(args.scenarios && [...args.scenarios]).toEqual(['core', 'decode-extended']);
  expect(args.models && [...args.models]).toEqual(['gemma4-26b-a4b-q4k-m', 'qwen35-9b-q4k-m']);
});

test('a run measures ZINC alone unless the baseline is asked for', () => {
  expect(parseArgs([]).phase).toBe('zinc');
  expect(measuresBaseline(parseArgs([]))).toBe(false);
  for (const phase of ['all', 'baseline'])
    expect(measuresBaseline(parseArgs(['--phase', phase]))).toBe(true);
  expect(() => parseArgs(['--phase', 'llama'])).toThrow('Expected zinc, all, or baseline');

  // The options a benchmark needs come first and name no second engine.
  const [options, internal] = usage().split('Internal, not part of a published run:');
  expect(options).not.toMatch(/llama|baseline|both .*engines/i);
  expect(internal).toContain('Measure ZINC only (default)');
  expect(internal).toContain('config/benchmark-reference.json');
});

test('a ZINC-only run writes nothing about a second engine', () => {
  const rows = {
    metal: metalMethodology,
    rdna: (args: ReturnType<typeof parseArgs>) => rdnaMethodology(args, 'ROCm0'),
    cuda: cudaMethodology,
    intel: intelMethodology,
  };
  for (const [target, methodology] of Object.entries(rows)) {
    const alone = methodology(parseArgs(['--target', target, '--runs', '5']));
    expect(JSON.stringify(alone)).not.toMatch(/llama|baseline|engine/i);
    expect(alone.runner).toContain('ZINC');
    expect(alone.runs).toBe(5);
    expect(alone.notes).toContain(benchmarkStatisticsNote(5, 1));

    const both = methodology(parseArgs(['--target', target, '--phase', 'all']));
    expect(both.runner).toContain('llama.cpp');
    expect(both.llama_backend).toBeTruthy();
    expect(both.llama_device).toBeTruthy();
    expect(both.zinc_backend).toBe(alone.zinc_backend);
  }
  const zinc = { version: 'v1', commit: 'abc' };
  expect(engineRecord(parseArgs([]), zinc, { commit: 'def' })).toEqual({ zinc });
  expect(engineRecord(parseArgs(['--phase', 'all']), zinc, { commit: 'def' })).toEqual({
    zinc,
    llama_cpp: { commit: 'def' },
  });
  const notes = [
    ...defaultMetalCases('/models'),
    ...defaultRdnaCases('/models'),
    ...defaultCudaCases('/models'),
    ...defaultIntelCases('/models'),
  ].flatMap((entry) => entry.notes);
  expect(notes.join('\n')).not.toMatch(/llama\.cpp|comparison/i);
});

test('parseArgs reads Intel suite options', () => {
  const args = parseArgs([
    '--target',
    'intel',
    '--intel-sync',
    '--intel-build',
    '--intel-start-llama',
    '--intel-model-root',
    '/home/tempuser/.cache/zinc/models/models',
    '--intel-workdir',
    '/home/tempuser/zinc-intel-loop',
    '--intel-xdg-cache-home',
    '/home/tempuser/.cache',
    '--intel-remote-libc-conf',
    '/workspace/zinc/.build-support/libc.conf',
  ]);

  expect(args.target).toBe('intel');
  expect(args.intelSync).toBe(true);
  expect(args.intelBuild).toBe(true);
  expect(args.intelStartLlama).toBe(true);
  expect(args.intelModelRoot).toBe('/home/tempuser/.cache/zinc/models/models');
  expect(args.intelWorkdir).toBe('/home/tempuser/zinc-intel-loop');
  expect(args.intelXdgCacheHome).toBe('/home/tempuser/.cache');
  expect(args.intelRemoteLibcConf).toBe('/workspace/zinc/.build-support/libc.conf');
});

test('remote tuning env forwards tuning toggles', () => {
  const env = collectRemoteZincTuningEnv({
    ZINC_KV_CACHE: 'q8',
    ZINC_Q8_ATTN_BLAS: '1',
    ZINC_Q8_ATTN_F16: '1',
    ZINC_PROMPT_CACHE: '0',
    ZINC_PREFILL_CHUNK: '4096',
    ZINC_Q8_1_LM_HEAD: '1',
    ZINC_Q8_1_SSM_QKV_Z: '1',
    ZINC_MOE_Q5K_Q8_1_DOWN_ACC: '1',
    ZINC_MOE_Q6K_COLS: '1',
    ZINC_QWEN_MOE_BATCHED: '0',
    ZINC_MOE_TC: '0',
    ZINC_MOE_DOWN_TC: '0',
    ZINC_MOE_DOWN_Q6K_TC: '0',
    ZINC_MOE_PREFIX_SHARED_EXACT: '1',
    ZINC_MOE_SINGLETON_TAIL_SPLIT: '1',
    ZINC_INTEL_A3B_PRODUCTION: '0',
    ZINC_A3B_SHARED_F32_GATE_BATCH: '0',
    ZINC_A3B_ATTN_DP4A: '0',
    ZINC_QWEN35_9B_BM64_DOWN: '0',
    ZINC_QWEN35_9B_K12288_BK2: '0',
    ZINC_QWEN36_27B_DENSE_PREFILL_LAYERS: '4',
    ZINC_SSM_PROFILE: '1',
    ZINC_ROCM_DECODE_PAIR_REDUCE: '1',
    ZINC_ROCM_Q4_PAIR_REDUCE: '1',
    ZINC_ROCM_DECODE_Q8_FFN: '1',
    ZINC_ROCM_DECODE_Q8_Q6: '1',
    ZINC_ROCM_DECODE_Q8_LM: '1',
    ZINC_ROCM_DECODE_Q8_Q4: '1',
    ZINC_ROCM_DECODE_Q8_Q6_PROJ: '1',
    ZINC_ROCM_DECODE_Q8_Q5: '1',
    ZINC_ROCM_DECODE_Q8_Q4_PAIR: '1',
    ZINC_ROCM_RMS_Q8: '1',
    ZINC_ROCM_ARGMAX_V2: '1',
    ZINC_ROCM_MUSE_ATTN_BLAS: '1',
    ZINC_ROCM_MUSE_ATTN_BLAS_MIN: '0',
    ZINC_ROCM_MUSE_NORM_CHAIN: '1',
    ZINC_ROCM_DECODE_SSM_COL_WARP: '1',
    ZINC_ROCM_DECODE_SSM_FAST: '1',
    ZINC_BATCHED_TC: '1',
    ZINC_BATCHED_CUBLAS: '1',
    ZINC_CUBLAS_MIN_T: '64',
    ZINC_BATCHED_TC_SHAREA: '1',
    ZINC_BATCHED_TC_NORMF16: '1',
    ZINC_BATCHED_EXPERTS_GROUPED: '1',
    ZINC_MOE_NORM_COMBINE: '1',
    ZINC_ATTN_MOE_NORM: '1',
    ZINC_MOE_EXACT_Q8: '1',
    ZINC_MOE_M64: '1',
    ZINC_MOE_T8: '1',
    ZINC_MOE_T16: '1',
    ZINC_ROCM_TIME_KERNEL: 'grouped_i8',
    ZINC_Q8_M32: '1',
    ZINC_Q8_FFN_BLOCK64: '1',
    ZINC_Q8_FFN_BLOCK128: '1',
    ZINC_Q8_Q6_BLOCK64: '1',
    ZINC_Q8_Q6_BLOCK128: '1',
    ZINC_ROCM_MOE_SHARED_Q8: '1',
    ZINC_ROCM_MOE_DOWN_Q8: '1',
    ZINC_ROCM_MOE_GATE_GEGLU: '0',
    ZINC_ROCM_LIGHT_COMMANDS: '0',
    ZINC_MOE_DOWN_Q8_M16: '1',
    ZINC_MOE_DOWN_Q8_M8: '1',
    ZINC_MOE_DOWN_Q8_M64: '1',
    ZINC_SSM_PREPARED: '1',
    ZINC_SSM_COL_WARP: '1',
    ZINC_SSM_COL_WARP_FAST: '1',
    ZINC_PREFILL_Q8_REUSE: '1',
    ZINC_PREFILL_WMMA_TILES: '1',
    ZINC_PREFILL_WMMA_T80: '1',
    ZINC_ATTN_V2: '1',
    ZINC_QWEN36_27B_DENSE_PREFILL_SEGMENT: '0',
    ZINC_QWEN36_27B_PREFIX_TAIL_PIPELINE: '0',
    ZINC_QWEN36_27B_SSM_BATCHED_DELTA: '0',
    ZINC_QWEN36_27B_SSM_PREFILL_PROJ: 'both',
    ZINC_QWEN36_27B_FULL_ATTN_BATCHED: '0',
  });
  expect(env.ZINC_Q8_1_LM_HEAD).toBe('1');
  expect(env.ZINC_KV_CACHE).toBe('q8');
  expect(env.ZINC_Q8_ATTN_BLAS).toBe('1');
  expect(env.ZINC_Q8_ATTN_F16).toBe('1');
  expect(env.ZINC_PROMPT_CACHE).toBe('0');
  expect(env.ZINC_PREFILL_CHUNK).toBe('4096');
  expect(env.ZINC_Q8_1_SSM_QKV_Z).toBe('1');
  expect(env.ZINC_MOE_Q5K_Q8_1_DOWN_ACC).toBe('1');
  expect(env.ZINC_MOE_Q6K_COLS).toBe('1');
  expect(env.ZINC_QWEN_MOE_BATCHED).toBe('0');
  expect(env.ZINC_MOE_TC).toBe('0');
  expect(env.ZINC_MOE_DOWN_TC).toBe('0');
  expect(env.ZINC_MOE_DOWN_Q6K_TC).toBe('0');
  expect(env.ZINC_MOE_PREFIX_SHARED_EXACT).toBe('1');
  expect(env.ZINC_MOE_SINGLETON_TAIL_SPLIT).toBe('1');
  expect(env.ZINC_INTEL_A3B_PRODUCTION).toBe('0');
  expect(env.ZINC_A3B_SHARED_F32_GATE_BATCH).toBe('0');
  expect(env.ZINC_A3B_ATTN_DP4A).toBe('0');
  expect(env.ZINC_QWEN35_9B_BM64_DOWN).toBe('0');
  expect(env.ZINC_QWEN35_9B_K12288_BK2).toBe('0');
  expect(env.ZINC_QWEN36_27B_DENSE_PREFILL_LAYERS).toBe('4');
  expect(env.ZINC_SSM_PROFILE).toBe('1');
  expect(env.ZINC_ROCM_DECODE_PAIR_REDUCE).toBe('1');
  expect(env.ZINC_ROCM_Q4_PAIR_REDUCE).toBe('1');
  expect(env.ZINC_ROCM_DECODE_Q8_FFN).toBe('1');
  expect(env.ZINC_ROCM_DECODE_Q8_Q6).toBe('1');
  expect(env.ZINC_ROCM_DECODE_Q8_LM).toBe('1');
  expect(env.ZINC_ROCM_DECODE_Q8_Q4).toBe('1');
  expect(env.ZINC_ROCM_DECODE_Q8_Q6_PROJ).toBe('1');
  expect(env.ZINC_ROCM_DECODE_Q8_Q5).toBe('1');
  expect(env.ZINC_ROCM_DECODE_Q8_Q4_PAIR).toBe('1');
  expect(env.ZINC_ROCM_RMS_Q8).toBe('1');
  expect(env.ZINC_ROCM_ARGMAX_V2).toBe('1');
  expect(env.ZINC_ROCM_MUSE_ATTN_BLAS).toBe('1');
  expect(env.ZINC_ROCM_MUSE_ATTN_BLAS_MIN).toBe('0');
  expect(env.ZINC_ROCM_MUSE_NORM_CHAIN).toBe('1');
  expect(env.ZINC_ROCM_DECODE_SSM_COL_WARP).toBe('1');
  expect(env.ZINC_ROCM_DECODE_SSM_FAST).toBe('1');
  expect(env.ZINC_BATCHED_TC).toBe('1');
  expect(env.ZINC_BATCHED_CUBLAS).toBe('1');
  expect(env.ZINC_CUBLAS_MIN_T).toBe('64');
  expect(env.ZINC_BATCHED_TC_SHAREA).toBe('1');
  expect(env.ZINC_BATCHED_TC_NORMF16).toBe('1');
  expect(env.ZINC_BATCHED_EXPERTS_GROUPED).toBe('1');
  expect(env.ZINC_MOE_NORM_COMBINE).toBe('1');
  expect(env.ZINC_ATTN_MOE_NORM).toBe('1');
  expect(env.ZINC_MOE_EXACT_Q8).toBe('1');
  expect(env.ZINC_MOE_M64).toBe('1');
  expect(env.ZINC_MOE_T8).toBe('1');
  expect(env.ZINC_MOE_T16).toBe('1');
  expect(env.ZINC_ROCM_TIME_KERNEL).toBe('grouped_i8');
  expect(env.ZINC_Q8_M32).toBe('1');
  expect(env.ZINC_Q8_FFN_BLOCK64).toBe('1');
  expect(env.ZINC_Q8_FFN_BLOCK128).toBe('1');
  expect(env.ZINC_Q8_Q6_BLOCK64).toBe('1');
  expect(env.ZINC_Q8_Q6_BLOCK128).toBe('1');
  expect(env.ZINC_ROCM_MOE_SHARED_Q8).toBe('1');
  expect(env.ZINC_ROCM_MOE_DOWN_Q8).toBe('1');
  expect(env.ZINC_ROCM_MOE_GATE_GEGLU).toBe('0');
  expect(env.ZINC_ROCM_LIGHT_COMMANDS).toBe('0');
  expect(env.ZINC_MOE_DOWN_Q8_M16).toBe('1');
  expect(env.ZINC_MOE_DOWN_Q8_M8).toBe('1');
  expect(env.ZINC_MOE_DOWN_Q8_M64).toBe('1');
  expect(env.ZINC_SSM_PREPARED).toBe('1');
  expect(env.ZINC_SSM_COL_WARP).toBe('1');
  expect(env.ZINC_SSM_COL_WARP_FAST).toBe('1');
  expect(env.ZINC_PREFILL_Q8_REUSE).toBe('1');
  expect(env.ZINC_PREFILL_WMMA_TILES).toBe('1');
  expect(env.ZINC_PREFILL_WMMA_T80).toBe('1');
  expect(env.ZINC_ATTN_V2).toBe('1');
  expect(env.ZINC_QWEN36_27B_DENSE_PREFILL_SEGMENT).toBe('0');
  expect(env.ZINC_QWEN36_27B_PREFIX_TAIL_PIPELINE).toBe('0');
  expect(env.ZINC_QWEN36_27B_SSM_BATCHED_DELTA).toBe('0');
  expect(env.ZINC_QWEN36_27B_SSM_PREFILL_PROJ).toBe('both');
  expect(env.ZINC_QWEN36_27B_FULL_ATTN_BATCHED).toBe('0');
});

test('RDNA baseline KV format is explicit and rejects unsupported values', () => {
  const model = { model_path: '/models/model.gguf', context_tokens: 262144 };
  const flagValue = (args: string[], flag: string) =>
    args.includes(flag) ? args[args.indexOf(flag) + 1] : undefined;
  // llama.cpp defaults to F16, so every format is named, including F16.
  const defaultArgs = rdnaLlamaServerArgs(model, {}, '/bin/llama-server', 9000);
  expect(flagValue(defaultArgs, '-ctk')).toBe('f16');
  expect(flagValue(defaultArgs, '-ctv')).toBe('f16');
  expect(defaultArgs).not.toContain('-ctkd');
  for (const kv of ['f32', 'f16', 'q8_0']) {
    for (const mtpMode of ['off', 'on']) {
      const args = rdnaLlamaServerArgs(
        model,
        { llamaKvCache: kv, mtpMode },
        '/bin/llama-server',
        9000,
      );
      expect(flagValue(args, '-ctk')).toBe(kv);
      expect(flagValue(args, '-ctv')).toBe(kv);
      expect(flagValue(args, '-ctkd')).toBe(mtpMode === 'on' ? kv : undefined);
      expect(flagValue(args, '-ctvd')).toBe(mtpMode === 'on' ? kv : undefined);
      expect(flagValue(args, '--ctx-size')).toBe('262144');
    }
  }
  expect(parseArgs(['--rdna-llama-kv', 'q8_0']).rdnaLlamaKv).toBe('q8_0');
  expect(() => parseArgs(['--rdna-llama-kv', 'q4_0'])).toThrow();
  expect(() => parseArgs(['--rdna-llama-kv'])).toThrow();
  expect(() =>
    rdnaLlamaServerArgs(model, { llamaKvCache: 'unknown' }, '/bin/llama-server', 9000),
  ).toThrow();
});

// Without ZINC_KV_CACHE, ZINC chooses Q8 by itself past 131,072 tokens, so a
// long --rdna-context would silently stop matching the baseline's format.
test('ROCm names ZINC KV storage explicitly to match the baseline', async () => {
  const envMap = { ZINC_RDNA_HOST: 'node.example.invalid', ZINC_RDNA_USER: 'benchmark' };
  const rocm = (...extra: string[]) =>
    buildRdnaCreds({
      ...parseArgs(['--target', 'rdna', '--rdna-backend', 'rocm', ...extra]),
      envMap,
    });
  const f32 = await rocm();
  expect(f32.llamaKvCache).toBe('f32');
  expect(f32.env.ZINC_KV_CACHE).toBe('f32');
  expect(f32.env.ZINC_KV_Q8).toBe('0');
  const q8 = await rocm('--rdna-llama-kv', 'q8_0');
  expect(q8.llamaKvCache).toBe('q8_0');
  expect(q8.env.ZINC_KV_CACHE).toBe('q8');
  expect(q8.env.ZINC_KV_Q8).toBe('1');
  expect((await rocm('--rdna-kv', 'q8_0')).env.ZINC_KV_CACHE).toBe('q8');
  await expect(rocm('--rdna-kv', 'f16')).rejects.toThrow('choose f32 or q8_0 with --rdna-kv');
});

test('the llama-cli fallback gets the context and KV flags of the server baseline', async () => {
  const envMap = { ZINC_RDNA_HOST: 'node.example.invalid', ZINC_RDNA_USER: 'benchmark' };
  const caseDef = {
    model_path: '/models/model.gguf',
    max_tokens: 8,
    prompt_mode: 'raw',
    prompt: 'Hello',
    context_tokens: 262144,
  };
  const targets = [
    { backend: 'rocm', kv: 'f32' },
    { backend: 'rocm', kv: 'q8_0' },
    { backend: 'vulkan', kv: 'f16' },
  ];
  for (const { backend, kv } of targets) {
    const creds = await buildRdnaCreds({
      ...parseArgs(['--target', 'rdna', '--rdna-backend', backend, '--rdna-llama-kv', kv]),
      envMap,
    });
    const cli = rdnaLlamaCommand(caseDef, creds, '/bin/llama-cli');
    const server = rdnaLlamaServerArgs(caseDef, creds, '/bin/llama-server', 9000);
    expect(rdnaZincCommand(caseDef, creds)).toContain('--context 262144');
    expect(cli).toContain(' -c 262144');
    expect(server[server.indexOf('--ctx-size') + 1]).toBe('262144');
    expect(rdnaLlamaKvArgs(creds)).toEqual(['-ctk', kv, '-ctv', kv]);
    expect(cli).toContain(` -ctk ${kv} -ctv ${kv}`);
    expect(cli).not.toContain('-ctkd');
    expect(server.slice(server.indexOf('-ctk'), server.indexOf('-ctk') + 4)).toEqual([
      '-ctk',
      kv,
      '-ctv',
      kv,
    ]);
  }
});

test('parseArgs reads RDNA backend and device options', () => {
  const args = parseArgs([
    '--target',
    'rdna',
    '--rdna-node',
    'rdna1',
    '--rdna-backend',
    'vulkan',
    '--rdna-vk-device',
    '1',
    '--rdna-llama-server',
    '/opt/baseline/bin/llama-server',
    '--rdna-llama-cli',
    '/opt/baseline/bin/llama-cli',
    '--rdna-llama-device',
    'ROCm0',
    '--require-rdna-device-substring',
    'GFX1201',
  ]);

  expect(args.target).toBe('rdna');
  expect(args.rdnaNode).toBe('rdna1');
  expect(args.rdnaBackend).toBe('vulkan');
  expect(args.rdnaVkDevice).toBe(1);
  expect(args.rdnaLlamaServer).toBe('/opt/baseline/bin/llama-server');
  expect(args.rdnaLlamaCli).toBe('/opt/baseline/bin/llama-cli');
  expect(args.rdnaLlamaDevice).toBe('ROCm0');
  expect(args.requireRdnaDeviceSubstring).toBe('GFX1201');
  expect(args.rdnaWorkdir).toBe('/root/zinc-bench');
});

test('RDNA performance script stabilizes PCIe and leaves the AMD DPM governor on auto', () => {
  const script = rdnaDpmNormalizeScript();
  expect(script).toContain('/sys/module/pcie_aspm/parameters/policy');
  expect(script).toContain('echo performance');
  expect(script).toContain('/sys/class/drm/card*/device');
  expect(script).toContain('pp_dpm_mclk');
  expect(script).toContain('power_dpm_force_performance_level');
  // Forcing `high` locks a fixed nominal DPM state and measured 4% slower than
  // the card default on the R9700 (both ZINC and the comparison runtime).
  expect(script).toContain('echo auto');
  expect(script).not.toContain('echo high');
  expect(script).toContain('2>/dev/null || true');
  expect(script).not.toContain('do;');
  expect(script).not.toContain('then;');
});

test('parseArgs rejects invalid RDNA backend', () => {
  expect(() => parseArgs(['--target', 'rdna', '--rdna-backend', 'auto'])).toThrow(
    'no longer accepted',
  );
  expect(() => parseArgs(['--target', 'rdna', '--rdna-backend', 'metal'])).toThrow(
    "Invalid --rdna-backend 'metal'",
  );
});

test('parseArgs accepts the ROCm RDNA backend', () => {
  expect(parseArgs(['--target', 'rdna', '--rdna-backend', 'rocm']).rdnaBackend).toBe('rocm');
});

test('RDNA benchmarks default to HIP and preserve environment and explicit Vulkan choices', () => {
  const saved = process.env.ZINC_RDNA_BACKEND;
  try {
    delete process.env.ZINC_RDNA_BACKEND;
    expect(parseArgs(['--target', 'rdna']).rdnaBackend).toBe('rocm');
    expect(parseArgs(['--target', 'rdna', '--rdna-backend', 'vulkan']).rdnaBackend).toBe('vulkan');
    process.env.ZINC_RDNA_BACKEND = 'vulkan';
    expect(parseArgs(['--target', 'rdna']).rdnaBackend).toBe('vulkan');
    expect(parseArgs(['--target', 'rdna', '--rdna-backend', 'rocm']).rdnaBackend).toBe('rocm');
  } finally {
    if (saved === undefined) delete process.env.ZINC_RDNA_BACKEND;
    else process.env.ZINC_RDNA_BACKEND = saved;
  }
});

test('RDNA benchmark identities keep Vulkan and ROCm publications separate', () => {
  expect(rdnaTargetIdentity('vulkan')).toEqual({ id: 'rdna', label: 'AMD RDNA · Vulkan' });
  expect(rdnaTargetIdentity('rocm')).toEqual({ id: 'rdna-rocm', label: 'AMD RDNA · ROCm' });
  expect(rdnaTargetIdentity('zinc_rt')).toEqual({
    id: 'rdna-zinc-rt',
    label: 'AMD RDNA · ZINC_RT',
  });
});

test('parseZincVersionOutput extracts the compiled backend', () => {
  const parsed = parseZincVersionOutput(`
zinc 67cc418bf8f8
commit: 67cc418bf8f8ce30ec82a6d9a599c3e90186904f
target: x86_64-linux-gnu
optimize: ReleaseFast
backends: vulkan
`);

  expect(parsed.version).toBe('67cc418bf8f8');
  expect(parsed.commit).toBe('67cc418bf8f8ce30ec82a6d9a599c3e90186904f');
  expect(parsed.target).toBe('x86_64-linux-gnu');
  expect(parsed.optimize).toBe('ReleaseFast');
  expect(parsed.backend).toBe('vulkan');
});

test('validateZincBackend rejects stale or overwritten RDNA binaries', () => {
  expect(() => validateZincBackend('info(zinc_rt): M0 runtime initialized', 'vulkan')).toThrow(
    'RDNA ZINC binary backend mismatch: expected vulkan, observed unknown',
  );
  expect(() => validateZincBackend('zinc dev\nbackends: zinc_rt\n', 'vulkan')).toThrow(
    'expected vulkan, observed zinc_rt',
  );
  expect(validateZincBackend('zinc dev\nbackends: vulkan\n', 'vulkan').backend).toBe('vulkan');
});

test('parseArgs enables discovery mode', () => {
  const args = parseArgs(['--target', 'metal', '--discover-models']);
  expect(args.discoverModels).toBe(true);
});

test('parseArgs enables managed Metal pulls', () => {
  const args = parseArgs(['--target', 'metal', '--metal-pull-missing']);
  expect(args.metalPullMissing).toBe(true);
});

test('resolveLocalLlamaServer prefers explicit path, then PATH, then docker fallback', () => {
  expect(
    resolveLocalLlamaServer({ llamaServer: '/tmp/explicit' }, '/tmp/path', '/tmp/docker'),
  ).toBe('/tmp/explicit');
  expect(resolveLocalLlamaServer({ llamaServer: null }, '/tmp/path', '/tmp/docker')).toBe(
    '/tmp/path',
  );
  expect(resolveLocalLlamaServer({ llamaServer: null }, null, '/tmp/docker')).toBe('/tmp/docker');
});

test('Gemma, Muse, and current Qwen models use the chat prompt path', () => {
  expect(prefersChatPrompt('gemma4-26b-a4b-q4k-m')).toBe(true);
  expect(defaultPromptForModelId('gemma4-26b-a4b-q4k-m')).toContain('benchmark screenshots');
  expect(defaultMaxTokensForModelId('gemma4-26b-a4b-q4k-m')).toBe(96);
  expect(prefersChatPrompt('qwen35-9b-q4k-m')).toBe(true);
  expect(defaultPromptForModelId('qwen35-9b-q4k-m')).toContain('teammate sent');
  expect(defaultMaxTokensForModelId('qwen35-9b-q4k-m')).toBe(96);
  expect(prefersChatPrompt('qwen38-27b-q4k-m')).toBe(true);
  expect(prefersChatPrompt('muse-glimmer-30b-q4k-m')).toBe(true);
  expect(prefersChatPrompt('qwen4-35b-a3b-q4k-m')).toBe(true);
});

test('default Metal cases use managed cache ids and replace Qwen 3.6 with Qwen 3.8', () => {
  const cases = defaultMetalCases('/tmp/models');

  expect(cases.some((entry) => entry.id === 'qwen36-35b-a3b-q4k-xl')).toBe(false);

  const qwen38Dense = cases.find((entry) => entry.id === 'qwen38-27b-q4k-m');
  expect(qwen38Dense?.model_id).toBe('qwen38-27b-q4k-m');
  expect(qwen38Dense?.model_path).toBe('/tmp/models/qwen38-27b-q4k-m/model.gguf');
  expect(qwen38Dense?.prompt_mode).toBe('chat');
  expect(cases.some((entry) => entry.id === 'qwen36-27b-q4k-m')).toBe(false);
  expect(cases.some((entry) => entry.id === 'qwen35-9b-q4k-m')).toBe(false);
});

test('the default benchmark selection includes Inkling on RDNA and skips Gemma on every backend', () => {
  for (const casesFor of [
    defaultMetalCases,
    defaultRdnaCases,
    defaultIntelCases,
    defaultCudaCases,
  ]) {
    const cases = casesFor('/models');
    expect(cases.some((entry) => entry.id.startsWith('gemma'))).toBe(true);
    expect(
      cases
        .filter((entry) => benchmarkIncludesModel(entry.id))
        .some((entry) => entry.id.startsWith('gemma')),
    ).toBe(false);
  }
  const inkling = defaultRdnaCases('/models').find((entry) => entry.id === 'inkling-2-mini-q4-0')!;
  expect(benchmarkIncludesModel(inkling.id)).toBe(true);
  expect(inkling.context_tokens).toBe(4096);
  expect(benchmarkIncludesModel('gemma4-31b-q4k-m', new Set(['gemma4-31b-q4k-m']))).toBe(true);
  expect(benchmarkIncludesModel(inkling.id, new Set(['gemma4-31b-q4k-m']))).toBe(false);
});

test('RDNA case definitions include Muse, Gemma, and current Qwen rows', () => {
  const cases = defaultRdnaCases('/root/models');
  const muse = cases.find((entry) => entry.id === 'muse-glimmer-30b-q4k-m');
  const gemma26 = cases.find((entry) => entry.id === 'gemma4-26b-a4b-q4k-m');
  const gemma31 = cases.find((entry) => entry.id === 'gemma4-31b-q4k-m');
  const qwen38Dense = cases.find((entry) => entry.id === 'qwen38-27b-q4k-m');

  expect(muse?.model_path).toBe('/root/models/muse-glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf');
  expect(muse?.quant).toBe('Q4_K');
  expect(muse?.label).toBe('Muse Glimmer 1.5 30B Q4_K');
  expect(muse?.prompt_mode).toBe('chat');
  expect(muse?.prompt).toContain('benchmark screenshots');
  expect(muse?.max_tokens).toBe(96);

  expect(gemma26?.model_path).toBe('/root/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf');
  expect(gemma26?.prompt_mode).toBe('chat');
  expect(gemma26?.prompt).toContain('benchmark screenshots');
  expect(gemma26?.max_tokens).toBe(96);

  expect(gemma31?.model_path).toBe('/root/models/gemma-4-31B-it-Q4_K_M.gguf');
  expect(gemma31?.prompt_mode).toBe('chat');
  expect(gemma31?.prompt).toContain('benchmark screenshots');
  expect(gemma31?.max_tokens).toBe(96);

  expect(qwen38Dense?.model_path).toBe('/root/models/Qwen3.8-27B-Q4_K_M.gguf');
  expect(qwen38Dense?.prompt_mode).toBe('chat');
  expect(qwen38Dense?.prompt).toContain('benchmark screenshots');
  expect(qwen38Dense?.max_tokens).toBe(96);

  expect(cases.some((entry) => entry.id === 'qwen36-27b-q4k-m')).toBe(false);
  expect(cases.some((entry) => entry.id === 'qwen35-9b-q4k-m')).toBe(false);
});

test('default Intel cases use the remote managed cache layout', () => {
  const cases = defaultIntelCases('/remote/cache');
  expect(cases.map((entry) => entry.id)).toEqual(['gemma4-26b-a4b-q4k-m', 'gemma4-31b-q4k-m']);
  expect(cases.some((entry) => entry.id === 'qwen38-27b-q4k-m')).toBe(false);
  const gemma = cases.find((entry) => entry.id === 'gemma4-26b-a4b-q4k-m');

  expect(gemma?.model_path).toBe('/remote/cache/gemma4-26b-a4b-q4k-m/model.gguf');
  expect(gemma?.prompt_mode).toBe('chat');
  expect(gemma?.context_tokens).toBe(512);
  expect(gemma?.notes).toEqual(['Intel Arc through Vulkan']);
});

test('default CUDA cases exclude unvalidated Qwen 3.8 and retired Qwen 3.5 and 3.6 rows', () => {
  const ids = defaultCudaCases('/remote/models').map((entry) => entry.id);
  expect(ids).not.toContain('qwen38-27b-q4k-m');
  expect(ids).not.toContain('qwen36-27b-q4k-m');
  expect(ids).not.toContain('qwen35-9b-q4k-m');
});

test('model discovery skips retired Qwen GGUFs left on a host', async () => {
  // Remote discovery keys on the id canonicalized from each GGUF path.
  for (const file of [
    '/root/models/Qwen3.5-9B-Q4_K_M.gguf',
    '/root/models/Qwen3.6-27B-Q4_K_M.gguf',
    '/root/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf',
    '/root/models/qwen35-9b-q4k-m/model.gguf',
    '/root/models/Qwen3-0.6B-Q8_0.gguf',
    '/root/models/qwen3-0.6b-q8-0/model.gguf',
  ])
    expect(RETIRED_BENCHMARK_MODEL_IDS.has(canonicalModelIdFromPath(file))).toBe(true);
  for (const file of [
    '/root/models/Qwen3.8-27B-Q4_K_M.gguf',
    '/root/models/qwen4-35b-a3b-q4k-m/Qwen4-35B-A3B-Q4_K_M.gguf',
  ])
    expect(RETIRED_BENCHMARK_MODEL_IDS.has(canonicalModelIdFromPath(file))).toBe(false);

  const root = mkdtempSync(join(tmpdir(), 'zinc-discovery-'));
  try {
    for (const id of ['qwen35-9b-q4k-m', 'qwen36-27b-q4k-m', 'qwen38-27b-q4k-m']) {
      mkdirSync(join(root, id));
      writeFileSync(join(root, id, 'model.gguf'), '');
    }
    const cases = await discoverMetalCases(root);
    expect(cases.map((entry) => entry.id)).toEqual(['qwen38-27b-q4k-m']);
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('llama device args support Intel Vulkan0 and no-device modes', () => {
  expect(llamaDeviceArgs('Vulkan0')).toEqual(['--device', 'Vulkan0']);
  expect(llamaDeviceArgs('none')).toEqual([]);
  expect(llamaDeviceArgs(null)).toEqual([]);
});

test('the llama.cpp baseline is labelled from the device it ran on', () => {
  expect(llamaBackendLabel('ROCm0')).toBe('HIP / ROCm');
  expect(llamaBackendLabel('Vulkan1')).toBe('Vulkan');
  expect(llamaBackendLabel(null)).toBe('Vulkan');
});

test('performance suite canonicalizes and labels current Qwen GGUFs', () => {
  expect(canonicalModelIdFromPath('/tmp/Qwen3.8-27B-Q4_K_M.gguf')).toBe('qwen38-27b-q4k-m');
  expect(canonicalModelIdFromPath('/tmp/Qwen_Qwen3.8-27B-Q4_K_M.gguf')).toBe('qwen38-27b-q4k-m');
  expect(canonicalModelIdFromPath('/tmp/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf')).toBe(
    'qwen36-35b-a3b-q4k-xl',
  );
  expect(canonicalModelIdFromPath('/tmp/Qwen3.6-27B-Q4_K_M.gguf')).toBe('qwen36-27b-q4k-m');
  expect(canonicalModelIdFromPath('/tmp/Qwen_Qwen3.6-27B-Q4_K_M.gguf')).toBe('qwen36-27b-q4k-m');
  expect(canonicalModelIdFromPath('/tmp/models/qwen36-35b-a3b-q4k-xl/model.gguf')).toBe(
    'qwen36-35b-a3b-q4k-xl',
  );
  expect(guessFamily('qwen38-27b-q4k-m')).toBe('Qwen 3.8');
  expect(guessFamily('qwen36-35b-a3b-q4k-xl')).toBe('Qwen 3.6');
  expect(guessFamily('qwen36-27b-q4k-m')).toBe('Qwen 3.6');
});

test('performance suite canonicalizes RDNA Gemma GGUF filenames to published ids', () => {
  expect(canonicalModelIdFromPath('/root/models/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf')).toBe(
    'gemma4-26b-a4b-q4k-m',
  );
  expect(canonicalModelIdFromPath('/root/models/gemma-4-31B-it-Q4_K_M.gguf')).toBe(
    'gemma4-31b-q4k-m',
  );
  expect(guessFamily('gemma4-26b-a4b-q4k-m')).toBe('Gemma 4');
});

test('local ZINC command prefers managed model ids when using the default cache', () => {
  const cmd = localZincCommand({
    model_id: 'qwen35-9b-q4k-m',
    model_path: `${DEFAULT_LOCAL_MODEL_ROOT}/qwen35-9b-q4k-m/model.gguf`,
    prompt_mode: 'raw',
    prompt: 'The capital of France is',
    max_tokens: 8,
    context_tokens: 512,
  });
  expect(cmd).toContain('--model-id qwen35-9b-q4k-m');
  expect(cmd).toContain('--context 512');
  expect(cmd).not.toContain(' -m ');
});

test('RDNA ZINC command preserves chat prompt mode', () => {
  const cmd = rdnaZincCommand(
    {
      model_path: '/root/models/gpt.gguf',
      prompt_mode: 'chat',
      prompt: 'What is the capital of France?',
      max_tokens: 48,
    },
    {
      host: 'bench.local',
      user: 'root',
      port: '2222',
      workdir: '/root/zinc',
    },
  );

  expect(cmd).toContain('./zig-out/bin/zinc');
  expect(cmd).toContain('--chat');
  expect(cmd).toContain('--prompt');
  expect(cmd).toContain('pp_dpm_mclk');
  expect(cmd).toContain('power_dpm_force_performance_level');
  expect(cmd).toContain('done; true && cd');
  expect(cmd).not.toContain('do;');
  expect(cmd).not.toContain('then;');
});

test('Intel ZINC command does not inject RDNA-specific environment', () => {
  const cmd = intelZincCommand(
    {
      model_path: '/home/tempuser/.cache/zinc/models/models/qwen35-9b-q4k-m/model.gguf',
      prompt_mode: 'raw',
      prompt: 'The capital of France is',
      max_tokens: 8,
      context_tokens: 512,
    },
    {
      host: 'intel.local',
      user: 'tempuser',
      port: '8888',
      workdir: '/home/tempuser/zinc',
      env: {},
    },
  );

  expect(cmd).toContain('tempuser@intel.local');
  expect(cmd).toContain('./zig-out/bin/zinc');
  expect(cmd).toContain('--context 512');
  expect(cmd).not.toContain('RADV_PERFTEST');
  expect(cmd).not.toContain('--chat');
});

test('Intel ZINC command can pin a temporary SSH key', () => {
  const cmd = intelZincCommand(
    {
      model_path: '/home/tempuser/.cache/zinc/models/models/qwen35-9b-q4k-m/model.gguf',
      prompt_mode: 'raw',
      prompt: 'The capital of France is',
      max_tokens: 8,
      context_tokens: 512,
    },
    {
      host: 'intel.local',
      user: 'tempuser',
      port: '8888',
      sshKey: '/tmp/zinc_key',
      workdir: '/home/tempuser/zinc',
      env: {},
    },
  );

  expect(cmd).toContain("ssh -i '/tmp/zinc_key' -o IdentitiesOnly=yes");
  expect(cmd).toContain('ConnectTimeout=15');
  expect(cmd).toContain('-p 8888 tempuser@intel.local');
});

test('Intel ZINC command supports temporary password auth without embedding the secret', () => {
  const cmd = intelZincCommand(
    {
      model_path: '/home/tempuser/.cache/zinc/models/models/qwen35-9b-q4k-m/model.gguf',
      prompt_mode: 'raw',
      prompt: 'The capital of France is',
      max_tokens: 8,
      context_tokens: 512,
    },
    {
      host: 'intel.local',
      user: 'tempuser',
      port: '8888',
      sshPasswordEnvVar: 'ZINC_INTEL_SSH_PASSWORD',
      workdir: '/home/tempuser/zinc',
      env: {},
    },
  );

  expect(cmd).toContain('SSH_ASKPASS=');
  expect(cmd).toContain('SSH_ASKPASS_REQUIRE=force');
  expect(cmd).toContain('NumberOfPasswordPrompts=1');
  expect(cmd).toContain('ConnectTimeout=15');
  expect(cmd).toContain('StrictHostKeyChecking=accept-new');
  expect(cmd).toContain('ZINC_INTEL_SSH_PASSWORD');
  expect(cmd).not.toContain('actual-secret');
});

test('RDNA startup failure detection spots unsupported model architecture logs', () => {
  const failure = detectRdnaServerStartupFailure(`
llama_model_load: error loading model: error loading model architecture: unknown model architecture: 'gemma4'
srv load_model: failed to load model
main: exiting due to model loading error
`);

  expect(failure).toBe("unknown model architecture: 'gemma4'");
  expect(
    detectRdnaServerStartupFailure(
      'error while handling argument "--device": invalid device: Vulkan1',
    ),
  ).toBe('error while handling argument "--device": invalid device: Vulkan1');
  expect(detectRdnaServerStartupFailure('server ready')).toBeNull();
});

test('benchmark failure reasons do not publish shell commands', () => {
  const error = new Error(
    'Command failed (1): remote benchmark command with private args\nprivate details',
  );
  expect(benchmarkFailureReason('ZINC run failed', error)).toBe(
    'ZINC run failed: command exited unsuccessfully (1).',
  );
  const diagnostic = new Error(
    'Command failed (1): remote benchmark command with private args\nerr(zinc): Failed to init inference engine: QueueSubmitFailed',
  );
  expect(benchmarkFailureReason('ZINC run failed', diagnostic)).toBe(
    'ZINC run failed: err(zinc): Failed to init inference engine: QueueSubmitFailed',
  );
  expect(
    benchmarkFailureReason('Intel baseline failed', new Error('Remote server failed to start')),
  ).toBe('Intel baseline failed: Remote server failed to start');
});

test('remote SSH failure summaries omit private endpoints', () => {
  const error = new Error(
    'Command failed (255): ssh -p 2222 tempuser@bench-host.example.invalid true\nssh: connect to host bench-host.example.invalid port 2222: Operation timed out',
  );
  error.stderr = 'ssh: connect to host bench-host.example.invalid port 2222: Operation timed out\n';
  expect(remoteSshFailureSummary(error)).toBe(
    'ssh: connect to host <host> port <port>: Operation timed out',
  );
  expect(benchmarkFailureReason('Intel preflight failed', error)).toBe(
    'Intel preflight failed: ssh: connect to host <host> port <port>: Operation timed out',
  );
});

test('performance suite rsync excludes local secrets and run state', () => {
  const source = readFileSync(new URL('./performance_suite.mjs', import.meta.url), 'utf8');
  expect(source).toContain("--exclude '.git'");
  expect(source).toContain("--exclude '.env'");
  expect(source).toContain("--exclude '.env.*'");
  expect(source).toContain("--exclude '.zinc_rt_autopilot'");
});

test('benchmark suite uses a multi-scenario matrix instead of a single prompt', () => {
  const qwen = defaultScenarioDefsForModel(
    'qwen35-9b-q4k-m',
    'raw',
    defaultPromptForModelId('qwen35-9b-q4k-m'),
  );
  expect(qwen.map((scenario) => scenario.id)).toEqual([
    'core',
    'context-medium',
    'context-long',
    'decode-extended',
  ]);
  expect(qwen.map((scenario) => scenario.label)).toEqual([
    'Quick Chat',
    'Coding Review',
    'Incident Context',
    'Long Coding Draft',
  ]);
  expect(qwen[1]?.prompt).not.toBe(qwen[0]?.prompt);
  expect(qwen[1]?.prompt).toContain('src/cache.ts');
  expect(qwen[1]?.max_tokens).toBe(160);
  expect(qwen[2]?.prompt).toContain('Incident notes');
  expect(qwen[2]?.max_tokens).toBe(128);
  expect(qwen[3]?.prompt).toContain('stable benchmark preset');
  expect(qwen[3]?.max_tokens).toBe(256);
});

test('benchmark suite measures all ZINC scenarios before starting baselines', () => {
  const phases = buildMeasurementPhases('qwen36-35b-a3b-q4k-xl', 'raw', 'The capital of France is');
  expect(phases.map((phase) => phase.phase)).toEqual([
    'zinc',
    'zinc',
    'zinc',
    'zinc',
    'baseline',
    'baseline',
    'baseline',
    'baseline',
  ]);
  expect(phases.slice(0, 4).map((phase) => phase.scenarioDef.id)).toEqual([
    'core',
    'context-medium',
    'context-long',
    'decode-extended',
  ]);
  expect(phases.slice(4).map((phase) => phase.scenarioDef.id)).toEqual([
    'core',
    'context-medium',
    'context-long',
    'decode-extended',
  ]);
});

test('benchmark suite can split ZINC and baseline phases for clean reboot runs', () => {
  const zincOnly = buildMeasurementPhases(
    'qwen36-35b-a3b-q4k-xl',
    'raw',
    'The capital of France is',
    'zinc',
  );
  expect(zincOnly.map((phase) => phase.phase)).toEqual(['zinc', 'zinc', 'zinc', 'zinc']);

  const baselineOnly = buildMeasurementPhases(
    'qwen36-35b-a3b-q4k-xl',
    'raw',
    'The capital of France is',
    'baseline',
  );
  expect(baselineOnly.map((phase) => phase.phase)).toEqual([
    'baseline',
    'baseline',
    'baseline',
    'baseline',
  ]);
});

test('benchmark suite can filter scenarios for targeted optimization runs', () => {
  const phases = buildMeasurementPhases(
    'qwen35-9b-q4k-m',
    'raw',
    'The capital of France is',
    'all',
    new Set(['core', 'decode-extended']),
  );
  expect(phases.map((phase) => `${phase.phase}:${phase.scenarioDef.id}`)).toEqual([
    'zinc:core',
    'zinc:decode-extended',
    'baseline:core',
    'baseline:decode-extended',
  ]);
  expect(() =>
    buildMeasurementPhases(
      'qwen35-9b-q4k-m',
      'raw',
      'The capital of France is',
      'all',
      new Set(['unknown']),
    ),
  ).toThrow(/Unknown scenario/);
});

test('parseDotEnv handles export lines and quotes', () => {
  const env = parseDotEnv(`
    export ZINC_HOST=bench.local
    ZINC_USER="root"
    ZINC_PORT='2222'
  `);
  expect(env.ZINC_HOST).toBe('bench.local');
  expect(env.ZINC_USER).toBe('root');
  expect(env.ZINC_PORT).toBe('2222');
});

test('RDNA node selection prefers node-specific environment keys', () => {
  const env = parseDotEnv(`
    ZINC_RDNA_NODE=rdna2
    ZINC_RDNA_HOST=rdna-default.local
    ZINC_RDNA_USER=root
    ZINC_RDNA_PORT=22
    ZINC_RDNA2_HOST=rdna-two.local
    ZINC_RDNA2_USER=bench
    ZINC_RDNA2_PORT=2222
  `);

  expect(rdnaNodeEnvKey('rdna-2', 'HOST')).toBe('ZINC_RDNA_2_HOST');
  expect(rdnaEnvValue(env, { envMap: {} }, 'HOST', 'ZINC_RDNA_HOST', 'ZINC_HOST')).toBe(
    'rdna-two.local',
  );
  expect(
    rdnaEnvValue(env, { envMap: {}, rdnaNode: 'rdna1' }, 'HOST', 'ZINC_RDNA_HOST', 'ZINC_HOST'),
  ).toBe('rdna-default.local');
  expect(rdnaEnvValue(env, { envMap: {} }, 'USER', 'ZINC_RDNA_USER', 'ZINC_USER')).toBe('bench');
  expect(rdnaEnvValue(env, { envMap: {} }, 'PORT', 'ZINC_RDNA_PORT', 'ZINC_PORT')).toBe('2222');
});

test('parseZincCliOutput extracts prompt, prefill, decode, and output preview', () => {
  const parsed = parseZincCliOutput(`
info(zinc): Prompt tokens (25): { 1, 2, 3 }
info(forward): Prefill: 25 tokens in 40716.9 ms (0.6 tok/s)
info(forward): Generated 8 tokens in 1269.5 ms — 0.79 tok/s (1269.5 ms/tok)
info(zinc): Output (1 tokens): Paris
`);

  expect(parsed.promptTokens).toBe(25);
  expect(parsed.prefillMs).toBe(40716.9);
  expect(parsed.prefillTps).toBe(0.6);
  expect(parsed.decodeTps).toBe(0.79);
  expect(parsed.msPerToken).toBe(1269.5);
  expect(parsed.outputPreview).toBe('Paris');
});

test('parseZincCliOutput accepts Vulkan-style prefill complete lines', () => {
  const parsed = parseZincCliOutput(`
info(zinc): Prompt tokens (10): { 1, 2, 3 }
info(forward): Prefill complete: 10 tokens in 1.3 ms (7459.27 tok/s)
info(forward): Generated 8 tokens in 61.4 ms — 130.32 tok/s (7.7 ms/tok)
info(zinc): Output text: Paris.
`);

  expect(parsed.promptTokens).toBe(10);
  expect(parsed.prefillMs).toBe(1.3);
  expect(parsed.prefillTps).toBeCloseTo(7459.27, 2);
  expect(parsed.decodeTps).toBe(130.32);
  expect(parsed.outputPreview).toContain('Paris.');
});

test('parseZincCliOutput tolerates missing prefill lines and parses output text', () => {
  const parsed = parseZincCliOutput(`
info(zinc): Prompt tokens (5): { 1, 2, 3 }
info(forward): Generated 8 tokens in 61.4 ms — 130.32 tok/s (7.7 ms/tok)
info(zinc): Output text:  Paris.
A. True
info(zinc): Output tokens (8): first20={ 1, 2, 3 }
`);

  expect(parsed.promptTokens).toBe(5);
  expect(parsed.prefillTokens).toBe(5);
  expect(parsed.prefillMs).toBeNull();
  expect(parsed.prefillTps).toBeNull();
  expect(parsed.decodeTps).toBe(130.32);
  expect(parsed.outputPreview).toContain('Paris.');
});

test('parseZincServerOutput combines OpenAI response usage with server log timings', () => {
  const parsed =
    parseZincServerOutput(`{"id":"cmpl-1","object":"text_completion","choices":[{"index":0,"text":" Command shape","finish_reason":"length"}],"usage":{"prompt_tokens":64,"completion_tokens":32,"total_tokens":96}}
__ZINC_TIMING__
info(forward): Prefill: 64 tokens in 183.1 ms (349.62 tok/s)
info(forward): Generated 32 tokens in 977.9 ms — 32.72 tok/s (30.6 ms/tok)
`);

  expect(parsed.promptTokens).toBe(64);
  expect(parsed.prefillTokens).toBe(64);
  expect(parsed.prefillMs).toBe(183.1);
  expect(parsed.prefillTps).toBe(349.62);
  expect(parsed.generatedTokens).toBe(32);
  expect(parsed.decodeTps).toBe(32.72);
  expect(parsed.outputPreview).toBe('Command shape');
  expect(parsed.prefillTimingScope).toBeUndefined();
});

test('a recorded server prefill scope applies only to the corresponding request timers', () => {
  const scoped = (scope: string, promptMs = 200) =>
    parseZincServerOutput(`${JSON.stringify({
      usage: { prompt_tokens: 64, completion_tokens: 32 },
      timings: {
        prompt_n: 56,
        prompt_ms: promptMs,
        prompt_per_second: 280,
        prefill_timing_scope: scope,
      },
    })}
__ZINC_TIMING__
info(forward): Prefill: 64 tokens in 183.1 ms (349.62 tok/s)
info(forward): Generated 32 tokens in 977.9 ms — 32.72 tok/s (30.6 ms/tok)
`);
  const scope = 'target-and-draft-prefill';
  const sample = scoped(scope);
  expect(sample).toMatchObject({
    promptTokens: 64,
    prefillTokens: 56,
    prefillMs: 200,
    prefillTps: 280,
    prefillTimingScope: scope,
  });
  expect(createStats('ZINC', [sample, sample]).prefill_timing_scope).toBe(scope);
  for (const other of [scoped('target-prefill'), scoped('unrecognized'), scoped(scope, 0)]) {
    expect(createStats('ZINC', [sample, other]).prefill_timing_scope).toBeUndefined();
  }
});

test('parseZincServerOutput captures reasoning-only chat responses', () => {
  const parsed =
    parseZincServerOutput(`{"choices":[{"message":{"content":"","reasoning_content":"Use identical prompts and warmups."}}],"usage":{"prompt_tokens":49,"completion_tokens":16}}
__ZINC_TIMING__
info(forward): Prefill: 49 tokens in 100.0 ms (490.00 tok/s)
info(forward): Generated 16 tokens in 200.0 ms — 80.00 tok/s (12.5 ms/tok)
`);

  expect(parsed.outputPreview).toBe('Use identical prompts and warmups.');
});

test('parseZincServerOutput rejects an empty generation', () => {
  expect(() =>
    parseZincServerOutput(`{"choices":[{"text":""}],"usage":{"prompt_tokens":49,"completion_tokens":0}}
__ZINC_TIMING__
info(forward): Prefill: 49 tokens in 0.0 ms (0.00 tok/s)
info(forward): Generated 0 tokens in 0.0 ms — 0.00 tok/s (0.0 ms/tok)
`),
  ).toThrow('no generated tokens');
});

test('RDNA ZINC server payload keeps the preloaded GGUF active', () => {
  const raw = buildZincOpenAiPayload({
    prompt_mode: 'raw',
    prompt: 'The capital of France is',
    max_tokens: 32,
  });
  expect(raw).toEqual({
    prompt: 'The capital of France is',
    max_tokens: 32,
    temperature: 0,
    stream: false,
  });
  expect(raw).not.toHaveProperty('model');

  const chat = buildZincOpenAiPayload({
    prompt_mode: 'chat',
    prompt: 'Tell me about C++',
    max_tokens: 48,
  });
  expect(chat).toEqual({
    messages: [
      { role: 'system', content: BENCH_SYSTEM_PROMPT },
      { role: 'user', content: 'Tell me about C++' },
    ],
    max_tokens: 48,
    temperature: 0,
    stream: false,
    enable_thinking: false,
    chat_template_kwargs: { enable_thinking: false },
  });
  expect(chat).not.toHaveProperty('model');
});

test('both engines get the same chat prompt apart from the model id', () => {
  const caseDef = { prompt_mode: 'chat', prompt: 'Tell me about C++', max_tokens: 48 };
  const { model, ...llama } = buildOpenAiPayload(caseDef);
  expect(model).toBe('q');
  expect(buildZincOpenAiPayload(caseDef)).toEqual(llama);
});

test('Qwen4 is an RDNA ROCm-only chat case on the merged upstream GGUF', () => {
  const qwen4 = defaultRdnaCases('/root/models').find(
    (entry) => entry.id === 'qwen4-35b-a3b-q4k-m',
  );
  expect(qwen4?.model_path).toBe('/root/models/qwen4-35b-a3b-q4k-m/Qwen4-35B-A3B-Q4_K_M.gguf');
  expect(qwen4?.backends).toEqual(['rocm']);
  expect(qwen4?.prompt_mode).toBe('chat');
  expect(benchmarkIncludesModel('qwen4-35b-a3b-q4k-m')).toBe(true);
  // Every other RDNA case runs on both backends.
  expect(
    defaultRdnaCases('/root/models')
      .filter((entry) => entry.backends)
      .map((entry) => entry.id),
  ).toEqual(['qwen4-35b-a3b-q4k-m']);
});

test('Inkling benchmark requests zero reasoning effort through each server', () => {
  const [entry] = defaultRdnaCases('/models');
  const reference = buildOpenAiPayload(entry);
  const zinc = buildZincOpenAiPayload(entry);
  expect(reference.reasoning_effort).toBe('none');
  expect(zinc.enable_thinking).toBe(false);
  expect(zinc).not.toHaveProperty('reasoning_effort');
  expect(zinc.messages).toEqual(reference.messages);
});

test('prompt parity tolerates a BOS but flags a different template', () => {
  expect(promptTokensMatch(46, 47)).toBe(true);
  expect(promptTokensMatch(60, 60)).toBe(true);
  expect(promptTokensMatch(49, 51)).toBe(false);
  expect(promptTokensMatch(357, 353)).toBe(false);
  expect(promptTokensMatch(47, 87)).toBe(false);
  expect(promptTokensMatch(66, 87)).toBe(false);
  expect(promptTokensMatch(null, 87)).toBe(null);
  const metric = (m: number) => ({ median: m });
  const cmp = buildComparison(
    {
      speculative_decoding: { enabled: false },
      prompt_tokens: 47,
      decode_tps: metric(30),
      prefill_tps: metric(300),
    },
    {
      speculative_decoding: { enabled: false },
      prompt_tokens: 87,
      decode_tps: metric(28),
      prefill_tps: metric(200),
    },
  )!;
  expect(cmp.prompt_token_delta).toBe(-40);
  expect(cmp.prompt_parity).toBe(false);
});

test('remote llama-server baselines disable prompt cache for prefill timing', () => {
  const args = rdnaLlamaServerArgs(
    { model_path: '/path/to/model.gguf' },
    { serverDeviceArgs: ['--device', 'ROCm0'] },
    '/path/to/llama-server',
    9090,
  );
  expect(args).toContain('--no-cache-prompt');
  expect(args[args.indexOf('--parallel') + 1]).toBe('1');
});

test('local llama-server baselines disable prompt cache for prefill timing', () => {
  const src = readFileSync(new URL('./performance_suite.mjs', import.meta.url), 'utf8');
  const launchStart = src.indexOf('async function launchLocalLlamaServer');
  expect(launchStart).toBeGreaterThanOrEqual(0);
  const launchBody = src.slice(launchStart, launchStart + 4000);
  expect(launchBody).toMatch(/['"]--no-cache-prompt['"]/);
});

test('remote ZINC benchmark server uses one slot for single-request comparisons', () => {
  const args = rdnaZincServerArgs({ model_path: '/path/to/model.gguf' }, { zincDevice: 0 }, 9090);
  expect(args[args.indexOf('--parallel') + 1]).toBe('1');
  expect(args[args.indexOf('-d') + 1]).toBe('0');
});

test('RDNA server arguments use the same default and requested context capacity', () => {
  for (const context of [undefined, 32768]) {
    const model = { model_path: '/path/to/model.gguf', context_tokens: context };
    const zinc = rdnaZincServerArgs(model, { zincDevice: 0 }, 9090);
    const llama = rdnaLlamaServerArgs(model, {}, '/path/to/llama-server', 9091);
    const expected = String(context ?? 4096);
    expect(zinc[zinc.indexOf('--context') + 1]).toBe(expected);
    expect(llama[llama.indexOf('--ctx-size') + 1]).toBe(expected);
    expect(zinc[zinc.indexOf('-m') + 1]).toBe(model.model_path);
    expect(llama[llama.indexOf('-m') + 1]).toBe(model.model_path);
  }
  expect(parseArgs(['--rdna-context', '32768']).rdnaContext).toBe(32768);
});

test('invalid RDNA context overrides are rejected before model startup', () => {
  for (const value of ['0', '-1', 'NaN', '1.5', '4294967296']) {
    expect(() => parseArgs(['--rdna-context', value])).toThrow('positive 32-bit integer');
    const model = { model_path: '/path/to/model.gguf', context_tokens: Number(value) };
    expect(() => rdnaZincServerArgs(model, {}, 9090)).toThrow('positive 32-bit integer');
    expect(() => rdnaLlamaServerArgs(model, {}, '/path/to/llama-server', 9091)).toThrow(
      'positive 32-bit integer',
    );
  }
  expect(() => parseArgs(['--rdna-context'])).toThrow('positive 32-bit integer');
});

test('RDNA ZINC timing wait is bounded after the API response', () => {
  expect(zincServerTimingWaitSeconds(12_000)).toBe(10);
  expect(zincServerTimingWaitSeconds(65_000)).toBe(60);
  expect(zincServerTimingWaitSeconds(1_800_000)).toBe(60);
});

test('parseLlamaCliOutput extracts prompt and decode timings', () => {
  const parsed = parseLlamaCliOutput(`
llama_print_timings: prompt eval time =   152.58 ms /    16 tokens (    9.54 ms per token,   104.87 tokens per second)
llama_print_timings:        eval time =   474.72 ms /    15 runs   (   31.65 ms per token,    31.60 tokens per second)
`);

  expect(parsed.promptTokens).toBe(16);
  expect(parsed.prefillTps).toBe(104.87);
  expect(parsed.generatedTokens).toBe(15);
  expect(parsed.decodeTps).toBe(31.6);
  expect(parsed.msPerToken).toBeCloseTo(31.648, 3);
});

test('parseLlamaCppVersionOutput extracts version and commit from llama.cpp --version output', () => {
  const parsed = parseLlamaCppVersionOutput(`
load_backend: loaded BLAS backend from /opt/homebrew/Cellar/ggml/0.9.11/libexec/libggml-blas.so
version: 8610 (2b86e5cae)
built with AppleClang 17.0.0.17000604 for Darwin arm64
`);

  expect(parsed?.version).toBe('8610');
  expect(parsed?.commit).toBe('2b86e5cae');

  const latest = parseLlamaCppVersionOutput('version: 0.3.0-dev (build 2325, commit 8887a48f0)');
  expect(latest?.version).toBe('0.3.0-dev');
  expect(latest?.commit).toBe('8887a48f0');
});

test('parseOpenAiCompletionOutput extracts throughput from server JSON', () => {
  const parsed = parseOpenAiCompletionOutput(
    JSON.stringify({
      usage: {
        prompt_tokens: 24,
        completion_tokens: 128,
      },
      timings: {
        prompt_per_second: 220.5,
        predicted_per_second: 107.2,
      },
      choices: [{ text: ' Paris' }],
    }),
  );

  expect(parsed.promptTokens).toBe(24);
  expect(parsed.prefillTokens).toBe(24);
  expect(parsed.prefillMs).toBeCloseTo((24 / 220.5) * 1000, 6);
  expect(parsed.prefillTps).toBe(220.5);
  expect(parsed.decodeMs).toBeCloseTo((128 / 107.2) * 1000, 6);
  expect(parsed.decodeTps).toBe(107.2);
  expect(parsed.msPerToken).toBeCloseTo(1000 / 107.2, 6);
  expect(parsed.outputPreview).toBe('Paris');
});

test('parseOpenAiCompletionOutput uses llama-server timing token counts for cached prompts', () => {
  const parsed = parseOpenAiCompletionOutput(
    JSON.stringify({
      usage: {
        prompt_tokens: 73,
        completion_tokens: 256,
      },
      timings: {
        prompt_n: 5,
        prompt_ms: 44.02,
        prompt_per_second: 113.59763716914688,
        predicted_per_second: 60.9357832057173,
      },
      choices: [{ message: { content: 'Implementation plan' } }],
    }),
  );

  expect(parsed.promptTokens).toBe(73);
  expect(parsed.prefillTokens).toBe(5);
  expect(parsed.prefillMs).toBe(44.02);
  expect(parsed.prefillTps).toBeCloseTo(113.59763716914688, 6);
  expect(parsed.decodeMs).toBeCloseTo((256 / 60.9357832057173) * 1000, 6);
  expect(parsed.outputPreview).toBe('Implementation plan');
});

test('parseOpenAiCompletionOutput captures llama-server reasoning output', () => {
  const parsed = parseOpenAiCompletionOutput(
    JSON.stringify({
      usage: { prompt_tokens: 32, completion_tokens: 16 },
      timings: { prompt_per_second: 200, predicted_per_second: 50 },
      choices: [{ message: { content: '', reasoning_content: 'Compare the two runs fairly.' } }],
    }),
  );

  expect(parsed.outputPreview).toBe('Compare the two runs fairly.');
});

test('output quality accepts a Markdown table delimiter after its matching header', () => {
  const preview = [
    '# Stable benchmark plan',
    'Use one warmup and five measured runs.',
    '| Flag | Description | Default |',
    '|------|-------------|---------|',
    '| --runs | Measured repetitions | 5 |',
  ].join('\n');
  expect(outputQualityStatus(preview, 256).tone).toBe('positive');
  expect(outputQualityStatus('Flag | Default\n:------ | ------:\n--runs | 5', 64).tone).toBe(
    'positive',
  );
});

test('table syntax does not hide malformed separators, control tokens or repetition', () => {
  expect(outputQualityStatus('|------|-------------|---------|', 64).tone).toBe('caution');
  expect(outputQualityStatus('One | Two\n|------|-------------|---------|', 64).tone).toBe(
    'caution',
  );
  expect(
    outputQualityStatus('Flag | Default\n------ | ------\n' + '------ | ------\n'.repeat(8), 64)
      .tone,
  ).toBe('caution');
  expect(outputQualityStatus('Flag | Default\n------ | ------\n<|im_end|> | 5', 64).tone).toBe(
    'caution',
  );
  expect(
    outputQualityStatus('Flag | Default\n------ | ------\n' + 'Keep testing. '.repeat(12), 64).tone,
  ).toBe('caution');
});

test('summarizeValues includes median, p95, and stddev', () => {
  const summary = summarizeValues([10, 20, 30, 40]);
  expect(summary?.avg).toBe(25);
  expect(summary?.median).toBe(25);
  expect(summary?.p95).toBe(38.5);
  expect(summary?.stddev).toBeGreaterThan(11);
});

test('buildComparison adds prompt and latency deltas', () => {
  const comparison = buildComparison(
    {
      name: 'ZINC',
      speculative_decoding: { enabled: false },
      prompt_tokens: 10,
      generated_tokens: 20,
      prefill_tps: { median: 50, avg: 50 },
      decode_tps: { median: 40, avg: 40 },
      total_latency_ms: { median: 2500, avg: 2500 },
      end_to_end_tps: { median: 30, avg: 30 },
    },
    {
      name: 'llama.cpp',
      speculative_decoding: { enabled: false },
      prompt_tokens: 10,
      generated_tokens: 20,
      prefill_tps: { median: 100, avg: 100 },
      decode_tps: { median: 80, avg: 80 },
      total_latency_ms: { median: 2000, avg: 2000 },
      end_to_end_tps: { median: 60, avg: 60 },
    },
  );

  expect(comparison?.pct_of_baseline).toBe(50);
  expect(comparison?.prompt_pct_of_baseline).toBe(50);
  expect(comparison?.latency_pct_of_baseline).toBe(125);
  expect(comparison?.latency_delta_ms).toBe(500);
  expect(comparison?.end_to_end_pct_of_baseline).toBe(50);
  expect(comparison?.end_to_end_delta_tps).toBe(-30);
  expect(comparison?.overall_pct_of_baseline).toBe(50);
  expect(comparison?.zinc_overall_tps).toBeCloseTo(42.857, 3);
  expect(comparison?.baseline_overall_tps).toBeCloseTo(85.714, 3);
  expect(comparison?.overall_delta_tps).toBeCloseTo(-42.857, 3);
});

test('buildComparison uses measured prefill tokens for cached server timings', () => {
  const comparison = buildComparison(
    {
      name: 'ZINC',
      speculative_decoding: { enabled: false },
      prompt_tokens: 70,
      prefill_tokens: 70,
      generated_tokens: 256,
      prefill_tps: { median: 325.02, avg: 325.02 },
      decode_tps: { median: 63.35, avg: 63.35 },
    },
    {
      name: 'llama.cpp',
      speculative_decoding: { enabled: false },
      prompt_tokens: 73,
      prefill_tokens: 5,
      generated_tokens: 256,
      prefill_tps: { median: 113.59763716914688, avg: 113.59763716914688 },
      decode_tps: { median: 60.9357832057173, avg: 60.9357832057173 },
    },
    { expectedGeneratedTokens: 256 },
  );

  expect(comparison?.baseline_overall_seconds).toBeCloseTo(
    5 / 113.59763716914688 + 256 / 60.9357832057173,
    6,
  );
  expect(comparison?.baseline_overall_seconds).toBeLessThan(4.3);
  expect(comparison?.zinc_overall_seconds).toBeCloseTo(70 / 325.02 + 256 / 63.35, 6);
});

test('buildComparison rates overall by backend wall time, not mixed throughput averages', () => {
  const comparison = buildComparison(
    {
      name: 'ZINC',
      speculative_decoding: { enabled: false },
      prompt_tokens: 36,
      generated_tokens: 96,
      prefill_tps: { median: 45.4, avg: 45.4 },
      decode_tps: { median: 50.46, avg: 50.46 },
    },
    {
      name: 'llama.cpp',
      speculative_decoding: { enabled: false },
      prompt_tokens: 35,
      generated_tokens: 96,
      prefill_tps: { median: 2820, avg: 2820 },
      decode_tps: { median: 55.64533518199503, avg: 55.64533518199503 },
    },
    { expectedGeneratedTokens: 96 },
  );

  expect(comparison?.prompt_pct_of_baseline).toBeCloseTo(1.61, 2);
  expect(comparison?.pct_of_baseline).toBeCloseTo(90.68, 2);
  expect(comparison?.zinc_overall_tps).toBeCloseTo(48.971, 3);
  expect(comparison?.baseline_overall_tps).toBeCloseTo(75.39, 3);
  expect(comparison?.overall_pct_of_baseline).toBeCloseTo(64.465, 3);
  expect(comparison?.overall_delta_tps).toBeCloseTo(-26.419, 3);
});

test('buildComparison withholds overall percentage for early-stop rows', () => {
  const comparison = buildComparison(
    {
      name: 'ZINC',
      speculative_decoding: { enabled: false },
      prompt_tokens: 36,
      generated_tokens: 2,
      prefill_tps: { median: 85, avg: 85 },
      decode_tps: { median: 140, avg: 140 },
    },
    {
      name: 'llama.cpp',
      speculative_decoding: { enabled: false },
      prompt_tokens: 35,
      generated_tokens: 96,
      prefill_tps: { median: 160, avg: 160 },
      decode_tps: { median: 100, avg: 100 },
    },
    { expectedGeneratedTokens: 96 },
  );

  expect(comparison?.pct_of_baseline).toBe(140);
  expect(comparison?.overall_pct_of_baseline).toBeNull();
  expect(comparison?.overall_comparable).toBe(false);
  expect(comparison?.overall_delta_tps).toBeNull();
});

test('buildArtifact skips non-comparable core rows for model headlines', () => {
  const artifact = buildArtifact([
    {
      id: 'intel',
      label: 'Intel',
      models: [
        {
          id: 'm',
          label: 'Model',
          scenarios: [
            {
              id: 'core',
              max_tokens: 64,
              zinc: {
                name: 'ZINC',
                speculative_decoding: { enabled: false },
                prompt_tokens: 0,
                generated_tokens: 2,
                decode_tps: { median: 200, avg: 200 },
              },
              baseline: {
                name: 'llama.cpp',
                speculative_decoding: { enabled: false },
                prompt_tokens: 0,
                generated_tokens: 64,
                decode_tps: { median: 50, avg: 50 },
              },
            },
            {
              id: 'context-long',
              max_tokens: 64,
              zinc: {
                name: 'ZINC',
                speculative_decoding: { enabled: false },
                prompt_tokens: 0,
                generated_tokens: 64,
                decode_tps: { median: 40, avg: 40 },
              },
              baseline: {
                name: 'llama.cpp',
                speculative_decoding: { enabled: false },
                prompt_tokens: 0,
                generated_tokens: 64,
                decode_tps: { median: 50, avg: 50 },
              },
            },
          ],
        },
      ],
    },
  ]);

  const model = artifact.targets[0]?.models[0];
  expect(model?.scenarios[0]?.comparison?.overall_comparable).toBe(false);
  expect(model?.max_tokens).toBe(64);
  expect(model?.zinc?.generated_tokens).toBe(64);
  expect(model?.comparison?.overall_pct_of_baseline).toBeCloseTo(80, 3);
  expect(artifact.targets[0]?.summary.average_pct_of_llama).toBeCloseTo(80, 3);
});

test('buildArtifact recomputes stale overall ratings and aggregates by total wall time', () => {
  const artifact = buildArtifact([
    {
      id: 'cuda',
      label: 'CUDA',
      models: [
        {
          id: 'm',
          label: 'Model',
          zinc: {
            name: 'ZINC',
            speculative_decoding: { enabled: false },
            prompt_tokens: 0,
            generated_tokens: 100,
            decode_tps: { median: 10, avg: 10 },
          },
          baseline: {
            name: 'llama.cpp',
            speculative_decoding: { enabled: false },
            prompt_tokens: 0,
            generated_tokens: 100,
            decode_tps: { median: 20, avg: 20 },
          },
          scenarios: [
            {
              id: 'long',
              max_tokens: 100,
              zinc: {
                name: 'ZINC',
                speculative_decoding: { enabled: false },
                prompt_tokens: 0,
                generated_tokens: 100,
                decode_tps: { median: 10, avg: 10 },
              },
              baseline: {
                name: 'llama.cpp',
                speculative_decoding: { enabled: false },
                prompt_tokens: 0,
                generated_tokens: 100,
                decode_tps: { median: 20, avg: 20 },
              },
              comparison: { overall_pct_of_baseline: 999 },
            },
            {
              id: 'short',
              max_tokens: 10,
              zinc: {
                name: 'ZINC',
                speculative_decoding: { enabled: false },
                prompt_tokens: 0,
                generated_tokens: 10,
                decode_tps: { median: 10, avg: 10 },
              },
              baseline: {
                name: 'llama.cpp',
                speculative_decoding: { enabled: false },
                prompt_tokens: 0,
                generated_tokens: 10,
                decode_tps: { median: 5, avg: 5 },
              },
            },
          ],
        },
      ],
    },
  ]);

  const model = artifact.targets[0]?.models[0];
  expect(model?.scenarios[0]?.comparison?.overall_pct_of_baseline).toBe(50);
  expect(model?.summary).toBeUndefined();
  expect(artifact.targets[0]?.summary.compared_models).toBe(1);
  expect(artifact.targets[0]?.summary.average_pct_of_llama).toBeCloseTo(63.636, 3);
});

test('mergeArtifacts replaces matching targets and preserves others', () => {
  const merged = mergeArtifacts(
    {
      schema_version: 1,
      generated_at: 'old',
      targets: [
        {
          id: 'rdna',
          label: 'RDNA',
          provenance: {
            zinc: { version: 'old-rdna', commit: 'old-rdna-commit' },
            llama_cpp: { binary: 'llama-server', version: '10', commit: 'abc' },
          },
        },
        {
          id: 'metal',
          label: 'Metal old',
          provenance: {
            zinc: { version: 'old-metal', commit: 'old-metal-commit' },
            llama_cpp: { binary: 'llama-cli', version: '20', commit: 'def' },
          },
        },
      ],
    },
    [
      {
        id: 'metal',
        label: 'Metal new',
        provenance: {
          zinc: { version: 'new-metal', commit: 'new-metal-commit' },
          llama_cpp: { binary: 'llama-server', version: '30', commit: 'ghi' },
        },
      },
    ],
  );

  expect(merged.targets[0]?.id).toBe('rdna');
  expect(merged.targets[0]?.label).toBe('RDNA');
  expect(merged.targets[0]?.provenance).toEqual({
    zinc: { version: 'old-rdna', commit: 'old-rdna-commit' },
    llama_cpp: { binary: 'llama-server', version: '10', commit: 'abc' },
  });
  expect(merged.targets[0]?.summary.fastest_model_id).toBeNull();
  expect(merged.targets[1].id).toBe('metal');
  expect(merged.targets[1].label).toBe('Metal new');
  expect(merged.targets[1].provenance).toEqual({
    zinc: { version: 'new-metal', commit: 'new-metal-commit' },
    llama_cpp: { binary: 'llama-server', version: '30', commit: 'ghi' },
  });
  expect(merged.targets[1].models).toEqual([]);
  expect(merged.targets[1].summary.fastest_model_id).toBeNull();
});

test('compareModelsByName normalizes published model label variants', () => {
  const models = [
    { id: 'qwen36-35b-a3b-q4k-xl', label: 'Qwen36 35B A3B Q4K XL' },
    { id: 'qwen36-27b-q4k-m', label: 'Qwen 3.6 27B Dense Q4_K_M' },
    { id: 'qwen35-9b-q4k-m', label: 'Qwen3.5 9B Q4K M' },
    { id: 'gemma4-31b-q4k-m', label: 'Gemma 4 31B Q4_K_M' },
    { id: 'gemma4-26b-a4b-q4k-m', label: 'Gemma 4 26B-A4B MoE Q4_K_M' },
  ];

  expect(models.sort(compareModelsByName).map((model) => model.id)).toEqual([
    'gemma4-26b-a4b-q4k-m',
    'gemma4-31b-q4k-m',
    'qwen35-9b-q4k-m',
    'qwen36-27b-q4k-m',
    'qwen36-35b-a3b-q4k-xl',
  ]);
});

test('mergeArtifacts replaces an existing target to avoid stale model rows', () => {
  const merged = mergeArtifacts(
    {
      schema_version: 1,
      generated_at: 'old',
      targets: [
        {
          id: 'metal',
          label: 'Metal',
          models: [
            { id: 'a', label: 'A', zinc: { decode_tps: { median: 10, avg: 10 } } },
            { id: 'b', label: 'B', zinc: { decode_tps: { median: 20, avg: 20 } } },
          ],
          summary: {},
        },
      ],
    },
    [
      {
        id: 'metal',
        label: 'Metal',
        provenance: {
          zinc: { version: 'zinc', commit: 'zinc-commit' },
          llama_cpp: { binary: 'llama-server', version: '42', commit: 'xyz' },
        },
        models: [
          { id: 'b', label: 'B', zinc: { decode_tps: { median: 30, avg: 30 } } },
          { id: 'c', label: 'C', zinc: { decode_tps: { median: 40, avg: 40 } } },
        ],
        summary: {},
      },
    ],
  );

  const metal = merged.targets.find((target) => target.id === 'metal');
  expect(metal?.models.map((model) => model.id)).toEqual(['b', 'c']);
  expect(metal?.summary.fastest_model_id).toBe('c');
  expect(metal?.provenance).toEqual({
    zinc: { version: 'zinc', commit: 'zinc-commit' },
    llama_cpp: { binary: 'llama-server', version: '42', commit: 'xyz' },
  });
});

test('mergeArtifacts can preserve missing phase data for split benchmark runs', () => {
  const merged = mergeArtifacts(
    {
      schema_version: 1,
      generated_at: 'old',
      targets: [
        {
          id: 'rdna',
          label: 'RDNA',
          models: [
            {
              id: 'qwen',
              label: 'Qwen',
              zinc: {
                name: 'ZINC',
                speculative_decoding: { enabled: false },
                decode_tps: { median: 120, avg: 120 },
              },
              baseline: null,
              scenarios: [
                {
                  id: 'core',
                  label: 'Core Prompt',
                  zinc: {
                    name: 'ZINC',
                    speculative_decoding: { enabled: false },
                    decode_tps: { median: 120, avg: 120 },
                  },
                },
              ],
            },
          ],
        },
      ],
    },
    [
      {
        id: 'rdna',
        label: 'RDNA',
        models: [
          {
            id: 'qwen',
            label: 'Qwen',
            baseline: {
              name: 'llama.cpp',
              speculative_decoding: { enabled: false },
              decode_tps: { median: 100, avg: 100 },
            },
            scenarios: [
              {
                id: 'core',
                label: 'Core Prompt',
                baseline: {
                  name: 'llama.cpp',
                  speculative_decoding: { enabled: false },
                  decode_tps: { median: 100, avg: 100 },
                },
              },
            ],
          },
        ],
      },
    ],
    { preserveMissingPhases: true },
  );

  const model = merged.targets[0]?.models[0];
  expect(model?.zinc?.decode_tps.median).toBe(120);
  expect(model?.baseline?.decode_tps.median).toBe(100);
  expect(model?.comparison?.pct_of_baseline).toBe(120);
  expect(model?.scenarios[0]?.comparison?.pct_of_baseline).toBe(120);
});

// A published row and everything recorded with it, as an earlier paired run left it.
const pairedRun = (median: number) => ({
  zinc: {
    name: 'ZINC',
    speculative_decoding: { enabled: true, method: 'nextn' },
    prompt_tokens: 53,
    generated_tokens: 96,
    decode_tps: { median, samples: [median] },
    prefill_tps: { median: 900, samples: [900] },
    output_preview: 'This plan explains the command shape and the warmup policy.',
  },
  baseline: {
    name: 'llama.cpp',
    speculative_decoding: { enabled: true, method: 'nextn' },
    prompt_tokens: 53,
    generated_tokens: 96,
    decode_tps: { median: 50, samples: [50] },
    prefill_tps: { median: 800, samples: [800] },
  },
  output_review: { on: { tone: 'caution', note: 'Drafting changed the greedy output in ZINC.' } },
  variants: { mtp_off: { zinc: { speculative_decoding: { enabled: false } } } },
});
const pairedModel = (id: string) => ({
  id,
  label: id,
  gguf_bytes: 10,
  gguf_sha256: 'old-file',
  drafting: 'nextn',
  zinc: pairedRun(80).zinc,
  baseline: pairedRun(80).baseline,
  scenarios: [
    { id: 'core', label: 'Quick Chat', max_tokens: 96, ...pairedRun(80) },
    { id: 'context-medium', label: 'Coding Review', max_tokens: 96, ...pairedRun(70) },
  ],
});
const publishedPair = () => ({
  schema_version: 1,
  targets: [
    {
      id: 'rdna-rocm',
      label: 'AMD RDNA · ROCm',
      generated_at: '2026-12-18T00:00:00.000Z',
      provenance: { zinc: { commit: 'old-zinc' }, llama_cpp: { commit: 'old-llama' } },
      methodology: { runner: 'ZINC server vs llama.cpp server on the same RDNA node' },
      models: [pairedModel('kept'), pairedModel('rerun')],
    },
  ],
});
const zincOnlyRun = (scenarioIds: string[]) => ({
  id: 'rdna-rocm',
  label: 'AMD RDNA · ROCm',
  generated_at: '2027-01-05T00:00:00.000Z',
  provenance: { zinc: { commit: 'new-zinc' } },
  methodology: rdnaMethodology(parseArgs(['--target', 'rdna']), 'ROCm0'),
  models: [
    {
      id: 'rerun',
      label: 'rerun',
      baseline: null,
      comparison: null,
      scenarios: scenarioIds.map((id) => ({
        id,
        label: id,
        max_tokens: 96,
        zinc: { ...pairedRun(100).zinc, speculative_decoding: { enabled: false } },
        comparison: null,
      })),
    },
  ],
});

test('a full ZINC-only run leaves no baseline behind', () => {
  const merged = mergeArtifacts(publishedPair(), [zincOnlyRun(['core', 'context-medium'])]);
  const target = merged.targets[0];
  expect(target.models.map((model: { id: string }) => model.id)).toEqual(['rerun']);
  expect(target.provenance).toEqual({ zinc: { commit: 'new-zinc' } });
  expect(JSON.stringify(target)).not.toMatch(/llama\.cpp|llama_cpp|"baseline":\{/);
  expect(target.summary.compared_models).toBe(0);
});

test('a ZINC-only rerun of one model never sits beside its old baseline', () => {
  const merged = mergeArtifacts(publishedPair(), [zincOnlyRun(['core', 'context-medium'])], {
    preserveMissingPhases: true,
  });
  const target = merged.targets[0];
  const [kept, rerun] = target.models;
  expect(rerun.id).toBe('rerun');
  expect(rerun.zinc.decode_tps.median).toBe(100);
  expect(rerun.baseline).toBeNull();
  expect(rerun.comparison).toBeNull();
  expect(rerun.provenance).toEqual({ zinc: { commit: 'new-zinc' } });
  for (const scenario of rerun.scenarios) {
    expect(scenario.zinc.decode_tps.median).toBe(100);
    // The old ratios, the old review and the old drafting-off run go with the old row.
    for (const field of ['baseline', 'output_review', 'variants'])
      expect(scenario[field]).toBeUndefined();
    expect(scenario.comparison).toBeNull();
  }
  // The new file may differ from the one that was recorded under this id.
  for (const field of ['gguf_bytes', 'gguf_sha256', 'drafting'])
    expect(rerun[field]).toBeUndefined();

  expect(kept.zinc.decode_tps.median).toBe(80);
  expect(kept.baseline.decode_tps.median).toBe(50);
  expect(kept.gguf_sha256).toBe('old-file');
  expect(kept.provenance.zinc.commit).toBe('old-zinc');
  expect(kept.generated_at).toBe('2026-12-18T00:00:00.000Z');
});

test('a ZINC-only rerun of one workload keeps the source and date of the others', () => {
  const merged = mergeArtifacts(publishedPair(), [zincOnlyRun(['core'])], {
    preserveMissingPhases: true,
  });
  const rerun = merged.targets[0].models.find((model: { id: string }) => model.id === 'rerun');
  const [core, coding] = rerun.scenarios;
  expect(core.zinc.decode_tps.median).toBe(100);
  expect(core.baseline).toBeUndefined();
  expect(core.provenance).toBeUndefined();
  expect(rerun.provenance.zinc.commit).toBe('new-zinc');
  expect(rerun.generated_at).toBe('2027-01-05T00:00:00.000Z');
  // The headline row of the model is the fresh one, without a borrowed baseline.
  expect(rerun.zinc.decode_tps.median).toBe(100);
  expect(rerun.baseline).toBeNull();
  expect(rerun.comparison).toBeNull();

  expect(coding.zinc.decode_tps.median).toBe(70);
  expect(coding.baseline.decode_tps.median).toBe(50);
  expect(coding.provenance.zinc.commit).toBe('old-zinc');
  expect(coding.measured_at).toBe('2026-12-18T00:00:00.000Z');
});

test('a baseline-only run completes ZINC rows without taking over their source or date', () => {
  const existing = mergeArtifacts({ targets: [] }, [zincOnlyRun(['core'])]);
  const merged = mergeArtifacts(
    existing,
    [
      {
        id: 'rdna-rocm',
        label: 'AMD RDNA · ROCm',
        generated_at: '2027-01-09T00:00:00.000Z',
        provenance: { zinc: { commit: 'later-tree' }, llama_cpp: { commit: 'new-llama' } },
        models: [
          {
            id: 'rerun',
            label: 'rerun',
            zinc: null,
            baseline: pairedRun(1).baseline,
            scenarios: [
              {
                id: 'core',
                max_tokens: 96,
                baseline: {
                  ...pairedRun(1).baseline,
                  speculative_decoding: { enabled: false },
                },
              },
            ],
          },
        ],
      },
    ],
    { preserveMissingPhases: true },
  );
  const target = merged.targets[0];
  const model = target.models[0];
  for (const record of [target, model]) {
    expect(record.provenance).toEqual({
      zinc: { commit: 'new-zinc' },
      llama_cpp: { commit: 'new-llama' },
    });
    expect(record.generated_at).toBe('2027-01-05T00:00:00.000Z');
  }
  expect(model.scenarios[0].zinc.decode_tps.median).toBe(100);
  expect(model.scenarios[0].comparison.pct_of_baseline).toBe(200);
});

test('buildArtifact writes only the incoming targets', () => {
  const artifact = buildArtifact([
    {
      id: 'metal',
      label: 'Metal',
      provenance: {
        zinc: { version: 'zinc', commit: 'zinc-commit' },
        llama_cpp: { binary: 'llama-server', version: '42', commit: 'xyz' },
      },
      models: [{ id: 'm', label: 'Model M', zinc: { decode_tps: { median: 12, avg: 12 } } }],
    },
  ]);

  expect(artifact.targets.map((target) => target.id)).toEqual(['metal']);
  expect(artifact.targets[0]?.summary.fastest_model_id).toBe('m');
  expect(artifact.targets[0]?.provenance).toEqual({
    zinc: { version: 'zinc', commit: 'zinc-commit' },
    llama_cpp: { binary: 'llama-server', version: '42', commit: 'xyz' },
  });
});

test('output quality status flags malformed benchmark previews', () => {
  expect(outputQualityStatus('', 0).tone).toBe('caution');
  expect(outputQualityStatus('<|im_end|>', 2).tone).toBe('caution');
  expect(outputQualityStatus('2\n</think>\n<|im_start|>0.\n<|im_end|>', 96).tone).toBe('caution');
  expect(outputQualityStatus('##\n<think>first</think>\n<think>second', 128).tone).toBe('caution');
  expect(outputQualityStatus('1.\n1.\n1.\n1.\n1.\n1.\n1.\n1.\n1.\n1.\n1.\n1.', 128).tone).toBe(
    'caution',
  );
  expect(outputQualityStatus('<pad><pad><pad>', 96).tone).toBe('caution');
  expect(
    outputQualityStatus('42 , 17 ; 42 , 17 ; 42 , 17 ; 42 , 17 ; 42 , 17 ; 42 , 17 ;', 96).tone,
  ).toBe('caution');
  expect(
    outputQualityStatus(
      '1. What is the most important thing to remember about the relationship between the brain and the body? ' +
        '2. What is the most important thing to remember about the relationship between the brain and the body? ' +
        '3. What is the most important thing to remember about the relationship between the brain and the body? ' +
        '4. What is the most important thing to remember about the relationship between the brain and the body?',
      96,
    ).tone,
  ).toBe('caution');
  expect(
    outputQualityStatus(
      [
        '- The team should not publish the benchmark protocol.',
        '- The team should not publish the benchmark protocol.',
        '- The team should not publish the benchmark protocol.',
        '',
        'Engineering guidance:',
        '- The team should not publish the benchmark protocol.',
      ].join('\n'),
      128,
    ).tone,
  ).toBe('caution');
  expect(
    outputQualityStatus(
      'This implementation plan explains the command shape and warmup policy.',
      96,
    ).tone,
  ).toBe('positive');
});

test('the output preview flags a sentence repeated three times in succession', () => {
  const sentence = 'LM Studio has a "Developer" tab with tokens/sec.';
  expect(
    outputQualityStatus(
      `The user asks about local benchmarks. ${[sentence, sentence, sentence].join(' ')}`,
    ).tone,
  ).toBe('caution');
  expect(outputQualityStatus(`The user asks about local benchmarks. ${sentence}`).tone).toBe(
    'positive',
  );
});

test('artifact target summary excludes preview-flagged rows from headline stats', () => {
  const artifact = buildArtifact([
    {
      id: 'intel',
      label: 'Intel',
      models: [
        {
          id: 'bad-fast',
          label: 'Bad Fast',
          scenarios: [
            {
              id: 'core',
              label: 'Core',
              max_tokens: 96,
              zinc: {
                speculative_decoding: { enabled: false },
                prompt_tokens: 10,
                generated_tokens: 96,
                output_preview: '2\n</think>\n<|im_start|>0.\n<|im_end|>',
                prefill_tps: { median: 100, avg: 100 },
                decode_tps: { median: 200, avg: 200 },
              },
              baseline: {
                speculative_decoding: { enabled: false },
                prompt_tokens: 10,
                generated_tokens: 96,
                prefill_tps: { median: 100, avg: 100 },
                decode_tps: { median: 100, avg: 100 },
              },
            },
          ],
        },
        {
          id: 'good-slower',
          label: 'Good Slower',
          scenarios: [
            {
              id: 'core',
              label: 'Core',
              max_tokens: 96,
              zinc: {
                speculative_decoding: { enabled: false },
                prompt_tokens: 10,
                generated_tokens: 96,
                output_preview:
                  'This implementation plan explains the command shape and warmup policy.',
                prefill_tps: { median: 90, avg: 90 },
                decode_tps: { median: 50, avg: 50 },
              },
              baseline: {
                speculative_decoding: { enabled: false },
                prompt_tokens: 10,
                generated_tokens: 96,
                prefill_tps: { median: 90, avg: 90 },
                decode_tps: { median: 45, avg: 45 },
              },
            },
          ],
        },
      ],
    },
  ]);

  const intel = artifact.targets[0];
  const badFast = intel?.models.find((model) => model.id === 'bad-fast');
  expect(badFast?.zinc?.decode_tps.median).toBe(200);
  expect(badFast?.scenarios?.[0]?.output_quality?.tone).toBe('caution');
  expect(intel?.summary.fastest_model_id).toBe('good-slower');
  expect(intel?.summary.fastest_decode_tps).toBe(50);
  expect(intel?.summary.successful_models).toBe(1);
  expect(intel?.summary.compared_models).toBe(1);
});

test("partial merge keeps each untouched model's own provenance", () => {
  const scenario = (median: number) => [
    { id: 'core', zinc: { decode_tps: { median, samples: [median] } } },
  ];
  const existing = {
    targets: [
      {
        id: 'rdna',
        generated_at: '2026-09-12T00:00:00.000Z',
        provenance: { zinc: { version: 'old111' } },
        models: [
          { id: 'kept', scenarios: scenario(1) },
          { id: 'rerun', scenarios: scenario(2) },
        ],
      },
    ],
  };
  const incoming = [
    {
      id: 'rdna',
      generated_at: '2026-09-13T00:00:00.000Z',
      provenance: { zinc: { version: 'new222' } },
      models: [{ id: 'rerun', scenarios: scenario(3) }],
    },
  ];
  const merged = mergeArtifacts(existing, incoming, { preserveMissingPhases: true });
  const target = merged.targets.find((t: { id: string }) => t.id === 'rdna');
  const byId = Object.fromEntries(target.models.map((m: { id: string }) => [m.id, m]));
  expect(target.provenance.zinc.version).toBe('new222');
  expect(byId.kept.provenance.zinc.version).toBe('old111');
  expect(byId.kept.generated_at).toBe('2026-09-12T00:00:00.000Z');
  expect(byId.rerun.provenance.zinc.version).toBe('new222');
  expect(byId.rerun.generated_at).toBe('2026-09-13T00:00:00.000Z');
});

test('parseZincSpeculative reads the acceptance line both servers log', () => {
  // Vulkan (src/compute/forward.zig) and ROCm (src/server/cuda_serve.zig) must
  // keep emitting this exact prefix or MTP runs silently lose their badge.
  const vulkan =
    'info(forward): NextN/MTP: request accepted 12/16 draft tokens (75.0%) over 8 cycles; draft=1.0 ms target=2.0 ms restore=0.1 ms catch-up=0.2 ms';
  const rocm =
    'info(cuda_serve): NextN/MTP: request accepted 56/78 draft tokens (71.8%) over 30 cycles';
  expect(parseZincSpeculative(vulkan)).toEqual({
    kind: 'nextn',
    accepted: 12,
    drafted: 16,
    acceptancePct: 75,
  });
  expect(parseZincSpeculative(rocm)).toEqual({
    kind: 'nextn',
    accepted: 56,
    drafted: 78,
    acceptancePct: 71.8,
  });
  expect(parseZincSpeculative('no speculation here')).toBeNull();
});

test('provenance dirtiness ignores files that cannot change a measurement', () => {
  const cmd = provenanceDirtyCommand();
  expect(cmd).toContain('git status --porcelain --untracked-files=no -- .');
  for (const p of ['site', 'docs', 'README.md', 'assets']) expect(cmd).toContain(`:(exclude)${p}`);
  expect(cmd).not.toContain('exclude)src');
  expect(cmd).not.toContain('exclude)tools');
});

test('host load probe is split off before the response is parsed', () => {
  const script = appendLoadavgProbe('curl -sS http://127.0.0.1:1/v1/completions');
  expect(script.startsWith('curl -sS')).toBe(true);
  expect(script).toContain('/proc/loadavg');
  const body = '{"choices":[{"text":"x"}]}';
  expect(splitLoadavgProbe(`${body}\n\n__ZINC_LOADAVG__ 15.23\n`)).toEqual({
    stdout: `${body}\n`,
    hostLoad1m: 15.23,
  });
  expect(splitLoadavgProbe(`${body}\n\n__ZINC_LOADAVG__ \n`).hostLoad1m).toBe(null);
  expect(splitLoadavgProbe(body)).toEqual({ stdout: body, hostLoad1m: null });
});

test('matched MTP flags reach llama.cpp and observed telemetry is mandatory', () => {
  const args = parseArgs([
    '--target',
    'rdna',
    '--mtp',
    'on',
    '--mtp-drafts',
    '3',
    '--rdna-llama-kv',
    'f32',
  ]);
  expect(args.mtp).toBe('on');
  expect(args.rdnaLlamaKv).toBe('f32');
  const flags = rdnaLlamaServerArgs(
    { model_path: 'fixture.gguf' },
    { mtpMode: 'on', mtpDrafts: args.mtpDrafts, llamaKvCache: args.rdnaLlamaKv },
    'llama-server',
    9090,
  );
  expect(flags[flags.indexOf('--spec-type') + 1]).toBe('draft-mtp');
  expect(flags[flags.indexOf('--spec-draft-n-max') + 1]).toBe('3');
  expect(flags[flags.indexOf('--spec-draft-p-min') + 1]).toBe('0');
  const off = rdnaLlamaServerArgs(
    { model_path: 'fixture.gguf' },
    { mtpMode: 'off' },
    'llama-server',
    9090,
  );
  expect(off[off.indexOf('--spec-type') + 1]).toBe('none');
  const sample = parseOpenAiCompletionOutput(
    JSON.stringify({ timings: { draft_n: 15, draft_n_accepted: 9 } }),
  );
  expect(sample.speculative?.acceptancePct).toBe(60);
  expect(() => requireObservedMtp(sample, 'on')).not.toThrow();
  expect(() => requireObservedMtp(sample, 'off')).toThrow('telemetry');
  expect(() => requireObservedMtp({ speculative: null }, 'on')).toThrow('telemetry');
  expect(() => parseArgs(['--target', 'intel', '--mtp', 'on'])).toThrow();
  expect(() => parseArgs(['--target', 'rdna', '--mtp-drafts', '0'])).toThrow();
});

test('a high MTP-on rate cannot win against an off or unrecorded baseline', () => {
  const sample = {
    promptTokens: 10,
    prefillTokens: 10,
    generatedTokens: 10,
    prefillTps: 100,
    decodeTps: 100,
    msPerToken: 10,
  };
  const zinc = createStats('ZINC', [
    { ...sample, speculative: { kind: 'nextn', drafted: 15, accepted: 9, acceptancePct: 60 } },
  ]);
  const baseline = createStats('llama.cpp', [{ ...sample, decodeTps: 10 }]);
  expect(buildComparison(zinc, baseline)).toBeNull();
  expect(buildComparison(zinc, { ...baseline, speculative_decoding: undefined })).toBeNull();
  const matched = { ...baseline, speculative_decoding: { enabled: true } };
  expect(buildComparison(zinc, matched)?.pct_of_baseline).toBe(1000);
  expect(zinc.speculative_decoding.drafted_tokens).toBe(15);
});

test('ZINC prefill telemetry retains the uncached token count rather than HTTP usage', () => {
  const parsed = parseZincServerOutput(
    JSON.stringify({ usage: { prompt_tokens: 100, completion_tokens: 10 } }) +
      '\n__ZINC_TIMING__\ninfo(forward): Prefill: 2 tokens in 1.0 ms (2000.0 tok/s)\ninfo(forward): Generated 10 tokens in 100.0 ms — 100.0 tok/s (10.0 ms/tok)',
  );
  expect(parsed.promptTokens).toBe(100);
  expect(parsed.prefillTokens).toBe(2);
});

test('a model correctness caution removes historical ratios and summary wins for every variant', () => {
  const engine = (rate: number) => ({
    speculative_decoding: { enabled: false },
    prompt_tokens: 10,
    prefill_tokens: 10,
    generated_tokens: 10,
    prefill_tps: { median: rate },
    decode_tps: { median: rate },
  });
  const model = (id: string, rate: number) => ({
    id,
    label: id,
    scenarios: [
      {
        id: 'core',
        max_tokens: 10,
        zinc: engine(rate),
        baseline: engine(10),
        variants: { mtp_off: { zinc: engine(rate), baseline: engine(10) } },
      },
    ],
  });
  const artifact = buildArtifact([
    {
      id: 'rdna',
      models: [
        { ...model('bad', 1000), correctness_review: { tone: 'caution' } },
        model('valid', 20),
      ],
    },
  ]);
  const target = artifact.targets[0];
  expect(target.summary.fastest_model_id).toBe('valid');
  expect(target.summary.compared_models).toBe(1);
  const bad = target.models.find((entry) => entry.id === 'bad');
  expect(bad.comparison).toBeNull();
  expect(bad.scenarios[0].comparison).toBeNull();
  expect(bad.scenarios[0].variants.mtp_off.comparison).toBeNull();
  expect(bad.scenarios[0].zinc.decode_tps.median).toBe(1000);
});

test('benchmark refreshes retain earlier correctness review metadata', () => {
  const review = { reviewed_at: '2026-11-02T00:09:14Z', affected_model_rows: 5 };
  const updated = mergeArtifacts(
    { schema_version: 1, targets: [], correctness_review: review },
    [],
  );
  expect(updated.correctness_review).toEqual(review);
});
