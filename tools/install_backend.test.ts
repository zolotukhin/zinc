import { expect, test } from 'bun:test';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { spawnSync } from 'node:child_process';

// Exercise the shipped Bash selector without downloading or activating a release.
const script = readFileSync(join(import.meta.dir, '../scripts/install.sh'), 'utf8');
const selector = script.match(/^linux_backend\(\) \{[\s\S]*?^\}/m)![0];

// targets: the gfx_target_version of each KFD node; 0 is the CPU's.
function select(vendors: string[], targets: string[] = []) {
  const root = mkdtempSync(join(tmpdir(), 'zinc-gpu-choice-'));
  try {
    vendors.forEach((vendor, index) => {
      const device = join(root, `card${index}`, 'device');
      mkdirSync(device, { recursive: true });
      writeFileSync(join(device, 'vendor'), vendor + '\n');
    });
    targets.forEach((target, index) => {
      const node = join(root, 'nodes', String(index));
      mkdirSync(node, { recursive: true });
      writeFileSync(
        join(node, 'properties'),
        `cpu_cores_count 0\nsimd_count 128\ngfx_target_version ${target}\nvendor_id 4098\n`,
      );
    });
    return spawnSync('bash', ['-c', selector + '\nlinux_backend'], {
      env: {
        ...process.env,
        ZINC_DRM_SYSFS_ROOT: root,
        ZINC_KFD_SYSFS_ROOT: join(root, 'nodes'),
      },
      encoding: 'utf8',
    });
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test('Linux installer defaults to HIP on AMD-only machines, including multiple AMD devices', () => {
  for (const vendors of [['0x1002'], ['0x1002', '0x1002']]) {
    const result = select(vendors);
    expect(result.status).toBe(0);
    expect(result.stdout.trim()).toBe('rocm');
  }
});

test('the HIP archive goes only to machines with an RDNA4 GPU, where the kernel names the target', () => {
  // CPU node, then: R9700; R9700 with an RDNA2 APU; RX 9060 XT.
  for (const targets of [['0', '120001'], ['0', '120001', '100306'], ['0', '120000'], ['0']]) {
    const result = select(['0x1002'], targets);
    expect(result.status).toBe(0);
    expect(result.stdout.trim()).toBe('rocm');
    expect(result.stderr).toBe('');
  }
  // RX 7900 XTX; Strix Halo; an APU alone; MI300.
  for (const target of ['110000', '110501', '100306', '90402']) {
    const result = select(['0x1002'], ['0', target]);
    expect(result.status).toBe(0);
    expect(result.stdout.trim()).toBe('vulkan');
    expect(result.stderr).toContain('RDNA4');
  }
});

test('Intel and GPU-less packaging hosts keep the Vulkan download', () => {
  for (const vendors of [[], ['0x8086'], ['0x1234']]) {
    const result = select(vendors);
    expect(result.status).toBe(0);
    expect(result.stdout.trim()).toBe('vulkan');
  }
});

test('an AMD APU must not silently select HIP over a different discrete GPU', () => {
  for (const vendors of [
    ['0x1002', '0x8086'],
    ['0x10de', '0x1002'],
  ]) {
    const result = select(vendors);
    expect(result.status).not.toBe(0);
    expect(result.stdout).toBe('');
    expect(result.stderr).toContain('ZINC_BACKEND=rocm');
    expect(result.stderr).toContain('ZINC_BACKEND=vulkan');
  }
});

test('explicit backend selection and rollback bypass mixed-GPU auto-detection', () => {
  const root = mkdtempSync(join(tmpdir(), 'zinc-explicit-gpu-'));
  try {
    const bin = join(root, 'bin');
    mkdirSync(bin);
    writeFileSync(
      join(bin, 'uname'),
      '#!/bin/sh\ncase "$1" in -s) echo Linux;; -m) echo x86_64;; esac\n',
      { mode: 0o755 },
    );
    for (const [card, vendor] of [
      ['card0', '0x1002'],
      ['card1', '0x8086'],
    ]) {
      const device = join(root, 'drm', card, 'device');
      mkdirSync(device, { recursive: true });
      writeFileSync(join(device, 'vendor'), vendor + '\n');
    }
    for (const header of [
      'hip/hip_runtime_api.h',
      'hip/hiprtc.h',
      'hipblas/hipblas.h',
      'rocwmma/rocwmma.hpp',
    ]) {
      const path = join(root, 'toolkit/include', header);
      mkdirSync(join(path, '..'), { recursive: true });
      writeFileSync(path, '// fixture\n');
    }
    for (const backend of ['rocm', 'vulkan', '']) {
      const rollback = backend === '';
      const result = spawnSync(
        'bash',
        [join(import.meta.dir, '../scripts/install.sh'), ...(rollback ? ['--rollback'] : [])],
        {
          env: {
            ...process.env,
            PATH: bin + ':' + process.env.PATH,
            ZINC_BACKEND: backend,
            ZINC_DRM_SYSFS_ROOT: join(root, 'drm'),
            ROCM_PATH: join(root, 'toolkit'),
            ZINC_INSTALL_DIR: join(root, 'install'),
            ZINC_BIN_DIR: join(root, 'commands'),
            ZINC_VERSION: 'invalid',
          },
          encoding: 'utf8',
        },
      );
      expect(result.status).not.toBe(0);
      expect(result.stderr).not.toContain('Multiple GPU vendors');
      expect(result.stderr).toContain(
        rollback ? 'no previous installation' : 'invalid release version',
      );
    }
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});

test('automatic and explicit HIP installs check headers before downloading and name the legacy Vulkan path', () => {
  const root = mkdtempSync(join(tmpdir(), 'zinc-hip-prerequisites-'));
  try {
    const bin = join(root, 'bin');
    mkdirSync(bin);
    writeFileSync(
      join(bin, 'uname'),
      '#!/bin/sh\ncase "$1" in -s) echo Linux;; -m) echo x86_64;; esac\n',
      { mode: 0o755 },
    );
    const device = join(root, 'drm/card0/device');
    mkdirSync(device, { recursive: true });
    writeFileSync(join(device, 'vendor'), '0x1002\n');
    const env = {
      ...process.env,
      PATH: bin + ':' + process.env.PATH,
      ZINC_BACKEND: '',
      ZINC_DRM_SYSFS_ROOT: join(root, 'drm'),
      ROCM_PATH: join(root, 'toolkit'),
      ZINC_INSTALL_DIR: join(root, 'install'),
      ZINC_BIN_DIR: join(root, 'commands'),
      ZINC_VERSION: 'invalid',
    };
    const invoke = (backend = '') =>
      spawnSync('bash', [join(import.meta.dir, '../scripts/install.sh')], {
        env: { ...env, ZINC_BACKEND: backend },
        encoding: 'utf8',
      });
    for (const backend of ['', 'rocm']) {
      const missing = invoke(backend);
      expect(missing.status).not.toBe(0);
      expect(missing.stderr).toContain('runtime-compilation headers are missing');
      expect(missing.stderr).toContain('https://zolotukhin.ai/zinc/docs/rocm/');
      expect(missing.stderr).toContain('ZINC_BACKEND=vulkan');
    }
    for (const header of [
      'hip/hip_runtime_api.h',
      'hip/hiprtc.h',
      'hipblas/hipblas.h',
      'rocwmma/rocwmma.hpp',
    ]) {
      const path = join(root, 'toolkit/include', header);
      mkdirSync(join(path, '..'), { recursive: true });
      writeFileSync(path, '// fixture\n');
    }
    const present = invoke();
    expect(present.status).not.toBe(0);
    expect(present.stderr).toContain('invalid release version');
    expect(present.stderr).not.toContain('headers are missing');
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
});
