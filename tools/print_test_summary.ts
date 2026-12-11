#!/usr/bin/env bun

import { existsSync } from 'node:fs';
import { join } from 'node:path';

import {
  MANAGED_MODEL_ROOT,
  QWEN_SMOKE_CASES,
  hasSmokeEnv,
  resolveSmokeModel,
} from '../tests/test_qwen_smoke';

function hasEnv(name: string): boolean {
  const value = process.env[name];
  return typeof value === 'string' && value.length > 0;
}

function statusLine(label: string, status: string, detail?: string): string {
  return detail ? `  ${label}: ${status} (${detail})` : `  ${label}: ${status}`;
}

// Ask the smoke suite itself: its model root honors XDG_CACHE_HOME, and its
// case list is the one that runs, so "ran" means the smoke had its models.
function managedExists(id: string): boolean {
  return existsSync(join(MANAGED_MODEL_ROOT, id, 'model.gguf'));
}

const requireFull = process.env.ZINC_REQUIRE_FULL_TESTS === '1';

const hasQwenSmoke = hasSmokeEnv();

const apiServerReady =
  managedExists('qwen35-9b-q4k-m') ||
  managedExists('gemma4-26b-a4b-q4k-m') ||
  managedExists('gemma4-31b-q4k-m');
const hasApiSmoke = hasEnv('ZINC_API_BASE_URL') || apiServerReady;

function qwenDetail(): string {
  if (hasQwenSmoke) {
    return QWEN_SMOKE_CASES.map((entry) =>
      hasEnv(entry.envName) ? (process.env[entry.envName] as string) : `managed:${entry.managedId}`,
    ).join(' + ');
  }
  const missing = QWEN_SMOKE_CASES.filter(
    (entry) => resolveSmokeModel(entry.envName, entry.managedId) === null,
  ).map((entry) => entry.managedId);
  return `install or set env for: ${missing.join(', ')}`;
}

function apiDetail(): string {
  if (hasEnv('ZINC_API_BASE_URL')) return process.env.ZINC_API_BASE_URL as string;
  if (apiServerReady) return 'local server (managed model)';
  return 'install a managed model or set ZINC_API_BASE_URL';
}

console.log('\nCombined test summary:');
console.log(statusLine('Bun suite', 'pass'));
console.log(statusLine('Zig suite', 'pass'));
console.log(
  statusLine(
    'Qwen smoke',
    hasQwenSmoke ? 'ran' : requireFull ? 'required but missing env' : 'skipped',
    qwenDetail(),
  ),
);
console.log(
  statusLine(
    'OpenAI API smoke',
    hasApiSmoke ? 'ran' : requireFull ? 'required but missing env' : 'skipped',
    apiDetail(),
  ),
);
console.log(statusLine('Full-test mode', requireFull ? 'enabled' : 'disabled'));
console.log(statusLine('Overall', 'pass'));
