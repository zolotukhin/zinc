import { readFileSync } from 'node:fs';
import {
  buildZincOpenAiPayload,
  defaultPromptForModelId,
  defaultScenarioDefsForModel,
} from './performance_suite.mjs';

export const mtpModelId = 'qwen38-27b-q4k-m';

// These models reason on a channel of their own before they answer. Their
// published workloads open the answer, so that the output budget measures it.
// A change here starts a new series: the text is recorded with every row.
const answerPrompts = {
  'inkling-2-mini-q4-0': (prompt) =>
    '<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>' +
    `<|message_user|><|content_text|>${prompt}<|end_message|><|message_model|><|content_text|>`,
  // Muse Glimmer 1.5's own system turn at its lowest reasoning strength, as the
  // server writes it for a chat without thinking, on a fixed date.
  'muse-glimmer-30b-q4k-m': (prompt) =>
    '<|start|>system<|message|>You are an open source large language model trained by ' +
    'Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n' +
    'Current date: 2026-12-26.\n\nReasoning strength: 8.\n\n' +
    'Use the appropriate recipient for each message:\n\n' +
    '- "self": private reasoning and tool planning.\n' +
    '- "commentary": user-visible intermediate updates while the assistant will continue ' +
    'working, including messages sent to the user before or between tool calls.\n' +
    '- "user": messages that end the assistant turn, such as a completed response or ' +
    "clarification question that waits for the user's reply; do not use for pre-tool " +
    'updates or partial responses.\n\n' +
    '# Valid recipients: "self", "commentary", "user".<|eot|>' +
    `<|start|>user<|message|>${prompt}<|eot|><|start|>assistant to=user<|message|>`,
};

/** The four published workloads of a model, each with the request its server gets. */
export function workloadsFor(modelId) {
  const openAnswer = answerPrompts[modelId];
  return defaultScenarioDefsForModel(modelId, 'chat', defaultPromptForModelId(modelId)).map(
    (scenario) => {
      const workload = openAnswer
        ? { ...scenario, prompt_mode: 'raw', prompt: openAnswer(scenario.prompt) }
        : scenario;
      return {
        ...workload,
        body: { ...buildZincOpenAiPayload(workload), top_p: 1, seed: 0, cache_prompt: false },
      };
    },
  );
}

/** The exact file that the model catalog installs under this id. */
export function catalogPin(modelId) {
  const catalog = readFileSync(new URL('../src/model/catalog.zig', import.meta.url), 'utf8');
  const entry = catalog.split(`\n        .id = "${modelId}",\n`)[1]?.split('\n    },')[0] ?? '';
  // Eight spaces: a companion file's own hash and size are indented deeper.
  const sha256 = entry.match(/^ {8}\.sha256 = "([0-9a-f]{64})",$/m)?.[1];
  const size = entry.match(/^ {8}\.size_bytes = ([0-9_]+),$/m)?.[1];
  if (!sha256 || !size) throw new Error(`The model catalog has no file pin for ${modelId}`);
  return { id: modelId, sha256, size_bytes: Number(size.replaceAll('_', '')) };
}

export const mtpWorkloads = workloadsFor(mtpModelId);

if (import.meta.main) {
  const modelId = process.argv[2] ?? mtpModelId;
  process.stdout.write(
    JSON.stringify({ model: catalogPin(modelId), workloads: workloadsFor(modelId) }),
  );
}
