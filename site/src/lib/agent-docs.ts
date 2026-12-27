import type { DocPage } from './docs-loader';
import type { ZigApiIndex } from './zig-api-loader';
import { STABLE_RELEASE, STABLE_VALIDATION_PATH } from './docs-release-status';

interface SupplementalDocMeta {
  slug: string;
  title: string;
  description: string;
  order: number;
}

const SUPPLEMENTAL_DOCS: SupplementalDocMeta[] = [
  {
    slug: 'spec',
    title: 'ZINC Technical Specification',
    description:
      'Architecture, GPU kernels, model support, scheduler behavior, and system design context around the runtime.',
    order: 1,
  },
  {
    slug: 'turboquant-spec',
    title: 'TurboQuant KV Cache Compression',
    description:
      'Two-stage vector quantization, residual correction, and memory-reduction tradeoffs for the paged KV-cache path.',
    order: 2,
  },
  {
    slug: 'rdna4-tuning',
    title: 'RDNA4 GPU Tuning Guide',
    description:
      'Performance profiling for AMD GPUs, cooperative matrix behavior, SPIR-V toolchain notes, and bandwidth tuning.',
    order: 3,
  },
  {
    slug: 'api',
    title: 'Serving HTTP API',
    description:
      'OpenAI-compatible request and response shapes for clients talking to ZINC. This is the network API, not the Zig code reference.',
    order: 4,
  },
];

function siteBaseUrl(siteUrl: string): string {
  return siteUrl.replace(/\/$/, '');
}

function absoluteUrl(siteUrl: string, path: string): string {
  const base = siteBaseUrl(siteUrl);
  return `${base}${path.startsWith('/') ? path : `/${path}`}`;
}

function supplementalDocs(docs: DocPage[], siteUrl: string) {
  const bySlug = new Map(SUPPLEMENTAL_DOCS.map((doc) => [doc.slug, doc] as const));

  return [...docs]
    .sort((a, b) => (bySlug.get(a.slug)?.order ?? 99) - (bySlug.get(b.slug)?.order ?? 99))
    .map((doc) => {
      const meta = bySlug.get(doc.slug);
      return {
        slug: doc.slug,
        title: meta?.title ?? doc.title,
        description: meta?.description ?? 'ZINC documentation.',
        url: absoluteUrl(siteUrl, `/zinc/docs/${doc.slug}/`),
        last_updated: doc.lastmod,
      };
    });
}

function clientGuidance(base: string): string[] {
  return [
    '## Run ZINC or connect a client',
    `- Headless install and verification: ${absoluteUrl(base, '/zinc/docs/getting-started/#install-with-a-terminal-agent')}`,
    `- Run models and connect apps: ${absoluteUrl(base, '/zinc/docs/running-zinc/')}`,
    `- HTTP API and backend coverage: ${absoluteUrl(base, '/zinc/docs/api/')}`,
    `- OpenClaw setup: ${absoluteUrl(base, '/zinc/docs/openclaw/')}`,
    `- OpenCode setup: ${absoluteUrl(base, '/zinc/docs/opencode/')}`,
    `- Hermes Agent setup: ${absoluteUrl(base, '/zinc/docs/hermes/')}`,
    `- Pi setup: ${absoluteUrl(base, '/zinc/docs/pi/')}`,
    `- Published release qualification: ${absoluteUrl(base, STABLE_VALIDATION_PATH)}`,
    '',
    `Stable Linux release: ${STABLE_RELEASE}. Use the installed zinc command; no Zig compiler or source checkout is needed. Each executable contains one backend. Metal is a preview; CUDA is experimental.`,
    'AMD RDNA: use HIP / ROCm and install with ZINC_BACKEND=rocm. Intel Arc uses ZINC_BACKEND=vulkan; the 0.7.0 Vulkan archive was qualified on the R9700, not on Intel hardware, and ZINC_VERSION=v0.4.0 is the latest Intel-qualified release. On Intel cards every version up to 0.7.0, 0.4.0 included, reads prompts of 16 tokens or more inaccurately with Qwen 3.6 and 3.8 27B: set ZINC_BATCHED_PREFILL=0 for these two, which is slower. Vulkan on AMD is the legacy path. Check the HIP runtime prerequisites and exact qualified hardware before installing.',
    '1. On the GPU host, follow the headless install guide to pick the backend, check the runtime prerequisites, and install the pinned release.',
    '2. Verify zinc --version --json and zinc --check --json. In zinc model list --json, use a model only if both supported_on_current_gpu and fits_gpu are true. Use size_bytes to check disk space.',
    "3. Pull the selected model, run the model-specific check with the intended context and slot count, and verify a short CLI answer. For first chat, start at 4,096 tokens and one slot with Inkling 2 Mini on supported RDNA4 or Qwen3.5 9B where it fits. Qwen4 35B-A3B (qwen4-35b-a3b-q4k-m), ZINC's main model, needs a 0.3.0 or later HIP archive (or a HIP source build) and a 32 GB card such as the R9700, or 0.6.0 and a 16 GB RX 9070 XT with 26 GiB of free system memory; older archives report it as an unknown model.",
    '4. If serving an API, start zinc serve with the checked settings. Verify active_model and context_length at http://localhost:9090/v1/capabilities and make a successful non-streaming chat request at http://localhost:9090/v1/chat/completions.',
    '5. To connect an agent client, use its standalone helper and context guidance. Run the helper setup and check commands before a real task, then verify the outcome independently.',
    'Hermes Agent requires at least 64,000 live tokens per slot. Use a tool-capable model served with -c 65536 --parallel 1 on a GPU that fits the context. Qwen4 35B-A3B defaults to 1,048,576 tokens on one slot (393,216 up to 0.6.0).',
    '',
    'Structured discovery (0.1.1+): zinc serve, --no-browser, --version --json, --check --json and GET /v1/capabilities are released features. Check zinc --help for the installed version. Discovery includes build identity, backend, active_model, context_length and capabilities. On older servers, use /health and /v1/models; absent capabilities are unknown.',
    'Stable Linux HIP and Vulkan include browser chat, installed-model switching and unload. HIP also offers request-level MTP for eligible loaded models. Enable controls through live capability discovery.',
    'Memory fit and protocol capabilities do not prove task quality. Never assume context size, model switching, tools or sampling support from a backend name alone.',
    '',
  ];
}

export function renderLlmsTxt(zigApi: ZigApiIndex, docs: DocPage[], siteUrl: string): string {
  const base = siteBaseUrl(siteUrl);
  const supplemental = supplementalDocs(docs, base);

  return [
    '# zolotukhin.ai',
    '',
    '> Technical writing and documentation for ZINC, local LLM inference on AMD (ROCm/HIP), Intel Arc (Vulkan), Apple Silicon (Metal preview), experimental NVIDIA CUDA, Zig, and systems engineering.',
    '',
    ...clientGuidance(base),
    'For changes to ZINC itself, use the development guide, repository AGENTS.md and generated Zig API.',
    '',
    '## ZINC Implementation Reference',
    `- ZINC Zig API: ${absoluteUrl(base, '/zinc/docs/zig-api/')}`,
    `- ZINC Zig API JSON: ${absoluteUrl(base, '/zinc/docs/zig-api.json')}`,
    `- ZINC Zig API Text: ${absoluteUrl(base, '/zinc/docs/zig-api.txt')}`,
    `- ZINC Docs Landing: ${absoluteUrl(base, '/zinc/docs/')}`,
    '',
    `Zig API coverage: ${zigApi.sections.length} sections, ${zigApi.moduleCount} modules, ${zigApi.codeLineCount} Zig code lines, ${zigApi.exportCount} exports, ${zigApi.memberCount} methods.`,
    '',
    '## Supplemental ZINC Documentation',
    ...supplemental.map((doc) => `- ${doc.title}: ${doc.url}`),
    '',
    '## HOCDB',
    '- Project and quickstart: https://zolotukhin.ai/hocdb/',
    '- Agent guide: https://zolotukhin.ai/hocdb/agent-guide.txt',
    '- CLI command contract: https://zolotukhin.ai/hocdb/commands.json',
    '- Releases: https://github.com/o1dstaRs/hocdb/releases',
    'HOCDB is a separate embedded time-series database. Use hocdb describe for its JSON CLI contract; its CLI is not an HTTP API.',
    '',
    '## Other Surfaces',
    `- Blog: ${absoluteUrl(base, '/blog/')}`,
    `- RSS: ${absoluteUrl(base, '/feed.xml')}`,
    '',
    '## Guidance',
    '- Use the Zig API for internal implementation details, symbols, signatures, and module relationships.',
    '- Use the Serving HTTP API page and its backend coverage matrix for client-facing contracts.',
    '- For code analysis, use the Zig API JSON export. For a running server, use health, models and capability discovery.',
    '',
  ].join('\n');
}

export function renderLlmsFullTxt(zigApi: ZigApiIndex, docs: DocPage[], siteUrl: string): string {
  const base = siteBaseUrl(siteUrl);
  const supplemental = supplementalDocs(docs, base);
  const lines: string[] = [
    '# zolotukhin.ai Full Documentation Index',
    '',
    '> Agent-oriented index for the ZINC documentation set.',
    '',
    `Site: ${base}`,
    `LLMs index: ${absoluteUrl(base, '/llms.txt')}`,
    '',
    ...clientGuidance(base),
    `Zig API root: ${absoluteUrl(base, '/zinc/docs/zig-api/')}`,
    `Zig API JSON: ${absoluteUrl(base, '/zinc/docs/zig-api.json')}`,
    `Zig API Text: ${absoluteUrl(base, '/zinc/docs/zig-api.txt')}`,
    '',
    `Last updated: ${zigApi.lastmod}`,
    '',
    '## Implementation guidance',
    '- For source changes, read the repository AGENTS.md and Development guide first. Use the generated Zig API as the canonical reference for ZINC internals.',
    '- Treat the Serving HTTP API as the external network surface only.',
    '- For code analysis, prefer the Zig API JSON or text exports. For a running server, use health, models and capability discovery.',
    '',
    '## Zig API Sections',
  ];

  for (const section of zigApi.sections) {
    lines.push(
      '',
      `### ${section.title}`,
      section.description,
      `URL: ${absoluteUrl(base, `/zinc/docs/zig-api/#${section.slug}`)}`,
      `Coverage: ${section.modules.length} modules, ${section.symbolCount} symbols`,
    );

    for (const module of section.modules) {
      lines.push(`- ${module.title}: ${absoluteUrl(base, module.href)}`);
      lines.push(`  Source: ${module.sourcePath}`);
      lines.push(`  Summary: ${module.summary}`);
    }
  }

  lines.push('', '## Supplemental ZINC Docs');
  for (const doc of supplemental) {
    lines.push(`- ${doc.title}: ${doc.url}`);
    lines.push(`  Summary: ${doc.description}`);
  }

  lines.push(
    '',
    '## HOCDB',
    '- Project: https://zolotukhin.ai/hocdb/',
    '- Agent guide: https://zolotukhin.ai/hocdb/agent-guide.txt',
    '- CLI command contract: https://zolotukhin.ai/hocdb/commands.json',
    '- Releases: https://github.com/o1dstaRs/hocdb/releases',
  );
  lines.push('', '## Other Surfaces');
  lines.push(`- Blog: ${absoluteUrl(base, '/blog/')}`);
  lines.push(`- RSS: ${absoluteUrl(base, '/feed.xml')}`);
  lines.push('');

  return lines.join('\n');
}
