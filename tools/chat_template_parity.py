#!/usr/bin/env python3
"""Check that ZINC renders chat prompts the way each GGUF's own template does.

Runs a fixed matrix of OpenAI chat requests (system or not, multi-turn, tools,
tool history, thinking unset/false/true, reasoning efforts) through
`zinc-chat-render`, which uses a server's request handling and chat template
without loading tensors or opening a GPU. The Vulkan/Metal API and the
ROCm/CUDA serve path shape requests differently, so each request is rendered
as each selected server would (`--server`). Each prompt is compared, as text
and as token ids, with a reference:

  --reference-server PATH   a CPU-only llama-server build; its /apply-template
                            and /tokenize render the GGUF's Jinja template.
                            It runs with --no-warmup and never generates.
  --baseline-render PATH    another zinc-chat-render build, to check that a
                            release candidate renders like the last release.
                            It must accept `--server`.

Build the tool with `zig build chat-render-tool`. Run this where model files
live (the test node), never on a workstation that must not open GGUFs.

Usage:
  chat_template_parity.py --zinc-render zig-out/bin/zinc-chat-render \\
      --reference-server /path/to/llama-server --out out/parity.json \\
      qwen4-35b-a3b-q4k-m=/models/Qwen4-35B-A3B-Q4_K_M.gguf [id=path ...]

Exit status is 0 when every case matches, 1 otherwise; the JSON lists each
case with both prompts and the first differing context.
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request

QUESTION = "What is the capital of France?"
SYSTEM = "You are a concise assistant."
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string", "description": "City name"}},
            "required": ["location"],
        },
    },
}
READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": 'Read a file. Chemin du fichier — UTF-8 ✓, "quoted" and multi\nline.',
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path relative to the repo"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 2000, "default": 100},
                "ratio": {"type": "number", "default": 0.5, "maximum": 2.0},
                "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}},
                "opts": {"type": "object", "properties": {"follow": {"type": "boolean"}}},
            },
            "required": ["path"],
        },
    },
}


def tool_call(call_id, name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


CONVERSATIONS = {
    "user": ([{"role": "user", "content": QUESTION}], None),
    "sys+user": ([{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}], None),
    "multi": ([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And of Germany?"},
    ], None),
    "multi-nosys": ([
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And of Germany?"},
    ], None),
    "tools": ([{"role": "system", "content": SYSTEM}, {"role": "user", "content": "What's the weather in Paris?"}], [WEATHER]),
    "tool-history": ([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "What's the weather in Paris?"},
        tool_call("call_1", "get_weather", {"location": "Paris"}),
        {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21 C"},
    ], [WEATHER]),
    "empty-tool-result": ([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "What's the weather in Paris?"},
        tool_call("call_1", "get_weather", {"location": "Paris"}),
        {"role": "tool", "tool_call_id": "call_1", "content": ""},
    ], [WEATHER]),
    "rich-tool-history": ([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Read a.txt"},
        tool_call("call_2", "read_file", {
            "path": "a.txt", "limit": 10, "ratio": 2.0, "tags": ["a", "b"],
            "opts": {"follow": True, "depth": 1.5}, "dry_run": False, "note": None,
        }),
        {"role": "tool", "tool_call_id": "call_2", "content": "hello"},
    ], [READ_FILE, WEATHER]),
}


def cases(top_level_thinking):
    """Yield (name, request body). Thinking goes in chat_template_kwargs, as
    clients of other OpenAI-compatible servers send it; with
    top_level_thinking it is also sent as ZINC's top-level field."""
    for name, (messages, tools) in CONVERSATIONS.items():
        for thinking in (None, False, True):
            body = {"messages": messages}
            if tools:
                body["tools"] = tools
            if thinking is not None:
                body["chat_template_kwargs"] = {"enable_thinking": thinking}
                if top_level_thinking:
                    body["enable_thinking"] = thinking
            yield f"{name}/think={'unset' if thinking is None else str(thinking).lower()}", body
    for effort in ("low", "high"):
        yield f"sys+user/effort={effort}", {
            "messages": CONVERSATIONS["sys+user"][0],
            "chat_template_kwargs": {"reasoning_effort": effort},
            "reasoning_effort": effort,
        }


def post(port, path, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def render(binary, server, gguf, body, workdir):
    with tempfile.NamedTemporaryFile("w", suffix=".json", dir=workdir, delete=False) as f:
        json.dump(body, f)
    try:
        result = subprocess.run([binary, "--server", server, gguf, f.name], capture_output=True, text=True, timeout=300)
    finally:
        os.unlink(f.name)
    if result.returncode != 0:
        return {"error": result.stderr[-2000:]}
    return json.loads(result.stderr.strip().splitlines()[-1])


class ReferenceServer:
    """A CPU-only llama-server for one GGUF; stopped on exit."""

    def __init__(self, binary, gguf, log_path):
        self.port = free_port()
        self.log = open(log_path, "w")
        self.process = subprocess.Popen(
            [binary, "-m", gguf, "--host", "127.0.0.1", "--port", str(self.port), "--ctx-size", "4096",
             "--parallel", "1", "-t", "2", "--no-warmup", "--jinja"],
            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.time() + 600
        while True:
            try:
                post(self.port, "/tokenize", {"content": "x"})
                return
            except Exception:
                if self.process.poll() is not None or time.time() > deadline:
                    self.close()
                    raise RuntimeError(f"reference server did not start for {gguf}; see {log_path}")
                time.sleep(2)

    def render(self, body):
        try:
            prompt = post(self.port, "/apply-template", body)["prompt"]
            ids = post(self.port, "/tokenize", {"content": prompt, "add_special": True, "parse_special": True})["tokens"]
            return {"prompt": prompt, "ids": ids}
        except Exception as error:  # a template may reject a request shape
            return {"error": str(error)}

    def close(self):
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            self.process.wait(timeout=60)
        self.log.close()


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def compare(row, reference, zinc):
    row["reference"], row["zinc"] = reference, zinc
    if "prompt" not in reference or "prompt" not in zinc:
        row["match"] = False
        return row
    row["match"] = reference["prompt"] == zinc["prompt"] and reference["ids"] == zinc["ids"]
    row["tokens"] = [len(reference["ids"]), len(zinc["ids"])]
    at = first_diff(reference["prompt"], zinc["prompt"])
    if at is not None:
        row["diff_at"] = at
        row["reference_context"] = reference["prompt"][max(0, at - 40):at + 160]
        row["zinc_context"] = zinc["prompt"][max(0, at - 40):at + 160]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zinc-render", required=True, help="zinc-chat-render under test")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference-server", help="CPU-only llama-server binary")
    source.add_argument("--baseline-render", help="zinc-chat-render from the baseline release")
    parser.add_argument("--out", required=True, help="JSON results file")
    parser.add_argument("--server", choices=("vulkan", "rocm", "both"), default="both",
                        help="whose request handling to render (default: both)")
    parser.add_argument("--top-level-thinking", action="store_true",
                        help="also send ZINC's top-level enable_thinking")
    parser.add_argument("--cases", default="", help="comma-separated case names to run")
    parser.add_argument("models", nargs="+", metavar="id=path")
    args = parser.parse_args()
    only = set(filter(None, args.cases.split(",")))
    servers = ("vulkan", "rocm") if args.server == "both" else (args.server,)
    workdir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(workdir, exist_ok=True)

    results = []
    for spec in args.models:
        model_id, gguf = spec.split("=", 1)
        server = ReferenceServer(args.reference_server, gguf, os.path.join(workdir, f"reference-{model_id}.log")) \
            if args.reference_server else None
        try:
            for case, body in cases(args.top_level_thinking):
                if only and case not in only:
                    continue
                for path in servers:
                    reference = server.render(body) if server else \
                        render(args.baseline_render, path, gguf, body, workdir)
                    row = compare({"model": model_id, "server": path, "case": case}, reference,
                                  render(args.zinc_render, path, gguf, body, workdir))
                    results.append(row)
                    print(f"{model_id:26s} {path:6s} {case:30s} {'match' if row['match'] else 'DIFF '} "
                          f"tokens={row.get('tokens')}", flush=True)
        finally:
            if server:
                server.close()

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)
    matched = sum(row["match"] for row in results)
    print(f"{matched}/{len(results)} cases match; results in {args.out}")
    raise SystemExit(0 if matched == len(results) else 1)


if __name__ == "__main__":
    main()
