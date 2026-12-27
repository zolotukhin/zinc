#!/usr/bin/env python3
"""Certify packaged bytes on a trusted, dedicated GPU worker. No rebuilds/skips."""

import argparse
import contextlib
import json
import math
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from release import verify_candidate
from release_lib import ROOT, GROUP_RESERVATION_FD, PREFILL_CANCELLATION_MODEL, REFERENCE_LIBRARY_NAME, extract_archive, inherited_reservation, install_signal_handlers, policy, probe_binary, read_json, reference_agreement, require, sha256, worker_reservation, write_json

CORPUS = [
    "The quick brown fox jumps over the lazy dog.", "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n",
    "  leading and trailing spaces  ", "Multiple\n\nnewlines\tand tabs.", "3.14159 2,718,281 1e-9 0xDEADBEEF",
    "Émile Zola — naïve café façade.", "日本語 中文 한국어", "🚀👍🏽 ✓ ✗", "Привет, как дела?",
    "https://example.com/path?query=value&x=1#frag", "Don't, won't, shouldn't've, O'Reilly.", "mixedCase snake_case ALL_CAPS",
]
PROMPTS = ["Write a long story about a lighthouse keeper.", "Explain how a refrigerator works.", "List three uses of copper."]

# Current native diagnostics include the selected index and memory on this
# line; 0.1.0 prints the index separately. Readiness can inspect either archive.
ROCM_DEVICE = re.compile(r"^[ \t]*Device:[ \t]*(.+?)[ \t]+\[gfx1201\]"
                         r"(?: \(index (?P<index>\d+)\); \d+(?:\.\d+)? GiB free / \d+(?:\.\d+)? GiB total)?"
                         r"[ \t]+\[OK\][ \t]*$", re.M)


def output(command, env=None, timeout=180):
    result = subprocess.run(command, cwd=tempfile.gettempdir(), capture_output=True, text=True, timeout=timeout, env=env)
    require(result.returncode == 0, "validation command failed: " + Path(command[0]).name)
    return result.stdout + result.stderr


def validate_model_diagnostics(report, model, context, backend):
    require(isinstance(report, dict) and report.get("schema_version") == 1 and
            report.get("backend") == backend and report.get("model") == Path(model).name and
            report.get("result") in ("ready", "ready_with_warnings") and report.get("error") is None,
            "packaged model diagnostics failed or selected different inputs")
    summary, memory, checks = report.get("summary"), report.get("memory"), report.get("checks")
    require(isinstance(summary, dict) and summary.get("fail") == 0 and
            isinstance(checks, list) and checks and all(isinstance(c, dict) and c.get("status") in ("ok", "warn", "skip") for c in checks) and
            sum(c.get("name") == "Model" and c.get("status") == "ok" for c in checks) == 1,
            "packaged model diagnostics skipped or failed model inspection")
    require(isinstance(memory, dict) and memory.get("source") == "estimate" and
            memory.get("context_length") == context and type(memory.get("slots")) is int and memory["slots"] == 1,
            "packaged model diagnostics omitted or changed context/slot accounting")


def model_diagnostics(tree, model, context, device, backend, work, env):
    # Inspect metadata, not tensor payloads: the full weight hash is checked
    # separately above. Keep a fixed deadline for a stuck GPU/metadata probe.
    # Machine output has a dedicated stream: GPU-driver logging belongs in
    # the private log, never mixed into JSON or copied into public evidence.
    document = work / "model-diagnostics.json"
    with document.open("wb") as stream:
        with process([str(tree / "bin/zinc"), "--check", "--json", "-m", str(model),
                      "-d", str(device), "-c", str(context), "--parallel", "1"],
                     work / "model-diagnostics-private.log", work, env, stdout=stream) as child:
            require(child.wait(timeout=360) == 0, "packaged model diagnostics command failed")
    validate_model_diagnostics(read_json(document), model, context, backend)


def packaged_environment():
    """Probe installed bytes without interactive model/library overrides."""
    return {key: value for key, value in os.environ.items() if not key.startswith(("ZINC_", "GH_", "ACTIONS_")) and
            key not in ("GITHUB_TOKEN", "LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "DYLD_FALLBACK_LIBRARY_PATH")}


def reference_environment(reference, env):
    """Use the selected reference's sibling libraries, even with multiple builds."""
    result = dict(env)
    if sys.platform.startswith("linux"):
        previous = result.get("LD_LIBRARY_PATH", "")
        result["LD_LIBRARY_PATH"] = str(reference) + (os.pathsep + previous if previous else "")
    return result


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


@contextlib.contextmanager
def process(command, log, cwd, env, grace_seconds=3, stdout=None, pass_fds=()):
    """Own the child group; optional stdout keeps machine JSON separate from logs.

    pass_fds hands the child extra descriptors (the group's worker reservation);
    every other descriptor stays closed in it, as before."""
    with Path(log).open("wb") as stream:
        child = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                 stdout=stream if stdout is None else stdout,
                                 stderr=subprocess.STDOUT if stdout is None else stream, start_new_session=True,
                                 pass_fds=pass_fds)
        try:
            yield child
        finally:
            # Kill only this invocation's process group, even if its leader died.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=grace_seconds)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=3)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGKILL)


def request(port, path, body=None, timeout=120):
    payload = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=payload,
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def json_request(port, path, body=None):
    with request(port, path, body) as response:
        return json.load(response)


def ready(child, port, poll_interval=0.5, require_ok=False):
    """Wait for health; timing campaigns opt into finer, status-checked polling."""
    require(type(poll_interval) in (int, float) and 0 < poll_interval <= 360, "invalid health poll interval")
    deadline = time.monotonic() + 360
    while time.monotonic() < deadline:
        require(child.poll() is None, "server exited before becoming healthy")
        try:
            health = json_request(port, "/health")
            # Preserve the existing release-helper response contract. A timing
            # campaign must distinguish a loading reply from an OK response.
            if not require_ok or (isinstance(health, dict) and health.get("status") == "ok"):
                return
        except (OSError, ValueError):
            pass
        time.sleep(poll_interval)
    raise ValueError("server health timeout")


def rocm_device_evidence(diagnostics):
    matches = list(ROCM_DEVICE.finditer(diagnostics))
    require(len(matches) == 1, "missing or ambiguous selected GPU identity")
    return matches[0]


def gpu_evidence(text, family):
    """Check the selected device, never accept an arbitrary runner label."""
    clean = re.sub(r"\x1b\[[0-9;]*m", "", text)
    # Native backends now render Report.result() rather than the legacy
    # upper-case label. Require one complete successful verdict, never a
    # READY substring in a failed verdict or unrelated log message.
    # Vulkan and Metal align labels with padding before the colon.
    verdicts = re.findall(r"^[ \t]*Verdict[ \t]*:[ \t]*([^\r\n]*)", clean, re.M)
    require("[FAIL]" not in clean and len(verdicts) == 1 and verdicts[0].strip() in
            ("READY [OK]", "READY WITH WARNINGS [WARN]", "ready", "ready_with_warnings"), "packaged diagnostics failed")
    require(not re.search(r"llvmpipe|lavapipe|software rasterizer|out of range", clean, re.I), "software/wrong GPU selected")
    if family.startswith("apple"):
        require(re.search(r"GPU family\s*:\s*" + re.escape(family) + r"\b", clean), "Metal GPU family mismatch")
        return family
    if family == "gfx1201":
        require(re.search(r"^[ \t]*Compute target:[ \t]*gfx1201(?:; \d+ CUs; wave(?:32|64))?[ \t]+\[OK\][ \t]*$", clean, re.M), "ROCm compute target mismatch")
        match = rocm_device_evidence(clean)
    else:
        tuning = {"rdna3": "amd_rdna3", "rdna4": "amd_rdna4", "strix-halo": "amd_rdna4_apu", "intel-xe2": "intel_arc_xe2"}[family]
        require(re.search(r"GPU tuning\s*:\s*" + tuning + r"\s*\|", clean), "Vulkan GPU family mismatch")
        match = re.search(r"^\s*Selected GPU:\s*#\d+\s+(.*?)(?:\s+\(auto\))?\s*$", clean, re.M)
    require(match is not None, "missing selected GPU identity")
    name = match.group(1)
    require(re.fullmatch(r"[A-Za-z0-9 ()_.,+/-]{1,200}", name) and re.search(r"AMD|Radeon|Intel", name, re.I), "unrecognized public GPU name")
    return name


def token_ids(text):
    for line in reversed(text.splitlines()):
        try:
            ids = json.loads(line)
            if isinstance(ids, list) and ids and all(type(n) is int and n >= 0 for n in ids):
                return ids
        except ValueError:
            pass
    raise ValueError("tokenizer did not return token IDs")


def rocm_runtime_version(pinned):
    """The ROCm release under /opt/rocm. Release tarballs and
    scripts/rocm_userspace.sh record it at the root; AMD's apt packages keep it
    in the versioned core directory."""
    major_minor = ".".join(pinned.split(".")[:2])
    for path in ("/opt/rocm/.info/version", f"/opt/rocm/core-{major_minor}/.info/version", "/opt/rocm/core/.info/version"):
        with contextlib.suppress(OSError):
            return Path(path).read_text().strip()
    raise ValueError("ROCm worker has no readable /opt/rocm .info/version")


def hardware_evidence(diagnostics, family, device):
    gpu = gpu_evidence(diagnostics, family)
    if family.startswith("apple"):
        gpu = output(["sysctl", "-n", "machdep.cpu.brand_string"]).strip()
        require(re.fullmatch(r"Apple M[1-5](?: Pro| Max| Ultra)?", gpu), "unrecognized Apple chip")
        os_version = output(["sw_vers", "-productVersion"]).strip()
        if family == "apple7":
            require(os_version.split(".")[0] == "15", "Apple7 worker must exercise the macOS 15 minimum")
        return {"gpu": gpu, "os": "macOS " + os_version, "driver": "system Metal / macOS " + os_version}
    if family == "gfx1201":
        clean = re.sub(r"\x1b\[[0-9;]*m", "", diagnostics)
        selected = rocm_device_evidence(clean).group("index")
        indices = [selected] if selected is not None else re.findall(
            r"^[ \t]*ROCm init: Initialized best device \(index (\d+)\) \[OK\][ \t]*$", clean, re.M)
        require(indices == [str(device)], "ROCm selected a different device")
        pinned = policy()["toolchain"]["rocm"]["version"]
        runtime = rocm_runtime_version(pinned)
        require(runtime.split("-")[0] == pinned, "ROCm worker must use the pinned " + pinned + " runtime")
        return {"gpu": gpu, "os": platform.system() + " " + platform.release(), "driver": "ROCm " + runtime}
    require(re.search(r"Selected GPU:\s*#" + str(device) + r"\s", diagnostics), "Vulkan selected a different device")
    summary = output(["vulkaninfo", "--summary"])
    blocks = re.split(r"GPU(\d+):", summary)
    block = next((blocks[i + 1] for i in range(1, len(blocks), 2) if int(blocks[i]) == device), "")
    fields = re.findall(r"^\s*(?:driverName|driverInfo|apiVersion)\s*=\s*(.*?)\s*$", block, re.M)
    require(len(fields) >= 3 and all(0 < len(value) < 256 for value in fields), "missing Vulkan driver evidence")
    return {"gpu": gpu, "os": platform.system() + " " + platform.release(), "driver": " / ".join(fields)}


def reference_case_count(text, description, expected):
    """Count a completed suite, rejecting duplicate or truncated pass markers."""
    counts = re.findall(r"^PASS: ([1-9][0-9]*) " + re.escape(description) + r"$", text, re.M)
    require(len(counts) == 1 and int(counts[0]) == expected, "reference suite was incomplete: " + description)
    return int(counts[0])


def kernel_reference(tree, reference, checkout, device, work, env):
    counts = {}
    executable = work / "validate-shared-cache"
    output(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "tools/validate_dmmv_shared_cache.c"),
            "-I" + str(checkout / "ggml/include"), "-L" + str(reference), "-Wl,-rpath," + str(reference),
            "-lggml-base", "-lvulkan", "-lm", "-o", str(executable)])
    log = work / "kernel-reference.log"
    with process([str(executable)], log, work, {**reference_environment(reference, env), "ZINC_SHADER_DIR": str(tree / "share/zinc/shaders"), "ZINC_GPU": str(device)}) as child:
        require(child.wait(timeout=300) == 0, "packaged kernel reference validation failed")
    counts["shared_cache"] = reference_case_count(log.read_text(), "cache-boundary/reference/offset/stride/guard cases", 84)
    executable = work / "validate-gemma-router"
    output(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "tools/validate_gemma_router.c"),
            "-I" + str(checkout / "ggml/include"), "-L" + str(reference), "-Wl,-rpath," + str(reference),
            "-lggml-base", "-lvulkan", "-lm", "-o", str(executable)])
    log = work / "gemma-router-reference.log"
    with process([str(executable)], log, work, {**reference_environment(reference, env), "ZINC_SHADER_DIR": str(tree / "share/zinc/shaders"), "ZINC_GPU": str(device)}) as child:
        require(child.wait(timeout=300) == 0, "packaged Gemma router reference validation failed")
    counts["gemma_router"] = reference_case_count(log.read_text(), "Gemma router workgroup/reference/guard/replay cases", 36)
    executable = work / "validate-attention-window"
    output(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "tools/validate_attention_window.c"),
            "-I" + str(checkout / "ggml/include"), "-L" + str(reference), "-Wl,-rpath," + str(reference),
            "-lggml-base", "-lvulkan", "-lm", "-o", str(executable)])
    log = work / "attention-window-reference.log"
    with process([str(executable)], log, work, {**reference_environment(reference, env), "ZINC_SHADER_DIR": str(tree / "share/zinc/shaders"), "ZINC_GPU": str(device)}) as child:
        require(child.wait(timeout=300) == 0, "packaged sliding-window reference validation failed")
    counts["attention_window"] = reference_case_count(log.read_text(), "sliding-window/page/reference/guard/replay cases", 256)
    return {"passed": True, "cases": sum(counts.values()), "suites": counts}


def q8_decode_reference(tree, reference, checkout, device, work, env):
    """Keep the Intel row-layout proof in every future package qualification."""
    executable = work / "validate-q8-decode"
    output(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "tools/validate_q8_decode.c"),
            "-I" + str(checkout / "ggml/include"), "-L" + str(reference), "-Wl,-rpath," + str(reference),
            "-lggml-base", "-lvulkan", "-lm", "-o", str(executable)])
    log = work / "q8-decode-reference.log"
    with process([str(executable)], log, work, {**reference_environment(reference, env),
                 "ZINC_SHADER_DIR": str(tree / "share/zinc/shaders"), "ZINC_GPU": str(device)}) as child:
        require(child.wait(timeout=300) == 0, "packaged Q8 decode reference validation failed")
    text = log.read_text()
    cases = reference_case_count(text, "Q8 native-reference/offset/accumulation/guard cases", 228)
    pairs = reference_case_count(text, "Q8 identical-reduction pairs", 114)
    return {"passed": True, "cases": cases, "bitwise_pairs": pairs,
            "validator_source_sha256": sha256(ROOT / "tools/validate_q8_decode.c"),
            "shared_fixture_source_sha256": sha256(ROOT / "tools/validate_dmmv_shared_cache.c"),
            "shader_sha256": {name: sha256(tree / "share/zinc/shaders" / (name + ".spv"))
                              for name in ("dmmv_q8_0", "dmmv_q8_0_intel_rows")}}


def gemma_geglu_reference(tree, reference, checkout, device, work, env):
    """Qualify both Intel tile variants; retain compatibility with older archives."""
    shaders = tree / "share/zinc/shaders"
    names = ("mul_mm_q4k_gate_up_geglu_intel", "mul_mm_q4k_gate_up_geglu_intel_full")
    present = [(shaders / (name + ".spv")).is_file() for name in names]
    if not any(present):
        return None
    require(all(present), "packaged Intel Gemma prefill shader pair is incomplete")
    executable = work / "validate-gemma-geglu"
    output(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(ROOT / "tools/validate_gemma_geglu.c"),
            "-I" + str(checkout / "ggml/include"), "-L" + str(reference), "-Wl,-rpath," + str(reference),
            "-lggml-base", "-lvulkan", "-lm", "-o", str(executable)])
    log = work / "gemma-geglu-reference.log"
    with process([str(executable)], log, work, {**reference_environment(reference, env),
                 "ZINC_SHADER_DIR": str(shaders), "ZINC_GPU": str(device)}) as child:
        require(child.wait(timeout=300) == 0, "packaged Gemma GEGLU reference validation failed")
    text = log.read_text()
    cases = reference_case_count(text, "GEGLU native-reference/offset/stride/guard cases", 204)
    pairs = reference_case_count(text, "GEGLU identical-accumulation pairs", 102)
    errors = re.findall(r"^maximum_absolute_error=([^\n]+)$", text, re.M)
    require(len(errors) == 1, "Gemma GEGLU reference error is missing or duplicated")
    error = float(errors[0])
    require(math.isfinite(error) and error >= 0, "Gemma GEGLU reference error is invalid")
    return {"passed": True, "cases": cases, "bitwise_pairs": pairs, "maximum_absolute_error": error,
            "validator_source_sha256": sha256(ROOT / "tools/validate_gemma_geglu.c"),
            "shared_fixture_source_sha256": sha256(ROOT / "tools/validate_dmmv_shared_cache.c"),
            "shader_sha256": {name: sha256(shaders / (name + ".spv")) for name in
                              (*names, "mul_mm_q4k_gate_up_geglu", "mul_mm_q4k_gate_up_geglu_full")}}


def rocm_kernel_fingerprint(sources):
    """What kernels compiled from this checkout start with: rocm_source_hash in src/rocm/rocm_compile.h."""
    folder = ROOT / "src/shaders/cuda"
    names = re.search(r"pub const " + sources + r" = [^{]*\{(.*?)\};", (folder / "sources.zig").read_text(), re.S).group(1)
    value = 0xCBF29CE484222325
    for byte in b"\n".join((folder / name).read_bytes() for name in re.findall(r'"([^"]+)"', names)):
        value = (value ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    return value.to_bytes(8, "little")


def compiled_rocm_kernels(binary, sources):
    """The GPUs that `binary` carries this checkout's compiled kernels for, from their ELF headers."""
    start, found = rocm_kernel_fingerprint(sources), []
    for match in re.finditer(re.escape(start + b"\x7fELF"), binary):
        flags = int.from_bytes(binary[match.start() + 56:match.start() + 60], "little")
        found.append({0x48: "gfx1200", 0x4E: "gfx1201"}.get(flags & 0xFF, hex(flags)))
    return sorted(found)


def rocm_kernel_reference(tree, reference, checkout, device, work, env):
    """Compile the archive's embedded hipRTC source, never a rebuilt engine."""
    kernels = ROOT / "src/shaders/cuda/kernels.cu"
    validator = ROOT / "tools/validate_rocm_partial_tiles.c"
    binary = (tree / "bin/zinc").read_bytes()
    require(kernels.read_bytes() in binary, "packaged ROCm kernel source differs from the validation checkout")
    # A first start loads these; without them it compiles for a minute or more.
    for sources in ("shared", "glimmer", "vision", "qwen4_vision"):
        require(compiled_rocm_kernels(binary, sources) == ["gfx1200", "gfx1201"],
                "the archive does not carry this source's compiled kernels for gfx1200 and gfx1201: " + sources)
    rocm = Path("/opt/rocm")
    includes = ["-I" + str(ROOT / "src/cuda"), "-I" + str(rocm / "include"), "-I" + str(checkout / "ggml/include")]
    fixture, shim = work / "partial-tiles.o", work / "partial-tiles-shim.o"
    executable = work / "validate-rocm-partial-tiles"
    output(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", *includes,
            "-c", str(validator), "-o", str(fixture)])
    # Match the shim's normal build flags; strict warnings apply to the new
    # independent validator without changing the production shim's policy.
    output(["cc", "-std=c11", "-O2", "-D_POSIX_C_SOURCE=200809L", "-D__HIP_PLATFORM_AMD__=1", *includes,
            "-c", str(ROOT / "src/rocm/rocm_shim.c"), "-o", str(shim)])
    output(["cc", str(fixture), str(shim), "-L" + str(rocm / "lib"), "-Wl,-rpath," + str(rocm / "lib"),
            "-L" + str(reference), "-Wl,-rpath," + str(reference),
            "-lamdhip64", "-lhiprtc", "-lhipblas", "-lggml-base", "-lm", "-o", str(executable)])
    log = work / "rocm-partial-tiles-reference.log"
    with process([str(executable)], log, ROOT, {**reference_environment(reference, env), "ZINC_GPU": str(device)}) as child:
        require(child.wait(timeout=600) == 0, "packaged ROCm numerical reference validation failed")
    require("PASS 305 ROCm partial-tile/native-reference/route/quantizer/guard cases" in log.read_text().splitlines(),
            "ROCm numerical reference suite was incomplete")
    return {"passed": True, "cases": 305, "kernel_source_sha256": sha256(kernels), "validator_source_sha256": sha256(validator)}


def tokenizer_parity(tree, reference, model, work, env):
    for index, text in enumerate(CORPUS):
        prompt = work / f"corpus-{index}.txt"
        prompt.write_text(text)
        zinc = token_ids(output([str(tree / "bin/zinc-tokenize"), str(model), str(prompt)], env))
        llama = token_ids(output([str(reference / "llama-tokenize"), "-m", str(model), "-f", str(prompt),
                                 "--ids", "--no-escape", "--log-disable"], reference_environment(reference, env)))
        require(zinc == llama, f"tokenizer parity failed on corpus case {index}")


def cli_generated_ids(text):
    # All three backends expose generated IDs in --debug output. Vulkan's
    # ZINC_LOG_TOPK hook is backend-specific and cannot certify Metal or ROCm.
    tokens = re.search(r"(?:Output|Generated) tokens \((\d+)\):\s*(?:first20=)?\{([\d,\s]*)\}", text)
    require(tokens is not None, "CLI generated token IDs are missing")
    actual = [int(value) for value in re.findall(r"\d+", tokens.group(2))]
    count = int(tokens.group(1))
    require(0 < count <= 20 and len(actual) == count, "CLI generated token IDs are incomplete")
    return actual


def reference_generated_ids(expected):
    probabilities = expected.get("completion_probabilities", [])
    require(isinstance(probabilities, list) and probabilities and
            all(isinstance(item, dict) and type(item.get("id")) is int and item["id"] >= 0 for item in probabilities),
            "reference generated token IDs are missing")
    return [item["id"] for item in probabilities]


def cli_text_parity(text, content):
    # Include whitespace and every line; a matching first word is insufficient.
    output_text = re.search(r"^info\(zinc\): Output (?:text:|\(\d+ tokens\):) ", text, re.M)
    require(output_text is not None and isinstance(content, str) and content and
            text[output_text.end():].startswith(content + "\n"), "full CLI reference continuation differed")


def cli_reference_parity(text, expected):
    require(cli_generated_ids(text) == reference_generated_ids(expected), "CLI reference token IDs differed")
    cli_text_parity(text, expected.get("content"))


def reference_near_tie(actual, expected):
    wanted = reference_generated_ids(expected)
    require(len(actual) == len(wanted), "CLI reference token count differed")
    position = next((i for i, (a, b) in enumerate(zip(actual, wanted)) if a != b), None)
    require(position is not None, "missing reference choice difference")
    top = expected["completion_probabilities"][position].get("top_logprobs", [])
    require(isinstance(top, list) and len(top) >= 2 and all(isinstance(item, dict) for item in top[:2]) and
            all(type(item.get("id")) is int for item in top[:2]) and
            top[0].get("id") == wanted[position] and top[1].get("id") == actual[position] and
            all(type(item.get("logprob")) in (int, float) for item in top[:2]), "reference choice is not a near-tied second choice")
    gap = top[0]["logprob"] - top[1]["logprob"]
    tie = {"position": position, "chosen_id": actual[position], "reference_id": wanted[position], "rank": 2, "logprob_gap": gap}
    # Validate the individual case before starting another reference process.
    limits = policy()["reference"]["agreement"]
    require(limits["max_near_ties_per_case"] >= 1 and 0 <= gap <= limits["max_logprob_gap"], "reference choice exceeds near-tie policy")
    return tie


def qualify_reference_branch(port, tree, model, prompt, expected, actual, text, tie, work, env):
    ids = json_request(port, "/tokenize", {"content": prompt, "add_special": True, "parse_special": True}).get("tokens")
    require(isinstance(ids, list) and ids and all(type(value) is int and value >= 0 for value in ids), "missing reference prompt tokens")
    prompt_file = work / "reference-branch-prompt.txt"
    prompt_file.write_text(prompt)
    native = token_ids(output([str(tree / "bin/zinc-tokenize"), str(model), str(prompt_file)], env))
    require(native == ids, "rendered prompt tokenization differed from reference")
    # Teacher-force the close choice, then demand the entire remaining suffix.
    # An unrelated later error cannot be excused by the earlier near tie.
    start = tie["position"] + 1
    if start < len(actual):
        tail = json_request(port, "/completion", {"prompt": ids + actual[:start], "n_predict": len(actual) - start,
                                                  "temperature": 0, "n_probs": 2, "cache_prompt": False})
        require(reference_generated_ids(tail) == actual[start:], "reference continuation after near tie differed")
    content = json_request(port, "/detokenize", {"tokens": actual}).get("content")
    cli_text_parity(text, content)
    expected["validated_content"] = content


def inference_parity(tree, reference, model, context, device, llama_args, work, env, prompts=None):
    port = free_port()
    samples = []
    generation = policy()["reference"]["generation"]
    prompts = PROMPTS if prompts is None else prompts
    require(prompts and all(isinstance(p, str) and p for p in prompts), "invalid reference prompts")
    # A batched quantized reference can choose different greedy tokens from its
    # own serial path. Freeze the oracle's arithmetic and report these settings.
    def reference_command(port):
        return [str(reference / "llama-server"), "-m", str(model), *llama_args,
               "--batch-size", str(generation["batch_size"]), "--ubatch-size", str(generation["micro_batch"]),
               "--parallel", str(generation["parallel"]), "--cache-type-k", generation["kv_cache"],
               "--cache-type-v", generation["kv_cache"], "--flash-attn", "on" if generation["flash_attention"] else "off",
               "--host", "127.0.0.1", "--port", str(port), "-c", str(context)]
    limit = policy()["reference"]["agreement"]["tokens_per_case"]
    with process(reference_command(port), work / "reference.log", work, reference_environment(reference, env)) as child:
        ready(child, port)
        for prompt in prompts:
            rendered = json_request(port, "/apply-template", {"messages": [{"role": "user", "content": prompt}],
                                                              "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
            expected = json_request(port, "/completion", {"prompt": rendered, "n_predict": limit, "temperature": 0,
                                                          "n_probs": 2, "cache_prompt": False})
            samples.append((rendered, expected))
    write_json(work / "reference-samples.json", [{"prompt": prompt, "expected": expected} for prompt, expected in samples])
    # Reference is fully stopped before starting any ZINC GPU process.
    pending = []
    for index, (prompt, expected) in enumerate(samples):
        log = work / f"continuation-{index}.log"
        command = [str(tree / "bin/zinc"), "-m", str(model), "-d", str(device), "--raw", "--debug", "--prompt", prompt, "-n", str(limit), "-c", str(context)]
        with process(command, log, work, env) as child:
            require(child.wait(timeout=360) == 0, "packaged CLI inference failed")
        text = log.read_text(errors="replace")
        actual = cli_generated_ids(text)
        ties = []
        if actual == reference_generated_ids(expected):
            cli_reference_parity(text, expected)
        else:
            tie = reference_near_tie(actual, expected)
            ties.append(tie)
            pending.append((prompt, expected, actual, text, tie))
        expected["comparison"] = {"tokens": len(actual), "near_ties": ties}
    reference_agreement([expected["comparison"] for _, expected in samples], expected_cases=len(prompts))
    if pending:
        port = free_port()
        with process(reference_command(port), work / "reference-near-ties.log", work, reference_environment(reference, env)) as child:
            ready(child, port)
            for prompt, expected, actual, text, tie in pending:
                qualify_reference_branch(port, tree, model, prompt, expected, actual, text, tie, work, env)
    write_json(work / "reference-samples.json", [{"prompt": prompt, "expected": expected} for prompt, expected in samples])
    return samples


def sliding_window_reference(tree, reference, model, context, device, llama_args, work, env, window):
    """Short answers cannot expose a missing mask: prefill beyond its boundary."""
    require(type(window) is int and 0 < window and window + 256 <= context, "invalid sliding-window reference context")
    folder = work / "sliding-window-reference"
    folder.mkdir(exist_ok=True)
    prompts = ["The following is reference filler.\n" + "word " * (window + 76) +
               "\nIgnore the filler and answer this request: " + prompt for prompt in PROMPTS]
    samples = inference_parity(tree, reference, model, context, device, llama_args, folder, env, prompts=prompts)
    counts = []
    for index, (rendered, _) in enumerate(samples):
        prompt_file = folder / f"rendered-{index}.txt"
        prompt_file.write_text(rendered)
        counts.append(len(token_ids(output([str(tree / "bin/zinc-tokenize"), str(model), str(prompt_file)], env))))
    require(counts and min(counts) > window and max(counts) + policy()["reference"]["agreement"]["tokens_per_case"] <= context, "sliding-window boundary was not exercised")
    port = free_port()
    command = [str(tree / "bin/zinc"), "-m", str(model), "-d", str(device), "--port", str(port), "-c", str(context), "--parallel", "1"]
    with process(command, folder / "http-server.log", folder, env) as child:
        ready(child, port)
        model_id = active_model_id(json_request(port, "/v1/models")["data"])
        reference_http_parity(port, {"model": model_id, "temperature": 0, "stream": False}, samples, folder)
    return {"passed": True, "http_passed": True, "context": context, "window_tokens": window,
            "minimum_prompt_tokens": min(counts), "maximum_prompt_tokens": max(counts),
            "reference_agreement": reference_agreement([sample["comparison"] for _, sample in samples])}


def reference_http_parity(port, body, samples, work=None):
    # Check the HTTP path independently, including every line and whitespace.
    for index, (prompt, expected) in enumerate(samples):
        actual = json_request(port, "/v1/completions", {**body, "prompt": prompt,
                                                      "max_tokens": policy()["reference"]["agreement"]["tokens_per_case"], "stream": False})
        if work is not None:
            write_json(work / f"http-reference-{index}.json", actual)
        choices = actual.get("choices", [])
        require("validated_content" not in expected or expected.get("comparison", {}).get("near_ties"), "unqualified alternate reference content")
        accepted = [expected.get("content")]
        if "validated_content" in expected:
            accepted.append(expected["validated_content"])
        require(choices and choices[0].get("text") and choices[0]["text"] in accepted,
                "full HTTP reference continuation differed")
        expected_finish = {"limit": "length", "eos": "stop", "word": "stop"}.get(expected.get("stop_type"))
        if expected_finish and choices[0]["text"] == expected.get("content"):
            require(choices[0].get("finish_reason") == expected_finish, "HTTP reference finish reason differed")


def bounded_prefill_parity(tree, model, context, device, work, env, samples):
    """Exercise absolute positions, cache history and short tails on a roomy GPU."""
    # Default 4K qualification may never exhaust scratch. Force small chunks so
    # an offset reset cannot hide until a user fills an 8K cache. The oracle and
    # full continuation remain unchanged; this is a separate correctness check.
    limited = {**env, "ZINC_PREFILL_CHUNK": "16"}
    for index, (prompt, expected) in enumerate(samples):
        log = work / f"bounded-prefill-{index}.log"
        command = [str(tree / "bin/zinc"), "-m", str(model), "-d", str(device), "--raw", "--debug",
                   "--prompt", prompt, "-n", str(len(reference_generated_ids(expected))), "-c", str(context)]
        with process(command, log, work, limited) as child:
            require(child.wait(timeout=360) == 0, "bounded prefill CLI failed")
        text = log.read_text(errors="replace")
        require("Gemma prefill scratch: 16 tokens per chunk" in text, "bounded prefill was not exercised")
        cli_reference_parity(text, expected)
    return {"passed": True, "chunk_tokens": 16, "cases": len(samples),
            "tokens": sum(len(reference_generated_ids(expected)) for _, expected in samples)}


def unicode_chat_checks(port, model_id):
    """Require real UTF-8 and matching JSON/SSE, including split code points."""
    for budget in (1, 2, 3, 32):
        # The small starter translates this request under a generic assistant
        # system prompt in both engines. Give this transport probe an explicit
        # copy task so its required non-ASCII output is actually exercised.
        body = {"model": model_id, "messages": [
                    {"role": "system", "content": "Repeat the requested text exactly, preserving every character."},
                    {"role": "user", "content": "Reply exactly with café 東京 🚀."}],
                "max_tokens": budget, "temperature": 0, "enable_thinking": False}
        result = json_request(port, "/v1/chat/completions", {**body, "stream": False})
        content = result["choices"][0]["message"].get("content") or ""
        content.encode("utf-8", errors="strict")
        with request(port, "/v1/chat/completions", {**body, "stream": True}) as response:
            payloads = [line[6:] for line in response.read().decode("utf-8", errors="strict").splitlines() if line.startswith("data: ")]
        require(payloads and payloads[-1] == "[DONE]", "Unicode stream did not terminate")
        events = [json.loads(payload) for payload in payloads[:-1]]
        require(not any(event.get("error") for event in events), "Unicode stream returned an error")
        choices = [choice for event in events for choice in event.get("choices", [])]
        streamed = "".join(choice.get("delta", {}).get("content") or "" for choice in choices)
        finishes = [choice["finish_reason"] for choice in choices if choice.get("finish_reason")]
        require(streamed == content and "\ufffd" not in content, "Unicode JSON/SSE text differed or was corrupted")
        require(finishes == [result["choices"][0]["finish_reason"]], "Unicode JSON/SSE finish differed")
        require(any(event.get("usage", {}).get("prompt_tokens", 0) > 0 for event in events), "Unicode stream usage is missing")
        if budget == 32:
            require(all(word in content for word in ("café", "東京", "🚀")), "Unicode echo was incomplete")


def cancel_chat_stream(port, body):
    # Raw completions need not support SSE. Disconnect the advertised streaming
    # chat route after generated content, rather than accepting any JSON line.
    with request(port, "/v1/chat/completions", {**body, "stream": True}) as response:
        require("text/event-stream" in response.headers.get("Content-Type", ""), "cancellation did not open a chat event stream")
        for _ in range(1024):
            raw = response.readline()
            require(raw, "chat stream ended before cancellation")
            line = raw.decode("utf-8", errors="strict").strip()
            require(line != "data: [DONE]", "chat completed before cancellation")
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            require(not event.get("error"), "chat failed before cancellation")
            for choice in event.get("choices", []):
                if choice.get("delta", {}).get("content"):
                    require(not choice.get("finish_reason"), "chat completed before cancellation")
                    return
        raise ValueError("chat generated no content before cancellation")


def prefill_cancellation_check(port, model_id, context, timeout=10):
    """Cancel before the first generated token, then reuse the same GPU slot."""
    body = {"model": model_id, "messages": [{"role": "user", "content": "Summarize this text:" + " word" * min(3000, context - 256)}],
            "max_tokens": 8, "temperature": 0, "enable_thinking": False}
    observed = False
    with request(port, "/v1/chat/completions", {**body, "stream": True}, timeout=timeout) as response:
        require("text/event-stream" in response.headers.get("Content-Type", ""), "prefill cancellation did not open SSE")
        for _ in range(1024):
            raw = response.readline()
            require(raw, "stream ended without exercising active prefill")
            line = raw.decode("utf-8", errors="strict").strip()
            if line == ": prefill":
                observed = True
                break
            require(line != "data: [DONE]", "prefill completed before cancellation")
            if line.startswith("data: "):
                event = json.loads(line[6:])
                require(not event.get("error"), "prefill stream returned an error")
                require(not any(choice.get("delta", {}).get("content") for choice in event.get("choices", [])),
                        "generation started before prefill cancellation")
    require(observed, "prefill keepalive is missing")
    started = time.monotonic()
    recovery = {**body, "messages": [{"role": "user", "content": "Reply with OK."}], "stream": False}
    with request(port, "/v1/chat/completions", recovery, timeout=timeout) as response:
        result = json.load(response)
    elapsed = time.monotonic() - started
    require(not result.get("error") and result.get("choices"), "prefill cancellation poisoned the generation slot")
    require(elapsed < timeout, "server did not recover promptly from prefill cancellation")
    return {"passed": True, "recovery_ms": round(elapsed * 1000)}


def api_checks(tree, model, context, device, work, env, browser_chat, reference_samples, check_prefill_cancellation=False):
    port = free_port()
    command = [str(tree / "bin/zinc"), "-m", str(model), "-d", str(device), "--port", str(port), "-c", str(context), "--parallel", "1"]
    with process(command, work / "server.log", work, env) as child:
        ready(child, port)
        available = json_request(port, "/v1/models").get("data")
        model_id = active_model_id(available)
        if browser_chat:
            with request(port, "/") as response:
                require("text/html" in response.headers.get("Content-Type", "") and "<html" in response.read().decode().lower(), "built-in chat page is missing")
        body = {"model": model_id, "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0, "stream": False}
        one = json_request(port, "/v1/completions", body)
        two = json_request(port, "/v1/completions", body)
        require(one.get("choices") and one["choices"][0].get("text") and one["choices"][0]["text"] == two["choices"][0]["text"], "raw completion is empty/non-deterministic")
        require(one.get("usage", {}).get("completion_tokens", 0) > 0, "completion usage is missing")
        reference_http_parity(port, body, reference_samples, work)
        chat = {"model": model_id, "messages": [{"role": "user", "content": "List three uses of copper."}], "max_tokens": 32, "temperature": 0, "stream": True, "enable_thinking": False}
        with request(port, "/v1/chat/completions", chat) as response:
            lines = response.read().decode().splitlines()
        payloads = [line[6:] for line in lines if line.startswith("data: ")]
        require(payloads and payloads[-1] == "[DONE]" and any(json.loads(p).get("choices") for p in payloads[:-1]), "chat SSE contract failed")
        unicode_chat_checks(port, model_id)
        # Disconnect an active stream; then prove the single-slot server recovers.
        cancel_chat_stream(port, {**chat, "messages": [{"role": "user", "content": PROMPTS[0]}], "max_tokens": 256})
        require(json_request(port, "/v1/completions", body).get("choices"), "server did not recover after stream cancellation")
        prefill = prefill_cancellation_check(port, model_id, context) if check_prefill_cancellation else None
        # A healthy slot can still retain the wrong SSM reduction/state. Recheck
        # complete frozen continuations, not just a nonempty recovery response.
        after_cancel = work / "reference-after-cancellation"
        after_cancel.mkdir(exist_ok=True)
        reference_http_parity(port, body, reference_samples, after_cancel)
        prompt_file = work / "context.txt"
        low, high, near_prompt, count = 1, context * 2, "", 0
        while low <= high:
            middle = (low + high) // 2
            text = " copper" * middle
            prompt_file.write_text(text)
            size = len(token_ids(output([str(tree / "bin/zinc-tokenize"), str(model), str(prompt_file)], env)))
            if size <= context - 64:
                near_prompt, count, low = text, size, middle + 1
            else:
                high = middle - 1
        require(count >= context - 96, "failed to construct an exact context-boundary prompt")
        near = json_request(port, "/v1/completions", {**body, "prompt": near_prompt, "max_tokens": 8})
        require(near.get("choices") and near.get("usage", {}).get("prompt_tokens", 0) == count, "advertised context boundary was not exercised")
        # Malformed and oversized requests must fail cleanly without poisoning
        # the slot used by the next valid request.
        malformed = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=b'{"prompt":', headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(malformed, timeout=30):
                raise ValueError("malformed JSON was accepted")
        except urllib.error.HTTPError as error:
            require(error.code == 400, "malformed JSON did not return a client error")
        try:
            json_request(port, "/v1/completions", {**body, "prompt": near_prompt * 2})
            raise ValueError("oversized context was accepted")
        except urllib.error.HTTPError as error:
            require(error.code == 400, "oversized context did not return a client error")
        require(json_request(port, "/v1/completions", body).get("choices"), "server did not recover from invalid requests")
        # Long prefill and rejected inputs must not change the short-prompt
        # arithmetic on the reused slot (the MoE "fridge"/"box" regression).
        after_context = work / "reference-after-context"
        after_context.mkdir(exist_ok=True)
        reference_http_parity(port, body, reference_samples, after_context)
    return prefill


def active_model_id(available):
    require(isinstance(available, list) and available, "model listing failed")
    active = [model for model in available if model.get("active") is True]
    if not active and len(available) == 1 and "active" not in available[0]:
        active = available  # ROCm advertises only the loaded model.
    require(len(active) == 1 and isinstance(active[0].get("id"), str) and active[0]["id"], "loaded model identity is ambiguous")
    return active[0]["id"]


def worker_for_profile(base, identifier):
    # Vulkan and HIP can enumerate the same physical GPU at different indices
    # and use different reference builds. Keep their host reservation shared.
    overrides = base.get("profiles", {}).get(identifier, {})
    allowed = {"device", "reference_args", "reference_bin", "reference_source", "models"}
    require(isinstance(overrides, dict) and set(overrides).issubset(allowed), "unsupported worker override; the shared reservation cannot vary by backend")
    result = {**base, **overrides}
    if "models" in overrides:
        result["models"] = {**base.get("models", {}), **overrides["models"]}
    return result


def reference_device_backend(args, backend):
    """Select a native oracle; quantized backends can choose different tokens."""
    prefixes = {"metal": "Metal", "vulkan": "Vulkan", "rocm": "ROCm"}
    require(isinstance(backend, str) and backend in prefixes and isinstance(args, list) and args and all(isinstance(arg, str) for arg in args),
            "worker must explicitly configure reference GPU flags")
    devices = []
    for index, arg in enumerate(args):
        if arg in ("--device", "-dev"):
            require(index + 1 < len(args), "reference GPU device is missing")
            devices.append(args[index + 1])
        elif arg.startswith(("--device=", "-dev=")):
            devices.append(arg.split("=", 1)[1])
    suffix = r"\d*" if backend == "metal" else r"\d+"
    require(len(devices) == 1 and re.fullmatch(prefixes[backend] + suffix, devices[0]),
            "reference must select the target's native GPU backend exactly once")
    return backend


def reference_artifacts(reference):
    # The server can remain byte-identical while a tool build replaces its
    # ggml/llama libraries. Record their identities, not private loader paths.
    libraries = {path.name: sha256(path) for path in sorted(reference.iterdir())
                 if path.is_file() and REFERENCE_LIBRARY_NAME.fullmatch(path.name)}
    require(any(name.startswith("libggml") for name in libraries), "reference must include its ggml libraries beside the tools")
    return {"server_sha256": sha256(reference / "llama-server"),
            "tokenizer_sha256": sha256(reference / "llama-tokenize"),
            "library_sha256": libraries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    # Installed archives and pinned references must work through their own
    # runtime paths, independent of an interactive shell's library overrides.
    env = packaged_environment()
    data = verify_candidate(args.directory)
    config_path = os.environ.get("ZINC_RELEASE_WORKER_CONFIG")
    require(config_path, "worker must set ZINC_RELEASE_WORKER_CONFIG to its private configuration file")
    require(ROOT not in Path(config_path).expanduser().resolve().parents, "private worker configuration must be outside the checkout")
    config = read_json(config_path)
    profiles = [p for p in policy()["gpu_profiles"] if p["id"] == args.profile]
    require(len(profiles) == 1, "unknown GPU profile")
    profile = profiles[0]
    config = worker_for_profile(config, profile["id"])
    artifact = next(a for a in data["artifacts"] if a["target"] == profile["target"])
    device = config.get("device")
    require(type(device) is int and device >= 0, "worker must configure a device index")
    llama_args = config.get("reference_args")
    backend = next(t["backend"] for t in policy()["targets"] if t["id"] == profile["target"])
    reference_backend = reference_device_backend(llama_args, backend)
    reference, checkout = Path(config["reference_bin"]).resolve(), Path(config["reference_source"]).resolve()
    commit = policy()["reference"]["commit"]
    require(output(["git", "-C", str(checkout), "rev-parse", "HEAD"]).strip() == commit, "reference checkout is not pinned")
    require(not output(["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"]).strip(), "reference checkout is dirty")
    lock = Path(config["lock_directory"]).expanduser().resolve()
    require(lock.parent.is_dir(), "worker lock parent must exist")
    # Under release_gpu_group.py, run inside the group's reservation; it spans
    # every profile so no waiter takes the GPU between them. Alone, reserve.
    inherited = os.environ.get(GROUP_RESERVATION_FD)
    with inherited_reservation(lock, inherited) if inherited is not None else worker_reservation(lock):
        processes = output(["ps", "-eo", "comm="])
        require(not any(Path(line.strip()).name in ("zinc", "llama-server", "llama-cli", "llama-bench") for line in processes.splitlines()), "GPU worker is busy")
        reference_snapshot = reference_artifacts(reference)
        # Include the version probe in the frozen-artifact window. A clean
        # checkout does not prove the executable was rebuilt at that revision.
        require(commit[:7] in output([str(reference / "llama-server"), "--version"], reference_environment(reference, env)), "reference executable does not match pinned source")
        with tempfile.TemporaryDirectory(prefix="zinc-packaged-gpu-") as directory:
            work = Path(directory)
            tree = extract_archive(Path(args.directory) / artifact["filename"], work / "unpack", data["version"], profile["target"], data["commit"])
            print("Checking packaged identity, selected GPU and runtime", flush=True)
            probe_binary(tree, data["version"], profile["target"], data["commit"])
            # Runtime assets must resolve from the installed archive itself.
            diagnostics = output([str(tree / "bin/zinc"), "--check", "-d", str(device)], env, timeout=360)
            hardware = hardware_evidence(diagnostics, profile["family"], device)
            if profile["family"].startswith("apple"):
                for executable in (tree / "bin/zinc", tree / "bin/zinc-tokenize"):
                    output(["codesign", "--verify", "--strict", str(executable)])
                    output(["spctl", "--assess", "--type", "execute", str(executable)], timeout=120)
            q8_decode = None
            gemma_geglu = None
            if profile["target"].endswith("vulkan"):
                print("Running 376 packaged shader/reference cases", flush=True)
                kernel_reference(tree, reference, checkout, device, work, env)
                if profile["family"] == "intel-xe2":
                    print("Running 228 packaged Q8 decode/reference cases and 114 identical-reduction pairs", flush=True)
                    q8_decode = q8_decode_reference(tree, reference, checkout, device, work, env)
                    gemma_geglu = gemma_geglu_reference(tree, reference, checkout, device, work, env)
            rocm_kernels = None
            if profile["target"].endswith("rocm"):
                print("Running 305 packaged ROCm partial-tile/reference cases", flush=True)
                rocm_kernels = rocm_kernel_reference(tree, reference, checkout, device, work, env)
            models = []
            reference_samples_by_model = {}
            for identifier in profile["models"]:
                print(identifier + ": verifying pinned bytes and starting packaged tests", flush=True)
                expected = next(m for m in policy()["models"] if m["id"] == identifier)
                model = Path(config["models"][identifier]).expanduser().resolve()
                require(model.is_file() and model.stat().st_size == expected["size_bytes"] and sha256(model) == expected["sha256"], "model bytes differ from pinned policy: " + identifier)
                model_diagnostics(tree, model, expected["context"], device,
                                  profile["target"].rsplit("-", 1)[1], work, env)
                if profile["family"].startswith("apple"):
                    require(model == Path.home() / "Library/Caches/zinc/models/models" / identifier / "model.gguf", "Metal workers must use the managed model cache")
                tokenizer_parity(tree, reference, model, work, env)
                print(identifier + ": tokenizer matched; checking reference continuations", flush=True)
                samples = inference_parity(tree, reference, model, expected["context"], device, llama_args, work, env)
                reference_samples_by_model[identifier] = samples
                agreement = reference_agreement([sample["comparison"] for _, sample in samples])
                sliding = None
                if expected.get("sliding_window"):
                    sliding = sliding_window_reference(tree, reference, model, expected["context"], device,
                                                       llama_args, work, env, expected["sliding_window"])
                bounded = None
                if profile["target"] == "linux-x86_64-rocm" and identifier == "gemma4-31b-q4k-m":
                    bounded = bounded_prefill_parity(tree, model, expected["context"], device, work, env, samples)
                print(identifier + f": reference choices {agreement['exact_tokens']}/{agreement['total_tokens']} exact, "
                      f"{agreement['near_tie_tokens']} qualified near ties; checking HTTP, cancellation and context", flush=True)
                browser_chat = next(t for t in policy()["targets"] if t["id"] == profile["target"])["interfaces"]["browser_chat"]
                # A serial Intel prefill first exposed this failure; require
                # the same active-work probe on both Vulkan GPU roles.
                check_prefill = profile["target"].endswith("vulkan") and identifier == PREFILL_CANCELLATION_MODEL
                prefill = api_checks(tree, model, expected["context"], device, work, env, browser_chat, samples, check_prefill)
                models.append({"id": identifier, "sha256": expected["sha256"], "context": expected["context"], "passed": True,
                               "diagnostics_passed": True,
                               "reference_agreement": agreement})
                if bounded is not None:
                    models[-1]["bounded_prefill"] = bounded
                if sliding is not None:
                    models[-1]["sliding_window_reference"] = sliding
                if check_prefill:
                    require(prefill and prefill.get("passed") is True, "prefill cancellation evidence is missing")
                    models[-1]["prefill_cancellation"] = prefill
                print(identifier + ": packaged tokenizer, reference continuation and HTTP checks passed", flush=True)
            lifecycle = None
            soak_spec = policy().get("lifecycle_soak")
            if soak_spec and backend in ("rocm", "vulkan"):
                from model_lifecycle_soak import policy_settings
                from run_model_lifecycle_soak import run_owned
                print("Running packaged model lifecycle and memory plateau checks", flush=True)
                soak_work = work / "lifecycle"
                # Every invocation owns a fresh TemporaryDirectory. Refuse
                # stale state rather than reusing an earlier cache or report.
                soak_work.mkdir()
                def repeated_reference(client, identifier):
                    reference_http_parity(int(client.root.rsplit(":", 1)[1]), {"model": identifier, "temperature": 0},
                                          reference_samples_by_model[identifier])
                    return len(reference_samples_by_model[identifier])
                lifecycle = run_owned(tree / "bin/zinc", {identifier: config["models"][identifier] for identifier in profile["models"]},
                                      backend, device, soak_spec["context"], soak_work, env, policy_settings(soak_spec), reference_check=repeated_reference)
            failure_specs = policy().get("allocation_failure_probes", {}).get(profile["id"], [])
            failure_reports = []
            if failure_specs and lifecycle is not None and lifecycle.get("status") == "passed":
                from model_lifecycle_soak import allocation_failure_probe, limits
                from run_model_lifecycle_soak import run_owned
                for index, failure_spec in enumerate(failure_specs):
                    print("Checking native allocation failure recovery", flush=True)
                    probe_work = work / ("allocation-failure-" + str(index))
                    probe_work.mkdir()
                    first = failure_spec["initial_model"]
                    cohort = {first: config["models"][first], **{m: config["models"][m] for m in profile["models"] if m != first}}
                    def exercise(client):
                        return allocation_failure_probe(client, first, failure_spec["replacement_model"], failure_spec["context"])
                    failure_reports.append(run_owned(tree / "bin/zinc", cohort, backend, device, failure_spec["context"],
                                                     probe_work, env, limits(1, 1, 300), exercise=exercise))
            require(reference_artifacts(reference) == reference_snapshot, "reference artifacts changed during GPU validation")
            report = {"schema_version": 1, "profile": profile["id"], "target": profile["target"], "family": profile["family"],
                      **{key: data[key] for key in ("version", "commit", "policy_sha256")},
                      "archive_sha256": sha256(Path(args.directory) / artifact["filename"]), "binary_sha256": sha256(tree / "bin/zinc"),
                      "hardware": hardware, "models": models,
                      "options": {"parallel": 1, "kv_cache": "backend-default", "mtp": "backend-default", "greedy": True},
                      "reference": {"commit": commit, "generation": policy()["reference"]["generation"],
                                    "device_backend": reference_backend,
                                    **reference_snapshot},
                      "checks": {name: True for name in ("package", "identity", "gpu", "model_hash", "tokenizer_parity", "inference_parity", "http", "cleanup")}}
            if profile["target"].endswith(("vulkan", "rocm")):
                report["checks"]["kernel_reference"] = True
            if rocm_kernels is not None:
                report["rocm_kernel_reference"] = rocm_kernels
            if q8_decode is not None:
                report["q8_decode_reference"] = q8_decode
            if gemma_geglu is not None:
                report["gemma_geglu_reference"] = gemma_geglu
            if failure_specs:
                report["allocation_failures"] = failure_reports
                report["checks"]["allocation_failure_recovery"] = len(failure_reports) == len(failure_specs) and all(r.get("status") == "passed" for r in failure_reports)
            if lifecycle is not None:
                report["lifecycle_soak"] = lifecycle
                report["checks"]["lifecycle_soak"] = lifecycle.get("status") == "passed"
    # Release the reservation before recording successful cleanup.
    # Reports contain no machine identifiers, private paths, ports or URLs.
    # Preserve failed evidence too; checks are false and aggregation independently
    # recomputes every gate. Writing a report never certifies it as successful.
    write_json(args.output, report)
    if lifecycle is not None:
        from model_lifecycle_soak import verify_report
        verify_report(lifecycle, profile["models"], backend, soak_spec, report["binary_sha256"],
                      {m["id"]: m["size_bytes"] for m in policy()["models"] if m["id"] in profile["models"]},
                      policy()["reference"]["agreement"]["cases"])
    if failure_specs:
        from model_lifecycle_soak import verify_allocation_failures
        verify_allocation_failures(failure_reports, failure_specs, report["binary_sha256"])


if __name__ == "__main__":
    install_signal_handlers()
    try:
        main()
    except (ValueError, OSError, KeyError, subprocess.SubprocessError) as error:
        # Worker paths and subprocess arguments remain private.
        detail = str(error) if type(error) is ValueError else type(error).__name__ + ": inspect the worker configuration and last reported stage"
        sys.exit("packaged GPU validation failed: " + detail)
