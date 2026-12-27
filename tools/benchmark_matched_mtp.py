#!/usr/bin/env python3
"""Run on the GPU host: one ZINC server per drafting mode, owned server groups only.

The pinned llama.cpp build takes part only with --engines zinc llama."""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
import tempfile
import time

import release_gpu as gpu
from release_lib import install_signal_handlers, sha256, worker_reservation, write_json

ROOT = Path(__file__).resolve().parent.parent
REFERENCE_MODEL = "qwen38-27b-q4k-m"
HARNESS = ("tools/benchmark_matched_mtp.py", "tools/parse_mtp_sample.mjs", "tools/mtp_workloads.mjs", "tools/performance_suite.mjs",
           "tools/benchmark_speculation.mjs", "tools/release_gpu.py", "tools/release_lib.py", "config/benchmark-reference.json")
# What the run itself decides about the server.
OWN_SWITCHES = ("ZINC_MTP", "ZINC_MTP_DRAFTS", "ZINC_PROMPT_CACHE")


def idle():
    names = subprocess.check_output(["ps", "-eo", "comm="], text=True).splitlines()
    if any(Path(name.strip()).name in ("zinc", "llama-server", "llama-cli", "llama-bench") for name in names):
        raise ValueError("GPU worker is busy; no process was interrupted")


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


def run_json(command):
    return json.loads(subprocess.check_output(command, text=True, timeout=60))


def text_hash(value):
    return hashlib.sha256(value.encode()).hexdigest()


def switch(text):
    """Parse NAME=VALUE for ZINC's environment."""
    name, separator, value = text.partition("=")
    if not separator or not value or not re.fullmatch(r"ZINC_[A-Z0-9_]+", name):
        raise argparse.ArgumentTypeError("expected ZINC_NAME=VALUE")
    if name in OWN_SWITCHES:
        raise argparse.ArgumentTypeError(name + " is set by the run itself")
    return name, value


def recorded_switches(switches):
    """The switches as the public report shows them: a file by its content, never by its path."""
    record = {}
    for name, value in switches.items():
        if os.sep in value or value.endswith(".gguf"):
            if not (Path(value).is_absolute() and Path(value).is_file()):
                raise ValueError(name + " needs the absolute path of a file")
            record[name] = {"sha256": sha256(value), "size_bytes": Path(value).stat().st_size}
        else:
            record[name] = value
    return record


def drafting_method(recorded):
    """The page's name for the drafter: one of its own file, else the model's NextN block."""
    for name, method in (("ZINC_INKLING_DRAFT_MODEL", "dspark"), ("ZINC_DFLASH", "dflash")):
        if isinstance(recorded.get(name), dict):
            return method
    return "nextn"


def zinc_environment(mode, drafts, switches, paired=False):
    """Both modes differ in ZINC_MTP alone. A drafter installed beside a managed
    model stays out unless the run names it, so the report lists what drafted.
    ZINC picks the K/V format itself, except beside llama, which has F32."""
    cache = {"ZINC_KV_CACHE": "f32", "ZINC_KV_F16": "0", "ZINC_KV_Q8": "0"} if paired else {}
    environment = {**cache, "ZINC_MTP_SIDECAR": "off", "ZINC_DFLASH": "off", **switches,
                   "ZINC_MTP": "1" if mode == "on" else "0", "ZINC_PROMPT_CACHE": "0"}
    if drafts:
        environment["ZINC_MTP_DRAFTS"] = str(drafts)
    return environment


def treatments(engines, modes, round_index):
    """The servers of one round; every other round takes them in reverse."""
    order = [(engine, mode) for mode in ("off", "on") for engine in ("zinc", "llama") if engine in engines and mode in modes]
    return order[::-1] if round_index % 2 else order


def kv_format(startup, model, switches, context, paired=False):
    """The K/V format ZINC logs, which must be the one the run asks for, if any.
    Inkling's engine logs none, and neither do Muse's ordinary engine and, up to
    0.6.0, its packed one. Theirs is fixed, but Muse's ordinary engine takes 8-bit
    blocks for a long context on a small card."""
    packed = "packed 4-bit weights" in startup
    if switches.get("ZINC_GLIMMER_PACKED") == "1" and not packed:
        raise ValueError("ZINC did not use the packed engine")
    logged = re.search(r"KV cache: [^\n]*?\b(f32|f16|q8)\b", startup)
    if not logged and model == "inkling-2-mini-q4-0":
        return "f16"
    wanted = "f32" if paired else switches.get("ZINC_KV_CACHE")
    if not logged and model == "muse-glimmer-30b-q4k-m" and (packed or wanted or context <= 32768):
        return "f16" if packed else wanted or "f32"
    if not logged or wanted and wanted != logged[1]:
        raise ValueError(f"ZINC did not confirm {wanted.upper() if wanted else 'its'} KV storage")
    return logged[1]


def gpu_name(startup):
    """The card that the server says it runs on, or None."""
    match = re.search(r"ZINC ROCm backend \S+ (.+?) \(\d+ CUs\)|\bGPU: (.+?)\s*$", startup, re.M)
    return match and (match[1] or match[2])


def rocm_system(maps):
    """Kernel and ROCm release, the latter beside the HIP runtime that a server's
    /proc/PID/maps names: a node can have several releases installed."""
    runtime = re.search(r"\s(/\S*/libamdhip64\.so\S*)", maps.read_text())
    for folder in Path(runtime[1]).parents if runtime else ():
        with contextlib.suppress(OSError):
            release = (folder / ".info/version").read_text().strip().split("-")[0]
            return "Linux " + ".".join(platform.release().split(".")[:2]) + " · ROCm " + release
    return None


def measure(engine, mode, child, port, log, scenario, directory, number, require_full_budget=True, completion_mode="chat"):
    if completion_mode not in ("chat", "raw"):
        raise ValueError("unknown completion measurement mode")
    offset = log.stat().st_size
    started = time.monotonic()
    endpoint = "/v1/completions" if completion_mode == "raw" else "/v1/chat/completions"
    with gpu.request(port, endpoint, scenario["body"], timeout=600) as response:
        body = json.load(response)
    latency = (time.monotonic() - started) * 1000
    if body.get("error"):
        raise ValueError("engine returned an API error")
    choice = body.get("choices", [{}])[0]
    content = (choice.get("text") if completion_mode == "raw" else choice.get("message", {}).get("content")) or ""
    if not content or "\ufffd" in content:
        raise ValueError("empty or corrupted generated content")
    body_file = directory / f"{number}.json"
    log_file = directory / f"{number}.log"
    body_file.write_text(json.dumps(body))
    deadline = time.monotonic() + 5
    while True:
        assert child.poll() is None, "server died during measurement"
        delta = log.read_bytes()[offset:].decode(errors="replace")
        if engine != "zinc" or ("Generated " in delta and (mode == "off" or "request accepted" in delta)):
            break
        if time.monotonic() > deadline:
            raise ValueError("request-specific generation/MTP telemetry was not produced")
        time.sleep(0.02)
    log_file.write_text(delta)
    parsed = run_json(["bun", str(ROOT / "tools/parse_mtp_sample.mjs"), engine, str(body_file), str(log_file)])
    active = parsed.get("speculative")
    if (mode == "on") != bool(active and active.get("drafted", 0) > 0):
        raise ValueError("requested MTP mode did not match observed drafting telemetry")
    if not parsed.get("prefillTokens") or parsed["prefillTokens"] < parsed["promptTokens"] - 1:
        raise ValueError("prompt cache reduced measured prefill work")
    complete = parsed["generatedTokens"] == scenario["max_tokens"] and choice.get("finish_reason") == "length"
    if not (0 < parsed["generatedTokens"] <= scenario["max_tokens"]) or choice.get("finish_reason") not in ("length", "stop"):
        raise ValueError("generation returned invalid token accounting or finish reason")
    if require_full_budget and not complete:
        raise ValueError("generation did not reach the common output budget")
    return {**parsed, "totalLatencyMs": latency, "totalTps": (parsed["promptTokens"] + parsed["generatedTokens"]) / (latency / 1000), "content_sha256": text_hash(content),
            "content_bytes": len(content.encode()), "finish_reason": choice.get("finish_reason"), "output_budget_complete": complete}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zinc", type=Path, required=True)
    parser.add_argument("--zinc-source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", default=REFERENCE_MODEL, help="catalog id of --model, whose bytes must match the catalog")
    parser.add_argument("--env", type=switch, action="append", default=[], metavar="ZINC_NAME=VALUE",
                        help="a ZINC switch for both modes, such as the drafter's file; repeatable, listed in the report")
    parser.add_argument("--backend", choices=("vulkan", "rocm"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--reservation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096, help="context in tokens; published rows take the model's default on the card")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--modes", nargs="+", choices=("off", "on"), default=["off", "on"], help="drafting off, on, or both")
    parser.add_argument("--drafts", type=int, help="fix the number of drafts per step (default: ZINC's own choice; 3 beside llama)")
    parser.add_argument("--engines", nargs="+", choices=("zinc", "llama"), default=["zinc"], help="llama is internal and needs the three options below")
    parser.add_argument("--llama-server", type=Path)
    parser.add_argument("--llama-source", type=Path)
    parser.add_argument("--llama-device")
    parser.add_argument("--record-output-drift", action="store_true", help="retain mode differences as failed controls; repeats must still be deterministic")
    parser.add_argument("--scenarios", nargs="+", choices=("core", "context-medium", "context-long", "decode-extended"))
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("run this GPU harness on the remote Linux worker")
    paired = "llama" in args.engines
    if paired:
        if "zinc" not in args.engines or args.model_id != REFERENCE_MODEL or not (args.llama_server and args.llama_source and args.llama_device):
            parser.error(f"--engines zinc llama measures {REFERENCE_MODEL} and needs --llama-server, --llama-source and --llama-device")
        args.drafts = args.drafts or 3
    if min(args.context, args.rounds, args.runs, args.warmup) < 1 or args.drafts is not None and not 1 <= args.drafts <= 16:
        parser.error("context, rounds, runs, warmup and drafts must be positive; drafts <= 16")
    for name in ("zinc", "zinc_source", "model", "output") + (("llama_server", "llama_source") if paired else ()):
        setattr(args, name, getattr(args, name).resolve())
    switches = dict(args.env)
    install_signal_handlers()
    signal.signal(signal.SIGHUP, interrupted)
    report = {"schema_version": "zinc-matched-mtp-v1", "backend": args.backend,
              "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "passed": False, "protocol_passed": False, "release_qualification": False, "samples": [], "output_drift": [],
              "settings": {"context": args.context, "slots": 1, "kv_cache": None, "drafts": args.drafts,
                           "runs": args.runs, "warmup": args.warmup, "rounds": args.rounds,
                           "temperature": 0, "top_p": 1, "seed": 0, "prompt_cache": False,
                           "engines": [engine for engine in ("zinc", "llama") if engine in args.engines],
                           "modes": [mode for mode in ("off", "on") if mode in args.modes]}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        write_json(args.output, report)
    save()
    try:
        env = gpu.packaged_environment()
        if paired:
            pin = json.loads((ROOT / "config/benchmark-reference.json").read_text())["commit"]
            source_pin = subprocess.check_output(["git", "-C", str(args.llama_source), "rev-parse", "HEAD"], text=True).strip()
            assert source_pin == pin, "reference source is not the pinned latest revision"
            assert not subprocess.check_output(["git", "-C", str(args.llama_source), "status", "--porcelain", "--untracked-files=no"], text=True).strip(), "reference source is modified"
            reference = gpu.reference_artifacts(args.llama_server.parent)
            ref_env = gpu.reference_environment(args.llama_server.parent, env)
            version = subprocess.check_output([str(args.llama_server), "--version"], env=ref_env, stderr=subprocess.STDOUT, text=True)
            assert pin[:7] in version, "reference executable version differs from its checkout"
            report["reference"] = {"commit": pin, "version": version.strip(), **reference}
        assert subprocess.run(["git", "-C", str(args.zinc_source), "diff", "--quiet", "HEAD", "--", "src", "build.zig", "build.zig.zon"]).returncode == 0, "ZINC build source is modified"
        report["zinc"] = {"commit": subprocess.check_output(["git", "-C", str(args.zinc_source), "rev-parse", "HEAD"], text=True).strip(), "sha256": sha256(args.zinc)}
        campaign = run_json(["bun", str(ROOT / "tools/mtp_workloads.mjs"), args.model_id])
        report["model"] = model_pin = campaign["model"]
        assert args.model.stat().st_size == model_pin["size_bytes"] and sha256(args.model) == model_pin["sha256"], "model pin differs"
        report["switches"] = recorded_switches(switches)
        report["drafting"] = drafting_method(report["switches"])
        report["harness_sha256"] = {name: sha256(ROOT / name) for name in HARNESS}
        scenarios = campaign["workloads"]
        if args.scenarios:
            scenarios = [scenario for scenario in scenarios if scenario["id"] in args.scenarios]
        report["scenarios"] = [{key: value for key, value in scenario.items() if key != "body"} | {"request_sha256": text_hash(json.dumps(scenario["body"], sort_keys=True))} for scenario in scenarios]
        save()
        identities = {}
        mode_identities = {}
        prompt_counts = {}
        args.reservation.parent.mkdir(parents=True, exist_ok=True)
        with worker_reservation(args.reservation):
            idle()
            work = Path(tempfile.mkdtemp(prefix="matched-mtp-work-", dir=args.output.parent))
            number = 0
            for round_index in range(args.rounds):
                for engine, mode in treatments(args.engines, args.modes, round_index):
                    idle()
                    port = gpu.free_port()
                    active_env = dict(env if engine == "zinc" else ref_env)
                    active_env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
                    if args.backend == "rocm":
                        active_env["ROCR_VISIBLE_DEVICES"] = str(args.device)
                    else:
                        active_env["RADV_PERFTEST"] = "coop_matrix"
                    if engine == "zinc":
                        active_env.update(zinc_environment(mode, args.drafts, switches, paired))
                        command = [str(args.zinc), "-m", str(args.model), "--context", str(args.context), "--parallel", "1", "-d", "0" if args.backend == "rocm" else str(args.device), "--port", str(port)]
                    else:
                        command = [str(args.llama_server), "-m", str(args.model), "--host", "127.0.0.1", "--port", str(port), "--device", args.llama_device, "-ngl", "999", "--ctx-size", str(args.context), "--parallel", "1", "-ctk", "f32", "-ctv", "f32", "-ctkd", "f32", "-ctvd", "f32", "--spec-draft-sampling", "greedy", "-b", "4096", "-ub", "1024", "--flash-attn", "on", "-lv", "4", "--no-cache-prompt", "-t", "4", "-tb", "4", "--spec-type", "draft-mtp" if mode == "on" else "none", "--spec-draft-n-max", str(args.drafts), "--spec-draft-p-min", "0"]
                    log = work / f"{round_index}-{engine}-{mode}.log"
                    print(f"Round {round_index + 1}/{args.rounds}: {engine} drafting {mode}", flush=True)
                    with gpu.process(command, log, args.zinc_source, active_env) as child:
                        gpu.ready(child, port)
                        if engine == "zinc":
                            startup = log.read_text(encoding="utf-8", errors="replace")
                            report["settings"]["kv_cache"] = kv_format(startup, args.model_id, switches, args.context, paired)
                            report["hardware"] = {"gpu": gpu_name(startup),
                                                  "os": rocm_system(Path(f"/proc/{child.pid}/maps")) if args.backend == "rocm" else None}
                        for scenario in scenarios:
                            for iteration in range(args.warmup + args.runs):
                                number += 1
                                # A shorter reply is a result too. Only two engines need equal budgets.
                                sample = measure(engine, mode, child, port, log, scenario, work, number, require_full_budget=paired, completion_mode=scenario["prompt_mode"])
                                identity = (engine, scenario["id"], mode)
                                previous = identities.setdefault(identity, sample["content_sha256"])
                                if previous != sample["content_sha256"]:
                                    raise ValueError(f"{engine} output differs between repeated requests: {scenario['id']} MTP {mode}")
                                mode_identity = (engine, scenario["id"])
                                prior_mode, prior_hash = mode_identities.setdefault(mode_identity, (mode, sample["content_sha256"]))
                                if prior_mode != mode and prior_hash != sample["content_sha256"]:
                                    if not args.record_output_drift:
                                        raise ValueError(f"{engine} output differs between MTP modes: {scenario['id']}")
                                    drift = {"engine": engine, "scenario": scenario["id"], "off_sha256": prior_hash if prior_mode == "off" else sample["content_sha256"], "on_sha256": sample["content_sha256"] if mode == "on" else prior_hash}
                                    if drift not in report["output_drift"]:
                                        report["output_drift"].append(drift)
                                counts = prompt_counts.setdefault(scenario["id"], [])
                                counts.append(sample["promptTokens"])
                                if max(counts) - min(counts) > 1:
                                    raise ValueError("engines did not process matching prompt token counts")
                                report["samples"].append({"engine": engine, "mtp": mode, "round": round_index + 1, "scenario": scenario["id"], "warmup": iteration < args.warmup, **sample})
                                save()
                        if engine == "zinc" and mode == "on" and report["drafting"] == "dflash" and "Block drafter loaded" not in log.read_text(encoding="utf-8", errors="replace"):
                            raise ValueError("ZINC did not load the block drafter")
                    idle()
            if paired:
                assert gpu.reference_artifacts(args.llama_server.parent) == reference, "reference libraries changed during benchmark"
            assert sha256(args.zinc) == report["zinc"]["sha256"], "ZINC binary changed during benchmark"
            report.update(protocol_passed=True, passed=not report["output_drift"], cleanup="no GPU process remains")
    except BaseException as error:
        report["error"] = str(error) if isinstance(error, (ValueError, AssertionError)) else type(error).__name__
        raise
    finally:
        report["completed_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        save()


if __name__ == "__main__":
    main()
