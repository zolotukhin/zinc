#!/usr/bin/env python3
"""Teacher-forced numerics check of ZINC against a llama.cpp server.

When ZINC's greedy reply departs from llama.cpp's, this tells drift from a
fault. ZINC is fed llama.cpp's own reply, token by token, and scores it.

1. `reference` asks a running llama-server for a greedy reply and its
   log-probabilities. It writes `tf.bin` (the prompt's and the reply's token
   ids, as ZINC_TF_SCORE reads them) and `reference.jsonl`. The prompt is
   tokenized once, by the server, and both engines use those ids. `--picture`
   puts a picture in front of the text; ZINC needs the same files, in the same
   order, in ZINC_TF_PICTURES.
2. Score the reply with ZINC on the same GGUF. This runs on a native build
   (ROCm or CUDA):

       ZINC_TF_SCORE=out/tf.bin zinc -m model.gguf [-c N]

   ZINC writes `out/tf.bin.scores`.
3. `compare` lines the two up: mean NLL per reply quarter, how often ZINC's
   top token is llama.cpp's, the largest gaps, and where they part. It also
   checks every scored row against the token ZINC's own argmax picked there:
   only near ties may differ, or the scores do not describe what ZINC samples.

A faithful engine shows about llama.cpp's NLL, a flat gap across the reply
and top-token differences only where the top two tokens are close. A fault
shows a gap that grows, or confident disagreements.

The tool starts no server and loads no model: run llama-server and ZINC
yourself, one at a time, on the GPU node.
"""

import argparse
import base64
import json
import math
import re
import struct
import sys
import urllib.request
from pathlib import Path

MAGIC = b"ZINC-TF1"
ZINC_COLUMNS = ("index", "token", "nll", "rank", "top", "top_logprob", "engine_top", "engine_gap")
TIE_TOLERANCE = 1e-3


class ToolError(Exception):
    """A problem with the inputs, reported without a traceback."""


def post(server, path, body, timeout):
    request = urllib.request.Request(
        server.rstrip("/") + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def write_tf_file(path, prompt, reply):
    """The ZINC_TF_SCORE layout: magic, u32 counts, then u32 ids (little endian)."""
    if not prompt or not reply:
        raise ToolError("both the prompt and the reply need at least one token")
    with open(path, "wb") as out:
        out.write(MAGIC + struct.pack("<II", len(prompt), len(reply)))
        out.write(struct.pack(f"<{len(prompt) + len(reply)}I", *prompt, *reply))


def read_tf_file(path):
    data = Path(path).read_bytes()
    if len(data) < 16 or data[:8] != MAGIC:
        raise ToolError(f"{path} is not a ZINC_TF_SCORE file")
    n_prompt, n_reply = struct.unpack("<II", data[8:16])
    if len(data) != 16 + 4 * (n_prompt + n_reply):
        raise ToolError(f"{path} does not hold the {n_prompt} + {n_reply} ids its header announces")
    ids = struct.unpack(f"<{n_prompt + n_reply}I", data[16:])
    return list(ids[:n_prompt]), list(ids[n_prompt:])


def tokenize(args, text, first=True):
    # The ids /completion would build from this text (with BOS where the model
    # adds one).
    return post(args.server, "/tokenize", {"content": text, "add_special": first, "parse_special": True}, args.timeout)["tokens"]


def reference(args):
    text = Path(args.prompt_file).read_text()
    pictures = [base64.b64encode(Path(name).read_bytes()).decode() for name in args.picture]
    if pictures and not args.chat:
        raise ToolError("--picture needs --chat")
    if args.chat:
        content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + p}} for p in pictures]
        body = {"messages": [{"role": "user", "content": content + [{"type": "text", "text": text}] if pictures else text}]}
        if args.system is not None:
            body["messages"].insert(0, {"role": "system", "content": args.system})
        if args.template_kwargs:
            body["chat_template_kwargs"] = json.loads(args.template_kwargs)
        text = post(args.server, "/apply-template", body, args.timeout)["prompt"]
    if pictures:
        # A chat has marks of its own for its pictures. /completion wants the server's,
        # and ZINC's file the model's token.
        with urllib.request.urlopen(args.server.rstrip("/") + "/props", timeout=args.timeout) as response:
            mark = json.load(response)["media_marker"]
        parts = re.split(re.escape(mark) + "|<__media_[^<>]*__>", text)
        text = mark.join(parts)
        if len(parts) != len(pictures) + 1:
            raise ToolError(f"the chat prompt has {len(parts) - 1} places for {len(pictures)} pictures")
        prompt = tokenize(args, parts[0])
        for part in parts[1:]:
            prompt += tokenize(args, args.picture_token, False) + (tokenize(args, part, False) if part else [])
    else:
        prompt = tokenize(args, text)
    result = post(
        args.server,
        "/completion",
        {
            # Ids, so that neither engine tokenizes on its own.
            "prompt": {"prompt_string": text, "multimodal_data": pictures} if pictures else prompt,
            "n_predict": args.max_tokens,
            "temperature": 0,
            "top_k": 1,
            "n_probs": 1,
            "cache_prompt": False,
            "return_tokens": True,
        },
        args.timeout,
    )
    probs = result.get("completion_probabilities") or []
    reply = [p["id"] for p in probs]
    tokens = result.get("tokens")
    if tokens is not None and list(tokens) != reply:
        raise ToolError("the server's tokens and log-probabilities disagree")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_tf_file(out / "tf.bin", prompt, reply)
    with open(out / "reference.jsonl", "w") as f:
        for i, p in enumerate(probs):
            row = {"index": i, "token": p["id"], "nll": -p["logprob"], "bytes": p.get("bytes"), "piece": p.get("token")}
            f.write(json.dumps(row) + "\n")
    meta = {
        "prompt_tokens": len(prompt),
        "reply_tokens": len(reply),
        "stop_type": result.get("stop_type"),
        # A picture has one token in the file, and many in both engines.
        "context_needed": max(len(prompt), result.get("tokens_evaluated") or 0) + len(reply) - 1,
    }
    (out / "reference.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"prompt {len(prompt)} tokens, reply {len(reply)} tokens (stop: {meta['stop_type']}); "
        f"ZINC needs -c {meta['context_needed']} or more"
    )
    print(f"wrote {out / 'tf.bin'} and {out / 'reference.jsonl'}")


def read_zinc(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != len(ZINC_COLUMNS):
            raise ToolError(f"{path}: expected {len(ZINC_COLUMNS)} columns, got {line!r}")
        row = dict(zip(ZINC_COLUMNS, fields))
        for key in ("index", "token", "rank", "top", "engine_top"):
            row[key] = int(row[key])
        for key in ("nll", "top_logprob", "engine_gap"):
            row[key] = float(row[key])
        rows.append(row)
    if [r["index"] for r in rows] != list(range(len(rows))):
        raise ToolError(f"{path}: the rows are not numbered 0, 1, 2, ...")
    return rows


def read_reference(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if [r["index"] for r in rows] != list(range(len(rows))):
        raise ToolError(f"{path}: the rows are not numbered 0, 1, 2, ...")
    return rows


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def span_stats(zinc, ref, lo, hi, cap):
    z = [zinc[i]["nll"] for i in range(lo, hi)]
    out = {
        "tokens": hi - lo,
        "zinc_nll": mean(z),
        "zinc_nll_capped": mean([min(x, cap) for x in z]),
        "zinc_top_is_forced": sum(zinc[i]["rank"] == 0 for i in range(lo, hi)),
    }
    if ref is not None:
        r = [ref[i]["nll"] for i in range(lo, hi)]
        out["reference_nll"] = mean(r)
        out["reference_nll_capped"] = mean([min(x, cap) for x in r])
    return out


def token_spans(ref, needle):
    """Reply token ranges whose bytes write `needle`."""
    data, bounds = b"", []
    for row in ref:
        start = len(data)
        piece = row.get("bytes")
        data += bytes(piece) if piece is not None else (row.get("piece") or "").encode()
        bounds.append((start, len(data)))
    want = needle.encode()
    spans, at = [], data.find(want)
    while at >= 0:
        end = at + len(want)
        spans.append([i for i, (lo, hi) in enumerate(bounds) if lo < end and hi > at])
        at = data.find(want, end)
    return spans


def compare(args):
    zinc = read_zinc(args.zinc)
    ref = read_reference(args.reference) if args.reference else None
    failures = []
    if ref is not None:
        if len(ref) != len(zinc):
            failures.append(f"ZINC scored {len(zinc)} tokens, the reference has {len(ref)}")
        n = min(len(ref), len(zinc))
        mismatch = next((i for i in range(n) if ref[i]["token"] != zinc[i]["token"]), None)
        if mismatch is not None:
            raise ToolError(f"token {mismatch} differs: the files do not score the same reply")
    n = len(zinc) if ref is None else min(len(ref), len(zinc))
    if n == 0:
        raise ToolError("no scored tokens")
    summary = {"tokens": n, "whole": span_stats(zinc, ref, 0, n, args.cap), "quarters": []}
    q = n // 4
    if q:
        for j in range(4):
            hi = (j + 1) * q if j < 3 else n
            summary["quarters"].append(span_stats(zinc, ref, j * q, hi, args.cap))

    def show(name, s):
        line = f"{name:>14}: ZINC NLL {s['zinc_nll']:.4f} (capped {s['zinc_nll_capped']:.4f})"
        if "reference_nll" in s:
            line += f" | llama.cpp {s['reference_nll']:.4f} (capped {s['reference_nll_capped']:.4f})"
        top = s["zinc_top_is_forced"]
        line += f" | ZINC's top token is the forced one {top}/{s['tokens']} ({100 * top / s['tokens']:.1f}%)"
        print(line)

    print(f"{n} reply tokens; NLL in nats, capped at {args.cap:g}")
    show("whole reply", summary["whole"])
    for j, s in enumerate(summary["quarters"]):
        show(f"quarter {j + 1}", s)

    # Where ZINC's top token is not the forced one: how far below its top the
    # forced token sat, in log-probability. Small gaps are near ties.
    parted = [i for i in range(n) if zinc[i]["rank"] != 0]
    gaps = [zinc[i]["nll"] + zinc[i]["top_logprob"] for i in parted]
    buckets = [(0.1, 0), (0.5, 0), (1.0, 0), (math.inf, 0)]
    for g in gaps:
        k = next(k for k, (edge, _) in enumerate(buckets) if g < edge)
        buckets[k] = (buckets[k][0], buckets[k][1] + 1)
    summary["parted"] = {"count": len(parted), "first": parted[:10], "by_gap": {f"<{e:g}": c for e, c in buckets}}
    print(
        f"ZINC's top token differs at {len(parted)} tokens; by log-probability gap to its top: "
        + ", ".join(f"<{e:g}: {c}" for e, c in buckets)
    )
    for i in parted[:5]:
        line = f"  token {i}: ZINC NLL {zinc[i]['nll']:.3f}, its top token {zinc[i]['top']} at {-zinc[i]['top_logprob']:.3f}"
        if ref is not None:
            line += f"; llama.cpp NLL {ref[i]['nll']:.3f} {ref[i].get('piece')!r}"
        print(line)

    if ref is not None:
        worst = sorted(range(n), key=lambda i: zinc[i]["nll"] - ref[i]["nll"], reverse=True)[:8]
        print("largest ZINC - llama.cpp NLL gaps:")
        for i in worst:
            print(f"  token {i} {ref[i].get('piece')!r}: ZINC {zinc[i]['nll']:.3f}, llama.cpp {ref[i]['nll']:.3f}")
        summary["watch"] = {}
        for needle in args.watch:
            summary["watch"][needle] = []
            spans = token_spans(ref[:n], needle)
            if not spans:
                print(f"  {needle!r} is not in the reply")
            for idx in spans:
                z = [zinc[i]["nll"] for i in idx]
                r = [ref[i]["nll"] for i in idx]
                tops = sum(zinc[i]["rank"] == 0 for i in idx)
                summary["watch"][needle].append({"tokens": idx, "zinc_nll": z, "reference_nll": r, "zinc_top_is_forced": tops})
                print(
                    f"  {needle!r} at reply token {idx[0]}: ZINC NLL [{' '.join(f'{x:.3f}' for x in z)}] "
                    f"llama.cpp [{' '.join(f'{x:.3f}' for x in r)}], ZINC's top is the forced token {tops}/{len(idx)}"
                )
        excess = summary["whole"]["zinc_nll"] - summary["whole"]["reference_nll"]
        summary["nll_excess"] = excess
        if args.max_nll_excess is not None and excess > args.max_nll_excess:
            failures.append(f"ZINC's mean NLL is {excess:.4f} nats above llama.cpp's (limit {args.max_nll_excess:g})")

    # A NaN or infinity in a row makes its scores meaningless and hides from
    # every comparison below.
    broken = [i for i in range(n) if not all(math.isfinite(zinc[i][k]) for k in ("nll", "top_logprob", "engine_gap"))]
    summary["nonfinite"] = len(broken)
    if broken:
        failures.append(f"ZINC's scores are not finite at {len(broken)} tokens (first: {broken[0]})")

    # Self-consistency: the scored row against ZINC's own argmax.
    differs = [i for i in range(n) if zinc[i]["engine_gap"] > 0]
    worst_gap = max((zinc[i]["engine_gap"] for i in range(n)), default=0.0)
    summary["engine"] = {"differs": len(differs), "max_gap": worst_gap}
    print(f"ZINC's own argmax differs from the scored top token at {len(differs)} tokens (largest logit gap {worst_gap:.6f})")
    if worst_gap > args.tie_tolerance:
        failures.append(
            f"ZINC's argmax picked a token {worst_gap:.6f} logits below the scored top token (tolerance "
            f"{args.tie_tolerance:g}): the scored logits are not the ones ZINC samples from"
        )
    summary["failures"] = failures
    if args.json:
        Path(args.json).write_text(json.dumps(summary, indent=2) + "\n")
    for failure in failures:
        print(f"FAIL: {failure}", file=sys.stderr)
    return 1 if failures else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    ref = sub.add_parser("reference", help="get a greedy reply and its log-probabilities from llama-server")
    ref.add_argument("--server", required=True, help="the llama-server base URL, such as http://127.0.0.1:8080")
    ref.add_argument("--prompt-file", required=True, help="the prompt text, sent as is unless --chat")
    ref.add_argument("--chat", action="store_true", help="wrap the text as one user message in the server's chat template")
    ref.add_argument("--system", help="a system message, with --chat")
    ref.add_argument("--template-kwargs", help='chat template arguments as JSON, such as \'{"enable_thinking": false}\'')
    ref.add_argument("--picture", action="append", default=[], help="a picture's file, in front of the text, with --chat")
    ref.add_argument("--picture-token", default="<|image_pad|>", help="the model's own token for a picture (Qwen's by default)")
    ref.add_argument("--max-tokens", type=int, default=512)
    ref.add_argument("--timeout", type=float, default=7200)
    ref.add_argument("--out", required=True, help="the directory for tf.bin and reference.jsonl")
    comp = sub.add_parser("compare", help="line ZINC's scores up with the reference")
    comp.add_argument("--zinc", required=True, help="ZINC's scores (ZINC_TF_OUT, by default tf.bin.scores)")
    comp.add_argument("--reference", help="reference.jsonl; without it, only ZINC's own numbers and self-check")
    comp.add_argument("--watch", action="append", default=[], help="text in the reply to report token by token")
    comp.add_argument("--cap", type=float, default=10.0, help="cap each NLL at this many nats in the capped means")
    comp.add_argument("--tie-tolerance", type=float, default=TIE_TOLERANCE)
    comp.add_argument("--max-nll-excess", type=float, help="fail if ZINC's mean NLL exceeds llama.cpp's by more")
    comp.add_argument("--json", help="also write the summary here")
    args = parser.parse_args(argv)
    try:
        if args.command == "reference":
            reference(args)
            return 0
        return compare(args)
    except ToolError as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
