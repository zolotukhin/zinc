"""Tests for tools/teacher_force.py: file layout, the reference request and the comparison."""

import base64
import contextlib
import http.server
import io
import json
import re
import shutil
import struct
import tempfile
import threading
import unittest
from pathlib import Path

import teacher_force as tf


class FakeLlamaServer(http.server.BaseHTTPRequestHandler):
    """Answers /apply-template, /tokenize, /completion and /props like llama-server."""

    requests = []

    def do_GET(self):
        self.answer({"media_marker": "<mark>"} if self.path == "/props" else None)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLlamaServer.requests.append((self.path, body))
        reply = None
        if self.path == "/apply-template":
            content = body["messages"][-1]["content"]
            if not isinstance(content, str):
                content = "".join(part.get("text", "<__media_ab12__>") for part in content)
            reply = {"prompt": "<user>" + content + "</user>"}
        elif self.path == "/tokenize":
            reply = {"tokens": [1] * body["add_special"] + [ord(c) for c in body["content"]]}
        elif self.path == "/completion":
            pieces = [("Hi", 72, 0.25), (" there", 73, 0.5), ("!", 74, 2.0)]
            probs = [
                {"id": t, "token": p, "bytes": list(p.encode()), "logprob": -nll, "top_logprobs": []}
                for p, t, nll in pieces
            ]
            reply = {"content": "Hi there!", "tokens": [t for _, t, _ in pieces], "completion_probabilities": probs, "stop_type": "eos"}
            if isinstance(body["prompt"], dict):
                reply["tokens_evaluated"] = 500
        self.answer(reply)

    def answer(self, reply):
        if reply is None:
            self.send_error(404)
            return
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def zinc_lines(rows):
    out = "# " + " ".join(tf.ZINC_COLUMNS) + "\n"
    for i, (token, nll, rank, top, top_lp, engine_top, gap) in enumerate(rows):
        out += f"{i} {token} {nll:.6f} {rank} {top} {top_lp:.6f} {engine_top} {gap:.6f}\n"
    return out


def reference_lines(rows):
    return "".join(
        json.dumps({"index": i, "token": t, "nll": nll, "bytes": list(p.encode()), "piece": p}) + "\n"
        for i, (t, nll, p) in enumerate(rows)
    )


def run_quietly(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = tf.main(argv)
    return code, out.getvalue(), err.getvalue()


class TeacherForceTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir)

    def write(self, name, text):
        path = self.dir / name
        path.write_text(text)
        return str(path)

    def test_tf_file_matches_the_layout_zinc_reads(self):
        path = self.dir / "tf.bin"
        tf.write_tf_file(path, [1, 2], [300000, 4])
        data = path.read_bytes()
        self.assertEqual(data[:8], b"ZINC-TF1")
        self.assertEqual(struct.unpack("<II", data[8:16]), (2, 2))
        self.assertEqual(struct.unpack("<4I", data[16:]), (1, 2, 300000, 4))
        self.assertEqual(tf.read_tf_file(path), ([1, 2], [300000, 4]))
        path.write_bytes(data[:-1])
        with self.assertRaises(tf.ToolError):
            tf.read_tf_file(path)
        with self.assertRaises(tf.ToolError):
            tf.write_tf_file(path, [1], [])

    def test_the_zig_scorer_uses_the_same_magic_and_columns(self):
        source = (Path(__file__).parent.parent / "src" / "compute" / "teacher_force.zig").read_text()
        self.assertEqual(re.search(r'pub const magic = "([^"]+)";', source).group(1).encode(), tf.MAGIC)
        header = re.search(r'pub const header_line = "# ([^"]+)\\n";', source).group(1)
        self.assertEqual(tuple(header.split()), tf.ZINC_COLUMNS)
        self.assertEqual(float(re.search(r"tie_tolerance: f32 = ([0-9.e+-]+);", source).group(1)), tf.TIE_TOLERANCE)

    def reference(self, *options):
        """Ask a fake server for the reply to the prompt "ab"."""
        server = http.server.HTTPServer(("127.0.0.1", 0), FakeLlamaServer)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            FakeLlamaServer.requests = []
            url = f"http://127.0.0.1:{server.server_address[1]}"
            return run_quietly(["reference", "--server", url, "--prompt-file", self.write("prompt.txt", "ab"), *options, "--max-tokens", "3", "--out", str(self.dir / "out")])
        finally:
            server.shutdown()
            server.server_close()

    def test_reference_sends_the_server_its_own_ids_and_writes_both_files(self):
        code, out, _ = self.reference("--chat", "--template-kwargs", '{"enable_thinking": false}')
        self.assertEqual(code, 0)
        paths = [p for p, _ in FakeLlamaServer.requests]
        self.assertEqual(paths, ["/apply-template", "/tokenize", "/completion"])
        self.assertEqual(FakeLlamaServer.requests[0][1]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertTrue(FakeLlamaServer.requests[1][1]["add_special"])
        ids = [1] + [ord(c) for c in "<user>ab</user>"]
        completion = FakeLlamaServer.requests[2][1]
        self.assertEqual(completion["prompt"], ids)
        self.assertEqual((completion["temperature"], completion["top_k"], completion["n_probs"]), (0, 1, 1))
        self.assertEqual(tf.read_tf_file(self.dir / "out" / "tf.bin"), (ids, [72, 73, 74]))
        rows = tf.read_reference(self.dir / "out" / "reference.jsonl")
        self.assertEqual([(r["token"], r["nll"], r["piece"]) for r in rows], [(72, 0.25, "Hi"), (73, 0.5, " there"), (74, 2.0, "!")])
        meta = json.loads((self.dir / "out" / "reference.json").read_text())
        self.assertEqual(meta["context_needed"], len(ids) + 2)
        self.assertIn(f"-c {len(ids) + 2}", out)

    def test_reference_puts_the_models_token_where_the_server_has_a_picture(self):
        pictures = [self.write("a.png", "one"), self.write("b.png", "two")]
        code, out, _ = self.reference("--chat", "--picture", pictures[0], "--picture", pictures[1], "--picture-token", "#")
        self.assertEqual(code, 0)
        prompt = {"prompt_string": "<user><mark><mark>ab</user>", "multimodal_data": [base64.b64encode(p).decode() for p in (b"one", b"two")]}
        self.assertEqual(FakeLlamaServer.requests[-1][1]["prompt"], prompt)
        ids = [1] + [ord(c) for c in "<user>##ab</user>"]
        self.assertEqual(tf.read_tf_file(self.dir / "out" / "tf.bin"), (ids, [72, 73, 74]))
        self.assertIn("-c 502", out)
        self.assertEqual(self.reference("--picture", pictures[0])[0], 2)

    def test_compare_reports_agreement_and_passes_a_consistent_run(self):
        ref = self.write("ref.jsonl", reference_lines([(5, 0.1, "Pa"), (6, 0.2, "ris"), (7, 0.3, "."), (8, 0.4, " It")]))
        zinc = self.write(
            "z.scores",
            zinc_lines([(5, 0.12, 0, 5, -0.12, 5, 0), (6, 0.25, 0, 6, -0.25, 6, 0), (7, 0.9, 1, 9, -0.85, 9, 0), (8, 0.4, 0, 8, -0.4, 8, 0)]),
        )
        summary = self.dir / "s.json"
        code, out, err = run_quietly(["compare", "--zinc", zinc, "--reference", ref, "--watch", "Paris", "--json", str(summary)])
        self.assertEqual(code, 0, out + err)
        s = json.loads(summary.read_text())
        self.assertEqual(s["whole"]["zinc_top_is_forced"], 3)
        self.assertAlmostEqual(s["nll_excess"], (0.12 + 0.25 + 0.9 + 0.4 - 1.0) / 4, places=6)
        self.assertEqual(s["parted"]["first"], [2])
        self.assertEqual(s["parted"]["by_gap"]["<0.1"], 1)
        self.assertEqual(s["watch"]["Paris"][0]["tokens"], [0, 1])
        self.assertEqual(len(s["quarters"]), 4)
        self.assertEqual(s["engine"], {"differs": 0, "max_gap": 0.0})

    def test_compare_fails_when_zinc_samples_from_other_logits(self):
        zinc = self.write("z.scores", zinc_lines([(5, 0.1, 0, 5, -0.1, 5, 0), (6, 0.2, 0, 6, -0.2, 3, 0.5)]))
        code, _, err = run_quietly(["compare", "--zinc", zinc])
        self.assertEqual(code, 1)
        self.assertIn("not the ones ZINC samples from", err)
        # A NaN row fails even though no gap shows it.
        nan_rows = zinc_lines([(5, 0.1, 0, 5, -0.1, 5, 0)]).replace("0.100000 0 5 -0.100000", "nan 0 5 nan")
        code, _, err = run_quietly(["compare", "--zinc", self.write("z3.scores", nan_rows)])
        self.assertEqual(code, 1)
        self.assertIn("not finite", err)
        # A near tie is not a fault.
        zinc = self.write("z2.scores", zinc_lines([(5, 0.1, 0, 5, -0.1, 4, 0.0004)]))
        self.assertEqual(run_quietly(["compare", "--zinc", zinc])[0], 0)

    def test_compare_refuses_different_replies_and_flags_an_nll_excess(self):
        ref = self.write("ref.jsonl", reference_lines([(5, 0.1, "a"), (6, 0.2, "b")]))
        zinc = self.write("z.scores", zinc_lines([(5, 0.1, 0, 5, -0.1, 5, 0), (7, 0.2, 0, 7, -0.2, 7, 0)]))
        code, _, err = run_quietly(["compare", "--zinc", zinc, "--reference", ref])
        self.assertEqual(code, 2)
        self.assertIn("token 1 differs", err)
        zinc = self.write("z2.scores", zinc_lines([(5, 0.6, 0, 5, -0.6, 5, 0), (6, 0.7, 0, 6, -0.7, 6, 0)]))
        self.assertEqual(run_quietly(["compare", "--zinc", zinc, "--reference", ref])[0], 0)
        code, _, err = run_quietly(["compare", "--zinc", zinc, "--reference", ref, "--max-nll-excess", "0.25"])
        self.assertEqual(code, 1)
        self.assertIn("above llama.cpp's", err)

    def test_token_spans_follow_bytes_across_token_boundaries(self):
        rows = [{"bytes": list(b"ZEP")}, {"bytes": list(b"HYR-4")}, {"bytes": list(b"628 ")}, {"bytes": list(b"ZEPHYR-4628")}]
        self.assertEqual(tf.token_spans(rows, "ZEPHYR-4628"), [[0, 1, 2], [3]])
        self.assertEqual(tf.token_spans(rows, "nothing"), [])


if __name__ == "__main__":
    unittest.main()
