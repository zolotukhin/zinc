"""CPU fixtures for the matched drafting runner, never a GPU or a model load."""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import benchmark_matched_mtp as runner

QWEN4 = "qwen4-35b-a3b-q4k-m"
STARTUP = ("info: ZINC ROCm backend — AMD Radeon AI PRO R9700 (64 CUs)\n"
           "info: KV cache: f32, 16777216 bytes per K/V attention layer, 4096 context tokens\n")


class RunnerHelpersTest(unittest.TestCase):
    def test_a_switch_is_a_zinc_variable_the_run_does_not_set_itself(self):
        self.assertEqual(runner.switch("ZINC_DFLASH=/models/dflash.gguf"), ("ZINC_DFLASH", "/models/dflash.gguf"))
        for text in ("ZINC_DFLASH", "ZINC_DFLASH=", "PATH=/tmp", "ZINC_MTP=1", "ZINC_MTP_DRAFTS=2", "ZINC_PROMPT_CACHE=1"):
            with self.subTest(text=text), self.assertRaises(argparse.ArgumentTypeError):
                runner.switch(text)

    def test_the_report_names_files_by_content_and_the_drafter_by_its_file(self):
        with tempfile.TemporaryDirectory() as folder:
            drafter = Path(folder) / "dflash.gguf"
            drafter.write_bytes(b"drafter")
            recorded = runner.recorded_switches({"ZINC_GLIMMER_PACKED": "1", "ZINC_DFLASH": str(drafter)})
            self.assertEqual(recorded, {"ZINC_GLIMMER_PACKED": "1",
                                        "ZINC_DFLASH": {"sha256": hashlib.sha256(b"drafter").hexdigest(), "size_bytes": 7}})
            self.assertEqual(runner.drafting_method(recorded), "dflash")
            self.assertEqual(runner.drafting_method(runner.recorded_switches({"ZINC_INKLING_DRAFT_MODEL": str(drafter)})), "dspark")
            self.assertEqual(runner.drafting_method({"ZINC_DFLASH": "off"}), "nextn")
            for missing in (str(Path(folder) / "missing.gguf"), "dflash.gguf"):
                with self.assertRaisesRegex(ValueError, "ZINC_DFLASH needs the absolute path"):
                    runner.recorded_switches({"ZINC_DFLASH": missing})

    def test_only_drafting_differs_between_the_modes_and_an_installed_drafter_stays_out(self):
        off, on = (runner.zinc_environment(mode, None, {"ZINC_MTP_SIDECAR": "/models/mtp.gguf"}) for mode in ("off", "on"))
        self.assertEqual({key for key in on if on[key] != off.get(key)}, {"ZINC_MTP"})
        self.assertEqual((off["ZINC_MTP"], on["ZINC_MTP"], on["ZINC_MTP_SIDECAR"], on["ZINC_DFLASH"]), ("0", "1", "/models/mtp.gguf", "off"))
        self.assertNotIn("ZINC_KV_CACHE", on)
        self.assertEqual(runner.zinc_environment("on", 3, {}, paired=True)["ZINC_KV_CACHE"], "f32")
        self.assertNotIn("ZINC_MTP_DRAFTS", on)
        self.assertEqual(runner.zinc_environment("on", 3, {})["ZINC_MTP_DRAFTS"], "3")

    def test_every_other_round_reverses_the_servers(self):
        self.assertEqual([runner.treatments(["zinc"], ["on", "off"], index) for index in (0, 1)],
                         [[("zinc", "off"), ("zinc", "on")], [("zinc", "on"), ("zinc", "off")]])
        self.assertEqual(runner.treatments(["zinc"], ["on"], 1), [("zinc", "on")])
        self.assertEqual(runner.treatments(["llama", "zinc"], ["off", "on"], 0),
                         [("zinc", "off"), ("llama", "off"), ("zinc", "on"), ("llama", "on")])

    def test_the_cache_format_is_the_logged_one_or_the_fixed_one_of_its_engine(self):
        muse, packed, q8 = "muse-glimmer-30b-q4k-m", {"ZINC_GLIMMER_PACKED": "1"}, "KV cache: q8, 1 bytes per K/V attention layer, 393216 context tokens"
        self.assertEqual(runner.kv_format(STARTUP, QWEN4, {}, 4096), "f32")
        self.assertEqual(runner.kv_format(STARTUP, QWEN4, {}, 4096, paired=True), "f32")
        self.assertEqual(runner.kv_format(q8, QWEN4, {}, 393216), "q8")
        self.assertEqual(runner.kv_format(q8, QWEN4, {"ZINC_KV_CACHE": "q8"}, 4096), "q8")
        self.assertEqual(runner.kv_format("KV cache: 64/64 layers attend, f16 (512 MB total at 4096 tokens)", QWEN4, {}, 4096), "f16")
        self.assertEqual(runner.kv_format("", "inkling-2-mini-q4-0", {}, 262144), "f16")
        self.assertEqual(runner.kv_format("", muse, {}, 2048), "f32")
        self.assertEqual(runner.kv_format("", muse, {"ZINC_KV_CACHE": "q8"}, 114688), "q8")
        line = "info(forward_glimmer): Muse Glimmer 1.5, packed 4-bit weights: 1 slot(s)\n"
        for switches in (packed, {}):
            self.assertEqual(runner.kv_format(line, muse, switches, 262144), "f16")
            self.assertEqual(runner.kv_format(line + "info(forward_glimmer): KV cache: q8, 6760 bytes a token\n", muse, switches, 524288), "q8")
        with self.assertRaisesRegex(ValueError, "packed engine"):
            runner.kv_format("this file does not fit the packed engine; using the ordinary one", muse, packed, 262144)
        for startup, model, switches, context, paired, message in (
                ("", QWEN4, {}, 4096, False, "its KV"), ("", muse, {}, 114688, False, "its KV"), (q8, QWEN4, {"ZINC_KV_CACHE": "f32"}, 4096, False, "F32"),
                (q8, QWEN4, {}, 4096, True, "F32")):
            with self.subTest(startup=startup, model=model), self.assertRaisesRegex(ValueError, "did not confirm " + message):
                runner.kv_format(startup, model, switches, context, paired)

    def test_the_card_and_the_rocm_release_come_from_the_running_server(self):
        self.assertEqual(runner.gpu_name(STARTUP), "AMD Radeon AI PRO R9700")
        self.assertEqual(runner.gpu_name("info: GPU: AMD Radeon RX 9070 XT (RADV GFX1201)\n"), "AMD Radeon RX 9070 XT (RADV GFX1201)")
        self.assertIsNone(runner.gpu_name("info: ready\n"))
        with tempfile.TemporaryDirectory() as folder:
            release = Path(folder) / "rocm-10.2.0"
            (release / ".info").mkdir(parents=True)
            (release / ".info/version").write_text("10.2.0-98\n")
            maps = Path(folder) / "maps"
            maps.write_text(f"7f00-7f01 r-xp 00000000 08:01 42  {release}/lib/libamdhip64.so.10\n")
            with patch.object(runner.platform, "release", return_value="7.2.0-15-generic"):
                self.assertEqual(runner.rocm_system(maps), "Linux 7.2 · ROCm 10.2.0")
            maps.write_text("7f00-7f01 r-xp 00000000 08:01 42  /usr/lib/libc.so.6\n")
            self.assertIsNone(runner.rocm_system(maps))

    def test_a_raw_prompt_is_measured_through_the_completions_endpoint(self):
        # The real parser reads the reply and the request's own log lines.
        body = {"choices": [{"text": " A short answer.", "finish_reason": "stop"}], "usage": {"prompt_tokens": 70, "completion_tokens": 5},
                "timings": {"prompt_n": 70, "prompt_ms": 70.0, "prompt_per_second": 1000.0, "prefill_timing_scope": "target-and-draft-prefill"}}
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "server.log"
            log.write_text(STARTUP)

            def answer(port, path, payload, timeout):
                self.assertEqual((path, payload), ("/v1/completions", {"prompt": "x"}))
                with log.open("a") as stream:
                    stream.write("info(forward): Generated 5 tokens in 50.0 ms — 100.00 tok/s (10.0 ms/tok)\n"
                                 "info: NextN/MTP: request accepted 3/6 draft tokens (50.0%) over 2 cycles\n")
                return io.BytesIO(json.dumps(body).encode())

            with patch.object(runner.gpu, "request", side_effect=answer):
                sample = runner.measure("zinc", "on", Mock(poll=Mock(return_value=None)), 1, log, {"max_tokens": 96, "body": {"prompt": "x"}},
                                        Path(folder), 1, require_full_budget=False, completion_mode="raw")
        self.assertEqual((sample["promptTokens"], sample["generatedTokens"], sample["prefillTps"], sample["decodeTps"]), (70, 5, 1000, 100))
        self.assertEqual((sample["finish_reason"], sample["output_budget_complete"], sample["speculative"]["accepted"]), ("stop", False, 3))


class RunnerCampaignTest(unittest.TestCase):
    """Whole runs with the server, its replies and the GPU lock replaced."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        source = self.work / "zinc-source"
        source.mkdir()
        (source / "build.zig").write_text("// fixture\n")
        git = ["git", "-C", str(source), "-c", "user.name=fixture", "-c", "user.email=fixture@example.com", "-c", "commit.gpgsign=false"]
        for command in (["init", "--quiet"], ["add", "build.zig"], ["commit", "--quiet", "-m", "fixture"]):
            subprocess.run(git + command, check=True)
        for name in ("zinc", "model.gguf", "mtp.gguf"):
            (self.work / name).write_bytes(name.encode())
        self.servers = []
        self.startup = STARTUP
        self.reply = lambda engine, mode, scenario: "same text"

    def server(self, command, log, cwd, env, **_):
        self.servers.append((command, env))
        Path(log).write_text(self.startup, encoding="utf-8")
        return contextlib.nullcontext(Mock(pid=1))

    def sample(self, engine, mode, child, port, log, scenario, directory, number, require_full_budget=True, completion_mode="chat"):
        self.assertEqual((engine, require_full_budget, completion_mode), ("zinc", False, scenario["prompt_mode"]))
        tokens = scenario["max_tokens"]
        speculative = {"kind": "nextn", "drafted": 30, "accepted": 15, "acceptancePct": 50.0} if mode == "on" else None
        return {"promptTokens": 70, "prefillTokens": 70, "generatedTokens": tokens, "prefillMs": 70.0, "prefillTps": 1000.0, "decodeMs": tokens * 5.0,
                "decodeTps": 200.0, "msPerToken": 5.0, "outputPreview": "same text", "prefillTimingScope": "target-prefill", "speculative": speculative,
                "totalLatencyMs": 600.0, "totalTps": 100.0, "content_sha256": runner.text_hash(self.reply(engine, mode, scenario)),
                "content_bytes": 9, "finish_reason": "length", "output_budget_complete": True}

    def report(self):
        return json.loads((self.work / "report.json").read_text())

    def run_main(self, *extra, model=QWEN4):
        paths = [f"--{name}={self.work / file}" for name, file in
                 (("zinc", "zinc"), ("zinc-source", "zinc-source"), ("model", "model.gguf"), ("reservation", "gpu"), ("output", "report.json"))]
        size, digest = (self.work / "model.gguf").stat().st_size, runner.sha256(self.work / "model.gguf")

        def campaign(command):
            answer = json.loads(subprocess.check_output(command, text=True))
            self.pin = dict(answer["model"])
            answer["model"].update(sha256=digest, size_bytes=size)
            return answer

        with patch.object(sys, "argv", ["benchmark_matched_mtp.py", *paths, "--model-id", model, "--backend", "rocm", "--device", "1", *extra]), \
                patch.object(sys, "platform", "linux"), patch.object(runner, "install_signal_handlers"), patch.object(runner.signal, "signal"), \
                patch.object(runner, "worker_reservation", return_value=contextlib.nullcontext()), patch.object(runner, "idle"), \
                patch.object(runner.gpu, "process", side_effect=self.server), patch.object(runner.gpu, "ready"), \
                patch.object(runner, "rocm_system", return_value="Linux 7.2 · ROCm 10.2.0"), \
                patch.object(runner, "run_json", side_effect=campaign), patch.object(runner, "measure", side_effect=self.sample), \
                contextlib.redirect_stdout(io.StringIO()):
            runner.main()
        return self.report()

    def test_a_default_run_measures_zinc_alone_in_both_modes(self):
        report = self.run_main("--env", f"ZINC_MTP_SIDECAR={self.work / 'mtp.gguf'}")
        self.assertTrue(report["passed"] and report["protocol_passed"])
        self.assertNotIn("reference", report)
        self.assertEqual((report["settings"]["engines"], report["settings"]["modes"], report["settings"]["drafts"], report["settings"]["kv_cache"]),
                         (["zinc"], ["off", "on"], None, "f32"))
        self.assertEqual(report["hardware"], {"gpu": "AMD Radeon AI PRO R9700", "os": "Linux 7.2 · ROCm 10.2.0"})
        self.assertEqual((report["drafting"], report["switches"]["ZINC_MTP_SIDECAR"]["size_bytes"]), ("nextn", 8))
        self.assertEqual(len(report["samples"]), 2 * 4 * 3 * 4)
        self.assertEqual({Path(command[0]).name for command, _ in self.servers}, {"zinc"})
        self.assertEqual([env["ZINC_MTP"] for _, env in self.servers], ["0", "1", "1", "0", "0", "1"])
        self.assertEqual({(env["ZINC_MTP_SIDECAR"], env["ROCR_VISIBLE_DEVICES"]) for _, env in self.servers}, {(str(self.work / "mtp.gguf"), "1")})
        self.assertNotIn(str(self.work), json.dumps(report))
        # benchmark_matched_mtp.test.ts merges this report, with the catalog's own pin.
        if os.environ.get("MATCHED_MTP_REPORT"):
            Path(os.environ["MATCHED_MTP_REPORT"]).write_text(json.dumps({**report, "model": self.pin}))

    def test_one_mode_and_a_smaller_context_can_be_measured_alone(self):
        report = self.run_main("--modes", "off", "--context", "2048")
        self.assertEqual((report["settings"]["modes"], report["settings"]["context"], len(report["samples"])), (["off"], 2048, 48))
        self.assertEqual({(env["ZINC_MTP"], command[command.index("--context") + 1]) for command, env in self.servers}, {("0", "2048")})

    def test_text_that_changes_with_drafting_stops_the_run_unless_it_is_recorded(self):
        self.reply = lambda engine, mode, scenario: mode if scenario["id"] == "core" else "same text"
        with self.assertRaisesRegex(ValueError, "differs between MTP modes: core"):
            self.run_main("--env", f"ZINC_MTP_SIDECAR={self.work / 'mtp.gguf'}")
        report = self.run_main("--env", f"ZINC_MTP_SIDECAR={self.work / 'mtp.gguf'}", "--record-output-drift")
        self.assertTrue(report["protocol_passed"] and not report["passed"])
        self.assertEqual([(row["engine"], row["scenario"]) for row in report["output_drift"]], [("zinc", "core")])

    def test_a_block_drafter_that_did_not_load_is_not_published_as_one(self):
        drafter = self.work / "dflash.gguf"
        drafter.write_bytes(b"drafter")
        flags = ("--env", f"ZINC_DFLASH={drafter}", "--env", f"ZINC_MTP_SIDECAR={self.work / 'mtp.gguf'}")
        with self.assertRaisesRegex(ValueError, "did not load the block drafter"):
            self.run_main(*flags)
        self.startup += "info: Block drafter loaded: up to 7 drafts a cycle, 193 MiB\n"
        self.assertEqual(self.run_main(*flags)["drafting"], "dflash")

    def test_the_reference_takes_part_only_when_it_is_asked_for_in_full(self):
        for flags in (("--engines", "zinc", "llama"), ("--engines", "llama")):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit):
                self.run_main(*flags, model=runner.REFERENCE_MODEL)
            self.assertIn("--llama-server", errors.getvalue())
        self.assertEqual(self.servers, [])


if __name__ == "__main__":
    unittest.main()
