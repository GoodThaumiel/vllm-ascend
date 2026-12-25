# SPDX-License-Identifier: Apache-2.0
import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import compare_layers
import export_layers
import layer_profile
import layer_report
import layer_trace
import layer_worker
import layers


def sample(steps, ms):
    return dict(
        m=sum(steps),
        pad=sum(steps),
        n=len(steps),
        pre=sum(x != 4 for x in steps),
        verify=3 * steps.count(4),
        context=4080,
        shape=[[x != 4, x] for x in steps],
        forward_ms=[ms - 1] * 4,
        worker_ms=[ms] * 4,
    )


class TestLayers(unittest.TestCase):
    def test_serial(self):
        argv = ["layers", "--devices", "2,3,6,7,8,9,11,12", "--model", "/weights", "--out", "/out", "--dry-run"]
        with patch.object(sys, "argv", argv), patch.object(layers.subprocess, "run") as run:
            layers.main()
            self.assertEqual(
                [x.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"] for x in run.call_args_list],
                ["2,3,6,7", "2,3,6,7,8,9,11,12"],
            )
            for call, tp in zip(run.call_args_list, ("4", "8")):
                cmd = call.args[0]
                self.assertEqual(cmd[cmd.index("--tp") + 1], tp)
                self.assertTrue(call.kwargs["check"])
                self.assertIn("/out/tp" + tp, cmd)
        with self.assertRaises(ValueError):
            layers.devices("0,1,2,2", 4)

    def test_config(self):
        args = SimpleNamespace(tp=8, model="/m", preset="reference", trace="none")
        self.assertEqual(layer_profile.options(args, Path("."))["max_num_batched_tokens"], 8192)
        args.preset = "full"
        self.assertEqual(layer_profile.options(args, Path("."))["block_size"], 896)
        with self.assertRaises(ValueError):
            layer_profile.check_model({"num_hidden_layers": 40})

    def test_private_overlay(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            src = p / "core/models/qwen4_exp/amd/model.py"
            src.parent.mkdir(parents=True)
            original = (
                "class Qwen4ExpModel(object):\n"
                "    def f(self):return islice(enumerate(self.layers), self.start_layer, self.end_layer)\n"
            )
            src.write_text(original)
            mtp = src.with_name("mtp.py")
            mtp.touch()
            dest = p / "overlay"
            dest.mkdir()
            layer_profile.overlay(p / "core", dest, 4)
            module = dest / "vllm/models/qwen4_exp/amd/model.py"
            self.assertIn("self.start_layer, 4)", module.read_text())
            self.assertEqual(src.read_text(), original)
            self.assertTrue(module.with_name("mtp.py").samefile(mtp))

    def test_classify(self):
        for lengths, expected in [([4, 4], "decode"), ([4], "partial"), ([256, 256], "prefill"), ([4, 256], "mix")]:
            row = sample(lengths, 2)
            self.assertEqual(layer_report.phase(row, 2), expected)
        batch = SimpleNamespace(
            num_reqs=2,
            num_tokens=260,
            num_tokens_after_padding=272,
            num_draft_tokens=3,
            num_scheduled_tokens=[4, 256],
            num_computed_tokens_np=[4000, 0],
            is_prefilling_np=[False, True],
        )
        self.assertEqual(layer_worker.describe(batch)["pre"], 1)

    def test_compare_saved(self):
        meta = dict(preset="reference", depths=[4, 12], steps=6, repeats=3, config_sha256="a")
        row = dict(status="ok", shape_id="aabb", context=2048, d12_worker_ms=20, target_worker_ms=60)
        result = dict(row, d12_worker_ms=25, target_worker_ms=None)
        key = 2048, 4, "decode"

        def compare(reference, case):
            return next(compare_layers.results({2: (meta, {key: row}), 4: (reference, {key: case})}))

        ok = compare(meta, result)
        self.assertEqual(ok["pct_d12_worker_ms"], 25)
        self.assertNotIn("delta_target_worker_ms", ok)
        self.assertEqual(compare(meta, dict(result, shape_id="aaab"))["status"], "different_shapes")
        self.assertEqual(compare(dict(meta, depths=[40]), result)["status"], "settings_depths")
        self.assertEqual(compare(dict(meta, input_seed=42), result)["status"], "settings_input_seed")

    def test_tp2_options(self):
        args = SimpleNamespace(tp=2, model="/m", preset="reference", trace="all")
        opts = layer_profile.options(args, Path("."))
        self.assertNotIn("additional_config", opts)
        self.assertEqual(opts["tensor_parallel_size"], 2)
        args.preset = "full"
        with self.assertRaises(ValueError):
            layer_profile.options(args, Path("."))

    def test_project(self):
        self.assertEqual(layer_report.project({4: 11, 12: 19}), 47)
        self.assertEqual(layer_report.project({40: 35}), 35)
        self.assertIsNone(layer_report.project({4: 10, 12: 9}))
        self.assertIsNone(layer_report.project({12: 8}))

    def test_trace(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            raw = p / "ASCEND_PROFILER_OUTPUT"
            raw.mkdir()
            data = {"Wait Time(ms)": 2, "Transit Time(ms)": 1, "Synchronization Time(ms)": 1.5, "Idle Time(ms)": 0}
            with (raw / "kernel_details.csv").open("w") as f:
                w = csv.writer(f)
                w.writerow(["Type", "Name", "Accelerator Core", "Input Shapes", "Duration(us)", "Start Time(us)"])
                for t in [0, 4000]:
                    w.writerow(["GatherV2", "g", "AI_CORE", "31040,2048;32;1", 2, t])
                    for j in range(8):
                        w.writerow(["GroupedMatmul", "m", "AI_CORE", "", 1, t + 3 + j])
                    w.writerow(["hcom_allReduce_", "ar", "COMMUNICATION", "", 3000, t + 20])
            (raw / "communication.json").write_text(
                json.dumps({"step": {"collective": {"ar@abc": {"Communication Time Info": data}}}})
            )
            rows = layer_trace.rank_steps(p, 4, [sample([4] * 8, 7)] * 2)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["wait_ms"], 2)
            self.assertEqual(rows[0]["ar_transit_ms"], 1)
            with self.assertRaises(ValueError):
                layer_trace.rank_steps(p, 4, [sample([4] * 8, 7)])

    def test_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for tp in (4, 8):
                p = root / f"tp{tp}"
                p.mkdir()
                plan = dict(
                    lengths=[4096], batches=[8], depths=[4, 12], tp=tp, preset="reference", repeats=1, trace="none"
                )
                plan.update(steps=6, config_sha256="abc", devices="omit_this", outside="omit_this")
                (p / "plan.json").write_text(json.dumps(plan))
                for depth in [4, 12]:
                    d = p / f"d{depth}"
                    d.mkdir()
                    inputs = [[3840], [256, 3840, 3840], [4, 256], [4] * 8]
                    wave = dict(
                        length=4096, c=8, stagger=False, rep=0, rows=[sample(z, 3 + depth + tp) for z in inputs]
                    )
                    (d / "events.jsonl").write_text(json.dumps(wave) + "\n")
                layer_report.report(p)
            layer_report.combine(root, [4, 8])
            with (root / "comparison.csv").open() as f:
                pre, mix, decode = list(csv.DictReader(f))
            self.assertEqual(pre["tp4_reference_match"], "True")
            self.assertEqual(mix["tp4_reference_match"], "False")
            self.assertEqual(float(decode["tp4_target_worker_ms"]), 47)
            self.assertAlmostEqual(float(decode["tp8_vs_tp4_worker_ms_pct"]), 400 / 47, 5)
            key = json.loads((root / "key.json").read_text())
            self.assertNotIn("omit_this", json.dumps(key))
            self.assertEqual([r["plan"]["tp"] for r in key["runs"]], [4, 8])
            self.assertEqual(len(key["runs"][0]["rows"]), 3)
            self.assertEqual(key["runs"][0]["rows"][2][key["runs"][0]["columns"].index("target_worker_ms")], 47)
            self.assertEqual(json.loads((root / "key_4k.json").read_text())["runs"], key["runs"])
            export_layers.export(root)
            with zipfile.ZipFile(root / "summary.zip") as z:
                self.assertFalse(any("events.jsonl" in n for n in z.namelist()))
