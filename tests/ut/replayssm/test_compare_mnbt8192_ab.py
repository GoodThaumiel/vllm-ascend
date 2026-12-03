# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[3]
compare = run_path(str(ROOT / "scripts/replayssm/compare_mnbt8192_ab.py"))["compare"]
collect = run_path(str(ROOT / "scripts/replayssm/collect_mnbt8192_compute.py"))["collect"]


class CompareMnbt8192ABTest(unittest.TestCase):
    def run_pair(
        self,
        baseline_s=3.20,
        candidate_s=2.88,
        metric="window",
        conv_baseline=None,
        baseline_routes=None,
        paired_only=False,
        **changes,
    ):
        baseline = {
            "source_commit": "a1",
            "server_config_sha256": "a2",
            "dataset_sha256": "a3",
            "gmm_bundle_sha256": "a4",
            "wy_bundle_sha256": "a5",
            "mnbt": "8192",
            "model_id": "dflash310",
            "tokenizer_id": "/models/qwen",
            "endpoint_type": "vllm",
            "num_prompts": 2,
            "request_rate": "inf",
            "burstiness": 1,
            "max_concurrency": 2,
            "input_lens": [4095, 4097],
            "output_lens": [16, 16],
            "total_input_tokens": 8192,
            "total_output_tokens": 32,
            "completed": 2,
            "failed": 0,
            "errors": ["", ""],
            "generated_texts": ["first", "second"],
            "duration": baseline_s,
            "median_e2el_ms": 3200,
        }
        candidate = {**baseline, "gmm_bundle_sha256": "b4", "duration": candidate_s, **changes}
        if conv_baseline is not None:
            baseline["conv_bundle_sha256"] = conv_baseline
        baseline.update(baseline_routes or {})
        with tempfile.TemporaryDirectory() as directory:
            pair = [Path(directory) / name for name in ("baseline.json", "candidate.json")]
            for path, data in zip(pair, (baseline, candidate), strict=True):
                path.write_text(json.dumps(data))
            return compare([pair], metric, paired_only=paired_only)

    def test_accepts_exact_target(self):
        self.assertTrue(self.run_pair()["passed"])
        self.assertTrue(self.run_pair(metric="request", median_e2el_ms=2880)["passed"])

    def test_checks_both_latency_thresholds(self):
        self.assertFalse(self.run_pair(baseline_s=3.6, candidate_s=3.0)["latency_target_met"])
        self.assertFalse(self.run_pair(baseline_s=3.0, candidate_s=2.76)["latency_target_met"])

    def test_paired_only_uses_actual_client_baseline(self):
        result = self.run_pair(baseline_s=22.0, candidate_s=19.0, paired_only=True)
        self.assertTrue(result["passed"])
        self.assertIsNone(result["target_ms"])
        self.assertFalse(self.run_pair(baseline_s=22.0, candidate_s=20.0, paired_only=True)["passed"])
        with self.assertRaisesRegex(ValueError, "requires the absolute target"):
            self.run_pair(metric="compute", paired_only=True)

    def test_rejects_mixed_workload_and_identical_bundles(self):
        for field, value in (("input_lens", [4097, 4095]), ("gmm_bundle_sha256", "a4"), ("completed", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_pair(**{field: value})

    def test_keeps_native_ho_bundle_fixed_across_service_pair(self):
        field = "native_operator_bundle_sha256"
        result = self.run_pair(baseline_routes={field: "same-native"}, **{field: "same-native"})
        self.assertTrue(result["passed"])
        self.assertEqual(result[field], "same-native")
        for value in ("other-native", None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "mismatched native operator bundle"):
                self.run_pair(baseline_routes={field: "same-native"}, **{field: value})

    def test_reports_text_difference_alongside_latency(self):
        result = self.run_pair(generated_texts=["first", "changed"])
        self.assertTrue(result["latency_target_met"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["pairs"][0]["candidate_text_changes"], 1)

    def test_compares_conv_bundle_when_present(self):
        result = self.run_pair(conv_baseline="a6", conv_bundle_sha256="b6", gmm_bundle_sha256="a4")
        self.assertTrue(result["passed"])
        self.assertEqual(result["bundles"]["candidate"]["conv_bundle_sha256"], "b6")
        with self.assertRaisesRegex(ValueError, "missing conv_bundle_sha256"):
            self.run_pair(conv_bundle_sha256="b6")

    def test_compares_optional_norms_by_operator_bundle(self):
        for field in ("hidden_norm_bundle_sha256", "gated_norm_bundle_sha256"):
            with self.subTest(field=field):
                result = self.run_pair(baseline_routes={field: "absent"}, gmm_bundle_sha256="a4", **{field: "b8"})
                self.assertTrue(result["passed"])
                self.assertEqual(result["bundles"]["baseline"][field], "absent")
                self.assertEqual(result["bundles"]["candidate"][field], "b8")
                with self.assertRaisesRegex(ValueError, f"missing {field}"):
                    self.run_pair(**{field: "b8"})

    def test_compares_online_qkvz_route_with_same_bundles(self):
        result = self.run_pair(baseline_routes={"prefill_qkvz_nz": "0"}, prefill_qkvz_nz="1", gmm_bundle_sha256="a4")
        self.assertTrue(result["passed"])
        self.assertEqual(result["prefill_qkvz_nz"], {"baseline": "0", "candidate": "1"})
        with self.assertRaisesRegex(ValueError, "record prefill_qkvz_nz"):
            self.run_pair(prefill_qkvz_nz="1")
        with self.assertRaisesRegex(ValueError, "record prefill_qkvz_nz"):
            self.run_pair(baseline_routes={"prefill_qkvz_nz": "0"}, prefill_qkvz_nz="2")

    def test_compares_gdn_packing_route_with_same_bundles(self):
        result = self.run_pair(
            baseline_routes={"prefill_gdn_flat_cat": "0"}, prefill_gdn_flat_cat="1", gmm_bundle_sha256="a4"
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["prefill_gdn_flat_cat"], {"baseline": "0", "candidate": "1"})
        with self.assertRaisesRegex(ValueError, "record prefill_gdn_flat_cat"):
            self.run_pair(prefill_gdn_flat_cat="1")

    def test_compares_new_prefill_routes_with_matching_operator_packages(self):
        for route, bundle in (
            ("prefill_attn_q_norm", "qnorm_bundle_sha256"),
            ("prefill_moe_route_metadata", "moe_route_bundle_sha256"),
        ):
            with self.subTest(route=route):
                controls = {route: "0", bundle: "absent"}
                result = self.run_pair(baseline_routes=controls, gmm_bundle_sha256="a4", **{route: "1", bundle: "b7"})
                self.assertTrue(result["passed"])
                self.assertEqual(result["bundles"]["candidate"][bundle], "b7")
                with self.assertRaisesRegex(ValueError, bundle):
                    self.run_pair(baseline_routes=controls, **{route: "1", bundle: "absent"})
                with self.assertRaisesRegex(ValueError, bundle):
                    self.run_pair(baseline_routes={route: "0"}, **{route: "1", bundle: "b7"})

    def test_compares_matched_compute_workload_with_explicit_scope(self):
        matching = {
            "prefill_compute_rank_policy": "rank0",
            "prefill_compute_shape_signature": [[[4095, 4097], [], 0]],
        }
        baseline = {"prefill_task_sum_ms": 3200, **matching}
        result = self.run_pair(metric="compute", baseline_routes=baseline, prefill_task_sum_ms=2880, **matching)
        self.assertTrue(result["passed"])
        self.assertEqual(result["scope"], "target_forward_device_task_sum")
        for field, updated in (
            ("prefill_compute_rank_policy", "rank1"),
            ("prefill_compute_shape_signature", [[[4096, 4096], [], 0]]),
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                self.run_pair(
                    metric="compute",
                    baseline_routes=baseline,
                    prefill_task_sum_ms=2880,
                    **{**matching, field: updated},
                )


class CollectMnbt8192ComputeTest(unittest.TestCase):
    def setUp(self):
        self.temporal_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporal_dir.cleanup)
        self.directory = Path(self.temporal_dir.name)
        (self.directory / "summary.csv").write_text(
            "Device_id,Task Start Time(us),Task Duration(us)\n"
            "0,1796302066084000.000,0.01\n"
            "0,1796302066084001.001,6.001\n"
            "0,1796302066084004.001,5.002\n"
            "1,1796302066084001.009,12.101\n"
            "1,1796302066084020.000,2.000\n"
        )
        self.window = {
            "prefill_query_lens": [4095, 4093],
            "verify_query_lens": [4],
            "decode_tokens": 0,
            "ranks": {
                str(device): {
                    "op_summary": "summary.csv",
                    "device_id": device,
                    "start_us": "1796302066084001.000",
                    "end_us": "1796302066084016.000",
                }
                for device in (0, 1)
            },
        }

    def test_keeps_rank_policy_and_distinguishes_sum_from_device_span(self):
        bench = {"mnbt": "8192", "duration": 7.0}
        max_result = collect(bench, {"windows": [self.window]}, "max_rank", self.directory)
        self.assertAlmostEqual(max_result["prefill_task_sum_ms"], 0.012101)
        self.assertEqual(max_result["duration"], 7.0)
        ranks = max_result["prefill_compute_windows"][0]["ranks"]
        self.assertEqual(ranks["0"]["task_count"], 2)
        self.assertAlmostEqual(ranks["0"]["task_sum_ms"], 0.011003)
        self.assertAlmostEqual(ranks["0"]["device_span_ms"], 0.008002)
        rank_result = collect(bench, {"windows": [self.window]}, "rank0", self.directory)
        self.assertAlmostEqual(rank_result["prefill_task_sum_ms"], 0.011003)

    def test_collects_kernel_names_from_torch_npu_rank_exports(self):
        window = deepcopy(self.window)
        for rank in ("0", "1"):
            name = f"rank{rank}-kernel_details.csv"
            (self.directory / name).write_text(
                "Device_id,Name,Start Time(us),Duration(us)\n"
                "0,prefill_310p_conv_split_qkv,1796302066084001.001,2.000\n"
                "0,prefill_310p_conv_split_qkv,1796302066084003.001,1.000\n"
                "0,replayssm_310p_compute_wy,1796302066084004.001,5.000\n"
                "0,other_forward,1796302066084018.001,1.000\n"
            )
            config = window["ranks"][rank]
            del config["op_summary"]
            config.update(trace=name, device_id=0)
        result = collect({"mnbt": 8192}, {"windows": [window]}, "max_rank", self.directory)
        self.assertAlmostEqual(result["prefill_task_sum_ms"], 0.008)
        for rank in result["prefill_compute_windows"][0]["ranks"].values():
            self.assertEqual(
                rank["operators"],
                {
                    "replayssm_310p_compute_wy": {"task_count": 1, "task_sum_ms": 0.005},
                    "prefill_310p_conv_split_qkv": {"task_count": 2, "task_sum_ms": 0.003},
                },
            )

    def test_rejects_partial_tasks_or_duplicate_rank_assignment(self):
        bench = {"mnbt": "8192"}
        window = deepcopy(self.window)
        window["ranks"]["0"]["start_us"] = "1796302066084002.000"
        with self.assertRaisesRegex(ValueError, "straddles"):
            collect(bench, {"windows": [window]}, "max_rank", self.directory)
        window = deepcopy(self.window)
        window["ranks"]["1"]["device_id"] = 0
        with self.assertRaisesRegex(ValueError, "same device trace"):
            collect(bench, {"windows": [window]}, "max_rank", self.directory)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            collect(bench, {"windows": [self.window, self.window]}, "max_rank", self.directory)
