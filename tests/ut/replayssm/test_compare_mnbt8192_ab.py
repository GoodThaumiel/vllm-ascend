# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parents[3]
compare = run_path(str(ROOT / "scripts/replayssm/compare_mnbt8192_ab.py"))["compare"]


class CompareMnbt8192ABTest(unittest.TestCase):
    def run_pair(self, baseline_s=3.20, candidate_s=2.88, metric="window", **changes):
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
        with tempfile.TemporaryDirectory() as directory:
            pair = [Path(directory) / name for name in ("baseline.json", "candidate.json")]
            for path, data in zip(pair, (baseline, candidate), strict=True):
                path.write_text(json.dumps(data))
            return compare([pair], metric)

    def test_accepts_exact_target(self):
        self.assertTrue(self.run_pair()["passed"])
        self.assertTrue(self.run_pair(metric="request", median_e2el_ms=2880)["passed"])

    def test_checks_both_latency_thresholds(self):
        self.assertFalse(self.run_pair(baseline_s=3.6, candidate_s=3.0)["latency_target_met"])
        self.assertFalse(self.run_pair(baseline_s=3.0, candidate_s=2.76)["latency_target_met"])

    def test_rejects_mixed_workload_and_identical_bundles(self):
        for field, value in (("input_lens", [4097, 4095]), ("gmm_bundle_sha256", "a4"), ("completed", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.run_pair(**{field: value})

    def test_reports_text_difference_alongside_latency(self):
        result = self.run_pair(generated_texts=["first", "changed"])
        self.assertTrue(result["latency_target_met"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["pairs"][0]["candidate_text_changes"], 1)
