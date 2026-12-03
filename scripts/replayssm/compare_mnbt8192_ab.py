# SPDX-License-Identifier: Apache-2.0
"""Compare matched 310P3 vLLM service runs against the MNBT 8192 latency target."""

import argparse
import json
import math
import statistics
from pathlib import Path

BASELINE_MS = 3200.0
TARGET_RATIO = 0.90
MATCH_FIELDS = (
    "source_commit",
    "server_config_sha256",
    "dataset_sha256",
    "model_id",
    "tokenizer_id",
    "endpoint_type",
    "num_prompts",
    "request_rate",
    "burstiness",
    "max_concurrency",
    "input_lens",
    "output_lens",
    "total_input_tokens",
    "total_output_tokens",
)
BUNDLE_FIELDS = ("gmm_bundle_sha256", "wy_bundle_sha256")
NATIVE_BUNDLE_FIELD = "native_operator_bundle_sha256"
PRESENCE_BUNDLE_FIELDS = ("conv_bundle_sha256", "hidden_norm_bundle_sha256", "gated_norm_bundle_sha256")
OPTIONAL_PREFILL_BUNDLES = {
    "prefill_attn_q_norm": "qnorm_bundle_sha256",
    "prefill_moe_route_metadata": "moe_route_bundle_sha256",
}
ROUTE_FIELDS = (
    "prefill_qkvz_nz",
    "prefill_gdn_flat_cat",
    "prefill_qkvz_pad_row",
    "prefill_gdn_index_ops",
    "prefill_splitfuse_query_split",
    *OPTIONAL_PREFILL_BUNDLES,
)
METRICS = {
    "window": ("duration", 1000.0),
    "request": ("median_e2el_ms", 1.0),
    "compute": ("prefill_task_sum_ms", 1.0),
}
COMPUTE_MATCH_FIELDS = ("prefill_compute_rank_policy", "prefill_compute_shape_signature")


def load_result(path, metric, match_fields):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected one vLLM benchmark JSON object")
    key, multiplier = METRICS[metric]
    for field in (*match_fields, *BUNDLE_FIELDS, "mnbt", "completed", "failed", "errors", "generated_texts", key):
        if field not in data or data[field] is None:
            raise ValueError(f"{path}: missing {field}; use the recorded metadata and --save-detailed")
    if str(data["mnbt"]) != "8192":
        raise ValueError(f"{path}: expected MNBT 8192")
    requests = data["num_prompts"]
    if not isinstance(requests, int) or requests <= 0 or data["completed"] != requests or data["failed"]:
        raise ValueError(f"{path}: incomplete benchmark window")
    for field in ("input_lens", "output_lens", "errors", "generated_texts"):
        if not isinstance(data[field], list) or len(data[field]) != requests:
            raise ValueError(f"{path}: expected {requests} entries in {field}")
    if any(data["errors"]) or any(length <= 0 for length in data["output_lens"]):
        raise ValueError(f"{path}: unsuccessful requests in benchmark window")
    if sum(data["input_lens"]) != data["total_input_tokens"] or sum(data["output_lens"]) != data["total_output_tokens"]:
        raise ValueError(f"{path}: token totals do not match per-request lengths")
    latency = float(data[key]) * multiplier
    if not math.isfinite(latency) or latency <= 0:
        raise ValueError(f"{path}: invalid {key}")
    return data, latency


def compare(pairs, metric, *, paired_only=False):
    if not pairs:
        raise ValueError("At least one baseline/candidate pair is required")
    if paired_only and metric == "compute":
        raise ValueError("The device compute comparison requires the absolute target")
    match_fields = MATCH_FIELDS + COMPUTE_MATCH_FIELDS if metric == "compute" else MATCH_FIELDS
    rows = []
    workload = None
    bundles = None
    routes = None
    reference_texts = None
    native_bundle = None
    for left, right in pairs:
        baseline, baseline_ms = load_result(left, metric, match_fields)
        candidate, candidate_ms = load_result(right, metric, match_fields)
        if workload is None:
            workload = {field: baseline[field] for field in match_fields}
            reference_texts = baseline["generated_texts"]
            native_bundle = baseline.get(NATIVE_BUNDLE_FIELD)
        for data, path in ((baseline, left), (candidate, right)):
            fields = [field for field in match_fields if data[field] != workload[field]]
            if fields:
                raise ValueError(f"{path}: different workload fields: {', '.join(fields)}")
            if data.get(NATIVE_BUNDLE_FIELD) != native_bundle:
                raise ValueError(f"{path}: mismatched native operator bundle across the service A/B")
        pair_bundles = [{field: data[field] for field in BUNDLE_FIELDS} for data in (baseline, candidate)]
        for field in PRESENCE_BUNDLE_FIELDS:
            if field not in baseline and field not in candidate:
                continue
            for data, path, bundle in zip((baseline, candidate), (left, right), pair_bundles, strict=True):
                value = data.get(field)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{path}: missing {field}; record the bundle digest or 'absent'")
                bundle[field] = value
        pair_routes = [{field: "0" for field in ROUTE_FIELDS} for _ in range(2)]
        for field in ROUTE_FIELDS:
            if field in baseline or field in candidate:
                for data, path, route in zip((baseline, candidate), (left, right), pair_routes, strict=True):
                    if data.get(field) not in ("0", "1"):
                        raise ValueError(f"{path}: record {field} as 0 or 1")
                    route[field] = data[field]
        for route_field, bundle_field in OPTIONAL_PREFILL_BUNDLES.items():
            if (
                bundle_field not in baseline
                and bundle_field not in candidate
                and not any(route[route_field] == "1" for route in pair_routes)
            ):
                continue
            for data, path, route, bundle in zip(
                (baseline, candidate), (left, right), pair_routes, pair_bundles, strict=True
            ):
                value = data.get(bundle_field)
                if not isinstance(value, str) or not value:
                    raise ValueError(f"{path}: record {bundle_field} as a digest or 'absent'")
                if value == "absent" and route[route_field] == "1":
                    raise ValueError(f"{path}: {route_field} is enabled but {bundle_field} is absent")
                bundle[bundle_field] = value
        if pair_bundles[0] == pair_bundles[1] and pair_routes[0] == pair_routes[1]:
            raise ValueError(f"{right}: all operator bundles and routes match baseline")
        if bundles is None:
            bundles = pair_bundles
            routes = pair_routes
        if pair_bundles != bundles or pair_routes != routes:
            raise ValueError(f"{left}, {right}: bundles or prefill routes changed between repetitions")
        baseline_text_changes = sum(a != b for a, b in zip(reference_texts, baseline["generated_texts"], strict=True))
        candidate_text_changes = sum(a != b for a, b in zip(reference_texts, candidate["generated_texts"], strict=True))
        rows.append(
            {
                "baseline": str(left),
                "candidate": str(right),
                "baseline_ms": baseline_ms,
                "candidate_ms": candidate_ms,
                "latency_ratio": candidate_ms / baseline_ms,
                "baseline_text_changes": baseline_text_changes,
                "candidate_text_changes": candidate_text_changes,
            }
        )
    candidate_p50_ms = statistics.median(row["candidate_ms"] for row in rows)
    paired_ratio_p50 = statistics.median(row["latency_ratio"] for row in rows)
    target_ms = None if paired_only else BASELINE_MS * TARGET_RATIO
    exact = all(not row["baseline_text_changes"] and not row["candidate_text_changes"] for row in rows)
    latency_met = paired_ratio_p50 <= TARGET_RATIO and (target_ms is None or candidate_p50_ms <= target_ms)
    return {
        "metric": metric,
        "scope": "target_forward_device_task_sum" if metric == "compute" else "client",
        "target_ms": target_ms,
        "paired_target_improvement_pct": round(100 * (1 - TARGET_RATIO), 6),
        "candidate_p50_ms": candidate_p50_ms,
        "paired_improvement_p50_pct": round(100 * (1 - paired_ratio_p50), 6),
        "exact_generated_text_match": exact,
        "latency_target_met": latency_met,
        "passed": latency_met and exact,
        "workload": {key: value for key, value in workload.items() if key not in ("input_lens", "output_lens")},
        "bundles": dict(zip(("baseline", "candidate"), bundles, strict=True)),
        **({NATIVE_BUNDLE_FIELD: native_bundle} if native_bundle is not None else {}),
        **{field: {"baseline": routes[0][field], "candidate": routes[1][field]} for field in ROUTE_FIELDS},
        "pairs": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric", choices=METRICS, default="window")
    parser.add_argument("--paired-only", action="store_true", help="Use the paired relative target for client latency")
    parser.add_argument("--pair", nargs=2, type=Path, action="append", metavar=("BASELINE", "CANDIDATE"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = compare(args.pair, args.metric, paired_only=args.paired_only)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
