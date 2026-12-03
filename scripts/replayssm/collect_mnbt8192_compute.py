# SPDX-License-Identifier: Apache-2.0
"""Attach matched target-forward device task durations to a vLLM bench result."""

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import median

CSV_SCHEMAS = (
    ("Task Start Time(us)", "Task Duration(us)", "Op Name"),
    ("Start Time(us)", "Duration(us)", "Name"),
)
RANK_POLICIES = ("rank0", "rank1", "max_rank")


def microseconds(value):
    result = Decimal(str(value).strip())
    if not result.is_finite():
        raise ValueError(f"invalid timestamp or duration: {value!r}")
    return result


def tasks_by_device(path):
    tasks = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = set(reader.fieldnames or ())
        schema = next((s for s in CSV_SCHEMAS if {"Device_id", *s[:2]} <= columns), None)
        if schema is None:
            raise ValueError(f"{path}: expected msprof op_summary or torch_npu kernel_details columns")
        start_column, duration_column, name_column = schema
        for row in reader:
            device = row["Device_id"].strip()
            start = microseconds(row[start_column])
            duration = microseconds(row[duration_column])
            if duration < 0:
                raise ValueError(f"{path}:{reader.line_num}: negative task duration")
            if duration:
                name = (row.get(name_column) or "").strip()
                tasks.setdefault(device, []).append((start, start + duration, name))
    return tasks


def rank_measurement(tasks, first, last):
    spans = [(a, b, name) for a, b, name in tasks if a < last and b > first]
    if not spans:
        raise ValueError("no device tasks in target-forward window")
    if any(a < first or b > last for a, b, _ in spans):
        raise ValueError("a device task straddles the target-forward window")
    counts = Counter()
    durations = Counter()
    for start, end, name in spans:
        if name:
            counts[name] += 1
            durations[name] += end - start
    return {
        "task_count": len(spans),
        "task_sum_ms": float(sum(b - a for a, b, _ in spans) / 1000),
        "device_span_ms": float((max(b for _, b, _ in spans) - min(a for a, _, _ in spans)) / 1000),
        "operators": {
            name: {"task_count": counts[name], "task_sum_ms": float(duration / 1000)}
            for name, duration in durations.most_common()
        },
    }


def shape_for(window):
    prefill = window["prefill_query_lens"]
    verify = window["verify_query_lens"]
    decode = window["decode_tokens"]
    if (
        not isinstance(prefill, list)
        or not prefill
        or not isinstance(verify, list)
        or any(type(n) is not int or n <= 0 for n in (*prefill, *verify))
        or type(decode) is not int
        or decode < 0
        or sum(prefill) + sum(verify) + decode > 8192
    ):
        raise ValueError("expected measured MRv1 prefill/verify lengths within MNBT 8192")
    return {"prefill_query_lens": prefill, "verify_query_lens": verify, "decode_tokens": decode}


def collect(bench, manifest, rank_policy, base_dir):
    if str(bench.get("mnbt")) != "8192":
        raise ValueError("expected the same vLLM benchmark run with mnbt=8192")
    windows = manifest["windows"]
    if not windows:
        raise ValueError("no target-forward windows selected")
    if rank_policy not in RANK_POLICIES:
        raise ValueError(f"unknown rank policy {rank_policy!r}")
    caches = {}
    seen = {}
    samples = []
    for window in windows:
        measurements = {}
        identities = set()
        for rank, config in sorted(window["ranks"].items()):
            if rank not in ("0", "1"):
                raise ValueError("expected TP rank keys 0 and 1")
            trace_field = "trace" if "trace" in config else "op_summary"
            path = (base_dir / config[trace_field]).resolve(strict=True)
            device = str(config["device_id"])
            identity = (path, device)
            if identity in identities:
                raise ValueError("two ranks refer to the same device trace")
            identities.add(identity)
            first = microseconds(config["start_us"])
            last = microseconds(config["end_us"])
            if last <= first or any(first < b and last > a for a, b in seen.get(identity, [])):
                raise ValueError("invalid or overlapping target-forward time windows")
            seen.setdefault(identity, []).append((first, last))
            if path not in caches:
                caches[path] = tasks_by_device(path)
            measurements[rank] = {
                trace_field: str(path),
                "device_id": device,
                "start_us": str(first),
                "end_us": str(last),
                **rank_measurement(caches[path].get(device, []), first, last),
            }
        if set(measurements) != {"0", "1"}:
            raise ValueError("target-forward window needs both TP ranks")
        rank_durations = {rank: data["task_sum_ms"] for rank, data in measurements.items()}
        task_sum = max(rank_durations.values()) if rank_policy == "max_rank" else rank_durations[rank_policy[-1]]
        samples.append({**shape_for(window), "ranks": measurements, "selected_task_sum_ms": task_sum})
    shape_order = sorted(
        (tuple(c["prefill_query_lens"]), tuple(c["verify_query_lens"]), c["decode_tokens"]) for c in samples
    )
    return {
        **bench,
        "prefill_compute_rank_policy": rank_policy,
        "prefill_compute_shape_signature": shape_order,
        "prefill_task_sum_ms": median(c["selected_task_sum_ms"] for c in samples),
        "prefill_compute_windows": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True, type=Path)
    parser.add_argument("--windows", required=True, type=Path)
    parser.add_argument("--rank-policy", required=True, choices=RANK_POLICIES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = collect(
            json.loads(args.bench.read_text()),
            json.loads(args.windows.read_text(), parse_float=Decimal),
            args.rank_policy,
            args.windows.parent,
        )
    except (OSError, InvalidOperation, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
