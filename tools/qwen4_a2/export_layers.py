# SPDX-License-Identifier: Apache-2.0
"""Make pasteable, allowlisted JSON from existing layer summaries. No NPU imports."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path


def read_rows(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def number(value):
    if value in (None, ""):
        return None
    n = float(value)
    if not math.isfinite(n):
        raise ValueError("Non-finite metric")
    return int(n) if n.is_integer() else round(n, 5)


def shape_id(value):
    if not value:
        return None
    encoded = json.dumps(json.loads(value), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:16]


def read_summary(folder):
    plan = json.loads((folder / "plan.json").read_text())
    keys = ("tp", "depths", "lengths", "batches", "steps", "preset", "trace", "repeats", "config_sha256")
    meta = {key: plan[key] for key in keys}
    meta["input_seed"] = plan.get("input_seed", 20261225)
    packages = plan.get("packages", {})
    meta["packages"] = {
        key: packages.get(key) for key in ("torch", "torch-npu", "vllm", "triton-ascend", "transformers")
    }
    errors = folder / "trace_errors.txt"
    meta["trace_errors"] = len(errors.read_text().splitlines()) if errors.exists() else None
    columns = ["length", "c", "phase", "status", "trace", "shape_id", "context"]
    for depth in plan["depths"]:
        columns += [
            f"d{depth}_{k}"
            for k in (
                "steps",
                "worker_ms",
                "forward_ms",
                "wait_ms",
                "transit_ms",
                "ar_wait_ms",
                "ag_wait_ms",
                "ar_transit_ms",
                "ag_transit_ms",
                "first_two_ar_wait_ms",
                "gmm_ms",
                "textgr_ms",
            )
        ]
    if len(plan["depths"]) > 1:
        columns += ["target_worker_ms", "target_forward_ms", "target_wait_ms", "target_transit_ms"]
    rows = []
    seen = set()
    for r in read_rows(folder / "stages.csv"):
        key = int(r["length"]), int(r["c"]), r["phase"]
        if key in seen or key[2] not in ("prefill", "mix", "decode"):
            raise ValueError("Duplicate or invalid phase in stages.csv")
        seen.add(key)
        rows.append(
            [
                *key,
                r["status"],
                r.get("trace_status") or None,
                shape_id(r.get("shapes")),
                *[number(r.get(k)) for k in columns[6:]],
            ]
        )
    if seen != {(n, c, p) for n in plan["lengths"] for c in plan["batches"] for p in ("prefill", "mix", "decode")}:
        raise ValueError(f"Incomplete stage table under {folder}")
    return dict(plan=meta, columns=columns, rows=rows)


def decode_rows(folder, tp):
    source = folder / "communication.csv"
    if not source.exists():
        return []
    fields = (
        "wait_ms",
        "transit_ms",
        "synchronization_ms",
        "first_two_ar_wait_ms",
        "ar_wait_ms",
        "ag_wait_ms",
        "ar_transit_ms",
        "ag_transit_ms",
        "ar_calls",
        "ag_calls",
    )
    table = defaultdict(list)
    for r in read_rows(source):
        if r["phase"] != "decode" or r["transition"] != "False" or int(r["stagger"]):
            continue
        key = tuple(int(r[field]) for field in ("depth", "length", "c", "rank"))
        table[key].append(r)
    output = []
    for key, group in sorted(table.items()):
        vals = []
        for k in fields:
            nums = [float(row[k]) for row in group if row.get(k)]
            vals.append(number(statistics.mean(nums)) if len(nums) == len(group) else None)
        output.append([tp, *key, len(group), *vals])
    return output


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
    print(path, path.stat().st_size, "bytes")


def export(root, groups=None):
    folders = {int(p.name[2:]): p / "summary" for p in root.glob("tp[248]") if (p / "summary/stages.csv").is_file()}
    if groups is None:
        groups = sorted(folders)
    if not groups or not set(groups) <= folders.keys():
        raise ValueError("Expected tpN/summary/stages.csv and plan.json under the result root")
    data = {"schema": "q4_layers_1", "runs": []}
    ranks = []
    focus = []
    for tp in groups:
        run = read_summary(folders[tp])
        if run["plan"]["tp"] != tp:
            raise ValueError("TP mismatch")
        data["runs"].append(run)
        ranks.extend(decode_rows(folders[tp], tp))
        focus.append(dict(run, rows=[r for r in run["rows"] if r[0] == 4096 and r[1] in (8, 32)]))
        dump(root / f"key_tp{tp}.json", dict(data, runs=[run]))
    dump(root / "key.json", data)
    if any(x["rows"] for x in focus):
        dump(root / "key_4k.json", dict(data, runs=focus, subset="4096-c8-c32"))
    if ranks:
        dump(
            root / "decode_ranks.json",
            dict(
                columns=[
                    "tp",
                    "depth",
                    "length",
                    "c",
                    "rank",
                    "steps",
                    "wait_ms",
                    "transit_ms",
                    "sync_ms",
                    "first_two_ar_wait_ms",
                    "ar_wait_ms",
                    "ag_wait_ms",
                    "ar_transit_ms",
                    "ag_transit_ms",
                    "ar_calls",
                    "ag_calls",
                ],
                rows=ranks,
            ),
        )


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    export(parser.parse_args().out)
