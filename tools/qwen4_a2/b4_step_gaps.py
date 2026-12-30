# SPDX-License-Identifier: Apache-2.0
"""Read-only: compare inter-step NPU Event and host intervals. No CANN export required.
python3 b4_step_gaps.py /tmp/q4prof/tp4-v3-2 > gaps.json
Only adjacent real worker steps shared by all TP ranks are included.
Times in milliseconds, not idle time. No clock subtraction between different ranks.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import b4_profile_check as check


def stats(xs):
    v = sorted(xs)
    return [round(x, 3) for x in (median(v), v[math.ceil(0.95 * len(v)) - 1], v[-1])]


def analyse(records, trace):
    ranks = []
    for rec in records:
        parts = defaultdict(dict)
        for p in rec["parts"]:
            parts[p["step"]][p["part"]] = p
        ranks.append(
            {
                b["step"]: (b, {"full": "F", "piecewise": "P", "eager": "E"}[b["route"]], parts[b["step"]])
                for b in rec["batches"]
            }
        )
    steps = sorted(ranks[0])
    groups = defaultdict(list)
    for i in steps:
        if i + 1 not in ranks[0]:
            continue
        b, m, _ = ranks[0][i]
        c, q, _ = ranks[0][i + 1]
        label = b["phase"] + "." + m + ">" + c["phase"] + "." + q
        pairs = []
        for rank in ranks:
            a = rank[i][2]["sample_tokens"]
            z = rank[i + 1][2]["execute"]
            dev = z["offset_ms"] - a["offset_ms"] - a["event_ms"]
            cpu = (z["start_ns"] - a["end_ns"]) / 1e6
            if not math.isfinite(dev) or not math.isfinite(cpu):
                raise ValueError("non-finite timing")
            pairs.append((dev, cpu))
        groups[label].append((i, b["n"], c["n"], c["actual"], pairs))
    result = {"batches": len(steps), "skipped_nonadjacent": sum(b != a + 1 for a, b in zip(steps, steps[1:]))}
    for label, rows in groups.items():
        dev = [median(d for d, h in x[-1]) for x in rows]
        host = [median(h for d, h in x[-1]) for x in rows]
        take = list(range(len(rows))) if trace else sorted(range(len(rows)), key=lambda k: -dev[k])[:2]
        result[label] = dict(
            count=len(rows),
            event_ms=stats(dev),
            host_ms=stats(host),
            event_ge_5ms=sum(d >= 5 for d in dev),
            negative_pairs=sum(d < -0.002 or h < 0 for x in rows for d, h in x[-1]),
            examples=[[*rows[k][:4], [[round(d, 3), round(h, 3)] for d, h in rows[k][-1]]] for k in take],
        )
    return result


def header(plan):
    data = {
        "tp": plan["tp"],
        "worker": plan["worker"],
        "stats": "p50,p95,max over per-step rank medians",
        "examples": "step,n,next_n,next_rows,rank_order[event_ms,host_ms]",
        "routes": "F full, P piecewise, E eager",
    }
    return data


def entry(records, item, trace):
    if not records or not item["paired"]:
        return {"error": "no validated cross-rank batches"}
    result = analyse(records, trace)
    result["captured"] = item["captured"]
    result["all_recorded_batches_paired"] = item["all_recorded_batches_paired"]
    return result


def run(root):
    plan = check.read(root / "plan.json")
    data = header(plan)
    for c, wave, _, item, records in check.waves(root, plan):
        data[f"c{c}_{wave}"] = entry(records, item, wave == "trace")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    print(json.dumps(run(parser.parse_args().base), allow_nan=False, separators=(",", ":")))
