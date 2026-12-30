# SPDX-License-Identifier: Apache-2.0
"""Read an existing Q4 serving capture. No NPU, re-export, or service needed.

python3 b4_profile_check.py /tmp/q4prof/tp4-v3-2 > check.json
Optional --trace scans existing CANN exports.
All timings are diagnostic. Uncovered means no recognized compute/HCCL task.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import serve_trace as tr


def read(path):
    return json.loads(path.read_bytes())


def inspect_rank(rec, rank, audit):
    if rec["rank"] != rank:
        raise ValueError("wrong rank")
    parts = defaultdict(list)
    for p in rec["parts"]:
        parts[p["step"]].append(p)
    batches = rec["batches"]
    ids = [b["step"] for b in batches]
    if ids != sorted(set(ids)):
        raise ValueError("duplicate or unordered batch IDs")
    extra = sorted(set(parts).difference(ids))
    patterns = Counter("+".join(sorted(p["part"] for p in parts[s])) for s in extra)
    audit.update(
        batches=len(ids),
        holes=sum(y - x - 1 for x, y in zip(ids, ids[1:])),
        outside_batches=len(extra),
        outside_ids=extra[:12],
        outside_patterns=dict(patterns),
    )
    if extra:
        audit["execute_only"] = patterns["execute"]
    if ids:
        audit["unexplained_holes"] = audit["holes"] - sum(ids[0] < i < ids[-1] for i in extra)
    good = {}
    invalid = []
    for b in batches:
        s = b["step"]
        names = Counter(p["part"] for p in parts[s])
        if (
            names["mtp"] > 1
            or names["execute"] != 1
            or names["sample_tokens"] != 1
            or names["piece"] + names["full"] > 1
            or not 0 <= b["pre"] <= b["n"]
            or b["n"] < 1
            or not 0 < b["actual"] <= b["padded"]
            or b["phase"] != ("decode" if not b["pre"] else "prefill" if b["pre"] == b["n"] else "mix")
        ):
            invalid.append(s)
            continue
        if any(
            not math.isfinite(p["offset_ms"])
            or not math.isfinite(p["event_ms"])
            or p["event_ms"] < 0
            or p["start_ns"] > p["end_ns"]
            for p in parts[s]
        ):
            invalid.append(s)
            continue
        route = "full" if names["full"] else "piecewise" if names["piece"] else "eager"
        good[s] = dict(b, route=route)
    if invalid:
        audit.update(invalid_count=len(invalid), invalid_ids=invalid[:12])
    return good


def summary(common, rec):
    times = {p["step"]: p["event_ms"] for p in rec["parts"] if p["part"] == "execute"}
    out = {}
    for phase in ("all", "decode", "mix", "prefill"):
        rows = [b for b in common.values() if phase == "all" or b["phase"] == phase]
        if not rows:
            continue
        hist = Counter(b["route"] for b in rows)
        total = sum(times[b["step"]] for b in rows)
        miss = sum(times[b["step"]] for b in rows if b["route"] == "eager")
        out[phase] = dict(
            steps=len(rows),
            routes=dict(hist),
            hit_pct=round(100 * (len(rows) - hist["eager"]) / len(rows), 2),
            eager_execute_pct_rank0=round(100 * miss / total, 2)
            if total > 0 and all(math.isfinite(times[b["step"]]) and times[b["step"]] >= 0 for b in rows)
            else None,
        )
    return out


def export(folder, enabled):
    if enabled and folder.is_dir():
        existing = list(folder.rglob("kernel_details.csv"))
        if not existing or (len(existing) == 1 and not (existing[0].parent / "trace_view.json").is_file()):
            from torch_npu.profiler.profiler import analyse

            analyse(str(folder), max_process_number=1, export_type="text")
    files = list(folder.rglob("kernel_details.csv"))
    if len(files) != 1 or not (files[0].parent / "trace_view.json").is_file():
        raise ValueError("Missing or ambiguous CANN export. Run serve_report.py with --export in the A2 image")
    return files[0].parent


def device_check(folder, record, result, do_export, callback):
    path = export(folder, do_export)
    if not record or not record["batches"]:
        raise ValueError("No validated batches")
    batches = {b["step"]: b for b in record["batches"]}
    markers, apis = tr.read_clock(path / "trace_view.json")
    parts = record["parts"]
    edges = [t for p in parts for t in tr.bounds(p)]
    result.update(markers=len(markers), expected_edges=len(edges), duplicated_edges=len(edges) - len(set(edges)))
    windows, err = tr.intervals(parts, markers, steps=set(batches), audit=result)
    tasks, skipped = tr.read_tasks(path)
    if not any(windows[0][2] <= t.start < windows[-1][3] for t in tasks):
        raise ValueError("No tasks inside window")
    segments = list(tr.segments(tasks, windows))
    if any(not items for _, scope, _, items in segments if scope == "target"):
        raise ValueError("Target step without a recognized task")
    gaps = []
    for step, scope, span, _ in segments:
        b = batches[step]
        gaps.append(
            dict(
                step=step,
                scope=scope,
                phase=b["phase"],
                route=b["route"],
                **{k: round(span[k], 3) for k in ("span_ms", "uncovered_ms", "max_gap_us")},
            )
        )
    result.update(
        worst_error_us=err,
        tasks=len(tasks),
        skipped=skipped,
        largest_uncovered=sorted(gaps, key=lambda g: -g["max_gap_us"])[:3],
    )
    if callback:
        callback(record, apis, segments, err)
    result["status"] = "aligned"


def load_wave(folder, tp, expected):
    """Keep raw parts for clock calibration. Expose only validated batches."""
    ranks = {}
    audits = []
    item = dict(captured=expected, rank_audit=audits, paired=0, all_recorded_batches_paired=False)
    for rank in range(tp):
        audit = dict(rank=rank)
        audits.append(audit)
        try:
            rec = read(folder / f"rank{rank}" / "boundaries.json")
            good = inspect_rank(rec, rank, audit)
            ranks[rank] = (rec, good)
        except (KeyError, IndexError, ValueError, TypeError, OSError, ArithmeticError) as exc:
            audit["error"] = type(exc).__name__
    if len(ranks) != tp:
        item["status"] = "missing rank, no TP statistics"
        return item, []
    rec, first = ranks[0]
    common = {s: b for s, b in first.items() if all(g.get(s) == b for _, g in ranks.values())}
    item["paired"] = len(common)
    item["all_recorded_batches_paired"] = (
        bool(common) and len(common) == expected and all(a["batches"] == expected for a in audits)
    )
    item["unexplained_steps"] = any(
        a.get("unexplained_holes") or a["outside_batches"] != a.get("execute_only", 0) for a in audits
    )
    mismatches = sorted(set().union(*(g.keys() for _, g in ranks.values())) - common.keys())
    if mismatches:
        item["unpaired_ids"] = mismatches[:12]
    item["paired_only"] = summary(common, rec)
    item["eager_rows_first_16"] = [b["actual"] for b in common.values() if b["route"] == "eager"][:16]
    return item, [dict(r, batches=[g[i] for i in common]) for r, g in ranks.values()]


def check_trace(folder, item, records, do_export=False, callback=None):
    # Export every rank independently, including those after a failed rank.
    for audit in item["rank_audit"]:
        rank = audit["rank"]
        result = {}
        audit["device"] = result
        try:
            device_check(folder / f"rank{rank}", records[rank] if records else None, result, do_export, callback)
        except Exception as exc:
            # Do not include internal file names or paths from arbitrary exporters.
            result["status"] = str(exc) if type(exc) is ValueError else type(exc).__name__


def waves(base, plan):
    if plan["schema"] != "q4_serving_1" or plan["tp"] not in (2, 4, 8):
        raise ValueError("Expected q4_serving_1 and TP2/4/8")
    for run in plan["runs"]:
        c = int(run["c"])
        for wave in ("events", "trace"):
            if wave not in run:
                continue
            folder = base / f"c{c}" / wave
            item, records = load_wave(folder, plan["tp"], run[wave]["captured"])
            if wave == "trace":
                item["requested"] = run[wave]["requested"]
            yield c, wave, folder, item, records


def header(plan):
    return dict(waves={}, **{k: plan.get(k) for k in ("tp", "worker", "versions", "complete")})


def inspect(base, trace=False):
    plan = read(base / "plan.json")
    out = header(plan)
    for c, wave, folder, item, records in waves(base, plan):
        if trace and wave == "trace":
            check_trace(folder, item, records)
        out["waves"][f"c{c}_{wave}"] = item
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--trace", action="store_true", help="Also inspect existing CANN exports")
    args = parser.parse_args()
    print(json.dumps(inspect(args.base, args.trace), ensure_ascii=False, allow_nan=False))
