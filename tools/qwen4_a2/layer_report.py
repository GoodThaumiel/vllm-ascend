# SPDX-License-Identifier: Apache-2.0
"""Aggregate matching scheduled shapes, distinguish measurements from depth estimates."""

import csv
import json
import statistics as st
import zipfile
from collections import Counter, defaultdict

from export_layers import export
from layer_trace import extract


def phase(row, c):
    if row["pre"]:
        return "prefill" if row["pre"] == row["n"] else "mix"
    if row["n"] == c and row["verify"] == 3 * c and row["m"] == 4 * c and all(x[1] == 4 for x in row["shape"]):
        return "decode"
    return "partial"


def signature(row):
    return (row["m"], row["pad"], row["verify"], tuple(sorted(x[1] for x in row["shape"])))


def reference(label):
    # Aggregate 910C TP2, 8 x 4096 cold, MNBT 8192, 40 target layers, MTP3.
    shapes = {
        "prefill": [[3840], [256, 3840, 3840]],
        "mix": [
            [4, 256, 256, 3200, 3840],
            [4, 4, 4, 256, 640, 3200, 3840],
            [4, 4, 4, 4, 256, 256, 640],
            [4, 4, 4, 4, 4, 4, 256, 3840],
            [4, 4, 4, 4, 4, 4, 4, 256],
        ],
        "decode": [[4] * 8],
    }
    keys = [(sum(seq), sum(seq), 3 * seq.count(4), tuple(seq)) for seq in shapes[label]]
    baseline = {"prefill": (345.250, 8.989, 13.930), "mix": (344.215, 51.535, 10.053), "decode": (41.904, 3.701, 0.282)}
    return keys, dict(zip(("worker_ms", "wait_ms", "transit_ms"), baseline[label]))


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        if not rows:
            return
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def project(values):
    if 40 in values:
        return values[40]
    if set(values) != {4, 12} or values[12] < values[4]:
        return None
    return values[4] + 4.5 * (values[12] - values[4])


def percentage(b, a):
    return (b / a - 1) * 100 if b is not None and a else None


def profile_rows(path, depth, tp):
    length_part, batch_part, mode = path.name.split("_")
    if not (length_part.startswith("l") and batch_part.startswith("c") and mode in ("s0", "s1")):
        raise ValueError(f"Unexpected profile name: {path.name}")
    if not (length_part[1:].isdecimal() and batch_part[1:].isdecimal()):
        raise ValueError(f"Invalid length or batch: {path.name}")
    length, c, stagger = int(length_part[1:]), int(batch_part[1:]), int(mode[1])
    steps, ranks = extract(path, depth, tp)
    rows = []
    first_decode = True
    for step, meta in enumerate(steps):
        transition = phase(meta, c) == "decode" and first_decode
        if transition:
            first_decode = False
        for rank, values in sorted(ranks.items()):
            rows.append(
                dict(
                    depth=depth,
                    length=length,
                    c=c,
                    stagger=stagger,
                    step=step,
                    rank=rank,
                    phase=phase(meta, c),
                    transition=transition,
                    spec=str(signature(meta)),
                    **values[step],
                )
            )
    return rows


def grouped_profiles(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["transition"] or (r["stagger"] and r["phase"] != "mix"):
            continue
        groups[r["depth"], r["length"], r["c"], r["phase"], r["spec"]].append(r)
    return groups


def report(out):
    plan = json.loads((out / "plan.json").read_text())
    tp = plan["tp"]
    folder = out / "summary"
    folder.mkdir(exist_ok=True)
    (folder / "plan.json").write_text(json.dumps(plan, indent=2))
    timing = defaultdict(list)
    raw = []
    trace = []
    errors = []
    for d in plan["depths"]:
        base = out / f"d{d}"
        for line in (base / "events.jsonl").read_text().splitlines():
            wave = json.loads(line)
            c, length = wave["c"], wave["length"]
            for i, r in enumerate(wave["rows"]):
                label = phase(r, c)
                record = dict(
                    depth=d,
                    length=length,
                    c=c,
                    phase=label,
                    step=i,
                    stagger=wave["stagger"],
                    rep=wave["rep"],
                    spec=str(signature(r)),
                    context=r["context"],
                    worker_ms=max(r["worker_ms"]),
                    forward_ms=max(r["forward_ms"]),
                )
                raw.append(record)
                if not wave["stagger"] or label == "mix":
                    timing[d, length, c, label, record["spec"]].append(record)
        for session in sorted(base.glob("profiles/*/steps.json")):
            try:
                trace.extend(profile_rows(session.parent, d, tp))
            except (KeyError, ValueError, IndexError, TypeError, OSError) as e:
                print("Trace mismatch", session.parent.name, str(e), flush=True)
                errors.append(f"d{d}/{session.parent.name} {type(e).__name__}")
    write_table(folder / "timing.csv", raw)
    write_table(folder / "communication.csv", trace)
    prof = grouped_profiles(trace)
    metrics = {
        "worker_ms": timing,
        "forward_ms": timing,
        "wait_ms": prof,
        "transit_ms": prof,
        "synchronization_ms": prof,
        "ar_wait_ms": prof,
        "ag_wait_ms": prof,
        "ar_transit_ms": prof,
        "ag_transit_ms": prof,
        "first_two_ar_wait_ms": prof,
        "gmm_ms": prof,
        "textgr_ms": prof,
    }
    rows = []
    for length in plan["lengths"]:
        for c in plan["batches"]:
            for label in ["prefill", "mix", "decode"]:
                row = dict(
                    tp=tp, length=length, c=c, phase=label, kind="measured" if plan["depths"] == [40] else "estimated"
                )
                rows.append(row)
                if label == "mix" and c == 1:
                    row["status"] = "not_applicable"
                    continue
                group = (length, c, label)
                by_depth = {
                    d: Counter({k[-1]: len(v) for k, v in timing.items() if k[:4] == (d, *group)})
                    for d in plan["depths"]
                }
                for d, counts in by_depth.items():
                    row[f"d{d}_steps"] = sum(counts.values())
                deepest = plan["depths"][-1]
                counts = by_depth[deepest]
                if not counts:
                    row["status"] = "missing_stage"
                    continue
                weights = {k: v / sum(counts.values()) for k, v in sorted(counts.items())}
                row["shapes"] = json.dumps(weights, sort_keys=True)
                row["context"] = st.mean(x["context"] for shape in weights for x in timing[(deepest, *group, shape)])
                ref_shapes, baseline = reference(label)
                matched = (
                    plan["preset"] == "reference"
                    and group[:2] == (4096, 8)
                    and set(weights) == set(map(str, ref_shapes))
                    and len(set(counts.values())) == 1
                )
                row["reference_match"] = matched
                for metric, book in metrics.items():
                    values = {}
                    for d in plan["depths"]:
                        parts = []
                        for shape, weight in weights.items():
                            samples = book.get((d, *group, shape), [])
                            if not samples or any(metric not in s for s in samples):
                                break
                            parts.append(weight * st.mean(x[metric] for x in samples))
                        else:
                            values[d] = sum(parts)
                            row[f"d{d}_{metric}"] = values[d]
                    estimate = project(values)
                    row["target_" + metric] = estimate
                    if matched and metric in baseline:
                        row["ref_" + metric] = baseline[metric]
                        row["vs_ref_" + metric + "_pct"] = percentage(estimate, baseline[metric])
                complete = all(len(v) and set(v) == set(counts) for v in by_depth.values())
                if not complete:
                    row["status"] = "different_shapes"
                    for key in row:
                        if key.startswith(("target_", "vs_ref_")):
                            row[key] = None
                elif row["target_worker_ms"] is None:
                    row["status"] = "unstable_depth"
                elif min(row[f"d{d}_steps"] for d in plan["depths"]) < plan["repeats"]:
                    row["status"] = "low_samples"
                else:
                    row["status"] = "ok"
    for row in rows:
        if row.get("status") == "not_applicable":
            continue
        expected = plan["trace"] == "all" or (
            plan["trace"] == "focus" and (row["length"], row["c"]) in ((4096, 8), (4096, 32))
        )
        if not expected:
            row["trace_status"] = "not_requested"
        elif not all(f"d{depth}_wait_ms" in row for depth in plan["depths"]):
            row["trace_status"] = "missing_or_unmatched"
        elif row.get("target_wait_ms") is None or row.get("target_transit_ms") is None:
            row["trace_status"] = "unprojected"
        else:
            row["trace_status"] = "ok"
    write_table(folder / "stages.csv", rows)
    (folder / "trace_errors.txt").write_text("\n".join(errors))
    print(
        "Stage results",
        folder,
        "status",
        dict(Counter(r["status"] for r in rows)),
        "trace errors",
        len(errors),
        flush=True,
    )
    if errors:
        print(errors[0], flush=True)


def combine(root, groups):
    pairs = defaultdict(dict)
    for tp in groups:
        source = root / f"tp{tp}" / "summary" / "stages.csv"
        with source.open() as f:
            for row in csv.DictReader(f):
                pairs[row["length"], row["c"], row["phase"]][tp] = row
    result = []
    for (length, c, label), by_tp in pairs.items():
        r = dict(length=length, c=c, phase=label)
        ok = (
            len(by_tp) == 2
            and all(x["status"] == "ok" for x in by_tp.values())
            and by_tp[4]["shapes"] == by_tp[8]["shapes"]
            and by_tp[4]["kind"] == by_tp[8]["kind"]
        )
        r["shape_matched"] = ok
        for tp, x in by_tp.items():
            for k, v in x.items():
                if k.startswith(("target_", "vs_ref_", "ref_", "d4_", "d12_")) or k in (
                    "status",
                    "kind",
                    "reference_match",
                    "context",
                    "trace_status",
                ):
                    r[f"tp{tp}_{k}"] = v
        if ok:
            for k in ["worker_ms", "forward_ms", "wait_ms", "transit_ms", "ar_wait_ms", "ag_wait_ms"]:
                for depth in ("target_", "d4_", "d12_"):
                    a, b = (by_tp[t].get(depth + k) for t in (4, 8))
                    if a and b:
                        prefix = "" if depth == "target_" else depth
                        r["tp8_vs_tp4_" + prefix + k + "_pct"] = percentage(float(b), float(a))
        result.append(r)
    write_table(root / "comparison.csv", result)
    with zipfile.ZipFile(root / "summary.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.write(root / "comparison.csv", "comparison.csv")
        for tp in groups:
            for name in ["plan.json", "timing.csv", "communication.csv", "stages.csv", "trace_errors.txt"]:
                p = root / f"tp{tp}" / "summary" / name
                bundle.write(p, p.relative_to(root))
    print("Summary:", root / "summary.zip", flush=True)
    export(root, groups)
