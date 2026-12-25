# SPDX-License-Identifier: Apache-2.0
"""Read existing Qwen4 layer profiles on CPU. All exported durations and offsets are ms."""

import argparse
import csv
import json
import os
import sqlite3
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import mean


@dataclass
class Op:
    start: int
    end: int
    kind: str
    name: str
    comm: bool
    tokens: int
    shapes: str


def vocab_shape(value):
    size, _, hidden = value.partition(",")
    return hidden == "2048" and size.isdigit() and int(size) >= 30000


def kernels(path):
    events = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            kind = row["Type"]
            duration = int(Decimal(row["Duration(us)"]) * 1000)
            if duration <= 0 or kind.endswith("AicpuKernel"):
                continue
            start = int(Decimal(row["Start Time(us)"]) * 1000)
            shapes = row["Input Shapes"].strip('"')
            tokens = 0
            if kind == "GatherV2":
                shape, _, rest = shapes.partition(";")
                count = rest.split(";")[0]
                if vocab_shape(shape) and count.isdigit():
                    tokens = int(count)
            events.append(
                Op(
                    start,
                    start + duration,
                    kind,
                    row["Name"],
                    row["Accelerator Core"] == "COMMUNICATION",
                    tokens,
                    shapes,
                )
            )
    return sorted(events, key=lambda x: x.start)


def anchors(events, depth, steps):
    indices = [i for i, x in enumerate(events) if x.tokens]
    main = [
        a
        for a, b in zip(indices, indices[1:] + [len(events)])
        if sum(x.kind.lower().startswith("groupedmatmul") for x in events[a:b]) >= 2 * depth
    ]
    if len(main) != len(steps) or any(events[a].tokens not in (s["m"], s["pad"]) for a, s in zip(main, steps)):
        raise ValueError("backbone anchor mismatch")
    return main


def full(s, c):
    return (
        not s["pre"]
        and s["n"] == c
        and s["verify"] == 3 * c
        and s["m"] == 4 * c
        and len(s["shape"]) == c
        and all(not p and n == 4 for p, n in s["shape"])
    )


def database(folder):
    dbs = list(folder.glob("ascend_pytorch_profiler*.db"))
    if len(dbs) != 1:
        return {}, [], {}, [], "db_missing_or_ambiguous"
    marks = defaultdict(list)
    copies = []
    graphs = []
    launches = {}
    with closing(sqlite3.connect(dbs[0].resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        for t, end, stream, kind in db.execute("""SELECT startNs,endNs,streamId,value FROM TASK
         JOIN STRING_IDS ON id=taskType
         WHERE value IN ('EVENT RECORD','MEMCPY_ASYNC','MODEL_EXECUTE') ORDER BY startNs"""):
            if kind == "EVENT RECORD":
                marks[stream].append(t)
            elif kind == "MODEL_EXECUTE":
                graphs.append(t)
            else:
                copies.append((t, end))
        try:
            for start, launch in db.execute("""SELECT t.startNs,MAX(c.startNs) FROM TASK t
                 JOIN CANN_API c ON t.connectionId=c.connectionId JOIN STRING_IDS s ON c.name=s.id
                 WHERE s.value IN ('launch','aclrtLaunchKernelWithHostArgs','aclrtMemcpyAsync')
                 AND c.startNs <= t.startNs GROUP BY t.startNs"""):
                launches[start] = launch
        except sqlite3.Error:
            return marks, copies, {}, graphs, "no_launch_map"
    return marks, copies, launches, graphs, "ok"


def bounds(marks, left, embed, mid_min, mid_max, right, forward, worker):
    # Match the three same-stream records emitted by LayerTiming using both
    # independently measured durations. Do not silently choose among close ties.
    f, w = round(forward * 1e6), round(worker * 1e6)
    candidates = set()
    for times in marks.values():
        for start in times[bisect_left(times, left) : bisect_left(times, embed)]:

            def nearby(offset, times=times, start=start):
                target = start + offset
                j = bisect_left(times, target)
                return times[max(0, j - 1) : j + 1]

            for mid in nearby(f):
                for end in nearby(w):
                    err = max(abs(mid - start - f), abs(end - start - w))
                    if err <= 2500 and mid_min <= mid <= mid_max and mid < end < right:
                        candidates.add((err, start, mid, end))
    if not candidates:
        return None
    best = sorted(candidates)
    if any(max(abs(x - y) for x, y in zip(other[1:], best[0][1:])) > 5000 for other in best[1:]):
        return None
    return best[0]


def gaps(a, b, ops, copies, launches):
    # Union across streams. "Uncovered" means absent from these task classes.
    intervals = [(x.start, x.end, x.kind) for x in ops if x.start < b and x.end > a]
    intervals.extend((t, e, "copy") for t, e in copies if t < b and e > a)
    cursor = a
    lost = Counter()
    late = 0
    mapped = 0
    for t, e, name in sorted(intervals + [(b, b, "end")]):
        if t > cursor:
            lost[name] += t - cursor
            if t in launches and name != "end":
                mapped += t - cursor
                late += max(0, min(t, launches[t]) - cursor)
        cursor = max(cursor, e)
    return sum(lost.values()), late, mapped, lost


def one_step(segment, prior, right, s, rank, depth, comm, db):
    """Keep collective evidence even when the optional device event triple cannot be reconstructed."""
    marks, copies, launches, graphs, _ = db
    start = segment[0].start
    collect = [x for x in segment if x.comm]
    if len(collect) < 2 or any(x.kind != "hcom_allReduce_" for x in collect[:2]):
        raise ValueError("first two collectives are not AllReduce")
    ar1, ar2 = collect[:2]
    ar = []
    for op in (ar1, ar2):
        info = comm[op.name]["Communication Time Info"]
        ar.append(
            dict(
                at=op.start,
                done=op.end,
                wait=info["Wait Time(ms)"],
                sync=info["Synchronization Time(ms)"],
                transit=info["Transit Time(ms)"],
                elapsed=info["Elapse Time(ms)"],
            )
        )
    data = {
        "event_fwd": s["forward_ms"][rank],
        "event_worker": s["worker_ms"][rank],
        "interval": (right - start) / 1e6,
        "embed_to_ar1": (ar1.start - start) / 1e6,
        "ar1_to_ar2": (ar2.start - ar1.end) / 1e6,
        "ar1_span": (ar1.end - ar1.start) / 1e6,
        "ar2_span": (ar2.end - ar2.start) / 1e6,
    }
    for i, item in enumerate(ar, 1):
        for k in ("wait", "sync", "transit", "elapsed"):
            data[f"ar{i}_{k}"] = item[k]
    data["wait"] = sum(comm[x.name]["Communication Time Info"]["Wait Time(ms)"] for x in collect)
    data["transit"] = sum(comm[x.name]["Communication Time Info"]["Transit Time(ms)"] for x in collect)
    data["calls"] = len(collect)
    data["ar_bridge_gap"] = gaps(ar1.end, ar2.start, segment, copies, launches)[0] / 1e6
    graph = next((t for t in graphs if ar1.end <= t <= ar2.start), None)
    if graph:
        data["ar1_end_to_graph"] = (graph - ar1.end) / 1e6
        data["graph_to_ar2"] = (ar2.start - graph) / 1e6
    tg = [x for x in segment if x.kind in ("tgr_work", "TextGatedResidual")]
    gm = [x for x in segment if x.kind.lower().startswith("groupedmatmul")]
    if len(gm) < 2 * depth:
        raise ValueError("incomplete backbone GMM")
    last = gm[2 * depth - 1].end
    data["ar2_end_to_last_gmm"] = (last - ar2.end) / 1e6
    head = next((x for x in collect if x.kind == "hcom_allGather_" and x.start >= last), None)
    mtp = [x.start for x in segment[1:] if x.tokens and x.start >= last]
    layers = []
    if len(tg) >= 2 * depth + 1 and all(
        tg[2 * i].start <= gm[2 * i].start < gm[2 * i + 1].end <= tg[2 * i + 2].start for i in range(depth)
    ):
        layers = [(tg[i + 2].start - tg[i].start) / 1e6 for i in range(0, 2 * depth, 2)]
        data["layers"] = sum(layers)
        data["embed_to_tgr"] = (tg[0].start - start) / 1e6
    if len(mtp) == 3:
        for i, (a, b) in enumerate(zip(mtp, mtp[1:]), 1):
            data[f"draft{i}"] = (b - a) / 1e6
    upper = min([right, *mtp, *([head.start] if head else [])])
    logits = next(
        (
            x
            for x in segment
            if last <= x.start < upper
            and x.kind.startswith("MatMul")
            and any(vocab_shape(v) for v in x.shapes.split(";")[1:])
        ),
        None,
    )
    if logits:
        upper = logits.start
    hit = bounds(marks, prior[0].start, start, last, upper, right, data["event_fwd"], data["event_worker"])
    row = dict(
        v=data,
        ar=ar,
        layers=layers,
        embed=start,
        before=[x.kind for x in segment if x.start < ar2.start and x.end > ar1.end],
        pre_gaps={},
        top={},
        matched=False,
    )
    if hit is None:
        return row
    err, entry, mid, end = hit
    row.update(matched=True, entry=entry, err_ns=err)
    data.update(
        pre_embed=(start - entry) / 1e6,
        ar2_end_to_fwd=(mid - ar2.end) / 1e6,
        last_gmm_to_fwd=(mid - last) / 1e6,
        fwd_to_worker=(end - mid) / 1e6,
        models=sum(entry <= x < mid for x in graphs),
    )
    prep = [x for x in prior if entry <= x.start < start]
    gdn = [x for x in prep if x.kind == "_prepare_gdn_kernel"]
    qsa = [x for x in prep if x.kind == "_prepare_qsa_lengths_kernel"]
    if gdn and qsa and gdn[0].start < qsa[0].start:
        data.update(
            entry_to_gdn=(gdn[0].start - entry) / 1e6,
            gdn_to_qsa=(qsa[0].start - gdn[0].start) / 1e6,
            qsa_to_embed=(start - qsa[0].start) / 1e6,
        )
    if layers:
        data["final_to_fwd"] = (mid - tg[2 * depth].start) / 1e6
    if len(mtp) == 3 and mid < mtp[0] and mtp[2] < end:
        data.update(fwd_to_draft=(mtp[0] - mid) / 1e6, draft3_tail=(end - mtp[2]) / 1e6)
        if head and head.end <= mtp[0]:
            data.update(fwd_to_logits_ag_end=(head.end - mid) / 1e6, ag_end_to_draft=(mtp[0] - head.end) / 1e6)
    pre, late, mapped, lost = gaps(entry, start, prior, copies, launches)
    data.update(
        pre_gap=pre / 1e6,
        pre_before_launch=late / 1e6,
        pre_gap_mapped=mapped / 1e6,
        fwd_gap=gaps(entry, mid, prior + segment, copies, launches)[0] / 1e6,
    )
    row["pre_gaps"] = {k: v / 1e6 for k, v in lost.items()}
    cost = Counter()
    for op in prior + segment:
        if op.start >= entry and op.end <= mid and not op.comm:
            cost[op.kind] += (op.end - op.start) / 1e6
    row["top"] = dict(cost)
    return row


def rank_steps(folder, depth, steps, selected, rank):
    events = kernels(folder / "kernel_details.csv")
    main = anchors(events, depth, steps)
    raw = json.loads((folder / "communication.json").read_text())["step"]["collective"]
    comm = {name.split("@")[0]: info for name, info in raw.items()}
    if len(comm) != len(raw):
        raise ValueError("ambiguous collective name")
    try:
        db = database(folder)
    except sqlite3.Error:
        db = ({}, [], {}, [], "db_unsupported")
    results = []
    for i in selected:
        p, a, b = main[i - 1 : i + 2]
        results.append(one_step(events[a:b], events[p:a], events[b].start, steps[i], rank, depth, comm, db))
    return results, db[-1]


def relative(group):
    # Time offsets are meaningful only if profiler clocks agree across ranks.
    for key in ("entry", "embed"):
        if all(key in r for r in group):
            base = min(r[key] for r in group)
            for r in group:
                r["v"][key + "_offset"] = (r[key] - base) / 1e6
    out = {}
    for key in ("entry", "embed"):
        if all(key in r for r in group):
            out[key + "_spread"] = max(r["v"][key + "_offset"] for r in group)
    for i in range(2):
        ops = [r["ar"][i] for r in group]
        start = min(x["at"] for x in ops)
        latest = max(x["at"] for x in ops)
        finish = min(x["done"] for x in ops)
        prefix = f"ar{i + 1}_"
        out[prefix + "start_spread"] = (latest - start) / 1e6
        out[prefix + "end_spread"] = (max(x["done"] for x in ops) - finish) / 1e6
        out[prefix + "late_ranks"] = [rank for rank, x in enumerate(ops) if x["at"] == latest]
        residual = []
        for r, x in zip(group, ops):
            r["v"][prefix + "offset"] = (x["at"] - start) / 1e6
            r["v"][prefix + "end_offset"] = (x["done"] - finish) / 1e6
            residual.append(abs(x["wait"] - (latest - x["at"]) / 1e6))
        out[prefix + "arrival_wait_mae"] = mean(residual)
    return out


def avg(rows):
    keys = set.intersection(*(set(r) for r in rows))
    return {k: mean(r[k] for r in rows) for k in sorted(keys)}


def top(rows, key, limit):
    if not all(r["matched"] for r in rows):
        return {}
    c = Counter()
    for r in rows:
        c.update(r[key])
    return {k: v / len(rows) for k, v in c.most_common(limit)}


def summarize(path, tp, depth, length, c):
    steps = json.loads((path / "steps.json").read_text())
    if any(len(s[k]) != tp for s in steps for k in ("forward_ms", "worker_ms")):
        raise ValueError("step timing rank count mismatch")
    selected = [i for i, s in enumerate(steps[:-1]) if full(s, c)][1:]
    if not selected:
        raise ValueError("no steady full decode")
    by_rank = {}
    db = {}
    for folder in sorted(path.glob("*ascend_pt")):
        label = folder.name.partition("_rank")[2].partition("_")[0]
        if not label.isdigit() or int(label) >= tp:
            raise ValueError("invalid rank folder")
        rank = int(label)
        if rank in by_rank:
            raise ValueError("duplicate rank")
        by_rank[rank], db[rank] = rank_steps(folder / "ASCEND_PROFILER_OUTPUT", depth, steps, selected, rank)
    if sorted(by_rank) != list(range(tp)):
        raise ValueError("missing rank")
    records = []
    spread = []
    lead = []
    for j, i in enumerate(selected):
        group = [by_rank[r][j] for r in range(tp)]
        spread.append(relative(group))
        lead.append(max(group, key=lambda x: x["v"]["event_fwd"])["v"])
        for rank, row in enumerate(group):
            records.append(
                dict(step=i, rank=rank, **{k: v for k, v in row.items() if k not in ("entry", "embed", "ar")})
            )
    values = [r["v"] for r in records]
    skew = avg([{k: v for k, v in s.items() if not k.endswith("_ranks")} for s in spread])
    ranks = []
    for i in range(tp):
        v = avg([r["v"] for r in by_rank[i]])
        ranks.append([v.get(k) for k in rank_keys()])
    info = dict(
        length=length,
        c=c,
        depth=depth,
        steps=selected,
        db=[db[r] for r in range(tp)],
        matched=sum(x["matched"] for x in records),
        max_err_ns=max((x["err_ns"] for x in records if "err_ns" in x), default=None),
        pad=sorted({steps[i]["pad"] for i in selected}),
        context=mean(steps[i]["context"] for i in selected),
        mean=avg(values),
        skew=skew,
        late=[[s["ar1_late_ranks"], s["ar2_late_ranks"]] for s in spread],
        ranks=ranks,
        layers=[mean(col) for col in zip(*(r["layers"] for r in records))],
        gaps=top(records, "pre_gaps", 6),
        ops=top(records, "top", 7),
    )
    info["max_fwd_rank"] = {
        k: v
        for k, v in avg(lead).items()
        if k
        in ("event_fwd", "pre_embed", "embed_to_ar1", "ar1_span", "ar1_to_ar2", "ar2_span", "ar2_end_to_fwd", "fwd_gap")
    }
    return info, dict(rows=records, spread=spread)


def rank_keys():
    return [
        "entry_offset",
        "pre_embed",
        "embed_offset",
        "ar1_offset",
        "ar1_wait",
        "ar1_sync",
        "ar1_transit",
        "ar1_end_offset",
        "ar1_to_ar2",
        "ar1_end_to_graph",
        "ar2_offset",
        "ar2_wait",
        "ar2_sync",
        "ar2_transit",
        "ar2_end_offset",
    ]


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return round(x, 5) if isinstance(x, float) else x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Output root containing tp2/, tp4/ or tp8/")
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--batches", type=int, nargs="+", default=[8, 32])
    p.add_argument("--out", type=Path, help="New directory. Defaults to ROOT/decode_timeline")
    args = p.parse_args()
    os.umask(0o077)
    dest = args.out or args.root / "decode_timeline"
    groups = sorted(args.root.glob("tp[248]/plan.json"))
    if not groups:
        p.error("Expected tpN/plan.json under result root, not summary.zip")
    dest.mkdir(parents=True, exist_ok=False)
    errors = 0
    for file in groups:
        plan = json.loads(file.read_text())
        tp = plan["tp"]
        if file.parent.name != f"tp{tp}":
            raise ValueError("TP mismatch")
        meta = {k: plan[k] for k in ("tp", "depths", "preset", "repeats", "steps", "config_sha256")}
        meta["input_seed"] = plan.get("input_seed", 20261225)
        report = dict(schema="decode_timeline_1", plan=meta, rank_columns=rank_keys(), cases=[], errors=[])
        details = []
        for depth in plan["depths"]:
            for c in args.batches:
                length = args.length
                base = file.parent / f"d{depth}"
                path = base / "profiles" / f"l{length}_c{c}_s0"
                try:
                    info, detail = summarize(path, tp, depth, length, c)
                    timing = [
                        r
                        for w in map(json.loads, (base / "events.jsonl").read_text().splitlines())
                        if (w["length"], w["c"], w["stagger"]) == (length, c, False)
                        for r in w["rows"]
                        if full(r, c)
                    ]
                    if timing:
                        info["unprofiled"] = {k: mean(max(r[k]) for r in timing) for k in ("forward_ms", "worker_ms")}
                        info["unprofiled"]["steps"] = len(timing)
                    report["cases"].append(info)
                    details.append(dict(depth=depth, length=length, c=c, **detail))
                    print(
                        file.parent.name,
                        path.name,
                        depth,
                        "matched",
                        info["matched"],
                        "/",
                        len(detail["rows"]),
                        info["db"],
                        flush=True,
                    )
                    if info["matched"] != len(detail["rows"]):
                        errors += 1
                except (OSError, ValueError, KeyError, TypeError, IndexError, sqlite3.Error) as exc:
                    errors += 1
                    print(path, type(exc).__name__, str(exc), flush=True)
                    report["errors"].append([depth, length, c, type(exc).__name__])
        for prefix, data in (("decode", report), ("detail", details)):
            out = dest / f"{prefix}_tp{tp}.json"
            out.write_text(json.dumps(rounded(data), allow_nan=False, separators=(",", ":")) + "\n")
            print(out, out.stat().st_size, "bytes")
    if errors:
        raise SystemExit("Partial results. See errors, db and matched fields. Do not impute missing intervals.")


if __name__ == "__main__":
    main()
