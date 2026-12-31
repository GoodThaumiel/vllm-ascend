# SPDX-License-Identifier: Apache-2.0
"""Join EngineCore calls to worker host windows, or compare two local B4 V3 runs."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import b4_profile_check as check
import b4_step_gaps as gaps

STAGES = ("schedule", "execute", "grammar", "sample", "wait", "update", "enqueue", "post", "inputs")
LONG_MS = 5


def stats(values):
    xs = sorted(values)
    if not xs:
        return None
    return [round(v, 3) for v in (median(xs), xs[math.ceil(len(xs) * 0.95) - 1], xs[-1])]


def read_calls(raw, pending):
    if raw["schema"] != "q4_engine_1":
        raise ValueError("Unsupported EngineCore schema")
    if raw["pending"] != pending or pending not in (1, 2):
        raise ValueError("Recorded pending differs from plan")
    if raw["dropped"]:
        raise ValueError("Dropped EngineCore spans")
    for k in ("initial_queue", "final_queue"):
        if type(raw[k]) is not int or not 0 <= raw[k] < pending:
            raise ValueError(f"Invalid {k} for pending={pending}")
    calls = defaultdict(list)
    for values in raw["spans"]:
        if len(values) != len(raw["columns"]):
            raise ValueError("Malformed EngineCore span")
        x = dict(zip(raw["columns"], values))
        if x["end_ns"] < x["start_ns"]:
            raise ValueError("Host clock moved backwards")
        calls[x["name"]].append(x)
    return calls


def validate_queue(raw, calls, ids):
    """An already queued future has no observer ID. Require both FIFO observations.

    The pinned EngineCore pops before calling _wait_for_output. No model
    work is submitted between that wait and update_from_output in QR.
    """
    initial, final = raw["initial_queue"], raw["final_queue"]
    expected = [-1] * initial + ids
    received = expected[: len(expected) - final]
    for name in ("wait", "update"):
        if [x["step"] for x in calls[name]] != received:
            raise ValueError(f"Output order or future identity mismatch in {name}")
    # Validate depth against observed submissions, even if the previous
    # wave drains before the first new schedule. Never shift worker IDs.
    depth = initial
    draining = False
    name_col = raw["columns"].index("name")
    depth_col = raw["columns"].index("queued")
    for span in raw["spans"]:
        name, queued = span[name_col], span[depth_col]
        if name not in ("execute", "wait", "update"):
            continue
        if name == "execute":
            if draining or queued != depth or depth >= raw["pending"]:
                raise ValueError("Inconsistent queue at submission")
            depth += 1
        elif name == "wait":
            if draining or depth < 1 or queued != depth - 1:
                raise ValueError("Inconsistent queue at wait")
            depth -= 1
            draining = True
        else:
            if not draining or queued != depth:
                raise ValueError("Inconsistent queue at update")
            draining = False
    if draining or depth != final:
        raise ValueError("Incomplete queue accounting")
    if initial:
        for name in ("wait", "update"):
            calls[name] = calls[name][initial:]
        calls["enqueue"] = [x for x in calls["enqueue"] if x["step"] >= 0]


def join(c, raw, records, pending):
    """Worker and EngineCore share CLOCK_REALTIME on the same host. Never mix device and CPU clocks."""
    calls = read_calls(raw, pending)
    submissions = calls["execute"]
    planned = calls["schedule"]
    ids = list(range(len(planned)))
    if not ids or any([x["step"] for x in calls[k]] != ids for k in ("execute", "schedule")):
        raise ValueError("Engine dispatch IDs do not match schedule order")
    batches = {b["step"]: b for b in records[0]["batches"]}
    if [x["step"] for x in planned if x["rows"]] != list(batches):
        raise ValueError("Worker batch IDs do not match nonempty EngineCore submissions")
    if any((planned[i]["rows"], planned[i]["n"]) != (b["actual"], b["n"]) for i, b in batches.items()):
        raise ValueError("Engine and worker batch sizes differ")
    if [x["step"] for x in calls["sample"]] != list(batches):
        raise ValueError("Unexpected sample order or missing target")
    validate_queue(raw, calls, ids)
    wait_ns = sum(x["end_ns"] - x["start_ns"] for x in calls["wait"])
    wait_cpu_ns = sum(x["cpu_ns"] for x in calls["wait"])
    summary = dict(
        wait_cpu_ms=round(wait_cpu_ns / 1e6, 3),
        wait_wall_ms=round(wait_ns / 1e6, 3),
        dispatches=len(ids),
        empty=len(ids) - len(batches),
        initial_queue=raw["initial_queue"],
        final_queue=raw["final_queue"],
        queued_submissions=sum(x["queued"] > 0 for x in submissions),
        queued_targets=sum(submissions[i]["queued"] == 1 and i - 1 in batches for i in batches),
        max_outstanding=max(x["queued"] + 1 for x in submissions),
        gc_count=len(calls["gc"]),
        stages={},
    )
    if summary["max_outstanding"] > pending:
        raise ValueError("Observed queue exceeds requested cap")
    for name in (*STAGES, "gc"):
        xs = calls[name]
        summary["stages"][name] = dict(
            count=len(xs),
            wall_ms=stats((x["end_ns"] - x["start_ns"]) / 1e6 for x in xs),
            cpu_ms=stats(x["cpu_ns"] / 1e6 for x in xs if x["cpu_ns"] is not None),
        )
    # Use one host window per rank. Slice overlaps with a moving cursor, never
    # add GC to other stages or treat a blocking wait as CPU computation.
    timeline = sorted((x["start_ns"], x["end_ns"], x["name"]) for xs in calls.values() for x in xs)
    rows = []
    for rec in records:
        parts = {(p["step"], p["part"]): p for p in rec["parts"]}
        if rec["steps"] != len(ids) or any((i, "execute") not in parts for i in ids):
            raise ValueError("Missing worker calls including empty steps")
        pos = 0
        for i, b in batches.items():
            if parts[i, "execute"]["start_ns"] < submissions[i]["start_ns"]:
                raise ValueError("Worker started before own submission")
            if i + 1 not in batches:
                continue
            following = batches[i + 1]
            a, z = parts[i, "sample_tokens"], parts[i + 1, "execute"]
            lo, hi = a["end_ns"], z["start_ns"]
            if hi < lo:
                raise ValueError("Overlapping worker calls")
            while pos < len(timeline) and timeline[pos][1] <= lo:
                pos += 1
            overlap = defaultdict(int)
            for j in range(pos, len(timeline)):
                start, end, name = timeline[j]
                if start >= hi:
                    break
                overlap[name] += max(0, min(hi, end) - max(lo, start))
            submit = submissions[i + 1]["start_ns"]
            rows.append(
                dict(
                    c=c,
                    rank=rec["rank"],
                    step=i,
                    n=b["n"],
                    next_n=following["n"],
                    transition=b["phase"] + ">" + following["phase"],
                    route=b["route"],
                    next_route=following["route"],
                    event_ms=z["offset_ms"] - a["offset_ms"] - a["event_ms"],
                    host_ms=(hi - lo) / 1e6,
                    next_submit_ms=(submit - lo) / 1e6,
                    submit_to_worker_ms=(hi - submit) / 1e6,
                    **{k + "_ms": overlap[k] / 1e6 for k in (*STAGES, "gc")},
                )
            )
    summary["transitions"] = transitions(rows)
    return summary, rows


def transitions(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["transition"], r["step"]].append(r)
    groups = defaultdict(list)
    for (name, step), xs in grouped.items():
        rec = {k: median(x[k] for x in xs) for k in xs[0] if k.endswith("_ms")}
        groups[name].append(dict(rec, step=step, n=xs[0]["n"], next_n=xs[0]["next_n"]))
    result = {}
    for name, xs in groups.items():
        long = [x for x in xs if x["event_ms"] >= LONG_MS]
        row = dict(
            count=len(xs),
            event_ms=stats(x["event_ms"] for x in xs),
            host_ms=stats(x["host_ms"] for x in xs),
            ge5=len(long),
            early_submit=sum(x["next_submit_ms"] < 0 for x in xs),
        )
        if long:
            row["long_median_ms"] = {k: round(median(x[k] for x in long), 3) for k in xs[0] if k.endswith("_ms")}
            row["worst"] = {k: round(v, 3) for k, v in max(long, key=lambda x: x["event_ms"]).items()}
        result[name] = row
    return result


def arm(root, plan, run, *, folder=None):
    """Clean, worker and engine observations have independent validity."""
    if folder is None:
        folder = root / f"c{run['c']}/events"
    out = dict(clean=run["clean"], event_e2e_ms=run["events"]["metrics"]["e2e_ms"])
    item, records = check.load_wave(folder, plan["tp"], run["events"]["captured"])
    out["worker_paired"] = item["paired"]
    out["worker_captured"] = item["captured"]
    workers_ok = item["all_recorded_batches_paired"] and not item.get("unexplained_steps")
    if workers_ok:
        # This metric uses only the recorded worker clocks. Keep its scope
        # explicit, even when a separate host join cannot be validated.
        out["worker_decode_full"] = gaps.analyse(records, False).get("decode.F>decode.F")
    try:
        raw = check.read(folder / "engine.json")
        out["recording"] = {k: raw.get(k) for k in ("schema", "pending", "initial_queue", "final_queue", "dropped")}
        if not workers_ok:
            raise ValueError("Unpaired worker records")
        summary, _ = join(run["c"], raw, records, plan["pending"])
    except (OSError, KeyError, ValueError, TypeError, IndexError, ArithmeticError) as exc:
        out["engine_status"] = "unpaired"
        out["engine_error"] = str(exc) if type(exc) is ValueError else type(exc).__name__
        return out
    out.update(
        engine_status="boundary_recovered" if summary["initial_queue"] else "paired",
        dispatches=summary["dispatches"],
        wait_cpu_ms=summary["wait_cpu_ms"],
        wait_wall_ms=summary["wait_wall_ms"],
        queued=summary["queued_submissions"],
        queued_targets=summary["queued_targets"],
        empty=summary["empty"],
        gc_count=summary["gc_count"],
        peak=summary["max_outstanding"],
        final_queue=summary["final_queue"],
        decode=summary["transitions"].get("decode>decode"),
        thread_cpu_p95_ms={k: v["cpu_ms"][1] for k, v in summary["stages"].items() if v["cpu_ms"]},
        stages_p95_ms={k: v["wall_ms"][1] for k, v in summary["stages"].items() if v["count"]},
    )
    return out


def compare(before, after):
    plans = [check.read(root / "plan.json") for root in (before, after)]
    a, b = plans
    keys = ("tp", "input_sha256", "model", "mtp", "dtype", "versions", "worker", "devices", "concurrency")
    if (
        any(a[k] != b[k] for k in keys)
        or [p["pending"] for p in plans] != [1, 2]
        or not all(
            p["engine_probe"] and p["complete"] and p["concurrency"] == [r["c"] for r in p["runs"]] for p in plans
        )
    ):
        raise ValueError("Use completed matching runs in pending=1 then pending=2 order")
    result = dict(schema="q4_pending_1", tp=a["tp"], worker=a["worker"], versions=a["versions"], runs=[])
    for left, right in zip(a["runs"], b["runs"]):
        c = left["c"]
        pairs = [check.read(root / f"c{c}/clean_local.json") for root in (before, after)]
        if any(len(p) != run["requests"] for p, run in zip(pairs, (left, right))):
            raise ValueError("Wrong clean sample count")
        if len(pairs[0]) != len(pairs[1]):
            raise ValueError("Different request counts")
        zipped = list(zip(*pairs))
        if not zipped or any(
            x["i"] != i or y["i"] != i or (x["cap"], x["n"]) != (y["cap"], y["n"]) for i, (x, y) in enumerate(zipped)
        ):
            raise ValueError("Mismatched input order, token count or output cap")
        row = dict(
            c=c,
            n=len(zipped),
            equal={k: sum(x[k] == y[k] for x, y in zipped) for k in ("digest", "out", "finish", "cached")},
            same_valid_intent=sum(x["intent"] is not None and x["intent"] == y["intent"] for x, y in zipped),
        )
        row["clean_change_pct"] = round(100 * (right["clean"]["e2e_ms"] / left["clean"]["e2e_ms"] - 1), 2)
        for root, plan, run in zip((before, after), plans, (left, right)):
            row["p" + str(plan["pending"])] = arm(root, plan, run)
        result["runs"].append(row)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pending1", type=Path)
    p.add_argument("pending2", type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.pending1, args.pending2), ensure_ascii=False, allow_nan=False))
