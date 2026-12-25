# SPDX-License-Identifier: Apache-2.0
"""Correlate Qwen4 decode device milestones with PyTorch and CANN CPU traces, offline."""

import argparse
import json
import os
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from decode_timeline import full, rank_steps, rounded


@dataclass(frozen=True)
class Call:
    start: int
    end: int
    thread: int
    name: str
    kind: str
    link: int | None


def single(items, label):
    items = list(items)
    if len(items) != 1:
        raise ValueError(f"{label}: expected one, got {len(items)}")
    return items[0]


def load_calls(db):
    calls = []
    links = defaultdict(list)
    for i, j in db.execute("SELECT id,connectionId FROM CONNECTION_IDS"):
        links[i].append(j)
    for table, kind in (("CANN_API", "api"), ("PYTORCH_API", "op")):
        for a, b, tid, name, link in db.execute(
            f"""SELECT startNs,endNs,globalTid,value,connectionId FROM {table}
            JOIN STRING_IDS ON name=id"""
        ):
            cat = kind
            if kind == "op" and name.startswith(("Enqueue@", "Dequeue@")):
                cat = "enq" if name.startswith("Enqueue@") else "deq"
                name = name.partition("@")[2]
                link = links[link][0] if len(links[link]) == 1 else None
            calls.append(Call(int(a), int(b), tid, name, cat, link))
    return sorted(calls, key=lambda x: x.start)


class Trace:
    def __init__(self, db):
        self.calls = load_calls(db)
        self.threads = defaultdict(list)
        self.runtime = defaultdict(list)
        self.queues = defaultdict(list)
        self.dequeues = defaultdict(list)
        for x in self.calls:
            self.threads[x.thread].append(x)
            if x.kind == "api":
                self.runtime[x.link].append(x)
            if x.kind in ("enq", "deq") and x.link is not None:
                self.queues[x.link].append(x)
            if x.kind == "deq":
                self.dequeues[x.thread].append(x)
        self.tasks = defaultdict(list)
        for start, link, name in db.execute("""SELECT t.startNs,t.connectionId,s.value FROM TASK t
              JOIN STRING_IDS s ON t.taskType=s.id WHERE s.value IN ('EVENT RECORD','MODEL_EXECUTE')
              UNION ALL SELECT t.startNs,t.connectionId,s.value FROM TASK t
              JOIN COMPUTE_TASK_INFO c ON t.globalTaskId=c.globalTaskId JOIN STRING_IDS s ON c.opType=s.id
              WHERE s.value IN ('GatherV2','_prepare_gdn_kernel','_prepare_qsa_lengths_kernel')"""):
            self.tasks[name].append((start, link))
        for tasks in self.tasks.values():
            tasks.sort()

    def chain(self, task, direct=False):
        """Follow TASK → CANN_API → enclosing dequeue → linked enqueue on the producer."""
        ts, link = task
        api = single(self.runtime[link], "device to CANN")
        if direct:
            return ts, api, api
        outer = single((x for x in self.dequeues[api.thread] if x.start <= api.start < x.end), "CANN to dequeue")
        enqueue = single((x for x in self.queues[outer.link] if x.kind == "enq" and x.name == outer.name), "queue pair")
        return ts, api, enqueue

    def markers(self, row):
        entry, embed = row["entry"], row["embed"]
        ar1, ar2 = row["ar"]

        def first(kind):
            return next((p for p in self.tasks[kind] if entry <= p[0] < embed), None)

        def exact(kind, time):
            return single((p for p in self.tasks[kind] if p[0] == time), kind)

        gdn = first("_prepare_gdn_kernel")
        qsa = first("_prepare_qsa_lengths_kernel")
        if not gdn or not qsa:
            raise ValueError("missing input preparation anchor")
        graph = single((p for p in self.tasks["MODEL_EXECUTE"] if ar1["done"] <= p[0] <= ar2["at"]), "graph")
        chains = {
            "entry": self.chain(exact("EVENT RECORD", entry)),
            "gdn": self.chain(gdn),
            "qsa": self.chain(qsa),
            "embed": self.chain(exact("GatherV2", embed)),
            "graph": self.chain(graph, True),
        }
        if chains["entry"][1].name != "aclrtRecordEvent":
            raise ValueError("unexpected record API")
        tid = chains["entry"][2].thread
        dispatch = chains["gdn"][1].thread
        if tid == dispatch or any(h.thread != tid for _, _, h in chains.values()):
            raise ValueError("unexpected producer or dispatcher threads")
        ar = single(
            (
                x
                for x in self.threads[tid]
                if chains["embed"][2].start <= x.start < chains["graph"][2].start
                and x.kind == "enq"
                and x.name.lower() == "hcclallreduce"
            ),
            "first AR enqueue",
        )
        deq = single((x for x in self.queues[ar.link] if x.kind == "deq"), "first AR dequeue")
        # Some HCCL builds omit the inner hcom API, but still record the enqueue pair.
        api_matches = list(
            (
                x
                for x in self.threads[deq.thread]
                if deq.start <= x.start < deq.end and x.kind == "api" and x.name.lower().startswith("hcom_allreduce")
            ),
        )
        api = api_matches[0] if len(api_matches) == 1 else None
        if deq.thread != dispatch or any(chains[k][1].thread != dispatch for k in ("entry", "qsa", "embed")):
            raise ValueError("multiple dispatchers for the selected anchors")
        chains["ar1"] = (ar1["at"], api, ar)
        names = ["entry", "gdn", "qsa", "embed", "ar1", "graph"]
        for i in (0, 2):
            times = [chains[n][i] if i == 0 else chains[n][i].start for n in names]
            if times != sorted(times):
                raise ValueError("unordered markers")
        return chains, tid, dispatch


def exclusive(calls, left, right):
    """Partition one thread's wall time. Nested operations count only once."""
    changes = defaultdict(list)
    changes[left] = []
    changes[right] = []
    counts = Counter()
    sync = 0
    for i, x in enumerate(calls):
        a, b = max(x.start, left), min(x.end, right)
        if b <= a:
            continue
        changes[a].append((i, x))
        changes[b].append((i, None))
        counts[(x.kind, x.name)] += 1
    active = {}
    spent = Counter()
    holes = Counter()
    last = "start"
    priority = {"op": 0, "enq": 1, "deq": 1, "api": 2}
    points = sorted(changes)
    for a, b in zip(points, points[1:]):
        for i, x in changes[a]:
            if x is None:
                del active[i]
            else:
                active[i] = x
        if active:
            x = max(active.values(), key=lambda c: (priority[c.kind], c.start, -c.end))
            spent[(x.kind, x.name)] += b - a
            last = x.name
            if any(z.kind == "api" and "synchronize" in z.name.lower() for z in active.values()):
                sync += b - a
        else:
            following = next((x.name for _, x in changes[b] if x), "end")
            holes[last + " > " + following] += b - a
    totals = {k: sum(v for (kind, _), v in spent.items() if kind == k) / 1e6 for k in priority}
    if sum(spent.values()) + sum(holes.values()) != right - left:
        raise ValueError("exclusive partition mismatch")
    return (
        dict(ms=(right - left) / 1e6, **totals, unseen=sum(holes.values()) / 1e6, sync=sync / 1e6),
        spent,
        counts,
        holes,
    )


def window(trace, tid, dispatch, left, right):
    if right <= left:
        raise ValueError("empty analysis window")
    data = {}
    details = {}
    for role, thread in (("main", tid), ("dispatch", dispatch)):
        events = trace.threads[thread]
        totals, spent, counts, holes = exclusive(events, left, right)
        data[role] = totals
        for k in ("api", "op", "enq", "deq"):
            details[role + "_" + k] = {
                name: [num, spent[kind, name] / 1e6] for (kind, name), num in counts.items() if kind == k
            }
        details[role + "_gaps"] = {name: [0, v / 1e6] for name, v in holes.items()}
    q = Counter()
    delays = []
    points = []
    for x in trace.threads[tid]:
        if x.kind != "enq" or not left <= x.start < right:
            continue
        points.append(x)
        mates = [d for d in trace.queues.get(x.link, []) if d.kind == "deq" and d.name == x.name]
        if len(mates) != 1:
            continue
        wait = max(0, mates[0].start - x.end)
        q[x.name] += wait
        delays.append(wait)
    data.update(
        enqueued=len(points),
        paired=len(delays),
        queue_max=max(delays, default=0) / 1e6,
        queue_avg=mean(delays) / 1e6 if delays else 0,
    )
    details["queue"] = {k: [0, v / 1e6] for k, v in q.items()}
    data["ops"] = details
    return data


def measure(trace, row):
    chains, tid, disp = trace.markers(row)
    host = {k: h.start for k, (_, _, h) in chains.items()}
    device = {k: t for k, (t, _, _) in chains.items()}
    a, b = row["ar"]
    ranges = {
        "cpu_input": (host["entry"], host["gdn"]),
        "cpu_meta": (host["gdn"], host["embed"]),
        "cpu_embed": (host["embed"], host["ar1"]),
        "cpu_bridge": (host["ar1"], host["graph"]),
        "device_input": (device["entry"], device["gdn"]),
        "device_bridge": (a["done"], device["graph"]),
    }
    lags = {k: (v - host[k]) / 1e6 for k, v in device.items()}
    parts = {
        k: (host[y] - host[x]) / 1e6
        for k, x, y in (
            ("input", "entry", "gdn"),
            ("gdn_qsa", "gdn", "qsa"),
            ("qsa_embed", "qsa", "embed"),
            ("embed_ar1", "embed", "ar1"),
            ("ar1_graph", "ar1", "graph"),
        )
    }
    parts.update(
        entry_gdn=(device["gdn"] - device["entry"]) / 1e6,
        pre_embed=row["v"]["pre_embed"],
        ar1end_graph=(device["graph"] - a["done"]) / 1e6,
        graph_ar2=(b["at"] - device["graph"]) / 1e6,
        graph_api_vs_ar1end=(host["graph"] - a["done"]) / 1e6,
        graph_api_duration=(chains["graph"][1].end - host["graph"]) / 1e6,
        ar1_wait=a["wait"],
        ar2_wait=b["wait"],
        profile_fwd=row["v"]["event_fwd"],
    )
    milestones = {}
    for x in trace.threads[tid]:
        if (
            x.kind == "enq"
            and host["entry"] <= x.start <= host["gdn"]
            and (x.name.startswith("_") or "mamba" in x.name or x.name == "acl_memcpy_host_to_device")
        ):
            milestones.setdefault(x.name, (x.start - host["entry"]) / 1e6)
    mapping = milestones.get("_token_request_mapping_kernel")
    if mapping is not None and 0 < mapping < parts["input"]:
        ranges["cpu_mapping"] = (host["entry"] + round(mapping * 1e6), host["gdn"])
    # Keep absolute times in memory only, until per-step rank offsets are computed.
    return dict(
        raw={
            **{"host_" + k: t for k, t in host.items()},
            **{"device_" + k: t for k, t in device.items()},
            "ar1_end": a["done"],
            "ar2": b["at"],
            "ar2_end": b["done"],
        },
        submit={k: (api.start - h.start) / 1e6 for k, (_, api, h) in chains.items() if api is not None},
        parts=parts,
        lag=lags,
        markers=milestones,
        windows={k: window(trace, tid, disp, i, j) for k, (i, j) in ranges.items()},
    )


def average(rows):
    return {k: mean(v[k] for v in rows) for k in sorted(set.intersection(*(set(v) for v in rows)))}


def by_op(records, window_name, cat):
    data = defaultdict(Counter)
    for rank, rows in records.items():
        for r in rows:
            for key, (n, elapsed) in r["windows"][window_name]["ops"][cat].items():
                data[key][rank, "count"] += n / len(rows)
                data[key][rank, "ms"] += elapsed / len(rows)
    return {
        key: [x for rank in records for x in (values[rank, "count"], values[rank, "ms"])]
        for key, values in data.items()
    }


def compact(records):
    # Sort by absolute cost AND by rank imbalance to keep small, asymmetric calls.
    result = {}
    for name in ("cpu_input", "cpu_meta", "cpu_bridge", "device_input", "device_bridge", "cpu_mapping"):
        if not all(name in r["windows"] for rows in records.values() for r in rows):
            continue
        windows = {}
        for cat in ("main_op", "main_api", "dispatch_api", "main_gaps"):
            table = by_op(records, name, cat)

            def cost(key, table=table):
                return max(table[key][1::2])

            def delta(key, table=table):
                times = table[key][1::2]
                return max(times) - min(times)

            limit = {"cpu_input": 8, "cpu_bridge": 4, "cpu_meta": 4, "device_input": 4, "device_bridge": 3}.get(name, 3)
            keep = sorted(table, key=cost, reverse=True)[:limit] + sorted(table, key=delta, reverse=True)[:2]
            keep.extend(
                k for k in table if "synchronize" in k.lower() or k in ("aten::item", "aten::_local_scalar_dense")
            )
            windows[cat] = {k: table[k] for k in dict.fromkeys(keep)}
        result[name] = windows
    return result


def summarize(rows):
    result = {section: average([r[section] for r in rows]) for section in ("parts", "lag", "markers", "submit")}
    result["steps"] = [[r["parts"][k] for k in step_fields()] for r in rows]
    result["windows"] = {}
    for key in rows[0]["windows"]:
        if not all(key in r["windows"] for r in rows):
            continue
        w = [r["windows"][key] for r in rows]
        data = []
        for field in window_fields():
            if "." in field:
                role, metric = field.split(".")
                data.append(mean(x[role][metric] for x in w))
            else:
                data.append(mean(x[field] for x in w))
        result["windows"][key] = data
    return result


def step_fields():
    return [
        "input",
        "entry_gdn",
        "pre_embed",
        "ar1_graph",
        "ar1end_graph",
        "graph_api_vs_ar1end",
        "ar1_wait",
        "ar2_wait",
    ]


def window_fields():
    return [
        "main.ms",
        "main.op",
        "main.api",
        "main.enq",
        "main.unseen",
        "main.sync",
        "dispatch.api",
        "dispatch.deq",
        "dispatch.unseen",
        "dispatch.sync",
        "enqueued",
        "paired",
        "queue_avg",
        "queue_max",
    ]


def run_rank(path, depth, steps, selected, rank):
    folder = single(path.glob(f"*_rank{rank}_*ascend_pt"), "rank profile") / "ASCEND_PROFILER_OUTPUT"
    file = single(folder.glob("ascend_pytorch_profiler*.db"), "profiler database")
    rows, status = rank_steps(folder, depth, steps, selected, rank)
    if not all(row["matched"] for row in rows):
        raise ValueError(f"device boundaries incomplete ({status})")
    with closing(sqlite3.connect(file.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        trace = Trace(db)
    result = []
    for i, row in zip(selected, rows, strict=True):
        data = measure(trace, row)
        data.update(step=i, error_ns=row["err_ns"])
        result.append(data)
    return result


def offsets(records):
    # Rank A minus rank B for each step. Keep the sign, since the last entrant can change.
    data = {rank: [r.pop("raw") for r in rows] for rank, rows in records.items()}
    if len(data) != 2:
        return None
    left, right = data.values()
    return {k: [(x[k] - y[k]) / 1e6 for x, y in zip(left, right, strict=True)] for k in left[0]}


def run(base, plan, depth, length, c, ranks):
    path = base / "profiles" / f"l{length}_c{c}_s0"
    steps = json.loads((path / "steps.json").read_text())
    selected = [i for i, s in enumerate(steps[:-1]) if full(s, c)][1:]
    if not selected or any(len(s["forward_ms"]) != plan["tp"] for s in steps):
        raise ValueError("expected full decode and timing for every rank")
    unprofiled = [
        s
        for wave in map(json.loads, (base / "events.jsonl").read_text().splitlines())
        if (wave["length"], wave["c"], wave["stagger"]) == (length, c, False)
        for s in wave["rows"]
        if full(s, c)
    ]
    if not unprofiled:
        raise ValueError("unprofiled full decode missing")
    records = {}
    report = dict(
        schema="q4_host_1",
        plan={k: plan[k] for k in ("tp", "preset", "config_sha256", "steps", "repeats")},
        depth=depth,
        c=c,
        length=length,
        selected=selected,
        pad=sorted({steps[i]["pad"] for i in selected}),
        unprofiled_steps=len(unprofiled),
        unprofiled_max_fwd=mean(max(r["forward_ms"]) for r in unprofiled),
        profiled_max_fwd=mean(max(steps[i]["forward_ms"]) for i in selected),
        window_columns=window_fields(),
        step_columns=step_fields(),
        errors={},
    )
    report["plan"]["input_seed"] = plan.get("input_seed", 20261225)
    for rank in ranks:
        try:
            records[rank] = run_rank(path, depth, steps, selected, rank)
            print("rank", rank, "matched steps", len(selected), flush=True)
        except (ValueError, KeyError, TypeError, IndexError, OSError, sqlite3.Error) as exc:
            report["errors"][rank] = type(exc).__name__
            print(f"rank {rank}: {type(exc).__name__}: {exc}", flush=True)
    report["rank_order"] = list(records)
    if records:
        report["offsets"] = offsets(records)
        report["ranks"] = {rank: summarize(rows) for rank, rows in records.items()}
        report["hot"] = compact(records)
        report["queue_unmatched"] = sum(
            w["enqueued"] - w["paired"]
            for rows in records.values()
            for r in rows
            for n, w in r["windows"].items()
            if n in ("cpu_input", "cpu_embed", "cpu_meta", "cpu_bridge")
        )
        report["max_err_ns"] = max(r["error_ns"] for rows in records.values() for r in rows)
    return report, records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Layer run root containing tp4/ etc.")
    p.add_argument("--tp", type=int, choices=(2, 4, 8), default=4)
    p.add_argument("--ranks", type=int, nargs="+", help="Defaults to 1 3 on TP4, 0 1 on TP2, 0 3 on TP8")
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--out", type=Path, help="New result directory")
    args = p.parse_args()
    os.umask(0o077)
    ranks = args.ranks or {2: [0, 1], 4: [1, 3], 8: [0, 3]}[args.tp]
    if len(set(ranks)) != len(ranks) or not all(0 <= r < args.tp for r in ranks):
        p.error("expected distinct ranks within TP group")
    folder = args.root / f"tp{args.tp}"
    plan = json.loads((folder / "plan.json").read_text())
    if (
        plan["tp"] != args.tp
        or args.depth not in plan["depths"]
        or args.length not in plan["lengths"]
        or args.batch not in plan["batches"]
    ):
        p.error("plan does not include requested case")
    dest = args.out or args.root / f"host_tp{args.tp}_d{args.depth}_l{args.length}_c{args.batch}"
    if dest.exists():
        p.error("choose a new --out directory")
    report, detail = run(folder / f"d{args.depth}", plan, args.depth, args.length, args.batch, ranks)
    dest.mkdir(parents=True, exist_ok=False)
    for name, data in (("host", report), ("detail", detail)):
        path = dest / f"{name}_tp{args.tp}.json"
        path.write_text(json.dumps(rounded(data), separators=(",", ":"), allow_nan=False) + "\n")
        print(path, path.stat().st_size, "bytes")
    if report["errors"]:
        raise SystemExit("Incomplete rank evidence. Retain errors and console diagnostics.")


if __name__ == "__main__":
    main()
