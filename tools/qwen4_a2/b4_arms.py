# SPDX-License-Identifier: Apache-2.0
"""Compare EngineCore wait policies in one dedicated pending=2 B4 V3 QR server."""

import argparse
import time
from pathlib import Path

import b4_engine_report as report
import replay
import serve_profile as client
from b4_engine_probe import ARMS


def switch(port, name):
    deadline = time.monotonic() + 30
    while True:
        rows = client.rpc(port, "arm", name)
        client.check_ranks(rows, 1)
        if not rows[0]["busy"]:
            if rows[0]["wait_arm"] != name:
                raise RuntimeError("EngineCore did not apply the requested policy")
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"EngineCore did not drain for {name}. Check the dedicated server before reuse")
        time.sleep(0.05)


def change(new, ref):
    return round(100 * (new / ref - 1), 2) if ref else None


def paired(ref, new):
    if (
        not ref
        or len(ref) != len(new)
        or any(
            a["i"] != i or b["i"] != i or a["n"] != b["n"] or a["cap"] != b["cap"]
            for i, (a, b) in enumerate(zip(ref, new))
        )
    ):
        raise ValueError("Mismatched QR inputs or output caps")
    pairs = list(zip(ref, new))
    same = [
        (a, b)
        for a, b in pairs
        if a["digest"] == b["digest"]
        and a["out"] == b["out"]
        and a["finish"] == b["finish"]
        and a["cached"] == b["cached"]
    ]
    return dict(
        equal={k: sum(a[k] == b[k] for a, b in pairs) for k in ("digest", "out", "finish", "cached")},
        same_valid_intent=sum(a["intent"] is not None and a["intent"] == b["intent"] for a, b in pairs),
        matched=len(same),
        matched_change_pct=change(sum(b["e2e"] for a, b in same), sum(a["e2e"] for a, b in same)),
    )


def diagnostic(root, plan, run):
    folder = root / run["folder"] / "events"
    try:
        raw = report.arm(root, plan, run, folder=folder)
    except (OSError, KeyError, ValueError, TypeError, IndexError, ArithmeticError) as exc:
        return dict(engine_status="unpaired", error=type(exc).__name__)
    if raw["engine_status"] == "unpaired":
        return {k: v for k, v in raw.items() if k != "clean"}
    keys = (
        "engine_status",
        "event_e2e_ms",
        "worker_captured",
        "queued_targets",
        "peak",
        "gc_count",
        "wait_cpu_ms",
        "wait_wall_ms",
        "final_queue",
    )
    out = {k: raw[k] for k in keys}
    out["wait_cpu_pct"] = round(100 * raw["wait_cpu_ms"] / raw["wait_wall_ms"], 2) if raw["wait_wall_ms"] else None
    out["wait_cpu_p95_ms"] = raw["thread_cpu_p95_ms"].get("wait")
    out["wait_wall_p95_ms"] = raw["stages_p95_ms"].get("wait")
    if raw["decode"]:
        out["decode"] = {k: raw["decode"][k] for k in ("count", "event_ms", "ge5", "early_submit")}
    return out


def compact(obj):
    if isinstance(obj, dict):
        return {k: compact(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [compact(v) for v in obj]
    return round(obj, 5) if isinstance(obj, float) else obj


def experiment(opts):
    data, plan, info = client.prepare(opts)
    if plan["worker"] != "B4V3Worker" or any(x.get("wait_arm") != "stock" for x in info):
        raise RuntimeError("Restart the updated full --b4-v3 --pending 2 --engine-probe server")
    summary = dict(
        schema="q4_wait_1",
        tp=plan["tp"],
        pending=2,
        versions=plan["versions"],
        clean_only=opts.clean_only,
        complete=False,
        restored=False,
        runs=[],
    )
    plan["schema"] = "q4_wait_plan_1"

    def save():
        client.write(opts.out / "plan.json", plan)
        client.write(opts.out / "arms.json", compact(summary))

    save()
    clean = {name: [] for name in ARMS}
    try:
        switch(opts.port, "stock")
        warm = max(opts.concurrency)
        replay.wave(opts.port, warm, data, count=warm)
        for i, c in enumerate(opts.concurrency):
            # Rotate the reference through first, middle and last positions.
            offset = (-2 * i) % len(ARMS)
            n = min(10 * c, 320)
            group = []
            for name in ARMS[offset:] + ARMS[:offset]:
                switch(opts.port, name)
                wave = replay.wave(opts.port, c, data, count=n)
                clean[name].append(wave)
                row = dict(c=c, arm=name, folder=f"{name}-c{c}", requests=n, clean=replay.summarize([wave], c))
                plan["runs"].append(row)
                group.append(row)
                print("clean", name, c, "E2E ms", round(row["clean"]["e2e_ms"], 2), flush=True)
                save()
            ref = clean["stock"][-1]
            base_ms = replay.summarize([ref], c)["e2e_ms"]
            for row in group:
                name = row["arm"]
                item = dict(c=c, arm=name, clean=row["clean"], change_pct=change(row["clean"]["e2e_ms"], base_ms))
                if name != "stock":
                    item["pair"] = paired(ref["rows"], clean[name][-1]["rows"])
                summary["runs"].append(item)
            save()

        # Pool requests, not per-concurrency means or percentiles. Exclude all
        # warmup and event requests. Only aggregates leave process memory.
        pooled = {name: replay.summarize(waves, None) for name, waves in clean.items()}
        for name, metrics in pooled.items():
            metrics.pop("concurrency")
            metrics["change_pct"] = change(metrics["e2e_ms"], pooled["stock"]["e2e_ms"])
            print("pooled", name, round(metrics["e2e_ms"], 2), "ms", metrics["change_pct"], "%", flush=True)
        summary["pooled"] = pooled
        save()
        if not opts.clean_only:
            for row, item in zip(plan["runs"], summary["runs"]):
                switch(opts.port, row["arm"])
                folder = opts.out / row["folder"]
                folder.mkdir(mode=0o700)

                def send(r=row):
                    return replay.wave(opts.port, r["c"], data, count=r["requests"])

                wave, count = client.run_capture(opts.port, folder, opts.tp, "events", 0, 0, send)
                row["events"] = dict(captured=count, metrics=replay.summarize([wave], row["c"]))
                save()
                item["events"] = diagnostic(opts.out, plan, row)
                print("events", row["folder"], count, item["events"]["engine_status"], flush=True)
                save()
    finally:
        switch(opts.port, "stock")
        summary["restored"] = True
        save()
    plan["complete"] = summary["complete"] = True
    save()
    print("Saved", opts.out / "arms.json", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New direct child of --profile-dir")
    parser.add_argument("--port", type=int, default=18791)
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 5, 8], choices=(1, 5, 8))
    parser.add_argument("--clean-only", action="store_true", help="Skip the separate diagnostic events waves")
    parser.set_defaults(requests=None, expect_pending=2)
    opts = parser.parse_args()
    if len(set(opts.concurrency)) != len(opts.concurrency):
        parser.error("Duplicate concurrency")
    experiment(opts)


if __name__ == "__main__":
    main()
