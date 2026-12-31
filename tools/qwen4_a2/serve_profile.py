# SPDX-License-Identifier: Apache-2.0
"""Profile a local, dedicated Qwen4 full-model HTTP server using the regular QR client."""

import argparse
import hashlib
import json
import os
import uuid
from pathlib import Path

import replay


def rpc(port, method, *args):
    with replay.request(port, "collective_rpc", dict(method="q4_profile_" + method, args=[str(v) for v in args])) as f:
        rows = json.load(f)["results"]
    return sorted(rows, key=lambda r: r["rank"])


def check_ranks(rows, tp):
    if [r["rank"] for r in rows] != list(range(tp)):
        raise RuntimeError("Incomplete or duplicate worker ranks")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def choose(batches, size):
    """Favor coverage, then mixed batches and actual decode occupancy. No request features."""
    if not size or len(batches) <= size:
        return 0

    def score(i):
        w = batches[i : i + size]
        return (
            len({v["phase"] for v in w}),
            any(v["phase"] == "mix" for v in w),
            any(v["phase"] == "decode" for v in w),
            sum(v["n"] for v in w if v["phase"] == "decode"),
            -i,
        )

    return batches[max(range(len(batches) - size + 1), key=score)]["step"]


def run_capture(port, folder, tp, mode, start, size, send):
    key = uuid.uuid4().hex
    staging = folder.parent.parent / key
    staging.mkdir(mode=0o700)
    # Both sides use the same filesystem. The server accepts only a random
    # child name, never a path supplied over RPC.
    write(folder / (mode + "_pending.json"), dict(key=key, start=start, size=size))
    try:
        check_ranks(rpc(port, "begin", key, mode, start, size), tp)
        result = send()
    finally:
        finished = rpc(port, "finish", key)
        check_ranks(finished, tp)
        staging.rename(folder / mode)
        (folder / (mode + "_pending.json")).unlink()
    if len({(r["steps"], r["captured"]) for r in finished}) != 1 or not finished[0]["captured"]:
        raise RuntimeError(f"{mode}: empty or inconsistent step window, check start step and worker logs")
    return result, finished[0]["captured"]


def prepare(opts):
    os.umask(0o077)
    source = opts.data.read_bytes()
    data = json.loads(source)
    need = max(opts.requests or min(c * 10, 320) for c in opts.concurrency)
    if not isinstance(data, list) or len(data) < need or not all(isinstance(row, list) and row for row in data[:need]):
        raise ValueError(f"Expected at least {need} flattened chat conversations")
    with replay.request(opts.port, "v1/models") as reply:
        if replay.MODEL not in {m["id"] for m in json.load(reply)["data"]}:
            raise ValueError("Unexpected model")
    replay.metrics(opts.port)
    info = rpc(opts.port, "info")
    check_ranks(info, opts.tp)
    root = opts.out.parent.resolve(strict=True)
    if any(x["busy"] or x["tp"] != opts.tp or Path(x["folder"]) != root for x in info):
        raise RuntimeError("Check TP, idle workers, and --out directly under the server's --profile-dir")
    if len({x["worker"] for x in info}) != 1:
        raise RuntimeError("Worker class differs across ranks")
    settings = {(x.get("engine_probe", False), x.get("pending")) for x in info}
    if len(settings) != 1:
        raise RuntimeError("Inconsistent EngineCore settings")
    probe, pending = settings.pop()
    if getattr(opts, "expect_pending", None) is not None and (not probe or pending != opts.expect_pending):
        raise RuntimeError("Check server --engine-probe and --pending against --expect-pending")
    if probe:
        print("EngineCore probe enabled for events, pending", pending, flush=True)
    if any(x.get("wait_arm", "stock") != "stock" for x in info):
        raise RuntimeError("Non-stock wait policy left active. Restart the dedicated benchmark server")
    opts.out.mkdir(mode=0o700)
    plan = dict(
        schema="q4_serving_1",
        tp=opts.tp,
        model="Qwen4-35B-A3B",
        mtp=3,
        dtype="bfloat16",
        input_sha256=hashlib.sha256(source).hexdigest(),
        concurrency=opts.concurrency,
        worker=info[0]["worker"],
        engine_probe=probe,
        pending=pending,
        devices=[item["device"] for item in info],
        versions={k: info[0][k] for k in ("torch", "torch_npu", "vllm")},
        runs=[],
    )
    return data, plan, info


def capture(opts):
    data, plan, _ = prepare(opts)
    probe = plan["engine_probe"]
    write(opts.out / "plan.json", plan)
    # A separate small warmup precedes all clean waves. No worker hooks
    # or profiler sessions are installed until all clean measurements end.
    warm = max(opts.concurrency)
    replay.wave(opts.port, warm, data, count=warm)
    for c in opts.concurrency:
        n = opts.requests or min(c * 10, 320)
        (opts.out / f"c{c}").mkdir()
        clean = replay.wave(opts.port, c, data, count=n)
        if probe:
            # Only the offline pair checker reads this private file. Never include
            # individual hashes, input text or output text in the shared summary.
            write(
                opts.out / f"c{c}/clean_local.json",
                [
                    {k: r[k] for k in ("i", "cap", "digest", "intent", "finish", "out", "cached", "n")}
                    for r in clean["rows"]
                ],
            )
        row = dict(c=c, requests=n, clean=replay.summarize([clean], c))
        plan["runs"].append(row)
        write(opts.out / "plan.json", plan)
        print("clean", row["clean"], flush=True)

    for row in plan["runs"]:
        c = row["c"]
        folder = opts.out / f"c{c}"

        def send(c=c, n=row["requests"]):
            return replay.wave(opts.port, c, data, count=n)

        wave, count = run_capture(opts.port, folder, opts.tp, "events", 0, 0, send)
        if probe and not (folder / "events/engine.json").is_file():
            raise RuntimeError("Missing EngineCore events file")
        batches = json.loads((folder / "events/rank0/boundaries.json").read_text())["batches"]
        row["events"] = dict(captured=count, metrics=replay.summarize([wave], c))
        write(opts.out / "plan.json", plan)
        print("events", c, count, flush=True)
        if opts.events_only:
            continue
        size = opts.trace_steps
        start = choose(batches, size) if opts.start_step is None else opts.start_step
        print("arming trace", c, "start", start, "steps", size or "all", flush=True)
        wave, count = run_capture(opts.port, folder, opts.tp, "trace", start, size, send)
        row["trace"] = dict(start=start, requested=size, captured=count, metrics=replay.summarize([wave], c))
        write(opts.out / "plan.json", plan)
        print("trace", c, count, flush=True)
    plan["complete"] = True
    write(opts.out / "plan.json", plan)
    print("Saved", opts.out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New direct child of --profile-dir on this host")
    p.add_argument("--port", type=int, default=18791)
    p.add_argument("--tp", type=int, choices=(2, 4, 8), required=True)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 5, 8])
    p.add_argument("--requests", type=int, help="Per wave, defaults to min(10*C,320)")
    p.add_argument("--start-step", type=int, help="Zero-based step, defaults to automatic selection")
    p.add_argument("--trace-steps", type=int, default=8, help="Continuous steps, 0 profiles the entire wave")
    p.add_argument("--expect-pending", type=int, choices=(1, 2), help="Require this server probe setting before replay")
    p.add_argument("--events-only", action="store_true", help="Skip the heavy CPU/NPU trace")
    a = p.parse_args()
    if (
        len(set(a.concurrency)) != len(a.concurrency)
        or not 1 <= min(a.concurrency) <= max(a.concurrency) <= 64
        or (a.requests is not None and a.requests < max(a.concurrency))
        or min(a.start_step or 0, a.trace_steps) < 0
    ):
        p.error("Choose distinct concurrency levels 1..64, enough requests and nonnegative trace bounds")
    capture(a)


if __name__ == "__main__":
    main()
