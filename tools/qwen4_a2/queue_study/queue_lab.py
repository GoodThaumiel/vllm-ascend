# SPDX-License-Identifier: Apache-2.0
"""Ablate B4 V2 request admission with one instrumented, isolated service."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import socket
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
# Each sequence is mirrored to control for first vs last position.
PLANS = {
    "A": "A",
    "B": "AB",
    "Z": "AZ",
    "S": "AS",
    "T": "AT",
    "all": "ABZ",
    "F": "AF",
    "P": "AP",
    "R": "AR",
    "factor": "APFR",
    "split": "ASTBZ",
    "study": "ASTBZF",
}
LEVELS = {1, 4, 5, 8, 32}
TOLERANCE_MS = 0.01

PINS = {
    "launch": "b47d54bf436973aa85c47d3953e2b4a36b12e0456f31ac23de1c06de0f4236b8",
    "b4_window": "2fae7131f2c08b87a0219f5d15ca047650e5adcd6726dac39abea8ead8453595",
    "prompt_window": "d29b1dd39872a812e27e030c5143f81947a4ea27c6f0c7fccc5b9e29a55f9e60",
    "replay": "15dad9df997140a978ac3390773e0d226816afba95873d6d3887f57d098d0017",
}


def prepare():
    for k, digest in PINS.items():
        if hashlib.sha256((TOOLS / (k + ".py")).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Use the unmodified B4 V2 tools")
    sys.path.insert(0, str(TOOLS))


def serve(args):
    prepare()
    root = args.lab.resolve()
    model = args.model.resolve()
    core = (TOOLS / "../../build/q4a2/core").resolve()
    site = (TOOLS / "../../build/q4a2/site").resolve()
    paths = [str(site)] if args.dry_run else [str(root), str(site)]
    if (core / "vllm").is_dir():
        paths.append(str(core))
        os.environ["PATH"] = str(core / "bin") + os.pathsep + os.environ["PATH"]
    os.environ.pop("Q4_A3_LAYOUT", None)
    os.environ.update(
        VLLM_HOST_IP="127.0.0.1",
        HF_HUB_OFFLINE="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        PYTORCH_NPU_ALLOC_CONF="expandable_segments:True",
    )
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ["PYTHONPATH"] = os.pathsep.join(paths + list(filter(None, [os.getenv("PYTHONPATH")])))
    sys.path[1:1] = paths
    if not args.dry_run:
        if not (site / "vllm_ascend/_build_info.py").is_file():
            raise RuntimeError("Existing A2 installation required")
        if os.pathsep in str(root):
            raise ValueError("Invalid module path")
        if not 0 < args.port < 65536:
            raise ValueError("Invalid port")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", args.port))
        root.mkdir(mode=0o700)
        # Resolve the scheduler directory from its private module location in
        # the spawned engine. No global config or shared policy files.
        shutil.copyfile(HERE / "queue_audit_b4.py", root / "q4_queue_b4_lab.py")
        (root / "server.json").write_text(json.dumps(dict(port=args.port, tp=args.tp, pid=os.getpid())))
    os.chdir(TOOLS)
    import launch

    command = launch.command

    def measured(x):
        cmd = command(x)
        i = cmd.index("--scheduler-cls") + 1
        if cmd[i] != "b4_window.B4Window" or "b4_runtime.B4Worker" not in cmd:
            raise RuntimeError("Expected B4 V2")
        cmd[i] = "q4_queue_b4_lab.MeasuredWindow"
        return cmd

    launch.command = measured
    sys.argv = [
        "launch.py",
        "full",
        "--model",
        str(model),
        "--tp",
        str(args.tp),
        "--port",
        str(args.port),
        "--benchmark",
        "--b4-v2",
    ]
    if args.dry_run:
        sys.argv.append("--dry-run")
    launch.main()


def plan(variant, levels):
    yield "A", 8
    for c in levels:
        order = PLANS[variant]
        for arm in order + order[::-1]:
            yield arm, c


def compare(old, new, *, reference="A"):
    a, x = old
    b, y = new
    if a["arm"] != reference or a["tp"] != b["tp"] or a["concurrency"] != b["concurrency"] or len(x) != len(y):
        raise RuntimeError("Invalid reference wave")

    def valid(r):
        return r["valid"] and r["finish"] == "stop"

    same = []
    lost = gained = 0
    for u, v in zip(x, y):
        if any(u[k] != v[k] for k in ("qid", "i", "cap", "n")):
            raise RuntimeError("Request, cap or prompt length mismatch")
        if u["digest"] == v["digest"]:
            same.append(v["e2e"] - u["e2e"])
        lost += int(valid(u) and not valid(v))
        gained += int(valid(v) and not valid(u))
    result = dict(
        tp=a["tp"],
        concurrency=a["concurrency"],
        arm=b["arm"],
        base_seq=a["seq"],
        seq=b["seq"],
        n=len(x),
        same=len(same),
        same_delta_ms=statistics.mean(same) if same else None,
        lost=lost,
        gained=gained,
        queue_ok=max(abs(a["residual_ms"]), abs(b["residual_ms"])) <= TOLERANCE_MS,
    )
    for k in (
        "e2e_ms",
        "queue_ms",
        "first_ms",
        "defer_ms",
        "other_ms",
        "dispatch_ms",
        "ttft_ms",
        "tpot_ms",
        "prefill_ms",
        "decode_ms",
        "joined_running",
        "output_tokens",
        "tps",
        "qps",
        "pc",
        "mtp",
        "valid_stop",
        "capped",
    ):
        result["delta_" + k] = b[k] - a[k] if a[k] is not None and b[k] is not None else None
    return result


def pair_rows(results, variant, levels):
    order = PLANS[variant]
    width = len(order) * 2
    if len(results) != len(levels) * width:
        raise RuntimeError("Missing waves")
    for i, c in enumerate(levels):
        group = results[i * width : (i + 1) * width]
        if "".join(r["arm"] for r, _ in group) != order + order[::-1] or any(r["concurrency"] != c for r, _ in group):
            raise RuntimeError("Unexpected arm sequence")
        if variant == "A":
            yield compare(group[0], group[-1])
            continue
        for j in range(1, len(order)):
            yield compare(group[0], group[j])
            yield compare(group[-1], group[-j - 1])


def write_pairs(root, results, variant, levels):
    pairs = list(pair_rows(results, variant, levels))
    with (root / "pairs.csv").open("x", newline="") as f:
        output = csv.DictWriter(f, fieldnames=list(pairs[0]))
        output.writeheader()
        output.writerows(pairs)
    print("Results", root / "summary.csv", root / "pairs.csv", flush=True)
    if variant == "factor":
        # The same-output subset differs by contrast. Re-pair the requests
        # directly instead of subtracting two independently filtered means.
        order = PLANS[variant]
        size = len(order)
        contrasts = []
        for start in range(0, len(results), 2 * size):
            waves = results[start : start + 2 * size]
            for side, group in (("forward", waves[:size]), ("reverse", waves[size:][::-1])):
                arms = dict(zip(order, group))
                for left, right in (("A", "P"), ("R", "F"), ("A", "R"), ("P", "F"), ("A", "F")):
                    row = compare(arms[left], arms[right], reference=left)
                    contrasts.append(dict(side=side, reference=left, **row))
        with (root / "factors.csv").open("x", newline="") as f:
            output = csv.DictWriter(f, fieldnames=list(contrasts[0]))
            output.writeheader()
            output.writerows(contrasts)
        print("Conditional effects", root / "factors.csv", flush=True)


def run(args):
    prepare()
    import replay

    root = args.lab.resolve()
    server = json.loads((root / "server.json").read_text())
    port = server["port"]
    if not (root / "ready").is_file() or (root / "policy").exists():
        raise RuntimeError("Fresh dedicated lab required")
    if not (Path("/proc") / str(server["pid"])).is_dir():
        raise RuntimeError("Dedicated server is not active")
    if (root / "q4_queue_b4_lab.py").read_bytes() != (HERE / "queue_audit_b4.py").read_bytes():
        raise RuntimeError("Client and server have different scheduler versions")
    with replay.request(port, "v1/models") as resp:
        if replay.MODEL not in {m["id"] for m in json.load(resp)["data"]}:
            raise RuntimeError("Unexpected model")
    raw = args.data.read_bytes()
    data = json.loads(raw)
    levels = [int(x) for x in args.levels.split(",")]
    if not levels or len(levels) != len(set(levels)) or not set(levels) <= LEVELS:
        raise ValueError("Allowed levels 1,4,5,8,32")
    waves = list(plan(args.variant, levels))
    if not isinstance(data, list) or len(data) < 320 or not all(isinstance(x, list) and x for x in data[:320]):
        raise ValueError("Expected at least 320 chat conversations in flat.json")
    with (root / "input.sha256").open("x") as f:
        f.write(hashlib.sha256(raw).hexdigest() + "\n")
    results = []

    def policy(i, a):
        with (root / "next").open("x") as f:
            f.write(f"{i} {a}")
        (root / "next").replace(root / "policy")

    def flush(i, a, c, w, warm):
        t = json.loads((root / f"step-{i}.json").read_text())
        s = replay.summarize([w], c)
        if (t["seq"], t["arm"], t["n"]) != (i, a, len(w["rows"])) or s["preemptions"]:
            raise RuntimeError("Wave mismatch or preemption")
        record = dict(tp=server["tp"], warm=warm, **s)
        q = t.pop("queue_ms")
        record.update(t, event_queue_ms=q, residual_ms=s["queue_ms"] - q)
        if abs(q - sum(t[k + "_ms"] for k in ("first", "defer", "other", "dispatch"))) > TOLERANCE_MS:
            raise RuntimeError("Queue accounting")
        if abs(record["residual_ms"]) > TOLERANCE_MS:
            print("WARNING: event and server queue counters disagree", flush=True)
        record["qps"] = record["n"] / w["sec"]
        if not warm:
            results.append((record, w["rows"]))
        print(
            "seq",
            i,
            a,
            c,
            "client E2E, queue, before first schedule, deferred, residual (ms)",
            *(round(record[k], 2) for k in ("e2e_ms", "queue_ms", "first_ms", "defer_ms", "residual_ms")),
            flush=True,
        )
        return record

    with (root / "summary.csv").open("x", newline="") as f:
        prev = None
        for i, (arm, c) in enumerate(waves, 1):
            policy(i, arm)
            w = replay.wave(port, c, data)
            if (root / "ack").read_text().strip() != f"{i} {arm}":
                raise RuntimeError("Missing private scheduler acknowledgment")
            if prev is not None:
                row = flush(*prev)
                if i == 2:
                    out = csv.DictWriter(f, fieldnames=list(row))
                    out.writeheader()
                out.writerow(row)
                f.flush()
            prev = (i, arm, c, w, i == 1)
        policy(i + 1, "A")
        with replay.request(port, "reset_prefix_cache", {}) as response:
            if not json.load(response).get("success"):
                raise RuntimeError("Final reset failed")
        out.writerow(flush(*prev))
    write_pairs(root, results, args.variant, levels)


def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("serve")
    a.add_argument("lab", type=Path)
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--tp", type=int, choices=(4, 8), required=True)
    a.add_argument("--port", type=int, default=18791)
    a.add_argument("--dry-run", action="store_true")
    a.set_defaults(fn=serve)
    b = sub.add_parser("run")
    b.add_argument("lab", type=Path)
    b.add_argument("data", type=Path)
    b.add_argument("--levels", default="1,5,8")
    b.add_argument("--variant", choices=tuple(PLANS), default="all")
    b.set_defaults(fn=run)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
