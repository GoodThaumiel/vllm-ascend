# SPDX-License-Identifier: Apache-2.0
"""Map exported CANN tasks to the actual MRV2 execution intervals. Times are ns internally."""

from __future__ import annotations

import csv
import json
import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from decimal import Decimal
from statistics import median
from typing import NamedTuple

COMPUTE = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}
PIPES = ("aicore", "aic_mac", "aic_mte2", "aiv", "aiv_vec", "aiv_mte2", "aiv_mte3")
TIMES = ("Wait", "Transit", "Synchronization", "Idle")


def ns(x):
    return int(Decimal(str(x).strip().strip('"')) * 1000)


def number(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def safe(s):
    return s if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_:.<>-]{0,255}", s) else "other"


def communications(file):
    out = {}
    if file.exists():
        for step in json.loads(file.read_bytes()).values():
            for name, details in step.get("collective", {}).items():
                info = details.get("Communication Time Info", {})
                key = name.split("@")[0]
                # A reused ID across profiler steps is not a unique join.
                out[key] = None if key in out else tuple(number(info.get(k + " Time(ms)")) for k in TIMES)
    return out


class Task(NamedTuple):
    start: int
    length: int
    op: str
    core: str
    shape: str = ""
    blocks: float | None = None
    pipes: tuple = ()
    comm: tuple | None = None


def read_tasks(folder):
    comm = communications(folder / "communication.json")
    tasks = []
    skipped = Counter()
    aliases = []
    with (folder / "kernel_details.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            core = row["Accelerator Core"].strip()
            op = row["Type"]
            name = row["Name"].split("@")[0]
            # Track implementation evidence separately. Do not add the
            # physical launch to the enclosing HCCL duration again.
            if "allreduceaicpukernel" in (op + " " + name).lower():
                skipped["allreduce_aicpu_rows"] += 1
            if name == "AivKernel":
                skipped["aiv_kernel_rows"] += 1
            if core not in COMPUTE and core != "COMMUNICATION":
                skipped["excluded_" + safe(core)] += 1
                continue
            a, d = ns(row["Start Time(us)"]), ns(row["Duration(us)"])
            if d <= 0:
                continue
            if core == "COMMUNICATION":
                if name == "AivKernel":
                    aliases.append((a, d))
                    continue
                tasks.append(Task(a, d, safe(name.split("__")[0]), core, comm=comm.get(name)))
            else:
                shape = re.sub("[^0-9,;]", "", row.get("Input Shapes", ""))[:128]
                pipes = tuple(number(row.get(k + "_time(us)")) for k in PIPES)
                tasks.append(Task(a, d, safe(op), core, shape, number(row.get("Block Num")), pipes))
    seen = Counter((x.start, x.length) for x in tasks if x.core == "COMMUNICATION")
    for time, count in Counter(aliases).items():
        skipped["duplicate_aiv"] += min(count, seen[time])
        for _ in range(count - seen[time]):
            tasks.append(Task(*time, "AivKernel", "COMMUNICATION"))
    return sorted(tasks, key=lambda t: t.start), dict(skipped)


def trace_events(file):
    """Read Chrome JSON arrays incrementally, including pretty-printed torch_npu files."""
    decoder = json.JSONDecoder()
    with file.open(encoding="utf-8-sig") as stream:
        buf = stream.read(1 << 20).lstrip()
        if buf.startswith("{"):
            # Chrome object wrapper. Exporters normally write a bare array.
            match = re.search(r'"traceEvents"\s*:\s*\[', buf)
            if not match:
                raise ValueError("Missing traceEvents array")
            buf = buf[match.end() - 1 :]
        if not buf.startswith("["):
            raise ValueError("Unsupported trace_view.json")
        i = 1
        while True:
            while i < len(buf) and buf[i] in " \n\r\t,":
                i += 1
            if i < len(buf) and buf[i] == "]":
                return
            try:
                event, i = decoder.raw_decode(buf, i)
            except json.JSONDecodeError:
                extra = stream.read(1 << 20)
                if not extra or len(buf) - i > 64 << 20:
                    raise ValueError("Truncated or invalid trace event") from None
                buf = buf[i:] + extra
                i = 0
                continue
            yield event


def read_clock(path):
    front = []
    back = defaultdict(list)
    apis = []
    for e in trace_events(path):
        if e.get("ph") != "X" or "dur" not in e:
            continue
        name = e.get("name", "")
        if name == "EVENT RECORD" or name.startswith(("AscendCL@", "Runtime@", "HCCL@", "QR_STAGE_")):
            a, d = ns(e["ts"]), ns(e["dur"])
            key = (e.get("args") or {}).get("connection_id")
            if key is not None:
                if name == "AscendCL@aclrtRecordEvent":
                    front.append(key)
                elif name == "EVENT RECORD":
                    back[key].append(a)
            if "@" in name:
                apis.append((a, d, safe(name.split("@")[-1])))
    return sorted(set(t for k in front for t in back[k])), sorted(apis)


def align(parts, device):
    """Fit the event clock independently of kernel names and collectives."""
    if not device:
        raise ValueError("No correlated aclrtRecordEvent / EVENT RECORD pairs")

    def nearest(t):
        j = bisect_left(device, t)
        return min(device[max(0, j - 1) : j + 1], key=lambda x: abs(t - x))

    expected = sorted(t for p in parts for t in bounds(p))
    if not expected or expected[0] != 0:
        raise ValueError("Missing event zero")
    # Sample the calibration search for long waves, then verify every edge.
    sample = expected[:: max(1, len(expected) // 96)]
    choices = []
    for origin in device[:10]:
        for ppm in range(-40, 41):
            scale = 1 + ppm * 1e-6
            pred = [origin + round(t * scale) for t in sample]
            found = [nearest(t) for t in pred]
            if any(a >= b for a, b in zip(found, found[1:])):
                continue
            diff = [abs(x - y) for x, y in zip(pred, found)]
            choices.append((max(diff), median(diff), origin, scale))
    if not choices:
        raise ValueError("Non-monotonic event matches")
    _, _, origin, scale = min(choices)
    pred = [origin + round(t * scale) for t in expected]
    matched = [nearest(t) for t in pred]
    errors = [abs(a - b) for a, b in zip(pred, matched)]
    if any(a >= b for a, b in zip(matched, matched[1:])) or max(errors) > 2000 or median(errors) > 500:
        raise ValueError(f"Unreliable NPU clock alignment, worst error {max(errors)} ns")
    return dict(zip(expected, matched)), max(errors) / 1000


def bounds(p):
    a = round(p["offset_ms"] * 1e6)
    return a, a + round(p["event_ms"] * 1e6)


def span(tasks, lo, hi):
    """Union occupied intervals by engine. Uncovered time need not be idle."""
    edges = defaultdict(Counter)
    for t in tasks:
        a, b = max(t.start, lo), min(t.start + t.length, hi)
        if a < b:
            k = int(t.core == "COMMUNICATION")
            edges[a][k] += 1
            edges[b][k] -= 1
    edges[hi]
    counts = Counter()
    durations = Counter()
    last = lo
    longest = 0
    for a in sorted(edges):
        mask = int(counts[0] > 0) + 2 * int(counts[1] > 0)
        durations[mask] += a - last
        if not mask:
            longest = max(longest, a - last)
        counts.update(edges[a])
        last = a
    return dict(
        span_ms=(hi - lo) / 1e6,
        compute_only_ms=durations[1] / 1e6,
        comm_only_ms=durations[2] / 1e6,
        overlap_ms=durations[3] / 1e6,
        uncovered_ms=durations[0] / 1e6,
        max_gap_us=longest / 1000,
    )


def operators(items):
    groups = defaultdict(list)
    for x in items:
        if x.core in COMPUTE:
            groups[x.op, x.core, x.shape].append(x)
    for (op, core, shape), xs in groups.items():
        blocks = [x.blocks for x in xs if x.blocks is not None]
        row = dict(
            op=op,
            core=core,
            shape=shape,
            calls=len(xs),
            sum_ms=sum(t.length for t in xs) / 1e6,
            block_min=min(blocks, default=None),
            block_max=max(blocks, default=None),
        )
        for j, k in enumerate(PIPES):
            base = 0 if j < 3 else 3
            if j == base:
                continue
            selected = [x.pipes for x in xs if x.pipes and x.pipes[base] and x.pipes[j] is not None]
            row[k + "_pct"] = 100 * sum(x[j] for x in selected) / sum(x[base] for x in selected) if selected else None
        yield row


def links(items):
    ar = 0
    for x in items:
        if x.core != "COMMUNICATION":
            continue
        is_ar = "allreduce" in x.op.lower()
        ar += int(is_ar)
        row = dict(collective=x.op, ar_index=ar if is_ar else None, duration_ms=x.length / 1e6)
        for i, k in enumerate(TIMES):
            row[k.lower() + "_ms"] = x.comm[i] if x.comm else None
        yield row


def intervals(parts, device):
    clock, error = align(parts, device)
    by_step = defaultdict(dict)
    for p in parts:
        if p["part"] in ("execute", "sample_tokens", "mtp"):
            by_step[p["step"]][p["part"]] = tuple(clock[t] for t in bounds(p))
    windows = []
    for step, s in sorted(by_step.items()):
        a, m = s["execute"]
        u, b = s["sample_tokens"]
        if not a < m <= u < b or (windows and a < windows[-1][3]):
            raise ValueError("Overlapping or invalid execution windows")
        windows.append((step, "target", a, m))
        if "mtp" in s:
            x, y = s["mtp"]
            if not u <= x < y <= b:
                raise ValueError("MTP outside sample_tokens")
            windows.extend([(step, "sample", m, x), (step, "mtp", x, y), (step, "after_mtp", y, b)])
        else:
            windows.append((step, "sample", m, b))
    return windows, error


def segments(tasks, windows):
    # Duration accounting uses clipped intervals. Counts and operators
    # belong to the single interval containing the task midpoint.
    index = 0
    active = []
    for step, key, a, b in windows:
        if a == b:
            continue
        active = [t for t in active if t.start + t.length > a]
        while index < len(tasks) and tasks[index].start < b:
            t = tasks[index]
            index += 1
            if t.start + t.length > a:
                active.append(t)
        items = [x for x in active if 2 * a <= 2 * x.start + x.length < 2 * b]
        yield step, key, span(active, a, b), items
