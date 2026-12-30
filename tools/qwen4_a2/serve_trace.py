# SPDX-License-Identifier: Apache-2.0
"""Map exported CANN tasks to the actual MRV2 execution intervals. Times are ns internally."""

from __future__ import annotations

import csv
import json
import math
import string
from bisect import bisect_left, bisect_right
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
    first = string.ascii_letters + "_"
    if 1 <= len(s) <= 256 and s[0] in first and all(ch in first + string.digits + ":.<>-" for ch in s):
        return s
    return "other"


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
                shape = "".join(c for c in row.get("Input Shapes", "") if c in "0123456789,;")[:128]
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
            _, _, rest = buf.partition('"traceEvents"')
            separator, _, array = rest.partition(":")
            buf = array.lstrip()
            if separator.strip() or not buf.startswith("["):
                raise ValueError("Missing traceEvents array")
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


MAX_ERROR_NS = 2000
MEDIAN_ERROR_NS = 500


def ordered_edges(pred, device):
    """Choose strictly ordered real markers with minimum total absolute error.

    Keep only reachable endpoints within tolerance. Each endpoint stores the
    cheapest predecessor, so two nearby edges cannot reuse the same marker.
    """
    paths = [(pred[0], 0, None)]
    for t in pred[1:]:
        lo = bisect_left(device, t - MAX_ERROR_NS)
        hi = bisect_right(device, t + MAX_ERROR_NS)
        paths_next = []
        pos = 0
        best = None
        for marker in device[lo:hi]:
            while pos < len(paths) and paths[pos][0] < marker:
                if best is None or paths[pos][1] < best[1]:
                    best = paths[pos]
                pos += 1
            if best is not None:
                paths_next.append((marker, best[1] + abs(t - marker), best))
        if not paths_next:
            return None
        paths = paths_next
    node = min(paths, key=lambda path: path[1])
    matched = []
    while node:
        matched.append(node[0])
        node = node[2]
    matched.reverse()
    return matched


def align(parts, device, *, ordered=False):
    """Fit the event clock independently of kernel names and collectives."""
    if not device:
        raise ValueError("No correlated aclrtRecordEvent / EVENT RECORD pairs")

    def nearest(t):
        j = bisect_left(device, t)
        return min(device[max(0, j - 1) : j + 1], key=lambda x: abs(t - x))

    expected = sorted(t for p in parts for t in bounds(p))
    if not expected or expected[0] != 0:
        raise ValueError("Missing event zero")
    if ordered and len(set(expected)) != len(expected):
        raise ValueError("Indistinguishable required event boundaries")
    # Sample the calibration search for long waves, then verify every edge.
    sample = expected[:: max(1, len(expected) // 96)]
    choices = []
    if ordered:
        # Run the full assignment only after the sampled nearest-marker check
        # shows a candidate can meet the error bound.
        best = None
        for origin in device[:10]:
            for ppm in range(-40, 41):
                scale = 1 + ppm * 1e-6
                if any(abs(nearest(t) - t) > MAX_ERROR_NS for t in (origin + round(x * scale) for x in sample)):
                    continue
                pred = [origin + round(t * scale) for t in expected]
                found = ordered_edges(pred, device)
                if found is None:
                    continue
                errors = [abs(a - b) for a, b in zip(pred, found)]
                if median(errors) <= MEDIAN_ERROR_NS:
                    candidate = (max(errors), sum(errors), found)
                    if best is None or candidate < best:
                        best = candidate
        if best is None:
            raise ValueError("No ordered assignment within clock tolerances")
        return dict(zip(expected, best[2])), best[0] / 1000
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
    if (
        any(a >= b for a, b in zip(matched, matched[1:]))
        or max(errors) > MAX_ERROR_NS
        or median(errors) > MEDIAN_ERROR_NS
    ):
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


def intervals(parts, device, *, steps=None, audit=None):
    """Calibrate on all marks, retaining execute-only marks for the clock origin.

    Very close nested markers can alias at Event precision. Retry with only
    the edges used to partition the device timeline, never impute an edge.
    """
    stages = [
        p for p in parts if p["part"] in ("execute", "sample_tokens", "mtp") and (steps is None or p["step"] in steps)
    ]
    if not stages:
        raise ValueError("No usable stage boundaries")
    try:
        clock, error = align(parts, device)
        mode = "all"
    except ValueError as exc:
        if audit is not None:
            audit["all_edges_error"] = str(exc)
        # If the first execute was empty, retain its time-zero anchor.
        anchors = list(stages)
        if not any(bounds(p)[0] == 0 for p in anchors):
            origin = next((p for p in parts if p["part"] == "execute" and bounds(p)[0] == 0), None)
            if origin is None:
                raise
            anchors.append(origin)
        clock, error = align(anchors, device, ordered=True)
        mode = "stage"
    if audit is not None:
        audit.update(alignment=mode, matched_edges=len(clock))
    by_step = defaultdict(dict)
    for p in stages:
        if p["part"] in by_step[p["step"]]:
            raise ValueError("Duplicate stage")
        by_step[p["step"]][p["part"]] = tuple(clock[t] for t in bounds(p))
    windows = []
    for step, s in sorted(by_step.items()):
        a, m = s["execute"]
        u, b = s["sample_tokens"]
        if not a < m <= u < b or (windows and a < windows[-1][3]):
            raise ValueError("Overlapping or invalid execution windows")
        if windows and windows[-1][0] + 1 == step and windows[-1][3] < a:
            windows.append((step - 1, "to_next_step", windows[-1][3], a))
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
