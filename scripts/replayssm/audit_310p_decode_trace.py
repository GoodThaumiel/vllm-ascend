# SPDX-License-Identifier: Apache-2.0
"""Correlate long vector tasks and device waits in msprof exports."""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

INVALID_IDS = {"", "0", "-1", "4294967295", "18446744073709551615"}
TRACE_TIME_TOLERANCE_US = 1
RECORD_TYPES = {
    "event": ("eventrecord", "recordevent"),
    "notify": ("notifyrecord", "recordnotify", "notifysend"),
}


def normalize(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def get_args(event):
    return {normalize(key): value for key, value in event.get("args", {}).items()}


def connection_id(event):
    value = get_args(event).get("connectionid")
    return str(value) if value is not None and str(value) not in INVALID_IDS else None


def notify_id(event):
    value = str(get_args(event).get("notifyid", "")).strip()
    if not value.isdecimal():
        return None
    value = int(value)
    return value if value not in (4294967295, 18446744073709551615) else None


def task_type(event):
    return normalize(get_args(event).get("tasktype") or event["name"])


def wait_kind(event):
    for label in (task_type(event), normalize(event["name"])):
        if "wait" in label:
            if "notify" in label:
                return "notify"
            if "event" in label:
                return "event"
    return None


def record_kind(event):
    labels = (task_type(event), normalize(event["name"]))
    for kind, aliases in RECORD_TYPES.items():
        if any(label in aliases for label in labels):
            return kind
    return None


def end_time(event):
    return float(event["ts"]) + float(event["dur"])


def union_duration(intervals):
    total = 0.0
    end = float("-inf")
    for lo, hi in sorted(intervals):
        if hi > end:
            total += hi - max(lo, end)
            end = hi
    return total


def summary(event, process_names, thread_names):
    return {
        "name": event["name"],
        "start_us": event["ts"],
        "duration_us": float(event["dur"]),
        "pid": event.get("pid"),
        "tid": event.get("tid"),
        "process": process_names.get(event.get("pid")),
        "track": thread_names.get((event.get("pid"), event.get("tid"))),
        "args": event.get("args", {}),
    }


def read_trace_events(stream, block_size=1024 * 1024):
    """Read msprof's event array in chunks so bounded windows stay small."""
    decoder = json.JSONDecoder()
    buffer = ""
    cursor = 0

    def refill():
        nonlocal buffer, cursor
        chunk = stream.read(block_size)
        buffer = buffer[cursor:] + chunk
        cursor = 0
        return bool(chunk)

    def next_char():
        nonlocal cursor
        while True:
            while cursor < len(buffer) and buffer[cursor].isspace():
                cursor += 1
            if cursor < len(buffer):
                return buffer[cursor]
            if not refill():
                raise ValueError("Unexpected end of profiler trace")

    if next_char() != "[":
        stream.seek(0)
        yield from json.load(stream)["traceEvents"]
        return
    cursor += 1
    if next_char() == "]":
        return
    while True:
        next_char()
        while True:
            try:
                event, cursor = decoder.raw_decode(buffer, cursor)
            except json.JSONDecodeError:
                if not refill():
                    raise
            else:
                break
        yield event
        separator = next_char()
        cursor += 1
        if separator == "]":
            return
        if separator != ",":
            raise ValueError("Expected a comma between profiler events")


def inspect(trace, *, start, end, min_duration, limit, op_rows=()):
    raw = trace["traceEvents"] if isinstance(trace, dict) else trace
    process_names, process_labels, thread_names = {}, {}, {}
    events, by_connection, by_notify, by_track = [], defaultdict(list), defaultdict(list), defaultdict(list)
    needles = []
    for event in raw:
        pid, tid = event.get("pid"), event.get("tid")
        if event.get("ph") == "M":
            if event["name"] == "process_name":
                process_names[pid] = event.get("args", {}).get("name")
            elif event["name"] == "process_labels":
                process_labels[pid] = event.get("args", {}).get("labels")
            elif event["name"] == "thread_name":
                thread_names[pid, tid] = event.get("args", {}).get("name")
        if event.get("ph") != "X" or event.get("dur") is None:
            continue
        ts, duration = float(event["ts"]), float(event["dur"])
        if ts + duration < start or ts > end:
            continue
        connection = connection_id(event)
        if connection is not None:
            by_connection[connection].append(event)
        notify = notify_id(event)
        if notify is not None:
            by_notify[notify].append(event)
        by_track[pid, tid].append(event)
        events.append(event)

    def hardware(event):
        return normalize(process_names.get(event.get("pid"), "")) == "ascendhardware"

    def device_id(event):
        args = get_args(event)
        label = process_labels.get(event.get("pid")) or ""
        match = re.search(r"\bNPU\s*(\d+)\b", label, re.IGNORECASE)
        return args.get("deviceid", match[1] if match else None)

    for event in events:
        if float(event["dur"]) < min_duration:
            continue
        name, kind = normalize(event["name"]), task_type(event)
        if (
            "aivsqe" in name or "aivsqe" in kind
            or (hardware(event) and (kind == "aivectorcore" or wait_kind(event)))
            or ("notify" in name and "wait" in name)
        ):
            needles.append(event)

    def describe(event):
        result = summary(event, process_names, thread_names)
        result["device"] = device_id(event) if hardware(event) else None
        return result

    def op_key(event):
        args = get_args(event)
        return tuple(map(str, (device_id(event), args.get("physicstreamid", args.get("streamid")), args.get("taskid"))))

    selected = sorted(needles, key=lambda e: float(e["dur"]), reverse=True)[:limit]
    wanted = {op_key(event) for event in selected if hardware(event)}
    op_index = defaultdict(list)
    for row in op_rows:
        key = (row.get("Device_id"), row.get("Stream ID"), row.get("Task ID"))
        if key in wanted and row.get("Task Start Time(us)") and row.get("Task Duration(us)"):
            op_index[key].append(row)

    def matching_ops(event):
        if not hardware(event):
            return []
        return [
            {
                "name": row["Op Name"],
                "type": row.get("Task Type"),
                "input_shapes": row.get("Input Shapes"),
                "input_dtypes": row.get("Input Data Types"),
                "duration_us": float(row["Task Duration(us)"]),
            }
            for row in op_index.get(op_key(event), ())
            # Graph replay can reuse the same task and stream IDs.
            if abs(float(row["Task Start Time(us)"]) - float(event["ts"])) <= TRACE_TIME_TOLERANCE_US
        ]

    def records_for_wait(event, linked):
        kind = wait_kind(event)
        if not kind or not hardware(event):
            return [], False
        notify = notify_id(event) if kind == "notify" else None
        connection = connection_id(event)
        peers = by_notify.get(notify, ()) if notify is not None else linked
        records = [
            peer for peer in peers
            if peer.get("pid") == event.get("pid")
            and str(device_id(peer)) == str(device_id(event))
            and connection_id(peer) == connection
            and record_kind(peer) == kind
        ]
        wait_end = end_time(event)

        def distance(peer):
            return abs(float(peer["ts"]) - wait_end)

        records.sort(key=distance)
        # Similar distances to wait completion leave the producer ambiguous.
        ambiguous = len(records) > 1 and distance(records[1]) - distance(records[0]) <= TRACE_TIME_TOLERANCE_US
        result = []
        for peer in records[:3]:
            producer = max(
                (
                    task for task in by_track[peer.get("pid"), peer.get("tid")]
                    if task_type(task) in ("aicore", "aivectorcore", "aicpu", "kernelaicpu", "aivsqe")
                    and end_time(task) <= float(peer["ts"]) + TRACE_TIME_TOLERANCE_US
                ),
                key=end_time,
                default=None,
            )
            result.append({
                "record": describe(peer),
                "record_start_minus_wait_end_us": round(float(peer["ts"]) - wait_end, 3),
                "preceding_compute_on_record_stream": describe(producer) if producer else None,
            })
        return result, ambiguous

    report = []
    for event in selected:
        lo, hi = float(event["ts"]), float(event["ts"]) + float(event["dur"])
        track = by_track[event.get("pid"), event.get("tid")]
        neighbors = sorted((e for e in track if e is not event), key=lambda e: float(e["ts"]))
        before = [e for e in neighbors if float(e["ts"]) + float(e["dur"]) <= lo]
        after = [e for e in neighbors if float(e["ts"]) >= hi]
        connection = connection_id(event)
        linked = [
            peer for peer in by_connection.get(connection, ())
            if peer is not event and (not hardware(event) or not hardware(peer) or peer["pid"] == event["pid"])
        ]
        linked.sort(key=lambda peer: abs(float(peer["ts"]) - lo))
        concurrent = []
        for peer in events:
            if peer is event:
                continue
            name = normalize(peer["name"])
            if not any(marker in name for marker in ("hccl", "allgather", "allreduce", "topk", "synchronize")):
                continue
            peer_lo, peer_hi = float(peer["ts"]), float(peer["ts"]) + float(peer["dur"])
            overlap = min(hi, peer_hi) - max(lo, peer_lo)
            if overlap > 0:
                concurrent.append((overlap, peer))
        record_candidates, record_ambiguous = records_for_wait(event, linked)
        report.append({
            "event": describe(event),
            "same_connection_id": [describe(peer) for peer in linked[:limit]],
            "matching_op_summary_rows": matching_ops(event),
            "same_device_wait_record_candidates": record_candidates,
            "wait_record_ambiguous": record_ambiguous,
            "same_track_before": [describe(e) for e in before[-3:]],
            "same_track_after": [describe(e) for e in after[:3]],
            "overlapping_collective_topk_or_sync": [
                {"overlap_us": overlap, **describe(peer)}
                for overlap, peer in sorted(concurrent, key=lambda pair: pair[0], reverse=True)[:limit]
            ],
        })
    coverage = []
    if start != float("-inf") and end != float("inf"):
        by_device = defaultdict(list)
        for event in events:
            if hardware(event):
                by_device[event.get("pid")].append(event)
        for pid, hardware_events in sorted(by_device.items()):
            tasks, work = [], []
            for event in hardware_events:
                interval = max(start, float(event["ts"])), min(end, end_time(event))
                tasks.append(interval)
                kind = task_type(event)
                if not wait_kind(event) and not record_kind(event) and kind != "eventreset":
                    work.append(interval)
            busy = union_duration(tasks)
            coverage.append({
                "device": device_id(hardware_events[0]),
                "pid": pid,
                "task_sum_us": round(sum(hi - lo for lo, hi in tasks), 3),
                "task_union_us": round(busy, 3),
                "work_union_excluding_wait_and_signal_us": round(union_duration(work), 3),
                "window_without_observed_device_tasks_us": round(end - start - busy, 3),
            })
    return {"window_event_count": len(events), "matched_count": len(needles),
            "device_window_coverage": coverage, "events": report}


def op_summary_rows(paths):
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--start-us", type=float, default=float("-inf"))
    parser.add_argument("--end-us", type=float, default=float("inf"))
    parser.add_argument("--min-ms", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--op-summary", type=Path, action="append", default=[], help="Matching msprof op_summary CSV")
    args = parser.parse_args()
    if args.start_us >= args.end_us or args.limit < 1 or args.min_ms < 0:
        parser.error("Expected increasing times, nonnegative minimum duration, and positive limit")
    with args.trace.open(encoding="utf-8-sig") as trace:
        report = inspect(read_trace_events(trace), start=args.start_us, end=args.end_us,
                         min_duration=args.min_ms * 1000, limit=args.limit,
                         op_rows=op_summary_rows(args.op_summary))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
