# SPDX-License-Identifier: Apache-2.0
"""Attribute DFlash handoff host ranges and device work from an msprof timeline."""

import argparse
import bisect
import json
import statistics
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path

from audit_310p_decode_trace import read_trace_events, union_duration


def summarize(events):
    processes = {}
    runtimes = defaultdict(list)
    hardware = defaultdict(list)
    markers = []
    flows = {}
    endpoints = {}
    complete = []
    for event in events:
        marker = event.get("name", "")
        phase = event.get("ph")
        if marker == "process_name":
            processes[event["pid"]] = event["args"]["name"]
        elif event.get("cat") == "MsTx" and phase in {"s", "f"}:
            if phase == "s":
                flows[(event["pid"], event["tid"], event["ts"])] = event["id"]
            else:
                endpoints[event["id"]] = event
        elif marker.startswith("DFV/") and "ts" in event:
            markers.append(event)
        elif phase == "X":
            complete.append(event)

    for event in complete:
        pid = event["pid"]
        if processes.get(pid) == "Ascend Hardware":
            hardware[pid].append(event)
        elif processes.get(pid) == "CANN":
            runtimes[event["tid"]].append(event)
    for events_by_thread in runtimes.values():
        events_by_thread.sort(key=lambda event: float(event["ts"]))
    runtime_ts = {tid: [float(event["ts"]) for event in events] for tid, events in runtimes.items()}
    hardware_time = {}
    for pid, events_by_pid in hardware.items():
        events_by_pid.sort(key=lambda event: float(event["ts"]))
        starts = [float(event["ts"]) for event in events_by_pid]
        ends = list(accumulate((start + float(event["dur"]) for start, event in zip(starts, events_by_pid)), max))
        hardware_time[pid] = starts, ends

    phase_hosts = defaultdict(list)
    phase_calls = defaultdict(Counter)
    host_points = defaultdict(dict)
    device_points = {}
    expected_device_points = set()
    for marker in markers:
        name = marker["name"]
        parts = name.split("/")
        if parts[1].startswith("rank") and parts[-1] != "device":
            host_points[(parts[1], parts[2])][parts[3]] = float(marker["ts"])
        if marker.get("ph") == "X" and marker.get("dur", 0) > 0:
            group = "/".join((parts[1], parts[2], parts[-1])) if parts[1] == "probe" else "/".join(parts[1:3])
            if "/check/" not in name:
                start = float(marker["ts"])
                duration = float(marker["dur"])
                phase_hosts[group].append(duration)
                tid = marker["tid"]
                times = runtime_ts.get(tid, ())
                a, b = bisect.bisect_left(times, start), bisect.bisect_left(times, start + duration)
                phase_calls[group].update(event["name"] for event in runtimes[tid][a:b])

        if parts[-1] in {"device", "draft_done_device", "verify_ready_device"} and "/check/" not in name:
            if parts[1] == "probe":
                key = (parts[2], parts[3], parts[-1])
            elif parts[1].startswith("rank"):
                key = (parts[1], parts[2], parts[3])
            else:
                continue
            expected_device_points.add(key)
            point = endpoints.get(flows.get((marker["pid"], marker["tid"], marker["ts"])))
            if point is None and marker["pid"] in hardware:
                point = marker
            if point is not None:
                device_points[key] = point

    windows = defaultdict(list)
    for (key, step, phase), draft in device_points.items():
        if phase == "draft_done_device":
            verify = device_points.get((key, step, "verify_ready_device"))
        elif phase == "draft_forward_enqueued":
            verify = device_points.get((key, f"step{int(step[4:]) + 1}", "target_model_submit"))
        else:
            continue
        if verify is None or draft["pid"] != verify["pid"]:
            continue
        lo, hi = float(draft["ts"]), float(verify["ts"])
        if lo >= hi:
            continue
        tasks = []
        names = Counter()
        starts, ends = hardware_time.get(draft["pid"], ((), ()))
        first, last = bisect.bisect_right(ends, lo), bisect.bisect_left(starts, hi)
        for event in hardware[draft["pid"]][first:last]:
            start = max(lo, float(event["ts"]))
            end = min(hi, float(event["ts"]) + float(event["dur"]))
            if start < end:
                tasks.append((start, end))
                names[event["name"]] += 1
        windows[key].append({
            "step": step, "window_us": hi - lo, "device_active_union_us": union_duration(tasks), "tasks": dict(names),
        })

    intervals = defaultdict(list)
    phase_pairs = (
        ("draft_copy_enqueued_begin", "draft_copy_enqueued_end"),
        ("sampled_token_host_wait_begin", "sampled_token_host_wait_end"),
        ("sampled_bookkeeping_begin", "sampled_bookkeeping_end"),
        ("draft_take_begin", "draft_take_end"),
        ("target_input_begin", "target_input_end"),
        ("target_graph_update_wait_begin", "target_graph_update_wait_end"),
        ("target_mrope_begin", "target_mrope_enqueued"),
        ("target_forward_begin", "target_model_submit"),
    )
    for (rank, step), marks in host_points.items():
        for begin, end in phase_pairs:
            if begin in marks and end in marks and marks[begin] <= marks[end]:
                intervals[f"{rank}/{begin}"].append(marks[end] - marks[begin])
        next_marks = host_points.get((rank, f"step{int(step[4:]) + 1}"), {})
        if "draft_forward_enqueued" in marks and "target_model_submit" in next_marks:
            intervals[f"{rank}/draft_enqueued_to_next_target_submit"].append(
                next_marks["target_model_submit"] - marks["draft_forward_enqueued"]
            )

    return {
        "markers": len(markers),
        "host_ranges": {
            key: {"count": len(values), "p50_us": statistics.median(values), "caller_thread_apis": dict(phase_calls[key])}
            for key, values in sorted(phase_hosts.items())
        },
        "host_stage_intervals": {
            key: {"count": len(values), "p50_us": statistics.median(values)} for key, values in sorted(intervals.items())
        },
        "correlated_device_windows": dict(windows),
        "unmatched_device_markers": len(expected_device_points - device_points.keys()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="Merged msprof_*.json timeline, including MSTX and Ascend Hardware")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.trace.open() as stream:
        result = summarize(read_trace_events(stream))
    if not result["markers"]:
        parser.error("No DFV markers found. Check --msproftx=on and the trace settings.")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
