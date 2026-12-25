# SPDX-License-Identifier: Apache-2.0
"""Reduce per-rank Ascend profiler output to step counters. No absolute timestamps in reports."""

import csv
import json
from collections import defaultdict


def rank_steps(folder, depth, steps):
    summary = folder / "ASCEND_PROFILER_OUTPUT"
    records = json.loads((summary / "communication.json").read_text())["step"]["collective"]
    comm = {name.split("@")[0]: v for name, v in records.items()}
    if len(comm) != len(records):
        raise ValueError("ambiguous HCCL call IDs")
    events = []
    with (summary / "kernel_details.csv").open() as stream:
        for r in csv.DictReader(stream):
            op = r["Type"]
            if float(r["Duration(us)"]) <= 0 or op.endswith("AicpuKernel"):
                continue
            shape = r["Input Shapes"].strip('"').split(";")
            rows = 0
            if op == "GatherV2" and len(shape) > 1 and shape[0].endswith(",2048") and shape[1].isdigit():
                if int(shape[0].split(",")[0]) >= 30000:
                    rows = int(shape[1])
            events.append(
                (float(r["Start Time(us)"]), op, rows, r["Name"], float(r["Duration(us)"]), r["Accelerator Core"])
            )
    events.sort()
    anchors = [i for i, e in enumerate(events) if e[2]]
    main = []
    for i, j in zip(anchors, anchors[1:] + [len(events)]):
        if sum(e[1].lower().startswith("groupedmatmul") for e in events[i:j]) >= depth * 2:
            main.append(i)
    if len(main) != len(steps):
        raise ValueError(f"Found {len(main)} backbone calls, expected {len(steps)}")
    result = []
    for index, (a, b) in enumerate(zip(main, main[1:])):
        meta = steps[index]
        if events[a][2] not in (meta["m"], meta["pad"]):
            raise ValueError("backbone rows disagree with scheduler")
        data = defaultdict(float)
        data["interval_ms"] = (events[b][0] - events[a][0]) / 1000
        for _, op, _, name, d, core in events[a:b]:
            if op.lower().startswith("groupedmatmul"):
                data["gmm_ms"] += d / 1000
            if op in ("tgr_work", "TextGatedResidual"):
                data["textgr_ms"] += d / 1000
            if core != "COMMUNICATION":
                continue
            times = comm[name]["Communication Time Info"]
            collective = {"hcom_allReduce_": "ar", "hcom_allGather_": "ag"}.get(op, "other")
            data[collective + "_calls"] += 1
            data["calls"] += 1
            for field in ("Wait", "Transit", "Synchronization", "Idle"):
                key = field.lower() + "_ms"
                data[key] += times[field + " Time(ms)"]
                data[collective + "_" + key] += times[field + " Time(ms)"]
            if data["calls"] <= 2 and collective == "ar":
                data["first_two_ar_wait_ms"] += times["Wait Time(ms)"]
                data["first_two_ar_transit_ms"] += times["Transit Time(ms)"]
        if not data["calls"]:
            raise ValueError("No HCCL data")
        result.append(dict(data))
    return result


def extract(path, depth, tp):
    steps = json.loads((path / "steps.json").read_text())
    ranks = {}
    for sub in sorted(path.glob("*ascend_pt")):
        for suffix in sub.name.split("rank")[1:]:
            number, sep, _ = suffix.partition("_")
            if sep and number.isdecimal():
                key = int(number)
                break
        else:
            raise ValueError(f"Missing rank in {sub.name}")
        if key in ranks:
            raise ValueError("duplicate rank")
        ranks[key] = rank_steps(sub, depth, steps)
    if sorted(ranks) != list(range(tp)):
        raise ValueError("missing rank")
    return steps[:-1], ranks
