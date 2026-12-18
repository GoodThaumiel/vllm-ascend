# SPDX-License-Identifier: Apache-2.0
"""Summarize synchronized PLE sweeps separately from single msprof windows."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

from trace_summary import summarize


def samples(log):
    for line in log.read_text().splitlines():
        if not line.startswith("PLE "):
            continue
        result = json.loads(line[4:])
        stage = result["stage"]
        data = result["samples"]
        for mode, values in data.items():
            baseline = data.get("base")
            wins = saved = ""
            if baseline is not None:
                saved = round(median(baseline) - median(values), 4)
                wins = sum(t < b for t, b in zip(values, baseline, strict=True))
            yield [
                log.stem,
                result["n"],
                stage,
                mode,
                len(values),
                round(median(values), 4),
                saved,
                wins,
                round(min(values), 4),
                round(max(values), 4),
            ]


def profiles(directory):
    for folder in sorted(directory.glob("ple_*")):
        _, n, mode = folder.name.split("_")
        paths = list(folder.glob("PROF_*/mindstudio_profiler_output/msprof_*.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected one exported profile for {folder}")
        path = paths[0]
        info = summarize(path)
        if info["replays"] != int("G" in mode):
            raise ValueError(f"Check PLE capture for {folder}: {info}")
        events = json.loads(path.read_text())
        pid = {e["args"]["name"]: e["pid"] for e in events if e["name"] == "process_name"}
        totals = {"Computing": 0.0, "Free": 0.0}
        conv = []
        for e in events:
            if e["ph"] != "X":
                continue
            if e["pid"] == pid["Overlap Analysis"] and e["name"] in totals:
                totals[e["name"]] += float(e["dur"]) / 1000
            if e["pid"] == pid["Ascend Hardware"] and e["name"].startswith(("q4_310p_ple_conv", "q4_310p_ple_batch")):
                conv.append(float(e["dur"]) / 1000)
        if not conv or not totals["Computing"]:
            raise ValueError(f"Missing PLE/overlap events in {path}")
        yield [
            n,
            mode,
            info["replays"],
            len(conv),
            round(sum(conv), 4),
            info["tasks"],
            info["span_ms"],
            round(totals["Free"], 4),
            round(100 * totals["Free"] / sum(totals.values()), 3),
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+", type=Path)
    p.add_argument("--profiles", type=Path)
    p.add_argument("--out", type=Path, default=Path("."))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "ple.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "rows", "stage", "mode", "rounds", "median_ms", "saved_ms", "wins", "min_ms", "max_ms"])
        for log in args.logs:
            writer.writerows(samples(log))
    if args.profiles:
        with (args.out / "ple_trace.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["rows", "mode", "replays", "conv_count", "conv_ms", "tasks", "span_ms", "free_ms", "free_percent"]
            )
            writer.writerows(profiles(args.profiles))
