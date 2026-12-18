# SPDX-License-Identifier: Apache-2.0
"""Read one exported CANN timeline per sample and verify the graph boundary."""

import argparse
import json
from decimal import Decimal
from pathlib import Path


def summarize(path):
    events = json.loads(path.read_text())
    pid = next(e["pid"] for e in events if e["name"] == "process_name" and e["args"]["name"] == "Ascend Hardware")
    tasks = sorted(
        (Decimal(str(e["ts"])), Decimal(str(e["dur"])))
        for e in events
        if e["pid"] == pid and e["ph"] == "X" and not e["args"]["Task Type"].startswith("EVENT")
    )
    first = end = tasks[0][0]
    busy = Decimal(0)
    for start, duration in tasks:
        busy += max(0, start + duration - max(start, end))
        end = max(end, start + duration)
    return {
        "span_ms": round(float(end - first) / 1000, 3),
        "union_ms": round(float(busy) / 1000, 3),
        "tasks": len(tasks),
        "replays": sum(e["ph"] == "X" and "aclmdlRIExecuteAsync" in e["name"] for e in events),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for phase in ("prefill", "mixed", "decode64", "decode8", "decode1"):
        for model in ("q36", "q4"):
            label = f"{model}_{phase}"
            paths = list((args.directory / label).glob("PROF_*/mindstudio_profiler_output/msprof_*.json"))
            if len(paths) != 1:
                raise ValueError(f"{label} needs exactly one exported timeline, got {len(paths)}")
            result = summarize(paths[0])
            if result["replays"] != int(phase.startswith("decode")):
                raise ValueError(f"Unexpected capture boundary for {label} {result}")
            print(label, json.dumps(result))
