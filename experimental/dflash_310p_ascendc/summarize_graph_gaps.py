"""Summarize host submission intervals from a 310P DFlash timing trace."""

import argparse
import ast
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


STAGE = re.compile(r"310P DFlash stage rank=(\d+) step=(\d+) phase=(\w+) (\{.*\})")
SAME_STEP = {
    "target_to_draft_submit": ("target_forward_enqueued", "draft_forward_begin"),
    "target_input_prep": ("target_input_begin", "target_input_end"),
    "target_sample_submit": ("target_sample_begin", "target_sample_end"),
    "draft_input_staging": ("draft_begin", "draft_forward_begin"),
    "draft_id_publish": ("draft_take_begin", "draft_take_end"),
    "sampled_token_host_wait": ("sampled_token_host_wait_begin", "sampled_token_host_wait_end"),
    "deferred_draft_id_wait": ("draft_deferred_readback_begin", "draft_deferred_readback_end"),
}


def summarize(lines):
    ranks = defaultdict(lambda: defaultdict(dict))
    for line in lines:
        if not (match := STAGE.search(line)):
            continue
        rank, step, phase, fields = match.groups()
        fields = ast.literal_eval(fields)
        if "host_ns" in fields:
            ranks[int(rank)][int(step)][phase] = fields

    result = {}
    for rank, steps in sorted(ranks.items()):
        durations = defaultdict(list)
        paths = Counter()

        def record(name, start, end):
            if start and end and start["host_ns"] <= end["host_ns"]:
                durations[name].append((end["host_ns"] - start["host_ns"]) / 1000)

        for step, phases in sorted(steps.items()):
            target_mode = phases.get("target_forward_begin", {}).get("mode", "unknown")
            draft_mode = phases.get("draft_forward_begin", {}).get("mode", "unknown")
            paths[f"target={target_mode},draft={draft_mode}"] += 1
            if (target_mode, draft_mode) != ("FULL", "FULL"):
                continue
            for name, (start, end) in SAME_STEP.items():
                record(name, phases.get(start), phases.get(end))
            following = steps.get(step + 1, {})
            next_begin = following.get("target_forward_begin", {})
            if next_begin.get("mode") == "FULL":
                record("draft_to_next_target_submit", phases.get("draft_forward_enqueued"), next_begin)

        result[rank] = {
            "batch_modes": dict(paths),
            "host_intervals_us": {
                name: {
                    "count": len(values),
                    "p50": round(median(values), 3),
                    "p90": round(sorted(values)[math.ceil(0.9 * len(values)) - 1], 3),
                }
                for name, values in durations.items()
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as log:
        result = summarize(log)
    if not result:
        parser.error("No host timestamps found. Enable dflash_timing_trace and DFLASH_STAGE_TRACE.")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
