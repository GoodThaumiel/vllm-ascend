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
    "target_host_submit": ("target_forward_begin", "target_forward_enqueued"),
    "target_to_draft_submit": ("target_forward_enqueued", "draft_forward_begin"),
    "target_input_prep": ("target_input_begin", "target_input_end"),
    "target_mrope_submit": ("target_mrope_begin", "target_mrope_enqueued"),
    "target_sample_submit": ("target_sample_begin", "target_sample_end"),
    "target_shard_argmax_submit": ("target_shard_argmax_begin", "target_shard_argmax_enqueued"),
    "draft_input_staging": ("draft_begin", "draft_forward_begin"),
    "draft_host_submit": ("draft_forward_begin", "draft_forward_enqueued"),
    "draft_copy_submission": ("draft_copy_enqueued_begin", "draft_copy_enqueued_end"),
    "draft_id_publish": ("draft_take_begin", "draft_take_end"),
    "sampled_token_host_wait": ("sampled_token_host_wait_begin", "sampled_token_host_wait_end"),
    "sampled_bookkeeping": ("sampled_bookkeeping_begin", "sampled_bookkeeping_end"),
    "deferred_draft_id_wait": ("draft_deferred_readback_begin", "draft_deferred_readback_end"),
    "target_graph_update_wait": ("target_graph_update_wait_begin", "target_graph_update_wait_end"),
}


def parse_stages(lines):
    ranks = defaultdict(lambda: defaultdict(dict))
    for line in lines:
        if not (match := STAGE.search(line)):
            continue
        rank, step, phase, fields = match.groups()
        fields = ast.literal_eval(fields)
        if "host_ns" in fields:
            ranks[int(rank)][int(step)][phase] = fields
    return ranks


def stats(values):
    return {
        "count": len(values),
        "p50": round(median(values), 3),
        "p90": round(sorted(values)[math.ceil(0.9 * len(values)) - 1], 3),
    }


def summarize(lines):
    return summarize_ranks(parse_stages(lines))


def summarize_ranks(ranks):
    result = {}
    for rank, steps in sorted(ranks.items()):
        durations = defaultdict(list)
        paths = Counter()
        draft_preparation = Counter()
        target_preparation = Counter()
        target_mrope = Counter()

        def record(name, start, end):
            if start and end and start["host_ns"] <= end["host_ns"]:
                durations[name].append((end["host_ns"] - start["host_ns"]) / 1000)

        for step, phases in sorted(steps.items()):
            target_mode = phases.get("target_forward_begin", {}).get("mode", "unknown")
            draft_mode = phases.get("draft_forward_begin", {}).get("mode", "unknown")
            paths[f"target={target_mode},draft={draft_mode}"] += 1
            if "draft_device_prepare" in phases:
                draft_preparation[f"{draft_mode}:device"] += 1
            elif "draft_prepare_readback_end" in phases:
                draft_preparation[f"{draft_mode}:host_readback"] += 1
            if "draft_slots_in_sample_output" in phases:
                draft_preparation["inline_slots"] += 1
            if "target_input_end" in phases:
                route = "device" if "target_input_device_prepare" in phases else "host"
                target_preparation[f"{target_mode}:{route}"] += 1
            if "target_mrope_enqueued" in phases:
                route = "text_kernel" if phases["target_mrope_enqueued"].get("device_kernel") else "framework"
                target_mrope[f"{target_mode}:{route}"] += 1
            record("target_layout_change_wait", phases.get("target_layout_change_wait_begin"),
                   phases.get("target_layout_change_wait_end"))
            if (target_mode, draft_mode) != ("FULL", "FULL"):
                continue
            for name, (start, end) in SAME_STEP.items():
                record(name, phases.get(start), phases.get(end))
            following = steps.get(step + 1, {})
            next_begin = following.get("target_forward_begin", {})
            if next_begin.get("mode") == "FULL":
                record("draft_to_next_target_submit", phases.get("draft_forward_enqueued"), next_begin)
                next_input = following.get("target_input_begin")
                record("draft_submit_to_next_target_input", phases.get("draft_forward_enqueued"), next_input)
                ready = phases.get("sampled_result_ready")
                record("draft_submit_to_result_ready", phases.get("draft_forward_enqueued"), ready)
                record("result_ready_to_next_target_input", ready, next_input)
                record("next_target_input_to_submit", next_input, next_begin)

        result[rank] = {
            "batch_modes": dict(paths),
            "draft_preparation": dict(draft_preparation),
            "target_preparation": dict(target_preparation),
            "target_mrope": dict(target_mrope),
            "host_intervals_us": {name: stats(values) for name, values in durations.items()},
        }
    return result


def host_rounds(ranks, expected_ranks):
    """Compare per-rank host records on the same worker machine."""
    steps = sorted({step for rank in expected_ranks for step in ranks.get(rank, ())})
    rounds = []
    incomplete = 0
    for step in steps:
        per_rank = {}
        shape_keys = set()
        for rank in expected_ranks:
            trace = ranks.get(rank, {})
            current, following = trace.get(step, {}), trace.get(step + 1, {})
            draft_start = current.get("draft_forward_begin", {})
            draft_submit = current.get("draft_forward_enqueued")
            target_input = following.get("target_input_begin")
            target_start = following.get("target_forward_begin", {})
            if (
                draft_start.get("mode") != "FULL"
                or target_start.get("mode") != "FULL"
                or not draft_submit
                or not target_input
                or not draft_start.get("tokens")
                or not target_start.get("tokens")
                or not target_input.get("rows")
                or not target_input.get("tokens")
                or not draft_submit["host_ns"] <= target_input["host_ns"] <= target_start["host_ns"]
            ):
                break
            shape = (draft_start.get("tokens"), target_start.get("tokens"),
                     target_input.get("rows"), target_input.get("tokens"),
                     tuple(target_input.get("draft_lens", ())))
            shape_keys.add(shape)
            per_rank[rank] = {
                "draft_submit_ns": draft_submit["host_ns"],
                "target_input_begin_ns": target_input["host_ns"],
                "target_begin_ns": target_start["host_ns"],
                "draft_to_target_submit_us": (target_start["host_ns"] - draft_submit["host_ns"]) / 1000,
                "draft_submit_to_input_us": (target_input["host_ns"] - draft_submit["host_ns"]) / 1000,
                "input_to_target_submit_us": (target_start["host_ns"] - target_input["host_ns"]) / 1000,
                "target_inputs": "device" if "target_input_device_prepare" in following else "host",
                "host_epoch_window_us": [
                    point.get("epoch_ns", 0) / 1000 for point in (draft_submit, target_start)
                ] if draft_submit.get("epoch_ns") and target_start.get("epoch_ns") else None,
            }
            ready = current.get("sampled_result_ready", {}).get("host_ns")
            if ready is not None and draft_submit["host_ns"] <= ready <= target_input["host_ns"]:
                per_rank[rank].update(
                    draft_submit_to_result_ready_us=(ready - draft_submit["host_ns"]) / 1000,
                    result_ready_to_input_us=(target_input["host_ns"] - ready) / 1000,
                )
        if len(per_rank) != len(expected_ranks) or len(shape_keys) != 1:
            incomplete += 1
            continue
        target_times = [fields["target_begin_ns"] for fields in per_rank.values()]
        draft_times = [fields["draft_submit_ns"] for fields in per_rank.values()]
        draft_tokens, target_tokens, rows, _, _ = shape_keys.pop()
        rounds.append({
            "draft_step": step,
            "draft_tokens": draft_tokens,
            "target_tokens": target_tokens,
            "target_rows": rows,
            "draft_submit_rank_skew_us": (max(draft_times) - min(draft_times)) / 1000,
            "target_submit_rank_skew_us": (max(target_times) - min(target_times)) / 1000,
            "by_rank": per_rank,
        })
    return {
        "expected_ranks": expected_ranks,
        "matched_round_count": len(rounds),
        "unpaired_or_ineligible_step_count": incomplete,
        "rank_skew_us": {
            field: stats([row[field] for row in rounds])
            for field in ("draft_submit_rank_skew_us", "target_submit_rank_skew_us")
        } if rounds else {},
        "rounds": rounds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--rounds", action="store_true", help="Include same-host per-rank FULL handoff samples")
    parser.add_argument("--ranks", nargs="+", type=int, default=[0, 1])
    args = parser.parse_args()
    with args.log.open(encoding="utf-8", errors="replace") as log:
        ranks = parse_stages(log)
    result = summarize_ranks(ranks)
    if not result:
        parser.error("No host timestamps found. Enable dflash_timing_trace and DFLASH_STAGE_TRACE.")
    if args.rounds:
        result = {"by_rank": result, "handoff_rounds": host_rounds(ranks, sorted(set(args.ranks)))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
