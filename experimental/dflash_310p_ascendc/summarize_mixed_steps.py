# SPDX-License-Identifier: Apache-2.0
"""Reduce 310P DFlash timing traces to per-rank scheduling intervals."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from experimental.dflash_310p_ascendc.summarize_graph_gaps import STAGE, parse_stages, stats

BEGIN = "target_input_begin"
PROJECTION_PHASE = "target_forward_enqueued"
ATTENTION_PHASE = "target_attention_groups"
PHASES = ("prefill_only", "mixed", "full_decode", "other_decode", "unclassified")
SHAPE_FIELDS = (
    "requests", "query_tokens", "prefill_tokens", "decode_tokens", "spec_requests", "max_query", "target", "draft"
)
CRITICAL = {BEGIN, "target_forward_begin", "draft_forward_begin"}
SUBMISSION_MARKERS = (
    BEGIN, "target_forward_begin", PROJECTION_PHASE, "draft_forward_begin", "draft_forward_enqueued",
)
SUBMISSION_INTERVALS = (
    "target_preparation", "target_submission", "target_enqueued_to_draft_begin",
    "draft_submission", "draft_enqueued_to_next_target_input",
)


def parse_log(lines):
    occurrences = Counter()

    def traced_lines():
        for line in lines:
            if match := STAGE.search(line):
                rank, step, phase, _ = match.groups()
                occurrences[int(rank), int(step), phase] += 1
            yield line

    ranks = parse_stages(traced_lines())
    return ranks, {key: count - 1 for key, count in occurrences.items() if count > 1}


def shape_and_phase(phases):
    start = phases[BEGIN]
    query = start.get("query_lens")
    remaining = start.get("remaining_prompt_lens")
    rows, tokens = (positive_int(start.get(field)) for field in ("rows", "tokens"))
    target = phases.get("target_forward_begin", {}).get("mode")
    draft = phases.get("draft_forward_begin", {}).get("mode")
    prefill = decode = None
    if (
        rows is not None
        and tokens is not None
        and isinstance(query, (tuple, list))
        and isinstance(remaining, (tuple, list))
        and len(query) == len(remaining) == rows
        and all(type(n) is int and n >= 0 for n in (*query, *remaining))
        and sum(query) == tokens
    ):
        prefill = sum(min(q, prompt) for q, prompt in zip(query, remaining))
        decode = tokens - prefill
    shape = (rows, tokens, prefill, decode, start.get("spec_rows"), start.get("max_query"), target, draft)
    if prefill is None:
        return shape, "unclassified"
    if prefill and decode:
        return shape, "mixed"
    if prefill:
        return shape, "prefill_only"
    if prefill == 0 and decode and target == draft == "FULL":
        return shape, "full_decode"
    return shape, "other_decode"


def positive_int(value):
    return value if type(value) is int and value > 0 else None


def summarize(lines, *, ranks=None, start_step=None, stop_step=None, start_epoch_ns=None, stop_epoch_ns=None):
    parsed, duplicates = parse_log(lines)
    requested = sorted(parsed if ranks is None else set(ranks))
    result = {"scope": "per_rank_host_target_input_begin_to_next_step_begin", "by_rank": {},
              "missing_ranks": [rank for rank in requested if rank not in parsed]}
    for rank in requested:
        if rank not in parsed:
            continue
        steps = parsed[rank]
        rank_duplicates = {(step, phase): count for (owner, step, phase), count in duplicates.items() if owner == rank}
        ambiguous = {step for step, phase in rank_duplicates if phase in CRITICAL}
        excluded = Counter()
        durations = defaultdict(list)
        work = defaultdict(Counter)
        timelines = defaultdict(lambda: defaultdict(list))
        shapes = defaultdict(lambda: defaultdict(list))
        group_layouts = defaultdict(Counter)
        group_steps = defaultdict(Counter)
        hit_ms = Counter()
        projection_fields = defaultdict(Counter)
        projection_steps = defaultdict(Counter)
        projection_launches = defaultdict(Counter)
        last_step = max(steps)
        for step, phases in sorted(steps.items()):
            if (start_step is not None and step < start_step) or (stop_step is not None and step >= stop_step):
                excluded["outside_window"] += 1
                continue
            if BEGIN not in phases:
                excluded["missing_begin"] += 1
                continue
            begin = phases[BEGIN]
            if start_epoch_ns is not None or stop_epoch_ns is not None:
                epoch = begin.get("epoch_ns")
                if epoch is None:
                    excluded["missing_epoch"] += 1
                    continue
                if (start_epoch_ns is not None and epoch < start_epoch_ns) or (
                    stop_epoch_ns is not None and epoch >= stop_epoch_ns
                ):
                    excluded["outside_window"] += 1
                    continue
            if step in ambiguous or (step + 1, BEGIN) in rank_duplicates:
                excluded["duplicate_phase"] += 1
                continue
            if "target_forward_begin" not in phases:
                excluded["missing_target_forward"] += 1
                continue
            end = steps.get(step + 1, {}).get(BEGIN)
            if end is None:
                reason = "last_step_without_end" if step == last_step else "missing_next_begin"
                excluded[reason] += 1
                continue
            if stop_epoch_ns is not None:
                if end.get("epoch_ns") is None:
                    excluded["missing_epoch"] += 1
                    continue
                if end["epoch_ns"] > stop_epoch_ns:
                    excluded["crosses_window_end"] += 1
                    continue
            duration = (end["host_ns"] - begin["host_ns"]) / 1_000_000
            if duration < 0:
                excluded["nonmonotonic_begin"] += 1
                continue
            shape, phase = shape_and_phase(phases)
            durations[phase].append(duration)
            phase_work = work[phase]
            if shape[2] is not None:
                phase_work["classified_intervals"] += 1
                phase_work["scheduled_prefill_tokens"] += shape[2]
                phase_work["scheduled_decode_positions"] += shape[3]
            for field in ("preempted", "resumed"):
                events = begin.get(field)
                if isinstance(events, (tuple, list)):
                    phase_work[field + "_reporting_intervals"] += 1
                    phase_work[field + "_request_events"] += len(events)
            shapes[phase][shape].append(duration)

            if all(marker in phases and (step, marker) not in rank_duplicates for marker in SUBMISSION_MARKERS):
                boundaries = [phases[marker]["host_ns"] for marker in SUBMISSION_MARKERS] + [end["host_ns"]]
                if all(left <= right for left, right in zip(boundaries, boundaries[1:])):
                    for name, left, right in zip(SUBMISSION_INTERVALS, boundaries, boundaries[1:]):
                        timelines[phase][name].append((right - left) / 1_000_000)

            projection = phases.get(PROJECTION_PHASE, {}).get("prefill_projection_hits")
            if (step, PROJECTION_PHASE) in rank_duplicates:
                projection_fields[phase]["duplicate_phase_intervals"] += 1
            elif projection is None:
                projection_fields[phase]["missing_hit_field_intervals"] += 1
            elif not isinstance(projection, dict) or any(
                not isinstance(route, str) or type(count) is not int or count < 0 for route, count in projection.items()
            ):
                projection_fields[phase]["invalid_hit_field_intervals"] += 1
            else:
                projection_fields[phase]["reported_intervals"] += 1
                if any(projection.values()):
                    projection_fields[phase]["intervals_with_any_hit"] += 1
                for route, calls in projection.items():
                    if calls > 0:
                        projection_steps[phase][route] += 1
                        projection_launches[phase][route] += calls

            groups = phases.get(ATTENTION_PHASE, {}).get("groups")
            if (step, ATTENTION_PHASE) in rank_duplicates:
                group_steps[phase]["duplicate_group_phase_intervals"] += 1
                continue
            if groups is None:
                group_steps[phase]["missing_group_phase_intervals"] += 1
                continue
            group_steps[phase]["observed_group_phase_intervals"] += 1
            any_hit = False
            for group in groups:
                columns, segments, layers = group["columns"], group["segments"], group["layers"]
                two_call_layers = group.get("two_call_layers", 0)
                group_layouts[phase][columns, segments, layers, two_call_layers] += 1
                hit = segments > 0 or two_call_layers > 0
                if two_call_layers:
                    group_steps[phase]["two_call_groups"] += 1
                    group_steps[phase]["two_call_layer_calls"] += two_call_layers
                group_steps[phase]["hit_groups" if hit else "miss_groups"] += 1
                any_hit |= hit
            if any_hit:
                group_steps[phase]["intervals_with_any_group_hit"] += 1
                hit_ms[phase] += duration

        wall = sum(sum(values) for values in durations.values())
        summaries = {}
        for phase in PHASES:
            values = durations[phase]
            summaries[phase] = {
                "completed_intervals": len(values),
                "wall_ms": round(sum(values), 3),
                "wall_share": sum(values) / wall if wall else None,
                "scheduled_work": dict(work[phase]),
                "interval_ms": stats(values) if values else {},
                "host_submission_timeline": {
                    "complete_intervals": len(timelines[phase]["target_submission"]),
                    "unavailable_intervals": len(values) - len(timelines[phase]["target_submission"]),
                    "intervals_ms": {
                        name: {"sum": round(sum(series), 3), **stats(series)}
                        for name, series in timelines[phase].items() if series
                    },
                },
                "shape_distribution": [
                    {
                        **dict(zip(SHAPE_FIELDS, shape)), "count": len(series), "wall_ms": round(sum(series), 3),
                        "p50_ms": stats(series)["p50"],
                    }
                    for shape, series in sorted(shapes[phase].items(), key=lambda item: -len(item[1]))
                ],
                "attention_groups": {
                    **group_steps[phase],
                    "wall_ms_with_any_group_hit": round(hit_ms[phase], 3),
                    "layout_distribution": [
                        {"columns": columns, "segments": segments, "layers": layers, "count": count,
                         **({"two_call_layers": two_call} if two_call else {})}
                        for (columns, segments, layers, two_call), count in group_layouts[phase].most_common()
                    ],
                },
                "prefill_projections": {
                    "reported_intervals": projection_fields[phase]["reported_intervals"],
                    "intervals_with_any_hit": projection_fields[phase]["intervals_with_any_hit"],
                    "missing_hit_field_intervals": projection_fields[phase]["missing_hit_field_intervals"],
                    "invalid_hit_field_intervals": projection_fields[phase]["invalid_hit_field_intervals"],
                    "duplicate_phase_intervals": projection_fields[phase]["duplicate_phase_intervals"],
                    "by_projection": {
                        route: {"hit_intervals": count, "logical_layer_calls": projection_launches[phase][route]}
                        for route, count in sorted(projection_steps[phase].items())
                    },
                },
            }
        result["by_rank"][rank] = {
            "observed_steps": len(steps),
            "missing_step_ids_within_observed_range": max(steps) - min(steps) + 1 - len(steps),
            "duplicate_records": sum(rank_duplicates.values()),
            "duplicate_steps": len({step for step, _ in rank_duplicates}),
            "completed_intervals": sum(len(values) for values in durations.values()),
            "excluded_intervals": dict(excluded),
            "observed_completed_interval_wall_ms": round(wall, 3),
            "phases": summaries,
        }
        if start_epoch_ns is not None and stop_epoch_ns is not None:
            window_ms = (stop_epoch_ns - start_epoch_ns) / 1_000_000
            if window_ms <= 0:
                raise ValueError("The client time window must have a positive duration")
            result["by_rank"][rank]["client_window"] = {
                "duration_ms": window_ms,
                "observed_interval_fraction": wall / window_ms,
                "window_minus_observed_ms": round(window_ms - wall, 3),
                "phase_fraction": {phase: sum(durations[phase]) / window_ms for phase in PHASES},
            }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--ranks", type=int, nargs="+")
    parser.add_argument("--start-step", type=int)
    parser.add_argument(
        "--stop-step", type=int, help="Exclusive for start markers. Its begin may complete the prior step."
    )
    parser.add_argument("--start-epoch-ns", type=int)
    parser.add_argument("--stop-epoch-ns", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for start, stop in ((args.start_step, args.stop_step), (args.start_epoch_ns, args.stop_epoch_ns)):
        if start is not None and stop is not None and start >= stop:
            parser.error("The requested window must have an increasing start and stop")
    with args.log.open(encoding="utf-8", errors="replace") as log:
        report = summarize(log, ranks=args.ranks, start_step=args.start_step, stop_step=args.stop_step,
                           start_epoch_ns=args.start_epoch_ns, stop_epoch_ns=args.stop_epoch_ns)
    if not report["by_rank"]:
        parser.error("No matching host timestamps found. Enable dflash_timing_trace and DFLASH_STAGE_TRACE.")
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
