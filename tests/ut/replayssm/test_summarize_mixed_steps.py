# SPDX-License-Identifier: Apache-2.0
import unittest

from experimental.dflash_310p_ascendc.summarize_mixed_steps import summarize

EPOCH_NS = 1_790_000_000_000_000_000


def phase(rank, step, name, time_ms, **fields):
    host_ns = time_ms * 1_000_000
    entry = {"host_ns": host_ns, "epoch_ns": EPOCH_NS + host_ns, **fields}
    return f"310P DFlash stage rank={rank} step={step} phase={name} {entry}"


def stages(rank, step, time_ms, query, remaining, *, target="NONE", draft="NONE", groups=None):
    begin = phase(
        rank, step, "target_input_begin", time_ms, rows=len(query), tokens=sum(query),
        max_query=max(query), spec_rows=sum(q > 1 and r == 0 for q, r in zip(query, remaining)),
        query_lens=query, remaining_prompt_lens=remaining,
    )
    trace = [
        begin,
        phase(rank, step, "target_forward_begin", time_ms + 1, mode=target, tokens=sum(query)),
        phase(rank, step, "draft_forward_begin", time_ms + 2, mode=draft),
    ]
    if groups is not None:
        trace.append(phase(rank, step, "target_attention_groups", time_ms + 2, groups=groups))
    return trace


class MixedStepsTest(unittest.TestCase):
    def test_groups_shapes_and_wall_are_per_rank(self):
        lines = []
        for rank, offset in enumerate((0, 5)):
            lines += stages(rank, 1, 10 + offset, [2048], [2048])
            lines += stages(rank, 2, 40 + offset, [4096, 6, 1], [4096, 0, 0], groups=[
                {"columns": 72, "segments": 66, "layers": 8},
                {"columns": 72, "segments": 0, "layers": 2},
            ])
            lines += stages(rank, 3, 140 + offset, [6, 6], [0, 0], target="FULL", draft="FULL")
            lines += stages(rank, 4, 180 + offset, [6], [0], target="FULL")
            lines += stages(rank, 5, 200 + offset, [6], [0], target="FULL", draft="FULL")
        result = summarize(lines, ranks=(0, 1, 2))
        self.assertEqual(result["missing_ranks"], [2])
        self.assertNotIn("wall_ms", result)
        for rank in (0, 1):
            row = result["by_rank"][rank]
            self.assertEqual(row["completed_intervals"], 4)
            self.assertEqual(row["observed_completed_interval_wall_ms"], 190)
            self.assertEqual(row["excluded_intervals"], {"last_step_without_end": 1})
            phases = row["phases"]
            self.assertEqual({name: value["wall_ms"] for name, value in phases.items()}, {
                "prefill_only": 30, "mixed": 100, "full_decode": 40, "other_decode": 20, "unclassified": 0,
            })
            mixed = phases["mixed"]
            self.assertEqual(mixed["shape_distribution"], [{
                "requests": 3, "query_tokens": 4103, "prefill_tokens": 4096, "decode_tokens": 7,
                "spec_requests": 1, "max_query": 4096, "target": "NONE", "draft": "NONE", "count": 1,
                "wall_ms": 100.0, "p50_ms": 100.0,
            }])
            groups = mixed["attention_groups"]
            self.assertEqual((groups["hit_groups"], groups["miss_groups"], groups["wall_ms_with_any_group_hit"]),
                             (1, 1, 100))
            self.assertEqual(phases["prefill_only"]["attention_groups"]["missing_group_phase_intervals"], 1)

    def test_duplicate_and_missing_records_do_not_create_intervals(self):
        lines = stages(0, 1, 1, [6], [0])
        second = stages(0, 2, 10, [6], [0])
        lines += second + second[:1]
        lines += stages(0, 3, 20, [6], [0])
        lines += [phase(0, 5, "target_forward_begin", 30)]
        lines += stages(0, 6, 40, [6], [0])
        result = summarize(lines)["by_rank"][0]
        self.assertEqual(result["duplicate_records"], 1)
        self.assertEqual(result["duplicate_steps"], 1)
        self.assertEqual(result["missing_step_ids_within_observed_range"], 1)
        self.assertEqual(result["completed_intervals"], 0)
        self.assertEqual(result["excluded_intervals"], {
            "duplicate_phase": 2, "missing_next_begin": 1, "missing_begin": 1, "last_step_without_end": 1,
        })

    def test_window_needs_completed_boundaries_and_legacy_shape_is_unknown(self):
        lines = stages(0, 1, 10, [2048], [2048])
        lines += stages(0, 2, 20, [2048, 6], [2048, 0])
        lines += [phase(0, 3, "target_input_begin", 50, rows=2, tokens=12, spec_rows=2)]
        lines += [phase(0, 3, "target_forward_begin", 51, mode="FULL")]
        lines += stages(0, 4, 60, [6], [0])
        window = summarize(lines, start_step=2, stop_step=3)["by_rank"][0]
        self.assertEqual(window["completed_intervals"], 1)
        self.assertEqual(window["observed_completed_interval_wall_ms"], 30)
        window = summarize(lines, start_epoch_ns=EPOCH_NS + 20_000_000,
                           stop_epoch_ns=EPOCH_NS + 55_000_000)["by_rank"][0]
        self.assertEqual(window["completed_intervals"], 1)
        self.assertEqual(window["excluded_intervals"]["crosses_window_end"], 1)
        client = window["client_window"]
        self.assertEqual(client["duration_ms"], 35)
        self.assertEqual(client["window_minus_observed_ms"], 5)
        self.assertAlmostEqual(client["phase_fraction"]["mixed"], 30 / 35)
        self.assertAlmostEqual(client["observed_interval_fraction"], 30 / 35)
        phases = summarize(lines)["by_rank"][0]["phases"]
        self.assertEqual(phases["other_decode"]["completed_intervals"], 0)
        self.assertEqual(phases["unclassified"]["completed_intervals"], 1)
        self.assertEqual(phases["unclassified"]["wall_ms"], 10)

    def test_projection_hits_distinguish_zero_missing_duplicate_and_invalid(self):
        lines = []
        for step in range(1, 8):
            lines += stages(0, step, step * 10, [4096, 6], [4096, 0])
        projections = {
            1: {"qkvz_pad": 30, "gdn_out_split": 30},
            2: {},
            3: {"qkvz_pad": 30, "attn_out_split": 10},
            4: {"qkvz_pad": 30},
            6: {"qkvz_pad": -1},
        }
        for step, hits in projections.items():
            item = phase(0, step, "target_forward_enqueued", step * 10 + 3, prefill_projection_hits=hits)
            lines.append(item)
            if step == 4:
                lines.append(item)
        result = summarize(lines)["by_rank"][0]
        self.assertEqual(result["completed_intervals"], 6)
        self.assertEqual(result["duplicate_records"], 1)
        self.assertEqual(result["phases"]["mixed"]["prefill_projections"], {
            "reported_intervals": 3, "intervals_with_any_hit": 2, "missing_hit_field_intervals": 1,
            "invalid_hit_field_intervals": 1, "duplicate_phase_intervals": 1,
            "by_projection": {
                "qkvz_pad": {"hit_intervals": 2, "logical_layer_calls": 60},
                "gdn_out_split": {"hit_intervals": 1, "logical_layer_calls": 30},
                "attn_out_split": {"hit_intervals": 1, "logical_layer_calls": 10},
            },
        })

    def test_host_timeline_only_uses_complete_ordered_markers(self):
        lines = []
        for step, start in enumerate((10, 110, 160), start=1):
            lines += stages(0, step, start, [60, 6], [60, 0])
        lines += [
            phase(0, 1, "target_forward_enqueued", 12),
            phase(0, 1, "draft_forward_enqueued", 60),
            phase(0, 2, "target_forward_enqueued", 115),  # later than draft begin at 112
            phase(0, 2, "draft_forward_enqueued", 130),
        ]
        mixed = summarize(lines)["by_rank"][0]["phases"]["mixed"]
        timeline = mixed["host_submission_timeline"]
        self.assertEqual((timeline["complete_intervals"], timeline["unavailable_intervals"]), (1, 1))
        self.assertEqual(mixed["wall_ms"], 150)
        times = timeline["intervals_ms"]
        self.assertEqual(sum(item["sum"] for item in times.values()), 100)
        self.assertEqual(times["draft_enqueued_to_next_target_input"]["sum"], 50)
        self.assertEqual(times["target_enqueued_to_draft_begin"]["sum"], 0)

    def test_scheduled_work_and_preemption_events_use_completed_intervals(self):
        lines = stages(0, 1, 10, [2064, 6], [2064, 0])
        lines[0] = phase(0, 1, "target_input_begin", 10, rows=2, tokens=2070, query_lens=[2064, 6],
                         remaining_prompt_lens=[2064, 0], preempted=["a", "b"], resumed=[])
        lines += stages(0, 2, 30, [2064, 6], [2064, 0])
        lines += stages(0, 3, 40, [2064, 6], [2064, 0])
        work = summarize(lines)["by_rank"][0]["phases"]["mixed"]["scheduled_work"]
        self.assertEqual(work, {
            "classified_intervals": 2, "scheduled_prefill_tokens": 4128, "scheduled_decode_positions": 12,
            "preempted_reporting_intervals": 1, "preempted_request_events": 2,
            "resumed_reporting_intervals": 1, "resumed_request_events": 0,
        })

    def test_invalid_query_rows_are_unclassified_even_when_modes_are_full(self):
        lines = stages(0, 1, 10, [6, 6], [0], target="FULL", draft="FULL")
        lines += stages(0, 2, 20, [6, 6], [0, 0], target="FULL", draft="FULL")
        phases = summarize(lines)["by_rank"][0]["phases"]
        self.assertEqual(phases["full_decode"]["completed_intervals"], 0)
        self.assertEqual(phases["other_decode"]["completed_intervals"], 0)
        self.assertEqual(phases["unclassified"]["completed_intervals"], 1)

    def test_two_call_groups_record_actual_hits_without_query_segmentation(self):
        lines = stages(0, 1, 10, [6, 528], [0, 528], groups=[
            {"columns": 72, "segments": 0, "layers": 5, "two_call_layers": 4},
            {"columns": 72, "segments": 0, "layers": 5},
        ])
        lines += stages(0, 2, 35, [6], [0])
        groups = summarize(lines)["by_rank"][0]["phases"]["mixed"]["attention_groups"]
        self.assertEqual(groups["intervals_with_any_group_hit"], 1)
        self.assertEqual((groups["hit_groups"], groups["miss_groups"], groups["two_call_groups"]), (1, 1, 1))
        self.assertEqual(groups["two_call_layer_calls"], 4)
        self.assertEqual(groups["wall_ms_with_any_group_hit"], 25)


if __name__ == "__main__":
    unittest.main()
