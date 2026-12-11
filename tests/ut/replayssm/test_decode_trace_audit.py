# SPDX-License-Identifier: Apache-2.0
import io
import json
import unittest

from experimental.dflash_310p_ascendc.summarize_graph_gaps import host_rounds, parse_stages, summarize_ranks
from scripts.replayssm.audit_310p_decode_trace import inspect, read_trace_events


def task(pid, stream, task_id, start, duration, name, kind):
    return {
        "pid": pid, "tid": stream, "ts": start, "dur": duration, "ph": "X", "name": name,
        "args": {"Physic Stream Id": stream, "Task Id": task_id, "Task Type": kind, "connection_id": 376},
    }


class DecodeTraceAuditTest(unittest.TestCase):
    def test_trace_array_crosses_read_boundaries(self):
        events = [
            {"ph": "X", "name": 'a string with ] and " inside', "ts": "0.1", "dur": 4500},
            {"ph": "M", "args": {"labels": "NPU 0"}},
        ]
        for trace in (events, {"traceEvents": events}, []):
            with self.subTest(trace=type(trace).__name__):
                source = io.StringIO(" \n" + json.dumps(trace))
                expected = trace["traceEvents"] if isinstance(trace, dict) else trace
                self.assertEqual(list(read_trace_events(source, block_size=11)), expected)

    def test_wait_uses_nearest_same_device_record_and_op_uses_replay_timestamp(self):
        trace = []
        for pid, device in ((10, 0), (20, 1)):
            trace.extend([
                {"pid": pid, "ph": "M", "name": "process_name", "args": {"name": "Ascend Hardware"}},
                {"pid": pid, "ph": "M", "name": "process_labels", "args": {"labels": f"NPU {device}"}},
            ])
        for start in (100, 150):
            trace.extend([
                task(10, 45, 3, start, 20, "TopKV2", "AI_VECTOR_CORE"),
                task(10, 22, 4, start, 15, "TopKV2", "AI_CORE"),
                task(10, 22, 5, start + 15, 5, "EVENT WAIT", "EVENT WAIT"),
                task(10, 45, 4, start + 20, 0, "EVENT RECORD", "EVENT RECORD"),
            ])
        trace.append(task(20, 45, 4, 120, 0, "EVENT RECORD", "EVENT RECORD"))
        rows = [
            {"Device_id": device, "Stream ID": "45", "Task ID": "3", "Task Start Time(us)": start,
             "Task Duration(us)": "20", "Op Name": name}
            for device, start, name in (("0", "100", "replay1"), ("0", "150", "replay2"), ("1", "150", "other_device"))
        ]
        result = inspect(trace, start=90, end=180, min_duration=1, limit=10, op_rows=rows)
        waits = [event for event in result["events"] if event["event"]["name"] == "EVENT WAIT"]
        self.assertEqual(len(waits), 2)
        for wait in waits:
            candidate = wait["same_device_wait_record_candidates"][0]
            self.assertEqual(candidate["record"]["device"], "0")
            self.assertEqual(candidate["record_start_minus_wait_end_us"], 0.0)
            self.assertEqual(candidate["preceding_compute_on_record_stream"]["name"], "TopKV2")
        vectors = [event for event in result["events"] if event["event"]["args"]["Task Type"] == "AI_VECTOR_CORE"]
        self.assertEqual(
            [[row["name"] for row in event["matching_op_summary_rows"]] for event in vectors],
            [["replay1"], ["replay2"]],
        )
        device0 = result["device_window_coverage"][0]
        self.assertEqual(device0["task_sum_us"], 80)
        self.assertEqual(device0["task_union_us"], 40)
        self.assertEqual(device0["window_without_observed_device_tasks_us"], 50)

    def test_notify_display_names_match_id_connection_and_device(self):
        trace = []
        for pid, device in ((10, 0), (20, 1)):
            trace.extend([
                {"pid": pid, "ph": "M", "name": "process_name", "args": {"name": "Ascend Hardware"}},
                {"pid": pid, "ph": "M", "name": "process_labels", "args": {"labels": f"NPU {device}"}},
            ])
        wait = task(10, 22, 5, 50, 50, "Notify Wait", "HCCL")
        wait["args"]["Notify ID"] = 42
        trace.extend([wait, task(10, 45, 3, 70, 20, "TopKV2", "AI_VECTOR_CORE")])
        for pid, stream, start, notify, connection, device in (
            (10, 45, 99, "0042", 376, 0),
            (10, 46, 100, 41, 376, 0),
            (10, 47, 100, 42, 377, 0),
            (10, 48, 100, 42, 376, 1),
            (10, 49, 100, 42, None, 0),
            (20, 45, 100, 42, 376, 1),
        ):
            record = task(pid, stream, 4, start, 2, "Notify Record", "HCCL")
            record["args"].update({"Notify Id": notify, "connection_id": connection, "Device ID": device})
            trace.append(record)
        report = inspect(trace, start=0, end=150, min_duration=25, limit=10)
        (entry,) = report["events"]
        (candidate,) = entry["same_device_wait_record_candidates"]
        self.assertEqual(candidate["record"]["tid"], 45)
        self.assertEqual(candidate["record_start_minus_wait_end_us"], -1)
        self.assertEqual(candidate["preceding_compute_on_record_stream"]["name"], "TopKV2")
        self.assertFalse(entry["wait_record_ambiguous"])
        self.assertEqual(report["device_window_coverage"][0]["work_union_excluding_wait_and_signal_us"], 20)

    def test_notify_without_connection_keeps_ambiguous_candidates(self):
        trace = [{"pid": 10, "ph": "M", "name": "process_name", "args": {"name": "Ascend Hardware"}}]
        trace.extend([
            task(10, 22, 5, 50, 50, "Notify Wait", "HCCL"),
            task(10, 45, 4, 99.5, 0, "Notify Record", "HCCL"),
            task(10, 46, 4, 100.5, 0, "Record Notify", "HCCL"),
        ])
        for event in trace[1:]:
            event["args"].pop("connection_id")
            event["args"]["Notify ID"] = 42
        report = inspect(trace, start=0, end=150, min_duration=25, limit=10)
        (entry,) = report["events"]
        self.assertTrue(entry["wait_record_ambiguous"])
        self.assertEqual(
            [candidate["record"]["tid"] for candidate in entry["same_device_wait_record_candidates"]], [45, 46]
        )

    def test_aligns_full_handoffs_by_step_and_checks_shapes(self):
        lines = []

        def log(rank, step, phase, ns, **kwargs):
            fields = {"host_ns": ns, "epoch_ns": 10**12 + ns, **kwargs}
            lines.append(f"310P DFlash stage rank={rank} step={step} phase={phase} {fields}")

        for rank, offset in ((0, 0), (1, 2000)):
            log(rank, 3, "target_forward_begin", 1000 + offset, mode="FULL", tokens=384)
            log(rank, 3, "draft_forward_begin", 7000 + offset, mode="FULL", tokens=384)
            log(rank, 3, "draft_forward_enqueued", 9000 + offset)
            log(rank, 3, "sampled_bookkeeping_begin", 10000 + offset)
            log(rank, 3, "sampled_bookkeeping_end", 11000 + offset)
            log(rank, 3, "sampled_result_ready", 15000 + offset)
            log(rank, 4, "target_input_begin", 21000 + offset, rows=64, tokens=384, draft_lens=[5] * 64)
            log(rank, 4, "target_input_device_prepare", 25000 + offset)
            log(rank, 4, "target_input_end", 26000 + offset)
            log(rank, 4, "target_mrope_begin", 27000 + offset)
            log(rank, 4, "target_mrope_enqueued", 29000 + offset, device_kernel=True)
            log(rank, 4, "target_forward_begin", 31000 + offset, mode="FULL", tokens=384)
        ranks = parse_stages(lines)
        totals = summarize_ranks(ranks)
        self.assertEqual(totals[0]["target_preparation"], {"FULL:device": 1})
        self.assertEqual(totals[0]["target_mrope"], {"FULL:text_kernel": 1})
        self.assertEqual(totals[1]["host_intervals_us"]["draft_submit_to_next_target_input"]["p50"], 12)
        self.assertEqual(totals[1]["host_intervals_us"]["sampled_bookkeeping"]["p50"], 1)
        self.assertEqual(totals[1]["host_intervals_us"]["result_ready_to_next_target_input"]["p50"], 6)
        result = host_rounds(ranks, [0, 1])
        self.assertEqual(result["matched_round_count"], 1)
        self.assertEqual(result["unpaired_or_ineligible_step_count"], 1)
        sample = result["rounds"][0]
        self.assertEqual(sample["target_submit_rank_skew_us"], 2)
        self.assertEqual(sample["by_rank"][1]["input_to_target_submit_us"], 10)
        self.assertEqual(sample["by_rank"][1]["draft_submit_to_result_ready_us"], 6)
        self.assertEqual(sample["by_rank"][1]["result_ready_to_input_us"], 6)
        self.assertEqual(sample["by_rank"][1]["host_epoch_window_us"], [1000000011, 1000000033])
        ranks[1][4]["target_input_begin"]["rows"] = 63
        self.assertEqual(host_rounds(ranks, [0, 1])["matched_round_count"], 0)


if __name__ == "__main__":
    unittest.main()
