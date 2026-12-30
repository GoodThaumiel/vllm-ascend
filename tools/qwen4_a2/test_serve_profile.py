# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the local service profile, timing alignment and rank reporting."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import b4_profile_check as check
import b4_step_gaps as gaps
import launch
import serve_profile as client
import serve_report as report
import serve_trace as trace
import serve_worker as worker


def options(tp, **changes):
    args = dict(
        mode="full", benchmark=True, b4_v3=True, tp=tp, model="/model", port=18791, kernel=[], profile_dir=Path("/out")
    )
    return NS(**(args | changes))


def record(rank):
    batch = dict(step=1, n=2, pre=0, actual=8, padded=8, draft=6, phase="decode")
    parts = [
        dict(
            step=1,
            part=name,
            start_ns=1000000 + lo * 1000,
            end_ns=1000000 + hi * 1000,
            offset_ms=lo / 1000,
            event_ms=(hi - lo) / 1000,
        )
        for name, lo, hi in [("execute", 0, 100), ("sample_tokens", 110, 200), ("mtp", 150, 190)]
    ]
    return dict(rank=rank, steps=2, batches=[batch], parts=parts)


def fixture(root, tp):
    info = dict(
        schema="q4_serving_1",
        tp=tp,
        worker="B4V3Worker",
        versions={},
        input_sha256="test",
        complete=True,
        runs=[
            dict(
                c=5, clean=dict(concurrency=5, e2e_ms=444), events=dict(captured=1), trace=dict(captured=1, requested=1)
            )
        ],
    )
    client.write(root / "plan.json", info)
    for rank in range(tp):
        for wave in ("events", "trace"):
            path = root / f"c5/{wave}/rank{rank}"
            path.mkdir(parents=True)
            client.write(path / "boundaries.json", record(rank))
        out = path / "rank_ascend_pt/ASCEND_PROFILER_OUTPUT"
        out.mkdir(parents=True)
        (out / "kernel_details.csv").write_text(
            "Start Time(us),Duration(us),Type,Name,Accelerator Core,Block Num,aicore_time(us),aic_mac_time(us)\n"
            "1000,50,GroupedMatmul,abc,AI_CORE,20,48,24\n"
            "1030,20,hcom_allReduce_,hcom_allReduce__1,COMMUNICATION,0,,\n"
            "1030,20,,AivKernel,COMMUNICATION,0,,\n"
            "1060,20,hcom_allReduce_,hcom_allReduce__2,COMMUNICATION,0,,\n"
            "1160,10,GatherV2,xyz,AI_VECTOR_CORE,20,,\n"
        )
        comm = {
            f"hcom_allReduce__{i}@group": {
                "Communication Time Info": {"Wait Time(ms)": 0.01, "Transit Time(ms)": 0.005}
            }
            for i in (1, 2)
        }
        client.write(out / "communication.json", dict(step=dict(collective=comm)))
        api = [dict(ph="X", name="Runtime@rtLaunch", ts=1033, dur=5)]
        for i, us in enumerate((0, 100, 110, 150, 190, 200)):
            for name in ("AscendCL@aclrtRecordEvent", "EVENT RECORD"):
                api.append(dict(name=name, ph="X", ts=1000 + us, dur=1, args=dict(connection_id=i)))
        client.write(out / "trace_view.json", api if rank % 2 else dict(traceEvents=api))


class ServiceTest(unittest.TestCase):
    def test_launch(self):
        for tp in (2, 4, 8):
            cmd = launch.command(options(tp))
            self.assertIn("serve_worker.ServiceProfile", cmd)
            self.assertIn("b4_runtime.B4V3Worker", cmd)
            self.assertTrue(json.loads(cmd[cmd.index("--profiler-config") + 1])["ignore_frontend"])
            self.assertNotIn("--worker-extension-cls", launch.command(options(tp, profile_dir=None)))
        for settings in [
            dict(verify_step=True),
            dict(benchmark=False),
            dict(profile_dir=Path("rel")),
            dict(mode="check"),
        ]:
            with self.assertRaises(ValueError):
                launch.command(options(4, **settings))

    def test_select(self):
        batches = [dict(step=i, phase=k, n=1) for i, k in enumerate(("decode", "decode", "mix", "prefill", "mix"))]
        self.assertEqual(client.choose(batches, 3), 1)
        self.assertEqual(client.choose(batches, 0), 0)
        for pre, phase in [([True, True], "prefill"), ([True, False], "mix"), ([False, False], "decode")]:
            batch = NS(num_reqs=2, is_prefilling_np=pre, num_tokens=6, num_tokens_after_padding=8, num_draft_tokens=3)
            self.assertEqual(worker.describe(batch, 7)["phase"], phase)

    def test_finish_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run/c1"
            path.mkdir(parents=True)
            with (
                patch.object(client, "rpc", return_value=[dict(rank=0), dict(rank=1)]) as rpc,
                self.assertRaisesRegex(RuntimeError, "send failed"),
            ):
                client.run_capture(1, path, 2, "trace", 0, 8, MagicMock(side_effect=RuntimeError("send failed")))
            self.assertEqual([x.args[1] for x in rpc.call_args_list], ["begin", "finish"])
            self.assertEqual(rpc.call_args_list[0].args[2], rpc.call_args_list[1].args[2])

    def test_client_roundtrip(self):
        import io

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "flat.json"
            source.write_text(json.dumps([[{"role": "user", "content": "redacted-test"}]] * 5))
            args = NS(
                port=18791,
                tp=4,
                data=source,
                concurrency=[1, 5],
                requests=5,
                out=root / "demo",
                start_step=None,
                trace_steps=1,
                events_only=False,
            )
            calls = []

            def request(port, route, payload=None):
                if route == "v1/models":
                    return io.BytesIO(b'{"data":[{"id":"perf35"}]}')
                self.assertEqual(route, "collective_rpc")
                method = payload["method"]
                rows = []
                for i in range(4):
                    row = dict(rank=i)
                    if method == "q4_profile_info":
                        row.update(
                            busy=False,
                            tp=4,
                            folder=str(root.resolve()),
                            worker="B4V3Worker",
                            torch="mock",
                            vllm="mock",
                            torch_npu="mock",
                            device="B4",
                        )
                    elif method == "q4_profile_finish":
                        sub = root / payload["args"][0] / f"rank{i}"
                        sub.mkdir()
                        client.write(sub / "boundaries.json", record(i))
                        row.update(captured=1, steps=2)
                    else:
                        self.assertEqual(method, "q4_profile_begin")
                        calls.append(payload["args"][1])
                    rows.append(row)
                return io.BytesIO(json.dumps(dict(results=rows)).encode())

            with (
                patch.object(client.replay, "metrics"),
                patch.object(client.replay, "request", request),
                patch.object(client.replay, "wave", return_value={}) as wave,
                patch.object(client.replay, "summarize", return_value={"e2e_ms": 300}),
                patch.object(client.os, "umask"),
            ):
                client.capture(args)
            self.assertEqual(wave.call_count, 7)
            self.assertEqual(calls, (["events"] * 4 + ["trace"] * 4) * 2)
            self.assertTrue((args.out / "c5/trace/rank3/boundaries.json").exists())
            self.assertNotIn("redacted-test", (args.out / "plan.json").read_text())
            self.assertTrue(report.read(args.out / "plan.json")["complete"])

    def test_restore(self):
        import torch

        class Event:
            tick = 0

            def __init__(self, **kwargs):
                pass

            def record(self):
                Event.tick += 1
                self.time = Event.tick

            def elapsed_time(self, other):
                return other.time - self.time

        class Runner:
            def execute_model(self):
                return self.sample()

            def sample_tokens(self):
                return 1

        r = Runner()
        r.sample = lambda: 2
        batch = NS(num_reqs=1, is_prefilling_np=[False], num_tokens=4, num_tokens_after_padding=4, num_draft_tokens=3)
        r.execute_model_state = NS(input_batch=batch)
        r.cudagraph_manager = r.speculator = r.model_state = NS()
        old = vars(r).copy()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(torch, "npu", NS(Event=Event, synchronize=lambda: None), create=True),
        ):
            w = NS(rank=0, model_runner=r, vllm_config=NS(profiler_config=NS(torch_profiler_dir=tmp)))
            win = worker.Window(w, "a" * 32, "events", 0, 0)
            win.install()
            self.assertEqual(r.execute_model(), 2)
            r.sample_tokens()
            self.assertEqual(win.close()["captured"], 1)
            self.assertEqual(old, vars(r))
            with self.assertRaises(ValueError):
                worker.Window(w, "../bad", "trace", 0, 0)

    def test_report(self):
        for tp in (2, 4, 8):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fixture(root, tp)
                key = report.report(root)
                row = key["segments"][0]
                self.assertEqual(len(key["phases"]), tp)
                self.assertEqual(row["collectives"], 2 * tp)
                self.assertEqual(row["overlap_ms"], 0.02)
                self.assertEqual(row["first_two_ar_wait_ms"], 0.02)
                self.assertEqual(row["first_two_ar_transit_ms"], 0.01)
                self.assertEqual(key["phases"][0]["worker_ms"], 0.2)
                self.assertEqual(key["operators"][0]["name"], "GroupedMatmul")
                self.assertTrue(any(x["name"] == "rtLaunch" for x in key["runtime"]))
                self.assertTrue((root / "report/report.html").is_file())
                self.assertEqual(key, report.read(root / "report/key.json"))

    def test_missing_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, 2)
            for f in root.rglob("communication.json"):
                f.unlink()
            key = report.report(root)
            self.assertIsNone(key["segments"][0]["wait_ms"])
            self.assertTrue(any("HCCL" in v for v in key["warnings"]))
            (root / "c5/trace/rank1/boundaries.json").unlink()
            key = report.report(root)
            self.assertFalse(key["segments"])
            self.assertTrue(key["phases"])
            self.assertFalse((root / "report/operators.csv").exists())
            self.assertNotIn(tmp, json.dumps(key))
        with self.assertRaises(ValueError):
            trace.intervals(record(0)["parts"], [1, 3, 4])


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        fixture(self.root, 4)
        self.out = self.root / "report"

    def test_empty_worker_steps_and_nested_marker_collision(self):
        for path in self.root.rglob("boundaries.json"):
            rec = report.read(path)
            # A gap in worker IDs and a final no-forward execute.
            rec["parts"].append(dict(rec["parts"][0], step=2, offset_ms=0.3))
            if path.parent.parent.name == "events":
                rec["batches"].append(dict(rec["batches"][0], step=3))
                rec["parts"].extend(dict(p, step=3, offset_ms=p["offset_ms"] + 1) for p in rec["parts"][:3])
                rec["parts"].append(dict(rec["parts"][0], step=4, offset_ms=2))
            else:
                rec["parts"].append(dict(rec["parts"][0], part="full", offset_ms=0.0001, event_ms=0.0998))
            client.write(path, rec)
        plan = report.read(self.root / "plan.json")
        plan["runs"][0]["events"]["captured"] = 2
        plan["runs"][0]["trace"]["requested"] = 2
        client.write(self.root / "plan.json", plan)
        key = report.report(self.root)
        self.assertEqual(key["graph_hits"][0]["steps"], 2)
        self.assertEqual(key["step_gaps"], [])
        self.assertTrue(key["segments"])
        self.assertEqual({x["alignment"] for x in key["audit"]}, {"stage"})
        self.assertEqual(report.read(self.out / "check.json"), check.inspect(self.root, True))
        self.assertEqual(report.read(self.out / "gaps.json"), gaps.run(self.root))
        self.assertEqual(gaps.run(self.root)["c5_events"]["skipped_nonadjacent"], 1)

    def test_partial_rank_and_retry(self):
        path = next((self.root / "c5/trace/rank0").rglob("trace_view.json"))
        original = path.read_bytes()
        client.write(path, [])
        key = report.report(self.root, True)
        self.assertFalse(key["segments"])
        self.assertTrue(key["graph_hits"])
        self.assertEqual([row["rank"] for row in key["audit"] if row["status"] == "aligned"], [1, 2, 3])
        self.assertTrue((self.out / "partial_segments.csv").exists())
        self.assertFalse((self.out / "segments.csv").exists())
        path.write_bytes(original)
        self.assertTrue(report.report(self.root)["segments"])
        self.assertFalse((self.out / "partial_segments.csv").exists())

    def test_export_remaining_ranks(self):
        # Failed first export must not prevent ranks 1–3 from exporting.
        raw = {}
        for path in self.root.rglob("kernel_details.csv"):
            raw[path.parents[2]] = (path, path.read_bytes())
            path.unlink()

        def export(path, **opts):
            if Path(path).name == "rank0":
                raise RuntimeError("failed export")
            file, data = raw[Path(path)]
            file.write_bytes(data)

        module = NS(analyse=MagicMock(side_effect=export))
        with patch.dict("sys.modules", {"torch_npu.profiler.profiler": module}):
            key = report.report(self.root, True)
        self.assertEqual(module.analyse.call_count, 4)
        self.assertEqual([r["status"] for r in key["audit"]], ["RuntimeError"] + ["aligned"] * 3)

    def test_gap_and_cross_rank_mismatch(self):
        plan = report.read(self.root / "plan.json")
        plan["runs"][0]["events"]["captured"] = 2
        client.write(self.root / "plan.json", plan)
        for path in (self.root / "c5/events").rglob("boundaries.json"):
            rec = report.read(path)
            rec["batches"].append(dict(rec["batches"][0], step=2))
            rec["parts"].extend(
                dict(
                    p,
                    step=2,
                    start_ns=p["start_ns"] + 3000000,
                    end_ns=p["end_ns"] + 3000000,
                    offset_ms=p["offset_ms"] + 6,
                )
                for p in rec["parts"][:]
            )
            client.write(path, rec)
        key = report.report(self.root)
        self.assertEqual(key["step_gaps"][0]["event_p50_ms"], 5.8)
        self.assertEqual(key["step_gaps"][0]["host_p50_ms"], 2.8)
        self.assertEqual(key["step_gaps"][0]["event_ge_5ms"], 1)
        rec["parts"].append(dict(rec["parts"][0], part="full", step=2))
        client.write(path, rec)
        self.assertEqual(gaps.run(self.root)["c5_events"]["batches"], 1)
        self.assertEqual(check.inspect(self.root)["waves"]["c5_events"]["unpaired_ids"], [2])

    def test_required_marker_missing(self):
        parts = record(0)["parts"]
        parts.append(dict(parts[0], part="inputs"))
        with self.assertRaises(ValueError):
            trace.intervals(parts, [1000, 101000, 111000, 151000, 201000])

    def test_next_step_interval(self):
        parts = record(0)["parts"]
        parts += [dict(p, step=2, offset_ms=p["offset_ms"] + 6) for p in parts]
        markers = sorted(t + 1000000 for p in parts for t in trace.bounds(p))
        windows, _ = trace.intervals(parts, markers)
        self.assertIn((1, "to_next_step", 1200000, 7000000), windows)

    def test_close_events_get_distinct_real_markers(self):
        # At 100 and 100.2 us nearest lookup reuses the first event. Both
        # real markers are available within tolerance in chronological order.
        rec = record(0)
        rec["parts"][1].update(offset_ms=0.1002, event_ms=0.0998)
        markers = [1000000, 1100000, 1100700, 1150000, 1190000, 1200000]
        audit = {}
        windows, err = trace.intervals(rec["parts"], markers, audit=audit)
        self.assertEqual(audit["alignment"], "stage")
        self.assertEqual(audit["matched_edges"], 6)
        self.assertEqual(windows[0], (1, "target", 1000000, 1100000))
        self.assertLessEqual(err, 0.5)
        with self.assertRaises(ValueError):
            trace.intervals(rec["parts"], markers[:2] + markers[3:])
