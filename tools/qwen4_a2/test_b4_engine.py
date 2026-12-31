# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the B4 EngineCore and worker timing join."""

import gc
import json
import tempfile
import unittest
from collections import deque
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS

import b4_engine_probe as probe
import b4_engine_report as analysis
import launch
import serve_profile as client
import serve_report as report
from test_b4_step import scheduler
from test_serve_profile import options


class Scheduler:
    def __init__(self):
        self.lengths = deque([4, 4, 0])

    def has_requests(self):
        return bool(self.lengths)

    def schedule(self, *args):
        rows = self.lengths.popleft()
        return NS(
            total_num_scheduled_tokens=rows,
            num_scheduled_tokens={"local": rows} if rows else {},
            pending_structured_output_tokens=False,
            has_structured_output_spec_decode=False,
        )

    def get_grammar_bitmask(self, output):
        return None

    def update_from_output(self, output, result):
        return {}


class Executor:
    def execute_model(self, scheduled, **kwargs):
        return object()

    def sample_tokens(self, grammar, **kwargs):
        return object()


class Core:
    def __init__(self):
        self.scheduler = Scheduler()
        self.batch_queue = deque(maxlen=2)
        self.batch_queue_size = 2
        self.async_scheduling = self.use_spec_decode = True
        self.is_mm_encoder_only = self.is_pooling_model = False
        self.deferred_step = None
        self.model_executor = Executor()
        self.output_queue = Queue()
        self.num_executed_steps = 0

    def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        return [{"rank": 0}]

    def _process_input_queue(self):
        pass

    def _wait_for_output(self, future):
        return future

    def post_step(self, executed):
        pass


def exercise(core, pending):
    # First two schedules are real, then an empty execute and a queue drain.
    while core.scheduler.has_requests() or core.batch_queue:
        if core.scheduler.has_requests():
            out = core.scheduler.schedule()
            future = core.model_executor.execute_model(out)
            if out.total_num_scheduled_tokens:
                future = core.model_executor.sample_tokens(core.scheduler.get_grammar_bitmask(out))
            core.batch_queue.appendleft((out, future))
            if len(core.batch_queue) < pending:
                continue
        out, future = core.batch_queue.pop()
        core.scheduler.update_from_output(out, core._wait_for_output(future))
        core.output_queue.put_nowait(1)
        core.post_step(True)


def run_probe(folder, pending, steps=exercise, carry=False):
    class Child(Core):
        pass

    engine = Child()
    key = "a" * 32
    (folder / key).mkdir()
    before = engine.scheduler.schedule
    probe.install(Child, engine.scheduler, folder, pending)
    assert engine.collective_rpc("q4_profile_info")[0]["pending"] == pending
    engine.collective_rpc("q4_profile_begin", args=(key, "trace", "0", "8"))
    assert engine.scheduler.schedule == before
    engine.collective_rpc("q4_profile_finish", args=(key,))
    if carry:
        engine.batch_queue.append((object(), object()))
    engine.collective_rpc("q4_profile_begin", args=(key, "events", "0", "0"))
    assert engine.scheduler.schedule != before
    steps(engine, pending)
    engine.collective_rpc("q4_profile_finish", args=(key,))
    assert engine.scheduler.schedule == before
    return report.read(folder / key / "engine.json")


def fixture(root, pending, carry=False):
    root.mkdir(mode=0o700)
    raw = run_probe(root, pending, carry=carry)
    submit = [x for x in raw["spans"] if x[0] == "execute"]
    path = root / "c1/events"
    path.mkdir(parents=True)
    client.write(path / "engine.json", raw)
    plan = dict(
        schema="q4_serving_1",
        tp=2,
        pending=pending,
        engine_probe=True,
        worker="B4V3Worker",
        input_sha256="test",
        versions={},
        devices=["a", "a"],
        complete=True,
        model="local",
        dtype="bfloat16",
        mtp=3,
        concurrency=[1],
        runs=[dict(c=1, requests=1, clean={"e2e_ms": 10 + pending}, events=dict(captured=2, metrics={"e2e_ms": 15}))],
    )
    client.write(root / "plan.json", plan)
    client.write(
        path.parent / "clean_local.json",
        [dict(i=0, n=10, cap=100, digest="private" + str(pending), intent="private", out=8, finish="stop", cached=0)],
    )
    for rank in range(2):
        folder = path / f"rank{rank}"
        folder.mkdir()
        batches = []
        parts = []
        for i in range(3):
            start = submit[i][2] + (10000000 * i if i else 0)
            parts.append(dict(step=i, part="execute", start_ns=start, end_ns=start + 100, offset_ms=i * 10, event_ms=1))
            if i == 2:
                break
            batches.append(dict(step=i, n=1, pre=0, draft=3, actual=4, padded=4, phase="decode"))
            parts.append(dict(parts[-1], part="full"))
            parts.append(
                dict(
                    step=i,
                    part="sample_tokens",
                    start_ns=start + 110,
                    end_ns=start + 200,
                    offset_ms=i * 10 + 1,
                    event_ms=1,
                )
            )
        client.write(folder / "boundaries.json", dict(rank=rank, steps=3, batches=batches, parts=parts))


class EngineTests(unittest.TestCase):
    def test_options(self):
        module = scheduler()
        for tp in (2, 4, 8):
            baseline = launch.command(options(tp))
            self.assertEqual(baseline, launch.command(options(tp, pending=1)))
            for p in (1, 2):
                for enabled in (True, False):
                    cmd = launch.command(options(tp, pending=p, engine_probe=enabled))
                    index = cmd.index("--scheduler-cls") + 1
                    cls = getattr(module, cmd[index].split(".")[-1])
                    self.assertEqual((cls.pending, cls.engine_probe), (p, enabled))
                    cmd[index] = baseline[index]
                    self.assertEqual(cmd, baseline)
        for args in (
            dict(pending=0),
            dict(pending=2, b4_v3=False),
            dict(engine_probe=True, profile_dir=None),
            dict(engine_probe=True, benchmark=False),
            dict(engine_probe=True, verify_step=True),
        ):
            with self.assertRaises(ValueError):
                launch.command(options(4, **args))

    def test_restore_on_failed_install(self):
        e = Core()
        old = e.scheduler.schedule
        e.output_queue = object()
        with self.assertRaises(AttributeError):
            probe.EngineProbe(e, None, 1).start()
        self.assertEqual(old, e.scheduler.schedule)

    def test_reports(self):
        callbacks = gc.callbacks.copy()
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "one", Path(temp) / "two"
            fixture(a, 1)
            fixture(b, 2)
            for root in (a, b):
                out = report.report(root)
                self.assertTrue(out["engine_probe"])
                self.assertTrue((root / "report/engine_gaps.csv").exists())
                self.assertEqual(report.read(root / "report/engine.json")["runs"]["1"]["dispatches"], 3)
            result = analysis.compare(a, b)
            self.assertNotIn("private", json.dumps(result))
            row = result["runs"][0]
            self.assertEqual(row["equal"]["digest"], 0)
            self.assertEqual(row["same_valid_intent"], 1)
            for n in (1, 2):
                arm = row[f"p{n}"]
                self.assertEqual(arm["peak"], n)
                self.assertEqual(arm["decode"]["ge5"], 1)
                self.assertEqual(arm["decode"]["event_ms"], [8, 8, 8])
            with self.assertRaises(ValueError):
                analysis.compare(b, a)
            path = b / "c1/events/engine.json"
            raw = report.read(path)
            next(x for x in raw["spans"] if x[0] == "wait")[1] = 42
            client.write(path, raw)
            partial = analysis.compare(a, b)["runs"][0]
            self.assertEqual(partial["p1"]["engine_status"], "paired")
            self.assertEqual(partial["p2"]["engine_status"], "unpaired")
            self.assertIn("future identity", partial["p2"]["engine_error"])
            self.assertNotIn("decode", partial["p2"])
            self.assertEqual(partial["p2"]["worker_decode_full"]["count"], 1)
            self.assertEqual(partial["p2"]["clean"]["e2e_ms"], 12)
            report.report(b)
            self.assertFalse((b / "report/engine_gaps.csv").exists())
        self.assertEqual(gc.callbacks, callbacks)

    def test_carry_in_and_out(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "one", Path(temp) / "two"
            fixture(a, 1)
            fixture(b, 2, carry=True)
            path = b / "c1/events/engine.json"
            raw = report.read(path)
            self.assertEqual(raw["initial_queue"], 1)
            self.assertEqual([x[1] for x in raw["spans"] if x[0] == "wait"], [-1, 0, 1, 2])
            for tail in (0, 1):
                with self.subTest(tail=tail):
                    raw["final_queue"] = tail
                    if tail:
                        raw["spans"] = [
                            x for x in raw["spans"] if not (x[0] in ("wait", "update", "enqueue") and x[1] == 2)
                        ]
                    client.write(path, raw)
                    arm = analysis.compare(a, b)["runs"][0]["p2"]
                    self.assertEqual(arm["engine_status"], "boundary_recovered")
                    self.assertEqual(arm["queued_targets"], 1)
                    self.assertEqual(arm["decode"]["count"], 1)
                    report.report(b)
                    stages = report.read(b / "report/engine.json")["runs"]["1"]["stages"]
                    self.assertEqual(stages["wait"]["count"], 3 - tail)
                    self.assertEqual(stages["update"]["count"], 3 - tail)

    def test_reject_unproven_boundary(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "one", Path(temp) / "two"
            fixture(a, 1)
            fixture(b, 2, carry=True)
            path = b / "c1/events/engine.json"
            raw = report.read(path)
            for change, msg in (
                (dict(dropped=1), "Dropped"),
                (dict(initial_queue=0), "identity"),
                (dict(schema="bad"), "schema"),
                (dict(pending=1), "pending"),
                (dict(final_queue=2), "final_queue"),
            ):
                client.write(path, dict(raw, **change))
                arm = analysis.compare(a, b)["runs"][0]["p2"]
                self.assertIn(msg, arm["engine_error"])
                self.assertNotIn("stages_p95_ms", arm)
            next(x for x in raw["spans"] if x[0] == "wait")[5] = 0
            client.write(path, raw)
            self.assertIn("queue at wait", analysis.compare(a, b)["runs"][0]["p2"]["engine_error"])
