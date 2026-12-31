# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the isolated EngineCore wait experiment."""

import json
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace as NS
from unittest.mock import patch

import b4_arms as arms
import b4_engine_probe as probe
from test_b4_engine import Core

_INPUT_SPIN_DURATION_S = 1.0


def setup_engine(root):
    class Server(Core):
        def has_work(self):
            return self.scheduler.has_requests() or bool(self.batch_queue)

        def _wait_for_output(self, future):
            if hasattr(future, "poll"):
                future.wait_briefly([], float("inf"))
                return future.result()
            return _INPUT_SPIN_DURATION_S

    engine = Server()
    engine.input_queue = Queue()
    engine._deferred_inputs = []
    engine.scheduler.lengths.clear()
    probe.install(Server, engine.scheduler, root, 2)
    return engine


class TestWait(unittest.TestCase):
    def test_rpc(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = setup_engine(root)
            other = type(engine)()

            def switch(name):
                return engine.collective_rpc("q4_profile_arm", args=(name,))[0]

            with self.assertRaises(ValueError):
                switch("unknown")
            engine.batch_queue.append(1)
            self.assertTrue(switch("direct")["busy"])
            engine.batch_queue.clear()
            for name, deadline in probe.SPIN_S.items():
                self.assertEqual(switch(name)["wait_arm"], name)
                self.assertEqual(engine._wait_for_output(None), deadline)
                self.assertEqual(other._wait_for_output(None), 1)
            for mode in ("events", "trace"):
                key = "b" * 32
                (root / key).mkdir(exist_ok=True)
                engine.collective_rpc("q4_profile_begin", args=(key, mode, "0", "0"))
                self.assertTrue(switch("stock")["busy"])
                engine.collective_rpc("q4_profile_finish", args=(key,))
                self.assertEqual(engine._wait_for_output(None), 0)
            switch("nap50us")
            with patch.object(probe.time, "sleep") as sleep:
                future = NS(wait_briefly=None, poll=lambda: False, result=lambda: 7)
                future.wait_briefly = self.fail
                self.assertEqual(engine._wait_for_output(future), 7)
                sleep.assert_called_once_with(0.00005)
            switch("stock")
            self.assertNotIn("_wait_for_output", vars(engine))

    def test_pair(self):
        row = dict(i=0, cap=100, n=12, out=5, cached=0, digest="d", intent=None, finish="stop", e2e=100)
        same = arms.paired([row], [dict(row, e2e=80)])
        self.assertEqual(same["matched_change_pct"], -20)
        self.assertEqual(same["same_valid_intent"], 0)
        self.assertIsNone(arms.paired([row], [dict(row, out=2)])["matched_change_pct"])
        with self.assertRaises(ValueError):
            arms.paired([row], [dict(row, n=55)])

    def test_matrix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = setup_engine(root)
            opts = NS(out=root / "trial", concurrency=[1, 5, 8], tp=4, port=1, clean_only=False)
            opts.out.mkdir()
            plan = dict(tp=4, pending=2, versions={}, worker="B4V3Worker", runs=[])

            def rpc(port, method, *args):
                return engine.collective_rpc("q4_profile_" + method, args=args)

            def wave(port, c, data, *, count):
                rows = [
                    dict(
                        i=i,
                        n=2,
                        cap=100,
                        out=5,
                        finish="stop",
                        digest="secret",
                        intent="private",
                        cached=1,
                        e2e=10 * c,
                        valid=True,
                        empty=False,
                        ttft=4,
                        tpot=1,
                    )
                    for i in range(count)
                ]
                d = dict(
                    spec_decode_num_draft_tokens_total=0,
                    prefix_cache_hits_total=count,
                    prefix_cache_queries_total=2 * count,
                    request_queue_time_seconds_sum=0,
                    request_prefill_time_seconds_sum=0,
                    request_decode_time_seconds_sum=0,
                    request_num_preemptions_sum=0,
                )
                return dict(rows=rows, d=d, sec=1)

            def capture(port, folder, tp, mode, start, size, send):
                self.assertEqual(folder.parent.parent, root)
                self.assertEqual(mode, "events")
                return send(), 5

            with (
                patch.object(arms.client, "prepare", return_value=([], plan, [dict(wait_arm="stock")])),
                patch.object(arms.client, "rpc", side_effect=rpc),
                patch.object(arms.client, "run_capture", side_effect=capture) as events,
                patch.object(arms.replay, "wave", side_effect=wave) as send,
                patch("builtins.print"),
            ):
                arms.experiment(opts)
                self.assertEqual(events.call_count, 15)
                self.assertEqual(send.call_count, 31)
                data = (opts.out / "arms.json").read_text()
                self.assertNotIn("secret", data)
                self.assertNotIn("private", data)
                result = json.loads(data)
                self.assertTrue(result["complete"] and result["restored"])
                self.assertEqual(len(result["runs"]), 15)
                self.assertEqual(result["pooled"]["stock"]["n"], 140)
                self.assertAlmostEqual(result["pooled"]["direct"]["e2e_ms"], (100 + 2500 + 6400) / 140, places=4)
                self.assertEqual(result["runs"][0]["events"]["engine_status"], "unpaired")
                self.assertNotIn("_wait_for_output", vars(engine))
                opts.out = root / "failed"
                opts.out.mkdir()
                plan["runs"] = []
                send.side_effect = [None, wave(1, 1, None, count=10), RuntimeError("failed wave")]
                with self.assertRaisesRegex(RuntimeError, "failed wave"):
                    arms.experiment(opts)
                self.assertNotIn("_wait_for_output", vars(engine))
                self.assertFalse(json.loads((opts.out / "arms.json").read_text())["complete"])
