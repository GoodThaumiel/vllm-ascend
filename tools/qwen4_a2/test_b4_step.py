# SPDX-License-Identifier: Apache-2.0
"""CPU launch, relay and TP vocabulary contracts for the experimental B4 worker."""

import importlib.util
import json
import sys
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import b4_contract as cfg
import launch


def cli(tp=4, **extra):
    args = dict(mode="full", tp=tp, model="/model", port=18791, kernel=[], b4_v2=True)
    return NS(**(args | extra))


def scheduler():
    class Scheduler:
        pass

    class Async(Scheduler):
        pass

    class Sync(Scheduler):
        pass

    class Window(Sync):
        pass

    spec = importlib.util.spec_from_file_location("b4_stub", Path(__file__).with_name("b4_window.py"))
    m = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            "vllm.v1.core.sched.async_scheduler": NS(AsyncScheduler=Async),
            "vllm.v1.core.single_type_kv_cache_manager": NS(MambaManager=object),
            "prompt_window": NS(PromptWindow=Window),
        },
    ):
        spec.loader.exec_module(m)
    return m


def engine():
    return NS(
        scheduler=object(),
        batch_queue=deque(maxlen=2),
        batch_queue_size=2,
        async_scheduling=True,
        deferred_step=None,
        is_mm_encoder_only=False,
        is_pooling_model=False,
        use_spec_decode=True,
    )


class TestB4(unittest.TestCase):
    def test_cli(self):
        for tp in (4, 8):
            for verify in (False, True):
                cmd = launch.command(cli(tp, verify_step=verify))
                self.assertIn("--async-scheduling", cmd)
                self.assertNotIn("--no-async-scheduling", cmd)
                self.assertIn("b4_window.B4Window", cmd)
                self.assertIn("b4_runtime.B4VerifyWorker" if verify else "b4_runtime.B4Worker", cmd)
                grid = json.loads(cmd[cmd.index("--compilation-config") + 1])
                self.assertEqual(grid["prefill_cudagraph_capture_token_sizes"], [512, 896, 1792])
                self.assertEqual(grid["decode_cudagraph_capture_request_sizes"], list(cfg.DECODE))
                self.assertEqual(len(cfg.DECODE), 21)
                self.assertEqual(cfg.DRAFT, (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20))
            plain = launch.command(cli(tp, b4_v2=False))
            self.assertIn("--no-async-scheduling", plain)
            self.assertIn("qsa_serve.PackWideWorker", plain)
            launch.validate_b4(cli(tp, mode="check"))

    def test_v3(self):
        for tp in cfg.TP_SIZES:
            for verify in (True, False):
                for native in (True, False):
                    args = cli(tp, b4_v2=False, b4_v3=True, verify_step=verify, no_b4_moe=native)
                    cmd = launch.command(args)
                    name = "b4_runtime.B4V3" + ("Native" if native else "") + ("Verify" if verify else "") + "Worker"
                    self.assertIn(name, cmd)
                    self.assertIn("b4_window.B4V3Window", cmd)
                    self.assertIn("--async-scheduling", cmd)
                    self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], str(tp))
                    self.assertNotIn("--enable-expert-parallel", cmd)
                    self.assertEqual(cmd[cmd.index("--prefix-cache-retention-interval") + 1], "1792")
                    grid = json.loads(cmd[cmd.index("--compilation-config") + 1])
                    self.assertEqual(grid["prefill_cudagraph_capture_token_sizes"], [512, 896, 1616, 1792, 2432])
                    self.assertEqual(grid["decode_cudagraph_capture_request_sizes"], list(cfg.DECODE))
            launch.validate_b4(cli(tp, mode="check", b4_v2=False, b4_v3=True))
        self.assertEqual(len(set(cfg.DRAFT_V3)), 21)
        self.assertEqual(cfg.DRAFT_V3[-1], 64)
        for obj in (cli(b4_v3=True), cli(no_b4_moe=True), cli(b4_v2=False, b4_v3=True, mode="scheduled")):
            with self.assertRaises(ValueError):
                launch.validate_b4(obj)

    def test_graph_policy(self):
        from b4_graph import bucket

        for n in (1, 2, 8, 64):
            for m in (897, 1615, 1616, 1792, 1793, 1945, 1946, 2432, 2433):
                if m <= 1616:
                    self.assertEqual(bucket(n, m, False), 1616 if n == 1 and m == 1616 else 1792)
                    self.assertEqual(bucket(n, m, True), 1792)
                elif 1792 < m <= 2432:
                    self.assertEqual(bucket(n, m, False), 2432 if n >= 2 and m >= 1946 else 0)
                    self.assertEqual(bucket(n, m, True), 2432)
                else:
                    self.assertIsNone(bucket(n, m, False))

    def test_admission(self):
        window = object.__new__(scheduler().B4V3Window)
        window.kv_holding_waiting = window.async_kv_waiting = window.num_waiting_for_streaming_input = 0
        window._deferred_steps = 1
        window.kv_cache_manager = NS(get_num_cached_tokens=lambda req: 1792)
        window.running = [NS(is_prefill_chunk=False)] * 4
        req = NS(resumable=False, num_computed_tokens=0, num_prompt_tokens=1792 + 700)
        window.waiting = [req]
        self.assertEqual(window._admission(4, 1), (2, True))
        window._deferred_steps = 0
        self.assertEqual(window._admission(4, 1), (2, False))
        req.num_prompt_tokens = 3000
        self.assertEqual(window._admission(4, 1), (3, False))
        window.async_kv_waiting = 1
        self.assertEqual(window._admission(4, 1), (2, False))

    def test_boundary(self):
        from b4_boundary import boundary

        req = NS(
            request_id="A",
            num_output_placeholders=0,
            num_output_placeholder_steps=0,
            resumable=False,
            num_prompt_tokens=3408,
            num_tokens=3408,
            num_computed_tokens=0,
            shared_prefix_boundary=0,
            is_prefill_chunk=True,
        )
        self.assertEqual(boundary(req, 896, 3408, 2688, 0, 0, True, None), 1)
        req.num_computed_tokens = 1792
        self.assertEqual(boundary(req, 896, 1616, 896, 0, 0, False, "A"), 2)
        self.assertEqual(boundary(req, 896, 1616, 896, 0, 0, False, "B"), 0)
        req.resumable = True
        self.assertEqual(boundary(req, 896, 1616, 896, 0, 0, False, "A"), 0)

    def test_local_expert_variants(self):
        from unittest.mock import MagicMock

        import b4_experts as be

        for tp in cfg.TP_SIZES:
            for m in (4, 8, 32):
                ops = MagicMock()
                jump = tp == 2 and m == 4
                route = ops.q4_joint_jump if jump else ops.q4_joint_four
                route.run.return_value = ("z", "inv", "counts")
                op = MagicMock()
                h = NS(shape=(m, 2048))
                with patch.dict(sys.modules, {"torch_npu": op}), patch.object(be.torch, "ops", ops):
                    _, inv = be.experts(h, "ids", "wu", "wd", tp)
                    self.assertEqual(inv, "inv")
                    route.run.assert_called_once_with(h, "ids", tp == 2)
                    if tp == 2:
                        (ops.q4_up_jump if jump else ops.q4_up_four).run.assert_called_once_with("z", "wu", "counts", 9)
                        (ops.q4_down_jump if jump else ops.q4_down_four).run.assert_called_once()
                        op.npu_grouped_matmul.assert_not_called()
                    else:
                        self.assertEqual(op.npu_grouped_matmul.call_count, 2)
                        self.assertEqual(be.units(tp), ("pack", "route", "tail"))
                        for call in op.npu_grouped_matmul.call_args_list:
                            self.assertEqual(call.kwargs["group_list_type"], 1)
                            self.assertEqual(call.kwargs["group_list"], "counts")

    def test_invalid(self):
        for obj in (
            cli(2),
            cli(mode="pc"),
            cli(mode="native"),
            cli(mode="scheduled"),
            cli(no_qsa_pack=True),
            cli(qsa_decode=True),
            cli(legacy_full=True),
            cli(stock_graph=True),
            cli(mode="check", verify_step=True),
            cli(b4_v2=False, verify_step=True),
        ):
            with self.assertRaises(ValueError):
                launch.validate_b4(obj)
        with self.assertRaises(ValueError):
            cfg.geometry(1)

    def test_shape(self):
        for tp, cols, tiles in ((2, 124160, 16), (4, 62080, 8), (8, 31040, 4)):
            self.assertEqual(cfg.geometry(tp), (cols, tiles))
            self.assertEqual((cols % cfg.TILE) % 16, 0)
            for n in range(1, 65):
                span = 8 * tiles
                self.assertEqual(span * tp, 256)
                # Read intervals are disjoint across ranks, including the last row.
                self.assertEqual((tp - 1) * n * span + (n - 1) * span + span, 256 * n)
                self.assertLessEqual(2 * 3 * tiles + (tp - 1) * span + 2 * (tiles - 1) + 1, 255)

    def test_relay(self):
        m = scheduler()
        e = engine()
        func = m.relay(e.scheduler, lambda obj: (obj.batch_queue_size, obj.batch_queue.maxlen))
        self.assertEqual(func(e), (1, 2))
        self.assertEqual(e.batch_queue_size, 2)
        self.assertEqual(func(engine()), (2, 2))
        e.batch_queue.append(1)
        with self.assertRaises(RuntimeError):
            func(e)
        e.batch_queue.clear()
        with self.assertRaises(ZeroDivisionError):
            m.relay(e.scheduler, lambda obj: 1 / 0)(e)
        self.assertEqual(e.batch_queue_size, 2)
        with self.assertRaises(RuntimeError):
            m.relay(e.scheduler, lambda obj: obj.batch_queue.append(1))(e)

    @unittest.skipUnless(importlib.util.find_spec("torch") is not None, "CPU torch needed for distributed reference")
    def test_known_answer_shards(self):
        import torch
        from b4_probe import sample_case

        for tp in cfg.TP_SIZES:
            for n, dtype in ((1, torch.float32), (5, torch.bfloat16), (16, torch.float32), (64, torch.bfloat16)):
                best = []
                indices = []
                for rank in range(tp):
                    logits, ids, want, count, tiles = sample_case(rank, tp, n, dtype)
                    # Reference local reduction followed by first-rank tie break.
                    mx, idx = logits.max(dim=1)
                    best.append(mx)
                    indices.append(idx + rank * logits.shape[1])
                winner = torch.stack(best).argmax(dim=0)
                tok = torch.stack(indices)[winner, torch.arange(4 * n)].view(n, 4)
                prefix = (tok[:, :3] == ids[:, 1:]).int().cumprod(dim=1).sum(dim=1) + 1
                self.assertTrue(torch.equal(prefix, count))
                self.assertTrue(torch.equal(torch.where(torch.arange(4)[None, :] < prefix[:, None], tok, 0), want))
