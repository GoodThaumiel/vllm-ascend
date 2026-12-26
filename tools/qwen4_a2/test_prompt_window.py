# SPDX-License-Identifier: Apache-2.0
"""CPU scheduler tests without loading the plugin or NPU libraries."""

import sys
import unittest
from types import SimpleNamespace as N
from unittest.mock import Mock, patch

import launch

module = "vllm_ascend.models.qwen4_exp.rewrite_scheduler"
with patch.dict(sys.modules, {module: N(RewriteScheduler=type("Scheduler", (), {}))}):
    from prompt_window import PromptWindow


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.s = s = PromptWindow()
        self.r = N(request_id="x", num_prompt_tokens=16383, num_computed_tokens=0, resumable=False)
        s.waiting = N(peek_request=lambda: self.r)
        s.kv_holding_waiting = []
        s.async_kv_waiting = []
        s.num_waiting_for_streaming_input = 0
        s.kv_cache_manager = N(get_num_cached_tokens=Mock(return_value=0))

    def test_window(self):
        for n, lim in [(1024, 64), (2048, 64), (4096, 24), (8192, 16), (16384, 12)]:
            self.r.num_prompt_tokens = n
            self.assertEqual(self.s._window(0, 65, 64), lim)
            self.assertEqual(self.s._window(lim - 1, 10, 64), lim)
            self.assertEqual(self.s._window(lim, 10, 64), lim)
            if lim < 64:
                self.assertEqual(self.s._window(lim // 2, 10, 64), lim // 2)
                self.assertEqual(self.s._window(lim // 4, 10, 64), lim)

    def test_hot(self):
        self.s.kv_cache_manager.get_num_cached_tokens.return_value = 15000
        self.assertEqual(self.s._window(10, 22, 64), 64)
        self.assertEqual(self.s._window(10, 21, 64), 64)
        self.assertEqual(self.s.kv_cache_manager.get_num_cached_tokens.call_count, 1)

    def test_drains(self):
        s = self.s
        self.assertEqual(s._window(13, 4, 64), 13)
        s.kv_holding_waiting.append(1)
        self.assertEqual(s._window(9, 4, 64), 64)
        s.kv_holding_waiting.clear()
        self.assertEqual(s._window(0, 0, 64), 64)
        self.assertEqual(s._window(1, 2, 64), 12)

    def test_skip(self):
        for key in ("num_computed_tokens", "resumable"):
            setattr(self.r, key, 1)
            self.assertEqual(self.s._window(10, 1, 64), 64)
            setattr(self.r, key, 0)
        self.s.kv_cache_manager.get_num_cached_tokens.assert_not_called()

    def test_restore(self):
        s = self.s
        s.get_request_counts = lambda: (11, 23)
        s.max_num_active_reqs = 64
        with self.assertRaises(AttributeError):
            s.schedule()
        self.assertEqual(s.max_num_active_reqs, 64)

    def test_cli(self):
        for tp in (4, 8):
            args = N(tp=tp, mode="full", model="/model", port=18791, kernel=[], wide=True, prompt_window=True)
            cmd = launch.command(args)
            self.assertEqual(cmd[cmd.index("--scheduler-cls") + 1], "prompt_window.PromptWindow")
            self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "64")
            args.wide = False
            self.assertIn("prompt_window.PromptWindow", launch.command(args))
            for mode, wide in [("scheduled", False), ("pc", True), ("native", True)]:
                args.mode, args.wide = mode, wide
                with self.assertRaises(ValueError):
                    launch.command(args)
