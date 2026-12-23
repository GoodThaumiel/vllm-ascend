# SPDX-License-Identifier: Apache-2.0
"""CPU policy tests."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


class Base:
    def __init__(self):
        self.scheduler_config = NS(async_scheduling=False)
        self.block_size = self.hash_block_size = 896
        self.cache_config = NS(block_size=896)
        self.max_num_scheduled_tokens = 16384
        self.max_num_active_reqs = 32
        self.num_spec_tokens = 3
        self.need_mamba_block_aligned_split = True
        self.mamba_partial_cache_hit = self.mamba_has_prefill_checkpoint_blocks = False
        self.kv_holding_waiting = self.async_kv_waiting = []
        self.kv_cache_manager = NS(coordinator=NS(single_type_managers=[Mamba() for _ in range(4)]))
        self.running = [NS(is_prefill_chunk=False) for _ in range(16)]
        self.wait = 1
        self.clip = 896
        self.fail = False
        self.bad = None

    def get_request_counts(self):
        return len(self.running), self.wait

    def _mamba_block_aligned_split(self, *a):
        return self.clip

    def schedule(self, throttle_prefills=False):
        if self.fail:
            raise ValueError("injected")
        nums = {}
        if self.bad is not None:
            req = make_request()
            n = self._mamba_block_aligned_split(req, 956, 1792)
            nums["x"] = n
            for m in self._state_groups:
                m.req_to_blocks = {"x": [NS(is_null=v) for v in [True, False, not self.bad, False]]}
        return NS(active=self.max_num_active_reqs, num_scheduled_tokens=nums)


class Mamba:
    pass


def make_request(**kw):
    fields = dict(
        request_id="x", num_prompt_tokens=2748, num_tokens=2748, num_computed_tokens=0, shared_prefix_boundary=0
    )
    return NS(**{**fields, **kw})


imp = importlib.util.spec_from_file_location(
    "checked", Path(__file__).resolve().parents[2] / "vllm_ascend/models/qwen4_exp/rewrite_scheduler.py"
)
checked = importlib.util.module_from_spec(imp)
with patch.dict(
    sys.modules,
    {
        "vllm.logger": NS(logger=NS(info=lambda *args: None)),
        "vllm.v1.core.sched.scheduler": NS(Scheduler=Base),
        "vllm.v1.core.single_type_kv_cache_manager": NS(MambaManager=Mamba),
    },
):
    imp.loader.exec_module(checked)


class Checks(unittest.TestCase):
    def setUp(self):
        self.s = checked.RewriteScheduler()

    def test_geometry(self):
        for x in ("block_size", "hash_block_size"):
            s = checked.RewriteScheduler()
            setattr(s, x, 640)
            with self.assertRaises(RuntimeError):
                s.schedule()
        self.s.cache_config.block_size = 640
        with self.assertRaises(RuntimeError):
            self.s.schedule()

    def test_cold_and_complete(self):
        self.s.schedule()
        f = self.s._mamba_block_aligned_split
        self.s.clip = 1792
        self.assertEqual(f(make_request(num_prompt_tokens=2100, num_tokens=2100), 2100), 1792)
        self.assertFalse(self.s._omitted)
        self.s.clip = 308
        self.assertEqual(f(make_request(num_prompt_tokens=2100, num_tokens=2100), 308, 1792), 308)
        self.assertFalse(self.s._omitted)

    def test_bounded(self):
        self.assertEqual([self.s.schedule().active for _ in range(7)], [16] * 6 + [32])
        self.assertEqual(self.s.max_num_active_reqs, 32)

    def test_elapsed(self):
        with patch.object(checked.time, "monotonic", side_effect=[1.0, 1.341]):
            self.assertEqual(self.s.schedule().active, 16)
            self.assertEqual(self.s.schedule().active, 32)

    def test_partial(self):
        self.s.running[1].is_prefill_chunk = True
        self.assertEqual(self.s.schedule().active, 32)

    def test_drained_and_backlogged(self):
        self.s.wait = 8
        self.assertEqual(self.s.schedule().active, 16)
        self.s.wait = 14
        self.assertEqual(self.s.schedule().active, 32)
        self.s.running = []
        self.s.wait = 1
        self.assertEqual(self.s.schedule().active, 32)

    def test_transfer(self):
        self.s.kv_holding_waiting = [object()]
        self.assertEqual(self.s.schedule().active, 32)

    def test_restore(self):
        self.s.fail = True
        with self.assertRaises(ValueError):
            self.s.schedule()
        self.assertEqual(self.s.max_num_active_reqs, 32)

    def test_unsupported(self):
        self.s.mamba_partial_cache_hit = True
        with self.assertRaises(RuntimeError):
            self.s.schedule()

    def test_cache(self):
        self.s.schedule()
        f = self.s._mamba_block_aligned_split
        self.assertEqual(f(make_request(), 956, 1792), 956)
        for override in [
            dict(shared_prefix_boundary=2688),
            dict(num_computed_tokens=2),
            dict(num_prompt_tokens=2749),
            dict(num_tokens=2749),
        ]:
            self.assertEqual(f(make_request(**override), 956, 1792), 896)
        for t, start, ext in [(2748, 0, 0), (957, 1791, 0), (956, 1792, 1), (953, 1792, 0)]:
            self.assertEqual(f(make_request(), t, start, ext), 896)

    def test_skip_guard(self):
        self.s.bad = False
        self.assertEqual(self.s.schedule().num_scheduled_tokens, {"x": 956})
        self.s.bad = True
        with self.assertRaises(RuntimeError):
            self.s.schedule()


if __name__ == "__main__":
    unittest.main()
