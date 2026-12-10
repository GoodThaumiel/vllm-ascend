# SPDX-License-Identifier: Apache-2.0

import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[4]
OPS = run_path(str(ROOT / "vllm_ascend/_310p/attention/splitfuse_prefill.py"))
get_prefill_schedule = OPS["get_prefill_schedule"]
make_query_schedule = OPS["make_query_schedule"]


class TestSplitFusePrefill(unittest.TestCase):
    def test_preserves_positions_and_keeps_short_requests_intact(self):
        context_lens = torch.tensor([250, 157], dtype=torch.int32)
        pages = torch.tensor([[7, 5, 9, 4], [12, 6, 2, 0]], dtype=torch.int32)
        schedule = make_query_schedule([129, 8], context_lens, pages, 64)
        self.assertEqual(schedule.query_lens.tolist(), [64, 64, 1, 8])
        self.assertEqual(schedule.context_lens.tolist(), [185, 249, 250, 157])
        self.assertEqual(schedule.block_table.tolist(), [pages[0].tolist()] * 3 + [pages[1].tolist()])
        self.assertEqual(context_lens.tolist(), [250, 157])

    def test_schedule_is_cached_only_within_the_same_forward(self):
        metadata = SimpleNamespace(num_actual_tokens=129, seq_lens_list=[257])
        query_lens = torch.tensor([129], dtype=torch.int32)
        context_lens = torch.tensor([257], dtype=torch.int32)
        pages = torch.tensor([[7, 5, 9, 4, 8, 2]], dtype=torch.int32)
        current = SimpleNamespace()
        schedule = get_prefill_schedule(current, metadata, query_lens, context_lens, pages)
        self.assertIs(schedule, get_prefill_schedule(current, metadata, query_lens, context_lens, pages))
        metadata.seq_lens_list = [321]
        other = get_prefill_schedule(SimpleNamespace(), metadata, query_lens, context_lens + 64, pages)
        self.assertEqual(other.context_lens.tolist(), [256, 320, 321])

    def test_does_not_split_padding_or_overflow_supported_segment_count(self):
        lens = torch.full((97,), 65, dtype=torch.int32)
        contexts = lens + 1536
        pages = torch.zeros((97, 64), dtype=torch.int32)
        for token_count in (int(lens.sum()), int(lens.sum()) - 1):
            metadata = SimpleNamespace(num_actual_tokens=token_count, seq_lens_list=contexts.tolist())
            scope = SimpleNamespace()
            self.assertIsNone(get_prefill_schedule(scope, metadata, lens, contexts, pages))
            self.assertFalse(hasattr(scope, "splitfuse_prefill_schedules"))

    def test_unaligned_prefix_falls_back(self):
        metadata = SimpleNamespace(num_actual_tokens=129, seq_lens_list=[250])
        lens = torch.tensor([129], dtype=torch.int32)
        contexts = torch.tensor([250], dtype=torch.int32)
        pages = torch.tensor([[7, 5, 9, 4]], dtype=torch.int32)
        scope = SimpleNamespace()
        self.assertIsNone(get_prefill_schedule(scope, metadata, lens, contexts, pages))
        self.assertFalse(hasattr(scope, "splitfuse_prefill_schedules"))

    def test_wide_table_keeps_active_pages_beyond_4096(self):
        lens = torch.tensor([6, 128], dtype=torch.int32)
        contexts = torch.tensor([4162, 4160], dtype=torch.int32)
        metadata = SimpleNamespace(num_actual_tokens=134, seq_lens_list=contexts.tolist())
        for width in (66, 72, 73):
            with self.subTest(columns=width):
                table = torch.arange(2 * width, dtype=torch.int32).reshape(2, width)
                before = table.clone()
                schedule = get_prefill_schedule(SimpleNamespace(), metadata, lens, contexts, table)
                if width == 73:
                    self.assertIsNone(schedule)
                else:
                    self.assertEqual(schedule.query_lens.tolist(), [6, 64, 64])
                    self.assertEqual(schedule.context_lens.tolist(), [4162, 4096, 4160])
                    torch.testing.assert_close(schedule.block_table, before[[0, 1, 1]])
                torch.testing.assert_close(table, before)

    def test_trace_counts_layers_sharing_each_schedule(self):
        active = SimpleNamespace(num_prefills=2, block_tables=torch.empty(4, 72))
        fallback = SimpleNamespace(num_prefills=2, block_tables=torch.empty(4, 64))
        scope = SimpleNamespace(
            attn_metadata={"a": active, "b": active, "c": fallback, "draft": fallback, "gdn": SimpleNamespace()},
            splitfuse_prefill_schedules={id(active): SimpleNamespace(query_lens=torch.empty(103))},
        )
        self.assertEqual(OPS["prefill_schedule_groups"](scope, {"draft"}), [
            {"layers": 2, "columns": 72, "segments": 103},
            {"layers": 1, "columns": 64, "segments": 0},
        ])
