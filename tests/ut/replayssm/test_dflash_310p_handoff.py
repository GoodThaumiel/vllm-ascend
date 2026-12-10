# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from runpy import run_path

import torch

ROOT = Path(__file__).resolve().parents[3]
HANDOFF = run_path(str(ROOT / "vllm_ascend/_310p/dflash_handoff.py"))
accepted_draft_anchor = HANDOFF["accepted_draft_anchor"]
compact_draft_pages = HANDOFF["compact_draft_pages"]
greedy_selector_tokens = HANDOFF["greedy_selector_tokens"]
grouped_draft_conv = HANDOFF["grouped_draft_conv"]
normalize_draft_block_table = HANDOFF["normalize_draft_block_table"]
screened_local_topk = HANDOFF["screened_local_topk"]
score_selector_edges = HANDOFF["score_selector_edges"]
uniform_greedy_from_logits = HANDOFF["uniform_greedy_from_logits"]
vocab_parallel_greedy_ids = HANDOFF["vocab_parallel_greedy_ids"]


class DFlashHandoffTest(unittest.TestCase):
    def test_screened_topk_returns_global_ids(self):
        generator = torch.Generator().manual_seed(310)
        logits = torch.stack([torch.randperm(1024, generator=generator) for _ in range(4)]).half()
        logits[0].copy_(torch.arange(1024, dtype=torch.float16))
        expected = logits.topk(8, dim=-1)
        for chunk in (32, 64, 128):
            with self.subTest(chunk=chunk):
                values, ids = screened_local_topk(logits, 8, chunk)
                torch.testing.assert_close(values, expected.values, rtol=0, atol=0)
                torch.testing.assert_close(ids, expected.indices, rtol=0, atol=0)

    def test_screened_topk_uses_earliest_negative_inf_fillers(self):
        logits = torch.full((2, 1024), -torch.inf, dtype=torch.float16)
        logits[1, [0, 500, 1023]] = torch.tensor([3.0, 2.0, -65504.0]).half()
        values, ids = screened_local_topk(logits, 8, 64)
        expected = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7], [0, 500, 1023, 1, 2, 3, 4, 5]])
        torch.testing.assert_close(ids, expected, rtol=0, atol=0)
        torch.testing.assert_close(values, logits.gather(1, expected), rtol=0, atol=0)

    def test_anchor_and_selector_for_all_supported_widths(self):
        for k in range(1, 8):
            with self.subTest(k=k):
                emitted = torch.arange((k + 1) ** 2).view(k + 1, k + 1)
                counts = torch.arange(1, k + 2)
                padded = torch.where(torch.arange(k + 1)[None, :] < counts[:, None], emitted, -1)
                anchors, rejected = accepted_draft_anchor(padded, 100)
                torch.testing.assert_close(anchors, emitted.diag().int())
                torch.testing.assert_close(rejected, (k + 1 - counts).int())

                ids = torch.arange(3 * k * 4).reshape(3, k, 4)
                scores = torch.full((3, k, 4, 4), -5.0)
                for step in range(1, k):
                    for parent in range(4):
                        scores[:, step, parent, (parent + step) % 4] = 0
                expected = torch.empty_like(ids[:, :, 0])
                parent = 0
                for step in range(k):
                    parent = (parent + step) % 4
                    expected[:, step] = ids[:, step, parent]
                torch.testing.assert_close(greedy_selector_tokens(ids, scores), expected)

    def test_sampled_prepare_never_anchors_an_out_of_vocab_id(self):
        sampled = torch.tensor([[7, 8, -1, 33], [5, 33, 8, -1], [-1, -1, 33, 33]], dtype=torch.int32)
        anchors, rejected = accepted_draft_anchor(sampled, 33)
        torch.testing.assert_close(anchors, torch.tensor([8, -1, -1], dtype=torch.int32))
        torch.testing.assert_close(rejected, torch.tensor([2, 2, 4], dtype=torch.int32))

    def test_reused_device_block_table_masks_old_tail_and_split_null(self):
        raw = torch.tensor([[0, 1, 12, 13, 99], [7, 8, -1, 71, 72]], dtype=torch.int32)
        counts = torch.tensor([4, 3], dtype=torch.int32)
        expected = torch.tensor([[0, 0, 12, 13, -1], [7, 8, -1, -1, -1]], dtype=torch.int32)
        torch.testing.assert_close(normalize_draft_block_table(raw, counts, torch.arange(5), 2), expected)

    def test_uniform_target_matches_reference_for_every_rejection_position(self):
        for k in range(1, 8):
            with self.subTest(k=k):
                width = k + 1
                desired = torch.arange(width ** 2, dtype=torch.int32).view(width, width)
                draft = desired[:, :k].clone()
                for row in range(k):
                    draft[row, row] += width ** 2
                logits = torch.full((width ** 2, 128), -5, dtype=torch.float16)
                logits.scatter_(1, desired.flatten().long()[:, None], 1)
                logits[:, -1] = 1  # Later tied index must not replace the winner.
                lanes = torch.arange(width, dtype=torch.int32)
                actual = uniform_greedy_from_logits(logits, draft.flatten(), lanes)
                expected = torch.tril(desired + 1) - 1
                torch.testing.assert_close(actual, expected)

    def test_sharded_argmax_preserves_ties_nonfinite_scores_and_padding(self):
        logits = torch.tensor([
            [1, 4, 3, 4, 4, 4, 3, 300],
            [1, 2, 3, 2, 5, 7, 4, 300],
            [-torch.inf] * 7 + [300],
            [torch.inf, 1, torch.inf, 6, torch.inf, 6, 3, 300],
            [5, 2, 9, 1, 3, torch.nan, 2, 300],
            [5, torch.nan, 1, 1, torch.nan, 2, 3, 300],
        ], dtype=torch.float16)
        expected = logits[:, :7].argmax(dim=-1).int()
        local_pairs = []
        for rank in range(2):
            shard = logits[:, rank * 4 : (rank + 1) * 4].contiguous()
            vocab_parallel_greedy_ids(shard, rank * 4, rank, lambda pair: local_pairs.append(pair) or pair)
            self.assertEqual(local_pairs[rank].shape, (logits.shape[0], 2))
        for rank in range(2):
            def gather(local_pair, rank=rank):
                pairs = local_pairs.copy()
                pairs[rank] = local_pair
                return torch.cat(pairs, dim=-1)

            actual = vocab_parallel_greedy_ids(logits[:, rank * 4 : (rank + 1) * 4].clone(), rank * 4, rank, gather)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_bilinear_scores_and_grouped_conv(self):
        gen = torch.Generator().manual_seed(381)
        vocab, rank, rows, steps, top_k = 11, 8, 2, 3, 4
        predecessors, successors = (torch.randn(vocab, rank, generator=gen) for _ in range(2))
        ids = torch.randint(vocab, (rows, steps, top_k), generator=gen)
        anchors = torch.randint(vocab, (rows,), generator=gen)
        states = torch.randn(rows, steps, rank, generator=gen)
        unary = torch.randn(rows, steps, top_k, generator=gen)
        previous = torch.cat((anchors[:, None, None].expand(-1, 1, top_k), ids[:, :-1]), dim=1)
        expected = unary[:, :, None] + torch.einsum(
            "blpr,blcr->blpc", predecessors[previous] * states[:, :, None], successors[ids]
        )
        torch.testing.assert_close(score_selector_edges(predecessors, successors, ids, unary, states, anchors), expected)

        for width in range(2, 9):
            hidden = torch.randn(3 * width, 8, generator=gen)
            delta = torch.randn(3 * width, 5, 2, generator=gen)
            base = torch.randn(5, 8, generator=gen)
            expected = torch.zeros_like(hidden).view(3, width, 2, 4)
            for pos in range(width):
                for tap in range(min(5, pos + 1)):
                    coefficient = base[tap].view(2, 4) + delta[pos::width, tap, :, None]
                    expected[:, pos] += coefficient * hidden[pos - tap :: width].view(3, 2, 4)
            torch.testing.assert_close(grouped_draft_conv(hidden, delta, base, width), expected.view_as(hidden))

    def test_window_page_bounds_and_invalid_pages(self):
        lengths = torch.tensor([4224, 4225, 3, 6000], dtype=torch.int32)
        tables = torch.arange(1, 41, dtype=torch.int32).repeat(4, 1)
        tables[0, 0] = -1
        tables[1, 32] = 41
        columns = torch.arange(40, dtype=torch.int32)
        cropped, packed, invalid = compact_draft_pages(lengths, tables, columns, 6, 128, 4096, 1, 41)
        torch.testing.assert_close(cropped[:2], lengths[:2])
        torch.testing.assert_close(packed[0, :33], tables[0, :33])
        torch.testing.assert_close(invalid, torch.ones(4, dtype=torch.bool))
        cropped, packed, invalid = compact_draft_pages(lengths[:1] + 7, tables[:1], columns, 6, 128, 4096, 1, 41)
        torch.testing.assert_close(cropped, torch.tensor([4103], dtype=torch.int32))
        torch.testing.assert_close(packed[0, :33], tables[0, 1:34])
        self.assertFalse(invalid.item())
