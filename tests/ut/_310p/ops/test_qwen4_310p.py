# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

# Pure CPU contracts, independent of the optional 310P extension and vLLM install.
with patch.object(sys, "path", [str(Path(__file__).resolve().parents[4] / "vllm_ascend/_310p/ops"), *sys.path]):
    from qwen4_index import (
        MixedSelection,
        _rank,
        additive_mask,
        compress,
        decode_index,
        decode_metadata,
        graph_index,
        graph_mask,
        rotate,
        select_blocks,
        sparse_layout,
        window_index,
    )
    from qwen4_state import DecodeInputs, PrefixPages, RequestSlots, Row, Step, WindowInputs, ngram_ids, stage_quartet
    from qwen4_weights import quantize_fused_experts, quantize_rows, restore_ple_hash_buffers

    with patch.dict(sys.modules, {"vllm.models.qwen4_exp.amd.hyperconnection": SimpleNamespace(GatedResidual=object)}):
        from qwen4_hc import GatedResidual310, _can_fuse_up, projection_rows


def batch(ids, tokens, past):
    return SimpleNamespace(
        req_ids=ids, token_ids_cpu_tensor=torch.tensor(tokens, dtype=torch.int32), num_computed_tokens_cpu=past
    )


with patch.object(sys, "path", [str(Path(__file__).resolve().parents[4] / "vllm_ascend/_310p"), *sys.path]):
    from qwen4_config import qwen4_dflash2_taps


class TestDFlash2(unittest.TestCase):
    def test_qwen4_release_taps(self):
        target = SimpleNamespace(num_hidden_layers=40, vocab_size=248320)
        draft = SimpleNamespace(
            architectures=["DFlash2DraftModel"],
            hidden_size=2048,
            intermediate_size=6144,
            sliding_window=2048,
            num_hidden_layers=5,
            num_key_value_heads=2,
            num_attention_heads=16,
            layer_types=["sliding_attention"] * 5,
            head_dim=128,
            is_causal=True,
            vocab_size=target.vocab_size,
            dflash_config=dict(
                selector_top_k=16,
                selector_rank=256,
                conv_kernel_size=2,
                conv_group_size=16,
                target_layer_ids=[19, 23, 27, 31, 35],
                mask_token_id=248077,
            ),
        )
        self.assertEqual(qwen4_dflash2_taps(draft, target), (20, 24, 28, 32, 36))
        for override in ({"mask_token_id": 248044}, {"target_layer_ids": [19, 23, 27, 31, 39]}):
            invalid = SimpleNamespace(**{**vars(draft), "dflash_config": dict(draft.dflash_config, **override)})
            with self.assertRaises(ValueError):
                qwen4_dflash2_taps(invalid, target)
        draft.is_causal = False
        with self.assertRaises(ValueError):
            qwen4_dflash2_taps(draft, target)
        draft.is_causal = None
        draft.head_dim = 256
        draft.eagle_aux_hidden_state_layer_ids = [0, 3, 28, 35, 39]
        with self.assertRaisesRegex(ValueError, "conflicting"):
            qwen4_dflash2_taps(draft, target)
        draft.dflash_config.update(causal=False, mask_token_id=248044, target_layer_ids=[-1, 2, 27, 34, 38])
        self.assertEqual(qwen4_dflash2_taps(draft, target), (0, 3, 28, 35, 39))


class TestGraph(unittest.TestCase):
    def test_sparse_layout(self):
        rows = [Row(0, 1, 2050, 3), Row(1, 2, 3799, 2), Row(2, 5, 0, 1), Row(5, 9, 2050, 0)]
        ids = torch.arange(512).repeat(5, 1)
        sel = MixedSelection(2, (ids[:2], torch.tensor([2051, 3800])), [None, ids[2:]])
        layout, parts = sparse_layout(rows, sel)
        self.assertEqual(layout[:9, 0].tolist(), [2051, 3800, 1, 2, 3, 2051, 2052, 2053, 2054])
        self.assertEqual(layout[:9, 1].tolist(), [0, 1, -1, -1, -1, -1, 2, 3, 4])
        self.assertEqual(layout[9:].tolist(), [[0, -1]] * 7)
        self.assertTrue(torch.equal(torch.cat(parts), ids))
        layout, parts = sparse_layout(rows, MixedSelection(2, None, [None, ids[2:]]))
        self.assertEqual(layout[:9, 1].tolist(), [-1] * 6 + [0, 1, 2])
        self.assertEqual(len(parts), 1)

    def test_decode_metadata_alignment_and_short_rows(self):
        graph = DecodeInputs(8, 4200, "cpu")
        lengths = [1, 2051, 2052, 3799, 3800, 3801, 3802, 4200]
        rows = tuple(Row(i, i + 1, length - 1, i) for i, length in enumerate(lengths))
        graph.stage(Step(rows, None, None, None), len(rows))
        ranked = torch.arange(511, -1, -1).expand(len(rows), -1)
        for width in (66, 72, 255):
            table = torch.arange(len(rows) * width, dtype=torch.int32).view(len(rows), width)
            ids, meta = decode_metadata((ranked, graph.lengths), table, graph)
            eager_ids, eager_meta = decode_metadata((ranked, graph.lengths), table, mixed_lengths=True)
            self.assertTrue(torch.equal(eager_ids, ids))
            self.assertTrue(torch.equal(eager_meta, meta))
            self.assertEqual(meta.stride(0) % 8, 0)
            self.assertTrue(torch.equal(meta[:, :width], table))
            self.assertEqual(meta[:, -1].tolist(), lengths)
            self.assertEqual(ids.dtype, torch.int32)
            self.assertTrue(torch.equal(ids[:2], graph.prefix[:2]))
            self.assertTrue(torch.equal(ids[2:], ranked[2:]))

    def test_compact_dynamic_lengths(self):
        graph = DecodeInputs(8, 4200, "cpu")
        for lengths in ([2047, 2048, 2049, 2050, 2051, 2052, 3800, 3801], [2, 3, 4], [4200]):
            n = len(lengths)
            rows = tuple(Row(i, i + 1, length - 1, i) for i, length in enumerate(lengths))
            graph.stage(Step(rows, None, None, None), n)
            self.assertEqual(graph.lanes(n)[1].tolist(), [x - 1 for x in lengths])
            for i, length in enumerate(lengths):
                self.assertEqual(graph.short[i].item(), length < 2052)
                self.assertEqual(graph.compact_lengths[i].item(), min(length, 2048 + length % 4))
                self.assertLess(int(graph.prefix[i].max()) * 4, length)
                self.assertEqual(int((~graph.invalid[i]).sum()), length // 4)

    def test_replay_slots(self):
        graph = DecodeInputs(8, 4200, "cpu")
        graph.stage(Step.profile(8, 0), 8)
        ptrs = graph.indices.data_ptr(), graph.invalid.data_ptr()
        self.assertTrue((graph.indices[0] >= 8).all())
        with self.assertRaises(ValueError):
            graph.stage(Step((Row(0, 2, 5, 1),), None, None, None), 8)
        with self.assertRaises(ValueError):
            graph.stage(Step((Row(0, 1, 0, 1), Row(1, 2, 1, 1)), None, None, None), 8)
        torch.manual_seed(12)
        cache = torch.randn(4200, 64).half()
        for positions in ([2050, 2051, 3799, 3800, 0, 4199, 4], [3, 5, 6, 7]):
            rows = tuple(Row(i, i + 1, p, 7 - i) for i, p in enumerate(positions))
            graph.stage(Step(rows, None, None, None), 8)
            self.assertEqual(ptrs, (graph.indices.data_ptr(), graph.invalid.data_ptr()))
            qk = torch.randn(8, 640).half()
            keys, tail = torch.randn(9, 1050, 128).half(), torch.randn(16, 3, 128).half()
            expected_k, expected_t = keys[:8].clone(), tail[:8].clone()
            norm = torch.nn.Identity()
            expected = decode_index(qk, rows, expected_k, expected_t, cache, norm, norm)
            indices = graph_index(qk, graph, keys, tail, cache, norm, norm)
            torch.testing.assert_close(keys[:8], expected_k)
            torch.testing.assert_close(tail[:8], expected_t)
            mask = graph_mask(indices, graph.invalid, 4224, graph.mask_offsets)
            for i, p in enumerate(positions):
                if p < 2051:
                    self.assertTrue((mask[i, : p + 1] == 0).all())
                else:
                    expected_mask = additive_mask(*expected, 4224, "cpu")
                    torch.testing.assert_close(mask[i, : p + 1], expected_mask[i, : p + 1])


class TestProjection(unittest.TestCase):
    def test_projection_budget(self):
        for n in range(1, 8193):
            self.assertTrue(n <= projection_rows(n) <= n + 128)
        for n in (64, 3600, 3616, 3648, 3696, 3776, 8192):
            self.assertEqual(projection_rows(n), n)
        for n, rows in ((3601, 3648), (3663, 3776), (3800, 3840), (3968, 4096)):
            self.assertEqual(projection_rows(n), rows)

    def test_fused_projection_fallback(self):
        with patch.object(torch.ops, "qwen4_310p", SimpleNamespace(project_gate=object())):
            for n in (1, 63, 64, 65, 3599, 3713, 8192):
                self.assertFalse(_can_fuse_up(n, None))
        with patch.object(torch.ops, "qwen4_310p", SimpleNamespace()):
            self.assertFalse(_can_fuse_up(3663, None))

    def test_fused_projection_crops_inputs_and_injection(self):
        x = torch.empty(3, 8192)
        normalized = torch.empty(5, 8192)
        projection = torch.empty(5, 272)
        activated = torch.empty(5, 256)
        up = SimpleNamespace(weight=object())
        hc = SimpleNamespace(
            use_combine=True,
            input_mix_weight_down_block_inject=lambda h: projection,
            input_mix_weight_up=up,
            capture_aux=True,
        )

        def fused(h, low, w):
            self.assertIs(w, up.weight)
            self.assertEqual(h.shape, (3, 8192))
            self.assertEqual(low.shape, (3, 256))
            self.assertEqual(low.data_ptr(), activated.data_ptr())
            return h[:, :2048]

        ops = SimpleNamespace(hc_silu=lambda p: activated, project_gate=fused)
        with (
            patch.object(torch.ops, "qwen4_310p", ops),
            patch.dict(GatedResidual310._mix.__globals__, _can_fuse_up=lambda n, layer: True),
        ):
            result, mixed, injection = GatedResidual310._mix(hc, x, normalized)
        self.assertIs(hc.aux_hidden, mixed)
        self.assertIs(result, x)
        self.assertEqual(mixed.shape, (3, 2048))
        self.assertEqual(injection.shape, (3, 4))
        self.assertEqual(injection.stride(), (272, 1))

    def test_packed_hc_sign_convention(self):
        projected = torch.randn(5, 272)
        layer = SimpleNamespace(
            use_combine=True,
            input_mix_weight_down_block_inject=lambda h: projected,
            input_mix_weight_up=SimpleNamespace(weight=None),
        )
        for signed in (True, False):

            def activate(z, packed, negative=False, signed=signed):
                self.assertEqual(z.shape, (3, 272))
                self.assertTrue(packed)
                self.assertEqual(negative, signed)
                return z[:, :256]

            def project(x, low, weight, packed, mode=0, signed=signed):
                self.assertTrue(packed)
                self.assertEqual(mode, 2 if signed else 0)
                return x[:, :2048]

            ops = SimpleNamespace(group_norm=None, hc_silu=activate, project_gate=project)
            with (
                patch.object(torch.ops, "qwen4_310p", ops),
                patch.dict(
                    GatedResidual310._mix.__globals__,
                    _can_fuse_up=lambda n, w: True,
                    _signed_gate=lambda signed=signed: signed,
                ),
            ):
                _, _, injection = GatedResidual310._mix(layer, torch.empty(3, 8192), torch.empty(5, 8192))
                self.assertTrue(torch.equal(injection, projected[:3, 256:260]))

    def test_only_projections_see_extra_rows(self):
        x = torch.randn(3, 8192)
        norm = torch.randn(5, 8192)
        projected = torch.randn(5, 272)

        def down(h):
            self.assertIs(h, norm)
            return projected

        def up(a):
            self.assertEqual(a.shape, (5, 256))
            return norm

        def gate(h, g, width):
            self.assertEqual(h.shape, (3, 8192))
            self.assertEqual(g.shape, h.shape)
            return h[:, :2048]

        hc = SimpleNamespace(
            use_combine=True, input_mix_weight_down_block_inject=down, input_mix_weight_up=up, capture_aux=True
        )
        ops = SimpleNamespace(hc_silu=lambda t: t[:, :256], gate_mix=gate)
        with patch.object(torch.ops, "qwen4_310p", ops):
            result, mixed, injection = GatedResidual310._mix(hc, x, norm)
        self.assertIs(hc.aux_hidden, mixed)
        self.assertIs(result, x)
        self.assertEqual(mixed.shape, (3, 2048))
        self.assertEqual(injection.stride(), (272, 1))
        torch.testing.assert_close(injection, projected[:3, 256:260])


class TestIndexFallback(unittest.TestCase):
    def test_cpu_topk_keeps_native_ties(self):
        scores = torch.zeros(64, 950)
        scores[:, :510] = 1
        self.assertTrue(torch.equal(_rank(scores), scores.topk(512, dim=-1, sorted=False).indices))


class TestPLEHashBuffers(unittest.TestCase):
    def test_neusemi_bf16_hash_layout(self):
        # Samples from the original int64 layout and its ModelSlim BF16 export.
        exact = SimpleNamespace(
            layer_multipliers=torch.tensor([23703573157769, 20109073645365, 8052911324071]),
            ngram_heads_vocab_sizes=torch.tensor([10000019, 10000079, 10000339]),
            ngram_heads_offsets=torch.tensor([0, 10000019, 150002747]),
        )
        values = {
            "layer_multipliers": [23639499997184, 20066087206912, 8040178778112],
            "ngram_heads_vocab_sizes": [10027008, 10027008, 10027008],
            "ngram_heads_offsets": [0, 10027008, 149946368],
        }
        weights = ((key, torch.tensor(value, dtype=torch.bfloat16)) for key, value in values.items())
        restored = dict(restore_ple_hash_buffers(exact, weights))
        for key, expected in vars(exact).items():
            torch.testing.assert_close(restored[key], expected, atol=0, rtol=0)

    def test_reject_unknown_bf16_layout(self):
        exact = SimpleNamespace(ngram_heads_offsets=torch.tensor([0, 10000019]))
        for values in [[0, 2], [0]]:
            with self.assertRaisesRegex(ValueError, "ngram_heads_offsets"):
                list(restore_ple_hash_buffers(exact, [("ngram_heads_offsets", torch.tensor(values).bfloat16())]))

    def test_integer_hash_and_embedding_shards_pass_through(self):
        weights = {
            "ngram_heads_offsets": torch.tensor([0, 10000019]),
            "ngram_embedding.shard_0.weight": torch.ones(3, 4, dtype=torch.bfloat16),
        }
        result = dict(restore_ple_hash_buffers(None, weights.items()))
        for name, value in weights.items():
            self.assertIs(result[name], value)


class TestQuantizedView(unittest.TestCase):
    def test_before_tp_split(self):
        source = torch.tensor([[0.0, 0.0, 0.0, 0.0], [-127.0, 32.0, 0.0, 16.0], [63.5, 0.0, 1.0, -2.0]])
        w, scale, offset = quantize_rows(source)
        self.assertEqual(w.dtype, torch.int8)
        self.assertEqual(scale.dtype, torch.float32)
        self.assertEqual(offset.count_nonzero(), 0)
        self.assertTrue(torch.equal(scale.flatten(), torch.tensor([1.0, 1.0, 0.5])))
        for i in (0, 2):
            torch.testing.assert_close(w[:, i : i + 2] * scale, source[:, i : i + 2])

    def test_fused_to_modelslim(self):
        name = "model.language_model.layers.0.mlp.experts"
        source = torch.arange(2 * 4 * 3).reshape(2, 4, 3).bfloat16()
        down = torch.arange(2 * 3 * 2).reshape(2, 3, 2).bfloat16()
        data = dict(
            quantize_fused_experts(
                [
                    ("mtp.test", down),
                    ("embed.weight", source),
                    (name + ".gate_up_proj", source),
                    (name + ".down_proj", down),
                ]
            )
        )
        self.assertEqual(len(data), 19)
        self.assertIs(data["embed.weight"], source)
        for i in range(2):
            for part, expected in [("gate_proj", source[i, :2]), ("up_proj", source[i, 2:]), ("down_proj", down[i])]:
                stem = f"{name}.{i}.{part}"
                decoded = data[stem + ".weight"] * data[stem + ".weight_scale"]
                self.assertTrue(torch.all((decoded - expected.float()).abs() <= data[stem + ".weight_scale"] * 0.501))


class TestPrefixPages(unittest.TestCase):
    def setUp(self):
        self.idx = SimpleNamespace(sparse_enabled=True, keys=torch.zeros(3, 12, 2), tail=torch.ones(3, 3, 2))
        self.layers = [SimpleNamespace(self_attn=SimpleNamespace(indexer=self.idx))]
        self.pages = PrefixPages(self.layers, 1, 0, 16, 8, 256)

    def test_cross_page_snapshot_fanout_and_reuse(self):
        state = RequestSlots(3, 99)
        # Different Mamba and attention block IDs; two pages plus a partial tail.
        requests = {
            k: SimpleNamespace(block_ids=([1, 2, 3] if k != "a" else [0, 0, 5], pages))
            for k, pages in zip("abc", [[6, 4, 2], [6, 3], [6, 4, 5]])
        }
        ids = list(range(39))
        first = state.prepare(batch(["a"], [ids], [0]), [39], self.pages, requests)
        row = first.rows[0]
        self.assertEqual(row.completed, ((16, 6), (32, 4)))
        self.assertEqual(row.ple_slot, 5)
        keys = torch.arange(24).reshape(12, 2).float()
        self.idx.keys[0].copy_(keys)
        self.pages.publish(first)
        self.idx.keys.zero_()
        hit = state.prepare(batch(["b", "c"], [ids, ids], [16, 32]), [1, 2], self.pages, requests)
        self.assertEqual(hit.history.tolist(), [[14, 15], [30, 31]])
        for r in hit.rows:
            self.assertEqual(r.ple_slot, r.past // 16 + 1)
            torch.testing.assert_close(self.idx.keys[r.slot, : r.past // 4], keys[: r.past // 4])
            self.assertFalse(self.idx.tail[r.slot].any())
        self.idx.keys[hit.rows[1].slot].zero_()
        torch.testing.assert_close(self.pages.keys[0][1][4], keys[4:8])
        state.release(["c"])
        # A physical page reused by a new, incomplete request loses its old checkpoint.
        self.pages.prepare([6], 0, 0, 1, True)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            self.pages.prepare([6, 7], 1, 16, 1, True)

    def test_reject_shared_or_reserved_writable_ple_slots(self):
        inputs = batch(["a", "b"], [[1, 2], [1, 3]], [0, 0])
        for bad in (0, -1, 8, 1):
            reqs = {
                "a": SimpleNamespace(block_ids=([1], [2])),
                "b": SimpleNamespace(block_ids=([bad], [3])),
            }
            with self.assertRaisesRegex(RuntimeError, "PLE"):
                RequestSlots(2, 99).prepare(inputs, [2, 2], self.pages, reqs)

    def test_decode_boundary_and_invalid_hits(self):
        self.assertEqual(self.pages.prepare([7], 2, 0, 15, True), ())
        completed = self.pages.prepare([7], 2, 15, 1, False)
        self.idx.keys[2].fill_(6)
        self.pages.publish(SimpleNamespace(rows=[Row(0, 1, 15, 2, completed=completed)]))
        self.pages.prepare([7, 3], 1, 16, 1, True)
        graph = DecodeInputs(3, 48, "cpu")
        graph.stage(SimpleNamespace(rows=[Row(0, 1, 15, 2, ple_slot=6)], dummy=False), 3, 8)
        self.assertEqual(graph.ple_slots.tolist(), [6, 9, 10])
        self.assertTrue(torch.all(self.idx.keys[1, :4] == 6))
        for ids, past in [([7], 16), ([7], 15), ([0], 0), ([8], 0), ([1, 2], 16)]:
            with self.assertRaises(RuntimeError):
                self.pages.prepare(ids, 0, past, 1, True)
        with self.assertRaisesRegex(ValueError, "padding"):
            PrefixPages(self.layers, 1, 0, 16, 8, 1)


class TestMTP(unittest.TestCase):
    def test_graph_rollback_ple_and_sparse_windows(self):
        rng = torch.Generator().manual_seed(24)
        cache = torch.randn(4200, 64, generator=rng).half()

        def identity(x):
            return x

        for w in range(2, 9):
            graph = WindowInputs(2, 4200, "cpu", w)
            draft = WindowInputs(2, 4200, "cpu", w, draft=True)
            keys = torch.zeros(3, 1050, 128, dtype=torch.half)
            draft_keys = keys.clone()
            raw = torch.zeros(4, 4200, 128, dtype=torch.half)
            tail = torch.randn(4, 3, 128, generator=rng).half()
            rollback = torch.zeros(4, 3 + w, 128, dtype=torch.half)
            saved = rollback.clone()
            ref_tail = tail.clone()
            prior = None
            past = [3799, 2050]
            for slot, p in enumerate(past):
                raw[slot, p - p % 4 : p] = tail[slot, : p % 4]
            for keep in [w, 1, w // 2, w]:
                rows = tuple(
                    Row(
                        i * w,
                        i * w + w,
                        p,
                        slot,
                        slot + 3,
                        drafts=w - 1,
                        previous_start=prior and prior[slot],
                        history_offset=keep - 1,
                    )
                    for i, (slot, p) in enumerate(reversed(list(enumerate(past))))
                )
                step = Step(rows, None, None, None)
                graph.stage(step, 2 * w, 10)
                draft.stage(step, 2 * w)
                qk = torch.randn(2 * w, 640, generator=rng).half()
                ids = window_index(qk, graph, keys, tail, cache, identity, identity, rollback=rollback)
                draft_ids = window_index(qk, draft, draft_keys, tail, cache, identity, identity, raw=raw)
                self.assertTrue(torch.equal(ids, draft_ids))
                self.assertTrue(torch.equal(keys[:2], draft_keys[:2]))
                for i, r in enumerate(rows):
                    k = qk[r.start : r.end, 512:]
                    stage_quartet(r, k, ref_tail[r.slot], saved[r.slot])
                    pooled = compress(r, k, ref_tail[r.slot])
                    start = r.past // 4
                    if pooled is not None:
                        expected = rotate(pooled[:, None], cache[4 * start : 4 * (start + len(pooled)) : 4])
                        self.assertTrue(torch.equal(keys[r.slot, start : start + len(pooled)], expected[:, 0]))
                    self.assertEqual(graph.history[9 * i].item(), r.ple_slot * (8 + w) + keep - 1)
                    for j in range(w):
                        length = r.past + j + 1
                        self.assertEqual(
                            graph.layout[r.start + j].tolist(), [length, r.start + j if length >= 2052 else -1]
                        )
                        self.assertEqual(graph.windows[10 * (r.start + j)].item(), i * (9 + w) + j)
                prior, past = past, [p + keep for p in past]
            graph.stage(Step.profile(w * 2, 0), w * 2, 10)
            self.assertEqual(graph.ple_slots.tolist(), [10, 11])
            self.assertTrue((graph.key_ids >= 2100).all())
            self.assertEqual(graph.key_ids.unique().numel(), len(graph.key_ids))

    def test_every_accepted_quartet(self):
        for k in range(1, 8):
            for start in (2049, 2050, 2051, 2052, 3799, 3800):
                seq = torch.arange(start - start % 4, start + k + 1).float()[:, None].expand(-1, 128)
                for accepted in range(1, k + 2):
                    tail = torch.zeros(3, 128)
                    tail[: start % 4] = seq[: start % 4]
                    saved = torch.empty(k + 4, 128)
                    row = Row(0, k + 1, start, 0, drafts=k)
                    keys = seq[start % 4 :]
                    stage_quartet(row, keys, tail, saved)
                    compress(row, keys, tail)
                    past = start + accepted
                    new = Row(0, k + 1, past, 0, drafts=k, previous_start=start)
                    revised = -torch.ones_like(keys)
                    stage_quartet(new, revised, tail, saved)
                    self.assertEqual(tail[: past % 4, 0].tolist(), list(range(past - past % 4, past)))
                    self.assertTrue(torch.equal(saved[past % 4 : past % 4 + k + 1], revised))

    def test_rejection_reorder_and_release(self):
        slots = RequestSlots(2, 4)
        ids = list(range(32))
        slots.prepare(batch(["a", "b"], [ids, ids], [0, 0]), [4, 6])
        slots.prepare(batch(["a", "b"], [ids, ids], [4, 6]), [8, 4], scheduled_drafts={"a": ids[:7], "b": ids[:3]})
        step = slots.prepare(batch(["b", "a"], [ids, ids], [9, 5]), [1, 1])
        self.assertEqual([r.previous_start for r in step.rows], [6, 4])
        self.assertEqual(step.history.tolist(), [[7, 8], [3, 4]])
        slots.release(["b"])
        self.assertIsNone(slots.prepare(batch(["c"], [ids], [0]), [2]).rows[0].previous_start)
        with self.assertRaises(RuntimeError):
            slots.prepare(batch(["a"], [ids], [5]), [1])


class TestSlots(unittest.TestCase):
    def test_reorder_chunk_and_reuse(self):
        state = RequestSlots(2, 99)
        a = [10, 11, 12, 13]
        b = [20, 21, 22, 23]
        first = state.prepare(batch(["a", "b"], [a, b], [0, 0]), [2, 1])
        self.assertEqual(first.ids.tolist(), [10, 11, 20])
        second = state.prepare(batch(["b", "a"], [b, a], [1, 2]), [2, 1])
        self.assertEqual(second.rows, (Row(0, 2, 1, 1), Row(2, 3, 2, 0)))
        self.assertEqual(second.history.tolist(), [[99, 20], [10, 11]])
        state.release(["a", "gone"])
        third = state.prepare(batch(["c"], [a], [0]), [1])
        self.assertEqual(third.rows, (Row(0, 1, 0, 0),))
        self.assertEqual(third.history.tolist(), [[99, 99]])
        with self.assertRaises(RuntimeError):
            state.prepare(batch(["b"], [b], [2]), [1])
        state.release(["b"])
        with self.assertRaises(RuntimeError):
            state.prepare(batch(["b"], [b], [3]), [1])

    def test_hash_matches_scalar(self):
        eos = 99
        state = RequestSlots(2, eos)
        a = [31, eos, 33, 34, 35]
        b = [1, 2, 3, 4, 5]
        state.prepare(batch(["a", "b"], [a, b], [0, 0]), [1, 3])
        step = state.prepare(batch(["b", "a"], [b, a], [3, 1]), [2, 4])
        sizes = torch.arange(23, 39)
        offsets = sizes.cumsum(0) - sizes
        got = ngram_ids(step, eos, torch.tensor([13, 17, 19]), sizes, offsets)
        for i, (x, y, z) in enumerate([(4, 3, 2), (5, 4, 3), (99, 31, 99), (33, 99, 99), (34, 33, 99), (35, 34, 33)]):
            pair = 13 * x ^ 17 * y
            truth = torch.tensor([pair] * 8 + [pair ^ 19 * z] * 8) % sizes + offsets
            self.assertTrue(torch.equal(got[i], truth))

    def test_dummy(self):
        step = Step.profile(3, 99)
        self.assertTrue(step.dummy)
        self.assertEqual(step.offsets.tolist(), [0, 3])


class TestQSA(unittest.TestCase):
    def test_compression(self):
        raw = torch.randn(2211, 128)
        tail = torch.full((3, 128), float("nan"))
        past = 0
        chunks = []
        for n in [1, 1, 1, 2, 508, 1537, 3, 158]:
            result = compress(Row(0, n, past, 0), raw[past : past + n], tail)
            if result is not None:
                chunks.append(result)
            past += n
        self.assertEqual(past, len(raw))
        torch.testing.assert_close(torch.cat(chunks), raw[:-3].reshape(-1, 4, 128).mean(1))
        torch.testing.assert_close(tail, raw[-3:])

    def test_reordered_decode(self):
        cache = torch.cat((torch.ones(4224, 32), torch.zeros(4224, 32)), 1)
        keys = torch.arange(1056).float().view(1, -1, 1).expand(7, -1, 128).clone()
        tail = torch.zeros(7, 3, 128)
        for delta in range(8):
            rows = tuple(
                Row(i, i + 1, pos + delta, slot)
                for i, (slot, pos) in enumerate([(2, 2051), (5, 3800), (0, 10), (4, 2047)])
            )
            x = torch.ones(len(rows), 640)
            x[:, 512:] = delta + 10000
            actual = decode_index(x, rows, keys, tail, cache, lambda y: y, lambda y: y)
            self.assertIsNotNone(actual)
            mask = additive_mask(*actual, 4224, "cpu")
            for i, row in enumerate(rows):
                groups = (row.past + 1) // 4
                if row.past % 4 == 3:
                    if delta >= 3:
                        self.assertEqual(float(keys[row.slot, groups - 1, 0]), delta + 10000 - 1.5)
                else:
                    self.assertEqual(float(tail[row.slot, row.past % 4, 0]), delta + 10000)
                expected = torch.full((4224,), -10000, dtype=torch.float16)
                expected[groups * 4 : row.past + 1] = 0
                keep = keys[row.slot, :groups, 0].topk(min(groups, 512)).indices
                expected.view(-1, 4)[keep] = 0
                self.assertTrue(torch.equal(mask[i], expected))

    def test_mixed_prefix_and_sparse_chunk(self):
        indices = torch.arange(1, 513).reshape(1, -1)
        for past in (3, 2052):
            rows = (Row(0, 1, 10, 2), Row(1, 2, past, 1), Row(2, 5, 2050, 0))
            chunk = indices.expand(2, -1)
            decode = None
            if past == 2052:
                # Extra top-k entries on the short row must be masked.
                decode = (torch.stack((torch.arange(512), indices[0])), torch.tensor([11, 2053]))
            expected = additive_mask(rows, [None, indices if decode else None, chunk], 2112, "cpu")
            actual = additive_mask(rows, MixedSelection(2, decode, [chunk]), 2112, "cpu")
            self.assertTrue(torch.equal(actual, expected))

    def test_ordered_slots_short_then_sparse(self):
        cache = torch.cat((torch.ones(2112, 32), torch.zeros(2112, 32)), 1)
        keys = torch.arange(528).float().view(1, -1, 1).expand(11, -1, 128).clone()
        tail = torch.full((11, 3, 128), -1.0)
        qk = torch.ones(8, 640)
        qk[:, 512:] = 4096
        for past in range(2048, 2055):
            rows = tuple(Row(i, i + 1, past, i + 2) for i in range(8))
            result = decode_index(qk, rows, keys, tail, cache, lambda t: t, lambda t: t)
            if past < 2051:
                self.assertIsNone(result)
            else:
                actual = additive_mask(*result, 2112, "cpu")
                self.assertTrue(torch.all(actual[:, :4] == -10000))
                self.assertTrue(torch.all(actual[:, 4 : past + 1] == 0))
                self.assertTrue(torch.all(actual[:, past + 1 :] == -10000))
        self.assertTrue(torch.all(keys[2:10, 512] == 4096))
        for slot in (0, 1, 10):
            self.assertTrue(torch.all(keys[slot, 512] == 512))
            self.assertTrue(torch.all(tail[slot] == -1))

    def test_partial_rope(self):
        x = torch.randn(19, 4, 128)
        theta = torch.randn(19, 32)
        actual = rotate(x, torch.cat((theta.cos(), theta.sin()), 1))
        complex_x = torch.complex(x[:, :, :32], x[:, :, 32:64])
        rotated = complex_x * torch.exp(1j * theta[:, None])
        torch.testing.assert_close(actual, torch.cat((rotated.real, rotated.imag, x[:, :, 64:]), 2))

    def test_topk_and_causal_tail(self):
        # Strictly increasing scores ensure the first complete block drops at length 2052.
        keys = torch.arange(530).float().view(-1, 1).expand(-1, 128)
        q = torch.ones(7, 4, 128)
        q[:, 2:].neg_()
        selected = select_blocks(q, keys, 2051)
        rows = [Row(0, 2, 2, 1), Row(2, 12, 2048, 0)]
        mask = additive_mask(rows, [None, selected], 2112, "cpu")
        for i, length in enumerate([3, 4] + list(range(2049, 2059))):
            start = max(length // 4 - 512, 0) * 4
            expected = torch.full((2112,), -10000, dtype=torch.half)
            expected[start:length] = 0
            self.assertTrue(torch.equal(mask[i], expected))


if __name__ == "__main__":
    unittest.main()
