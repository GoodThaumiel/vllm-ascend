# SPDX-License-Identifier: Apache-2.0
import unittest
from enum import Enum
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]


class GraphMode(Enum):
    NONE = 0
    FULL = 1


class Prefill310GmmTest(unittest.TestCase):
    def setUp(self):
        self.context = SimpleNamespace(attn_metadata={"layer": SimpleNamespace(num_prefills=1)}, is_draft_model=False)
        self.config = SimpleNamespace(
            prefill_moe_route_metadata=True, decode_probe_gmm1=False, prefill_moe_exact_small_mixed=False
        )
        bundle = run_path(str(ROOT / "vllm_ascend/_310p/operator_libraries.py"))
        self.npu = SimpleNamespace(npu_dynamic_quant=Mock(), npu_moe_init_routing_v2=Mock())
        with patch.dict(
            "sys.modules",
            {
                "torch_npu": self.npu,
                "vllm_ascend._310p.operator_libraries": SimpleNamespace(**bundle),
                "vllm_ascend.ascend_config": SimpleNamespace(
                    get_ascend_config=lambda: self.config
                ),
                "vllm.logger": SimpleNamespace(logger=Mock()),
                "vllm.forward_context": SimpleNamespace(
                    get_forward_context=lambda: self.context, is_forward_context_available=lambda: True
                ),
                "vllm.config": SimpleNamespace(CUDAGraphMode=GraphMode),
            },
        ):
            self.ops = run_path(str(ROOT / "vllm_ascend/_310p/ops/prefill_gmm.py"))

    def test_routes_quantized_rows_and_scales_with_same_permutation(self):
        x = torch.zeros((2, 2048), dtype=torch.float16)
        quantized = torch.stack((torch.ones(2048, dtype=torch.int8), torch.full((2048,), -1, dtype=torch.int8)))
        scales = torch.tensor([0.25, 0.5])
        ids = torch.zeros((2, 8), dtype=torch.int32)
        source_to_sorted = torch.tensor([1, 9, 4, 6, 8, 14, 3, 13, 7, 11, 2, 12, 0, 5, 10, 15], dtype=torch.int32)
        groups = torch.zeros(256, dtype=torch.int64)
        self.npu.npu_dynamic_quant.return_value = quantized, scales
        self.npu.npu_moe_init_routing_v2.return_value = None, source_to_sorted, groups, None

        sorted_x, sorted_scales, indices, ends = self.ops["dispatch_prequantized"](x, ids)
        self.assertIs(self.npu.npu_dynamic_quant.call_args.args[0], x)
        dummy, actual_ids = self.npu.npu_moe_init_routing_v2.call_args.args
        self.assertEqual(dummy.shape, (2, 32))
        self.assertIs(actual_ids, ids)
        self.assertIs(indices, source_to_sorted)
        self.assertIs(ends, groups)
        torch.testing.assert_close(sorted_x[indices.long()], quantized.repeat_interleave(8, dim=0))
        torch.testing.assert_close(sorted_scales[indices.long()], scales.repeat_interleave(8))

    def test_prepare_keeps_unique_activations_for_indexed_gmm1(self):
        hidden = torch.zeros(2, 32, dtype=torch.float16)
        quantized = hidden.to(torch.int8)
        scales = torch.tensor([0.25, 0.5])
        ids = torch.zeros((2, 8), dtype=torch.int32)
        reverse = torch.arange(15, -1, -1, dtype=torch.int32)
        groups = torch.full((256,), 16, dtype=torch.int64)
        self.npu.npu_dynamic_quant.return_value = quantized, scales
        self.npu.npu_moe_init_routing_v2.return_value = None, reverse, groups, None

        unique, sorted_scales, actual_reverse, ends, source_rows = self.ops["prepare_prequantized"](hidden, ids)
        self.assertIs(unique, quantized)
        self.assertIs(actual_reverse, reverse)
        self.assertIs(ends, groups)
        torch.testing.assert_close(source_rows, torch.tensor([1] * 8 + [0] * 8, dtype=torch.int32))
        torch.testing.assert_close(sorted_scales, torch.tensor([0.5] * 8 + [0.25] * 8))

    def test_prefers_supplied_sorted_map_and_uses_inverse_when_absent(self):
        tokens = 1024
        x = torch.zeros(tokens, 4, dtype=torch.float16)
        q = torch.arange(tokens * 4).reshape(tokens, 4).to(torch.int8)
        scales = torch.arange(tokens, dtype=torch.float32)
        ids = torch.zeros(tokens, 8, dtype=torch.int32)
        reverse = torch.arange(tokens * 8, dtype=torch.int32).flip((0,))
        groups = torch.full((256,), tokens * 8, dtype=torch.int32)
        forward = torch.arange(tokens, dtype=torch.int32).repeat_interleave(8).flip((0,))
        self.npu.npu_dynamic_quant.return_value = q, scales
        dispatch = self.ops["dispatch_prequantized"]
        for mode in ("maps", "oversized_shard", "older_library"):
            with self.subTest(mode=mode):
                route_ops = SimpleNamespace(stable_reverse=Mock(return_value=(reverse, groups, None)))
                if mode != "older_library":
                    route_ops.stable_maps = Mock(
                        return_value=(reverse, groups, None, forward if mode == "maps" else None)
                    )
                inverse = Mock(wraps=self.ops["source_tokens_by_sorted_row"])
                with (
                    patch.object(torch.ops, "prefill_310p_route", route_ops),
                    patch.dict(
                        dispatch.__globals__,
                        {
                            "target_prefill": lambda: True,
                            "supports_device": lambda _: True,
                            "source_tokens_by_sorted_row": inverse,
                        },
                    ),
                ):
                    sorted_q, sorted_scales, indices, ends = dispatch(x, ids)
                self.assertEqual(inverse.call_count, int(mode != "maps"))
                self.assertEqual(route_ops.stable_reverse.call_count, int(mode == "older_library"))
                self.assertIs(indices, reverse)
                self.assertIs(ends, groups)
                torch.testing.assert_close(sorted_q, q.index_select(0, forward))
                torch.testing.assert_close(sorted_scales, scales.index_select(0, forward))
        self.npu.npu_moe_init_routing_v2.assert_not_called()

    def test_excludes_decode_draft_and_graph_capture(self):
        for prefills, draft, capture, expected in (
            (1, False, False, True),
            (0, False, False, False),
            (1, True, False, False),
            (1, False, True, False),
        ):
            with self.subTest(prefills=prefills, draft=draft, capture=capture):
                self.context.attn_metadata["layer"].num_prefills = prefills
                self.context.is_draft_model = draft
                with patch.object(
                    torch, "npu", SimpleNamespace(is_current_stream_capturing=Mock(return_value=capture)), create=True
                ):
                    self.assertEqual(self.ops["target_prefill"](), expected)

    def test_rows_and_operator_registration(self):
        for rows, expected in (
            (1016, False),
            (1024, True),
            (32008, True),
            (32009, False),
            (65536, True),
            (65544, False),
        ):
            with self.subTest(rows=rows):
                self.assertEqual(self.ops["supports_rows"](rows), expected)
        ops = SimpleNamespace(gmm1=Mock(), gmm2_quant_probe=Mock())
        with patch.object(torch.ops, "replayssm_310p_prefill_gmm", ops):
            self.assertFalse(self.ops["prefill_gmm_available"]())
            ops.gmm2 = Mock()
            self.assertTrue(self.ops["prefill_gmm_available"]())
            self.assertIs(self.ops["prefill_gmm_ops"](), ops)

    def test_verify_probe_is_limited_to_full_b64_target(self):
        probe = self.ops["target_full_decode_b64"]
        self.context.cudagraph_runtime_mode = GraphMode.FULL
        self.context.batch_descriptor = SimpleNamespace(uniform=True, num_reqs=64, num_tokens=384)
        self.assertTrue(probe(384, enabled=True))
        self.assertFalse(probe(384, enabled=False))
        self.assertFalse(probe(448, enabled=True))
        self.context.batch_descriptor.num_tokens = 448
        self.assertFalse(probe(384, enabled=True))
        self.context.batch_descriptor.num_tokens = 384
        self.context.batch_descriptor.uniform = False
        self.assertFalse(probe(384, enabled=True))
        self.context.batch_descriptor.uniform = True
        self.context.is_draft_model = True
        self.assertFalse(probe(384, enabled=True))
        self.context.is_draft_model = False
        self.context.cudagraph_runtime_mode = GraphMode.NONE
        self.assertFalse(probe(384, enabled=True))

    def test_decode_gmm1_uses_phase_x_and_sorted_maps(self):
        rows = 384
        self.context.cudagraph_runtime_mode = GraphMode.FULL
        self.context.batch_descriptor = SimpleNamespace(uniform=True, num_reqs=64, num_tokens=rows)
        x = torch.tensor([[0.5, -0.25], [2**-17, -2**-17]], dtype=torch.float16).repeat(rows // 2, 1)
        ids = torch.zeros((rows, 8), dtype=torch.int32)
        reverse = torch.arange(rows * 8, dtype=torch.int32).flip((0,))
        forward = (reverse // 8).contiguous()
        groups = torch.full((256,), rows * 8, dtype=torch.int32)
        kernels = SimpleNamespace(gmm1_indexed=Mock())
        router = SimpleNamespace(stable_maps=Mock(return_value=(reverse, groups, None, forward)))
        enabled = self.ops["decode_gmm1_enabled"]
        with (
            patch.object(torch.ops, "replayssm_310p_prefill_gmm", kernels),
            patch.object(torch.ops, "prefill_310p_route", router),
        ):
            self.assertFalse(enabled(ids))
            self.config.decode_probe_gmm1 = True
            self.assertTrue(enabled(ids))
            self.assertFalse(enabled(ids[: rows - 1]))
            self.assertFalse(enabled(ids.to(torch.int64)))
            self.context.is_draft_model = True
            self.assertFalse(enabled(ids))
            self.context.is_draft_model = False
            with patch.object(torch.ops, "prefill_310p_route", SimpleNamespace()):
                self.assertFalse(enabled(ids))
            q, scales, returned_reverse, ends, source = self.ops["prepare_prequantized"](x, ids)
        torch.testing.assert_close(q[0], torch.tensor([127, -64], dtype=torch.int8), rtol=0, atol=0)
        torch.testing.assert_close(q[1], torch.zeros(2, dtype=torch.int8), rtol=0, atol=0)
        torch.testing.assert_close(scales, (x.float().abs().amax(dim=1) / 127).index_select(0, forward))
        self.assertIs(returned_reverse, reverse)
        self.assertIs(ends, groups)
        self.assertIs(source, forward)
        router.stable_maps.assert_called_once_with(ids)
        self.npu.npu_dynamic_quant.assert_not_called()

    def test_small_mixed_gmm1_quantizes_only_the_exact_batch(self):
        rows = 906
        self.config.prefill_moe_exact_small_mixed = True
        metadata = self.context.attn_metadata["layer"]
        metadata.num_spec_decodes = 63
        metadata.num_spec_decode_tokens = 378
        metadata.num_prefill_tokens = 528
        ids = torch.zeros((rows, 8), dtype=torch.int32)
        x = torch.ones((rows, 2048), dtype=torch.float16)
        reverse = torch.arange(rows * 8, dtype=torch.int32)
        source = reverse // 8
        groups = torch.full((256,), rows * 8, dtype=torch.int32)
        exact = Mock(return_value=(torch.zeros((912, 2048), dtype=torch.int8), torch.ones(912)))
        with (
            patch.object(torch.ops, "replayssm_310p_prefill_gmm", SimpleNamespace(gmm1_indexed=Mock())),
            patch.object(
                torch.ops,
                "prefill_310p_route",
                SimpleNamespace(stable_maps=Mock(return_value=(reverse, groups, None, source))),
            ),
            patch.object(torch.ops, "replayssm_310p_gmm1_exact", SimpleNamespace(prequant=exact)),
            patch.dict(self.ops["target_prefill"].__globals__, {"target_prefill": lambda: True}),
        ):
            self.assertTrue(self.ops["small_mixed_gmm1_enabled"](ids))
            q, scales, _, _, _ = self.ops["prepare_prequantized"](x, ids)
            self.assertEqual(q.shape, x.shape)
            self.assertEqual(scales.shape, (rows * 8,))
            pad_input = exact.call_args.args[0]
            torch.testing.assert_close(pad_input[:rows], x)
            self.assertFalse(pad_input[rows:].any())
            metadata.num_spec_decode_tokens = 377
            self.assertFalse(self.ops["small_mixed_gmm1_enabled"](ids))
