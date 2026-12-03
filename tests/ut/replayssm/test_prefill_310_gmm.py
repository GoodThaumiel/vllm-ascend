# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]


class Prefill310GmmTest(unittest.TestCase):
    def setUp(self):
        self.context = SimpleNamespace(attn_metadata={"layer": SimpleNamespace(num_prefills=1)}, is_draft_model=False)
        bundle = run_path(str(ROOT / "vllm_ascend/_310p/operator_libraries.py"))
        self.npu = SimpleNamespace(npu_dynamic_quant=Mock(), npu_moe_init_routing_v2=Mock())
        with patch.dict(
            "sys.modules",
            {
                "torch_npu": self.npu,
                "vllm_ascend._310p.operator_libraries": SimpleNamespace(**bundle),
                "vllm.forward_context": SimpleNamespace(
                    get_forward_context=lambda: self.context, is_forward_context_available=lambda: True
                ),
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
