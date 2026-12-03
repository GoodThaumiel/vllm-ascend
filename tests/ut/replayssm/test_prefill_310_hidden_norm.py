# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

MODULE = Path(__file__).resolve().parents[3] / "vllm_ascend/_310p/ops/prefill_q_norm.py"


class Prefill310HiddenNormTest(unittest.TestCase):
    def setUp(self):
        self.target_prefill = Mock(return_value=True)
        self.registered = Mock(return_value=True)
        self.format = Mock(return_value=2)
        self.norm = Mock(return_value=("output", "inverse"))
        self.add_norm = Mock(return_value=("output", "inverse", "summed"))
        self.npu_norm = Mock()
        with patch.dict(
            "sys.modules",
            {
                "torch_npu": SimpleNamespace(get_npu_format=self.format, npu_rms_norm=self.npu_norm),
                "vllm_ascend._310p.operator_libraries": SimpleNamespace(
                    operators_registered=self.registered, load_operator_library=Mock()
                ),
                "vllm_ascend._310p.ops.prefill_gmm": SimpleNamespace(
                    supports_device=lambda _: True, target_prefill=self.target_prefill
                ),
                "vllm_ascend.ascend_config": SimpleNamespace(get_ascend_config=Mock()),
            },
        ):
            self.ops = run_path(str(MODULE))
        self.x = torch.empty((4096, 2048), dtype=torch.float16)
        self.weight = torch.empty(2048, dtype=torch.float16)

    def test_wide_prefill_uses_native_reduction_order(self):
        backend = SimpleNamespace(forward=self.norm, with_residual=self.add_norm)
        residual = torch.empty_like(self.x)
        with patch.object(torch.ops, "prefill_310p_hidden_norm", backend):
            result = self.ops["prefill_hidden_norm"](self.x, self.weight, 1e-6)
            added = self.ops["prefill_add_hidden_norm"](self.x, residual, self.weight, 1e-6)
        self.assertEqual(result, "output")
        self.assertEqual(added, ("output", "summed"))
        self.norm.assert_called_once_with(self.x, self.weight, 1e-6, 8, True)
        self.add_norm.assert_called_once_with(self.x, residual, self.weight, 1e-6, True)

    def test_wide_prefill_uses_prefetch_when_registered(self):
        backend = SimpleNamespace(forward_prefetch=self.norm, with_residual_prefetch=self.add_norm)
        residual = torch.empty_like(self.x)
        with patch.object(torch.ops, "prefill_310p_hidden_norm", backend):
            self.assertEqual(self.ops["prefill_hidden_norm"](self.x, self.weight, 1e-6), "output")
            self.assertEqual(
                self.ops["prefill_add_hidden_norm"](self.x, residual, self.weight, 1e-6),
                ("output", "summed"),
            )
        self.norm.assert_called_once_with(self.x, self.weight, 1e-6)
        self.add_norm.assert_called_once_with(self.x, residual, self.weight, 1e-6)

    def test_incompatible_views_and_nonprefill_fall_back(self):
        regular = self.ops["prefill_hidden_norm"]
        add = self.ops["prefill_add_hidden_norm"]
        backend = SimpleNamespace(forward=self.norm, with_residual=self.add_norm)
        with patch.object(torch.ops, "prefill_310p_hidden_norm", backend):
            self.assertIsNone(regular(self.x[:-1], self.weight, 1e-6))
            self.assertIsNone(add(self.x, self.x.float(), self.weight, 1e-6))
            self.assertIsNone(add(self.x, torch.empty_like(self.x.T).contiguous().T, self.weight, 1e-6))
            with patch.object(self.format, "return_value", 29):
                self.assertIsNone(regular(self.x, self.weight, 1e-6))
            with patch.object(self.target_prefill, "return_value", False):
                self.assertIsNone(regular(self.x, self.weight, 1e-6))
            with patch.object(self.registered, "return_value", False):
                self.assertIsNone(regular(self.x, self.weight, 1e-6))
        self.norm.assert_not_called()
        self.add_norm.assert_not_called()

    def test_gdn_gate_dispatch_retains_native_norm_and_projection_view(self):
        x = self.x.view(4096, 16, 128)
        projection = torch.empty((4096, 6144), dtype=torch.float16)
        gate = projection[:, 4096:].view_as(x)
        weight = self.weight[:128]
        normalized = torch.empty_like(x.view(-1, 128))
        output = torch.empty_like(normalized)
        self.npu_norm.return_value = (normalized, None)
        fused_gate = Mock(return_value=(output, None))
        dispatch = self.ops["prefill_gdn_gated_norm"]
        folded_gate = Mock(return_value=output)
        backend = SimpleNamespace(forward=fused_gate)
        with patch.object(torch.ops, "prefill_310p_gated_norm", backend):
            result = dispatch(x, gate, weight, 1e-6)
            self.assertEqual(result.shape, x.shape)
            self.assertEqual(result.data_ptr(), output.data_ptr())
            fused_gate.assert_called_once_with(normalized, gate, weight, 1e-6, 4)
            self.assertEqual(self.npu_norm.call_args.args[0].data_ptr(), x.data_ptr())
            self.assertIsNone(dispatch(x, gate.contiguous(), weight, 1e-6))
            self.assertIsNone(dispatch(x, projection[:, 1:2049].view_as(x), weight, 1e-6))
            self.npu_norm.assert_called_once()

            self.npu_norm.reset_mock()
            fused_gate.reset_mock()
            self.format.side_effect = lambda tensor: 0 if tensor is x else 2
            self.assertIsNone(dispatch(x, gate, weight, 1e-6, folded=True))
            backend.forward_folded = folded_gate
            self.assertEqual(dispatch(x, gate, weight, 1e-6).data_ptr(), output.data_ptr())
            self.npu_norm.assert_not_called()
            fused_gate.assert_not_called()
            folded_gate.assert_called_once()
            raw, actual_gate, actual_weight, eps = folded_gate.call_args.args
            self.assertEqual(raw.data_ptr(), x.data_ptr())
            self.assertIs(actual_gate, gate)
            self.assertIs(actual_weight, weight)
            self.assertEqual(eps, 1e-6)
            self.format.side_effect = lambda tensor: 29 if tensor is x else 2
            self.assertIsNone(dispatch(x, gate, weight, 1e-6, folded=True))
            self.format.side_effect = None
            self.target_prefill.return_value = False
            self.assertIsNone(dispatch(x, gate, weight, 1e-6))
            self.target_prefill.return_value = True
            self.registered.return_value = False
            self.assertIsNone(dispatch(x, gate, weight, 1e-6))
            self.npu_norm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
