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
        with patch.dict(
            "sys.modules",
            {
                "torch_npu": SimpleNamespace(get_npu_format=self.format),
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


if __name__ == "__main__":
    unittest.main()
