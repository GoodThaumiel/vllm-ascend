# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]


class Prefill310OutputProjectionTest(unittest.TestCase):
    def setUp(self):
        self.layer = SimpleNamespace(
            weight=torch.empty((2048, 2048), dtype=torch.float16),
            prefix="model.layers.0.linear_attn.out_proj",
            bias=None,
            tp_size=2,
            custom_op=None,
            input_is_parallel=True,
            reduce_results=True,
        )
        self.npu = SimpleNamespace(get_npu_format=Mock(side_effect=lambda x: 29 if x is self.layer.weight else 2))
        self.config = SimpleNamespace(prefill_output_proj_split=True, dflash_timing_trace=False)
        self.on_target = Mock(return_value=True)
        self.mixed = Mock(return_value=True)
        self.trace_projection = Mock()
        self.gemm = Mock(side_effect=lambda x, weight, bias: x)
        with patch.dict(
            "sys.modules",
            {
                "torch_npu": self.npu,
                "vllm_ascend._310p.ops.prefill_gmm": SimpleNamespace(
                    FRACTAL_NZ=29, supports_device=lambda _: True, target_prefill=self.on_target
                ),
                "vllm_ascend._310p.ops.prefill_qkvz": SimpleNamespace(
                    FORMAT_ND=2, has_mixed_target_rows=self.mixed, trace_prefill_projection=self.trace_projection
                ),
                "vllm_ascend.ascend_config": SimpleNamespace(get_ascend_config=lambda: self.config),
            },
        ):
            module = run_path(str(ROOT / "vllm_ascend/_310p/ops/prefill_output_proj.py"))
        self.split = module["split_prefill_output_projection"]

    def test_splits_verified_sizes_in_order_for_both_projections(self):
        self.config.dflash_timing_trace = True
        cases = (
            (7600, "linear_attn.out_proj"),
            (7616, "self_attn.o_proj"),
            (7824, "linear_attn.out_proj"),
            (7848, "self_attn.o_proj"),
            (8000, "self_attn.o_proj"),
            (8064, "linear_attn.out_proj"),
        )
        for rows, projection in cases:
            with self.subTest(rows=rows, projection=projection):
                self.layer.prefix = f"model.layers.0.{projection}"
                x = torch.zeros((rows, 2048), dtype=torch.float16)
                x[4096:] = 1
                with patch.object(torch.ops, "vllm", SimpleNamespace(unquantized_gemm=self.gemm)):
                    output = self.split(self.layer, x)
                self.assertTrue(torch.equal(output, x))
                first, second = (call.args for call in self.gemm.call_args_list)
                self.assertEqual((first[0].shape[0], second[0].shape[0]), (4096, rows - 4096))
                for _, weight, bias in (first, second):
                    self.assertIs(weight, self.layer.weight)
                    self.assertIsNone(bias)
                self.gemm.reset_mock()
        self.assertEqual(
            [call.args for call in self.trace_projection.call_args_list],
            [
                ("gdn_out_split",), ("attn_out_split",), ("gdn_out_split",),
                ("attn_out_split",), ("attn_out_split",), ("gdn_out_split",),
            ],
        )

    def test_leaves_other_sizes_and_ineligible_layers_on_original_route(self):
        for rows in (4500, 6558, 7552, 7680, 7806, 7836, 8070, 8076, 8192):
            with self.subTest(rows=rows):
                self.assertIsNone(self.split(self.layer, torch.empty((rows, 2048), dtype=torch.float16)))
        x = torch.empty((7600, 2048), dtype=torch.float16)
        for attr, value in (
            ("prefix", "model.layers.0.mlp.down_proj"),
            ("tp_size", 1),
            ("custom_op", object()),
            ("bias", torch.empty(2048, dtype=torch.float16)),
            ("input_is_parallel", False),
            ("reduce_results", False),
        ):
            with self.subTest(attr=attr), patch.object(self.layer, attr, value):
                self.assertIsNone(self.split(self.layer, x))
        for state in (self.on_target, self.mixed):
            with self.subTest(state=state), patch.object(state, "return_value", False):
                self.assertIsNone(self.split(self.layer, x))
        with patch.object(self.config, "prefill_output_proj_split", False):
            self.assertIsNone(self.split(self.layer, x))
        with patch.object(self.npu.get_npu_format, "side_effect", lambda _: 2):
            self.assertIsNone(self.split(self.layer, x))
        self.gemm.assert_not_called()
