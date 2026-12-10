# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]


class Prefill310QkvzTest(unittest.TestCase):
    def setUp(self):
        self.weight = torch.empty(6144, 2048, dtype=torch.float16)
        self.metadata = SimpleNamespace(num_prefills=2, num_spec_decodes=48, num_actual_tokens=7600)
        self.config = SimpleNamespace(prefill_qkvz_pad_row=True, prefill_qkvz_nz=False, dflash_timing_trace=False)
        self.context = SimpleNamespace(attn_metadata={"model.layers.0.linear_attn": self.metadata})
        self.target_prefill = Mock(return_value=True)
        self.npu = SimpleNamespace(
            get_npu_format=lambda tensor: 29 if tensor is self.weight else 2,
            npu_format_cast=Mock(),
        )
        with patch.dict(
            "sys.modules",
            {
                "torch_npu": self.npu,
                "vllm.forward_context": SimpleNamespace(get_forward_context=lambda: self.context),
                "vllm_ascend._310p.ops.prefill_gmm": SimpleNamespace(
                    FRACTAL_NZ=29, supports_device=lambda _: True, target_prefill=self.target_prefill
                ),
                "vllm_ascend.ascend_config": SimpleNamespace(get_ascend_config=lambda: self.config),
            },
        ):
            self.prepare = run_path(str(ROOT / "vllm_ascend/_310p/ops/prefill_qkvz.py"))["prepare_qkvz_input"]

    def test_mixed_allowlist_adds_exactly_one_zero_row(self):
        self.context.prefill_projection_hits = {}
        self.config.dflash_timing_trace = True
        for rows in (7552, 7600, 7616):
            with self.subTest(rows=rows):
                self.metadata.num_actual_tokens = rows
                x = torch.full((rows, 2048), 0.5, dtype=torch.float16)
                out = self.prepare(x, self.weight, tp_size=2)
                self.assertEqual(out.shape, (rows + 1, 2048))
                self.assertTrue(torch.equal(out[:-1], x))
                self.assertEqual(torch.count_nonzero(out[-1]).item(), 0)
        self.npu.npu_format_cast.assert_not_called()
        self.assertEqual(self.context.prefill_projection_hits, {"qkvz_pad": 3})

    def test_mixed_guard_preserves_input_outside_tested_metadata_and_tp_geometry(self):
        x = torch.empty((7600, 2048), dtype=torch.float16)
        for tp, prefill, spec, actual in ((1, 2, 48, 7600), (2, 2, 0, 7600), (2, 0, 48, 7600), (2, 2, 48, 7599)):
            with self.subTest(tp=tp, prefill=prefill, spec=spec, actual=actual):
                self.metadata.num_prefills, self.metadata.num_spec_decodes, self.metadata.num_actual_tokens = (
                    prefill, spec, actual,
                )
                self.assertIs(self.prepare(x, self.weight, tp_size=tp), x)
        self.target_prefill.return_value = False
        self.metadata.num_prefills, self.metadata.num_spec_decodes, self.metadata.num_actual_tokens = (2, 48, 7600)
        self.assertIs(self.prepare(x, self.weight, tp_size=2), x)
        self.target_prefill.return_value = True
        self.config.prefill_qkvz_pad_row = False
        self.assertIs(self.prepare(x, self.weight, tp_size=2), x)

    def test_preserves_8000_fallback_and_existing_8192_route(self):
        self.metadata.num_actual_tokens = 8000
        x = torch.empty((8000, 2048), dtype=torch.float16)
        self.assertIs(self.prepare(x, self.weight, tp_size=2), x)
        self.config.prefill_qkvz_nz = True
        self.assertIs(self.prepare(x, self.weight, tp_size=2), self.npu.npu_format_cast.return_value)
        self.npu.npu_format_cast.assert_called_once_with(x, 29)
        self.config.prefill_qkvz_nz = False
        self.metadata.num_spec_decodes = 0
        del self.config.dflash_timing_trace
        x = torch.zeros((8192, 2048), dtype=torch.float16)
        self.assertEqual(self.prepare(x, self.weight).shape, (8193, 2048))
