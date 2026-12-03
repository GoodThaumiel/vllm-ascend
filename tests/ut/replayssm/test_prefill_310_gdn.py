# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

OPS = Path(__file__).resolve().parents[3] / "vllm_ascend/_310p/ops/gdn_prefill.py"


class Prefill310GDNTest(unittest.TestCase):
    def setUp(self):
        bundle = run_path(str(OPS.parents[1] / "operator_libraries.py"))
        with patch.dict(
            "sys.modules",
            {
                "torch_npu": SimpleNamespace(get_npu_format=lambda _: 2),
                "vllm.logger": SimpleNamespace(logger=Mock()),
                "vllm_ascend._310p.operator_libraries": SimpleNamespace(**bundle),
                "vllm_ascend._310p.ops.prefill_gmm": SimpleNamespace(supports_device=lambda _: True),
            },
        ):
            self.ops = run_path(str(OPS))

    def conv_args(self):
        return (
            torch.empty(37, 256, dtype=torch.float16),
            torch.arange(1024, dtype=torch.float16).view(256, 4).t(),
            torch.empty(10, 8, 256, dtype=torch.float16)[1:],
            torch.tensor([0, 5, 37], dtype=torch.int32),
            torch.tensor([[2, 9], [4, 7]], dtype=torch.int32)[:, 0],
            torch.tensor([False, True]),
        )

    def test_conv_packs_weight_and_metadata_without_cloning_state(self):
        args = self.conv_args()
        op = Mock(return_value=args[0])
        with patch.object(torch.ops, "prefill_310p_conv", SimpleNamespace(conv_tile32=op)):
            self.assertIs(self.ops["prefill_conv"](*args), args[0])
        x, weight, state, offsets, slots, warm = op.call_args.args
        self.assertIs(state, args[2])
        self.assertTrue(all(t.is_contiguous() for t in (x, weight, state, offsets, slots, warm)))
        torch.testing.assert_close(weight, args[1])
        torch.testing.assert_close(slots, args[4])
        torch.testing.assert_close(warm, args[5].int())

    def test_conv_falls_back_for_unhandled_metadata_and_state(self):
        x, weight, state, offsets, slots, warm = self.conv_args()
        with patch.object(torch.ops, "prefill_310p_conv", SimpleNamespace(conv_tile32=Mock())):
            self.assertIsNone(self.ops["prefill_conv"](x, weight, state, offsets, slots.long(), warm))
            self.assertIsNone(self.ops["prefill_conv"](x, weight, state[::2], offsets, slots, warm))
        self.assertIsNone(self.ops["prefill_conv"](x, weight, state, offsets, slots, warm))

    def test_checkpoint_write_preserves_other_backing_pages(self):
        slots = torch.tensor([2, 0], dtype=torch.int32)
        checkpoint = torch.arange(24, dtype=torch.float16).view(2, 2, 2, 3)
        expected = torch.full((8, 2, 2, 3), -1.0, dtype=torch.float16)
        expected[1::2][slots] = checkpoint
        for enabled in (False, True):
            backing = torch.full_like(expected, -1.0)
            self.ops["store_prefill_checkpoint"](backing[1::2], slots, checkpoint, allow_index_copy=enabled)
            torch.testing.assert_close(backing, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
