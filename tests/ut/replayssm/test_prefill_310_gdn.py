# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

OPS = Path(__file__).resolve().parents[3] / "vllm_ascend/_310p/ops/gdn_prefill.py"
CHUNK = OPS.with_name("fla") / "chunk_gated_delta_rule.py"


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

    def test_conv_reads_aligned_projection_view_with_new_bundle(self):
        _, *metadata = self.conv_args()
        backing = torch.empty(39, 384, dtype=torch.float16)
        projection_view = backing[1:-1, 16:272]
        other_view = backing[1:-1, :256]
        ops = SimpleNamespace(conv_tile32=Mock(), conv_strided=Mock())
        with patch.object(torch.ops, "prefill_310p_conv", ops):
            self.ops["prefill_conv"](projection_view, *metadata)
            self.assertIs(ops.conv_strided.call_args.args[0], projection_view)
            ops.conv_tile32.assert_not_called()
        with patch.object(torch.ops, "prefill_310p_conv", SimpleNamespace(conv_tile32=ops.conv_tile32)):
            self.ops["prefill_conv"](other_view, *metadata)
        packed = ops.conv_tile32.call_args.args[0]
        self.assertTrue(packed.is_contiguous())
        self.assertNotEqual(packed.data_ptr(), other_view.data_ptr())

    def test_checkpoint_write_preserves_other_backing_pages(self):
        slots = torch.tensor([2, 0], dtype=torch.int32)
        checkpoint = torch.arange(24, dtype=torch.float16).view(2, 2, 2, 3)
        expected = torch.full((8, 2, 2, 3), -1.0, dtype=torch.float16)
        expected[1::2][slots] = checkpoint
        for enabled in (False, True):
            backing = torch.full_like(expected, -1.0)
            self.ops["store_prefill_checkpoint"](backing[1::2], slots, checkpoint, allow_index_copy=enabled)
            torch.testing.assert_close(backing, expected, atol=0, rtol=0)

    def test_prefill_checkpoint_mask_zeroes_discarded_nan_without_writing_cache(self):
        state = torch.ones((4, 16, 128, 128), dtype=torch.float16)
        state[-1].fill_(float("nan"))
        slots = torch.tensor([-1, 2], dtype=torch.int32)
        has_state = torch.tensor([False, True])
        old_values = state.view(torch.int16).clone()
        initial = self.ops["load_prefill_checkpoint"](state, slots, has_state, allow_masked_fill=True)
        torch.testing.assert_close(initial[0], torch.zeros_like(initial[0]), atol=0, rtol=0)
        torch.testing.assert_close(initial[1], state[2], atol=0, rtol=0)
        torch.testing.assert_close(state.view(torch.int16), old_values, atol=0, rtol=0)

    def test_scatter_update_handles_split_indices_and_preserves_output_tail(self):
        backing = torch.full((9, 16, 128), -17, dtype=torch.float16)
        out = backing[1:-1]
        order = torch.tensor([0, 1, 3, 4, 2, 5, 6])
        prefill_rows, spec_rows = order.split((4, 3))
        prefill_out = torch.ones((4, 16, 128), dtype=torch.float16)
        spec_out = torch.full((3, 16, 128), 2, dtype=torch.float16)
        scatter = self.ops["index_copy_prefill_outputs"]
        self.assertTrue(scatter(out, spec_rows, prefill_rows, spec_out, prefill_out))
        torch.testing.assert_close(out[spec_rows], spec_out, atol=0, rtol=0)
        torch.testing.assert_close(out[prefill_rows], prefill_out, atol=0, rtol=0)
        self.assertTrue(bool((backing[[0, -1]] == -17).all()))
        before = backing.clone()
        self.assertFalse(scatter(out, spec_rows, prefill_rows, spec_out.transpose(1, 2), prefill_out))
        torch.testing.assert_close(backing, before, atol=0, rtol=0)


class Prefill310ChunkPaddingTest(unittest.TestCase):
    def test_flat_padding_preserves_zero_rows_and_unpadded_offsets(self):
        with patch.dict(
            "sys.modules",
            {
                "vllm_ascend._310p.ops.compute_wy": SimpleNamespace(
                    compute_raw_wy_for_prefill=None, compute_wy_for_prefill=None
                ),
                "vllm_ascend._310p.ops.fla.l2norm": SimpleNamespace(l2norm_310p=None),
            },
        ):
            funcs = run_path(str(CHUNK))
        for offsets in ([0, 3, 3, 67, 73], [0, 64, 128], [0, 0, 0], []):
            with self.subTest(offsets=offsets):
                tokens = offsets[-1] if offsets else 0
                values = torch.arange(tokens * 16, dtype=torch.float16).view(1, tokens, 2, 8)[..., ::2]
                gates = values[..., 0].float()
                args = (values, values, values, gates, gates.half(), torch.tensor(offsets, dtype=torch.int64), 64)
                baseline = funcs["_pad_varlen_to_chunk"](*args)
                candidate = funcs["_pad_varlen_to_chunk_flat"](*args)
                self.assertEqual(candidate[5], baseline[5])
                for actual, expected in zip(candidate[:5] + candidate[6:], baseline[:5] + baseline[6:], strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
