# SPDX-License-Identifier: Apache-2.0
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "vllm_ascend/ops/replayssm/align.py"


class TestReplaySDAlign(unittest.TestCase):
    def setUp(self):
        self.compact = Mock()
        self.impl = {
            "torch": torch,
            "REPLAYSSM_SD_MAX_HISTORY": 16,
            "replayssm_sd_compact": self.compact,
        }
        module = ast.parse(SOURCE.read_text())
        module.body = [node for node in module.body if isinstance(node, ast.FunctionDef)]
        exec(compile(module, str(SOURCE), "exec"), self.impl)

    def test_cut_includes_only_accepted_tokens_before_boundary(self):
        cut = self.impl["accepted_at_boundary"]
        self.assertEqual(cut(382, 1, 384), 0)
        self.assertEqual(cut(382, 3, 384), 2)
        self.assertEqual(cut(383, 1, 384), 1)
        self.assertEqual(cut(384, 4, 384), 0)

    def test_live_history_after_verify_may_already_be_folded(self):
        history = self.impl["history_at_boundary"]
        lengths, bases = history(
            torch.tensor([7, 7, 0]),
            torch.tensor([30, 30, 0]),
            torch.tensor([0, 1, 0]),
            torch.tensor([2, 2, 1]),
            32,
        )
        torch.testing.assert_close(lengths, torch.tensor([9, 2, 1]))
        torch.testing.assert_close(bases, torch.tensor([30, 5, 0]))

    def test_boundary_copies_keep_the_live_checkpoint_on_crossing(self):
        conv = torch.arange(4 * 6 * 2).reshape(4, 6, 2)
        checkpoint = torch.arange(4 * 2 * 32).reshape(4, 2, 32, 1)
        original_conv = conv.clone()
        original_checkpoints = checkpoint.clone()
        layer = SimpleNamespace(
            kv_cache=[conv, checkpoint],
            _replayssm_sd_d_ring=None,
            _replayssm_sd_k_ring=None,
            _replayssm_sd_g_ring=None,
            _replayssm_sd_verify_status=torch.empty(4, dtype=torch.int32),
        )
        self.impl["publish_checkpoints"](
            [layer],
            [(0, 1, 3), (2, 2, 2)],
            torch.tensor([1, 2]),
            torch.tensor([2, 3]),
            torch.tensor([19, 1]),
            torch.tensor([31, 12]),
            32,
            24,
            conv_dim_first=False,
        )
        torch.testing.assert_close(checkpoint[0], original_checkpoints[0])
        torch.testing.assert_close(checkpoint[1], original_checkpoints[0])
        torch.testing.assert_close(conv[1, :4], original_conv[0, 2:])
        torch.testing.assert_close(conv[2, :5], original_conv[2, 1:])
        calls = self.compact.call_args_list
        self.assertEqual(len(calls), 2)
        torch.testing.assert_close(calls[0].args[5], torch.tensor([16, 1]))
        torch.testing.assert_close(calls[1].args[5], torch.tensor([3, 0]))
        torch.testing.assert_close(calls[1].args[6], torch.tensor([15, 28]))

    def test_scheduler_hashes_the_newly_accepted_boundary(self):
        def original(_scheduler, request, tokens, **_kwargs):
            request.num_tokens += len(tokens)
            return tokens, False

        path = ROOT / "vllm_ascend/patch/platform/patch_mamba_block_aligned_split.py"
        module = ast.parse(path.read_text())
        function = next(
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef) and node.name == "_update_request_with_output"
        )
        function.decorator_list = []
        module.body = [function]
        namespace = {
            "Scheduler": object,
            "Request": object,
            "_original_update_request_with_output": original,
            "replayssm_sd_enabled": lambda config: config.enabled,
        }
        exec(compile(module, str(path), "exec"), namespace)
        update = namespace["_update_request_with_output"]
        scheduler = SimpleNamespace(
            need_mamba_block_aligned_split=True,
            cache_config=SimpleNamespace(mamba_block_size=384, block_size=128),
            block_size=384,
            vllm_config=SimpleNamespace(enabled=True),
            kv_cache_manager=Mock(),
        )
        request = SimpleNamespace(num_tokens=4222, num_computed_tokens=4225)
        self.assertEqual(update(scheduler, request, [1, 2, 3, 4]), ([1, 2, 3, 4], False))
        scheduler.kv_cache_manager.cache_blocks.assert_called_once_with(request, 4225)
        scheduler.kv_cache_manager.reset_mock()
        update(scheduler, request, [5])
        request.num_tokens = 4222
        update(scheduler, request, [1, 2, 3, 4], is_stale=True)
        scheduler.kv_cache_manager.cache_blocks.assert_not_called()


if __name__ == "__main__":
    unittest.main()
