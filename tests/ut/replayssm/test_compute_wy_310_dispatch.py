# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]


class ComputeWy310DispatchTest(unittest.TestCase):
    def setUp(self):
        bundle = run_path(str(ROOT / "vllm_ascend/_310p/operator_libraries.py"))
        self.bundle = bundle["load_operator_library"].__globals__
        with patch.dict(
            "sys.modules",
            {
                "vllm.logger": SimpleNamespace(logger=Mock()),
                "vllm_ascend._310p.operator_libraries": SimpleNamespace(**bundle),
            },
        ):
            self.api = run_path(str(ROOT / "vllm_ascend/_310p/ops/compute_wy.py"))

    def test_library_is_discovered_and_checked_without_environment_variables(self):
        load = self.api["load_compute_wy_library"]
        with TemporaryDirectory() as directory, patch.dict(
            self.bundle, BUNDLE=Path(directory), EXPERIMENTAL=Path(directory) / "experimental"
        ):
            self.assertIsNone(load())
            library = Path(directory) / "libreplayssm_310p_compute_wy.so"
            library.touch()
            loader = Mock()
            ops = SimpleNamespace(load_library=loader, replayssm_310p_compute_wy=SimpleNamespace())
            with patch.object(torch, "ops", ops):
                with self.assertRaisesRegex(RuntimeError, "did not register"):
                    load()
                ops.replayssm_310p_compute_wy.prepare = Mock()
                self.assertEqual(load(), library)
                loader.assert_called_once_with(str(library))

    def test_dispatches_production_prefill_shape_and_preserves_fallback(self):
        def tensor(shape, dtype=torch.float16):
            return SimpleNamespace(shape=shape, dtype=dtype, device=SimpleNamespace(type="npu"), contiguous=Mock())

        q = tensor((1, 8192, 8, 128))
        v = tensor((1, 8192, 16, 128))
        g = tensor((1, 8192, 16), torch.float32)
        beta = tensor((1, 8192, 16))
        dispatch = self.api["compute_wy_for_prefill"]
        op = Mock()
        ops = SimpleNamespace(replayssm_310p_compute_wy=SimpleNamespace())
        with patch.object(torch, "ops", ops):
            self.assertIsNone(dispatch(q, q, v, g, beta, 64))
            op.assert_not_called()
            ops.replayssm_310p_compute_wy.prepare = op
            self.assertIs(dispatch(q, q, v, g, beta, 64), op.return_value)
            op.assert_called_once_with(
                q.contiguous.return_value,
                q.contiguous.return_value,
                v.contiguous.return_value,
                g.contiguous.return_value,
                beta.contiguous.return_value,
                64,
            )
            op.reset_mock()
            self.assertIsNone(dispatch(q, q, v, g, beta, 32))
            self.assertIsNone(dispatch(q, q, v, g, tensor(beta.shape, torch.float32), 64))
            op.assert_not_called()

            ranges = [(0, 0, 127), (0, 127, 8190)]
            self.assertIs(dispatch(q, q, v, g, beta, 64, seq_ranges=ranges), op.return_value)
            padded = Mock()
            ops.replayssm_310p_compute_wy.prepare_padded = padded
            self.assertIs(dispatch(q, q, v, g, beta, 64, seq_ranges=ranges), padded.return_value)
            self.assertEqual(padded.call_args.args[-1], [64, 63, *([64] * 125), 63])
            padded.reset_mock()
            self.assertIs(dispatch(q, q, v, g, beta, 64, seq_ranges=[(0, 0, 8192)]), op.return_value)
            padded.assert_not_called()

    def test_chunk_rows_keep_batch_order_and_ignore_empty_sequences(self):
        rows = self.api["packed_chunk_rows"]
        self.assertEqual(rows([(1, 0, 64), (0, 0, 0), (0, 0, 129), (1, 64, 73)], 2, 64), [64, 64, 1, 64, 9])
