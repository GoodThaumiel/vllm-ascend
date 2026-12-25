# SPDX-License-Identifier: Apache-2.0
"""CPU checks for admission, fallback, scheduler shape selection and opt-in launch."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import launch

HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class MetadataTest(unittest.TestCase):
    def setUp(self):
        torch = NS(int32="i32", int64="i64")
        with patch.dict(sys.modules, {"torch": torch}):
            self.fast = module("qsa_fast")
            with patch.dict(sys.modules, {"qsa_fast": self.fast}):
                self.worker = module("qsa_worker")

        def vec(n, dtype="i32"):
            return NS(ndim=1, shape=(n,), numel=lambda: n, dtype=dtype, is_contiguous=lambda: True)

        def host(data):
            obj = Mock()
            obj.device.type = "cpu"
            obj.numel.return_value = len(data)
            obj.tolist.return_value = data
            obj.__getitem__ = Mock(return_value=obj)
            return obj

        self.meta = NS(
            num_reqs=8,
            num_actual_tokens=32,
            max_query_len=4,
            query_start_loc=vec(9),
            seq_lens=vec(8),
            query_start_loc_cpu=host(list(range(0, 33, 4))),
            is_prefilling=host([False] * 8),
            block_table_tensor=NS(shape=(8, 18), ndim=2, stride=lambda i: (20, 1)[i], dtype="i32"),
            slot_mapping=vec(32, "i64"),
        )
        self.work = NS(shape=(14, 2))

    def test_fast_path(self):
        self.assertTrue(self.fast.eligible(self.meta, 32, 4, 0, self.work))
        self.assertTrue(self.fast.eligible(self.meta, 8, 1, 8, None))
        self.meta.slot_mapping.dtype = "i32"
        self.assertTrue(self.fast.eligible(self.meta, 32, 4, 0, self.work))
        self.meta.slot_mapping.dtype = "f32"
        self.assertFalse(self.fast.eligible(self.meta, 32, 4, 0, self.work))

    def test_declines_incompatible_batches(self):
        for k, v in [
            ("num_reqs", 0),
            ("num_actual_tokens", 31),
            ("max_query_len", 3),
            ("pcp_context", object()),
            ("_token_to_req_indices_cache", object()),
            ("is_prefilling", None),
        ]:
            self.assertFalse(self.fast.eligible(NS(**dict(vars(self.meta), **{k: v})), 32, 4, 0, self.work))
        self.meta.is_prefilling.tolist.return_value = [False] * 7 + [True]
        self.assertFalse(self.fast.eligible(self.meta, 32, 4, 0, self.work))
        self.meta.is_prefilling.tolist.return_value = [False] * 8
        self.meta.query_start_loc_cpu.tolist.return_value = [0, 0, 8, 12, 16, 20, 24, 28, 32]
        self.assertFalse(self.fast.eligible(self.meta, 32, 4, 0, self.work))

    def test_unsupported_layout(self):
        for ratio, ring, work in [(2, 0, self.work), (1, 0, None), (4, 0, NS(shape=(15, 2))), (4, 8, None)]:
            self.assertFalse(self.fast.eligible(self.meta, 32, ratio, ring, work))
        self.meta.block_table_tensor.stride = lambda i: 2
        self.assertFalse(self.fast.eligible(self.meta, 32, 4, 0, self.work))

    def test_selection_and_worker(self):
        row = dict(n=8, pre=0, m=32, pad=32, verify=24, shape=[(False, 4)] * 8)
        self.assertEqual(self.worker.select([row, dict(row, pad=48), dict(row, pre=1), dict(row, verify=23)], 8), [0])
        args = NS(mode="full", tp=4, model="/model", port=8000, kernel=[])
        self.assertNotIn("--worker-cls", launch.command(args))
        args.qsa_decode = True
        self.assertIn("qsa_serve.QsaWorker", launch.command(args))
        args.mode = "native"
        with self.assertRaises(ValueError):
            launch.command(args)

    def test_mixed_batch_preserves_original_call(self):
        self.meta.is_prefilling.tolist.return_value = [True] + [False] * 7
        self.fast.torch.ops = Mock()
        ref = Mock()
        with patch.object(self.fast, "LIBRARY", Mock()):
            route = self.fast.DecodeMetadata(ref)
        args = self.meta, None, None, None, NS(numel=lambda: 8192)
        kwargs = dict(
            storage_block_size=32,
            compress_ratio=4,
            circular_buffer_size=0,
            k_work_metadata_buffer=self.work,
            request_capacity=32,
        )
        self.assertIs(route(*args, **kwargs), ref.return_value)
        ref.assert_called_once_with(*args, **kwargs)
        self.assertEqual(route.stats, {"fallback": 1})
        route.build.assert_not_called()

    def test_worker_restores_torch_after_trial(self):
        ref = Mock()
        qi = NS(_build_qsa_metadata_torch=ref, build_qsa_metadata=ref)
        fake = NS(qsa_indexer=qi)
        self.fast.torch.ops = Mock()
        worker = self.worker.QsaTiming()
        worker.rank = 3
        with (
            patch.dict(sys.modules, {"vllm.models.qwen4_exp.common": fake}),
            patch.object(self.fast, "LIBRARY", Mock()),
        ):
            self.assertEqual(worker.qsa_mode("check"), (3, {}))
            self.assertTrue(qi.build_qsa_metadata.verify)
            qi.build_qsa_metadata.stats["ring"] += 1
            self.assertEqual(worker.qsa_mode("torch"), (3, {"ring": 1}))
            self.assertIs(qi.build_qsa_metadata, ref)
            qi.build_qsa_metadata = object()
            with self.assertRaises(RuntimeError):
                worker.qsa_mode("fused")
