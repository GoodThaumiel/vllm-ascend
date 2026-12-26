# SPDX-License-Identifier: Apache-2.0
"""Test LI-v2 dispatch boundaries on CPU."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as N
from unittest.mock import patch

import launch

spec = importlib.util.spec_from_file_location("qsa_pack_impl", Path(__file__).with_name("qsa_pack_impl.py"))
impl = importlib.util.module_from_spec(spec)
with patch.dict(
    sys.modules, {"torch": N(int32="i", int64="l", bfloat16="b"), "torch_npu": N(get_npu_format=lambda x: x.fmt)}
):
    spec.loader.exec_module(impl)
PrefillPack = impl.PrefillPack


class TestLaunch(unittest.TestCase):
    def test_workers(self):
        for tp in (4, 8):
            for decode, wide, target in (
                (False, False, "PackWorker"),
                (True, False, "PackDecodeWorker"),
                (False, True, "PackWideWorker"),
            ):
                a = N(
                    mode="full",
                    kernel=[],
                    tp=tp,
                    model="/model",
                    port=18791,
                    legacy_full=True,
                    qsa_pack=True,
                    qsa_decode=decode,
                    qsa_wide=wide,
                )
                cmd = launch.command(a)
                self.assertEqual(cmd.count("--worker-cls"), 1)
                self.assertEqual(cmd[cmd.index("--worker-cls") + 1], "qsa_serve." + target)
                a.mode = "scheduled"
                with self.assertRaises(ValueError):
                    launch.command(a)


class T:
    def __init__(self, dtype, shape, stride=()):
        self.dtype, self.shape, self.strides = dtype, shape, stride
        self.ndim = len(shape)
        self.device = N(type="npu", index=0)
        self.ok = True
        self.fmt = 2

    def is_contiguous(self):
        return self.ok

    def numel(self):
        return self.shape[0]

    def stride(self, i=None):
        return self.strides if i is None else self.strides[i]


def example(m):
    return [
        T("i", (m, 512)),
        T("l", (m,)),
        T("i", (4,)),
        T("i", (m,)),
        4,
        2048,
        T("i", (m, 515)),
        T("b", (m, 256), (512, 1)),
        T("b", (m, 256), (512, 1)),
        T("b", (127, 128, 1, 256), (65536, 256, 256, 1)),
        T("b", (127, 128, 1, 256), (65536, 256, 256, 1)),
        T("l", (m,)),
        None,
    ]


class Tests(unittest.TestCase):
    def setUp(self):
        self.selector = object.__new__(PrefillPack)

    def test_sizes(self):
        for n in (0, 1, 4, 32, 64, 256, 895, 896, 897, 16000, 16384, 16385):
            self.assertEqual(self.selector.reason(*example(n)), None if 896 <= n <= 16384 else "size")

    def test_i32(self):
        args = example(16128)
        args[11].dtype = "i"
        self.assertIsNone(self.selector.reason(*args))

    def test_layout(self):
        for i, k, v, reason in [
            (0, "dtype", "l", "index_dtype"),
            (6, "shape", (896, 2048), "columns"),
            (8, "strides", (512, 2), "kv"),
            (9, "strides", (65536, 512, 256, 1), "cache_stride"),
            (11, "shape", (897,), "rows"),
            (11, "dtype", "float", "slot_dtype"),
            (9, "fmt", 29, "format"),
            (3, "ok", False, "layout"),
            (10, "dtype", "fp16", "kv_dtype"),
            (3, "device", N(type="npu", index=1), "device"),
        ]:
            args = example(896)
            setattr(args[i], k, v)
            self.assertEqual(self.selector.reason(*args), reason)

    def test_unfused(self):
        for i, v in [(12, "pcp"), (9, None), (6, None), (8, None)]:
            args = example(896)
            args[i] = v
            self.assertEqual(self.selector.reason(*args), "unfused")


if __name__ == "__main__":
    unittest.main()
