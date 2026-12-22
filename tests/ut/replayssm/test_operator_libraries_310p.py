# SPDX-License-Identifier: Apache-2.0
"""310P service library resolution without a toolkit or NPU."""

import re
import unittest
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[3]
DFLASH = "libdflash_310p_torch.so"


class OperatorLibraryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        module = run_path(str(ROOT / "vllm_ascend/_310p/operator_libraries.py"))
        self.load = module["load_operator_library"]
        self.resolve = module["resolve_operator_library"]
        self.local = self.root / "experimental"
        self.bundle = self.root / "_operator_libs"
        self.load.__globals__.update(EXPERIMENTAL=self.local, BUNDLE=self.bundle)

    def create(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    def test_local_then_legacy_build_then_image_per_binding(self):
        script = (ROOT / "scripts/build_310p_dflash_ops.sh").read_text()
        projects = re.findall(r"^\s*stage_library (\w+) (\w+\.so) ", script, re.MULTILINE)
        self.assertIn(("dflash_310p_ascendc", DFLASH), projects)
        projects.extend(
            [
                ("qwen4_310p", "libqwen4_310p_torch.so"),
                ("replayssm_sd_310p_ascendc", "libreplayssm_sd_310p_torch.so"),
            ]
        )
        for project, name in projects:
            with self.subTest(name=name):
                self.create(self.local / project / "build.bak" / name)
                self.assertIsNone(self.resolve(name))
                packaged = self.create(self.bundle / name)
                self.assertEqual(self.resolve(name), packaged)
                legacy = self.create(self.local / project / "build-c921" / name)
                self.assertEqual(self.resolve(name), legacy)
                local = self.create(self.local / project / "build" / name)
                self.assertEqual(self.resolve(name), local)
                local.unlink()
                legacy.unlink()
                self.assertEqual(self.resolve(name), packaged)

    def test_dflash_local_mask_writer_and_bundled_wy(self):
        self.create(self.bundle / DFLASH)
        local = self.create(self.local / "dflash_310p_ascendc/build" / DFLASH)
        wy = self.create(self.bundle / "libreplayssm_310p_compute_wy.so")
        ops = SimpleNamespace(dflash_310p=SimpleNamespace(), replayssm_310p_compute_wy=SimpleNamespace())

        def register(path):
            if path == str(local):
                ops.dflash_310p.prepare_ = ops.dflash_310p.mask_copy_ = Mock()
            elif path == str(wy):
                ops.replayssm_310p_compute_wy.prepare = Mock()

        ops.load_library = Mock(side_effect=register)
        with patch.object(torch, "ops", ops):
            for _ in range(2):
                self.assertEqual(self.load(DFLASH, "dflash_310p", "prepare_", "mask_copy_"), local)
            self.assertEqual(self.load(wy.name, "replayssm_310p_compute_wy", "prepare"), wy)
            self.assertEqual(ops.load_library.call_count, 2)

    def test_invalid_local_build_never_retries_bundled_registration(self):
        self.create(self.bundle / DFLASH)
        local = self.create(self.local / "dflash_310p_ascendc/build" / DFLASH)
        loader = Mock(side_effect=OSError("missing kernel"))
        with patch.object(torch, "ops", SimpleNamespace(load_library=loader, dflash_310p=SimpleNamespace())):
            with self.assertRaisesRegex(OSError, "experimental/.*missing kernel"):
                self.load(DFLASH, "dflash_310p", "prepare_")
            loader.assert_called_once_with(str(local))
            loader.reset_mock(side_effect=True)
            with self.assertRaisesRegex(RuntimeError, "experimental/.*did not register"):
                self.load(DFLASH, "dflash_310p", "prepare_")
            loader.assert_called_once_with(str(local))

    def test_runtime_audit_requires_kernel_from_same_build(self):
        digest = run_path(str(ROOT / "scripts/replayssm/check_mnbt8192_runtime.py"))["bundle_digest"]
        binding = self.create(self.local / "dflash_310p_ascendc/build" / DFLASH)
        kernel = "libdflash_310p_kernel.so"
        stale = self.create(self.bundle / "lib" / kernel)
        with self.assertRaisesRegex(RuntimeError, "Expected exactly one mapped"):
            digest(binding, self.resolve(DFLASH), kernel, {binding, stale})
        for directory in (binding.parent, binding.parent / "lib"):
            paired = self.create(directory / kernel)
            self.assertTrue(digest(binding, self.resolve(DFLASH), kernel, {binding, paired}))
