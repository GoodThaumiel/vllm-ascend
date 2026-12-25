# SPDX-License-Identifier: Apache-2.0
"""Exercise private plugin upgrades without importing any NPU modules."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import refresh


class TestRefresh(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.link = root / "build/q4a2/site"
        self.old = self.link.parent / "wheels.test/site"
        self.pkg = self.old / "vllm_ascend"
        self.pkg.mkdir(parents=True)
        self.link.symlink_to(self.old)
        for name in ("_build_info.py", "vllm_ascend_C.so"):
            (self.pkg / name).write_bytes(b"binary")
        ext = self.link.parent / "textgr.test"
        ext.mkdir()
        (ext / "bridge.so").touch()
        self.bridge = Path("vllm_ascend/models/qwen4_exp/_textgr")
        (self.old / self.bridge).parent.mkdir(parents=True)
        (self.old / self.bridge).symlink_to(ext)
        for name in refresh.PREVIOUS:
            (self.pkg / name).parent.mkdir(parents=True, exist_ok=True)
            (self.pkg / name).write_bytes(b"previous")
        for mock in (
            patch.object(refresh, "ROOT", root),
            patch.dict(refresh.PREVIOUS, dict.fromkeys(refresh.PREVIOUS, hashlib.sha256(b"previous").hexdigest())),
        ):
            mock.start()
            self.addCleanup(mock.stop)
        for name in refresh.PREVIOUS:
            path = root / "vllm_ascend" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"new")

    def test_upgrade_and_repeat(self):
        with self.assertRaisesRegex(RuntimeError, "refresh"):
            refresh.verify(self.old)
        refresh.refresh()
        current = self.link.resolve()
        refresh.verify(current)
        self.assertEqual((current.parent / "previous").resolve(), self.old)
        self.assertEqual((current / self.bridge).resolve(), (self.old / self.bridge).resolve())
        self.assertEqual((current / "vllm_ascend/vllm_ascend_C.so").read_bytes(), b"binary")
        self.assertEqual((self.pkg / "ascend_config.py").read_bytes(), b"previous")
        refresh.refresh()
        self.assertEqual(current, self.link.resolve())

    def test_mid_bridge_upgrade(self):
        previous = b"mid v1"
        for name in refresh.MID_V1:
            (self.pkg / name).write_bytes(previous)
        with patch.dict(refresh.MID_V1, dict.fromkeys(refresh.MID_V1, hashlib.sha256(previous).hexdigest())):
            refresh.refresh()
        refresh.verify(self.link.resolve())
        self.assertEqual((self.link / self.bridge).resolve(), (self.old / self.bridge).resolve())

    def test_no_overwrite_on_local_edit(self):
        (self.pkg / "ascend_config.py").write_bytes(b"custom")
        with self.assertRaisesRegex(RuntimeError, "Local or incompatible"):
            refresh.refresh()
        self.assertEqual(self.link.resolve(), self.old)

    def test_no_switch_on_failure(self):
        error = RuntimeError("injected")
        with patch.object(refresh, "verify", side_effect=error), self.assertRaisesRegex(RuntimeError, "injected"):
            refresh.refresh()
        self.assertEqual(self.link.resolve(), self.old)
        self.assertFalse(list(self.link.parent.glob("python.*")))
