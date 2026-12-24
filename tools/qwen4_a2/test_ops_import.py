# SPDX-License-Identifier: Apache-2.0
"""Load the actual ops initializer with unrelated NPU registrations stubbed."""

import builtins
import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

OPS_INIT = Path(__file__).resolve().parents[2] / "vllm_ascend/ops/__init__.py"
ROTARY = "vllm.model_executor.layers.rotary_embedding"
VIT = ROTARY + ".mrope_vit_setup"
OVERRIDE = "vllm_ascend.ops.mrope_vit_setup"


class TestOpsImport(unittest.TestCase):
    def load(self, symbols=None, triton=True):
        imports = []
        original = builtins.__import__
        rotary = ModuleType(ROTARY)
        rotary.__path__ = []
        modules = {ROTARY: rotary, "vllm.triton_utils": MagicMock(HAS_TRITON=triton), "torch": ModuleType("torch")}
        if symbols is not None:
            modules[VIT] = ModuleType(VIT)
            vars(modules[VIT]).update(symbols)

        def track(name, *args, **kwargs):
            if name.startswith("vllm_ascend.ops."):
                imports.append(name)
                return MagicMock()
            return original(name, *args, **kwargs)

        with patch.dict(sys.modules, modules), patch.object(builtins, "__import__", track):
            if symbols is None:
                sys.modules.pop(VIT, None)
            runpy.run_path(str(OPS_INIT))
        return imports

    def test_missing_module_keeps_other_triton_registrations(self):
        imports = self.load()
        self.assertNotIn(OVERRIDE, imports)
        self.assertIn("vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_mrope", imports)

    def test_incomplete_api(self):
        for symbols in ({}, {"VitMropeSetup": object}, {"_vit_mrope_setup_kernel": object}):
            self.assertNotIn(OVERRIDE, self.load(symbols))

    def test_supported_api(self):
        self.assertIn(OVERRIDE, self.load({"VitMropeSetup": object, "_vit_mrope_setup_kernel": object}))

    def test_unrelated_dependency_error_propagates(self):
        failure = ModuleNotFoundError("missing nested dependency", name="nested")
        with patch("importlib.import_module", side_effect=failure), self.assertRaises(ModuleNotFoundError) as exc:
            self.load()
        self.assertIs(exc.exception, failure)

    def test_no_triton(self):
        with patch("importlib.import_module", side_effect=AssertionError("unexpected import")):
            self.assertNotIn(OVERRIDE, self.load(triton=False))


if __name__ == "__main__":
    unittest.main()
