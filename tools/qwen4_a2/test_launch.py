# SPDX-License-Identifier: Apache-2.0
"""CPU-only coverage for launch options and the complete tiling envelope."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import launch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("plan", ROOT / "vllm_ascend/models/qwen4_exp/textgr_plan.py")
tile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tile)


class TestLaunch(unittest.TestCase):
    def cmd(self, mode, *kernel, tp=4):
        return launch.command(SimpleNamespace(tp=tp, mode=mode, model="/model", port=18791, kernel=kernel))

    def test_launch(self):
        for mode in ("native", "pc", "scheduled", "full"):
            cmd = self.cmd(mode)
            self.assertEqual(cmd[:3], ["vllm", "serve", "/model"])
            for flag, expected in (
                ("--tensor-parallel-size", "4"),
                ("--max-num-batched-tokens", "16384"),
                ("--dtype", "bfloat16"),
            ):
                self.assertEqual(cmd[cmd.index(flag) + 1], expected)
            self.assertEqual(json.loads(cmd[cmd.index("--speculative-config") + 1])["num_speculative_tokens"], 3)
            self.assertEqual("--block-size" in cmd, mode != "native")
            if mode != "native":
                self.assertEqual(cmd[cmd.index("--block-size") + 1], "896")
            self.assertEqual("--scheduler-cls" in cmd, mode in ("scheduled", "full"))
            self.assertEqual("--additional-config" in cmd, mode == "full")

    def test_tp8(self):
        for mode in ("native", "pc", "scheduled", "full"):
            cmd = self.cmd(mode, tp=8)
            self.assertEqual(cmd[cmd.index("--tensor-parallel-size") + 1], "8")
            cmd[cmd.index("--tensor-parallel-size") + 1] = "4"
            self.assertEqual(cmd, self.cmd(mode))

    def test_check_propagates_tp(self):
        for flags, tp in [([], 4), (["--tp", "4"], 4), (["--tp", "8"], 8)]:
            args = ["launch.py", "check", *flags, "--kernel", "gmm_nz"]
            probe = Mock()
            with (
                patch.object(sys, "argv", args),
                patch.dict(sys.modules, {"probe": probe}),
                patch.object(launch, "check_install") as check_install,
            ):
                launch.main()
            check_install.assert_called_once_with(tp, False)
            probe.check.assert_called_once_with(["gmm_nz"], tp)

    def test_kernel_selection(self):
        cmd = self.cmd("full")
        self.assertEqual(
            json.loads(cmd[cmd.index("--additional-config") + 1])["tp_kernel_overrides"], list(launch.KERNELS)
        )
        for kernel in launch.KERNELS:
            self.assertEqual(json.loads(self.cmd("scheduled", kernel)[-1]), {"tp_kernel_overrides": [kernel]})
        with self.assertRaises(ValueError):
            self.cmd("pc", "gmm_nz")

    def test_plan(self):
        for cores in range(1, 21):
            for rows in range(16386):
                step = tile.plan(rows, cores)
                if 1 <= rows <= 128:
                    self.assertEqual(step, 128)
                elif 1024 <= rows <= 16384:
                    self.assertTrue(56 <= step <= 112 and step % 8 == 0)
                    self.assertLessEqual((rows + step - 1) // step, cores * ((rows + 112 * cores - 1) // (112 * cores)))
                else:
                    self.assertIsNone(step)
        self.assertIsNone(tile.plan(128, 0))
        self.assertIsNone(tile.plan(1024, 21))

    def test_mid_plan(self):
        for limit in (768, 1536, 0, 8192):
            for cores in (0, 1, 16, 19, 20, 21):
                for rows in range(16400):
                    current = tile.plan(rows, cores, mid_limit=limit)
                    if cores == 20 and limit in (768, 1536) and 129 <= rows <= limit:
                        self.assertEqual(current, 256)
                    else:
                        self.assertEqual(current, tile.plan(rows, cores))

    def test_source_contract(self):
        for rows in range(1024, 16385):
            quantum = 160 * ((rows + 2239) // 2240)
            self.assertEqual(tile.plan(rows, 20), 8 * ((rows + quantum - 1) // quantum))


if __name__ == "__main__":
    unittest.main()
