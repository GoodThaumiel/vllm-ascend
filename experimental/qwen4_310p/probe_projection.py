# SPDX-License-Identifier: Apache-2.0
"""Fixed-input FP16 NZ projections and normalized residual parity on 310P."""

import argparse
import statistics
import time
from pathlib import Path

import torch
import torch_npu


def timing(fn):
    fn()
    samples = []
    for _ in range(7):
        torch.npu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(5):
            fn()
        torch.npu.synchronize()
        samples.append(round((time.perf_counter_ns() - start) / 5e6, 4))
    return statistics.median(samples)


def check(a, b):
    diff = a.float() - b.float()
    return float(diff.abs().max()), float(diff.norm() / a.float().norm().clamp_min(1.0e-8))


@torch.inference_mode()
def main(sweep=False):
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(42)
    torch.ops.load_library(str(Path(__file__).resolve().parent / "build/libqwen4_310p_torch.so"))
    ops = torch.ops.qwen4_310p

    def rand(n, m):
        return torch.randn(n, m, device="npu", dtype=torch.half)

    d, u = (torch_npu.npu_format_cast(t * 0.01, 29) for t in (rand(272, 8192), rand(8192, 256)))

    def case(n, p):
        x = rand(n, 8192)
        block = rand(n, 2048)
        inj = rand(n, 272)[:, 256:260]
        gamma = rand(1, 8192) * 0.1

        def run(rows):
            y, h = ops.combine_norm(x, block, inj, gamma, 1.0e-6, rows)
            proj = torch.nn.functional.linear(h, d)
            low = ops.hc_silu(proj)
            g = torch.nn.functional.linear(low, u)
            out = ops.gate_mix(h[:n], g[:n], 2048)
            return y, h[:n], proj[:n], g[:n], out

        before = run(n)
        after = run(p)
        errors = [check(a, b) for a, b in zip(before, after)]
        print("PARITY", n, p, errors, flush=True)
        assert all(mx <= 0.002 and rel <= 0.002 for mx, rel in errors)
        del before, after
        print("PROJECTION", n, p, timing(lambda: run(n)), timing(lambda: run(p)), flush=True)

    if sweep:
        for n in range(3601, 3713):
            case(n, 3648 if n <= 3648 else 3776)
        return

    for n, p in (
        (64, 64),
        (3600, 3648),
        (3649, 3776),
        (3650, 3776),
        (3663, 3776),
        (3664, 3776),
        (3680, 3776),
        (3696, 3776),
        (3712, 3776),
        (3800, 3840),
        (3968, 4096),
    ):
        case(n, p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", action="store_true")
    main(parser.parse_args().sweep)
