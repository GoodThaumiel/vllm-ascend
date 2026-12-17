# SPDX-License-Identifier: Apache-2.0
"""310P3 HC device timings, independent CPU FP32 references, synthetic tensors."""

import argparse
import json
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def event_us(fn):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(7):
        start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(10):
            fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 100)
    return statistics.median(samples)


def report(name, fn, expected, n, size):
    outputs = fn()
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    errors = []
    for ref, actual in zip(expected, outputs, strict=True):
        result = actual.cpu().float()
        target = ref.half().float()
        error = result - target
        rel = float(error.norm() / target.norm().clamp_min(1e-9))
        errors.append(dict(l2=rel, max_abs=float(error.abs().max())))
        torch.testing.assert_close(result, target, rtol=0.004, atol=0.002)
        assert rel < 0.002
    us = event_us(fn)
    print(json.dumps(dict(name=name, rows=n, us=us, logical_GBs=size / (us * 1000), errors=errors)), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("--torch-baseline", action="store_true")
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 8, 33, 128, 512])
    args = parser.parse_args()
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(420)
    for n in args.rows:
        measure_rows(n, args.torch_baseline)


def measure_rows(n, torch_baseline):
    taps = torch.randn(4, 8192).half() * 0.05
    inputs = torch.randn(n + 9, 8192).half()
    conv = sum(inputs[3 * j : 3 * j + n].float() * taps[j].float() for j in range(4))
    u, w = inputs.npu(), taps.npu()
    report(
        "ple_conv",
        lambda: torch.ops.qwen4_310p.ple_conv(u, w),
        [torch.nn.functional.silu(conv)],
        n,
        (2 * n + 13) * 16384,
    )
    if n <= 128:
        windows = torch.randn(n, 10, 8192).half()
        y = sum(windows[:, 3 * j].float() * taps[j].float() for j in range(4))
        flat = windows.flatten(0, 1).npu()
        report(
            "ple_decode",
            lambda: torch.ops.qwen4_310p.ple_conv(flat, w, True),
            [torch.nn.functional.silu(y)],
            n,
            (5 * n + 4) * 16384,
        )
    x, gate = [torch.randn(n, 8192).half() for _ in range(2)]
    ref = (x.float() * gate.float().sigmoid()).view(n, 4, 2048).mean(1)
    a, b = x.npu(), gate.npu()
    size = n * 2 * (8192 * 2 + 2048)

    def baseline():
        return (a.float() * b.float().sigmoid()).view(n, 4, 2048).mean(1).half()

    if torch_baseline:
        report("torch_gate", baseline, [ref], n, size)
    for width in (256, 512, 2048):
        report(f"gate_{width}", lambda w=width: torch.ops.qwen4_310p.gate_mix(a, b, w), [ref], n, size)
    block = torch.randn(n, 2048).half()
    projection = torch.randn(n, 272).half()
    inject = projection[:, 256:260].float()
    weight = (torch.randn(8192) * 0.1).half()
    combined = x.view(n, 4, 2048).float() + block.float()[:, None] * (2 * (inject / 4).sigmoid())[..., None]
    rounded = combined.half().float()
    normalized = rounded * torch.rsqrt(rounded.square().mean(-1, keepdim=True) + 1e-6)
    expected = [rounded.flatten(1), normalized.flatten(1) * (1 + weight.float())]
    block_npu = block.npu()
    projected = projection.npu()
    injection_npu = projected[:, 256:260]
    silu_ref = [torch.nn.functional.silu(projection[:, :256].float() * 0.25)]
    report("hc_silu", lambda: torch.ops.qwen4_310p.hc_silu(projected), silu_ref, n, n * 1024)
    report(
        "eager_silu",
        lambda: torch.nn.functional.silu(projected[:, :256].contiguous().float() * 0.25).half(),
        silu_ref,
        n,
        n * 1024,
    )
    gamma_npu = weight.npu()

    def combine():
        return torch.ops.qwen4_310p.combine_norm(a, block_npu, injection_npu, gamma_npu, 1e-6)

    report("combine_norm", combine, expected, n, n * (3 * 8192 + 2048 + 16) * 2 + 16384)
    dst = torch.empty_like(a)
    print(json.dumps(dict(name="copy", rows=n, us=event_us(lambda: dst.copy_(a)))), flush=True)


if __name__ == "__main__":
    main()
