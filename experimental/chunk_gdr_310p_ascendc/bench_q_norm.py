# SPDX-License-Identifier: Apache-2.0
"""Compare the 310P3 FP16 Q RMSNorm probe with native RMSNorm."""

import argparse
import json
import math
import statistics
from pathlib import Path

import torch
import torch_npu


def measure(fn, iterations):
    for _ in range(5):
        fn()
    torch.npu.synchronize()
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(iterations):
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return {"p50_ms": statistics.median(samples), "p90_ms": sorted(samples)[math.ceil(0.9 * iterations) - 1]}


def errors(reference, actual):
    changed = 0
    peak = 0.0
    sum_sq = 0.0
    ref_sq = 0.0
    for expected, candidate in zip(reference.split(2048), actual.split(2048), strict=True):
        expected, candidate = expected.cpu(), candidate.cpu()
        changed += (expected != candidate).count_nonzero().item()
        expected, candidate = expected.float(), candidate.float()
        if not (torch.isfinite(expected).all().item() and torch.isfinite(candidate).all().item()):
            return {"finite": False}
        delta = expected - candidate
        sum_sq += delta.square().sum().item()
        ref_sq += expected.square().sum().item()
        peak = max(peak, delta.abs().max().item())
    return {"finite": True, "changed": changed, "max_abs": peak,
            "relative_l2": math.sqrt(sum_sq / max(ref_sq, 1e-24))}


def run(tokens, seed, device, iterations, root):
    heads, width = 8, 256
    x = (torch.randn((tokens, heads, width), generator=torch.Generator().manual_seed(seed)) * 0.25).half()
    x[0, 0].zero_()
    if tokens > 1:
        x[1, 0] *= 0.0001
        x[-1, -1] *= 32
    x = x.to(device)
    weight = (1.0 + 0.125 * torch.randn(width, generator=torch.Generator().manual_seed(seed + 1))).half().to(device)
    flat = x.view(-1, width)
    eps = 1e-6

    def native():
        return torch_npu.npu_rms_norm(x, weight, eps)

    def candidate():
        return torch.ops.prefill_310p_q_norm.forward(flat, weight, eps, root)

    def apply_inverse(inverse):
        return torch.ops.prefill_310p_q_norm.apply_inverse(flat, inverse, weight).view_as(x)

    y, inverse = native()
    q, candidate_inverse = candidate()
    metrics = {
        "apply_native_inverse": errors(y, apply_inverse(inverse)),
        "inverse": errors(inverse.reshape(-1), candidate_inverse.reshape(-1)),
        "output": errors(y, q.view_as(x)),
    }
    status = "PASSED" if all(result.get("changed") == 0 for result in metrics.values()) else "FAILED"
    report = {"status": status, "tokens": tokens, "heads": heads, "width": width, "seed": seed, "root": root,
              "metrics": metrics}
    if not iterations or any(not metric["finite"] or metric["relative_l2"] > 0.01 for metric in metrics.values()):
        return report
    del y, q, candidate_inverse
    paths = {"native": native, "candidate": candidate}
    report["timings"] = [
        {name: measure(paths[name], iterations) for name in order}
        for order in (("native", "candidate"), ("candidate", "native"))
    ]
    report["apply_inverse"] = measure(lambda: apply_inverse(inverse), iterations)
    return report


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=[9, 1024, 4096, 6144, 8191, 8192])
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--root", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if min(args.tokens) < 1 or args.iterations < 0:
        parser.error("tokens must be positive and iterations nonnegative")
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    failed = []
    with args.output.open("w", buffering=1) as f:
        print(json.dumps({"device": torch.npu.get_device_name(device), "iterations": args.iterations,
                          "torch": torch.__version__, "torch_npu": torch_npu.__version__}), file=f)
        for tokens in args.tokens:
            result = run(tokens, args.seed, device, args.iterations, args.root)
            print(json.dumps(result), file=f)
            torch.npu.empty_cache()
            if result["status"] != "PASSED":
                failed.append(tokens)
    if failed:
        raise AssertionError(f"Q RMSNorm differs from native for token counts {failed}")


if __name__ == "__main__":
    main()
