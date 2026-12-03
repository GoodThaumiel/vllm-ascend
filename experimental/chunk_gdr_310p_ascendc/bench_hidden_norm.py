# SPDX-License-Identifier: Apache-2.0
"""A/B test FP16 hidden-size RMSNorm and Gemma residual paths on Ascend310P3."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from experimental.chunk_gdr_310p_ascendc.bench_q_norm import errors

WIDTH = 2048
EPS = 1e-6


def measure(call, warmup, repeats):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    start = torch.npu.Event(enable_timing=True)
    stop = torch.npu.Event(enable_timing=True)
    samples = []
    for _ in range(repeats):
        start.record()
        call()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return {
        "p50_ms": median(samples),
        "p90_ms": sorted(samples)[(9 * len(samples) - 1) // 10],
        "samples_ms": samples,
    }


def make_inputs(rows, device, seed):
    rng = torch.Generator().manual_seed(seed)
    x = (torch.randn(rows, WIDTH, generator=rng) * 0.25).half()
    residual = (torch.randn(rows, WIDTH, generator=rng) * 0.27).half()
    weight = (torch.randn(WIDTH, generator=rng) * 0.125).half()
    x[0].zero_()
    residual[0].zero_()
    if rows > 2:
        x[1] *= 0.0001
        residual[1] *= 0.0001
        x[-1] *= 32
    return x.to(device), residual.to(device), 1.0 + weight.to(device)


def compare(expected, actual):
    return {name: errors(ref, test) for (name, ref), test in zip(expected.items(), actual, strict=True)}


def assert_bitwise_equal(expected, actual):
    for reference, candidate in zip(expected, actual, strict=True):
        bits = torch.int16 if reference.dtype == torch.float16 else torch.int32
        for a, b in zip(reference.split(2048), candidate.split(2048), strict=True):
            torch.testing.assert_close(a.cpu().view(bits), b.cpu().view(bits), atol=0, rtol=0)


def measure_pair(paths, args):
    if args.repeats == 0:
        return []
    order = list(paths)
    return [
        {name: measure(paths[name], args.warmup, args.repeats) for name in order},
        {name: measure(paths[name], args.warmup, args.repeats) for name in reversed(order)},
    ]


def run_case(rows, device, args):
    x, residual, gamma = make_inputs(rows, device, args.seed)

    def native():
        return torch_npu.npu_rms_norm(x, gamma, EPS)

    def separate():
        summed = x + residual
        y, inv = torch_npu.npu_rms_norm(summed, gamma, EPS)
        return y, inv, summed

    def fused():
        return torch_npu.npu_add_rms_norm(x, residual, gamma, EPS)

    y, inv = native()
    norm_checks = {"output": y, "inverse": inv}
    norm_paths = {"native": native}
    norm_accuracy = {}
    if args.library:

        def tile8():
            return torch.ops.prefill_310p_hidden_norm.forward(x, gamma, EPS, 8, args.fold)

        def tile16():
            return torch.ops.prefill_310p_hidden_norm.forward(x, gamma, EPS, 16, args.fold)

        for name, path in (("tile8", tile8), ("tile16", tile16)):
            metrics = compare(norm_checks, path())
            norm_accuracy[name] = metrics
            if all(value["finite"] and value["relative_l2"] <= 0.01 for value in metrics.values()):
                norm_paths[name] = path
        if args.prefetch:

            def tile8_prefetch():
                return torch.ops.prefill_310p_hidden_norm.forward(x, gamma, EPS, 8, args.fold, True)

            candidate = tile8_prefetch()
            assert_bitwise_equal(tile8(), candidate)
            norm_accuracy["tile8_prefetch"] = compare(norm_checks, candidate)
            norm_paths["tile8_prefetch"] = tile8_prefetch
            del candidate
    del y, inv, norm_checks
    y, inv, summed = separate()
    residual_checks = {"output": y, "inverse": inv, "residual": summed}
    residual_accuracy = {"native_fused": compare(residual_checks, fused())}
    residual_paths = {"separate": separate, "fused": fused}
    if args.library and hasattr(torch.ops.prefill_310p_hidden_norm, "with_residual"):

        def round_first():
            return torch.ops.prefill_310p_hidden_norm.with_residual(x, residual, gamma, EPS, args.fold)

        metrics = compare(residual_checks, round_first())
        residual_accuracy["round_first"] = metrics
        if all(value["finite"] and value["relative_l2"] <= 0.01 for value in metrics.values()):
            residual_paths["round_first"] = round_first
        if args.prefetch:

            def round_first_prefetch():
                return torch.ops.prefill_310p_hidden_norm.with_residual(x, residual, gamma, EPS, args.fold, True)

            candidate = round_first_prefetch()
            assert_bitwise_equal(round_first(), candidate)
            residual_accuracy["round_first_prefetch"] = compare(residual_checks, candidate)
            residual_paths["round_first_prefetch"] = round_first_prefetch
            del candidate
    del y, inv, summed, residual_checks
    return {
        "rows": rows,
        "width": WIDTH,
        "norm_accuracy": norm_accuracy,
        "norm_timings": measure_pair(norm_paths, args),
        "residual_accuracy": residual_accuracy,
        "residual_timings": measure_pair(residual_paths, args),
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--fold", action="store_true", help="Match the native wide-row FP32 reduction order")
    parser.add_argument("--prefetch", action="store_true", help="Compare tile 8 with input lookahead")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(128, 6144, 8191, 8192))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if min(args.rows) < 1 or args.repeats < 0 or args.warmup < 0:
        parser.error("rows must be positive and repeat counts nonnegative")
    if args.prefetch and args.library is None:
        parser.error("--prefetch requires --library")
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    if args.library is not None:
        torch.ops.load_library(str(args.library.resolve(strict=True)))
    with args.output.open("w", buffering=1) as out:
        print(
            json.dumps(
                {
                    "device": torch.npu.get_device_name(device),
                    "torch": torch.__version__,
                    "torch_npu": torch_npu.__version__,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                    "seed": args.seed,
                    "fold": args.fold,
                    "prefetch": args.prefetch,
                }
            ),
            file=out,
        )
        for rows in args.rows:
            result = run_case(rows, device, args)
            print(json.dumps(result), file=out)
            counts = {name: entry["output"].get("changed") for name, entry in result["norm_accuracy"].items()}
            counts.update(
                {
                    name: result["residual_accuracy"][name]["output"].get("changed")
                    for name in result["residual_accuracy"]
                }
            )
            print(rows, counts, flush=True)


if __name__ == "__main__":
    main()
