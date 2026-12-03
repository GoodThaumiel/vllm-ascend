# SPDX-License-Identifier: Apache-2.0
"""Compare 310P compute WY and the complete chunk GDN against Torch WY."""

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from functools import partial
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401

from vllm_ascend._310p.ops.compute_wy import load_compute_wy_library
from vllm_ascend._310p.ops.fla import chunk_gated_delta_rule as chunk
from vllm_ascend.utils import enable_custom_op

CHUNK_REL_L2_LIMIT = 0.01
WY_NAMES = ("q", "k", "w", "u", "g")


def error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    actual = actual.cpu().float()
    expected = expected.cpu().float()
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch: {tuple(actual.shape)} vs {tuple(expected.shape)}")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        return {"max_abs": None, "relative_l2": None, "worst_index": None}
    diff = actual - expected
    rel_l2 = (diff.norm() / expected.norm().clamp_min(1e-12)).item()
    peak = diff.abs().flatten().argmax()
    index = [int(coordinate) for coordinate in torch.unravel_index(peak, diff.shape)]
    return {"max_abs": diff.abs().max().item(), "relative_l2": rel_l2, "worst_index": index}


def compare(actual: torch.Tensor, expected: torch.Tensor, name: str, limit: float) -> dict:
    metrics = error_metrics(actual, expected)
    rel_l2 = metrics["relative_l2"]
    if rel_l2 is None:
        raise AssertionError(f"{name} contains nonfinite values")
    if rel_l2 > limit:
        raise AssertionError(f"{name} relative L2 {rel_l2:.6g} exceeds {limit}")
    return metrics


def phase(case: str, step: str) -> None:
    print(f"[compute WY smoke] {case}: {step}", file=sys.stderr, flush=True)


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(memoryview(tensor.contiguous().numpy()).cast("B")).hexdigest()


def run_npu_phase(case, step, call, *args, **kwargs):
    phase(case, f"submit {step}")
    result = call(*args, **kwargs)
    phase(case, f"synchronize {step}")
    torch.npu.synchronize()
    return result


def inputs(batch, tokens, heads, dim, device, seed):
    generator = torch.Generator().manual_seed(seed)
    q, k = (
        torch.nn.functional.normalize(torch.randn(batch, tokens, heads, dim, generator=generator), dim=-1)
        .half()
        .to(device)
        for _ in range(2)
    )
    v = (torch.randn(batch, tokens, 2 * heads, dim, generator=generator) * 0.1).half().to(device)
    g = (-torch.rand(batch, tokens, 2 * heads, generator=generator) * 0.2).to(device)
    beta = (0.1 + 0.8 * torch.rand(batch, tokens, 2 * heads, generator=generator)).half().to(device)
    return q, k, v, g, beta


def check_wy(
    device: torch.device,
    token_counts: list[int] | None = None,
    iterations: int = 0,
    profile_only: bool = False,
    fingerprint: bool = False,
    padded_tails: bool = False,
) -> None:
    shapes = (
        [(1, tokens, 8, 128) for tokens in token_counts]
        if token_counts
        else [(1, 128, 8, 64), (2, 128, 8, 128), (1, 2048, 8, 128)]
    )
    for batch, tokens, heads, dim in shapes:
        case = f"WY B={batch} T={tokens} D={dim}"
        phase(case, "prepare inputs")
        host = inputs(batch, tokens, heads, dim, "cpu", seed=310)
        seq_ranges = None
        if padded_tails:
            # Alternate long spans of full chunks and short final chunks.
            # Each span is a sequence in the already padded WY inputs.
            seq_ranges = []
            for b in range(batch):
                for first in range(0, tokens, 256):
                    padded_end = min(first + 256, tokens)
                    tail = (1, 16, 33, 63)[(first // 256 + b) % 4]
                    end = padded_end - 64 + tail
                    for tensor in host:
                        tensor[b, end:padded_end].zero_()
                    seq_ranges.append((b, first, end))
        run_wy = partial(chunk.compute_wy_for_prefill, *[t.to(device) for t in host], 64, seq_ranges=seq_ranges)
        torch.npu.synchronize()

        report = {"batch": batch, "tokens": tokens, "dim": dim, "padded_tails": padded_tails}
        if not profile_only:
            actual = run_npu_phase(case, "AscendC", run_wy)
            assert actual is not None
            phase(case, "copy outputs to CPU")
            actual = tuple(t.cpu() for t in actual)
            phase(case, "compute reference and compare on CPU")
            expected = chunk._compute_kernel_inputs_from_torch_wy(*host, 64)
            for i in (0, 1):
                torch.testing.assert_close(actual[i], expected[i], rtol=0, atol=0)
            torch.testing.assert_close(actual[4], expected[4], rtol=1e-5, atol=1e-5)
            report.update({name: compare(actual[i], expected[i], name, 0.01) for i, name in ((2, "w"), (3, "u"))})
            if fingerprint:
                report["output_sha256"] = {
                    name: tensor_sha256(value) for name, value in zip(WY_NAMES, actual, strict=True)
                }
        if iterations:
            for _ in range(5):
                run_wy()
            torch.npu.synchronize()
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            samples = []
            for _ in range(iterations):
                start.record()
                run_wy()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end))
            report.update(
                wy_device_p50_ms=statistics.median(samples),
                wy_device_p90_ms=sorted(samples)[math.ceil(iterations * 0.9) - 1],
                warmup=5,
                iterations=iterations,
            )
        print(json.dumps(report), flush=True)


def compute_wy_on_cpu(q, k, v, g, beta, chunk_size, *, seq_ranges=None):
    inputs_cpu = tuple(t.cpu() for t in (q, k, v, g, beta))
    result = chunk._compute_kernel_inputs_from_torch_wy(*inputs_cpu, chunk_size)
    return tuple(t.to(q.device) for t in result)


def h_nz_to_nd(h: torch.Tensor) -> torch.Tensor:
    # Inverse of the v24 binding's zN packing, with V blocks outside K rows.
    k_dim, v_dim = h.shape[-2:]
    return h.reshape(-1, v_dim // 16, k_dim // 16, 16, 16).permute(0, 2, 3, 1, 4).reshape(h.shape)


def cpu_chunk_reference(tensors, state, cu_seqlens):
    def normalize(x):
        dim = x.shape[-1]
        weight = torch.full((dim,), 1.0 / math.sqrt(dim), dtype=x.dtype).float()
        return torch.nn.functional.rms_norm(x.float(), (dim,), weight, 1e-6 / dim).to(x.dtype)

    q, k, v, g, beta = tensors
    return chunk.chunk_gated_delta_rule_pytorch(
        normalize(q),
        normalize(k),
        v,
        g,
        beta,
        initial_state=state,
        cu_seqlens=cu_seqlens,
        output_final_state=True,
    )


def run_chunk(case, prepare_wy, tensors, kwargs, *, capture_intermediates=True):
    snapshots = {}

    def prepare(*args, **kwargs):
        phase(case, "synchronize input padding")
        torch.npu.synchronize()
        result = run_npu_phase(case, "compute WY", prepare_wy, *args, **kwargs)
        if result is None:
            raise RuntimeError("compute WY did not dispatch for the smoke shape")
        if capture_intermediates:
            snapshots.update({name: value.cpu() for name, value in zip(WY_NAMES, result, strict=True)})
        return result

    select_ho_ops = chunk._select_chunk_ho_ops

    def trace_ho_ops(*args):
        fwd_h, fwd_o = select_ho_ops(*args)

        def trace_h(*args, **kwargs):
            result = run_npu_phase(case, fwd_h.__name__, fwd_h, *args, **kwargs)
            if capture_intermediates:
                h, v_new = (tensor.cpu() for tensor in result[:2])
                snapshots["h"] = h_nz_to_nd(h) if fwd_h.__name__ == "chunk_gated_delta_rule_fwd_h" else h
                snapshots["v_new"] = v_new
            return result

        return trace_h, partial(run_npu_phase, case, fwd_o.__name__, fwd_o)

    # Copy device data only after each stage has synchronized.
    with (
        patch.object(chunk, "compute_wy_for_prefill", prepare),
        patch.object(chunk, "_select_chunk_ho_ops", trace_ho_ops),
    ):
        out, checkpoint = run_npu_phase(case, "chunk GDN", chunk.chunk_gated_delta_rule_310, *tensors, **kwargs)
    assert checkpoint is not None
    snapshots.update(output=out.cpu(), checkpoint=checkpoint.cpu())
    return snapshots


def report_chunk_comparison(name, lengths, actual, expected):
    metrics = {key: error_metrics(actual[key], value) for key, value in expected.items()}
    # Stage metrics show where the calculations diverge. Keep the smoke gate
    # on the visible output and the final state, with the existing limit.
    passed = all(
        metrics[key]["relative_l2"] is not None and metrics[key]["relative_l2"] <= CHUNK_REL_L2_LIMIT
        for key in ("output", "checkpoint")
    )
    sequence_metrics = [
        {
            "output": error_metrics(got, ref),
            "checkpoint": error_metrics(actual["checkpoint"][seq], expected["checkpoint"][seq]),
        }
        for seq, (got, ref) in enumerate(
            zip(actual["output"].split(lengths, dim=1), expected["output"].split(lengths, dim=1), strict=True)
        )
    ]
    print(
        json.dumps(
            {
                "lengths": lengths,
                "comparison": name,
                "limit": CHUNK_REL_L2_LIMIT,
                "metrics": metrics,
                "per_sequence": sequence_metrics,
                "status": "PASSED" if passed else "FAILED",
            },
            allow_nan=False,
        ),
        flush=True,
    )
    return passed


def check_chunk(device: torch.device, lengths: list[int], iterations: int = 0, require_legacy_ho: bool = False) -> None:
    # Use packed rows and a nonzero incoming checkpoint.
    case = f"chunk GDN lengths={lengths}"
    phase(case, "prepare inputs")
    host = inputs(1, sum(lengths), 8, 128, "cpu", seed=311)
    tensors = tuple(tensor.to(device) for tensor in host)
    cu_cpu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
    cu = cu_cpu.to(device)
    generator = torch.Generator().manual_seed(312)
    state_cpu = (0.02 * torch.randn((len(lengths), 16, 128, 128), generator=generator)).half()
    state = state_cpu.to(device)
    kwargs = dict(initial_state=state, output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
    torch.npu.synchronize()
    padded_lengths = [(length + 63) // 64 * 64 for length in lengths]
    fwd_h, fwd_o = chunk._select_chunk_ho_ops(torch.ops._C_ascend, 128, 128, state, [0, *accumulate(padded_lengths)])
    ho_ops = (fwd_h.__name__, fwd_o.__name__)
    if require_legacy_ho and ho_ops != ("chunk_gated_delta_rule_fwd_h", "chunk_fwd_o"):
        raise RuntimeError(f"Expected the service's legacy H/O pair, resolved {ho_ops}")

    # The timed workload keeps the same output and checkpoint checks without
    # retaining several full WY/H snapshots on the constrained board host.
    check_path = partial(run_chunk, tensors=tensors, kwargs=kwargs, capture_intermediates=not iterations)
    actual = check_path(f"{case} candidate AscendC WY", chunk.compute_wy_for_prefill)
    cpu_wy = check_path(f"{case} candidate CPU Torch WY", compute_wy_on_cpu)
    phase(case, "compute independent CPU chunk reference")
    golden_out, golden_state = cpu_chunk_reference(host, state_cpu, cu_cpu)
    assert golden_state is not None
    golden = {"output": golden_out, "checkpoint": golden_state}
    checks = [
        report_chunk_comparison("candidate_ascendc_vs_same_ho_cpu_wy", lengths, actual, cpu_wy),
        report_chunk_comparison("candidate_ascendc_vs_cpu_chunk", lengths, actual, golden),
        report_chunk_comparison("candidate_cpu_wy_vs_cpu_chunk", lengths, cpu_wy, golden),
    ]
    del cpu_wy
    output_sha256 = {name: tensor_sha256(actual[name]) for name in ("output", "checkpoint")} if iterations else None
    if require_legacy_ho:
        del actual
    else:
        with (
            patch.object(
                chunk,
                "_select_chunk_ho_ops",
                lambda ops, *_: (ops.chunk_gated_delta_rule_fwd_h_vllm, ops.chunk_fwd_o_vllm),
            ),
            patch.object(chunk, "_maybe_l2norm", lambda x, enabled: chunk.l2norm_310p(x) if enabled else x),
        ):
            baseline = check_path(f"{case} v30 baseline AscendC WY", chunk.compute_wy_for_prefill)
            checks.append(report_chunk_comparison("candidate_vs_v30_baseline_ascendc_wy", lengths, actual, baseline))
            del actual
            baseline_cpu_wy = check_path(f"{case} v30 baseline CPU Torch WY", compute_wy_on_cpu)
        checks.extend(
            (
                report_chunk_comparison("v30_baseline_ascendc_vs_same_ho_cpu_wy", lengths, baseline, baseline_cpu_wy),
                report_chunk_comparison("v30_baseline_ascendc_vs_cpu_chunk", lengths, baseline, golden),
                report_chunk_comparison("v30_baseline_cpu_wy_vs_cpu_chunk", lengths, baseline_cpu_wy, golden),
            )
        )
        del baseline, baseline_cpu_wy
    if not all(checks):
        raise AssertionError("chunk GDN comparison failed; see per-stage and per-sequence JSON above")
    del golden, golden_out, golden_state
    if iterations:
        # Use the normal service dispatch, without diagnostic hooks or
        # synchronizations between input preparation, WY, H and O.
        run = partial(chunk.chunk_gated_delta_rule_310, *tensors, **kwargs)
        warmup = 5
        for _ in range(warmup):
            run()
        torch.npu.synchronize()
        elapsed = []
        for _ in range(iterations):
            start = time.perf_counter()
            run()
            torch.npu.synchronize()
            elapsed.append((time.perf_counter() - start) * 1000)
        print(
            json.dumps(
                {
                    "scope": "single_layer_chunk_gdn",
                    "lengths": lengths,
                    "tokens": sum(lengths),
                    "padded_tokens": sum(padded_lengths),
                    "ho_ops": ho_ops,
                    "output_sha256": output_sha256,
                    "chunk_wall_p50_ms": statistics.median(elapsed),
                    "chunk_wall_p90_ms": sorted(elapsed)[math.ceil(iterations * 0.9) - 1],
                    "warmup": warmup,
                    "iterations": iterations,
                }
            ),
            flush=True,
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--stage", choices=("all", "wy", "chunk"), default="all")
    parser.add_argument("--library", type=Path, help="Use an isolated AscendC WY build")
    parser.add_argument("--wy-tokens", type=int, nargs="+", help="Override the WY smoke lengths")
    parser.add_argument("--iterations", type=int, default=0, help="Timed WY samples per shape")
    parser.add_argument("--chunk-lengths", type=int, nargs="+", help="Override the packed GDN sequence lengths")
    parser.add_argument("--chunk-iterations", type=int, default=0, help="Timed single-layer GDN samples")
    parser.add_argument(
        "--require-legacy-ho",
        action="store_true",
        help="Scope the GDN check to the service's legacy H/O kernels and require their dispatch",
    )
    parser.add_argument("--profile-only", action="store_true", help="Time a WY stage cutoff without reading outputs")
    parser.add_argument("--fingerprint", action="store_true", help="Hash the raw bytes of each WY output")
    parser.add_argument(
        "--padded-tails", action="store_true", help="Inject zero padding in the last chunk of each span"
    )
    args = parser.parse_args()
    if args.iterations < 0 or any(t <= 0 or t % 64 for t in args.wy_tokens or ()):
        parser.error("WY lengths must be positive multiples of 64 and iterations must be non-negative")
    if args.profile_only and (args.stage != "wy" or args.iterations == 0 or args.library is None):
        parser.error("--profile-only requires --stage wy, a positive iteration count and an isolated --library")
    if args.fingerprint and (args.profile_only or args.stage == "chunk"):
        parser.error("--fingerprint requires the WY output comparison")
    if args.padded_tails and args.stage != "wy":
        parser.error("--padded-tails requires --stage wy")
    if args.chunk_iterations < 0 or any(length <= 0 for length in args.chunk_lengths or ()):
        parser.error("GDN sequence lengths must be positive and iterations must be non-negative")
    if args.stage == "wy" and (args.chunk_lengths or args.chunk_iterations or args.require_legacy_ho):
        parser.error("GDN options require --stage chunk or all")
    device = torch.device(f"npu:{args.device}")
    phase("startup", f"initialize {device}")
    torch.npu.set_device(device)
    if args.stage != "wy":
        # Match the 310P worker and avoid unrelated TBE builds in the probe.
        torch.npu.set_compile_mode(jit_compile=False)
        if not enable_custom_op():
            raise RuntimeError("The stock 310P fwd_h/fwd_o extension is required")
    phase("startup", "load compute WY library")
    if args.library is not None:
        library = args.library.resolve(strict=True)
        torch.ops.load_library(str(library))
    else:
        library = load_compute_wy_library()
    if library is None:
        raise RuntimeError("Install the 310P3 operator bundle with scripts/build_310p_dflash_ops.sh")
    if args.stage != "chunk":
        check_wy(device, args.wy_tokens, args.iterations, args.profile_only, args.fingerprint, args.padded_tails)
    if args.stage != "wy":
        check_chunk(device, args.chunk_lengths or [111, 2082], args.chunk_iterations, args.require_legacy_ho)


if __name__ == "__main__":
    main()
