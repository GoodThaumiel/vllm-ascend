# SPDX-License-Identifier: Apache-2.0
"""Compare GDN prefill padding, normalization order and output gathering."""

import argparse
import hashlib
import json
import statistics
import time
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

from vllm_ascend._310p.ops.fla import chunk_gated_delta_rule as chunk
from vllm_ascend.utils import enable_custom_op

from .smoke import inputs

CASES = {
    "irregular8192": (3601, 3599, 992),
    "odd8191": (3601, 3599, 991),
    "aligned8192": (2048,) * 4,
    "mixed8192": (9, 8, 64, 513, 701, 1025, 1100, 1200, 1234, 2338),
    "fragmented8192": (65, 191) * 32,
}
MODES = ("baseline", "flat_cat", "pad_first", "gather_output", "combined")


def gather_unpadded(out, seq_ranges, total_tokens, input_was_tnd, is_varlen):
    if not is_varlen:
        return out[:, :total_tokens]
    if total_tokens != out.shape[1]:
        rows = []
        padded_start = 0
        for _, start, end in seq_ranges:
            length = end - start
            rows.extend(range(padded_start, padded_start + length))
            padded_start += length + (-length % chunk.CHUNK_SIZE)
        index = torch.tensor(rows, dtype=torch.int32, device=out.device)
        out = out.index_select(1, index)
    return out[0] if input_was_tnd else out


def select_packing(mode):
    context = ExitStack()
    pad = chunk._pad_varlen_to_chunk
    if mode == "combined":
        pad = chunk._pad_varlen_to_chunk_flat
    if mode in ("pad_first", "combined"):

        def pad_then_normalize(*args):
            q, k, *rest = pad(*args)
            return chunk.l2norm_310p(q), chunk.l2norm_310p(k), *rest

        context.enter_context(patch.object(chunk, "_maybe_l2norm", lambda x, _: x))
        context.enter_context(patch.object(chunk, "_pad_varlen_to_chunk", pad_then_normalize))
    if mode in ("gather_output", "combined"):
        context.enter_context(patch.object(chunk, "_unpad_chunk_output", gather_unpadded))
    return context


def fingerprint(output):
    data = output.cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(data).cast("B")).hexdigest()


def timed(call: Callable, warmup, repeats):
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        call()
        torch.npu.synchronize()
        samples.append((time.perf_counter_ns() - start) / 1_000_000)
    samples.sort()
    return {"p50_ms": statistics.median(samples), "p90_ms": samples[(9 * len(samples) - 1) // 10]}


def bench_case(name, device, warmup, repeats, modes):
    lengths = CASES[name]
    tokens = sum(lengths)
    data = inputs(1, tokens, 8, 128, device, seed=311)
    cu = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32, device=device)
    state = (0.02 * torch.randn((len(lengths), 16, 128, 128), generator=torch.Generator().manual_seed(312))).half()
    state = state.to(device)
    padded_cu = [0, *accumulate(((length + 63) // 64) * 64 for length in lengths)]
    fwd_h, fwd_o = chunk._select_chunk_ho_ops(torch.ops._C_ascend, 128, 128, state, padded_cu)
    names = (fwd_h.__name__, fwd_o.__name__)
    if names != ("chunk_gated_delta_rule_fwd_h", "chunk_fwd_o"):
        raise RuntimeError(f"Legacy H/O required for the service comparison, observed {names}")
    run = partial(
        chunk.chunk_gated_delta_rule_310,
        *data,
        initial_state=state,
        output_final_state=True,
        cu_seqlens=cu,
        use_qk_l2norm_in_kernel=True,
    )

    def prepare(*, flat_varlen_padding=False):
        q, k, v, g, beta = data
        q = chunk._maybe_l2norm(q, True)
        k = chunk._maybe_l2norm(k, True)
        pad = chunk._pad_varlen_to_chunk_flat if flat_varlen_padding else chunk._pad_varlen_to_chunk
        return pad(q, k, v, g, beta, cu.to(torch.int64).cpu(), 64)

    case = {"name": name, "lengths": lengths, "tokens": tokens, "padded_tokens": padded_cu[-1], "modes": {}}
    baseline = {
        label: tuple(fingerprint(t) for t in fn()[:count])
        for label, fn, count in (("prepare", prepare, 5), ("layer", run, 2))
    }
    for order in (modes, modes[::-1]):
        for mode in order:
            with select_packing(mode):
                result = case["modes"].setdefault(mode, {"prepare": [], "layer": []})
                for label, fn, count in (("prepare", prepare, 5), ("layer", run, 2)):
                    run_variant = partial(fn, flat_varlen_padding=mode == "flat_cat")
                    digests = tuple(fingerprint(t) for t in run_variant()[:count])
                    if digests != baseline[label]:
                        raise AssertionError(f"{name} {mode} differs bitwise for {label}: {digests}")
                    result[label].append(timed(run_variant, warmup, repeats))
            print(json.dumps({"case": name, "mode": mode, **result}), flush=True)
    case["baseline_fingerprints"] = baseline
    return case


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=sorted(CASES), default=list(CASES))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 0 or args.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.npu.config.allow_internal_format = True
    if not enable_custom_op():
        raise RuntimeError("Failed to load 310P GDN operators")
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    report = {
        "device": torch.npu.get_device_name(device),
        "library": str(args.library),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "cases": [],
    }
    for case in args.cases:
        report["cases"].append(bench_case(case, device, args.warmup, args.repeats, args.modes))
    report["status"] = "PASSED"
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
