# SPDX-License-Identifier: Apache-2.0
"""Time the branch's 310P chunk GDN call with one WY library per process."""

import argparse
import json
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

import torch
import torch_npu

from experimental.chunk_gdr_310p_ascendc.smoke import inputs
from vllm_ascend._310p.ops.fla import chunk_gated_delta_rule as chunk
from vllm_ascend.utils import enable_custom_op

from .bench_wy import CHUNK, bench

LENGTHS = {
    "906": (528,),
    "1914": (1536,),
    "7600": (2064, 2064, 2064, 1048),
    "8192": (1921, 1921, 1985, 2005),
}


def fingerprint(tensor):
    return sha256(memoryview(tensor.cpu().contiguous().numpy()).cast("B")).hexdigest()


def run_case(name, dim, device, args):
    lengths = LENGTHS[name]
    starts = (0, *accumulate(lengths))
    cu = torch.tensor(starts, dtype=torch.int64)
    packed_cu = torch.tensor(
        [0, *accumulate((size + CHUNK - 1) // CHUNK * CHUNK for size in lengths)]
    )
    data = inputs(1, sum(lengths), 8, dim, device, seed=311)
    rng = torch.Generator().manual_seed(312)
    state = (
        (0.02 * torch.randn((len(lengths), 16, dim, dim), generator=rng))
        .half()
        .to(device)
    )
    state_hash = fingerprint(state)
    ho_names = [
        op.__name__
        for op in chunk._select_chunk_ho_ops(
            torch.ops._C_ascend, dim, dim, state, packed_cu.tolist()
        )
    ]

    def call():
        return chunk.chunk_gated_delta_rule_310(
            *data,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=cu,
            use_qk_l2norm_in_kernel=True,
            flat_varlen_padding=True,
            raw_varlen_wy=args.raw,
        )

    original_raw = chunk.compute_raw_wy_for_prefill
    dispatch = []

    def check_raw(*inputs):
        output = original_raw(*inputs)
        dispatch.append(output is not None)
        return output

    with patch.object(chunk, "compute_raw_wy_for_prefill", check_raw):
        results = call()
    expects_raw = (
        dim == 128
        and any(length % CHUNK for length in lengths)
        and hasattr(torch.ops.replayssm_310p_compute_wy, "prepare_raw")
    )
    assert dispatch == ([expects_raw] if args.raw else [])
    assert all(torch.isfinite(result.cpu()).all() for result in results)
    hashes = [fingerprint(result) for result in results]
    torch.npu.synchronize()
    times = [bench(call, args.warmup, args.repeats) for _ in range(2)]
    assert fingerprint(state) == state_hash
    return {
        "case": name,
        "dim": dim,
        "lengths": lengths,
        "padded": int(packed_cu[-1]),
        "ops": ho_names,
        "raw_dispatch": bool(dispatch and dispatch[0]),
        "sha256": hashes,
        "time": times,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--raw", action="store_true")
    parser.add_argument(
        "--cases", nargs="+", choices=tuple(LENGTHS), default=tuple(LENGTHS)
    )
    parser.add_argument("--dim", type=int, choices=(128,), nargs="+", default=(128,))
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    if not enable_custom_op():
        raise RuntimeError("stock 310P GDN H/O operators are required")
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    report = {
        "status": "RUNNING",
        "device": torch.npu.get_device_name(device),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "raw": args.raw,
        "library": str(args.library),
        "cases": [],
    }
    try:
        for dim in args.dim:
            for name in args.cases:
                case = run_case(name, dim, device, args)
                report["cases"].append(case)
                print(json.dumps(case), flush=True)
        report["status"] = "PASSED"
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
