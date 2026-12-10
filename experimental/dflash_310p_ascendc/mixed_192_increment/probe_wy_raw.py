# SPDX-License-Identifier: Apache-2.0
"""Compare WY internal padding against the production five input packs."""
import argparse
import json
from pathlib import Path

import torch
import torch_npu

from .bench_wy import CHUNK, WY_NAMES, bench, digest, error, inputs, oracle, take_chunks

CASES = {
    "906": (63, (528,)),
    "1914": (63, (1536,)),
    "7600": (60, (2064, 2064, 2064, 1048)),
    "8192_light": (60, (1984, 1984, 1920, 1944)),
    "8192_heavy": (60, (1921, 1921, 1985, 2005)),
    "many_tails": (60, (65, 191) * 30),
    "zero_and_one": (0, (1, 0, 65)),
}


def pack(raw, lengths, padded):
    max_pad = max(padded)
    if not max_pad:
        return raw

    def pack_one(tensor):
        zeros = tensor.new_zeros((1, max_pad, *tensor.shape[2:]))
        source = 0
        parts = []
        for n, pad in zip(lengths, padded, strict=True):
            if n:
                parts.append(tensor[:, source : source + n])
            if pad:
                parts.append(zeros[:, :pad])
            source += n
        return torch.cat(parts, dim=1)

    return tuple(pack_one(tensor) for tensor in raw)


def run_case(name, device, args):
    verify, lengths = CASES[name]
    pads = tuple(-n % CHUNK for n in lengths)
    source = tuple(torch.cat(parts, dim=1) for parts in zip(
        *(inputs(n, seed=612 + i) for i, n in enumerate(lengths)), strict=True
    ))
    raw = tuple(tensor.to(device) for tensor in source)
    host = pack(source, lengths, pads)
    chunks = [min(n - start, CHUNK) for n in lengths for start in range(0, n, CHUNK)]
    checked = [i for i, n in enumerate(chunks) if n != CHUNK or i in (0, len(chunks) - 1)]
    expected = oracle(*(take_chunks(t, checked, token_dim=1) for t in host))

    ops = torch.ops.replayssm_310p_compute_wy

    def conventional():
        return ops.prepare(*pack(raw, lengths, pads), CHUNK)

    def internal():
        return ops.prepare_raw(*raw, CHUNK, lengths)

    routes = {"external_pack": conventional}
    if args.candidate:
        routes["internal_pack"] = internal
    results = {}
    for route, call in routes.items():
        output = tuple(t.cpu() for t in call())
        reference_actual = [take_chunks(t, checked, token_dim=2) for t in output]
        for i in (0, 1, 4):
            tol = 1e-5 if i == 4 else 0
            torch.testing.assert_close(reference_actual[i], expected[i], rtol=tol, atol=tol)
        results[route] = {
            "fingerprints": {label: digest(o) for label, o in zip(WY_NAMES, output, strict=True)},
            "errors": {k: error(reference_actual[i], expected[i]) for i, k in ((2, "w"), (3, "u"))},
            "timing": [],
        }
    if args.candidate and results["external_pack"]["fingerprints"] != results["internal_pack"]["fingerprints"]:
        raise AssertionError(f"{name} internal packing differs: {results}")
    if name != "zero_and_one":
        for order in (tuple(routes), tuple(reversed(routes))):
            for route in order:
                results[route]["timing"].append(bench(routes[route], args.warmup, args.repeats))
    return {
        "name": name, "verify_k5_requests": verify, "prefill_lengths": lengths,
        "rows": sum(lengths) + 6 * verify, "padded_tokens": sum(lengths) + sum(pads), "routes": results,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--cases", nargs="+", choices=tuple(CASES), default=tuple(CASES))
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    report = {
        "status": "RUNNING", "device": torch.npu.get_device_name(device), "torch": torch.__version__,
        "torch_npu": torch_npu.__version__, "library": str(args.library), "cases": [],
    }
    # Reject malformed lengths through the public binding before enqueuing.
    if args.candidate:
        tensors = tuple(t.to(device) for t in inputs(66, seed=91))
        valid = (1, 0, 65)
        invalid = ((0, 65), (70,), (-1, 67))
        for lengths in invalid:
            try:
                torch.ops.replayssm_310p_compute_wy.prepare_raw(*tensors, CHUNK, lengths)
            except RuntimeError as err:
                if "raw-input WY sequence length" not in str(err):
                    raise
            else:
                raise AssertionError(f"accepted invalid length vector {lengths} instead of {valid}")
    try:
        for name in args.cases:
            case = run_case(name, device, args)
            print(json.dumps(case), flush=True)
            report["cases"].append(case)
        report["status"] = "PASSED"
    except Exception as exc:
        report.update(status="FAILED", failure=str(exc))
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
