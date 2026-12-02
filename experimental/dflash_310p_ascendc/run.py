# SPDX-License-Identifier: Apache-2.0
"""Run the standalone DFlash input-preparation op on Ascend310P3."""

import argparse
import json
import traceback
from pathlib import Path

from .reference import LANES, QUERY_FIELDS, cases, large_prefill_cases, prefix_reuse_cases, prepare_reference

GUARD = -20261116
MASK_ID = 248077
MAX_LEN = 32


def run_device(args, report):
    import torch
    import torch_npu

    torch.npu.set_device(args.device)
    torch.ops.load_library(str(args.library.resolve()))
    if args.prefix_reuse:
        max_len = 4096
        inputs = prefix_reuse_cases()
    elif args.prefill_rows is not None:
        max_len = 4608
        inputs = large_prefill_cases(args.prefill_rows, max_len)
    else:
        max_len = MAX_LEN
        inputs = cases()
    first = next(iter(inputs))
    requests, positions, tables, _ = inputs[first]
    groups = len(tables)
    batch = len(requests)
    device = f"npu:{args.device}"

    def upload(value, device=device):
        return torch.tensor(value, dtype=torch.int32, device=device)

    def guarded(shape):
        count = 1
        for dim in shape:
            count *= dim
        backing = torch.full((count + 2 * LANES,), GUARD, dtype=torch.int32, device=device)
        return backing, backing[LANES:-LANES].view(shape)

    prepared = [upload(values) for values in inputs[first]]
    query_guard, query = guarded((groups, batch, QUERY_FIELDS, LANES))
    context_guard, context = guarded((groups, 2, len(positions)))
    op = torch.ops.dflash_310p.prepare_

    def launch(spec, anchor):
        op(*prepared, query, context, spec, max_len, MASK_ID, anchor)

    def check(name, spec, anchor, graph=None):
        for target, values in zip(prepared, inputs[name]):
            target.copy_(upload(values))
        if args.prefill_rows is not None:
            print(f"launch {name} stage={args.stage} k={spec} anchor={anchor}", flush=True)
        if graph is None:
            launch(spec, anchor)
        else:
            graph.replay()
        torch.npu.synchronize()
        expected_query, expected_context = prepare_reference(*inputs[name], spec, max_len, MASK_ID, anchor)
        torch.testing.assert_close(query.cpu(), upload(expected_query, "cpu"), rtol=0, atol=0)
        torch.testing.assert_close(context.cpu(), upload(expected_context, "cpu"), rtol=0, atol=0)
        for backing in (query_guard, context_guard):
            for edge in (backing[:LANES], backing[-LANES:]):
                torch.testing.assert_close(edge.cpu(), upload([GUARD] * LANES, "cpu"), rtol=0, atol=0)
        report["cases"].append({"case": name, "k": spec, "anchor": anchor, "status": "PASSED"})

    report.update(torch=torch.__version__, torch_npu=torch_npu.__version__)
    for spec in args.k:
        for anchor in (False, True):
            graph = None
            if args.stage == "graph":
                print(f"warmup {first} k={spec} anchor={anchor}", flush=True)
                launch(spec, anchor)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph):
                    launch(spec, anchor)
            for name in (*inputs, first):
                check(name, spec, anchor, graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--library",
        type=Path,
        default=Path(__file__).parent / "build/libdflash_310p_torch.so",
    )
    parser.add_argument("--stage", choices=("eager", "graph"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--k", type=int, choices=range(1, 8), nargs="+", default=[7])
    workload = parser.add_mutually_exclusive_group()
    workload.add_argument("--prefill-rows", type=int, choices=(10, 48), help="Stress 8192-token packed prefill")
    workload.add_argument("--prefix-reuse", action="store_true", help="Write private suffixes after a shared prefix")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"stage": args.stage, "device": args.device, "library": str(args.library.resolve()), "cases": []}
    try:
        run_device(args, report)
    except Exception:
        report.update(status="FAILED", traceback=traceback.format_exc())
        raise
    else:
        report["status"] = "PASSED"
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
