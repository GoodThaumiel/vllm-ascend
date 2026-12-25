# SPDX-License-Identifier: Apache-2.0
"""Check QSA outputs against the paired Torch core and time two consecutive builders."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from qsa_fast import DecodeMetadata
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.v1.attention.backend import CommonAttentionMetadata


def case(n, ring, seed):
    m = 4 * n
    i = torch.arange(m)
    offsets = torch.arange(0, m + 1, 4, dtype=torch.int32)
    device_offsets = offsets.clone()
    if seed == 7 and n > 1:
        device_offsets[1] = 0
    if seed == 8 and n > 1:
        device_offsets[1] = 2
    span = 32
    lengths = ((torch.arange(n) * 129 + 4096 + seed) % 8192).int() + 4
    if seed >= 4:
        lengths[0] = (4, 127, 128, 129, 131, 8196)[seed - 4]
    table = (torch.arange(n * 67, dtype=torch.int32) + 3).view(n, 67)
    if seed >= 4:
        table[::2, 0] = 0
        table[1::3, 0] = -1
    mask = torch.where((i + seed) % 9 == 0, -1, i)
    meta = CommonAttentionMetadata(
        query_start_loc=device_offsets.npu(),
        query_start_loc_cpu=offsets,
        seq_lens=lengths.npu(),
        num_reqs=n,
        num_actual_tokens=m,
        max_query_len=4,
        max_seq_len=9216,
        block_table_tensor=table.npu()[:, :64],
        slot_mapping=(mask.int() if seed % 2 == 0 else mask).npu(),
        is_prefilling=torch.zeros(n, dtype=torch.bool),
    )
    args = [torch.empty(8192, dtype=d, device="npu") for d in (torch.int32, torch.int64, torch.int32, torch.int64)]
    kw = dict(
        storage_block_size=span,
        compress_ratio=1 if ring else 4,
        circular_buffer_size=8 if ring else 0,
        k_work_metadata_buffer=None if ring else torch.empty(7 * n // 4, 2, dtype=torch.int32, device="npu"),
    )
    return meta, args, kw


def invoke(fn, cases):
    for meta, args, kw in cases:
        meta._token_to_req_indices_cache = None
        fn(meta, *args, **kw)


def measure(fn, cases, loops):
    invoke(fn, cases)
    torch.npu.synchronize()
    start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
    start.record()
    begin = time.perf_counter_ns()
    for _ in range(loops):
        invoke(fn, cases)
    submitted = time.perf_counter_ns()
    end.record()
    torch.npu.synchronize()
    return [
        (submitted - begin) / loops / 1000,
        start.elapsed_time(end) * 1000 / loops,
        (time.perf_counter_ns() - begin) / loops / 1000,
    ]


def graph_measure(fn, ref, cases):
    # Amortize replay overhead, separating device work from Python submission.
    repeats = 8
    invoke(fn, cases)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(repeats):
            invoke(fn, cases)
    graph.replay()
    torch.npu.synchronize()
    for meta, _, _ in cases:
        meta.seq_lens.add_(1)
    graph.replay()
    torch.npu.synchronize()
    for meta, args, kw in cases:
        meta._token_to_req_indices_cache = None
        scratch = [torch.empty_like(x) for x in args]
        jobs = kw["k_work_metadata_buffer"]
        other = None if jobs is None else torch.empty_like(jobs)
        outputs = ref(meta, *scratch, **dict(kw, k_work_metadata_buffer=other))
        m = meta.num_actual_tokens
        if not all(torch.equal(v, x[:m]) for v, x in zip(outputs, args)):
            raise AssertionError("captured QSA outputs not updated")
        if other is not None and not torch.equal(other, jobs):
            raise AssertionError("captured QSA work mismatch")
        meta.seq_lens.sub_(1)
    torch.npu.synchronize()
    samples = []
    for _ in range(7):
        start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(15):
            graph.replay()
        end.record()
        torch.npu.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (15 * repeats))
    return samples


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--graph", action="store_true", help="Also measure captured device work")
    a = p.parse_args()
    if a.out.exists():
        p.error("Choose a new JSON file")
    torch.npu.set_device(0)
    ref = qsa_indexer._build_qsa_metadata_torch
    fn = DecodeMetadata(ref, verify=True)
    print("device", torch.npu.get_device_name(0), flush=True)
    for n in (1, 4, 8, 16, 32, 2, 3, 5, 7, 9, 17, 31):
        for seed in range(10):
            cases = [case(n, ring, seed) for ring in (True, False)]
            fn.cores = min(n, (1, 2, 4, 8)[seed % 4])
            invoke(fn, cases)
        print("checked", n, dict(fn.stats), flush=True)
    if fn.stats["fallback"] or fn.stats["compressed"] != 120 or fn.stats["ring"] != 120:
        raise RuntimeError("incomplete validation")
    fn.verify = False
    result = dict(
        device=torch.npu.get_device_name(0),
        checked=dict(fn.stats),
        columns=["host_us", "stream_us", "wall_us"],
        runs={},
    )
    for n in (1, 4, 8, 16, 32):
        cases = [case(n, ring, 0) for ring in (True, False)]
        methods = [0] + [c for c in (1, 2, 4, 8) if c <= n]
        raw = {c: [] for c in methods}
        for rep in range(5):
            for c in methods if rep % 2 == 0 else methods[::-1]:
                fn.cores = c
                raw[c].append(measure(fn if c else ref, cases, 80 if c else 8))
        result["runs"][n] = raw
        print(
            "median", n, {c: [round(statistics.median(col), 2) for col in zip(*v)] for c, v in raw.items()}, flush=True
        )
        if a.graph:
            captures = {}
            for c in methods:
                fn.cores = c
                captures[c] = graph_measure(fn if c else ref, ref, cases)
            result.setdefault("graph_us", {})[n] = captures
            print("graph", n, {k: round(statistics.median(v), 3) for k, v in captures.items()}, flush=True)
    a.out.write_text(json.dumps(result))


if __name__ == "__main__":
    main()
