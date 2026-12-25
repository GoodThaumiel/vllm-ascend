# SPDX-License-Identifier: Apache-2.0
"""Stress QSA ring, compressed and padded metadata for Qwen4."""

import argparse
import json
from itertools import accumulate
from pathlib import Path
from statistics import median

import torch
from qsa_fast import DecodeMetadata
from qsa_micro import CommonAttentionMetadata, graph_measure, invoke, measure, qsa_indexer


def batch(lengths, pad, ring, seed):
    n = len(lengths)
    width = sum(lengths) + pad
    starts = torch.tensor([0, *accumulate(lengths)], dtype=torch.int32)
    host = starts.clone()
    if n > 1 and lengths[0] > 0 and seed == 6:
        host = host[:-1]
    elif n > 1 and lengths[0] > 0 and seed % 3:
        host[1] = max(0, lengths[0] - 1)
    lens = torch.tensor(lengths, dtype=torch.int32) + (torch.arange(n).int() * 563 + seed) % 8192
    lens[0] = max(lengths[0], (0, 3, 128, 1023, 8192, 16384, 17407)[seed % 7])
    block = (32, 160, 224)[seed % 3]
    cols = (17408 + block * 4 - 1) // (block * 4)
    table = (torch.arange(n * (cols + 1), dtype=torch.int32) + 3).view(n, -1)
    table[::3, 0] = 0
    table[2::5, ::4] = -1
    rows = torch.arange(width)
    mask = torch.where((rows + seed) % 13 == 0, -1, rows)
    meta = CommonAttentionMetadata(
        query_start_loc=starts.npu(),
        query_start_loc_cpu=host,
        seq_lens=lens.npu(),
        num_reqs=n,
        num_actual_tokens=width,
        max_query_len=max(lengths),
        max_seq_len=17408,
        block_table_tensor=table.npu()[:, :cols],
        slot_mapping=(mask if seed % 2 else mask.int()).npu(),
        is_prefilling=torch.tensor([x > 4 for x in lengths]),
    )
    args = [torch.empty(16384, dtype=d, device="npu") for d in (torch.int32, torch.int64, torch.int32, torch.int64)]
    kw = dict(
        storage_block_size=block,
        compress_ratio=1 if ring else 4,
        circular_buffer_size=8 if ring else 0,
        k_work_metadata_buffer=None if ring else torch.empty((width + 3 * n) // 4, 2, dtype=torch.int32, device="npu"),
    )
    return meta, args, kw


def shapes():
    for n in (1, 3, 8, 16, 31, 32, 33, 48, 63, 64):
        yield f"decode{n}", [4] * n, 0
        yield f"padded{n}", [4] * (n - 1) + [1], 3
        yield f"uneven{n}", [1 + j % 4 for j in range(n)], 0
    for size in (127, 129, 255, 257, 513, 1024, 2048, 4096, 8192, 16383, 16384):
        yield f"prefill{size}", [size], 0
        n = min(63, (size - 2) // 4)
        yield f"mix{size}", [4] * (n - 1) + [size - 4 * (n - 1), 0], 0
    yield "emptyrows", [0, 1, 0, 0, 0, 19, 0, 0, 0], 12
    yield "emptyblocks", [0] * 63 + [1], 255


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    a = parser.parse_args()
    torch.npu.set_device(0)
    ref = qsa_indexer._build_qsa_metadata_torch
    fn = DecodeMetadata(ref, verify=True, wide=True)
    samples = list(shapes())
    for name, lengths, pad in samples:
        for seed in range(7):
            fn.cores = (1, 2, 4, 8, 3, 7, 1)[seed]
            cases = [batch(lengths, pad, ring, seed) for ring in (True, False)]
            invoke(fn, cases)
        print("check", name, dict(fn.stats), flush=True)
    if fn.stats != dict(ring=len(samples) * 7, compressed=len(samples) * 7):
        raise RuntimeError(f"Incomplete coverage {fn.stats}")
    result = dict(checked=dict(fn.stats), runs={}, graph_us={})
    fn.verify = False
    fn.cores = 1
    for name, lengths, pad in samples:
        if name not in (
            "decode1",
            "decode8",
            "decode32",
            "decode64",
            "padded31",
            "uneven64",
            "prefill1024",
            "mix2048",
            "mix4096",
            "prefill8192",
            "mix16384",
            "prefill16384",
        ):
            continue
        cases = [batch(lengths, pad, ring, 0) for ring in (True, False)]
        raw = {"torch": [], "fused": []}
        methods = [("torch", ref), ("fused", fn)]
        for rep in range(5):
            for k, f in methods if rep % 2 == 0 else methods[::-1]:
                raw[k].append(measure(f, cases, 10 if k == "torch" else 50))
        result["runs"][name] = raw
        print("us", name, {k: median(v[1] for v in vals) for k, vals in raw.items()}, flush=True)
        if a.graph:
            result["graph_us"][name] = {k: graph_measure(f, ref, cases) for k, f in methods}
            print("graph", name, {k: median(v) for k, v in result["graph_us"][name].items()}, flush=True)
    with a.out.open("x") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
