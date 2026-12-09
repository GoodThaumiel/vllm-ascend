# SPDX-License-Identifier: Apache-2.0
"""Single-card probe for DFlash2's fixed decode graph operations."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from vllm_ascend._310p.attention.dflash_splitfuse import DFlashSplitFuse310
from vllm_ascend._310p.dflash_handoff import (
    compact_draft_pages,
    greedy_selector_tokens,
    grouped_draft_conv,
    score_selector_edges,
)

from .bench_graph_gaps import assert_tensors, capture


def probe_mask(batch, k, device, repeats):
    width = k + 1
    pages, page = 40, 128
    attention = DFlashSplitFuse310(
        rows=batch, query_width=width, table_width=pages, page_size=page,
        device=device, causal=True, window=4096,
    )
    seq = torch.full((batch,), 3600, dtype=torch.int32, device=device)
    tables = torch.arange(1, pages + 1, dtype=torch.int32).repeat(batch, 1).to(device)
    columns = torch.arange(pages, dtype=torch.int32).to(device)

    def build_references():
        adjusted, packed, invalid = compact_draft_pages(seq, tables, columns, width, page, 4096, 1, pages + 1)
        assert not invalid.cpu().any()
        attention.refresh(adjusted, packed)
        return tuple(x.cpu() for x in (attention.mask, attention.seq_lens, attention.block_tables))

    expected = build_references()

    def graph_body():
        adjusted, packed, invalid = compact_draft_pages(seq, tables, columns, width, page, 4096, 1, pages + 1)
        attention.refresh_graph(adjusted, packed)
        return attention.mask, attention.seq_lens, attention.block_tables, invalid

    def check(result):
        assert_tensors(result[:3], expected)
        assert not result[3].cpu().any()

    def update():
        nonlocal expected
        seq.fill_(4256)
        expected = build_references()
        attention.mask.zero_()

    # Discard the reference, forcing the raw copy to populate the NZ buffer.
    attention.mask.zero_()
    check(graph_body())
    return capture(graph_body, check, update, repeats)


def probe_selector(batch, k, device, repeats):
    width, hidden_size, groups, taps, vocab, top_k, rank = k + 1, 128, 16, 4, 256, 8, 32
    sockets = torch.Generator().manual_seed(1500 + k)

    def weights(*shape):
        return (torch.randn(*shape, generator=sockets, dtype=torch.float16) * 0.125).to(device)

    draft = weights(batch * width, hidden_size)
    delta = weights(batch * width, taps, groups)
    conv = weights(taps, hidden_size)
    lm_head = weights(vocab, hidden_size)
    projection = weights(rank, hidden_size)
    predecessor, successor = weights(vocab, rank), weights(vocab, rank)
    anchors = torch.arange(batch, dtype=torch.int32).to(device)

    def graph_body():
        hidden = grouped_draft_conv(draft, delta, conv, width).reshape(batch, width, -1)[:, 1:].contiguous()
        values, candidates = torch.topk(hidden.flatten(0, 1) @ lm_head.T, top_k, dim=-1)
        candidates = candidates.reshape(batch, k, top_k)
        scores = score_selector_edges(
            predecessor, successor, candidates, values.float().view_as(candidates),
            (hidden.flatten(0, 1) @ projection.T).reshape(batch, k, rank), anchors
        )
        return greedy_selector_tokens(candidates, scores), candidates, scores

    def check(result):
        actual, candidates, scores = [value.cpu() for value in result]
        expected = torch.empty_like(actual)
        for row in range(batch):
            parent = 0
            for step in range(k):
                parent = int(scores[row, step, parent].argmax())
                expected[row, step] = candidates[row, step, parent]
        assert_tensors((actual,), (expected,))

    eager = graph_body()
    check(eager)
    expected = tuple(x.cpu() for x in eager)

    def equal_to_eager(result):
        check(result)
        assert_tensors(result, expected)

    def update():
        nonlocal expected
        draft.copy_(weights(batch * width, hidden_size))
        anchors.add_(1)
        expected = tuple(x.cpu() for x in graph_body())

    return capture(graph_body, equal_to_eager, update, repeats)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--suite", choices=("mask", "selector"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--k", type=int, choices=range(1, 8), nargs="+", default=[5, 7])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    probe = probe_mask if args.suite == "mask" else probe_selector
    report = {"suite": args.suite, "batch": args.batch, "device": torch.npu.get_device_name(device), "cases": {}}
    for k in args.k:
        print(f"Capturing {args.suite} B={args.batch} K={k}", flush=True)
        report["cases"][k] = probe(args.batch, k, device, args.repeats)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
