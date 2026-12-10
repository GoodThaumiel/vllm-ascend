# SPDX-License-Identifier: Apache-2.0
"""Single-card probe for DFlash2's fixed decode graph operations."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401
from vllm.config import CUDAGraphMode

from vllm_ascend._310p.attention.dflash_splitfuse import DFlashSplitFuse310
from vllm_ascend._310p.dflash_handoff import (
    accepted_draft_anchor,
    compact_draft_pages,
    greedy_selector_tokens,
    grouped_draft_conv,
    score_selector_edges,
)

from .bench_graph_gaps import assert_tensors, capture, measure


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


def probe_sampled_prepare(batch, k, device, repeats):
    width = k + 1
    capacity = (batch * width + 7) // 8 * 8
    options = dict(dtype=torch.int32, device=device)
    sampled = torch.empty((batch, width), **options)
    positions = torch.zeros(capacity, **options)
    offsets = torch.arange(batch + 1, **options) * width
    table = torch.arange(1, batch * 2 + 1, **options).reshape(batch, 2)
    tables = torch.stack((table, table + batch * 2))
    group_info = torch.tensor([[128, 4 * batch + 1, 0, 0, 0, 0, 0, 0]] * 2, **options)
    query = torch.empty((2, batch, 6, 8), **options)
    context = torch.empty((2, 2, capacity), **options)
    row = torch.arange(batch, dtype=torch.int32)
    lane = torch.arange(width, dtype=torch.int32)
    vocab = 256

    def set_input(seed):
        accepted = (row + seed).remainder(width + 1)
        ids = torch.where(lane[None, :] < accepted[:, None], 2 + seed + lane[None, :], -1)
        ids[0, -1] = vocab
        sampled.copy_(ids)
        positions[: batch * width].copy_((124 + seed + lane[None, :]).expand(batch, -1).reshape(-1))

    def legacy():
        anchor, rejected = accepted_draft_anchor(sampled, vocab)
        zero = torch.zeros_like(anchor)
        requests = torch.stack((offsets[:-1], offsets[1:], rejected, anchor, zero, zero, zero, zero), dim=1)
        torch.ops.dflash_310p.prepare_(requests, positions, tables, group_info, query, context, k, 256, 255, False)
        return query, context

    def fused():
        torch.ops.dflash_310p.prepare_sampled_(sampled, positions, tables, group_info, query, context, k, 256, 255, vocab)
        return query, context

    def run(body):
        expected = ()

        def update(seed=1):
            nonlocal expected
            set_input(seed)
            expected = tuple(x.cpu() for x in legacy())
            query.fill_(123456)
            context.fill_(123456)

        def check(actual):
            assert_tensors(actual, expected)

        update(0)
        check(body())
        return capture(body, check, update, repeats)

    return {"legacy": run(legacy), "fused": run(fused)}


def probe_pipeline(batch, k, device, repeats, reuse_target_tables=False, fuse_sampled_prepare=False,
                   eager_fallback=False):
    """Exercise the production capture body with toy weights and real KV operations."""
    from vllm_ascend._310p.spec_decode.dflash_proposer_310 import (
        AscendDFlashProposer310,
        DFlashRotary310,
        DraftKVGroup,
        FullDraftInputs,
    )
    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    width, page, pages, hidden_size, top_k, vocab = k + 1, 128, 2 * batch + 1, 128, 4, 256
    count = batch * width
    aligned = (count + 7) // 8 * 8
    gen = torch.Generator().manual_seed(711 + k)

    def weights(*shape):
        return (torch.randn(*shape, generator=gen, dtype=torch.float16) * 0.125).to(device)

    def allocate_cache():
        nd = torch.zeros(pages, hidden_size // 16, page, 16, device=device, dtype=torch.float16)
        return torch_npu.npu_format_cast(nd, ACL_FORMAT_FRACTAL_NZ)

    key, value = allocate_cache(), allocate_cache()
    attention = DFlashSplitFuse310(
        rows=batch, query_width=width, table_width=2, page_size=page, device=device, causal=True, window=128,
    )
    rotary = DFlashRotary310(
        SimpleNamespace(head_size=128, rotary_dim=128, cos_sin_cache=weights(256, 128), is_neox_style=True)
    )
    k_proj, v_proj, head = (weights(hidden_size, hidden_size), weights(hidden_size, hidden_size), weights(vocab, hidden_size))
    embed, predecessor, successor = weights(vocab, hidden_size), weights(vocab, hidden_size), weights(vocab, hidden_size)
    slot_mapping = torch.empty(count, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(dflash_splitfuse=attention, slot_mapping=slot_mapping)
    rope_tables = tuple(torch.empty(1, count, 1, 128, dtype=torch.float16, device=device) for _ in range(2))
    attention_out = torch.empty(count, 1, 128, dtype=torch.float16, device=device)

    def store(k_out, v_out, slots):
        torch_npu._npu_reshape_and_cache(
            key=k_out.reshape(-1, 1, 128).contiguous(),
            value=v_out.reshape(-1, 1, 128).contiguous(),
            key_cache=key,
            value_cache=value,
            slot_indices=slots,
        )

    def select(candidate_ids, unary, hidden, anchors):
        return score_selector_edges(predecessor, successor, candidate_ids, unary, hidden, anchors)

    class ToyDraft:
        model = SimpleNamespace(candidate_selector=SimpleNamespace(forward=select))

        def combine_hidden_states(self, hidden):
            return hidden

        def precompute_and_store_context_kv(self, hidden, positions, slots):
            k_out, _ = rotary(positions, hidden @ k_proj, hidden @ k_proj)
            store(k_out, hidden @ v_proj, slots[0])

        def __call__(self, *, input_ids, positions, inputs_embeds):
            hidden = embed.index_select(0, input_ids)
            q, k_out = rotary(positions, hidden, hidden @ k_proj)
            store(k_out, hidden @ v_proj, slot_mapping)
            attention.forward(q.reshape(count, 1, 128), key, value, num_kv_heads=1,
                              num_heads=1, scale=128**-0.5, output=attention_out)
            return attention_out.reshape(count, 128)

        def compute_candidates(self, hidden):
            unary, ids = (hidden @ head.T).topk(top_k, dim=-1)
            return ids, unary.float()

    options = dict(dtype=torch.int32, device=device)
    row = torch.arange(batch, dtype=torch.int32)
    lane = torch.arange(width, dtype=torch.int32)
    even_row = row.remainder(2) == 0
    tables = torch.arange(1, pages, **options).reshape(1, batch, 2)
    inputs = FullDraftInputs(
        offsets=torch.arange(batch + 1, **options) * width,
        positions=torch.zeros(aligned, **options),
        sampled=torch.empty(batch, width, **options),
        tables=tables,
        page_columns=torch.arange(2, **options),
        hidden=weights(count, hidden_size),
        query=torch.empty(1, batch, 6, 8, **options),
        context=torch.empty(1, 2, aligned, **options),
    )
    proposer = object.__new__(AscendDFlashProposer310)
    proposer._full_inputs = lambda rows: inputs
    proposer._buffers = lambda rows: ([metadata], {}, rope_tables)
    proposer._groups = (DraftKVGroup(0, page, pages, 2, 1, 128, True),)
    if reuse_target_tables:
        inputs.raw_tables = (inputs.tables[0].clone(),)
        inputs.table_padding = (torch.empty((batch, 0), **options),)
    table_counts = torch.full((1, batch), 2, **options) if reuse_target_tables else None
    proposer._group_info = torch.tensor([[page, pages, 0, 0, 0, 0, 0, 0]], **options)
    proposer._layer_group_indices = (0,)
    proposer.num_speculative_tokens = k
    proposer.query_width = width
    proposer.max_model_len = 256
    proposer.parallel_drafting_token_id = vocab - 1
    proposer.input_ids = torch.empty(count, **options)
    proposer.positions = torch.empty(count, **options)
    proposer._rope = rotary
    proposer.dtype = torch.float16
    proposer.model = ToyDraft()
    proposer.runner = SimpleNamespace(input_batch=SimpleNamespace(vocab_size=vocab))
    proposer._capture_full_draft = proposer.device_handoff_enabled = proposer.use_dflash2_selector = True
    proposer.fuse_sampled_prepare = False
    proposer.selector_top_k = top_k

    def set_input(seed):
        accepted = torch.where(even_row, width - seed, 1 + seed)
        token = torch.where(even_row, 11 + seed, 23 - seed)
        inputs.sampled.copy_(torch.where(lane[None, :] < accepted[:, None], token[:, None], -1))
        starts = torch.where(even_row, 125 - seed, 119 + seed)
        inputs.positions[:count].copy_((starts[:, None] + lane[None, :]).reshape(-1))
        # Ensure a repeated graph really writes KV rather than reading the eager reference.
        key.zero_()
        value.zero_()

    def graph_body():
        rotary.query_tables = None
        tokens = proposer._run_merged_draft(count)
        rotary.query_tables = None
        return tokens, attention_out, inputs.query

    expected = ()

    def snapshot():
        nonlocal expected
        inputs.table_counts = None
        proposer.fuse_sampled_prepare = False
        expected = tuple(x.cpu() for x in graph_body())
        proposer.fuse_sampled_prepare = fuse_sampled_prepare
        inputs.table_counts = table_counts
        assert expected[0].min() >= 0
        key.zero_()
        value.zero_()

    def check(actual):
        assert_tensors(actual, expected)

    if eager_fallback:
        from vllm_ascend.attention.attention_v1 import AscendAttentionState

        if not reuse_target_tables:
            raise ValueError("The device fallback probe requires --reuse-target-tables")
        host_table = tables[0].cpu()
        block_table = SimpleNamespace(
            get_device_tensor=lambda rows: tables[0, :rows],
            num_blocks_per_row=torch.full((batch,), 2, dtype=torch.int32).numpy(),
        )
        phases = set()
        proposer.runner.input_batch.block_table = [block_table]
        proposer.runner._trace_dflash = lambda phase, **fields: phases.add(phase)
        proposer.reuse_target_block_tables = True
        proposer._full_draft_hidden = inputs.hidden
        proposer._context_capacity = aligned
        proposer._positions_in = torch.zeros_like(inputs.positions)
        proposer._context_out = inputs.context
        proposer._host_tables = lambda rows: [host_table[:rows]]
        proposer.store_context_on_skip = False
        proposer.use_cuda_graph = True
        proposer.max_model_len = 256

        def store_context(hidden, positions, slots):
            proposer.model.precompute_and_store_context_kv(hidden, positions, slots)

        def forward(_, mode, descriptor, *, device_prepare):
            assert mode == CUDAGraphMode.NONE and descriptor is None
            rotary.query_tables = None if device_prepare else rope_tables
            proposer._capture_full_draft = device_prepare
            try:
                return proposer._run_merged_draft(count)
            finally:
                rotary.query_tables = None

        # Use the real propose path with toy attention and weights, minus the
        # service's forward context, which this model fixture does not consume.
        proposer._store_context = store_context
        proposer._forward = forward
        cad = SimpleNamespace(num_reqs=batch, num_actual_tokens=count, query_start_loc=inputs.offsets,
                              query_start_loc_cpu=inputs.offsets.cpu(), is_prefilling=None,
                              attn_state=AscendAttentionState.SpecDecoding)
        spec = SimpleNamespace(num_draft_tokens=[k] * batch)
        assert proposer.can_propose_device_draft(None, cad, spec)
        target_ids = torch.zeros(count, **options)
        hidden = inputs.hidden.clone()

        def run(device_prepare):
            proposer.fuse_sampled_prepare = device_prepare and fuse_sampled_prepare
            inputs.table_counts = table_counts if device_prepare else None
            extra = {"sampled_token_ids_gpu": sampled} if device_prepare else {}
            return proposer._propose(k, target_ids, pos, hidden, anchor, None, cad, None, None, rejected, **extra)

        for seed in (0, 1):
            set_input(seed)
            sampled = inputs.sampled.clone()
            pos = inputs.positions[:count].clone()
            anchor, rejected = accepted_draft_anchor(sampled, vocab)
            phases.clear()
            expected_tokens = run(False).cpu()
            assert "draft_prepare_readback_end" in phases
            key.zero_()
            value.zero_()
            phases.clear()
            assert_tensors((run(True),), (expected_tokens,))
            assert "draft_device_prepare" in phases and "draft_prepare_readback_end" not in phases
        return {"legacy": measure(lambda: run(False), repeats), "device_prepare": measure(lambda: run(True), repeats),
                "bitwise": True}

    def update():
        set_input(1)
        snapshot()

    set_input(0)
    snapshot()
    return capture(graph_body, check, update, repeats)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--suite", choices=("mask", "selector", "pipeline", "sampled_prepare"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-target-tables", action="store_true", help="Compare device table reuse with host tables")
    parser.add_argument("--fuse-sampled-prepare", action="store_true", help="Test the fused prepare in the full pipeline")
    parser.add_argument("--eager-fallback", action="store_true", help="Compare the device and host fallback paths")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--k", type=int, choices=range(1, 8), nargs="+", default=[5, 7])
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.ops.load_library(str(args.library.resolve(strict=True)))
    probe = {"mask": probe_mask, "selector": probe_selector, "pipeline": probe_pipeline,
             "sampled_prepare": probe_sampled_prepare}[args.suite]
    if args.reuse_target_tables or args.fuse_sampled_prepare or args.eager_fallback:
        if args.suite != "pipeline":
            parser.error("--reuse-target-tables and --fuse-sampled-prepare require --suite pipeline")
        from functools import partial

        probe = partial(probe, reuse_target_tables=args.reuse_target_tables,
                        fuse_sampled_prepare=args.fuse_sampled_prepare, eager_fallback=args.eager_fallback)
    report = {
        "suite": args.suite, "batch": args.batch, "device": torch.npu.get_device_name(device),
        "reuse_target_tables": args.reuse_target_tables, "fuse_sampled_prepare": args.fuse_sampled_prepare,
        "eager_fallback": args.eager_fallback, "cases": {},
    }
    for k in args.k:
        print(f"Capturing {args.suite} B={args.batch} K={k}", flush=True)
        report["cases"][k] = probe(args.batch, k, device, args.repeats)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
