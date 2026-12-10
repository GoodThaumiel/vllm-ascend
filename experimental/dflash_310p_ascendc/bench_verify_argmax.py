# SPDX-License-Identifier: Apache-2.0
"""Compare full-logits and shard-winner HCCL gathers on a TP2 310P worker pair."""

import argparse
import json
import os
import statistics
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu
from vllm.model_executor.layers import logits_processor

from experimental.gmm_310p_ascendc.bench_decode_graph import paired_graph_p50
from vllm_ascend._310p.dflash_handoff import (
    uniform_greedy_from_logits,
    uniform_greedy_verify,
    vocab_parallel_greedy_ids,
)


def gather_columns(tensor):
    """Use the same concatenated gather and layout as the vLLM communicator."""
    rows, columns = tensor.shape
    gathered = torch.empty(2 * rows, columns, dtype=tensor.dtype, device=tensor.device)
    dist.all_gather_into_tensor(gathered, tensor)
    return gathered.view(2, rows, columns).transpose(0, 1).reshape(rows, 2 * columns)


def local_winner(logits, use_argmax):
    if use_argmax:
        indices = logits.argmax(dim=-1)
        return logits.gather(1, indices[:, None]).squeeze(1), indices
    return logits.max(dim=-1)


def stock_shard_winner(logits, rank, shard_vocab, padding, gather):
    """Use the service reducer with synthetic output from the local LM head."""
    processor = SimpleNamespace(scale=1, soft_cap=None, _apply_head=lambda *_: logits)
    shard = SimpleNamespace(num_org_vocab_padding=padding, org_vocab_start_index=rank * shard_vocab)
    head = SimpleNamespace(tp_size=2, shard_indices=shard)
    with patch.object(logits_processor, "tensor_model_parallel_all_gather", side_effect=gather):
        return logits_processor.LogitsProcessor.get_top_tokens(processor, head, logits)


def test_layout(logits, rank):
    """Place equal scores, infinities and NaNs at known local vocabulary indices."""
    logits[:8].fill_(-4)
    logits[0, 1 + rank] = 8  # Tie between ranks.
    logits[1, :2] = 8 if rank == 0 else 2  # Tie inside a rank.
    logits[2, 3] = 8 if rank == 1 else 2
    logits[3].fill_(-float("inf"))
    logits[4, :2] = float("inf")
    logits[5, 2] = float("nan") if rank == 1 else 2
    logits[6, 1 + rank] = float("nan")
    logits[7, :2] = float("nan") if rank == 0 else 2


def check_rejection(targets, full, batch, k):
    lanes = torch.arange(k + 1, dtype=torch.int32, device=full.device)
    target = full.argmax(dim=-1).to(torch.int32).reshape(batch, k + 1)
    drafts = target[:, :-1].clone()
    exhausted = torch.arange(batch, device=full.device) % (k + 1)
    drafts[exhausted[:, None] == lanes[:-1]] += 1
    expected = uniform_greedy_from_logits(full, drafts.flatten(), lanes)
    actual = uniform_greedy_verify(targets.to(torch.int32).reshape_as(target), drafts, lanes)
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@torch.inference_mode()
def run_local(args):
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(310)
    rows = args.batch * (args.k + 1)
    full = torch.randn(rows, 2 * args.shard_vocab, dtype=torch.float16, device=device)
    shards = [shard.contiguous() for shard in full.chunk(2, dim=-1)]
    for rank, shard in enumerate(shards):
        test_layout(shard, rank)
    if args.tail_padding:
        shards[1][:, -args.tail_padding:] = 30
    full = torch.cat(shards, dim=-1)[:, : 2 * args.shard_vocab - args.tail_padding]
    valid = [shards[0], shards[1][:, : args.shard_vocab - args.tail_padding]]

    def simulated_reduce(entries):
        left_val, left_id = entries[0]
        right_val, right_id = entries[1]
        return (torch.stack((left_val, right_val), dim=-1).argmax(dim=-1), left_id, right_id)

    expected = full.argmax(dim=-1).cpu()
    # Keep the out-of-range return value visible if the native reduction fails
    # on an all-negative-infinity row.
    print(f"full argmax edge cases: {expected[:8].tolist()}", flush=True)
    for use_argmax in (False, True):
        local = [local_winner(shard, use_argmax) for shard in valid]
        winning_rank, left, right = simulated_reduce(local)
        actual = torch.where(winning_rank == 0, left, right + args.shard_vocab)
        print(f"use_argmax={use_argmax}, local indices: {left[:8].cpu().tolist()} {right[:8].cpu().tolist()}",
              flush=True)
        print(f"use_argmax={use_argmax}, merged: {actual[:8].cpu().tolist()}", flush=True)

    def peer_gather(rank, use_argmax):
        other_rank = 1 - rank
        other_value, other_id = local_winner(valid[other_rank], use_argmax)
        other = torch.stack((other_value.float(), (other_id + other_rank * args.shard_vocab).float()), dim=-1)

        def gather(pair, dim=-1):
            return torch.cat((pair, other) if rank == 0 else (other, pair), dim=dim)

        return gather

    stock_exact = True
    for rank in range(2):
        ids = stock_shard_winner(
            shards[rank], rank, args.shard_vocab, rank * args.tail_padding, peer_gather(rank, False)
        )
        actual = ids.cpu()
        print(f"stock rank {rank}: {actual[:8].tolist()}", flush=True)
        stock_exact &= torch.equal(actual, expected)
        corrected = vocab_parallel_greedy_ids(
            shards[rank], rank * args.shard_vocab, rank * args.tail_padding, peer_gather(rank, True)
        )
        torch.testing.assert_close(corrected.cpu().long(), expected, atol=0, rtol=0)
        check_rejection(corrected, full, args.batch, args.k)

    peer = peer_gather(1, True)

    methods = {
        "full_argmax": lambda: full.argmax(dim=-1),
        "one_shard_max": lambda: local_winner(valid[1], False),
        "one_shard_argmax_gather": lambda: local_winner(valid[1], True),
        "one_shard_plus_simulated_collective": lambda: vocab_parallel_greedy_ids(
            shards[1], args.shard_vocab, args.tail_padding, peer
        ),
    }
    report = {
        "scope": "single_device_no_collectives", "torch_npu": torch_npu.__version__,
        "device": torch.npu.get_device_name(device), "shard_shape": list(shards[0].shape),
        "tail_padding": args.tail_padding, "stock_reducer_matches_full_verify": stock_exact,
        "service_reducer_matches_full_verify": True,
        "full_edge_token_ids": expected[:8].tolist(),
        "event_p50_ms": paired_graph_p50(methods, args.repeats),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


@torch.inference_mode()
def run(args):
    rank = int(os.environ["RANK"])
    torch.set_num_threads(1)
    device = torch.device("cpu" if args.gloo else f"npu:{os.environ['LOCAL_RANK']}")
    if not args.gloo:
        torch.npu.set_device(device)
        torch.npu.set_compile_mode(jit_compile=False)
    backend = "gloo" if args.gloo else "hccl"
    dist.init_process_group(backend, timeout=timedelta(seconds=30))
    try:
        tiny = torch.full((1, 1), rank, dtype=torch.float32, device=device)
        assert gather_columns(tiny).cpu().tolist() == [[0, 1]]
        print(f"rank {rank}: {backend} AllGather ready", flush=True)
        rows = args.batch * (args.k + 1)
        logits = torch.empty(rows, args.shard_vocab, dtype=torch.float16, device=device)
        valid = logits[:, : args.shard_vocab - rank * args.tail_padding]

        def prepare(seed):
            torch.manual_seed(seed + rank)
            logits.normal_()
            test_layout(logits, rank)
            if args.tail_padding and rank == 1:
                logits[:, -args.tail_padding :] = 30

        def full_logits():
            return gather_columns(logits)[:, : 2 * args.shard_vocab - args.tail_padding]

        def full():
            return full_logits().argmax(dim=-1)

        def winner(use_argmax):
            values, indices = local_winner(valid, use_argmax)
            pair = torch.stack((values.float(), (indices + rank * args.shard_vocab).float()), dim=-1)
            pairs = gather_columns(pair).view(rows, 2, 2)
            winning_rank = pairs[:, :, 0].argmax(dim=-1, keepdim=True)
            return pairs[:, :, 1].gather(dim=-1, index=winning_rank).squeeze(-1).long()

        def stock():
            return stock_shard_winner(logits, rank, args.shard_vocab, rank * args.tail_padding,
                                      lambda tensor, dim: gather_columns(tensor))

        def service():
            return vocab_parallel_greedy_ids(logits, rank * args.shard_vocab, rank * args.tail_padding, gather_columns)

        functions = {"full": full, "service": service}
        prepare(310)
        eager_reference = full().cpu()
        assert eager_reference[:4].tolist() == [1, 0, args.shard_vocab + 3, 0]
        for name, func in functions.items():
            torch.testing.assert_close(func().cpu().long(), eager_reference, rtol=0, atol=0, msg=name)
        diagnostics = {"stock": stock, "shard_max": lambda: winner(False), "shard_argmax": lambda: winner(True)}

        report = {
            "rank": rank, "backend": backend, "device": "CPU" if args.gloo else torch.npu.get_device_name(device),
            "torch_npu": torch_npu.__version__,
            "batch": args.batch, "k": args.k, "local_logits_shape": list(logits.shape),
            "tail_padding": args.tail_padding, "matches_eager_full": True, "timing": {},
            "allgather_input_bytes_per_rank": {"full": logits.numel() * 2, "shard_winner": rows * 8},
            "diagnostic_matches": {name: torch.equal(fn().cpu(), eager_reference) for name, fn in diagnostics.items()},
        }
        for seed in (312, 313):
            prepare(seed)
            reference = full_logits()
            ids = service()
            torch.testing.assert_close(ids.cpu().long(), reference.argmax(dim=-1).cpu(), atol=0, rtol=0)
            check_rejection(ids, reference, args.batch, args.k)
        report["service_reducer_matches_full_verify"] = True
        if args.gloo:
            args.output.with_suffix(f".rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)
            return
        for mode in ("eager", "graph") if args.graph else ("eager",):
            timings = {}
            submit = functions
            if mode == "graph":
                graphs = {}
                for name, func in functions.items():
                    torch.npu.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph):
                        output = func()
                    graphs[name] = graph, output
                prepare(311)
                eager_reference = full().cpu()
                for name, (graph, output) in graphs.items():
                    graph.replay()
                    torch.testing.assert_close(output.cpu().long(), eager_reference, rtol=0, atol=0, msg=name)
                submit = {name: graph.replay for name, (graph, _) in graphs.items()}
                report["matches_graph_replay_full"] = True
            begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            for iteration in range(args.repeats + 3):
                order = submit if iteration % 2 == 0 else reversed(submit)
                for name in order:
                    start = time.perf_counter()
                    begin.record()
                    submit[name]()
                    end.record()
                    end.synchronize()
                    if iteration >= 3:
                        timings.setdefault(name, []).append((begin.elapsed_time(end), (time.perf_counter() - start) * 1e3))
            report["timing"][mode] = {}
            for name, samples in timings.items():
                events, host = zip(*samples)
                report["timing"][mode][name] = {
                    "event_p50_ms": statistics.median(events), "host_p50_ms": statistics.median(host),
                }
            args.output.with_suffix(f".rank{rank}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--shard-vocab", type=int, default=124160)
    parser.add_argument("--tail-padding", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--local", action="store_true", help="Measure only rank-local reductions on one device")
    parser.add_argument("--gloo", action="store_true", help="Check the two-rank protocol on CPU")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        (not args.local and os.environ.get("WORLD_SIZE") != "2")
        or args.k < 1
        or args.batch * (args.k + 1) < 8
        or args.repeats < 1
        or not 0 <= args.tail_padding <= args.shard_vocab - 4
        or 2 * args.shard_vocab > (1 << 24)
        or (args.gloo and (args.local or args.graph))
    ):
        parser.error("Requires TP2 or --local, four valid columns/rank, eight rows, and FP32-exact token IDs")
    (run_local if args.local else run)(args)
