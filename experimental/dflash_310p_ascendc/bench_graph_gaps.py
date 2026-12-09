# SPDX-License-Identifier: Apache-2.0
"""Compare fixed-shape device handoffs with MRv1 DFlash host round trips on 310P."""

import argparse
import json
import statistics
import time
import traceback
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401

from .reference import LANES, QUERY_FIELDS, prepare_reference

INFO = QUERY_FIELDS - 1
MASK_ID = 248077


def measure(call, repeats):
    for _ in range(5):
        call()
    torch.npu.synchronize()
    submit, wall = [], []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        call()
        launch_end = time.perf_counter_ns()
        torch.npu.synchronize()
        end = time.perf_counter_ns()
        submit.append((launch_end - start) / 1e3)
        wall.append((end - start) / 1e3)
    return {"host_call_p50_us": statistics.median(submit), "sync_wall_p50_us": statistics.median(wall)}


def capture(call, check, update, repeats):
    call()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = call()
    graph.replay()
    torch.npu.synchronize()
    check(result)
    update()
    graph.replay()
    torch.npu.synchronize()
    check(result)
    timing = measure(graph.replay, repeats)
    # Independently measure CPU submission cost with more than one replay in flight.
    start = time.perf_counter_ns()
    for _ in range(repeats):
        graph.replay()
    submitted = time.perf_counter_ns()
    torch.npu.synchronize()
    end = time.perf_counter_ns()
    timing.update(
        queued_submit_mean_us=(submitted - start) / (1e3 * repeats),
        queued_wall_mean_us=(end - start) / (1e3 * repeats),
        dynamic_replay_bitwise=True,
    )
    return timing


def assert_tensors(actual, expected):
    assert len(actual) == len(expected)
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value.cpu(), reference.cpu(), rtol=0, atol=0)


def greedy_inputs(batch, k, seed):
    draft = torch.arange(batch * k, dtype=torch.int32).reshape(batch, k) + 123
    matches = (torch.arange(batch) + seed) % (k + 1)
    target = torch.cat((draft.clone(), torch.arange(batch, dtype=torch.int32)[:, None] + 8000), 1)
    for row, accepted in enumerate(matches):
        if accepted < k:
            target[row, accepted] += 20000
    emitted = target.clone()
    emitted[torch.arange(k + 1)[None, :] > matches[:, None]] = -1
    next_ids = target[torch.arange(batch), matches]
    return draft, target, (emitted, (matches + 1).int(), (k - matches).int(), next_ids)


def target_sampler_case(batch, k, device, args, report):
    """Compare the full uniform target sampler with the 310P legacy sampler."""
    from vllm.v1.sample.logits_processor import LogitsProcessors
    from vllm.v1.sample.metadata import SamplingMetadata
    from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

    from vllm_ascend._310p.dflash_handoff import uniform_greedy_from_logits
    from vllm_ascend._310p.sample.rejection_sampler import AscendRejectionSampler310
    from vllm_ascend._310p.sample.sampler import AscendSampler310
    from vllm_ascend.ascend_config import RejectionSamplerConfig

    host_draft, target, expected = greedy_inputs(batch, k, 0)
    vocab_size = args.vocab_size
    if target.max().item() + 1 >= vocab_size:
        raise ValueError("vocab is too small for the fixture")
    report["vocab_size"] = vocab_size
    report["dtype"] = "float16"
    width = k + 1
    logits = torch.full((batch * width, vocab_size), -7, dtype=torch.float16, device=device)
    metadata = SpecDecodeMetadata.make_dummy(host_draft.tolist(), device=device)
    # The dummy builder initializes gather indices to zero. Populate the
    # reference sampler's actual target/bonus column mappings for uniform K.
    row_indices = torch.arange(batch * width, dtype=torch.int32, device=device).reshape(batch, width)
    metadata.target_logits_indices.copy_(row_indices[:, :-1].reshape(-1))
    metadata.bonus_logits_indices.copy_(row_indices[:, -1])
    lanes = torch.arange(width, dtype=torch.int32, device=device)
    sampling = SamplingMetadata(
        temperature=None, all_greedy=True, all_random=False, top_p=None, top_k=None, generators={},
        max_num_logprobs=None, no_penalties=True, prompt_token_ids=None,
        frequency_penalties=torch.empty(0), presence_penalties=torch.empty(0), repetition_penalties=torch.empty(0),
        output_token_ids=[], allowed_token_ids_mask=None, bad_words_token_ids={}, logitsprocs=LogitsProcessors(),
    )
    sampler = AscendRejectionSampler310(AscendSampler310())

    def set_logits(values):
        logits.fill_(-7)
        columns = values.reshape(-1, 1).long().to(device)
        logits.scatter_(1, columns, 5.0)
        # Compete with an equal logit at a larger ID to verify tie ordering.
        logits[:, -1].fill_(5.0)

    def direct():
        result = sampler.try_uniform_greedy(metadata, logits, sampling, lanes, vocab_size)
        assert result is not None and result.logprobs_tensors is None
        return result.sampled_token_ids

    def legacy():
        return sampler(metadata, None, logits, sampling).sampled_token_ids

    def check(result):
        assert_tensors((result,), expected[:1])

    def update():
        nonlocal expected
        _, new_target, expected = greedy_inputs(batch, k, 1)
        set_logits(new_target)

    set_logits(target)
    check(direct())
    if not args.fixed_only:
        default_config = SimpleNamespace(rejection_sampler_config=RejectionSamplerConfig())
        with patch("vllm_ascend.sample.rejection_sampler.get_ascend_config", return_value=default_config):
            check(legacy())
            report["legacy"] = measure(legacy, args.repeats)
    report["uniform_greedy"] = measure(direct, args.repeats)
    if args.graph:
        report["uniform_greedy_graph"] = capture(
            lambda: uniform_greedy_from_logits(logits, metadata.draft_token_ids, lanes), check, update, args.repeats
        )
    assert sampler.try_uniform_greedy(metadata, logits, sampling, lanes, vocab_size - 1) is None
    sampling.max_num_logprobs = 0
    assert sampler.try_uniform_greedy(metadata, logits, sampling, lanes, vocab_size) is None


def greedy_case(batch, k, device, args, report):
    host_draft, host_target, expected = greedy_inputs(batch, k, 0)
    draft, target = host_draft.to(device), host_target.to(device)
    lane = torch.arange(k + 1, dtype=torch.int32).view(1, -1).to(device)
    cumulative = (torch.arange(1, batch + 1, dtype=torch.int64) * k).to(device)
    output = torch.empty_like(target)
    bonus = torch.empty_like(target[:, :1])
    argmax = torch.empty_like(draft)

    def legacy():
        from vllm_ascend.sample.rejection_sampler import rejection_greedy_sample_pytorch

        argmax.copy_(target[:, :k])
        bonus.copy_(target[:, k:])
        output.fill_(-1)
        rejection_greedy_sample_pytorch(
            output, cumulative, draft.view(-1), argmax.view(-1), bonus, [k] * batch, k
        )
        return output

    def fixed():
        mismatch = draft != target[:, :k]
        first = torch.where(mismatch, lane[:, :k], k).amin(dim=1)
        count = first + 1
        emitted = torch.where(lane < count[:, None], target, -1)
        # A reduction selects a single positive token without a dynamic index.
        next_ids = torch.where(lane == first[:, None], target, 0).sum(dim=1, dtype=torch.int32)
        return emitted, count, k - first, next_ids

    def bookkeeping():
        rows = legacy().cpu().tolist()
        return [[token for token in row if token != -1] for row in rows]

    def check(result):
        assert_tensors(result, expected)

    def update():
        nonlocal expected
        new_draft, new_target, expected = greedy_inputs(batch, k, 1)
        draft.copy_(new_draft.to(device))
        target.copy_(new_target.to(device))

    if not args.fixed_only:
        assert_tensors((legacy(),), expected[:1])
        report["legacy_rejection_only"] = measure(legacy, args.repeats)
        report["legacy_with_output_d2h_and_parse"] = measure(bookkeeping, args.repeats)
    check(fixed())
    report["fixed_shape_eager"] = measure(fixed, args.repeats)
    report["bitwise_eager"] = True
    if args.graph:
        report["fixed_shape_graph"] = capture(fixed, check, update, args.repeats)


class MetadataCase:
    page = 128
    table_width = 40
    window = 4096
    max_len = page * table_width

    def __init__(self, batch, k, device):
        self.batch, self.k, self.width = batch, k, k + 1
        self.device = device
        capacity = (batch * self.width + LANES - 1) // LANES * LANES
        self.query = torch.empty((2, batch, QUERY_FIELDS, LANES), dtype=torch.int32, device=device)
        self.context = torch.empty((2, 2, capacity), dtype=torch.int32, device=device)
        self.columns = torch.arange(self.table_width, dtype=torch.int32).view(1, -1).to(device)
        self.tables_host = (torch.arange(2 * batch * self.table_width, dtype=torch.int32) + 1).reshape(
            2, batch, self.table_width
        )
        self.group_info = torch.tensor([[self.page, int(self.tables_host.numel()) + 1] + [0] * 6] * 2)
        host_req, host_pos = self.inputs(0)
        self.request = host_req.to(device)
        self.position = host_pos.to(device)
        self.tables = self.tables_host.to(device)
        self.groups = self.group_info.int().to(device)
        self.metadata = self.cpu_reference(host_req, host_pos)

    def inputs(self, seed):
        # Includes both regular decode contexts and sliding-window truncation.
        req = []
        positions = []
        for row in range(self.batch):
            begin = len(positions)
            anchor = (1930 if row % 2 == 0 else 4370) + (row + 5 * seed) % 64
            positions.extend(range(anchor, anchor + self.width))
            req.append([begin, len(positions), (row + seed) % self.k, 400 + row + seed, 0, 0, 0, 0])
        positions.extend([0] * (self.context.shape[-1] - len(positions)))
        return torch.tensor(req, dtype=torch.int32), torch.tensor(positions, dtype=torch.int32)

    def cpu_reference(self, req, pos):
        queries, _ = prepare_reference(
            req.tolist(), pos.tolist(), self.tables_host.tolist(), self.group_info.tolist(),
            self.k, self.max_len, MASK_ID, False,
        )
        return self.pack_cpu(torch.tensor(queries, dtype=torch.int32))

    def prepare(self):
        torch.ops.dflash_310p.prepare_(
            self.request, self.position, self.tables, self.groups,
            self.query, self.context, self.k, self.max_len, MASK_ID, False,
        )

    def pack_cpu(self, query):
        from vllm_ascend._310p.dflash_config import retained_page_range

        result = []
        for group, window in enumerate((None, self.window)):
            lengths = query[group, :, INFO, 2].contiguous()
            # .contiguous() can alias a B1 input. Preserve the prepared tensor.
            lengths = lengths.clone()
            table = self.tables_host[group].clone()
            for row, length in enumerate(lengths.tolist()):
                start, stop = retained_page_range(length, self.width, self.page, window)
                kept = table[row, start:stop].clone()
                if torch.any(kept <= 0) or torch.any(kept > self.tables_host.numel()):
                    raise ValueError("invalid visible KV page")
                table[row].zero_()
                table[row, : stop - start].copy_(kept)
                lengths[row] -= start * self.page
            ids = query[group, :, :3, : self.width].contiguous()
            samples = query[group, :, 3, : self.k].contiguous()
            result.extend((ids, samples, lengths, table))
        return tuple(result)

    def roundtrip(self):
        # The input tables are already resident on both sides. This only
        # measures the prepare readback and restaging portion of _prepare/_stage.
        self.prepare()
        host = self.query.cpu()
        if torch.any(host[:, :, INFO, 3] != 0):
            raise ValueError("invalid prepare metadata")
        return tuple(value.to(self.device) for value in self.pack_cpu(host))

    def device_pack(self):
        self.prepare()
        result = []
        for group, window in enumerate((None, self.window)):
            lengths = self.query[group, :, INFO, 2].contiguous()
            if window is None:
                start = torch.zeros_like(lengths)
            else:
                first_token = (lengths - self.width - window + 1).clamp_min(0)
                start = torch.div(first_token, self.page, rounding_mode="floor")
            stop = torch.div(lengths + self.page - 1, self.page, rounding_mode="floor")
            page = start[:, None] + self.columns
            table = torch.gather(self.tables[group], 1, page.clamp_max(self.table_width - 1).long())
            table = torch.where(page < stop[:, None], table, 0)
            ids = self.query[group, :, :3, : self.width].contiguous()
            samples = self.query[group, :, 3, : self.k].contiguous()
            result.extend((ids, samples, lengths - start * self.page, table))
        return tuple(result)

    def check(self, result):
        assert_tensors(result, self.metadata)
        assert not self.query[:, :, INFO, 3].cpu().any()

    def update(self):
        req, pos = self.inputs(1)
        self.request.copy_(req.to(self.device))
        self.position.copy_(pos.to(self.device))
        self.metadata = self.cpu_reference(req, pos)


def metadata_case(batch, k, device, args, report):
    case = MetadataCase(batch, k, device)
    case.check(case.roundtrip())
    case.check(case.device_pack())
    report["prepare_readback_cpu_pack_h2d"] = measure(case.roundtrip, args.repeats)
    report["device_pack_eager"] = measure(case.device_pack, args.repeats)
    report["query_readback_bytes"] = case.query.numel() * case.query.element_size()
    report["bitwise_eager"] = True
    if args.graph:
        report["device_pack_graph"] = capture(case.device_pack, case.check, case.update, args.repeats)


def mask_case(batch, k, device, args, report):
    from vllm_ascend._310p.attention.dflash_splitfuse import DFlashSplitFuse310

    case = MetadataCase(batch, k, device)
    width = k + 1
    attention = DFlashSplitFuse310(
        rows=batch, query_width=width, table_width=case.table_width,
        page_size=case.page, device=device, causal=True, window=case.window,
    )
    lengths, tables = case.metadata[-2:]
    lengths = lengths.to(device)
    tables = tables.to(device)

    def refresh():
        attention.refresh(lengths, tables)
        return attention.mask

    report["splitfuse_refresh_eager"] = measure(refresh, args.repeats)
    if args.graph:
        # Refresh has an explicit capture guard. Probe the same inner masks
        # separately to identify the first unsupported backend operation.
        from vllm_ascend._310p.attention.dflash_splitfuse import draft_additive_mask

        def mask_inner():
            mask = draft_additive_mask(
                lengths, attention._columns, attention._query_offsets, causal=True, window=case.window
            )
            return attention._as_nz(mask)

        first = refresh().cpu()
        ref = [first]

        def change():
            lengths.copy_(torch.full((batch,), 3003, dtype=torch.int32).to(device))
            ref[0] = refresh().cpu()

        report["splitfuse_mask_inner_graph"] = capture(
            mask_inner, lambda result: assert_tensors((result,), ref), change, args.repeats
        )


def draft_return_case(batch, k, device, args, report):
    """Two proxy forwards connected by the draft-to-next-target handoff."""
    hidden_size, vocab, page, table_width = 2048, 128, 128, 40
    width = k + 1
    generator = torch.Generator().manual_seed(3105)

    def weights(*size):
        return (torch.randn(size, generator=generator) * 0.03125).half().to(device)

    draft_input = weights(batch * k, hidden_size)
    draft_weight = weights(hidden_size, vocab)
    target_weight = weights(hidden_size, vocab)
    embedding = weights(vocab, hidden_size)
    next_start = (1950 + torch.arange(batch, dtype=torch.int32) % 97)
    next_anchor = (23 + torch.arange(batch, dtype=torch.int32)) % vocab
    host_table = (1 + torch.arange(batch * table_width, dtype=torch.int32)).reshape(batch, table_width)
    lane_cpu = torch.arange(width, dtype=torch.int32)[None, :]
    lane = lane_cpu.to(device)
    starts, anchor, table = (tensor.to(device) for tensor in (next_start, next_anchor, host_table))
    target_ids = torch.empty((batch, width), dtype=torch.int32, device=device)
    target_pos = torch.empty_like(target_ids)
    target_slots = torch.empty_like(target_ids)

    def draft_forward():
        return draft_input @ draft_weight

    def target_forward():
        hidden = embedding.index_select(0, target_ids.view(-1))
        return hidden @ target_weight

    def graph_of(fn):
        fn()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            result = fn()
        return graph, result

    draft_graph, draft_logits = graph_of(draft_forward)
    draft_graph.replay()
    torch.npu.synchronize()

    def token_ids():
        return draft_logits.argmax(dim=-1).view(batch, k).int()

    def host_handoff():
        # Match the payload round trip; scheduler RPC and admission excluded.
        drafts = token_ids().cpu().tolist()
        ids = torch.tensor(
            [[token, *row] for token, row in zip(next_anchor.tolist(), drafts)], dtype=torch.int32
        )
        pos = next_start[:, None] + lane_cpu
        pages = torch.gather(host_table, 1, (pos // page).long())
        slots = pages * page + pos % page
        for buffer, source in zip((target_ids, target_pos, target_slots), (ids, pos, slots)):
            buffer.copy_(source.to(device))
        return target_ids, target_pos, target_slots

    def npu_handoff():
        ids = torch.cat((anchor[:, None], token_ids()), dim=1)
        pos = starts[:, None] + lane
        columns = torch.div(pos, page, rounding_mode="floor")
        pages = torch.gather(table, 1, columns.long())
        slots = pages * page + pos - page * columns
        for buffer, source in zip((target_ids, target_pos, target_slots), (ids, pos, slots)):
            buffer.copy_(source)
        return target_ids, target_pos, target_slots

    expected = tuple(buffer.cpu().clone() for buffer in host_handoff())
    assert_tensors(npu_handoff(), expected)
    report["bitwise_eager"] = True
    report["draft_d2h_cpu_pack_h2d"] = measure(host_handoff, args.repeats)
    report["device_handoff_eager"] = measure(npu_handoff, args.repeats)
    report["draft_d2h_bytes"] = batch * k * target_ids.element_size()
    if not args.graph:
        return

    stage_graph, _ = graph_of(npu_handoff)
    target_graph, target_output = graph_of(target_forward)

    def host_chain():
        draft_graph.replay()
        host_handoff()
        torch.npu.current_stream().synchronize()
        target_graph.replay()

    def device_chain():
        # Three ordered replays use fixed-address tensors on the same stream.
        draft_graph.replay()
        stage_graph.replay()
        target_graph.replay()

    for iteration in range(2):
        if iteration:
            draft_input.copy_(weights(batch * k, hidden_size))
            next_start.add_(17)
            starts.copy_(next_start.to(device))
        host_chain()
        expected = tuple(t.cpu().clone() for t in (target_ids, target_pos, target_slots, target_output))
        for tensor in (target_ids, target_pos, target_slots, target_output):
            tensor.zero_()
        device_chain()
        assert_tensors((target_ids, target_pos, target_slots, target_output), expected)
    report["payload_only_graph_replay"] = measure(stage_graph.replay, args.repeats)
    report["proxy_two_forwards_host_handoff"] = measure(host_chain, args.repeats)
    report["proxy_two_forwards_device_handoff"] = measure(device_chain, args.repeats)
    report["dynamic_replay_bitwise"] = True


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("greedy", "metadata", "mask", "draft_return", "target_sampler"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, choices=(1, 16, 48), default=48)
    parser.add_argument("--k", type=int, choices=(5, 7), default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--vocab-size", type=int, default=248320)
    parser.add_argument("--fixed-only", action="store_true", help="For greedy, skip current sampler timing")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats <= 1:
        parser.error("--repeats must exceed one")
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.set_compile_mode(jit_compile=False)
    report = {
        "suite": args.suite, "batch": args.batch, "k": args.k, "device": torch.npu.get_device_name(device),
        "graph_requested": args.graph, "repeats": args.repeats,
        "versions": {name: metadata.version(name) for name in ("torch", "torch-npu", "vllm", "vllm-ascend")},
    }
    try:
        if args.suite in ("metadata", "mask"):
            if not args.library or not args.library.is_file():
                raise ValueError("metadata probes require --library pointing to the DFlash prepare binding")
            torch.ops.load_library(str(args.library.resolve()))
        cases = {
            "greedy": greedy_case,
            "target_sampler": target_sampler_case,
            "metadata": metadata_case,
            "mask": mask_case,
            "draft_return": draft_return_case,
        }
        cases[args.suite](args.batch, args.k, device, args, report)
        report["status"] = "PASSED"
    except Exception:
        report["status"] = "FAILED"
        report["traceback"] = traceback.format_exc()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if report["status"] != "PASSED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
