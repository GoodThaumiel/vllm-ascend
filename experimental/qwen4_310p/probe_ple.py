# SPDX-License-Identifier: Apache-2.0
"""PLE ablations inside a four-layer forward, or in isolation.

B = two calls (decode prefix plus prompt); F = fused segmented kernel.
L = early CPU lookup; D = L plus H2D on a separate stream.
G = capture the PLE compute segment including history writes. S is the
same dynamic-slot path in eager, C additionally includes graph input copies.
All combinations reuse the same initial history, slots and weights.
"""

import json
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from unittest.mock import patch

import torch
from profile_window import sample
from vllm.distributed import tensor_model_parallel_all_reduce


def slots_for(step, device, batch=False):
    if batch == "F":
        return torch.tensor(
            [[r.start, r.end, r.slot, int(r.past > 0), 0, 0, 0, 0] for r in step.rows], dtype=torch.int32, device="cpu"
        ).to(device, non_blocking=True)
    return torch.tensor([r.slot for r in step.rows], device="cpu", dtype=torch.long).to(device, non_blocking=True)


def staged_conv(layer, gated, normalized, taps, step, slots, batch):
    # Static lengths, dynamic slots. In the mixed proxy the first rows are
    # warm single-token decodes and the last row starts a fresh prompt.
    if batch == "F":
        return torch.ops.qwen4_310p.ple_batch(normalized, gated, taps, layer.history, slots)
    previous = layer.history.index_select(0, slots)
    count = len(step.rows) - 1 if batch else 0
    outputs, updates = [], []
    if count:
        windows = torch.cat((previous[:count], normalized[:count, None]), dim=1)
        outputs.append(torch.ops.qwen4_310p.ple_conv(windows.flatten(0, 1), taps, True))
        updates.append(windows[:, 1:].contiguous())
    for i in range(count, len(step.rows)):
        r = step.rows[i]
        history = previous[i] if r.past else torch.zeros_like(previous[i])
        inputs = torch.cat((history, normalized[r.start : r.end]))
        outputs.append(torch.ops.qwen4_310p.ple_conv(inputs, taps))
        updates.append(inputs[-9:].unsqueeze(0))
    layer.history.index_copy_(0, slots, torch.cat(updates) if len(updates) > 1 else updates[0])
    return gated + (torch.cat(outputs) if len(outputs) > 1 else outputs[0])


class Piece:
    def __init__(self, layer, step, hidden, embedded, batch):
        self.x = hidden.clone()
        self.e = embedded.clone()
        self.slots = slots_for(step, hidden.device, batch)

        def invoke():
            return staged_conv(layer, *layer.project_gate(self.x, self.e), step, self.slots, batch)

        self.invoke = invoke
        invoke()
        torch.npu.synchronize()
        before = torch.npu.memory_allocated()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph, stream=torch.npu.current_stream()):
            self.y = invoke()
        print("CAPTURE", len(hidden), batch, torch.npu.memory_allocated() - before, flush=True)

    def replay(self, x, e, slots, *, eager=False):
        self.x.copy_(x)
        self.e.copy_(e)
        self.slots.copy_(slots)
        if eager:
            return self.invoke()
        self.graph.replay()
        return self.y


def compare(layer, step, ids, reset, forward, x, keep):
    n = ids.numel()
    mixed = len(step.rows) > 1
    assert all(r.end == r.start + 1 and r.past for r in step.rows[:-1]) and step.rows[-1].end == n
    assert step.rows[-1].past == 0 and not step.dummy
    x = x.repeat(1, 4)
    dev = x.device
    embed = layer.ple_embedding
    eager = layer.forward
    history = torch.randn_like(layer.history) * 0.02
    sync = torch.npu.synchronize

    def restore():
        reset()
        layer.history.copy_(history)
        sync()

    def report(label, times):
        print(
            "PLE",
            json.dumps(
                dict(
                    n=n,
                    stage=label,
                    median={k: round(statistics.median(v), 4) for k, v in times.items()},
                    samples=times,
                )
            ),
            flush=True,
        )

    def check(a, b):
        for lft, rgt in zip(a.split(96), b.split(96), strict=True):
            if not torch.equal(lft.cpu(), rgt.cpu()):
                torch.testing.assert_close(lft.cpu(), rgt.cpu(), rtol=0, atol=0)

    def lookup():
        with torch.inference_mode():
            return embed.lookup_cpu(step)

    e = lookup().to(dev)
    print("INPUT", n, e.shape, flush=True)
    restore()
    ref = eager(x, ids, step.offsets, step.history).clone()
    ref_h = layer.history.clone()
    pieces = {}

    def measure_components():
        # Each case includes synchronization. No profiler in this window.
        def measure(fn):
            dt = []
            for i in range(10):
                sync()
                t = time.perf_counter_ns()
                value = fn()
                sync()
                if i:
                    dt.append((time.perf_counter_ns() - t) / 1.0e6)
                del value
            return dt

        data = layer.project_gate(x, e)
        cpu = lookup()
        dst = torch.empty_like(x)
        cases = {
            "lookup": lookup,
            "h2d": lambda: cpu.to(dev),
            "hidden_copy": lambda: dst.copy_(x),
            "project_gate": lambda: layer.project_gate(x, e),
            "conv_loop": lambda: layer.convolve(*data, step, None),
            "conv_dynamic": lambda: staged_conv(layer, *data, step, slots_for(step, dev), False),
        }
        if mixed:
            cases["conv_batch"] = lambda: staged_conv(layer, *data, step, slots_for(step, dev), True)
        if hasattr(torch.ops.qwen4_310p, "ple_batch"):
            cases["conv_fused"] = lambda: staged_conv(layer, *data, step, slots_for(step, dev, "F"), "F")
        report("components", {k: measure(v) for k, v in cases.items()})

    measure_components()
    names = ["base", "L", "D", "S", "C", "G", "F", "FD", "FDG"]
    if mixed:
        names += ["B", "BL", "BG", "BLG", "BD", "BDG"]
    if os.getenv("PLE_NAMES"):
        names = os.environ["PLE_NAMES"].split(",")

    if not mixed:
        names = [name for name in names if "B" not in name]
    if not names or any(
        k
        not in (
            "base",
            "S",
            "C",
            "L",
            "D",
            "G",
            "LG",
            "DG",
            "B",
            "BL",
            "BD",
            "BG",
            "BLG",
            "BDG",
            "F",
            "FG",
            "FL",
            "FD",
            "FLG",
            "FDG",
        )
        for k in names
    ):
        raise ValueError(f"Invalid PLE_NAMES {names}")

    def kind(name):
        return "F" if "F" in name else "B" in name

    for batch in ("F", True, False):
        if not any(("G" in name or name == "C") and kind(name) == batch for name in names):
            continue
        restore()
        piece = Piece(layer, step, x, e, batch)
        keep.append(piece)
        pieces[batch] = piece
        restore()
        test = piece.replay(x, e, slots_for(step, dev, batch))
        check(test, ref)
        check(layer.history, ref_h)
        # Same addresses, different inputs, history and reversed slot map.
        changed = replace(step, rows=tuple(replace(r, slot=len(step.rows) - i) for i, r in enumerate(step.rows)))
        x2 = x * 0.5
        e2 = e * -0.5
        restore()
        expected = layer.convolve(*layer.project_gate(x2, e2), changed, None)
        original = layer.history.clone()
        restore()
        y = piece.replay(x2, e2, slots_for(changed, dev, batch))
        check(y, expected)
        check(layer.history, original)
        print("PIECE_OK", n, batch, flush=True)

    transfer = torch.npu.Stream(device=dev)

    def prefetch():
        # No collective here. Per-rank transfer only. The consumer waits for
        # this upload, then calls the usual TP all-reduce on the main stream.
        with torch.inference_mode(), torch.npu.device(dev), torch.npu.stream(transfer):
            local = lookup().to(dev, non_blocking=True)
            event = torch.npu.Event()
            event.record(transfer)
            return local, event

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(lookup).result()

        def execute(name, whole, profile=False):
            future = None

            def run(h, input_ids, query_start_loc, ngram_context):
                if name == "base":
                    return eager(h, input_ids, query_start_loc, ngram_context)
                if future is None:
                    embedded = embed(input_ids, query_start_loc, ngram_context)
                elif "D" in name:
                    upload, event = future.result()
                    stream = torch.npu.current_stream()
                    stream.wait_event(event)
                    upload.record_stream(stream)
                    embedded = tensor_model_parallel_all_reduce(upload)
                else:
                    embedded = tensor_model_parallel_all_reduce(future.result().to(dev))
                if "G" in name or name == "C":
                    return pieces[kind(name)].replay(h, embedded, slots_for(step, dev, kind(name)), eager=name == "C")
                data = layer.project_gate(h, embedded)
                if kind(name) or name == "S":
                    return staged_conv(layer, *data, step, slots_for(step, dev, kind(name)), kind(name))
                return layer.convolve(*data, step, None)

            def call():
                nonlocal future
                if "L" in name:
                    future = pool.submit(lookup)
                elif "D" in name:
                    future = pool.submit(prefetch)
                return forward() if whole else run(x, ids, step.offsets, step.history)

            restore()
            with patch.object(layer, "forward", run):
                start = time.perf_counter_ns()
                out = sample(f"ple_{n}_{name}", call) if profile else call()
                sync()
                elapsed = (time.perf_counter_ns() - start) / 1.0e6
            return elapsed, out

        for whole in (False, True):
            label = "model" if whole else "layer"
            modes = names if whole else [k for k in names if "L" not in k and "D" not in k]
            times = {name: [] for name in modes}
            _, expected = execute("base", whole)
            expected = expected.clone()
            state = layer.history.clone()
            for name in modes:
                _, out = execute(name, whole)
                check(out, expected)
                check(layer.history, state)
                print("CORRECT", n, label, name, flush=True)
            rounds = int(os.getenv("PLE_ROUNDS", "7"))
            for r in range(rounds):
                order = modes[r % len(modes) :] + modes[: r % len(modes)]
                for name in order[::-1] if r % 2 else order:
                    elapsed, _ = execute(name, whole)
                    times[name].append(round(elapsed, 4))
            report(label, times)
            if whole and os.getenv("Q4_MSPROF_DIR"):
                for name in modes:
                    if name in ("base", "B", "L", "G", "D", "FD", "FDG"):
                        _, y = execute(name, True, True)
                        check(y, expected)
                        check(layer.history, state)
