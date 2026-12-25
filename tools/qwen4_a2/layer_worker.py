# SPDX-License-Identifier: Apache-2.0
"""Private V2 worker extension for offline layer measurements only."""

import inspect


def describe(batch):
    n = int(batch.num_reqs)
    flags = list(map(bool, batch.is_prefilling_np[:n]))
    lengths = list(map(int, batch.num_scheduled_tokens[:n]))
    if len(flags) != n or len(lengths) != n or not n:
        raise ValueError("Unexpected V2 batch")
    return {
        "n": n,
        "pre": sum(flags),
        "m": int(batch.num_tokens),
        "pad": int(batch.num_tokens_after_padding),
        "verify": int(batch.num_draft_tokens),
        "shape": sorted(zip(flags, lengths)),
        "context": sum(map(int, batch.num_computed_tokens_np[:n])) / n,
    }


class LayerTiming:
    def q4_begin_timing(self, depth):
        import torch
        from vllm.models.qwen4_exp.amd import model

        if getattr(model, "_probe_depth", 40) != depth:
            raise RuntimeError(f"Selected depth {depth} missing on worker {self.rank}: {inspect.getfile(model)}")
        runner = self.model_runner
        if not hasattr(runner, "execute_model_state") or hasattr(runner, "_q4_records"):
            raise RuntimeError("Expected a fresh V2 runner")
        runner._q4_records = []
        execute = runner.execute_model
        sample = runner.sample_tokens

        def mark():
            event = torch.npu.Event(enable_timing=True)
            event.record()
            return event

        def forward(*args, **kwargs):
            runner._q4_start = mark()
            result = execute(*args, **kwargs)
            runner._q4_forward = mark()
            return result

        def finish(*args, **kwargs):
            state = runner.execute_model_state
            output = sample(*args, **kwargs)
            end = mark()
            if state is not None:
                runner._q4_records.append((runner._q4_start, runner._q4_forward, end, describe(state.input_batch)))
            return output

        runner.execute_model = forward
        runner.sample_tokens = finish
        return int(self.rank)

    def q4_read_timing(self):
        import torch

        torch.npu.synchronize()
        events = self.model_runner._q4_records
        rows = [
            dict(row, forward_ms=float(start.elapsed_time(middle)), worker_ms=float(start.elapsed_time(end)))
            for start, middle, end, row in events
        ]
        events.clear()
        return int(self.rank), rows
