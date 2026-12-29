# SPDX-License-Identifier: Apache-2.0
"""Local B4 worker extension. Collect MRV2 events and optionally one continuous CANN window."""

import json
import re
import time
from functools import wraps
from pathlib import Path


def describe(batch, step):
    n = int(batch.num_reqs)
    pre = sum(map(bool, batch.is_prefilling_np[:n]))
    return dict(
        step=step,
        n=n,
        pre=pre,
        actual=int(batch.num_tokens),
        padded=int(batch.num_tokens_after_padding),
        draft=int(batch.num_draft_tokens),
        phase="decode" if not pre else "prefill" if pre == n else "mix",
    )


def profiler(folder, rank):
    import torch_npu.profiler as prof

    exp = prof._ExperimentalConfig(
        export_type=prof.ExportType.Text,
        profiler_level=prof.ProfilerLevel.Level1,
        msprof_tx=False,
        aic_metrics=prof.AiCMetrics.PipeUtilization,
        l2_cache=False,
        op_attr=False,
        data_simplification=True,
        record_op_args=False,
        gc_detect_threshold=None,
    )
    return prof.profile(
        activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
        record_shapes=True,
        with_stack=False,
        profile_memory=False,
        with_modules=False,
        experimental_config=exp,
        on_trace_ready=prof.tensorboard_trace_handler(str(folder), worker_name=f"rank{rank}", analyse_flag=False),
    )


def root(worker):
    folder = Path(worker.vllm_config.profiler_config.torch_profiler_dir)
    if not folder.is_absolute() or not folder.is_dir() or folder.is_symlink() or folder.stat().st_mode & 0o077:
        raise RuntimeError("Expected the private B4 --profile-dir")
    return folder.resolve()


class Window:
    def __init__(self, worker, key, mode, start, count):
        import torch

        if not re.fullmatch("[0-9a-f]{32}", key) or mode not in ("events", "trace") or not (start >= 0 and count >= 0):
            raise ValueError("Invalid capture parameters")
        self.key = key
        self.rank = int(worker.rank)
        subdir = root(worker) / key
        if subdir.is_symlink():
            raise ValueError("Refusing a linked capture folder")
        self.folder = subdir / f"rank{self.rank}"
        self.folder.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.runner = worker.model_runner
        self.worker = worker
        self.before = worker.b4_counters() if hasattr(worker, "b4_counters") else {}
        self.torch = torch
        self.session = profiler(self.folder, self.rank) if mode == "trace" else None
        self.lo, self.hi = start, start + count if count else None
        self.step = -1
        self.active = False
        self.originals = []
        self.batches = []
        self.parts = []

    def mark(self):
        event = self.torch.npu.Event(enable_timing=True)
        event.record()
        return event

    def stop(self):
        if not self.active:
            return
        self.active = False
        try:
            self.torch.npu.synchronize()
            if self.session is not None:
                self.session.step()
        finally:
            if self.session is not None:
                self.session.stop()

    def measure(self, key, fn, args, kwargs):
        start = self.mark()
        t = time.time_ns()
        result = fn(*args, **kwargs)
        end = time.time_ns()
        self.parts.append((self.step, key, t, end, start, self.mark()))
        return result

    def hook(self, obj, attr, key):
        fn = getattr(obj, attr)
        self.originals.append((obj, attr, attr in vars(obj), fn))

        @wraps(fn)
        def run(*args, **kwargs):
            if key == "execute":
                self.step += 1
                if self.step == self.lo:
                    if self.session is not None:
                        self.torch.npu.synchronize()
                        self.session.start()
                    self.active = True
            if not self.active:
                return fn(*args, **kwargs)
            if key == "sample_tokens":
                state = self.runner.execute_model_state
                if state is not None:
                    self.batches.append(describe(state.input_batch, self.step))
            if self.session is not None:
                with self.torch.profiler.record_function(f"QR_STAGE_{self.step}_{key}"):
                    out = self.measure(key, fn, args, kwargs)
            else:
                out = self.measure(key, fn, args, kwargs)
            if key == "sample_tokens" and self.step + 1 == self.hi:
                self.stop()
            return out

        setattr(obj, attr, run)

    def install(self):
        r = self.runner
        try:
            self.hook(r, "execute_model", "execute")
            self.hook(r, "sample_tokens", "sample_tokens")
            for obj, attr, key in [
                (r, "prepare_inputs", "inputs"),
                (r, "prepare_attn", "table"),
                (r.model_state, "prepare_attn", "metadata"),
                (r.cudagraph_manager, "run_fullgraph", "full"),
                (r.cudagraph_manager, "run_pw_graph", "piece"),
                (r, "sample", "sample"),
                (r, "postprocess_sampled", "post"),
                (r.speculator, "propose", "mtp"),
            ]:
                if hasattr(obj, attr):
                    self.hook(obj, attr, key)
        except BaseException:
            self.restore()
            raise

    def restore(self):
        for obj, attr, existing, fn in reversed(self.originals):
            if existing:
                setattr(obj, attr, fn)
            else:
                delattr(obj, attr)
        self.originals.clear()

    def close(self):
        self.restore()
        self.stop()
        rows = []
        if self.parts:
            zero = min(self.parts, key=lambda x: x[2])[4]
            for step, key, t, end, a, z in self.parts:
                rows.append(
                    dict(
                        step=step,
                        part=key,
                        start_ns=t,
                        end_ns=end,
                        offset_ms=float(zero.elapsed_time(a)),
                        event_ms=float(a.elapsed_time(z)),
                    )
                )
        counters = {}
        if self.before:
            after = self.worker.b4_counters()
            counters = {k: after[k] - self.before[k] for k in ("prepared", "picked", "sampler_fallback")}
        data = dict(rank=self.rank, steps=self.step + 1, batches=self.batches, parts=rows, wave_counters=counters)
        with (self.folder / "boundaries.json").open("x") as f:
            json.dump(data, f, allow_nan=False)
        return dict(rank=self.rank, steps=self.step + 1, captured=len(self.batches))


class ServiceProfile:
    """Only exposed on the dedicated loopback benchmark instance."""

    def q4_profile_info(self):
        import torch
        import torch_npu
        import vllm

        r = self.model_runner
        if (
            r.dp_size != 1
            or r.use_pp
            or not hasattr(r, "execute_model_state")
            or r.speculator.num_speculative_steps != 3
        ):
            raise RuntimeError("Expected MRV2 TP-only MTP3")
        return dict(
            rank=int(self.rank),
            tp=int(self.vllm_config.parallel_config.tensor_parallel_size),
            worker=type(self).__name__,
            folder=str(root(self)),
            busy=getattr(self, "_qr_session", None) is not None,
            torch=str(torch.__version__),
            torch_npu=str(torch_npu.__version__),
            vllm=str(vllm.__version__),
            device=torch.npu.get_device_name(torch.npu.current_device()),
        )

    def q4_profile_begin(self, key, mode, start, count):
        if getattr(self, "_qr_session", None) is not None or getattr(self, "profiler", None) is not None:
            raise RuntimeError("Profiler already in use")
        session = Window(self, key, mode, int(start), int(count))
        session.install()
        self._qr_session = session
        return dict(rank=int(self.rank))

    def q4_profile_finish(self, key):
        session = getattr(self, "_qr_session", None)
        if session is None or session.key != key:
            return dict(rank=int(self.rank), captured=0, steps=0)
        self._qr_session = None
        return session.close()
