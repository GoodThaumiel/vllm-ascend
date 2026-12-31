# SPDX-License-Identifier: Apache-2.0
"""Local EngineCore observer. Only arm around the single-client events wave."""

import gc
import json
import time
from functools import wraps
from pathlib import Path
from types import FunctionType, MethodType, SimpleNamespace

MAX_SPANS = 500_000
SPIN_S = {"stock": 1.0, "1ms": 0.001, "100us": 0.0001, "direct": 0.0}
ARMS = (*SPIN_S, "nap50us")


def configure_wait(engine, old, arm):
    """Only for the hash-checked EngineCoreProc. Remove when vLLM exposes a wait policy."""
    name = "_wait_for_output"
    fn = getattr(type(engine), name)
    key = "_INPUT_SPIN_DURATION_S"
    if key not in fn.__code__.co_names or fn.__globals__.get(key) != SPIN_S["stock"]:
        raise RuntimeError("Expected the pinned EngineCoreProc wait loop")
    if old == "stock" and name in vars(engine):
        raise RuntimeError("Another wait hook is installed")
    if arm == "stock":
        if old != "stock":
            delattr(engine, name)
        return
    if arm == "nap50us":
        # Keep checking arrivals and aborts even on long prefills. The OS can
        # oversleep. This is a requested sleep interval, not a latency bound.
        def nap(pending, deadline):
            if not pending and time.monotonic() < deadline:
                time.sleep(0.00005)

        def wait(self, future):
            if getattr(future, "poll", None) is not None and getattr(future, "wait_briefly", None) is not None:
                future = SimpleNamespace(result=future.result, poll=future.poll, wait_briefly=nap)
            return fn(self, future)

    else:
        # Same input handling, deadline and Future semantics. Never mutate
        # module globals or the executor's shared-memory response queues.
        wait = FunctionType(
            fn.__code__, {**fn.__globals__, key: SPIN_S[arm]}, fn.__name__, fn.__defaults__, fn.__closure__
        )
    setattr(engine, name, MethodType(wait, engine))


class EngineProbe:
    """Time CPU calls without reading a Future, synchronizing the NPU or logging per step."""

    def __init__(self, engine, folder, pending):
        self.engine = engine
        self.folder = folder
        self.pending = pending
        self.spans = []
        self.dropped = 0
        self.restore = []
        self.scheduled = {}
        self.futures = {}
        self.step = -1
        self.returned = -1
        self.sampling = -1
        self.gc_start = None
        self.initial_queue = len(engine.batch_queue)

    def append(self, name, step, start, end, cpu, depth, rows=0, n=0):
        if len(self.spans) < MAX_SPANS:
            self.spans.append((name, step, start, end, cpu, depth, rows, n))
        else:
            self.dropped += 1

    def on_gc(self, phase, info):
        if phase == "start":
            self.gc_start = time.time_ns()
        elif self.gc_start is not None:
            self.append("gc", self.step, self.gc_start, time.time_ns(), None, len(self.engine.batch_queue))
            self.gc_start = None

    def hook(self, obj, attr, name):
        fn = getattr(obj, attr)
        saved = (obj, attr, attr in vars(obj), fn)

        @wraps(fn)
        def timed(*args, **kwargs):
            # schedule -> submit -> sample can refer to a newer step than
            # wait/update within this same iteration. Track actual objects.
            depth = len(self.engine.batch_queue)
            start = time.time_ns()
            cpu = time.thread_time_ns()
            result = fn(*args, **kwargs)
            elapsed = time.thread_time_ns() - cpu
            end = time.time_ns()
            step = self.returned
            tokens = requests = 0
            if name == "schedule":
                self.step += 1
                step = self.step
                self.scheduled[id(result)] = step
                tokens = int(result.total_num_scheduled_tokens)
                requests = len(result.num_scheduled_tokens)
            elif name == "execute":
                step = self.scheduled.get(id(args[0]), -1)
                if not args[0].total_num_scheduled_tokens:
                    self.futures[id(result)] = step
            elif name == "grammar":
                step = self.sampling = self.scheduled.get(id(args[0]), -1)
            elif name == "sample":
                step = self.sampling
                self.futures[id(result)] = step
            elif name == "wait":
                step = self.futures.pop(id(args[0]), -1)
            elif name == "update":
                step = self.returned = self.scheduled.pop(id(args[0]), -1)
            elif name in ("inputs", "post"):
                # Loop operations are not necessarily associated with a batch.
                step = -1
            self.append(name, step, start, end, elapsed, depth, tokens, requests)
            return result

        setattr(obj, attr, timed)
        self.restore.append(saved)

    def start(self):
        e = self.engine
        try:
            for obj, attr, name in (
                (e.scheduler, "schedule", "schedule"),
                (e.model_executor, "execute_model", "execute"),
                (e.scheduler, "get_grammar_bitmask", "grammar"),
                (e.model_executor, "sample_tokens", "sample"),
                (e, "_wait_for_output", "wait"),
                (e.scheduler, "update_from_output", "update"),
                (e.output_queue, "put_nowait", "enqueue"),
                (e, "post_step", "post"),
                (e, "_process_input_queue", "inputs"),
            ):
                self.hook(obj, attr, name)
            gc.callbacks.append(self.on_gc)
        except BaseException:
            self.detach()
            raise

    def detach(self):
        if self.on_gc in gc.callbacks:
            gc.callbacks.remove(self.on_gc)
        for obj, attr, existing, fn in reversed(self.restore):
            if existing:
                setattr(obj, attr, fn)
            else:
                delattr(obj, attr)
        self.restore.clear()

    def save(self):
        raw = dict(
            schema="q4_engine_1",
            pending=self.pending,
            initial_queue=self.initial_queue,
            final_queue=len(self.engine.batch_queue),
            dropped=self.dropped,
            columns=["name", "step", "start_ns", "end_ns", "cpu_ns", "queued", "rows", "n"],
            spans=self.spans,
        )
        with (self.folder / "engine.json").open("x") as f:
            json.dump(raw, f, separators=(",", ":"))


def install(engine_class, scheduler, root, pending):
    """Use the existing profiling RPC boundaries. No hooks during clean runs."""
    original = engine_class.collective_rpc
    root = Path(root)
    if (
        getattr(original, "b4_probe", False)
        or not root.is_absolute()
        or root.is_symlink()
        or root.stat().st_mode & 0o077
    ):
        raise RuntimeError("Expected one probe and a private profile directory")
    active = None
    arm = "stock"
    trace = None

    @wraps(original)
    def rpc(engine, method, timeout=None, args=(), kwargs=None):
        nonlocal active, arm, trace

        def forward():
            return original(engine, method, timeout, args, kwargs)

        if getattr(engine, "scheduler", None) is not scheduler:
            return forward()
        if method == "q4_profile_info":
            rows = forward()
            return [dict(row, engine_probe=True, pending=pending, wait_arm=arm) for row in rows]
        if method == "q4_profile_arm":
            if pending != 2 or len(args) != 1 or args[0] not in ARMS or kwargs:
                raise ValueError("Expected a named wait arm and pending=2")
            busy = (
                active is not None
                or trace is not None
                or engine.has_work()
                or engine.deferred_step is not None
                or bool(engine._deferred_inputs)
                or not engine.input_queue.empty()
            )
            if not busy:
                configure_wait(engine, arm, args[0])
                arm = args[0]
            # This RPC has just one participant, EngineCore, never the workers.
            return [dict(rank=0, busy=busy, wait_arm=arm)]
        if method == "q4_profile_begin" and len(args) == 4 and args[1] == "trace":
            rows = forward()
            trace = args[0]
            return rows
        if method == "q4_profile_finish" and trace is not None and args and args[0] == trace:
            rows = forward()
            trace = None
            return rows
        if method == "q4_profile_begin" and len(args) == 4 and args[1] == "events":
            key = args[0]
            if not isinstance(key, str) or len(key) != 32 or any(c not in "0123456789abcdef" for c in key):
                raise ValueError("Invalid profile key")
            folder = root / key
            if active is not None or folder.is_symlink() or not folder.is_dir():
                raise RuntimeError("Invalid EngineCore capture state")
            probe = EngineProbe(engine, folder, pending)
            rows = forward()
            try:
                probe.start()
            except BaseException:
                original(engine, "q4_profile_finish", timeout, (key,), None)
                raise
            active = probe
            return rows
        if method == "q4_profile_finish" and active is not None and args and args[0] == active.folder.name:
            probe, active = active, None
            probe.detach()
            rows = forward()
            probe.save()
            return rows
        return forward()

    rpc.b4_probe = True
    engine_class.collective_rpc = rpc
