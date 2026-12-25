# SPDX-License-Identifier: Apache-2.0
"""Host-side V2 measurements for the isolated Qwen4 layer harness."""

import hashlib
import inspect
import json
import os
import platform
import statistics
import threading
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from layer_worker import LayerTiming


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def cpu_group():
    """Resolve the process's own v1 CPU controller or unified cgroup."""
    root = Path("/sys/fs/cgroup")
    for line in (read("/proc/self/cgroup") or "").splitlines():
        _, controllers, sub = line.split(":", 2)
        if ".." in Path(sub).parts:
            continue
        if not controllers:
            bases = [root]
            files = ["cpu.max", "cpu.stat", "cpuset.cpus.effective", "cpuset.mems.effective"]
        elif "cpu" in controllers.split(","):
            bases = [root / name for name in ("cpu", "cpu,cpuacct", "cpuacct,cpu")]
            files = ["cpu.cfs_quota_us", "cpu.cfs_period_us", "cpu.stat"]
        else:
            continue
        for base in bases:
            folder = base / sub.lstrip("/")
            if (folder / files[0]).exists():
                return {key: read(folder / key) for key in files}
    return {}


def placement():
    # No procfs or sysfs reads during an inference step.
    tid = threading.get_native_id()
    masks = Counter()
    named = {}
    for path in Path("/proc/self/task").glob("[0-9]*"):
        status = dict(line.split(":", 1) for line in (read(path / "status") or "").splitlines() if ":" in line)
        mask = status.get("Cpus_allowed_list", "").strip()
        if not mask:
            continue
        masks[mask] += 1
        name = status.get("Name", "").strip()
        if int(path.name) == tid or any(s in name.lower() for s in ("queue", "dispatch", "dequeue", "acl_thread")):
            stat = (read(path / "stat") or "").rsplit(")", 1)[-1].split()
            named[path.name] = [name, mask, int(stat[36]) if len(stat) > 36 else None]
        if int(path.name) == tid:
            named["mems"] = status.get("Mems_allowed_list", "").strip()
    nodes = {p.parent.name: read(p) for p in Path("/sys/devices/system/node").glob("node[0-9]*/cpulist")}
    return dict(tid=tid, threads=named, masks=dict(masks), nodes=nodes, cgroup=cpu_group())


def qual(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def runtime(runner, indexer):
    import torch

    from vllm_ascend.models.qwen4_exp import cpu_length_sync, qsa

    def groups(obj):
        return sorted(
            {
                (qual(group.backend), qual(type(group.get_metadata_builder(0))))
                for collection in obj.attn_groups
                for group in collection
            }
        )

    draft = runner.speculator
    sources = {}
    for obj in (type(runner), type(runner.model_state), type(draft), cpu_length_sync, qsa, indexer):
        path = Path(inspect.getfile(obj)).resolve()
        sources[path.name] = [str(path), hashlib.sha256(path.read_bytes()).hexdigest()]
    return dict(
        runner=qual(type(runner)),
        device=torch.npu.current_device(),
        chip=torch.npu.get_device_name(torch.npu.current_device()),
        async_scheduling=runner.vllm_config.scheduler_config.async_scheduling,
        sync_spec_pp_cpu_counts=runner.sync_spec_pp_cpu_counts,
        can_skip=runner._can_skip_spec_cpu_length_sync(),
        state_skip=runner.model_state.can_skip_spec_cpu_length_sync(),
        indexer=qual(indexer.build_qsa_metadata),
        target=groups(runner),
        draft=groups(draft),
        sources=sources,
        cpu=platform.machine(),
        threads=torch.get_num_threads(),
        env={
            k: os.getenv(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "TASK_QUEUE_ENABLE",
                "ASCEND_LAUNCH_BLOCKING",
                "VLLM_USE_V2_MODEL_RUNNER",
            )
        },
    )


class Probe:
    """Wrap calls only during a sampled wave. Measure the existing wait, never insert one."""

    def __init__(self, runner, indexer):
        self.rows = []
        self.stack = ExitStack()
        self.calls = []
        self.phase = "forward"
        execute = runner.execute_model
        sample = runner.sample_tokens

        def forward(*args, **kwargs):
            self.calls = []
            self.phase = "forward"
            self.origin = time.perf_counter_ns()
            return execute(*args, **kwargs)

        def finish(*args, **kwargs):
            self.phase = "sample"
            valid = runner.execute_model_state is not None
            result = sample(*args, **kwargs)
            if valid:
                self.rows.append(self.calls)
            return result

        def replace(obj, name, value):
            self.stack.enter_context(patch.object(obj, name, value))

        with self.stack:
            replace(runner, "execute_model", forward)
            replace(runner, "sample_tokens", finish)
            event = runner.num_computed_tokens_event
            proxy = SimpleNamespace(
                record=self.wrap(event.record, "record"),
                synchronize=self.wrap(event.synchronize, "wait"),
            )
            replace(runner, "num_computed_tokens_event", proxy)
            for obj, name, label in (
                (runner, "_can_skip_spec_cpu_length_sync", "skip"),
                (runner, "_update_seq_lens_cpu", "length"),
                (runner, "_copy_num_computed_tokens_to_cpu", "producer"),
                (runner, "prepare_inputs", "inputs"),
                (runner.model_state, "prepare_attn", "attention"),
                (indexer, "build_qsa_metadata", "qsa"),
            ):
                replace(obj, name, self.wrap(getattr(obj, name), label))
            self.stack = self.stack.pop_all()

    def wrap(self, fn, label):
        def timed(*args, **kwargs):
            cpu = time.thread_time_ns()
            start = time.perf_counter_ns()
            result = fn(*args, **kwargs)
            wall = time.perf_counter_ns() - start
            used = time.thread_time_ns() - cpu
            key = label
            if label == "skip":
                key = "skip" if result else "require"
            if label == "qsa":
                key = "qsa_work" if kwargs.get("k_work_metadata_buffer") is not None else "qsa_plain"
            self.calls.append((self.phase, key, start - self.origin, wall, used))
            return result

        return timed


class LightTiming(LayerTiming):
    def q4_runtime(self):
        from vllm.models.qwen4_exp.common import qsa_indexer

        return int(self.rank), dict(runtime(self.model_runner, qsa_indexer), placement=placement())

    def q4_enable(self):
        from vllm.models.qwen4_exp.common import qsa_indexer

        if getattr(self, "_q4_probe", None) is not None:
            raise RuntimeError("Probe already active")
        self._q4_probe = Probe(self.model_runner, qsa_indexer)
        return int(self.rank)

    def q4_disable(self):
        probe = self._q4_probe
        probe.stack.close()
        self._q4_probe = None
        return int(self.rank), (probe.rows, placement())


def full(row):
    return (row["n"], row["pre"], row["m"], row["pad"], row["verify"]) == (8, 0, 32, 32, 24) and all(
        not pre and tokens == 4 for pre, tokens in row["shape"]
    )


def summarize(rows):
    """Per-step inclusive values. Never sum nested windows."""
    keys = {"forward.wait", "sample.record", "forward.qsa", "sample.qsa"}
    steps = []
    for calls in rows:
        values = {}
        for phase, label, _, wall, cpu in calls:
            for name in [label, "qsa"] if label.startswith("qsa_") else [label]:
                key = phase + "." + name
                keys.add(key)
                value = values.setdefault(key, [0, 0, 0])
                value[0] += 1
                value[1] += wall
                value[2] += cpu
        steps.append(values)
    result = {}
    for key in sorted(keys):
        counts, wall, used = zip(*(step.get(key, [0, 0, 0]) for step in steps))
        result[key] = [
            sum(counts),
            round(statistics.mean(wall) / 1000, 2),
            round(statistics.median(wall) / 1000, 2),
            round(statistics.mean(used) / 1000, 2),
        ]
    return result


def run(llm, args, wave, timings):
    ranks = list(range(args.tp))

    def rpc(name):
        data = dict(llm.collective_rpc(name))
        if sorted(data) != ranks:
            raise RuntimeError(f"Incomplete {name}")
        return data

    def batch():
        wave(llm, 4096, 8, False, args.steps, args.input_seed)
        return timings(llm, args.tp)

    batch()
    info = rpc("q4_runtime")
    plan = json.loads((args.out / "plan.json").read_text())
    out = dict(
        schema="q4_mrv2_1",
        plan=plan,
        columns=["calls_total", "mean_us", "median_us", "thread_mean_us"],
        control_ms=[],
        probe_ms=[],
        pairs=[],
        ranks={},
    )
    samples = {i: [] for i in ranks}
    with (args.out / "steps.jsonl").open("x") as fh:
        for rep in range(args.repeats):
            shapes = []
            for enabled in (False, True) if rep % 2 == 0 else (True, False):
                if enabled and sorted(llm.collective_rpc("q4_enable")) != ranks:
                    raise RuntimeError("Probe setup failed")
                calls = {}
                try:
                    rows = batch()
                finally:
                    if enabled:
                        calls = rpc("q4_disable")
                selected = [j for j, row in enumerate(rows) if full(row)]
                if not selected:
                    raise RuntimeError("No full C8 MTP3 decode steps")
                shapes.append([(j, rows[j]["context"]) for j in selected])
                ms = [max(rows[j]["forward_ms"]) for j in selected]
                out["probe_ms" if enabled else "control_ms"].append(round(statistics.mean(ms), 5))
                print(json.dumps(dict(rep=rep, enabled=enabled, selected=selected, rows=rows, calls=calls)), file=fh)
                for i, (events, location) in calls.items():
                    if len(events) != len(rows):
                        raise RuntimeError(f"Step mismatch on rank {i}")
                    samples[i].extend(events[j] for j in selected)
                    info[i]["after"] = location
            out["pairs"].append([len(s) for s in shapes] + [shapes[0] == shapes[1]])
    for i in ranks:
        summary = summarize(samples[i])
        out["ranks"][i] = dict(info[i], steps=len(samples[i]), timings=summary)
    dest = args.out / f"mrv2_tp{args.tp}.json"
    dest.write_text(json.dumps(out, separators=(",", ":")))
    print(dest, out["control_ms"], out["probe_ms"], out["pairs"], flush=True)
    for i, rank in out["ranks"].items():
        if any(not rank["timings"].get(key, [0])[0] for key in ("forward.length", "forward.qsa")):
            raise RuntimeError(f"Missing length or QSA calls on rank {i}. Inspect {dest}")
