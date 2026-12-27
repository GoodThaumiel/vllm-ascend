# SPDX-License-Identifier: Apache-2.0
"""Test with the exact pinned scheduling policy and synthetic events. No torch or accelerators."""

import csv
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from types import SimpleNamespace as N

import queue_lab


def module(name, **values):
    m = sys.modules[name] = ModuleType(name)
    vars(m).update(values)
    return m


class Waiting(list):
    def peek_request(self):
        return self[0]


class Fake:
    def get_request_counts(self):
        return len(self.running), len(self.waiting)

    def add_request(self, r):
        self.requests[r.request_id] = r
        self.waiting.append(r)
        r.events.append(N(type=N(name="QUEUED"), timestamp=time.monotonic()))

    def schedule(self, throttle_prefills=False):
        ids = []
        while self.waiting and len(self.running) < self.max_num_active_reqs:
            r = self.waiting.pop(0)
            self.running.append(r)
            ids.append(N(req_id=r.request_id))
            r.events.append(N(type=N(name="SCHEDULED"), timestamp=time.monotonic()))
        return N(
            scheduled_new_reqs=ids,
            num_scheduled_tokens=list(self.running),
            total_num_scheduled_tokens=4 * len(self.running),
        )

    def reset_prefix_cache(self):
        return True


def policy():
    queue_lab.prepare()
    module("vllm.logger", logger=N())
    module("vllm.v1.core.sched.scheduler", Scheduler=Fake)
    module("vllm.v1.core.single_type_kv_cache_manager", MambaManager=object)
    module("vllm.v1.core.sched.async_scheduler", AsyncScheduler=type("AsyncScheduler", (Fake,), {}))
    module("b4_contract", TP_SIZES=(4, 8))
    key = "vllm_ascend.models.qwen4_exp.rewrite_scheduler"
    f = queue_lab.TOOLS.parents[1] / "vllm_ascend/models/qwen4_exp/rewrite_scheduler.py"
    spec = importlib.util.spec_from_file_location(key, f)
    mod = sys.modules[key] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from queue_audit_b4 import MeasuredWindow

    return MeasuredWindow


def check(cls, arm, running, waiting, steps, aged=False, suffix=2000, extra=0):
    s = cls.__new__(cls)
    with TemporaryDirectory() as d:
        s.directory = Path(d)
        s.begin(0, "A")
        s.max_num_active_reqs = 64
        s.requests = {}
        s.running = [N(is_prefill_chunk=False) for _ in range(running)]
        s.waiting = Waiting()
        s._first_defer = None
        s._deferred_steps = 0
        s._state_groups = []

        def cached(r):
            assert arm != "P", "Time-only control must not probe the cache"
            return r.num_prompt_tokens - suffix

        s.kv_cache_manager = N(get_num_cached_tokens=cached)
        s.kv_holding_waiting = s.async_kv_waiting = []
        s.num_waiting_for_streaming_input = 0

        def reset(i):
            (s.directory / "policy").write_text(f"{i} {arm}")
            assert s.reset_prefix_cache()

        active, s.running = s.running, []
        reset(1)
        s.running = active
        for k in range(waiting):
            s.add_request(
                N(
                    request_id=str(k),
                    events=[],
                    num_computed_tokens=0,
                    resumable=False,
                    num_prompt_tokens=2000,
                    is_prefill_chunk=False,
                )
            )
        if aged:
            s.pending["0"]["q"] -= 0.2
        for i in range(steps):
            assert not s.schedule().scheduled_new_reqs
        assert len(s.schedule().scheduled_new_reqs) == waiting
        assert s.max_num_active_reqs == 64 and not s.pending and s._deferred_steps == 0
        s.running = []
        reset(2)
        row = json.loads((s.directory / "step-1.json").read_text())
        assert row["extra_hold"] == extra
        assert row["n"] == waiting and row["defer_steps"] == steps
        assert abs(row["queue_ms"] - sum(row[k + "_ms"] for k in ["defer", "other", "first", "dispatch"])) < 1e-6
        assert row["deferred_n"] == (waiting if steps else 0)


def check_report():
    def wave(i, arm):
        entry = dict(
            tp=4,
            concurrency=5,
            arm=arm,
            seq=i,
            residual_ms=0,
            e2e_ms=i,
            queue_ms=10,
            first_ms=2,
            defer_ms=7,
            other_ms=0,
            dispatch_ms=1,
            ttft_ms=50,
            tpot_ms=None,
            prefill_ms=39,
            decode_ms=10,
            joined_running=5,
            output_tokens=3,
            tps=8,
            qps=2,
            pc=0.8,
            mtp=0.7,
            valid_stop=1,
            capped=0,
        )
        rows = [dict(qid=j, i=j, cap=100, n=3054, digest="same", valid=True, finish="stop", e2e=i) for j in range(2)]
        if arm == "Z":
            rows[1].update(digest="changed", valid=False)
            entry["residual_ms"] = 1
        return entry, rows

    for variant in queue_lab.PLANS:
        items = list(queue_lab.plan(variant, [5]))
        assert items[0] == ("A", 8)
        results = [wave(i, a) for i, (a, c) in enumerate(items[1:], 1)]
        pairs = list(queue_lab.pair_rows(results, variant, [5]))
        assert len(pairs) == max(1, len(results) - 2)
        for row in pairs:
            assert row["delta_e2e_ms"] == row["same_delta_ms"] == row["seq"] - row["base_seq"]
            assert row["delta_tpot_ms"] is None
            assert row["same"] == 2 - (row["arm"] == "Z")
            assert row["lost"] == (row["arm"] == "Z") and row["queue_ok"] == (row["arm"] != "Z")
        if variant == "factor":
            assert "".join(r["arm"] for r, _ in results) == "APFRRFPA"
            with TemporaryDirectory() as folder:
                results[1][1][0].update(digest="alt", valid=False)
                results[2][1][0].update(digest="alt", valid=False)
                queue_lab.write_pairs(Path(folder), results, variant, [5])
                with (Path(folder) / "factors.csv").open() as stream:
                    factors = list(csv.DictReader(stream))
                assert len(factors) == 10
                assert [r["reference"] + r["arm"] for r in factors] == ["AP", "RF", "AR", "PF", "AF"] * 2
                assert [int(r["delta_e2e_ms"]) for r in factors] == [1, -1, 3, 1, 2, -1, 1, -3, -1, -2]
                assert [int(r["same"]) for r in factors] == [1, 1, 2, 2, 1] + [2] * 5
                assert [int(r["lost"]) for r in factors] == [1, 1, 0, 0, 1] + [0] * 5
                assert all(r["queue_ok"] == "True" for r in factors)
    variant = "study"
    results = [wave(i, a) for i, (a, c) in enumerate(list(queue_lab.plan(variant, [5]))[1:], 1)]
    with TemporaryDirectory() as folder:
        queue_lab.write_pairs(Path(folder), results, variant, [5])
        with (Path(folder) / "pairs.csv").open() as stream:
            records = list(csv.DictReader(stream))
        assert len(records) == 10 and [row["base_seq"] for row in records] == ["1", "12"] * 5
        assert not {"digest", "qid", "intent"} & set(records[0])
    results[1][1][0]["cap"] += 1
    try:
        list(queue_lab.pair_rows(results, variant, [5]))
    except RuntimeError as e:
        assert "mismatch" in str(e)
    else:
        raise AssertionError("Changed caps not rejected")


def check_launch():
    for tp in ("4", "8"):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "dry"
            cmd = [
                sys.executable,
                "-B",
                str(queue_lab.HERE / "queue_lab.py"),
                "serve",
                str(root),
                "--model",
                "/test",
                "--tp",
                tp,
                "--dry-run",
            ]
            launch = json.loads(subprocess.check_output(cmd, text=True))
            assert not root.exists()
            assert launch[launch.index("--tensor-parallel-size") + 1] == tp
            assert launch[launch.index("--scheduler-cls") + 1] == "q4_queue_b4_lab.MeasuredWindow"
            assert launch[launch.index("--worker-cls") + 1] == "b4_runtime.B4Worker"
            assert "--async-scheduling" in launch and "--no-async-scheduling" not in launch


if __name__ == "__main__":
    check_launch()
    check_report()
    cls = policy()
    for arm, steps in [("A", 6), ("B", 2), ("Z", 0), ("S", 2), ("T", 6)]:
        check(cls, arm, 0, 1, 0)
        check(cls, arm, 4, 1, steps)
        check(cls, arm, 7, 1, steps)
        check(cls, arm, 4, 4, 0)
        check(cls, arm, 7, 1, steps if arm in ("A", "S") else 0, True)
    assert list(queue_lab.plan("B", [8])) == [("A", 8), ("A", 8), ("B", 8), ("B", 8), ("A", 8)]
    check(cls, "F", 0, 1, 0)
    check(cls, "F", 7, 1, 6)
    check(cls, "F", 7, 1, 0, True)
    check(cls, "F", 7, 1, 1, suffix=700)
    check(cls, "F", 3, 2, 6, suffix=180, extra=6)
    check(cls, "F", 3, 2, 0, suffix=345)
    check(cls, "F", 3, 2, 6, suffix=1000, extra=6)
    check(cls, "F", 10, 1, 6, True)
    check(cls, "F", 4, 4, 0)
    for arm in ("P", "R"):
        check(cls, arm, 0, 1, 0)
        check(cls, arm, 7, 1, 6)
        check(cls, arm, 7, 1, 0 if arm == "P" else 6, True)
        check(cls, arm, 7, 1, 1 if arm == "R" else 6, suffix=700)
        check(cls, arm, 3, 2, 6 if arm == "R" else 0, suffix=180, extra=6 if arm == "R" else 0)
        check(cls, arm, 10, 1, 6, True)
    print("PASS 46 schedule cases, queue accounting, paired reports, factor contrasts and TP4/8 launch plans")
