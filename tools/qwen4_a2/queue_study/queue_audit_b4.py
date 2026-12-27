# SPDX-License-Identifier: Apache-2.0
"""Private scheduler-side observer. Export aggregate timestamps only, at idle boundaries."""

import hashlib
import inspect
import json
import math
import time
from collections import Counter, deque
from pathlib import Path
from statistics import mean, median

from b4_window import B4Window

from vllm_ascend.models.qwen4_exp.rewrite_scheduler import RewriteScheduler

PARENT_LIMIT = 6
STEP_LIMIT = 2
AGE_LIMIT_SECONDS = 0.080
FILL_LIMIT_SECONDS = 0.165
DEFAULT_DECODE_SECONDS = 0.026
FULL_HISTORY = 12
MAX_FILL_LOAD = 8
ROWS_PER_DECODE = 4
SMALL_GRAPH_ROWS = 512
MEDIUM_GRAPH_ROWS = 896
NEAR_FULL_ROWS = 640


def event(request, name):
    matches = [e.timestamp for e in request.events if e.type.name == name]
    return matches[0] if matches else None


class MeasuredWindow(B4Window):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        src = Path(inspect.getfile(RewriteScheduler)).read_bytes()
        if hashlib.sha256(src).hexdigest() != "84594436824e0080c64eb1f6a9f40f5f61c8506830018a28922aa9be213cfa27":
            raise RuntimeError("Unexpected installed RewriteScheduler. Check the B4 V2 build.")
        self.directory = Path(__file__).resolve().parent
        if not (self.directory / "server.json").is_file():
            raise RuntimeError("Start this scheduler with queue_lab.py serve")
        self.begin(0, "A")
        with (self.directory / "ready").open("x") as f:
            f.write("ready")

    def begin(self, seq, arm):
        self.seq, self.arm = seq, arm
        self.pending = {}
        self.observed = []
        self.steps = Counter()
        self.previous = None
        self._extra_hold = False
        self._last_full = None
        self._recent = deque(maxlen=FULL_HISTORY)

    def reset_prefix_cache(self, *a, **kw):
        ok = super().reset_prefix_cache(*a, **kw)
        if ok and self.get_request_counts() == (0, 0):
            policy = self.directory / "policy"
            if not policy.exists():
                return ok
            seq, arm = policy.read_text().split()
            if arm not in ("A", "B", "Z", "S", "T", "F", "P", "R") or int(seq) != self.seq + 1:
                raise RuntimeError("Expected one isolated client and sequential resets")
            self.export()
            self.begin(int(seq), arm)
            (self.directory / "ack").write_text(f"{seq} {arm}")
        return ok

    def add_request(self, request, *a, **kw):
        entered = time.monotonic()
        result = super().add_request(request, *a, **kw)
        if self.seq:
            key = request.request_id
            queued = event(request, "QUEUED")
            if queued is None or key in self.pending:
                raise RuntimeError("Need QUEUED events and ordinary one-shot requests")
            self.pending[key] = dict(q=queued, add=entered, first=None, defer=0.0, other=0.0, prev=None)
        return result

    def _window(self, running, waiting, previous):
        # Keep PromptWindow's bookkeeping and original cap. R and F can hold an
        # additional step when the parent would have admitted the whole queue.
        limit = super()._window(running, waiting, previous)
        return min(limit, running) if self._extra_hold else limit

    def _fill(self, now, running, waiting, age):
        load = running + waiting
        if (
            load > MAX_FILL_LOAD
            or len(self.waiting) != waiting
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or any(r.is_prefill_chunk for r in self.running)
        ):
            return False, False
        self.steps["fill_checks"] += 1
        by_age = False
        if self.arm in ("P", "F"):
            dt = median(self._recent) if self._recent else DEFAULT_DECODE_SECONDS
            by_age = age + dt > FILL_LIMIT_SECONDS
        if self.arm == "P":
            # Do not pay for any prefix probes in the time-only arm.
            self.steps["fill_expired"] += int(by_age)
            return by_age, False
        rows = running * ROWS_PER_DECODE + sum(
            max(1, r.num_prompt_tokens - self.kv_cache_manager.get_num_cached_tokens(r)) for r in self.waiting
        )
        if by_age or (NEAR_FULL_ROWS <= rows <= MEDIUM_GRAPH_ROWS and self._deferred_steps):
            self.steps["fill_expired"] += 1
            return True, False
        original = max(2, round(load * 0.47))
        target = min(4, math.ceil(load * 0.55)) if rows < SMALL_GRAPH_ROWS or rows > MEDIUM_GRAPH_ROWS else original
        # Extend only the cases outside the original threshold. Other cases,
        # including the original time and step limits, use the parent code.
        extra = (
            original <= waiting < target
            and self._deferred_steps < PARENT_LIMIT
            and (self._first_defer is None or now - self._first_defer < 0.340)
        )
        return False, extra

    def _apply_policy(self, now, running, waiting, *a, **kw):
        if self._last_full is not None and 0.005 < now - self._last_full < 0.125:
            self._recent.append(now - self._last_full)
        self._last_full = None
        if self.arm == "A" or not self.pending or not running or not waiting or not hasattr(self, "_state_groups"):
            return super().schedule(*a, **kw)
        age = now - min(r["q"] for r in self.pending.values())
        expired = (
            self.arm == "Z"
            or (self.arm in ("B", "S") and self._deferred_steps >= STEP_LIMIT)
            or (self.arm in ("B", "T") and age >= AGE_LIMIT_SECONDS)
        )
        if self.arm in ("P", "R", "F"):
            expired, self._extra_hold = self._fill(now, running, waiting, age)
        if expired:
            self._deferred_steps = PARENT_LIMIT
        if not self._extra_hold:
            return super().schedule(*a, **kw)
        first, steps = self._first_defer, self._deferred_steps
        try:
            out = super().schedule(*a, **kw)
        finally:
            self._extra_hold = False
        if out.scheduled_new_reqs or self._deferred_steps:
            raise RuntimeError("Unexpected admission or parent deferral in extended window")
        self._first_defer = now if first is None else first
        self._deferred_steps = steps + 1
        self.steps["extra_hold"] += 1
        return out

    def schedule(self, *a, **kw):
        if not self.seq:
            return super().schedule(*a, **kw)
        now = time.monotonic()
        for r in self.pending.values():
            if r["first"] is None:
                r["first"] = now
            else:
                r["defer" if self.previous else "other"] += now - r["prev"]
            r["prev"] = now
        running, waiting = self.get_request_counts()
        out = self._apply_policy(now, running, waiting, *a, **kw)
        self.previous = self._deferred_steps > 0
        admitted = out.scheduled_new_reqs
        if self.previous and admitted:
            raise RuntimeError("unexpected admission")
        if self.previous:
            self.steps["defer_steps"] += 1
        if admitted:
            self.steps["admit_steps"] += 1
        if out.total_num_scheduled_tokens:
            n = len(out.num_scheduled_tokens)
            if not admitted and out.total_num_scheduled_tokens == 4 * n:
                self.steps["full_like"] += 1
                self._last_full = now
            elif admitted and running:
                self.steps["joined_running"] += 1
        for item in admitted:
            key = item.req_id
            r = self.pending.pop(key)
            stamp = event(self.requests[key], "SCHEDULED")
            if stamp is None or stamp < r["q"]:
                raise RuntimeError("Missing or invalid SCHEDULED event")
            self.observed.append(
                dict(
                    queue=stamp - r["q"],
                    first=r["first"] - r["q"],
                    before_add=r["add"] - r["q"],
                    defer=r["defer"],
                    other=r["other"],
                    dispatch=stamp - now,
                )
            )
        return out

    def export(self):
        if self.seq == 0:
            return
        if self.pending or not self.observed:
            raise RuntimeError("Incomplete wave")
        rows = self.observed
        result = dict(seq=self.seq, arm=self.arm, n=len(rows))
        for field in rows[0]:
            result[field + "_ms"] = 1000 * mean(r[field] for r in rows)
        result["max_queue_ms"] = 1000 * max(r["queue"] for r in rows)
        result["deferred_n"] = sum(r["defer"] > 0 for r in rows)
        result.update(
            {
                k: self.steps[k]
                for k in (
                    "defer_steps",
                    "admit_steps",
                    "joined_running",
                    "full_like",
                    "fill_checks",
                    "fill_expired",
                    "extra_hold",
                )
            }
        )
        with (self.directory / f"step-{self.seq}.json").open("x") as f:
            json.dump(result, f, allow_nan=False)
