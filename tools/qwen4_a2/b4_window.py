# SPDX-License-Identifier: Apache-2.0
"""Qwen4 full serving with the pinned MRV2 engine and a selectable verification queue depth."""

import math
import time
from functools import wraps
from hashlib import sha256
from pathlib import Path

from b4_boundary import boundary
from b4_contract import TP_SIZES
from prompt_window import PromptWindow
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager

ENGINE_SHA = "7d1fd5b0f520a087e26459a06f9161e5ad710f71e9e39b5c1d8380d72c32a973"


def relay(scheduler, original):
    @wraps(original)
    def advance(engine):
        if engine.scheduler is not scheduler:
            return original(engine)
        q = engine.batch_queue
        size = engine.batch_queue_size
        if not (
            engine.async_scheduling
            and size == 2
            and q is not None
            and q.maxlen == size
            and not q
            and engine.deferred_step is None
            and not engine.is_mm_encoder_only
            and not engine.is_pooling_model
            and engine.use_spec_decode
        ):
            raise RuntimeError("Unsupported B4 MRV2 queue state")
        # In this specific engine the two reads guard admission and early
        # return. Keep the physical queue and both MRV2 buffers unchanged.
        engine.batch_queue_size = 1
        try:
            result = original(engine)
        finally:
            engine.batch_queue_size = size
        if q is not engine.batch_queue or q or engine.deferred_step is not None:
            raise RuntimeError("B4 relay requires a drained target queue")
        return result

    advance.b4_relay = True
    return advance


class B4Window(PromptWindow, AsyncScheduler):
    """Reuse the regular full prompt policy, then dispatch through AsyncScheduler."""

    pending = 1
    engine_probe = False

    def __init__(self, *args, **kwargs):
        from vllm.v1.engine import core

        cfg = kwargs["vllm_config"]
        p = cfg.parallel_config
        if not (
            p.tensor_parallel_size in TP_SIZES
            and p.pipeline_parallel_size == p.data_parallel_size == 1
            and cfg.scheduler_config.async_scheduling
            and cfg.scheduler_config.async_scheduling_depth == 2
            and cfg.max_concurrent_batches == 2
            and cfg.speculative_config.num_speculative_tokens == 3
        ):
            raise RuntimeError("B4 requires async MTP3, TP2/4/8, PP1 DP1 and two physical slots")
        if sha256(Path(core.__file__).read_bytes()).hexdigest() != ENGINE_SHA:
            raise RuntimeError("B4 relay requires vLLM 65ada0c40 unmodified core.py. Check the pinned core version")
        old = core.EngineCore.step_with_batch_queue
        if getattr(old, "b4_relay", False) or old is not core.EngineCoreProc.step_with_batch_queue:
            raise RuntimeError("Unexpected engine dispatch")
        super().__init__(*args, **kwargs)
        # Local serve starts one engine per process. Remove this adapter when
        # upstream separates the physical queue size from the submission cap.
        if self.pending == 1:
            core.EngineCore.step_with_batch_queue = relay(self, old)
        # pending=2 retains the unmodified vLLM two-slot method, including
        # deferred steps and queue draining. No change to physical buffers.
        if self.engine_probe:
            from b4_engine_probe import install

            install(core.EngineCore, self, cfg.profiler_config.torch_profiler_dir, self.pending)
        print(
            f"B4_RELAY TP{p.tensor_parallel_size} slots=2 pending={self.pending} probe={self.engine_probe}", flush=True
        )

    def _configure_rewrite(self):
        state = [m for m in self.kv_cache_manager.coordinator.single_type_managers if isinstance(m, MambaManager)]
        if not (
            len(state) == 4
            and self.block_size == self.cache_config.block_size == self.hash_block_size == 896
            and not self.mamba_partial_cache_hit
            and not self.mamba_has_prefill_checkpoint_blocks
            and self.need_mamba_block_aligned_split
            and self.max_num_scheduled_tokens == 16384
            and self.num_spec_tokens == 3
        ):
            raise RuntimeError("Unexpected B4 Qwen4 KV geometry")
        self._state_groups = state
        self._deferred_steps = 0
        self._first_defer = None
        print("B4 async PC geometry verified block=896 groups=4", flush=True)

    def _mamba_block_aligned_split(
        self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
    ):
        if request.num_output_placeholders or request.num_output_placeholder_steps or request.resumable:
            return AsyncScheduler._mamba_block_aligned_split(
                self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
            )
        return super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )


class B4V3Window(B4Window):
    """Use uncached prompt rows to bound low-load admission delay."""

    _initial = False
    _cold_rid = None

    def _configure_rewrite(self):
        super()._configure_rewrite()
        co = self.kv_cache_manager.coordinator
        if not (
            self.cache_config.prefix_cache_retention_interval == co.retention_interval == 1792
            and co.scheduler_block_size == 896
        ):
            raise RuntimeError("B4 V3 requires 1792 retention with 896-token blocks")

    def _mamba_block_aligned_split(
        self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
    ):
        args = (request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens)
        clipped = super()._mamba_block_aligned_split(*args)
        action = boundary(
            request,
            self.block_size,
            num_new_tokens,
            clipped,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
            self._initial,
            self._cold_rid,
        )
        if action == 1:
            self._cold_rid = request.request_id
            return 2 * self.block_size
        if action == 2:
            self._omitted[request.request_id] = (2, 3)
            return num_new_tokens
        return clipped

    def _admission(self, running, waiting):
        total = running + waiting
        target = min(14, max(2, round(total * 0.47)))
        if (
            not running
            or not waiting
            or total > 8
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or self.num_waiting_for_streaming_input
            or len(self.waiting) != waiting
            or any(req.is_prefill_chunk for req in self.running)
            or any(req.resumable or req.num_computed_tokens for req in self.waiting)
        ):
            return target, False
        rows = running * 4 + sum(
            max(1, req.num_prompt_tokens - self.kv_cache_manager.get_num_cached_tokens(req)) for req in self.waiting
        )
        if rows < 512 or rows > 896:
            target = max(target, min(4, math.ceil(total * 0.55)))
        return target, 640 <= rows <= 896 and self._deferred_steps > 0

    def schedule(self, throttle_prefills=False):
        if not hasattr(self, "_state_groups"):
            self._configure_rewrite()
        running, waiting = self.get_request_counts()
        now = time.monotonic()
        self._initial = not running and waiting == 1
        if not running:
            self._cold_rid = None
        target, stop = self._admission(running, waiting)
        eligible = (
            running > 0
            and 0 < waiting < target
            and not self.kv_holding_waiting
            and not self.async_kv_waiting
            and not any(req.is_prefill_chunk for req in self.running)
        )
        if eligible and self._first_defer is None:
            self._first_defer = now
        defer = eligible and not stop and self._deferred_steps < 6 and now - self._first_defer < 0.340
        previous = self.max_num_active_reqs
        self._omitted = {}
        self.max_num_active_reqs = self._window(running, waiting, previous)
        if defer:
            # Temporarily disallow new admissions. Backlogged KV loads and
            # in-progress prefill chunks have priority over this optimization.
            self._deferred_steps += 1
            self.max_num_active_reqs = min(self.max_num_active_reqs, running)
        else:
            self._deferred_steps = 0
            self._first_defer = None
        try:
            output = AsyncScheduler.schedule(self, throttle_prefills=throttle_prefills)
        finally:
            self.max_num_active_reqs = previous
        # Check before executing the batch. Never publish a recurrent checkpoint
        # for a boundary where the forward has not actually written a state.
        for rid, (lo, hi) in self._omitted.items():
            if rid not in output.num_scheduled_tokens:
                continue
            for manager in self._state_groups:
                slots = manager.req_to_blocks[rid]
                if len(slots) <= hi or slots[hi].is_null or not all(slots[j].is_null for j in range(lo, hi)):
                    raise RuntimeError("Unexpected recurrent checkpoint allocation")
        if self._cold_rid is not None:
            rid = self._cold_rid
            tokens = output.num_scheduled_tokens.get(rid, 0)
            if self._initial and tokens:
                if tokens != 1792 or any(
                    not g.req_to_blocks[rid][0].is_null or g.req_to_blocks[rid][1].is_null for g in self._state_groups
                ):
                    raise RuntimeError("Invalid initial recurrent checkpoint")
            elif tokens or self._initial:
                self._cold_rid = None
        return output


class B4V3TwoWindow(B4V3Window):
    pending = 2


class B4V3ProbeWindow(B4V3Window):
    engine_probe = True


class B4V3TwoProbeWindow(B4V3TwoWindow):
    engine_probe = True
