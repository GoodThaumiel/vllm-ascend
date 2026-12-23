# SPDX-License-Identifier: Apache-2.0
"""Opt-in 14/6 scheduler for synchronous Query Rewrite with aligned prefix caching."""

import time

from vllm.logger import logger
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager


class RewriteScheduler(Scheduler):
    """Coalesce admissions into decode gaps, omit a private recurrent snapshot."""

    def _configure_rewrite(self):
        self._state_groups = [
            manager
            for manager in self.kv_cache_manager.coordinator.single_type_managers
            if isinstance(manager, MambaManager)
        ]
        if (
            len(self._state_groups) != 4
            or self.block_size != 896
            or self.cache_config.block_size != 896
            or self.hash_block_size != 896
            or self.mamba_partial_cache_hit
            or self.mamba_has_prefill_checkpoint_blocks
            or not self.need_mamba_block_aligned_split
            or self.scheduler_config.async_scheduling
            or self.max_num_scheduled_tokens != 16384
            or self.num_spec_tokens != 3
        ):
            raise RuntimeError("Qwen4 rewrite requires 4 state groups, block 896, sync, MNBT 16384 and MTP3")
        logger.info(
            "PC geometry verified block=%d hash=%d physical=%d state_groups=%d",
            self.block_size,
            self.hash_block_size,
            self.cache_config.block_size,
            len(self._state_groups),
        )
        self._deferred_steps = 0
        self._first_defer = None

    def _mamba_block_aligned_split(
        self, request, num_new_tokens, num_new_local_computed_tokens=0, num_external_computed_tokens=0
    ):
        clipped = super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )
        if clipped == num_new_tokens:
            return clipped
        start = num_new_local_computed_tokens
        end = start + num_new_tokens
        block = self.block_size
        # Only a complete suffix after an aligned local hit is eligible.
        # Keep cold, partial, resumed, shared-fork and transfer boundaries.
        if (
            start < block
            or start % block
            or not end % block
            or request.num_computed_tokens
            or num_external_computed_tokens
            or request.shared_prefix_boundary > start
            or end != request.num_prompt_tokens
            or end != request.num_tokens
            or start + clipped != end // block * block
            or not 0 < clipped < num_new_tokens
        ):
            return clipped
        self._omitted[request.request_id] = start // block, end // block
        return num_new_tokens

    def schedule(self, throttle_prefills=False):
        if not hasattr(self, "_state_groups"):
            self._configure_rewrite()
        running, waiting = self.get_request_counts()
        now = time.monotonic()
        target = min(14, max(2, round((running + waiting) * 0.47)))
        eligible = (
            running > 0
            and 0 < waiting < target
            and not self.kv_holding_waiting
            and not self.async_kv_waiting
            and not any(req.is_prefill_chunk for req in self.running)
        )
        if eligible and self._first_defer is None:
            self._first_defer = now
        defer = eligible and self._deferred_steps < 6 and now - self._first_defer < 0.340
        previous = self.max_num_active_reqs
        self._omitted = {}
        if defer:
            # Temporarily disallow new admissions. Backlogged KV loads and
            # in-progress prefill chunks have priority over this optimization.
            self._deferred_steps += 1
            self.max_num_active_reqs = min(previous, running)
        else:
            self._deferred_steps = 0
            self._first_defer = None
        try:
            output = super().schedule(throttle_prefills=throttle_prefills)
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
        return output
