# SPDX-License-Identifier: Apache-2.0
"""Bound interference from backlogged cold prompts, in arrival order."""

from vllm_ascend.models.qwen4_exp.rewrite_scheduler import RewriteScheduler


class PromptWindow(RewriteScheduler):
    """Temporarily throttle admission, preserving FCFS and the scheduler token budget."""

    _limit = None
    _closed = False
    _last = None
    _cost = 0

    def _head_cost(self):
        head = self.waiting.peek_request()
        if head.num_computed_tokens or head.resumable or head.num_prompt_tokens < 3072:
            return 0
        if self._last != head.request_id:
            # A read-only probe, no events, cache references, or counter updates.
            cached = self.kv_cache_manager.get_num_cached_tokens(head)
            self._cost = max(0, head.num_prompt_tokens - cached)
            self._last = head.request_id
        return self._cost

    def _window(self, running, waiting, previous):
        if not running or not waiting:
            self._closed = False
            self._limit = self._last = None
        if (
            not waiting
            or self.kv_holding_waiting
            or self.async_kv_waiting
            or self.num_waiting_for_streaming_input
            or previous <= 8
        ):
            return previous
        if not self._closed:
            cost = self._head_cost()
            if cost < 3072:
                self._limit = None
                return previous
            # Admit more requests when prefill is cheaper. Limit only the
            # admission of new work. The public client count stays unchanged.
            self._limit = min(previous, 12 if cost >= 12288 else 16 if cost >= 6144 else 24)
            if running < self._limit or self._limit == previous:
                return self._limit
            self._closed = True
        if running > self._limit // 4:
            return min(running, previous)
        self._closed = False
        self._last = None
        return self._window(running, waiting, previous)

    def schedule(self, throttle_prefills=False):
        previous = self.max_num_active_reqs
        try:
            self.max_num_active_reqs = self._window(*self.get_request_counts(), previous)
            return super().schedule(throttle_prefills=throttle_prefills)
        finally:
            self.max_num_active_reqs = previous
