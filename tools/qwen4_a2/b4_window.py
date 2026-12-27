# SPDX-License-Identifier: Apache-2.0
"""Qwen4 full serving with the pinned MRV2 engine and one pending verification batch."""

from functools import wraps
from hashlib import sha256
from pathlib import Path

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
            raise RuntimeError("B4 V2 requires async MTP3, TP4/8, PP1 DP1 and two physical slots")
        if sha256(Path(core.__file__).read_bytes()).hexdigest() != ENGINE_SHA:
            raise RuntimeError("B4 relay requires vLLM 65ada0c40 unmodified core.py. Omit --b4-v2 for stock full")
        old = core.EngineCore.step_with_batch_queue
        if getattr(old, "b4_relay", False) or old is not core.EngineCoreProc.step_with_batch_queue:
            raise RuntimeError("Unexpected engine dispatch")
        super().__init__(*args, **kwargs)
        # Local serve starts one engine per process. Remove this adapter when
        # upstream separates the physical queue size from the submission cap.
        core.EngineCore.step_with_batch_queue = relay(self, old)
        print(f"B4_RELAY TP{p.tensor_parallel_size} slots=2 pending=1", flush=True)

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
