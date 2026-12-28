# SPDX-License-Identifier: Apache-2.0
"""Opt-in MSTX attribution for the synchronous 310P DFlash handoff."""

from functools import wraps
from itertools import count

from torch_npu.npu import mstx


def _wrap(owner, name, component, should_trace):
    original = getattr(owner, name)
    if getattr(original, "_dflash_handoff_profile", False):
        return
    calls = count(1)

    @wraps(original)
    def traced(self, *args, **kwargs):
        if not should_trace(self):
            return original(self, *args, **kwargs)
        label = f"DFV/{component}/{name}/{next(calls)}"
        marker = mstx.range_start(label)
        try:
            return original(self, *args, **kwargs)
        finally:
            mstx.range_end(marker)

    traced._dflash_handoff_profile = True
    setattr(owner, name, traced)


def install_engine_trace():
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.executor.multiproc_executor import MultiprocExecutor

    def is_dflash(obj):
        config = getattr(obj, "vllm_config", None)
        spec = getattr(config, "speculative_config", None)
        return getattr(spec, "method", None) == "dflash"

    for name in (
        "schedule",
        "_update_after_schedule",
        "update_from_output",
        "update_draft_token_ids",
        "_make_cached_request_data",
    ):
        _wrap(Scheduler, name, "scheduler", is_dflash)
    for name in ("execute_model", "sample_tokens", "take_draft_token_ids"):
        _wrap(MultiprocExecutor, name, "ipc", is_dflash)
    for name in ("step", "post_step"):
        _wrap(EngineCore, name, "engine", lambda core: is_dflash(core.scheduler))


def install_worker_trace(runner_cls):
    def in_profile(runner):
        return 0 <= runner._dflash_trace_step < runner._dflash_trace_limit

    for name in (
        "_update_states",
        "_wait_num_accepted_tokens",
        "_build_attention_metadata",
        "_get_draft_token_ids_cpu",
        "_prepare_input_ids",
        "_select_resident_target_inputs",
        "_prepare_resident_target_inputs",
        "_stage_target_mrope_positions",
        "_update_full_graph_params_if_needed",
        "_stage_resident_dflash_drafts",
        "_read_back_consumed_dflash_drafts",
        "_bookkeeping_sync",
    ):
        _wrap(runner_cls, name, "worker", in_profile)
