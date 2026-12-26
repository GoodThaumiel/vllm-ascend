# SPDX-License-Identifier: Apache-2.0
"""Isolated A3 TP2 worker for long-prompt HC sequence parallelism."""

from functools import wraps

import torch
from qsa_serve import PackWideWorker
from vllm.config import CUDAGraphMode
from vllm.distributed import get_pcp_group, get_pp_group, get_tp_group, tensor_model_parallel_all_reduce
from vllm.forward_context import get_forward_context, is_forward_context_available

from vllm_ascend.models.common.ops.sequence_parallel import sp_all_gather, sp_reduce_scatter, sp_shard


def split_rows():
    if torch.compiler.is_compiling() or not is_forward_context_available():
        return False
    ctx = get_forward_context()
    desc = ctx.batch_descriptor
    return ctx.cudagraph_runtime_mode == CUDAGraphMode.NONE and desc is not None and desc.num_tokens >= 4096


def shard(x):
    return sp_shard(x) if split_rows() else x


def gather(x):
    return sp_all_gather(x) if split_rows() else x


def reduce_rows(x):
    if split_rows():
        return sp_reduce_scatter(x)
    return tensor_model_parallel_all_reduce(x)


def validate_parallel(pc):
    if (
        pc.tensor_parallel_size != 2
        or pc.pipeline_parallel_size != 1
        or pc.data_parallel_size != 1
        or pc.enable_expert_parallel
        or pc.use_sequence_parallel_moe
        or pc.enable_hc_sp
    ):
        raise RuntimeError("Hybrid HC requires TP2 DP1 PP1 without EP, native HC SP or sequence parallel MoE")


def bind_reducers(runners):
    # Validate the whole model before changing any reduction. A second reduction
    # at the caller silently doubles the routed result.
    if len(runners) < 40 or any(
        not r.moe_config.skip_final_all_reduce
        or r.moe_config.tp_size != 2
        or r.moe_config.is_sequence_parallel
        or r._get_shared_expert_parallel_mode().name != "TENSOR_PARALLEL"
        or r._should_reduce_routed_before_combine()
        for r in runners
    ):
        raise RuntimeError("Unexpected Qwen4 MoE reduction policy")
    for r in runners:
        r._q4_hybrid_caller_reduces = True


class HybridWorker(PackWideWorker):
    def load_model(self):
        from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
        from vllm_ascend.models.qwen4_exp import mtp
        from vllm_ascend.models.qwen4_exp.model import upstream_model, upstream_ple
        from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner

        if not get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_TP2_TRIAL):
            raise RuntimeError("Hybrid worker requires an A3 TP2 installation")
        if (get_tp_group().world_size, get_pp_group().world_size, get_pcp_group().world_size) != (2, 1, 1):
            raise RuntimeError("Expected a single isolated TP2 worker group")
        validate_parallel(self.vllm_config.parallel_config)
        targets = (upstream_model, mtp.upstream_mtp)
        bindings = (upstream_model, upstream_ple, mtp)
        if any(m.sp_all_gather is not sp_all_gather or m.sp_shard is not sp_shard for m in bindings):
            raise RuntimeError("Unexpected Qwen4 HC collective bindings")
        calls = [0, 0]

        def policy(i):
            def enabled(cfg):
                validate_parallel(cfg.parallel_config)
                calls[i] += 1
                return True

            return enabled

        saved = [m.is_hc_sequence_parallel_enabled for m in targets]
        try:
            for i, m in enumerate(targets):
                m.is_hc_sequence_parallel_enabled = policy(i)
            super().load_model()
        finally:
            for m, fn in zip(targets, saved):
                m.is_hc_sequence_parallel_enabled = fn
        if calls[0] < 41 or calls[1] < 1:
            raise RuntimeError(f"Unexpected Qwen4 constructor counts {calls}")
        runners = [m for m in self.model_runner.model.modules() if isinstance(m, AscendMoERunner)]
        bind_reducers(runners)
        # Each vLLM worker owns its interpreter. Only these Qwen4 bindings change.
        for mod in bindings:
            mod.sp_shard = shard
            mod.sp_all_gather = gather
        # PLE embeddings and the backbone must agree on the row count,
        # including the replicated torch.compile warmup.
        upstream_model.sp_reduce_scatter = reduce_rows
        upstream_ple.sp_reduce_scatter = reduce_rows
        print("Q4_HYBRID", self.rank, calls, len(runners), flush=True)

    def compile_or_warm_up_model(self):
        result = super().compile_or_warm_up_model()
        from vllm.v1.worker.gpu import model_runner as runner

        original = runner.set_forward_context

        @wraps(original)
        def choose(*args, **kwargs):
            if kwargs.get("cudagraph_runtime_mode") == CUDAGraphMode.NONE and (kwargs.get("num_tokens") or 0) >= 4096:
                kwargs["skip_compiled"] = True
            return original(*args, **kwargs)

        runner.set_forward_context = choose
        return result
