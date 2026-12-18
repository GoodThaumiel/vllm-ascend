# SPDX-License-Identifier: Apache-2.0
"""Serving defaults for the measured Qwen 35B-A3B TP2 geometry."""

import torch
from vllm.config import CUDAGraphMode

from vllm_ascend._310p.dflash_config import DFLASH_MAX_DRAFT_TOKENS
from vllm_ascend.ops.replayssm.cache import replayssm_sd_enabled

_PREFILL_OPTIONS = (
    "prefill_gdn_flat_cat",
    "prefill_gdn_index_ops",
    "prefill_qkvz_pad_row",
    "prefill_qkvz_nz",
    "prefill_output_proj_split",
    "prefill_splitfuse_query_split",
    "prefill_attn_q_norm",
    "prefill_moe_route_metadata",
    "prefill_wy_raw_input",
    "prefill_moe_exact_small_mixed",
)
_DFLASH_OPTIONS = (
    "decode_probe_gmm1",
    "decode_probe_gmm2",
    "decode_probe_moe_router",
    "dflash_device_handoff",
    "dflash_target_handoff",
    "dflash_device_draft_ids",
    "dflash_mixed_device_draft_ids",
    "dflash_inline_draft_slots",
    "dflash_fuse_sampled_prepare",
    "dflash_prepare_target_inputs",
    "dflash_sharded_target_argmax",
    "dflash_probe_screened_topk",
)
_CAPTURE_BATCHES = (1, 2, 3, 4, 8, 12, 16, 32, 48, 54, 64)


def apply_qwen36_310p_defaults(config) -> None:
    model = config.model_config
    text = getattr(model, "hf_text_config", None)
    parallel = config.parallel_config
    if (
        getattr(model, "architecture", None)
        not in ("Qwen3_5MoeForCausalLM", "Qwen3_5MoeForConditionalGeneration")
        or model.dtype != torch.float16
        or getattr(text, "hidden_size", None) != 2048
        or getattr(text, "num_hidden_layers", None) != 40
        or getattr(text, "num_experts", None) != 256
        or getattr(text, "num_experts_per_tok", None) != 8
        or parallel.tensor_parallel_size != 2
        or parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or config.use_v2_model_runner
    ):
        return

    options = dict(config.additional_config or {})
    config.additional_config = options
    for name in _PREFILL_OPTIONS:
        options.setdefault(name, True)

    spec = config.speculative_config
    if spec is None or spec.method != "dflash" or not 1 <= spec.num_speculative_tokens <= DFLASH_MAX_DRAFT_TOKENS:
        return
    if config.kv_transfer_config is not None:
        return
    # vLLM resolves its automatic async scheduler before applying platform
    # defaults. The 310P draft handoff owns request slots under MRv1 sync.
    config.scheduler_config.async_scheduling = False
    for name in _DFLASH_OPTIONS:
        options.setdefault(name, True)

    if replayssm_sd_enabled(config):
        # An explicit history variant takes precedence over the default pair kernel.
        options.setdefault(
            "decode_probe_replayssm_candidate_pairs",
            not options.get("decode_probe_replayssm_cube_history", False),
        )
        cache = config.cache_config
        if cache.mamba_cache_dtype == "auto":
            cache.mamba_cache_dtype = "float16"
        # The model validator runs before platform defaults and can already
        # have resolved "auto" to the checkpoint's SSM dtype.
        if cache.mamba_ssm_cache_dtype in ("auto", getattr(text, "mamba_ssm_dtype", None)):
            cache.mamba_ssm_cache_dtype = "float16"

    cc = config.compilation_config
    if model.enforce_eager or cc.cudagraph_mode == CUDAGraphMode.NONE:
        return
    if cc.cudagraph_mode is None:
        cc.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    if cc.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY and (
        cc.cudagraph_capture_sizes is None and cc.max_cudagraph_capture_size is None
    ):
        width = spec.num_speculative_tokens + 1
        max_rows = min(config.scheduler_config.max_num_seqs, config.scheduler_config.max_num_batched_tokens // width)
        cc.cudagraph_capture_sizes = [
            n * width for n in sorted({*_CAPTURE_BATCHES, min(max_rows, _CAPTURE_BATCHES[-1])}) if 0 < n <= max_rows
        ]
