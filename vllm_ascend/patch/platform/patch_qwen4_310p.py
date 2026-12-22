# SPDX-License-Identifier: Apache-2.0
"""Map released Qwen4 names onto the 0.30 experimental config on 310P."""

from functools import wraps

import torch
from vllm.config import CUDAGraphMode
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, Qwen4ExpForConditionalGenerationConfig
from vllm.models.qwen4_exp.config import Qwen4ExpConfig
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.engine.core import EngineCore

from vllm_ascend._310p.qwen4_config import QWEN4_ARCHITECTURES


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        # Do not mutate the nested checkpoint dictionary shared by HF parsers.
        config = dict(config_dict, model_type="qwen4_exp")
        for section in ("text", "vision"):
            key = f"{section}_config"
            if isinstance(config.get(key), dict):
                config[key] = dict(config[key], model_type=f"qwen4_exp_{section}")
        return Qwen4ExpConfig.from_dict(config, **kwargs)


class Qwen4Moe310Config(Qwen4ExpForConditionalGenerationConfig):
    @staticmethod
    def verify_and_update_config(vllm_config):
        from copy import copy

        base = vllm_config
        if getattr(vllm_config.speculative_config, "method", None) == "dflash":
            # Keep PLE/PP checks and text-only RoPE normalization. Validate
            # the additional draft family below, outside 0.30's allowlist.
            base = copy(vllm_config)
            base.speculative_config = None
        Qwen4ExpForConditionalGenerationConfig.verify_and_update_config(base)
        model = vllm_config.model_config
        cache = vllm_config.cache_config
        if model.multimodal_config is None or not model.multimodal_config.language_model_only:
            raise ValueError("Qwen4 310P requires --language-model-only")
        if model.dtype != torch.float16 or cache.mamba_ssm_cache_dtype != "float16":
            raise ValueError("Qwen4 310P requires --dtype float16 --mamba-ssm-cache-dtype float16")
        if vllm_config.use_v2_model_runner or vllm_config.scheduler_config.async_scheduling:
            raise ValueError("Qwen4 310P requires VLLM_USE_V2_MODEL_RUNNER=0 --no-async-scheduling")
        if not model.enforce_eager and vllm_config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY:
            raise ValueError("Qwen4 310P requires FULL_DECODE_ONLY or --enforce-eager")
        spec = vllm_config.speculative_config
        if vllm_config.kv_transfer_config or cache.use_replayssm:
            raise ValueError("Qwen4 310P does not support KV transfer or AR ReplaySSM")
        if spec is not None:
            if spec.method not in ("mtp", "dflash") or not 1 <= spec.num_speculative_tokens <= 7:
                raise ValueError("Qwen4 310P requires MTP or DFlash2 with 1–7 draft tokens")
            if spec.method == "dflash":
                draft = spec.draft_model_config.hf_config
                opts = getattr(draft, "dflash_config", {}) or {}
                if (
                    "DFlash2DraftModel" not in draft.architectures
                    or draft.head_dim != 256
                    or draft.hidden_size != 2048
                    or draft.sliding_window != 2048
                    or draft.num_hidden_layers != 5
                    or draft.num_key_value_heads != 2
                    or draft.num_attention_heads != 16
                    or draft.vocab_size != model.hf_text_config.vocab_size
                    or list(draft.layer_types) != ["sliding_attention"] * 5
                    or (
                        model.hf_text_config.num_hidden_layers == 40
                        and tuple(draft.eagle_aux_hidden_state_layer_ids) != (0, 3, 28, 35, 39)
                    )
                    or opts.get("sample_from_anchor", False)
                    or opts.get("causal", True)
                    or spec.draft_sample_method != "greedy"
                ):
                    raise ValueError("Qwen4 310P requires the RedHatAI DFlash2 sliding drafter and greedy sampling")
                # Text positions coincide across all rotary axes. Keep the full
                # frequency table and use the existing packed 1-D query path.
                params = dict(draft.rope_parameters)
                params.pop("mrope_section", None)
                draft.rope_parameters = params
                # The unscaled draft checkpoint advertises 1M positions. Limit
                # its table to the serving context plus speculative lookahead.
                if params.get("rope_type") == "default" and model.max_model_len > 0:
                    draft.max_position_embeddings = min(
                        draft.max_position_embeddings, model.max_model_len + spec.num_speculative_tokens + 1
                    )
            if not (vllm_config.additional_config or {}).get("replayssm_sd"):
                raise ValueError("Qwen4 310P speculative decoding requires additional_config.replayssm_sd")
            if not cache.enable_prefix_caching or spec.disable_padded_drafter_batch:
                raise ValueError("Qwen4 310P speculative decoding requires prefix caching and padded draft batches")
        if cache.enable_prefix_caching and (
            cache.mamba_cache_mode != "align"
            or cache.prefix_match_unit not in (None, cache.block_size)
            or cache.enable_mamba_fine_grained_prefix_cache
        ):
            raise ValueError("Qwen4 310P prefix caching requires whole pages, --mamba-cache-mode align")
        if vllm_config.parallel_config.tensor_parallel_size not in (1, 2):
            raise ValueError("Qwen4 310P supports TP1 for reduced tests and TP2 for serving")


_CONFIG_REGISTRY.setdefault("qwen4_moe", Qwen4MoeConfig)
for architecture in QWEN4_ARCHITECTURES:
    MODELS_CONFIG_MAP[architecture] = Qwen4Moe310Config


_original_init = EngineCore.__init__


@wraps(_original_init)
def _init_with_mtp_prefix(self, vllm_config, *args, **kwargs):
    _original_init(self, vllm_config, *args, **kwargs)
    if (
        vllm_config.model_config.architecture not in QWEN4_ARCHITECTURES
        or getattr(vllm_config.speculative_config, "method", None) != "mtp"
        or self.request_block_hasher is None
    ):
        return
    # Local 310P skips EAGLE's whole-block drop. A draft KV row at
    # position p also consumes token p+1. Disambiguate only that boundary,
    # keeping the original chained hashes (including salts and LoRA) intact.
    base = self.request_block_hasher
    size = self.scheduler.hash_block_size
    digest = get_hash_fn_by_name(vllm_config.cache_config.prefix_caching_hash_algo)

    def hash_prompt(request):
        hashes = base(request)
        prompt = request.prompt_token_ids
        for i, key in enumerate(hashes):
            end = (len(request.block_hashes) + i + 1) * size
            if end < request.num_prompt_tokens:
                hashes[i] = BlockHash(digest((key, prompt[end])))
        return hashes

    self.request_block_hasher = hash_prompt


EngineCore.__init__ = _init_with_mtp_prefix
