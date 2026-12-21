# SPDX-License-Identifier: Apache-2.0
"""Install 310P implementations when the released Qwen4 architecture is resolved."""

from unittest.mock import patch

from vllm.models.qwen4_exp.amd import model, mtp, ple_layer

from vllm_ascend._310p.ops.qwen4_hc import GatedResidual310
from vllm_ascend._310p.ops.qwen4_ple import PLE310, HostTable, NGramEmbedding310
from vllm_ascend._310p.ops.qwen4_qsa import QSA310, DraftQSA310


class Qwen4ExpForConditionalGeneration(model.Qwen4ExpForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix="model"):
        # Do not change Qwen4Exp construction outside this release adapter.
        with (
            patch.object(model, "GatedResidual", GatedResidual310),
            patch.object(ple_layer, "PLEVocabParallelEmbedding", HostTable),
            patch.object(ple_layer, "Qwen4ExpNGramEmbedding", NGramEmbedding310),
            patch.object(model, "Qwen4ExpPLELayer", PLE310),
            patch.object(model, "Qwen4ExpQSAAttention", QSA310),
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.quant_config = vllm_config.quant_config

    @classmethod
    def get_mamba_specs_from_config(cls, vllm_config):
        specs = super().get_mamba_specs_from_config(vllm_config)
        return specs if vllm_config.cache_config.enable_prefix_caching else specs[:1]

    def load_weights(self, weights):
        description = getattr(self.quant_config, "quant_description", {})
        if description.get("optional", {}).get("qwen4_310p_quantize_experts_on_load", False):
            from vllm_ascend._310p.ops.qwen4_weights import quantize_fused_experts

            weights = quantize_fused_experts(weights)
        loaded = super().load_weights(weights)
        # 0.30's MoERunner delegates to RoutedExperts, but its loader reports
        # w13/w2 relative to the runner. Match only parameters actually loaded.
        names = dict(self.named_parameters())
        return {name if name in names else name.replace(".experts.w", ".experts.routed_experts.w") for name in loaded}


class Qwen4ExpMTP(mtp.Qwen4ExpMTP):
    """neusemi keeps MTP floating point, including the routed experts."""

    def __init__(self, *, vllm_config, prefix=""):
        with (
            patch.object(model, "GatedResidual", GatedResidual310),
            patch.object(mtp, "GatedResidual", GatedResidual310),
            patch.object(mtp, "get_draft_quant_config", return_value=None),
            patch.object(model, "Qwen4ExpQSAAttention", DraftQSA310),
        ):
            super().__init__(vllm_config=vllm_config, prefix=prefix)

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        names = dict(self.named_parameters())
        return {name if name in names else name.replace(".experts.w", ".experts.routed_experts.w") for name in loaded}
