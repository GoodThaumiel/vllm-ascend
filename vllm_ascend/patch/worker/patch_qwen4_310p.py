# SPDX-License-Identifier: Apache-2.0
"""Install 310P implementations when the released Qwen4 architecture is resolved."""

from unittest.mock import patch

from vllm.models.qwen4_exp.amd import model, mtp, ple_layer

from vllm_ascend._310p.ops.qwen4_hc import GatedResidual310
from vllm_ascend._310p.ops.qwen4_ple import PLE310, HostTable, NGramEmbedding310
from vllm_ascend._310p.ops.qwen4_qsa import QSA310, DraftQSA310


class Qwen4ExpForConditionalGeneration(model.Qwen4ExpForConditionalGeneration):
    supports_eagle3 = True
    has_own_lm_head = False
    has_own_embed_tokens = False
    _aux_layers = ()

    def get_eagle3_default_aux_hidden_state_layers(self):
        return (0, 3, 28, 35, 39)

    def set_aux_hidden_state_layers(self, layers):
        # 0.30 predates Qwen4 hc_mix. Expose this layer's post-HC,
        # pre-attention input (including PLE), not the four residual streams.
        blocks = self.language_model.model.layers
        if not layers or list(layers) != sorted(set(layers)) or min(layers) < 0 or max(layers) >= len(blocks):
            raise ValueError(f"Invalid Qwen4 hc_mix layer IDs: {layers}")
        self._aux_layers = tuple(layers)
        for i in layers:
            blocks[i].attn_hyper_connection.capture_aux = True

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if not self._aux_layers:
            return super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
        mixers = [self.language_model.model.layers[i].attn_hyper_connection for i in self._aux_layers]
        try:
            hidden = super().forward(input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)
            return hidden, [m.aux_hidden for m in mixers]
        finally:
            for m in mixers:
                m.aux_hidden = None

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
