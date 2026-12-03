import torch
import torch.nn.functional as F
import torch_npu
from vllm.model_executor.layers.layernorm import RMSNormGated

from vllm_ascend._310p.ops.prefill_q_norm import prefill_add_hidden_norm, prefill_hidden_norm, prefill_q_norm
from vllm_ascend.ops.layernorm import AscendGemmaRMSNorm, AscendRMSNorm


class AscendRMSNorm310(AscendRMSNorm):
    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is not None:
            x, _, residual = torch_npu.npu_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
            if self.bias is not None:
                x.add_(self.bias)
            return x, residual

        x, _ = torch_npu.npu_rms_norm(x, self.weight, self.variance_epsilon)
        if self.bias is not None:
            x.add_(self.bias)
        return x


class AscendGemmaRMSNorm310(AscendGemmaRMSNorm):
    def forward_oot(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        weight = 1.0 + self.weight
        if residual is not None:
            prefill_out = prefill_add_hidden_norm(x, residual, weight, self.variance_epsilon)
            if prefill_out is not None:
                return prefill_out
            orig_dtype = residual.dtype
            x = x + residual.to(x.dtype)
            residual = x.to(orig_dtype)
            x, _ = torch_npu.npu_rms_norm(x, weight, self.variance_epsilon)
            return x, residual

        hidden = prefill_hidden_norm(x, weight, self.variance_epsilon)
        if hidden is not None:
            return hidden
        prefill_out = prefill_q_norm(x, weight, self.variance_epsilon)
        if prefill_out is not None:
            return prefill_out
        out, _ = torch_npu.npu_rms_norm(x, weight, self.variance_epsilon)
        return out


class AscendRMSNormGated310(RMSNormGated):
    def _apply_activation(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "sigmoid":
            return torch.sigmoid(z)
        if self.activation in ("silu", "swish"):
            return F.silu(z)
        raise AssertionError(f"Unsupported activation: {self.activation}")

    def forward_oot(
        self,
        x: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.group_size is not None:
            return super().forward_native(x, z)

        if z is not None and not self.norm_before_gate:
            x = torch.mul(x, self._apply_activation(z))

        x, _ = torch_npu.npu_rms_norm(x, self.weight, self.eps)

        if z is not None and self.norm_before_gate:
            x = torch.mul(x, self._apply_activation(z))

        return x
