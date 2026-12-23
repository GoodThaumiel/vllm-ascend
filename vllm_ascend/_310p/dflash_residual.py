# SPDX-License-Identifier: Apache-2.0
"""Range protection for the unquantized Qwen4 DFlash2 draft on 310P."""

import torch
from torch import nn


class DraftResidualNorm(nn.Module):
    """Keep both residual branches in FP32 until after normalization."""

    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.variance_epsilon = norm.variance_epsilon

    def forward(self, x, residual):
        total = x.float() + residual.float()
        inv = torch.rsqrt((total * total).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (total * inv * self.weight.float()).to(self.weight.dtype), total


class DraftMLP(nn.Module):
    """Keep FP16 TP linears but give SwiGLU and the down reduction extra range."""

    def __init__(self, mlp):
        super().__init__()
        self.gate_up_proj = mlp.gate_up_proj
        self.act_fn = mlp.act_fn
        self.down_proj = mlp.down_proj

    def forward(self, x):
        gate_up, _ = self.gate_up_proj(x)
        gate, up = gate_up.chunk(2, dim=-1)
        # Only the up branch is linear. Keep the gate entering SiLU unchanged.
        # Undo the power-of-two scaling after the TP sum, before the output conv.
        act = self.act_fn(torch.cat((gate, up * (1.0 / 64)), dim=-1))
        result, _ = self.down_proj(act)
        return result.float() * 64.0


def enable_fp32_residual(core):
    """Install after loading weights and before registering hooks or capturing graphs."""
    for i, layer in enumerate(core.layers):
        if i:
            layer.input_layernorm = DraftResidualNorm(layer.input_layernorm)
        layer.post_attention_layernorm = DraftResidualNorm(layer.post_attention_layernorm)
        layer.mlp = DraftMLP(layer.mlp)
        layer.attention_conv.fp32_output = True
        layer.mlp_conv.fp32_output = True
    core.norm = DraftResidualNorm(core.norm)
