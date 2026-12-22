# SPDX-License-Identifier: Apache-2.0
"""HC=4 gated residual glue for the 0.30 AMD delayed-combine weight layout."""

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import torch
from vllm.models.qwen4_exp.amd.hyperconnection import GatedResidual


@lru_cache(maxsize=1)
def load_hc():
    root = Path(__file__).resolve().parents[3]
    binding = root / "experimental/qwen4_310p/build/libqwen4_310p_torch.so"
    if not binding.is_file():
        raise FileNotFoundError(f"Build experimental/qwen4_310p first, missing {binding}")
    torch.ops.load_library(str(binding))


def projection_rows(n):
    """Avoid measured FP16 NZ slow tiles on 310P3. Keep decode unchanged."""
    # Measured CANN 9.2.1 ranges, not a generic multiple-of-16 rule.
    # See experimental/qwen4_310p/LOOP_723544c.md.
    if 3601 <= n < 3648 and n != 3616:
        return 3648
    if 3649 <= n <= 3712 and n != 3696:
        return 3776
    if n == 3800:
        return 3840
    if n == 3968:
        return 4096
    return n


@lru_cache(maxsize=1)
def _signed_gate():
    # Old libraries accept only two arguments. Keep both halves on the
    # same convention when swapping between the two builds.
    return any(a.name == "negative" for a in torch.ops.qwen4_310p.hc_silu.default._schema.arguments)


def _can_fuse_up(n, layer):
    # The Q4 replicated projection is bias-free and unquantized. Only the
    # 310P NZ layout has the physical stride consumed directly by L0B.
    if not (3600 <= n <= 3712) or not hasattr(torch.ops.qwen4_310p, "project_gate"):
        return False
    import torch_npu

    from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

    w = layer.weight
    return (
        w.dtype == torch.float16
        and w.shape == (8192, 256)
        and w.is_contiguous()
        and w.storage_offset() == 0
        and layer.bias is None
        and torch_npu.get_npu_format(w) == ACL_FORMAT_FRACTAL_NZ
    )


def grouped_norm(layer, x):
    # HC at the first layer / PLE boundary has no pending injection. PLE's
    # query, key and convolution use the same four independent RMS groups.
    if (
        x.device.type == "npu"
        and x.ndim == 2
        and x.shape[1] == 8192
        and layer.group_size == 2048
        and x.dtype == layer.weight.dtype == torch.float16
        and hasattr(torch.ops.qwen4_310p, "affine")
    ):
        # Retain the reference FP32 reduction tree and rsqrt even for decode.
        # A one-ULP change in the grouped RMS can alter a later greedy token.
        eps = layer.eps if hasattr(layer, "eps") else layer.variance_epsilon
        x = x.contiguous()
        r = torch.ops.qwen4_310p.square(x).view(-1, 4, 2048)
        inverse = torch.rsqrt(r.mean(dim=-1, keepdim=True) + eps).reshape(-1, 4)
        return torch.ops.qwen4_310p.affine(x, layer.weight, torch.cat((inverse, inverse), dim=1))
    return layer(x)


class GatedResidual310(GatedResidual):
    def __init__(self, config, use_combine=True, prefix=""):
        if (config.hc_count, config.hidden_size, config.hc_lowrank) != (4, 2048, 256):
            raise ValueError("310P HC requires 4 streams, width 2048 and rank 256")
        load_hc()
        super().__init__(replace(config, params_dtype=torch.float16), use_combine=use_combine, prefix=prefix)

    def _mix(self, x, normalized):
        n = x.size(0)
        fused = _can_fuse_up(n, self.input_mix_weight_up)
        packed = fused and self.use_combine and hasattr(torch.ops.qwen4_310p, "group_norm")
        signed = packed and _signed_gate()
        injection = None
        if self.use_combine:
            projected = self.input_mix_weight_down_block_inject(normalized)
            # Trim temporary down-projection padding before transposing K.
            # Bias-free W: -(W @ low) = W @ (-low). Move the negation
            # before expansion, preserving positive injection channels.
            if signed:
                activated = torch.ops.qwen4_310p.hc_silu(projected[:n], True, True)
            elif packed:
                activated = torch.ops.qwen4_310p.hc_silu(projected[:n], True)
            else:
                activated = torch.ops.qwen4_310p.hc_silu(projected)
            injection = projected[:, 256:260]
        else:
            down = self.input_mix_weight_down(normalized)
            activated = torch.nn.functional.silu(down.float() * 0.25).half()
        if fused:
            # Only the low-rank down projection needs the previous shape hint.
            args = normalized[:n], activated[:n], self.input_mix_weight_up.weight
            if signed:
                mixed = torch.ops.qwen4_310p.project_gate(*args, True, 2)  # pre-negated, 96 rows
            elif packed:
                mixed = torch.ops.qwen4_310p.project_gate(*args, True)
            else:
                mixed = torch.ops.qwen4_310p.project_gate(*args)
            if injection is not None:
                injection = injection[:n]
        else:
            up = self.input_mix_weight_up(activated)
            if normalized.size(0) != n:
                normalized, up = normalized[:n], up[:n]
                if injection is not None:
                    injection = injection[:n]
            width = 256 if x.size(0) == 1 else 512 if x.size(0) < 4 else 2048
            mixed = torch.ops.qwen4_310p.gate_mix(normalized, up.contiguous(), width)
        if getattr(self, "capture_aux", False):
            self.aux_hidden = mixed
        return x, mixed, injection

    def mix(self, hidden_states):
        return self._mix(hidden_states, grouped_norm(self.hc_norm, hidden_states))

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        x, normalized = torch.ops.qwen4_310p.combine_norm(
            hidden_states.contiguous(),
            prev_block_output.contiguous(),
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            projection_rows(hidden_states.size(0)),
        )
        return self._mix(x, normalized)

    def combine(self, hidden_states, block_output, injection):
        # The PLE boundary consumes the materialized HC state before the next norm.
        if hidden_states.device.type == "npu" and hasattr(torch.ops.qwen4_310p, "combine"):
            return torch.ops.qwen4_310p.combine(hidden_states.contiguous(), block_output.contiguous(), injection)
        scale = 2 * torch.sigmoid(injection.float() * 0.25)
        update = block_output.float()[:, None, :] * scale[:, :, None]
        return (hidden_states.float() + update.flatten(1)).half()
