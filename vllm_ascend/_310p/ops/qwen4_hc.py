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


class GatedResidual310(GatedResidual):
    def __init__(self, config, use_combine=True, prefix=""):
        if (config.hc_count, config.hidden_size, config.hc_lowrank) != (4, 2048, 256):
            raise ValueError("310P HC requires 4 streams, width 2048 and rank 256")
        load_hc()
        super().__init__(replace(config, params_dtype=torch.float16), use_combine=use_combine, prefix=prefix)

    def _mix(self, x, normalized):
        injection = None
        if self.use_combine:
            projected = self.input_mix_weight_down_block_inject(normalized)
            activated = torch.ops.qwen4_310p.hc_silu(projected)
            injection = projected[:, 256:260]
        else:
            down = self.input_mix_weight_down(normalized)
            activated = torch.nn.functional.silu(down.float() * 0.25).half()
        up = self.input_mix_weight_up(activated)
        if normalized.size(0) != x.size(0):
            n = x.size(0)
            normalized, up = normalized[:n], up[:n]
            if injection is not None:
                injection = injection[:n]
        width = 256 if x.size(0) == 1 else 512 if x.size(0) < 4 else 2048
        mixed = torch.ops.qwen4_310p.gate_mix(normalized, up.contiguous(), width)
        return x, mixed, injection

    def mix(self, hidden_states):
        return self._mix(hidden_states, self.hc_norm(hidden_states))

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
        scale = 2 * torch.sigmoid(injection.float() * 0.25)
        update = block_output.float()[:, None, :] * scale[:, :, None]
        return (hidden_states.float() + update.flatten(1)).half()
