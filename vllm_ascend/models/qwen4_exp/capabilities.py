# SPDX-License-Identifier: Apache-2.0
"""Hardware capability gates shared by Qwen4Exp model components."""

from vllm_ascend.ascend_config import tp_kernel_enabled
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)


def use_qsa_hotpath() -> bool:
    """Use the platform default or the explicitly requested TP4/TP8 trial."""
    if tp_kernel_enabled("qsa"):
        return True
    return get_current_hardware_profile().supports(HardwareCapability.QWEN4EXP_QSA_HOTPATH)
