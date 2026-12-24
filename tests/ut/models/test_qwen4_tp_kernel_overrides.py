# SPDX-License-Identifier: Apache-2.0
"""Check explicit enablement separately from hardware eligibility."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from vllm_ascend import ascend_config
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile


def config(**kwargs):
    return ascend_config.AscendConfig(sparse_kv_offload_config=None, **kwargs)


def engine(tp=4, ep=False, dtype="bfloat16"):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=tp, pipeline_parallel_size=1, enable_expert_parallel=ep),
        model_config=SimpleNamespace(
            quantization=None,
            dtype=dtype,
            hf_config=SimpleNamespace(architectures=["Qwen4MoeForConditionalGeneration"]),
        ),
    )


def test_schema_and_opt_in(monkeypatch):
    assert config().tp_kernel_overrides == ()
    with pytest.raises(ValidationError):
        config(tp_kernel_overrides=["unknown"])
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", None)
    assert not ascend_config.tp_kernel_enabled("qsa")
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", config(tp_kernel_overrides=["textgr"]))
    assert ascend_config.tp_kernel_enabled("textgr")
    assert not ascend_config.tp_kernel_enabled("hc_vector")


def test_platform_and_sharding(monkeypatch):
    trial = config(tp_kernel_overrides=["qsa", "gmm_nz", "textgr", "hc_vector"])
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2)
    )
    trial._validate_tp_kernels(engine())
    trial._validate_tp_kernels(engine(tp=8))
    for vc in [engine(tp=2), engine(tp=16), engine(ep=True), engine(tp=8, ep=True), engine(dtype="float16")]:
        with pytest.raises(ValueError, match="TP4"):
            trial._validate_tp_kernels(vc)
    monkeypatch.setattr(
        ascend_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    with pytest.raises(ValueError, match="TP4"):
        trial._validate_tp_kernels(engine())
