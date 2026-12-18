# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend._310p.ops.replayssm_sd import replayssm_sd_310p_dispatch
from vllm_ascend._310p.qwen36_defaults import apply_qwen36_310p_defaults


def make_config(k, replay):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="Qwen3_5MoeForConditionalGeneration",
            enforce_eager=False,
            dtype=torch.float16,
            hf_text_config=SimpleNamespace(
                hidden_size=2048, num_hidden_layers=40, num_experts=256, num_experts_per_tok=8,
            ),
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1),
        use_v2_model_runner=False,
        kv_transfer_config=None,
        additional_config={"replayssm_sd": replay},
        speculative_config=SimpleNamespace(method="dflash", num_speculative_tokens=k),
        cache_config=SimpleNamespace(mamba_cache_dtype="auto", mamba_ssm_cache_dtype="auto"),
        compilation_config=SimpleNamespace(
            cudagraph_mode=None, cudagraph_capture_sizes=None, max_cudagraph_capture_size=None,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=64, max_num_batched_tokens=8192, async_scheduling=True),
    )


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize(("k", "physical_width"), [(1, 4), (2, 4), (3, 4), (4, 6), (5, 6), (6, 8), (7, 8)])
def test_default_dflash_options_and_replayssm_window(k, physical_width, replay):
    cfg = make_config(k, replay)
    apply_qwen36_310p_defaults(cfg)
    options = cfg.additional_config
    assert all(options[name] for name in (
        "prefill_output_proj_split", "prefill_wy_raw_input", "prefill_moe_exact_small_mixed",
        "dflash_device_handoff", "dflash_mixed_device_draft_ids", "dflash_sharded_target_argmax",
        "dflash_fuse_sampled_prepare", "dflash_probe_screened_topk", "decode_probe_gmm1",
    ))
    assert options["replayssm_sd"] is replay
    assert cfg.scheduler_config.async_scheduling is False
    assert options.get("decode_probe_replayssm_candidate_pairs", False) is replay
    assert cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
    assert cfg.compilation_config.cudagraph_capture_sizes[-1] == 64 * (k + 1)
    assert all(not size % (k + 1) for size in cfg.compilation_config.cudagraph_capture_sizes)
    want_dtype = "float16" if replay else "auto"
    assert cfg.cache_config.mamba_cache_dtype == cfg.cache_config.mamba_ssm_cache_dtype == want_dtype
    assert replayssm_sd_310p_dispatch(cfg.speculative_config) == (
        physical_width, 2 if physical_width != 6 or k == 5 else 1, 4 if k == 5 else 2,
    )


def test_explicit_options_and_non_pilot_geometry():
    cfg = make_config(5, True)
    cfg.additional_config.update(prefill_wy_raw_input=False, decode_probe_replayssm_cube_history=True)
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    apply_qwen36_310p_defaults(cfg)
    assert cfg.additional_config["prefill_wy_raw_input"] is False
    assert cfg.additional_config["decode_probe_replayssm_candidate_pairs"] is False
    assert cfg.compilation_config.cudagraph_capture_sizes is None

    cfg = make_config(5, False)
    cfg.parallel_config.tensor_parallel_size = 4
    apply_qwen36_310p_defaults(cfg)
    assert cfg.additional_config == {"replayssm_sd": False}
    assert cfg.compilation_config.cudagraph_mode is None
    assert cfg.scheduler_config.async_scheduling is True


def test_replay_uses_fp16_when_qwen_config_already_resolved_auto_state_dtype():
    cfg = make_config(5, True)
    cfg.model_config.hf_text_config.mamba_ssm_dtype = "float32"
    cfg.cache_config.mamba_ssm_cache_dtype = "float32"
    apply_qwen36_310p_defaults(cfg)
    assert cfg.cache_config.mamba_ssm_cache_dtype == "float16"
