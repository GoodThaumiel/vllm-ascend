# SPDX-License-Identifier: Apache-2.0
"""Check the vLLM-Ascend QKVZ linear entry point with real 310P3 tensors."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch_npu
from vllm.forward_context import override_forward_context

from vllm_ascend._310p.ops import prefill_qkvz
from vllm_ascend.ascend_config import AscendConfig, SparseKVOffloadConfig
from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod

from .bench import ND, NZ, K, N, run_perf


def peak_mib(call, device):
    torch.npu.synchronize()
    before = torch.npu.memory_allocated(device)
    torch.npu.reset_peak_memory_stats(device)
    out = call()
    torch.npu.synchronize()
    peak = torch.npu.max_memory_allocated(device) - before
    del out
    return peak / (1024 * 1024)


def check_dispatch(method, layer, x, baseline, candidate, device, warmup, repeats):
    context = SimpleNamespace(
        attn_metadata={"gdn": SimpleNamespace(num_prefills=2), "attention": SimpleNamespace(num_prefills=1)},
        is_draft_model=False,
    )

    def apply():
        return method.apply(layer, x)

    with override_forward_context(context):
        with patch.object(prefill_qkvz, "get_ascend_config", return_value=baseline):
            baseline_output = apply().cpu()
            baseline_stats = run_perf(apply, warmup, repeats, clock="wall")
            baseline_peak = peak_mib(apply, device)
        with patch.object(prefill_qkvz, "get_ascend_config", return_value=candidate):
            with patch.object(torch_npu, "npu_format_cast", wraps=torch_npu.npu_format_cast) as pack:
                out = apply()
                pack.assert_called_once_with(x, NZ)
            if torch_npu.get_npu_format(out) != ND:
                raise AssertionError("The inherited linear method must return ND output")
            torch.testing.assert_close(out.cpu(), baseline_output, rtol=0, atol=0)
            del out, baseline_output
            candidate_stats = run_perf(apply, warmup, repeats, clock="wall")
            candidate_peak = peak_mib(apply, device)
    return {
        "rows": x.shape[0],
        "output_exact": True,
        "baseline": {**baseline_stats, "peak_allocated_mib": baseline_peak},
        "candidate": {**candidate_stats, "peak_allocated_mib": candidate_peak},
    }


def check_fallbacks(method, layer, x, candidate):
    contexts = {
        "no_context": None,
        "decode": SimpleNamespace(attn_metadata={"gdn": SimpleNamespace(num_prefills=0)}, is_draft_model=False),
        "draft": SimpleNamespace(attn_metadata={"gdn": SimpleNamespace(num_prefills=1)}, is_draft_model=True),
        "capture": SimpleNamespace(attn_metadata={"gdn": SimpleNamespace(num_prefills=1)}, is_draft_model=False),
    }
    with (
        patch.object(prefill_qkvz, "get_ascend_config", return_value=candidate),
        patch.object(torch_npu, "npu_format_cast", wraps=torch_npu.npu_format_cast) as pack,
    ):
        for name, context in contexts.items():
            with (
                override_forward_context(context),
                patch.object(torch.npu, "is_current_stream_capturing", return_value=name == "capture"),
            ):
                assert method.apply(layer, x).shape == (x.shape[0], N)
                torch.npu.synchronize()
            pack.assert_not_called()
    return list(contexts)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch.npu.config.allow_internal_format = True
    torch.npu.set_compile_mode(jit_compile=False)
    generator = torch.Generator().manual_seed(42)
    weight = (torch.randn(N, K, generator=generator) * K**-0.5).half().to(device)
    layer = SimpleNamespace(
        prefix="model.layers.0.linear_attn.in_proj_qkvz",
        weight=torch_npu.npu_format_cast(weight, NZ),
    )
    del weight
    method = AscendUnquantizedLinearMethod()
    baseline = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig())
    candidate = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig(), prefill_qkvz_nz=True)
    report = {"status": "PASSED", "device": torch.npu.get_device_name(device), "cases": []}
    for rows in (6144, 7680, 8192):
        x = torch.randn(rows, K, generator=generator, dtype=torch.float16).to(device)
        case = check_dispatch(method, layer, x, baseline, candidate, device, args.warmup, args.repeats)
        print(json.dumps(case), flush=True)
        report["cases"].append(case)
    report["fallbacks"] = check_fallbacks(method, layer, x, candidate)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
