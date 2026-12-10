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

from .bench import ND, NZ, K, N, peak_mib, run_perf


def check_dispatch(method, layer, x, baseline, candidate, device, warmup, repeats, *, expected_pad):
    context = SimpleNamespace(
        attn_metadata={
            "gdn": SimpleNamespace(num_prefills=2, num_spec_decodes=48, num_actual_tokens=x.shape[0]),
            "attention": SimpleNamespace(num_prefills=2),
        },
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
            with (
                patch.object(torch_npu, "npu_format_cast", wraps=torch_npu.npu_format_cast) as pack,
                patch.object(torch, "cat", wraps=torch.cat) as cat,
            ):
                out = apply()
                if expected_pad:
                    cat.assert_called_once()
                    assert cat.call_args.args[0][0] is x
                    assert cat.call_args.args[0][1].shape == (1, K)
                    pack.assert_not_called()
                elif candidate.prefill_qkvz_nz:
                    pack.assert_called_once_with(x, NZ)
                    cat.assert_not_called()
                else:
                    pack.assert_not_called()
                    cat.assert_not_called()
            if torch_npu.get_npu_format(out) != ND:
                raise AssertionError("The inherited linear method must return ND output")
            torch.testing.assert_close(out.cpu(), baseline_output, rtol=0, atol=0)
            del out, baseline_output
            candidate_stats = run_perf(apply, warmup, repeats, clock="wall")
            candidate_peak = peak_mib(apply, device)
    return {
        "rows": x.shape[0],
        "pad_row": expected_pad,
        "output_exact": True,
        "baseline": {**baseline_stats, "peak_allocated_mib": baseline_peak},
        "candidate": {**candidate_stats, "peak_allocated_mib": candidate_peak},
    }


def check_fallbacks(method, layer, x, candidate):
    mixed = SimpleNamespace(num_prefills=1, num_spec_decodes=48, num_actual_tokens=x.shape[0])
    contexts = {
        "no_context": None,
        "decode": SimpleNamespace(attn_metadata={"gdn": SimpleNamespace(num_prefills=0)}, is_draft_model=False),
        "draft": SimpleNamespace(attn_metadata={"gdn": mixed}, is_draft_model=True),
        "capture": SimpleNamespace(attn_metadata={"gdn": mixed}, is_draft_model=False),
    }
    if candidate.prefill_qkvz_pad_row:
        contexts["prefill_only"] = SimpleNamespace(
            attn_metadata={"gdn": SimpleNamespace(num_prefills=1)}, is_draft_model=False
        )
    with (
        patch.object(prefill_qkvz, "get_ascend_config", return_value=candidate),
        patch.object(torch_npu, "npu_format_cast", wraps=torch_npu.npu_format_cast) as pack,
        patch.object(torch, "cat", wraps=torch.cat) as cat,
    ):
        for name, context in contexts.items():
            with (
                override_forward_context(context),
                patch.object(torch.npu, "is_current_stream_capturing", return_value=name == "capture"),
            ):
                assert method.apply(layer, x).shape == (x.shape[0], N)
                torch.npu.synchronize()
            pack.assert_not_called()
            cat.assert_not_called()
        if candidate.prefill_qkvz_pad_row:
            with override_forward_context(
                SimpleNamespace(attn_metadata={"gdn": SimpleNamespace(num_prefills=1)}, is_draft_model=False)
            ):
                assert method.apply(layer, x[:7168]).shape == (7168, N)
                torch.npu.synchronize()
            pack.assert_not_called()
            cat.assert_not_called()
    return [*contexts, "unmeasured_row_count"] if candidate.prefill_qkvz_pad_row else list(contexts)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--pad-row", action="store_true", help="Probe narrow physical ND padding policy")
    parser.add_argument("--shape", type=int, nargs="+", help="Override the default probe row counts")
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
        tp_size=2,
    )
    del weight
    method = AscendUnquantizedLinearMethod()
    baseline = AscendConfig(sparse_kv_offload_config=SparseKVOffloadConfig())
    candidate = AscendConfig(
        sparse_kv_offload_config=SparseKVOffloadConfig(),
        prefill_qkvz_nz=not args.pad_row,
        prefill_qkvz_pad_row=args.pad_row,
    )
    report = {"status": "PASSED", "device": torch.npu.get_device_name(device), "cases": [], "pad_row": args.pad_row}
    pad_shapes = (*prefill_qkvz.PAD_ROW_SIZES, *prefill_qkvz.MIXED_PAD_ROW_SIZES)
    shapes = args.shape or ((*pad_shapes, 8000) if args.pad_row else (6144, 7680, 8192))
    for rows in shapes:
        x = torch.randn(rows, K, generator=generator, dtype=torch.float16).to(device)
        case = check_dispatch(
            method, layer, x, baseline, candidate, device, args.warmup, args.repeats,
            expected_pad=args.pad_row and rows in pad_shapes,
        )
        print(json.dumps(case), flush=True)
        report["cases"].append(case)
    fallback_x = x[:7600] if x.shape[0] >= 7600 else torch.zeros((7600, K), dtype=torch.float16, device=device)
    report["fallbacks"] = check_fallbacks(method, layer, fallback_x, candidate)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
