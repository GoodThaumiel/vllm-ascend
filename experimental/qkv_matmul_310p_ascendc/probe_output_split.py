# SPDX-License-Identifier: Apache-2.0
"""Measure two FP16 GEMMs before the unchanged target RowParallel reduction."""

import argparse
import json
import statistics
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch_npu
from vllm.forward_context import override_forward_context
from vllm.model_executor.layers import linear as vllm_linear

from vllm_ascend.ops.linear import AscendRowParallelLinear, AscendUnquantizedLinearMethod

from .bench import K, ND, NZ, peak_mib, run_perf

ROWS = (7552, 7600, 7616, 7680, 8000, 8192)
SPLIT_ROWS = 4096
PROJECTIONS = ("model.layers.0.linear_attn.out_proj", "model.layers.3.self_attn.o_proj")


class SplitLinearMethod(AscendUnquantizedLinearMethod):
    def apply(self, layer, x, bias=None):
        assert bias is None
        first = super().apply(layer, x[:SPLIT_ROWS])
        last = super().apply(layer, x[SPLIT_ROWS:])
        return torch.cat((first, last), dim=0)


def make_rank_local_layer(weight):
    # Run the ordinary row-parallel forward with a TP2 local weight.
    # The communication callback is simulated on this single-rank probe.
    layer = object.__new__(AscendRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer.custom_op = None
    layer.tp_size = 2
    layer.tp_rank = 0
    layer.input_is_parallel = True
    layer.reduce_results = True
    layer.return_bias = True
    layer.skip_bias_add = False
    layer.weight = weight
    layer.bias = None
    return layer


def run_case(x, layer, device, warmup, repeats):
    methods = {"native": AscendUnquantizedLinearMethod(), "split4096": SplitLinearMethod()}

    def forward(name):
        layer.quant_method = methods[name]
        output, bias = layer(x)
        assert bias is None
        return output

    def check_reduction(value):
        assert value.shape == x.shape and value.dtype == x.dtype
        return value

    reduce_once = Mock(side_effect=check_reduction)
    with patch.object(vllm_linear, "tensor_model_parallel_all_reduce", reduce_once):
        for prefix in PROJECTIONS:
            layer.prefix = prefix
            expected = forward("native")
            reduce_once.assert_called_once()
            reduce_once.reset_mock()
            actual = forward("split4096")
            reduce_once.assert_called_once()
            reduce_once.reset_mock()
            assert torch_npu.get_npu_format(expected) == torch_npu.get_npu_format(actual) == ND
            torch.testing.assert_close(actual.cpu().view(torch.int16), expected.cpu().view(torch.int16), atol=0, rtol=0)
            del expected, actual

    timings = {name: {"rounds": []} for name in methods}
    # Both suffixes reach the same unquantized math and reduction point.
    with patch.object(vllm_linear, "tensor_model_parallel_all_reduce", lambda value: value):
        for name in ("native", "split4096", "split4096", "native"):
            timings[name]["rounds"].append(run_perf(lambda: forward(name), warmup, repeats, clock="wall"))
        for name, result in timings.items():
            result["p50_us"] = statistics.median(round["p50_us"] for round in result["rounds"])
            result["peak_allocated_mib"] = peak_mib(lambda: forward(name), device)
    return {
        "rows": x.shape[0],
        "split_rows": [SPLIT_ROWS, x.shape[0] - SPLIT_ROWS],
        "bitwise_equal": True,
        "one_same_shape_tp_reduction": True,
        "timings": timings,
    }


def check_service_dispatch(x, layer):
    from vllm_ascend._310p.ops import prefill_output_proj

    rows = x.shape[0]
    layer.quant_method = AscendUnquantizedLinearMethod()
    metadata = SimpleNamespace(num_prefills=2, num_spec_decodes=48, num_actual_tokens=rows)
    context = SimpleNamespace(
        attn_metadata={"gdn": metadata},
        is_draft_model=False,
        prefill_projection_hits={},
    )
    config = SimpleNamespace(prefill_output_proj_split=False, dflash_timing_trace=True)
    reduce_once = Mock(side_effect=lambda output: output)
    results = {}
    with (
        override_forward_context(context),
        patch.object(prefill_output_proj, "get_ascend_config", return_value=config),
        patch.object(vllm_linear, "tensor_model_parallel_all_reduce", reduce_once),
    ):
        for prefix, hit in zip(PROJECTIONS, ("gdn_out_split", "attn_out_split"), strict=True):
            layer.prefix = prefix
            config.prefill_output_proj_split = False
            expected, bias = layer(x)
            assert bias is None
            expected = expected.cpu().view(torch.int16)
            reduce_once.assert_called_once()
            reduce_once.reset_mock()
            config.prefill_output_proj_split = True
            eligible = rows in prefill_output_proj.SPLIT_ROW_SIZES
            controls = ("mixed", "prefill_only", "draft", "capture") if eligible else ("mixed",)
            results[prefix] = {}
            for mode in controls:
                context.prefill_projection_hits.clear()
                context.is_draft_model = mode == "draft"
                metadata.num_spec_decodes = 0 if mode == "prefill_only" else 48
                with (
                    patch.object(torch.npu, "is_current_stream_capturing", return_value=mode == "capture"),
                    patch.object(torch.ops.vllm, "unquantized_gemm", wraps=torch.ops.vllm.unquantized_gemm) as gemm,
                ):
                    actual, bias = layer(x)
                did_split = eligible and mode == "mixed"
                expected_rows = [SPLIT_ROWS, rows - SPLIT_ROWS] if did_split else [rows]
                assert [call.args[0].shape[0] for call in gemm.call_args_list] == expected_rows
                assert context.prefill_projection_hits == ({hit: 1} if did_split else {})
                assert bias is None and torch_npu.get_npu_format(actual) == ND
                torch.testing.assert_close(actual.cpu().view(torch.int16), expected, atol=0, rtol=0)
                reduce_once.assert_called_once_with(actual)
                reduce_once.reset_mock()
                results[prefix][mode] = {"gemm_rows": expected_rows, "split": did_split}
    return {"rows": rows, "bitwise_equal": True, "one_same_shape_tp_reduction": True, "dispatch": results}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", nargs="+", type=int, default=ROWS)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--service-dispatch", action="store_true", help="Check the actual opt-in path and fallback")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not all(SPLIT_ROWS < rows <= 8192 for rows in args.rows) or args.warmup < 0 or args.repeats < 1:
        parser.error("expected 4097–8192 rows, nonnegative warmup and at least one repeat")
    torch.set_num_threads(1)
    device = torch.device(f"npu:{args.device}")
    torch.npu.set_device(device)
    torch_npu.npu.set_compile_mode(jit_compile=False)
    torch_npu.npu.config.allow_internal_format = True
    rng = torch.Generator().manual_seed(42)
    weight = (torch.randn(K, K, generator=rng) * K**-0.5).half().to(device)
    layer = make_rank_local_layer(torch_npu.npu_format_cast(weight, NZ))
    del weight
    result = {
        "status": "PASSED",
        "device": torch.npu.get_device_name(device),
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "workload": "rank-local FP16 Qwen3.6 TP2 shape with simulated reduction",
        "projections": PROJECTIONS,
        "cases": [],
    }
    for rows in args.rows:
        x = torch.randn(rows, K, dtype=torch.float16, generator=rng).to(device)
        assert torch_npu.get_npu_format(x) == ND
        if args.service_dispatch:
            case = check_service_dispatch(x, layer)
        else:
            case = run_case(x, layer, device, args.warmup, args.repeats)
        result["cases"].append(case)
        print(json.dumps(case), flush=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
