# SPDX-License-Identifier: Apache-2.0
"""TP2/TP4/TP8 HCCL smoke test, followed by optional isolated operator checks on rank 0."""

import tempfile
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu


def _rank(rank, init_method, tp, b4_v2=False):
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=init_method, rank=rank, world_size=tp, timeout=timedelta(seconds=120))
    try:
        x = torch.full((4096,), rank + 1, device=f"npu:{rank}", dtype=torch.bfloat16)
        dist.all_reduce(x)
        torch.npu.synchronize()
        torch.testing.assert_close(x.cpu(), torch.full_like(x.cpu(), tp * (tp + 1) // 2), rtol=0, atol=0)
        print(f"HCCL rank {rank} BF16 OK", flush=True)
        if b4_v2:
            from b4_probe import validate

            validate(rank, tp)
    finally:
        dist.destroy_process_group()


def _rand(*dims):
    return torch.randn(*dims, device="npu", dtype=torch.bfloat16)


def _equal(ref, got):
    if (
        ref.dtype != got.dtype
        or not torch.isfinite(got).all()
        or not torch.equal(ref.view(torch.int16), got.view(torch.int16))
    ):
        raise RuntimeError(f"BF16 mismatch {ref.shape} vs {got.shape}")


def _textgr():
    from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (
        text_gated_residual_op_builder,  # noqa: F401
    )

    from vllm_ascend.models.qwen4_exp.textgr_plan import plan
    from vllm_ascend.models.qwen4_exp.textgr_trial import load_textgr, mid_limit

    cores = load_textgr(0)
    down, up = _rand(256, 8192) * 0.01, _rand(8192, 256) * 0.05
    gate = _rand(4, 8192) * 0.01
    gamma = torch.randn(8192, device="npu") * 0.1
    for rows in (
        1,
        4,
        32,
        127,
        128,
        129,
        255,
        256,
        257,
        512,
        768,
        769,
        896,
        1023,
        1024,
        1280,
        1535,
        1536,
        1537,
        2241,
        8193,
        16384,
    ):
        x = _rand(rows, 8192)
        ref = torch.ops.cann_ops_transformer.text_gated_residual(
            x.unsqueeze(0), down, up, w_gate=gate, channels=4, gamma=gamma, eps=1e-6, need_backward=False
        )[:2]
        step = plan(rows, cores, mid_limit=mid_limit())
        if step:
            # Exercise the compiled operator directly so a format fallback cannot mask a failure.
            direct = torch.ops.q4_loop.run(x, down, up, gate, gamma, step, cores)
            for a, b in zip(ref, direct):
                _equal(a.squeeze(0), b)
        for a, b in zip(ref, torch.ops.q4_loop.mix(x, down, up, gate, gamma, cores)):
            _equal(a.squeeze(0), b)
        print("TextGR OK", rows, step, cores, flush=True)


def _hc():
    from vllm_ascend.ops.triton.qwen4_exp.hc import _hc_combine_final_vector_kernel

    for rows in (1, 32, 129, 1024, 8192, 8193, 16128, 16384):
        residual, x, injection = _rand(rows, 8192), _rand(rows, 2048), _rand(rows, 4)
        got = torch.empty_like(residual)
        _hc_combine_final_vector_kernel[(rows,)](residual, x, injection, got, 4, 2048, enable_fp_fusion=False)
        ref = residual.view(rows, 4, 2048).float() + x[:, None, :].float() * injection[:, :, None].float()
        _equal(ref.bfloat16().flatten(1), got)
        print("HC vector OK", rows, flush=True)


def _gmm(tp):
    from vllm_ascend.ops.fused_moe.routed_experts import _pack_gate_up_nz

    width = 512 // tp
    weight = _rand(256, 2048, 2 * width)
    down = _rand(256, width, 2048) if tp == 2 else None
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(tp_size=tp),
        w13_weight=torch.nn.Parameter(weight, requires_grad=False),
        w2_weight=torch.nn.Parameter(down, requires_grad=False)
        if tp == 2
        else torch.empty(256, width, 2048, dtype=torch.bfloat16, device="meta"),
    )
    if not _pack_gate_up_nz(layer):
        raise RuntimeError(f"TP{tp} GMM probe did not pack W13")
    for rows in (32, 128, 256, 1024):
        x = _rand(rows, 2048)
        counts = torch.bincount(torch.randint(0, 256, (rows,)), minlength=256).to("npu")
        results = [
            torch_npu.npu_grouped_matmul(
                x=[x], weight=[w], bias=None, split_item=2, group_list_type=1, group_type=0, group_list=counts
            )[0]
            for w in (weight, layer.w13_weight.data)
        ]
        _equal(*results)
        if tp == 2:
            act = torch_npu.npu_swiglu(results[0], dim=-1)
            _equal(
                *[
                    torch_npu.npu_grouped_matmul(
                        x=[act], weight=[w], bias=None, split_item=2, group_list_type=1, group_type=0, group_list=counts
                    )[0]
                    for w in (down, layer.w2_weight.data)
                ]
            )
        print("GMM NZ OK", rows, flush=True)


def check(kernels, tp, b4_v2=False):
    with tempfile.TemporaryDirectory() as folder:
        torch.multiprocessing.spawn(_rank, args=((Path(folder) / "store").as_uri(), tp, b4_v2), nprocs=tp)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(1223)
    for name in kernels:
        if name == "qsa":
            raise ValueError("QSA needs full-model replay; no isolated probe")
        {"hc_vector": _hc, "gmm_nz": lambda: _gmm(tp), "textgr": _textgr}[name]()


@torch.inference_mode()
def check_experts(tp):
    """Test the local expert pair separately from distributed sampling."""
    from b4_experts import Shard, gmm, load

    from vllm_ascend.ops.fused_moe.routed_experts import _pack_gate_up_nz

    load(tp)
    w = 512 // tp
    router, gu, gate, down = (_rand(k, 2048) * 0.02 for k in (256, 2 * w, 1, w))
    down = down.t().contiguous()
    wu, wd = _rand(256, 2048, 2 * w) * 0.02, _rand(256, w, 2048) * 0.02
    layer = SimpleNamespace(
        moe_config=SimpleNamespace(tp_size=tp),
        w13_weight=torch.nn.Parameter(wu, requires_grad=False),
        w2_weight=torch.nn.Parameter(wd, requires_grad=False),
    )
    if not _pack_gate_up_nz(layer):
        raise RuntimeError("Could not construct packed TP weights")
    shard = Shard(tp, router, gu, gate, down, layer.w13_weight, layer.w2_weight)
    for m in range(4, 33, 4):
        h = _rand(m, 2048)
        got = shard(h)
        logits = torch.mm(h, router.t(), out_dtype=torch.float32)
        prob, ids, _ = torch_npu.npu_moe_gating_top_k(
            logits,
            k=8,
            k_group=1,
            group_count=1,
            group_select_mode=1,
            renorm=1,
            norm_type=0,
            out_flag=False,
            routed_scaling_factor=1.0,
            eps=1e-20,
            bias=None,
        )
        flat = ids.cpu().long().flatten()
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=256).to(h.device)
        z = h.index_select(0, (order // 8).to(h.device))
        y = gmm(torch_npu.npu_swiglu(gmm(z, wu, counts), dim=-1), wd, counts)
        inv = order.argsort().int().to(h.device)
        routed = torch_npu.npu_moe_token_unpermute(permuted_tokens=y, sorted_indices=inv, probs=prob.to(h.dtype))
        shared = torch.nn.functional.linear(torch_npu.npu_swiglu(torch.nn.functional.linear(h, gu), dim=-1), down)
        _equal(torch.sigmoid(torch.nn.functional.linear(h, gate)) * shared, got[0])
        _equal(routed, got[1])
        print(f"B4_MOE_OK TP{tp} rows={m}", flush=True)
