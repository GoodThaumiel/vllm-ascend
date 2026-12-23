# SPDX-License-Identifier: Apache-2.0
"""Four-rank HCCL smoke test, followed by optional isolated operator checks on rank 0."""

import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu


def _rank(rank, init_method):
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=init_method, rank=rank, world_size=4, timeout=timedelta(seconds=120))
    try:
        x = torch.full((4096,), rank + 1, device=f"npu:{rank}", dtype=torch.bfloat16)
        dist.all_reduce(x)
        torch.npu.synchronize()
        torch.testing.assert_close(x.cpu(), torch.full_like(x.cpu(), 10), rtol=0, atol=0)
        print(f"HCCL rank {rank} BF16 OK", flush=True)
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
    from vllm_ascend.models.qwen4_exp.textgr_trial import load_textgr

    cores = load_textgr(0)
    down, up = _rand(256, 8192) * 0.01, _rand(8192, 256) * 0.05
    gate = _rand(4, 8192) * 0.01
    gamma = torch.randn(8192, device="npu") * 0.1
    for rows in (1, 4, 32, 127, 128, 129, 1023, 1024, 2241, 8193, 16384):
        x = _rand(rows, 8192)
        ref = torch.ops.cann_ops_transformer.text_gated_residual(
            x.unsqueeze(0), down, up, w_gate=gate, channels=4, gamma=gamma, eps=1e-6, need_backward=False
        )[:2]
        step = plan(rows, cores)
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

    for rows in (1, 32, 129, 1024, 8192):
        residual, x, injection = _rand(rows, 8192), _rand(rows, 2048), _rand(rows, 4)
        got = torch.empty_like(residual)
        _hc_combine_final_vector_kernel[(rows,)](residual, x, injection, got, 4, 2048, enable_fp_fusion=False)
        ref = residual.view(rows, 4, 2048).float() + x[:, None, :].float() * injection[:, :, None].float()
        _equal(ref.bfloat16().flatten(1), got)
        print("HC vector OK", rows, flush=True)


def _gmm():
    weight = _rand(256, 2048, 256)
    packed = torch_npu.npu_format_cast(weight.transpose(1, 2).contiguous(), 29)
    if torch_npu.get_npu_format(packed) != 29:
        raise RuntimeError("NZ storage unavailable")
    _equal(weight, torch_npu.npu_format_cast(packed, 2).transpose(1, 2).contiguous())
    for rows in (32, 256, 1024):
        x = _rand(rows, 2048)
        counts = torch.bincount(torch.randint(0, 256, (rows,)), minlength=256).to("npu")
        results = [
            torch_npu.npu_grouped_matmul(
                x=[x], weight=[w], bias=None, split_item=2, group_list_type=1, group_type=0, group_list=counts
            )[0]
            for w in (weight, packed.transpose(1, 2))
        ]
        _equal(*results)
        print("GMM NZ OK", rows, flush=True)


def check(kernels):
    with tempfile.TemporaryDirectory() as folder:
        torch.multiprocessing.spawn(_rank, args=((Path(folder) / "store").as_uri(),), nprocs=4)
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = True
    torch.manual_seed(1223)
    for name in kernels:
        if name == "qsa":
            raise ValueError("QSA needs full-model replay; no isolated probe")
        {"hc_vector": _hc, "gmm_nz": _gmm, "textgr": _textgr}[name]()
