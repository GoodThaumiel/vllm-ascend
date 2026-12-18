# SPDX-License-Identifier: Apache-2.0
"""Isolated, interleaved 310P tests against 581266b inputs and formulas."""

import math
import statistics
import time
from pathlib import Path

import torch
import torch_npu

ops = torch.ops.qwen4_310p


def compare(name, n, ref, new, exact=False):
    a, b = ref(), new()
    for x, y in zip(a if isinstance(a, tuple) else (a,), b if isinstance(b, tuple) else (b,), strict=True):
        peak = err = power = 0
        if x.ndim == 4:
            x, y = torch_npu.npu_format_cast(x, 2), torch_npu.npu_format_cast(y, 2)
        for xx, yy in zip(x.split(64), y.split(64), strict=True):
            xx, yy = xx.cpu().float(), yy.cpu().float()
            diff = (xx - yy).abs()
            peak = max(peak, diff.max().item())
            err += diff.square().sum().item()
            power += xx.square().sum().item()
            if exact:
                assert torch.equal(xx, yy)
            else:
                torch.testing.assert_close(xx, yy, atol=0.002, rtol=0.01)
        rel = math.sqrt(err / max(power, 1e-20))
        print("DIFF", name, n, peak, rel, flush=True)
        assert rel < 0.002
    ts = [[], []]
    for i in range(9):
        for j in [i % 2, 1 - i % 2]:
            fn = (ref, new)[j]
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(6):
                fn()
            torch.npu.synchronize()
            ts[j].append(round((time.perf_counter_ns() - start) / 6e6, 5))
    print("MEDIAN", name, n, *map(statistics.median, ts), sum(b < a for a, b in zip(*ts)), flush=True)


def rand(*shape):
    return torch.randn(*shape, dtype=torch.float16).npu()


def boundary(n):
    x = rand(n, 8192)
    w = rand(8192) * 0.07
    block = rand(n, 2048) * 0.2
    low = rand(n, 272)
    inj = low[:, 256:260]

    k = rand(n, 8192)
    gate = rand(n, 4).float().sigmoid()
    compare("product", n, lambda: x.float() * k.float(), lambda: ops.product(x, k), True)
    compare(
        "gate",
        n,
        lambda: (block.float()[:, None] * gate[:, :, None]).flatten(1).half(),
        lambda: ops.ple_gate(block, torch.cat((gate, gate), dim=1)),
        True,
    )

    def norm():
        r = x.float().view(n, 4, 2048)
        return ((r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6)).flatten(1) * (1 + w.float())).half()

    def add():
        scale = 2 * torch.sigmoid(inj.float() * 0.25)
        return (x.float() + (block.float()[:, None, :] * scale[:, :, None]).flatten(1)).half()

    def affine(square=False):
        sq = (ops.square(x) if square else x.float().square()).view(n, 4, 2048)
        inv = torch.rsqrt(sq.mean(-1, keepdim=True) + 1e-6).reshape(-1, 4)
        return ops.affine(x, w, torch.cat((inv, inv), dim=1))

    compare("affine", n, norm, affine, True)
    compare("square_affine", n, norm, lambda: affine(True), True)
    compare("norm", n, norm, lambda: ops.group_norm(x, w, 1e-6))
    compare("residual", n, add, lambda: ops.combine(x, block, inj))
    weight = torch_npu.npu_format_cast(rand(8192, 256) * 0.01, 29)

    def run(packed):
        return ops.project_gate(x, ops.hc_silu(low, packed), weight, packed)

    compare("projection", n, lambda: run(False), lambda: run(True), True)


def masks():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vllm_ascend/_310p/ops"))
    from probe_qsa import nd_to_nz_spec
    from qwen4_index import MixedSelection, additive_mask, sparse_nz
    from qwen4_state import Row

    for p, n, past in [(0, 2052, 0), (0, 3600, 0), (63, 3600, 0), (8, 2102, 1498), (0, 3801, 0)]:

        def sample(start, length):
            ids = torch.randint(0, 128, (length, 512), dtype=torch.int32, device="cpu")
            for i in range(length):
                ids[i] = torch.randperm((start + i + 1) // 4)[:512]
            return ids.long().npu()

        sel = [sample(max(2051, past), past + n - max(2051, past))]
        rows = [Row(i, i + 1, 3799 + i % 4, i) for i in range(p)]
        rows.append(Row(p, p + n, past, p))
        if p:
            lens = torch.tensor([r.past + 1 for r in rows[:p]], dtype=torch.int32).npu()
            sel = MixedSelection(p, (sample(3799, p) % 950, lens), sel)

        def old(rows=rows, sel=sel):
            m = additive_mask(rows, sel, 4224, "npu")
            return torch_npu.npu_format_cast(nd_to_nz_spec(m).contiguous(), 29)

        compare("mask", n + p, old, lambda rows=rows, sel=sel: sparse_nz(rows, sel, 4224, "npu"), True)


def dots():
    for n in (64, 8, 32):
        q = rand(n, 4, 128)
        slots = torch.randperm(n).long().npu()
        keys = rand(n + 1, 1050, 128)

        def base(q=q, keys=keys, slots=slots):
            return torch.bmm(q, keys.index_select(0, slots).transpose(1, 2))

        def new(q=q, keys=keys, slots=slots):
            return ops.index_dot(q.flatten(1), keys, slots)

        def score(f):
            return f().float().relu().sum(1)

        for case in ("random", "duplicate", "zero"):
            if case == "duplicate":
                keys[:, 500:] = keys[:, :1].expand(-1, 550, -1).contiguous()
            if case == "zero":
                q.zero_()
            x, y = base().cpu(), new().cpu()
            print("DOT", n, case, int((x != y).sum()), (x - y).abs().max().item(), flush=True)
            assert torch.equal(x, y)
            rank = lambda f: score(f).sort(descending=True).indices[:, :512].cpu()
            assert torch.equal(rank(base), rank(new))
            if case == "random":
                compare("score", n, lambda: score(base), lambda: score(new), True)


if __name__ == "__main__":
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    torch.manual_seed(42)
    torch.ops.load_library(str(Path(__file__).resolve().parent / "build/libqwen4_310p_torch.so"))
    with torch.inference_mode():
        import sys

        if "--dot" in sys.argv:
            dots()
            sys.exit(0)
        if "--mask" in sys.argv:
            masks()
            sys.exit(0)
        for n in (64, 3600, 3663):
            boundary(n)
