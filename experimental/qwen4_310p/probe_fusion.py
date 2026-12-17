# SPDX-License-Identifier: Apache-2.0
"""HC up projection and QSA microbenchmarks with fixed inputs."""

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
import torch_npu


def timed(fn):
    fn()
    ts = []
    for _ in range(7):
        torch.npu.synchronize()
        t = time.perf_counter_ns()
        for _ in range(6):
            fn()
        torch.npu.synchronize()
        ts.append(round((time.perf_counter_ns() - t) / 6e6, 4))
    return statistics.median(ts)


def hc(n, trial):
    def rand(*dims):
        return torch.randn(*dims, dtype=torch.half, device="npu")

    low = rand(n, 256) * 0.25
    weight = torch_npu.npu_format_cast(rand(8192, 256) * 0.01, 29)
    h = rand(n, 8192)
    ops = torch.ops.qwen4_310p

    def up():
        return torch.nn.functional.linear(low, weight)

    gate = up()
    tmp = torch.empty_like(gate)

    def full():
        return ops.gate_mix(h, up(), 2048)

    ref = full()
    print(
        "HC",
        n,
        "up copy gate total",
        timed(up),
        timed(lambda: tmp.copy_(gate)),
        timed(lambda: ops.gate_mix(h, gate, 2048)),
        timed(full),
        flush=True,
    )
    if trial:

        def fused():
            return ops.project_gate(h, low, weight)

        z = fused()
        diff = z.float() - ref.float()
        error = float(diff.abs().max()), float(diff.norm() / ref.float().norm())
        print("FUSED", n, timed(fused), error, flush=True)
        if n == 64:
            try:
                ops.project_gate(h, low, torch.empty((8192, 256), dtype=h.dtype, device=h.device))
            except RuntimeError as exc:
                assert "NZ" in str(exc)
            else:
                raise AssertionError("accepted a plain weight as NZ")
        assert error[0] <= 0.002 and error[1] <= 0.002


def index(past, baseline):
    if baseline:
        from qwen4_index_fda178e import decode_index
    else:
        from qwen4_index import decode_index
    from qwen4_state import Row

    n = 64
    rows = tuple(Row(i, i + 1, past, i) for i in range(n))

    def rand(*dims):
        return torch.randn(*dims, dtype=torch.half, device="npu")

    qk = rand(n, 640)
    cache = rand(4224, 64) * 0.25
    keys = rand(n, 1050, 128)
    tail = rand(n, 3, 128)
    gamma = torch.ones(128, dtype=torch.half, device="npu")

    def norm(x):
        return torch_npu.npu_rms_norm(x, gamma, epsilon=1.0e-6)[0]

    def run(r):
        return decode_index(qk, r, keys, tail, cache, norm, norm)

    short = tuple(Row(i, i + 1, 1024 + past % 4, i) for i in range(n))
    q = qk[:, :512].reshape(n, 4, 128).contiguous()
    count = (past + 1) // 4

    def bmm():
        return torch.bmm(q, keys[:, :count].transpose(1, 2))

    dot = bmm()

    def reduce():
        return dot.float().relu().sum(1)

    score = reduce()
    print(
        "INDEX",
        past,
        "update_only bmm reduce topk sort total",
        timed(lambda: run(short)),
        timed(bmm),
        timed(reduce),
        timed(lambda: score.topk(512, dim=-1, sorted=False)),
        timed(lambda: score.sort(descending=True).indices[:, :512].contiguous()),
        timed(lambda: run(rows)),
        flush=True,
    )
    for label, s in (("raw", score), ("zero", score * 0), ("ties", score.round()), ("plateau", score.clamp_max(0.5))):
        a = s.topk(512, dim=-1, sorted=False).indices.cpu()
        b = s.sort(descending=True).indices[:, :512].cpu()
        print(
            "TIES",
            past,
            label,
            "order set",
            int((a != b).sum()),
            int((a.sort(1).values != b.sort(1).values).sum()),
            flush=True,
        )


def paired(*calls):
    times = [[] for _ in calls]
    for i in range(11):
        order = list(range(len(calls)))
        if i % 2:
            order.reverse()
        for j in order:
            torch.npu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(5):
                calls[j]()
            torch.npu.synchronize()
            if i:
                times[j].append((time.perf_counter_ns() - start) / 5e6)
    return [round(statistics.median(samples), 4) for samples in times]


def compare_index():
    from unittest.mock import patch

    import qwen4_index as new
    import qwen4_index_fda178e as old
    from qwen4_state import Row

    torch.manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.float16).npu()

    gamma = rand(128)

    def norm(x):
        return torch_npu.npu_rms_norm(x, gamma, epsilon=1e-6)[0]

    def same(a, b):
        assert torch.equal(a.cpu(), b.cpu())

    cache = rand(4224, 64)
    for heads in (1, 4):
        x = rand(64, heads, 128)
        same(old.rotate(x, cache[:64]), new._decode_rope(x, cache[:64]))
        print("ROPE", heads, paired(lambda x=x: old.rotate(x, cache[:64]), lambda x=x: new._decode_rope(x, cache[:64])))
    for past in (2050, 2051, 3799, 3800, "mixed"):
        n = 64
        slots = list(range(n)) if past != "mixed" else torch.randperm(n).tolist()
        lengths = [past] * n if past != "mixed" else [12, 2048, 2050, 2051, 2052, 3798, 3799, 3800] * 8
        rows = tuple(Row(i, i + 1, lengths[i], slots[i]) for i in range(n))
        keys = rand(n, 1050, 128)
        tail = rand(n, 3, 128)
        qk = rand(n, 640)

        def run(module, ks, ts, qk=qk, rows=rows):
            return module.decode_index(qk, rows, ks, ts, cache, norm, norm)

        for kind in ("raw", "tied", "zero"):
            if kind == "tied":
                keys[:, 1::2] = keys[:, ::2].clone()
            if kind == "zero":
                qk.zero_()
            ks, ts = keys.clone(), tail.clone()
            a = run(old, keys, tail)
            with patch.object(new, "rotate", side_effect=AssertionError("expected fused path")):
                b = run(new, ks, ts)
            same(keys, ks)
            same(tail, ts)
            assert (a is None) == (b is None) == (past == 2050)
            if a is not None:
                ia, la = a[1]
                ib, lb = b[1]
                same(la, lb)
                same(ia.cpu().sort(1).values, ib.cpu().sort(1).values)
                same(ia, ib)
            print("CHECK", past, kind, "PASS")
            if kind == "raw":
                print(
                    "AB",
                    past,
                    paired(lambda keys=keys, tail=tail: run(old, keys, tail), lambda ks=ks, ts=ts: run(new, ks, ts)),
                )


def hc_path(n):
    from qwen4_hc import projection_rows

    p = projection_rows(n)

    def rand(*dims):
        return torch.randn(*dims, dtype=torch.half, device="npu")

    ops = torch.ops.qwen4_310p
    x = rand(n, 8192)
    block = rand(n, 2048)
    inj = rand(n, 272)[:, 256:260]
    gamma = rand(1, 8192) * 0.1
    d, u = (torch_npu.npu_format_cast(t * 0.01, 29) for t in (rand(272, 8192), rand(8192, 256)))
    linear = torch.nn.functional.linear

    def run(fuse):
        y, h = ops.combine_norm(x, block, inj, gamma, 1.0e-6, p)
        proj = linear(h, d)
        low = ops.hc_silu(proj)
        if fuse:
            return ops.project_gate(h[:n], low[:n], u)
        return ops.gate_mix(h[:n], linear(low, u)[:n], 2048)

    def before():
        return run(False)

    def after():
        return run(True)

    a, b = before(), after()
    diff = a.float() - b.float()
    error = float(diff.abs().max()), float(diff.norm() / a.float().norm())
    assert max(error) <= 0.002, error

    def peak(fn):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = torch.npu.memory_allocated()
        fn()
        torch.npu.synchronize()
        return torch.npu.max_memory_allocated() - start

    print("MIX", n, p, paired(before, after), error, "peak", peak(before), peak(after), flush=True)


def tie_sweep():
    # Test both ranking and membership right at the selection boundary.
    gen = torch.Generator().manual_seed(42)
    bad = []
    for width in range(513, 1051):
        scores = torch.rand(64, width, generator=gen)
        scores[:8] = 0
        scores[8:16].mul_(10).round_()
        scores[16:24].clamp_max_(0.3)
        scores[24:32].mul_(1e-5).add_(1.0)
        scores[32:40, 511:] = float("-inf")
        scores[40:48, :510] = 2
        scores[40:48, 510:] = 1
        scores[48:56, ::2] = 0
        scores = scores.npu()
        a = scores.topk(512, dim=-1, sorted=False).indices.cpu()
        b = scores.sort(descending=True).indices[:, :512].cpu()
        if not torch.equal(a, b):
            bad.append((width, int((a != b).sum()), int((a.sort(1).values != b.sort(1).values).sum())))
    print("TIE_SWEEP", len(bad), bad[:8], flush=True)
    assert not bad, bad[:8]


def ablate_scores():
    torch.manual_seed(42)
    for count in (513, 950, 1050):
        score_case(count)


def score_case(count):
    q = torch.randn(64, 4, 128, dtype=torch.half, device="npu")
    k = torch.randn(64, 1050, 128, dtype=torch.half, device="npu")

    def dot():
        return torch.bmm(q, k[:, :count].transpose(1, 2))

    def whole():
        return torch.bmm(q, k.transpose(1, 2))[:, :, :count]

    def dense():
        return torch.bmm(q, k[:, :count].contiguous().transpose(1, 2))

    def transposed():
        return torch.bmm(k[:, :count], q.transpose(1, 2)).transpose(1, 2)

    def score(f):
        return f().float().relu().sum(1)

    ref = score(dot)
    variants = (dot, whole, dense, transposed)
    print(
        "SCORES",
        count,
        "bmm",
        paired(*variants),
        "through reduction",
        paired(*(lambda f=f: score(f) for f in variants)),
        "differences",
        [int((score(f).cpu() != ref.cpu()).sum()) for f in variants],
        flush=True,
    )

    def top():
        return ref.topk(512, dim=-1, sorted=False).indices.int().contiguous()

    def sort():
        return ref.sort(descending=True).indices[:, :512].int().contiguous()

    print("SELECT", count, paired(top, sort), flush=True)


def rank_ab():
    import qwen4_index as new
    import qwen4_index_fda178e as old
    from qwen4_state import Row

    def bench(fn):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = torch.npu.memory_allocated()
        out = fn()
        torch.npu.synchronize()
        return torch.npu.max_memory_allocated() - start, out

    torch.manual_seed(42)
    n = 64

    def rand(*s):
        return torch.randn(*s, dtype=torch.half, device="npu")

    gamma = rand(128)

    def norm(x):
        return torch_npu.npu_rms_norm(x, gamma, epsilon=1e-6)[0]

    qk = rand(n, 640)
    cache = rand(4224, 64)
    orig_score = new._score
    default_rank = new._rank

    def orig_rank(s):
        return s.topk(512, dim=-1, sorted=False).indices

    def dense(q, k):
        return orig_score(q, k.contiguous())

    def sort(s):
        return s.sort(descending=True).indices[:, :512].contiguous()

    for past in (2051, 3799, 3800, 4199):
        rows = tuple(Row(i, i + 1, past, i) for i in range(n))
        k = rand(n, 1050, 128)
        t = rand(n, 3, 128)

        def run(module, score, rank, rows=rows, k=k, t=t):
            new._score = score
            new._rank = rank
            return module.decode_index(qk, rows, k, t, cache, norm, norm)

        calls = [
            lambda: run(old, orig_score, orig_rank),
            lambda: run(new, orig_score, orig_rank),
            lambda: run(new, dense, orig_rank),
            lambda: run(new, orig_score, sort),
            lambda: run(new, dense, sort),
        ]
        for f in calls:
            f()
        results = [bench(f) for f in calls]
        assert all(torch.equal(res[1][1][0].cpu(), results[0][1][1][0].cpu()) for res in results)
        print("RANK", past, paired(*calls), [r[0] for r in results], flush=True)
    new._score = orig_score
    new._rank = default_rank


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--paired", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--scores", action="store_true")
    ap.add_argument("--rank", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(42)
    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root.parents[1] / "vllm_ascend/_310p/ops"))
    torch.ops.load_library(str(root / "build/libqwen4_310p_torch.so"))
    if args.rank:
        rank_ab()
        sys.exit(0)
    if args.scores:
        ablate_scores()
    if args.sweep:
        for n in (64, 3600, 3663, 3601, 3648, 3696, 3712):
            hc_path(n)
        tie_sweep()
    if args.paired:
        compare_index()
    for n in (64, 3600, 3663):
        hc(n, args.trial)
    for past in (2051, 3799, 3800):
        index(past, args.baseline)
