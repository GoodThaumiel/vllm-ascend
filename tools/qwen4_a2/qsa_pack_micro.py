# SPDX-License-Identifier: Apache-2.0
"""Single-die LI-v2 pack correctness and same-process paired graph timing."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import torch
import torch_npu
from qsa_pack_impl import PrefillPack

from vllm_ascend.ops.triton.qwen4_exp.qsa import pack_qsa_group_indices_npu as original

i32 = torch.int32


def measure(funcs, rounds):
    graphs = {}
    outputs = {}
    for tag, fn in funcs.items():
        for _ in range(4):
            fn()
        torch.npu.synchronize()
        graphs[tag] = torch.npu.NPUGraph()
        with torch.npu.graph(graphs[tag]):
            outputs[tag] = fn()
        for _ in range(4):
            graphs[tag].replay()
        torch.npu.synchronize()
    samples = {key: [] for key in graphs}
    for rep in range(rounds):
        order = list(graphs)
        random.Random(100 + rep).shuffle(order)
        for key in order:
            torch.npu.synchronize()
            begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            begin.record()
            for _ in range(8):
                graphs[key].replay()
            end.record()
            end.synchronize()
            samples[key].append(round(begin.elapsed_time(end) * 1000 / 8, 3))
    return {key: dict(us=median(v), minimum=min(v), samples=v) for key, v in samples.items()}


def sample(m, odd, small, rounds, selector):
    num = min(m, 64 if odd else 4)
    lengths = torch.randint(0, 17409, (num,), dtype=i32)
    lengths[0] = 17408
    ids = torch.arange(m, dtype=i32) % num
    pos = torch.arange(m)
    if odd:
        ids[::23] = -1
        ids[::29] = num
        pos[1::97] = -1
    raw = torch.randint(-1, 4096, (m, 512), dtype=i32)
    page = 128
    pages = (m + page - 1) // page + 3
    step = 512 if odd else 256
    pitch = page * step + (64 if odd else page * 256)

    def cache():
        backing = torch.full((pages, pitch), -7.25, dtype=torch.bfloat16, device="npu")
        return backing, backing.as_strided((pages, page, 1, 256), (pitch, step, 256, 1))

    slot = torch.arange(m) + page
    if odd:
        slot = slot[torch.randperm(m)]
        slot[::11] = -1
        slot[::37] = pages * page
    # Trailing gaps in the projection and the physical cache are intentional.
    kv = torch.randn((m, 2, 320 if odd else 256), dtype=torch.bfloat16)
    if small:
        slot = slot.int()
    x = kv.npu()
    k, v = x[:, 0, :256], x[:, 1, :256]
    if not odd:
        k, v = k.contiguous(), v.contiguous()
    g, p, seq, r, s = [z.npu() for z in (raw, pos, lengths, ids, slot)]
    out0 = torch.full((m, 515), -109, dtype=i32, device="npu")
    out1 = torch.full((m, 515), -110, dtype=i32, device="npu")
    if odd:
        (bk, ck), (bv, cv), (bk1, ck1), (bv1, cv1) = [cache() for _ in range(4)]
    else:
        # Real 128-row pages place V in the second half of the same physical page.
        (bk, ck), (bk1, ck1) = cache(), cache()
        bv, bv1 = bk, bk1
        cv = bk.as_strided(ck.size(), ck.stride(), page * 256)
        cv1 = bk1.as_strided(ck1.size(), ck1.stride(), page * 256)

    def ref():
        return original(g, p, seq, r, 4, 2048, out0, key=k, value=v, key_cache=ck, value_cache=cv, slot_mapping=s)

    def candidate(cores=40):
        torch.ops.q4_pack.store(g, p, seq, r, s, k, v, out1, ck1, cv1, min(cores, (m + 7) // 8))
        return out1

    ref()
    candidate()
    # Independent CPU oracle guards against treating the old kernel as ground truth.
    limit = torch.where((ids >= 0) & (ids < num), lengths[ids.clamp(0, num - 1).long()], 0)
    usable = torch.minimum(pos + 1, limit).clamp_min(0)
    answer = torch.full((m, 515), -1, dtype=i32)
    answer[:, :512] = torch.where(torch.arange(512)[None, :] < (usable[:, None] // 4), raw, -1)
    tail = ((pos + 1) // 4 * 4)[:, None] + torch.arange(3)
    answer[:, 512:] = torch.where(tail < usable[:, None], tail, -1).int()

    def check():
        for name, o in [("original", out0), ("new", out1)]:
            got = o.cpu()
            if not torch.equal(got, answer):
                bad = (got != answer).nonzero()
                a, b = bad[0].tolist()
                raise AssertionError((name, len(bad), a, b, int(got[a, b]), int(answer[a, b])))
        valid = (slot >= 0) & (slot < pages * page)
        z = slot[valid].long()
        for left, right, j in ((bk, bk1, 0), (bv, bv1, 1)):
            if not torch.equal(left.view(torch.int16), right.view(torch.int16)):
                raise AssertionError(("cache", j))
            expected = torch.full((pages, pitch), -7.25, dtype=torch.bfloat16)
            for channel in [j] if odd else [0, 1]:
                base = 0 if odd else channel * page * 256
                plane = expected.as_strided((pages, page, 256), (pitch, step, 1), base)
                plane[z // page, z % page] = kv[valid, channel, :256]
            if not torch.equal(expected.view(torch.int16), right.cpu().view(torch.int16)):
                raise AssertionError(("CPU cache", j))
            if not odd:
                break

    check()
    for width in (24, 48):
        out1.fill_(-110)
        bk1.fill_(-7.25)
        bv1.fill_(-7.25)
        candidate(width)
        check()

    if m >= 896:
        before = selector.hits[m]
        selector(g, p, seq, r, 4, 2048, out1, key=k, value=v, key_cache=ck1, value_cache=cv1, slot_mapping=s)
        if selector.hits[m] != before + 1:
            raise AssertionError(dict(selector.misses))
        check()
    if small and not odd and m in (256, 512, 896, 2048, 4096, 8192, 16128, 16384):
        stats = measure(
            {"triton": ref, "aiv40": candidate, "aiv24": lambda: candidate(24), "aiv48": lambda: candidate(48)}, rounds
        )
        check()
        return stats
    return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=25)
    args = parser.parse_args()
    if args.rounds < 1 or args.out.exists():
        parser.error("Specify a fresh output path and a positive number of rounds")
    torch.npu.set_device(0)
    torch.manual_seed(1225)
    selector = PrefillPack(original, verify=True)
    sizes = (
        1,
        3,
        7,
        8,
        9,
        55,
        56,
        57,
        127,
        128,
        255,
        256,
        257,
        512,
        896,
        1792,
        2047,
        2048,
        2049,
        4096,
        8192,
        16128,
        16383,
        16384,
    )
    result = dict(
        schema="q4_pack_1",
        device=torch.npu.get_device_name(0),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        verified=0,
        sizes=sizes,
        rows=[],
    )
    for m in sizes:
        for odd in (False, True):
            for small in (True, False):
                stats = sample(m, odd, small, args.rounds, selector)
                result["verified"] += 1
                if stats:
                    result["rows"].append(dict(m=m, stats=stats))
                    print(m, {k: x["us"] for k, x in stats.items()}, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(result, stream)
    print("Verified", result["verified"], "cases")


if __name__ == "__main__":
    main()
