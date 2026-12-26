# SPDX-License-Identifier: Apache-2.0
"""Opt-in LI-v2 packing for live, unremapped Qwen4 Prefill rows."""

import os
from collections import Counter
from pathlib import Path

import torch
import torch_npu

_BUILD = Path(__file__).resolve().parents[2] / "build"
if os.environ.get("Q4_A3_LAYOUT") == "1":
    _BUILD = _BUILD / "q4a3"
LIBRARY = _BUILD / "qsa_pack/current/bridge.so"


class PrefillPack:
    """Worker-local post-warmup override. Forward all other layouts to Triton.

    LI-v2 supplies contiguous per-request positions, at most 17408 tokens and
    unique valid slots. Both caches may share storage on interleaved pages.
    This path never reads a device value on the host unless verify is set.
    """

    def __init__(self, original, library=None, *, verify=False, cores=40):
        if cores not in (24, 40, 48):
            raise ValueError("Unsupported launch width")
        if library is None:
            library = LIBRARY
        torch.ops.load_library(str(Path(library).resolve(strict=True)))
        self.op = torch.ops.q4_pack.store
        self.original = original
        self.verify = verify
        self.cores = cores
        self.hits = Counter()
        self.first = True
        self.misses = Counter()

    def reason(self, groups, pos, lengths, req, ratio, topk, out, key, value, kc, vc, slots, source):
        m = groups.shape[0]
        if not 896 <= m <= 16384 or ratio != 4 or topk != 2048:
            return "size"
        tensors = (groups, pos, lengths, req, out, key, value, kc, vc, slots)
        if source is not None or any(x is None for x in tensors):
            return "unfused"
        if groups.device.type != "npu" or any(x.device != groups.device for x in tensors):
            return "device"
        if any(x.dtype != torch.int32 for x in (groups, lengths, req, out)):
            return "index_dtype"
        if pos.dtype != torch.int64 or slots.dtype not in (torch.int32, torch.int64):
            return "slot_dtype"
        if any(x.dtype != torch.bfloat16 for x in (key, value, kc, vc)):
            return "kv_dtype"
        if groups.shape != (m, 512) or out.shape != (m, 515):
            return "columns"
        if lengths.ndim != 1 or not 1 <= lengths.numel() <= 64:
            return "lens"
        if any(x.shape != (m,) for x in (pos, req, slots)):
            return "rows"
        if not all(x.is_contiguous() for x in (groups, pos, lengths, req, slots, out)):
            return "layout"
        for x in (key, value):
            if x.shape != (m, 256) or x.stride(1) != 1 or not 256 <= x.stride(0) <= 32768:
                return "kv"
        if kc.shape != vc.shape or kc.ndim != 4 or kc.shape[2:] != (1, 256):
            return "cache"
        if not 0 < kc.shape[0] <= 1048576 or not 0 < kc.shape[1] <= 16384:
            return "capacity"
        if kc.stride()[:2] != vc.stride()[:2] or kc.stride(3) != 1 or vc.stride(3) != 1:
            return "cache_stride"
        if not 256 <= kc.stride(1) <= 32768 or not kc.shape[1] * kc.stride(1) <= kc.stride(0) < 2**31:
            return "cache_pitch"
        if not all(int(torch_npu.get_npu_format(x)) in (0, 2) for x in tensors):
            return "format"
        return None

    def __call__(
        self,
        block_indices,
        query_positions,
        sequence_lengths,
        token_to_req,
        compress_ratio,
        token_topk,
        out=None,
        *,
        key=None,
        value=None,
        key_cache=None,
        value_cache=None,
        slot_mapping=None,
        source_row_map=None,
    ):
        args = (block_indices, query_positions, sequence_lengths, token_to_req, compress_ratio, token_topk)
        k = key[:, 0] if key is not None and key.ndim == 3 and key.size(1) == 1 else key
        v = value[:, 0] if value is not None and value.ndim == 3 and value.size(1) == 1 else value
        reason = self.reason(*args, out, k, v, key_cache, value_cache, slot_mapping, source_row_map)
        if reason:
            self.misses[reason] += 1
            return self.original(
                *args,
                out,
                key=key,
                value=value,
                key_cache=key_cache,
                value_cache=value_cache,
                slot_mapping=slot_mapping,
                source_row_map=source_row_map,
            )
        self.op(*args[:4], slot_mapping, k, v, out, key_cache, value_cache, self.cores)
        if self.verify:
            ref = self.original(*args)
            if not torch.equal(ref, out):
                raise ValueError("LI-v2 compact group mismatch")
            slots = slot_mapping.cpu().long()
            valid = (slots >= 0) & (slots < key_cache.size(0) * key_cache.size(1))
            idx = slots[valid]
            if torch.unique(idx).numel() != idx.numel():
                raise ValueError("Cache store requires unique valid slots")
            # Only gather the slots touched by this invocation.
            page, offset = (idx // key_cache.size(1)).to(out.device), (idx % key_cache.size(1)).to(out.device)
            for src, cache in ((k, key_cache), (v, value_cache)):
                data = cache[page, offset, 0, :].cpu()
                expected = src.cpu()[valid].contiguous()
                if not torch.equal(data.contiguous().view(torch.int16), expected.view(torch.int16)):
                    raise ValueError("QSA cache write mismatch")
        if self.first:
            print("QSA Prefill pack hit", block_indices.shape[0], slot_mapping.dtype, self.cores, flush=True)
            self.first = False
        self.hits[block_indices.shape[0]] += 1
        return out
