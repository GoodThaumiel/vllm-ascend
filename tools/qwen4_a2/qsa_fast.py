# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 fixed-width decode for the paired vLLM core."""

from collections import Counter
from pathlib import Path

import torch

LIBRARY = Path(__file__).resolve().parents[2] / "build/qsa_decode/current/bridge.so"


def eligible(meta, block, ratio, ring, work):
    n = meta.num_reqs
    width = meta.num_actual_tokens
    if not (1 <= n <= 32 and width == n * 4 and meta.max_query_len == 4):
        return False
    if not 0 < block <= 65536:
        return False
    if ring:
        if ratio != 1 or work is not None or not 0 < ring <= 65536:
            return False
    elif ratio != 4 or work is None or work.shape != (7 * n // 4, 2):
        return False
    flags = meta.is_prefilling
    starts = meta.query_start_loc_cpu
    if flags is None or flags.device.type != "cpu" or starts.device.type != "cpu":
        return False
    if flags.numel() < n or any(flags[:n].tolist()) or starts.numel() != n + 1:
        return False
    if starts.tolist() != list(range(0, width + 1, 4)):
        return False
    table = meta.block_table_tensor
    mask = meta.slot_mapping
    return (
        meta.query_start_loc.shape == (n + 1,)
        and meta.seq_lens.shape == (n,)
        and table.ndim == 2
        and table.shape[0] >= n
        and table.shape[1] > 0
        and table.stride(1) == 1
        and table.shape[1] <= table.stride(0) <= 65536
        and table.dtype == torch.int32
        and mask.dtype in (torch.int32, torch.int64)
        and mask.ndim == 1
        and mask.numel() >= width
        and mask.is_contiguous()
        and meta.query_start_loc.dtype == torch.int32
        and meta.query_start_loc.is_contiguous()
        and meta.seq_lens.dtype == torch.int32
        and meta.seq_lens.is_contiguous()
        and getattr(meta, "_token_to_req_indices_cache", None) is None
        and getattr(meta, "pcp_context", None) is None
    )


class DecodeMetadata:
    def __init__(self, reference, cores=1, verify=False):
        torch.ops.load_library(str(LIBRARY.resolve(strict=True)))
        self.reference = reference
        self.build = torch.ops.q4_metadata.build
        self.cores = cores
        self.verify = verify
        self.stats = Counter()

    def __call__(
        self,
        meta,
        req,
        pos,
        visible,
        slots,
        *,
        storage_block_size,
        compress_ratio,
        circular_buffer_size=0,
        k_work_metadata_buffer=None,
        request_capacity=None,
    ):
        ring = circular_buffer_size
        work = k_work_metadata_buffer
        size = meta.num_actual_tokens
        block = storage_block_size
        if slots.numel() > 65536 or not eligible(meta, block, compress_ratio, ring, work):
            if self.verify and size == 4 * meta.num_reqs and not self.stats["miss"]:
                self.stats["miss"] += 1
                print(
                    "qsa miss",
                    size,
                    meta.max_query_len,
                    meta.query_start_loc_cpu,
                    meta.is_prefilling,
                    meta.seq_lens.shape,
                    meta.seq_lens.dtype,
                    meta.block_table_tensor.dtype,
                    meta.query_start_loc.dtype,
                    meta.query_start_loc.shape,
                    meta.block_table_tensor.shape,
                    meta.block_table_tensor.stride(),
                    meta.slot_mapping.dtype,
                    meta.slot_mapping.shape,
                    block,
                    compress_ratio,
                    ring,
                    work.shape if work is not None else None,
                    meta._token_to_req_indices_cache is not None,
                    flush=True,
                )
            self.stats["fallback"] += 1
            return self.reference(
                meta,
                req,
                pos,
                visible,
                slots,
                storage_block_size=block,
                compress_ratio=compress_ratio,
                circular_buffer_size=ring,
                k_work_metadata_buffer=work,
                request_capacity=request_capacity,
            )

        jobs = work if work is not None else req[:0].view(0, 2)
        self.build(
            meta.query_start_loc,
            meta.seq_lens,
            meta.block_table_tensor,
            meta.slot_mapping,
            req,
            pos,
            visible,
            slots,
            jobs,
            block,
            ring,
            min(self.cores, meta.num_reqs),
        )
        result = req[:size], pos[:size], visible[:size], slots[:size]
        if self.verify:
            self.check(meta, result, slots, work, block, compress_ratio, ring, request_capacity)
        meta._token_to_req_indices_cache = result[0]
        self.stats["ring" if ring else "compressed"] += 1
        return result

    def check(self, meta, result, slots, work, block, ratio, ring, capacity):
        # A fresh output set prevents the reference overwriting the candidate.
        other = [torch.empty_like(t) for t in (*result[:3], slots)]
        jobs = None if work is None else torch.empty_like(work)
        saved = meta._token_to_req_indices_cache
        try:
            ref = self.reference(
                meta,
                *other,
                storage_block_size=block,
                compress_ratio=ratio,
                circular_buffer_size=ring,
                k_work_metadata_buffer=jobs,
                request_capacity=capacity,
            )
            for name, expected, actual in zip(
                ("request", "position", "visible", "slot"), (*ref[:3], other[3]), (*result[:3], slots)
            ):
                if not torch.equal(expected, actual):
                    raise AssertionError(f"QSA {name} mismatch, ring={ring}, n={meta.num_reqs}")
            if jobs is not None and not torch.equal(jobs, work):
                raise AssertionError("QSA k_work mismatch")
        finally:
            meta._token_to_req_indices_cache = saved
