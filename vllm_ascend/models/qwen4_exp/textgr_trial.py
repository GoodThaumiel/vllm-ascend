# SPDX-License-Identifier: Apache-2.0
"""Load the local arch22 build only in workers opting into TextGR."""

from functools import cache, lru_cache
from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger
from vllm.triton_utils import triton

from .textgr_plan import MAX_CORES, plan


@lru_cache(maxsize=1)
def _load_bridge() -> None:
    folder = Path(__file__).resolve().parent / "_textgr"
    for name in ("bridge.so", "Pgv.so", "Dnkv.so"):
        if not (folder / name).is_file():
            raise RuntimeError(f"Missing {name}. Run bash tools/qwen4_a2/build.sh textgr or omit textgr")
    torch.ops.load_library(str(folder / "bridge.so"))


@cache
def mid_limit() -> int:
    _load_bridge()
    supported = getattr(torch.ops.q4_loop, "supports_mid", None)
    if supported is None or not supported():
        return 0
    if not (Path(__file__).resolve().parent / "_textgr/M64.so").is_file():
        raise RuntimeError("Missing M64.so in the TextGR build")
    limit = getattr(torch.ops.q4_loop, "max_mid_rows", None)
    # The first M64 bridge rejects step 256 above 768 rows.
    return limit() if limit is not None else 768


@cache
def load_textgr(device: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device)
    cores = min(MAX_CORES, int(props["num_aicore"]), int(props["num_vectorcore"]) // 2)
    if cores <= 0:
        raise RuntimeError("TextGR could not determine mixed Cube/Vector resources")
    _load_bridge()
    logger.info("TextGR ready device=%d mixed blocks=%d M64 max rows=%d", device, cores, mid_limit())
    return cores


def _dispatch(x, down, up, gate, gamma, cores):
    step = plan(x.size(0), cores, mid_limit=mid_limit())
    if step is not None and all(
        t.is_contiguous() and torch_npu.get_npu_format(t) in (0, 2) for t in (x, down, up, gate, gamma)
    ):
        return torch.ops.q4_loop.run(x, down, up, gate, gamma, step, cores)
    mixed, injection = torch.ops.cann_ops_transformer.text_gated_residual(
        x.unsqueeze(0), down, up, w_gate=gate, channels=4, gamma=gamma, eps=1e-6, need_backward=False
    )[:2]
    return mixed.squeeze(0), injection.squeeze(0)


def _meta(x, down, up, gate, gamma, cores):
    return x.new_empty((x.size(0), 2048)), x.new_empty((x.size(0), 4))


# Library owns the dispatcher registrations for this worker's lifetime.
_LIB = torch.library.Library("q4_loop", "FRAGMENT")
_LIB.define("mix(Tensor x, Tensor d, Tensor u, Tensor w, Tensor g, int cores) -> (Tensor, Tensor)")
_LIB.impl("mix", _dispatch, "PrivateUse1")
_LIB.impl("mix", _meta, "Meta")
