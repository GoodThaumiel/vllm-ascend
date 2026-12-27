# SPDX-License-Identifier: Apache-2.0
"""B4-only shape contract shared by the worker, CLI and standalone verification."""

from hashlib import sha256
from pathlib import Path

TP_SIZES = (4, 8)
VOCAB = 248320
TILE = 8192
PREFILL = (512, 896, 1792)
DECODE = tuple(range(1, 13)) + (14, 16, 20, 24, 32, 40, 48, 56, 64)
# Draft step 1/2 use a separate graph ladder, with padding above six.
DRAFT = (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20)
ROOT = Path(__file__).resolve().parent
BUILD = ROOT.parents[1] / "build/q4a2/b4_step/current"


def geometry(tp):
    if tp not in TP_SIZES:
        raise ValueError("B4 V2 requires TP4 or TP8")
    cols = VOCAB // tp
    tiles = (cols + TILE - 1) // TILE
    if cols % 16 or tiles * tp != 32 or cols * tp != VOCAB:
        raise ValueError("Unsupported sharded vocabulary layout")
    return cols, tiles


def library():
    folder = BUILD.resolve()
    files = ("bridge.cpp", "step.asc", "build.sh")
    expected = "".join(f"{sha256((ROOT / 'b4_step' / name).read_bytes()).hexdigest()}  {name}\n" for name in files)
    if (
        not all((folder / name).is_file() for name in ("sources.sha", "step.so", "bridge.so"))
        or (folder / "sources.sha").read_text() != expected
    ):
        raise RuntimeError("Missing or stale B4 kernel. Run bash tools/qwen4_a2/build.sh b4-v2")
    return folder / "bridge.so"
