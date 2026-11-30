#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the two 310P service paths from the matching CANN 9.2.1 source."""

import argparse
import shutil
from pathlib import Path


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"CANN 9.2.1 source anchor does not match: {old}")
    return text.replace(old, new)


def prepare(source, target):
    target.mkdir(parents=True, exist_ok=True)
    for part in ("config", "tiling_key", "utils", "kernel", "init", "phase_x", "phase_mm", "phase_d"):
        name = f"quant_grouped_matmul_dequant_{part}.h"
        text = (source / name).read_text()
        if part == "kernel":
            text = replace_once(
                text,
                "    // Phase-level helpers",
                """    GM_ADDR prequantX_ = nullptr;
    GM_ADDR prequantScale_ = nullptr;
    LocalTensor<uint32_t> epiIndices_;
    __aicore__ inline void LoadPrequantX(uint32_t start, uint32_t rows);
    __aicore__ inline void ScaleEpilogue(LocalTensor<half> output, LocalTensor<half> input,
                                         uint32_t rows, uint32_t columns);

    // Phase-level helpers""",
            )
            text = replace_once(
                text,
                '#include "quant_grouped_matmul_dequant_phase_d.h"',
                '#include "quant_grouped_matmul_dequant_phase_d.h"\n#include "prefill_paths.h"',
            )
        elif part == "init":
            text = replace_once(
                text,
                "    tiling_ = tiling;",
                "    tiling_ = tiling;\n    prequantX_ = x;\n    prequantScale_ = x_scale;",
            )
            text = replace_once(
                text,
                "    (void)phaseXStart;",
                """    // Top-of-UB space is disjoint from the two fixed tile layouts.
    const uint32_t strip = tiling_->prequant ? 8 : 16;
    epiIndices_ = arena[UB_BYTES - strip * Nb * sizeof(uint32_t)].ReinterpretCast<uint32_t>();
    auto indices = epiIndices_.template ReinterpretCast<int32_t>();
    for (uint32_t row = 0; row < strip; ++row) {
        Duplicate<int32_t>(indices[row * Nb], static_cast<int32_t>(row * sizeof(float)), Nb);
    }
    PipeBarrier<PIPE_V>();
    (void)phaseXStart;""",
            )
        elif part == "phase_mm":
            text = replace_once(
                text,
                "    PhaseXDynamicQuant(mStart, mCount);",
                """    if (tiling_->prequant) {
        LoadPrequantX(mStart, mCount);
    } else {
        PhaseXDynamicQuant(mStart, mCount);
    }""",
            )
            start = text.index("    if constexpr (HasPertoken) {\n        LocalTensor<float> rowFp32")
            end = text.index("    // ---- MTE3: UB -> GM ----", start)
            text = (
                text[:start]
                + """    ScaleEpilogue(finalOut, scatterDst, mCount, nSize);

"""
                + text[end:]
            )
        (target / name).write_text(text)
    shutil.copyfile(Path(__file__).with_name("prefill_paths.h"), target / "prefill_paths.h")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.target)
