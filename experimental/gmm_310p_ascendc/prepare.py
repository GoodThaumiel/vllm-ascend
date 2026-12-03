#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the two 310P service paths from the matching CANN 9.2.1 source."""

import argparse
import shutil
from pathlib import Path

GMM2_ABLATIONS = (
    "baseline", "reuse-row", "epi32", "both", "quant8", "quant8-epi32",
    "fused-epi", "quant8-fused-epi", "quant16-fused-epi",
    "quant16-fused-epi-panel7", "quant16-fused-epi-scale", "quant16-fused-epi-panel7-scale",
)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"CANN 9.2.1 source anchor does not match: {old}")
    return text.replace(old, new)


def prepare(source, target, gmm2_ablation="baseline"):
    target.mkdir(parents=True, exist_ok=True)
    reuse_row = gmm2_ablation in ("reuse-row", "both")
    batch_quant = gmm2_ablation.startswith(("quant8", "quant16"))
    quant_rows = 16 if gmm2_ablation.startswith("quant16") else 8
    fuse_epi = "fused-epi" in gmm2_ablation
    epi_panel_groups = 7 if "-panel7" in gmm2_ablation else 4
    reuse_epi_scale = gmm2_ablation.endswith("-scale")
    epi_rows = 32 if gmm2_ablation in ("epi32", "both", "quant8-epi32") else 16
    for part in ("config", "tiling_key", "utils", "kernel", "init", "phase_x", "phase_mm", "phase_d"):
        name = f"quant_grouped_matmul_dequant_{part}.h"
        text = (source / name).read_text()
        if part == "kernel":
            text = replace_once(
                text,
                "    // Phase-level helpers",
                """    GM_ADDR prequantX_ = nullptr;
    GM_ADDR prequantScale_ = nullptr;
#ifdef GMM1_INDEXED_PROBE
    GM_ADDR indexedRows_ = nullptr;
#endif
    LocalTensor<uint32_t> epiIndices_;
    __aicore__ inline void LoadPrequantX(uint32_t start, uint32_t rows);
    __aicore__ inline void QuantizeGMM2ReusingRow(uint64_t start, uint32_t rows);
    __aicore__ inline void QuantizeGMM2Block(uint64_t start, uint32_t rows);
    __aicore__ inline void ScaleEpilogue(LocalTensor<half> output, LocalTensor<half> input,
                                         uint32_t rows, uint32_t columns);
    __aicore__ inline void ScaleEpilogueNZ(LocalTensor<half> output, LocalTensor<half> work,
                                          uint32_t rows, uint32_t alignedRows, uint32_t columns, bool firstColumnBatch);

"""
                f"    static constexpr bool GMM2_REUSE_ROW = {str(reuse_row).lower()};\n"
                f"    static constexpr bool GMM2_BATCH_QUANT = {str(batch_quant).lower()};\n"
                f"    static constexpr uint32_t GMM2_QUANT_ROWS = {quant_rows};\n"
                f"    static constexpr bool GMM2_FUSE_EPI = {str(fuse_epi).lower()};\n"
                f"    static constexpr uint32_t GMM2_EPI_PANEL_GROUPS = {epi_panel_groups};\n"
                f"    static constexpr bool GMM2_REUSE_EPI_SCALE = {str(reuse_epi_scale).lower()};\n"
                "    static constexpr uint32_t GMM2_BRCB_RESERVED = GMM2_BATCH_QUANT ? 8 * 1024 : 0;\n"
                f"    static constexpr uint32_t GMM2_EPI_ROWS = {epi_rows};\n\n"
                "    // Phase-level helpers",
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
                """    tiling_ = tiling;
    prequantX_ = x;
    prequantScale_ = x_scale;
#ifdef GMM1_INDEXED_PROBE
    indexedRows_ = x_offset;
#endif""",
            )
            text = replace_once(
                text,
                "    (void)phaseXStart;",
                """    // 310P Brcb uses scratch at the UB top. Keep the persistent
    // epilogue indices below that scratch when GMM2 batches activation scales.
    const uint32_t strip = tiling_->prequant ? 8 : GMM2_EPI_ROWS;
    const uint32_t reserved = tiling_->prequant ? 0 : GMM2_BRCB_RESERVED;
    epiIndices_ = arena[UB_BYTES - reserved - strip * Nb * sizeof(uint32_t)].ReinterpretCast<uint32_t>();
    auto indices = epiIndices_.template ReinterpretCast<int32_t>();
    const bool fuse = GMM2_FUSE_EPI && !tiling_->prequant;
    const uint32_t indexRows = fuse ? Mb : strip;
    const uint32_t indexCols = fuse ? N_FRACTAL : Nb;
    for (uint32_t row = 0; row < indexRows; ++row) {
        Duplicate<int32_t>(indices[row * indexCols], static_cast<int32_t>(row * sizeof(float)), indexCols);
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
    } else if constexpr (GMM2_BATCH_QUANT) {
        QuantizeGMM2Block(mStart, mCount);
    } else if constexpr (GMM2_REUSE_ROW) {
        QuantizeGMM2ReusingRow(mStart, mCount);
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
            text = replace_once(
                text,
                "    PhaseXWriteXL1(mCount);",
                """    PhaseXWriteXL1(mCount);
#if defined(GMM2_PROBE_STAGE) && GMM2_PROBE_STAGE == 1
    if (!tiling_->prequant) {
        // Consume xL1-ready on MTE1 and re-prime xL1 and UB for the next mTile.
        WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5);
        return;
    }
#endif""",
            )
            text = replace_once(
                text,
                "    DataCopyEnhancedParams vdeqP;",
                """#if defined(GMM2_PROBE_STAGE) && GMM2_PROBE_STAGE == 2
    if (!tiling_->prequant) {
        // The Cube and scale-load waits are complete. Return the three slots
        // that the omitted epilogue normally re-primes.
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_M>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        return;
    }
#endif

    DataCopyEnhancedParams vdeqP;""",
            )
            text = replace_once(
                text,
                "    ScaleEpilogue(finalOut, scatterDst, mCount, nSize);",
                """#if defined(GMM2_PROBE_STAGE) && GMM2_PROBE_STAGE == 3
    if (!tiling_->prequant) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);
        return;
    }
#endif
    ScaleEpilogue(finalOut, scatterDst, mCount, nSize);""",
            )
            if fuse_epi:
                start = text.index("    // NZ->ND scatter via")
                end = text.index("    // ---- MTE3: UB -> GM ----", start)
                fallback = "\n".join(
                    f"    {line}" if line and not line.startswith("#") else line
                    for line in text[start:end].rstrip().splitlines()
                )
                text = (
                    text[:start]
                    + """    if (!tiling_->prequant) {
        ScaleEpilogueNZ(finalOut, scatterDst, mCount, mAligned, nSize, isFirstCb);
    } else {
"""
                    + fallback
                    + "\n    }\n\n"
                    + text[end:]
                )
        (target / name).write_text(text)
    shutil.copyfile(Path(__file__).with_name("prefill_paths.h"), target / "prefill_paths.h")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--gmm2-ablation", choices=GMM2_ABLATIONS, default="baseline")
    args = parser.parse_args()
    prepare(args.source, args.target, args.gmm2_ablation)
