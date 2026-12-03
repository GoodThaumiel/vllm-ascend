// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace AscendC {
struct QuantMatmulDequantTilingData {
    uint32_t coreNum, MCoreNum, NCoreNum, M, K, N, E, Mb, Nb, Kb;
    uint32_t fracN, fracK, weightBlockN1, perCoreIters, remainderIters, nBlockSize;
    uint32_t ubKMask, flags, originKAligned32, kPasses, phaseXChunk, wChunkKPasses;
    bool prequant;
#ifdef GMM1_INDEXED_PROBE
    uint32_t uniqueRows;
#endif
};
}
