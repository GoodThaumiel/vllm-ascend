// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "tiling.h"
#include "quant_grouped_matmul_dequant_kernel.h"

namespace {
template <bool Prequant>
__aicore__ inline void Run(
    GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale, GM_ADDR groupList, GM_ADDR tokenScale, GM_ADDR y, uint32_t rows,
    GM_ADDR sortedRows = nullptr, uint32_t uniqueRows = 0)
{
    using namespace AscendC;
    SetAtomicNone();
    constexpr uint32_t K = Prequant ? 2048 : 256;
    constexpr uint32_t N = Prequant ? 512 : 2048;
    constexpr uint32_t Mb = Prequant ? 64 : 128;
    QuantMatmulDequantTilingData tiling{};
    tiling.coreNum = tiling.MCoreNum = 8;
    tiling.NCoreNum = 1;
    tiling.M = rows;
    tiling.K = tiling.originKAligned32 = tiling.phaseXChunk = K;
    tiling.N = N;
    tiling.E = 256;
    tiling.Mb = Mb;
    tiling.Nb = 256;
    tiling.Kb = 128;
    tiling.fracN = N / 16;
    tiling.fracK = K / 32;
    tiling.kPasses = K / tiling.Kb;
    tiling.wChunkKPasses = Prequant ? 8 : 2;
    tiling.nBlockSize = N / tiling.Nb;
    tiling.flags = (1u << FLAG_BIT_DYNAMIC_QUANT) | (1u << FLAG_BIT_PER_TOKEN) |
                   (1u << FLAG_BIT_L2_WEIGHT_FITS) | (1u << FLAG_BIT_HAS_X_RAW_L1) | (1u << FLAG_BIT_DBL0C);
    tiling.prequant = Prequant;
#ifdef GMM1_INDEXED_PROBE
    tiling.uniqueRows = uniqueRows;
#else
    (void)uniqueRows;
#endif
    TPipe pipe;
    QuantGroupedMatmulDequant<true, false, false, false, false, false> op;
    op.Init(x, weight, weightScale, groupList, nullptr, tokenScale, sortedRows, nullptr, y, nullptr, &tiling, &pipe);
    op.Process();
}
}

extern "C" __global__ __aicore__ void replayssm_310p_prefill_gmm1(
    GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale, GM_ADDR groupList, GM_ADDR tokenScale, GM_ADDR y, uint32_t rows)
{
    Run<true>(x, weight, weightScale, groupList, tokenScale, y, rows);
}

extern "C" __global__ __aicore__ void replayssm_310p_prefill_gmm2(
    GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale, GM_ADDR groupList, GM_ADDR y, uint32_t rows)
{
    Run<false>(x, weight, weightScale, groupList, nullptr, y, rows);
}

#ifdef GMM1_INDEXED_PROBE
extern "C" __global__ __aicore__ void replayssm_310p_prefill_gmm1_indexed(
    GM_ADDR x, GM_ADDR weight, GM_ADDR weightScale, GM_ADDR groupList, GM_ADDR tokenScale,
    GM_ADDR sortedRows, GM_ADDR y, uint32_t rows, uint32_t uniqueRows)
{
    Run<true>(x, weight, weightScale, groupList, tokenScale, y, rows, sortedRows, uniqueRows);
}
#endif
