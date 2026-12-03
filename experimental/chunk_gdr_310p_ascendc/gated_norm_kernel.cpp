// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kWidth = 128;
constexpr uint32_t kRows = 64;
constexpr uint32_t kElements = kRows * kWidth;
constexpr uint32_t kVec = 64;
constexpr uint32_t kBlockFloats = 8;
constexpr uint32_t kRowBlocks = kWidth / kBlockFloats;

class GatedNorm {
public:
    __aicore__ inline void Run(GM_ADDR x, GM_ADDR z, GM_ADDR w, GM_ADDR y, GM_ADDR stages, uint32_t totalRows,
                              uint32_t heads, uint32_t gateStride, float eps, uint32_t mode)
    {
        GlobalTensor<half> xGm, zGm, wGm, yGm, stagesGm;
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), totalRows * kWidth);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z), (totalRows / heads - 1) * gateStride + heads * kWidth);
        wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w), kWidth);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), totalRows * kWidth);
        if (mode == 1) {
            stagesGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stages), 2 * totalRows * kWidth);
        }

        TPipe pipe;
        TBuf<TPosition::VECCALC> data, gate, xFloat, scratch, weight, stats, broadcast, gateFloat;
        pipe.InitBuffer(data, kElements * sizeof(half));
        pipe.InitBuffer(gate, kElements * sizeof(half));
        pipe.InitBuffer(xFloat, kElements * sizeof(float));
        pipe.InitBuffer(scratch, kElements * sizeof(float));
        pipe.InitBuffer(weight, kWidth * sizeof(float));
        pipe.InitBuffer(stats, 3 * kRows * sizeof(float));
        // Keep the top of UB free for the M200 Brcb internal workspace.
        pipe.InitBuffer(broadcast, kRows * kBlockFloats * sizeof(float));
        if (mode == 2) {
            pipe.InitBuffer(gateFloat, kElements * sizeof(float));
        }

        auto xHalf = data.Get<half>();
        auto zHalf = gate.Get<half>();
        auto xf = xFloat.Get<float>();
        auto tmp = scratch.Get<float>();
        auto gamma = weight.Get<float>();
        auto ss = stats.Get<float>();
        auto scales = broadcast.Get<float>();
        const bool preNormalized = mode == 4;
        if (!preNormalized) {
            DataCopy(xHalf, wGm, kWidth);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(gamma, xHalf, RoundMode::CAST_NONE, kWidth);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }

        const uint32_t tiles = (totalRows + kRows - 1) / kRows;
        const uint32_t cores = GetBlockNum();
        const uint32_t core = GetBlockIdx();
        for (uint32_t tile = tiles * core / cores; tile < tiles * (core + 1) / cores; ++tile) {
            const uint32_t row = tile * kRows;
            const uint32_t rows = totalRows - row < kRows ? totalRows - row : kRows;
            const uint32_t count = rows * kWidth;
            DataCopy(xHalf, xGm[row * kWidth], count);
            if (gateStride == heads * kWidth) {
                DataCopy(zHalf, zGm[row * kWidth], count);
            } else {
                constexpr uint32_t kHalfBlock = 16;
                const uint16_t tokenBlocks = heads * kWidth / kHalfBlock;
                const uint16_t gap = gateStride / kHalfBlock - tokenBlocks;
                DataCopy(zHalf, zGm[(row / heads) * gateStride],
                         DataCopyParams{static_cast<uint16_t>(rows / heads), tokenBlocks, gap, 0});
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            if (!preNormalized) {
                Normalize(xf, tmp, xHalf, gamma, ss, scales, rows, eps, mode);
            }
            Cast(tmp, zHalf, RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            if (mode == 2) {
                auto activated = gateFloat.Get<float>();
                Silu(activated, tmp, count);
                PipeBarrier<PIPE_V>();
                Mul(xf, xf, activated, count);
                PipeBarrier<PIPE_V>();
                Cast(xHalf, xf, RoundMode::CAST_NONE, count);
            } else {
                if (!preNormalized) {
                    Cast(xHalf, xf, RoundMode::CAST_NONE, count);
                }
                Silu(xf, tmp, count);
                PipeBarrier<PIPE_V>();
                Cast(zHalf, xf, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                if (mode == 1) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                    DataCopy(stagesGm[row * kWidth], xHalf, count);
                    DataCopy(stagesGm[(totalRows + row) * kWidth], zHalf, count);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                }
                Mul(xHalf, xHalf, zHalf, count);
            }
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(yGm[row * kWidth], xHalf, count);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    __aicore__ inline void Normalize(LocalTensor<float> xf, LocalTensor<float> tmp, LocalTensor<half> xHalf,
                                    LocalTensor<float> gamma, LocalTensor<float> ss, LocalTensor<float> scales,
                                    uint32_t rows, float eps, uint32_t mode)
    {
        const uint32_t count = rows * kWidth;
        Cast(xf, xHalf, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(tmp, xf, xf, count);
        PipeBarrier<PIPE_V>();
        if (mode == 5) {
            // CANN RMSNorm folds the two halves before reducing across lanes.
            const BinaryRepeatParams rowStride{1, 1, 1, kRowBlocks, kRowBlocks, kRowBlocks};
            Add(tmp, tmp, tmp[kVec], kVec, rows, rowStride);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(ss, tmp, kVec, rows, 1, 1, kRowBlocks);
        } else {
            WholeReduceSum(ss, tmp, kVec, rows, 1, 1, kRowBlocks);
            WholeReduceSum(ss[kRows], tmp[kVec], kVec, rows, 1, 1, kRowBlocks);
            PipeBarrier<PIPE_V>();
            Add(ss, ss, ss[kRows], rows);
        }
        PipeBarrier<PIPE_V>();
        Muls(ss, ss, 1.0f / kWidth, rows);
        PipeBarrier<PIPE_V>();
        Adds(ss, ss, eps, rows);
        PipeBarrier<PIPE_V>();
        auto inverse = ss[kRows];
        if (mode == 5) {
            auto ones = ss[2 * kRows];
            Sqrt(ss, ss, rows);
            Duplicate(ones, 1.0f, rows);
            PipeBarrier<PIPE_V>();
            Div(inverse, ones, ss, rows);
        } else {
            Rsqrt(inverse, ss, rows);
        }
        PipeBarrier<PIPE_V>();
        if (mode == 3) {
            // Use the original FP32 mean + epsilon for both Newton iterations.
            auto correction = ss[2 * kRows];
            for (uint32_t i = 0; i < 2; ++i) {
                Mul(correction, ss, inverse, rows);
                PipeBarrier<PIPE_V>();
                Mul(correction, correction, inverse, rows);
                PipeBarrier<PIPE_V>();
                Muls(correction, correction, -0.5f, rows);
                PipeBarrier<PIPE_V>();
                Adds(correction, correction, 1.5f, rows);
                PipeBarrier<PIPE_V>();
                Mul(inverse, inverse, correction, rows);
                PipeBarrier<PIPE_V>();
            }
        }
        Brcb(scales, inverse, (rows + kBlockFloats - 1) / kBlockFloats, {1, kBlockFloats});
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams rowScale{1, 1, 0, kRowBlocks, kRowBlocks, 1};
        Mul(xf, xf, scales, kVec, rows, rowScale);
        Mul(xf[kVec], xf[kVec], scales, kVec, rows, rowScale);
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams weightScale{1, 1, 1, kRowBlocks, kRowBlocks, 0};
        Mul(xf, xf, gamma, kVec, rows, weightScale);
        Mul(xf[kVec], xf[kVec], gamma[kVec], kVec, rows, weightScale);
        PipeBarrier<PIPE_V>();
    }
};
} // namespace

extern "C" __global__ __aicore__ void prefill_310p_gated_norm(
    GM_ADDR x, GM_ADDR z, GM_ADDR weight, GM_ADDR y, GM_ADDR stages, uint32_t rows, uint32_t heads,
    uint32_t gateStride, float eps, uint32_t mode)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GatedNorm{}.Run(x, z, weight, y, stages, rows, heads, gateStride, eps, mode);
}
