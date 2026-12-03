// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace AscendC {
template <bool P, bool S, bool U, bool Z, bool M, bool X>
__aicore__ inline void QuantGroupedMatmulDequant<P, S, U, Z, M, X>::ScaleEpilogue(
    LocalTensor<half> output, LocalTensor<half> input, uint32_t rows, uint32_t columns)
{
    const uint32_t strip = tiling_->prequant ? 8u : GMM2_EPI_ROWS;
    auto scratch = dequantScratchLT_.template ReinterpretCast<float>();
    auto scales = scratch[strip * Nb_];
    for (uint32_t start = 0; start < rows; start += strip) {
        const uint32_t take = rows - start < strip ? rows - start : strip;
        const uint32_t count = take * columns;
        Gather(scales, pertokenLT_[start], epiIndices_, 0, count);
        Cast<float, half>(scratch, input[start * columns], RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Mul(scratch, scratch, scales, count);
        PipeBarrier<PIPE_V>();
        Cast<half, float>(output[start * columns], scratch, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
    }
}

template <bool P, bool S, bool U, bool Z, bool M, bool X>
__aicore__ inline void QuantGroupedMatmulDequant<P, S, U, Z, M, X>::QuantizeGMM2ReusingRow(
    uint64_t start, uint32_t rows)
{
    // GMM2 has one unpadded 256-element K chunk. Keep the raw row in UB
    // between amax and quantization, then use the native whole-tile scatter.
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
    for (uint32_t row = 0; row < rows; ++row) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(xRawPingLT_, xGm_[(start + row) * K_], K_);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Abs<half>(absLT_, xRawPingLT_, K_);
        Duplicate<half>(maxLT_, static_cast<half>(0), 16);
        PipeBarrier<PIPE_V>();
        ReduceMax<half>(maxLT_, absLT_, reduceWorkLT_, K_, false);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const float pts = static_cast<float>(maxLT_.GetValue(0)) * FLOAT_RECIP_127;
        pertokenLT_.SetValue(row, pts);
        const float scale = (pts > DQ_MAX_EPS) ? (1.0f / pts) : 0.0f;
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        Cast<float, half>(xCastFloatLT_, xRawPingLT_, RoundMode::CAST_NONE, K_);
        PipeBarrier<PIPE_V>();
        Muls<float>(xScaledLT_, xCastFloatLT_, scale, K_);
        PipeBarrier<PIPE_V>();
        Cast<int32_t, float>(xInt32LT_, xScaledLT_, RoundMode::CAST_RINT, K_);
        SetDeqScale(static_cast<half>(1.0f));
        PipeBarrier<PIPE_V>();
        Cast<half, int32_t>(xHalfLT_, xInt32LT_, RoundMode::CAST_ROUND, K_);
        PipeBarrier<PIPE_V>();
        Cast<int8_t, half>(int8ScratchLT_[row * K_], xHalfLT_, RoundMode::CAST_TRUNC, K_);
        PipeBarrier<PIPE_V>();
    }

    const uint32_t padded = (rows + 15) / 16 * 16;
    for (uint32_t row = rows; row < padded; ++row) {
        auto tail = int8ScratchLT_[row * K_].template ReinterpretCast<half>();
        Duplicate<half>(tail, static_cast<half>(0), K_ / 2);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ScatterZZToL1(xL1_, int8ScratchLT_, padded, 0, K_, K_ * 16, padded);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

template <bool P, bool S, bool U, bool Z, bool M, bool X>
__aicore__ inline void QuantGroupedMatmulDequant<P, S, U, Z, M, X>::LoadPrequantX(
    uint32_t start, uint32_t rows)
{
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);

    GlobalTensor<int8_t> input;
    GlobalTensor<float> tokenScale;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(prequantX_));
    tokenScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(prequantScale_));
    // Read the enclosing 32B blocks of the dense scale vector. Total
    // expanded rows are divisible by 8, so the final block is backed by GM.
    const uint32_t alignedStart = start & ~7u;
    const uint32_t scaleCount = ((start + rows + 7) & ~7u) - alignedStart;
    auto scales = xRawPingLT_.template ReinterpretCast<float>();
    DataCopy(int8ScratchLT_, input[start * K_], rows * K_);
    DataCopy(scales, tokenScale[alignedStart], scaleCount);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t row = 0; row < rows; ++row) {
        pertokenLT_.SetValue(row, scales.GetValue(start - alignedStart + row));
    }
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    const uint32_t padded = (rows + 15) / 16 * 16;
    if (rows != padded) {
        auto tail = int8ScratchLT_[rows * K_].template ReinterpretCast<half>();
        Duplicate<half>(tail, static_cast<half>(0), (padded - rows) * K_ / 2);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ScatterZZToL1(xL1_, int8ScratchLT_, padded, 0, K_, K_ * 16, padded);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}
}
