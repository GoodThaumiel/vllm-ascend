// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace AscendC {
template <bool P, bool S, bool U, bool Z, bool M, bool X>
__aicore__ inline void QuantGroupedMatmulDequant<P, S, U, Z, M, X>::QuantizeGMM2Block(
    uint64_t start, uint32_t rows)
{
    // The GMM2 entry point fixes K=256, Nb=256 and Mb=128.
    constexpr uint32_t cols = 256;
    constexpr uint32_t strip = GMM2_QUANT_ROWS;
    constexpr uint32_t elems = strip * cols;
    constexpr uint32_t fp16Mask = 128;
    constexpr uint32_t fp32Mask = 64;
    constexpr uint32_t blockBytes = 32;
    constexpr uint32_t scalesPerBlock = blockBytes / sizeof(float);
    constexpr uint32_t pairCount = elems / fp16Mask;
    constexpr uint32_t scratchBytes = elems * (2 * sizeof(half) + sizeof(float)) +
                                      pairCount * 2 * sizeof(half) + (strip + strip * scalesPerBlock) * sizeof(float);
    static_assert(scratchBytes % blockBytes == 0);
    static_assert(strip % scalesPerBlock == 0 && 2 * strip <= 255);
    // Quant scratch lives below the epilogue indices and Brcb reservation.
    auto arena = ubArena_.template Get<uint8_t>();
    auto work = arena[UB_BYTES - GMM2_BRCB_RESERVED - GMM2_EPI_ROWS * Nb_ * sizeof(uint32_t) - scratchBytes];
    auto raw = work.template ReinterpretCast<half>();
    auto abs = raw[elems];
    auto fp = abs[elems].template ReinterpretCast<float>();
    auto maxima = fp[elems].template ReinterpretCast<half>();
    auto reciprocal = maxima[pairCount * 2].template ReinterpretCast<float>();
    auto scaleBroadcast = reciprocal[strip];
    constexpr uint8_t rowStride = cols * sizeof(float) / blockBytes;
    const BinaryRepeatParams scaleParams{1, 1, 0, rowStride, rowStride, 1};

    WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
    WaitFlag<HardEvent::MTE1_MTE3>(EVENT_ID0);
    for (uint32_t first = 0; first < rows; first += strip) {
        const uint32_t take = rows - first < strip ? rows - first : strip;
        const uint32_t count = take * cols;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(raw, xGm_[(start + first) * cols], count);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Abs<half>(abs, raw, count);
        PipeBarrier<PIPE_V>();
        // M200 emits one [max, index] pair per 128 FP16 values.
        WholeReduceMax<half>(maxima, abs, fp16Mask, 2 * take, 1, 1, 8, ReduceOrder::ORDER_VALUE_INDEX);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t row = 0; row < take; ++row) {
            const float a = static_cast<float>(maxima.GetValue(4 * row));
            const float b = static_cast<float>(maxima.GetValue(4 * row + 2));
            float maxValue = a > 0.0f ? a : 0.0f;
            maxValue = b > maxValue ? b : maxValue;
            const float pts = maxValue * FLOAT_RECIP_127;
            pertokenLT_.SetValue(first + row, pts);
            reciprocal.SetValue(row, pts > DQ_MAX_EPS ? (1.0f / pts) : 0.0f);
        }
        for (uint32_t row = take; row < strip; ++row) {
            reciprocal.SetValue(row, 0.0f);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);

        Brcb(scaleBroadcast, reciprocal, strip / scalesPerBlock, {1, static_cast<uint16_t>(scalesPerBlock)});
        Cast<float, half>(fp, raw, RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        for (uint32_t col = 0; col < cols; col += fp32Mask) {
            Mul(fp[col], fp[col], scaleBroadcast, fp32Mask, static_cast<uint8_t>(take), scaleParams);
        }
        PipeBarrier<PIPE_V>();
        // The two half buffers together hold the I32 intermediate. Once
        // FP32→I32 finishes, use the released FP32 slot for rounded halves.
        auto quantized32 = raw.template ReinterpretCast<int32_t>();
        Cast<int32_t, float>(quantized32, fp, RoundMode::CAST_RINT, count);
        SetDeqScale(static_cast<half>(1.0f));
        PipeBarrier<PIPE_V>();
        auto rounded = fp.template ReinterpretCast<half>();
        Cast<half, int32_t>(rounded, quantized32, RoundMode::CAST_ROUND, count);
        PipeBarrier<PIPE_V>();
        Cast<int8_t, half>(int8ScratchLT_[first * cols], rounded, RoundMode::CAST_TRUNC, count);
        PipeBarrier<PIPE_V>();
    }

    const uint32_t padded = (rows + 15) / 16 * 16;
    auto int8AsHalf = int8ScratchLT_.template ReinterpretCast<half>();
    for (uint32_t row = rows; row < padded; ++row) {
        Duplicate<half>(int8AsHalf[row * (cols / 2)], static_cast<half>(0), cols / 2);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ScatterZZToL1(xL1_, int8ScratchLT_, padded, 0, cols, cols * 16, padded);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}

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
__aicore__ inline void QuantGroupedMatmulDequant<P, S, U, Z, M, X>::ScaleEpilogueNZ(
    LocalTensor<half> output, LocalTensor<half> work, uint32_t rows, uint32_t alignedRows, uint32_t columns,
    bool firstColumnBatch)
{
    // VDEQ16 produces [column block, padded row, 16] in UB. Keep that
    // layout through the FP32 scale multiply, then cast directly into ND.
    // The opposite output buffer spans 64 KiB (128 rows × 256 FP16).
    // Its previous MTE3 read was drained at the start of ProcessColBatch.
    constexpr uint32_t groupsPerPanel = GMM2_EPI_PANEL_GROUPS;
    constexpr uint32_t f32BlocksPerRow = N_FRACTAL * sizeof(float) / 32;
    constexpr uint32_t maxRows = 128;
    constexpr uint32_t nTile = 256;
    static_assert((groupsPerPanel + 1) * maxRows * N_FRACTAL * sizeof(float) <=
                  maxRows * nTile * sizeof(half));
    static_assert(!GMM2_REUSE_EPI_SCALE ||
                  2 * maxRows * N_FRACTAL * sizeof(float) <= GMM2_EPI_ROWS * nTile * sizeof(uint32_t));
    const uint32_t active = rows * N_FRACTAL;
    const uint32_t groupStride = alignedRows * N_FRACTAL;
    const uint32_t nGroups = columns / N_FRACTAL;
    auto fp32 = work.template ReinterpretCast<float>();
    // The fused indices occupy the first half of their 16 KiB allocation.
    // The unused half can retain replicated scales for all column batches
    // of this M tile on this core. The first batch always refreshes it.
    auto scales = GMM2_REUSE_EPI_SCALE
        ? epiIndices_[Mb_ * N_FRACTAL].template ReinterpretCast<float>()
        : fp32[groupsPerPanel * groupStride];
    if (!GMM2_REUSE_EPI_SCALE || firstColumnBatch) {
        Gather(scales, pertokenLT_, epiIndices_, 0, active);
    }

    const UnaryRepeatParams scatterParams{1, 1, static_cast<uint8_t>(nGroups), f32BlocksPerRow};
    for (uint32_t first = 0; first < nGroups; first += groupsPerPanel) {
        const uint32_t remaining = nGroups - first;
        const uint32_t groups = remaining < groupsPerPanel ? remaining : groupsPerPanel;
        Cast<float, half>(fp32, dequantScratchLT_[first * groupStride],
                          RoundMode::CAST_NONE, groups * groupStride);
        PipeBarrier<PIPE_V>();
        for (uint32_t group = 0; group < groups; ++group) {
            auto values = fp32[group * groupStride];
            Mul(values, values, scales, active);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t group = 0; group < groups; ++group) {
            Cast<half, float>(output[(first + group) * N_FRACTAL], fp32[group * groupStride],
                              RoundMode::CAST_NONE, static_cast<uint64_t>(N_FRACTAL),
                              static_cast<uint8_t>(rows), scatterParams);
        }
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
#ifdef GMM1_INDEXED_PROBE
    if (tiling_->uniqueRows != 0) {
        GlobalTensor<int32_t> indicesGm;
        indicesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indexedRows_), tiling_->M);
        auto indices = xRawPongLT_.template ReinterpretCast<int32_t>();
        DataCopy(indices, indicesGm[alignedStart], scaleCount);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t row = 0; row < rows; ++row) {
            const auto index = static_cast<uint32_t>(indices.GetValue(start - alignedStart + row));
            const uint32_t source = index < tiling_->uniqueRows ? index : 0;
            DataCopy(int8ScratchLT_[row * K_], input[source * K_], K_);
        }
    } else
#endif
    {
        DataCopy(int8ScratchLT_, input[start * K_], rows * K_);
    }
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
