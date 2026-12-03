// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr uint32_t kChannels = 256;
#ifdef REPLAYSSM_CONV_TILE_ROWS
constexpr uint32_t kRows = REPLAYSSM_CONV_TILE_ROWS;
#else
// CANN's host launch-wrapper compilation omits device compile definitions.
constexpr uint32_t kRows = 32;
#endif
constexpr uint32_t kHistory = 3;
constexpr uint32_t kHalfBlock = 16;
constexpr uint32_t kFloatBlock = 8;
constexpr uint64_t kVecWidth = 64;
constexpr uint32_t kInputTileElements = (kRows + kHistory) * kChannels;
#ifdef REPLAYSSM_CONV_PREFETCH
constexpr bool kPrefetch = true;
#else
constexpr bool kPrefetch = false;
#endif

template <bool Indexed, bool SplitOutput = false>
class ConvPrefill {
public:
    __aicore__ void Init(GM_ADDR x, GM_ADDR w, GM_ADDR state, GM_ADDR offsets, GM_ADDR slots,
                         GM_ADDR hasState, GM_ADDR y, uint32_t channels, uint32_t inputStride,
                         uint32_t batch, uint32_t stateLen, uint32_t tokens, uint32_t numSlots,
                         GM_ADDR sourceRows = nullptr, uint32_t inputTokens = 0)
    {
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
        w_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(w));
        state_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state));
        offsets_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(offsets));
        slots_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots));
        hasState_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(hasState));
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
        channels_ = channels;
        inputStride_ = inputStride;
        batch_ = batch;
        stateLen_ = stateLen;
        tokens_ = tokens;
        numSlots_ = numSlots;
        if constexpr (Indexed) {
            sourceRows_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(sourceRows), tokens);
            inputTokens_ = inputTokens;
        }
        pipe_.InitBuffer(xHalf_, (kPrefetch ? 2 : 1) * kInputTileElements * sizeof(half));
        pipe_.InitBuffer(weights_, (kHistory + 1) * kChannels * sizeof(float));
        pipe_.InitBuffer(xFloat_, (kRows + kHistory) * kChannels * sizeof(float));
        pipe_.InitBuffer(acc_, kRows * kChannels * sizeof(float));
        pipe_.InitBuffer(output_, kRows * kChannels * sizeof(half));
    }

    __aicore__ void Process()
    {
        const uint32_t channelTiles = channels_ / kChannels;
        for (uint32_t task = GetBlockIdx(); task < batch_ * channelTiles; task += GetBlockNum()) {
            const uint32_t seq = task / channelTiles;
            const uint32_t c0 = (task % channelTiles) * kChannels;
            const int32_t start = offsets_.GetValue(seq);
            const int32_t end = offsets_.GetValue(seq + 1);
            const int32_t slot = slots_.GetValue(seq);
            if (start < 0 || end <= start || static_cast<uint32_t>(end) > tokens_ ||
                slot < 0 || static_cast<uint32_t>(slot) >= numSlots_) {
                continue;
            }
            uint32_t inputStart = static_cast<uint32_t>(start);
            if constexpr (Indexed) {
                // The stable MRv1 partition preserves contiguous rows within
                // each request. Only the request's starting row is needed.
                const int64_t sourceStart = sourceRows_.GetValue(start);
                const int64_t length = end - start;
                if (sourceStart < 0 || sourceStart > static_cast<int64_t>(inputTokens_) - length ||
                    sourceRows_.GetValue(end - 1) != sourceStart + length - 1) {
                    continue;
                }
                inputStart = static_cast<uint32_t>(sourceStart);
            }
            const uint64_t cacheBase = static_cast<uint64_t>(slot) * stateLen_ * channels_ + c0;
            const bool warm = hasState_.GetValue(seq) != 0;
            auto xHalf = xHalf_.Get<half>();
            auto localW = weights_.Get<float>();
            const uint16_t gap = (channels_ - kChannels) / kHalfBlock;
            uint32_t outPitch = channels_;
            uint32_t outBase = c0;
            if constexpr (SplitOutput) {
                constexpr uint32_t kQkWidth = 1024;
                // Each channel tile belongs wholly to Q, K, or V.
                const uint32_t section = c0 < 2 * kQkWidth ? c0 / kQkWidth * kQkWidth : 2 * kQkWidth;
                outPitch = section < 2 * kQkWidth ? kQkWidth : 2 * kQkWidth;
                outBase = section * tokens_ + c0 - section;
            }
            const uint16_t outGap = (outPitch - kChannels) / kHalfBlock;
            const uint16_t inputGap = (inputStride_ - kChannels) / kHalfBlock;
            DataCopy(xHalf, w_[c0], DataCopyParams{4, kChannels / kHalfBlock, gap, 0});
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            Cast(localW, xHalf, RoundMode::CAST_NONE, (kHistory + 1) * kChannels);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);

            const auto seqStart = static_cast<uint32_t>(start);
            const auto seqEnd = static_cast<uint32_t>(end);
            uint32_t inputOffset = 0;
            for (uint32_t row = seqStart; row < seqEnd; row += kRows) {
                const uint32_t rows = seqEnd - row < kRows ? seqEnd - row : kRows;
                const uint32_t srcRow = inputStart + (row - seqStart);
                auto input = xHalf[inputOffset];
                // Only the first tile draws its halo from the previous checkpoint.
                if (row == seqStart) {
                    if (warm) {
                        DataCopy(input, state_[cacheBase], DataCopyParams{kHistory, kChannels / kHalfBlock, gap, 0});
                    } else {
                        Duplicate(input, static_cast<half>(0), kHistory * kChannels);
                    }
                    DataCopy(input[kHistory * kChannels], x_[srcRow * inputStride_ + c0],
                             DataCopyParams{static_cast<uint16_t>(rows), kChannels / kHalfBlock, inputGap, 0});
                } else if constexpr (!kPrefetch) {
                    LoadWithHalo(input, srcRow, rows, c0, inputGap);
                }
                if (!kPrefetch || row == seqStart) {
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                }
                if constexpr (kPrefetch) {
                    inputOffset = kInputTileElements - inputOffset;
                    const uint32_t remaining = seqEnd - row - rows;
                    if (remaining > 0) {
                        // Current V work uses the other half of xHalf_. The
                        // tile-end PIPE_ALL makes this prefetch visible next time.
                        LoadWithHalo(xHalf[inputOffset], srcRow + rows, remaining < kRows ? remaining : kRows, c0, inputGap);
                    }
                }
                auto xFloat = xFloat_.Get<float>();
                auto acc = acc_.Get<float>();
                Cast(xFloat, input, RoundMode::CAST_NONE, (rows + kHistory) * kChannels);
                Duplicate(acc, 0.0f, rows * kChannels);
                PipeBarrier<PIPE_V>();
                // Advance activation and destination by one full channel tile per repeat.
                // Replay the same 64 weight channels for every token row.
                const BinaryRepeatParams strides{1, 1, 1, kChannels / kFloatBlock, kChannels / kFloatBlock, 0};
                for (uint32_t tap = 0; tap <= kHistory; ++tap) {
                    for (uint32_t channel = 0; channel < kChannels; channel += kVecWidth) {
                        MulAddDst(acc[channel], xFloat[tap * kChannels + channel], localW[tap * kChannels + channel],
                                  kVecWidth, static_cast<uint8_t>(rows), strides);
                    }
                    PipeBarrier<PIPE_V>();
                }
                Silu(xFloat, acc, rows * kChannels);
                PipeBarrier<PIPE_V>();
                auto output = output_.Get<half>();
                Cast(output, xFloat, RoundMode::CAST_NONE, rows * kChannels);
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                DataCopy(y_[row * outPitch + outBase], output,
                         DataCopyParams{static_cast<uint16_t>(rows), kChannels / kHalfBlock, 0, outGap});
                if (row + rows == seqEnd) {
                    DataCopy(state_[cacheBase], input[rows * kChannels],
                             DataCopyParams{kHistory, kChannels / kHalfBlock, 0, gap});
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

private:
    __aicore__ inline void LoadWithHalo(LocalTensor<half> input, uint32_t row, uint32_t rows,
                                       uint32_t channel, uint16_t gap)
    {
        DataCopy(input, x_[(row - kHistory) * inputStride_ + channel],
                 DataCopyParams{static_cast<uint16_t>(rows + kHistory), kChannels / kHalfBlock, gap, 0});
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xHalf_, weights_, xFloat_, acc_, output_;
    GlobalTensor<half> x_, w_, state_, y_;
    GlobalTensor<int32_t> offsets_, slots_, hasState_;
    GlobalTensor<int64_t> sourceRows_;
    uint32_t channels_, inputStride_, batch_, stateLen_, tokens_, numSlots_, inputTokens_;
};
}

extern "C" __global__ __aicore__ void prefill_310p_conv_tile32(
    GM_ADDR x, GM_ADDR w, GM_ADDR state, GM_ADDR offsets, GM_ADDR slots, GM_ADDR hasState,
    GM_ADDR y, uint32_t channels, uint32_t inputStride, uint32_t batch, uint32_t stateLen,
    uint32_t tokens, uint32_t numSlots)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ConvPrefill<false> op;
    op.Init(x, w, state, offsets, slots, hasState, y, channels, inputStride, batch, stateLen, tokens, numSlots);
    op.Process();
}

extern "C" __global__ __aicore__ void prefill_310p_conv_indexed(
    GM_ADDR x, GM_ADDR w, GM_ADDR state, GM_ADDR offsets, GM_ADDR slots, GM_ADDR hasState,
    GM_ADDR sourceRows, GM_ADDR y, uint32_t channels, uint32_t inputStride, uint32_t batch,
    uint32_t stateLen, uint32_t tokens, uint32_t inputTokens, uint32_t numSlots)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ConvPrefill<true> op;
    op.Init(x, w, state, offsets, slots, hasState, y, channels, inputStride, batch, stateLen, tokens,
            numSlots, sourceRows, inputTokens);
    op.Process();
}

extern "C" __global__ __aicore__ void prefill_310p_conv_split_qkv(
    GM_ADDR x, GM_ADDR w, GM_ADDR state, GM_ADDR offsets, GM_ADDR slots, GM_ADDR hasState,
    GM_ADDR sourceRows, GM_ADDR y, uint32_t inputStride, uint32_t batch, uint32_t stateLen,
    uint32_t tokens, uint32_t inputTokens, uint32_t numSlots, uint32_t indexed)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (indexed != 0) {
        ConvPrefill<true, true> op;
        op.Init(x, w, state, offsets, slots, hasState, y, 4096, inputStride, batch, stateLen,
                tokens, numSlots, sourceRows, inputTokens);
        op.Process();
    } else {
        ConvPrefill<false, true> op;
        op.Init(x, w, state, offsets, slots, hasState, y, 4096, inputStride, batch, stateLen, tokens, numSlots);
        op.Process();
    }
}
