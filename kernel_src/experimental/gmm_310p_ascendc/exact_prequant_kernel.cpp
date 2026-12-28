// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "exact_prequant_layout.h"

using namespace AscendC;
using namespace gmm1_exact;

namespace {
template <HardEvent Event>
__aicore__ inline void Sync(TPipe& pipe)
{
    const auto id = static_cast<int32_t>(pipe.FetchEventID(Event));
    SetFlag<Event>(id);
    WaitFlag<Event>(id);
}
} // namespace

extern "C" __global__ __aicore__ void replayssm_310p_gmm1_exact_prequant(
    GM_ADDR x, GM_ADDR q, GM_ADDR tokenScale)
{
    GlobalTensor<half> xGm;
    GlobalTensor<int8_t> qGm;
    GlobalTensor<float> scaleGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), kRows * kWidth);
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(q), kRows * kWidth);
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokenScale), kRows);

    TPipe pipe;
    TBuf<TPosition::VECCALC> halvesBuf, fp32Buf, qBuf, reductionBuf, scaleBuf;
    pipe.InitBuffer(halvesBuf, 2 * kTileElements * sizeof(half));
    pipe.InitBuffer(fp32Buf, kTileElements * sizeof(float));
    pipe.InitBuffer(qBuf, kTileElements * sizeof(int8_t));
    pipe.InitBuffer(reductionBuf, (kReducedElements + kMaxElements) * sizeof(half));
    pipe.InitBuffer(scaleBuf, kTileRows * sizeof(float));
    auto raw = halvesBuf.Get<half>();
    auto abs = raw[kTileElements];
    auto fp32 = fp32Buf.Get<float>();
    auto values = qBuf.Get<int8_t>();
    auto folded = reductionBuf.Get<half>();
    auto maxima = folded[kReducedElements];
    auto scales = scaleBuf.Get<float>();

    const uint32_t block = GetBlockIdx();
    const uint32_t blocks = GetBlockNum();
    const uint32_t first = kTileCount * block / blocks;
    const uint32_t last = kTileCount * (block + 1) / blocks;
    for (uint32_t tile = first; tile < last; ++tile) {
        const uint32_t row = tile * kTileRows;
        const uint32_t start = row * kWidth;
        DataCopy(raw, xGm[start], kTileElements);
        Sync<HardEvent::MTE2_V>(pipe);

        Abs<half>(abs, raw, kTileElements);
        PipeBarrier<PIPE_V>();
        // Each repeat folds eight 32-byte blocks. All 128 maxima from
        // one input row remain contiguous for the second reduction.
        BlockReduceMax<half>(folded, abs, kTileElements / kHalfVector, kHalfVector, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        WholeReduceMax<half>(maxima, folded, kFoldedWidth, kTileRows, 1, 1, 8,
                             ReduceOrder::ORDER_VALUE_INDEX);
        Sync<HardEvent::V_S>(pipe);

        Cast<float, half>(fp32, raw, RoundMode::CAST_NONE, kTileElements);
        PipeBarrier<PIPE_V>();
        for (uint32_t i = 0; i < kTileRows; ++i) {
            const float pts = static_cast<float>(maxima.GetValue(i * 2)) * (1.0f / 127.0f);
            scales.SetValue(i, pts);
            const float inverse = pts > 1e-7f ? 1.0f / pts : 0.0f;
            auto fp32Row = fp32[i * kWidth];
            Muls(fp32Row, fp32Row, inverse, kWidth);
        }
        Sync<HardEvent::S_MTE3>(pipe);
        DataCopy(scaleGm[row], scales, kTileRows);
        PipeBarrier<PIPE_V>();

        // After quantization the released FP16 input and abs storage form
        // one INT32 tile. Follow native Phase X's M200 conversion sequence.
        auto roundedInt = raw.ReinterpretCast<int32_t>();
        Cast<int32_t, float>(roundedInt, fp32, RoundMode::CAST_RINT, kTileElements);
        SetDeqScale(static_cast<half>(1.0f));
        PipeBarrier<PIPE_V>();
        auto roundedHalf = fp32.ReinterpretCast<half>();
        Cast<half, int32_t>(roundedHalf, roundedInt, RoundMode::CAST_ROUND, kTileElements);
        PipeBarrier<PIPE_V>();
        Cast<int8_t, half>(values, roundedHalf, RoundMode::CAST_TRUNC, kTileElements);
        Sync<HardEvent::V_MTE3>(pipe);
        DataCopy(qGm[start], values, kTileElements);
        // Both writes finish before the next MTE2 -> V -> S chain reuses
        // the quant and scale buffers.
        Sync<HardEvent::MTE3_MTE2>(pipe);
    }
}
