// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

// Input is [history(-9..-1), normalized values(0..T-1)]. The four causal
// taps are contiguous stripes of rows t, t+3, t+6 and t+9. No padded reads.
extern "C" __global__ __aicore__ void q4_310p_ple_conv(
    GM_ADDR x, GM_ADDR weight, GM_ADDR out, uint32_t rows, uint32_t step)
{
    constexpr uint32_t D = 8192;
    constexpr uint32_t W = 1024;
    GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), ((rows - 1) * step + 10) * D);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), 4 * D);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out), rows * D);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ioBuf, xBuf, wBuf;
    pipe.InitBuffer(ioBuf, 4 * W * sizeof(half));
    pipe.InitBuffer(xBuf, 4 * W * sizeof(float));
    pipe.InitBuffer(wBuf, 4 * W * sizeof(float));
    auto io = ioBuf.Get<half>();
    auto value = xBuf.Get<float>();
    auto taps = wBuf.Get<float>();
    const DataCopyParams wCopy{4, W / 16, (D - W) / 16, 0};
    const DataCopyParams xCopy{4, W / 16, (3 * D - W) / 16, 0};
    uint32_t stripe = GetBlockIdx() * W;
    DataCopy(io, wGm[stripe], wCopy);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(taps, io, RoundMode::CAST_NONE, 4 * W);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    for (uint32_t t = 0; t < rows; ++t) {
        const uint32_t offset = t * D + stripe;
        DataCopy(io, xGm[t * step * D + stripe], xCopy);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(value, io, RoundMode::CAST_NONE, 4 * W);
        PipeBarrier<PIPE_V>();
        Mul(value, value, taps, 4 * W);
        PipeBarrier<PIPE_V>();
        Add(value, value, value[2 * W], 2 * W);
        PipeBarrier<PIPE_V>();
        Add(value, value, value[W], W);
        PipeBarrier<PIPE_V>();
        Muls(value[W], value, -1.0f, W);
        PipeBarrier<PIPE_V>();
        Exp(value[W], value[W], W);
        PipeBarrier<PIPE_V>();
        Adds(value[W], value[W], 1.0f, W);
        PipeBarrier<PIPE_V>();
        Div(value, value, value[W], W);
        PipeBarrier<PIPE_V>();
        Cast(io, value, RoundMode::CAST_NONE, W);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[offset], io, W);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
