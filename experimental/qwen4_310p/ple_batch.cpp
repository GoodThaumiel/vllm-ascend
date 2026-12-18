// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

namespace {
template <HardEvent E> __aicore__ inline void Sync()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}
constexpr uint32_t D = 8192, W = 1024, T = 9;
}

// One core owns a channel stripe for every request. Read the previous nine
// rows directly, then advance nine rows at a time. A partial last tile still
// contains a full history window. No concatenated GM staging or scratch slots.
extern "C" __global__ __aicore__ void q4_310p_ple_batch(
    GM_ADDR input, GM_ADDR residual, GM_ADDR weights, GM_ADDR cache, GM_ADDR meta, GM_ADDR output,
    uint32_t rows, uint32_t capacity, uint32_t requests)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> inBuf, addBuf, valueBuf, tapBuf, metaBuf;
    pipe.InitBuffer(inBuf, 2 * T * W * sizeof(half));
    pipe.InitBuffer(addBuf, T * W * sizeof(half));
    pipe.InitBuffer(valueBuf, 4 * T * W * sizeof(float));
    pipe.InitBuffer(tapBuf, 4 * W * sizeof(float));
    pipe.InitBuffer(metaBuf, 64 * 8 * sizeof(int32_t));
    GlobalTensor<half> x, gated, w, history, y;
    GlobalTensor<int32_t> table;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(input), rows * D);
    gated.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residual), rows * D);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weights), 4 * D);
    history.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cache), capacity * T * D);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), rows * D);
    table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(meta), requests * 8);
    auto io = inBuf.Get<half>();
    auto skip = addBuf.Get<half>();
    auto taps = tapBuf.Get<float>();
    auto vals = valueBuf.Get<float>();
    auto ids = metaBuf.Get<int32_t>();
    const uint32_t stripe = GetBlockIdx() * W;
    DataCopy(ids, table, requests * 8);
    DataCopy(io, w[stripe], DataCopyParams{4, W/16, (D-W)/16, 0});
    Sync<HardEvent::MTE2_V>();
    Cast(taps, io, RoundMode::CAST_NONE, 4 * W);
    Sync<HardEvent::V_MTE2>();
    Sync<HardEvent::MTE2_S>();
    const DataCopyParams histIn{T, W/16, (D-W)/16, 0};
    const DataCopyParams histOut{T, W/16, 0, (D-W)/16};
    for (uint32_t r = 0; r < requests; ++r) {
        const uint32_t start = ids.GetValue(r * 8);
        const uint32_t end = ids.GetValue(r * 8 + 1);
        const uint32_t slot = ids.GetValue(r * 8 + 2);
        if (slot >= capacity || start >= end || end > rows) continue;
        const uint32_t base = slot * T * D + stripe;
        if (ids.GetValue(r * 8 + 3)) {
            DataCopy(io, history[base], histIn);
        } else {
            Duplicate(io, static_cast<half>(0), T * W);
            Sync<HardEvent::V_MTE2>();
        }
        for (uint32_t row = start; row < end; row += T) {
            const uint16_t count = end - row < T ? end - row : T;
            const uint32_t n = count * W;
            const uint32_t offset = row * D + stripe;
            const DataCopyParams read{count, W/16, (D-W)/16, 0};
            if (row > start) DataCopy(io, x[offset - T * D], histIn);
            DataCopy(io[T*W], x[offset], read);
            DataCopy(skip, gated[offset], read);
            Sync<HardEvent::MTE2_V>();
            // Same FP32 tap order and sigmoid as ple_conv. Commit only on
            // the last tile, before the window buffer becomes the output.
            for (uint32_t j = 0; j < 4; ++j)
                Cast(vals[j*n], io[j*3*W], RoundMode::CAST_NONE, n);
            if (row + count == end) {
                Sync<HardEvent::MTE2_MTE3>();
                DataCopy(history[base], io[n], histOut);
                Sync<HardEvent::MTE3_V>();
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t j = 0; j < 4; ++j)
                for (uint32_t i = 0; i < count; ++i)
                    Mul(vals[j*n+i*W], vals[j*n+i*W], taps[j*W], W);
            PipeBarrier<PIPE_V>();
            Add(vals, vals, vals[2*n], n);
            Add(vals[n], vals[n], vals[3*n], n);
            PipeBarrier<PIPE_V>();
            Add(vals, vals, vals[n], n);
            PipeBarrier<PIPE_V>();
            Muls(vals[n], vals, -1.0f, n);
            PipeBarrier<PIPE_V>();
            Exp(vals[n], vals[n], n);
            PipeBarrier<PIPE_V>();
            Adds(vals[n], vals[n], 1.0f, n);
            PipeBarrier<PIPE_V>();
            Div(vals, vals, vals[n], n);
            PipeBarrier<PIPE_V>();
            Cast(io, vals, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Add(io, io, skip, n);
            Sync<HardEvent::V_MTE3>();
            DataCopy(y[offset], io, DataCopyParams{count, W/16, 0, (D-W)/16});
            Sync<HardEvent::MTE3_MTE2>();
            Sync<HardEvent::MTE3_V>();
        }
    }
}
