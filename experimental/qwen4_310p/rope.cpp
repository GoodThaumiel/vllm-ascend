// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

// Each task owns one request. The last 64 features pass through unchanged.
extern "C" __global__ __aicore__ void q4_310p_index_rope(
    GM_ADDR input, GM_ADDR cache, GM_ADDR result, uint32_t rows, uint32_t heads)
{
    GlobalTensor<half> x, cs, y;
    uint32_t width = heads * 128;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(input), rows * width);
    cs.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cache), rows * 64);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(result), rows * width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, (512 + 64 + 128) * sizeof(half));
    auto data = scratch.Get<half>();
    auto cosv = data[512];
    auto sinv = cosv[32];
    auto p = data[576];
    for (uint32_t i = GetBlockIdx(); i < rows; i += GetBlockNum()) {
        DataCopy(data, x[i * width], width);
        DataCopy(cosv, cs[i * 64], 64);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        for (uint32_t j = 0; j < heads; ++j) {
            auto left = data[j * 128];
            auto right = left[32];
            Mul(p, left, cosv, 32);
            Mul(p[32], right, sinv, 32);
            Mul(p[64], right, cosv, 32);
            Mul(p[96], left, sinv, 32);
            PipeBarrier<PIPE_V>();
            Sub(left, p, p[32], 32);
            Add(right, p[64], p[96], 32);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(y[i * width], data, width);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
