// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

// A 64-token page consists of 16 independent NZ stripes [64,16].
// Each task copies 16 selected quartets to one output page. The final
// incomplete quartet is clipped by PA context_lens, not by a mask.
extern "C" __global__ __aicore__ void q4_310p_pack_pages(
    GM_ADDR k, GM_ADDR v, GM_ADDR indices, GM_ADDR outK, GM_ADDR outV,
    uint32_t pages, uint32_t sourcePages)
{
    constexpr uint32_t PAGE = 64 * 256;
    GlobalTensor<half> key, value, compactKey, compactValue;
    GlobalTensor<int32_t> src;
    key.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k), sourcePages * PAGE);
    value.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v), sourcePages * PAGE);
    compactKey.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outK), pages * PAGE);
    compactValue.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outV), pages * PAGE);
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices), pages * 16);
    TPipe pipe;
    TBuf<TPosition::VECCALC> io, meta;
    pipe.InitBuffer(io, 2 * PAGE * sizeof(half));
    pipe.InitBuffer(meta, 16 * sizeof(int32_t));
    auto data = io.Get<half>();
    auto ids = meta.Get<int32_t>();
    const DataCopyParams stripes{16, 4, 60, 60};
    for (uint32_t i = GetBlockIdx(); i < pages; i += GetBlockNum()) {
        DataCopy(ids, src[i * 16], 16);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (uint32_t j = 0; j < 16; ++j) {
            uint32_t id = static_cast<uint32_t>(ids.GetValue(j));
            if (id >= sourcePages * 16) {
                id = 0;
            }
            uint32_t offset = (id / 16) * PAGE + (id % 16) * 64;
            DataCopy(data[j * 64], key[offset], stripes);
            DataCopy(data[PAGE + j * 64], value[offset], stripes);
        }
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(compactKey[i * PAGE], data, PAGE);
        DataCopy(compactValue[i * PAGE], data[PAGE], PAGE);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
