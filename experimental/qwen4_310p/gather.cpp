// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"

using namespace AscendC;

// A 64-token page consists of 16 independent NZ stripes [64,16].
// Each task copies 16 selected quartets to one output page. The final
// incomplete quartet is clipped by PA context_lens, not by a mask.
extern "C" __global__ __aicore__ void q4_310p_pack_pages(
    GM_ADDR k, GM_ADDR v, GM_ADDR indices, GM_ADDR outK, GM_ADDR outV,
    GM_ADDR blockTable, uint32_t pages, uint32_t sourcePages, uint32_t stride)
{
    constexpr uint32_t PAGE = 64 * 256;
    GlobalTensor<half> key, value, compactKey, compactValue;
    GlobalTensor<int32_t> src, table;
    key.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k), sourcePages * PAGE);
    value.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v), sourcePages * PAGE);
    compactKey.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outK), pages * PAGE);
    compactValue.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outV), pages * PAGE);
    src.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices), stride ? pages / 33 * 512 : pages * 16);
    table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(blockTable), pages / 33 * stride);
    TPipe pipe;
    TBuf<TPosition::VECCALC> io, meta;
    pipe.InitBuffer(io, 4 * PAGE * sizeof(half));
    pipe.InitBuffer(meta, (16 + 256) * sizeof(int32_t));
    auto data = io.Get<half>();
    auto ids = meta.Get<int32_t>();
    const DataCopyParams stripes{16, 4, 60, 60};
    const uint32_t first = GetBlockIdx();
    const uint32_t step = GetBlockNum();
    uint32_t slot = 0;
    for (uint32_t i = first; i < pages; i += step) {
        const uint32_t part = i % 33;
        const uint32_t row = i / 33;
        if (stride) {
            if (part < step) {
                DataCopy(ids[16], table[row * stride], stride);
            }
            if (part != 32) {
                DataCopy(ids, src[row * 512 + part * 16], 16);
            }
        } else {
            DataCopy(ids, src[i * 16], 16);
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        if (i >= first + 2 * step) {
            WaitFlag<HardEvent::MTE3_MTE2>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
        }
        for (uint32_t j = 0; j < 16; ++j) {
            uint32_t id;
            if (stride) {
                // Table begins at the row boundary and ends in copies of
                // its context length. Only valid logical pages are selected.
                const uint32_t length = ids.GetValue(16 + stride - 1);
                uint32_t logical = part == 32 ? (length % 4 ? length / 4 : 0) : ids.GetValue(j);
                if (logical / 16 >= stride - 1) {
                    logical = 0;
                }
                id = static_cast<uint32_t>(ids.GetValue(16 + logical / 16)) * 16 + logical % 16;
            } else {
                id = static_cast<uint32_t>(ids.GetValue(j));
            }
            if (id >= sourcePages * 16) {
                id = 0;
            }
            uint32_t offset = (id / 16) * PAGE + (id % 16) * 64;
            DataCopy(data[slot + j * 64], key[offset], stripes);
            DataCopy(data[slot + PAGE + j * 64], value[offset], stripes);
        }
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(compactKey[i * PAGE], data[slot], PAGE);
        DataCopy(compactValue[i * PAGE], data[slot + PAGE], PAGE);
        if (i + 2 * step < pages) {
            SetFlag<HardEvent::MTE3_MTE2>(slot == 0 ? EVENT_ID0 : EVENT_ID1);
        }
        slot = 2 * PAGE - slot;
    }
}
