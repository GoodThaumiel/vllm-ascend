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

// Build the additive mask in its final [width/16, padded_rows, 16]
// layout. Each core owns complete query rows. The metadata pair is
// (visible length, selection row), with -1 for ordinary causal rows.
extern "C" __global__ __aicore__ void q4_310p_sparse_mask(
    GM_ADDR groups, GM_ADDR layout, GM_ADDR mask, uint32_t rows, uint32_t width, uint32_t selected)
{
    constexpr uint32_t TILE = 8;
    constexpr uint32_t MAX_WIDTH = 8192;
    GlobalTensor<int32_t> ids, meta;
    GlobalTensor<half> out;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(groups), selected * 512);
    meta.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(layout), rows * 2);
    out.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(mask), rows * width);
    TPipe pipe;
    TBuf<TPosition::VECCALC> maskBuf, groupsBuf, metaBuf;
    pipe.InitBuffer(maskBuf, TILE * MAX_WIDTH * sizeof(half));
    pipe.InitBuffer(groupsBuf, TILE * 512 * sizeof(int32_t));
    pipe.InitBuffer(metaBuf, TILE * 2 * sizeof(int32_t));
    auto m = maskBuf.Get<half>();
    auto words = m.ReinterpretCast<int32_t>();
    auto g = groupsBuf.Get<int32_t>();
    auto info = metaBuf.Get<int32_t>();
    const DataCopyParams stripes{static_cast<uint16_t>(width / 16), 1, 0, static_cast<uint16_t>(rows - 1)};
    for (uint32_t r = GetBlockIdx() * TILE; r < rows; r += GetBlockNum() * TILE) {
        DataCopy(info, meta[r * 2], TILE * 2);
        Duplicate(m, static_cast<half>(-10000.0f), TILE * width);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        for (uint32_t j = 0; j < TILE; ++j) {
            const uint32_t id = info.GetValue(j * 2 + 1);
            if (id < selected) {
                DataCopy(g[j * 512], ids[id * 512], 512);
            } else {
                const uint32_t len = info.GetValue(j * 2);
                // A zero length marks an unused padded row.
                Duplicate(m[j * width], static_cast<half>(0), len && len < width ? len : width);
            }
        }
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t j = 0; j < TILE; ++j) {
            if (static_cast<uint32_t>(info.GetValue(j * 2 + 1)) >= selected) {
                continue;
            }
            const uint32_t len = info.GetValue(j * 2);
            const uint32_t valid = len < width ? len : width;
            for (uint32_t k = 0; k < 512; ++k) {
                const uint32_t id = g.GetValue(j * 512 + k);
                if (id < valid / 4) {
                    const uint32_t offset = j * (width / 2) + id * 2;
                    words.SetValue(offset, 0);
                    words.SetValue(offset + 1, 0);
                }
            }
            for (uint32_t p = valid - valid % 4; p < valid; ++p) {
                m.SetValue(j * width + p, static_cast<half>(0));
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        for (uint32_t j = 0; j < TILE; ++j) {
            DataCopy(out[(r + j) * 16], m[j * width], stripes);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
}
