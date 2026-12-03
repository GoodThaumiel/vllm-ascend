// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "route_geometry.h"

using namespace AscendC;
using namespace prefill_route;

namespace {
template <HardEvent event>
__aicore__ inline void Sync()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

__aicore__ inline uint32_t ValidExpert(uint32_t expert)
{
    return expert < EXPERTS ? expert : 0;
}
} // namespace

extern "C" __global__ __aicore__ void prefill_310p_route_histogram(
    GM_ADDR expertIds, GM_ADDR workspace, GM_ADDR status, uint32_t tokens)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t core = GetBlockIdx();
    const uint32_t begin = tokens * core / blocks;
    const uint32_t end = tokens * (core + 1) / blocks;
    GlobalTensor<int32_t> idsGm, histGm, statusGm;
    idsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expertIds), tokens * TOP_K);
    histGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), blocks * EXPERTS);
    statusGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status), blocks * STATUS_STRIDE);

    TPipe pipe;
    TBuf<TPosition::VECCALC> idsBuf, countsBuf, statusBuf;
    pipe.InitBuffer(idsBuf, TILE_TOKENS * TOP_K * sizeof(int32_t));
    pipe.InitBuffer(countsBuf, EXPERTS * sizeof(int32_t));
    pipe.InitBuffer(statusBuf, STATUS_STRIDE * sizeof(int32_t));
    auto ids = idsBuf.Get<int32_t>();
    auto counts = countsBuf.Get<int32_t>();
    auto report = statusBuf.Get<int32_t>();
    Duplicate(counts, 0, EXPERTS);
    Duplicate(report, 0, STATUS_STRIDE);
    Sync<HardEvent::V_S>();

    uint32_t invalid = 0;
    for (uint32_t first = begin; first < end; first += TILE_TOKENS) {
        const uint32_t remaining = end - first;
        const uint32_t span = (remaining < TILE_TOKENS ? remaining : TILE_TOKENS) * TOP_K;
        DataCopy(ids, idsGm[first * TOP_K], span);
        Sync<HardEvent::MTE2_S>();
        for (uint32_t offset = 0; offset < span; ++offset) {
            const uint32_t id = static_cast<uint32_t>(ids.GetValue(offset));
            if (id >= EXPERTS) {
                ++invalid;
            }
            const uint32_t expert = ValidExpert(id);
            counts.SetValue(expert, counts.GetValue(expert) + 1);
        }
        Sync<HardEvent::S_MTE2>();
    }
    report.SetValue(0, invalid);
    Sync<HardEvent::S_MTE3>();
    DataCopy(histGm[core * EXPERTS], counts, EXPERTS);
    DataCopy(statusGm[core * STATUS_STRIDE], report, STATUS_STRIDE);
}

extern "C" __global__ __aicore__ void prefill_310p_route_scatter(
    GM_ADDR expertIds, GM_ADDR workspace, GM_ADDR reverse, GM_ADDR groups, uint32_t tokens)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t core = GetBlockIdx();
    const uint32_t begin = tokens * core / blocks;
    const uint32_t end = tokens * (core + 1) / blocks;
    GlobalTensor<int32_t> idsGm, histGm, reverseGm, groupsGm;
    idsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expertIds), tokens * TOP_K);
    histGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), blocks * EXPERTS);
    reverseGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(reverse), tokens * TOP_K);
    groupsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(groups), EXPERTS);

    TPipe pipe;
    TBuf<TPosition::VECCALC> idsBuf, histBuf, positionsBuf, outputBuf, groupsBuf;
    pipe.InitBuffer(idsBuf, TILE_TOKENS * TOP_K * sizeof(int32_t));
    pipe.InitBuffer(histBuf, blocks * EXPERTS * sizeof(int32_t));
    pipe.InitBuffer(positionsBuf, EXPERTS * sizeof(int32_t));
    pipe.InitBuffer(outputBuf, TILE_TOKENS * TOP_K * sizeof(int32_t));
    pipe.InitBuffer(groupsBuf, EXPERTS * sizeof(int32_t));
    auto ids = idsBuf.Get<int32_t>();
    auto hist = histBuf.Get<int32_t>();
    auto positions = positionsBuf.Get<int32_t>();
    auto output = outputBuf.Get<int32_t>();
    auto cumsum = groupsBuf.Get<int32_t>();
    DataCopy(hist, histGm, blocks * EXPERTS);
    Sync<HardEvent::MTE2_S>();
    int32_t total = 0;
    for (uint32_t expert = 0; expert < EXPERTS; ++expert) {
        int32_t start = total;
        for (uint32_t shard = 0; shard < blocks; ++shard) {
            const int32_t count = hist.GetValue(shard * EXPERTS + expert);
            total += count;
            if (shard < core) {
                start += count;
            }
        }
        positions.SetValue(expert, start);
        if (core == 0) {
            cumsum.SetValue(expert, total);
        }
    }
    if (core == 0) {
        Sync<HardEvent::S_MTE3>();
        DataCopy(groupsGm, cumsum, EXPERTS);
    }
    for (uint32_t first = begin; first < end; first += TILE_TOKENS) {
        const uint32_t remaining = end - first;
        const uint32_t span = (remaining < TILE_TOKENS ? remaining : TILE_TOKENS) * TOP_K;
        DataCopy(ids, idsGm[first * TOP_K], span);
        Sync<HardEvent::MTE2_S>();
        for (uint32_t offset = 0; offset < span; ++offset) {
            const uint32_t expert = ValidExpert(ids.GetValue(offset));
            const int32_t position = positions.GetValue(expert);
            output.SetValue(offset, position);
            positions.SetValue(expert, position + 1);
        }
        Sync<HardEvent::S_MTE3>();
        DataCopy(reverseGm[first * TOP_K], output, span);
        Sync<HardEvent::MTE3_S>();
    }
}
