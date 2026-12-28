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

namespace {
template <bool MakeMaps>
__aicore__ inline void Scatter(
    GM_ADDR expertIds, GM_ADDR workspace, GM_ADDR reverse, GM_ADDR groups, GM_ADDR forwardShards, uint32_t tokens)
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
    TBuf<TPosition::VECCALC> localCursorsBuf, sortedBuf;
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
    LocalTensor<int32_t> localCursors, sorted;
    if constexpr (MakeMaps) {
        pipe.InitBuffer(localCursorsBuf, EXPERTS * sizeof(int32_t));
        pipe.InitBuffer(sortedBuf, (end - begin) * TOP_K * sizeof(int32_t));
        localCursors = localCursorsBuf.Get<int32_t>();
        sorted = sortedBuf.Get<int32_t>();
    }
    DataCopy(hist, histGm, blocks * EXPERTS);
    Sync<HardEvent::MTE2_S>();
    int32_t total = 0;
    int32_t localTotal = 0;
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
        if constexpr (MakeMaps) {
            localCursors.SetValue(expert, localTotal);
            localTotal += hist.GetValue(core * EXPERTS + expert);
        }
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
            if constexpr (MakeMaps) {
                // Each source shard sorts into a private contiguous segment.
                const int32_t local = localCursors.GetValue(expert);
                sorted.SetValue(local, first + offset / TOP_K);
                localCursors.SetValue(expert, local + 1);
            }
        }
        Sync<HardEvent::S_MTE3>();
        DataCopy(reverseGm[first * TOP_K], output, span);
        Sync<HardEvent::MTE3_S>();
    }
    if constexpr (MakeMaps) {
        GlobalTensor<int32_t> shardsGm;
        shardsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(forwardShards), tokens * TOP_K);
        Sync<HardEvent::S_MTE3>();
        DataCopy(shardsGm[begin * TOP_K], sorted, (end - begin) * TOP_K);
    }
}
} // namespace

extern "C" __global__ __aicore__ void prefill_310p_route_scatter(
    GM_ADDR expertIds, GM_ADDR workspace, GM_ADDR reverse, GM_ADDR groups, uint32_t tokens)
{
    Scatter<false>(expertIds, workspace, reverse, groups, nullptr, tokens);
}

extern "C" __global__ __aicore__ void prefill_310p_route_scatter_maps(
    GM_ADDR expertIds, GM_ADDR workspace, GM_ADDR reverse, GM_ADDR groups, GM_ADDR forwardShards, uint32_t tokens)
{
    Scatter<true>(expertIds, workspace, reverse, groups, forwardShards, tokens);
}

extern "C" __global__ __aicore__ void prefill_310p_route_merge_maps(
    GM_ADDR workspace, GM_ADDR forwardShards, GM_ADDR sortedTokens, uint32_t tokens)
{
    const uint32_t blocks = GetBlockNum();
    const uint32_t core = GetBlockIdx();
    const uint32_t begin = (tokens * core / blocks) * TOP_K;
    const uint32_t end = (tokens * (core + 1) / blocks) * TOP_K;
    const uint32_t shardElements = ((tokens + blocks - 1) / blocks) * TOP_K;
    GlobalTensor<int32_t> histGm, shardsGm, forwardGm;
    histGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(workspace), blocks * EXPERTS);
    shardsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(forwardShards), tokens * TOP_K);
    forwardGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(sortedTokens), tokens * TOP_K);

    TPipe pipe;
    TBuf<TPosition::VECCALC> histBuf, offsetsBuf, shardBuf, outputBuf;
    pipe.InitBuffer(histBuf, blocks * EXPERTS * sizeof(int32_t));
    pipe.InitBuffer(offsetsBuf, blocks * EXPERTS * sizeof(int32_t));
    pipe.InitBuffer(shardBuf, shardElements * sizeof(int32_t));
    pipe.InitBuffer(outputBuf, (end - begin) * sizeof(int32_t));
    auto hist = histBuf.Get<int32_t>();
    auto offsets = offsetsBuf.Get<int32_t>();
    auto shardRows = shardBuf.Get<int32_t>();
    auto output = outputBuf.Get<int32_t>();
    DataCopy(hist, histGm, blocks * EXPERTS);
    Sync<HardEvent::MTE2_S>();
    // Stable expert order concatenates runs in original source-shard order.
    // Each output shard owns complete 32-byte blocks.
    uint32_t global = 0;
    for (uint32_t expert = 0; expert < EXPERTS; ++expert) {
        for (uint32_t shard = 0; shard < blocks; ++shard) {
            const uint32_t index = shard * EXPERTS + expert;
            offsets.SetValue(index, global);
            global += hist.GetValue(index);
        }
    }
    for (uint32_t shard = 0; shard < blocks; ++shard) {
        bool loaded = false;
        uint32_t local = 0;
        for (uint32_t expert = 0; expert < EXPERTS; ++expert) {
            const uint32_t index = shard * EXPERTS + expert;
            const uint32_t count = hist.GetValue(index);
            const uint32_t run = offsets.GetValue(index);
            const uint32_t first = run > begin ? run : begin;
            const uint32_t last = run + count < end ? run + count : end;
            if (first < last) {
                if (!loaded) {
                    const uint32_t source = (tokens * shard / blocks) * TOP_K;
                    const uint32_t size = (tokens * (shard + 1) / blocks) * TOP_K - source;
                    DataCopy(shardRows, shardsGm[source], size);
                    Sync<HardEvent::MTE2_S>();
                    loaded = true;
                }
                for (uint32_t row = first; row < last; ++row) {
                    output.SetValue(row - begin, shardRows.GetValue(local + row - run));
                }
            }
            local += count;
        }
        if (loaded) {
            Sync<HardEvent::S_MTE2>();
        }
    }
    Sync<HardEvent::S_MTE3>();
    DataCopy(forwardGm[begin], output, end - begin);
}
