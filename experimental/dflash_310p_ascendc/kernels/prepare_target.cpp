// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "../layout.h"

using namespace AscendC;
using namespace dflash310;

namespace {
constexpr uint32_t kRowsPerTile = kDmaLanes;
constexpr uint32_t kTokensPerTile = kRowsPerTile * kTargetWidth;
constexpr uint32_t kDraftsPerTile = kRowsPerTile * (kTargetWidth - 1);
constexpr uint32_t kTargetTokens = kTargetRows * kTargetWidth;

template <HardEvent Event>
__aicore__ inline void Sync() {
  SetFlag<Event>(EVENT_ID0);
  WaitFlag<Event>(EVENT_ID0);
}
}  // namespace

extern "C" __global__ __aicore__ void dflash_310p_prepare_target(
    GM_ADDR headers, GM_ADDR drafts,
    GM_ADDR table0, GM_ADDR table1, GM_ADDR table2, GM_ADDR table3,
    GM_ADDR ids_out, GM_ADDR positions_out, GM_ADDR lengths_out,
    GM_ADDR slots0, GM_ADDR slots1, GM_ADDR slots2, GM_ADDR slots3,
    uint32_t width0, uint32_t width1, uint32_t width2, uint32_t width3,
    int32_t page0, int32_t page1, int32_t page2, int32_t page3) {
  constexpr int32_t kMaxPosition = 2147483647 - kTargetWidth;
  constexpr uint32_t kInputWords = 2 * kRowsPerTile + kDraftsPerTile;
  constexpr uint32_t kOutputWords = (3 + kTargetGroups) * kTokensPerTile + kRowsPerTile;
  GM_ADDR const tables[kTargetGroups] = {table0, table1, table2, table3};
  GM_ADDR const slots[kTargetGroups] = {slots0, slots1, slots2, slots3};
  const uint32_t widths[kTargetGroups] = {width0, width1, width2, width3};
  const int32_t pages[kTargetGroups] = {page0, page1, page2, page3};
  GlobalTensor<int32_t> header_gm, draft_gm, ids_gm, pos_gm, len_gm;
  GlobalTensor<int32_t> table_gm[kTargetGroups], slot_gm[kTargetGroups];
  header_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(headers), 2 * kTargetRows);
  draft_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(drafts), kTargetRows * (kTargetWidth - 1));
  ids_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ids_out), kTargetTokens);
  pos_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions_out), 2 * kTargetTokens);
  len_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lengths_out), kTargetRows);
  for (uint32_t g = 0; g < kTargetGroups; ++g) {
    table_gm[g].SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(tables[g]), kTargetRows * widths[g]);
    slot_gm[g].SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slots[g]), kTargetTokens);
  }

  TPipe pipe;
  TBuf<TPosition::VECCALC> input, output;
  pipe.InitBuffer(input, kInputWords * sizeof(int32_t));
  pipe.InitBuffer(output, kOutputWords * sizeof(int32_t));
  auto starts = input.Get<int32_t>();
  auto anchors = starts[kRowsPerTile];
  auto candidates = anchors[kRowsPerTile];
  auto ids = output.Get<int32_t>();
  auto positions = ids[kTokensPerTile];
  auto lengths = positions[2 * kTokensPerTile];
  auto mappings = lengths[kRowsPerTile];
  for (uint32_t tile = GetBlockIdx(); tile < kTargetRows / kRowsPerTile; tile += GetBlockNum()) {
    const uint32_t first = tile * kRowsPerTile;
    const uint32_t first_token = tile * kTokensPerTile;
    DataCopy(starts, header_gm[first], kRowsPerTile);
    DataCopy(anchors, header_gm[kTargetRows + first], kRowsPerTile);
    DataCopy(candidates, draft_gm[tile * kDraftsPerTile], kDraftsPerTile);
    Sync<HardEvent::MTE2_S>();
    for (uint32_t row = 0; row < kRowsPerTile; ++row) {
      const int32_t start = starts.GetValue(row);
      const bool live = start >= 0 && start <= kMaxPosition;
      lengths.SetValue(row, live ? start + kTargetWidth : 0);
      for (uint32_t lane = 0; lane < kTargetWidth; ++lane) {
        const uint32_t index = row * kTargetWidth + lane;
        const int32_t token = lane == 0 ? anchors.GetValue(row) : candidates.GetValue(row * (kTargetWidth - 1) + lane - 1);
        const int32_t pos = live ? start + lane : 0;
        ids.SetValue(index, live && token >= 0 ? token : 0);
        // The runner uses int64 positions. Valid positions fit in the low
        // word, so the aligned DMA can use the 310P int32 path.
        positions.SetValue(2 * index, pos);
        positions.SetValue(2 * index + 1, 0);
        for (uint32_t g = 0; g < kTargetGroups; ++g) {
          int32_t slot = kPadSlot;
          if (live) {
            const uint32_t column = pos / pages[g];
            const int32_t offset = pos % pages[g];
            if (column < widths[g]) {
              const int32_t page = table_gm[g].GetValue((first + row) * widths[g] + column);
              if (page >= 0 && page <= (2147483647 - offset) / pages[g]) {
                slot = page * pages[g] + offset;
              }
            }
          }
          mappings.SetValue(g * kTokensPerTile + index, slot);
        }
      }
    }
    Sync<HardEvent::S_MTE3>();
    DataCopy(ids_gm[first_token], ids, kTokensPerTile);
    DataCopy(pos_gm[2 * first_token], positions, 2 * kTokensPerTile);
    DataCopy(len_gm[first], lengths, kRowsPerTile);
    for (uint32_t g = 0; g < kTargetGroups; ++g) {
      DataCopy(slot_gm[g][first_token], mappings[g * kTokensPerTile], kTokensPerTile);
    }
    Sync<HardEvent::MTE3_S>();
  }
}
