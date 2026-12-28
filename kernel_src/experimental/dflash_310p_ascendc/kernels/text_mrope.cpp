// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#include "../layout.h"

using namespace AscendC;
using namespace dflash310;

namespace {
template <HardEvent Event>
__aicore__ inline void Sync(TPipe& pipe) {
  const auto event = static_cast<int32_t>(pipe.FetchEventID(Event));
  SetFlag<Event>(event);
  WaitFlag<Event>(event);
}
}  // namespace

extern "C" __global__ __aicore__ void dflash_310p_text_mrope(
    GM_ADDR cache, GM_ADDR positions, GM_ADDR cos_out, GM_ADDR sin_out,
    uint32_t rows, int32_t cache_rows) {
  constexpr uint32_t half_width = kTextMropeWidth / 2;
  constexpr uint32_t half_blocks = half_width * sizeof(half) / 32;
  GlobalTensor<half> cache_gm, cos_gm, sin_gm;
  GlobalTensor<int32_t> pos_gm;
  cache_gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cache), cache_rows * kTextMropeWidth);
  cos_gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(cos_out), rows * kTextMropeWidth);
  sin_gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sin_out), rows * kTextMropeWidth);
  pos_gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(positions), 2 * rows);

  TPipe pipe;
  TBuf<TPosition::VECCALC> pos_buffer, cache_buffer;
  pipe.InitBuffer(pos_buffer, 2 * kTextMropeTile * sizeof(int32_t));
  pipe.InitBuffer(cache_buffer, kTextMropeTile * kTextMropeWidth * sizeof(half));
  auto indices = pos_buffer.Get<int32_t>();
  auto values = cache_buffer.Get<half>();
  const DataCopyParams copy_half{kTextMropeTile, half_blocks, half_blocks, half_blocks};
  const uint32_t tiles = rows / kTextMropeTile;
  const uint32_t begin = tiles * GetBlockIdx() / GetBlockNum();
  const uint32_t end = tiles * (GetBlockIdx() + 1) / GetBlockNum();
  for (uint32_t tile = begin; tile < end; ++tile) {
    const uint32_t first = tile * kTextMropeTile;
    DataCopy(indices, pos_gm[2 * first], 2 * kTextMropeTile);
    Sync<HardEvent::MTE2_S>(pipe);
    for (uint32_t row = 0; row < kTextMropeTile; ++row) {
      int32_t pos = indices.GetValue(2 * row);
      const int32_t high = indices.GetValue(2 * row + 1);
      // Preserve Python negative indices within the table. Bounds guard
      // protects the cache read if an invalid device index reaches the op.
      if (high == -1 && pos < 0 && pos >= -cache_rows) {
        pos += cache_rows;
      } else if (high != 0 || pos < 0 || pos >= cache_rows) {
        pos = 0;
      }
      DataCopy(values[row * kTextMropeWidth], cache_gm[pos * kTextMropeWidth], kTextMropeWidth);
    }
    Sync<HardEvent::MTE2_MTE3>(pipe);
    const uint32_t offset = first * kTextMropeWidth;
    DataCopy(cos_gm[offset], values, copy_half);
    DataCopy(cos_gm[offset + half_width], values, copy_half);
    DataCopy(sin_gm[offset], values[half_width], copy_half);
    DataCopy(sin_gm[offset + half_width], values[half_width], copy_half);
    Sync<HardEvent::MTE3_MTE2>(pipe);
  }
}
