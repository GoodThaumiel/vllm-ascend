// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <acl/acl.h>
#include <tiling/platform/platform_ascendc.h>
#include <tiling/tiling_api.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <tuple>
#include <vector>

#include "aclrtlaunch_replayssm_310p_compute_wy.h"
#include "kernels/wy_launch_tiling.h"

namespace {
using Outputs = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

void fill_cube_tiling(platform_ascendc::PlatformAscendC& platform, optiling::TCubeTiling& out,
                      bool transpose_b, bool from_ub) {
  using namespace matmul_tiling;
  MatmulApiTiling tiler(platform);
  const auto pos = from_ub ? TPosition::VECCALC : TPosition::GM;
  tiler.SetAType(pos, CubeFormat::ND, DataType::DT_FLOAT16, false);
  tiler.SetBType(pos, CubeFormat::ND, DataType::DT_FLOAT16, transpose_b);
  tiler.SetCType(TPosition::VECCALC, CubeFormat::ND, DataType::DT_FLOAT);
  tiler.SetBias(false);
  tiler.SetOrgShape(WY_CHUNK_SIZE, WY_CHUNK_SIZE, WY_CHUNK_SIZE);
  tiler.SetShape(WY_CHUNK_SIZE, WY_CHUNK_SIZE, WY_CHUNK_SIZE);
  tiler.SetBufferSpace(-1, -1, -1);
  tiler.SetFixSplit(WY_CHUNK_SIZE, WY_CHUNK_SIZE, WY_CHUNK_SIZE);
  TORCH_CHECK(tiler.GetTiling(out) != -1, "compute WY Cube tiling failed");
}

struct PlatformTiling {
  uint32_t cores;
  uint32_t system_workspace_bytes;
  std::vector<uint8_t> cube_tiling;
};

PlatformTiling get_platform_tiling() {
  auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
  TORCH_CHECK(platform != nullptr, "compute WY could not query the Ascend platform");
#if REPLAYSSM_WY_RHS_PAD_FLOATS > 0
  // The explicit paired vector workspace includes the Cube library's 32 KiB
  // shared scratch, four 64x64 float buffers, and the full 128-wide staging.
  constexpr uint64_t matrix = WY_CHUNK_SIZE * WY_CHUNK_SIZE * sizeof(float);
  constexpr uint64_t rhs = WY_CHUNK_SIZE * (WY_MAX_HEAD_DIM + REPLAYSSM_WY_RHS_PAD_FLOATS) * sizeof(float);
  constexpr uint64_t halfTile = WY_CHUNK_SIZE * WY_MAX_HEAD_DIM * sizeof(uint16_t);
  constexpr uint64_t offsets = WY_CHUNK_SIZE * (WY_CHUNK_SIZE + 8) / 2 * sizeof(uint32_t);
  constexpr uint64_t aux = (WY_CHUNK_SIZE * 7 + 8) * sizeof(float);
  constexpr uint64_t required = WY_LOCAL_WORKSPACE_BYTES + 3 * halfTile + 3 * matrix + 2 * rhs + offsets + aux;
  uint64_t available = 0;
  platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, available);
  TORCH_CHECK(available >= required, "compute WY RHS layout exceeds the available Unified Buffer");
#endif
  PlatformTiling result{platform->GetCoreNumAic(), platform->GetLibApiWorkSpaceSize(), {}};
  TORCH_CHECK(result.cores > 0 && result.system_workspace_bytes != std::numeric_limits<uint32_t>::max(),
              "compute WY could not query Cube cores or system workspace");

  // Order matches the four TCubeTiling fields in the device ABI.
  std::array<optiling::TCubeTiling, 4> cube;
  fill_cube_tiling(*platform, cube[0], true, false);
  fill_cube_tiling(*platform, cube[1], false, false);
  fill_cube_tiling(*platform, cube[2], false, true);
  fill_cube_tiling(*platform, cube[3], false, true);
  for (auto& field : cube) {
    const auto begin = result.cube_tiling.size();
    const auto size = field.GetDataSize();
    result.cube_tiling.resize(begin + size);
    field.SaveToBuffer(result.cube_tiling.data() + begin, size);
  }
  return result;
}

Outputs make_outputs_impl(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                     const at::Tensor& g, const at::Tensor& beta, int64_t chunk_size, int64_t packed_tokens) {
  TORCH_CHECK(q.dim() == 4 && q.sizes() == k.sizes(), "q and k must share [B,T,Hk,Dk]");
  TORCH_CHECK(v.dim() == 4 && v.size(0) == q.size(0) && v.size(1) == q.size(1),
              "v must be [B,T,Hv,Dv] with the same B and T as q");
  const auto b = q.size(0);
  const auto t = q.size(1);
  const auto hk = q.size(2);
  const auto hv = v.size(2);
  const auto dk = q.size(3);
  const auto dv = v.size(3);
  TORCH_CHECK(g.sizes() == at::IntArrayRef({b, t, hv}) && beta.sizes() == g.sizes(),
              "g and beta must be [B,T,Hv]");
  TORCH_CHECK(b > 0 && b <= 32 && hk > 0 && hv > 0 && hv <= 64 && hv % hk == 0,
              "compute WY requires 1<=B<=32, 1<=Hv<=64 and Hv divisible by Hk");
  TORCH_CHECK(chunk_size == WY_CHUNK_SIZE && t > 0 && packed_tokens >= t && packed_tokens % chunk_size == 0,
              "compute WY requires T padded to a multiple of 64");
  TORCH_CHECK((dk == 64 || dk == 128) && (dv == 64 || dv == 128),
              "compute WY head dimensions must be 64 or 128");
  for (const auto& tensor : {q, k, v, g, beta}) {
    TORCH_CHECK(tensor.device() == q.device() && tensor.is_contiguous(),
                "compute WY expects contiguous inputs on the same device");
  }
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                  v.scalar_type() == at::kHalf && beta.scalar_type() == at::kHalf &&
                  g.scalar_type() == at::kFloat,
              "compute WY requires float16 q/k/v/beta and float32 g");
  return {at::empty({b, hk, packed_tokens, dk}, q.options()), at::empty({b, hk, packed_tokens, dk}, k.options()),
          at::empty({b, hv, packed_tokens, dk}, k.options()), at::empty({b, hv, packed_tokens, dv}, v.options()),
          at::empty({b, hv, packed_tokens}, g.options())};
}

Outputs make_outputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                     const at::Tensor& g, const at::Tensor& beta, int64_t chunk_size) {
  return make_outputs_impl(q, k, v, g, beta, chunk_size, q.size(1));
}

#ifdef REPLAYSSM_WY_RAW_INPUT
std::vector<WyRawChunk> make_raw_chunks(const at::Tensor& q, const at::Tensor& v, at::IntArrayRef seq_lengths) {
  TORCH_CHECK(q.dim() == 4 && v.dim() == 4 && q.size(0) == 1 && v.size(0) == 1 &&
                  q.size(2) == 8 && v.size(2) == 16 && q.size(3) == 128 && v.size(3) == 128 &&
                  q.size(1) > 0 && q.size(1) <= 8192,
              "raw-input WY probe expects [1,T,8,128] FP16 Q/K and [1,T,16,128] FP16 V");
  std::vector<WyRawChunk> chunks;
  int64_t start = 0;
  for (const int64_t length : seq_lengths) {
    TORCH_CHECK(length >= 0 && length <= q.size(1) - start, "invalid raw-input WY sequence length");
    for (int64_t row = 0; row < length; row += WY_CHUNK_SIZE) {
      chunks.push_back({static_cast<uint32_t>(start + row),
                        static_cast<uint32_t>(std::min<int64_t>(WY_CHUNK_SIZE, length - row))});
    }
    start += length;
  }
  TORCH_CHECK(start == q.size(1) && !chunks.empty() && chunks.size() <= WY_MAX_RAW_CHUNKS,
              "raw-input WY sequence lengths must cover all input tokens within the chunk limit");
  return chunks;
}

Outputs make_raw_outputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                         const at::Tensor& g, const at::Tensor& beta, int64_t chunk_size,
                         at::IntArrayRef seq_lengths) {
  const auto chunks = make_raw_chunks(q, v, seq_lengths);
  return make_outputs_impl(q, k, v, g, beta, chunk_size, chunks.size() * WY_CHUNK_SIZE);
}
#endif

Outputs prepare_impl(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                     const at::Tensor& g, const at::Tensor& beta, int64_t chunk_size,
                     at::IntArrayRef chunk_rows
#ifdef REPLAYSSM_WY_RAW_INPUT
                     , const std::vector<WyRawChunk>& raw_chunks = {}
#endif
                     ) {
  const c10_npu::OptionalNPUGuard guard(q.device());
  int64_t packed_tokens = q.size(1);
#ifdef REPLAYSSM_WY_RAW_INPUT
  if (!raw_chunks.empty()) {
    packed_tokens = WY_CHUNK_SIZE * static_cast<int64_t>(raw_chunks.size());
  }
#endif
  auto outputs = make_outputs_impl(q, k, v, g, beta, chunk_size, packed_tokens);
  auto& [q_out, k_out, w_out, u_out, g_out] = outputs;

  static const auto platform = get_platform_tiling();
  const auto num_chunks = packed_tokens / chunk_size;
  const size_t tiling_data_bytes = sizeof(WyLaunchTiling) + platform.cube_tiling.size();
  // The device tiling struct is rounded up to an eight-byte boundary.
  size_t tiling_bytes = (tiling_data_bytes + 7) & ~size_t{7};
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
  uint32_t row_offset = 0;
  if (!chunk_rows.empty() && chunk_rows.size() <= WY_MAX_TRIM_CHUNKS) {
    constexpr size_t mask = WY_CHUNK_ROWS_ALIGNMENT - 1;
    row_offset = static_cast<uint32_t>((tiling_data_bytes + mask) & ~mask);
    tiling_bytes = (row_offset + chunk_rows.size() * sizeof(uint32_t) + mask) & ~mask;
  }
#else
  (void)chunk_rows;
#endif
#ifdef REPLAYSSM_WY_RAW_INPUT
  uint32_t raw_offset = 0;
  if (!raw_chunks.empty()) {
    constexpr size_t mask = WY_RAW_TABLE_ALIGNMENT - 1;
    raw_offset = static_cast<uint32_t>((tiling_data_bytes + mask) & ~mask);
    tiling_bytes = (raw_offset + raw_chunks.size() * sizeof(WyRawChunk) + mask) & ~mask;
  }
#endif
  const WyLaunchTiling launch{
      q.size(0), packed_tokens, q.size(2), v.size(2), q.size(3), v.size(3),
      chunk_size, num_chunks, v.size(2) / q.size(2), q.size(0) * v.size(2) * num_chunks,
      WY_LOCAL_WORKSPACE_BYTES, WY_PER_CORE_WORKSPACE_BYTES, platform.cores,
      0,  // HAVE_WORKSPACE passes the already-offset user workspace.
#ifdef REPLAYSSM_WY_RAW_INPUT
      raw_offset,
#endif
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
      row_offset,
#endif
  };
  auto host_tiling = at::zeros({static_cast<int64_t>(tiling_bytes)},
                              at::TensorOptions().device(at::kCPU).dtype(at::kByte).pinned_memory(true));
  auto* bytes = host_tiling.data_ptr<uint8_t>();
  std::memcpy(bytes, &launch, sizeof(launch));
  std::memcpy(bytes + sizeof(launch), platform.cube_tiling.data(), platform.cube_tiling.size());
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
  if (row_offset != 0) {
    auto* rows = reinterpret_cast<uint32_t*>(bytes + row_offset);
    for (const auto count : chunk_rows) {
      *rows++ = static_cast<uint32_t>(count);
    }
  }
#endif
#ifdef REPLAYSSM_WY_RAW_INPUT
  if (raw_offset != 0) {
    std::memcpy(bytes + raw_offset, raw_chunks.data(), raw_chunks.size() * sizeof(WyRawChunk));
  }
#endif
  auto device_tiling = host_tiling.to(q.device(), /*non_blocking=*/true);
  const int64_t workspace_bytes = static_cast<int64_t>(platform.system_workspace_bytes) +
                                  static_cast<int64_t>(platform.cores) * WY_PER_CORE_WORKSPACE_BYTES;
  const auto workspace = at::empty({workspace_bytes}, q.options().dtype(at::kByte));
  const auto stream = c10_npu::getCurrentNPUStream().stream();
  const auto status = aclrtlaunch_replayssm_310p_compute_wy(
      platform.cores, stream, q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
      q_out.data_ptr(), k_out.data_ptr(), w_out.data_ptr(), u_out.data_ptr(), g_out.data_ptr(),
      workspace.data_ptr(), device_tiling.data_ptr());
  TORCH_CHECK(status == ACL_SUCCESS, "310P compute WY launch failed: ", status);
  return outputs;
}

Outputs prepare(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                const at::Tensor& g, const at::Tensor& beta, int64_t chunk_size) {
  return prepare_impl(q, k, v, g, beta, chunk_size, {});
}

#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
void check_chunk_rows(const at::Tensor& q, int64_t chunk_size, at::IntArrayRef chunk_rows) {
  TORCH_CHECK(q.dim() == 4 && chunk_size == WY_CHUNK_SIZE && q.size(1) % chunk_size == 0 &&
                  chunk_rows.size() == static_cast<size_t>(q.size(0) * (q.size(1) / chunk_size)),
              "compute WY padded solve needs one count per chunk in batch order");
  for (const auto count : chunk_rows) {
    TORCH_CHECK(count > 0 && count <= chunk_size, "compute WY chunk row counts must be in [1, chunk_size]");
  }
}

Outputs prepare_padded(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                       const at::Tensor& g, const at::Tensor& beta, int64_t chunk_size, at::IntArrayRef chunk_rows) {
  check_chunk_rows(q, chunk_size, chunk_rows);
  return prepare_impl(q, k, v, g, beta, chunk_size, chunk_rows);
}

Outputs make_padded_outputs(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                           const at::Tensor& g, const at::Tensor& beta,
                           int64_t chunk_size, at::IntArrayRef chunk_rows) {
  check_chunk_rows(q, chunk_size, chunk_rows);
  return make_outputs(q, k, v, g, beta, chunk_size);
}
#endif
#ifdef REPLAYSSM_WY_RAW_INPUT
Outputs prepare_raw(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                    const at::Tensor& g, const at::Tensor& beta, int64_t chunk_size, at::IntArrayRef seq_lengths) {
  for (const auto& tensor : {q, k, v, g, beta}) {
    TORCH_CHECK(tensor.storage_offset() % (WY_RAW_TABLE_ALIGNMENT / tensor.element_size()) == 0,
                "raw-input WY requires 32-byte aligned input views");
  }
  return prepare_impl(q, k, v, g, beta, chunk_size, {}, make_raw_chunks(q, v, seq_lengths));
}
#endif
}  // namespace

TORCH_LIBRARY(replayssm_310p_compute_wy, m) {
  m.def("prepare(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, int chunk_size) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)");
#ifdef REPLAYSSM_WY_RAW_INPUT
  m.def("prepare_raw(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, int chunk_size, int[] seq_lengths) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)");
#endif
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
  m.def("prepare_padded(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, int chunk_size, int[] chunk_rows) "
        "-> (Tensor, Tensor, Tensor, Tensor, Tensor)");
#endif
}
TORCH_LIBRARY_IMPL(replayssm_310p_compute_wy, PrivateUse1, m) {
  m.impl("prepare", &prepare);
#ifdef REPLAYSSM_WY_RAW_INPUT
  m.impl("prepare_raw", &prepare_raw);
#endif
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
  m.impl("prepare_padded", &prepare_padded);
#endif
}
TORCH_LIBRARY_IMPL(replayssm_310p_compute_wy, Meta, m) {
  m.impl("prepare", &make_outputs);
#ifdef REPLAYSSM_WY_RAW_INPUT
  m.impl("prepare_raw", &make_raw_outputs);
#endif
#ifdef REPLAYSSM_WY_TRIM_PADDED_SOLVE
  m.impl("prepare_padded", &make_padded_outputs);
#endif
}
