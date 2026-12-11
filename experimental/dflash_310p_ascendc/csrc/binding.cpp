// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <acl/acl.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <limits>

#include "../layout.h"
#include "aclrtlaunch_dflash_310p_mask_copy.h"
#include "aclrtlaunch_dflash_310p_prepare.h"
#include "aclrtlaunch_dflash_310p_prepare_target.h"
#include "aclrtlaunch_dflash_310p_patch_draft_ids.h"
#include "aclrtlaunch_dflash_310p_text_mrope.h"

namespace dflash310 {
namespace {

void check_layout(const at::Tensor& requests, const at::Tensor& positions, const at::Tensor& tables,
                  const at::Tensor& group_info, const at::Tensor& query, const at::Tensor& context,
                  int64_t spec, int64_t max_model_len, int64_t mask_id, int64_t sampled_vocab) {
  constexpr auto max_index = std::numeric_limits<int32_t>::max();
  for (const auto& tensor : {requests, positions, tables, group_info, query, context}) {
    TORCH_CHECK(tensor.device() == requests.device() && tensor.scalar_type() == at::kInt &&
                    tensor.is_contiguous() && tensor.numel() > 0 && tensor.numel() <= max_index,
                "DFlash buffers must be nonempty contiguous int32 tensors on one device");
  }
  TORCH_CHECK(spec >= 1 && spec <= kMaxDraftTokens && max_model_len >= 1 &&
                  max_model_len <= max_index - kDmaLanes && mask_id >= 0 && mask_id <= max_index,
              "Invalid K, maximum model length or DFlash mask token");
  TORCH_CHECK(requests.dim() == 2 && requests.size(1) == (sampled_vocab > 0 ? spec + 1 : kDmaLanes),
              "Expected requests [B,8] or sampled token IDs [B,K+1]");
  TORCH_CHECK(positions.dim() == 1 && positions.numel() % kDmaLanes == 0, "Expected 32B-padded positions");
  TORCH_CHECK(sampled_vocab == 0 || (sampled_vocab <= max_index && requests.numel() <= positions.numel()),
              "Invalid DFlash sampled vocabulary or position capacity");
  const auto batch = requests.size(0);
  TORCH_CHECK(tables.dim() == 3 && tables.size(0) <= kMaxGroups && tables.size(1) == batch,
              "Expected block tables [groups,B,table_width] for 1 or 2 groups");
  const auto groups = tables.size(0);
  TORCH_CHECK(group_info.sizes() == at::IntArrayRef({groups, kDmaLanes}), "Expected group info [groups,8]");
  TORCH_CHECK(query.sizes() == at::IntArrayRef({groups, batch, QueryFields, kDmaLanes}), "Invalid query buffer shape");
  TORCH_CHECK(context.sizes() == at::IntArrayRef({groups, ContextFields, positions.numel()}),
              "Invalid context buffer shape");
}

void prepare_impl(const at::Tensor& requests, const at::Tensor& positions, const at::Tensor& tables,
                  const at::Tensor& group_info, const at::Tensor& query, const at::Tensor& context,
                  int64_t spec, int64_t max_model_len, int64_t mask_id, bool from_anchor, int64_t sampled_vocab) {
  check_layout(requests, positions, tables, group_info, query, context, spec, max_model_len, mask_id, sampled_vocab);
  TORCH_CHECK(requests.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
  for (const auto& output : {query, context}) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(output.data_ptr()) % 32 == 0, "DFlash outputs must be 32B aligned");
  }
  for (const auto& input : {requests, positions, tables, group_info}) {
    TORCH_CHECK(!query.is_alias_of(input) && !context.is_alias_of(input), "DFlash outputs must own separate storage");
  }
  TORCH_CHECK(!query.is_alias_of(context), "DFlash outputs must own separate storage");
  const c10_npu::OptionalNPUGuard guard(requests.device());
  const auto stream = c10_npu::getCurrentNPUStream().stream();
  const auto groups = static_cast<uint32_t>(tables.size(0));
  const auto result = aclrtlaunch_dflash_310p_prepare(
      groups, stream, requests.data_ptr(), positions.data_ptr(), tables.data_ptr(), group_info.data_ptr(),
      query.data_ptr(), context.data_ptr(), static_cast<uint32_t>(requests.size(0)),
      static_cast<uint32_t>(positions.numel()), static_cast<uint32_t>(tables.size(2)), static_cast<uint32_t>(spec),
      static_cast<uint32_t>(max_model_len), static_cast<int32_t>(mask_id), static_cast<uint32_t>(from_anchor),
      static_cast<int32_t>(sampled_vocab));
  TORCH_CHECK(result == ACL_SUCCESS, "310P DFlash prepare launch failed: ", result);
}

void check_requests_layout(const at::Tensor& requests, const at::Tensor& positions, const at::Tensor& tables,
                           const at::Tensor& group_info, const at::Tensor& query, const at::Tensor& context,
                           int64_t spec, int64_t max_model_len, int64_t mask_id, bool) {
  check_layout(requests, positions, tables, group_info, query, context, spec, max_model_len, mask_id, 0);
}

void prepare(const at::Tensor& requests, const at::Tensor& positions, const at::Tensor& tables,
             const at::Tensor& group_info, const at::Tensor& query, const at::Tensor& context,
             int64_t spec, int64_t max_model_len, int64_t mask_id, bool from_anchor) {
  prepare_impl(requests, positions, tables, group_info, query, context, spec, max_model_len, mask_id, from_anchor, 0);
}

void check_sampled_layout(const at::Tensor& sampled, const at::Tensor& positions, const at::Tensor& tables,
                          const at::Tensor& group_info, const at::Tensor& query, const at::Tensor& context,
                          int64_t spec, int64_t max_model_len, int64_t mask_id, int64_t vocab_size) {
  TORCH_CHECK(vocab_size > 0, "DFlash sampled vocabulary must be positive");
  check_layout(sampled, positions, tables, group_info, query, context, spec, max_model_len, mask_id, vocab_size);
}

void prepare_sampled(const at::Tensor& sampled, const at::Tensor& positions, const at::Tensor& tables,
                     const at::Tensor& group_info, const at::Tensor& query, const at::Tensor& context,
                     int64_t spec, int64_t max_model_len, int64_t mask_id, int64_t vocab_size) {
  TORCH_CHECK(vocab_size > 0, "DFlash sampled vocabulary must be positive");
  prepare_impl(sampled, positions, tables, group_info, query, context, spec, max_model_len, mask_id, false, vocab_size);
}

void check_mask_copy(const at::Tensor& src, const at::Tensor& dst, int64_t cores) {
  TORCH_CHECK(src.device() == dst.device() && src.scalar_type() == at::kHalf &&
                  dst.scalar_type() == at::kHalf && src.sizes() == dst.sizes() &&
                  src.is_contiguous() && dst.is_contiguous() && src.dim() == 4 &&
                  src.size(0) == 1 && src.size(3) == 16 && src.size(2) % 16 == 0 &&
                  src.numel() > 0 && src.numel() <= std::numeric_limits<int32_t>::max() &&
                  cores > 0 && cores <= 8,
              "Expected contiguous FP16 masks [1, columns/16, padded_queries, 16]");
}

void mask_copy(const at::Tensor& src, const at::Tensor& dst, int64_t cores) {
  check_mask_copy(src, dst, cores);
  using at_npu::native::custom_ops::get_npu_format;
  TORCH_CHECK(src.device().type() == c10::DeviceType::PrivateUse1 && !src.is_alias_of(dst) &&
                  src.storage_offset() == 0 && dst.storage_offset() == 0 &&
                  (get_npu_format(src) == ACL_FORMAT_ND || get_npu_format(src) == ACL_FORMAT_NCHW) &&
                  get_npu_format(dst) == ACL_FORMAT_FRACTAL_NZ &&
                  reinterpret_cast<uintptr_t>(src.data_ptr()) % 32 == 0 &&
                  reinterpret_cast<uintptr_t>(dst.data_ptr()) % 32 == 0,
              "Expected disjoint, aligned ND input and FRACTAL_NZ destination. Formats: ",
              get_npu_format(src), ", ", get_npu_format(dst));
  // Each logically [padded_queries, 16] matrix occupies exactly one N tile.
  // Its NZ bytes are in the same order as those of the prepacked ND matrix.
  const c10_npu::OptionalNPUGuard guard(src.device());
  const auto result = aclrtlaunch_dflash_310p_mask_copy(
      static_cast<uint32_t>(cores), c10_npu::getCurrentNPUStream().stream(),
      src.data_ptr(), dst.data_ptr(), static_cast<uint32_t>(src.numel() / 16));
  TORCH_CHECK(result == ACL_SUCCESS, "DFlash mask copy launch failed: ", result);
}

void check_target(const at::Tensor& headers, const at::Tensor& drafts, at::TensorList tables,
                  at::IntArrayRef pages, const at::Tensor& ids, const at::Tensor& positions,
                  const at::Tensor& lengths, at::TensorList slots, int64_t cores) {
  constexpr auto tokens = kTargetRows * kTargetWidth;
  const auto check = [&](const at::Tensor& t, at::ScalarType dtype) {
    TORCH_CHECK(t.device() == headers.device() && t.scalar_type() == dtype && t.is_contiguous() &&
                    t.storage_offset() % (32 / t.element_size()) == 0,
                "Target preparation requires aligned contiguous tensors on the same device");
  };
  check(headers, at::kInt);
  check(drafts, at::kInt);
  check(ids, at::kInt);
  check(positions, at::kLong);
  check(lengths, at::kInt);
  TORCH_CHECK(headers.sizes() == at::IntArrayRef({2, kTargetRows}) &&
                  drafts.sizes() == at::IntArrayRef({kTargetRows, kTargetWidth - 1}) &&
                  ids.sizes() == at::IntArrayRef({tokens}) && positions.sizes() == ids.sizes() &&
                  lengths.sizes() == at::IntArrayRef({kTargetRows}),
              "Target preparation requires B64 with six positions");
  TORCH_CHECK(tables.size() == kTargetGroups && pages.size() == kTargetGroups && slots.size() == kTargetGroups &&
                  cores > 0 && cores <= 8,
              "Target preparation requires four KV groups and 1–8 blocks");
  for (uint32_t g = 0; g < kTargetGroups; ++g) {
    check(tables[g], at::kInt);
    check(slots[g], at::kInt);
    TORCH_CHECK(tables[g].dim() == 2 && tables[g].size(0) == kTargetRows &&
                    tables[g].size(1) > 0 && tables[g].size(1) <= 65536 &&
                    pages[g] > 0 && pages[g] <= std::numeric_limits<int32_t>::max() &&
                    slots[g].sizes() == ids.sizes(),
                "Invalid Target KV table, page size, or slot mapping");
  }
}

void prepare_target(const at::Tensor& headers, const at::Tensor& drafts, at::TensorList tables,
                    at::IntArrayRef pages, const at::Tensor& ids, const at::Tensor& positions,
                    const at::Tensor& lengths, at::TensorList slots, int64_t cores) {
  check_target(headers, drafts, tables, pages, ids, positions, lengths, slots, cores);
  TORCH_CHECK(headers.device().type() == c10::DeviceType::PrivateUse1, "NPU tensors required");
  const c10_npu::OptionalNPUGuard guard(headers.device());
  const auto result = aclrtlaunch_dflash_310p_prepare_target(
      static_cast<uint32_t>(cores), c10_npu::getCurrentNPUStream().stream(),
      headers.data_ptr(), drafts.data_ptr(), tables[0].data_ptr(), tables[1].data_ptr(), tables[2].data_ptr(),
      tables[3].data_ptr(), ids.data_ptr(), positions.data_ptr(), lengths.data_ptr(),
      slots[0].data_ptr(), slots[1].data_ptr(), slots[2].data_ptr(), slots[3].data_ptr(),
      static_cast<uint32_t>(tables[0].size(1)), static_cast<uint32_t>(tables[1].size(1)),
      static_cast<uint32_t>(tables[2].size(1)), static_cast<uint32_t>(tables[3].size(1)),
      static_cast<int32_t>(pages[0]), static_cast<int32_t>(pages[1]),
      static_cast<int32_t>(pages[2]), static_cast<int32_t>(pages[3]));
  TORCH_CHECK(result == ACL_SUCCESS, "DFlash Target preparation launch failed: ", result);
}

void check_patch_draft_ids(const at::Tensor& candidates, const at::Tensor& tiles,
                           const at::Tensor& ids, int64_t cores) {
  constexpr auto max_index = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(candidates.scalar_type() == at::kLong && candidates.numel() > 0 &&
                   candidates.numel() <= max_index / 2 && tiles.scalar_type() == at::kInt &&
                   tiles.dim() == 2 && tiles.size(1) == 2 * kDmaLanes &&
                   tiles.numel() > 0 && tiles.numel() <= max_index &&
                   ids.scalar_type() == at::kInt && ids.dim() == 1 &&
                   ids.numel() >= kDmaLanes && ids.numel() <= max_index &&
                   cores >= 1 && cores <= 8,
              "Invalid DFlash candidate, tile descriptor, ID buffer, or block count");
  for (const auto& tensor : {candidates, tiles, ids}) {
    TORCH_CHECK(tensor.device() == ids.device() && tensor.is_contiguous() &&
                    tensor.storage_offset() % (32 / tensor.element_size()) == 0,
                "DFlash candidate scatter requires same-device contiguous 32B-aligned buffers");
  }
}

void patch_draft_ids(const at::Tensor& candidates, const at::Tensor& tiles, const at::Tensor& ids, int64_t cores) {
  check_patch_draft_ids(candidates, tiles, ids, cores);
  TORCH_CHECK(ids.device().type() == c10::DeviceType::PrivateUse1 &&
                  !ids.is_alias_of(candidates) && !ids.is_alias_of(tiles),
              "DFlash candidate scatter requires disjoint NPU output");
  for (const auto& tensor : {candidates, tiles, ids}) {
    TORCH_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 32 == 0,
                "DFlash candidate scatter buffers must be 32B aligned");
  }
  const c10_npu::OptionalNPUGuard guard(ids.device());
  const auto result = aclrtlaunch_dflash_310p_patch_draft_ids(
      static_cast<uint32_t>(cores), c10_npu::getCurrentNPUStream().stream(),
      candidates.data_ptr(), tiles.data_ptr(), ids.data_ptr(), static_cast<uint32_t>(candidates.numel()),
      static_cast<uint32_t>(tiles.size(0)), static_cast<uint32_t>(ids.numel()));
  TORCH_CHECK(result == ACL_SUCCESS, "DFlash candidate scatter launch failed: ", result);
}

void check_text_mrope(const at::Tensor& cache, const at::Tensor& positions,
                      const at::Tensor& cos, const at::Tensor& sin, int64_t cores) {
  constexpr auto max_rows = std::numeric_limits<int32_t>::max() / kTextMropeWidth;
  const auto rows = positions.numel();
  TORCH_CHECK(cache.dim() == 2 && cache.size(0) > 0 && cache.size(0) <= max_rows &&
                  cache.size(1) == kTextMropeWidth && positions.dim() == 1 &&
                  rows > 0 && rows <= max_rows && rows % kTextMropeTile == 0 &&
                  cos.sizes() == at::IntArrayRef({1, rows, 1, kTextMropeWidth}) &&
                  sin.sizes() == cos.sizes() && cores >= 1 && cores <= 8,
              "Expected aligned FP16 MRoPE-64 cache, int64 positions in multiples of eight and matching outputs");
  TORCH_CHECK(positions.scalar_type() == at::kLong && positions.device() == cache.device() &&
                  positions.is_contiguous() && positions.storage_offset() % 4 == 0,
              "Text MRoPE positions must be 32B aligned and contiguous");
  for (const auto& tensor : {cache, cos, sin}) {
    TORCH_CHECK(tensor.device() == cache.device() && tensor.scalar_type() == at::kHalf &&
                    tensor.is_contiguous() && tensor.storage_offset() % 16 == 0,
                "Text MRoPE cache and outputs must be 32B aligned and contiguous FP16");
  }
}

void text_mrope(const at::Tensor& cache, const at::Tensor& positions,
                const at::Tensor& cos, const at::Tensor& sin, int64_t cores) {
  check_text_mrope(cache, positions, cos, sin, cores);
  TORCH_CHECK(cache.device().type() == c10::DeviceType::PrivateUse1 &&
                  !cos.is_alias_of(sin) && !cos.is_alias_of(cache) && !sin.is_alias_of(cache) &&
                  !cos.is_alias_of(positions) && !sin.is_alias_of(positions),
              "Text MRoPE requires NPU tensors and disjoint outputs");
  using at_npu::native::custom_ops::get_npu_format;
  for (const auto& tensor : {cache, positions, cos, sin}) {
    const auto format = get_npu_format(tensor);
    TORCH_CHECK((format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW) &&
                    reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 32 == 0,
                "Text MRoPE requires 32B aligned ND storage");
  }
  const c10_npu::OptionalNPUGuard guard(cache.device());
  const auto result = aclrtlaunch_dflash_310p_text_mrope(
      static_cast<uint32_t>(cores), c10_npu::getCurrentNPUStream().stream(),
      cache.data_ptr(), positions.data_ptr(), cos.data_ptr(), sin.data_ptr(),
      static_cast<uint32_t>(positions.numel()), static_cast<int32_t>(cache.size(0)));
  TORCH_CHECK(result == ACL_SUCCESS, "DFlash text MRoPE launch failed: ", result);
}

}  // namespace
}  // namespace dflash310

TORCH_LIBRARY(dflash_310p, m) {
  m.def("mask_copy_(Tensor src, Tensor(a!) dst, int cores) -> ()");
  m.def("prepare_(Tensor requests, Tensor positions, Tensor block_tables, Tensor group_info, "
        "Tensor(a!) query, Tensor(b!) context, int spec, int max_model_len, int mask_id, bool from_anchor) -> ()");
  m.def("prepare_sampled_(Tensor sampled, Tensor positions, Tensor block_tables, Tensor group_info, "
        "Tensor(a!) query, Tensor(b!) context, int spec, int max_model_len, int mask_id, int vocab_size) -> ()");
  m.def("prepare_target_(Tensor headers, Tensor drafts, Tensor[] tables, int[] pages, "
        "Tensor(a!) ids, Tensor(b!) positions, Tensor(c!) lengths, Tensor(d!)[] slots, int cores) -> ()");
  m.def("text_mrope_(Tensor cache, Tensor positions, Tensor(a!) cos, Tensor(b!) sin, int cores) -> ()");
  m.def("patch_draft_ids_(Tensor candidates, Tensor tiles, Tensor(a!) ids, int cores) -> ()");
}

TORCH_LIBRARY_IMPL(dflash_310p, PrivateUse1, m) {
  m.impl("mask_copy_", &dflash310::mask_copy);
  m.impl("prepare_", &dflash310::prepare);
  m.impl("prepare_sampled_", &dflash310::prepare_sampled);
  m.impl("prepare_target_", &dflash310::prepare_target);
  m.impl("text_mrope_", &dflash310::text_mrope);
  m.impl("patch_draft_ids_", &dflash310::patch_draft_ids);
}

TORCH_LIBRARY_IMPL(dflash_310p, Meta, m) {
  m.impl("mask_copy_", &dflash310::check_mask_copy);
  m.impl("prepare_", &dflash310::check_requests_layout);
  m.impl("prepare_sampled_", &dflash310::check_sampled_layout);
  m.impl("prepare_target_", &dflash310::check_target);
  m.impl("text_mrope_", &dflash310::check_text_mrope);
  m.impl("patch_draft_ids_", &dflash310::check_patch_draft_ids);
}
