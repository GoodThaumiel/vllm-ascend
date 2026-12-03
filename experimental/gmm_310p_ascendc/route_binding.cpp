// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <ATen/ops/empty_like.h>
#include <acl/acl.h>
#include <tiling/platform/platform_ascendc.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <optional>
#include <tuple>

#include "aclrtlaunch_prefill_310p_route_histogram.h"
#include "aclrtlaunch_prefill_310p_route_merge_maps.h"
#include "aclrtlaunch_prefill_310p_route_scatter.h"
#include "aclrtlaunch_prefill_310p_route_scatter_maps.h"
#include "route_geometry.h"

using namespace prefill_route;

namespace {
template <bool MakeMaps>
std::tuple<at::Tensor, at::Tensor, at::Tensor, std::optional<at::Tensor>> stable_route(
    const at::Tensor& ids, int64_t requested)
{
    TORCH_CHECK(ids.dim() == 2 && ids.size(1) == TOP_K && ids.size(0) > 0 && ids.size(0) <= MAX_TOKENS &&
                    ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.storage_offset() % TOP_K == 0,
                "expected 32-byte aligned contiguous int32 expert IDs [tokens<=8192, 8]");
    TORCH_CHECK(requested >= 0 && requested <= MAX_TOKENS, "invalid core limit");
    const c10_npu::OptionalNPUGuard guard(ids.device());
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr && platform->GetCoreNumAiv() > 0, "could not query vector cores");
    uint32_t blocks = std::min<uint32_t>(platform->GetCoreNumAiv(), ids.size(0));
    if (requested > 0) {
        blocks = std::min<uint32_t>(blocks, requested);
    }
    auto hist = at::empty({blocks, EXPERTS}, ids.options());
    auto reverse = at::empty({ids.numel()}, ids.options());
    auto groups = at::empty({EXPERTS}, ids.options());
    auto status = at::empty({blocks, STATUS_STRIDE}, ids.options());
    std::optional<at::Tensor> forward;
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    auto code = aclrtlaunch_prefill_310p_route_histogram(
        blocks, stream, ids.data_ptr(), hist.data_ptr(), status.data_ptr(), ids.size(0));
    TORCH_CHECK(code == ACL_SUCCESS, "310P route histogram launch failed: ", code);
    if (MakeMaps && ids.size(0) <= blocks * MAX_MAP_SHARD_TOKENS) {
        auto shards = at::empty_like(reverse);
        forward = at::empty_like(reverse);
        code = aclrtlaunch_prefill_310p_route_scatter_maps(
            blocks, stream, ids.data_ptr(), hist.data_ptr(), reverse.data_ptr(), groups.data_ptr(),
            shards.data_ptr(), ids.size(0));
        TORCH_CHECK(code == ACL_SUCCESS, "310P route scatter maps launch failed: ", code);
        code = aclrtlaunch_prefill_310p_route_merge_maps(
            blocks, stream, hist.data_ptr(), shards.data_ptr(), forward->data_ptr(), ids.size(0));
        TORCH_CHECK(code == ACL_SUCCESS, "310P route merge maps launch failed: ", code);
    } else {
        code = aclrtlaunch_prefill_310p_route_scatter(
            blocks, stream, ids.data_ptr(), hist.data_ptr(), reverse.data_ptr(), groups.data_ptr(), ids.size(0));
        TORCH_CHECK(code == ACL_SUCCESS, "310P route reverse launch failed: ", code);
    }
    return {reverse, groups, status, forward};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> stable_reverse(const at::Tensor& ids, int64_t requested)
{
    auto [reverse, groups, status, forward] = stable_route<false>(ids, requested);
    return {reverse, groups, status};
}
} // namespace

TORCH_LIBRARY(prefill_310p_route, m)
{
    m.def("stable_reverse(Tensor ids, int cores=0) -> (Tensor, Tensor, Tensor)");
    m.def("stable_maps(Tensor ids, int cores=0) -> (Tensor, Tensor, Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(prefill_310p_route, PrivateUse1, m)
{
    m.impl("stable_reverse", &stable_reverse);
    m.impl("stable_maps", &stable_route<true>);
}
