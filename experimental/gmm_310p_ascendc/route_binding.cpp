// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <acl/acl.h>
#include <tiling/platform/platform_ascendc.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <tuple>

#include "aclrtlaunch_prefill_310p_route_histogram.h"
#include "aclrtlaunch_prefill_310p_route_scatter.h"
#include "route_geometry.h"

using namespace prefill_route;

namespace {
std::tuple<at::Tensor, at::Tensor, at::Tensor> stable_reverse(const at::Tensor& ids, int64_t requested)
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
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    auto code = aclrtlaunch_prefill_310p_route_histogram(
        blocks, stream, ids.data_ptr(), hist.data_ptr(), status.data_ptr(), ids.size(0));
    TORCH_CHECK(code == ACL_SUCCESS, "310P route histogram launch failed: ", code);
    code = aclrtlaunch_prefill_310p_route_scatter(
        blocks, stream, ids.data_ptr(), hist.data_ptr(), reverse.data_ptr(), groups.data_ptr(), ids.size(0));
    TORCH_CHECK(code == ACL_SUCCESS, "310P route reverse launch failed: ", code);
    return {reverse, groups, status};
}
} // namespace

TORCH_LIBRARY(prefill_310p_route, m)
{
    m.def("stable_reverse(Tensor ids, int cores=0) -> (Tensor, Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(prefill_310p_route, PrivateUse1, m)
{
    m.impl("stable_reverse", &stable_reverse);
}
