// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <acl/acl.h>
#include <tiling/platform/platform_ascendc.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <algorithm>
#include <tuple>

#include "aclrtlaunch_replayssm_310p_gmm1_exact_prequant.h"
#include "exact_prequant_layout.h"

namespace {
void checkInput(const at::Tensor& x, int64_t coreLimit)
{
    using namespace gmm1_exact;
    TORCH_CHECK(x.sizes() == at::IntArrayRef({kRows, kWidth}) &&
                    x.scalar_type() == at::kHalf && x.is_contiguous() &&
                    x.storage_offset() % kHalfBlock == 0,
                "310P Phase X expects aligned contiguous FP16 input [", kRows, ", ", kWidth, "]");
    TORCH_CHECK(coreLimit >= 0 && coreLimit <= kTileCount, "invalid Phase X core limit");
}

std::tuple<at::Tensor, at::Tensor> prequantMeta(const at::Tensor& x, int64_t coreLimit)
{
    checkInput(x, coreLimit);
    return {at::empty(x.sizes(), x.options().dtype(at::kChar)),
            at::empty({gmm1_exact::kRows}, x.options().dtype(at::kFloat))};
}

std::tuple<at::Tensor, at::Tensor> prequant(const at::Tensor& x, int64_t coreLimit)
{
    using namespace gmm1_exact;
    checkInput(x, coreLimit);
    const c10_npu::OptionalNPUGuard guard(x.device());
    const auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    TORCH_CHECK(platform != nullptr && platform->GetCoreNumAiv() > 0, "could not query vector cores");
    uint64_t ubBytes = 0;
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    TORCH_CHECK(ubBytes >= kScratchBytes, "insufficient UB for 310P Phase X tile");
    const uint32_t maxCores = coreLimit == 0 ? kTileCount : static_cast<uint32_t>(coreLimit);
    const uint32_t cores = std::min<uint32_t>(platform->GetCoreNumAiv(), maxCores);
    auto q = at::empty(x.sizes(), x.options().dtype(at::kChar));
    auto scales = at::empty({kRows}, x.options().dtype(at::kFloat));
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_replayssm_310p_gmm1_exact_prequant(
        cores, stream, x.data_ptr(), q.data_ptr(), scales.data_ptr());
    TORCH_CHECK(status == ACL_SUCCESS, "310P Phase X launch failed: ", status);
    return {q, scales};
}
} // namespace

TORCH_LIBRARY(replayssm_310p_gmm1_exact, m)
{
    m.def("prequant(Tensor x, int core_limit=0) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(replayssm_310p_gmm1_exact, PrivateUse1, m)
{
    m.impl("prequant", &prequant);
}

TORCH_LIBRARY_IMPL(replayssm_310p_gmm1_exact, Meta, m)
{
    m.impl("prequant", &prequantMeta);
}
