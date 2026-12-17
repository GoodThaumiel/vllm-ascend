// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <acl/acl.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <algorithm>
#include <cmath>
#include "aclrtlaunch_q4_310p_combine_norm.h"
#include "aclrtlaunch_q4_310p_gate_mix.h"
#include "aclrtlaunch_q4_310p_hc_silu.h"
#include "aclrtlaunch_q4_310p_index_rope.h"
#include "aclrtlaunch_q4_310p_pack_pages.h"
#include "aclrtlaunch_q4_310p_ple_conv.h"
#include "aclrtlaunch_q4_310p_project_gate.h"

namespace {
bool Plain(const at::Tensor& x)
{
    const auto format = at_npu::native::custom_ops::get_npu_format(x);
    return format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW;
}

void Check(const at::Tensor& x, const at::Tensor& t, int64_t cols)
{
    TORCH_CHECK(t.device() == x.device() && t.is_privateuseone() && t.dim() == 2 &&
                t.size(0) == x.size(0) && t.size(0) > 0 && t.size(0) <= (1 << 18) &&
                t.size(1) == cols && t.scalar_type() == at::kHalf && t.is_contiguous() &&
                t.storage_offset() % 16 == 0, "expected aligned 310P FP16 [T, ", cols, "]");
}

at::Tensor IndexRope(const at::Tensor& x, const at::Tensor& cache)
{
    TORCH_CHECK(x.dim() == 2 && (x.size(1) == 128 || x.size(1) == 512), "expected one or four QSA heads");
    Check(x, x, x.size(1));
    Check(x, cache, 64);
    TORCH_CHECK(Plain(x) && Plain(cache), "expected plain QSA rows");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto out = at::empty(x.sizes(), x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_index_rope(
        std::min<int64_t>(8, x.size(0)), stream, x.data_ptr(), cache.data_ptr(), out.data_ptr(),
        x.size(0), x.size(1) / 128);
    TORCH_CHECK(status == ACL_SUCCESS, "QSA index RoPE launch failed: ", status);
    return out;
}

at::Tensor ProjectGate(const at::Tensor& x, const at::Tensor& low, const at::Tensor& w)
{
    Check(x, x, 8192);
    Check(x, low, 256);
    TORCH_CHECK(Plain(x) && Plain(low) && w.device() == x.device() && w.scalar_type() == at::kHalf &&
                w.dim() == 2 && w.size(0) == 8192 && w.size(1) == 256 && w.storage_offset() == 0 &&
                w.is_contiguous() && at_npu::native::custom_ops::get_npu_format(w) == ACL_FORMAT_FRACTAL_NZ,
                "expected plain HC inputs and FP16 NZ [8192,256] weight");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto out = at::empty({x.size(0), 2048}, x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_project_gate(
        8, stream, x.data_ptr(), low.data_ptr(), w.data_ptr(), out.data_ptr(), x.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "HC project_gate launch failed: ", status);
    return out;
}

at::Tensor HcSilu(const at::Tensor& x)
{
    Check(x, x, 272);
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto out = at::empty({x.size(0), 256}, x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_hc_silu(
        std::min<int64_t>(8, x.size(0)), stream, x.data_ptr(), out.data_ptr(), x.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "HC SiLU launch failed: ", status);
    return out;
}

at::Tensor GateMix(const at::Tensor& x, const at::Tensor& gate, int64_t width)
{
    Check(x, x, 8192);
    Check(x, gate, 8192);
    TORCH_CHECK(width == 256 || width == 512 || width == 2048, "invalid gate stripe");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto out = at::empty({x.size(0), 2048}, x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const uint32_t blocks = std::min<int64_t>(8, x.size(0) * (2048 / width));
    const auto status = aclrtlaunch_q4_310p_gate_mix(
        blocks, stream, x.data_ptr(), gate.data_ptr(), out.data_ptr(), x.size(0), width);
    TORCH_CHECK(status == ACL_SUCCESS, "gate_mix launch failed: ", status);
    return out;
}

std::tuple<at::Tensor, at::Tensor> CombineNorm(
    const at::Tensor& x, const at::Tensor& block, const at::Tensor& inj,
    const at::Tensor& gamma, double epsilon, int64_t padded)
{
    Check(x, x, 8192);
    Check(x, block, 2048);
    TORCH_CHECK(inj.device() == x.device() && inj.scalar_type() == at::kHalf &&
                inj.dim() == 2 && inj.size(0) == x.size(0) && inj.size(1) == 4 &&
                inj.stride(0) == 272 && inj.stride(1) == 1 && inj.storage_offset() % 16 == 0 &&
                inj.storage().nbytes() / 2 >= static_cast<size_t>(
                    inj.storage_offset() + (x.size(0) - 1) * 272 + 16),
                "expected injection view of padded [T,272] projection");
    TORCH_CHECK(gamma.device() == x.device() && gamma.scalar_type() == at::kHalf &&
                gamma.is_contiguous() && gamma.storage_offset() % 16 == 0 && gamma.numel() == 8192 &&
                std::isfinite(epsilon) && epsilon > 0, "invalid HC affine or epsilon");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options());
    if (padded == 0) {
        padded = x.size(0);
    }
    TORCH_CHECK(padded >= x.size(0) && padded <= x.size(0) + 128, "invalid HC temporary row count");
    auto z = at::empty({padded, 8192}, x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_combine_norm(
        std::min<int64_t>(8, x.size(0)), stream, x.data_ptr(), block.data_ptr(), inj.data_ptr(),
        gamma.data_ptr(), y.data_ptr(), z.data_ptr(), x.size(0), inj.stride(0), static_cast<float>(epsilon), padded);
    TORCH_CHECK(status == ACL_SUCCESS, "combine_norm launch failed: ", status);
    return {y, z};
}

at::Tensor PleConv(const at::Tensor& x, const at::Tensor& weight, bool decode)
{
    Check(x, x, 8192);
    Check(weight, weight, 8192);
    TORCH_CHECK(x.size(0) > 9 && weight.size(0) == 4 && weight.device() == x.device(),
                "expected 9 history rows and [4,8192] taps");
    const c10_npu::OptionalNPUGuard guard(x.device());
    TORCH_CHECK(!decode || x.size(0) % 10 == 0, "expected [B*10,8192] independent decode windows");
    const auto rows = decode ? x.size(0) / 10 : x.size(0) - 9;
    auto out = at::empty({rows, 8192}, x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_ple_conv(
        8, stream, x.data_ptr(), weight.data_ptr(), out.data_ptr(), rows, decode ? 10u : 1u);
    TORCH_CHECK(status == ACL_SUCCESS, "ple_conv launch failed: ", status);
    return out;
}
void PackPages(const at::Tensor& key, const at::Tensor& value, const at::Tensor& ids,
               at::Tensor outK, at::Tensor outV, const std::optional<at::Tensor>& meta)
{
    TORCH_CHECK(ids.is_privateuseone() && ids.scalar_type() == at::kInt && ids.dim() == 2 &&
                ids.size(1) == 16 && ids.size(0) > 0 && ids.is_contiguous() && ids.storage_offset() % 8 == 0,
                "expected aligned physical quartet indices");
    const at::Tensor* tensors[] = {&key, &value, &outK, &outV};
    for (const auto* t : tensors) {
        TORCH_CHECK(t->device() == ids.device() && t->scalar_type() == at::kHalf && t->is_contiguous() &&
                    t->storage_offset() % 16 == 0 && t->dim() == 4 && t->size(0) > 0 && t->size(0) < (1 << 18) &&
                    t->size(1) == 16 && t->size(2) == 64 && t->size(3) == 16, "expected 64-token NZ pages");
    }
    int64_t stride = 0;
    int64_t pages = ids.size(0);
    if (meta) {
        stride = meta->size(1);
        TORCH_CHECK(meta->device() == ids.device() && meta->scalar_type() == at::kInt &&
                    meta->dim() == 2 && meta->is_contiguous() && meta->storage_offset() % 8 == 0 &&
                    stride >= 8 && stride <= 256 && stride % 8 == 0 &&
                    meta->size(0) * 32 == pages && !outK.is_alias_of(*meta) && !outV.is_alias_of(*meta),
                    "expected padded QSA block tables with row lengths");
        pages = meta->size(0) * 33;
    }
    TORCH_CHECK(value.size(0) == key.size(0) && outK.size(0) == pages && outV.size(0) == pages,
                "inconsistent page counts");
    TORCH_CHECK(!outK.is_alias_of(outV) && !outK.is_alias_of(key) && !outK.is_alias_of(value) &&
                !outV.is_alias_of(key) && !outV.is_alias_of(value) &&
                !outK.is_alias_of(ids) && !outV.is_alias_of(ids), "compact pages must own separate storage");
    const c10_npu::OptionalNPUGuard guard(key.device());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_pack_pages(
        8, stream, key.data_ptr(), value.data_ptr(), ids.data_ptr(), outK.data_ptr(), outV.data_ptr(),
        meta ? meta->data_ptr() : ids.data_ptr(), pages, key.size(0), stride);
    TORCH_CHECK(status == ACL_SUCCESS, "QSA page packing failed: ", status);
}
} // namespace

TORCH_LIBRARY(qwen4_310p, m) {
    m.def("pack_pages(Tensor key, Tensor value, Tensor ids, Tensor(a!) out_k, Tensor(b!) out_v, Tensor? meta=None) -> ()");
    m.def("index_rope(Tensor x, Tensor cache) -> Tensor");
    m.def("project_gate(Tensor x, Tensor low, Tensor weight) -> Tensor");
    m.def("hc_silu(Tensor projected) -> Tensor");
    m.def("ple_conv(Tensor x, Tensor weight, bool decode=False) -> Tensor");
    m.def("combine_norm(Tensor x, Tensor block, Tensor injection, Tensor gamma, float eps, int padded=0) -> (Tensor, Tensor)");
    m.def("gate_mix(Tensor x, Tensor gate, int width) -> Tensor");
}
TORCH_LIBRARY_IMPL(qwen4_310p, PrivateUse1, m) {
    m.impl("pack_pages", PackPages);
    m.impl("index_rope", IndexRope);
    m.impl("project_gate", ProjectGate);
    m.impl("hc_silu", HcSilu);
    m.impl("ple_conv", PleConv);
    m.impl("combine_norm", CombineNorm);
    m.impl("gate_mix", GateMix);
}
