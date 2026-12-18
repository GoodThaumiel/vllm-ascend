// SPDX-License-Identifier: Apache-2.0
#include <ATen/ops/empty.h>
#include <acl/acl.h>
#include <torch/library.h>
#include <torch_npu/csrc/aten/CustomFunctions.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <algorithm>
#include <cmath>
#include "aclrtlaunch_q4_310p_direct.h"
#include "aclrtlaunch_q4_310p_combine_norm.h"
#include "aclrtlaunch_q4_310p_combine.h"
#include "aclrtlaunch_q4_310p_group_norm.h"
#include "aclrtlaunch_q4_310p_affine.h"
#include "aclrtlaunch_q4_310p_square.h"
#include "aclrtlaunch_q4_310p_product.h"
#include "aclrtlaunch_q4_310p_ple_gate.h"
#include "aclrtlaunch_q4_310p_gate_mix.h"
#include "aclrtlaunch_q4_310p_hc_silu.h"
#include "aclrtlaunch_q4_310p_index_rope.h"
#include "aclrtlaunch_q4_310p_pack_pages.h"
#include "aclrtlaunch_q4_310p_sparse_mask.h"
#include "aclrtlaunch_q4_310p_index_dot.h"
#include "aclrtlaunch_q4_310p_ple_conv.h"
#include "aclrtlaunch_q4_310p_ple_batch.h"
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

at::Tensor ProjectGate(const at::Tensor& x, const at::Tensor& low, const at::Tensor& w, bool packed, int64_t mode)
{
    Check(x, x, 8192);
    Check(x, low, 256);
    TORCH_CHECK(mode == 0 || (packed && (mode == 1 || mode == 2)), "invalid HC projection mode");
    TORCH_CHECK(!packed || x.size(0) <= 65535, "packed stride exceeds DMA range");
    TORCH_CHECK(Plain(x) && Plain(low) && w.device() == x.device() && w.scalar_type() == at::kHalf &&
                w.dim() == 2 && w.size(0) == 8192 && w.size(1) == 256 && w.storage_offset() == 0 &&
                w.is_contiguous() && at_npu::native::custom_ops::get_npu_format(w) == ACL_FORMAT_FRACTAL_NZ,
                "expected plain HC inputs and FP16 NZ [8192,256] weight");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto out = at::empty({x.size(0), 2048}, x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_project_gate(
        8, stream, x.data_ptr(), low.data_ptr(), w.data_ptr(), out.data_ptr(), x.size(0), packed, mode);
    TORCH_CHECK(status == ACL_SUCCESS, "HC project_gate launch failed: ", status);
    return out;
}

at::Tensor HcSilu(const at::Tensor& x, bool packed, bool negative)
{
    Check(x, x, 272);
    TORCH_CHECK(!negative || packed, "negative activation requires packed layout");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto out = at::empty({x.size(0), 256}, x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_hc_silu(
        std::min<int64_t>(8, x.size(0)), stream, x.data_ptr(), out.data_ptr(), x.size(0), packed, negative);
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

void CheckInjection(const at::Tensor& x, const at::Tensor& block, const at::Tensor& inj)
{
    Check(x, x, 8192);
    Check(x, block, 2048);
    TORCH_CHECK(inj.device() == x.device() && inj.scalar_type() == at::kHalf &&
                inj.dim() == 2 && inj.size(0) == x.size(0) && inj.size(1) == 4 &&
                inj.stride(0) == 272 && inj.stride(1) == 1 && inj.storage_offset() % 16 == 0 &&
                inj.storage().nbytes() / 2 >= static_cast<size_t>(
                    inj.storage_offset() + (x.size(0) - 1) * 272 + 16),
                "expected injection view of padded [T,272] projection");
    TORCH_CHECK(Plain(x) && Plain(block) && Plain(inj), "expected plain residual inputs");
}

at::Tensor GroupNorm(const at::Tensor& x, const at::Tensor& gamma, double epsilon)
{
    Check(x, x, 8192);
    TORCH_CHECK(gamma.device() == x.device() && gamma.scalar_type() == at::kHalf &&
                gamma.is_contiguous() && gamma.storage_offset() % 16 == 0 && gamma.numel() == 8192 &&
                std::isfinite(epsilon) && epsilon > 0 && Plain(x) && Plain(gamma), "invalid grouped RMSNorm");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_group_norm(
        std::min<int64_t>(8, x.size(0)), stream, x.data_ptr(), gamma.data_ptr(), y.data_ptr(),
        x.size(0), static_cast<float>(epsilon));
    TORCH_CHECK(status == ACL_SUCCESS, "group_norm launch failed: ", status);
    return y;
}

at::Tensor Square(const at::Tensor& x)
{
    Check(x, x, 8192);
    TORCH_CHECK(Plain(x), "expected plain HC input");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options().dtype(at::kFloat));
    const auto status = aclrtlaunch_q4_310p_square(
        std::min<int64_t>(8, x.size(0)), c10_npu::getCurrentNPUStream().stream(),
        x.data_ptr(), y.data_ptr(), x.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "HC square launch failed: ", status);
    return y;
}

at::Tensor Product(const at::Tensor& x, const at::Tensor& other)
{
    Check(x, x, 8192);
    Check(x, other, 8192);
    TORCH_CHECK(Plain(x) && Plain(other), "expected plain PLE inputs");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options().dtype(at::kFloat));
    const auto status = aclrtlaunch_q4_310p_product(
        8, c10_npu::getCurrentNPUStream().stream(), x.data_ptr(), other.data_ptr(), y.data_ptr(), x.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "PLE product launch failed: ", status);
    return y;
}

at::Tensor PleGate(const at::Tensor& x, const at::Tensor& factors)
{
    Check(x, x, 2048);
    TORCH_CHECK(factors.device() == x.device() && factors.scalar_type() == at::kFloat &&
                factors.dim() == 2 && factors.size(0) == x.size(0) && factors.size(1) == 8 &&
                factors.is_contiguous() && factors.storage_offset() % 8 == 0 && Plain(factors) && Plain(x),
                "invalid PLE scales");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = at::empty({x.size(0), 8192}, x.options());
    const auto status = aclrtlaunch_q4_310p_ple_gate(
        8, c10_npu::getCurrentNPUStream().stream(), x.data_ptr(), factors.data_ptr(), y.data_ptr(), x.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "PLE gate launch failed: ", status);
    return y;
}

at::Tensor Affine(const at::Tensor& x, const at::Tensor& gamma, const at::Tensor& inverse)
{
    Check(x, x, 8192);
    TORCH_CHECK(gamma.device() == x.device() && gamma.scalar_type() == at::kHalf &&
                gamma.is_contiguous() && gamma.storage_offset() % 16 == 0 && gamma.numel() == 8192 &&
                Plain(x) && Plain(gamma), "invalid grouped affine");
    TORCH_CHECK(inverse.device() == x.device() && inverse.scalar_type() == at::kFloat &&
                inverse.dim() == 2 && inverse.size(0) == x.size(0) && inverse.size(1) == 8 &&
                inverse.is_contiguous() && inverse.storage_offset() % 8 == 0 && Plain(inverse),
                "invalid grouped inverse RMS");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options());
    const auto status = aclrtlaunch_q4_310p_affine(
        std::min<int64_t>(8, x.size(0)), c10_npu::getCurrentNPUStream().stream(),
        x.data_ptr(), gamma.data_ptr(), inverse.data_ptr(), y.data_ptr(), x.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "affine launch failed: ", status);
    return y;
}

at::Tensor Combine(const at::Tensor& x, const at::Tensor& block, const at::Tensor& inj)
{
    CheckInjection(x, block, inj);
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options());
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    const auto status = aclrtlaunch_q4_310p_combine(
        std::min<int64_t>(8, x.size(0)), stream, x.data_ptr(), block.data_ptr(), inj.data_ptr(),
        y.data_ptr(), x.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "combine launch failed: ", status);
    return y;
}

std::tuple<at::Tensor, at::Tensor> CombineNorm(
    const at::Tensor& x, const at::Tensor& block, const at::Tensor& inj,
    const at::Tensor& gamma, double epsilon, int64_t padded)
{
    CheckInjection(x, block, inj);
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

at::Tensor PleBatch(const at::Tensor& x, const at::Tensor& gated, const at::Tensor& w,
                    at::Tensor history, const at::Tensor& meta)
{
    Check(x, x, 8192);
    Check(x, gated, 8192);
    Check(w, w, 8192);
    TORCH_CHECK(Plain(x) && Plain(gated) && Plain(w) && w.size(0) == 4 && w.device() == x.device(),
                "expected ND inputs and [4,8192] taps");
    TORCH_CHECK(history.device() == x.device() && Plain(history) && history.dim() == 3 &&
                history.is_contiguous() && history.scalar_type() == at::kHalf && history.storage_offset() % 16 == 0 &&
                history.size(0) > 0 && history.size(0) < 32768 && history.size(1) == 9 && history.size(2) == 8192,
                "expected aligned FP16 PLE history");
    TORCH_CHECK(meta.device() == x.device() && Plain(meta) && meta.dim() == 2 && meta.size(0) > 0 &&
                meta.size(0) <= 64 && meta.size(1) == 8 && meta.scalar_type() == at::kInt &&
                meta.is_contiguous() && meta.storage_offset() % 8 == 0, "invalid PLE row descriptors");
    const c10_npu::OptionalNPUGuard guard(x.device());
    auto out = at::empty_like(x);
    const auto status = aclrtlaunch_q4_310p_ple_batch(
        8, c10_npu::getCurrentNPUStream().stream(), x.data_ptr(), gated.data_ptr(), w.data_ptr(),
        history.data_ptr(), meta.data_ptr(), out.data_ptr(), x.size(0), history.size(0), meta.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "PLE batch launch failed: ", status);
    return out;
}

at::Tensor IndexDot(const at::Tensor& q, const at::Tensor& keys, const at::Tensor& slots)
{
    Check(q, q, 512);
    TORCH_CHECK(q.size(0) <= 64 && q.size(0) % 8 == 0 && Plain(q) &&
                keys.device() == q.device() && keys.scalar_type() == at::kHalf &&
                keys.dim() == 3 && keys.size(0) > 0 && keys.size(0) <= 1024 &&
                keys.size(1) == 1050 && keys.size(2) == 128 && keys.storage_offset() % 16 == 0 &&
                keys.is_contiguous() && Plain(keys), "invalid QSA keys");
    TORCH_CHECK(slots.device() == q.device() && slots.scalar_type() == at::kLong &&
                slots.dim() == 1 && slots.size(0) == q.size(0) && slots.is_contiguous() &&
                slots.storage_offset() % 4 == 0 && Plain(slots), "invalid QSA slots");
    const c10_npu::OptionalNPUGuard guard(q.device());
    auto out = at::empty({q.size(0), 4, 1056}, q.options());
    const auto status = aclrtlaunch_q4_310p_index_dot(
        8, c10_npu::getCurrentNPUStream().stream(), q.data_ptr(), keys.data_ptr(), slots.data_ptr(),
        out.data_ptr(), q.size(0), keys.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "QSA dot launch failed: ", status);
    return out.narrow(2, 0, 1050);
}

void SparseMask(const at::Tensor& groups, const at::Tensor& layout, at::Tensor out)
{
    TORCH_CHECK(groups.is_privateuseone() && groups.scalar_type() == at::kInt && groups.dim() == 2 &&
                groups.size(1) == 512 && groups.size(0) > 0 && groups.is_contiguous() && Plain(groups) &&
                groups.storage_offset() % 8 == 0, "expected int32 QSA selections");
    TORCH_CHECK(layout.device() == groups.device() && layout.scalar_type() == at::kInt &&
                layout.dim() == 2 && layout.size(1) == 2 && layout.size(0) >= groups.size(0) &&
                layout.size(0) <= 8192 && layout.size(0) % 16 == 0 && layout.is_contiguous() && Plain(layout) &&
                layout.storage_offset() % 8 == 0, "invalid QSA row layout");
    TORCH_CHECK(out.device() == groups.device() && out.scalar_type() == at::kHalf &&
                out.dim() == 4 && out.size(0) == 1 && out.size(1) > 0 && out.size(1) <= 512 &&
                out.size(2) == layout.size(0) && out.size(3) == 16 && out.is_contiguous() &&
                out.storage_offset() == 0 && !out.is_alias_of(groups) && !out.is_alias_of(layout) &&
                at_npu::native::custom_ops::get_npu_format(out) == ACL_FORMAT_FRACTAL_NZ, "invalid NZ QSA mask");
    const c10_npu::OptionalNPUGuard guard(out.device());
    const auto status = aclrtlaunch_q4_310p_sparse_mask(
        8, c10_npu::getCurrentNPUStream().stream(), groups.data_ptr(), layout.data_ptr(), out.data_ptr(),
        layout.size(0), out.size(1) * 16, groups.size(0));
    TORCH_CHECK(status == ACL_SUCCESS, "QSA mask launch failed: ", status);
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
at::Tensor Direct(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &ids,
                  const at::Tensor &meta)
{
    Check(q, q, 2048);
    TORCH_CHECK(q.size(0) <= 64 && Plain(q), "QSA queries");
    for (const auto *x : {&k, &v}) {
        TORCH_CHECK(x->dim() == 4 && x->size(0) > 0 && x->size(0) < (1 << 18) && x->size(1) == 16 &&
                        x->size(2) == 64 && x->size(3) == 16 && x->scalar_type() == at::kHalf &&
                        x->device() == q.device() && x->is_contiguous() && x->storage_offset() % 16 == 0 &&
                        at_npu::native::custom_ops::get_npu_format(*x) == ACL_FORMAT_FRACTAL_NZ,
                    "invalid QSA cache");
    }
    for (const auto *x : {&ids, &meta}) {
        TORCH_CHECK(x->dim() == 2 && x->size(0) == q.size(0) && x->device() == q.device() && x->is_contiguous() &&
                        x->scalar_type() == at::kInt && x->storage_offset() % 8 == 0 && Plain(*x),
                    "invalid QSA ids");
    }
    TORCH_CHECK(k.size(0) == v.size(0) && ids.size(1) == 512 && meta.size(1) >= 8 && meta.size(1) <= 256 &&
                    meta.size(1) % 8 == 0,
                "invalid QSA geometry");
    const c10_npu::OptionalNPUGuard guard(q.device());
    auto y = at::empty(q.sizes(), q.options());
    const auto status = aclrtlaunch_q4_310p_direct(8, c10_npu::getCurrentNPUStream().stream(), q.data_ptr(),
                                                   k.data_ptr(), v.data_ptr(), ids.data_ptr(), meta.data_ptr(),
                                                   y.data_ptr(), q.size(0), k.size(0), meta.size(1));
    TORCH_CHECK(status == ACL_SUCCESS, "QSA direct launch failed: ", status);
    return y;
}
} // namespace

TORCH_LIBRARY(qwen4_310p, m) {
    m.def("direct(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor meta) -> Tensor");
    m.def("index_dot(Tensor q, Tensor keys, Tensor slots) -> Tensor");
    m.def("sparse_mask(Tensor groups, Tensor layout, Tensor(a!) out) -> ()");
    m.def("pack_pages(Tensor key, Tensor value, Tensor ids, Tensor(a!) out_k, Tensor(b!) out_v, Tensor? meta=None) -> ()");
    m.def("index_rope(Tensor x, Tensor cache) -> Tensor");
    m.def("project_gate(Tensor x, Tensor low, Tensor weight, bool packed=False, int mode=0) -> Tensor");
    m.def("hc_silu(Tensor projected, bool packed=False, bool negative=False) -> Tensor");
    m.def("ple_batch(Tensor x, Tensor gated, Tensor w, Tensor(a!) history, Tensor meta) -> Tensor");
    m.def("ple_conv(Tensor x, Tensor weight, bool decode=False) -> Tensor");
    m.def("group_norm(Tensor x, Tensor gamma, float eps) -> Tensor");
    m.def("combine(Tensor x, Tensor block, Tensor injection) -> Tensor");
    m.def("product(Tensor x, Tensor other) -> Tensor");
    m.def("ple_gate(Tensor x, Tensor factors) -> Tensor");
    m.def("square(Tensor x) -> Tensor");
    m.def("affine(Tensor x, Tensor gamma, Tensor inverse) -> Tensor");
    m.def("combine_norm(Tensor x, Tensor block, Tensor injection, Tensor gamma, float eps, int padded=0) -> (Tensor, Tensor)");
    m.def("gate_mix(Tensor x, Tensor gate, int width) -> Tensor");
}
TORCH_LIBRARY_IMPL(qwen4_310p, PrivateUse1, m) {
    m.impl("direct", Direct);
    m.impl("index_dot", IndexDot);
    m.impl("sparse_mask", SparseMask);
    m.impl("pack_pages", PackPages);
    m.impl("index_rope", IndexRope);
    m.impl("project_gate", ProjectGate);
    m.impl("hc_silu", HcSilu);
    m.impl("ple_batch", PleBatch);
    m.impl("ple_conv", PleConv);
    m.impl("group_norm", GroupNorm);
    m.impl("combine", Combine);
    m.impl("product", Product);
    m.impl("ple_gate", PleGate);
    m.impl("square", Square);
    m.impl("affine", Affine);
    m.impl("combine_norm", CombineNorm);
    m.impl("gate_mix", GateMix);
}
