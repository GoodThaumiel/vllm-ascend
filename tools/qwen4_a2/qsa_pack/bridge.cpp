// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <dlfcn.h>
#include <filesystem>

namespace {
using at::Tensor;
using Launch = void (*)(void*, void**, uint32_t*);
Launch resolve() {
  Dl_info info{};
  TORCH_CHECK(dladdr(reinterpret_cast<void*>(&resolve), &info));
  auto path = std::filesystem::path(info.dli_fname).parent_path() / "pack.so";
  auto handle = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
  TORCH_CHECK(handle, dlerror());
  auto fn = reinterpret_cast<Launch>(dlsym(handle, "run"));
  TORCH_CHECK(fn != nullptr);
  return fn;
}

// Active cache slots are unique, as required by the original LI store.
// Main KV can be strided views of a fused projection and a paged arena.
void build(const Tensor& groups, const Tensor& pos, const Tensor& lens, const Tensor& req, const Tensor& slots,
           const Tensor& k, const Tensor& v, const Tensor& out, const Tensor& kc, const Tensor& vc, int64_t cores) {
  const int64_t m = groups.size(0);
  TORCH_CHECK(m > 0 && m <= 16384 && cores > 0 && cores <= 48 && cores <= m);
  for (auto* x : {&groups, &pos, &lens, &req, &slots, &k, &v, &out, &kc, &vc}) {
    TORCH_CHECK(x->device().type() == c10::DeviceType::PrivateUse1 && x->device() == groups.device());
    TORCH_CHECK(x->scalar_type() == (x == &pos || (x == &slots && slots.scalar_type() == at::kLong) ? at::kLong
                                     : x == &k || x == &v || x == &kc || x == &vc                   ? at::kBFloat16
                                                                                                    : at::kInt));
  }
  TORCH_CHECK(groups.dim() == 2 && groups.size(1) == 512 && groups.is_contiguous());
  TORCH_CHECK(out.dim() == 2 && out.size(0) == m && out.size(1) == 515 && out.is_contiguous());
  TORCH_CHECK(lens.dim() == 1 && lens.is_contiguous() && lens.numel() >= 1 && lens.numel() <= 64);
  for (auto* x : {&pos, &slots, &req}) TORCH_CHECK(x->dim() == 1 && x->is_contiguous() && x->size(0) == m);
  for (auto* x : {&k, &v})
    TORCH_CHECK(x->dim() == 2 && x->size(0) == m && x->size(1) == 256 && x->stride(1) == 1 && x->stride(0) >= 256 &&
                x->stride(0) <= 32768);
  for (auto* x : {&kc, &vc})
    TORCH_CHECK(x->dim() == 4 && x->size(2) == 1 && x->size(3) == 256 && x->stride(3) == 1 && x->size(0) > 0 &&
                x->size(0) <= 1048576 && x->size(1) > 0 && x->size(1) <= 16384 && x->stride(1) >= 256 &&
                x->stride(1) <= 32768 && x->stride(0) >= x->stride(1) * x->size(1) && x->stride(0) <= INT32_MAX);
  TORCH_CHECK(kc.sizes() == vc.sizes() && kc.stride(0) == vc.stride(0) && kc.stride(1) == vc.stride(1));
  const c10::DeviceGuard guard(groups.device());
  static auto launch = resolve();
  auto stream = c10_npu::getCurrentNPUStream(groups.get_device());
  std::array<void*, 10> ptr{groups.data_ptr(), pos.data_ptr(), lens.data_ptr(), req.data_ptr(), slots.data_ptr(),
                            k.data_ptr(),      v.data_ptr(),   out.data_ptr(),  kc.data_ptr(),  vc.data_ptr()};
  std::array<uint32_t, 10> args{uint32_t(m),
                                uint32_t(lens.numel()),
                                uint32_t(k.stride(0)),
                                uint32_t(v.stride(0)),
                                uint32_t(kc.size(0)),
                                uint32_t(kc.size(1)),
                                uint32_t(kc.stride(0)),
                                uint32_t(kc.stride(1)),
                                uint32_t(cores),
                                uint32_t(slots.scalar_type() == at::kInt)};
  at_npu::native::OpCommand::RunOpApiV2("QsaPack", [=]() mutable {
    launch(stream.stream(false), ptr.data(), args.data());
    return 0;
  });
}
}  // namespace
TORCH_LIBRARY(q4_pack, m) {
  m.def(
      "store(Tensor groups, Tensor pos, Tensor lens, Tensor req, Tensor slots, Tensor k, Tensor v, "
      "Tensor(a!) out, Tensor(b!) kc, Tensor(c!) vc, int cores) -> ()");
  m.impl("store", c10::DispatchKey::PrivateUse1, TORCH_FN(build));
}
