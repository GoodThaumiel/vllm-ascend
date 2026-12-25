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
  auto path = std::filesystem::path(info.dli_fname).parent_path() / "metadata.so";
  auto handle = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
  TORCH_CHECK(handle, dlerror());
  auto fn = reinterpret_cast<Launch>(dlsym(handle, "run"));
  TORCH_CHECK(fn != nullptr);
  return fn;
}

void build(const Tensor& starts, const Tensor& lens, const Tensor& table, const Tensor& mask, const Tensor& req,
           const Tensor& pos, const Tensor& visible, const Tensor& slots, const Tensor& jobs, int64_t block,
           int64_t ring, int64_t cores, int64_t tokens, int64_t mapped) {
  const auto count = starts.numel() - 1;
  TORCH_CHECK(count >= 1 && count <= 64 && tokens >= 1 && tokens <= 16384);
  TORCH_CHECK(cores >= 1 && cores <= 32 && cores <= tokens && tokens <= cores * 512);
  TORCH_CHECK(mapped > 0 && mapped <= tokens);
  TORCH_CHECK(starts.dim() == 1 && lens.dim() == 1 && lens.numel() == count);
  TORCH_CHECK(table.dim() == 2 && table.size(0) >= count && table.size(1) > 0 && table.stride(1) == 1 &&
              table.stride(0) >= table.size(1) && table.stride(0) <= 65536);
  TORCH_CHECK(block > 0 && block <= 65536 && ring >= 0 && ring <= 65536);
  TORCH_CHECK(slots.numel() <= 65536 && jobs.dim() == 2 && jobs.size(1) == 2);
  TORCH_CHECK(jobs.size(0) == (ring ? 0 : (tokens + 3 * count) / 4));
  for (auto t : {&starts, &lens, &table, &mask, &req, &pos, &visible, &slots, &jobs}) {
    TORCH_CHECK(t->device() == starts.device() && t->layout() == at::kStrided);
    TORCH_CHECK(t == &table || t->is_contiguous());
    if (t == &mask) {
      TORCH_CHECK(t->scalar_type() == at::kInt || t->scalar_type() == at::kLong);
    } else {
      TORCH_CHECK(t->scalar_type() == (t == &pos || t == &slots ? at::kLong : at::kInt));
    }
    if (t == &req || t == &pos || t == &visible || t == &slots || t == &mask) {
      TORCH_CHECK(t->dim() == 1 && t->numel() >= tokens);
    }
  }
  const c10::DeviceGuard guard(starts.device());
  static auto launch = resolve();
  auto stream = c10_npu::getCurrentNPUStream(starts.get_device());
  std::array<void*, 9> ptr{starts.data_ptr(), lens.data_ptr(),    table.data_ptr(), mask.data_ptr(), req.data_ptr(),
                           pos.data_ptr(),    visible.data_ptr(), slots.data_ptr(), jobs.data_ptr()};
  std::array<uint32_t, 11> args{
      uint32_t(count),        uint32_t(table.size(1)), uint32_t(table.stride(0)),
      uint32_t(block),        uint32_t(ring),          uint32_t(slots.numel()),
      uint32_t(jobs.size(0)), uint32_t(cores),         uint32_t(mask.scalar_type() == at::kLong),
      uint32_t(tokens),       uint32_t(mapped)};
  at_npu::native::OpCommand::RunOpApiV2("QsaDecode", [=]() mutable {
    launch(stream.stream(false), ptr.data(), args.data());
    return 0;
  });
}
}  // namespace
TORCH_LIBRARY(q4_metadata_wide, m) {
  m.def(
      "build_wide(Tensor starts, Tensor lens, Tensor table, Tensor mask, Tensor(a!) req, Tensor(b!) pos, "
      "Tensor(c!) visible, Tensor(d!) slots, Tensor(e!) jobs, int block, int ring, int cores, int tokens, int mapped) "
      "-> ()");
  m.impl("build_wide", c10::DispatchKey::PrivateUse1, TORCH_FN(build));
}
