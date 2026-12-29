// SPDX-License-Identifier: Apache-2.0
#include <array>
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
  auto path = std::filesystem::path(info.dli_fname).parent_path() / "step.so";
  auto handle = dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW);
  TORCH_CHECK(handle, dlerror());
  auto fn = reinterpret_cast<Launch>(dlsym(handle, "run"));
  TORCH_CHECK(fn != nullptr);
  return fn;
}
void submit(std::initializer_list<const Tensor*> tensors, std::array<uint32_t, 5> args) {
  std::array<void*, 12> ptr{};
  int i = 0;
  const auto device = (*tensors.begin())->device();
  for (auto* t : tensors) {
    TORCH_CHECK(t->device() == device && t->device().type() == c10::DeviceType::PrivateUse1);
    TORCH_CHECK(t->is_contiguous() || (i == 0 && args[0] == 2));
    ptr[i++] = t->data_ptr();
  }
  const c10::DeviceGuard guard(device);
  static auto launch = resolve();
  auto stream = c10_npu::getCurrentNPUStream(device.index());
  at_npu::native::OpCommand::RunOpApiV2(args[0] == 3   ? "Q4B4Resolve"
                                        : args[0] == 2 ? "Q4B4VocabBlocks"
                                                       : "Q4B4StepInputs",
                                        [=]() mutable {
                                          launch(stream.stream(false), ptr.data(), args.data());
                                          return 0;
                                        });
}
void expect(const Tensor& t, at::ScalarType type, int64_t len) {
  TORCH_CHECK(t.scalar_type() == type && t.numel() >= len, "wrong type/length ", t.scalar_type(), " ", t.sizes());
}
void prepare(const Tensor& rows, const Tensor& computed, const Tensor& last, const Tensor& drafts, const Tensor& ids,
             const Tensor& pos, const Tensor& lens, const Tensor& pad, const Tensor& expanded, const Tensor& local,
             const Tensor& indices, const Tensor& starts, int64_t padded) {
  auto n = rows.numel();
  TORCH_CHECK(0 < n && n <= padded && padded <= 64);
  expect(rows, at::kLong, n);
  expect(computed, at::kInt, 64);
  expect(last, at::kLong, 64);
  expect(drafts, at::kLong, 192);
  TORCH_CHECK(drafts.dim() == 2 && drafts.size(1) == 3);
  expect(ids, at::kInt, 4 * padded);
  expect(pos, at::kLong, 4 * padded);
  expect(lens, at::kInt, 64);
  expect(pad, at::kBool, 4 * padded);
  expect(expanded, at::kLong, 4 * n);
  expect(local, at::kInt, 4 * n);
  expect(indices, at::kLong, 4 * n);
  expect(starts, at::kInt, 66);
  submit({&rows, &computed, &last, &drafts, &ids, &pos, &lens, &pad, &expanded, &local, &indices, &starts},
         {0, uint32_t(n), uint32_t(padded), 0, 0});
}
void partial(const Tensor& x, const Tensor& parts) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) % 4 == 0 && x.size(0) > 0 && x.size(0) <= 256 &&
              (x.size(1) == 124160 || x.size(1) == 62080 || x.size(1) == 31040) && x.stride(1) == 1);
  TORCH_CHECK(x.stride(0) >= x.size(1) && x.stride(0) <= 524288 && x.stride(0) % 16 == 0);
  TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kBFloat16);
  const auto n = x.size(0) / 4;
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 32 == 0);
  const auto floats = 8 * n * ((x.size(1) + 8191) / 8192);
  expect(parts, at::kFloat, floats);
  TORCH_CHECK(parts.numel() == floats);
  submit({&x, &parts, &parts},
         {2, uint32_t(n), uint32_t(x.size(1)), uint32_t(x.stride(0)), uint32_t(x.scalar_type() == at::kBFloat16)});
}
void finish(const Tensor& pairs, const Tensor& ids, const Tensor& out, const Tensor& num, const Tensor& rej,
            int64_t tp) {
  TORCH_CHECK(tp == 2 || tp == 4 || tp == 8);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(pairs.data_ptr()) % 32 == 0);
  auto n = num.numel();
  TORCH_CHECK(n > 0 && n <= 64 && pairs.numel() == 256 * n);
  expect(pairs, at::kFloat, 256 * n);
  expect(ids, at::kInt, 4 * n);
  expect(out, at::kLong, 4 * n);
  expect(num, at::kInt, n);
  expect(rej, at::kInt, n);
  submit({&pairs, &ids, &out, &num, &rej}, {3, uint32_t(n), uint32_t(tp), 0, 0});
}
}  // namespace
TORCH_LIBRARY(q4_b4_step, m) {
  m.def("partial(Tensor x, Tensor(a!) parts) -> ()");
  m.def("finish(Tensor pairs, Tensor ids, Tensor(a!) out, Tensor(b!) num, Tensor(c!) rej, int tp) -> ()");
  m.impl("partial", c10::DispatchKey::PrivateUse1, TORCH_FN(partial));
  m.impl("finish", c10::DispatchKey::PrivateUse1, TORCH_FN(finish));
  m.def(
      "prepare(Tensor rows, Tensor computed, Tensor last, Tensor drafts, Tensor(a!) ids, Tensor(b!) pos, Tensor(c!) "
      "lens, Tensor(d!) pad, Tensor(e!) expanded, Tensor(f!) local, Tensor(g!) indices, Tensor(h!) starts, int padded) "
      "-> ()");
  m.impl("prepare", c10::DispatchKey::PrivateUse1, TORCH_FN(prepare));
}
