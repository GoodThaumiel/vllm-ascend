# 310P 算子源码索引

下面的代码取自预编译库 manifest 标注的 [2bd0efc0c](https://github.com/GoodThaumiel/vllm-ascend/tree/2bd0efc0cfbc353936e5d6d3c267e3aaabf76734)。保留 310P 算子工程的源码、CMake 和需要的生成脚本。构建选项见 [mixed192-serve 构建脚本](scripts/build_310p_dflash_ops.sh)。独立库文件在 [native](../native/vllm_ascend/_310p/_operator_libs) 中，校验值见 [manifest](../native/vllm_ascend/_310p/_operator_libs/manifest.json)。

| 功能 | 主要源码 |
|---|---|
| DFlash 输入准备、draft ID、位置编码和 mask | [dflash_310p_ascendc/kernels](experimental/dflash_310p_ascendc/kernels) |
| Grouped RGDR | [rgdr_cube_grouped_fp16.cpp](experimental/rgdr_v310_ablation/kernels/rgdr_cube_grouped_fp16.cpp) |
| Compute WY | [compute_wy_kernel.h](experimental/chunk_gdr_310p_ascendc/kernels/arch20/compute_wy_kernel.h) |
| Conv1D、Q Norm、Hidden Norm、Gated Norm | [chunk_gdr_310p_ascendc](experimental/chunk_gdr_310p_ascendc) |
| GMM1/2、路由、预量化 | [prefill_paths.h](experimental/gmm_310p_ascendc/prefill_paths.h)、[prepare.py](experimental/gmm_310p_ascendc/prepare.py)、[route_kernel.cpp](experimental/gmm_310p_ascendc/route_kernel.cpp)、[exact_prequant_kernel.cpp](experimental/gmm_310p_ascendc/exact_prequant_kernel.cpp) |
| ReplaySSM verify、compact、cursor | [replayssm_sd_310p_ascendc/kernels](experimental/replayssm_sd_310p_ascendc/kernels) |
| 原生 GDN H/O 迁移 | [chunk_gated_delta_rule_fwd_h](csrc/moe/chunk_gated_delta_rule_fwd_h)、[chunk_fwd_o](csrc/moe/chunk_fwd_o)、[Torch 绑定增量](csrc/torch_binding.cpp.patch)、[Meta 增量](csrc/torch_binding_meta.cpp.patch)、[构建增量](csrc/build_aclnn.sh.patch) |

这份源码用于审查。三个 csrc 补丁只取 310P 的 H/O 部分，排除了 910B 的注册。完整编译仍需匹配的基础仓库和 CANN 9.2.1 工具链，GMM 还会从 CANN 读取源文件。pip 直接加载预编译库，本次没有从这些源码重建内核。
