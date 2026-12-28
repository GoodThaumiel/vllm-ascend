# 310P 算子源码索引

算子来自 [2bd0efc0c](https://github.com/GoodThaumiel/vllm-ascend/tree/2bd0efc0cfbc353936e5d6d3c267e3aaabf76734)。在补丁根目录执行 `pip install .` 时，[构建入口](scripts/build_native.sh) 会先生成框架扩展和 ACLNN 算子包，再调用 [mixed192-serve 构建脚本](scripts/build_310p_dflash_ops.sh) 编译独立工程。构建入口只在临时目录使用。

| 功能 | 主要源码 |
|---|---|
| DFlash 输入准备、draft ID、位置编码和 mask | [dflash_310p_ascendc/kernels](experimental/dflash_310p_ascendc/kernels) |
| Grouped RGDR | [rgdr_cube_grouped_fp16.cpp](experimental/rgdr_v310_ablation/kernels/rgdr_cube_grouped_fp16.cpp) |
| Compute WY | [compute_wy_kernel.h](experimental/chunk_gdr_310p_ascendc/kernels/arch20/compute_wy_kernel.h) |
| Conv1D、Q Norm、Hidden Norm、Gated Norm | [chunk_gdr_310p_ascendc](experimental/chunk_gdr_310p_ascendc) |
| GMM1/2、路由、预量化 | [prefill_paths.h](experimental/gmm_310p_ascendc/prefill_paths.h)、[prepare.py](experimental/gmm_310p_ascendc/prepare.py)、[route_kernel.cpp](experimental/gmm_310p_ascendc/route_kernel.cpp)、[exact_prequant_kernel.cpp](experimental/gmm_310p_ascendc/exact_prequant_kernel.cpp) |
| ReplaySSM verify、compact、cursor | [replayssm_sd_310p_ascendc/kernels](experimental/replayssm_sd_310p_ascendc/kernels) |
| 原生 GDN H/O 迁移 | [chunk_gated_delta_rule_fwd_h](csrc/moe/chunk_gated_delta_rule_fwd_h)、[chunk_fwd_o](csrc/moe/chunk_fwd_o)、[Torch 绑定增量](csrc/torch_binding.cpp.patch)、[Meta 增量](csrc/torch_binding_meta.cpp.patch)、[构建增量](csrc/build_aclnn.sh.patch) |

三个 csrc 补丁只取 310P 的 H/O 部分。基础仓库提供原生 310P 算子与主扩展的公共源码，GMM 还会从 CANN 9.2.1 读取源文件。依赖和安装方式见[根目录说明](../README.md)。
