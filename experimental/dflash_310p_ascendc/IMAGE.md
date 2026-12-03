# 310P3 DFlash 收束镜像

面向 vLLM 0.30、CANN 9.2.1、Ascend310P3、Qwen3.6-35B-A3B W8A8 TP2。
镜像在原有 310P 基础镜像上更新 Python 路径并打包 AscendC 扩展。

```bash
docker build -f Dockerfile.310p-dflash -t replayssm-310p-dflash:0.30 .
```

使用其他含 CANN 9.2.1、vLLM 0.30 和原生 310P ACLNN 扩展的基础镜像时，
加 `--build-arg BASE_IMAGE=<image>`。要求基础镜像的 editable
vLLM-Ascend 安装指向 `/vllm-workspace/vllm-ascend`。已有同版本容器里
更新源码后，也可直接执行 `bash scripts/build_310p_dflash_ops.sh` 完成一次构建。
算子和依赖安装到 `vllm_ascend/_310p/_operator_libs`，运行时依赖从相邻
`lib/` 解析。

### MNBT 8192 候选镜像

对比使用同一个 checkout、同一基础镜像构建两份镜像。
如果基础镜像或 checkout 带有之前构建的可选 prefill `.so`，
安装阶段按当前 profile 清理未选中的 Q RMSNorm、路由和
hidden RMSNorm、GDN 门控归一化产物。

```bash
docker build -f Dockerfile.310p-dflash --build-arg PREFILL_OP_PROFILE=baseline \
  -t replayssm-310p-dflash:8192-baseline .
docker build -f Dockerfile.310p-dflash --build-arg PREFILL_OP_PROFILE=mnbt8192 \
  -t replayssm-310p-dflash:8192-candidate .
```

`mnbt8192` 构建使用 GMM2 `quant16-fused-epi-scale`、共享 Gram 且
复用 beta 的 paired WY、64 行 prefill Conv1d。候选镜像复用对照的
DFlash prepare 和 RGDR 库，仅重编这三个 prefill 库。已构建同版
baseline 的容器可用
`bash scripts/build_310p_dflash_ops.sh /usr/local/Ascend/cann-9.2.1 1 mnbt8192 prefill`。
在跑 A/B 前记录镜像的 `io.vllm-ascend.310p.prefill-profile` label、
同版源码和实际映射到两 rank 的算子库哈希。
服务参数与配对口径见 [MNBT 8192 验收](MNBT8192_HOTSPOTS.md#25-组合构建与-tp2-代理)。

单独验证 WY 的 Cube 分块前代时，用 `PREFILL_OP_PROFILE=mnbt8192-wy-cube`
构建第三份镜像，并以 `mnbt8192` 为对照。沿用同一份服务配置。
算子测试和精度结果见 [WY 分块前代对照](MNBT8192_HOTSPOTS.md#30-wy-分块前代的-cube-块外更新)。

验证保持 FP32 前代顺序的 WY 系数裁剪时，使用
`PREFILL_OP_PROFILE=mnbt8192-wy-suffix`，以 `mnbt8192` 为对照。
模型、服务参数和请求数据保持一致。构建与算子数据见
[WY 系数裁剪](MNBT8192_HOTSPOTS.md#32-wy-前代裁剪系数的-gather-和-broadcast)。

在 WY 系数裁剪组上验证 target Q RMSNorm 时，用
`PREFILL_OP_PROFILE=mnbt8192-qnorm` 构建候选镜像，候选服务
在 `--additional-config` 合并 `"prefill_attn_q_norm": true`。
对照为 `mnbt8192-wy-suffix`。算子和验收范围见
[Q RMSNorm 消融](MNBT8192_HOTSPOTS.md#33-310p-target-q-rmsnorm-路径消融)。

在 Q RMSNorm 组上验证 MoE 稳定路由时，候选镜像用
`PREFILL_OP_PROFILE=mnbt8192-qnorm-route`，对照为
`mnbt8192-qnorm`。候选服务额外启用
`"prefill_moe_route_metadata": true`。两边均保留
`"prefill_attn_q_norm": true` 和相同的服务参数。
[路由元数据与算子测试](MNBT8192_HOTSPOTS.md#34-310p-moe-稳定路由元数据)。

在同一组路由上验证 GMM1 索引式搬入时，用
`PREFILL_OP_PROFILE=mnbt8192-indexed-gmm1` 构建候选，
用 `mnbt8192-qnorm-route` 作对照。两者的服务配置相同。
候选库注册 `gmm1_indexed` 后，原有 TP2 target prefill
路由前量化分派会将唯一激活和排序索引传入 GMM1。
前置检查应在候选 JSON 中报告 `"gmm1_indexed": true`。

在索引 GMM1 组上验证 Gemma hidden RMSNorm 时，候选用
`PREFILL_OP_PROFILE=mnbt8192-hidden-norm`，对照用
`mnbt8192-indexed-gmm1`。候选前置检查应给出
`hidden_norm_bundle_sha256`。该库用于 target prefill
的 FP16 宽度 2048、4096–8192 行。服务参数沿用索引 GMM1 组。
[算子精度与时延](MNBT8192_HOTSPOTS.md#41-2048-hidden-rmsnorm-与-gemma-残差融合)。

验证 Conv1d 直接读取 QKVZ 视图时，候选用
`PREFILL_OP_PROFILE=mnbt8192-strided-conv`，对照用
`mnbt8192-hidden-norm`。两侧服务参数相同。用
`--check-conv` 记录 `conv_bundle_sha256` 和
`conv_strided`，预期候选为 true、对照为 false。
[输入布局与板测](MNBT8192_HOTSPOTS.md#45-conv1d-直接读取-qkvz-列切片)。

验证 Qwen GDN 完整门控归一化时，候选用
`PREFILL_OP_PROFILE=mnbt8192-gdn-gate`，对照用
`mnbt8192-strided-conv`。前置检查加
`--check-optional-prefill`，候选应报告
`gated_norm_folded=true` 和非空的 `gated_norm_bundle_sha256`。
服务参数沿用 strided Conv 组。
[三路门控消融](MNBT8192_HOTSPOTS.md#46-qwen-gdn-输出投影直接读取-gate)。

验证混合批次的 indexed Conv1d 时，候选使用
`PREFILL_OP_PROFILE=mnbt8192-indexed-conv`，对照使用
`mnbt8192-gdn-gate`。两侧都设
`"prefill_gdn_index_ops": true`，候选前置检查应报告
`conv_indexed=true`。混合 prefill 和 verify 时，满足
index-copy 的 prefill 条件且至少 4096 条 prefill 行的
批次可直接读取原投影。两 rank 的 trace 核对
`prefill_310p_conv_indexed` 和 IndexSelect 次数。
[混合 GDN 板测](MNBT8192_HOTSPOTS.md#47-混合-gdn-的-conv1d-直接读取请求跨度)。

验证门控输入预取时，使用
`PREFILL_OP_PROFILE=mnbt8192-gdn-prefetch`，
对照为 `mnbt8192-indexed-conv`。服务开关相同。
前置检查的 `gated_norm_bundle_sha256` 应不同，
`conv_indexed` 与 `gated_norm_folded` 两侧均为 true。
[预取消融](MNBT8192_HOTSPOTS.md#48-gdn-门控归一化的输入预取)。

验证 Conv1d 直接写回连续 Q/K/V，使用
`PREFILL_OP_PROFILE=mnbt8192-direct-qkv`，对照使用
`mnbt8192-gdn-prefetch`。候选的 `conv_split_qkv`
应为 true，且两侧均加载同一份门控预取路径。
设备 trace 对照 `prefill_310p_conv_split_qkv` 与卷积后
的三次 Slice 和一次 Concat。服务参数沿用前一组。
[直接写回消融](MNBT8192_HOTSPOTS.md#49-conv1d-直接写回连续-qkv)。

### 累计候选的 35B TP2 服务复测

对照使用 `PREFILL_OP_PROFILE=baseline`，候选使用
`PREFILL_OP_PROFILE=mnbt8192-direct-qkv`。在构建机从同一个
已提交的版本构建两侧，启动服务时沿用相同 DFlash K、图大小、
显存预算、并发和前缀热身。保留现有 `additional_config`，在候选
侧合并以下键。对照侧使用这些键的缺省值。

```json
{
  "prefill_gdn_flat_cat": true,
  "prefill_gdn_index_ops": true,
  "prefill_qkvz_pad_row": true,
  "prefill_splitfuse_query_split": true,
  "prefill_attn_q_norm": true,
  "prefill_moe_route_metadata": true
}
```

混合 prefill 的 IndexCopy 使用同一镜像内的分派开关。
采样时记录实际混合批次和各 rank 的 IndexPut/ScatterUpdate。
[混合 GDN 板测](MNBT8192_HOTSPOTS.md#23-mixed-prefill-gdn-索引读写)。

构建机记录源码 SHA 和两侧的 image ID。容器内 editable 目录的
`git rev-parse HEAD` 可能仍指向基础镜像。用构建机记录的 SHA
作为客户端的 `source_commit`。将同一版本的
`check_mnbt8192_runtime.py` 放入容器或只读挂载脚本目录，分别执行
`--check-conv --check-optional-prefill` 并保存两侧哈希。
候选应报告 `conv_split_qkv=true`、`conv_indexed=true`、
`gated_norm_folded=true` 与 `gmm1_indexed=true`。
两侧基础镜像均需要注册 legacy GDN H/O，并安装对应的
`libcust_opapi.so`。如果只注册了 `*Vllm` H/O，请选用已包含
legacy H/O 的同版服务镜像作为 `BASE_IMAGE` 后再跑前置检查。
两份前置检查的 `native_operator_bundle_sha256` 应相同。
把该值写入两份客户端 benchmark 的 metadata。
正式客户端 A/B 关闭 profiler，device task A/B 再单独抓两 rank。
[客户端口径](MNBT8192_HOTSPOTS.md#8-mnbt-8192-服务-ab-验收) ·
[设备口径](MNBT8192_HOTSPOTS.md#21-原始-3200-ms-工程口径)

### 默认路径

- DFlash prepare 自动加载。常规 MRv1 投机 decode 在支持的几何上走 grouped RGDR probe 11。
- GDN prefill 默认使用 paired WY、legacy H/O、Q/K RMSNorm pad16、tile32 Conv1d 和 checkpoint IndexCopy，
  保留各路径的 dtype、布局和缓存写入检查。
- 适配的 W8A8 prefill 使用 selected softmax、GMM1 prequant/epi8、GMM2 epi16。权重 scale 保持 FP32。
- 兼容的 DFlash TP2 使用共享 KV backing 和 v24 自动定容。显式指定
  `--kv-cache-memory-bytes` 时仍按物理字节规划。
- 启用 prefix cache 时继续使用 GDN align 和 target/draft 的 768/384 管理页对齐。

启动沿用验证过的 `vllm serve` 命令，删除旧的 `VLLM_ASCEND_310P_*` 优化开关、算子库路径及外置 `VLLM_DFLASH_KV_FIX`。MRv1 已是默认 runner，
无需 `VLLM_USE_V2_MODEL_RUNNER=0`。保留模型、TP2、DFlash K、
`--enable-prefix-caching --mamba-cache-mode align --enable-chunked-prefill`、
`--no-async-scheduling`，以及已测的图尺寸和显存配置。默认服务使用 grouped RGDR。
使用已构建的独立 ReplaySSM 扩展测试 K5 Cube verify/compact 与 prefill 前缀复用时，
参见 [K5 服务清单](LEVEL3_K5_SERVE.md#4-prefix-cache--mamba-align)。

### 验收

启动日志应出现各 rank 的 grouped RGDR、paired WY、卷积和 GMM 库加载，
以及 `310P DFlash shared KV budget` 的实际 `mode=v24`（自动预算时）。
Profiler 中核对 prefill GMM1/GMM2、WY 和 decode grouped RGDR。
用 3.6k/400 数据先发一次公共前缀 warmup，再按
[LEVEL2 §11](LEVEL2.md#11-dflash--prefix-cache--mamba-align) 测 C52/C96，
记录实际命中率、running、TTFT、TPOT、输出 tokens/s。
