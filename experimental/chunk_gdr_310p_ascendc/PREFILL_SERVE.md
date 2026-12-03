# Ascend310P3 GDN prefill 上机清单

> 当前 310P3 镜像的构建与默认启动方式见 [收束镜像](../dflash_310p_ascendc/IMAGE.md)。 下文的服务环境变量属于早期消融记录，可在提交 `1f172c0` 上复现。

使用 Qwen3.6-35B-A3B W8A8、Ascend310P3 ×2、vLLM/vLLM-Ascend 0.30.0、CANN 9.2.1、torch_npu 2.10.0.post7、MRv1、TP2。沿用已通过的 DFlash K、显式 KV 预算和 capture sizes。用 `max-num-batched-tokens=4096` 跑同一组 2k/400 请求。各轮保持现有 GMM1/GMM2、TopK、RMSNorm、legacy H/O 和 RGDR 配置一致，关闭 prefix cache，使用 `--mamba-cache-mode none`。

## 构建和单算子

在仓库根目录构建独立扩展。

<!-- markdownlint-disable MD013 -->
```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PREFILL_BUILD="$PWD/experimental/chunk_gdr_310p_ascendc/build-paired-c921"
cmake -S experimental/chunk_gdr_310p_ascendc -B "$PREFILL_BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend310P3 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DREPLAYSSM_WY_PAIRED=ON -DREPLAYSSM_BUILD_PREFILL_CONV=ON
cmake --build "$PREFILL_BUILD" -j2
export PAIRED_WY="$PREFILL_BUILD/libreplayssm_310p_compute_wy.so"
export TILED_CONV="$PREFILL_BUILD/libprefill_310p_conv.so"
sha256sum "$PAIRED_WY" "$TILED_CONV"
for so in "$PAIRED_WY" "$TILED_CONV"; do
  readelf -d "$so" | grep -E 'NEEDED|RUNPATH'
done
git rev-parse HEAD
python3 -m unittest tests.ut.replayssm.test_prefill_310_gdn

VLLM_ASCEND_310P_COMPUTE_WY_LIBRARY="$PAIRED_WY" \
VLLM_ASCEND_310P_PREFILL_LEGACY_GDN_HO=1 \
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --device 0
VLLM_ASCEND_310P_PREFILL_CONV_LIBRARY="$TILED_CONV" \
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke_prefill --device 0 --stage conv
VLLM_ASCEND_310P_PREFILL_GDN_CKPT_INDEX_COPY=1 \
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke_prefill --device 0 --stage checkpoint
```

WY 的 W/U、完整 chunk 的输出和 checkpoint 按现有混合精度门槛检查，并核对 Q/K/G。Conv1d 的 FP16 输出和完整卷积 state 与原生逐元素比对，包含短序列、混合冷暖槽、非整 tile 和非零 storage offset。Checkpoint 包含普通与间隔页的 cache view，并检查所有未选中页。失败时保留第一个报错和对应启动日志。

## 服务消融

先保存当前已通过的旧 WY 库，例如 `export BASE_WY="$VLLM_ASCEND_310P_COMPUTE_WY_LIBRARY"`。如需重建旧算法，使用另一个 build 目录设 `-DREPLAYSSM_WY_PAIRED=OFF`。记录两份库的 SHA256。每轮先结束前一服务，在同一 shell 中加载对应变量，再执行现用的 `vllm serve` 命令。

| 轮次 | `VLLM_ASCEND_310P_COMPUTE_WY_LIBRARY` | `VLLM_ASCEND_310P_PREFILL_GDN_CKPT_INDEX_COPY` | `VLLM_ASCEND_310P_PREFILL_CONV_LIBRARY` |
| --- | --- | ---: | --- |
| baseline | `$BASE_WY` | 0 | unset |
| wy | `$PAIRED_WY` | 0 | unset |
| checkpoint | `$BASE_WY` | 1 | unset |
| conv | `$BASE_WY` | 0 | `$TILED_CONV` |
| all | `$PAIRED_WY` | 1 | `$TILED_CONV` |

全开命令里的环境变量如下。Conv1d 和 checkpoint 仅从 GDN prefill 分支进入，运行时会检查元数据、dtype 和布局。

```bash
export VLLM_ASCEND_310P_COMPUTE_WY_LIBRARY="$PAIRED_WY"
export VLLM_ASCEND_310P_PREFILL_GDN_CKPT_INDEX_COPY=1
export VLLM_ASCEND_310P_PREFILL_CONV_LIBRARY="$TILED_CONV"
grep -E '310P (AscendC compute WY enabled|tiled prefill Conv1d|prefill GDN checkpoint)|DFlash graph replay' "$SERVE_LOG"
```

1. C1 同 prompt 128 输出，分别与 baseline 比对。记录首个 token 分叉、top-5 与 margin。WY 用 FP32 前代一次求 W/U，若有分叉，保留首个出问题的 prompt 和对应单算子误差。
2. C10 混合短输入与 2k 输入，连续两批，检查已有历史的分段 prefill、完成后复用、target/draft 图回放以及无无效状态或设备错误。
3. 通过正确性后跑 C48、2k/400、96 条请求，重复两轮。记录 p50/p90 TTFT、TPOT、吞吐、实际 running、waiting 与抢占次数。非 profiling 轮用同一请求顺序和 seed。
4. 抓相同实际 prefill token 数和请求行数的设备 trace。WY 仍叫 `replayssm_310p_compute_wy`，用日志库路径与 SHA256 区分构建。Conv 查 `prefill_310p_conv_tile32`，checkpoint 查 `ScatterUpdate` 加索引 Cast，核对 GDN 写回对应的 `IndexPut` 变化。其他调用点仍可能产生 `IndexPut` 和原生 Conv1d。保留各 TP rank 的算子耗时、调用次数和 shape。

回传 git SHA、软件栈、每轮启动参数、实际调度 token 数与 prefill 行数、精度输出、无 profiler 的压测 JSON，以及每个 rank 的设备统计。现有服务验证脚本和并发命令可沿用 [GMM 清单](../gmm_310p_ascendc/README.md)。
<!-- markdownlint-enable MD013 -->
