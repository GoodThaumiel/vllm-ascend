# ReplaySSM SD 与本地前缀缓存

适用于 vLLM / vLLM Ascend 0.30.0 的 Qwen GDN 和 MTP 路径。先用原有 MTP3 权重、BF16 模型和 BF16 conv/SSM checkpoint 验证。沿用已构建的 Ascend C compact、cursor 和现有 verify 库。本次接入修改 Python 框架路径。同步调度、PP1、本地 prefix cache 是本轮的验证范围。TP 可以沿用设备和模型部署配置。

## 27B TP4 启动

按当前 release 的 [27B TP4 服务清单](LEVEL3_SD_27B_TP4_SERVE.md) 准备权重、编译产物和设备，保留 MTP3、FULL_DECODE_ONLY、`MODE=mixed-l8` 和其他 serving 参数。将 `--mamba-cache-mode none --no-enable-prefix-caching` 换成以下参数。

```bash
export VLLM_SERVER_DEV_MODE=1  # 仅用于绑定 127.0.0.1 的冒烟服务
# 加到已有 vllm serve 命令
--mamba-cache-mode align --enable-prefix-caching --enable-prompt-tokens-details
```

Native MTP3 对照使用同一组参数并设置 `MODE=native`。Native AR 对照去掉 speculative config，并将 FULL 图档物理 token 数按每行 1 个 token 设置。ReplaySSM SD 保持 `--additional-config '{"replayssm_sd":true}'`。启动日志应包含 `ReplaySSM SD align enabled for local prefix caching`、混合 verify 或 vector verify 路径和 FULL 捕获完成。

## 同进程正确性冒烟

从启动日志确认最终的 Mamba block size。以下例子假定为 384，现场以日志为准。运行前等服务上其他请求完成。

```bash
URL="http://127.0.0.1:${PORT:-18083}"
curl -fsS "$URL/health"
curl -fsS -X POST "$URL/reset_prefix_cache"
python3 scripts/replayssm/check_sd_prefix_align.py \
  --url "$URL" --model "$REPLAYSSM_MODEL" --served-model qwen35-27b \
  --prompt-file "$REPLAYSSM_SHORT_PROMPT" --block-size 384 --input-length 4000 \
  --prefix-blocks 6 --output /tmp/replayssm-sd-prefix-align.json
```

记录实际 `cached_tokens`、冷/热 token IDs 首次分叉和图 capture 状态。脚本在同一进程内用 reset API 清空缓存。预热请求与消费者共享指定数量的完整块，末尾 token 不同。另两组从接近边界的 prompt 开始生成，并用生成出的边界前缀作为下一条请求的缓存键，覆盖跨块时独立发布 checkpoint 的路径。对照分歧时保留报告和对应服务日志。

## 状态与后续性能验证

- Prefill 可从原生的对齐 checkpoint 恢复。Replay ring 仍按请求分配，在进入 decode 时重置。
- Verify 保留整个候选窗和原有计算路径。若 accepted 前缀跨到可缓存块边界，worker 在返回采样结果前把卷积状态与精确截断的 SSM checkpoint 发布到该块。工作 checkpoint 与发布块重合时，也重置 ring 的游标。两者不同，则保留工作 checkpoint 和完整 ring 便于继续 decode。
- Scheduler 在采样结果确认后给新完成的全块登记哈希，确保后续请求可命中由接受草稿跨过的边界。恢复请求仍在重算时使用 prefill 路径。
- 性能对照使用三条路径各自常驻的服务。每波前等待清空活跃请求，再检查 reset 返回 `{"success":true}`。构造共用已对齐前缀和独立后缀，按所有请求的 `sum(cached_tokens) / sum(prompt_tokens)` 校准 50%–60% 的实际命中率。记录 TTFT、TPOT、整波输出吞吐、解码峰值、抢占和 MAL。

## 910C 接入冒烟记录

Blue2 逻辑 die 13，Qwen3.5-9B TP1，MTP3，FULL decode 图档 1/4/8/16 行，max-num-seqs 16，单请求串行。CANN 9.2.1，torch_npu 2.10.0.post7，vLLM 0.30.0+empty，Ascend 冒烟基线为 `e2a0931f` 加本次接入补丁。Mixed L8 与原有 BF16 checkpoint、FP16 D/K 和 FP32 G。未采集每轮 flush 分布。

| 用例 | 冷缓存命中 | 热缓存命中 | 冷热输出 |
|---|---:|---:|---|
| 4000 token 输入，共用 2304 token 前缀 | 0 | 2304（57.6%） | 24 token 一致 |
| 4224 边界，由 decode 生成前缀，距边界 1 token | 0 | 4224 | 16 token 一致 |
| 4224 边界，由 decode 生成前缀，距边界 3 token | 0 | 4224 | 16 token 一致 |

补 scheduler 登记前，第三例只能命中 3840 token。这暴露了 `allocate_slots` 只能先登记已知 token 的时序。27B TP4、多请求并发与 prefix cache 吞吐留待服务验证。
