# 310P3 持续补入混批验证

[以 `1a2f927` 为基线的增量验收与独立候选构建](mixed_192_increment/README.md)

验收同一批 192 条请求从第一条发出到最后一条完成的时长。`1a2f927` 的实测基线约为 335 s，缩短 30% 对应 234.5 s。用户采集的一次混批约 2.7 s，列出的设备任务累计 2416.746 ms。整场、单次 forward 和单算子分别报告。

## 固定服务和请求

使用两张相同的 310P3、CANN 9.2.1、torch_npu 2.10.0.post7、0.30.0、MRv1，沿用原 35B-A3B W8A8 权重和匹配的 DFlash2 drafter、TP2/DTP2、K5、greedy、max-model-len 4200、MNBT 8192、max-num-seqs 64、相同的 `FULL_DECODE_ONLY` capture 档及 KV 字节预算。保留原 prefill 优化、ReplaySSM SD 独立 ring、`--enable-prefix-caching --mamba-cache-mode align` 和 `--replayssm-buffer-len 16`。记录 effective config、镜像、提交及每卡 KV blocks。Python 分派改动可复用基线的 310P 算子库。容器启动示例见[服务清单](LEVEL3_K5_SERVE.md)。

每次启动使用同一条公共前缀请求 warmup，完成后再计时。使用原始 192 条请求和相同发送顺序，保持客户端并发 64，已有请求结束即补入。平均输入约 3600，目标输出 400。若原 335 s 的客户端或 EOS 策略不同，用原客户端重跑两侧，并同时记录实际总输出 token。

| 运行 | 代码与开关 | 目的 |
|---|---|---|
| A | `1a2f927`、实测 335 s 的原配置 | 同日重新建立绝对基线 |
| B | 当前提交、A 的全部原配置，`prefill_output_proj_split=false` | `prefill_splitfuse_query_split=true` 支持已验证的 72 列混批和 906/1914 行分路；`prefill_qkvz_pad_row=true` 覆盖新增行数；`prefill_gdn_flat_cat=true` 在合格混批复用 GDN 的 CPU offsets |
| C | B 加 `"prefill_output_proj_split": true` | 隔离输出投影收益 |

把配置项合并到原有 `--additional-config`。要隔离最后新增的两项，在 `dc5c229` 和当前提交使用同一份 B 配置；用下列两个设备探针分别归因。关闭原开关还会改变旧形状的分派。比较 B/C 时其余参数相同。

### 对照 1a2f927 的混批分派

| 路径 | 混批里的实际行为 | 本帧设备统计 |
|---|---|---:|
| MoE GMM1 / GMM2 | target metadata 含 prefill 时，满足行数、权重和数据类型约束的整批共享 MoE 计算走 prefill 路径。K5 的 FULL B64 GMM2 特化要求 384 个均匀位置，在这个混批中走 prefill GMM2 | `prefill_gmm1_indexed` 159.740 ms，`prefill_gmm2` 171.465 ms |
| ReplaySSM GDN verify | K5 解码行走 6 位置 Cube verify v2，compact 选择 v4。candidate-pairs 的 v5 另要求 64 条均匀 speculative 行且无 prefill。prefill 行按 chunk GDN 计算 | `replayssm_sd_310p_verify_cube` 41.081 ms；本表没有独立的 compact 耗时 |
| Target / draft 交接 | 原有 FULL decode 和 mixed 分开统计；用同轮 phase marker 对齐 target 提交、draft 提交和下一轮输入 | 2.7 s 墙钟与 2416.746 ms task sum 的差额无法直接换算为图间等待 |

## 精度和实际分派

1. 在同一设备和输入上复核单 rank 合成对照。Attention 的 `--max-len 4608` 生成 **72 列 × 64** 的物理表，服务仍配置 4200。十层依次调用实际 target 入口，两组合成 metadata，每次 forward 重建 schedule。投影探针覆盖未启用拆分的负例。

   ```bash
   export RESULTS=/data/dflash-mixed-192
   mkdir -p "$RESULTS"
   python3 -m experimental.dflash_310p_ascendc.bench_target_attention \
     --device 0 --page 64 --max-len 4608 --mask compressed \
     --cases mixed64_k5_7600 mixed64_k5_8192 --dispatch --dispatch-groups 2 \
     --warmup 3 --repeats 10 --output "$RESULTS/attention.json"
   python3 -m experimental.dflash_310p_ascendc.bench_underfilled_target_attention \
     --device 0 --warmup 5 --repeats 10 --output "$RESULTS/underfilled-attention.json"
   python3 -m experimental.dflash_310p_ascendc.bench_two_call_target_attention \
     --device 0 --output "$RESULTS/two-call-attention.json"
   VLLM_ASCEND_310P_PREFILL_LEGACY_GDN_HO=1 \
     python3 -m experimental.chunk_gdr_310p_ascendc.bench_mixed_gdn_offsets \
     --device 0 --cases tail prefix --layers 3 --queued-matmul 0 \
     --wy-library vllm_ascend/_310p/_operator_libs/libreplayssm_310p_compute_wy.so \
     --replay-library experimental/replayssm_sd_310p_ascendc/build/libreplayssm_sd_310p_torch.so \
     --output "$RESULTS/gdn-offsets.json"
   python3 -m experimental.qkv_matmul_310p_ascendc.probe_dispatch \
     --device 0 --pad-row --shape 7552 7600 7616 8000 --output "$RESULTS/qkvz.json"
   python3 -m experimental.qkv_matmul_310p_ascendc.probe_output_split \
     --device 0 --service-dispatch --rows 7552 7600 7616 7824 7848 8000 8064 8192 \
     --output "$RESULTS/output-split.json"
   ```

2. 先用[已有精度清单](LEVEL3_K5_SERVE.md)跑相同输入的 C1 与长短请求持续补入，比较固定 history 下首个 token/logprob 差异、KV/ring 复用、checkpoint/status 和双 rank 错误。新增投影路径只处理指定 FP16/NZ 权重和真实混批。长 prefill 的 cached prefix 对齐到 64 才启用分段。110 的 +1 偏移样本在原生路径与 CPU 参考之间已有超差，保留回退并单列该用例。

3. 独立诊断运行在原有 JSON 中加 `"dflash_timing_trace": true` 并设置 `VLLM_ASCEND_310P_DFLASH_STAGE_TRACE=1024`。保存服务输出。客户端开始/结束时记录墙钟 epoch ns，并从同一轮日志截取相应区间。服务器与客户端独立时先校时，或改用同一次运行的 `--start-step`/`--stop-step`。

   ```bash
   python3 -m experimental.dflash_310p_ascendc.summarize_mixed_steps "$RESULTS/serve.log" \
     --ranks 0 1 --start-epoch-ns "$BEGIN_NS" --stop-epoch-ns "$END_NS" \
     --output "$RESULTS/step-wall.json"
   ```

   按 rank 观察混批次数、耗时、query 行分布与 attention 命中组。`phase=target_attention_groups` 中的 `columns` 是实收页表列宽，`segments>0` 表示本次确实使用分段，`layers` 是共用该份 metadata 的层数。查看 `target_forward_enqueued` 的 `prefill_projection_hits`，核对 QKVZ 与输出投影的实际次数。两个 rank 处理同一批，不相加。相邻 `target_input_begin` 之间是 host 上的调度区间，内含该轮的有效设备工作、等待和调度；检查缺记录、运行窗口和最后一轮边界。

完整 marker 的轮次另输出 `host_submission_timeline`，把本 rank 的区间依次分为 target 准备、target 提交、target 提交结束到 draft 提交开始、draft 提交、draft 提交结束到下一次 target 输入。它们可定位哪段 host 区间拉长。要计算 device idle，须再与同轮 NPU 时间线对齐。

同时传入客户端 epoch 起止时，每个 rank 的 `client_window.phase_fraction` 直接以该次客户端整场时长为分母。`window_minus_observed_ms` 保留首尾及缺记录的时间。若混批占该窗口的比例为 `f`，仅优化混批要实现整场降耗 30%，混批本身需缩短约 `0.30/f`。用同次诊断的起止时间算占比，正式 A/B 的总时长取各自关闭 tracing 的一轮。

每个阶段的 `scheduled_work` 另汇总实际调度的 prefill token、decode 位置、抢占和恢复的请求事件。用覆盖完整窗口的一份 rank 数据与客户端 token 计数及 KV 指标对照。若平均 3600 和 41% 命中准确，192 条的新计算输入约为 407,808 token；实际值以本轮 tokenizer、命中和抢占为准。存在重算时，把重复执行的输入量和准入情况单列，再评估 KV 预算或并发配置。

在 906/1914 行的小混批中，`two_call_layers` 记录连续短 verify 和末尾长 prefill 分别调用 attention 的实际层数。这条路径仍只写一次 KV。它与长 query 的分段计数 `segments` 各自独立。统计输出中的 `two_call_layer_calls` 是整个阶段的实际层调用数。

启动期打开已有的 `VLLM_ASCEND_REPLAYSSM_MEMORY_PROBE=1` 时，查看 `REPLAYSSM_MEMORY_JSON` 中的 `cache_plan.groups[].sample_mamba_layout_by_kind`，保存 `block_size_tokens`、`num_prefill_checkpoint_blocks` 和 `prefill_checkpoint_alignment`。例如管理块为 768、内部 checkpoint 槽为 0 时，一条 3600-token prompt 命中 1536 token，预算充足也会先走到 3072，再处理尾部 528。配合 63 条六位置 verify，两轮的总行数分别为 1914 和 906。2442 是一个已测的单次补入形状，其真实出现次数须看调度记录。启动期的管理块大小与 target attention 的 64-token 物理页分别记录。

## 110 上的预期与反例

| 路径 | 对照 → 候选 | 可用于服务归因的条件 |
|---|---|---|
| 十层 target attention，7600 / 8192 行 | 396.0 → 294.4 / 418.0 → 330.9 ms | 合成 TP2 单 rank，60 条 verify + 4 条 prefill，72 列，两个 KV metadata 组，长 query 的前缀对齐 |
| 单层 target attention，906 / 1914 行 | 15.18 → 9.23 / 16.98 → 12.05 ms | 63 条六位置 verify + 一条 528 或 1536-token prefill，使用新建调度表；复用时为 9.18 / 12.01 ms。保留原 KV 写入、输出存储与 padding |
| 三层 chunk GDN，528 / 1536 个 prefill token | 7.98 → 7.13 / 12.69 → 11.72 ms | 真实 builder 与 cursor 生成 offsets，同一输入和初始 state。计时为三个 chunk 调用合计的同步墙钟 p50，metadata 构建在计时外。服务仅放行同步调度、DFlash K5、ReplaySSM、63 条完整 verify 和 1 条相应长度的 prefill |
| 单层 target attention，2442 行，缓存前缀 768 / 1536 | 17.41 → 15.14 / 21.70 → 19.29 ms | 63 条六位置 verify + 1 条 2064-token prefill，72 列；候选含新建 schedule，复用后为 14.47 / 18.62 ms |
| 单层 target attention，3210 行，缓存前缀 768 | 24.89 → 21.33 ms | 同一布局，2832-token prefill；复用 schedule 为 20.78 ms。其它小批布局走已有分派 |
| 单层 GDN QKVZ，7600 行 | 6.96 → 5.44 ms | 仅三个新增的混批行数 7552、7600、7616，匹配 TP2 FP16/NZ GEMM |
| 单层输出投影，7600 / 7848 行 | 3.84 → 1.97 / 4.65 → 2.33 ms | FP16/NZ 2048×2048，支持的六个混批行数为 7600、7616、7824、7848、8000、8064；拼接后一次原规格 TP reduce |
| 单层输出投影，7680 / 8192 行 | 强制拆分慢 8.3% / 10.4% | 服务使用原生调用 |
| WY 尾块裁剪 | 三组相对当前库省 0.6%–2.4% | 本轮沿用当前库 |

上表使用合成权重，投影测试模拟 TP reduce 回调。输出投影和 QKVZ 在部分形状会增加约 30 或 60 MiB 瞬时占用。对已命中层数乘以对应的单层差值，再与同一轮的实收墙钟对照。一帧的算子收益不能直接乘以整个 192 条请求的 decode 轮数。

## 整场性能

正式计时关闭 timing trace 和 stage trace，保持同卡、同数据、同前缀 warmup。优先使用得到 335 s 的原客户端。下列示例固定 400 输出。

```bash
: "${TARGET:?set tokenizer path}" "${RESULTS:?set results directory}" "${TAG:?set A, B or C}"
curl -fsS http://127.0.0.1:18083/metrics > "$RESULTS/$TAG.before.prom"
vllm bench serve --backend vllm --host 127.0.0.1 --port 18083 \
  --model dflash310 --tokenizer "$TARGET" --endpoint /v1/completions \
  --dataset-name custom --dataset-path "$RESULTS/prompts.jsonl" --skip-chat-template \
  --custom-output-len 400 --ignore-eos --temperature 0 --seed 42 \
  --num-prompts 192 --max-concurrency 64 --percentile-metrics ttft,tpot,itl \
  --metric-percentiles 50,90,99 --save-result --result-dir "$RESULTS" --result-filename "$TAG.json"
curl -fsS http://127.0.0.1:18083/metrics > "$RESULTS/$TAG.after.prom"
```

交付每轮的成功数、实际输出 token、整场秒数、TTFT/TPOT/ITL p50/p90/p99、前缀 token 命中率、各位置投机接受率、running/waiting 曲线、抢占与 KV 用量。至少做一次反序复测。192 条均产出 400 token 时，335 s 对应 229.3 输出 token/s，234.5 s 对应 327.5 输出 token/s。模型、命中率或输出工作量发生变化时，将差异单列。只有在固定输入与预算的诊断完成后再对照 MNBT6144 或 K7，分别记录混批步数、接受长度与纯 decode 轮时。
