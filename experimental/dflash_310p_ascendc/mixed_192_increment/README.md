# 310P 混批增量验收

唯一基线为 `1a2f9272fe8fd222943bf4328050fae0c9ecf5a1`，历史实测 **192 请求约 335 s**。候选为 `f5645c15e96ca17d7f8703bc5ff1b2d7e41e4bfb`。本轮比较同一负载的 A/B/C，记录实际回收秒数及每条路径的命中。30% 目标对应历史基线的 **234.5 s**，正式验收同时计算本轮 `1 − candidate_s / baseline_s`。[候选代码和服务命令](https://github.com/GoodThaumiel/vllm-ascend/blob/f5645c15e96ca17d7f8703bc5ff1b2d7e41e4bfb/experimental/dflash_310p_ascendc/MIXED_192.md)

## 服务测试顺序

同一套 310P3 卡对、CANN 9.2.1、torch_npu 2.10.0.post7、vLLM 0.30.0 MRv1、Qwen3.6-35B-A3B W8A8 与同一个 DFlash2 draft。TP2/DTP2、K5 即每轮最多 6 个 verify 位置、greedy、max-model-len 4200、MNBT8192、max-num-seqs 64、原 FULL_DECODE_ONLY 图档和原 KV 字节预算。启用 prefix cache、Mamba align 和 ReplaySSM SD，继续使用 `--replayssm-buffer-len 16`。保留现有 GMM、Conv、norm、handoff、Replay verify/compact 配置。三个版本复用 A 所用的现有 310P 算子库，并核对每种实际加载的 `.so` 路径与 SHA256。

| 组 | 提交及开关 | 比较内容 |
|---|---|---|
| A | `1a2f927`，复用得到 335 s 的启动命令和请求 | 建立同日基线 |
| B | `f5645c1`，完整复用 A 的配置 | 72 列宽表分段、小混批 attention 分路、QKVZ 行特化和 GDN host offsets |
| C | `f5645c1`，仅比 B 加 `"prefill_output_proj_split": true` | 量化输出投影的独立贡献 |

核对 A/B 原配置中的 `prefill_splitfuse_query_split`、`prefill_qkvz_pad_row`、`prefill_gdn_flat_cat` 均为 `true`，才能覆盖表内相关优化。A 的配置只使用基线已有字段。B 的输出投影拆分默认关闭。若实际 A 有这些开关为 false，先记录原配置，再用同一份改后的配置重跑 A 和 B。

每次启动通过 `/health` 后，先用同一个公共前缀请求 warmup。正式计时发原始的 192 条、C64 持续补入、约 3.6k 输入与 400 输出，使用原客户端的 EOS、采样和发送顺序，关闭逐步 tracing。A、B、C 各跑一次，再对 A 和表现更好的候选反序复测。完整记录成功数、实际输出 token、总时长、输出吞吐、TTFT/TPOT/ITL p50/p90/p99、prefix hit、acceptance length、KV 峰值、抢占和 running/waiting。用同输入的短 C1 与长短混跑另外核对双 rank、固定历史下的输出和 logprob、KV/ring 槽复用及 checkpoint/status。[精度和服务命令](https://github.com/GoodThaumiel/vllm-ascend/blob/f5645c15e96ca17d7f8703bc5ff1b2d7e41e4bfb/experimental/dflash_310p_ascendc/LEVEL3_K5_SERVE.md)

## 已推送的增量

| 增量 | 命中范围 | 110 单 rank 实测 p50 |
|---|---|---:|
| `9da7fb8` 72 列 target SplitFuse 分段 | 前缀物理页对齐，7600/8192 大混批样本 | 十层同步墙钟 **396.0→294.4 / 418.0→330.9 ms** |
| `9da7fb8` GDN QKVZ 补一行 | 7552/7600/7616 行，指定 FP16/NZ 投影 | 7600 行单层 **6.96→5.44 ms** |
| `e1627fa` 扩展低填充长查询分段 | 2442、3210 行的已测前缀和布局 | 单层 **21.70→19.29 / 24.89→21.33 ms**，2442 为 prefix1536 |
| `f5645c1` 小混批 SplitFuse 两次调用 | 63×6 verify 在前，528/1536 prefill 在后，906/1914 行 | 单层 **15.18→9.23 / 16.98→12.05 ms**，一次写 KV |
| `f5645c1` 复用 CPU offsets | 906/1914 对应的非投机 GDN 分段 | 三层同步墙钟 **7.98→7.13 / 12.69→11.72 ms** |
| `9da7fb8` 输出投影拆分，C 独立开启 | 7600/7616/7824/7848/8000/8064 行，指定 FP16/NZ 形状 | 7600/7848 单层 **3.84→1.97 / 4.65→2.33 ms**，一次 TP reduce 入口 |
| `dc5c229` 和 `f5645c1` 诊断 | 混批阶段窗口、调度量、cache layout 和分派计数 | 通过独立诊断运行确认上述路径实际命中 |

怀疑具体回退时，可在 A/B 间插入 `9da7fb8`、`e1627fa` 作为分段归因点。正式性能跑使用上表 A/B/C。诊断跑可单独开 `"dflash_timing_trace": true` 和 `VLLM_ASCEND_310P_DFLASH_STAGE_TRACE=1024`，按同一客户端 epoch 窗口解析两 rank 的 `client_window.phase_fraction`、`scheduled_work`、`two_call_layer_calls` 和 `prefill_projection_hits`。命中次数按 rank 分别比较。QKVZ 和输出投影曾在探针增加约 60 和 30 MiB/rank 的瞬时峰值，测试同时检查实际显存。全部时延是合成输入上的单算子或分片测量，整场结论取服务墙钟。[已推送候选与原始服务命令](../MIXED_192.md)

## 可单独上机的 WY 与 MoE 候选

先完成 A/B/C。以下三项各自具备设备探针，用单项对照核对收益。服务执行路径与 `f5645c1` 一致。

| 候选 | 当前实测 | 怎样验收 |
|---|---|---|
| WY 的 FP32 行间隔加 32 B | 7600/两组 8192 行单层 **11.085→10.297 / 11.962→11.083 / 12.210→11.352 ms**。五个形状 Q/K/W/U/G 全量逐位一致 | 可单独重建 WY，在表现更好的 B 或 C 上只更换 WY binding 和对应 kernel 库。先验完整 chunk GDN output 与 checkpoint，再跑整场 |
| 把五份输入补齐移进 WY | 7600/两组 8192 行的 **外部 pack + WY** 分别从 **12.200→11.310 / 12.949→11.960 / 13.243→12.221 ms**。候选同库对照，全部七个布局逐位一致 | 先跑独立 `prepare_raw` 和完整 chunk GDN 探针。服务分派尚需接入，当前服务 A/B 保持现有接口 |
| 906 行 MoE 精确前置量化 | 替换 GMM1 调度，路由到 unpermute 是 **4.574→3.663 / 3.463→2.400 ms**，两种路由合并输出逐位一致 | 单独跑 912 行 Phase X 量化和索引 GMM1 探针。服务分派尚需接入，当前服务 A/B 沿用 1024 行门槛 |

## 构建与运行独立候选

在带原始 310P 算子包的测试容器，从本分支仓库根目录执行。候选分别基于固定的 `f5645c1` 源码构建。每个候选使用独立目录和 Python 进程，避免同一进程重复注册 Torch ops。每个实验的源文件都保留在相应 patch 内。

```bash
export TEST_ROOT=/data/dflash-mixed-192-increment
export CANN=/usr/local/Ascend/cann-9.2.1
mkdir -p "$TEST_ROOT"
set +o pipefail
source "$CANN/set_env.sh"
set -o pipefail
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1
export ASCEND_RT_VISIBLE_DEVICES=0

EXP=experimental/dflash_310p_ascendc/mixed_192_increment
MOD=experimental.dflash_310p_ascendc.mixed_192_increment
BASE_WY="$PWD/vllm_ascend/_310p/_operator_libs/libreplayssm_310p_compute_wy.so"
```

### D1 只更换 WY 行布局

```bash
bash "$EXP/build_variant.sh" wy-rhs-layout "$TEST_ROOT"
PAD_WY="$TEST_ROOT/wy-rhs-layout/build/libreplayssm_310p_compute_wy.so"

python3 -m "$MOD.bench_wy" --library "$BASE_WY" --repeats 25 \
  > "$TEST_ROOT/wy-baseline.jsonl"
python3 -m "$MOD.bench_wy" --library "$PAD_WY" --repeats 25 \
  > "$TEST_ROOT/wy-rhs-layout.jsonl"

# 同一 H/O 路径、同一初始 state，对照 output 和 checkpoint 的 sha256。
VLLM_ASCEND_310P_PREFILL_LEGACY_GDN_HO=1 python3 -m "$MOD.probe_gdn_layer" \
  --library "$BASE_WY" --dim 128 64 --output "$TEST_ROOT/gdn-baseline.json"
VLLM_ASCEND_310P_PREFILL_LEGACY_GDN_HO=1 python3 -m "$MOD.probe_gdn_layer" \
  --library "$PAD_WY" --dim 128 64 --output "$TEST_ROOT/gdn-rhs-layout.json"
```

比较逐 case 的完整 WY 指纹、GDN 的两个 SHA256、p50/p90。两版 GDN 输出和 checkpoint 对齐后，可在隔离的 B 或 C 服务容器成对替换 `vllm_ascend/_310p/_operator_libs/` 下的 WY binding 与 `lib/libreplayssm_310p_compute_wy_kernel.so`。在启动日志核实实际加载文件，保持其余库和配置一致。构建设置 `REPLAYSSM_WY_RHS_PAD_FLOATS=8`，即 32 B。

### D2 WY 读入阶段补齐

```bash
bash "$EXP/build_variant.sh" wy-raw-input "$TEST_ROOT"
RAW_WY="$TEST_ROOT/wy-raw-input/build/libreplayssm_310p_compute_wy.so"
python3 -m "$MOD.probe_wy_raw" --candidate --library "$RAW_WY" \
  --output "$TEST_ROOT/wy-raw-input.json"
VLLM_ASCEND_310P_PREFILL_LEGACY_GDN_HO=1 python3 -m "$MOD.probe_gdn_layer" \
  --library "$RAW_WY" --raw --output "$TEST_ROOT/gdn-raw-input.json"
```

独立探针包含同库的外部 pack 对照。完整 GDN 探针用相同的 H/O 和初始 state，显式接入实验入口，与 D1 的 D128 基线 JSON 比较。该候选使用独立构建目录，与 D1 单独验收。

### D3 906 行 MoE 精确预量化

```bash
bash "$EXP/build_variant.sh" moe-exact-prequant "$TEST_ROOT"
MOE_QUANT="$TEST_ROOT/moe-exact-prequant/build/libreplayssm_310p_gmm1_exact_torch.so"
python3 -m "$MOD.probe_moe" --rows 906 --exact-library "$MOE_QUANT" \
  --output "$TEST_ROOT/moe-exact-prequant.json"
```

此探针复用基础镜像的索引 GMM1、GMM2 和 `stable_maps`。核对均匀/偏斜两组的 `exact_indexed_gmm1.bitwise`、完整 MoE 时延及 `status`。服务端 A/B/C 继续使用原有 GMM1 分派。

其余消融中，4/16 列 WY、8 列循环改写和尾块裁剪的收益较小或有形状回退。服务 A/B/C 正式计时时保持原算子包，先收集 `total_s`、实际输出工作量和分派次数，再决定如何叠加单项候选。
