# 310P DFlash2 MRv1 整段 Draft 图

## 运行范围

Qwen3.6-35B-A3B W8A8、匹配的 DFlash2 checkpoint、Ascend310P3 TP2、CANN 9.2.1。
DFlash2 checkpoint 的架构应为 `DFlash2DraftModel`，与普通 DFlash 权重分别验收。
K=1–7 使用按 `K+1` 配置的精确 decode 图档。ReplaySSM 与 prefix cache 的服务组合沿用
K=5、`--mamba-cache-mode align`。其余 K 的验证使用 Mamba `none`。
3.6k/400 压测始终使用同一请求文件、相同显存预算和固定 seed。

均匀 decode 的 draft 图从设备采样结果开始，包含 accepted count 与 anchor、prepare、
逐组 block table 裁剪、NZ mask、context 投影和 KV 写入、query RoPE、DFlash2 backbone、
LM head、跨 TP 候选聚合、selector 和最终 draft IDs。图外边界是 target 采样结果和调度器
拥有的 page table 上传。Prefill、mixed batch、超出 draft 长度和 context-only 路径沿用
各自的 eager 入口。MRv1 CPU 调度仍读取 draft IDs 并负责请求与 cache 生命周期。

## 1. 构建和单卡核验

在已安装 0.30.0 的 310P 镜像内使用一个新的构建目录。CANN 9.2.1 的 CMake 内核
preprocess 可能在复用构建目录时重新链接已处理过的对象并报 `unknown file type`。

```bash
cd /vllm-workspace/vllm-ascend
cann=/usr/local/Ascend/cann-9.2.1
set +o pipefail
source "$cann/set_env.sh"
set -o pipefail
op=experimental/dflash_310p_ascendc
cmake -S "$op" -B "$op/build-dflash2" -DASCEND_CANN_PACKAGE_PATH="$cann"
cmake --build "$op/build-dflash2" -j 2
lib="$PWD/$op/build-dflash2/libdflash_310p_torch.so"
ldd "$lib" | grep libdflash_310p_kernel
python3 -m unittest tests.ut.replayssm.test_dflash_310p_handoff \
  tests.ut.replayssm.test_dflash_310p_mask tests.ut.replayssm.test_dflash_310p_service_contract
python3 -m experimental.dflash_310p_ascendc.probe_full_draft \
  --library "$lib" --suite selector --batch 16 --k 1 2 3 4 5 6 7 --output /tmp/dflash2-selector.json
python3 -m experimental.dflash_310p_ascendc.probe_full_draft \
  --library "$lib" --suite mask --batch 48 --k 5 --output /tmp/dflash2-mask-b48-k5.json
python3 -m experimental.dflash_310p_ascendc.probe_full_draft \
  --library "$lib" --suite pipeline --batch 2 --k 1 2 3 4 5 6 7 --output /tmp/dflash2-pipeline.json
python3 -m experimental.dflash_310p_ascendc.probe_attention \
  --draft-graph-library "$lib" --stage graph --k 7 --output /tmp/dflash2-attn-k7.json
```

将本次 DFlash binding 和 CANN 生成的配套 kernel 放入镜像的算子目录。已有源码和 ReplaySSM
库需来自本次服务所用的分支。重启服务进程后才会重新装载 .so。

```bash
operator_dir="$PWD/vllm_ascend/_310p/_operator_libs"
kernel=$(find "$op/build-dflash2" -maxdepth 2 -name libdflash_310p_kernel.so -type f -print -quit)
test -n "$kernel"
install -D "$kernel" "$operator_dir/lib/libdflash_310p_kernel.so"
install -m 755 "$lib" "$operator_dir/libdflash_310p_torch.so"
ldd "$operator_dir/libdflash_310p_torch.so" | grep libdflash_310p_kernel
```

## 2. TP2 服务

使用已验证的环境和本地权重路径。首次只 capture 小档验证，随后为固定并发或动态补入
选择所需档位。未 capture 的实际 batch size 可走 eager，统计时按两个 rank 的 replay
日志识别实际图命中。

`GRAPH_SIZES` 填 token 数，即请求行数乘 `K+1`。例如 K5 的 B48/B52 对应 288/312。
需要验证连续并发的图覆盖时，先确认 graph workspace 余量，再按所需请求行数增加档位。

```bash
export VLLM_USE_V2_MODEL_RUNNER=0
export TARGET=${TARGET:-/data/models/Qwen3.6-35B-A3B-w8a8}
: "${DRAFT:?Set DRAFT to the matching Qwen3.6-35B-A3B DFlash2 checkpoint}"
k=${K:-5}
width=$((k + 1))
max_seqs=${MAX_SEQS:-64}
graph_sizes=${GRAPH_SIZES:-$(python3 -c 'import sys; w, limit = map(int, sys.argv[1:]); print(",".join(str(w * b) for b in sorted({limit, *(b for b in (1, 2, 4, 8, 16, 32, 48, 52, 64) if b <= limit)})))' "$width" "$max_seqs")}
spec=$(python3 -c 'import json,sys; print(json.dumps(dict(method="dflash",model=sys.argv[1],num_speculative_tokens=int(sys.argv[2]),draft_tensor_parallel_size=2,draft_sample_method="greedy")))' "$DRAFT" "$k")
comp=$(python3 -c 'import json,sys; print(json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY",cudagraph_capture_sizes=[int(n) for n in sys.argv[1].split(",")])))' "$graph_sizes")
additional_config=${ADDITIONAL_CONFIG:-'{"replayssm_sd":true}'}
cache_args=(--no-enable-prefix-caching --mamba-cache-mode none)
if [[ "$k" == 5 && "${PREFIX_CACHE:-1}" == 1 ]]; then
  cache_args=(--enable-prefix-caching --mamba-cache-mode align --enable-prompt-tokens-details)
fi
vllm serve "$TARGET" --host 127.0.0.1 --port 18083 --served-model-name dflash310 \
  --tensor-parallel-size 2 --dtype float16 --quantization ascend \
  --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 \
  --max-model-len "${MAX_LEN:-4096}" --max-num-batched-tokens "${MNBT:-8192}" \
  --max-num-seqs "$max_seqs" --gpu-memory-utilization 0.85 --no-async-scheduling \
  --enable-chunked-prefill --language-model-only --seed 42 \
  --speculative-config "$spec" --compilation-config "$comp" \
  --additional-config "$additional_config" --replayssm-buffer-len 16 "${cache_args[@]}"
```

1. 检查两 rank 的 `component=target`、`component=draft ... full_draft=True` 和
   `310P DFlash2 graph replay component=selector`。先跑 K5 C1、C10，再做 K1–7 smoke。
2. 对同一批固定历史比对 eager 与 graph 的 draft IDs、首处分歧、accepted counts，以及
   ReplaySSM checkpoint/ring。用 K5 做 prefix warmup、混合补入、槽回收和 ring 跨尾。
3. 使用 3.6k/400 请求抓 target→draft 与 draft→target 时间线。在诊断轮设置
   `VLLM_ASCEND_310P_DFLASH_STAGE_TRACE=32`，正式测速设为 0。记录真实 running、TPOT、
   吞吐、接受长度、KV cache 利用率和各 rank 的图命中。
4. 如需单独测图间交接收益，使用同一个普通 DFlash checkpoint 做对照，切换
   `--additional-config '{"replayssm_sd":true,"dflash_device_handoff":true}'` 中的
   `dflash_device_handoff`。DFlash2 对照采用同一 checkpoint 的 eager 路径。

## 3. Target 交接的 A/B

在相同 DFlash2 checkpoint、ReplaySSM、图档和请求集上，依次测
`--additional-config '{"replayssm_sd":true}'` 和
`--additional-config '{"replayssm_sd":true,"dflash_target_handoff":true}'`。
两边都使用上一节的完整 draft 图。普通 DFlash 对照两边均加
`"dflash_device_handoff":true` 时，draft 图范围也一致。

`dflash_target_handoff` 让均匀 target 批次的 logits 行索引常驻设备。
纯 greedy 验证对打包后的 target 和 bonus logits 一次取 argmax，再按首次拒绝位置
填充输出。没有 Host attention 更新任务的已捕获 target 图直接在当前 stream 回放。
ReplaySSM align 复用已回传的采样结果写入 accepted count，省去单独的计数回传与等待。
有温度、有生效的 logits processor、有 logprobs 或布局不匹配时保留原验证路径。
完整 Draft 图复用 Target 已上传的设备 block table，每组只额外上传实际页数。图内按页数
清掉旧尾页，并将拆分的 null page 统一成保留页。两侧完整 Draft 路径均把辅助 hidden state
直接拼接到图的固定地址。

用阶段 trace 核对 `target_sample_uniform_greedy` 和 `target_device_metadata_replay`。
先对照验证输出 token、接受长度、请求补入和 prefix align 的状态更新，再关闭 trace，
比较 Target→Draft、Draft→Target 两段以及 TPOT。此 A/B 两边均由同步 MRv1 调度器读取 draft IDs。

可单独测完整词表的采样路径：

```bash
python3 -m experimental.dflash_310p_ascendc.bench_graph_gaps \
  --suite target_sampler --batch 48 --k 5 --vocab-size 248320 --graph --repeats 25 \
  --output /tmp/dflash2-target-sampler-b48-k5.json
```

该探针与原 310P 拒绝采样逐位对比，覆盖每个首次拒绝位置、全部接受及 logits 并列。
`--graph` 同时测固定形状计算入图的上限，当前服务使用同一设备张量计算的 eager 路径，
避免再复制或常驻一份完整词表 logits。

### Draft IDs 回传等待的独立 A/B

在已经打开 `dflash_target_handoff` 的一侧，再单独增加
`"dflash_device_draft_ids":true`。同步 MRv1 scheduler 先取得每条请求的候选槽位，
真实候选按 request ID 保留在设备上。下一轮 target 输入按新的 batch 行与截断长度
填入这些 ID。同批顺序稳定时复用设备 scatter 索引。回传与状态验证保留，等待移到
下一轮 target 已经提交之后，CPU 采样处理随后也能看到真实 IDs。

这条路径适用于无结构化输出的固定 K greedy 完整 draft 图。先验证重排、可用候选
截断、排队后重新入批和抢占，再比较 `draft_device_slots_published`、
`target_forward_enqueued`、`draft_deferred_readback_begin/end` 的先后及关键路径。
这项开关默认关闭，单卡代理的时延包含设备打包开销，是否能通过调度重叠回收需在
TP2 服务判断。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_graph_gaps \
  --suite device_draft_ids --batch 48 --k 5 --repeats 25 --output /tmp/dflash2-device-draft-ids.json
```

### 3.6k/400 端到端回归

用同一份 3.6k 输入数据、固定 seed、相同 `MAX_SEQS` 和捕获档，依次独立启动三轮服务。
第 1 轮只开 ReplaySSM，第 2 轮增加 `dflash_target_handoff`，第 3 轮再增加
`dflash_device_draft_ids`。K5 的 prefix align 测试先用公共前缀发一条 warmup，
每轮采用同样的 warmup。C32 看相同运行并发下的 TPOT，C52/C96 看饱和吞吐、实际
running/waiting、抢占和图命中。设置 `MAX_SEQS=96` 可同时覆盖三档。

```bash
export RESULTS=/data/dflash2-results
case_name=handoff  # 每次改为 baseline、handoff 或 device_ids
for c in 32 52 96; do
  vllm bench serve --backend vllm --host 127.0.0.1 --port 18083 \
    --model dflash310 --tokenizer "$TARGET" --endpoint /v1/completions \
    --dataset-name custom --dataset-path "$RESULTS/prompts.jsonl" --skip-chat-template \
    --custom-output-len 400 --ignore-eos --temperature 0 --seed 42 \
    --num-prompts "$((3 * c))" --max-concurrency "$c" \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,90,99 \
    --save-result --result-dir "$RESULTS" --result-filename "$case_name-c$c.json"
done
```

另起诊断轮，将 `"dflash_timing_trace":true` 加到 `ADDITIONAL_CONFIG`，设置
`VLLM_ASCEND_310P_DFLASH_STAGE_TRACE=160`，保存两 rank 的服务日志及同时间段 profiler。
该模式记录主机单调时钟，并跳过原先逐 GDN 层回传状态的 trace。汇总工具只对同时命中
target/draft FULL 的批次计算图间 Host 提交耗时。实际设备空泡取 profiler 上
前一段末个设备任务结束到下一段首个设备任务开始，区分等待与模型执行的重叠。

```bash
python3 -m experimental.dflash_310p_ascendc.summarize_graph_gaps "$RESULTS/handoff-timing.log" \
  > "$RESULTS/handoff-host-gaps.json"
```

K1–7 的图模式验收每档分别抓两个 rank 的 target、draft 和 selector replay；首次验收
使用第 1 轮配置，K5 再跑三轮对比。将输出 token、接受长度、prefix 命中和 ReplaySSM
状态正确性一起回传。详细数值对照轮可以单独打开状态 trace。

### 可选消融：把采样整理并入 Draft prepare

在相同完整 Draft 图上，用 `"dflash_fuse_sampled_prepare":true` 独立切换。开启后，
AscendC `prepare_sampled_` 直接读取固定 `[B,K+1]` 的 int32 设备输入，在原 kernel 内
计算接受长度、anchor 和请求边界，再生成相同的 query/context metadata。页表复用与
候选 ID 回传开关可独立控制。融合默认关闭，启用前按 §1 重建并同时安装两个 `.so`。

```bash
python3 -m experimental.dflash_310p_ascendc.probe_full_draft \
  --library "$lib" --suite sampled_prepare --batch 48 --k 1 2 3 4 5 6 7 --repeats 25 \
  --output /tmp/dflash2-prepare-fusion-b48.json
for variant in legacy fused; do
  flags=()
  if [[ "$variant" == fused ]]; then flags=(--fuse-sampled-prepare); fi
  python3 -m experimental.dflash_310p_ascendc.probe_full_draft \
    --library "$lib" --suite pipeline --batch 48 --k 5 7 --repeats 25 --reuse-target-tables \
    "${flags[@]}" --output "/tmp/dflash2-prepare-fusion-pipeline-$variant.json"
done
```

`sampled_prepare` 输出含两条路径的 graph p50，且比较换输入时的 query metadata、
context 位置和 slot。先核对两组页表与非法行，再看完整图上的收益。当前仅完成 CPU
侧取值逻辑验证，设备数值、CANN 构建和时延待上机。

## 4. 110 单卡验证记录

Ascend310P3 物理 1 号卡映射为容器 `npu:0`，CANN 9.2.1，torch 2.10.0+cpu，
torch_npu 2.10.0.post7，vLLM-Ascend 0.30.0，代码基于 `980f6c5` 加本次提交。
使用模拟权重和固定形状，采样次数 10，ReplaySSM ring、TP 和真实服务并发未参与本节。

| 验证 | 结果 |
|---|---|
| CPU 参考和 310P 路径合约 | 18 项通过 |
| NZ mask，B3 K1/5/7 | eager 和换输入 replay 与原有格式转换逐位一致。K5 p50 0.283 ms |
| 裁剪、mask 生成和 NZ 写入，B48 K5 | 换输入逐位一致，graph p50 0.528 ms。此前 B48/K5 单独 mask refresh eager 探针约 2.800 ms，两轮范围略有差异 |
| 模拟卷积、LM head、TopK、边打分与 selector，B16 K1–7 | 每档换输入重放逐位一致，p50 0.161–0.221 ms |
| KV 写入、mask 更新和 SplitFuse 同图，B2 K7 | causal SWA 和 noncausal full 各两组，含 `-1` 拒绝槽，均通过 CPU 混合容差。最大绝对误差 0.00390625 |
| 生产捕获入口，B2 K1–7 | 使用模拟权重、原生 KV 写入和 SplitFuse，改变接受长度和 positions，并清空 KV 后重放。输出、attention 和 prepare metadata 与 eager 逐位一致，p50 0.537–0.597 ms |
| Target 拒绝采样，B48/K5，FP16 vocab=248320 | 原生 → 固定形状 eager → graph p50 为 13.917 → 1.144 → 1.018 ms。eager 与原生逐位一致，换输入重放也一致 |
| Target 拒绝采样，B16/K7，相同词表 | 9.430 → 0.732 → 0.518 ms，逐位一致 |
| Target 同流回放代理，B48/K5 | 两次 Host 等待 → 同流提交，p50 0.475 → 0.156 ms。改变输入后逐位一致 |
| Draft ID 交接代理，B48/K5 | 原有 Host 往返 0.824 ms，设备交接在行顺序稳定时 1.182 ms、改变行顺序时 1.567 ms。两条设备路径逐位一致。该代理在下一轮采样前同步验收，未模拟两段真实模型的重叠 |

旧方案在 ACLGraph 捕获时走 `npu_format_cast → aclop Identity` 失败。新方案把已经按物理
NZ 顺序排列的 FP16 数据，以对齐 DMA 写入固定地址。新 writer 首轮拒绝了连续 NCHW 源，
确认其与 ND 使用相同的连续字节顺序后放开两者，复测通过。报告中的时延来自单卡探针。
TP2 HCCL、两模型整图、真实权重与长跑性能需按服务清单验证。

### 4.1 页表复用与回传重叠复测

同一环境和物理卡，基于 `594f784` 加本轮 Python 改动，仍使用模拟权重。B 表示真实
设备探针的行数，服务 TP2、ReplaySSM ring 和请求调度未参与。同步 wall 是每个试验
同步一次所得的数据。Host 提交统计与其分列。

| 探针 | 本轮结果 |
|---|---|
| B48/K5，两组页表，页宽 32/40，25 次 | 上行 15,360 → 384 B，每 rank 节约 97.5%。上传同步 wall p50 0.585 → 0.395 ms。归一化图单测 p50 0.137 ms，换输入逐位相等。提交 p50 0.223 → 0.253 ms |
| B2/K1–7，完整 Draft 图开启页表复用 | 7 档动态重放逐位一致，p50 0.559–0.629 ms，含 prepare、context KV、模拟 backbone 和 selector |
| B48/K5、K7，完整 Draft 图开启页表复用，25 次 | 一个真实 SplitFuse KV group，每请求两私有页，换位置及接受长度后与 eager 逐位一致，p50 0.840 / 0.918 ms |
| B48/K5，FP16 `288×6144` 和 `288×10240`，25 次 | 直接拼接逐位一致。同步 wall p50 分别为 0.281 → 0.194 ms 和 0.231 → 0.132 ms |
| B48/K5，候选交接，16 次每格 | Draft 代理约 0.117/0.401 ms 时，设备路径在所测调度延迟均慢。Draft 约 1.401 ms 时，调度延迟 0/0.5/1.5 ms 的整体 p50 分别为 2.355 → 2.068、4.726 → 4.963、4.494 → 3.167 ms。每格验证了真正填入 target 的候选 ID |

```bash
python3 -m experimental.dflash_310p_ascendc.probe_full_draft \
  --library "$lib" --suite pipeline --batch 2 --k 1 2 3 4 5 6 7 --reuse-target-tables \
  --output /tmp/dflash2-table-reuse-pipeline.json
python3 -m experimental.dflash_310p_ascendc.probe_full_draft \
  --library "$lib" --suite pipeline --batch 48 --k 5 7 --repeats 25 --reuse-target-tables \
  --output /tmp/dflash2-full-pipeline-b48-k57.json
for suite in block_table_reuse context_staging; do
  python3 -m experimental.dflash_310p_ascendc.bench_graph_gaps \
    --suite "$suite" --batch 48 --k 5 --repeats 25 --output "/tmp/dflash2-$suite.json"
done
python3 -m experimental.dflash_310p_ascendc.bench_graph_gaps \
  --suite device_draft_ids --batch 48 --k 5 --repeats 16 --overlap \
  --output /tmp/dflash2-overlap-b48-k5.json
```
