# 310P DFlash2 B64 稳态 decode 对照

服务侧工作负载为 Qwen3.6-35B-A3B W8A8、TP2、DFlash2、ReplaySSM SD、
prefix cache + Mamba align、MNBT 8192、max model len 4200、固定 KV 预算。
用户启动参数为 `num_speculative_tokens=5`，每条请求验证六个位置。
B64 对应捕获档 384 tokens，Top-8 MoE 路由扩展到 3072 行。

## TP2 服务复测

保留上一轮的 35B-A3B W8A8、DFlash2 权重、KV 预算和 prefill 配置。
用 CANN 9.2.1 在容器中重编本轮修改过的两个库。GMM2 复用原镜像
已安装的 310P GMM bundle。

```bash
(
set -e
cann=/usr/local/Ascend/cann-9.2.1
set +o pipefail
source "$cann/set_env.sh"
set -o pipefail
for op in dflash_310p_ascendc replayssm_sd_310p_ascendc; do
  cmake -S "experimental/$op" -B "experimental/$op/build" \
    -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend310P3 \
    -DASCEND_CANN_PACKAGE_PATH="$cann" \
    -DPython3_EXECUTABLE="$(command -v python3)"
  cmake --build "experimental/$op/build" --parallel 1
done

dflash_build=experimental/dflash_310p_ascendc/build
bundle=vllm_ascend/_310p/_operator_libs
mkdir -p "$bundle/lib"
kernel="$dflash_build/lib/libdflash_310p_kernel.so"
if [[ ! -f "$kernel" ]]; then
  kernel="$dflash_build/libdflash_310p_kernel.so"
fi
install -m 755 "$dflash_build/libdflash_310p_torch.so" "$bundle/"
install -m 755 "$kernel" "$bundle/lib/"
python3 - <<'PY'
import torch
import torch_npu

torch.ops.load_library("vllm_ascend/_310p/_operator_libs/libdflash_310p_torch.so")
torch.ops.load_library("experimental/replayssm_sd_310p_ascendc/build/libreplayssm_sd_310p_torch.so")
assert hasattr(torch.ops.dflash_310p, "prepare_target_")
assert hasattr(torch.ops.replayssm_sd_310p, "verify_")
PY
)
```

`--compilation-config` 保留 `FULL_DECODE_ONLY` 并包含 384。各组分别
重启，保持 prefix 热身和请求输入相同。以下开关合并到原有
`--additional-config`，`replayssm_sd`、`dflash_target_handoff` 均沿用 `true`。

| 组 | 相对基线开启的开关 |
| --- | --- |
| Target 图 | `decode_probe_gmm2`、`decode_probe_moe_router`、`decode_probe_replayssm_candidate_pairs` |
| Draft→Target 交接 | `dflash_device_draft_ids`、`dflash_inline_draft_slots`、`dflash_prepare_target_inputs` |
| Draft 尾部 TopK | `dflash_probe_screened_topk` |
| 累计 | 上述三组叠加 |

先各跑一次固定 prompt、greedy 的精度对照，再跑 B64/K5 稳态采样。
性能测量关闭 `dflash_timing_trace`。短诊断将它设为 `true`，并设置
`VLLM_ASCEND_310P_DFLASH_STAGE_TRACE=300`，检查双 rank 的
384 档 FULL 图、`target_input_device_prepare`、`replayssm_sd_310p_verify_cube_pairs`
及 GMM2 的命中。分别记录 Target 图 wall、Draft logits 后的 AIV 任务、
Draft 到下轮 Target 的实际窗口和 event wait。首次复测维持
`dflash_sharded_target_argmax` 的缺省值。若出现 token 分歧，保存
首分歧轮、候选 ID、accepted count 和两 rank 的任务字段。

设备核耗时来自同轮审计，原始两 rank 的时间线未随汇总提供。

| 阶段或热点 | 当前观察 | 对照内容 |
| --- | ---: | --- |
| Verify 图 | wall 约 400 ms，kernel sum 373.58 ms | 20% 对应约 80 ms wall 或 74.72 ms kernel sum |
| GMM1 + GMM2 | 合计 119.08 ms / 80 次，单层 up+gate 约 1.7 ms、down 约 1.2 ms | 单算子与含路由、激活、合并的 MoE 图分别计时 |
| Target paged attention | 69.68 ms / 10 次 | 历史长度、物理页面、六 token 的 verify mask |
| Replay verify / compact | 68.70 / 21.56 ms | 固定真实接受率和 flush 频率后才做进一步归因 |
| Router TopK | 28.19 ms / 40 次 | 后续评估 selected softmax，控制 FP16 並列专家 ID |
| Draft 后 | wall 约 86 ms，kernel sum 5.59 ms | 关联 CPU RPC、D2H、队列与下一轮输入 |
| Draft logits 之后 | AIV_SQE 约 17.5 ms | 通过实际 task/connection ID 关联通信、TopK 或等待 |
| 下轮前 | notify wait 约 5 ms | 查对应 producer 和跨 rank 时间差 |

若 QBMM 单独承担整图 80 ms 目标，其 119.08 ms 需降到约 39.08 ms。
若 QBMM 减半，图 kernel sum 最多回收约 59.54 ms。阶段 wall 和 kernel
sum 使用各自的口径。当前汇总无法计算设备空泡的精确长度。

## MoE 三路消融

现有 prefill 库支持 3072 路由行。这里重用已有的 indexed GMM1 与融合 GMM2，
使用同一组 FP16 激活、NZ INT8 权重和 FP32 scale。以 384 行为主测。
原生、自研 GMM1、自研 GMM2、两者同时启用各自捕获，
用均匀与偏斜路由更新同一地址。分开记录准备完成后的 up/down kernel
和带路由开销的整段 MoE 图。自研 GMM1 的前置量化成本计入整段图。

以下是本地保留的消融记录。服务分派只接入了通过精度检查的 GMM2。

单卡对照在 110 物理卡 1 运行，Ascend310P3、CANN 9.2.1、
torch 2.10.0 CPU、torch_npu 2.10.0.post7。每项交替回放 25 次。
权重为 TP2 形状的合成分片，N/K 分别为 512/2048 和 2048/256。
测试使用 `9348360` 加本轮探针。GMM kernel SHA256 为
`a86810769f0e4ef151fe0a4c56b2cc6abdbe65d8738e18eec07d1a99aecc9284`。

| 路由 | up 原生 → indexed GMM1 | down 原生 → 自研 GMM2 | MoE 全链原生 → 只换 GMM2 |
| --- | ---: | ---: | ---: |
| 256 专家，最多 13 行/专家 | 1.848 → 1.599 ms | 1.202 → 0.965 ms | 3.387 → 3.144 ms |
| 104 专家，最多 30 行/专家 | 1.115 → 0.719 ms | 0.885 → 0.496 ms | 2.279 → 1.909 ms |

GMM2 两种路由都逐位匹配。indexed GMM1 的全链相对 L2 为
1.171% 和 1.174%，超过 1% 的探针门槛。其完整链路单独替换仅
3.387 → 3.362 和 2.279 → 2.133 ms，保留为独立实验。
`"decode_probe_gmm2":true` 是默认关闭的服务消融开关，只对 B64 六
位置的均匀 FULL Target 和匹配的 TP2 W8A8 几何生效。
对照仍需核对两 rank 的实际命中和长跑输出。单卡路由数据下每层
GMM2 省约 0.24–0.39 ms，40 层外推为约 9.5–15.5 ms，
这里的简单外推以前后阶段串行为前提。

## Draft 候选交接

服务基线包含 `"dflash_target_handoff":true`。在同一基础上先增
`"dflash_device_draft_ids":true`，下一组再增
`"dflash_inline_draft_slots":true`。最后一组将 host 调度器需要的占位槽
随已有采样响应交付，省去单独的 take-draft RPC。真实 Draft ID
保留在设备，由下轮根据请求 ID 写入 Target 输入。对照仍保留旁路的
异步 D2H 校验，并在提交下一轮后等对应 event。混批等不满足设备交接
条件的轮次恢复原 RPC。

110 物理卡 0 的 B64/K5 设备交接探针跑了 25 次，实际写入下一轮
Target 的候选 ID 逐位一致。串行代理的原 Host 往返、device 同序、
inline 同序、device 反序分别为 0.709、0.974、0.965、1.289 ms p50。
代理内部没有 EngineCore/worker IPC、真实模型时间或 ReplaySSM
状态折叠，因此不能测出省掉一次 RPC 在服务里实际节约多少。

卡 0 的后续对照使用实际 runner 的候选交接方法，在 producer
图增加 FP16 投影来控制 Draft 在设备上的执行长度。B64/K5 交替
回放 25 次，分别记录 CPU 提交 Target 和两段图完成的时间。
候选重排和动态更新均与 Host 往返逐位一致。

| Draft 代理 p50 | Host → 设备驻留的 Target 提交 p50 | Host → 设备驻留的两图完成 p50 |
| --- | ---: | ---: |
| 0.094 ms | 0.631 → 0.739 ms | 0.924 → 1.122 ms |
| 0.456 ms | 0.836 → 0.746 ms | 1.129 → 1.137 ms |
| 1.580 ms | 1.976 → 0.791 ms | 2.268 → 2.019 ms |

若再加入 0.5/1.5 ms 的 CPU 调度代理，1.580 ms Draft 组的
两图完成时间为 2.722→2.018 / 3.743→2.641 ms。这一结果支持
把下一轮提交与 Draft 尾部重叠。读回校验仍在 Target 提交以后，
本实验没有量化线上 86 ms 窗口，也未包含双 rank 通信。

### 候选校验复用 sampled-token 拷贝事件

同时开启 `dflash_device_draft_ids` 和 `dflash_inline_draft_slots`
时，均匀 greedy 的旧候选校验复用同一 copy stream 上已有的
sampled-token host fence。下一张 Draft 图先排入设备，跨流的
event 依赖保护旧图输出。CPU 在 sampled-token 回读完成后检查旧
候选，再允许新候选覆盖共享 pinned buffer。有暂停行时保存其完整
候选，混批或普通采样可以恢复真实 ID。无法复用 sampled-token
事件的批次仍等待自己的候选拷贝事件。

110 卡 0、Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7，`9348360` 加本地改动。B64/K5、TP2
目标分片的单卡图调度代理。两张 Draft 图共用输出地址，
用不同 ID 核对复用前后两轮的候选，交替采样 25 次。
包含旧 Draft、Target 数据交接、sampled-token D2H 和新 Draft。

| 单个 Draft 代理 | 下一 Draft 提交 p50 | sampled output 就绪 p50 | 下一 Draft 完成 p50 |
| --- | ---: | ---: | ---: |
| 0.837 ms | 1.416 → 1.252 ms | 1.880 → 1.857 ms | 2.392 → 2.242 ms |
| 4.599 ms | 5.086 → 1.212 ms | 5.498 → 5.322 ms | 9.843 → 9.490 ms |

卡 1 的独立 pinned buffer 初版让 sampled output 就绪时间
2.945→3.256 ms，已改为复用共享 buffer。卡 1 复用后的短代理
1.837→1.848 ms，卡 0 的结果显示较长 Draft 主要改善 CPU
提交时点，设备完成只改善约 0.35 ms。该段校验位于下一轮
Target 已提交以后。真实服务的 Draft→Target 86 ms 窗口仍需
结合两 rank 的 scheduler 和设备时间线另行验证。
五项 runner 单测通过，覆盖候选重排、截断、暂停行、回退 CPU mirror、
独立事件与共享事件。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_graph_gaps \
  --suite device_draft_ids --batch 64 --k 5 --overlap --repeats 25 \
  --output /tmp/device-draft-ids-b64-k5.json
```

### 下一轮 Target 输入准备

新增 `dflash_310p_prepare_target`。入参为 B64/K5 的起始位置和 anchor
token、设备驻留候选以及四组已提交的页表。单次 kernel 直接写入
Target 的 input IDs、`int64` 位置、序列长度及各组 slot mapping。
每个设备任务写独占的 32B 对齐区域。

110 卡 1，Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7、vLLM 0.30.0+empty、vllm-ascend 0.30.0。
`9348360` 加本地改动，单 rank B64/K5 合成输入，7 核。四组页长为
640/64/128/64，表宽为 8/72/40/72。预热 5 次、测量 25 次。
比较 CPU NumPy slot 生成、7 次上传和设备 ID scatter，对照单次
header 上传加 kernel。两侧都从已提交页表和设备驻留候选开始。

| 指标 | CPU 准备 | 一次上传 + kernel |
| --- | ---: | ---: |
| Host 提交 p50 | 1.675 ms | 0.241 ms |
| 提交至设备完成 p50 | 2.512 ms | 0.388 ms |

仅回放 kernel 图时 p50 为 0.151 ms，未计 header 上传。跨页、
负页号、padding、固定地址修改输入以及前后 32B 哨兵均通过。
1/7/8 块的正常路径数据逐位匹配。

服务配置在既有设备驻留路径上增加
`"dflash_prepare_target_inputs":true`，并保留
`"dflash_target_handoff":true`、`"dflash_device_draft_ids":true`。
重编 DFlash 算子 bundle。首次在四 KV group、同序、满 64 槽、
每行 5 个驻留 draft 的 batch 命中。其他 batch 继续走原输入准备。
该开关覆盖 ID、pos、seq lens 和 slot mapping 的设备缓冲区。
页表提交、请求调度及其余模型元数据继续沿用框架。
诊断日志用 `target_input_device_prepare` 核对命中。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_graph_gaps \
  --suite target_input --batch 64 --k 5 --repeats 25 \
  --library "$DFLASH_LIB" --output /tmp/dflash-target-input-b64-k5.json
```

配置诊断加 `"dflash_timing_trace":true` 和
`VLLM_ASCEND_310P_DFLASH_STAGE_TRACE=128`，关闭逐层 ReplaySSM .cpu()
状态探针。每组同一时间线用 `summarize_graph_gaps` 统计两个 rank 的
Draft 提交、候选 D2H 提交、inline 发布和下一轮提交。阶段日志开销随
trace 一起存在，正式 A/B 关闭 trace，比较 TTFT、TPOT 和输出吞吐。

用同一次服务运行的合并日志做 TP2 对照。匹配条件为同一步号、
相同的前一轮 Draft 和下一轮 Target 形状，且两侧都走 FULL。
汇总分别报告 Draft 提交到下一轮输入准备、输入准备到 Target 提交、
以及两个 rank 的提交偏差。日志里的 `epoch_ns` 用于在导出的
msprof 时间轴附近找对应任务。它记录的是 host 提交时点。

```bash
python3 -m experimental.dflash_310p_ascendc.summarize_graph_gaps "$SERVER_LOG" \
  --rounds --ranks 0 1 > /tmp/steady-decode-host-rounds.json
```

对原始 msprof JSON 在本机执行下面命令，可返回小文件。按原始
`connection_id` 和 device 查对应 wait/record，再用 stream/task ID
以及开始时间匹配 `op_summary`。图重放多次复用 task ID，开始时间
用于区分不同轮。窗口中分别统计设备任务时长之和、时间并集，以及
排除等待和 signal 后的工作并集。仅重叠的通信或 TopK 会单独列出。
如没有对应的 `op_summary`，可省略该参数。

```bash
python3 scripts/replayssm/audit_310p_decode_trace.py "$MSPROF_JSON" \
  --op-summary "$OP_SUMMARY" --start-us "$START_US" --end-us "$END_US" --min-ms 1 \
  > /tmp/steady-decode-events.json
```

在 110 物理卡 1 用 B64×5 个采样位置、词表 248320 的 TP2 单
分片模拟 FP16 logits，输入形状 `[320,124160]`，25 次图回放。
本地 TopK8 为 8.475 ms，TopK16 为 17.465 ms。对词表拆为
2/4/8 段后再合并，TopK16 为 17.159/17.213/17.149 ms，
该输入的候选值和 ID 逐位一致，TopK8 各变体略慢。
17.465 ms 与审计的 17.5 ms 接近，仍需核对实际 checkpoint 的
`selector_top_k` 及对应 task。此探针不含候选 AllGather 或 rank 等待。

额外只抓 TopK16 的 4 次 replay，图 Event p50 17.583 ms。
msprof 的 `aclnnTopkV2_TopkV2AiCore_TopKV2` 同时出现两条
设备任务。AIC 约 14.40 ms，AIV 约 17.40 ms，两条任务的区间
重叠。首个重复可在 stream 26 task 7 和 stream 28 task 2
复核。本地 TopK 已能产生接近目标时延的 AIV 任务，真实服务中
是否为同一个任务仍以对应 rank 的 track 为准。独立 profile
在服务器约占 2 MiB。

对 4 次实际 ACLGraph replay 重做任务关联。AIV 为 stream 45 /
task 3，FP16 `[320,124160]` 的 TopKV2，p50 17.400 ms。
stream 22 / task 5 的 EVENT WAIT p50 为 2.997 ms。每次都找到
同设备、同 `connection_id=376` 的 stream 45 / task 4 EVENT
RECORD，其开始时间与 wait 结束相差不到 1 µs，前一条计算任务
均为该 AIV TopK。合法输入最终筛选版的另一份单卡 CSV 中，
重复的 stream 17 / task 2 EVENT WAIT p50 为 1.182 ms，
所有等待最大 1.211 ms。真实 TP2 trace 的 5 ms notify 仍需
核对对应 rank 和 producer。

在原生四次回放的 74.930 ms 窗口中，设备 task 时长之和
139.247 ms，时间并集 69.639 ms。按 task sum 推导空泡会重复
计算 AIC/AIV 重叠部分。

## DFlash2 词表分块筛选

320 行、124160 列的 FP16 分片每 128 列做两段最大值归约，
每行只收集最大值排名前 16 的块。未选块有至少 16 个其他块
的最大值不低于它。收集时保持原词表顺序，并列结果按原生路径
的索引顺序复核。TP 通信和全局候选合并使用原路径。

310P 小形状 TopK 可用 `-65504` 填空位。单次 ReduceMax
在稀疏输入中也会在部分全负无穷块上产生该值。直接区分完整
词表的原始 FP16 位模式能恢复边界正确性，代价约 16.23 ms。
最终版将 128 列拆成两段归约，再对真实最小有限值与负无穷
分别补齐候选。用原始 token ID 回查 FP16 分数。

| 110 单卡图回放，B64/K5 | 原生 p50 | 分块 p50 |
| --- | ---: | ---: |
| 320×124160，TopK16，从已有 logits 开始 | 17.472 ms | 4.319 ms |
| FP16 NZ LM head + 实际候选入口 + selector，模拟 TP peer | 23.669 ms | 10.273 ms |

各测 25 次。前一组动态重放覆盖随机、块内/跨块并列、全等、
正负零、NaN、正负无穷及仅少数有限值的输入，候选 ID 和
分数全部匹配。后一组三个动态输入的候选、分数和最终草稿
均逐位一致。真实 TP2 通信与服务时延待复测。

单独采样最终筛选图，Event p50 为 4.370 ms，最长的 TopKV2
AIV 任务为 0.295 ms。两段 ReduceMax p50 为 1.104 和 0.069 ms。
其余开销包含 AI CPU 的 Equal、NotEqual、BitwiseAnd 和 RightShift。
原生局部 TopK 的 17.40 ms AIV 任务与用户观察接近，服务
SQE 的归属需要同一轮的 task ID。

验证命令使用当前容器中的源码和 CANN 9.2.1，无需重编 C++ 库。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_selector_topk \
  --batch 64 --k 5 --selector-top-k 16 --chunk-screen 128 --repeats 25 \
  --output /tmp/dflash2-screened-topk.json
```

服务对照在现有 `--additional-config` 中加入
`"dflash_probe_screened_topk":true`。该开关默认关闭，适用于
310P MRv1 DFlash2、TP2、320 行、124160 列、无词表尾部 padding、
FP16 连续 logits 和 TopK16。两 rank 记录相同的 capture 档位，
对比 logits GEMM 后的 AIV 任务、整段 selector、Draft 到
下一次 Target 提交以及候选 token 一致性。图间时间用相同
轮次的 timeline 直接测量。

## Verify 分片 ArgMax

vLLM 0.30 `LogitsProcessor.get_top_tokens` 的实现先在各 rank
取最大分数和 token ID，再 AllGather 每行两个 FP32 值。按
TP2 FP16 词表 `[384,124160]` 估算，每 rank 的 AllGather
输入从 90.94 MiB 降到 3 KiB。LM head 的 GEMM 仍需执行。
服务用途限定为无 grammar、无请求 logprobs、无改变 argmax
的处理器及无 NaN 统计的均匀 greedy verify。

补测发现 310P 的 `max(dim)` 在全 `-Inf` 行可能返回
188671，超出本地 124160 词表。服务候选现在用 `argmax` 取 ID，
再 `gather` 对应分数。按 rank 顺序合并候选，保持同分时优先较小
token ID。末尾 padding 就地设为 `-Inf`，使本地分片保持连续。

卡 1 单设备模拟两份完整分片时，覆盖并列、尾部 padding、Inf、
NaN 和所有拒绝位置，候选及采样输出与全词表路径逐位一致。
无 padding 的 25 次 ACLGraph Event p50 为全词表 ArgMax
1.204 ms、本地 ArgMax 加取分 0.662 ms、本地归约加模拟合并
0.823 ms。17 列尾部 padding 时，服务归约加模拟合并为 0.900 ms。
双 rank CPU Gloo 用 384×128/分片、17 列 padding 验证了跨进程
通信内容及输出一致性。110 的 HCCL AllGather 在初始化通信器
时报告 32 字节设备内存分配失败，真实 TP2 通信时延未测。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_verify_argmax \
  --local --tail-padding 17 --output /tmp/verify-local-b64-k5.json
torchrun --standalone --nproc-per-node=2 \
  -m experimental.dflash_310p_ascendc.bench_verify_argmax \
  --gloo --shard-vocab 128 --tail-padding 17 --output /tmp/verify-gloo.json
HCCL_CONNECT_TIMEOUT=120 torchrun --standalone --nproc-per-node=2 \
  -m experimental.dflash_310p_ascendc.bench_verify_argmax \
  --graph --output /tmp/verify-b64-k5.json
```

服务消融只加 `"dflash_sharded_target_argmax":true`，保留
`"dflash_target_handoff":true`。该开关默认关闭。适配标准
TP2 Qwen3.5 架构上的均匀 FULL greedy verify，跳过需要全
logits 的采样、诊断及结构化输出请求。用 `dflash_timing_trace`
核对两 rank 的 `target_shard_argmax_enqueued`，固定历史比较
accepted tokens，另开无 trace 的 A/B 测 Verify 后通信及整轮时间。

卡 1 的 TopK16 补测使用相同 logits。原生 sorted 为 17.608 ms，
先 unordered TopK 再把 16 候选排序为 17.840 ms。两者候选
顺序与值相同。拆 2/4/8 段再合并为 17.288/17.358/17.325 ms，
暂保留原生 Draft 路径。

## Target MoE 路由

卡 1 的单算子探针使用 `[384,256]` FP16 logits、TopK8，
复用 prefill 的 `TopK(logits) → FP32 softmax(选中值) → FP16`。
与 `MoeGatingTopKSoftmax → renormalize` 各预热 4 次、
交替回放 25 次，ACLGraph Event p50 为 **0.766→0.128 ms**。
随机和人工构造边界同分两组各 384 行，按专家 ID 对齐后
专家集合完全一致，权重最大绝对差 0.000244。若 40 层都复现
单算子差值，串行外推约 25.5 ms。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_selector_topk \
  --router-only --output /tmp/router-384.json
```

补测完整图包含 TopK、重归一化、dispatch、原生 up、SwiGLU、
down 和 unpermute。卡 1 仍使用 384×8=3072 行、CANN 9.2.1、
相同 W8A8 TP2 分片，配对回放 25 次。

| 路由 | 原生 | 只换 GMM2 | 只换 FP16 softmax 后 TopK | 两项叠加 | 叠加相对 L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256 活跃专家，最大 23 行/专家 | 4.068 ms | 3.828 ms | 3.436 ms | **3.199 ms** | 0.01785% |
| 104 活跃专家，最大 40 行/专家 | 3.018 ms | 2.588 ms | 2.364 ms | **1.957 ms** | 0.00486% |
| 近并列压力，最大 115 行/专家 | 5.933 ms | 4.712 ms | 5.279 ms | **4.083 ms** | 0.01209% |

压力组的 logits 路径有 82/384 行的专家集合不同。FP16 概率上
做 TopK 的三组专家集合与顺序均一致，整层输出最大差 0.000488。
同一配置的 eager 与 graph 更新输入后一致。两项叠加在通常的
两个路由分布中每层省 0.87–1.06 ms，40 层串行外推约
34.7–42.4 ms，真实 Verify graph 的 20% 目标仍需独立验收。

```bash
python3 -m experimental.gmm_310p_ascendc.bench_decode_graph \
  --library "$GMM_LIB" --rows 384 --repeats 25 --output /tmp/moe-b64-k5.json
```

TP2 服务保留原 B64/K5 的配置与 KV 预算，确保 384 capture
descriptor 实际命中。在现有 `--additional-config` JSON 上分开
试 `"decode_probe_moe_router":true` 和 `"decode_probe_gmm2":true`，
最后同时开启。两项默认关闭。对照同一固定历史，记录两 rank 的
图时延、专家路由、token 输出和长跑 TPOT，再测试自由生成。

## Target 同流 Replay

310P 覆盖了 MRv1 基类 forward，原先没有把 attention backend
绑定到 Target ACLGraph wrapper。已有 `dflash_target_handoff`
在判断同流回放时因此执行了 legacy 路径。修复只用于
DFlash FULL、开启 handoff、同步调度且没有 host 更新任务的图。
仍需要 host 更新任务的图走原有顺序，请求布局改变的等待也保留。

卡 0 通过实际 `NPUModelRunner310._model_forward` 和
`ACLGraphWrapper` 执行 B64/K5 两张合成图。动态输入回放逐位
一致，确认命中 `target_device_metadata_replay`，并绕过
`target_graph_update_wait`。25 次 p50 如下。

| Draft 代理 | CPU 提交下一 Target | 两段完成墙钟 |
| --- | ---: | ---: |
| 更新 384 行元数据 | 388.4 → 66.8 µs | 556.7 → 169.4 µs |
| 先跑 32 次 FP16 matmul 再更新 | 1,017.5 → 75.6 µs | 1,143.0 → 857.0 µs |

这组验证 host 可以在设备依次执行两段图时提前提交。实际
服务仍需将这段 host 时间与设备时间线对齐，并核对 86 ms
中的其余 RPC、D2H、批处理和等待。Draft 首次图回放日志同时
记录 checkpoint 的 `selector_top_k` 和候选查询行数。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_graph_gaps \
  --suite target_replay --batch 64 --k 5 --overlap --repeats 25 \
  --output /tmp/target-replay-overlap.json
```

对照分派修复时，两侧配置都保留 `"dflash_target_handoff":true`，
以修复前后的代码作为 A/B，避免把已有 handoff 优化误算到本次。
两 rank 的 `target_device_metadata_replay` 应出现在 384-token
稳态批次，统计同批是否仍记录 `target_graph_update_wait`。

## Target PagedAttention

110 卡 1，Qwen TP2 单 rank 全注意力几何，8 个 query head、
1 个 KV head、head dim 256。B64，每请求验证六位置，context
3504–3898，前 1536 tokens 共享页，实际 KV 为 FP16 FRACTAL_NZ。
原生压缩 SplitFuse v2 图 p50 **6.498 ms**，服务审计 6.968 ms。
CPU FP32 reference 最大绝对误差 0.000937，混合容差通过。
按每组 8/16/32 请求拆调用为 6.956/6.662/6.539 ms。
同地址反转上下文长度及页表后，三组仍与未拆图逐位一致。
本方向保留单次调用。

128-token 物理页在 eager 基线的 ATB setup 失败。
ATB 要求 `block_size * head_size <= 128 * 128`，head dim 256
使本路径最大物理页长为 64。这里的页长是 attention kernel
的物理粒度，可以小于 KV planner 的逻辑 block。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_target_attention \
  --mask compressed --cases verify_b64_k5 --max-len 4224 --page 64 \
  --split-batch 8 16 32 --output /tmp/attention-page64.json
```

## ReplaySSM Cube 的历史长度对照

110 卡 0，重建 `934836086a029f6697c3ed3a30efd0efb17d56cf` 的
`verify_cube` 和 `compact_cube`，CANN 9.2.1，7 核，Verify
tile 参数 64，Compact 状态布局 tile32，FP16 state/D/K、FP32 G。
先跑 K5 B2 smoke，再跑 B64；预热 5 次、Event 采样 25 次。
独立请求 ring 长 32，checkpoint 与 ring 槽分开，跨尾保留原布局。

| 合成负载 | 候选 | flush 行 / 历史总数 | Cube Verify | Vector Compact | Cube Compact |
| --- | ---: | ---: | ---: | ---: | ---: |
| 零历史 | 384 | 0 / 0 | 1.555 ms | 0.051 ms | 0.051 ms |
| 混合历史和宽度 | 208 | 16 / 128 | 1.606 ms | 1.717 ms | 0.360 ms |
| 每行历史 5–6 | 384 | 64 / 352 | 2.395 ms | 4.454 ms | 1.171 ms |
| 满历史 | 384 | 64 / 1024 | 4.035 ms | 12.590 ms | 1.346 ms |

K5 smoke、CPU reference、graph 重放、cursor metadata 和
未 flush checkpoint 逐位不变均通过。计时为隔离单层，未包含
端到端框架、TP 通信或真实请求接受分布。这组数据表明 Verify 的
历史计算仍有明显增量。对应源码的历史 dot 与逐次投影更新可以
按 history 作为单因素分开测量。

```bash
python3 experimental/replayssm_sd_310p_ascendc/run.py --library "$REPLAY_LIB" \
  --mtp 5 --batch 64 --stage capacity_perf --capacity-workload steady \
  --tile-v 64 --status-variant 2 --compact-variant 4 --warmup 5 --iterations 25 \
  --output /tmp/replay-b64-mtp5-steady.json
```

镜像使用导出的源树时，可通过 `--source-commit` 记录实际编译的
kernel revision。正常 Git checkout 从 HEAD 读取。

同一稳态 case 在 110 卡 1 单独采 `PipeUtilization`。以下为
`op_summary.csv` 中对应任务的 p50，执行单元可重叠。

| 算子 | 样本 | Task | Scalar | Vector | Cube MAC | MTE2 | MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cube Verify | 20 | 2347 µs | 1657 µs | 1740 µs | 10 µs | 291 µs | 202 µs |
| Cube Compact | 10 | 1137 µs | 1030 µs | 324 µs | 10 µs | 295 µs | 392 µs |
| Cursor | 20 | 222 µs | 199 µs | <1 µs | 0 µs | 58 µs | 29 µs |

这组数据与 Verify 源码的逐历史 Vector dot 及投影更新对应，
尚未解析指令级关键路径。可优先单独验证 `K_history @ [K | Q]`
是否能复用现有 Cube 的 RHS，输入 FP16、输出 FP32，保留原历史
递推顺序，直接比对 out、D/K/G、checkpoint 及下一轮重建。

### Verify 的 Cube 内积消融

`--status-variant 3` 用一次 `Mmad` 计算历史与候选 K 对整块
`[K | Q]` 的内积。该路径复用原来的 L0B 数据，将左侧补到
16 或 32 行，FP16 输入、FP32 累加。后续历史重放和候选递推
保持原顺序。可与 `--status-variant 2` 在同一构建中配对比较。

110 卡 1，Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7。`9348360` 加本地消融，7 核，
同用 Cube Compact。单 rank TP2 几何为 8 K heads / 16 V heads，
FP16 checkpoint/D/K、FP32 G，独立 32 槽 ring，base 29。
稳态 B64、6 候选/行、32 行历史为 5、32 行为 6，64 行 flush，
一共折叠 352 条历史。每项预热 5 次、Event 采样 25 次。

| 稳态 B64/K5 | 原 Cube Verify | Cube 内积 |
| --- | ---: | ---: |
| Verify p50 / p90 | 2.396 / 2.405 ms | 2.305 / 2.320 ms |
| Verify + Compact + Cursor p50 / p90 | 3.733 / 3.782 ms | 3.625 / 3.666 ms |

两条路径的输出和 D ring 对 CPU 参考最大绝对误差分别为
3.81e-6 和 1.22e-4，checkpoint、K/G ring 全部精确匹配。
稳态 Verify 省 3.8%，三算子合计省 2.9%。服务侧仍使用现有分派。

| 其余 B64/K5 合成负载 | 候选数 | flush 行 / 历史总数 | Verify p50 原路径 → 消融 | 三算子合图 p50 原路径 → 消融 |
| --- | ---: | ---: | ---: | ---: |
| 零历史 | 384 | 0 / 0 | 1.551 → 1.572 ms | 1.774 → 1.796 ms |
| 混合历史和宽度 | 208 | 16 / 128 | 1.605 → 1.592 ms | 2.114 → 2.110 ms |
| 满历史 | 384 | 64 / 1024 | 4.020 → 3.747 ms | 5.465 → 5.178 ms |

K3/K5/K7 的 B2 smoke 各 8 项、K5 的 B1 24 轮 sequence、
K5 的 B2 4 组动态图以及 B64 对照均通过。零历史 Verify 慢
1.4%，混合组收益接近测试波动，满历史 Verify 省 6.8%。
保留消融入口用于后续有历史的批次对照。

```bash
python3 experimental/replayssm_sd_310p_ascendc/run.py --library "$REPLAY_LIB" \
  --mtp 5 --batch 64 --stage capacity_perf --capacity-workload steady \
  --tile-v 64 --status-variant 3 --compact-variant 4 --warmup 5 --iterations 25 \
  --output /tmp/replay-cube-dots-b64-k5.json
```

### Verify 的批量历史投影

变体 4 复用变体 3 的 K/Q 内积。每个 value head 将历史 D 面板
转置，与乘过衰减后缀的内积做 `Mmad`。checkpoint 投影一次乘上
总衰减，再加 Cube 结果。历史系数写入 FP16 Cube 输入，乘积、
checkpoint 缩放和候选递推用 FP32。保留原 ring 写回和候选提交。

110 卡 1，Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7。`9348360` 加本地消融，TP2 合成分片，
7 核，Cube Compact、FP16 checkpoint/D/K、FP32 G、独立 32 槽 ring。
B64/K5，同库对照变体 3 与 4，预热 5 次、Event 采样 25 次。

| 负载 | 候选数 | flush 行 / 历史总数 | Verify p50 | Verify + Compact + Cursor p50 |
| --- | ---: | ---: | ---: | ---: |
| 零历史 | 384 | 0 / 0 | 1.582 → 1.572 ms | 1.808 → 1.799 ms |
| 混合宽度 | 208 | 16 / 128 | 1.594 → 1.342 ms | 2.104 → 1.854 ms |
| 稳态历史 5/6 | 384 | 64 / 352 | 2.302 → 1.913 ms | 3.634 → 3.240 ms |
| 满历史 | 384 | 64 / 1024 | 3.739 → 1.986 ms | 5.149 → 3.403 ms |

K3/K5/K7 的 B2 smoke、K5 的 B1 24 轮 sequence 和 B2 四组
动态图均通过。B64 四组的输出误差峰值为 3.81e-6，D ring
误差峰值为 1.22e-4。满历史组的这两个误差峰值均比变体 3
高一倍，仍在原门槛内。稳态两项误差峰值一致。
混合和满历史的收益随实际历史长度增加，零历史变化小于 1%。

服务使用 `"decode_probe_replayssm_cube_history":true` 打开消融，
同时保留 `"replayssm_sd":true`。只覆盖 K5、384 行、纯投机
验证的 64 槽批次。更新源码后在新构建目录重编 310P ReplaySSM
库，部署到服务使用的 `experimental/replayssm_sd_310p_ascendc/build`。
镜像内配置字段测试通过。实际服务 adapter 在卡 1 用 B64/K5 的
合成 GDN 输入完成单 rank 图捕获、回放及 CPU reference 比对，
状态码和 G ring 精确匹配。整模 TP2 服务尚待测量。
在 profiler 中核对 `replayssm_sd_310p_verify_cube_history` 的
命中，并比较 TP2 两 rank 的 Verify graph 墙钟和固定历史输出。
需要逐张量 teacher-forcing 时，trace 配置显式指定
`"status_variant":4, "tile":64`。这一路用于单请求精度定位。

```bash
python3 experimental/replayssm_sd_310p_ascendc/run.py --library "$REPLAY_LIB" \
  --mtp 5 --batch 64 --stage capacity_perf --capacity-workload steady \
  --tile-v 64 --status-variant 4 --compact-variant 4 --warmup 5 --iterations 25 \
  --output /tmp/replay-cube-history-b64-k5.json
```

### Verify 的候选双列递推

变体 5 复用变体 4 的 checkpoint 投影和 Cube 历史折叠。候选阶段
仅取当前 token 的 K 和 Q 两个投影列，保留已算出的 FP32 delta。
将 gate 衰减后缀并入前序候选的系数，再用 FP32 Axpy 累加。
后缀由连乘获得，零衰减时也不需要除法。D/K/G ring 和 FP16
输出的写回规则沿用原方案。

使用 `9348360` 加本地消融，110 两张 Ascend310P3，CANN 9.2.1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7。TP2 合成分片，B64、
DFlash K5（六个 verify 位置）、7 核、FP16 checkpoint/D/K 和
FP32 G，独立请求 ring 长 32，起始物理索引 29。64 行均触发 flush，
历史 pos5/6 各 32 行。固定 Cube Compact，预热 5 次、Event 采样 25 次。

| 设备 | Verify p50，变体 4 → 5 | Verify p90，变体 4 → 5 | Verify + Compact + Cursor p50 |
| --- | ---: | ---: | ---: |
| 卡 1 | 1.940 → 1.505 ms（−22.5%） | 1.979 → 1.520 ms | 3.240 → 2.821 ms（−12.9%） |
| 卡 0，含原生对照 | 1.938 → 1.520 ms（−21.5%） | 1.986 → 1.594 ms | 3.275 → 2.848 ms（−13.1%） |

卡 0 同输入的 native V310 为 5.869 ms，grouped RGDR 为 2.579 ms。
这组为适配 grouped 的输入 ABI，各路共用经 FP16 舍入的当前 gate。
原生与 grouped 计时前从同一 checkpoint 和历史恢复初始 state，
计时包含各自的候选状态写回。卡 1 保留 FP32 gate。

两个稳态对照的 Verify 输出最大绝对误差均为 3.81e-6，
D ring 为 1.22e-4，K/G 和 checkpoint 与 reference 精确一致。
按卡 1 的单层差值估算，相对批量历史版再省约 13 ms／30 层。
真实 TP2 请求的 flush 分布和整图墙钟仍待测量。

卡 1 的 B64/K5 额外覆盖三组负载，均达到 p50 和 p90 验收。

| 负载 | 候选数 | flush 行 / 历史总数 | Verify p50 | Verify + Compact + Cursor p50 |
| --- | ---: | ---: | ---: | ---: |
| 零历史 | 384 | 0 / 0 | 1.580 → 1.167 ms | 1.803 → 1.381 ms |
| 混合宽度 | 208 | 16 / 128 | 1.344 → 1.087 ms | 1.859 → 1.609 ms |
| 满历史 | 384 | 64 / 1024 | 1.986 → 1.564 ms | 3.377 → 2.957 ms |

零历史的输出最大误差由 1.91e-6 增至 3.81e-6，D ring 峰值
保持 1.22e-4，均通过原有容差。K3/K5/K7 B2 smoke、K5 B1
24 轮 sequence 和 K5 B2 四组动态图通过。

卡 1 另用 msprof PipeUtilization 交替回放三版 Verify，各 16 次。
以下为同一 B64/K5 稳态的设备 task p50，执行单元时间有重叠。

| Verify | Task | Scalar | Vector | Cube MAC | MTE2 | MTE3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 变体 2，原服务 Cube | 2343.0 µs | 1658.1 µs | 1740.5 µs | 10.3 µs | 283.9 µs | 198.7 µs |
| 变体 4，批量历史 | 1853.0 µs | 1446.3 µs | 1169.0 µs | 15.6 µs | 314.4 µs | 212.7 µs |
| 变体 5，候选双列 | 1424.5 µs | 1234.9 µs | 607.1 µs | 15.6 µs | 317.0 µs | 221.0 µs |

候选双列使 Vector 相对变体 4 下降 48.1%，Scalar 下降 14.6%，
Cube MAC 持平。Scalar 仍是最长的执行单元统计。相对原服务变体 2，
按 30 层串行累计，单算子 task 差值约为 27.6 ms。
再叠加前面 MoE 路由和 GMM2 的单层代理估计，总差值约 62–70 ms，
相当于 400 ms Target 图的 16%–18%。真实收益取决于 TP2 服务里的
专家路由、GDN 历史、各阶段重叠和数据依赖。

服务通过 `"decode_probe_replayssm_candidate_pairs":true` 打开此变体，
同时保留 `"replayssm_sd":true`。只覆盖 DFlash K5、384 行、纯投机
验证的 64 槽批次。两项 Verify 消融同时开启时选变体 5。
先在新构建目录重编 310P ReplaySSM 库，部署 Torch binding 和其
`lib/` 下的 kernel 到服务使用的构建目录。profile 中确认
`replayssm_sd_310p_verify_cube_pairs` 的命中。数值定位可在 trace
中显式选择 `"status_variant":5, "tile":64`。

`init_ascend_config` 实际配置测试通过。卡 0 使用合成 GDN 输入
调用服务 adapter，B64/K5 单 rank 图捕获和回放通过。
out/D/checkpoint 最大误差为 3.81e-6／1.22e-4／6.10e-5，
K/G 和 Verify、Compact 状态码精确匹配。

```bash
python3 experimental/replayssm_sd_310p_ascendc/run.py --library "$REPLAY_LIB" \
  --mtp 5 --batch 64 --stage capacity_perf --capacity-workload steady \
  --tile-v 64 --status-variant 5 --compact-variant 4 --warmup 5 --iterations 25 \
  --output /tmp/replay-cube-pairs-b64-k5.json
```

## Target 组合图

在同一张图中依次调度三组 Replay Verify→Compact＋MoE，最后运行一组
SplitFuse＋MoE。输入为 B64、K5、384 个 verify 位置，MoE 每层路由
3072 行，四份权重各自独立。Attention 复用约 3.6k context、1536
共享前缀、64-token page。Replay 每层包含 352 个 history 位置、
64 行 flush、从 base29 跨 ring 尾。Checkpoint 在计时前恢复。

原服务 Verify v2/Compact v4 和原生 MoE 是基线。分别切换
FP16 softmax 后 TopK＋GMM2、Verify v5，以及两者叠加。
均匀和偏斜路由使用相同图地址，各配置的回放与 eager 比对，
Replay 输出和 cache 根据 CPU recurrence 校验。
这是四层算子调度代理，各层使用独立的合成输入，计时仅覆盖所列算子。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_target_graph \
  --gmm-library "$GMM_LIB" --replay-library "$REPLAY_LIB" \
  --device 0 --repeats 25 --output /tmp/target-graph-b64-k5.json
```

110 物理卡 1，CANN 9.2.1，torch 2.10.0+cpu、torch_npu 2.10.0.post7。
四组形状相同，交替回放 25 次，以下为设备 event p50。

| 路由 | 基线 | 路由＋GMM2 | Verify v5 | 全开 | 全开降幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 均匀 | 33.779 ms | 30.150 ms | 31.013 ms | 27.425 ms | 18.8% |
| 偏斜 | 29.302 ms | 24.998 ms | 26.578 ms | 22.298 ms | 23.9% |

两组专家 ID 和顺序均一致，MoE 最大相对 L2 为 0.01954%。
Replay 输出和 cache 的最大绝对误差为 1.22e-4，两个状态码缓冲区
逐元素一致。按 40/30/10 层数量线性扩展，可估计约 63.5–70.0 ms
的绝对差，即约 400 ms 服务基线的 15.9%–17.5%。真实 TP2 整图
验收还需要完整模型、rank 通信和正常服务输入。
