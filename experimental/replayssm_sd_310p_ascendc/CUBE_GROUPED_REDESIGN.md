# Ascend310P3 ReplaySSM SD 算子重设计

目标是降低 TP2、W8A8、MTP3/7 下的 Replay verify 和 compact 开销，
重点测 B32、B64 和 B128。沿用 CANN 9.2.1、FP16 checkpoint/D/K 和 FP32 G ring，
以及 16 条逻辑历史、32 个物理位置的独立请求 ring。

## RGDR 实测给出的依据

在 B32、相同输入的 msprof 对照中，`cube-grouped` 的 MTP3/7 p50
为 1.323/2.534 ms，原生 V310 为 1.957/3.859 ms，旧 Cube DEQ
为 5.783/11.402 ms。Grouped 的 Scalar 为 0.468/0.926 ms，
约为旧 Cube 的十分之一。这轮同时改变了 task 划分、state tile 和搬运，
各项收益需要独立消融才能归因。

可复用已验证的双 value head 分组、整窗载入、FP16 RHS 的 NZ→ZN
`LoadData2D`、L0B 复用、L0C→UB 单次搬运和连续写回。
现有 Replay verify 已经给一个 value head 复用 Q/K 于多个 V tile。
310P 的首要改动是跨两个共享 Q/K 的 value heads 复用，并将当前窗口的
所有 checkpoint 投影合成一次矩阵乘，减少 Scalar 发指令和逐 token 的等待。

## Verify 首版

每个 task 对应 `(request, key head)`，负责两个 value heads。
整窗读入 Q/K/V/g/beta，只读取一次行元数据和共享 K ring。
保持原有独立 checkpoint slot 和 ring slot，按 base 处理 ring 跨尾。
输入长度可以短于物理窗口，padding 行保持零输出和既有 status 行为。

把一轮实际候选的 K/Q 组织为列矩阵 `B=[K_window^T | Q_window^T]`，
补齐到 16 列。MTP3 有最多 8 列有效，MTP7 有最多 16 列有效。
两个 value heads 顺序复用同一份 L0B。每个 head 采用完整 V=128，
用 `LoadData2D → Mmad → L0C → UB` 算 `H_checkpoint B`。
FP16 输入、FP32 L0C 累加，结果以 FP32 搬出。

用 `α_i=exp(g_i)` 和 FP32 后缀积，把历史贡献加到投影上：

```text
w_i = product(α_j, j > i)
P = product(α_i) * (H_checkpoint B) + sum_i w_i d_i (k_i^T B)

for t in actual_window:
    P = exp(g_t) * P
    d_t = beta_t * (v_t - P[:, K_column(t)])
    P += d_t (k_t^T B)
    y_t = P[:, Q_column(t)] / sqrt(128)
```

候选之间的递推仍按 token 顺序。共享 key head 的 `k_i^T B` 和
`k_t^T B` 对两个 value heads 只算一次。首版保留 FP32 历史修正和
小矩阵更新，可先用批量 Vector 实现；把这些 dot 或历史修正另行交给
Cube 时，再评估 FP16 中间量的舍入。状态写回仅包括输出、候选 D/K/G
ring 和 status，verify 不写 checkpoint，也不生成每个候选的全量 state。
当前 token 的输出取出后，后续更新可跳过已消费的 K/Q 列。首次上机
同时记录短窗与满窗，因为补齐 16 列的固定成本在短窗中占比更大。

按 310P3 硬件矩阵估算，一个 head 的 FP16 checkpoint L0A 为
32 KiB，FP16 RHS L0B 为 4 KiB，FP32 L0C 结果为 8 KiB。
这些是矩阵载荷，实际 UB 还需计入队列、历史 K/D、两头共享缓冲、
bank 对齐和编译器分配。两头依次使用同一份 L0A/L0C workspace。
V=128 为首选，若 CCE 资源或上机时延不合适，用 V=64 做同口径对照。

### 与逐 token Cube 更新的比较

另一条可复用路径是先从 checkpoint+ring 恢复完整 state 到 UB，
再复用 RGDR grouped 的逐 token 单圈 Cube。它适合做易读的对照实现，
但每个候选都要把更新后的 state 重新打包送入 L0A，且需要处理 FP32
工作 state 到 FP16 Cube 输入的舍入。首版选择整窗投影，使每 head
只搬入一次 checkpoint，避免这条逐 token 的大矩阵往返。

## Compact 与 cursor

Compact 第一版仍独立 launch，沿用 `(request, key head)`，
先读一次 metadata。对于 `flush=0` 或 `pos=0` 的行只处理 status。
重路径按 ring 跨尾拆成至多两段，批量载入 K/D/G，再算 FP32 后缀积。
代数上等价的折叠为：

```text
H_commit = product(α_i) * H_checkpoint + sum_i w_i d_i k_i^T
```

先做 FP32 批量 Vector 折叠。随后测试以历史为短 K 轴的 Cube rank 更新。
FP16 D/K 可直接作为 Cube 输入，但不能把 FP32 后缀权重静默折进 FP16 D
或 K。先用 FP32 权重路径作为精度参照。Cube 候选如需在上 Cube 前
将带权 D 转成 FP16，单独记录并比较 checkpoint 和下一轮重建误差。
验证端应保留 FP32 Vector 折叠作为基线。按状态块整块写 status，
去掉当前每 V tile 的 32B status 读改写。

Cursor 保留当前语义和调用点。它按上一轮接受数决定本轮 pos/base/flush。
verify 写入本轮候选，compact 只折叠本轮开始时的已提交历史，
候选仍留在原 ring 位置。等独立 verify 和 compact 在 MTP3/7、
混合 flush、跨尾和多轮接续均通过后，再评估在同一 task 中复用
checkpoint 与 history 的 verify→compact 融合。

## 算子验收

本地用 60 个 CPU 用例比对了整窗投影公式和现有 recurrence reference。
覆盖 MTP3/7、短窗与满窗、5 个历史长度、3 个 ring base 和两种 flush。
FP64 投影转 FP16 后的输出和 D ring 逐元素一致。FP64 后缀积折叠与
现有 FP32 compact reference 的 checkpoint 最大绝对差为
`3.05e-5`。310P3 的 Cube 累加、UB 布局和服务级精度仍需单独验证。

1. 先以 CPU FP64 recurrence 对照整窗投影和后缀积公式，再验证设备路径。
   检查 `out`、D/K/G ring、status、checkpoint、下一轮重建 state。
   覆盖 pos 0/1/7/12/16、跨尾、短窗、padding、混合 flush、
   checkpoint/ring 槽号不同、拒绝、全接受及 slot 重用。
2. 用相同输入分别抓 V12 verify+compact+cursor、新 verify 配旧 compact、
   新 verify+新 compact，并保留原生 V310 和 RGDR `cube-grouped`。
   B32/B64/B128 × MTP3/7，先测固定长度和 flush，再测服务采样的分布。
   统计单次 task p50/p90、实际 rows/length/pos、flush 行数与
   `sum(flush*pos)`。分别看 Scalar、Vector、MTE、Cube 和可用 L2 指标。
3. 新版本需要在目标高并发和两档 MTP 下改善三算子合计，且通过多轮正确性。
   `cube-grouped` 是服务性能的额外参照。算子收益通过后，再做同预算
   和同有效并发的服务复测。

## 整窗 Cube verify 首版上机清单

首版实现独立算子 `replayssm_sd_310p_verify_cube`。使用
`--status-variant 2 --tile-v 64` 选择，64 指兼容 V12 的 status ABI。
实际 Cube V tile 为 128。每个 core 串行处理同一 status 块里的两对
value heads，每对复用一次 L0B。K 固定在 0–7 列，Q 固定在 8–15 列。
首版用批量 FP32 Vector 计算共享 dot，并按历史顺序在投影上更新，
历史衰减的 Scalar 系数暂留在 UB 读取。状态仍由 V12 compact 和 cursor
维护。本轮先测 verify 替换收益，服务配置继续使用 V12 verify。

在仓库根目录使用 CANN 9.2.1，配置一个新的 Release build 目录。

```bash
set -e
op=experimental/replayssm_sd_310p_ascendc
build="$op/build-cube-verify"
results=/tmp/replayssm-310p-cube-verify
mkdir -p "$results"
cmake -S "$op" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DSOC_VERSION=Ascend310P3 -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$build" -j 8
lib="$build/libreplayssm_sd_310p_torch.so"
readelf -d "$lib" | grep -E 'RUNPATH|RPATH'
python3 -m unittest experimental.replayssm_sd_310p_ascendc.tests.test_reference
for mtp in 3 7; do
  for stage in smoke sequence graph; do
    python3 "$op/run.py" --library "$lib" --mtp "$mtp" --batch 2 \
      --stage "$stage" --tile-v 64 --cores 7 --status-variant 2 \
      --output "$results/cube-mtp$mtp-$stage.json"
  done
done
```

## 高并发性能验收

通过上面的精度测试后，在同一张空闲卡依次跑 B32、B64、B128。
如果已有整窗 Cube verify 首版的库，可直接沿用。本节只需要更新 Python 脚本。

```bash
set -e
op=experimental/replayssm_sd_310p_ascendc
lib="$op/build-cube-verify/libreplayssm_sd_310p_torch.so"
results=/tmp/replayssm-310p-cube-capacity
mkdir -p "$results"
for mtp in 3 7; do
  baseline="$results/mtp$mtp-b32.json"
  for batch in 32 64 128; do
    scaling=()
    if [ "$batch" -ne 32 ]; then
      scaling=(--capacity-b32 "$baseline")
    fi
    python3 "$op/run.py" --library "$lib" --mtp "$mtp" --batch "$batch" \
      --stage capacity_perf --cores 7 --warmup 20 --iterations 100 \
      "${scaling[@]}" --output "$results/mtp$mtp-b$batch.json"
  done
done
```

每份报告在同一组输入上比较 V12 与整窗 Cube verify。两边使用相同的
compact 和 cursor。分别测 verify、compact、cursor，以及三者放进
同一张图的实际重放时间。每个用例先检查 verify、compact 和 cursor
的输出与状态，再计时。缓存重置放在计时区间外。

- `cold` 使用满窗、空历史和无 flush，用来观察固定开销与批次扩展。
- `mixed` 混用四种窗口长度、四种历史长度及不同 flush 状态。各 batch
  重复同一行分布。JSON 记录窗口和历史直方图、flush 行数及折叠历史总量。
- `full_flush` 使用满窗、16 条历史和跨 ring 尾的 flush，用来观察重路径上限。
  这组是压力测试，实际服务的分布需要从运行日志采样。

查看 `high_batch_gate`。B64/B128 的各用例要求组合图 p50 低于 V12，
且 p90 不增加。脚本把性能门槛单独写进 JSON，以便继续收集后续 batch
的数据。NPU event 计时失败时会标明 wall clock，两种计时来源分开比较。

同时查看 `scaling_vs_b32`。其中 `p50_work_per_second_ratio` 用批次倍率除以
时延倍率。若 B128 的时延是 B32 的 10 倍，即使每步处理 4 倍请求，
单位时间的处理量也只有 B32 的 40%。组合路径的比值低于 1 时，先定位
verify、compact、cursor 中各自的增长，再评估能否提高服务的并发上限。

回传六份 JSON。若 B128 的单位时间处理量下降，再对下降最大的 workload
抓 msprof，回传对应 kernel 的 task duration、Scalar、Vector、MTE 和
Cube 时间。用于决定是否继续优化 compact 或重新划分 verify 的 task。

上面的候选 tokens/s 是算子指标。服务验收仍用 TP2、W8A8、ISL 2k、
OSL 400，在相同显存预算和同一档 MTP 下对照。以实际输出 tokens/s 为主，
同时记录有效 running、waiting、preemption、TTFT 和 TPOT。粗略看，若每轮
实际接受数接近，有效并发的倍率需要超过整轮 decode 时延的倍率，才能靠
提高并发换来更高的输出吞吐。

需要补原生 V310 的同输入算子基线时，使用 `--stage perf --tile-v 64
--status-variant 2`。该入口使用固定满窗，并在计时前为原生路径物化初始
state。它与上面混合窗口测试的负载不同，报告应分开比较。

## 批量 FP32 compact 上机清单

`7371f73` 上机时，B128 全批 flush 的 V12 compact 约 33.86 ms，占
整窗 Cube 路径组合图的 79%–82%。从 B32 到 B128，compact 的时延约
增至 4 倍，接近请求行数的倍率。这轮优先压低每个 flush row 的成本。

`--compact-variant 2` 按 `(row, key head)` 分任务，要求每个 key head
对应两个 value head。两头复用同一个 K panel 和计算缓冲。历史 K/D 按
ring 边界拆成至多两次对齐搬运，G 整段搬入并一次做 Exp。每个 value
head 一次搬入完整 128×128 checkpoint，用 FP32 后缀积预乘 D，
checkpoint 只缩放一次。计算结果按 M200 的 `CAST_NONE` 存回 FP16。
计算顺序发生变化，仍用原有 FP16 容差检验。ring 逐位保持，checkpoint
只写 flush 且 pos 非零的有效槽。

每个有效任务拥有一个 32B status 块，直接覆盖整块；无折叠的行由第
一个任务覆盖整行 status。各核首次执行折叠时才初始化工作缓冲。
重路径显式 UB 分配约 216.5 KiB（TP2），实际资源以 CCE 编译为准。
服务调用仍默认选 compact variant 1。

### 构建与精度

重新构建库。先跑 MTP3/7 的 smoke、sequence 和 graph。保留上一轮
Cube verify，用同一个 FP32 顺序递推参考检查 checkpoint 和下一轮
输出。回传第一个编译或精度错误及对应 JSON。

```bash
set -e
op=experimental/replayssm_sd_310p_ascendc
build="$op/build-compact-batch"
lib="$build/libreplayssm_sd_310p_torch.so"
results=/tmp/replayssm-310p-compact-batch
mkdir -p "$results"
cmake -S "$op" -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DSOC_VERSION=Ascend310P3 -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$build" -j 8
readelf -d "$lib" | grep -E 'RUNPATH|RPATH'
python3 -m unittest experimental.replayssm_sd_310p_ascendc.tests.test_reference
for mtp in 3 7; do
  for stage in smoke sequence graph; do
    python3 "$op/run.py" --library "$lib" --mtp "$mtp" --batch 2 \
      --stage "$stage" --tile-v 64 --cores 7 --status-variant 2 --compact-variant 2 \
      --output "$results/mtp$mtp-$stage.json"
  done
done
```

### 高并发与 profiling

两侧固定同一个整窗 Cube verify、cursor 和数据，只切换 compact。
测 B32/B64/B128 × MTP3/7，覆盖 cold、mixed 和 full_flush。
计时前在组合图重放后比对输出、status、ring、checkpoint 和 cursor。
JSON 中 `compact_p50_speedup` 对应单算子，`combined_vs_cube` 对应
三算子同图。B64/B128 的 mixed/full_flush 要求组合 p50 降低，
p90 最多增加 5%。cold 的 p50/p90 都允许 5% 计时波动。
同时看 `scaling_vs_b32`，观察 B64/B128 的单位时间处理量。

```bash
for mtp in 3 7; do
  baseline="$results/mtp$mtp-b32.json"
  for batch in 32 64 128; do
    scaling=()
    if [ "$batch" -ne 32 ]; then
      scaling=(--capacity-b32 "$baseline")
    fi
    python3 "$op/run.py" --library "$lib" --mtp "$mtp" --batch "$batch" \
      --stage capacity_perf --cores 7 --compact-variant 2 --warmup 20 --iterations 100 \
      "${scaling[@]}" --output "$results/mtp$mtp-b$batch.json"
  done
done
```

优先抓 B128 的 full_flush 和 mixed。对照 kernel 名
`replayssm_sd_310p_compact` 与 `replayssm_sd_310p_compact_batch`，
回传 task duration、Scalar、Vector、MTE2、MTE3。先用两组负载判断批量
搬运和减少整块缩放的收益，再决定是否把短 K 轴的历史折叠交给 Cube。

```bash
for workload in full_flush mixed; do
  msprof --output="$results/prof-$workload" --ai-core=on --aic-metrics=PipeUtilization \
    python3 "$op/run.py" --library "$lib" --mtp 7 --batch 128 --cores 7 \
    --stage capacity_perf --compact-variant 2 --capacity-workload "$workload" \
    --warmup 20 --iterations 100 --output "$results/prof-$workload.json"
done
```

## DFlash K5 容量批次复测

新负载为 3.6k/400、约 1.6k 公共前缀。服务级验收见 DFlash 的
`LEVEL2.md`。算子探针单独使用一个 rank 的 Qwen3.6-35B-A3B TP2
几何，比较 B52 和 B80，并将 native V310 和 8 核 grouped RGDR 放入
同一份 JSON。三条路径使用同一份候选 Q/K/V 和可由 FP16 表示的 gate。
RGDR 端在计时前把已提交的 history 物化成 FP16 state。所有状态重置
在计时外。

`steady` 是高接受率代理。每行计算满窗、history 为 K 或 K+1、
全部 flush、跨 ring 尾。K5 条件 `pos + 12 > 16` 下，接受 5 或
6 个 token 会触发下一轮 flush。真实数据以服务的 accepted length
和 flush 直方图校准。

复用已经构建、运行中的 `replayssm-310p-dflash:0.30` 容器。容器需要已挂载
至少一张空闲 310P3。镜像已带原生 V310 和 grouped RGDR。Replay 算子仍从
独立目录运行，测试无需模型权重或启动服务。

若容器里还没有新版测试目录，在宿主机的本分支 checkout 中执行以下命令。
记录宿主机输出的 commit，以便区分测试源码与镜像继承的 Git 元数据。

```bash
CONTAINER=your-running-container
git rev-parse HEAD
git archive HEAD experimental/replayssm_sd_310p_ascendc | \
  docker cp - "$CONTAINER:/vllm-workspace/vllm-ascend/"
docker exec -it "$CONTAINER" bash
```

以下在容器内执行。默认复用 `build-k5-pair` 的 Replay 库。如之前已在其他
目录通过 K5 smoke、sequence、graph（verify variant 1 和 2），则用 `REPLAY_SO`
指定那份 binding 的绝对路径并保留同目录下的 `lib/`。默认路径缺少库时，
脚本只构建独立的 Replay 扩展。容器内若可见多张卡，可用
`ASCEND_RT_VISIBLE_DEVICES` 指定一张空闲卡，脚本使用可见设备 0。

```bash
(
set -e
set +o pipefail
source /usr/local/Ascend/cann-9.2.1/set_env.sh
set -o pipefail
cd /vllm-workspace/vllm-ascend
op=experimental/replayssm_sd_310p_ascendc
build="$op/build-k5-pair"
replay_so="${REPLAY_SO:-$build/libreplayssm_sd_310p_torch.so}"
grouped_so="$PWD/vllm_ascend/_310p/_operator_libs/librgdr_v310_cube_fp16_torch.so"
: "${RESULTS:=$PWD/level310p-results/k5-pair}"
if [[ ! -f "$replay_so" && -z "${REPLAY_SO:-}" ]]; then
  cmake -S "$op" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DSOC_VERSION=Ascend310P3 -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
    -DPython3_EXECUTABLE="$(command -v python3)"
  cmake --build "$build" -j 1
fi
for so in "$replay_so" "$grouped_so"; do
  if [[ ! -f "$so" ]]; then
    printf 'Shared library file not found: %s\n' "$so" >&2
    exit 1
  fi
done
for batch in 52 80; do
  python3 "$op/run.py" --device 0 --library "$replay_so" \
    --rgdr-library "$grouped_so" --mtp 5 --batch "$batch" --tile-v 64 \
    --stage capacity_perf --cores 7 --compact-variant 2 --capacity-workload steady \
    --warmup 20 --iterations 100 --output "$RESULTS/k5-b$batch-steady.json"
done
)
```

回传 `k5-b52-steady.json` 和 `k5-b80-steady.json`，确认 `status=PASSED`。
每组 `capacity_perf[0].rgdr` 应包含 `native` 和 `grouped`，且 `grouped.probe=11`。

K5 的 compact v2 对照固定 compact，并比较原有 Vector verify 与 Cube
verify。compact v3 对照只把 v2 的外积 `Mul + Add` 改为
`MulAddDst`。compact v4 对照把历史 D×K 改为短 K 轴 Cube，含加权 D
转 FP16 的精度变化。后两条均作为 standalone 消融。
