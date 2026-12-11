# 310P DFlash2 Draft 到下一轮 Verify

服务对照使用 `1a2f927` 的 K5 MRv1 同步调度配置。目标为 Qwen3.6-35B-A3B W8A8、TP2、3.6k/400、C64，启用 ReplaySSM、前缀缓存和 Mamba align。110 上的消融从 `80d2a4c` 工作树构建，用单卡模拟 Forward，调用实际的候选交接、调度器候选更新和输入 ID staging。线上约 20 ms 窗口的绝对归因仍以真实 TP2 时间线为准。

```mermaid
flowchart LR
    A["Draft forward 与候选选择结束"] --> B["候选 ID 跨流 D2H"]
    B --> C["EngineCore.post_step 取候选 · Host 等待 event"]
    C --> D["Scheduler 更新候选并调度下一步"]
    A --> E["设备保留候选 · worker 内联发布占位符"]
    E --> D
    D --> F["Worker 更新请求和 KV 页映射 · 准备 Target 输入"]
    F --> G["组装 Attention / GDN metadata 与位置编码"]
    G --> H["Target Verify 提交"]
    H --> I["设备驻留路径在采样前校验候选读回"]
```

混批和非均匀批会触发实际的请求补入、释放、前缀命中及 Mamba checkpoint 准入。以上操作由调度器维护。设备下沉的边界是已确定的候选槽和值，以及由调度结果派生的输入张量。混批 with-prefill 走 eager；使用 FULL 的均匀批可使用现有 inline 候选槽，省掉一次取候选 RPC。

## 同批消融

使用 Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM/vLLM-Ascend 0.30.0。B64/K5，下一批 1,882 个位置，含换入/换出、四个继续预填充行、顺序反转及一行缩到三枚候选。Draft 代理重复 48 次 FP16 投影，Verify 代理把已准备的 ID 写入独立张量。对照和变体交替测量。

| 路径 | CPU 到 Verify 提交 p50 | 同步完成 p50 | 输出 |
|---|---:|---:|---|
| 首轮 Host 往返 | 7.020 ms | 9.038 ms | 逐位一致 |
| 首轮设备驻留、Torch Gather/Scatter | 9.181 ms | 13.091 ms | 逐位一致 |
| 融合核实验的同次 Host 对照 | 8.313 ms | 9.642 ms | 逐位一致 |
| 设备保留 eager 候选、AscendC 对齐写回 | 11.449 ms | 16.045 ms | 逐位一致，含动态重放和写回哨兵 |
| 长 Draft 代理（192 次投影），Host 往返 | 9.928 ms | 12.226 ms | 逐位一致 |
| 长 Draft 代理（192 次投影），AscendC 对齐写回 | 7.732 ms | 10.557 ms | 逐位一致 |
| 长 Draft 代理重测，Host 往返 | 14.886 ms | 16.760 ms | 逐位一致 |
| 长 Draft 代理重测，AscendC 对齐写回 | 12.276 ms | 18.079 ms | 逐位一致 |
| 更长 Draft 代理（512 次投影），Host 往返 | 13.085 ms | 13.442 ms | 逐位一致 |
| 更长 Draft 代理（512 次投影），AscendC 对齐写回 | 2.421 ms | 13.229 ms | 逐位一致 |
| 固定地址微图的同次 Host 对照（48 次投影） | 9.279 ms | 11.699 ms | 逐位一致 |
| 固定地址微图回放写回核（48 次投影） | 10.981 ms | 14.497 ms | 逐位一致 |

首轮 `msprof` 中，Host 对照每次 `take_draft_token_ids` 都出现一对 `aclrtSynchronizeEvent` / `Runtime@EventSynchronize` 记录，八次调用的 MSTX p50 为 1.790 ms。设备驻留后，匹配的同步出现在 Verify 提交后的 `restore_cpu_mirror` 区段，p50 为 1.594 ms。调度器接收候选和请求重排行为在 CPU 上执行。Torch resident 的 `target_stage` 能看到 `aclnnInplaceScatterGetWorkspaceSize`，任务队列的后台线程会另外执行提交，不能按时间相交直接把所有设备任务归给该调用。

融合版在 eager DFlash2 保留新分配的 INT64 候选，在一个 kernel 中按 32B 块独占写回。每个描述符只替换标记的 lane，保留同块的 anchor、prefill 和尾部数据。整组来自同一份快照时走融合核，多份快照按原有分组处理。

短代理开 profiler 的 8 对样本中，Draft 完成和 Verify 输入就绪之间，Host 路径每步有两次设备搬运，设备时间并集 p50 为 266 µs。融合版每步三次搬运加一个写回核，设备并集 p50 为 310 µs，写回核 p50 为 13.1 µs。融合版提交区间每步可见 `aclrtMalloc`、`aclrtLaunchKernelWithHostArgs` 和 `aclrtFree`。这些记录说明设备工作只占窗口的一小部分。192 投影的两次无 profiler 试验均降低 Verify 提交时间，包含校验和设备排空的时延一降一升。该档带 profiler 的独立 A/B 同步完成 p50 为 9.950 → 12.776 ms。保持 `dflash_mixed_device_draft_ids=false` 作为服务默认值。

512 投影组显示 CPU 能明显提前提交，设备完成时间只减少约 0.21 ms。固定地址微图复用长寿命候选缓冲区、tile 描述和输入输出地址。每步仍有候选 D2D 和描述 H2D，短代理里节省的提交调用抵不过这些成本。这个变体只放在探针。

均匀 FULL B64/K5 单独测输入生产。相同 `msprof` 采集下，七个 H2D 上传的 CPU 输入路径与“一个 header 上传 + `prepare_target_`”的同步 p50 为 5.330 → 1.953 ms，覆盖 640/64/128/64 四个 KV group。页表初次提交四组，未变化时零组，单组变化时一组。含带偏移文字 MRoPE 和 sampler 候选索引的适配器级 A/B 为 7.875 → 2.639 ms，输出、页尾及非法 slot 逐位一致。此结果的层级是输入准备代理，服务端应检查真实 Qwen MRoPE 是否使旧版本落回 Host staging。

## 110 内部实验记录

下面是 110 上保留的算子实验命令。TP2 服务只使用已构建的增量 bundle 和[服务配置](mixed_192_increment/README.md)。

```bash
OP=experimental/dflash_310p_ascendc
BUILD="$PWD/$OP/build-draft-handoff"
cmake -S "$OP" -B "$BUILD"
cmake --build "$BUILD" -j 1
python3 -m experimental.dflash_310p_ascendc.bench_mixed_draft_handoff \
  --library "$BUILD/libdflash_310p_torch.so" --output "$PWD/handoff-ab.json"
msprof --output="$PWD/handoff-prof" --runtime-api=on --task-time=on --msproftx=on \
  --application="python3 -m experimental.dflash_310p_ascendc.bench_mixed_draft_handoff --library $BUILD/libdflash_310p_torch.so --mstx --repeats 8 --output $PWD/handoff-profiled.json"
```

## 真实 TP2 服务归因

沿用同一个 `1a2f927` 验收配置和请求集，在本实现上打开下列诊断环境变量。窗口内保持已有的 `dflash_device_draft_ids`、`dflash_inline_draft_slots`、`dflash_target_handoff` 配置。另跑一次关闭诊断的性能 A/B。

```bash
export VLLM_ASCEND_310P_DFLASH_HANDOFF_MSTX=1
export VLLM_ASCEND_310P_DFLASH_STAGE_TRACE=192
msprof --output="$PWD/handoff-serve-prof" --runtime-api=on --task-time=on --msproftx=on \
  --application="bash $PWD/serve.sh"
python3 scripts/replayssm/summarize_dflash_handoff_msprof.py \
  "$MSPROF_TIMELINE_JSON" --output "$PWD/handoff-serve-attribution.json"
```

`serve.sh` 使用已验收的 MRv1 启动命令。汇总输入为包含运行时、硬件和 MSTX 的合并 `msprof_*.json`。Host 范围覆盖 EngineCore、调度器和 RPC，以及 worker 的请求更新、取候选、输入准备、Attention metadata、采样记账和 MRoPE。Draft 完成与下一轮 Target 提交前各放一个同流标记，按 rank 和相邻 step 匹配。成功关联的设备窗口报告各任务及其时间并集。Host 区间和设备空闲可能重叠，提交时间亦包括设备队列回压。没有关联到硬件标记的窗口和缺少成对事件的 notify 均保留为未归因。
