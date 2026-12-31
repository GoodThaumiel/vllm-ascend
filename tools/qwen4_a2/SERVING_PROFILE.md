# 910B4 上的 Qwen4 服务化 Profiling

适用于单机 B4、Qwen4-35B-A3B 的 40 层整网、BF16、MTP3 和纯 TP。支持 V3 的 TP2、TP4、TP8，也支持旧 full 和 V2 的 TP4、TP8。首轮建议 TP4 C5/C8。若已在本分支编译所选档位，采集和分析只增加 Python 脚本，拉取后重启自己的测试服务即可。未安装 V3 时先看 [构建说明](README.md)。沿用配套 A2 CANN、torch_npu 与 vLLM 65ada0c40，离线导出还需要镜像中的 msprof。

## 1. 启动独立服务

在同一容器、同一用户下开两个终端，均从仓库根目录执行。只用分给本次测试的设备，以下示例假设可用设备为 0–3。请在有足够空间的本地盘上选专用目录。目录不存在会自动创建，已有目录需权限 700。

```bash
git switch qwen4-a2-tp4
git pull --ff-only origin qwen4-a2-tp4
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
bash tools/qwen4_a2/run.sh full --tp 4 --b4-v3 \
  --model /home/Qwen4-35B-A3B --benchmark --profile-dir /data/q4prof
```

- `--benchmark` 启用本机开发接口，采集依赖缓存重置与 worker RPC。只允许隔离测试服务，保持绑定 127.0.0.1，不对外代理这些接口。测试期间保持唯一客户端。
- 不要加 `--verify-step` 或同时启动 `/start_profile`、外部 msprof 或其他 profiler。采集器自己在每个 rank 控制连续采样窗口。
- TP2 和 TP8 同时改设备列表、服务端和客户端的 TP。B4 TP2 必须带 `--b4-v3`，且要确认 BF16 整网能装下。可增加 `--no-b4-moe` 做消融，V2 将 `--b4-v3` 换成 `--b4-v2`。改服务参数时重新启动自己的测试服务。

## 2. 采集真实 Query Rewrite

等服务就绪后在第二个终端执行。使用原始扁平化消息数组，内容只留在内网。输出目录必须是服务端 `--profile-dir` 下尚不存在的一级子目录。默认端口 18791，两端都可用 `--port` 改端口。

```bash
out=/data/q4prof/tp4-v3-01
python3 tools/qwen4_a2/serve_profile.py /data/flat.json \
  --out "$out" --tp 4 --concurrency 1 5 8 --trace-steps 8
```

三轮分别回放相同请求序列。服务端套原生模板、关闭思考、温度 0、自然 EOS，输出上限轮换 100/200/300/400/500。每波先清 PC，检查请求和缓存计数。一次短预热后，每档每轮默认取前 `min(C × 10, 320)` 条，C1/C5/C8 各 10/50/80 请求。支持 1–64 的并发，参数 `--requests N` 可固定每档的请求数，N 至少等于最大并发。重跑用新目录。

| 波次 | 要看什么 | 影响 |
| --- | --- | --- |
| clean | HTTP 流式请求 E2E、P95、首个非空内容 TTFT、TPOT、TPS、输出长度、PC、MTP、有效自停与截断，服务端 Queue、Prefill、Decode | 所有档先跑完，再装计时钩子。此时未启动 profiler。这里每档只有一波，正式验收仍用原 `replay.py --qr-v3` 正反序复验 |
| events | 整波每步实际批量、输入行、padding、草稿数、图模式、Host 调用及当前流 NPU Event | 有插桩开销。结束后同步读取，内部没有主动逐步同步 |
| trace | 各 rank 的 CPU 与 NPU 连续窗口、Level1、PipeUtilization、算子形状和通信 | 窗口两端同步，计时会扰动调度。默认先参考 events 波选连续 8 步，优先覆盖多阶段。实际阶段以 trace 波为准，不逐步强配不同波 |

### 常用变体

```bash
# 首先低成本扫描全矩阵
python3 tools/qwen4_a2/serve_profile.py /data/flat.json \
  --out /data/q4prof/tp4-events --tp 4 --concurrency 1 4 5 8 32 --events-only

# 指定从第 40 步开始，步号从 0 起算
python3 tools/qwen4_a2/serve_profile.py /data/flat.json \
  --out /data/q4prof/tp4-c8 --tp 4 --concurrency 8 --start-step 40 --trace-steps 6

# 少量请求全程重采样。先确认剩余磁盘空间
python3 tools/qwen4_a2/serve_profile.py /data/flat.json \
  --out /data/q4prof/tp4-c5-whole --tp 4 --concurrency 5 --requests 5 --trace-steps 0
```

`--trace-steps 0` 会从选定步一直采到波末。完整 trace 的大小随层数、步数和 TP 增长很快，TP8 尤其明显。若准备做全波采集，先做一次短跑检查盘占用和导出内存。C1 通常没有 Mix。窗口缺少目标阶段时先看 `steps.csv` 的 events 记录，按实际步号换一个窗口，或适当增加连续步数。

## 3. 离线导出和分析

客户端显示 Saved 后，可先退出本次测试服务释放 NPU。仍在配套的 B4 开发容器里，用同一份输出目录执行。无需加载模型，按 rank 串行导出，保留原始数据。

```bash
out=/data/q4prof/tp4-v3-01
python3 tools/qwen4_a2/serve_report.py "$out" --export
```

旧版采集也可以执行上面的命令。无需重启服务或重新编译。每个 rank 独立检查，已有唯一且配套的 `kernel_details.csv` 与 `trace_view.json` 时直接复用，缺失时尝试离线导出。某个 rank 导出或对时失败后仍会处理余下的 rank。

如果只采了 events，或已导出 CANN 文本，省略 `--export` 即可在只有 Python 标准库的机器上重新分析。已生成的报告文件会刷新。原始数据和输出必须来自可信的本次测试目录。

| 位置 | 内容 |
| --- | --- |
| `report/report.html` | 离线打开，按 E2E、分阶段、各 rank 通信、算子和 Host API 阅读 |
| `report/check.json` | 各波次有效步、被排除的调用、图命中率、各 rank 对齐状态与最长未覆盖间隔 |
| `report/gaps.json` | events 和 trace 分开的步间 Event 与 Host 时长，包含各 rank 的样例 |
| `report/graph_hits.csv`、`step_gaps.csv` | 整波图命中率和分阶段转换的步间统计 |
| `report/partial_*.csv` | 未通过整组校验时保留的已对齐 rank 明细，只用于诊断 |
| `report/key.json` | 汇总版，含输入文件哈希、版本、TP、分阶段指标、各 rank 主干通信、前八热点、命中计数与告警 |
| `plan.json` | 三轮各自的 HTTP 汇总、采集范围和完成标志，便于量化观测开销 |
| `report/clean.csv`、`phases.csv`、`steps.csv` | 无插桩请求汇总、整波分阶段统计、每 rank 每步的几何信息与 Host/Event 时间 |
| `report/counters.csv` | V2/V3 整波加速输入、采样和 fallback 次数，trace 波也按全波计数 |
| `report/segments.csv`、`communication.csv` | 逐段时间覆盖、HCCL 各调用的 Wait、Transit、Synchronization、Idle，以及段内 AllReduce 序号 |
| `report/operators.csv`、`runtime.csv` | 逐步算子类型、核类型、形状、分核数、流水占比、Host API 次数与时长 |
| `report/audit.csv` | 时钟对齐误差、被排除的任务与 AIV、AllReduce AICPU 行数等证据 |
| `c5/trace/rank0/*ascend_pt/ASCEND_PROFILER_OUTPUT/` | 示例原始时间线目录。用内网的 MindStudio Insight 打开 `trace_view.json`，搜索 `QR_STAGE_`。同目录另有 `kernel_details.csv` 和可选的 `communication.json` |

没有相应采样时不会生成对应 CSV。只方便回传少量数据时，优先每个 TP 一份 `report/key.json`，注明启动档位。若文件仍大，可从中摘取 `clean`、`phases`、`target_ranks`、`warnings`。需要定位特定通信等待时再补相应并发和 rank 的 `segments.csv`、`communication.csv` 中的相关行。脚本不写原始请求、生成正文或逐请求摘要到报告。原始 trace 可能含内部路径、设备与进程信息，保留在内网，分享前检查版本和哈希等元数据。

主报告会同时写出 `report/check.json` 和 `report/gaps.json`。也可以只读采集目录，用以下命令单独输出。脚本和同目录依赖一起使用，支持在仓库根目录运行。

```bash
python3 tools/qwen4_a2/b4_profile_check.py "$out" --trace > check.json
python3 tools/qwen4_a2/b4_step_gaps.py "$out" > gaps.json
```

只看路由和记录完整性时省略 `--trace`。两个独立脚本均不触发 CANN 导出。只回传两份小文件时，选 `report/check.json` 和 `report/gaps.json`。

## 4. 如何判断瓶颈

1. 同一 TP 先比较 clean 的 E2E、Queue、生成长度、PC、MTP 和有效自停。Queue 等来自 Prometheus 计数增量，单位换算为每请求毫秒。TTFT 使用流式客户端首个非空内容。TPOT 沿用原回放定义，按首末非空内容间隔除以输出 token 数减一。MTP 一次可输出多个 token，单个流式块时 TPOT 留空。TPS 为生成 token 总数除以整波时间。
2. 以每步实际 `is_prefilling_np` 区分全 Prefill、Mix、纯 Decode。并发 C、活跃请求 n、实际行 actual、补齐后 padded 和草稿数 draft 分开看。按 `route` 区分 full、piecewise 和 eager。一个 HTTP 请求可以跨多个步骤，服务端请求级 Prefill/Decode 与批次级步骤不能直接相加。
3. `execute_ms` 包含输入准备、注意力元数据和目标 forward。`sample_tokens_ms` 包含采样、状态更新和 MTP。`worker_ms` 是这两段首尾之间的当前流 Event 时间。子阶段有嵌套，Host 与 NPU 可重叠。API 按开始时间归入最内层已记录的 Host 区间，时间会包含下发和阻塞。不能将 API 累计时长直接解释为 CPU 瓶颈。
4. 设备 trace 以 Event 关联校时，按 target、sample、mtp、after_mtp 切段，sample 包括 execute 结束到 MTP 开始之间的间隔。算子与通信按中点归属，覆盖时间按窗口裁剪并求区间并集。计算独占、通信独占、重叠、未覆盖四项之和为窗口时长。未覆盖可能来自未统计的 AI CPU、拷贝、等待或下发空洞，不能直接判作硬件空闲。AIC 和 AIV 流水比按各自采到的核时间加权，可能相互重叠。
5. 先核对 HCCL 匹配数。重复或缺失标识对应的细项留空，已匹配项按实测汇总。主干每步前两次 AllReduce 单列，仅两次字段均齐全时计算。比较各 rank 同一步的等待与传输，再看对应 Host API 和算子。AIV 同时长同时间戳的重复行只计一次。无法对齐时，该档不进入完整 TP 汇总，已对齐的设备明细单列在 `partial_*.csv`。缺 rank 的批次元数据时不做跨 rank 配对。报告头部和终端会显示告警。
6. 若客户端异常退出且 `*_pending.json` 仍在，请保留目录和日志。先确认没有未完成的请求。若 worker 仍为 busy，退出自己这次的隔离测试服务再重启，不要叠加 profiler。若仅导出失败，在同一容器复查 msprof、可用空间、权限和配套 torch_npu，保留原始目录后重试分析。

## 5. 旧版采集的核对方法

- `complete` 只反映采集计划结束。以每波的 `paired`、`captured` 和 `rank_audit` 核实配对。所有 rank 在同一步的形状、阶段和主模型路由必须一致。只有 execute 的调用单独计数，不计入图命中率。未解释的缺步会告警。命中率按有效步的 FULL 加 PIECEWISE 计算，不代表 MTP 图命中率或图内设备耗时比例。
- `alignment=all` 表示全部标记通过校验。内层标记冲突时，`stage` 只校验切段所需的 execute、sample_tokens、mtp 起止和必要的零点参考，保留首次失败原因。两条路径都要求时间严格递增，最大误差不超过 2 μs，中位误差不超过 0.5 μs。阶段边界无法匹配时不插值。
- `gaps.json` 仅在连续有效步间计算 sample_tokens 结束到下一次 execute 开始的间隔。先在单个 rank 内计算，再逐步取各 rank 中位数，最后按转换类型汇总 P50、P95 和最大值。F、P、E 分别表示 FULL、PIECEWISE 和 Eager。保留负数并计数以便诊断时钟异常。两个时钟的差值不可相加。
- `segments.csv` 的 `to_next_step` 表示前一步结束后的设备窗口。用同一步 `runtime.csv` 的 `to_next_step` 检查此间启动的 Host API。两者可能异步重叠。详细 trace 窗口和整波 events 独立采集，不能逐步强配。

## 6. EngineCore 轻量插桩与 pending 对照

已有 B4 V3 完整编译产物时只需拉取代码并重启测试服务。支持 TP2、TP4、TP8。默认 `pending=1` 保持现有策略。实验档 `pending=2` 使用固定版本 vLLM 的原生双槽队列。两者均开启异步调度，保留物理双缓冲、MTP3、图档位、KV 和准入策略。不要在同一进程内热切换。

在专用测试资源上依次运行两组，两组都使用相同的可见卡、权重和请求顺序。示例沿用已经设置的设备列表。先在服务端终端设置 `p=1`，第二次仅改成 `p=2`。使用已有服务的本地权重路径。

```bash
p=1
bash tools/qwen4_a2/run.sh full --tp 4 --b4-v3 --benchmark \
    --model /home/Qwen4-35B-A3B --profile-dir /tmp/q4prof \
    --pending "$p" --engine-probe
```

确认日志出现 `B4_RELAY TP4 slots=2 pending=1 probe=True` 或相应的 2。服务就绪后在第二个终端设置相同的 p。输出目录必须是新的。不要加 `--verify-step`。启用开发接口的服务只绑定本机，采集时不要接入其他客户端。

```bash
p=1
out=/tmp/q4prof/pending-$p
python3 tools/qwen4_a2/serve_profile.py /data/flat.json \
    --tp 4 --out "$out" --expect-pending "$p" --concurrency 1 5 8 --events-only
python3 tools/qwen4_a2/serve_report.py "$out"
```

收到 Saved 后可退出本组测试服务。重复以上两段并在两个终端都设置 `p=2`。两组跑完后本地汇总。

```bash
python3 tools/qwen4_a2/b4_engine_report.py \
    /tmp/q4prof/pending-1 /tmp/q4prof/pending-2 > pending.json
```

- `--expect-pending` 在发请求前验证实际服务的档位与插桩开关。只在 events 波挂钩，结束后恢复。无逐步设备同步或逐步写文件。clean 波用于 E2E、P95、TTFT、TPOT、TPS、PC、MTP、停止质量和长度；events 波用于解释机制。首轮每档仅一波，建议再逆序复验。
- 只需回传 `pending.json`。其中 `clean_change_pct` 为 2 相对 1 的 E2E 变化，负值表示降低。按相同请求位置统计输出文本、长度、停止原因和缓存量的一致数。意图仅比较双方有效的意图字段。仅用于本地配对的 `c*/clean_local.json` 含逐请求哈希，保留在内网。脚本会检查数据集、顺序、环境版本、TP 和设备型号，实际权重、物理设备和机器负载需自行保持一致。
- `peak` 含空调用，`queued_targets` 统计上一个有效批次尚在队列时提交下个有效批次的次数。这不能证明两个 NPU forward 并行。若为 0，不能宣称已实现目标批次重叠。检查 `final_queue` 判断尾部是否尚未完成回收。
- `report/engine.json` 含每个阶段的调用次数、墙钟及执行线程 CPU 时长，数组按 P50、P95、最大值排列，单位 ms。schedule、execute、sample、wait、update、enqueue、post、inputs 分别记录调度、两次异步提交、结果等待、状态更新、输出入队、步后处理和输入队列处理。wait 可能包含运行中的设备工作和新请求处理，enqueue 只覆盖本进程入队。GC 计时可与其他阶段重叠。
- `report/engine_gaps.csv` 将同机 EngineCore 调用裁剪到各 rank 的 Host 步间窗口。仅连接相邻有效步。按调度对象和 Future 关联回收步，另核对 worker 步号、请求数和实际行数。每个转换先按 rank 取中位数。`ge5` 指设备 Event 间隔至少 5 ms 的次数。`next_submit_ms` 是前一步 worker 采样返回至下次提交开始的有符号间隔，负值表示提前提交。`submit_to_worker_ms` 含排队、传递和 worker 等待，不能当作纯 IPC。`wait_ms` 等为与该 Host 窗口的交集，各阶段不能直接换算成可节省的设备时间。
- 若配对失败，保留 `plan.json` 和 `report/engine.json` 的错误信息。此前没有开启 EngineCore 插桩的采集无法补算这些阶段。新实验不需要 CANN 导出。

### 采集起点已有在途结果时重新解析

旧版报 `Unexpected, truncated or non-idle EngineCore recording` 时，直接用更新后的 `b4_engine_report.py` 读取原始两组目录。无需重新采集。每个并发和档位独立报告 `engine_status`。

- `paired` 表示本波从空队列开始并通过校验。
- `boundary_recovered` 表示已核实采集开始前的在途批次。按提交顺序、等待和更新双方的批次编号以及逐步队列深度检查，排除跨波回收的等待和更新。保留本波 Worker 原步号，尾部未回收数见 `final_queue`。
- `unpaired` 表示无法可靠归因。查看 `engine_error` 和 `recording` 中的起止队列深度、截断计数和版本。仍保留通过独立校验的 clean 对照与 `worker_decode_full`，后者仅含相邻两步均为 FULL Decode 的 Worker 间隔，不含 EngineCore 归因。输入、档位或请求不匹配时仍拒绝整组比较。

## 7. 固定 pending=2 的等待策略实验

在已有 B4 V3 编译产物上拉取最新脚本，重启一次自己的专用服务。沿用第 1 节的隔离、可见设备和权限要求。无需重编译或采集 Level1。保持单客户端，不要加 `--verify-step`。本实验不切换物理队列深度。

```bash
git pull --ff-only origin qwen4-a2-tp4
bash tools/qwen4_a2/run.sh full --tp 4 --b4-v3 --benchmark \
  --model /home/Qwen4-35B-A3B --profile-dir /tmp/q4prof \
  --pending 2 --engine-probe
```

服务就绪后在同一容器的第二个终端运行一次。输出目录须为新目录。

```bash
python3 tools/qwen4_a2/b4_arms.py /data/flat.json --tp 4 \
  --out /tmp/q4prof/arms-01 --concurrency 1 5 8
```

| 档位 | EngineCore 等待输出时的行为 |
| --- | --- |
| stock | 原生轮询，最长 1 秒，结果可用即返回 |
| 1ms、100us | 将轮询上限分别改为 1 ms、100 µs，超时后走 Future.result() |
| direct | 仍检查结果和已到达的输入，跳过主动轮询等待，直接走 Future.result() |
| nap50us | 保留 1 秒上限，轮询间请求休眠 50 µs，醒来再检查结果和输入。实际休眠可能更长 |

- 只在空闲时切换当前 EngineCore 实例。短轮询可能推迟新请求或取消的处理。底层队列仍可能消耗 CPU。对比 events 中的 `wait_cpu_pct`（观察到的等待线程 CPU 总时间除以对应墙钟总时间）、`wait_cpu_p95_ms` 和 `wait_wall_p95_ms`，同时检查 Queue、TTFT 和 Decode。等待时间包含与设备执行重叠的部分。
- 一次预热后先完成全部 clean，每档 C1/C5/C8 分别 10/50/80 条，共 700 条，轮换执行顺序。每波重置 PC，使用同一组输入、100 到 500 的输出上限、自然停止、关闭思考。随后另跑 700 条轻量 events，关注 `decode.ge5`、`decode.count` 和 `queued_targets`。可加 `--clean-only` 跳过 events。没有额外的 pending=1 或反向复验。
- 只需回传 `arms.json`。先核对 `complete` 和 `restored`。以 clean 的每档 E2E 及 `pooled` 全请求均值为主，`change_pct` 相对本次 stock，负值表示降低。结合 P95、PC、MTP、输出长度、有效停止和截断判断。逐请求对齐后，`pair.matched` 统计正文、长度、停止原因与缓存量均相同的请求，`matched_change_pct` 仅用于检查输出变化带来的偏差，样本可能有选择偏差。`same_valid_intent` 统计双方有效且意图字符串一致的请求，不能代替人工质量评估。
- 结果按波写入本地 `plan.json`，完整并发组进入 `arms.json`。无法关联的 events 单独标为 `unpaired`，不影响已保存的 clean。客户端退出时尝试恢复 stock。若客户端被强杀、RPC 失败或恢复未确认，请重启自己的专用测试服务后再用。
