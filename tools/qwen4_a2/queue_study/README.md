# 910B4 Query Rewrite 排队消融

对已能运行 `full --b4-v2` 的 TP4 或 TP8 环境，拉取后直接运行，无需重新编译。实验沿用 B4 V2 的 worker、异步双槽单在途、BF16、MTP3、MNBT 16384、896 块和 PromptWindow。只替换实验服务的调度器入口。普通 `run.sh full` 不受影响。

## 两个终端运行一次实验

使用本机独占的测试设备和空闲端口。两个终端都在同一容器、同一仓库根目录下操作。每次用一个不存在的新实验目录。每波都会重置此服务的前缀缓存，期间只运行这一个客户端。启动器自动启用 `--benchmark` 和 `--b4-v2`，关闭逐步校验，保留现有安装与硬件检查。

终端一启动 TP4 服务。模型位置按实际修改，第一条命令只做 CPU 自测，第二条会加载模型。

```bash
python3 -B tools/qwen4_a2/queue_study/test_queue_lab.py
python3 -B tools/qwen4_a2/queue_study/queue_lab.py serve /tmp/qr-tp4-01 \
    --tp 4 --model /home/Qwen4-35B-A3B --port 18791
```

等服务启动完成，终端二用原来的 Query Rewrite 输入回放。要求至少 320 条对话，每条是消息数组。不要使用其他服务的输出目录。

```bash
python3 -B tools/qwen4_a2/queue_study/queue_lab.py run /tmp/qr-tp4-01 \
    /data/flat.json --levels 1,5,8 --variant study
```

回放完成后在终端一用 Ctrl+C 结束自己的测试服务。TP8 用相同命令改为 `--tp 8`，两个终端的目录都改为 `/tmp/qr-tp8-01`。对比前核对两个目录里的 `input.sha256` 一致。只需分享每组的 `summary.csv` 和 `pairs.csv`，无需分享输入或日志。

## 策略与顺序

| 代号 | 主动等待 |
| --- | --- |
| A | 原策略。满足合批条件时最多 6 步，从首次推迟起检查 340 ms |
| S | 只把上限缩短为 2 步 |
| T | 只增加最老待调度请求队龄达到 80 ms 时结束等待的条件 |
| B | 同时启用 S 和 T，任一条件触发就结束主动等待 |
| Z | 关闭主动等待，保留其他接纳约束 |
| P | 只用队龄加预计下一次完整 Decode 的间隔判断是否提前放行，不额外探测缓存 |
| R | 只按未命中行数选择是否提前放行或延长合批，保留原版时间上限 |
| F | 仅在运行加等待不超过 8 条时，根据未命中行数和最近完整 Decode 间隔调整合批 |

时间条件只在调度入口检查，无法中断执行中的 forward。队列为空或没有运行请求时不会主动等待。C1 用于检查额外波动。C4、C32 可按需加入 `--levels`。

- `--variant study` 运行 A S T B Z F F Z B T S A。F 为 910C TP2 的实验候选，B4 仍需实测。估算步长取最近 12 次完整 Decode 调度间隔的中位数，缺省 26 ms。队龄与估算步长之和超过 165 ms，或已推迟且预计 640 至 896 行时停止等待。少于 512 或超过 896 行时，合批目标可升至在场数的 55% 向上取整，最多 4 条。只读查询缓存，保留原始步数和时间上限。
- `--variant split` 在每档依次运行 A S T B Z Z B T S A。默认 `--variant all` 只运行 A B Z Z B A。
- 也可指定单个候选字母，例如 `--variant B` 运行 A B B A。`--variant A` 运行 A A 看原版波动。
- 每个服务先用 A 做 C8 预热 80 次，正式每波为并发数的 10 倍。C1、C5、C8 的 study 共 1,680 次正式请求。每波从同一批输入开头取样，使用原始聊天模板、关闭思考、自然 EOS 和 100 至 500 轮换上限。

## 单独验证 F 的两个条件

如果重点是 C5 和 C8 的 E2E，推荐把终端二的回放改为以下命令。已跑过其他实验时，在两个终端换用同一个新目录并重新启动实验服务。服务器在启动时会复制探针，拉取代码后请使用新启动的实验服务。

```bash
python3 -B tools/qwen4_a2/queue_study/queue_lab.py run /tmp/qr-tp4-01 \
    /data/flat.json --levels 5,8 --variant factor
```

每档按 A P F R R F P A 回放，C5 和 C8 合计 1,040 次正式请求，另有一次 C8 预热 80 条。P、R、F 在相同的低负载条件下启用，P 只判断 165 ms 的预测时间条件，R 只按行数判断，F 同时启用两项。三者均保留 6 步和 340 ms 的原始约束。P 与固定 80 ms 的 T 不同。原有 `study` 的顺序和内容不变。

这一组请分享 `summary.csv`、`pairs.csv` 和 `factors.csv`。最后一份按正序、反序分别计算五组差值，每行用 `arm` 减 `reference`。看预测时间条件时对照 P−A 和 F−R，看行数条件时对照 R−A 和 F−P，整体变化看 F−A。每组重新匹配相同请求和相同输出。若单独启用和同时启用时效果方向相反，请分开报告。两轮只能初筛，不能据此断言差异显著。

## 判读

`summary.csv` 每行一波，排除 `warm=True`。客户端 E2E 为主，同时看 P95、QPS、TPS、TTFT、TPOT、PC、MTP 和输出质量。每请求平均耗时单位为 ms。比例取值为 0 到 1。

- `queue_ms` 取服务指标差分。`event_queue_ms` 取请求 QUEUED 到 SCHEDULED 的事件间隔。两者之差为 `residual_ms`。
- `first_ms` 为入队到首次进入调度，可能包含上一批工作。`defer_ms` 为明确推迟接纳后到下次调度的时间。`other_ms` 为其他未接纳期间。`dispatch_ms` 为最终调度入口到 SCHEDULED。四项和应等于事件间隔。`before_add_ms` 与第一项重叠，勿重复相加。
- `deferred_n` 为曾推迟的请求数。`joined_running` 为已有请求运行时接纳新请求的调度次数，可能包含续算 Prefill。`full_like` 只按无新请求且平均 4 行估算，无法直接代表设备算子耗时。

`pairs.csv` 的差值均按候选减同侧 A 计算，首半程配开头 A，后半程配末尾 A。先看两次 `delta_e2e_ms` 方向是否一致，再检查 Queue 缩短是否伴随更多混批和 Decode 延长。`queue_ok=False` 表示至少一波的事件与服务均值相差超过 0.01 ms，先排查指标口径。`same` 是输出文本完全相同的请求数，`same_delta_ms` 只统计这个子集。`lost`、`gained` 是有效自然停止状态变差、变好的请求数。此处未做语义判分。诊断结果用于选择候选，正式验收还要去掉探针复测。
