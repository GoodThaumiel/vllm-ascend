# Qwen4 310P3 整图回放与单次 forward

## 适用范围

基于本分支 `9cfe11c`，沿用该版 Qwen4 扩展和 7 个 mixed192-serve 公共库。本次修改只涉及 Python、测试和文档。启动方式见 [README](README.md)。仅 Qwen4 MRv1、纯文本、同步 AR。关闭 prefix caching、异步调度、投机、ReplaySSM 与 KV transfer，无 flush。未接入 DFlash 双图。

| 调度步 | 执行边界 |
|---|---|
| Prefill、分块 prefill、混批、仍在处理 prompt 的单 token 行 | Eager |
| 纯 decode，每个请求一个 token | FULL_DECODE_ONLY，捕获从 embedding 到最终 hidden states 的整个目标模型 |
| 图前和图后 | 图前更新槽、位置、页表、CPU PLE 哈希及本地分片查表数据。LM head 和采样在图后 |

图内使用稳定地址的本地 PLE 输入，TP 归约在图内调用。QSA 每轮按设备端槽号读写，第四个 token 提交压缩 key，其余写到独立暂存行。补齐行不会更新真实请求的 PLE、尾部或索引。每个 descriptor 读取同一个 runner 的输入缓冲区，单流顺序复用。

在 8–64 行、8:1 GQA、FP16 NZ 64-token 物理页、页表宽度小于 256 时，复用 pack_pages 和 PA。短行按顺序取原始组，不足的读取指向第一个有效组，用真实长度截断。长行取 512 个入选组与 0–3 个尾 token。其他受支持的形状使用带掩码的 SplitFuse。64 行紧凑 KV 临时存储为 132 MiB，实际图池占用随捕获规格而变。

## 实机环境和复现实验

110 物理卡 1，容器内设备 0，Ascend310P3，0.30.0-310p 镜像，CANN 9.2.1，torch 2.10.0+cpu，torch_npu 2.10.0.post7，vLLM 0.30.0。只使用原始配置和权重名、类型、形状清单，随机种子 42，缩小 CPU PLE 词表与输出词表。两类实验均使用一个进程，不含真实 TP2 通信。

1. **离线引擎**。四层、16 个专家，TP1，保留 MRv1 调度、模型加载、KV 分配、图捕获和生成。最大长度 4200，MNBT 1024，最多 4 请求，捕获 1、2、4。三轮输入长度分别为 [16, 8]、[2111, 16]、[3600, 3597, 2099]，每条 greedy 生成 8 个 token。W8A8 图捕获日志为 0.17 GiB。实际 KV 逻辑块 640，后端拆成 64-token 物理页。容器无 npu-smi，CPU 绑核跳过。
2. **逐阶段设备时间线**。四层、3 GDN + 1 GQA、256 专家 top8、路由专家 W8A8，其他路径 FP16。TP1 Gloo 模拟 TP2 每卡尺寸，hidden 2048、8 个 Q 头、1 个 KV 头、head_dim 256，逻辑上限 4200，MNBT 8192，最大 64 请求。Qwen3.6 风格对照共享嵌入、GDN、MoE 和标准 GQA，普通残差和 RMSNorm，省去 HC、PLE 与 QSA。两侧均不计 LM head、采样或服务调度。历史为合成数据。每个窗口预热后仅抓一次 forward。Decode 窗口只含 ACLGraphWrapper 重放与同步，不计图前输入准备和 CPU 查表。

开发复现命令，在上述容器和已构建扩展的仓库根目录执行。MANIFEST 对应 smoke_engine.py 所述的键名到 [dtype,shape] 映射。每次采集使用新目录。

```bash
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
Q4=experimental/qwen4_310p
python3 "$Q4/smoke_engine.py" "$CONFIG" "$MANIFEST" --graph --w8a8
python3 "$Q4/smoke_engine.py" "$CONFIG" "$MANIFEST" --w8a8
python3 "$Q4/smoke_engine.py" "$CONFIG" "$MANIFEST" --graph
export Q4_MSPROF_DIR="$(mktemp -d)"
python3 "$Q4/bench_model.py" "$CONFIG" "$MANIFEST" --graph
for profile in "$Q4_MSPROF_DIR"/*/PROF_*; do
  msprof --export=on --output="$profile"
done
python3 "$Q4/trace_summary.py" "$Q4_MSPROF_DIR"
```

## 结果口径

只读取 msprof 导出的 Ascend Hardware 时间线中有时长的任务，过滤 EVENT 记录、等待和重置。跨度取最后一个任务结束减第一个任务开始。任务并集去掉多流重叠和没有观测到任务的区间。两者都不能直接当作 HTTP 请求时延。按 AscendCL 的 aclmdlRIExecuteAsync 数量验证回放次数。

单位为 ms。最后一列表示每一侧各自的图回放次数。

| 形状 | 3.6 风格跨度 | Qwen4 跨度 | 3.6 风格任务并集 | Qwen4 任务并集 | 跨度差 | 每侧回放 |
|---|---:|---:|---:|---:|---:|---:|
| Prefill B1 × 3600 | 122.931 | 229.161 | 122.560 | 223.586 | 106.229 | 0 |
| 混批 63 × 1 + 3600 | 216.247 | 340.346 | 214.858 | 324.487 | 124.099 | 0 |
| Decode B64 | 26.155 | 29.508 | 26.136 | 29.477 | 3.353 | 1 |
| Decode B8 | 5.100 | 6.583 | 5.078 | 6.549 | 1.483 | 1 |
| Decode B1 | 2.330 | 3.525 | 2.310 | 3.494 | 1.195 | 1 |

混批中 63 个 decode 请求和所有纯 decode 请求的历史均为 3799。新请求从位置 0 开始。长输入中 project_gate 耗时 20.25 / 20.70 ms，Mul 与 Cast 两类任务合计比对照多 33.37 / 33.94 ms，分别对应 prefill 与混批。B64 图中 pack_pages 为 1.57 ms。算子名汇总不能确定所有 Mul 和 Cast 的模型归属，任务时间也不能与跨度直接相加。

离线引擎 W8A8 图和 eager 各完成 7 条请求，56 个输出 token 逐项一致。FP16 图也完成 7 条请求。两次图模式都有实际 replay 日志，图捕获各占 0.17 GiB。CPU 单测 18 项通过。

四层代理固定输入在 B1、B8、B64 的回放与对应 eager 的 hidden states 最大绝对差为 0。改变 token、位置和请求槽，翻转物理页表并覆盖历史 2050、2051、3799、3800 等边界后，Qwen4 的 B1 最大绝对差为 0，B8 和 B64 均为 0.00048828125，通过 atol 0.002、rtol 0.01 检查。抽查的 PLE 历史、QSA key 和尾部、GDN 卷积和递归状态与 eager 逐元素相同。7 补到 8、63 补到 64 的有效输出通过容差检查，未调度的 PLE 和 QSA 槽保持不变。

## 迭代与失败记录

- 0 卡初始化返回 EL0020，换 1 卡后正常。直接 npu_format_cast 和 ND 到 NZ 的 copy_ 均触发不可捕获的 Identity。对末两维为 [16m,16] 的已分块 mask 使用同流异步 D2D 复制。未更改通用格式转换。
- 第一版手工对照逐个销毁图，第二张图报 allocator use_count。探针改为持有所有 wrapper 直到所有图测完。
- B64 初版 mask 的 RepeatInterleave 单项 45.30 ms。改为 expand 和 reshape，Qwen4 图跨度降到约 38.6 ms，仍有 11.38 ms 的带 mask PA。接入紧凑页后，首次同形状测得打包 1.60 ms、PA 1.50 ms，图跨度约 29.7 ms。单次采样不保证固定加速比。
- 刻意把物理页改成 128，在 eager 对照就触发 PagedAttentionOperation 参数检查。ATB 要求 block_size × head_size 不超过 16384，维持 64-token 物理页。逻辑块不需要改成 64。
- 单张图的 B1 回放曾可用，但低并发逐规格捕获时，标量 scatter_ 在 AI CPU 的 ScatterElements 报 507018 / 0x2a。采用 32B 对齐的 index_copy_ 更新 mask 后，离线引擎完成捕获并进入实际回放。

真实 35B 权重、TP2 HCCL、真实大词表 CPU 查表延迟、服务并发与生成质量均未验证。单次采样包含主机调度抖动，不据此预测吞吐。
