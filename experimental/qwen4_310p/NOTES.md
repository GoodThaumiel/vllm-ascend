# Qwen4 310P 首轮适配和性能记录

工作树基于 `replayssm-310-dflash@99467896`，版本标记为本提交的 hc3 与 sim8。日期按开发机 2026-12-17。110 的两张 Ascend310P3 各自运行单卡任务，没有同时做 TP2。卡 0 使用原版 0.30.0-310p 容器，卡 1 复用了相同版本的运行栈。CANN 9.2.1，torch 2.10.0+cpu，torch_npu 2.10.0.post7，vLLM 0.30.0+empty，vllm-ascend 0.30.0。下列实验均无投机、无 ReplaySSM、无 flush、无真实缓存命中、无图回放。

## 支持差距

参考本机 0.30 `vllm/models/qwen4_exp/{amd,common}` 的权重映射和算法，以及 A3 平台的 [Ascend Qwen4 部署说明](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen4-35B-A3B.html)。910C 侧已有的 BF16 和稀疏路径不直接适用于 M200。读取原版 config 与 1466 个张量的名字、形状、类型，未在 110 存放权重。

| 模块 | 原有缺口 | 本次实现 | 剩余限制 |
|---|---|---|---|
| 注册和装载 | release 使用 qwen4_moe，0.30 模型为 qwen4_exp | 310P 限定的 config、ModelRegistry 和构造器适配，复用原参数映射 | 只接入文本生成 |
| HC / GatedResidual | 4 路、每路 2048，原路径依赖 GPU 算子 | 每层两个 HC，延迟合并，FP32 累加，融合注入与分组 RMSNorm，低秩 256 激活，四路门控平均，保留最终 mixer | 主投影沿用 vLLM Linear，跨 PLE 边界显式落地 |
| Engram / PLE | 原表与短卷积管理不适用于小显存 NPU | 第 2 层，CPU 分片表，2/3-gram 各 8 个 hash，TP 归并所选向量，独立请求保留 9 行，4 tap dilation 3 的 8192 通道卷积 + SiLU | 真实主机带宽、HCCL、并发常驻成本待测 |
| 10 层 QSA | 0.30 QSA 强制 BF16、FlashAttention、Triton | 复制 indexer，4 个 Q 头、1 个 K 头、128 维，4 token 均值压缩，首位置 RoPE，选择 512 个完整组并保留因果尾部。前 2051 token 等价稠密，之后用 NZ mask + SplitFuse | 保持选择语义，底层仍按稠密页计算。TopK 并列与 FP16 差异待真权重比对 |
| 30 层 GDN 与 RoPE | 纯文本配置仍带视觉字段，可能漏分配 RoPE | 使用标准 64 维部分旋转和现有 310P GDN、卷积、分块 WY、H/O 及 AR decode | 仅 FP16 state |
| MoE | BF16 原版融合专家，未提供现成量化包 | 原版转 FP16 或逐专家逐通道量化，ModelSlim 分派，复用 256 专家 top8 的 W8A8 路径 | 仅量化 routed experts，无校准，真实分布精度未知 |
| 调度、缓存 | 缺 PLE 和 QSA 历史、跨 chunk 元数据 | MRv1 读取 CPU token IDs，按 req_id 分槽，结束与抢占释放，重算从 0 开始，位置断裂直接报错 | 不支持 PC、异步、ACLGraph、MTP、远程 KV、视觉、跨进程迁移 |

## 算子测试与反例

* 本机 9 个 CPU 断言组通过，覆盖请求重排、释放、历史、hash、跨块压缩、部分旋转、因果掩码、量化和切分。TP2 EngineArgs 使用实际 config 通过，逻辑块 640，page 655360 字节。CANN 重新构建成功，绑定 RUNPATH 包括同目录及 lib。原生 310P 共享扩展用 mixed192-serve 构建。
* 设备 HC、PLE 以 CPU FP32 公式后转 FP16 比较。每项预热 5 次，7 组每组 10 次 NPU event 取中位。初始 2048 行大测试及一轮 JIT 对照在小内存容器中中断，弃用。最终卡 1 禁 JIT，1、2、7、8、9、16、17、33、64、128、512 行共 98 条记录（含 copy），最大相对 L2 1.45e-5。使用 CAST_NONE，FP16 搬运按 16 元素对齐，FP32 按 8 元素。注入列从 272 宽投影的最后一个完整块读取。
* 卡 0 512 行，单缓冲门控宽 256/512/2048 分别 641/476/332 µs。卡 1 双缓冲预取后为 402/340/292 µs。两卡负载不同，跨卡幅度仅作方向参考。卡 1 同次低秩 SiLU 从 513 降至 111 µs，融合 combine + norm 为 246 µs，按逻辑流量为 111 GB/s，同轮 copy 154 GB/s。该比值约 72%，卡 0 另一轮约 53%，只反映相对 copy 的利用程度。门控约 65 GB/s，另有 Exp/Div，尚无证据证明每项达到理论 roofline 60%。
* 物理页 640 在 SplitFuse 失败，head_dim 256 需要拆为 64，使用 runner 原有的逻辑到物理页映射。卡 0/1 交叉检查随机页表、混合长度和非连续稀疏 mask，KV 长度 2052/2211、4011/13、4200，Q 长度分别 1/7、129/13、1。最大绝对误差 0.001953125，相对 L2 小于 0.0008。卡 0 另测 B64 混合位置和 1/7/129/1024 行索引，掩码逐位一致。
* 卡 1 单层 B64、历史 3799，逐请求打分约 189 ms，批量 BMM、index_copy 后 5.0 ms。掩码构造由 68.8 降为 1.3 ms，含注意力由 79.3 降为 13.3 ms，纯稠密 attention 约 2.8 ms。PLE 逐请求约 23–26 ms，批量窗口约 9 ms。以上来自分次独立探针，有主机抖动，掩码与含掩码时延不可重复相加。
* 早期缩小模型用 8 专家 top2 触发空 block，32 专家版本遇到容器内存上限。切到 16 专家 top8 验证生成流程。发现 RoPE 缓冲为空、routed_experts 装载记录前缀错误、量化配置未挂载，均已修正。FP16 与在线量化的合成 BF16 权重装载验证通过，非零 0.01 的专家样本量化为 127，PLE 仍在 CPU。
* 单卡离线引擎走 LLM.generate，四层、16 专家、4096 词表、小 PLE、MNBT 1024、模型上限 4200、KV 512 MiB。短输入 [16,8]，混合 [2111,16]，长输入 [3600,3597,2099]，各生成 8 token。跳过 tokenizer，使用 token IDs。dummy FP16 只验证调度，不能用重复文本判断质量。合成张量用 DefaultModelLoader 的权重迭代器注入，未覆盖真实 safetensors 文件读取、完整 PLE 或 TP2。

最终 `smoke_engine.py` 在卡 1 分别执行 FP16 和 W8A8。使用同一份原版键名与形状清单、缩小模型、随机种子 42 和相同的 7 条输入。两次均生成 56 个有效 token ID，7 组结果逐位一致，跨混批的 16 token 请求两次输出相同。该对照仅作调度和装载回归，合成小权重下不能外推真实量化误差。

## 3600 输入、400 输出的结构对照

卡 1 `bench_model.py`，单进程 Gloo TP1 模拟 TP2 每卡尺寸，4 层随机权重，3 GDN + 1 注意力，256 专家 top8，路由专家 W8A8，hidden 2048。固定 TP2 局部尺寸，开启相同的 GMM 分派条件。Qwen3.6 风格对照复用相同层的 GDN、MLP 与 Qwen3Next 标准 GQA，替换为普通残差和 RMSNorm。Q4 另测完整 PLE 和跳过 PLE 的两组，实际 logits 均先做非零、有限检查。对照未加载独立 Qwen3.6 权重，未模拟量化包对其他线性层的差异。

sim1/2 修正原生扩展注册和 MoE 层计数。sim3 有并行编译和 swap 干扰，丢弃。sim4 为 4096 预算初探，sim5 修正 offsets 类型。sim6/7 的 MNBT 8192 直接构造模型，未显式加载 worker 共享算子库，不能用于优化后服务的预测。sim7 未加载时，两请求冷预填充折算为 5.137 / 6.173 秒。sim8 显式加载 7 个库，每个四层 prefill 在独立的非计时调用里确认 GMM 分派 8 次，日志命中 GMM1 prequant/epi8 与 GMM2 epi16，解码 0 次。以下使用 **sim8**。

一轮预热后同步计时 5 次取中位，单位 ms。状态清零与同步在计时外。折算时 Q3.6 乘 10，Q4 为无 PLE 的四层乘 9 再加一次有 PLE 的四层。表中的“命中”只模拟已存在 1498 个 token 的状态长度，保留 2102 个新 token，历史内容为占位值。

| 行数与历史 | Q3.6 四层 | Q4 四层无 PLE | Q4 四层含 PLE | Q3.6 折算 | Q4 折算 | 增幅 |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 3600 冷 | 122.583 | 170.068 | 224.661 | 1225.83 | 1755.27 | 43.2% |
| 2 × 3600 冷 | 232.336 | 326.469 | 434.486 | 2323.36 | 3372.71 | 45.2% |
| 1 × 2102 模拟命中 | 76.376 | 109.527 | 140.462 | 763.76 | 1126.21 | 47.5% |
| 3 × 2102 模拟命中 | 202.940 | 302.587 | 394.245 | 2029.40 | 3117.53 | 53.6% |
| B64 解码，历史 3799，补齐一组 | 36.667 | 56.390 | 63.997 | 366.67 | 571.51 | 55.9% |
| B64 解码，历史 3800，留尾 | 35.518 | 53.058 | 61.316 | 355.18 | 538.84 | 51.7% |

以 192 请求、C64、固定三轮满批为例，首 token 由 prefill 得到，每轮 399 次 AR 解码中按 100 次补齐组和 299 次留尾估计。冷输入 96 个双请求批，模拟命中 64 个三请求批。得到下列**串行计算量估计**，无调度器持续补入、混批、TP 通信、真实大表随机访存、完整词表投影或采样。不能对照此前带 DFlash 的 335 秒直接换算。

| 场景 | Q3.6 风格 | Q4 | Q4 额外 |
|---|---:|---:|---:|
| 两边均冷 | 652 s | 979 s | 50% |
| 两边假设 41.6% 命中 | 558 s | 854 s | 53% |
| Q3.6 命中，当前 Q4 冷 | 558 s | 979 s | 75% |

7200 行冷批的额外 1049 ms 中，单次 PLE 约 108 ms。解码多出 184–205 ms/步，PLE 增量约 8 ms。后续优先将解码 QSA 的筛选结果直接用于紧凑 KV 页或专用稀疏 attention，避免每层构造整张 NZ 掩码。其次评估 HC 重复投影和融合。恢复前缀缓存需要在同一边界保存 PLE 9 行历史、之前两枚 token ID、各 QSA 层的完整压缩组和原始尾部，并联动 KV 引用计数及抢占恢复。

本轮新增 [差异归因与同轮对照](DIFFERENTIAL.md)，覆盖混批解码前缀、紧凑 KV 和 HC 双缓冲。

[从 723544c 开始的 Kernel Loop](LOOP_723544c.md) 包含 HC 物化、投影和门控对照，QSA 页地址融合与 PLE 分阶段数据。

## 离线 ModelSlim W8A8

基线 `10aa8cd` 加本节同提交的 Python 适配，310P3 单卡独立容器，CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM / vLLM-Ascend 0.30.0、MRv1 同步、FP16 激活与 GDN 状态。纯 AR，无 PC、MTP、DFlash、ReplaySSM，flush 不适用。沿用已有 Qwen4 和 mixed192-serve 扩展，无 ABI 修改。用户入口见[服务清单](MODELSLIM.md)。

### 量化契约

核对 [ModelScope 权重](https://www.modelscope.cn/models/xinyanyy/Qwen4-35B-A3B-W8A8-Ascend) 的 config、量化描述、索引和 22 个 safetensors 头。索引 SHA256 为 `a4116b812ef4a242dadb175e40972ca71025b0d03af63c941bf462913be4e3c2`。94,892 个键中 31,010 个 I8 权重，均有一对 [out, 1] F32 scale 和 offset。头部能验证 dtype 和形状，不能判断 offset 的数值。按 310P 对称动态量化使用零 offset 做模拟，未下载权重数据。

- 与 3.6 相同的 40 层、256 路由专家、top8，复用 TP2 分片及 prefill GMM。共享专家、GDN 输入、QSA Q/K/V/O 和索引 QK 投影也为动态 W8A8。GDN 输出、HC 和 PLE 保持浮点。模型声明为 `Qwen4ExpForConditionalGeneration`，与原版 `Qwen4MoeForConditionalGeneration` 共用注册、配置约束、RoPE 和请求槽。
- 首轮在共享专家 Gate-Up 报 161002。通用 A8 融合捷径使用 INT32 输出，WeightNZ 要求打包整数 scale。310P 动态 Linear 显式退出此捷径，Gate-Up 和 Down 都走已注册的动态 INT8 Linear，携带 per-token scale 和 FP32 weight scale，保留激活和输出门控。其余 scheme 继续原分派。
- TP2 仅验证原配置解析、五项 prefill 设置、模型类解析到 310P、逻辑块 640 和 tokenizer-compat 的本地加载。未初始化双卡 HCCL。

### 设备验收与反例

| 范围 | 固定输入及条件 | 结果 |
|---|---|---|
| MRv1 离线 LLM，TP1 | 种子 42，四层 3 GDN + 1 QSA，16 专家 top8，词表 4096，缩小 CPU PLE 保留 128 分片，MNBT 1024，max-seqs 4，KV 512 MiB，图档 1/2/4 | 随机写出 ModelSlim safetensors，再走 DefaultModelLoader。逐通道核对全部参与的拼接 scale，INT8 权重、FP32 scale、FP16 CPU 表通过。三组输入 [16,8]、[2111,16]、[3600,3597,2099]，每条贪心生成 8 个 ID，eager 与图模式 56/56 一致，重复输入一致。原版入口的在线量化图回归也生成 56 个 ID，两种权重不互比。 |
| 四层单卡 TP2 局部形状代理 | 单进程 Gloo，256 专家 top8，路由中间宽度 256，每卡 8 Q 头、1 KV 头，随机参数直填，强制声明 TP2 分片用于 GMM；MNBT 8192 | 3600 行 prefill 和 63 个单步请求加 3600 行 prefill 的混批 eager 通过，GMM1/2 命中。B1/8/64 全图 capture 和 replay 通过，动态换槽和页表、历史 2050/2051、3799/3800、7→8 与 63→64 补齐通过。 |
| 长短历史混合的单步 QSA | 首次 B64 重放换槽后，eager 走 SplitFuse，图走直接读页 | 隐状态最大绝对差 0.002686，有 1/131072 元素超出 atol 0.002、rtol 0.01。对支持直接读页的 eager 单步批复用图侧语义，短行恢复有效顺序，长行沿用 TopK。原阈值复验三档正常和动态隐状态最大差均为 0，索引键、尾部、PLE 和 GDN 状态逐元素一致。无 direct 时长短混合仍回退 SplitFuse。 |
| 独立 QSA CPU 对照 | B16，随机页表，未提交页尾注入 NaN，长度 1–5、63–65、2047–2052、3799/3800，换页最长 4200 | eager 及五次图回放对 CPU FP32 参考最大绝对误差 0.001765，沿用同一门槛。 |

开发回归入口为 `smoke_engine.py CONFIG MANIFEST --modelslim`（加 `--graph` 切换）、`bench_model.py CONFIG INDEX --modelslim --graph` 和 `probe_direct.py --stress`。MANIFEST 是按原始键合并各分片头的 [dtype, shape] 字典，INDEX 为原包索引，量化描述与 CONFIG 同目录。CPU 侧 Qwen4 21 项、共享专家 15 项通过。未测真权重文本质量、完整 PLE 常驻内存、TP2 通信及 HTTP 吞吐，单卡对照不可外推为服务性能。

## neusemi W8A8

在 `bb69ffb` 上加入本节同提交的加载修复。使用 [neusemi 权重](https://www.modelscope.cn/models/neusemi/Qwen4-35B-A3B-w8a8) 的真实配置、量化描述、索引和 21 个 safetensors 文件头。逐键核对 93,646 个张量，其中 30,770 个 I8 权重的描述均为 W8A8_DYNAMIC，配对的 scale/offset 均为 FP32 [out,1]。路由专家 40×256×3 和 QSA 10×5 保持量化。相对 xinyanyy，30×4 个 GDN 输入投影和 40×3 个共享专家线性层改为浮点，无需补造 scale。不能照搬另一份权重的量化描述或性能结论。

### 真实分片的小张量检查

读取三份权重的 PLE 哈希参数，未下载完整大权重。原版和 xinyanyy 的三个 INT64 缓冲区与 0.30 的配置生成值逐项相同。neusemi 把它们转成 BF16，直接转 INT64 后，乘数 3/3、各头词表大小 16/16、偏移 15/16 改变。16 个不同的素数都变为 10027008。用原配置生成的整数转成 BF16 可以复现这 35 个值。加载时只对这三个 BF16 键校验并恢复，拒绝不符的布局，INT64 和查表数据沿用原加载流程。BF16 本身不能唯一确定原整数，此处的校准依据是与原版相同的 config 及已比对的原版整数。

CPU 单请求，token ID 10 至 3609，起始历史为两个 EOS 248044，逐位置比较 16 个头。直接回转时 57,600/57,600 个索引与原版不同，修复后 0/57,600 不同。该反例只衡量索引。CPU 单测 24 项通过，含错误值、错误形状、整数和 embedding 透传。

### 随机权重设备验证

Ascend 310P3 单卡，CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM 0.30.0+empty、vllm-ascend 0.30.0。纯文本 AR，无投机、prefix cache 或 ReplaySSM。启动参数见[服务清单](MODELSLIM.md)。

- TP2 仅完成配置解析。Qwen4MoeForConditionalGeneration 解析到 310P 实现，逻辑块 640，FULL_DECODE_ONLY，五项 prefill 配置生效。试读兼容分词器。原版和 xinyanyy 的 tokenizer-compat 下五份文件 SHA-256 一致。
- `smoke_engine.py --modelslim` 及 `--graph`，TP1 MRv1，四层 3 GDN + 1 QSA，种子 42，16 专家 top8，词表 4096，缩小 PLE 并保留 128 分片。按导出 dtype 写出随机 safetensors，交给 DefaultModelLoader，逐项检查量化 scale、非量化投影 FP16、CPU PLE 和精确整数。MNBT 1024，max-seqs 4，KV 512 MiB，图档 1/2/4。三组 [16,8]、[2111,16]、[3600,3597,2099] 每条生成 8 个 token，确认实际 ACLGraph replay，eager 与图模式 56/56 一致，重复短输入一致。
- `bench_model.py --modelslim --graph`，单进程 Gloo，TP2 局部形状四层代理，256 专家 top8、每卡 8 Q 头/1 KV 头，MNBT 8192。3600 行 prefill、3663 行混批 eager 通过，观察到 GMM1/2、Conv1d 和 GDN checkpoint 快路径。B1/8/64 的 decode 回放和动态输入对 eager 隐状态最大绝对差均为 0，7→8 与 63→64 补齐通过。

未验证双卡通信、全量 PLE 常驻内存、真实权重文本质量和 HTTP 服务性能。单卡随机权重结果不能证明实际量化精度。

## Qwen4 prefix align · 基于 b421dad3e

参照上游 [Qwen4 缓存布局](https://github.com/vllm-project/vllm-ascend/blob/b8b08b0d2a77fe9a8650d92dae87a50f277bc324/vllm_ascend/models/qwen4_exp/cache_config.py#L998-L1061) 和 [PLE 短卷积](https://github.com/vllm-project/vllm-ascend/blob/b8b08b0d2a77fe9a8650d92dae87a50f277bc324/vllm_ascend/models/qwen4_exp/ple.py#L270-L315) 的状态归属，适配 0.30 MRv1。启用整页前缀缓存时，PLE 单独注册 short-conv Mamba 组，与 GDN 一起走 align 复制。每个请求写入当步最后一个私有 Mamba 块，图补齐行写入独立尾部空间。CPU n-gram 从请求中读取命中边界前两枚 token。310P 仍按请求槽执行 QSA，完整四元组压缩键随主 KV 的物理页号保存，命中后拷回请求槽。页长必须是 4 的倍数。主 KV 页的生命周期由调度器决定，无额外哈希或淘汰表。

### 单卡四层随机权重验证

Ascend 310P3，CANN 9.2.1，torch 2.10.0+cpu，torch_npu 2.10.0.post7，vLLM 和 vllm-ascend 0.30.0。neusemi 的 ModelSlim 描述与权重键，随机种子 42，4 层、16 专家、缩小词表与 PLE，FP16 状态、CPU PLE。同步 MRv1 离线 LLM，TP1，max-model-len 4200，max-num-seqs 4，实际 C1/C2，FULL_DECODE_ONLY 捕获 1/2/4，greedy 8 token，Mamba align，未开启投机或 ReplaySSM，flush 不适用。对照使用相同权重，重置前缀缓存、单发 1600 token 预热、两条相同开头不同后缀的 3600 token 请求、交换顺序和单请求复测。

- 第一版把 PLE 也保存到主 KV 侧表，MNBT 1024 命中正常但跨批形状有一条第 7 个 token 分叉。最终采用单独的 Mamba 组。最初在分配完整性断言后才创建 PLE 张量，调整到断言前。自动规划 15309 块的一次捕图在 Mul 报 207001 分配失败，后续代理固定 128 块。该限制仅用于小模型回归，未改服务定容。
- MNBT 8192 的主机 CPU FP16 锁页缓冲 [8192,2048] 在测试机初始化时出现段错误。宽泛替换 torch.zeros 的诊断版又触发 grouped affine 检查，已弃用。只在测试进程为上述尺寸的 CpuGpuBuffer 指定 pin_memory=False 后，13 条请求完成，双请求冷跑均为 0 命中，预热后均为 1280，换序均为 3200。两条对应后缀输出逐 token 一致，单请求 0/1280/3200 也一致。未修改生产的锁页策略。该结果不覆盖默认锁页条件下的 8192 启动。

- MNBT 1024，默认锁页，13 条请求完成，ACLGraph 实际回放。单请求冷跑、命中 1280 和命中 3200 均逐 token 一致。双请求预热后与清缓存后结果一致，后者第二条调度时已经复用了第一条的 1280 个 token。3200 命中时交换顺序也一致。跨切分比较时一条第 7 个 token 在 132 和 1395 之间互换，两侧 top-2 间距约 0.00074 和 0.00219。未命中时也能复现两种结果，保留为数值敏感性观察，未确认根因。先前强制所有切分逐 token 一致的测试在此失败。当前单请求与同条件复测仍要求一致，跨切分单列首分叉，仅当两边 top-2 均为分叉的两枚 token、双侧间距都小于 0.01 时记录放行。用这两轮设备输出回放了该检查。

### TP2 配置与分组验证

使用 neusemi 配置和独立 tokenizer，TP2、C64 上限、MNBT 8192、4200 上下文，FP16，align，FULL_DECODE_ONLY。EngineArgs 解析得到块长 640 和指定图档。按模型构造 40 层模拟规格，在指定 LBNHC 后通过实际分组函数得到 GDN 3×10、主注意力 1×10、PLE 1×1。GDN 物理槽为 10 个，每块每槽可回收 655360 − 548864 = 106496 字节。10 个 QSA 索引占 409600 字节，PLE 占 147456 字节，合计 557056 字节，未超出 1064960 字节的原填充。额外图补齐行按 max-num-seqs 分配，C64 约 9 MiB/卡。以上是页布局核算，不能直接换算成有效并发或吞吐。

本地 27 项 Qwen4 单测通过，容器内 8 项无参数共享槽测试通过。未验证完整 35B 权重、真实 TP2 通信、C64 持续补入、抢占恢复、长输出质量和服务性能。服务参数见 [Prefix align](MODELSLIM.md#prefix-align)。

## Qwen4 MTP

基于 `2433377c4` 的组合接入，命令见 [MTP 服务清单](MTP.md)。仅改 0.30.0 适配和测试，继续用已验证的 310P SD kernel。原 AR 路径没有投机历史，无法直接把每次 forward 的全部输入当成已接受记录。

### 路径和负例

- 最初 MTP dummy run 将四路 HC 的 8192 通道写入 2048 通道的缓冲，随后发现草稿子步没有对应的旋转位置切片。对 Qwen4 MTP 按 HC 宽度分配，逐子步用自己的位置更新旋转切片。草稿和 target 共享词嵌入及输出头，MTP 的浮点层不套用 target 的 W8A8 描述。
- CPU PLE 保留查表和按请求取前两枚 token 的语义。PLE 短卷积每页保存 9+K 行，接受后选择窗口，换页时沿用 Mamba 的窗口复制。GDN 独立 ring 由 cursor 推进，复制 checkpoint 时不再把偏移应用于单状态 PLE 组。候选尾部不发布到共享缓存。
- QSA 保存按请求归属的未完成四元组与候选，回退后覆盖失效部分。MTP 有独立索引，按请求保存原始索引 key，首轮草稿更新后才同时发布两套索引快照。对 4200 上下文、C64，一层草稿的原始 key 侧表为 65.625 MiB/rank，尚未压缩。后续子步有位置 D2H，组合路径限制为同步 eager。
- MTP 输入移位，页末 KV 依赖下一枚 token。中间 prefill chunk 的最后位置使用实际下一枚 prompt token。Qwen4 MTP 的完整前缀页复用键在原 vLLM 链式键上追加边界后的 token，防止两个后缀在第一枚就不同时复用错误草稿页。牺牲部分边界命中以保证正确性。

### 单卡功能验证

Ascend310P3，CANN 9.2.1，torch 2.10.0+cpu，torch_npu 2.10.0.post7，vLLM / vllm-ascend 0.30.0。单进程 MRv1 LLM.generate，TP1，greedy，MNBT 1024，max-model-len 4200，max-num-seqs 4，实际 C1/C2，640 token 逻辑页，128 个块。以 neusemi ModelSlim 分片布局构造随机权重，种子 42，三层 GDN + 一层 QSA + 一层 MTP，GDN 缩为 TP2 每卡的 8/16 头，词表 4096，16 专家 top8，缩小 CPU PLE。预留的四个请求槽和保留槽共占用 2,979,840 字节独立 ring。测试进程就地执行模型类检查以节省主机内存。

逻辑历史 16、物理 ring 32，FP16 checkpoint、D/K，FP32 G。verify v1/tile64，compact v1/tile32，7 核。对每次调用读取 cursor、verify、compact 的状态。表中 verify 和混批按 GDN 层调用计，混批是其中同时存在 prefill 的调用。flush 是按层累加的行标记，不能换算成有多少个独立调度步。诊断读回会同步，不作为性能对照。

| K | 逻辑 / 物理宽度 | verify | 含 prefill | flush 行标记 | 受控草稿 |
|---|---|---|---|---|---|
| 1 | 2 / 4 | 351 | 24 | 6 | 未附加 |
| 2 | 3 / 4 | 351 | 24 | 9 | 未附加 |
| 3 | 4 / 4 | 399 | 24 | 21 | 40 token 一致 |
| 4 | 5 / 6 | 390 | 24 | 27 | 40 token 一致 |
| 5 | 6 / 6 | 387 | 24 | 75 | 40 token 一致 |
| 6 | 7 / 8 | 381 | 24 | 138 | 40 token 一致 |
| 7 | 8 / 8 | 459 | 24 | 468 | 第 6 位（从 0 起）近并列，另测全收通过 |

- 各档先做 1600 预热、两条 3600 不同后缀、完整重复、换序、清缓存及 C1 回归。预热后共享 1280，重复命中 3200。每条取 8 个输出。改变第 3201 枚输入后，不再复用 3200 整段。另做 3198 输入 + 40 输出，跨过 3200 页界和 ring 尾部。CPU 的 QSA 回退测试覆盖 K=1–7 所有有效接受数和起点 2049–2052、3799、3800。29 项 Qwen4 和 16 项 ReplaySSM CPU 测试通过，含物理宽度、短行打包、输出还原和旧 DFlash 路径。
- 受控用例仍运行完整草稿模型，仅在其返回后用已记录的 greedy 结果替换候选，循环全收、全拒和部分接受，保留真实拒绝采样。K=5 的首批输出偏移为 1、7、8、11。K=1/2 的设备轮次在加入该用例之前完成，K=3–6 当时采用切片注入。
- 负例：K=7 受控用例在读取状态码时异步报 507015，设备日志定位到 GatherV2 非法地址。缩小复现后发现仅在测试注入中，把 6 个值部分写入含 7 个 ID 的设备行，最后一项从 2619 变成 3360569061754253051，超过词表。改为生成完整的一行、尾部填合法 ID 并读回核对。未改服务的采样器和设备内核。整行写入后 K=7 通过。第 7 枚输出（index 6）在 1945 和 848 之间翻转，普通组与受控组 top-2 的 logprob 间距分别约 0.00025 和 0.00170。只把首分叉记作近并列，不判定后续 40 枚一致。另用 3600 输入验证全收 7 个草稿且下一次偏移从 1 变为 9。所有 K 的冷/热和换序短对照均通过。

### TP2 配置和缓存预算

单卡进程读取 neusemi 原配置、量化描述和兼容分词器，构造 TP2 EngineArgs，K=1–7，最大上下文 4200、C64 上限、MNBT 8192，显式 768 与自动页长交替。调用 310P 后端的混合页对齐逻辑，全部得到 768，MTP 解析为 Qwen4ExpMTP。按 40 层模型和 1 个草稿层的规格模拟分组，三个 10 层 GDN 组复用 10 个状态槽，11 层全注意力一组，PLE 单独一组。此模拟不提供实际草稿组标记，出现未识别独立 draft group 的上游告警。实际分配以服务日志为准。

- K=5 时 640 页来自 GDN 的空余为 (655360 − 589824) × 10 = 655360 字节，PLE 加 QSA 需要 229376 + 40960 × 11 = 679936 字节。TP2 MTP 自动页长取至少 768，K=7 时仍有 (786432 − 606208) × 10 = 1802240 字节，覆盖 262144 + 49152 × 11 = 802816 字节。1600 相同开头在第 1537 枚也相同时可复用 1536。上述属于布局估算，未测真实并发。
- 未测完整权重、TP2 通信、HTTP、长输出质量、抢占恢复、极限上下文、C64 持续补入和吞吐。代理的缓存自洽检查没有证明与真实 AR 数值等价。组合不支持 ACLGraph、异步调度、外部 KV、DFlash 或 DFlash2。

## Qwen4 MTP FULL_DECODE_ONLY 增量（起点 53dca6efa）

Ascend310P3 单卡 TP1，CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7、vLLM/Ascend 0.30 MRv1。neusemi ModelSlim 结构随机张量，4 层目标、1 层原生 MTP、16 experts，GDN 每卡 8/16 heads，FP16 checkpoint，独立 32 ring，PC align 640，最大 4200，C4 上限、实际 C1/2、MNBT 1024。1600 warm、3600 换序、3198+40 跨页控制接受。统计 replay 在已捕获的 wrapper 返回后进行，状态计数按层，flush 是各层标志求和。图外检查 status 会同步，不能作为性能数据。

- 初次 MTP 草稿 Dynamo 不支持 qwen4_310p.square 的 fake tensor。沿用目标侧 skip_compiled 和原生 ACLGraph。参考 [TorchAir 模型捕获约束](https://gitcode.com/Ascend/torchair/blob/master/docs/zh/npugraph_ex/quick_start.md)，未启用 npugraph_ex。
- K3 只开 target 图时回放 125 次。双图捕获 B1/2/4 后一次运行报 207001，运行时加载参数失败，未确诊根因。改 B1/2 双图通过，target/draft 各 125 次，verify 399 层次，混批 24 层次，flush 21，最大宽度 4，受控偏移以 1/5/6 开始。
- CPU Qwen4 30 项和 ReplaySSM 16 项通过，含 K1–7 接受后回滚与 2052、3799 边界。scratch 内容无契约，仅比较 live keys。未测 40 层 TP2、真实权重质量、吞吐、C64 显存和连续抢占。图外仍有 PLE 初始 lookup 和接受索引同步。
- K7 B1/2 双图通过，target/draft 各 118 次，verify 378 层次，混批 24 层次，最大宽度 8，受控偏移 1/9/10。原探针原始 flush 标志合计 390，包含批内多行及可能的缓冲尾部，不能解释为实际 flush 轮数。

## Qwen4 + RedHatAI DFlash2 + PC + FULL_DECODE_ONLY（基于 fbad69f29）

适配 [RedHatAI 发布配置与权重头](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-speculator.dflash2/tree/49ab9ca915c9e1feb7df30313b1c6b3fb42eba4a)。真实目标取 0、3、28、35、39 层 PLE 之后、attention 之前的 hc_mix，每层 2048，按顺序拼成 10240 并投影至 2048。草稿 5 层，16 Q 头、2 KV 头、head_dim 256、FFN 6144、全层非因果滑窗 2048、selector rank 256 / top 16。这里的草稿数 K 与逻辑 KV 页长独立。用 greedy 和位置 1..K，保留原生 MTP 入口作为另一组。

**环境与口径**　Ascend310P3 单卡 TP1，CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM / Ascend 0.30.0、同步 MRv1 LLM。四层 neusemi ModelSlim W8A8 随机目标，16 experts，GDN 缩至每卡 8/16 头；草稿用 81 个权重名和形状生成 BF16 随机张量，运行 FP16，保留 5 层与真实头数，词表缩到 4096，mask 4000，aux 改 0–3，fc 输入 8192。主机 PLE 同步缩小。目标 seed 42，草稿 seed 215。C4 上限，实际 C1/C2，MNBT 1024，最大长度 4200，128 个模拟块，历史 16、独立 ring 32。每组一个进程，验证时同步读回状态，未计时。

| 实验 | K | align 页长 | 唯一 capture 批量 | 逻辑/物理宽度 | verify/compact variant | target/draft 回放 | flush 标志和 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mgdf6 | 7 | 640 | 1 | 8/8 | 2/2 | 82/82 | 348 |
| mgdf8 | 5 | 640 | 1 | 6/6 | 2/4 | 82/82 | 60 |
| mgdf9 | 7 | 768 | 2 | 8/8 | 2/2 | 20/20 | 348 |
| mgdf10 | 1 | 768 | 1 | 2/4 | 2/2 | 82/82 | 6 |
| mgdf11 | 7 | 768 | 1 | 8/8 | 2/2 | 82/82 | 348 |

- mgdf9 与 mgdf11 逐请求核对，切换 B1/B2 单档捕获后 14 条输出共 144 个 token 全部一致。mgdf10 与 mgdf11 跨 K 比较时 13/14 条相同，3070+40 的第 7 个输出发生首分叉，1631 和 166 交换前两名，logprob 间距分别为 0.00293 和 0.00122。保留记录，不据此判断真实模型精度。
- CPU 对 256 维 NeoX RoPE 的 TP2 非连续 Q/K 输入逐元素对照，B1/2/4、K1–7，预先填表和动态位置两条路径均与分半公式一致。

- 各组 verify tile64、compact tile32、7 核。统计已捕获 wrapper 的实际调用，selector 由 draft 图内执行。每组 330 层次状态检查，含 24 混批层次。flush 按行按层求和，mgdf6 未截断 buffer 尾部，不作为实际提交次数。每轮有 1600 warm、3600 两种同前缀后缀换序、冷启动与缓存重置、跨页 40 token 生成。640 页命中 1280/3200，768 页命中 1536/3072。上述各组前 8 token 的换序与冷热对比一致，混批切分变化均未发现首分叉。
- 原 0.30 Qwen4 校验仅允许内置提案，单独放行指定 DFlash2。CANN 310P 原生 ApplyRotaryPosEmb 不接受 256，改为 NeoX 半宽配对。SWA 与 PLE 混入目标分组时显存预算不成立，改按目标先分组再追加 SWA 及独立 PLE。目标单独建组期间可能打印未找到 draft 的提示，最终核对日志中的 draft KV groups 和真实回放。
- mgdf5/7 分别在 K7/K5 同时捕获 B2、B1 时遇到 207001。第二档加载运行时参数失败，K5 显示 H2DMemCopy 找不到 DMA 信息，设备仍有空余。单独捕获成功，尚未定位多档资源限制的根因。服务默认只捕获 B1。
- meta4 用原始两份配置构造 TP2 EngineArgs 和模拟 LBNHC specs，通过 K1–7。每档分组 10/10/10/10/5/1，768 页预算上界 15728640 B/块/卡，含回收前的 GDN padding。分组单测验证不同页长回退和 PLE 隔离。不是实际 HBM 测量。CPU Qwen4 30 项、ReplaySSM 16 项、DFlash 25 项通过。启动参数拦截检查两条路径 K1–7 × eager/graph 共 28 组，已修正旧版 Bash 下空数组展开。
- 未验收真实 40 层权重、TP2 通信、完整词表候选质量、概率采样、抢占、持续补入及吞吐。不能用随机张量的缓存自洽性推断真实接受率或与 AR 的数值等价性。

## Qwen4 DFlash2 多档捕获

基于 f71568829。沿用上一节的 Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM / Ascend 0.30.0。TP1 四层 W8A8 随机目标、五层 FP16 DFlash2、CPU PLE 缩表，非 MTP。PC align 768、MNBT 1024、C4、最大长度 4200、128 块、同步 MRv1 FULL_DECODE_ONLY。ReplaySSM history 16 / ring 32，verify v2 tile64，compact K7 v2 / K5 v4 tile32，7 核。K7、K5 宽度分别为 8、6。每组独立进程，串行。每个批量对应一张 target 图和一张 draft 图。

| 组 | K | B | 变量 | 结果 |
|---|---:|---|---|---|
| ma01 | 7 | 1/2 | 基线，Runtime INFO | 两侧各 102 次，verify 330 层次，混批 24，flush 标志和 348 |
| ma02 | 7 | 1/2/4 | 基线，后续均 Runtime WARNING | B4 完成，B2 捕获报 207001，外层显示 Mul |
| ma03 | 7 | 1/2/4 | 每档前同步、清空未用 host cache、GC、malloc_trim | B1 失败，外层显示 MatmulWeightNz |
| ma04 | 7 | 1/2/4 | 全程 TASK_QUEUE_ENABLE=0，采集内存映射 | 通过，不能单凭一次成功归因于队列 |
| ma05 | 7 | 1/2/4 | 仅捕获期切换队列 1→0，结束恢复 | B1 失败，不采用 |
| ma06 | 7 | 1/2/4 | 默认队列，隔离测试容器内存 | 通过 |
| ma07 | 5 | 1/2/4 | 同 ma06，增加捕获前分档日志 | 通过 |
| ma08 | 7 | 1/2/4 | 同 ma07，重启独立进程复测 K7 | 通过 |

ma02/03/05 首个 Runtime 错误均为主机 HostMemAlloc 6356992 字节失败，drvRetCode=6，随后 H2DMemCopy 查不到 DMA 信息、加载参数失败。以 ma02 为例，两个错误相隔 30 µs。根据 [CANN 9.2.1 驱动错误码](https://gitcode.com/cann/runtime/blob/v9.2.1/pkg_inc/driver/ascend_hal_error.h#L40) 和 [H2DCopyMgr](https://gitcode.com/cann/runtime/blob/v9.2.1/src/runtime/core/src/pool/h2d_copy_mgr.cc#L339)，HBM 申请成功但主机申请失败时可以返回设备指针而不注册 DMA 映射，后续第 242 行返回分配错误。207001 本身不唯一指向主机。之前 mgdf5/7 缺首条分配日志，无法逐次确认。

Qwen3.6 与 Qwen4 共用精确 descriptor、ACLGraphWrapper 和 DFlash 草稿捕获入口。Qwen4 多出 HC、PLE、QSA 和 256 维 RoPE 等差异计算，双图任务量与主机驻留集合不相同。未做同机等规模 Qwen3.6 资源对照，无法把主机内存差额归给其中某个模块。

ma06 起仅给本次临时容器设 memory 1800 MiB、memory-swap 4 GiB（含内存），利用已存在的交换空间让测试进程更早回收页面，给驱动留物理内存。主机总 RAM 约 3.3 GiB。ma02 错误当秒 MemFree 约 69–82 MiB，ma06 捕获期间样本约 308–334 MiB。无全局调参，没有关闭异步任务队列或重试失败的图。低内存隔离仅用于功能复验，不适用于真实权重的 CPU PLE，不评估性能。

ma04/06/07/08 用相同输入。原 14 条 warm、共享前缀、换序、重置、跨页用例外，增加 7 条 64 token 短输入，按 B4、B2、B1 触发实际回放。每轮共 21 条、200 个输出 token，verify 393 层次（含混批 24），K7/K5 flush 标志按层按行累计 474/81。三档 target 与 draft 各 89、27、7 次，共各 123 次。ma07/08 分档采样的主机可用内存分别为 596/581/566 MiB、601/592/573 MiB（按 B4→B2→B1），不代表通用阈值。

K7 ma04/06/08 三组输出 ID 和缓存命中数一致，原 14 条的 144 个输出也与 ma01 相同，logprobs 未逐位一致。不同 K 的 ma07 与 ma06 有 20/21 条输出相同，3070+40 在索引 6 首分叉，1631 和 166 互换，前两名 logprob 差约 0.00293/0.00122。不据此断定数值等价。CPU 30+16+25 项通过，启动参数构造 K1–7 × 4 种档位 × eager/graph 通过。真实 40 层 TP2 的主机内存余量、双 rank 回放、完整词表和吞吐仍未验证。

## Qwen4 DFlash2 · RadixArk / Inco 与 Red Hat

基于 3e5f2fca6 的本次 Python 改动。核对 [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8)、[incoai](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe)、[RedHatAI](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-speculator.dflash2/tree/49ab9ca915c9e1feb7df30313b1c6b3fb42eba4a) 的配置和 safetensors 文件头。前两份配置逐字节相同，81 个 BF16 张量的名称与形状一致，发布文件摘要不同。与 Red Hat 同名的 81 个张量中，每层 Q/K/V/O 投影与 Q/K norm 共 30 个形状不同。详见 [DFlash2 服务说明](DFLASH2.md)。

- 原始目标和草稿配置，仅 TP2 元数据。RadixArk/Inco 用 C64、MNBT 8192、13 档，Red Hat 用 C4、MNBT 1024、三档。K1–7 都得到 768 token 逻辑页、分组 10/10/10/10/5/1。128 维分配独立 NZ 槽后每卡每池块 17694720 字节，256 维共享为 15728640 字节。自动预算限制实际物理字节数。第一次测试用未定容的 MambaSpec.block_size=-1 校验逻辑页，导致 layout 为空。改为比较 attention 组的逻辑页，align 模式保留原有 GDN 约束。CPU 31+16+25 项通过，含取层冲突、错误 mask、错一层与因果方向拒绝。容器 KV 单测 14 项通过。
- 实机为单卡 310P3、CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM/Ascend 0.30.0。smoke_engine.py，TP1、neusemi 风格四层随机 ModelSlim 目标、CPU PLE、五层 BF16 随机草稿转 FP16、词表 4096、FC 输入 8192、K7 greedy、ReplaySSM SD、PC align、C4、MNBT 1024、FULL_DECODE_ONLY。早期 inco01 试用了包含最终混合输出的四层取法，不对应发布配置，舍弃。正式代理统一取输入 0/1/2/3，平铺配置用输出 -1/0/1/2 转换。真实 40 层取 20/24/28/32/36 的检查只在配置层完成。
- radix02 和 redhat03 两组均通过。草稿 kernel 页分别为 128、64 token，2048 滑窗 causal 分别为 true、false。每组 21 请求共 200 输出 token，覆盖 1600 预热、3600 前缀命中与重置、请求换序和 3070+40 跨页。每组 verify 按层计 393 次，含混批 24 次，flush 按行按层累计 474 个标志。target 和 draft 分别回放 123 次，B1/2/4 各 89/27/7 次。两组内前缀切分对照均无首分叉。此为隔离小内存容器上的功能测试。未验证真实 35B TP2、C64 全档捕获、接受率、容量或吞吐。

## 310P 算子加载顺序回归

基于 d94ad2487。原路径优先加载镜像里的 DFlash，新编译的绑定即使有 mask_copy_ 也可能被旧绑定遮住。现按单库依次检查 build、build-c921、镜像，覆盖 12 种绑定。损坏或缺注册的本地库不重试另一个版本，避免进程中的部分注册冲突。

本地 macOS arm64、Python 3.12、PyTorch 2.14.1。用两份同名 C++ Torch 注册库独立起进程，新版和旧版并存时 mask_copy_ 存在，移开本地绑定后命中仅有 prepare_ 的镜像替身。启动脚本使用模拟 vllm 命令，TP2、K7、C64、MNBT 8192，三种目录、混用、缺 DFlash、缺 ReplaySSM 共六种结果符合预期。首次 CPU 回归中九项旧 WY 测试桩缺 compute_raw_wy_for_prefill，补齐后 310P 相关 80 项及 Qwen4 31 项通过。ReplaySSM 全集因本机未装 vLLM 和原生扩展有四项跳过。只验证加载和启动参数，未执行 NPU、真实模型或服务性能测试，无实际请求及 flush 数据。

## K7 greedy 低接收率定位

基于 494e8fdd1。用户反馈多种 Qwen4 DFlash2 草稿接受率都很低，尚无逐位置数据。上次 310P3 CANN 9.2.1 TP1 四层随机权重仅验证图回放和 target 输出一致性，不能验收预测质量。

- 直接按 safetensors 文件头及行偏移读取 ModelScope neusemi/Qwen4-35B-A3B-w8a8 第 10 片和 Qwen/Qwen4-35B-A3B 对应 embedding。248044 到 248077 共 34×2048 个 BF16 元素逐位相同。两端行的 L2 范数分别约 0.6054、0.4019。仅排除这段原始 embedding 导出差异，不能排除 TP 装载或其他权重差异。
- 本地 macOS arm64、Python 3.12.15、PyTorch 2.14.1 CPU、safetensors 0.7.0，无 NPU。B1 K7 合成测试，词表 248320、5 层、隐藏宽 32、4 Q/2 KV 头、head_dim 8、19 行上下文，平铺 causal 与嵌套 noncausal 两种配置。全词表分块 Top16 与完整投影重合 16/16，第二索引层 attention 置零触发 relative L2=1。另覆盖 0–7 接受数、跨页 3581–3588、2048 滑窗、错误页表、拒绝尾部和候选错位。没有运行 ReplaySSM flush。首轮未安装 safetensors，补齐临时依赖重测四项全部通过。
- tests/ut/replayssm 用 unittest 程序化 discover 跑 196 项，跳过 4 项（缺少 vLLM 或 Meta 扩展）。最初 CLI discover 被 Meta 用例误读为库路径，改为不带参数调用。Qwen4 另 31 项通过。stub vllm 命令校验 TP2 K7 C4 MNBT 1024 的 eager/graph × 开关共四组配置。真实 310P3 TP2、完整权重、缓存命中与接收率尚未复验。诊断路径会额外同步，未测性能，默认关闭。

## Qwen4 DFlash2 K7 低接受率和 FP16 范围

基线 4053d4ac6 的审计格式，用户确认 RadixArk，310P、TP2、neusemi W8A8、greedy，短请求 B1、首轮上下文 24、K7。日志未附精确 SHA、CANN 小版本、flush 数和块表内容。服务累计接受 5/630，首 32 个配对中接受 2 个草稿 token。anchor、输入、草稿交接、拒绝采样、selector 选边自检均为 32/32，第一名命中 1/32，Top16 包含目标首词 30/32。没有发现采样器违背给定候选和分数的证据，不能据此证明分数正确。

首轮 NONE 的 2.mlp 相对 L2 为 0.001991，3.conv 为 308.469513。3.mlp、4.attention 和 4.mlp 在首轮及其后 31 轮 FULL 都包含非有限值。原探针在这两个边界间没有记录 MLP 输出卷积和残差。首轮 position_after_commit_ok=false 来自把 prefill 最后一个 bonus 的数量当成整个 prompt 长度。之后 31 次提交位置通过。第二轮读取 HC 时草稿图已回放，原 target 输出视图可能被复用，改读实际暂存给 FC 的张量。尚未验证第二轮异常值的来源。

### 本地 FP16 范围消融

基于 4053d4ac6，arm64 CPU，Python 3.12.15、Torch 2.14.1、单线程。用本节上文三份公开草稿的原始 BF16 fc、五层和最终 norm 权重、neusemi 词表第 100 行作为合成 anchor 和各自真实 mask embedding。B1、K7、24 个上下文行、5 个 2048 维 HC 输入，随机正态数分别乘 0.546、0.442、0.617、0.552、0.766，种子 128–133。使用 CPU FP32 dense 作为对照，投影以 FP32 乘加后舍入 FP16，down 按中间维对半拆分、两个结果转 FP16 后求和。使用实际 decoder forward、分组卷积、MLP 与归一化替换代码校验，Attention 用稠密模拟，无真实 TP 通信、KV 缓存、ReplaySSM flush、LM head 或生成。下表为保持有限的样本数及最终归一化输出相对 L2 范围。

| 草稿 | 原 FP16 | 只拓宽输出卷积、残差、RMSNorm | 再缩放 up 分支 | 新版相对 L2 |
|---|---:|---:|---:|---:|
| RadixArk | 0/6 | 1/6 | 6/6 | 0.01697–0.06093 |
| Inco | 0/6 | 2/6 | 6/6 | 0.02085–0.05280 |
| Red Hat | 6/6 | 6/6 | 6/6 | 0.00119–0.00186 |

合成 HC 下前两组的首次越界发生在第 0 层 MLP 输出卷积，比真实服务观察到的突变早。仅拓宽残差仍有 9 个样本在 down 投影溢出。新路径给 up 分支除以 64，保持 gate 不动，down 的 TP 归约后用 FP32 乘回 64。没有截断或替换 NaN。新版 RadixArk 个别中间 attention 相对 L2 仍达 0.1833，不能用有限性代替接受率验收。Red Hat 未在本探针重现溢出，低接受率原因待验证。

### 单卡 310P3 范围压力测试

同一改动，CANN 9.2.1、Torch 2.10.0+cpu、torch_npu 2.10.0.post7、vLLM-Ascend 0.30.0 镜像。单卡单进程，B1、K7，模拟 TP2 本地形状。种子 20261223，随机 FP16 输入，8×3072 gate 和 up、2048×3072 down 权重、两 tap、组宽 16、残差宽 2048。仅测实际 MLP 的 SwiGLU、单卡 down、输出卷积、残差和归一化。以预生成 gate/up 代替前级投影，未执行 TP 归约、整层、采样或 ReplaySSM。以 CPU FP32 为参照，门槛为新版各阶段相对 L2 小于 0.003。普通输入后依次提高 up 和残差幅值，再换一份普通输入。下表为最终归一化输出相对 L2。

| 幅值因子 | FP32 down 峰值 | FP32 输出卷积峰值 | 原 FP16 eager | 只拓宽 eager | 新版 eager | 新版 ACLGraph |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 274.75 | 1611.26 | 0.000593 | 0.000358 | 0.000358 | 0.000358 |
| 64 | 19942.59 | 117400.20 | NaN | 0.000362 | 0.000362 | 0.000362 |
| 512 | 148243.73 | 919367.63 | NaN | 0.143939 | 0.000366 | 0.000366 |
| 2048 | 634876.31 | 3481646.00 | NaN | 0.492567 | 0.000360 | 0.000360 |
| 1，换输入 | 265.92 | 1642.19 | 未测 | 未测 | 未测 | 0.000357 |

首次独立探针遗漏服务端 `NPUWorker310.init_device` 中的 `jit_compile=False`，普通幅值的原路径也异常，图捕获在 ConcatD 失败。按服务配置重跑后此异常消失，这次失败不归因于线上模型。正式测量 3 次预热后单图固定地址换输入回放 5 次。幅值 64 下 down 仍准确，原卷积已失真，512 及以上只拓宽残差也无法救回此前的 down 误差。未测完整草稿图、TP2 服务接收率恢复或时延。CPU 回归 199 项含跳过 4 项，另 31 项 Qwen4 通过。
