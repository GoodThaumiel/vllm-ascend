# Qwen4-35B-A3B 的 full 档位

[910B4 服务化 Profiling 与离线分析](SERVING_PROFILE.md) 覆盖 TP2/4/8、真实 HTTP 回放、Prefill / Mix / Decode、HCCL、Host API、算子热点和离线 HTML 报告。已有对应 full 构建时无需重新编译。

## B4 V3 纯 TP2 / TP4 / TP8 验证版

使用 `full --b4-v3`。保留 BF16、MTP3、MNBT 16384、最大上下文 17408、最多 64 个序列、PP1、DP1。未开启 EP。B4 实机编译、显存、逐层精度和 E2E 仍待验证。建议从 TP4 开始。若单卡可用显存只有 32 GiB，两卡容纳 35B BF16 权重已很困难，另需 KV、图和运行时空间。算子检查通过不代表整网能装下。

### 编译一次

使用配套 A2 开发镜像、vLLM 65ada0c40 和 CANN 9.3.0.P253。已有 B4 full 或 V2 的私有安装时，先结束自己使用该安装的旧服务。首次安装按后文准备好核心并先执行 `bash tools/qwen4_a2/build.sh all`。增量构建只刷新受支持的 Python 文件并重编译 B4 step 和 8 个 MoE 扩展，不重编译整套 vllm-ascend。三个 TP 共用这些库。

```bash
git switch qwen4-a2-tp4
git pull --ff-only origin qwen4-a2-tp4
bash tools/qwen4_a2/build.sh b4-v3
```

### 每档独立验证

在当前进程只暴露已分配的设备。示例使用 0–3，改 TP 时同步调整设备列表，TP2 例如 0,1，TP8 例如 0,1,2,3,4,5,6,7。容器可挂载更多设备。每次只启动一个服务。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
tp=4
model=/home/Qwen4-35B-A3B
runner=tools/qwen4_a2/run.sh
bash "$runner" check --b4-v3 --tp "$tp" --kernel gmm_nz --kernel textgr --kernel hc_vector
bash "$runner" full --b4-v3 --tp "$tp" --model "$model" --verify-step
```

1. 检查每个 rank 的 `B4_STEP_OK` 和单卡 `B4_MOE_OK` 的 4、8、12、16、20、24、28、32 行。后者以相同输入和权重核对常规逐层投影、排序、原生 GMM 与合并的 BF16 结果。
2. 在验证服务上发若干温度 0、关闭思考、自然 EOS、无需 logprobs 的请求，包含单并发和多并发。应有各 rank 的 `B4_DRAFT_CAPTURE`（QSA=84）、`B4_STEP_READY`、`B4_INPUT_HIT` 和 `B4_PICK_HIT`。若只看见 `B4_PICK_FALLBACK`，采样快路径尚未命中。
3. 检查 `B4_MOE_CAPTURE` 的 `layers_by_rows`，理想值是上述各行数均有 40 层。它表示捕获，不能证明每个请求都命中。空字典或 `B4_MOE_FALLBACK` 表示该路径没有启用。验证模式会在命中图里额外跑原 MoE，逐层按位核对归约前两路输出，沿用原结果，每步同步检查。如果失败请保留报错和各 rank 日志，用 `--no-b4-moe` 同时重跑检查和服务以隔离问题。验证不覆盖所有 QSA 结果或业务质量。

### 正式计时

先结束自己的验证服务。测速去掉 `--verify-step`，避免重复计算和同步。仅在隔离测试服务上用 `--benchmark` 开放缓存重置。

```bash
bash "$runner" full --b4-v3 --tp "$tp" --model "$model" --benchmark
```

另一终端运行下列命令，修改 TP 标记与服务匹配。保留内部同一份扁平化输入、原生模板、关闭思考、自然 EOS、100–500 上限轮换和逐档缓存重置。`--qr-v3` 使用 C32 预热后按 C1/4/5/8/32 正反序各一轮，C5 每轮 50 请求。省略它可复现包含 C16 的旧版矩阵。不同矩阵的 ALL 不可直接比较。

```bash
tp=4
python3 tools/qwen4_a2/replay.py /data/flat.json "/tmp/qr-b4-v3-tp$tp-$(date +%s)" --qr-v3
```

优先看各档 E2E 和 P95，同时保留 TTFT、TPOT、生成长度、PC、MTP、有效自停比例和截断数。TP4/8 的对照用下方 V2 同档、相同回放参数。TP2 必须保留 `--b4-v3` 才选择 A2，去掉它会选择 910C。三档都可追加 `--no-b4-moe` 对照其余 V3 改动。

### 移植范围

- 异步 MRV2、单批待验证、按未缓存行数调节低负载准入、896 块与 1792 保留间隔、单请求冷启动切分、1616 与 2432 的选择性 Mix 图、两步各 21 档草稿 QSA、跨 rank MTP3 采样。
- 小批纯 Decode 目标图使用本地路由、共享投影拆分和尾部合并。TP2 的 256 宽分片使用专用 AscendC W13/W2 和 4 行特化。TP4/8 分别为 128/64 宽，使用普通专家计数和 CANN GMM。TP 归约仍由现有 runner 执行。其他形状保留原路径。
- 未移植 910C 特有的整图状态提交、GDN 分页和部分 HC 融合，不将 910C 成绩外推到 B4。旧版 V2、A3 TP2 命令保留。

## B4 V2 TP4 / TP8 增量验证版

已有上一版 A2 `full` 时，先停掉自己使用该目录的旧测试，在配套 vLLM 65ada0c40、CANN 9.3.0.P253 A2 开发镜像里执行。全新安装先按下文运行 `build.sh all`。已分配设备必须独占，运行时可见设备数与所选 TP 一致。两种 TP 共用一次增量编译，保留旧插件和旧内核。

```bash
git switch qwen4-a2-tp4
git pull --ff-only origin qwen4-a2-tp4
bash tools/qwen4_a2/build.sh b4-v2
tp=4
model=/home/Qwen4-35B-A3B
bash tools/qwen4_a2/run.sh check --tp "$tp" --b4-v2 --kernel hc_vector --kernel gmm_nz --kernel textgr
bash tools/qwen4_a2/run.sh full --tp "$tp" --model "$model" --b4-v2 --verify-step
```

1. `check` 会在各 rank 核对 BF16 AllReduce、7 种输入与补齐布局和 4 组真实跨卡采样。覆盖 BF16、FP32、分片尾块、并列最大值和 MTP3 接受长度。各 rank 都应有 `B4_STEP_OK`。检查异常时保留报错，停止验收。
2. 在验证服务上发一小批温度 0、关闭思考、无需 logprobs 的正常请求。确认各 rank 打印 `B4_DRAFT_CAPTURE` 且 QSA=48、`B4_STEP_READY`、`B4_INPUT_HIT` 和 `B4_PICK_HIT`，最后两条要有 `verify=True`。前两条只证明安装或捕获。验证模式对命中的纯 Decode 步逐次比较输入、位置、长度、映射及采样结果，用原采样输出继续推理。它会同步和重复计算，仅用于排错。草稿图 QSA 和整网质量需要另做业务对照。
3. 结束自己的验证服务后，以相同 TP、数据、客户端与独立的输出目录分两次启动下面的命令。每次只启动一个，先测原版，停止该实例后再测候选。`--benchmark` 开启本机测试用缓存重置，正常使用可省去。TP8 将 `tp` 设为 8，切换到分配好的 8 张卡后重新跑检查。

```bash
# 原 full
bash tools/qwen4_a2/run.sh full --tp "$tp" --model "$model" --benchmark
# 停止上一个服务后再启动候选
bash tools/qwen4_a2/run.sh full --tp "$tp" --model "$model" --benchmark --b4-v2
```

候选使用 MRV2 两个物理槽、单个未完成目标批次、三档 Prefill 图及 21 档 Decode 图。队列适配只针对指定版本的 EngineCore，核对实现摘要，保持原队列对象。待上游可以独立配置物理槽和提交上限后移除该限制。模型图预热期间在 MTP 后两步捕获 AscendC QSA，目标模型继续用已有 wide QSA 和打包扩展。主模型每请求四行的纯 Decode 使用 AscendC 准备输入。标准未填充词表按 62,080 或 31,040 列切分，各卡分块取最大值，只汇总分片候选后验证连续草稿前缀。要求有限 logits、单副本、无 LoRA、原始 248320 词表。非贪心、结构化、惩罚处理、logprobs 等不适合的采样保留原路径。Prefill、混批和非常规验证长度保留原输入与采样路径。

此版不迁移 TP2 专属的 W2 布局、图内词表尾部、融合状态提交、GDN 分页与混批归一化，也没有 B4 实测吞吐承诺。若设备、核心版本或检查不兼容，去掉 `--b4-v2` 与 `--verify-step` 即可回到原 full。请同时比较生成 token/s、合格请求/s、输出长度、PC、MTP 和时延。

已有 B4 V2 的 TP4 或 TP8 编译环境，可直接运行 [Query Rewrite 排队消融](queue_study/README.md)，拆分主动等待、首次调度和接纳开销。

## 已有 B4 TP4 或 TP8 环境

在已配对 vLLM 核心和 A2 插件的目录里更新。先结束自己占用该目录和设备的旧测试，在相同开发镜像内加载 CANN 9.3.0.P253。每个实例只使用已分配的空闲设备。用 `ASCEND_RT_VISIBLE_DEVICES` 在容器内选择对应的 4 或 8 个运行时设备。

```bash
git switch qwen4-a2-tp4
git pull --ff-only origin qwen4-a2-tp4
bash tools/qwen4_a2/build.sh full
model=/home/Qwen4-35B-A3B
tp=4
bash tools/qwen4_a2/run.sh check --tp "$tp" --kernel hc_vector --kernel gmm_nz --kernel textgr
bash tools/qwen4_a2/run.sh full --tp "$tp" --model "$model"
```

TP8 将 `tp=4` 改成 `tp=8`。已有插件时 `build.sh full` 会刷新已知版本的 Python 源文件，重新编译 TextGR、QSA 元数据和 QSA 打包三个扩展。它复用原来的 vLLM、vllm-ascend wheel 和 ACLNN。全新部署使用 `build.sh all`。源文件有未知本地修改时，refresh 拒绝覆盖。构建脚本打印共享库哈希，保留旧扩展目录。请勿在服务运行时切换扩展。

| full 默认启用 | 适用条件与观察方法 |
| --- | --- |
| BF16、同步调度、MTP3、前缀缓存 | MNBT 16384，最大长度 17408，最多 64 个序列。服务只监听本机，`--benchmark` 仅用于隔离测量的缓存重置 |
| 896 块和 14/6 调度 | `prompt_window.PromptWindow` 继承 RewriteScheduler，保留共享边界保护和私有尾段优化。长冷输入按未缓存量选择入场窗口 24、16、12 |
| HC 向量合并、TextGR | HC 最多 16384 行。检查 `TextGR ready`、混合块数和 M64 上限 1536。Dnkv、M64、Pgv 及小图 NZ 分支按布局与形状分发 |
| GMM 预打包 | W13 转置 NZ，检查 `GMM_PACK_OK`。B4 TP4/8 保持原 W2。A3 TP2 另做 W2 转置 NZ 和按位回读，检查 `GMM_DOWN_OK` |
| QSA | 共享投影、紧凑索引、宽批 AscendC 元数据与大行数 LI-v2 打包写入。检查各 rank 的 `wide=True` 和 `QSA Prefill pack hit`，安装日志只证明完成注册 |
| 图捕获 | Prefill 12 档至 896 行，Decode 38 档至 64 个请求。使用配套 vLLM 65ada0c40 的分阶段图配置 |
| A3 TP2 的 Hybrid2 | 未捕获且至少 4096 行的主干切分 HC，短批、回放和 MTP 保持整行。检查 `Q4_HYBRID`。只对校验通过的 TP2 MoE 层切换归约 |

在 B4 上可加 `--stock-graph` 保留框架默认图档，`--no-qsa-pack` 仅回退 LI-v2 打包，`--qsa-decode` 将宽批元数据切到固定宽度版本。`full --legacy-full` 恢复旧的启动参数，仍使用当前安装的算子库，不能替代旧版二进制基线。要单独测原生性能，使用 `native --wide` 保持上下文和并发档一致。原有 `pc`、`scheduled`、分层采集脚本的开关保持独立。异步调度在前一轮的端到端对照中回退，full 保留同步路径。

## 910C 双 die TP2

仅适用于已配对的 910C 910_9362 镜像，vLLM 65ada0c40 和原生 A3 插件 cd01a021e。请在已分配两个 die 的独立环境执行。Q4_A3_SITE 指向含原生 vllm_ascend 的目录。脚本核对关键文件哈希，将插件复制到 build/q4a3 下，再加载本分支的 Python 实现并构建扩展。它不会改写原生目录。A3 的扩展与 A2 分开存储。

```bash
export Q4_A3_SITE=/vllm-workspace/vllm-ascend
bash tools/qwen4_a2/build.sh a3-full
bash tools/qwen4_a2/run.sh full --tp 2 --model /home/Qwen4-35B-A3B
```

TP2 只提供完整档位。以上实现的算子精度和整网测试有不同范围。910C 测量不能替代 B4 TP4 或 TP8 上的本机验证。

## B4 的设备与环境核对

`check`、`native`、`pc`、`scheduled` 和 `full` 都接受 `--tp 4` 或 `--tp 8`。只让所选的独占设备对进程可见。在八卡容器测试 TP4 可先指定四张已分配设备的 `ASCEND_RT_VISIBLE_DEVICES`，切回 TP8 时恢复八卡可见。HCCL 的 BF16 求和值应为 TP4 的 10 或 TP8 的 36。单算子检查在设备 0 执行，QSA 仍需整网验证。TP8 首次验证请检查八个 rank、`PC geometry verified`、`GMM_PACK_OK TP8` 和 `TextGR ready`。若整网失败，按下文分组复测并在每条命令中保留 `--tp 8`。每组回放指定不同的输出目录。

## 已编译插件但 check 在 mrope_vit_setup 处失败

从 56070bf 升级时，仓库源码和已解包的插件目录是两个副本。停止当前测试服务，在仓库根目录执行下面的命令，保留已编译的 A2 二进制。更新前应确认本地没有对目标文件做过其他定制。

```bash
git pull --ff-only
install -m 644 vllm_ascend/ops/__init__.py build/q4a2/site/vllm_ascend/ops/__init__.py
bash tools/qwen4_a2/run.sh doctor
```

仅缺 ViT 模块时跳过该可选注册，其他 Triton 路径仍可导入。原版 vLLM 0.30.0 还缺少插件使用的 KV 规划、PLE 和调度器接口。`doctor` 不初始化 NPU，会列出关键接口和已安装依赖，无法替代实际模型加载。优先使用按仓库 Dockerfile 构建的配套 A2 Qwen4 环境。

若仅 vLLM 核心不匹配，可在现有试验容器中隔离安装。离线包是上游 vllm-project/vllm 提交 `65ada0c40e18d1100deee9c3deb351326a309e82` 的 git archive，脚本校验所附归档的 SHA-256。仅使用已安装依赖和构建工具，包括 setuptools、setuptools-scm、setuptools-rust、wheel、torch 与 packaging。保留 A2 版 torch_npu 和 CANN。普通 GitHub 下载包的压缩格式与此归档不同。

```bash
bash tools/qwen4_a2/pair_core.sh /tmp/vllm-65ada0c40.tar.gz
bash tools/qwen4_a2/run.sh doctor
bash tools/qwen4_a2/run.sh check --kernel hc_vector --kernel gmm_nz --kernel textgr
```

脚本通过 `VLLM_TARGET_DEVICE=empty` 安装 vLLM 核心到独立目录，不重编 vllm-ascend。它不会自动升级依赖。检查 `Loaded vLLM path` 是否位于 `build/q4a2/engine.*/site`，核对 `Review dependency`，有差异时优先换配套镜像。只有本目录的 run.sh 选择私有核心。回退可在停止本轮服务后用 `unlink build/q4a2/core` 移除该软链接。单独更新核心的 Linux 构建及四卡推理尚待板端验证。

## 1. 准备和构建

使用独占 910B4 的 A2 开发容器，运行时可见卡数与并行度一致。保留原 Qwen4 专用镜像对应的 vLLM `65ada0c40`、Transformers 5.19.0、torch 2.10.0、torch_npu 2.10.0.post7、Triton 3.6.0 和配套的 cann_ops_transformer。加载对应 A2 的 CANN 9.3.0.P253 开发环境，检查 `ASCEND_HOME_PATH`、`bisheng`、CMake、g++、Python 开发头以及驱动。调度器依赖该版 vLLM 的私有接口。

在全新检出目录执行，使用绝对路径指定可信模型目录。内网需提前同步 Catlass 子模块 `41bf90da655bba3c66d0acd7e00abe33960ecfd6` 至 `csrc/third_party/catlass`，并准备仓库 CMake 依赖缓存。脚本在缺少子模块时会尝试通过 Git 拉取。

```bash
git clone -b qwen4-a2-tp4 --single-branch https://github.com/GoodThaumiel/vllm-ascend.git q4-a2
cd q4-a2
model=/home/Qwen4-35B-A3B
bash tools/qwen4_a2/build.sh plugin
bash tools/qwen4_a2/run.sh check
```

`plugin` 以 `SOC_VERSION=ascend910b4` 编译 vLLM Ascend 和 ACLNN。wheel 解包到 `build/q4a2/site`，启动脚本将其置于 Python 搜索路径首位，不覆盖原镜像的 Python 包。构建和运行保持在同一检出目录，勿复用 A3 生成的 CMake 目录、算子目录或编译缓存。检查输出中的插件路径、设备编号和每个 rank 的 `HCCL rank ... BF16 OK`。服务使用本机环回地址，HCCL 沿用容器网络配置。

## 2. 分组验证

每次只运行一条启动命令，在第二个终端做回放。停止当前测试服务并确认各 rank 退出，再启动下一组。每次使用独立编译缓存。基线保留 A2 原生特性与默认块大小，请从日志记录实际值。不同 TP 档位的默认值可能不同。

```bash
bash tools/qwen4_a2/run.sh native    --model "$model" --benchmark
bash tools/qwen4_a2/run.sh pc        --model "$model" --benchmark
bash tools/qwen4_a2/run.sh scheduled --model "$model" --benchmark
```

| 模式 | 比较目的 | 观察点 |
| --- | --- | --- |
| native | A2 原生 | 模型加载、KV 容量、MTP3 和正常结束 |
| pc | 单独指定 896 完整块 | 公共前缀典型命中 1792，记录实际命中分布 |
| scheduled | 896 加 14/6 调度及私有检查点省略 | 首次调度出现 `PC geometry verified`，三个块尺寸均为 896、四组递归状态 |
| full | 全套优化与长输入配置 | 核对各项实际命中，按需做单项回退 |

当所选并行度的块尺寸、状态组数或整页分配不满足条件时，调度器会拒绝运行。不要删除保护断言。可先回到 `pc`，若 896 本身不适配则回到 `native`。Mamba 页填充会影响 KV 容量，检查抢占和并发上限。更改 MNBT、精度或 MTP 档位需要重新验证调度器。

## 3. 可选算子

停止测试服务后再执行单算子检查。仅在 A2 本机构建。TextGR 校验安装目录的原始头文件指纹，修改隔离副本后编译 `dav-2201` 内核和匹配当前 PyTorch ABI 的桥接库。若头文件缺失或不匹配，请保留前三组，排查开发包。重新构建插件后应重新构建 TextGR。`build.sh all` 可同时构建插件与全部扩展。

```bash
bash tools/qwen4_a2/build.sh full
bash tools/qwen4_a2/run.sh check --kernel hc_vector --kernel gmm_nz --kernel textgr
bash tools/qwen4_a2/run.sh full --model "$model" --benchmark
```

使用 `scheduled --kernel gmm_nz` 可单独打开一个优化，可以重复传入不同的 `--kernel`。scheduled 的四个选项默认关闭，full 默认开启。

- `gmm_nz` 仅转置预打包连续 BF16 ND 的 W13。TP4 的 W13 和 W2 分片分别为 `[256,2048,256]` 和 `[256,128,2048]`，TP8 分别为 `[256,2048,128]` 和 `[256,64,2048]`。完整回读相等才替换。检查 `GMM_PACK_OK`，形状或格式不匹配时打印 `GMM keeps native layout`。
- `hc_vector` 适用于 1 至 16384 行的连续 BF16 四通道最终合并。探针与 FP32 参考计算转 BF16 后对比。
- `textgr` 记录 `TextGR ready` 和实际分核。1 至 128 行走 Dnkv，20 个混合块时 129 至 1536 行走 M64，更长的合格输入走 Pgv，保留原有小图 NZ 路径。其他形状和不匹配的存储格式可走 CANN。探针对混合输出与注入权重进行逐位检查，覆盖跨界及尾块。
- `qsa` 仅通过整网验证。此选项试启用原 A3/A5 的共享投影、紧凑索引和缓存写入。若出错或质量波动，先用 `scheduled --kernel hc_vector --kernel gmm_nz --kernel textgr` 隔离。

## 4. Query Rewrite 回放

仅针对本次独立服务使用 `--benchmark`。它开放开发模式缓存重置，回放会在每档清空缓存。普通推理去掉该参数。服务和回放均可用 `--port` 修改默认端口 18791。

```bash
python3 tools/qwen4_a2/replay.py /data/flat.json /tmp/qr-native
```

每次指定全新的结果目录。输入为至少 320 条的 JSON 数组，每条是一组按原顺序排列的 chat messages。保留系统消息，历史与当前输入已合并为一条 user 消息。使用与上次相同的内部 flat.json，脚本记录文件 SHA-256，不上传或改写原文。服务端套用原生模板、关思考、温度 0、自然 EOS，输出上限按 100、200、300、400、500 循环。

排除 C32 热机后，按 1、4、8、16、32 及反序回放，每档 10 倍并发条，共 1220 条。每组保留 `summary.csv` 与脱敏 `measurements.jsonl`。前缀命中率与 MTP 接受率均按 token 汇总。E2E 按请求汇总，包含不合格与触顶输出。比较同一份输入、同档配置的完整结果，复启重复测试。检查各档输出长度、自然停止且字段合格的比例、空输出、截断、抢占，并对不一致摘要做内网语义复核。排队、prefill 和 decode 是请求生命周期统计，包含 mix 的影响。

910C TP2 参考结果为 PC 60.34% → 81.54%，平均 E2E 1832.33 → 1221.63 ms，格式合格且自停 96.72% → 95.41%。该组数字仅用于对照，不能当作 A2 的验收数据。

## 5. 回退和本地测试

停止独立试验进程，改用 `native` 关闭所有试验选项。退出本目录的启动脚本后原镜像 Python 包仍可用。不要将 `build/q4a2` 加入全局环境。

```bash
python3 -B -m unittest discover -s tools/qwen4_a2
python3 tools/qwen4_a2/launch.py full --model /home/Qwen4-35B-A3B --dry-run
```

## 6. 少量层模拟 TP4 和 TP8 全矩阵

在已通过 TP4 full 的 910B4 环境中使用。保留配套的 vLLM 65ada0c40、A2 插件和模型。先退出本次测试占用设备上的旧测试进程，确认 8 张卡均已独占分配。以下示例使用容器内编号 0 到 7。TP4 只使用列表前 4 张，进程退出后 TP8 使用全部 8 张。不会自动停服务、申请其他卡或联网获取权重。

```bash
git pull --ff-only
bash tools/qwen4_a2/run.sh refresh
model=/home/Qwen4-35B-A3B
out=/data/q4-layers-$(date +%Y%m%d-%H%M%S)
bash tools/qwen4_a2/run.sh layers --model "$model" --out "$out" --devices 0,1,2,3,4,5,6,7
```

已有配套环境无需执行 `build.sh`。每个深度仍需加载完整权重、分配缓存、编译运行图和预热。因此内存需求与原模型相近。首次运行先确保输出目录所在磁盘有足够空间保存各 rank 的原始采样。每次使用新目录。运行完成后优先查看 `$out/comparison.csv`，分享 `$out/summary.zip` 即可。压缩包只包含计划、版本、步骤计数、形状和性能数据，完整权重、原始轨迹、输入和输出 token 不在包中。原始结果保留在测试机。

|参数|用途|
|---|---|
|`--dry-run`|检查本地模型配置和两组设备选择，打印计划，不启动推理|
|`--tp 4` 或 `--tp 8`|仅跑指定 TP，设备列表长度需对应。也可用已有的 ASCEND_RT_VISIBLE_DEVICES|
|`--preset reference`|默认，MNBT 8192，vLLM 原生调度，保留四项优化核开关，与 910C 固定回放设置靠齐|
|`--preset full`|分层侧写的历史配置，与 run.sh full 独立，MNBT 16384、block 896、RewriteScheduler，保留四项优化核开关。此时只作 TP4 与 TP8 对照|
|`--trace all`|默认，每个场景每个深度在独立轮次采集所有 rank 的算子与通信|
|`--trace focus`|全量计时，仅对 4096 输入的 C8、C32 采集算子轨迹，减少磁盘与解析开销|
|`--trace none`|只计时，无通信拆分|
|`--exact`|执行完整 40 层，无缩层或线性外推。可以配合 `--lengths 4096 --batches 8` 验证估算偏差|
|`--report-only`|使用原 `--out` 目录重做轨迹解析与汇总，无需再次推理。仍需原驱动与 CANN 环境|

### 计时口径

- 输入 2048、4096、8192 token，C1、4、8、16、32，BF16、MTP3、同步调度。每档使用固定种子的合成 token ID，原生分词模板和业务文本不参与。每轮重置前缀缓存。默认三轮交替顺序，可用 `--repeats` 修改。先预热，再分开计时和采集轨迹。
- 真实模型执行从 embedding 到采样、MTP，保留所有层的注册、权重和 KV 布局。只有临时私有 Python 副本中的主模型循环执行深度变化，不改安装目录。4 层和 12 层都保留第 2 层的 PLE，每四层包含三个线性注意力和一个全注意力。外推用 `T40 = T4 + 4.5 × (T12 − T4)`。它只放大重复层的边际成本。若深度增加而测量反向，则相应估算留空，保留两次实测。特别是 HCCL 等待受 rank 到达时间和计算重叠影响，优先看实测以及 `--exact` 校验。
- 请求上限按 100 到 500 循环，温度 0，保留 EOS。全部请求进入生成后默认观察 6 个步进，随后终止本波未完成请求。可用 `--steps` 调整。不测自然生成完毕的 E2E、MTP 接受率或输出质量。缩层会改变生成、路由和 KV 内容，不能用来验证模型精度。
- 从 V2 调度数据识别纯 Prefill、Mix 和满批 Decode。Mix 要求同一步既有 prefill 也有 decode。若自然进流未出现 Mix，额外先让一路进入解码再加入余下请求，仅计该波的 Mix。C1 的 Mix 标为不适用。满批 Decode 要求所有 C 路各调度 4 个位置，验证 3C 个草稿 token。缩批、验证不足和缺测不补零。大档若因 KV 不足、抢占或提前停止未形成满批，请检查每档样本数。
- `forward_ms` 为 V2 execute_model 的设备流事件区间。`worker_ms` 从 execute_model 入口至 sample_tokens 返回，包含采样和草稿。每步取各 rank 最大值，独立于 profiler。通信由每个 rank 的 kernel_details.csv 与 communication.json 按调用对应，再对各 rank 取均值。HCCL 的同步时间包含在等待内。聚合时舍弃没有下一步边界的末步和首个满批 Decode 切换步。记录前两次 AllReduce、所有 AllReduce 和 AllGather 的等待与实际传输。事件区间和 HCCL 时间有重叠。
- `stages.csv` 提供每种深度的结果和 `target_*` 列，`kind` 区分实测与估算。对齐每步实际行数、填充行数、验证总数和分请求调度长度，按较深模型的形状分布加权。TP4 与 TP8 只在形状权重一致且状态正常时计算百分比，正值表示 TP8 更慢。检查 `status`、`trace_status` 和 `trace_errors.txt`，保留原始数据以便排查版本不同、轨迹不齐等问题。
- `ref_*` 来自 910C 单卡双 die TP2、40 层、4096 冷输入 C8、MNBT 8192 的固定回放。五轮设备计时的 Worker 均值分别为 Prefill 345.250、Mix 344.215、满批 Decode 41.904 ms。单独采样的 2、5、18 个步骤给出对应的通信分解。只在 `reference` 下且该阶段形状符合记录时列出差异。910B4 用合成输入，未锁定与参考相同的路由、KV 和输出。差值同时包含 TP、硬件、输入内容和测量边界的影响，不能单独归因于卡间链路。

### 纯文本回传与 910C TP2 同脚本对照

新版本的 `run.sh layers` 会在输出根目录生成精简 JSON。已有 b468960 版的测试结果也能离线转换。只需 Python 3 标准库，不用 NPU、压缩包、原始轨迹或重新推理。参数为包含 tp4 或 tp8 子目录的结果根目录。

```bash
python3 tools/qwen4_a2/export_layers.py "$out"
cat "$out/key.json"
```

|优先级|文件|用途|
|---|---|---|
|首选|key.json|同时包含 TP4、TP8 两套测试参数、阶段状态、形状摘要、实测与估算。已发此文件就不用再发下面的子集|
|文本受限|key_4k.json|仅 4096 输入的 C8、C32，适合先看三阶段及通信时间|
|可分两次|key_tp4.json、key_tp8.json|按 TP 拆分的所有场景|
|进一步定位|decode_ranks.json|各 rank 的满批 Decode 等待、传输、同步、前两次 AllReduce 等待及调用数。仅在成功解析采样时生成|
|采集异常|tp4/summary/trace_errors.txt、tp8/summary/trace_errors.txt|定位哪些场景没有成功解析|

如果只能读取原文件，分别取每个 TP 的 `summary/plan.json` 与 `summary/stages.csv`。需要进一步定位时补充 `summary/communication.csv` 中目标输入长度和并发的 Decode 行。精简 JSON 不包含模型路径、输入、输出文本或完整轨迹。每一组的 columns 和 rows 按相同列顺序对应。时间单位为毫秒每步。空值表示缺测、无法对齐或无可靠外推。

拿到同一矩阵的 910C TP2 key.json 后，可以在装有 Python 3.10+ 的机器上比较。示例中的两个 JSON 分别来自 TP2 测试与 TP4/8 测试。

```bash
python3 tools/qwen4_a2/compare_layers.py /data/tp2-key.json "$out/key.json" --out "$out/vs_tp2.csv"
```

对比按各阶段实际形状及权重的摘要匹配。模型配置摘要、层数、预设、步数或重复次数不同会单列原因。正百分比表示相对 TP2 时延增加。以 d4 和 d12 实测列为主，target 为外推。这个比较独立于 stages.csv 中历史 40 层的 ref 列。未固定跨机器的实际生成和路由，TP 与硬件差异仍然同时存在。

910C 端使用带有 TP2 优化核的配套镜像，先在隔离环境核对仅两枚 die 可见，选择与 A2 同一版本的 vLLM 核心、配套 910C 插件和相同模型，再直接运行 `python3 tools/qwen4_a2/layer_profile.py --tp 2 --model "$model" --out "$out/tp2"`，最后以 `export_layers.py "$out"` 转换。此参考入口不使用 A2 专属内核开关，支持 reference 预设。部署侧仍使用原有 A2 的 `run.sh layers`。

如遇请求提前结束使某档无法形成满批，保留原矩阵，另选新目录补测。以下命令与 910C 单独补测的输入种子相同，仅覆盖 8192、C32。旧脚本默认种子为 20261225，补测种子为 42。新旧种子不能跨组混比。保持原始 EOS 行为，生成内容仍可能提前结束。

```bash
bash tools/qwen4_a2/run.sh layers --model "$model" --out "${out}-8k32" \
  --devices 0,1,2,3,4,5,6,7 --lengths 8192 --batches 32 --input-seed 42
```

### 已有轨迹的 Decode 离线分析

在仓库根目录运行。只用 Python 3.10+ 标准库和 CPU，不调用 NPU、不改原始记录、不需要重新编译。传入原始 layers 输出根目录，下面应有 tp4 或 tp8。需要已经解析完成的 ASCEND_PROFILER_OUTPUT，只有 summary.zip 或 key.json 时无法恢复事件边界。

```bash
python3 tools/qwen4_a2/decode_timeline.py "$out"
```

默认读取 4096 token、C8 和 C32 的 4 层与 12 层数据。每个 TP 输出一个 `$out/decode_timeline/decode_tpN.json` 用于回传。较大的 detail_tpN.json 用于本地逐步复核。另选场景时使用 `--length 8192 --batches 8 16 --out "$out/decode_8k"`。输出目录须为新目录。只分析自己可信且已停止写入的轨迹。

可直接检查的原始文件如下，示例目录为 `$out/tp4/d12/profiles/l4096_c8_s0/`。

- `steps.json` 给出抓取轮的逐 rank 设备事件时长和调度形状。上两级的 `events.jsonl` 为独立计时轮。
- `*ascend_pt/ASCEND_PROFILER_OUTPUT/kernel_details.csv` 给出每个 kernel、stream 及起止时间。用有完整主干 GMM 的词表 GatherV2 区分主模型和草稿。按 Name 匹配 `communication.json` 内的 collective 可分别查看两个 AR 的 Wait、Synchronization 与 Transit。可用 `trace_view.json` 查看时间线。
- `ascend_pytorch_profiler*.db` 的 TASK 和 CANN_API 补充设备记录、拷贝、图执行与部分主机下发证据。若数据库缺失、计时边界不唯一或场景缺失，脚本保留可用结果，提示部分缺测并非零退出。请检查 db、matched 及 errors。无启动映射时不解释 pre_before_launch。
- 另可从 `$out/tp4/summary/communication.csv` 筛选 phase=decode、transition=False、stagger=0。first_two_ar_wait_ms 已包含在 wait_ms 中，interval_ms 为连续两次主模型 embedding 的间隔。

口径及限制如下。

- 排除首个满批切换步和没有下一步边界的最后一步。三个同流 EVENT RECORD 须同时匹配该步的 Forward 与 Worker，两个误差均不超过 2.5 微秒。存在相距超过 5 微秒的多解则拒绝。max_err_ns 单位为纳秒，其他时间为毫秒。先核对 pad、depth、steps、plan 和 matched。
- unprofiled 采用计时轮逐步最大 rank，沿用原表全量满批样本。max_fwd_rank 采用抓取轮每步 Forward 最大的 rank，按 pre_embed、embed_to_ar1、ar1_span、ar1_to_ar2、ar2_span、ar2_end_to_fwd 分段。mean 为所有 rank 步的均值。抓取轮会增加时延，不能把其中一段直接从计时轮扣除。
- pre_embed 以首次 GDN 准备、QSA 长度准备和主模型词表 GatherV2 为界。pre_gap 为计算、通信及可见异步拷贝时间并集没有覆盖的部分。gaps 按空隙后的算子归类，不能解读成该算子的执行时间。pre_gap_mapped 是能关联到下个启动 API 的空隙，pre_before_launch 是其中早于该 API 开始的部分，不能等同于 Python 时间。models 是 Forward 内 MODEL_EXECUTE 计数。
- ranks 按 rank 编号排列，字段见 rank_columns。offset 为同一步同一标记相对最早 rank 的延后时间。skew 的 spread 为逐步极差的平均值。late 列出每步两次 AR 最晚进入的 rank。arrival_wait_mae 是 Wait 与距最晚到达时间之差的绝对值均值。用结束时间离散度检查对时和重叠，跨卡时间戳未独立校准。等得久可能因为到得早。
- layers 用每层首个 TextGR 至下层首个 TextGR 切分，并校验每段两次 GMM，末层止于最终 TextGR。fwd_to_logits_ag_end 止于主干末次 GMM 后首个 AllGather 结束，ag_end_to_draft 包含采样相关工作。draft1、draft2 用连续草稿 embedding 切分，draft3_tail 含收尾。上述区间是时间线近似，不能视为纯算子自耗时。

### Decode 的 CPU 与 Runtime 离线分析

复用上一轮完整 layers 输出，CPU 上使用 Python 3.10+ 标准库。无需编译、启动服务或访问 NPU。输入必须是可信、已经完成解析且不再写入的结果目录，包含 plan.json、events.jsonl、steps.json、kernel_details.csv、communication.json 和各 rank 的 ascend_pytorch_profiler*.db。仅有 summary 或 decode_tp4.json 时无法还原 CPU 操作。

```bash
# 默认 TP4，12 层，4096 token，C8，取 rank 1 和 3
python3 tools/qwen4_a2/decode_host.py "$out"
cat "$out/host_tp4_d12_l4096_c8/host_tp4.json"

# 910C 参考侧取同场景的 rank 0、1
python3 tools/qwen4_a2/decode_host.py "$ref" --tp 2
```

只需传回 host_tp4.json。detail_tp4.json 留在本地，含逐步完整计数。目录已存在时请用 `--out` 指定新目录。可选 `--ranks 1 3 --depth 12 --length 4096 --batch 8`。若有缺失或歧义，脚本非零退出，请保留报错与部分 JSON。工具以同机时间轴分析，跨 rank 偏移未做额外对时。

- 复用 decode_timeline.py 的稳态满批步及同流事件三元组。把 TASK 的 connectionId 连到 CANN_API，再用同线程覆盖该调用的 Dequeue 和 CONNECTION_IDS 关联生产线程的 Enqueue。图执行取 MODEL_EXECUTE 对应的 API。主线程表示发起入队的线程，下发线程表示处理 GDN 的出队线程。
- offsets 是 rank_order 首个 rank 减第二个 rank 的逐步时间差，正值表示前者更晚。lag 为设备标记减主机入队起点，submit 为 CANN 调用起点减入队起点，图执行直接以 API 起点为主机标记。设备入口至 GDN 时长等于 parts.input 加 lag.gdn 再减 lag.entry。不要把 CPU 工作和设备重叠部分重复相加。
- windows 使用 window_columns 的列顺序。cpu_input 从入口事件入队到首次 GDN 入队，cpu_meta 从 GDN 至 Embedding，cpu_embed 从 Embedding 至第一次 AR 入队，cpu_bridge 从第一次 AR 入队到图启动 API。cpu_mapping 是 cpu_input 中从首次 token 映射提交起的子区间。device_input 和 device_bridge 以设备的入口到 GDN、第一次 AR 结束到图执行为窗口，统计此时 CPU 上可见的活动，可能包括流水中的其他工作。
- 每个线程独立计算，裁剪跨界调用，重叠区间优先分配给最内层 Runtime API，再给入队或出队及 PyTorch 算子。unseen 为没有相应 CPU 记录的时间，不能据此区分 Python、调度抢占和其他未埋点执行。sync 是名称含 Synchronize 的 API 区间并集，不能当作所有等待。queue_avg 和 queue_max 按配对调用从入队结束到出队开始统计，重叠取零，按步取平均。
- hot 按窗口列出主要 CPU 操作、Runtime 调用和较大的 rank 差异。各行依 rank_order 交替为每步次数和独占毫秒。main_gaps 用前后操作标记无记录区间，次数列占位为 0。核查 queue_unmatched、errors 和 max_err_ns 后再配对。除 max_err_ns 外时间单位为毫秒。各线程耗时不可相加。对照 unprofiled_max_fwd 和 profiled_max_fwd 时，注意两者使用全 TP 最大 rank，且有不同的采集开销和窗口。

### MRV2 轻量计时

在已配对核心和 A2 插件的测试容器中，从仓库根目录执行。复用现有 Python 环境和编译产物。先将 `ASCEND_RT_VISIBLE_DEVICES` 设为分配的四张空闲设备，将 `model` 设为模型绝对路径。脚本会重新加载模型，不启动服务，不读旧 profiler 目录。

```bash
out=/tmp/q4-mrv2-tp4-$(date +%s)
bash tools/qwen4_a2/run.sh mrv2 --tp 4 --model "$model" --out "$out"
cat "$out/mrv2_tp4.json"
```

只需回传 `mrv2_tp4.json`。包含模块路径、版本、源码哈希、线程信息和设备编号，内网路径可脱敏。保留 `steps.jsonl` 供本地复核。910C 在隔离且已加载 TP2 插件的环境中运行 `python3 tools/qwen4_a2/layer_profile.py --mrv2 --tp 2 --model "$model" --out "$out"`。两个入口使用相同的计时实现。

- 固定 reference、主干前 12 层、BF16、MTP3、MNBT 8192、4096 合成输入、C8、种子 20261225。预热后默认三组交替顺序的对照和插桩，轮间重置前缀缓存。只统计 8 个请求各 4 个位置、24 个草稿验证位置、无填充的满批 Decode。保留 EOS，提前退出时满批步数可能减少。
- `control_ms` 和 `probe_ms` 为各轮每步取最大 rank 后的平均 Forward。两组均保留原有 NPU 事件，关闭完整 profiler。每个 `pairs` 元素按运行顺序给出两轮满批步数及步号和平均上下文长度是否一致。相同形状不保证路由或输出一致。
- `timings` 按 forward 和 sample 分开，每行依次给出总调用数、每步墙钟均值、中位数、当前线程 CPU 均值，后三项单位为微秒。先在步内求和，再跨步统计。上下层时间相互包含。原始调用依次为阶段、名称、相对主机入口偏移、墙钟、线程 CPU 时间，时间单位为纳秒。
- `can_skip` 为初始化后的判断，`skip` 和 `require` 统计实际分支。`length` 含 CPU 更新及原有等待，`producer` 含回读判断和命中时的异步提交，`record` 统计实际记录完成事件的次数，`wait` 计时原有事件同步。没有额外的逐步同步，无法据此测量纯 D2H 传输时长。
- `attention` 计时目标模型的 prepare_attn，`qsa` 汇总索引元数据构造，`qsa_work` 与 `qsa_plain` 按是否传入 k_work 缓冲区区分。时间包含主机下发，不能当作设备 kernel 时长。
- `placement` 和 `after` 是预热后和最后一次插桩后的快照。tid 为当前线程，threads 记录当前及可按名字识别的下发线程的名称、允许 CPU 列表和最近运行的 CPU。mems 是允许的内存节点，nodes 是 NUMA 节点与 CPU 的映射，masks 是各绑核范围的线程数。cgroup 尽可能读取配额和限流计数。缺失项代表不可读。脚本不修改亲和性，快照无法证明整个执行期间的实际驻留位置。

### QSA 固定宽度 Decode 的 AscendC 融合

可选实验。复用已构建的 A2 插件与 65ada0c40 核心，仅在本机用匹配的 CANN、PyTorch 和 torch-npu 编译两个小型动态库。无需重编 vLLM Ascend。通过 910C 双 die 上板测试后仍须独立验证 B4 的编译、整数输出和整网结果。先在仓库根目录设置模型绝对路径 `model`，选择已独占的四张空闲设备并设置 `ASCEND_RT_VISIBLE_DEVICES`。

```bash
bash tools/qwen4_a2/qsa_decode/build.sh
out=/tmp/q4-qsa-$(date +%s)
bash tools/qwen4_a2/run.sh qsa-micro --graph --out "$out-micro.json"
bash tools/qwen4_a2/run.sh qsa-compare --tp 4 --model "$model" --out "$out"
cat "$out/qsa_tp4.json"
```

- 第一步编译到 build/qsa_decode 的新目录并切换 current。不要在正在运行的测试中途切换版本。
- 单设备探针使用当前可见设备中的第一个。原版和融合版都按每次依次构造环形与压缩两组 metadata 计时。runs 的键 0 为 Torch，其余数字为计算块数，额外一个 AIV 块可并行清理 slot 尾部。每个样本依次为主机提交、设备流事件及含同步墙钟时间，单位 µs。直接调用的事件区间会包含主机供给间隙。可选的 graph_us 在图内展开 8 次、每轮回放 15 次，另校验改变设备端序列长度后输出随之更新。
- 模型对照默认使用 reference、40 层、4K 合成输入、TP4 BF16、MTP3，C8/1/4/16/32，各 4 组交替次序。可用 `--batches 8` 缩短测试。验证轮每个命中分别运行融合版和 Torch，精确比较位置、请求号、可见块、完整槽位和 k_work。性能轮关闭逐步校验，以每步最大 rank 事件时间为准，forward_worker_ms 的两列分别为主干 Forward 和含采样的 Worker。matched 是每对测量轮结束时各请求生成 token 序列摘要是否相同，不代表业务质量评测。保留 qsa_steps.jsonl 以追踪早停、上下文和每步偏差。

回传 `qsa_tp4.json` 和微基准 JSON 即可。请检查 verified 两类调用均非零，matched 是否逐轮一致。若提示 Missing QSA hits，请保留 qsa_steps.jsonl 和日志中的 qsa miss。TP2 环境从仓库根目录用 `python3 tools/qwen4_a2/layer_profile.py --qsa-decode --tp 2 --model "$model" --lengths 4096 --batches 8 1 4 16 32 --steps 8 --repeats 4 --out "$out"`。要求预先加载配套的 910C 核心和插件，仅运行时可见两个已分配的 die。

仅测旧固定宽度路径时，在 B4 服务命令中使用 `full --legacy-full --qsa-decode`。此开关选用派生自 NPUWorker 的 worker，在标准图预热后替换本进程 QSA 索引构造入口。在 legacy-full 中去掉该开关即回退，无需变动插件安装。只应在使用本目录配套版本的专用测试环境中使用。

固定路径针对 1–32 请求、每请求 4 个验证位置、压缩比 4 及对应环形缓存。兼容 int32 和 int64 原槽掩码，读取设备端实际序列长度和查询边界。预填充、混合批次、CPU 端存在零长度或非等宽请求、PCP、已有映射缓存和不支持的布局走原构造器。原位更新仅用于模型预分配的独立输出区。不要改变图回放所用的输入地址、复用未完成的输出或单独替换动态库。

### 长输入和 C64 的独立实验

`--wide` 把服务上下文调到 17408、并行序列上限调到 64，保留 MNBT 16384、BF16、MTP3 和自然 EOS。full 已默认开启，基线请显式加此参数。64 是客户端并发上限，16K 长输入可能需要排队，请检查 KV 容量和抢占次数。

`full --qsa-wide` 启用适用于 Prefill、Mix 和 Decode 的 AscendC 索引构造，支持最多 64 个请求、16384 个查询位置以及图填充。它与 `--qsa-decode` 互斥。需要按上节重新编译小型动态库。旧库可继续使用固定宽度模式。不满足入口条件时沿用原构造器。

在专用测试容器中自行选择空闲设备，先运行精度探针。将 `tp` 设为 4 或 8。下列服务只供隔离测试，业务服务不要打开 `--benchmark`。

```bash
bash tools/qwen4_a2/qsa_decode/build.sh
bash tools/qwen4_a2/run.sh qsa-wide-micro --graph --out /tmp/qsa-wide.json
bash tools/qwen4_a2/run.sh full --tp "$tp" --model "$model" --wide --qsa-wide --benchmark
```

在另一终端依次回放。每个结果目录必须是新路径。`gsm` 指向 [OpenAI GSM8K](https://github.com/openai/grade-school-math/tree/master/grade_school_math/data) 原版 train.jsonl 和 test.jsonl 所在目录，脚本会校验 SHA256。使用同一模型目录的分词器。

```bash
python3 tools/qwen4_a2/replay.py "$flat" "$out/qr" --wide
python3 tools/qwen4_a2/gsm_wide.py "$gsm" "$out/gsm" --model "$model"
```

Query Rewrite 从真实会话列表读取原始消息，先预热 C8、C64，再正反序各一轮，每档取 min(10C,320) 条。GSM8K 在同一组测试题前添加完整训练示例，目标长度为 1K、2K、4K、8K 和 16K，每档取 max(C,4) 条，最多生成 500 token。准确率按正常结束且最后一个数字正确统计。可用 `--reverse` 复测逆序。两组都清空每轮前缀缓存，关闭思考，记录输出长度、摘要与服务端计数。请结合实际输入、输出和正确率比较同一档延迟。独立设备探针无法替代 B4 整网验证。

### TextGatedResidual 中等批次和长输入 HC

若已安装本分支前一版私有插件，先停用自己的测试服务并在仓库根目录更新 Python 文件。refresh 只在识别到已知旧文件时更新，保留旧站点以便回退。原有动态库仍可用。启用 hc_vector 时，四通道、每通道 2048 的连续 BF16 向量路径上限从 8192 扩到 16384。

```bash
bash tools/qwen4_a2/run.sh refresh
bash tools/qwen4_a2/build.sh textgr-mid
bash tools/qwen4_a2/run.sh check --tp "$tp" --kernel textgr --kernel hc_vector
```

可选的 textgr-mid 构建仅更换 TextGR 扩展，保留 vLLM 和插件主库。选择 textgr 的服务会在初始化时记录 M64 是否存在。20 个混合块时，129–1536 行调用 M64，单次启动分为若干 256 行任务，每个 C0 块 64×64，L1 K 为 1024。其他形状沿用原分发规则。已有 768 行版桥接可用 refresh 更新 Python 并保留原来的上限。若需扩展到 1536 行，重新运行 textgr-mid 构建。没有 M64 的旧库不会启用该分支。运行 `bash tools/qwen4_a2/build.sh textgr` 可切回原分发。

以上变更在 910C 上以独立探针检查。B4 TP4 和 TP8 需要分别做 check 及真实流式回放。探针的逐位对照与业务格式合格率是不同指标。

### 长冷请求的入场窗口

使用同一套模型、缓存重置和客户端并发，分别测量以下两条命令。每轮退出服务后再启动下一轮。此项只改 Python，在已有匹配的 A2 插件、配套核心和 RewriteScheduler 上无需编译。沿用设备选择设置，TP8 时把两处 4 改为 8。

```bash
bash tools/qwen4_a2/run.sh scheduled --tp 4 --model "$MODEL" --wide --benchmark
bash tools/qwen4_a2/run.sh scheduled --tp 4 --model "$MODEL" --wide --benchmark --prompt-window
```

`--prompt-window` 可与 `--wide` 下的 scheduled 或 full 合用。对等待队首，用模板后长度减去可读前缀长度估算新计算量。低于 3072 行沿用原调度，其余按 3072、6144、12288 分界将新入场窗口设为 24、16、12。达到窗口后让在途请求降到四分之一再放行。客户端并发上限仍为 64，实际同时执行的序列数可能更少。此策略不读取请求内容或答案。适用于配套 vLLM 65ada0c40 的同步调度。

910C TP2 组合试验显示大并发长输入的平均 E2E 降低，同时 P95 和吞吐可能退化。单独开关的收益、910B4 TP4 和 TP8 表现须另测。full 默认启用，scheduled 需显式添加。不要将 910C 单端 256 宽的 down 投影布局推及 128 或 64 宽的 TP4、TP8。

### LI-v2 索引打包与主 KV 写入

在已配对核心和插件、启用 Qwen4 QSA 热路径的 A2 环境中，可单独构建此实验扩展。使用同一 CANN、torch 和 torch-npu 环境运行以下命令。单算子脚本只使用运行时逻辑设备 0，先确认对应设备已分配给本次试验。

```bash
bash tools/qwen4_a2/qsa_pack/build.sh
bash tools/qwen4_a2/run.sh qsa-pack-micro --out qsa-pack.json
```

在 24 个长度、两种布局和 INT32/INT64 两种槽类型下，逐一比较旧 Triton 算子、新算子与 CPU 判定。检查返回 JSON 中的 verified 等于 96。rows 列出同进程乱序交错回放的单次耗时，单位为微秒。aiv24、aiv40 和 aiv48 代表启动的逻辑分块数量。原版和新版用同一组合成数据。该测量不含网络和模型其他层。

full 默认包含该扩展。B4 可用 `full --legacy-full --qsa-pack` 单项试验。只在标准图预热后安装。每个 rank 的 `QSA Prefill pack installed` 表示已加载，`QSA Prefill pack hit` 表示首次执行，后者附带 M、槽类型和分块数。用足够长的无缓存输入检查实际命中。在 B4 上加 `--no-qsa-pack` 即可单独回退。

适用范围为 Qwen4 的 LI-v2，压缩比 4、top-k 2048、单头宽 256 的 BF16 主 KV 和 515 列紧凑输出。要求活动槽唯一，位置和长度由模型构造，最多 64 个请求。启用范围为单步 896–16384 行，使用 40 个逻辑分块。短批、未融合、源行重映射和不支持的张量布局保留原实现。Full Decode 不切换。910B4 的 TP4、TP8 均需独立测量，核对输出摘要、正确率和同档时延。
