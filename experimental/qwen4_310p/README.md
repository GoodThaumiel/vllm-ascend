# 310P3 上的 Qwen4-35B-A3B 文本试验版

**已量化的 neusemi/Qwen4-35B-A3B-w8a8 或 xinyanyy W8A8-Ascend 权重请直接使用[离线 ModelSlim TP2 服务清单](MODELSLIM.md)。跳过原版的 prepare_w8a8.py。**

neusemi 可选择[原生 MTP](MTP.md) 或 [RedHatAI DFlash2](DFLASH2.md) 生成 1–7 个草稿。两条路径均使用 ReplaySSM SD、整页前缀缓存和 `FULL_DECODE_ONLY`，可切换同步 eager 对照。

以下 AR 对照在原来的 0.30.0 容器中使用本分支。支持 MRv1 同步 eager 或 `FULL_DECODE_ONLY`、纯文本、原生自回归、单机 TP2，关闭异步调度、MTP、DFlash 和 ReplaySSM。保留分块 prefill。可选 [整页前缀缓存与 Mamba align](MODELSLIM.md#prefix-align)，默认对照命令仍关闭缓存。**真实 35B 权重、TP2 通信和生成质量需服务验收。** 110 上的结果与限制见 [实验记录](NOTES.md)。

## 容器内更新

基于 `b979f45` 的 [PLE 消融记录](LOOP_b979f45.md) 比较了融合批处理、CPU 查表预取和分段图。候选仅通过 `bench_model.py --ple` 运行，服务端沿用原有路径。

从 `3be80a6` 更新时，运行 `bash experimental/qwen4_310p/build.sh`，同时更新 Torch 绑定与内核库。自动选择长输入 HC 门控和 B8–64 单 token QSA 直接读页，服务配置不变。新旧算子签名不同，不能只更换其中一个库。详见[第五轮实测与适用范围](LOOP_3be80a6.md)。

从 `581266b` 更新时，重新运行 `bash experimental/qwen4_310p/build.sh`。只需要重建 Qwen4 扩展，保留现有公共库。HC 与 PLE 归一化、门控布局、QSA 掩码和索引按形状自动选择，服务参数不变。内核库和 Torch 绑定需成对更新。见[四层对照和适用范围](LOOP_581266b.md)。

从 `fda178e` 更新后，重新运行本目录的 `build.sh` 以启用 HC 上投影门控融合和 QSA 索引 RoPE。复用旧库会回退这两个算子。参见[第三轮的收益、回退及验证范围](LOOP_fda178e.md)。

从 `723544c` 更新时需重新构建 Qwen4 扩展。HC 增加临时投影行数，QSA 增加页表和有效长度参数，旧动态库缺少这两个接口。公共算子和服务启动参数保持不变。参见[差异算子第二轮实测](LOOP_723544c.md)。

在分支已更新的容器中执行。基础镜像须包含 vLLM 的 `vllm/models/qwen4_exp/amd`、310P 原生扩展，且使用当前源码的 editable 安装。测试环境为 CANN 9.2.1、torch 2.10.0、torch_npu 2.10.0.post7。不要同时加载旧的独立 RGDR 插件。

```bash
cd /vllm-workspace/vllm-ascend
export VLLM_USE_V2_MODEL_RUNNER=0
test -f /vllm-workspace/vllm/vllm/models/qwen4_exp/amd/model.py
# 已有同版本 mixed192-serve 库时可跳过这一行
bash scripts/build_310p_dflash_ops.sh /usr/local/Ascend/cann-9.2.1 1 mixed192-serve
bash experimental/qwen4_310p/build.sh
```

也可以直接构建含上述扩展的镜像，构建后无需在容器内重复编译。

```bash
docker build -f Dockerfile.310p-dflash \
  --build-arg BASE_IMAGE=quay.io/ascend/vllm-ascend:v0.30.0-310p \
  --build-arg PREFILL_OP_PROFILE=mixed192-serve --build-arg BUILD_QWEN4_310P=1 \
  -t qwen4-310p:0.30 .
```

## 权重与内存

使用原版 `qwen4_moe`，架构名为 `Qwen4MoeForConditionalGeneration`。PLE 表在主机上按词表切两份，每进程约 19.07 GiB，共约 38.15 GiB。给 OS、加载器、文件缓存和量化工作区留余量，检查容器的内存上限。按张量估计 FP16 主干约 33 GiB/卡，路由专家 W8A8 后约 18 GiB/卡。另需 KV、激活、通信和运行时。小显存先用 W8A8。

```bash
export SOURCE=/data/models/Qwen4-35B-A3B
export MODEL="$SOURCE"
export TOKENIZER="$SOURCE/tokenizer-compat"
QUANT=()
```

优先用与原权重配套且已核验的 HF tokenizer。上面的 tokenizer-compat 是本次参考机的独立目录，原版下载不一定提供。仅有自定义 tokenizer 时，核对其代码及词表后将 TOKENIZER 指向对应目录，按需加 `--trust-remote-code`。首轮用 completions 接口避免聊天模板差异。

使用 FP16 时直接跳到启动命令。测试 W8A8 时再执行以下命令。首次创建目录即可，重启只需设置 MODEL 和 QUANT。

```bash
export MODEL=/data/models/Qwen4-35B-A3B-expert-w8a8
python3 experimental/qwen4_310p/prepare_w8a8.py "$SOURCE" "$MODEL"
QUANT=(--quantization ascend)
```

新目录仅含元数据和指向原始文件的链接。原目录必须保持挂载。每次加载，在 CPU 对各路由专家做逐输出通道对称 INT8 量化，FP32 scale 在 TP 切分前计算，激活动态量化，沿用 310P Ascend W8A8_DYNAMIC 和符合条件的 TP2 prefill GMM。共享专家、注意力、HC、PLE 和输出头保留浮点。没有校准或离线精度承诺。此转换仅适用于原始浮点权重。

## 启动与验收

用下方配置启用 ACLGraph。去掉 `--compilation-config` 并加 `--enforce-eager` 即可回退。
沿用 Qwen3.6 的调度粒度，纯 decode 捕获完整目标模型 forward，prefill 和混批 eager。
本版只覆盖单步自回归，capture sizes 按每步 token 数设置，等于请求数。下方以最多 4 个请求起步。
改用 `--max-num-seqs 64` 时可用 `[1,2,4,8,16,32,48,64]`，这是待服务验证的配置建议。

PLE 仍保留 CPU 查表，图前写入固定输入，图内执行 TP 归约和 PLE 计算。QSA 用设备张量更新历史和选择集合。
ATB 限制注意力物理页的 token 数乘 head_dim 不超过 16384。256 维头使用 64-token 物理页，保留 runner 对逻辑块的拆分。
基础图模式与新算子的测量分开记录。图模式详见 [ACLGraph 验证记录](ACLGRAPH.md)。

```bash
vllm serve "$MODEL" "${QUANT[@]}" --tokenizer "$TOKENIZER" \
  --host 127.0.0.1 --port 18083 --served-model-name q4 \
  --tensor-parallel-size 2 --dtype float16 --language-model-only \
  --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}' \
  --no-async-scheduling --no-enable-prefix-caching \
  --max-model-len 4200 --max-num-seqs 4 --max-num-batched-tokens 1024 \
  --gpu-memory-utilization 0.90 2>&1 | tee /data/q4-310p-serve.log
```

```bash
curl -fsS http://127.0.0.1:18083/health
curl -fsS http://127.0.0.1:18083/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"q4","prompt":"中国的首都是","temperature":0,"max_tokens":32,"logprobs":5}'
```

1. 先看双 rank 加载、CPU RSS、每卡 HBM、KV 定容与首段输出，记录缺失权重或第一个异常。验证常识、算术、重复请求，以及与可信参考相同的 token IDs 输入下的首 token 和 top-5。
2. 再跑 2048、2051、2052、3600 token 输入，包含长短混合和请求补入。关注 2052 首次 QSA 筛选、分块边界、长输出重复或 NaN。对相同 prompt 做单请求和混批对照。
3. FP16 与专家 W8A8 单独跑。稳定后逐步增至 MNBT 8192、max-num-seqs 64。用 192 请求、C64、3600 输入、400 输出记录 TTFT、TPOT、总秒数、峰值 running、抢占和显存。比较 Qwen3.6 时先统一关闭投机和前缀缓存，另保留原生产配置作业务对照。

如需对齐四层实验的 prefill 开关，使用 mixed192-serve 全套库并追加
`--additional-config '{"prefill_gdn_flat_cat":true,"prefill_gdn_index_ops":true,"prefill_qkvz_pad_row":true,"prefill_attn_q_norm":true,"prefill_moe_route_metadata":true}'`。
这些开关不启用 Qwen4 的投机或图模式。
