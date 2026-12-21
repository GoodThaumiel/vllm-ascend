# Qwen4-35B-A3B W8A8 · 310P3 TP2 服务验证

本清单以 [neusemi/Qwen4-35B-A3B-w8a8](https://www.modelscope.cn/models/neusemi/Qwen4-35B-A3B-w8a8) 为主，使用本仓 `qwen4-310p` 分支。保留原始 `qwen4_moe`、21 个分片、索引和同目录的 `quant_model_description.json`。显式传 `--quantization ascend`。无需修改模型文件、安装导出补丁或执行 `prepare_w8a8.py`。不要套用其他量化包的量化描述。

| 模块 | neusemi | [xinyanyy](https://www.modelscope.cn/models/xinyanyy/Qwen4-35B-A3B-W8A8-Ascend) |
|---|---|---|
| 路由专家、QSA 的 Q/K/V/O 与索引投影 | 动态 W8A8 | 动态 W8A8 |
| GDN 输入投影、共享专家 | 文件内 FP32，按运行 dtype 加载为 FP16 | 动态 W8A8 |
| PLE 的三个哈希缓冲区 | BF16，加载器先核验编码，再用原配置生成的 INT64 | 保留原 INT64 |
| 分词器 | 单独指定原版的 tokenizer-compat | 可直接指定包内的 tokenizer-compat |

如果已经按上一版 `bb69ffb` 编译，更新 Python 代码并重启服务即可。保留原有算子库。使用 xinyanyy 时修改下方 MODEL 和 TOKENIZER 两个路径，其余参数相同。

本文是 AR 对照路径。使用 neusemi 自带的 MTP 层时请看 [MTP K=1–7 + ReplaySSM SD + 前缀缓存](MTP.md)。

## 容器内准备

使用原有 0.30.0-310p 可编辑安装，vLLM 需包含 `vllm/models/qwen4_exp/amd`。分支在用户 fork，容器的 origin 可能指向官方仓。以下命令假定干净工作树，已有本地修改时先保留。

```bash
cd /vllm-workspace/vllm-ascend
git fetch https://github.com/GoodThaumiel/vllm-ascend.git refs/heads/qwen4-310p
git switch --detach FETCH_HEAD
git rev-parse --short HEAD
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_USE_V2_MODEL_RUNNER=0
# 已有同版 mixed192-serve 公共库时可省略第一条构建命令。
bash scripts/build_310p_dflash_ops.sh /usr/local/Ascend/cann-9.2.1 1 mixed192-serve
bash experimental/qwen4_310p/build.sh
```

用两张空闲卡。128 个 PLE 分片以 FP16 按词表切到两个进程，主机常驻表约 19.07 GiB/rank，共 38.15 GiB。给系统和加载工作区留额外内存。neusemi 的分片张量共 78.60 GiB，含 CPU 表、未启用的视觉和 MTP 权重，以及运行时转换为 FP16 的浮点权重。请以两卡定容日志为准。

## 分词器

neusemi 根目录提供自定义分词器。为复用已验证的 Transformers 路径，服务显式指定 [Qwen 原版 tokenizer-compat](https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/files)。上一份 xinyanyy 包中的五个兼容文件与原版 SHA-256 一致，已有时直接用该目录。否则单独下载以下五个文件，不需要原版模型分片。

```bash
export TOKENIZER=/data/models/Qwen4-35B-A3B-tokenizer/tokenizer-compat
(
  set -e
  mkdir -p "$TOKENIZER"
  for f in chat_template.jinja merges.txt tokenizer.json tokenizer_config.json vocab.json; do
    curl -fsSL --retry 3 "https://www.modelscope.cn/api/v1/models/Qwen/Qwen4-35B-A3B/repo?Revision=master&FilePath=tokenizer-compat/$f" -o "$TOKENIZER/$f.part"
    mv "$TOKENIZER/$f.part" "$TOKENIZER/$f"
  done
)
```

## 首次启动

按挂载位置修改 MODEL 和 TOKENIZER。310P 分支内置 CPU PLE，省略模型卡中 910B 专用镜像的 `--engram-config`。下面按容器可见 0、1 卡举例。使用同步 MRv1、纯文本 AR、分块 prefill，纯 decode 回放完整目标模型 forward。CPU PLE 哈希和查表在图外，固定缓冲区之后的 TP 归约、PLE 门控和卷积、HC、QSA 索引和注意力随 decode 入图。prefill 和混批走 eager。

```bash
export MODEL=/data/models/Qwen4-35B-A3B-w8a8
export TOKENIZER=${TOKENIZER:-/data/models/Qwen4-35B-A3B-tokenizer/tokenizer-compat}
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTHONPATH="/vllm-workspace/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
set -o pipefail
vllm serve "$MODEL" --tokenizer "$TOKENIZER" \
  --host 127.0.0.1 --port 18083 --served-model-name q4 \
  --tensor-parallel-size 2 --quantization ascend --dtype float16 \
  --language-model-only --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 \
  --no-enable-prefix-caching --no-async-scheduling \
  --max-model-len 4200 --max-num-batched-tokens 1024 --max-num-seqs 4 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4]}' \
  --additional-config '{"prefill_gdn_flat_cat":true,"prefill_gdn_index_ops":true,"prefill_qkvz_pad_row":true,"prefill_attn_q_norm":true,"prefill_moe_route_metadata":true}' \
  2>&1 | tee /tmp/q4-w8a8-tp2.log
```

上面保留关闭前缀缓存的对照组。开启前缀缓存见 [Prefix align](#prefix-align)。两组都不叠加旧 RGDR 插件、DFlash、MTP 或 ReplaySSM。若在捕获或回放时报错，保留首错和 rank，去掉整个 `--compilation-config` 并加 `--enforce-eager` 作对照。

## 只需做服务验收

在第二个终端发请求，先确认两卡完成装载、定容和捕获。首个请求后再看 replay 日志。

```bash
curl -fsS http://127.0.0.1:18083/health
curl -fsS http://127.0.0.1:18083/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"q4","prompt":"中国的首都是","temperature":0,"max_tokens":32,"logprobs":5}'
grep -Ei 'ModelSlim|GMM1|GMM2|graph capturing finished|ACL graph replay|error|traceback' /tmp/q4-w8a8-tp2.log
```

1. C1 重复短请求，再跑 2048、2051、2052、3600 token 输入，观察首 token、top-5、重复或乱码。C4 交错长短请求和补入，检查结束请求的槽位复用。用同一权重、相同输入 token ID 对比 eager 和图模式，记录首分叉及两侧 top-5。
2. 稳定后改为 `--max-num-batched-tokens 8192 --max-num-seqs 64` 和 `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,32,48,64]}'`。从 C8、C32 逐级升至 C64。用 192 条请求、3600 输入和 400 输出持续补入，记录总秒数、吞吐、TTFT、TPOT、峰值 running/waiting、抢占、每卡 HBM 与主机 RSS。C64 是发送目标，实际并发由定容和调度决定。
3. 至少有一段长 prefill 达到 1024 行后检查 GMM1/GMM2 命中。普通 AR decode 不要求触发 3.6 的六位置投机专用 GMM。与 Qwen3.6 比较时先统一关闭投机和前缀缓存。

设备验证范围见[随机权重实测记录](NOTES.md#neusemi-w8a8)。若出现 `disagrees with the BF16 encoding`，检查 config 和分片是否来自同一导出，保留报错字段。不要把 BF16 哈希值直接转成整数。

## Prefix align

在已经跑通 neusemi 的容器中，更新 `qwen4-310p` 并重启服务。从 `b421dad` 更新无需编译。保留 CPU PLE、FP16 状态、已验证的 prefill 路径和纯 decode ACLGraph。只增加整页前缀缓存，使用 vLLM 标准参数。下面是 TP2、C64、MNBT 8192 目标组。若要先按 C4 验证，将两项改成 4 和 1024，捕图列表用 `[1,2,4]`。做 A/B 时保持并发、MNBT、图尺寸与显存预算不变，把 `--enable-prefix-caching --mamba-cache-mode align` 换为 `--no-enable-prefix-caching` 后重启。

```bash
export MODEL=/data/models/Qwen4-35B-A3B-w8a8
export TOKENIZER=${TOKENIZER:-/data/models/Qwen4-35B-A3B-tokenizer/tokenizer-compat}
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTHONPATH="/vllm-workspace/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
set -o pipefail
vllm serve "$MODEL" --tokenizer "$TOKENIZER" \
  --host 127.0.0.1 --port 18083 --served-model-name q4 \
  --tensor-parallel-size 2 --quantization ascend --dtype float16 \
  --language-model-only --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 \
  --enable-prefix-caching --mamba-cache-mode align --no-async-scheduling \
  --max-model-len 4200 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,16,24,32,40,48,56,64]}' \
  --additional-config '{"prefill_gdn_flat_cat":true,"prefill_gdn_index_ops":true,"prefill_qkvz_pad_row":true,"prefill_attn_q_norm":true,"prefill_moe_route_metadata":true}' \
  2>&1 | tee /tmp/q4-w8a8-tp2-pc.log
```

测试机主机内存只有 3.3 GiB，四层代理使用 8192 时曾在分配 32 MiB 的 CPU 锁页输入缓冲区时崩溃。验证进程单独将这个缓冲区改为普通主机内存才完成 8192 测试。服务未带入此修改。若启动阶段在 CPU 的 `zeros` / `fill_kernel` 退出，先回到 C4、MNBT 1024，检查容器主机内存及锁页资源。真实模型的 PLE 表还需约 38 GiB 主机内存，另留加载和运行空间。

1. 两个 rank 都应完成定容和捕图。查 `310P Qwen4 prefix group=`，核对 `ple_group`、`block_size`、`blocks` 和每块字节数。记录实际块长，避免强制设置成 3.6 其他场景的值。
2. 先单发一条只包含公共前缀的约 1600 token 请求，等它结束。再发两个共享前缀、后缀不同的 3600 token 请求，交换顺序重发。优先传相同的开头 token ID，注意聊天模板、BOS 及分词边界。查看 `310P Qwen4 prefix restored`、响应缓存 token 数或 `/metrics` 前缀命中与查询计数的增量。首次共享按整页向下取整。若页长 640 且公共部分为 1600 token，可复用 1280，即 3600 的 35.56%。完整重复的命中量更高，不计入业务命中率。
3. 用 temperature 0 对比冷跑、命中、交换顺序的输出与 top-5，记录首个分叉位置、两侧候选差距和实际命中长度。检查命中后不同后缀是否串扰。另测 2051/2052 附近、持续补入和抢占恢复。
4. 性能轮重启后仅预热公共前缀一次，预热不计时。192 条不同后缀、每条约 3600 输入和 400 输出、C64 持续补入。记录总秒数、吞吐、TTFT/TPOT、峰值 running/waiting、抢占、命中率、HBM 和主机 RSS。不把小模型测试用的块数上限带到服务。
