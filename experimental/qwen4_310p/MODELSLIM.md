# Qwen4-35B-A3B W8A8 · 310P3 TP2 服务验证

适用 [xinyanyy/Qwen4-35B-A3B-W8A8-Ascend](https://www.modelscope.cn/models/xinyanyy/Qwen4-35B-A3B-W8A8-Ascend) 与本仓 `qwen4-310p` 分支。权重原样挂载，保留 `qwen4_exp` 架构、`quant_model_description.json`、22 个分片及 `tokenizer-compat`。无需改配置、重命名权重或执行 `prepare_w8a8.py`。后者只适用于原版浮点专家。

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

用两张空闲卡。128 个 PLE 分片以 FP16 按词表切到两个进程，主机常驻表约 19.07 GiB/rank，共 38.15 GiB。给系统和加载工作区留额外内存。磁盘张量合计 74.99 GiB，扣去 PLE 后约 36.84 GiB，含未启用的视觉和 MTP 权重，不能直接当作两卡 HBM 实占。

## 首次启动

按挂载位置修改 MODEL。下面按容器可见 0、1 卡举例。使用同步 MRv1、纯文本 AR、分块 prefill，纯 decode 回放完整目标模型 forward。CPU PLE 哈希和查表在图外，固定缓冲区之后的 TP 归约、PLE 门控和卷积、HC、QSA 索引和注意力随 decode 入图。prefill 和混批走 eager。

```bash
export MODEL=/data/models/Qwen4-35B-A3B-W8A8-Ascend
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTHONPATH="/vllm-workspace/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
set -o pipefail
vllm serve "$MODEL" --tokenizer "$MODEL/tokenizer-compat" \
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

不叠加旧 RGDR 插件、DFlash、MTP、ReplaySSM 或 prefix cache。PLE 与 QSA 的请求历史尚不支持跨请求共享。若在捕获或回放时报错，保留首错和 rank，去掉整个 `--compilation-config` 并加 `--enforce-eager` 作对照。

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

设备验证的范围见[随机权重实测记录](NOTES.md#离线-modelslim-w8a8)。
