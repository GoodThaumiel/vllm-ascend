# Qwen4 310P3 · DFlash2 双图服务

目标为 neusemi/Qwen4-35B-A3B-w8a8，草稿为 [RedHatAI/Qwen4-35B-A3B-speculator.dflash2](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-speculator.dflash2/tree/49ab9ca915c9e1feb7df30313b1c6b3fb42eba4a)。`method=dflash` 根据草稿配置加载 DFlash2，代替原生 MTP。目标仍使用 CPU PLE、ReplaySSM SD 和整页前缀缓存。只支持纯文本、同步 MRv1 和 greedy 草稿，首测请求用 temperature 0。未验证模型卡中的概率采样。

## 服务准备

沿用[原生 MTP 的容器更新和 ReplaySSM 构建](MTP.md#在已经跑通-ar-的容器里)及[neusemi 分词器](MODELSLIM.md)。本轮没有改 C++ ABI。如已装好 310P DFlash 算子包，跳过下方构建。缺库时在仓库根目录执行。

```bash
op_dir=experimental/dflash_310p_ascendc
cmake -S "$op_dir" -B "$op_dir/build" -DSOC_VERSION=Ascend310P3 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build "$op_dir/build" -j1
```

## 首轮 TP2，C4 上限，MNBT 1024

[入口](serve_dflash2.sh)调用[完整参数](serve_mtp.sh)，包含 draft TP2、hc_mix、FP16、PC align 768、历史 16 和物理 ring 32。只给目标传 Ascend 量化。草稿目录需有原始配置和权重，保留目标的 tokenizer-compat。使用已安装的 0.30.0 容器。

```bash
cd /vllm-workspace/vllm-ascend
export MODEL=/data/models/Qwen4-35B-A3B-w8a8
export TOKENIZER=/data/models/Qwen4-35B-A3B-tokenizer/tokenizer-compat
export DRAFT=/data/models/Qwen4-35B-A3B-speculator.dflash2
export ASCEND_RT_VISIBLE_DEVICES=0,1
set -o pipefail
K=7 C=4 MNBT=1024 CAPTURE_BATCHES=1 bash experimental/qwen4_310p/serve_dflash2.sh \
  2>&1 | tee /tmp/q4-dflash2-k7.log
```

在第二个终端发一条请求。检查两张卡上的 target、draft 和 selector 首次回放日志。K7、B1 对应 8 个位置，selector 取 7 行，每行 16 候选。KV 组应为 2048 滑窗、causal=False。检查 `310P Qwen4 prefix group`、`310P ReplaySSM SD dispatch`、候选接受长度和 HBM，确认每个 rank 均有草稿。

```bash
curl -fsS http://127.0.0.1:18083/health
curl -fsS http://127.0.0.1:18083/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"q4","prompt":"请解释什么是前缀缓存。","temperature":0,"max_tokens":128}'
grep -E 'graph replay component=|draft KV groups|Qwen4 prefix group|ReplaySSM SD dispatch|acceptance' /tmp/q4-dflash2-k7.log
```

## 如何放量

- CAPTURE_BATCHES 是请求数。首轮只捕获 B1，C4 是调度上限。只对命中档位且每行完整 K+1 的纯 decode 回放，混批和 prefill 仍走 eager。C4 稳态单独用 CAPTURE_BATCHES=4，允许多档时用 1,2,4。单卡缩小模型曾在第二档 capture 报 207001，尚未验证多档驻留。若复现，记录首个 Runtime 错误和 capture 档位，退回单档。EAGER=1 可作无图对照。
- 重启后单发共用的 1600 个 token 并等它结束，再送入两条约 3600 输入、400 输出的请求。共享开头必须为相同的 token ID，768 页预计复用 1536 个。交换后缀和请求顺序，核查一次冷启动与命中后的输出、命中量和首分叉 logprobs。检查跨 2052 稀疏边界、3072/3840 页界和反复补入。
- 通过后再试 K=5 与 K=7。按实际常驻并发选捕获档位，例如 C=64 MNBT=8192 CAPTURE_BATCHES=64。192 请求吞吐比较需固定输入、KV 预算、预热和采样，记录实际回放批量、峰值 running/waiting、抢占、TTFT、TPOT、接受长度与总秒数。未命中档位的结果不能算入纯图吞吐。
- 不设置额外的 dflash_target_handoff 或旧插件。DFlash2 已启用其草稿侧设备准备，CPU PLE 查表、目标侧调度及拒绝采样仍有图外工作。真实 35B TP2 的显存、正确性和性能留待服务验证。
