# Qwen4 310P3 · MTP + ReplaySSM SD + 前缀缓存

适用 neusemi/Qwen4-35B-A3B-w8a8、vLLM 和 vllm-ascend 0.30.0、TP2、MRv1 同步调度、纯文本、CPU PLE。target 继续使用 ModelSlim W8A8 和原 prefill 优化，使用同一份 checkpoint 的浮点 MTP 层，运行时转成 FP16。需要保留 mtp 权重。

默认使用 **FULL_DECODE_ONLY**。只有每行完整 K+1 个位置、无 prefill 且命中指定批量的步骤回放 target 和 MTP 两张图。混批、chunked prefill、尾批未命中走 eager。CPU PLE 查表、QSA 描述准备和草稿采样位置读取仍在图外。K=1 时无需读回子步位置。保留 EAGER=1 作为对照。

## 在已经跑通 AR 的容器里

更新 fork 的 qwen4-310p 分支。沿用 [AR 的依赖、公共库和分词器](MODELSLIM.md#容器内准备)。这里复用已有的 310P ReplaySSM 库，本次没有改变 C++ ABI。若镜像里缺库，只补编这一项。

```bash
cd /vllm-workspace/vllm-ascend
git fetch https://github.com/GoodThaumiel/vllm-ascend.git refs/heads/qwen4-310p
git merge --ff-only FETCH_HEAD
git rev-parse --short HEAD
(
  set -e
  cd experimental/replayssm_sd_310p_ascendc
  if ! test -f build/libreplayssm_sd_310p_torch.so; then
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1
    cmake --build build -j1
  fi
)
```

## 服务启动

[完整命令及 additional-config](serve_mtp.sh) 指定 TP2、FP16、align、768 token 逻辑页、16 步历史、独立请求 ring。脚本默认 C4、MNBT 1024、K=3。K 是每轮草稿数，独立于 KV 页长。只用 additional_config.replayssm_sd 开启 SD，保留旧版 AR 的 --use-replayssm 关闭。

```bash
export MODEL=/data/models/Qwen4-35B-A3B-w8a8
export TOKENIZER=/data/models/Qwen4-35B-A3B-tokenizer/tokenizer-compat
export ASCEND_RT_VISIBLE_DEVICES=0,1
set -o pipefail
K=3 C=4 MNBT=1024 bash experimental/qwen4_310p/serve_mtp.sh 2>&1 | tee /tmp/q4-mtp3-c4.log
```

CAPTURE_BATCHES 传请求数，脚本按 K+1 转成 token 数，默认取 1、2、4、8、16、32、48、64 中符合 C 和 MNBT 的档位。图多时主机及设备内存压力更高。建议先用 CAPTURE_BATCHES=1,2 测 C1/C2 和 C3 混批回退，再加 4 及高并发档位。不要用向上补齐的批量更新历史。

首轮通过后停上一个进程，逐组切换，保持显存预算、输入、采样与输出长度不变。例如

```bash
K=5 C=64 MNBT=8192 bash experimental/qwen4_310p/serve_mtp.sh 2>&1 | tee /tmp/q4-mtp5-c64.log
```

| K | 每请求 verify 位置（含首 token） | kernel 物理宽度 |
|---|---|---|
| 1 / 2 / 3 | 2 / 3 / 4 | 4 |
| 4 / 5 | 5 / 6 | 6 |
| 6 / 7 | 7 / 8 | 8 |

每行有效长度决定实际读写及输出还原。cursor 按有效接受数推进，verify v1/tile64、compact v1/tile32，物理 ring 32。K=7 每次推进后都满足 flush 条件，需单看接受长度、compact 耗时和吞吐。建议先比较 K=3 与 K=5。

## 只做服务化验收

1. 两 rank 应可见 `310P ReplaySSM SD dispatch`、`independent request ring`、`310P Qwen4 prefix group=`，核对逻辑和物理宽度、block_size、blocks、HBM、主机 RSS。C64 是发送目标，记录实际 running。PLE 常驻主机约 38 GiB，MTP 层也要额外的设备空间。
2. 在另一终端检查健康和首个响应。使用 temperature 0。基准组从 [AR 前缀命令](MODELSLIM.md#prefix-align) 去掉 compilation-config，增加 --enforce-eager --block-size 768，其他参数相同。单独保留 AR ACLGraph 作为部署对照。
3. 每次重启后单独发 1600 token 公共前缀并等它完成。再发两条开头 ID 一致、后缀不同的 3600 token 请求，交换顺序，检查缓存命中和新请求。768 的整页命中预期是 1536，约占 3600 的 42.67%。MTP 在位置 p 同时消耗下一 token，所以恰好在页末分叉时，最后一整页也可能无法命中。只共享完整 prompt 页，不能把私有 ring 的候选当成公共状态。
4. 检查 2051/2052 的稀疏切换、3072/3840 跨页、长短请求持续补入。比较输出和首分叉 top-5，保留小间距翻转记录。若出现稳定大间距分叉、重复、跨请求串扰、无草稿或设备错误，保留首次出错 rank、K、prompt 长度、缓存命中、生成位置和日志。
5. 性能组重新启动，仅预热一次公共前缀。192 个请求，C64 持续补入，约 3600 输入、400 输出、不同后缀。预热不计时，记录总秒数、吞吐、TTFT、TPOT、接受长度及各位置接受率、命中率、峰值 running/waiting、抢占和两卡 HBM。确认每个请求实际输出长度，另看是否逼近 4200 上下文上限。

```bash
curl -fsS http://127.0.0.1:18083/health
curl -fsS http://127.0.0.1:18083/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"q4","prompt":"中国的首都是","temperature":0,"max_tokens":32,"logprobs":5}'
curl -fsS http://127.0.0.1:18083/metrics | grep -E '^vllm:.*(spec_decode|prefix_cache|requests_running|requests_waiting|preemptions)'
```

设备代理与 TP2 配置的验证边界见 [实验记录](NOTES.md#qwen4-mtp)。
