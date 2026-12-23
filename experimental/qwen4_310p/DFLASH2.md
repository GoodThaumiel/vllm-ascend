# Qwen4 310P3 · DFlash2 双图服务

目标为 neusemi/Qwen4-35B-A3B-w8a8，草稿可选下表中的任一原始目录。`method=dflash` 根据草稿配置加载 DFlash2，代替原生 MTP。目标仍使用 CPU PLE、ReplaySSM SD 和整页前缀缓存。只支持纯文本、同步 MRv1 和 greedy 草稿，首测请求用 temperature 0。未验证模型卡中的概率采样。

## 选择草稿

[RadixArk 配置](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8/config.json)与 [Inco 配置](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/blob/c5a9152602aa9af9165e518f1df3aa09688217fe/config.json)相同。Inco 在 RadixArk 上追加了长上下文微调。[Red Hat](https://huggingface.co/RedHatAI/Qwen4-35B-A3B-speculator.dflash2/tree/49ab9ca915c9e1feb7df30313b1c6b3fb42eba4a) 使用 Speculators 单独训练。三者都声明 DFlash2DraftModel，均有 5 层、16 个 Q 头、2 个 KV 头、2048 滑窗和 8 个位置。只替换 DRAFT 目录，不要在不同仓库之间拷贝配置文件。

| 草稿 | head_dim | causal | mask token | MRv1 hc_mix 输入层 | TP2 每卡草稿 KV 字节/token，5 层 |
|---|---:|---|---:|---|---:|
| RadixArk / incoai | 128 | true | 248077 | 20,24,28,32,36 | 2560 |
| RedHatAI | 256 | false | 248044 | 0,3,28,35,39 | 5120 |

RadixArk 和 Inco 配置中的 target_layer_ids 是输出层 19,23,27,31,35。框架换算为下一层的输入，保留目标的 hc_mix 路径。Red Hat 的 aux_hidden_state_layer_ids 已用输入编号。逻辑页均为 768 token。128 维草稿与目标的物理页步长不同，分开分配 NZ 缓存，避免不同请求互相覆盖。当前 TP2 布局下，按物理预算计算，每卡每池块为 16.875 MiB，Red Hat 等宽共享为 15 MiB。不能根据单 token KV 大小推断并发。

要区分 RadixArk 和 Inco，可执行 `sha256sum "$DRAFT/model.safetensors"`。上述版本发布的单文件 SHA-256 前 16 位分别为 `50dd263ecee4e8e8` 和 `9b707b7f542bedc1`，Red Hat 为 `e7859f22930c500b`。重新分片或另存会改变文件摘要，服务不会根据摘要选择路径。

## 服务准备

沿用[原生 MTP 的容器更新和 ReplaySSM 构建](MTP.md#在已经跑通-ar-的容器里)及[neusemi 分词器](MODELSLIM.md)。已有的 DFlash 库包含 `mask_copy_` 和 `prepare_sampled_` 时可复用。缺库或启动报缺少注册项时，在仓库根目录执行下方构建。

服务按每个绑定库分别查找，依次使用 `experimental/<算子工程>/build/`、`experimental/<算子工程>/build-c921/` 和 `vllm_ascend/_310p/_operator_libs/`，不比较时间戳，不搜索备份目录。重新编译 DFlash 后重启服务，无需移动镜像里的旧库。启动日志中查找 `310P operator library loaded` 可确认每个绑定的路径。若本地文件损坏、缺依赖或缺注册项，直接报错。希望回退到镜像时，将对应本地构建目录移出上述查找范围并重启。保留随绑定构建的同目录或相邻 `lib/` 下的 kernel，避免在 `LD_LIBRARY_PATH` 中手工指定旧版算子目录。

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
K=7 C=4 MNBT=1024 CAPTURE_BATCHES=1,2,4 bash experimental/qwen4_310p/serve_dflash2.sh \
  2>&1 | tee /tmp/q4-dflash2-k7.log
```

在第二个终端发一条请求。先确认两张卡都完成了三档捕获，再检查 target、draft 和 selector 首次回放日志。单请求只能验证 B1 回放。K7、B1 对应 8 个位置，selector 取 7 行，每行 16 候选。KV 组应为 2048 滑窗，按上表核对 causal。检查 `310P Qwen4 prefix group`、`310P ReplaySSM SD dispatch`、候选接受长度和 HBM，确认每个 rank 均有草稿。

```bash
curl -fsS http://127.0.0.1:18083/health
curl -fsS http://127.0.0.1:18083/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"q4","prompt":"请解释什么是前缀缓存。","temperature":0,"max_tokens":128}'
grep -E 'Qwen4 capture rank=|graph ready component=|graph replay component=|draft KV groups|Qwen4 prefix group|ReplaySSM SD dispatch|acceptance' /tmp/q4-dflash2-k7.log
```

## 如何放量

- CAPTURE_BATCHES 是请求数。默认捕获 B1、B2、B4，C4 是调度上限。K7 对应 8、16、32 个位置，K5 对应 6、12、24 个位置。只对命中档位且每行完整 K+1 的纯 decode 回放，B3、混批和 prefill 仍走 eager。按 1、2、4、1 并发各发一组足够长的请求，按实际调度批量核对双 rank 的回放。CAPTURE_BATCHES=1 可回到旧默认，EAGER=1 可作无图对照。
- 重启后单发共用的 1600 个 token 并等它结束，再送入两条约 3600 输入、400 输出的请求。共享开头必须为相同的 token ID，768 页预计复用 1536 个。交换后缀和请求顺序，核查一次冷启动与命中后的输出、命中量和首分叉 logprobs。检查跨 2052 稀疏边界、3072/3840 页界和反复补入。
- 通过后再试 K=5 与 K=7。按实际常驻并发选捕获档位，例如 C=64 MNBT=8192 CAPTURE_BATCHES=64。192 请求吞吐比较需固定输入、KV 预算、预热和采样，记录实际回放批量、峰值 running/waiting、抢占、TTFT、TPOT、接受长度与总秒数。未命中档位的结果不能算入纯图吞吐。
- 不设置额外的 dflash_target_handoff 或旧插件。DFlash2 已启用其草稿侧设备准备，CPU PLE 查表、目标侧调度及拒绝采样仍有图外工作。真实 35B TP2 的显存、正确性和性能留待服务验证。

### RadixArk 或 Inco，TP2、K7、C64、MNBT 8192

沿用上面的 MODEL、TOKENIZER 和设备设置。若使用 Inco，改成它的本地目录即可。沿用默认同步调度，13 档仅对完整 decode 生效，捕获的 token 数为批量乘 8。

```bash
export DRAFT=/data/models/Qwen4-35B-A3B-Dflash2
K=7 C=64 MNBT=8192 CAPTURE_BATCHES=1,2,4,8,16,24,32,40,48,52,56,60,64 \
  bash experimental/qwen4_310p/serve_dflash2.sh 2>&1 | tee /tmp/q4-radix-k7-c64.log
```

## 多档启动遇到 207001

先看对应 rank 的第一条 Runtime plog。启动日志中的 `host_free_mib` 和 `host_available_mib` 是该档捕获前的主机快照，容器限额需另外检查。正常回放不采样。可在服务所在容器里查：

```bash
grep -E 'Qwen4 capture rank=|graph ready component=|207001' /tmp/q4-dflash2-k7.log
grep -E 'MemFree|MemAvailable|SwapFree' /proc/meminfo
grep -rhE 'HostMemAlloc|DevMemAlloc|Failed to find DMA info|[Ll]oad args' \
    "${ASCEND_PROCESS_LOG_PATH:-$HOME/ascend/log}/debug/plog" | tail -30
```

- 若先出现 `HostMemAlloc ... drvRetCode=6`，随后出现 `H2DMemCopy ... Failed to find DMA info`，优先给 CPU PLE、两个 worker 和驱动留出物理内存。检查宿主机其他占用及容器内存上限，释放本任务无用的主机占用后重启服务。只减少 KV 显存预算无法保证释放主机内存。不要在失败的捕获上下文中继续执行。
- 若先报 `DevMemAlloc`，需要检查卡上 HBM、KV 预算和图池。仅凭 207001 或最后报错的算子名无法区分两种情况。
- 四层代理在小内存机器上通过隔离容器驻留内存并利用已有 swap 复现了三档回放，详见[实验记录](NOTES.md#qwen4-dflash2-多档捕获)。真实 TP2 服务应配足物理内存，不能沿用代理的限额或依赖换页维持性能。

## Qwen4 草稿的 FP16 溢出保护

310P Qwen4 DFlash2 默认开启 `qwen4_dflash2_fp32_residual`，无需重新编译。两个 rank 应各打印一次 `310P Qwen4 DFlash2 FP32 residual and output conv active`。保留 FP16 线性层和 KV，MLP 的 up 分支在 SwiGLU 前除以 64，down 投影和 TP 求和后用 FP32 恢复。两个输出卷积、残差和归一化累加用 FP32，归一化结果回到 FP16。只对该目标与草稿组合生效。若需对照原路径，在原有 `--additional-config` 中加 `"qwen4_dflash2_fp32_residual":false` 再重启。

先复用下面的单请求命令。检查前 32 轮 `nonfinite` 是否均为空，首轮与第二轮的 `stage_rel_l2` 是否仍在 `2.mlp` 到 `3.conv` 间突增，再比较 `first_top1 / first_selected` 和整次请求的 accepted/drafted。即使不再溢出，若固定 hidden 的 `head_topk_overlap` 仍低，也需要继续核对 LM head 和 TP 词表映射。不要将诊断模式的延迟用作性能结果。

## K7 greedy 接收率接近零时的单请求诊断

沿用 `MODEL`、`TOKENIZER` 和 `DRAFT` 本地目录。诊断只改 Python，无需重编译算子。先启动独立服务，第一条发短请求，期间不要并发压测或先做长 prompt 预热。保留 ReplaySSM、PC align 和 FULL_DECODE_ONLY。C4 是调度上限，实际只发 B1。用手写命令时向原有 additional config 加入 `"dflash_precision_audit":true` 即可，需包含 8 token 图档。

```bash
DFLASH_AUDIT=1 K=7 C=4 MNBT=1024 CAPTURE_BATCHES=1,2,4 EAGER=0 \
  bash experimental/qwen4_310p/serve_dflash2.sh 2>&1 | tee /tmp/q4-audit.log
```

另一个终端执行

```bash
curl -fsS http://127.0.0.1:18083/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"q4","prompt":"从1到100按顺序写出所有整数，每个数之间用逗号分隔。1,2,3,4,","temperature":0,"max_tokens":96,"ignore_eos":true}'
grep -E 'Q4_DFLASH_AUDIT|draft KV groups|SpecDecoding metrics' /tmp/q4-audit.log
```

只需回传首次两条 draft、对应 verify、最后一条 counts、KV groups 和一次 metrics。诊断不记录请求文本或生成的 token ID。仅 TP rank 0 记录，统计前 32 次 B1 草稿，counts 是截至 8、16、32 次有效配对的累计次数。长请求、命中已有前缀或分块导致历史不完整时跳过 CPU 重算，仍检查逐轮交接。精度诊断会同步 CPU、增加图内快照和读盘，不能用来测时延。重启去掉 DFLASH_AUDIT 恢复原路径。

| 观察 | 如何定位 |
|---|---|
| `mask_ok / positions_ok / bonus_ok / position_after_commit_ok` | 核对实际 mask、连续位置、上轮最后一个输出及提交后的起点 |
| `kv_table_ok / kv_len_ok / query_slots_ok / context_slots_ok / context_positions_ok / rejected_masked` | 用调度器原始页表复算滑窗压缩、槽和拒绝尾部。仅验证地址，不证明 KV 内容 |
| `nonfinite / tap_rms / stage_rel_l2` | 比较 embedding、实际送给 FC 的 HC 行、投影与归一化、各层 attention 和 MLP 输出、最终 hidden。null 表示数值非有限。观察第一处突增以及 NONE 与 FULL 是否不同 |
| `peak_device_cpu` | 只报绝对值峰值达到 32000 或非有限的阶段，数组为 [设备, CPU]。`_out` 表示输出卷积，`_sum` 表示残差相加，`_norm` 表示进入该分支的归一化输出。FP32 残差可正常超过 65504 |
| `head_topk_overlap / head_rel_l2 / dense_topk_overlap` | 固定设备 hidden 在 CPU 用原始完整 LM head 重算首位置 Top16，再换成独立 CPU 草稿 hidden。前者低优先查 TP 词表投影与 ID 合并，只有后者低则往前排查草稿层。并列 logit 允许换序 |
| `edge_rel_l2 / selector_ok` | 固定设备候选与 hidden 重算首位置边分数，检查首条选边与设备分数是否一致 |
| `anchor_ok / input_ok / draft_ok / sampler_ok` | 核对下一轮真实 target 输入、拒绝采样收到的草稿以及原始 greedy 前缀与纠正 token。不要附加惩罚、结构化约束或其他 logits 处理器 |
| `first_top1 / first_topk / first_selected` | 分别为原始第一名命中、前 16 含正确 token、selector 最终命中。若前两者高而最后一项低，重点查 selector。若设备与 CPU 一致但都很低，应继续检查 target HC 特征及模型配对 |

CPU 对照要求 neusemi ModelSlim 的 `quant_model_weights.safetensors.index.json` 与草稿单文件 `model.safetensors`。仅对最初两轮、从位置 0 连续且已提交上下文不超过 256 行的样本执行。使用相同的 target HC 输入，从原始权重做未分片 FP32 稠密注意力，不读取设备 KV。第一轮通常走 NONE，下一轮为 FULL，输入不同，分别对照各自参考。无法据此独立验证 target 的 40 层 HC、PLE、QSA 或 ReplaySSM 递推。
