# 310P3 DFlash K5 · ReplaySSM SD 服务验收

在现有 310P 收束镜像中运行 Qwen3.6-35B-A3B W8A8 与匹配的 DFlash drafter。
TP2、MRv1、CANN 9.2.1、FP16 模型及 GDN checkpoint、同步调度、greedy DFlash，
K=5，每条完整 verify 窗口 6 token。两条路线共用镜像内的 prefill 优化及 DFlash KV
规划。首轮服务比较使用无前缀缓存、`mamba-cache-mode none`，组合 align 的接入见 §4。

| 路线 | 纯 prefill | Mixed batch | FULL decode |
| --- | --- | --- | --- |
| `grouped` | 镜像默认 prefill | prefill 行走原路径，投机行走 grouped RGDR | target 和 draft 双图，GDN verify 走 grouped RGDR probe 11 |
| `replay` | 镜像默认 prefill | prefill 行走原路径，投机行走 Replay Cube verify + Cube compact | target 和 draft 双图，GDN verify 走同一套 Replay |

Replay 使用 verify v2/tile64、compact v4/tile32、7 核及独立请求 ring。Mixed batch
走 eager，短窗用真实 `lengths`，cursor 使用逻辑宽度 6。只有均匀六 token 窗、且
命中已配置描述符时走 FULL。

## 1. 在现有容器准备

容器内同步到含本清单的分支版本。用已通过 K5 verify v2 + compact v4
精度的 `build-k5-pair` 目录。服务从 `build/` 读 Replay 库，保留整个构建
目录和相邻 `lib/`，可用软链接接入。镜像里的 grouped 库及其他 prefill 库直接复用。

```bash
set +o pipefail
source /usr/local/Ascend/cann-9.2.1/set_env.sh
set -o pipefail
cd /vllm-workspace/vllm-ascend
export ASCEND_RT_VISIBLE_DEVICES=0,1  # 按容器实况选择两张空闲卡
export TARGET=/data/models/Qwen3.6-35B-A3B-w8a8
export DRAFT=/data/models/Qwen3.6-35B-A3B-DFlash
export RESULTS=/data/dflash-k5-replay-serve
mkdir -p "$RESULTS"
git rev-parse HEAD | tee "$RESULTS/commit.txt"
op=experimental/replayssm_sd_310p_ascendc
# 如果已有可用的 build/，检查它是通过 v4 验证的版本。否则链接已测构建目录。
if [[ ! -e "$op/build" ]]; then
  ln -s build-k5-pair "$op/build"
fi
lib="$op/build/libreplayssm_sd_310p_torch.so"
grouped="$PWD/vllm_ascend/_310p/_operator_libs/librgdr_v310_cube_fp16_torch.so"
sha256sum "$lib" "$grouped" | tee "$RESULTS/libraries.sha256"
ldd "$lib" | tee "$RESULTS/replay.ldd"
```

若 `build/` 是旧库，保留旧目录并链接此次验证通过的构建。首次构建见
[K5 算子清单](../replayssm_sd_310p_ascendc/CUBE_GROUPED_REDESIGN.md#dflash-k5-容量批次复测)。
确认 `ldd` 能找到 `libreplayssm_sd_310p_kernel.so`。沿用干净的收束镜像环境。
若此前只测过 compact v2，用这一组确认服务要加载的变体。

```bash
python3 "$op/run.py" --library "$lib" --device 0 --stage smoke --mtp 5 --batch 2 \
  --cores 7 --tile-v 64 --status-variant 2 --compact-variant 4 \
  --output "$RESULTS/k5-v2-v4-smoke.json"
```

## 2. 服务启动与路径校验

以下函数每次启动一条路线。两条路线使用同一台机器、卡对、模型、MNBT、图档及
并发上限。默认 MNBT=6144、`MAX_SEQS=96`。现有数据若有单条实际输入加 400
超出 4096，统一提高两边 `MAX_LEN`。内存参数和调整后的实际可用 block 单独记录。

```bash
run_serve() {
  local route="$1" label="$2"
  shift 2
  local -a replay_args=()
  case "$route" in
    grouped) ;;
    replay) replay_args=(--additional-config '{"replayssm_sd":true}' --replayssm-buffer-len 16) ;;
    *) return 2 ;;
  esac
  local spec comp
  spec=$(python3 -c 'import json,sys; print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=5, draft_tensor_parallel_size=2, draft_sample_method="greedy")))' "$DRAFT") || return
  comp=$(python3 -c 'import json,sys; sizes=[6*n for n in (*range(1,11),16,24,32,40,48,52,64,72,80,88,96) if n<=int(sys.argv[1])]; print(json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=sizes)))' "${MAX_SEQS:-96}") || return
  VLLM_ASCEND_REPLAYSSM_MEMORY_PROBE=1 \
  VLLM_ASCEND_310P_DFLASH_STAGE_TRACE="${TRACE_STEPS:-0}" \
  vllm serve "$TARGET" --host 0.0.0.0 --port 18083 --served-model-name dflash310 \
    --tensor-parallel-size 2 --dtype float16 --quantization ascend \
    --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 --mamba-cache-mode none \
    --max-model-len "${MAX_LEN:-4096}" --max-num-batched-tokens "${MNBT:-6144}" \
    --max-num-seqs "${MAX_SEQS:-96}" --gpu-memory-utilization 0.85 \
    --no-enable-prefix-caching --enable-chunked-prefill --no-async-scheduling \
    --language-model-only --seed 42 --speculative-config "$spec" --compilation-config "$comp" \
    "${replay_args[@]}" "$@" 2>&1 | tee "$RESULTS/$route-$label.log"
  return "${PIPESTATUS[0]}"
}

# 两次分别启动，完成当前轮后停止实例，再切到下一条命令。
run_serve grouped check
# TRACE_STEPS=64 run_serve replay check
```

两个 rank 的 Replay 启动日志应显示 `logical_width=6 physical_width=6`、
`verify=2/tile64 compact=4/tile32 cores=7`，请求 ring 长度 32，Mamba spec
的 speculative blocks 为 0。Grouped 对照应显示 `rank1-gather16-interleave`。

每轮先检查 `/health`。准备 `short.txt` 及 `mixed.jsonl`，后者至少 20 条，
每行 `{"prompt":"..."}`，包含约 256-token 短 prompt 和约 3.6k-token 长 prompt，
穿插提交，让已开始 decode 的请求与新一批 chunked prefill 重叠。

```bash
ROUTE=grouped  # Replay 实例上改成 replay
curl -fsS http://127.0.0.1:18083/health
python3 scripts/replayssm/validate_sd_serve.py --model dflash310 \
  --prompt-file "$RESULTS/short.txt" --concurrency 1 --repetitions 1 \
  --max-tokens 128 --logprobs 5 --output "$RESULTS/$ROUTE-c1.json"
python3 scripts/replayssm/validate_sd_serve.py --model dflash310 \
  --prompts-jsonl "$RESULTS/mixed.jsonl" --concurrency 10 --repetitions 2 \
  --max-tokens 400 --timeout 1200 --output "$RESULTS/$ROUTE-mix-c10.json"
```

- **FULL** 同一 rank、同一测试区间应看到 target 与 draft 的 graph replay，C1
  descriptor 为 6。抽查 FULL target 里的 `replayssm_sd_310p_verify_cube` 与
  `replayssm_sd_310p_compact_cube`，以及 metadata 阶段的 `replayssm_sd_310p_cursor`。
- **Mixed** 按 `rank + step` 对齐 `target_input_begin` 的 `spec_rows>0`、
  `target_input_end` 的 `ChunkedPrefill`、`target_forward_begin` 的 `mode=NONE`，
  以及 `phase=replayssm_sd`。在同一个 target forward 中核对 Cube verify/compact
  和既有 chunk GDN/WY prefill 路径。没有命中 mixed 的话，缩短/加长两组 prompt 的
  长度差或单独延迟提交第二批请求，直到抓到重叠。
- **正确性** cursor/verify/compact 状态为 0，首轮和抢占重算后的 ring reset 正确，
  已结束请求的槽位能复用。C1 可用 `--compare` 与 grouped 的同 prompt JSON
  比较，发生 token 分歧时回传首个 index、两个候选的 logprobs 和两侧输出。
  状态码异常、NaN、崩溃或请求失败必须单列。Mixed 中若还有普通 decode 行，
  profiler 可以出现原生 RGDR，需按调用位置核对实际投机 verify 分派。

## 3. 关闭诊断后的容量和吞吐

重新启动两条路线，均用 `TRACE_STEPS=0`。先 C32 对比同实际 running 的开销，
再用相同数据跑 C52/C96，观察有排队时的有效并发和输出吞吐。`prompts.jsonl`
使用约 3.6k 输入的同一组真实数据，至少 288 条，单条输入加输出满足上下文上限。

```bash
ROUTE=grouped  # Replay 实例上改成 replay
for c in 32 52 96; do
  curl -fsS http://127.0.0.1:18083/metrics > "$RESULTS/$ROUTE-c$c.before.prom"
  vllm bench serve --backend vllm --host 127.0.0.1 --port 18083 \
    --model dflash310 --tokenizer "$TARGET" --endpoint /v1/completions \
    --dataset-name custom --dataset-path "$RESULTS/prompts.jsonl" --skip-chat-template \
    --custom-output-len 400 --ignore-eos --temperature 0 --seed 42 \
    --num-prompts "$((c * 3))" --max-concurrency "$c" \
    --percentile-metrics ttft,tpot,itl --metric-percentiles 50,90,99 \
    --save-result --result-dir "$RESULTS" --result-filename "$ROUTE-c$c.json"
  curl -fsS http://127.0.0.1:18083/metrics > "$RESULTS/$ROUTE-c$c.after.prom"
done
```

另用引擎日志或连续采样 `/metrics` 统计有等待时的 running p50、峰值 running、
waiting、抢占数、接受长度和实际图回放覆盖。分别归档 TTFT、TPOT/ITL、输出
tokens/s、每 rank KV backing/页数和独立 ring。96 个请求槽加一个保留槽
约 551 MiB/卡。首轮采用同一自动预算利用率。若要证明显存收益，
再按相同每卡物理预算启动，Replay 的 `--kv-cache-memory-bytes` 取 grouped
预算减去实报 ring 字节数。记录两边舍入后 backing 与 ring 合计。

## 4. Prefix cache + Mamba align 接入验收

现有 grouped 路线已支持 `--enable-prefix-caching --mamba-cache-mode align`。
Replay 路线仍由服务配置校验拒绝此组合，§2–3 的结果不能作为组合验收。

可复用 910 的边界计算、hash 发布时序及探针。310P 需要把这些语义接到
`GDNAttentionMetadataBuilder310` 的 32B 对齐 metadata、独立 ring、FP16 checkpoint
及本地 compact binding。保留 310P DFlash 的 target/GDN 768、draft 384 管理页，
验证实际 block 配置。仅在已接受 token 越过对齐边界时发布精确 checkpoint；
下一请求从共享 checkpoint 启动时必须重新初始化自己的 ring。需要覆盖下面四组。

1. **冷/热前缀** 同输入冷/热、命中 1536 token 与无命中对照，观测首个不同 token。
2. **decode 跨 768 边界** 让 accepted 前缀在 K5 窗内跨边界，分别覆盖部分接受、
   全接受、窗口尾被拒绝。在同一实例起第二条请求，直接命中由第一条 decode
   发布的前缀。核对卷积状态、FP16 checkpoint 和边界 hash。
3. **共享状态隔离** 同一热前缀的双请求分别用不同后缀，再覆盖短窗、mixed、
   FULL replay、抢占重算和槽复用。共享页保持不变，独立 ring 正确归属。
4. **容量** 通过前述检查后，在 grouped+align 与 Replay+align 同预算重复 §3，
   每轮使用同一条公共前缀 warmup，报告实际 cached tokens、有效并发和吞吐。

910 的 `616d196` 三方试合并在 `platform.py` 和 `ops/gdn_attn_builder.py`
有文本冲突。改动自动合入的 `worker/model_runner_v1.py` 仍需要复核 310P 的
accepted 计数、conv 状态切片和事件顺序。Scheduler 应在两 rank 的已接受状态
写回并可见后发布 hash。保留私有工作 checkpoint，避免 mixed 或 FULL 的后续
compact 写入已共享的页面。边界发布应单列开销，供容量与 TPOT 对比。
