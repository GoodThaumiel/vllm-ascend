# 310P3 DFlash K5 · ReplaySSM SD 服务验收

在现有 310P 收束镜像中运行 Qwen3.6-35B-A3B W8A8 与匹配的 DFlash drafter。
TP2、MRv1、CANN 9.2.1、FP16 模型及 GDN checkpoint、同步调度、greedy DFlash，
K=5，每条完整 verify 窗口 6 token。两条路线共用镜像内的 prefill 优化及 DFlash KV
规划。用 §4 可以直接验证 ReplaySSM 与本地前缀缓存的组合。无前缀缓存仍可作为对照。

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

在服务启动前选择已验证的 ReplaySSM binding 和对应 kernel。改动后的累计服务配置见[增量服务验收](mixed_192_increment/README.md)。

## 2. 服务启动与路径校验

以下函数每次启动一条路线。两条路线使用同一台机器、卡对、模型、MNBT、图档及
并发上限。默认 MNBT=6144、`MAX_SEQS=96`。现有数据若有单条实际输入加 400
超出 4096，统一提高两边 `MAX_LEN`。内存参数和调整后的实际可用 block 单独记录。

```bash
run_serve() {
  local route="$1" label="$2"
  shift 2
  local k="${DRAFT_K:-5}"
  local replay_config='{"replayssm_sd":true}'
  local -a replay_args=() cache_args=(--no-enable-prefix-caching --mamba-cache-mode none)
  case "$route" in
    grouped) ;;
    replay) replay_args=(--additional-config "${REPLAY_ADDITIONAL_CONFIG:-$replay_config}" --replayssm-buffer-len 16) ;;
    *) return 2 ;;
  esac
  if [[ "${PREFIX_CACHE:-0}" == 1 ]]; then
    cache_args=(--enable-prefix-caching --mamba-cache-mode align --enable-prompt-tokens-details)
  fi
  local spec comp
  spec=$(python3 -c 'import json,sys; k=int(sys.argv[2]); assert 1 <= k <= 7; print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=k, draft_tensor_parallel_size=2, draft_sample_method="greedy")))' "$DRAFT" "$k") || return
  comp=$(python3 - "${MAX_SEQS:-96}" "$k" "${CAPTURE_REQUESTS:-1,2,3,4,5,6,7,8,9,10,16,24,32,40,48,52,64,72,80,88,96}" <<'PY'
import json
import sys

max_seqs, k = map(int, sys.argv[1:3])
batches = sorted({int(batch) for batch in sys.argv[3].split(",")})
sizes = [(k + 1) * batch for batch in batches if 0 < batch <= max_seqs]
if not sizes:
    raise SystemExit("CAPTURE_REQUESTS produced no capture sizes")
print(json.dumps(dict(cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=sizes)))
PY
  ) || return
  VLLM_ASCEND_REPLAYSSM_MEMORY_PROBE=1 \
  VLLM_ASCEND_310P_DFLASH_STAGE_TRACE="${TRACE_STEPS:-0}" \
  vllm serve "$TARGET" --host 0.0.0.0 --port 18083 --served-model-name dflash310 \
    --tensor-parallel-size 2 --dtype float16 --quantization ascend \
    --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 \
    --max-model-len "${MAX_LEN:-4096}" --max-num-batched-tokens "${MNBT:-6144}" \
    --max-num-seqs "${MAX_SEQS:-96}" --gpu-memory-utilization 0.85 \
    --enable-chunked-prefill --no-async-scheduling \
    --language-model-only --seed 42 --speculative-config "$spec" --compilation-config "$comp" \
    "${replay_args[@]}" "${cache_args[@]}" "$@" 2>&1 | tee "$RESULTS/$route-$label.log"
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

## 4. Prefix cache + Mamba align

在现有容器同步 Python 源码，复用通过 v2/v4 验证的 Replay 扩展。首版只将原始
prompt 中的完整对齐页作为共享前缀。Decode 沿用现有 verify/compact，生成的
历史继续保存在请求私有状态中。本地缓存、TP2、MRv1、K5 和同步调度为本轮范围。

```bash
PREFIX_CACHE=1 TRACE_STEPS=96 run_serve replay prefix-check
# 性能轮重新启动。两条路线分别执行。
# PREFIX_CACHE=1 run_serve grouped prefix-perf
# PREFIX_CACHE=1 run_serve replay prefix-perf
```

确认两个 rank 打印 `310P ReplaySSM SD align enabled for prefill prefix caching`，
并核对 target/GDN 768、draft 384 管理页以及 §2 的算子分派。准备约 1600-token
的 `prefix.txt`，以及 `prefix-mixed.jsonl`，每行用同一模板拼接公共前缀和独立
后缀。至少共享前 1536 个 token ID，长请求总长约 3.6k token。

```bash
curl -fsS http://127.0.0.1:18083/health
python3 scripts/replayssm/validate_sd_serve.py --model dflash310 \
  --warmup-prompt-file "$RESULTS/prefix.txt" --warmup-max-tokens 16 \
  --prompts-jsonl "$RESULTS/prefix-mixed.jsonl" --concurrency 10 --repetitions 2 \
  --min-cached-tokens 1536 --max-tokens 400 --timeout 1200 \
  --output "$RESULTS/replay-prefix-c10.json"
```

1. **冷/热对照** 使用一个独立后缀做 C1，分别在新实例未预热和同前缀预热后运行。
   保存 token IDs、首分叉及 top logprobs。热实例的公共前缀命中应达到 1536。
2. **跨页和状态隔离** 两请求共享热前缀并使用不同后缀，生成到跨过 768-token
   边界。通过 `phase=replayssm_sd` 核对首轮 `reset=1`、两个 ring ID 不同、
   两 rank 三类 status 均为 0。在 conv 换页时，`accepted` 可重置为 1，
   `cursor_accepted` 仍须反映真实提交数。检查抢占重算与槽复用。
3. **双图和混批** 用 §2 日志口径验证热请求进入 FULL 双图，以及与新增 prefill
   混批时调用同一套 Replay Cube 算子。再用由生成段拼出的新请求确认命中
   不超出原 prompt 内最后一个完整对齐边界。
4. **容量** 通过以上检查后，按 §3 同预算比较 grouped+align 和 Replay+align。
   每轮从干净缓存开始，等待一次同样的公共前缀预热完成，之后才计时。记录实际
   cached tokens、有效并发、TTFT、TPOT 和吞吐。

## 5. 192 请求持续补入的配置对照

用 `1a2f927`、同一对卡、同一套 TP2 W8A8 target 和 **实际在用的 DFlash2**
checkpoint。沿用 §2 函数，先验证 K5 的 MNBT 选择，再单独比较 K7。
每组输入约 3.6k token、强制输出 400 token，固定 C64、192 条请求的顺序和 KV
预算。每次重启后用同一公共前缀预热一次。记录命中的 prompt token 数，
并用同一次压测的实际 running 峰值区分图宽变化和容量变化。

| 组 | K | MNBT | B64 capture token 数 | 用途 |
| --- | ---: | ---: | ---: | --- |
| A | 5 | 8192 | 384 | 当前基线 |
| B | 5 | 6144 | 384 | 测短 chunk 对 TTFT、混批 ITL 和整场吞吐的影响 |
| C | 7 | 8192 | 512 | 测增加两个候选是否抵消 verify、draft 和 compact 的额外成本 |

为三组共用一组请求数档位。脚本按 `(K+1) × 请求数` 生成 token 档。
准备 `$RESULTS/additional-config.json`，内容为当前服务完整的
`additional_config` 对象，含 `"replayssm_sd": true`。保留已有 prefill 和
稳态开关，性能测量关掉 `dflash_timing_trace`。固定预算用当前服务的
`--kv-cache-memory-bytes` 原值。以下三条启动命令分别执行。

```bash
export PREFIX_CACHE=1 MAX_SEQS=64 MAX_LEN=4200 TRACE_STEPS=0
export CAPTURE_REQUESTS=1,2,3,4,8,12,16,32,48,54,64
export REPLAY_ADDITIONAL_CONFIG="$(cat "$RESULTS/additional-config.json")"
# KV_CACHE_BYTES 在当前服务的启动配置中取值。
: "${KV_CACHE_BYTES:?set the current per-rank KV cache budget in bytes}"

DRAFT_K=5 MNBT=8192 run_serve replay mix-A --kv-cache-memory-bytes "$KV_CACHE_BYTES"
# DRAFT_K=5 MNBT=6144 run_serve replay mix-B --kv-cache-memory-bytes "$KV_CACHE_BYTES"
# DRAFT_K=7 MNBT=8192 run_serve replay mix-C --kv-cache-memory-bytes "$KV_CACHE_BYTES"
```

K7 先跑小批精度和双图 smoke，再跑 C64。检查 drafter 配置允许 K7，
以及 Replay 启动日志显示 `logical_width=8 physical_width=8`、
`verify=2/tile64 compact=2/tile32 cores=7`。K5 为六位置的 compact v4，
稳态 B64 另外可用 candidate-pairs verify 等专项优化。K7 的 cursor
在每次正数提交后都会达到 flush 条件，需同时记录两档的实际 flush 行数
和 compact 时间。

性能轮按 §3 送同一份 `prompts.jsonl`，只跑 `c=64`，每组使用独立
结果文件名。记录整场时间、输出 tokens/s、TTFT/TPOT/ITL 分位数、实际
running/waiting、抢占、接受长度、per-position 接受率和两 rank 的 FULL
覆盖率。用一条短诊断轮取两张卡同一批的 query/context 长度和 device
时间线，对齐 target 混批、draft、采样和下一轮 target 起点。

K5 平均每轮确认 3.9 token、完整一轮约 430 ms 时，稳态比较用
`T7 / MAL7 < 430 ms / 3.9`。例如 K7 整轮若为 500 ms，平均确认长度
需超过 4.53 token，等价于七个位置的平均接受率超过 50.5%。
最终按 192 请求的整场时间和 TTFT/ITL 选配置。
