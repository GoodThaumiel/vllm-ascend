# Ascend310P3 W8A8 prefill GMM 上机清单

> 当前 310P3 镜像的构建与默认启动方式见 [收束镜像](../dflash_310p_ascendc/IMAGE.md)。 下文的服务环境变量属于早期消融记录，可在提交 `1f172c0` 上复现。

场景为 vLLM / vLLM-Ascend 0.30.0、CANN 9.2.1、torch_npu 2.10.0.post7、Ascend310P3 ×2、Qwen3.6-35B-A3B W8A8 TP2、DFlash K7、2k 输入 / 400 输出。两种 GMM 分别开关，权重 scale 均为 FP32。

| 环境变量 | 缺省值 | 路径 |
| --- | --- | --- |
| `VLLM_ASCEND_310P_PREFILL_GMM1_PREQUANT` | 0 | 设为 1 后对唯一 token 动态量化，按 expert 扩展 INT8 行和 FP32 token scale，使用 epi8 反量化 |
| `VLLM_ASCEND_310P_PREFILL_GMM2_EPI16` | 0 | 设为 1 后将 GMM2 反量化按 16 行向量化 |
| `VLLM_ASCEND_310P_PREFILL_GMM_LIBRARY` | 未设置 | 两条路径的独立 Torch .so 绝对路径 |

分派覆盖 TP2、DP1、无 EP 的目标模型 prefill，top-8、256 experts、hidden size 2048、TP 后 intermediate size 256。按实际送入 MoE 的 token 数，GMM1 在 1024–8192 启用，GMM2 在 128–8192 启用。小批量下 GMM1 的额外分派经实测可能抵消收益，因此低于 1024 token 走原生。纯 decode 走原生 GMM。两条路径均在本 rank 输出 FP16 并复用原生 expert 合并及 TP 归约。扩展在构建时读取 CANN 镜像内的 GMM 算子源码。

## 1. 构建和独立精度

在已有 0.30.0 310P 服务环境中，从仓库根目录执行。需要 CANN Toolkit 与 OPP；无需重编 vLLM-Ascend。

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export GMM_SOURCE="$PWD/experimental/gmm_310p_ascendc"
export GMM_BUILD="$GMM_SOURCE/build-c921"
cmake -S "$GMM_SOURCE" -B "$GMM_BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 -DSOC_VERSION=Ascend310P3
cmake --build "$GMM_BUILD" -j2
export VLLM_ASCEND_310P_PREFILL_GMM_LIBRARY="$GMM_BUILD/libreplayssm_310p_prefill_gmm_torch.so"
readelf -d "$VLLM_ASCEND_310P_PREFILL_GMM_LIBRARY" | grep -E 'NEEDED|RUNPATH'
git rev-parse HEAD
git status --short
python3 -m pip show torch torch-npu vllm vllm-ascend | grep -E '^(Name|Version):'
python3 -c 'import vllm_ascend; print(vllm_ascend.__file__)'
python3 -m unittest tests.ut.replayssm.test_prefill_310_gmm
npu-smi info
```

检查 RUNPATH 包含 `$ORIGIN/lib`，并保留 `build-c921/lib/libreplayssm_310p_prefill_gmm_kernel.so`。在服务启动前分别跑两组。设置 `RESULTS` 为可写的绝对路径。

```bash
mkdir -p "$RESULTS"
for stage in gmm1 gmm2; do
  python3 -m experimental.gmm_310p_ascendc.smoke \
    --library "$VLLM_ASCEND_310P_PREFILL_GMM_LIBRARY" --stage "$stage" \
    --device 0 --tokens 128 513 1024 2048 4001 4096 8192 --iterations 20 \
    --output "$RESULTS/$stage-smoke.json" || break
done
```

每组包含均匀与倾斜 expert 路由。GMM1 的行索引、INT8 行及 FP32 token scale 必须逐元素匹配，输出相对 L2 ≤ 0.01，且全部有限。GMM2 对同一输入须与原生逐元素一致。脚本的 wall p50 包含路由、GMM 和同步，可用来定位变化；服务记录另测。

## 2. 服务精度

使用同一个镜像和卡对，逐个启动 `native`、`gmm1`、`gmm2`、`both`。保持已有 TopK、RMSNorm、WY、H/O、RGDR、DFlash KV 配置和 prefix cache 状态在四轮间一致，记录这些开关的值。使用已有 DFlash K7 双图环境，按 [DFlash LEVEL2](../dflash_310p_ascendc/LEVEL2.md) 配好 draft 库和 KV 设置，并使用同一份 target、draft 权重。

```bash
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ASCEND_310P_DFLASH_STAGE_TRACE=0
export TARGET=/data/models/Qwen3.6-35B-A3B-w8a8
export DRAFT=/data/models/Qwen3.6-35B-A3B-DFlash
SPEC=$(python3 -c 'import json,os; print(json.dumps(dict(method="dflash", model=os.environ["DRAFT"], num_speculative_tokens=7, draft_tensor_parallel_size=2, draft_sample_method="greedy")))')

MODE=both  # 每轮替换为 native / gmm1 / gmm2 / both
case "$MODE" in
  native) GMM1=0; GMM2=0 ;;
  gmm1) GMM1=1; GMM2=0 ;;
  gmm2) GMM1=0; GMM2=1 ;;
  both) GMM1=1; GMM2=1 ;;
esac
VLLM_ASCEND_310P_PREFILL_GMM1_PREQUANT="$GMM1" \
VLLM_ASCEND_310P_PREFILL_GMM2_EPI16="$GMM2" \
vllm serve "$TARGET" --host 127.0.0.1 --port 18083 --served-model-name dflash310 \
  --tensor-parallel-size 2 --dtype float16 --quantization ascend \
  --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 \
  --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 48 \
  --gpu-memory-utilization 0.85 --no-enable-prefix-caching --no-async-scheduling \
  --speculative-config "$SPEC" --language-model-only \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[8,32,64,128,256,384]}' \
  2>&1 | tee "$RESULTS/$MODE-serve.log"
```

从另一终端运行。准备同一份 `prompts.jsonl`，每行 `{"prompt":"…"}`，包含约 2k token 的真实文本、混合长度请求和 128 token 以下短请求。四组均用 greedy 和相同 seed（脚本固定 42）。

```bash
curl -fsS http://127.0.0.1:18083/health
compare=()
if [[ "$MODE" != native ]]; then
  compare=(--compare "$RESULTS/native-correctness.json")
fi
python3 scripts/replayssm/validate_sd_serve.py --model dflash310 \
  --prompts-jsonl "$RESULTS/prompts.jsonl" --concurrency 1 --repetitions 1 \
  --max-tokens 128 --logprobs 5 "${compare[@]}" \
  --output "$RESULTS/$MODE-correctness.json"
grep -E '310P prefill GMM|507014|507015|HCCL|Traceback' "$RESULTS/$MODE-serve.log"
```

确认启用的 GMM 在 TP0 和 TP1 各有一次命中日志。两种 GMM 均为 0 时应无命中日志。验证 GMM2-only 与 native 的输出与 top-5；若 GMM1 先量化的两组出现分叉，记录首分叉及两侧 top-5/margin，并用相同请求重测。确认无系统性偏差、异常终止、NaN 或非法输出后再比较性能。

## 3. Prefill / TTFT

四组同一请求顺序、固定 seed、固定 2048 token 输入。每个服务先完成相同暖机，测 C1 的 2k/1 隔离首 token、C48 的 2k/400 复现业务场景。C48 用 96 请求测两轮，记录实际 running/waiting 与请求失败数。

```bash
for workload in '1 1 8 1' '48 400 96 1' '48 400 96 2'; do
  read -r concurrency output_len count repeat <<< "$workload"
  vllm bench serve --backend vllm --endpoint /v1/completions \
    --host 127.0.0.1 --port 18083 --model "$TARGET" --served-model-name dflash310 \
    --dataset-name random --random-input-len 2048 --random-output-len "$output_len" \
    --random-range-ratio 0 --num-prompts "$count" --max-concurrency "$concurrency" \
    --request-rate inf --seed 42 --temperature 0 --ignore-eos --num-warmups 2 \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,90,99 \
    --save-result --save-detailed --result-dir "$RESULTS" \
    --result-filename "$MODE-c${concurrency}-o${output_len}-r${repeat}.json"
done
```

单独抓一轮相同输入的 profiling。在两个 rank 的同实际 prefill token 数的 forward 中，比较原生 `QuantGroupedMatmulDequant` 和 `replayssm_310p_prefill_gmm1` / `replayssm_310p_prefill_gmm2`，把动态量化、路由映射、扩行和合并的时间也算进 MoE。核对 HCCL 的 TP collective 次数、数据类型和消息字节数。性能结论使用无 profiler 的 TTFT p50/p90/p99、每轮吞吐，以及有 profiler 的 prefill forward 和 MoE 小计。

回传四份服务日志和精度 JSON、各轮 bench JSON、两 rank 的 profiler 汇总、环境和 commit 信息。出现错误时保留第一个失败请求、rank 和堆栈。
