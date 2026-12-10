# 310P3 MNBT 8192 热点消融

目标为 35B-A3B W8A8 TP2 的同工作负载端到端降低 10%。MNBT 8192 是调度
上限，profile 另记录每次 forward 的实际 prefill 行数和 speculative 行数。
用户 profile 中，GMM2、Compute WY、PagedAttention、MatmulWeightNz 累计为
495.63、439.21、302.88、288.59 ms，占所列算子时间的 46.92%。

算子分项合计 3252.93 ms。验收基线按 3200 ms，目标不超过 2880 ms，需回收
320 ms。如果全部来自 GMM2 和 WY，两者按当前耗时加权需缩短 34.2%。
优先做纯算子消融，最终以同输入、无 profiler 的端到端时间验收。累计算子
duration 不能解释跨 rank 或跨 stream 的重叠。

## 1. 第一轮矩阵

使用现有镜像的 CANN 9.2.1、torch_npu 2.10.0.post7、Ascend310P3。合成
数据按单 rank 的 35B TP2 形状，GMM2 为 256 experts、top-8、K256/N2048，
WY 为 8 个 key heads、16 个 value heads、K/V dim128、chunk64。

| 实验 | 独立变量 | 对照 |
| --- | --- | --- |
| GMM2 `reuse-row` | 同一 UB 行完成 amax 和量化，省去第二次 512B GM 输入搬运及其等待 | 固定 INT8 舍入、FP32 token/weight scale、M/N/K tile 和 epi16 |
| GMM2 `epi32` | 反量化对 32 行发出一组 Gather/Cast/Mul/Cast | 固定 Phase X 和 Cube |
| GMM2 `both` | 两个变体组合 | 检查收益能否叠加 |
| WY `gram` | 同一份只读 GM staging 同时作为 K×Kᵀ 的 A/B | 固定 K 轴切片、FP32 累加和 paired W/U 求解 |

GMM2 8192 组最多 65536 展开行，`reuse-row` 省一遍共约 32 MiB 逻辑 GM 读；
缓存命中或 Vector/Scalar 开销会影响回收量。`epi32` 复用 Phase D 已释放的
64 KiB NZ 缓冲，按固定 CANN 布局重算的 Phase X/Phase D 结束位置为
174880/203264 字节，索引表始于 229376。WY 每个 K 轴切片少一次 64×64 FP16
staging 写。两个候选都保持 fused 路径的计算精度约定及生产默认值。

上一轮独立 baseline 的 GMM2 8192 设备 p50 为均匀 11.748 ms、偏斜 11.670 ms；
paired WY 的 8192 同步 wall p50 约 15.4 ms。早期 4001 token 的 GMM2 分阶段
探针用的是逐行尾部，仅用于定位原始瓶颈。首轮复测以本次同卡生成的 baseline 为准。

## 2. 构建、校验和算子计时

从分支根目录执行，设置 `RESULTS` 为可归档路径。首轮用相同卡、镜像和 seed，
各变体单独启动进程，避免重复注册同名 Torch 算子。

```bash
set -e
set +o pipefail
source /usr/local/Ascend/cann-9.2.1/set_env.sh
set -o pipefail
export ASCEND_RT_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=0
export MAX_COMPILE_CORE_NUMBER=1 TE_PARALLEL_COMPILER=1
RESULTS=${RESULTS:-$PWD/mnbt8192-hotspots}
mkdir -p "$RESULTS"
git rev-parse HEAD > "$RESULTS/source-commit.txt"
npu-smi info > "$RESULTS/npu-smi.txt"
python3 -m pip show torch torch-npu vllm vllm-ascend > "$RESULTS/packages.txt"

gmm=experimental/gmm_310p_ascendc
for mode in baseline reuse-row epi32 both; do
  build="$RESULTS/build-gmm-$mode"
  cmake -S "$gmm" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGMM2_ABLATION="$mode"
  cmake --build "$build" -j1
  lib="$build/libreplayssm_310p_prefill_gmm_torch.so"
  sha256sum "$lib" >> "$RESULTS/gmm-sha256.txt"
  python3 -m experimental.gmm_310p_ascendc.smoke --stage gmm2 --library "$lib" \
    --tokens 128 513 6144 8192 --iterations 25 --output "$RESULTS/gmm2-$mode.json"
done

wy=experimental/chunk_gdr_310p_ascendc
for gram in OFF ON; do
  build="$RESULTS/build-wy-gram-$gram"
  cmake -S "$wy" -B "$build" -DCMAKE_BUILD_TYPE=Release -DREPLAYSSM_WY_PAIRED=ON \
    -DREPLAYSSM_WY_GRAM_SINGLE_STAGING="$gram"
  cmake --build "$build" -j1 --target replayssm_310p_compute_wy
  lib="$build/libreplayssm_310p_compute_wy.so"
  sha256sum "$lib" >> "$RESULTS/wy-sha256.txt"
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage wy --library "$lib" \
    --wy-tokens 128 6144 8192 --iterations 25 | tee "$RESULTS/wy-gram-$gram.jsonl"
done
```

GMM2 与本轮原生参考逐元素一致；WY 记录 W/U 的 max abs、relative L2，候选的
误差不应超过 paired baseline。报告设备 p50/p90、预热和每组样本数，另保留 GMM2
含路由的 wall 比较。用 `msprof` 对相同独立命令抓原始 task 记录，拆出 GMM2 本体与
MoE 路由。之前的自定义 kernel profile 有些行仅含 task duration，若 engine 字段为 0，
保留原始 CSV 并用 A/B 差分归因。A/B 取同卡、同路由、同输入的两轮重复；出现设备
异常或精度回归的变体退出性能比较。

WY 完整版通过后，同卡编译三条时间探针。它们分别保留到 Gram、两个右端项
就绪、paired solve 完成。以同 shape 的四条累计曲线求相邻差，末段包含输出写回。
删段会改变流水重叠，差值只作为选择优化点的证据。探针输出未写全，专用于计时。

```bash
for stage in gram rhs solve; do
  build="$RESULTS/build-wy-stage-$stage"
  cmake -S experimental/chunk_gdr_310p_ascendc -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DREPLAYSSM_WY_PAIRED=ON -DREPLAYSSM_WY_STAGE_CUTOFF="$stage"
  cmake --build "$build" -j1 --target replayssm_310p_compute_wy
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage wy --profile-only \
    --library "$build/libreplayssm_310p_compute_wy.so" --wy-tokens 6144 8192 \
    --iterations 25 | tee "$RESULTS/wy-stage-$stage.jsonl"
done
```

## 3. 服务复测与下一轮

- 固定两边的权重、DFlash K、Replay 分派、前缀状态及暖机，先对齐实际 packed
  prefill 行数和输出 token 数。对通过的候选分别在同一次服务 profile 核对算子命中，
  去掉 profiler 后再对比端到端 p50/p90 及输出吞吐。保持基线镜像可独立启动。
- 后续纯算子候选包括 PagedAttention 与 MatmulWeightNz。按实际 shape、padding、
  GDN/全注意力与 draft/target 分类后做同输入对照。
- 目标达成以同一端到端窗口改善至少 10%、输出质量和有效并发通过为准。单层设备
  计时和模型 forward 计时分别报告。

## 4. 第二轮 WY 算子消融

| 实验 | 独立变量 | 对照 |
| --- | --- | --- |
| `keyhead` | 同一核内两个 value heads 各自使用同一份未乘 β 的 FP32 Gram | 同样的 K 切片与 W/U 求解，复用已有 16 KiB UB |
| `columns` | 每八列一次 Gather/Brcb，再按原顺序更新两个 RHS | 保留 FP32 MulAddDst 及 63 次列间依赖，额外 1792 字节索引 UB |
| `combined` | 单 staging、共享 Gram 和批量列系数 | 检查能否叠加 |

在 8192 行、64-token chunk、8 key heads 和 16 value heads 下，按 key
head 分组把每层的 Gram 从 2048 次降到 1024 次。每次 Gram 仍按原来的
K=64 切分。分组至少覆盖所有启动核才启用。列系数的 Gather、Brcb 各从
63 次减到 8 次，求解本身的算术顺序不变。上述次数来自代码，端到端收益以实测为准。
[Ascend C Brcb 参数](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/API/ascendcopapi/atlasascendc_api_07_0089.html)

沿用第 2 节的设备和环境。每个 case 记录五个输出的原始字节哈希。
先跑下表四组，第一轮的 `wy-gram-ON.jsonl` 仍用于单 staging 的独立对照。

```bash
for mode in baseline keyhead columns combined; do
  staging=OFF
  keyhead=OFF
  columns=OFF
  case "$mode" in
    keyhead) keyhead=ON ;;
    columns) columns=ON ;;
    combined) staging=ON; keyhead=ON; columns=ON ;;
  esac
  build="$RESULTS/build-wy-round2-$mode"
  cmake -S experimental/chunk_gdr_310p_ascendc -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DREPLAYSSM_WY_PAIRED=ON -DREPLAYSSM_WY_GRAM_SINGLE_STAGING="$staging" \
    -DREPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD="$keyhead" -DREPLAYSSM_WY_BATCH_SOLVE_COLUMNS="$columns"
  cmake --build "$build" -j1 --target replayssm_310p_compute_wy
  lib="$build/libreplayssm_310p_compute_wy.so"
  sha256sum "$lib" >> "$RESULTS/wy-round2-sha256.txt"
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage wy --library "$lib" \
    --wy-tokens 128 6144 8192 --iterations 25 --fingerprint | tee "$RESULTS/wy-round2-$mode.jsonl"
done

python3 - "$RESULTS" <<'PY'
import json
import sys
from pathlib import Path

def fingerprints(mode):
    path = Path(sys.argv[1]) / f"wy-round2-{mode}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{"batch":')]
    assert [row["tokens"] for row in rows] == [128, 6144, 8192], path
    return [row["output_sha256"] for row in rows]

expected = fingerprints("baseline")
for mode in ("keyhead", "columns", "combined"):
    assert fingerprints(mode) == expected, f"output mismatch: {mode}"
PY
```

进入服务对照前，对通过哈希比对的变体使用同一库运行 `--stage chunk`，
核对带不规则序列长度的实际 chunk GDN 输出和 checkpoint。

## 5. 第二轮 GMM2 动态量化消融

`quant8` 将同一 expert 的最多八行 K256 激活一起搬入 UB。对每半行
用 WholeReduceMax 得到最大值，按行拼成 amax。归约后只做一次 V→S，
按原公式算出八个 FP32 scale；广播、量化和后续三次 Cast 都在 UB 中批处理。
GMM2 仍使用原 CANN INT8 取整顺序、FP32 token/weight scale 和 FP16 输出，
并沿用原有 Cube、NZ→ND 和写回布局。`quant8-epi32` 再叠加第一轮的
32 行反量化变体。 [Ascend C WholeReduceMax](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0079.html)

满 M128 tile 的 FP16 输入搬运从两遍逐行的 256 次变为 16 次，逻辑读取
量由 128 KiB 降为 64 KiB。和 `reuse-row` 相比，逻辑读取量相同，区别
是搬运粒度和同步频率。以 `quant8` 对 `reuse-row` 隔离批量化收益，
以 `quant8-epi32` 对 `both` 核对两项组合。尾部只读有效行，再补齐 L1
的 16 行对齐，原生 Cube 参数不变。第 10 节记录八行路径的 UB 分配修订。

```bash
gmm=experimental/gmm_310p_ascendc
for mode in quant8 quant8-epi32; do
  build="$RESULTS/build-gmm-$mode"
  cmake -S "$gmm" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGMM2_ABLATION="$mode"
  cmake --build "$build" -j1
  lib="$build/libreplayssm_310p_prefill_gmm_torch.so"
  sha256sum "$lib" >> "$RESULTS/gmm-sha256.txt"
  python3 -m experimental.gmm_310p_ascendc.smoke --stage gmm2 --library "$lib" \
    --tokens 128 513 --quant-edge-cases --output "$RESULTS/gmm2-$mode-edge.json"
  python3 -m experimental.gmm_310p_ascendc.smoke --stage gmm2 --library "$lib" \
    --tokens 128 513 6144 8192 --iterations 25 --output "$RESULTS/gmm2-$mode.json"
done
```

普通输入与新增的零行、极小行和取整边界都按原生输出零容差比较。
若边界用例失败，使用第 2 节生成的 baseline 库对同一输入复测，区分偏差
来自新量化路径还是原生对照。保留两种路由的 NPU Event 结果和 msprof，
设备收益待同卡实测。

## 6. GMM2 分段计时

按同一设备、seed 和路由分别测 `quant`、`cube`、`layout` 和 `full`。
每个截断点保留前面的步骤、相同的 tiling 和权重格式。

| 截断点 | 累计工作 |
| --- | --- |
| `quant` | FP16 原始激活搬运、amax、INT8 量化、激活写 L1 |
| `cube` | 上述步骤、权重与 scale 加载、Cube 计算 |
| `layout` | 上述步骤、VDEQ16 和 NZ→ND |
| `full` | 上述步骤、逐 token scale 和结果写回 GM |

沿用第 2 节环境。先用第 2、5 节的 `full` 构建做原生零容差检查并取得
完整版的 p50/p90，再跑下列截断。每次用独立 Python 进程加载一个库。
探针库的 GMM2 入口仅计时，返回 `None`，报告带 `timing_only=true`。
`vllm serve` 仅使用 `full` 构建。

```bash
gmm=experimental/gmm_310p_ascendc
for mode in baseline quant8 quant8-epi32; do
  for stage in quant cube layout; do
    build="$RESULTS/build-gmm-$mode-$stage"
    cmake -S "$gmm" -B "$build" -DCMAKE_BUILD_TYPE=Release \
      -DGMM2_ABLATION="$mode" -DGMM2_CUTOFF="$stage"
    cmake --build "$build" -j1
    lib="$build/libreplayssm_310p_prefill_gmm_torch.so"
    sha256sum "$lib" >> "$RESULTS/gmm-sha256.txt"
    python3 -m experimental.gmm_310p_ascendc.smoke --stage gmm2 --library "$lib" \
      --gmm2-cutoff "$stage" --tokens 128 513 6144 8192 --iterations 25 \
      --output "$RESULTS/gmm2-$mode-$stage.json"
  done
done
```

在相同 token 数、路由和变体下，用相邻累计时间相减，估计各阶段的开销。
不同截断会改变 Cube、Vector 与搬运的重叠。差值用于定位热点，同时结合
msprof 原始 task 时间和完整版 A/B 判断收益。优先对比 8192 行的
`baseline/full`、`quant8/full` 和 `quant8-epi32/full`。若只有
`quant` 缩短而 `full` 接近，继续拆反量化与 GM 写回。

## 7. GMM2 反量化与布局转换合并

此前 4001 token 单算子探针测得 GMM2 的 NZ→ND 累计差值为 0.132–0.207 ms，
逐行 FP32 scale 段为 2.742–2.751 ms。这组数据早于当前批量反量化版本，
用作定位依据。新候选 `fused-epi` 直接在 VDEQ16 的 NZ 输出里做 FP32
逐 token scale，最后用跨步 Cast 写到 ND。保留每次 VDEQ16 的权重 scale、
FP32 乘法、最终 FP16 舍入和 GM 写回。 [Ascend C Cast](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0073.html)

每 128×256 tile 处理四个列组为一批，NZ→ND 由原来独立的 FP16 重排
并入 FP32→FP16 Cast。每 tile 的 token scale 只 Gather 一遍。FP32
workspace 和 scale 共用上一列组已释放的 64 KiB 输出缓冲，最多使用
40 KiB。满 tile 省去 64 KiB 的 FP16 ND 写入和随后的 64 KiB 读取，
实际设备收益取决于跨步 Cast 和流水。

`fused-epi` 与 `baseline` 比，`quant8-fused-epi` 与 `quant8`、
`quant8-epi32` 比。沿用第 2 节环境，以第 5 节相同参数，把循环中的
变体换成 `fused-epi quant8-fused-epi`。四组对照均重跑
`--quant-edge-cases`，现在包括极小权重 scale 和可能的 FP16 次正规值。
若极小值输入失配，先定位原有 FP16 重排和新 Cast 对次正规值的处理。
`full` 零容差检查通过后再比较 p50/p90。需要进一步归因时，沿用第 6 节
的 `cube` 截断比较尾部累计差；合并路径没有独立的 `layout` 截断。

## 8. MNBT 8192 服务 A/B 验收

单算子精度通过后，用同一源码 commit 的 `baseline/full` GMM2、paired WY
作为对照。固定原始 8192 profile 对应的模型、DFlash K、TP2、prefix 状态、
并发、输入、输出长度和暖机流程。分别启动服务，只更换完整构建的 GMM、WY
库。各取一轮 trace 确认两 TP rank 的内核命中、packed prefill 行数、
speculative 行数和 forward 次数。正式计时时关闭 profiler 和诊断。

下面的函数保留当前镜像的二进制扩展，并覆盖为当前 HEAD 的源码，接收
第 2–7 节已经构建好的两个算子目录。服务日志应显示对应 runtime 的库。

```bash
PKG=$(python3 -c 'from importlib.util import find_spec; print(next(iter(find_spec("vllm_ascend").submodule_search_locations)))')
stage_runtime() {
  local runtime="$RESULTS/runtime-$1" gmm_build=$2 wy_build=$3 conv_build=${4:-}
  mkdir "$runtime"
  cp -aL "$PKG" "$runtime/vllm_ascend"
  git archive HEAD vllm_ascend | tar -xf - -C "$runtime"
  local bundle="$runtime/vllm_ascend/_310p/_operator_libs"
  mkdir -p "$bundle/lib"
  local build binding kernel stem
  for stem in libreplayssm_310p_prefill_gmm libreplayssm_310p_compute_wy libprefill_310p_conv; do
    if [[ "$stem" == libreplayssm_310p_prefill_gmm ]]; then
      build=$gmm_build
      binding="${stem}_torch.so"
    elif [[ "$stem" == libprefill_310p_conv ]]; then
      [[ -n "$conv_build" ]] || continue
      build=$conv_build
      binding="$stem.so"
    else
      build=$wy_build
      binding="$stem.so"
    fi
    kernel="$build/lib/${stem}_kernel.so"
    [[ -f "$kernel" ]] || kernel="$build/${stem}_kernel.so"
    install -m 755 "$kernel" "$bundle/lib/${stem}_kernel.so"
    install -m 755 "$build/$binding" "$bundle/$binding"
  done
}
stage_runtime baseline "$RESULTS/build-gmm-baseline" "$RESULTS/build-wy-round2-baseline"
stage_runtime candidate "${GMM_FULL_BUILD:?select a passed GMM build}" "${WY_FULL_BUILD:?select a passed WY build}"
```

若把 Conv1d 加入同一次服务 A/B，分别给两次 `stage_runtime` 添加
第四个参数，指向通过精度的 Conv1d 对照与候选构建。其它组件跟随
各自对应的 GMM/WY 配对。

在启动 A/B 前，比对两个 staged runtime 的实际导入路径、legacy
H/O 注册和 ACLNN 符号。检查绑定和 kernel 的进程映射，并保存 GMM2、
WY 完整库的 SHA256。
服务 trace 仍负责确认算子真正命中。

```bash
for side in baseline candidate; do
  runtime="$RESULTS/runtime-$side"
  PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}" \
    python3 scripts/replayssm/check_mnbt8192_runtime.py --package "$runtime/vllm_ascend" \
    --output "$RESULTS/runtime-$side.json"
done
```

Conv1d 参与对照时，两次检查都加 `--check-conv`。

`SERVE_CONFIG` 为同一启动脚本，设置 `--max-num-batched-tokens 8192`。
`PROMPTS`、`PROMPT_COUNT`、`CONCURRENCY`、`OUTPUT_TOKENS` 使用原负载的值。
每轮启动后检查健康，执行原有暖机。交换 A/B 顺序，按原负载的冷或热状态
重置前缀。原负载使用限速或指定到达分布时，设置对应的
`REQUEST_RATE` 和 `BURSTINESS`。归档 detailed JSON 和服务日志。

```bash
# 服务 shell。SIDE 为 baseline 或 candidate。
PYTHONPATH="$RESULTS/runtime-$SIDE${PYTHONPATH:+:$PYTHONPATH}" bash "$SERVE_CONFIG"
```

```bash
# 客户端 shell。SIDE 与服务一致，ROUND 为轮次。
bundle="$RESULTS/runtime-$SIDE/vllm_ascend/_310p/_operator_libs"
bundle_digest() { sha256sum "$@" | cut -d ' ' -f 1 | sha256sum | cut -d ' ' -f 1; }
conv_metadata=()
if [[ "${INCLUDE_CONV:-0}" == 1 ]]; then
  conv_digest=$(bundle_digest "$bundle/libprefill_310p_conv.so" "$bundle/lib/libprefill_310p_conv_kernel.so")
  conv_metadata+=("conv_bundle_sha256=$conv_digest")
fi
curl -fsS http://127.0.0.1:18083/health
vllm bench serve --backend vllm --host 127.0.0.1 --port 18083 \
  --model dflash310 --tokenizer "$TARGET" --endpoint /v1/completions \
  --dataset-name custom --dataset-path "$PROMPTS" --skip-chat-template \
  --custom-output-len "$OUTPUT_TOKENS" --ignore-eos --temperature 0 --seed 42 \
  --num-prompts "$PROMPT_COUNT" --max-concurrency "$CONCURRENCY" \
  --request-rate "${REQUEST_RATE:-inf}" --burstiness "${BURSTINESS:-1}" \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --save-result --save-detailed --result-dir "$RESULTS" --result-filename "$SIDE-$ROUND.json" \
  --metadata mnbt=8192 "source_commit=$(git rev-parse HEAD)" \
    "server_config_sha256=$(sha256sum "$SERVE_CONFIG" | cut -d ' ' -f 1)" \
    "dataset_sha256=$(sha256sum "$PROMPTS" | cut -d ' ' -f 1)" \
    "gmm_bundle_sha256=$(bundle_digest "$bundle/libreplayssm_310p_prefill_gmm_torch.so" "$bundle/lib/libreplayssm_310p_prefill_gmm_kernel.so")" \
    "wy_bundle_sha256=$(bundle_digest "$bundle/libreplayssm_310p_compute_wy.so" "$bundle/lib/libreplayssm_310p_compute_wy_kernel.so")" \
    "${conv_metadata[@]}"
```

Conv1d 参与对照时，两个客户端命令都设置 `INCLUDE_CONV=1`，并将
记录的 bundle SHA256 同两份前置检查 JSON 核对。

两侧把各自前置检查的 `native_operator_bundle_sha256` 加入
`--metadata`。它记录实际加载的原生 C++ binding 和 legacy
H/O 使用的 `libcust_opapi.so`。A/B 比较要求这份共享
bundle 在所有轮次一致。

Q RMSNorm 或路由元数据参与对照时，两侧均在前置检查加上
`--check-optional-prefill`。从返回的 JSON 将
`qnorm_bundle_sha256` 和 `moe_route_bundle_sha256` 加到客户端
`--metadata`，基线未安装的库记录为 `absent`。另外显式记录
`prefill_attn_q_norm=0|1` 和 `prefill_moe_route_metadata=0|1`，
具体值取服务实际使用的 `additional_config`。从完整镜像运行时，
将上述检查的 `--package` 和客户端哈希计算目录换成镜像内的
实际包路径。

Hidden RMSNorm 参与对照时，从两侧前置检查 JSON 各读取
`hidden_norm_bundle_sha256`，添加到对应客户端的 `--metadata`。
基线没有该库时记录 `hidden_norm_bundle_sha256=absent`。
在两 rank 的设备 trace 中核对候选
`prefill_310p_hidden_norm` 和 `prefill_310p_hidden_norm_residual`
的实际调用。

GDN 门控参与对照时，用同一前置检查获取两侧的
`gated_norm_bundle_sha256` 并写入客户端 `--metadata`，
未安装的库记录为 `absent`。候选的 target prefill trace
应在两 rank 出现 `prefill_310p_gated_norm`，同时记录
前后相邻的 RMSNorm、Slice、SiLU 和 Mul。确认 decode
及 draft 的 trace 中仍走各自原有入口。

批量客户端窗口用 `--metric window`，逐请求 p50 用
`--metric request`。当原始 3200 ms 来自设备任务和时，客户端
加 `--paired-only`，使用同负载的原生实测作为 10% 对照。
脚本校验逐请求 token 数、实际完成数、输出文本和库哈希，报告
各对时延以及中位改善。服务端内核命中和实际调度由两 rank
trace 核对。`--metric compute` 仍同时验收 2880 ms 设备目标
和相对 10%。

```bash
python3 scripts/replayssm/compare_mnbt8192_ab.py --metric window --paired-only \
  --pair "$RESULTS/baseline-1.json" "$RESULTS/candidate-1.json" \
  --pair "$RESULTS/baseline-2.json" "$RESULTS/candidate-2.json" \
  --output "$RESULTS/e2e-ab.json"
```

## 9. WY 跳过尾块的 padding 求解

每个序列对齐到 64 行。padding 的 K、V、β、G 为零，W/U 尾部的 RHS 为零，
有效行的三角求解只依赖前面的有效行。因此可减少尾块中 W/U 扫过的列数
和目标行数。算子保留完整的 Q/K/W/U 布局和累计 G，后续 H/O 算子仍然
看到原对齐长度。优化只改变 paired solve。全长块或超过 512 块时走完整
求解。每核有效行数表最多占 2 KiB UB，通过一次对齐的 MTE2 搬入。

一个有效行数为 `r` 的尾块，W/U 各自的目标行更新量从 2016 降到
`r*(r-1)/2`。例如 32 行时为 496。模型收益取决于实际 workload 的
尾块数量和长度，全对齐合成输入用于检验回归。

```bash
for trim in OFF ON; do
  build="$RESULTS/build-wy-trim-$trim"
  cmake -S experimental/chunk_gdr_310p_ascendc -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DREPLAYSSM_WY_PAIRED=ON -DREPLAYSSM_WY_TRIM_PADDED_SOLVE="$trim"
  cmake --build "$build" -j1 --target replayssm_310p_compute_wy
  lib="$build/libreplayssm_310p_compute_wy.so"
  sha256sum "$lib" >> "$RESULTS/wy-trim-sha256.txt"
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage wy --library "$lib" \
    --wy-tokens 128 6144 8192 --iterations 25 --fingerprint | tee "$RESULTS/wy-trim-$trim-full.jsonl"
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage wy --library "$lib" \
    --wy-tokens 128 6144 8192 --iterations 25 --fingerprint --padded-tails | tee "$RESULTS/wy-trim-$trim-padded.jsonl"
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage chunk --library "$lib"
done
```

分别逐位比较两组指纹；再核对 irregular chunk GDN 输出和 checkpoint。
记录两类输入的 p50/p90。带 padding 的合成输入每 256 行放一个尾块，
尾块有效行在 1、16、33、63 之间循环。服务 trace 提供实际尾块分布，
合成用例的改善不能直接换算为端到端收益。

## 10. GMM2 的 Brcb 边界与 16 行消融

在 `1856afe` 上，单独的 `quant8` 在偏斜路由及量化边界用例中出现错行。
定长 expert 探针覆盖 4、8、9、10 和 128 行，首先出错的是每个 16 行
组内下标为 8 的行。单独检查该路径的 amax、scale 和取整中间值逐元素
一致。原 16 行反量化索引表的后 8 行位于 UB 最后 8 KiB，与 CCN 310P
资料列出的 Brcb 保留空间重叠。合并尾部仅用索引表开头的 8 KiB，本轮
合成用例逐元素通过。

批量量化构建把反量化索引表移出该保留区，并复用已经释放的 FP16 和 FP32
扇区保存 Cast 中间值。八行批的量化工作区为 16736 字节，16 行批为
33472 字节。沿用固定 GMM2 tile M128/N256/K256 时，原生 Phase D 区域上界
为 203264 字节。八行加 epi32 的工作区从 204448 开始，十六行加合并尾部
从 204096 开始。`quant16-fused-epi` 只改变每次量化的行数，和修复后的
`quant8-fused-epi` 配对。GMM1、scale dtype 和基线构建选项保持原样。

同一张 310P3、CANN 9.2.1、torch_npu 2.10.0.post7，8192 合成输入行，
W8A8 单 rank、256 experts、top8，五次预热、25 次采样。下表来自
`1856afe`，两列依次为均匀和偏斜路由，单位 ms。

| 构建 | 设备 p50 | 设备 p90 | 与 CANN 原生比对 |
| --- | ---: | ---: | --- |
| `baseline` | 11.706 / 11.642 | 11.747 / 11.669 | 逐元素一致 |
| `fused-epi` | 9.011 / 9.008 | 9.091 / 9.054 | 逐元素一致 |
| `quant8-fused-epi` | 4.678 / 4.493 | 4.687 / 4.530 | 逐元素一致 |
| `quant8`、`quant8-epi32` | — | — | 精度失败 |

本轮按第 5、7 节命令重测 `quant8`、`quant8-epi32`、`quant8-fused-epi`
和 `quant16-fused-epi`，先跑 128/513 行的边界比对，再跑 128/6144/8192
行的两种路由。保留同卡 `baseline` 和两个完整组合的 p50、p90。要区分
批量量化与 Cube 开销，可对通过的完整构建另跑第 6 节 `quant` 和 `cube`
截断。16 行版只有在边界与普通输入都逐元素一致时才参与性能比较。

## 11. WY 搬运消融

同一张 310P3 的 paired WY 单 rank 探针在 8192 行测得下列设备 Event
时延。五次预热、25 次采样，输出指纹对基线一致。全对齐用例和人为插入
序列尾块的用例分别计量。

| 构建 | 8192 行 p50 / p90，ms |
| --- | ---: |
| 全对齐 baseline | 15.376 / 15.497 |
| 列系数八列成批 | 15.381 / 15.503 |
| 按 key head 共享 Gram | 14.717 / 14.869 |
| 单 staging、共享 Gram、批量列系数 | 14.630 / 14.852 |
| 全对齐 trim | 15.509 / 15.890 |
| 合成尾块 baseline | 15.467 / 15.621 |
| 合成尾块 trim | 15.465 / 15.530 |

以下两项以共享 Gram 的组合版为基线。开 `LOAD_K_ONCE` 后，K128 输入
的一次 256B 跨步搬运替代两次 128B 跨步搬运，原来的两片 FP32 Cast
和 Gram 累加顺序保留。开 `OVERLAP_OUTPUT_CAST` 后，U 输出使用已经
释放的 halfLocal，V 在 MTE3 搬 W 时转换 U。W/U 仍按各自 V→MTE3
事件写出，并在下次 MTE2 修改 UB 前完成写回。两项均复用原有 UB 容量。

```bash
wy=experimental/chunk_gdr_310p_ascendc
for mode in baseline load-k overlap-out both; do
  load=OFF overlap=OFF
  case "$mode" in
    load-k) load=ON ;;
    overlap-out) overlap=ON ;;
    both) load=ON; overlap=ON ;;
  esac
  build="$RESULTS/build-wy-io-$mode"
  cmake -S "$wy" -B "$build" -DCMAKE_BUILD_TYPE=Release -DREPLAYSSM_WY_PAIRED=ON \
    -DREPLAYSSM_WY_GRAM_SINGLE_STAGING=ON -DREPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD=ON \
    -DREPLAYSSM_WY_BATCH_SOLVE_COLUMNS=ON -DREPLAYSSM_WY_LOAD_K_ONCE="$load" \
    -DREPLAYSSM_WY_OVERLAP_OUTPUT_CAST="$overlap"
  cmake --build "$build" -j1 --target replayssm_310p_compute_wy
  lib="$build/libreplayssm_310p_compute_wy.so"
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage wy --library "$lib" \
    --wy-tokens 128 6144 8192 --iterations 25 --fingerprint | tee "$RESULTS/wy-io-$mode.jsonl"
done
```

通过第 4 节的五输出指纹比对后，对最快候选跑 `--stage chunk`，核对
有不规则长度的服务入口及最后 checkpoint。

## 12. 8192 行的合成单层 GDN

使用相同的 FP16 输入和非零初始 checkpoint，分别加载 paired 对照和
通过 WY 指纹对比的候选。长度 3601/3599/992 合计 8192，WY 按 64 行
对齐后为 8320 行。先走完整 chunk GDN 正确性检查，再计同一入口的
同步 wall。计时包括输入归一化、padding、WY、H/O 和输出裁切，关闭
诊断 hooks，不在中间阶段插入同步。初始化及 CPU 比对在计时窗口外。
带计时的用例保留全部输出和 checkpoint 检查，不保留各参考路径的
中间张量快照。独立的短 smoke 仍会输出分阶段精度。

从只读源码挂载运行时，将当前目录切换到可写的结果目录，保留源码目录在
`PYTHONPATH`。CANN 9.2.1 首次运行 RMSNorm 会在当前目录下写入
`kernel_meta`，只读工作目录会在初始化阶段中断。
探针与 310P worker 一样关闭 JIT 编译，并在计时报告中记录实际 H/O
入口。用 `--require-legacy-ho` 对齐已启用 legacy H/O 的服务 profile。
该模式先检验 legacy H/O 对 CPU WY 和独立 CPU chunk reference 的精度，
直接比较两份 WY 库时不调用 `*Vllm` H/O。默认 smoke 仍检验该回退路径。

```bash
for mode in baseline candidate; do
  case "$mode" in
    baseline) lib="$WY_BASELINE_LIB" ;;
    candidate) lib="$WY_CANDIDATE_LIB" ;;
  esac
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage chunk --library "$lib" --require-legacy-ho \
    --chunk-lengths 3601 3599 992 --chunk-iterations 25 | tee "$RESULTS/gdn-chunk-$mode.jsonl"
done
```

比较 `chunk_wall_p50_ms`、`chunk_wall_p90_ms` 和两边 CPU reference
的输出及 checkpoint 误差。核对两组 `output_sha256` 完全一致，再比较时延。
这组覆盖真实服务使用的单层 GDN 入口和
合成 packed 输入。模型、DFlash 调度、MoE 及 TP2 通信由第 8 节验证。

## 13. GMM2 合并尾部的列面板与 scale 复用

以通过零容差的 `quant16-fused-epi` 为基线。M128/N256 在一次列块
里有 16 个 NZ 列组。`panel7` 将每轮 FP32 转换的列组从 4 增至 7，
满列块由 4 次批处理减至 3 次。最大 7×128×16 个 FP32 元素加
8 KiB scale，正好装入已有 64 KiB 工作缓冲。每次 bulk Cast 的
最大 repeat 为 224。

`scale` 用索引表未读的后 8 KiB 保留展开后的 FP32 逐行系数。
每个 M tile 的第一个列块更新该区域，其余 7 个列块复用同样的系数。
Brcb 保留区和量化工作区的边界保持原位。`panel7-scale` 叠加两项。
四种构建都保持 INT8 取整顺序、权重和 token scale 的数据类型及输出布局。

用第 5 节的边界和普通路由命令，依次替换为
`quant16-fused-epi`、`quant16-fused-epi-panel7`、
`quant16-fused-epi-scale`、`quant16-fused-epi-panel7-scale`。
在相同卡上先确认 128/513 边界及 128/6144/8192 普通案例均与原生
逐元素一致，再比较设备 p50/p90。若只有 8192 获益，同时单列 6144
及部分 expert tile 的变化。

## 14. WY 复用展开的 beta

在 paired WY 的 K128 路径，原实现给两片 K、Gram 和 U 各展开一次
beta。新构建在读入 beta 后展开一次，并保存在尚未使用的 `storeBuf_`。
系数占 2 KiB，最后一个读取者是 U 的缩放。W/U 写回从求解结束后
开始，同一任务无需增加 UB 容量。W 的 `exp(g)` 之展开和 FP32
乘法次序保持原样。

沿用第 11 节的共享 Gram 组合基线，分别用
`-DREPLAYSSM_WY_REUSE_BETA_BROADCAST=OFF` 和 `ON` 构建。先在
128/6144/8192 行比对五个输出指纹，再报告 6144/8192 行的 NPU
Event p50/p90。若设备计时有稳定收益，再沿第 12 节测试 8192 行
合成单层 GDN。

## 15. Prefill Conv1d 的行 tile

8192 行的 tile32 设备剖析中，Vector ratio 约 0.885–0.887。48/64
行消融只增大单次向量任务，降低 tile 循环和 PIPE_ALL 的次数，保留
FP32 MulAddDst、SiLU 及 FP16 状态。显式 UB 分配分别为 104.5、
152.5、200.5 KiB。64 行的 SiLU 由 CANN 按原 repeat 上限分段。
运行时入口名称沿用 `conv_tile32`，用构建参数区分三组结果。

```bash
conv=experimental/chunk_gdr_310p_ascendc
for rows in 32 48 64; do
  build="$RESULTS/build-conv-$rows"
  cmake -S "$conv" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DREPLAYSSM_BUILD_PREFILL_CONV=ON -DREPLAYSSM_CONV_TILE_ROWS="$rows"
  cmake --build "$build" -j1 --target prefill_310p_conv
  python3 -m experimental.chunk_gdr_310p_ascendc.smoke_prefill --stage conv \
    --library "$build/libprefill_310p_conv.so" --iterations 25 \
    --conv-lengths 1 2 3 31 32 33 47 48 49 63 64 65 \
    --conv-lengths 2048 2048 2048 --conv-lengths 2048 2048 2048 2048 \
    --conv-lengths 3601 3599 992 | tee "$RESULTS/conv-rows-$rows.jsonl"
done
```

先比对原生的输出与整份状态，再比较同卡 NPU Event 的 p50/p90。
每次调用前的状态重置在计时之外。尾块、短序列和冷暖状态混合均
参与比对。单算子时延只用于筛选端到端候选。

对 48 和 64 行分别开 `-DREPLAYSSM_CONV_PREFETCH=ON`，与同样行数的
默认构建对比。原生 V310 逐 token 预取的思路用于相邻行 tile。
当前 tile 的 MTE2 数据就绪后，另一半 UB 开始接收下一 tile 的输入和
三行 halo。当前计算仍读原 UB，原有 tile 尾 `PIPE_ALL` 保证下一次
迭代读取前的数据就绪。最后一块写回当前输入尾部的三行，冷暖状态
和 FP32 运算顺序保持一致。

每个变体只增加一个 FP16 输入缓冲，48/64 行的显式 UB 占用增至
178/234 KiB。两种行数各执行上一组的四个精度用例，记录同卡 p50/p90。

## 16. 单 rank 完整 MoE 路径

使用 310P 的 selected-softmax TopK 和现有路由前动态量化。从固定的
router logits 起，覆盖 TopK、路由、GMM1、SwiGLU、GMM2 和 token
unpermute。保持 GMM1 原样，对比服务 A/B 的 epi16 GMM2 与
16 行量化、融合尾部和 scale 复用组合。几何为 256 experts、top8、
TP2 单 rank 的 D2048/I256、FP32 权重 scale。

```bash
for job in baseline-1 candidate-1 candidate-2 baseline-2; do
  case "$job" in
    baseline-*) build="$ARTIFACTS/build-gmm-baseline" ;;
    candidate-*) build="$ARTIFACTS/build-gmm-quant16-fused-epi-scale" ;;
  esac
  python3 -m experimental.gmm_310p_ascendc.bench_moe_chain \
    --library "$build/libreplayssm_310p_prefill_gmm_torch.so" \
    --rows 6144 8192 --warmup 5 --repeats 25 --output "$RESULTS/moe-$job.json"
done
```

每个进程先验证选中专家与预设分布逐位一致，再在同一份 SwiGLU
输出上用 CANN 原生 GMM2 验证合并后的结果。对照两个库的输出 SHA256
和 p50/p90。单算子 Event 与整条 MoE 流的 Event、同步 wall 分别记录。
该探针不含模型 gate 投影、shared expert、TP 归约或服务调度。

## 17. 带公共前缀的 target SplitFuse

按 Qwen3.6-35B-A3B 配置的 TP2 单 rank，使用 8 个 query heads、
1 个 KV head 和 head dim 256。310P 对 head dim 与物理页大小的
乘积限制为 16384，当前 runner 给 target 组选 64-token 物理页。
服务的 768-token 前缀对齐是管理页尺寸。 [Qwen 模型配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/blob/main/config.json)

两种 mask 使用相同 FP16 Q/K/V、共享的 1536-token 前缀及非连续
物理页。覆盖短边界、纯 8192 行 prefill 和含四个 8-token verify
请求的混合 8192 行，取每条请求首尾及中间位置与 FP32 CPU 参考
比对。所有输出元素都检查有限性。两组 mask 均在计时前构建。

```bash
for mask in compressed explicit; do
  python3 -m experimental.dflash_310p_ascendc.bench_target_attention \
    --mask "$mask" --page 64 --measure-mask-build --output "$RESULTS/target-attn-$mask-64.json"
done
```

此处 compressed 对应 target 生产路径的 SplitFuse v2，explicit
对应同一 causal 语义的 SplitFuse v1。DFlash drafter 的显式滑窗和
非因果 mask 另用 LEVEL1 验证。

## 18. Target QKVZ 在线转 NZ

Qwen 35B-A3B TP2 的 FP16 GDN 输入投影，单 rank 输入为 M×2048，
权重为 6144×2048 NZ。Ascend310P3，CANN 9.2.1，torch
2.10.0+cpu 和 torch_npu 2.10.0.post7，JIT compile 关闭。
8192 行的原生 ND 路径与在线转 NZ 路径输出逐位一致，返回 ND。

| 8192 行单 rank 路径 | 上板任务 p50 |
| --- | ---: |
| ND 激活 / NZ 权重的 MatMulWeightNz | 7.641 ms |
| 在线转 NZ 的输入 TransData | 0.573 ms |
| 双 NZ 输入的 MatMul2/v2 | 4.106 ms |
| 双 NZ 路径的输出转回 ND | 1.642 ms |
| 自研 FP32 内核，原条带写回 | 6.706 ms |
| 自研 FP32 内核，整行写回 | 5.928 ms |

自研两行只计计算内核。原生在线转 NZ 的三个任务累计约 6.32 ms，
独立同步 wall 的 p50 为 6.426 ms，对照为 7.804 ms。msprof 的
Cube、Vector、MTE 的计数在这些记录里为零，不能用来定量解释各单元。
30 层均命中 8192 行时，按同步 wall 外推约省 41 ms。真实通常还要
核对每批行数、显存峰值和调度。

用当前镜像中的 Python 依赖运行下列命令，检查服务使用的
`AscendUnquantizedLinearMethod` 入口。它通过合成的 6144/7680/8192
行输入比对输出、调用分派、时延和 PyTorch allocator 的峰值。

```bash
python3 -m experimental.qkv_matmul_310p_ascendc.probe_dispatch \
  --device 0 --warmup 5 --repeats 25 --output "$RESULTS/qkvz-dispatch.json"
```

服务开关为 `--additional-config '{"prefill_qkvz_nz":true}'`，
合并到现有 JSON 中。开关默认关闭，仅覆盖 310P3 的 FP16 target
prefill 或含 prefill 的 mixed batch，且行数在 6144–8192 之间并能
被 16 整除。开关无需重编 `.so`。decode 图、draft、形状或布局不符
的调用保留原有分派。

对照用第 8 节的相同 runtime 和服务脚本，通过脚本参数分别传入
布尔值 `false` 和 `true`。客户端在第 8 节的 `--metadata` 增加
`prefill_qkvz_nz=0` 和 `prefill_qkvz_nz=1`。先用相同三库隔离这个
改动，再与三库候选联合做最终 A/B。核对两 rank 的输入
`TransData → MatMul2/v2 → TransData`、实际行数和 warmup 后的
显存可用量。两次使用同一数据、预热、prefix 状态和调度参数。

该入口已在 310P3 单卡验证。5 次预热、25 次同步墙钟取样，三个
形状的 FP16 输出逐位一致。无上下文、decode、draft 和模拟 capture
检查未触发转换。

| 行数 | 原生 p50/p90 | 转 NZ p50/p90 | allocator 峰值变化 |
| ---: | ---: | ---: | ---: |
| 6144 | 6.040 / 6.147 ms | 5.605 / 5.694 ms | 72 → 168 MiB |
| 7680 | 6.783 / 6.852 ms | 5.832 / 5.896 ms | 90 → 210 MiB |
| 8192 | 7.896 / 8.031 ms | 6.416 / 6.874 ms | 96 → 224 MiB |

8192 行多出的约 128 MiB 包含 32 MiB NZ 激活和 96 MiB NZ
中间结果。这是单次调用的 PyTorch allocator 峰值差。服务 A/B
需额外记录每 rank 的 profiling/dummy run 峰值、KV 定容和实际
running/waiting，确认显存余量足够且吞吐没有受并发变化影响。

## 19. 变长 GDN prefill 的一次拼接

对照先逐序列补齐到 64，再分别把 Q/K/V/g/beta 拼成整批。候选把
原有有效区间与共享零尾直接交给每种输入的一次拼接。整批已经对齐时
使用原 token 区间。两条分派共用输出区间、padded offsets、归一化、
WY 和 legacy H/O。另测提前 padding 再归一化，以及把逐段输出裁切
换成一次 Gather。

310P3 / CANN 9.2.1 / torch_npu 2.10.0.post7 的 TP2 单 rank
合成输入，Q/K 为 8 个 head，V 为 16 个 head，D128。5 次预热，
15 次取样，正序加逆序各一轮。下表为两轮同步 wall p50 的中位数。
每路五个输入、完整单层输出及最终 checkpoint 都逐位比对。

| 场景 | 有效/物理 token | 输入准备 baseline → flat cat | 单层 GDN baseline → flat cat |
| --- | ---: | ---: | ---: |
| 3 段，部分对齐 | 8192 / 8320 | 4.094 → 2.302 ms | 24.280 → 22.471 ms |
| 3 段，奇数 token | 8191 / 8320 | 4.848 → 2.704 ms | 24.927 → 23.065 ms |
| 4 段全对齐 | 8192 / 8192 | 2.235 → 1.225 ms | 22.324 → 21.541 ms |
| 10 段混合长短 | 8192 / 8576 | 7.820 → 2.431 ms | 28.761 → 23.588 ms |

10 段的输入准备少 5.389 ms，一次单层 GDN 少 5.173 ms。按 30 层
做同形状的算术外推约 155 ms，收益随分段和 padding 变化。提前
归一化、输出 Gather 及其组合在不同形状上有正负变化。服务候选目前
仅包含一次拼接，保留现有归一化和输出裁切。

```bash
python3 -m experimental.chunk_gdr_310p_ascendc.bench_gdn_packing \
  --library "$WY_FULL_BUILD/libreplayssm_310p_compute_wy.so" \
  --warmup 5 --repeats 20 --output "$RESULTS/gdn-packing.json"
```

服务用 `--additional-config '{"prefill_gdn_flat_cat":true}'`，合并
到现有配置。开关默认关闭，只在 310P eager prefill 分派，依照第 8
节保持其他算子库和开关匹配。客户端将该开关记录为
`--metadata prefill_gdn_flat_cat=0` 或 `prefill_gdn_flat_cat=1`。
核对两 rank 的 GDN 变长分段、ConcatD 次数、显存峰值及实际调度，
再与 GMM/WY/Conv 的候选组合验证。

在实际 chunk 入口传入开关复测，5 次预热、20 次取样。各轮
仍逐位比对五个输入、输出和 checkpoint。额外补测 64 段输入，
长度 65/191 交错，有效 8192 行，物理 10240 行。

| 场景 | 输入准备 baseline → flat cat | 单层 GDN baseline → flat cat |
| --- | ---: | ---: |
| 3 段，部分对齐 | 3.942 → 2.321 ms | 24.124 → 22.571 ms |
| 3 段，奇数 token | 4.277 → 2.693 ms | 24.528 → 22.972 ms |
| 4 段全对齐 | 2.206 → 1.219 ms | 22.327 → 21.551 ms |
| 10 段混合长短 | 7.493 → 2.428 ms | 28.464 → 23.652 ms |
| 64 段合成压力 | 48.624 → 6.905 ms | 73.637 → 34.337 ms |

64 段数据用于确认大量小序列拼接的上限。端到端验收以实际
调度产生的分段及两 rank 的服务数据为准。

## 20. 单 rank 的 GDN 到 routed MoE 联合代理

按第 8 节 stage 两个 runtime，并用第四个参数加入对应的 Conv1d 库。
两个 runtime 执行同一份
`experimental.dflash_310p_ascendc.bench_prefill_layer`。同一条流
串接输入 RMSNorm、QKVZ/BA、Conv1d、GDN gate、WY 和 legacy H/O、
checkpoint 写回、输出投影及 routed MoE。输入、权重和路由 logits
为固定种子的合成张量。两种 expert 分布使用相同 top-8 规模。
每次测量前在计时外重置 Conv 和 SSM state。核对运行时加载的算子库
SHA256，保存完整 residual 输出、两种 state、checkpoint 及路由
的 SHA256，同时记录完整链路的同步墙钟和 allocator 峰值。

```bash
for job in baseline-1 candidate-1 candidate-2 baseline-2; do
  side="${job%-*}"
  runtime="$RESULTS/runtime-$side"
  case "$job" in
    baseline-*) modes=(baseline) ;;
    candidate-1) modes=(baseline flat flat_nz) ;;
    candidate-2) modes=(flat_nz flat baseline) ;;
  esac
  PYTHONPATH="$runtime:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    python3 -m experimental.dflash_310p_ascendc.bench_prefill_layer \
    --package "$runtime/vllm_ascend" --modes "${modes[@]}" --warmup 5 --repeats 20 \
    --output "$RESULTS/prefill-layer-$job.json"
done
```

`baseline` 在每个进程中使用其已加载的三库，QKVZ 从 ND 进入，
GDN 走原 padding。候选 runtime 的 `flat` 增加一次拼接，`flat_nz`
再增加在线 NZ。每组对比 `case.lengths`、`case.routing` 和相应
fingerprints。该探针模拟一个 GDN 层的 TP2 rank，包含专家本地算子，
不含 10 层全注意力、shared experts、TP 通信、draft/verify 和服务
调度。输出可用于筛选组合，服务验收仍使用第 8 节的原始负载。

310P3 / CANN 9.2.1 / torch_npu 2.10.0.post7，8192 有效行，
ABBA 两轮，每轮 5 次预热、20 次同步墙钟。表中是两轮 p50 的中位数，
百分比按各轮的 baseline/candidate 配对计算。

| 切分 / 专家分布 | 原三库 | 候选三库 | 加一次拼接 | 再加在线 NZ | 完整组合改善 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 段 / 均匀 | 74.200 ms | 65.451 ms | 63.434 ms | 61.900 ms | 16.58% |
| 3 段 / 偏斜 | 72.957 ms | 64.219 ms | 62.279 ms | 60.941 ms | 16.47% |
| 10 段 / 均匀 | 79.788 ms | 70.934 ms | 64.665 ms | 63.408 ms | 20.52% |
| 10 段 / 偏斜 | 78.570 ms | 69.635 ms | 63.364 ms | 62.001 ms | 21.08% |

24 组跨库对照的五类指纹一致。调用内 allocator 峰值约
836–839 MiB，加入在线 NZ 的完整链路未观察到相应的峰值增加。
服务侧仍需检查 profiler 定容及实际并发。

按第 8 节进行 TP2 服务 A/B 时，baseline 使用原三库及默认关，
完整候选使用新三库并在现有 `additional_config` 中合并
`{"prefill_gdn_flat_cat":true,"prefill_qkvz_nz":true}`。正式
计时的 JSON 记录对应的两个开关值和三组库指纹。若实际批次的
QKVZ 不命中指定行数，trace 中应记录由哪些形状构成。

## 21. 原始 3200 ms 工程口径

原始表的各算子耗时合计约 3253 ms。若 3200 ms 指的是一次
target prefill forward 的设备任务累计，使用本节的 `compute`
口径。另在关闭 profiler 后用第 8 节测客户端指标，分别归档。

在 baseline 和 candidate 各抓同负载 trace。开启现有的
`VLLM_ASCEND_310P_DFLASH_STAGE_TRACE`，将值设为覆盖待选
forward 的调度步数。两 rank 的 `target_input_begin` 记录
`query_lens`、`remaining_prompt_lens` 和 `draft_lens`。
结合 `target_forward_begin` 的 mode/token descriptor 及
profile 中已有的 `forward` 范围，选定相同组成的 prefill/mixed
forward。输出 scheduler 有效 query 长度，按批内顺序填入下面
的清单。纯 decode 不进入这组计算口径。

抓 trace 的单独一轮可设置 `VLLM_CUSTOM_SCOPES_FOR_PROFILING=1`，
使用 MRv1 的 `forward` profiler scope。按前向顺序和 rank，
用 `VLLM_ASCEND_310P_DFLASH_STAGE_TRACE` 的
`target_input_begin` 中的 `query_lens`、`remaining_prompt_lens`
及 `draft_lens` 核对实际调度。只记录覆盖采样窗口的
step 数。正式客户端 A/B 关闭 profiler 和阶段日志。

对每个 forward，在设备时间线中选取目标算子的完整边界。下面的
`start_us`、`end_us` 用各 rank 的 CSV 时间坐标，保留完整精度。
`trace` 可指向 msprof 的 `op_summary.csv` 或 torch_npu profiler 的
`kernel_details.csv`。两个 rank 可以引用同一个 CSV 中不同的
`device_id`，或者引用各自导出的 CSV。各设备窗口的 `operators`
保存实际算子名称、任务数和耗时合计，核对候选的 WY、GMM 和
直接写回 Q/K/V 等路径是否命中。
从后续采样和 drafter 开始之前结束窗口，带形状及 operator hit 的
trace 连同 JSON 一起归档。

```json
{
  "windows": [
    {
      "prefill_query_lens": [3601, 3599, 960],
      "verify_query_lens": [8, 8, 8, 8],
      "decode_tokens": 0,
      "ranks": {
        "0": {"trace": "op_summary.csv", "device_id": 0, "start_us": "rank0 start", "end_us": "rank0 end"},
        "1": {"trace": "op_summary.csv", "device_id": 1, "start_us": "rank1 start", "end_us": "rank1 end"}
      }
    }
  ]
}
```

地址和时间是示意值。若原报告来自单 rank，`--rank-policy` 使用
同一个 rank。若原报告以两 rank 中较大值为准，使用
`--rank-policy max_rank`。设备任务 `Task Duration` 逐条累加，
可能包含重叠。每个 rank 的首尾 `device_span_ms` 独立留存，
两 rank 的时长不做求和。

```bash
python3 scripts/replayssm/collect_mnbt8192_compute.py \
  --bench "$RESULTS/baseline-1.json" --windows "$RESULTS/baseline-windows-1.json" \
  --rank-policy rank0 --output "$RESULTS/baseline-compute-1.json"
python3 scripts/replayssm/collect_mnbt8192_compute.py \
  --bench "$RESULTS/candidate-1.json" --windows "$RESULTS/candidate-windows-1.json" \
  --rank-policy rank0 --output "$RESULTS/candidate-compute-1.json"
python3 scripts/replayssm/compare_mnbt8192_ab.py --metric compute \
  --pair "$RESULTS/baseline-compute-1.json" "$RESULTS/candidate-compute-1.json" \
  --output "$RESULTS/compute-ab.json"
```

分析检查配对的 rank 口径、实际调度形状和请求输出。任务跨边界或窗口
相互重叠时报错。该结果的 scope 是 `target_forward_device_task_sum`，
客户端墙钟和整次请求的结果分别按 `window` 和 `request` 报告。

## 22. QKVZ 行对齐与补一行的消融

Ascend310P3 / CANN 9.2.1 / torch_npu 2.10.0.post7，使用同一
FP16 [M,2048] 激活与 NZ [6144,2048] 权重。在 6144–8192 的
13 个 M 上比较原生 ND 与在线 NZ；全部输出逐位一致。8191 行
原生 ND 为 5.594 ms，在线 NZ 为 6.093 ms。8177 和 8184 行的
在线 NZ 也慢约 16% 和 11%。保留非 16 倍数行的 ND 分派。

对齐 M 另外补一行零到原生 ND 输入，投影后裁掉最后一行。六组
均与原生输出逐位一致。每路 5 次预热、25 次同步墙钟，取正序和
逆序两轮 p50 的中位数。峰值指一次调用的额外 allocator 分配。

| M | ND | 在线 NZ | 补一行 ND | 峰值 ND / NZ / 补一行 |
| ---: | ---: | ---: | ---: | ---: |
| 6144 | 5.891 ms | 5.424 ms | 4.528 ms | 72 / 168 / 120 MiB |
| 7168 | 6.823 ms | 4.883 ms | 12.562 ms | 84 / 196 / 140 MiB |
| 7680 | 6.713 ms | 5.641 ms | 6.116 ms | 90 / 210 / 150 MiB |
| 8000 | 6.932 ms | 5.781 ms | 7.262 ms | 94 / 219 / 157 MiB |
| 8176 | 7.594 ms | 5.933 ms | 6.157 ms | 96 / 224 / 160 MiB |
| 8192 | 7.976 ms | 6.477 ms | 6.006 ms | 96 / 224 / 160 MiB |

```bash
python3 -m experimental.qkv_matmul_310p_ascendc.bench_native_tails \
  --output "$RESULTS/qkvz-tails.json"
python3 -m experimental.qkv_matmul_310p_ascendc.bench_native_tails \
  --rows 6144 7168 7680 8000 8176 8192 --pad-row --output "$RESULTS/qkvz-pad-row.json"
python3 -m experimental.qkv_matmul_310p_ascendc.probe_dispatch \
  --pad-row --output "$RESULTS/qkvz-pad-row-dispatch.json"
```

`additional_config.prefill_qkvz_pad_row` 是默认关闭的候选开关。
既有 6144 和 8192 行的 FP16 QKVZ 投影可以补一行。7552、7600 和
7616 也可补一行，条件是 TP2 target 同批含 prefill 和投机 verify
且 GDN metadata 的实际 token 数匹配投影行数。投影输出保留原逻辑
token 数。同时启用 `prefill_qkvz_nz` 时，满足补行条件的形状优先，
其余形状按原 NZ 开关判定。8000 行沿用原分派。
服务 A/B 追加 `--metadata prefill_qkvz_pad_row=0` 或
`prefill_qkvz_pad_row=1`。需要将两种 QKVZ 选择放进同一代理时，
第 20 节的候选进程可分别测 `flat_nz`、`flat_pad`。

实际 linear 入口复测也通过，6144 行 6.082→4.578 ms，
8192 行 7.891→5.954 ms。均输出原有形状、FP16 ND，逐元素一致。
无 forward context、纯 decode、draft、模拟 capture 和 7168 行
均未调用补行。分别复跑在线 NZ 的既有三种形状，通过原有检查。

复测混合批投影与 8000 行对照时，使用同一个单 rank FP16 ND/NZ
linear 入口，无需重编算子库。

```bash
python3 -m experimental.qkv_matmul_310p_ascendc.probe_dispatch \
  --pad-row --shape 7552 7600 7616 8000 \
  --output "$RESULTS/qkvz-mixed-pad-row-dispatch.json"
```

用同一候选三库、同一进程，按
`--modes flat_nz flat_pad flat_pad flat_nz --warmup 5 --repeats 20`
复测第 20 节四个 8192 行用例。补一行的完整链路 p50 比在线
NZ 低 0.36–0.69 ms，峰值差约 0.01 MiB，且五类指纹与原基线
一致。

| 切分 / 专家分布 | 在线 NZ | 补一行 ND |
| --- | ---: | ---: |
| 3 段 / 均匀 | 61.759 ms | 61.398 ms |
| 3 段 / 偏斜 | 60.354 ms | 59.814 ms |
| 10 段 / 均匀 | 62.958 ms | 62.271 ms |
| 10 段 / 偏斜 | 61.713 ms | 61.098 ms |

## 23. Mixed prefill GDN 索引读写

两个操作单独测试。checkpoint 读取仍从 cache gather 到独立张量，
冷启动页用 broadcast `masked_fill_` 清零。写回把 spec 和 prefill
输出散回原 batch 行，对受控布局使用现有 `index_copy_`。
候选只匹配 310P3 FP16 16 heads / dim128 的连续输出布局。对 argsort
切出来的有偏移索引重新分配存储，并转换成 INT64。源张量和输出
的逻辑形状保持不变。

```bash
python3 -m experimental.chunk_gdr_310p_ascendc.bench_prefill_index \
  --output "$RESULTS/prefill-index.json"
for mode in baseline guarded_index_copy; do
  msprof --output="$RESULTS/prefill-index-$mode" --ai-core=on --task-time=l0 --aicore-shape=on \
    --application="python3 -m experimental.chunk_gdr_310p_ascendc.bench_prefill_index --profile-merge $mode --output $RESULTS/prefill-index-prof-$mode.json"
done
```

在 Ascend310P3 / CANN 9.2.1 / torch_npu 2.10.0.post7 上，
5 次预热、20 次同步 wall。state 模拟 TP2 单 rank 的 16×128×128
FP16 checkpoint，冷暖比例 1:1，覆盖连续及间隔页，冷页写入 NaN
后检验全部清零。写回探针逐位核对完整输出及前后围栏。总行数
包括实际 spec 行，INT32/INT64 各测一组。下表为实际入口 INT64
的 p50，包含对有偏移索引重新分配。

| Mixed 总行 | spec 行 | 两次 IndexPut | 受控 ScatterUpdate |
| ---: | ---: | ---: | ---: |
| 4096 | 96 | 2.527 ms | 0.810 ms |
| 6144 | 128 | 3.470 ms | 1.065 ms |
| 8191 | 128 | 4.351 ms | 1.355 ms |
| 8192 | 256 | 4.414 ms | 1.341 ms |

B16、B32、B64 的 checkpoint 清零改动在连续和间隔页上分别节省
约 0.08–0.12 ms。B4 的样本波动较明显。把两次 IndexPut 拼成一次
通常增加完整输出复制，无稳定收益。

可选开关 `additional_config.prefill_gdn_index_ops` 默认关闭，
仅作用于 310P 有实际 prefill、未捕获的 batch。沿用第 8、21 节
验证服务时，在客户端填写 `--metadata prefill_gdn_index_ops=0` 或
`prefill_gdn_index_ops=1`。重点检查实际混合批次中的 token 分区和
两 rank 的 IndexPut/ScatterUpdate，单纯 prefill 无 spec 行时只
涉及 checkpoint 初始状态读取。

8192/256 的 INT64 二次 profile 各有 21 次 writeback。msprof 中
spec、prefill 两个 IndexPut 的任务 p50 为 0.422、3.788 ms。
候选分别出现 0.034、1.027 ms 的 ScatterUpdate，以及约 3 µs
的索引 TensorMove。所有数据分区和围栏仍通过，profile 任务
耗时与同步 wall 分别记录。

### 真实 310P GDN core 的混合批次对照

使用 `8194b6a` 的 GDN 分派和候选算子库，110 卡 0，
Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、torch_npu
2.10.0.post7。合成 35B-A3B TP2 单 rank 的 FP16 QKVZ
视图，调用实际 `_forward_core`。DFlash K7、align 缓存和
grouped RGDR，8192 总行中有 4 个 prefill 请求和 4 或 48
个 verify 请求，accepted length 在 1–8 内变化。
prefill/verify 区间交错，三条 prefill 有已有状态，另一条冷启动。
两侧只切换 `prefill_gdn_index_ops`。A/B/B/A 每轮预热 4 次，
同步 wall 取样 12 次，缓存重置在计时外。
两组逐位匹配输出、全量 conv 与 SSM backing，并检查两个未写入槽。

| Prefill 行数 | Verify 请求 / 行数 | IndexPut (ms) | IndexCopy (ms) | 降幅 |
| ---: | ---: | ---: | ---: | ---: |
| 8160 | 4 / 32 | 33.804 | 29.906 | 11.53% |
| 7808 | 48 / 384 | 35.240 | 31.748 | 9.91% |

单 forward trace 中两次 IndexPut 合计约 4.335 ms，
改用 IndexCopy 后三次 ScatterUpdate 合计约 1.08 ms，
其中包括一处双方都有的 checkpoint 写回。两组全部任务和
分别由 32.454→29.148 ms、34.198→30.952 ms。
八次 IndexSelect 仍约 2.65 ms。候选服务复测可启用该
配置并记录碰到 mixed prefill 的频率和两 rank 的设备时间。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_mixed_gdn \
  --package "$PACKAGE" --device 0 --warmup 4 --repeats 12 \
  --trace "$RESULTS/mixed-gdn-trace" --output "$RESULTS/mixed-gdn.jsonl"
```

## 24. GDN 输出端 gated RMSNorm 融合消融

基线依次调用原生 RMSNorm、SiLU 和乘法。GDN 的 gate 来自 QKVZ
投影切片，先展开 head 时需要复制有行间距的 view。候选用 32B 对齐的
步进搬运，从投影 view 直接取 gate，单核独占每个 64 行输出 tile。
RMS 归约在 FP32 UB 完成。两种实验分别在相乘前将 RMSNorm 和 SiLU
结果转成 FP16，或让中间结果保持 FP32。`--diagnose` 把 FP16 实验的
两个中间结果写回，单独检验归一化、激活及最后的乘法。

```bash
cmake -S experimental/chunk_gdr_310p_ascendc -B /tmp/310p-gated-norm \
  -DCMAKE_BUILD_TYPE=Release -DREPLAYSSM_BUILD_PREFILL_GATED_NORM=ON
cmake --build /tmp/310p-gated-norm --target prefill_310p_gated_norm -j 1
python3 -m experimental.chunk_gdr_310p_ascendc.bench_gated_norm \
  --library /tmp/310p-gated-norm/libprefill_310p_gated_norm.so \
  --tokens 5 6144 8192 --diagnose --output "$RESULTS/gated-norm.json"
```

形状来自 35B-A3B TP2 单 rank 的 16 个 value head、head dim128。
合成 FP16 输入、权重和 gate，packed view 的 token stride 为 6144
元素，offset 为 4096 元素。测量使用单张 Ascend310P3、CANN 9.2.1、
torch_npu 2.10.0.post7，8 次预热后交错计时 30 次。JSON 同时包含
NPU Event 与同步 wall 时延，数学参考在 CPU FP32 计算。误差统计
包含逐位差异、幅值下降计数及超过 `atol=2^-12, rtol=2^-8` 的元素数。
这些是算子代理，没有服务的权重、请求调度、MTP 或 ring flush。

首轮 FP16 中间结果实验的 Event p50 如下，单位 ms。

| token 行 | gate | 原生链路 | 融合候选 |
| ---: | --- | ---: | ---: |
| 6144 | dense | 1.992 | 1.410 |
| 6144 | packed | 2.359 | 1.420 |
| 8192 | dense | 2.581 | 1.838 |
| 8192 | packed | 3.165 | 1.870 |

首轮 max abs 为 0.03125–0.046875，相对 L2 为 0.001256–0.001259，
约 78% 元素与原生链路存在逐位差异。8192 packed 有 7 个元素超出
混合容差。两路服务入口继续使用原生链路。

第二轮加入中间值探针和 FP32 中间结果版本。5、6144 两种长度的
两个布局均显示 SiLU 逐位等于原生，最终乘法逐位等于对应两个中间
值的乘积。偏差始于 RMSNorm，FP32 中间结果仍有约 0.00123 的
相对 L2（相对只在最后 Cast 的 CPU 数学参考）。该轮 8192 用例在
容器宿主侧内存限额触发 OOM 后中止。第三轮把 CPU reference 分块，
并增加使用原始 `mean(x²)+eps` 进行两次 Newton 修正的 `Rsqrt` 消融。

第三轮同输入 Event p50，单位 ms。

| token 行 | gate | 原生链路 | FP16 中间值 | FP32 中间值 | FP16 + 两次 Rsqrt 修正 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 6144 | dense | 1.990 | 1.402 | 1.374 | 1.441 |
| 6144 | packed | 2.374 | 1.415 | 1.389 | 1.465 |
| 8192 | dense | 2.617 | 1.826 | 1.801 | 1.891 |
| 8192 | packed | 3.097 | 1.851 | 1.816 | 1.915 |

修正版在 8192 packed 相对原生的 L2 为 6.27e-6，905/16,777,216
个元素逐位不同，max abs 为 0.00390625。六组修正版输出对数学参考
均无元素超出混合容差。修正前后只改变 reciprocal square root 的
精度，保留原生链路的两次 FP16 中间舍入。这将主要误差定位到近似
`Rsqrt`，也解释了为何把中间值改成 FP32 无法消除误差。

可用已有的 GDN→MoE 单层代理检查这组运算在当前三库候选中的耗时。
按原生、融合、融合、原生的顺序重复两次对照。比较输出误差，且
逐位核对 conv state、checkpoint、GDN state 和 MoE 路由索引。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_prefill_layer \
  --package "$PACKAGE" --modes flat_pad flat_pad_gated flat_pad_gated flat_pad \
  --gated-norm-library /tmp/310p-gated-norm/libprefill_310p_gated_norm.so \
  --warmup 5 --repeats 16 --output "$RESULTS/gated-layer.json"
```

8192 的三段/十段 × balanced/skewed 四组中，融合输出本身的相对
L2 为 5.20e-6–6.14e-6，packed gate 与显式展平后的 dense gate
逐位一致。经过输出投影和 MoE 后，整层相对 L2 为 0.00103–0.00108，
约 1.83%–2.04% 的元素超出混合容差。缓存和路由指纹逐位一致。
按同模式两次 p50 取均值，完整融合可省 0.76–0.83 ms/层，但该
组报告为 `FAILED`。`flat_pad_gate_only` 消融使用原生 RMSNorm，
只把 gate 的步进读取、SiLU 和 FP16 乘法放进一次 kernel。该
模式的整层输出和缓存、路由都要求逐位一致。把上述命令中的
`flat_pad_gated` 换成 `flat_pad_gate_only` 即可测这条路径。

8192 的 gate-only 单算子代理两种布局均与原生链路逐位一致。
packed 的 Event p50 从 3.066 降到 2.221 ms（−27.6%），其中原生
RMSNorm 仍计入时延。dense 从 2.570 降到 2.218 ms（−13.7%）。

同样的四组 8192 单层代理也通过逐位校验。每档 5 次预热和
16 次同步 wall 计时，表中对同模式的两次 p50 求均值，单位 ms。

| prefill 分段数 | MoE 路由 | 当前链路 | gate-only | 节省 |
| ---: | --- | ---: | ---: | ---: |
| 3 | balanced | 61.526 | 61.011 | 0.514 |
| 3 | skewed | 60.234 | 59.738 | 0.495 |
| 10 | balanced | 62.520 | 62.104 | 0.415 |
| 10 | skewed | 61.523 | 61.006 | 0.517 |

gate-only 目前仅通过显式实验入口构建和分派。真实 TP2 服务还需
确认原始 gate view 的命中、输出一致性以及配对 prefill forward 耗时。

## 25. 组合构建与 TP2 代理

`Dockerfile.310p-dflash` 支持 `PREFILL_OP_PROFILE=baseline` 与
`mnbt8192`。默认仍为 `baseline`。从同一源码构建对照层后，候选只
重编这三组 prefill 绑定和 kernel，从对照原样继承 DFlash prepare
与 RGDR。候选使用 `quant16-fused-epi-scale` GMM2、四个 WY 优化
（单 GM staging、共享 Gram、批量列系数、复用 beta），以及 tile64
Conv1d。沿用生产 GMM1、legacy H/O 和 FP32 scale。镜像安装方式与
已验证的 `$ORIGIN/lib` 一致。

使用实际服务复测时，对照镜像保留默认参数，候选可以先只比较三库，再
把 `prefill_gdn_flat_cat`、`prefill_qkvz_pad_row` 与
`prefill_gdn_index_ops` 加入原有 `additional_config`。第 8 节的库
哈希和第 21 节的两 rank trace 都应记录。第 24 节的 gate-only 尚未
进入生产分派。

无真实权重时，可以在两张可见的 310P3 上运行同一个合成单层两次。
每个 rank 有自己的投影/专家参数及本地缓存，输入 residual 相同。
输出投影和专家 unpermute 后分别做真实 FP16 HCCL all-reduce。
状态重置和同步起跑 barrier 在计时之外。报告保留每个 rank 的逐次
同步 wall 样本。对同索引取两 rank 的最大值，然后计算 p50/p90。

```bash
# 在两个镜像内各跑一次，分别替换 SIDE、PACKAGE 和 MODE。
# baseline 使用 baseline，candidate 使用 flat_pad。
torchrun --standalone --nproc-per-node=2 -m experimental.dflash_310p_ascendc.bench_prefill_layer \
  --tp2 --package "$PACKAGE" --modes "$MODE" --warmup 5 --repeats 16 \
  --output "$RESULTS/layer-$SIDE.json"
```

每轮输出 `layer-$SIDE.rank0.json` 和 `layer-$SIDE.rank1.json`。配对时
核对每个 rank 的库指纹、分段、路由、最终输出、checkpoint 和两个 cache
指纹。两 rank 规约后的层输出也应逐位一致。该代理覆盖 GDN→routed MoE
和两次 TP 通信。最终 10% 判定仍需原始负载的真实 TP2 服务窗口。

当前板上两套构建已通过，DFlash 和 RGDR 的四个文件逐字节一致，实际
加载的三组库也与各自 bundle 哈希一致。双 rank 最小探针中，两卡正常
枚举且普通 32 B `aclrtMalloc` 成功，但 `torch.distributed` 的
communicator 初始化报告 32 B NPU 内存申请失败。独立调用 CANN 的
`HcclCommInitAll` 返回 `HCCL_E_INTERNAL`。本轮无双 rank 耗时结果。

使用同一组新构建产物回测单 rank。固定 8192 行、合成 TP2 分片、
FP16 activations、W8A8 routed MoE。在同一张 310P3、CANN 9.2.1、
torch_npu 2.10.0.post7 上按 A/B/B/A 执行，每档预热 4 次、计时 16 次。
对照模式 `baseline`，候选模式 `flat_pad`（三库、一次变长拼接、QKVZ pad）。
四组输出、缓存、checkpoint 和 MoE 路由指纹均与各自对照一致。

| prefill 分段数 | MoE 路由 | 对照 p50 (ms) | 候选 p50 (ms) | 配对改善 |
| ---: | --- | ---: | ---: | ---: |
| 3 | balanced | 73.871 | 61.210 | 17.14% |
| 3 | skewed | 72.657 | 59.999 | 17.42% |
| 10 | balanced | 78.566 | 62.341 | 20.65% |
| 10 | skewed | 77.364 | 61.453 | 20.57% |

## 26. Target SplitFuse 的 query 分段

保留 compressed v2 和 64-token KV 物理页。一个长 query 被描述成
若干个最多 64-token 的逻辑段。每段重复引用原请求的 block table
行，设备端 context 长度减去该段之后的 query 行数。ATB 的右对齐
causal mask 因此仍对应原 token 的绝对位置。Q/K/V 和输出都沿用原
存储、原顺序。构建完成的描述只在当前 eager forward 内复用。

`additional_config.prefill_splitfuse_query_split` 默认关闭。候选只在
310P3、compressed FP16、8Q/1KV、head dim256、64-token 物理页的
target causal prefill 或混合批次生效。真实 query 数需在 4096–8192，
对需要切的请求要求 cached prefix 按 64 对齐。8-token verify 行
原样保留。draft、纯 verify、纯 decode、capture 或不满足约束的批次
使用已有分派。该改动无需新算子库。

```bash
python3 -m experimental.dflash_310p_ascendc.bench_target_attention \
  --mask compressed --page 64 --dispatch \
  --cases prefix4096 prefix6144 prefix8192 ragged8192 mixed8192 mixed52_8192 \
  --warmup 4 --repeats 16 --output "$RESULTS/target-splitfuse-dispatch.json"
```

先在单 rank 模拟 4096/6144/8192 输入，对照独立 FP32 CPU attention
抽查各请求，同时将新旧完整输出逐位比对。`cold` 每次重建分段描述，
`warm` 模拟同一次 forward 内后续的 attention 层。生产 A/B 候选将
`{"prefill_splitfuse_query_split":true}` 合并进原 `additional_config`，
正式计时 JSON 在 `--metadata` 记录两边的 `prefill_splitfuse_query_split=0/1`。

首轮在 Ascend310P3、CANN 9.2.1、torch_npu 2.10.0.post7 上遍历
64/128/256/512/1024 的 query 段长。三种 8192 形状均逐位相等，
64 段的算子 Event p50 最低。原生入口模测中，以下为该方案的设备
Event p50，单位 ms，另含 6144 与 4 prefill + 48 verify 的用例。

| 用例 | 原生 | 同 forward 复用分段 | 每次重建分段 |
| --- | ---: | ---: | ---: |
| 6144 | 19.778 | 17.304 | 17.944 |
| 8192 均匀 | 30.182 | 25.427 | 26.038 |
| 8192 不均匀 | 33.735 | 25.637 | 26.287 |
| 8192 混合 4+4 | 30.612 | 25.214 | 25.839 |
| 8192 混合 4+48 | 38.727 | 29.695 | 30.413 |

首次未对齐前缀诊断中，原生 compressed v2 与数学参考相差最高约
0.004，强制分段也改变了部分原生输出。生产守卫保留该输入的原生
行为。该证据来自单 rank 算子入口，真实 TP2 forward 的命中率与
端到端变化仍须按第 8、21 节核对。

最终守卫复测使用 `7831169` 的探针修复。在 Ascend310P3、CANN
9.2.1、torch_npu 2.10.0.post7 上，六组常规用例均与原生逐位一致。
下表为同卡复测 device p50，常规用例预热 4 次、计时 16 次，
8192 奇数长度用例独立预热 2 次、计时 8 次。

| 用例 | 原生 (ms) | 复用分段 (ms) | 首次构建 (ms) |
| --- | ---: | ---: | ---: |
| 4096 对齐前缀 | 13.269 | 11.577 | 12.117 |
| 6144 对齐前缀 | 19.761 | 17.268 | 17.876 |
| 8192 均匀 | 30.155 | 25.445 | 26.006 |
| 8192 不均匀 | 33.721 | 25.655 | 26.368 |
| 8192 混合 4+4 | 30.667 | 25.223 | 25.841 |
| 8192 混合 4+48 | 38.727 | 29.734 | 30.383 |
| 8192 奇数 query 长度 | 30.175 | 25.408 | 26.039 |

4+48 场景保留 48 个八 token verify 段。该组 CPU 抽查最大绝对
误差为 0.001114，在原探针容差内，分段与未分段完整输出相同。
4096 非对齐前缀负例命中 `unaligned_prefix`，开关两侧的完整输出
逐位一致。该负例的原生结果与 CPU 参考最多相差 0.004059，
独立参考检查仍记录 FAILED。

## 27. 四层混合 prefill 组合对照

在第 25 节的 GDN → routed MoE 代理基础上，顺序执行三层 GDN 和
一层 target 全注意力。各层输出传入下一层，GDN 按层保留独立的
conv/SSM 状态。全注意力使用 8Q/1KV、head dim256、64-token
NZ 物理页和 1536-token 预填充前缀。测量包含合成 QKV 投影、
Q/K RMSNorm、真实 310P KV 写入、SplitFuse、gate 和 MoE。用
合成投影模拟已施加位置变换的激活。代理使用合成权重，复用投影和
专家参数，固定路由分布，不执行 draft 或拒绝采样。

在同一台机器使用第 25 节的 paired bundle，保持工作区代码一致，
按 A/B/C/C/B/A 交错执行。每轮分别设置 `$PACKAGE`、`$MODE`、
`$TAG` 和 Bash 数组 `options`。以下是单 rank 命令。

| 组 | 构建产物 | MODE | options |
| --- | --- | --- | --- |
| A | baseline | baseline | `options=()` |
| B | mnbt8192 | flat_pad | `options=(--reference "$RESULTS/hybrid-A.json")` |
| C | 与 B 相同 | flat_pad | `options=(--split-attention --reference "$RESULTS/hybrid-B.json")` |

```bash
python3 -m experimental.dflash_310p_ascendc.bench_prefill_layer \
  --package "$PACKAGE" --hybrid-cases prefix8192 ragged8192 odd8192 \
  --routing balanced skewed --modes "$MODE" --warmup 4 --repeats 16 \
  --output "$RESULTS/hybrid-$TAG.json" "${options[@]}"
```

`$PACKAGE` 要与实际 import 的目录一致。先用 B/A 检查上一组 kernel
与打包的组合收益，再用 C/B 隔离 SplitFuse。保留每个样本的同步
wall、峰值分配、库哈希、逐层 checkpoint/conv/SSM/路由指纹、最终
输出及全注意力 KV 指纹。每次计时都包含第一次构建分段描述。
`--reference` 在任一指纹变化时输出 FAILED JSON，测试场景不一致时
终止比较。第二轮使用独立 TAG，避免覆盖首轮。

双卡进程组可用时，使用第 25 节的 `torchrun` 启动方式并传入 `--tp2`，
保持 rank 级指纹和逐次样本。真实服务的验收口径继续使用第 21 节。
首次设备启动时，旧探针构造 `AscendConfig` 缺少服务才会填入的
`sparse_kv_offload_config`，两个探针现均直接提供待测开关。
叠加 A/B/C 构建包路径时，应把包目录前置到 CANN 初始化后的
`PYTHONPATH`，保留 Toolkit 的 TBE 模块路径。

单 rank 快速验证使用四请求对齐前缀、8192 行、均匀路由。预热
1 次、计时 2 次，A/B/C 的同步 wall p50 为
301.843 / 251.348 / 246.967 ms。B/A 为 16.73% 改善，
C/B 为 1.74%。C 生成 131 个分段。三组输出、KV 和每层
checkpoint、conv、SSM、路由指纹相同。三边共用 checkpoint
index_copy，且每次计时前恢复独立状态。

正式对照在同一 310P3 和同一组输入上执行，预热 4 次、计时 16
次。下表取正序和逆序各自同步 wall p50 的中位数。两轮六组的
全部指纹一致。

| 8192 分段 | 路由 | A (ms) | B (ms) | C (ms) | A→C |
| --- | --- | ---: | ---: | ---: | ---: |
| 对齐前缀，4 条 | balanced | 298.625 | 250.338 | 247.637 | 17.07% |
| 对齐前缀，4 条 | skewed | 294.271 | 246.248 | 243.396 | 17.29% |
| 不均匀，6 条 | balanced | 302.660 | 253.724 | 247.466 | 18.24% |
| 不均匀，6 条 | skewed | 297.894 | 249.274 | 243.213 | 18.36% |
| 奇数 query 长度，4 条 | balanced | 298.722 | 250.345 | 247.483 | 17.15% |
| 奇数 query 长度，4 条 | skewed | 294.354 | 246.019 | 243.294 | 17.35% |

A→B 下降 16.17%–16.42%。C/B 再减少 2.70–6.26 ms，最大
收益在六条不均匀请求。逐轮 A→C 的改善为 16.92%–18.51%，
两轮无方向反转。以上范围包含合成投影与 MoE，仍需按第 8、21
节用真实权重及 TP2 同负载对照。

## 28. 四层设备 task duration 归因

沿用第 27 节 A/B/C，在同一块 310P3、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7 上重复。固定 8192 行和 balanced 路由，
使用四条请求的对齐前缀及六条请求的不均匀分段。每组 4 次预热、
4 次同步 wall 样本，随后独立捕获一次 forward。添加以下参数，
其余规范沿用第 27 节，A/B/C 各写一个目录。

```bash
--hybrid-cases prefix8192 ragged8192 --routing balanced --warmup 4 --repeats 4 \
  --profile-dir "$RESULTS/trace/$TAG"
```

每次捕获前恢复 conv、SSM 和注意力描述。导出的 `kernel_details.csv`
中，GMM1/GMM2 各 4 次，WY/Conv/H/O 各 3 次，SplitFuse 1 次。
设备 task sum 对同一 capture 的 `Duration(us)` 求和。设备 span
由最早任务开始及最晚任务结束计算。无 profiler 的同步 wall 独立保留。

| 8192 分段 | A task sum (ms) | B task sum (ms) | C task sum (ms) | A→C |
| --- | ---: | ---: | ---: | ---: |
| 对齐前缀，4 条 | 293.978 | 251.268 | 246.013 | 16.32% |
| 不均匀，6 条 | 296.750 | 254.276 | 246.318 | 17.00% |

| 算子族 | 对齐前缀 A/B/C (ms) | 不均匀 A/B/C (ms) |
| --- | ---: | ---: |
| GMM2 | 46.837 / 16.450 / 16.354 | 46.831 / 16.401 / 16.387 |
| WeightNz MatMulV2 | 35.982 / 27.628 / 27.840 | 35.978 / 27.602 / 27.940 |
| Compute WY | 46.801 / 43.349 / 43.207 | 46.739 / 42.975 / 43.036 |
| SplitFuse | 28.890 / 28.960 / 24.173 | 32.494 / 32.501 / 24.444 |
| Conv1d | 12.339 / 11.487 / 11.502 | 12.364 / 11.509 / 11.511 |

GMM2 的四次调用在 A→B 回收约 30.4 ms，占该段 task sum 改善约
71%。WeightNz MatMulV2 三次 QKVZ 的输入从 8192 行改为临时
8193 行，单次 task 约从 7.5–7.7 ms 降至 4.8 ms。其他 MatMul
调用没有采用补行。B/C 的 GMM、WY、Conv 库哈希相同，SplitFuse
在 C 的 task duration 再降低 4.79/8.06 ms。候选中 Compute WY
仍为最大的单个算子族，三次合计约 43 ms，占设备任务和约 17.5%。
合成四层证据用于算子优先级。真实服务的同负载设备任务和与
端到端验收仍按第 8、21 节执行。

对照 A 的服务镜像使用 `PREFILL_OP_PROFILE=baseline`。候选 C
使用 `PREFILL_OP_PROFILE=mnbt8192`，把以下开关合并到服务现有的
`--additional-config`。两边使用相同服务参数和公共前缀预热。

```json
{
  "prefill_gdn_flat_cat": true,
  "prefill_qkvz_pad_row": true,
  "prefill_splitfuse_query_split": true
}
```

## 29. WY 提前写回 K 与共享 Gram 阶段计时

在 paired WY 的第一条 value-head task 中，两片 FP16 K 已完整装入
`halfLocal`。`REPLAYSSM_WY_EARLY_K_STORE=ON` 从这块 UB 写回
K，省掉任务尾部的 K 回读。提前的 MTE3 读取开始前等待 MTE2，
随后首个 Gram tile 的 MTE3→MTE2 同步负责在装入 V 前收尾。
W/U 的 FP32 求解、K 的输出布局和 UB 分配沿用原路径。

对照使用 `mnbt8192` 的完整 WY 产物。候选以相同的 paired、
单 GM staging、共享 Gram、批量列系数和 beta 复用重新构建，并
打开提前写回。使用 Makefile 生成器和 CANN 9.2.1。

```bash
cmake -S experimental/chunk_gdr_310p_ascendc -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend310P3 \
  -DREPLAYSSM_WY_PAIRED=ON -DREPLAYSSM_WY_GRAM_SINGLE_STAGING=ON \
  -DREPLAYSSM_WY_REUSE_GRAM_PER_KEY_HEAD=ON -DREPLAYSSM_WY_BATCH_SOLVE_COLUMNS=ON \
  -DREPLAYSSM_WY_REUSE_BETA_BROADCAST=ON -DREPLAYSSM_WY_EARLY_K_STORE=ON
cmake --build "$BUILD" -j1 --target replayssm_310p_compute_wy
python3 -m experimental.chunk_gdr_310p_ascendc.smoke --stage wy --device 0 \
  --library "$LIBRARY" --wy-tokens 128 6144 8192 --fingerprint --iterations 25
```

Ascend310P3 单 rank，CANN 9.2.1、torch_npu 2.10.0.post7，
B1、HK8/HV16、K/V dim128、chunk64，A/B/B/A 各次预热 5 次、
采样 25 次。Q/K/W/U/G 指纹逐字节一致。下表为两轮 p50 中位数。

| 行数 | 对照 (ms) | 提前写回 (ms) | 改善 |
| ---: | ---: | ---: | ---: |
| 128 | 0.4322 | 0.4184 | 3.19% |
| 6144 | 10.8297 | 10.7974 | 0.30% |
| 8192 | 14.3607 | 14.3125 | 0.34% |

8192 行省一次约 16 MiB 的逻辑 GM 读，算子 p50 仅回收
0.048 ms。主场景继续使用原 `mnbt8192` 产物。
补测 D64、B2 和 2048 行，以及每四块插入 1/16/33/63 有效行的尾块
组合，五路输出指纹也全部一致。尾块 6144/8192 行时延为
10.8703→10.7868 / 14.4189→14.3639 ms，各预热 5 次、采样 16 次。

阶段计时以同一 `mnbt8192` WY 为全量对照。分别构建
`REPLAYSSM_WY_STAGE_CUTOFF=gram/rhs/solve`，保留共享 Gram、
列 batching 和 beta 复用，以 `--profile-only` 记录设备 Event。
阶段截断只用于测时，累计差用于定位余量。

按 full/gram/rhs/solve/solve/rhs/gram/full 顺序跑两轮，每个
用例预热 5 次、采样 25 次。下表为同档两轮 p50 的中位数，单位 ms。
`Gram` 列包含产生 Gram 之前的 K、beta 和衰减准备。

| 行数 | 到 Gram | 到 RHS 就绪 | 到 solve 完成 | 完整 | solve 与 RHS 差 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6144 | 1.135 | 1.708 | 10.420 | 10.856 | 8.713 |
| 8192 | 1.339 | 2.213 | 13.882 | 14.410 | 11.669 |

8192 行的两个 RHS 前代约占完整时长的 81%。此差值包含阶段切分对
流水的影响。后续 Cube 对照可以把 64 行分成 32+32，两个对角块保留
FP32 前代，将一次块外更新单独替换并测时。CPU 先在随机、相关 K、
近零衰减各 48 个任务比较。块外 FP16 单次乘积的最终 FP16 相对
L2 最大约 8.0e-4。对系数和 RHS 做半精度高低位拆分，累加三项
乘积后降低到 5.8e-6–1.2e-5。与原 FP32 前代相比仍有舍入差，
这些数值只覆盖 CPU 算术，设备的 Cube 精度和时延待测。

## 30. WY 分块前代的 Cube 块外更新

64 行分成两组 32 行，各自使用原 FP32 前代。第一组求解后，块外
系数和 RHS 做 FP16 高低位拆分。一次 64³ `Mmad` 计算
`[A_hi A_hi; A_lo 0] × [R_hi; R_lo]`，两组 32 行的结果在
UB 用 FP32 相加，再加入第二组 RHS。K/V dim128 每个 W 或 U
各有两组 64 列。使用低阶 `LoadData`、`Mmad` 和
L0C→UB NZ 搬运。系数和 RHS 打包复用已有 UB，FP32 Cube
输出增加 16 KiB UB。

候选启用 `REPLAYSSM_WY_BLOCKED_SOLVE=ON`，其余构建选项
与 `mnbt8192` 相同。独立设备测试复用对照 Torch binding，
替换 RUNPATH 下的 WY kernel，并用 SHA256 核对两个内核产物。
服务对照可使用 `Dockerfile.310p-dflash` 的
`PREFILL_OP_PROFILE=mnbt8192-wy-cube`，沿用第 28 节的
服务配置开关和载荷。

Ascend310P3 卡 0、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7。合成 TP2 单 rank，HK8/HV16、B1、
K/V dim128、chunk64。A/B/B/A 每轮预热 5 次、采样 25 次。
两种尾块用例每档预热 5 次、采样 16 次。

| 输入 | Vector 对照 p50 (ms) | Cube 候选 p50 (ms) | 改善 |
| --- | ---: | ---: | ---: |
| 128 行 | 0.4352 | 0.4032 | 7.36% |
| 6144 行 | 10.8232 | 9.2554 | 14.49% |
| 8192 行 | 14.4009 | 12.3175 | 14.47% |
| 6144 行带尾块 | 10.7952 | 9.3454 | 13.43% |
| 8192 行带尾块 | 14.3695 | 12.3203 | 14.26% |

常规用例包含 D64、B2 和 padding，Q/K/G 逐位一致。五组 T256
补测覆盖相关 K、近零衰减和不对称 K/V 维度。相对设备 Vector
对照，W/U 最大相对 L2 为 1.05e-5；相对独立 CPU 参考最大
为 2.25e-5。块外部分的累加顺序变化会产生少量 FP16 逐位差。

用 3601/3599/992 三条序列、8192 个有效输入行（WY 对齐后 8320
行）和非零初始 checkpoint 跑完整 chunk GDN。两边固定 legacy
H/O，每轮预热 5 次、计时 16 次，输入准备和输出裁切计入同步
wall。A/B/B/A 各轮 p50 为 24.405/22.219/23.087/24.616 ms，
两轮中位数为 24.510→22.653 ms，下降 7.58%。两边沿用相同
CPU golden 门槛。候选输出/checkpoint 的相对 L2 为
4.5682e-4/3.6621e-4，对照为 4.5683e-4/3.6621e-4。
真实 TP2 服务验收沿用第 8、21 节。

## 31. WY Cube 在四层组合中的增量

C 使用第 27 节的组合，D 只替换 WY kernel 为 `ea34db545` 的 Cube
版本。两组共用 Torch binding、GMM 和 Conv 产物，运行时核对
library bundle 指纹。两边均打开 prefix 对齐时的 SplitFuse
分段。Ascend310P3 卡 0，驱动 26.2.rc1，CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7，FP16 activations 和 W8A8 routed MoE。
按 Qwen3.6-35B-A3B TP2 单 rank 的维度构造，三层 GDN 加一层
全注意力。8192 行分别按四条对齐前缀、六条不均匀、四条奇数
query 分段。仅含 target prefill，未运行 MTP。
每组预热 4 次、采样 16 次，顺序为 C/D/D/C。

| 分段 | 路由 | C p50 (ms) | D p50 (ms) | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 对齐前缀 | balanced | 246.632 | 240.303 | 2.57% |
| 对齐前缀 | skewed | 242.307 | 236.159 | 2.54% |
| 不均匀 | balanced | 246.627 | 240.705 | 2.40% |
| 不均匀 | skewed | 242.142 | 236.500 | 2.33% |
| 奇数 query | balanced | 246.489 | 240.294 | 2.51% |
| 奇数 query | skewed | 242.049 | 236.085 | 2.46% |

表内取各版本两轮的 p50 中位数。每组同版本在两轮的输出与 cache
指纹均一致。C/D 的固定路由输入产生相同专家索引。诊断 forward
另保存逐层 checkpoint、conv/SSM、全注意力 KV、专家索引和
最终输出的 CPU 张量。保存操作在正式 warmup 和计时之前。

另外对 balanced 的前缀和不均匀场景各捕获一次 forward。计时仍
在 profiler 外，4 次预热、4 次 wall 样本。两个 capture 的 WY
各为三次，GMM1/GMM2 各为四次。设备任务时长如下，单位 ms。

| 分段 | C device task sum | D device task sum | C WY 合计 | D WY 合计 |
| --- | ---: | ---: | ---: | ---: |
| 对齐前缀 | 246.192 | 239.155 | 43.428 | 36.898 |
| 不均匀 | 246.411 | 239.218 | 42.952 | 36.582 |

设备任务总和分别下降 2.86% 和 2.92%。WY 的 Vector 执行时间
合计分别由 34.58/34.32 降至 27.45/27.24 ms，说明块外更新
降低了 Vector 负担。Scalar 和 MTE3 有所增加，各 pipe 的时间可
重叠。

逐张量对照覆盖全部六组，所有采集值均为有限数。第一层 conv
状态和四层专家索引逐位一致，后续状态和最终输出出现放大。

| 张量 | D 相对 C 的 L2 误差 | 最大绝对误差范围 |
| --- | ---: | ---: |
| 第 1 层 GDN checkpoint | 0.00662–0.00747% | 0.00024–0.00049 |
| 第 2 层 GDN checkpoint | 1.18–1.26% | 0.00989–0.01172 |
| 第 3 层 GDN checkpoint | 2.83–2.94% | 0.02197–0.02734 |
| 全注意力 K/V | 1.83–1.90% | 0.133–0.166 |
| 最终输出 | 2.52–2.55% | 5.31–6.13 |

合成代理中固定路由 logits，专家选择没有随输入误差变化。
第 30 节的单层 CPU golden 结果仍成立，但多层误差已经超出单层
结果所能支持的范围。服务候选继续使用 `mnbt8192` 的 Vector WY。
Cube 版的适用性需结合真实权重的数值检查和第 8、21 节的配对服务数据。

### 固定 MoE 输入

在四条对齐前缀、balanced 的 8192 行用例中继续使用同一组 C/D
运行库。每次只采集一个诊断 forward，专家索引逐位一致。先复现
两次未干预输出并与原四层快照逐位对照。再将 D 的 MoE 量化与
分发输入分别固定为 C 的第一层或四层张量。D 的 attention、
残差和提交的缓存仍由自身计算。冻结层的 MoE 输出均逐位匹配 C。

| 向 D 提供的 C 侧 MoE 输入 | 最终输出相对 L2 | 最终输出最大绝对误差 |
| --- | ---: | ---: |
| 无 | 2.54593% | 5.40625 |
| 仅第一层 | 1.37679% | 2.796875 |
| 四层 | 0.01451% | 0.125 |

未干预时第一层量化前输入相对 L2 为 0.02383%，0.33460% 的
INT8 元素变化，最大变化为 1 个量化级，scale 相对 L2 为
0.01565%。同一路由下，第一层 MoE 合并输出相对 L2 为
0.76706%。作为干预结果，这支持 MoE 路径放大了已有偏差。
固定的是整个量化输入，数据不足以进一步分解量化、专家计算及
残差的贡献。误差幅度来自随机权重与固定专家路由的代理。

## 32. WY 前代裁剪系数的 Gather 和 Broadcast

在 Vector 前代的每组 8 列中，只准备该组首列及之后各行的
系数。完整 64 行进入 Gather 和 Brcb 的系数由 4096 减到
2304，offset 表增加 7 KiB UB，仍由每核初始化一次。每列
的 `MulAddDst` 和 `PIPE_V` 依赖保持原顺序。CPU 检查了全部
0–64 有效长度和起始列 0/32 的 49,136 个依赖索引。

在第 30 节的 Vector 对照构建参数上加
`-DREPLAYSSM_WY_SOLVE_SUFFIX=ON`。两边共用 Torch binding，
以 kernel SHA256 区分。Ascend310P3 卡 0、驱动 26.2.rc1、
CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7；
Qwen3.6-35B-A3B TP2 单 rank 合成 WY，HK8/HV16、chunk64。
单算子 A/B/B/A 每组预热 5 次、采样 25 次。

| 输入 | Vector 对照 p50 (ms) | 系数裁剪 p50 (ms) | 降幅 |
| --- | ---: | ---: | ---: |
| 128 行 | 0.4256 | 0.4228 | 0.6% |
| 6144 行 | 10.8554 | 9.4354 | 13.1% |
| 8192 行 | 14.4872 | 12.5468 | 13.4% |

表内取每个版本两轮 p50 中位数，4 轮的 Q/K/W/U/G 指纹相同。
B2、dim64、2048 行与 6144/8192 带尾块均通过同一检查。带尾块
每组 5 次预热、16 次采样，p50 分别为 10.8030→9.3969 ms、
14.4202→12.4193 ms。V1 首次编译的 host constexpr 调用报错，
改为在设备函数中计算同一组偏移后成功构建。

整镜像 A/B 用 `PREFILL_OP_PROFILE=mnbt8192-wy-suffix`，以
`mnbt8192` 为对照。仅改变 WY 构建选项，继续按第 8、21 节
验证服务输出、真实 TP2 设备任务和、端到端 TTFT/吞吐。

四层复测沿用第 31 节的 8192 行、三种分段和两种路由，只将 C
的 WY kernel 替换为本节版本。用同一 Torch binding，GMM/Conv
bundle 哈希一致。C/E/E/C 每组预热 4 次、测量 16 次，表内取
每个版本两轮 p50 中位数。

| 分段 | 路由 | C p50 (ms) | E p50 (ms) | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 对齐前缀 | balanced | 247.366 | 241.637 | 2.32% |
| 对齐前缀 | skewed | 243.224 | 236.887 | 2.61% |
| 不均匀 | balanced | 247.785 | 241.681 | 2.46% |
| 不均匀 | skewed | 243.392 | 237.065 | 2.60% |
| 奇数 query | balanced | 247.410 | 241.430 | 2.42% |
| 奇数 query | skewed | 243.299 | 236.837 | 2.66% |

六组的最终输出、GDN checkpoint、conv/SSM backing、全注意力
K/V 和专家索引指纹均逐位一致。C/E 分段数和 query/context
长度相同。

balanced 的对齐前缀和不均匀用例分别独立捕获一次 forward。
各组在 profiler 外预热 4 次、计时 4 次。每次 capture 含 3 次
WY、4 次 GMM1 和 4 次 GMM2。下表单位 ms。

| 分段 | C device task sum | E device task sum | C WY 合计 | E WY 合计 |
| --- | ---: | ---: | ---: | ---: |
| 对齐前缀 | 246.370 | 240.189 | 43.339 | 37.552 |
| 不均匀 | 246.523 | 240.436 | 43.226 | 37.342 |

设备任务和下降 2.51%/2.47%。WY 节省 5.79/5.88 ms，
占本轮任务和改善约 94%/97%。WY Vector 时间
34.58/34.32→29.99/29.76 ms，Scalar 时间
16.65/16.60→13.36/13.28 ms。Cube 时间在两路相同。
各执行单元时间有重叠。该结果覆盖合成四层 target prefill，
真实 35B TP2 DFlash 端到端和 3200→2880 ms 的设备任务和仍
须按第 8、21 节配对验收。

## 33. 310P target Q RMSNorm 路径消融

第 32 节候选的对齐前缀 trace 在全注意力层记录到
`8192×8×256` FP16 Q RMSNorm 5.770 ms。310P worker 使用
`AscendGemmaRMSNorm310`，Qwen3Next target 传入按 head 排列的
Q。检查时用 310P3 卡 0、26.2.rc1、CANN 9.2.1、torch
2.10.0+cpu / torch_npu 2.10.0.post7，合成 Qwen3.6-35B-A3B TP2
单 rank 的 8Q/1KV、head dim256，无 MTP。

- 同样的 Q 展成二维 view，4096/6144/8192 行约 3.02/4.47/
  5.87→3.05/4.47/5.90 ms，FP16 输出与 FP32 rstd 均逐位
  一致。8191/8000 行及 strided 用例也没有加速。仅改 rank
  无法消除瓶颈。
- 8192 行每个 head 复制宽度到 512，完成归一化后裁回 256，
  输出逐位一致但 p50 5.91→7.26 ms。按 4096 或 8192 个 head
  行拆成小调用，加上拼接后均超过 6.4 ms。
- 8192 行用全零残差的 `npu_add_rms_norm` 含生成零缓冲约
  1.67 ms。直接输出与原生 RMSNorm 相差最多 0.00390625；
  8192 行非单位 gamma 下有约 25.7% 元素不同。首轮观察到
  rstd 逐位相同，追查发现是 NPU allocator 复用了刚释放的
  原生 rstd 页。保持原生张量存活后，融合算子 rstd 为全零。
  释放前写入哨兵 `-17`，融合算子分配到原地址，9/6144/8192
  三组的所有元素均保留哨兵。融合算子的 rstd 在这一 310P
  环境不能用于重建。
- 用原生 `npu_rms_norm` 返回的 rstd，在 CPU 按
  `half((float(x) * rstd) * float(gamma))` 重建，五组输出
  逐位匹配原生。先乘 gamma 或提前 Cast 都会改变输出。
  第一版 AscendC epilogue 使用原生 rstd 时，9 和 8192 行
  （零、近零及较大幅值）均逐位通过。随后把归约和求逆平方根
  一起放入独立 kernel，测试其执行时延和端到端舍入。
- 另测同尺寸投影的补行。8192×2048 乘 4608×2048 权重
  4.994→4.495 ms，输出逐位一致。输出宽度 2048 和 32 反而慢。
  首轮尺寸扫描到 8192 组 6144 输出时容器触发 host OOM，
  保留了已完成结果，该格使用第 22 节已有实测。
- 同卡的 MoE 路由诊断里，从 `//8` 改为整数右移能保持
  排序后 token id 逐位一致。8192 均匀/偏斜下索引链 p50
  约少 0.25/0.28 ms，4096 均匀无稳定收益。直接用 INT8
  payload 调用 `MoeInitRoutingV2` 返回 161002，
  `row_idx_type=1` 的直接映射也未与当前顺序吻合。

### 独立 AscendC 归约

对齐前缀 trace 中，原生 Q RMSNorm 的 block dim 为 8，
AICore time 5.372 ms，Scalar 5.154 ms，Vector 1.348 ms，各
pipe 可重叠。候选将 64 个 head 行放进 UB，按 4 组 64 元素
做 FP32 平方和，向量计算 rstd。最终按上一节的两次 FP32
乘法后 Cast。rstd 的两种方式分别为 Rsqrt 加两次修正，以及
Sqrt 后用 FP32 除法求倒数。

```bash
cmake -S experimental/chunk_gdr_310p_ascendc -B /tmp/310p-qnorm \
  -DCMAKE_BUILD_TYPE=Release -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DREPLAYSSM_BUILD_PREFILL_Q_NORM=ON
cmake --build /tmp/310p-qnorm --target prefill_310p_q_norm -j1
python3 -m experimental.chunk_gdr_310p_ascendc.bench_q_norm \
  --library /tmp/310p-qnorm/libprefill_310p_q_norm.so --root 2 --output "$RESULTS/qnorm-sqrt.jsonl"
```

同环境、两轮交错顺序，每路径每轮 5 次预热、16 次设备 Event
计时，输入包含全零、近零和高幅值的 head。两轮 p50 中位数
如下，单位 ms。表内尾差是与原生 FP16 输出不同的元素数，
仅用于精度诊断。

| 行数 | 原生 | Rsqrt + 修正 | Sqrt + 除法 | 两版尾差 |
| ---: | ---: | ---: | ---: | ---: |
| 4096 | 3.02–3.04 | 0.397 | 0.400 | 529 / 190 |
| 6144 | 4.45–4.47 | 0.554 | 0.548 | 821 / 297 |
| 8191 | 5.86–5.94 | 0.710 | 0.688 | 1093 / 396 |
| 8192 | 5.93–5.94 | 0.698 | 0.710 | 1093 / 396 |

两版 8192 输出最大绝对差 0.001953125，Sqrt 版本相对 L2
为 3.51e-6。两次构建重新验证 9、1024、4096、6144、8191、
8192 行，使用原生 rstd 的 epilogue 均逐位一致，误差来自
归约与求根部分。基准脚本通过非零退出标记逐位校验失败，
仍保存所有诊断和性能结果。服务仍使用原生 Q RMSNorm。

### 四层复测和归约定位

以第 32 节 E 的三库为基线，在末层全注意力中仅替换 Q RMSNorm
为 Sqrt + 除法版本。双方使用同一份固定非单位 gamma。8192
行的 balanced 前缀对齐和不均匀两案，N/Q/Q/N，每组预热
4 次、测量 12 次。取每个版本两轮 p50 中位数。

| 用例 | 原生 (ms) | 独立 Q RMSNorm (ms) | 降幅 | 最终输出相对 L2 |
| --- | ---: | ---: | ---: | ---: |
| 对齐前缀 | 240.978 | 235.187 | 2.40% | 4.46e-5 |
| 不均匀 | 241.120 | 235.910 | 2.16% | 9.97e-7 |

按用例对照，GDN checkpoint、conv/SSM backing、注意力 KV
以及专家索引均逐位一致。前缀案最终输出有 5664 个元素不同，
最大绝对差 0.25。不均匀案有 119 个元素不同，最大差 0.03125。

从两个 seed 的 8192 行设备运行各取前 4096 个 head 行，
候选 rstd 与 FP32 相邻配对树的 CPU 结果逐位一致。原生
rstd 使用的顺序在同一批数据上由另一种 CPU 方式逐位复现。
对四个宽 64 的平方块，先做 `(S0+S2)+(S1+S3)` 的逐元素
相加，再对 64 列做相邻配对归约，最后 Sqrt 和倒数。
这为下一版设备实现提供了可直接检查的归约顺序。

### 原生归约顺序版本

第 3 版将上述跨段相加顺序移到 310P3 kernel，再做向量
Sqrt 和除法。两组 seed 各测 9、1024、4096、6144、8191、
8192 行，含全零、近零和大幅值，rstd 与 FP16 输出所有用例
均逐位匹配。seed 53 的两轮 p50 中位数分别为
4096 行 3.019→0.362 ms、6144 行 4.457→0.505 ms、
8192 行 5.887→0.632 ms。每轮 5 次预热及 16 次采样。

构建第 32 节路径作为对照，候选用 `PREFILL_OP_PROFILE=mnbt8192-qnorm`。
候选服务将 `"prefill_attn_q_norm": true` 合并进既有
`--additional-config`。入口只覆盖 310P3 的 target eager
prefill、连续 ND FP16、4096–8192 行、8 个 Q head、head dim256。
服务日志应显示两 rank 加载 Q RMSNorm 库。实际 DFlash、TP2
和端到端验收沿用第 8、21 节，同时核对 trace 中的
`prefill_310p_q_norm` 按目标几何命中。

沿用前两案和同一非单位 gamma，使用实际
`AscendGemmaRMSNorm310.forward_oot` 入口。N/Q/Q/N 各组
4 次预热、12 次同步 wall 测量。候选命中库入口，模拟 capture、
无 prefill 和 4095 行均回落。前缀 p50 240.808→235.465 ms
（−2.22%），不均匀 p50 240.933→235.888 ms（−2.09%）。
两案所有四层指纹逐位一致，包括输出、GDN checkpoint、
conv/SSM backing、注意力 KV 和专家索引。阶段验证使用
CANN 容器中分路径装配的库和源码，尚待完整镜像与模型端到端复测。

设备 trace 用实际分派入口再抓一次配对 forward。先在 profiler
外每组预热 4 次、计时 4 次。两个用例的输出和缓存指纹相同。
每次 capture 中 WY 3 次、GMM1/GMM2 各 4 次、Conv 3 次、
全注意力 1 次。单位 ms。

| 用例 | 原生 device task sum | 候选 device task sum | Q RMSNorm 原生→候选 |
| --- | ---: | ---: | ---: |
| 对齐前缀 | 239.317 | 234.581 | 5.790→0.551 |
| 不均匀 | 239.686 | 235.069 | 5.769→0.551 |

设备任务和下降 1.98% / 1.93%。Q RMSNorm 本身的 Scalar
执行时间由 5.18 / 5.16 ms 降至 0.056 ms，Vector 由
1.35 ms 降至 0.345 ms。各执行单元时间可重叠。只覆盖
310P3 单 rank 四层代理，真实模型仍按第 8、21 节验收。

## 34. 310P MoE 稳定路由元数据

沿用第 33 节 Q RMSNorm 候选。其四层代理一次 forward 有四次
`MoeInitRoutingV2`，每次输入 8192×8 专家 ID 和 8192×32 FP16
占位 payload。实际 prequant 路径只消费原行到分组行的逆映射
和累计专家计数。用 1/127/6144/8192 行、均匀/偏斜/随机三种
分布验证，默认入口均与 CPU 稳定计数排序逐位一致。
`row_idx_type=1` 在该环境仍输出相同逆映射。原生 FP16 占位宽度
16 调用返回 561103。

候选拆成两个 AscendC kernel。每核先按连续 token 分片数
各专家出现次数。第二段读各分片的计数，生成全局前缀和并按
原输入顺序写回逆映射。每核写入的逆映射范围始终对应完整
32B token 块，核 0 写累计专家计数。两段用同一 stream 排序。
数据范围负例将越界专家归入专家 0，同时写入诊断计数；
服务入口的专家 ID 取自既有全专家 top-k。

```bash
cmake -S experimental/gmm_310p_ascendc -B /tmp/310p-route-meta \
  -DCMAKE_BUILD_TYPE=Release -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DREPLAYSSM_BUILD_PREFILL_ROUTE=ON
cmake --build /tmp/310p-route-meta --target prefill_310p_route_torch -j1
python3 -m experimental.gmm_310p_ascendc.bench_route_metadata \
  --library /tmp/310p-route-meta/libprefill_310p_route_torch.so --output "$RESULTS/route-meta.jsonl"
```

Ascend310P3 卡 0、CANN 9.2.1、torch 2.10.0+cpu、torch_npu
2.10.0.post7，Qwen3.6-35B-A3B TP2 单 rank、256 专家、top8。
含单机负例、1/127/6144/8192 行及四种路由分布。相同有效输入
在默认核数和 4 核均逐位匹配原生逆映射和 cumsum。每组 5 次
预热、20 次 Event 采样，采用正序与反序两轮 p50 中位数，
只包含路由元数据和原生路径需要的占位 payload，不含量化、
index_select、GMM 或 unpermute。单位 ms。

| 行数 / 分布 | 原生 | 默认核数 | 4 核 |
| --- | ---: | ---: | ---: |
| 6144 均匀 | 2.379 | 0.359 | 0.585 |
| 6144 偏斜 | 2.418 | 0.368 | 0.594 |
| 8192 均匀 | 3.126 | 0.432 | 0.762 |
| 8192 偏斜 | 3.143 | 0.438 | 0.760 |
| 8192 随机 | 3.126 | 0.437 | 0.760 |
| 8192 单专家 | 3.152 | 0.437 | 0.767 |

候选镜像 profile 为 `mnbt8192-qnorm-route`，以
`mnbt8192-qnorm` 为对照。只在候选服务的 `--additional-config`
加入 `"prefill_moe_route_metadata": true`，两侧均启用
`prefill_attn_q_norm=true`。此选项仅覆盖已进 310P3 prequant
GMM1 的 target eager prefill，保留现有张量排列和通信协议。
服务 trace 核对 `prefill_310p_route_histogram` 与
`prefill_310p_route_scatter` 是否在同一 stream 内依次出现。

实际 `dispatch_prequantized` 在同环境四层代理上复测。两边用
第 33 节的第 3 版 Q RMSNorm 和相同 GMM、WY、Conv 库。
候选若调用原生 `MoeInitRoutingV2`，探针直接失败。
N/R/R/N 每案 4 次预热、12 次同步 wall 样本，表中为两轮
p50 的中位数，单位 ms。

| 用例 | 路由 | 原生 | 稳定计数 | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 对齐前缀 | 均匀 | 235.690 | 224.746 | 4.64% |
| 对齐前缀 | 偏斜 | 231.845 | 220.940 | 4.70% |
| 不均匀 | 均匀 | 236.116 | 225.123 | 4.66% |
| 不均匀 | 偏斜 | 232.239 | 221.074 | 4.81% |

四案 8192 行的输出、专家索引、GDN 状态及 KV 指纹均逐位
一致。第一次复测的 Python 外层未创建张量输出目录，修复
探针并从头重跑上述四轮。此组覆盖单 rank 合成四层，真实
35B TP2 DFlash 服务和两 rank 设备任务仍需配对验收。

在同一 310P3 卡重新捕获 balanced 的两种 8192 分段。单位 ms。
对齐前缀的 query 为 `[2064, 2064, 2064, 2000]`，不均匀
为 `[2496, 1952, 1312, 992, 768, 672]`。每案预热 4 次、
计时 4 次，再独立捕获一次。两组 6 项输出及缓存指纹均一致。

| 用例 | 原生 task sum | 候选 task sum | 降幅 | 原生路由 | 候选两段路由 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 对齐前缀 | 234.900 | 224.266 | 4.53% | 11.968 | 1.505 |
| 不均匀 | 235.770 | 224.502 | 4.78% | 11.938 | 1.505 |

两路 WY/Conv 各 3 次、GMM1/GMM2/SwiGLU/unpermute 各
4 次、SplitFuse 和 Q RMSNorm 各 1 次。候选两段路由
各出现 4 次，Scalar 合计约 1.40 ms，原生路由约 10.2 ms。
逆映射下游的 FloorDiv 与 ScatterElements 在候选仍合计约
3.83/3.91 ms。该数字为设备任务和，后续用同输入比较
去掉 FloorDiv 的实现。正式服务的测试口径仍沿用第 8、21 节。

## 35. 在 GMM2 内融合 SwiGLU

以 `ec5bc62` 的同批次 16 行量化、融合尾部和 scale 复用为
对照，从同一份排序后的 FP16 gate/up 输入计时。基线执行
CANN SwiGlu → GMM2，实验把 SwiGLU 内联在 GMM2 量化前。
按镜像内的 CANN 9.2.1 M200 `swi_glu_bf16.hpp` 做
FP32 Exp、Div、Mul，再用 CAST_NONE 舍入为 FP16。
GMM2 量化、Cube 和反量化精度规则保持一致。

初版复用 Phase D 起始区作 SwiGLU 临时 FP32，覆盖仍然活跃
的 INT8 tile。128 行和 513 行均匀用例通过。513 行偏斜
用例第一个 1024 行输出块有约 40.6% 位模式不同。修正后，
复用现有 FP32 量化条带，第二个 FP32 条带从完整 INT8 tile
结束之后开始，两个阶段的临时区无并发活跃。

Ascend310P3 卡 0、驱动 26.2.rc1、CANN 9.2.1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7。单 rank TP2
合成 256 专家 top8，GMM2 K256/N2048，FP32 权重 scale。
128/513 行含零、极小和大门控值，6144/8192 行从实际
GMM1 算子生成 gate/up。修正版八组输出逐位一致。
每路 5 次预热、20 次 Event，表里取 A/B/B/A 各路两轮
的 p50 中位数，单位 ms。

| 行数 | 均匀 A→B | 偏斜 A→B |
| ---: | ---: | ---: |
| 128 | 1.008→0.926 | 0.595→0.510 |
| 513 | 1.146→1.080 | 0.704→0.626 |
| 6144 | 4.155→4.185 | 4.098→4.072 |
| 8192 | 5.287→5.348 | 5.214→5.233 |

8192 行两种路由均轻微退化，实验源码和日志存档，服务继续
用当前拆分路径。下一候选可以在独立 Vector kernel 融合
SwiGLU 和动态量化，测试更大的 UB tile，再把 INT8 激活和
FP32 scale 交给 GMM2。该方式的收益需与本节基线配对测量。

## 36. 路由逆映射的 token ID 生成

同一台 310P3、驱动 26.2.rc1、CANN 9.2.1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7。合成 TP2 单 rank
专家 256/top8。CPU 稳定排序生成输入逆映射和参考。NPU
分别用整除、按 token 扩展 8 次和右移 3 位得到源 token ID，
再调用相同的 ScatterElements。三种方式在 1024/6144/
8191/8192 行和两种路由均与 CPU 逐位相同。首次探针
容器 OOM，第二次改用独立 torch_npu 进程并放宽实验容器
内存限制。

每路 5 次预热、25 次 Event 样本，正反两轮取 p50 中位数，
单位 ms。仅测生成和逆映射，不含两段 AscendC 路由或 GMM。

| 行数 / 路由 | 整除 | 扩展 | 右移 |
| --- | ---: | ---: | ---: |
| 6144 均匀 | 1.395 | 2.125 | 1.684 |
| 6144 偏斜 | 1.482 | 0.897 | 1.123 |
| 8191 均匀 | 1.259 | 0.944 | 1.113 |
| 8191 偏斜 | 1.183 | 0.846 | 1.022 |
| 8192 均匀 | 1.351 | 1.040 | 1.054 |
| 8192 偏斜 | 1.268 | 0.853 | 0.991 |

1024 行的多路 p90 波动明显，6144 均匀的两轮扩展耗时
差约 1.93 ms。8191/8192 行扩展的两轮均领先原生整除。
结论限于同核探针，待在四层代理中配对复测；当前服务分派
沿用第 34 节实现。

## 37. 当前候选的累计四层 A/B

同一版代码 `8321f00`，Ascend310P3 卡 0、驱动 26.2.rc1、
CANN 9.2.1、torch 2.10.0+cpu、torch_npu 2.10.0.post7。
用合成 Qwen3.6-35B-A3B W8A8 TP2 单 rank 权重跑三层 GDN
和一层 target 全注意力。carry conv/SSM 初始独立状态，
全注意力的 NZ 物理页为 64 token。两侧使用相同的非单位 Q
RMSNorm 权重和公共前缀状态。本组为 target prefill，未执行
draft、verify、拒绝采样或 TP 通信。

A 使用 `baseline` 库和打包方案。B 叠加精确裁剪 WY、
GMM2 16 行量化和融合尾部、64 行 Conv1d、GDN 打包、QKVZ
补行、SplitFuse 分段、Q RMSNorm R3 与稳定路由。两边使用
同一份原生 ACLNN H/O 库，SHA256 相同。A/B/B/A 每格预热
4 次、同步 wall 采样 10 次，取各版本两轮 p50 中位数，单位 ms。

| 8192 行分段 | 路由 | A | B | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 对齐前缀 | 均匀 | 303.363 | 227.741 | 24.93% |
| 对齐前缀 | 偏斜 | 299.125 | 223.914 | 25.14% |
| 不均匀 | 均匀 | 306.287 | 228.170 | 25.51% |
| 不均匀 | 偏斜 | 302.804 | 224.414 | 25.89% |

四条对齐 query 为 2064/2064/2064/2000 行，不均匀组为
2496/1952/1312/992/768/672 行。四轮的 MoE 路由、三层
GDN checkpoint、conv/SSM backing、全注意力 KV 和最终输出
指纹逐位相同。每轮均覆盖相同的 8192 个有效行。
真实服务的同负载、同预算端到端和双 rank 设备任务仍按
第 8、21 节分别验收。

同一套二进制和几何下，另对均匀路由抓两轮配对设备 trace。
每案在 profiler 外先预热 4 次、计时 4 次，随后各捕获
一次 forward。两案全部状态指纹仍逐位一致。下表单位 ms。

| 8192 行分段 | A 设备任务和 | B 设备任务和 | 降幅 |
| --- | ---: | ---: | ---: |
| 对齐前缀 | 293.797 | 224.120 | 23.72% |
| 不均匀 | 296.068 | 223.749 | 24.43% |

| 算子族 | 对齐前缀 A→B | 不均匀 A→B |
| --- | ---: | ---: |
| GMM2 | 46.826→16.385 | 46.824→16.417 |
| MoE 路由 | 11.801→1.509 | 11.795→1.505 |
| Compute WY | 46.506→37.679 | 46.546→37.043 |
| WeightNz MatMulV2 | 35.997→27.540 | 35.812→27.522 |
| SplitFuse | 28.885→24.167 | 32.468→24.431 |
| RMSNorm 含 Q | 19.123→13.862 | 19.093→13.870 |

GMM2 在四次调用中共节省约 30.4 ms，占该代理设备任务
和降幅约 42%–44%。候选的 WY 仍为最大的单一算子族。
此处为同一张卡上的设备任务累加，服务客户端墙钟另测。

完整候选镜像从 `17816f2` 的已提交源码和同一 0.30
310P 底镜离线构建，CANN 为 9.2.1。镜像 ID
`sha256:7d81b73361652b44cdbb057595cb7e4674f6db934b2d98f7ff8b512e53f6069c`，
profile 为 `mnbt8192-qnorm-route`。实际镜像容器加载五组库
（WY、Conv、GMM、Q RMSNorm、路由），路由的 8 组
127/8192 行用例和 Q RMSNorm 的 2 组 4096/8192 行用例
全部逐位通过。此镜像验证对应第 34 节的两段路由。

## 38. AscendC 同时产出正反路由映射

沿第 34 节的分片直方图。在第 2 段分别保留原来的
source→sorted 逆映射，以及各源分片按 expert 稳定排列的
token ID。第 3 段从直方图定位每个 expert 的分片区间，
按全局 expert 顺序合并。每个核只写其负责的完整 32B
目的块。8192 行、top8 的分片暂存为 256 KiB 每 rank，
与输出暂存独立。GMM1 用 sorted→token gather 激活和 scale，
unpermute 继续消费原逆映射。

V1 用 `8321f00` 源码的两段路由为对照，Ascend310P3
卡 0、驱动 26.2.rc1、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7。Qwen3.6-35B-A3B TP2 单 rank
合成的 256 experts/top8。1/127/6144/8191/8192 行，
均匀、偏斜、随机和单专家，默认核数和 4 核共 40 组
逐位一致。非法专家 ID 的诊断和 CPU 参考也一致。

对照 1 为旧的两段路由加原整除和 ScatterElements，对照 2
用 token 扩展取代整除。每种方式 5 次预热、25 次 Event，
正反两轮的 p50 中位数，单位 ms。包含路由元数据，不含 GMM。

| 行数 / 路由 | 两段 + 整除 | 两段 + 扩展 | 新三段 |
| --- | ---: | ---: | ---: |
| 6144 均匀 | 4.378 | 2.212 | 1.218 |
| 6144 偏斜 | 1.632 | 1.228 | 0.644 |
| 8191 均匀 | 1.420 | 1.050 | 0.722 |
| 8191 偏斜 | 1.430 | 1.059 | 0.742 |
| 8192 均匀 | 1.573 | 1.232 | 0.743 |
| 8192 偏斜 | 1.473 | 1.150 | 0.735 |

6144 的首轮波动明显。8191/8192 的四种路由在两轮均逐位
一致，新三段在该范围为 0.706–0.743 ms。V2 接入沿用
`prefill_moe_route_metadata`，分片超过 UB 容量时使用既有
两段路由和逆映射。生产分派的 CPU 单测覆盖直接消费、容量
回退和旧库。V2 的 CANN 构建和组合 NPU 验证需另外记录。

V2 用相同硬件、软件与 workload 复测，采用同一构建的
`stable_reverse` 和 `stable_maps` 两个入口。20 组合法输入
在默认核数与 4 核全部逐位成功。非法专家负例和 8192 行
单核超出分片容量的回退均通过。8192 行四种分布的 V2
设备 p50 为 0.667–0.676 ms，旧路由加逆映射为
1.338–1.487 ms。逐 token 量化 scale 与 GMM 执行沿用第 34 节。

使用实际 prequant 分派完成四层 N/R/R/N 对照。两个版本
共用 V2 二进制、WY、Conv、GMM、Q RMSNorm。候选如调用
原先的 Python 逆映射则探针报错。每组预热 4 次、同步
wall 采样 10 次，取同版本两轮 p50 中位数，单位 ms。

| 8192 行分段 | 路由 | 旧路由 | V2 | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 对齐前缀 | 均匀 | 229.321 | 224.352 | 2.17% |
| 对齐前缀 | 偏斜 | 225.036 | 222.302 | 1.22% |
| 不均匀 | 均匀 | 229.542 | 224.759 | 2.08% |
| 不均匀 | 偏斜 | 224.770 | 222.527 | 1.00% |

形状、输出和状态指纹在四轮一致。服务用现有
`mnbt8192-qnorm-route` profile 重建，沿用原来的
`prefill_moe_route_metadata=true`。有效 V2 样本的 trace
核对 `prefill_310p_route_histogram`、
`prefill_310p_route_scatter_maps` 和
`prefill_310p_route_merge_maps`。
本轮结论对应单 rank target prefill 代理。

## 39. GMM1 索引式 INT8 搬入

对照在 GMM1 前调用 `index_select`，将唯一 token 的 INT8
激活扩展为按 expert 排列的矩阵。候选用同一份 sorted→token
映射，在 AscendC 算子的 M tile 搬运时直接读取原始行。
每次读入的索引区间按 32B 外扩。INT8 行为 2048B，DMA
从每个源行边界直接写入对应 UB 行。逐 token FP32 scale
仍按现有路径先排序，两侧运行相同的 Cube、反量化和尾部。
8192×top8 时省去 128 MiB 排序暂存的 GM 写入和重读，
唯一激活约 16 MiB，实际缓存命中取决于路由。

使用同一个 `quant16-fused-epi-scale` 构建，额外指定
`-DREPLAYSSM_GMM1_INDEXED_PROBE=ON`。第一轮 CMake
未解析 Torch package，使用容器中 torch 的真实
`Torch_DIR` 复配后成功。两侧保留 FP32 权重 scale。

```bash
gmm=experimental/gmm_310p_ascendc
cmake -S "$gmm" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DGMM2_ABLATION=quant16-fused-epi-scale -DREPLAYSSM_GMM1_INDEXED_PROBE=ON
cmake --build "$BUILD" -j1 --target replayssm_310p_prefill_gmm_torch
python3 "$gmm/bench_gmm1_indexed.py" \
  --library "$BUILD/libreplayssm_310p_prefill_gmm_torch.so" \
  --output "$RESULTS/gmm1-indexed.jsonl"
```

Ascend310P3 卡 0、驱动 26.2.rc1、CANN 9.2.1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7，合成 35B-A3B
TP2 单 rank，256 expert/top8、K2048/N512。四种行数和
三种路由共 12 组全部逐位一致。每轮预热 5 次、采样
20 次 NPU Event，表内取 A/B/B/A 同路径两轮 p50 的中位数。
两路均包含 GMM1，基线额外包含 INT8 `index_select`。
路由、动态量化、逐 token scale 排序和后续 GMM2 在计时外。

| 行数 / 路由 | 展开后 GMM1 (ms) | 索引式 GMM1 (ms) | 降幅 |
| --- | ---: | ---: | ---: |
| 6144 均匀 | 4.319 | 3.371 | 21.95% |
| 6144 偏斜 | 3.735 | 3.265 | 12.58% |
| 8192 均匀 | 5.762 | 4.205 | 27.02% |
| 8192 偏斜 | 4.788 | 4.151 | 13.30% |
| 8192 单专家 | 4.487 | 3.435 | 23.44% |

当前为独立实验入口。框架接入需将唯一激活和正映射
从现有 310P prequant dispatcher 传到 GMM1，逐 token scale、
逆映射、后续合并与 TP 通信继续使用现有定义。组合收益
需要在同一条真实分派链路上复测。

## 40. GMM1 索引搬入接入 310P MoE 分派

带 `gmm1_indexed` 注册的库由 `mnbt8192-indexed-gmm1`
构建。原有 TP2 target prefill 筛选通过后，dispatcher 将唯一
INT8 激活和按专家排序的源 token ID 传给 GMM1。两条路径使用
相同的逐 token FP32 scale、专家分组和输出合并。旧库继续走
展开式 GMM1。设备单算子复验 128/513/6144/8192 行、
均匀/偏斜/单专家共 12 案，全部逐位一致。

四层代理沿用第 37 节环境和三层 GDN、一层全注意力，调用实际
310P dispatcher、MLP 输入构造、W8A8 hooks 和 token combine。
权重为合成 35B-A3B W8A8 TP2 单 rank，D2048/I256、
256 expert/top8，前缀初始化，纯 target prefill。本组无 draft、
verify、flush、TP 通信或服务并发。两边共享同一个 GMM 二进制
和稳定路由 V2，只有 GMM1 是否先做激活扩展不同。
A/B/B/A 各预热 4 次、同步 wall 采样 10 次。下表取各侧两次
p50 的中位数，单位 ms。

| 有效输入行数 / 分段 | 路由 | 展开式 | 索引式 | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 8192 对齐前缀 | 均匀 | 221.418 | 216.211 | 2.35% |
| 8192 对齐前缀 | 偏斜 | 218.522 | 215.454 | 1.40% |
| 8192 不均匀 | 均匀 | 221.801 | 216.240 | 2.51% |
| 8192 不均匀 | 偏斜 | 218.413 | 215.730 | 1.23% |
| 6144 对齐前缀 | 均匀 | 164.631 | 160.600 | 2.45% |
| 6144 对齐前缀 | 偏斜 | 161.134 | 159.280 | 1.15% |

6144 query 拆分为 1536/1472/1536/1600。六案的最终输出、
MoE 路由、GDN checkpoint、conv/SSM backing 与全注意力 KV
哈希均逐位一致。8192 最大临时激活约 727 MiB，两侧相同。
真实 TP2 仍按第 8、21 节验收。

另抓 8192 对齐前缀、均匀路由的两份单 forward trace。
展开式有四次 INT8 GatherV2，合计 6.121 ms，索引式无该任务。
四次 GMM1 从 16.512 ms 降至 16.351 ms，FP32 scale gather
均约 1.10 ms。全部设备任务由 500 次/220.941 ms 降到
496 次/214.569 ms，降幅 2.88%。两侧状态哈希逐位一致。
设备任务和采用 profiler 内单次 forward，同上表同步 wall
采样的口径分别记录。

索引版同一份 trace 中，`8192×2048` FP16 RMSNorm
八次合计 7.726 ms，占该代理全部设备任务约 3.6%。
标量单元合计 6.940 ms，vector 合计 3.250 ms，
该形状的执行单元计时存在重叠。可用 6144/8192 行、
普通及 Gemma gamma 语义的独立 RMSNorm 消融判断剩余收益。

### 索引 GMM1 镜像核验

`8e70bb6` 增量镜像 `sha256:3f8bd2dcc641…` 安装了板测用
legacy H/O 扩展及 ACLNN 包，严格前置检查确认两项 H/O
注册和五组优化库的实际映射。`gmm1_indexed=true`。
路由 22 案与索引 GMM1 12 案逐位匹配。长度 111/2082
的整段 GDN smoke 三项通过，输出相对 L2 约 4.55e-4
（与独立 CPU chunk reference 比对）。首次 smoke 与另一
容器的设备枚举冲突，返回 EL0020，串行复测成功。

## 41. 2048 hidden RMSNorm 与 Gemma 残差融合

板测为 110 Ascend310P3，CANN 9.2.1、驱动 26.2.rc1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7。合成 35B-A3B
TP2 单 rank target prefill，FP16 x、非单位 Gemma gamma，
epsilon 1e-6。无实际 TP 通信、MTP、并发或 flush。
基线使用原生 RMSNorm 和独立 FP16 Add→RMSNorm。候选用
两级 BlockReduceSum 加 WholeReduceSum、FP32 逆 RMS；
tile8 保留 FP32 原值，tile16 复用平方缓冲后重做 Cast。
融合版先产生 FP16 残差和，在 UB 内供归一化读取，同时
把同一份残差写回 GM。源码使用 M200 对齐搬运。
[Ascend C BlockReduceSum](https://www.hiascend.com/doc_center/source/en/CANNCommunityEdition/900/API/ascendcopapi/atlasascendc_api_07_0084.html)

初版用 seed 77。按 A/B/B/A 各预热 5 次、NPU Event
采样 25 次，下表取两轮 p50 的中位数，单位 ms。128 行的
tile 单算子和融合版均未取得稳定正收益，后续重点为 6144–8192 行。

| 输入行数 | RMSNorm 原生 | tile8 | tile16 | 分开 Add→RMSNorm | CANN AddRmsNorm | 保留舍入点的融合 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6144 | 0.852 | 0.469 | 0.464 | 1.292 | 0.753 | 0.726 |
| 8191 | 1.089 | 0.582 | 0.580 | 1.666 | 0.967 | 0.923 |
| 8192 | 1.089 | 0.607 | 0.590 | 1.669 | 0.951 | 0.921 |

输入 8192 行时，tile16 输出差异为 385/16,777,216，
相对 L2 为 3.45e-6。保留舍入点融合的残差逐元素相同，
输出差异为 410/16,777,216，相对 L2 为 3.29e-6。
CANN AddRmsNorm 按同一参考的残差也逐元素相同，
但输出差异为 4,300,386/16,777,216，相对 L2 为
3.55e-4。安装的 CANN `add_rms_norm.h` 的 310P half
分支在归一化结果转 FP16 后才乘 gamma，和独立 RMSNorm
路径的结果一致性需要单独验证。

折半版按 CANN 9.2.1 宽行 RMSNorm 的归约顺序，
逐行先相加相对的两半，最后一档折叠写成紧凑的
`tileRows×64`，一次 WholeReduceSum 得到所有行的和。
对所有已测行数（1/128/6144/8191/8192）及两个 seed
（77/101），tile8、tile16 和残差融合的输出及 inverse RMS
均逐元素与分开参考一致，融合的残差也逐元素匹配。
首次 Python 运行被同目录的 `profile.py` 遮蔽标准库，
改用独立文件名后复验通过，NPU 二进制未重建。

| 模式 | 8192 行 NPU Event p50 两 seed 范围 (ms) | 设备任务中位数 (ms) |
| --- | ---: | ---: |
| 原生 RMSNorm | 1.072–1.090 | 0.954 |
| 折半归约 tile8 | 0.664–0.674 | — |
| 折半归约 tile16 | 0.677–0.678 | 0.588 |
| 分开 Add→RMSNorm | 1.659–1.667 | 0.607 + 0.955 |
| 保留舍入点的折半融合 | 0.954–0.974 | 0.861 |

设备任务用独立 profile，8192 行、seed 77、预热 5 次，
每路抓 16 次。折半版 tile16 的 scalar 中位数 190.5 µs，
原生为 859.9 µs。首版块归约 tile16 为 493.5 µs，但输出
存在差异。折半融合保留原生舍入路径，设备任务时间较分开两
项的中位数之和低约 45%。各执行单元统计可能重叠。

四层代理进一步调用真实 `AscendGemmaRMSNorm310`
入口，A/B 均使用非单位 FP16 Gemma gamma 和同一个索引
GMM1、路由 V2、WY、Conv、Q RMSNorm 构建。三层 GDN
加一层全注意力，无 TP 通信、draft 或 verify。沿用第 40 节
的三种 query 分段和两种路由。A/B/B/A 各预热 4 次、同步
wall 采样 10 次，下表为两轮 p50 的中位数。

| 输入 | 路由 | 原生 (ms) | 折半融合 (ms) | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 8192 对齐前缀 | 均匀 | 216.691 | 213.480 | 1.48% |
| 8192 对齐前缀 | 偏斜 | 215.955 | 211.583 | 2.02% |
| 8192 不均匀 | 均匀 | 217.248 | 213.806 | 1.58% |
| 8192 不均匀 | 偏斜 | 216.130 | 211.506 | 2.14% |
| 6144 对齐前缀 | 均匀 | 162.456 | 158.320 | 2.55% |
| 6144 对齐前缀 | 偏斜 | 159.764 | 155.894 | 2.42% |

六组输出、路由、GDN checkpoint、conv/SSM backing
与全注意力 KV 哈希全部逐位匹配。8192 的四层代理峰值临时
分配下降约 95 MiB。生产候选 `mnbt8192-hidden-norm`
启用 FP16、宽度 2048、4096–8192 行的 target prefill
Gemma 入口，沿用原生折半顺序和 tile8。

8192 对齐前缀、均匀路由另抓单 forward 设备 trace。
四次纯 RMSNorm 和四次残差融合都命中，八次原生
`8192×2048` RMSNorm 与四次对应的 residual Add 消失。
相关设备任务和为 10.056→5.706 ms，全部任务共
504→500 次、215.999→213.877 ms（−0.98%）。
单帧其余任务和增加约 2.23 ms，含 Slice、GMM1 与
GMM2 的样本差异。设备任务口径与 A/B/B/A 的 wall
采样分别记录。真实 35B TP2 服务仍按第 8、21 节验收。

### Hidden RMSNorm 镜像前置检查

`e00dc41` 的候选镜像为 `sha256:1f7a55d10223…`。
在 110 卡 0、Ascend310P3、CANN 9.2.1、torch_npu
2.10.0.post7 上，镜像内严格检查映射到 legacy H/O
和全部 prefill 库，hidden RMSNorm bundle 摘要为
`3d67fefa86dddf24adf0fb782e6695a44169ec4869865985749f71953f7ec88c`。
4096/6144/8191/8192 行、seed 77、FP16 2048 宽，
折半 tile8/tile16 及融合输出和 inverse RMS 均逐元素匹配。
融合的残差也逐元素匹配。该检查仅运行独立算子。

服务配对脚本会检查两侧记录的 `hidden_norm_bundle_sha256`。
增量重建时，安装脚本清理 profile 未选择的六个可选
prefill 库文件。临时目录复现 baseline、Q RMSNorm＋路由、
完整候选三种安装路径，选中的库被更新，目录中的其他二进制
保留。

## 42. Hidden RMSNorm 的输入预取

以第 41 节折半 tile8 为对照。两个 FP16 输入区交替装入下一个
tile。融合路径在本 tile 的残差加法读取完成后预取下一 tile 的
残差输入。首次构建在 65 行时有 8 个 inverse RMS 元素不匹配，
输出仍匹配。预取提前发出后，原来的单份 FP32 inverse 区可能
在前一轮 MTE3 完成之前被重写。第二版给这一区也做双缓冲，
由 MTE3→MTE2 事件保护对应的复用。纯 RMSNorm 和融合路径的
UB 分别为 214400 和 247168 字节，绑定仍检查设备可用容量。

测试从 `7401a5f` 加候选修改构建，110 卡 0、Ascend310P3、
驱动 26.2.rc1、CANN 9.2.1、torch 2.10.0+cpu、torch_npu
2.10.0.post7。合成 Qwen3.6-35B-A3B W8A8 TP2 单 rank
FP16 hidden，宽度 2048，单次算子调用。两 seed 77/101，
4 种大行数。每种顺序预热 8 次、NPU Event 采样 35 次，
下表为两 seed 分别计算的降幅范围。

| 行数 | 纯 RMSNorm p50 降幅 | Add→RMSNorm 融合 p50 降幅 |
| ---: | ---: | ---: |
| 4096 | 14.79%–15.54% | 2.85%–3.76% |
| 6144 | 21.48%–24.02% | 7.58%–8.90% |
| 8191 | 19.25%–20.29% | 7.37%–7.85% |
| 8192 | 20.04%–21.10% | 7.80%–7.94% |

8192 行纯路径约 0.644–0.653→0.508–0.522 ms，融合路径
0.932–0.947→0.858–0.873 ms。13 个 tile 和核分配边界
（1/8/9/55/56/57/63/64/65/71/72/73/97）全部通过。
所有已测行数的输出、inverse RMS 和融合残差与折半对照逐位一致。
测量范围为独立算子，无 TP 通信、投机推理和服务并发。

随后重新构建带预取入口的 Torch 库，65 和 8192 行的两个入口
均与直接调用预取 kernel 逐位相同。复用旧 CCE 构建目录时 linker
报对象无法识别，改用空构建目录后通过。四层代理用同一完整 bundle，
控制组调用不预取的折半 tile8，候选在 Gemma prefill 入口选择预取。
索引 GMM1、路由 V2、Q RMSNorm、WY、Conv 和 legacy H/O 相同。
A/B/B/A 各预热 4 次、同步 wall 采样 10 次，六组的最终输出、
MoE 路由、GDN checkpoint、conv/SSM backing 和全注意力 KV
指纹全部相同。

| 经过 prefill 的有效行数 | 路由 | 对照 p50 (ms) | 预取 p50 (ms) | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 8192 对齐前缀 | 均匀 | 212.238 | 210.914 | 0.62% |
| 8192 对齐前缀 | 偏斜 | 210.942 | 209.919 | 0.48% |
| 8192 不均匀 | 均匀 | 212.659 | 211.412 | 0.59% |
| 8192 不均匀 | 偏斜 | 211.447 | 209.914 | 0.73% |
| 6144 对齐前缀 | 均匀 | 157.897 | 156.511 | 0.88% |
| 6144 对齐前缀 | 偏斜 | 155.627 | 154.541 | 0.70% |

此处为单 rank 的三层 GDN 和一层全注意力代理。
8192 对齐前缀、均匀路由另抓两侧单 forward 设备 trace。
两侧各调用四次纯 RMSNorm、四次残差融合。对应任务累计
5.602→4.764 ms（−14.95%），全部任务同为 500 次，
累计 211.070→210.009 ms（−0.50%）。两侧最终输出及
缓存指纹仍逐位一致。
真实 TP2 服务按第 8、21 节验收。

## 43. Compute WY 前代固定 128 维

以 `7401a5f` 运行环境中的 Vector suffix 库为对照，只在
K/V 均为 128 时将两条 RHS 各两次 MulAddDst 的维度和
stride 编译为常量。Group Gather、更新顺序和同步保持相同。
110 卡 0、Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7。单 rank 合成 Qwen3.6-35B-A3B
TP2 prefill，B1、HK8/HV16、chunk64。A/B/B/A 各预热
5 次、NPU Event 采样 30 次，取两轮 p50 的中位数。

| 行数 | Vector suffix (ms) | 固定 128 维 (ms) |
| ---: | ---: | ---: |
| 128 | 0.4112 | 0.4215 |
| 6144 | 9.3420 | 9.3483 |
| 8192 | 12.4036 | 12.4124 |

尾块 6144/8192 预热 5 次、采样 16 次，分别为
9.3842→9.3574 / 12.4276→12.4293 ms。D64、B2 与 2048 行
也通过 smoke，所有匹配用例的 Q/K/W/U/G 指纹逐位一致。
首次启动导入了缺少 `seq_ranges` 的旧 Python 包，在发算子前退出。
用服务候选相同的 Python 路径重试，两个已构建的二进制保持不变。
固定维度没有测出大行数收益，保留原 Vector suffix 路径。

## 44. 输出投影与全注意力 QKV 的 ND/NZ 布局

基于第 42 节四层代理的 8192 行 trace，FP16
`8192×2048` 输入、NZ 权重对应的两种剩余大矩阵为
`N=2048` 输出投影与 `N=4608` 全注意力 QKV。分别测试
原生 ND 输入、在线转 NZ、补一行再裁切和每段最多 4096
行的原生 linear 加拼接。计时包括布局转换、补行或拼接。

```bash
python3 -m experimental.qkv_matmul_310p_ascendc.bench_native_tails \
  --device 0 --rows 6144 7680 8192 --output-widths 2048 4608 \
  --split-rows 4096 --pad-row --warmup 5 --repeats 25 \
  --output "$RESULTS/attention-projection-native.json"
```

Ascend310P3 卡 0、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7。源码为 `7401a5f` 加探针修改。
单 rank 合成 Qwen3.6-35B-A3B W8A8 TP2 的 FP16 投影，
K2048，无通信、MTP 或服务并发。以正反顺序各预热 5 次、
同步 wall 采样 25 次，表为两组 p50 的中位数，单位 ms。

| M | N | ND | 转 NZ | 补一行 | 分段与拼接 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6144 | 2048 | 1.504 | 2.226 | 2.029 | 1.722 |
| 7680 | 2048 | 1.941 | 2.246 | 2.373 | 2.030 |
| 8192 | 2048 | 2.053 | 2.667 | 2.638 | 2.159 |
| 6144 | 4608 | 3.907 | 3.836 | 3.597 | 3.829 |
| 7680 | 4608 | 4.479 | 4.682 | 4.534 | 4.360 |
| 8192 | 4608 | 5.345 | 4.815 | 4.727 | 4.986 |

六组 shape 的各路径 FP16 输出指纹完全一致。2048 输出使用原
ND 路径。4608 输出的补行在 6144/8192 分别缩短约 7.9%/11.6%，
7680 略退化。8192 行增加约 64 MiB 算子临时分配峰值
（72.00→136.08 MiB），按 10 层全命中只能回收约 6.2 ms
独立同步 wall，候选继续保留原框架分派。

## 45. Conv1d 直接读取 QKVZ 列切片

Qwen3.6 在投影后将 `[tokens,6144]` 按列拆成
`[tokens,4096]` 的 QKV 和 `[tokens,2048]` 的 Z。在纯
prefill 快路径上，Conv1d 原入口先将 QKV 变成连续张量。
候选在现有 tile64 内核的 2D DataCopy 中传入 QKV 的物理行距。
权重、cache 和输出继续用各自的连续步幅。32B 对齐的基地址、
通道步长 1 和行距范围由绑定检查。改动使用原有的状态读写、
halo、Vector 累加顺序和同步。旧 bundle 及不支持的输入视图
沿用连续化入口。

从 `d6183f3` 同一分支的工作树构建候选。110 卡 0、
Ascend310P3、驱动 26.2.rc1、CANN 9.2.1、torch
2.10.0+cpu、torch_npu 2.10.0.post7。合成
Qwen3.6-35B-A3B W8A8 TP2 单 rank，FP16、宽度 4096、
物理行距 6144、带对齐的非零偏移。短边界和长分段、
冷暖请求交错、逆序 state slot。2 组连续和 5 组非连续
用例均与原生 Conv1d 的输出和 state 逐位一致，邻接输入
的哨兵与 state 保留槽也一致。

下表为复制＋tile64 与直接搬入的同库对照，A/B/B/A 各
预热 5 次、NPU Event 采样 30 次。state 复位在计时外。

| 行数及分段 | 复制＋Conv (ms) | 直接读取 (ms) | 降幅 |
| --- | ---: | ---: | ---: |
| 71 / 1,2,3,65 | 0.194 | 0.145 | 25.44% |
| 449 / 63,64,65,257 | 0.322 | 0.280 | 13.14% |
| 8192 对齐前缀 | 4.836 | 4.390 | 9.22% |
| 8192 不均匀 | 4.821 | 4.414 | 8.45% |
| 6144 四等段 | 3.654 | 3.335 | 8.73% |

8192 行省去一个 64 MiB QKV 临时张量。该容量是张量大小。
四层代理的实际峰值及端到端范围单独记录。现有混合批次先用
`index_select` 拆分 spec 和 non-spec 行，收益取决于实际
输入是否仍为 QKVZ 的非连续列视图。

独立构建设置 `REPLAYSSM_BUILD_PREFILL_CONV=ON`、
`REPLAYSSM_CONV_TILE_ROWS=64` 和 `REPLAYSSM_CONV_STRIDED_INPUT=ON`。
原生精度与时延命令使用 `--strided-input` 把 QKV 输入改成
带哨兵的列切片。

```bash
python3 -m experimental.chunk_gdr_310p_ascendc.smoke_prefill \
  --stage conv --device 0 --library "$CONV_BUILD/libprefill_310p_conv.so" \
  --strided-input --iterations 30 --conv-lengths 2064 2064 2064 2000 \
  --conv-lengths 2496 1952 1312 992 768 672 --conv-lengths 1536 1536 1536 1536
```

镜像以 `mnbt8192-strided-conv` 启用，配对对照为
`mnbt8192-hidden-norm`。运行时根据库的入口分派，
各 profile 的镜像保持独立可比较。

四层代理共用新的 Conv 库，通过 `--conv-input packed` 和
`--conv-input strided` 隔离分派。均启用第 42 节的 Gemma
预取、索引 GMM1、稳定路由 V2 等当前路径。A/B/B/A 每轮
4 次预热、10 次同步 wall 取样，以下为两轮 p50 的中位数。
六组最终输出、路由、GDN checkpoint、conv/SSM backing、
全注意力 KV 的指纹全部一致，测得的整段临时分配峰值相同。

| 输入 | 路由 | 复制＋Conv (ms) | 直接读取 (ms) | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 8192 对齐前缀 | 均匀 | 210.614 | 209.108 | 0.71% |
| 8192 对齐前缀 | 偏斜 | 210.001 | 208.035 | 0.94% |
| 8192 不均匀 | 均匀 | 211.458 | 209.251 | 1.04% |
| 8192 不均匀 | 偏斜 | 210.080 | 208.396 | 0.80% |
| 6144 对齐前缀 | 均匀 | 157.401 | 156.108 | 0.82% |
| 6144 对齐前缀 | 偏斜 | 154.718 | 153.768 | 0.61% |

8192 对齐前缀、均匀路由的配对单 forward trace 中，
三次 `[8193,6144]` 的 Slice 消失。同形状 Slice 任务
和 3.966→1.384 ms，三次 Conv 任务和 11.530→12.521 ms。
全部任务数 500→497，任务和 209.360→207.963 ms（−0.67%）。
两次 trace 的输出和状态指纹一致。收益来自少做输入复制，
带行距的 Conv 内核在该 trace 中单次执行时间更长。

从 `f25850c` 构建两份 110 本地镜像
`replayssm-310p-dflash:codex-hidden-norm-f25850c` 和
`replayssm-310p-dflash:codex-strided-conv-f25850c`。
镜像 ID 分别以 `adfa9adc2eed` 和 `eabd3af8b772` 开头。
实际导入和进程映射检查中，只有 `conv_bundle_sha256`
和 `conv_strided` 不同。65 边界布局和 8192 行场景的
Conv 输出与缓存两侧各 2/2 通过，候选的 hidden RMSNorm
在 65/8191/8192 行输出、inverse RMS 和舍入残差也逐位
匹配。测试使用 310P3 卡 0、CANN 9.2.1、torch
2.10.0+cpu、torch_npu 2.10.0.post7。镜像 smoke
覆盖库加载与单算子，真实 TP2 服务按第 8 节验收。

## 46. Qwen GDN 输出投影直接读取 gate

310P worker patch 在 Qwen 的 `_output_projection` 入口
读取原始 Z 视图。只在 target prefill、原生 310P norm
在 gate 之前执行、SiLU、FP16 `[tokens,16,128]` 和行距
6144 的情况下使用第 24 节 gate-only 内核。原生 RMSNorm
及 FP16 的 SiLU 舍入点保留。旧镜像或未注册库沿用原始
分派。新 profile `mnbt8192-gdn-gate` 叠加在
`mnbt8192-strided-conv` 之上。

上板入口验证使用 `005d4b6` 加候选 Python 接入、
原 gate-only 内核的 CANN 9.2.1 构建。110 卡 0、
Ascend310P3、torch 2.10.0+cpu、torch_npu
2.10.0.post7，合成 Qwen3.6-35B-A3B TP2 单 rank
输入。通过实际的 RMSNormGated OOT 注册构造 norm，
再调用 Qwen 已安装的 worker patch。4096/8192 两种
行数分别验证 prefill 选择了候选，decode、draft、
模拟 capture 状态和 sigmoid 走原路径，10 项输出均与
原投影逐位相同。此处以恒等映射代替后续输出 linear，
范围仅包含该入口的归一化与门控。

### 折半归约的完整融合

使用同一台 110 服务器的 Ascend310P3 卡 0、CANN 9.2.1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7，`8194b6a`
加 mode 5 实验源码。CANN 原生 `rms_norm_merge_n.h`
和 `reduce_common.h` 的实现先按 lane 折半相加，再归约，
最后使用 Sqrt/Div。候选按此顺序在 FP32 运算，保留
原生 norm、SiLU 和输出乘法各阶段的 FP16 舍入点。

合成 35B-A3B TP2 单 rank 单算子探针，16 heads、
宽度 128，样本包括 5/65/4096/6144/8191/8192 行，
以及近零、全零、较大幅值和非单位 gamma。
8192 用两份种子。七组 gate-only 和完整融合均与原生
输出逐位一致。大规格各模式预热 6 次，交错采样 30 次，
下表为 NPU Event p50，单位 ms。

| token 行数 | 原生链路 | 门控融合 | 完整融合 |
| ---: | ---: | ---: | ---: |
| 4096 | 1.434 | 1.189 | 0.967 |
| 6144 | 2.018 | 1.712 | 1.399 |
| 8191 | 2.660 | 2.234 | 1.836 |
| 8192，seed 77 | 2.674 | 2.245 | 1.830 |
| 8192，seed 101 | 2.674 | 2.240 | 1.834 |

首轮四层候选被格式检查拒绝。复现确认 chunk GDN 输出
是连续线性存储，CANN 格式号为 0；Z 和权重为 ND。修正
后允许该连续输入使用 0 或 2，保持对分块物理格式的限制。

修复后的配对四层代理使用三层 GDN 和一层 target 全注意力，
合成 35B-A3B TP2 单 rank，公共前缀缓存，合计 6144 或
8192 行。三个模式共用同一算子库文件，Gemma 预取、strided
Conv、GMM1 索引搬入、路由 V2 与 legacy H/O 保持启用。
A/B/C/C/B/A 各预热 4 次、同步 wall 采样 10 次。
各版本两轮 p50 的中位数如下，单位 ms。所有六组的最终
输出、MoE 路由、GDN checkpoint、conv/SSM backing
及全注意力 KV 指纹均一致。

| 分段 | 路由 | 原生门控 | 门控融合 | 完整融合 |
| --- | --- | ---: | ---: | ---: |
| 8192 对齐前缀 | 均匀 | 209.421 | 207.794 | 207.855 |
| 8192 对齐前缀 | 偏斜 | 208.449 | 206.666 | 206.531 |
| 8192 不均匀 | 均匀 | 209.860 | 207.463 | 207.824 |
| 8192 不均匀 | 偏斜 | 208.623 | 206.853 | 206.520 |
| 6144 对齐前缀 | 均匀 | 155.856 | 155.225 | 154.128 |
| 6144 对齐前缀 | 偏斜 | 153.400 | 152.962 | 152.441 |

8192 的两个融合路径对四层 wall 改善约 0.75%–1.14%。
完整融合单算子更快，四层中的两种融合差小于 0.37 ms。
实际 Qwen 入口板测与设备 trace 用于决定镜像候选。

8192 对齐前缀、均匀路由的单 forward trace，三路指纹
一致。全部任务数依次为 497、488、485，设备任务和分别为
209.060、205.634、204.601 ms。门控融合和完整融合都去掉
三次 Z 列复制，完整融合还吸收三次 `[131072,128]` 的
原生 RMSNorm，约 2.511 ms。新 kernel 的三次任务和
在两候选中分别为 3.846 和 5.279 ms。完整融合在该 trace
回收 4.459 ms，作为候选镜像的优先路径。旧的实验绑定
只注册 `forward` 时，独立 gate-only 路径仍可使用。

同版 mode 5 另通过实际 Qwen RMSNormGated OOT 入口
的 4096/8192 行回归。两组 prefill 选中完整融合，
decode、draft、模拟 capture 和 sigmoid 进入原入口。
十项 FP16 输出逐位一致。随后用 CANN 9.2.1 从
`a087f80` 工作树构建命名绑定。前置检查从同一 staged
bundle 映射绑定及设备库，确认 `gated_norm_folded=true`。
4096/6144/8191/8192 行重跑同五路实际 Qwen OOT 入口，
20 项输出均逐位一致。

## 47. 混合 GDN 的 Conv1d 直接读取请求跨度

基于 `a087f80` 工作树的 indexed Conv1d 消融，复用
64 行 Conv tile、FP32 计算和原本的 cache 边界。
MRv1 稳定分区保证同一请求的 query 行在原 QKVZ 投影中
连在一起。按请求从现成 INT64 索引读取输入起点，以
32B 对齐跨步搬运，向原有打包布局写输出。只比较
`index_select + Conv1d` 与 indexed Conv1d。两边同权重、
相同 warm/cold 会话和状态槽，输入步长 6144。
边界覆盖非零对齐 input offset、非零索引 offset、1/2 行尾部、
8192 行下的 4/48 个 K7 verify 请求。四案输出、状态和哨兵
槽均逐位通过。

110 卡 0，Ascend310P3、CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7。合成 35B-A3B TP2 单 rank。
A/B/B/A 每轮 5 次预热、25 次 NPU Event。
下表取各模式两轮 p50 中位数，单位 ms。

| 总行数 | K7 verify 请求 | Gather→Conv | Indexed Conv | 降幅 |
| ---: | ---: | ---: | ---: | ---: |
| 163 | 4 | 0.545 | 0.655 | −20.20% |
| 6144 | 4 | 4.211 | 3.323 | 21.08% |
| 8192 | 4 | 5.539 | 4.396 | 20.64% |
| 8192 | 48 | 5.350 | 4.217 | 21.18% |

小规格退化，候选分派仅试验 4096 以上的 non-spec 行。
后续配对使用已启用 IndexCopy 的实际混合 GDN core，
只更换 Conv 分派，独立捕获 IndexSelect 和 Conv 的任务时间。

实际 `_forward_core` 使用同一环境，DFlash K7、align
缓存、grouped RGDR，两侧都启用 IndexCopy。
4 个 prefill 请求分别与 4/48 个 verify 请求混排，
总行数都为 8192。候选只替换 prefill 的 QKV 搬运
与 Conv1d。A/B/B/A 每轮预热 4 次、同步 wall 样本
12 次，每轮重置缓存。两组的 GDN 输出、conv/SSM
缓存指纹与对照逐位一致，保留槽也未改写。

| Verify 请求 | Gather→Conv (ms) | Indexed Conv (ms) | 降幅 |
| ---: | ---: | ---: | ---: |
| 4 | 29.976 | 28.702 | 4.25% |
| 48 | 31.655 | 30.512 | 3.61% |

独立单 forward trace 中，IndexSelect 从 8 次降到 6 次，
耗时和约 2.58→0.96 ms。Conv 自身耗时和增加约
0.33–0.38 ms，设备任务和分别从 29.164→27.838 ms
和 30.846→29.529 ms。

构建 profile `mnbt8192-indexed-conv` 增加索引式绑定。
对照 `mnbt8192-gdn-gate`，两侧统一开启
`prefill_gdn_index_ops`。在已有 GDN core 探针命令加
`--compare-indexed-conv` 可复现。真实服务需要在两 rank
确认实际混合批次、每条路径命中率和端到端表现。

补充镜像回归使用 `3c3f293`、同一个已核验的 strided Conv
底镜和相同 Python 源码。两个镜像分别标记为
`mnbt8192-gdn-gate` 和 `mnbt8192-indexed-conv`。
进程实际加载的 bundle 比对只有 Conv SHA256 与
`conv_indexed` 改变。候选的 Qwen 投影分派 20 组均通过。
在候选镜像内用同一份库切换 gather/indexed 分派，
110 第一颗 310P3 上复测同样的 8192 行合成 TP2 单 rank、
align 缓存和 grouped RGDR。各轮预热 4 次，同步 wall
采样 12 次，取 A/B/B/A 两轮 p50 中位数。

| Draft K | Verify 请求 | Gather→Conv (ms) | Indexed Conv (ms) | 降幅 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 4 | 30.699 | 29.517 | 3.85% |
| 5 | 48 | 32.200 | 30.839 | 4.23% |
| 7 | 4 | 29.979 | 28.632 | 4.49% |
| 7 | 48 | 31.646 | 30.322 | 4.18% |

四组输出、两类缓存和保留槽指纹全部逐位一致。两份镜像
都完成库加载检查。此组性能口径为候选镜像内的 GDN core。

## 48. GDN 门控归一化的输入预取

以 `a087f80` 工作树 mode 5 为对照。候选将 FP16 x 和 Z
的输入区各分为两块，提前搬下一 tile。原来的 tile 末尾
`PIPE_ALL` 保证下一次读取和前一块输出区的生命周期。
不改归约、Sqrt/Div、SiLU 或 FP16 舍入顺序。
带预取的 UB 多占 32 KiB。

同一台 110 卡 0、Ascend310P3、CANN 9.2.1、torch
2.10.0+cpu、torch_npu 2.10.0.post7，使用第 46 节
的合成 TP2 单 rank 探针和同样的异常幅值样本。
A/B/B/A 各 7 案，单个构建内部各大规格 6 次预热，
NPU Event 交错采样 30 次。28 案的两种融合模式都
与各自的原生结果逐位一致。表中为 mode 5 各版本两次
p50 的中位数，单位 ms。

| token 行数 | 无预取 | 预取 | 降幅 |
| ---: | ---: | ---: | ---: |
| 4096 | 0.958 | 0.865 | 9.77% |
| 6144 | 1.403 | 1.283 | 8.59% |
| 8191 | 1.829 | 1.638 | 10.43% |
| 8192，seed 77 | 1.832 | 1.638 | 10.56% |
| 8192，seed 101 | 1.834 | 1.635 | 10.83% |

四层配对沿用第 46 节的输入、算子组合和单 rank
环境。两份 runtime 只有门控设备库不同。
A/B/B/A 每轮预热 4 次，同步 wall 采样 10 次。
首轮 launcher 覆盖了 CANN 的 Python 路径，ACL 在
导入 `tbe` 时退出，尚未发算子。保留原始堆栈后
修复路径拼接再重跑。四轮全部通过，六组最终输出、
专家路由、checkpoint、conv/SSM 缓存和 attention KV
指纹与对照逐位一致。

| 分段 | 路由 | 无预取 (ms) | 预取 (ms) | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 8192 对齐前缀 | 均匀 | 207.333 | 206.025 | 0.63% |
| 8192 对齐前缀 | 偏斜 | 206.692 | 205.158 | 0.74% |
| 8192 不均匀 | 均匀 | 207.188 | 205.845 | 0.65% |
| 8192 不均匀 | 偏斜 | 206.685 | 205.048 | 0.79% |
| 6144 对齐前缀 | 均匀 | 154.369 | 153.799 | 0.37% |
| 6144 对齐前缀 | 偏斜 | 152.514 | 151.803 | 0.47% |

8192 对齐前缀、均匀路由的两份独立 trace 指纹逐位
一致，均为 485 次任务。门控 kernel 三次累计
5.258→4.677 ms。全部设备任务和 204.119→203.792 ms。
`mnbt8192-gdn-prefetch` 在 `mnbt8192-indexed-conv`
上只打开该预取编译项。命名绑定与新 kernel 的镜像
前置检查单独进行。

## 49. Conv1d 直接写回连续 Q/K/V

以 `8fd5c92` 的 indexed/strided Conv1d 为对照，
仅改变输出地址与每段的 DataCopy 写回行距。
4096 个通道分为 1024/1024/2048 三段，256 通道 tile
只写一段，三个位置都对齐 32B。继续沿用 64 行 tile、
原计算、SiLU、FP16 舍入和 conv state 写回。对照按
MRv1 的实际重排方式把三段依次展平再拼接，候选直接
产出同一连续存储。

110 的第二颗 Ascend310P3，CANN 9.2.1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7，合成
35B-A3B TP2 单 rank。输入为步长 6144 的 QKV
切片，带非零对齐偏移。混合用例维持 verified
K7 的 4/48 请求跨度。A/B/B/A 每轮预热 5 次，
采样 25 次 NPU Event，state 复位在计时外。
一组边界和四个主规格的 Q/K/V、conv state 及
保留槽逐位一致。以下时延为各模式两轮 p50
中位数，单位 ms。

| 总行数 | Verify 请求 | Conv 加重排 | 直接写回 | 降幅 |
| ---: | ---: | ---: | ---: | ---: |
| 6144 | 4 | 4.575 | 3.354 | 26.68% |
| 8192 | 0 | 5.996 | 4.451 | 25.76% |
| 8192 | 4 | 6.001 | 4.414 | 26.45% |
| 8192 | 48 | 5.734 | 4.214 | 26.50% |

163 行的对照事件波动大，该组只作为精度边界。
框架候选限制在 4096–8192 prefill 行的目标几何。
后续用已有 GDN core 验证路径覆盖 K5、K7 及纯
prefill，检查组装后的输出、缓存和实际设备任务。

第 47 节的 indexed Conv 另通过 K5 快速回归。
在单独挂载第二颗卡的容器中使用可见索引 0。
第一次误用了不存在的宿主节点 `/dev/davinci1`。
改用 `/dev/davinci2` 后，第二次仍用了宿主逻辑
索引 1，ACL 初始化拒绝。修正为容器可见索引 0
后完成两个 8192 行的 K5 用例。4/48 verify 请求
各对应 24/288 verify 行，输出及两类缓存完全一致。
快速回归不作为性能对照。

第二颗 310P3 的 GDN core 复测保持 FP16、align、
grouped RGDR、同一份算子 bundle 和同一输出投影几何。
每案 A/B/B/A，各预热 4 次、同步 wall 采样 12 次，
state 复位在计时外。四个 prefill 请求中一个冷启动。
前四组 K5，末两组 K7。各案输出及完整 conv/SSM
缓存指纹逐位一致，保留槽未改写。

| 总行数 | Draft K | Verify 请求 | 原路径 (ms) | 直接写回 (ms) | 降幅 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 5 | 4 | 29.878 | 27.818 | 6.89% |
| 8192 | 5 | 48 | 30.501 | 28.864 | 5.37% |
| 8192 | 5 | 0 | 27.679 | 26.297 | 4.99% |
| 6144 | 5 | 0 | 20.219 | 18.934 | 6.36% |
| 8192 | 7 | 4 | 29.539 | 28.086 | 4.92% |
| 8192 | 7 | 48 | 31.198 | 29.587 | 5.16% |

六份配对 trace 每案少三次 Slice 和一次 Concat。
Conv 自身耗时变化有限，8192 行全任务和按用例减少
1.44–1.68 ms。新 profile `mnbt8192-direct-qkv`
仅在 `mnbt8192-gdn-prefetch` 上打开第三种 Conv1d
输出。用 `bench_mixed_gdn --compare-split-qkv --draft-k 5`
可复测该入口。四层或真实端到端时延另按
第 8、21 节同条件对照。

### 四层累计候选中的直接写回增量

以 `4bfc045` 的服务源码、`e2ae9b0` 的四层探针为准。
从已验证的 indexed Conv 镜像保留 GMM、WY、Q/hidden
RMSNorm 和路由库，叠加带 `forward_folded` 的门控预取
库和直接写回 Conv 库。实际加载检查确认只有 Conv 与
门控 bundle 和直接写回符号发生预期差异。Qwen 投影分派
20 组通过。第一次板测误用单算子阶段的门控 Python
和试验库，进入四层链路时在 `folded` 参数处报错；
换成具名门控算子和上面版本的 Python 后重新测量。

Ascend310P3 第二颗卡，CANN 9.2.1、torch 2.10.0+cpu、
torch_npu 2.10.0.post7。三层 GDN、一层全注意力、四层
生产路由的 W8A8 MoE，使用合成的 35B-A3B TP2 单 rank
分片和已有 prefix state。两侧保持相同库与分派，
`--conv-output packed` 对比 `--conv-output split`。
各轮预热 4 次、同步 wall 采样 10 次，缓存复位在计时外，
表中为 A/B/B/A 同侧两轮的 p50 中位数。六组输出、路由、
全注意力 KV、GDN conv/SSM 和 checkpoint 指纹逐位一致。

| Prefill 行数和分段 | 路由 | 拼接 (ms) | 直接写回 (ms) | 降幅 | 临时分配峰值减少 |
| --- | --- | ---: | ---: | ---: | ---: |
| 8192 对齐前缀 | 均匀 | 211.929 | 205.015 | 3.26% | 64 MiB |
| 8192 对齐前缀 | 偏斜 | 210.281 | 203.950 | 3.01% | 64 MiB |
| 8192 不均匀分段 | 均匀 | 210.898 | 205.253 | 2.68% | 64 MiB |
| 8192 不均匀分段 | 偏斜 | 211.432 | 204.008 | 3.51% | 64 MiB |
| 6144 对齐前缀 | 均匀 | 156.528 | 153.723 | 1.79% | 48 MiB |
| 6144 对齐前缀 | 偏斜 | 154.888 | 151.439 | 2.23% | 48 MiB |

这里的峰值是代理 forward 期间的 PyTorch 临时分配。
固定输入为 prefill，不含真实 TP 通信、draft 和服务调度。
另外为 8192 行的两种分段各捕获一次均匀路由 forward。
探针逐位一致，设备任务和分别为
205.792→201.039 ms、206.098→200.695 ms。
三次原有 Conv 均换成 `prefill_310p_conv_split_qkv`，
每次各少三次 Slice 和一次 Concat。其余 kernel 次数一致。

镜像 `codex-direct-qkv-4bfc045` 的短 ID 为
`04090e4805fa`，profile 为 `mnbt8192-direct-qkv`。
在该镜像内重新加载库并执行 8192 行的 K5/K7 混排，
4 个 prefill 请求加 4 或 48 个 verify 请求。仍用
align、grouped RGDR、合成 TP2 单 rank 和第二颗卡。
A/B/B/A 各 4 次预热、8 次同步 wall 采样。K5
分别为 29.488→27.943 / 31.930→29.813 ms，
K7 为 29.744→27.969 / 31.123→29.927 ms。
四组输出、conv/SSM 缓存和保留槽逐位一致。
两侧仅切换同一镜像中的 Conv 输出方式。

## 50. WY 合并 Gather 的上板消融

用 `69af559` 的 Vector suffix 路径作对照。保持 64 行
chunk、FP32 前代和每个元素的列累加顺序。一个候选把相邻
两组系数合并 Gather，在两块既有 UB 内分别广播。另一个
候选一次把全部 2,304 个 FP32 系数 Gather 到已释放的
半精度 staging，占 9 KiB。后者仍逐组广播，减少了
七次 Gather 与对应的同步。两案均未增加 UB 分配。
CPU 核对了所有有效行数共 43,680 个前代依赖访问。

110 的第二颗 Ascend310P3、CANN 9.2.1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7。
合成 35B-A3B TP2 单 rank，HK8/HV16、K/V dim128，
B1、纯 WY。一次 Gather 对照以 A/B/B/A 执行，
每档预热 5 次、NPU Event 采样 25 次，取同侧
两轮 p50 中位数。

| WY 行数 | 原 suffix (ms) | 一次 Gather (ms) | 降幅 |
| ---: | ---: | ---: | ---: |
| 128 | 0.4964 | 0.4869 | 1.90% |
| 6144 | 9.4350 | 9.4272 | 0.08% |
| 8192 | 12.6146 | 12.5942 | 0.16% |

五个 WY 输出指纹全部一致。补测 dim64、B2 和 2048 行也
逐位一致，6144/8192 行带尾块的一组测量为
9.427→9.400 / 12.601→12.392 ms。8192 行不均匀分段
3601/3599/992，经实际 chunk GDN 和 legacy H/O 后，
输出及 checkpoint 逐位一致，一组同步 wall 为
23.635→23.217 ms。尾块和整层各只有一对，各档预热 5 次，
尾块采样 16 次，整层采样 12 次。

双组 Gather 的首次候选进程返回 launch error 207001。
同一二进制在空闲卡上单独复跑 128/8192 行成功，
与先前对照逐位一致。独立 p50 为 0.611/12.533 ms，
先前对照为 0.469/12.657 ms，两轮之间未做反序配对。
两个消融均未建立主负载的稳定时延收益，保留当前
`mnbt8192-direct-qkv` 的 WY 路径。

## 51. 最终镜像的 8192 行配对

两侧均用 `4bfc045` 的框架源码。对照为修复 legacy
GDN H/O 后的 `baseline` 镜像 `8a8d4c9ccdb6`，
候选为 `mnbt8192-direct-qkv` 镜像 `04090e4805fa`。
两侧实际映射的原生 C++ 与 opapi 指纹一致，OPP、
DFlash、grouped RGDR 产物和可导入的 Python 文件也
逐项相同。对照和候选的 prefill 扩展按各自 profile
加载。使用 110 的第二颗 Ascend310P3、CANN 9.2.1、
torch 2.10.0+cpu、torch_npu 2.10.0.post7。

合成 35B-A3B W8A8 TP2 单 rank，跑三层 GDN 和一层
全注意力，每层走实际 prefill MoE 分派。序列带
1536 行共享前缀，测 8192 行新 query。对齐组分为
2064/2064/2064/2000 行，不均匀组分为
2496/1952/1312/992/768/672 行。A/B/B/A 各预热
4 次、同步 wall 采样 10 次，取同侧两轮 p50 中位数。

| 分段 | MoE 路由 | baseline (ms) | candidate (ms) | 降幅 |
| --- | --- | ---: | ---: | ---: |
| 对齐前缀 | 均匀 | 301.808 | 203.449 | 32.59% |
| 对齐前缀 | 偏斜 | 296.138 | 201.356 | 32.01% |
| 不均匀 | 均匀 | 305.750 | 203.681 | 33.38% |
| 不均匀 | 偏斜 | 299.925 | 201.412 | 32.85% |

全部最终输出、MoE 路由、GDN checkpoint、conv/SSM
缓存和注意力 KV 指纹都逐位匹配。探针 forward
期间的 PyTorch 临时分配峰值少约 181–186 MiB。
两个均匀路由用例另各抓一对设备 trace。trace 轮次
只跑均匀路由，不均匀用例的初始化随机数据与计时
轮次不同。每个 profile 配对内保持相同输入、形状和
路由，输出亦逐位一致。

| 任务耗时和 (ms) | 对齐前缀 baseline→candidate | 不均匀 baseline→candidate |
| --- | ---: | ---: |
| 全部 | 298.560→201.717 | 299.822→202.212 |
| GMM2 | 47.706→17.101 | 47.553→17.023 |
| WY | 47.618→37.545 | 46.864→36.964 |
| MoE 路由元数据 | 11.877→1.821 | 11.865→1.824 |
| MatMulWeightNz | 38.355→29.550 | 38.076→29.504 |
| Target 分页注意力 | 28.907→24.142 | 32.451→24.374 |

两个设备窗口各减少 148 个任务，任务和分别下降
32.44% 和 32.56%。GMM2 是最大单项，之后是
WY 和 MoE 路由元数据。GMM1 kernel 本体增加
0.54–1.03 ms，Conv1d 本体基本持平，需和它们
移除的布局整理及搬运一起看。该结果为单 rank
四层 target prefill。真实 TP2 端到端及原始 3200 ms
设备任务和仍按第 8、21 节验收。

### 最终镜像的 K5 和 K7 混排 GDN

同一对镜像和设备。用目标 GDN 的 `_forward_core`
入口混排四个 prefill 请求，以及 4 或 48 个 verify
请求，总计 8192 行。两侧均启用 Mamba align、
前缀缓存语义和同一份 grouped RGDR。候选启用
prefill IndexCopy、紧凑 padding 和 indexed Conv1d
直接写回 Q/K/V。用同一组固定输入和初始缓存，
分别以 `--image-profile baseline` 和
`--image-profile candidate` 运行 `bench_mixed_gdn`。

| Draft K | Verify 请求 | baseline (ms) | candidate (ms) | 降幅 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 4 | 38.806 | 27.413 | 29.36% |
| 5 | 48 | 40.306 | 28.429 | 29.47% |
| 7 | 4 | 38.228 | 27.164 | 28.94% |
| 7 | 48 | 41.115 | 29.074 | 29.28% |

每轮预热 4 次、同步 wall 采样 10 次。K5 按 A/B/B/A
运行，每次在进程内各测两轮，取同侧四轮 p50 中位数。
K7 各测一个进程，取两轮 p50 中位数。四组前向
输出及 Conv/SSM backing 逐位一致，保留槽通过检查。
测量范围是混排 GDN core，包含本层 verify 与 prefill。
