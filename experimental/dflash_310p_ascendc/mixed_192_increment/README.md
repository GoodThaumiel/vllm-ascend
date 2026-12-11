# 310P TP2 混批与 FULL Decode 累计服务验收

基线为 `1a2f927`，增量代码为 `45f363e`。先在相同卡对、相同镜像和相同请求集上复测原配置，再用候选提交与增量库跑累计组。沿用 Qwen3.6-35B-A3B W8A8、DFlash2、TP2/DTP2、MRv1、K5、同步调度、ReplaySSM SD、prefix cache + Mamba align、MNBT8192、max-num-seqs 64、max-model-len 4200 和原 KV 字节预算。既有 **335 s** 是 192 条请求、C64 持续补入的历史基线。

## 累计组覆盖范围

| 阶段 | 优化 | 服务入口或命中条件 |
|---|---|---|
| Mixed | 72 列 SplitFuse 分段和低填充分段 | `prefill_splitfuse_query_split`，覆盖已测的对齐页表布局 |
| Mixed | 906/1914 行 Attention 拆两次调用 | 同一开关。63×6 verify 加尾部一条 prefill，仍只写一次 KV |
| Mixed | QKVZ 补行与输出投影拆分 | `prefill_qkvz_pad_row` 和 `prefill_output_proj_split`，按各自的 FP16/NZ 行数守卫分派 |
| Mixed | GDN host offsets | `prefill_gdn_flat_cat`，匹配 528/1536-token prefill 和 63 条 K5 verify |
| Prefill / Mixed | D1 WY 右端项 stride +32 B、D2 输入装入时补尾 | 同一套 WY 库。D1 随库生效，D2 由 `prefill_wy_raw_input` 开启，按 chunk 长度和 dtype 守卫分派 |
| Mixed | D3 精确前置量化 + 索引 GMM1 | `prefill_moe_exact_small_mixed`，906 行精确形状，需要 Phase X、indexed GMM1、stable_maps |
| FULL B64/K5 | 精确前置量化 + 索引 GMM1 | `decode_probe_gmm1`，沿用现有 GMM 和路由库 |
| FULL B64/K5 | DFlash resident target prepare、变更页表上传、同轴 MRoPE | `dflash_prepare_target_inputs` 与既有候选驻留、inline slots 叠加，要求四 KV group 和同序候选，MRoPE 走 completion-only 快路径 |
| FULL | 继承基线的 Target 图、Draft 图和 Decode 优化 | GMM2、MoE Router、ReplaySSM v5 双列 verify、Draft 分块 TopK 和已发布交接路径 |

短混批回退和 K5 服务的原生路径仍可通过关闭独立开关对照。两个额外服务消融与累计组分别运行，便于归因。

| 独立消融 | 在累计配置上改一项 |
|---|---|
| Mixed Draft 候选驻留和对齐写回 | `"dflash_mixed_device_draft_ids": true`。单卡精度通过，墙钟收益随 Draft 长度变化 |
| FULL 分片 Target ArgMax | `"dflash_sharded_target_argmax": true`。只对符合条件的 greedy FULL 生效，真实 HCCL 收益待实测 |
| Draft sampled-prepare 融合 | `"dflash_fuse_sampled_prepare": true`。基线已有的独立开关，可单独比较 |

ReplaySSM 批量历史 v4 和双列 v5 是两种可替换的 FULL verify 路线。累计组采用 v5。Mixed verify 继续使用 Cube v2、compact v4，使用独立请求 ring。

## 部署已验证的库

在服务暂停的候选容器中，从新提交的仓库根目录执行。把 `310p-dflash-serve-45f363e.tar.gz` 放进 `$TEST_ROOT`。增量包内 `verified/` 是三个 Torch binding，`verified/lib/` 是对应 kernel。基础镜像中原有的 indexed GMM1、stable_maps、Conv、Norm 和 ReplaySSM v5 库继续复用。

```bash
: "${TEST_ROOT:?set the directory with the prebuilt bundle}"
tar -xzf "$TEST_ROOT/310p-dflash-serve-45f363e.tar.gz" -C "$TEST_ROOT" || exit 1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
BUNDLE=$(python3 -c 'from vllm_ascend._310p.operator_libraries import BUNDLE; print(BUNDLE)')
test "${BUNDLE%/_operator_libs}" = "$(pwd -P)/vllm_ascend/_310p" || exit 1
(cd "$TEST_ROOT/verified" && sha256sum -c SHA256SUMS) || exit 1
mkdir -p "$BUNDLE/lib"
install -m 755 "$TEST_ROOT/verified/"*.so "$BUNDLE/"
install -m 755 "$TEST_ROOT/verified/lib/"*.so "$BUNDLE/lib/"
```

对照容器保留基线源码及原库。单容器切回基线时，停服务并一起恢复基线提交、原 WY/DFlash 两对库和原启动配置。若需在部署镜像内生成相同系列算子库，构建 profile 为 `mixed192-serve`。服务正式验收直接使用已构建的库。

## 完整启动命令

`TARGET`、`DRAFT` 和 `KV_CACHE_BYTES` 使用原服务值。若已有基线的 compilation JSON，先把它保存到 `COMPILATION_CONFIG`，两组保持相同。默认示例的 384 token 档对应 B64/K5。性能轮关闭 step trace。

```bash
: "${TARGET:?set target model path}" "${DRAFT:?set DFlash2 model path}"
: "${KV_CACHE_BYTES:?set baseline KV cache bytes per rank}"
export VLLM_USE_V2_MODEL_RUNNER=0
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1}"
export VLLM_ASCEND_310P_DFLASH_STAGE_TRACE="${TRACE_STEPS:-0}"

ADDITIONAL_CONFIG=$(cat <<'JSON'
{
  "replayssm_sd": true,
  "prefill_gdn_flat_cat": true,
  "prefill_gdn_index_ops": true,
  "prefill_qkvz_pad_row": true,
  "prefill_splitfuse_query_split": true,
  "prefill_attn_q_norm": true,
  "prefill_moe_route_metadata": true,
  "prefill_output_proj_split": true,
  "prefill_wy_raw_input": true,
  "prefill_moe_exact_small_mixed": true,
  "decode_probe_gmm1": true,
  "decode_probe_gmm2": true,
  "decode_probe_moe_router": true,
  "decode_probe_replayssm_candidate_pairs": true,
  "dflash_target_handoff": true,
  "dflash_device_draft_ids": true,
  "dflash_inline_draft_slots": true,
  "dflash_prepare_target_inputs": true,
  "dflash_probe_screened_topk": true
}
JSON
)
SPEC=$(python3 -c 'import json, sys; print(json.dumps(dict(method="dflash", model=sys.argv[1], num_speculative_tokens=5, draft_tensor_parallel_size=2, draft_sample_method="greedy")))' "$DRAFT")
COMPILATION_CONFIG=${COMPILATION_CONFIG:-'{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[6,12,18,24,48,72,96,192,288,324,384]}'}

vllm serve "$TARGET" --host 0.0.0.0 --port 18083 --served-model-name dflash310 \
  --tensor-parallel-size 2 --quantization ascend --dtype float16 \
  --mamba-cache-dtype float16 --mamba-ssm-cache-dtype float16 \
  --max-model-len 4200 --max-num-batched-tokens 8192 --max-num-seqs 64 \
  --enable-chunked-prefill --no-async-scheduling \
  --enable-prefix-caching --mamba-cache-mode align --enable-prompt-tokens-details \
  --language-model-only --seed 42 --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
  --speculative-config "$SPEC" --compilation-config "$COMPILATION_CONFIG" \
  --additional-config "$ADDITIONAL_CONFIG" --replayssm-buffer-len 16
```

`ADDITIONAL_CONFIG` 是同一个 JSON 对象。若原服务配置另有 KV layout、ring 容量或自定义设置，保留原值，再合并上方开关。

## 服务验收

1. `/health` 通过后先发一个固定 greedy 请求，再发长短混合请求持续补入。检查两 rank 的 kernel 装载、图回放、ReplaySSM 独立 ring 和设备错误。
2. 诊断轮可设 `TRACE_STEPS=1024` 并额外加 `"dflash_timing_trace": true`。按 rank 确认 `target_attention_groups` 中的 `segments`、`two_call_layers`，`target_forward_enqueued` 中的 `prefill_projection_hits`，以及 B64/K5 的 `target_input_device_prepare`、`target_resident_page_tables`、`target_mrope_enqueued`。启动期的 exact mixed GMM1 装载与运行期命中是两条日志。实际请求没有出现目标形状时，回传形状和命中次数。
3. 性能轮关闭 tracing。两组均先用同一条公共前缀请求 warmup，再用原客户端向两组发送同一批 192 条请求，C64 闭环补入，约 3.6k/400，`temperature=0`。比较整场秒数、实际输出 token 数、吞吐、TTFT/TPOT/ITL 分位数、prefix hit、接受长度、峰值 running、抢占及 KV 用量。若有异常，回传第一条错误、提交、配置、rank 和请求阶段即可。

[混批阶段归因](../MIXED_192.md) · [FULL Decode 归因](../STEADY_DECODE.md) · [Draft → Verify 时序](../DRAFT_VERIFY_HANDOFF.md)
