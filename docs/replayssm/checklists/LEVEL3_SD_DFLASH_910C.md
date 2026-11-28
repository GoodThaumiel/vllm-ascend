# ReplaySSM SD + DFlash / DFlash2 on 910C

This checklist covers MRv1 with a Qwen GDN target and a separate DFlash draft.
Use `method=dflash` for both draft architectures. vLLM Ascend selects the
DFlash2 proposer from `DFlash2DraftModel` in the draft config.
`num_speculative_tokens=K` selects 1–7 draft tokens. The target verify
window has up to `K+1` tokens, including the anchor. The checkpoint is BF16,
ring D/K are FP16, and ring G is FP32. The mixed library is compiled with
physical width 8 and uses packed token offsets for the logical window.

| Target | Draft | Rank geometry | Blue2 logical dies |
|---|---|---|---|
| Qwen3.5-9B | Qwen3.5-9B-DFlash | TP1, 16 key / 32 value heads | 13 |
| Qwen3.8-27B | Qwen3.8-27B-DFlash2 | TP2, 8 key / 24 value heads | 11, 15 |

## Integration surface

- ReplaySSM SD uses the existing independent request ring and dispatches
  the target GDN verification window through the packed mixed verify and
  compact library. The binding admits the 27B TP2 head geometry and the
  library is built with an eight-token physical window for K1–K7.
- The Ascend MRv1 proposer and runner maintain a block table and context
  slot mapping for each draft KV group. The Ascend plugin patches vLLM's
  MRv1 capability check and draft layer attention resolver so the mixed
  sliding/full draft keeps its configured per-layer attention. Per-layer
  context slots are bound before FULL capture.
- Captured noncausal draft queries use dense FIA, consistent with eager.
  Target and draft report their first actual FULL graph replay separately.
- For the Native GDR comparison, a grammar-shortened query keeps its
  previous accepted-state slot. The Ascend wrapper pads ragged queries
  with inert tokens to satisfy the native fixed-width state-index ABI
  and compacts the output. Dense queries still use the direct call.

## Build and serve

Run in the CANN 9.2.1 environment after importing the vLLM Ascend checkout
and its compiled extension. On Blue2 use `SOC_VERSION=ascend910_9362`.

```bash
cmake -S experimental/replayssm_cube_910b/mixed_verify -B /tmp/replayssm-dflash-mix \
  -DSOC_VERSION=ascend910_9362 \
  -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1 \
  -DREPLAYSSM_VERIFY_MAX_TOKENS=8
cmake --build /tmp/replayssm-dflash-mix -j 8
MIXED=/tmp/replayssm-dflash-mix/libreplayssm_sd_mix_torch.so
```

Set `TARGET` and `DRAFT` to the complete local model paths. Set `TP` and
`ASCEND_RT_VISIBLE_DEVICES` together with `MAX_SEQS=64` for 9B and
`MAX_SEQS=32` for 27B. Use the same serve flags and same die(s) for both paths.
Set `EXTRA='{}'` for Native. For Replay use the additional config shown below.
Use a separate `VLLM_CACHE_ROOT` for each source version, mode and K.

```bash
export VLLM_USE_V2_MODEL_RUNNER=0
K=7
WINDOW=$((K+1))
SIZES="$WINDOW,$((WINDOW*4)),$((WINDOW*8)),$((WINDOW*16)),$((WINDOW*MAX_SEQS))"
SPEC=$(printf '{"method":"dflash","model":"%s","num_speculative_tokens":%d}' "$DRAFT" "$K")
GRAPH=$(printf '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[%s]}' "$SIZES")
EXTRA=$(printf '{"replayssm_sd":true,"replayssm_sd_mixed_library":"%s"}' "$MIXED")

vllm serve "$TARGET" --served-model-name dflash-test --host 127.0.0.1 --port 18145 \
  --language-model-only --tensor-parallel-size "$TP" --dtype bfloat16 \
  --max-model-len 3072 --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens 3072 \
  --gpu-memory-utilization 0.85 --no-enable-prefix-caching \
  --enable-chunked-prefill --no-async-scheduling \
  --mamba-cache-dtype bfloat16 --mamba-ssm-cache-dtype bfloat16 --mamba-cache-mode none \
  --speculative-config "$SPEC" --compilation-config "$GRAPH" --cudagraph-metrics \
  --additional-config "$EXTRA"
```

Verify capture and FULL replay for both target and draft using the engine's
graph log. Confirm the Replay dispatch log and check proposed and accepted
draft-token counts after traffic. Record source commit, library hashes, exact
target and draft IDs, TP, logical dies, concurrency, and the dataset hash.

## Benchmark matrix

For each K 1–7 and mode, run greedy requests against an idle server. Use the
same ordered prompt file in both modes. Use C1, C8 and C32 for both targets
and C64 for 9B. Measure steady output rate with fixed output length. Measure
acceptance separately on GSM8K math, general text, prompt-only JSON and
schema-constrained JSON. Speculative acceptance is accepted draft tokens
divided by proposed draft tokens. An absent denominator is recorded as null.
Per-position rates are emitted when every counted draft proposed all K tokens.

```bash
python3 scripts/replayssm/benchmark_dflash_serve.py --url http://127.0.0.1:18145 \
  --model dflash-test --dataset perf.jsonl --draft-tokens "$K" \
  --concurrency 32 --requests 32 --max-tokens 160 --ignore-eos --output perf-c32.json
python3 scripts/replayssm/benchmark_dflash_serve.py --url http://127.0.0.1:18145 \
  --model dflash-test --dataset math.jsonl --draft-tokens "$K" \
  --concurrency 8 --requests 32 --max-tokens 320 --output math-c8.json
```

Each JSONL row has a `prompt`. Set `expect_json` to count parseable output.
Supply a `json_schema` object to request server-side structured generation.
The benchmark independently checks Schema conformance with `jsonschema`
after timing. A JSON parse or Schema validation failure fails the report.
Save the reports, Prometheus snapshots, and the service log together.

## Cross-window performance summary

Each cell shows Native / Replay in the same software revision and logical
dies for that window. Throughput is end-to-end output tokens per second.
The TPOT column is the request-level median at the highest tested concurrency.
The performance inputs were short text prompts with 128 output tokens at C1
and 160 elsewhere. The reported KV capacity is the engine estimate.

### 9B TP1, DFlash

| K | C1 tok/s | C8 tok/s | C32 tok/s | C64 tok/s | C64 TPOT p50 (ms) | KV capacity (tokens) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 31.64 / 23.45 | 211.03 / 169.33 | 599.01 / 500.22 | 1071.76 / 938.41 | 54.65 / 62.32 | 275,953 / 300,360 |
| 2 | 36.70 / 28.15 | 247.09 / 198.18 | 635.26 / 533.94 | 1111.89 / 977.25 | 51.71 / 59.08 | 251,367 / 300,416 |
| 3 | 41.53 / 32.37 | 267.51 / 217.28 | 653.30 / 558.71 | 1117.37 / 1020.36 | 51.06 / 56.23 | 230,777 / 300,416 |
| 4 | 41.87 / 31.87 | 260.79 / 218.28 | 611.92 / 553.63 | 1053.08 / 970.12 | 53.98 / 58.02 | 213,305 / 300,402 |
| 5 | 41.01 / 31.98 | 269.95 / 219.34 | 608.00 / 534.65 | 1004.81 / 943.13 | 56.41 / 58.75 | 198,256 / 300,319 |
| 6 | 44.69 / 32.90 | 259.96 / 214.91 | 559.09 / 513.51 | 930.52 / 916.72 | 60.71 / 60.67 | 185,254 / 300,388 |
| 7 | 44.57 / 32.95 | 264.11 / 220.52 | 526.34 / 499.97 | 870.17 / 859.04 | 64.76 / 66.04 | 173,824 / 300,388 |

### 27B TP2, DFlash2

| K | C1 tok/s | C8 tok/s | C32 tok/s | C32 TPOT p50 (ms) | KV capacity (tokens) |
|---:|---:|---:|---:|---:|---:|
| 1 | 33.24 / 19.35 | 203.47 / 154.94 | 615.97 / 579.30 | 46.66 / 50.09 | 217,444 / 250,029 |
| 2 | 42.49 / 37.76 | 239.39 / 221.29 | 691.67 / 674.24 | 40.58 / 41.75 | 189,919 / 249,977 |
| 3 | 45.23 / 40.79 | 248.37 / 228.02 | 708.19 / 690.08 | 39.14 / 38.52 | 168,580 / 249,977 |
| 4 | 47.53 / 43.22 | 238.39 / 236.96 | 617.73 / 631.76 | 43.81 / 43.48 | 151,552 / 250,029 |
| 5 | 52.11 / 46.24 | 250.04 / 220.28 | 599.33 / 622.02 | 46.01 / 43.41 | 137,648 / 249,977 |
| 6 | 49.40 / 44.91 | 236.02 / 233.67 | 564.40 / 575.12 | 48.85 / 44.66 | 126,081 / 249,977 |
| 7 | 52.05 / 44.68 | 240.86 / 238.78 | 566.67 / 610.83 | 47.72 / 43.98 | 116,307 / 249,977 |

In these short-prompt runs, K3 gave the highest output throughput at
C64 for 9B and C32 for 27B in both paths. At K3, Replay was 8.7%
below Native for 9B and 2.6% below for 27B. The largest measured
relative gain at 27B C32 was K7 at 7.8%. These comparisons cover one
run per test cell on the stated devices and workload.

## Cross-window acceptance summary

Each cell shows Native / Replay accepted draft tokens as a percentage of
proposed draft tokens. C8 used the same 32 GSM8K, 32 general-text, 16
prompt-only JSON and 16 strict Schema requests per mode and window. All
JSON outputs parsed and all constrained outputs passed independent Schema
validation. Detailed sections and the machine-readable report retain the
integer numerators, denominators and raw run IDs.

### 9B TP1, DFlash

| K | GSM8K | General text | Prompt-only JSON | Strict JSON Schema |
|---:|---:|---:|---:|---:|
| 1 | 95.07% / 95.38% | 68.73% / 67.82% | 77.58% / 76.61% | 78.42% / 78.00% |
| 2 | 91.05% / 90.99% | 53.16% / 53.21% | 69.29% / 68.20% | 68.64% / 68.63% |
| 3 | 87.04% / 86.75% | 41.40% / 40.76% | 58.54% / 57.71% | 59.04% / 60.00% |
| 4 | 81.09% / 81.21% | 32.82% / 33.07% | 51.57% / 51.65% | 53.26% / 54.10% |
| 5 | 76.74% / 77.06% | 27.25% / 27.10% | 47.43% / 47.34% | 51.05% / 51.87% |
| 6 | 71.79% / 72.07% | 22.93% / 23.44% | 41.72% / 41.89% | 46.37% / 47.23% |
| 7 | 67.99% / 69.28% | 19.72% / 20.01% | 37.64% / 37.64% | 44.52% / 43.43% |

### 27B TP2, DFlash2

| K | GSM8K | General text | Prompt-only JSON | Strict JSON Schema |
|---:|---:|---:|---:|---:|
| 1 | 96.35% / 96.39% | 72.37% / 71.57% | 82.28% / 82.61% | 82.66% / 82.97% |
| 2 | 92.79% / 92.66% | 58.20% / 57.68% | 71.86% / 72.15% | 73.50% / 73.74% |
| 3 | 89.04% / 89.34% | 46.52% / 46.92% | 61.96% / 62.04% | 63.93% / 63.78% |
| 4 | 85.23% / 84.74% | 38.37% / 38.71% | 54.48% / 55.16% | 57.36% / 56.72% |
| 5 | 81.47% / 81.70% | 31.83% / 32.29% | 50.41% / 51.37% | 53.60% / 53.73% |
| 6 | 77.66% / 77.76% | 27.15% / 27.09% | 44.18% / 43.41% | 47.67% / 47.16% |
| 7 | 72.94% / 74.45% | 23.68% / 23.89% | 43.31% / 42.97% | 45.57% / 45.99% |

## Validation coverage

The final result includes 28 primary service runs across the two models,
seven K values and two modes, with 14 matched pairs. The audit covers
98 fixed-length performance cases, 84 acceptance cases and 28 strict
Schema cases, totaling 4,984 checked requests. This includes 448 independently
Schema-validated responses. Each performance pair matched source
revision, logical dies, draft configuration and request dataset hashes.
Every fixed-length case produced its requested length and recorded
exactly K proposals per counted draft iteration.

Every benchmark run recorded actual FULL replay for both target and
draft. Every 27B strict Schema run began with structured requests and
recorded both FULL replay markers during that phase. For every Replay
benchmark, the startup log identified the packed mixed verify and
fused compact entry point with physical window 8 and an independent
request ring. Only logical dies 10, 11, 13 and 15 were used.

## Blue2 results

Blue2 uses Ascend910_9362, CANN 9.2.1, torch_npu 2.10.0.post7 and vLLM
`0.30.0+empty`. Earlier 27B TP1 DFlash2 Native K7 PIECEWISE emitted
96 tokens and accepted 63 of 238 drafts. That smoke used one request
and the artifact is `dflash2-die11.gpn0Dl/graph.CdOg6Z`.

The first TP2 FULL Native attempt at source `e2a0931f` failed in FIA workspace
tiling. The captured DFlash2 metadata had no mask and the attention layer
declared sliding-window configuration. This chose sparse mode 4 even though
the query was noncausal. On this branch, capture and eager use dense mode 0
for noncausal metadata. The failure log is `dflash2-native-full-tp2.P0cOXn`.

### 27B TP2, DFlash2 K7

Native at `ee7b1ce` and Replay at `6b02f37` used dies 11 and 15,
both with BF16, 3072 model and per-step token limits, a 32-request limit,
and FULL capture sizes 8/32/64/128/256. Replay used the default 24-entry
logical threshold and capacity 32, with physical ring width 32 and mixed
verify window width 8. The mixed Torch library SHA-256 was
`a173fd018d47ce8a10f7d202eee0aff89ab3c234c4bb3514070155d51dc80031`.
The Replay log contains independent FULL replay messages for target and
draft. Native logs contain the draft FULL wrapper, capture completion and
FULL runtime graph hits. All fixed-length requests completed.

| Client concurrency / requests | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---|---:|---:|---:|---:|
| 1 / 2 | 51.41 | 43.63 | 18.01 | 21.35 |
| 8 / 16 | 129.21 | 237.23 | 36.13 | 28.11 |
| 32 / 32 | 546.73 | 607.86 | 49.67 | 43.99 |

C1 used 128 output tokens per request. C8 and C32 used 160. Each cell is
one run. C8 TTFT p50 also changed from 2.48 s to 0.41 s, so the large
throughput delta needs a same-commit repeat before attribution. Native and
Replay reported 116,307 and 249,977 tokens of KV capacity. No per-row flush
trace was collected in these service runs.

| Acceptance workload (C8) | Native accepted / proposed | Replay accepted / proposed | Passed Native / Replay |
|---|---:|---:|---:|
| GSM8K, 32 requests | 8190/11116 (73.68%) | 8183/11053 (74.03%) | 32/32, 32/32 |
| General text, 32 requests | 3864/16065 (24.05%) | 3861/15995 (24.14%) | 32/32, 32/32 |
| Prompt-only JSON, 16 requests | 762/1743 (43.72%) | 765/1778 (43.03%) | 16/16, 16/16 |

Both paths returned parseable JSON for 16/16 prompt-only JSON requests.
The Native schema-constrained test hit
`aclnnRecurrentGatedDeltaRuleGetWorkspaceSize: 561103` after requests entered
the engine. All 16 requests failed in that run, so its partial counters
are excluded. The Native retest below confirms the fix. Artifact directories are
`dflash-27b-native-k7.BKCgn8` and `dflash-27b-replay-k7.8KokLw` on Blue2.

#### Matched K7 rerun on the final metadata fix

Both services ran at `0a6771a` on dies 11 and 15, max-seqs 32 and
FULL sizes 8/32/64/128/256. Replay used logical threshold 24. The
first workload was C8 strict Schema. On November 28, 2026, Native
ran Schema at 11:55:43–11:55:51 UTC and logged the first target
and draft FULL replays at 11:55:44 and 11:55:45. Replay ran Schema
at 12:01:25–12:01:33 UTC and logged both at 12:01:27.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 52.05 | 44.68 | 17.99 | 21.12 |
| 8 | 240.86 | 238.78 | 28.53 | 28.35 |
| 32 | 566.67 | 610.83 | 47.72 | 43.98 |

| C8 dataset | Native accepted / proposed | Replay accepted / proposed | Passed per mode |
|---|---:|---:|---:|
| GSM8K | 8169/11200 (72.94%) | 8193/11004 (74.45%) | 32/32 |
| General text | 3840/16219 (23.68%) | 3845/16093 (23.89%) | 32/32 |
| Prompt-only JSON | 761/1757 (43.31%) | 764/1778 (42.97%) | 16/16 |
| Strict JSON Schema | 762/1672 (45.57%) | 768/1670 (45.99%) | 16/16 |

All fixed-length responses matched their requested output length,
and the counters confirm K7 in each performance case. Every JSON
response parsed and every constrained response passed independent
Schema validation. C32 throughput improved 7.8%, and TPOT p50
improved 7.8%. Native and Replay KV capacity was 116,307 and 249,977
tokens. No per-row flush trace was collected. Final K7 artifacts are
`dflash-27b-native-k7.zbju6W` and `dflash-27b-replay-k7.ymnFpW`.

### 27B TP2, DFlash2 K4

Both modes at `6b02f37` passed the same six performance and acceptance
cases and independently logged FULL target and draft replay. The graph
shapes were 5/20/40/80/160 and the Replay logical threshold was 21. The
physical ring and mixed library were the same as K7. No per-row flush
trace was collected. One run per mode.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---|---:|---:|---:|---:|
| 1 | 47.53 | 43.22 | 19.52 | 21.55 |
| 8 | 238.39 | 236.96 | 30.03 | 29.69 |
| 32 | 617.73 | 631.76 | 43.81 | 43.48 |

At C8, Native / Replay acceptance was 85.23% / 84.74% on GSM8K,
38.37% / 38.71% on general text and 54.48% / 55.16% on prompt-only
JSON. Both modes returned parseable JSON for all 16 samples. Artifacts
are `dflash-27b-native-k4.nq1DX5` and `dflash-27b-replay-k4.Z0Z9ZN`.

The strict Schema follow-up used `0a6771a` on dies 10 and 13
with the same K4 capture sizes and 32-request cap. Both target and
draft first replayed FULL graphs during the initial C8 Schema workload.
Native and Replay each returned 16/16 independently valid outputs.
Native accepted 701/1222 proposed draft tokens (57.36%), and Replay
accepted 696/1227 (56.72%). Artifacts are
`dflash-27b-native-k4.9FwhXX` and `dflash-27b-replay-k4.ojmrqX`.

### 27B TP2, DFlash2 K6

Both modes at `6b02f37` passed the same six cases and independently
logged FULL target and draft replay. Graph shapes were 7/28/56/112/224
and the Replay logical threshold was 23. No per-row flush trace was
collected. One run per mode.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---|---:|---:|---:|---:|
| 1 | 49.40 | 44.91 | 18.77 | 20.70 |
| 8 | 236.02 | 233.67 | 29.18 | 29.84 |
| 32 | 564.40 | 575.12 | 48.85 | 44.66 |

At C8, Native / Replay acceptance was 77.66% / 77.76% on GSM8K,
27.15% / 27.09% on text and 44.18% / 43.41% on prompt-only JSON.
Both modes returned 16/16 parseable JSON responses. Artifacts are
`dflash-27b-native-k6.OWGdG1` and `dflash-27b-replay-k6.jlJGBl`.

The strict Schema follow-up used `0a6771a` on dies 10 and 13, with
the same K6 capture sizes and 32-request cap. Both services first
replayed their target and draft FULL graphs during the initial C8
Schema workload. Native and Replay each returned 16/16 independently
valid outputs. Native accepted 737/1546 proposed draft tokens (47.67%),
and Replay accepted 730/1548 (47.16%). Artifacts are
`dflash-27b-native-k6.Sawko4` and `dflash-27b-replay-k6.G2nsOp`.
A redundant run on dies 11 and 15 was stopped after this matched pair
passed.

### 9B TP1 mixed attention preflight

The 9B draft has five sliding layers with a 4096-token window and one full
attention layer. Its verified weight SHA-256 is
`0a42274b32554f48de1faa0d42824e9c2ceda649c30ae0a731cddf410dd698c7`.
The first Replay MRv1 K7 attempt at `ee7b1ce` stopped at the upstream
mixed sliding/full capability check before loading weights. The MRv2
Native K7 health and two C1 requests later passed with 156/714 accepted
draft tokens. It captured graphs, but the log lacks independent target
and draft replay markers. These runs are
`dflash-9b-replay-k7.bMb2We` and `dflash-9b-native-k7.NNt9Ns` on Blue2.
The subsequent MRv1 work keeps the model's original layer attention
modes and routes each draft KV group to its own page table and slot maps.
At `eb799cb`, weights loaded and the draft FULL wrapper initialized.
Memory profiling failed because it clears dummy slot mappings before
the per-group buffers are assigned. `c0f10e4` fixes that initialization
order. The failed profile report is `dflash-9b-replay-k7.41b8vD`.

At `c0f10e4`, both MRv1 modes passed K7 capture and logged independent
target/draft FULL replay at C1. The two C1 requests passed per mode.
Draft acceptance was 23/1617 (1.42%) Native and 38/1512 (2.51%) Replay,
versus 156/714 (21.85%) for the MRv2 Native smoke on the same two prompts.
Both MRv1 paths failed C8 with device error 507011. The CANN debug logs
identify `ScatterPaKvCache_e1075f1c4d344a306bb205d49ce88d2b_1001` in both.
The C1 smoke is insufficient evidence of correct draft cache addressing.
Artifacts are `dflash-9b-native-k7.ojFKVi` and
`dflash-9b-replay-k7.UhgQ6m`. A separate diagnostic checks the per-group
slot mappings and active cache layout without changing the checkpoint.

The Replay slot diagnostic `dflash-9b-replay-k7.5zWf7V` reproduced the
C8 scatter failure. Logged live slots were within bounds, with an
interleaved full-attention cache and dense sliding-layer cache views.
The separate `horizon-die13.Qozz2D/probe-dflash-scatter` probe used
64 BF16 token rows and 1,024 pages on die 13. It matched written K and V
exactly in both eager and graph replay for contiguous and interleaved
views. These checks exercised the allocator stride but not server graph
input lifetimes. In `c0f10e4`, dummy capture used the original context
mapping tensor and the first request rebound it to a per-layer list.
`84d8ae3` binds the list before graph capture and masks the unused
context slots at replay. The first retry, `dflash-9b-replay-k7.cJlvH4`,
stopped before ACLGraph capture in a reused npugraph_ex AOT cache with
an argument arity mismatch. The clean-cache retry uses a cache root
specific to source version, mode and K.

### 9B TP1, DFlash K7 after binding context slots before capture

Replay at `84d8ae3` used die 13, max-seqs 64, FULL graph sizes
8/32/64/128/512, the same mixed library and a 24-entry logical threshold.
The run independently logged target and draft FULL replay. The C8
scatter failure did not recur in the suite. C1 acceptance on the
same two requests recovered to 152/749 (20.29%). No per-row flush
trace was collected. The MRv1 Native rerun uses the same code and
serve settings on the same die.

| Concurrency | Passed | Replay tok/s | Replay TPOT p50 (ms) |
|---|---:|---:|---:|
| 1 | 2/2 | 32.95 | 29.35 |
| 8 | 16/16 | 220.52 | 33.66 |
| 32 | 32/32 | 499.97 | 57.75 |
| 64 | 64/64 | 859.04 | 66.04 |

At C8, Replay accepted 8172/11795 (69.28%) for 32 GSM8K requests,
3585/17920 (20.01%) for 32 general-text requests and 743/1974 (37.64%)
for 16 prompt-only JSON requests. All requests completed and all
16 JSON outputs parsed. Schema-constrained output remains a separate
test. The verified Replay artifact is `dflash-9b-replay-k7.El0FDU`.

### 9B TP1 paired results for K4 and K7

The 9B pairs used `84d8ae3`, die 13, max-seqs 64 and the same mixed
library and launch settings as the K7 Replay run above. K4 used FULL
sizes 5/20/40/80/320 and a 21-entry logical threshold. Both paths
independently logged target and draft FULL replay at each K, with all
fixed-length C1/C8/C32/C64 requests completed. One run per cell.

| K | Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 4 | 1 | 41.87 | 31.87 | 22.92 | 30.37 |
| 4 | 8 | 260.79 | 218.28 | 28.17 | 33.41 |
| 4 | 32 | 611.92 | 553.63 | 47.22 | 52.03 |
| 4 | 64 | 1053.08 | 970.12 | 53.98 | 58.02 |
| 7 | 1 | 44.57 | 32.95 | 21.46 | 29.35 |
| 7 | 8 | 264.11 | 220.52 | 27.96 | 33.66 |
| 7 | 32 | 526.34 | 499.97 | 54.95 | 57.75 |
| 7 | 64 | 870.17 | 859.04 | 64.76 | 66.04 |

| K | C8 dataset | Native accepted / proposed | Replay accepted / proposed |
|---:|---|---:|---:|
| 4 | GSM8K, 32 requests | 7509/9260 (81.09%) | 7530/9272 (81.21%) |
| 4 | General text, 32 requests | 3489/10632 (32.82%) | 3500/10584 (33.07%) |
| 4 | Prompt-only JSON, 16 requests | 691/1340 (51.57%) | 688/1332 (51.65%) |
| 7 | GSM8K, 32 requests | 8157/11998 (67.99%) | 8172/11795 (69.28%) |
| 7 | General text, 32 requests | 3566/18081 (19.72%) | 3585/17920 (20.01%) |
| 7 | Prompt-only JSON, 16 requests | 743/1974 (37.64%) | 743/1974 (37.64%) |

All acceptance requests completed. All 16 JSON responses parsed in each
cell. At C64 the K7 throughput gap was 1.3%. Absolute throughput peaked
at K4 among these two measured windows, in both modes. No flush trace was
collected. The engine reported Native / Replay KV capacities of
213,305 / 300,402 tokens for K4 and 173,824 / 300,388 for K7. These
are cache capacity estimates, with the active request cap held at 64.
Artifacts are `dflash-9b-native-k4.FTbves`,
`dflash-9b-replay-k4.0S5PHa`, `dflash-9b-native-k7.oSaKte`,
and `dflash-9b-replay-k7.El0FDU`.

### 9B TP1, DFlash K6

Both modes at `84d8ae3` used die 13, max-seqs 64, FULL sizes
7/28/56/112/448 and the same mixed library. Replay's logical threshold
was 23. All seven cases completed and independent target and draft
FULL replay were confirmed. No per-row flush trace was collected.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 44.69 | 32.90 | 21.42 | 29.40 |
| 8 | 259.96 | 214.91 | 28.04 | 33.33 |
| 32 | 559.09 | 513.51 | 51.85 | 54.38 |
| 64 | 930.52 | 916.72 | 60.71 | 60.67 |

At C8, Native and Replay accepted 8008/11154 and 7991/11088 on GSM8K,
3561/15528 and 3593/15330 on general text, and 731/1752 and 734/1752
on prompt-only JSON. Both returned parseable JSON for 16/16 samples.
At C64, TPOT p50 was essentially equal and Replay throughput was 1.5%
lower in this run. Artifacts are `dflash-9b-native-k6.FCmswx` and
`dflash-9b-replay-k6.6YXAlY`.

### 27B TP2, DFlash2 K1

Both modes at `6b02f37` used dies 11 and 15, max-seqs 32 and FULL sizes
2/8/16/32/64. Replay used the same mixed library as K7 and an 18-entry
logical threshold. Both passed all six cases and independently logged
target and draft FULL replay. All fixed-length requests completed.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 33.24 | 19.35 | 28.71 | 41.81 |
| 8 | 203.47 | 154.94 | 36.37 | 41.45 |
| 32 | 615.97 | 579.30 | 46.66 | 50.09 |

At C8 the accepted / proposed token counts in Native and Replay were
4725/4904 and 4696/4872 on GSM8K, 2572/3554 and 2555/3570 on general
text, and 455/553 and 456/552 on prompt-only JSON. All outputs completed
and 16/16 JSON responses parsed in both modes. Compared with K4 and K6,
Replay at K1 lost throughput at C32 for this prompt suite. No per-row
flush trace was collected. Artifacts are `dflash-27b-native-k1.rM6O1W`
and `dflash-27b-replay-k1.3pe2dj`.

The strict Schema follow-up at `0a6771a` used the same dies and K1
graph sizes. Both services logged target and draft FULL replay
during their initial C8 Schema phase. Each path returned 16/16
independently valid outputs. Native accepted 453/548 proposed
draft tokens (82.66%), and Replay accepted 453/546 (82.97%).
Artifacts are `dflash-27b-native-k1.gD4ILP` and
`dflash-27b-replay-k1.AHjEwu`.

### 27B TP2, DFlash2 K2

Both modes at `6b02f37` used dies 11 and 15, max-seqs 32, FULL sizes
3/12/24/48/96 and the same mixed library. Replay used logical threshold 19.
Both passed the six cases and logged independent target and draft FULL
replay. No per-row flush trace was collected. One run per mode.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 42.49 | 37.76 | 22.08 | 24.95 |
| 8 | 239.39 | 221.29 | 30.20 | 32.72 |
| 32 | 691.67 | 674.24 | 40.58 | 41.75 |

At C8 the Native and Replay acceptance rates were 92.79% and 92.66%
on GSM8K, 58.20% and 57.68% on text, and 71.86% and 72.15% on
prompt-only JSON. All requests completed and both returned 16/16
parseable JSON responses. K2 delivered higher absolute C32 throughput
than K1, K4 and K6 in both modes. Artifacts are
`dflash-27b-native-k2.J63b9J` and `dflash-27b-replay-k2.Xm63ZH`.

The strict Schema follow-up used `0a6771a` on dies 11 and 15 with
the same K2 capture sizes and 32-request cap. Both services first
replayed the target and draft FULL graphs during the C8 Schema phase.
Both returned 16/16 independently valid outputs. Native accepted
599/815 proposed draft tokens (73.50%), and Replay accepted 598/811
(73.74%). Artifacts are `dflash-27b-native-k2.Lv3FVM` and
`dflash-27b-replay-k2.Qm4Ejd`.

### 27B TP2, DFlash2 K3

Both paths ran at `6b02f37` on dies 11 and 15, max-seqs 32, with
FULL sizes 4/16/32/64/128. Replay used the same mixed library and
logical threshold 20. The logs independently confirm target and draft
FULL replay. All six cases passed. Each fixed-length case produced
exactly three proposed draft tokens per counted iteration. No per-row
flush trace was collected.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 45.23 | 40.79 | 20.57 | 22.91 |
| 8 | 248.37 | 228.02 | 27.79 | 30.64 |
| 32 | 708.19 | 690.08 | 39.14 | 38.52 |

| C8 dataset | Native accepted / proposed | Replay accepted / proposed | Passed per mode |
|---|---:|---:|---:|
| GSM8K | 7079/7950 (89.04%) | 7030/7869 (89.34%) | 32/32 |
| General text | 3573/7680 (46.52%) | 3589/7650 (46.92%) | 32/32 |
| Prompt-only JSON | 658/1062 (61.96%) | 657/1059 (62.04%) | 16/16 |

Both modes returned 16/16 parseable JSON responses. At C32, Replay had
1.6% lower TPOT p50 and 2.6% lower throughput. The engine reported KV
capacity of 168,580 tokens for Native and 249,977 for Replay with the
same scheduling cap. K3 had the highest C32 throughput so far among
the matched K1/2/3/4/6 trials in both paths. Artifacts are
`dflash-27b-native-k3.XuyTDy` and `dflash-27b-replay-k3.XkkVwV`.

The strict Schema follow-up used `0a6771a` on dies 10 and 13,
with the same K3 FULL sizes and 32-request cap. Both services began
with the C8 Schema workload and logged the first actual FULL
replays for target and draft during that phase. Each path returned
16/16 independently valid Schema outputs. Native accepted
663/1037 proposed draft tokens (63.93%), and Replay accepted
664/1041 (63.78%). Artifacts are `dflash-27b-native-k3.a7RfNK`
and `dflash-27b-replay-k3.OfXIDo`.

### 27B TP2, DFlash2 K5

Both runs at `0a6771a` used dies 11 and 15, max-seqs 32 and FULL
sizes 6/24/48/96/192. Replay used logical threshold 22. Each service
ran the C8 strict Schema phase before ordinary traffic. On November
28, 2026, Native ran Schema during 11:50:22–11:50:29 UTC and recorded
the first target and draft FULL replays at 11:50:23. Replay ran
Schema during 11:45:10–11:45:18 UTC and logged both at 11:45:12.
No per-row flush trace was collected.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 52.11 | 46.24 | 17.95 | 20.43 |
| 8 | 250.04 | 220.28 | 28.15 | 30.84 |
| 32 | 599.33 | 622.02 | 46.01 | 43.41 |

| C8 dataset | Native accepted / proposed | Replay accepted / proposed | Passed per mode |
|---|---:|---:|---:|
| GSM8K | 7809/9585 (81.47%) | 7823/9575 (81.70%) | 32/32 |
| General text | 3778/11870 (31.83%) | 3796/11755 (32.29%) | 32/32 |
| Prompt-only JSON | 731/1450 (50.41%) | 732/1425 (51.37%) | 16/16 |
| Strict JSON Schema | 730/1362 (53.60%) | 727/1353 (53.73%) | 16/16 |

All JSON outputs parsed and all constrained outputs passed independent
Schema validation. At C32, throughput improved 3.8% and TPOT p50
improved 5.7% in this run. Native and Replay reported KV capacities of
137,648 and 249,977 tokens at the same 32-request cap. Artifacts are
`dflash-27b-native-k5.vOWh7e` and `dflash-27b-replay-k5.O4ojIP`.
Each includes `phases.tsv` and `serve.log` for the Schema-first proof.

### Native ragged state-slot diagnostic

The native GDR ABI expects a flat state index array of length T, the
physical token count. It uses the previous accepted count to select
the input state within each request's index row. A structured request
can shorten its current query below that previous accepted count.

The isolated die 10 probe
`horizon-die13.Qozz2D/probe-dflash-native-ragged/probe.log` reproduced
561103 on CANN 9.2.1 with packed lengths [1, 4] and two eight-slot
rows. Padding each query to its physical width passed. The valid
outputs and states matched the one-token recurrence reference with
previous accepted counts [3, 2], including the row with only one
current token. `57c388c` applies this only when Native GDR sees a
packed query shorter than its state index table. It retains decode rows
in the speculative state layout even if filtering removes all drafts.
The dense path still calls the same native op directly.

The original expanded mask sizing regressed a CPU graph-padding test.
`0a6771a` keeps the existing mask sizing for other speculative modes.
The two GDN metadata and mixed-batch modules then passed 80/80 CPU
tests in the Blue2 environment, including the shortened DFlash query
and anchor-only decode cases. The broader final-code CPU suite, including
both proposers, the DFlash configuration patch, ACLGraph and the SD
serve validator, passed 152/152.

9B TP1 Native and Replay at `57c388c` on die 10 passed strict JSON
Schema over `vllm serve`. Settings matched the K7 matrix, with the
separate device and mode-specific compile cache. A JSON Schema validator
independently checked every response.

| JSON Schema requests | Native schema-valid | Replay schema-valid | Native accepted / proposed | Replay accepted / proposed |
|---|---:|---:|---:|---:|
| C1, 4 requests | 4/4 | 4/4 | 184/420 (43.81%) | 185/424 (43.63%) |
| C8, 16 requests | 16/16 | 16/16 | 731/1642 (44.52%) | 734/1690 (43.43%) |

Both ordinary C1 warmups logged actual FULL replay for target and draft.
The schema runs had fewer than K proposed tokens in some iterations, so
per-position percentages are omitted. The server's target graph metrics
show four Native and five Replay FULL steps with 64 active tokens and
zero padding. Only the C8 schema phase could produce this shape, since
both prior phases ran at C1. The draft FULL marker is logged once, so
the logs only establish draft graph replay for the whole service run.
Artifacts are
`dflash-9b-native-k7.TDuNWs` and `dflash-9b-replay-k7.TYwczo`.

### 9B TP1, DFlash K1 on the final metadata fix

Both modes at `0a6771a` used die 10, max-seqs 64, FULL sizes
2/8/16/32/128 and the same mixed library. Replay used logical threshold
18. Both target and draft logged live FULL replay. Every fixed-length
response contained exactly 128 tokens at C1 and 160 tokens elsewhere.
The proposed-token counter matched one draft token per counted
iteration throughout the fixed-length tests. No flush trace was collected.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 31.64 | 23.45 | 30.66 | 41.71 |
| 8 | 211.03 | 169.33 | 35.44 | 44.30 |
| 32 | 599.01 | 500.22 | 49.28 | 59.72 |
| 64 | 1071.76 | 938.41 | 54.65 | 62.32 |

| C8 dataset | Native accepted / proposed | Replay accepted / proposed | Passed per mode |
|---|---:|---:|---:|
| GSM8K | 4778/5026 (95.07%) | 4790/5022 (95.38%) | 32/32 |
| General text | 2495/3630 (68.73%) | 2474/3648 (67.82%) | 32/32 |
| Prompt-only JSON | 436/562 (77.58%) | 439/573 (76.61%) | 16/16 |
| Strict JSON Schema | 436/556 (78.42%) | 436/559 (78.00%) | 16/16 |

All JSON responses parsed and all schema-constrained responses passed
independent schema validation. The runtime fixes preserve the one-token
draft case, with a C64 throughput gap of 12.4% in this short-prompt
test. Native and Replay reported KV capacity of 275,953 and 300,360
tokens. These values measure cache capacity, with identical max-seqs
limits in both services. Artifacts are `dflash-9b-native-k1.0qBOe4`
and `dflash-9b-replay-k1.bHzj44`.

### 9B TP1, DFlash K2 and K5 on the final metadata fix

Both pairs used `0a6771a`, max-seqs 64 and the same mixed library.
K2 used die 13, FULL sizes 3/12/24/48/192 and logical threshold 19.
K5 used die 10, FULL sizes 6/24/48/96/384 and threshold 22. Both
target and draft logged actual FULL replay. The fixed-length cases
completed at the requested token limit with K proposed tokens per
counted iteration. No per-row flush trace was collected.

| K | Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 36.70 | 28.15 | 26.25 | 34.56 |
| 2 | 8 | 247.09 | 198.18 | 30.70 | 37.61 |
| 2 | 32 | 635.26 | 533.94 | 46.90 | 55.81 |
| 2 | 64 | 1111.89 | 977.25 | 51.71 | 59.08 |
| 5 | 1 | 41.01 | 31.98 | 23.25 | 30.25 |
| 5 | 8 | 269.95 | 219.34 | 27.89 | 33.88 |
| 5 | 32 | 608.00 | 534.65 | 48.04 | 53.22 |
| 5 | 64 | 1004.81 | 943.13 | 56.41 | 58.75 |

| K | C8 dataset | Native accepted / proposed | Replay accepted / proposed |
|---:|---|---:|---:|
| 2 | GSM8K | 6326/6948 (91.05%) | 6324/6950 (90.99%) |
| 2 | General text | 3161/5946 (53.16%) | 3162/5942 (53.21%) |
| 2 | Prompt-only JSON | 589/850 (69.29%) | 592/868 (68.20%) |
| 2 | Strict JSON Schema | 580/845 (68.64%) | 582/848 (68.63%) |
| 5 | GSM8K | 7820/10190 (76.74%) | 7768/10080 (77.06%) |
| 5 | General text | 3543/13000 (27.25%) | 3545/13080 (27.10%) |
| 5 | Prompt-only JSON | 721/1520 (47.43%) | 722/1525 (47.34%) |
| 5 | Strict JSON Schema | 707/1385 (51.05%) | 707/1363 (51.87%) |

All requests completed. Each JSON case passed 16/16 parse checks,
including independent checks for the constrained outputs. The Native
and Replay KV capacities were 251,367 / 300,416 tokens at K2 and
198,256 / 300,319 at K5. Artifacts are
`dflash-9b-native-k2.mxYr4P`, `dflash-9b-replay-k2.SyiScN`,
`dflash-9b-native-k5.99VtU9` and `dflash-9b-replay-k5.o0d1hZ`.

### 9B TP1, DFlash K4 Schema follow-up

The follow-up ran both paths at `0a6771a` on die 10 with K4, max-seqs
64 and the original graph sizes 5/20/40/80/320. Both paths logged
actual FULL replay, and 16/16 C8 outputs passed independent Schema
validation in each mode. Native accepted 678/1273 (53.26%) and Replay
accepted 680/1257 (54.10%). Artifacts are
`dflash-9b-native-k4.sNnaKD` and `dflash-9b-replay-k4.3NrU72`.

### 9B TP1, DFlash K3 on the final metadata fix

Both paths at `0a6771a` used die 13, max-seqs 64, FULL sizes
4/16/32/64/256 and the same mixed library. Replay used logical
threshold 20. Both target and draft logged actual FULL replay,
and every fixed-length case counted three proposed tokens per
draft iteration. No per-row flush trace was collected.

| Concurrency | Native tok/s | Replay tok/s | Native TPOT p50 (ms) | Replay TPOT p50 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 41.53 | 32.37 | 23.01 | 29.89 |
| 8 | 267.51 | 217.28 | 28.14 | 34.16 |
| 32 | 653.30 | 558.71 | 44.52 | 51.63 |
| 64 | 1117.37 | 1020.36 | 51.06 | 56.23 |

| C8 dataset | Native accepted / proposed | Replay accepted / proposed | Passed per mode |
|---|---:|---:|---:|
| GSM8K | 7066/8118 (87.04%) | 7100/8184 (86.75%) | 32/32 |
| General text | 3401/8214 (41.40%) | 3374/8277 (40.76%) | 32/32 |
| Prompt-only JSON | 648/1107 (58.54%) | 644/1116 (57.71%) | 16/16 |
| Strict JSON Schema | 640/1084 (59.04%) | 642/1070 (60.00%) | 16/16 |

All JSON outputs parsed and all constrained outputs passed independent
Schema validation. Native and Replay reported KV capacities of 230,777
and 300,416 tokens. Artifacts are `dflash-9b-native-k3.2J2uK6`
and `dflash-9b-replay-k3.wgXLMu`.

### 9B TP1, DFlash K6 Schema follow-up and coverage

Both paths at `0a6771a` used die 10, max-seqs 64 and FULL sizes
7/28/56/112/448. Both logged actual target and draft FULL replay.
Native accepted 722/1557 (46.37%) and Replay accepted 724/1533 (47.23%)
of proposed tokens at C8. Both returned 16/16 independently valid
Schema outputs. Artifacts are `dflash-9b-native-k6.z6GPK5` and
`dflash-9b-replay-k6.TFqLNe`.

The combined 9B matrix now has matched Native and Replay results for
K1–K7. Every window has live FULL logs for both roles, fixed-length
performance at C1/C8/C32/C64, and C8 acceptance on GSM8K, general text,
prompt-only JSON and strict JSON Schema. Fixed-length counters match
the configured K in every test. Each C8 JSON and Schema case passed
16/16 in each mode. The highest C64 throughput in both paths came
from K3. Replay was 8.7% below Native at that window. The smallest
C64 throughput gap was 1.3% at K7, where absolute throughput was
lower in both modes than at K3.

The K3 Native and K6 Replay service logs include an
`EngineDeadError` during teardown after the driver sent SIGTERM.
The last request phase had already completed, and all recorded
requests and output checks passed before shutdown.
