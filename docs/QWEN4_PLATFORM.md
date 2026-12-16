# Qwen4-35B-A3B TP2 platform baseline

The first commit imports the unmodified Apache-2.0 source tree from
`vllm-ascend-0day` branch `dev-qwen4-35b-a3b` at
`cd01a021ee96abd89e06bfe58bddcbef0c535049` (Git tree
`978a4df7415a921c3ca9036f700b17e2a8e74313`) onto upstream
`62dd0873ce1920746012acff12dbf57ef7f0fdc2`. Use the matching vLLM
`65ada0c40e18d1100deee9c3deb351326a309e82`. The reference environment
used Ascend 910C, CANN 9.3, torch-npu 2.10.0.post7, BF16 and TP2.
Other versions require validation.

The platform change adds the Ascend fused GDN wrappers to partition
boundaries on Qwen4 piecewise paths. The wrappers read per-step attention
metadata. Pure FULL and eager are unchanged. No extra CLI splitting list
is needed. The original CLI experiment added all three names together.
Only `vllm::qwen_gdn_packed_attention_core_norm_with_output` appeared
in the tested graph.

## On-device regression checklist

1. Use an isolated installation and two available logical devices. Check
   that Python imports this checkout. Run the focused CPU tests first.

   ```bash
   TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -q tests/ut/test_platform.py -k setup_compile_backend
   ```

2. Start one instance at a time. Set `MODEL` to the model directory,
   `DIES` to the two assigned logical device IDs and `PORT` to an unused
   loopback port. For the eager control append `--enforce-eager`.

   ```bash
   ASCEND_RT_VISIBLE_DEVICES="${DIES:?}" VLLM_COMPUTE_NANS_IN_LOGITS=1 \
   vllm serve "${MODEL:?}" --served-model-name q4 --host 127.0.0.1 --port "${PORT:?}" \
     --tensor-parallel-size 2 --trust-remote-code --max-model-len 4608 \
     --enable-prefix-caching --max-num-seqs 32 --gpu-memory-utilization 0.75 \
     --no-enable-log-requests --enable-prompt-tokens-details --max-num-batched-tokens 8192
   ```

3. Confirm FULL_AND_PIECEWISE and check both ranks' compiled
   `backbone/computation_graph.py`. Expect 30 individually isolated packed
   GDN calls per rank on this model. Check the graph itself even when
   `splitting_ops` contains the right names.
4. Compare first-token IDs, top-5 logprobs and the per-request delta of
   `vllm:corrupted_requests_total` for serial greedy completions with
   `max_tokens=1`. Repeat the following sequence three times with zero
   cached tokens. These are synthetic token IDs for the reference tokenizer.

   | Input IDs | Eager first ID |
   | --- | ---: |
   | `[248045,8678,198,24342,286,4879,369,716,310,1496,13,248046,198,248045,846,198,96220,96227,97913,99129,3709,16,10,16,102149,96370,10992,248046,198,248045,74455,198,248068]` | 760 |
   | `[14556]` | 3709 |
   | `[16,478,220,16,283]` | 220 |

   Stop on a device error. The unmodified graph had 3/9 requests with
   pre-sampling NaNs. The explicit split configuration matched eager on
   all 9 first-token and top-5 comparisons, with 0/9 corrupted requests.
   This evidence predates the automatic platform change. Validate that
   change end to end before using it for performance comparisons.
5. Test multi-token generation and mixed prompt lengths against eager
   before benchmarking. Revisit the 4608-token limit for longer inputs.
   Measure input lengths with the actual tokenizer and allow room for output.
