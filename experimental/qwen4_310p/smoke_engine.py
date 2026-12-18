# SPDX-License-Identifier: Apache-2.0
"""Internal MRv1 regression with the release key/shape manifest and synthetic tensors.

The manifest maps original checkpoint keys to [safetensors dtype, shape].
This exercises scheduling, weight dispatch and generation, not text quality.
Run in one process with VLLM_ENABLE_V1_MULTIPROCESSING=0.
"""

import argparse
import json
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from prepare_w8a8 import description
from vllm import LLM, SamplingParams
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader


def run(root, config, manifest, w8a8, graph=False):
    text = config["text_config"]
    text.update(
        num_hidden_layers=4,
        layer_types=text["layer_types"][:4],
        num_experts=16,
        num_experts_per_tok=8,
        ngram_vocab_size_base=128,
        max_position_embeddings=4200,
        vocab_size=4096,
        eos_token_id=4,
        bos_token_id=4,
    )
    (root / "config.json").write_text(json.dumps(config))
    if w8a8:
        (root / "quant_model_description.json").write_text(json.dumps(description(manifest, text)))

    def synthetic_weights(loader, model_config, model):
        generator = torch.Generator(device="cpu").manual_seed(42)
        for key, (dtype, shape) in sorted(manifest.items()):
            if key.startswith(("model.visual.", "mtp.")):
                continue
            layer = re.search(r"layers\.(\d+)", key)
            if layer and int(layer.group(1)) >= 4:
                continue
            shape = list(shape)
            if shape[0] == 248320:
                shape[0] = 4096
            if "experts." in key or key.endswith(".mlp.gate.weight"):
                shape[0] = 16
            if ".shard_" in key:
                shape[0] = 24
            if dtype == "I64":
                yield key, getattr(model.language_model.model.layers[1].ple.ple_embedding, key.split(".")[-1])
            else:
                yield (
                    key,
                    torch.empty(shape, dtype=torch.bfloat16, device="cpu").uniform_(-0.01, 0.01, generator=generator),
                )

    with patch.object(DefaultModelLoader, "get_all_weights", synthetic_weights):
        model = LLM(
            model=str(root),
            tensor_parallel_size=1,
            skip_tokenizer_init=True,
            dtype="float16",
            enforce_eager=not graph,
            compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}
            if graph
            else {},
            language_model_only=True,
            enable_prefix_caching=False,
            async_scheduling=False,
            max_model_len=4200,
            max_num_seqs=4,
            max_num_batched_tokens=1024,
            mamba_cache_dtype="float16",
            mamba_ssm_cache_dtype="float16",
            quantization="ascend" if w8a8 else None,
            kv_cache_memory_bytes=512 * 1024**2,
            disable_log_stats=True,
        )
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, detokenize=False)
    previous = {}
    for lengths in [[16, 8], [2111, 16], [3600, 3597, 2099]]:
        out = model.generate([{"prompt_token_ids": list(range(10, 10 + n))} for n in lengths], params, use_tqdm=False)
        for n, result in zip(lengths, out, strict=True):
            tokens = list(result.outputs[0].token_ids)
            assert len(tokens) == 8 and all(0 <= token < 4096 for token in tokens)
            print(json.dumps({"input": n, "output": tokens, "repeat": n in previous}), flush=True)
            if n in previous:
                assert previous[n] == tokens
            previous[n] = tokens


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--w8a8", action="store_true")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        run(
            Path(directory),
            json.loads(args.config.read_text()),
            json.loads(args.manifest.read_text()),
            args.w8a8,
            args.graph,
        )
