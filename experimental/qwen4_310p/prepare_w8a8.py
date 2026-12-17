# SPDX-License-Identifier: Apache-2.0
"""Create a local loader view referencing original Qwen4 weights, without rewriting them."""

import argparse
import json
from pathlib import Path


def description(weight_names, config):
    experts = config["num_experts"]
    desc = {"model_quant_type": "W8A8_DYNAMIC", "optional": {"qwen4_310p_quantize_experts_on_load": True}}
    for name in weight_names:
        if name.endswith(".weight"):
            desc[name] = "FLOAT"
    for layer in range(config["num_hidden_layers"]):
        stem = f"model.language_model.layers.{layer}.mlp.experts"
        if not all(f"{stem}.{p}" in weight_names for p in ("gate_up_proj", "down_proj")):
            raise ValueError(f"Missing original fused expert tensors for {stem}")
        for expert in range(experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                desc[f"{stem}.{expert}.{proj}.weight"] = "W8A8_DYNAMIC"
    return desc


def prepare(source, output):
    source = source.resolve(strict=True)
    cfg = json.loads((source / "config.json").read_text())
    if (
        cfg.get("model_type") != "qwen4_moe"
        or cfg.get("quantization_config")
        or (source / "quant_model_description.json").exists()
    ):
        raise ValueError("Expected the unquantized Qwen4-35B-A3B directory")
    index = json.loads((source / "model.safetensors.index.json").read_text())["weight_map"]
    if not all((source / filename).is_file() for filename in set(index.values())):
        raise ValueError("Incomplete checkpoint")
    desc = description(index, cfg["text_config"])
    if source in output.resolve().parents:
        raise ValueError("Choose a separate sibling directory outside the source checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.is_file() and not item.name.startswith("."):
            (output / item.name).symlink_to(item)
    (output / "quant_model_description.json").write_text(json.dumps(desc, indent=2) + "\n")
    print(f"Created 310P on-load W8A8 expert view at {output}. Keep {source} mounted.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
