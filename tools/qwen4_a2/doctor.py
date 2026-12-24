# SPDX-License-Identifier: Apache-2.0
"""Inspect the active vLLM installation without initializing torch or the NPU."""

from importlib import metadata, util
from pathlib import Path

from packaging.requirements import Requirement

CORE = "65ada0c40e18d1100deee9c3deb351326a309e82"
REQUIRED = (
    "models/qwen4_exp/amd/hyperconnection.py",
    "models/qwen4_exp/amd/mtp.py",
    "models/qwen4_exp/common/ngram_embedding.py",
    "v1/core/kv_cache_config_builder.py",
    "v1/core/kv_cache_planning.py",
)
VIT = "model_executor/layers/rotary_embedding/mrope_vit_setup.py"


def missing_api(root: Path):
    missing = [path for path in REQUIRED if not (root / path).is_file()]
    path = root / "v1/core/sched/scheduler.py"
    text = path.read_text() if path.is_file() else ""
    for key in ("max_num_active_reqs", "kv_holding_waiting", "async_kv_waiting"):
        if f"self.{key}" not in text:
            missing.append(f"Scheduler.{key}")
    return missing


def main():
    spec = util.find_spec("vllm")
    if spec is None or not spec.origin:
        raise SystemExit("Missing vLLM")
    root = Path(spec.origin).resolve().parent
    print("Loaded vLLM path", root)
    print("Target commit", CORE)
    print("Optional ViT module", (root / VIT).is_file())
    missing = missing_api(root)
    for item in missing:
        print("Missing API", item)
    try:
        dist = metadata.distribution("vllm")
    except metadata.PackageNotFoundError:
        raise SystemExit("Missing vLLM distribution metadata") from None
    print("vLLM distribution", dist.version)
    for key in ("torch", "torch-npu", "transformers", "triton-ascend", "cann-ops-transformer"):
        try:
            print(key, metadata.version(key))
        except metadata.PackageNotFoundError:
            print(key, "no distribution metadata")
    for entry in dist.requires or ():
        req = Requirement(entry)
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        try:
            version = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            version = None
        if not version or not req.specifier.contains(version, prereleases=True):
            print("Review dependency", req, "installed", version)
    if missing:
        raise SystemExit("Incompatible engine API. Use the paired Qwen4 image or install the pinned core locally.")
    print("Required source layout present. Device, imports and runtime still need validation.")


if __name__ == "__main__":
    main()
