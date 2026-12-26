# SPDX-License-Identifier: Apache-2.0
"""Stage the paired A3 plugin privately. Never change the installed site."""

import ast
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = {
    "ascend_config.py": "7ec1cb893e5da2df13b2108b530d61cb9d76e50bd58bff261a826356d849698d",
    "device/hardware_profile.py": "9be7cc39920838a438ffc06535462a047ca9fcad2c01fc7de928069210721125",
    "ops/fused_moe/fused_moe.py": "a8201b73c54908c183b2647f70b0b7dc53bab3d84341f6a3b5a5a80f7e2c4666",
    "ops/fused_moe/routed_experts.py": "b8e1e8b222eca58de3edaa0a5f7f758b2d5bcee29538c096da7fe693f68a3147",
    "models/qwen4_exp/hc_fused.py": "ab26d8f3c0a3bdc68358ff683c7a84f090320118698324e259f8bf0322487c24",
    "ops/triton/qwen4_exp/hc.py": "19c96a9a07b86128a19b17b892de7867d2cb09628fbae91d8dee0b3aa263c3f1",
}


def stage():
    source = (Path(os.environ["Q4_A3_SITE"]) / "vllm_ascend").resolve(strict=True)
    build = ast.parse((source / "_build_info.py").read_text())
    if not any(
        isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name)
        and n.targets[0].id == "__device_type__"
        and ast.literal_eval(n.value) == "A3"
        for n in build.body
    ):
        raise RuntimeError("Expected the paired A3 plugin")
    if not list(source.glob("vllm_ascend_C*.so")) or not (source / "_cann_ops_custom/vendors").is_dir():
        raise RuntimeError("Missing compiled A3 plugin or custom operators")
    for file, digest in BASE.items():
        if hashlib.sha256((source / file).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unpaired A3 source {file}")
    out = ROOT / "build/q4a3"
    out.mkdir(parents=True, exist_ok=True)
    site = Path(tempfile.mkdtemp(prefix="stage.", dir=out)) / "site"
    pkg = site / "vllm_ascend"
    shutil.copytree(source, pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_textgr"))
    for file in (
        *BASE,
        "models/qwen4_exp/rewrite_scheduler.py",
        "models/qwen4_exp/textgr_trial.py",
        "models/qwen4_exp/textgr_plan.py",
        "models/qwen4_exp/capabilities.py",
    ):
        shutil.copy2(ROOT / "vllm_ascend" / file, pkg / file)
    link = site.parent / "new"
    link.symlink_to(site)
    os.replace(link, out / "site")
    print("Private A3 site", site)


if __name__ == "__main__":
    stage()
