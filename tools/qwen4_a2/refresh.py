# SPDX-License-Identifier: Apache-2.0
"""Upgrade the private 56070bf/ec4d8d0 A2 site without changing its binaries."""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# Only replace known TP4 sources. Preserve local edits elsewhere, including
# the optional rotary import workaround, paired core and TextGR symlink.
PACK_V1 = {
    "device/hardware_profile.py": "bd1b2f3461e522eb2e0be2639929eb617931a0b4e88e85aa60ef77a56ca4ed8b",
    "ascend_config.py": "5638f6e20723dbd8059be1780b391097d42e671530e85cb156f2fb43430ce91b",
    "ops/fused_moe/routed_experts.py": "dbdead07c8470cca3556b547f7c11a2b85b0c110549569539bee6fb7b92ea522",
}

PREVIOUS = {
    "device/hardware_profile.py": "85d8351b06898387cc261a68bd4f7812687211c18f218780e04b89e758d41cbd",
    "ops/fused_moe/fused_moe.py": "a8201b73c54908c183b2647f70b0b7dc53bab3d84341f6a3b5a5a80f7e2c4666",
    "ops/triton/qwen4_exp/hc.py": "8b533affa6df7012670769f305a2f2f1d7166c9e353c36000f526e85f875f238",
    "models/qwen4_exp/textgr_plan.py": "e3bb84ce246baa66b37b3918f7d8cb8c049b17ae9d0a428d1e39b19e778ea0fc",
    "models/qwen4_exp/textgr_trial.py": "250b0f7dd1b790bd25c5228f0d4d0c98e3b8ea5065adaba97624680758f6cddf",
    "ascend_config.py": "977bb1fb1ff823b2359a7e6a5dcfa38fabed3c0e6d898d24bfdfb6ce09369baa",
    "ops/fused_moe/routed_experts.py": "93ce3b4f6b78f196b90439ef99b8351a8596ae42cc35df3e8aed176c10eef054",
}


# Keep local source protection when refreshing an existing 61be9e8 or
# 9f83133 install. These versions only support M64 up to 768 rows.
MID_V1 = {
    "ascend_config.py": "31905572994f2691a28c0216fc26dac1988544513eaab4f22931072e54916504",
    "models/qwen4_exp/textgr_plan.py": "e13ace58bd482a85642533afd72f32d14ae83eb1677e1f648ee1850ec5b689a2",
    "models/qwen4_exp/textgr_trial.py": "3a165d698d86ce43e1d1c199dddef2f653f899bbf6a8d3bd580d0dcc988cf713",
}


def verify(site: Path) -> None:
    for name in PREVIOUS:
        path = Path("vllm_ascend") / name
        if (site / path).read_bytes() != (ROOT / path).read_bytes():
            raise RuntimeError(f"Outdated {path}. Run bash tools/qwen4_a2/run.sh refresh")


def refresh() -> None:
    out = ROOT / "build/q4a2"
    link = out / "site"
    old = link.resolve(strict=True)
    pkg = old / "vllm_ascend"
    if not link.is_symlink() or not old.is_relative_to(out) or old == out:
        raise RuntimeError("Expected the private build.sh site symlink under build/q4a2")
    if not (pkg / "_build_info.py").is_file() or not list(pkg.glob("vllm_ascend_C*.so")):
        raise RuntimeError("Private plugin is incomplete")
    updates = []
    for name, digest in PREVIOUS.items():
        src = ROOT / "vllm_ascend" / name
        installed = pkg / name
        if installed.resolve() != installed:
            raise RuntimeError(f"Unexpected linked Python source: {installed}")
        data = installed.read_bytes()
        if data != src.read_bytes():
            if hashlib.sha256(data).hexdigest() not in (digest, MID_V1.get(name), PACK_V1.get(name)):
                raise RuntimeError(f"Local or incompatible changes in {installed}. Original site left untouched.")
            updates.append(name)
    if not updates:
        print("Already current:", old)
        return

    stage = Path(tempfile.mkdtemp(prefix="python.", dir=out))
    new = stage / "site"
    try:
        shutil.copytree(old, new, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in updates:
            shutil.copy2(ROOT / "vllm_ascend" / name, new / "vllm_ascend" / name)
        verify(new)
        textgr = Path("vllm_ascend/models/qwen4_exp/_textgr")
        for binary in ("bridge.so", "Dnkv.so", "Pgv.so", "M64.so"):
            if (old / textgr / binary).is_file() and not (new / textgr / binary).is_file():
                raise RuntimeError(f"Missing TextGR library in staged site: {binary}")
        (stage / "previous").symlink_to(old)
        (stage / "next").symlink_to(new)
        if link.resolve() != old:
            raise RuntimeError("Private site changed during refresh")
        os.replace(stage / "next", link)
    except Exception:
        shutil.rmtree(stage)
        raise
    print("Private A2 site:", new)
    print("Previous site:", old)


if __name__ == "__main__":
    refresh()
