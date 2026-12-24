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
PREVIOUS = {
    "ascend_config.py": "977bb1fb1ff823b2359a7e6a5dcfa38fabed3c0e6d898d24bfdfb6ce09369baa",
    "ops/fused_moe/routed_experts.py": "93ce3b4f6b78f196b90439ef99b8351a8596ae42cc35df3e8aed176c10eef054",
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
            if hashlib.sha256(data).hexdigest() != digest:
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
        for binary in ("bridge.so", "Dnkv.so", "Pgv.so"):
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
