# SPDX-License-Identifier: Apache-2.0
"""Build a private module overlay from a Git diff and the installed 0.30.0 files."""
import hashlib
import json
import shutil
import subprocess
from importlib import metadata, util
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from wheel.wheelfile import WheelFile

HERE = Path(__file__).resolve().parent
DIST = "qwen36_310p_patch-0.2.0"
TAG = "cp312-cp312-linux_aarch64"
RUNTIME = "qwen36_310p_patch_runtime"
EXT = "vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(base, output, kit=HERE, *, merged=False):
    manifest = json.loads((kit / "manifest.json").read_text())
    patch = kit / "qwen36-310p-v0.30.0.patch"
    native = kit / "operators.zip"
    if sha(native) != manifest["native"] or sha(patch) != manifest["patch"]:
        raise ValueError("Damaged patch or operator bundle")
    modules = {"vllm_ascend.vllm_ascend_C": EXT}
    name = f"{DIST}-{TAG}.whl"
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = manifest["files"]
        for rel, (before, after) in files.items():
            src = base / rel
            if merged:
                if not src.is_file() or sha(src) != after:
                    raise ValueError(f"Merge the patch before requesting native-only mode: {rel}")
                continue
            if before is None and not src.exists():
                continue
            if not src.is_file() or sha(src) != before:
                raise ValueError(f"{rel} differs from stock v0.30.0. Use a clean release tree.")
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, root / rel)
        if not merged:
            subprocess.run(["git", "apply", str(patch.resolve())], cwd=root, check=True)
        python_files = {} if merged else files
        for rel, (_, after) in python_files.items():
            if sha(root / rel) != after:
                raise ValueError(f"Unexpected result for {rel}")
            module = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
            modules[module] = rel
        with WheelFile(Path(output) / name, "w") as whl, ZipFile(native) as assets:
            for rel in sorted(python_files):
                whl.writestr(f"{RUNTIME}/{rel}", (root / rel).read_bytes())
            for rel in assets.namelist():
                whl.writestr(f"{RUNTIME}/{rel}", assets.read(rel))
            startup = (kit / "bootstrap.py").read_text() + f"MODULES.update({modules!r})\n"
            whl.writestr("_qwen36_310p_patch.py", startup.encode())
            whl.writestr("00_qwen36_310p_patch.pth", "import _qwen36_310p_patch; _qwen36_310p_patch.activate()\n".encode())
            info = f"{DIST}.dist-info"
            whl.writestr(f"{info}/LICENSE", (kit / "LICENSE").read_bytes())
            whl.writestr(f"{info}/METADATA", (
                "Metadata-Version: 2.1\nName: qwen36-310p-patch\nVersion: 0.2.0\n"
                "Requires-Python: >=3.12,<3.13\nRequires-Dist: vllm-ascend==0.30.0\n"
            ).encode())
            whl.writestr(f"{info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {TAG}\n".encode())
    return name


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    if metadata.version("vllm-ascend").split("+")[0] != "0.30.0":
        raise ValueError("Requires the vLLM-Ascend 0.30.0 release image")
    # Do not import torch, torch_npu or the plugin during installation.
    base = Path(util.find_spec("vllm_ascend").origin).resolve().parents[1]
    merged = (config_settings or {}).get("native-only") == "1"
    return build(base, wheel_directory, merged=merged)
