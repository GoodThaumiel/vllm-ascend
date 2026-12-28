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
        return assemble(root, output, kit, python_files, kit / "LICENSE")


def assemble(root, output, kit, python_files, license_path):
    modules = {"vllm_ascend.vllm_ascend_C": EXT}
    name = f"{DIST}-{TAG}.whl"
    for rel in python_files:
        module = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        modules[module] = rel
    with WheelFile(Path(output) / name, "w") as whl, ZipFile(kit / "operators.zip") as assets:
        for rel in sorted(python_files):
            whl.writestr(f"{RUNTIME}/{rel}", (root / rel).read_bytes())
        for rel in assets.namelist():
            whl.writestr(f"{RUNTIME}/{rel}", assets.read(rel))
        startup = (kit / "bootstrap.py").read_text() + f"MODULES.update({modules!r})\n"
        whl.writestr("_qwen36_310p_patch.py", startup.encode())
        whl.writestr("00_qwen36_310p_patch.pth", "import _qwen36_310p_patch; _qwen36_310p_patch.activate()\n".encode())
        info = f"{DIST}.dist-info"
        whl.writestr(f"{info}/LICENSE", license_path.read_bytes())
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
    if (HERE / "manifest.json").exists():
        return build(base, wheel_directory, merged=merged)

    # A shallow checkout already has the patched sources. Do not require the
    # base Git object, an old wheel, or a second copy of the diff.
    root = HERE.parents[1]
    if sha(HERE / "operators.zip") != "d92b83fe92176e511c2125237a3486ae4c855ac1ff32694577d1531f10a20302":
        raise ValueError("Unexpected 310P operator archive")
    files = (HERE / "modules.txt").read_text().splitlines()
    if merged:
        for rel in files:
            if not (base / rel).is_file() or sha(base / rel) != sha(root / rel):
                raise ValueError(f"Merge {rel} into the installed tree before using native-only mode")
        files = []
    return assemble(root, wheel_directory, HERE, files, root / "LICENSE")
