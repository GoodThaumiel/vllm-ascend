# SPDX-License-Identifier: Apache-2.0
"""Produce a pip-installable delta and a preassembled wheel from the same Git patch."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from backend import EXT, HERE, RUNTIME, build, sha

BASE = "c09d3e20b9c45c80b34ae3781440d90904a44023"
ARTIFACT = "4b7a0e23246fa9724f168bc6142dc7b7c5fcc570d3aff99afbfc4f239838f01d"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE.parents[1])


def release(previous, out):
    if sha(previous) != ARTIFACT:
        raise ValueError("Expected the validated Qwen36 0.1.0 cp312 Linux AArch64 wheel")
    kit = out / "qwen36-310p-delta"
    kit.mkdir(exist_ok=True, parents=True)
    for name in ("backend.py", "bootstrap.py", "pyproject.toml", "README.md"):
        shutil.copyfile(HERE / name, kit / name)
    (kit / "LICENSE").write_bytes(git("show", BASE + ":LICENSE"))
    native = kit / "operators.zip"
    with ZipFile(previous) as old, ZipFile(native, "w", ZIP_DEFLATED) as assets:
        for path in old.namelist():
            rel = path.removeprefix(RUNTIME + "/")
            if rel == EXT or rel.startswith(("vllm_ascend/_310p/_operator_libs/", "vllm_ascend/_cann_ops_custom/")):
                assets.writestr(rel, old.read(path))
    patch = kit / "qwen36-310p-v0.30.0.patch"
    patch.write_bytes(git("diff", "--binary", BASE, "HEAD", "--", "vllm_ascend"))
    files = {}
    with TemporaryDirectory() as tmp:
        for line in git("diff", "--name-status", BASE, "HEAD", "--", "vllm_ascend").decode().splitlines():
            kind, rel = line.split("\t")
            if kind not in ("M", "A") or not rel.endswith(".py"):
                raise ValueError(line)
            source = Path(tmp) / rel
            if kind == "M":
                source.parent.mkdir(exist_ok=True, parents=True)
                source.write_bytes(git("show", f"{BASE}:{rel}"))
            files[rel] = [sha(source) if source.exists() else None, hashlib.sha256(git("show", f"HEAD:{rel}")).hexdigest()]
        data = {"base": BASE, "patch": sha(patch), "native": sha(native), "files": files}
        (kit / "manifest.json").write_text(json.dumps(data, indent=2) + "\n")
        print(build(Path(tmp), out, kit))
    shutil.copyfile(patch, out / patch.name)
    # Archive only our release inputs, even if the output directory was used before.
    with TemporaryDirectory() as tmp:
        clean = Path(tmp) / kit.name
        clean.mkdir()
        for name in ("backend.py", "bootstrap.py", "pyproject.toml", "README.md", "LICENSE",
                     "manifest.json", native.name, patch.name):
            shutil.copyfile(kit / name, clean / name)
        shutil.make_archive(str(kit), "gztar", root_dir=tmp, base_dir=kit.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    release(args.previous, args.output)
