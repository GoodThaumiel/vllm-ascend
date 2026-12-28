# SPDX-License-Identifier: Apache-2.0
"""Materialize only the source delta in a temporary directory, never in site-packages."""
import base64
import csv
import hashlib
import io
import json
import shutil
import subprocess
import sys
from importlib import metadata, util
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
DIST = "qwen36_310p_patch-0.2.0"
TAG = "cp312-cp312-linux_aarch64"
RUNTIME = "qwen36_310p_patch_runtime"
EXT = "vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"


def checked(path, digest):
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Missing or changed file: {path}. Check stock v0.30.0 and the native bundle.")
    return path


def prepare(base, root, manifest, merged):
    diffs = []
    for rel, digest in manifest["original"].items():
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        src = base / rel
        shutil.copyfile(src if merged else checked(src, digest), dst)
        diffs.append(HERE / "patches" / (rel + ".patch"))
    opts = ["--reverse", "--check"] if merged else []
    subprocess.run(["git", "apply", "--recount", *opts, *diffs], cwd=root, check=True)
    for rel in manifest["new"]:
        dst, src = root / rel, HERE / "src" / rel
        if merged:
            checked(base / rel, hashlib.sha256(src.read_bytes()).hexdigest())
            continue
        if (base / rel).exists():
            raise ValueError(f"{rel} already exists. Use stock v0.30.0 or native-only mode after merging.")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    files = sorted([*manifest["original"], *manifest["new"]])
    for rel in files:
        compile(((base if merged else root) / rel).read_bytes(), rel, "exec")
    return [] if merged else files


def installed_base():
    # pip's build environment hides the installed release. Query the invoking
    # interpreter for its location without importing torch or initializing CANN.
    try:
        version = metadata.version("vllm-ascend")
        origin = util.find_spec("vllm_ascend").origin
    except metadata.PackageNotFoundError:
        probe = """
import json
from importlib import metadata, util
spec = util.find_spec("vllm_ascend")
if spec is None:
    raise SystemExit("Install this patch in the v0.30.0-310p image.")
print(json.dumps([metadata.version("vllm-ascend"), spec.origin]))
"""
        version, origin = json.loads(subprocess.check_output([sys.executable, "-I", "-c", probe]))
    if version.split("+")[0] != "0.30.0":
        raise ValueError(f"Expected vllm-ascend 0.30.0, found {version}")
    return Path(origin).resolve().parents[1]


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    base = installed_base()
    manifest = json.loads((HERE / "manifest.json").read_text())
    merged = (config_settings or {}).get("native-only") == "1"
    with TemporaryDirectory() as temp:
        root = Path(temp)
        files = prepare(base, root, manifest, merged)
        return assemble(root, wheel_directory, manifest, files)


def assemble(root, output, manifest, python_files):
    modules = {"vllm_ascend.vllm_ascend_C": EXT}
    name = f"{DIST}-{TAG}.whl"
    for rel in python_files:
        module = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        modules[module] = rel
    # Keep the build offline, including on images without a separate wheel package.
    with ZipFile(Path(output) / name, "w", ZIP_DEFLATED) as whl:
        record = io.StringIO()
        rows = csv.writer(record, lineterminator="\n")

        def add(path, data):
            whl.writestr(path, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.writerow([path, f"sha256={digest}", len(data)])

        for rel in sorted(python_files):
            add(f"{RUNTIME}/{rel}", (root / rel).read_bytes())
        for rel, digest in manifest["native"].items():
            add(f"{RUNTIME}/{rel}", checked(HERE / "native" / rel, digest).read_bytes())
        startup = (HERE / "bootstrap.py").read_text() + f"MODULES.update({modules!r})\n"
        add("_qwen36_310p_patch.py", startup.encode())
        add("00_qwen36_310p_patch.pth", "import _qwen36_310p_patch; _qwen36_310p_patch.activate()\n".encode())
        info = f"{DIST}.dist-info"
        add(f"{info}/LICENSE", (HERE / "LICENSE").read_bytes())
        add(f"{info}/METADATA", (
            "Metadata-Version: 2.1\nName: qwen36-310p-patch\nVersion: 0.2.0\n"
            "Requires-Python: >=3.12,<3.13\nRequires-Dist: vllm-ascend==0.30.0\n"
        ).encode())
        add(f"{info}/WHEEL", f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {TAG}\n".encode())
        rows.writerow([f"{info}/RECORD", "", ""])
        whl.writestr(f"{info}/RECORD", record.getvalue())
    return name
