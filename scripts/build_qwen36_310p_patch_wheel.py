# SPDX-License-Identifier: Apache-2.0
"""Package the pinned 310P runtime and prebuilt AscendC operators as an installable wheel."""

import argparse
import hashlib
import importlib.machinery
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

DIST = "qwen36_310p_patch"
VERSION = "0.1.0"
ROOT = Path(__file__).resolve().parents[1]
BASE_VERSIONS = {"vllm": "0.30.0", "vllm-ascend": "0.30.0", "torch": "2.10.0", "torch-npu": "2.10.0.post7"}
OPERATOR_LIBRARIES = {
    "dflash_310p_torch": "dflash_310p_kernel",
    "rgdr_v310_cube_fp16_torch": "rgdr_v310_cube_fp16_kernel",
    "replayssm_310p_compute_wy": "replayssm_310p_compute_wy_kernel",
    "prefill_310p_conv": "prefill_310p_conv_kernel",
    "replayssm_310p_prefill_gmm_torch": "replayssm_310p_prefill_gmm_kernel",
    "prefill_310p_route_torch": "prefill_310p_route_kernel",
    "prefill_310p_q_norm": "prefill_310p_q_norm_kernel",
    "prefill_310p_hidden_norm": "prefill_310p_hidden_norm_kernel",
    "prefill_310p_gated_norm": "prefill_310p_gated_norm_kernel",
    "replayssm_310p_gmm1_exact_torch": "replayssm_310p_gmm1_exact_kernel",
    "replayssm_sd_310p_torch": "replayssm_sd_310p_kernel",
}


def stock_package() -> Path:
    spec = importlib.util.find_spec("vllm_ascend")
    if spec is None or spec.origin is None:
        raise SystemExit("Build inside the 310P base image or pass --base-package.")
    return Path(spec.origin).parent


def install_stock_native(base: Path, source: Path, package: Path) -> None:
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        extension = source / f"vllm_ascend_C{suffix}"
        if extension.is_file():
            shutil.copy2(extension, package)
            break
    else:
        raise SystemExit(f"The stock ACLNN extension is missing in {source}.")

    shutil.copy2(base / "_build_info.py", package)
    shutil.copy2(base / "_version.py", package)
    shutil.copytree(source / "_cann_ops_custom", package / "_cann_ops_custom", dirs_exist_ok=True)


def install_operators(source: Path, package: Path) -> dict[str, str]:
    bundle = package / "_310p" / "_operator_libs"
    (bundle / "lib").mkdir(parents=True)
    hashes = {}
    for binding, kernel in OPERATOR_LIBRARIES.items():
        for name in (f"lib{binding}.so", f"lib/lib{kernel}.so"):
            artifact = source / name
            if not artifact.is_file():
                raise SystemExit(f"Build the mixed192-serve bundle and ReplaySSM operator before packaging: {artifact}")
            data = artifact.read_bytes()
            if data[:6] != b"\x7fELF\x02\x01" or int.from_bytes(data[18:20], "little") != 183:
                raise SystemExit(f"Expected a Linux AArch64 shared library: {artifact}")
            shutil.copy2(artifact, bundle / name)
            hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def build(args: argparse.Namespace) -> None:
    if sys.platform != "linux" or platform.machine() != "aarch64" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Build the wheel in the Linux AArch64 Python 3.12 base image.")
    versions = {name: importlib.metadata.version(name) for name in BASE_VERSIONS}
    if any(versions[name].split("+", 1)[0] != expected for name, expected in BASE_VERSIONS.items()):
        raise SystemExit(f"The wheel must be assembled in the v0.30.0-310p base image: {versions}")
    base = args.base_package or stock_package()
    package_source = ROOT / "vllm_ascend"
    if base.resolve() == package_source.resolve():
        raise SystemExit("Pass the base image's unpatched vllm_ascend package with --base-package.")

    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="qwen36-310p-wheel-") as temp:
        staging = Path(temp)
        package = staging / "qwen36_310p_patch_runtime" / "vllm_ascend"
        shutil.copytree(
            package_source, package,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", "*.so", "_operator_libs", "_cann_ops_custom", "_build_info.py", "_version.py"
            ),
        )
        install_stock_native(base, args.native_package or base, package)
        hashes = install_operators(args.operator_bundle, package)
        shutil.copy2(ROOT / "packaging/qwen36_310p/bootstrap.py", staging / "_qwen36_310p_patch.py")
        (staging / "00_qwen36_310p_patch.pth").write_text(
            "import _qwen36_310p_patch; _qwen36_310p_patch.activate()\n", encoding="utf-8"
        )
        (package / "_310p" / "_operator_libs" / "manifest.json").write_text(
            json.dumps(
                {"source_commit": args.source_commit, "cann": "9.2.1", "base_versions": versions, "sha256": hashes},
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )
        metadata = staging / f"{DIST}-{VERSION}.dist-info"
        metadata.mkdir()
        # The wheel layers onto a complete image. Resolving the base image's
        # transitive requirements during installation can replace its pinned runtime.
        (metadata / "METADATA").write_text(
            "Metadata-Version: 2.1\n"
            f"Name: {DIST.replace('_', '-')}\nVersion: {VERSION}\n"
            "Summary: Qwen3.6-35B-A3B operator patch for vLLM-Ascend on 310P3\n"
            "Requires-Python: >=3.12,<3.13\n",
            encoding="utf-8",
        )
        (metadata / "WHEEL").write_text(
            "Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: cp312-cp312-linux_aarch64\n",
            encoding="utf-8",
        )
        shutil.copy2(ROOT / "LICENSE", metadata)
        subprocess.run([sys.executable, "-m", "wheel", "pack", str(staging), "-d", str(args.output)], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator-bundle", type=Path, required=True)
    parser.add_argument("--base-package", type=Path)
    parser.add_argument(
        "--native-package", type=Path,
        help="ABI-matched vllm_ascend_C and CANN vendor directory with the 310P GDN operators",
    )
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
