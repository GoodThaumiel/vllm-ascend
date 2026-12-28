# SPDX-License-Identifier: Apache-2.0
"""Build the 310P package from a clean copy of the release and the reviewed delta."""
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "kernel_src"
EXT = "vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"
IGNORE = shutil.ignore_patterns(
    ".git", "__pycache__", "*.pyc", "*.so", "*.so.*", "*.a", "*.o", "*.whl", "*.run",
    "CMakeFiles", "CMakeCache.txt",
)
OPS = (
    "chunk_gated_delta_rule_fwd_h", "chunk_fwd_o", "chunk_gated_delta_rule_fwd_h_vllm",
    "chunk_fwd_o_vllm", "causal_conv1d_v310", "recurrent_gated_delta_rule_v310",
)


def stage_source(base, root, manifest):
    source = Path(os.environ.get("VLLM_ASCEND_SRC", base)).resolve()
    if "VLLM_ASCEND_SRC" not in os.environ and not (source / "csrc/build_aclnn.sh").is_file():
        source = Path("/vllm-workspace/vllm-ascend")
    for rel, digest in manifest["csrc_base"].items():
        path = source / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or modified {path}. Set VLLM_ASCEND_SRC to a clean v0.30.0 checkout.")
    if not (source / "csrc/third_party/catlass/include/catlass/catlass.hpp").is_file():
        raise FileNotFoundError(f"Missing CATLASS headers in {source}/csrc/third_party/catlass")
    root.mkdir()
    for name in ("CMakeLists.txt", ".gitmodules"):
        shutil.copyfile(source / name, root / name)
    # csrc/cmake/third_party/build is checked-in CMake source.
    def ignore_outputs(path, names):
        skip = IGNORE(path, names)
        if Path(path) == source / "csrc":
            skip.update({"build", "build_out", "build_cache", "output"})
        return skip

    for name in ("cmake", "csrc"):
        shutil.copytree(source / name, root / name, ignore=ignore_outputs)
    # Reuse the release's content-keyed protobuf dependency when present.
    # Never seed build_cache/custom_operator or the vendor output.
    deps = source / "csrc/build_cache/third_party/ascend_protobuf_build_transformer"
    if deps.is_dir():
        shutil.copytree(deps, root / deps.relative_to(source), symlinks=True)
    for name in ("experimental", "scripts"):
        shutil.copytree(SOURCE / name, root / name, ignore=IGNORE)
    shutil.copytree(SOURCE / "csrc/moe", root / "csrc/moe", dirs_exist_ok=True, ignore=IGNORE)
    patches = sorted((SOURCE / "csrc").glob("*.patch"))
    subprocess.run(["git", "apply", "--recount", *patches], cwd=root, check=True)


def build_native(base, root, manifest):
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "aarch64", (3, 12)):
        raise RuntimeError("Build inside the v0.30.0-310p Linux aarch64 Python 3.12 image.")
    cann = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann-9.2.1")).resolve()
    gmm = cann / "opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/quant_grouped_matmul_dequant/op_kernel"
    if not (cann / "set_env.sh").is_file() or not (gmm / "quant_grouped_matmul_dequant_kernel.h").is_file():
        raise FileNotFoundError(f"Set ASCEND_HOME_PATH to the CANN 9.2.1 toolkit with GMM source. Checked {cann}")
    jobs = int(os.environ.get("MAX_JOBS", "1"))
    if jobs < 1:
        raise ValueError("MAX_JOBS must be positive")
    stage_source(base, root, manifest)
    env = os.environ.copy()
    # The compiler subprocesses need the image's Torch, CMake and CANN packages.
    for key in ("PATH", "PYTHONPATH"):
        if key in env:
            env[key] = os.pathsep.join(p for p in env[key].split(os.pathsep) if "pip-build-env-" not in p)
    subprocess.run(["bash", "scripts/build_native.sh", sys.executable, cann, str(jobs)],
                   cwd=root, env=env, check=True)
    return artifacts(root, manifest)


def artifacts(root, manifest):
    package = root / "vllm_ascend"
    vendor = package / "_cann_ops_custom/vendors/custom_transformer"
    for op in OPS:
        if not any((vendor / "op_impl/ai_core/tbe/kernel/ascend310p" / op).glob("*.o")):
            raise FileNotFoundError(f"No Ascend310P kernel built for {op}")
    for path in (root / EXT, vendor / "op_api/lib/libcust_opapi.so"):
        if not path.is_file():
            raise FileNotFoundError(path)
    bundle = package / "_310p/_operator_libs"
    bindings = sorted(bundle.glob("*.so"))
    kernels = sorted((bundle / "lib").glob("*.so"))
    if len(bindings) != 11 or len(kernels) != 11:
        raise ValueError(f"Incomplete build: {len(bindings)} bindings and {len(kernels)} kernels")
    hashes = {str(p.relative_to(bundle)): hashlib.sha256(p.read_bytes()).hexdigest() for p in bindings + kernels}
    (bundle / "manifest.json").write_text(json.dumps({"source_commit": manifest["kernel"], "sha256": hashes}, indent=2))
    return sorted(str(p.relative_to(root)) for p in package.rglob("*") if p.is_file())
