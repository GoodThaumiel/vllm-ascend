# SPDX-License-Identifier: Apache-2.0
"""Verify the staged Ascend310P3 operator package before the service A/B."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path


def bundle_digest(loaded, directory, binding, kernel):
    expected = directory / binding
    if loaded is None or loaded.resolve() != expected:
        raise RuntimeError(f"Expected the binding at {expected}, resolved {loaded}")
    files = (expected, directory / "lib" / kernel)
    hashes = []
    for path in files:
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    return hashlib.sha256(("\n".join(hashes) + "\n").encode()).hexdigest()


def inspect_runtime(package, device):
    import torch
    import torch_npu

    import vllm_ascend
    from vllm_ascend._310p.ops.compute_wy import load_compute_wy_library
    from vllm_ascend._310p.ops.prefill_gmm import load_prefill_gmm_library
    from vllm_ascend.utils import enable_custom_op

    package = package.resolve(strict=True)
    loaded_package = Path(vllm_ascend.__file__).resolve().parent
    if loaded_package != package:
        raise RuntimeError(f"Expected vllm_ascend in {package}, imported {loaded_package}")
    torch.npu.set_device(device)
    device_name = torch.npu.get_device_name(device)
    if "310p3" not in device_name.lower():
        raise RuntimeError(f"Expected Ascend310P3, got {device_name}")
    if not enable_custom_op():
        raise RuntimeError("The installed 310P C++ binding did not register its custom operators")

    ho = ("chunk_gated_delta_rule_fwd_h", "chunk_fwd_o")
    missing_ops = [name for name in ho if not hasattr(torch.ops._C_ascend, name)]
    if missing_ops:
        raise RuntimeError(f"Legacy GDN H/O registrations missing: {', '.join(missing_ops)}")
    opapi = package / "_cann_ops_custom/vendors/custom_transformer/op_api/lib/libcust_opapi.so"
    api = ctypes.CDLL(str(opapi))
    for op in ("aclnnChunkGatedDeltaRuleFwdH", "aclnnChunkFwdO"):
        for symbol in (op, f"{op}GetWorkspaceSize"):
            if not hasattr(api, symbol):
                raise RuntimeError(f"{symbol} is missing from {opapi}")

    bundle = package / "_310p/_operator_libs"
    gmm = bundle_digest(
        load_prefill_gmm_library(),
        bundle,
        "libreplayssm_310p_prefill_gmm_torch.so",
        "libreplayssm_310p_prefill_gmm_kernel.so",
    )
    wy = bundle_digest(
        load_compute_wy_library(),
        bundle,
        "libreplayssm_310p_compute_wy.so",
        "libreplayssm_310p_compute_wy_kernel.so",
    )
    return {
        "package": str(package),
        "device": device_name,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "ho_registrations": ho,
        "opapi": str(opapi),
        "gmm_bundle_sha256": gmm,
        "wy_bundle_sha256": wy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Expected staged vllm_ascend package directory")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = inspect_runtime(args.package, args.device)
    except (OSError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
