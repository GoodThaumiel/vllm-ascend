# SPDX-License-Identifier: Apache-2.0
"""Verify the staged Ascend310P3 operator package before the service A/B."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path


def loaded_paths():
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            paths.add(Path(fields[5]).resolve())
    return paths


def digest_files(*paths):
    hashes = []
    for path in paths:
        with path.open("rb") as stream:
            hashes.append(hashlib.file_digest(stream, "sha256").hexdigest())
    return hashlib.sha256(("\n".join(hashes) + "\n").encode()).hexdigest()


def bundle_digest(loaded, expected, kernel, mapped):
    if expected is None or loaded is None or loaded.resolve() != expected.resolve():
        raise RuntimeError(f"Expected the binding at {expected}, resolved {loaded}")
    if loaded.resolve() not in mapped:
        raise RuntimeError(f"The process did not map {loaded}")
    # AscendC emits the kernel either next to its binding or under lib/.
    # Reject a stale same-name kernel from LD_LIBRARY_PATH or another build.
    candidates = {path.resolve() for path in (loaded.parent / "lib" / kernel, loaded.parent / kernel)}
    matches = candidates & mapped
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one mapped {kernel} next to {loaded} or in its lib/ directory")
    return digest_files(loaded, matches.pop())


def inspect_runtime(package, device, *, check_conv=False, check_optional_prefill=False):
    import torch
    import torch_npu

    import vllm_ascend
    from vllm_ascend._310p.operator_libraries import resolve_operator_library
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

    gmm_binding = load_prefill_gmm_library()
    wy_binding = load_compute_wy_library()
    conv_binding = None
    if check_conv:
        from vllm_ascend._310p.ops.gdn_prefill import load_prefill_conv_library

        conv_binding = load_prefill_conv_library()
    optional = ()
    if check_optional_prefill:
        from vllm_ascend._310p.ops.prefill_gmm import load_prefill_route_library
        from vllm_ascend._310p.ops.prefill_q_norm import (
            load_prefill_gated_norm_library,
            load_prefill_hidden_norm_library,
            load_prefill_q_norm_library,
        )

        optional = (
            (
                "qnorm_bundle_sha256",
                load_prefill_q_norm_library(),
                "libprefill_310p_q_norm.so",
                "libprefill_310p_q_norm_kernel.so",
            ),
            (
                "hidden_norm_bundle_sha256",
                load_prefill_hidden_norm_library(),
                "libprefill_310p_hidden_norm.so",
                "libprefill_310p_hidden_norm_kernel.so",
            ),
            (
                "gated_norm_bundle_sha256",
                load_prefill_gated_norm_library(),
                "libprefill_310p_gated_norm.so",
                "libprefill_310p_gated_norm_kernel.so",
            ),
            (
                "moe_route_bundle_sha256",
                load_prefill_route_library(),
                "libprefill_310p_route_torch.so",
                "libprefill_310p_route_kernel.so",
            ),
        )
    mapped = loaded_paths()
    if opapi.resolve() not in mapped:
        raise RuntimeError(f"The process did not map {opapi}")
    native_bindings = [path for path in mapped if path.parent == package and path.name.startswith("vllm_ascend_C.")]
    if len(native_bindings) != 1:
        raise RuntimeError(f"Expected one native vllm_ascend_C binding from {package}, mapped {native_bindings}")
    native_bundle = digest_files(native_bindings[0], opapi)
    gmm = bundle_digest(
        gmm_binding,
        resolve_operator_library("libreplayssm_310p_prefill_gmm_torch.so"),
        "libreplayssm_310p_prefill_gmm_kernel.so",
        mapped,
    )
    wy = bundle_digest(
        wy_binding,
        resolve_operator_library("libreplayssm_310p_compute_wy.so"),
        "libreplayssm_310p_compute_wy_kernel.so",
        mapped,
    )
    report = {
        "package": str(package),
        "operator_bindings": [str(p) for p in (gmm_binding, wy_binding, conv_binding, *(o[1] for o in optional)) if p],
        "device": device_name,
        "torch": torch.__version__,
        "torch_npu": torch_npu.__version__,
        "ho_registrations": ho,
        "opapi": str(opapi),
        "native_operator_bundle_sha256": native_bundle,
        "gmm_bundle_sha256": gmm,
        "gmm1_indexed": hasattr(torch.ops.replayssm_310p_prefill_gmm, "gmm1_indexed"),
        "wy_bundle_sha256": wy,
    }
    if check_conv:
        report["conv_bundle_sha256"] = bundle_digest(
            conv_binding, resolve_operator_library("libprefill_310p_conv.so"), "libprefill_310p_conv_kernel.so", mapped
        )
        report["conv_strided"] = hasattr(torch.ops.prefill_310p_conv, "conv_strided")
        report["conv_indexed"] = hasattr(torch.ops.prefill_310p_conv, "conv_indexed")
        report["conv_split_qkv"] = hasattr(torch.ops.prefill_310p_conv, "conv_split_qkv")
    for name, loaded, binding, kernel in optional:
        report[name] = (
            bundle_digest(loaded, resolve_operator_library(binding), kernel, mapped) if loaded is not None else "absent"
        )
    if check_optional_prefill:
        report["gated_norm_folded"] = hasattr(torch.ops.prefill_310p_gated_norm, "forward_folded")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Expected staged vllm_ascend package directory")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--check-conv", action="store_true", help="Check the staged Conv1d binding and kernel")
    parser.add_argument(
        "--check-optional-prefill", action="store_true", help="Record optional normalization and MoE route bundles"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = inspect_runtime(
            args.package, args.device, check_conv=args.check_conv, check_optional_prefill=args.check_optional_prefill
        )
    except (OSError, RuntimeError) as exc:
        parser.error(str(exc))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
