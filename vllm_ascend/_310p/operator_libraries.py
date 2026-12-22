# SPDX-License-Identifier: Apache-2.0
"""Resolve each 310P operator from its local build before the image bundle."""

import logging
from pathlib import Path

import torch

logger = logging.getLogger("vllm.ascend.310p")
BUNDLE = Path(__file__).resolve().with_name("_operator_libs")
EXPERIMENTAL = Path(__file__).resolve().parents[2] / "experimental"

# Only use the project's known build directories. In particular, never pick up
# backup trees, probe variants or another project's similarly named library.
_PROJECTS = {
    "libdflash_310p_torch.so": "dflash_310p_ascendc",
    "librgdr_v310_cube_fp16_torch.so": "rgdr_v310_ablation",
    "libreplayssm_sd_310p_torch.so": "replayssm_sd_310p_ascendc",
    "libqwen4_310p_torch.so": "qwen4_310p",
    "libreplayssm_310p_compute_wy.so": "chunk_gdr_310p_ascendc",
    "libprefill_310p_conv.so": "chunk_gdr_310p_ascendc",
    "libprefill_310p_q_norm.so": "chunk_gdr_310p_ascendc",
    "libprefill_310p_hidden_norm.so": "chunk_gdr_310p_ascendc",
    "libprefill_310p_gated_norm.so": "chunk_gdr_310p_ascendc",
    "libreplayssm_310p_prefill_gmm_torch.so": "gmm_310p_ascendc",
    "libprefill_310p_route_torch.so": "gmm_310p_ascendc",
    "libreplayssm_310p_gmm1_exact_torch.so": "gmm_310p_ascendc",
}


def resolve_operator_library(name: str) -> Path | None:
    project = _PROJECTS.get(name)
    if project:
        for build in ("build", "build-c921"):
            candidate = EXPERIMENTAL / project / build / name
            if candidate.is_file():
                return candidate
    path = BUNDLE / name
    return path if path.is_file() else None


def load_operator_library(name: str, namespace: str, *operators: str) -> Path | None:
    path = resolve_operator_library(name)
    if path is None:
        return None
    if not operators_registered(namespace, *operators):
        # Never retry another build after dlopen: registration may be partial.
        try:
            torch.ops.load_library(str(path))
        except OSError as exc:
            raise OSError(f"Failed to load 310P operator {path}: {exc.__cause__ or exc}") from exc
        logger.info("310P operator library loaded: %s", path)
    if not operators_registered(namespace, *operators):
        raise RuntimeError(f"{path} did not register {namespace} operators {operators}")
    return path


def operators_registered(namespace: str, *operators: str) -> bool:
    ops = getattr(torch.ops, namespace)
    return all(hasattr(ops, operator) for operator in operators)
