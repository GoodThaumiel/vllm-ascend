# SPDX-License-Identifier: Apache-2.0
"""Load the AscendC operator bundle packaged in the 310P3 image."""

from pathlib import Path

import torch

BUNDLE = Path(__file__).resolve().with_name("_operator_libs")


def load_operator_library(name: str, namespace: str, *operators: str, fallback: Path | None = None) -> Path | None:
    path = BUNDLE / name
    if not path.is_file():
        if fallback is None or not fallback.is_file():
            return None
        path = fallback
    if not operators_registered(namespace, *operators):
        torch.ops.load_library(str(path))
    if not operators_registered(namespace, *operators):
        raise RuntimeError(f"{path} did not register {namespace} operators {operators}")
    return path


def operators_registered(namespace: str, *operators: str) -> bool:
    ops = getattr(torch.ops, namespace)
    return all(hasattr(ops, operator) for operator in operators)
