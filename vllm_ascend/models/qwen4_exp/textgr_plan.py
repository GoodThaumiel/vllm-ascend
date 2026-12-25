# SPDX-License-Identifier: Apache-2.0
"""Tiling policy shared by the trial dispatcher and CPU tests."""

MAX_CORES = 20  # Verified workspace/tiling envelope on the source implementation.
MAX_TILE = 112
ALIGNMENT = 8


def plan(rows: int, cores: int, *, mid_limit: int = 0) -> int | None:
    """Return the per-core tile height, or keep the native kernel."""
    if not 1 <= cores <= MAX_CORES:
        return None
    if 1 <= rows <= 128:
        return 128
    if mid_limit in (768, 1536) and cores == MAX_CORES and 129 <= rows <= mid_limit:
        return 256
    if not 1024 <= rows <= 16384:
        return None
    waves = (rows + MAX_TILE * cores - 1) // (MAX_TILE * cores)
    quantum = ALIGNMENT * waves * cores
    return ALIGNMENT * ((rows + quantum - 1) // quantum)
