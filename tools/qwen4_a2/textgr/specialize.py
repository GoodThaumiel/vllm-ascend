# SPDX-License-Identifier: Apache-2.0
"""Specialize private copies of the pinned CANN headers, never the installed OPP."""

import sys
from pathlib import Path


def replace(path: Path, before: str, after: str) -> None:
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError(f"Unexpected CANN source in {path}: {before}")
    path.write_text(source.replace(before, after))


def specialize(root: Path, variant: str) -> None:
    base = root / "arch22/kernel"
    if variant in ("Dnkv", "M64"):
        small = base / "hc_forward_small_kernel.hpp"
        replace(small, "RunSmallNCubesC0Direct<32u, 32u>", "RunSmallNCubesC0Direct<32u, 16u>")
        replace(base / "hc_forward_mul_sum_kernel.hpp", "SmallN ? HC_L1K0_SMALL_F16", "SmallN ? 1024u")
        source = small.read_text()
        start = source.index("if (C0PreferN128")
        end = source.index("else if (C0PreferN32", start)
        small.write_text(source[:start] + source[end + len("else ") :])
        if variant == "M64":
            # Four M tiles and five N tiles cover a 256 x 260 projection on 20 Cubes.
            replace(small, "RunSmallNCubesC0Direct(resource,", "RunSmallNCubesC0Direct<64u, 64u>(resource,")
    elif variant == "Pgv":
        large = base / "hc_forward_large_kernel.hpp"
        replace(large, "tla::Int<64>, tla::Int<512>, tla::Int<128>", "tla::Int<112>, tla::Int<272>, tla::Int<256>")
        replace(large, "tla::Int<64>, tla::Int<512>, tla::Int<32>", "tla::Int<112>, tla::Int<272>, tla::Int<32>")
        replace(large, "mo += 64u", "mo += 112u")
        replace(large, "mo < 64u ? actualM - mo : 64u", "mo < 112u ? actualM - mo : 112u")
    else:
        raise ValueError(variant)
    vector = root / "arch22/block/block_epilogue_hc_v0.hpp"
    source = vector.read_text()
    start = source.index("        // A2 与 nn")
    end = source.index("\n    }", source.index("WaitFlag<HardEvent::MTE3_V>(kEv[1]);", start))
    vector.write_text(source[:start] + Path(__file__).with_name("v0.inc").read_text() + source[end:])


if __name__ == "__main__":
    specialize(Path(sys.argv[1]), sys.argv[2])
