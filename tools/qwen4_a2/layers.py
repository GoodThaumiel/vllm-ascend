# SPDX-License-Identifier: Apache-2.0
"""Serial TP4 / TP8 orchestrator. Keep the parent free of accelerator imports."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from layer_report import combine


def devices(value, tp):
    ids = value.split(",")
    if len(ids) != tp or any(not x.isdecimal() for x in ids) or len(set(map(int, ids))) != tp:
        raise ValueError(f"Set ASCEND_RT_VISIBLE_DEVICES or --devices to {tp} distinct assigned device IDs")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--tp", choices=("4", "8", "both"), default="both")
    parser.add_argument("--devices", default=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--preset", choices=("reference", "full"), default="reference")
    parser.add_argument("--trace", choices=("none", "all", "focus"), default="all")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--input-seed", type=int, default=20261225)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    if not args.out.is_absolute():
        parser.error("Use an absolute output path")
    groups = [4, 8] if args.tp == "both" else [int(args.tp)]
    if not args.report_only and not args.model:
        parser.error("--model required")
    assigned = args.devices
    if not assigned and args.tp == "both" and not (args.report_only or args.dry_run):
        parser.error("Select the eight assigned devices using --devices or ASCEND_RT_VISIBLE_DEVICES")
    ids = devices(assigned, max(groups)) if assigned else None
    if not args.dry_run and not args.report_only:
        args.out.mkdir(parents=True)
    for tp in groups:
        out = args.out / f"tp{tp}"
        cmd = [sys.executable, str(Path(__file__).with_name("layer_profile.py")), "--tp", str(tp), "--out", str(out)]
        if args.report_only:
            cmd.append("--report-only")
        else:
            cmd.extend(
                [
                    "--model",
                    str(args.model),
                    "--preset",
                    args.preset,
                    "--trace",
                    args.trace,
                    "--input-seed",
                    str(args.input_seed),
                    "--steps",
                    str(args.steps),
                    "--repeats",
                    str(args.repeats),
                    "--lengths",
                    *map(str, args.lengths),
                    "--batches",
                    *map(str, args.batches),
                ]
            )
            if args.dry_run:
                cmd.append("--dry-run")
            if args.exact:
                cmd.append("--exact")
        env = os.environ.copy()
        if ids:
            env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(ids[:tp])
        print("TP", tp, "devices", env.get("ASCEND_RT_VISIBLE_DEVICES", "inherited"), flush=True)
        subprocess.run(cmd, env=env, check=True)
    if not args.dry_run:
        combine(args.out, groups)


if __name__ == "__main__":
    main()
