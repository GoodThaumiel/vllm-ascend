# SPDX-License-Identifier: Apache-2.0
"""Compare saved TP2, TP4 and TP8 JSON reports, never substituting a 40-layer run for a projection."""

import argparse
import csv
import json
import math
from pathlib import Path


def load(paths):
    runs = {}
    for path in paths:
        data = json.loads(path.read_text())
        if data["schema"] != "q4_layers_1":
            raise ValueError("Unsupported report schema")
        for run in data["runs"]:
            plan = run["plan"]
            tp = plan["tp"]
            if tp in runs or tp not in (2, 4, 8):
                raise ValueError(f"Unexpected or duplicate TP{tp}")
            table = {}
            for row in run["rows"]:
                record = dict(zip(run["columns"], row, strict=True))
                key = record["length"], record["c"], record["phase"]
                if (
                    key in table
                    or not isinstance(key[0], int)
                    or not isinstance(key[1], int)
                    or key[2] not in ("prefill", "mix", "decode")
                ):
                    raise ValueError("Unexpected case")
                table[key] = record
            runs[tp] = plan, table
    if 2 not in runs or len(runs) < 2:
        raise ValueError("Supply one TP2 run plus TP4 and/or TP8")
    return runs


def results(runs):
    ref, base = runs[2]
    for tp in sorted(runs.keys() - {2}):
        plan, table = runs[tp]
        changed = [k for k in ("depths", "preset", "config_sha256", "steps", "repeats") if ref[k] != plan[k]]
        if ref.get("input_seed", 20261225) != plan.get("input_seed", 20261225):
            changed.append("input_seed")
        for key in sorted(table):
            other = table[key]
            a = base.get(key)
            row = dict(tp=tp, length=key[0], c=key[1], phase=key[2])
            if changed:
                row["status"] = "settings_" + "_".join(changed)
            elif a is None:
                row["status"] = "no_reference"
            elif a["status"] != "ok":
                row["status"] = "tp2_" + a["status"]
            elif other["status"] != "ok":
                row["status"] = "test_" + other["status"]
            elif not a["shape_id"] or other["shape_id"] != a["shape_id"]:
                row["status"] = "different_shapes"
            else:
                row["status"] = "ok"
                row["context_tp2"] = a["context"]
                row["context_test"] = other["context"]
                for depth in [*(f"d{d}" for d in ref["depths"]), "target"]:
                    for metric in (
                        "worker_ms",
                        "forward_ms",
                        "wait_ms",
                        "transit_ms",
                        "ar_wait_ms",
                        "ag_wait_ms",
                        "ar_transit_ms",
                        "ag_transit_ms",
                        "first_two_ar_wait_ms",
                        "textgr_ms",
                        "gmm_ms",
                    ):
                        name = f"{depth}_{metric}"
                        x, y = a.get(name), other.get(name)
                        if x is None or y is None:
                            continue
                        if not all(math.isfinite(v) and v >= 0 for v in (x, y)):
                            raise ValueError("Invalid duration")
                        row["tp2_" + name] = x
                        row["test_" + name] = y
                        row["delta_" + name] = round(y - x, 5)
                        row["pct_" + name] = round(100 * (y / x - 1), 3) if x > 0 else None
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = list(results(load(args.files)))
    with args.out.open("x", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)
    print(f"Matched {sum(r['status'] == 'ok' for r in rows)} / {len(rows)} rows. Positive delta = slower than TP2.")


if __name__ == "__main__":
    main()
