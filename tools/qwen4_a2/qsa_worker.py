# SPDX-License-Identifier: Apache-2.0
"""Full model, paired QSA decode on the same workers and graph."""

import hashlib
import json
import statistics

from layer_worker import LayerTiming
from qsa_fast import DecodeMetadata


class QsaTiming(LayerTiming):
    def qsa_mode(self, mode):
        from vllm.models.qwen4_exp.common import qsa_indexer

        ref = qsa_indexer._build_qsa_metadata_torch
        current = qsa_indexer.build_qsa_metadata
        if current is not ref and not isinstance(current, DecodeMetadata):
            raise RuntimeError(f"Unexpected QSA implementation {current}")
        stats = dict(current.stats) if isinstance(current, DecodeMetadata) else {}
        qsa_indexer.build_qsa_metadata = ref if mode == "torch" else DecodeMetadata(ref, verify=mode == "check")
        return int(self.rank), stats


def select(rows, c):
    return [
        i
        for i, row in enumerate(rows)
        if row["n"] == c
        and not row["pre"]
        and row["m"] == row["pad"] == 4 * c
        and row["verify"] == 3 * c
        and all(not pre and size == 4 for pre, size in row["shape"])
    ]


def run(llm, args, wave, timings):
    ranks = list(range(args.tp))

    def switch(mode):
        data = dict(llm.collective_rpc("qsa_mode", args=(mode,)))
        if sorted(data) != ranks:
            raise RuntimeError("Missing worker")
        return data

    def one(length, c, mode, rep):
        tokens = {}
        switch(mode)
        try:
            wave(llm, length, c, False, args.steps, args.input_seed, tokens)
            rows = timings(llm, args.tp)
        finally:
            calls = switch("torch")
        js = select(rows, c)
        item = dict(
            length=length,
            c=c,
            mode=mode,
            rep=rep,
            calls=calls,
            selected=js,
            rows=rows,
            digest=hashlib.sha256(json.dumps(tokens, sort_keys=True).encode()).hexdigest(),
            counts={k: len(v) for k, v in tokens.items()},
        )
        print(json.dumps(item), file=detail, flush=True)
        if not js:
            raise RuntimeError(f"No full decode steps for {length} C{c}")
        if mode != "torch" and any(min(v.get("ring", 0), v.get("compressed", 0)) < len(js) for v in calls.values()):
            raise RuntimeError(f"Missing QSA hits for {length} C{c}, {len(js)} steps: {calls}")
        ms = [max(rows[j]["forward_ms"]) for j in js]
        print(mode, rep, length, c, len(js), round(statistics.mean(ms), 3), calls[0], flush=True)
        return item

    def summary(items):
        return [
            round(statistics.mean(max(v["rows"][j][field]) for v in items for j in v["selected"]), 5)
            for field in ("forward_ms", "worker_ms")
        ]

    result = {"schema": "q4_qsa_1", "plan": json.loads((args.out / "plan.json").read_text()), "cases": []}
    dest = args.out / f"qsa_tp{args.tp}.json"
    with (args.out / "qsa_steps.jsonl").open("x") as detail:
        for length in args.lengths:
            for c in args.batches:
                check = one(length, c, "check", -1)
                by_mode = {"torch": [], "fused": []}
                matches = []
                for rep in range(args.repeats):
                    for mode in ("torch", "fused") if rep % 2 == 0 else ("fused", "torch"):
                        by_mode[mode].append(one(length, c, mode, rep))
                    left, right = by_mode["torch"][-1], by_mode["fused"][-1]
                    matches.append(left["digest"] == right["digest"])
                report = dict(
                    length=length,
                    c=c,
                    verified=check["calls"],
                    matched=matches,
                    steps={k: [len(x["selected"]) for x in v] for k, v in by_mode.items()},
                    forward_worker_ms={k: summary(v) for k, v in by_mode.items()},
                )
                result["cases"].append(report)
                dest.write_text(json.dumps(result))
                print("summary", report, flush=True)
