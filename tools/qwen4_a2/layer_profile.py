# SPDX-License-Identifier: Apache-2.0
"""Profile normal V2 batches with a shortened Qwen4 backbone, without modifying installed packages."""

import argparse
import contextlib
import hashlib
import importlib.metadata
import importlib.util
import itertools
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from launch import KERNELS, SCHEDULER, check_install
from layer_report import report


def check_model(config):
    cfg = config.get("text_config", config)
    layers = cfg.get("layer_types")
    if layers is None and cfg.get("full_attention_interval") == 4:
        layers = (["linear_attention"] * 3 + ["full_attention"]) * 10
    if (
        cfg.get("num_hidden_layers") != 40
        or cfg.get("hidden_size") != 2048
        or not layers
        or len(layers) != 40
        or layers != layers[:4] * 10
        or layers[:3] != ["linear_attention"] * 3
        or layers[3] not in ("full_attention", "indexed_attention", "qwen_sparse_attention")
        or cfg.get("ple_layer_ids") != [2]
        or cfg.get("mlp_only_layers")
        or cfg.get("decoder_sparse_step", 1) != 1
    ):
        raise ValueError("Expected Qwen4-35B-A3B, 10 repeated 3+1 blocks and PLE only at layer 2")


def overlay(core, dest, depth):
    # Link everything except the one Python module. Layer registration, weight loading,
    # cache layout, global layer IDs and the separate MTP model stay intact.
    src = core
    dst = dest / "vllm"
    for component in ("models", "qwen4_exp", "amd", "model.py"):
        dst.mkdir()
        for x in src.iterdir():
            if x.name not in (component, "__pycache__"):
                (dst / x.name).symlink_to(x)
        src = src / component
        dst = dst / component
    code = src.read_text()
    loop = "enumerate(self.layers), self.start_layer, self.end_layer"
    if code.count(loop) != 1 or "class Qwen4ExpModel(" not in code:
        raise RuntimeError("Unknown Qwen4 implementation. Expected vLLM 65ada0c40")
    code = code.replace(loop, f"enumerate(self.layers), self.start_layer, {depth}")
    code += f"\n_probe_depth = {depth}\n"
    compile(code, str(dst), "exec")
    dst.write_text(code)


def options(args, directory):
    cfg = dict(
        model=str(args.model),
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=9216,
        max_num_seqs=32,
        max_num_batched_tokens=8192 if args.preset == "reference" else 16384,
        enable_prefix_caching=True,
        async_scheduling=False,
        gpu_memory_utilization=0.90,
        mamba_cache_dtype="bfloat16",
        mamba_ssm_cache_dtype="bfloat16",
        generation_config="vllm",
        seed=17,
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
        disable_log_stats=True,
        additional_config={"tp_kernel_overrides": list(KERNELS)},
        worker_extension_cls="layer_worker.LayerTiming",
    )
    if args.tp == 2:
        # The paired 910C image supplies its own TP2 kernels.
        cfg.pop("additional_config")
        if args.preset != "reference":
            raise ValueError("TP2 reference requires MNBT 8192")
    if args.preset == "full":
        cfg.update(block_size=896, scheduler_cls=SCHEDULER)
    if args.trace != "none":
        cfg["profiler_config"] = dict(
            profiler="torch",
            torch_profiler_dir=str(directory / "raw"),
            torch_profiler_with_stack=False,
            ignore_frontend=True,
        )
    return cfg


def wave(llm, length, c, stagger, steps, input_seed, tokens_out=None):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    if not llm.reset_prefix_cache():
        raise RuntimeError("Prefix reset failed")
    engine = llm.llm_engine
    ids = []
    ready = set()

    def add(i):
        rng = random.Random(input_seed + i)
        tokens = rng.choices(range(1000, 30000), k=length)
        rid = f"probe-{i}"
        ids.append(rid)
        engine.add_request(
            rid,
            TokensPrompt(prompt_token_ids=tokens),
            SamplingParams(temperature=0, max_tokens=(i % 5 + 1) * 100, detokenize=False),
        )

    for i in range(1 if stagger else c):
        add(i)
    remaining = steps
    for _ in range(4 * c + steps + 48):
        outputs = engine.step()
        for out in outputs:
            if out.outputs and out.outputs[0].token_ids:
                ready.add(out.request_id)
                if tokens_out is not None:
                    tokens_out[out.request_id] = list(out.outputs[0].token_ids)
        if any(out.finished for out in outputs):
            print(
                "early finish",
                length,
                c,
                [
                    (o.request_id, o.outputs[0].finish_reason, len(o.outputs[0].token_ids))
                    for o in outputs
                    if o.finished and o.outputs
                ],
                flush=True,
            )
            break
        if stagger and len(ids) == 1 and ready:
            for i in range(1, c):
                add(i)
        elif len(ready) == c:
            if remaining == 0:
                break
            remaining -= 1
    else:
        print("WARNING step limit reached, possible KV preemption", length, c, flush=True)
    if engine.has_unfinished_requests():
        engine.abort_request(ids)
    if engine.has_unfinished_requests():
        raise RuntimeError("Unfinished requests after abort")


def timings(llm, tp):
    data = dict(llm.collective_rpc("q4_read_timing"))
    if sorted(data) != list(range(tp)) or len({len(v) for v in data.values()}) != 1 or not data[0]:
        raise RuntimeError("Incomplete worker timing data")
    result = []
    for step in zip(*(data[k] for k in range(tp))):
        info = {k: v for k, v in step[0].items() if not k.endswith("_ms")}
        if any(any(v[k] != x for k, x in info.items()) for v in step):
            raise RuntimeError("Inconsistent per-rank schedule")
        result.append(dict(info, **{k: [v[k] for v in step] for k in ("forward_ms", "worker_ms")}))
    return result


def capture(llm, directory, name, tp, fn):
    raw = directory / "raw"
    raw.mkdir(exist_ok=True)
    before = set(raw.glob("*ascend_pt"))
    llm.start_profile()
    try:
        fn()
    finally:
        llm.stop_profile()
    rows = timings(llm, tp)
    dest = directory / "profiles" / name
    dest.mkdir(parents=True)
    for _ in range(120):
        new = set(raw.glob("*ascend_pt")) - before
        if len(new) == tp and all((p / "FRAMEWORK").is_dir() for p in new):
            break
        time.sleep(1)
    else:
        raise RuntimeError(f"{name}: expected {tp} rank traces in {raw}")
    for path in new:
        path.rename(dest / path.name)
    (dest / "steps.json").write_text(json.dumps(rows))


def execute(args):
    from vllm import LLM

    directory = args.out / f"d{args.depth}"
    opts = options(args, directory)
    if args.mrv2:
        opts["worker_extension_cls"] = "mrv2_probe.LightTiming"
    if args.qsa_decode:
        opts["worker_extension_cls"] = "qsa_worker.QsaTiming"
    llm = LLM(**opts)
    ranks = llm.collective_rpc("q4_begin_timing", args=(args.depth,))
    if sorted(ranks) != list(range(args.tp)):
        raise RuntimeError("Rank setup failed")
    wave(llm, 2048, 1, False, 2, args.input_seed)
    timings(llm, args.tp)
    if args.mrv2 or args.qsa_decode:
        if args.qsa_decode:
            from qsa_worker import run
        else:
            from mrv2_probe import run

        try:
            run(llm, args, wave, timings)
        finally:
            if hasattr(llm, "shutdown"):
                llm.shutdown()
        return
    cases = list(itertools.product(args.lengths, args.batches))
    staged = set()
    with (directory / "events.jsonl").open("x", buffering=1) as f:
        for rep in range(args.repeats):
            for length, c in cases if rep % 2 == 0 else reversed(cases):
                for stagger in (False, True):
                    if stagger and (length, c) not in staged:
                        continue
                    wave(llm, length, c, stagger, args.steps, args.input_seed)
                    rows = timings(llm, args.tp)
                    if not stagger and c > 1 and not any(0 < x["pre"] < x["n"] for x in rows):
                        staged.add((length, c))
                    record = dict(length=length, c=c, stagger=stagger, rep=rep, rows=rows)
                    print(json.dumps(record), file=f)
                    print("measured", args.depth, rep, length, c, stagger, len(rows), flush=True)
    if "profiler_config" in opts:
        for length, c in cases:
            if args.trace == "focus" and (length, c) not in ((4096, 8), (4096, 32)):
                continue
            for stagger in (False, True):
                if stagger and (length, c) not in staged:
                    continue
                name = f"l{length}_c{c}_s{int(stagger)}"
                print("trace", name, flush=True)
                capture(
                    llm,
                    directory,
                    name,
                    args.tp,
                    lambda length=length, c=c, stagger=stagger: wave(llm, length, c, stagger, 4, args.input_seed),
                )
    if hasattr(llm, "shutdown"):
        llm.shutdown()


def analyse(directory):
    from torch_npu.profiler.profiler import analyse as parse

    for file in sorted(directory.glob("d*/profiles/*/steps.json")):
        if not all(
            (p / "ASCEND_PROFILER_OUTPUT/kernel_details.csv").is_file()
            and (p / "ASCEND_PROFILER_OUTPUT/communication.json").is_file()
            for p in file.parent.glob("*ascend_pt")
        ):
            try:
                parse(str(file.parent), max_process_number=2, export_type="text")
            except (RuntimeError, OSError, ValueError) as exc:
                print("Trace export failed", file.parent.name, type(exc).__name__, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--tp", type=int, choices=(2, 4, 8), default=4)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preset", choices=("reference", "full"), default="reference")
    p.add_argument("--lengths", type=int, nargs="+", choices=(2048, 4096, 8192), default=[2048, 4096, 8192])
    p.add_argument("--batches", type=int, nargs="+", choices=(1, 4, 8, 16, 32), default=[1, 4, 8, 16, 32])
    p.add_argument("--input-seed", type=int, default=20261225)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--trace", choices=("all", "focus", "none"), default="all")
    p.add_argument("--mrv2", action="store_true", help="Paired C8 4K host probe on a 12-layer reference model")
    p.add_argument("--qsa-decode", action="store_true", help="Paired 40-layer Decode with AscendC QSA metadata")
    p.add_argument("--exact", action="store_true", help="Run the real 40-layer model instead of estimating")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--depth", type=int, choices=(4, 12, 40), help=argparse.SUPPRESS)
    args = p.parse_args()
    os.umask(0o077)
    if not args.out.is_absolute():
        p.error("--out must be absolute")
    if args.qsa_decode:
        if args.mrv2 or args.report_only or args.depth not in (None, 40):
            p.error("--qsa-decode runs a standalone 40-layer comparison")
        args.exact, args.trace = True, "none"
    if args.mrv2:
        if args.exact or args.report_only or args.preset != "reference" or args.depth not in (None, 12):
            p.error("--mrv2 uses the 12-layer reference model only")
        args.lengths, args.batches, args.trace = [4096], [8], "none"
    if args.report_only:
        plan = json.loads((args.out / "plan.json").read_text())
        if plan["tp"] != args.tp:
            raise ValueError("report TP mismatch")
        analyse(args.out)
        report(args.out)
        return
    if not args.model or not args.model.is_absolute() or not (args.model / "config.json").is_file():
        p.error("Use an absolute path to the local model")
    check_model(json.loads((args.model / "config.json").read_text()))
    if (
        args.repeats < 1
        or not 2 <= args.steps <= 64
        or len(set(args.lengths)) != len(args.lengths)
        or len(set(args.batches)) != len(args.batches)
    ):
        p.error("Use unique cases, positive repeats and 2-64 decode steps")
    if args.depth:
        execute(args)
        return
    depths = [40] if args.exact else [4, 12]
    if args.mrv2:
        depths = [12]
    plan = dict(
        tp=args.tp,
        depths=depths,
        input_seed=args.input_seed,
        lengths=args.lengths,
        batches=args.batches,
        steps=args.steps,
        preset=args.preset,
        trace=args.trace,
        repeats=args.repeats,
        config_sha256=hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest(),
    )
    if args.mrv2:
        plan["probe_sha256"] = hashlib.sha256(Path(__file__).with_name("mrv2_probe.py").read_bytes()).hexdigest()
    print(json.dumps(plan), flush=True)
    if args.dry_run:
        return
    if args.out.exists():
        p.error("Choose a new output directory")
    if args.tp == 2:
        import torch
        import torch_npu  # noqa: F401

        if torch.npu.device_count() != 2:
            raise RuntimeError("Expected an isolated two-die 910C environment")
        names = [torch.npu.get_device_name(i) for i in range(2)]
        if not all(name.lower().startswith(("ascend910_93", "ascend910c")) for name in names):
            raise RuntimeError(f"Expected two 910C dies, found {names}")
        print("TP2", names, flush=True)
    else:
        check_install(args.tp)
    plan["packages"] = {}
    for pkg in ("vllm", "torch", "torch-npu", "triton-ascend", "transformers", "cann-ops-transformer"):
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            plan["packages"][pkg] = importlib.metadata.version(pkg)
    plan["devices"] = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "inherited")
    args.out.mkdir(parents=True)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2))
    core = Path(importlib.util.find_spec("vllm").origin).resolve().parent
    if 4 in depths:
        with tempfile.TemporaryDirectory(prefix="q4-validate-") as tmp:
            overlay(core, Path(tmp), 4)
    for depth in depths:
        folder = args.out / f"d{depth}"
        folder.mkdir()
        with tempfile.TemporaryDirectory(prefix="layer-core-", dir=folder) as tmp:
            if depth != 40:
                overlay(core, Path(tmp), depth)
            paths = [tmp, str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), VLLM_CACHE_ROOT=str(folder / "cache"))
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--depth", str(depth)], env=env, check=True)
    if args.mrv2 or args.qsa_decode:
        return
    if args.trace != "none":
        analyse(args.out)
    report(args.out)


if __name__ == "__main__":
    main()
