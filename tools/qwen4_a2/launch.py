# SPDX-License-Identifier: Apache-2.0
"""Local Qwen4 serving on dedicated A2 TP2/4/8 or A3 TP2 devices."""

import argparse
import json
import os
import tempfile
from pathlib import Path

KERNELS = ("hc_vector", "gmm_nz", "textgr", "qsa")
SCHEDULER = "vllm_ascend.models.qwen4_exp.rewrite_scheduler.RewriteScheduler"


def bundled(args):
    return args.mode == "full" and not getattr(args, "legacy_full", False)


def options(args):
    full = bundled(args)
    wide = full or getattr(args, "wide", False)
    window = full or getattr(args, "prompt_window", False)
    decode = getattr(args, "qsa_decode", False)
    metadata = (full and not decode) or getattr(args, "qsa_wide", False)
    pack = (full and not getattr(args, "no_qsa_pack", False)) or getattr(args, "qsa_pack", False)
    return wide, window, decode, metadata, pack


def b4(args):
    return getattr(args, "b4_v2", False) or getattr(args, "b4_v3", False)


def validate_b4(args):
    v3 = getattr(args, "b4_v3", False)
    folder = getattr(args, "profile_dir", None)
    pending = getattr(args, "pending", None)
    probe = getattr(args, "engine_probe", False)
    if pending is not None or probe:
        if not v3 or args.mode != "full" or pending not in (None, 1, 2):
            raise ValueError("--pending and --engine-probe require full --b4-v3")
        if probe and folder is None:
            raise ValueError("--engine-probe requires --benchmark --profile-dir")
    if folder is not None and (
        not folder.is_absolute()
        or not bundled(args)
        or not args.benchmark
        or (args.tp == 2 and not v3)
        or getattr(args, "verify_step", False)
    ):
        raise ValueError(
            "--profile-dir needs an absolute directory, B4 full --benchmark, no --verify-step and V3 for TP2"
        )
    if getattr(args, "no_b4_moe", False) and not v3:
        raise ValueError("--no-b4-moe requires --b4-v3")
    if v3 and getattr(args, "b4_v2", False):
        raise ValueError("Select one B4 version")
    if getattr(args, "verify_step", False) and (not b4(args) or args.mode != "full"):
        raise ValueError("--verify-step requires full --b4-v2 or --b4-v3")
    if not b4(args):
        return
    if args.tp not in ((2, 4, 8) if v3 else (4, 8)) or args.mode not in ("check", "full"):
        raise ValueError("B4 requires check or full with V2 TP4/8 or V3 TP2/4/8")
    if any(getattr(args, k, False) for k in ("stock_graph", "legacy_full", "no_qsa_pack", "qsa_decode")):
        raise ValueError("B4 requires integrated full graphs and wide QSA packing")


def command(args):
    validate_b4(args)
    wide, window, decode, wide_kernel, pack = options(args)
    if args.tp == 2 and (not bundled(args) or not wide_kernel or not pack):
        raise ValueError("A3 TP2 requires the integrated full worker")
    if getattr(args, "legacy_full", False) and args.mode != "full":
        raise ValueError("--legacy-full requires full")
    if window and (not wide or args.mode not in ("scheduled", "full")):
        raise ValueError("--prompt-window requires --wide with scheduled or full mode")
    kernels = KERNELS if args.mode == "full" else tuple(args.kernel)
    if args.kernel and args.mode != "scheduled":
        raise ValueError("--kernel is only for scheduled mode")
    cmd = [
        "vllm",
        "serve",
        str(args.model),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--served-model-name",
        "perf35",
        "--tensor-parallel-size",
        str(args.tp),
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--mamba-cache-dtype",
        "bfloat16",
        "--mamba-ssm-cache-dtype",
        "bfloat16",
        "--max-model-len",
        "17408" if wide else "9216",
        "--max-num-batched-tokens",
        "16384",
        "--max-num-seqs",
        "64" if wide else "32",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-prefix-caching",
        "--no-async-scheduling",
        "--enable-prompt-tokens-details",
        "--no-enable-log-requests",
        "--generation-config",
        "vllm",
        "--speculative-config",
        json.dumps({"method": "mtp", "num_speculative_tokens": 3}),
    ]
    if args.mode != "native":
        cmd.extend(["--block-size", "896"])
    if args.mode in ("scheduled", "full"):
        cmd.extend(["--scheduler-cls", "prompt_window.PromptWindow" if window else SCHEDULER])
    if kernels:
        cmd.extend(["--additional-config", json.dumps({"tp_kernel_overrides": kernels})])
    if bundled(args) and not getattr(args, "stock_graph", False):
        grid = dict(
            prefill_cudagraph_capture_token_sizes=[8, 16, 32, 64, 96, 128, 192, 248, 256, 512, 768, 896],
            decode_cudagraph_capture_request_sizes=list(range(1, 13)) + list(range(14, 65, 2)),
        )
        cmd.extend(["--compilation-config", json.dumps(grid)])
    if decode or wide_kernel or pack:
        if args.mode != "full":
            raise ValueError("QSA worker options require full mode")
        if pack:
            worker = "PackWideWorker" if wide_kernel else "PackDecodeWorker" if decode else "PackWorker"
        else:
            worker = "WideQsaWorker" if wide_kernel else "QsaWorker"
        cmd.extend(["--worker-cls", "hybrid_tp2.HybridWorker" if args.tp == 2 else "qsa_serve." + worker])
    if b4(args):
        from b4_contract import DECODE, PREFILL, PREFILL_V3

        v3 = getattr(args, "b4_v3", False)

        cmd[cmd.index("--no-async-scheduling")] = "--async-scheduling"
        cmd[cmd.index("--scheduler-cls") + 1] = "b4_window.B4V3Window" if v3 else "b4_window.B4Window"
        cmd[cmd.index("--worker-cls") + 1] = (
            "b4_runtime.B4VerifyWorker" if getattr(args, "verify_step", False) else "b4_runtime.B4Worker"
        )
        if v3:
            pending = getattr(args, "pending", None) or 1
            probe = getattr(args, "engine_probe", False)
            scheduler = "B4V3" + ("Two" if pending == 2 else "") + ("Probe" if probe else "") + "Window"
            cmd[cmd.index("--scheduler-cls") + 1] = "b4_window." + scheduler
            cmd.extend(["--prefix-cache-retention-interval", "1792"])
            name = "b4_runtime.B4V3"
            if getattr(args, "no_b4_moe", False):
                name += "Native"
            cmd[cmd.index("--worker-cls") + 1] = name + (
                "VerifyWorker" if getattr(args, "verify_step", False) else "Worker"
            )
        cmd[cmd.index("--compilation-config") + 1] = json.dumps(
            {
                "prefill_cudagraph_capture_token_sizes": PREFILL_V3 if v3 else PREFILL,
                "decode_cudagraph_capture_request_sizes": DECODE,
            }
        )
    folder = getattr(args, "profile_dir", None)
    if folder is not None:
        cmd.extend(
            [
                "--worker-extension-cls",
                "serve_worker.ServiceProfile",
                "--profiler-config",
                json.dumps(
                    dict(
                        profiler="torch",
                        torch_profiler_dir=str(folder),
                        ignore_frontend=True,
                        torch_profiler_with_stack=False,
                        torch_profiler_record_shapes=True,
                    )
                ),
            ]
        )
    return cmd


def check_install(tp, b4_v3=False):
    import torch
    import torch_npu
    import vllm

    from vllm_ascend import _build_info
    from vllm_ascend.device.device_config import check_ascend_device_type

    a3 = tp == 2 and not b4_v3
    platform = "A3" if a3 else "A2"
    site = (Path(__file__).resolve().parents[2] / ("build/q4a3/site" if a3 else "build/q4a2/site")).resolve()
    if not Path(_build_info.__file__).resolve().is_relative_to(site) or _build_info.__device_type__ != platform:
        raise RuntimeError(f"Wrong {platform} installation: {_build_info.__file__}")
    if tp in (2, 8) or b4_v3:
        from refresh import verify

        verify(site)
    visible = torch.npu.device_count()
    if visible != tp:
        raise RuntimeError(
            f"TP{tp} needs {tp} dedicated visible NPUs, found {visible}. Check ASCEND_RT_VISIBLE_DEVICES."
        )
    for index in range(tp):
        name = torch.npu.get_device_name(index)
        if not name.lower().startswith(("ascend910_93", "ascend910c") if a3 else "ascend910b4"):
            raise RuntimeError(f"Unexpected TP{tp} hardware, got {name}")
        print(index, name, flush=True)
    check_ascend_device_type()
    print("vLLM", vllm.__version__, "torch_npu", torch_npu.__version__, _build_info.__file__, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "native", "pc", "scheduled", "full"])
    parser.add_argument("--tp", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--port", type=int, default=18791)
    parser.add_argument("--kernel", choices=KERNELS, action="append", default=[])
    parser.add_argument("--wide", action="store_true", help="Use the 17408 context, 64-sequence profile in any mode")
    parser.add_argument("--prompt-window", action="store_true", help="Group cold long prompts into admission windows")
    parser.add_argument("--legacy-full", action="store_true", help="Use the former full launch settings")
    parser.add_argument("--stock-graph", action="store_true", help="Keep vLLM graph capture defaults in full")
    pack_group = parser.add_mutually_exclusive_group()
    pack_group.add_argument("--no-qsa-pack", action="store_true", help="Keep the Triton LI-v2 pack in full")
    pack_group.add_argument("--qsa-pack", action="store_true", help="Try AscendC LI-v2 group packing and KV store")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--qsa-wide", action="store_true", help="Enable QSA for variable-width batches up to 16K rows")
    group.add_argument("--qsa-decode", action="store_true", help="Enable the optional AscendC decode metadata worker")
    parser.add_argument("--benchmark", action="store_true", help="Enable cache reset only for the isolated test server")
    parser.add_argument(
        "--no-b4-moe", action="store_true", help="Disable the small target decode TP expert path in B4 V3"
    )
    parser.add_argument("--pending", type=int, choices=(1, 2), help="B4 V3 outstanding batch cap (default 1)")
    parser.add_argument("--engine-probe", action="store_true", help="Time EngineCore during the events wave only")
    parser.add_argument("--b4-v3", action="store_true", help="A2 B4 TP2/4/8 async MTP3 with extended graphs")
    parser.add_argument("--b4-v2", action="store_true", help="Enable B4 TP4/8 async scheduling and fused MTP3 steps")
    parser.add_argument(
        "--verify-step", action="store_true", help="Compare each accelerated B4 step to MRV2 before use"
    )
    parser.add_argument("--profile-dir", type=Path, help="Enable local B4 serving trace collection via worker RPC")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        validate_b4(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.tp == 2 and not args.b4_v3:
        os.environ["Q4_A3_LAYOUT"] = "1"
    else:
        os.environ.pop("Q4_A3_LAYOUT", None)
    wide, window, decode, metadata, pack = options(args)
    if args.tp == 2 and not args.b4_v3 and (not bundled(args) or not metadata or not pack):
        parser.error("TP2 requires the integrated A3 full worker")
    if (args.legacy_full or args.stock_graph or args.no_qsa_pack) and args.mode != "full":
        parser.error("Full override requested for a different mode")
    if args.prompt_window and (not wide or args.mode not in ("scheduled", "full")):
        parser.error("--prompt-window requires --wide with scheduled or full mode")
    if (args.qsa_decode or args.qsa_wide or args.qsa_pack) and args.mode != "full":
        parser.error("QSA worker options require full mode")
    if args.mode == "check":
        check_install(args.tp, args.b4_v3)
        from probe import check

        if b4(args):
            from b4_contract import library

            library()
            check(args.kernel, args.tp, b4_v2=True)
            if args.b4_v3 and not args.no_b4_moe:
                from probe import check_experts

                check_experts(args.tp)
        else:
            check(args.kernel, args.tp)
        return
    if args.model is None:
        parser.error("--model is required")
    cmd = command(args)
    print(json.dumps(cmd), flush=True)
    if args.dry_run:
        return
    if not args.model.is_absolute() or not (args.model / "config.json").is_file():
        parser.error("Provide an absolute local model path with config.json")
    check_install(args.tp, args.b4_v3)
    if b4(args):
        from b4_contract import library

        library()
    if bundled(args):
        from refresh import verify

        site = Path(__file__).resolve().parents[2] / (
            "build/q4a3/site" if args.tp == 2 and not args.b4_v3 else "build/q4a2/site"
        )
        verify(site)
        ext = site / "vllm_ascend/models/qwen4_exp/_textgr"
        if not all((ext / name).is_file() for name in ("bridge.so", "Dnkv.so", "Pgv.so", "M64.so")):
            parser.error("Full requires the M64 TextGR extension. Run build.sh full or a3-full")
    if decode or metadata:
        from qsa_fast import LIBRARY

        if not LIBRARY.is_file():
            parser.error("Run bash tools/qwen4_a2/qsa_decode/build.sh first")
    if pack:
        from qsa_pack_impl import LIBRARY as PACK_LIBRARY

        if not PACK_LIBRARY.is_file():
            parser.error("Run bash tools/qwen4_a2/qsa_pack/build.sh first")
    if decode or metadata or window or pack:
        tool_dir = str(Path(__file__).resolve().parent)
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (tool_dir, os.environ.get("PYTHONPATH"))))
    if args.benchmark:
        os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    else:
        os.environ.pop("VLLM_SERVER_DEV_MODE", None)
    os.environ["VLLM_CACHE_ROOT"] = tempfile.mkdtemp(prefix=f"q4-tp{args.tp}-{args.mode}-")
    print("Cache directory", os.environ["VLLM_CACHE_ROOT"], flush=True)
    if args.profile_dir is not None:
        args.profile_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if args.profile_dir.is_symlink() or args.profile_dir.stat().st_mode & 0o077:
            parser.error("Use a dedicated private --profile-dir (mode 700)")
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
