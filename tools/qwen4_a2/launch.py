# SPDX-License-Identifier: Apache-2.0
"""Local-only TP4 or TP8 experiment on dedicated 910B4 devices."""

import argparse
import json
import os
import tempfile
from pathlib import Path

KERNELS = ("hc_vector", "gmm_nz", "textgr", "qsa")
SCHEDULER = "vllm_ascend.models.qwen4_exp.rewrite_scheduler.RewriteScheduler"


def command(args):
    wide = getattr(args, "wide", False)
    window = getattr(args, "prompt_window", False)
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
    wide_kernel = getattr(args, "qsa_wide", False)
    decode = getattr(args, "qsa_decode", False)
    pack = getattr(args, "qsa_pack", False)
    if decode or wide_kernel or pack:
        if args.mode != "full":
            raise ValueError("QSA worker options require full mode")
        if pack:
            worker = "PackWideWorker" if wide_kernel else "PackDecodeWorker" if decode else "PackWorker"
        else:
            worker = "WideQsaWorker" if wide_kernel else "QsaWorker"
        cmd.extend(["--worker-cls", "qsa_serve." + worker])
    return cmd


def check_install(tp):
    import torch
    import torch_npu
    import vllm

    from vllm_ascend import _build_info
    from vllm_ascend.device.device_config import check_ascend_device_type

    site = (Path(__file__).resolve().parents[2] / "build/q4a2/site").resolve()
    if not Path(_build_info.__file__).resolve().is_relative_to(site) or _build_info.__device_type__ != "A2":
        raise RuntimeError(f"Wrong A2 installation: {_build_info.__file__}")
    if tp == 8:
        from refresh import verify

        verify(site)
    visible = torch.npu.device_count()
    if visible != tp:
        raise RuntimeError(
            f"TP{tp} needs {tp} dedicated visible NPUs, found {visible}. Check ASCEND_RT_VISIBLE_DEVICES."
        )
    for index in range(tp):
        name = torch.npu.get_device_name(index)
        if not name.lower().startswith("ascend910b4"):
            raise RuntimeError(f"Expected 910B4, got {name}")
        print(index, name, flush=True)
    check_ascend_device_type()
    print("vLLM", vllm.__version__, "torch_npu", torch_npu.__version__, _build_info.__file__, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["check", "native", "pc", "scheduled", "full"])
    parser.add_argument("--tp", type=int, choices=(4, 8), default=4)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--port", type=int, default=18791)
    parser.add_argument("--kernel", choices=KERNELS, action="append", default=[])
    parser.add_argument("--wide", action="store_true", help="Use the 17408 context, 64-sequence profile in any mode")
    parser.add_argument("--prompt-window", action="store_true", help="Group cold long prompts into admission windows")
    parser.add_argument("--qsa-pack", action="store_true", help="Try AscendC LI-v2 group packing and KV store")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--qsa-wide", action="store_true", help="Enable QSA for variable-width batches up to 16K rows")
    group.add_argument("--qsa-decode", action="store_true", help="Enable the optional AscendC decode metadata worker")
    parser.add_argument("--benchmark", action="store_true", help="Enable cache reset only for the isolated test server")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.prompt_window and (not args.wide or args.mode not in ("scheduled", "full")):
        parser.error("--prompt-window requires --wide with scheduled or full mode")
    if (args.qsa_decode or args.qsa_wide or args.qsa_pack) and args.mode != "full":
        parser.error("QSA worker options require full mode")
    if args.mode == "check":
        check_install(args.tp)
        from probe import check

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
    check_install(args.tp)
    if args.qsa_decode or args.qsa_wide:
        from qsa_fast import LIBRARY

        if not LIBRARY.is_file():
            parser.error("Run bash tools/qwen4_a2/qsa_decode/build.sh first")
    if args.qsa_pack:
        from qsa_pack_impl import LIBRARY as PACK_LIBRARY

        if not PACK_LIBRARY.is_file():
            parser.error("Run bash tools/qwen4_a2/qsa_pack/build.sh first")
    if args.qsa_decode or args.qsa_wide or args.prompt_window or args.qsa_pack:
        tool_dir = str(Path(__file__).resolve().parent)
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (tool_dir, os.environ.get("PYTHONPATH"))))
    if args.benchmark:
        os.environ["VLLM_SERVER_DEV_MODE"] = "1"
    else:
        os.environ.pop("VLLM_SERVER_DEV_MODE", None)
    os.environ["VLLM_CACHE_ROOT"] = tempfile.mkdtemp(prefix=f"q4-tp{args.tp}-{args.mode}-")
    print("Cache directory", os.environ["VLLM_CACHE_ROOT"], flush=True)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
