# SPDX-License-Identifier: Apache-2.0
"""Collect one CANN task timeline without retaining profiler state during model loading."""

import ctypes as c
import os
from pathlib import Path

import torch


def sample(label, fn):
    torch.npu.synchronize()
    if not os.environ.get("Q4_MSPROF_DIR"):
        return fn()
    path = Path(os.environ["Q4_MSPROF_DIR"]).resolve() / label
    path.mkdir(parents=True, exist_ok=False)
    lib = c.CDLL("libascendcl.so")
    lib.aclprofCreateConfig.restype = c.c_void_p
    dev = c.c_uint32(torch.npu.current_device())

    def check(api, *args):
        rc = getattr(lib, api)(*args)
        if rc:
            raise RuntimeError(f"{api} failed with {rc}")

    raw = os.fsencode(path)
    check("aclprofInit", raw, c.c_size_t(len(raw)))
    try:
        # acl_prof.h: ACL_AICORE_NONE, ACL_API | TASK_TIME | RUNTIME_API
        cfg = c.c_void_p(lib.aclprofCreateConfig(c.byref(dev), 1, 0xFF, None, c.c_uint64(0x103)))
        if not cfg:
            raise RuntimeError("Cannot create CANN profiler config")
        try:
            check("aclprofStart", cfg)
            try:
                y = fn()
                torch.npu.synchronize()
            finally:
                check("aclprofStop", cfg)
        finally:
            check("aclprofDestroyConfig", cfg)
    finally:
        check("aclprofFinalize")
    print("PROFILE", label, path, flush=True)
    return y
