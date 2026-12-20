"""Optional local accelerator. Compile only in preflight, never in a control loop."""
from __future__ import annotations

import ctypes as c
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np

SOURCE = Path(__file__).with_suffix(".cpp")
_TAG = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
LIB = (SOURCE.parents[2] / "sim2real/logs/native" /
       ("depth-" + platform.machine() + "-" + _TAG + (".dll" if os.name == "nt" else ".so")))


@lru_cache(maxsize=1)
def library():
    if not LIB.is_file():
        return None
    lib = c.CDLL(str(LIB))
    lib.label_runs.argtypes = (c.c_void_p, c.c_int, c.c_double, c.c_void_p)
    lib.project_band.argtypes = (c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_void_p, c.c_void_p)
    return lib


def build():
    if not LIB.is_file():
        LIB.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=LIB.parent) as temp:
            target = Path(temp) / LIB.name
            if os.name == "nt":
                cmd = ["cl", "/nologo", "/O2", "/LD", "/fp:strict", "/EHsc", str(SOURCE), "/Fe:" + str(target)]
            else:
                cmd = ["g++", "-O3", "-ffp-contract=off", "-std=c++14", "-fPIC", "-shared",
                       str(SOURCE), "-o", str(target)]
            subprocess.run(cmd, cwd=temp, check=True)
            os.replace(target, LIB)
        library.cache_clear()
    if library() is None:
        raise RuntimeError("Depth accelerator unavailable")
    print("Depth accelerator:", LIB)


def label(points, radius):
    lib = library()
    if lib is None or not 1 <= len(points) <= 2800:
        return None
    cloud = np.require(points, dtype=np.float64, requirements=["C", "A"])
    if cloud.shape != (len(points), 3):
        raise ValueError("Expected N x 3 cloud")
    labels = np.empty(len(cloud), np.int32)
    if lib.label_runs(cloud.ctypes.data, len(cloud), radius, labels.ctypes.data) < 0:
        raise RuntimeError("Native clustering failed")
    return labels


def project(sub, params):
    lib = library()
    if (lib is None or sub.dtype != np.float32 or not sub.flags.aligned
            or not sub.size or max(sub.shape) > 4096
            or any(s <= 0 or s % 4 or s > 524288 for s in sub.strides)):
        return None
    rows, cols = sub.shape
    args = np.require(params, dtype=np.float64, requirements=["C", "A"]).reshape(12)
    out = np.empty((rows * cols, 3), dtype=np.float64)
    n = lib.project_band(sub.ctypes.data, rows, cols, sub.strides[0] // 4,
                         sub.strides[1] // 4, args.ctypes.data, out.ctypes.data)
    return out[:n]


if __name__ == "__main__":
    build()
