"""ORL-3 compiled runtimes. The C interfaces receive validated, fixed-width buffers."""

import ctypes as ct
import os
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .frozen_study import check, sha
from .orl3_data import U, decode, validate
from .orl3_native import Native

SOURCE = Path(__file__).parent
CPU_FLAGS = ["-O3", "-std=c++17", "-mcpu=native", "-fPIC", "-shared", "-pthread"]
if sys.platform == "linux":
    CPU_FLAGS.append("-fopenmp")
GPU_FLAGS = ["-O3", "-std=c++17", "-arch=sm_121", "--shared", "-Xcompiler=-fPIC"]
NATIVE = tuple(f"native-{d}-{size}" for d, size in product(("cpu", "cuda"), (1024, 64)))
DIRECT = ("direct-cpu-1-1-1", "direct-cuda-1-0-128")
CPU = tuple(f"external-cpu-{k}-{m}-{w}" for m, k, w in product((1, 4, 16), (1, 2, 4), (1, 4)))
GPU = tuple(
    f"external-cuda-{k}-{shared}-{n}" for n, shared, k in product((64, 128, 256), (1, 0), (1, 2, 4))
)
GRID = NATIVE + DIRECT + CPU + GPU


def build(folder, gpu=True, compiler="g++"):
    result = {}
    for name, cc, flags, file in (
        ("cpu", compiler, CPU_FLAGS, "orl3.cpp"),
        ("cuda", os.environ.get("NVCC", "/usr/local/cuda/bin/nvcc"), GPU_FLAGS, "orl3.cu"),
    ):
        if name == "cuda" and not gpu:
            continue
        output = folder / (name + ".so")
        cmd = [cc, *flags, str(SOURCE / file), "-o", str(output)]
        t = time.perf_counter()
        subprocess.run(cmd, check=True)
        result[name] = {
            "compiler": cc,
            "flags": flags,
            "seconds": time.perf_counter() - t,
            "sha": sha(output),
            "bytes": output.stat().st_size,
            "version": subprocess.check_output([cc, "--version"], text=True),
        }
    return result


class Libraries:
    def __init__(self, folder, gpu=True):
        P, I = ct.c_void_p, ct.c_int
        cpu = ct.CDLL(str((folder / "cpu.so").resolve()))
        self.fill = cpu.build_chunks
        self.fill.argtypes = [P, I]
        self.fill.restype = None
        self.cpu = cpu.run_cpu
        self.cpu.argtypes = [P] * 4 + [I] * 4
        self.cpu.restype = I
        if gpu:
            self.cuda = ct.CDLL(str((folder / "cuda.so").resolve())).run_gpu
            self.cuda.argtypes = [P] * 4 + [I] * 4 + [P]
            self.cuda.restype = I


class Compiled:
    def __init__(self, t, libs, device, k, variant, size):
        self.libs = libs
        self.device = device
        self.k, self.variant, self.size = k, variant, size
        self.bytes = {1: 32, 2: 96, 4: 672}[k]  # final NEON stripe includes padding
        self.tab = np.zeros(self.bytes, U)
        self.tab[:24] = t.ravel()
        if k > 1:
            libs.fill(self.tab.ctypes.data, k)
        if device == "cuda":
            self.gpu = torch.from_numpy(self.tab).cuda()
            self.bytes *= 2

    def snapshot(self):
        return self.tab.tobytes() + (
            self.gpu.cpu().numpy().tobytes() if self.device == "cuda" else b""
        )

    def corrupt(self):
        self.tab[0] = (int(self.tab[0]) + 1) % 8
        if self.device == "cuda":
            self.gpu[0] = int(self.tab[0])

    def run(self, a, audit=False):
        validate(a)
        n = len(a)
        if self.device == "cpu":
            out = np.empty((n, 3), U)
            path = np.full((n, 63), 255, U) if audit else None
            rc = self.libs.cpu(
                self.tab.ctypes.data,
                a.ctypes.data,
                out.ctypes.data,
                path.ctypes.data if audit else None,
                n,
                self.k,
                self.variant,
                self.size,
            )
            check(rc == 0, "CPU worker count")
            return out, path
        inp = torch.as_tensor(a.copy() if not a.flags.writeable else a, device="cuda")
        out, path = self.resident(inp, audit)
        return out.cpu().numpy(), path.cpu().numpy() if audit else None

    def resident(self, inp, audit=False):
        n = len(inp)
        out = torch.empty((n, 3), device="cuda", dtype=torch.uint8)
        path = torch.full((n, 63), 255, device="cuda", dtype=torch.uint8) if audit else None
        rc = self.libs.cuda(
            self.gpu.data_ptr(),
            inp.data_ptr(),
            out.data_ptr(),
            path.data_ptr() if audit else None,
            n,
            self.k,
            self.variant,
            self.size,
            torch.cuda.current_stream().cuda_stream,
        )
        check(rc == 0, f"CUDA launch {rc}")
        return out, path


def install(setting, libs, core, record, key, manifest):
    check(setting in GRID, "unknown setting")
    t = decode(record, key, manifest)
    family, dev, *params = setting.split("-")
    if family == "native":
        return Native(t, core, dev, int(params[0]))
    return Compiled(t, libs, dev, *map(int, params))
