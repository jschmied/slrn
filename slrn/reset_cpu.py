"""One-core reset screens. The caller supplies the outer MemoryMax and runtime limits."""

import os
import time

START = time.monotonic()
for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import resource
import signal
import sys
from pathlib import Path

import numpy as np
import scipy
import torch

from . import frozen_study as fs

SMOKE = 891823


def elapsed():
    return time.monotonic() - START


def alarm(*_):
    raise TimeoutError("wall reserve reached")


def run(out, report, seconds, modules, work):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    report.update(
        limit_s=seconds,
        scipy=scipy.__version__,
        python=sys.version.split()[0],
        pins={Path(p).name: fs.sha(p) for p in [__file__, *modules]},
        outcome="INCOMPLETE",
    )

    def save():
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if sys.platform == "darwin" else 1024
        )
        report.update(wall_s=elapsed(), cpu_s=time.process_time(), peak_bytes=peak)
        if peak >= 4 * 1024**3:
            raise MemoryError("RSS limit")
        fs.save(out, report)

    save()
    signal.signal(signal.SIGALRM, alarm)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, seconds - 10 - elapsed()))
    try:
        complete = work(report, save)
        save()
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
        if not isinstance(exc, (MemoryError, TimeoutError)):
            report["outcome"] = "INVALID"
            raise
        complete = False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        report.update(wall_s=elapsed(), cpu_s=time.process_time())
        fs.save(out, report)
    if complete:
        report.update(complete=True, outcome="SMOKE" if report["mode"] == "smoke" else "DIAGNOSTIC")
        save()
    return 0 if complete else 2


def start(source, study, seed, modules, seconds, work):
    args = fs.args()
    report = fs.start(**args, study=study, source=source, smoke_seed=SMOKE, formal_seed=seed)
    return run(args["out"], report, seconds, modules, work)


def summary(err, tolerance=0.005):
    err = np.asarray(err).reshape(-1)
    valid = np.isfinite(err)
    hits = int((valid & (err <= tolerance)).sum())
    x = np.sort(np.where(valid, err, np.inf))

    def quantile(p):
        z = x[int(np.ceil(p * len(x))) - 1]
        return float(z) if np.isfinite(z) else None

    return {
        "n": len(x),
        "covered": int(valid.sum()),
        "within": hits,
        "median": quantile(0.5),
        "p95": quantile(0.95),
        "worst": quantile(1),
        "passed": hits >= int(np.ceil(0.95 * len(x))),
    }


def unit(x):
    return max(1e-8, float(np.linalg.norm(x - x.mean(0)) / np.sqrt(len(x))))


def affine(x):
    return np.column_stack((x, np.ones(len(x))))


def quadratic(x):
    i, j = np.triu_indices(x.shape[1])
    return np.column_stack((affine(x), x[:, i] * x[:, j]))


def linear(x, y, features=affine):
    c = np.linalg.lstsq(features(x), y, rcond=1e-11)[0]
    return lambda v: features(v) @ c


def rbf(x, y, ridge=1e-6):
    from scipy.linalg import cho_factor, cho_solve
    from scipy.spatial.distance import cdist, pdist

    ds = pdist(x)
    width = float(np.median(ds[ds > 0])) if np.any(ds > 0) else 1.0

    def k(v):
        return np.exp(-cdist(v, x, "sqeuclidean") / (2 * width**2))

    gram = k(x)
    gram.flat[:: len(x) + 1] += ridge * len(x)
    c = cho_solve(cho_factor(gram), y)
    return lambda v: k(v) @ c


def error(pred, target, scale):
    return np.linalg.norm(pred - target, axis=-1) / scale
