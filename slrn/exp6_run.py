"""One CPU process. Run as python -m slrn.exp6_run {dev,full,verify} GRID OUT."""

import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import sys
import tracemalloc
from pathlib import Path
from time import perf_counter_ns

THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "OPENBLAS_DEFAULT_NUM_THREADS",
)
if __name__ == "__main__":
    for key in THREADS:
        os.environ[key] = "1"

# Set thread counts before importing the numerical libraries in the CLI.
import numpy as np
import torch

from . import exp6 as e
from .exp6_analysis import REPEATS, WARM, decision
from .m8b import streaming_protected_writes


def dump(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, indent=2)
        f.write("\n")


def load(path):
    return json.loads(path.read_text())


def digest_arrays(arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(str((x.shape, x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def sources():
    base = Path(__file__).resolve().parents[1]
    names = ["data/e1.py", "data/e1_floor.py", "data/dihedral.py", "docs/exp6.md"]
    names += [f"slrn/{s}.py" for s in ("exp6", "exp6_run", "exp6_analysis", "routing", "c3", "m8b")]
    return {n: e.sha(base / n) for n in names}


def calibration():
    dev, y = e.block(e.DEV, 0)
    beta, counts = e.tune(dev, y)
    x = dev["mixed"]
    labels = torch.eye(8)[x.labels.astype(int)]
    stream, _, active, _ = streaming_protected_writes(
        torch.tensor(x.keys)[None], labels[None], "dual", r_max=e.K
    )
    static = e.build("m8b", x.keys, x.labels)[0]
    gap = float(np.max(np.abs(stream.numpy()[0] - static)))
    if not active.all() or not gap < 1e-4:
        raise ValueError(f"dev dual mismatch {gap}")
    return {"beta": beta, "dev_row_hits": counts, "stream_max_abs": gap}


def plan(mode):
    return {
        "mode": mode,
        "sources": sources(),
        "weights": {str(k): v for k, v in e.WEIGHTS.items()},
        "cpu": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "threads": {k: os.environ.get(k) for k in THREADS},
        "torch_threads": torch.get_num_threads(),
        "arms": list(e.ARMS),
        "warmups": WARM,
        "repeats": REPEATS,
        "calibration": calibration(),
    }


def layout(mode):
    if mode == "dev":
        return [(e.DEV, 891103, 0)]
    if mode != "full":
        raise ValueError("mode")
    return [(s, f, i) for s, f in zip(e.TEST, e.WEIGHTS, strict=True) for i in range(8)]


def schedule(seed, index):
    rng = np.random.default_rng([seed, index, 607])
    return [[e.ARMS[j] for j in rng.permutation(len(e.ARMS))] for _ in range(WARM + REPEATS)]


def benchmark(x, models, beta, rounds, reference):
    samples = []
    gc.collect()
    gc.disable()
    try:
        for i, order in enumerate(rounds):
            times = []
            for arm in order:
                start = perf_counter_ns()
                tr = e.traverse(x, arm, models, beta)
                elapsed = perf_counter_ns() - start
                times.append([arm, elapsed])
                if digest_arrays(tr) != reference[arm]:
                    raise ValueError(f"timed decisions drift {arm}")
                del tr
            if i >= WARM:
                samples.append(times)
    finally:
        gc.enable()
    return samples


def work(arm, reads):
    # Dense 2-FLOP MACs. QR includes forming thin Q. LU solve is leading order.
    exe, store = arm.split("-")
    k, d = e.K, e.WIDTH
    build = 0
    read = 2 * d * k
    if store == "pair":
        count = k * (k - 5)
        build = 3 * count * d + 2 * (count + k) * d
        read = 2 * d * (count + k)
    elif store == "soft":
        read += 2 * k * 8
    elif store != "hard":
        cols = k if store == "demix" else 8
        build = round(
            4 * d * k * k - 4 * k**3 / 3 + 2 * k**3 / 3 + 2 * k * k * cols + 2 * d * k * cols
        )
        read = 2 * d * cols + (2 * k * 8 if store == "demix" else 0)
    controller = reads * (96 + 24 + 24) + e.BATCH * 192 if exe == "scalar" else 0
    return {
        "reads": reads,
        "build_flops_estimate": build,
        "read_dense_flops": reads * read,
        "execution_dense_flops": controller,
        "total_estimate": build + reads * read + controller,
    }


def memory(arm, x, models, beta):
    # Profile a separate pass. Retained arrays count physical data once.
    exe, store = arm.split("-")
    bank = e.build(store, x.keys, x.labels)
    model = sum(a.nbytes for a in models[exe].values())
    inputs = sum(a.nbytes for a in x)
    extra = sum(a.nbytes for a in bank if not any(np.shares_memory(a, b) for b in x))
    store_size = sum(a.nbytes for a in bank)
    del bank
    tracemalloc.start()
    try:
        tr = e.traverse(x, arm, models, beta)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return {
        "common_inputs": inputs,
        "executor_cache": model,
        "store": store_size,
        "resident_with_inputs": inputs + model + extra,
        "output": sum(a.nbytes for a in tr),
        "traced_workspace_with_build_and_output": peak,
        "peak_with_inputs_and_cache": inputs + model + peak,
    }


def check(condition, arm, tr, truth):
    if not np.array_equal((tr.path >= 0).sum(1), tr.steps):
        raise ValueError(f"trace length {condition} {arm}")
    return e.metrics(tr, truth)


def measure(seed, index, models, beta, path):
    inputs, y = e.block(seed, index)
    arrays = {}
    reference = {}
    scores = {a: {} for a in e.ARMS}
    work_rows = {a: {} for a in e.ARMS}
    for c, x in inputs.items():
        for arm in e.ARMS:
            tr = e.traverse(x, arm, models, beta)
            scores[arm][c] = check(c, arm, tr, y)
            work_rows[arm][c] = work(arm, scores[arm][c]["reads"])
            for name, v in tr._asdict().items():
                arrays[f"{c}_{arm}_{name}"] = v
            if c == "mixed":
                reference[arm] = digest_arrays(tr)
    samples = benchmark(inputs["mixed"], models, beta, schedule(seed, index), reference)
    mem = {a: memory(a, inputs["mixed"], models, beta) for a in e.ARMS}
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    return {
        "seed": seed,
        "index": index,
        "inputs": {c: digest_arrays(x) for c, x in inputs.items()},
        "truth": digest_arrays(y),
        "scores": scores,
        "timings": samples,
        "trace_sha256": e.sha(path),
        "memory_bytes_mixed": mem,
        "work": work_rows,
    }


def verify_block(row, models, beta, path):
    seed, index = row["seed"], row["index"]
    inputs, y = e.block(seed, index)
    expected = {c: digest_arrays(x) for c, x in inputs.items()}
    if row["inputs"] != expected or row["truth"] != digest_arrays(y):
        raise ValueError("input drift")
    if row["trace_sha256"] != e.sha(path):
        raise ValueError("trace drift")
    rounds = row["timings"]
    if [[a for a, t in r] for r in rounds] != schedule(seed, index)[WARM:] or any(
        type(t) is not int or t <= 0 for r in rounds for a, t in r
    ):
        raise ValueError("timing schedule")
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != len(inputs) * len(e.ARMS) * len(e.Trace._fields):
            raise ValueError("trace coverage")
        for c, x in inputs.items():
            for arm in e.ARMS:
                tr = e.Trace(*(data[f"{c}_{arm}_{k}"] for k in e.Trace._fields))
                actual = e.traverse(x, arm, models, beta)
                for saved, new in zip(tr, actual, strict=True):
                    np.testing.assert_array_equal(saved, new, strict=True)
                score = check(c, arm, tr, y)
                if (
                    score != row["scores"][arm][c]
                    or work(arm, score["reads"]) != row["work"][arm][c]
                ):
                    raise ValueError("recount mismatch")


def seals(root):
    return {f.name: e.sha(f) for f in root.iterdir() if f.name != "manifest.json"}


def summary(rows, mode):
    if mode == "full":
        return decision(rows)
    return {
        "development_only": True,
        "mixed_mean_ns_per_request": {
            a: float(np.mean([dict(r)[a] for r in rows[0]["timings"]]) / e.BATCH) for a in e.ARMS
        },
    }


def execute(mode, grid, root):
    root.mkdir(parents=True, exist_ok=False)
    spec = plan(mode)
    for fit in {f for _, f, _ in layout(mode)}:
        e.checkpoint(grid, fit)
    dump(root / "plan.json", spec)
    rows = []
    previous = None
    for s, fit, i in layout(mode):
        if previous != fit:
            models = e.executors(grid, fit)
            previous = fit
        begin = perf_counter_ns()
        row = measure(s, i, models, spec["calibration"]["beta"], root / f"{s}-{i}.npz")
        row["block_wall_ns"] = perf_counter_ns() - begin
        dump(root / f"{s}-{i}.json", row)
        rows.append(row)
        print(f"sealed block {s}/{i}", flush=True)
    if sources() != spec["sources"]:
        raise ValueError("source changed")
    result = summary(rows, mode)
    dump(root / "report.json", result)
    dump(
        root / "manifest.json",
        {
            "files": seals(root),
            "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        },
    )


def verify(grid, root):
    manifest = load(root / "manifest.json")
    if seals(root) != manifest["files"]:
        raise ValueError("receipt digest mismatch")
    spec = load(root / "plan.json")
    mode = spec["mode"]
    if spec != plan(mode):
        raise ValueError("plan drift")
    rows = []
    previous = None
    start = perf_counter_ns()
    for s, fit, i in layout(mode):
        if previous != fit:
            models = e.executors(grid, fit)
            previous = fit
        row = load(root / f"{s}-{i}.json")
        if (row["seed"], row["index"]) != (s, i):
            raise ValueError("wrong block")
        verify_block(row, models, spec["calibration"]["beta"], root / f"{s}-{i}.npz")
        rows.append(row)
    if summary(rows, mode) != load(root / "report.json"):
        raise ValueError("decision drift")
    print("verified", mode, "manifest_sha256", e.sha(root / "manifest.json"), flush=True)
    if mode == "dev":
        seconds = (rows[0]["block_wall_ns"] + perf_counter_ns() - start) / 1e9
        print(
            f"dev block plus replay {seconds:.3f} s, projected CPU minutes {32 * seconds / 60:.3f} for 32 blocks incl. verify (excludes startup and bootstrap)"
        )
    else:
        report = load(root / "report.json")
        print(json.dumps({k: v for k, v in report.items() if k != "by_seed"}, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dev", "full", "verify"))
    parser.add_argument("grid", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode != "verify":
        execute(args.mode, args.grid, args.root)
    verify(args.grid, args.root)


if __name__ == "__main__":
    main()
