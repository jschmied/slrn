"""M9 parity and synchronized, isolated component timings. No end-to-end claims."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from slrn.c3 import table
from slrn.iterations_run import ROOT, configure
from slrn.m3_bench import make_householder_inputs, make_so4_vec_inputs, so4_vec_chunked, so4_vec_seq
from slrn.m9 import Ring, chunked, kernels, quaternion_exp, serial, window_reference
from slrn.track_b_run import sha, sync, write

FILES = (
    "slrn/m3_bench.py",
    "slrn/m9.py",
    "slrn/m9_run.py",
    "slrn/c3.py",
    "slrn/iterations_run.py",
    "slrn/track_b_run.py",
)


def protocol(mode, device):
    if mode not in ("smoke", "screen") or device not in ("cpu", "cuda"):
        raise ValueError("config")
    full = mode == "screen"
    if full and device != "cuda":
        raise ValueError("screen on isolated GB10")
    return {
        "mode": mode,
        "device": device,
        "seed": 891202,
        "batch": 1,
        "heads": 2,
        "lengths": [256, 4096] if full else [32],
        "dims": [32, 64] if full else [8],
        "chunks": [32, 64] if full else [8],
        "widths": [32, 128] if full else [4, 8],
        "warm": 3 if full else 1,
        "repeats": 9 if full else 2,
        "decode_repeats": 101 if full else 3,
        "sources": {s: sha(ROOT / s) for s in FILES},
    }


def measure(fn, p, tokens, decode=False, setup=None):
    for _ in range(p["warm"]):
        fn() if setup is None else fn(setup())
    device = p["device"]
    sync(device)
    if device == "cuda":
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(p["decode_repeats" if decode else "repeats"]):
        if setup is not None:
            graph = setup()
            sync(device)
        start = perf_counter()
        result = fn() if setup is None else fn(graph)
        sync(device)
        times.append((perf_counter() - start) * 1000)
        del result
        if setup is not None:
            del graph
    peak = torch.cuda.max_memory_allocated() - base if device == "cuda" else None
    return {
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "tokens_s": float(1000 * tokens / np.median(times)),
        "peak_extra_bytes": peak,
        "samples_ms": times,
    }


def tensors(y):
    return y if isinstance(y, tuple) else (y,)


def probe(fn, inputs):
    z = tuple(v.detach().requires_grad_() for v in inputs)
    y = tensors(fn(*z))
    gen = torch.Generator().manual_seed(891204)
    cot = [
        torch.randn(a.shape, generator=gen, dtype=torch.float64).to(a) / a.numel() ** 0.5 for a in y
    ]
    g = torch.autograd.grad(y, z, cot)
    return tuple(a.detach() for a in (*y, *g))


def benchmark(fn, inputs, p, n):
    plain = tuple(v.detach() for v in inputs)
    forward = measure(lambda: fn(*plain), p, n)
    z = tuple(v.requires_grad_() for v in plain)
    sample = tensors(fn(*z))
    cot = tuple(torch.full_like(a, a.numel() ** -0.5) for a in sample)
    del sample

    def backward():
        return torch.autograd.grad(tensors(fn(*z)), z, cot)

    return {
        "forward": forward,
        "forward_backward": measure(backward, p, n),
        "backward": measure(
            lambda graph: torch.autograd.grad(graph, z, cot), p, n, setup=lambda: tensors(fn(*z))
        ),
    }


def compare(a, b, names):
    out = {}
    for k, x, y in zip(names, a, b, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError("shape/dtype")
        tol = 1e-10 if x.dtype == torch.float64 else 1e-3
        if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError("nonfinite")
        out[k] = {
            "max_abs": float((x - y).abs().max()),
            "ok": torch.allclose(x, y, atol=tol, rtol=tol),
        }
    return out


def draw(p, n, d, f):
    return make_householder_inputs(
        p["batch"], p["heads"], n, f, d, d, seed=p["seed"], device=p["device"], dtype=torch.float64
    )


def delta(p, n, d, f, c, tail=False):
    raw = draw(p, n, d, f)
    raw[2][:, :, ::11] = 0
    names = ("outputs", "boundaries", "dk", "dv", "dbeta", "dh0", "dq")
    rows = {}

    def ref(*x):
        return serial(*x, c)

    for dtype in (torch.float64, torch.float32):
        x = tuple(v.to(dtype) for v in raw)
        reference = probe(ref, x)
        timed = not tail and dtype == torch.float32
        if timed:
            rows["serial"] = benchmark(ref, x, p, n * p["batch"])
        variants = [False, True] if dtype == torch.float32 and p["device"] == "cuda" else [False]
        for compiled in variants:
            if compiled:
                torch.compiler.reset()
            ops = kernels(compiled)
            for tiled in (False, True):
                key = (
                    ("UT" if tiled else "WY")
                    + ("_inductor" if compiled else "_eager")
                    + str(dtype).split(".")[-1]
                )

                def candidate(*z, block=tiled, op=ops):
                    return chunked(*z, c, block, op)

                check = compare(probe(candidate, x), reference, names)
                k, v, b, h, q = x
                unchanged = candidate(k, v, torch.zeros_like(b), h, q)[1]
                check["noop"] = {"ok": torch.equal(unchanged, h.unsqueeze(2).expand_as(unchanged))}
                rows[key] = {"check": check}
                if timed:
                    rows[key].update(benchmark(candidate, x, p, n * p["batch"]))
    return rows


def skew(raw):
    return table(raw, "SO4")


def rotation(p, n):
    raw, idx, h = make_so4_vec_inputs(
        p["batch"], n, seed=p["seed"], device=p["device"], dtype=torch.float64
    )
    g = torch.Generator().manual_seed(p["seed"] + 5)
    per = torch.randn(p["batch"], n, 3, 6, generator=g, dtype=torch.float64).to(raw) * 0.5
    rows = {}
    c = p["chunks"][0]

    def blocked(x, y):
        return so4_vec_chunked(x, y, c)

    for dtype in (torch.float64, torch.float32):
        initial = h.to(dtype)
        timed = dtype == torch.float32
        for scope, z in [("table", raw.to(dtype)), ("token", per.to(dtype))]:
            ref = probe(skew, (z,))

            def expand(t, scope=scope):
                return t[idx] if scope == "table" else t

            truth = probe(so4_vec_seq, (expand(ref[0]), initial))
            for name, build in [("exp", skew), ("quat", quaternion_exp)]:
                key = scope + "_" + name + str(dtype).split(".")[-1]
                built = probe(build, (z,))
                row = {"check": compare(built, ref, ("operators", "dcoeff"))}
                if timed:
                    row.update(benchmark(build, (z,), p, 6 if scope == "table" else n * p["batch"]))
                ops = expand(built[0])
                for kind, apply in [("serial", so4_vec_seq), ("chunk", blocked)]:
                    result = probe(apply, (ops, initial))
                    row["check"].update(
                        compare(result, truth, [kind + "_" + s for s in ("h", "dops", "dh0")])
                    )
                    if timed:
                        row[kind] = benchmark(apply, (ops, initial), p, n * p["batch"])
                rows[key] = row
    return rows


def hybrid(p, n, d, width):
    raw = draw(p, n, d, 1)
    row = {"check": {}}
    for dtype in (torch.float64, torch.float32):
        k, v, b, h, q = (x.to(dtype) for x in raw)
        k, v, b = k.squeeze(3), v.squeeze(3), b.squeeze(3)
        seq = (k, v, b, q)
        ring = Ring(h, width)
        ref = window_reference(k, v, b, h, q, width)
        split = n // 2 + 1
        prefix = ring.prefill(*(t[:, :, :split] for t in seq))
        suffix = torch.stack([ring.step(*(t[:, :, i] for t in seq)) for i in range(split, n)], 2)
        y = torch.cat((prefix, suffix), 2)
        end = ring.h.clone()
        ring.reset(h)
        all_y = ring.prefill(*seq)
        dtype_name = str(dtype).split(".")[-1]
        row["check"].update(
            compare(
                (y, all_y, ring.h),
                (ref, ref, end),
                [s + dtype_name for s in ("split", "reset", "end")],
            )
        )
        expected = (
            h.numel() * h.element_size()
            + 2 * p["batch"] * p["heads"] * width * d * h.element_size()
        )
        if ring.resident != expected:
            raise ValueError("resident bytes")
        if dtype == torch.float32:
            row.update(
                resident_bytes=ring.resident, growing_bytes=h.numel() * 4 + 2 * k.numel() * 4
            )

            def prefill(ring=ring, h=h, seq=seq):
                ring.reset(h)
                return ring.prefill(*seq)

            row["prefill"] = measure(prefill, p, n * p["batch"])
            i = 0

            def decode(ring=ring, seq=seq):
                nonlocal i
                i = (i + 1) % n
                return ring.step(*(t[:, :, i] for t in seq))

            row["decode"] = measure(decode, p, p["batch"], True)
    return row


def cases(p):
    for n in p["lengths"]:
        yield f"rotation-{n}", rotation, (n,)
        for d in p["dims"]:
            for w in p["widths"]:
                yield f"ring-{n}-{d}-{w}", hybrid, (n, d, w)
            for f in (1, 2):
                for c in p["chunks"]:
                    yield f"delta-{n}-{d}-{f}-{c}", delta, (n, d, f, c)
                    if n == p["lengths"][0]:
                        yield f"tail-{c + 3}-{d}-{f}-{c}", delta, (c + 3, d, f, c, True)


def checks(obj):
    if isinstance(obj, dict):
        if "ok" in obj:
            yield obj["ok"]
        for v in obj.values():
            yield from checks(v)


def run(out, p):
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("external output required")
    configure(p["device"])
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", p)
    r = {
        "plan": sha(out / "plan.json"),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if p["device"] == "cuda" else None,
        "numpy": np.__version__,
        "files": {},
        "passed": True,
    }
    for name, fn, args in cases(p):
        row = fn(p, *args)
        path = out / (name + ".json")
        write(path, row)
        r["files"][path.name] = sha(path)
        ok = list(checks(row))
        if not ok:
            raise ValueError(name)
        r["passed"] &= all(ok)
        print(name, sum(ok), len(ok), flush=True)
    write(out / "report.json", r)
    print(sha(out / "report.json"))


def verify(out, expected):
    f = out / "report.json"
    if sha(f) != expected:
        raise ValueError("report")
    r = json.loads(f.read_text())
    plan = out / "plan.json"
    p = json.loads(plan.read_text())
    if sha(plan) != r["plan"] or p != protocol(p["mode"], p["device"]):
        raise ValueError("plan")
    if set(r["files"]) != {name + ".json" for name, _, _ in cases(p)}:
        raise ValueError("coverage")
    for file, h in r["files"].items():
        if sha(out / file) != h:
            raise ValueError(file)
        ok = list(checks(json.loads((out / file).read_text())))
        expected_checks = (
            64
            if file.startswith("rotation")
            else 6
            if file.startswith("ring")
            else 48
            if p["device"] == "cuda"
            else 32
        )
        if len(ok) != expected_checks or not all(ok):
            raise ValueError("parity " + file)
    if not r["passed"]:
        raise ValueError("parity")
    return p["mode"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "screen", "verify"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sha")
    a = parser.parse_args()
    if a.mode == "verify":
        print("verified", verify(a.out, a.sha))
    else:
        run(a.out, protocol(a.mode, a.device))


if __name__ == "__main__":
    main()
