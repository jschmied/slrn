"""Priority A CPU screen, one law and seed per sealed cell."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from data.priority_a import CONDITIONS, LAWS, panels, training, triples, world
from slrn.iterations_run import ROOT, configure
from slrn.priority_a import advance, endpoint_fit, fit_continuous, fit_ids, hits, lookup, readout
from slrn.track_b_run import fingerprint, load, sha, write

FILES = (
    "data/priority_a.py",
    "slrn/priority_a.py",
    "slrn/priority_a_run.py",
    "data/dihedral.py",
    "slrn/m7.py",
    "slrn/c3.py",
    "slrn/iterations_run.py",
    "slrn/track_b_run.py",
)


def plan(law, rep, smoke):
    if law not in LAWS or rep not in (1, 2, 3):
        raise ValueError("cell")
    return {
        "law": law,
        "rep": rep,
        "smoke": smoke,
        "seed": 915000 + 100 * rep,
        "cycles": 1 if smoke else 36,
        "code": {k: sha(ROOT / k) for k in FILES},
    }


def streams(p):
    seed = p["seed"]
    w = world(p["law"], seed)
    t, c = training(w, seed + 1, p["cycles"])
    tests = {}
    seen = set()
    for name, x, y, typ in panels(w, seed + 2, p["smoke"]):
        if any(len(row) != int(name.split("-")[0]) for row in x):
            raise ValueError("length")
        seen.update((len(row), row.tobytes()) for row in x)
        # Exact identity bypass. Every word in a panel has the same active length.
        tests[name] = (x[x != 0].reshape(len(x), -1), y, typ)
    if any((len(row), row.tobytes()) in seen for x, _ in [*t, c] for row in x):
        raise ValueError("overlap")
    sig = fingerprint(
        {
            str(i) + "_" + str(j): v
            for i, b in enumerate([*t, c, *tests.values()])
            for j, v in enumerate(b)
        }
    )
    return w, t, c, tests, sig


def run_states(t, h, x):
    if t.ndim == 2:
        ids = np.full(len(x), int(h[0]))
        for col in x.T:
            ids = t[col, ids]
        return np.eye(t.shape[1])[ids]
    return advance(t, h, x)


def score(t, h, head, tests):
    result = {}
    for name, (x, y, typ) in tests.items():
        hidden = run_states(t, h, x)
        if not np.isfinite(hidden).all():
            raise ValueError("nonfinite")
        ok = hits(hidden @ head.T, y)
        both = ok[::2] & ok[1::2]
        row = {
            "n": len(y),
            "active": x.shape[1],
            "hits": int(ok.sum()),
            "strict": int(both.sum()),
            "drift": float(abs(np.linalg.norm(hidden, axis=1) - 1).max()),
        }
        for i, k in enumerate(("plain", "repeat", "inverse")):
            row[k] = [int(both[typ == i].sum()), int((typ == i).sum())]
        result[name] = row
    return result


def discovery_cost(track, kind, m, a, d, n, calls):
    # Dense MAC FLOPs and cubic units for factorizations, excluding the oracle.
    if track in ("endpoint", "exact") or kind == "lookup":
        return 0, 0
    dot = 2 * a * m * d * d
    work = dot
    cubic = a * d**3
    if kind == "gradient":
        return 160 * dot, cubic
    if kind == "ridge":
        return 2 * dot, 2 * cubic
    if kind == "polar":
        return dot, cubic
    size = n if track == "id" else m
    if track == "vector":
        work = 2 * dot + 4 * a * m * m * d
        cubic *= 2
    if kind == "CC":
        # Each objective call uses KZ and Z^T Z. Each accepted iteration
        # also recomputes these products and multiplies Z by its covariance.
        work += calls * (2 * size * size * d + 2 * size * d * d)
        work += min(calls, 80 * (a if track == "vector" else 1)) * (
            2 * size * size * d + 4 * size * d * d
        )
    else:
        cubic += size**3 * (1 if track == "id" else a)
    return work, cubic


def measure(w, train, cal, tests, seed):
    n, d = w.orbit.shape
    a = len(w.action) - 1
    arrays = {}
    rows = {}

    def add(key, t, h, discovery=0.0, cost=(0, 0), fit=False, kind="general", quality=None):
        params = 0
        training_s = 0.0
        if fit:
            start = perf_counter()
            t, params = endpoint_fit(train, h, t, n, kind, seed + 5)
            training_s = perf_counter() - start
        start = perf_counter()
        head = readout(run_states(t, h, cal[0]), cal[1], n)
        calibration_s = perf_counter() - start
        begin = perf_counter()
        metrics = score(t, h, head, tests)
        eval_s = perf_counter() - begin
        lookup_mode = t.ndim == 2
        if lookup_mode:
            state_bytes = 8
            apply = 0
        else:
            state_bytes = h.nbytes
            apply = 2 * t[0].size
        arrays[key + "_table"] = t
        arrays[key + "_start"] = h
        arrays[key + "_head"] = head
        width = head.shape[1]
        tokens = sum(x.size for x, _ in train) if fit else 0
        examples = sum(len(x) for x, _ in train) if fit else 0
        rows[key] = {
            "panels": metrics,
            "discovery_s": discovery,
            "training_s": training_s,
            "eval_s": eval_s,
            "calibration_s": calibration_s,
            "params": params,
            "state_bytes": state_bytes,
            "model_bytes": t.nbytes + h.nbytes + head.nbytes,
            "apply_flops": apply,
            "read_flops": 2 * n * width,
            "calibration_tokens": cal[0].size,
            "train_tokens": tokens,
            "train_dense_flops": (3 * tokens - examples) * apply + 6 * examples * n * width,
            "discovery_dense_est": cost[0],
            "factor_cubic_units": cost[1],
            "one_step": quality,
        }

    add("exact", w.operators, w.orbit[0])
    eye = np.tile(np.eye(d), (a + 1, 1, 1))
    start12 = np.tile([1.0, 0.0, 1.0, 0.0], 3) / np.sqrt(6)
    for k in ("SO4", "commute"):
        add("endpoint_" + k, eye, start12, fit=True, kind=k)
    # Randomly chosen components supply no parity oracle.
    raw = np.random.default_rng(seed + 3).standard_normal((a, d, d))
    random_maps = np.concatenate([np.eye(d)[None], np.linalg.qr(raw)[0]], 0)
    random_maps[1:, :, 0] *= np.random.default_rng(seed + 4).choice([-1.0, 1.0], size=(a, 1))
    add("endpoint_random", random_maps, np.ones(d) / np.sqrt(d), fit=True)
    for cond in CONDITIONS:
        (x, y), (u, v) = triples(w, seed + 6, cond)
        arrays[cond + "_u"] = u
        arrays[cond + "_v"] = v
        for track, methods in [
            ("vector", ("polar", "ridge", "gradient", "joint", "CC")),
            ("id", ("lap", "svd", "CC", "lookup")),
        ]:
            for method in methods:
                key = cond + "_" + track + "_" + method
                start = perf_counter()
                calls = 0
                if track == "vector":
                    t, calls = fit_continuous(x, y, method, seed + 7)
                    h = w.orbit[0]
                elif method == "lookup":
                    t = lookup(u, v, n)
                    h = w.symbols[:1]
                else:
                    t, z, calls = fit_ids(u, v, n, d, method, seed + 7)
                    h = z[w.symbols[0]]
                elapsed = perf_counter() - start
                price = discovery_cost(track, method, x.shape[1], a, d, n, calls)
                # The clean evaluator has labels and the orbit, fits have already ended.
                if track == "vector":
                    source = w.orbit
                elif method == "lookup":
                    source = np.eye(n)[w.symbols]
                else:
                    source = z[w.symbols]
                target = source[w.action[1:]]
                if method == "lookup":
                    pred = np.eye(n)[t[1:, w.symbols]]
                else:
                    pred = source @ t[1:].transpose(0, 2, 1)
                one = hits(pred.reshape(-1, source.shape[1]) @ source.T, w.action[1:].ravel())
                quality = {
                    "rms": float(np.mean((pred - target) ** 2) ** 0.5),
                    "accuracy": float(one.mean()),
                }
                add(key, t, h, elapsed, price, quality=quality)
                if method in ("CC", "polar", "ridge", "lap", "svd"):
                    add(key + "_tuned", t, h, elapsed, price, fit=True)
    return rows, arrays


def run(out, p):
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("use an external directory")
    out.mkdir(parents=True, exist_ok=False)
    configure("cpu")
    write(out / "plan.json", p)
    w, train, cal, tests, sig = streams(p)
    rows, arrays = measure(w, train, cal, tests, p["seed"])
    np.savez_compressed(out / "fit.npz", **arrays)
    write(
        out / "report.json",
        {
            "plan": sha(out / "plan.json"),
            "fit": sha(out / "fit.npz"),
            "data": sig,
            "rows": rows,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
        },
    )
    print(out.name, sha(out / "report.json"), flush=True)


def verify(out, expected):
    configure("cpu")
    f = out / "report.json"
    if sha(f) != expected:
        raise ValueError("hash")
    r = json.loads(f.read_text())
    p = json.loads((out / "plan.json").read_text())
    if p != plan(p["law"], p["rep"], p["smoke"]) or r["plan"] != sha(out / "plan.json"):
        raise ValueError("plan")
    if r["fit"] != sha(out / "fit.npz"):
        raise ValueError("fit")
    w, _, cal, tests, sig = streams(p)
    if sig != r["data"] or len(r["rows"]) != 49:
        raise ValueError("coverage")
    z = load(out / "fit.npz")
    for cond in CONDITIONS:
        _, (u, v) = triples(w, p["seed"] + 6, cond)
        np.testing.assert_array_equal(z[cond + "_u"], u)
        np.testing.assert_array_equal(z[cond + "_v"], v)
    for name, row in r["rows"].items():
        t, h, head = [z[name + "_" + s] for s in ("table", "start", "head")]
        np.testing.assert_allclose(
            readout(run_states(t, h, cal[0]), cal[1], len(w.labels)), head, atol=1e-10
        )
        for key, m in score(t, h, head, tests).items():
            saved = row["panels"][key].copy()
            np.testing.assert_allclose(saved.pop("drift"), m.pop("drift"), atol=1e-9)
            if saved != m:
                raise ValueError((name, key))
    return p, r


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=(*LAWS, "verify"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--rep", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sha")
    args = parser.parse_args()
    if args.action == "verify":
        verify(args.out, args.sha)
        print("verified", args.out.name)
    else:
        run(args.out, plan(args.action, args.rep, args.smoke))
