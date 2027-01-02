"""Matched restart screen with nested three-start scoring and paired parent intervals."""

# isort: off
from . import reset_cpu as cpu
from . import ig_factor as f
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
import time
import numpy as np
from scipy.optimize import minimize

SEED = 891907
SIZES = ("32", "64", "128")
FACTORS = f.fit.FACTORS
CONTROLS = ("family", "inverse")
PROBES = ("inside", "outside", "refit", "edit", "untouched")
CURVES = ("prefix", "independent_prefix", "edit_prefix")
GATES = PROBES + CURVES
PINS = [m.__file__ for m in (f, f.fit, f.fit.classical, f.fit.poly, f.scale, f.t, f.t.j)]
check = cpu.fs.check


@contextmanager
def solver(fn):
    # Single-threaded. Preserve the hashed I-069 modules and their optimizer defaults.
    with patch.object(f.fit, "minimize", fn), patch.object(f.fit.classical, "minimize", fn):
        yield


def nested(data, n, arm):
    originals = []
    attempts = []

    def expand(fun, x0, **kw):
        check(kw["options"]["maxiter"] == 80, "iteration limit")
        choices = []
        for j in range(3):
            z = x0.copy()
            if j:
                phase = np.arange(len(z)) + 1 + len(attempts)
                z += 0.35 * np.sin(phase * (j + 1))
                z = np.clip(z, *np.asarray(kw["bounds"]).T)
            start = time.process_time()
            result = minimize(fun, z, **kw)
            elapsed = time.process_time() - start
            check(np.isfinite(result.fun) and np.isfinite(result.x).all(), "invalid optimum")
            choices.append(result)
            attempts.append(
                [
                    float(result.fun),
                    int(result.nfev),
                    int(result.nit),
                    int(result.status),
                    bool(result.success),
                    elapsed,
                ]
            )
        originals.append((x0.copy(), choices[0]))
        return min(choices, key=lambda a: a.fun)

    with solver(expand):
        nine = f.evaluate(data, n, arm)
    check(len(attempts) == 9, "start count")
    source = iter(originals)

    def reuse(fun, x0, **kw):
        initial, cached = next(source)
        check(np.array_equal(initial, x0), "initial point drift")
        return cached

    with solver(reuse):
        three = f.evaluate(data, n, arm)
    check(next(source, None) is None, "unused cached starts")
    for row, indices in ((three, [0, 3, 6]), (nine, range(9))):
        best = min(indices, key=lambda i: attempts[i][0])
        check(min(row["optimizer"]["losses"]) == attempts[best][0], "selection drift")
        row["optimizer"] = {"selected": best}
    nine["optimizer"]["attempts"] = attempts
    # The cached call measures reconstruction only. Store both charges distinctly.
    three["rebuild_s"] = three.pop("fit_s")
    three["solver_s"] = sum(a[-1] for a in attempts[::3])
    return nine, three


def evaluate(data, control=None):
    records = {}
    for size in SIZES:
        n = int(size)
        bank = {a: f.evaluate(data, n, a) for a in f.fit.DIRECT}
        for a in FACTORS:
            bank[a], bank[a + "-3"] = nested(data, n, a)
        with patch.object(f, "control", control) if control else nullcontext():
            for a in CONTROLS:
                bank[a] = f.evaluate(data, n, a)
        for row in bank.values():
            for k in ("train", *PROBES):
                metric = row[k]
                check(metric["n"] > 0 and metric["covered"] == metric["n"], "incomplete probe")
                row[k] = [metric["within"], metric["n"]]
            for curve in CURVES:
                hits = row[curve]
                check(
                    len(hits) == len(f.CAPS)
                    and hits == sorted(hits, reverse=True)
                    and 32 >= hits[0] >= hits[-1] >= 0,
                    "prefix",
                )
        records[size] = bank
    return records


def counts(row):
    return [row[k] for k in PROBES] + [[row[k][-1], 32] for k in CURVES]


def summarize(parents, views, seed):
    # A single parent multiplicity matrix is shared across every contrast.
    rng = np.random.default_rng([seed, 9071])
    n = len(parents)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=10000).astype(float)
    means = {}
    samples = {}
    results = {}
    for view in views:
        for size in SIZES:
            for a in parents[0][view][size]:
                key = f"{view}/{size}/{a}"
                raw = np.asarray([counts(p[view][size][a]) for p in parents])
                h, d = raw[:, :, 0], raw[:, :, 1]
                check(np.all((d > 0) & (h >= 0) & (h <= d)), "invalid counts")
                hits, den = h.sum(0), d.sum(0)
                passed = 20 * hits >= 19 * den
                if a == "inverse":
                    check(np.array_equal(hits, den), "inverse ceiling failed")
                results[key] = {
                    "hits": hits.tolist(),
                    "n": den.tolist(),
                    "failed_parents": ((20 * h < 19 * d).any(axis=1)).nonzero()[0].tolist(),
                    "worst_rate": (h / d).min(0).tolist(),
                    "passed": bool(passed.all()),
                    "eligible": a not in CONTROLS and not a.endswith("-3"),
                }
                means[key] = hits / den
                samples[key] = (weights @ h) / (weights @ d)
    comparisons = {}

    def contrast(x, y):
        low, high = np.quantile(samples[x] - samples[y], [0.025, 0.975], axis=0)
        comparisons[x + " vs " + y] = np.column_stack((means[x] - means[y], low, high)).tolist()

    for view in views:
        for size in SIZES:
            for a in FACTORS:
                key = f"{view}/{size}/{a}"
                contrast(key, key + "-3")
                for ref in dict.fromkeys((size, "128")):
                    for alt in ("degree10", "cheb10"):
                        contrast(key, f"{view}/{ref}/{alt}")
    if len(views) == 2:
        for size in SIZES:
            for a in parents[0][views[0]][size]:
                contrast(f"{views[1]}/{size}/{a}", f"{views[0]}/{size}/{a}")
    return {
        "gates": GATES,
        "scores": results,
        "paired": comparisons,
        "primary": {view: results[f"{view}/32/cubic"]["passed"] for view in views},
    }


def original(seed, i):
    return {"original": evaluate(f.fixture(seed, i))}


def screen(report, save, make, views):
    report.update(parents=[], caps=f.CAPS, views=views, analysis_stream=[report["seed"], 9071])
    for i in range(1 if report["mode"] == "smoke" else 64):
        report["parents"].append(make(report["seed"], i))
        if i % 4 == 3:
            save()
    report["analysis"] = summarize(report["parents"], views, report["seed"])
    return True


def work(report, save):
    return screen(report, save, original, ("original",))


if __name__ == "__main__":
    raise SystemExit(cpu.start(__file__, "ig-restarts", SEED, PINS, 600, work))
