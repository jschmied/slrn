"""Disposable paired chart diagnosis. No formal seed, ledger or automated escalation."""

# isort: off
from . import ig_transfer as transfer
import argparse
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import minimize

r = transfer.r
cpu = r.cpu
f = r.f
check = r.check
VIEWS = ("original", "twisted")
ARMS = ("blind", "supervised", "family", "inverse")


def starts(size):
    check(size in (3, 6), "unsupported chart size")
    stride = 1 + 3 * size
    limits = np.tile([3.2] * (1 + 2 * size) + [1.0] * size, size)
    bounds = list(zip(-limits, limits, strict=True))
    for j in range(3):
        init = np.zeros((size, stride))
        init[:, 0] = np.arange(size) * np.pi / size + j * np.pi / 5
        init[:, 1 : 1 + size] = np.linspace(0.5, 1.5, size)
        init[:, 1 + size : 1 + 2 * size] = np.linspace(-0.4, 0.4, size)
        for k in range(3):
            p = init.ravel().copy()
            if k:
                phase = np.arange(len(p)) + 1 + 3 * j + k
                p = np.clip(p + 0.35 * np.sin(phase * (k + 1)), -limits, limits)
            yield p, bounds


def encode(x, p, size, inverse=False, cache=None):
    if size == 3:
        return f.fit.transform(x, p, neural=True, inverse=inverse, cache=cache)
    y = x.copy()
    layers = p.reshape(size, -1)
    for layer in layers[::-1] if inverse else layers:
        c, s = np.cos(layer[0]), np.sin(layer[0])
        u, v = np.array([c, s]), np.array([-s, c])
        a, b, w = layer[1:].reshape(3, size)
        z = y @ u
        h = np.tanh(z[:, None] * a + b)
        val = h @ w
        if cache is not None:
            dh = (1 - h * h) * w
            jac = np.column_stack((dh * z[:, None], dh, h))
            cache.append((u, v, y @ v, val, dh @ a, jac))
        y += (-1 if inverse else 1) * val[:, None] * v
    return y


def objective(p, rows, size, target=None):
    if size == 3 and target is None:
        return f.fit.objective(p, rows, "neural")
    cache = []
    z = encode(rows.reshape(-1, 2), p, size, cache=cache)
    if target is not None:
        delta = z - target
        n = len(z)
        loss = np.sum(delta**2)
        g = 2 * delta
    else:
        n = rows.size // 4
        loss = 0.0
        g = np.empty_like(z)
        for block, grad in zip(z.reshape(rows.shape), g.reshape(rows.shape), strict=True):
            x, y = block[:, :2], block[:, 2:]
            mat = f.fit.solve(x, y)
            delta = f.fit.design(x) @ mat - y
            loss += np.sum(delta**2)
            grad[:, :2] = 2 * delta @ mat[:2].T
            grad[:, 2:] = -2 * delta
    deriv = np.empty_like(p).reshape(size, -1)
    for j in reversed(range(size)):
        u, v, proj, val, slope, jac = cache[j]
        h = g @ v
        deriv[j, 0] = h @ (slope * proj) - (g @ u) @ val
        deriv[j, 1:] = jac.T @ h
        g += (h * slope)[:, None] * u
    return loss / n + 1e-8 * (p @ p), deriv.ravel() / n + 2e-8 * p


def gradients(size):
    rng = np.random.default_rng(42)
    rows = rng.normal(size=(2, 8, 4))
    p = list(starts(size))[1][0]
    errors = {}
    for arm, target in (("blind", None), ("supervised", rng.normal(size=(32, 2)))):
        loss = partial(objective, rows=rows, size=size, target=target)
        analytic = loss(p)[1]
        numeric = np.array(
            [(loss(p + d)[0] - loss(p - d)[0]) / 2e-6 for d in 1e-6 * np.eye(len(p))]
        )
        np.testing.assert_allclose(analytic, numeric, atol=2e-7, rtol=2e-6)
        errors[arm] = float(abs(analytic - numeric).max())
    return errors


def acquire(rows, kind, *, size, target):
    check(
        (kind == "blind" and target is None) or (kind == "supervised" and target is not None), "arm"
    )
    attempts = []
    params = []
    initial = []
    for p, bounds in starts(size):
        initial.append(p.copy())
        before = time.process_time()
        out = minimize(
            objective,
            p,
            args=(rows, size, target),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 80, "maxls": 12, "ftol": 1e-12},
        )
        elapsed = time.process_time() - before
        check(np.isfinite(out.fun) and np.isfinite(out.x).all() and out.nit <= 80, "invalid fit")
        attempts.append(
            [
                float(out.fun),
                int(out.nfev),
                int(out.nit),
                int(out.status),
                bool(out.success),
                elapsed,
            ]
        )
        params.append(out.x.copy())
    best = min(range(9), key=lambda j: attempts[j][0])
    chart = partial(encode, p=params[best], size=size)
    build = partial(f.fit.refit, chart, False)
    info = {"attempts": attempts, "selected": best, "starts_sha256": cpu.fs.digest(*initial)}
    return chart, [build(row) for row in rows], build, params[best].nbytes, info


def labels(world):
    # Recover unrendered endpoints in the same public token order, prior to rounding.
    rows = []
    for i in world["perm"]:
        x = world["x"][i, :32]
        y = x @ world["mats"][i].T + world["shift"][i]
        rows.append(np.column_stack((x, y)))
    return np.stack(rows).reshape(-1, 2).astype(np.float32)


def metrics(chart, data, target):
    start = time.process_time()
    support = data[1][:, :32].reshape(-1, 2)
    probes = [data[i][0, :, :2] for i in (5, 6)]
    x = np.vstack(probes)
    y = chart(x)
    inv = partial(chart, inverse=True)
    err = [float(abs(inv(y) - x).max()), float(abs(chart(inv(x)) - x).max())]
    check(max(err) < 1e-8, "round trip")
    jac = np.stack([(chart(x + d) - chart(x - d)) / 2e-6 for d in 1e-6 * np.eye(2)], axis=-1)
    result = {"roundtrip": err, "local_condition": transfer.stats(np.linalg.cond(jac))}
    if target is not None:
        latent = {"support": cpu.summary(np.linalg.norm(chart(support) - target, axis=1), 0.02)}
        for v, key, (lo, hi, phase) in zip(
            probes, ("inside", "outside"), ((0, 1.5, 0.7), (1.5, 1.8, 0.9)), strict=True
        ):
            truth = f.scale.xy(f.scale.grid(128, lo, hi, phase))
            latent[key] = cpu.summary(np.linalg.norm(chart(v) - truth, axis=1), 0.02)
        result["latent"] = latent
    result["diagnostics_s"] = time.process_time() - start
    return result


def evaluate(data, view, kind, size, target=None):
    check((kind == "supervised") == (target is not None), "unexpected label access")
    charts = []
    if kind in r.CONTROLS:
        fn = f.control if view == "original" else transfer.control
        module, name = f, "control"
    else:
        fn = partial(acquire, size=size, target=target)
        module, name = f.fit, "acquire"

    def capture(*args):
        value = fn(*args)
        charts.append(value[0])
        return value

    with patch.object(module, name, capture):
        row = f.evaluate(data, 32, kind)
    row.update(metrics(charts[0], data, target))
    row["label_bytes"] = target.nbytes if target is not None else 0
    for key in ("train", *r.PROBES):
        metric = row[key]
        check(metric["n"] > 0 and metric["covered"] == metric["n"], "incomplete probe")
        row[key] = [metric["within"], metric["n"]]
    for key in r.CURVES:
        curve = row[key]
        check(
            len(curve) == 6
            and 32 >= curve[0] >= curve[-1] >= 0
            and curve == sorted(curve, reverse=True),
            "curve",
        )
    if kind == "inverse":
        check(all(h == n for h, n in r.counts(row)), "inverse ceiling")
    return row


def parent(index, size):
    original, twisted, geometry = transfer.paired(cpu.SMOKE, index)
    item = {"index": index, "geometry": geometry}
    for view, data in zip(VIEWS, (original, twisted), strict=True):
        bank = {}
        for arm in ARMS:
            target = labels(original[0]) if arm == "supervised" else None
            bank[arm] = evaluate(data, view, arm, size, target)
            check(bank[arm]["edit"][1] == geometry[view]["changed"], "edit denominator")
        check(
            bank["blind"]["optimizer"]["starts_sha256"]
            == bank["supervised"]["optimizer"]["starts_sha256"],
            "starts",
        )
        item[view] = bank
    return item


def summarize(parents):
    scores = {}
    for view in VIEWS:
        for arm in ARMS:
            rows = [p[view][arm] for p in parents]
            counts = np.array([r.counts(row) for row in rows])
            h, d = counts[:, :, 0], counts[:, :, 1]
            hits, den = h.sum(0), d.sum(0)
            score = {
                "hits": hits.tolist(),
                "n": den.tolist(),
                "passed": bool((20 * hits >= 19 * den).all()),
                "failed_parents": np.where((20 * h < 19 * d).any(axis=1))[0].tolist(),
                "train": np.sum([row["train"] for row in rows], axis=0).tolist(),
                "curves": {k: np.sum([row[k] for row in rows], axis=0).tolist() for k in r.CURVES},
            }
            if arm == "supervised":
                score["latent"] = {
                    k: [sum(row["latent"][k][field] for row in rows) for field in ("within", "n")]
                    for k in ("support", "inside", "outside")
                }
            scores[view + "/" + arm] = score
    return scores


def work(report, save):
    size = report["size"]
    report.update(parents=[], caps=f.CAPS, gates=r.GATES, gradient_errors=gradients(size))
    for i in range(report["systems"]):
        report["parents"].append(parent(i, size))
        save()
    report["scores"] = summarize(report["parents"])
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="one disposable fixture")
    mode.add_argument("--panel", action="store_true", help="eight disposable fixtures")
    parser.add_argument("--wide", action="store_true", help="separate six-layer capacity check")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = cpu.fs.start(
        args.out,
        True,
        None,
        study="ig-chart-fit",
        source=__file__,
        smoke_seed=cpu.SMOKE,
        formal_seed=None,
    )
    report.update(size=6 if args.wide else 3, systems=8 if args.panel else 1)
    return cpu.run(
        args.out, report, 120 if args.wide else 60, [transfer.__file__, r.__file__, *r.PINS], work
    )


if __name__ == "__main__":
    raise SystemExit(main())
