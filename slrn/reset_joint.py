"""Option B. Open, paired acquisition under composed polynomial sensors."""

# isort: off
from . import reset_cpu as cpu
from . import reset_ladder as ladder
from .reset_cpu import fs

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist


SEED = 891875
LIMIT = 1500
BASELINES = ("separate", "kernel", "structured", "retrieval")
BOUNDS = np.array([1.2, 0.8, 0.8])


class Chart:
    """Unit Jacobian. Rotate the observation back and undo two triangular shears."""

    def __init__(self, params):
        theta, self.a, self.b = params
        c, s = np.cos(theta), np.sin(theta)
        self.rotation = np.array([[c, s], [-s, c]])

    def inverse(self, v):
        x, y = (v @ self.rotation.T).T
        x = x - self.b * y**3
        return np.column_stack((x, y - self.a * x**2))

    def render(self, z):
        x, y = z.T
        y = y + self.a * x**2
        return np.column_stack((x + self.b * y**3, y)) @ self.rotation


def fixture(seed, index, smoke):
    rng = np.random.default_rng([seed, 57, index])
    # Different signs, mixing angles, starts and public action names.
    params = np.array(
        [
            rng.uniform(-0.85, 0.85),
            (-1) ** (index % 2) * rng.uniform(0.2, 0.52),
            (-1) ** ((index // 2) % 2) * rng.uniform(0.15, 0.43),
        ]
    )
    chart = Chart(params)
    sub = int(rng.integers(1, 2**32))
    panels = {}
    for key, (s, u) in ladder.world(sub, True, smoke).items():
        # Independent forward expression in complex arithmetic.
        x, y = s.transpose(2, 0, 1)
        w = y + params[1] * x * x
        z = (x + params[2] * w * w * w + 1j * w) * np.exp(1j * params[0])
        panels[key] = s, u, np.stack([z.real, z.imag], axis=2)
    return (
        chart,
        panels,
        {
            "index": index,
            "subseed": sub,
            "sensor": params.tolist(),
            "hashes": {k: fs.digest(*v) for k, v in panels.items()},
        },
    )


def training(panels):
    _, u, v = panels["train"]
    return v.copy(), u.copy()


def operator(z, u):
    x = ladder.flat(z[:, :-1])
    y = ladder.flat(z[:, 1:])
    design = ladder.cross(ladder.flat(u), x)
    coeff, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-12)
    fs.check(rank == 6, "action design")

    def step(v, actions):
        return ladder.cross(actions, v) @ coeff

    return step, coeff


def freeze(p, v, u):
    chart = Chart(p)
    z = chart.inverse(ladder.flat(v)).reshape(v.shape)
    step, coeff = operator(z, u)
    return (chart.inverse, chart.render, step), coeff


def residual(params, v, u, kind):
    chart = Chart(params)
    z = chart.inverse(ladder.flat(v)).reshape(v.shape)
    x = ladder.flat(z[:, :-1])
    # Negative log likelihood for fixed isotropic Gaussian with sigma 1/2.
    if kind == "separate":
        return 2 * x.ravel()
    if kind == "structured":
        return np.diff((z * z).sum(2), axis=1).ravel()
    fs.check(kind == "joint", "loss")
    step, _ = operator(z, u)
    one = step(x, ladder.flat(u))
    last = z[:, 0]
    for action in u.transpose(1, 0, 2):
        last = step(last, action)
    return np.concatenate(
        (
            np.sqrt(0.001) * 2 * x.ravel(),
            (one - ladder.flat(z[:, 1:])).ravel(),
            (chart.render(one) - ladder.flat(v[:, 1:])).ravel(),
            2 * (chart.render(last) - v[:, -1]).ravel(),
        )
    )


def fit_chart(v, u, kind):
    def fun(p):
        return residual(p, v, u, kind)

    start = np.zeros(3)
    sol = least_squares(
        fun, start, bounds=(-BOUNDS, BOUNDS), max_nfev=100, ftol=1e-11, xtol=1e-11, gtol=1e-11
    )
    model, coeff = freeze(sol.x.copy(), v, u)
    return model, {
        "parameters": sol.x.tolist(),
        "operator": coeff.tolist(),
        "nfev": sol.nfev,
        "status": sol.status,
        "initial_ss": float(fun(start) @ fun(start)),
        "final_ss": float(2 * sol.cost),
    }


def direct(v, u, kind, tune):
    x = ladder.flat(v[:, :-1])
    y = ladder.flat(v[:, 1:])
    labels = ladder.flat(u).argmax(1)
    bank = []
    for i in range(3):
        a, b = x[labels == i], y[labels == i]
        fs.check(len(a) > 0, "action coverage")
        if kind == "kernel":
            bank.append(cpu.rbf(a, b, ridge=tune))
        else:
            fs.check(kind == "retrieval", "direct model")

            def lookup(q, a=a, b=b):
                k = min(len(a), tune)
                dist = cdist(q, a, "sqeuclidean")
                ix = dist.argsort(axis=1, kind="stable")[:, :k]
                weights = 1 / np.maximum(np.take_along_axis(dist, ix, axis=1), 1e-20)
                return (b[ix] * weights[:, :, None]).sum(1) / weights.sum(1)[:, None]

            bank.append(lookup)

    def step(z, actions):
        result = np.empty_like(z)
        for i, read in enumerate(bank):
            match = actions.argmax(1) == i
            if match.any():
                result[match] = read(z[match])
        return result

    return (lambda v: v, lambda v: v, step)


def validation(model, val):
    v, u = val
    enc, dec, step = model
    h = enc(v[:, 0])
    errors = []
    for j, a in enumerate(u.transpose(1, 0, 2)):
        h = step(h, a)
        errors.append(float(np.mean((dec(h) - v[:, j + 1]) ** 2)))
    return errors


def fit(kind, v, u, val):
    if kind in ("kernel", "retrieval"):
        grid = (1e-11, 1e-8, 1e-5, 1e-3) if kind == "kernel" else (1, 3, 7, 15)
        models = [direct(v, u, kind, t) for t in grid]
        scores = [validation(m, val) for m in models]
        k = int(np.argmin(np.sum(scores, axis=1)))
        return models[k], {"grid": grid, "validation": scores, "selected": k}
    model, info = fit_chart(v, u, kind)
    info["validation"] = validation(model, val)
    return model, info


def fold_control():
    # Finite sign hypotheses at a known reset. Diagonal reflections never reveal the sign.
    points = np.array([[0.3, 0.4], [0.3, -0.4]])

    def folded(p):
        return np.column_stack([p[:, 0], abs(p[:, 1])])

    def answers(visible):
        return [i for i, row in enumerate(visible) if np.array_equal(row, visible[0])]

    signatures = np.column_stack(
        [folded(points * [x, y]) for x, y in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
    )
    quarter = folded(points[:, ::-1] * [-1, 1])
    unresolved = answers(signatures)
    revealed = answers(np.column_stack([signatures, quarter]))
    fs.check(unresolved == [0, 1] and revealed == [0], "fold control")
    return {
        "passive": "refuse",
        "permanent_under_sign_flips": unresolved,
        "after_quarter": revealed,
    }


def evaluate(model, view, panels, unit):
    score = ladder.evaluate(model, view, panels, unit)
    enc, dec, step = model
    with np.errstate(all="ignore"):
        for key, (s, u, v) in panels.items():
            row = score["panels"][key]
            h = enc(v[:, 0])
            recon = dec(h)
            row["roundtrip"] = cpu.summary(cpu.error(view.inverse(recon), s[:, 0], 1.0))
            pred = dec(step(enc(v[:, -2]), u[:, -1]))
            row["last_restart"] = cpu.summary(cpu.error(pred, v[:, -1], unit))
            if key not in ("train", "val"):
                score["pass"] &= row["roundtrip"]["passed"]
    return score


def oracle(view, panels):
    v, u = training(panels)
    z = view.inverse(ladder.flat(v)).reshape(v.shape)
    step, coeff = operator(z, u)
    fs.check(np.max(abs(z - panels["train"][0])) < 1e-11, "inverse")
    model = (view.inverse, view.render, step)
    score = evaluate(model, view, panels, cpu.unit(ladder.flat(v[:, :-1])))
    fs.check(score["pass"], "inverse oracle")
    wrong = step(z[:, 0], np.roll(u[:, 0], 1, axis=1))
    fs.check(np.max(abs(wrong - z[:, 1])) > 0.05, "shuffled action control")
    fs.check(np.max(abs(view.inverse(v[:, 0] + 0.1) - z[:, 0])) > 0.01, "broken transform")
    return {"operator": coeff.tolist(), "score": score}


def decision(results):
    fs.check(len(results) == 16, "incomplete matrix")
    counts = {a: sum(w["arms"][a]["score"]["pass"] for w in results) for a in (*BASELINES, "joint")}
    best = max(counts[a] for a in BASELINES)
    diff = counts["joint"] - best
    return {
        "solved": counts,
        "best": [a for a in BASELINES if counts[a] == best],
        "extra": diff,
        "gain_pp": 100 * diff / 16,
        "advance": diff >= 1 and 100 * diff >= 5 * 16,
        "all_joint": counts["joint"] == 16,
    }


def work(report, save):
    smoke = report["mode"] == "smoke"
    report.update(fold=fold_control(), worlds=[])
    fixtures = []
    for i in range(2 if smoke else 16):
        view, panels, row = fixture(report["seed"], i, smoke)
        row.update(oracle=oracle(view, panels), arms={})
        report["worlds"].append(row)
        fixtures.append((view, panels, row))
    save()
    for view, panels, row in fixtures:
        v, u = training(panels)
        _, va, vv = panels["val"]
        x = ladder.flat(v[:, :-1])
        for kind in (*BASELINES, "joint"):
            start = cpu.elapsed()
            model, info = fit(kind, v, u, (vv, va))
            fit_s = cpu.elapsed() - start
            score = evaluate(model, view, panels, cpu.unit(x))
            diagnostics, _ = ladder.probes(
                model[0], x, ladder.flat(panels["train"][0][:, :-1]), panels, view
            )
            row["arms"][kind] = {
                "fit": info,
                "score": score,
                "diagnostics": diagnostics,
                "fit_s": fit_s,
                "total_s": cpu.elapsed() - start,
            }
        save()
    if not smoke:
        report["decision"] = decision(report["worlds"])
    return True


def main():
    return cpu.start(
        __file__, "joint-acquisition", SEED, [ladder.__file__, ladder.maps.__file__], LIMIT, work
    )


if __name__ == "__main__":
    raise SystemExit(main())
