"""IG-4F. Blind fits and separately labelled privileged controls."""

# isort: off
from . import reset_cpu as cpu
from . import ig_factor_fit as fit, ig_scaling as scale, ig_task as t
import time
from functools import partial
import numpy as np
from scipy.optimize import least_squares

SEED = 891903
CAPS = (1, 4, 8, 16, 32, 64)


def control(rows, kind, w):
    if kind == "family":
        trials = [
            least_squares(
                lambda p: t.profile(p, rows)[1],
                start,
                bounds=(-t.j.BOUNDS, t.j.BOUNDS),
                max_nfev=80,
            )
            for start in t.STARTS
        ]
        p = min(trials, key=lambda r: r.cost).x
        info = {
            "evaluations": [int(r.nfev) for r in trials],
            "losses": [float(r.cost) for r in trials],
        }
    elif kind == "inverse":
        p = w["sensor"]
        info = {}
    else:
        raise ValueError("privilege")

    def chart(x, inverse=False):
        a = t.j.Chart(p)
        return a.render(x) if inverse else a.inverse(x)

    build = partial(fit.refit, chart, False)
    return chart, [build(r) for r in rows], build, 24, info


def fixture(seed, i):
    rng = np.random.default_rng([seed, 219, i])
    w = t.system(seed, i)
    w["x"] = t.points(rng, 3 * 256, 1.5).reshape(3, 256, 2)
    old, new = t.support(w, True)
    train, independent, revision = [
        r.astype(np.float32).astype(float) for r in (old[:, :128], old[:, 128:], new[:, :128])
    ]
    inside, outside, _, _ = scale.probes(w, True)
    z = scale.grid(32, 0, 1, 0.75)
    tokens = rng.integers(0, 2, size=64)

    def render(z):
        return scale.xy(t.render_complex(z, w["sensor"]))

    def path(z, edit):
        states = [render(z)]
        for token in tokens:
            op = int(w["perm"][token]) * (1 + int(edit))
            z = t.independent(w, z, op)
            states.append(render(z))
        return np.stack(states)

    j = int(w["perm"][1])
    inputs = scale.grid(128, 0, 1.5, 0.7)
    target = render(t.independent(w, inputs, 2))
    return (
        w,
        train,
        independent,
        revision[j],
        j,
        inside,
        outside,
        target,
        tokens,
        path(z, False),
        path(z, True),
    )


def trajectory(slots, tokens, states):
    x = states[0].copy()
    keep = np.ones(len(x), bool)
    curve = []
    for tick, (a, ref) in enumerate(zip(tokens, states[1:], strict=True), 1):
        with np.errstate(over="ignore", invalid="ignore"):
            y = slots[a][0](x)
            keep &= np.isfinite(y).all(1) & (np.linalg.norm(y - ref, axis=1) <= 0.02)
        x = np.where(keep[:, None], y, 0.0)
        if tick in CAPS:
            curve.append(int(keep.sum()))
    return curve


def evaluate(data, n, kind):
    w, train, fresh, edit, j, inside, outside, target, tokens, states, changed = data
    rows = train[:, :n].copy()
    start = time.process_time()
    if kind in ("family", "inverse"):
        chart, slots, build, size, info = control(rows, kind, w)
    else:
        chart, slots, build, size, info = fit.acquire(rows, kind)
    acquired = time.process_time()
    refitted = [build(r[:n].copy()) for r in fresh]
    updated = time.process_time()
    revised = slots.copy()
    revised[j] = build(edit[:n].copy())
    edited = time.process_time()

    def err(bank, pairs):
        return cpu.summary(
            np.concatenate(
                [
                    np.linalg.norm(op[0](r[:, :2]) - r[:, 2:], axis=1)
                    for op, r in zip(bank, pairs, strict=True)
                ]
            ),
            0.02,
        )

    x = inside[j, :, :2]
    base = slots[1 - j][0](x)
    cpu.fs.check(np.array_equal(base, revised[1 - j][0](x)), "unrelated slot changed")
    new = revised[j][0](x)
    relevant = np.linalg.norm(target - inside[j, :, 2:], axis=1) > 0.04
    restored = revised.copy()
    restored[j] = slots[j]
    cpu.fs.check(np.array_equal(restored[j][0](x), slots[j][0](x)), "restore")
    r = {
        "fit_s": acquired - start,
        "refit_s": updated - acquired,
        "edit_s": edited - updated,
        "bytes": size + sum(a[1] for a in slots),
        "shared_bytes": size,
        "edit_bytes": revised[j][1],
        "support_bytes": rows.size * 4,
        "optimizer": info,
        "train": err(slots, rows),
        "inside": err(slots, inside),
        "outside": err(slots, outside),
        "refit": err(refitted, inside),
        "edit": cpu.summary(np.linalg.norm(new[relevant] - target[relevant], axis=1), 0.02),
        "untouched": cpu.summary(np.linalg.norm(base - inside[1 - j, :, 2:], axis=1), 0.02),
        "prefix": trajectory(slots, tokens, states),
        "independent_prefix": trajectory(refitted, tokens, states),
        "edit_prefix": trajectory(revised, tokens, changed),
    }
    if chart is not None:
        r["inverse_error"] = float(abs(chart(chart(x), inverse=True) - x).max())
        r["condition"] = [float(np.linalg.cond(fit.design(chart(row[:, :2])))) for row in rows]
    r["evaluation_s"] = time.process_time() - edited
    return r


def work(report, save):
    report.update(parents=[], caps=CAPS)
    for i in range(1 if report["mode"] == "smoke" else 16):
        data = fixture(report["seed"], i)
        parent = {}
        for n in (32, 64, 128):
            parent[str(n)] = {
                kind: evaluate(data, n, kind)
                for kind in (*fit.DIRECT, *fit.FACTORS, "family", "inverse")
            }
        report["parents"].append(parent)
        if i % 4 == 3:
            save()
    return True


if __name__ == "__main__":
    raise SystemExit(
        cpu.start(
            __file__,
            "ig-4f",
            SEED,
            [
                fit.__file__,
                fit.classical.__file__,
                fit.poly.__file__,
                scale.__file__,
                t.__file__,
                t.j.__file__,
            ],
            600,
            work,
        )
    )
