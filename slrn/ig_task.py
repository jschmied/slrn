"""IG-2 open task. Only the support and public queries enter solvers."""

# isort: off
from . import reset_joint as j
from .reset_cpu import fs

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

CAP = 32
BINS = (2, 4, 8, 16, 32, 33)
ARMS = ("affine", "kernel", "nearest", "structured", "inverse")
STARTS = ((0, 0, 0), (-0.65, 0.32, -0.25), (0, -0.32, 0.25), (0.65, 0.32, 0.25))


def points(rng, n, radius):
    phase = rng.uniform(-np.pi, np.pi, n)
    return (
        np.column_stack((np.cos(phase), np.sin(phase))) * (radius * np.sqrt(rng.random(n)))[:, None]
    )


def system(seed, index):
    rng = np.random.default_rng([seed, 83, index])
    # Three maps. Map 2 replaces map 1, with the same public role.
    angles = rng.uniform(-np.pi, np.pi, 3)
    scales = rng.uniform(0.93, 0.99, 3)
    shift = points(rng, 3, 0.08)
    perm = rng.permutation(2)
    sensor = (
        rng.uniform(-0.85, 0.85),
        rng.choice([-1, 1]) * rng.uniform(0.20, 0.52),
        rng.choice([-1, 1]) * rng.uniform(0.15, 0.43),
    )
    x = points(rng, 96, 1.5).reshape(3, 32, 2)
    mats = []
    for i, (theta, scale) in enumerate(zip(angles, scales, strict=True)):
        c, s = np.cos(theta), np.sin(theta)
        mat = scale * np.array([[c, -s], [s, c]])
        if i:
            mat[:, 1] *= -1
        mats.append(mat)
    for i in [1, 2]:
        fs.check(np.linalg.norm(mats[0] @ mats[i] - mats[i] @ mats[0]) > 1e-10, "commuting")
    return {
        "angles": angles,
        "scales": scales,
        "shift": shift,
        "perm": perm,
        "sensor": sensor,
        "x": x,
        "mats": np.stack(mats),
    }


def view(world, hidden):
    return j.Chart(world["sensor"] if hidden else [0] * 3)


def render_complex(z, p):
    t, a, b = p
    y = z.imag + a * z.real**2
    return (z.real + b * y**3 + 1j * y) * np.exp(1j * t)


def independent(world, z, idx):
    q = np.where(idx == 0, z, np.conj(z))
    t = world["shift"][idx]
    return q * world["scales"][idx] * np.exp(1j * world["angles"][idx]) + t[..., 0] + 1j * t[..., 1]


def support(world, hidden):
    sensor = view(world, hidden)
    records = []
    for i, x in enumerate(world["x"]):
        y = x @ world["mats"][i].T + world["shift"][i]
        z = independent(world, x[:, 0] + 1j * x[:, 1], np.asarray(i))
        np.testing.assert_allclose(y, np.stack((z.real, z.imag), 1), atol=1e-12, rtol=0)
        records.append(np.column_stack((sensor.render(x), sensor.render(y))))
    old = np.array(records)[:2][world["perm"]]
    new = old.copy()
    new[world["perm"][1]] = records[2]
    fs.check(
        np.array_equal(new[world["perm"][0]], old[world["perm"][0]])
        and not np.array_equal(old, new),
        "support edit",
    )
    return old, new


def simulate(world, hidden, starts, lines, edit=False, verify=True):
    sensor = view(world, hidden)
    s = starts.copy()
    state = [sensor.render(s)]
    codes = []
    if verify:
        z = s[:, 0] + 1j * s[:, 1]
        p = world["sensor"] if hidden else (0, 0, 0)
        observed = render_complex(z, p)
        hits = []
    for _ in range(CAP):
        sign = (state[-1] * lines[:, :2]).sum(1) >= lines[:, 2]
        idx = sign.astype(int) * (1 + int(edit))
        codes.append(world["perm"][sign.astype(int)])
        s = np.einsum("nij,nj->ni", world["mats"][idx], s) + world["shift"][idx]
        state.append(sensor.render(s))
        if verify:
            active = observed.real * lines[:, 0] + observed.imag * lines[:, 1] >= lines[:, 2]
            fs.check(np.array_equal(active, sign), "route disagreement")
            z = independent(world, z, np.where(active, 2 if edit else 1, 0))
            observed = render_complex(z, p)
            np.testing.assert_allclose(
                state[-1], np.stack((observed.real, observed.imag), 1), atol=1e-10, rtol=0
            )
            hits.append(observed.real * lines[:, 3] + observed.imag * lines[:, 4] >= lines[:, 5])
    states = np.stack(state, 1)
    signed = (states[:, 1:] * lines[:, None, 3:5]).sum(2) - lines[:, None, 5]
    depth = np.where((signed >= 0).any(1), (signed >= 0).argmax(1) + 1, CAP + 1)
    if verify:
        other = np.full(len(s), CAP + 1)
        for i, h in enumerate(hits, 1):
            other[(other == CAP + 1) & h] = i
        fs.check(np.array_equal(depth, other), "goal disagreement")
    distance = (states[:, :-1] * lines[:, None, :2]).sum(2) - lines[:, None, 2]
    margin = np.minimum(abs(signed), abs(distance))
    margin[np.arange(CAP)[None, :] >= depth[:, None]] = np.inf
    return {
        "states": states,
        "actions": np.stack(codes, 1),
        "depth": depth,
        "boundary": margin.min(1) < 0.01,
    }


def panel(world, hidden, rng, quota=4):
    buckets = [[] for _ in BINS]
    natural = None
    initial_reject = 0
    for batch in range(32):
        n = 1024
        start = points(rng, n, 1.0)
        a, b = rng.uniform(-np.pi, np.pi, (2, n))
        lines = np.column_stack(
            (
                np.cos(a),
                np.sin(a),
                rng.uniform(-0.6, 0.6, n),
                np.cos(b),
                np.sin(b),
                rng.uniform(-0.6, 0.6, n),
            )
        )
        keep = (view(world, hidden).render(start) * lines[:, 3:5]).sum(1) < lines[:, 5]
        initial_reject += int((~keep).sum())
        start, lines = start[keep], lines[keep]
        truth = simulate(world, hidden, start, lines, verify=False)
        strata = np.searchsorted(BINS, truth["depth"])
        if batch == 0:
            natural = np.bincount(strata, minlength=len(BINS)).tolist()
        for i, bucket in enumerate(buckets):
            for k in np.flatnonzero(strata == i)[: quota - len(bucket)]:
                bucket.append((start[k], lines[k]))
        if all(len(x) == quota for x in buckets):
            break
    fs.check(all(len(x) == quota for x in buckets), "missing depth stratum")
    ordered = [row for bucket in buckets for row in bucket]
    rng.shuffle(ordered)
    starts, lines = map(np.stack, zip(*ordered, strict=True))
    old, new = [simulate(world, hidden, starts, lines, e) for e in (False, True)]
    q = np.column_stack((old["states"][:, 0], lines, np.tile(world["perm"], (len(lines), 1))))
    fs.check(len(np.unique(q, axis=0)) == len(q), "query duplication")
    return (
        q,
        old,
        new,
        {"natural": natural, "proposed": n * (batch + 1), "initial_reject": initial_reject},
    )


def profile(p, records):
    chart = j.Chart(p)
    coefficients = []
    residuals = []
    for rows in records:
        x = j.cpu.affine(chart.inverse(rows[:, :2]))
        y = chart.inverse(rows[:, 2:])
        c = np.linalg.lstsq(x, y, rcond=1e-12)[0]
        coefficients.append(c)
        residuals.append(x @ c - y)

    def predict(x, a):
        y = np.einsum("ni,nij->nj", j.cpu.affine(chart.inverse(x)), np.array(coefficients)[a])
        return chart.render(y)

    return predict, np.concatenate(residuals).ravel(), np.array(coefficients)


def fit(records, kind, privileged=None):
    fs.check((kind == "inverse") == (privileged is not None), "privilege")
    fs.check(records.shape == (2, 32, 4), "support")
    info = {}
    if kind in ("structured", "inverse", "affine"):
        p = (0.0, 0.0, 0.0) if privileged is None else privileged
        if kind == "structured":
            train = records[:, :24]
            sols = [
                least_squares(
                    lambda p: profile(p, train)[1],
                    start,
                    bounds=(-j.BOUNDS, j.BOUNDS),
                    max_nfev=100,
                    gtol=1e-11,
                    ftol=1e-11,
                    xtol=1e-11,
                )
                for start in STARTS
            ]
            errors = [validation(profile(s.x, train)[0], records[:, 24:]) for s in sols]
            idx = int(np.argmin(errors))
            p = sols[idx].x
            info.update(
                validation=errors,
                index=idx,
                candidates=[s.x.tolist() for s in sols],
                nfev=[s.nfev for s in sols],
            )
        predict, res, c = profile(p, records)
        return predict, dict(
            **info, p=np.asarray(p).tolist(), coeff=c.tolist(), ss=float(res @ res)
        )
    fs.check(kind in ("kernel", "nearest"), "model")

    def build(data, k):
        bank = []
        for row in data:
            if kind == "kernel":
                bank.append(j.cpu.rbf(row[:, :2], row[:, 2:], ridge=k))
            else:

                def lookup(x, row=row):
                    return row[cdist(x, row[:, :2]).argmin(1), 2:]

                bank.append(lookup)

        def predict(x, a):
            result = np.empty_like(x)
            for i, f in enumerate(bank):
                if (a == i).any():
                    result[a == i] = f(x[a == i])
            return result

        return predict

    grid = (1e-11, 1e-8, 1e-5, 1e-3) if kind == "kernel" else (1,)
    errors = [validation(build(records[:, :24], k), records[:, 24:]) for k in grid]
    i = int(np.argmin(errors))
    return build(records, grid[i]), {"index": i, "validation": errors, "tune": grid[i]}


def validation(model, val):
    return float(
        np.mean([(model(x[:, :2], np.full(len(x), i)) - x[:, 2:]) ** 2 for i, x in enumerate(val)])
    )


def rollout(model, q):
    x = q[:, :2].copy()
    n = len(x)
    valid = np.ones(n, bool)
    states = []
    actions = []
    depth = np.full(n, CAP + 1)
    with np.errstate(all="ignore"):
        for tick in range(1, CAP + 1):
            sign = (x * q[:, 2:4]).sum(1) >= q[:, 4]
            token = q[np.arange(n), 8 + sign.astype(int)].astype(int)
            actions.append(token)
            x = model(x, token)
            valid &= np.isfinite(x).all(1) & (abs(x) < 1e8).all(1)
            x[~valid] = 0
            goal = (x * q[:, 5:7]).sum(1) >= q[:, 7]
            depth[goal & valid & (depth > CAP)] = tick
            states.append(np.where(valid[:, None], x, np.nan))
    return np.stack(states, 1), np.stack(actions, 1), depth


def score(result, truth):
    states, tokens, depth = result
    correct = np.linalg.norm(states - truth["states"][:, 1:], axis=-1) <= 0.02
    correct &= tokens == truth["actions"]
    target = truth["depth"]
    return ((correct | (np.arange(CAP) >= target[:, None])).all(1) & (depth == target)), depth


def changes(old, new):
    def end(t):
        return t["states"][np.arange(len(t["depth"])), t["depth"].clip(max=CAP)]

    changed = (old["depth"] != new["depth"]) | (
        (old["depth"] <= CAP) & (np.linalg.norm(end(old) - end(new), axis=1) > 0.02)
    )
    route = (
        (old["actions"] != new["actions"])
        & (np.arange(CAP) < np.minimum(old["depth"], new["depth"])[:, None])
    ).any(1)
    return changed, route
