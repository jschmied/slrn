"""Open D6 diagnostic, ranks 0–2 only. python -m slrn.reset_ladder --help"""

# isort: off
from . import reset_cpu as cpu
from .reset_cpu import affine, linear, quadratic, rbf, summary, error, fs
from . import reset_maps as maps
from dataclasses import dataclass
import numpy as np
from scipy.spatial.distance import cdist, pdist

LIMIT = 1200
A = ("plainD", "plainC", "givenD", "hiddenD", "squareD", "squareC", "fifthD", "fifthC")
B = ("squareD", "squareC", "fifthD", "fifthC", "hiddenD")
DEPTH = {1: 0.005, 4: 0.01, 16: 0.02, 64: 0.05}


@dataclass
class Sensor:
    name: str
    q: np.ndarray
    alpha: float

    def render(self, s):
        if self.alpha == 0:
            return s @ self.q.T
        x, y = s.T
        t = y + self.alpha * x * x
        return (
            np.column_stack(
                (
                    x,
                    t,
                    x ** (5 if self.name.startswith("fifth") else 2),
                    x * t,
                    t * t,
                    np.sin(x),
                    np.sin(t),
                    x**3,
                )
            )
            @ self.q.T
        )

    def inverse(self, v):
        x, t = (v @ np.linalg.inv(self.q).T[:, :2]).T
        return np.column_stack((x, t - self.alpha * x * x))


def sensor(name, seed):
    rng = np.random.default_rng([seed, 1])
    if name.startswith(("square", "fifth")):
        return Sensor(name, np.linalg.qr(rng.normal(size=(8, 8)))[0], 0.4)
    q = (
        np.eye(2)
        if name.startswith("plain")
        else np.linalg.qr(rng.normal(size=(2, 2)))[0] @ np.diag([0.8, 1.3])
    )
    return Sensor(name, q, 0.0)


def truth(s, ops, disc):
    # Independent complex-valued evaluator. Only public vectors reach fits.
    v = s[:, 0] + 1j * s[:, 1]
    states = [s]
    for u in ops.T:
        if disc:
            v = np.where(u == 2, v.conj(), np.where(u == 0, 1j * v, -1j * v))
        else:
            v = v * np.exp(1j * u)
        states.append(np.column_stack((v.real, v.imag)))
    return np.stack(states, axis=1)


def world(seed, disc, smoke):
    rng = np.random.default_rng([seed, 2, int(disc)])
    perm = rng.permutation(3)
    phi = rng.uniform(-np.pi, np.pi)
    basis = np.array([[np.cos(phi), np.sin(phi)], [-np.sin(phi), np.cos(phi)]])
    result = {}

    def add(key, n, d, kind="fresh"):
        if smoke:
            n = min(n, 12)
        theta = rng.uniform(-np.pi, np.pi, n)
        rad = np.sqrt(rng.uniform(0.01, 1, n))
        s = np.column_stack((np.cos(theta), np.sin(theta))) * rad[:, None]
        u = rng.integers(3, size=(n, d)) if disc else rng.uniform(-1, 1, (n, d))
        if kind == "outside":
            u = rng.choice([-1, 1], (n, d)) * rng.uniform(1.2, 2.4, (n, d))
        if kind == "repeat":
            u[:] = u[:, :1]
        if kind == "inverse":
            u[:, 1] = np.array([1, 0, 2])[u[:, 0]] if disc else -u[:, 0]
        if kind in ("ab", "ba"):
            u[:] = [0, 2] if disc else [0.7, -0.3]
            if kind == "ba":
                s = result["ab"][0][:, 0].copy()
                u = u[:, ::-1]
        code = np.eye(3)[perm[u]] if disc else np.stack((np.cos(u), np.sin(u)), axis=-1) @ basis
        states = truth(s, u, disc)
        # Second, real-valued check for every prefix.
        x, y = states[:, :-1].transpose(2, 0, 1)
        if disc:
            xx = np.choose(u, [-y, y, x])
            yy = np.choose(u, [x, -x, -y])
        else:
            xx = x * np.cos(u) - y * np.sin(u)
            yy = y * np.cos(u) + x * np.sin(u)
        fs.check(np.max(abs(np.stack((xx, yy), 2) - states[:, 1:])) < 1e-11, "law mismatch")
        result[key] = (states, code)

    add("train", 64, 4)
    add("val", 16, 4)
    for d in DEPTH:
        add("d" + str(d), 128, d)
        if not disc:
            add("outside" + str(d), 128, d, "outside")
    for k in ("inverse", "ab", "ba", "repeat"):
        add(k, 128, 16 if k == "repeat" else 2, k)
    inv = result["inverse"][0]
    fs.check(np.max(abs(inv[:, 0] - inv[:, -1])) < 1e-11, "inverse")
    gap = np.linalg.norm(result["ab"][0][:, -1] - result["ba"][0][:, -1], axis=1)
    fs.check(np.all(gap > 0.19 if disc else gap < 1e-10), "order")
    starts = np.concatenate([s[:, 0] for k, (s, _) in result.items() if k != "ba"])
    fs.check(len(np.unique(starts, axis=0)) == len(starts), "split overlap")
    return result


def visible(sensor, states):
    return sensor.render(states.reshape(-1, 2)).reshape(*states.shape[:2], -1)


def flat(x):
    return x.reshape(-1, x.shape[-1])


def cross(h, a):
    return (h[:, :, None] * a[:, None, :]).reshape(len(h), -1)


def operator(h, a, y):
    # Bilinear action-state fit. A pure linear operator is included.
    design = lambda z, u: cross(affine(z), u)
    c = np.linalg.lstsq(design(h, a), y, rcond=1e-10)[0]
    return lambda z, u: design(z, u) @ c


def sparse(h, a, y):
    def design(z, u):
        return cross(quadratic(z), u)

    x = design(h, a)
    c = np.zeros((x.shape[1], y.shape[1]))
    for j in range(y.shape[1]):
        active = np.arange(x.shape[1])
        for _ in range(8):
            w = np.linalg.solve(
                x[:, active].T @ x[:, active] + 1e-6 * np.eye(len(active)), x[:, active].T @ y[:, j]
            )
            keep = abs(w) >= max(0.001, 0.01 * max(abs(w)))
            if keep.all() or not keep.any():
                break
            active = active[keep]
        c[active, j] = np.linalg.lstsq(x[:, active], y[:, j], rcond=1e-7)[0]
    return lambda z, u: design(z, u) @ c


def project(x, kind):
    # Fixed out-of-sample transforms, including symmetric FastICA in PCA-2.
    m = x.mean(0)
    _, s, v = np.linalg.svd(x - m, full_matrices=False)
    if kind == "pca":
        return lambda z: (z - m) @ v[:2].T
    if kind == "ica":
        p = v[:2].T * np.sqrt(len(x)) / np.maximum(s[:2], 1e-12)
        w = np.eye(2)
        for _ in range(100):
            y = (x - m) @ p
            g = np.tanh(y @ w)
            l, _, r = np.linalg.svd(y.T @ g / len(x) - w * (1 - g * g).mean(0))
            new = l @ r
            delta = np.max(1 - abs(np.diag(w.T @ new)))
            w = new
            if delta < 1e-8:
                break
        return lambda z: (z - m) @ p @ w
    width = np.median(pdist(x))
    kernel = lambda z: np.exp(-cdist(z, x, "sqeuclidean") / (2 * width**2))
    k = kernel(x)
    mean = k.mean(0)
    eig, e = np.linalg.eigh(k - mean - mean[:, None] + mean.mean())
    vec = e[:, -2:] / np.sqrt(np.maximum(eig[-2:], 1e-12))

    def out(z):
        f = kernel(z) - mean
        return (f - f.mean(1, keepdims=True)) @ vec

    return out


def classical(x, a, y):
    identity = lambda z: z
    for name in ("raw", "pca", "ica", "kpca"):
        enc = identity if name == "raw" else project(x, name)
        h = enc(x)
        step = operator(h, a, enc(y))
        yield name, (enc, identity if name == "raw" else linear(h, x), step)
        if name != "raw":
            yield name + "_rbf", (enc, rbf(h, x), step)
    # Action-state products augment additive DMDc.
    design = lambda z, u: np.column_stack((z, u, cross(z, u)))
    d = linear(design(x, a), y)
    yield "dmdc", (identity, identity, lambda z, u: d(design(z, u)))
    enc = lambda z: np.column_stack((z, quadratic(z)[:, z.shape[1] + 1 :], np.sin(z), np.cos(z)))
    yield "edmd", (enc, lambda h: h[:, : x.shape[1]], operator(enc(x), a, enc(y)))
    yield "sindy", (identity, identity, sparse(x, a, y))
    k = rbf(np.column_stack((x, a)), y)
    yield "kernel", (identity, identity, lambda z, u: k(np.column_stack((z, u))))


def prepared(name, seed, smoke):
    view = sensor(name, seed)
    data = world(seed, name.endswith("D"), smoke)
    panels = {k: (s, a, visible(view, s)) for k, (s, a) in data.items()}
    return view, panels


def train_arrays(panels):
    s, a, o = panels["train"]
    return flat(o[:, :-1]), flat(a), flat(o[:, 1:]), flat(s[:, :-1])


def checks(view, panels, seed):
    x, a, y, state = train_arrays(panels)
    scale = cpu.unit(x)
    world_unit = cpu.unit(state)
    hold = np.concatenate([s[:, 0] for k, (s, _, _) in panels.items() if k != "train"])
    obs = view.render(hold)
    record = {}
    for label, read in (
        ("exact", view.inverse),
        ("linear", linear(x, state)),
        ("quadratic", linear(x, state, quadratic)),
    ):
        diff = error(read(obs), hold, world_unit)
        record[label] = summary(diff)
        if label != "linear" or not view.name.startswith("fifth"):
            fs.check(max(diff) < 1e-7, "unrealized " + label)
    fs.check(
        max(error(view.inverse(flat(o)), flat(s), world_unit).max() for s, _, o in panels.values())
        < 1e-9,
        "oracle",
    )
    broken = error(view.inverse(-obs), hold, world_unit)
    record["broken"] = summary(broken)
    op = operator(state, a, view.inverse(y))

    def score(step):
        return evaluate((view.inverse, view.render, step), view, panels, scale)

    record["oracle_fit"] = score(op)
    fs.check(record["oracle_fit"]["pass"], "oracle dynamics")
    shuffled = a[np.random.default_rng([seed, 3]).permutation(len(a))]
    record["shuffled"] = score(operator(state, shuffled, view.inverse(y)))
    fs.check(
        not record["shuffled"]["pass"] and not record["broken"]["passed"], "undetected negatives"
    )
    if view.name == "givenD":
        # Explicit disclosure. Invert observations, never use state labels here.
        identified = operator(view.inverse(x), a, view.inverse(y))
        record["supplied_frame"] = score(identified)
    return record


def evaluate(model, view, panels, unit):
    enc, dec, step = model
    rows = {}
    ends = {}
    with np.errstate(all="ignore"):
        for key, (s, a, o) in panels.items():
            len(o)
            h = enc(o[:, 0])
            recon = error(dec(h), o[:, 0], unit)
            ok = np.isfinite(recon)
            for u in a.transpose(1, 0, 2):
                new = step(h, u)
                ok &= np.isfinite(new).all(1) & (abs(new) < 1e10).all(1)
                h = np.where(ok[:, None], new, 0.0)
            pred = dec(h)
            pred[~ok] = np.nan
            e = error(pred, o[:, -1], unit)
            tol = DEPTH.get(len(a[0]), 0.01)
            row = rows[key] = {"initial": summary(recon), "endpoint": summary(e, tol)}
            if key in ("ab", "ba"):
                ends[key] = pred
            recovered = view.inverse(pred)
            row["radius"] = summary(
                abs(np.linalg.norm(recovered, axis=1) - np.linalg.norm(s[:, 0], axis=1)), 0.01
            )
            partner = np.roll(recovered, 1, axis=0)
            starts = s[:, 0]
            # Each row has its own action word. For a common word compare
            # inner products with the other start transformed by that word.
            if key in ("ab", "ba"):
                row["dot"] = summary(
                    abs(
                        (recovered * partner).sum(1) - (starts * np.roll(starts, 1, axis=0)).sum(1)
                    ),
                    0.01,
                )
            if key in ("train", "val"):
                z = enc(flat(o[:, :-1]))
                row["restart"] = summary(error(dec(step(z, flat(a))), flat(o[:, 1:]), unit))
                row["all_initial"] = summary(error(dec(z), flat(o[:, :-1]), unit))
                row["latent_gap"] = summary(
                    error(step(z, flat(a)), enc(flat(o[:, 1:])), cpu.unit(z)), 0.01
                )
        order = []
        for key, other in (("ab", "ba"), ("ba", "ab")):
            own = panels[key][2][:, -1]
            alt = panels[other][2][:, -1]
            d = error(ends[key], own, unit)
            order.append(
                (d <= 0.01) & ((error(own, alt, unit) <= 0.02) | (d < error(ends[key], alt, unit)))
            )
        both = int(np.logical_and(*order).sum())
    return {
        "panels": rows,
        "order_both": both,
        "order_n": len(order[0]),
        "pass": bool(
            both >= 0.95 * len(order[0])
            and all(
                all(v["passed"] for v in row.values())
                for k, row in rows.items()
                if k not in ("train", "val")
            )
        ),
    }


def probes(enc, x, state, panels, view):
    h = enc(x)
    label = np.column_stack((x, state))
    readers = {"linear": linear(h, label), "kernel": rbf(h, label)}
    unit = cpu.unit(x)
    zunit = cpu.unit(state)
    s = np.concatenate([v[0][:, 0] for k, v in panels.items() if k != "train"])
    code = enc(view.render(s))
    result = {}
    for name, read in readers.items():
        val = read(code)
        z = val[:, -2:]
        result[name] = {
            "state": summary(error(z, s, zunit)),
            "rerender": summary(error(view.render(z), view.render(s), unit)),
            "reconstruction": summary(error(val[:, :-2], view.render(s), unit)),
        }
    dist = pdist(code)
    truth_dist = pdist(s)
    result["exact_conflicts"] = int(((dist == 0) & (truth_dist > 0.01 * zunit)).sum())
    cond = np.linalg.cond(h - h.mean(0))
    result["condition"] = float(cond) if np.isfinite(cond) else None
    return result, lambda v: readers["kernel"](v)[:, :-2]


def batch_a(name, seed, smoke):
    view, panels = prepared(name, seed, smoke)
    x, a, y, _state = train_arrays(panels)
    start = cpu.elapsed()
    result = {
        "checks": checks(view, panels, seed),
        "sensor_hash": fs.digest(view.q),
        "panel_hashes": {k: fs.digest(*v) for k, v in panels.items()},
        "transitions": len(x),
        "validation": flat(panels["val"][1]).shape[0],
        "arms": {},
    }
    for key, model in classical(x, a, y):
        result["arms"][key] = evaluate(model, view, panels, cpu.unit(x))
    result["seconds"] = cpu.elapsed() - start
    return result


def batch_b(name, seed, smoke):
    view, panels = prepared(name, seed, smoke)
    x, a, y, state = train_arrays(panels)
    _, actions, o = panels["train"]
    result = {}
    for kind in maps.KINDS:
        t = cpu.elapsed()
        (enc, dec, step), meta = maps.fit(
            kind, o, actions, seed, 4 if smoke else 800, view if kind == "reference" else None
        )
        meta["fit_s"] = cpu.elapsed() - t
        h = enc(x)
        common = operator(h, a, enc(y))
        probe, redecode = probes(enc, x, state, panels, view)
        # No random untrained transition in the reconstruction-only arm.
        if kind == "ae":
            step = common
        primary = evaluate((enc, dec, step), view, panels, cpu.unit(x))
        if kind == "reference":
            fs.check(primary["pass"], "reference failed")
        result[kind] = {
            "meta": meta,
            "probe": probe,
            "native": primary,
            "common": evaluate((enc, dec, common), view, panels, cpu.unit(x)),
            "decoder_only": evaluate((enc, redecode, step), view, panels, cpu.unit(x)),
            "total_s": cpu.elapsed() - t,
        }
    return result


def schedule(remaining, cell_time):
    queue = list(B[1:])
    for name in ("hiddenD", "fifthC", "fifthD"):
        if len(queue) * cell_time <= remaining:
            break
        queue.remove(name)
    return queue


def work(report, save):
    r = report
    smoke = r["mode"] == "smoke"
    seed = r["seed"]
    r.update(A={}, B={}, omitted=[], paired={})
    for name in A:
        r["active"] = "A/" + name
        r["A"][name] = batch_a(name, seed, smoke)
        save()
    queue = [B[0]]
    while queue:
        name = queue.pop(0)
        t = cpu.elapsed()
        r["active"] = "B/" + name
        r["B"][name] = batch_b(name, seed, smoke)
        save()
        if name == B[0]:
            r["first_cell_s"] = cpu.elapsed() - t
            queue = schedule(LIMIT - cpu.elapsed() - 15, r["first_cell_s"])
            r["omitted"] = [k for k in B[1:] if k not in queue]
    r["paired"] = {k: "available" if "fifth" + k in r["B"] else "unavailable" for k in "DC"}
    r["active"] = None
    return not r["omitted"]


if __name__ == "__main__":
    raise SystemExit(cpu.start(__file__, "D6-ladder", 891871, [maps.__file__], LIMIT, work))
