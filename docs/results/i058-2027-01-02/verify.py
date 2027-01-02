"""Rescore archived fits without importing SLRN or re-running a chart optimizer."""

import gzip
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist

HERE = Path(__file__).parent
DEPTH = {1: 0.005, 4: 0.01, 16: 0.02, 64: 0.05}


def check(ok, *where):
    if not ok:
        raise ValueError(where)


def chart(p):
    t, a, b = p
    c, s = np.cos(t), np.sin(t)

    def enc(v):
        h, k = v.T
        y = c * k - s * h
        x = c * h + s * k - b * y**3
        return np.stack((x, y - a * x * x), 1)

    def dec(z):
        x, y = z.T
        y = y + a * x * x
        x = x + b * y**3
        return np.stack((c * x - s * y, s * x + c * y), 1)

    return enc, dec


def panels(w, archive):
    rng = np.random.default_rng([w["subseed"], 2, 1])
    perm = rng.permutation(3)
    rng.uniform(-np.pi, np.pi)
    rows = {}
    for key, d in {
        "train": 4, "val": 4, "d1": 1, "d4": 4, "d16": 16, "d64": 64, "inverse": 2, "ab": 2, "ba": 2, "repeat": 16
    }.items():
        n = {"train": 64, "val": 16}.get(key, 128)
        t = rng.uniform(-np.pi, np.pi, n)
        x = np.stack((np.cos(t), np.sin(t)), 1) * np.sqrt(rng.uniform(0.01, 1, n))[:, None]
        u = rng.integers(3, size=(n, d))
        if key == "inverse":
            u[:, 1] = np.choose(u[:, 0], [1, 0, 2])
        if key == "ab":
            u[:] = [0, 2]
        if key == "ba":
            u[:] = [2, 0]
            x = rows["ab"][0][:, 0]
        if key == "repeat":
            u[:] = u[:, :1]
        mat = np.array([[[0, -1], [1, 0]], [[0, 1], [-1, 0]], [[1, 0], [0, -1]]])
        states = [x]
        for a in u.T:
            states.append(np.einsum("nij,nj->ni", mat[a], states[-1]))
        s = np.stack(states, 1)
        v = chart(w["sensor"])[1](s.reshape(-1, 2)).reshape(s.shape)
        data = s, np.eye(3)[perm[u]], v
        if archive is not None:
            original = tuple(archive[f"{w['index']}_{key}_{field}"] for field in "suv")
            h = sha256()
            for value, expected in zip(original, data, strict=True):
                np.testing.assert_allclose(value, expected, rtol=0, atol=5e-14)
                h.update(str((value.shape, value.dtype.str)).encode())
                h.update(value.tobytes())
            check(h.hexdigest() == w["hashes"][key], key)
            data = original
        rows[key] = data[0], data[1].argmax(2), data[2]
    starts = np.concatenate([s[:, 0] for k, (s, _, _) in rows.items() if k != "ba"])
    check(len(np.unique(starts, axis=0)) == len(starts), "split")
    return rows


def flow(p, u, v, kind):
    enc, dec = chart(p)
    z = enc(v.reshape(-1, 2)).reshape(v.shape)
    x, y = z[:, :-1], z[:, 1:]
    op = np.stack([np.linalg.lstsq(x[u == i], y[u == i], rcond=None)[0] for i in range(3)])

    def step(h, a):
        return np.einsum("ni,nij->nj", h, op[a])

    def ss(x):
        return np.sum(x * x)

    cost = 4 * ss(x)
    if kind == "structured":
        cost = ss((x * x - y * y).sum(2))
    if kind == "joint":
        one = step(x.reshape(-1, 2), u.ravel())
        end = z[:, 0]
        for a in u.T:
            end = step(end, a)
        cost = (
            0.001 * cost
            + ss(one - y.reshape(-1, 2))
            + ss(dec(one) - v[:, 1:].reshape(-1, 2))
            + 4 * ss(dec(end) - v[:, -1])
        )
    return (enc, step, dec), cost, op.reshape(6, 2)


def direct(u, v, kind, k):
    bank = []
    for i in range(3):
        x, y = v[:, :-1][u == i], v[:, 1:][u == i]
        ds = pdist(x)
        r = 2 * np.median(ds[ds > 0]) ** 2
        if kind == "kernel":
            g = np.exp(-cdist(x, x, "sqeuclidean") / r) + np.eye(len(x)) * len(x) * k
            y = cho_solve(cho_factor(g), y)
        bank.append((x, y, r))

    def step(h, a):
        out = np.empty_like(h)
        for i, (x, y, r) in enumerate(bank):
            d = cdist(h[a == i], x, "sqeuclidean")
            if kind == "kernel":
                out[a == i] = np.exp(-d / r) @ y
            else:
                j = np.argsort(d, kind="stable")[:, :k]
                weight = 1 / np.maximum(np.take_along_axis(d, j, 1), 1e-20)
                out[a == i] = (weight[:, :, None] * y[j]).sum(1) / weight.sum(1)[:, None]
        return out

    return np.asarray, step, np.asarray


def trajectory(model, u, v):
    enc, step, dec = model
    h = enc(v[:, 0])
    for a in u.T:
        h = step(h, a)
        yield dec(h)


def audit(w, archive):
    rows = panels(w, archive)
    _, u, v = rows["train"]
    _, a, b = rows["val"]
    norm = lambda x: np.linalg.norm(x, axis=1)
    x = v[:, :-1].reshape(-1, 2)
    scale = np.sqrt(np.mean(norm(x - x.mean(0)) ** 2))
    err = lambda p, q: norm(p - q) / scale
    inverse = chart(w["sensor"])[0]
    scores = {}
    losses = {}
    for name, row in dict(oracle=w["oracle"], **w["arms"]).items():
        f = row.get("fit", row)
        if name in ("kernel", "retrieval"):
            grid = [1e-11, 1e-8, 1e-5, 1e-3] if name == "kernel" else [1, 3, 7, 15]
            check(f["grid"] == grid, name)
            models = [direct(u, v, name, k) for k in grid]
        else:
            p = w["sensor"] if name == "oracle" else f["parameters"]
            m, c, op = flow(p, u, v, name)
            np.testing.assert_allclose(op, f["operator"], atol=1e-11, rtol=0)
            if name != "oracle":
                np.testing.assert_allclose(
                    [c, flow([0] * 3, u, v, name)[1]],
                    [f["final_ss"], f["initial_ss"]],
                    atol=1e-10,
                    rtol=1e-10,
                )
                check(f["nfev"] <= 100 and np.all(abs(np.array(p)) <= [1.2, 0.8, 0.8]), name)
            models = [m]
        val = np.array(
            [
                [np.mean((pred - b[:, j + 1]) ** 2) for j, pred in enumerate(trajectory(m, a, b))]
                for m in models
            ]
        )
        best = int(val.sum(1).argmin())
        if name != "oracle":
            np.testing.assert_allclose(
                val, np.reshape(f["validation"], val.shape), atol=2e-8, rtol=1e-3
            )
            check(best == f.get("selected", 0), name, best)
            losses[name] = val.sum(1)[best]
        model = models[best]
        enc, step, dec = model
        passed = True
        order = np.ones(128, bool)
        for key, (s, acts, obs) in rows.items():
            pred = list(trajectory(model, acts, obs))[-1]
            recovered = inverse(pred)
            start = s[:, 0]
            initial = dec(enc(obs[:, 0]))
            e = err(pred, obs[:, -1])
            fields = {
                "initial": (err(initial, obs[:, 0]), 0.005),
                "endpoint": (e, DEPTH.get(acts.shape[1], 0.01)),
                "radius": (abs(norm(recovered) - norm(start)), 0.01),
                "roundtrip": (norm(inverse(initial) - start), 0.005),
                "last_restart": (err(dec(step(enc(obs[:, -2]), acts[:, -1])), obs[:, -1]), 0.005),
            }
            if key in ("ab", "ba"):
                dot = lambda x: (x * np.roll(x, 1, axis=0)).sum(1)
                fields["dot"] = (abs(dot(recovered) - dot(start)), 0.01)
                alt = rows[key[::-1]][2][:, -1]
                order &= (e <= 0.01) & ((err(obs[:, -1], alt) <= 0.02) | (e < err(pred, alt)))
            for label, (errors, tol) in fields.items():
                record = row["score"]["panels"][key][label]
                hits = int((errors <= tol).sum())
                ok = hits >= np.ceil(0.95 * len(e))
                check(
                    record["passed"] == ok
                    and record["within"] == hits
                    and record["covered"] == len(e),
                    w["index"],
                    name,
                    key,
                    label,
                    hits,
                    record,
                )
                if key not in ("train", "val") and label != "last_restart":
                    passed &= bool(ok)
        passed &= bool(order.sum() >= 122)
        check(order.sum() == row["score"]["order_both"] and passed == row["score"]["pass"], name)
        scores[name] = passed
    choice = min(("kernel", "structured"), key=losses.get)
    scores["exploratory"] = scores[choice]
    return scores


def main():
    raw = gzip.decompress((HERE / "joint.json.gz").read_bytes())
    check(
        sha256(raw).hexdigest()
        == "1ce3d32851db0a300306dad13a7e628ef220fafe33b9f72509364f48f330440f",
        "digest",
    )
    d = json.loads(raw)
    check(
        d["complete"]
        and d["mode"] == "formal"
        and d["seed"] == 891875
        and [w["index"] for w in d["worlds"]] == list(range(16)),
        "matrix",
    )
    archive = np.load(sys.argv[1], allow_pickle=False) if len(sys.argv) > 1 else None
    results = [audit(w, archive) for w in d["worlds"]]
    totals = {k: sum(r[k] for r in results) for k in results[0]}
    print(totals, "original bytes checked", archive is not None)
    check(totals.pop("oracle") == 16, "reference")
    totals.pop("exploratory")
    top = max(v for k, v in totals.items() if k != "joint")
    gap = totals["joint"] - top
    check(
        d["decision"]
        == {
            "advance": gap >= 1 and 100 * gap >= 80,
            "all_joint": totals["joint"] == 16,
            "best": [k for k in totals if k != "joint" and totals[k] == top],
            "extra": gap,
            "gain_pp": 100 * gap / 16,
            "solved": totals,
        },
        "verdict",
    )


if __name__ == "__main__":
    main()
