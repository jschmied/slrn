"""Independent IG task replay from public arrays and the archived chart fits."""

import gzip
import json
import runpy
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist, pdist

HERE = Path(__file__).resolve().parent
reference = runpy.run_path(str(HERE.parent / "i058-2027-01-02" / "verify.py"))
chart = reference["chart"]
check = reference["check"]
BINS = [2, 4, 8, 16, 32, 33]


def build(rows, name, p):
    if name in ("nearest", "kernel"):
        x, y = rows[:, :2], rows[:, 2:]
        if name == "nearest":
            return lambda v: y[cdist(v, x).argmin(1)]
        scale = 2 * np.median(pdist(x)) ** 2
        gram = lambda v: np.exp(-cdist(v, x, "sqeuclidean") / scale)
        w = cho_solve(cho_factor(gram(x) + len(x) * p * np.eye(len(x))), y)
        return lambda v: gram(v) @ w
    enc, dec = chart(p)
    design = lambda v: np.column_stack((enc(v), np.ones(len(v))))
    target = enc(rows[:, 2:])
    coeff = np.linalg.lstsq(design(rows[:, :2]), target, rcond=None)[0]

    def step(v):
        return dec(design(v) @ coeff)

    step.coeff = coeff
    return step


def rebuild(bank, name, f, view):
    if name in ("nearest", "kernel", "structured"):
        grid = {
            "nearest": [1],
            "kernel": [1e-11, 1e-8, 1e-5, 1e-3],
            "structured": f.get("candidates"),
        }[name]
        scores = [
            np.mean([(build(r[:24], name, k)(r[24:, :2]) - r[24:, 2:]) ** 2 for r in bank])
            for k in grid
        ]
        np.testing.assert_allclose(
            scores, f["validation"], atol=2e-8 if name == "kernel" else 1e-12, rtol=1e-3
        )
        check(f["index"] == int(np.argmin(f["validation"])), "selection")
        p = grid[f["index"]]
    else:
        p = view if name == "inverse" else [0] * 3
    check(p == f.get("tune", f.get("p")), name)
    models = [build(r, name, p) for r in bank]
    if "coeff" in f:
        np.testing.assert_allclose([m.coeff for m in models], f["coeff"], rtol=0, atol=1e-10)
    return models


def trajectory(models, q):
    x = q[:, :2].copy()
    valid = np.ones(len(q), bool)
    a = []
    s = []
    hits = []
    for _ in range(32):
        idx = np.where(np.sum(x * q[:, 2:4], axis=1) < q[:, 4], q[:, 8], q[:, 9]).astype(int)
        y = np.empty_like(x)
        for i, m in enumerate(models):
            if (idx == i).any():
                y[idx == i] = m(x[idx == i])
        valid &= (abs(y) < 1e8).all(1)
        x = np.where(valid[:, None], y, 0.0)
        s.append(np.where(valid[:, None], x, np.nan))
        a.append(idx)
        hits.append(valid & (np.sum(x * q[:, 5:7], axis=1) >= q[:, 7]))
    depth = np.argmax(np.vstack([*hits, np.ones(len(x), bool)]), axis=0) + 1
    return np.stack(s, 1), np.stack(a, 1), depth


def joint(pred, target):
    y, a, d = pred
    z, b, t = target
    ok = (a == b) & (np.sum((y - z) ** 2, axis=2) <= 0.02**2)
    return (d == t) & (ok | (np.arange(32) >= t[:, None])).all(1)


def verify(row):
    banks = np.array(row["supports"])
    q = np.array(row["queries"])
    q2 = np.array(row["other_queries"])
    check(banks.shape == (3, 2, 32, 4) and q.shape == q2.shape == (24, 10), "shape")
    check(np.array_equal(banks[0, int(q[0, 8])], banks[1, int(q[0, 8])]), "edit")
    check(not np.array_equal(banks[0, int(q[0, 9])], banks[1, int(q[0, 9])]), "no change")
    dig = sha256()
    for b in banks:
        dig.update(str((b.shape, b.dtype.str)).encode())
        dig.update(b.tobytes())
    check(dig.hexdigest() == row["support_digest"], "bank digest")
    outputs = {}
    wrong = {}
    for name, r in row["arms"].items():
        models = [
            rebuild(b, name, f, p) for b, f, p in zip(banks, r["fit"], row["views"], strict=True)
        ]
        wrong[name] = trajectory(models[2], q)
        outputs[name] = [trajectory(m, x) for m, x in zip(models, [q, q, q2], strict=True)]
    target = outputs["inverse"]
    for key, (_, a, d) in zip(("prior", "edited", "other"), target, strict=True):
        check(a.tolist() == row[key]["actions"] and d.tolist() == row[key]["depth"], key)
    y, a, d = target[0]
    z, _, e = target[1]
    check(np.bincount(np.searchsorted(BINS, d)).tolist() == [4] * 6, "strata")
    idx = np.arange(len(d))
    endpoint = lambda s, t: s[idx, np.minimum(t, 32) - 1]
    changed = (d != e) | (
        (d <= 32) & (np.linalg.norm(endpoint(y, d) - endpoint(z, e), axis=1) > 0.02)
    )
    untouched = np.all((a == q[:, 8, None]) | (np.arange(32) >= d[:, None]), axis=1)
    check(changed.tolist() == row["changed"] and untouched.tolist() == row["untouched"], "scope")
    for name, pred in outputs.items():
        r = row["arms"][name]
        for key, o, t in zip(("original", "revised", "unrelated"), pred, target, strict=True):
            check(joint(o, t).tolist() == r[key], row["index"], name, key)
        check(joint(wrong[name], target[0]).tolist() == r["wrong"], name, "wrong")
        check(joint(pred[0], target[1]).tolist() == r["stale"], name, "stale")
        check(
            pred[0][2].tolist() == r["original_depth"]
            and pred[1][2].tolist() == r["revised_depth"],
            name,
            "stop",
        )
        check(r["restored"] and r["retained"], "restore")


def totals(rows, name):
    f = lambda k: np.concatenate([w["arms"][name][k] for w in rows])
    orig = f("original")
    new = f("revised")
    d = np.concatenate([w["prior"]["depth"] for w in rows])
    e = np.concatenate([w["edited"]["depth"] for w in rows])
    changed = np.concatenate([w["changed"] for w in rows]) & (e <= 32)
    keep = np.concatenate([w["untouched"] for w in rows]) & orig
    count = lambda a, b: [int(sum(a[b])), int(sum(b))]
    return {
        "curve": [count(orig, np.searchsorted(BINS, d) == i) for i in range(6)],
        "changed": count(new, changed),
        "unchanged": count(new, np.concatenate([w["untouched"] for w in rows])),
        "unaffected": count(new, keep),
        "premature": count(f("original_depth") <= 32, d == 33),
    }


def main():
    raw = gzip.decompress((HERE / "task.json.gz").read_bytes())
    check(
        sha256(raw).hexdigest()
        == "e1839888de4b4b8277a4eabcd168ac798d5bc0d169921faeac0c92dbe95ca846",
        "digest",
    )
    d = json.loads(raw)
    check(d["complete"] and d["seed"] == 891893 and len(d["rows"]) == 64, "matrix")
    for r in d["rows"]:
        verify(r)
    winners = []
    for key in ["identity", "hidden"]:
        rows = [r for r in d["rows"] if r["hidden"] == (key == "hidden")]
        check(sorted(r["index"] for r in rows) == list(range(32)), "systems")
        for name in ("affine", "nearest", "kernel", "structured", "inverse"):
            m = totals(rows, name)
            check(all(d["decision"]["results"][key][name][k] == v for k, v in m.items()), key, name)
            print(key, name, m)
            frac = lambda q: q[0] / max(q[1], 1)
            if (
                key == "hidden"
                and name != "inverse"
                and frac(m["curve"][2]) >= 0.95
                and frac(m["changed"]) >= 0.95
                and m["unaffected"][1] >= 32
                and frac(m["unaffected"]) >= 0.99
                and frac(m["premature"]) <= 0.02
            ):
                winners.append(name)
    check(
        winners == d["decision"]["ceiling"]
        and d["decision"]["disposition"] == ("TASK_CEILING" if winners else "SHALLOW_REVIEW"),
        "decision",
    )
    print(d["decision"]["disposition"])


if __name__ == "__main__":
    main()
