"""Audit archived selected predictions and weights without training or drawing seeds."""

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from slrn import ig_operator as runner
from slrn import ig_shallow as sh

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"


def decode(s, shape):
    a = np.frombuffer(base64.b64decode(s, validate=True), dtype="<f4").reshape(shape)
    assert np.isfinite(a).all()
    return a.copy()


def receipt():
    raw = gzip.decompress((HERE / "operator.json.gz").read_bytes())
    assert (
        sha256(raw).hexdigest()
        == "b593f144b97324e9f489cc28b255185cb34626417ab7ca1ce6704a76f436756e"
    )
    r = json.loads(raw)
    assert (r["seed"], r["mode"], r["study"]) == (891899, "formal", "ig-operator")
    assert sh.fs.sha(SRC / "ig_operator.py") == r["source_sha256"]
    assert sh.fs.sha(SRC / "frozen_study.py") == r["helper_sha256"]
    for k, h in r["pins"].items():
        assert sh.fs.sha(SRC / k) == h
    return r


def score(ex, raw):
    initial, pred, logits, stop, reject = raw
    d = ex[:, 22].astype(int)
    target = ex[:, 10:18].reshape(-1, 4, 2)
    actions = ex[:, 18:22]
    use = np.arange(4) < d[:, None]
    last = np.minimum(d, 4) - 1
    end = target[np.arange(len(d)), last]
    fire = np.where(stop >= 0, np.arange(1, 5), 5).min(1)
    right = logits.argmax(-1) == actions
    dist = np.linalg.norm(pred - target, axis=-1)
    stats = {
        "initial": np.linalg.norm(initial - ex[:, :2], axis=1) <= 0.02,
        "accepted": reject < 0,
        "state": ~((dist > 0.02) & use).any(1),
        "route": ~(~right & use).any(1),
    }
    solved = stats["accepted"] & stats["state"] & stats["route"] & (fire == d)
    untouched = ~((actions != ex[:, 8, None]) & use).any(1)
    return d, end, solved, fire, stats, untouched


def check_view(ex, arrays, twin):
    a, b, c = [score(ex[:, i], row) for i, row in enumerate(arrays)]
    d, end, ok, fire, stats, left = a
    e, other, new = b[:3]
    change = (d != e) | ((d < 5) & (np.linalg.norm(end - other, axis=1) > 0.02))
    assert not (change & left).any()
    hit = d < 5

    def tally(x, mask):
        return [int(x[mask].sum()), int(mask.sum())]

    report = {
        "shallow": tally(ok, hit),
        "bins": [tally(ok, d <= 2), tally(ok, (d >= 3) & hit)],
        "censored": tally(ok, ~hit),
        "premature": tally(fire < 5, ~hit),
        "changed": tally(new, change & (e < 5)),
        "changed_censored": tally(new, change & (e == 5)),
        "untouched": tally(new, left),
        "retained": tally(new, left & ok),
        "unrelated_correct": int(c[2].sum()),
        "n": len(ex),
        "refused_twin": int((twin >= 0).sum()),
        "diagnostics": {k: tally(x, hit) for k, x in stats.items()},
        "exact_stop": tally(fire == d, hit),
    }
    return report


def public_goal(rows, raw):
    initial, pred, route, _, refuse = raw
    margin = (pred * rows[:, None, 5:7]).sum(2) - rows[:, 7, None]
    return initial, pred, route, margin, refuse


def gate(m):
    return all(
        d > 0 and n * 100 >= limit * d
        for (n, d), limit in [(m["shallow"], 90), (m["changed"], 80), (m["retained"], 99)]
    ) and (m["premature"][1] > 0 and m["premature"][0] * 100 <= 2 * m["premature"][1])


def feasible(ex, arrays, threshold):
    # With a first-hit latch, a correct threshold must exceed every earlier
    # logit and be at most the hit logit. Censored cases lack the latter bound.
    def sweep(rows, raw):
        d, end, orig, _, stats, left = score(rows, raw)
        logits = raw[3]
        lower = np.where(np.arange(1, 5) < d[:, None], logits, -np.inf).max(1)
        upper = np.column_stack([logits, np.full(len(rows), np.inf)])[np.arange(len(rows)), d - 1]
        valid = stats["accepted"] & stats["state"] & stats["route"]
        correct = valid[:, None] & (threshold > lower[:, None]) & (threshold <= upper[:, None])
        assert np.array_equal(correct[:, threshold.searchsorted(0)], orig)
        return d, end, correct, left, lower

    d, end, ok, left, lower = sweep(ex[:, 0], arrays[0])
    e, other, new, _, _ = sweep(ex[:, 1], arrays[1])
    changed = ((e != d) | (np.linalg.norm(end - other, axis=1) > 0.02)) & (e <= 4)
    retained = left[:, None] & ok
    keep = retained.sum(0)
    return (
        (ok[d <= 4].sum(0) * 100 >= 90 * (d <= 4).sum())
        & (new[changed].sum(0) * 100 >= 80 * changed.sum())
        & (keep > 0)
        & ((retained & new).sum(0) * 100 >= 99 * keep)
        & ((lower[d == 5, None] >= threshold).sum(0) * 100 <= 2 * (d == 5).sum())
    )


def check_outputs(name, final, model, banks, dev):
    assert final["memory"][0] == final["memory"][2] != final["memory"][1]
    replay = sh.evaluate(model.eval(), (torch.from_numpy(banks), None, torch.from_numpy(dev)), True)
    outputs = []
    for i, raw in enumerate(final["outputs"]):
        batch = []
        for j, (s, dims) in enumerate(zip(raw, [(2,), (4, 2), (4, 2), (4,), ()], strict=True)):
            val = decode(s, (768, *dims))
            np.testing.assert_allclose(
                val, decode(replay["outputs"][i][j], val.shape), atol=2e-4, rtol=2e-5
            )
            batch.append(val)
        outputs.append(batch)
    twin = decode(final["twin_logits"], (768,))
    np.testing.assert_allclose(twin, decode(replay["twin_logits"], (768,)), atol=2e-4, rtol=2e-5)
    sweep = name in sh.cells.ARMS
    if sweep:
        threshold = np.unique(np.r_[outputs[0][3].ravel(), outputs[1][3].ravel(), 0.0, np.inf])
        possible = np.ones(threshold.shape, bool)
    for v, key in enumerate(runner.VIEWS):
        take = np.repeat(np.arange(64) % 2 == v, 12)
        ex = dev[v::2].transpose(0, 2, 1, 3).reshape(-1, 3, 23)
        arrays = [[t[take] for t in batch] for batch in outputs]
        report = check_view(ex, arrays, twin[take])
        assert report == final[key] == replay[key]
        assert gate(report) == sh.passes(report)
        if sweep:
            passed = feasible(ex, arrays, threshold)
            assert passed[threshold.searchsorted(0)] == gate(report)
            possible &= passed
        fixed = [public_goal(ex[:, i], row) for i, row in enumerate(arrays)]
        post = check_view(ex, fixed, twin[take])
        if name == "indexed":
            assert report == post
            d, _, ok, *_ = score(ex[:, 0], arrays[0])
            missed = ((d <= 4) & ~ok).reshape(32, 12).sum(1)
            print("indexed misses by parent", [(j, int(n)) for j, n in enumerate(missed) if n])
            bad = (banks[v::2, 0, :2, 34, 2] > 1e-8).any(1)
            assert not (missed[~bad] > 0).any()

        def fmt(m):
            return (
                " ".join(str(m[k][0]) for k in ("shallow", "changed", "premature"))
                + " {}/{}".format(*m["retained"])
                + (" pass" if gate(m) else " fail")
            )

        a = score(ex[:, 0], arrays[0])
        b = score(ex[:, 0], fixed[0])
        censored = a[0] == 5
        old = (a[3] < 5) & censored
        new = (b[3] < 5) & censored
        print(
            name,
            key,
            fmt(report),
            "goal",
            fmt(post),
            "rescued/new",
            int((old & ~new).sum()),
            int((new & ~old).sum()),
        )

    if sweep:
        print(name, "constant threshold possible", bool(possible.any()))


def check_support(banks):
    # Recompute the profile residual from serialized, rounded support and fits.
    rows = banks.astype(np.float64).reshape(-1, 35, 4)
    packed = rows[:, 32:].reshape(-1, 12)
    c, s, a, b = packed[:, :4].T[:, :, None]
    pairs = rows[:, :32].reshape(-1, 64, 2)
    u, v = pairs.transpose(2, 0, 1)
    y = c * v - s * u
    x = c * u + s * v - b * y**3
    inverse = np.stack((x, y - a * x**2), axis=2).reshape(-1, 32, 2, 2)
    design = np.concatenate((inverse[:, :, 0], np.ones((len(rows), 32, 1))), axis=2)
    coeff = packed[:, 4:10].reshape(-1, 3, 2)
    residual = design @ coeff - inverse[:, :, 1]
    np.testing.assert_allclose((residual**2).sum((1, 2)), packed[:, 10], rtol=5e-5, atol=1e-8)
    np.testing.assert_allclose(
        np.linalg.pinv(design) @ inverse[:, :, 1], coeff, rtol=2e-5, atol=2e-6
    )


def audit(r):
    assert r["outcome"] == "DIAGNOSTIC" and r["complete"] and r["wall_s"] < 1260
    assert set(r["arms"]) == set(sh.cells.ARMS)
    dev = decode(r["dev_f32"], (64, 3, 12, 23))
    banks = decode(r["dev_banks_f32"], (64, 2, 4, 35, 4))
    assert np.array_equal(dev[:, 0, :, :10], dev[:, 1, :, :10])
    assert (np.any(banks[:, 0] != banks[:, 1], axis=(2, 3)).sum(1) == 1).all()
    check_support(banks)
    check_outputs("indexed", r["indexed"], runner.Indexed(), banks, dev)
    for name, row in r["arms"].items():
        assert (
            max(row["charged_s"], row["projected_s"]) <= 180 and row["peak_bytes"] <= 16 * 1024**3
        )
        trace = np.array(row["loss_trace"])
        assert trace.shape == (5000, 6) and np.isfinite(trace).all()
        checks = row["checkpoints"]
        assert [x["step"] for x in checks] == [500, 1500, 3500, 5000]
        for c in checks:
            assert c["hits"] == sum(c["metrics"][v]["shallow"][0] for v in runner.VIEWS)
        chosen = max(checks[-2:], key=lambda c: c["hits"])
        assert row["selected"] == chosen["step"]
        final = row["final"]
        assert final["memory"][0] == final["memory"][2] != final["memory"][1]
        model = runner.Model(name)
        assert runner.work(model) == r["inventory"][name]
        assert set(model.state_dict()) == set(row["state"])
        model.load_state_dict(
            {
                k: torch.from_numpy(decode(row["state"][k], v.shape))
                for k, v in model.state_dict().items()
            }
        )
        assert sh.array_hash(model) == row["weights_sha256"]
        assert runner.diagnose(final, dev) == chosen["first"]
        assert all(final[v] == chosen["metrics"][v] for v in runner.VIEWS)
        assert not all(gate(final[v]) for v in runner.VIEWS)
        check_outputs(name, final, model, banks, dev)
        if name != "direct":
            model.no_correction = True
            off = row["without_correction"]
            assert off["memory"] == final["memory"]
            check_outputs(name + "-off", off, model, banks, dev)
    sh.matched(r["inventory"])
    assert sh.decide(r["arms"]) == r["decision"] == {"disposition": "STOP", "passed": []}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    audit(receipt())
