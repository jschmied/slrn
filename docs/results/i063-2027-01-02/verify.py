"""Audit archived selected predictions and weights without training or drawing seeds."""

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from slrn import ig_curriculum as runner
from slrn import ig_shallow as sh

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"


def decode(s, shape):
    a = np.frombuffer(base64.b64decode(s, validate=True), dtype="<f4").reshape(shape)
    assert np.isfinite(a).all()
    return a.copy()


def receipt():
    raw = gzip.decompress((HERE / "curriculum.json.gz").read_bytes())
    assert (
        sha256(raw).hexdigest()
        == "9f976bcb496483c605283f2b7e2eecaa7b753817fbb8a6798bfaa0bdf63b5dc1"
    )
    r = json.loads(raw)
    assert (r["seed"], r["mode"], r["study"]) == (891898, "formal", "ig-curriculum")
    assert sh.fs.sha(SRC / "ig_curriculum.py") == r["source_sha256"]
    assert sh.fs.sha(SRC / "frozen_study.py") == r["helper_sha256"]
    for k, h in r["pins"].items():
        assert sh.fs.sha(SRC / k) == h
    return r


def transitions(ex, raw, banks):
    hit = ex[:, 22] <= 4
    x = ex[hit]
    z, pred, logits = [t[hit] for t in raw[:3]]
    target = x[:, 10:18].reshape(-1, 4, 2)
    right = logits.argmax(-1) == x[:, 18:22]
    dist = np.linalg.norm(pred - target, axis=-1)
    start = np.linalg.norm(z - x[:, :2], axis=1)
    active = np.arange(4) < x[:, 22, None]
    route = right[:, 0]
    # Fit only the public 32 support pairs for each record.
    design = np.concatenate((banks[:, :, :, :2], np.ones((*banks.shape[:-1], 1))), -1)
    coeff = np.linalg.pinv(design) @ banks[:, :, :, 2:]
    mats = coeff.repeat(12, axis=0)[hit]
    pairs = np.einsum("ni,nkij->nkj", np.c_[x[:, :2], np.ones(len(x))], mats)
    weights = logits[:, 0].astype(float)
    weights = np.exp(weights - weights.max(1, keepdims=True))
    weights /= weights.sum(1, keepdims=True)
    soft = (weights[:, :, None] * pairs).sum(1)
    hard = pairs[np.arange(len(x)), weights.argmax(1)]
    affine = [np.linalg.norm(y - target[:, 0], axis=1) for y in (soft, hard)]
    on_route = dist[route, 0]
    print(
        "counts",
        active.sum(0),
        "medians",
        np.round(
            [np.median(start)] + [np.median(d[a]) for d, a in zip(dist.T, active.T, strict=True)], 5
        ),
        "depth4 only",
        np.round(np.median(dist[x[:, 22] == 4], axis=0), 4),
        "route",
        route.sum(),
        "conditional",
        round(float(np.median(on_route)), 5),
        "initial/first",
        int((start <= 0.02).sum()),
        int((dist[:, 0] <= 0.02).sum()),
        "affine soft/hard",
        [(round(float(np.median(a)), 5), int((a <= 0.02).sum())) for a in affine],
    )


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
    return d, end, solved, fire, stats, untouched, right[:, 0], dist[:, 0]


def check_view(ex, arrays, twin):
    a, b, c = [score(ex[:, i], row) for i, row in enumerate(arrays)]
    d, end, ok, fire, stats, left, _, _ = a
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


def audit(r):
    assert r["outcome"] == "DIAGNOSTIC" and r["complete"] and r["wall_s"] < 1260
    assert set(r["arms"]) == set(sh.cells.ARMS)
    dev = decode(r["dev_f32"], (64, 3, 12, 23))
    banks = decode(r["dev_banks_f32"], (64, 2, 4, 32, 4))
    assert np.array_equal(dev[:, 0, :, :10], dev[:, 1, :, :10])
    assert (np.any(banks[:, 0] != banks[:, 1], axis=(2, 3)).sum(1) == 1).all()
    for name, row in r["arms"].items():
        assert (
            max(row["charged_s"], row["projected_s"]) <= 180 and row["peak_bytes"] <= 16 * 1024**3
        )
        trace = np.array(row["loss_trace"])
        assert trace.shape == (9000, 6) and np.isfinite(trace).all()
        checks = row["checkpoints"]
        assert [x["step"] for x in checks] == [1000, 3000, 6000, 9000]
        for c in checks:
            assert c["hits"] == sum(c["metrics"][v]["shallow"][0] for v in runner.VIEWS)
        chosen = max(checks[-2:], key=lambda c: c["hits"])
        assert row["selected"] == chosen["step"]
        final = row["final"]
        assert final["memory"][0] == final["memory"][2] != final["memory"][1]
        model = runner.Model(name)
        assert sh.inventory(model) == r["inventory"][name]
        assert set(model.state_dict()) == set(row["state"])
        model.load_state_dict(
            {
                k: torch.from_numpy(decode(row["state"][k], v.shape))
                for k, v in model.state_dict().items()
            }
        )
        assert sh.array_hash(model) == row["weights_sha256"]
        replay = sh.evaluate(
            model.eval(), (torch.from_numpy(banks), None, torch.from_numpy(dev)), True
        )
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
        np.testing.assert_allclose(
            twin, decode(replay["twin_logits"], (768,)), atol=2e-4, rtol=2e-5
        )
        assert runner.diagnose(final, dev) == chosen["first"]
        for v, key in enumerate(runner.VIEWS):
            take = np.repeat(np.arange(64) % 2 == v, 12)
            ex = dev[v::2].transpose(0, 2, 1, 3).reshape(-1, 3, 23)
            arrays = [[t[take] for t in batch] for batch in outputs]
            report = check_view(ex, arrays, twin[take])
            assert report == final[key] == chosen["metrics"][key] == replay[key]
            assert report["shallow"][0] < 0.90 * report["shallow"][1] and not sh.passes(report)
            print(name, key, end=" ")
            transitions(ex[:, 0], arrays[0], banks[v::2, 0, :2])
    sh.matched(r["inventory"])
    assert sh.decide(r["arms"]) == r["decision"] == {"disposition": "STOP", "passed": []}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    audit(receipt())
