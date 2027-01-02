"""Audit archived selected predictions and weights without training or drawing seeds."""

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from slrn import ig_shallow as sh

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"


def decode(s, shape):
    a = np.frombuffer(base64.b64decode(s, validate=True), dtype="<f4").reshape(shape)
    assert np.isfinite(a).all()
    return a.copy()


def receipt(file, seed, digest):
    b = gzip.decompress((HERE / file).read_bytes())
    assert sha256(b).hexdigest() == digest
    r = json.loads(b)
    assert r["seed"] == seed and r["mode"] == "formal" and r["study"] == "ig-shallow"
    source = (
        (SRC / "ig_shallow.py").read_bytes().replace(b"SEED = 891897", f"SEED = {seed}".encode())
    )
    assert sha256(source).hexdigest() == r["source_sha256"]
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
    return d, end, solved, fire, stats, untouched, right[:, 0], dist[:, 0]


def check_view(ex, arrays, twin):
    a, b, c = [score(ex[:, i], row) for i, row in enumerate(arrays)]
    d, end, ok, fire, stats, left, route1, error1 = a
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
    return report, [
        int(route1[hit].sum()),
        int((error1[hit] <= 0.02).sum()),
        round(float(np.median(error1[hit])), 4),
        int((stats["state"] & hit).sum()),
    ]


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
        assert trace.shape == (1000, 4) and np.isfinite(trace).all()
        checks = row["checkpoints"]
        assert [(x["step"], x["hits"]) for x in checks] == [(500, 0), (1000, 0)]
        assert row["selected"] == 500
        final = row["final"]
        assert final["memory"][0] == final["memory"][2] != final["memory"][1]
        model = sh.cells.Model(name)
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
        info = []
        for v, key in enumerate(["identity", "hidden"]):
            take = np.repeat(np.arange(64) % 2 == v, 12)
            ex = dev[v::2].transpose(0, 2, 1, 3).reshape(-1, 3, 23)
            report, diag = check_view(
                ex, [[t[take] for t in batch] for batch in outputs], twin[take]
            )
            assert report == final[key] == checks[0]["metrics"][key] == replay[key]
            assert report["shallow"] == checks[1]["metrics"][key]["shallow"] == [0, 256]
            assert report["changed"][0] == 0 and report["retained"] == [0, 0]
            info.append(diag)
        print(
            name,
            info,
            round(row["charged_s"], 2),
            round(row["step_s"] * 1000, 2),
            trace[-100:].mean(0).round(5),
            round(float((trace[:, 3] > 1).mean()), 3),
        )
    sh.matched(r["inventory"])
    assert r["decision"] == {"disposition": "STOP", "passed": []}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    killed = receipt(
        "killed.json.gz", 891894, "dd0c44bc1cda46b69825fdad381e39b7e66d4e730a6eb6f7245206b4058e9ce0"
    )
    assert killed["outcome"] == "INCOMPLETE" and not killed["complete"]
    assert len(killed["arms"]) == 3 and all(not x["checkpoints"] for x in killed["arms"].values())
    audit(
        receipt(
            "shallow.json.gz",
            891897,
            "4c9b71bf838955203875178d5c85db971bc057e257f1f79f171cf7aa484b334f",
        )
    )
