"""Audit archived selected predictions and weights without training or drawing seeds."""

import base64
import gzip
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from slrn import ig_blind as runner
from slrn import ig_shallow as sh

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "slrn"


def decode(s, shape):
    a = np.frombuffer(base64.b64decode(s, validate=True), dtype="<f4").reshape(shape)
    assert np.isfinite(a).all()
    return a.copy()


def receipt():
    raw = gzip.decompress((HERE / "blind.json.gz").read_bytes())
    assert (
        sha256(raw).hexdigest()
        == "8f842029d257acc93af386902e5a5cf4e5188d24339375a2e9fa0942decddd16"
    )
    r = json.loads(raw)
    assert (r["seed"], r["mode"], r["study"]) == (891900, "formal", "ig-blind")
    assert sh.fs.sha(SRC / "ig_blind.py") == r["source_sha256"]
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


def check_outputs(name, final, model, banks, dev, paired=None):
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
    for v, key in enumerate(runner.VIEWS):
        take = np.repeat(np.arange(64) % 2 == v, 12)
        ex = dev[v::2].transpose(0, 2, 1, 3).reshape(-1, 3, 23)
        arrays = [[t[take] for t in batch] for batch in outputs]
        report = check_view(ex, arrays, twin[take])
        assert report == final[key] == replay[key]
        assert gate(report) == sh.passes(report)
        fixed = [public_goal(ex[:, i], row) for i, row in enumerate(arrays)]
        post = check_view(ex, fixed, twin[take])
        if name == "indexed":
            assert report == post
        else:
            assert paired[key] == post
        original = ex[:, 0]
        d, _, solved, _, _stats, _ = score(original, arrays[0])
        hit = d <= 4
        err = np.linalg.norm(arrays[0][1] - original[:, 10:18].reshape(-1, 4, 2), axis=2)
        active = hit[:, None] & (np.arange(4) < d[:, None])
        fail = (err > 0.02) & active
        first = np.bincount(fail[fail.any(1)].argmax(1), minlength=4)
        assert int(first.sum()) == 256 - report["diagnostics"]["state"][0]
        print(
            name,
            key,
            "shallow,changed,premature",
            *[report[k][0] for k in ("shallow", "changed", "premature")],
            "goal",
            *[post[k][0] for k in ("shallow", "changed", "premature")],
            "first state miss",
            first,
            "median1",
            round(float(np.median(err[hit, 0])), 5),
            "parents missed",
            int(((hit & ~solved).reshape(32, 12).any(1)).sum()),
        )


def check_support(banks):
    # Refit the 32 public pairs in each archived record, including edits.
    for slot in banks.reshape(-1, 38, 4):
        fit = runner.regression.fit_record(slot[:32])
        np.testing.assert_array_equal(slot[32:], fit)
    z = banks[:, :, :, 32:].reshape(-1, 24)
    assert np.all((z >= 0) & (z < 2**24) & (z == np.floor(z)))
    # Decode independently of torch bit shifts.
    digits = ((z[:, :21, None].astype(np.int64) // [1, 256, 65536]) % 256).reshape(-1, 63) - 128
    degree = np.repeat(np.arange(7), np.arange(1, 8))
    coeff = digits[:, :56].reshape(-1, 28, 2) * (
        2.0 ** (digits[:, 56:][:, degree, None] / 4.0) / 127.0
    )
    np.testing.assert_allclose(runner.unpack(torch.from_numpy(z)).numpy(), coeff, rtol=2e-6)


def audit(r):
    assert r["outcome"] == "DIAGNOSTIC" and r["complete"] and r["wall_s"] < 1260
    assert set(r["arms"]) == set(sh.cells.ARMS)
    dev = decode(r["dev_f32"], (64, 3, 12, 23))
    banks = decode(r["dev_banks_f32"], (64, 2, 4, 38, 4))
    assert np.array_equal(dev[:, 0, :, :10], dev[:, 1, :, :10])
    assert (np.any(banks[:, 0] != banks[:, 1], axis=(2, 3)).sum(1) == 1).all()
    check_support(banks)
    assert runner.unpacked_control(banks, dev) == r["unpacked_indexed"]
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
        check_outputs(name, final, model, banks, dev, row["public_goal"])
        if name != "direct":
            model.no_correction = True
            off = row["without_correction"]
            assert off["memory"] == final["memory"]
            check_outputs(
                name + "-off", off, model, banks, dev, row["without_correction_public_goal"]
            )
    sh.matched(r["inventory"])
    assert sh.decide(r["arms"]) == r["decision"] == {"disposition": "STOP", "passed": []}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(1)
    audit(receipt())
