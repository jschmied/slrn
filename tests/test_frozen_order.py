"""Small independent CPU fixtures for the focal query order diagnostic."""

import base64
import json
import subprocess
import sys
from random import getstate
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data.synthetic import QUERY, WRITE
from eval import frozen_order as order
from eval import wide_screen
from slrn.wide_run import PAIRS


def _check():
    pass


@pytest.fixture
def toy(monkeypatch):
    monkeypatch.setattr(order, "_COUNT", 8)
    monkeypatch.setattr(order, "_SEED", 9001)
    monkeypatch.setattr(order, "_DRAWS", 201)


def test_constants():
    assert (order._COUNT, order._SEED, order._DRAWS, order._BOOT) == (1024, 194, 10000, 3663)
    assert set(order._PAIRS) == set(PAIRS.values())


def test_matched_public_layouts(toy):
    before = getstate()
    layouts = [order._layout(i) for i in range(32)]
    assert getstate() == before
    assert [x["rank"] for x in layouts] == list(range(1, 33))
    offsets = (
        (4, 8, 12, 16, 20, 24, 28),
        (-28, -24, -20, -16, -12, -8, -4),
        tuple(range(-69, -62)),
    )
    for i, x in enumerate(layouts):
        assert x == order._layout(i)
        t = x["time"]
        assert 256 <= t <= 440
        assert all(129 <= t - p <= 252 for p, _, _ in x["writes"])
        assert all(197 <= t - p <= 227 for p in x["companions"])
        assert len(set(x["companions"])) == 7
        focal, key, target = x["writes"][i]
        assert focal not in x["companions"]
        for version, ds in zip(("first", "nearby", "distant"), offsets, strict=True):
            s = order._sample(x, version)
            assert len(s.kind) == 512
            assert [
                (int(p), int(s.key[p]), int(s.value[p]))
                for p in (s.kind == WRITE).nonzero().flatten()
            ] == [tuple(w) for w in x["writes"]]
            assert int(s.key[t]) == key and int(s.targets[t]) == target
            q = s.queries[0 if version == "first" else -1]
            assert (q.position, q.write_position, q.lag, q.intervening_writes) == (
                t,
                focal,
                t - focal,
                31 - i,
            )
            assert [(r.position - t, r.write_position) for r in s.queries if r != q] == list(
                zip(ds, x["companions"], strict=True)
            )
    bad = dict(layouts[0], target=layouts[0]["target"] ^ 1)
    with pytest.raises(ValueError):
        order._sample(bad, "first")


class _Toy(torch.nn.Module):
    """Answer from public writes. A query four positions earlier can spoil the answer."""

    device = torch.device("cpu")

    def __init__(self, sensitive):
        super().__init__()
        self.sensitive = sensitive
        self.calls = 0

    def forward(self, *, kind, key, value, lag, traces, memory_off):
        assert not memory_off and not torch.is_grad_enabled()
        self.calls += 1
        n = len(kind)
        logits = torch.zeros(n, 512, 256)
        memory = torch.zeros(n, 4095, dtype=torch.long)
        r, p = (kind == WRITE).nonzero(as_tuple=True)
        memory[r, key[r, p]] = value[r, p]
        r, t = (kind == QUERY).nonzero(as_tuple=True)
        labels = memory[r, key[r, t]]
        if self.sensitive:
            labels = (labels + (kind[r, t - 4] == QUERY).long()) % 256
        logits[r, t, labels] = 3.0
        cache = []
        for i in (1, 2):
            matrix = torch.full((n, 32, 16), float(i))
            traces.append(SimpleNamespace(states=matrix[:, None].expand(-1, 512, -1, -1)))
            cache.append(SimpleNamespace(state=matrix))
        return logits, cache


@pytest.fixture
def evidence(toy, tmp_path, monkeypatch):
    arms = {name: _Toy(name == order._PAIRS[0][0]) for name in order._NAMES}
    monkeypatch.setattr(wide_screen, "_wrap", lambda models, check: models)
    (tmp_path / "attempt.json").write_text("{}")
    (tmp_path / "unrelated.json").write_text("unchanged")
    report = order.evaluate(arms, tmp_path, _check)
    assert (tmp_path / "unrelated.json").read_text() == "unchanged"
    assert all(m.calls == 3 and not m._forward_pre_hooks for m in arms.values())
    return tmp_path, report


def test_rebuild_and_paired_signs(evidence):
    folder, report = evidence
    assert report["valid"] is True
    assert report["histories"] == 8
    test, ref = order._PAIRS[0]
    model = report["models"][test]
    assert model["versions"]["first"]["correct"] == 8
    assert model["versions"]["nearby"]["correct"] == 0
    assert model["versions"]["distant"]["correct"] == 8
    assert model["lost"] == 8 and model["gained"] == 0
    pair = report["contrasts"][f"{test}_vs_{ref}"]
    assert pair["difference_pp"] == -100
    assert pair["difference_nats"] == pytest.approx(3.0)
    assert report["average"]["ci95_pp"] == pytest.approx([-100 / 3] * 2)
    assert report["average"]["ci95_nats"] == pytest.approx([1.0] * 2)
    script = """
import sys,json
sys.modules["torch"]=None
from eval import frozen_order as order
order._COUNT,order._SEED,order._DRAWS=8,9001,201
r=json.load(sys.stdin)
assert order.validate(sys.argv[1],r,lambda:None)==r
"""
    subprocess.run(
        [sys.executable, "-c", script, str(folder)], input=json.dumps(report), text=True, check=True
    )
    report["average"]["difference_pp"] = 0
    with pytest.raises(ValueError, match="unmatched frozen"):
        order.validate(folder, report, _check)


def test_reject_corrupt_evidence(evidence):
    folder, report = evidence
    path = folder / "order.jsonl"
    raw = path.read_bytes()
    line, rest = raw.split(b"\n", 1)
    for damaged in (rest, raw + line + b"\n", raw[:-1]):
        path.write_bytes(damaged)
        with pytest.raises(ValueError):
            order.validate(folder, report, _check)
    for field in ("rank", "rejections", "lag", "time", "target"):
        row = json.loads(line)
        row["layout"][field] += 1
        path.write_bytes(order._json(row) + b"\n" + rest)
        with pytest.raises(ValueError, match="layout"):
            order.validate(folder, report, _check)
    for block in (0, 1):
        row = json.loads(line)
        row["models"][order._NAMES[-1]]["nearby"]["matrices"][block] = "0" * 64
        path.write_bytes(order._json(row) + b"\n" + rest)
        with pytest.raises(ValueError, match="matrix"):
            order.validate(folder, report, _check)


def test_negative_control_checks_prediction_and_logit_bound(evidence):
    folder, _ = evidence
    row = json.loads((folder / "order.jsonl").read_bytes().splitlines()[0])
    views = row["models"][order._NAMES[0]]

    def vector(a, b):
        values = np.zeros(256, dtype="<f4")
        values[:2] = [a, b]
        return base64.b64encode(values.tobytes()).decode()

    views["first"]["logits"] = vector(1e-6, 0)
    views["distant"]["logits"] = vector(2e-6, 0)
    order._observations(row, row["layout"])
    for a, b in [(0, 1e-6), (2e-5, 0), (np.nan, 0)]:
        views["distant"]["logits"] = vector(a, b)
        with pytest.raises(ValueError):
            order._observations(row, row["layout"])


def test_shared_draws_include_the_equal_mean(toy):
    rng = np.random.default_rng(42)
    hits = rng.integers(2, size=(8, 6, 3))
    nll = rng.random((8, 6, 3))
    records = np.concatenate([hits, nll, np.zeros((8, 6, 1))], axis=2)
    result = order._summary(order._layouts(_check), records, "fixture", _check)
    draws = np.random.Generator(np.random.PCG64(3663)).integers(8, size=(201, 8))
    for raw, scale, key in [(hits, 100, "ci95_pp"), (nll, 1, "ci95_nats")]:
        within = scale * (raw[:, :, 1] - raw[:, :, 0])
        delta = within[:, ::2] - within[:, 1::2]
        boot = delta[draws].mean(axis=1)
        for i, (test, ref) in enumerate(order._PAIRS):
            pair = result["contrasts"][f"{test}_vs_{ref}"]
            assert pair[key] == pytest.approx(np.percentile(boot[:, i], [2.5, 97.5]))
        assert result["average"][key] == pytest.approx(
            np.percentile(boot.mean(axis=1), [2.5, 97.5])
        )
