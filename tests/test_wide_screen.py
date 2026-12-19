"""Hand-built CPU events and deterministic fixture arms. No study samples or fits."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data import manifests, synthetic
from eval import wide_screen as wide
from slrn.sweep_config import NAMESPACE
from slrn.wide_run import PAIRS, SPECS

_PAIRS = {str(i): (f"Delta-b10-wide{i}", f"M0-wide{i}") for i in (25, 26, 27)}


def _cases():
    for i in range(wide._COUNT):
        writes = {j: (j + 1, 10 * i + j) for j in range(32)}
        selected = [0, 1, 2, 3, 16, 17, 18, 19] if i % 2 else [0, 1, 16, 17, 18, 19, 20, 21]
        queries = {160 + j: k for j, k in enumerate(selected)}
        x = synthetic._events(512, writes, queries, "far")
        case = manifests._id(wide._DATA, "screening", "A1", 32, "far", i)
        yield manifests.Case(case, x, source="A1", phase="screening")


class _Fixture(torch.nn.Module):
    """Predict the bound byte or its successor from the public input alone."""

    task, permutation = "A-K", "P1"
    leak = False
    tie = False

    def __init__(self, spec):
        super().__init__()
        self.name = spec.name
        self.variant = f"{NAMESPACE}/{spec.name}"
        self.register_parameter("dummy", torch.nn.Parameter(torch.zeros(())))
        self.blocks = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        for b in self.blocks:
            b.memory = SimpleNamespace(state_shape=(32, 16))
            if spec.calibrated:
                b.memory.W_beta = SimpleNamespace(bias=True)
                b.register_buffer("read_gain", torch.ones(()))
        self.perfect = (spec.family == "delta") != (spec.seed == 26)
        self.calls = []
        self.eval()

    def forward(self, *, kind, key, value, lag, memory_off=False, valid=None, cache=None):
        assert not self.training and not torch.is_grad_enabled()
        logits = torch.zeros(*kind.shape, 256)
        if valid is not None:
            assert not valid.any()
            return logits, cache
        self.calls.append((memory_off, value.clone()))
        n = len(kind)
        if not memory_off or self.leak:
            idx = (kind == synthetic.QUERY).nonzero(as_tuple=True)
            answer = value[idx[0], key[idx] - 1]
            pred = (answer + int(not self.perfect)) % 256
            logits[*idx, pred] = 4.0
            if self.tie:
                logits[*idx, (pred + 1) % 256] = 4.0
        kv = SimpleNamespace(
            keys=torch.zeros(n, 2, 32, 64),
            values=torch.zeros(n, 2, 32, 64),
            positions=torch.arange(480, 512).expand(n, -1),
        )
        block = SimpleNamespace(kv=kv, state=torch.zeros(n, 32, 16), memory_off=memory_off)
        return logits, [block, block]


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(wide, "_COUNT", 8)
    monkeypatch.setattr(wide, "_DATA", 9999)
    monkeypatch.setattr(wide, "_DRAWS", 211)
    monkeypatch.setattr(wide, "_cases", _cases)
    arms = {s.name: _Fixture(s) for s in SPECS}
    with TemporaryDirectory(dir=Path.cwd()) as temp:
        folder = Path(temp)
        (folder / "attempt.json").write_text("{}")
        yield folder, arms


def test_freeze():
    assert set(_PAIRS.values()) == set(PAIRS.values())
    assert (wide._COUNT, wide._DATA, wide._DRAWS, wide._SLOT_SEED, wide._BOOT_SEED) == (
        1000,
        192,
        10000,
        3644,
        3645,
    )
    assert np.bincount(wide._slots()).tolist() == [125] * 8


def test_paired_random_edit_and_rebuild(setup):
    folder, arms = setup
    result = wide.evaluate(arms, folder, _PAIRS, lambda: None)
    assert result["valid"] is True
    assert result["namespace"] == NAMESPACE
    assert wide.inventory(arms) == set(result["files_sha256"]) == {"paired.jsonl"}
    rows = [json.loads(line) for line in (folder / "paired.jsonl").read_text().splitlines()]
    slots = np.random.Generator(np.random.PCG64(3644)).permutation(np.arange(8))
    assert [r["slot"] for r in rows] == (slots + 1).tolist()
    for arm in arms.values():
        assert [x[0] for x in arm.calls] == [False, False, True, True]
        for j in (0, 2):
            old, new = [x[1] for x in arm.calls[j : j + 2]]
            for i, (r, c) in enumerate(zip(rows, _cases(), strict=True)):
                q = c.sample.queries[slots[i]]
                assert r["query"] == q.position
                assert (old[i] != new[i]).nonzero().flatten().tolist() == [q.write_position]
                assert new[i, q.write_position] == int(c.sample.targets[q.position]) ^ (1 + i)
        summary = result["models"][arm.name]
        assert summary["first_half_accuracy"]["count"] == 24
        assert summary["accuracy"]["correct"] == 64 * arm.perfect
        assert summary["joint_switch"]["correct"] == 8 * arm.perfect
        assert summary["slot_nll"] == pytest.approx([summary["nll"]] * 8)
    assert result["contrasts"]["25"]["accuracy"]["gained"] == 64
    assert result["contrasts"]["26"]["joint_switch"]["lost"] == 8
    for metric in wide._RATES:
        assert result["average"][metric]["ci95_pp"] == pytest.approx([100 / 3] * 2)
    assert result["average"]["slot_8_nll"]["difference_nats"] == pytest.approx(-4 / 3)
    (folder / "candidate.json").write_text("{}")
    assert wide.validate(folder, result, _PAIRS, lambda: None) == result
    (folder / "report.json").write_text("{}")
    script = """
import sys,json
assert 'torch' not in sys.modules
sys.modules['torch'] = None
from eval import wide_screen as w
w._COUNT,w._DATA,w._DRAWS = 8,9999,211
report,pairs = json.load(sys.stdin)
assert w.validate(sys.argv[1], report, {k:tuple(v) for k,v in pairs.items()}, lambda:None)==report
assert sys.modules['torch'] is None
"""
    subprocess.run(
        [sys.executable, "-c", script, str(folder)],
        input=json.dumps([result, _PAIRS]),
        text=True,
        check=True,
    )
    result["average"]["accuracy"]["ci95_pp"][0] += 1
    with pytest.raises(ValueError, match="unmatched wide screen"):
        wide.validate(folder, result, _PAIRS, lambda: None)


def test_ties_do_not_switch(setup):
    folder, arms = setup
    test = _PAIRS["25"][0]
    arms[test].tie = True
    report = wide.evaluate(arms, folder, _PAIRS, lambda: None)
    assert report["models"][test]["accuracy"]["correct"] == 64
    assert report["models"][test]["joint_switch"]["correct"] == 0


def test_leakage_and_guard_fail_closed(setup):
    folder, arms = setup

    def stop():
        raise RuntimeError("guard")

    with pytest.raises(RuntimeError, match="guard"):
        wide.evaluate(arms, folder, _PAIRS, stop)
    arms[_PAIRS["25"][0]].leak = True
    with pytest.raises(ValueError, match="leakage"):
        wide.evaluate(arms, folder, _PAIRS, lambda: None)
    with pytest.raises(ValueError, match="fresh stage"):
        wide.evaluate(arms, folder, _PAIRS, lambda: None)


def test_reject_tampering(setup):
    folder, arms = setup
    result = wide.evaluate(arms, folder, _PAIRS, lambda: None)
    path = folder / "paired.jsonl"
    original = path.read_bytes()
    first, rest = original.split(b"\n", 1)
    for field in (
        "case_id",
        "replacement",
        "slot",
        "target_write",
        "fingerprint",
        "leakage",
        "nll",
        "rank",
        "arms",
    ):
        r = json.loads(first)
        s = r["scores"][_PAIRS["25"][0]]
        if field == "rank":
            s["new"]["rank"] = 2
        elif field == "nll":
            s["nll"][r["slot"] - 1] += 1
        elif field == "leakage":
            s["leakage"] = 1.0
        elif field == "arms":
            r["scores"].pop(_PAIRS["26"][0])
        else:
            r[field] = None
        path.write_bytes(wide._json(r) + b"\n" + rest)
        with pytest.raises(ValueError):
            wide.validate(folder, result, _PAIRS, lambda: None)
    for data in (rest, original + first + b"\n", original[:-2]):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            wide.validate(folder, result, _PAIRS, lambda: None)
    path.write_bytes(original)
    (folder / "attempt.json").write_text('{"changed":true}')
    with pytest.raises(ValueError):
        wide.validate(folder, result, _PAIRS, lambda: None)


def test_shared_draws_ratio_of_sums_and_equal_pair_average(setup):
    rng = np.random.default_rng(42)
    older = np.arange(8)[None, :] <= np.arange(8)[:, None]
    arrays = {}
    for pair in _PAIRS.values():
        for name in pair:
            hits = rng.integers(2, size=(8, 8))
            arrays[name] = wide._arrays([(x, x[0], x + 1.0, 0.0) for x in hits], older)[1]
    result, avg = wide._effects(arrays, older, _PAIRS, lambda: None)
    draws = np.random.Generator(np.random.PCG64(3645)).integers(8, size=(211, 8))
    estimates = []
    for label, (a, b) in _PAIRS.items():
        delta = arrays[a][0] - arrays[b][0]
        effects = 100 * (delta * older)[draws].sum((1, 2)) / older[draws].sum((1, 2))
        estimates.append(effects)
        assert result[label]["first_half_accuracy"]["ci95_pp"] == pytest.approx(
            np.percentile(effects, [2.5, 97.5])
        )
        assert result[label]["slot_3_nll"]["ci95_nats"] == pytest.approx(
            np.percentile(delta[draws, 2].mean(1), [2.5, 97.5])
        )
    expected = np.percentile(np.mean(estimates, axis=0), [2.5, 97.5])
    assert avg["first_half_accuracy"]["ci95_pp"] == pytest.approx(expected)


def test_reject_mismatched_fits_and_inventory(setup):
    folder, arms = setup
    swapped = dict(PAIRS)
    swapped[next(iter(swapped))] = (_PAIRS["25"][0], _PAIRS["26"][1])
    with pytest.raises(ValueError, match="matched"):
        wide.evaluate(arms, folder, swapped, lambda: None)
    arm = arms[_PAIRS["26"][0]]
    arm.train()
    with pytest.raises(ValueError, match="evaluation models"):
        wide.evaluate(arms, folder, PAIRS, lambda: None)
    arm.eval()
    report = wide.evaluate(arms, folder, PAIRS, lambda: None)
    (folder / "extra").touch()
    with pytest.raises(ValueError, match="inventory"):
        wide.validate(folder, report, PAIRS, lambda: None)
