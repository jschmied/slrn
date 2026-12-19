"""Small handcrafted CPU histories and untrained native models only."""

import json
from hashlib import sha256

import pytest
import torch

from data.synthetic import QUERY, TIME, WRITE, _events
from eval import aspect_diagnostics as diag
from slrn import functional_run, gain
from slrn.aspect_model import AspectModel
from slrn.c2_gain import GainModel
from slrn.delta_model import DeltaModel
from slrn.matrix_state import rmsnorm_fixed
from slrn.model import ToyModel
from slrn.train import digest


def _check():
    pass


def _sample(n, i):
    positions = [2 * j + i for j in range(n)]
    writes = {p: (i * n + j, (17 * j + i) % 256) for j, p in enumerate(positions)}
    # Interleave halves in query order.
    questions = {180 + j: positions[j // 2 + (j % 2) * (n // 2)] for j in range(8)}
    return _events(512, writes, questions, "far")


@pytest.fixture(scope="module")
def models():
    calibration = {"gains": [2.0, 2.0], "fp32_bits": ["40000000"] * 2}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.default_generator.manual_seed(43)
        arms = {
            "Delta": DeltaModel("Delta"),
            "Delta-lowbeta": AspectModel("Delta-lowbeta"),
            "M0-32x8": AspectModel("M0-32x8"),
            "C2-0": GainModel("C2-0", calibration=calibration),
            "D0": ToyModel("D0"),
            "M0": ToyModel("M0").eval(),
        }
        gain.install(arms["D0"], gain.settings("D0", init_seed=21, data_seed=22))
        for name in ("Delta", "Delta-lowbeta"):
            for block in arms[name].blocks:
                block.memory.W_beta.weight.normal_(std=0.1)
    return arms


@pytest.fixture
def audit(monkeypatch):
    # Stand in for both the ID recipe and the generator. Never open an evaluation stream.
    def key(seed, phase, name, n, split, i):
        assert (seed, phase, name, split) == (92, "screening", "A1", "far")
        return f"{1000 * n + i:08x}"

    def generate(n, *, seed, lag_bin, full_load):
        assert lag_bin == "far" and full_load
        assert n in (16, 32) and seed in (1000 * n, 1000 * n + 1)
        return _sample(n, seed % 1000)

    monkeypatch.setattr(diag, "_COUNT", 2)
    monkeypatch.setattr(diag.manifests, "_id", key)
    monkeypatch.setattr(diag.manifests, "generate_ak", generate)
    ids = "".join(
        f"{n * 1000 + i:08x}" for n in diag.manifests.AK_CELLS["A1"][0] for i in range(1000)
    )
    record = {"data_seed": 92, "ordered_ids_sha256": {"A1": sha256(ids.encode()).hexdigest()}}
    monkeypatch.setattr(functional_run, "AUDIT", digest(record))
    return record


def test_participation_is_uncentered_and_scale_invariant():
    assert diag._participation(torch.eye(4)) == 4
    x = torch.tensor([[2.0, 0.0], [-1.0, 0.0], [0.0, 3.0]])
    assert diag._participation(x) == pytest.approx(9 / 5, abs=1e-14)
    for value in (0.0, float("nan"), float("inf")):
        x[0, 0] = value
        with pytest.raises(ValueError, match="norm"):
            diag._participation(x)


@torch.no_grad()
def test_six_arms_and_subset_identity(models, audit, tmp_path):
    modes = {a: m.training for a, m in models.items()}
    report = diag.evaluate(models, tmp_path, audit, _check)
    assert not list(tmp_path.iterdir())
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    assert {a: m.training for a, m in models.items()} == modes
    assert report["rank"].keys() == models.keys()
    for arm, rank in report["rank"].items():
        assert rank["keys"] == TIME == 4095
        proxy = arm in ("D0", "C2-0")
        assert ("proxy" in rank["kind"]) == proxy
        model = models[arm]
        x = model.key.weight[:-1]
        for block, row in zip(model.blocks, rank["blocks"], strict=True):
            m = block.memory
            if arm == "C2-0":
                keys = m.project_key(x)[1].flatten(1)
            elif arm == "D0":
                keys = m.U_k2(m.U_k1(rmsnorm_fixed(x))).tanh()
            else:
                keys = m._key(x)
            assert row["width"] == (256 if proxy else 32 if arm == "M0-32x8" else 16)
            unit = torch.nn.functional.normalize(keys.double())
            eigen = torch.linalg.eigvalsh(unit.T @ unit)
            expected = eigen.sum().square() / eigen.square().sum()
            assert row["participation_rank"] == pytest.approx(float(expected), rel=1e-7)
    reversal = report["reversal"]
    expected = "".join(f"{i:08x}" for i in (16000, 16001, 32000, 32001))
    assert reversal["ordered_ids_sha256"] == sha256(expected.encode()).hexdigest()
    assert reversal["histories_per_load"] == 2
    assert reversal["m0_control"]["passed"]
    assert set(reversal["arms"]) == {"Delta", "Delta-lowbeta", "M0"}
    for arm, rows in reversal["arms"].items():
        assert [(r["n"], r["half"]) for r in rows] == [
            (n, h) for n in (16, 32) for h in ("first", "second")
        ]
        for row in rows:
            assert row["queries"] == 8
            assert (
                row["reversed"]["correct"] - row["intact"]["correct"] == row["gained"] - row["lost"]
            )
            assert (row["max_abs_logit_change"] > 1e-5) == (arm != "M0")


@pytest.mark.parametrize("arm", ["Delta", "Delta-lowbeta", "M0"])
@torch.no_grad()
def test_reversal_matches_explicit_recurrence_per_history(models, arm):
    model = models[arm]
    samples = [_sample(16, i) for i in range(2)]
    fields = {k: torch.stack([s.public()[k] for s in samples]) for k in samples[0].public()}
    intact, changed = [], []
    before = model(**fields, traces=intact)[0]
    with diag._reverse(model, 2, 16):
        after = model(**fields, traces=changed)[0]
    # All local inputs before the first read, including the first query, stay identical.
    assert torch.equal(before[:, :180], after[:, :180])
    assert torch.equal(intact[0].local, changed[0].local)
    for block, trace in zip(model.blocks, changed, strict=True):
        m = block.memory
        assert "_project" not in vars(m) and "write" not in vars(m)
        for i, s in enumerate(samples):
            state = m.initial(1)
            for p in (s.kind == WRITE).nonzero().flatten().flip(0):
                k, v = model.key(s.key[p : p + 1]), model.value(s.value[p : p + 1])
                kwargs = {} if arm == "M0" else {"state": state}
                state = state + m.write(k, v, torch.tensor([True]), **kwargs)
            torch.testing.assert_close(trace.states[i, -1], state[0], rtol=1e-5, atol=1e-6)
    assert torch.equal(before, model(**fields)[0])


def test_summary_uses_original_target_half_and_paired_hits():
    sample = _sample(16, 0)
    labels = sample.targets[sample.kind == QUERY]
    old = torch.zeros(8, 256)
    old[torch.arange(8), labels] = 2
    new = old.clone()
    new[0, 1] = 3
    old[1, 2] = 4
    first, second = diag._summary([sample], 16, old, new)
    assert (first["gained"], first["lost"], first["max_abs_logit_change"]) == (0, 1, 3)
    assert (second["gained"], second["lost"], second["max_abs_logit_change"]) == (1, 0, 4)
    assert first["intact"]["accuracy"] == second["reversed"]["accuracy"] == 1
    assert second["intact"]["accuracy"] == first["reversed"]["accuracy"] == 0.75
    assert first["intact"]["nll"] < first["reversed"]["nll"]
    assert first["difference_pp"] == -25 and second["difference_pp"] == 25
    assert first["nll_change"] > 0 > second["nll_change"]


def test_m0_control_failure_is_reported(monkeypatch):
    def altered(model, samples, n, check):
        x = torch.zeros(8, 256)
        y = x.clone()
        y[1, 3] = 1
        return x, y

    monkeypatch.setattr(diag, "_batch", altered)
    result = diag._reversal(dict.fromkeys(diag._REVERSE), {16: [_sample(16, 0)]}, {}, _check)
    control = result["m0_control"]
    assert not control["passed"] and len(control["failures"]) == 2


def test_pins_and_cleanup(models, audit, monkeypatch):
    audit["ordered_ids_sha256"]["A1"] = "0" * 64
    with pytest.raises(ValueError, match="audit"):
        diag._subset(audit, _check)
    monkeypatch.setattr(functional_run, "AUDIT", digest(audit))
    with pytest.raises(ValueError, match="identity"):
        diag._subset(audit, _check)
    model = models["Delta"]
    with pytest.raises(RuntimeError, match="interrupted"), diag._reverse(model, 2, 16):
        raise RuntimeError("interrupted")
    assert all("_project" not in vars(b.memory) for b in model.blocks)


def test_rejects_late_distractor_before_reversal(audit, monkeypatch):
    def late(n, **kwargs):
        writes = {j: (j, j) for j in range(n - 1)}
        writes[400] = (n - 1, 0)
        return _events(512, writes, {180 + j: j for j in range(8)}, "far")

    monkeypatch.setattr(diag.manifests, "generate_ak", late)
    with pytest.raises(ValueError, match="write after first query"):
        diag._subset(audit, _check)
