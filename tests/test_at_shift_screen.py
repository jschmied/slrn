"""Hand-built histories only. Never invoke a stream generator."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from data.manifests import Case
from data.synthetic import LOADS, OFFSETS, QUERY, TIME, _events, change_offset
from eval import at_shift_screen as screen
from slrn.model import ToyModel


def _case(stream, n, lag):
    split = "near" if stream.endswith("near") else "seen"
    t = 384
    others = [d for d in OFFSETS[split] if d != lag]
    candidates = [lag, *others[: min(n, 3) - 1]]
    writes = {t - d: (TIME, 255 - i) for i, d in enumerate(candidates)}
    random_lags = [t - i for i in range(n - len(candidates))]
    writes.update({t - d: (TIME, 19) for d in random_lags})
    x = _events(512, writes, {t: t - lag}, split, candidates, random_lags)
    intervention = stream.startswith("intervention-")
    partner = change_offset(x, candidates[-1]) if intervention else None
    phase = "intervention" if intervention else "screen"
    return Case(f"{stream}-{n}-{lag}", x, partner, stream, phase)


class Probe(torch.nn.Module):
    """Copy visible targets. T1 predicts a constant on distant requests."""

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.task = "A-T"
        self.permutation = "at-shift-v2"
        self.blocks = [SimpleNamespace(query_shift=True) for _ in range(2)]
        self.bias = torch.nn.Parameter(torch.zeros(256))
        self.batches = []
        self.leak = False

    def forward(self, kind, key, value, lag):
        assert not self.training and not torch.is_grad_enabled()
        assert not torch.is_autocast_enabled("cpu")
        self.batches.append(len(kind))
        rows, t = (kind == QUERY).nonzero(as_tuple=True)
        age = lag[rows, t]
        targets = value[rows, t - age]
        far = (age >= 128) & (self.variant == "T1")
        winners = targets.masked_fill(far, 77)
        logits = self.bias.expand(*kind.shape, -1).clone()
        logits[rows, t, winners] = 8.0
        if self.leak:
            logits[rows, t, 100] = far * targets.float() * 0.001
        return logits, None


@pytest.fixture
def matrix(monkeypatch):
    # One history per original offset. Include every stream and load, even
    # the diagnostic T1 seen interventions which have no accuracy floor.
    streams = {}
    digests = {}
    for stream in ("near", "seen", "replication", "intervention-near", "intervention-seen"):
        split = "near" if stream.endswith("near") else "seen"
        loads = LOADS if stream in ("near", "seen") else (2, 4)
        cases = [_case(stream, n, lag) for n in loads for lag in OFFSETS[split]]
        streams[stream] = cases
        digest = hashlib.sha256()
        for case in cases:
            screen.at_shift.update_digest(digest, case)
        digests[stream] = digest.hexdigest()
    monkeypatch.setattr(screen.at_shift, "iter_cases", lambda stream: iter(streams[stream]))
    monkeypatch.setattr(screen, "_PER_OFFSET", 1)
    monkeypatch.setattr(screen, "_DRAWS", 64)
    models = {"T0": Probe("T0"), "T1": Probe("T1").eval()}
    return models, streams, digests


def test_native_control_rejected_before_screen(matrix, tmp_path):
    models, _, digests = matrix
    models["T1"] = ToyModel("T1", "A-T")
    with pytest.raises(ValueError, match="expected shifted"):
        screen.screen(models, tmp_path, digests, lambda: None)
    assert not list(tmp_path.iterdir())


def test_whole_matrix_and_paired_rows(matrix, tmp_path):
    models, streams, digests = matrix
    with torch.autocast("cpu", dtype=torch.bfloat16):
        report = screen.screen(models, tmp_path, digests, lambda: None, batch_size=7)
    json.dumps(report, allow_nan=False)
    assert models["T0"].training and not models["T1"].training
    assert sum(models["T0"].batches) == 4 * 28
    assert sum(models["T1"].batches) == 4 * 39
    assert all(max(m.batches) == 7 for m in models.values())
    assert report["digests"] == digests
    evidence = (tmp_path / report["paired_file"]).read_bytes()
    assert hashlib.sha256(evidence).hexdigest() == report["paired_sha256"]
    rows = [json.loads(line) for line in evidence.splitlines()]
    assert len(rows) == report["histories"] == 4 * 22
    assert [r["case_id"] for r in rows] == [
        case.case_id for cases in streams.values() for case in cases
    ]
    for row in rows:
        if len(row["lags"]) > 1:
            assert row["targets"] == ([255, 254] if row["n"] == 2 else [255, 253, 254])
            assert row["T0"]["predictions"] == row["targets"]
            assert row["T0"]["log_probability_lift"] == pytest.approx(8)
        elif row["split"] == "seen" or row["n"] == 4:
            assert row["T1"]["edited_target"] == 0
            assert row["T1"]["edited_correct"] == int(row["split"] == "near")
            assert "edited_target" not in row["T0"]
    cells = {(c["model"], c["stream"], c["n"]): c for c in report["cells"]}
    assert len(cells) == 44
    assert len(report["capacity"]) == 20
    # Forty histories cannot pass the pooled zero-hit bound.
    assert report["passed"] is False
    assert len(report["reasons"]) == 1 and "pooled upper95" in report["reasons"][0]
    pooled = report["pooled_t1_seen"]
    assert pooled["numerator"] == 0 and pooled["denominator"] == 40
    excess = report["t1_seen_excess"]
    assert excess["passed"] and len(excess["cells"]) == 10
    assert all(c["tail"] == 1 for c in excess["cells"])
    assert pooled["upper95"] == pytest.approx(1 - 0.025 ** (1 / 40))
    for stream, loads in (("seen", LOADS), ("replication", (2, 4))):
        for n in loads:
            metrics = cells["T1", stream, n]["metrics"]
            assert "upper95" not in metrics
            assert metrics["edit_max_abs"] == 0
            assert metrics["wrong_unstored"]["numerator"] == 4
    near = cells["T1", "near", 4]
    assert set(near["by_offset"]) == {"8", "16", "24", "31"}
    assert near["metrics"]["edited_accuracy"]["value"] == 1
    triple = cells["T0", "intervention-near", 4]["metrics"]
    assert triple["accuracy"]["numerator"] == triple["accuracy"]["denominator"] == 12
    assert triple["both_correct"]["denominator"] == triple["all_correct"]["numerator"] == 4


def test_budget_interrupt_preserves_completed_batch(matrix, tmp_path):
    models, _, digests = matrix
    checks = []

    def budget():
        checks.append(tuple(len(m.batches) for m in models.values()))
        if checks[-1] == (1, 1):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        screen.screen(models, tmp_path, digests, budget, 3)
    assert checks[0] == (0, 0) and (1, 0) in checks
    assert models["T0"].training and not models["T1"].training
    path = tmp_path / "at-shift-paired.jsonl"
    before = path.read_bytes()
    assert len([json.loads(line) for line in before.splitlines()]) == 3
    with pytest.raises(FileExistsError):
        screen.screen(models, tmp_path, digests, lambda: None)
    assert path.read_bytes() == before


def test_leakage_even_without_winner_change(matrix, tmp_path):
    models, _, digests = matrix
    models["T1"].leak = True
    with pytest.raises(ValueError, match="target leakage"):
        screen.screen(models, tmp_path, digests, lambda: None, 4)
    last = json.loads((tmp_path / "at-shift-paired.jsonl").read_bytes().splitlines()[-1])
    assert last["stream"] == "seen" and last["n"] == 1
    assert last["T1"]["prediction"] == last["T1"]["edited_prediction"]
    assert last["T1"]["edit_max_abs"] > 1e-5


@pytest.mark.parametrize("error", ["digest", "missing", "reused", "nonfinite"])
def test_invalid_screen(matrix, tmp_path, error):
    models, streams, digests = matrix
    cases = streams["near"]
    if error == "digest":
        digests["near"] = "0" * 64
    elif error == "missing":
        cases.pop()
    elif error == "reused":
        cases[1] = replace(cases[1], case_id=cases[0].case_id)
    else:
        with torch.no_grad():
            models["T1"].bias[55] = float("nan")
    with pytest.raises((ValueError, FloatingPointError), match=error):
        screen.screen(models, tmp_path, digests, lambda: None, 8)


def test_main_keeps_collisions_but_intervention_requires_three_distinct_values():
    case = _case("intervention-near", 4, 8)
    x = case.sample
    t = x.queries[0].position
    x.value[t - 16] = 255
    case = replace(case, intervention=change_offset(x, 24))
    assert screen._requests("near", replace(case, intervention=None))[0] is x
    with pytest.raises(ValueError, match="collision"):
        screen._requests("intervention-near", case)
    score = screen._main(torch.zeros(256), 255, [255, 255, 253], [255, 253, 0])
    assert score["candidate_mass"] == pytest.approx(2 / 256)
    assert score["wrong_stored"] == 1 and score["wrong_unstored"] == 0
    assert score["candidate_hit"] == 0


def test_partner_must_preserve_prefix_and_changed_wrong_gets_no_credit():
    case = _case("intervention-near", 4, 8)
    case.intervention.value[383] = 12
    with pytest.raises(ValueError, match="changed more"):
        screen._requests("intervention-near", case)
    logits = torch.zeros(3, 256)
    logits[[0, 1, 2], [1, 0, 2]] = 9
    score = screen._intervention(logits, [0, 1, 2])
    assert score["winner_changed"] == score["correct"] == 1
    assert score["both_correct"] == score["all_correct"] == 0
    assert score["log_probability_lift"] == pytest.approx(0)


def test_stratified_history_draws_and_capacity():
    rows = []
    for offset, hits in ((8, 1), (16, 2), (24, 0), (31, 3)):
        lags = [offset, *(d for d in OFFSETS["near"] if d != offset)][:3]
        for _ in range(2):
            score = dict(
                correct=hits,
                winner_changed=1,
                both_correct=int(hits >= 2),
                all_correct=int(hits == 3),
                log_probability_lift=-1.5,
            )
            rows.append(dict(offset=offset, lags=lags, T0=score, T1=score))
    for _, offset, metrics, draws in screen._summarize(rows, np.random.default_rng(11)):
        if offset is None:
            # Constant strata remain constant, even with heterogeneous requests.
            assert np.all(draws == 0.5)
            assert metrics["accuracy"]["ci95"] == [0.5, 0.5]
            assert metrics["all_correct"]["numerator"] == 2
            assert metrics["log_probability_lift"]["value"] == -1.5
    points = {n: np.ones(3) for n in LOADS}
    points[2] = np.array([0.89, 0.9, 0.8])
    points[4] = np.array([0.5, 0.9, 0.1])
    curve = screen._capacity(points)
    assert curve["k90"] == 1 and curve["k50"] == ">=128"
    assert curve["k90_ci95"] == [1, ">=128"]


def test_exact_floors_and_decision_scope():
    metrics = dict(
        accuracy={"value": 0.9},
        both_correct={"value": 0.8},
        all_correct={"value": 0.7},
        edited_accuracy={"value": 0.9},
        upper95=screen.CHANCE_LIMIT,
    )

    def misses(stream, n, name):
        return list(screen._gates(stream, n, name, metrics))

    for stream, (_, loads) in screen._STREAMS.items():
        for n in loads:
            for model in ("T0", "T1"):
                assert not misses(stream, n, model)
    for key in ("accuracy", "both_correct", "all_correct", "edited_accuracy"):
        metrics[key]["value"] -= 0.0001
    metrics["upper95"] += 0.0001
    assert len(misses("near", 4, "T1")) == 2
    assert len(misses("near", 4, "T0")) == len(misses("replication", 2, "T0")) == 1
    assert not misses("near", 8, "T1")
    assert len(misses("intervention-near", 2, "T1")) == 2
    assert len(misses("intervention-near", 4, "T1")) == 3
    assert len(misses("intervention-seen", 4, "T0")) == 3
    assert not misses("intervention-seen", 4, "T1")
    for n in LOADS:
        assert not misses("seen", n, "T1")
    assert not misses("replication", 4, "T1")


def _counts(hits):
    return [
        dict(
            model="T1",
            stream=stream,
            n=n,
            by_offset={
                str(d): dict(accuracy=dict(numerator=hits, denominator=250))
                for d in (128, 160, 192, 224)
            },
        )
        for stream, loads in (("seen", LOADS), ("replication", (2, 4)))
        for n in loads
    ]


def test_pooled_bootstrap_preserves_replications_and_offsets():
    cells = _counts(1)
    # A localized excess can pass the average. Keep all four strata separate.
    for group in cells[-1]["by_offset"].values():
        group["accuracy"]["numerator"] = 12
    pooled, excess, reasons = screen._negative_controls(cells)
    assert not excess["passed"]
    assert reasons == ["T1 replication N=4 excess hits 48/1000 (stop at 11)"]
    assert pooled["passed"] and pooled["numerator"] == 84 and pooled["denominator"] == 10000
    assert pooled["bootstrap"]["groups"] == 40
    assert pooled["bootstrap"]["draws"] == 10000
    rng = np.random.default_rng(11)
    totals = np.zeros(10000)
    for k in [1] * 4 + [12] * 4 + [1] * 32:
        totals += rng.multinomial(250, [1 - k / 250, k / 250], size=10000)[:, 1]
    assert pooled["upper95"] == pytest.approx(np.quantile(totals / 10000, 0.975))
    pooled, excess, reasons = screen._negative_controls(_counts(4))
    assert not pooled["passed"] and not excess["passed"]
    assert len(reasons) == 11 and "pooled" in reasons[-1]
    pooled, excess, reasons = screen._negative_controls(_counts(0))
    assert pooled["upper95"] == pytest.approx(1 - 0.025 ** (1 / 10000))
    assert excess["passed"] and not reasons


@pytest.mark.parametrize(
    "k,tail,passed",
    [
        (10, 0.006846237816908, True),
        (11, 0.002323047604231, False),
    ],
)
def test_exact_excess_cutoff_in_every_cell(k, tail, passed):
    cells = _counts(2)
    for cell in cells:
        cell["by_offset"]["128"]["accuracy"]["numerator"] = k - 6
    pooled, excess, reasons = screen._negative_controls(cells)
    assert pooled["passed"]
    assert excess["p0"] == 1 / 256 and excess["alpha"] == 0.005
    assert excess["histories_per_cell"] == 1000 and excess["stop_at"] == 11
    assert excess["passed"] is passed
    assert len(excess["cells"]) == 10
    assert len(reasons) == (0 if passed else 10)
    for cell in excess["cells"]:
        assert cell["hits"] == k and cell["passed"] is passed
        assert cell["tail"] == pytest.approx(tail, abs=1e-14)


def test_incomplete_or_duplicated_pool_refused():
    cells = _counts(0)
    for bad in (cells[:-1], [*cells, cells[-1]], [*cells[:-1], cells[2]]):
        with pytest.raises(ValueError, match="strat"):
            screen._negative_controls(bad)
    cells[-1]["by_offset"]["224"]["accuracy"]["denominator"] = 249
    with pytest.raises(ValueError, match="stratum"):
        screen._negative_controls(cells)


def test_single_inclusive_bound_and_independent_replication_veto(matrix, tmp_path, monkeypatch):
    models, _, digests = matrix
    calls = []

    def bound(strata, queries_per_case):
        calls.append((len(strata), queries_per_case))
        return 1 / 256 + 0.01

    monkeypatch.setattr(screen, "_upper95", bound)
    assert screen.screen(models, tmp_path / "ok", digests, lambda: None)["passed"]
    assert calls == [(40, 1)]
    batch = screen._batch

    def perturb(*args):
        for row in batch(*args):
            if row["stream"] == "replication" and row["n"] == 4 and row["offset"] == 224:
                row["T1"]["edit_max_abs"] = 1.01e-5
            yield row

    monkeypatch.setattr(screen, "_batch", perturb)
    with pytest.raises(ValueError, match="target leakage in replication"):
        screen.screen(models, tmp_path / "leak", digests, lambda: None)
    assert calls == [(40, 1)]
