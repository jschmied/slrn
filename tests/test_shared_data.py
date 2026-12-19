"""Small CPU-only histories for shared retrieval. No real generators or fits."""

from dataclasses import replace
from hashlib import sha256

import pytest

from data import cg_k as v1
from data import cg_k_v2 as v2
from data import gain_audit as pilot
from data import manifests
from data import shared_retrieval as shared
from slrn.train import digest
from tests import test_cg_k_data as base
from tests import test_cg_k_v2_data as fixtures

toy = fixtures.toy
streams = fixtures.streams


@pytest.fixture
def fresh(streams, monkeypatch):
    rows, calls, _, _ = streams
    archived = dict(v1._receipts())
    monkeypatch.setattr(v1, "_receipts", lambda: dict(archived))
    prior = v2.audit(lambda: None)
    monkeypatch.setattr(shared, "_V2_AUDIT", digest(prior))
    monkeypatch.setattr(shared, "_ALIGNMENT_COUNT", 1)
    calls.clear()
    for name in prior["manifests"]:
        start = 100 + 50 * len(rows)
        rows[82, name] = [
            base._case(start + i, c.sample.n_writes, c.sample.split, c.source, c.phase)
            for i, c in enumerate(rows[62, name])
        ]
    original = manifests.iter_cases

    def stream(name, *, seed, phase, count):
        if seed != 82:
            return original(name, seed=seed, phase=phase, count=count)
        assert count == 1 and phase != "train"
        key = seed, phase if name == "A-K" else name
        calls.append(key)
        return iter(rows[key])

    monkeypatch.setattr(manifests, "iter_cases", stream)
    return rows, calls, prior


def test_single_scan_and_commitments(fresh):
    rows, calls, prior = fresh
    receipt = shared.audit(lambda: None)
    assert calls == list(rows)
    assert receipt.keys() == prior.keys()
    assert (receipt["namespace"], receipt["data_seed"]) == ("ak-shared-32x12-v1", 82)
    assert receipt["prior_receipt_sha256"] == {**prior["prior_receipt_sha256"], "62": digest(prior)}
    assert receipt["train_sha256"] == prior["train_sha256"]
    assert receipt["ordered_ids_sha256"]["train"] == prior["ordered_ids_sha256"]["train"]
    assert list(shared.training_samples()) == [c.sample for c in rows[62, "train"]]
    for field in ("histories", "interventions"):
        assert prior[field].items() <= receipt[field].items()
    for name, old in prior["manifests"].items():
        cases = rows[82, name]
        assert list(shared.cases(name)) == cases
        assert receipt["manifests"][name] == {
            "recipe": {**old["recipe"], "seed": 82},
            "histories": len(cases),
            "sha256": base._hash(cases),
        }
        ids = b"".join(c.case_id.encode() for c in cases)
        assert receipt["ordered_ids_sha256"][name] == sha256(ids).hexdigest()

    edits = receipt["interventions"]
    assert len(edits) == len(prior["interventions"]) + 7
    assert receipt["exchange_no_ops"] == 1
    sample = rows[82, "A1"][4].sample
    value = sample.value.clone()
    value[[0, 9]] = value[[9, 0]]
    public = pilot._public_bytes
    assert edits["seed 82 A1 exchange"] == {
        "count": 2,
        "public_sha256": sha256(
            public(rows[82, "A1"][2].sample) + public(replace(sample, value=value))
        ).hexdigest(),
    }
    value = sample.value.clone()
    value[15] = 0
    assert edits["seed 82 A1 leakage"] == {
        "count": 1,
        "public_sha256": sha256(public(replace(sample, value=value))).hexdigest(),
    }
    assert edits["seed 82 A2-H2-K leakage"]["count"] == 2
    for mask in (1, 17, 85, 255):
        assert edits[f"seed 62 validation xor {mask}"]["count"] == 1


@pytest.mark.parametrize("seed,index", [(32, 15), (52, 23), (62, 31)])
def test_bad_suffix_closed_before_fresh_data(fresh, seed, index):
    rows, calls, _ = fresh
    train = rows[seed, "train"]
    train[index] = replace(train[index], case_id="changed")
    with pytest.raises(ValueError, match=f"seed {seed} .*mismatch"):
        shared.audit(lambda: None)
    assert all(s <= seed for s, _ in calls)


@pytest.mark.parametrize("seed", [32, 62, 82])
def test_overlap_despite_new_id(fresh, seed):
    rows, _, _ = fresh
    sample = rows[seed, "validation"][1].sample if seed == 82 else rows[seed, "train"][15].sample
    cases = rows[82, "A1"]
    i = 0 if seed == 82 else 7
    cases[i] = replace(cases[i], sample=sample)
    with pytest.raises(ValueError, match="public history overlap"):
        shared.audit(lambda: None)


@pytest.mark.parametrize(
    "seed,kind", [(62, "xor"), (62, "exchange"), (82, "exchange"), (82, "leakage")]
)
def test_public_edits_cannot_cross_splits(fresh, seed, kind):
    rows, _, _ = fresh
    sample = rows[62, "validation"][1].sample if kind == "xor" else rows[seed, "A1"][4].sample
    value = sample.value.clone()
    if kind == "xor":
        value[0] ^= 85
    elif kind == "exchange":
        value[[0, 9]] = value[[9, 0]]
    else:
        value[15] = 0
    targets = sample.targets.clone()
    for q in sample.queries:
        targets[q.position] = value[q.write_position]
    cases = rows[82, "A1-sequence"]
    i = 0 if kind == "xor" else 4
    cases[i] = replace(cases[i], sample=replace(sample, value=value, targets=targets))
    with pytest.raises(ValueError, match=f"overlap.*seed {seed} .*{kind}"):
        shared.audit(lambda: None)


def test_duplicate_ids_and_incomplete_grid(fresh):
    rows, _, _ = fresh
    cases = rows[82, "A-Boundary"]
    cases[-1] = replace(cases[-1], case_id=rows[62, "A1"][0].case_id)
    with pytest.raises(ValueError, match="duplicate case ID"):
        shared.audit(lambda: None)
    cases.pop()
    with pytest.raises(ValueError, match="history count"):
        shared.audit(lambda: None)


def test_wrong_seed_or_manifest(fresh, monkeypatch):
    with pytest.raises(ValueError, match="unknown"):
        next(shared.cases("train"))
    recipes = v1._recipes(82)
    recipes["validation"]["seed"] = 62
    monkeypatch.setattr(v1, "_recipes", lambda seed: recipes)
    with pytest.raises(ValueError, match="seed 82"):
        next(shared.cases("validation"))


def test_guard_stops_fresh_replay(fresh):
    _, calls, _ = fresh

    def stop():
        if calls and calls[-1] == (82, "validation"):
            raise InterruptedError

    with pytest.raises(InterruptedError):
        shared.audit(stop)
    assert calls[-1] == (82, "validation")


def test_incomplete_alignment_stops_before_fresh_data(fresh, monkeypatch):
    _, calls, _ = fresh
    monkeypatch.setattr(shared, "_ALIGNMENT_COUNT", 2)
    with pytest.raises(ValueError, match="incomplete seed 62 alignment"):
        shared.audit(lambda: None)
    assert calls[-1] == (62, "A1-sequence")


def test_missing_exchange_rejected(fresh, monkeypatch):
    original = shared._Replay.edit

    def omit_exchange(self, label, sample, paired=None):
        if label == "seed 82 A1 exchange":
            return False
        return original(self, label, sample, paired)

    monkeypatch.setattr(shared._Replay, "edit", omit_exchange)
    with pytest.raises(ValueError, match="unexpected seed 82 edits"):
        shared.audit(lambda: None)
