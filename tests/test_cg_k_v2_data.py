"""CPU fixtures for the cumulative CG-K v2 audit and deterministic data replay."""

import json
from dataclasses import replace
from hashlib import sha256

import pytest

from data import cg_k as v1
from data import cg_k_v2 as cg
from data import gain_audit as pilot
from data import manifests
from slrn import checkpoint
from slrn.train import digest
from tests import test_cg_k_data as fixtures

toy = fixtures.toy


def test_common_training_cutoff(monkeypatch):
    assert cg._MILESTONES == (245, 971, 1220)
    row = fixtures._case(1, 1, "near", "A-K", "train")

    def blocks(name, *, seed, phase, count):
        assert (name, seed, phase, count) == ("A-K", 62, "train", 610)
        for _ in range(9760):
            yield row
        pytest.fail("read past update 1220")

    monkeypatch.setattr(checkpoint, "iter_cases", blocks)
    assert list(cg.training_samples()) == [row.sample] * 9760


@pytest.fixture
def streams(toy, monkeypatch):
    rows, calls, direct = toy
    # Use v1 itself to pin all fields of the seed-52 fixture, including its half-block.
    prior = v1.audit(lambda: None)
    monkeypatch.setattr(cg, "_V1_AUDIT", digest(prior))
    monkeypatch.setattr(cg, "_MILESTONES", (1, 3, 4))
    calls.clear()
    for name in ("train", *prior["manifests"]):
        base = 100 + 50 * len(rows)
        rows[62, name] = [
            fixtures._case(base + i, c.sample.n_writes, c.sample.split, c.source, c.phase)
            for i, c in enumerate(rows[52, name])
        ]

    original = manifests.iter_cases

    def stream(name, *, seed, phase, count):
        if seed != 62:
            return original(name, seed=seed, phase=phase, count=count)
        assert count == (2 if phase == "train" else 1)
        key = seed, phase if name == "A-K" else name
        calls.append(key)
        return iter(rows[key])

    monkeypatch.setattr(checkpoint, "iter_cases", stream)
    monkeypatch.setattr(manifests, "iter_cases", stream)
    return rows, calls, direct, prior


def test_cumulative_receipt_and_replay(streams):
    rows, calls, _, prior = streams
    result = json.loads(json.dumps(cg.audit(lambda: None), allow_nan=False))
    assert calls == list(rows)
    assert (result["namespace"], result["data_seed"]) == ("cg-k-v2", 62)
    assert result["prior_receipt_sha256"] == {**prior["prior_receipt_sha256"], "52": digest(prior)}
    for field in ("histories", "interventions"):
        assert prior[field].items() <= result[field].items()
    train = rows[62, "train"]
    assert result["train_sha256"] == {str(u): fixtures._hash(train[: 8 * u]) for u in (1, 3, 4)}
    assert list(cg.training_samples()) == [c.sample for c in train]
    assert result["ordered_ids_sha256"] == {
        name: sha256(b"".join(c.case_id.encode() for c in rows[62, name])).hexdigest()
        for name in ("train", *prior["manifests"])
    }
    for name in prior["manifests"]:
        cases = rows[62, name]
        assert list(cg.cases(name)) == cases
        assert result["manifests"][name] == {
            "recipe": {**prior["manifests"][name]["recipe"], "seed": 62},
            "histories": len(cases),
            "sha256": fixtures._hash(cases),
        }

    # N=4 is an equal-byte no-op. N=16 requests write 9 first, write 15 last.
    a1 = rows[62, "A1"]
    sample = a1[4].sample
    swapped = sample.value.clone()
    swapped[[0, 9]] = swapped[[9, 0]]
    leakage = sample.value.clone()
    leakage[15] = 0
    public = pilot._public_bytes
    edits = result["interventions"]
    assert len(edits) == len(prior["interventions"]) + 3
    assert result["exchange_no_ops"] == 1
    assert edits["seed 62 A1 exchange"] == {
        "count": 2,
        "public_sha256": sha256(
            public(a1[2].sample) + public(replace(sample, value=swapped))
        ).hexdigest(),
    }
    assert edits["seed 62 A1 leakage"] == {
        "count": 1,
        "public_sha256": sha256(public(replace(sample, value=leakage))).hexdigest(),
    }
    assert edits["seed 62 A2-H2-K leakage"]["count"] == 2


@pytest.mark.parametrize("seed", [12, 22, 32, 52])
def test_changed_prior_suffix_stops_before_new_data(streams, seed):
    rows, calls, _, _ = streams
    train = rows[seed, "train"]
    i = 23 if seed == 52 else 15
    train[i] = replace(train[i], case_id="changed")
    with pytest.raises(ValueError, match=f"seed {seed} .*mismatch"):
        cg.audit(lambda: None)
    assert all(s <= seed for s, _ in calls)


@pytest.mark.parametrize("source", ["calibration", "preflight", 11, 12, 22, 32, 52, 62])
def test_public_overlap_with_fresh_id(streams, source):
    rows, _, direct, _ = streams
    if source in ("calibration", "preflight"):
        sample = direct[13_000_063 if source == "calibration" else 11]
    else:
        index = {11: 7, 52: 23, 62: 16}.get(source, 15)
        sample = rows[source, "train"][index].sample
    train = rows[62, "train"]
    train[0] = replace(train[0], sample=sample)
    with pytest.raises(ValueError, match="public history overlap"):
        cg.audit(lambda: None)


@pytest.mark.parametrize("seed", [52, 62])
def test_exchange_cannot_reappear_under_another_id(streams, seed):
    rows, _, _, _ = streams
    sample = rows[seed, "A1"][4].sample
    value = sample.value.clone()
    value[[0, 9]] = value[[9, 0]]
    targets = sample.targets.clone()
    for q in sample.queries:
        targets[q.position] = value[q.write_position]
    cases = rows[62, "A1-sequence"]
    cases[4] = replace(cases[4], sample=replace(sample, value=value, targets=targets))
    with pytest.raises(ValueError, match=f"overlap.*seed {seed} A1 exchange"):
        cg.audit(lambda: None)


def test_duplicate_id_across_versions(streams):
    rows, _, _, _ = streams
    train = rows[62, "train"]
    train[-1] = replace(train[-1], case_id=rows[52, "validation"][0].case_id)
    with pytest.raises(ValueError, match="duplicate case ID"):
        cg.audit(lambda: None)


def test_incomplete_stream(streams):
    streams[0][62, "A-Boundary"].pop()
    with pytest.raises(ValueError, match="history count"):
        cg.audit(lambda: None)


def test_deadlines_and_closed_names(streams):
    _, calls, _, _ = streams

    def expired():
        raise TimeoutError

    with pytest.raises(ValueError, match="unknown"):
        next(cg.cases("train"))
    with pytest.raises(TimeoutError):
        next(cg.training_samples(expired))
    with pytest.raises(TimeoutError):
        next(cg.cases("validation", expired))
    assert not calls

    def stop():
        if calls and calls[-1] == (52, "train"):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        cg.audit(stop)
    assert calls[-1] == (52, "train")


def test_changed_calibration_stops_before_suffixes(streams):
    _, calls, direct, _ = streams
    direct[13_000_063] = fixtures._case(3000, 1, "far", "", "").sample
    with pytest.raises(ValueError, match="calibration input mismatch"):
        cg.audit(lambda: None)
    assert {seed for seed, _ in calls} == {11}


def test_missing_final_batch(streams):
    del streams[0][62, "train"][-8:]
    with pytest.raises(ValueError, match="history count for seed 62 train"):
        cg.audit(lambda: None)
