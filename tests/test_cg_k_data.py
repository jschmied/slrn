"""CPU fixtures only. No call to a seeded event generator or real manifest stream."""

import json
from dataclasses import replace
from hashlib import sha256
from itertools import product

import pytest

from data import cg_k as cg
from data import gain_audit as pilot
from data import manifests
from data.synthetic import LOADS, _events
from eval import frozen
from slrn import checkpoint, gain
from slrn.train import digest


def _case(key, n, split, source, phase):
    # Request the last eight writes at most, with the first two requests reversed.
    writes = {i: (key + i, 255 if i == n - 1 else i) for i in range(n)}
    if n == 4:
        writes[1] = (key + 1, 0)  # intentional no-op exchange
    start = n - min(8, n)
    positions = list(range(start, n))
    if n > 1:
        positions[0], positions[1] = positions[1], positions[0]
    lag = {"near": 12, "boundary1": 40, "boundary2": 80, "far": 150, "long": 300}[split]
    questions = {start + lag + i: pos for i, pos in enumerate(positions)}
    sample = _events(512, writes, questions, split)
    return manifests.Case(manifests._id(key), sample, source=source, phase=phase)


def _hash(rows):
    return sha256(b"".join(manifests.fingerprint(row) for row in rows)).hexdigest()


def test_protocol_and_archive_pins():
    # Static metadata only. In particular, do not call frozen.freeze or pilot.audit here.
    assert (cg._SEED, cg._COUNT, cg._STAGE, cg._STOP * 8) == (52, 1000, 245, 7768)
    receipts = cg._receipts()
    assert list(receipts) == [11, 12, 22, 32]
    assert receipts[32]["calibration_input_sha256"] == gain.load_record()["input_sha256"]
    assert receipts[32]["histories"]["seed 32 train"] == 19536


def test_bad_archive_stops_before_generation(monkeypatch):
    monkeypatch.setitem(cg._ARCHIVES, 32, (cg._ARCHIVES[32][0], "0" * 64))
    monkeypatch.setattr(pilot, "generate_ak", lambda *a, **kw: pytest.fail("opened data"))
    with pytest.raises(ValueError, match="seed 32 audit receipt mismatch"):
        cg.audit(lambda: None)


def test_exact_training_cutoff(monkeypatch):
    first = _case(3, 1, "near", "A-K", "train")
    last = _case(5, 1, "far", "A-K", "train")

    def blocks(name, *, seed, phase, count):
        assert (name, seed, phase, count) == ("A-K", 52, "train", 486)
        for _ in range(7767):
            yield first
        yield last
        pytest.fail("opened unused half-block")

    monkeypatch.setattr(checkpoint, "iter_cases", blocks)
    rows = list(cg.training_samples())
    assert len(rows) == 7768 and rows[-1] is last.sample


@pytest.fixture
def toy(monkeypatch):
    for module in (cg, pilot):
        monkeypatch.setattr(module, "_COUNT", 1)
    monkeypatch.setattr(cg, "_STAGE", 1)
    monkeypatch.setattr(cg, "_STOP", 3)
    monkeypatch.setattr(pilot, "SCREENING_UPDATES", 1)
    monkeypatch.setattr(pilot, "ESCALATION_UPDATES", 2)
    direct = {11: _case(3, 16, "far", "", "").sample}
    for i, seed in enumerate(cg.CALIBRATION_SEEDS):
        direct[seed] = _case(30 + i, 1, "far", "", "").sample
    monkeypatch.setattr(pilot, "generate_ak", lambda n, *, seed, **kw: direct[seed])
    monkeypatch.setattr(pilot, "_exploratory", lambda: iter([("reuse", direct[11])]))

    streams = {}
    calls = []
    for seed in (11, 12, 22, 32, 52):
        for name in ("train", "validation", *frozen.GROUPS["A-K"]):
            mixed = name in ("train", "validation")
            groups = (LOADS, ("near", "far")) if mixed else manifests.AK_CELLS[name]
            cells = list(product(*groups))
            if name == "train" and seed == 52:
                cells *= 2
                cells[1] = 1, "long"
            base = 100 + 50 * len(streams)
            streams[seed, name] = [
                _case(base + i, n, split, "A-K" if mixed else name, name if mixed else "screening")
                for i, (n, split) in enumerate(cells)
            ]

    def fixture(name, *, seed, phase, count):
        assert count == (2 if phase == "train" and seed == 52 else 1)
        key = seed, phase if name == "A-K" else name
        calls.append(key)
        return iter(streams[key])

    monkeypatch.setattr(checkpoint, "iter_cases", fixture)
    monkeypatch.setattr(manifests, "iter_cases", fixture)
    # Let the original audit, operating solely on these fixtures, define its own receipts.
    receipts = {11: {"manifests": {}}}
    for recipe in frozen.recipes("A-K", 11, 1):
        name = "validation" if recipe["name"] == "A-K" else recipe["name"]
        rows = streams[11, name]
        receipts[11]["manifests"][name] = {
            "recipe": recipe,
            "histories": len(rows),
            "sha256": _hash(rows),
        }
    receipts[12] = pilot.audit(12)
    del receipts[12]["data_seed"]
    monkeypatch.setattr(pilot, "_SEED12_RECEIPT_SHA256", digest(receipts[12]))
    receipts[22] = pilot.audit(22)
    monkeypatch.setattr(pilot, "_SEED22_RECEIPT_SHA256", digest(receipts[22]))
    receipts[32] = pilot.audit(32)
    monkeypatch.setattr(cg, "_receipts", lambda: receipts)
    calibration = receipts[12]["calibration_input_sha256"]
    monkeypatch.setattr(gain, "load_record", lambda: {"input_sha256": calibration})
    calls.clear()
    return streams, calls, direct


def test_replay_and_commitments(toy):
    streams, calls, _ = toy
    result = json.loads(json.dumps(cg.audit(lambda: None), allow_nan=False))
    assert calls == list(streams)
    assert (result["namespace"], result["data_seed"]) == ("cg-k-v1", 52)
    train = streams[52, "train"][:24]
    assert result["train_sha256"] == {"1": _hash(train[:8]), "3": _hash(train)}
    assert list(cg.training_samples()) == [c.sample for c in train]
    train_ids = b"".join(c.case_id.encode() for c in train)
    assert result["ordered_ids_sha256"]["train"] == sha256(train_ids).hexdigest()
    assert result["histories"]["seed 52 train"] == 24
    assert result["histories"]["calibration"] == 64
    for name in ("validation", *frozen.GROUPS["A-K"]):
        rows = streams[52, name]
        assert list(cg.cases(name)) == rows
        assert result["manifests"][name]["sha256"] == _hash(rows)
        assert result["manifests"][name]["histories"] == len(rows)
        ids = b"".join(c.case_id.encode() for c in rows)
        assert result["ordered_ids_sha256"][name] == sha256(ids).hexdigest()
    assert result["exchange_no_ops"] == 1
    edits = result["interventions"]
    assert edits["seed 52 A1 exchange"]["count"] == 2
    for seed in (11, 12, 22, 32, 52):
        assert edits[f"seed {seed} A1 leakage"]["count"] == 1
        assert edits[f"seed {seed} A2-H2-K leakage"]["count"] == 2
    assert len(edits) == 11


@pytest.mark.parametrize("seed", [11, 12, 22, 32])
def test_changed_id_stops_before_new_data(toy, seed):
    streams, calls, _ = toy
    rows = streams[seed, "A1-sequence" if seed == 11 else "train"]
    rows[-1] = replace(rows[-1], case_id="changed")
    with pytest.raises(ValueError, match=f"seed {seed} .*mismatch"):
        cg.audit(lambda: None)
    assert all(s <= seed for s, _ in calls)


@pytest.mark.parametrize("seed", [11, 12, 22, 32, 52, "calibration", "preflight"])
def test_public_overlap_with_new_ids_including_prior_suffixes(toy, seed):
    streams, _, direct = toy
    train = streams[52, "train"]
    if seed in ("calibration", "preflight"):
        sample = direct[13_000_063 if seed == "calibration" else 11]
    elif seed == 52:
        sample = train[16].sample
    else:
        sample = streams[seed, "train"][7 if seed == 11 else 15].sample
    train[0] = replace(train[0], sample=sample)
    with pytest.raises(ValueError, match="public history overlap"):
        cg.audit(lambda: None)


@pytest.mark.parametrize("seed,edit", [(32, "leakage"), (52, "exchange")])
def test_overlap_with_edited_input(toy, seed, edit):
    streams, _, _ = toy
    sample = streams[seed, "A1"][4].sample
    assert sample.n_writes == 16
    value = sample.value.clone()
    if edit == "leakage":
        value[15] = 0  # last requested byte wraps from 255
    else:
        value[[0, 9]] = value[[9, 0]]  # earliest other and first requested
    targets = sample.targets.clone()
    for q in sample.queries:
        targets[q.position] = value[q.write_position]
    rows = streams[52, "A1-sequence"]
    rows[4] = replace(rows[4], sample=replace(sample, value=value, targets=targets))
    with pytest.raises(ValueError, match=f"overlap.*seed {seed} A1 {edit}"):
        cg.audit(lambda: None)


def test_unbalanced_training_block(toy):
    train = toy[0][52, "train"]
    train[0] = _case(3000, 128, "far", "A-K", "train")
    with pytest.raises(ValueError, match="unexpected train cell"):
        cg.audit(lambda: None)


def test_calibration_changed_before_replay(toy):
    _, calls, direct = toy
    direct[13_000_063] = _case(3000, 1, "far", "", "").sample
    with pytest.raises(ValueError, match="calibration input mismatch"):
        cg.audit(lambda: None)
    assert {seed for seed, _ in calls} == {11}


def test_truncated_evaluation(toy):
    toy[0][52, "A-Near"].pop()
    with pytest.raises(ValueError, match="history count"):
        cg.audit(lambda: None)


def test_deadline_during_prior_suffix(toy):
    _, calls, _ = toy

    def stop():
        if calls and calls[-1] == (32, "train"):
            raise TimeoutError

    with pytest.raises(TimeoutError):
        cg.audit(stop)
    assert calls[-1] == (32, "train")


def test_deadline_and_closed_names(toy):
    def expired():
        raise TimeoutError

    with pytest.raises(TimeoutError):
        cg.audit(expired)
    for name in ("train", "A-K", "A1-H1", "AT-Near"):
        with pytest.raises(ValueError, match="unknown"):
            next(cg.cases(name))
    assert not toy[1]
    with pytest.raises(TimeoutError):
        next(cg.training_samples(expired))
    with pytest.raises(TimeoutError):
        next(cg.cases("validation", expired))
    assert not toy[1]
