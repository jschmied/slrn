"""Small hand-built TIME histories only. Never open a pilot or screening dataset."""

import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from itertools import islice

import pytest

from data import at_shift as shift
from data import manifests, synthetic


def _history(n, *, seed, split, target_offset):
    """Fixed positions and payloads, with an off-grid distractor when N >= 4."""
    grid = {"near": (8, 16, 24, 31), "seen": (128, 160, 192, 224)}[split]
    assert target_offset in grid
    choices = [d for d in grid if d != target_offset]
    candidates = sorted([target_offset, *choices[: min(n, 3) - 1]])
    others = [d for d in range(1, 150) if d not in grid][: n - len(candidates)]
    t = 384
    writes = {t - d: (synthetic.TIME, 255 - i) for i, d in enumerate(candidates)}
    writes.update({t - d: (synthetic.TIME, 0) for d in others})
    return synthetic._events(512, writes, {t: t - target_offset}, split, candidates, others)


@pytest.fixture(autouse=True)
def hand_built(monkeypatch):
    monkeypatch.setattr(shift, "generate_at", _history)


@pytest.fixture
def small(monkeypatch):
    monkeypatch.setattr(shift, "_SHORT", 24)
    monkeypatch.setattr(shift, "_CAP", 64)
    monkeypatch.setattr(shift, "_PER_CELL", 4)


def test_closed_registry_and_train_limit(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("constructed a stream before validation")

    monkeypatch.setattr(shift, "_cases", forbidden)
    assert {name: r["count"] for name, r in shift._recipes().items()} == {
        "train-977": 7816,
        "train": 19536,
        "validation": 16000,
        "near": 8000,
        "seen": 8000,
        "replication": 2000,
        "intervention-near": 2000,
        "intervention-seen": 2000,
    }
    for name in ("train-977", "test", "holdout", "AT-Spacing", "intervention-holdout", None):
        with pytest.raises(ValueError):
            shift.iter_cases(name)
    for count in (True, 1.0, None, 0, -1, 19537):
        with pytest.raises(ValueError):
            shift.iter_cases("train", count=count)
    for name in shift._STREAMS.keys() - {"train"}:
        with pytest.raises(ValueError):
            shift.iter_cases(name, count=1)


def test_mixed_prefix_balance_and_identity(small):
    train = list(shift.iter_cases("train"))
    short = list(shift.iter_cases("train", count=24))
    assert list(map(manifests.fingerprint, short)) == list(map(manifests.fingerprint, train[:24]))
    ids = set()
    for name in shift._STREAMS:
        cases = list(shift.iter_cases(name))
        for case in cases:
            assert isinstance(case, manifests.Case)
            assert case.case_id not in ids and case.source == name
            ids.add(case.case_id)
        if name in ("train", "validation"):
            for start in range(0, len(cases), 16):
                block = cases[start : start + 16]
                assert {(c.sample.n_writes, c.sample.split) for c in block} == set(shift._MIXED)
        offsets = Counter(
            (c.sample.n_writes, c.sample.split, c.sample.queries[0].lag) for c in cases
        )
        assert set(offsets.values()) == {1}


def test_only_intervention_redraws_when_unrequested_values_collide(monkeypatch, small):
    seeds = []

    def collision(n, **kwargs):
        sample = _history(n, **kwargs)
        if n == 4:
            seeds.append(kwargs["seed"])
            if len(seeds) == 1:
                a, b = [d for d in sample.candidate_lags if d != kwargs["target_offset"]]
                sample.value[384 - a] = sample.value[384 - b]
        return sample

    monkeypatch.setattr(shift, "generate_at", collision)
    main = next(c for c in shift.iter_cases("near") if c.sample.n_writes == 4)
    assert len(seeds) == 1 and main.intervention is None
    shift._check_history(main)
    seeds.clear()
    pair = next(c for c in shift.iter_cases("intervention-near") if c.sample.n_writes == 4)
    assert len(set(seeds)) == 2
    assert pair.sample.queries[0].lag != pair.intervention.queries[0].lag
    assert shift._prefix(pair.sample) == shift._prefix(pair.intervention)
    assert len({int(pair.sample.value[384 - d]) for d in pair.sample.candidate_lags}) == 3
    shift._check_history(pair)
    with pytest.raises(ValueError):
        shift._check_history(replace(pair, intervention=pair.sample))
    pair.intervention.value[383] = 17  # legal distractor edit, illegal within a pair
    with pytest.raises(ValueError, match="pair"):
        shift._check_history(pair)


def test_public_oracle_mask_position_and_request_boundary():
    case = next(shift.iter_cases("near"))
    sample = case.sample
    q = sample.queries[0]
    with pytest.raises(ValueError, match="phase"):
        shift.update_digest(sha256(), replace(case, phase="unregistered"))
    # Synthetic metadata only. Never draw any forbidden request.
    forbidden = replace(sample, queries=(replace(q, write_position=q.position - 144),))
    with pytest.raises(ValueError, match="request"):
        shift.update_digest(sha256(), replace(case, sample=forbidden))
    for pos in (0, q.position):
        targets = sample.targets.clone()
        targets[pos] = 17
        with pytest.raises(ValueError, match="targets"):
            shift._check_history(replace(case, sample=replace(sample, targets=targets)))
    sample.kind[q.write_position] = synthetic.FILLER
    with pytest.raises(ValueError):
        shift._check_history(case)


def test_audit_commits_runner_order_cells_and_repeated_prefixes(small):
    record = json.loads(json.dumps(shift.audit_streams(), allow_nan=False))
    assert record["namespace"] == "at-shift-v2"
    assert {m["recipe"]["seed"] for m in record["manifests"].values()} == {12}
    assert shift.validate_manifest(record) == record
    assert record["digests"].keys() == {*shift._STREAMS, "train-977"}
    # Four offsets per bin and three independent draws per N=1 prefix.
    assert record["prefix_repeats_by_load"]["1"] == 16
    for name, entry in record["manifests"].items():
        cases = (
            shift.iter_cases("train", count=24) if name == "train-977" else shift.iter_cases(name)
        )
        digest = sha256()
        cells = {}
        for case in cases:
            shift.update_digest(digest, case)
            cell = f"{case.sample.split}/{case.sample.n_writes}"
            cells.setdefault(cell, sha256()).update(manifests.fingerprint(case))
        assert digest.hexdigest() == record["digests"][name] == entry["sha256"]
        assert {k: h.hexdigest() for k, h in cells.items()} == {
            k: v["sha256"] for k, v in entry["cells"].items()
        }
        assert sum(c["histories"] for c in entry["cells"].values()) == entry["histories"]
    assert record["manifests"]["validation"]["cells"]["near/4"]["offsets"] == {
        "8": 1,
        "16": 1,
        "24": 1,
        "31": 1,
    }


def test_reject_missing_row_bad_prefix_and_reused_domains(small, monkeypatch):
    recipe = shift._recipe("train")
    with pytest.raises(ValueError, match="missing"):
        shift._audit_stream(recipe, islice(shift.iter_cases("train"), 63), None, {})
    with pytest.raises(ValueError, match="prefix"):
        shift._audit_stream(recipe, shift.iter_cases("train"), None, {}, expected_prefix="0" * 64)
    used = shift._old_domains()
    shift._domain(used, recipe, "blocks")
    with pytest.raises(ValueError, match="reused"):
        next(shift._cases(recipe, used))
    old = manifests._id(11, "validation", "A-T")
    monkeypatch.setattr(manifests, "_id", lambda *args: old)
    with pytest.raises(ValueError, match="reused"):
        shift._domain(used, recipe, "case", 1, "near", 0)


def _reseal(record):
    payload = {k: v for k, v in record.items() if k != "sha256"}
    record["sha256"] = sha256(shift._canonical(payload).encode()).hexdigest()


def test_pinned_validation_never_constructs_histories(small, monkeypatch):
    record = shift.audit_streams()

    def forbidden(*args, **kwargs):
        pytest.fail("pinned validation must not replay samples")

    monkeypatch.setattr(shift, "audit_streams", forbidden)
    monkeypatch.setattr(shift, "generate_at", forbidden)
    assert shift.validate_pinned_manifest(record) == record
    for invalid in (None, {}, {"namespace": "at-shift-v1"}):
        with pytest.raises(ValueError):
            shift.validate_pinned_manifest(invalid)
    for mutation in (
        lambda r: r.update(namespace="at-shift-v1"),
        lambda r: r["manifests"]["train"]["recipe"].update(seed=11),
        lambda r: r.pop("digests"),
        lambda r: r["digests"].pop("train-977"),
        lambda r: r["digests"].update(train="f" * 64),
        lambda r: r["manifests"].pop("replication"),
        lambda r: r["manifests"]["near"].pop("sha256"),
        lambda r: r["manifests"]["near"]["recipe"].update(phase="unknown"),
        lambda r: r["manifests"]["near"].update(histories=31),
        lambda r: r["manifests"]["near"]["cells"].pop("near/1"),
        lambda r: r["manifests"]["near"]["cells"]["near/1"].update(histories=4.0),
        lambda r: r["manifests"]["near"]["cells"]["near/1"].update(sha256="g" * 64),
        lambda r: r["manifests"]["near"]["cells"]["near/1"]["offsets"].update({"8": True}),
        lambda r: r["manifests"]["train-977"]["cells"]["near/1"]["offsets"].update({"144": 1}),
        lambda r: r["prefix_repeats_by_load"].update({"1": -1}),
    ):
        changed = deepcopy(record)
        mutation(changed)
        _reseal(changed)
        with pytest.raises(ValueError):
            shift.validate_manifest(changed)


def test_full_replay_rejects_resealed_overall_and_cell_substitutions(small):
    record = shift.audit_streams()
    for key in ("overall", "cell"):
        changed = deepcopy(record)
        entry = changed["manifests"]["near"]
        if key == "overall":
            entry["sha256"] = changed["digests"]["near"] = "a" * 64
        else:
            entry["cells"]["near/1"]["sha256"] = "b" * 64
        with pytest.raises(ValueError, match="checksum"):
            shift.validate_pinned_manifest(changed)
        _reseal(changed)
        with pytest.raises(ValueError, match="replay"):
            shift.validate_manifest(changed)


def test_forbidden_scheduled_offset_fails_before_draw(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("attempted to construct a forbidden query")

    monkeypatch.setattr(shift, "generate_at", forbidden)
    monkeypatch.setattr(shift, "_schedule", lambda *_: iter([(0, 1, "seen", 144)]))
    with pytest.raises(ValueError, match="forbidden"):
        next(shift.iter_cases("seen"))


def test_audit_rejects_duplicate_cells_and_unbalanced_requests(monkeypatch, small):
    for stream, rows, message in (
        ("train", [(0, 1, "near", 8), (1, 1, "near", 16)], "mixed block"),
        ("near", [(0, 1, "near", 8), (1, 1, "near", 8)], "original requests"),
    ):
        monkeypatch.setattr(shift, "_schedule", lambda *_, rows=rows: iter(rows))
        with pytest.raises(ValueError, match=message):
            shift._audit_stream(shift._recipe(stream), shift.iter_cases(stream), None, {})
