"""H2-T stream checks with tiny schedules and hand-built TIME histories only."""

import json
from collections import Counter
from hashlib import sha256
from random import Random

import pytest

from data import at_h2t as h2t
from data import at_shift as shift
from data import manifests, synthetic

_COUNTS = {
    "train": 7816,
    "validation": 16000,
    "near": 8000,
    "seen": 8000,
    "replication": 2000,
    "intervention-near": 2000,
    "intervention-seen": 2000,
}


def _history(n, *, seed, split, target_offset):
    grid = synthetic.OFFSETS[split]
    assert split in ("near", "seen") and target_offset in grid
    others = [d for d in grid if d != target_offset]
    candidates = sorted([target_offset, *others[: min(n, 3) - 1]])
    distractors = [d for d in range(1, 150) if d not in grid][: n - len(candidates)]
    writes = {384 - d: (synthetic.TIME, i) for i, d in enumerate(candidates)}
    writes.update({384 - d: (synthetic.TIME, 255) for d in distractors})
    return synthetic._events(
        512, writes, {384: 384 - target_offset}, split, candidates, distractors
    )


def _small(stream):
    recipe = h2t._recipe(stream)
    if stream == "train":
        return dict(recipe, count=72)  # Four full blocks and a residual half block.
    return dict(recipe, count=4 * len(shift._STREAMS[stream][1]), per_cell=4)


def test_closed_recipes_and_separation():
    assert set(shift._STREAMS) == _COUNTS.keys()
    for name, count in _COUNTS.items():
        recipe = h2t._recipe(name)
        assert recipe["namespace"] == "at-h2t-v1" and recipe["seed"] == 13
        assert recipe["count"] == count and recipe["stream"] == name
        assert shift._domain(None, recipe, "blocks") == manifests._id(
            "at-h2t-v1", 13, recipe["phase"], name, "blocks"
        )
        old = shift._recipe(name)
        assert shift._domain(None, old, "blocks") == manifests._id(
            "at-shift-v2", 12, old["phase"], name, "blocks"
        )
    assert shift._recipe("train")["count"] == 19536
    for name in ("train-977", "holdout", "intervention-holdout", "AT-Spacing", None):
        with pytest.raises(ValueError):
            h2t.iter_cases(name)
    with pytest.raises(TypeError):
        h2t.iter_cases("train", count=8)
    with pytest.raises(ValueError, match="empty dict"):
        h2t.audit_streams(lambda: None, retain={"train": []})
    with pytest.raises(TimeoutError):
        h2t.audit_streams(_stop, retain={})


def _stop():
    raise TimeoutError


def test_audit_and_replay_all_streams():
    recipes = [_small(name) for name in _COUNTS]
    retained = {}
    draws = {}

    def draw(n, **kwargs):
        sample = _history(n, **kwargs)
        seed = kwargs["seed"]
        assert seed not in draws
        draws[seed] = sample
        return sample

    record = h2t._audit(recipes, set(), lambda: None, retained, draw=draw)
    assert record == json.loads(json.dumps(record, allow_nan=False))
    assert record == h2t._audit(recipes, set(), lambda: None, None, draw=_history)
    assert record["namespace"] == "at-h2t-v1"
    assert (
        record["digests"].keys() == record["manifests"].keys() == retained.keys() == _COUNTS.keys()
    )
    payload = {k: v for k, v in record.items() if k != "sha256"}
    assert record["sha256"] == sha256(shift._canonical(payload).encode()).hexdigest()

    ids = set()
    loads = Counter()
    for recipe in recipes:
        name = recipe["stream"]
        rows = retained[name]
        entry = record["manifests"][name]
        assert len(rows) == entry["histories"] == recipe["count"]
        assert entry["recipe"] == recipe
        digest = sha256()
        hashes = {}
        counts = Counter()
        for i, case in enumerate(rows):
            sample = case.sample
            n, split = sample.n_writes, sample.split
            loads[n] += 1
            base = ("at-h2t-v1", 13, recipe["phase"], name)
            assert case.case_id == manifests._id(*base, "case", n, split, i)
            assert case.case_id not in ids
            ids.add(case.case_id)
            seed = int(manifests._id(*base, "history", case.case_id, 0), 16)
            assert sample is draws.pop(seed)
            delta = sample.queries[0].lag
            if name.startswith("intervention-"):
                rng = Random(manifests._id(*base, "partner", case.case_id))
                assert case.intervention.queries[0].lag == rng.choice(
                    [d for d in sample.candidate_lags if d != delta]
                )
            else:
                assert case.intervention is None
            h2t.update_digest(digest, case)
            cell = f"{split}/{n}"
            hashes.setdefault(cell, sha256()).update(manifests.fingerprint(case))
            counts[cell, delta] += 1
        assert digest.hexdigest() == record["digests"][name] == entry["sha256"]
        assert hashes.keys() == entry["cells"].keys()
        for key, cell in entry["cells"].items():
            assert hashes[key].hexdigest() == cell["sha256"]
            grid = synthetic.OFFSETS[key.split("/")[0]]
            assert cell["offsets"] == {str(d): counts[key, d] for d in grid}
            assert cell["histories"] == sum(cell["offsets"].values())
            if name != "train":
                assert set(cell["offsets"].values()) == {1}
        if name in ("train", "validation"):
            for start in range(0, len(rows), 16):
                block = rows[start : start + 16]
                assert len({(c.sample.n_writes, c.sample.split) for c in block}) == len(block)
    assert not draws
    # Each bin has four different N=1 public prefixes, repeated across streams.
    assert record["prefix_repeats_by_load"]["1"] == loads[1] - 8


def test_collision_redraw_only_for_interventions():
    seeds = []

    def collision(n, **kwargs):
        sample = _history(n, **kwargs)
        if n == 4:
            seeds.append(kwargs["seed"])
            if len(seeds) == 1:
                a, b = [d for d in sample.candidate_lags if d != kwargs["target_offset"]]
                sample.value[384 - a] = sample.value[384 - b]
        return sample

    for stream, attempts in (("near", 1), ("intervention-near", 2)):
        seeds.clear()
        cases = shift._cases(_small(stream), set(), draw=collision)
        case = next(c for c in cases if c.sample.n_writes == 4)
        assert len(set(seeds)) == attempts
        shift._check_history(case)


def test_reuse_or_bad_oracle_target_aborts_without_partial_retention():
    recipes = [_small("train"), _small("seen")]
    retained = {}
    used = {int(shift._domain(None, recipes[1], "offsets", 1, "seen"), 16)}
    with pytest.raises(ValueError, match="reused"):
        h2t._audit(recipes, used, lambda: None, retained, draw=_history)
    assert not retained

    def bad_target(n, **kwargs):
        sample = _history(n, **kwargs)
        if n == 128 and sample.split == "seen":
            sample.targets[384] = 99
        return sample

    with pytest.raises(ValueError, match="targets"):
        h2t._audit(recipes, set(), lambda: None, retained, draw=bad_target)
    assert not retained


@pytest.mark.parametrize(("name", "expected"), [("train", 64), ("intervention-seen", 1)])
def test_budget_interrupts_mid_stream_and_during_collision_retries(name, expected):
    draws = 0
    retained = {}

    def draw(n, **kwargs):
        nonlocal draws
        draws += 1
        sample = _history(n, **kwargs)
        if name == "intervention-seen":
            sample.value.zero_()
        return sample

    def budget():
        if draws:
            _stop()

    with pytest.raises(TimeoutError):
        h2t._audit([_small(name)], set(), budget, retained, draw=draw)
    assert draws == expected
    assert not retained
