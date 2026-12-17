from collections import Counter, defaultdict

import pytest
import torch

from data.manifests import check_sample, iter_cases, iter_samples, manifest, training_samples
from data.oracles import temporal_oracle
from data.synthetic import (
    FILLER,
    LOADS,
    OFFSETS,
    QUERY,
    SPACING_OFFSETS,
    WRITE,
    change_offset,
    generate_at,
)
from eval.spacing import intervention_metrics


@pytest.mark.parametrize("split", OFFSETS)
@pytest.mark.parametrize("n", LOADS)
def test_time_history_and_address(n, split):
    x = generate_at(n, seed=11, split=split)
    check_sample(x)
    (q,) = x.queries
    t = q.position
    assert x.kind.shape == (512,) and 384 <= t <= 511
    assert (x.kind == QUERY).nonzero().flatten().tolist() == [t]
    assert set(x.public()) == {"kind", "key", "value", "lag"}
    assert all(v.shape == (512,) and v.dtype == torch.long for v in x.public().values())
    assert torch.all(x.key[x.kind != FILLER] == 4095)
    assert not x.value[x.kind != WRITE].any()
    assert not x.lag[x.kind != QUERY].any()
    assert not x.key[x.kind == FILLER].any()
    writes = (x.kind == WRITE).nonzero().flatten().tolist()
    assert x.n_writes == len(writes) == n and max(writes) < t
    assert q.load_at_query == 1
    actual = {t - p for p in writes}
    assert actual.intersection(OFFSETS[split]) == set(x.candidate_lags)
    assert len(x.candidate_lags) == min(n, 3)
    assert actual.difference(OFFSETS[split]) == set(x.random_lags)
    assert int(x.lag[t]) in x.candidate_lags
    assert x.targets[t] == x.value[t - x.lag[t]]
    assert torch.equal(x.targets, temporal_oracle(x.public()))
    assert (x.targets != -100).sum() == 1


def test_invalid_offset_is_never_python_negative_index_or_filler():
    x = generate_at(1, seed=1)
    t = x.queries[0].position
    for invalid in (0, 1, t + 1, 512):
        x.lag[t] = invalid
        with pytest.raises(ValueError, match="past write"):
            temporal_oracle(x.public())
    with pytest.raises(ValueError):
        generate_at(2, seed=11, target_offset=176, split="seen")


@pytest.mark.parametrize("phase", ["train", "validation"])
def test_split_hygiene_and_mixed_balance(phase):
    counts = Counter()
    for x in iter_samples("A-T", seed=11, phase=phase, count=4):
        delta = int(x.lag.max())
        assert delta not in set(OFFSETS["holdout"]) | SPACING_OFFSETS
        counts[x.n_writes, delta] += 1
    assert counts == {(n, d): 1 for n in LOADS for d in OFFSETS["near"] + OFFSETS["seen"]}
    for name in ("AT1-holdout", "AT2-holdout", "AT-Spacing", "AT-Intervention-holdout"):
        with pytest.raises(ValueError, match="test only"):
            list(iter_cases(name, seed=11, phase=phase, count=1))
    short = list(training_samples("A-T", seed=11, count=19))
    assert len(short) == 19
    for x, y in zip(short, training_samples("A-T", seed=11, count=64)):
        assert all(torch.equal(x.public()[k], v) for k, v in y.public().items())


def test_independent_manifest_streams():
    hashes = [
        manifest(name, seed=11, phase=phase, count=1)["sha256"]
        for phase, names in [
            ("train", ["A-T"]),
            ("validation", ["A-T"]),
            ("screening", ["AT1-seen", "AT2-seen", "AT1-holdout", "AT2-holdout", "AT-Spacing"]),
            ("confirmation", ["AT1-seen", "AT2-seen", "AT1-holdout", "AT2-holdout", "AT-Spacing"]),
        ]
        for name in names
    ]
    assert len(hashes) == len(set(hashes))


@pytest.mark.parametrize("split", ["seen", "holdout"])
def test_balanced_offsets_and_intervention_histories(split):
    args = {"seed": 31, "phase": "screening", "count": 13}
    main = list(iter_cases("AT2-" + split, **args))
    assert all(c.intervention is None for c in main)
    for n in (2, 4):
        counts = Counter(c.sample.queries[0].lag for c in main if c.sample.n_writes == n)
        assert set(counts) == set(OFFSETS[split])
        assert max(counts.values()) - min(counts.values()) <= 1
    pairs = list(iter_cases("AT-Intervention-" + split, **args))
    assert len(pairs) == 26 and {c.case_id for c in main}.isdisjoint(c.case_id for c in pairs)
    for case in pairs:
        x, y = case.sample, case.intervention
        check_sample(y)
        t = x.queries[0].position
        for k in ("kind", "key", "value"):
            assert torch.equal(x.public()[k], y.public()[k])
        assert (x.lag != y.lag).nonzero().flatten().tolist() == [t]
        assert int(y.lag[t]) in x.candidate_lags and x.targets[t] != y.targets[t]
        assert intervention_metrics(case, int(x.targets[t]), int(y.targets[t])) == {
            "changed": True,
            "both_correct": True,
        }
        assert not intervention_metrics(case, 7, 7)["changed"]


def test_no_rank_shortcut_or_collision_filter_in_main_generator():
    # Deterministic check conditional on each of the four possible triples.
    counts = defaultdict(Counter)
    collisions = 0
    for seed in range(1200):
        x = generate_at(4, seed=seed)
        (q,) = x.queries
        counts[x.candidate_lags][q.lag] += 1
        collisions += len({int(x.value[q.position - d]) for d in x.candidate_lags}) < 3
        with pytest.raises(ValueError):
            change_offset(x, x.random_lags[0])
    assert collisions > 0 and len(counts) == 4
    for triple, freq in counts.items():
        assert set(freq) == set(triple)
        assert all(0.2 < k / freq.total() < 0.47 for k in freq.values())
