import json
from collections import Counter
from dataclasses import replace

import pytest
import torch

from data.manifests import (
    check_sample,
    iter_cases,
    iter_samples,
    manifest,
    training_samples,
    verify_manifest,
)
from data.oracles import B_TOY, b_oracle, dictionary_oracle
from data.synthetic import FILLER, IGNORE, LAG_BINS, LOADS, QUERY, TIME, WRITE, generate_ak


def test_causal_dictionary_filler_overwrite_and_invalid_query():
    # Key and value zero are ordinary IDs on a write.
    x = {
        "kind": torch.tensor([WRITE, FILLER, QUERY, WRITE, QUERY]),
        "key": torch.zeros(5, dtype=torch.long),
        "value": torch.tensor([0, 0, 0, 255, 0]),
        "lag": torch.zeros(5, dtype=torch.long),
    }
    assert dictionary_oracle(x).tolist() == [IGNORE, IGNORE, 0, IGNORE, 255]
    x["kind"][0] = FILLER
    with pytest.raises(ValueError, match="unwritten"):
        dictionary_oracle(x)


def test_b_raw_binding_query_key_only():
    expected = [IGNORE] * 16
    expected[8], expected[13], expected[15] = 0, 255, 23
    assert b_oracle(B_TOY).tolist() == expected
    for invalid in [("QUERY", 1), ("WRITE", 5), ("WRITE", 1, 5, "QUERY", 1, 5)]:
        with pytest.raises(ValueError):
            b_oracle(invalid)


@pytest.mark.parametrize("lag_bin", LAG_BINS)
@pytest.mark.parametrize("n", LOADS)
def test_full_load_and_no_answer_channel(n, lag_bin):
    sample = generate_ak(n, seed=311, lag_bin=lag_bin)
    check_sample(sample)
    x = sample.public()
    assert set(x) == {"kind", "key", "value", "lag"}
    for field in [*x.values(), sample.targets]:
        assert field.dtype == torch.long and field.shape == (512,)
    writes = sample.kind == WRITE
    queries = sample.kind == QUERY
    assert torch.equal(sample.targets != -100, queries)
    assert torch.equal(dictionary_oracle(x), sample.targets)
    assert not sample.lag.any() and not sample.value[~writes].any()
    assert not sample.key[sample.kind == FILLER].any()
    assert sample.key.max() < TIME
    assert sample.n_writes == len(sample.key[writes].unique()) == n
    assert queries.sum() == len(sample.key[queries].unique()) == min(8, n)
    assert max(writes.nonzero()) < min(queries.nonzero())
    lo, hi = LAG_BINS[lag_bin]
    for q in sample.queries:
        assert q.load_at_query == n
        assert lo <= q.position - q.write_position <= hi
        assert q.intervening_writes == writes[q.write_position + 1 : q.position].sum()


def test_interleaved_load_and_training_prefix():
    samples = list(training_samples("A-K", seed=3, count=64))
    assert Counter((s.n_writes, s.split) for s in samples) == {
        (n, b): count for n in LOADS for b, count in (("near", 4), ("far", 3), ("long", 1))
    }
    assert any(q.load_at_query < s.n_writes for s in samples for q in s.queries)
    for s in samples:
        check_sample(s, full_load=False)
        for q in s.queries:
            assert q.load_at_query == (s.kind[: q.position] == WRITE).sum()
    for a, b in zip(samples, training_samples("A-K", seed=3, count=27)):
        assert all(torch.equal(a.public()[k], v) for k, v in b.public().items())


@pytest.mark.parametrize("stage,length", [("A3", 2048), ("A4", 8192)])
def test_extension_preserves_bindings_and_absolute_shift(stage, length):
    args = {"seed": 17, "phase": "confirmation", "count": 2}
    for base, known, distant in zip(
        *(iter_samples(name, **args) for name in ("A1-H1", stage + "-L", stage + "-D")), strict=True
    ):
        for x in (known, distant):
            check_sample(x)
            assert len(x.kind) == length and x.n_writes == 16
            assert torch.equal(x.targets[-512:], base.targets)
            assert sorted(
                zip(x.key[x.kind == WRITE].tolist(), x.value[x.kind == WRITE].tolist())
            ) == sorted(
                zip(base.key[base.kind == WRITE].tolist(), base.value[base.kind == WRITE].tolist())
            )
            assert all(q.load_at_query == 16 for q in x.queries)
        for field, data in known.public().items():
            assert not data[:-512].any()
            assert torch.equal(data[-512:], base.public()[field])
        assert all(length // 4 <= q.lag < length // 2 for q in distant.queries)
        assert [q.lag for q in known.queries] == [q.lag for q in base.queries]


def test_test_streams_and_manifest_audit():
    args = {"seed": 11, "phase": "screening", "count": 2}
    cases = list(iter_cases("A1", **args))
    ids = {c.case_id for c in cases}
    assert ids.isdisjoint(c.case_id for c in iter_cases("A2-H2-K", **args))
    assert {c.case_id for c in iter_cases("A1-H1", **args)} == {
        c.case_id for c in cases if c.sample.n_writes == 16
    }
    record = json.loads(json.dumps(manifest("A1", **args)))
    assert record["histories"] == 16
    assert record["cells"]["far/16"]["load/16"] == 16
    verify_manifest(record)
    record["sha256"] = "modified"
    with pytest.raises(ValueError, match="mismatch"):
        verify_manifest(record)
    x = cases[-1].sample
    with pytest.raises(ValueError, match="load"):
        check_sample(replace(x, queries=(replace(x.queries[0], load_at_query=1), *x.queries[1:])))


def test_answer_leak_rejected_even_if_correct():
    x = generate_ak(4, seed=5)
    x.value[x.kind == QUERY] = 1
    with pytest.raises(ValueError, match="payload"):
        check_sample(x)


def test_cell_fingerprint_and_realized_write_counts():
    args = {"seed": 11, "phase": "confirmation", "count": 3}
    h1 = manifest("A1-H1", **args)["cells"]["far/16"]
    assert h1 == manifest("A1", **args)["cells"]["far/16"]
    assert h1["sha256"] != manifest("A2-H2-K", **args)["cells"]["far/16"]["sha256"]
    assert h1["writes"] == 3 * 16
    assert sum(v for k, v in h1.items() if k.startswith("intervening/")) == h1["queries"]


def test_t0_far_validation_gate_uses_full_load():
    examples = list(iter_samples("A-K", seed=11, phase="validation", count=4))
    far = [x for x in examples if x.split == "far"]
    assert sum(x.n_writes == 16 for x in far) == 4
    for sample in far:
        check_sample(sample, full_load=True)


def test_long_supplement_is_training_only():
    records = manifest("A-K", seed=11, phase="train", count=4)["cells"]
    for n in LOADS:
        cell = records[f"long/{n}"]
        assert cell["histories"] == 1
        assert sum(cell.get(f"lag/{d}", 0) for d in range(256, 512)) == min(n, 8)
    for name, phase in (("A-K", "validation"), ("A1", "screening"), ("A2-H2-K", "confirmation")):
        for x in iter_samples(name, seed=11, phase=phase, count=4):
            assert all(q.lag <= 255 for q in x.queries)
