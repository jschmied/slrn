"""Only hand-built two-position histories. Never open a real data stream."""

import json
from hashlib import sha256
from pathlib import Path
from struct import pack

import pytest
import torch

from data import gain_audit as gain
from data import manifests
from data.synthetic import QUERY, WRITE, Sample
from eval import frozen
from slrn import checkpoint, train


def _toy(key, value, private="toy"):
    return Sample(
        torch.tensor([WRITE, QUERY]),
        torch.tensor([key, key]),
        torch.tensor([value, 0]),
        torch.tensor([0, 0]),
        torch.tensor([-100, len(private)]),
        (),
        private,
    )


@pytest.fixture
def toy(monkeypatch):
    # One odd update, then a second update completing the same 16-case block.
    monkeypatch.setattr(gain, "SCREENING_UPDATES", 1)
    monkeypatch.setattr(gain, "ESCALATION_UPDATES", 2)
    monkeypatch.setattr(gain, "_COUNT", 1)
    monkeypatch.setattr(gain, "_EXPLORATORY_PREFIXES", (1, 2))
    monkeypatch.setattr(gain, "_HELD", 1)

    direct = {
        11: (16, 1),
        11_000_000: (1, 2),
        11_000_001: (1, 3),
        11_200_000: (1, 2),  # excluded from both holdouts
        11_200_001: (1, 3),  # held out only for the short run
        11_200_002: (1, 4),  # held out for the long run
        11_300_000: (16, 5),
        **{12_000_000 + i: (1, 6) for i in range(64)},
        **{13_000_000 + i: (1, 7) for i in range(64)},
    }
    samples = {seed: _toy(key, seed) for seed, (_, key) in direct.items()}

    def generate(n, *, seed, lag_bin="far", full_load=True):
        assert (n, lag_bin, full_load) == (direct[seed][0], "far", True)
        return samples[seed]

    monkeypatch.setattr(gain, "generate_ak", generate)
    monkeypatch.setattr(gain, "_cpu_probes", lambda: iter(()))
    sizes = {
        "train": 16,
        "validation": 16,
        "A-Near": 8,
        "A1": 8,
        "A2-H2-K": 2,
        "A-Boundary": 4,
        "A1-sequence": 8,
    }
    streams = {}
    for seed in (11, 12, 22, 32, 42):
        for j, (name, size) in enumerate(sizes.items()):
            streams[seed, name] = [
                manifests.Case(f"{seed}-{name}-{i}", _toy(seed, 100 * j + i)) for i in range(size)
            ]

    calls = []

    def cases(name, *, seed, phase, count):
        assert count == 1
        if phase in ("train", "validation"):
            assert name == "A-K"
            name = phase
        else:
            assert phase == "screening"
        calls.append((seed, name))
        return iter(streams[seed, name])

    monkeypatch.setattr(checkpoint, "iter_cases", cases)
    monkeypatch.setattr(manifests, "iter_cases", cases)
    return samples, streams, calls


def _digest(cases):
    return sha256(b"".join(manifests.fingerprint(case) for case in cases)).hexdigest()


def test_single_pass_commitments(toy):
    samples, streams, calls = toy
    # The unconsumed second half of the prior block and rejected N1 candidate are safe.
    streams[12, "train"][0] = streams[11, "train"][8]
    streams[12, "train"][1] = manifests.Case("excluded", samples[11_200_000])
    result = json.loads(json.dumps(gain.audit(), allow_nan=False))
    assert result["data_seed"] == 12
    assert sorted(calls) == sorted(k for k in streams if k[0] <= 12)
    assert result["histories"]["seed 11 train"] == 8
    assert result["train_sha256"] == {
        "1": _digest(streams[12, "train"][:8]),
        "2": _digest(streams[12, "train"]),
    }
    expected = {}
    for recipe in frozen.recipes("A-K", 12, 1):
        name = "validation" if recipe["phase"] == "validation" else recipe["name"]
        cases = streams[12, name]
        expected[name] = {"recipe": recipe, "histories": len(cases), "sha256": _digest(cases)}
    frozen.verify(result["manifests"], expected)
    assert result["manifests"] == expected
    raw = b"".join(pack("<8q", WRITE, QUERY, 7, 7, 13_000_000 + i, 0, 0, 0) for i in range(64))
    assert result["calibration_input_sha256"] == sha256(raw).hexdigest()


@pytest.fixture
def replication(toy, monkeypatch):
    _, _, calls = toy
    original = gain.AuditedStreams().receipt()
    assert original.pop("data_seed") == 12
    raw = json.dumps(original, sort_keys=True, allow_nan=False).encode()
    monkeypatch.setattr(gain, "_SEED12_RECEIPT_SHA256", sha256(raw).hexdigest())
    calls.clear()
    return toy


def test_replication_commitments(replication):
    _, streams, calls = replication
    result = gain.AuditedStreams(data_seed=22).receipt()
    assert result["data_seed"] == 22
    assert calls == [k for k in streams if k[0] <= 22]
    assert result["histories"]["seed 12 train"] == 16
    assert result["histories"]["seed 22 train"] == 16
    assert result["train_sha256"] == {
        "1": _digest(streams[22, "train"][:8]),
        "2": _digest(streams[22, "train"]),
    }
    for recipe in frozen.recipes("A-K", 22, 1):
        name = "validation" if recipe["phase"] == "validation" else recipe["name"]
        assert result["manifests"][name]["recipe"] == recipe
        assert result["manifests"][name]["sha256"] == _digest(streams[22, name])


def test_replication_checks_original_receipt_before_seed_22(replication):
    _, streams, calls = replication
    streams[12, "train"][-1] = manifests.Case("changed", _toy(42, 42))
    with pytest.raises(ValueError, match="seed 12 audit receipt mismatch"):
        gain.audit(22)
    assert all(seed != 22 for seed, _ in calls)


@pytest.mark.parametrize(
    "prior", [(11, "validation"), (12, "train"), (12, "validation"), (12, "A1-sequence"), None]
)
def test_replication_overlap(replication, prior):
    samples, streams, _ = replication
    sample = samples[13_000_063] if prior is None else streams[prior][-1].sample
    streams[22, "train"][0] = manifests.Case("different ID", sample)
    with pytest.raises(ValueError, match="overlap: seed 22 train"):
        gain.audit(22)


def test_seed_22_receipt_pin():
    root = Path(__file__).resolve().parents[1]
    prior = root / "docs/results/ak-read-gain-replication-2026-12-18/gain-audit.json"
    assert train.digest(json.loads(prior.read_text())) == gain._SEED22_RECEIPT_SHA256


@pytest.fixture
def single_write(replication, monkeypatch):
    prior = gain.AuditedStreams(22).receipt()
    monkeypatch.setattr(gain, "_SEED22_RECEIPT_SHA256", train.digest(prior))
    replication[2].clear()
    return replication


def test_single_write_commitments(single_write):
    _, streams, calls = single_write
    screen = gain.AuditedStreams(32)
    assert calls == [k for k in streams if k[0] <= 32]
    digest = train.digest(screen.receipt())
    calls.clear()
    repeat = gain.AuditedStreams(42, screen_audit_sha256=digest)
    assert calls == list(streams)
    for seed, audit in ((32, screen), (42, repeat)):
        result = audit.receipt()
        assert result["data_seed"] == seed
        assert result["train_sha256"] == {
            "1": _digest(streams[seed, "train"][:8]),
            "2": _digest(streams[seed, "train"]),
        }
        assert {k: v for k, v in result["histories"].items() if k.startswith("seed ")} == {
            f"seed {s} {name}": 8 if (s, name) == (11, "train") else len(cases)
            for (s, name), cases in streams.items()
            if s <= seed
        }
        expected = {}
        for recipe in frozen.recipes("A-K", seed, 1):
            name = "validation" if recipe["phase"] == "validation" else recipe["name"]
            cases = streams[seed, name]
            expected[name] = {"recipe": recipe, "histories": len(cases), "sha256": _digest(cases)}
        assert result["manifests"] == expected
        result["histories"].clear()
        assert audit.receipt()["histories"]


@pytest.mark.parametrize("seed", [12, 22, 32])
def test_screen_digest_only_for_repeat(toy, seed):
    with pytest.raises(ValueError, match="screen_audit_sha256"):
        gain.AuditedStreams(seed, screen_audit_sha256="0" * 64)
    assert not toy[2]


@pytest.mark.parametrize("bad", [None, "", "0" * 63, "g" * 64, b"a" * 64, {}, True])
def test_repeat_requires_digest_before_data(toy, monkeypatch, bad):
    monkeypatch.setattr(gain, "generate_ak", lambda *a, **k: pytest.fail("opened data"))
    for entry in (gain.audit, gain.AuditedStreams):
        with pytest.raises(ValueError, match="screen_audit_sha256"):
            entry(42, screen_audit_sha256=bad)


@pytest.mark.parametrize("seed", [12, 22])
def test_single_write_checks_prior_receipts_in_order(single_write, seed):
    _, streams, calls = single_write
    # Change only the last ID, leaving the public history unchanged.
    cases = streams[seed, "A1-sequence"]
    cases[-1] = manifests.Case("changed", cases[-1].sample)
    with pytest.raises(ValueError, match=f"seed {seed} audit receipt mismatch"):
        gain.AuditedStreams(32)
    assert calls == [k for k in streams if k[0] <= seed]


@pytest.mark.parametrize("change", ["wrong digest", "omit seed", "train", "A1-sequence"])
def test_repeat_checks_exact_screen_before_seed_42(single_write, change):
    _, streams, calls = single_write
    screen = gain.AuditedStreams(32).receipt()
    calls.clear()
    if change == "omit seed":
        del screen["data_seed"]
    elif change == "wrong digest":
        screen = {}
    else:
        cases = streams[32, change]
        cases[-1] = manifests.Case("changed", cases[-1].sample)
    with pytest.raises(ValueError, match="seed 32 audit receipt mismatch"):
        gain.AuditedStreams(42, screen_audit_sha256=train.digest(screen))
    assert calls == [k for k in streams if k[0] <= 32]


@pytest.mark.parametrize(
    "seed, prior",
    [
        (32, (22, "train")),
        (32, (22, "A1-sequence")),
        (32, (32, "train")),
        (42, None),
        (42, (12, "train")),
        (42, (22, "validation")),
        (42, (32, "train")),
        (42, (32, "A1-sequence")),
        (42, (42, "A1")),
    ],
)
def test_single_write_overlap(single_write, seed, prior):
    samples, streams, _ = single_write
    digest = train.digest(gain.AuditedStreams(32).receipt()) if seed == 42 else None
    sample = samples[13_000_063] if prior is None else streams[prior][-1].sample
    streams[seed, "A1-sequence"][-1] = manifests.Case("different ID", sample)
    with pytest.raises(ValueError, match=f"overlap: seed {seed} A1-sequence"):
        gain.AuditedStreams(seed, screen_audit_sha256=digest)


@pytest.mark.parametrize("stream", [(32, "train"), (32, "A1"), (42, "train"), (42, "validation")])
def test_repeat_rejects_truncation(single_write, stream):
    _, streams, calls = single_write
    digest = train.digest(gain.AuditedStreams(32).receipt())
    calls.clear()
    streams[stream].pop()
    with pytest.raises(ValueError, match="incomplete|history count"):
        gain.AuditedStreams(42, screen_audit_sha256=digest)
    assert calls[-1] == stream


@pytest.mark.parametrize("seed", [11, 21, 31, 41, 52, 12.0, 22.0, 32.0, 42.0, "22", True, None])
def test_invalid_data_seed(toy, seed):
    for entry in (gain.audit, gain.AuditedStreams):
        with pytest.raises(ValueError, match="data_seed"):
            entry(seed)
    assert not toy[2]


@pytest.mark.parametrize(
    "prior",
    [11, 11_000_001, 11_200_001, 11_200_002, 11_300_000, 12_000_063, 13_000_063],
)
def test_direct_history_overlap_in_escalation(toy, prior):
    samples, streams, _ = toy
    streams[12, "train"][-1] = manifests.Case("new", samples[prior])
    with pytest.raises(ValueError, match="overlap: seed 12 train"):
        gain.audit()


@pytest.mark.parametrize(
    "seed, source, destination",
    [
        (11, "train", "validation"),
        (11, "validation", "train"),
        (11, "A1-sequence", "A1"),
        (12, "train", "train"),
        (12, "train", "validation"),
        (12, "train", "A-Boundary"),
        (12, "validation", "A1"),
        (12, "A1", "A1"),
    ],
)
def test_only_public_tensors_determine_overlap(toy, seed, source, destination):
    _, streams, _ = toy
    sample = streams[seed, source][0].sample
    duplicate = _toy(int(sample.key[0]), int(sample.value[0]), private="different")
    streams[12, destination][-1] = manifests.Case("different ID", duplicate)
    with pytest.raises(ValueError, match="public history overlap"):
        gain.audit()


def test_calibration_disjoint_from_prior(toy):
    samples, streams, _ = toy
    samples[13_000_000] = streams[11, "A-Near"][-1].sample
    with pytest.raises(ValueError, match="overlap: calibration"):
        gain.audit()


@pytest.mark.parametrize("stream", [(11, "validation"), (12, "train"), (12, "A1-sequence")])
def test_truncated_stream_fails_closed(toy, stream):
    _, streams, _ = toy
    streams[stream].pop()
    with pytest.raises(ValueError, match="incomplete|history count"):
        gain.audit()


def test_protocol_counts():
    assert (gain.SCREENING_UPDATES, gain.ESCALATION_UPDATES, gain.BATCH_SEQUENCES) == (977, 2442, 8)
    assert gain._COUNT == 1000
    assert gain._EXPLORATORY_PREFIXES == (1960, 7816)
    assert gain._HELD == 256


@pytest.mark.parametrize("stream", [(12, "train"), (11, "A1")])
def test_unexpected_pair_fails_closed(toy, stream):
    _, streams, _ = toy
    streams[stream][0] = manifests.Case("pair", _toy(5, 6), _toy(5, 7))
    with pytest.raises(ValueError, match="unexpected paired case"):
        gain.audit()


def test_cpu_probe_coverage(monkeypatch):
    def generate(n, *, seed):
        assert n == 1
        return _toy(seed, 0)

    monkeypatch.setattr(gain, "generate_ak", generate)
    probes = list(gain._cpu_probes())
    assert len(probes) == 8 + 984 + 2 * 256 + 256
    assert {s.key[0].item() for name, s in probes if name == "gradient probe"} == set(
        range(11_010_000, 11_010_008)
    )
    assert sorted(s.value[0].item() for _, s in probes[8:16]) == [5 + 29 * i for i in range(8)]
    assert probes[-1][1].key[0] == 11_200_255
