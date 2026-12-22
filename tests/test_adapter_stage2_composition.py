"""Only synthetic and training fixtures. No pilot development inference."""

import json
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from test_adapter_stage2 import setup_tiny, tiny

from slrn.adapter.stage0 import sha
from slrn.adapter.stage1 import Progress
from slrn.adapter.stage2_composition import experiment as ex
from slrn.adapter.stage2_composition import inference as inf
from slrn.adapter.stage2_composition import metrics
from slrn.adapter.stage2_composition.inputs import GOLD, NO, PAIRS, YES, Trial, roles
from slrn.adapter.stage2_composition.memory import assemble, read, separated
from slrn.adapter.stage2_composition.protocol import PLAN
from slrn.adapter.stage2_composition.runner import execute
from slrn.adapter.stage2_fresh.protocol import RATIO
from slrn.adapter.stage2_h2.bridge import Relative


def fake_trials():
    cases, writers = tiny("train", 16)
    group = []
    for i, (case, w) in enumerate(zip(cases, writers, strict=True)):
        slots, codes = roles(i, case.history)
        assert slots[0] < slots[1] if i % 2 == 0 else slots[0] > slots[1]
        assert len(set(codes) - set(case.history.labels)) == 4
        row = case.row
        writes = []
        for pair in ((2, 3), (0, 3), (1, 3), (2, 0), (2, 1), *PAIRS):
            ids = list(row.original)
            for s, k in zip(slots, pair, strict=True):
                ids[row.writes[s]] = codes[k] + 20
            writes.append(tuple(ids))
        cues = (2, 4) if i // 2 % 2 == 0 else (4, 2)
        group.append(
            Trial(
                i,
                slots,
                tuple(x + 20 for x in codes),
                tuple(x + 20 for x in case.history.labels),
                case.permutation,
                row.writes,
                tuple(writes),
                w,
                tuple(w.sequences[j] for j in slots),
                (1, 7, 3, 6, 3, 2),
                cues,
                tuple((1, 7, 3, 20 + codes[j], 6, 3, 20 + codes[k], 2) for j, k in PAIRS),
            )
        )
    return group


def test_positions_and_isolated_assembly():
    assert sha(Path("docs/adapter-stage2-composition.md")) == PLAN
    cues = torch.tensor([[2, 5], [6, 1]])
    mask = inf.blocked(cues, 8)
    for i in range(2):
        for j in range(8):
            assert [k for k in range(8) if mask[i, 0, j, k]] == [
                k for k in range(j + 1) if k == j or k not in cues[i]
            ]
    rows = torch.arange(2 * 9 * 16).reshape(2, 9, 16, 1).float()
    bank = assemble(rows, cues)
    keys = torch.eye(16).expand(2, -1, -1)
    q = keys[torch.arange(2)[:, None], cues]
    v, slots = read(keys, q, bank)
    assert torch.equal(slots, cues) and separated(v)
    assert not separated(read(keys, q.flip(1), bank)[0])
    for i in range(2):
        for j, (a, b) in enumerate(PAIRS):
            for k in range(16):
                source = {int(cues[i, 0]): 1 + a, int(cues[i, 1]): 3 + b}.get(k, 0)
                assert bank[i, j, k] == rows[i, source, k]
    arms = inf.interventions({"both": v})
    assert torch.equal(arms["donor_a"][:, :, 0], v.flip(0)[:, 1:2, 0].expand(-1, 4, -1))
    assert torch.equal(arms["swapped"], v.flip(2))


@torch.no_grad()
def test_tiny_qwen_and_negative_paths(monkeypatch):
    for k, val in {"YES": 19, "NO": 17, "GOLD": (19, 17, 17, 19)}.items():
        monkeypatch.setattr(inf, k, val)
    group = fake_trials()
    model, head, probes, _ = setup_tiny()
    readers = {k: Relative(model, RATIO).eval().requires_grad_(False) for k in ("L", "H")}
    before = ex.fingerprint(model, readers, probes)
    out, reads = inf.references(model, head, probes, readers, group)
    assert out["single_top"].shape == (16, 2, 2)
    assert np.array_equal(out["selected"], [t.slots for t in group])
    scores = inf.compare(model, readers, group, reads)
    assert np.array_equal(scores["masked/yes"], scores["masked_bypass/yes"])
    assert np.array_equal(scores["H/yes"], scores["bypass/yes"])
    assert (scores["both/relative"] > 0).all() and not scores["zero/relative"].any()
    assert (scores["both/yes"] != scores["zero/yes"]).any()
    assert ex.fingerprint(model, readers, probes) == before
    readers["L"].weight.data[0, 0] += 1
    assert ex.fingerprint(model, readers, probes) != before
    with pytest.raises(ValueError, match="isolation"):
        inf.invariant("a_only", torch.arange(24).reshape(4, 6))
    with pytest.raises(ValueError, match="cue"):
        inf.compare(model, readers, [bad_cue(t) for t in group], reads)


def bad_cue(t):
    from dataclasses import replace

    return replace(t, cues=(2, 5))


def synth(n, key, m):
    m = np.broadcast_to(m, (n, 4)).copy()
    f = np.where(m > 0, YES, NO)
    return {
        key + "/" + k: x
        for k, x in {
            "margin": m,
            "yes": m,
            "no": np.zeros_like(m),
            "forced": f,
            "top": f,
            "gold": np.tile(GOLD, (n, 1)),
            "nll": np.ones_like(m),
        }.items()
    }


def good_data():
    idx = np.arange(128)
    slots = np.tile([0, 2], (128, 1))
    refs = {
        "index": idx,
        "donor": idx ^ 1,
        "slots": slots,
        "selected": slots,
        "other_selected": slots,
        "signals": np.zeros((128, 4, 2, 8)),
        "single_gold": np.tile([10, 11], (128, 2, 1)),
        "single_top": np.tile([10, 11], (128, 2, 1)),
        "single_nll": np.ones((128, 2, 2)),
        "codes": np.tile([10, 11, 12, 13], (128, 1)),
        "labels": np.tile(np.arange(20, 36), (128, 1)),
        "permutation": np.tile(np.arange(16) ^ 1, (128, 1)),
    }
    refs.update(synth(128, "explicit", [1, -1, -1, 1]))
    d = {}
    for arm in inf.ARMS:
        d.update(synth(128, arm, [1, -1, -1, 1] if arm == "both" else 0))
    return refs, d


def test_recount_and_pair_draws():
    refs, d = good_data()
    d.update(synth(128, "both", np.where(np.arange(128)[:, None] < 39, [1, -1, -1, 1], 0)))
    r = metrics.recount(refs, d)
    assert r["passed"] and r["pairs_with_success"] == 20
    assert r["rows"]["both"]["full"]["strict"] == 39
    assert r["retained_relation"]["other"] == 256
    assert len(r["bounds"]) == 6
    w = (np.arange(128) < 39).reshape(-1, 2).mean(1)
    draws = np.random.default_rng(98).integers(0, 64, (100000, 64), dtype=np.int32)
    expected = np.quantile(w[draws].mean(1), 0.05 / 6)
    for k, x in r["bounds"].items():
        mult = {"forced_minus_half": 0.5, "interaction": 2}.get(k, 1)
        assert x["lower"] == expected * mult
    d.update(synth(128, "a_only", [1, -1, -1, 1]))
    with pytest.raises(ValueError, match="leakage"):
        metrics.recount(refs, d)
    refs["donor"][0] = 0
    with pytest.raises(ValueError, match="pairs"):
        metrics.reference_report(refs)


def test_reference_thresholds_and_stops():
    refs, d = good_data()
    for j in (0, 1):
        refs["single_top"][:51, j, :] = 0
    margins = refs["explicit/margin"].copy()
    margins.flat[:102] *= -1
    refs.update(synth(128, "explicit", margins))
    assert metrics.reference_report(refs)["passed"]
    refs["single_top"][51, 1, 0] = 0
    margins.flat[102] *= -1
    refs.update(synth(128, "explicit", margins))
    r = metrics.recount(refs)
    assert r["references"]["misses"] == ["explicit", "B"] and not r["comparison_scored"]
    with pytest.raises(ValueError, match="after reference miss"):
        metrics.recount(refs, d)


@pytest.mark.parametrize("passed", [True, False])
def test_two_phases_and_archive(tmp_path, monkeypatch, passed):
    model, head, probes, _ = setup_tiny()
    group = fake_trials()
    from dataclasses import replace

    cases = [replace(group[i % 16], index=i) for i in range(128)]
    phases = []

    def reference(m, h, p, r, g):
        phases.append("ref")
        gold = np.array([t.codes[:2] for t in g])[:, None].repeat(2, axis=1)
        slots = np.array([t.slots for t in g])
        v = torch.ones((16, 4, 2, 8))
        out = {
            "single_top": gold if passed else gold * 0,
            "single_gold": gold,
            "signals": v.numpy(),
            "single_nll": np.zeros_like(gold),
            "selected": slots,
            "other_selected": slots,
        }
        out.update(synth(16, "explicit", [1, -1, -1, 1]))
        return out, {"both": v}

    def comparison(*args):
        phases.append("cmp")
        return {k: x[:16] for k, x in good_data()[1].items()}

    monkeypatch.setattr(ex, "references", reference)
    monkeypatch.setattr(ex, "compare", comparison)
    (tmp_path / "manifest.json").write_text("{}")
    result = ex.run(
        model, head, probes, {}, group, cases, tmp_path, Progress(tmp_path), time.monotonic() + 600
    )
    assert phases == ["ref", "cmp"] + ["ref"] * 8 + (["cmp"] * 8 if passed else [])
    assert result["comparison_scored"] == passed
    assert result["decision"] == "stop_for_review" and result["frozen"]
    assert bool(list(tmp_path.glob("comparison-*.npz"))) == passed
    json.dumps(result, allow_nan=False)


def test_budget_and_output_boundary(tmp_path):
    assert ex.budget(10, 137.5)["admitted"] and not ex.budget(10, 137.49)["admitted"]
    with pytest.raises(ValueError, match="outside inputs"):
        execute(Namespace(out=tmp_path / "child", snapshot=tmp_path))
    assert not (tmp_path / "child").exists()
