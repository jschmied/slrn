"""I-034e tests on the smoke seed 891823 only; the panel seed 891822 is never drawn here."""

import numpy as np
import pytest
import torch

from slrn import ec6
from slrn import ec6_solver as solver
from slrn import i034c
from slrn import i034e as e

S = e.SMOKE_SEED


@pytest.fixture(scope="module")
def panel():
    return e.build_panel(S, smoke=True)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(S)
    return i034c.create_model(S, "11", "cpu").eval()


def _rows(panel, name, okey="common0"):
    out = []
    for c in panel["contexts"]:
        for side, slots in enumerate(c["variants"][name][okey]):
            out.append((c["sides"][side], slots))
    return out


def _enc(rows):
    enc = [e.encode_slots(ep, slots) for ep, slots in rows]
    return tuple(np.stack([r[k] for r in enc]) for k in range(3))


def test_encode_slots_matches_ec6(panel):
    from dataclasses import replace
    for ep, slots in _rows(panel, "M0"):
        recs = tuple(r for _, r, _ in slots)
        x, m, q, _ = ec6.encode_episodes([replace(ep, observations=recs)])
        x2, m2, q2 = e.encode_slots(ep, slots)
        assert np.array_equal(x[0], x2) and np.array_equal(m[0], m2) and np.array_equal(q[0], q2)


def test_replay_parity_and_masked_filler_parity(panel, model):
    x, m, q = _enc(_rows(panel, "M0"))
    assert e.parity(model, x, m, q) < e.PARITY_TOL
    xm, mm, qm = _enc(_rows(panel, "F3mask_W3"))
    z13 = e.replay(model, x, m, q)[0]
    z20 = e.replay(model, xm, mm, qm)[0]
    assert np.array_equal(z13, z20)  # masked appended fillers reproduce the 13-record logits


def test_masks_change_what_they_should(panel, model):
    rows = _rows(panel, "M0")
    x, m, q = _enc(rows)
    block = np.stack([e._slot_mask(s, {"word"}) for _, s in rows])
    assert block.sum(1).tolist() == [3] * len(rows)
    z0 = e.replay(model, x, m, q)[0]
    za = e.replay(model, x, m, q, block=block)[0]
    zq = e.replay(model, x, m, q, block=block, query_only=True)[0]
    assert not np.allclose(z0, za) and not np.allclose(za, zq)
    # blocking padding-only columns changes nothing
    nob = np.zeros_like(block)
    assert np.allclose(e.replay(model, x, m, q, block=nob)[0], z0, atol=1e-6)
    zp = e.replay(model, x, m, q, zero_pos=True)[0]
    assert not np.allclose(zp, z0)


def test_variants_certified_and_constructed_as_registered(panel):
    assert panel["contexts"] and not panel["excluded"]
    for c in panel["contexts"]:
        v = c["variants"]
        for name in ("M0", "M7", "F3vis_W0", "F3gap_W3", "F4first_W3", "F5_3op", "line_only"):
            assert name in v
        for side, ep in enumerate(c["sides"]):
            base = v["M7"]["common0"][side]
            assert len(base) == 13 and sum(ro == "line" for _, _, ro in base) == 7
            gap = v["F3gap_W3"]["common0"][side]
            assert len(gap) == 20 and sum(r is not None for _, r, _ in gap) == 13
            first = [ro for _, _, ro in v["F4first_W3"]["common0"][side]]
            assert first[:3] == ["word"] * 3 and "word" not in first[3:]
            three = [r for _, r, ro in v["F5_3op"]["common0"][side] if ro == "word3"]
            assert len(three) == 3 and all(len(r[1]) == 3 for r in three)
            if c["f6_eligible"]:
                a, b = v["F6_A"]["common0"][side][-1][1], v["F6_B"]["common0"][side][-1][1]
                assert a[1][1] == ep.q_op and b[1][1] != ep.q_op and a[0] == b[0]
                assert a[1][0] == b[1][0]
                for w in (a, b):  # redundant: the word's fact is implied by present directs
                    obs = [r for _, r, _ in v["M7"]["common0"][side]]
                    assert solver.satisfies_all_observations(ep.base_table, obs + [w])


def test_common_orders_share_one_permutation_across_sizes(panel):
    for c in panel["contexts"]:
        for side in (0, 1):
            k13 = [k for k, _, _ in c["variants"]["M0"]["common1"][side]]
            k20 = [k for k, _, _ in c["variants"]["F3vis_W3"]["common1"][side]][:13]
            assert k13 == k20


def test_full_access_mask_matrix(panel, model):
    masks = [c for c in e.CONTRASTS if c[0].startswith("mask_")]
    assert len(masks) == 16
    for _, ref, _, opt in masks:
        for ep, slots in _rows(panel, ref):
            b = e.option_block(opt, slots)
            assert b.sum() == 3
            if opt.startswith("fillers"):
                assert np.flatnonzero(b).tolist() == [13, 14, 15]
    ev = e.evaluate(model, panel)
    assert all((ref, opt) in ev["res"] for _, ref, _, opt in masks)


def _red(ok, forced):
    side = {"forced": forced, "target_margin": 0.0}
    return {"pairs": list(range(len(ok))), "ok": ok, "both_per_pair": np.mean(ok, 1).tolist(),
            "A": side, "B": side}


def test_rescues_and_harms_on_matched_draws():
    ref = [[1, 1, 0, 0]] * 32
    var = [[0, 0, 1, 1]] * 32
    red = {"M0|None": _red(ref, 1.0), "M7|None": _red(ref, 1.0), "F6_B|None": _red(ref, 2.0),
           "F6_A|None": _red(var, 2.0)}
    c = e.contrasts(red)["F6_final_op"]
    assert c["delta_both"] == 0 and c["rescues"] == 16 and c["harms"] == 16


def test_side_counts_are_per_draw(panel, model):
    red = e.reduce(panel, e.evaluate(model, panel))
    r = red["M0|None"]
    assert r["n_draws"] == 4 and r["A"]["n"] == len(panel["contexts"])
    assert r["A"]["raw_draw_totals"]["n"] == 4 * len(panel["contexts"])


def test_weighted_path_parity_is_checked(panel, model, monkeypatch):
    real = e.replay

    def bad(*a, **k):
        z, att, st = real(*a, **k)
        return (z + 1.0 if k.get("weights") else z), att, st
    monkeypatch.setattr(e, "replay", bad)
    with pytest.raises(ValueError, match="parity"):
        e.evaluate(model, panel, weights=True)


def test_portable_load_model(tmp_path, model):
    sd = model.state_dict()
    torch.save(sd, tmp_path / "ok.pt")
    e.load_model(tmp_path / "ok.pt")
    bad = {**sd, "extra": torch.zeros(1)}
    torch.save(bad, tmp_path / "key.pt")
    k = next(iter(sd))
    torch.save({**sd, k: sd[k].double()}, tmp_path / "dtype.pt")
    nan = sd[k].clone()
    nan.view(-1)[0] = float("nan")
    torch.save({**sd, k: nan}, tmp_path / "nan.pt")
    for name in ("key", "dtype", "nan"):
        with pytest.raises(ValueError):
            e.load_model(tmp_path / f"{name}.pt")


def test_optional_variant_failure_keeps_the_pair(monkeypatch):
    def boom(ep, rec):
        raise ValueError("no valid c")
    monkeypatch.setattr(e, "three_op", boom)
    p = e.build_panel(S, smoke=True)
    assert p["contexts"] and not p["excluded"]
    assert all("F5_3op" not in c["variants"] and "M0" in c["variants"] for c in p["contexts"])
    assert {x["variant"] for x in p["variant_exclusions"]} == {"F5_3op"}


def test_attention_summary_sums_and_orders(panel, model):
    ev = e.evaluate(model, panel, weights=True)
    a = e.attention_summary(ev)
    assert {"M0|common", "M7|raw", "F3vis_W0|independent"} <= set(a)
    assert a["M0|common"]["layer1"]["self"] is not None
    assert a["M0|common"]["layer1"]["filler"] is None
    c = e.cosine_summary(ev)
    assert "common|layer2" in c


def test_nan_reference_fails_parity(panel, model, monkeypatch):
    real = model.forward

    def nan_fwd(*a):
        z = real(*a).clone()
        z[:, 0] = float("nan")
        return z
    monkeypatch.setattr(model, "forward", nan_fwd)
    with pytest.raises(ValueError, match="nonfinite reference"):
        e.evaluate(model, panel)


def test_contrast_side_stats_use_matched_pairs():
    ok_a = [[1, 1, 1, 1]] * 31 + [[0, 0, 0, 0]]
    ok_b = [[1, 1, 1, 1]] * 31 + [[1, 1, 1, 1]]
    t = np.zeros(33, dtype=int)

    def rec(ok, pairs):
        z = np.full((len(pairs), 4, 2, 9), -5.0)
        for i, row in enumerate(ok):
            for d, v in enumerate(row):
                z[i, d, :, 0 if v else 1] = 5.0
        r = {"pairs": pairs, "ok": ok, "both_per_pair": np.mean(ok, 1).tolist(), "zab": z,
             "targets": t[: len(pairs)]}
        r["A"] = r["B"] = {"forced": 0.0, "target_margin": 0.0}
        return r
    base = rec([[1, 1, 1, 1]] * 32, list(range(32)))
    red = {"M0|None": base, "M7|None": base,
           "F6_A|None": rec(ok_a[:31], list(range(31))),
           "F6_B|None": rec(ok_b, list(range(32)))}
    c = e.contrasts(red)["F6_final_op"]
    assert c["n_pairs"] == 31 and c["delta_both"] == 0
    assert c["delta_forced_A"] == 0 and c["delta_forced_B"] == 0


def test_disjoint_or_missing_optional_arms():
    def rec(pairs):
        return {"pairs": pairs, "ok": [[1, 1, 1, 1]] * len(pairs),
                "both_per_pair": [1.0] * len(pairs),
                "A": {"forced": 0.0, "target_margin": 0.0},
                "B": {"forced": 0.0, "target_margin": 0.0}}
    base = rec(list(range(32)))
    red = {"M0|None": base, "M7|None": base, "F6_A|None": rec([1]), "F6_B|None": rec([2])}
    c = e.contrasts(red)["F6_final_op"]
    assert c["label"] == "UNRESOLVED" and c["n_pairs"] == 0
    red.pop("F6_A|None")
    assert e.contrasts(red)["F6_final_op"]["label"] == "UNRESOLVED"
    red["F6_A|None"] = rec([1])
    red.pop("F6_B|None")  # B-only failure
    assert e.contrasts(red)["F6_final_op"]["label"] == "UNRESOLVED"
    import json
    json.dumps(e.contrasts(red), allow_nan=False)


def test_classify_table():
    c = e.classify
    assert c(10, 5, 3, 1.0, 2.0, 10, 32) == "ASSOCIATED"
    assert c(-10, -5, -3, 1.0, 2.0, 20, 32) == "ASSOCIATED"
    assert c(10, 5, 0, 1.0, 2.0, 10, 32) == "MIXED"  # one side's forced delta is zero
    assert c(-20, 5, 3, 1.0, 2.0, 25, 32) == "MIXED"  # sign disagreement
    assert c(1, 0, 0, 0.05, 2.0, 10, 32) == "SMALL OBSERVED EFFECT"
    assert c(1, 0, 0, 0.5, 2.0, 10, 32) == "MIXED"
    assert c(0, 0, 0, 0.0, 2.0, 0, 32) == "ONE-SIDED"
    assert c(0, 0, 0, 0.0, 2.0, 32, 32) == "ONE-SIDED"
    assert c(10, 5, 3, 1.0, 2.0, 10, 31) == "UNRESOLVED"
    assert c(0, 0, 0, 0.0, 0.0, 0, 32) == "ONE-SIDED"  # boundary rule survives a zero span
    assert c(0, 0, 0, 0.0, 0.0, 32, 32) == "ONE-SIDED"
    assert c(1, 0, 0, 0.0, 1e-10, 15, 32) == "SMALL OBSERVED EFFECT"
    assert c(1, 0, 0, 0.0, 0.0, 15, 32) == "MIXED"  # strict inequality at exactly zero span


def _stub(monkeypatch, selftest_paths=True):
    drawn = []
    monkeypatch.setattr(e, "PANEL_SEED", S)
    monkeypatch.setattr(e, "pinned_paths", lambda: {})
    monkeypatch.setattr(e, "pinned_fingerprints", lambda: set())
    monkeypatch.setattr(e, "build_panel", lambda sd, smoke=False: drawn.append(sd) or
                        {"contexts": [], "excluded": [], "variant_exclusions": []})
    return drawn


def test_ledger_trap_and_concurrent_caller(monkeypatch, tmp_path):
    log = tmp_path / "exp.md"
    log.write_text(f"- RESERVED {S}\n")
    drawn = _stub(monkeypatch)
    e.run(tmp_path / "a.json", exposure_log=log, steps=())
    assert drawn == [S] and log.read_text().count("DRAWN") == 1
    with pytest.raises(ValueError, match="already drawn"):
        e.run(tmp_path / "b.json", exposure_log=log, steps=())
    assert drawn == [S]
    with pytest.raises(ValueError, match="not reserved"):
        e._exposure_ok("", S, log)


@pytest.mark.skipif(not e.RUN.exists(), reason="integration: needs the GB10 I-034c ledger")
def test_pins_and_real_parity(panel):
    paths = e.pinned_paths()
    assert len(paths) == 24
    m = e.load_model(paths[891691, 100000][0])
    x, mk, q = _enc(_rows(panel, "M0"))
    assert e.parity(m, x, mk, q) < e.PARITY_TOL
    assert len(e.pinned_fingerprints()) > 10000
