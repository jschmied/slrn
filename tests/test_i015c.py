import numpy as np
import torch

from slrn import i015b, i015c


def test_labels_match_reference_generator():
    data = i015b.gen(500, 1, 20, seed=3)
    toks, qs, ys = i015b.pack(data, 20)
    perm = i015c.final_perm(toks.numpy(), i015c.ALPHABETS["transp10"])
    np.testing.assert_array_equal(perm[np.arange(len(qs)), qs.numpy()], ys.numpy())


def test_reference_cell_matches_reference_model():
    torch.manual_seed(0)
    ref = i015b.PureSpinorS5()
    ours = i015c.Tracker(10, 8, "refl", "learned", "query5", 8.0)
    ours.load_state_dict(ref.state_dict())
    toks, qs, _ = i015b.pack(i015b.gen(64, 1, 32, seed=5), 32)
    pairs = toks[:, 0::2] * 11 + toks[:, 1::2]
    want = ref.forward_train(pairs, qs)
    torch.testing.assert_close(ours(toks, qs)[0], want, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ours(toks, qs, pairs=False)[0], want, atol=1e-5, rtol=1e-5)


def test_nearid_init_and_odd_lengths():
    m = i015c.Tracker(119, 2, "exp_nearid", "fixed", "perm120", 4.0)
    r = m.rotations()[:-1]
    assert abs((r - torch.eye(6)).square().mean().item() - 0.01) < 1e-3
    toks = torch.randint(119, (7, 5))
    q = torch.zeros(7, dtype=torch.long)
    torch.testing.assert_close(m(toks, q)[0], m(toks, q, pairs=False)[0], atol=1e-5, rtol=1e-5)


def test_cells_flip_exactly_one_switch():
    c = i015c.cells()
    assert len(c) == 2 + 2 * len(i015c.FACTORS) + 1
    for f in i015c.FACTORS:
        for side, base in (("his", i015c.HIS), ("m7", i015c.M7)):
            diff = [k for k in base if c[f"{side}-{f}"][k] != base[k]]
            assert diff == [f]


def test_every_cell_smokes():
    for name, cfg in i015c.cells().items():
        row = i015c.run_cell(name, cfg, 1, "cpu", smoke=True)
        assert np.isfinite(row["final_loss"]) and row["orth_err"] < 1e-4


def test_m7_long_changes_only_the_schedule(tmp_path):
    from slrn import m7_long, m7_run

    for alphabet in m7_run.ALPHABETS:
        base, long = m7_run.protocol(alphabet, 1, "cpu"), m7_long.protocol(alphabet, 1, "cpu")
        assert len(long["steps"]) == 47 * len(base["steps"])
        assert set(long["steps"]) == set(base["steps"])
        assert long["sources"].pop("slrn/m7_long.py")
        assert {k: v for k, v in long.items() if k not in ("steps", "budget_scale")} == {
            k: v for k, v in base.items() if k != "steps"
        }
    assert m7_long.protocol("full", 0, "cpu") == m7_run.protocol("full", 0, "cpu")


def test_m7_spinor_sidecar_is_checked(tmp_path, monkeypatch):
    import json
    import sys

    import pytest

    from slrn import m7_run, m7_spinor, track_b_run

    for name in ("ARMS", "Tracker", "score"):  # main() patches these; restore after the test
        monkeypatch.setattr(m7_run, name, getattr(m7_run, name))
    out = tmp_path / "s"
    monkeypatch.setattr(sys, "argv", ["m7_spinor", "gen", str(out), "--rep", "0"])
    m7_spinor.main()
    h = track_b_run.sha(out / "report.json")
    monkeypatch.setattr(sys, "argv", ["m7_spinor", "verify", str(out), "--hash", h])
    m7_spinor.main()
    (out / "state_bytes.json").write_text(json.dumps({"SO4": 48, "PS6x2": 48, "PS6x8": 1}))
    with pytest.raises(ValueError, match="disagrees"):
        m7_spinor.main()


def test_m7_long_across_full_ands_both_reps(tmp_path, monkeypatch):
    import pytest

    from slrn import m7_long, m7_run

    def fake(rep_pass):
        def verify(out, h):
            rep = int(out.name[-1])
            arms = {
                a: {"scores": {"128": {"pass": rep_pass[rep]}, "512": {"pass": False}}}
                for a in m7_run.ARMS
            }
            return m7_long.protocol("full", rep, "cuda"), {"arms": arms}

        return verify

    monkeypatch.setattr(m7_run, "verify", fake({1: True, 2: True}))
    assert all(m7_long.across_full(tmp_path, ["a", "b"]).values())
    monkeypatch.setattr(m7_run, "verify", fake({1: True, 2: False}))
    assert not any(m7_long.across_full(tmp_path, ["a", "b"]).values())
    with pytest.raises(ValueError):
        m7_long.across_full(tmp_path, ["a"])
