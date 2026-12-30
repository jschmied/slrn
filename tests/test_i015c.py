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
