"""CPU-only tests. Exercise no formal training or held-out seed."""

import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from slrn import ec6
from slrn import ec6_x4r as pilot
from slrn import i034c as study
from slrn import i034c_probe as p


@pytest.fixture(autouse=True)
def train_only(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("held-out generation or sealed audit")

    original = ec6.generate_train_pool

    def guard(seed, *args, **kwargs):
        assert seed in (891681, 891682) and kwargs["per_slice"] == 24
        return original(seed, *args, **kwargs)

    monkeypatch.setattr(ec6, "generate_train_pool", guard)
    monkeypatch.setattr(ec6, "generate_eval_suite", forbidden)
    monkeypatch.setattr(pilot, "run_sealed_overlap_check", forbidden)
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.use_deterministic_algorithms(deterministic)
    torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def suite():
    return pilot.build_pilot_check_suite(891695, smoke=True)


def test_augmentation_matches_original_on_mixed_batches(suite):
    pool = [e for group in suite[0].values() for e in group]
    rng, reference = np.random.default_rng(128), np.random.default_rng(128)
    for e in pool:
        actual, cols = p.augment(e, rng, True, True)
        assert actual == ec6.relabel_episode(e, reference)
        assert cols[e.target] == actual.target and cols[8] == 8
    for a in study.ARMS:
        rand = np.random.default_rng(128)
        batch = study.batch(pool, range(len(pool)), rand, a)
        assert rand.bit_generator.state == reference.bit_generator.state
        if a == "00":
            assert batch == pool
        if a == "01":
            assert all(
                sorted(i.observations) == sorted(j.observations) and i.target == j.target
                for i, j in zip(pool, batch)
            )
        if a == "10":
            assert all(
                [len(x[1]) for x in i.observations] == [len(x[1]) for x in j.observations]
                for i, j in zip(pool, batch)
            )


def test_matched_twin_views_and_inverse(suite):
    views = p.views(suite[0], 891695)
    for view in p.VIEWS:
        a, ca = views[view, p.D2]
        b, cb = views[view, "d2_ambig"]
        assert np.array_equal(ca, cb)
        for i, j in zip(a, b):
            assert i.twin_id == j.twin_id
            assert [x[:2] for x in i.observations] == [x[:2] for x in j.observations]
            assert sum(x != y for x, y in zip(i.observations, j.observations)) == 1

    class Dummy:
        def __call__(self, *args):
            return torch.arange(9).expand(len(args[0]), 9)

    eps, cols = views["joint", p.D2]
    z, t = study.infer(Dummy(), (ec6.encode_episodes(eps), cols), "cpu")
    assert np.array_equal(z, cols)
    assert np.array_equal(t, [e.target for e in suite[0][p.D2]])


def test_binding_sides_masks_and_orders(suite):
    pairs = suite[1][p.BINDING]
    panel = p.binding_panel(pairs, 891695)
    assert len(panel) == 144
    assert panel[13, "raw", 0, 0] == [e for pair in pairs for e in (pair.side_a[2], pair.side_b[2])]
    for (n, order, draw, mask), eps in panel.items():
        for i, e in enumerate(eps):
            old = panel[n, order, draw, 0][i]
            assert len(e.observations) == n and e.target == old.target
            assert sum(len(o) == 2 for _, o, _ in e.observations) == 3 - mask.bit_count()
            anchors = {(x, o[0]): y for x, o, y in old.observations if len(o) == 1}
            for prev, new in zip(old.observations, e.observations):
                if prev != new:
                    x, (a, b), y = prev
                    assert new == (anchors[x, a], (b,), y)
            if order == "common" and not mask and i % 2:
                assert [v[:2] for v in e.observations] == [v[:2] for v in eps[i - 1].observations]
    third = pairs[0].side_b[2]
    with pytest.raises(ValueError):
        list(p.rewrites(replace(third, target=(third.target + 1) % 8)))


def test_reductions_preserve_pair_denominators(suite):
    panel = p.binding_panel(suite[1][p.BINDING], 891695)
    raw = {}
    for k, eps in panel.items():
        y = np.array([e.target for e in eps])
        y[[0, 2] if k[-1] == 0 else [5]] = 8
        raw[k] = np.eye(9)[y]
    reduced = p.reduce_binding(panel, raw)["13"]["common"]
    assert reduced["rescues"] == 2 and reduced["harms"] == 1 and reduced["net"] == 1
    assert reduced["by_words"]["2"]["draw_mask_count"] == 12
    assert reduced["by_words"]["0"]["both"] == 3
    assert reduced["by_words"]["3"]["A"]["abstain"] == 8


def test_auxiliary_excludes_ambiguous():
    z = torch.randn(5, 9, requires_grad=True)
    t = torch.tensor([8, 2, 8, 7, 8])
    extra = study.objective(z, t, "auxiliary") - study.objective(z, t, "11")
    assert torch.allclose(extra, 0.5 * torch.nn.functional.cross_entropy(z[[1, 3], :8], t[[1, 3]]))
    extra.backward()
    assert not z.grad[t == 8].count_nonzero() and not z.grad[:, 8].count_nonzero()
    t.fill_(8)
    assert study.objective(z, t, "auxiliary") == study.objective(z, t, "11")


def test_position_ablation_and_batch_parity(suite):
    x, m, q, t = study.tensors(suite[0][p.D2], "cpu")
    model = study.create_model(891681, "no_position", "cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    study.objective(model(x, m, q), t, "no_position").backward()
    assert model.pos_emb.grad[:, 0].count_nonzero()
    opt.step()
    assert not model.pos_emb[:, 1:].count_nonzero()
    assert torch.allclose(model(x, m, q), model(x.flip(1), m.flip(1), q), atol=1e-5)
    traces = {k: [1, 2] for k in study.ARMS}
    traces["00"][1] = 1
    with pytest.raises(ValueError, match="unpaired"):
        study.validate_streams(traces)


def test_integer_boundaries():
    a = {
        "original_d1_7of8": {"n": 128, "exact": 116},
        "binding": {"13": {"common": {"net": 8}}, "20": {"common": {"net": 0.25}}},
    }
    b = {
        arm: {
            "joint_d2_hop1": {"n": 128, "forced": v, "exact": v},
            **{
                "joint_" + sn: {"n": 128, "wrong_commit": 2 if arm == "auxiliary" else 0}
                for sn in ec6.SLICES_AMBIG
            },
        }
        for arm, v in zip(study.ARMS, [60, 60, 60, 47, 59, 60])
    }
    aa = {"s": a, "t": copy.deepcopy(a)}
    bb = {"s": b, "t": copy.deepcopy(b)}
    out = study.decisions(aa, bb)
    assert out["format_flag"] and out["adverse_interaction"]
    assert out["rescue"] == {"no_position": False, "auxiliary": True}
    aa["s"]["original_d1_7of8"]["exact"] = 115
    bb["t"]["auxiliary"]["joint_d2_ambig"]["wrong_commit"] = 3
    bb["s"]["00"]["joint_d2_hop1"]["forced"] = 61
    out = study.decisions(aa, bb)
    assert not out["format_flag"] and not out["adverse_interaction"]
    assert not out["rescue"]["auxiliary"]


def test_parity_and_guards(monkeypatch):
    old = {"slices": {"d2": {"n": 128, "n_exact": 1, "ce_loss": 0.0}}}
    new = {"slices": {"d2": {"n": 128, "n_exact": 2, "ce_loss": 1.0}}}
    assert study.parity(new, old)["differences"] == {"slices.d2.n_exact": [1, 2]}
    monkeypatch.setattr(study, "B_SEEDS", (0, 1))
    with pytest.raises(ValueError, match="seed drift"):
        study.protocol(False)


def test_smoke_read_only_replay_and_tamper(tmp_path):
    root = tmp_path / "run"
    report = study.run(root, smoke=True)
    assert report["signals"] is None and len(report["snapshots"]) == 14
    assert len(report["parity"]) == 4
    before = study.files(root)
    assert study.run(root, smoke=True, verify=True) == report
    assert before == study.files(root)
    with pytest.raises(FileExistsError):
        study.run(root, smoke=True)
    path = root / "A-891681-11" / "1.npz"
    with np.load(path, allow_pickle=False) as data:
        raw = dict(data)
    raw["untouched"][0, 0] += 1
    np.savez_compressed(path, **raw)
    with pytest.raises(ValueError, match="manifest"):
        study.run(root, smoke=True, verify=True)
    (root / "manifest.json").write_bytes(study.canonical(study.files(root)))
    with pytest.raises(ValueError, match="prediction mismatch"):
        study.run(root, smoke=True, verify=True)
    path.unlink()
    with pytest.raises(ValueError, match="inventory"):
        study.run(root, smoke=True, verify=True)
