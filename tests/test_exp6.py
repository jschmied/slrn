"""Only dev observations and synthetic timing/count fixtures."""

import copy

import numpy as np
import pytest
import torch

from slrn import exp6 as e
from slrn import exp6_analysis as analysis
from slrn import exp6_run as runner
from slrn.routing import Controller


@pytest.fixture(scope="module")
def dev():
    torch.set_num_threads(1)
    return e.block(e.DEV, 0)


def test_locked_layout():
    assert runner.layout("dev") == [(891200, 891103, 0)]
    assert runner.layout("full") == [
        (891201 + i, 891103 + i, j) for i in range(4) for j in range(8)
    ]
    rows = runner.schedule(e.DEV, 0)
    assert len(rows) == 23 and all(sorted(r) == sorted(e.ARMS) for r in rows)


def test_observation_contract(dev):
    inputs, y = dev
    x = inputs["clean"]
    assert x.query.shape == (128, 40, 48)
    np.testing.assert_array_equal(np.bincount(x.labels), np.full(8, 5))
    np.testing.assert_allclose(np.linalg.norm(x.keys, axis=1), 1, atol=1e-6)
    assert np.all(y.length[y.ordinary] == np.arange(1, 9)[:, None])
    i, j = y.pairs
    assert (y.answer[i] != y.answer[j]).all()
    assert (y.route[i, 1] == y.route[j, 1]).all() and (y.route[i, 2] != y.route[j, 2]).all()
    for v in inputs.values():
        np.testing.assert_array_equal(v.start[i], v.start[j])
        for a in (v.query, v.pointers, v.halt):
            changes = (a[i] != a[j]).reshape(len(i), 40, -1).any(2)
            changes[np.arange(len(i)), v.start[i]] = False
            assert not changes.any()
    diff = inputs["mixed"].query - 0.6 * x.query
    # Every mixed row must have exactly the allowed noise norm for some other-label key.
    d = np.linalg.norm(diff[:, :, None, :] - 0.4 * x.keys, axis=-1)
    d[y.op[:, :, None] == x.labels] = np.inf
    np.testing.assert_allclose(d.min(2), 0.02, atol=1e-6)


def test_static_and_compiled(dev):
    inputs, y = dev
    x = inputs["mixed"]
    a = e.build("m8b", x.keys, x.labels)[0]
    b = e.build("compiled", x.keys, x.labels)[0]
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(x.keys @ a, np.eye(8)[x.labels], atol=1e-5)
    np.testing.assert_allclose(
        np.linalg.lstsq(x.keys, np.eye(8)[x.labels], rcond=None)[0], a, atol=1e-5
    )
    for store in ("demix", "m8b", "pair"):
        bank = e.build(store, x.keys, x.labels)
        pred, tie = e.decode(store, bank, x.query[:, 0], 1)
        np.testing.assert_array_equal(pred, y.op[:, 0])
        assert not tie.any()


def test_explicit_and_online_absorption(dev, monkeypatch):
    x = dev[0]["clean"]
    truth = dev[1]
    calls = []
    original = e.decode

    def spy(store, bank, q, beta):
        calls.append(q.copy())
        return original(store, bank, q, beta)

    monkeypatch.setattr(e, "decode", spy)
    m = {"explicit": {"table": e.permutation_table(4)}}
    t = e.traverse(x, "explicit-hard", m, 1)
    np.testing.assert_array_equal(truth.route, t.path)
    np.testing.assert_array_equal(truth.answer, t.answer)
    assert len(calls) == 8
    for step, queries in enumerate(calls):
        active = np.flatnonzero(truth.length > step)
        np.testing.assert_array_equal(queries, x.query[active, truth.route[active, step]])
    assert e.metrics(t, truth)["pair_joint"] == 16
    miss = e.traverse(x._replace(halt=np.zeros_like(x.halt)), "explicit-hard", m, 1)
    assert (miss.steps == 42).all() and e.metrics(miss, truth)["cap_misses"] == 128
    assert sum(e.metrics(miss, truth)["joint"]) == 0


def test_scalar_stops_at_zero_and_rejects_ties(dev):
    x = dev[0]["mixed"]
    m = e.compile_model(Controller("D4", "scalar"))
    m["halt"].fill(0)
    m["offset"].fill(0)
    t = e.traverse(x._replace(query=np.zeros_like(x.query)), "scalar-m8b", {"scalar": m}, 1)
    assert t.tied.all() and t.stopped.all() and (t.steps == 1).all()
    assert (t.path[:, 1:] == -1).all() and sum(e.metrics(t, dev[1])["joint"]) == 0


def fixture_blocks():
    scores = {a: {c: {"joint": [12] * 8, "pair_joint": 16} for c in e.CONDITIONS} for a in e.ARMS}
    times = [[a, 80 if a == analysis.CANDIDATE else 100] for a in e.ARMS]
    return [
        {
            "seed": s,
            "index": i,
            "scores": copy.deepcopy(scores),
            "timings": [copy.deepcopy(times) for _ in range(20)],
        }
        for s, _, i in runner.layout("full")
    ]


def test_gate_requires_same_seeds_and_all_depths():
    rows = fixture_blocks()
    arm = analysis.CANDIDATE
    rows[0]["scores"][arm]["clean"]["joint"][-1] = 8
    rows[0]["scores"][arm]["mixed"]["pair_joint"] = 10
    assert analysis.quality(rows)[1][arm] == list(e.TEST)
    rows[0]["scores"][arm]["clean"]["joint"][-1] = 7
    rows[8]["scores"][arm]["mixed"]["pair_joint"] = 9
    assert analysis.quality(rows)[1][arm] == list(e.TEST[2:])
    assert not analysis.decision(rows)["quality_pass"]
    with pytest.raises(ValueError):
        analysis.decision(rows[:-1])


def test_fastest_eligible_and_failed_seed_timed():
    rows = fixture_blocks()
    arm = analysis.CANDIDATE
    rows[0]["scores"][arm]["clean"]["joint"][-1] = 0
    d = analysis.decision(rows)
    assert d["timing_and_quality_pass"] and d["explicit"]["upper95"] == 0.8
    for r in rows[0]["timings"]:
        r[e.ARMS.index("explicit-hard")][1] = 50
    d = analysis.decision(rows)
    assert d["explicit"]["fastest"] == "explicit-hard" and d["explicit"]["upper95"] > 0.8
    assert not d["timing_and_quality_pass"]
    for row in rows:
        for a in e.ARMS:
            if a.startswith("explicit-"):
                row["scores"][a]["clean"]["pair_joint"] = 0
    d = analysis.decision(rows)
    assert d["explicit"] is None and not d["timing_and_quality_pass"]
    rows[0]["timings"][0].pop()
    with pytest.raises(ValueError):
        analysis.decision(rows)


def test_replay_and_refuse_overwrite(tmp_path, monkeypatch):
    checkpoint = tmp_path / "grid-confirm-D4-891103-scalar-B-all-mixed-cold" / "final.pt"
    checkpoint.parent.mkdir()
    torch.save(Controller("D4", "scalar").state_dict(), checkpoint)
    with pytest.raises(ValueError, match="checkpoint drift"):
        e.checkpoint(tmp_path, 891103)
    monkeypatch.setitem(e.WEIGHTS, 891103, e.sha(checkpoint))
    dest = tmp_path / "dev"
    runner.execute("dev", tmp_path, dest)
    runner.verify(tmp_path, dest)
    with pytest.raises(FileExistsError):
        runner.execute("dev", tmp_path, dest)
    data = dest / "891200-0.json"
    data.write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        runner.verify(tmp_path, dest)
