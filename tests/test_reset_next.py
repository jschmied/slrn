import itertools
from collections import Counter

import numpy as np
import pytest
import torch

from slrn import reset_noisy as n
from slrn import reset_opt as o


def test_replay_and_guard(tmp_path):
    seed = o.cpu.SMOKE
    r = o.cell("squareD", seed, True, None)
    _, p = o.ladder.prepared("squareD", seed, True)
    _, actions, obs = p["train"]
    _, meta = o.maps.fit("joint", obs, actions, seed, 4)
    assert r["scores"]["adam"]["state_sha256"] == meta["state_sha256"]
    assert r["hybrid"]["calls"] <= 2 and r["near"]["calls"] <= 4
    assert r["probes"]["poly5_adequate"]
    bad = tmp_path / "prior.json"
    bad.write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        o.original(bad)
    with pytest.raises(ValueError, match="fixture"):
        o.cell("squareD", seed, True, {"A": {"squareD": {"panel_hashes": {}}}})


def test_no_partial_line_search():
    torch.manual_seed(2)
    model = o.maps.Chart(2, 3, "joint").double()
    _, panels = o.ladder.prepared("hiddenD", o.cpu.SMOKE, True)
    _, a, x = panels["train"]
    initial = o.snapshot(model)
    result = o.polish(model, o.tensor(x), o.tensor(a), 1)
    assert result["calls"] == 1 and result["accepted"] == 0 and initial == o.snapshot(model)


@pytest.mark.parametrize("k", [3, 4])
def test_channel_and_filters(k):
    ans = np.arange(k).reshape(-1, 1)
    p = n.Policies(ans, k)
    counts = Counter()
    for y, t in itertools.product(range(k), range(2 * (k - 1))):
        label = n.channel(y, t, k)
        assert label & (1 << y)
        counts[y, label] += 1
    for label, (mask, w) in p.menu[0].items():
        ids = n.posterior(ans, [(0, label)])
        assert n.old.encode(ids) == mask
        assert all(counts[i, label] == (w if i in ids else 0) for i in range(k))
    assert sum(w * s for _, w, s in p.children(p.root, 0)) == p.mass * k


def test_lookahead_by_enumeration():
    a = np.array([[0, 1, 1], [0, 2, 0], [1, 1, 1], [1, 2, 1], [2, 1, 2]])
    p = n.Policies(a, 3)

    def outcomes(ids, q):
        counts = Counter(n.channel(int(a[i, q]), t, 3) for i in ids for t in range(4))
        for reply, nobs in counts.items():
            yield nobs / (4 * len(ids)), [i for i in ids if reply & (1 << int(a[i, q]))]

    def loss(ids, q):
        return sum(prob * np.log2(len(child)) for prob, child in outcomes(ids, q))

    scores = [
        sum(prob * min(loss(child, j) for j in range(3)) for prob, child in outcomes(range(5), q))
        for q in range(3)
    ]
    assert scores[p.plan(p.root, "two_step")] == pytest.approx(min(scores))


def test_repeated_ambiguous():
    a = np.array([[0], [1]])
    p = n.Policies(a, 3)
    log, ids = n.play(p, "eig", None, lambda q: 3, 4)
    assert len(log) == 4 and ids == [0, 1]
    assert len(n.posterior(a, [(0, 1), (0, 2)])) == 0
    seq = iter([3, 3, 2])
    log, ids = n.play(p, "two_step", None, lambda q: next(seq), 4)
    assert ids == [1] and len(log) == 3
    with pytest.raises(ValueError, match="impossible"):
        n.play(p, "edges", None, lambda q: 4, 4)


def test_caps_and_matching():
    one = {"calls": 2, "steps": 4, "solved": True}
    miss = {"calls": 2, "steps": 2, "solved": False}
    assert n.summarize([one, miss], "steps", 3)["total"] == 8
    groups = {
        "a": [[one], [one]],
        "b": [[dict(one, calls=3)], [dict(one, calls=3)]],
        "c": [[miss], [one]],
    }
    scores = n.paired(groups)["calls"][9]
    assert scores["a"]["matched"]["paired_mean_interval"] == [-1.0, -1.0]
    assert "matched" not in scores["c"]


def test_smoke_transcripts():
    r = n.screen(34, False, True)
    a = np.array(r["models"])
    assert r["population_calls_lower_95"] > 0
    for blocks in r["transcripts"].values():
        for u, block in enumerate(blocks):
            for j, row in enumerate(block):
                worlds = []
                for idx, m in enumerate(a):
                    for q, label in row["log"]:
                        x, *ops = r["queries"][q]
                        for op in ops:
                            x = m[op, x]
                        if not label & (1 << int(x)):
                            break
                    else:
                        worlds.append(idx)
                assert r["hidden"][u][j] in worlds and row["submitted"] == worlds[:2]
