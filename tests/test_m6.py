import numpy as np
import pytest
import torch

from data.dihedral import ORDERS, alphabet
from data.m6 import brackets
from data.m6_tree import N, read_pair, twin, walk
from slrn.lanes import build
from slrn.lanes_run import protocol
from slrn.m6 import ARMS, Core, health, lift, logmap, projection, translate
from slrn.m6_eval import costs, paired, stats
from slrn.m6_run import decision, plan_for, run, verify
from slrn.track_b_run import sha


@pytest.mark.parametrize("law", ["D4", "S3"])
def test_parse(law):
    # Independent recursive parser and explicit dihedral permutation action.
    n = ORDERS[law]

    def perm(g):
        return (int(g) // 2 + (1 - 2 * (int(g) % 2)) * np.arange(n)) % n

    def parse(it):
        x = next(it)
        if x < 6:
            return perm(alphabet(n)[0][x]), 0
        assert x == 6
        left, d = parse(it)
        right, e = parse(it)
        assert next(it) == 7
        return left[right.argsort()], 1 + max(d, e)

    train, test = brackets(law, 99, True)
    seen = set()
    for b in train:
        seen.update(row[row < 6].tobytes() for row in b.x)
    for name, b in test.items():
        depth = int(name.split("d")[1])
        for x, y in zip(b.x, b.y, strict=True):
            it = iter(x)
            val, d = parse(it)
            assert next(it, None) is None and d == depth
            np.testing.assert_array_equal(val, perm(y))
            assert x[x < 6].tobytes() not in seen
        assert (b.y[::2] != b.y[1::2]).all()
        leaves = b.x[b.x < 6].reshape(len(b.x), -1)
        np.testing.assert_array_equal(leaves[::2], leaves[1::2])
        assert (b.x[::2] != b.x[1::2]).any(1).all()


@pytest.mark.parametrize("depth", [2, 3, 4, 5, 6, 8])
def test_parent_records(depth):
    for i in range(25):
        seed = [861300, 41, depth, i]
        for fan in (2, 3, 4, 5):
            (p, q), x, y, c = twin(seed, depth, fan)
            assert (p != q).sum() == 2
            assert np.array_equal(np.sort(p), np.sort(q))
            a = read_pair(seed, depth, fan, "ancestor")
            l = read_pair(seed, depth, fan, "lca")
            assert a == read_pair(seed, depth, 2, "ancestor") and l == read_pair(
                seed, depth, 2, "lca"
            )
            for j, parents in enumerate((p, q)):
                assert (parents == -1).sum() == 1
                assert np.bincount(parents[parents >= 0]).max() == fan
                paths = [walk(parents, k) for k in range(N)]
                assert len(paths[x]) == len(paths[y]) == depth + 1
                common = set(paths[x]) & set(paths[y])
                assert len(common) >= 1
                assert l[j][1] == max(common, key=lambda node: len(paths[node]))
                assert a[j][1] == int(c in paths[x])
            assert l[0][1] != l[1][1] and a[0][1] != a[1][1]


@pytest.mark.parametrize("c", [0.1, 1.0, 10.0])
def test_charts(c):
    rng = torch.Generator().manual_seed(7)
    x = torch.randint(8, (8, 20), generator=rng)
    for arm in ("sphere", "ball", "lorentz"):
        z = 0.2 * torch.randn((12, 4), generator=rng, dtype=torch.double)
        torch.testing.assert_close(logmap(lift(z, arm, c), arm, c), z, atol=1e-12, rtol=1e-12)
        a = lift(z * 0.1, arm, c)
        y = translate(translate(lift(z, arm, c), a, arm, None), -a, arm, None)
        torch.testing.assert_close(y, lift(z, arm, c), atol=1e-10, rtol=1e-10)
    ball, lorentz = (Core(k, 8, 8, 8, 123, c).double() for k in ("ball", "lorentz"))
    torch.testing.assert_close(ball.raw, lorentz.raw)
    history = []
    ref = ball(x)
    test = lorentz(x, audit=history)
    torch.testing.assert_close(ref, test, atol=1e-10, rtol=1e-10)
    assert health("lorentz", history)["max_minkowski_defect"] < 1e-9
    torch.testing.assert_close(
        torch.autograd.grad(ref.sum(), ball.raw)[0],
        torch.autograd.grad(test.sum(), lorentz.raw)[0],
        atol=1e-8,
        rtol=1e-8,
    )
    sphere = Core("sphere", 4, 8, 8, 123, c)
    assert sphere.scale > 1e-4


def test_count_and_reference():
    p = protocol("screen", "S3", 1)
    x = torch.arange(6)[None].repeat(4, 3)
    ref = build("SO4x3", p)
    for arm in (*ARMS, "EUfull"):
        model = Core(arm, 12, 6, 6, p["seed"])
        row = costs(model, x)
        assert row["token_flops"] == 96 and row["state_bytes"] == 48
        assert row["params"] == 72 + (288 if arm == "EUfull" else 108)
        if arm == "SO":
            torch.testing.assert_close(model(x), ref(x), atol=0, rtol=0)
        model(x).sum().backward()
        assert model.raw.grad.isfinite().all() and model.raw.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        Core("mixed", 4, 8, 8, 7)
    q = projection(6)
    assert torch.linalg.matrix_rank(q) == 36
    assert (torch.linalg.matrix_rank(q.reshape(6, 16, 36)) == 16).all()


def test_paired_and_gate():
    z = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [np.nan, 1.0]])
    row = stats(z, z, np.array([0, 1, 0, 1]))
    assert row["nonfinite32"] == 1 and row["hits"] == 2 and row["strict"] == 1
    a = np.ones(10, dtype=bool)
    assert paired(a, a, 1)["low"] == 0 and paired(a, ~a, 1)["low"] == 1
    record = {"nonfinite32": 0, "nonfinite64": 0, "prediction_flips": 0, "pair_flips": 0}
    panels = {k: record.copy() for k in ("n8d4", "n8d6")}
    fits = {k: {"failed": False, "panels": panels} for k in ("ball", "zero", "EU")}
    report = {
        "fits": fits,
        "paired": {k: {a: {"low": 0.1, "gap": 0.3} for a in ("zero", "EU")} for k in panels},
    }
    assert decision(report)
    panels["n8d6"]["prediction_flips"] = 1
    assert not decision(report)
    panels["n8d6"]["prediction_flips"] = 0
    report["paired"]["n8d6"]["EU"]["low"] = 0.0
    assert not decision(report)


def test_artifacts(tmp_path):
    p = plan_for("bracket", "D4", None, 8, 1.0, "cpu", False)
    out = tmp_path / "cell"
    run(out, p)
    digest = sha(out / "report.json")
    assert verify(out, digest)[0] == p
    with (out / "results.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="file hashes"):
        verify(out, digest)
