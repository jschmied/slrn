import numpy as np
import pytest
import torch

from data.dihedral import ORDERS, alphabet, multiply
from data.m4 import CELLS, CENTERS, book, classify, sample
from slrn.lanes import build
from slrn.lanes_run import protocol
from slrn.m4 import (
    ARMS,
    Controller,
    actions,
    answer_loss,
    decide,
    first,
    inputs,
    profile,
    supervised,
    trace,
)
from slrn.m4_eval import paired, summarize
from slrn.m4_run import run, verify
from slrn.track_b_run import sha


@pytest.mark.parametrize("law", ["D4", "S3"])
@pytest.mark.parametrize("task", ["A", "B"])
def test_stream(law, task):
    plan = protocol("screen", law, 1)
    n = ORDERS[law]
    tokens, labels = book(plan)
    m = len(CENTERS[task])

    def draw(cell):
        return sample(plan, task, cell, 64, 2345)

    test = draw("interpolation")

    def offsets(p):
        dt = p.time[:, 1:] if task == "A" else np.diff(p.time, axis=1)
        return set(np.round(dt % 1, 6).ravel())

    assert not offsets(test) & offsets(draw("train"))
    assert not offsets(test).difference(offsets(draw("gap")))
    for cell in CELLS:
        p = draw(cell)
        assert np.all(np.diff(p.time, axis=1) > 0)
        assert np.all(p.answer[::2] != p.answer[1::2])
        np.testing.assert_array_equal(p.token[::2], p.token[1::2])
        np.testing.assert_array_equal(classify(task, p.time), p.observed)
        np.testing.assert_array_equal((p.clean == m).argmax(1), p.stop)
        diff = p.clean[::2] != p.clean[1::2]
        assert (diff.sum(1) == 2).all()
        if task == "B":
            np.testing.assert_allclose(p.time[::2, -1], p.time[1::2, -1])
            assert (np.diff(np.where(diff)[1].reshape(-1, 2), axis=1) == 1).all()
            assert np.all(p.choices == tokens[[0, 2]])
        else:
            np.testing.assert_array_equal(p.choices[..., 0], p.token)
        if cell.startswith("jitter") or cell == "gap":
            np.testing.assert_array_equal(test.clean, p.clean)
            np.testing.assert_array_equal(test.answer, p.answer)
        else:
            np.testing.assert_array_equal(p.clean, p.observed)
        for i, row in enumerate(p.clean):
            assert (row[p.stop[i] + 1 :] > 0).any()
            g = 0
            for j, a in enumerate(row):
                if a == m:
                    break
                if a:
                    token = p.choices[i, j, a - 1]
                    op = alphabet(n)[0][np.argsort(tokens)[token]]
                    g = multiply(op, g, n)
            assert labels[g] == p.answer[i]


@pytest.mark.parametrize("task", ["A", "B"])
def test_recurrence(task):
    p = sample(protocol("smoke", "S3"), task, "interpolation", 3, 78)
    x = inputs(p, "cpu")
    for arm in ("event", "grid", "undamped_op"):
        net = Controller(task, arm, 311)
        b = net.damping().detach().numpy()
        assert b[-1] < 0
        assert np.all(b[:-1] == 0) if arm == "undamped_op" else np.all(b[:-1] < 0)
        w = net.omega.detach().numpy()
        read = net.read.detach().numpy()
        z = np.broadcast_to(net.anchor.detach().numpy(), (len(p.time), net.m)).astype(complex)
        out = []
        for i in range(1, p.time.shape[1]):
            if arm == "grid":
                ticks = np.diff(np.rint(p.time[:, i - 1 : i + 1] * 16), axis=1)
                for k in range(int(ticks.max())):
                    z *= np.where(ticks > k, np.exp((b + 1j * w) / 16), 1)
            else:
                z *= np.exp((b + 1j * w) * np.diff(p.time[:, i - 1 : i + 1], axis=1))
            z += net.impulse.detach().numpy()
            out.append(z.real * read[:, 0] + z.imag * read[:, 1] + net.bias.detach().numpy())
        np.testing.assert_allclose(
            net(x).detach().numpy(), np.stack(out, 1), atol=0.0002, rtol=0.0001
        )


@pytest.mark.parametrize("task", ["A", "B"])
def test_count_gradients_and_causality(task):
    plan = protocol("smoke", "D4")
    lane = build("SO4x3", plan).requires_grad_(False)
    table = lane.transitions()
    p = sample(plan, task, "train", 6, 2)
    x = inputs(p, "cpu")
    for arm in ARMS:
        net = Controller(task, arm, 90)
        cost = profile(net, lane, table, x)
        assert cost["gate_flops"] == 12 * net.m
        assert cost["params"] == 7 * net.m - (net.m - 1 if arm == "undamped_op" else 0)
        s = net(x)
        t = x.time.clone()
        t[:, 7:] += 11.0
        torch.testing.assert_close(s[:, :6], net(x._replace(time=t))[:, :6])
        if task == "B" and arm != "grid":
            torch.testing.assert_close(s, net(x._replace(time=x.time + 0.41)))
        hard = actions(s)
        torch.testing.assert_close(hard, actions(s, True), atol=0, rtol=0)
        for loss in (
            supervised(s, torch.tensor(p.clean)),
            answer_loss(lane, table, x, s, torch.tensor(p.answer)),
        ):
            grad = torch.autograd.grad(loss, tuple(net.parameters()), retain_graph=True)
            assert all(g.isfinite().all() and g.abs().sum() > 0 for g in grad)
        assert not any(v.grad is not None for v in lane.parameters())


def test_stop_and_loss():
    plan = protocol("smoke", "D4")
    p = sample(plan, "B", "interpolation", 4, 9)
    lane = build("SO4x3", plan).requires_grad_(False)
    table = lane.transitions()
    x = inputs(p, "cpu")
    scores = torch.full((*p.clean.shape, 3), -100.0)
    scores[:, 0, 0] = 100.0
    scores[:, 1, :] = 100.0
    decisions = decide(scores)
    assert (first(decisions, 3) == 1).all()
    assert (first(decisions * 0, 3) == 16).all()
    y = torch.tensor(p.answer)
    logits = lane(x.choices[:, 0, :1])
    target = torch.nn.functional.cross_entropy(logits, y) + 0.002
    torch.testing.assert_close(answer_loss(lane, table, x, scores, y), target)
    scores[:, 1:, 2] = -100
    path = trace(lane, table, x, actions(scores))
    torch.testing.assert_close(path[:, 2], path[:, -1])
    target = torch.nn.functional.cross_entropy(lane.head(path[:, -1].flatten(1)), y) + 0.016
    torch.testing.assert_close(answer_loss(lane, table, x, scores, y), target)
    z = torch.tensor(p.clean)
    loss = supervised(scores, z)
    scores[torch.arange(16)[None, :] > torch.tensor(p.stop)[:, None]] = 123.0
    torch.testing.assert_close(supervised(scores, z), loss)


def test_metrics():
    p = sample(protocol("smoke", "D4"), "B", "interpolation", 5, 71)
    perfect, both = summarize(p, p.clean, p.answer, 3)
    assert perfect["recall"] == perfect["strict_rate"] == 1 and perfect["false_rate"] == 0
    d = p.clean.copy()
    d[::2] = 0
    score, fails = summarize(p, d, p.answer, 3)
    assert score["miss"] == 5 and score["strict_pairs"] == 0 and score["accuracy"] == 1
    assert paired(both, fails, 1)["low"] == 1
    assert paired(both, both, 1)["low"] == 0


def test_pins_and_recount(tmp_path):
    p = protocol("smoke", "D4")
    weights = tmp_path / "w.npz"
    np.savez(weights, **{k: v.numpy() for k, v in build("SO4x3", p).state_dict().items()})
    out = tmp_path / "results"
    with pytest.raises(ValueError, match="wrong frozen"):
        run(out, "screen", "D4", 1, weights)
    run(out, "smoke", "D4", None, weights)
    digest = sha(out / "report.json")
    verify(out, digest)
    with (out / "A-gap.npz").open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="files"):
        verify(out, digest)
