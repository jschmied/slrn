import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

from data.e1_floor import training
from data.selective import streams
from slrn.e1_eval import tensors
from slrn.m1 import E1Bank, RecordBank, Writer, gate_rows, replace
from slrn.m1_stress import simulate, stream
from slrn.selective import Selective
from slrn.selective_fit import inputs
from slrn.selective_run import protocol


@pytest.mark.parametrize("two", [True, False])
def test_dense(two):
    torch.manual_seed(7)
    a = torch.randn(4, 5, 7, dtype=torch.double)
    k = normalize(torch.randn(4, 5, dtype=torch.double))
    v = torch.randn(4, 7, dtype=torch.double)
    v[2].zero_()
    s = torch.tensor([0.0, 0.25, 0.75, 1.0], dtype=torch.double)
    for x, y, z, t, result in zip(a, k, v, s, replace(a, k, v, s, two), strict=True):
        u = normalize(z, dim=0)
        residual = (torch.eye(5) - y.outer(y)) @ x
        if two:
            residual = residual @ (torch.eye(7) - u.outer(u))
        torch.testing.assert_close(result, (1 - t) * x + t * (residual + y.outer(z)))
        torch.testing.assert_close(y @ result, (1 - t) * (y @ x) + t * z)


def test_repeat():
    k = torch.eye(8)[None]
    v = k[:, :1].expand_as(k)
    for rule in ("delta", "two"):
        m = Writer(rule, "full")(k, v)
        torch.testing.assert_close(m[:, -1], v[:, -1])
        torch.testing.assert_close(m[:, :-1], v[:, :-1] if rule == "delta" else v[:, :-1] * 0)
        assert torch.linalg.matrix_norm(m[0], ord=2) == pytest.approx(
            8**0.5 if rule == "delta" else 1
        )
    diag = gate_rows(
        RecordBank(1, "two", "learned"),
        torch.eye(32)[None, :3],
        v[:, :3],
        torch.tensor([[2, 2, 1]]),
    )
    assert diag["repeat_code"].tolist() == [[False, True, False]]
    assert diag["repeat_payload"].tolist() == [[False, True, True]]


def test_stress():
    for rho in [None, 0.0, 0.9]:
        keys, b, c = stream(81, 4, 8, rho, 0)
        torch.testing.assert_close(keys.norm(dim=-1), torch.ones_like(c, dtype=torch.double))
        for n, a in simulate(keys, b, c, 0, "full", "two"):
            assert a["accuracy"].shape == (4, n)
            assert a["accuracy"][:, 0].all()
            assert np.max(a["error"][:, 0]) < 1e-10
            assert np.max(a["spectrum"]) <= 1 + 1e-10


@pytest.mark.parametrize("rule", ["delta", "two"])
def test_trainable(rule):
    _, train, _, _ = streams(protocol("smoke"))
    x = inputs(next(p for p in train if p["keys"].shape[1] == 3), "cpu")
    a = RecordBank(777, rule, "learned")
    b = RecordBank(777, rule, "frozen")
    torch.testing.assert_close(a(*x), b(*x))
    a(*x).square().mean().backward()
    for name, p in Selective("SO4x3", 777).named_parameters():
        torch.testing.assert_close(p, a.get_parameter(name))
    batch = training(841103, "D4", 0, 8, 8, None)
    x = tensors(batch, "cpu")
    c = E1Bank(8, rule, "learned")
    c(*x).logits.square().mean().backward()
    for model in (a, c):
        for p in model.writer.parameters():
            assert torch.isfinite(p.grad).all() and p.grad.abs().min() > 0
