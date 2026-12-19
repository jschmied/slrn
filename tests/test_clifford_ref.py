"""G-C0 CPU checks. Limits apply to every component or step, never a mean."""

import pytest
import torch
from torch.testing import assert_close

from research.clifford.ref import conjugate, left, product, right, safe_unit, scan

F64, F32 = torch.float64, torch.float32
UNIT = {F64: 1e-12, F32: 1e-6}
SHORT = {F64: 1e-12, F32: 1e-4}
SEED = 20261218


def draw(*shape):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(SEED), dtype=F64)


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def close(x, y, limit):
    assert_close(x.double(), y.double(), atol=limit, rtol=0)


def test_basis():
    e, i, j, k = basis = torch.eye(4, dtype=F64)
    expected = torch.stack(
        [torch.stack(row) for row in ((e, i, j, k), (i, -e, k, -j), (j, -k, -e, i), (k, j, -i, -e))]
    )
    assert torch.equal(product(basis[:, None], basis), expected)
    assert torch.equal(left(basis).mT, expected)
    assert torch.equal(right(basis).mT, expected.transpose(0, 1))


@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("width", [2, 4])
def test_unit_actions(dtype, width):
    inputs = unit(draw(3, 1000, width))
    a, b, c = inputs.to(dtype)
    eye = torch.eye(width, dtype=dtype).expand(len(a), -1, -1)
    l, r = left(a), right(b)
    expected = (left(inputs[0]) @ inputs[1].unsqueeze(-1)).squeeze(-1)
    for x, y in (
        (product(a, b), expected),
        ((r @ a.unsqueeze(-1)).squeeze(-1), expected),
        (product(product(a, b), c), product(a, product(b, c))),
        (conjugate(product(a, b)), product(conjugate(b), conjugate(a))),
        (product(b, conjugate(b)), eye[:, 0]),
        (product(conjugate(b), b), eye[:, 0]),
        (product(product(c, b), conjugate(b)), c),
        (l.mT @ l, eye),
        (r.mT @ r, eye),
        (l @ r, r @ l),
    ):
        close(x, y, UNIT[dtype])


@pytest.mark.parametrize("changing", [False, True])
def test_undecayed_trajectory(changing):
    # A batch of independent unit trajectories, compared before any re-normalization.
    inputs = unit(draw(8193, 8, 4))
    start, rotors = inputs[0], inputs[1:]
    if not changing:
        rotors = rotors[0].expand_as(rotors)
    truth, actual = start, start.float()
    baseline = start.norm(dim=-1)
    drift, error = [], []
    for matrix, r in zip(left(rotors), rotors.float(), strict=True):
        truth = (matrix @ truth.unsqueeze(-1)).squeeze(-1)
        actual = product(r, actual)
        drift.append((actual.double().norm(dim=-1) / baseline - 1).abs())
        error.append((actual.double() - truth).norm(dim=-1) / truth.norm(dim=-1))
    peak_drift, peak_error = torch.stack(drift).max().item(), torch.stack(error).max().item()
    print(f"changing={changing} drift={peak_drift:.9g} trajectory={peak_error:.9g}")
    assert peak_drift <= 1e-3
    assert peak_error <= 1e-3


def example(width=4, steps=32, modes=16, channels=None):
    key, value = draw(2, 2, steps, modes, channels or 16 // width, width).tanh()
    rotor = unit(draw(modes, width))
    decay = torch.linspace(0.90, 1.0, modes, dtype=F64)
    masks = {
        s: torch.zeros(2, steps, dtype=torch.bool) for s in ("write", "query", "reset", "valid")
    }
    masks["valid"].fill_(True)
    masks["write"][:, ::5] = True
    masks["query"][:, 2::5] = True
    return (key, value, rotor, decay), masks


@pytest.mark.parametrize("width", [2, 4])
def test_history_parity(width):
    inputs, m = example(width, 512)
    m["valid"][0, 9:25] = False
    m["reset"][0, 10] = True
    m["reset"][1, 105] = True
    reference = scan(*inputs, **m, matrix64=True)
    for dtype in (F64, F32):
        states, reads, flags = scan(*(x.to(dtype) for x in inputs), **m)
        assert states.shape == reads.shape == inputs[0].shape
        assert states[0, 0].numel() == 256
        assert flags.shape == inputs[0].shape[:-1]
        close(states, reference.states, SHORT[dtype])
        close(reads, reference.reads, SHORT[dtype])
        assert torch.equal(flags, reference.fallback)


def test_fixed_i_is_two_complex_blocks_with_additive_writes():
    (key, v, r, a), m = example()
    angles = torch.linspace(-1.0, 1.0, len(a), dtype=F64)
    r[:, 0], r[:, 1], r[:, 2:] = angles.cos(), angles.sin(), 0
    m["reset"][1, 11] = True
    m["valid"][0, 4:7] = False
    q4 = scan(key, v, r, a, **m)
    # Represent each additive write with the identity C2 key so only the
    # transition changes. Binding itself is not equivalent to two C2 products.
    bound = product(v, unit(key)).reshape(2, 32, 16, 8, 2)
    identity = torch.zeros_like(bound)
    identity[..., 0] = 1
    c2 = scan(identity, bound, r[:, :2], a, **m)
    close(q4.states, c2.states.reshape_as(v), SHORT[F64])


@pytest.mark.parametrize("width", [2, 4])
def test_target_and_interference(width):
    (key, v, r, a), m = example(width, 257)
    m["write"].zero_()
    m["query"].zero_()
    m["write"][:, 0] = True
    lags = (1, 8, 32, 128, 256)
    m["query"][:, lags] = True
    key[0, lags] = key[0, 0].clone()  # batch 1 keeps distinct, wrong keys
    isolated = scan(key, v, r, a, **m)
    m["write"][:, 3] = True
    intact = scan(key, v, r, a, **m)
    m["write"][:, 0] = False
    distractor = scan(key, v, r, a, **m)
    close(intact.states, isolated.states + distractor.states, SHORT[F64])
    close(intact.reads, isolated.reads + distractor.reads, SHORT[F64])
    assert not torch.allclose(intact.reads[:, 8], isolated.reads[:, 8])
    for lag in lags:
        transition = torch.linalg.matrix_power(left(r) * a[:, None, None], lag)
        target = (transition[:, None] @ (v[:, 0] / 16).unsqueeze(-1)).squeeze(-1)
        close(isolated.reads[0, lag], target[0], SHORT[F64])
        wrong = product(target[1], product(unit(key[1, 0]), conjugate(unit(key[1, lag]))))
        close(isolated.reads[1, lag], wrong, SHORT[F64])
        assert not torch.allclose(wrong, target[1])


def test_event_masks_and_accounting():
    (k, v, r, a), m = example(4, 8, 1, 1)
    k.zero_()
    r[:] = torch.tensor([1, 0, 0, 0])
    a.fill_(0.5)
    v.fill_(1)
    m["valid"][0, 1] = False
    m["reset"][0, [1, 4, 5]] = True
    m["reset"][1, 2] = True
    m["valid"][1, 5] = False
    states, reads, flags = scan(k, v, r, a, **m)
    expected = (
        torch.tensor([[1, 1, 0.5, 0.25, 0, 1, 0.5, 0.25], [1, 0.5, 0, 0, 0, 0, 0, 0]], dtype=F64)
        / 2
    )
    assert torch.equal(states, expected[..., None, None, None].expand_as(states))
    assert torch.equal(reads, states * m["query"][..., None, None, None])
    assert torch.equal(flags[:, :, 0, 0], m["valid"] & (m["write"] | m["query"]))


@pytest.mark.parametrize("dtype", [F64, F32])
def test_fallback_switch(dtype):
    x = torch.zeros(4, 4, dtype=dtype)
    x[:, 1] = torch.tensor([0, 0.99e-6, 1e-6, 1.01e-6], dtype=dtype)
    y, fallback = safe_unit(x)
    assert fallback.tolist() == [True, True, False, False]
    assert torch.equal(y, torch.eye(4, dtype=dtype)[[0, 0, 1, 1]])


@pytest.mark.parametrize("width", [2, 4])
def test_gradients(width):
    inputs, m = example(width, 3, 1, 1)
    args = tuple(x.requires_grad_() for x in inputs)
    assert torch.autograd.gradcheck(
        lambda *xs: scan(*xs, **m).reads, args, eps=1e-6, atol=1e-5, rtol=1e-3
    )
    x = torch.zeros(2, width, dtype=F64)
    x[1, 0] = 5e-7
    x.requires_grad_()
    assert torch.autograd.gradcheck(lambda q: safe_unit(q)[0], (x,), eps=1e-8, atol=1e-5, rtol=1e-3)
    safe_unit(x)[0].sum().backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


def test_reject_inconsistent_inputs():
    (k, v, r, a), m = example()
    for inputs in (
        (k, v[:1], r, a),
        (k, v, r[:1], a),
        (k, v, r, a[:, None]),
        (k.float(), v, r, a),
        (k[..., :3], v[..., :3], r, a),
    ):
        with pytest.raises(ValueError):
            scan(*inputs, **m)
    with pytest.raises(ValueError, match="FP64"):
        scan(k.float(), v.float(), r.float(), a.float(), **m, matrix64=True)
    with pytest.raises(ValueError, match="boolean"):
        scan(k, v, r, a, **(m | {"valid": m["valid"].float()}))
    with pytest.raises(ValueError, match="cannot write"):
        scan(k, v, r, a, **(m | {"query": m["write"]}))


def test_fp32_backward_matches_matrix_oracle_including_zero_key():
    inputs, m = example(4, 8, 2, 1)
    inputs[0][0, 0].zero_()
    inputs[0][1, 2].zero_()
    derivatives = []
    for dtype in (F64, F32):
        args = tuple(x.to(dtype).requires_grad_() for x in inputs)
        trace = scan(*args, **m, matrix64=dtype == F64)
        derivatives.append(torch.autograd.grad(trace.reads.sum(), args))
    for oracle, actual in zip(*derivatives, strict=True):
        close(actual, oracle, SHORT[F32])
    assert not derivatives[1][0][0, 0].any()
    assert not derivatives[1][0][1, 2].any()
