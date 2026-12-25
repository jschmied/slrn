"""Clean-room unit tests for M3 compact Householder-WY and SO4-block chunked scans."""

import json

import pytest
import torch

from slrn import m3_bench as m3
from slrn.c3 import table as c3_table


@pytest.mark.parametrize("factors", [1, 2])
@pytest.mark.parametrize("chunk_size", [4, 8, 16])
@pytest.mark.parametrize("with_q", [False, True])
def test_householder_wy_fp64_parity_and_gradients(factors, chunk_size, with_q):
    k, v, beta, h0, q = m3.make_householder_inputs(
        3, 2, 16, factors, 5, 4, seed=101 + factors * 10 + chunk_size, device="cpu", dtype=torch.float64
    )
    qq = q if with_q else None
    seq = m3.householder_seq(k, v, beta, h0, q=qq)
    wy = m3.householder_wy_chunked(k, v, beta, h0, chunk_size, q=qq)
    torch.testing.assert_close(wy, seq, rtol=1e-10, atol=1e-10)

    # Autograd gradient parity across k, v, beta, h0 (and q if present).
    def grads(fn):
        kk = k.clone().requires_grad_(True)
        vv = v.clone().requires_grad_(True)
        bb = beta.clone().requires_grad_(True)
        hh = h0.clone().requires_grad_(True)
        tensors = [kk, vv, bb, hh]
        if with_q:
            q_in = q.clone().requires_grad_(True)
            tensors.append(q_in)
            out = fn(kk, vv, bb, hh, q_in)
        else:
            out = fn(kk, vv, bb, hh, None)
        return torch.autograd.grad(out.square().sum(), tensors)

    g_seq = grads(lambda a, b, c, h, q_: m3.householder_seq(a, b, c, h, q=q_))
    g_wy = grads(lambda a, b, c, h, q_: m3.householder_wy_chunked(a, b, c, h, chunk_size, q=q_))
    for a, b in zip(g_seq, g_wy, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_householder_wy_beta_zero_stability():
    """Unit lower-triangular formulation avoids 1/beta division when beta -> 0."""
    k, v, beta, h0, q = m3.make_householder_inputs(
        2, 2, 16, 2, 4, 4, seed=202, device="cpu", dtype=torch.float64
    )
    beta = torch.zeros_like(beta)
    seq = m3.householder_seq(k, v, beta, h0, q=q)
    wy = m3.householder_wy_chunked(k, v, beta, h0, 8, q=q)
    torch.testing.assert_close(wy, seq, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("chunk_size", [4, 8, 16])
def test_so4_vec_prefix_and_chunked_fp64_parity(chunk_size):
    raw, idx, h0 = m3.make_so4_vec_inputs(4, 32, seed=303, device="cpu", dtype=torch.float64)
    ops = c3_table(raw, "SO4x3")[idx]
    seq = m3.so4_vec_seq(ops, h0)
    pref = m3.so4_vec_prefix(ops, h0)
    ch = m3.so4_vec_chunked(ops, h0, chunk_size)
    torch.testing.assert_close(pref, seq, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(ch, seq, rtol=1e-10, atol=1e-10)
    # Exact norm preservation (||h0|| = 1).
    torch.testing.assert_close(ch.norm(dim=-1), torch.ones(4, dtype=torch.float64), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("chunk_size", [4, 8, 16])
def test_so4_mat_chunked_fp64_parity_and_gradients(chunk_size):
    k, v, raw, idx, m0 = m3.make_so4_mat_inputs(
        2, 2, 16, 8, 8, seed=404 + chunk_size, device="cpu", dtype=torch.float64
    )
    g = c3_table(raw, "SO4x")[idx]
    seq = m3.so4_mat_seq(k, v, g, m0)
    ch = m3.so4_mat_chunked(k, v, g, m0, chunk_size)
    torch.testing.assert_close(ch, seq, rtol=1e-10, atol=1e-10)

    def grads(fn):
        kk = k.clone().requires_grad_(True)
        vv = v.clone().requires_grad_(True)
        rr = raw.clone().requires_grad_(True)
        mm = m0.clone().requires_grad_(True)
        out = fn(kk, vv, c3_table(rr, "SO4x")[idx], mm)
        return torch.autograd.grad(out.square().sum(), (kk, vv, rr, mm))

    for a, b in zip(
        grads(m3.so4_mat_seq),
        grads(lambda a_, b_, g_, m_: m3.so4_mat_chunked(a_, b_, g_, m_, chunk_size)),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-10)


def test_m2_hook_placeholder():
    with pytest.raises(NotImplementedError):
        m3.cayley_rank2_placeholder(None, None, None)
    assert m3.M2_CAYLEY_HOOK is None
    sentinel = lambda u, w, h0, chunk_size=None: h0
    m3.register_m2_hook(sentinel)
    try:
        assert m3.M2_CAYLEY_HOOK is sentinel
    finally:
        m3.register_m2_hook(None)


def test_smoke_cli_and_seals(tmp_path):
    out = tmp_path / "smoke"
    rep_sha, rep = m3.run_benchmark(out, mode="smoke", device="cpu", warmup=1, repeats=2)
    assert rep["parity_all_1e3"] is True
    assert rep["max_fp32_drift"] < 1e-3
    assert rep_sha == m3.sha_file(out / "report.json")
    for fname, digest in rep["files"].items():
        assert m3.sha_file(out / fname) == digest
    parity = json.loads((out / "parity.json").read_text())
    assert len(parity["rows"]) >= 12
    for row in parity["rows"]:
        assert all(
            k in row
            for k in ("max_abs_vs_seq_fp32", "max_rel_vs_seq_fp32", "max_abs_vs_seq_fp64", "within_1e3")
        )
    assert "Regime" in (out / "summary.md").read_text()
    verified = m3.verify_report(out, rep_sha)
    assert verified["parity_all_1e3"] is True
    (out / "summary.md").write_text("tampered\n")
    with pytest.raises(ValueError, match="file seal mismatch"):
        m3.verify_report(out, rep_sha)
