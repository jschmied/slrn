"""Clean-room unit tests for M8 protected associative memory."""

import json

import pytest
import torch

from slrn import m8, m8_run


def test_delta_and_two_sided_norm_bound():
    """Two-sided write strictly caps ||M||_2 <= 1 while delta grows on repeated values."""
    keys, book, codes = m8.stream(101, 4, 16, rho=None, size=2, n_keys=32)
    vals = book[torch.arange(4)[:, None], codes]
    m_d = keys.new_zeros(4, 16, 16)
    m_t = keys.new_zeros(4, 16, 16)
    for k, v in zip(keys.unbind(1), vals.unbind(1), strict=True):
        m_d = m8.delta_write(m_d, k, v, 1.0)
        m_t = m8.two_sided_write(m_t, k, v, 1.0)
    assert torch.linalg.svdvals(m_t)[:, 0].max().item() <= 1.0 + 1e-10
    assert torch.linalg.svdvals(m_d)[:, 0].max().item() > 1.5


def test_alpha_null_space_zero_interference_and_q_p_parity():
    """Null-space projected writes leave all protected keys identically unchanged; Q == P."""
    keys, book, _ = m8.stream(202, 4, 16, rho=0.9, size=0, n_keys=24)
    k_prot, v_prot = keys[:, :10], book[:, :10]
    k_mut, v_mut = keys[:, 10:], book[:, 10:]

    m_init, q_prot = m8.exact_protected_init(k_prot, v_prot, ridge=0.0)
    p_prot = m8.projector_from_q(q_prot)
    assert m8.q_ortho_error(q_prot) < 1e-13
    assert m8.p_idem_error(p_prot) < 1e-13
    torch.testing.assert_close(k_prot @ m_init, v_prot, atol=1e-11, rtol=1e-11)

    m_q = m_init.clone()
    m_p = m_init.clone()
    for k, v in zip(k_mut.unbind(1), v_mut.unbind(1), strict=True):
        m_q, van_q, _ = m8.alpha_write(m_q, k, v, m8.project_out_q(k, q_prot), ridge=0.0)
        m_p, van_p, _ = m8.alpha_write(m_p, k, v, m8.project_out_p(k, p_prot), ridge=0.0)
        assert not van_q.any() and not van_p.any()
    torch.testing.assert_close(m_q, m_p, atol=1e-11, rtol=1e-11)
    # Protected keys untouched to machine precision even under rho=0.9!
    torch.testing.assert_close(k_prot @ m_q, v_prot, atol=1e-11, rtol=1e-11)

    # Full rank r == d -> every new write vanishes identically!
    k_full, v_full = keys[:, :16], book[:, :16]
    m_full, q_full = m8.exact_protected_init(k_full, v_full, ridge=0.0)
    k_new, v_new = keys[:, 16], book[:, 16]
    m_after, van, knorm = m8.alpha_write(m_full, k_new, v_new, m8.project_out_q(k_new, q_full), ridge=0.0)
    assert van.all()
    assert knorm.max().item() < 1e-12
    torch.testing.assert_close(m_after, m_full, atol=0.0, rtol=0.0)


def test_replace_on_protected_equals_biorthogonal_dual_and_zero_neighbour_bleed():
    """Rank-1 QR downdate matches exact bi-orthogonal dual u_i / (1 + lambda ||u_i||^2)."""
    keys, book, _ = m8.stream(303, 4, 16, rho=0.9, size=0, n_keys=24)
    k_prot, v_old = keys[:, :8], book[:, :8]
    v_new = book[:, 16]
    m_init, _ = m8.exact_protected_init(k_prot, v_old, ridge=0.0)

    # Exact bi-orthogonal dual rows U = (K K^T)^{-1} K.
    gram = k_prot @ k_prot.mT
    dual = torch.linalg.solve(gram, k_prot)  # [B, 8, 16]
    idx = 3
    u_i = dual[:, idx]  # [B, 16]
    u_norm_sq = (u_i * u_i).sum(dim=-1)
    old_i = (k_prot[:, idx].unsqueeze(1) @ m_init).squeeze(1)

    for ridge in (0.0, 0.01, 0.1):
        m_qr, van, _ = m8.replace_on_protected_write(m_init, k_prot, idx, v_new, ridge=ridge)
        assert not van.any()
        m_dual = m_init + (u_i / (1.0 + ridge * u_norm_sq)[:, None]).unsqueeze(2) * (v_new - old_i).unsqueeze(1)
        torch.testing.assert_close(m_qr, m_dual, atol=1e-11, rtol=1e-11)
        # All 7 remaining protected neighbours have exact zero bleed even at rho=0.9!
        others = [j for j in range(8) if j != idx]
        torch.testing.assert_close(k_prot[:, others] @ m_qr, v_old[:, others], atol=1e-11, rtol=1e-11)
        if ridge == 0.0:
            torch.testing.assert_close((k_prot[:, idx].unsqueeze(1) @ m_qr).squeeze(1), v_new, atol=1e-11, rtol=1e-11)


def test_bounded_fifo_projector_never_exhausts_and_retains_recent_exact():
    """Bounded FIFO (r_max < d) never vanishes past d writes and keeps recent r_max exact at lambda=0."""
    d, r_max = 16, 8
    keys, book, _ = m8.stream(404, 4, d, rho=0.9, size=0, n_keys=4 * d)
    m = keys.new_zeros(4, d, d)
    fifo = m8.BoundedFifoProjector(4, d, r_max, dtype=torch.float64)
    for k, v in zip(keys.unbind(1), book.unbind(1), strict=True):
        m, van, _ = fifo.write(m, k, v, ridge=0.0, tol=1e-10)
        assert not van.any()
    # Most recent r_max keys recalled to near machine precision even after 4d correlated writes!
    torch.testing.assert_close(keys[:, -r_max:] @ m, book[:, -r_max:], atol=1e-10, rtol=1e-10)


def test_smoke_and_verify_tamper(tmp_path):
    """End-to-end CPU smoke across Protocols 1-3 + seal verification and tamper detection."""
    out = tmp_path / "m8_smoke"
    rep_sha, rep = m8_run.run(out, mode="smoke", seed=842701)
    assert rep["counts"]["protocol1"] > 0
    assert rep["counts"]["protocol2"] > 0
    assert rep["counts"]["protocol3"] > 0
    ver = m8_run.verify(out, rep_sha)
    assert ver["seals_valid"] is True
    assert ver["mode"] == "smoke"

    # Check static alpha fails protected overwrite while replace_on_protected succeeds cleanly.
    p3 = json.loads((out / "protocol3_overwrite.json").read_text())["rows"]
    static_prot = [r for r in p3 if r["target"] == "protected_overwrite" and r["arm"] == "alpha_static_0"]
    repl_prot = [r for r in p3 if r["target"] == "protected_overwrite" and r["arm"] == "alpha_replace_0"]
    assert all(r["overwrite_acc"] == 0.0 and r["stale_acc"] == 1.0 for r in static_prot)
    assert all(r["overwrite_acc"] == 1.0 and r["neighbour_err"] < 1e-10 for r in repl_prot)

    # Tamper detection.
    (out / "summary.md").write_text("tampered\n")
    with pytest.raises(ValueError, match="file seal mismatch"):
        m8_run.verify(out, rep_sha)
