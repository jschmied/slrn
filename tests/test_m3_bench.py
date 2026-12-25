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


def _walk_grad_fn_names(tensor):
    seen = set()
    names = []
    stack = [tensor.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        names.append(type(fn).__name__)
        for nxt, _ in fn.next_functions:
            if nxt is not None:
                stack.append(nxt)
    return names


def test_unbind_single_pass_no_select_backward():
    """Sequential and chunked loops unbind time/chunks once (no per-step SelectBackward)."""
    k, v, beta, h0, _ = m3.make_householder_inputs(
        2, 2, 16, 2, 4, 4, seed=505, device="cpu", dtype=torch.float32
    )
    k.requires_grad_(True)
    v.requires_grad_(True)
    beta.requires_grad_(True)
    for out in (
        m3.householder_seq(k, v, beta, h0, q=None),
        m3.householder_wy_chunked(k, v, beta, h0, 8, q=None),
    ):
        names = _walk_grad_fn_names(out)
        assert "UnbindBackward0" in names
        assert "SelectBackward0" not in names

    ks, vs, raw_s, idx_s, m0 = m3.make_so4_mat_inputs(
        2, 2, 16, 8, 8, seed=506, device="cpu", dtype=torch.float32
    )
    ks.requires_grad_(True)
    vs.requires_grad_(True)
    raw_s.requires_grad_(True)
    g = c3_table(raw_s, "SO4x")[idx_s]
    for fn_name, out, max_select in (
        ("so4_mat_seq", m3.so4_mat_seq(ks, vs, g, m0), 0),
        ("so4_mat_chunked", m3.so4_mat_chunked(ks, vs, g, m0, 8), 1),
    ):
        names = _walk_grad_fn_names(out)
        assert "UnbindBackward0" in names, fn_name
        assert names.count("SelectBackward0") <= max_select, (fn_name, names.count("SelectBackward0"))


def test_drift_metrics_cpu_normalization_and_nonfinite():
    """drift_metrics moves every input via .cpu() (avoiding CUDA/CPU mismatch) and handles NaN."""
    calls = []

    class _TrackedTensor:
        def __init__(self, inner, tag):
            self._inner = inner
            self._tag = tag

        def detach(self):
            return self

        def cpu(self):
            calls.append(self._tag)
            return self._inner

    x32 = torch.tensor([1.0, 2.0], dtype=torch.float32)
    x64 = x32.double()
    res = m3.drift_metrics(
        _TrackedTensor(x32, "c32"),
        _TrackedTensor(x32, "s32"),
        _TrackedTensor(x64, "s64"),
        _TrackedTensor(x64, "c64"),
    )
    assert calls == ["c32", "s32", "s64", "c64"]
    assert res["finite"] is True
    assert res["within_1e3"] is True
    assert res["fp64_within_1e10"] is True
    assert res["fp64_max_abs_vs_seq"] == 0.0

    bad = m3.drift_metrics(
        torch.tensor([float("nan"), 1.0]), x32, x64, torch.tensor([float("inf"), 1.0], dtype=torch.float64)
    )
    assert bad["finite"] is False
    assert bad["within_1e3"] is False
    assert bad["fp64_within_1e10"] is False
    assert bad["max_abs_vs_seq_fp32"] is None
    assert bad["fp64_max_abs_vs_seq"] is None
    json.dumps(bad, allow_nan=False)


def _cayley_rank2_step(u, w, h):
    """Exact rank-2 Cayley R = (I - W)^-1(I + W), W = u w^T - w u^T via 2x2 Woodbury."""
    uu = (u * u).sum(dim=-1)
    ww = (w * w).sum(dim=-1)
    uw = (u * w).sum(dim=-1)
    uh = (u * h).sum(dim=-1)
    wh = (w * h).sum(dim=-1)
    det = 1.0 + uu * ww - uw * uw
    c_u = 2.0 * ((1.0 + uw) * wh - ww * uh) / det
    c_w = 2.0 * (-uu * wh - (1.0 - uw) * uh) / det
    return h + c_u.unsqueeze(-1) * u + c_w.unsqueeze(-1) * w


def _cayley_rank2_hook(u, w, h0, chunk_size=None):
    """Live Regime A M2 hook: sequential (chunk_size=None) and chunked matrix product."""
    b, length, d = u.shape
    if chunk_size is None:
        h = h0
        for ut, wt in zip(u.unbind(1), w.unbind(1), strict=True):
            h = _cayley_rank2_step(ut, wt, h)
        return h
    # Chunked: build 12x12 Cayley operator per token via rank-2 Woodbury, reduce chunk, apply.
    eye = torch.eye(d, dtype=u.dtype, device=u.device)
    w_mat = u.unsqueeze(-1) * w.unsqueeze(-2) - w.unsqueeze(-1) * u.unsqueeze(-2)
    mats = torch.linalg.solve(eye - w_mat, eye + w_mat)
    n_chunks = length // chunk_size
    chunked = mats.reshape(b * n_chunks, chunk_size, d, d)
    g = m3.reduce_last(chunked, torch.matmul).reshape(b, n_chunks, d, d)
    h = h0.unsqueeze(-1)
    for gc_mat in g.unbind(1):
        h = gc_mat @ h
    return h.squeeze(-1)


def test_m2_hook_placeholder_and_live_execution(tmp_path):
    with pytest.raises(NotImplementedError):
        m3.cayley_rank2_placeholder(None, None, None)
    assert m3.M2_CAYLEY_HOOK is None
    m3.register_m2_hook(_cayley_rank2_hook)
    try:
        out = tmp_path / "m2_live"
        rep_sha, rep = m3.run_benchmark(out, mode="smoke", device="cpu", warmup=1, repeats=2)
        assert rep["parity_all_1e3"] is True
        assert rep["parity_fp64_all_1e10"] is True
        assert rep["skipped_timing_count"] == 0
        plan = json.loads((out / "plan.json").read_text())
        assert plan["m2_hook_registered"] is True
        assert plan["regime_b_terminal_only"] is True
        parity = json.loads((out / "parity.json").read_text())
        assert any(r["family"] == "M2-Cayley" for r in parity["rows"])
        verified = m3.verify_report(out, rep_sha)
        assert verified["parity_fp64_all_1e10"] is True
    finally:
        m3.register_m2_hook(None)


def test_parity_failure_skips_timing_and_verify_refuses_certify(tmp_path):
    def _bad_m2_hook(u, w, h0, chunk_size=None):
        base = h0 + 0.0 * (u.sum() + w.sum())
        if chunk_size is None:
            return base
        return base + 5.0  # guaranteed parity failure

    m3.register_m2_hook(_bad_m2_hook)
    try:
        out = tmp_path / "m2_bad"
        rep_sha, rep = m3.run_benchmark(out, mode="smoke", device="cpu", warmup=1, repeats=2)
        assert rep["parity_all_1e3"] is False
        assert rep["parity_fp64_all_1e10"] is False
        assert rep["skipped_timing_count"] > 0
        timings = json.loads((out / "timings.json").read_text())
        assert all(r["variant"] != "M2-Cayley-chunked" for r in timings["rows"])
        assert len(timings["skipped"]) == rep["skipped_timing_count"]
        with pytest.raises(ValueError, match="parity certification failed"):
            m3.verify_report(out, rep_sha)
        forensic = m3.verify_report(out, rep_sha, require_parity=False)
        assert forensic["parity_all_1e3"] is False
    finally:
        m3.register_m2_hook(None)


def test_tail_only_fp32_mismatch_and_unequal_batch_single_source(tmp_path, monkeypatch):
    """FP32 parity covers all batch rows (catching tail-only corruption beyond b_p64),
    and unequal-batch single-source generation keeps cross-precision drift tiny."""
    # 1. Unit check: drift_metrics catches corruption on row 5 when seq_fp64 only has 4 rows.
    s32 = torch.zeros(6, 12, dtype=torch.float32)
    c32 = s32.clone()
    c32[-1, 0] = 100.0
    s64 = torch.zeros(4, 12, dtype=torch.float64)
    c64 = torch.zeros(4, 12, dtype=torch.float64)
    dm = m3.drift_metrics(c32, s32, s64, c64)
    assert dm["within_1e3"] is False
    assert dm["max_abs_vs_seq_fp32"] == pytest.approx(100.0)
    assert dm["fp64_within_1e10"] is True
    assert dm["max_abs_vs_seq_fp64"] == 0.0

    # 2. End-to-end smoke check: smoke has B=6 (>4) in A and B=4 (>2) in B, so single-source
    #    FP64 slicing must yield small cross-precision drift across ALL rows (never ~6.7 RNG desync).
    out_clean = tmp_path / "unequal_clean"
    rep_sha, rep = m3.run_benchmark(out_clean, mode="smoke", device="cpu", warmup=1, repeats=2)
    parity = json.loads((out_clean / "parity.json").read_text())
    assert rep["parity_all_1e3"] is True
    assert rep["parity_fp64_all_1e10"] is True
    for row in parity["rows"]:
        assert row["max_abs_vs_seq_fp64"] < 1e-4, row
    m3.verify_report(out_clean, rep_sha)

    # 3. End-to-end tail-only FP32 corruption on WY (row -1 only, outside b_p64=4 in A & 2 in B).
    orig_wy = m3.householder_wy_chunked

    def _corrupt_tail_wy(k, v, beta, h0, chunk_size, q=None):
        out = orig_wy(k, v, beta, h0, chunk_size, q=q)
        if out.dtype == torch.float32:
            out = out.clone()
            out[-1] = out[-1] + 100.0
        return out

    monkeypatch.setattr(m3, "householder_wy_chunked", _corrupt_tail_wy)
    out_tail = tmp_path / "tail_corrupt_wy"
    bad_sha, bad_rep = m3.run_benchmark(out_tail, mode="smoke", device="cpu", warmup=1, repeats=2)
    assert bad_rep["parity_all_1e3"] is False
    assert bad_rep["parity_fp64_all_1e10"] is True
    assert bad_rep["skipped_timing_count"] > 0
    bad_parity = json.loads((out_tail / "parity.json").read_text())
    wy_rows = [r for r in bad_parity["rows"] if r["variant"].endswith("-WY")]
    assert len(wy_rows) > 0
    assert all(r["within_1e3"] is False and r["max_abs_vs_seq_fp32"] >= 99.0 for r in wy_rows)
    with pytest.raises(ValueError, match="parity certification failed"):
        m3.verify_report(out_tail, bad_sha)
    monkeypatch.setattr(m3, "householder_wy_chunked", orig_wy)

    # 4. End-to-end tail-only FP32 corruption on M2 hook (row -1 only, outside b_p64_a=4).
    def _corrupt_tail_m2(u, w, h0, chunk_size=None):
        out = _cayley_rank2_hook(u, w, h0, chunk_size)
        if chunk_size is not None and out.dtype == torch.float32:
            out = out.clone()
            out[-1] = out[-1] + 100.0
        return out

    m3.register_m2_hook(_corrupt_tail_m2)
    try:
        out_m2_tail = tmp_path / "tail_corrupt_m2"
        m2_sha, m2_rep = m3.run_benchmark(
            out_m2_tail, mode="smoke", device="cpu", warmup=1, repeats=2
        )
        assert m2_rep["parity_all_1e3"] is False
        assert m2_rep["parity_fp64_all_1e10"] is True
        assert m2_rep["skipped_timing_count"] > 0
        with pytest.raises(ValueError, match="parity certification failed"):
            m3.verify_report(out_m2_tail, m2_sha)
    finally:
        m3.register_m2_hook(None)


def test_smoke_cli_and_seals(tmp_path):
    out = tmp_path / "smoke"
    rep_sha, rep = m3.run_benchmark(out, mode="smoke", device="cpu", warmup=1, repeats=2)
    assert rep["parity_all_1e3"] is True
    assert rep["parity_fp64_all_1e10"] is True
    assert rep["skipped_timing_count"] == 0
    assert rep["max_fp32_drift"] < 1e-3
    assert rep["max_fp64_parity"] < 1e-10
    assert rep_sha == m3.sha_file(out / "report.json")
    for fname, digest in rep["files"].items():
        assert m3.sha_file(out / fname) == digest
    parity = json.loads((out / "parity.json").read_text())
    assert len(parity["rows"]) >= 12
    for row in parity["rows"]:
        assert all(
            k in row
            for k in (
                "finite",
                "max_abs_vs_seq_fp32",
                "max_rel_vs_seq_fp32",
                "max_abs_vs_seq_fp64",
                "within_1e3",
                "fp64_max_abs_vs_seq",
                "fp64_within_1e10",
            )
        )
    summary_text = (out / "summary.md").read_text()
    assert "Within-Family Speedups" in summary_text
    assert "q=None" in summary_text
    verified = m3.verify_report(out, rep_sha)
    assert verified["parity_all_1e3"] is True
    assert verified["parity_fp64_all_1e10"] is True
    (out / "summary.md").write_text("tampered\n")
    with pytest.raises(ValueError, match="file seal mismatch"):
        m3.verify_report(out, rep_sha)
