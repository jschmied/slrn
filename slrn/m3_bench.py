"""M3 clean-room baseline microbenchmark: chunked Householder-WY vs sequential vs SO4-block.

Compares matched-state throughput, incremental peak memory, and exact FP64 + FP32 numerical
parity in two regimes:
  - Regime A (SLRN tiny state, 48 B/seq): SO4x3 sequential/prefix/chunked vs DP2/DP1 seq/WY
    (plus a live Regime A extension hook for M2 rank-2 Cayley associative scan).
  - Regime B (matrix memory, H x d x d, matched terminal state q=None): DP2 sequential vs
    chunked WY vs SO4-block value-axis sequential and chunked associative scan.

Pure PyTorch (CPU or CUDA), deterministic, no external kernels or network imports.
"""

import argparse
import gc
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .c3 import inclusive_scan, reduce_last
from .c3 import table as c3_table
from .track_b_run import sync

ROOT = Path(__file__).resolve().parents[1]
PIN_FILES = (
    "slrn/m3_bench.py",
    "tests/test_m3_bench.py",
    "docs/track-b-m3-baselines.md",
    "docs/track-b-m3-run.md",
)

# Extension hook for M2 (rank-2 Cayley rotation in R^12) once codex's M2 lands.
# Expected signature: fn(u, w, h0, chunk_size=None) -> [B, 12] terminal state.
M2_CAYLEY_HOOK = None


def register_m2_hook(fn):
    """Register an associative M2 rank-2 Cayley scan implementation for Regime A."""
    global M2_CAYLEY_HOOK
    M2_CAYLEY_HOOK = fn


def cayley_rank2_placeholder(u, w, h0, chunk_size=None):
    """Reference placeholder documenting the M2 rank-2 Cayley interface (R = (I-W)^-1(I+W))."""
    raise NotImplementedError(
        "M2 rank-2 Cayley hook is not registered yet; call register_m2_hook(fn) once M2 lands."
    )


def sha_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_pin():
    hashes = {rel: sha_file(ROOT / rel) for rel in PIN_FILES}
    payload = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest(), hashes


def configure(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------------------
# Generalized Householder / DeltaProduct sequential & compact WY chunked scan
# ---------------------------------------------------------------------------


def householder_seq(k, v, beta, h0, q=None):
    """Sequential generalized Householder recurrence on left-multiplied state H [B, H, n, d].

    Flattens (L, f) and unbinds once before the loop so autograd uses O(L) unbind_backward
    rather than O(L^2) select_backward allocations.
    """
    b, heads, length, factors, n = k.shape
    d = v.shape[-1]
    h = h0
    k_steps = k.reshape(b, heads, length * factors, n).unbind(2)
    v_steps = v.reshape(b, heads, length * factors, d).unbind(2)
    b_steps = beta.reshape(b, heads, length * factors, 1).unbind(2)
    q_steps = q.unbind(2) if q is not None else None
    outs = [] if q is not None else None
    idx = 0
    for t in range(length):
        for _ in range(factors):
            kj = k_steps[idx]
            vj = v_steps[idx]
            bj = b_steps[idx]
            htk = (kj.unsqueeze(-2) @ h).squeeze(-2)
            r = bj * (vj - htk)
            h = h + kj.unsqueeze(-1) * r.unsqueeze(-2)
            idx += 1
        if outs is not None:
            outs.append((q_steps[t].unsqueeze(-2) @ h).squeeze(-2))
    return torch.stack(outs, dim=2) if outs is not None else h


def householder_wy_chunked(k, v, beta, h0, chunk_size, q=None):
    """Exact chunked compact Householder-WY parallel scan.

    Within each chunk of C tokens (m = C * f micro-steps), solves the unit lower-triangular
    system L [W | U] = [B K | B V] where L = I_m + B * strict_lower(K K^T) in parallel across
    all chunks, then unbinds chunk views once and advances across L/C chunks.
    """
    b, heads, length, factors, n = k.shape
    d = v.shape[-1]
    if length % chunk_size != 0:
        raise ValueError(f"length {length} must be divisible by chunk_size {chunk_size}")
    n_chunks = length // chunk_size
    m = chunk_size * factors

    kc = k.reshape(b, heads, n_chunks, m, n)
    vc = v.reshape(b, heads, n_chunks, m, d)
    bc = beta.reshape(b, heads, n_chunks, m)

    gram = kc @ kc.transpose(-1, -2)
    strict_lower = torch.tril(gram, diagonal=-1)
    eye_m = torch.eye(m, dtype=k.dtype, device=k.device)
    lower = eye_m + bc.unsqueeze(-1) * strict_lower

    bk = bc.unsqueeze(-1) * kc
    bv = bc.unsqueeze(-1) * vc
    rhs = torch.cat((bk, bv), dim=-1)
    sol = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    w_all, u_all = sol.split((n, d), dim=-1)

    w_chunks = w_all.unbind(2)
    u_chunks = u_all.unbind(2)
    kt_chunks = kc.transpose(-1, -2).unbind(2)

    if q is not None:
        qc = q.reshape(b, heads, n_chunks, chunk_size, n)
        tok_end = (torch.arange(chunk_size, device=k.device) + 1) * factors - 1
        step_ix = torch.arange(m, device=k.device)
        causal = (step_ix[None, :] <= tok_end[:, None]).to(k.dtype)
        qk_chunks = ((qc @ kc.transpose(-1, -2)) * causal).unbind(2)
        q_chunks = qc.unbind(2)
        outs = []
        h = h0
        for wc, uc, ktc, qch, qkc in zip(
            w_chunks, u_chunks, kt_chunks, q_chunks, qk_chunks, strict=True
        ):
            rc = uc - wc @ h
            outs.append(qch @ h + qkc @ rc)
            h = h + ktc @ rc
        return torch.cat(outs, dim=2)

    h = h0
    for wc, uc, ktc in zip(w_chunks, u_chunks, kt_chunks, strict=True):
        rc = uc - wc @ h
        h = h + ktc @ rc
    return h


# ---------------------------------------------------------------------------
# Regime A: SO4x3 (48 B state) sequential, Hillis-Steele prefix, and chunked scan
# ---------------------------------------------------------------------------


def so4_vec_seq(ops, h0):
    """Sequential SO4x3 vector recurrence: ops [B, L, 3, 4, 4], h0 [B, 3, 4, 1]."""
    h = h0
    for step in ops.unbind(1):
        h = step @ h
    return h.flatten(1)


def so4_vec_prefix(ops, h0):
    """Hillis-Steele O(log L) inclusive prefix scan (slrn/c3.py) on SO4x3."""
    total = inclusive_scan(ops, torch.matmul)[:, -1]
    return (total @ h0).flatten(1)


def so4_vec_chunked(ops, h0, chunk_size):
    """Chunked associative SO4x3 scan: parallel O(log C) reduction per chunk, then L/C steps."""
    b, length, lanes, _, _ = ops.shape
    if length % chunk_size != 0:
        raise ValueError(f"length {length} must be divisible by chunk_size {chunk_size}")
    n_chunks = length // chunk_size
    chunked = ops.reshape(b * n_chunks, chunk_size, lanes, 4, 4)
    g_chunk = reduce_last(chunked, torch.matmul).reshape(b, n_chunks, lanes, 4, 4)
    h = h0
    for g in g_chunk.unbind(1):
        h = g @ h
    return h.flatten(1)


# ---------------------------------------------------------------------------
# Regime B: SO4-block value-axis matrix memory (C4-style M' = M G^T + k v^T)
# ---------------------------------------------------------------------------


def _apply_so4_value_axis(mem, g):
    """Apply block-diagonal SO(4) [B, H, lanes, 4, 4] to value axis of mem [B, H, n, d]."""
    b, heads, n, d = mem.shape
    lanes = d // 4
    x = mem.reshape(b, heads, n, lanes, 4).transpose(2, 3)
    return (x @ g.transpose(-1, -2)).transpose(2, 3).reshape(b, heads, n, d)


def so4_mat_seq(k, v, g, m0):
    """Sequential value-axis SO4-block matrix memory: M_{t+1} = M_t G_t^T + k_t v_t^T.

    Unbinds time once before the loop so autograd stays O(L).
    """
    m = m0
    for kt, vt, gt in zip(k.unbind(2), v.unbind(2), g.unbind(2), strict=True):
        m = _apply_so4_value_axis(m, gt) + kt.unsqueeze(-1) * vt.unsqueeze(-2)
    return m


def so4_mat_chunked(k, v, g, m0, chunk_size):
    """Chunked associative SO4-block matrix memory scan (zero triangular solves)."""
    b, heads, length, n = k.shape
    d = v.shape[-1]
    lanes = d // 4
    if length % chunk_size != 0:
        raise ValueError(f"length {length} must be divisible by chunk_size {chunk_size}")
    n_chunks = length // chunk_size

    kc = k.reshape(b, heads, n_chunks, chunk_size, n)
    vc = v.reshape(b, heads, n_chunks, chunk_size, lanes, 4)
    gc = g.reshape(b * heads * n_chunks, chunk_size, lanes, 4, 4)

    rev = gc.flip(1)
    rev_scan = inclusive_scan(rev, lambda later, earlier: earlier @ later)
    g_total = rev_scan[:, -1].reshape(b, heads, n_chunks, lanes, 4, 4)
    eye4 = torch.eye(4, dtype=g.dtype, device=g.device).expand(
        b * heads * n_chunks, 1, lanes, 4, 4
    )
    suffix = torch.cat((eye4, rev_scan[:, :-1]), dim=1).flip(1)
    suffix = suffix.reshape(b, heads, n_chunks, chunk_size, lanes, 4, 4)

    v_rot = (suffix @ vc.unsqueeze(-1)).squeeze(-1).reshape(b, heads, n_chunks, chunk_size, d)
    delta = kc.transpose(-1, -2) @ v_rot

    m = m0
    for gt, dc in zip(g_total.unbind(2), delta.unbind(2), strict=True):
        m = _apply_so4_value_axis(m, gt) + dc
    return m


# ---------------------------------------------------------------------------
# Synthetic input generators (deterministic, well-scaled, beta near 1.99)
# ---------------------------------------------------------------------------


def make_householder_inputs(b, heads, length, factors, n, d, *, seed, device, dtype=torch.float32):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    k_raw = torch.randn(b, heads, length, factors, n, generator=gen, dtype=torch.float64)
    k = (k_raw / k_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(dtype=dtype, device=device)
    v = (torch.randn(b, heads, length, factors, d, generator=gen, dtype=torch.float64) * 0.2).to(
        dtype=dtype, device=device
    )
    u = torch.full(
        (b, heads, length, factors), float(np.log(199.0)), dtype=torch.float64
    ) + 0.5 * torch.randn(b, heads, length, factors, generator=gen, dtype=torch.float64)
    beta = (2.0 * u.sigmoid()).to(dtype=dtype, device=device)
    h0 = torch.randn(b, heads, n, d, generator=gen, dtype=torch.float64)
    h0 = (h0 / h0.flatten(2).norm(dim=-1, keepdim=True).unsqueeze(-1)).to(
        dtype=dtype, device=device
    )
    q_raw = torch.randn(b, heads, length, n, generator=gen, dtype=torch.float64)
    q = (q_raw / q_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(dtype=dtype, device=device)
    return k, v, beta, h0, q


def make_so4_vec_inputs(b, length, *, seed, device, dtype=torch.float32):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    raw = torch.randn(6, 3, 6, generator=gen, dtype=torch.float64) * 0.5
    idx = torch.randint(0, 6, (b, length), generator=gen)
    h0 = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64).repeat(3, 1) / np.sqrt(6.0)
    h0 = h0.unsqueeze(0).expand(b, -1, -1).unsqueeze(-1).contiguous()
    return (
        raw.to(dtype=dtype, device=device),
        idx.to(device=device),
        h0.to(dtype=dtype, device=device),
    )


def make_so4_mat_inputs(b, heads, length, n, d, *, seed, device, dtype=torch.float32):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lanes = d // 4
    k_raw = torch.randn(b, heads, length, n, generator=gen, dtype=torch.float64)
    k = (k_raw / k_raw.norm(dim=-1, keepdim=True).clamp_min(1e-8)).to(dtype=dtype, device=device)
    v = (torch.randn(b, heads, length, d, generator=gen, dtype=torch.float64) * 0.2).to(
        dtype=dtype, device=device
    )
    raw = torch.randn(6, lanes, 6, generator=gen, dtype=torch.float64) * 0.5
    idx = torch.randint(0, 6, (b, heads, length), generator=gen)
    m0 = torch.randn(b, heads, n, d, generator=gen, dtype=torch.float64)
    m0 = (m0 / m0.flatten(2).norm(dim=-1, keepdim=True).unsqueeze(-1)).to(
        dtype=dtype, device=device
    )
    return (
        k,
        v,
        raw.to(dtype=dtype, device=device),
        idx.to(device=device),
        m0.to(dtype=dtype, device=device),
    )


# ---------------------------------------------------------------------------
# Parity & synchronized timing helpers
# ---------------------------------------------------------------------------


def drift_metrics(cand_fp32, seq_fp32, seq_fp64, cand_fp64=None):
    """Compare on CPU so mixed CUDA/CPU reference tensors never trigger device mismatch.

    Evaluates same-precision FP32 parity (cand_fp32 vs seq_fp32) across the ENTIRE batch,
    slices only the cross-precision FP32-vs-FP64 comparison to seq_fp64.shape[0], and
    evaluates same-precision FP64 parity (cand_fp64 vs seq_fp64) on the FP64 reference slice.
    """
    c32 = cand_fp32.detach().cpu()
    s32 = seq_fp32.detach().cpu()
    s64 = seq_fp64.detach().cpu().double()
    if c32.shape != s32.shape:
        raise ValueError(f"FP32 shape mismatch: {c32.shape} vs {s32.shape}")
    if c32.shape[1:] != s64.shape[1:] or s64.shape[0] > c32.shape[0]:
        raise ValueError(f"FP64 slice shape mismatch: {s64.shape} vs {c32.shape}")
    c32_64 = c32.double()
    s32_64 = s32.double()
    n_ref = s64.shape[0]

    finite = bool(torch.isfinite(c32).all() and torch.isfinite(s32).all() and torch.isfinite(s64).all())
    if finite:
        abs_32 = float((c32_64 - s32_64).abs().max().item())
        denom = max(float(s32_64.abs().max().item()), 1e-12)
        rel_32 = abs_32 / denom
        abs_64 = float((c32_64[:n_ref] - s64).abs().max().item())
        within_1e3 = bool(torch.allclose(c32, s32, rtol=1e-3, atol=1e-3))
    else:
        abs_32 = None
        rel_32 = None
        abs_64 = None
        within_1e3 = False

    fp64_abs = None
    fp64_within_1e10 = None
    if cand_fp64 is not None:
        c64 = cand_fp64.detach().cpu().double()
        if c64.shape != s64.shape:
            raise ValueError(f"FP64 candidate shape mismatch: {c64.shape} vs {s64.shape}")
        f64 = finite and bool(torch.isfinite(c64).all())
        if f64:
            fp64_abs = float((c64 - s64).abs().max().item())
            fp64_within_1e10 = bool(torch.allclose(c64, s64, rtol=1e-10, atol=1e-10))
        else:
            fp64_abs = None
            fp64_within_1e10 = False

    return {
        "finite": finite,
        "max_abs_vs_seq_fp32": abs_32,
        "max_rel_vs_seq_fp32": rel_32,
        "max_abs_vs_seq_fp64": abs_64,
        "within_1e3": within_1e3,
        "fp64_max_abs_vs_seq": fp64_abs,
        "fp64_within_1e10": fp64_within_1e10,
    }


def measure_fn(fn, *, device, warmup, repeats, backward=False):
    for _ in range(warmup):
        out = fn()
        if backward:
            out.square().mean().backward()
        del out
    sync(device)
    if device == "cuda":
        gc.collect()
        torch.cuda.reset_peak_memory_stats()
        base_bytes = int(torch.cuda.memory_allocated())
    else:
        base_bytes = None
    samples_ms = []
    for _ in range(repeats):
        if device == "cuda":
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = fn()
            if backward:
                out.square().mean().backward()
            ev1.record()
            torch.cuda.synchronize()
            samples_ms.append(float(ev0.elapsed_time(ev1)))
            del out
        else:
            t0 = perf_counter()
            out = fn()
            if backward:
                out.square().mean().backward()
            samples_ms.append((perf_counter() - t0) * 1e3)
            del out
    if device == "cuda":
        peak_total = int(torch.cuda.max_memory_allocated())
        peak_delta = max(0, peak_total - base_bytes)
    else:
        peak_total = peak_delta = None
    arr = np.asarray(samples_ms, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median_ms": float(med),
        "iqr_ms": float(q75 - q25),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "base_bytes": base_bytes,
        "peak_bytes": peak_total,
        "peak_delta_bytes": peak_delta,
    }


def benchmark_spec(mode):
    if mode == "smoke":
        # Smoke intentionally uses B > b_p64 (6 > 4 in A, 4 > 2 in B) so unequal-size
        # single-source FP64 slicing and full-batch FP32 parity are exercised every run.
        return {
            "regime_a": {"batch": 6, "lengths": [16, 32], "chunks": [8, 16]},
            "regime_b": {"batch": 4, "heads": 2, "dims": [8], "lengths": [32], "chunks": [16]},
        }
    return {
        "regime_a": {"batch": 192, "lengths": [64, 256, 1024, 4096], "chunks": [16, 32, 64]},
        "regime_b": {
            "batch": 16,
            "heads": 4,
            "dims": [32, 64],
            "lengths": [256, 1024, 4096],
            "chunks": [32, 64],
        },
    }


def _parity_ok(row):
    return bool(
        row["finite"]
        and row["within_1e3"]
        and (row["fp64_within_1e10"] is None or row["fp64_within_1e10"])
    )


def run_benchmark(
    out_dir, *, mode="bench", device="cpu", warmup=5, repeats=20, seed=843100, strict_parity=False
):
    configure(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    t_start = perf_counter()
    pin, pin_files = source_pin()
    spec = benchmark_spec(mode)

    plan = {
        "mode": mode,
        "device": device,
        "seed": seed,
        "warmup": warmup,
        "repeats": repeats,
        "strict_parity": strict_parity,
        "spec": spec,
        "m2_hook_registered": M2_CAYLEY_HOOK is not None,
        "regime_b_terminal_only": True,
        "source_pin": pin,
        "source_files": pin_files,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }

    parity_rows = []
    timing_rows = []
    skipped_rows = []

    def record_timing(
        regime, family, variant, length, chunk, batch, state_bytes, fwd_fn, bwd_factory, parity_ok=True
    ):
        if not parity_ok:
            skipped_rows.append(
                {"regime": regime, "family": family, "variant": variant, "length": length, "chunk": chunk}
            )
            return
        with torch.no_grad():
            fwd = measure_fn(fwd_fn, device=device, warmup=warmup, repeats=repeats, backward=False)
        fwd["tokens_per_s"] = float(batch * length / (fwd["median_ms"] * 1e-3))

        bwd = measure_fn(bwd_factory, device=device, warmup=warmup, repeats=repeats, backward=True)
        bwd["tokens_per_s"] = float(batch * length / (bwd["median_ms"] * 1e-3))
        timing_rows.append(
            {
                "regime": regime,
                "family": family,
                "variant": variant,
                "length": length,
                "chunk": chunk,
                "batch": batch,
                "state_bytes": state_bytes,
                "forward": fwd,
                "forward_backward": bwd,
            }
        )

    # ------------------------------------------------------------------
    # Regime A: SLRN tiny state (48 B / seq, terminal state)
    # ------------------------------------------------------------------
    ra = spec["regime_a"]
    b_a = ra["batch"]
    # Keep FP64 parity slices compact at L=4096 (first 4 batch items) so CPU FP64 stays fast.
    b_p64_a = min(b_a, 4)

    for length in ra["lengths"]:
        # 1. SO4x3 (3 lanes x 4 scalars = 12 FP32 = 48 B)
        # Generate full CPU float64 once, slice FP64 reference, cast full set to device FP32.
        raw64, idx64_full, h0_64_full = make_so4_vec_inputs(
            b_a, length, seed=seed + length, device="cpu", dtype=torch.float64
        )
        raw = raw64.to(device=device, dtype=torch.float32)
        idx = idx64_full.to(device=device)
        h0 = h0_64_full.to(device=device, dtype=torch.float32)
        idx64 = idx64_full[:b_p64_a].clone()
        h0_64 = h0_64_full[:b_p64_a].clone()
        del idx64_full, h0_64_full
        with torch.no_grad():
            ops32 = c3_table(raw, "SO4x3")[idx]
            ops64 = c3_table(raw64, "SO4x3")[idx64]
            seq_so4_32 = so4_vec_seq(ops32, h0)
            seq_so4_64 = so4_vec_seq(ops64, h0_64)

            pref_32 = so4_vec_prefix(ops32, h0)
            pref_64 = so4_vec_prefix(ops64, h0_64)
            p_pref = {
                "regime": "A",
                "family": "SO4x3",
                "variant": "SO4x3-prefix",
                "length": length,
                "chunk": None,
                **drift_metrics(pref_32, seq_so4_32, seq_so4_64, pref_64),
            }
            parity_rows.append(p_pref)

            so4_chunk_parity = {}
            for csz in ra["chunks"]:
                if length % csz:
                    continue
                ch_32 = so4_vec_chunked(ops32, h0, csz)
                ch_64 = so4_vec_chunked(ops64, h0_64, csz)
                p_ch = {
                    "regime": "A",
                    "family": "SO4x3",
                    "variant": "SO4x3-chunked",
                    "length": length,
                    "chunk": csz,
                    **drift_metrics(ch_32, seq_so4_32, seq_so4_64, ch_64),
                }
                parity_rows.append(p_ch)
                so4_chunk_parity[csz] = _parity_ok(p_ch)
            del seq_so4_32, seq_so4_64, pref_32, pref_64, ops64, raw64, idx64, h0_64

        def _so4_bwd(fn, raw=raw, idx=idx, h0=h0):
            p = raw.detach().clone().requires_grad_(True)
            return fn(c3_table(p, "SO4x3")[idx], h0)

        record_timing(
            "A",
            "SO4x3",
            "SO4x3-seq",
            length,
            None,
            b_a,
            48,
            lambda ops32=ops32, h0=h0: so4_vec_seq(ops32, h0),
            lambda: _so4_bwd(so4_vec_seq),
        )
        record_timing(
            "A",
            "SO4x3",
            "SO4x3-prefix",
            length,
            None,
            b_a,
            48,
            lambda ops32=ops32, h0=h0: so4_vec_prefix(ops32, h0),
            lambda: _so4_bwd(so4_vec_prefix),
            parity_ok=_parity_ok(p_pref),
        )
        for csz in ra["chunks"]:
            if length % csz:
                continue
            record_timing(
                "A",
                "SO4x3",
                "SO4x3-chunked",
                length,
                csz,
                b_a,
                48,
                lambda ops32=ops32, h0=h0, csz=csz: so4_vec_chunked(ops32, h0, csz),
                lambda csz=csz: _so4_bwd(lambda o, h, csz=csz: so4_vec_chunked(o, h, csz)),
                parity_ok=so4_chunk_parity[csz],
            )
        del raw, idx, h0, ops32, _so4_bwd
        gc.collect()

        # 2. DP2 (m=2, n=3, d=2, f=2 -> 12 FP32 = 48 B) & DP1 (f=1 -> 48 B)
        for label, factors in (("DP2", 2), ("DP1", 1)):
            s = seed + 1000 * factors + length
            k64_full, v64_full, b64_full, hh0_64_full, _ = make_householder_inputs(
                b_a, 2, length, factors, 3, 2, seed=s, device="cpu", dtype=torch.float64
            )
            k = k64_full.to(device=device, dtype=torch.float32)
            v = v64_full.to(device=device, dtype=torch.float32)
            beta = b64_full.to(device=device, dtype=torch.float32)
            hh0 = hh0_64_full.to(device=device, dtype=torch.float32)
            k64 = k64_full[:b_p64_a].clone()
            v64 = v64_full[:b_p64_a].clone()
            b64 = b64_full[:b_p64_a].clone()
            hh0_64 = hh0_64_full[:b_p64_a].clone()
            del k64_full, v64_full, b64_full, hh0_64_full
            dp_chunk_parity = {}
            with torch.no_grad():
                seq_dp_32 = householder_seq(k, v, beta, hh0)
                seq_dp_64 = householder_seq(k64, v64, b64, hh0_64)
                for csz in ra["chunks"]:
                    if length % csz:
                        continue
                    wy_32 = householder_wy_chunked(k, v, beta, hh0, csz)
                    wy_64 = householder_wy_chunked(k64, v64, b64, hh0_64, csz)
                    p_wy = {
                        "regime": "A",
                        "family": label,
                        "variant": f"{label}-WY",
                        "length": length,
                        "chunk": csz,
                        **drift_metrics(wy_32, seq_dp_32, seq_dp_64, wy_64),
                    }
                    parity_rows.append(p_wy)
                    dp_chunk_parity[csz] = _parity_ok(p_wy)
                del seq_dp_32, seq_dp_64, k64, v64, b64, hh0_64

            def _dp_bwd(fn, k=k, v=v, beta=beta, hh0=hh0):
                kk = k.detach().clone().requires_grad_(True)
                vv = v.detach().clone().requires_grad_(True)
                bb = beta.detach().clone().requires_grad_(True)
                return fn(kk, vv, bb, hh0)

            record_timing(
                "A",
                label,
                f"{label}-seq",
                length,
                None,
                b_a,
                48,
                lambda k=k, v=v, beta=beta, hh0=hh0: householder_seq(k, v, beta, hh0),
                lambda k=k, v=v, beta=beta, hh0=hh0: _dp_bwd(householder_seq, k, v, beta, hh0),
            )
            for csz in ra["chunks"]:
                if length % csz:
                    continue
                record_timing(
                    "A",
                    label,
                    f"{label}-WY",
                    length,
                    csz,
                    b_a,
                    48,
                    lambda k=k, v=v, beta=beta, hh0=hh0, csz=csz: householder_wy_chunked(
                        k, v, beta, hh0, csz
                    ),
                    lambda k=k, v=v, beta=beta, hh0=hh0, csz=csz: _dp_bwd(
                        lambda a, b_, c_, h_, csz=csz: householder_wy_chunked(a, b_, c_, h_, csz),
                        k,
                        v,
                        beta,
                        hh0,
                    ),
                    parity_ok=dp_chunk_parity[csz],
                )
            del k, v, beta, hh0, _dp_bwd
            gc.collect()

        # 3. Optional M2 rank-2 Cayley hook in Regime A (48 B state)
        if M2_CAYLEY_HOOK is not None:
            gen = torch.Generator(device="cpu").manual_seed(seed + 7000 + length)
            u64_full = torch.randn(b_a, length, 12, generator=gen, dtype=torch.float64) * 0.25
            w64_full = torch.randn(b_a, length, 12, generator=gen, dtype=torch.float64) * 0.25
            h64_full = torch.zeros(b_a, 12, dtype=torch.float64)
            h64_full[:, 0] = 1.0
            u32 = u64_full.to(device=device, dtype=torch.float32)
            w32 = w64_full.to(device=device, dtype=torch.float32)
            h_m2 = h64_full.to(device=device, dtype=torch.float32)
            u64 = u64_full[:b_p64_a].clone()
            w64 = w64_full[:b_p64_a].clone()
            h64 = h64_full[:b_p64_a].clone()
            del u64_full, w64_full, h64_full

            m2_chunk_parity = {}
            with torch.no_grad():
                m2_seq = M2_CAYLEY_HOOK(u32, w32, h_m2, None)
                m2_seq64 = M2_CAYLEY_HOOK(u64, w64, h64, None)
                for csz in ra["chunks"]:
                    if length % csz:
                        continue
                    m2_ch = M2_CAYLEY_HOOK(u32, w32, h_m2, csz)
                    m2_ch64 = M2_CAYLEY_HOOK(u64, w64, h64, csz)
                    p_m2 = {
                        "regime": "A",
                        "family": "M2-Cayley",
                        "variant": "M2-Cayley-chunked",
                        "length": length,
                        "chunk": csz,
                        **drift_metrics(m2_ch, m2_seq, m2_seq64, m2_ch64),
                    }
                    parity_rows.append(p_m2)
                    m2_chunk_parity[csz] = _parity_ok(p_m2)
                del m2_seq, m2_seq64, u64, w64, h64

            def _m2_bwd(csz, u32=u32, w32=w32, h_m2=h_m2):
                uu = u32.detach().clone().requires_grad_(True)
                ww = w32.detach().clone().requires_grad_(True)
                return M2_CAYLEY_HOOK(uu, ww, h_m2, csz)

            record_timing(
                "A",
                "M2-Cayley",
                "M2-Cayley-seq",
                length,
                None,
                b_a,
                48,
                lambda u32=u32, w32=w32, h_m2=h_m2: M2_CAYLEY_HOOK(u32, w32, h_m2, None),
                lambda: _m2_bwd(None),
            )
            for csz in ra["chunks"]:
                if length % csz:
                    continue
                record_timing(
                    "A",
                    "M2-Cayley",
                    "M2-Cayley-chunked",
                    length,
                    csz,
                    b_a,
                    48,
                    lambda u32=u32, w32=w32, h_m2=h_m2, csz=csz: M2_CAYLEY_HOOK(
                        u32, w32, h_m2, csz
                    ),
                    lambda csz=csz: _m2_bwd(csz),
                    parity_ok=m2_chunk_parity[csz],
                )
            del u32, w32, h_m2, _m2_bwd
            gc.collect()

    # ------------------------------------------------------------------
    # Regime B: Matrix-memory scaling (H x d x d matched terminal state, q=None)
    # ------------------------------------------------------------------
    rb = spec["regime_b"]
    b_b, h_b = rb["batch"], rb["heads"]
    b_p64_b = min(b_b, 2)

    for dim in rb["dims"]:
        state_bytes = h_b * dim * dim * 4
        for length in rb["lengths"]:
            # 1. Matrix-state DP2 (n_h=2, terminal state q=None) sequential vs chunked WY
            s_dp = seed + 50000 + dim * 100 + length
            k64_full, v64_full, b64_full, hh0_64_full, _ = make_householder_inputs(
                b_b, h_b, length, 2, dim, dim, seed=s_dp, device="cpu", dtype=torch.float64
            )
            k = k64_full.to(device=device, dtype=torch.float32)
            v = v64_full.to(device=device, dtype=torch.float32)
            beta = b64_full.to(device=device, dtype=torch.float32)
            hh0 = hh0_64_full.to(device=device, dtype=torch.float32)
            k64 = k64_full[:b_p64_b].clone()
            v64 = v64_full[:b_p64_b].clone()
            b64 = b64_full[:b_p64_b].clone()
            hh0_64 = hh0_64_full[:b_p64_b].clone()
            del k64_full, v64_full, b64_full, hh0_64_full
            dp_m_parity = {}
            with torch.no_grad():
                seq_m32 = householder_seq(k, v, beta, hh0, q=None)
                seq_m64 = householder_seq(k64, v64, b64, hh0_64, q=None)
                for csz in rb["chunks"]:
                    if length % csz:
                        continue
                    wy_m32 = householder_wy_chunked(k, v, beta, hh0, csz, q=None)
                    wy_m64 = householder_wy_chunked(k64, v64, b64, hh0_64, csz, q=None)
                    p_mwy = {
                        "regime": f"B-d{dim}",
                        "family": "DP2-mat",
                        "variant": "DP2-mat-WY",
                        "length": length,
                        "chunk": csz,
                        **drift_metrics(wy_m32, seq_m32, seq_m64, wy_m64),
                    }
                    parity_rows.append(p_mwy)
                    dp_m_parity[csz] = _parity_ok(p_mwy)
                del seq_m32, seq_m64, k64, v64, b64, hh0_64

            def _dp_mat_bwd(fn, k=k, v=v, beta=beta, hh0=hh0):
                kk = k.detach().clone().requires_grad_(True)
                vv = v.detach().clone().requires_grad_(True)
                bb = beta.detach().clone().requires_grad_(True)
                return fn(kk, vv, bb, hh0)

            record_timing(
                f"B-d{dim}",
                "DP2-mat",
                "DP2-mat-seq",
                length,
                None,
                b_b,
                state_bytes,
                lambda k=k, v=v, beta=beta, hh0=hh0: householder_seq(k, v, beta, hh0, q=None),
                lambda k=k, v=v, beta=beta, hh0=hh0: _dp_mat_bwd(
                    lambda a, b_, c_, h_: householder_seq(a, b_, c_, h_, q=None),
                    k,
                    v,
                    beta,
                    hh0,
                ),
            )
            for csz in rb["chunks"]:
                if length % csz:
                    continue
                record_timing(
                    f"B-d{dim}",
                    "DP2-mat",
                    "DP2-mat-WY",
                    length,
                    csz,
                    b_b,
                    state_bytes,
                    lambda k=k, v=v, beta=beta, hh0=hh0, csz=csz: householder_wy_chunked(
                        k, v, beta, hh0, csz, q=None
                    ),
                    lambda k=k, v=v, beta=beta, hh0=hh0, csz=csz: _dp_mat_bwd(
                        lambda a, b_, c_, h_, csz=csz: householder_wy_chunked(
                            a, b_, c_, h_, csz, q=None
                        ),
                        k,
                        v,
                        beta,
                        hh0,
                    ),
                    parity_ok=dp_m_parity[csz],
                )
            del k, v, beta, hh0, _dp_mat_bwd
            gc.collect()

            # 2. Value-axis SO4-block matrix memory (d/4 lanes, C4-style, terminal state)
            s_so4 = seed + 90000 + dim * 100 + length
            ks64_full, vs64_full, raw64, idx64_full, m0_64_full = make_so4_mat_inputs(
                b_b, h_b, length, dim, dim, seed=s_so4, device="cpu", dtype=torch.float64
            )
            ks = ks64_full.to(device=device, dtype=torch.float32)
            vs = vs64_full.to(device=device, dtype=torch.float32)
            raw_s = raw64.to(device=device, dtype=torch.float32)
            idx_s = idx64_full.to(device=device)
            m0 = m0_64_full.to(device=device, dtype=torch.float32)
            ks64 = ks64_full[:b_p64_b].clone()
            vs64 = vs64_full[:b_p64_b].clone()
            idx64 = idx64_full[:b_p64_b].clone()
            m0_64 = m0_64_full[:b_p64_b].clone()
            del ks64_full, vs64_full, idx64_full, m0_64_full
            so4_m_parity = {}
            with torch.no_grad():
                g32 = c3_table(raw_s, "SO4x")[idx_s]
                g64 = c3_table(raw64, "SO4x")[idx64]
                seq_s32 = so4_mat_seq(ks, vs, g32, m0)
                seq_s64 = so4_mat_seq(ks64, vs64, g64, m0_64)
                for csz in rb["chunks"]:
                    if length % csz:
                        continue
                    ch_s32 = so4_mat_chunked(ks, vs, g32, m0, csz)
                    ch_s64 = so4_mat_chunked(ks64, vs64, g64, m0_64, csz)
                    p_ms = {
                        "regime": f"B-d{dim}",
                        "family": "SO4-mat",
                        "variant": "SO4-mat-chunked",
                        "length": length,
                        "chunk": csz,
                        **drift_metrics(ch_s32, seq_s32, seq_s64, ch_s64),
                    }
                    parity_rows.append(p_ms)
                    so4_m_parity[csz] = _parity_ok(p_ms)
                del seq_s32, seq_s64, g64, ks64, vs64, raw64, idx64, m0_64

            def _so4_mat_bwd(fn, ks=ks, vs=vs, raw_s=raw_s, idx_s=idx_s, m0=m0):
                kk = ks.detach().clone().requires_grad_(True)
                vv = vs.detach().clone().requires_grad_(True)
                rr = raw_s.detach().clone().requires_grad_(True)
                return fn(kk, vv, c3_table(rr, "SO4x")[idx_s], m0)

            record_timing(
                f"B-d{dim}",
                "SO4-mat",
                "SO4-mat-seq",
                length,
                None,
                b_b,
                state_bytes,
                lambda ks=ks, vs=vs, g32=g32, m0=m0: so4_mat_seq(ks, vs, g32, m0),
                lambda ks=ks, vs=vs, raw_s=raw_s, idx_s=idx_s, m0=m0: _so4_mat_bwd(
                    so4_mat_seq, ks, vs, raw_s, idx_s, m0
                ),
            )
            for csz in rb["chunks"]:
                if length % csz:
                    continue
                record_timing(
                    f"B-d{dim}",
                    "SO4-mat",
                    "SO4-mat-chunked",
                    length,
                    csz,
                    b_b,
                    state_bytes,
                    lambda ks=ks, vs=vs, g32=g32, m0=m0, csz=csz: so4_mat_chunked(
                        ks, vs, g32, m0, csz
                    ),
                    lambda ks=ks, vs=vs, raw_s=raw_s, idx_s=idx_s, m0=m0, csz=csz: _so4_mat_bwd(
                        lambda a, b_, g_, m_, csz=csz: so4_mat_chunked(a, b_, g_, m_, csz),
                        ks,
                        vs,
                        raw_s,
                        idx_s,
                        m0,
                    ),
                    parity_ok=so4_m_parity[csz],
                )
            del ks, vs, raw_s, idx_s, m0, g32, _so4_mat_bwd
            gc.collect()

    all_fp32_ok = all(r["within_1e3"] for r in parity_rows)
    all_fp64_ok = all(
        r["fp64_within_1e10"] for r in parity_rows if r["fp64_within_1e10"] is not None
    )
    fp32_vals = [r["max_abs_vs_seq_fp32"] for r in parity_rows]
    fp64_vals = [
        r["fp64_max_abs_vs_seq"] for r in parity_rows if r["fp64_within_1e10"] is not None
    ]
    max_fp32_drift = max(fp32_vals) if all(v is not None for v in fp32_vals) else None
    max_fp64_parity = (
        max(fp64_vals, default=0.0) if all(v is not None for v in fp64_vals) else None
    )

    def write_json(name, obj):
        (out / name).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")

    write_json("plan.json", plan)
    write_json(
        "parity.json",
        {
            "all_within_1e3": all_fp32_ok,
            "all_fp64_within_1e10": all_fp64_ok,
            "skipped_timing": skipped_rows,
            "rows": parity_rows,
        },
    )
    write_json("timings.json", {"rows": timing_rows, "skipped": skipped_rows})
    (out / "summary.md").write_text(render_summary(plan, parity_rows, timing_rows, skipped_rows))

    files = {p.name: sha_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    report = {
        "mode": mode,
        "device": device,
        "source_pin": pin,
        "parity_all_1e3": all_fp32_ok,
        "parity_fp64_all_1e10": all_fp64_ok,
        "skipped_timing_count": len(skipped_rows),
        "max_fp32_drift": max_fp32_drift,
        "max_fp64_parity": max_fp64_parity,
        "wall_s": perf_counter() - t_start,
        "files": files,
    }
    write_json("report.json", report)
    rep_sha = sha_file(out / "report.json")
    if strict_parity and not (all_fp32_ok and all_fp64_ok):
        raise ValueError("Parity gate failed under --strict-parity (evidence preserved in output)")
    return rep_sha, report


def _fmt_sci(val):
    return "nonfinite" if val is None else f"{val:.3e}"


def render_summary(plan, parity_rows, timing_rows, skipped_rows):
    lines = [
        f"# Track B · M3 Hardware Microbenchmark ({plan['mode']} · {plan['hardware']})",
        "",
        "Regime B compares matched terminal states (`q=None`). Within-family speedups are",
        "reported separately from raw timings to isolate scan vs. sequential amortization;",
        "note SO4 backward includes `matrix_exp` table build while DP backward differentiates",
        "input tensors directly. Peak memory reports incremental CUDA allocation",
        "(`peak_delta_bytes`) above post-warmup baseline with warmup outputs released.",
        "",
        "## Numerical Parity (Same-Precision FP64 & FP32, plus FP32 vs FP64)",
        "",
        "| Regime | Variant | L | C | FP64 parity | max_abs FP32 | max_rel FP32 | FP32 vs FP64 | Pass |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in parity_rows:
        c = "-" if r["chunk"] is None else str(r["chunk"])
        p64 = "-" if r["fp64_within_1e10"] is None else _fmt_sci(r["fp64_max_abs_vs_seq"])
        lines.append(
            f"| {r['regime']} | {r['variant']} | {r['length']} | {c} | {p64} | "
            f"{_fmt_sci(r['max_abs_vs_seq_fp32'])} | {_fmt_sci(r['max_rel_vs_seq_fp32'])} | "
            f"{_fmt_sci(r['max_abs_vs_seq_fp64'])} | {_parity_ok(r)} |"
        )

    seq_ref = {
        (r["regime"], r["family"], r["length"]): r
        for r in timing_rows
        if r["variant"].endswith("-seq")
    }
    lines.extend(
        [
            "",
            "## Within-Family Speedups (Parallel / Chunked vs. Sequential Baseline)",
            "",
            "| Regime | Family | Variant | L | C | Fwd speedup | Fwd+Bwd speedup | Delta MB (Bwd) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in timing_rows:
        if r["variant"].endswith("-seq"):
            continue
        base = seq_ref.get((r["regime"], r["family"], r["length"]))
        if base is None:
            continue
        c = "-" if r["chunk"] is None else str(r["chunk"])
        f_sp = base["forward"]["median_ms"] / r["forward"]["median_ms"]
        b_sp = base["forward_backward"]["median_ms"] / r["forward_backward"]["median_ms"]
        pk = (
            "-"
            if r["forward_backward"]["peak_delta_bytes"] is None
            else f"{r['forward_backward']['peak_delta_bytes'] / 1e6:.2f}"
        )
        lines.append(
            f"| {r['regime']} | {r['family']} | {r['variant']} | {r['length']} | {c} | "
            f"{f_sp:.2f}x | {b_sp:.2f}x | {pk} |"
        )

    lines.extend(
        [
            "",
            "## Raw Throughput & Incremental Peak Memory",
            "",
            "| Regime | Family | Variant | L | C | State B | Fwd ms (IQR) | Fwd tok/s | Fwd+Bwd ms (IQR) | Fwd+Bwd tok/s | Delta MB (Bwd) |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in timing_rows:
        c = "-" if r["chunk"] is None else str(r["chunk"])
        f, b = r["forward"], r["forward_backward"]
        pk = "-" if b["peak_delta_bytes"] is None else f"{b['peak_delta_bytes'] / 1e6:.2f}"
        lines.append(
            f"| {r['regime']} | {r['family']} | {r['variant']} | {r['length']} | {c} | "
            f"{r['state_bytes']} | {f['median_ms']:.2f} ({f['iqr_ms']:.2f}) | "
            f"{f['tokens_per_s']:,.0f} | {b['median_ms']:.2f} ({b['iqr_ms']:.2f}) | "
            f"{b['tokens_per_s']:,.0f} | {pk} |"
        )
    if skipped_rows:
        lines.extend(["", f"Skipped timing due to parity failure: {len(skipped_rows)} rows."])
    return "\n".join(lines) + "\n"


def verify_report(out_dir, expected_sha, *, require_parity=True):
    out = Path(out_dir)
    rep_path = out / "report.json"
    if sha_file(rep_path) != expected_sha:
        raise ValueError("report seal mismatch")
    report = json.loads(rep_path.read_text())
    pin, _ = source_pin()
    if report["source_pin"] != pin:
        raise ValueError("source pin mismatch")
    expected_files = {"plan.json", "parity.json", "timings.json", "summary.md"}
    actual_files = {p.name for p in out.iterdir() if p.is_file() and p.name != "report.json"}
    if set(report["files"]) != expected_files or actual_files != expected_files:
        raise ValueError("unexpected artifact file set")
    for fname, digest in report["files"].items():
        if sha_file(out / fname) != digest:
            raise ValueError(f"file seal mismatch: {fname}")
    plan = json.loads((out / "plan.json").read_text())
    parity = json.loads((out / "parity.json").read_text())
    timings = json.loads((out / "timings.json").read_text())
    recomp_fp32 = all(r["within_1e3"] for r in parity["rows"])
    recomp_fp64 = all(
        r["fp64_within_1e10"] for r in parity["rows"] if r["fp64_within_1e10"] is not None
    )
    recomp_failed = sum(not _parity_ok(r) for r in parity["rows"])
    if (
        plan["source_pin"] != pin
        or parity["all_within_1e3"] != report["parity_all_1e3"]
        or parity["all_fp64_within_1e10"] != report["parity_fp64_all_1e10"]
        or parity["all_within_1e3"] != recomp_fp32
        or parity["all_fp64_within_1e10"] != recomp_fp64
        or len(timings["skipped"]) != report["skipped_timing_count"]
        or len(timings["skipped"]) != recomp_failed
    ):
        raise ValueError("plan or parity mismatch")
    if (out / "summary.md").read_text() != render_summary(
        plan, parity["rows"], timings["rows"], timings["skipped"]
    ):
        raise ValueError("summary drift")
    if require_parity and not (
        report["parity_all_1e3"]
        and report["parity_fp64_all_1e10"]
        and report["skipped_timing_count"] == 0
    ):
        raise ValueError(
            "parity certification failed: "
            f"parity_all_1e3={report['parity_all_1e3']}, "
            f"parity_fp64_all_1e10={report['parity_fp64_all_1e10']}, "
            f"skipped_timing_count={report['skipped_timing_count']}"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("pin")
    vsub = subs.add_parser("verify")
    vsub.add_argument("--out", type=Path, required=True)
    vsub.add_argument("--report-sha256", required=True)
    vsub.add_argument(
        "--allow-parity-failure",
        action="store_true",
        help="Verify file seals even when parity certification fails (emits certified=false).",
    )
    for mode in ("smoke", "bench"):
        sub = subs.add_parser(mode)
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sub.add_argument("--warmup", type=int, default=1 if mode == "smoke" else 5)
        sub.add_argument("--repeats", type=int, default=3 if mode == "smoke" else 20)
        sub.add_argument("--seed", type=int, default=843100)
        sub.add_argument("--strict-parity", action="store_true")
    args = parser.parse_args()
    if args.action == "pin":
        print(source_pin()[0])
    elif args.action == "verify":
        rep = verify_report(
            args.out, args.report_sha256, require_parity=not args.allow_parity_failure
        )
        certified = bool(
            rep["parity_all_1e3"]
            and rep["parity_fp64_all_1e10"]
            and rep["skipped_timing_count"] == 0
        )
        print(
            json.dumps(
                {
                    "certified": certified,
                    "seals_valid": True,
                    "mode": rep["mode"],
                    "parity_all_1e3": rep["parity_all_1e3"],
                    "parity_fp64_all_1e10": rep["parity_fp64_all_1e10"],
                    "skipped_timing_count": rep["skipped_timing_count"],
                    "max_fp32_drift": rep["max_fp32_drift"],
                    "max_fp64_parity": rep["max_fp64_parity"],
                },
                sort_keys=True,
            )
        )
    else:
        rep_sha, rep = run_benchmark(
            args.out,
            mode=args.action,
            device=args.device,
            warmup=args.warmup,
            repeats=args.repeats,
            seed=args.seed,
            strict_parity=args.strict_parity,
        )
        print(json.dumps({"report_sha256": rep_sha, **rep}, sort_keys=True))


if __name__ == "__main__":
    main()
