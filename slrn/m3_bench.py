"""M3 clean-room baseline microbenchmark: chunked Householder-WY vs sequential vs SO4-block.

Compares matched-state throughput, peak memory, and exact FP32/FP64 numerical parity in two
regimes:
  - Regime A (SLRN tiny state, 48 B/seq): SO4x3 sequential/prefix/chunked vs DP2/DP1 seq/WY
    (plus an extension hook for M2 rank-2 Cayley associative scan).
  - Regime B (matrix memory, H x d x d): DP2 sequential vs chunked WY vs SO4-block value-axis
    sequential and chunked associative scan.

Pure PyTorch (CPU or CUDA), deterministic, no external kernels or network imports.
"""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .c3 import inclusive_scan, reduce_last, table as c3_table
from .track_b_run import sync

ROOT = Path(__file__).resolve().parents[1]
PIN_FILES = (
    "slrn/m3_bench.py",
    "tests/test_m3_bench.py",
    "docs/track-b-m3-baselines.md",
    "docs/track-b-m3-run.md",
)

# Extension hook for M2 (rank-2 Cayley rotation in R^12) once codex's M2 lands.
# Expected signature: fn(u, w, h0, chunk_size) -> [B, L, 12] or [B, 12] terminal state.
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

    Inputs:
      k:    [B, H, L, f, n] unit keys
      v:    [B, H, L, f, d] values
      beta: [B, H, L, f]    step sizes in (0, 2)
      h0:   [B, H, n, d]    initial state
      q:    optional [B, H, L, n] per-token queries; if supplied, returns [B, H, L, d] outputs
            after the final factor of each token; otherwise returns terminal state H_L [B, H, n, d].
    """
    b, heads, length, factors, _ = k.shape
    h = h0
    outs = [] if q is not None else None
    for t in range(length):
        for j in range(factors):
            kj = k[:, :, t, j]  # [B, H, n]
            vj = v[:, :, t, j]  # [B, H, d]
            bj = beta[:, :, t, j].unsqueeze(-1)  # [B, H, 1]
            htk = (kj.unsqueeze(-2) @ h).squeeze(-2)  # [B, H, d]
            r = bj * (vj - htk)
            h = h + kj.unsqueeze(-1) * r.unsqueeze(-2)
        if outs is not None:
            outs.append((q[:, :, t].unsqueeze(-2) @ h).squeeze(-2))
    return torch.stack(outs, dim=2) if outs is not None else h


def householder_wy_chunked(k, v, beta, h0, chunk_size, q=None):
    """Exact chunked compact Householder-WY parallel scan.

    Within each chunk of C tokens (m = C * f micro-steps), solves the unit lower-triangular
    system L [W | U] = [B K | B V] where L = I_m + B * strict_lower(K K^T) in parallel across
    all chunks, then advances state across L/C chunks via H_next = H + K^T (U - W H).
    """
    b, heads, length, factors, n = k.shape
    d = v.shape[-1]
    if length % chunk_size != 0:
        raise ValueError(f"length {length} must be divisible by chunk_size {chunk_size}")
    n_chunks = length // chunk_size
    m = chunk_size * factors

    # Pack chunks: [B, H, n_chunks, m, ...]
    kc = k.reshape(b, heads, n_chunks, m, n)
    vc = v.reshape(b, heads, n_chunks, m, d)
    bc = beta.reshape(b, heads, n_chunks, m)

    # Build L = I_m + diag(bc) @ strict_lower(K K^T), det(L) = 1.
    gram = kc @ kc.transpose(-1, -2)  # [B, H, n_chunks, m, m]
    strict_lower = torch.tril(gram, diagonal=-1)
    eye_m = torch.eye(m, dtype=k.dtype, device=k.device)
    lower = eye_m + bc.unsqueeze(-1) * strict_lower

    # Solve L [W | U] = [B K | B V] in one batched triangular solve.
    bk = bc.unsqueeze(-1) * kc
    bv = bc.unsqueeze(-1) * vc
    rhs = torch.cat((bk, bv), dim=-1)  # [B, H, n_chunks, m, n + d]
    sol = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
    w_all, u_all = sol.split((n, d), dim=-1)  # [B, H, n_chunks, m, n] and [..., m, d]

    if q is not None:
        qc = q.reshape(b, heads, n_chunks, chunk_size, n)
        # Causal mask selecting micro-steps <= (token_idx + 1) * factors - 1.
        tok_end = (torch.arange(chunk_size, device=k.device) + 1) * factors - 1
        step_ix = torch.arange(m, device=k.device)
        causal = (step_ix[None, :] <= tok_end[:, None]).to(k.dtype)  # [C, m]
        qk_causal = (qc @ kc.transpose(-1, -2)) * causal  # [B, H, n_chunks, C, m]

    h = h0
    outs = [] if q is not None else None
    for c in range(n_chunks):
        wc = w_all[:, :, c]  # [B, H, m, n]
        uc = u_all[:, :, c]  # [B, H, m, d]
        rc = uc - wc @ h  # [B, H, m, d]
        if outs is not None:
            outs.append(qc[:, :, c] @ h + qk_causal[:, :, c] @ rc)
        h = h + kc[:, :, c].transpose(-1, -2) @ rc
    return torch.cat(outs, dim=2) if outs is not None else h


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
    # [B, H, n, lanes, 4] -> [B, H, lanes, n, 4] @ [B, H, lanes, 4, 4]^T
    x = mem.reshape(b, heads, n, lanes, 4).transpose(2, 3)
    return (x @ g.transpose(-1, -2)).transpose(2, 3).reshape(b, heads, n, d)


def so4_mat_seq(k, v, g, m0):
    """Sequential value-axis SO4-block matrix memory: M_{t+1} = M_t G_t^T + k_t v_t^T."""
    m = m0
    length = k.shape[2]
    for t in range(length):
        m = _apply_so4_value_axis(m, g[:, :, t]) + k[:, :, t].unsqueeze(-1) * v[:, :, t].unsqueeze(
            -2
        )
    return m


def so4_mat_chunked(k, v, g, m0, chunk_size):
    """Chunked associative SO4-block matrix memory scan (zero triangular solves).

    Inside each chunk of C tokens, computes suffix products S_s = G_{C-1} ... G_{s+1} via
    parallel O(log C) scan in reverse, rotates values v_rot_s = S_s v_s, forms chunk write
    Delta_chunk = K_chunk^T V_rot_chunk in one GEMM, and updates across L/C chunks.
    """
    b, heads, length, n = k.shape
    d = v.shape[-1]
    lanes = d // 4
    if length % chunk_size != 0:
        raise ValueError(f"length {length} must be divisible by chunk_size {chunk_size}")
    n_chunks = length // chunk_size

    kc = k.reshape(b, heads, n_chunks, chunk_size, n)
    vc = v.reshape(b, heads, n_chunks, chunk_size, lanes, 4)
    gc = g.reshape(b * heads * n_chunks, chunk_size, lanes, 4, 4)

    # Suffix products: for index s, we need G_{C-1} ... G_{s+1} (identity at s = C-1).
    # Reverse gc so chronological index C-1..0 becomes 0..C-1; inclusive scan with right-mul
    # gives P_r = G_{C-1} ... G_{C-1-r}. Shift by 1 with identity for s = C-1.
    rev = gc.flip(1)
    # Right-multiply so later in reversed order goes on the right: P_{r} = P_{r-1} @ rev_r.
    rev_scan = inclusive_scan(rev, lambda later, earlier: earlier @ later)
    g_total = rev_scan[:, -1].reshape(b, heads, n_chunks, lanes, 4, 4)
    eye4 = torch.eye(4, dtype=g.dtype, device=g.device).expand(
        b * heads * n_chunks, 1, lanes, 4, 4
    )
    suffix = torch.cat((eye4, rev_scan[:, :-1]), dim=1).flip(1)
    suffix = suffix.reshape(b, heads, n_chunks, chunk_size, lanes, 4, 4)

    # Rotate every write inside each chunk in parallel, then contract K^T V_rot via GEMM.
    v_rot = (suffix @ vc.unsqueeze(-1)).squeeze(-1).reshape(b, heads, n_chunks, chunk_size, d)
    delta = kc.transpose(-1, -2) @ v_rot  # [B, H, n_chunks, n, d]

    m = m0
    for c in range(n_chunks):
        m = _apply_so4_value_axis(m, g_total[:, :, c]) + delta[:, :, c]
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
    # Beta centered near 1.99 (matching PR #126 reflection-adjacent operating regime).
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
    # Token-indexed 6-element SO(4)^3 table (matching PR #124/PR #126).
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
    # Per-head, per-token skew angles -> SO(4) blocks via matrix_exp (token-table indexed).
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


def drift_metrics(cand_fp32, seq_fp32, seq_fp64):
    c64 = cand_fp32.detach().double()
    s32_64 = seq_fp32.detach().double()
    s64 = seq_fp64.detach().double()
    abs_32 = float((c64 - s32_64).abs().max().item())
    denom = max(float(s32_64.abs().max().item()), 1e-12)
    rel_32 = abs_32 / denom
    abs_64 = float((c64 - s64).abs().max().item())
    within = bool(torch.allclose(cand_fp32.detach(), seq_fp32.detach(), rtol=1e-3, atol=1e-3))
    return {
        "max_abs_vs_seq_fp32": abs_32,
        "max_rel_vs_seq_fp32": rel_32,
        "max_abs_vs_seq_fp64": abs_64,
        "within_1e3": within,
    }


def measure_fn(fn, *, device, warmup, repeats, backward=False):
    for _ in range(warmup):
        out = fn()
        if backward:
            out.square().mean().backward()
    sync(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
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
        else:
            t0 = perf_counter()
            out = fn()
            if backward:
                out.square().mean().backward()
            samples_ms.append((perf_counter() - t0) * 1e3)
    peak = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
    arr = np.asarray(samples_ms, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25.0, 50.0, 75.0])
    return {
        "median_ms": float(med),
        "iqr_ms": float(q75 - q25),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
        "peak_bytes": peak,
    }


def benchmark_spec(mode):
    if mode == "smoke":
        return {
            "regime_a": {"batch": 4, "lengths": [16, 32], "chunks": [8, 16]},
            "regime_b": {"batch": 2, "heads": 2, "dims": [8], "lengths": [32], "chunks": [16]},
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

    def record_timing(regime, variant, length, chunk, batch, state_bytes, fwd_fn, bwd_factory):
        with torch.no_grad():
            fwd = measure_fn(fwd_fn, device=device, warmup=warmup, repeats=repeats, backward=False)
        fwd["tokens_per_s"] = float(batch * length / (fwd["median_ms"] * 1e-3))

        def step():
            return bwd_factory()

        bwd = measure_fn(step, device=device, warmup=warmup, repeats=repeats, backward=True)
        bwd["tokens_per_s"] = float(batch * length / (bwd["median_ms"] * 1e-3))
        timing_rows.append(
            {
                "regime": regime,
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
    # Regime A: SLRN tiny state (48 B / seq)
    # ------------------------------------------------------------------
    ra = spec["regime_a"]
    b_a = ra["batch"]
    for length in ra["lengths"]:
        # 1. SO4x3 (3 lanes x 4 scalars = 12 FP32 = 48 B)
        raw, idx, h0 = make_so4_vec_inputs(b_a, length, seed=seed + length, device=device)
        raw64, idx64, h0_64 = make_so4_vec_inputs(
            b_a, length, seed=seed + length, device="cpu", dtype=torch.float64
        )
        with torch.no_grad():
            ops32 = c3_table(raw, "SO4x3")[idx]
            seq_so4_32 = so4_vec_seq(ops32, h0)
            seq_so4_64 = so4_vec_seq(c3_table(raw64, "SO4x3")[idx64], h0_64)
            pref_so4_32 = so4_vec_prefix(ops32, h0)
            parity_rows.append(
                {
                    "regime": "A",
                    "variant": "SO4x3-prefix",
                    "length": length,
                    "chunk": None,
                    **drift_metrics(pref_so4_32, seq_so4_32, seq_so4_64),
                }
            )
            for csz in ra["chunks"]:
                if length % csz:
                    continue
                ch_so4_32 = so4_vec_chunked(ops32, h0, csz)
                parity_rows.append(
                    {
                        "regime": "A",
                        "variant": "SO4x3-chunked",
                        "length": length,
                        "chunk": csz,
                        **drift_metrics(ch_so4_32, seq_so4_32, seq_so4_64),
                    }
                )

        def _so4_bwd(fn):
            p = raw.detach().clone().requires_grad_(True)
            return fn(c3_table(p, "SO4x3")[idx], h0)

        record_timing(
            "A",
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
            "SO4x3-prefix",
            length,
            None,
            b_a,
            48,
            lambda ops32=ops32, h0=h0: so4_vec_prefix(ops32, h0),
            lambda: _so4_bwd(so4_vec_prefix),
        )
        for csz in ra["chunks"]:
            if length % csz:
                continue
            record_timing(
                "A",
                "SO4x3-chunked",
                length,
                csz,
                b_a,
                48,
                lambda ops32=ops32, h0=h0, csz=csz: so4_vec_chunked(ops32, h0, csz),
                lambda csz=csz: _so4_bwd(lambda o, h, csz=csz: so4_vec_chunked(o, h, csz)),
            )

        # 2. DP2 (m=2, n=3, d=2, f=2 -> 12 FP32 = 48 B) & DP1 (f=1 -> 48 B)
        for label, factors in (("DP2", 2), ("DP1", 1)):
            s = seed + 1000 * factors + length
            k, v, beta, hh0, _ = make_householder_inputs(
                b_a, 2, length, factors, 3, 2, seed=s, device=device
            )
            k64, v64, b64, hh0_64, _ = make_householder_inputs(
                b_a, 2, length, factors, 3, 2, seed=s, device="cpu", dtype=torch.float64
            )
            with torch.no_grad():
                seq_dp_32 = householder_seq(k, v, beta, hh0)
                seq_dp_64 = householder_seq(k64, v64, b64, hh0_64)
                for csz in ra["chunks"]:
                    if length % csz:
                        continue
                    wy_32 = householder_wy_chunked(k, v, beta, hh0, csz)
                    parity_rows.append(
                        {
                            "regime": "A",
                            "variant": f"{label}-WY",
                            "length": length,
                            "chunk": csz,
                            **drift_metrics(wy_32, seq_dp_32, seq_dp_64),
                        }
                    )

            def _dp_bwd(fn, k=k, v=v, beta=beta, hh0=hh0):
                kk = k.detach().clone().requires_grad_(True)
                vv = v.detach().clone().requires_grad_(True)
                bb = beta.detach().clone().requires_grad_(True)
                return fn(kk, vv, bb, hh0)

            record_timing(
                "A",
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
                )

    # ------------------------------------------------------------------
    # Regime B: Matrix-memory scaling (H x d x d matched state bytes)
    # ------------------------------------------------------------------
    rb = spec["regime_b"]
    b_b, h_b = rb["batch"], rb["heads"]
    for dim in rb["dims"]:
        state_bytes = h_b * dim * dim * 4
        for length in rb["lengths"]:
            # 1. Matrix-state DP2 (n_h=2) sequential vs chunked WY
            s_dp = seed + 50000 + dim * 100 + length
            k, v, beta, hh0, q = make_householder_inputs(
                b_b, h_b, length, 2, dim, dim, seed=s_dp, device=device
            )
            k64, v64, b64, hh0_64, q64 = make_householder_inputs(
                b_b, h_b, length, 2, dim, dim, seed=s_dp, device="cpu", dtype=torch.float64
            )
            with torch.no_grad():
                seq_m32 = householder_seq(k, v, beta, hh0, q=q)
                seq_m64 = householder_seq(k64, v64, b64, hh0_64, q=q64)
                for csz in rb["chunks"]:
                    if length % csz:
                        continue
                    wy_m32 = householder_wy_chunked(k, v, beta, hh0, csz, q=q)
                    parity_rows.append(
                        {
                            "regime": f"B-d{dim}",
                            "variant": "DP2-mat-WY",
                            "length": length,
                            "chunk": csz,
                            **drift_metrics(wy_m32, seq_m32, seq_m64),
                        }
                    )

            def _dp_mat_bwd(fn, k=k, v=v, beta=beta, hh0=hh0, q=q):
                kk = k.detach().clone().requires_grad_(True)
                vv = v.detach().clone().requires_grad_(True)
                bb = beta.detach().clone().requires_grad_(True)
                qq = q.detach().clone().requires_grad_(True)
                return fn(kk, vv, bb, hh0, qq)

            record_timing(
                f"B-d{dim}",
                "DP2-mat-seq",
                length,
                None,
                b_b,
                state_bytes,
                lambda k=k, v=v, beta=beta, hh0=hh0, q=q: householder_seq(k, v, beta, hh0, q=q),
                lambda k=k, v=v, beta=beta, hh0=hh0, q=q: _dp_mat_bwd(
                    lambda a, b_, c_, h_, q_: householder_seq(a, b_, c_, h_, q=q_),
                    k,
                    v,
                    beta,
                    hh0,
                    q,
                ),
            )
            for csz in rb["chunks"]:
                if length % csz:
                    continue
                record_timing(
                    f"B-d{dim}",
                    "DP2-mat-WY",
                    length,
                    csz,
                    b_b,
                    state_bytes,
                    lambda k=k, v=v, beta=beta, hh0=hh0, q=q, csz=csz: householder_wy_chunked(
                        k, v, beta, hh0, csz, q=q
                    ),
                    lambda k=k, v=v, beta=beta, hh0=hh0, q=q, csz=csz: _dp_mat_bwd(
                        lambda a, b_, c_, h_, q_, csz=csz: householder_wy_chunked(
                            a, b_, c_, h_, csz, q=q_
                        ),
                        k,
                        v,
                        beta,
                        hh0,
                        q,
                    ),
                )

            # 2. Value-axis SO4-block matrix memory (d/4 lanes, C4-style)
            s_so4 = seed + 90000 + dim * 100 + length
            ks, vs, raw_s, idx_s, m0 = make_so4_mat_inputs(
                b_b, h_b, length, dim, dim, seed=s_so4, device=device
            )
            ks64, vs64, raw64, idx64, m0_64 = make_so4_mat_inputs(
                b_b, h_b, length, dim, dim, seed=s_so4, device="cpu", dtype=torch.float64
            )
            with torch.no_grad():
                g32 = c3_table(raw_s, "SO4x")[idx_s]
                seq_s32 = so4_mat_seq(ks, vs, g32, m0)
                seq_s64 = so4_mat_seq(ks64, vs64, c3_table(raw64, "SO4x")[idx64], m0_64)
                for csz in rb["chunks"]:
                    if length % csz:
                        continue
                    ch_s32 = so4_mat_chunked(ks, vs, g32, m0, csz)
                    parity_rows.append(
                        {
                            "regime": f"B-d{dim}",
                            "variant": "SO4-mat-chunked",
                            "length": length,
                            "chunk": csz,
                            **drift_metrics(ch_s32, seq_s32, seq_s64),
                        }
                    )

            def _so4_mat_bwd(fn, ks=ks, vs=vs, raw_s=raw_s, idx_s=idx_s, m0=m0):
                kk = ks.detach().clone().requires_grad_(True)
                vv = vs.detach().clone().requires_grad_(True)
                rr = raw_s.detach().clone().requires_grad_(True)
                return fn(kk, vv, c3_table(rr, "SO4x")[idx_s], m0)

            record_timing(
                f"B-d{dim}",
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
                )

    all_ok = all(r["within_1e3"] for r in parity_rows)
    if strict_parity and not all_ok:
        raise ValueError("FP32 parity exceeded 1e-3 under --strict-parity")

    def write_json(name, obj):
        (out / name).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")

    write_json("plan.json", plan)
    write_json("parity.json", {"all_within_1e3": all_ok, "rows": parity_rows})
    write_json("timings.json", {"rows": timing_rows})
    (out / "summary.md").write_text(render_summary(plan, parity_rows, timing_rows))

    files = {p.name: sha_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    report = {
        "mode": mode,
        "device": device,
        "source_pin": pin,
        "parity_all_1e3": all_ok,
        "max_fp32_drift": max(r["max_abs_vs_seq_fp32"] for r in parity_rows),
        "wall_s": perf_counter() - t_start,
        "files": files,
    }
    write_json("report.json", report)
    return sha_file(out / "report.json"), report


def render_summary(plan, parity_rows, timing_rows):
    lines = [
        f"# Track B · M3 Hardware Microbenchmark ({plan['mode']} · {plan['hardware']})",
        "",
        "## Numerical Parity (FP32 vs Sequential FP32 and FP64)",
        "",
        "| Regime | Variant | L | C | max_abs vs seq FP32 | max_rel vs seq FP32 | max_abs vs seq FP64 | <= 1e-3 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in parity_rows:
        c = "-" if r["chunk"] is None else str(r["chunk"])
        lines.append(
            f"| {r['regime']} | {r['variant']} | {r['length']} | {c} | "
            f"{r['max_abs_vs_seq_fp32']:.3e} | {r['max_rel_vs_seq_fp32']:.3e} | "
            f"{r['max_abs_vs_seq_fp64']:.3e} | {r['within_1e3']} |"
        )
    lines.extend(
        [
            "",
            "## Throughput & Peak Memory",
            "",
            "| Regime | Variant | L | C | State B | Fwd ms (IQR) | Fwd tok/s | Fwd+Bwd ms (IQR) | Fwd+Bwd tok/s | Peak MB (Bwd) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in timing_rows:
        c = "-" if r["chunk"] is None else str(r["chunk"])
        f, b = r["forward"], r["forward_backward"]
        pk = "-" if b["peak_bytes"] is None else f"{b['peak_bytes'] / 1e6:.2f}"
        lines.append(
            f"| {r['regime']} | {r['variant']} | {r['length']} | {c} | {r['state_bytes']} | "
            f"{f['median_ms']:.2f} ({f['iqr_ms']:.2f}) | {f['tokens_per_s']:,.0f} | "
            f"{b['median_ms']:.2f} ({b['iqr_ms']:.2f}) | {b['tokens_per_s']:,.0f} | {pk} |"
        )
    return "\n".join(lines) + "\n"


def verify_report(out_dir, expected_sha):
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
    if plan["source_pin"] != pin or parity["all_within_1e3"] != report["parity_all_1e3"]:
        raise ValueError("plan or parity mismatch")
    if (out / "summary.md").read_text() != render_summary(plan, parity["rows"], timings["rows"]):
        raise ValueError("summary drift")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("pin")
    vsub = subs.add_parser("verify")
    vsub.add_argument("--out", type=Path, required=True)
    vsub.add_argument("--report-sha256", required=True)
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
        rep = verify_report(args.out, args.report_sha256)
        print(
            json.dumps(
                {
                    "verified": True,
                    "mode": rep["mode"],
                    "parity_all_1e3": rep["parity_all_1e3"],
                    "max_fp32_drift": rep["max_fp32_drift"],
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
