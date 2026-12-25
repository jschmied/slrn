"""M8: Protected associative memory — AlphaEdit null-space projection & incremental projection.

Row-key bank convention: M in R^{B x d x d}, read y = k @ M (same as M1/m1_stress).
Compares:
  - delta: standard unprotected Delta write M' = M + s * k (v - k M)^T
  - two: M1 two-sided bounded associative rule (||M'||_2 <= max(1, ||M||_2))
  - alpha_exact / alpha_ridge: AlphaEdit null-space projected Delta write in span(K_0)^perp
    using either factored orthonormal basis Q (+r*d storage) or dense projector P (+d^2)
  - alpha_replace_exact / alpha_replace_ridge: rank-1 downdate removing target key k_i from Q
    so k_i can be overwritten cleanly while all remaining protected neighbours stay intact
  - inc_proj_q / inc_proj_p: dynamic online incremental orthogonal projection (2-pass MGS Q
    vs dense P rank-1 downdate) up to rank exhaustion r = d
  - inc_proj_fifo: bounded-rank incremental orthogonal projection (r_max < d, oldest eviction)

Pure PyTorch, deterministic, CPU-ready, zero external network imports.
"""

import torch
from torch.nn.functional import normalize


def stream(seed, b, d, rho, size, *, n_keys=None, dtype=torch.float64):
    """Exact paired unit-vector stream matching slrn/m1_stress.py."""
    n_tot = 4 * d if n_keys is None else n_keys
    rng = torch.Generator().manual_seed(seed)

    def draw(n):
        return torch.randn(b, n, d, generator=rng, dtype=torch.float64)

    axis = normalize(draw(1), dim=-1)
    noise = draw(n_tot)
    keys = normalize(noise, dim=-1)
    if rho is not None:
        perp = normalize(noise - axis * (axis * noise).sum(-1, True), dim=-1)
        keys = (rho**0.5) * axis + ((1.0 - rho) ** 0.5) * perp
    book = normalize(draw(n_tot), dim=-1)
    if size:
        codes = torch.randint(size, (b, n_tot), generator=rng)
    else:
        codes = torch.arange(n_tot).expand(b, -1).clone()
    return keys.to(dtype=dtype), book.to(dtype=dtype), codes


def delta_write(m, k, v, s=1.0):
    """Standard Delta write on row-key bank M [B, d, d]: M' = M + s * k (v - k M)^T."""
    old = (k.unsqueeze(1) @ m).squeeze(1)
    return m + s * k.unsqueeze(2) * (v - old).unsqueeze(1)


def two_sided_write(m, k, v, s=1.0):
    """Exact M1 two-sided bounded associative rule preserving raw payload amplitude."""
    old = (k.unsqueeze(1) @ m).squeeze(1)
    nxt = m + k.unsqueeze(2) * (v - old).unsqueeze(1)
    u = normalize(v, dim=-1, eps=1e-12)
    perp = m - k.unsqueeze(2) * old.unsqueeze(1)
    nxt = nxt - (perp @ u.unsqueeze(2)) * u.unsqueeze(1)
    return m + s * (nxt - m)


def project_out_q(k, q_basis):
    """Two-pass classical Gram-Schmidt projection onto span(Q)^perp: Q [B, d, r], k [B, d]."""
    if q_basis.shape[-1] == 0:
        return k
    # First pass
    c1 = (q_basis.mT @ k.unsqueeze(-1)).squeeze(-1)
    r1 = k - (q_basis @ c1.unsqueeze(-1)).squeeze(-1)
    # Second pass re-orthogonalization (keeps ||Q^T k_perp|| near machine precision in FP32/FP64)
    c2 = (q_basis.mT @ r1.unsqueeze(-1)).squeeze(-1)
    return r1 - (q_basis @ c2.unsqueeze(-1)).squeeze(-1)


def project_out_p(k, p_mat):
    """Dense projector application k_perp = P k: P [B, d, d], k [B, d]."""
    return (p_mat @ k.unsqueeze(-1)).squeeze(-1)


def alpha_write(m, k, v, k_perp, *, s=1.0, ridge=0.0, tol=1e-7):
    """Regularized rank-1 null-space projected Delta write.

    M' = M + (s / (||k_perp||^2 + ridge)) * k_perp (v - k M)^T
    Returns (m_next, vanished_mask [B], k_perp_norm [B]).
    """
    norm_sq = (k_perp * k_perp).sum(dim=-1)
    knorm = norm_sq.clamp_min(0.0).sqrt()
    vanished = knorm <= tol
    denom = (norm_sq + ridge).clamp_min(1e-30)
    gain = torch.where(vanished, torch.zeros_like(denom), s / denom)
    old = (k.unsqueeze(1) @ m).squeeze(1)
    delta = (gain[:, None] * k_perp).unsqueeze(2) * (v - old).unsqueeze(1)
    return m + delta, vanished, knorm


def orthonormal_basis(keys, *, tol=1e-10):
    """Build orthonormal column basis Q [B, d, r] spanning row keys [B, r, d] via thin QR.

    When r == 0 returns shape [B, d, 0]. Masks near-zero columns safely if rank-deficient.
    """
    b, r, d = keys.shape
    if r == 0:
        return keys.new_zeros(b, d, 0)
    q, r_mat = torch.linalg.qr(keys.mT, mode="reduced")  # q: [B, d, min(d, r)]
    diag = torch.diagonal(r_mat, dim1=-2, dim2=-1).abs()
    keep = (diag > tol).to(q.dtype)
    return q * keep.unsqueeze(1)


def projector_from_q(q_basis):
    """Dense orthogonal projector P = I_d - Q Q^T [B, d, d]."""
    b, d, _ = q_basis.shape
    eye = torch.eye(d, dtype=q_basis.dtype, device=q_basis.device).unsqueeze(0).expand(b, -1, -1)
    if q_basis.shape[-1] == 0:
        return eye.clone()
    return eye - q_basis @ q_basis.mT


def q_ortho_error(q_basis):
    """Max |Q^T Q - I_r| over active (nonzero) columns across the batch."""
    b, _, r = q_basis.shape
    if r == 0:
        return 0.0
    col_norms = q_basis.norm(dim=1)
    active = (col_norms > 0.5).to(q_basis.dtype)
    gram = q_basis.mT @ q_basis
    target = torch.diag_embed(active)
    mask = active.unsqueeze(-1) * active.unsqueeze(-2)
    return float(((gram - target) * mask).abs().max().item())


def p_idem_error(p_mat):
    """Max(|P^2 - P|, |P - P^T|) measuring dense projector numerical drift."""
    idem = (p_mat @ p_mat - p_mat).abs().max()
    sym = (p_mat - p_mat.mT).abs().max()
    return float(torch.maximum(idem, sym).item())


def exact_protected_init(keys, values, *, ridge=0.0):
    """Solve K M = V cleanly for r <= d protected keys [B, r, d] -> M [B, d, d].

    Uses incremental orthogonal projection (identical to exact least-norm solve K^+ V at ridge=0).
    """
    b, r, d = keys.shape
    m = keys.new_zeros(b, d, d)
    if r == 0:
        return m, keys.new_zeros(b, d, 0)
    q_cols = []
    for i in range(r):
        k = keys[:, i]
        v = values[:, i]
        q_cur = torch.stack(q_cols, dim=-1) if q_cols else keys.new_zeros(b, d, 0)
        k_perp = project_out_q(k, q_cur)
        m, vanished, knorm = alpha_write(m, k, v, k_perp, s=1.0, ridge=ridge, tol=1e-10)
        q_new = torch.where(
            vanished[:, None], torch.zeros_like(k_perp), k_perp / knorm.clamp_min(1e-30)[:, None]
        )
        q_cols.append(q_new)
    return m, torch.stack(q_cols, dim=-1)


def replace_on_protected_write(m, k_protected, target_idx, v_new, *, s=1.0, ridge=0.0, tol=1e-7):
    """Rank-1 downdate: remove protected key `target_idx` from Q, then write (k_idx, v_new).

    All r - 1 remaining protected neighbours stay identically untouched (k_j^T delta_M == 0),
    while target_idx is updated cleanly. Equivalent to the bi-orthogonal dual-basis update
    u_idx / (1 + ridge * ||u_idx||^2) where U = (K_0 K_0^T)^{-1} K_0.
    """
    r = k_protected.shape[1]
    k_target = k_protected[:, target_idx]
    if r == 1:
        k_perp = k_target
    else:
        others = torch.cat([k_protected[:, :target_idx], k_protected[:, target_idx + 1 :]], dim=1)
        q_other = orthonormal_basis(others)
        k_perp = project_out_q(k_target, q_other)
    return alpha_write(m, k_target, v_new, k_perp, s=s, ridge=ridge, tol=tol)


class BoundedFifoProjector:
    """Bounded-rank incremental orthogonal projector (r_max < d) with oldest-direction eviction.

    Stores at most r_max recent keys (+r_max * d floats, strictly < d^2). Before writing k_t,
    evicts the oldest slot if full, projects k_t orthogonal to the remaining <= r_max - 1 keys,
    performs the protected Delta write, and inserts k_t into the ring buffer.
    """

    def __init__(self, b, d, r_max, dtype=torch.float64):
        if not 1 <= r_max < d:
            raise ValueError(f"require 1 <= r_max < d, got r_max={r_max}, d={d}")
        self.b = b
        self.d = d
        self.r_max = r_max
        self.buf = torch.zeros(b, r_max, d, dtype=dtype)
        self.count = 0
        self.cursor = 0
        self.last_ortho_err = 0.0

    def write(self, m, k, v, *, s=1.0, ridge=0.0, tol=1e-7):
        if self.count == 0:
            q_basis = k.new_zeros(self.b, self.d, 0)
            slot = 0
        elif self.count < self.r_max:
            active_keys = self.buf[:, : self.count]
            q_basis = orthonormal_basis(active_keys)
            slot = self.count
        else:
            # Evict oldest key at self.cursor; protect the remaining r_max - 1 recent keys.
            slot = self.cursor
            if self.r_max == 1:
                q_basis = k.new_zeros(self.b, self.d, 0)
            else:
                kept = torch.cat([self.buf[:, :slot], self.buf[:, slot + 1 :]], dim=1)
                q_basis = orthonormal_basis(kept)
        self.last_ortho_err = q_ortho_error(q_basis)
        k_perp = project_out_q(k, q_basis)
        m_next, vanished, knorm = alpha_write(m, k, v, k_perp, s=s, ridge=ridge, tol=tol)
        self.buf[:, slot] = k
        if self.count < self.r_max:
            self.count += 1
        self.cursor = (slot + 1) % self.r_max
        return m_next, vanished, knorm


def storage_and_cost_table(d=32):
    """Exact bank + projector storage (floats and FP32 bytes) and per-write MACs."""
    return {
        "delta": {
            "bank_floats": d * d,
            "projector_floats": 0,
            "total_fp32_bytes": 4 * d * d,
            "write_macs": 2 * d * d,
        },
        "two": {
            "bank_floats": d * d,
            "projector_floats": 0,
            "total_fp32_bytes": 4 * d * d,
            "write_macs": 4 * d * d,
        },
        "alpha_q_r16": {
            "bank_floats": d * d,
            "projector_floats": (d // 2) * d,
            "total_fp32_bytes": 4 * (d * d + (d // 2) * d),
            "write_macs": 2 * d * d + 4 * (d // 2) * d,
        },
        "alpha_p_dense": {
            "bank_floats": d * d,
            "projector_floats": d * d,
            "total_fp32_bytes": 8 * d * d,
            "write_macs": 3 * d * d,
        },
        "inc_proj_q_full": {
            "bank_floats": d * d,
            "projector_floats": d * d,
            "total_fp32_bytes": 8 * d * d,
            "write_macs": 2 * d * d + 4 * d * d,
        },
        "inc_proj_fifo_r16": {
            "bank_floats": d * d,
            "projector_floats": (d // 2) * d,
            "total_fp32_bytes": 4 * (d * d + (d // 2) * d),
            "note": "stores r_max keys (+r_max*d) and recomputes thin QR on r_max-1 kept keys",
        },
        "inc_proj_fifo_r24": {
            "bank_floats": d * d,
            "projector_floats": (3 * d // 4) * d,
            "total_fp32_bytes": 4 * (d * d + (3 * d // 4) * d),
            "note": "stores r_max keys (+r_max*d) and recomputes thin QR on r_max-1 kept keys",
        },
    }
