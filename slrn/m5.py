"""M5: Clean-room matched comparison of SO(4), Sp(4), nonlinear Leapfrog, and restricted GL(4).

All four arms share:
  - 48 B recurrent state (3 lanes of (q, p) in R^2 x R^2 = R^12),
  - 6 transition parameters per lane per op (108 for 6-op lanes; 54 for 3-op counter),
  - exact 96.0 counted contraction FLOPs/token under torch FlopCounterMode,
  - matched RMS 0.1 basis displacement at initialization.

Pure PyTorch, deterministic, zero external kernels or network imports.
"""

import math

import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode

from . import c3, lanes

M5_ARMS = ("SO4x3", "Sp4x3", "Leapfrog", "Diss4x3")


def symplectic_j(dtype=torch.float64, device="cpu"):
    """Canonical 4x4 symplectic form J = [[0, I_2], [-I_2, 0]] on (q1, q2, p1, p2)."""
    return torch.tensor(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )


def _u2_generators(dtype=torch.float64, device="cpu"):
    """Four Lie-algebra generators of u(2) = so(4) intersect sp(4), stored as [4, 4, 4].

    Each G_k = J S_k is both skew-symmetric (G_k^T = -G_k) and Hamiltonian (J G_k symmetric):
      0: (q1, p1) rotation  [S_0 = diag(1, 0, 1, 0)]
      1: (q2, p2) rotation  [S_1 = diag(0, 1, 0, 1)]
      2: coupled symmetric  [S_2 = block_diag(sigma_x, sigma_x)]
      3: (q1, q2)+(p1, p2)  [S_3 = [[0, B], [B^T, 0]], B = [[0, 1], [-1, 0]]]
    Note: S_0, S_1, S_2 span all block-diagonal S = diag(A, A) for symmetric 2x2 A.
    """
    j = symplectic_j(dtype=dtype, device=device)
    s0 = torch.diag(torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=dtype, device=device))
    s1 = torch.diag(torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=dtype, device=device))
    s2 = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    s3 = torch.tensor(
        [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )
    return torch.stack([j @ s for s in (s0, s1, s2, s3)], dim=0)


def sp4_basis(dtype=torch.float64, device="cpu"):
    """Six sp(4) generators: 4 compact u(2) + 2 non-compact hyperbolic squeezes.

    Generators 4 and 5 are J diag(1, 0, -1, 0) and J diag(0, 1, 0, -1).
    Combining generator 0 +/- 4 (or 1 +/- 5) produces exact nilpotent/unipotent Z-shears.
    """
    u2 = _u2_generators(dtype=dtype, device=device)
    j = symplectic_j(dtype=dtype, device=device)
    s4 = torch.diag(torch.tensor([1.0, 0.0, -1.0, 0.0], dtype=dtype, device=device))
    s5 = torch.diag(torch.tensor([0.0, 1.0, 0.0, -1.0], dtype=dtype, device=device))
    return torch.cat([u2, torch.stack([j @ s4, j @ s5], dim=0)], dim=0)


def diss4_basis(dtype=torch.float64, device="cpu"):
    """Six restricted gl(4) generators: 4 compact u(2) + 2 diagonal scaling generators.

    Generator 4 = diag(1, 1, 1, 1) allows |det| != 1 (uniform contraction/expansion).
    Generator 5 = diag(1, -1, 1, -1) breaks norm preservation and, combined with
    generator 3 (planar skew in (q1, q2) and (p1, p2)), yields a real nilpotent shear.
    """
    u2 = _u2_generators(dtype=dtype, device=device)
    g4 = torch.diag(torch.tensor([1.0, 1.0, 1.0, 1.0], dtype=dtype, device=device))
    g5 = torch.diag(torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=dtype, device=device))
    return torch.cat([u2, torch.stack([g4, g5], dim=0)], dim=0)


def matrix_generator(raw, arm):
    """Map raw [..., 6] parameters to 4x4 Lie-algebra matrices [..., 4, 4]."""
    if arm == "SO4x3":
        a = torch.zeros((*raw.shape[:-1], 4, 4), dtype=raw.dtype, device=raw.device)
        idx = torch.triu_indices(4, 4, offset=1, device=raw.device)
        a[..., idx[0], idx[1]] = raw
        return a - a.mT
    if arm == "Sp4x3":
        basis = sp4_basis(dtype=raw.dtype, device=raw.device)
        return torch.einsum("...k,kij->...ij", raw, basis)
    if arm == "Diss4x3":
        basis = diss4_basis(dtype=raw.dtype, device=raw.device)
        return torch.einsum("...k,kij->...ij", raw, basis)
    raise ValueError(f"not a matrix-exp arm: {arm}")


def matrix_table(raw, arm, *, inverse=False):
    """Return 4x4 transition matrices [n_ops, 3, 4, 4] (or exact inverses via exp(-G))."""
    if arm == "SO4x3" and not inverse:
        return c3.table(raw, "SO4x3")
    g = matrix_generator(raw, arm)
    return torch.matrix_exp(-g if inverse else g)


def leapfrog_params(raw):
    """Unpack raw [..., 3, 6] into symmetric 2x2 Aq, kinetic (k1, k2), and nonlinear alpha."""
    a00, a11, a01, k1, k2, alpha = raw.unbind(-1)
    row0 = torch.stack((a00, a01), dim=-1)
    row1 = torch.stack((a01, a11), dim=-1)
    aq = torch.stack((row0, row1), dim=-2)
    return aq, k1.unsqueeze(-1), k2.unsqueeze(-1), alpha.unsqueeze(-1)


def leapfrog_step(h, raw_op, v_vec, *, sign=1.0):
    """Exact 2-substep merged symplectic leapfrog on h [B, 3, 4] = (q1, q2, p1, p2).

    Hamiltonian per 4D lane:
      H(q, p) = 0.5 * p^T (k1 I + k2 v v^T) p + 0.5 * q^T Aq q + alpha * log cosh(q1 + q2)
    with fixed unit kinetic direction v = [1, 1] / sqrt(2).

    Contraction count (FlopCounterMode):
      3 kicks x (Aq @ q: 2x2 matvec = 8 FLOPs/lane x 3 lanes = 24 FLOPs) = 72 FLOPs
      2 drifts x (v^T @ p: 1x2 matvec = 4 FLOPs/lane x 3 lanes = 12 FLOPs) = 24 FLOPs
      Total = exact 96.0 counted FLOPs/token (plus disclosed pointwise tanh/mul/add).
    """
    aq, k1, k2, alpha = leapfrog_params(raw_op)
    q, p = h[..., :2], h[..., 2:]
    v_row = v_vec.view(1, 1, 1, 2)

    def kick(qv, pv, dt):
        lin = (aq @ qv.unsqueeze(-1)).squeeze(-1)
        nl = alpha * torch.tanh(qv.sum(dim=-1, keepdim=True))
        return pv - dt * (lin + nl)

    def drift(qv, pv, dt):
        proj = (v_row @ pv.unsqueeze(-1)).squeeze(-1)
        kp = k1 * pv + (k2 * proj) * v_vec
        return qv + dt * kp

    p = kick(q, p, 0.25 * sign)
    q = drift(q, p, 0.5 * sign)
    p = kick(q, p, 0.5 * sign)
    q = drift(q, p, 0.5 * sign)
    p = kick(q, p, 0.25 * sign)
    return torch.cat((q, p), dim=-1)


def _basis_displacement_rms(arm, raw, scale):
    """RMS displacement across the 12 standard basis vectors in R^12 (matching SO4x3 init)."""
    scaled = raw * scale
    if arm == "Leapfrog":
        v = torch.tensor([1.0, 1.0], dtype=torch.float64) / math.sqrt(2.0)
        n_ops = scaled.shape[0]
        eye4 = torch.eye(4, dtype=torch.float64)  # [4, 4]
        # Evaluate each op on all 4 basis vectors per lane simultaneously.
        h = eye4[:, None, :].expand(4, 3, 4).contiguous()
        sq = []
        for i in range(n_ops):
            op = scaled[i : i + 1].expand(4, -1, -1)
            out = leapfrog_step(h, op, v, sign=1.0)
            sq.append((out - h).square().sum(-1))
        return float(torch.stack(sq).mean().sqrt())
    mats = matrix_table(scaled, arm)
    diff = mats - torch.eye(4, dtype=torch.float64)
    return float(diff.square().sum(-2).mean().sqrt())


def init_raw(arm, n_ops, seed, target_rms=0.1):
    """Initialize [n_ops, 3, 6] transition parameters with matched RMS basis displacement."""
    if arm == "SO4x3":
        gen = torch.Generator().manual_seed(seed)
        raw = torch.randn(n_ops, 3, 6, generator=gen) * (0.1 / math.sqrt(3.0))
        return raw, 0.1 / math.sqrt(3.0)
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(n_ops, 3, 6, dtype=torch.float64, generator=gen)
    lo, hi = 0.0, 1.0
    while _basis_displacement_rms(arm, noise, hi) < target_rms:
        hi *= 2.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _basis_displacement_rms(arm, noise, mid) < target_rms:
            lo = mid
        else:
            hi = mid
    return (noise * hi).float(), hi


class CoreDynamics(nn.Module):
    """Shared 48-byte, 3x4, 96-FLOP/tok dynamics core for all four M5 arms."""

    def __init__(self, arm, n_ops, seed):
        super().__init__()
        if arm not in M5_ARMS:
            raise ValueError(f"unknown M5 arm: {arm}")
        self.arm = arm
        self.n_ops = n_ops
        raw, scale = init_raw(arm, n_ops, seed)
        self.scale = scale
        self.raw = nn.Parameter(raw)
        self.register_buffer(
            "v_vec",
            torch.tensor([1.0, 1.0], dtype=torch.float32) / math.sqrt(2.0),
            persistent=False,
        )

    def transitions(self, *, inverse=False):
        if self.arm == "Leapfrog":
            return self.raw
        return matrix_table(self.raw, self.arm, inverse=inverse)

    def rollout(self, h0, x, *, reverse=False):
        """Apply token sequence x [B, L] to h0 [B, 3, 4], optionally in exact reverse."""
        h = h0
        if self.arm == "Leapfrog":
            seq = x.flip(1) if reverse else x
            sign = -1.0 if reverse else 1.0
            table = self.raw
            for idx in seq.unbind(1):
                h = leapfrog_step(h, table[idx], self.v_vec, sign=sign)
            return h
        ops = self.transitions(inverse=reverse)
        seq = x.flip(1) if reverse else x
        h_col = h.unsqueeze(-1)
        for idx in seq.unbind(1):
            h_col = ops[idx] @ h_col
        return h_col.squeeze(-1)


class LaneModel(nn.Module):
    """Drop-in PR #124 lane model sharing exact start state and linear head with SO4x3."""

    def __init__(self, arm, plan):
        super().__init__()
        original = lanes.build("SO4x3", plan)
        self.arm = arm
        self.head = original.head
        self.register_buffer("start", original.start.squeeze(-1).clone(), persistent=False)
        self.core = CoreDynamics(arm, 6, plan["seed"] + 1)
        if arm == "SO4x3":
            with torch.no_grad():
                self.core.raw.copy_(original.raw)

    @property
    def scale(self):
        return self.core.scale

    def endpoint(self, x):
        h0 = self.start.unsqueeze(0).expand(len(x), -1, -1)
        return self.core.rollout(h0, x, reverse=False).flatten(1)

    def forward(self, x):
        return self.head(self.endpoint(x))


class CounterModel(nn.Module):
    """3-op (inc/dec/noop) unbounded integer counter with unnormalized affine scalar readout."""

    def __init__(self, arm, seed):
        super().__init__()
        self.arm = arm
        self.core = CoreDynamics(arm, 3, seed)
        # Fixed unit-norm phase-space start state: q=[0, 0], p=[1, 0] per lane (normalized).
        # Having nonzero p ensures both unipotent shears (q += p) and rotations move immediately.
        h0 = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float32).repeat(3, 1) / math.sqrt(3.0)
        self.register_buffer("start", h0, persistent=False)
        gen = torch.Generator().manual_seed(seed + 17)
        self.head = nn.Linear(12, 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.randn(1, 12, generator=gen) * (1.0 / math.sqrt(12.0)))
            self.head.bias.zero_()

    @property
    def scale(self):
        return self.core.scale

    def endpoint(self, x):
        h0 = self.start.unsqueeze(0).expand(len(x), -1, -1)
        return self.core.rollout(h0, x, reverse=False).flatten(1)

    def forward(self, x):
        return self.head(self.endpoint(x)).squeeze(-1)


@torch.no_grad()
def operator_geometry(core):
    """Exact FP64 operator-level diagnostics for a trained CoreDynamics module."""
    raw64 = core.raw.detach().cpu().double()
    arm = core.arm
    j4 = symplectic_j(dtype=torch.float64)
    v64 = torch.tensor([1.0, 1.0], dtype=torch.float64) / math.sqrt(2.0)

    if arm == "Leapfrog":
        # Check exact Jacobian symplecticity at a deterministic probe state per op/lane.
        gen = torch.Generator().manual_seed(12345)
        z_probe = torch.randn(4, dtype=torch.float64, generator=gen)
        symp_errs = []
        log_dets = []
        sv_maxs = []
        for i in range(raw64.shape[0]):
            for l in range(3):
                r_il = raw64[i : i + 1, l : l + 1]

                def fn(z, r_il=r_il):
                    return leapfrog_step(
                        z.view(1, 1, 4), r_il, v64, sign=1.0
                    ).view(4)

                jac = torch.autograd.functional.jacobian(fn, z_probe)
                symp_errs.append(float((jac.T @ j4 @ jac - j4).abs().max()))
                det = float(torch.linalg.det(jac))
                log_dets.append(abs(math.log(max(abs(det), 1e-30))))
                sv_maxs.append(float(torch.linalg.svdvals(jac)[0]))
        alpha = raw64[..., 5]
        return {
            "max_op_spectral_norm_at_probe": max(sv_maxs),
            "max_op_abs_log_det_at_probe": max(log_dets),
            "max_symplectic_defect_at_probe": max(symp_errs),
            "nonlinear_alpha_rms": float(alpha.square().mean().sqrt()),
            "nonlinear_alpha_max": float(alpha.abs().max()),
        }

    mats = matrix_table(raw64, arm)
    sv = torch.linalg.svdvals(mats)
    dets = torch.linalg.det(mats)
    log_dets = dets.abs().clamp_min(1e-30).log().abs()
    symp = (mats.mT @ j4 @ mats - j4).abs().max()
    ortho = (mats.mT @ mats - torch.eye(4, dtype=torch.float64)).abs().max()
    out = {
        "max_op_spectral_norm": float(sv[..., 0].max()),
        "min_op_singular_value": float(sv[..., -1].min()),
        "max_op_abs_log_det": float(log_dets.max()),
        "max_symplectic_defect": float(symp),
        "max_orthogonality_defect": float(ortho),
    }
    if arm in ("Sp4x3", "Diss4x3"):
        out["u2_weight_rms"] = float(raw64[..., :4].square().mean().sqrt())
        extra_key = "squeeze_weight_rms" if arm == "Sp4x3" else "dissipative_weight_rms"
        out[extra_key] = float(raw64[..., 4:].square().mean().sqrt())
        out[extra_key.replace("_rms", "_max")] = float(raw64[..., 4:].abs().max())
    return out


def _safe_float(val):
    v = float(val)
    return v if math.isfinite(v) else None


@torch.no_grad()
def rollout_diagnostics(core, start, x_np, *, max_n=64):
    """Long-horizon norm trajectory and exact FP32 + FP64 time-reversibility on up to max_n words."""
    x_sub = torch.as_tensor(x_np[:max_n], dtype=torch.long)
    b = len(x_sub)
    h0_32 = start.detach().cpu().float().unsqueeze(0).expand(b, -1, -1).contiguous()
    h0_norm = float(h0_32[0].flatten().norm())

    # FP32 forward + reverse
    core32 = CoreDynamics(core.arm, core.n_ops, seed=1)
    core32.raw.data.copy_(core.raw.detach().cpu().float())
    h_fwd_32 = core32.rollout(h0_32, x_sub, reverse=False)
    norms_32 = h_fwd_32.flatten(1).norm(dim=-1) / max(h0_norm, 1e-12)
    fin_fwd_32 = torch.isfinite(norms_32)
    h_rev_32 = core32.rollout(h_fwd_32, x_sub, reverse=True)
    rev_err_32 = (h_rev_32 - h0_32).flatten(1).norm(dim=-1)
    fin_rev_32 = torch.isfinite(rev_err_32)

    # FP64 forward + reverse
    core64 = CoreDynamics(core.arm, core.n_ops, seed=1).double()
    core64.raw.data.copy_(core.raw.detach().cpu().double())
    h0_64 = h0_32.double()
    h_fwd_64 = core64.rollout(h0_64, x_sub, reverse=False)
    norms_64 = h_fwd_64.flatten(1).norm(dim=-1) / max(h0_norm, 1e-12)
    fin_fwd_64 = torch.isfinite(norms_64)
    h_rev_64 = core64.rollout(h_fwd_64, x_sub, reverse=True)
    rev_err_64 = (h_rev_64 - h0_64).flatten(1).norm(dim=-1)
    fin_rev_64 = torch.isfinite(rev_err_64)

    def summarize_vec(vec, fin):
        if not fin.any():
            return {"min": None, "median": None, "p95": None, "max": None, "nonfinite": int((~fin).sum())}
        v = vec[fin].double()
        return {
            "min": _safe_float(v.min()),
            "median": _safe_float(v.median()),
            "p95": _safe_float(torch.quantile(v, 0.95)),
            "max": _safe_float(v.max()),
            "nonfinite": int((~fin).sum()),
        }

    return {
        "n": b,
        "norm_ratio_fp32": summarize_vec(norms_32, fin_fwd_32),
        "norm_ratio_fp64": summarize_vec(norms_64, fin_fwd_64),
        "rev_err_fp32": summarize_vec(rev_err_32, fin_rev_32),
        "rev_err_fp64": summarize_vec(rev_err_64, fin_rev_64),
    }


def census(n_ops=6):
    """Profile exact per-token forward contractions across all 4 arms with FlopCounterMode."""
    b = 8
    h = torch.zeros(b, 3, 4)
    rows = {}
    for arm in M5_ARMS:
        core = CoreDynamics(arm, n_ops, seed=7)
        if arm == "Leapfrog":
            op = core.raw[:1].expand(b, -1, -1)
            with FlopCounterMode(display=False) as counter:
                leapfrog_step(h, op, core.v_vec, sign=1.0)
            note = "3 kicks (2x2 Aq@q = 72 FLOPs) + 2 drifts (v^T@p = 24 FLOPs, v=[1,1]/sqrt(2)); pointwise 3 tanh + scalar mul/add disclosed separately"
        else:
            op = core.transitions()[:1].expand(b, -1, -1, -1)
            h_col = h.unsqueeze(-1)
            with FlopCounterMode(display=False) as counter:
                _ = op @ h_col
            note = "3 lanes x 4x4 matvec = 48 MACs (96 counted FLOPs); table matrix_exp amortized once per forward"
        rows[arm] = {
            "transition_params": int(core.raw.numel()),
            "state_bytes": 48,
            "counted_forward_flops": float(counter.get_total_flops() / b),
            "note": note,
        }
    return rows
