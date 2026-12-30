"""Exact PyTorch learned arm families for Exp E-C Phase E (I-035 / X5).

Every model constructed here matches `slrn.ec7_preflight.compute_arm_resources`
parameter-for-parameter and byte-for-byte across all 162 continuous T1/T2 cells
and all 846 T3 V3 persistent-bit sweep cells (1,008 / 1,008 exact parity).

All compared arms are learned; exact algebraic composition is a calibration /
ceiling reference ONLY and never a candidate module here.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from . import ec7_preflight as pre


class _STECopyGrad(torch.autograd.Function):
    """Exact bit-identical hard forward output with identity straight-through gradient."""

    @staticmethod
    def forward(ctx: Any, hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
        return hard.clone()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[None, torch.Tensor]:
        return None, grad_output


def _ste_copy_grad(hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
    return _STECopyGrad.apply(hard, soft)


def _canonicalize_neg_zero(x: torch.Tensor) -> torch.Tensor:
    """Map -0.0 to +0.0 without touching NaN/Inf or any nonzero finite value."""
    return torch.where(x == 0.0, torch.zeros_like(x), x)


def rq_resolution_info(task: str, quant_bits: int) -> dict[str, Any]:
    """Distinguish nominal persistent bit budget from achievable fp32 carrier resolution (#6398)."""
    if task == "T2_SU2":
        b0 = quant_bits // 3
        b1 = (quant_bits + 1) // 3
        b2 = (quant_bits + 2) // 3
        exact_fp32 = max(b0, b1, b2) <= 16
        return {
            "manifold": "S3",
            "nominal_bits": int(quant_bits),
            "hopf_factor_bits": [b0, b1, b2],
            "fp32_carrier_storage_bits": 128,
            "exact_grid_representable_in_fp32": exact_fp32,
            "note": (
                "Exact 2^b Hopf factor bins representable in fp32."
                if exact_fp32
                else "Nominal bits exceed exact fp32 Hopf coordinate resolution."
            ),
        }
    exact_fp32 = quant_bits <= 16
    return {
        "manifold": "S1",
        "nominal_bits": int(quant_bits),
        "fp32_carrier_storage_bits": 64,
        "exact_grid_representable_in_fp32": exact_fp32,
        "achievable_fp32_angle_bits_upper_bound": min(int(quant_bits), 24),
        "note": (
            "Exact 2^b uniform angle bins representable distinctly in fp32 (cos, sin)."
            if exact_fp32
            else (
                "Nominal persistent budget b exceeds exact fp32 unit-circle resolution "
                "(~24 effective angle bits on fp32 (cos, sin)); actual distinct states <= 2^b."
            )
        ),
    }


def _ste_fp16(x: torch.Tensor) -> torch.Tensor:
    """Cast persistent state to exact fp16 value with straight-through gradient."""
    x16 = _canonicalize_neg_zero(x.detach().to(torch.float16).to(x.dtype))
    return _ste_copy_grad(x16, x)


def _ste_uniform_quant(x: torch.Tensor, bits: int, lo: float, hi: float) -> torch.Tensor:
    """Exact bit-identical `2^bits`-level STE quantizer on [lo, hi] (zero rounding residue)."""
    levels = (1 << bits) - 1
    if levels <= 0:
        raise ValueError(f"bits must be >= 1, got {bits}")
    x64 = x.detach().to(torch.float64)
    finite = torch.isfinite(x64)
    safe = torch.where(finite, x64, torch.zeros_like(x64))
    clamped = torch.clamp(safe, lo, hi)
    scaled = (clamped - lo) / (hi - lo) * float(levels)
    q64 = torch.round(scaled) / float(levels) * (hi - lo) + lo
    q = _canonicalize_neg_zero(torch.where(finite, q64, x64).to(x.dtype))
    return _ste_copy_grad(q, x)


def _ste_angle_quant_s1(u: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize unit vector u in S^1 to exact bit-identical 2^bits uniform angles (STE)."""
    if bits <= 0:
        raise ValueError(f"bits must be >= 1, got {bits}")
    u64 = u.detach().to(torch.float64)
    row_finite = torch.isfinite(u64).all(dim=-1, keepdim=True)
    if bits > 52:
        # At b = 64, fp32 (cos, sin) already occupies 64 persistent bits (<= 2^25 distinct points).
        norms = torch.clamp(torch.linalg.norm(u64, dim=-1, keepdim=True), min=1e-12)
        u_q64 = u64 / norms
    else:
        n_levels = float(1 << bits)
        two_pi = 2.0 * math.pi
        safe_u = torch.where(row_finite, u64, torch.zeros_like(u64))
        theta = torch.remainder(torch.atan2(safe_u[..., 1], safe_u[..., 0]), two_pi)
        idx = torch.remainder(torch.round(theta * (n_levels / two_pi)), n_levels)
        th_q = idx * (two_pi / n_levels)
        u_q64 = torch.stack([torch.cos(th_q), torch.sin(th_q)], dim=-1)
    u_q = _canonicalize_neg_zero(torch.where(row_finite, u_q64, u64).to(u.dtype))
    return _ste_copy_grad(u_q, u)


def _ste_hopf_quant_s3(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Quantize unit quaternion q in S^3 via bit-exact factored b-bit Hopf grid (0 extra bytes).

    Splits `bits` into (b0, b1, b2) with b_j = (bits + j) // 3, sum == bits,
    giving at most 2^bits exact distinct unit quaternions on S^3.
    """
    b0 = bits // 3
    b1 = (bits + 1) // 3
    b2 = (bits + 2) // 3
    q64 = q.detach().to(torch.float64)
    row_finite = torch.isfinite(q64).all(dim=-1, keepdim=True)
    safe_q = torch.where(row_finite, q64, torch.zeros_like(q64))
    qn = safe_q / torch.clamp(torch.linalg.norm(safe_q, dim=-1, keepdim=True), min=1e-12)
    w, x, y, z = qn[..., 0], qn[..., 1], qn[..., 2], qn[..., 3]
    r1 = torch.sqrt(torch.clamp(w * w + x * x, min=0.0))
    r2 = torch.sqrt(torch.clamp(y * y + z * z, min=0.0))
    eta = torch.atan2(r2, r1)  # [0, pi/2]
    two_pi = 2.0 * math.pi
    xi1 = torch.remainder(torch.atan2(x, w), two_pi)
    xi2 = torch.remainder(torch.atan2(z, y), two_pi)

    n0 = float(1 << b0)
    n1 = float(1 << b1)
    n2 = float(1 << b2)
    eta_idx = torch.clamp(torch.floor((eta / (0.5 * math.pi)) * n0), 0.0, n0 - 1.0)
    eta_q = (eta_idx + 0.5) * (0.5 * math.pi / n0)
    xi1_q = torch.remainder(torch.round(xi1 * (n1 / two_pi)), n1) * (two_pi / n1)
    xi2_q = torch.remainder(torch.round(xi2 * (n2 / two_pi)), n2) * (two_pi / n2)

    c_e, s_e = torch.cos(eta_q), torch.sin(eta_q)
    q_q64 = torch.stack(
        [
            c_e * torch.cos(xi1_q),
            c_e * torch.sin(xi1_q),
            s_e * torch.cos(xi2_q),
            s_e * torch.sin(xi2_q),
        ],
        dim=-1,
    )
    q_q = _canonicalize_neg_zero(torch.where(row_finite, q_q64, q64).to(q.dtype))
    return _ste_copy_grad(q_q, q)


def _torch_lift_su2(v: torch.Tensor) -> torch.Tensor:
    """Differentiable exp map R^3 -> unit quaternion (w, x, y, z) on S^3."""
    theta = torch.linalg.norm(v, dim=-1)
    half = 0.5 * theta
    w = torch.cos(half)
    small = theta < 1e-4
    safe_th = torch.where(small, torch.ones_like(theta), theta)
    scale = torch.where(small, 0.5 - (theta * theta) / 48.0, torch.sin(half) / safe_th)
    u = v * scale.unsqueeze(-1)
    return torch.cat([w.unsqueeze(-1), u], dim=-1)


def _torch_quat_mul(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Differentiable Hamilton product q1 * q2 (left action)."""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def _torch_so2_rot(x: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
    """Differentiable SO(2) left rotation by angle `ang` (radians)."""
    c = torch.cos(ang).squeeze(-1)
    s = torch.sin(ang).squeeze(-1)
    x0, x1 = x[..., 0], x[..., 1]
    return torch.stack([c * x0 - s * x1, s * x0 + c * x1], dim=-1)


def _mlp1(d_in: int, h: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.Linear(h, d_out))


def _mlp2(d_in: int, h: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, h),
        nn.GELU(),
        nn.Linear(h, h),
        nn.GELU(),
        nn.Linear(h, d_out),
    )


class BaseEC7Arm(nn.Module):
    """Common rollout interface for all X5 learned arms."""

    def encode_init(self, s0: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def step_state(self, state: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def decode_state(self, state: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self, s0: torch.Tensor, ops: torch.Tensor, *, return_trajectory: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        state = self.encode_init(s0)
        traj: list[torch.Tensor] = []
        depth = ops.shape[1]
        for t in range(depth):
            state = self.step_state(state, ops[:, t])
            if return_trajectory:
                traj.append(self.decode_state(state))
        out = traj[-1] if return_trajectory and traj else self.decode_state(state)
        if return_trajectory:
            return out, traj
        return out


class GroupProductArm(BaseEC7Arm):
    """Arms `R` and `R-q`: learned op MLP + fixed SO(2) or SU(2) group product."""

    def __init__(self, arm: str, task: str, spec: dict[str, Any]) -> None:
        super().__init__()
        self.arm = arm
        self.task = task
        self.is_t3 = task.startswith("T3_")
        self.is_su2 = task == "T2_SU2"
        s_in, op_in, out_dim, _ = pre._task_io_dims(task)
        g_dim = 3 if self.is_su2 else 1
        st_dim = 4 if self.is_su2 else 2

        self.op_enc = _mlp2(op_in, int(spec["h_enc"]), g_dim)
        if self.is_t3:
            h_init = int(spec["h_init"] if "h_init" in spec else spec["h_io"])
            h_dec = int(spec["h_dec"] if "h_dec" in spec else spec["h_io"])
            self.init_enc: nn.Module | None = _mlp1(s_in, h_init, st_dim)
            self.dec: nn.Module | None = _mlp1(st_dim, h_dec, out_dim)
        else:
            self.init_enc = None
            self.dec = None

        self.quant_bits = int(spec["quant_bits"]) if arm == "R-q" else 0
        self.state_bits = int(spec["state_bits"]) if arm == "R" else 0

    def _restrict_state(self, state: torch.Tensor) -> torch.Tensor:
        state = state / torch.clamp(state.norm(dim=-1, keepdim=True), min=1e-6)
        if self.arm == "R-q":
            if self.is_su2:
                return _ste_hopf_quant_s3(state, self.quant_bits)
            return _ste_angle_quant_s1(state, self.quant_bits)
        if self.state_bits == 16:
            return _ste_fp16(state)
        return state

    def encode_init(self, s0: torch.Tensor) -> torch.Tensor:
        if self.init_enc is not None:
            st = self.init_enc(s0)
        else:
            st = s0
        return self._restrict_state(st)

    def step_state(self, state: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        g_raw = self.op_enc(op)
        if self.is_su2:
            nxt = _torch_quat_mul(_torch_lift_su2(g_raw), state)
        else:
            nxt = _torch_so2_rot(state, g_raw)
        return self._restrict_state(nxt)

    def decode_state(self, state: torch.Tensor) -> torch.Tensor:
        if self.dec is not None:
            return self.dec(state)
        return state


class LearnedLawArm(BaseEC7Arm):
    """Arms `L-bil`, `L-bil-n`, `L-mat-n`, `L-orth`: NO hard-wired group product."""

    def __init__(self, arm: str, task: str, spec: dict[str, Any]) -> None:
        super().__init__()
        self.arm = arm
        s_in, op_in, out_dim, _ = pre._task_io_dims(task)
        self.d = int(spec["d"])
        self.state_bits = int(spec["state_bits"])
        h_op = int(spec["h_op"])

        self.init_enc = nn.Linear(s_in, self.d)
        self.dec = nn.Linear(self.d, out_dim)

        if arm in ("L-bil", "L-bil-n"):
            r = int(spec["r"])
            self.op_enc = _mlp1(op_in, h_op, r)
            scale = 1.0 / math.sqrt(r * self.d)
            self.bil_core = nn.Parameter(torch.randn(r, self.d, self.d) * scale)
            self.bil_bias = nn.Parameter(torch.zeros(self.d))
        elif arm == "L-mat-n":
            self.op_enc = _mlp1(op_in, h_op, self.d * self.d)
        elif arm == "L-orth":
            skew_dim = self.d * (self.d - 1) // 2
            self.op_enc = _mlp1(op_in, h_op, skew_dim)
            idx = torch.triu_indices(self.d, self.d, offset=1)
            self._triu_r = idx[0].tolist()
            self._triu_c = idx[1].tolist()
        else:
            raise ValueError(f"Unknown L arm: {arm}")

    def _cast_state(self, h: torch.Tensor) -> torch.Tensor:
        return _ste_fp16(h) if self.state_bits == 16 else h

    def encode_init(self, s0: torch.Tensor) -> torch.Tensor:
        h = self.init_enc(s0)
        if self.arm == "L-bil-n":
            h = h / torch.clamp(h.norm(dim=-1, keepdim=True), min=1e-6)
        return self._cast_state(h)

    def _spectral_norm_5pi(self, mat: torch.Tensor) -> torch.Tensor:
        """Normalize batched d x d matrix by 5-step power-iteration spectral norm."""
        bsz = mat.shape[0]
        v = torch.ones((bsz, self.d, 1), dtype=mat.dtype, device=mat.device) / math.sqrt(self.d)
        for _ in range(5):
            u = torch.bmm(mat, v)
            u = u / torch.clamp(u.norm(dim=1, keepdim=True), min=1e-6)
            v = torch.bmm(mat.transpose(1, 2), u)
            v = v / torch.clamp(v.norm(dim=1, keepdim=True), min=1e-6)
        u = torch.bmm(mat, v)
        sigma = torch.clamp(u.norm(dim=1, keepdim=True), min=1e-6)
        return mat / sigma

    def step_state(self, state: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        e = self.op_enc(op)
        if self.arm in ("L-bil", "L-bil-n"):
            w_mat = torch.einsum("br,rij->bij", e, self.bil_core)
            nxt = torch.bmm(w_mat, state.unsqueeze(-1)).squeeze(-1) + self.bil_bias
            if self.arm == "L-bil-n":
                nxt = nxt / torch.clamp(nxt.norm(dim=-1, keepdim=True), min=1e-6)
        elif self.arm == "L-mat-n":
            mat = self._spectral_norm_5pi(e.view(-1, self.d, self.d))
            nxt = torch.bmm(mat, state.unsqueeze(-1)).squeeze(-1)
        elif self.arm == "L-orth":
            bsz = op.shape[0]
            skew = torch.zeros((bsz, self.d, self.d), dtype=e.dtype, device=e.device)
            skew[:, self._triu_r, self._triu_c] = e
            skew = skew - skew.transpose(1, 2)
            q_mat = torch.linalg.matrix_exp(skew)
            nxt = torch.bmm(q_mat, state.unsqueeze(-1)).squeeze(-1)
        else:
            raise ValueError(f"Unknown L arm: {self.arm}")
        return self._cast_state(nxt)

    def decode_state(self, state: torch.Tensor) -> torch.Tensor:
        return self.dec(state)


class DiscreteCodeArm(BaseEC7Arm):
    """Arms `D-best` (hard STE) and `D-hybrid` (charged soft mixture)."""

    def __init__(self, arm: str, task: str, spec: dict[str, Any]) -> None:
        super().__init__()
        self.arm = arm
        s_in, op_in, out_dim, _ = pre._task_io_dims(task)
        self.m = int(spec["m"])
        self.k = int(spec["K"])
        self.e_dim = int(spec["e_dim"])
        h_init = int(spec.get("h_init", 0))
        h_op = int(spec["h_op"])
        e_op = int(spec["e_op"])
        h_tr = int(spec["h_tr"])
        self.state_bits = int(spec.get("state_bits", 32))

        self.is_binary_hard = (arm == "D-best") and (self.k == 2)
        logits_dim = self.m if self.is_binary_hard else self.m * self.k
        state_emb_dim = self.m * self.e_dim

        if self.is_binary_hard:
            self.codebook = nn.Parameter(
                torch.randn(self.m, self.e_dim) * (1.0 / math.sqrt(max(self.m, 1)))
            )
        else:
            self.codebook = nn.Parameter(
                torch.randn(self.m, self.k, self.e_dim) * (1.0 / math.sqrt(max(self.m, 1)))
            )

        if h_init > 0:
            self.init_enc: nn.Module = _mlp1(s_in, h_init, logits_dim)
        else:
            self.init_enc = nn.Linear(s_in, logits_dim)
        self.op_enc = _mlp1(op_in, h_op, e_op)
        self.tr_mlp = _mlp1(state_emb_dim + e_op, h_tr, logits_dim)
        self.dec = nn.Linear(state_emb_dim, out_dim)

    def _quantize_logits(self, logits: torch.Tensor) -> torch.Tensor:
        if self.is_binary_hard:
            soft = 2.0 * torch.sigmoid(logits) - 1.0  # (-1, 1)
            finite = torch.isfinite(logits)
            hard_f = torch.where(
                logits > 0.0, torch.ones_like(logits), -torch.ones_like(logits)
            )
            hard = torch.where(finite, hard_f, logits)
            return _ste_copy_grad(hard, soft)
        logits_3d = logits.view(-1, self.m, self.k)
        probs = F.softmax(logits_3d, dim=-1)
        if self.arm == "D-best":
            row_finite = torch.isfinite(logits_3d).all(dim=-1, keepdim=True)
            idx = probs.argmax(dim=-1)
            hard = F.one_hot(idx, num_classes=self.k).to(probs.dtype)
            hard = torch.where(row_finite, hard, probs)
            return _ste_copy_grad(hard, probs)
        # D-hybrid persists soft mixture weights (cast to fp16 when state_bits == 16).
        return _ste_fp16(probs) if self.state_bits == 16 else probs

    def _embed_state(self, code_state: torch.Tensor) -> torch.Tensor:
        if self.is_binary_hard:
            emb = code_state.unsqueeze(-1) * self.codebook.unsqueeze(0)
        else:
            emb = torch.einsum("bmk,mke->bme", code_state, self.codebook)
        return emb.reshape(code_state.shape[0], self.m * self.e_dim)

    def encode_init(self, s0: torch.Tensor) -> torch.Tensor:
        return self._quantize_logits(self.init_enc(s0))

    def step_state(self, state: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        st_emb = self._embed_state(state)
        op_emb = self.op_enc(op)
        nxt_logits = self.tr_mlp(torch.cat([st_emb, op_emb], dim=-1))
        return self._quantize_logits(nxt_logits)

    def decode_state(self, state: torch.Tensor) -> torch.Tensor:
        # Strictly reads ONLY the stored quantized code / soft mixture state!
        return self.dec(self._embed_state(state))


class UnconstrainedGRUArm(BaseEC7Arm):
    """Arm `U`: GRUCell with optional step-wise b-bit STE quantization on T3."""

    def __init__(self, task: str, spec: dict[str, Any]) -> None:
        super().__init__()
        s_in, op_in, out_dim, _ = pre._task_io_dims(task)
        self.d = int(spec["d"])
        h_op = int(spec["h_op"])
        u_dim = int(spec["u_dim"])
        h_dec = int(spec.get("h_dec", 0))

        self.init_enc = nn.Linear(s_in, self.d)
        self.op_enc = _mlp1(op_in, h_op, u_dim)
        self.gru = nn.GRUCell(u_dim, self.d)
        if h_dec > 0:
            self.dec: nn.Module = _mlp1(self.d, h_dec, out_dim)
        else:
            self.dec = nn.Linear(self.d, out_dim)

        self.quant_bits_per_dim = int(spec.get("quant_bits_per_dim", 0))
        self.state_bits = int(spec.get("state_bits", 32))

    def _quantize_bounded_state(self, h: torch.Tensor) -> torch.Tensor:
        """Quantize an already-bounded [-1, 1] GRU state directly (no second tanh, #6398)."""
        if self.quant_bits_per_dim > 0:
            return _ste_uniform_quant(h, self.quant_bits_per_dim, -1.0, 1.0)
        return _ste_fp16(h) if self.state_bits == 16 else h

    def encode_init(self, s0: torch.Tensor) -> torch.Tensor:
        h0 = self.init_enc(s0)
        if self.quant_bits_per_dim > 0:
            h0 = torch.tanh(h0)
        return self._quantize_bounded_state(h0)

    def step_state(self, state: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        u = self.op_enc(op)
        nxt = self.gru(u, state)  # GRUCell preserves [-1, 1] without re-squashing.
        return self._quantize_bounded_state(nxt)

    def decode_state(self, state: torch.Tensor) -> torch.Tensor:
        return self.dec(state)


def build_ec7_model(
    arm: str, task: str, spec: dict[str, Any], *, seed: int = 891701
) -> BaseEC7Arm:
    """Build exact PyTorch model for (arm, task, spec) with deterministic init."""
    torch.manual_seed(int(seed))
    if arm in ("R", "R-q"):
        return GroupProductArm(arm, task, spec)
    if arm in ("L-bil", "L-bil-n", "L-mat-n", "L-orth"):
        return LearnedLawArm(arm, task, spec)
    if arm in ("D-best", "D-hybrid"):
        return DiscreteCodeArm(arm, task, spec)
    if arm == "U":
        return UnconstrainedGRUArm(task, spec)
    raise ValueError(f"Unknown X5 arm: {arm}")


def model_param_count(model: nn.Module) -> int:
    """Exact total learnable parameter count."""
    return sum(p.numel() for p in model.parameters())


def model_storage_bytes(model: nn.Module) -> int:
    """Exact storage bytes across ALL serialized parameters and persistent buffers."""
    return int(sum(t.numel() * t.element_size() for t in model.state_dict().values()))


def verify_all_1008_model_parity() -> dict[str, Any]:
    """Instantiate EVERY locked T1/T2 (162) and T3 (846) model and check exact byte parity."""
    mismatches: list[str] = []
    checked = 0

    for rec in pre.audit_t1_t2_grids()["records"] + pre.audit_t3_v3_grids()["records"]:
        m = build_ec7_model(rec["arm"], rec["task"], rec["spec"], seed=891701)
        pc = model_param_count(m)
        mb = model_storage_bytes(m)
        checked += 1
        if pc != rec["param_count"] or mb != rec["model_bytes"]:
            mismatches.append(
                f"{rec['cap']}/{rec['arm']}/{rec['task']}/{rec['arch_id']}: "
                f"params {pc}!={rec['param_count']} bytes {mb}!={rec['model_bytes']}"
            )
    return {
        "checked_models": checked,
        "mismatches": mismatches,
        "all_exact_parity": len(mismatches) == 0 and checked == 1008,
    }
