"""Track B M8b: Q-factored protected associative memory in PR #125 selective operations.

Compares standard Delta read-modify-write against Q-factored bi-orthogonal dual
writes (reduced 2-pass MGS QR recompute on a bounded FIFO key buffer K_buf of
r_max slots; no incremental QR downdate throughput claim).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import c3
from .selective import act, update as delta_update, writes as delta_writes

REGIMES = ("R0", "R1", "R2_07", "R2_09")
MEMORY_ARMS = ("delta", "m8_ridge", "m8_dual_match", "m8_dual_oracle")
ALL_ARMS = (*MEMORY_ARMS, "C_delta")

R_MAX = 6
RIDGE_LAMBDA = 0.01
DUAL_FLOOR = 1e-3
MATCH_TAU = 0.999
V_KEYS = 24


def regime_spec(regime: str) -> dict:
    if regime == "R0":
        return {"d_key": 32, "v_keys": V_KEYS, "frozen_rho": None, "label": "R0 parity (d=32, V=24 learned)"}
    if regime == "R1":
        return {"d_key": 8, "v_keys": V_KEYS, "frozen_rho": None, "label": "R1 crowded (d=8, V=24 learned)"}
    if regime == "R2_07":
        return {"d_key": 32, "v_keys": V_KEYS, "frozen_rho": 0.7, "label": "R2 frozen rho=0.7 (d=32, V=24)"}
    if regime == "R2_09":
        return {"d_key": 32, "v_keys": V_KEYS, "frozen_rho": 0.9, "label": "R2 frozen rho=0.9 (d=32, V=24)"}
    raise ValueError(f"unknown regime: {regime}")


def equicorrelated_keys(v_keys: int, d_key: int, rho: float, dtype=torch.float32) -> torch.Tensor:
    """Exact deterministic equicorrelated unit keys: a_i^T a_j = rho for i != j."""
    if d_key < v_keys + 1:
        raise ValueError("d_key must be >= v_keys + 1 for exact equicorrelation")
    a = torch.zeros((v_keys, d_key), dtype=torch.float64)
    a[:, 0] = math.sqrt(rho)
    s = math.sqrt(1.0 - rho)
    for i in range(v_keys):
        a[i, i + 1] = s
    return a.to(dtype)


def mgs_orthonormalize(keys: torch.Tensor, mask: torch.Tensor, tol: float = 1e-6) -> torch.Tensor:
    """Out-of-place 2-pass Modified Gram-Schmidt on batched key slots (B, r, d).

    Returns Q of shape (B, r, d) whose active non-degenerate rows are orthonormal
    and inactive/rank-deficient rows are zero. Fully differentiable.
    """
    b, r, d = keys.shape
    qs = []
    for j in range(r):
        v = keys[:, j] * mask[:, j : j + 1].to(keys.dtype)
        for _ in range(2):
            for q in qs:
                proj = (v * q).sum(dim=-1, keepdim=True)
                v = v - proj * q
        norm = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        valid = (mask[:, j : j + 1]) & (norm > tol)
        q = torch.where(valid, v / norm.clamp(min=tol), torch.zeros_like(v))
        qs.append(q)
    return torch.stack(qs, dim=1) if qs else torch.zeros((b, 0, d), dtype=keys.dtype, device=keys.device)


def dual_vector(
    k: torch.Tensor,
    k_other: torch.Tensor,
    mask_other: torch.Tensor,
    mode: str,
    lam: float = RIDGE_LAMBDA,
    eps: float = DUAL_FLOOR,
) -> torch.Tensor:
    """Compute bi-orthogonal or ridge dual u_t orthogonal to span(k_other)."""
    q = mgs_orthonormalize(k_other, mask_other)
    v = k
    if q.shape[1] > 0:
        for _ in range(2):
            coeff = torch.bmm(q, v.unsqueeze(-1)).squeeze(-1)  # (B, r)
            v = v - torch.bmm(coeff.unsqueeze(1), q).squeeze(1)
    n2 = (v * v).sum(dim=-1, keepdim=True)
    if mode == "ridge":
        return v / (n2 + lam)
    if mode == "dual":
        return v / n2.clamp(min=eps)
    raise ValueError(f"unknown dual mode: {mode}")


def precompute_dual_bank(
    k_buf: torch.Tensor,
    active: torch.Tensor,
    mode: str,
    lam: float = RIDGE_LAMBDA,
    eps: float = DUAL_FLOOR,
) -> torch.Tensor:
    """Recompute dual vectors U_buf[:, s] against K_buf_{-s} for all active slots."""
    b, r, d = k_buf.shape
    if r == 0:
        return torch.zeros_like(k_buf)
    duals = []
    for s in range(r):
        other_idx = [j for j in range(r) if j != s]
        k_other = k_buf[:, other_idx]
        m_other = active[:, other_idx]
        u_s = dual_vector(k_buf[:, s], k_other, m_other, mode=mode, lam=lam, eps=eps)
        u_s = torch.where(active[:, s : s + 1], u_s, torch.zeros_like(u_s))
        duals.append(u_s)
    return torch.stack(duals, dim=1)


def streaming_protected_writes(
    key_vecs: torch.Tensor,
    val_vecs: torch.Tensor,
    mode: str,
    r_max: int = R_MAX,
    lam: float = RIDGE_LAMBDA,
    eps: float = DUAL_FLOOR,
    tau: float = MATCH_TAU,
    oracle_slots: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sequentially write (B, n, d_key) keys and (B, n, d_val) values into M.

    Maintains a bounded FIFO buffer K_buf of size r_max. If an incoming key
    matches an active slot (cosine >= tau for match/ridge, or matching oracle_slot),
    it overwrites that slot in place using K_buf_{-s}; otherwise it appends (evicting
    slot 0 FIFO when full) and recomputes reduced 2-pass MGS QR on retained keys.
    Returns (M, K_buf, active_mask, slot_order_ids).
    """
    b, n, d_key = key_vecs.shape
    d_val = val_vecs.shape[-1]
    device, dtype = key_vecs.device, key_vecs.dtype

    m = torch.zeros((b, d_key, d_val), dtype=dtype, device=device)
    k_buf = torch.zeros((b, r_max, d_key), dtype=dtype, device=device)
    active = torch.zeros((b, r_max), dtype=torch.bool, device=device)
    slot_ids = torch.full((b, r_max), -1, dtype=torch.long, device=device)
    eye_r = torch.eye(r_max, dtype=dtype, device=device)

    for i in range(n):
        k_i = key_vecs[:, i]  # (B, d_key)
        v_i = val_vecs[:, i]  # (B, d_val)

        if oracle_slots is not None:
            o_id = oracle_slots[:, i : i + 1]  # (B, 1)
            hit_mat = active & (slot_ids == o_id)
            is_hit = hit_mat.any(dim=1)
            hit_slot = hit_mat.long().argmax(dim=1)
        else:
            sims = (k_buf * k_i.unsqueeze(1)).sum(dim=-1)
            sims = sims.masked_fill(~active, -2.0)
            best_sim, hit_slot = sims.max(dim=1)
            is_hit = best_sim >= tau

        count = active.long().sum(dim=1)
        is_full = count >= r_max

        # Build the "other retained keys" mask for each row:
        # - if hit: exclude hit_slot from current K_buf
        # - if novel & not full: all current active slots
        # - if novel & full (evict slot 0): slots 1..r_max-1
        ar = torch.arange(r_max, device=device).unsqueeze(0).expand(b, r_max)
        mask_hit = active & (ar != hit_slot.unsqueeze(1))
        mask_evict = active & (ar != 0)
        mask_other = torch.where(
            is_hit.unsqueeze(1),
            mask_hit,
            torch.where(is_full.unsqueeze(1), mask_evict, active),
        )

        u_i = dual_vector(k_i, k_buf, mask_other, mode=mode, lam=lam, eps=eps)
        cur = torch.bmm(k_i.unsqueeze(1), m).squeeze(1)
        m = torch.baddbmm(m, u_i.unsqueeze(2), (v_i - cur).unsqueeze(1))

        # Update K_buf, active, slot_ids cleanly out-of-place
        # Case 1: hit -> refresh slot in place
        oh_hit = eye_r[hit_slot].unsqueeze(-1)  # (B, r_max, 1)
        k_hit = k_buf * (1.0 - oh_hit) + k_i.unsqueeze(1) * oh_hit
        a_hit = active
        id_hit = slot_ids

        # Case 2: novel & not full -> write at index `count`
        ins_idx = count.clamp(max=r_max - 1)
        oh_ins = eye_r[ins_idx].unsqueeze(-1)
        k_ins = k_buf * (1.0 - oh_ins) + k_i.unsqueeze(1) * oh_ins
        a_ins = active | (ar == ins_idx.unsqueeze(1))
        new_id = oracle_slots[:, i] if oracle_slots is not None else torch.full((b,), i, dtype=torch.long, device=device)
        id_ins = torch.where(ar == ins_idx.unsqueeze(1), new_id.unsqueeze(1), slot_ids)

        # Case 3: novel & full -> shift left (evict slot 0) and put k_i at r_max - 1
        k_ev = torch.cat([k_buf[:, 1:], k_i.unsqueeze(1)], dim=1)
        a_ev = torch.ones_like(active)
        id_ev = torch.cat([slot_ids[:, 1:], new_id.unsqueeze(1)], dim=1)

        k_novel = torch.where(is_full[:, None, None], k_ev, k_ins)
        a_novel = torch.where(is_full[:, None], a_ev, a_ins)
        id_novel = torch.where(is_full[:, None], id_ev, id_ins)

        k_buf = torch.where(is_hit[:, None, None], k_hit, k_novel)
        active = torch.where(is_hit[:, None], a_hit, a_novel)
        slot_ids = torch.where(is_hit[:, None], id_hit, id_novel)

    return m, k_buf, active, slot_ids


def cost_ledger(arm: str, d_key: int, d_val: int, r_max: int = R_MAX) -> dict:
    """Explicit per-write & per-op FLOPs and resident/workspace bytes (#5736(3))."""
    bank_bytes = 4 * d_key * d_val
    so_apply_flops = 8 * d_val  # 3 lanes x 4x4 matvec = 48 mult + 36 add ~ 96 FLOPs (8*12=96)
    if arm in ("delta", "C_delta"):
        return {
            "arm": arm,
            "d_key": d_key,
            "d_val": d_val,
            "r_max": 0,
            "qr_method": "none",
            "bank_bytes": bank_bytes,
            "fifo_key_bytes": 0,
            "dual_cache_bytes": 0,
            "qr_workspace_bytes": 0,
            "total_resident_bytes": bank_bytes,
            "write_flops": 2 * d_key * d_val,
            "op_match_flops": 0,
            "op_update_flops": 4 * d_key * d_val + so_apply_flops,
        }
    fifo_key_bytes = 4 * r_max * d_key
    dual_cache_bytes = 4 * r_max * d_key
    qr_workspace_bytes = 4 * r_max * d_key
    # Reduced 2-pass MGS QR recompute on up to r_max keys: ~2 * 2 * r_max^2 * d_key mult-adds = 8*r^2*d FLOPs
    # Note: recomputed reduced QR on retained keys; no incremental-downdate throughput claim.
    qr_flops = 8 * (r_max * r_max) * d_key
    match_flops = 0 if arm == "m8_dual_oracle" else 2 * r_max * d_key
    return {
        "arm": arm,
        "d_key": d_key,
        "d_val": d_val,
        "r_max": r_max,
        "qr_method": "recomputed_2pass_mgs_qr",
        "bank_bytes": bank_bytes,
        "fifo_key_bytes": fifo_key_bytes,
        "dual_cache_bytes": dual_cache_bytes,
        "qr_workspace_bytes": qr_workspace_bytes,
        "total_resident_bytes": bank_bytes + fifo_key_bytes + dual_cache_bytes,
        "write_flops": qr_flops + 4 * d_key * d_val,
        "op_match_flops": match_flops,
        "op_update_flops": match_flops + 4 * d_key * d_val + so_apply_flops,
    }


class SelectiveM8b(nn.Module):
    """Selective matrix memory supporting R0/R1/R2 regimes and Delta vs M8b arms."""

    def __init__(self, arm: str, regime: str, seed: int, r_max: int = R_MAX):
        super().__init__()
        if arm not in ALL_ARMS:
            raise ValueError(f"unknown arm: {arm}")
        spec = regime_spec(regime)
        self.arm = arm
        self.regime = regime
        self.d_key = spec["d_key"]
        self.v_keys = spec["v_keys"]
        self.frozen_rho = spec["frozen_rho"]
        self.r_max = r_max
        self.trans_arm = "C" if arm == "C_delta" else "SO4x3"
        self.lanes = 4 if self.trans_arm == "C" else 3
        self.d_val = 4 * self.lanes

        torch.manual_seed(seed)
        if self.frozen_rho is None:
            self.symbol = nn.Parameter(torch.randn(8, self.d_key) * 0.2)
            self.address_map = nn.Parameter(
                torch.randn(3, self.d_key, self.d_key) / (self.d_key**0.5)
            )
            self.register_buffer("fixed_keys", None)
        else:
            self.symbol = None
            self.address_map = None
            self.register_buffer(
                "fixed_keys", equicorrelated_keys(self.v_keys, self.d_key, self.frozen_rho)
            )

        self.value = nn.Parameter((torch.randn(8, 16) * 0.8)[:, : self.d_val].clone())
        self.head = nn.Parameter(nn.Linear(16, 8, bias=False).weight.detach()[:, : self.d_val].clone())
        raw, self.scale = c3.initialize(self.trans_arm, self.lanes)
        self.raw = nn.Parameter(raw)

    def addresses(self) -> torch.Tensor:
        if self.fixed_keys is not None:
            return self.fixed_keys.to(self.value.dtype)
        return F.normalize(
            (self.symbol @ self.address_map).reshape(self.v_keys, self.d_key),
            dim=-1,
            eps=1e-6,
        )

    def transitions(self) -> torch.Tensor:
        return c3.table(self.raw, self.trans_arm)

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        return 4.0 * F.linear(h, F.normalize(self.head, dim=-1))

    def _dual_mode(self) -> str:
        return "ridge" if self.arm == "m8_ridge" else "dual"

    def run_episode(
        self,
        key_vecs: torch.Tensor,
        val_vecs: torch.Tensor,
        target_vecs: torch.Tensor,
        op_mats: torch.Tensor,
        query_vecs: torch.Tensor,
        *,
        true_write_ids: torch.Tensor | None = None,
        true_target_slots: torch.Tensor | None = None,
        stepwise_qr: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run a batch of episodes on explicit key/value/target/query vectors.

        Supports both training (fast cached dual bank when K_buf is stationary)
        and parity verification (stepwise_qr=True recomputing MGS at every op).
        """
        b, length = op_mats.shape[:2]
        device = key_vecs.device

        if self.arm in ("delta", "C_delta"):
            m = delta_writes(key_vecs, val_vecs)
            base_norm = m.norm(dim=(1, 2))
            max_drift = torch.zeros_like(base_norm)
            for t in range(length):
                m = delta_update(m, target_vecs[:, t], op_mats[:, t])
                max_drift = torch.maximum(max_drift, (m.norm(dim=(1, 2)) - base_norm).abs())
            h = torch.bmm(query_vecs, m)
            return {
                "logits": self.decode(h),
                "terminal": h,
                "base_norm": base_norm,
                "max_drift": max_drift,
                "slot_hits": torch.tensor(0.0, device=device),
                "slot_total": torch.tensor(0.0, device=device),
            }

        mode = self._dual_mode()
        is_oracle = self.arm == "m8_dual_oracle"
        o_write = true_write_ids if is_oracle else None
        m, k_buf, active, slot_ids = streaming_protected_writes(
            key_vecs,
            val_vecs,
            mode=mode,
            r_max=self.r_max,
            lam=RIDGE_LAMBDA,
            eps=DUAL_FLOOR,
            tau=MATCH_TAU,
            oracle_slots=o_write,
        )
        base_norm = m.norm(dim=(1, 2))
        max_drift = torch.zeros_like(base_norm)

        u_bank = None if stepwise_qr else precompute_dual_bank(k_buf, active, mode=mode)
        batch_idx = torch.arange(b, device=device)
        ar = torch.arange(self.r_max, device=device).unsqueeze(0).expand(b, self.r_max)
        slot_hits = torch.tensor(0.0, device=device)
        slot_total = torch.tensor(0.0, device=device)

        for t in range(length):
            k_t = target_vecs[:, t]
            op_t = op_mats[:, t]
            if is_oracle:
                if true_target_slots is None:
                    raise ValueError("oracle arm requires true_target_slots")
                slot = true_target_slots[:, t]
                if true_target_slots is not None:
                    slot_hits = slot_hits + float(b)
                    slot_total = slot_total + float(b)
            else:
                sims = (k_buf * k_t.unsqueeze(1)).sum(dim=-1)
                sims = sims.masked_fill(~active, -2.0)
                slot = sims.argmax(dim=1)
                if true_target_slots is not None:
                    slot_hits = slot_hits + (slot == true_target_slots[:, t]).float().sum()
                    slot_total = slot_total + float(b)

            if stepwise_qr:
                mask_other = active & (ar != slot.unsqueeze(1))
                u_t = dual_vector(k_t, k_buf, mask_other, mode=mode)
            else:
                u_t = u_bank[batch_idx, slot]

            h_t = torch.bmm(k_t.unsqueeze(1), m).squeeze(1)
            m = torch.baddbmm(m, u_t.unsqueeze(2), (act(op_t, h_t) - h_t).unsqueeze(1))
            max_drift = torch.maximum(max_drift, (m.norm(dim=(1, 2)) - base_norm).abs())

        h = torch.bmm(query_vecs, m)
        return {
            "logits": self.decode(h),
            "terminal": h,
            "base_norm": base_norm,
            "max_drift": max_drift,
            "slot_hits": slot_hits,
            "slot_total": slot_total,
        }

    def forward(self, keys, values, targets, ops, query):
        a = self.addresses()
        v = self.value.tanh()[values] / 4.0
        op_mats = self.transitions()[ops]
        true_slots = None
        if self.arm == "m8_dual_oracle":
            true_slots = (targets[:, :, None] == keys[:, None, :]).long().argmax(-1)
        out = self.run_episode(
            a[keys],
            v,
            a[targets],
            op_mats,
            a[query],
            true_write_ids=keys if self.arm == "m8_dual_oracle" else None,
            true_target_slots=true_slots,
        )
        return out["logits"]

    @torch.no_grad()
    def evaluate_batch(self, keys, values, targets, ops, query) -> dict[str, torch.Tensor]:
        a = self.addresses()
        v = self.value.tanh()[values] / 4.0
        op_mats = self.transitions()[ops]
        true_slots = (targets[:, :, None] == keys[:, None, :]).long().argmax(-1)
        return self.run_episode(
            a[keys],
            v,
            a[targets],
            op_mats,
            a[query],
            true_write_ids=keys if self.arm == "m8_dual_oracle" else None,
            true_target_slots=true_slots,
        )


@torch.no_grad()
def key_gram_stats(model: SelectiveM8b) -> dict:
    a = model.addresses().double().cpu().numpy()
    gram = a @ a.T
    off = gram[~np.eye(len(a), dtype=bool)]
    welch = math.sqrt(max(0.0, (model.v_keys - model.d_key) / (model.d_key * (model.v_keys - 1))))
    return {
        "d_key": model.d_key,
        "v_keys": model.v_keys,
        "welch_lower_bound": welch,
        "max_abs_offdiag": float(np.abs(off).max()),
        "rms_offdiag": float(np.sqrt(np.mean(off * off))),
        "min_offdiag": float(off.min()),
        "max_offdiag": float(off.max()),
    }


@torch.no_grad()
def eval_neardup_stress(
    model: SelectiveM8b,
    book: dict,
    seed: int,
    n_eval: int = 256,
    length: int = 32,
) -> dict:
    """Stress panel (#5732/#5736(2)): exact repeat overwrite, near-dup 0.990/0.9995, rank-deficient."""
    from data.c4 import TOKENS
    from data.dihedral import multiply

    device = model.value.device
    dtype = model.value.dtype
    d_key = model.d_key
    rng = np.random.default_rng(seed + 91)
    v_table = model.value.tanh() / 4.0
    t_table = model.transitions()

    # Invert codebook permutations for labels
    op_enc = book["op"]
    val_enc = book["value"]
    ans_enc = book["answer"]

    results = {}
    for case in ("exact_repeat", "near_dup_990", "near_dup_9995", "rank_deficient"):
        # Build orthonormal triple e0, e1, e2 per example in R^{d_key}
        g = rng.standard_normal((n_eval, 3, d_key))
        # Gram-Schmidt in numpy FP64
        basis = np.zeros_like(g)
        for j in range(3):
            u = g[:, j].copy()
            for k in range(j):
                u -= (u * basis[:, k]).sum(-1, keepdims=True) * basis[:, k]
            u /= np.linalg.norm(u, axis=-1, keepdims=True)
            basis[:, j] = u

        e0, e1, e2 = basis[:, 0], basis[:, 1], basis[:, 2]
        if case == "exact_repeat":
            # Write (e0, v0), (e1, v1), (e2, v2), then OVERWRITE (e0, v0_new)
            v_raw = rng.integers(8, size=(n_eval, 4))
            write_k = np.stack([e0, e1, e2, e0], axis=1)
            write_ids = np.tile(np.array([0, 1, 2, 0]), (n_eval, 1))
            active_k = np.stack([e0, e1, e2], axis=1)
            init_state = np.stack([v_raw[:, 3], v_raw[:, 1], v_raw[:, 2]], axis=1)
        elif case in ("near_dup_990", "near_dup_9995"):
            cos_val = 0.990 if case == "near_dup_990" else 0.9995
            sin_val = math.sqrt(1.0 - cos_val * cos_val)
            k1 = cos_val * e0 + sin_val * e1
            v_raw = rng.integers(8, size=(n_eval, 3))
            write_k = np.stack([e0, k1, e2], axis=1)
            write_ids = np.tile(np.array([0, 1, 2]), (n_eval, 1))
            active_k = write_k
            init_state = v_raw.copy()
        else:  # rank_deficient: k2 = normalize(e0 + e1) in span(e0, e1)
            k2 = (e0 + e1) / math.sqrt(2.0)
            v_raw = rng.integers(8, size=(n_eval, 3))
            write_k = np.stack([e0, e1, k2], axis=1)
            write_ids = np.tile(np.array([0, 1, 2]), (n_eval, 1))
            active_k = write_k
            init_state = v_raw.copy()

        # Run length selective D4 ops across the 3 active slots
        target_slots = rng.integers(3, size=(n_eval, length))
        ops_raw = rng.integers(6, size=(n_eval, length))
        state_g = init_state.copy()
        for t in range(length):
            tok = TOKENS[ops_raw[:, t]]
            for s in range(3):
                hit = target_slots[:, t] == s
                state_g[:, s] = np.where(hit, multiply(tok, state_g[:, s], 4), state_g[:, s])
        labels = ans_enc[state_g]

        # Convert to tensors
        wk_t = torch.as_tensor(write_k, dtype=dtype, device=device)
        wv_t = v_table[torch.as_tensor(val_enc[v_raw], dtype=torch.long, device=device)]
        tk_t = torch.as_tensor(
            np.take_along_axis(active_k, target_slots[:, :, None], axis=1),
            dtype=dtype,
            device=device,
        )
        op_t = t_table[torch.as_tensor(op_enc[ops_raw], dtype=torch.long, device=device)]
        qk_t = torch.as_tensor(active_k, dtype=dtype, device=device)
        wid_t = torch.as_tensor(write_ids, dtype=torch.long, device=device)
        ts_t = torch.as_tensor(target_slots, dtype=torch.long, device=device)

        out = model.run_episode(
            wk_t,
            wv_t,
            tk_t,
            op_t,
            qk_t,
            true_write_ids=wid_t if model.arm == "m8_dual_oracle" else None,
            true_target_slots=ts_t,
        )
        logits = out["logits"].cpu().numpy()
        finite = np.isfinite(logits).all(axis=-1)
        preds = logits.argmax(axis=-1)
        mx = logits.max(axis=-1, keepdims=True)
        unique = (logits == mx).sum(axis=-1) == 1
        hits = (preds == labels) & finite & unique

        slot_total = float(out["slot_total"].item())
        slot_acc = float(out["slot_hits"].item() / slot_total) if slot_total > 0 else None
        results[case] = {
            "n_eval": n_eval,
            "item_acc": float(hits.mean()),
            "exact_acc": float(hits.all(axis=1).mean()),
            "slot0_acc": float(hits[:, 0].mean()),
            "slot1_acc": float(hits[:, 1].mean()),
            "slot2_acc": float(hits[:, 2].mean()),
            "finite_rate": float(finite.mean()),
            "slot_acc": slot_acc,
        }
    return results


@torch.no_grad()
def eval_eviction_stress(
    model: SelectiveM8b,
    book: dict,
    seed: int,
    n_eval: int = 256,
    n_write: int = 8,
    length: int = 32,
) -> dict:
    """FIFO eviction stress (#5732/#5736(2)): write n_write=8 keys into r_max=6 FIFO.

    Uses 8 distinct keys sampled from the model's OWN 24-key address table, runs
    selective D4 ops on the 6 recent (retained) keys, and reports recall on the
    6 recent protected keys vs the 2 oldest evicted keys.
    """
    from data.c4 import TOKENS
    from data.dihedral import multiply

    device = model.value.device
    dtype = model.value.dtype
    rng = np.random.default_rng(seed + 97)
    a_all = model.addresses()
    v_table = model.value.tanh() / 4.0
    t_table = model.transitions()

    op_enc = book["op"]
    val_enc = book["value"]
    ans_enc = book["answer"]

    keys_idx = np.array([rng.choice(model.v_keys, size=n_write, replace=False) for _ in range(n_eval)])
    v_raw = rng.integers(8, size=(n_eval, n_write))
    # Ops target the recent r_max slots (indices n_write - r_max .. n_write - 1)
    evict_n = max(0, n_write - model.r_max)
    target_in_recent = rng.integers(model.r_max, size=(n_eval, length))
    target_key_pos = target_in_recent + evict_n

    state_g = v_raw.copy()
    ops_raw = rng.integers(6, size=(n_eval, length))
    for t in range(length):
        tok = TOKENS[ops_raw[:, t]]
        for s in range(evict_n, n_write):
            hit = target_key_pos[:, t] == s
            state_g[:, s] = np.where(hit, multiply(tok, state_g[:, s], 4), state_g[:, s])
    labels = ans_enc[state_g]

    k_t = a_all[torch.as_tensor(keys_idx, dtype=torch.long, device=device)]
    v_t = v_table[torch.as_tensor(val_enc[v_raw], dtype=torch.long, device=device)]
    targ_keys = np.take_along_axis(keys_idx, target_key_pos, axis=1)
    tk_t = a_all[torch.as_tensor(targ_keys, dtype=torch.long, device=device)]
    op_t = t_table[torch.as_tensor(op_enc[ops_raw], dtype=torch.long, device=device)]

    # For oracle, after n_write writes into FIFO r_max, slots 0..r_max-1 hold keys evict_n..n_write-1
    wid_t = torch.as_tensor(keys_idx, dtype=torch.long, device=device)
    ts_t = torch.as_tensor(target_in_recent, dtype=torch.long, device=device)

    out = model.run_episode(
        k_t,
        v_t,
        tk_t,
        op_t,
        k_t,
        true_write_ids=wid_t if model.arm == "m8_dual_oracle" else None,
        true_target_slots=ts_t,
    )
    logits = out["logits"].cpu().numpy()
    finite = np.isfinite(logits).all(axis=-1)
    preds = logits.argmax(axis=-1)
    mx = logits.max(axis=-1, keepdims=True)
    unique = (logits == mx).sum(axis=-1) == 1
    hits = (preds == labels) & finite & unique

    slot_total = float(out["slot_total"].item())
    slot_acc = float(out["slot_hits"].item() / slot_total) if slot_total > 0 else None
    return {
        "n_eval": n_eval,
        "n_write": n_write,
        "r_max": model.r_max,
        "length": length,
        "recent6_acc": float(hits[:, evict_n:].mean()),
        "recent6_exact": float(hits[:, evict_n:].all(axis=1).mean()),
        "evicted2_acc": float(hits[:, :evict_n].mean()) if evict_n > 0 else None,
        "all8_acc": float(hits.mean()),
        "finite_rate": float(finite.mean()),
        "slot_acc_recent": slot_acc,
    }
