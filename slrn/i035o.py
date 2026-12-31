"""I-035o: frozen audit of the X5 Stage 1 L-orth checkpoints (docs/exp-i035o.md).

CPU only, no training. Pins the 16 L-orth and 16 R checkpoints to the published Stage 1 manifests,
draws the V_val panel 891821 once under the exposure-ledger lock, and reports per checkpoint an
operator part (generators, intertwiner, operator law; T1: invariant plane) and a decoded part
(truth per family, d64, pair distances). Labels follow the registration; no I-035 verdict changes.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from slrn import ec7_models as mod
from slrn import ec7_preflight as pre
from slrn import ec7_run as ec7

PANEL_SEED = 891821
SMOKE_SEED = 891823
INIT_SEED = 891823  # build-time init only; every weight is overwritten by the load
FIT_SEEDS = tuple(range(891701, 891709))
ARMS = ("L-orth", "R")
TASKS = ("T2_SU2", "T1_SO2")
ROOT = Path(__file__).resolve().parents[1]
PUB = ROOT / "docs/results/ec7-x5-stage1-2026-12-31"
LEDGER = Path.home() / "notes/ledger/slrn/ec7/s1"
PINS = {  # task -> (published manifest, its sha256, run directory)
    "T2_SU2": ("manifest-t2su2.json",
               "45e6cc3ad794ea110fc87ac4f66aa4d138f3dcd760979fa75f5008251d0ffe17",
               "t2su2-cmid-1326e94"),
    "T1_SO2": ("manifest-t1so2.json",
               "dbb46c862c692d32c73c03dd0a25b678420d471995c62b385c7b20400ce27b50",
               "t1so2-cmid-1326e94-r3"),
}
CONT = {"T2_SU2": "cont_C_mid_T2_SU2.json", "T1_SO2": "cont_C_mid_T1_SO2.json"}
SELECTED = {("T2_SU2", "L-orth"): {"arch_id": "a1", "d": 4, "h_op": 64, "state_bits": 32},
            ("T1_SO2", "L-orth"): {"arch_id": "a3", "d": 8, "h_op": 64, "state_bits": 16}}
TAGS = {"single": 1, "main": 2, "identity": 3, "inverse": 4, "neg_inverse": 5,
        "order_sensitive": 6, "same_axis": 7, "triple": 8, "starts": 9, "d64": 10,
        "axes": 11, "pairs": 12}
N = 512          # items per family
N_START = 256    # start states
N_AXES = 8       # unit axes mapped to -1
MIN_SUPPORT = 32
TOL = 0.05       # relative residual tolerance (normalisations in the registration)
EXPL_MIN = 0.95
DEGEN_REL = 1e-6
D64_STEPS = (1, 4, 16, 64)
SCHEMA = "slrn.i035o.v1"
T2_FAMILIES = ("main", "identity", "inverse", "neg_inverse", "order_sensitive", "same_axis")
T1_FAMILIES = ("main", "identity", "inverse")


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _p95(x: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    return float(np.quantile(x, 0.95)) if x.size else None


# ---------------------------------------------------------------- inputs

def pinned_inputs(task: str) -> dict[str, Any]:
    """Every checkpoint bound to the published manifest; refuses on any mismatch."""
    man_name, man_sha, run = PINS[task]
    pub, local = PUB / man_name, LEDGER / run / "manifest.json"
    if _sha(pub) != man_sha or _sha(local) != man_sha:
        raise ValueError(f"{task}: manifest hash mismatch")
    man = json.loads(pub.read_text())
    for f, h in man["code_hashes"].items():
        if _sha(Path(__file__).with_name(f)) != h:
            raise ValueError(f"{task}: code hash mismatch for {f}")
    cont_pub = PUB / CONT[task]
    if _sha(cont_pub) != man["files"][CONT[task]] or _sha(LEDGER / run / CONT[task]) != _sha(
            cont_pub):
        raise ValueError(f"{task}: selection file mismatch")
    cont = json.loads(cont_pub.read_text())
    out: dict[str, Any] = {"task": task, "manifest_sha256": man_sha, "arms": {}}
    for arm in ARMS:
        sel = cont["val_selected"][arm]
        spec, arch = sel["spec"], sel["arch_id"]
        want = SELECTED.get((task, arm))
        if want is not None and {**spec, "arch_id": arch} != want:
            raise ValueError(f"{task} {arm}: selected spec {spec} != registered {want}")
        ck = {}
        for sd in FIT_SEEDS:
            name = f"C_mid_{task}_{arm}_{sd}.pt"
            p = LEDGER / run / name
            if _sha(p) != man["files"][name]:
                raise ValueError(f"{name}: checkpoint hash mismatch")
            ck[sd] = {"path": str(p), "sha256": man["files"][name]}
        out["arms"][arm] = {"spec": spec, "arch_id": arch, "checkpoints": ck}
    return out


def load(path: Path, arm: str, task: str, arch_id: str, spec: dict[str, Any]) -> mod.BaseEC7Arm:
    """ec7_run._load_and_check_ckpt validation with an explicit build init seed."""
    res = pre.compute_arm_resources(arm, "C_mid", task, arch_id, spec)
    model = mod.build_ec7_model(arm, task, spec, seed=INIT_SEED)
    ref = model.state_dict()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(sd, dict) or set(sd) != set(ref):
        raise ValueError(f"{path}: state_dict keys mismatch")
    elems = nbytes = 0
    for k, r in ref.items():
        t = sd[k]
        if (not torch.is_tensor(t) or t.layout != torch.strided or tuple(t.shape) != tuple(r.shape)
                or t.dtype != r.dtype or not bool(torch.isfinite(t).all())):
            raise ValueError(f"{path}: tensor {k} invalid")
        elems += t.numel()
        nbytes += t.numel() * t.element_size()
    if elems != res.param_count or nbytes != res.model_bytes:
        raise ValueError(f"{path}: size mismatch")
    model.load_state_dict(sd, strict=True)
    return model.eval()


# ---------------------------------------------------------------- algebra

def left_matrix(q: np.ndarray) -> np.ndarray:
    """4x4 real matrix of p -> q p (Hamilton, (w, x, y, z))."""
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack([np.stack([w, -x, -y, -z], -1), np.stack([x, w, -z, y], -1),
                     np.stack([y, z, w, -x], -1), np.stack([z, -y, x, w], -1)], -2)


def right_matrix(q: np.ndarray) -> np.ndarray:
    """4x4 real matrix of p -> p q."""
    w, x, y, z = (q[..., i] for i in range(4))
    return np.stack([np.stack([w, -x, -y, -z], -1), np.stack([x, w, z, -y], -1),
                     np.stack([y, -z, w, x], -1), np.stack([z, y, -x, w], -1)], -2)


E_L = np.stack([left_matrix(e) for e in np.eye(4)[1:]])   # su(2)_L basis, |.|_F = 2
E_R = np.stack([right_matrix(e) for e in np.eye(4)[1:]])  # su(2)_R basis, |.|_F = 2


def rot2(theta: np.ndarray) -> np.ndarray:
    c, s_ = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([c, -s_], -1), np.stack([s_, c], -1)], -2)


GENERIC_NULL = {4: 4, 2: 2}  # k -> null dimension of an exact rep (right quaternions; aI + bJ)


def solve_intertwiner(qs: np.ndarray, ls: np.ndarray) -> dict[str, Any]:
    """Fixed estimator for argmin sum_i |Q_i M - M L_i|_F^2 over orthonormal M (n x k): smallest
    right singular vector of the stacked I kron Q_i - L_i^T kron I (column-major vec: vec(M)
    stacks M's columns), then the polar factor. `nonidentifiable` flags a null space larger than
    an exact representation's (a tie between inequivalent M); `rank_deficient` a pre-polar
    matrix whose polar factor is ill-defined."""
    n, k = qs.shape[1], ls.shape[1]
    eye_k, eye_n = np.eye(k), np.eye(n)
    kmat = np.concatenate([np.kron(eye_k, q) - np.kron(lm.T, eye_n) for q, lm in zip(qs, ls)])
    _, sv, vt = np.linalg.svd(kmat, full_matrices=False)
    m = vt[-1].reshape(k, n).T  # column-major vec -> n x k
    u, ps, wt = np.linalg.svd(m, full_matrices=False)
    m = u @ wt
    g = GENERIC_NULL.get(k, 1)
    tol = DEGEN_REL * float(sv[0])
    return {"M": m, "sv_min": float(sv[-1]), "sv_next": float(sv[-2]),
            "sv_generic_edge": float(sv[-g]), "sv_beyond_generic": float(sv[-g - 1]),
            "degenerate": bool(sv[-2] - sv[-1] <= tol),
            "nonidentifiable": bool(sv[-g - 1] - sv[-g] <= tol),
            "rank_deficient": bool(ps[-1] <= 1e-6 * ps[0]),
            "objective": float(np.sum((qs @ m - m @ ls) ** 2))}


def spectral_lower_bound(qs: np.ndarray, ls: np.ndarray, norm: float) -> np.ndarray:
    """Per-item lower bound on |Q M - M L|_F / norm over every orthogonal M (Hoffman-Wielandt for
    the normal matrices M^T Q M and L: optimal eigenvalue matching, brute force for n <= 4)."""
    from itertools import permutations
    eq, el = np.linalg.eigvals(qs), np.linalg.eigvals(ls)
    best = np.full(qs.shape[0], np.inf)
    for perm in permutations(range(qs.shape[1])):
        best = np.minimum(best, np.sqrt(np.sum(np.abs(eq - el[:, list(perm)]) ** 2, 1)))
    return best / norm


def resid(qs: np.ndarray, ls: np.ndarray, m: np.ndarray, norm: float) -> np.ndarray:
    return np.linalg.norm(qs @ m - m @ ls, axis=(-2, -1)) / norm


def pooled(num: np.ndarray, den: np.ndarray) -> float:
    return float(math.sqrt(np.sum(num) / np.sum(np.maximum(den, 1e-8))))


# ---------------------------------------------------------------- model access

def gen(model: mod.BaseEC7Arm, ops: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A, Q) exactly as L-orth step_state builds them (fp32), returned as float64."""
    x = torch.as_tensor(ops, dtype=torch.float32)
    with torch.no_grad():
        e = model.op_enc(x)
        a = torch.zeros((x.shape[0], model.d, model.d), dtype=e.dtype)
        a[:, model._triu_r, model._triu_c] = e
        a = a - a.transpose(1, 2)
        q = torch.linalg.matrix_exp(a)
    return a.double().numpy(), q.double().numpy()


def predict(model: mod.BaseEC7Arm, s0: np.ndarray, ops: np.ndarray, *, fp32_shadow: bool = False,
            steps: tuple[int, ...] = ()) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Decoded output after all ops through the real path; optional decoded states at `steps`."""
    bits = getattr(model, "state_bits", None)
    if fp32_shadow:
        model.state_bits = 32
    try:
        with torch.no_grad():
            st = model.encode_init(torch.as_tensor(s0, dtype=torch.float32))
            seen: dict[int, np.ndarray] = {}
            for t in range(ops.shape[1]):
                st = model.step_state(st, torch.as_tensor(ops[:, t], dtype=torch.float32))
                if t + 1 in steps:
                    seen[t + 1] = model.decode_state(st).double().numpy()
            return model.decode_state(st).double().numpy(), seen
    finally:
        if fp32_shadow:
            model.state_bits = bits


def states(model: mod.BaseEC7Arm, s0: np.ndarray, ops: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        st = model.encode_init(torch.as_tensor(s0, dtype=torch.float32))
        out = [st]
        for t in range(ops.shape[1]):
            st = model.step_state(st, torch.as_tensor(ops[:, t], dtype=torch.float32))
            out.append(st)
    return torch.stack(out, 1).double().numpy()


# ---------------------------------------------------------------- panel

def _rng(seed: int, fam: str) -> np.random.Generator:
    return np.random.default_rng([int(seed), TAGS[fam]])


def build_panel_t2(seed: int, n: int = N, n_start: int = N_START) -> dict[str, np.ndarray]:
    p: dict[str, np.ndarray] = {}
    v, q = pre.sample_t2_ops(_rng(seed, "single"), "val", (n,))
    p["single_v"], p["single_q"] = v, q
    for fam in T2_FAMILIES:
        r = _rng(seed, fam)
        if fam == "main":
            _, g = pre.sample_t2_ops(r, "val", (n,))
            _, h = pre.sample_t2_ops(r, "val", (n,))
        elif fam == "identity":
            _, g = pre.sample_t2_ops(r, "val", (n,))
            h = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
        elif fam == "inverse":
            _, g = pre.sample_t2_ops(r, "val", (n,))
            h = pre.quat_inv(g)
        elif fam == "neg_inverse":
            _, g = pre.sample_t2_ops(r, "val", (n,))
            h = -pre.quat_inv(g)
        elif fam == "order_sensitive":
            g, h, _ = pre.sample_t2_noncomm_pairs(r, n_pairs=n, min_so3_deg=45.0, split="val")
        else:
            g, h = pre.sample_t2_same_axis_pairs(r, n_pairs=n, split="val")
        p[f"{fam}_g"], p[f"{fam}_h"] = g, h
    r = _rng(seed, "triple")
    for k in ("f", "g", "h"):
        p[f"triple_{k}"] = pre.sample_t2_ops(r, "val", (n,))[1]
    p["starts"] = pre.sample_haar_su2(_rng(seed, "starts"), (n_start,))
    p["d64_v"], p["d64_q"] = pre.sample_t2_ops(_rng(seed, "d64"), "val", (n_start, 64))
    ax = _rng(seed, "axes").normal(size=(N_AXES, 3))
    p["axes"] = ax / np.linalg.norm(ax, axis=1, keepdims=True)
    p["pair_starts"] = pre.sample_haar_su2(_rng(seed, "pairs"), (n_start, 2))
    return p


def build_panel_t1(seed: int, n: int = N, n_start: int = N_START) -> dict[str, np.ndarray]:
    p: dict[str, np.ndarray] = {"single_t": pre.sample_t1_ops(_rng(seed, "single"), "val", (n,))}
    for fam in T1_FAMILIES:
        r = _rng(seed, fam)
        g = pre.sample_t1_ops(r, "val", (n,))
        h = {"main": lambda: pre.sample_t1_ops(r, "val", (n,)), "identity": lambda: np.zeros(n),
             "inverse": lambda: np.mod(1.0 - g, 1.0)}[fam]()
        p[f"{fam}_g"], p[f"{fam}_h"] = g, h
    r = _rng(seed, "triple")
    for k in ("f", "g", "h"):
        p[f"triple_{k}"] = pre.sample_t1_ops(r, "val", (n,))
    p["starts"] = pre.so2_vec(_rng(seed, "starts").uniform(0.0, 2 * math.pi, n_start))
    p["d64_t"] = pre.sample_t1_ops(_rng(seed, "d64"), "val", (n_start, 64))
    p["pair_starts"] = pre.so2_vec(_rng(seed, "pairs").uniform(0.0, 2 * math.pi, (n_start, 2)))
    return p


# ---------------------------------------------------------------- scoring

def su2_err(q_true: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    sc, nf = ec7._score_su2_so3_checked(q_true, y)
    if nf:
        return {"finite": False}
    return {"finite": True, "p95_deg": sc["SU2"]["p95_deg"], "zero_vec": sc["SU2"]["zero_vec_rate"]}


def so2_err(x_true: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    sc, nf = ec7._score_so2_checked(x_true, y)
    if nf:
        return {"finite": False}
    return {"finite": True, "p95_deg": sc["p95_deg"], "zero_vec": sc["zero_vec_rate"]}


def _unit(y: np.ndarray) -> np.ndarray:
    return y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-12)


def pair_dist_deg(a: np.ndarray, b: np.ndarray, su2: bool) -> np.ndarray:
    a, b = _unit(a), _unit(b)
    if su2:
        return pre.su2_angle_deg(a, b)
    return np.degrees(np.arccos(np.clip(np.sum(a * b, -1), -1.0, 1.0)))


# ---------------------------------------------------------------- T2 audit

def _q_of(v: np.ndarray) -> np.ndarray:
    return pre.lift_su2(v)


def _cycle(starts: np.ndarray, n: int) -> np.ndarray:
    """Starts reused in fixed order so every one of the n rows has its own start."""
    return starts[np.arange(n) % starts.shape[0]]


def _rows(*parts: np.ndarray) -> np.ndarray:
    """One statistic per row: the worst of its components (a failing composite is not
    diluted by its two passing factors)."""
    return np.max(np.stack(parts), 0)


def _fam(rows: np.ndarray, **parts: np.ndarray) -> dict[str, Any]:
    return {"n": int(rows.shape[0]), "p95": _p95(rows),
            **{f"p95_{k}": _p95(v) for k, v in parts.items()}}


T2_INTERTWINER_KEYS = ("val_single",) + T2_FAMILIES
T2_LAW_KEYS = T2_FAMILIES + ("assoc_triple",)
T1_PLANE_KEYS = ("val_single",) + T1_FAMILIES
T2_DECODED_KEYS = ("d0", "val_single") + T2_FAMILIES + ("assoc_triple",)
T1_DECODED_KEYS = ("d0", "val_single") + T1_FAMILIES + ("assoc_triple",)


def t2_operator(model: Any, p: dict[str, np.ndarray]) -> dict[str, Any]:
    """Generators, intertwiner and operator law for an L-orth T2 model (or a control with the
    same `gen` interface). Family rows: max over g, h and the separately encoded composite."""
    n = p["single_v"].shape[0]
    fit, hold = slice(0, n // 2), slice(n // 2, n)
    v = p["single_v"]
    a, q = gen(model, v)
    a0, _ = gen(model, np.zeros((1, 3)))
    # generators: least squares A(v) ~ sum v_k G_k on the fit half
    af = a[fit].reshape(a[fit].shape[0], -1)
    g_flat, *_ = np.linalg.lstsq(v[fit], af, rcond=None)
    g = g_flat.reshape(3, 4, 4)
    pred = np.einsum("nk,kij->nij", v[hold], g)
    lin = pooled(np.sum((a[hold] - pred) ** 2, (1, 2)), np.sum(a[hold] ** 2, (1, 2)))
    br, gk = [], []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        br.append(g[i] @ g[j] - g[j] @ g[i])
        gk.append(g[k])
    br, gk = np.stack(br), np.stack(gk)
    c = float(np.sum(br * gk) / max(np.sum(gk * gk), 1e-12))
    brk = pooled(np.sum((br - c * gk) ** 2, (1, 2)), np.sum(br ** 2, (1, 2)))
    # intertwiner on the fit half
    lq = left_matrix(p["single_q"])
    sol = solve_intertwiner(q[fit], lq[fit])
    m = sol["M"]
    fams: dict[str, Any] = {"val_single": {
        **_fam(resid(q[hold], lq[hold], m, 2.0)),
        "p95_lower_bound_any_M": _p95(spectral_lower_bound(q[hold], lq[hold], 2.0))}}
    law: dict[str, Any] = {}
    for fam in T2_FAMILIES:
        gq, hq = p[f"{fam}_g"], p[f"{fam}_h"]
        hg = pre.quat_mul(hq, gq)
        vg, vh, vhg = pre.log_su2(gq), pre.log_su2(hq), pre.log_su2(hg)
        _, qg = gen(model, vg)
        _, qh = gen(model, vh)
        _, qhg = gen(model, vhg)
        parts = {"g": resid(qg, left_matrix(_q_of(vg)), m, 2.0),
                 "h": resid(qh, left_matrix(_q_of(vh)), m, 2.0),
                 "composite": resid(qhg, left_matrix(_q_of(vhg)), m, 2.0)}
        fams[fam] = _fam(_rows(*parts.values()), **parts)
        big = np.linalg.norm(vhg, axis=1) >= 6.0
        fams[fam]["rare_ge6_composite"] = {
            "n": int(big.sum()),
            "p95": _p95(parts["composite"][big]) if big.sum() >= MIN_SUPPORT else None}
        law[fam] = _fam(np.linalg.norm(qhg - qh @ qg, axis=(1, 2)) / 2.0)
    f_, g_, h_ = (p[f"triple_{k}"] for k in ("f", "g", "h"))
    _, qhg = gen(model, pre.log_su2(pre.quat_mul(h_, g_)))
    _, qgf = gen(model, pre.log_su2(pre.quat_mul(g_, f_)))
    _, qf = gen(model, pre.log_su2(f_))
    _, qh = gen(model, pre.log_su2(h_))
    law["assoc_triple"] = _fam(np.linalg.norm(qhg @ qf - qh @ qgf, axis=(1, 2)) / 2.0)
    # su(2)_L / su(2)_R split of M^T A M on the held-out half
    at = np.einsum("ji,njk,kl->nil", m, a[hold], m)
    cl = np.einsum("nij,kij->nk", at, E_L) / 4.0
    cr = np.einsum("nij,kij->nk", at, E_R) / 4.0
    tot = np.maximum(np.sum(at ** 2, (1, 2)), 1e-12)
    # several axes to -1 (descriptive)
    _, qax = gen(model, 2 * math.pi * p["axes"])
    neg = np.linalg.norm(qax + np.eye(4), axis=(1, 2)) / 2.0
    spread = max(float(np.linalg.norm(qax[i] - qax[j]) / 2.0)
                 for i in range(len(qax)) for j in range(i + 1, len(qax)))
    rare = np.linalg.norm(v[hold], axis=1) >= 6.0
    rr = resid(q[hold][rare], lq[hold][rare], m, 2.0)
    det_q = np.linalg.det(q)
    return {"A0_fro": float(np.linalg.norm(a0[0])),
            "generator_scale": [float(np.linalg.norm(g[k])) for k in range(3)],
            "generator_span_singular_values": [float(x) for x in
                                               np.linalg.svd(g.reshape(3, -1), compute_uv=False)],
            "linearity_heldout": lin, "bracket_resid": brk, "bracket_c": c,
            "abs_abs_c_minus_1": abs(abs(c) - 1.0), "abs_c_minus_1": abs(c - 1.0),
            "solver": {k: v for k, v in sol.items() if k != "M"},
            "det_M": float(np.linalg.det(m)), "intertwiner": fams, "law": law,
            "su2L_fraction": float(np.median(4.0 * np.sum(cl ** 2, 1) / tot)),
            "su2R_fraction": float(np.median(4.0 * np.sum(cr ** 2, 1) / tot)),
            "axes_to_minus1": {"max_resid": float(np.max(neg)), "pairwise_spread": spread},
            "rare_ge6": {"n": int(rare.sum()), "p95": _p95(rr) if rare.sum() >= MIN_SUPPORT
                         else None},
            "orth_rounding": float(np.max(np.abs(q @ q.transpose(0, 2, 1) - np.eye(4)))),
            "det_Q_range": [float(det_q.min()), float(det_q.max())]}


def _state_pair_drift(model: Any, ps: np.ndarray, ops: np.ndarray) -> dict[str, Any]:
    """Pre-decode distance preservation: |s_a(t) - s_b(t)| / |s_a(0) - s_b(0)| - 1."""
    sa, sb = states(model, ps[:, 0], ops), states(model, ps[:, 1], ops)
    d = np.linalg.norm(sa - sb, axis=-1)
    rel = np.abs(d / np.maximum(d[:, :1], 1e-12) - 1.0)
    return {str(k): _p95(rel[:, k]) for k in D64_STEPS}


def _pair_distance(ya, yb, ps, su2: bool) -> dict[str, Any]:
    zero = ((np.linalg.norm(ya, axis=-1) < pre.ZERO_VEC_EPS)
            | (np.linalg.norm(yb, axis=-1) < pre.ZERO_VEC_EPS))
    d_true = pair_dist_deg(ps[:, 0], ps[:, 1], su2)
    d_pred = pair_dist_deg(ya, yb, su2)
    err = np.where(zero, 180.0, np.abs(d_pred - d_true))  # a zero output is the worst error
    ok = ~zero
    return {"n": int(ps.shape[0]), "zero_vec_rate": float(zero.mean()),
            "p95_abs_err_deg": _p95(err), "n_valid": int(ok.sum()),
            "median_pred_deg_valid": float(np.median(d_pred[ok])) if ok.any() else None,
            "median_true_deg": float(np.median(d_true))}


def t2_decoded(model: Any, p: dict[str, np.ndarray]) -> dict[str, Any]:
    st = p["starts"]
    ns = st.shape[0]
    out: dict[str, Any] = {"d0": su2_err(st, predict(model, st, np.zeros((ns, 0, 3)))[0])}
    n = p["single_v"].shape[0]
    vh, qh = p["single_v"][n // 2:], p["single_q"][n // 2:]
    s = _cycle(st, vh.shape[0])
    out["val_single"] = su2_err(pre.quat_mul(qh, s), predict(model, s, vh[:, None])[0])
    for fam in T2_FAMILIES:
        g, h = p[f"{fam}_g"], p[f"{fam}_h"]
        s = _cycle(st, g.shape[0])
        hg = pre.quat_mul(h, g)
        truth = pre.quat_mul(hg, s)
        y_seq = predict(model, s, np.stack([pre.log_su2(g), pre.log_su2(h)], 1))[0]
        y_cmp = predict(model, s, pre.log_su2(hg)[:, None])[0]
        out[fam] = {"seq": su2_err(truth, y_seq), "comp": su2_err(truth, y_cmp),
                    "consistency": su2_err(y_seq, y_cmp)}
    f_, g_, h_ = (p[f"triple_{k}"] for k in ("f", "g", "h"))
    s = _cycle(st, f_.shape[0])
    truth = pre.quat_mul(h_, pre.quat_mul(g_, pre.quat_mul(f_, s)))
    vhg, vgf = pre.log_su2(pre.quat_mul(h_, g_)), pre.log_su2(pre.quat_mul(g_, f_))
    y1 = predict(model, s, np.stack([pre.log_su2(f_), vhg], 1))[0]  # f, then hg
    y2 = predict(model, s, np.stack([vgf, pre.log_su2(h_)], 1))[0]  # gf, then h
    out["assoc_triple"] = {"seq": su2_err(truth, y1), "comp": su2_err(truth, y2),
                           "consistency": su2_err(y1, y2)}
    vd, qd = p["d64_v"], p["d64_q"]
    _, seen = predict(model, st, vd, steps=D64_STEPS)
    qt = st.copy()
    truth_at = {}
    for t in range(64):
        qt = pre.quat_mul(qd[:, t], qt)
        if t + 1 in D64_STEPS:
            truth_at[t + 1] = qt.copy()
        if t == 62:
            q63 = qt.copy()
    out["d64"] = {str(k): su2_err(truth_at[k], seen[k]) for k in D64_STEPS}
    out["d64_restart"] = su2_err(truth_at[64], predict(model, q63, vd[:, 63:64])[0])
    ps = p["pair_starts"]
    out["pair_distance_d64"] = _pair_distance(predict(model, ps[:, 0], vd)[0],
                                              predict(model, ps[:, 1], vd)[0], ps, True)
    out["state_pair_drift_p95"] = _state_pair_drift(model, ps, vd)
    return out


# ---------------------------------------------------------------- T1 audit

def t1_operator(model: Any, p: dict[str, np.ndarray]) -> dict[str, Any]:
    t = p["single_t"]
    n = t.shape[0]
    fit, hold = slice(0, n // 2), slice(n // 2, n)
    a, q = gen(model, t[:, None])
    rt = rot2(2 * math.pi * t)
    sol = solve_intertwiner(q[fit], rt[fit])
    m = sol["M"]
    r2 = math.sqrt(2.0)
    fams = {"val_single": _fam(resid(q[hold], rt[hold], m, r2))}
    law = {}
    for fam in T1_FAMILIES:
        g, h = p[f"{fam}_g"], p[f"{fam}_h"]
        c = np.mod(g + h, 1.0)
        _, qg = gen(model, g[:, None])
        _, qh = gen(model, h[:, None])
        _, qc = gen(model, c[:, None])
        parts = {k: resid(x, rot2(2 * math.pi * tt), m, r2)
                 for k, x, tt in (("g", qg, g), ("h", qh, h), ("composite", qc, c))}
        fams[fam] = _fam(_rows(*parts.values()), **parts)
        pq = [m.T @ x @ m for x in (qg, qh, qc)]
        law[fam] = {"n": int(g.shape[0]),
                    "p95_full": _p95(np.linalg.norm(qc - qh @ qg, axis=(1, 2))
                                     / math.sqrt(model.d)),
                    "p95_plane": _p95(np.linalg.norm(pq[2] - pq[1] @ pq[0], axis=(1, 2)) / r2)}
    # decoder use of the plane: init states and one-step states of held-out turns, pooled
    # (centred, so the bias counts once)
    th = t[hold]
    st = states(model, _cycle(p["starts"], th.shape[0]), th[:, None, None]).reshape(-1, model.d)
    w = model.dec.weight.detach().double().numpy()
    cen = st - st.mean(0)
    full = float(np.sum((cen @ w.T) ** 2))
    off_p = np.eye(model.d) - m @ m.T
    off = float(np.sum((cen @ off_p @ w.T) ** 2))
    expl = 1.0 - off / full if full > 1e-12 else None  # can be negative
    geo = np.linalg.norm(off_p @ q[hold] @ m, axis=(1, 2)) / r2
    ev = np.linalg.eigvals(a[hold])
    freq = np.sort(np.abs(ev.imag), 1)[:, ::2] / np.maximum(2 * math.pi * t[hold, None], 1e-9)
    return {"solver": {k: v for k, v in sol.items() if k != "M"},
            "plane": fams, "law": law, "explained": expl, "explained_denominator": full,
            "geometric_leakage_p95": _p95(geo),
            "pair_freq_median": [float(x) for x in np.median(freq, 0)],
            "winding": "UNRESOLVED (val bands only)"}


def t1_decoded(model: Any, p: dict[str, np.ndarray]) -> dict[str, Any]:
    st = p["starts"]
    ns = st.shape[0]
    out: dict[str, Any] = {"d0": so2_err(st, predict(model, st, np.zeros((ns, 0, 1)))[0])}
    n = p["single_t"].shape[0]
    th = p["single_t"][n // 2:]
    s = _cycle(st, th.shape[0])
    out["val_single"] = so2_err(pre.so2_rotate(s, th), predict(model, s, th[:, None, None])[0])
    for fam in T1_FAMILIES:
        g, h = p[f"{fam}_g"], p[f"{fam}_h"]
        s = _cycle(st, g.shape[0])
        truth = pre.so2_rotate(s, g + h)
        y_seq = predict(model, s, np.stack([g, h], 1)[..., None])[0]
        y_cmp = predict(model, s, np.mod(g + h, 1.0)[:, None, None])[0]
        out[fam] = {"seq": so2_err(truth, y_seq), "comp": so2_err(truth, y_cmp),
                    "consistency": so2_err(y_seq, y_cmp)}
    f_, g_, h_ = (p[f"triple_{k}"] for k in ("f", "g", "h"))
    s = _cycle(st, f_.shape[0])
    truth = pre.so2_rotate(s, f_ + g_ + h_)
    y1 = predict(model, s, np.stack([f_, np.mod(h_ + g_, 1.0)], 1)[..., None])[0]
    y2 = predict(model, s, np.stack([np.mod(g_ + f_, 1.0), h_], 1)[..., None])[0]
    out["assoc_triple"] = {"seq": so2_err(truth, y1), "comp": so2_err(truth, y2),
                           "consistency": so2_err(y1, y2)}
    td = p["d64_t"][..., None]
    y64, seen = predict(model, st, td, steps=D64_STEPS)
    out["d64"] = {str(k): so2_err(pre.so2_rotate(st, p["d64_t"][:, :k].sum(1)), seen[k])
                  for k in D64_STEPS}
    s63 = pre.so2_rotate(st, p["d64_t"][:, :63].sum(1))
    out["d64_restart"] = so2_err(pre.so2_rotate(st, p["d64_t"].sum(1)),
                                 predict(model, s63, td[:, 63:64])[0])
    if getattr(model, "state_bits", 32) == 16:
        y32, _ = predict(model, st, td, fp32_shadow=True)
        out["fp32_shadow_d64"] = so2_err(pre.so2_rotate(st, p["d64_t"].sum(1)), y32)
        out["fp16_vs_fp32_d64"] = so2_err(y32, y64)
    ps = p["pair_starts"]
    out["pair_distance_d64"] = _pair_distance(predict(model, ps[:, 0], td)[0],
                                              predict(model, ps[:, 1], td)[0], ps, False)
    out["state_pair_drift_p95"] = _state_pair_drift(model, ps, td)
    return out


# ---------------------------------------------------------------- labels

def _finite(x: Any) -> bool:
    return x is not None and bool(np.isfinite(x))


def _families_ok(d: dict[str, Any], keys: tuple[str, ...], key: str = "p95") -> bool | None:
    """None if any required family is missing, unsupported or non-finite (insufficient evidence
    first); else whether every family is within TOL."""
    if set(d) != set(keys):
        return None
    vals = []
    for k in keys:
        v = d[k]
        if v.get("n", 0) < MIN_SUPPORT or not _finite(v.get(key)):
            return None
        vals.append(v[key])
    return all(x <= TOL for x in vals)


def operator_label(task: str, op: dict[str, Any], solver_ok: bool = True) -> str:
    """Insufficient evidence takes precedence over every threshold and the rank fallback."""
    sol = op.get("solver")
    if not solver_ok or not isinstance(sol, dict) or not _finite(sol.get("objective")):
        return "UNRESOLVED"
    if task == "T2_SU2":
        i_ok = _families_ok(op.get("intertwiner", {}), T2_INTERTWINER_KEYS)
        l_ok = _families_ok(op.get("law", {}), T2_LAW_KEYS)
        scal = [op.get("linearity_heldout"), op.get("bracket_resid")]
        if i_ok is None or l_ok is None or not all(_finite(x) for x in scal):
            return "UNRESOLVED"
        if sol.get("rank_deficient"):
            lb = op["intertwiner"]["val_single"].get("p95_lower_bound_any_M")
            return "OPERATOR_MISS" if _finite(lb) and lb > TOL else "UNRESOLVED"
        return "OPERATOR_MATCH" if i_ok and l_ok and max(scal) <= TOL else "OPERATOR_MISS"
    p_ok = _families_ok(op.get("plane", {}), T1_PLANE_KEYS)
    if (p_ok is None or not _finite(op.get("explained")) or sol.get("rank_deficient")
            or sol.get("nonidentifiable")):
        return "UNRESOLVED"
    return "PLANE_MATCH" if p_ok and op["explained"] >= EXPL_MIN else "PLANE_MISS"


def decoded_label(task: str, dec: dict[str, Any]) -> str:
    ceil = pre.TASK_CEILING_DEG[task]
    keys = T2_DECODED_KEYS if task == "T2_SU2" else T1_DECODED_KEYS
    if not set(keys) <= set(dec):
        raise ValueError(f"decoded record misses {sorted(set(keys) - set(dec))}")
    cells = [dec["d0"], dec["val_single"]]
    for k in keys[2:]:
        cells += [dec[k]["seq"], dec[k]["comp"]]
    ok = all(c["finite"] and c["zero_vec"] == 0.0 and c["p95_deg"] <= ceil for c in cells)
    return "DECODED_CORRECT" if ok else "DECODED_MISS"


def combined(task: str, op_l: str | None, dec_l: str) -> str:
    match = "OPERATOR_MATCH" if task == "T2_SU2" else "PLANE_MATCH"
    if op_l == match and dec_l == "DECODED_CORRECT":
        return "REPRESENTATION_EVIDENCE"
    if op_l == "UNRESOLVED":
        return "UNRESOLVED"
    return f"{op_l} / {dec_l}"


# ---------------------------------------------------------------- controls

def exact_t2(kind: str = "exact") -> mod.BaseEC7Arm:
    """L-orth T2 module with exact generators A(v) = sum v_i L(e_i) / 2 ('identity': A = 0),
    identity init/dec ('negated': dec = -I)."""
    spec = {k: v for k, v in SELECTED[("T2_SU2", "L-orth")].items() if k != "arch_id"}
    m = mod.build_ec7_model("L-orth", "T2_SU2", {"arch_id": "a1", **spec}, seed=INIT_SEED)
    lin = torch.nn.Linear(3, 6, bias=False)
    w = torch.zeros(6, 3)
    if kind != "identity":
        for i in range(3):
            w[:, i] = torch.as_tensor((E_L[i] / 2.0)[m._triu_r, m._triu_c], dtype=torch.float32)
    lin.weight.data = w
    m.op_enc = lin
    with torch.no_grad():
        m.init_enc.weight.copy_(torch.eye(4))
        m.init_enc.bias.zero_()
        m.dec.weight.copy_(-torch.eye(4) if kind == "negated" else torch.eye(4))
        m.dec.bias.zero_()
    return m.eval()


def exact_t1() -> mod.BaseEC7Arm:
    """L-orth T1 a3 module (fp16 state) rotating the first plane by 2 pi t."""
    m = mod.build_ec7_model("L-orth", "T1_SO2", dict(SELECTED[("T1_SO2", "L-orth")]),
                            seed=INIT_SEED)
    lin = torch.nn.Linear(1, 28, bias=False)
    w = torch.zeros(28, 1)
    w[list(zip(m._triu_r, m._triu_c)).index((0, 1)), 0] = -2 * math.pi
    lin.weight.data = w
    m.op_enc = lin
    with torch.no_grad():
        for lay in (m.init_enc, m.dec):
            lay.weight.zero_()
            lay.bias.zero_()
        m.init_enc.weight[:2, :2] = torch.eye(2)
        m.dec.weight[:2, :2] = torch.eye(2)
    return m.eval()


CONTROL_KEYS = ("T2_exact", "T2_identity", "T2_negated", "T1_exact")
T2_IDENTITY_VALUED = ("d0", "inverse")  # truth equals the start: the identity map is right there


def _entries(task: str, dec: dict[str, Any]) -> dict[str, dict[str, Any]]:
    keys = T2_DECODED_KEYS if task == "T2_SU2" else T1_DECODED_KEYS
    out = {"d0": dec["d0"], "val_single": dec["val_single"]}
    for k in keys[2:]:
        out[f"{k}.seq"], out[f"{k}.comp"] = dec[k]["seq"], dec[k]["comp"]
    return out


def control_expectation(kind: str, op: dict[str, Any], dec: dict[str, Any]) -> dict[str, Any]:
    """Registered per-entry expectations for one control (separate from scientific thresholds)."""
    task = "T1_SO2" if kind == "T1_exact" else "T2_SU2"
    ceil = pre.TASK_CEILING_DEG[task]
    ent = _entries(task, dec)
    fin = {k: bool(v["finite"]) and v["zero_vec"] == 0.0 for k, v in ent.items()}
    checks: dict[str, bool] = {"finite_nonzero": all(fin.values())}
    if not checks["finite_nonzero"]:
        return {"pass": False, "checks": checks}
    ol = operator_label(task, op)
    if kind in ("T2_exact", "T1_exact"):
        checks["operator"] = ol == ("OPERATOR_MATCH" if task == "T2_SU2" else "PLANE_MATCH")
        checks["every_entry_correct"] = all(v["p95_deg"] <= ceil for v in ent.values())
    elif kind == "T2_negated":
        checks["operator"] = ol == "OPERATOR_MATCH"
        checks["every_entry_near_180"] = all(v["p95_deg"] >= 179.0 for v in ent.values())
        checks["distances_preserved"] = dec["pair_distance_d64"]["p95_abs_err_deg"] < 0.5
    else:  # T2_identity
        checks["laws_hold"] = all(_finite(v["p95"]) and v["p95"] <= TOL
                                  for v in op["law"].values())
        checks["intertwiner_fails"] = op["intertwiner"]["val_single"]["p95"] > TOL
        checks["operator"] = ol == "OPERATOR_MISS"
        triv = {k for k in ent if k.split(".")[0] in T2_IDENTITY_VALUED}
        checks["identity_valued_correct"] = all(ent[k]["p95_deg"] <= ceil for k in triv)
        checks["nontrivial_fail"] = all(v["p95_deg"] > ceil for k, v in ent.items()
                                        if k not in triv)
    return {"pass": all(checks.values()), "checks": checks}


def controls_pass(controls: dict[str, Any]) -> bool:
    return set(controls) == set(CONTROL_KEYS) and all(c["pass"] is True
                                                      for c in controls.values())


def run_controls(panels: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """The registered controls on the same panel; any failed expectation suppresses labels."""
    out: dict[str, Any] = {}
    p2, p1 = panels["T2_SU2"], panels["T1_SO2"]
    for kind in ("exact", "identity", "negated"):
        m = exact_t2(kind)
        op, dec = t2_operator(m, p2), t2_decoded(m, p2)
        out[f"T2_{kind}"] = {**control_expectation(f"T2_{kind}", op, dec),
                             "operator": op, "decoded": dec}
    m = exact_t1()
    op, dec = t1_operator(m, p1), t1_decoded(m, p1)
    out["T1_exact"] = {**control_expectation("T1_exact", op, dec), "operator": op,
                       "decoded": dec}
    return out


def solver_selftest() -> bool:
    """Recovery on known conjugated operators (smoke stream only), before any panel draw."""
    rng = np.random.default_rng([SMOKE_SEED, 9])
    ok = True
    for det in (1.0, -1.0):
        mq, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        if np.sign(np.linalg.det(mq)) != det:
            mq[:, 0] = -mq[:, 0]
        ls = left_matrix(pre.sample_haar_su2(rng, (64,)))
        qs = mq @ ls @ mq.T
        sol = solve_intertwiner(qs, ls)
        ok &= bool(np.max(resid(qs, ls, sol["M"], 2.0)) < 1e-9 and not sol["nonidentifiable"])
    basis, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    t = rng.uniform(0, 1, 64)
    q = np.zeros((64, 8, 8))
    for k, b in enumerate((rot2(2 * math.pi * t), rot2(1.3 * t), rot2(0.4 * t),
                           np.tile(np.eye(2), (64, 1, 1)))):
        q[:, 2 * k:2 * k + 2, 2 * k:2 * k + 2] = b
    q = basis @ q @ basis.T
    sol = solve_intertwiner(q, rot2(2 * math.pi * t))
    ok &= bool(np.max(resid(q, rot2(2 * math.pi * t), sol["M"], math.sqrt(2))) < 1e-9)
    return bool(ok)


def clean_json(obj: Any, path: str = "", bad: list[str] | None = None) -> Any:
    """Non-finite floats become null; their paths are listed under `nonfinite_fields`."""
    if isinstance(obj, dict):
        return {k: clean_json(v, f"{path}/{k}", bad) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v, f"{path}/{i}", bad) for i, v in enumerate(obj)]
    if isinstance(obj, (float, np.floating)):
        if not np.isfinite(obj):
            if bad is not None:
                bad.append(path)
            return None
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def stage1_v2_pass(task: str) -> list[bool]:
    """Stage 1 absolute V2 composition pass per deciding seed for L-orth (from the cont file)."""
    cont = json.loads((PUB / CONT[task]).read_text())
    key = "v2_SU2" if task == "T2_SU2" else "v2"
    ceil = pre.TASK_CEILING_DEG[task]
    out = []
    for ev in cont["deciding"]["L-orth"]["seed_evals"]:
        ok = True
        for sub in ev[key].values():
            for c in sub.values():
                if c.get("nonfinite_detected") or c["zero_vec_seq"] or c["zero_vec_comp"] or max(
                        c["p95_truth_seq"], c["p95_truth_comp"], c["p95_law_consist"]) > ceil:
                    ok = False
        out.append(ok)
    return out


# ---------------------------------------------------------------- run

_STATUS = {tok: re.compile(rf"\b{tok}\b") for tok in ("RESERVED", "DRAWN")}


def _exposure_ok(text: str, seed: int, log: Path) -> None:
    lines = [ln for ln in text.splitlines() if re.search(rf"\b{seed}\b", ln)]
    if not any(_STATUS["RESERVED"].search(ln) for ln in lines):
        raise ValueError(f"seed {seed} is not reserved in {log}")
    if any(_STATUS["DRAWN"].search(ln) for ln in lines):
        raise ValueError(f"seed {seed} was already drawn per {log}")


LABEL_FIELDS = ("decoded_label", "operator_label", "label", "note")


def label_cell(cell: dict[str, Any], v2_pass: bool | None, controls_ok: bool) -> dict[str, Any]:
    """Attach labels and notes; with failed controls none are attached (raw metrics stay)."""
    for k in LABEL_FIELDS:
        cell.pop(k, None)
    if not controls_ok:
        cell["labels_suppressed"] = "controls failed"
        return cell
    task = cell["task"]
    cell["decoded_label"] = decoded_label(task, cell["decoded"])
    if "operator" in cell:
        op = cell["operator"]
        cell["operator_label"] = operator_label(task, op)
        cell["label"] = combined(task, cell["operator_label"], cell["decoded_label"])
        miss = "OPERATOR_MISS" if task == "T2_SU2" else "PLANE_MISS"
        if v2_pass and cell["operator_label"] == miss:
            fam = op["intertwiner"] if task == "T2_SU2" else op["plane"]
            keys = T2_INTERTWINER_KEYS if task == "T2_SU2" else T1_PLANE_KEYS
            what = "operator" if _families_ok(fam, keys) else "intertwiner"
            cell["note"] = f"V2 pass / {what} threshold missed"
    return cell


def audit(pins: dict[str, Any], panels: dict[str, dict[str, np.ndarray]],
          controls_ok: bool = True) -> dict[str, Any]:
    """Per-checkpoint records; labels, notes and console verdicts only when every control
    passed."""
    cells: dict[str, Any] = {}
    for task in TASKS:
        p = panels[task]
        v2 = stage1_v2_pass(task)
        for arm in ARMS:
            a = pins[task]["arms"][arm]
            for i, sd in enumerate(FIT_SEEDS):
                ck = a["checkpoints"][sd]
                model = load(Path(ck["path"]), arm, task, a["arch_id"], a["spec"])
                cell: dict[str, Any] = {
                    "task": task, "arm": arm, "seed": sd, "ckpt_sha256": ck["sha256"],
                    "decoded": (t2_decoded if task == "T2_SU2" else t1_decoded)(model, p)}
                if arm == "L-orth":
                    cell["operator"] = (t2_operator if task == "T2_SU2" else t1_operator)(model, p)
                    cell["stage1_v2_pass"] = v2[i]
                label_cell(cell, v2[i] if arm == "L-orth" else None, controls_ok)
                cells[f"{task}_{arm}_{sd}"] = cell
                shown = cell.get("label", cell.get("decoded_label", "SUPPRESSED"))
                print(f"{task} {arm} {sd} {shown}", flush=True)
    counts: dict[str, dict[str, int]] = {}
    if controls_ok:
        for c in cells.values():
            if c["arm"] == "L-orth":
                counts.setdefault(c["task"], {}).setdefault(c["label"], 0)
                counts[c["task"]][c["label"]] += 1
    return {"cells": cells, "label_counts": counts}


def run(out: Path, *, exposure_log: Path | None = None, smoke: bool = False) -> dict[str, Any]:
    if out.exists() or not out.parent.is_dir():
        raise ValueError(f"{out} exists or its parent is missing")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pins = {t: pinned_inputs(t) for t in TASKS}  # every pin before any draw
    if not solver_selftest():
        raise RuntimeError("intertwiner solver self-test failed; nothing drawn")
    seed = SMOKE_SEED if smoke else PANEL_SEED
    if not smoke:
        if exposure_log is None or not exposure_log.is_file():
            raise ValueError("exposure log required")
        _exposure_ok(exposure_log.read_text(), seed, exposure_log)
        with open(exposure_log, "r+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                _exposure_ok(fh.read(), seed, exposure_log)
                with open(out, "x") as fo:
                    fo.write("")
                fh.seek(0, 2)
                fh.write(f"- {time.strftime('%Y-%m-%d %H:%M')} {seed} DRAWN once by "
                         f"slrn/i035o.py (source sha256 {_sha(Path(__file__))[:16]}) -> {out}\n")
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    panels = {"T2_SU2": build_panel_t2(seed), "T1_SO2": build_panel_t1(seed)}
    fps = {t: {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
               for k, v in sorted(p.items())} for t, p in panels.items()}
    controls = run_controls(panels)
    controls_ok = controls_pass(controls)
    res = audit(pins, panels, controls_ok)
    rep = {"schema": SCHEMA, "mode": "smoke" if smoke else "formal", "seed": seed, "split": "val",
           "n": N, "n_start": N_START, "tol": TOL, "explained_min": EXPL_MIN,
           "min_support": MIN_SUPPORT, "init_seed": INIT_SEED,
           "manifests": {t: pins[t]["manifest_sha256"] for t in TASKS},
           "source_sha256": _sha(Path(__file__)), "draw_fingerprints_sha256": fps,
           "controls": controls, "controls_ok": controls_ok, **res}
    bad: list[str] = []
    rep = clean_json(rep, "", bad)
    rep["nonfinite_fields"] = bad
    out.write_text(json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exposure-log", type=Path)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    rep = run(a.out, exposure_log=a.exposure_log, smoke=a.smoke)
    print(json.dumps({"mode": rep["mode"], "label_counts": rep["label_counts"]}))


if __name__ == "__main__":
    main()
