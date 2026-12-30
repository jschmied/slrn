"""Isolated runner, calibrator, projector, and verifier for I-035s (X5 Screen).

Independently registered post-Stage-1 equal-capacity mechanism screen (#6615,
#6618, #6619, #6620) on `T2_SU2` (`C_mid <= 16,384 B`, `V_val` only):
- Stratum 1 (primary 4-way 128-bit persistent-state screen):
  (a) `R/a1` (5,132 B, 128b), (b) `L-bil-n/a1` (7,184 B, 128b),
  (c) `U/a1` (7,072 B, 128b), (d) `D-best/s128` (15,884 B, 128b packed 16 B).
- Stratum 2 (optional separate two-way 24-bit precision control, NEVER pooled
  with Stratum 1): `R-q/a2` (10,764 B, 24b) vs `D-best/a2` (15,824 B, 24b
  packed 3 B).

ZERO edits to `slrn/ec7_models.py`, `slrn/ec7_preflight.py`, or `slrn/ec7_run.py`
so registered `I-035` source hashes stay bit-identical.
ZERO access to `I-035` seeds (`891700`, `891701-08`, `891791-92`) or `V_test`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any

import numpy as np
import torch

from . import ec7_models as mod
from . import ec7_preflight as pre
from . import ec7_run as ec7

# ---------------------------------------------------------------------------
# Locked I-035s constants (independent of registered I-035)
# ---------------------------------------------------------------------------

SCHEMA_MANIFEST = "slrn.ec7s.manifest.v1"
SCHEMA_CALIB = "slrn.ec7s.calibrate_cpu.v1"
SCHEMA_PROJECT = "slrn.ec7s.project.v1"
SCHEMA_CELL = "slrn.ec7s.cell.v1"

MANIFEST_KEYS = frozenset(
    {
        "schema",
        "task",
        "cap",
        "eval_split",
        "smoke",
        "device",
        "seeds",
        "include_24b_control",
        "stage1_report_sha256",
        "stage1_rationale",
        "run_config",
        "primary_128b_slots",
        "control_24b_slots",
        "spec_hashes",
        "code_hashes",
        "file_sha256",
        "decisions_128b",
        "decisions_24b_control",
        "elapsed_s",
    }
)

CELL_KEYS = frozenset(
    {
        "schema",
        "slot",
        "class_label",
        "arm",
        "arch_id",
        "cap",
        "task",
        "spec",
        "seed",
        "eval_split",
        "ckpt_file",
        "ckpt_sha256",
        "train_meta",
        "eval",
        "packing_verification",
        "d_diagnostics",
    }
)

TASK = "T2_SU2"
CAP = "C_mid"
EVAL_SPLIT = "val"

SCREEN_SEEDS: tuple[int, ...] = (891775, 891776)
CALIB_SEED: int = 891783
PROJECT_SEED: int = 891784
SMOKE_SEEDS: tuple[int, ...] = (891785, 891786)
RETIRED_EXPOSED_SCREEN_SEEDS: tuple[int, ...] = (891771, 891772)
FORBIDDEN_I035_SEEDS: frozenset[int] = frozenset(
    {pre.Z8_CANONICAL_SEED, *pre.DECIDING_SEEDS, *pre.VAL_SEEDS}
)
FORBIDDEN_FORMAL_SEEDS: frozenset[int] = FORBIDDEN_I035_SEEDS | frozenset(
    RETIRED_EXPOSED_SCREEN_SEEDS + (CALIB_SEED, PROJECT_SEED) + SMOKE_SEEDS
)
SCREEN_SEED_SET: frozenset[int] = frozenset(SCREEN_SEEDS)

LR_LOCKED = 1e-3
TRAIN_STEPS_FULL = ec7.TRAIN_STEPS_FULL  # 10,000
BATCH_SIZE_FULL = ec7.BATCH_SIZE  # 128
N_EVAL_FULL = 2048
N_V2_CTRL_FULL = 512

SMOKE_TRAIN_STEPS = 40
SMOKE_BATCH_SIZE = 32
SMOKE_N_EVAL = 64
SMOKE_N_V2_CTRL = 32

COMPOSITION_P95_MAX_DEG = 10.0
SEEN_D4_COMPETENCE_MAX_DEG = 25.0
SEPARATION_MIN_DELTA_DEG = 5.0

V2_SUBSETS_T2: tuple[str, ...] = (
    "main",
    "identity",
    "inverse",
    "neg_inverse",
    "order_sensitive",
    "same_axis",
)
V2_SUFFIX_DEPTHS: tuple[int, ...] = tuple(int(k) for k in pre.V2_SUFFIX_DEPTHS)
D_DIAG_DEPTHS: tuple[int, ...] = (0, 1, 4, 16, 64)

D_BEST_S128_SPEC: dict[str, Any] = {
    "arch_id": "s128",
    "m": 128,
    "K": 2,
    "e_dim": 1,
    "h_init": 8,
    "h_op": 12,
    "e_op": 8,
    "h_tr": 7,
}


def _lookup_cmid_t2_spec(arm: str, arch_id: str) -> dict[str, Any]:
    """Fetch exact unmodified C_mid T2_SU2 arch spec from ec7_preflight."""
    for rec in pre.audit_t1_t2_grids()["records"]:
        if rec["task"] == TASK and rec["cap"] == CAP and rec["arm"] == arm:
            if rec["arch_id"] == arch_id:
                return dict(rec["spec"])
    raise ValueError(f"Missing locked C_mid T2_SU2 spec for {arm}/{arch_id}")


def get_primary_128b_specs() -> tuple[dict[str, Any], ...]:
    """Locked Stratum 1 (primary 4-way 128-bit screen) entries."""
    return (
        {
            "slot": "R_a1",
            "class_label": "(a) hard-coded algebraic composition",
            "arm": "R",
            "arch_id": "a1",
            "spec": _lookup_cmid_t2_spec("R", "a1"),
            "expected_bytes": 5132,
            "expected_bits": 128,
            "packed_bytes": None,
        },
        {
            "slot": "L-bil-n_a1",
            "class_label": "(b) learned geometric composition",
            "arm": "L-bil-n",
            "arch_id": "a1",
            "spec": _lookup_cmid_t2_spec("L-bil-n", "a1"),
            "expected_bytes": 7184,
            "expected_bits": 128,
            "packed_bytes": None,
        },
        {
            "slot": "U_a1",
            "class_label": "(c) learned unconstrained recurrence",
            "arm": "U",
            "arch_id": "a1",
            "spec": _lookup_cmid_t2_spec("U", "a1"),
            "expected_bytes": 7072,
            "expected_bits": 128,
            "packed_bytes": None,
        },
        {
            "slot": "D-best_s128",
            "class_label": "(d) hard discrete execution",
            "arm": "D-best",
            "arch_id": "s128",
            "spec": dict(D_BEST_S128_SPEC),
            "expected_bytes": 15884,
            "expected_bits": 128,
            "packed_bytes": 16,
        },
    )


def get_control_24b_specs() -> tuple[dict[str, Any], ...]:
    """Locked Stratum 2 (separate optional two-way 24-bit precision control)."""
    return (
        {
            "slot": "R-q_a2",
            "class_label": "(a-24b) quantized hard-coded algebraic composition",
            "arm": "R-q",
            "arch_id": "a2",
            "spec": _lookup_cmid_t2_spec("R-q", "a2"),
            "expected_bytes": 10764,
            "expected_bits": 24,
            "packed_bytes": None,
        },
        {
            "slot": "D-best_a2",
            "class_label": "(d-24b) hard discrete execution (24b)",
            "arm": "D-best",
            "arch_id": "a2",
            "spec": _lookup_cmid_t2_spec("D-best", "a2"),
            "expected_bytes": 15824,
            "expected_bits": 24,
            "packed_bytes": 3,
        },
    )


def _code_hashes() -> dict[str, str]:
    """SHA-256 of all 4 runner/model/preflight files (proving zero I-035 edits)."""
    base = Path(__file__).resolve().parent
    return {
        "ec7_models.py": ec7._sha256_file(base / "ec7_models.py"),
        "ec7_preflight.py": ec7._sha256_file(base / "ec7_preflight.py"),
        "ec7_run.py": ec7._sha256_file(base / "ec7_run.py"),
        "ec7s_run.py": ec7._sha256_file(base / "ec7s_run.py"),
    }


def _canonical_json_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _spec_hashes(entries: tuple[dict[str, Any], ...]) -> dict[str, str]:
    return {
        e["slot"]: _canonical_json_sha256(
            {
                "arm": e["arm"],
                "arch_id": e["arch_id"],
                "cap": CAP,
                "task": TASK,
                "spec": e["spec"],
                "expected_bytes": e["expected_bytes"],
                "expected_bits": e["expected_bits"],
                "packed_bytes": e["packed_bytes"],
            }
        )
        for e in entries
    }


def _validate_screen_seeds(
    seeds: tuple[int, ...] | list[int], *, smoke: bool = False
) -> tuple[int, ...]:
    out: list[int] = []
    for s in seeds:
        if isinstance(s, bool) or not isinstance(s, int):
            raise ValueError(f"Seed must be strict int, got {s!r}")
        if s in FORBIDDEN_I035_SEEDS:
            raise ValueError(f"Refusing I-035 reserved seed {s} in I-035s screen")
        if s in RETIRED_EXPOSED_SCREEN_SEEDS:
            raise ValueError(f"Refusing retired exposed seed {s} in I-035s screen")
        if smoke and s in SCREEN_SEED_SET:
            raise ValueError(f"Smoke mode forbids formal reserved screen seed {s}")
        out.append(int(s))
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate screening seeds: {out}")
    expected = SMOKE_SEEDS if smoke else SCREEN_SEEDS
    if tuple(out) != expected:
        raise ValueError(
            f"I-035s (smoke={smoke}) requires exact locked seeds {expected}, got {tuple(out)}"
        )
    return tuple(out)


def _validate_formal_provenance(
    stage1_report_sha256: str | None,
    stage1_rationale: str | None,
    *,
    smoke: bool,
) -> None:
    """Enforce mandatory Stage 1 digest & nonblank rationale on formal runs/verify (#6644)."""
    if stage1_report_sha256 is not None and not _is_64hex(stage1_report_sha256):
        raise ValueError("stage1_report_sha256 must be a 64-char lowercase hex SHA-256")
    if stage1_rationale is not None and not isinstance(stage1_rationale, str):
        raise ValueError("stage1_rationale must be str or null")
    if not smoke:
        if stage1_report_sha256 is None:
            raise ValueError(
                "Formal I-035s requires --stage1-report-sha256 (64-char hex) before any draw"
            )
        if stage1_rationale is None or not stage1_rationale.strip():
            raise ValueError(
                "Formal I-035s requires a non-blank --stage1-rationale before any draw"
            )


def _load_and_check_ckpt_i035s(
    ckpt_path: Path,
    arm: str,
    arch_id: str,
    spec: dict[str, Any],
    device: str,
    *,
    init_seed: int,
    expect_nonfinite_params: bool = False,
) -> mod.BaseEC7Arm:
    """Local guarded reload using explicit disjoint init_seed (never I-035's 891701, #6642)."""
    if init_seed in FORBIDDEN_I035_SEEDS or init_seed in RETIRED_EXPOSED_SCREEN_SEEDS:
        raise ValueError(f"Refusing forbidden init_seed={init_seed} in checkpoint reload")
    res_meta = pre.compute_arm_resources(arm, CAP, TASK, arch_id, spec)
    model = mod.build_ec7_model(arm, TASK, spec, seed=int(init_seed)).to(device)
    if mod.model_param_count(model) != res_meta.param_count:
        raise ValueError(f"Reload param count mismatch for {ckpt_path}")
    if mod.model_storage_bytes(model) != res_meta.model_bytes:
        raise ValueError(f"Reload byte count mismatch for {ckpt_path}")
    ref_sd = model.state_dict()
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(sd, dict):
        raise ValueError(f"Checkpoint {ckpt_path} did not deserialize to state_dict")
    if set(sd.keys()) != set(ref_sd.keys()):
        raise ValueError(f"Checkpoint state_dict keys mismatch in {ckpt_path}")
    # Validate the serialized payload BEFORE load_state_dict, which silently casts dtypes (#6658).
    raw_elems = 0
    raw_bytes = 0
    has_nonfinite = False
    for k, ref_t in ref_sd.items():
        ser_t = sd[k]
        if not torch.is_tensor(ser_t):
            raise ValueError(f"Checkpoint entry {k!r} is not a tensor in {ckpt_path}")
        if ser_t.layout != torch.strided or ser_t.is_sparse:
            raise ValueError(f"Checkpoint tensor {k!r} has non-strided layout in {ckpt_path}")
        if tuple(ser_t.shape) != tuple(ref_t.shape):
            raise ValueError(
                f"Checkpoint tensor {k!r} shape {tuple(ser_t.shape)} != {tuple(ref_t.shape)}"
            )
        if ser_t.dtype != ref_t.dtype:
            raise ValueError(
                f"Checkpoint tensor {k!r} dtype {ser_t.dtype} != expected {ref_t.dtype}"
            )
        if not bool(torch.isfinite(ser_t).all().item()):
            has_nonfinite = True
        raw_elems += int(ser_t.numel())
        raw_bytes += int(ser_t.numel() * ser_t.element_size())
    if expect_nonfinite_params and not has_nonfinite:
        raise ValueError(f"Checkpoint {ckpt_path} expected non-finite params but all are finite")
    if (not expect_nonfinite_params) and has_nonfinite:
        raise ValueError(f"Checkpoint {ckpt_path} contains unexpected non-finite parameters")
    if raw_elems != res_meta.param_count:
        raise ValueError(
            f"Serialized checkpoint elem count {raw_elems} != expected {res_meta.param_count}"
        )
    if raw_bytes != res_meta.model_bytes:
        raise ValueError(
            f"Serialized checkpoint byte count {raw_bytes} != expected {res_meta.model_bytes}"
        )
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model


def _validate_eval_split(eval_split: str) -> None:
    if eval_split != EVAL_SPLIT:
        raise ValueError(
            f"I-035s forbids eval_split={eval_split!r}; strictly restricted to {EVAL_SPLIT!r}"
        )


def _is_64hex(val: Any) -> bool:
    return isinstance(val, str) and len(val) == 64 and all(c in "0123456789abcdef" for c in val)


# ---------------------------------------------------------------------------
# Physical byte-packing round-trips for D-best (16 B for s128, 3 B for a2)
# ---------------------------------------------------------------------------


def pack_binary_128_state(state: torch.Tensor) -> np.ndarray:
    """Pack hard binary {-1, +1}^128 state tensor into exact (B, 16) uint8 bytes."""
    if state.ndim != 2 or state.shape[1] != 128:
        raise ValueError(f"Expected (B, 128) binary state, got {tuple(state.shape)}")
    arr = state.detach().cpu().numpy()
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite value in binary 128-bit state")
    if not np.all((arr == -1.0) | (arr == 1.0)):
        raise ValueError("Soft or non-binary value detected in D-best/s128 state")
    bits = (arr > 0.0).astype(np.uint8)
    packed = np.packbits(bits, axis=-1, bitorder="big")
    if packed.shape != (arr.shape[0], 16) or packed.dtype != np.uint8:
        raise RuntimeError(f"Unexpected packed shape/dtype: {packed.shape}/{packed.dtype}")
    return packed


def unpack_binary_128_state(
    packed: np.ndarray, *, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Unpack exact (B, 16) uint8 bytes back into fresh {-1.0, +1.0} tensor."""
    if packed.ndim != 2 or packed.shape[1] != 16 or packed.dtype != np.uint8:
        raise ValueError(f"Expected (B, 16) uint8 packed bytes, got {packed.shape}/{packed.dtype}")
    bits = np.unpackbits(packed, axis=-1, bitorder="big")
    vals = np.where(bits == 1, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(vals).to(device=device, dtype=dtype)


def pack_octal_24_state(state: torch.Tensor) -> np.ndarray:
    """Pack hard one-hot (B, 8, 8) octal state into exact (B, 3) uint8 bytes (24 bits)."""
    if state.ndim != 3 or state.shape[1:] != (8, 8):
        raise ValueError(f"Expected (B, 8, 8) octal one-hot state, got {tuple(state.shape)}")
    arr = state.detach().cpu().numpy()
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite value in octal 24-bit state")
    if not np.all((arr == 0.0) | (arr == 1.0)):
        raise ValueError("Soft or non-binary value detected in D-best/a2 one-hot state")
    if not np.all(arr.sum(axis=-1) == 1.0):
        raise ValueError("Invalid one-hot row sum in D-best/a2 state")
    idx = arr.argmax(axis=-1).astype(np.uint32)  # (B, 8) in 0..7
    packed_u32 = np.zeros(arr.shape[0], dtype=np.uint32)
    for slot_i in range(8):
        packed_u32 |= (idx[:, slot_i] & np.uint32(7)) << np.uint32(3 * slot_i)
    b0 = (packed_u32 & np.uint32(0xFF)).astype(np.uint8)
    b1 = ((packed_u32 >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    b2 = ((packed_u32 >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    return np.stack([b0, b1, b2], axis=-1)


def unpack_octal_24_state(
    packed: np.ndarray, *, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Unpack exact (B, 3) uint8 bytes back into fresh (B, 8, 8) one-hot tensor."""
    if packed.ndim != 2 or packed.shape[1] != 3 or packed.dtype != np.uint8:
        raise ValueError(f"Expected (B, 3) uint8 packed bytes, got {packed.shape}/{packed.dtype}")
    u = (
        packed[:, 0].astype(np.uint32)
        | (packed[:, 1].astype(np.uint32) << np.uint32(8))
        | (packed[:, 2].astype(np.uint32) << np.uint32(16))
    )
    bsz = packed.shape[0]
    out = np.zeros((bsz, 8, 8), dtype=np.float32)
    rows = np.arange(bsz)
    for slot_i in range(8):
        sym = ((u >> np.uint32(3 * slot_i)) & np.uint32(7)).astype(np.int64)
        out[rows, slot_i, sym] = 1.0
    return torch.from_numpy(out).to(device=device, dtype=dtype)


class PackedDiscreteRolloutWrapper(mod.BaseEC7Arm):
    """Enforces physical byte-packing (16 B or 3 B) at init and EVERY step (#6615).

    Soft floating-point state tensors are discarded immediately after packing;
    downstream steps and decoding receive ONLY freshly unpacked discrete states.
    Caveat (#6644): lossless 16 B / 3 B round-trips prove exact logical
    persistent-state capacity (128b / 24b), while intermediate step compute
    operates on expanded fp32 tensors between calls.
    """

    def __init__(self, inner: mod.DiscreteCodeArm) -> None:
        super().__init__()
        if not isinstance(inner, mod.DiscreteCodeArm) or inner.arm != "D-best":
            raise TypeError("PackedDiscreteRolloutWrapper requires a D-best DiscreteCodeArm")
        self.inner = inner
        if inner.is_binary_hard and inner.m == 128 and inner.k == 2:
            self.mode = "binary_128"
            self.packed_bytes_per_stream = 16
        elif (not inner.is_binary_hard) and inner.m == 8 and inner.k == 8:
            self.mode = "octal_24"
            self.packed_bytes_per_stream = 3
        else:
            raise ValueError(
                f"Unsupported D-best layout for physical byte packing: m={inner.m}, K={inner.k}"
            )
        self.init_roundtrips = 0
        self.step_roundtrips = 0

    def _roundtrip(self, state: torch.Tensor) -> tuple[torch.Tensor, np.ndarray]:
        dev = state.device
        dt = state.dtype
        if not torch.isfinite(state).all():
            # Preserve non-finite propagation so non-finite guards catch it cleanly.
            return state, np.empty((state.shape[0], 0), dtype=np.uint8)
        if self.mode == "binary_128":
            packed = pack_binary_128_state(state)
            unpacked = unpack_binary_128_state(packed, device=dev, dtype=dt)
        else:
            packed = pack_octal_24_state(state)
            unpacked = unpack_octal_24_state(packed, device=dev, dtype=dt)
        if not torch.equal(unpacked, state):
            raise RuntimeError("Packed byte round-trip altered D-best discrete state")
        return unpacked, packed

    def encode_init(self, s0: torch.Tensor) -> torch.Tensor:
        raw = self.inner.encode_init(s0)
        unpacked, _ = self._roundtrip(raw)
        del raw
        self.init_roundtrips += int(s0.shape[0])
        return unpacked

    def step_state(self, state: torch.Tensor, op: torch.Tensor) -> torch.Tensor:
        raw = self.inner.step_state(state, op)
        unpacked, _ = self._roundtrip(raw)
        del raw
        self.step_roundtrips += int(state.shape[0])
        return unpacked

    def decode_state(self, state: torch.Tensor) -> torch.Tensor:
        if torch.isfinite(state).all():
            # Re-verify decoder only ever sees exact hard discrete values.
            if self.mode == "binary_128":
                _ = pack_binary_128_state(state)
            else:
                _ = pack_octal_24_state(state)
        return self.inner.decode_state(state)

    def pack_state_bytes(self, state: torch.Tensor) -> np.ndarray:
        if self.mode == "binary_128":
            return pack_binary_128_state(state)
        return pack_octal_24_state(state)


# ---------------------------------------------------------------------------
# D-best code utilization, collision, and init-reconstruction diagnostics
# ---------------------------------------------------------------------------


def _per_bit_stats(packed: np.ndarray, total_bits: int) -> dict[str, Any]:
    bits = np.unpackbits(packed, axis=-1, bitorder="big").astype(np.float64)
    p1 = bits.mean(axis=0)
    active = int(np.sum((p1 > 0.01) & (p1 < 0.99)))
    p_clip = np.clip(p1, 1e-12, 1.0 - 1e-12)
    ent = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
    ent = np.where((p1 <= 0.0) | (p1 >= 1.0), 0.0, ent)
    return {
        "total_bits": int(total_bits),
        "n_active_bits": active,
        "active_bit_frac": round(float(active) / float(total_bits), 6),
        "mean_bit_entropy_bits": round(float(ent.mean()), 6),
        "min_bit_ones_frac": round(float(p1.min()), 6),
        "max_bit_ones_frac": round(float(p1.max()), 6),
    }


def _binary_code_stats(packed: np.ndarray) -> dict[str, Any]:
    n = int(packed.shape[0])
    unique_rows = len({row.tobytes() for row in packed})
    collisions = n - unique_rows
    return {
        "n_samples": n,
        "n_unique_codes": int(unique_rows),
        "collision_count": int(collisions),
        "collision_rate": round(float(collisions) / max(n, 1), 6),
        **_per_bit_stats(packed, 128),
    }


def _octal_code_stats(packed: np.ndarray) -> dict[str, Any]:
    n = int(packed.shape[0])
    unique_rows = len({row.tobytes() for row in packed})
    collisions = n - unique_rows
    u = (
        packed[:, 0].astype(np.uint32)
        | (packed[:, 1].astype(np.uint32) << np.uint32(8))
        | (packed[:, 2].astype(np.uint32) << np.uint32(16))
    )
    ents: list[float] = []
    uniq_syms: list[int] = []
    active_slots = 0
    for slot_i in range(8):
        syms = ((u >> np.uint32(3 * slot_i)) & np.uint32(7)).astype(np.int64)
        counts = np.bincount(syms, minlength=8).astype(np.float64)
        probs = counts / max(n, 1)
        nz = probs[probs > 0.0]
        ents.append(float(-(nz * np.log2(nz)).sum()))
        u_s = int(np.sum(counts > 0))
        uniq_syms.append(u_s)
        if u_s > 1:
            active_slots += 1
    return {
        "n_samples": n,
        "n_unique_codes": int(unique_rows),
        "collision_count": int(collisions),
        "collision_rate": round(float(collisions) / max(n, 1), 6),
        "n_active_slots": int(active_slots),
        "mean_unique_symbols_per_slot": round(float(np.mean(uniq_syms)), 6),
        "mean_slot_entropy_bits": round(float(np.mean(ents)), 6),
        **_per_bit_stats(packed, 24),
    }


def evaluate_d_diagnostics(
    model: mod.DiscreteCodeArm,
    seed: int,
    *,
    device: str = "cpu",
    n_eval: int = N_EVAL_FULL,
) -> dict[str, Any]:
    """Log D-best physical packing, init reconstruction, code utilization, and collisions."""
    wrapper = PackedDiscreteRolloutWrapper(model)
    wrapper.eval()
    dev = torch.device(device)

    rng = np.random.default_rng(int(seed) * 257 + 9103)
    q0 = pre.sample_haar_su2(rng, (n_eval,))
    v_ops, _ = pre.sample_t2_ops(rng, EVAL_SPLIT, (n_eval, 64))

    init_preds: list[np.ndarray] = []
    packed_by_depth: dict[int, list[np.ndarray]] = {d: [] for d in D_DIAG_DEPTHS}
    any_nf = False

    bsz = 512
    with torch.no_grad():
        for start in range(0, n_eval, bsz):
            end = min(start + bsz, n_eval)
            s0_t = torch.from_numpy(q0[start:end].astype(np.float32)).to(dev)
            ops_t = torch.from_numpy(v_ops[start:end].astype(np.float32)).to(dev)
            st = wrapper.encode_init(s0_t)
            if not torch.isfinite(st).all():
                any_nf = True
                break
            packed_by_depth[0].append(wrapper.pack_state_bytes(st))
            y0 = wrapper.decode_state(st).detach().cpu().numpy()
            if not np.isfinite(y0).all():
                any_nf = True
                break
            init_preds.append(y0)
            for t in range(1, 65):
                st = wrapper.step_state(st, ops_t[:, t - 1])
                if not torch.isfinite(st).all():
                    any_nf = True
                    break
                if t in packed_by_depth:
                    packed_by_depth[t].append(wrapper.pack_state_bytes(st))
            if any_nf:
                break

    if any_nf:
        return {
            "nonfinite_detected": True,
            "packed_bytes_per_stream": wrapper.packed_bytes_per_stream,
            "packing_mode": wrapper.mode,
            "init_roundtrips": int(wrapper.init_roundtrips),
            "step_roundtrips": int(wrapper.step_roundtrips),
        }

    y0_all = np.concatenate(init_preds, axis=0)
    sc_init, nf_init = ec7._score_su2_so3_checked(q0, y0_all)
    if nf_init:
        return {
            "nonfinite_detected": True,
            "packed_bytes_per_stream": wrapper.packed_bytes_per_stream,
            "packing_mode": wrapper.mode,
            "init_roundtrips": int(wrapper.init_roundtrips),
            "step_roundtrips": int(wrapper.step_roundtrips),
        }

    util_by_depth: dict[str, Any] = {}
    for d in D_DIAG_DEPTHS:
        p_all = np.concatenate(packed_by_depth[d], axis=0)
        util_by_depth[f"d{d}"] = (
            _binary_code_stats(p_all) if wrapper.mode == "binary_128" else _octal_code_stats(p_all)
        )

    return {
        "nonfinite_detected": False,
        "packed_bytes_per_stream": wrapper.packed_bytes_per_stream,
        "packing_mode": wrapper.mode,
        "init_roundtrips": int(wrapper.init_roundtrips),
        "step_roundtrips": int(wrapper.step_roundtrips),
        "init_reconstruction": sc_init,
        "code_utilization_by_depth": util_by_depth,
    }


# ---------------------------------------------------------------------------
# Screening decision logic (#6618, #6619)
# ---------------------------------------------------------------------------


def _get_v2_cell(v2_man: dict[str, Any], subset: str, k: int) -> dict[str, Any]:
    sub = v2_man.get(subset)
    if not isinstance(sub, dict):
        raise ValueError(f"Missing V2 subset {subset!r}")
    if k in sub:
        cell = sub[k]
    elif str(k) in sub:
        cell = sub[str(k)]
    else:
        raise ValueError(f"Missing V2 suffix depth k={k} in subset {subset!r}")
    if not isinstance(cell, dict):
        raise ValueError(f"Malformed V2 cell for {subset}/k={k}")
    return cell


def evaluate_i035s_stratum(
    cells_by_slot: dict[str, dict[int, dict[str, Any]]],
    *,
    slot_order: tuple[str, ...],
    seeds: tuple[int, ...] = SCREEN_SEEDS,
    smoke: bool = False,
    stratum_name: str = "primary_128b",
) -> dict[str, Any]:
    """Compute locked I-035s composition flags, competence checks, separation, and d64."""
    seeds_v = _validate_screen_seeds(seeds, smoke=smoke)
    if set(cells_by_slot.keys()) != set(slot_order):
        raise ValueError(
            f"Stratum {stratum_name} slots mismatch: {sorted(cells_by_slot.keys())} != "
            f"{sorted(slot_order)}"
        )

    out_by_man: dict[str, Any] = {}
    for man, v2_key in (("SU2", "v2_SU2"), ("SO3", "v2_SO3")):
        arm_summary: dict[str, Any] = {}
        d64_endurance: dict[str, Any] = {}

        for slot in slot_order:
            per_seed_map = cells_by_slot[slot]
            if set(per_seed_map.keys()) != set(seeds_v):
                raise ValueError(f"Slot {slot} seeds mismatch: {sorted(per_seed_map.keys())}")
            seed_flags: dict[str, Any] = {}
            d64_seeds: dict[str, Any] = {}
            all_finite = True
            all_d4_comp = True
            all_comp_pass = True

            for s in seeds_v:
                cell = per_seed_map[s]
                tm = cell["train_meta"]
                ev = cell["eval"]
                dd = cell.get("d_diagnostics")
                nf = bool(
                    tm.get("nonfinite_detected")
                    or ev.get("nonfinite_detected")
                    or (isinstance(dd, dict) and dd.get("nonfinite_detected"))
                )
                if nf:
                    all_finite = False
                    all_d4_comp = False
                    all_comp_pass = False
                    seed_flags[str(s)] = {
                        "nonfinite_detected": True,
                        "seen_d4_competent": False,
                        "composition_pass": False,
                    }
                    d64_seeds[str(s)] = {"nonfinite_detected": True}
                    continue

                d4_sc = ev["grid"]["seen-op"]["d4"][man]
                d4_p95 = ec7._require_finite_range(d4_sc["p95_deg"], 0.0, 180.0, "d4.p95")
                d4_zv = ec7._require_finite_range(d4_sc["zero_vec_rate"], 0.0, 1.0, "d4.zv")
                d4_ok = bool(d4_p95 <= SEEN_D4_COMPETENCE_MAX_DEG and d4_zv == 0.0)
                if not d4_ok:
                    all_d4_comp = False

                v2_m = ev[v2_key]
                max_p95 = -1.0
                max_zv = 0.0
                comp_ok = True
                for sub in V2_SUBSETS_T2:
                    for k in V2_SUFFIX_DEPTHS:
                        c = _get_v2_cell(v2_m, sub, k)
                        if c.get("nonfinite_detected"):
                            comp_ok = False
                            all_finite = False
                            continue
                        p_seq = ec7._require_finite_range(
                            c["p95_truth_seq"], 0.0, 180.0, f"{sub}.k{k}.seq"
                        )
                        p_cmp = ec7._require_finite_range(
                            c["p95_truth_comp"], 0.0, 180.0, f"{sub}.k{k}.comp"
                        )
                        p_con = ec7._require_finite_range(
                            c["p95_law_consist"], 0.0, 180.0, f"{sub}.k{k}.cons"
                        )
                        zv_s = ec7._require_finite_range(
                            c["zero_vec_seq"], 0.0, 1.0, f"{sub}.k{k}.zv_seq"
                        )
                        zv_c = ec7._require_finite_range(
                            c["zero_vec_comp"], 0.0, 1.0, f"{sub}.k{k}.zv_comp"
                        )
                        max_p95 = max(max_p95, p_seq, p_cmp, p_con)
                        max_zv = max(max_zv, zv_s, zv_c)
                        if (
                            p_seq > COMPOSITION_P95_MAX_DEG
                            or p_cmp > COMPOSITION_P95_MAX_DEG
                            or p_con > COMPOSITION_P95_MAX_DEG
                            or zv_s != 0.0
                            or zv_c != 0.0
                        ):
                            comp_ok = False
                if not comp_ok:
                    all_comp_pass = False

                m16 = _get_v2_cell(v2_m, "main", 16)
                seed_flags[str(s)] = {
                    "nonfinite_detected": False,
                    "seen_d4_p95_deg": d4_p95,
                    "seen_d4_zero_vec_rate": d4_zv,
                    "seen_d4_competent": d4_ok,
                    "max_v2_p95_deg": max_p95,
                    "max_v2_zero_vec_rate": max_zv,
                    "main_k16_p95_truth_seq": float(m16["p95_truth_seq"]),
                    "main_k16_p95_law_consist": float(m16["p95_law_consist"]),
                    "composition_pass": comp_ok,
                }

                u64 = ev["grid"]["unseen-all"]["d64"][man]
                dr64 = ev["drift_vs_restart"]["d64"]
                d64_seeds[str(s)] = {
                    "nonfinite_detected": False,
                    "unseen_all_d64_p95_deg": float(u64["p95_deg"]),
                    "unseen_all_d64_zero_vec_rate": float(u64["zero_vec_rate"]),
                    "full_p95_deg": float(dr64[f"{man}_full_p95_deg"]),
                    "restart_p95_deg": float(dr64[f"{man}_restart_p95_deg"]),
                }

            if not all_finite:
                status = "NONFINITE_INVALID"
            elif not all_d4_comp:
                status = "OPTIMIZATION_LIMITED_UNRESOLVED"
            elif all_comp_pass:
                status = "COMPOSITION_PASS"
            else:
                status = "COMPOSITION_FAIL"

            arm_summary[slot] = {
                "status": status,
                "all_finite": all_finite,
                "seen_d4_competent_both_seeds": all_d4_comp,
                "composition_pass_both_seeds": bool(all_finite and all_d4_comp and all_comp_pass),
                "per_seed": seed_flags,
            }
            d64_endurance[slot] = d64_seeds

        # Pairwise directional separation (#6618).
        pairwise: dict[str, Any] = {}
        for i in range(len(slot_order)):
            for j in range(i + 1, len(slot_order)):
                sa = slot_order[i]
                sb = slot_order[j]
                pk = f"{sa}__vs__{sb}"
                ra = arm_summary[sa]
                rb = arm_summary[sb]

                if not (ra["all_finite"] and rb["all_finite"]):
                    pairwise[pk] = {
                        "verdict": "UNRESOLVED",
                        "reason": "nonfinite_detected",
                        "per_seed_deltas": {},
                    }
                    continue

                per_s_d: dict[str, Any] = {}
                a_beats_b_all = True
                b_beats_a_all = True
                for s in seeds_v:
                    fa = ra["per_seed"][str(s)]
                    fb = rb["per_seed"][str(s)]
                    d_seq_b_minus_a = fb["main_k16_p95_truth_seq"] - fa["main_k16_p95_truth_seq"]
                    d_con_b_minus_a = (
                        fb["main_k16_p95_law_consist"] - fa["main_k16_p95_law_consist"]
                    )
                    per_s_d[str(s)] = {
                        "delta_b_minus_a_seq_deg": round(d_seq_b_minus_a, 6),
                        "delta_b_minus_a_consist_deg": round(d_con_b_minus_a, 6),
                    }
                    if not (
                        d_seq_b_minus_a >= SEPARATION_MIN_DELTA_DEG
                        and d_con_b_minus_a >= SEPARATION_MIN_DELTA_DEG
                    ):
                        a_beats_b_all = False
                    if not (
                        (-d_seq_b_minus_a) >= SEPARATION_MIN_DELTA_DEG
                        and (-d_con_b_minus_a) >= SEPARATION_MIN_DELTA_DEG
                    ):
                        b_beats_a_all = False

                a_pass = ra["composition_pass_both_seeds"]
                b_pass = rb["composition_pass_both_seeds"]
                both_comp = (
                    ra["seen_d4_competent_both_seeds"] and rb["seen_d4_competent_both_seeds"]
                )
                if not both_comp:
                    verdict = "UNRESOLVED"
                    reason = "optimization_limited_seen_d4_gt_25deg"
                elif a_pass and a_beats_b_all:
                    verdict = f"{sa}_SEPARATES_OVER_{sb}"
                    reason = "composition_pass_and_both_seeds_margin_ge_5deg"
                elif b_pass and b_beats_a_all:
                    verdict = f"{sb}_SEPARATES_OVER_{sa}"
                    reason = "composition_pass_and_both_seeds_margin_ge_5deg"
                else:
                    verdict = "UNRESOLVED"
                    if not a_pass and not b_pass:
                        reason = "neither_arm_passed_composition_gate"
                    elif a_pass and b_pass:
                        reason = "both_passed_within_5deg_or_seed_disagreement"
                    else:
                        reason = "margin_below_5deg_or_seed_disagreement"

                pairwise[pk] = {
                    "verdict": verdict,
                    "reason": reason,
                    "arm_a_status": ra["status"],
                    "arm_b_status": rb["status"],
                    "raw_a_beats_b_ge_5deg_both_seeds": a_beats_b_all,
                    "raw_b_beats_a_ge_5deg_both_seeds": b_beats_a_all,
                    "per_seed_deltas": per_s_d,
                }

        out_by_man[man] = {
            "primary_manifold": man == "SU2",
            "arms": arm_summary,
            "pairwise": pairwise,
            "depth64_endurance_separate": d64_endurance,
        }

    return {
        "stratum": stratum_name,
        "seeds": list(seeds_v),
        "eval_split": EVAL_SPLIT,
        "thresholds": {
            "composition_p95_max_deg": COMPOSITION_P95_MAX_DEG,
            "seen_d4_competence_max_deg": SEEN_D4_COMPETENCE_MAX_DEG,
            "separation_min_delta_deg": SEPARATION_MIN_DELTA_DEG,
        },
        "scope_disclaimer": (
            "Screens fixed implementations with different I/O priors on V_val; "
            "directional screening evidence only, no causal claim or I-035 verdict."
        ),
        "manifolds": out_by_man,
    }


# ---------------------------------------------------------------------------
# Single-cell execution & replay helpers
# ---------------------------------------------------------------------------


def _eval_one_model(
    model: mod.BaseEC7Arm,
    entry: dict[str, Any],
    seed: int,
    *,
    device: str,
    n_eval: int,
    n_v2_ctrl: int,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Evaluate one arm on V_val ONLY, wrapping D-best in physical byte packing."""
    _validate_eval_split(EVAL_SPLIT)
    packing_meta: dict[str, Any] | None = None
    d_diag: dict[str, Any] | None = None
    if entry["arm"] == "D-best":
        assert isinstance(model, mod.DiscreteCodeArm)
        wrapper = PackedDiscreteRolloutWrapper(model)
        ev = ec7.evaluate_t2_model(
            wrapper,
            seed,
            eval_split=EVAL_SPLIT,
            device=device,
            n_eval=n_eval,
            n_v2_ctrl=n_v2_ctrl,
            include_v2=True,
        )
        packing_meta = {
            "packing_mode": wrapper.mode,
            "packed_bytes_per_stream": wrapper.packed_bytes_per_stream,
            "eval_init_roundtrips": int(wrapper.init_roundtrips),
            "eval_step_roundtrips": int(wrapper.step_roundtrips),
        }
        d_diag = evaluate_d_diagnostics(model, seed, device=device, n_eval=n_eval)
    else:
        ev = ec7.evaluate_t2_model(
            model,
            seed,
            eval_split=EVAL_SPLIT,
            device=device,
            n_eval=n_eval,
            n_v2_ctrl=n_v2_ctrl,
            include_v2=True,
        )
    return ev, packing_meta, d_diag


def _run_stratum_cells(
    entries: tuple[dict[str, Any], ...],
    out_dir: Path,
    seeds: tuple[int, ...],
    *,
    device: str,
    steps: int,
    batch_size: int,
    n_eval: int,
    n_v2_ctrl: int,
    file_hashes: dict[str, str],
) -> dict[str, dict[int, dict[str, Any]]]:
    cells_by_slot: dict[str, dict[int, dict[str, Any]]] = {e["slot"]: {} for e in entries}
    for e in entries:
        slot = e["slot"]
        for s in seeds:
            model, train_meta = ec7.train_ec7_arm(
                e["arm"],
                CAP,
                TASK,
                e["arch_id"],
                e["spec"],
                lr=LR_LOCKED,
                seed=s,
                steps=steps,
                batch_size=batch_size,
                device=device,
            )
            ckpt_name = f"{slot}_seed{s}.pt"
            ckpt_path = out_dir / ckpt_name
            torch.save(model.state_dict(), ckpt_path)
            ckpt_sha = ec7._sha256_file(ckpt_path)
            file_hashes[ckpt_name] = ckpt_sha

            ev, pack_meta, d_diag = _eval_one_model(
                model, e, s, device=device, n_eval=n_eval, n_v2_ctrl=n_v2_ctrl
            )
            cell_doc: dict[str, Any] = {
                "schema": SCHEMA_CELL,
                "slot": slot,
                "class_label": e["class_label"],
                "arm": e["arm"],
                "arch_id": e["arch_id"],
                "cap": CAP,
                "task": TASK,
                "spec": e["spec"],
                "seed": int(s),
                "eval_split": EVAL_SPLIT,
                "ckpt_file": ckpt_name,
                "ckpt_sha256": ckpt_sha,
                "train_meta": train_meta,
                "eval": ev,
                "packing_verification": pack_meta,
                "d_diagnostics": d_diag,
            }
            json_name = f"{slot}_seed{s}.json"
            json_path = out_dir / json_name
            json_path.write_text(
                json.dumps(cell_doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            file_hashes[json_name] = ec7._sha256_file(json_path)
            cells_by_slot[slot][s] = cell_doc
    return cells_by_slot


# ---------------------------------------------------------------------------
# Public CLI commands: calibrate-cpu, project, run, verify
# ---------------------------------------------------------------------------


def cmd_calibrate_cpu() -> dict[str, Any]:
    """Verify parity, 16B/3B packing, V_val ceiling, and seed disjointness on CALIB_SEED."""
    t0 = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    primary = get_primary_128b_specs()
    ctrl24 = get_control_24b_specs()
    all_entries = primary + ctrl24

    resource_checks: dict[str, Any] = {}
    all_parity_ok = True
    for e in all_entries:
        res = pre.compute_arm_resources(e["arm"], CAP, TASK, e["arch_id"], e["spec"])
        m = mod.build_ec7_model(e["arm"], TASK, e["spec"], seed=CALIB_SEED)
        pc = mod.model_param_count(m)
        mb = mod.model_storage_bytes(m)
        ok = bool(
            res.within_cap
            and res.eligibility_status == "ELIGIBLE"
            and pc == res.param_count
            and mb == res.model_bytes
            and mb == e["expected_bytes"]
            and res.persistent_bits == e["expected_bits"]
        )
        if not ok:
            all_parity_ok = False
        resource_checks[e["slot"]] = {
            "arm": e["arm"],
            "arch_id": e["arch_id"],
            "param_count": pc,
            "model_bytes": mb,
            "persistent_bits": res.persistent_bits,
            "estimated_init_macs": res.estimated_init_macs,
            "estimated_step_macs": res.estimated_step_macs,
            "eligibility_status": res.eligibility_status,
            "parity_ok": ok,
        }

    # Verify exact 16-byte round-trip for D-best/s128 and 3-byte round-trip for D-best/a2.
    packing_checks: dict[str, Any] = {}
    packing_ok = True
    rng = np.random.default_rng(CALIB_SEED)
    q0 = torch.from_numpy(pre.sample_haar_su2(rng, (16,)).astype(np.float32))
    v_ops, _ = pre.sample_t2_ops(rng, EVAL_SPLIT, (16, 4))
    ops_t = torch.from_numpy(v_ops.astype(np.float32))
    for e in (primary[3], ctrl24[1]):
        m = mod.build_ec7_model(e["arm"], TASK, e["spec"], seed=CALIB_SEED)
        assert isinstance(m, mod.DiscreteCodeArm)
        m.eval()
        wrap = PackedDiscreteRolloutWrapper(m)
        with torch.no_grad():
            y_ref, tr_ref = m(q0, ops_t, return_trajectory=True)
            y_pak, tr_pak = wrap(q0, ops_t, return_trajectory=True)
        exact_match = bool(
            torch.equal(y_ref, y_pak)
            and all(torch.equal(a, b) for a, b in zip(tr_ref, tr_pak))
            and wrap.init_roundtrips == 16
            and wrap.step_roundtrips == 64
            and wrap.packed_bytes_per_stream == e["packed_bytes"]
        )
        # Verify soft state is rejected cleanly.
        soft_rejected = False
        try:
            if e["packed_bytes"] == 16:
                pack_binary_128_state(torch.full((2, 128), 0.25))
            else:
                pack_octal_24_state(torch.full((2, 8, 8), 0.125))
        except ValueError:
            soft_rejected = True
        ok_p = bool(exact_match and soft_rejected)
        if not ok_p:
            packing_ok = False
        packing_checks[e["slot"]] = {
            "packed_bytes_per_stream": wrap.packed_bytes_per_stream,
            "exact_rollout_match": exact_match,
            "soft_state_rejected": soft_rejected,
            "init_roundtrips": wrap.init_roundtrips,
            "step_roundtrips": wrap.step_roundtrips,
            "ok": ok_p,
        }

    # Exact algebraic ceiling check on V_val (calibration reference ONLY).
    _, g_val = pre.sample_t2_ops(rng, EVAL_SPLIT, (256,))
    _, h_val = pre.sample_t2_ops(rng, EVAL_SPLIT, (256,))
    q0_c = pre.sample_haar_su2(rng, (256,))
    seq_c = pre.quat_mul(h_val, pre.quat_mul(g_val, q0_c))
    cmp_c = pre.quat_mul(pre.quat_mul(h_val, g_val), q0_c)
    sc_c, nf_c = ec7._score_su2_so3_checked(seq_c, cmp_c)
    ceiling_ok = bool(
        (not nf_c) and sc_c["SU2"]["p95_deg"] < 1e-4 and sc_c["SO3"]["p95_deg"] < 1e-4
    )

    all_non_screen = {CALIB_SEED, PROJECT_SEED, *SMOKE_SEEDS, *RETIRED_EXPOSED_SCREEN_SEEDS}
    seed_disjoint_ok = (
        len(SCREEN_SEED_SET & (FORBIDDEN_I035_SEEDS | all_non_screen)) == 0
        and len({CALIB_SEED, PROJECT_SEED, *SMOKE_SEEDS} & FORBIDDEN_I035_SEEDS) == 0
        and len({CALIB_SEED, PROJECT_SEED, *SMOKE_SEEDS}) == 4
    )
    cal_ok = bool(all_parity_ok and packing_ok and ceiling_ok and seed_disjoint_ok)
    return {
        "schema": SCHEMA_CALIB,
        "calibration_ok": cal_ok,
        "task": TASK,
        "cap": CAP,
        "eval_split": EVAL_SPLIT,
        "calib_seed": CALIB_SEED,
        "project_seed": PROJECT_SEED,
        "smoke_seeds": list(SMOKE_SEEDS),
        "screen_seeds": list(SCREEN_SEEDS),
        "retired_exposed_seeds": list(RETIRED_EXPOSED_SCREEN_SEEDS),
        "reserved_screen_seeds_accessed": False,
        "seed_disjoint_from_i035_and_roles": seed_disjoint_ok,
        "resource_parity_all_ok": all_parity_ok,
        "resource_checks": resource_checks,
        "packing_all_ok": packing_ok,
        "packing_checks": packing_checks,
        "v_val_ceiling_ok": ceiling_ok,
        "v_val_ceiling_p95_su2_deg": sc_c["SU2"]["p95_deg"],
        "spec_hashes": _spec_hashes(all_entries),
        "code_hashes": _code_hashes(),
        "elapsed_s": round(perf_counter() - t0, 3),
    }


def _bench_steady_steps(
    entry: dict[str, Any],
    *,
    seed: int,
    warmup_steps: int,
    steady_steps: int,
    batch_size: int,
    device: str,
) -> tuple[mod.BaseEC7Arm, float, float, int | None, dict[str, Any]]:
    """Measure one-time model+opt setup separately from synchronized steady steps (#6644)."""
    res_meta = pre.compute_arm_resources(
        entry["arm"], CAP, TASK, entry["arch_id"], entry["spec"]
    )
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        cuda_base: int | None = int(torch.cuda.memory_allocated(dev))
        torch.cuda.reset_peak_memory_stats(dev)
    else:
        cuda_base = None

    t_setup = perf_counter()
    model = mod.build_ec7_model(entry["arm"], TASK, entry["spec"], seed=seed).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=LR_LOCKED,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=ec7.WEIGHT_DECAY,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    setup_s = perf_counter() - t_setup

    task_salt = int.from_bytes(hashlib.sha256(TASK.encode("ascii")).digest()[:4], "little") % 10000
    total_steps = warmup_steps + steady_steps
    model.train()
    completed = 0
    t_steady = 0.0
    for step in range(1, total_steps + 1):
        if step == warmup_steps + 1:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t_steady = perf_counter()
        step_rng = np.random.default_rng(int(seed) * 100003 + step * 997 + task_salt)
        groups = ec7._sample_train_batch_t2(step_rng, batch_size)
        opt.zero_grad(set_to_none=True)
        total_n = sum(g[0].shape[0] for g in groups)
        step_loss = torch.tensor(0.0, device=dev)
        for s0_np, ops_np, y_np in groups:
            pred = model(
                torch.from_numpy(s0_np).to(dev),
                torch.from_numpy(ops_np).to(dev),
            )
            if not torch.isfinite(pred).all():
                raise RuntimeError(
                    f"Non-finite prediction during projection benchmark for {entry['slot']}"
                )
            g_loss = ec7._chordal_loss(pred, torch.from_numpy(y_np).to(dev))
            step_loss = step_loss + g_loss * (float(s0_np.shape[0]) / float(total_n))
        if not torch.isfinite(step_loss):
            raise RuntimeError(
                f"Non-finite loss during projection benchmark for {entry['slot']}"
            )
        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), ec7.GRAD_CLIP)
        opt.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError(
                f"Non-finite parameter during projection benchmark for {entry['slot']}"
            )
        completed += 1
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    steady_s = perf_counter() - t_steady
    if completed != total_steps:
        raise RuntimeError(
            f"Short benchmark for {entry['slot']}: completed {completed} != {total_steps}"
        )
    peak_delta = (
        max(0, int(torch.cuda.max_memory_allocated(dev)) - int(cuda_base))
        if cuda_base is not None
        else None
    )
    model.eval()
    meta = {
        "model_bytes": res_meta.model_bytes,
        "persistent_bits": res_meta.persistent_bits,
        "warmup_steps": int(warmup_steps),
        "steady_steps": int(steady_steps),
        "completed_steps": int(completed),
    }
    return model, setup_s, steady_s, peak_delta, meta


def cmd_project(
    *,
    device: str = "cpu",
    bench_steps: int = 200,
    include_24b_control: bool = False,
    smoke: bool = False,
) -> dict[str, Any]:
    """Time ACTUAL I-035s configs on PROJECT_SEED incl. setup, steady steps, D V2, and JSON I/O."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    if isinstance(bench_steps, bool) or int(bench_steps) <= 0:
        raise ValueError(f"bench_steps must be positive int, got {bench_steps!r}")
    steady_steps = min(int(bench_steps), 8) if smoke else int(bench_steps)
    warmup_steps = 2 if smoke else min(10, max(2, steady_steps // 10))
    batch_size = SMOKE_BATCH_SIZE if smoke else BATCH_SIZE_FULL
    n_eval = SMOKE_N_EVAL if smoke else N_EVAL_FULL
    n_v2_ctrl = SMOKE_N_V2_CTRL if smoke else N_V2_CTRL_FULL
    eval_scale = float(N_EVAL_FULL) / float(n_eval)

    primary = get_primary_128b_specs()
    ctrl24 = get_control_24b_specs() if include_24b_control else ()
    all_entries = primary + ctrl24

    t_all = perf_counter()
    per_arm: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for e in all_entries:
            slot = e["slot"]
            model, setup_s, steady_s, peak_delta, bmeta = _bench_steady_steps(
                e,
                seed=PROJECT_SEED,
                warmup_steps=warmup_steps,
                steady_steps=steady_steps,
                batch_size=batch_size,
                device=device,
            )
            ms_step = 1000.0 * steady_s / float(steady_steps)

            t_ev = perf_counter()
            ev, pack_meta, d_diag = _eval_one_model(
                model, e, PROJECT_SEED, device=device, n_eval=n_eval, n_v2_ctrl=n_v2_ctrl
            )
            ev_s = (perf_counter() - t_ev) * eval_scale
            if ev.get("nonfinite_detected"):
                raise RuntimeError(f"Non-finite eval output in projection for {slot}")
            if d_diag is not None and d_diag.get("nonfinite_detected"):
                raise RuntimeError(f"Non-finite D diagnostics in projection for {slot}")

            # Time actual checkpoint + JSON serialization + SHA-256 I/O (#6644).
            t_io = perf_counter()
            ck_p = td_p / f"{slot}.pt"
            torch.save(model.state_dict(), ck_p)
            ck_sha = ec7._sha256_file(ck_p)
            j_p = td_p / f"{slot}.json"
            j_doc = {
                "schema": SCHEMA_CELL,
                "slot": slot,
                "class_label": e["class_label"],
                "arm": e["arm"],
                "arch_id": e["arch_id"],
                "cap": CAP,
                "task": TASK,
                "spec": e["spec"],
                "seed": PROJECT_SEED,
                "eval_split": EVAL_SPLIT,
                "ckpt_file": ck_p.name,
                "ckpt_sha256": ck_sha,
                "eval": ev,
                "packing_verification": pack_meta,
                "d_diagnostics": d_diag,
            }
            j_p.write_text(json.dumps(j_doc, indent=2, sort_keys=True, allow_nan=False) + "\n")
            _ = ec7._sha256_file(j_p)
            io_save_s = perf_counter() - t_io

            # Time actual offline JSON load + ckpt reload + packed V_val replay + comparison.
            t_ver = perf_counter()
            loaded_j = ec7.load_json_strict(j_p)
            _ = ec7._sha256_file(ck_p)
            _ = ec7._sha256_file(j_p)
            reloaded = _load_and_check_ckpt_i035s(
                ck_p, e["arm"], e["arch_id"], e["spec"], device, init_seed=PROJECT_SEED
            )
            ev_rep, pack_rep, d_diag_rep = _eval_one_model(
                reloaded, e, PROJECT_SEED, device=device, n_eval=n_eval, n_v2_ctrl=n_v2_ctrl
            )
            ev_loaded = dict(loaded_j["eval"])
            ev_loaded["v2_SU2"] = ec7._unstringify_v2_cells(ev_loaded["v2_SU2"])
            ev_loaded["v2_SO3"] = ec7._unstringify_v2_cells(ev_loaded["v2_SO3"])
            ec7._assert_close_nested(ev_loaded, ev_rep, f"project/{slot}/eval", atol=1e-4)
            if e["arm"] == "D-best":
                if pack_rep != loaded_j["packing_verification"]:
                    raise RuntimeError(f"Projection packing replay mismatch for {slot}")
                ec7._assert_close_nested(
                    loaded_j["d_diagnostics"], d_diag_rep, f"project/{slot}/d_diag", atol=1e-4
                )
            ver_s = (perf_counter() - t_ver) * eval_scale

            per_arm[slot] = {
                "arm": e["arm"],
                "arch_id": e["arch_id"],
                "model_bytes": bmeta["model_bytes"],
                "persistent_bits": bmeta["persistent_bits"],
                "warmup_steps": bmeta["warmup_steps"],
                "steady_steps": bmeta["steady_steps"],
                "setup_1seed_s": round(setup_s, 4),
                "ms_per_step": round(ms_step, 4),
                "projected_10k_train_1seed_min": round(ms_step * TRAIN_STEPS_FULL / 60000.0, 3),
                "projected_eval_1seed_s": round(ev_s, 3),
                "projected_verify_1seed_s": round(ver_s, 3),
                "io_ckpt_json_hash_1seed_s": round(io_save_s, 4),
                "peak_cuda_delta_bytes": peak_delta,
                "replay_verified": True,
                "packing_replay_verified": pack_rep is not None,
                "d_diag_replay_verified": d_diag_rep is not None,
            }

    def _sum_stratum(entries: tuple[dict[str, Any], ...]) -> dict[str, float]:
        n_s = len(SCREEN_SEEDS)
        st_m = sum(per_arm[e["slot"]]["setup_1seed_s"] for e in entries) * n_s / 60.0
        tr_m = sum(per_arm[e["slot"]]["projected_10k_train_1seed_min"] for e in entries) * n_s
        ev_m = sum(per_arm[e["slot"]]["projected_eval_1seed_s"] for e in entries) * n_s / 60.0
        io_m = sum(per_arm[e["slot"]]["io_ckpt_json_hash_1seed_s"] for e in entries) * n_s / 60.0
        vr_m = sum(per_arm[e["slot"]]["projected_verify_1seed_s"] for e in entries) * n_s / 60.0
        run_tot = st_m + tr_m + ev_m + io_m + vr_m
        return {
            "n_fits": len(entries) * n_s,
            "setup_min": round(st_m, 3),
            "train_min": round(tr_m, 2),
            "eval_min": round(ev_m, 2),
            "io_ckpt_json_min": round(io_m, 3),
            "verify_replay_min": round(vr_m, 2),
            "projected_run_incl_internal_verify_min": round(run_tot, 2),
            "projected_run_plus_standalone_verify_min": round(run_tot + vr_m, 2),
        }

    out: dict[str, Any] = {
        "schema": SCHEMA_PROJECT,
        "device": device,
        "smoke": bool(smoke),
        "project_seed": PROJECT_SEED,
        "reserved_screen_seeds_accessed": False,
        "warmup_steps": warmup_steps,
        "steady_steps": steady_steps,
        "batch_size_benched": batch_size,
        "n_eval_benched": n_eval,
        "n_v2_ctrl_benched": n_v2_ctrl,
        "eval_scale_factor": eval_scale,
        "include_24b_control": bool(include_24b_control),
        "reporting_only_no_cap": True,
        "per_arm": per_arm,
        "projected_primary_128b_min": _sum_stratum(primary),
        "code_hashes": _code_hashes(),
        "spec_hashes": _spec_hashes(all_entries),
        "elapsed_s": round(perf_counter() - t_all, 3),
    }
    if include_24b_control:
        out["projected_control_24b_min"] = _sum_stratum(ctrl24)
    return out


def run_i035s_screen(
    out_dir: Path,
    *,
    device: str = "cpu",
    include_24b_control: bool = False,
    stage1_report_sha256: str | None = None,
    stage1_rationale: str | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Run fresh I-035s equal-capacity screen on V_val, save manifest, and verify offline."""
    if smoke and device != "cpu":
        raise ValueError("smoke mode runs on CPU only")
    _validate_formal_provenance(stage1_report_sha256, stage1_rationale, smoke=smoke)
    seeds = _validate_screen_seeds(SMOKE_SEEDS if smoke else SCREEN_SEEDS, smoke=smoke)
    ec7._prepare_fresh_out_dir(out_dir)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    steps = SMOKE_TRAIN_STEPS if smoke else TRAIN_STEPS_FULL
    batch_size = SMOKE_BATCH_SIZE if smoke else BATCH_SIZE_FULL
    n_eval = SMOKE_N_EVAL if smoke else N_EVAL_FULL
    n_v2_ctrl = SMOKE_N_V2_CTRL if smoke else N_V2_CTRL_FULL

    t0 = perf_counter()
    primary = get_primary_128b_specs()
    ctrl24 = get_control_24b_specs() if include_24b_control else ()
    all_entries = primary + ctrl24

    file_hashes: dict[str, str] = {}
    cells_128b = _run_stratum_cells(
        primary,
        out_dir,
        seeds,
        device=device,
        steps=steps,
        batch_size=batch_size,
        n_eval=n_eval,
        n_v2_ctrl=n_v2_ctrl,
        file_hashes=file_hashes,
    )
    decisions_128b = evaluate_i035s_stratum(
        cells_128b,
        slot_order=tuple(e["slot"] for e in primary),
        seeds=seeds,
        smoke=smoke,
        stratum_name="primary_128b",
    )

    decisions_24b: dict[str, Any] | None = None
    if include_24b_control:
        cells_24b = _run_stratum_cells(
            ctrl24,
            out_dir,
            seeds,
            device=device,
            steps=steps,
            batch_size=batch_size,
            n_eval=n_eval,
            n_v2_ctrl=n_v2_ctrl,
            file_hashes=file_hashes,
        )
        decisions_24b = evaluate_i035s_stratum(
            cells_24b,
            slot_order=tuple(e["slot"] for e in ctrl24),
            seeds=seeds,
            smoke=smoke,
            stratum_name="control_24b_separate",
        )

    manifest: dict[str, Any] = {
        "schema": SCHEMA_MANIFEST,
        "task": TASK,
        "cap": CAP,
        "eval_split": EVAL_SPLIT,
        "smoke": bool(smoke),
        "device": device,
        "seeds": list(seeds),
        "include_24b_control": bool(include_24b_control),
        "stage1_report_sha256": stage1_report_sha256,
        "stage1_rationale": stage1_rationale,
        "run_config": {
            "lr": LR_LOCKED,
            "train_steps": steps,
            "batch_size": batch_size,
            "n_eval": n_eval,
            "n_v2_ctrl": n_v2_ctrl,
        },
        "primary_128b_slots": [e["slot"] for e in primary],
        "control_24b_slots": [e["slot"] for e in ctrl24],
        "spec_hashes": _spec_hashes(all_entries),
        "code_hashes": _code_hashes(),
        "file_sha256": file_hashes,
        "decisions_128b": decisions_128b,
        "decisions_24b_control": decisions_24b,
        "elapsed_s": round(perf_counter() - t0, 3),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    verify_i035s_screen(out_dir, device=device)
    return manifest


def verify_i035s_screen(out_dir: Path, *, device: str = "cpu") -> dict[str, Any]:
    """Independent offline replay of I-035s manifest, checkpoints, 16B packing, and decisions."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    m_path = out_dir / "manifest.json"
    if not m_path.is_file():
        raise ValueError(f"Missing manifest.json in {out_dir}")
    man = ec7.load_json_strict(m_path)
    if not isinstance(man, dict) or set(man.keys()) != MANIFEST_KEYS:
        raise ValueError(f"Invalid manifest top-level keys in {m_path}")
    if man.get("schema") != SCHEMA_MANIFEST:
        raise ValueError(f"Invalid manifest schema: {man.get('schema')!r}")
    if man.get("task") != TASK or man.get("cap") != CAP:
        raise ValueError(f"Manifest task/cap mismatch: {man.get('task')}/{man.get('cap')}")
    if man.get("device") not in ("cpu", "cuda"):
        raise ValueError(f"Invalid manifest device: {man.get('device')!r}")
    ec7._require_finite_range(man.get("elapsed_s"), 0.0, 1e9, "manifest.elapsed_s")
    if man.get("stage1_rationale") is not None and not isinstance(man.get("stage1_rationale"), str):
        raise ValueError("manifest.stage1_rationale must be str or null")
    _validate_eval_split(str(man.get("eval_split")))
    smoke = man.get("smoke")
    if not isinstance(smoke, bool):
        raise ValueError("Manifest smoke must be bool")
    seeds = _validate_screen_seeds(man.get("seeds", []), smoke=smoke)
    inc24 = man.get("include_24b_control")
    if not isinstance(inc24, bool):
        raise ValueError("Manifest include_24b_control must be bool")
    _validate_formal_provenance(
        man.get("stage1_report_sha256"), man.get("stage1_rationale"), smoke=smoke
    )

    if man.get("code_hashes") != _code_hashes():
        raise ValueError("Manifest code_hashes do not match current runner sources")

    exp_cfg = {
        "lr": LR_LOCKED,
        "train_steps": SMOKE_TRAIN_STEPS if smoke else TRAIN_STEPS_FULL,
        "batch_size": SMOKE_BATCH_SIZE if smoke else BATCH_SIZE_FULL,
        "n_eval": SMOKE_N_EVAL if smoke else N_EVAL_FULL,
        "n_v2_ctrl": SMOKE_N_V2_CTRL if smoke else N_V2_CTRL_FULL,
    }
    if man.get("run_config") != exp_cfg:
        raise ValueError(f"Manifest run_config mismatch: {man.get('run_config')} != {exp_cfg}")

    primary = get_primary_128b_specs()
    ctrl24 = get_control_24b_specs() if inc24 else ()
    all_entries = primary + ctrl24
    if man.get("primary_128b_slots") != [e["slot"] for e in primary]:
        raise ValueError("Manifest primary_128b_slots mismatch")
    if man.get("control_24b_slots") != [e["slot"] for e in ctrl24]:
        raise ValueError("Manifest control_24b_slots mismatch")
    if man.get("spec_hashes") != _spec_hashes(all_entries):
        raise ValueError("Manifest spec_hashes mismatch")

    # Derive EXACT expected file set from manifest scope — never trust file_sha256 keys blindly.
    expected_files: set[str] = set()
    for e in all_entries:
        for s in seeds:
            expected_files.add(f"{e['slot']}_seed{s}.pt")
            expected_files.add(f"{e['slot']}_seed{s}.json")
    fmap = man.get("file_sha256")
    if not isinstance(fmap, dict) or set(fmap.keys()) != expected_files:
        raise ValueError("Manifest file_sha256 key set mismatch against required inventory")
    for fname in sorted(expected_files):
        fp = out_dir / fname
        if not fp.is_file():
            raise ValueError(f"Missing required artifact file: {fp}")
        if ec7._sha256_file(fp) != fmap[fname]:
            raise ValueError(f"SHA-256 mismatch for {fp}")

    replayed_by_slot: dict[str, dict[int, dict[str, Any]]] = {e["slot"]: {} for e in all_entries}
    packed_summary: dict[str, Any] = {}
    for e in all_entries:
        slot = e["slot"]
        for s in seeds:
            j_path = out_dir / f"{slot}_seed{s}.json"
            c_path = out_dir / f"{slot}_seed{s}.pt"
            cell = ec7.load_json_strict(j_path)
            if not isinstance(cell, dict) or set(cell.keys()) != CELL_KEYS:
                raise ValueError(f"Invalid cell schema keys in {j_path}")
            if cell.get("schema") != SCHEMA_CELL:
                raise ValueError(f"Invalid cell schema in {j_path}")
            if (
                cell.get("slot") != slot
                or cell.get("class_label") != e["class_label"]
                or cell.get("arm") != e["arm"]
                or cell.get("arch_id") != e["arch_id"]
                or cell.get("cap") != CAP
                or cell.get("task") != TASK
                or cell.get("spec") != e["spec"]
                or cell.get("seed") != s
                or cell.get("eval_split") != EVAL_SPLIT
                or cell.get("ckpt_file") != c_path.name
                or cell.get("ckpt_sha256") != fmap[c_path.name]
            ):
                raise ValueError(f"Cell identity mismatch in {j_path}")

            tm = cell["train_meta"]
            ec7._verify_train_meta(
                tm,
                arm=e["arm"],
                cap=CAP,
                task=TASK,
                arch_id=e["arch_id"],
                spec=e["spec"],
                lr=LR_LOCKED,
                seed=s,
                steps=exp_cfg["train_steps"],
                batch_size=exp_cfg["batch_size"],
                label=f"{slot}/seed{s}",
            )
            model = _load_and_check_ckpt_i035s(
                c_path,
                e["arm"],
                e["arch_id"],
                e["spec"],
                device,
                init_seed=s,
                expect_nonfinite_params=bool(tm["nonfinite_params"]),
            )
            ev_rep, pack_rep, d_diag_rep = _eval_one_model(
                model,
                e,
                s,
                device=device,
                n_eval=exp_cfg["n_eval"],
                n_v2_ctrl=exp_cfg["n_v2_ctrl"],
            )
            ev_saved = dict(cell["eval"])
            if "v2_SU2" in ev_saved:
                ev_saved["v2_SU2"] = ec7._unstringify_v2_cells(ev_saved["v2_SU2"])
            if "v2_SO3" in ev_saved:
                ev_saved["v2_SO3"] = ec7._unstringify_v2_cells(ev_saved["v2_SO3"])
            ec7._assert_close_nested(
                ev_saved, ev_rep, f"{slot}/seed{s}/eval", atol=1e-4
            )
            if e["arm"] == "D-best":
                if pack_rep is None or d_diag_rep is None:
                    raise ValueError(f"Missing D-best packing/diagnostics replay for {slot}/s{s}")
                if pack_rep["eval_init_roundtrips"] <= 0 or pack_rep["eval_step_roundtrips"] <= 0:
                    raise ValueError(f"D-best packed round-trip count zero for {slot}/s{s}")
                if cell.get("packing_verification") != pack_rep:
                    raise ValueError(f"D-best packing_verification mismatch for {slot}/s{s}")
                ec7._assert_close_nested(
                    cell["d_diagnostics"], d_diag_rep, f"{slot}/seed{s}/d_diag", atol=1e-4
                )
                packed_summary[f"{slot}_seed{s}"] = pack_rep
            else:
                if cell.get("packing_verification") is not None:
                    raise ValueError(f"Unexpected packing_verification for {slot}/s{s}")
                if cell.get("d_diagnostics") is not None:
                    raise ValueError(f"Unexpected d_diagnostics for {slot}/s{s}")

            replayed_by_slot[slot][s] = {
                "train_meta": tm,
                "eval": ev_rep,
                "d_diagnostics": d_diag_rep,
            }

    rep_128b = evaluate_i035s_stratum(
        {e["slot"]: replayed_by_slot[e["slot"]] for e in primary},
        slot_order=tuple(e["slot"] for e in primary),
        seeds=seeds,
        smoke=smoke,
        stratum_name="primary_128b",
    )
    ec7._assert_close_nested(
        man["decisions_128b"], rep_128b, "decisions_128b", atol=1e-4
    )

    rep_24b: dict[str, Any] | None = None
    if inc24:
        rep_24b = evaluate_i035s_stratum(
            {e["slot"]: replayed_by_slot[e["slot"]] for e in ctrl24},
            slot_order=tuple(e["slot"] for e in ctrl24),
            seeds=seeds,
            smoke=smoke,
            stratum_name="control_24b_separate",
        )
        ec7._assert_close_nested(
            man["decisions_24b_control"], rep_24b, "decisions_24b_control", atol=1e-4
        )
    elif man.get("decisions_24b_control") is not None:
        raise ValueError("Unexpected decisions_24b_control when include_24b_control=False")

    return {
        "verified": True,
        "schema": SCHEMA_MANIFEST,
        "out_dir": str(out_dir),
        "device": device,
        "smoke": smoke,
        "n_files_verified": len(expected_files),
        "packed_roundtrip_summary": packed_summary,
        "decisions_128b": rep_128b,
        "decisions_24b_control": rep_24b,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate-cpu", help="Verify I-035s parity, 16B packing, and V_val.")
    p_cal.add_argument("--out", type=Path, default=None)

    p_proj = sub.add_parser("project", help="Time actual I-035s configs incl. D V2 & packing.")
    p_proj.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_proj.add_argument("--bench-steps", type=int, default=200)
    p_proj.add_argument("--include-24b-control", action="store_true")
    p_proj.add_argument("--smoke", action="store_true")
    p_proj.add_argument("--out", type=Path, default=None)

    p_run = sub.add_parser("run", help="Run I-035s screen into a fresh directory + verify.")
    p_run.add_argument("out_dir", type=Path)
    p_run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_run.add_argument("--include-24b-control", action="store_true")
    p_run.add_argument("--stage1-report-sha256", type=str, default=None)
    p_run.add_argument("--stage1-rationale", type=str, default=None)
    p_run.add_argument("--smoke", action="store_true")

    p_ver = sub.add_parser("verify", help="Independent offline replay of an I-035s directory.")
    p_ver.add_argument("out_dir", type=Path)
    p_ver.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    args = parser.parse_args(argv)
    if args.cmd == "calibrate-cpu":
        res = cmd_calibrate_cpu()
        txt = json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out is not None:
            args.out.write_text(txt)
        else:
            print(txt, end="", flush=True)
        if not res["calibration_ok"]:
            raise SystemExit(1)
        return

    if args.cmd == "project":
        res = cmd_project(
            device=args.device,
            bench_steps=args.bench_steps,
            include_24b_control=args.include_24b_control,
            smoke=args.smoke,
        )
        txt = json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.out is not None:
            args.out.write_text(txt)
        else:
            print(txt, end="", flush=True)
        return

    if args.cmd == "run":
        res = run_i035s_screen(
            args.out_dir,
            device=args.device,
            include_24b_control=args.include_24b_control,
            stage1_report_sha256=args.stage1_report_sha256,
            stage1_rationale=args.stage1_rationale,
            smoke=args.smoke,
        )
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return

    res = verify_i035s_screen(args.out_dir, device=args.device)
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
