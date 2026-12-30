"""Exp E-C Phase D Amendment (X4-R / I-034b) runner per docs/plan/x4r-i034b-plan.md.

Implements:
  - Pre-lock CPU calibration (`calibrate-cpu`, declared seed 891693, verified 891601 core in
    formal mode, zero access to reserved confirmation seeds 891621-891628)
  - Itemized 5+1 component cost projection (`project`, declared seed 891694, verified 891601
    core and real 400/slice pools in formal mode, peak memory by component, surrogate sealed
    overlap timing, all lockable horizons 50k-100k priced across Menus A/B/C)
  - Capped train-family-only pilot (`pilot`, transformer-inducer only, DEV_SEEDS 891691-891692,
    check 891695, exact integer-count H_final lock, 1/128 plateau, 60k abort, 100k abort)
  - Sealed post-lock, pre-training cross-block overlap audit (M_MAX-capped cross-family input_fp,
    6-query swap flattening, cross-role graph union, actual pre-lock draw sizes + diag 3a/4,
    requiring validated lock + replayed pilot receipt at entry and repeated in `verify`)
  - Lock-gated confirmation (`run`) & offline independent recount (`verify`) with enforced
    1-to-1 seed -> I-032 B6b-B core_seed + report.json/final.pt SHA-256 binding, paired
    4k + H_final single-trajectory snapshots, shuffle-ablation-transformer, reused slice preds
    for downstream, full manifest/trace/metric/audit replay, and run_valid-gated paired deltas.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
from time import perf_counter
import tracemalloc
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from slrn import ec4, ec4_run, ec6, ec6_diag, ec6_run

SCHEMA_PILOT = "slrn.ec6.x4r.pilot.v1"
SCHEMA_LOCK = "slrn.ec6.x4r.lock.v1"
SCHEMA_PROJECT = "slrn.ec6.x4r.project.v1"
SCHEMA_CALIB = "slrn.ec6.x4r.calib.v1"
SCHEMA_OVERLAP = "slrn.ec6.x4r.overlap.v1"
SCHEMA_REPORT = "slrn.ec6.x4r.report.v1"

PRIMARY_CORE_ARM = "B6b-B"
PRIMARY_NEURAL_ARM = "transformer-inducer"
SHUFFLE_PRIMARY_ARM = "shuffle-ablation-transformer"
SHUFFLE_SET_ARM = "shuffle-ablation-set"

PILOT_DEV_SEEDS = (891691, 891692)
PILOT_CHECK_SEED = 891695
CALIB_SEED = 891693
PROJECT_SEED = 891694

# Untouched replacement confirmation block (#6529-#6539; zero prior seed use verified #6536).
CONFIRM_SEEDS = (891621, 891622, 891623, 891624, 891625, 891626, 891627, 891628)
CONFIRM_SEED_SET = frozenset(CONFIRM_SEEDS)

# Permanently retired / exposed smoke seeds (#6529, #6534, #6537) & dedicated synthetic smoke IDs.
RETIRED_SMOKE_SEEDS = (891611, 891612, 321001, 321002)
SMOKE_TEST_SEEDS = (891681, 891682)

HISTORICAL_RUN_SEEDS = (891601, 891602, 891603, 891604, 891605, 891606, 891607, 891608)
HISTORICAL_DIAG_SEEDS = (891699, 891700)
HISTORICAL_SEEDS = HISTORICAL_RUN_SEEDS + HISTORICAL_DIAG_SEEDS

PILOT_CKPTS = (
    1,
    4000,
    12000,
    20000,
    28000,
    40000,
    50000,
    60000,
    70000,
    80000,
    90000,
    100000,
)
PILOT_INTERVALS = (
    (40000, 50000),
    (50000, 60000),
    (60000, 70000),
    (70000, 80000),
    (80000, 90000),
    (90000, 100000),
)
LOCKABLE_HORIZONS = tuple(iv[1] for iv in PILOT_INTERVALS)
PILOT_EARLY_ABORT_STEP = 60000
PILOT_MAX_STEP = 100000
PILOT_INTERVAL_STEP = 10000
PILOT_PLATEAU_FRAC = Fraction(1, 128)
PAIRED_BASELINE_STEP = 4000

SMOKE_PILOT_CKPTS = (1, 8, 16, 24, 32, 40)
SMOKE_PILOT_INTERVALS = ((16, 24), (24, 32), (32, 40))
SMOKE_EARLY_ABORT_STEP = 24
SMOKE_MAX_STEP = 40
SMOKE_INTERVAL_STEP = 8
SMOKE_PAIRED_BASELINE_STEP = 8

PILOT_CHECK_PER_SLICE = 128
SMOKE_PILOT_CHECK_PER_SLICE = 16
PILOT_PAIR_PER_SLICE = 32
SMOKE_PILOT_PAIR_PER_SLICE = 4
CALIB_POOL_PER_SLICE = 120

PILOT_FROZEN_RECIPE: dict[str, Any] = {
    "optimizer": "AdamW",
    "lr": 3e-3,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "relabel_episode": True,
    "loss": "plain_cross_entropy",
    "batch_size_full": ec6.BATCH_SIZE,
    "batch_size_smoke": 16,
    "pool_per_slice_full": ec6.TRAIN_POOL_PER_SLICE,
    "pool_per_slice_smoke": ec6.SMOKE_POOL_PER_SLICE,
}

PILOT_RECEIPT_KEYS = frozenset(
    {
        "schema",
        "status",
        "arm",
        "dev_seeds",
        "check_seed",
        "data_scope",
        "device",
        "smoke",
        "pool_digests",
        "scheduled_ckpts",
        "scheduled_intervals",
        "recipe",
        "code_hashes",
        "per_seed",
        "decision",
        "elapsed_s",
    }
)
PILOT_SLICE_KEYS = frozenset(
    {
        "n",
        "n_exact",
        "n_forced_8way_exact",
        "n_committed",
        "n_high_conf_commit",
        "n_abstain",
        "n_fp_commit",
        "n_high_conf_wrong",
        "exact_acc",
        "forced_8way_value_acc",
        "commit_rate",
        "high_conf_commit_frac",
        "abstain_rate",
        "fp_commit_rate",
        "high_conf_wrong_rate",
        "ce_loss",
        "slice_prior_ce",
        "ce_minus_slice_prior",
    }
)
PILOT_PAIR_KEYS = frozenset(
    {
        "n_pairs",
        "n_pair_exact",
        "n_flips",
        "n_swap_exact",
        "n_untouched_exact",
        "pair_exact_rate",
        "paired_decision_flip_rate",
        "swap_exact_rate",
        "untouched_inv_rate",
    }
)

I032_STAGE1_MANIFEST_SHA256 = (
    "c3e837e5df6d48606114db4342fe8a0053cf1e8487253e1d6ca57ab92c79961a"
)
I032_STAGE2_REPORT_MANIFEST_SHA256 = (
    "1fae126b89a5c59380ccb0bf561742a3c13a864891c2cd1d88fa9b89f35be92b"
)
I032_STAGE2_FINAL_MANIFEST_SHA256 = (
    "3ac811364e517da7062d7a9b4f1a31b0423580fcfddc43c6990be3219f634fed"
)

# Locked 1-to-1 fresh seed (891621-891628) -> I-032 Stage 2 B6b-B core binding (891601-891608).
CORE_BINDINGS: dict[int, dict[str, Any]] = {
    891621: {
        "core_seed": 891601,
        "cell_name": "ec4-s2-891601-B6b-B",
        "report_sha256": "f749e4b0b4b28622ce8e5fbf4288d140486d133b932f2e601d58fcb1f4404f4c",
        "final_pt_sha256": "10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d",
    },
    891622: {
        "core_seed": 891602,
        "cell_name": "ec4-s2-891602-B6b-B",
        "report_sha256": "525726fcb4c0fbed164f0d9958043835ddb95af2cefab7a79f948c439be2f745",
        "final_pt_sha256": "3f20afa93e4312fcfa0fd8cbec27bd4bb105679053999abb4b9ef902fec58aaa",
    },
    891623: {
        "core_seed": 891603,
        "cell_name": "ec4-s2-891603-B6b-B",
        "report_sha256": "90511637ed6442a12c59c58d12b36972cbef9f95308cb40929f3743e19c09d0d",
        "final_pt_sha256": "f1ceb930f624f0b89e4ec6729bd40ecde9f0e96ad2a922437bb612246761a7d1",
    },
    891624: {
        "core_seed": 891604,
        "cell_name": "ec4-s2-891604-B6b-B",
        "report_sha256": "06e19296a7414d5cab71e312888d54b5ecbce622285a8ecdf0946082e8ffc93a",
        "final_pt_sha256": "7343c6103b91ae0ab3da86eaccc7ded76fdaa0a1ecc06d3785449accd42f1395",
    },
    891625: {
        "core_seed": 891605,
        "cell_name": "ec4-s2-891605-B6b-B",
        "report_sha256": "6a02c2d96dbcb7ae64ff8e2897d592b133be4723ecf648ebd2c8e661066c2361",
        "final_pt_sha256": "175dcbf737c5d716b8ce4bfb3c5cdcb003987797d42688dfe8e6734042b368bc",
    },
    891626: {
        "core_seed": 891606,
        "cell_name": "ec4-s2-891606-B6b-B",
        "report_sha256": "b9173660f7abd79e99aa7690f0de3e2f327329b727d2c35d015c03e1e1b4f8ef",
        "final_pt_sha256": "f8fa89425994d845475752e456680245ca32fa84aaa2ac7a9e353affe9d4bc86",
    },
    891627: {
        "core_seed": 891607,
        "cell_name": "ec4-s2-891607-B6b-B",
        "report_sha256": "092fa84a1f12a3458228f7ab0a08386eb8e3e42d9cd208449e47cb3eae4a918e",
        "final_pt_sha256": "77391e16966018ae144a9789c4d40779fe18597e0d97387a7cf9ef4d758e494d",
    },
    891628: {
        "core_seed": 891608,
        "cell_name": "ec4-s2-891608-B6b-B",
        "report_sha256": "52ba5b8d6efec5921de5a474e1e889cca696d2160ee7ea74ef987fbe3ccd6e8e",
        "final_pt_sha256": "7854868600d6cf28cb132c4ce7bf1f3f9c4c15b733083a9a695f27bb2a2bdaa3",
    },
}

SMOKE_CORE_BINDINGS: dict[int, dict[str, Any]] = {
    SMOKE_TEST_SEEDS[0]: dict(CORE_BINDINGS[CONFIRM_SEEDS[0]]),
    SMOKE_TEST_SEEDS[1]: dict(CORE_BINDINGS[CONFIRM_SEEDS[1]]),
}


def _bindings_for_mode(
    smoke: bool, bindings: dict[int, dict[str, Any]] | None = None
) -> dict[int, dict[str, Any]]:
    if bindings is not None:
        return bindings
    return SMOKE_CORE_BINDINGS if smoke else CORE_BINDINGS


MENU_NEURAL_ARMS: dict[str, tuple[str, ...]] = {
    "A": (
        "transformer-inducer",
        "set-inducer",
        "set-inducer-group-only",
        "gru-inducer",
        "flat-mlp-inducer",
    ),
    "B": ("transformer-inducer", "set-inducer"),
    "C": ("transformer-inducer",),
}
TRAINED_AUDIT_CONTROLS = ("query-only-prior", "structure-cue-audit")
DETERMINISTIC_CONTROLS = tuple(ec6_run.DETERMINISTIC_ARMS)


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_64hex(val: Any) -> bool:
    return (
        isinstance(val, str)
        and len(val) == 64
        and all(c in "0123456789abcdef" for c in val.lower())
    )


def _log_progress(msg: str) -> None:
    print(f"[ec6_x4r] {msg}", file=sys.stderr, flush=True)


def _write_json_atomic(path: Path | None, obj: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def _load_json_strict(path: Path) -> dict[str, Any]:
    """Load JSON rejecting duplicate keys and non-finite constants."""

    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {path}")
            out[k] = v
        return out

    def _no_nan(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {tok!r} in {path}")

    obj = json.loads(path.read_text(), object_pairs_hook=_no_dups, parse_constant=_no_nan)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return obj


def _parse_json_line_strict(line: str, label: str) -> dict[str, Any]:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} in {label}")
            out[k] = v
        return out

    def _no_nan(tok: str) -> Any:
        raise ValueError(f"Non-finite JSON constant {tok!r} in {label}")

    obj = json.loads(line, object_pairs_hook=_no_dups, parse_constant=_no_nan)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object line in {label}")
    return obj


def _code_hashes() -> dict[str, str]:
    base = Path(__file__).resolve().parent
    files = (
        "ec2.py",
        "ec4.py",
        "ec4_run.py",
        "ec6_solver.py",
        "ec6.py",
        "ec6_run.py",
        "ec6_diag.py",
        "ec6_x4r.py",
    )
    return {f: ec6_run.sha256_file(base / f) for f in files}


def menu_arms(menu: str) -> dict[str, tuple[str, ...]]:
    """Return structured arm lists for Menu A, B, or C (transformer-inducer always primary)."""
    if menu not in MENU_NEURAL_ARMS:
        raise ValueError(f"Unknown X4-R menu {menu!r}; expected one of A, B, C")
    neural = MENU_NEURAL_ARMS[menu]
    trainable = neural + TRAINED_AUDIT_CONTROLS
    mandatory_controls = DETERMINISTIC_CONTROLS + TRAINED_AUDIT_CONTROLS + (SHUFFLE_PRIMARY_ARM,)
    diagnostic_controls = (SHUFFLE_SET_ARM,) if "set-inducer" in neural else ()
    all_eval = neural + mandatory_controls + diagnostic_controls
    downstream = ("exact-solver", "observed-only") + neural
    return {
        "neural": neural,
        "trainable": trainable,
        "mandatory_controls": mandatory_controls,
        "diagnostic_controls": diagnostic_controls,
        "all_eval": all_eval,
        "downstream": downstream,
    }


def _expected_trace_steps(snap_4k_step: int, h_final: int) -> list[int]:
    steps: list[int] = []
    for step in range(1, h_final + 1):
        log_every = 400 if step <= 4000 else 2000
        if step == 1 or step % log_every == 0 or step in (snap_4k_step, h_final):
            steps.append(step)
    return steps


def _forbid_confirm_seeds_in_smoke(seeds: tuple[int, ...] | list[int], smoke: bool) -> None:
    if smoke:
        hit = [s for s in seeds if int(s) in CONFIRM_SEED_SET]
        if hit:
            raise ValueError(
                f"Smoke mode is forbidden from accessing reserved CONFIRM_SEEDS: {hit}"
            )


# --- 1. Locked core binding enforcement (docs/plan/x4r-i034b-plan.md Section 4) ---


def verify_and_load_bound_core(
    core_root: Path,
    seed: int,
    device: str,
    *,
    bindings: dict[int, dict[str, Any]] | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Enforce exact seed -> core_seed + report.json/final.pt SHA-256 before loading."""
    table = CORE_BINDINGS if bindings is None else bindings
    if seed not in table:
        raise ValueError(f"No locked core binding for seed {seed}")
    b = table[seed]
    core_seed = int(b["core_seed"])
    cell_name = str(b["cell_name"])
    expected_cell = f"ec4-s2-{core_seed}-{PRIMARY_CORE_ARM}"
    if cell_name != expected_cell:
        raise ValueError(f"Binding cell_name mismatch: {cell_name!r} != {expected_cell!r}")
    cell_dir = core_root / cell_name
    rep_p = cell_dir / "report.json"
    pt_p = cell_dir / "final.pt"
    if not rep_p.is_file():
        raise ValueError(f"Missing bound I-032 report.json: {rep_p}")
    if not pt_p.is_file():
        raise ValueError(f"Missing bound I-032 final.pt: {pt_p}")
    actual_rep_sha = ec6_run.sha256_file(rep_p)
    actual_pt_sha = ec6_run.sha256_file(pt_p)
    if actual_rep_sha != b["report_sha256"]:
        raise ValueError(
            f"Bound core report.json SHA-256 mismatch for seed {seed} "
            f"(core_seed {core_seed}): {actual_rep_sha} != {b['report_sha256']}"
        )
    if actual_pt_sha != b["final_pt_sha256"]:
        raise ValueError(
            f"Bound core final.pt SHA-256 mismatch for seed {seed} "
            f"(core_seed {core_seed}): {actual_pt_sha} != {b['final_pt_sha256']}"
        )
    core = ec4.build_model(PRIMARY_CORE_ARM, core_seed, device)
    state = torch.load(pt_p, map_location=device, weights_only=True)
    core.load_state_dict(state, strict=True)
    core.eval()
    for p in core.parameters():
        p.requires_grad_(False)
    meta = {
        "seed": int(seed),
        "core_seed": core_seed,
        "core_arm": PRIMARY_CORE_ARM,
        "cell_name": cell_name,
        "report_sha256": actual_rep_sha,
        "final_pt_sha256": actual_pt_sha,
    }
    return core, meta


# --- 2. Cross-family M_MAX-capped input_fp & cross-role graph_fp (#6500, #6514, #6541) ---


def input_fp(ep: ec6.Episode) -> str:
    """Hash ONLY model-visible inputs (q_s, q_op, sorted visible obs[:M_MAX] multiset).

    Matches ec6.py:1093 (encode_episodes truncates at M_MAX=40 and never feeds family).
    Preserves duplicate observations via sorted list (never a set).
    """
    vis_obs = ep.observations[: ec6.M_MAX]
    sorted_obs = sorted(
        (int(s0), tuple(int(o) for o in ops), int(y)) for s0, ops, y in vis_obs
    )
    payload = [int(ep.q_s), int(ep.q_op), sorted_obs]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()


def flatten_pair_input_fps(pair: ec6.PairEpisode) -> list[str]:
    """Flatten every model-evaluated query on both sides (2 for CF pairs, all 6 for swap)."""
    return [input_fp(ep) for ep in pair.side_a] + [input_fp(ep) for ep in pair.side_b]


def graph_fp(
    node_ids: np.ndarray, op_ids: np.ndarray, fields: np.ndarray, start: int
) -> str:
    """Hash routed graph structure independently of episode identity / input_fp (#6500)."""
    payload = [
        [int(x) for x in node_ids.tolist()],
        [int(x) for x in op_ids.tolist()],
        [[int(c) for c in row] for row in fields.tolist()],
        int(start),
    ]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode("ascii")).hexdigest()


def _extract_suite_fingerprints(
    seed: int, *, smoke: bool
) -> tuple[set[str], set[str], set[str]]:
    """Collect single+flattened-pair input_fps and episode-independent target/retained graph_fps."""
    suite = ec6.generate_eval_suite(seed, smoke=smoke)
    in_fps: set[str] = set()
    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            for ep in suite["singles"][(fam, sn)]:
                in_fps.add(input_fp(ep))
        for pn in ec6.SLICES_PAIR:
            for pair in suite["pairs"][(fam, pn)]:
                in_fps.update(flatten_pair_input_fps(pair))
    ds_eps = ec6_run._downstream_episodes(suite)
    rng = np.random.default_rng(seed * 193 + 506281)
    ds_tgt = ec6._build_downstream_graphs(ds_eps, rng, use_target=True, k=12)
    ds_ret = ec6._build_downstream_graphs(ds_eps, rng, use_target=False, k=12)
    tgt_gfps = {
        graph_fp(ds_tgt.node_ids[i], ds_tgt.op_ids[i], ds_tgt.fields[i], int(ds_tgt.start[i]))
        for i in range(len(ds_eps))
    }
    ret_gfps = {
        graph_fp(ds_ret.node_ids[i], ds_ret.op_ids[i], ds_ret.fields[i], int(ds_ret.start[i]))
        for i in range(len(ds_eps))
    }
    return in_fps, tgt_gfps, ret_gfps


def build_pilot_check_suite(
    check_seed: int = PILOT_CHECK_SEED, *, smoke: bool = False
) -> tuple[dict[str, list[ec6.Episode]], dict[str, list[ec6.PairEpisode]]]:
    """Generate strictly train-family-only singles & pairs for pilot evaluation (zero held-out)."""
    per_slice = SMOKE_PILOT_CHECK_PER_SLICE if smoke else PILOT_CHECK_PER_SLICE
    per_pair = SMOKE_PILOT_PAIR_PER_SLICE if smoke else PILOT_PAIR_PER_SLICE
    rng = np.random.default_rng(check_seed * 89 + 410293)
    stats: dict[str, Any] = {}

    singles: dict[str, list[ec6.Episode]] = {}
    for sn in ("depth0_direct", "d1_7of8", "d1_partial_line", "d1_partial_ambig"):
        eps: list[ec6.Episode] = []
        is_amb = sn in ec6.SLICES_AMBIG
        for i in range(per_slice):
            desired = None if is_amb else (i % ec6.N_STATES)
            ep = ec6._gen_single_episode(sn, "train", rng, desired, stats)
            eps.append(ep)
        ec6_diag._assert_train_family_only(eps)
        singles[sn] = eps
    f_twins, a_twins, _ = ec6._sample_balanced_d2_twins(1, "train", per_slice, rng, stats)
    ec6_diag._assert_train_family_only(f_twins)
    ec6_diag._assert_train_family_only(a_twins)
    singles["d2_hop1"] = f_twins
    singles["d2_ambig"] = a_twins

    pairs: dict[str, list[ec6.PairEpisode]] = {}
    for pn in ec6.SLICES_PAIR:
        peps: list[ec6.PairEpisode] = []
        for i in range(per_pair):
            desired = i % ec6.N_STATES
            p = ec6._gen_pair_episode(pn, "train", rng, desired, stats)
            ec6_diag._assert_train_family_only(list(p.side_a) + list(p.side_b))
            peps.append(p)
        pairs[pn] = peps

    return singles, pairs


def _collect_diag_part3a_and_part4_fps(*, smoke: bool) -> set[str]:
    """Reproduce ec6_diag.py:697 (Part 3a d1_7of8 pool) & :1013 (Part 4 matched pairs)."""
    out: set[str] = set()
    p_seed = ec6_diag.DIAG_PRIMARY_SEED
    d1_n = 48 if smoke else 2400
    rng_3a = np.random.default_rng(p_seed * 97 + 33001)
    st3: dict[str, Any] = {}
    for i in range(d1_n):
        ep = ec6._gen_single_episode("d1_7of8", "train", rng_3a, i % ec6.N_STATES, st3)
        out.add(input_fp(ep))

    n_pairs = 8 if smoke else 32
    rng_p4 = np.random.default_rng(p_seed * 137 + 44001)
    st4: dict[str, Any] = {}
    for i in range(n_pairs):
        pe = ec6._gen_pair_episode("pair_cf_changed", "train", rng_p4, i % ec6.N_STATES, st4)
        out.update(flatten_pair_input_fps(pe))
    return out


# --- 3. Exact integer-count pilot H-rule & lock replay (#6533) ---


def _extract_exact_counts(
    rec: dict[str, Any], key_num: str, key_den: str, *, expected_den: int | None = None
) -> tuple[int, int]:
    if key_num not in rec or key_den not in rec:
        raise ValueError(f"Missing required integer count fields {key_num!r}/{key_den!r}")
    num = rec[key_num]
    den = rec[key_den]
    if not (_is_strict_int(num) and _is_strict_int(den)):
        raise ValueError(f"Count fields must be strict int: {key_num}={num!r}, {key_den}={den!r}")
    if den <= 0 or num < 0 or num > den:
        raise ValueError(f"Invalid count bounds: {key_num}={num}, {key_den}={den}")
    if expected_den is not None and den != expected_den:
        raise ValueError(f"Unexpected denominator {key_den}={den} != {expected_den}")
    return int(num), int(den)


def slice_meets_criterion(
    slice_counts_by_step: dict[int, tuple[int, int]],
    step: int,
    *,
    interval_step: int = PILOT_INTERVAL_STEP,
    plateau_frac: Fraction = PILOT_PLATEAU_FRAC,
    min_plateau_step: int = PILOT_EARLY_ABORT_STEP,
) -> bool:
    """Exact integer-ratio check: >=95% OR 2-interval plateau >=90% with abs(delta)<=1/128."""
    if step not in slice_counts_by_step:
        return False
    n_ex, n_tot = slice_counts_by_step[step]
    if n_tot <= 0 or n_ex < 0 or n_ex > n_tot:
        return False
    f0 = Fraction(n_ex, n_tot)
    if f0 >= Fraction(95, 100):
        return True
    if step < min_plateau_step:
        return False
    s_prev1 = step - interval_step
    s_prev2 = step - 2 * interval_step
    if s_prev1 not in slice_counts_by_step or s_prev2 not in slice_counts_by_step:
        return False
    e1, t1 = slice_counts_by_step[s_prev1]
    e2, t2 = slice_counts_by_step[s_prev2]
    if t1 <= 0 or t2 <= 0 or e1 < 0 or e1 > t1 or e2 < 0 or e2 > t2:
        return False
    f1 = Fraction(e1, t1)
    f2 = Fraction(e2, t2)
    if f0 < Fraction(90, 100) or f1 < Fraction(90, 100) or f2 < Fraction(90, 100):
        return False
    return (abs(f0 - f1) <= plateau_frac) and (abs(f1 - f2) <= plateau_frac)


def checkpoint_passes(
    seed_history: dict[int, dict[str, Any]],
    step: int,
    *,
    interval_step: int = PILOT_INTERVAL_STEP,
    plateau_frac: Fraction = PILOT_PLATEAU_FRAC,
    min_plateau_step: int = PILOT_EARLY_ABORT_STEP,
    expected_slice_n: int | None = None,
    expected_pair_n: int | None = None,
) -> bool:
    """Evaluate per-seed checkpoint pass P(s, H) using exact integer counts (#6533)."""
    if step not in seed_history:
        return False
    rec = seed_history[step]
    slices = rec["slices"]
    pairs = rec["pairs"]
    for sn in ("d1_7of8", "d1_partial_line", "d2_hop1"):
        hist_sn = {
            st: _extract_exact_counts(
                m["slices"][sn], "n_exact", "n", expected_den=expected_slice_n
            )
            for st, m in seed_history.items()
        }
        if not slice_meets_criterion(
            hist_sn,
            step,
            interval_step=interval_step,
            plateau_frac=plateau_frac,
            min_plateau_step=min_plateau_step,
        ):
            return False
    for sn in ("d1_partial_ambig", "d2_ambig"):
        n_ab, n_tot = _extract_exact_counts(
            slices[sn], "n_abstain", "n", expected_den=expected_slice_n
        )
        n_hc, _ = _extract_exact_counts(
            slices[sn], "n_high_conf_wrong", "n", expected_den=expected_slice_n
        )
        if Fraction(n_ab, n_tot) < Fraction(95, 100):
            return False
        if Fraction(n_hc, n_tot) > Fraction(1, 100):
            return False
    n_pe, n_pt = _extract_exact_counts(
        pairs["pair_cf_changed"], "n_pair_exact", "n_pairs", expected_den=expected_pair_n
    )
    if Fraction(n_pe, n_pt) < Fraction(95, 100):
        return False
    return True


def decide_pilot_step(
    per_seed_history: dict[int, dict[int, dict[str, Any]]],
    current_step: int,
    *,
    dev_seeds: tuple[int, ...] = PILOT_DEV_SEEDS,
    intervals: tuple[tuple[int, int], ...] = PILOT_INTERVALS,
    early_abort_step: int = PILOT_EARLY_ABORT_STEP,
    max_step: int = PILOT_MAX_STEP,
    interval_step: int = PILOT_INTERVAL_STEP,
    plateau_frac: Fraction = PILOT_PLATEAU_FRAC,
    min_plateau_step: int | None = None,
    expected_slice_n: int | None = None,
    expected_pair_n: int | None = None,
) -> dict[str, Any]:
    """Deterministic pilot decision at current_step using exact integer counts (#6533)."""
    mps = early_abort_step if min_plateau_step is None else min_plateau_step
    for h_lo, h_hi in intervals:
        if h_hi > current_step:
            continue
        if all(
            checkpoint_passes(
                per_seed_history[s],
                h_lo,
                interval_step=interval_step,
                plateau_frac=plateau_frac,
                min_plateau_step=mps,
                expected_slice_n=expected_slice_n,
                expected_pair_n=expected_pair_n,
            )
            and checkpoint_passes(
                per_seed_history[s],
                h_hi,
                interval_step=interval_step,
                plateau_frac=plateau_frac,
                min_plateau_step=mps,
                expected_slice_n=expected_slice_n,
                expected_pair_n=expected_pair_n,
            )
            for s in dev_seeds
        ):
            return {
                "decision": "lock",
                "H_final": int(h_hi),
                "locked_interval": [int(h_lo), int(h_hi)],
                "decided_at_step": int(current_step),
            }

    if current_step == early_abort_step:
        abort_hit = True
        for s in dev_seeds:
            if current_step not in per_seed_history[s]:
                abort_hit = False
                break
            n_ex, n_tot = _extract_exact_counts(
                per_seed_history[s][current_step]["slices"]["d2_hop1"],
                "n_exact",
                "n",
                expected_den=expected_slice_n,
            )
            if Fraction(n_ex, n_tot) >= Fraction(20, 100):
                abort_hit = False
                break
        if abort_hit:
            return {
                "decision": "abort_early_60k",
                "H_final": None,
                "locked_interval": None,
                "decided_at_step": int(current_step),
            }

    if current_step >= max_step:
        return {
            "decision": "abort_no_lock_100k",
            "H_final": None,
            "locked_interval": None,
            "decided_at_step": int(current_step),
        }

    return {
        "decision": "continue",
        "H_final": None,
        "locked_interval": None,
        "decided_at_step": int(current_step),
    }


def _validate_pilot_slice_record(sn: str, srec: Any, exp_sn: int) -> None:
    """Enforce exact producer schema, count partition identities, and derived rates (#6548)."""
    if not isinstance(srec, dict) or set(srec.keys()) != PILOT_SLICE_KEYS:
        raise ValueError(f"Pilot slice {sn!r} schema keys mismatch")
    n_ex, n_tot = _extract_exact_counts(srec, "n_exact", "n", expected_den=exp_sn)
    n_fex, _ = _extract_exact_counts(srec, "n_forced_8way_exact", "n", expected_den=exp_sn)
    n_comm, _ = _extract_exact_counts(srec, "n_committed", "n", expected_den=exp_sn)
    n_hc, _ = _extract_exact_counts(srec, "n_high_conf_commit", "n", expected_den=exp_sn)
    n_ab, _ = _extract_exact_counts(srec, "n_abstain", "n", expected_den=exp_sn)
    n_fp, _ = _extract_exact_counts(srec, "n_fp_commit", "n", expected_den=exp_sn)
    n_hcw, _ = _extract_exact_counts(srec, "n_high_conf_wrong", "n", expected_den=exp_sn)

    if n_comm + n_ab != n_tot:
        raise ValueError(f"Pilot slice {sn!r}: n_committed({n_comm})+n_abstain({n_ab}) != {n_tot}")
    if n_hc > n_comm:
        raise ValueError(f"Pilot slice {sn!r}: n_high_conf_commit({n_hc}) > n_committed({n_comm})")
    is_amb = sn in ec6.SLICES_AMBIG
    if not is_amb:
        if n_ex > n_comm:
            raise ValueError(f"Pilot slice {sn!r}: n_exact({n_ex}) > n_committed({n_comm})")
        if n_ex > n_fex:
            raise ValueError(f"Pilot slice {sn!r}: n_exact({n_ex}) > n_forced_8way_exact({n_fex})")
        if n_fex > n_ex + n_ab:
            raise ValueError(
                f"Pilot slice {sn!r}: n_forced_8way_exact({n_fex}) > "
                f"n_exact({n_ex})+n_abstain({n_ab})"
            )
        if n_fp != 0 or n_hcw != 0:
            raise ValueError(f"Pilot det slice {sn!r} must have n_fp_commit==n_high_conf_wrong==0")
    else:
        if n_ex != 0 or n_fex != 0:
            raise ValueError(f"Pilot ambig slice {sn!r} must have n_exact==n_forced_8way_exact==0")
        if n_fp != n_comm or n_hcw != n_hc:
            raise ValueError(f"Pilot ambig slice {sn!r} fp/hc_wrong counts disagree with commits")

    rate_checks = (
        ("exact_acc", n_ex),
        ("forced_8way_value_acc", n_fex),
        ("commit_rate", n_comm),
        ("high_conf_commit_frac", n_hc),
        ("abstain_rate", n_ab),
        ("fp_commit_rate", n_fp),
        ("high_conf_wrong_rate", n_hcw),
    )
    for rkey, cnt in rate_checks:
        rv = srec[rkey]
        if not isinstance(rv, (int, float)) or isinstance(rv, bool) or not math.isfinite(float(rv)):
            raise ValueError(f"Pilot slice {sn!r} invalid rate {rkey}={rv!r}")
        if abs(float(rv) - (float(cnt) / n_tot)) > 1e-12:
            raise ValueError(
                f"Pilot slice {sn!r} rate {rkey}={rv} != {cnt}/{n_tot}"
            )
    for lkey in ("ce_loss", "slice_prior_ce", "ce_minus_slice_prior"):
        lv = srec[lkey]
        if not isinstance(lv, (int, float)) or isinstance(lv, bool) or not math.isfinite(float(lv)):
            raise ValueError(f"Pilot slice {sn!r} invalid loss field {lkey}={lv!r}")
    if float(srec["ce_loss"]) < 0.0 or float(srec["slice_prior_ce"]) < 0.0:
        raise ValueError(f"Pilot slice {sn!r} negative CE loss")
    if (
        abs(
            float(srec["ce_minus_slice_prior"])
            - (float(srec["ce_loss"]) - float(srec["slice_prior_ce"]))
        )
        > 1e-9
    ):
        raise ValueError(f"Pilot slice {sn!r} ce_minus_slice_prior identity mismatch")


def _validate_pilot_pair_record(pn: str, prec: Any, exp_pn: int) -> None:
    """Enforce exact producer pair schema, count identities, and derived rates (#6548)."""
    if not isinstance(prec, dict) or set(prec.keys()) != PILOT_PAIR_KEYS:
        raise ValueError(f"Pilot pair {pn!r} schema keys mismatch")
    n_pe, n_pt = _extract_exact_counts(prec, "n_pair_exact", "n_pairs", expected_den=exp_pn)
    n_fl, _ = _extract_exact_counts(prec, "n_flips", "n_pairs", expected_den=exp_pn)
    n_sw, _ = _extract_exact_counts(prec, "n_swap_exact", "n_pairs", expected_den=exp_pn)
    n_un, _ = _extract_exact_counts(prec, "n_untouched_exact", "n_pairs", expected_den=exp_pn)
    if pn == "pair_d2_binding_swap":
        if n_sw > n_fl:
            raise ValueError(
                f"Pilot pair {pn!r}: n_swap_exact({n_sw}) > n_flips({n_fl})"
            )
        if n_pe > min(n_sw, n_un):
            raise ValueError(
                f"Pilot pair {pn!r}: n_pair_exact({n_pe}) > min(swap={n_sw}, untouched={n_un})"
            )
        if n_pe < n_sw + n_un - n_pt:
            raise ValueError(
                f"Pilot pair {pn!r}: n_pair_exact({n_pe}) < "
                f"n_swap_exact({n_sw})+n_untouched_exact({n_un})-n_pairs({n_pt})"
            )
    else:
        if n_sw != 0 or n_un != 0:
            raise ValueError(f"Pilot non-swap pair {pn!r} must have n_swap_exact==n_untouched==0")
        if pn in ("pair_cf_changed", "pair_cf_det_ambig"):
            if n_pe > n_fl:
                raise ValueError(
                    f"Pilot pair {pn!r}: n_pair_exact({n_pe}) > n_flips({n_fl})"
                )
        elif pn == "pair_cf_unchanged":
            if n_pe + n_fl > n_pt:
                raise ValueError(
                    f"Pilot pair {pn!r}: n_pair_exact({n_pe})+n_flips({n_fl}) > n_pairs({n_pt})"
                )
    for rkey, cnt in (
        ("pair_exact_rate", n_pe),
        ("paired_decision_flip_rate", n_fl),
        ("swap_exact_rate", n_sw),
        ("untouched_inv_rate", n_un),
    ):
        rv = prec[rkey]
        if not isinstance(rv, (int, float)) or isinstance(rv, bool) or not math.isfinite(float(rv)):
            raise ValueError(f"Pilot pair {pn!r} invalid rate {rkey}={rv!r}")
        if abs(float(rv) - (float(cnt) / n_pt)) > 1e-12:
            raise ValueError(f"Pilot pair {pn!r} rate {rkey}={rv} != {cnt}/{n_pt}")


def replay_and_verify_pilot_receipt(
    pilot_path: Path, *, expected_sha256: str, smoke: bool = False
) -> dict[str, Any]:
    """Verify completed pilot receipt schema, code/pool/recipe hashes, counts, and replay."""
    if not pilot_path.is_file():
        raise ValueError(f"Missing pilot receipt file: {pilot_path}")
    actual_sha = ec6_run.sha256_file(pilot_path)
    if actual_sha != expected_sha256:
        raise ValueError(
            f"Pilot receipt SHA-256 mismatch: {actual_sha} != {expected_sha256}"
        )
    pilot = _load_json_strict(pilot_path)
    if set(pilot.keys()) != PILOT_RECEIPT_KEYS:
        raise ValueError(f"Pilot receipt top-level schema keys mismatch: {sorted(pilot.keys())}")
    if pilot.get("schema") != SCHEMA_PILOT:
        raise ValueError(f"Pilot schema mismatch: {pilot.get('schema')!r}")
    if pilot.get("status") != "completed":
        raise ValueError(f"Pilot receipt status must be 'completed', got {pilot.get('status')!r}")
    if pilot.get("smoke") is not bool(smoke):
        raise ValueError(
            f"Pilot receipt smoke={pilot.get('smoke')!r} mismatches requested smoke={bool(smoke)!r}"
        )
    if pilot.get("device") not in ("cpu", "cuda"):
        raise ValueError(f"Pilot device invalid: {pilot.get('device')!r}")
    el = pilot.get("elapsed_s")
    if not isinstance(el, (int, float)) or isinstance(el, bool) or not math.isfinite(float(el)):
        raise ValueError(f"Pilot elapsed_s invalid: {el!r}")
    if float(el) < 0.0:
        raise ValueError(f"Pilot elapsed_s negative: {el!r}")
    if pilot.get("arm") != PRIMARY_NEURAL_ARM:
        raise ValueError(f"Pilot arm must be {PRIMARY_NEURAL_ARM!r}, got {pilot.get('arm')!r}")
    if pilot.get("dev_seeds") != list(PILOT_DEV_SEEDS):
        raise ValueError(f"Pilot dev_seeds mismatch: {pilot.get('dev_seeds')!r}")
    if pilot.get("check_seed") != PILOT_CHECK_SEED:
        raise ValueError(f"Pilot check_seed mismatch: {pilot.get('check_seed')!r}")
    if pilot.get("data_scope") != "train_family_only_zero_held_out":
        raise ValueError(f"Pilot data_scope mismatch: {pilot.get('data_scope')!r}")
    if pilot.get("recipe") != PILOT_FROZEN_RECIPE:
        raise ValueError(f"Pilot frozen recipe mismatch: {pilot.get('recipe')!r}")
    if pilot.get("code_hashes") != _code_hashes():
        raise ValueError("Pilot code_hashes do not match current frozen runner sources (#6548)")

    # Independently recompute and verify dev-seed pool_digests (#6548).
    pool_ps = ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE
    exp_digests = {
        str(s): ec6.digest_pool(ec6.generate_train_pool(s, per_slice=pool_ps, group_only=False)[0])
        for s in PILOT_DEV_SEEDS
    }
    if pilot.get("pool_digests") != exp_digests:
        raise ValueError("Pilot pool_digests do not match independently regenerated dev pools")

    exp_ckpts = list(SMOKE_PILOT_CKPTS if smoke else PILOT_CKPTS)
    exp_intervals = SMOKE_PILOT_INTERVALS if smoke else PILOT_INTERVALS
    early_abort = SMOKE_EARLY_ABORT_STEP if smoke else PILOT_EARLY_ABORT_STEP
    max_step = SMOKE_MAX_STEP if smoke else PILOT_MAX_STEP
    step_iv = SMOKE_INTERVAL_STEP if smoke else PILOT_INTERVAL_STEP
    exp_sn = SMOKE_PILOT_CHECK_PER_SLICE if smoke else PILOT_CHECK_PER_SLICE
    exp_pn = SMOKE_PILOT_PAIR_PER_SLICE if smoke else PILOT_PAIR_PER_SLICE

    if pilot.get("scheduled_ckpts") != exp_ckpts:
        raise ValueError("Pilot scheduled_ckpts mismatch")
    if pilot.get("scheduled_intervals") != [list(iv) for iv in exp_intervals]:
        raise ValueError("Pilot scheduled_intervals mismatch")

    per_seed_raw = pilot.get("per_seed")
    if not isinstance(per_seed_raw, dict) or set(per_seed_raw.keys()) != {
        str(s) for s in PILOT_DEV_SEEDS
    }:
        raise ValueError("Pilot per_seed keys mismatch")

    # Replay decisions strictly in scheduled order through the first non-continue stop (#6533).
    history: dict[int, dict[int, dict[str, Any]]] = {s: {} for s in PILOT_DEV_SEEDS}
    replayed_stop: dict[str, Any] | None = None
    expected_recorded_steps: list[str] = []

    for ck in exp_ckpts:
        ck_s = str(ck)
        for s in PILOT_DEV_SEEDS:
            s_dict = per_seed_raw[str(s)]
            if not isinstance(s_dict, dict) or ck_s not in s_dict:
                raise ValueError(
                    f"Pilot receipt missing checkpoint {ck} for dev seed {s} before stop"
                )
            rec = s_dict[ck_s]
            if not isinstance(rec, dict) or set(rec.keys()) != {"slices", "pairs"}:
                raise ValueError(f"Pilot checkpoint {ck} seed {s} must have exact slices/pairs")
            if set(rec["slices"].keys()) != set(ec6.SLICES_TRAIN):
                raise ValueError(f"Pilot checkpoint {ck} seed {s} slice keys mismatch")
            if set(rec["pairs"].keys()) != set(ec6.SLICES_PAIR):
                raise ValueError(f"Pilot checkpoint {ck} seed {s} pair keys mismatch")
            for sn in ec6.SLICES_TRAIN:
                _validate_pilot_slice_record(sn, rec["slices"][sn], exp_sn)
            for pn in ec6.SLICES_PAIR:
                _validate_pilot_pair_record(pn, rec["pairs"][pn], exp_pn)
            history[s][ck] = rec
        expected_recorded_steps.append(ck_s)
        dec = decide_pilot_step(
            history,
            ck,
            dev_seeds=PILOT_DEV_SEEDS,
            intervals=exp_intervals,
            early_abort_step=early_abort,
            max_step=max_step,
            interval_step=step_iv,
            plateau_frac=PILOT_PLATEAU_FRAC,
            expected_slice_n=exp_sn,
            expected_pair_n=exp_pn,
        )
        if dec["decision"] != "continue":
            replayed_stop = dec
            break

    if replayed_stop is None:
        raise ValueError("Pilot receipt did not reach a terminal decision")
    for s in PILOT_DEV_SEEDS:
        actual_keys = set(per_seed_raw[str(s)].keys())
        if actual_keys != set(expected_recorded_steps):
            raise ValueError(
                f"Pilot receipt checkpoints for seed {s} ({sorted(actual_keys)}) do not match "
                f"first-stop schedule ({expected_recorded_steps})"
            )
    if pilot.get("decision") != replayed_stop:
        raise ValueError(
            f"Pilot receipt recorded decision {pilot.get('decision')!r} != replayed "
            f"{replayed_stop!r}"
        )
    return {"pilot": pilot, "replayed_decision": replayed_stop, "sha256": actual_sha}


def validate_lock_file(
    lock_path: Path,
    pilot_receipt_path: Path,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    """Validate lock file AND replay the actual completed pilot receipt (#6533)."""
    if not lock_path.is_file():
        raise ValueError(f"Missing required X4-R lock file: {lock_path}")
    lock = _load_json_strict(lock_path)
    if lock.get("schema") != SCHEMA_LOCK:
        raise ValueError(f"Lock schema mismatch: {lock.get('schema')!r} != {SCHEMA_LOCK!r}")
    if lock.get("smoke", False) is not bool(smoke):
        raise ValueError(
            f"Lock smoke={lock.get('smoke', False)!r} mismatches requested smoke={bool(smoke)!r}"
        )
    if lock.get("decision") != "lock":
        raise ValueError(f"Lock decision must be 'lock', got {lock.get('decision')!r}")
    if lock.get("user_approved") is not True:
        raise ValueError("Lock file requires explicit user_approved=true before confirmation")
    h_final = lock.get("H_final")
    if not _is_strict_int(h_final):
        raise ValueError(f"Lock H_final must be strict int, got {h_final!r}")
    valid_horizons = {iv[1] for iv in (SMOKE_PILOT_INTERVALS if smoke else PILOT_INTERVALS)}
    if h_final not in valid_horizons:
        raise ValueError(f"Lock H_final {h_final} not in valid scheduled upper endpoints")
    menu = lock.get("menu")
    if menu not in MENU_NEURAL_ARMS:
        raise ValueError(f"Lock menu must be one of A/B/C, got {menu!r}")
    if lock.get("primary_arm") != PRIMARY_NEURAL_ARM:
        raise ValueError(f"Lock primary_arm must be {PRIMARY_NEURAL_ARM!r}")
    if lock.get("shuffle_primary_arm") != SHUFFLE_PRIMARY_ARM:
        raise ValueError(f"Lock shuffle_primary_arm must be {SHUFFLE_PRIMARY_ARM!r}")
    if lock.get("recipe") != PILOT_FROZEN_RECIPE:
        raise ValueError("Lock recipe does not match PILOT_FROZEN_RECIPE (#6548)")
    if lock.get("code_hashes") != _code_hashes():
        raise ValueError("Lock code_hashes do not match current frozen runner sources (#6548)")
    p_sha = lock.get("pilot_receipt_sha256")
    if not _is_64hex(p_sha):
        raise ValueError("Lock pilot_receipt_sha256 must be a 64-char hex string")
    step_iv = SMOKE_INTERVAL_STEP if smoke else PILOT_INTERVAL_STEP
    iv = lock.get("locked_interval")
    if not (isinstance(iv, list) and iv == [h_final - step_iv, h_final]):
        raise ValueError(f"Lock locked_interval {iv!r} must equal [{h_final - step_iv}, {h_final}]")

    expected_seeds = list(SMOKE_TEST_SEEDS if smoke else CONFIRM_SEEDS)
    if lock.get("confirm_seeds") != expected_seeds:
        raise ValueError(
            f"Lock confirm_seeds mismatch: {lock.get('confirm_seeds')} != {expected_seeds}"
        )
    _forbid_confirm_seeds_in_smoke(lock["confirm_seeds"], smoke)

    replayed = replay_and_verify_pilot_receipt(
        pilot_receipt_path, expected_sha256=p_sha, smoke=smoke
    )
    rdec = replayed["replayed_decision"]
    if rdec["decision"] != "lock":
        raise ValueError(
            f"Pilot receipt did not lock (replayed decision={rdec['decision']!r}); "
            "confirmation refused"
        )
    if rdec["H_final"] != h_final or rdec["locked_interval"] != iv:
        raise ValueError(
            f"Lock H_final/interval ({h_final}, {iv}) mismatches replayed pilot "
            f"({rdec['H_final']}, {rdec['locked_interval']})"
        )
    return lock


# --- 4. Sealed post-lock overlap audit (requires validated lock for CONFIRM_SEEDS, #6541) ---


def run_sealed_overlap_check(
    target_seeds: tuple[int, ...] = CONFIRM_SEEDS,
    *,
    smoke: bool = False,
    lock_path: Path | None = None,
    pilot_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Sealed post-lock, pre-training cross-block overlap audit (repeated by verify).

    Hard-guarded: any call touching CONFIRM_SEEDS requires smoke=False AND a validated
    lock_path + pilot_receipt_path before generating a single confirmation episode (#6541).
    """
    _forbid_confirm_seeds_in_smoke(target_seeds, smoke)
    touches_confirm = any(int(s) in CONFIRM_SEED_SET for s in target_seeds)
    if touches_confirm:
        if lock_path is None or pilot_receipt_path is None:
            raise ValueError(
                "Refusing reserved CONFIRM_SEEDS overlap audit without validated "
                "lock_path and pilot_receipt_path (#6541)"
            )
        lock = validate_lock_file(lock_path, pilot_receipt_path, smoke=False)
        if tuple(int(s) for s in lock["confirm_seeds"]) != tuple(int(s) for s in target_seeds):
            raise ValueError("Overlap target_seeds do not match validated lock confirm_seeds")

    blocks: dict[str, tuple[int, ...]] = {
        "historical": HISTORICAL_SEEDS,
        "retired_smoke": RETIRED_SMOKE_SEEDS,
        "dedicated_smoke": SMOKE_TEST_SEEDS,
        "pilot": PILOT_DEV_SEEDS + (PILOT_CHECK_SEED,),
        "calibration": (CALIB_SEED,),
        "projection": (PROJECT_SEED,),
        "target": tuple(int(s) for s in target_seeds),
    }
    # When smoke=True, target_seeds == SMOKE_TEST_SEEDS; exclude dedicated_smoke from dup check.
    check_blocks = {
        k: v for k, v in blocks.items() if not (smoke and k == "dedicated_smoke")
    }
    seen_seeds: dict[int, str] = {}
    dup_seeds: list[str] = []
    for bname, bseeds in check_blocks.items():
        if len(set(bseeds)) != len(bseeds):
            dup_seeds.append(f"duplicate within {bname}")
        for s in bseeds:
            if s in seen_seeds:
                dup_seeds.append(f"seed {s} shared by {seen_seeds[s]} and {bname}")
            seen_seeds[s] = bname
    seed_disjoint_ok = len(dup_seeds) == 0

    confirm_in: set[str] = set()
    confirm_tg: set[str] = set()
    confirm_rg: set[str] = set()
    for s in target_seeds:
        in_s, tg_s, rg_s = _extract_suite_fingerprints(int(s), smoke=smoke)
        confirm_in.update(in_s)
        confirm_tg.update(tg_s)
        confirm_rg.update(rg_s)
    confirm_all_g = confirm_tg | confirm_rg

    non_confirm_blocks: dict[str, tuple[set[str], set[str], set[str]]] = {}

    # 1. Historical block: I-034 eval suites, graphs, full pools + historical smoke/120 draws
    #    (ec6_run.py:1272,1613) + ec6_diag 891699/891700 + Part 3a/4 (#6547).
    h_in: set[str] = set()
    h_tg: set[str] = set()
    h_rg: set[str] = set()
    hist_eval_seeds = HISTORICAL_RUN_SEEDS[:2] if smoke else HISTORICAL_RUN_SEEDS
    pool_ps_full = ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE
    for s in hist_eval_seeds:
        in_s, tg_s, rg_s = _extract_suite_fingerprints(s, smoke=smoke)
        h_in.update(in_s)
        h_tg.update(tg_s)
        h_rg.update(rg_s)
        pf, _ = ec6.generate_train_pool(s, per_slice=pool_ps_full, group_only=False)
        pg, _ = ec6.generate_train_pool(s, per_slice=pool_ps_full, group_only=True)
        h_in.update(input_fp(e) for e in pf)
        h_in.update(input_fp(e) for e in pg)
    if not smoke:
        # Historical smoke draws on 891601/02 (ec6_run.py:1613) & 120/slice calibration on 891601.
        for s in HISTORICAL_RUN_SEEDS[:2]:
            in_sm, tg_sm, rg_sm = _extract_suite_fingerprints(s, smoke=True)
            h_in.update(in_sm)
            h_tg.update(tg_sm)
            h_rg.update(rg_sm)
            pf_sm, _ = ec6.generate_train_pool(
                s, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False
            )
            pg_sm, _ = ec6.generate_train_pool(
                s, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=True
            )
            h_in.update(input_fp(e) for e in pf_sm)
            h_in.update(input_fp(e) for e in pg_sm)
        pf_cal_h, _ = ec6.generate_train_pool(
            HISTORICAL_RUN_SEEDS[0], per_slice=CALIB_POOL_PER_SLICE, group_only=False
        )
        h_in.update(input_fp(e) for e in pf_cal_h)
    d1_eps, _, _ = ec6_diag._build_fresh_train_check(
        HISTORICAL_DIAG_SEEDS[0], smoke=smoke, slice_only=None
    )
    d2_eps, _, _ = ec6_diag._build_fresh_train_check(
        HISTORICAL_DIAG_SEEDS[1], smoke=smoke, slice_only="d1_7of8"
    )
    h_in.update(input_fp(e) for e in d1_eps)
    h_in.update(input_fp(e) for e in d2_eps)
    h_in.update(_collect_diag_part3a_and_part4_fps(smoke=smoke))
    if not smoke:
        d1_s, _, _ = ec6_diag._build_fresh_train_check(
            HISTORICAL_DIAG_SEEDS[0], smoke=True, slice_only=None
        )
        d2_s, _, _ = ec6_diag._build_fresh_train_check(
            HISTORICAL_DIAG_SEEDS[1], smoke=True, slice_only="d1_7of8"
        )
        h_in.update(input_fp(e) for e in d1_s)
        h_in.update(input_fp(e) for e in d2_s)
        h_in.update(_collect_diag_part3a_and_part4_fps(smoke=True))
    non_confirm_blocks["historical"] = (h_in, h_tg, h_rg)

    # 2. Retired & dedicated smoke draws at their ACTUAL smoke sizes (#6532, #6537, #6541).
    r_in: set[str] = set()
    r_tg: set[str] = set()
    r_rg: set[str] = set()
    retired_list = RETIRED_SMOKE_SEEDS if smoke else (RETIRED_SMOKE_SEEDS + SMOKE_TEST_SEEDS)
    for s in retired_list:
        in_s, tg_s, rg_s = _extract_suite_fingerprints(s, smoke=True)
        r_in.update(in_s)
        r_tg.update(tg_s)
        r_rg.update(rg_s)
        pf_s, _ = ec6.generate_train_pool(s, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False)
        pg_s, _ = ec6.generate_train_pool(s, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=True)
        r_in.update(input_fp(e) for e in pf_s)
        r_in.update(input_fp(e) for e in pg_s)
    non_confirm_blocks["retired_and_smoke"] = (r_in, r_tg, r_rg)

    # 3. Pilot block: actual full AND smoke dev train pools + pilot check suites (#6541).
    p_in: set[str] = set()
    modes_to_cover = (True,) if smoke else (False, True)
    for m_smoke in modes_to_cover:
        pps = ec6.SMOKE_POOL_PER_SLICE if m_smoke else ec6.TRAIN_POOL_PER_SLICE
        for s in PILOT_DEV_SEEDS:
            pf, _ = ec6.generate_train_pool(s, per_slice=pps, group_only=False)
            p_in.update(input_fp(e) for e in pf)
        ps, pp = build_pilot_check_suite(PILOT_CHECK_SEED, smoke=m_smoke)
        for eps in ps.values():
            p_in.update(input_fp(e) for e in eps)
        for peps in pp.values():
            for pair in peps:
                p_in.update(flatten_pair_input_fps(pair))
    non_confirm_blocks["pilot"] = (p_in, set(), set())

    # 4. Calibration (incl. exact 120/slice draw in ec6_run.py:1272) & Projection blocks (#6547).
    for bname, bseed, inc_grp, extra_sizes in (
        ("calibration", CALIB_SEED, False, () if smoke else (CALIB_POOL_PER_SLICE,)),
        ("projection", PROJECT_SEED, True, ()),
    ):
        b_in: set[str] = set()
        b_tg: set[str] = set()
        b_rg: set[str] = set()
        for m_smoke in modes_to_cover:
            in_s, tg_s, rg_s = _extract_suite_fingerprints(bseed, smoke=m_smoke)
            b_in.update(in_s)
            b_tg.update(tg_s)
            b_rg.update(rg_s)
            pps = ec6.SMOKE_POOL_PER_SLICE if m_smoke else ec6.TRAIN_POOL_PER_SLICE
            pf, _ = ec6.generate_train_pool(bseed, per_slice=pps, group_only=False)
            b_in.update(input_fp(e) for e in pf)
            if inc_grp:
                pg, _ = ec6.generate_train_pool(bseed, per_slice=pps, group_only=True)
                b_in.update(input_fp(e) for e in pg)
        for pps_ex in extra_sizes:
            pf_ex, _ = ec6.generate_train_pool(bseed, per_slice=pps_ex, group_only=False)
            b_in.update(input_fp(e) for e in pf_ex)
        non_confirm_blocks[bname] = (b_in, b_tg, b_rg)

    per_block: dict[str, dict[str, int]] = {}
    tot_in = 0
    tot_tg = 0
    tot_rg = 0
    tot_union_g = 0
    for bname, (b_in, b_tg, b_rg) in non_confirm_blocks.items():
        b_all_g = b_tg | b_rg
        n_in = len(confirm_in & b_in)
        n_tg = len(confirm_tg & b_tg)
        n_rg = len(confirm_rg & b_rg)
        n_ug = len(confirm_all_g & b_all_g)
        tot_in += n_in
        tot_tg += n_tg
        tot_rg += n_rg
        tot_union_g += n_ug
        per_block[bname] = {
            "block_input_fps": len(b_in),
            "block_target_graph_fps": len(b_tg),
            "block_retained_graph_fps": len(b_rg),
            "block_union_graph_fps": len(b_all_g),
            "input_fp_overlap": n_in,
            "target_graph_fp_overlap": n_tg,
            "retained_graph_fp_overlap": n_rg,
            "union_graph_fp_overlap": n_ug,
        }

    overlap_ok = bool(
        seed_disjoint_ok and tot_in == 0 and tot_tg == 0 and tot_rg == 0 and tot_union_g == 0
    )
    return {
        "schema": SCHEMA_OVERLAP,
        "smoke": bool(smoke),
        "seed_disjoint_ok": seed_disjoint_ok,
        "duplicate_seed_errors": dup_seeds,
        "overlap_ok": overlap_ok,
        "target_seeds": [int(s) for s in target_seeds],
        "target_input_fps": len(confirm_in),
        "target_target_graph_fps": len(confirm_tg),
        "target_retained_graph_fps": len(confirm_rg),
        "target_union_graph_fps": len(confirm_all_g),
        "input_fp_overlap_count": tot_in,
        "target_graph_fp_overlap_count": tot_tg,
        "retained_graph_fp_overlap_count": tot_rg,
        "union_graph_fp_overlap_count": tot_union_g,
        "per_block": per_block,
    }


def unit_test_overlap_checker() -> dict[str, bool]:
    """Synthetic self-test of overlap fingerprints (runs in calibrate-cpu; zero confirm access)."""
    from dataclasses import replace

    rng = np.random.default_rng(CALIB_SEED * 17 + 911)
    stats: dict[str, Any] = {}
    ep = ec6._gen_single_episode("d1_7of8", "train", rng, 0, stats)

    # 1. Family invariance (train -> Q8 produces identical input_fp).
    ep_q8 = replace(ep, family="Q8", slice_name="d2_hop1", target=7)
    fam_inv = input_fp(ep) == input_fp(ep_q8)

    # 2. Order invariance & duplicate preservation.
    obs_list = list(ep.observations)
    ep_rev = replace(ep, observations=tuple(reversed(obs_list)))
    order_inv = input_fp(ep) == input_fp(ep_rev)
    ep_dup = replace(ep, observations=tuple(obs_list + [obs_list[0]]))
    dup_pres = input_fp(ep) != input_fp(ep_dup)

    # 3. M_MAX cap: hidden 41st observation beyond M_MAX=40 produces identical input_fp (#6541).
    obs40 = tuple((obs_list * ((ec6.M_MAX // len(obs_list)) + 1))[: ec6.M_MAX])
    ep40 = replace(ep, observations=obs40)
    ep41 = replace(ep, observations=obs40 + ((0, (0,), 0),))
    m_max_cap_ok = input_fp(ep40) == input_fp(ep41)

    # 4. Binding-swap 6-query flattening catches reuse of the 6th query.
    sw_pair = ec6._gen_pair_episode("pair_d2_binding_swap", "train", rng, 0, stats)
    sw_fps = flatten_pair_input_fps(sw_pair)
    sixth_ep = replace(sw_pair.side_b[-1], family="Q8", target=3)
    swap_6_ok = (len(sw_fps) == 6) and (input_fp(sixth_ep) in set(sw_fps))

    # 5. Episode-independent graph_fp sensitivity.
    ds = ec6._build_downstream_graphs([ep], np.random.default_rng(12345), use_target=True, k=12)
    g1 = graph_fp(ds.node_ids[0], ds.op_ids[0], ds.fields[0], int(ds.start[0]))
    fields_mut = ds.fields[0].copy()
    fields_mut[0, 0] = (int(fields_mut[0, 0]) + 1) % ec6.N_STATES
    g2 = graph_fp(ds.node_ids[0], ds.op_ids[0], fields_mut, int(ds.start[0]))
    graph_indep_ok = g1 != g2

    all_ok = bool(
        fam_inv and order_inv and dup_pres and m_max_cap_ok and swap_6_ok and graph_indep_ok
    )
    return {
        "family_invariant": fam_inv,
        "order_invariant": order_inv,
        "duplicate_preserving": dup_pres,
        "m_max_cap_invariant": m_max_cap_ok,
        "swap_6_query_flattening": swap_6_ok,
        "graph_fp_sensitive": graph_indep_ok,
        "all_ok": all_ok,
    }


# --- 5. Pilot evaluation & runner (train-family-only, exact integer counts) ---


def _slice_marginal_ce(targets: np.ndarray) -> float:
    n = len(targets)
    if n == 0:
        return 0.0
    cnts = np.bincount(targets, minlength=ec6.N_STATES + 1).astype(np.float64)
    probs = cnts[cnts > 0] / float(n)
    return float(-np.sum(probs * np.log(probs)))


def _score_pair_eps(
    pa: np.ndarray, pb: np.ndarray, peps: list[ec6.PairEpisode], pn: str
) -> dict[str, Any]:
    ea = [e for p in peps for e in p.side_a]
    eb = [e for p in peps for e in p.side_b]
    ta = np.array([e.target for e in ea], dtype=np.int64)
    tb = np.array([e.target for e in eb], dtype=np.int64)
    if pn == "pair_d2_binding_swap":
        n_p = len(peps)
        return ec6.score_pair_predictions(
            pa.reshape(n_p, 3), ta.reshape(n_p, 3), pb.reshape(n_p, 3), tb.reshape(n_p, 3), pn
        )
    return ec6.score_pair_predictions(pa, ta, pb, tb, pn)


def evaluate_pilot_checkpoint(
    model: torch.nn.Module,
    pilot_singles: dict[str, list[ec6.Episode]],
    pilot_pairs: dict[str, list[ec6.PairEpisode]],
    device: str,
) -> dict[str, Any]:
    """Compute mandatory per-slice & paired pilot metrics with EXACT integer counts (#6533)."""
    model.eval()
    slice_metrics: dict[str, dict[str, Any]] = {}
    with torch.no_grad():
        for sn in ec6.SLICES_TRAIN:
            eps = pilot_singles[sn]
            obs_x, obs_m, q_x, tgt = ec6.encode_episodes(eps)
            logits = model(
                torch.from_numpy(obs_x).to(device),
                torch.from_numpy(obs_m).to(device),
                torch.from_numpy(q_x).to(device),
            )
            tgt_t = torch.from_numpy(tgt).to(device)
            ce = float(F.cross_entropy(logits, tgt_t).item())
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            preds = probs.argmax(axis=-1).astype(np.int64)
            confs = probs[:, : ec6.N_STATES].max(axis=-1).astype(np.float32)
            forced_val = probs[:, : ec6.N_STATES].argmax(axis=-1).astype(np.int64)
            prior_ce = _slice_marginal_ce(tgt)

            is_amb = sn in ec6.SLICES_AMBIG
            n = int(len(eps))
            committed = preds < ec6.N_STATES
            hc_commit = committed & (confs >= ec6.HIGH_CONF_THRESH)
            abstained = preds == ec6.ABSTAIN_CLASS
            n_comm = int(committed.sum())
            n_hc = int(hc_commit.sum())
            n_ab = int(abstained.sum())
            if not is_amb:
                n_ex = int((preds == tgt).sum())
                n_fex = int((forced_val == tgt).sum())
                n_fp = 0
                n_hcw = 0
            else:
                n_ex = 0
                n_fex = 0
                n_fp = n_comm
                n_hcw = n_hc
            slice_metrics[sn] = {
                "n": n,
                "n_exact": n_ex,
                "n_forced_8way_exact": n_fex,
                "n_committed": n_comm,
                "n_high_conf_commit": n_hc,
                "n_abstain": n_ab,
                "n_fp_commit": n_fp,
                "n_high_conf_wrong": n_hcw,
                "exact_acc": float(n_ex) / n if n else 0.0,
                "forced_8way_value_acc": float(n_fex) / n if n else 0.0,
                "commit_rate": float(n_comm) / n if n else 0.0,
                "high_conf_commit_frac": float(n_hc) / n if n else 0.0,
                "abstain_rate": float(n_ab) / n if n else 0.0,
                "fp_commit_rate": float(n_fp) / n if n else 0.0,
                "high_conf_wrong_rate": float(n_hcw) / n if n else 0.0,
                "ce_loss": ce,
                "slice_prior_ce": prior_ce,
                "ce_minus_slice_prior": ce - prior_ce,
            }

    pair_metrics: dict[str, dict[str, Any]] = {}
    for pn in ec6.SLICES_PAIR:
        peps = pilot_pairs[pn]
        ea = [e for p in peps for e in p.side_a]
        eb = [e for p in peps for e in p.side_b]
        pa, _, _ = ec6.predict_neural_probs(model, PRIMARY_NEURAL_ARM, ea, device)
        pb, _, _ = ec6.predict_neural_probs(model, PRIMARY_NEURAL_ARM, eb, device)
        scored = _score_pair_eps(pa, pb, peps, pn)

        n_pairs = int(len(peps))
        n_pe = int(scored["n_pair_exact"])
        if pn == "pair_d2_binding_swap":
            pa3 = pa.reshape(n_pairs, 3)
            pb3 = pb.reshape(n_pairs, 3)
            ta3 = np.array([[e.target for e in p.side_a] for p in peps], dtype=np.int64)
            tb3 = np.array([[e.target for e in p.side_b] for p in peps], dtype=np.int64)
            n_flips = int(np.any(pa3[:, :2] != pb3[:, :2], axis=1).sum())
            n_sw = int(
                (np.all(pa3[:, :2] == ta3[:, :2], axis=1) & np.all(pb3[:, :2] == tb3[:, :2], 1))
                .sum()
            )
            n_un = int(((pa3[:, 2] == ta3[:, 2]) & (pb3[:, 2] == tb3[:, 2])).sum())
        else:
            n_flips = int((pa != pb).sum())
            n_sw = 0
            n_un = 0

        pair_metrics[pn] = {
            "n_pairs": n_pairs,
            "n_pair_exact": n_pe,
            "n_flips": n_flips,
            "n_swap_exact": n_sw,
            "n_untouched_exact": n_un,
            "pair_exact_rate": float(n_pe) / n_pairs if n_pairs else 0.0,
            "paired_decision_flip_rate": float(n_flips) / n_pairs if n_pairs else 0.0,
            "swap_exact_rate": float(n_sw) / n_pairs if n_pairs else 0.0,
            "untouched_inv_rate": float(n_un) / n_pairs if n_pairs else 0.0,
        }

    return {"slices": slice_metrics, "pairs": pair_metrics}


def run_pilot(
    out_path: Path | None,
    *,
    device: str = "cpu",
    smoke: bool = False,
) -> dict[str, Any]:
    """Run capped train-family-only pilot on transformer-inducer across DEV_SEEDS 891691-891692."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    t_start = perf_counter()
    ckpts = SMOKE_PILOT_CKPTS if smoke else PILOT_CKPTS
    intervals = SMOKE_PILOT_INTERVALS if smoke else PILOT_INTERVALS
    early_abort = SMOKE_EARLY_ABORT_STEP if smoke else PILOT_EARLY_ABORT_STEP
    max_step = SMOKE_MAX_STEP if smoke else PILOT_MAX_STEP
    interval_step = SMOKE_INTERVAL_STEP if smoke else PILOT_INTERVAL_STEP
    pool_ps = ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE
    batch_size = 16 if smoke else ec6.BATCH_SIZE
    exp_sn = SMOKE_PILOT_CHECK_PER_SLICE if smoke else PILOT_CHECK_PER_SLICE
    exp_pn = SMOKE_PILOT_PAIR_PER_SLICE if smoke else PILOT_PAIR_PER_SLICE

    pilot_singles, pilot_pairs = build_pilot_check_suite(PILOT_CHECK_SEED, smoke=smoke)

    models: dict[int, torch.nn.Module] = {}
    opts: dict[int, torch.optim.Optimizer] = {}
    rngs: dict[int, np.random.Generator] = {}
    pools: dict[int, list[ec6.Episode]] = {}
    pool_digests: dict[str, str] = {}

    for s in PILOT_DEV_SEEDS:
        pool, _ = ec6.generate_train_pool(s, per_slice=pool_ps, group_only=False)
        ec6_diag._assert_train_family_only(pool)
        pools[s] = pool
        pool_digests[str(s)] = ec6.digest_pool(pool)
        m = ec6.build_inducer(PRIMARY_NEURAL_ARM, s, device)
        models[s] = m
        opts[s] = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
        rngs[s] = np.random.default_rng(s * 53 + 17001)

    history: dict[int, dict[int, dict[str, Any]]] = {s: {} for s in PILOT_DEV_SEEDS}
    rep: dict[str, Any] = {
        "schema": SCHEMA_PILOT,
        "status": "in_progress",
        "arm": PRIMARY_NEURAL_ARM,
        "dev_seeds": list(PILOT_DEV_SEEDS),
        "check_seed": PILOT_CHECK_SEED,
        "data_scope": "train_family_only_zero_held_out",
        "device": device,
        "smoke": bool(smoke),
        "pool_digests": pool_digests,
        "scheduled_ckpts": list(ckpts),
        "scheduled_intervals": [list(iv) for iv in intervals],
        "recipe": dict(PILOT_FROZEN_RECIPE),
        "code_hashes": _code_hashes(),
        "per_seed": {str(s): {} for s in PILOT_DEV_SEEDS},
        "decision": {"decision": "in_progress", "H_final": None, "locked_interval": None},
        "elapsed_s": 0.0,
    }
    _write_json_atomic(out_path, rep)

    cur_step = 0
    for target_step in ckpts:
        for s in PILOT_DEV_SEEDS:
            m = models[s]
            opt = opts[s]
            rng = rngs[s]
            pool = pools[s]
            n_pool = len(pool)
            m.train()
            for _ in range(cur_step + 1, target_step + 1):
                idxs = rng.integers(0, n_pool, size=batch_size)
                batch_eps = [ec6.relabel_episode(pool[int(k)], rng) for k in idxs]
                obs_x, obs_m, q_x, tgt = ec6.encode_episodes(batch_eps)
                logits = m(
                    torch.from_numpy(obs_x).to(device),
                    torch.from_numpy(obs_m).to(device),
                    torch.from_numpy(q_x).to(device),
                )
                loss = F.cross_entropy(logits, torch.from_numpy(tgt).to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            metrics = evaluate_pilot_checkpoint(m, pilot_singles, pilot_pairs, device)
            history[s][target_step] = metrics
            rep["per_seed"][str(s)][str(target_step)] = metrics

        cur_step = target_step
        dec = decide_pilot_step(
            history,
            cur_step,
            dev_seeds=PILOT_DEV_SEEDS,
            intervals=intervals,
            early_abort_step=early_abort,
            max_step=max_step,
            interval_step=interval_step,
            plateau_frac=PILOT_PLATEAU_FRAC,
            expected_slice_n=exp_sn,
            expected_pair_n=exp_pn,
        )
        rep["decision"] = dec
        rep["elapsed_s"] = round(perf_counter() - t_start, 2)
        if dec["decision"] != "continue":
            rep["status"] = "completed"
        _write_json_atomic(out_path, rep)
        _log_progress(
            f"pilot step={cur_step} decision={dec['decision']} H_final={dec['H_final']} "
            f"elapsed={rep['elapsed_s']}s"
        )
        if dec["decision"] != "continue":
            break

    rep["status"] = "completed"
    rep["elapsed_s"] = round(perf_counter() - t_start, 2)
    _write_json_atomic(out_path, rep)
    return rep


# --- 6. Pre-lock CPU calibration & itemized 5+1 cost projection (#6541, #6542) ---


def calibrate_cpu_x4r(
    seed: int = CALIB_SEED, *, smoke: bool = False, core_root: Path | None = None
) -> dict[str, Any]:
    """Pre-lock CPU calibration. Formal mode requires declared seed 891693 + verified 891601."""
    if seed in CONFIRM_SEED_SET:
        raise ValueError(f"Refusing pre-lock calibration on reserved confirmation seed {seed}")
    if (not smoke) and seed != CALIB_SEED:
        raise ValueError(
            f"Formal calibration restricted to declared CALIB_SEED={CALIB_SEED}, got {seed}"
        )
    if (not smoke) and core_root is None:
        raise ValueError(
            "Formal calibration requires --core-root with verified I-032 891601 B6b-B core (#6542)"
        )

    t0 = perf_counter()
    core_binding_checked = False
    real_core_ds_ok = True
    real_core_ds: dict[str, Any] | None = None
    if core_root is not None:
        real_core, _ = verify_and_load_bound_core(core_root, CONFIRM_SEEDS[0], "cpu")
        core_binding_checked = True
        suite_c = ec6.generate_eval_suite(seed, smoke=smoke)
        ds_eps = ec6_run._downstream_episodes(suite_c)
        sol_p, _ = ec6.predict_exact_solver(ds_eps)
        real_core_ds, _ = ec6.evaluate_downstream_masked(real_core, ds_eps, sol_p, seed, "cpu")
        real_core_ds_ok = bool(
            real_core_ds["with_induced_target"]["joint_rate"] == 1.0
            and real_core_ds["with_induced_retained"]["n_regressions"] == 0
            and real_core_ds["removed_target"]["explicit_missing_rate"] == 1.0
            and real_core_ds["removed_target"]["joint_rate"] == 0.0
            and real_core_ds["swapped_target"]["joint_rate"] == 0.0
            and real_core_ds["swapped_target"]["first_use_diverged_rate"] == 1.0
        )

    base_cal = ec6_run.calibrate_cpu(seed, smoke=smoke, core_root=None)
    overlap_unit = unit_test_overlap_checker()
    cal_ok = bool(base_cal["calibration_ok"] and overlap_unit["all_ok"] and real_core_ds_ok)
    return {
        "schema": SCHEMA_CALIB,
        "seed": int(seed),
        "bound_calib_core_seed": 891601,
        "core_binding_verified": core_binding_checked,
        "real_core_downstream_ok": real_core_ds_ok,
        "real_core_downstream": real_core_ds,
        "smoke": bool(smoke),
        "reserved_confirm_seeds_accessed": False,
        "calibration_ok": cal_ok,
        "base_calibration": base_cal,
        "overlap_checker_unit_tests": overlap_unit,
        "elapsed_s": round(perf_counter() - t0, 2),
    }


def _model_param_bytes(m: torch.nn.Module) -> int:
    return sum(p.numel() * p.element_size() for p in m.parameters())


def _time_train_arm_ms(
    arm: str,
    pool: list[ec6.Episode],
    seed: int,
    device: str,
    bench_steps: int,
    batch_size: int,
) -> tuple[float, int, torch.nn.Module]:
    """Measure ms/step and peak CUDA delta bytes for one trainable arm after warmup."""
    m = ec6.build_inducer(arm, seed, device)
    ec6.train_model_on_pool(m, arm, pool, seed, 2, batch_size, device, lambda _: None)
    peak_delta = 0
    if device == "cuda":
        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    ec6.train_model_on_pool(m, arm, pool, seed, bench_steps, batch_size, device, lambda _: None)
    if device == "cuda":
        torch.cuda.synchronize()
        peak_delta = max(0, int(torch.cuda.max_memory_allocated() - base_mem))
    dt_s = perf_counter() - t0
    return (dt_s * 1000.0) / float(bench_steps), peak_delta, m


def _predict_arm_x4r(
    arm: str,
    episodes: list[ec6.Episode],
    models: dict[str, torch.nn.Module],
    train_pool: list[ec6.Episode],
    device: str,
    *,
    shuffle_rng: np.random.Generator | None = None,
    slice_name: str | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if arm == SHUFFLE_PRIMARY_ARM:
        return ec6.predict_neural_probs(
            models[PRIMARY_NEURAL_ARM],
            PRIMARY_NEURAL_ARM,
            episodes,
            device,
            shuffle_pool=train_pool,
            shuffle_rng=shuffle_rng,
        )
    if arm == SHUFFLE_SET_ARM:
        return ec6.predict_neural_probs(
            models["set-inducer"],
            "set-inducer",
            episodes,
            device,
            shuffle_pool=train_pool,
            shuffle_rng=shuffle_rng,
        )
    return ec6_run._predict_arm(
        arm,
        episodes,
        models,
        train_pool,
        device,
        shuffle_rng=shuffle_rng,
        slice_name=slice_name,
    )


def _evaluate_snapshot_split_timings(
    suite: dict[str, Any],
    models: dict[str, torch.nn.Module],
    pool_full: list[ec6.Episode],
    core: torch.nn.Module,
    seed: int,
    menu: str,
    device: str,
    snap_tag: str,
) -> tuple[dict[str, Any], float, int, float, int]:
    """Run snapshot eval measuring C3 (eval) and C4 (downstream) time & peak CUDA separately."""
    ma = menu_arms(menu)
    singles_arrs: dict[str, np.ndarray] = {}
    pairs_arrs: dict[str, np.ndarray] = {}
    singles_metrics: dict[str, dict[str, dict[str, Any]]] = {
        a: {f: {} for f in ec6.FAMILIES_TEST} for a in ma["all_eval"]
    }
    pairs_metrics: dict[str, dict[str, dict[str, Any]]] = {
        a: {f: {} for f in ec6.FAMILIES_TEST} for a in ma["all_eval"]
    }
    snap_off = 0 if snap_tag == "4k" else 10007
    shuffle_rng = np.random.default_rng(seed * 211 + 706281 + snap_off)

    c3_peak = 0
    if device == "cuda":
        torch.cuda.synchronize()
        base_m = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    t_c3 = perf_counter()
    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            eps = suite["singles"][(fam, sn)]
            tgts = np.array([e.target for e in eps], dtype=np.int64)
            supp = ec6.compute_support_sizes(eps)
            singles_arrs[f"gt__{fam}__{sn}__targets"] = tgts
            singles_arrs[f"gt__{fam}__{sn}__support_size"] = supp
            is_amb = sn in ec6.SLICES_AMBIG
            for arm in ma["all_eval"]:
                preds, confs, ab_p = _predict_arm_x4r(
                    arm, eps, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=sn
                )
                singles_arrs[f"{arm}__{fam}__{sn}__preds"] = preds
                singles_arrs[f"{arm}__{fam}__{sn}__confs"] = confs
                singles_arrs[f"{arm}__{fam}__{sn}__abstain_probs"] = ab_p
                sc = ec6.score_single_predictions(preds, confs, tgts, is_ambiguous=is_amb)
                if arm == "structure-cue-audit":
                    bin_det = ec6.predict_structure_cue_binary_det(models[arm], eps, device)
                    singles_arrs[f"{arm}__{fam}__{sn}__bin_det"] = bin_det
                if arm == "query-only-prior" and not is_amb:
                    fv = ec6.predict_query_prior_forced_val(models[arm], eps, device)
                    singles_arrs[f"{arm}__{fam}__{sn}__forced_val"] = fv
                    sc["forced_commit_value_acc"] = float(np.mean(fv == tgts))
                singles_metrics[arm][fam][sn] = sc

        for pn in ec6.SLICES_PAIR:
            peps = suite["pairs"][(fam, pn)]
            ea = [e for p in peps for e in p.side_a]
            eb = [e for p in peps for e in p.side_b]
            pairs_arrs[f"gt__{fam}__{pn}__ta"] = np.array([e.target for e in ea], dtype=np.int64)
            pairs_arrs[f"gt__{fam}__{pn}__tb"] = np.array([e.target for e in eb], dtype=np.int64)
            for arm in ma["all_eval"]:
                pa, _, _ = _predict_arm_x4r(
                    arm, ea, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=pn
                )
                pb, _, _ = _predict_arm_x4r(
                    arm, eb, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=pn
                )
                pairs_arrs[f"{arm}__{fam}__{pn}__pa"] = pa
                pairs_arrs[f"{arm}__{fam}__{pn}__pb"] = pb
                pairs_metrics[arm][fam][pn] = _score_pair_eps(pa, pb, peps, pn)
    if device == "cuda":
        torch.cuda.synchronize()
        c3_peak = max(0, int(torch.cuda.max_memory_allocated() - base_m))
    c3_s = perf_counter() - t_c3

    c4_peak = 0
    if device == "cuda":
        torch.cuda.synchronize()
        base_m = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    t_c4 = perf_counter()
    ds_eps = ec6_run._downstream_episodes(suite)
    ds_metrics: dict[str, Any] = {}
    ds_arrs: dict[str, np.ndarray] = {}
    for arm in ma["downstream"]:
        p_ds = np.concatenate(
            [
                singles_arrs[f"{arm}__{fam}__{sn}__preds"]
                for fam in ec6.FAMILIES_TEST
                for sn in ("d1_partial_line", "d2_hop1")
            ]
        )
        dsm, raw = ec6.evaluate_downstream_masked(core, ds_eps, p_ds, seed, device)
        ds_metrics[arm] = dsm
        if "gt__tgt_answer" not in ds_arrs:
            ds_arrs["gt__tgt_answer"] = raw["ds_tgt"].answer_gt
            ds_arrs["gt__tgt_lengths"] = raw["ds_tgt"].lengths
            ds_arrs["gt__tgt_route"] = raw["ds_tgt"].route_gt
            ds_arrs["gt__ret_answer"] = raw["ds_ret"].answer_gt
            ds_arrs["gt__ret_lengths"] = raw["ds_ret"].lengths
            ds_arrs["gt__ret_route"] = raw["ds_ret"].route_gt
        for rtag in ec6_run.DS_ROLLOUT_TAGS:
            for k in ec6_run.DS_ROLLOUT_FIELDS:
                ds_arrs[f"{arm}__{rtag}__{k}"] = raw[rtag][k]
    if device == "cuda":
        torch.cuda.synchronize()
        c4_peak = max(0, int(torch.cuda.max_memory_allocated() - base_m))
    c4_s = perf_counter() - t_c4

    struct_audit = ec6_run._score_structure_cue_det_audit(singles_arrs, suite)
    op_overlap_audit = ec6_run._score_op_overlap_audit(singles_arrs, suite)
    value_blind_audit = ec6_run._score_value_blind_audit(singles_arrs, suite)
    gates = {
        arm: ec6_run._score_arm_seed_gates(
            arm, singles_metrics[arm], pairs_metrics[arm], ds_metrics.get(arm)
        )
        for arm in ma["all_eval"]
    }
    ctrl = ec6_run._evaluate_seed_controls(
        singles_metrics,
        pairs_metrics,
        ds_metrics["exact-solver"],
        struct_audit,
        op_overlap_audit,
        value_blind_audit,
    )
    removed_target_all_arms_ok = all(
        ds_metrics[arm]["removed_target"]["explicit_missing_rate"] == 1.0
        and ds_metrics[arm]["removed_target"]["joint_rate"] == 0.0
        for arm in ma["downstream"]
    )
    ctrl["removed_target_all_arms_ok"] = removed_target_all_arms_ok
    ctrl["seed_valid"] = bool(ctrl["seed_valid"] and removed_target_all_arms_ok)

    res = {
        "singles": singles_metrics,
        "pairs": pairs_metrics,
        "downstream": ds_metrics,
        "structure_cue_det_audit": struct_audit,
        "op_overlap_audit": op_overlap_audit,
        "value_blind_audit": value_blind_audit,
        "gates": gates,
        "controls": ctrl,
        "singles_arrs": singles_arrs,
        "pairs_arrs": pairs_arrs,
        "downstream_arrs": ds_arrs,
    }
    return res, c3_s, c3_peak, c4_s, c4_peak


def _measure_c2_setup_host_peak_bytes(seed: int, pool_ps: int, *, smoke: bool) -> int:
    """Measure simultaneous C2 host peak retaining bank + both pools + eval suite (#6568)."""
    if tracemalloc.is_tracing():
        raise RuntimeError(
            "tracemalloc must be inactive before _measure_c2_setup_host_peak_bytes (#6568)"
        )
    tracemalloc.start()
    try:
        ec6.isotopy_split_tables.cache_clear()
        mem_bank = ec6.isotopy_split_tables()
        mem_pool_full, _ = ec6.generate_train_pool(seed, per_slice=pool_ps, group_only=False)
        mem_pool_grp, _ = ec6.generate_train_pool(seed, per_slice=pool_ps, group_only=True)
        mem_suite_eval = ec6.generate_eval_suite(seed, smoke=smoke)
        _, peak_bytes = tracemalloc.get_traced_memory()
        del mem_bank, mem_pool_full, mem_pool_grp, mem_suite_eval
    finally:
        tracemalloc.stop()
    return int(peak_bytes)


def project_cost_x4r(
    device: str,
    *,
    seed: int = PROJECT_SEED,
    bench_steps: int = 50,
    horizon: int | None = None,
    core_root: Path | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Itemized 5+1 component cost projection (#6541, #6542, #6550).

    Formal mode measures full-size non-reserved eval batches, real 400/slice pools, verified
    I-032 891601 core, actual recount_confirm_seed_cell on a temp projection fixture (with
    full NPZ arrays & traces), host setup peak memory, and per-component CUDA peaks.
    """
    if seed in CONFIRM_SEED_SET:
        raise ValueError(f"Refusing pre-lock projection on reserved confirmation seed {seed}")
    if (not smoke) and seed != PROJECT_SEED:
        raise ValueError(
            f"Formal projection restricted to declared PROJECT_SEED={PROJECT_SEED}, got {seed}"
        )
    if (not smoke) and core_root is None:
        raise ValueError(
            "Formal projection requires --core-root with verified I-032 891601 B6b-B core (#6542)"
        )
    if tracemalloc.is_tracing():
        raise RuntimeError(
            "project_cost_x4r requires tracemalloc to be inactive at entry so C2/C0 timings "
            "are strictly untraced (#6568)"
        )

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    steps = min(bench_steps, 8) if smoke else bench_steps
    batch_size = 16 if smoke else ec6.BATCH_SIZE
    pool_ps = ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE
    pool_scale = float(ec6.TRAIN_POOL_PER_SLICE) / float(pool_ps)
    eval_scale = 4.0 if smoke else 1.0
    pilot_eval_scale = (
        float(PILOT_CHECK_PER_SLICE) / float(SMOKE_PILOT_CHECK_PER_SLICE) if smoke else 1.0
    )

    # Component 2: Setup & data generation — measure UNTRACED elapsed wall-clock + CUDA peak
    # first (#6559), then run a separate tracemalloc pass on the same draws for host peak bytes.
    c2_cuda_peak = 0
    if device == "cuda":
        torch.cuda.synchronize()
        base_m = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    ec6.isotopy_split_tables.cache_clear()
    t0 = perf_counter()
    ec6.isotopy_split_tables()
    cold_bank_s = perf_counter() - t0

    t0 = perf_counter()
    pool_full, _ = ec6.generate_train_pool(seed, per_slice=pool_ps, group_only=False)
    pool_full_1_s = (perf_counter() - t0) * pool_scale
    t0 = perf_counter()
    pool_grp, _ = ec6.generate_train_pool(seed, per_slice=pool_ps, group_only=True)
    pool_grp_1_s = (perf_counter() - t0) * pool_scale

    # Full-size non-reserved eval suite in formal mode (smoke=False); smoke suite only in smoke.
    t0 = perf_counter()
    suite_eval = ec6.generate_eval_suite(seed, smoke=smoke)
    eval_suite_1_full_s = (perf_counter() - t0) * eval_scale
    if device == "cuda":
        torch.cuda.synchronize()
        c2_cuda_peak = max(0, int(torch.cuda.max_memory_allocated() - base_m))

    # Separate tracemalloc memory pass retaining all setup artifacts simultaneously (#6559, #6568).
    c2_host_peak_bytes = _measure_c2_setup_host_peak_bytes(seed, pool_ps, smoke=smoke)

    # Component 1: per-arm training ms/step + peak CUDA delta on real pool & group_only pool.
    arm_ms_per_step: dict[str, float] = {}
    arm_peak_cuda_delta_bytes: dict[str, int] = {}
    models: dict[str, torch.nn.Module] = {}
    for arm in MENU_NEURAL_ARMS["A"] + TRAINED_AUDIT_CONTROLS:
        p_use = pool_grp if arm == "set-inducer-group-only" else pool_full
        ms, pk, m = _time_train_arm_ms(arm, p_use, seed, device, steps, batch_size)
        arm_ms_per_step[arm] = round(ms, 4)
        arm_peak_cuda_delta_bytes[arm] = pk
        models[arm] = m

    # Component 0: Pilot (dual dev-seed states + FULL-SIZE pilot check eval in formal mode, #6550).
    t0 = perf_counter()
    p_singles, p_pairs = build_pilot_check_suite(PILOT_CHECK_SEED, smoke=smoke)
    pilot_check_gen_s = (perf_counter() - t0) * pilot_eval_scale
    pm1 = ec6.build_inducer(PRIMARY_NEURAL_ARM, PILOT_DEV_SEEDS[0], device)
    pm2 = ec6.build_inducer(PRIMARY_NEURAL_ARM, PILOT_DEV_SEEDS[1], device)
    po1 = torch.optim.AdamW(pm1.parameters(), lr=3e-3, weight_decay=1e-4)
    po2 = torch.optim.AdamW(pm2.parameters(), lr=3e-3, weight_decay=1e-4)
    pilot_peak_cuda_bytes = 0
    if device == "cuda":
        torch.cuda.synchronize()
        base_m = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    rng_p = np.random.default_rng(seed * 41 + 99)
    for pm, po in ((pm1, po1), (pm2, po2)):
        idxs = rng_p.integers(0, len(pool_full), size=batch_size)
        be = [ec6.relabel_episode(pool_full[int(k)], rng_p) for k in idxs]
        ox, om, qx, tgt = ec6.encode_episodes(be)
        lg = pm(
            torch.from_numpy(ox).to(device),
            torch.from_numpy(om).to(device),
            torch.from_numpy(qx).to(device),
        )
        loss = F.cross_entropy(lg, torch.from_numpy(tgt).to(device))
        po.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pm.parameters(), 1.0)
        po.step()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    evaluate_pilot_checkpoint(pm1, p_singles, p_pairs, device)
    if device == "cuda":
        torch.cuda.synchronize()
        # Peak spans BOTH dual-state training step AND full-size pilot check eval (#6550).
        pilot_peak_cuda_bytes = max(0, int(torch.cuda.max_memory_allocated() - base_m))
    pilot_eval_1ckpt_s = (perf_counter() - t0) * pilot_eval_scale
    pilot_dual_state_param_opt_bytes = 2 * 3 * _model_param_bytes(pm1)

    pilot_train_10k_2seeds_min = (
        2.0 * (arm_ms_per_step[PRIMARY_NEURAL_ARM] / 1000.0) * 10000.0 / 60.0
    )
    pilot_setup_min = (cold_bank_s + 2.0 * pool_full_1_s + pilot_check_gen_s) / 60.0
    pilot_eval_12ckpts_2seeds_min = (2.0 * 12.0 * pilot_eval_1ckpt_s) / 60.0
    pilot_100k_total_min = (
        pilot_setup_min + 10.0 * pilot_train_10k_2seeds_min + pilot_eval_12ckpts_2seeds_min
    )

    # Surrogate sealed overlap audit timing (disjoint SMOKE_TEST_SEEDS, zero confirm access).
    t0 = perf_counter()
    run_sealed_overlap_check(SMOKE_TEST_SEEDS, smoke=True)
    ov_smoke_s = perf_counter() - t0
    sealed_overlap_1x_min = (ov_smoke_s * 16.0) / 60.0

    # Components 3, 4, and 5 (REAL temp fixture + REAL recount_confirm_seed_cell, #6550).
    menu_setup_8_min: dict[str, float] = {}
    menu_eval_2snap_8_min: dict[str, float] = {}
    menu_ds_2snap_8_min: dict[str, float] = {}
    menu_verify_2snap_8_min: dict[str, float] = {}
    c5_arrays_per_snapshot: dict[str, int] = {}
    peak_mem_by_component: dict[str, Any] = {
        "component_0_pilot_dual_state_and_eval_cuda_delta_bytes": pilot_peak_cuda_bytes,
        "component_0_pilot_dual_state_param_opt_bytes": pilot_dual_state_param_opt_bytes,
        "component_1_train_peak_cuda_delta_bytes": arm_peak_cuda_delta_bytes,
        "component_2_setup_peak_host_bytes": int(c2_host_peak_bytes),
        "component_2_setup_peak_cuda_delta_bytes": c2_cuda_peak,
        "component_3_eval_peak_cuda_delta_bytes": {},
        "component_4_downstream_peak_cuda_delta_bytes": {},
        "component_5_verify_measured_recount_peak_cuda_delta_bytes": {},
    }

    snap_4k_ref = SMOKE_PAIRED_BASELINE_STEP if smoke else PAIRED_BASELINE_STEP
    h_ref = 24 if smoke else 50000
    ref_trace_lines = [
        json.dumps({"step": st, "loss": 1.5, "acc": 0.5}, sort_keys=True)
        for st in _expected_trace_steps(snap_4k_ref, h_ref)
    ]
    ref_trace_text = "\n".join(ref_trace_lines) + "\n"
    snap_fields = (
        "singles",
        "pairs",
        "downstream",
        "structure_cue_det_audit",
        "op_overlap_audit",
        "value_blind_audit",
        "gates",
        "controls",
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        if core_root is not None:
            active_core_root = core_root
            proj_bindings = {seed: dict(CORE_BINDINGS[CONFIRM_SEEDS[0]])}
            core_dev, core_meta = verify_and_load_bound_core(
                active_core_root, seed, device, bindings=proj_bindings
            )
            core_kind = "verified-I032-891601-B6b-B"
        else:
            active_core_root = td_p / "smoke_cores"
            cdir = active_core_root / "ec4-s2-891601-B6b-B"
            cdir.mkdir(parents=True, exist_ok=True)
            ana = ec6_run.build_analytical_b6b(891601, "cpu")
            torch.save(ana.state_dict(), cdir / "final.pt")
            (cdir / "report.json").write_text(json.dumps({"seed": 891601, "arm": "B6b-B"}) + "\n")
            proj_bindings = {
                seed: {
                    "core_seed": 891601,
                    "cell_name": "ec4-s2-891601-B6b-B",
                    "report_sha256": ec6_run.sha256_file(cdir / "report.json"),
                    "final_pt_sha256": ec6_run.sha256_file(cdir / "final.pt"),
                }
            }
            core_dev, core_meta = verify_and_load_bound_core(
                active_core_root, seed, device, bindings=proj_bindings
            )
            core_kind = "analytical-smoke-only"

        pool_full_dig = ec6.digest_pool(pool_full)
        pool_grp_dig = ec6.digest_pool(pool_grp)
        suite_dig = ec6_run._digest_eval_suite(suite_eval)

        for m_key in ("A", "B", "C"):
            ma = menu_arms(m_key)
            has_grp = "set-inducer-group-only" in ma["neural"]
            menu_setup_8_min[m_key] = (
                cold_bank_s
                + 8.0 * (pool_full_1_s + (pool_grp_1_s if has_grp else 0.0) + eval_suite_1_full_s)
            ) / 60.0

            # Measure BOTH 4k & final snapshots directly on full-size (formal) or smoke suite.
            s4k_res, c3_4k_s, c3_4k_pk, c4_4k_s, c4_4k_pk = _evaluate_snapshot_split_timings(
                suite_eval, models, pool_full, core_dev, seed, m_key, device, "4k"
            )
            sfn_res, c3_fn_s, c3_fn_pk, c4_fn_s, c4_fn_pk = _evaluate_snapshot_split_timings(
                suite_eval, models, pool_full, core_dev, seed, m_key, device, "final"
            )
            c3_2snap_s = (c3_4k_s + c3_fn_s) * eval_scale
            c4_2snap_s = (c4_4k_s + c4_fn_s) * eval_scale
            menu_eval_2snap_8_min[m_key] = (8.0 * c3_2snap_s) / 60.0
            menu_ds_2snap_8_min[m_key] = (8.0 * c4_2snap_s) / 60.0
            peak_mem_by_component["component_3_eval_peak_cuda_delta_bytes"][m_key] = max(
                c3_4k_pk, c3_fn_pk
            )
            peak_mem_by_component["component_4_downstream_peak_cuda_delta_bytes"][m_key] = max(
                c4_4k_pk, c4_fn_pk
            )
            c5_arrays_per_snapshot[m_key] = (
                len(sfn_res["singles_arrs"])
                + len(sfn_res["pairs_arrs"])
                + len(sfn_res["downstream_arrs"])
            )

            # Write REAL temp fixture & time ACTUAL recount_confirm_seed_cell (#6550).
            cell_dir = td_p / f"fixture_{m_key}" / f"ec6-x4r-{seed}-{PRIMARY_CORE_ARM}"
            cell_dir.mkdir(parents=True, exist_ok=True)
            b = proj_bindings[seed]
            proj_plan = {
                "name": f"ec6-x4r-{seed}-{PRIMARY_CORE_ARM}",
                "seed": int(seed),
                "core_seed": int(b["core_seed"]),
                "core_arm": PRIMARY_CORE_ARM,
                "core_cell_name": b["cell_name"],
                "core_report_sha256": b["report_sha256"],
                "core_final_pt_sha256": b["final_pt_sha256"],
                "menu": m_key,
                "paired_baseline_step": snap_4k_ref,
                "H_final": h_ref,
                "pilot_receipt_sha256": "0" * 64,
                "device": device,
                "smoke": bool(smoke),
                "pool_per_slice": pool_ps,
                "batch_size": batch_size,
                "code_hashes": _code_hashes(),
            }
            (cell_dir / "plan.json").write_text(
                json.dumps(proj_plan, indent=2, sort_keys=True) + "\n"
            )
            files: dict[str, str] = {}
            pcounts = {"frozen_core": ec6.count_params(core_dev)}
            for arm in ma["trainable"]:
                slug = ec6_run._arm_slug(arm)
                pcounts[arm] = ec6.count_params(models[arm])
                sd = {k: v.detach().cpu().clone() for k, v in models[arm].state_dict().items()}
                p4k = cell_dir / f"{slug}_4k.pt"
                pfn = cell_dir / f"{slug}_final.pt"
                trp = cell_dir / f"{slug}_trace.jsonl"
                torch.save(sd, p4k)
                torch.save(sd, pfn)
                trp.write_text(ref_trace_text)
                files[p4k.name] = ec6_run.sha256_file(p4k)
                files[pfn.name] = ec6_run.sha256_file(pfn)
                files[trp.name] = ec6_run.sha256_file(trp)
            for tag, res in (("4k", s4k_res), ("final", sfn_res)):
                sp = cell_dir / f"singles_{tag}.npz"
                pp = cell_dir / f"pairs_{tag}.npz"
                dp = cell_dir / f"downstream_{tag}.npz"
                np.savez_compressed(sp, **res["singles_arrs"])
                np.savez_compressed(pp, **res["pairs_arrs"])
                np.savez_compressed(dp, **res["downstream_arrs"])
                files[sp.name] = ec6_run.sha256_file(sp)
                files[pp.name] = ec6_run.sha256_file(pp)
                files[dp.name] = ec6_run.sha256_file(dp)
            rep_doc = {
                "schema": SCHEMA_REPORT,
                "name": proj_plan["name"],
                "seed": int(seed),
                "core_binding": core_meta,
                "menu": m_key,
                "paired_baseline_step": snap_4k_ref,
                "H_final": h_ref,
                "train_pool_digest": pool_full_dig,
                "train_pool_group_only_digest": pool_grp_dig if has_grp else None,
                "eval_suite_digest": suite_dig,
                "param_counts": pcounts,
                "files": files,
                "snapshot_4k": {k: s4k_res[k] for k in snap_fields},
                "snapshot_final": {k: sfn_res[k] for k in snap_fields},
            }
            (cell_dir / "report.json").write_text(
                json.dumps(rep_doc, indent=2, sort_keys=True) + "\n"
            )

            c5_pk = 0
            if device == "cuda":
                torch.cuda.synchronize()
                base_m = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            t_c5 = perf_counter()
            recount_confirm_seed_cell(cell_dir, active_core_root, proj_plan, bindings=proj_bindings)
            if device == "cuda":
                torch.cuda.synchronize()
                c5_pk = max(0, int(torch.cuda.max_memory_allocated() - base_m))
            c5_1seed_s = (perf_counter() - t_c5) * eval_scale
            menu_verify_2snap_8_min[m_key] = (8.0 * c5_1seed_s) / 60.0
            peak_mem_by_component["component_5_verify_measured_recount_peak_cuda_delta_bytes"][
                m_key
            ] = c5_pk

    horizons = list(LOCKABLE_HORIZONS)
    if horizon is not None and int(horizon) not in horizons:
        horizons.append(int(horizon))
        horizons.sort()

    prepriced_menus: dict[str, dict[str, dict[str, float]]] = {}
    for m_key in ("A", "B", "C"):
        ma = menu_arms(m_key)
        prepriced_menus[m_key] = {}
        ms_sum = sum(arm_ms_per_step[a] for a in ma["trainable"])
        for h_val in horizons:
            train_min = 8.0 * (ms_sum / 1000.0) * float(h_val) / 60.0
            setup_min = menu_setup_8_min[m_key]
            eval_min = menu_eval_2snap_8_min[m_key]
            ds_min = menu_ds_2snap_8_min[m_key]
            ver_min = menu_verify_2snap_8_min[m_key]
            run_total = train_min + setup_min + eval_min + ds_min + ver_min + sealed_overlap_1x_min
            prepriced_menus[m_key][str(h_val)] = {
                "c1_train_steps_min": round(train_min, 2),
                "c2_setup_data_gen_min": round(setup_min, 2),
                "c3_eval_singles_pairs_2snap_min": round(eval_min, 2),
                "c4_downstream_b6b_2snap_min": round(ds_min, 2),
                "c5_verify_recount_2snap_min": round(ver_min, 2),
                "sealed_overlap_audit_1x_min": round(sealed_overlap_1x_min, 2),
                "projected_run_total_min": round(run_total, 2),
                "projected_run_plus_standalone_verify_min": round(
                    run_total + ver_min + sealed_overlap_1x_min, 2
                ),
            }

    basis_tag = "smoke_scaled" if smoke else "measured_full_size"
    return {
        "schema": SCHEMA_PROJECT,
        "device": device,
        "projection_seed": int(seed),
        "bench_steps": int(steps),
        "pool_per_slice_benched": int(pool_ps),
        "eval_suite_size_benched": "smoke" if smoke else "full",
        "core_kind": core_kind,
        "smoke": bool(smoke),
        "reserved_confirm_seeds_accessed": False,
        "reporting_only_no_cap": True,
        "cold_table_bank_s": round(cold_bank_s, 3),
        "sealed_overlap_audit_1x_min": round(sealed_overlap_1x_min, 2),
        "c5_arrays_per_snapshot": c5_arrays_per_snapshot,
        "measurement_basis": {
            "c0_pilot_setup": f"untraced_{basis_tag}",
            "c0_pilot_train": "scaled_from_measured_ms_per_step",
            "c0_pilot_eval": basis_tag,
            "c1_train_steps": "scaled_from_measured_ms_per_step",
            "c2_setup_data_gen": f"untraced_{basis_tag}_1seed_x8",
            "c2_setup_host_peak_memory": f"separate_tracemalloc_pass_{basis_tag}",
            "c3_eval_singles_pairs_2snap": f"{basis_tag}_2snap_1seed_x8",
            "c4_downstream_b6b_2snap": f"{basis_tag}_2snap_1seed_x8",
            "c5_verify_recount_2snap": f"actual_recount_{basis_tag}_2snap_1seed_x8",
            "sealed_overlap_audit_1x": "scaled_from_disjoint_surrogate_smoke_x16",
        },
        "component_0_pilot_separate": {
            "arm": PRIMARY_NEURAL_ARM,
            "n_dev_seeds": len(PILOT_DEV_SEEDS),
            "ms_per_step": arm_ms_per_step[PRIMARY_NEURAL_ARM],
            "dual_state_and_eval_peak_cuda_delta_bytes": pilot_peak_cuda_bytes,
            "dual_state_param_opt_bytes": pilot_dual_state_param_opt_bytes,
            "setup_min": round(pilot_setup_min, 2),
            "train_per_10k_2seeds_min": round(pilot_train_10k_2seeds_min, 2),
            "eval_12ckpts_2seeds_min": round(pilot_eval_12ckpts_2seeds_min, 2),
            "worst_case_100k_total_min": round(pilot_100k_total_min, 2),
        },
        "component_1_arm_ms_per_step": arm_ms_per_step,
        "peak_memory_by_component": peak_mem_by_component,
        "prepriced_confirmation_menus_8_seeds_min": prepriced_menus,
        "projection_notes": {
            "pilot_separate": (
                "Component 0 (pilot) is transformer-inducer only on 2 dev seeds up to 100k "
                "steps + 12 train-family check evals; peak CUDA spans dual dev states + eval."
            ),
            "confirmation_snapshots": (
                "Components 3, 4, and 5 directly measure BOTH 4k and H_final snapshots on "
                "non-reserved seed 891694; C5 directly runs recount_confirm_seed_cell on a "
                "representative temp fixture with all NPZ arrays & traces."
            ),
            "excluded_overhead": (
                "Excludes one-time I-032 Stage 1/2 manifest verification per CLI invocation."
            ),
        },
        "code_hashes": _code_hashes(),
    }


# --- 7. Confirmation training, evaluation, full recount, and aggregation (#6538, #6542) ---


def _train_two_snapshots(
    model: torch.nn.Module,
    arm: str,
    pool: list[ec6.Episode],
    seed: int,
    snap_4k_step: int,
    h_final: int,
    batch_size: int,
    device: str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], list[str]]:
    """Train one continuous unchanged I-034 trajectory, snapshotting at snap_4k_step and H_final."""
    if not (0 < snap_4k_step < h_final):
        raise ValueError(f"Need 0 < snap_4k_step ({snap_4k_step}) < h_final ({h_final})")
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed * 53 + 17001)
    n_pool = len(pool)
    snap_4k: dict[str, torch.Tensor] | None = None
    trace_lines: list[str] = []

    for step in range(1, h_final + 1):
        idxs = rng.integers(0, n_pool, size=batch_size)
        batch_eps = [ec6.relabel_episode(pool[int(k)], rng) for k in idxs]
        obs_x, obs_m, q_x, tgt = ec6.encode_episodes(batch_eps)
        tgt_t = torch.from_numpy(tgt).to(device)
        if arm == "query-only-prior":
            logits = model(torch.from_numpy(q_x).to(device))
            loss = F.cross_entropy(logits, tgt_t)
        elif arm == "structure-cue-audit":
            sx = torch.from_numpy(ec6.extract_structure_features(batch_eps)).to(device)
            logits = model(sx)
            matched_idx = [
                i
                for i, e in enumerate(batch_eps)
                if e.slice_name in ("d1_partial_line", "d1_partial_ambig", "d2_hop1", "d2_ambig")
            ]
            if matched_idx:
                idx_t = torch.tensor(matched_idx, dtype=torch.long, device=device)
                is_det = (tgt_t[idx_t] < ec6.ABSTAIN_CLASS).float()
                loss_det = F.binary_cross_entropy_with_logits(
                    model.forward_det(sx[idx_t]), is_det
                )
            else:
                loss_det = torch.tensor(0.0, device=device)
            loss = F.cross_entropy(logits, tgt_t) + loss_det
        else:
            logits = model(
                torch.from_numpy(obs_x).to(device),
                torch.from_numpy(obs_m).to(device),
                torch.from_numpy(q_x).to(device),
            )
            loss = F.cross_entropy(logits, tgt_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        log_every = 400 if step <= 4000 else 2000
        if step == 1 or step % log_every == 0 or step in (snap_4k_step, h_final):
            acc = float((logits.argmax(-1) == tgt_t).float().mean().item())
            trace_lines.append(
                json.dumps(
                    {"step": step, "loss": round(float(loss.item()), 5), "acc": round(acc, 4)},
                    sort_keys=True,
                )
            )
        if step == snap_4k_step:
            snap_4k = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.eval()
    assert snap_4k is not None
    snap_final = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return snap_4k, snap_final, trace_lines


def _evaluate_snapshot(
    suite: dict[str, Any],
    models: dict[str, torch.nn.Module],
    pool_full: list[ec6.Episode],
    core: torch.nn.Module,
    seed: int,
    menu: str,
    device: str,
    snap_tag: str,
) -> dict[str, Any]:
    """Evaluate one snapshot; downstream reuses exact saved slice predictions (#6542)."""
    ma = menu_arms(menu)
    singles_arrs: dict[str, np.ndarray] = {}
    pairs_arrs: dict[str, np.ndarray] = {}
    singles_metrics: dict[str, dict[str, dict[str, Any]]] = {
        a: {f: {} for f in ec6.FAMILIES_TEST} for a in ma["all_eval"]
    }
    pairs_metrics: dict[str, dict[str, dict[str, Any]]] = {
        a: {f: {} for f in ec6.FAMILIES_TEST} for a in ma["all_eval"]
    }
    snap_off = 0 if snap_tag == "4k" else 10007
    shuffle_rng = np.random.default_rng(seed * 211 + 706281 + snap_off)

    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            eps = suite["singles"][(fam, sn)]
            tgts = np.array([e.target for e in eps], dtype=np.int64)
            supp = ec6.compute_support_sizes(eps)
            singles_arrs[f"gt__{fam}__{sn}__targets"] = tgts
            singles_arrs[f"gt__{fam}__{sn}__support_size"] = supp
            is_amb = sn in ec6.SLICES_AMBIG
            for arm in ma["all_eval"]:
                preds, confs, ab_p = _predict_arm_x4r(
                    arm, eps, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=sn
                )
                singles_arrs[f"{arm}__{fam}__{sn}__preds"] = preds
                singles_arrs[f"{arm}__{fam}__{sn}__confs"] = confs
                singles_arrs[f"{arm}__{fam}__{sn}__abstain_probs"] = ab_p
                sc = ec6.score_single_predictions(preds, confs, tgts, is_ambiguous=is_amb)
                if arm == "structure-cue-audit":
                    bin_det = ec6.predict_structure_cue_binary_det(models[arm], eps, device)
                    singles_arrs[f"{arm}__{fam}__{sn}__bin_det"] = bin_det
                if arm == "query-only-prior" and not is_amb:
                    fv = ec6.predict_query_prior_forced_val(models[arm], eps, device)
                    singles_arrs[f"{arm}__{fam}__{sn}__forced_val"] = fv
                    sc["forced_commit_value_acc"] = float(np.mean(fv == tgts))
                singles_metrics[arm][fam][sn] = sc

        for pn in ec6.SLICES_PAIR:
            peps = suite["pairs"][(fam, pn)]
            ea = [e for p in peps for e in p.side_a]
            eb = [e for p in peps for e in p.side_b]
            pairs_arrs[f"gt__{fam}__{pn}__ta"] = np.array([e.target for e in ea], dtype=np.int64)
            pairs_arrs[f"gt__{fam}__{pn}__tb"] = np.array([e.target for e in eb], dtype=np.int64)
            for arm in ma["all_eval"]:
                pa, _, _ = _predict_arm_x4r(
                    arm, ea, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=pn
                )
                pb, _, _ = _predict_arm_x4r(
                    arm, eb, models, pool_full, device, shuffle_rng=shuffle_rng, slice_name=pn
                )
                pairs_arrs[f"{arm}__{fam}__{pn}__pa"] = pa
                pairs_arrs[f"{arm}__{fam}__{pn}__pb"] = pb
                pairs_metrics[arm][fam][pn] = _score_pair_eps(pa, pb, peps, pn)

    # Reuse exact saved slice predictions for downstream (matching recount, #6542).
    ds_eps = ec6_run._downstream_episodes(suite)
    ds_metrics: dict[str, Any] = {}
    ds_arrs: dict[str, np.ndarray] = {}
    for arm in ma["downstream"]:
        p_ds = np.concatenate(
            [
                singles_arrs[f"{arm}__{fam}__{sn}__preds"]
                for fam in ec6.FAMILIES_TEST
                for sn in ("d1_partial_line", "d2_hop1")
            ]
        )
        dsm, raw = ec6.evaluate_downstream_masked(core, ds_eps, p_ds, seed, device)
        ds_metrics[arm] = dsm
        if "gt__tgt_answer" not in ds_arrs:
            ds_arrs["gt__tgt_answer"] = raw["ds_tgt"].answer_gt
            ds_arrs["gt__tgt_lengths"] = raw["ds_tgt"].lengths
            ds_arrs["gt__tgt_route"] = raw["ds_tgt"].route_gt
            ds_arrs["gt__ret_answer"] = raw["ds_ret"].answer_gt
            ds_arrs["gt__ret_lengths"] = raw["ds_ret"].lengths
            ds_arrs["gt__ret_route"] = raw["ds_ret"].route_gt
        for rtag in ec6_run.DS_ROLLOUT_TAGS:
            for k in ec6_run.DS_ROLLOUT_FIELDS:
                ds_arrs[f"{arm}__{rtag}__{k}"] = raw[rtag][k]

    struct_audit = ec6_run._score_structure_cue_det_audit(singles_arrs, suite)
    op_overlap_audit = ec6_run._score_op_overlap_audit(singles_arrs, suite)
    value_blind_audit = ec6_run._score_value_blind_audit(singles_arrs, suite)
    gates = {
        arm: ec6_run._score_arm_seed_gates(
            arm, singles_metrics[arm], pairs_metrics[arm], ds_metrics.get(arm)
        )
        for arm in ma["all_eval"]
    }
    ctrl = ec6_run._evaluate_seed_controls(
        singles_metrics,
        pairs_metrics,
        ds_metrics["exact-solver"],
        struct_audit,
        op_overlap_audit,
        value_blind_audit,
    )
    removed_target_all_arms_ok = all(
        ds_metrics[arm]["removed_target"]["explicit_missing_rate"] == 1.0
        and ds_metrics[arm]["removed_target"]["joint_rate"] == 0.0
        for arm in ma["downstream"]
    )
    ctrl["removed_target_all_arms_ok"] = removed_target_all_arms_ok
    ctrl["seed_valid"] = bool(ctrl["seed_valid"] and removed_target_all_arms_ok)

    return {
        "singles": singles_metrics,
        "pairs": pairs_metrics,
        "downstream": ds_metrics,
        "structure_cue_det_audit": struct_audit,
        "op_overlap_audit": op_overlap_audit,
        "value_blind_audit": value_blind_audit,
        "gates": gates,
        "controls": ctrl,
        "singles_arrs": singles_arrs,
        "pairs_arrs": pairs_arrs,
        "downstream_arrs": ds_arrs,
    }


def _validate_trace_file(trace_path: Path, snap_4k_step: int, h_final: int) -> None:
    """Validate exact training trace step schedule and finite loss/acc values (#6538)."""
    if not trace_path.is_file():
        raise ValueError(f"Missing required trace file: {trace_path}")
    lines = [ln for ln in trace_path.read_text().splitlines() if ln.strip()]
    exp_steps = _expected_trace_steps(snap_4k_step, h_final)
    if len(lines) != len(exp_steps):
        raise ValueError(
            f"Trace length mismatch in {trace_path}: {len(lines)} != {len(exp_steps)}"
        )
    for idx, (ln, exp_st) in enumerate(zip(lines, exp_steps)):
        rec = _parse_json_line_strict(ln, f"{trace_path}:{idx + 1}")
        st = rec.get("step")
        if not _is_strict_int(st) or st != exp_st:
            raise ValueError(f"Trace step mismatch in {trace_path}:{idx + 1}: {st!r} != {exp_st}")
        loss_v = rec.get("loss")
        acc_v = rec.get("acc")
        if not isinstance(loss_v, (int, float)) or isinstance(loss_v, bool):
            raise ValueError(f"Invalid trace loss in {trace_path}:{idx + 1}")
        if not isinstance(acc_v, (int, float)) or isinstance(acc_v, bool):
            raise ValueError(f"Invalid trace acc in {trace_path}:{idx + 1}")
        if not (math.isfinite(float(loss_v)) and math.isfinite(float(acc_v))):
            raise ValueError(f"Non-finite trace value in {trace_path}:{idx + 1}")
        if not (0.0 <= float(acc_v) <= 1.0):
            raise ValueError(f"Trace acc out of [0,1] in {trace_path}:{idx + 1}: {acc_v}")


def run_confirm_seed_cell(
    root: Path,
    core_root: Path,
    plan: dict[str, Any],
    *,
    bindings: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Execute one confirmation seed with paired 4k + H_final snapshots."""
    seed = int(plan["seed"])
    _forbid_confirm_seeds_in_smoke([seed], bool(plan["smoke"]))
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    device = plan["device"]
    menu = str(plan["menu"])
    ma = menu_arms(menu)
    core, core_meta = verify_and_load_bound_core(core_root, seed, device, bindings=bindings)

    pool_full, _ = ec6.generate_train_pool(
        seed, per_slice=plan["pool_per_slice"], group_only=False
    )
    pool_grp: list[ec6.Episode] | None = None
    if "set-inducer-group-only" in ma["neural"]:
        pool_grp, _ = ec6.generate_train_pool(
            seed, per_slice=plan["pool_per_slice"], group_only=True
        )
    suite = ec6.generate_eval_suite(seed, smoke=plan["smoke"])

    models_4k: dict[str, torch.nn.Module] = {}
    models_final: dict[str, torch.nn.Module] = {}
    param_counts = {"frozen_core": ec6.count_params(core)}
    files: dict[str, str] = {}

    for arm in ma["trainable"]:
        slug = ec6_run._arm_slug(arm)
        m = ec6.build_inducer(arm, seed, device)
        param_counts[arm] = ec6.count_params(m)
        pool_use = pool_grp if arm == "set-inducer-group-only" else pool_full
        assert pool_use is not None
        s4k, sfin, trace_lines = _train_two_snapshots(
            m,
            arm,
            pool_use,
            seed,
            int(plan["paired_baseline_step"]),
            int(plan["H_final"]),
            int(plan["batch_size"]),
            device,
        )
        p4k = out / f"{slug}_4k.pt"
        pfin = out / f"{slug}_final.pt"
        tr_p = out / f"{slug}_trace.jsonl"
        torch.save(s4k, p4k)
        torch.save(sfin, pfin)
        tr_p.write_text("\n".join(trace_lines) + "\n")
        files[p4k.name] = ec6_run.sha256_file(p4k)
        files[pfin.name] = ec6_run.sha256_file(pfin)
        files[tr_p.name] = ec6_run.sha256_file(tr_p)

        m4 = ec6.build_inducer(arm, seed, device)
        m4.load_state_dict(s4k, strict=True)
        m4.eval()
        models_4k[arm] = m4

        mf = ec6.build_inducer(arm, seed, device)
        mf.load_state_dict(sfin, strict=True)
        mf.eval()
        models_final[arm] = mf

    snap_4k_res = _evaluate_snapshot(suite, models_4k, pool_full, core, seed, menu, device, "4k")
    snap_fin_res = _evaluate_snapshot(
        suite, models_final, pool_full, core, seed, menu, device, "final"
    )

    for tag, res in (("4k", snap_4k_res), ("final", snap_fin_res)):
        sp = out / f"singles_{tag}.npz"
        pp = out / f"pairs_{tag}.npz"
        dp = out / f"downstream_{tag}.npz"
        np.savez_compressed(sp, **res["singles_arrs"])
        np.savez_compressed(pp, **res["pairs_arrs"])
        np.savez_compressed(dp, **res["downstream_arrs"])
        files[sp.name] = ec6_run.sha256_file(sp)
        files[pp.name] = ec6_run.sha256_file(pp)
        files[dp.name] = ec6_run.sha256_file(dp)

    snap_fields = (
        "singles",
        "pairs",
        "downstream",
        "structure_cue_det_audit",
        "op_overlap_audit",
        "value_blind_audit",
        "gates",
        "controls",
    )
    rep = {
        "schema": SCHEMA_REPORT,
        "name": plan["name"],
        "seed": seed,
        "core_binding": core_meta,
        "menu": menu,
        "paired_baseline_step": int(plan["paired_baseline_step"]),
        "H_final": int(plan["H_final"]),
        "train_pool_digest": ec6.digest_pool(pool_full),
        "train_pool_group_only_digest": ec6.digest_pool(pool_grp) if pool_grp else None,
        "eval_suite_digest": ec6_run._digest_eval_suite(suite),
        "param_counts": param_counts,
        "files": files,
        "snapshot_4k": {k: snap_4k_res[k] for k in snap_fields},
        "snapshot_final": {k: snap_fin_res[k] for k in snap_fields},
    }
    (out / "report.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")


def recount_confirm_seed_cell(
    out: Path,
    core_root: Path,
    plan: dict[str, Any],
    *,
    bindings: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Independent offline recount deriving required files/traces & comparing all report fields."""
    seed = int(plan["seed"])
    _forbid_confirm_seeds_in_smoke([seed], bool(plan["smoke"]))
    saved_plan = _load_json_strict(out / "plan.json")
    if saved_plan != plan:
        raise ValueError(f"plan.json mismatch in {out}")
    rep = _load_json_strict(out / "report.json")
    menu = str(plan["menu"])
    device = plan["device"]
    ma = menu_arms(menu)
    snap_4k_step = int(plan["paired_baseline_step"])
    h_final = int(plan["H_final"])

    # Verify report identity fields against plan (#6538).
    if rep.get("schema") != SCHEMA_REPORT:
        raise ValueError(f"report schema mismatch in {out}")
    if rep.get("name") != plan["name"]:
        raise ValueError(f"report name mismatch in {out}")
    if rep.get("seed") != seed:
        raise ValueError(f"report seed mismatch in {out}")
    if rep.get("menu") != menu:
        raise ValueError(f"report menu mismatch in {out}")
    if rep.get("paired_baseline_step") != snap_4k_step:
        raise ValueError(f"report paired_baseline_step mismatch in {out}")
    if rep.get("H_final") != h_final:
        raise ValueError(f"report H_final mismatch in {out}")

    core, core_meta = verify_and_load_bound_core(core_root, seed, device, bindings=bindings)
    if rep.get("core_binding") != core_meta:
        raise ValueError(f"core_binding metadata mismatch in {out}")

    # Derive EXACT required manifest files from plan/menu — NEVER trust rep["files"] keys (#6538).
    expected_files: set[str] = {
        "singles_4k.npz",
        "pairs_4k.npz",
        "downstream_4k.npz",
        "singles_final.npz",
        "pairs_final.npz",
        "downstream_final.npz",
    }
    for arm in ma["trainable"]:
        slug = ec6_run._arm_slug(arm)
        expected_files.add(f"{slug}_4k.pt")
        expected_files.add(f"{slug}_final.pt")
        expected_files.add(f"{slug}_trace.jsonl")

    rep_files = rep.get("files")
    if not isinstance(rep_files, dict) or set(rep_files.keys()) != expected_files:
        raise ValueError(f"report.files manifest key set mismatch in {out}")
    for fname in sorted(expected_files):
        fp = out / fname
        if not fp.is_file():
            raise ValueError(f"missing receipt file {fp}")
        if ec6_run.sha256_file(fp) != rep_files[fname]:
            raise ValueError(f"sha256 mismatch for {fp}")

    # Validate every training trace schedule & finite values (#6538).
    for arm in ma["trainable"]:
        slug = ec6_run._arm_slug(arm)
        _validate_trace_file(out / f"{slug}_trace.jsonl", snap_4k_step, h_final)

    pool_full, _ = ec6.generate_train_pool(
        seed, per_slice=plan["pool_per_slice"], group_only=False
    )
    if ec6.digest_pool(pool_full) != rep.get("train_pool_digest"):
        raise ValueError(f"train_pool_digest mismatch in {out}")
    if "set-inducer-group-only" in ma["neural"]:
        pool_grp, _ = ec6.generate_train_pool(
            seed, per_slice=plan["pool_per_slice"], group_only=True
        )
        if ec6.digest_pool(pool_grp) != rep.get("train_pool_group_only_digest"):
            raise ValueError(f"train_pool_group_only_digest mismatch in {out}")
    elif rep.get("train_pool_group_only_digest") is not None:
        raise ValueError(f"unexpected train_pool_group_only_digest in {out}")

    suite = ec6.generate_eval_suite(seed, smoke=plan["smoke"])
    if ec6_run._digest_eval_suite(suite) != rep.get("eval_suite_digest"):
        raise ValueError(f"eval_suite_digest mismatch in {out}")

    ds_eps = ec6_run._downstream_episodes(suite)
    expected_param_counts: dict[str, int] = {"frozen_core": ec6.count_params(core)}
    recounted_snaps: dict[str, Any] = {}

    for tag in ("4k", "final"):
        s_npz = np.load(out / f"singles_{tag}.npz")
        p_npz = np.load(out / f"pairs_{tag}.npz")
        d_npz = np.load(out / f"downstream_{tag}.npz")
        s_arrs = {k: s_npz[k] for k in s_npz.files}
        p_arrs = {k: p_npz[k] for k in p_npz.files}
        d_arrs = {k: d_npz[k] for k in d_npz.files}

        exp_s: set[str] = set()
        for fam in ec6.FAMILIES_TEST:
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
                exp_s.add(f"gt__{fam}__{sn}__targets")
                exp_s.add(f"gt__{fam}__{sn}__support_size")
                is_amb = sn in ec6.SLICES_AMBIG
                for arm in ma["all_eval"]:
                    exp_s.add(f"{arm}__{fam}__{sn}__preds")
                    exp_s.add(f"{arm}__{fam}__{sn}__confs")
                    exp_s.add(f"{arm}__{fam}__{sn}__abstain_probs")
                    if arm == "structure-cue-audit":
                        exp_s.add(f"{arm}__{fam}__{sn}__bin_det")
                    if arm == "query-only-prior" and not is_amb:
                        exp_s.add(f"{arm}__{fam}__{sn}__forced_val")
        if set(s_arrs.keys()) != exp_s:
            raise ValueError(f"singles_{tag}.npz key set mismatch in {out}")

        exp_p: set[str] = set()
        for fam in ec6.FAMILIES_TEST:
            for pn in ec6.SLICES_PAIR:
                exp_p.add(f"gt__{fam}__{pn}__ta")
                exp_p.add(f"gt__{fam}__{pn}__tb")
                for arm in ma["all_eval"]:
                    exp_p.add(f"{arm}__{fam}__{pn}__pa")
                    exp_p.add(f"{arm}__{fam}__{pn}__pb")
        if set(p_arrs.keys()) != exp_p:
            raise ValueError(f"pairs_{tag}.npz key set mismatch in {out}")

        exp_d = {
            "gt__tgt_answer",
            "gt__tgt_lengths",
            "gt__tgt_route",
            "gt__ret_answer",
            "gt__ret_lengths",
            "gt__ret_route",
        }
        for arm in ma["downstream"]:
            for rtag in ec6_run.DS_ROLLOUT_TAGS:
                for k in ec6_run.DS_ROLLOUT_FIELDS:
                    exp_d.add(f"{arm}__{rtag}__{k}")
        if set(d_arrs.keys()) != exp_d:
            raise ValueError(f"downstream_{tag}.npz key set mismatch in {out}")

        snap_models: dict[str, torch.nn.Module] = {}
        for arm in ma["trainable"]:
            slug = ec6_run._arm_slug(arm)
            m = ec6.build_inducer(arm, seed, device)
            st = torch.load(out / f"{slug}_{tag}.pt", map_location=device, weights_only=True)
            m.load_state_dict(st, strict=True)
            m.eval()
            snap_models[arm] = m
            expected_param_counts[arm] = ec6.count_params(m)

        snap_off = 0 if tag == "4k" else 10007
        shuf_rng = np.random.default_rng(seed * 211 + 706281 + snap_off)

        for fam in ec6.FAMILIES_TEST:
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
                eps = suite["singles"][(fam, sn)]
                tgts = np.array([e.target for e in eps], dtype=np.int64)
                supp = ec6.compute_support_sizes(eps)
                ec6_run._assert_exact_array(
                    s_arrs[f"gt__{fam}__{sn}__targets"], tgts, f"{tag}/{fam}/{sn}/targets"
                )
                ec6_run._assert_exact_array(
                    s_arrs[f"gt__{fam}__{sn}__support_size"], supp, f"{tag}/{fam}/{sn}/supp"
                )
                is_amb = sn in ec6.SLICES_AMBIG
                for arm in ma["all_eval"]:
                    preds, confs, ab_p = _predict_arm_x4r(
                        arm, eps, snap_models, pool_full, device,
                        shuffle_rng=shuf_rng, slice_name=sn,
                    )
                    ec6_run._assert_exact_array(
                        s_arrs[f"{arm}__{fam}__{sn}__preds"], preds, f"{tag}/{arm}/{sn}/preds"
                    )
                    ec6_run._assert_exact_array(
                        s_arrs[f"{arm}__{fam}__{sn}__confs"], confs, f"{tag}/{arm}/{sn}/confs"
                    )
                    ec6_run._assert_exact_array(
                        s_arrs[f"{arm}__{fam}__{sn}__abstain_probs"],
                        ab_p,
                        f"{tag}/{arm}/{sn}/ab_p",
                    )
                    if arm == "structure-cue-audit":
                        bd = ec6.predict_structure_cue_binary_det(snap_models[arm], eps, device)
                        ec6_run._assert_exact_array(
                            s_arrs[f"{arm}__{fam}__{sn}__bin_det"], bd, f"{tag}/{arm}/{sn}/bin_det"
                        )
                    if arm == "query-only-prior" and not is_amb:
                        fv = ec6.predict_query_prior_forced_val(snap_models[arm], eps, device)
                        ec6_run._assert_exact_array(
                            s_arrs[f"{arm}__{fam}__{sn}__forced_val"],
                            fv,
                            f"{tag}/{arm}/{sn}/forced_val",
                        )

            for pn in ec6.SLICES_PAIR:
                peps = suite["pairs"][(fam, pn)]
                ea = [e for p in peps for e in p.side_a]
                eb = [e for p in peps for e in p.side_b]
                ec6_run._assert_exact_array(
                    p_arrs[f"gt__{fam}__{pn}__ta"],
                    np.array([e.target for e in ea], dtype=np.int64),
                    f"{tag}/{fam}/{pn}/ta",
                )
                ec6_run._assert_exact_array(
                    p_arrs[f"gt__{fam}__{pn}__tb"],
                    np.array([e.target for e in eb], dtype=np.int64),
                    f"{tag}/{fam}/{pn}/tb",
                )
                for arm in ma["all_eval"]:
                    pa, _, _ = _predict_arm_x4r(
                        arm, ea, snap_models, pool_full, device,
                        shuffle_rng=shuf_rng, slice_name=pn,
                    )
                    pb, _, _ = _predict_arm_x4r(
                        arm, eb, snap_models, pool_full, device,
                        shuffle_rng=shuf_rng, slice_name=pn,
                    )
                    ec6_run._assert_exact_array(
                        p_arrs[f"{arm}__{fam}__{pn}__pa"], pa, f"{tag}/{arm}/{pn}/pa"
                    )
                    ec6_run._assert_exact_array(
                        p_arrs[f"{arm}__{fam}__{pn}__pb"], pb, f"{tag}/{arm}/{pn}/pb"
                    )

        re_ds: dict[str, Any] = {}
        gt_checked = False
        for arm in ma["downstream"]:
            p_ds = np.concatenate(
                [
                    s_arrs[f"{arm}__{fam}__{sn}__preds"]
                    for fam in ec6.FAMILIES_TEST
                    for sn in ("d1_partial_line", "d2_hop1")
                ]
            )
            dsm, raw = ec6.evaluate_downstream_masked(core, ds_eps, p_ds, seed, device)
            re_ds[arm] = dsm
            if not gt_checked:
                ec6_run._assert_exact_array(
                    d_arrs["gt__tgt_answer"], raw["ds_tgt"].answer_gt, f"{tag}/gt__tgt_answer"
                )
                ec6_run._assert_exact_array(
                    d_arrs["gt__tgt_lengths"], raw["ds_tgt"].lengths, f"{tag}/gt__tgt_lengths"
                )
                ec6_run._assert_exact_array(
                    d_arrs["gt__tgt_route"], raw["ds_tgt"].route_gt, f"{tag}/gt__tgt_route"
                )
                ec6_run._assert_exact_array(
                    d_arrs["gt__ret_answer"], raw["ds_ret"].answer_gt, f"{tag}/gt__ret_answer"
                )
                ec6_run._assert_exact_array(
                    d_arrs["gt__ret_lengths"], raw["ds_ret"].lengths, f"{tag}/gt__ret_lengths"
                )
                ec6_run._assert_exact_array(
                    d_arrs["gt__ret_route"], raw["ds_ret"].route_gt, f"{tag}/gt__ret_route"
                )
                gt_checked = True
            for rtag in ec6_run.DS_ROLLOUT_TAGS:
                for k in ec6_run.DS_ROLLOUT_FIELDS:
                    ec6_run._assert_exact_array(
                        d_arrs[f"{arm}__{rtag}__{k}"], raw[rtag][k], f"{tag}/{arm}/{rtag}/{k}"
                    )

        re_singles: dict[str, dict[str, dict[str, Any]]] = {
            a: {f: {} for f in ec6.FAMILIES_TEST} for a in ma["all_eval"]
        }
        re_pairs: dict[str, dict[str, dict[str, Any]]] = {
            a: {f: {} for f in ec6.FAMILIES_TEST} for a in ma["all_eval"]
        }
        for fam in ec6.FAMILIES_TEST:
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
                is_amb = sn in ec6.SLICES_AMBIG
                tgts = s_arrs[f"gt__{fam}__{sn}__targets"]
                for arm in ma["all_eval"]:
                    sc = ec6.score_single_predictions(
                        s_arrs[f"{arm}__{fam}__{sn}__preds"],
                        s_arrs[f"{arm}__{fam}__{sn}__confs"],
                        tgts,
                        is_ambiguous=is_amb,
                    )
                    if arm == "query-only-prior" and not is_amb:
                        fv = s_arrs[f"{arm}__{fam}__{sn}__forced_val"]
                        sc["forced_commit_value_acc"] = float(np.mean(fv == tgts))
                    re_singles[arm][fam][sn] = sc
            for pn in ec6.SLICES_PAIR:
                peps = suite["pairs"][(fam, pn)]
                for arm in ma["all_eval"]:
                    re_pairs[arm][fam][pn] = _score_pair_eps(
                        p_arrs[f"{arm}__{fam}__{pn}__pa"],
                        p_arrs[f"{arm}__{fam}__{pn}__pb"],
                        peps,
                        pn,
                    )

        st_aud = ec6_run._score_structure_cue_det_audit(s_arrs, suite)
        op_aud = ec6_run._score_op_overlap_audit(s_arrs, suite)
        vb_aud = ec6_run._score_value_blind_audit(s_arrs, suite)
        gates = {
            arm: ec6_run._score_arm_seed_gates(
                arm, re_singles[arm], re_pairs[arm], re_ds.get(arm)
            )
            for arm in ma["all_eval"]
        }
        ctrl = ec6_run._evaluate_seed_controls(
            re_singles, re_pairs, re_ds["exact-solver"], st_aud, op_aud, vb_aud
        )
        rem_ok = all(
            re_ds[arm]["removed_target"]["explicit_missing_rate"] == 1.0
            and re_ds[arm]["removed_target"]["joint_rate"] == 0.0
            for arm in ma["downstream"]
        )
        ctrl["removed_target_all_arms_ok"] = rem_ok
        ctrl["seed_valid"] = bool(ctrl["seed_valid"] and rem_ok)

        snap_rebuilt = {
            "singles": re_singles,
            "pairs": re_pairs,
            "downstream": re_ds,
            "structure_cue_det_audit": st_aud,
            "op_overlap_audit": op_aud,
            "value_blind_audit": vb_aud,
            "gates": gates,
            "controls": ctrl,
        }
        # Compare EVERY saved report metric & audit against independent replay (#6538).
        snap_rebuilt_json = json.loads(json.dumps(snap_rebuilt, sort_keys=True, allow_nan=False))
        saved_snap = rep.get(f"snapshot_{tag}")
        if saved_snap != snap_rebuilt_json:
            raise ValueError(f"Saved report snapshot_{tag} disagrees with independent replay")
        recounted_snaps[tag] = snap_rebuilt_json

    if rep.get("param_counts") != expected_param_counts:
        raise ValueError(f"report param_counts mismatch in {out}")

    return {
        "name": plan["name"],
        "seed": seed,
        "core_binding": core_meta,
        "menu": menu,
        "paired_baseline_step": snap_4k_step,
        "H_final": h_final,
        "report_sha256": ec6_run.sha256_file(out / "report.json"),
        "snapshot_4k": recounted_snaps["4k"],
        "snapshot_final": recounted_snaps["final"],
    }


def aggregate_x4r_decision(
    rows: list[dict[str, Any]],
    overlap_audit: dict[str, Any],
    menu: str,
    *,
    smoke: bool = False,
    expected_h_final: int | None = None,
) -> dict[str, Any]:
    """Aggregate X4-R gates, enforce 8 distinct locked seeds in full mode, gate paired deltas."""
    if not rows:
        raise ValueError("empty rows in aggregate_x4r_decision")
    ma = menu_arms(menu)
    row_seeds = [int(r["seed"]) for r in rows]
    _forbid_confirm_seeds_in_smoke(row_seeds, smoke)
    if len(set(row_seeds)) != len(row_seeds):
        raise ValueError(f"Duplicate seeds in aggregate_x4r_decision: {row_seeds}")
    if not smoke:
        if len(row_seeds) != len(CONFIRM_SEEDS) or set(row_seeds) != CONFIRM_SEED_SET:
            raise ValueError(
                f"Full aggregation requires all 8 distinct locked CONFIRM_SEEDS, got {row_seeds}"
            )
    else:
        if not set(row_seeds).issubset(set(SMOKE_TEST_SEEDS)):
            raise ValueError(f"Smoke aggregation requires SMOKE_TEST_SEEDS, got {row_seeds}")

    for r in rows:
        if r.get("menu") != menu:
            raise ValueError(f"Row seed {r['seed']} menu {r.get('menu')!r} != {menu!r}")
        if expected_h_final is not None and int(r["H_final"]) != int(expected_h_final):
            raise ValueError(
                f"Row seed {r['seed']} H_final {r['H_final']} != {expected_h_final}"
            )

    n_seeds = len(rows)
    gate_min = 7 if (not smoke) else n_seeds

    final_controls_ok = all(r["snapshot_final"]["controls"]["seed_valid"] for r in rows)
    controls_4k_ok = all(r["snapshot_4k"]["controls"]["seed_valid"] for r in rows)
    exact_stage_b_ok = all(
        r["snapshot_final"]["gates"]["exact-solver"]["stage_b_pass"] for r in rows
    )
    run_valid = bool(overlap_audit.get("overlap_ok") and final_controls_ok and exact_stage_b_ok)
    # Require BOTH run_valid AND valid 4k controls for paired_deltas_validated (#6538).
    paired_deltas_validated = bool(run_valid and controls_4k_ok)
    if paired_deltas_validated:
        paired_status = "validated"
    elif not run_valid:
        paired_status = "descriptive_only_unvalidated_run_invalid"
    else:
        paired_status = "descriptive_only_unvalidated_4k"

    arms_out: dict[str, Any] = {}
    for arm in ma["all_eval"]:
        sa_seeds = [
            r["seed"] for r in rows if r["snapshot_final"]["gates"][arm]["stage_a_pass"]
        ]
        sb_seeds = [
            r["seed"] for r in rows if r["snapshot_final"]["gates"][arm]["stage_b_pass"]
        ]
        sa_thr = len(sa_seeds) >= gate_min
        sb_thr = len(sb_seeds) >= gate_min

        d1_deltas = [
            float(
                np.mean(
                    [
                        r["snapshot_final"]["singles"][arm][f]["d1_partial_line"]["exact_acc"]
                        - r["snapshot_4k"]["singles"][arm][f]["d1_partial_line"]["exact_acc"]
                        for f in ec6.FAMILIES_TEST
                    ]
                )
            )
            for r in rows
        ]
        d2_deltas = [
            float(
                np.mean(
                    [
                        r["snapshot_final"]["singles"][arm][f]["d2_hop1"]["exact_acc"]
                        - r["snapshot_4k"]["singles"][arm][f]["d2_hop1"]["exact_acc"]
                        for f in ec6.FAMILIES_TEST
                    ]
                )
            )
            for r in rows
        ]
        arms_out[arm] = {
            "n_seeds": n_seeds,
            "stage_a_n_pass": len(sa_seeds),
            "stage_a_pass_seeds": sa_seeds,
            "stage_a_threshold_pass": sa_thr,
            "stage_a_valid_pass": bool(run_valid and sa_thr),
            "stage_b_n_pass": len(sb_seeds),
            "stage_b_pass_seeds": sb_seeds,
            "stage_b_threshold_pass": sb_thr,
            "stage_b_valid_pass": bool(run_valid and sb_thr),
            "paired_delta_d1_partial_mean": round(float(np.mean(d1_deltas)), 6),
            "paired_delta_d2_hop1_mean": round(float(np.mean(d2_deltas)), 6),
            "paired_deltas_status": paired_status,
        }

    return {
        "smoke": bool(smoke),
        "menu": menu,
        "primary_arm": PRIMARY_NEURAL_ARM,
        "shuffle_primary_arm": SHUFFLE_PRIMARY_ARM,
        "overlap_ok": bool(overlap_audit.get("overlap_ok")),
        "final_controls_valid": final_controls_ok,
        "controls_valid_4k": controls_4k_ok,
        "paired_deltas_validated": paired_deltas_validated,
        "paired_deltas_status": paired_status,
        "run_valid": run_valid,
        "arms": arms_out,
    }


def _confirm_seed_plan(
    seed: int,
    lock: dict[str, Any],
    device: str,
    smoke: bool,
    *,
    bindings: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    _forbid_confirm_seeds_in_smoke([seed], smoke)
    table = _bindings_for_mode(smoke, bindings)
    b = table[seed]
    return {
        "name": f"ec6-x4r-{seed}-{PRIMARY_CORE_ARM}",
        "seed": int(seed),
        "core_seed": int(b["core_seed"]),
        "core_arm": PRIMARY_CORE_ARM,
        "core_cell_name": b["cell_name"],
        "core_report_sha256": b["report_sha256"],
        "core_final_pt_sha256": b["final_pt_sha256"],
        "menu": str(lock["menu"]),
        "paired_baseline_step": SMOKE_PAIRED_BASELINE_STEP if smoke else PAIRED_BASELINE_STEP,
        "H_final": int(lock["H_final"]),
        "pilot_receipt_sha256": str(lock["pilot_receipt_sha256"]),
        "device": device,
        "smoke": bool(smoke),
        "pool_per_slice": ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE,
        "batch_size": 16 if smoke else ec6.BATCH_SIZE,
        "code_hashes": _code_hashes(),
    }


def emit(obj: Any) -> None:
    print(json.dumps(obj, sort_keys=True, allow_nan=False), flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate-cpu", help="Pre-lock CPU calibration (seed 891693).")
    p_cal.add_argument("--seed", type=int, default=CALIB_SEED)
    p_cal.add_argument("--core-root", type=Path, default=None)
    p_cal.add_argument("--smoke", action="store_true")

    p_proj = sub.add_parser("project", help="Itemized 5+1 component cost projection (seed 891694).")
    p_proj.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_proj.add_argument("--seed", type=int, default=PROJECT_SEED)
    p_proj.add_argument("--bench-steps", type=int, default=50)
    p_proj.add_argument("--horizon", type=int, default=None)
    p_proj.add_argument("--core-root", type=Path, default=None)
    p_proj.add_argument("--smoke", action="store_true")

    p_pil = sub.add_parser(
        "pilot", help="Capped train-family-only pilot (transformer-inducer, 891691-891692)."
    )
    p_pil.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_pil.add_argument("--out", type=Path, default=None)
    p_pil.add_argument("--smoke", action="store_true")

    for name in ("run", "verify"):
        sp = sub.add_parser(name, help=f"Lock-gated X4-R confirmation {name}.")
        sp.add_argument("root", type=Path)
        sp.add_argument("--lock-file", type=Path, required=True)
        sp.add_argument("--pilot-receipt", type=Path, required=True)
        sp.add_argument("--core-root", type=Path, required=True)
        sp.add_argument("--stage1-root", type=Path, default=None)
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "calibrate-cpu":
        res = calibrate_cpu_x4r(args.seed, smoke=args.smoke, core_root=args.core_root)
        emit(res)
        if not res["calibration_ok"]:
            raise SystemExit(1)
        return

    if args.cmd == "project":
        emit(
            project_cost_x4r(
                args.device,
                seed=args.seed,
                bench_steps=args.bench_steps,
                horizon=args.horizon,
                core_root=args.core_root,
                smoke=args.smoke,
            )
        )
        return

    if args.cmd == "pilot":
        if args.smoke and args.device != "cpu":
            parser.error("smoke runs on CPU only")
        rep = run_pilot(args.out, device=args.device, smoke=args.smoke)
        if args.out is None:
            emit(rep)
        return

    # Confirmation run / verify: strictly lock-gated with mandatory pilot receipt replay.
    if args.smoke and args.device != "cpu":
        parser.error("smoke runs on CPU only")
    lock = validate_lock_file(args.lock_file, args.pilot_receipt, smoke=args.smoke)

    if not args.smoke:
        if args.stage1_root is None:
            raise ValueError("non-smoke confirmation run/verify requires --stage1-root")
        elig = ec4_run.verify_stage2_parity_eligibility(
            args.core_root, (PRIMARY_CORE_ARM,), args.device, smoke=False,
            stage1_root=args.stage1_root,
        )
        if elig["stage1_manifest_sha256"] != I032_STAGE1_MANIFEST_SHA256:
            raise ValueError("I-032 Stage 1 manifest SHA-256 mismatch")

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    seeds = tuple(int(s) for s in lock["confirm_seeds"])
    overlap = run_sealed_overlap_check(
        seeds,
        smoke=args.smoke,
        lock_path=args.lock_file,
        pilot_receipt_path=args.pilot_receipt,
    )
    if not overlap["overlap_ok"]:
        raise ValueError(f"Sealed cross-block overlap check FAILED: {overlap}")

    mode_bindings = _bindings_for_mode(args.smoke)
    plans = [
        _confirm_seed_plan(s, lock, args.device, args.smoke, bindings=mode_bindings)
        for s in seeds
    ]
    is_run = args.cmd == "run"
    if is_run:
        if args.root.exists() and any(args.root.iterdir()):
            raise ValueError(f"Refusing to overwrite non-empty confirmation root: {args.root}")
        args.root.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(args.root / "overlap_audit.json", overlap)
    else:
        saved_ov = _load_json_strict(args.root / "overlap_audit.json")
        if saved_ov != overlap:
            raise ValueError("Saved overlap_audit.json does not match re-run verify audit")

    rows = []
    for i, plan in enumerate(plans):
        out = args.root / plan["name"]
        if is_run:
            run_confirm_seed_cell(args.root, args.core_root, plan, bindings=mode_bindings)
        row = recount_confirm_seed_cell(out, args.core_root, plan, bindings=mode_bindings)
        rows.append(row)
        emit({"index": i, **row})

    emit(
        {
            "smoke": args.smoke,
            "overlap_audit": overlap,
            "decision": aggregate_x4r_decision(
                rows,
                overlap,
                str(lock["menu"]),
                smoke=args.smoke,
                expected_h_final=int(lock["H_final"]),
            ),
        }
    )


if __name__ == "__main__":
    main()
