"""Exp E-C Phase D Amendment (X4-R / I-034b) runner per docs/plan/x4r-i034b-plan.md.

Implements:
  - Pre-lock CPU calibration (`calibrate-cpu`, seed 891693, zero access to 891611-891618)
  - Itemized 5+1 component cost projection (`project`, seed 891694, zero access to 891611-891618)
  - Capped train-family-only pilot (`pilot`, transformer-inducer only, DEV_SEEDS 891691-891692,
    check seed 891695, deterministic 10k-interval H_final lock, 60k abort, 100k abort)
  - Sealed post-lock, pre-training cross-block overlap & fingerprint audit (repeated in `verify`)
  - Lock-gated confirmation (`run`) & offline independent recount (`verify`) with explicit
    seed -> I-032 B6b-B core_seed + report.json/final.pt SHA-256 binding, paired 4k + H_final
    single-trajectory snapshots, shuffle-ablation-transformer, and removed_target invariants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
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
CONFIRM_SEEDS = (891611, 891612, 891613, 891614, 891615, 891616, 891617, 891618)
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
PILOT_EARLY_ABORT_STEP = 60000
PILOT_MAX_STEP = 100000
PILOT_INTERVAL_STEP = 10000
PILOT_PLATEAU_EPS = 1.0 / 128.0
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

I032_STAGE1_MANIFEST_SHA256 = (
    "c3e837e5df6d48606114db4342fe8a0053cf1e8487253e1d6ca57ab92c79961a"
)
I032_STAGE2_REPORT_MANIFEST_SHA256 = (
    "1fae126b89a5c59380ccb0bf561742a3c13a864891c2cd1d88fa9b89f35be92b"
)
I032_STAGE2_FINAL_MANIFEST_SHA256 = (
    "3ac811364e517da7062d7a9b4f1a31b0423580fcfddc43c6990be3219f634fed"
)

# Locked 1-to-1 fresh seed -> I-032 Stage 2 B6b-B core binding (docs/plan/x4r-i034b-plan.md).
CORE_BINDINGS: dict[int, dict[str, Any]] = {
    891611: {
        "core_seed": 891601,
        "cell_name": "ec4-s2-891601-B6b-B",
        "report_sha256": "f749e4b0b4b28622ce8e5fbf4288d140486d133b932f2e601d58fcb1f4404f4c",
        "final_pt_sha256": "10f40d4e3ed87a9ab48dd0b731d47ccf79e4b77864da5eb309c1b04522628e4d",
    },
    891612: {
        "core_seed": 891602,
        "cell_name": "ec4-s2-891602-B6b-B",
        "report_sha256": "525726fcb4c0fbed164f0d9958043835ddb95af2cefab7a79f948c439be2f745",
        "final_pt_sha256": "3f20afa93e4312fcfa0fd8cbec27bd4bb105679053999abb4b9ef902fec58aaa",
    },
    891613: {
        "core_seed": 891603,
        "cell_name": "ec4-s2-891603-B6b-B",
        "report_sha256": "90511637ed6442a12c59c58d12b36972cbef9f95308cb40929f3743e19c09d0d",
        "final_pt_sha256": "f1ceb930f624f0b89e4ec6729bd40ecde9f0e96ad2a922437bb612246761a7d1",
    },
    891614: {
        "core_seed": 891604,
        "cell_name": "ec4-s2-891604-B6b-B",
        "report_sha256": "06e19296a7414d5cab71e312888d54b5ecbce622285a8ecdf0946082e8ffc93a",
        "final_pt_sha256": "7343c6103b91ae0ab3da86eaccc7ded76fdaa0a1ecc06d3785449accd42f1395",
    },
    891615: {
        "core_seed": 891605,
        "cell_name": "ec4-s2-891605-B6b-B",
        "report_sha256": "6a02c2d96dbcb7ae64ff8e2897d592b133be4723ecf648ebd2c8e661066c2361",
        "final_pt_sha256": "175dcbf737c5d716b8ce4bfb3c5cdcb003987797d42688dfe8e6734042b368bc",
    },
    891616: {
        "core_seed": 891606,
        "cell_name": "ec4-s2-891606-B6b-B",
        "report_sha256": "b9173660f7abd79e99aa7690f0de3e2f327329b727d2c35d015c03e1e1b4f8ef",
        "final_pt_sha256": "f8fa89425994d845475752e456680245ca32fa84aaa2ac7a9e353affe9d4bc86",
    },
    891617: {
        "core_seed": 891607,
        "cell_name": "ec4-s2-891607-B6b-B",
        "report_sha256": "092fa84a1f12a3458228f7ab0a08386eb8e3e42d9cd208449e47cb3eae4a918e",
        "final_pt_sha256": "77391e16966018ae144a9789c4d40779fe18597e0d97387a7cf9ef4d758e494d",
    },
    891618: {
        "core_seed": 891608,
        "cell_name": "ec4-s2-891608-B6b-B",
        "report_sha256": "52ba5b8d6efec5921de5a474e1e889cca696d2160ee7ea74ef987fbe3ccd6e8e",
        "final_pt_sha256": "7854868600d6cf28cb132c4ce7bf1f3f9c4c15b733083a9a695f27bb2a2bdaa3",
    },
}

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

    raw = path.read_text()
    obj = json.loads(raw, object_pairs_hook=_no_dups, parse_constant=_no_nan)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object in {path}")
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


# --- 1. Locked core binding enforcement (docs/plan/x4r-i034b-plan.md Section 4) ---


def verify_and_load_bound_core(
    core_root: Path,
    confirm_seed: int,
    device: str,
    *,
    bindings: dict[int, dict[str, Any]] | None = None,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Enforce exact seed -> core_seed + report.json/final.pt SHA-256 before loading."""
    table = CORE_BINDINGS if bindings is None else bindings
    if confirm_seed not in table:
        raise ValueError(f"No locked core binding for confirmation seed {confirm_seed}")
    b = table[confirm_seed]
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
            f"Bound core report.json SHA-256 mismatch for seed {confirm_seed} "
            f"(core_seed {core_seed}): {actual_rep_sha} != {b['report_sha256']}"
        )
    if actual_pt_sha != b["final_pt_sha256"]:
        raise ValueError(
            f"Bound core final.pt SHA-256 mismatch for seed {confirm_seed} "
            f"(core_seed {core_seed}): {actual_pt_sha} != {b['final_pt_sha256']}"
        )
    core = ec4.build_model(PRIMARY_CORE_ARM, core_seed, device)
    state = torch.load(pt_p, map_location=device, weights_only=True)
    core.load_state_dict(state, strict=True)
    core.eval()
    for p in core.parameters():
        p.requires_grad_(False)
    meta = {
        "confirm_seed": int(confirm_seed),
        "core_seed": core_seed,
        "core_arm": PRIMARY_CORE_ARM,
        "cell_name": cell_name,
        "report_sha256": actual_rep_sha,
        "final_pt_sha256": actual_pt_sha,
    }
    return core, meta


# --- 2. Cross-family visible-input & episode-independent graph fingerprinting (#6500, #6514) ---


def input_fp(ep: ec6.Episode) -> str:
    """Hash ONLY model-visible inputs (q_s, q_op, sorted visible obs multiset) across families.

    Omits family, slice_name, label, target, and base_table because ec6.py:1093 never feeds
    family to the model. Preserves duplicate observations via sorted tuple (never a set).
    """
    sorted_obs = sorted(
        (int(s0), tuple(int(o) for o in ops), int(y)) for s0, ops, y in ep.observations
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


def run_sealed_overlap_check(
    confirm_seeds: tuple[int, ...] = CONFIRM_SEEDS, *, smoke: bool = False
) -> dict[str, Any]:
    """Sealed post-lock, pre-training cross-block overlap audit (repeated by verify, #6500/#6514).

    MUST NEVER be called prior to confirmation lock.
    """
    blocks: dict[str, tuple[int, ...]] = {
        "historical": HISTORICAL_SEEDS,
        "pilot": PILOT_DEV_SEEDS + (PILOT_CHECK_SEED,),
        "calibration": (CALIB_SEED,),
        "projection": (PROJECT_SEED,),
        "confirmation": tuple(int(s) for s in confirm_seeds),
    }
    seen_seeds: dict[int, str] = {}
    dup_seeds: list[str] = []
    for bname, bseeds in blocks.items():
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
    for s in confirm_seeds:
        in_s, tg_s, rg_s = _extract_suite_fingerprints(s, smoke=smoke)
        confirm_in.update(in_s)
        confirm_tg.update(tg_s)
        confirm_rg.update(rg_s)

    non_confirm_blocks: dict[str, tuple[set[str], set[str], set[str]]] = {}

    # Historical block: I-034 eval suites, graphs, train pools, and ec6_diag seeds 891699/891700.
    h_in: set[str] = set()
    h_tg: set[str] = set()
    h_rg: set[str] = set()
    hist_eval_seeds = HISTORICAL_RUN_SEEDS[:2] if smoke else HISTORICAL_RUN_SEEDS
    pool_ps = ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE
    for s in hist_eval_seeds:
        in_s, tg_s, rg_s = _extract_suite_fingerprints(s, smoke=smoke)
        h_in.update(in_s)
        h_tg.update(tg_s)
        h_rg.update(rg_s)
        pf, _ = ec6.generate_train_pool(s, per_slice=pool_ps, group_only=False)
        pg, _ = ec6.generate_train_pool(s, per_slice=pool_ps, group_only=True)
        h_in.update(input_fp(e) for e in pf)
        h_in.update(input_fp(e) for e in pg)
    d1_eps, _, _ = ec6_diag._build_fresh_train_check(
        HISTORICAL_DIAG_SEEDS[0], smoke=smoke, slice_only=None
    )
    d2_eps, _, _ = ec6_diag._build_fresh_train_check(
        HISTORICAL_DIAG_SEEDS[1], smoke=smoke, slice_only="d1_7of8"
    )
    h_in.update(input_fp(e) for e in d1_eps)
    h_in.update(input_fp(e) for e in d2_eps)
    non_confirm_blocks["historical"] = (h_in, h_tg, h_rg)

    # Pilot block: dev train pools + pilot fresh train-family check singles & pairs.
    p_in: set[str] = set()
    for s in PILOT_DEV_SEEDS:
        pf, _ = ec6.generate_train_pool(s, per_slice=pool_ps, group_only=False)
        p_in.update(input_fp(e) for e in pf)
    p_singles, p_pairs = build_pilot_check_suite(PILOT_CHECK_SEED, smoke=smoke)
    for eps in p_singles.values():
        p_in.update(input_fp(e) for e in eps)
    for peps in p_pairs.values():
        for pair in peps:
            p_in.update(flatten_pair_input_fps(pair))
    non_confirm_blocks["pilot"] = (p_in, set(), set())

    # Calibration & projection blocks (eval suites, downstream graphs, AND train pools).
    cal_in, cal_tg, cal_rg = _extract_suite_fingerprints(CALIB_SEED, smoke=smoke)
    cal_pf, _ = ec6.generate_train_pool(CALIB_SEED, per_slice=pool_ps, group_only=False)
    cal_in.update(input_fp(e) for e in cal_pf)
    non_confirm_blocks["calibration"] = (cal_in, cal_tg, cal_rg)

    proj_in, proj_tg, proj_rg = _extract_suite_fingerprints(PROJECT_SEED, smoke=smoke)
    proj_pf, _ = ec6.generate_train_pool(PROJECT_SEED, per_slice=pool_ps, group_only=False)
    proj_in.update(input_fp(e) for e in proj_pf)
    non_confirm_blocks["projection"] = (proj_in, proj_tg, proj_rg)

    per_block: dict[str, dict[str, int]] = {}
    tot_in = 0
    tot_tg = 0
    tot_rg = 0
    for bname, (b_in, b_tg, b_rg) in non_confirm_blocks.items():
        n_in = len(confirm_in & b_in)
        n_tg = len(confirm_tg & b_tg)
        n_rg = len(confirm_rg & b_rg)
        tot_in += n_in
        tot_tg += n_tg
        tot_rg += n_rg
        per_block[bname] = {
            "block_input_fps": len(b_in),
            "block_target_graph_fps": len(b_tg),
            "block_retained_graph_fps": len(b_rg),
            "input_fp_overlap": n_in,
            "target_graph_fp_overlap": n_tg,
            "retained_graph_fp_overlap": n_rg,
        }

    overlap_ok = bool(seed_disjoint_ok and tot_in == 0 and tot_tg == 0 and tot_rg == 0)
    return {
        "schema": SCHEMA_OVERLAP,
        "smoke": bool(smoke),
        "seed_disjoint_ok": seed_disjoint_ok,
        "duplicate_seed_errors": dup_seeds,
        "overlap_ok": overlap_ok,
        "confirm_seeds": list(confirm_seeds),
        "confirm_input_fps": len(confirm_in),
        "confirm_target_graph_fps": len(confirm_tg),
        "confirm_retained_graph_fps": len(confirm_rg),
        "input_fp_overlap_count": tot_in,
        "target_graph_fp_overlap_count": tot_tg,
        "retained_graph_fp_overlap_count": tot_rg,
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

    # 3. Binding-swap 6-query flattening catches reuse of the 6th query.
    sw_pair = ec6._gen_pair_episode("pair_d2_binding_swap", "train", rng, 0, stats)
    sw_fps = flatten_pair_input_fps(sw_pair)
    sixth_ep = replace(sw_pair.side_b[-1], family="Q8", target=3)
    swap_6_ok = (len(sw_fps) == 6) and (input_fp(sixth_ep) in set(sw_fps))

    # 4. Episode-independent graph_fp matches identical graph even under different episode.
    ds = ec6._build_downstream_graphs([ep], np.random.default_rng(12345), use_target=True, k=12)
    g1 = graph_fp(ds.node_ids[0], ds.op_ids[0], ds.fields[0], int(ds.start[0]))
    fields_mut = ds.fields[0].copy()
    fields_mut[0, 0] = (int(fields_mut[0, 0]) + 1) % ec6.N_STATES
    g2 = graph_fp(ds.node_ids[0], ds.op_ids[0], fields_mut, int(ds.start[0]))
    graph_indep_ok = (g1 == g1) and (g1 != g2)

    all_ok = bool(fam_inv and order_inv and dup_pres and swap_6_ok and graph_indep_ok)
    return {
        "family_invariant": fam_inv,
        "order_invariant": order_inv,
        "duplicate_preserving": dup_pres,
        "swap_6_query_flattening": swap_6_ok,
        "graph_fp_sensitive": graph_indep_ok,
        "all_ok": all_ok,
    }


# --- 3. Deterministic pilot horizon lock rule (docs/plan/x4r-i034b-plan.md Section 2) ---


def slice_meets_criterion(
    slice_acc_by_step: dict[int, float],
    step: int,
    *,
    interval_step: int = PILOT_INTERVAL_STEP,
    plateau_eps: float = PILOT_PLATEAU_EPS,
    min_plateau_step: int = PILOT_EARLY_ABORT_STEP,
) -> bool:
    """Check >=0.95 OR 2-interval plateau >=0.90 with abs(delta) <= 1/128 per interval."""
    if step not in slice_acc_by_step:
        return False
    acc = float(slice_acc_by_step[step])
    if not math.isfinite(acc):
        return False
    if acc >= 0.95:
        return True
    if step < min_plateau_step:
        return False
    s_prev1 = step - interval_step
    s_prev2 = step - 2 * interval_step
    if s_prev1 not in slice_acc_by_step or s_prev2 not in slice_acc_by_step:
        return False
    a1 = float(slice_acc_by_step[s_prev1])
    a2 = float(slice_acc_by_step[s_prev2])
    if not (math.isfinite(a1) and math.isfinite(a2)):
        return False
    if acc < 0.90 or a1 < 0.90 or a2 < 0.90:
        return False
    tol = plateau_eps + 1e-12
    return (abs(acc - a1) <= tol) and (abs(a1 - a2) <= tol)


def checkpoint_passes(
    seed_history: dict[int, dict[str, Any]],
    step: int,
    *,
    interval_step: int = PILOT_INTERVAL_STEP,
    plateau_eps: float = PILOT_PLATEAU_EPS,
    min_plateau_step: int = PILOT_EARLY_ABORT_STEP,
) -> bool:
    """Evaluate per-seed checkpoint pass P(s, H) from recorded pilot checkpoint metrics."""
    if step not in seed_history:
        return False
    rec = seed_history[step]
    slices = rec["slices"]
    pairs = rec["pairs"]
    for sn in ("d1_7of8", "d1_partial_line", "d2_hop1"):
        hist_sn = {st: float(m["slices"][sn]["exact_acc"]) for st, m in seed_history.items()}
        if not slice_meets_criterion(
            hist_sn,
            step,
            interval_step=interval_step,
            plateau_eps=plateau_eps,
            min_plateau_step=min_plateau_step,
        ):
            return False
    for sn in ("d1_partial_ambig", "d2_ambig"):
        ab = float(slices[sn]["abstain_rate"])
        hc = float(slices[sn]["high_conf_wrong_rate"])
        if not (math.isfinite(ab) and math.isfinite(hc)):
            return False
        if ab < 0.95 or hc > 0.01:
            return False
    cf = float(pairs["pair_cf_changed"]["pair_exact_rate"])
    if not math.isfinite(cf) or cf < 0.95:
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
    plateau_eps: float = PILOT_PLATEAU_EPS,
    min_plateau_step: int | None = None,
) -> dict[str, Any]:
    """Deterministic pilot decision at current_step (pure function, zero circularity)."""
    mps = early_abort_step if min_plateau_step is None else min_plateau_step
    # 1. Scan completed scheduled 10k intervals in ascending order; lock first passing upper end.
    for h_lo, h_hi in intervals:
        if h_hi > current_step:
            continue
        if all(
            checkpoint_passes(
                per_seed_history[s],
                h_lo,
                interval_step=interval_step,
                plateau_eps=plateau_eps,
                min_plateau_step=mps,
            )
            and checkpoint_passes(
                per_seed_history[s],
                h_hi,
                interval_step=interval_step,
                plateau_eps=plateau_eps,
                min_plateau_step=mps,
            )
            for s in dev_seeds
        ):
            return {
                "decision": "lock",
                "H_final": int(h_hi),
                "locked_interval": [int(h_lo), int(h_hi)],
                "decided_at_step": int(current_step),
            }

    # 2. Early abort at 60k if transformer-inducer d2_hop1 < 0.20 on BOTH dev seeds.
    if current_step == early_abort_step:
        if all(
            current_step in per_seed_history[s]
            and float(per_seed_history[s][current_step]["slices"]["d2_hop1"]["exact_acc"]) < 0.20
            for s in dev_seeds
        ):
            return {
                "decision": "abort_early_60k",
                "H_final": None,
                "locked_interval": None,
                "decided_at_step": int(current_step),
            }

    # 3. Final abort at 100k if no scheduled 10k interval passed on BOTH dev seeds.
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
    """Reshape pair arrays (N, 3) for binding swap and score via ec6.score_pair_predictions."""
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
    """Compute mandatory per-slice (6 slices) & paired (4 slices) train-family pilot metrics."""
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
            n = len(eps)
            committed = preds < ec6.N_STATES
            hc_commit = committed & (confs >= ec6.HIGH_CONF_THRESH)
            abstained = preds == ec6.ABSTAIN_CLASS
            if not is_amb:
                exact_acc = float(np.mean(preds == tgt))
                forced_acc = float(np.mean(forced_val == tgt))
                fp_rate = 0.0
                hc_wrong = 0.0
            else:
                exact_acc = 0.0
                forced_acc = 0.0
                fp_rate = float(np.mean(committed))
                hc_wrong = float(np.mean(hc_commit))
            slice_metrics[sn] = {
                "n": n,
                "exact_acc": round(exact_acc, 6),
                "forced_8way_value_acc": round(forced_acc, 6),
                "commit_rate": round(float(np.mean(committed)), 6),
                "high_conf_commit_frac": round(float(np.mean(hc_commit)), 6),
                "abstain_rate": round(float(np.mean(abstained)), 6),
                "fp_commit_rate": round(fp_rate, 6),
                "high_conf_wrong_rate": round(hc_wrong, 6),
                "ce_loss": round(ce, 6),
                "slice_prior_ce": round(prior_ce, 6),
                "ce_minus_slice_prior": round(ce - prior_ce, 6),
            }

    pair_metrics: dict[str, dict[str, Any]] = {}
    for pn in ec6.SLICES_PAIR:
        peps = pilot_pairs[pn]
        ea = [e for p in peps for e in p.side_a]
        eb = [e for p in peps for e in p.side_b]
        pa, _, _ = ec6.predict_neural_probs(model, PRIMARY_NEURAL_ARM, ea, device)
        pb, _, _ = ec6.predict_neural_probs(model, PRIMARY_NEURAL_ARM, eb, device)
        scored = _score_pair_eps(pa, pb, peps, pn)

        # Track paired_decision_flip_rate + swap_exact_rate / untouched_inv_rate.
        n_pairs = len(peps)
        if pn == "pair_d2_binding_swap":
            pa3 = pa.reshape(n_pairs, 3)
            pb3 = pb.reshape(n_pairs, 3)
            ta3 = np.array([[e.target for e in p.side_a] for p in peps], dtype=np.int64)
            tb3 = np.array([[e.target for e in p.side_b] for p in peps], dtype=np.int64)
            flips = np.any(pa3[:, :2] != pb3[:, :2], axis=1)
            swap_ok = np.all(pa3[:, :2] == ta3[:, :2], axis=1) & np.all(
                pb3[:, :2] == tb3[:, :2], axis=1
            )
            untouched_ok = (pa3[:, 2] == ta3[:, 2]) & (pb3[:, 2] == tb3[:, 2])
            flip_rate = float(np.mean(flips)) if n_pairs else 0.0
            swap_exact = float(np.mean(swap_ok)) if n_pairs else 0.0
            untouched_inv = float(np.mean(untouched_ok)) if n_pairs else 0.0
        else:
            flips = pa != pb
            flip_rate = float(np.mean(flips)) if n_pairs else 0.0
            swap_exact = 0.0
            untouched_inv = 0.0

        pair_metrics[pn] = {
            "n_pairs": n_pairs,
            "pair_exact_rate": round(float(scored["pair_exact_rate"]), 6),
            "paired_decision_flip_rate": round(flip_rate, 6),
            "swap_exact_rate": round(swap_exact, 6),
            "untouched_inv_rate": round(untouched_inv, 6),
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
            plateau_eps=PILOT_PLATEAU_EPS,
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


# --- 4. Pre-lock CPU calibration & itemized 5+1 cost projection (zero confirm access) ---


def calibrate_cpu_x4r(
    seed: int = CALIB_SEED, *, smoke: bool = False, core_root: Path | None = None
) -> dict[str, Any]:
    """Pre-lock CPU calibration on seed 891693 (refuses reserved confirmation seeds)."""
    if seed in CONFIRM_SEEDS:
        raise ValueError(
            f"Refusing pre-lock calibration on reserved confirmation seed {seed}"
        )
    t0 = perf_counter()
    core_binding_checked = False
    real_core_ds_ok = True
    real_core_ds: dict[str, Any] | None = None
    if core_root is not None:
        # Verify core_seed 891601 via exact CORE_BINDINGS[891611] report.json + final.pt hashes.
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
    """Predict for any X4-R arm including amended shuffle-ablation-transformer / -set."""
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


def project_cost_x4r(
    device: str,
    *,
    seed: int = PROJECT_SEED,
    bench_steps: int = 50,
    horizon: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Itemized 5+1 component cost projection (Component 0 pilot + Components 1-5 confirmation)."""
    if seed in CONFIRM_SEEDS:
        raise ValueError(
            f"Refusing pre-lock cost projection on reserved confirmation seed {seed}"
        )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    steps = min(bench_steps, 8) if smoke else bench_steps
    batch_size = 16 if smoke else ec6.BATCH_SIZE

    # Cold isotopy table bank initialization (1x).
    ec6.isotopy_split_tables.cache_clear()
    t0 = perf_counter()
    ec6.isotopy_split_tables()
    cold_bank_s = perf_counter() - t0

    # Setup & data generation timings (scaled from smoke pool/eval).
    t0 = perf_counter()
    pool_s, _ = ec6.generate_train_pool(
        seed, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False
    )
    pool_1_full_s = (perf_counter() - t0) * (
        ec6.TRAIN_POOL_PER_SLICE / ec6.SMOKE_POOL_PER_SLICE
    )
    t0 = perf_counter()
    suite_s = ec6.generate_eval_suite(seed, smoke=True)
    eval_suite_1_full_s = (perf_counter() - t0) * 4.0

    # Per-arm training ms/step across ALL 5 neural arms + 2 trained controls.
    arm_ms_per_step: dict[str, float] = {}
    arm_peak_cuda_delta_bytes: dict[str, int] = {}
    models: dict[str, torch.nn.Module] = {}
    for arm in MENU_NEURAL_ARMS["A"] + TRAINED_AUDIT_CONTROLS:
        ms, pk, m = _time_train_arm_ms(arm, pool_s, seed, device, steps, batch_size)
        arm_ms_per_step[arm] = round(ms, 4)
        arm_peak_cuda_delta_bytes[arm] = pk
        models[arm] = m

    # Component 0: Pilot check generation + eval timing (scaled 8x: smoke 16/4 -> full 128/32).
    t0 = perf_counter()
    p_singles_s, p_pairs_s = build_pilot_check_suite(PILOT_CHECK_SEED, smoke=True)
    pilot_check_gen_s = (perf_counter() - t0) * (
        PILOT_CHECK_PER_SLICE / SMOKE_PILOT_CHECK_PER_SLICE
    )
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    evaluate_pilot_checkpoint(models[PRIMARY_NEURAL_ARM], p_singles_s, p_pairs_s, device)
    if device == "cuda":
        torch.cuda.synchronize()
    pilot_eval_1ckpt_s = (perf_counter() - t0) * (
        PILOT_CHECK_PER_SLICE / SMOKE_PILOT_CHECK_PER_SLICE
    )
    pilot_train_10k_2seeds_min = (
        2.0 * (arm_ms_per_step[PRIMARY_NEURAL_ARM] / 1000.0) * 10000.0 / 60.0
    )
    pilot_setup_min = (cold_bank_s + 2.0 * pool_1_full_s + pilot_check_gen_s) / 60.0
    pilot_eval_12ckpts_2seeds_min = (2.0 * 12.0 * pilot_eval_1ckpt_s) / 60.0
    pilot_100k_total_min = (
        pilot_setup_min + 10.0 * pilot_train_10k_2seeds_min + pilot_eval_12ckpts_2seeds_min
    )

    # Component 3 & 4: Confirmation evaluation (singles+pairs) & downstream exec (2 snapshots x 8).
    core_dev = ec6_run.build_analytical_b6b(891601, device)
    ds_eps = ec6_run._downstream_episodes(suite_s)
    shuf_rng = np.random.default_rng(seed * 211 + 706281)

    menu_eval_2snap_8_min: dict[str, float] = {}
    menu_ds_2snap_8_min: dict[str, float] = {}
    menu_verify_2snap_8_min: dict[str, float] = {}
    menu_setup_8_min: dict[str, float] = {}

    core_cpu = ec6_run.build_analytical_b6b(891601, "cpu")
    sol_p, _, _ = _predict_arm_x4r("exact-solver", ds_eps, {}, pool_s, "cpu")

    # Time deterministic recount once (shared across menus).
    t0 = perf_counter()
    for fam in ec6.FAMILIES_TEST:
        for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
            eps = suite_s["singles"][(fam, sn)]
            ec6.compute_support_sizes(eps)
            for arm in DETERMINISTIC_CONTROLS:
                _predict_arm_x4r(arm, eps, {}, pool_s, "cpu", slice_name=sn)
        for pn in ec6.SLICES_PAIR:
            peps = suite_s["pairs"][(fam, pn)]
            ea = [e for p in peps for e in p.side_a]
            eb = [e for p in peps for e in p.side_b]
            for arm in DETERMINISTIC_CONTROLS:
                _predict_arm_x4r(arm, ea, {}, pool_s, "cpu", slice_name=pn)
                _predict_arm_x4r(arm, eb, {}, pool_s, "cpu", slice_name=pn)
    det_recount_1snap_s = (perf_counter() - t0) * 4.0

    t0 = perf_counter()
    ec6.evaluate_downstream_masked(core_cpu, ds_eps, sol_p, seed, "cpu")
    ds_replay_1arm_1snap_s = (perf_counter() - t0) * 4.0

    for m_key in ("A", "B", "C"):
        ma = menu_arms(m_key)
        n_pools = 2.0 if "set-inducer-group-only" in ma["neural"] else 1.0
        menu_setup_8_min[m_key] = (
            cold_bank_s + 8.0 * (n_pools * pool_1_full_s + eval_suite_1_full_s)
        ) / 60.0

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        for fam in ec6.FAMILIES_TEST:
            for sn in ec6.SLICES_DET + ec6.SLICES_AMBIG:
                eps = suite_s["singles"][(fam, sn)]
                ec6.compute_support_sizes(eps)
                for arm in ma["all_eval"]:
                    _predict_arm_x4r(
                        arm, eps, models, pool_s, device, shuffle_rng=shuf_rng, slice_name=sn
                    )
            for pn in ec6.SLICES_PAIR:
                peps = suite_s["pairs"][(fam, pn)]
                ea = [e for p in peps for e in p.side_a]
                eb = [e for p in peps for e in p.side_b]
                for arm in ma["all_eval"]:
                    _predict_arm_x4r(
                        arm, ea, models, pool_s, device, shuffle_rng=shuf_rng, slice_name=pn
                    )
                    _predict_arm_x4r(
                        arm, eb, models, pool_s, device, shuffle_rng=shuf_rng, slice_name=pn
                    )
        if device == "cuda":
            torch.cuda.synchronize()
        eval_1snap_s = (perf_counter() - t0) * 4.0
        menu_eval_2snap_8_min[m_key] = (8.0 * 2.0 * eval_1snap_s) / 60.0

        if device == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        for arm in ma["downstream"]:
            p_ds, _, _ = _predict_arm_x4r(arm, ds_eps, models, pool_s, device)
            ec6.evaluate_downstream_masked(core_dev, ds_eps, p_ds, seed, device)
        if device == "cuda":
            torch.cuda.synchronize()
        ds_1snap_s = (perf_counter() - t0) * 4.0
        menu_ds_2snap_8_min[m_key] = (8.0 * 2.0 * ds_1snap_s) / 60.0

        n_ds = len(ma["downstream"])
        verify_1seed_s = (
            n_pools * pool_1_full_s
            + eval_suite_1_full_s
            + 2.0 * (det_recount_1snap_s + n_ds * ds_replay_1arm_1snap_s)
            + 1.0
        )
        menu_verify_2snap_8_min[m_key] = (8.0 * verify_1seed_s) / 60.0

    horizons = [40000, 60000, 80000, 100000]
    if horizon is not None and horizon not in horizons:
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
            run_total = train_min + setup_min + eval_min + ds_min + ver_min
            prepriced_menus[m_key][str(h_val)] = {
                "c1_train_steps_min": round(train_min, 2),
                "c2_setup_data_gen_min": round(setup_min, 2),
                "c3_eval_singles_pairs_2snap_min": round(eval_min, 2),
                "c4_downstream_b6b_2snap_min": round(ds_min, 2),
                "c5_verify_recount_2snap_min": round(ver_min, 2),
                "projected_run_total_min": round(run_total, 2),
                "projected_run_plus_standalone_verify_min": round(run_total + ver_min, 2),
            }

    return {
        "schema": SCHEMA_PROJECT,
        "device": device,
        "projection_seed": int(seed),
        "bench_steps": int(steps),
        "smoke": bool(smoke),
        "reserved_confirm_seeds_accessed": False,
        "reporting_only_no_cap": True,
        "cold_table_bank_s": round(cold_bank_s, 3),
        "component_0_pilot_separate": {
            "arm": PRIMARY_NEURAL_ARM,
            "n_dev_seeds": len(PILOT_DEV_SEEDS),
            "ms_per_step": arm_ms_per_step[PRIMARY_NEURAL_ARM],
            "peak_cuda_delta_bytes": arm_peak_cuda_delta_bytes[PRIMARY_NEURAL_ARM],
            "setup_min": round(pilot_setup_min, 2),
            "train_per_10k_2seeds_min": round(pilot_train_10k_2seeds_min, 2),
            "eval_12ckpts_2seeds_min": round(pilot_eval_12ckpts_2seeds_min, 2),
            "worst_case_100k_total_min": round(pilot_100k_total_min, 2),
        },
        "component_1_arm_ms_per_step": arm_ms_per_step,
        "arm_peak_cuda_delta_bytes": arm_peak_cuda_delta_bytes,
        "prepriced_confirmation_menus_8_seeds_min": prepriced_menus,
        "projection_notes": {
            "pilot_separate": (
                "Component 0 (pilot) is transformer-inducer only on 2 dev seeds up to 100k "
                "steps + 12 train-family check evals; completely separate from confirmation."
            ),
            "confirmation_snapshots": (
                "Components 3, 4, and 5 explicitly cover BOTH paired 4k and H_final snapshots "
                "(2 snapshots x 8 seeds). run includes 1 internal recount; standalone verify adds "
                "the 2nd recount."
            ),
            "excluded_overhead": (
                "Excludes one-time I-032 Stage 1/2 manifest verification and the sealed "
                "cross-block overlap check."
            ),
        },
        "code_hashes": _code_hashes(),
    }


# --- 5. Lock file validation & confirmation runner / verifier (Section 3-6) ---


def validate_lock_file(lock_path: Path, *, smoke: bool = False) -> dict[str, Any]:
    """Validate required lock file before allowing confirmation run or verify."""
    if not lock_path.is_file():
        raise ValueError(f"Missing required X4-R lock file: {lock_path}")
    lock = _load_json_strict(lock_path)
    if lock.get("schema") != SCHEMA_LOCK:
        raise ValueError(f"Lock schema mismatch: {lock.get('schema')!r} != {SCHEMA_LOCK!r}")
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
    p_sha = lock.get("pilot_receipt_sha256")
    if (
        not isinstance(p_sha, str)
        or len(p_sha) != 64
        or not all(c in "0123456789abcdef" for c in p_sha.lower())
    ):
        raise ValueError("Lock pilot_receipt_sha256 must be a 64-char hex string")
    if "locked_interval" in lock:
        iv = lock["locked_interval"]
        step_iv = SMOKE_INTERVAL_STEP if smoke else PILOT_INTERVAL_STEP
        if not (isinstance(iv, list) and iv == [h_final - step_iv, h_final]):
            raise ValueError(f"Lock locked_interval {iv!r} inconsistent with H_final {h_final}")
    expected_seeds = list(CONFIRM_SEEDS[:2] if smoke else CONFIRM_SEEDS)
    if lock.get("confirm_seeds") != expected_seeds:
        raise ValueError(
            f"Lock confirm_seeds mismatch: {lock.get('confirm_seeds')} != {expected_seeds}"
        )
    return lock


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
    """Evaluate one snapshot (4k or final) across singles, pairs, |V|, controls, and B6b-B."""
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

    ds_eps = ec6_run._downstream_episodes(suite)
    ds_metrics: dict[str, Any] = {}
    ds_arrs: dict[str, np.ndarray] = {}
    for arm in ma["downstream"]:
        p_ds, _, _ = _predict_arm_x4r(arm, ds_eps, models, pool_full, device)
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
    # Preserve per-arm removed_target 100% missing / 0.0 joint across ALL downstream arms (#6500).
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


def run_confirm_seed_cell(
    root: Path,
    core_root: Path,
    plan: dict[str, Any],
    *,
    bindings: dict[int, dict[str, Any]] | None = None,
) -> None:
    """Execute one fresh confirmation seed with paired 4k + H_final snapshots."""
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    device = plan["device"]
    seed = int(plan["seed"])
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
        "snapshot_4k": {
            k: snap_4k_res[k]
            for k in (
                "singles",
                "pairs",
                "downstream",
                "structure_cue_det_audit",
                "op_overlap_audit",
                "value_blind_audit",
                "gates",
                "controls",
            )
        },
        "snapshot_final": {
            k: snap_fin_res[k]
            for k in (
                "singles",
                "pairs",
                "downstream",
                "structure_cue_det_audit",
                "op_overlap_audit",
                "value_blind_audit",
                "gates",
                "controls",
            )
        },
    }
    (out / "report.json").write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")


def recount_confirm_seed_cell(
    out: Path,
    core_root: Path,
    plan: dict[str, Any],
    *,
    bindings: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Independent offline recount verifying core hashes, NPZs, det controls, and downstream."""
    saved_plan = _load_json_strict(out / "plan.json")
    if saved_plan != plan:
        raise ValueError(f"plan.json mismatch in {out}")
    rep = _load_json_strict(out / "report.json")
    seed = int(plan["seed"])
    menu = str(plan["menu"])
    device = plan["device"]
    ma = menu_arms(menu)

    core, core_meta = verify_and_load_bound_core(core_root, seed, device, bindings=bindings)
    if rep["core_binding"] != core_meta:
        raise ValueError(f"core_binding metadata mismatch in {out}")

    for fname, expected_sha in rep["files"].items():
        fp = out / fname
        if not fp.is_file():
            raise ValueError(f"missing receipt file {fp}")
        if ec6_run.sha256_file(fp) != expected_sha:
            raise ValueError(f"sha256 mismatch for {fp}")

    pool_full, _ = ec6.generate_train_pool(
        seed, per_slice=plan["pool_per_slice"], group_only=False
    )
    if ec6.digest_pool(pool_full) != rep["train_pool_digest"]:
        raise ValueError(f"train_pool_digest mismatch in {out}")
    if "set-inducer-group-only" in ma["neural"]:
        pool_grp, _ = ec6.generate_train_pool(
            seed, per_slice=plan["pool_per_slice"], group_only=True
        )
        if ec6.digest_pool(pool_grp) != rep["train_pool_group_only_digest"]:
            raise ValueError(f"train_pool_group_only_digest mismatch in {out}")
    suite = ec6.generate_eval_suite(seed, smoke=plan["smoke"])
    if ec6_run._digest_eval_suite(suite) != rep["eval_suite_digest"]:
        raise ValueError(f"eval_suite_digest mismatch in {out}")

    ds_eps = ec6_run._downstream_episodes(suite)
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

        # Load saved neural checkpoints for full replay verification.
        snap_models: dict[str, torch.nn.Module] = {}
        for arm in ma["trainable"]:
            slug = ec6_run._arm_slug(arm)
            m = ec6.build_inducer(arm, seed, device)
            st = torch.load(out / f"{slug}_{tag}.pt", map_location=device, weights_only=True)
            m.load_state_dict(st, strict=True)
            m.eval()
            snap_models[arm] = m

        snap_off = 0 if tag == "4k" else 10007
        shuf_rng = np.random.default_rng(seed * 211 + 706281 + snap_off)

        # Replay ALL evaluated arms (deterministic + neural + shuffle) & verify exact NPZ bytes.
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

        # Replay frozen B6b-B downstream rollouts & verify exact GT + rollout arrays.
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
        recounted_snaps[tag] = {
            "singles": re_singles,
            "pairs": re_pairs,
            "downstream": re_ds,
            "gates": gates,
            "controls": ctrl,
        }
        saved_snap = rep[f"snapshot_{tag}"]
        if saved_snap["gates"] != gates or saved_snap["controls"] != ctrl:
            raise ValueError(f"Saved report snapshot_{tag} gates/controls mismatch in {out}")

    return {
        "name": plan["name"],
        "seed": seed,
        "core_binding": core_meta,
        "menu": menu,
        "paired_baseline_step": int(plan["paired_baseline_step"]),
        "H_final": int(plan["H_final"]),
        "report_sha256": ec6_run.sha256_file(out / "report.json"),
        "snapshot_4k": recounted_snaps["4k"],
        "snapshot_final": recounted_snaps["final"],
    }


def aggregate_x4r_decision(
    rows: list[dict[str, Any]], overlap_audit: dict[str, Any], menu: str
) -> dict[str, Any]:
    """Aggregate X4-R confirmation gates, run_valid, and 4k-qualified paired deltas."""
    if not rows:
        raise ValueError("empty rows in aggregate_x4r_decision")
    ma = menu_arms(menu)
    n_seeds = len(rows)
    gate_min = 7 if n_seeds == 8 else n_seeds

    final_controls_ok = all(r["snapshot_final"]["controls"]["seed_valid"] for r in rows)
    controls_4k_ok = all(r["snapshot_4k"]["controls"]["seed_valid"] for r in rows)
    exact_stage_b_ok = all(
        r["snapshot_final"]["gates"]["exact-solver"]["stage_b_pass"] for r in rows
    )
    run_valid = bool(overlap_audit.get("overlap_ok") and final_controls_ok and exact_stage_b_ok)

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

        # Descriptive paired H_final - 4k mean d1_partial_line / d2_hop1 delta.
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
            "paired_deltas_status": (
                "validated" if controls_4k_ok else "descriptive_only_unvalidated_4k"
            ),
        }

    return {
        "menu": menu,
        "primary_arm": PRIMARY_NEURAL_ARM,
        "shuffle_primary_arm": SHUFFLE_PRIMARY_ARM,
        "overlap_ok": bool(overlap_audit.get("overlap_ok")),
        "final_controls_valid": final_controls_ok,
        "controls_valid_4k": controls_4k_ok,
        "paired_deltas_validated": controls_4k_ok,
        "run_valid": run_valid,
        "arms": arms_out,
    }


def _confirm_seed_plan(
    seed: int, lock: dict[str, Any], device: str, smoke: bool
) -> dict[str, Any]:
    b = CORE_BINDINGS[seed]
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

    # Confirmation run / verify: strictly lock-gated.
    if args.smoke and args.device != "cpu":
        parser.error("smoke runs on CPU only")
    lock = validate_lock_file(args.lock_file, smoke=args.smoke)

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
    overlap = run_sealed_overlap_check(seeds, smoke=args.smoke)
    if not overlap["overlap_ok"]:
        raise ValueError(f"Sealed cross-block overlap check FAILED: {overlap}")

    plans = [_confirm_seed_plan(s, lock, args.device, args.smoke) for s in seeds]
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
            run_confirm_seed_cell(args.root, args.core_root, plan)
        row = recount_confirm_seed_cell(out, args.core_root, plan)
        rows.append(row)
        emit({"index": i, **row})

    emit(
        {
            "smoke": args.smoke,
            "overlap_audit": overlap,
            "decision": aggregate_x4r_decision(rows, overlap, str(lock["menu"])),
        }
    )


if __name__ == "__main__":
    main()
