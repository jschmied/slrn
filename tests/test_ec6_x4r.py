"""Unit and CPU-smoke tests for X4-R (I-034b) runner (slrn/ec6_x4r.py).

STRICT GUARD: Zero test in this file may ever generate episodes, pools, suites, or graphs
for reserved confirmation seeds CONFIRM_SEEDS (891621-891628). All smoke/synthetic tests
use dedicated disjoint SMOKE_TEST_SEEDS (891681-891682).
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tracemalloc

import numpy as np
import pytest
import torch

from slrn import ec6, ec6_diag, ec6_run, ec6_x4r


@pytest.fixture(autouse=True)
def _forbid_reserved_confirm_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hard autouse guard ensuring NO test ever generates data for reserved CONFIRM_SEEDS."""
    orig_eval = ec6.generate_eval_suite
    orig_pool = ec6.generate_train_pool

    def _guard_eval(seed: int, *, smoke: bool = False):
        if int(seed) in ec6_x4r.CONFIRM_SEED_SET:
            raise AssertionError(f"FORBIDDEN eval_suite draw on reserved seed {seed}")
        return orig_eval(seed, smoke=smoke)

    def _guard_pool(
        seed: int, per_slice: int = ec6.TRAIN_POOL_PER_SLICE, *, group_only: bool = False
    ):
        if int(seed) in ec6_x4r.CONFIRM_SEED_SET:
            raise AssertionError(f"FORBIDDEN train_pool draw on reserved seed {seed}")
        return orig_pool(seed, per_slice=per_slice, group_only=group_only)

    monkeypatch.setattr(ec6, "generate_eval_suite", _guard_eval)
    monkeypatch.setattr(ec6, "generate_train_pool", _guard_pool)


def _make_ckpt_counts(
    *,
    n: int = 128,
    n_pairs: int = 32,
    d1_7: int = 123,
    d1_p: int = 123,
    d2_h1: int = 123,
    a1: int = 124,
    a1_hc: int = 0,
    a2: int = 124,
    a2_hc: int = 0,
    cf: int = 31,
) -> dict[str, object]:
    def _det(ne: int) -> dict[str, object]:
        return {
            "n": n,
            "n_exact": ne,
            "n_forced_8way_exact": ne,
            "n_committed": n,
            "n_high_conf_commit": ne,
            "n_abstain": 0,
            "n_fp_commit": 0,
            "n_high_conf_wrong": 0,
            "exact_acc": float(ne) / n,
            "forced_8way_value_acc": float(ne) / n,
            "commit_rate": 1.0,
            "high_conf_commit_frac": float(ne) / n,
            "abstain_rate": 0.0,
            "fp_commit_rate": 0.0,
            "high_conf_wrong_rate": 0.0,
            "ce_loss": 0.25,
            "slice_prior_ce": 2.0,
            "ce_minus_slice_prior": -1.75,
        }

    def _amb(na: int, nhc: int) -> dict[str, object]:
        n_comm = n - na
        return {
            "n": n,
            "n_exact": 0,
            "n_forced_8way_exact": 0,
            "n_committed": n_comm,
            "n_high_conf_commit": nhc,
            "n_abstain": na,
            "n_fp_commit": n_comm,
            "n_high_conf_wrong": nhc,
            "exact_acc": 0.0,
            "forced_8way_value_acc": 0.0,
            "commit_rate": float(n_comm) / n,
            "high_conf_commit_frac": float(nhc) / n,
            "abstain_rate": float(na) / n,
            "fp_commit_rate": float(n_comm) / n,
            "high_conf_wrong_rate": float(nhc) / n,
            "ce_loss": 0.25,
            "slice_prior_ce": 0.0,
            "ce_minus_slice_prior": 0.25,
        }

    def _pr(np_ex: int, *, swap: bool = False, unchanged: bool = False) -> dict[str, object]:
        n_sw = np_ex if swap else 0
        n_un = np_ex if swap else 0
        n_fl = (n_pairs - np_ex) if unchanged else np_ex
        return {
            "n_pairs": n_pairs,
            "n_pair_exact": np_ex,
            "n_flips": n_fl,
            "n_swap_exact": n_sw,
            "n_untouched_exact": n_un,
            "pair_exact_rate": float(np_ex) / n_pairs,
            "paired_decision_flip_rate": float(n_fl) / n_pairs,
            "swap_exact_rate": float(n_sw) / n_pairs,
            "untouched_inv_rate": float(n_un) / n_pairs,
        }

    return {
        "slices": {
            "depth0_direct": _det(n),
            "d1_7of8": _det(d1_7),
            "d1_partial_line": _det(d1_p),
            "d2_hop1": _det(d2_h1),
            "d1_partial_ambig": _amb(a1, a1_hc),
            "d2_ambig": _amb(a2, a2_hc),
        },
        "pairs": {
            "pair_cf_changed": _pr(cf),
            "pair_cf_unchanged": _pr(cf, unchanged=True),
            "pair_cf_det_ambig": _pr(cf),
            "pair_d2_binding_swap": _pr(cf, swap=True),
        },
    }


def test_h_rule_edge_cases_exact_integer_counts() -> None:
    """Verify transient pass, one-seed pass, 60k abort, and none-by-100k abort (#6499, #6533)."""
    s1, s2 = ec6_x4r.PILOT_DEV_SEEDS

    # 1. Transient pass at 40k, fail at 50k, then stable pass at 80k & 90k -> MUST lock 90k.
    h_trans = {
        s1: {
            40000: _make_ckpt_counts(d2_h1=123),
            50000: _make_ckpt_counts(d2_h1=100),
            60000: _make_ckpt_counts(d2_h1=108),
            70000: _make_ckpt_counts(d2_h1=112),
            80000: _make_ckpt_counts(d2_h1=123),
            90000: _make_ckpt_counts(d2_h1=124),
        },
        s2: {
            40000: _make_ckpt_counts(d2_h1=123),
            50000: _make_ckpt_counts(d2_h1=102),
            60000: _make_ckpt_counts(d2_h1=110),
            70000: _make_ckpt_counts(d2_h1=114),
            80000: _make_ckpt_counts(d2_h1=122),
            90000: _make_ckpt_counts(d2_h1=123),
        },
    }
    assert ec6_x4r.decide_pilot_step(h_trans, 50000)["decision"] == "continue"
    assert ec6_x4r.decide_pilot_step(h_trans, 80000)["decision"] == "continue"
    d90 = ec6_x4r.decide_pilot_step(h_trans, 90000)
    assert d90["decision"] == "lock"
    assert d90["H_final"] == 90000
    assert d90["locked_interval"] == [80000, 90000]

    # 2. One-seed pass only across 40k..100k -> NEVER locks; aborts at 100k.
    steps = (40000, 50000, 60000, 70000, 80000, 90000, 100000)
    h_one = {
        s1: {st: _make_ckpt_counts(d2_h1=125) for st in steps},
        s2: {st: _make_ckpt_counts(d2_h1=90) for st in steps},
    }
    for st in steps[:-1]:
        assert ec6_x4r.decide_pilot_step(h_one, st)["decision"] == "continue"
    d100 = ec6_x4r.decide_pilot_step(h_one, 100000)
    assert d100["decision"] == "abort_no_lock_100k"
    assert d100["H_final"] is None

    # 3. 60k early abort fires ONLY when BOTH dev seeds have d2_hop1 < 20% (25/128 < 0.20 <= 26).
    h_abort60 = {
        s1: {
            40000: _make_ckpt_counts(d2_h1=6),
            50000: _make_ckpt_counts(d2_h1=12),
            60000: _make_ckpt_counts(d2_h1=25),
        },
        s2: {
            40000: _make_ckpt_counts(d2_h1=6),
            50000: _make_ckpt_counts(d2_h1=12),
            60000: _make_ckpt_counts(d2_h1=20),
        },
    }
    assert ec6_x4r.decide_pilot_step(h_abort60, 60000)["decision"] == "abort_early_60k"
    h_abort60[s2][60000] = _make_ckpt_counts(d2_h1=26)  # 26/128 = 0.203125 >= 0.20
    assert ec6_x4r.decide_pilot_step(h_abort60, 60000)["decision"] == "continue"

    # 4. Passing ONLY at 100k (failing 90k) -> abort at 100k.
    h_late = {
        s1: {st: _make_ckpt_counts(d2_h1=126 if st == 100000 else 90) for st in steps},
        s2: {st: _make_ckpt_counts(d2_h1=126 if st == 100000 else 90) for st in steps},
    }
    assert ec6_x4r.decide_pilot_step(h_late, 100000)["decision"] == "abort_no_lock_100k"


def test_plateau_boundary_via_real_metric_producer() -> None:
    """Verify exact 118->117->116/128 passes THROUGH evaluate_pilot_checkpoint (#6533)."""
    # Build synthetic 128-item singles & 32-item pairs (using train episodes) and a stub model
    # whose logits emit exact controlled counts for each slice.
    rng = np.random.default_rng(777)
    st: dict[str, object] = {}
    base_det = [ec6._gen_single_episode("d1_7of8", "train", rng, i % 8, st) for i in range(128)]
    base_amb = [
        ec6._gen_single_episode("d1_partial_ambig", "train", rng, 0, st) for _ in range(128)
    ]
    singles = {
        "depth0_direct": base_det,
        "d1_7of8": base_det,
        "d1_partial_line": base_det,
        "d2_hop1": base_det,
        "d1_partial_ambig": base_amb,
        "d2_ambig": base_amb,
    }
    p_cf = [ec6._gen_pair_episode("pair_cf_changed", "train", rng, i % 8, st) for i in range(32)]
    p_sw = [
        ec6._gen_pair_episode("pair_d2_binding_swap", "train", rng, i % 8, st) for i in range(32)
    ]
    pairs = {
        "pair_cf_changed": p_cf,
        "pair_cf_unchanged": p_cf,
        "pair_cf_det_ambig": p_cf,
        "pair_d2_binding_swap": p_sw,
    }

    class _ControlledModel(torch.nn.Module):
        """Returns exact target logits on first k_correct items, wrong class on rest."""

        def __init__(self, k_det: int) -> None:
            super().__init__()
            self.k_det = k_det
            self._call_idx = 0

        def forward(
            self, obs_x: torch.Tensor, obs_m: torch.Tensor, q_x: torch.Tensor
        ) -> torch.Tensor:
            bsz = obs_x.shape[0]
            logits = torch.full((bsz, 9), -10.0)
            # Calls 0..5 are the 6 slices in ec6.SLICES_TRAIN order; calls 6+ are pairs.
            if self._call_idx in (0, 1, 2, 4):  # depth0_direct, d1_7of8, d1_partial_line, d2_hop1
                for i in range(bsz):
                    t = base_det[i].target
                    cls = t if i < self.k_det else ((t + 1) % 8)
                    logits[i, cls] = 10.0
            elif self._call_idx in (3, 5):  # d1_partial_ambig, d2_ambig
                logits[:, 8] = 10.0
            else:
                # Pairs: make all exact.
                pair_call = self._call_idx - 6
                pn = ec6.SLICES_PAIR[pair_call // 2]
                is_a = (pair_call % 2) == 0
                peps = pairs[pn]
                eps = [e for p in peps for e in (p.side_a if is_a else p.side_b)]
                for i, ep in enumerate(eps):
                    logits[i, ep.target] = 10.0
            self._call_idx += 1
            return logits

    # Produce real checkpoint metrics for 118/128 -> 117/128 -> 116/128 (failed under 6-dec round).
    m40 = ec6_x4r.evaluate_pilot_checkpoint(_ControlledModel(118), singles, pairs, "cpu")
    m50 = ec6_x4r.evaluate_pilot_checkpoint(_ControlledModel(117), singles, pairs, "cpu")
    m60 = ec6_x4r.evaluate_pilot_checkpoint(_ControlledModel(116), singles, pairs, "cpu")
    assert m40["slices"]["d2_hop1"]["n_exact"] == 118
    assert m50["slices"]["d2_hop1"]["n_exact"] == 117
    assert m60["slices"]["d2_hop1"]["n_exact"] == 116
    hist = {40000: m40, 50000: m50, 60000: m60}
    assert ec6_x4r.checkpoint_passes(hist, 60000, expected_slice_n=128, expected_pair_n=32) is True

    # Two-item drop 118 -> 116 -> 116 MUST fail.
    m50_bad = ec6_x4r.evaluate_pilot_checkpoint(_ControlledModel(116), singles, pairs, "cpu")
    hist_bad = {40000: m40, 50000: m50_bad, 60000: m60}
    assert (
        ec6_x4r.checkpoint_passes(hist_bad, 60000, expected_slice_n=128, expected_pair_n=32)
        is False
    )

    # Below 90% (115/128) MUST fail.
    m60_low = ec6_x4r.evaluate_pilot_checkpoint(_ControlledModel(115), singles, pairs, "cpu")
    hist_low = {40000: m50, 50000: m60, 60000: m60_low}
    assert (
        ec6_x4r.checkpoint_passes(hist_low, 60000, expected_slice_n=128, expected_pair_n=32)
        is False
    )

    # Before 60k cannot use plateau branch.
    early_counts = {30000: (118, 128), 40000: (117, 128), 50000: (116, 128)}
    assert ec6_x4r.slice_meets_criterion(early_counts, 50000) is False


def test_input_fp_family_mmax_duplicates_order_6query_swap_and_graph_union() -> None:
    """Verify M_MAX cap, cross-family input_fp, duplicates, 6-query swap, and graph_fp (#6541)."""
    rng = np.random.default_rng(123456)
    stats: dict[str, object] = {}
    ep = ec6._gen_single_episode("d1_7of8", "train", rng, 0, stats)

    # Family, slice_name, label, and target changes yield identical model-input fingerprint.
    ep_q8 = replace(ep, family="Q8", slice_name="d2_hop1", target=7, label="abstain")
    assert ec6_x4r.input_fp(ep) == ec6_x4r.input_fp(ep_q8)

    # Observation permutation invariance + duplicate preservation (multiset, not set).
    obs = list(ep.observations)
    assert ec6_x4r.input_fp(ep) == ec6_x4r.input_fp(
        replace(ep, observations=tuple(reversed(obs)))
    )
    assert ec6_x4r.input_fp(ep) != ec6_x4r.input_fp(
        replace(ep, observations=tuple(obs + [obs[0]]))
    )

    # Hidden 41st observation beyond M_MAX=40 produces identical input_fp AND identical tensors.
    obs40 = tuple((obs * ((ec6.M_MAX // len(obs)) + 1))[: ec6.M_MAX])
    ep40 = replace(ep, observations=obs40)
    ep41 = replace(ep, observations=obs40 + ((0, (0,), 0),))
    assert ec6_x4r.input_fp(ep40) == ec6_x4r.input_fp(ep41)
    x40, m40, q40, _ = ec6.encode_episodes([ep40])
    x41, m41, q41, _ = ec6.encode_episodes([ep41])
    assert np.array_equal(x40, x41) and np.array_equal(m40, m41) and np.array_equal(q40, q41)

    # Binding-swap pair flattens ALL 6 evaluated queries (ec6.py:161-162).
    sw = ec6._gen_pair_episode("pair_d2_binding_swap", "train", rng, 0, stats)
    fps = ec6_x4r.flatten_pair_input_fps(sw)
    assert len(fps) == 6
    for idx, q_ep in enumerate(list(sw.side_a) + list(sw.side_b)):
        mut = replace(q_ep, family="Q8", target=(q_ep.target + 1) % 8)
        assert ec6_x4r.input_fp(mut) == fps[idx]

    # Graph fingerprint is episode-independent.
    ds = ec6._build_downstream_graphs([ep], np.random.default_rng(77), use_target=True, k=12)
    g1 = ec6_x4r.graph_fp(ds.node_ids[0], ds.op_ids[0], ds.fields[0], int(ds.start[0]))
    f_mut = ds.fields[0].copy()
    f_mut[0, 1] = (int(f_mut[0, 1]) + 1) % 12
    g2 = ec6_x4r.graph_fp(ds.node_ids[0], ds.op_ids[0], f_mut, int(ds.start[0]))
    assert g1 != g2


def _make_fake_core_fixture(
    tmp_path: Path, seeds: tuple[int, ...]
) -> dict[int, dict[str, object]]:
    """Build deterministic B6b-B core checkpoints + matching binding table for smoke seeds."""
    bindings: dict[int, dict[str, object]] = {}
    for idx, s in enumerate(seeds):
        core_seed = 891601 + idx
        cell_name = f"ec4-s2-{core_seed}-B6b-B"
        cdir = tmp_path / cell_name
        cdir.mkdir(parents=True, exist_ok=True)
        core = ec6_run.build_analytical_b6b(core_seed, "cpu")
        pt_p = cdir / "final.pt"
        rep_p = cdir / "report.json"
        torch.save(core.state_dict(), pt_p)
        rep_p.write_text(json.dumps({"seed": core_seed, "arm": "B6b-B"}) + "\n")
        bindings[s] = {
            "core_seed": core_seed,
            "cell_name": cell_name,
            "report_sha256": ec6_run.sha256_file(rep_p),
            "final_pt_sha256": ec6_run.sha256_file(pt_p),
        }
    return bindings


def test_binding_hash_mismatch_refusal(tmp_path: Path) -> None:
    """Verify report.json or final.pt hash mismatch and unknown seed raise before load."""
    s0 = ec6_x4r.SMOKE_TEST_SEEDS[0]
    bindings = _make_fake_core_fixture(tmp_path, (s0,))
    core, meta = ec6_x4r.verify_and_load_bound_core(tmp_path, s0, "cpu", bindings=bindings)
    assert meta["core_seed"] == 891601
    assert isinstance(core, torch.nn.Module)
    assert ec6.count_params(core) == 220

    # Against real locked CORE_BINDINGS, synthetic fixture MUST fail hash check immediately.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ec6_x4r.verify_and_load_bound_core(tmp_path, ec6_x4r.CONFIRM_SEEDS[0], "cpu")

    # Tamper report.json -> refused before torch.load.
    rep_p = tmp_path / "ec4-s2-891601-B6b-B" / "report.json"
    orig_rep = rep_p.read_text()
    rep_p.write_text('{"tampered": true}\n')
    with pytest.raises(ValueError, match="report.json SHA-256 mismatch"):
        ec6_x4r.verify_and_load_bound_core(tmp_path, s0, "cpu", bindings=bindings)
    rep_p.write_text(orig_rep)

    # Tamper final.pt -> refused before torch.load.
    pt_p = tmp_path / "ec4-s2-891601-B6b-B" / "final.pt"
    pt_p.write_bytes(pt_p.read_bytes() + b"x")
    with pytest.raises(ValueError, match="final.pt SHA-256 mismatch"):
        ec6_x4r.verify_and_load_bound_core(tmp_path, s0, "cpu", bindings=bindings)

    with pytest.raises(ValueError, match="No locked core binding"):
        ec6_x4r.verify_and_load_bound_core(tmp_path, 891699, "cpu", bindings=bindings)


def test_pilot_zero_held_out_access(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Assert pilot NEVER touches val/test tables, generate_eval_suite, or overlap check."""
    orig_pick = ec6._pick_table

    def _guard_pick(family: str, rng: np.random.Generator, *, group_only: bool = False):
        if family != "train":
            raise AssertionError(f"Pilot attempted non-train family access: {family!r}")
        return orig_pick(family, rng, group_only=group_only)

    def _forbid_eval(*args: object, **kwargs: object) -> object:
        raise AssertionError("Pilot must never call ec6.generate_eval_suite")

    def _forbid_overlap(*args: object, **kwargs: object) -> object:
        raise AssertionError("Pilot must never call run_sealed_overlap_check")

    monkeypatch.setattr(ec6, "_pick_table", _guard_pick)
    monkeypatch.setattr(ec6, "generate_eval_suite", _forbid_eval)
    monkeypatch.setattr(ec6_x4r, "run_sealed_overlap_check", _forbid_overlap)

    out_p = tmp_path / "pilot_smoke.json"
    rep = ec6_x4r.run_pilot(out_p, device="cpu", smoke=True)
    assert rep["schema"] == ec6_x4r.SCHEMA_PILOT
    assert rep["status"] == "completed"
    assert rep["arm"] == "transformer-inducer"
    assert rep["data_scope"] == "train_family_only_zero_held_out"
    assert rep["recipe"] == ec6_x4r.PILOT_FROZEN_RECIPE
    # Real produced pilot receipt MUST pass strict schema/hash/pool/replay verification (#6548).
    replayed = ec6_x4r.replay_and_verify_pilot_receipt(
        out_p, expected_sha256=ec6_run.sha256_file(out_p), smoke=True
    )
    assert replayed["replayed_decision"] == rep["decision"]
    loaded = json.loads(out_p.read_text())
    for s in ec6_x4r.PILOT_DEV_SEEDS:
        ck1 = loaded["per_seed"][str(s)]["1"]
        assert set(ck1["slices"].keys()) == set(ec6.SLICES_TRAIN)
        assert set(ck1["slices"]["d1_7of8"].keys()) == ec6_x4r.PILOT_SLICE_KEYS
        assert set(ck1["pairs"]["pair_cf_changed"].keys()) == ec6_x4r.PILOT_PAIR_KEYS


_CACHED_PILOT_POOL_DIGESTS: dict[bool, dict[str, str]] = {}


def _dev_pool_digests(smoke: bool) -> dict[str, str]:
    """Compute real dev-seed pool digests (train-family seeds 891691-891692 only)."""
    if smoke not in _CACHED_PILOT_POOL_DIGESTS:
        pps = ec6.SMOKE_POOL_PER_SLICE if smoke else ec6.TRAIN_POOL_PER_SLICE
        _CACHED_PILOT_POOL_DIGESTS[smoke] = {
            str(s): ec6.digest_pool(ec6.generate_train_pool(s, per_slice=pps, group_only=False)[0])
            for s in ec6_x4r.PILOT_DEV_SEEDS
        }
    return dict(_CACHED_PILOT_POOL_DIGESTS[smoke])


def _write_synthetic_locked_pilot(
    tmp_path: Path,
    *,
    smoke: bool,
    lock_step: int,
    abort_at_60k: bool = False,
    pool_digests: dict[str, str] | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Build a complete synthetic pilot receipt + matching lock file for lock-replay tests."""
    s1, s2 = ec6_x4r.PILOT_DEV_SEEDS
    ckpts = ec6_x4r.SMOKE_PILOT_CKPTS if smoke else ec6_x4r.PILOT_CKPTS
    ivs = ec6_x4r.SMOKE_PILOT_INTERVALS if smoke else ec6_x4r.PILOT_INTERVALS
    step_iv = ec6_x4r.SMOKE_INTERVAL_STEP if smoke else ec6_x4r.PILOT_INTERVAL_STEP
    n_s = ec6_x4r.SMOKE_PILOT_CHECK_PER_SLICE if smoke else ec6_x4r.PILOT_CHECK_PER_SLICE
    n_p = ec6_x4r.SMOKE_PILOT_PAIR_PER_SLICE if smoke else ec6_x4r.PILOT_PAIR_PER_SLICE
    pass_ex = n_s
    mid_ex = n_s // 2
    low_ex = 0
    pass_cf = n_p

    per_seed: dict[str, dict[str, object]] = {str(s1): {}, str(s2): {}}
    for ck in ckpts:
        if ck > lock_step:
            break
        if abort_at_60k and ck == (ec6_x4r.SMOKE_EARLY_ABORT_STEP if smoke else 60000):
            rec = _make_ckpt_counts(
                n=n_s, n_pairs=n_p, d1_7=mid_ex, d1_p=mid_ex, d2_h1=low_ex,
                a1=n_s, a2=n_s, cf=pass_cf,
            )
        elif ck in (lock_step - step_iv, lock_step):
            rec = _make_ckpt_counts(
                n=n_s, n_pairs=n_p, d1_7=pass_ex, d1_p=pass_ex, d2_h1=pass_ex,
                a1=n_s, a2=n_s, cf=pass_cf,
            )
        else:
            rec = _make_ckpt_counts(
                n=n_s, n_pairs=n_p, d1_7=mid_ex, d1_p=mid_ex, d2_h1=mid_ex,
                a1=n_s, a2=n_s, cf=pass_cf,
            )
        per_seed[str(s1)][str(ck)] = rec
        per_seed[str(s2)][str(ck)] = rec

    digs = dict(pool_digests) if pool_digests is not None else _dev_pool_digests(smoke)
    pilot_doc = {
        "schema": ec6_x4r.SCHEMA_PILOT,
        "status": "completed",
        "arm": ec6_x4r.PRIMARY_NEURAL_ARM,
        "dev_seeds": list(ec6_x4r.PILOT_DEV_SEEDS),
        "check_seed": ec6_x4r.PILOT_CHECK_SEED,
        "data_scope": "train_family_only_zero_held_out",
        "device": "cpu",
        "smoke": bool(smoke),
        "pool_digests": digs,
        "scheduled_ckpts": list(ckpts),
        "scheduled_intervals": [list(iv) for iv in ivs],
        "recipe": dict(ec6_x4r.PILOT_FROZEN_RECIPE),
        "code_hashes": ec6_x4r._code_hashes(),
        "per_seed": per_seed,
        "decision": {
            "decision": "lock",
            "H_final": lock_step,
            "locked_interval": [lock_step - step_iv, lock_step],
            "decided_at_step": lock_step,
        },
        "elapsed_s": 1.25,
    }
    pilot_p = tmp_path / f"pilot_{'smoke' if smoke else 'full'}_{lock_step}.json"
    pilot_p.write_text(json.dumps(pilot_doc, indent=2, sort_keys=True) + "\n")
    p_sha = ec6_run.sha256_file(pilot_p)

    lock_doc = {
        "schema": ec6_x4r.SCHEMA_LOCK,
        "smoke": bool(smoke),
        "decision": "lock",
        "user_approved": True,
        "H_final": lock_step,
        "locked_interval": [lock_step - step_iv, lock_step],
        "menu": "C",
        "primary_arm": ec6_x4r.PRIMARY_NEURAL_ARM,
        "shuffle_primary_arm": ec6_x4r.SHUFFLE_PRIMARY_ARM,
        "recipe": dict(ec6_x4r.PILOT_FROZEN_RECIPE),
        "code_hashes": ec6_x4r._code_hashes(),
        "pilot_receipt_sha256": p_sha,
        "confirm_seeds": list(ec6_x4r.SMOKE_TEST_SEEDS if smoke else ec6_x4r.CONFIRM_SEEDS),
    }
    lock_p = tmp_path / f"lock_{'smoke' if smoke else 'full'}_{lock_step}.json"
    lock_p.write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n")
    return pilot_p, lock_p, lock_doc


def test_lock_replay_and_formal_guards(tmp_path: Path) -> None:
    """Verify real pilot receipt replay, 60k abort replay, formal calib/proj/overlap guards."""
    # 1. Reserved CONFIRM_SEEDS refused in calibrate, project, smoke, and unlocked overlap (#6541).
    with pytest.raises(ValueError, match="reserved confirmation seed"):
        ec6_x4r.calibrate_cpu_x4r(ec6_x4r.CONFIRM_SEEDS[0], smoke=True)
    with pytest.raises(ValueError, match="reserved confirmation seed"):
        ec6_x4r.project_cost_x4r("cpu", seed=ec6_x4r.CONFIRM_SEEDS[0], smoke=True)
    with pytest.raises(ValueError, match="without validated lock_path"):
        ec6_x4r.run_sealed_overlap_check(ec6_x4r.CONFIRM_SEEDS, smoke=False)
    with pytest.raises(ValueError, match="Smoke mode is forbidden"):
        ec6_x4r.run_sealed_overlap_check(ec6_x4r.CONFIRM_SEEDS[:2], smoke=True)

    # 2. Formal calibration & projection require declared seed AND verified --core-root (#6542).
    with pytest.raises(ValueError, match="CALIB_SEED"):
        ec6_x4r.calibrate_cpu_x4r(891699, smoke=False, core_root=tmp_path)
    with pytest.raises(ValueError, match="--core-root"):
        ec6_x4r.calibrate_cpu_x4r(ec6_x4r.CALIB_SEED, smoke=False, core_root=None)
    with pytest.raises(ValueError, match="PROJECT_SEED"):
        ec6_x4r.project_cost_x4r("cpu", seed=891699, smoke=False, core_root=tmp_path)
    with pytest.raises(ValueError, match="--core-root"):
        ec6_x4r.project_cost_x4r("cpu", seed=ec6_x4r.PROJECT_SEED, smoke=False, core_root=None)

    # 3. Real pilot receipt replay in validate_lock_file (#6533):
    #    - all-zero SHA rejected
    #    - smoke/non-smoke mismatch rejected
    #    - 60k abort cannot be overridden by later passing 70k/80k
    pilot_ok, lock_ok, lock_doc = _write_synthetic_locked_pilot(
        tmp_path, smoke=False, lock_step=50000
    )
    assert ec6_x4r.validate_lock_file(lock_ok, pilot_ok, smoke=False)["H_final"] == 50000

    # All-zero SHA rejected.
    bad_zero = tmp_path / "lock_zero.json"
    bad_zero.write_text(json.dumps({**lock_doc, "pilot_receipt_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        ec6_x4r.validate_lock_file(bad_zero, pilot_ok, smoke=False)

    # Smoke pilot rejected for non-smoke lock.
    pilot_sm, lock_sm, _ = _write_synthetic_locked_pilot(tmp_path, smoke=True, lock_step=24)
    assert ec6_x4r.validate_lock_file(lock_sm, pilot_sm, smoke=True)["H_final"] == 24
    with pytest.raises(ValueError, match="smoke="):
        ec6_x4r.validate_lock_file(lock_sm, pilot_sm, smoke=False)

    # 60k abort cannot be bypassed by appending later checkpoints (80k lock attempt MUST fail).
    pilot_ab, lock_ab, _ = _write_synthetic_locked_pilot(
        tmp_path, smoke=False, lock_step=80000, abort_at_60k=True
    )
    with pytest.raises(ValueError, match="first-stop schedule|did not lock|replayed"):
        ec6_x4r.validate_lock_file(lock_ab, pilot_ab, smoke=False)

    # 4. Pre-lock smoke calibrate & project outputs (all 6 lockable horizons 50k..100k priced).
    cal = ec6_x4r.calibrate_cpu_x4r(ec6_x4r.CALIB_SEED, smoke=True)
    assert cal["calibration_ok"] is True
    assert cal["overlap_checker_unit_tests"]["m_max_cap_invariant"] is True

    proj = ec6_x4r.project_cost_x4r("cpu", seed=ec6_x4r.PROJECT_SEED, smoke=True)
    assert proj["reserved_confirm_seeds_accessed"] is False
    assert "sealed_overlap_audit_1x_min" in proj
    assert proj["c5_arrays_per_snapshot"]["C"] >= 1500
    pm = proj["peak_memory_by_component"]
    assert "component_0_pilot_dual_state_and_eval_cuda_delta_bytes" in pm
    assert "component_0_pilot_dual_state_param_opt_bytes" in pm
    assert pm["component_2_setup_peak_host_bytes"] > 0
    assert "component_5_verify_measured_recount_peak_cuda_delta_bytes" in pm
    assert set(proj["measurement_basis"].keys()) >= {
        "c0_pilot_setup",
        "c1_train_steps",
        "c2_setup_data_gen",
        "c3_eval_singles_pairs_2snap",
        "c4_downstream_b6b_2snap",
        "c5_verify_recount_2snap",
        "sealed_overlap_audit_1x",
    }
    for h_val in ec6_x4r.LOCKABLE_HORIZONS:
        assert str(h_val) in proj["prepriced_confirmation_menus_8_seeds_min"]["C"]


def test_pilot_receipt_schema_hash_and_count_identity_rejections(tmp_path: Path) -> None:
    """Verify #6548 schema, code_hashes, pool_digests, recipe, and count-identity checks."""
    pilot_p, lock_p, lock_doc = _write_synthetic_locked_pilot(
        tmp_path, smoke=True, lock_step=24
    )
    base_pilot = json.loads(pilot_p.read_text())

    def _check_reject(
        tag: str,
        *,
        pilot_mut: dict[str, object] | None = None,
        lock_mut: dict[str, object] | None = None,
        match: str,
    ) -> None:
        pp = tmp_path / f"p_{tag}.json"
        lp = tmp_path / f"l_{tag}.json"
        p_obj = pilot_mut if pilot_mut is not None else base_pilot
        pp.write_text(json.dumps(p_obj, indent=2, sort_keys=True) + "\n")
        l_obj = dict(lock_mut if lock_mut is not None else lock_doc)
        l_obj["pilot_receipt_sha256"] = ec6_run.sha256_file(pp)
        lp.write_text(json.dumps(l_obj, indent=2, sort_keys=True) + "\n")
        with pytest.raises(ValueError, match=match):
            ec6_x4r.validate_lock_file(lp, pp, smoke=True)

    # 1. Missing top-level producer key (e.g. code_hashes omitted).
    p_no_hash = dict(base_pilot)
    p_no_hash.pop("code_hashes")
    _check_reject("no_hash", pilot_mut=p_no_hash, match="top-level schema keys")

    # 2. Tampered code_hashes (all-zero ec6_x4r.py hash).
    p_bad_hash = json.loads(json.dumps(base_pilot))
    p_bad_hash["code_hashes"]["ec6_x4r.py"] = "0" * 64
    _check_reject("bad_hash", pilot_mut=p_bad_hash, match="code_hashes")

    # 3. Tampered pool_digests.
    p_bad_pool = json.loads(json.dumps(base_pilot))
    p_bad_pool["pool_digests"][str(ec6_x4r.PILOT_DEV_SEEDS[0])] = "0" * 64
    _check_reject("bad_pool", pilot_mut=p_bad_pool, match="pool_digests")

    # 4. Tampered frozen recipe in pilot OR lock.
    p_bad_rec = json.loads(json.dumps(base_pilot))
    p_bad_rec["recipe"]["lr"] = 1e-2
    _check_reject("bad_rec_pilot", pilot_mut=p_bad_rec, match="frozen recipe")

    l_bad_rec = json.loads(json.dumps(lock_doc))
    l_bad_rec["recipe"]["lr"] = 1e-2
    _check_reject("bad_rec_lock", lock_mut=l_bad_rec, match="PILOT_FROZEN_RECIPE")

    l_bad_hash = json.loads(json.dumps(lock_doc))
    l_bad_hash["code_hashes"]["ec6_x4r.py"] = "0" * 64
    _check_reject("bad_hash_lock", lock_mut=l_bad_hash, match="code_hashes")

    # 5. Contradictory slice counts: n_exact=16 AND n_abstain=16 on n=16.
    p_contra = json.loads(json.dumps(base_pilot))
    s_rec = p_contra["per_seed"][str(ec6_x4r.PILOT_DEV_SEEDS[0])]["24"]["slices"]["d2_hop1"]
    s_rec["n_abstain"] = 16
    s_rec["abstain_rate"] = 1.0
    _check_reject("contra_counts", pilot_mut=p_contra, match="n_committed")

    # 6. Mismatched derived rate (exact_acc disagrees with n_exact / n).
    p_bad_rate = json.loads(json.dumps(base_pilot))
    s_rec2 = p_bad_rate["per_seed"][str(ec6_x4r.PILOT_DEV_SEEDS[0])]["24"]["slices"]["d2_hop1"]
    s_rec2["exact_acc"] = 0.0
    _check_reject("bad_rate", pilot_mut=p_bad_rate, match="rate exact_acc")

    # 7. Contradictory pair counts: n_pair_exact > min(n_swap_exact, n_untouched_exact).
    p_bad_pair = json.loads(json.dumps(base_pilot))
    pr_rec = p_bad_pair["per_seed"][str(ec6_x4r.PILOT_DEV_SEEDS[0])]["24"]["pairs"][
        "pair_d2_binding_swap"
    ]
    pr_rec["n_swap_exact"] = 0
    pr_rec["swap_exact_rate"] = 0.0
    _check_reject("bad_pair", pilot_mut=p_bad_pair, match="min\\(swap=")

    # 8. #6557: pair_cf_changed / pair_cf_det_ambig with exact>0 & zero flips (consistent rates!).
    for pn_cf in ("pair_cf_changed", "pair_cf_det_ambig"):
        p_no_flip = json.loads(json.dumps(base_pilot))
        pr_cf = p_no_flip["per_seed"][str(ec6_x4r.PILOT_DEV_SEEDS[0])]["24"]["pairs"][pn_cf]
        pr_cf["n_flips"] = 0
        pr_cf["paired_decision_flip_rate"] = 0.0
        _check_reject(f"no_flip_{pn_cf}", pilot_mut=p_no_flip, match="n_flips")

    # 9. #6557: pair_cf_unchanged with exact=n_pairs AND flips=n_pairs (consistent rates!).
    p_unch_flip = json.loads(json.dumps(base_pilot))
    pr_un = p_unch_flip["per_seed"][str(ec6_x4r.PILOT_DEV_SEEDS[0])]["24"]["pairs"][
        "pair_cf_unchanged"
    ]
    pr_un["n_flips"] = pr_un["n_pairs"]
    pr_un["paired_decision_flip_rate"] = 1.0
    _check_reject("unch_flip", pilot_mut=p_unch_flip, match="n_pair_exact.*n_flips")

    # 10. #6558: deterministic n_forced_8way_exact > n_exact + n_abstain (consistent rates!).
    p_fex = json.loads(json.dumps(base_pilot))
    s_fex = p_fex["per_seed"][str(ec6_x4r.PILOT_DEV_SEEDS[0])]["16"]["slices"]["d2_hop1"]
    s_fex["n_exact"] = 8
    s_fex["exact_acc"] = 8.0 / s_fex["n"]
    s_fex["n_abstain"] = 0
    s_fex["abstain_rate"] = 0.0
    s_fex["n_committed"] = s_fex["n"]
    s_fex["commit_rate"] = 1.0
    s_fex["n_forced_8way_exact"] = 12
    s_fex["forced_8way_value_acc"] = 12.0 / s_fex["n"]
    _check_reject("fex_bound", pilot_mut=p_fex, match="n_forced_8way_exact")

    # 11. #6558: binding swap n_swap_exact > n_flips (consistent rates!).
    p_sw_fl = json.loads(json.dumps(base_pilot))
    pr_sw1 = p_sw_fl["per_seed"][str(ec6_x4r.PILOT_DEV_SEEDS[0])]["24"]["pairs"][
        "pair_d2_binding_swap"
    ]
    pr_sw1["n_flips"] = 0
    pr_sw1["paired_decision_flip_rate"] = 0.0
    _check_reject("sw_gt_flips", pilot_mut=p_sw_fl, match="n_swap_exact.*n_flips")

    # 12. #6558: binding swap intersection bound n_pair_exact < n_swap_exact + n_untouched - n.
    p_sw_int = json.loads(json.dumps(base_pilot))
    pr_sw2 = p_sw_int["per_seed"][str(ec6_x4r.PILOT_DEV_SEEDS[0])]["16"]["pairs"][
        "pair_d2_binding_swap"
    ]
    pr_sw2["n_swap_exact"] = pr_sw2["n_pairs"]
    pr_sw2["swap_exact_rate"] = 1.0
    pr_sw2["n_untouched_exact"] = pr_sw2["n_pairs"]
    pr_sw2["untouched_inv_rate"] = 1.0
    pr_sw2["n_flips"] = pr_sw2["n_pairs"]
    pr_sw2["paired_decision_flip_rate"] = 1.0
    pr_sw2["n_pair_exact"] = 0
    pr_sw2["pair_exact_rate"] = 0.0
    _check_reject("sw_inter", pilot_mut=p_sw_int, match="n_swap_exact.*n_untouched_exact")


def test_formal_overlap_per_size_synthetic_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify #6547 formal overlap catches collisions unique to every non-confirm size/role.

    Uses 100% synthetic stubbed generators — ZERO real draws on reserved CONFIRM_SEEDS.
    """
    state: dict[str, str | None] = {"collide": None}

    ep_ids: dict[str, int] = {}
    gr_ids: dict[str, int] = {}

    base_tbl = tuple(tuple((i + j) % 8 for j in range(8)) for i in range(8))

    def _mk_ep(tag: str) -> ec6.Episode:
        # Mathematically injective tag -> Episode mapping so unrelated tags NEVER collide.
        idx = ep_ids.setdefault(tag, len(ep_ids) + 1)
        d0, d1, d2, d3 = idx % 8, (idx // 8) % 8, (idx // 64) % 8, (idx // 512) % 8
        obs = ((d0, (d1, d2), d3),)
        return ec6.Episode(
            observations=obs,
            q_s=(idx // 4096) % 8,
            q_op=d0,
            label="forced",
            target=0,
            family="train",
            slice_name="d1_7of8",
            proof_depth=1,
            d1_only_forced=True,
            base_table=base_tbl,
        )

    def _mk_graph_fp(tag: str) -> str:
        idx = gr_ids.setdefault(tag, len(gr_ids) + 1)
        nids = np.array([idx % 100, (idx // 100) % 100, 2, 3], dtype=np.int64)
        oids = np.array([0, idx % 17, 1, 2], dtype=np.int64)
        flds = np.zeros((4, 4), dtype=np.int64)
        flds[0, 0] = idx
        return ec6_x4r.graph_fp(nids, oids, flds, 0)

    def _fake_extract_suite(seed: int, *, smoke: bool = False):
        mode = "sm" if smoke else "full"
        c = state["collide"]
        in_tag = f"suite_{seed}_{mode}"
        tg_tag = f"tg_{seed}_{mode}"
        rg_tag = f"rg_{seed}_{mode}"
        if c == "hist_891601_smoke_suite" and seed == 891601 and smoke:
            in_tag = f"suite_{ec6_x4r.CONFIRM_SEEDS[0]}_full"
        elif c == "proj_891694_smoke_suite" and seed == ec6_x4r.PROJECT_SEED and smoke:
            in_tag = f"suite_{ec6_x4r.CONFIRM_SEEDS[0]}_full"
        elif c == "cross_role_graph" and seed == 891601 and not smoke:
            # Put confirmation target graph into historical RETAINED graph set!
            rg_tag = f"tg_{ec6_x4r.CONFIRM_SEEDS[0]}_full"
        ep = _mk_ep(in_tag)
        return {ec6_x4r.input_fp(ep)}, {_mk_graph_fp(tg_tag)}, {_mk_graph_fp(rg_tag)}

    def _fake_pool(seed: int, per_slice: int = 400, *, group_only: bool = False):
        c = state["collide"]
        tag = f"pool_{seed}_{per_slice}_{int(group_only)}"
        if c == "calib_120" and seed == ec6_x4r.CALIB_SEED and per_slice == 120 and not group_only:
            tag = f"suite_{ec6_x4r.CONFIRM_SEEDS[0]}_full"
        elif c == "hist_891601_24" and seed == 891601 and per_slice == 24 and not group_only:
            tag = f"suite_{ec6_x4r.CONFIRM_SEEDS[0]}_full"
        elif c == "hist_891601_120" and seed == 891601 and per_slice == 120 and not group_only:
            tag = f"suite_{ec6_x4r.CONFIRM_SEEDS[0]}_full"
        return [_mk_ep(tag)], {}

    def _fake_fresh(seed: int, *, smoke: bool = False, slice_only: str | None = None):
        return [_mk_ep(f"diag_{seed}_{int(smoke)}_{slice_only}")], [], {}

    def _fake_part34(*, smoke: bool = False):
        return {ec6_x4r.input_fp(_mk_ep(f"p34_{int(smoke)}"))}

    def _fake_pilot_check(seed: int, *, smoke: bool = False):
        ep = _mk_ep(f"pchk_{seed}_{int(smoke)}")
        return {"d1_7of8": [ep]}, {}

    monkeypatch.setattr(ec6_x4r, "_extract_suite_fingerprints", _fake_extract_suite)
    monkeypatch.setattr(ec6, "generate_train_pool", _fake_pool)
    monkeypatch.setattr(ec6_diag, "_build_fresh_train_check", _fake_fresh)
    monkeypatch.setattr(ec6_x4r, "_collect_diag_part3a_and_part4_fps", _fake_part34)
    monkeypatch.setattr(ec6_x4r, "build_pilot_check_suite", _fake_pilot_check)

    # Build a valid non-smoke pilot + lock matching our synthetic dev pools.
    fake_digs = {
        str(s): ec6.digest_pool(_fake_pool(s, per_slice=ec6.TRAIN_POOL_PER_SLICE)[0])
        for s in ec6_x4r.PILOT_DEV_SEEDS
    }
    pilot_p, lock_p, _ = _write_synthetic_locked_pilot(
        tmp_path, smoke=False, lock_step=50000, pool_digests=fake_digs
    )

    # Baseline clean: overlap_ok=True.
    ov0 = ec6_x4r.run_sealed_overlap_check(
        ec6_x4r.CONFIRM_SEEDS, smoke=False, lock_path=lock_p, pilot_receipt_path=pilot_p
    )
    assert ov0["overlap_ok"] is True

    # Each injected size/role collision MUST flip overlap_ok=False!
    for case in (
        "calib_120",
        "hist_891601_smoke_suite",
        "hist_891601_24",
        "hist_891601_120",
        "proj_891694_smoke_suite",
        "cross_role_graph",
    ):
        state["collide"] = case
        ov = ec6_x4r.run_sealed_overlap_check(
            ec6_x4r.CONFIRM_SEEDS, smoke=False, lock_path=lock_p, pilot_receipt_path=pilot_p
        )
        assert ov["overlap_ok"] is False, f"Missed injected formal overlap case: {case}"
        if case == "cross_role_graph":
            assert ov["union_graph_fp_overlap_count"] > 0
            assert ov["target_graph_fp_overlap_count"] == 0
            assert ov["retained_graph_fp_overlap_count"] == 0
        else:
            assert ov["input_fp_overlap_count"] > 0


def test_smoke_run_verify_tamper_suite_and_aggregation(tmp_path: Path) -> None:
    """Exercise smoke confirmation on SMOKE_TEST_SEEDS + #6538 tamper regressions."""
    s0, s1 = ec6_x4r.SMOKE_TEST_SEEDS
    core_dir = tmp_path / "cores"
    bindings = _make_fake_core_fixture(core_dir, (s0, s1))

    ov = ec6_x4r.run_sealed_overlap_check((s0, s1), smoke=True)
    assert ov["overlap_ok"] is True
    assert ov["union_graph_fp_overlap_count"] == 0

    _, lock_p, lock = _write_synthetic_locked_pilot(tmp_path, smoke=True, lock_step=24)
    run_root = tmp_path / "run_root"
    plan = ec6_x4r._confirm_seed_plan(s0, lock, "cpu", smoke=True, bindings=bindings)

    ec6_x4r.run_confirm_seed_cell(run_root, core_dir, plan, bindings=bindings)
    cell_dir = run_root / plan["name"]
    row = ec6_x4r.recount_confirm_seed_cell(cell_dir, core_dir, plan, bindings=bindings)
    assert row["core_binding"]["core_seed"] == 891601
    assert ec6_x4r.SHUFFLE_PRIMARY_ARM in row["snapshot_final"]["singles"]

    # #6538 tamper 1: emptying report.files MUST fail.
    rep_p = cell_dir / "report.json"
    orig_rep = rep_p.read_text()
    rep_obj = json.loads(orig_rep)
    rep_p.write_text(json.dumps({**rep_obj, "files": {}}))
    with pytest.raises(ValueError, match="manifest key set mismatch"):
        ec6_x4r.recount_confirm_seed_cell(cell_dir, core_dir, plan, bindings=bindings)

    # #6538 tamper 2: altering report.H_final MUST fail.
    rep_p.write_text(json.dumps({**rep_obj, "H_final": 999}))
    with pytest.raises(ValueError, match="report H_final mismatch"):
        ec6_x4r.recount_confirm_seed_cell(cell_dir, core_dir, plan, bindings=bindings)

    # #6538 tamper 3: emptying snapshot_final.singles MUST fail.
    bad_snap = dict(rep_obj["snapshot_final"], singles={})
    rep_p.write_text(json.dumps({**rep_obj, "snapshot_final": bad_snap}))
    with pytest.raises(ValueError, match="disagrees with independent replay"):
        ec6_x4r.recount_confirm_seed_cell(cell_dir, core_dir, plan, bindings=bindings)
    rep_p.write_text(orig_rep)

    # #6538 tamper 4: deleting a training trace file MUST fail.
    tr_p = cell_dir / "transformer_inducer_trace.jsonl"
    orig_tr = tr_p.read_text()
    tr_p.unlink()
    with pytest.raises(ValueError, match="missing receipt file"):
        ec6_x4r.recount_confirm_seed_cell(cell_dir, core_dir, plan, bindings=bindings)
    tr_p.write_text(orig_tr)

    # #6538 aggregation 1: run_valid=False MUST force paired_deltas_validated=False even if 4k OK.
    row_bad_fin = json.loads(json.dumps(row))
    row_bad_fin["snapshot_final"]["controls"]["seed_valid"] = False
    row_bad_fin["snapshot_4k"]["controls"]["seed_valid"] = True
    dec_bad_fin = ec6_x4r.aggregate_x4r_decision([row_bad_fin], ov, "C", smoke=True)
    assert dec_bad_fin["run_valid"] is False
    assert dec_bad_fin["paired_deltas_validated"] is False
    assert dec_bad_fin["paired_deltas_status"] == "descriptive_only_unvalidated_run_invalid"

    # #6538 aggregation 2: non-smoke aggregation rejects < 8 seeds or duplicate seeds.
    with pytest.raises(ValueError, match="8 distinct locked CONFIRM_SEEDS"):
        ec6_x4r.aggregate_x4r_decision([row], ov, "C", smoke=False)


def test_two_snapshot_exact_parity_with_ec6_train() -> None:
    """Verify _train_two_snapshots matches ec6.train_model_on_pool bit-for-bit on smoke seed."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    s0 = ec6_x4r.SMOKE_TEST_SEEDS[0]
    pool, _ = ec6.generate_train_pool(s0, per_slice=ec6.SMOKE_POOL_PER_SLICE, group_only=False)
    m_ref = ec6.build_inducer("transformer-inducer", s0, "cpu")
    ec6.train_model_on_pool(m_ref, "transformer-inducer", pool, s0, 24, 16, "cpu", lambda _: None)
    m_x4r = ec6.build_inducer("transformer-inducer", s0, "cpu")
    snap_mid, _, _ = ec6_x4r._train_two_snapshots(
        m_x4r, "transformer-inducer", pool, s0, 24, 32, 16, "cpu"
    )
    ref_sd = m_ref.state_dict()
    assert set(snap_mid.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        assert torch.equal(snap_mid[k], ref_sd[k]), f"weight mismatch at {k}"


def test_c2_host_peak_retains_simultaneous_artifacts_and_rejects_active_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify #6568: C2 host peak retains bank + both pools + suite, and active tracing fails."""
    one_mib = 1024 * 1024

    class _FakeBank:
        def cache_clear(self) -> None:
            pass

        def __call__(self) -> dict[str, bytes]:
            return {"bank": bytes(64)}

    def _fake_pool(seed: int, per_slice: int = 24, *, group_only: bool = False):
        return [bytearray(one_mib)], {}

    def _fake_suite(seed: int, *, smoke: bool = False):
        return {"buf": bytearray(one_mib)}

    monkeypatch.setattr(ec6, "isotopy_split_tables", _FakeBank())
    monkeypatch.setattr(ec6, "generate_train_pool", _fake_pool)
    monkeypatch.setattr(ec6, "generate_eval_suite", _fake_suite)

    peak = ec6_x4r._measure_c2_setup_host_peak_bytes(
        ec6_x4r.PROJECT_SEED, ec6.SMOKE_POOL_PER_SLICE, smoke=True
    )
    assert peak >= 3 * one_mib
    assert not tracemalloc.is_tracing()

    tracemalloc.start()
    try:
        with pytest.raises(RuntimeError, match="tracemalloc to be inactive"):
            ec6_x4r.project_cost_x4r("cpu", seed=ec6_x4r.PROJECT_SEED, smoke=True)
    finally:
        tracemalloc.stop()
