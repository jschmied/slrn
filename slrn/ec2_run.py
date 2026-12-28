"""CLI runner and tamper-proof standalone verifier for E-C Phase 1 Stage 2 (I-030)."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import ec2

CELLS = tuple((seed, arm) for seed in ec2.SEEDS for arm in ec2.ARMS)
STORES = (
    ("m8b", "m8b", "m8b"),
    ("m8b_slot_factored", "m8b", "slot-factored"),
    ("m8b_slot_dense", "m8b", "slot-dense"),
    ("slot_factored", "slot", "slot-factored"),
    ("slot_dense", "slot", "slot-dense"),
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wrong_table_sanity(wt_q8_joint, wt_q8_n, wt_cfr_a_joint, wt_cfr_b_joint, wt_cfr_n):
    """Strict <50% on unseen-Q8 AND strict <50% two-side mean (A+B)/(2n) on cf-algebra-route."""
    q8_ok = wt_q8_n > 0 and (wt_q8_joint * 2 < wt_q8_n)
    cfr_ok = wt_cfr_n > 0 and ((wt_cfr_a_joint + wt_cfr_b_joint) < wt_cfr_n)
    return q8_ok and cfr_ok


def eval_panels(seed, smoke):
    """Generate all frozen zero-gradient Stage 2 + D4 bridge panels."""
    size = 8 if smoke else ec2.BATCH
    ks = (16,) if smoke else ec2.KS
    out = []
    # 1. D4 Stage-1 Bridge panels
    for k in ks:
        max_d = 2 if smoke else min(8, k // 2)
        for d in range(1, max_d + 1):
            out.append(
                (
                    f"d4-bridge-heldout-k{k}-d{d}",
                    "d4-bridge-heldout",
                    ec2.generate_d4_bridge("heldout", [seed, 9601, k, d], size, k, d),
                )
            )
            out.append(
                (
                    f"d4-bridge-cf-answer-k{k}-d{d}",
                    "d4-bridge-cf-answer",
                    ec2.generate_d4_bridge("cf-answer", [seed, 9602, k, d], size, k, d),
                )
            )
    for d in (2,) if smoke else range(2, 9):
        out.append(
            (
                f"d4-bridge-cf-route-k16-d{d}",
                "d4-bridge-cf-route",
                ec2.generate_d4_bridge("cf-route", [seed, 9603, 16, d], size, 16, d),
            )
        )
    out.append(
        (
            "d4-bridge-midfork-k16-d3",
            "d4-bridge-midfork",
            ec2.generate_d4_bridge("midfork", [seed, 9604, 16, 3], size, 16),
        )
    )
    # 2. Unseen order-8 algebras (Q8, Z4xZ2, non-isotopic non-associative loops)
    for tag, kind, salt in (("Q8", "Q8", 9605), ("Z4xZ2", "Z4xZ2", 9606), ("latin", "latin", 9607)):
        for k in ks:
            max_d = 2 if smoke else min(8, k // 2)
            for d in range(1, max_d + 1):
                out.append(
                    (
                        f"unseen-{tag}-k{k}-d{d}",
                        f"unseen-{tag}",
                        ec2.generate_unseen_algebra(kind, [seed, salt, k, d], size, k, d),
                    )
                )
    # 3. Separated transition vs branch interventions (Q8 <-> Z4xZ2)
    out.append(
        (
            "cf-algebra-answer-k16-d2",
            "cf-algebra-answer",
            ec2.generate_cf_algebra_answer([seed, 9608, 16, 2], size, 16),
        )
    )
    for d in (3,) if smoke else range(3, 9):
        out.append(
            (
                f"cf-algebra-route-k16-d{d}",
                "cf-algebra-route",
                ec2.generate_cf_algebra_route([seed, 9609, 16, d], size, 16, d),
            )
        )
    for d in (2,) if smoke else range(2, 9):
        out.append(
            (
                f"cf-branch-only-k16-d{d}",
                "cf-branch-only",
                ec2.generate_cf_branch_only([seed, 9610, 16, d], size, 16, d),
            )
        )
    return out


def build_model(arm, seed, device):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = ec2.GRUCayleyCore() if arm == "gru-cayley-B" else ec2.ProgrammableCayleyCore()
    return model.to(device)


def cell_plan(seed, arm, device, smoke):
    return {
        "name": f"ec2-O8-{seed}-{arm}",
        "seed": seed,
        "arm": arm,
        "device": device,
        "smoke": smoke,
        "steps": ec2.SMOKE_STEPS if smoke else ec2.LONG_STEPS,
        "batch": 16 if smoke else ec2.BATCH,
        "ec2_sha256": sha256_file(Path(ec2.__file__)),
        "run_sha256": sha256_file(Path(__file__)),
    }


def check_resume_cell(out):
    """Refuse an incomplete cell directory explicitly by path before restarting under --resume."""
    if out.exists() and not (out / "report.json").is_file():
        raise FileExistsError(
            f"incomplete cell directory (missing report.json): {out}; "
            "move it outside ROOT before re-running with --resume"
        )


def _build_shared_graph(batch, graph_mode, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    g_keys, g_pay, start_q = ec2.build_graph_tensors(batch, device)
    if device == "cuda":
        torch.cuda.synchronize()
    prep_s = perf_counter() - t0
    t0 = perf_counter()
    g_bank = ec2.store_graph(g_keys, g_pay, graph_mode)
    if device == "cuda":
        torch.cuda.synchronize()
    build_s = perf_counter() - t0
    return g_bank, start_q, prep_s, build_s


def _validate_cert(cert, label):
    """Require finite nonnegative error < 1e-4, finite positive cond, active slots, exact IDs."""
    if not isinstance(cert, dict):
        raise ValueError(f"missing cert dict on {label}")
    err = cert.get("max_abs_err")
    cond = cert.get("max_cond")
    all_active = cert.get("all_active")
    ids_exact = cert.get("ids_exact")
    if (
        isinstance(err, bool)
        or not isinstance(err, (int, float))
        or not math.isfinite(err)
        or err < 0.0
        or err >= 1e-4
    ):
        raise ValueError(f"invalid cert max_abs_err on {label}: {err!r}")
    if (
        isinstance(cond, bool)
        or not isinstance(cond, (int, float))
        or not math.isfinite(cond)
        or cond <= 0.0
    ):
        raise ValueError(f"invalid cert max_cond on {label}: {cond!r}")
    if all_active is not True or ids_exact is not True:
        raise ValueError(f"invalid cert active/ids on {label}")
    return float(err), float(cond)


def _check_gt_array(arr, expected, label):
    if not np.issubdtype(arr.dtype, np.integer) or arr.shape != expected.shape:
        raise ValueError(f"invalid ground-truth dtype/shape on {label}")
    if not np.array_equal(arr.astype(np.int64), expected):
        raise ValueError(f"ground-truth tampered on {label}")


def _is_wrong_table_panel(group, batch):
    return (group == "unseen-Q8" and batch.node_ids.shape[1] == 16) or (
        group == "cf-algebra-route"
    )


def run_cell(root, plan):
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    device = plan["device"]
    arm = plan["arm"]
    seed = plan["seed"]
    model = build_model(arm, seed, device)
    torch.save(model.state_dict(), out / "init.pt")

    trace_path = out / "trace.jsonl"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    with open(trace_path, "w") as tf:
        stream = ec2.fit_model(
            model,
            arm,
            seed,
            plan["steps"],
            plan["batch"],
            device,
            lambda row: tf.write(json.dumps(row, sort_keys=True) + "\n"),
        )
    if device == "cuda":
        torch.cuda.synchronize()
    train_s = perf_counter() - t0
    peak_bytes = int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
    torch.save(model.state_dict(), out / "final.pt")

    t_eval0 = perf_counter()
    panel_results = {}
    file_hashes = {
        "init.pt": sha256_file(out / "init.pt"),
        "final.pt": sha256_file(out / "final.pt"),
        "trace.jsonl": sha256_file(trace_path),
    }
    max_m8b_err = 0.0
    max_m8b_cond = 0.0
    for pname, group, batch in eval_panels(seed, plan["smoke"]):
        idx_res = ec2.indexed_check(batch)
        bad_b = batch.table_b is not None and idx_res["b_joint"] != idx_res["n"]
        if idx_res["a_joint"] != idx_res["n"] or bad_b:
            raise ValueError(f"indexed oracle failed on {pname}")
        obs_res = ec2.evaluate_obs_indexed(batch)
        obs_bad_b = batch.table_b is not None and obs_res["b_joint"] != obs_res["n"]
        if obs_res["a_joint"] != obs_res["n"] or obs_bad_b:
            raise ValueError(f"obs-indexed control failed on {pname}")

        entry = {"group": group, "indexed": idx_res, "obs_indexed": obs_res, "stores": {}}
        saved = {
            "answer_a": batch.answer_a,
            "lengths_a": batch.lengths_a,
            "route_a": batch.route_a.astype(np.int8),
        }
        if batch.table_b is not None:
            saved.update(
                answer_b=batch.answer_b,
                lengths_b=batch.lengths_b,
                route_b=batch.route_b.astype(np.int8),
            )

        # Share M_graph across stores with identical graph_mode to isolate M_op cleanly.
        g_cache = {
            "m8b": _build_shared_graph(batch, "m8b", device),
            "slot": _build_shared_graph(batch, "slot", device),
        }

        for store_tag, g_mode, op_mode in STORES:
            res, arrs = ec2.evaluate_panel(
                model, batch, g_mode, op_mode, device, prebuilt_graph=g_cache[g_mode]
            )
            entry["stores"][store_tag] = res
            for key, val in arrs.items():
                saved[f"{store_tag}_{key}"] = val
            if op_mode == "m8b":
                for ck in ("cert_a", "cert_b") if batch.table_b is not None else ("cert_a",):
                    err, cond = _validate_cert(res.get(ck), f"{pname} {store_tag} {ck}")
                    max_m8b_err = max(max_m8b_err, err)
                    max_m8b_cond = max(max_m8b_cond, cond)

        if _is_wrong_table_panel(group, batch):
            w_raw = hashlib.sha256(f"{seed}:9701:{pname}".encode()).digest()[:8]
            w_seed = int.from_bytes(w_raw, "little")
            w_res, w_arrs = ec2.evaluate_panel(
                model,
                batch,
                "m8b",
                "m8b",
                device,
                wrong_table_seed=w_seed,
                prebuilt_graph=g_cache["m8b"],
            )
            entry["stores"]["wrong_table_same_branch"] = w_res
            for key, val in w_arrs.items():
                saved[f"wrong_table_same_branch_{key}"] = val
            for ck in ("cert_a", "cert_b") if batch.table_b is not None else ("cert_a",):
                err, cond = _validate_cert(w_res.get(ck), f"{pname} wrong_table_same_branch {ck}")
                max_m8b_err = max(max_m8b_err, err)
                max_m8b_cond = max(max_m8b_cond, cond)

        npz_name = f"{pname}.npz"
        np.savez_compressed(out / npz_name, **saved)
        file_hashes[npz_name] = sha256_file(out / npz_name)
        panel_results[pname] = entry

    if device == "cuda":
        torch.cuda.synchronize()
    eval_s = perf_counter() - t_eval0

    agg_cert = {
        "max_abs_err": max_m8b_err,
        "max_cond": max_m8b_cond,
        "all_active": True,
        "ids_exact": True,
    }
    _validate_cert(agg_cert, f"{out} m8b_cert")

    report = {
        "plan": plan,
        "stream": stream,
        "train_s": train_s,
        "eval_s": eval_s,
        "train_peak_bytes": peak_bytes,
        "loop_bank_counts": ec2.nonassoc_loop_splits()["counts"],
        "m8b_cert": agg_cert,
        "accounting": ec2.accounting_summary(model, 16),
        "files": file_hashes,
        "panels": panel_results,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def recount_cell(out, plan):
    """Tamper-proof standalone recount: exact file set, NPZ hashes, raw decision recomputation."""
    saved_plan = json.loads((out / "plan.json").read_text())
    if saved_plan != plan:
        raise ValueError(f"plan mismatch in {out}")
    report = json.loads((out / "report.json").read_text())
    if report.get("plan") != plan or report.get("plan") != saved_plan:
        raise ValueError(f"report plan mismatch in {out}")

    smoke = plan["smoke"]
    expected_panels = eval_panels(plan["seed"], smoke)
    expected_panel_map = {pname: (group, batch) for pname, group, batch in expected_panels}

    # 1. Enforce exact file set and verify every file hash (including every .npz).
    expected_hashed = {"init.pt", "final.pt", "trace.jsonl"} | {
        f"{pname}.npz" for pname in expected_panel_map
    }
    actual_hashed = set(report["files"].keys())
    if actual_hashed != expected_hashed:
        raise ValueError(f"unexpected file hash set in {out}")
    actual_dir_files = {p.name for p in out.iterdir()}
    if actual_dir_files != (expected_hashed | {"plan.json", "report.json"}):
        raise ValueError(f"unexpected directory entries in {out}")
    for fname, expected_sha in report["files"].items():
        if sha256_file(out / fname) != expected_sha:
            raise ValueError(f"file hash mismatch {out / fname}")

    panels = report["panels"]
    if set(panels.keys()) != set(expected_panel_map.keys()):
        raise ValueError(f"panel key set mismatch in {out}")

    # 2. Validate every oracle control, ground-truth NPZ arrays, raw decisions, and M8b certs.
    recomputed_max_err = 0.0
    recomputed_max_cond = 0.0
    verified_counts = {}
    for pname, (group, batch) in expected_panel_map.items():
        p_rec = panels[pname]
        n_exp = len(batch.start)
        is_pair = batch.table_b is not None
        if p_rec["group"] != group:
            raise ValueError(f"group mismatch on {pname}")
        for ctrl_name in ("indexed", "obs_indexed"):
            ctrl = p_rec[ctrl_name]
            if ctrl["n"] != n_exp or ctrl["a_joint"] != n_exp:
                raise ValueError(f"{ctrl_name} A check failed on {pname}")
            if is_pair and (ctrl.get("b_joint") != n_exp or ctrl.get("pair_joint") != n_exp):
                raise ValueError(f"{ctrl_name} B/pair check failed on {pname}")

        exp_stores = {tag for tag, _, _ in STORES}
        if _is_wrong_table_panel(group, batch):
            exp_stores.add("wrong_table_same_branch")
        if set(p_rec["stores"].keys()) != exp_stores:
            raise ValueError(f"store key mismatch on {pname}")

        k_graph = int(batch.node_ids.shape[1])
        with np.load(out / f"{pname}.npz") as z:
            _check_gt_array(z["answer_a"], batch.answer_a, f"{pname} answer_a")
            _check_gt_array(z["lengths_a"], batch.lengths_a, f"{pname} lengths_a")
            _check_gt_array(z["route_a"], batch.route_a, f"{pname} route_a")
            if is_pair:
                _check_gt_array(z["answer_b"], batch.answer_b, f"{pname} answer_b")
                _check_gt_array(z["lengths_b"], batch.lengths_b, f"{pname} lengths_b")
                _check_gt_array(z["route_b"], batch.route_b, f"{pname} route_b")

            for store_key in sorted(exp_stores):
                s_rec = p_rec["stores"][store_key]
                dec_a = z[f"{store_key}_dec_a"]
                addr_a = z[f"{store_key}_addr_a"]
                met_a, joint_a = ec2.recompute_metrics_from_decisions(
                    dec_a, addr_a, batch.route_a, batch.lengths_a, batch.answer_a, k_graph
                )
                if s_rec["a"] != met_a:
                    raise ValueError(f"recomputed A metrics mismatch {pname} {store_key}")

                b_joint = pair_joint = None
                if is_pair:
                    dec_b = z[f"{store_key}_dec_b"]
                    addr_b = z[f"{store_key}_addr_b"]
                    met_b, joint_b = ec2.recompute_metrics_from_decisions(
                        dec_b, addr_b, batch.route_b, batch.lengths_b, batch.answer_b, k_graph
                    )
                    if s_rec["b"] != met_b:
                        raise ValueError(f"recomputed B metrics mismatch {pname} {store_key}")
                    pair_joint = int((joint_a & joint_b).sum())
                    if s_rec["pair_joint"] != pair_joint:
                        raise ValueError(f"recomputed pair_joint mismatch {pname} {store_key}")
                    b_joint = met_b["joint"]

                # Validate M8b cartridge certificates on m8b AND wrong_table_same_branch.
                if store_key in ("m8b", "wrong_table_same_branch"):
                    cert_keys = ("cert_a", "cert_b") if is_pair else ("cert_a",)
                    for ck in cert_keys:
                        err, cond = _validate_cert(s_rec.get(ck), f"{pname} {store_key} {ck}")
                        recomputed_max_err = max(recomputed_max_err, err)
                        recomputed_max_cond = max(recomputed_max_cond, cond)

                verified_counts[(pname, store_key)] = (n_exp, met_a["joint"], b_joint, pair_joint)

    agg_err, agg_cond = _validate_cert(report.get("m8b_cert"), f"{out} m8b_cert")
    if agg_err != recomputed_max_err or agg_cond != recomputed_max_cond:
        raise ValueError(f"aggregate m8b_cert mismatch in {out}")

    ks = (16,) if smoke else ec2.KS
    max_d = 2 if smoke else 8
    stores_out = {}
    for store_tag, _, _ in STORES:
        pooled_single = {}
        for grp in ("d4-bridge-heldout", "unseen-Q8", "unseen-Z4xZ2", "unseen-latin"):
            depths = {}
            for d in range(1, max_d + 1):
                elig = [k for k in ks if d <= (2 if smoke else min(8, k // 2))]
                nh = jh = 0
                for k in elig:
                    n1, j1, _, _ = verified_counts[(f"{grp}-k{k}-d{d}", store_tag)]
                    nh += n1
                    jh += j1
                depths[f"d{d}"] = {"joint": jh, "n": nh, "pass": jh * 100 >= 95 * nh}
            pooled_single[grp] = {"depths": depths, "pass": all(v["pass"] for v in depths.values())}

        d4_cfa = {}
        for d in range(1, max_d + 1):
            elig = [k for k in ks if d <= (2 if smoke else min(8, k // 2))]
            nc = pc = 0
            for k in elig:
                n1, _, _, pj1 = verified_counts[(f"d4-bridge-cf-answer-k{k}-d{d}", store_tag)]
                nc += n1
                pc += pj1
            d4_cfa[f"d{d}"] = {"pair_joint": pc, "n": nc, "pass": pc * 100 >= 95 * nc}

        d4_cfr = {}
        for d in (2,) if smoke else range(2, 9):
            n1, _, _, pj1 = verified_counts[(f"d4-bridge-cf-route-k16-d{d}", store_tag)]
            d4_cfr[f"d{d}"] = {"pair_joint": pj1, "n": n1, "pass": pj1 * 100 >= 95 * n1}

        nmf, _, _, pjmf = verified_counts[("d4-bridge-midfork-k16-d3", store_tag)]
        na2, _, _, pja2 = verified_counts[("cf-algebra-answer-k16-d2", store_tag)]
        cfa_alg = {"pair_joint": pja2, "n": na2, "pass": pja2 * 100 >= 95 * na2}

        cfr_alg = {}
        for d in (3,) if smoke else range(3, 9):
            n1, _, _, pj1 = verified_counts[(f"cf-algebra-route-k16-d{d}", store_tag)]
            cfr_alg[f"d{d}"] = {"pair_joint": pj1, "n": n1, "pass": pj1 * 100 >= 95 * n1}

        cf_br = {}
        for d in (2,) if smoke else range(2, 9):
            n1, _, _, pj1 = verified_counts[(f"cf-branch-only-k16-d{d}", store_tag)]
            cf_br[f"d{d}"] = {"pair_joint": pj1, "n": n1, "pass": pj1 * 100 >= 95 * n1}

        d4_cfa_ok = all(v["pass"] for v in d4_cfa.values())
        d4_cfr_ok = all(v["pass"] for v in d4_cfr.values())
        cfr_alg_ok = all(v["pass"] for v in cfr_alg.values())
        cf_br_ok = all(v["pass"] for v in cf_br.values())
        d4_bridge_pass = pooled_single["d4-bridge-heldout"]["pass"] and d4_cfa_ok and d4_cfr_ok
        stage2_unseen_pass = (
            pooled_single["unseen-Q8"]["pass"]
            and pooled_single["unseen-Z4xZ2"]["pass"]
            and pooled_single["unseen-latin"]["pass"]
            and cfa_alg["pass"]
            and cfr_alg_ok
        )
        stores_out[store_tag] = {
            "d4_bridge_heldout": pooled_single["d4-bridge-heldout"],
            "d4_bridge_cf_answer": {"depths": d4_cfa, "pass": d4_cfa_ok},
            "d4_bridge_cf_route": {"depths": d4_cfr, "pass": d4_cfr_ok},
            "d4_bridge_midfork": {"pair_joint": pjmf, "n": nmf},
            "unseen_Q8": pooled_single["unseen-Q8"],
            "unseen_Z4xZ2": pooled_single["unseen-Z4xZ2"],
            "unseen_latin": pooled_single["unseen-latin"],
            "cf_algebra_answer": cfa_alg,
            "cf_algebra_route": {"depths": cfr_alg, "pass": cfr_alg_ok},
            "cf_branch_only": {"depths": cf_br, "pass": cf_br_ok},
            "d4_bridge_pass": d4_bridge_pass,
            "stage2_unseen_pass": stage2_unseen_pass,
            "combined_pass": d4_bridge_pass and stage2_unseen_pass,
        }

    # Wrong-table control recount with locked two-side denominator (A+B)/(2n) < 50% on route.
    wt_q8_j = wt_q8_n = wt_cfr_aj = wt_cfr_bj = wt_cfr_n = 0
    for d in range(1, max_d + 1):
        n1, j1, _, _ = verified_counts[(f"unseen-Q8-k16-d{d}", "wrong_table_same_branch")]
        wt_q8_n += n1
        wt_q8_j += j1
    for d in (3,) if smoke else range(3, 9):
        n1, aj1, bj1, _ = verified_counts[(f"cf-algebra-route-k16-d{d}", "wrong_table_same_branch")]
        wt_cfr_n += n1
        wt_cfr_aj += aj1
        wt_cfr_bj += bj1

    return {
        "name": plan["name"],
        "seed": plan["seed"],
        "arm": plan["arm"],
        "report_sha256": sha256_file(out / "report.json"),
        "stream": report["stream"],
        "m8b_cert": report["m8b_cert"],
        "loop_bank_counts": report["loop_bank_counts"],
        "accounting": report["accounting"],
        "stores": stores_out,
        "wrong_table_ctrl": {
            "unseen_Q8_joint": wt_q8_j,
            "unseen_Q8_n": wt_q8_n,
            "cf_route_a_joint": wt_cfr_aj,
            "cf_route_b_joint": wt_cfr_bj,
            "cf_route_n_per_side": wt_cfr_n,
            "cf_route_two_side_joint": wt_cfr_aj + wt_cfr_bj,
            "cf_route_two_side_n": 2 * wt_cfr_n,
            "sanity_ok": wrong_table_sanity(wt_q8_j, wt_q8_n, wt_cfr_aj, wt_cfr_bj, wt_cfr_n),
        },
    }


def aggregate_decision(rows):
    out = {}
    for arm in ec2.ARMS:
        sub = [r for r in rows if r["arm"] == arm]
        m8b_both = [r["seed"] for r in sub if r["stores"]["m8b"]["combined_pass"]]
        m8b_sf = [r["seed"] for r in sub if r["stores"]["m8b_slot_factored"]["combined_pass"]]
        m8b_sd = [r["seed"] for r in sub if r["stores"]["m8b_slot_dense"]["combined_pass"]]
        sf_both = [r["seed"] for r in sub if r["stores"]["slot_factored"]["combined_pass"]]
        sd_both = [r["seed"] for r in sub if r["stores"]["slot_dense"]["combined_pass"]]
        d4_only = [r["seed"] for r in sub if r["stores"]["m8b"]["d4_bridge_pass"]]
        s2_only = [r["seed"] for r in sub if r["stores"]["m8b"]["stage2_unseen_pass"]]
        wt_ok = all(r["wrong_table_ctrl"]["sanity_ok"] for r in sub)
        cert_ok = True
        for r in sub:
            try:
                _validate_cert(r.get("m8b_cert"), f"{r['name']} m8b_cert")
            except ValueError:
                cert_ok = False
        out[arm] = {
            "m8b_combined_pass_seeds": m8b_both,
            "m8b_slot_factored_combined_pass_seeds": m8b_sf,
            "m8b_slot_dense_combined_pass_seeds": m8b_sd,
            "slot_factored_combined_pass_seeds": sf_both,
            "slot_dense_combined_pass_seeds": sd_both,
            "m8b_d4_bridge_pass_seeds": d4_only,
            "m8b_stage2_unseen_pass_seeds": s2_only,
            "wrong_table_sanity_ok": wt_ok,
            "m8b_cert_ok": cert_ok,
            "stage2_pass": len(m8b_both) >= 3 and wt_ok and cert_ok,
        }
    return out


def _time_train_steps(model, opt, arm, device, start_step, n_steps):
    """Measure n_steps of training including batch generation and SHA-256 sealing."""
    go = arm == "group-only-B"
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    for j in range(n_steps):
        s = start_step + j
        b = ec2.generate_training_batch(891500, s, size=ec2.BATCH, k=12, group_only=go)
        ec2.digest_batch(b)
        opt.zero_grad(set_to_none=True)
        loss = ec2.train_step(model, b, arm, s, ec2.LONG_STEPS, device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    return perf_counter() - t0


def project_cost(device, steps=20):
    """Weight both training phases (20% pre-warmup + 80% post-warmup) and all panel stores."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    proj = {}
    total_train_s = 0.0
    for arm in ec2.ARMS:
        model = build_model(arm, 891500, device)
        opt = ec2.optimizer(model)
        model.train()
        # Warmup 2 steps in each phase
        _time_train_steps(model, opt, arm, device, 0, 2)
        _time_train_steps(model, opt, arm, device, ec2.LONG_STEPS // 5, 2)
        dt_p1 = _time_train_steps(model, opt, arm, device, 10, steps)
        dt_p2 = _time_train_steps(model, opt, arm, device, ec2.LONG_STEPS // 5 + 10, steps)
        sec_per_fit = (0.20 * dt_p1 + 0.80 * dt_p2) / steps * ec2.LONG_STEPS
        sec_4 = 4 * sec_per_fit
        total_train_s += sec_4
        proj[arm] = {
            "measured_steps_per_phase": steps,
            "phase1_s": round(dt_p1, 3),
            "phase2_s": round(dt_p2, 3),
            "projected_s_per_12k_fit": round(sec_per_fit, 1),
            "projected_min_4_seeds": round(sec_4 / 60.0, 2),
        }

    # Exact counts derived directly from full eval_panels list (shared M_graph per panel).
    full_panels = eval_panels(891500, smoke=False)
    n_panels = len(full_panels)
    n_sides = sum(2 if b.table_b is not None else 1 for _, _, b in full_panels)
    n_op_m8b = 0
    for _, grp, b in full_panels:
        sides = 2 if b.table_b is not None else 1
        n_op_m8b += sides
        if _is_wrong_table_panel(grp, b):
            n_op_m8b += sides

    dev_batch = ec2.generate_unseen_algebra("Q8", [891500, 99], ec2.BATCH, 16, 8)
    m_eval = build_model("cayley-B", 891500, device).eval()
    g_m8b = _build_shared_graph(dev_batch, "m8b", device)
    g_slot = _build_shared_graph(dev_batch, "slot", device)
    eval_timings = {}
    sample_saved = {
        "answer_a": dev_batch.answer_a,
        "lengths_a": dev_batch.lengths_a,
        "route_a": dev_batch.route_a.astype(np.int8),
    }
    for store_tag, g_mode, op_mode in STORES:
        g_shared = g_m8b if g_mode == "m8b" else g_slot
        res, arrs = ec2.evaluate_panel(
            m_eval, dev_batch, g_mode, op_mode, device, prebuilt_graph=g_shared
        )
        for key, val in arrs.items():
            sample_saved[f"{store_tag}_{key}"] = val
        eval_timings[store_tag] = {
            "graph_prep_s": round(res["graph_prep_s"], 4),
            "graph_build_s": round(res["graph_build_s"], 4),
            "op_prep_s": round(res["op_prep_a_s"], 4),
            "op_build_s": round(res["op_build_a_s"], 4),
            "op_cert_s": round(res["op_cert_a_s"], 4),
            "forward_s": round(res["forward_a_s"], 4),
            "cert": res["cert_a"],
        }

    t_idx = perf_counter()
    ec2.indexed_check(dev_batch)
    idx_total_s = perf_counter() - t_idx

    t_obs = perf_counter()
    obs_res = ec2.evaluate_obs_indexed(dev_batch)
    obs_total_s = perf_counter() - t_obs
    eval_timings["obs_indexed_cpu_numpy"] = {
        "table_pack_s": round(obs_res["table_pack_a_s"], 5),
        "forward_s": round(obs_res["forward_a_s"], 5),
        "total_including_graph_key_prep_s": round(obs_total_s, 5),
        "excludes_graph_key_prep_in_table_pack": True,
    }

    with tempfile.TemporaryDirectory() as td:
        t_io = perf_counter()
        npz_p = Path(td) / "sample.npz"
        np.savez_compressed(npz_p, **sample_saved)
        sha256_file(npz_p)
        npz_io_s = perf_counter() - t_io

    m8 = eval_timings["m8b"]
    sf = eval_timings["slot_factored"]
    m8_op_unit_s = m8["op_prep_s"] + m8["op_build_s"] + m8["op_cert_s"] + m8["forward_s"]
    slot_tags = ("m8b_slot_factored", "m8b_slot_dense", "slot_factored", "slot_dense")
    slot_4_unit_s = sum(
        eval_timings[t]["op_prep_s"] + eval_timings[t]["op_build_s"] + eval_timings[t]["forward_s"]
        for t in slot_tags
    )
    m8_op_cell_s = n_op_m8b * m8_op_unit_s
    slot_op_cell_s = n_sides * slot_4_unit_s
    graph_cell_s = n_panels * (
        m8["graph_prep_s"] + m8["graph_build_s"] + sf["graph_prep_s"] + sf["graph_build_s"]
    )
    ctrl_io_cell_s = n_sides * (idx_total_s + obs_total_s) + n_panels * npz_io_s
    est_eval_s_per_cell = m8_op_cell_s + slot_op_cell_s + graph_cell_s + ctrl_io_cell_s
    est_total_eval_min = round(len(CELLS) * est_eval_s_per_cell / 60.0, 2)
    return {
        "device": device,
        "arms": proj,
        "exact_eval_counts_per_cell": {
            "panels": n_panels,
            "sides_per_store": n_sides,
            "m8b_graph_builds": n_panels,
            "slot_graph_builds": n_panels,
            "m8b_op_builds": n_op_m8b,
            "slot_store_side_evals": 4 * n_sides,
        },
        "eval_k16_d8_panel_s": eval_timings,
        "eval_per_cell_breakdown_s": {
            "m8b_op_s": round(m8_op_cell_s, 2),
            "four_slot_stores_s": round(slot_op_cell_s, 2),
            "shared_graphs_s": round(graph_cell_s, 2),
            "oracles_and_npz_io_s": round(ctrl_io_cell_s, 2),
            "total_per_cell_s": round(est_eval_s_per_cell, 2),
        },
        "projected_total_train_min": round(total_train_s / 60.0, 2),
        "projected_total_eval_min": est_total_eval_min,
        "projected_total_min": round(total_train_s / 60.0 + est_total_eval_min, 2),
        "fits": len(CELLS),
        "total_updates": len(CELLS) * ec2.LONG_STEPS,
    }


def emit(obj):
    print(json.dumps(obj, sort_keys=True, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_proj = sub.add_parser("project", help="Measure two-phase throughput and M8b build cost.")
    p_proj.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p_proj.add_argument("--steps", type=int, default=20)

    for name in ("full", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("root", type=Path)
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")
        sp.add_argument("--index", type=int, choices=range(len(CELLS)))
        if name == "full":
            sp.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.cmd == "project":
        emit(project_cost(args.device, args.steps))
        return

    if args.smoke and args.device != "cpu":
        parser.error("smoke runs on CPU only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    plans = [cell_plan(seed, arm, args.device, args.smoke) for seed, arm in CELLS]
    if args.cmd == "full":
        args.root.mkdir(parents=True, exist_ok=True)
        expected = {p["name"]: p for p in plans}
        for path in args.root.iterdir():
            if path.is_symlink() or (path.is_dir() and path.name not in expected):
                parser.error(f"unexpected entry in root: {path}")
            if path.is_dir():
                saved = path / "plan.json"
                if not saved.is_file() or json.loads(saved.read_text()) != expected[path.name]:
                    parser.error(f"incompatible cell plan in {path}")
                rep = path / "report.json"
                if rep.is_file() and json.loads(rep.read_text()).get("plan") != expected[path.name]:
                    parser.error(f"incompatible report plan in {path}")

    rows = []
    for i, plan in enumerate(plans):
        if args.index is not None and i != args.index:
            continue
        out = args.root / plan["name"]
        if args.cmd == "full" and not (args.resume and (out / "report.json").is_file()):
            if args.resume:
                check_resume_cell(out)
            run_cell(args.root, plan)
        row = recount_cell(out, plan)
        rows.append(row)
        emit({"index": i, **row})

    if args.index is None:
        emit({"smoke": args.smoke, "decision": None if args.smoke else aggregate_decision(rows)})


if __name__ == "__main__":
    main()
