"""Evaluation-only CLI runner and tamper-proof verifier for E-C Phase 1 Stage 3 (I-031)."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import ec1, ec3

CELLS = tuple((seed, arm) for seed in ec3.SEEDS for arm in ec3.ARMS)
STORES = (
    ("m8b", "m8b", "m8b"),
    ("m8b_slot_op", "m8b", "slot"),
    ("slot", "slot", "slot"),
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_cert(cert, label, expected_k_op=None):
    """Require finite 0<=err<1e-4, finite cond>0, all_active=True, ids_exact=True."""
    if not isinstance(cert, dict):
        raise TypeError(f"missing cert dict on {label}")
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
    if expected_k_op is not None and cert.get("k_op") != expected_k_op:
        raise ValueError(f"invalid cert k_op on {label}: {cert.get('k_op')!r}")
    return float(err), float(cond)


def _check_gt_array(arr, expected, label):
    if not np.issubdtype(arr.dtype, np.integer) or arr.shape != expected.shape:
        raise ValueError(f"invalid ground-truth dtype/shape on {label}")
    if not np.array_equal(arr.astype(np.int64), expected):
        raise ValueError(f"ground-truth tampered on {label}")


def i028_cell_name(seed, arm):
    return f"ec1-D4-{seed}-{arm}"


def resolve_i028_checkpoint(ckpt_root, seed, arm, *, verify_manifest=True):
    """Pin and verify a frozen I-028 checkpoint strictly; fail closed with zero fit fallback."""
    cname = i028_cell_name(seed, arm)
    cdir = Path(ckpt_root) / cname
    rep_path = cdir / "report.json"
    ckpt_path = cdir / "final.pt"
    if not rep_path.is_file() or not ckpt_path.is_file():
        raise FileNotFoundError(f"missing frozen I-028 checkpoint files in {cdir}")
    rep_sha = sha256_file(rep_path)
    if verify_manifest:
        expected_rep_sha = ec3.I028_REPORT_SHA256[cname]
        if rep_sha != expected_rep_sha:
            raise ValueError(
                f"I-028 report.json SHA-256 mismatch for {cname}: "
                f"got {rep_sha}, expected {expected_rep_sha}"
            )
    rep = json.loads(rep_path.read_text())
    expected_ckpt_sha = rep.get("files", {}).get("final.pt")
    actual_ckpt_sha = sha256_file(ckpt_path)
    if not expected_ckpt_sha or actual_ckpt_sha != expected_ckpt_sha:
        raise ValueError(f"I-028 final.pt SHA-256 mismatch in {cdir}")
    return ckpt_path, rep_sha, actual_ckpt_sha


def load_frozen_i028_model(ckpt_path, arm, device):
    model = ec1.WeightsBakedSO4() if arm == "weights-baked" else ec1.ProgrammableSO4()
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def eval_panels(seed, smoke):
    """Generate all Stage 3 generator, familiar-key, and zero-halt-bit HALT panels."""
    size = 8 if smoke else ec3.BATCH
    ks = (16,) if smoke else ec3.KS
    max_bf_d = 3 if smoke else 8
    max_br_d = 2 if smoke else 8
    out = []

    # 1. Exhaustive branch-free d1-8 panels for primary K_op=2 specs
    for spec_name, salt in (("Q8-gen2", 9801), ("Z4xZ2-gen2", 9802), ("D4-gen2", 9803)):
        for d in range(1, max_bf_d + 1):
            b = ec3.generate_gen_branchfree(
                spec_name, [seed, salt, d], d, k=16, exhaustive=True
            )
            out.append((f"{spec_name}-bf-k16-d{d}", f"{spec_name}-bf", spec_name, b))

    # Secondary 4-generator diagnostic Q8 {i, -i, j, -j} (odd depths have 0 unstored answers)
    for d in range(1, max_bf_d + 1):
        b = ec3.generate_gen_branchfree(
            "Q8-gen4", [seed, 9804, d], d, k=16, exhaustive=False, size=size
        )
        out.append((f"Q8-gen4-bf-k16-d{d}", "Q8-gen4-bf", "Q8-gen4", b))

    # 2. Routed branched panels (state % 2 index-parity, left != right)
    for spec_name, salt in (("Q8-gen2", 9805), ("Z4xZ2-gen2", 9806), ("D4-gen2", 9807)):
        for k in ks:
            md = max_br_d if smoke else min(8, k // 2)
            for d in range(1, md + 1):
                b = ec3.generate_gen_branched(spec_name, [seed, salt, k, d], size, k, d)
                out.append((f"{spec_name}-br-k{k}-d{d}", f"{spec_name}-br", spec_name, b))
    for d in range(1, max_br_d + 1):
        b = ec3.generate_gen_branched("Q8-gen4", [seed, 9808, 16, d], size, 16, d)
        out.append((f"Q8-gen4-br-k16-d{d}", "Q8-gen4-br", "Q8-gen4", b))

    # 3. Familiar-key isolation panel (canonical keys E_2, E_1) for weights-baked control
    for d in range(1, max_bf_d + 1):
        b = ec3.generate_gen_branchfree(
            "D4-gen2", [seed, 9809, d], d, k=16, exhaustive=True, familiar_keys=(2, 1)
        )
        out.append((f"fam-D4-preswap-k16-d{d}", "fam-D4-preswap", "D4-gen2", b))

    # 4. Data-dependent HALT matched triples (orders 1, 2, 4; all halt bits zero)
    n_triples = 4 if smoke else 48
    for grp, salt in (("Q8", 9810), ("Z4xZ2", 9811), ("D4", 9812)):
        b = ec3.generate_dd_halt_triples(grp, [seed, salt], n_triples=n_triples, k=16)
        out.append((f"dd-halt-{grp}-k16", f"dd-halt-{grp}", None, b))
    return out


def _cartridge_controls(group, spec_name, seed, pname, batch):
    """Return list of (ctrl_tag, alt_mats, target_batch_or_None, changed_mask) on same graph."""
    bsz = len(batch.start)
    k_op = batch.op_ids.shape[1]
    ctrls = []
    if group in (
        "Q8-gen2-bf",
        "Z4xZ2-gen2-bf",
        "D4-gen2-bf",
        "Q8-gen2-br",
        "Z4xZ2-gen2-br",
        "D4-gen2-br",
    ) and batch.node_ids.shape[1] == 16:
        wg_mats = ec3.wrong_generator_mats(spec_name, bsz)
        wg_mask = ec3.oracle_changed_mask(batch, wg_mats)
        ctrls.append(("wrong_generator", wg_mats, None, wg_mask))
        rp_mats = ec3.random_perm_mats([seed, 9851, pname], bsz, k_op)
        rp_mask = ec3.oracle_changed_mask(batch, rp_mats)
        ctrls.append(("random_perm", rp_mats, None, rp_mask))
    elif group == "fam-D4-preswap":
        for tag, alt_spec, use_wrong in (
            ("fam_D4_wrong", "D4-gen2", True),
            ("fam_Q8_swap", "Q8-gen2", False),
            ("fam_Z4xZ2_swap", "Z4xZ2-gen2", False),
        ):
            sp = ec3.GEN_SPECS[alt_spec]
            g_ids = sp["wrong_gens"] if use_wrong else sp["gens"]
            mats = ec3.left_regular_matrices(sp["group"])[list(g_ids)]
            alt_mats = np.broadcast_to(mats, (bsz, len(g_ids), 64)).copy()
            alt_batch, cmask = ec3.make_counterfactual_batch(
                batch, alt_mats, sp["group"], g_ids
            )
            ctrls.append((tag, alt_mats, alt_batch, cmask))
    return ctrls


def cell_plan(seed, arm, device, smoke, i028_rep_sha, ckpt_final_sha):
    return {
        "name": f"ec3-S3-{seed}-{arm}",
        "source_cell": i028_cell_name(seed, arm),
        "seed": seed,
        "arm": arm,
        "device": device,
        "smoke": smoke,
        "verify_manifest": not smoke,
        "i028_report_sha256": i028_rep_sha,
        "ckpt_final_sha256": ckpt_final_sha,
        "ec1_sha256": sha256_file(Path(ec1.__file__)),
        "ec3_sha256": sha256_file(Path(ec3.__file__)),
        "run_sha256": sha256_file(Path(__file__)),
    }


def check_resume_cell(out):
    if out.exists() and not (out / "report.json").is_file():
        raise FileExistsError(
            f"incomplete cell directory (missing report.json): {out}; "
            "move it outside ROOT before re-running with --resume"
        )


def _build_shared_graph(batch, graph_mode, device):
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = perf_counter()
    g_keys, g_pay, start_q = ec3.build_graph_tensors(batch, device)
    if device == "cuda":
        torch.cuda.synchronize()
    prep_s = perf_counter() - t0
    t0 = perf_counter()
    g_bank = ec3.store_graph_bank(g_keys, g_pay, graph_mode)
    if device == "cuda":
        torch.cuda.synchronize()
    build_s = perf_counter() - t0
    return g_bank, start_q, prep_s, build_s


def run_cell(root, plan, ckpt_path):
    out = root / plan["name"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "plan.json").write_text(
        json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )

    device = plan["device"]
    model = load_frozen_i028_model(ckpt_path, plan["arm"], device)
    t_eval0 = perf_counter()
    panel_results = {}
    file_hashes = {}
    max_m8b_err = 0.0
    max_m8b_cond = 0.0

    for pname, group, spec_name, batch in eval_panels(plan["seed"], plan["smoke"]):
        obs_exact = ec3.evaluate_exact_matrix_obs(batch)
        if obs_exact["joint"] != obs_exact["n"]:
            raise ValueError(f"exact-matrix ceiling failed on {pname}")
        if batch.dd_halt:
            exp_triples = len(np.unique(batch.triple_ids))
            if (
                obs_exact.get("triples_n") != exp_triples
                or obs_exact.get("triple_joint") != exp_triples
            ):
                raise ValueError(f"exact-matrix triple ceiling failed on {pname}")

        entry = {"group": group, "exact_matrix": obs_exact, "stores": {}}
        saved = {
            "answer": batch.answer,
            "lengths": batch.lengths,
            "route": batch.route.astype(np.int8),
            "words": batch.words.astype(np.int8),
        }
        if batch.dd_halt:
            saved["orders"] = batch.orders.astype(np.int8)
            saved["triple_ids"] = batch.triple_ids.astype(np.int16)

        # Share M_graph across m8b and m8b_slot_op to isolate M_op cleanly.
        g_cache = {
            "m8b": _build_shared_graph(batch, "m8b", device),
            "slot": _build_shared_graph(batch, "slot", device),
        }
        k_op = int(batch.op_ids.shape[1])

        for store_tag, g_mode, op_mode in STORES:
            res, arrs = ec3.evaluate_panel(
                model, batch, g_mode, op_mode, device, prebuilt_graph=g_cache[g_mode]
            )
            entry["stores"][store_tag] = res
            for key, val in arrs.items():
                saved[f"{store_tag}_{key}"] = val
            if op_mode == "m8b":
                err, cond = _validate_cert(res.get("cert"), f"{pname} {store_tag}", k_op)
                max_m8b_err = max(max_m8b_err, err)
                max_m8b_cond = max(max_m8b_cond, cond)

        for ctrl_tag, alt_mats, alt_batch, cmask in _cartridge_controls(
            group, spec_name, plan["seed"], pname, batch
        ):
            if alt_batch is not None:
                alt_obs = ec3.evaluate_exact_matrix_obs(alt_batch)
                if alt_obs["joint"] != alt_obs["n"]:
                    raise ValueError(f"exact-matrix alt ceiling failed on {pname} {ctrl_tag}")
                saved[f"{ctrl_tag}_target_answer"] = alt_batch.answer
            c_res, c_arrs = ec3.evaluate_panel(
                model,
                batch,
                "m8b",
                "m8b",
                device,
                prebuilt_graph=g_cache["m8b"],
                override_op_mats=alt_mats,
                target_batch=alt_batch,
                changed_mask=cmask,
            )
            if alt_batch is not None:
                c_res["exact_matrix_alt"] = alt_obs
            entry["stores"][ctrl_tag] = c_res
            for key, val in c_arrs.items():
                saved[f"{ctrl_tag}_{key}"] = val
            err, cond = _validate_cert(c_res.get("cert"), f"{pname} {ctrl_tag}", k_op)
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
        "eval_s": eval_s,
        "m8b_cert": agg_cert,
        "accounting": ec3.accounting_summary(model),
        "files": file_hashes,
        "panels": panel_results,
    }
    (out / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )


def _ge95(hits, total):
    return total > 0 and hits * 100 >= 95 * total


def recount_cell(out, plan):
    """Tamper-proof standalone recount: exact plan/files/hashes, raw NPZ recomputation, certs."""
    saved_plan = json.loads((out / "plan.json").read_text())
    if saved_plan != plan:
        raise ValueError(f"plan mismatch in {out}")
    report = json.loads((out / "report.json").read_text())
    if report.get("plan") != plan or report.get("plan") != saved_plan:
        raise ValueError(f"report plan mismatch in {out}")

    smoke = plan["smoke"]
    expected_panels = eval_panels(plan["seed"], smoke)
    expected_map = {pn: (grp, sp, b) for pn, grp, sp, b in expected_panels}

    expected_hashed = {f"{pn}.npz" for pn in expected_map}
    if set(report["files"].keys()) != expected_hashed:
        raise ValueError(f"unexpected file hash set in {out}")
    actual_dir = {p.name for p in out.iterdir()}
    if actual_dir != (expected_hashed | {"plan.json", "report.json"}):
        raise ValueError(f"unexpected directory entries in {out}")
    for fname, expected_sha in report["files"].items():
        if sha256_file(out / fname) != expected_sha:
            raise ValueError(f"file hash mismatch {out / fname}")

    panels = report["panels"]
    if set(panels.keys()) != set(expected_map.keys()):
        raise ValueError(f"panel key set mismatch in {out}")

    recomputed_max_err = 0.0
    recomputed_max_cond = 0.0
    verified = {}

    for pname, (group, spec_name, batch) in expected_map.items():
        p_rec = panels[pname]
        n_exp = len(batch.start)
        if p_rec["group"] != group:
            raise ValueError(f"group mismatch on {pname}")
        ex = p_rec["exact_matrix"]
        if ex["n"] != n_exp or ex["joint"] != n_exp:
            raise ValueError(f"exact-matrix check failed on {pname}")
        if batch.dd_halt:
            exp_triples = len(np.unique(batch.triple_ids))
            if ex.get("triples_n") != exp_triples or ex.get("triple_joint") != exp_triples:
                raise ValueError(f"exact-matrix triple check failed on {pname}")

        ctrls = _cartridge_controls(group, spec_name, plan["seed"], pname, batch)
        ctrl_info = {tag: (alt_b, cmask) for tag, _, alt_b, cmask in ctrls}
        exp_stores = {tag for tag, _, _ in STORES} | set(ctrl_info.keys())
        if set(p_rec["stores"].keys()) != exp_stores:
            raise ValueError(f"store key mismatch on {pname}")

        k_op = int(batch.op_ids.shape[1])
        with np.load(out / f"{pname}.npz") as z:
            _check_gt_array(z["answer"], batch.answer, f"{pname} answer")
            _check_gt_array(z["lengths"], batch.lengths, f"{pname} lengths")
            _check_gt_array(z["route"], batch.route, f"{pname} route")
            _check_gt_array(z["words"], batch.words.astype(np.int64), f"{pname} words")
            if batch.dd_halt:
                _check_gt_array(z["orders"], batch.orders, f"{pname} orders")
                _check_gt_array(z["triple_ids"], batch.triple_ids, f"{pname} triple_ids")

            for store_key in sorted(exp_stores):
                s_rec = p_rec["stores"][store_key]
                dec = z[f"{store_key}_dec"]
                addr = z[f"{store_key}_addr"]
                ret_dec = z[f"{store_key}_ret_dec"] if batch.dd_halt else None
                step_preds = z[f"{store_key}_step_preds"] if batch.dd_halt else None
                alt_b, cmask = ctrl_info.get(store_key, (None, None))
                score_b = batch if alt_b is None else alt_b
                if alt_b is not None:
                    _check_gt_array(
                        z[f"{store_key}_target_answer"],
                        alt_b.answer,
                        f"{pname} {store_key} target_answer",
                    )
                    alt_ex = s_rec.get("exact_matrix_alt")
                    if (
                        not isinstance(alt_ex, dict)
                        or alt_ex.get("n") != n_exp
                        or alt_ex.get("joint") != n_exp
                    ):
                        raise ValueError(f"exact-matrix alt check failed on {pname} {store_key}")
                met = ec3.recompute_panel_metrics(
                    dec,
                    addr,
                    score_b,
                    changed_mask=cmask,
                    ret_dec=ret_dec,
                    step_preds=step_preds,
                )
                if s_rec["metrics"] != met:
                    raise ValueError(f"recomputed metrics mismatch {pname} {store_key}")

                if store_key == "m8b" or store_key in ctrl_info:
                    err, cond = _validate_cert(
                        s_rec.get("cert"), f"{pname} {store_key}", k_op
                    )
                    recomputed_max_err = max(recomputed_max_err, err)
                    recomputed_max_cond = max(recomputed_max_cond, cond)

                verified[(pname, store_key)] = met

    agg_err, agg_cond = _validate_cert(report.get("m8b_cert"), f"{out} m8b_cert")
    if agg_err != recomputed_max_err or agg_cond != recomputed_max_cond:
        raise ValueError(f"aggregate m8b_cert mismatch in {out}")

    max_bf_d = 3 if smoke else 8
    max_br_d = 2 if smoke else 8
    ks = (16,) if smoke else ec3.KS

    stores_summary = {}
    for store_tag, _, _ in STORES:
        bf_out = {}
        for spec_name in ("Q8-gen2", "Z4xZ2-gen2", "D4-gen2", "Q8-gen4"):
            depths = {}
            tot_j = tot_n = u_j = u_n = 0
            fam_j = fam_n = chg_j = chg_n = 0
            unst_elems = set()
            ij_ji_ok = None
            for d in range(1, max_bf_d + 1):
                m = verified[(f"{spec_name}-bf-k16-d{d}", store_tag)]
                tot_j += m["joint"]
                tot_n += m["n"]
                if m["unstored_n"] > 0:
                    u_j += m["unstored_joint"]
                    u_n += m["unstored_n"]
                    unst_elems.update(m["unstored_elements_reached"])
                if "familiar_only_n" in m:
                    fam_n += m["familiar_only_n"]
                    fam_j += m["familiar_only_joint"] or 0
                    chg_n += m["changed_action_n"]
                    chg_j += m["changed_action_joint"] or 0
                if "q8_ij_and_ji_joint" in m:
                    ij_ji_ok = bool(m["q8_ij_and_ji_joint"])
                depths[f"d{d}"] = {
                    "joint": m["joint"],
                    "n": m["n"],
                    "pass": _ge95(m["joint"], m["n"]),
                    "unstored_joint": m["unstored_joint"],
                    "unstored_n": m["unstored_n"],
                    "distinct_words_n": m["distinct_words_n"],
                    "distinct_words_all_joint": m["distinct_words_all_joint"],
                }
            all_d_pass = all(v["pass"] for v in depths.values())
            unst_pass = _ge95(u_j, u_n)
            rec = {
                "depths": depths,
                "total_joint": tot_j,
                "total_n": tot_n,
                "unstored_joint": u_j,
                "unstored_n": u_n,
                "distinct_unstored_reached": len(unst_elems),
                "pass": all_d_pass and unst_pass,
            }
            if spec_name == "Q8-gen2":
                rec["ij_and_ji_ok"] = ij_ji_ok
                rec["pass"] = rec["pass"] and bool(ij_ji_ok)
            if spec_name == "Z4xZ2-gen2":
                rec["familiar_only_joint"] = fam_j
                rec["familiar_only_n"] = fam_n
                rec["changed_action_joint"] = chg_j
                rec["changed_action_n"] = chg_n
                rec["pass"] = rec["pass"] and _ge95(chg_j, chg_n)
            bf_out[spec_name] = rec

        br_out = {}
        for spec_name in ("Q8-gen2", "Z4xZ2-gen2", "D4-gen2", "Q8-gen4"):
            depths = {}
            tot_j = tot_n = u_j = u_n = 0
            unst_elems = set()
            spec_ks = (16,) if spec_name == "Q8-gen4" else ks
            for d in range(1, max_br_d + 1):
                elig = [k for k in spec_ks if d <= (max_br_d if smoke else min(8, k // 2))]
                dj = dn = duj = dun = dw_n = dw_j = 0
                for k in elig:
                    m = verified[(f"{spec_name}-br-k{k}-d{d}", store_tag)]
                    dj += m["joint"]
                    dn += m["n"]
                    dw_n += m["distinct_words_n"]
                    dw_j += m["distinct_words_all_joint"]
                    if m["unstored_n"] > 0:
                        duj += m["unstored_joint"]
                        dun += m["unstored_n"]
                        unst_elems.update(m["unstored_elements_reached"])
                tot_j += dj
                tot_n += dn
                u_j += duj
                u_n += dun
                depths[f"d{d}"] = {
                    "joint": dj,
                    "n": dn,
                    "pass": _ge95(dj, dn),
                    "unstored_joint": duj if dun > 0 else None,
                    "unstored_n": dun,
                    "distinct_words_sum": dw_n,
                    "distinct_words_all_joint_sum": dw_j,
                }
            br_out[spec_name] = {
                "depths": depths,
                "total_joint": tot_j,
                "total_n": tot_n,
                "unstored_joint": u_j,
                "unstored_n": u_n,
                "distinct_unstored_reached": len(unst_elems),
                "pass": all(v["pass"] for v in depths.values()) and _ge95(u_j, u_n),
            }

        fam_j = sum(
            verified[(f"fam-D4-preswap-k16-d{d}", store_tag)]["joint"]
            for d in range(1, max_bf_d + 1)
        )
        fam_n = sum(
            verified[(f"fam-D4-preswap-k16-d{d}", store_tag)]["n"]
            for d in range(1, max_bf_d + 1)
        )

        halt_out = {}
        for grp in ("Q8", "Z4xZ2", "D4"):
            m = verified[(f"dd-halt-{grp}-k16", store_tag)]
            ord_pass = all(
                _ge95(m["by_order"][o]["joint"], m["by_order"][o]["n"]) for o in ("1", "2", "4")
            )
            halt_out[grp] = {
                "n": m["n"],
                "joint": m["joint"],
                "cap_miss": m["cap_miss"],
                "triples_n": m["triples_n"],
                "triple_joint": m["triple_joint"],
                "by_order": m["by_order"],
                "native_halt_pass": ord_pass and _ge95(m["triple_joint"], m["triples_n"]),
                "decoder_return": {
                    "joint": m["decoder_return"]["joint"],
                    "triples_n": m["decoder_return"]["triples_n"],
                    "triple_joint": m["decoder_return"]["triple_joint"],
                    "by_order": m["decoder_return"]["by_order"],
                },
            }

        g1_bf = bf_out["Q8-gen2"]["pass"] and bf_out["Z4xZ2-gen2"]["pass"]
        g1_br = br_out["Q8-gen2"]["pass"] and br_out["Z4xZ2-gen2"]["pass"]
        g2_bridge = bf_out["D4-gen2"]["pass"] and br_out["D4-gen2"]["pass"]
        g3_halt_q8 = halt_out["Q8"]["native_halt_pass"]
        stores_summary[store_tag] = {
            "branch_free": bf_out,
            "branched": br_out,
            "fam_D4_preswap": {"joint": fam_j, "n": fam_n, "pass": _ge95(fam_j, fam_n)},
            "dd_halt": halt_out,
            "gates": {
                "G1_unseen_bf": g1_bf,
                "G1_unseen_br": g1_br,
                "G2_D4_bridge": g2_bridge,
                "G3_dd_halt_Q8": g3_halt_q8,
            },
        }

    # Summarize wrong-generator, random-perm, and familiar-key swap controls on changed_output
    ctrl_summary = {}
    for spec_name in ("Q8-gen2", "Z4xZ2-gen2", "D4-gen2"):
        for mode_tag, md in (("bf", max_bf_d), ("br", max_br_d)):
            for ctag in ("wrong_generator", "random_perm"):
                cj = cn = coll = tj = tn = 0
                for d in range(1, md + 1):
                    m = verified[(f"{spec_name}-{mode_tag}-k16-d{d}", ctag)]
                    tj += m["joint"]
                    tn += m["n"]
                    coll += m["oracle_collisions"]
                    if m["changed_n"] > 0:
                        cj += m["changed_joint"]
                        cn += m["changed_n"]
                ctrl_summary[f"{spec_name}-{mode_tag}-{ctag}"] = {
                    "total_joint": tj,
                    "total_n": tn,
                    "oracle_collisions": coll,
                    "changed_joint": cj,
                    "changed_n": cn,
                    "changed_lt_50pct": cn > 0 and cj * 2 < cn,
                }
    for ftag in ("fam_D4_wrong", "fam_Q8_swap", "fam_Z4xZ2_swap"):
        cj = cn = coll = tj = tn = 0
        for d in range(1, max_bf_d + 1):
            m = verified[(f"fam-D4-preswap-k16-d{d}", ftag)]
            tj += m["joint"]
            tn += m["n"]
            coll += m["oracle_collisions"]
            if m["changed_n"] > 0:
                cj += m["changed_joint"]
                cn += m["changed_n"]
        ctrl_summary[ftag] = {
            "total_joint": tj,
            "total_n": tn,
            "oracle_collisions": coll,
            "changed_joint": cj,
            "changed_n": cn,
            "changed_lt_25pct": cn > 0 and cj * 4 < cn,
        }

    return {
        "name": plan["name"],
        "source_cell": plan["source_cell"],
        "seed": plan["seed"],
        "arm": plan["arm"],
        "i028_report_sha256": plan["i028_report_sha256"],
        "ckpt_final_sha256": plan["ckpt_final_sha256"],
        "report_sha256": sha256_file(out / "report.json"),
        "m8b_cert": report["m8b_cert"],
        "accounting": report["accounting"],
        "stores": stores_summary,
        "controls": ctrl_summary,
    }


ELIGIBLE_SEEDS = {
    "prog-B": (891301, 891302, 891303, 891304),
    "prog-A": (891301, 891302, 891303),
    "weights-baked": (891301, 891302, 891303, 891304),
}


def aggregate_decision(rows):
    """Aggregate locked eligibility, intersections, and global run_valid (preserving raw scores)."""
    all_certs_ok = len(rows) > 0
    for r in rows:
        try:
            _validate_cert(r.get("m8b_cert"), f"{r['name']} m8b_cert")
        except (TypeError, ValueError):
            all_certs_ok = False

    # Global control sanity across the 7 eligible I-028 passing cells and all 4 weights-baked cells
    d4_ctrl_keys = (
        "D4-gen2-bf-wrong_generator",
        "D4-gen2-bf-random_perm",
        "D4-gen2-br-wrong_generator",
        "D4-gen2-br-random_perm",
    )
    elig_prog = [
        r
        for r in rows
        if r["arm"] in ("prog-B", "prog-A") and r["seed"] in ELIGIBLE_SEEDS[r["arm"]]
    ]
    d4_controls_sanity_ok = len(elig_prog) == 7 and all(
        r["controls"][k]["changed_lt_50pct"] for r in elig_prog for k in d4_ctrl_keys
    )

    baked_rows = [r for r in rows if r["arm"] == "weights-baked"]
    preswap_ok = len(baked_rows) == 4 and all(
        r["stores"]["m8b"]["fam_D4_preswap"]["pass"] for r in baked_rows
    )
    fam_swaps_fail = len(baked_rows) == 4 and all(
        r["controls"][k]["changed_lt_25pct"]
        for r in baked_rows
        for k in ("fam_D4_wrong", "fam_Q8_swap", "fam_Z4xZ2_swap")
    )
    novel_fail = len(baked_rows) == 4 and all(
        r["stores"]["m8b"]["branch_free"][sp]["total_joint"] * 4
        < r["stores"]["m8b"]["branch_free"][sp]["total_n"]
        for r in baked_rows
        for sp in ("D4-gen2", "Q8-gen2", "Z4xZ2-gen2")
    )
    weights_baked_sanity_ok = preswap_ok and fam_swaps_fail and novel_fail
    run_valid = all_certs_ok and d4_controls_sanity_ok and weights_baked_sanity_ok

    out = {
        "run_valid": run_valid,
        "validity": {
            "all_certs_ok": all_certs_ok,
            "d4_controls_sanity_ok": d4_controls_sanity_ok,
            "weights_baked_sanity_ok": weights_baked_sanity_ok,
            "preswap_ok": preswap_ok,
            "fam_swaps_fail": fam_swaps_fail,
            "novel_fail": novel_fail,
        },
        "arms": {},
        "known_bad_reference": None,
    }

    for arm in ("prog-B", "prog-A"):
        elig_set = set(ELIGIBLE_SEEDS[arm])
        sub = [r for r in rows if r["arm"] == arm and r["seed"] in elig_set]
        rec = {"eligible_seeds": [r["seed"] for r in sub]}
        for store_tag, _, _ in STORES:
            g_seeds = {
                g: [r["seed"] for r in sub if r["stores"][store_tag]["gates"][g]]
                for g in ("G1_unseen_bf", "G1_unseen_br", "G2_D4_bridge", "G3_dd_halt_Q8")
            }
            s_bf = set(g_seeds["G1_unseen_bf"])
            s_br = set(g_seeds["G1_unseen_br"])
            s_g2 = set(g_seeds["G2_D4_bridge"])
            s_g3 = set(g_seeds["G3_dd_halt_Q8"])
            g_seeds["G1_both_bf_and_br"] = sorted(s_bf & s_br)
            g_seeds["G1_combined_and_G2"] = sorted(s_bf & s_br & s_g2)
            g_seeds["all_gates_intersection"] = sorted(s_bf & s_br & s_g2 & s_g3)
            rec[store_tag] = g_seeds
        m8 = rec["m8b"]
        rec["G1_unseen_bf_pass"] = run_valid and len(m8["G1_unseen_bf"]) >= 3
        rec["G1_unseen_br_pass"] = run_valid and len(m8["G1_unseen_br"]) >= 3
        rec["G1_unseen_combined_pass"] = run_valid and len(m8["G1_both_bf_and_br"]) >= 3
        rec["G2_D4_bridge_pass"] = run_valid and len(m8["G2_D4_bridge"]) >= 3
        rec["G3_dd_halt_Q8_pass"] = run_valid and len(m8["G3_dd_halt_Q8"]) >= 3
        out["arms"][arm] = rec

    out["arms"]["weights-baked"] = {
        "seeds": [r["seed"] for r in baked_rows],
        "preswap_ok": preswap_ok,
        "fam_swaps_fail": fam_swaps_fail,
        "novel_fail": novel_fail,
        "weights_baked_sanity_ok": weights_baked_sanity_ok,
    }

    bad_ref = [r for r in rows if r["arm"] == "prog-A" and r["seed"] == 891304]
    if bad_ref:
        br = bad_ref[0]
        out["known_bad_reference"] = {
            "name": br["name"],
            "seed": br["seed"],
            "arm": br["arm"],
            "gates_by_store": {st: br["stores"][st]["gates"] for st, _, _ in STORES},
            "controls": br["controls"],
        }
    return out


def project_cost(device):
    """Measure exact evaluation-only wall time across representative panels and sum full counts."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    full_panels = eval_panels(891301, smoke=False)
    total_examples = sum(len(b.start) for _, _, _, b in full_panels)
    total_ctrl_evals = 0
    total_ctrl_examples = 0
    for pn, grp, sp, b in full_panels:
        n_c = len(_cartridge_controls(grp, sp, 891301, pn, b))
        total_ctrl_evals += n_c
        total_ctrl_examples += n_c * len(b.start)

    model = ec1.ProgrammableSO4().to(device).eval()
    # Representative K=16, B=96, d=8, K_op=2 panel (warmup once before timing)
    dev_batch = ec3.generate_gen_branched("Q8-gen2", [891301, 999], ec3.BATCH, 16, 8)
    _ = ec3.evaluate_panel(model, dev_batch, "m8b", "m8b", device)
    g_m8b = _build_shared_graph(dev_batch, "m8b", device)
    g_slot = _build_shared_graph(dev_batch, "slot", device)
    timings = {}
    sample_saved = {
        "answer": dev_batch.answer,
        "lengths": dev_batch.lengths,
        "route": dev_batch.route.astype(np.int8),
        "words": dev_batch.words.astype(np.int8),
    }
    for store_tag, g_mode, op_mode in STORES:
        g_shared = g_m8b if g_mode == "m8b" else g_slot
        res, arrs = ec3.evaluate_panel(
            model, dev_batch, g_mode, op_mode, device, prebuilt_graph=g_shared
        )
        for key, val in arrs.items():
            sample_saved[f"{store_tag}_{key}"] = val
        timings[store_tag] = {
            "graph_prep_s": round(res["graph_prep_s"], 4),
            "graph_build_s": round(res["graph_build_s"], 4),
            "op_prep_s": round(res["op_prep_s"], 4),
            "op_build_s": round(res["op_build_s"], 4),
            "op_cert_s": round(res["op_cert_s"], 4),
            "forward_s": round(res["forward_s"], 4),
            "cert": res["cert"],
        }
    obs_res = ec3.evaluate_exact_matrix_obs(dev_batch)
    timings["exact_matrix_cpu_numpy"] = {
        "table_pack_s": round(obs_res["table_pack_s"], 5),
        "forward_s": round(obs_res["forward_s"], 5),
        "total_including_graph_key_prep_s": round(obs_res["total_including_graph_key_prep_s"], 5),
        "excludes_graph_key_prep_in_table_pack": True,
    }
    with tempfile.TemporaryDirectory() as td:
        t0 = perf_counter()
        p = Path(td) / "sample.npz"
        np.savez_compressed(p, **sample_saved)
        sha256_file(p)
        npz_io_s = perf_counter() - t0

    # Time one representative panel across all 3 stores + 2 controls -> scale by batch ratio
    m8 = timings["m8b"]
    ms = timings["m8b_slot_op"]
    sl = timings["slot"]
    unit_graph_s = (
        m8["graph_prep_s"] + m8["graph_build_s"] + sl["graph_prep_s"] + sl["graph_build_s"]
    )
    unit_m8b_op_s = m8["op_prep_s"] + m8["op_build_s"] + m8["op_cert_s"] + m8["forward_s"]
    unit_slot_ops_s = (
        ms["op_prep_s"]
        + ms["op_build_s"]
        + ms["forward_s"]
        + sl["op_prep_s"]
        + sl["op_build_s"]
        + sl["forward_s"]
    )
    n_panels = len(full_panels)
    scale = total_examples / (n_panels * ec3.BATCH)
    ctrl_batches = total_ctrl_examples / ec3.BATCH
    per_cell_s = (
        n_panels * scale * (unit_graph_s + unit_m8b_op_s + unit_slot_ops_s)
        + ctrl_batches * unit_m8b_op_s
        + n_panels * (obs_res["total_including_graph_key_prep_s"] + npz_io_s)
    )
    total_eval_min = round(len(CELLS) * per_cell_s / 60.0, 2)
    return {
        "device": device,
        "evaluation_only": True,
        "cells": len(CELLS),
        "panels_per_cell": n_panels,
        "examples_per_cell": total_examples,
        "cartridge_ctrl_evals_per_cell": total_ctrl_evals,
        "sample_k16_b96_d8_kop2_s": timings,
        "projected_s_per_cell": round(per_cell_s, 2),
        "projected_total_eval_min": total_eval_min,
        "recommended_deadline_min": max(15, math.ceil(2.5 * total_eval_min)),
    }


def emit(obj):
    print(json.dumps(obj, sort_keys=True, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_proj = sub.add_parser("project", help="Measure evaluation-only throughput on device.")
    p_proj.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    for name in ("eval", "verify"):
        sp = sub.add_parser(name)
        sp.add_argument("root", type=Path)
        sp.add_argument("--ckpt-root", type=Path, required=True)
        sp.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        sp.add_argument("--smoke", action="store_true")
        sp.add_argument("--index", type=int, choices=range(len(CELLS)))
        if name == "eval":
            sp.add_argument("--resume", action="store_true")

    args = parser.parse_args()
    if args.cmd == "project":
        emit(project_cost(args.device))
        return

    if args.smoke and args.device != "cpu":
        parser.error("smoke runs on CPU only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    verify_manifest = not args.smoke
    resolved = {}
    plans = []
    for i, (seed, arm) in enumerate(CELLS):
        if args.index is not None and i != args.index:
            plans.append(None)
            continue
        ckpt_path, rep_sha, ckpt_sha = resolve_i028_checkpoint(
            args.ckpt_root, seed, arm, verify_manifest=verify_manifest
        )
        plan = cell_plan(seed, arm, args.device, args.smoke, rep_sha, ckpt_sha)
        resolved[i] = ckpt_path
        plans.append(plan)

    if args.cmd == "eval":
        args.root.mkdir(parents=True, exist_ok=True)
        expected = {p["name"]: p for p in plans if p is not None}
        all_names = {f"ec3-S3-{seed}-{arm}" for seed, arm in CELLS}
        for path in args.root.iterdir():
            if path.is_symlink() or not path.is_dir() or path.name not in all_names:
                parser.error(f"unexpected entry in root: {path}")
            if path.is_dir() and path.name in expected:
                saved = path / "plan.json"
                if not saved.is_file() or json.loads(saved.read_text()) != expected[path.name]:
                    parser.error(f"incompatible cell plan in {path}")
                rep = path / "report.json"
                if rep.is_file() and json.loads(rep.read_text()).get("plan") != expected[path.name]:
                    parser.error(f"incompatible report plan in {path}")

    rows = []
    for i, plan in enumerate(plans):
        if plan is None:
            continue
        out = args.root / plan["name"]
        if args.cmd == "eval" and not (args.resume and (out / "report.json").is_file()):
            if args.resume:
                check_resume_cell(out)
            run_cell(args.root, plan, resolved[i])
        row = recount_cell(out, plan)
        rows.append(row)
        emit({"index": i, **row})

    if args.index is None:
        emit({"smoke": args.smoke, "decision": None if args.smoke else aggregate_decision(rows)})


if __name__ == "__main__":
    main()
