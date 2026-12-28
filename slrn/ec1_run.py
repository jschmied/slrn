"""CLI runner and standalone verifier for E-C Phase 1 Stage 1 (I-028)."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import ec1

CELLS = tuple((seed, arm) for seed in ec1.SEEDS for arm in ec1.ARMS)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def eval_panels(seed, arm, smoke):
    """Generate all frozen zero-gradient evaluation panels for a seed and arm."""
    size = 16 if smoke else ec1.BATCH
    ks = (8, 16) if smoke else ec1.KS
    out = []
    if arm in ("prog-B", "prog-A"):
        for k in ks:
            max_d = 2 if smoke else min(8, k // 2)
            for d in range(1, max_d + 1):
                out.append(
                    (
                        f"heldout-swap-k{k}-d{d}",
                        "heldout-swap",
                        ec1.generate_heldout_swap([seed, 9201, k, d], size, k, d),
                    )
                )
                out.append(
                    (
                        f"cf-answer-k{k}-d{d}",
                        "cf-answer",
                        ec1.generate_cf_answer([seed, 9202, k, d], size, k, d),
                    )
                )
        r_depths = (2, 3) if smoke else range(2, 9)
        for d in r_depths:
            out.append(
                (
                    f"cf-route-k16-d{d}",
                    "cf-route",
                    ec1.generate_cf_route([seed, 9203, 16, d], size, 16, d),
                )
            )
        out.append(
            (
                "cf-midfork-k16-d3",
                "cf-midfork",
                ec1.generate_cf_midfork([seed, 9204, 16, 3], size, 16),
            )
        )
    # Familiar canonical-key negative-control panel (evaluated on ALL arms including weights-baked)
    f_depths = (1, 2) if smoke else range(1, 9)
    for d in f_depths:
        out.append(
            (
                f"fam-cf-answer-k16-d{d}",
                "fam-weights-ctrl",
                ec1.generate_cf_answer([seed, 9205, 16, d], size, 16, d, familiar_ops=True),
            )
        )
    fr_depths = (2, 3) if smoke else range(2, 9)
    for d in fr_depths:
        out.append(
            (
                f"fam-cf-route-k16-d{d}",
                "fam-weights-ctrl",
                ec1.generate_cf_route([seed, 9206, 16, d], size, 16, d, familiar_ops=True),
            )
        )
    return out


def build_model(arm, seed, device):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = ec1.WeightsBakedSO4() if arm == "weights-baked" else ec1.ProgrammableSO4()
    return model.to(device)


def cell_plan(seed, arm, device, smoke):
    return {
        "name": f"ec1-D4-{seed}-{arm}",
        "seed": seed,
        "arm": arm,
        "device": device,
        "smoke": smoke,
        "steps": ec1.SMOKE_STEPS if smoke else ec1.LONG_STEPS,
        "batch": 16 if smoke else ec1.BATCH,
        "ec1_sha256": sha256_file(Path(ec1.__file__)),
        "run_sha256": sha256_file(Path(__file__)),
    }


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
        stream = ec1.fit_model(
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
    for pname, group, batch in eval_panels(seed, arm, plan["smoke"]):
        idx_res = ec1.indexed_check(batch)
        bad_b = batch.table_b is not None and idx_res["b_joint"] != idx_res["n"]
        if idx_res["a_joint"] != idx_res["n"] or bad_b:
            raise ValueError(f"indexed oracle failed on {pname}")
        entry = {"group": group, "indexed": idx_res, "stores": {}}
        saved = {"answer_a": batch.answer_a, "lengths_a": batch.lengths_a}
        if batch.table_b is not None:
            saved.update(answer_b=batch.answer_b, lengths_b=batch.lengths_b)
        for mem in ("slot", "m8b"):
            res, arrs = ec1.evaluate_panel(model, batch, mem, device)
            entry["stores"][mem] = res
            for k, v in arrs.items():
                saved[f"{mem}_{k}"] = v
        is_prog = arm in ("prog-B", "prog-A")
        if is_prog and group in ("heldout-swap", "cf-answer", "cf-route", "cf-midfork"):
            r_raw = hashlib.sha256(f"{seed}:9301:{pname}".encode()).digest()[:8]
            r_seed = int.from_bytes(r_raw, "little")
            r_res, r_arrs = ec1.evaluate_panel(model, batch, "m8b", device, rand_seed=r_seed)
            entry["stores"]["rand_op_m8b"] = r_res
            for k, v in r_arrs.items():
                saved[f"rand_op_m8b_{k}"] = v
        # Descriptive noisy-op-key probe on heldout-swap k=16 panels (outside Stage 1 gate)
        if is_prog and group == "heldout-swap" and batch.node_ids.shape[1] == 16:
            entry["noisy_probe"] = {}
            for sigma in (0.05, 0.10):
                tag = f"s{int(round(sigma * 100)):02d}"
                n_raw = hashlib.sha256(f"{seed}:9401:{pname}:{tag}".encode()).digest()[:8]
                n_seed = int.from_bytes(n_raw, "little")
                entry["noisy_probe"][tag] = {}
                for mem in ("slot", "m8b"):
                    n_res, n_arrs = ec1.evaluate_panel(
                        model,
                        batch,
                        mem,
                        device,
                        op_noise_std=sigma,
                        noise_seed=n_seed,
                    )
                    entry["noisy_probe"][tag][mem] = n_res
                    saved[f"noisy_{tag}_{mem}_dec_a"] = n_arrs["dec_a"]
        np.savez_compressed(out / f"{pname}.npz", **saved)
        panel_results[pname] = entry

    if device == "cuda":
        torch.cuda.synchronize()
    eval_s = perf_counter() - t_eval0

    report = {
        "plan": plan,
        "stream": stream,
        "train_s": train_s,
        "eval_s": eval_s,
        "train_peak_bytes": peak_bytes,
        "accounting": {
            "m8b_k16": ec1.param_and_memory_accounting(model, 16, "m8b"),
            "slot_k16": ec1.param_and_memory_accounting(model, 16, "slot"),
        },
        "files": {
            "init.pt": sha256_file(out / "init.pt"),
            "final.pt": sha256_file(out / "final.pt"),
            "trace.jsonl": sha256_file(trace_path),
        },
        "panels": panel_results,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def recount_cell(out, plan):
    """Standalone recount from saved .npz decisions and report/file hash checks."""
    saved_plan = json.loads((out / "plan.json").read_text())
    if saved_plan != plan:
        raise ValueError(f"plan mismatch in {out}")
    report = json.loads((out / "report.json").read_text())
    for fname, expected_sha in report["files"].items():
        if sha256_file(out / fname) != expected_sha:
            raise ValueError(f"file hash mismatch {out / fname}")

    arm = plan["arm"]
    smoke = plan["smoke"]
    ks = (8, 16) if smoke else ec1.KS
    panels = report["panels"]

    def verify_npz(pname, store_key, is_pair):
        z = np.load(out / f"{pname}.npz")
        dec_a = z[f"{store_key}_dec_a"]
        a_joint = int((dec_a[:, 5] == 1).sum())
        n = int(len(dec_a))
        rec = panels[pname]["stores"][store_key]
        if rec["a"]["joint"] != a_joint or rec["a"]["n"] != n:
            raise ValueError(f"recount mismatch {pname} {store_key} a")
        if is_pair:
            dec_b = z[f"{store_key}_dec_b"]
            b_joint = int((dec_b[:, 5] == 1).sum())
            pair_joint = int(((dec_a[:, 5] == 1) & (dec_b[:, 5] == 1)).sum())
            if rec["b"]["joint"] != b_joint or rec["pair_joint"] != pair_joint:
                raise ValueError(f"recount mismatch {pname} {store_key} b/pair")
            return n, a_joint, b_joint, pair_joint
        return n, a_joint, None, None

    summary = {
        "name": plan["name"],
        "seed": plan["seed"],
        "arm": arm,
        "report_sha256": sha256_file(out / "report.json"),
        "stream": report["stream"],
        "accounting": report["accounting"],
    }

    if arm in ("prog-B", "prog-A"):
        max_d = 2 if smoke else 8
        stores_out = {}
        for mem in ("m8b", "slot"):
            ho_depths = {}
            cfa_depths = {}
            for d in range(1, max_d + 1):
                eligible = [k for k in ks if d <= (2 if smoke else min(8, k // 2))]
                n_h = j_h = n_c = p_c = 0
                for k in eligible:
                    n1, j1, _, _ = verify_npz(f"heldout-swap-k{k}-d{d}", mem, False)
                    n_h += n1
                    j_h += j1
                    n2, _, _, pj2 = verify_npz(f"cf-answer-k{k}-d{d}", mem, True)
                    n_c += n2
                    p_c += pj2
                ho_depths[f"d{d}"] = {"joint": j_h, "n": n_h, "pass": j_h * 100 >= 95 * n_h}
                cfa_depths[f"d{d}"] = {"pair_joint": p_c, "n": n_c, "pass": p_c * 100 >= 95 * n_c}
            cfr_depths = {}
            for d in (2, 3) if smoke else range(2, 9):
                n3, _, _, pj3 = verify_npz(f"cf-route-k16-d{d}", mem, True)
                cfr_depths[f"d{d}"] = {"pair_joint": pj3, "n": n3, "pass": pj3 * 100 >= 95 * n3}
            nm, _, _, pjm = verify_npz("cf-midfork-k16-d3", mem, True)
            ho_pass = all(v["pass"] for v in ho_depths.values())
            cfa_pass = all(v["pass"] for v in cfa_depths.values())
            cfr_pass = all(v["pass"] for v in cfr_depths.values())
            stores_out[mem] = {
                "heldout_swap": {"depths": ho_depths, "pass": ho_pass},
                "cf_answer": {"depths": cfa_depths, "pass": cfa_pass},
                "cf_route": {"depths": cfr_depths, "pass": cfr_pass},
                "cf_midfork": {"pair_joint": pjm, "n": nm},
                "stage1_pass": ho_pass and cfa_pass and cfr_pass,
            }
        # Random-table control recount
        rand_cfa_j = rand_cfa_n = rand_cfr_j = rand_cfr_n = 0
        for d in range(1, max_d + 1):
            for k in [k for k in ks if d <= (2 if smoke else min(8, k // 2))]:
                n2, _, bj2, _ = verify_npz(f"cf-answer-k{k}-d{d}", "rand_op_m8b", True)
                rand_cfa_n += n2
                rand_cfa_j += bj2
        for d in (2, 3) if smoke else range(2, 9):
            n3, _, bj3, _ = verify_npz(f"cf-route-k16-d{d}", "rand_op_m8b", True)
            rand_cfr_n += n3
            rand_cfr_j += bj3
        summary["stores"] = stores_out
        summary["rand_op_ctrl"] = {
            "cf_answer_b_joint": rand_cfa_j,
            "cf_answer_n": rand_cfa_n,
            "cf_route_b_joint": rand_cfr_j,
            "cf_route_n": rand_cfr_n,
            "sanity_ok": (rand_cfa_j * 2 < rand_cfa_n) and (rand_cfr_j * 2 < rand_cfr_n),
        }
        # Descriptive noisy-op-key probe summary
        noisy = {}
        for tag in ("s05", "s10"):
            noisy[tag] = {}
            for mem in ("m8b", "slot"):
                nj = nn = 0
                for d in range(1, max_d + 1):
                    z = np.load(out / f"heldout-swap-k16-d{d}.npz")
                    dec = z[f"noisy_{tag}_{mem}_dec_a"]
                    nj += int((dec[:, 5] == 1).sum())
                    nn += int(len(dec))
                noisy[tag][mem] = {"joint": nj, "n": nn}
        summary["noisy_probe"] = noisy

    # Familiar canonical-key control panel recount (for all arms)
    fam = {}
    for mem in ("m8b", "slot"):
        t0_depths = {}
        tb_ans_j = tb_ans_n = tb_rt_j = tb_rt_n = 0
        for d in (1, 2) if smoke else range(1, 9):
            n1, aj1, bj1, _ = verify_npz(f"fam-cf-answer-k16-d{d}", mem, True)
            t0_depths[f"d{d}"] = {"joint": aj1, "n": n1, "pass": aj1 * 100 >= 95 * n1}
            tb_ans_j += bj1
            tb_ans_n += n1
        for d in (2, 3) if smoke else range(2, 9):
            n2, _, bj2, _ = verify_npz(f"fam-cf-route-k16-d{d}", mem, True)
            tb_rt_j += bj2
            tb_rt_n += n2
        fam[mem] = {
            "t0_preswap": {"depths": t0_depths, "pass": all(v["pass"] for v in t0_depths.values())},
            "cf_answer_tb": {"joint": tb_ans_j, "n": tb_ans_n},
            "cf_route_tb": {"joint": tb_rt_j, "n": tb_rt_n},
            "weights_baked_sanity_ok": (
                all(v["pass"] for v in t0_depths.values())
                and tb_ans_j * 4 < tb_ans_n
                and tb_rt_j * 4 < tb_rt_n
            ),
        }
    summary["fam_weights_ctrl"] = fam
    return summary


def aggregate_decision(rows):
    by_arm = {arm: [r for r in rows if r["arm"] == arm] for arm in ec1.ARMS}
    out = {}
    for arm in ("prog-B", "prog-A"):
        m8b_pass = [r["seed"] for r in by_arm[arm] if r["stores"]["m8b"]["stage1_pass"]]
        slot_pass = [r["seed"] for r in by_arm[arm] if r["stores"]["slot"]["stage1_pass"]]
        rand_ok = all(r["rand_op_ctrl"]["sanity_ok"] for r in by_arm[arm])
        out[arm] = {
            "m8b_pass_seeds": m8b_pass,
            "slot_pass_seeds": slot_pass,
            "rand_op_sanity_ok": rand_ok,
            "stage1_pass": len(m8b_pass) >= 3 and rand_ok,
            "m8b_ties_slot": (len(m8b_pass) >= 3 and len(slot_pass) >= 3),
        }
    wb_ok = [
        r["seed"]
        for r in by_arm["weights-baked"]
        if r["fam_weights_ctrl"]["m8b"]["weights_baked_sanity_ok"]
    ]
    out["weights_baked_ctrl"] = {
        "sanity_pass_seeds": wb_ok,
        "sanity_ok": len(wb_ok) >= 3,
    }
    return out


def project_cost(device, steps=20):
    """Measure per-arm throughput on dev steps and project 12-fit (144k updates) wall time."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    proj = {}
    total_s = 0.0
    for arm in ec1.ARMS:
        model = build_model(arm, 891300, device)
        opt = ec1.optimizer(model)
        model.train()
        fixed = arm == "weights-baked"
        # Warmup 2 steps
        for w in range(2):
            b = ec1.generate_training_batch(891300, w, size=ec1.BATCH, k=12, fixed_identity=fixed)
            opt.zero_grad(set_to_none=True)
            loss = ec1.train_step(model, b, arm, w, ec1.LONG_STEPS, device)
            loss.backward()
            opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        for i in range(steps):
            b = ec1.generate_training_batch(
                891300, i + 10, size=ec1.BATCH, k=12, fixed_identity=fixed
            )
            opt.zero_grad(set_to_none=True)
            loss = ec1.train_step(model, b, arm, i + 10, ec1.LONG_STEPS, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
        if device == "cuda":
            torch.cuda.synchronize()
        dt = perf_counter() - t0
        sec_per_fit = dt / steps * ec1.LONG_STEPS
        sec_4_fits = 4 * sec_per_fit
        total_s += sec_4_fits
        proj[arm] = {
            "measured_steps": steps,
            "measured_s": round(dt, 3),
            "projected_s_per_12k_fit": round(sec_per_fit, 1),
            "projected_min_4_seeds": round(sec_4_fits / 60.0, 2),
        }
    return {
        "device": device,
        "arms": proj,
        "projected_total_train_min": round(total_s / 60.0, 2),
        "fits": len(CELLS),
        "total_updates": len(CELLS) * ec1.LONG_STEPS,
    }


def emit(obj):
    print(json.dumps(obj, sort_keys=True, allow_nan=False), flush=True)


def check_resume_cell(out):
    """Refuse an incomplete cell directory explicitly by path before restarting under --resume."""
    if out.exists() and not (out / "report.json").is_file():
        raise FileExistsError(
            f"incomplete cell directory (missing report.json): {out}; "
            "move it outside ROOT before re-running with --resume"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_proj = sub.add_parser("project", help="Measure per-arm throughput and project full cost.")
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
