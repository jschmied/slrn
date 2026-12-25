"""Track B M8b runner: sealed selective-operation drop-in (Delta vs M8b arms).

Reuses data.selective.streams directly (exact PR #125 D4 group + cyclic twin
structure) across R0/R1/R2_07/R2_09 regimes, with oracle-slot vs learned cosine
matching, slot accuracy, near-duplicate/rank-deficient stress, FIFO eviction
recent-vs-evicted stress, paired bootstrap CIs, and SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from data.selective import FINAL, PUBLIC, kinds, streams
from eval.c4 import predictions

from .c3_fit import learning_rate, optimizer
from .m8b import (
    ALL_ARMS,
    MEMORY_ARMS,
    R_MAX,
    REGIMES,
    SelectiveM8b,
    cost_ledger,
    eval_eviction_stress,
    eval_neardup_stress,
    key_gram_stats,
    regime_spec,
)
from .track_b_run import sha, state, sync

ROOT = Path(__file__).resolve().parent.parent
COMPAT_SOURCE_PINS = frozenset(
    {
        # 4f01112d: identical model/data/eval; pre --rep 3 fast-forward
        "d12400f3bf4b5a9c64821f6871bfd37e6ec7ef0e336730504d4d6d96d533afe3",
    }
)
FILES = (
    "data/c4.py",
    "data/dihedral.py",
    "data/selective.py",
    "slrn/c3.py",
    "slrn/c3_fit.py",
    "slrn/selective.py",
    "slrn/m8b.py",
    "slrn/m8b_run.py",
    "tests/test_m8b.py",
    "docs/track-b-m8b-selective.md",
    "docs/track-b-m8b-run.md",
)

KEY_PANELS = (
    "1-0-ordinary",
    "3-0-ordinary",
    "3-8-ordinary",
    "3-32-order-mixed",
    "3-32-cross-mixed",
    "3-64-order-mixed",
    "3-64-cross-mixed",
    "3-128-order-mixed",
    "3-128-cross-mixed",
    "3-256-order-idle",
    "3-256-order-mixed",
    "3-256-cross-idle",
    "3-256-cross-mixed",
    "3-512-order-idle",
    "3-512-order-mixed",
    "3-512-cross-idle",
    "3-512-cross-mixed",
)


def digest_obj(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def source_pin() -> str:
    return digest_obj({p: sha(ROOT / p) for p in FILES})


def regime_arms(regime: str) -> tuple[str, ...]:
    return ALL_ARMS if regime == "R1" else MEMORY_ARMS


def cyclic_arms(regime: str) -> tuple[str, ...]:
    return ("delta", "m8_dual_match", "C_delta") if regime == "R1" else ("delta", "m8_dual_match")


def make_plan(mode: str, regime: str, rep: int | None, device: str) -> dict:
    if regime not in REGIMES:
        raise ValueError(f"unknown regime: {regime}")
    if mode == "smoke":
        cfg = (844100 + REGIMES.index(regime) * 10, 12, 2, 2, 12, 16, 100, 32)
    elif mode == "screen":
        if rep not in (1, 2, 3):
            raise ValueError("screen requires --rep 1, 2, or 3")
        cfg = (844200 + REGIMES.index(regime) * 1000 + 100 * rep, 192, 100, 50, 256, 512, 10000, 256)
    else:
        raise ValueError(f"unknown mode: {mode}")
    seed, batch, warm, main, diag, count, draws, stress_n = cfg
    return {
        "mode": mode,
        "regime": regime,
        "rep": rep,
        "seed": seed,
        "batch": batch,
        "warm": warm,
        "main": main,
        "diag": diag,
        "count": count,
        "draws": draws,
        "stress_n": stress_n,
        "r_max": R_MAX,
        "device": device,
        "spec": regime_spec(regime),
        "arms_group": list(regime_arms(regime)),
        "arms_cyclic": list(cyclic_arms(regime)),
        "source_pin": source_pin(),
    }


def batch_inputs(data: dict, device: str, start: int = 0, end: int | None = None):
    return [torch.as_tensor(data[k][start:end], dtype=torch.long, device=device) for k in PUBLIC]


def train_arm(arm: str, law: str, train_batches: list[dict], plan: dict, out_dir: Path) -> dict:
    device = plan["device"]
    name = f"{arm}-{law}"
    model = SelectiveM8b(arm, plan["regime"], plan["seed"] + 1, r_max=plan["r_max"]).to(device)
    np.savez(out_dir / f"{name}-initial.npz", **state(model))
    opt = optimizer(model)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    t0 = perf_counter()
    losses = []
    for i, batch in enumerate(train_batches):
        opt.param_groups[0]["lr"] = learning_rate(i, len(train_batches))
        opt.zero_grad(set_to_none=True)
        labels = torch.as_tensor(batch[law], dtype=torch.long, device=device)
        logits = model(*batch_inputs(batch, device))
        loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True, foreach=False)
        opt.step()
        losses.append(float(loss.detach().item()))
    sync(device)
    fit_s = perf_counter() - t0
    np.savez(out_dir / f"{name}-final.npz", **state(model))
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    return {
        "fit_s": fit_s,
        "final_loss": losses[-1],
        "mean_last20_loss": float(np.mean(losses[-20:])),
        "peak_bytes": peak,
        "gram": key_gram_stats(model),
        "cost": cost_ledger(arm, model.d_key, model.d_val, model.r_max),
    }


def restore_model(arm: str, plan: dict, weights_path: Path, device: str) -> SelectiveM8b:
    m = SelectiveM8b(arm, plan["regime"], plan["seed"] + 1, r_max=plan["r_max"])
    w = np.load(weights_path)
    m.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files}, strict=True)
    return m.to(device).eval().requires_grad_(False)


@torch.no_grad()
def evaluate_panels(model: SelectiveM8b, panels: dict, law: str, plan: dict) -> tuple[dict, dict]:
    device = plan["device"]
    b = plan["batch"]
    panel_scores = {}
    saved_arrays = {}

    for pname, p in panels.items():
        paired = bool((p["site"] >= 0).all())
        size = len(p["keys"])
        logits_chunks = []
        base_chunks, drift_chunks = [], []
        slot_hits = 0.0
        slot_total = 0.0

        for start in range(0, size, b):
            end = min(size, start + b)
            res = model.evaluate_batch(*batch_inputs(p, device, start, end))
            logits_chunks.append(res["logits"].cpu().numpy())
            base_chunks.append(res["base_norm"].cpu().numpy())
            drift_chunks.append(res["max_drift"].cpu().numpy())
            slot_hits += float(res["slot_hits"].item())
            slot_total += float(res["slot_total"].item())

        logits = np.concatenate(logits_chunks, axis=0)
        base = np.concatenate(base_chunks, axis=0)
        drift = np.concatenate(drift_chunks, axis=0)
        saved_arrays[pname] = logits.astype(np.float32)

        pred, ties, hit = predictions(logits, p[law])
        finite = np.isfinite(logits).all(axis=-1)
        hit = hit & finite
        row = {
            "items": float(hit.mean()),
            "exact": float(hit.all(axis=1).mean()),
            "finite_rate": float(finite.mean()),
            "max_rel_drift": float((drift[base > 0] / base[base > 0]).max(initial=0.0)),
            "slot_acc": float(slot_hits / slot_total) if slot_total > 0 else None,
        }
        if paired:
            n = len(logits) // 2
            strict = (hit[:n] & hit[n:]).all(axis=1)
            row["strict"] = float(strict.mean())
            row["strict_hits"] = int(strict.sum())
            row["strict_n"] = int(n)
        panel_scores[pname] = row
    return panel_scores, saved_arrays


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, seed: int, draws: int) -> dict:
    a = a.astype(int)
    b = b.astype(int)
    diff = a - b
    win = int(((a == 1) & (b == 0)).sum())
    loss = int(((a == 0) & (b == 1)).sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(diff), size=(draws, len(diff)))
    boot = diff[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(boot, [2.5, 97.5], method="linear")
    return {
        "n": int(len(diff)),
        "a_rate": float(a.mean()),
        "b_rate": float(b.mean()),
        "gap_pp": float(diff.mean() * 100.0),
        "lo_pp": float(lo),
        "hi_pp": float(hi),
        "wins": win,
        "losses": loss,
    }


def compute_contrasts(panels: dict, out_dir: Path, plan: dict) -> dict:
    arms = plan["arms_group"]
    loaded = {arm: np.load(out_dir / f"{arm}-group-test.npz") for arm in arms}
    contrasts = {}
    pairs = [
        ("m8_dual_match", "delta"),
        ("m8_dual_oracle", "delta"),
        ("m8_dual_match", "m8_dual_oracle"),
        ("m8_dual_match", "m8_ridge"),
    ]
    focus = [
        "3-32-order-mixed",
        "3-32-cross-mixed",
        "3-64-cross-mixed",
        "3-128-cross-mixed",
        "3-256-order-idle",
        "3-256-order-mixed",
        "3-256-cross-idle",
        "3-256-cross-mixed",
        "3-512-order-mixed",
        "3-512-cross-mixed",
    ]
    for pname in focus:
        if pname not in panels:
            continue
        p = panels[pname]
        n = len(p["keys"]) // 2
        strict_vec = {}
        for arm in arms:
            logits = loaded[arm][pname]
            _, _, hit = predictions(logits, p["group"])
            hit = hit & np.isfinite(logits).all(axis=-1)
            strict_vec[arm] = (hit[:n] & hit[n:]).all(axis=1)
        contrasts[pname] = {}
        for idx_p, (a, b) in enumerate(pairs):
            if a in strict_vec and b in strict_vec:
                contrasts[pname][f"{a}_vs_{b}"] = paired_bootstrap_ci(
                    strict_vec[a],
                    strict_vec[b],
                    plan["seed"] + 500 + idx_p,
                    plan["draws"],
                )
    return contrasts


def check_retention_cell(report: dict) -> dict:
    """Evaluate per-cell retention metrics through L=256 (512 descriptive)."""
    arms_group = report["scores"]["group"]
    arms_cyclic = report["scores"]["cyclic"]
    res = {}
    for arm, pscores in arms_group.items():
        min_strict_256 = 1.0
        min_item_256 = 1.0
        min_strict_512 = 1.0
        for pname, row in pscores.items():
            n_s, l_s, kind = pname.split("-", 2)
            L = int(l_s)
            if L <= 256:
                min_item_256 = min(min_item_256, row["items"])
                if "strict" in row:
                    min_strict_256 = min(min_strict_256, row["strict"])
            elif L == 512 and "strict" in row:
                min_strict_512 = min(min_strict_512, row["strict"])
        cyc_min = None
        if arm in arms_cyclic:
            cyc_min = min(
                row["items"]
                for pname, row in arms_cyclic[arm].items()
                if int(pname.split("-")[1]) <= 256
            )
        res[arm] = {
            "min_item_le256": min_item_256,
            "min_strict_le256": min_strict_256,
            "min_strict_512": min_strict_512,
            "cyclic_min_item_le256": cyc_min,
            "passes_99_through_256": bool(min_item_256 >= 0.99 and min_strict_256 >= 0.99),
        }
    return res


def run_cell(mode: str, regime: str, rep: int | None, out_dir: Path, device: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan = make_plan(mode, regime, rep, device)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")

    t_all = perf_counter()
    book, train_batches, _diag, final_panels = streams(plan)

    fits = {"group": {}, "cyclic": {}}
    scores = {"group": {}, "cyclic": {}}
    stress_neardup = {}
    stress_eviction = {}

    for arm in plan["arms_group"]:
        fits["group"][arm] = train_arm(arm, "group", train_batches, plan, out_dir)
        model = restore_model(arm, plan, out_dir / f"{arm}-group-final.npz", device)
        pscores, arrays = evaluate_panels(model, final_panels, "group", plan)
        np.savez(out_dir / f"{arm}-group-test.npz", **arrays)
        scores["group"][arm] = pscores
        stress_neardup[arm] = eval_neardup_stress(model, book, plan["seed"], n_eval=plan["stress_n"])
        stress_eviction[arm] = eval_eviction_stress(model, book, plan["seed"], n_eval=plan["stress_n"])

    for arm in plan["arms_cyclic"]:
        fits["cyclic"][arm] = train_arm(arm, "cyclic", train_batches, plan, out_dir)
        model = restore_model(arm, plan, out_dir / f"{arm}-cyclic-final.npz", device)
        pscores, arrays = evaluate_panels(model, final_panels, "cyclic", plan)
        np.savez(out_dir / f"{arm}-cyclic-test.npz", **arrays)
        scores["cyclic"][arm] = pscores

    contrasts = compute_contrasts(final_panels, out_dir, plan)

    report = {
        "mode": mode,
        "regime": regime,
        "rep": rep,
        "source_pin": plan["source_pin"],
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "wall_s": perf_counter() - t_all,
        "fits": fits,
        "scores": scores,
        "contrasts": contrasts,
        "stress_neardup": stress_neardup,
        "stress_eviction": stress_eviction,
    }
    report["cell_summary"] = check_retention_cell(report)

    # Seal all generated files in out_dir
    files = {}
    for p in sorted(out_dir.iterdir()):
        if p.name == "report.json" or not p.is_file():
            continue
        files[p.name] = sha(p)
    report["files"] = files

    rep_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    (out_dir / "report.json").write_text(rep_text)
    rep_sha = sha(out_dir / "report.json")
    print(
        json.dumps(
            {
                "mode": mode,
                "regime": regime,
                "rep": rep,
                "report_sha256": rep_sha,
                "source_pin": plan["source_pin"],
                "wall_s": round(report["wall_s"], 2),
                "cell_summary": report["cell_summary"],
            },
            sort_keys=True,
        )
    )
    return report


def verify_cell(out_dir: Path, expected_sha: str | None = None) -> dict:
    rep_p = out_dir / "report.json"
    got_sha = sha(rep_p)
    if expected_sha and got_sha != expected_sha:
        raise ValueError(f"report hash mismatch: got {got_sha}, expected {expected_sha}")
    report = json.loads(rep_p.read_text())
    plan = json.loads((out_dir / "plan.json").read_text())
    cur_pin = source_pin()
    pin_compat = False
    if report["source_pin"] != cur_pin:
        if report["source_pin"] in COMPAT_SOURCE_PINS:
            pin_compat = True
        else:
            raise ValueError("source_pin mismatch")
    for fname, exp in report["files"].items():
        if sha(out_dir / fname) != exp:
            raise ValueError(f"file seal mismatch: {fname}")

    # Independently recount all saved test logit NPZs against regenerated streams
    book, _train, _diag, final_panels = streams(plan)
    max_diff = 0.0
    checked = 0
    for law in ("group", "cyclic"):
        for arm, pscores in report["scores"][law].items():
            npz = np.load(out_dir / f"{arm}-{law}-test.npz")
            for pname, row in pscores.items():
                logits = npz[pname]
                _, _, hit = predictions(logits, final_panels[pname][law])
                hit = hit & np.isfinite(logits).all(axis=-1)
                max_diff = max(max_diff, abs(float(hit.mean()) - row["items"]))
                if "strict" in row:
                    n = len(logits) // 2
                    strict = float((hit[:n] & hit[n:]).all(axis=1).mean())
                    max_diff = max(max_diff, abs(strict - row["strict"]))
                checked += 1
    if max_diff > 1e-12:
        raise ValueError(f"recount mismatch: max_diff={max_diff}")
    # Cross-device forward replay check: verify saved final weights reproduce saved test logits
    replay_max_diff = 0.0
    replay_panels = [p for p in ("3-32-cross-mixed", "3-256-cross-mixed") if p in final_panels]
    for arm in plan["arms_group"]:
        model = restore_model(arm, plan, out_dir / f"{arm}-group-final.npz", "cpu")
        npz = np.load(out_dir / f"{arm}-group-test.npz")
        for pname in replay_panels:
            p = final_panels[pname]
            k_n = min(16, len(p["keys"]))
            with torch.no_grad():
                res = model.evaluate_batch(*batch_inputs(p, "cpu", 0, k_n))
            got = res["logits"].cpu().numpy()
            saved = npz[pname][:k_n]
            if np.isfinite(got).all() and np.isfinite(saved).all():
                replay_max_diff = max(replay_max_diff, float(np.abs(got - saved).max()))
    if replay_max_diff > 1e-2:
        raise ValueError(f"weight-to-logit replay mismatch: {replay_max_diff}")
    # Also verify cell_summary deterministically
    if check_retention_cell(report) != report["cell_summary"]:
        raise ValueError("cell_summary mismatch")

    slot_summary = {}
    for arm, pscores in report["scores"]["group"].items():
        s_le256 = [
            row["slot_acc"]
            for pname, row in pscores.items()
            if int(pname.split("-")[1]) <= 256 and row.get("slot_acc") is not None
        ]
        s_512 = [
            row["slot_acc"]
            for pname, row in pscores.items()
            if int(pname.split("-")[1]) == 512 and row.get("slot_acc") is not None
        ]
        if s_le256 or s_512:
            slot_summary[arm] = {
                "min_slot_acc_le256": min(s_le256) if s_le256 else None,
                "min_slot_acc_512": min(s_512) if s_512 else None,
            }
    cost_summary = {
        arm: fit["cost"] for arm, fit in report["fits"]["group"].items() if "cost" in fit
    }

    out = {
        "regime": report["regime"],
        "rep": report["rep"],
        "report_sha256": got_sha,
        "seals_valid": True,
        "panels_recounted": checked,
        "max_abs_diff": max_diff,
        "replay_max_diff": replay_max_diff,
        "source_pin": report["source_pin"],
        "source_pin_compat": pin_compat,
        "slot_summary": slot_summary,
        "cost_ledger": cost_summary,
    }
    print(json.dumps(out, sort_keys=True))
    return out


def across_gate(
    root_dir: Path,
    hashes: list[str] | None = None,
    reps: tuple[int, ...] = (1, 2),
) -> dict:
    """Evaluate cross-regime M8b retention gate over R0, R1, R2_07, R2_09 x reps."""
    reps = tuple(reps)
    cells = [(r, rep) for r in REGIMES for rep in reps]
    if hashes is not None and len(hashes) != len(cells):
        raise ValueError(f"expected {len(cells)} hashes, got {len(hashes)}")
    reports = {}
    for idx, (reg, rep) in enumerate(cells):
        d = root_dir / f"{reg}-{rep}"
        exp = hashes[idx] if hashes else None
        verify_cell(d, exp)
        reports[(reg, rep)] = json.loads((d / "report.json").read_text())

    # Gate checks:
    # 1. R0 non-regression: m8_dual_match passes >=99% through L=256 in all seeds
    r0_ok = all(reports[("R0", r)]["cell_summary"]["m8_dual_match"]["passes_99_through_256"] for r in reps)
    # 2. Cyclic positive control: m8_dual_match passes cyclic >=99% through L=256 in all cells
    cyclic_ok = all(
        (reports[(reg, rep)]["cell_summary"]["m8_dual_match"]["cyclic_min_item_le256"] or 0.0) >= 0.99
        for reg, rep in cells
    )
    # 3. R1 & R2 wins: m8_dual_match >=99% through L=256 AND beats delta with positive 95% CI on 3-256-cross-mixed
    interference_ok = True
    details = {}
    for reg in ("R1", "R2_07", "R2_09"):
        reg_ok = True
        for rep in reps:
            cs = reports[(reg, rep)]["cell_summary"]["m8_dual_match"]
            ci = reports[(reg, rep)]["contrasts"]["3-256-cross-mixed"]["m8_dual_match_vs_delta"]
            ok = bool(cs["passes_99_through_256"] and ci["lo_pp"] > 0.0)
            details[f"{reg}-{rep}"] = {
                "m8_dual_match_min_strict_256": cs["min_strict_le256"],
                "m8_dual_match_min_strict_512": cs["min_strict_512"],
                "delta_min_strict_256": reports[(reg, rep)]["cell_summary"]["delta"]["min_strict_le256"],
                "cross256_gap_pp": ci["gap_pp"],
                "cross256_lo_pp": ci["lo_pp"],
                "passed": ok,
            }
            reg_ok = reg_ok and ok
        interference_ok = interference_ok and reg_ok
    # 4. Commuting C control fails order-* twins on R1
    c_fails_order = all(
        reports[("R1", r)]["scores"]["group"]["C_delta"]["3-256-order-mixed"]["strict"] <= 0.05
        for r in reps
    )
    retained = bool(r0_ok and cyclic_ok and interference_ok and c_fails_order)
    res = {
        "reps": list(reps),
        "r0_non_regression": r0_ok,
        "cyclic_control_ok": cyclic_ok,
        "interference_wins": interference_ok,
        "commuting_control_order_fail": c_fails_order,
        "retained": retained,
        "details": details,
    }
    print(json.dumps(res, indent=2, sort_keys=True))
    return res


def main():
    p = argparse.ArgumentParser(prog="slrn.m8b_run")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("pin")

    p_sm = sub.add_parser("smoke")
    p_sm.add_argument("--regime", choices=REGIMES, default="R1")
    p_sm.add_argument("--out", type=Path, required=True)
    p_sm.add_argument("--device", default="cpu")

    p_sc = sub.add_parser("screen")
    p_sc.add_argument("--regime", choices=REGIMES, required=True)
    p_sc.add_argument("--rep", type=int, choices=(1, 2, 3), required=True)
    p_sc.add_argument("--out", type=Path, required=True)
    p_sc.add_argument("--device", default="cuda")

    p_v = sub.add_parser("verify")
    p_v.add_argument("--out", type=Path, required=True)
    p_v.add_argument("--report-sha256", default=None)

    p_a = sub.add_parser("across")
    p_a.add_argument("--root", type=Path, required=True)
    p_a.add_argument("--hashes", nargs="*", default=None)
    p_a.add_argument("--reps", type=int, nargs="+", default=[1, 2], choices=(1, 2, 3))

    args = p.parse_args()
    if args.cmd == "pin":
        print(source_pin())
    elif args.cmd == "smoke":
        run_cell("smoke", args.regime, None, args.out, args.device)
    elif args.cmd == "screen":
        run_cell("screen", args.regime, args.rep, args.out, args.device)
    elif args.cmd == "verify":
        verify_cell(args.out, args.report_sha256)
    elif args.cmd == "across":
        across_gate(args.root, args.hashes, tuple(args.reps))


if __name__ == "__main__":
    main()
