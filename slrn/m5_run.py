"""M5 exploratory runner: PR #124 lane comparisons + unbounded integer counter + verification."""

import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from data.c3 import LENGTHS, LONG
from data.m5_counter import DEC, INC, make_eval_panels, make_train_batches, peak_abs_depth
from eval import dihedral, lanes

from . import lanes_run
from .c3_fit import batch, learning_rate, optimizer
from .c3_run import manifest
from .iterations_run import ROOT, configure
from .lanes import FIRST
from .lanes_fit import fit as fit_baseline
from .m5 import (
    M5_ARMS,
    CounterModel,
    LaneModel,
    census,
    operator_geometry,
    rollout_diagnostics,
)
from .track_b_run import sha, state, sync, write

LANE_ARMS = (*FIRST, *M5_ARMS)
CANDIDATE_ARMS = ("Sp4x3", "Leapfrog", "Diss4x3")
PIN_FILES = (
    "slrn/m5.py",
    "slrn/m5_run.py",
    "data/m5_counter.py",
    "tests/test_m5.py",
    "docs/track-b-m5-symplectic.md",
    "docs/track-b-m5-run.md",
)


def source_pin():
    hashes = {rel: sha(ROOT / rel) for rel in PIN_FILES}
    payload = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest(), hashes


def contrast(a, b, rng, draws):
    delta = a.astype(np.int8) - b.astype(np.int8)
    n = len(delta)
    samples = []
    for i in range(0, draws, 100):
        idx = rng.integers(n, size=(min(100, draws - i), n))
        samples.append(delta[idx].sum(-1))
    low, high = np.percentile(np.concatenate(samples), [2.5, 97.5], method="linear")
    return {
        "gap_pp": float(100 * delta.sum() / n),
        "lo_pp": float(100 * low / n),
        "hi_pp": float(100 * high / n),
        "counts": {f"{x}{y}": int(((a == x) & (b == y)).sum()) for x in range(2) for y in range(2)},
        "n": n,
    }


def decision(arm, group, cyclic, lo, violation, *, diverged=False):
    if diverged:
        return "diverged"
    if violation:
        return "review_commuting_pair"
    if not cyclic["C"]:
        return "diagnose_positive_control"
    if not (cyclic["SO4x3"] and cyclic[arm]):
        return "inconclusive_control"
    if not group["SO4x3"]:
        return "inconclusive_reference"
    if not group[arm] or lo <= -1.0:
        return "retention_miss"
    return "retained"


def _safe_predict_lane(model, panels, device):
    """Evaluate logits without crashing if a non-compact arm overflows at long L."""
    out = {}
    model = model.to(device).eval()
    with torch.no_grad():
        for n, panel in panels.items():
            x = torch.as_tensor(panel["x"], dtype=torch.long, device=device)
            chunks = [model(piece).cpu().numpy() for piece in x.split(192)]
            out[str(n)] = np.concatenate(chunks, axis=0)
    return out


def _score_lane_all(raw, test, book, plan, *, diverged=None):
    """Score all lane arms, treating any non-finite logit row cleanly as a miss."""
    diverged = diverged or {}
    # Clean non-finite logits to uniform NaN-free misses for eval.lanes.summarize,
    # while recording exact nonfinite row counts separately.
    clean_raw = {}
    nonfinite = {}
    for name, panels in raw.items():
        clean_raw[name] = {}
        nonfinite[name] = {}
        for L_str, arr in panels.items():
            bad = ~np.isfinite(arr).all(axis=1)
            nonfinite[name][L_str] = int(bad.sum())
            if bad.any():
                fixed = arr.copy()
                # Equal logits produce a tie -> strict miss under eval.dihedral.score.
                fixed[bad] = 0.0
                clean_raw[name][L_str] = fixed
            else:
                clean_raw[name][L_str] = arr

    rows, hits = lanes.summarize(clean_raw, test, book, plan)

    def passed(law):
        return {
            arm: dihedral.reaches(
                {n: rows[f"{arm}-{law}"][str(n)] for n in LENGTHS + LONG[:-1]},
                99,
                group=law == "group",
            )
            for arm in LANE_ARMS
        }

    group, cyclic = passed("group"), passed("cyclic")
    violation = any(hits["C-group", n].any() for n in test)
    contrasts = {}
    verdicts = {}
    for idx, arm in enumerate(CANDIDATE_ARMS):
        rng = np.random.default_rng(plan["seed"] + 5 + idx)
        gaps = {
            str(n): contrast(hits[f"{arm}-group", n], hits["SO4x3-group", n], rng, plan["draws"])
            for n in LENGTHS + LONG
        }
        contrasts[arm] = gaps
        verdicts[arm] = decision(
            arm, group, cyclic, gaps["256"]["lo_pp"], violation, diverged=bool(diverged.get(arm))
        )
    return {
        "scores": rows,
        "nonfinite_rows": nonfinite,
        "group": group,
        "cyclic": cyclic,
        "contrasts": contrasts,
        "verdicts": verdicts,
    }


def _train_m5_lane(arm, plan, train, law, save):
    device = plan["device"]
    model = LaneModel(arm, plan).to(device)
    name = f"{arm}-{law}"
    save(name + "-initial", state(model))
    opt = optimizer(model)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    trace = []
    diverged = False
    sync(device)
    start = perf_counter()
    for i, block in enumerate(train):
        opt.param_groups[0]["lr"] = learning_rate(i, len(train))
        x, y = batch(block, law, device)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
        if not torch.isfinite(norm):
            diverged = True
            break
        opt.step()
        trace.append(torch.stack([loss.detach(), norm.detach()]))
    sync(device)
    elapsed = perf_counter() - start
    trace_np = (
        torch.stack(trace).cpu().numpy() if trace else np.zeros((0, 2), dtype=np.float32)
    )
    save(name + "-training", {"trace": trace_np}, allow_nonfinite=diverged)
    save(name + "-final", state(model), allow_nonfinite=diverged)
    return {
        "fit_s": elapsed,
        "steps_completed": len(trace),
        "diverged": diverged,
        "loss": float(trace_np[-1, 0]) if len(trace_np) and math.isfinite(trace_np[-1, 0]) else None,
        "scale": model.scale,
        "geometry": operator_geometry(model.core) if not diverged else None,
        "params": sum(p.numel() for p in model.parameters()),
        "peak_bytes": int(torch.cuda.max_memory_allocated()) if device == "cuda" else None,
    }


def run_lane_cell(out, plan):
    data = lanes_run.streams(plan)
    book, train, diag, test = data
    write(out / "streams.json", manifest(data))
    fits = {}

    def save(name, arrays, *, allow_nonfinite=False):
        if not allow_nonfinite and not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError("nonfinite " + name)
        np.savez(out / (name + ".npz"), **arrays)

    def evaluate(arms, phase, panels):
        raw = {}
        for arm in arms:
            for law in plan["laws"]:
                name = f"{arm}-{law}"
                if name not in fits:
                    if arm in M5_ARMS:
                        fits[name] = _train_m5_lane(arm, plan, train, law, save)
                    else:
                        fits[name] = fit_baseline(
                            arm, law, train, plan, save, lambda *a, **kw: None
                        )
                if arm in M5_ARMS:
                    model = LaneModel(arm, plan)
                else:
                    model = lanes_run.build(arm, plan)
                with np.load(out / (name + "-final.npz")) as weights:
                    model.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()})
                fits[name]["params"] = sum(p.numel() for p in model.parameters())
                raw[name] = _safe_predict_lane(model, panels, plan["device"])
                save(name + "-" + phase, raw[name], allow_nonfinite=(arm in CANDIDATE_ARMS))
                if phase == "test" and arm in M5_ARMS:
                    fits[name]["rollout"] = {
                        str(L): rollout_diagnostics(model.core, model.start, panels[L]["x"])
                        for L in plan["lengths"]
                    }
        return raw

    check = lanes.diagnostic(evaluate(FIRST, "diag", diag), diag, book, plan)
    result = {"diagnostic": check, "fits": fits, "verdict": check["gate"]}
    if check["gate"] == "expand" or plan["mode"] == "smoke":
        raw_test = evaluate(LANE_ARMS, "test", test)
        div_map = {
            arm: any(fits[f"{arm}-{law}"].get("diverged", False) for law in plan["laws"])
            for arm in CANDIDATE_ARMS
        }
        scored = _score_lane_all(raw_test, test, book, plan, diverged=div_map)
        result.update(scored)
        result["verdict"] = "evaluated"
    return result


def _safe_float(v):
    f = float(v)
    return f if math.isfinite(f) else None


@torch.no_grad()
def _eval_counter_model(model, panels, pure, device):
    model_dev = model.to(device).eval()
    panel_metrics = {}
    for name, panel in panels.items():
        x = torch.as_tensor(panel["x"], dtype=torch.long, device=device)
        y = panel["y"].astype(np.float64)
        preds = []
        norms = []
        for piece in x.split(192):
            h = model_dev.endpoint(piece)
            norms.append(h.norm(dim=-1).cpu().numpy())
            preds.append(model_dev.head(h).squeeze(-1).cpu().numpy())
        yhat = np.concatenate(preds, axis=0).astype(np.float64)
        hnorm = np.concatenate(norms, axis=0).astype(np.float64)
        peaks = peak_abs_depth(panel["x"])
        fin = np.isfinite(yhat) & np.isfinite(hnorm)
        n_bad = int((~fin).sum())
        n_fin = int(fin.sum())
        if fin.any():
            err = np.abs(yhat[fin] - y[fin])
            exact_hits = int((np.rint(yhat[fin]) == y[fin]).sum())
            mae = _safe_float(err.mean())
            nonzero = y[fin] != 0
            if nonzero.any():
                # Score zero predictions explicitly as a sign miss (np.sign(0.0) == 0 != +-1).
                sign_hits = np.sign(yhat[fin][nonzero]) == np.sign(y[fin][nonzero])
                sign_acc = _safe_float(sign_hits.mean())
                zero_pred_nonzero = int((yhat[fin][nonzero] == 0.0).sum())
            else:
                sign_acc = None
                zero_pred_nonzero = 0
            abs_d = np.abs(y[fin])
            if abs_d.std() > 1e-12 and hnorm[fin].std() > 1e-12:
                corr = _safe_float(np.corrcoef(abs_d, hnorm[fin])[0, 1])
                slope = _safe_float(
                    np.cov(abs_d, hnorm[fin], ddof=0)[0, 1] / max(float(abs_d.var()), 1e-12)
                )
            else:
                corr, slope = None, None
            max_norm = _safe_float(hnorm[fin].max())
        else:
            exact_hits, mae, sign_acc, zero_pred_nonzero, corr, slope, max_norm = (
                0,
                None,
                None,
                0,
                None,
                None,
                None,
            )

        panel_metrics[name] = {
            "n": len(y),
            "finite_n": n_fin,
            "finite_coverage": float(n_fin / len(y)),
            "nonfinite": n_bad,
            "peak_abs_depth_max": int(peaks.max()),
            "peak_abs_depth_median": float(np.median(peaks)),
            "rounded_exact": float(exact_hits / len(y)),
            "rounded_hits": exact_hits,
            "mae_finite": mae,
            "sign_acc_finite": sign_acc,
            "zero_pred_on_nonzero": zero_pred_nonzero,
            "max_norm": max_norm,
            "norm_depth_corr": corr,
            "norm_depth_slope": slope,
            "rollout": rollout_diagnostics(model.core, model.start, panel["x"], max_n=64),
        }

    # Pure runs (inc^L and dec^L) + composed inc/dec inverse error.
    pure_metrics = {}
    for L_str, panel in pure.items():
        x = torch.as_tensor(panel["x"], dtype=torch.long, device=device)
        y = panel["y"].astype(np.float64)
        h = model_dev.endpoint(x)
        yhat = model_dev.head(h).squeeze(-1).cpu().numpy().astype(np.float64)
        hnorm = h.norm(dim=-1).cpu().numpy().astype(np.float64)
        pure_metrics[L_str] = {
            "inc_pred": _safe_float(yhat[0]),
            "dec_pred": _safe_float(yhat[1]),
            "target_abs": int(y[0]),
            "inc_norm": _safe_float(hnorm[0]),
            "dec_norm": _safe_float(hnorm[1]),
            "rollout": rollout_diagnostics(model.core, model.start, panel["x"], max_n=2),
        }

    # Composed inc/dec inverse error on CPU FP64 from start state (and operator matrix if linear).
    core64 = CounterModel(model.arm, seed=1).double()
    core64.core.raw.data.copy_(model.core.raw.detach().cpu().double())
    h0 = core64.start.unsqueeze(0)
    pair_ab = torch.tensor([[INC, DEC]], dtype=torch.long)
    pair_ba = torch.tensor([[DEC, INC]], dtype=torch.long)
    err_inc_dec = _safe_float((core64.core.rollout(h0, pair_ab) - h0).flatten().norm())
    err_dec_inc = _safe_float((core64.core.rollout(h0, pair_ba) - h0).flatten().norm())
    inc_dec_info = {"state_err_inc_dec": err_inc_dec, "state_err_dec_inc": err_dec_inc}
    if model.arm != "Leapfrog":
        ops = core64.core.transitions()
        eye4 = torch.eye(4, dtype=torch.float64)
        inc_dec_info["op_err_dec_inc"] = _safe_float((ops[DEC] @ ops[INC] - eye4).square().mean().sqrt())
        inc_dec_info["op_err_inc_dec"] = _safe_float((ops[INC] @ ops[DEC] - eye4).square().mean().sqrt())

    return {
        "panels": panel_metrics,
        "pure_runs": pure_metrics,
        "inc_dec_inverse": inc_dec_info,
    }


def counter_protocol(rep, device):
    if rep is None:
        return {
            "mode": "smoke",
            "rep": None,
            "seed": 845100,
            "steps": 40,
            "batch_size": 32,
            "eval_count": 32,
            "device": device,
        }
    return {
        "mode": "screen",
        "rep": rep,
        "seed": 845200 + 100 * rep,
        "steps": 3000,
        "batch_size": 192,
        "eval_count": 256,
        "device": device,
    }


def run_counter_cell(out, plan):
    device = plan["device"]
    seed = plan["seed"]
    train = make_train_batches(seed + 11, plan["steps"], plan["batch_size"])
    panels, pure = make_eval_panels(seed + 29, plan["eval_count"])
    write(
        out / "data_manifest.json",
        {
            "train_steps": len(train),
            "train_batch_size": plan["batch_size"],
            "panels": {k: {"n": int(len(v["y"])), "L": int(v["x"].shape[1])} for k, v in panels.items()},
            "pure_lengths": sorted(int(k) for k in pure),
        },
    )
    fits = {}
    for arm in M5_ARMS:
        model = CounterModel(arm, seed + 1).to(device)
        np.savez(out / f"{arm}-initial.npz", **state(model))
        opt = optimizer(model)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        trace = []
        diverged = False
        sync(device)
        t0 = perf_counter()
        for i, blk in enumerate(train):
            opt.param_groups[0]["lr"] = learning_rate(i, len(train))
            x = torch.as_tensor(blk["x"], dtype=torch.long, device=device)
            y = torch.as_tensor(blk["y"], dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            pred = model(x)
            loss = F.mse_loss(pred, y)
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            if not torch.isfinite(norm):
                diverged = True
                break
            opt.step()
            trace.append(torch.stack([loss.detach(), norm.detach()]))
        sync(device)
        elapsed = perf_counter() - t0
        trace_np = (
            torch.stack(trace).cpu().numpy() if trace else np.zeros((0, 2), dtype=np.float32)
        )
        np.savez(out / f"{arm}-training.npz", trace=trace_np)
        np.savez(out / f"{arm}-final.npz", **state(model))
        ev = _eval_counter_model(model, panels, pure, device)
        fits[arm] = {
            "fit_s": elapsed,
            "steps_completed": len(trace),
            "diverged": diverged,
            "final_mse": _safe_float(trace_np[-1, 0]) if len(trace_np) else None,
            "scale": model.scale,
            "params": sum(p.numel() for p in model.parameters()),
            "peak_bytes": int(torch.cuda.max_memory_allocated()) if device == "cuda" else None,
            "geometry": operator_geometry(model.core) if not diverged else None,
            **ev,
        }
    return {"fits": fits, "verdict": "counter_evaluated"}


def run(task, out, rep, device):
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("output must be outside source tree")
    configure(device)
    out.mkdir(parents=True, exist_ok=False)
    pin, pin_files = source_pin()
    cfg = {
        "source_pin": pin,
        "source_files": pin_files,
        "base": lanes_run.pin(),
        "exploratory": True,
        "task": task,
        "rep": rep,
        "device": device,
        "op_cost": census(3 if task == "counter" else 6),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "cpu",
    }
    if task == "counter":
        plan = counter_protocol(rep, device)
        cfg["plan"] = plan
        write(out / "plan.json", cfg)
        result = run_counter_cell(out, plan)
    else:
        plan = lanes_run.protocol("screen" if rep else "smoke", task, rep)
        plan["device"] = device
        cfg["plan"] = plan
        write(out / "plan.json", cfg)
        result = run_lane_cell(out, plan)
    if source_pin()[0] != pin or cfg["base"] != lanes_run.pin():
        raise ValueError("source changed")
    result["source_pin"] = pin
    result["task"] = task
    result["rep"] = rep
    result["files"] = {str(f.relative_to(out)): sha(f) for f in sorted(out.rglob("*")) if f.is_file()}
    write(out / "report.json", result)
    return {
        "task": task,
        "rep": rep,
        "verdict": result["verdict"] if rep else "smoke",
        "sha256": sha(out / "report.json"),
    }


def verify(out_dir, expected_sha):
    out = Path(out_dir)
    rep_path = out / "report.json"
    if sha(rep_path) != expected_sha:
        raise ValueError("report seal mismatch")
    rep = json.loads(rep_path.read_text())
    actual = {
        str(f.relative_to(out)): sha(f)
        for f in sorted(out.rglob("*"))
        if f.is_file() and f != rep_path
    }
    if actual != rep.get("files"):
        raise ValueError("file seal mismatch")
    cfg = json.loads((out / "plan.json").read_text())
    pin, _ = source_pin()
    if (
        rep.get("source_pin") != pin
        or cfg.get("source_pin") != pin
        or cfg.get("base") != lanes_run.pin()
    ):
        raise ValueError("source or base pin mismatch")
    return {
        "seals_valid": True,
        "task": rep["task"],
        "rep": rep["rep"],
        "verdict": rep["verdict"],
        "source_pin": pin,
    }


def across(paths):
    per_arm = {arm: {} for arm in CANDIDATE_ARMS}
    for path in paths:
        cfg = json.loads((path / "plan.json").read_text())
        rep = json.loads((path / "report.json").read_text())
        task, rep_i = cfg["task"], cfg["rep"]
        if (
            cfg["source_pin"] != source_pin()[0]
            or cfg["base"] != lanes_run.pin()
            or cfg["plan"] != lanes_run.protocol("screen", task, rep_i)
        ):
            raise ValueError("screen protocol mismatch")
        verify(path, sha(path / "report.json"))
        for arm in CANDIDATE_ARMS:
            per_arm[arm][task, rep_i] = (
                rep["verdicts"][arm] if "verdicts" in rep else rep["verdict"]
            )
    return {arm: lanes.across(cells) for arm, cells in per_arm.items()}


def replay_rev(out_dir, lane_dirs):
    """Replay exact rollout norm and FP32/FP64 reversibility from saved M5 lane checkpoints.

    Authenticates each input directory's report.json seals, regenerates exact test panels via
    lanes_run.streams(plan), checks streams.json manifest, and replays rollout_diagnostics on
    all saved M5 arms without retraining.
    """
    out = Path(out_dir)
    if out.resolve().is_relative_to(ROOT) or any(
        out.resolve().is_relative_to(Path(d).resolve()) for d in lane_dirs
    ):
        raise ValueError("output must be outside source and input directories")
    configure("cpu")
    out.mkdir(parents=True, exist_ok=False)
    pin, pin_files = source_pin()
    cells = {}
    for raw_dir in lane_dirs:
        d = Path(raw_dir)
        rep_path = d / "report.json"
        rep_sha = sha(rep_path)
        rep = json.loads(rep_path.read_text())
        cfg = json.loads((d / "plan.json").read_text())
        if cfg["base"] != lanes_run.pin():
            raise ValueError(f"base pin mismatch in {d}")
        plan = cfg["plan"]
        for req_name in ("plan.json", "streams.json"):
            if rep["files"].get(req_name) != sha(d / req_name):
                raise ValueError(f"input seal mismatch: {d / req_name}")
        data = lanes_run.streams(plan)
        if manifest(data) != json.loads((d / "streams.json").read_text()):
            raise ValueError(f"stream manifest drift in {d}")
        test = data[3]
        key = f"{cfg['task']}-{cfg['rep'] or 'smoke'}"
        if key in cells:
            raise ValueError(f"duplicate lane cell: {key}")
        replayed = {}
        weight_seals = {}
        for arm in M5_ARMS:
            for law in plan["laws"]:
                name = f"{arm}-{law}"
                wf = f"{name}-final.npz"
                wp = d / wf
                if not wp.is_file():
                    continue
                if rep["files"].get(wf) != sha(wp):
                    raise ValueError(f"weight seal mismatch: {wp}")
                weight_seals[wf] = rep["files"][wf]
                model = LaneModel(arm, plan)
                with np.load(wp) as weights:
                    model.load_state_dict({k: torch.from_numpy(a) for k, a in weights.items()})
                replayed[name] = {
                    str(L): rollout_diagnostics(model.core, model.start, test[L]["x"])
                    for L in plan["lengths"]
                }
        cells[key] = {
            "input_dir": str(d),
            "input_report_sha256": rep_sha,
            "input_source_pin": rep.get("source_pin"),
            "task": cfg["task"],
            "rep": cfg["rep"],
            "weight_seals": weight_seals,
            "rollout": replayed,
        }
    result = {
        "task": "replay-rev",
        "source_pin": pin,
        "source_files": pin_files,
        "base": lanes_run.pin(),
        "cells": cells,
    }
    write(out / "report.json", result)
    return {
        "task": "replay-rev",
        "source_pin": pin,
        "cells": sorted(cells),
        "sha256": sha(out / "report.json"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    subs.add_parser("pin")
    csub = subs.add_parser("census")
    csub.add_argument("--n-ops", type=int, default=6)
    vsub = subs.add_parser("verify")
    vsub.add_argument("--out", type=Path, required=True)
    vsub.add_argument("--report-sha256", required=True)
    asub = subs.add_parser("across")
    asub.add_argument("dirs", nargs=4, type=Path)
    rsub = subs.add_parser("replay-rev")
    rsub.add_argument("out", type=Path)
    rsub.add_argument("dirs", nargs="+", type=Path)
    for task in ("D4", "S3", "counter"):
        tsub = subs.add_parser(task)
        tsub.add_argument("out", type=Path)
        tsub.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        tsub.add_argument("--rep", type=int, choices=(1, 2))
    args = p.parse_args()
    if args.cmd == "pin":
        print(source_pin()[0])
    elif args.cmd == "census":
        print(json.dumps(census(args.n_ops), sort_keys=True, indent=2))
    elif args.cmd == "verify":
        print(json.dumps(verify(args.out, args.report_sha256), sort_keys=True))
    elif args.cmd == "across":
        print(json.dumps(across(args.dirs), sort_keys=True, indent=2))
    elif args.cmd == "replay-rev":
        print(json.dumps(replay_rev(args.out, args.dirs), sort_keys=True))
    else:
        print(json.dumps(run(args.cmd, args.out, args.rep, args.device), sort_keys=True))


if __name__ == "__main__":
    main()
