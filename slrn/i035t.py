"""I-035t: fixed-budget competence screen for U_a1 and D-best_s128 (docs/exp-i035t.md).

48 fits (2 arms x updates {10k, 40k} x lr {3e-4, 1e-3, 3e-3} x aux {none, d0} x 2 seeds), V_val
only. `project` uses the projection seed only; `run` marks the fit seeds DRAWN under a ledger lock
before the first fit; `verify` re-reads every artifact and replays training per cell.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import re
import time
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from slrn import ec7_models as mod
from slrn import ec7_preflight as pre
from slrn import ec7_run as ec7
from slrn import ec7s_run as s
from slrn import i035s_diag as dg

FIT_SEEDS = (891813, 891814)
SMOKE_SEED = 891818
PROJECT_SEED = 891820
READOUT_TAG = 9035
ARMS = ("U_a1", "D-best_s128")
UPDATES = (10000, 40000)
LRS = (3e-4, 1e-3, 3e-3)
AUX = ("none", "d0")
AUX_WEIGHT = 0.25
SCHEMA = "slrn.i035t.v1"
REPLAY_STEPS = 20


def setup(device: str) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    return {"num_threads": torch.get_num_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "tf32": bool(torch.backends.cuda.matmul.allow_tf32)}


def _entries() -> dict[str, dict[str, Any]]:
    return {e["slot"]: e for e in s.get_primary_128b_specs() if e["slot"] in ARMS}


def settings() -> list[tuple[str, int, float, str]]:
    return list(itertools.product(ARMS, UPDATES, LRS, AUX))


def cell_name(slot: str, steps: int, lr: float, aux: str, seed: int) -> str:
    return f"{slot}_u{steps // 1000}k_lr{lr:g}_{aux}_seed{seed}"


def refused_seeds() -> frozenset[int]:
    return frozenset(s.FORBIDDEN_FORMAL_SEEDS | s.SCREEN_SEED_SET
                     | frozenset(s.RETIRED_EXPOSED_SCREEN_SEEDS)
                     | {dg.DIAG_SEED, dg.SMOKE_DIAG_SEED, 891811})


# ------------------------------------------------- training (copy of train_ec7_arm + d0)

def state_digest(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_arm(entry: dict[str, Any], *, lr: float, seed: int, steps: int, aux: str,
              device: str = "cpu", batch_size: int = ec7.BATCH_SIZE,
              stop_after: int | None = None) -> tuple[mod.BaseEC7Arm, dict[str, Any]]:
    """`ec7_run.train_ec7_arm` for T2_SU2 with one optional term: aux d0 adds
    AUX_WEIGHT * _chordal_loss(decode(encode(q0)), q0) over every start of the step's batch."""
    if aux not in AUX:
        raise ValueError(f"unknown aux {aux}")
    arm, task = entry["arm"], s.TASK
    res = pre.compute_arm_resources(arm, s.CAP, task, entry["arch_id"], entry["spec"])
    if not res.within_cap:
        raise ValueError("over-cap model")
    dev = torch.device(device)
    model = mod.build_ec7_model(arm, task, entry["spec"], seed=seed).to(device)
    if mod.model_param_count(model) != res.param_count:
        raise RuntimeError("parameter count parity failure")
    if mod.model_storage_bytes(model) != res.model_bytes:
        raise RuntimeError("byte count parity failure")
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=ec7.WEIGHT_DECAY)
    if steps < ec7.TRAIN_STEPS_FULL:
        warmup = min(ec7.WARMUP_STEPS_FULL, max(1, steps // 50))
    else:
        warmup = ec7.WARMUP_STEPS_FULL
    task_salt = int.from_bytes(hashlib.sha256(task.encode("ascii")).digest()[:4], "little") % 10000
    model.train()
    t0 = perf_counter()
    meta: dict[str, Any] = {"nonfinite_train_loss": False, "nonfinite_params": False,
                            "nonfinite_step": None, "prefix_digest": None,
                            "prefix_steps": min(REPLAY_STEPS, steps)}
    final_main = final_aux = None
    completed = 0
    for step in range(1, (steps if stop_after is None else min(steps, stop_after)) + 1):
        mult = ec7._lr_multiplier(step, steps, warmup)
        for pg in opt.param_groups:
            pg["lr"] = float(lr) * mult
        step_rng = np.random.default_rng(int(seed) * 100003 + step * 997 + task_salt)
        groups = ec7._sample_train_batch_t2(step_rng, batch_size)
        opt.zero_grad(set_to_none=True)
        total_n = sum(g[0].shape[0] for g in groups)
        step_loss = torch.tensor(0.0, device=dev)
        bad = False
        for s0_np, ops_np, y_np in groups:
            pred = model(torch.from_numpy(s0_np).to(dev), torch.from_numpy(ops_np).to(dev))
            if not torch.isfinite(pred).all():
                bad = True
                break
            g_loss = ec7._chordal_loss(pred, torch.from_numpy(y_np).to(dev))
            step_loss = step_loss + g_loss * (float(s0_np.shape[0]) / float(total_n))
        aux_loss = None
        if not bad and aux == "d0":
            q0 = torch.from_numpy(np.concatenate([g[0] for g in groups])).to(dev)
            rec = model.decode_state(model.encode_init(q0))
            if not torch.isfinite(rec).all():
                bad = True
            else:
                aux_loss = ec7._chordal_loss(rec, q0)
                if not torch.isfinite(aux_loss):
                    bad = True
        main_val = step_loss
        if not bad and aux_loss is not None:
            step_loss = step_loss + AUX_WEIGHT * aux_loss
        if bad or not torch.isfinite(step_loss):
            meta.update(nonfinite_train_loss=True, nonfinite_step=step)
            break
        step_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), ec7.GRAD_CLIP)
        opt.step()
        completed = step
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            meta.update(nonfinite_params=True, nonfinite_step=step)
            break
        final_main = float(main_val.item())
        final_aux = None if aux_loss is None else float(aux_loss.item())
        if step == min(REPLAY_STEPS, steps):
            meta["prefix_digest"] = state_digest(model)
    model.eval()
    elapsed = perf_counter() - t0
    meta["final_state_digest"] = state_digest(model)
    meta.update({
        "arm": arm, "arch_id": entry["arch_id"], "lr": float(lr), "seed": int(seed),
        "steps": int(steps), "completed_steps": completed, "batch_size": int(batch_size),
        "aux": aux, "aux_weight": AUX_WEIGHT if aux == "d0" else 0.0, "warmup": warmup,
        "param_count": res.param_count, "model_bytes": res.model_bytes,
        "persistent_bits": res.persistent_bits,
        "final_main_loss": final_main, "final_aux_loss": final_aux,
        "nonfinite_detected": bool(meta["nonfinite_train_loss"] or meta["nonfinite_params"]),
        "elapsed_s": round(elapsed, 4), "ms_per_step": round(1000 * elapsed / max(completed, 1), 4),
    })
    return model, meta


# ---------------------------------------------------------------- evaluation

def readout_panel(seed: int, tag: int = READOUT_TAG) -> dict[str, np.ndarray]:
    """I-035s-d Q1/Q2 layouts from the registered stream default_rng([seed, 9035]), V_val only."""
    rng = np.random.default_rng([int(seed), int(tag)])
    q_start = pre.sample_haar_su2(rng, (dg.N_START,))
    v_suf, q_suf = pre.sample_t2_ops(rng, "val", (dg.N_SUF, 16))
    _, g = pre.sample_t2_ops(rng, "val", (dg.N_SUF,))
    _, h = pre.sample_t2_ops(rng, "val", (dg.N_SUF,))
    q2_start = pre.sample_haar_su2(rng, (dg.N_SUF,))
    v_suf2, q_suf2 = pre.sample_t2_ops(rng, "val", (dg.N_SUF, 16))
    return {"q_start": q_start, "v_suf": v_suf, "q_suf": q_suf, "g": g, "h": h,
            "q2_start": q2_start, "v_suf2": v_suf2, "q_suf2": q_suf2}


@torch.no_grad()
def readout(model: mod.BaseEC7Arm, panel: dict[str, np.ndarray], binary: bool) -> dict[str, Any]:
    q0 = panel["q2_start"]
    rec = model.decode_state(model.encode_init(torch.from_numpy(q0.astype(np.float32))))
    return {"d0_reconstruction": dg._task_err(q0, rec.double().numpy()),
            **dg.diagnose(model, panel, binary=binary)}


def evaluate_cell(model: mod.BaseEC7Arm, entry: dict[str, Any], seed: int,
                  panel: dict[str, np.ndarray], *, device: str, n_eval: int, n_v2: int
                  ) -> dict[str, Any]:
    ev, pack, ddiag = s._eval_one_model(model, entry, seed, device=device, n_eval=n_eval,
                                        n_v2_ctrl=n_v2)
    cpu = model.to("cpu")
    rmodel = s.PackedDiscreteRolloutWrapper(cpu) if entry["arm"] == "D-best" else cpu
    return {"eval": ev, "packing_verification": pack, "d_diagnostics": ddiag,
            "readout": readout(rmodel, panel, binary=entry["arm"] == "D-best")}


def _max_v2_zero_vec(ev: dict[str, Any]) -> float:
    zv = 0.0
    for key in ("v2_SU2", "v2_SO3"):
        for sub in s.V2_SUBSETS_T2:
            for k in s.V2_SUFFIX_DEPTHS:
                c = s._get_v2_cell(ev[key], sub, k)
                zv = max(zv, float(c.get("zero_vec_seq", 0.0)), float(c.get("zero_vec_comp", 0.0)))
    return zv


def fit_status(meta: dict[str, Any], ev: dict[str, Any] | None,
               ddiag: dict[str, Any] | None) -> dict[str, Any]:
    """Validity and competence for one fit (SU(2) primary; unrounded)."""
    reasons = []
    if meta.get("nonfinite_train_loss"):
        reasons.append("nonfinite_train_loss")
    if meta.get("nonfinite_params"):
        reasons.append("nonfinite_params")
    if meta.get("completed_steps") != meta.get("steps"):
        reasons.append("short_training")
    if ev is None:
        reasons.append("no_evaluation")
    elif ev.get("nonfinite_detected"):
        reasons.append("nonfinite_eval")
    if isinstance(ddiag, dict) and ddiag.get("nonfinite_detected"):
        reasons.append("nonfinite_d_diagnostics")
    if reasons:
        return {"valid": False, "reasons": reasons, "competent": False}
    d4 = {m: ev["grid"]["seen-op"]["d4"][m] for m in ("SU2", "SO3")}
    p95, zv = float(d4["SU2"]["p95_deg"]), float(d4["SU2"]["zero_vec_rate"])
    return {"valid": True, "reasons": [], "seen_d4_su2_p95": p95, "seen_d4_su2_zero_vec": zv,
            "seen_d4_so3_p95": float(d4["SO3"]["p95_deg"]),
            "max_v2_zero_vec_rate": _max_v2_zero_vec(ev),
            "competent": bool(p95 <= s.SEEN_D4_COMPETENCE_MAX_DEG and zv == 0.0)}


def grid_outcome(status: dict[str, dict[str, Any]], seeds: tuple[int, ...],
                 replay_ok: dict[str, bool]) -> dict[str, Any]:
    """Per arm: competent settings, NONE_COMPETENT_IN_GRID, or INCOMPLETE."""
    out: dict[str, Any] = {}
    for slot in ARMS:
        names = {(st, lr, aux): [cell_name(slot, st, lr, aux, sd) for sd in seeds]
                 for (sl, st, lr, aux) in settings() if sl == slot}
        bad = sorted(n for ns in names.values() for n in ns
                     if n not in status or not replay_ok.get(n, False)
                     or not status[n].get("valid", False))
        comp = [{"updates": st, "lr": lr, "aux": aux,
                 "max_seed_seen_d4_su2_p95": max(status[n]["seen_d4_su2_p95"] for n in ns)}
                for (st, lr, aux), ns in names.items()
                if all(n in status and n not in bad and status[n]["competent"] for n in ns)]
        if bad:  # never NONE; valid competent settings are still listed
            out[slot] = {"outcome": "INCOMPLETE", "competent": comp, "incomplete_cells": bad,
                         "reasons": {n: (status[n]["reasons"] if n in status else ["missing"])
                                     + ([] if replay_ok.get(n, False) else ["replay"])
                                     for n in bad}}
        elif not comp:
            out[slot] = {"outcome": "NONE_COMPETENT_IN_GRID", "competent": []}
        else:
            comp.sort(key=lambda r: (r["max_seed_seen_d4_su2_p95"], r["updates"], r["lr"],
                                     r["aux"] != "none"))
            out[slot] = {"outcome": "COMPETENT", "competent": comp, "selected": comp[0]}
    return out


# ---------------------------------------------------------------- ledger

def check_exposure(text: str, seeds: tuple[int, ...], log: Path) -> None:
    for sd in seeds:
        lines = [ln for ln in text.splitlines() if re.search(rf"\b{sd}\b", ln)]
        if not any(re.search(r"\bRESERVED\b", ln) for ln in lines):
            raise ValueError(f"seed {sd} is not reserved in {log}")
        if any(re.search(r"\bDRAWN\b", ln) for ln in lines):
            raise ValueError(f"seed {sd} was already drawn per {log}")


def mark_drawn(log: Path, seeds: tuple[int, ...], root: Path) -> None:
    with open(log, "r+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            check_exposure(fh.read(), seeds, log)
            root.mkdir(exist_ok=False)
            fh.seek(0, 2)
            stamp = time.strftime("%Y-%m-%d %H:%M")
            src = _sha(Path(__file__))[:16]
            for sd in seeds:
                fh.write(f"- {stamp} {sd} DRAWN once by slrn/i035t.py "
                         f"(source sha256 {src}) -> {root}\n")
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


REGISTRATION = Path(__file__).resolve().parents[1] / "docs/exp-i035t.md"
SOURCES = ("i035t.py", "ec7_run.py", "ec7s_run.py", "ec7_models.py", "ec7_preflight.py",
           "i035s_diag.py")


def source_hashes() -> dict[str, str]:
    return {f: _sha(Path(__file__).with_name(f)) for f in SOURCES}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _dump(obj: Any) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n").encode()


# ---------------------------------------------------------------- run / verify

def run(root: Path, *, device: str = "cpu", smoke: bool = False,
        exposure_log: Path | None = None) -> dict[str, Any]:
    det = setup(device)
    root = Path(root)
    seeds = (SMOKE_SEED,) if smoke else FIT_SEEDS
    if not smoke and set(seeds) & refused_seeds():
        raise ValueError("fit seed collides with a registered or used seed")
    if root.exists() or not root.parent.is_dir():
        raise ValueError(f"{root} exists or its parent is missing")
    if smoke:
        root.mkdir()
        steps_of = {10000: 6, 40000: 12}
        n_eval, n_v2 = s.SMOKE_N_EVAL, s.SMOKE_N_V2_CTRL
        bsz = s.SMOKE_BATCH_SIZE
    else:
        if exposure_log is None or not Path(exposure_log).is_file():
            raise ValueError("exposure log required")
        check_exposure(Path(exposure_log).read_text(), seeds, exposure_log)
        mark_drawn(Path(exposure_log), seeds, root)  # mkdir under the lock, before any draw
        steps_of = {u: u for u in UPDATES}
        n_eval, n_v2 = s.N_EVAL_FULL, s.N_V2_CTRL_FULL
        bsz = ec7.BATCH_SIZE
    entries = _entries()
    files: dict[str, str] = {}
    status: dict[str, dict[str, Any]] = {}
    for sd in seeds:
        panel = readout_panel(sd)
        for slot, st, lr, aux in settings():
            name = cell_name(slot, st, lr, aux, sd)
            model, meta = train_arm(entries[slot], lr=lr, seed=sd, steps=steps_of[st], aux=aux,
                                    device=device, batch_size=bsz)
            ck = root / f"{name}.pt"
            torch.save(model.state_dict(), ck)
            files[ck.name] = _sha(ck)
            res = None
            if not meta["nonfinite_detected"]:
                res = evaluate_cell(model, entries[slot], sd, panel, device=device,
                                    n_eval=n_eval, n_v2=n_v2)
            status[name] = fit_status(meta, res and res["eval"], res and res["d_diagnostics"])
            doc = {"schema": SCHEMA + ".cell", "slot": slot, "spec": entries[slot]["spec"],
                   "seed": sd, "updates": st, "lr": lr, "aux": aux, "train_meta": meta,
                   "ckpt_sha256": files[ck.name], "status": status[name], **(res or {})}
            cj = root / f"{name}.json"
            cj.write_bytes(_dump(doc))
            files[cj.name] = _sha(cj)
            print(f"{name} {status[name]}", flush=True)
    report = {"schema": SCHEMA, "mode": "smoke" if smoke else "formal", "smoke": smoke,
              "device": device, "seeds": list(seeds), "steps_of": {str(k): v for k, v in
                                                                    steps_of.items()},
              "batch_size": bsz, "n_eval": n_eval, "n_v2_ctrl": n_v2,
              "eval_split": s.EVAL_SPLIT, "source_sha256": source_hashes(),
              "registration_sha256": _sha(REGISTRATION), "determinism": det, "status": status}
    (root / "report.json").write_bytes(_dump(report))
    files["report.json"] = _sha(root / "report.json")
    (root / "manifest.json").write_bytes(_dump(files))
    return report


def expected_inventory(seeds: tuple[int, ...]) -> set[str]:
    names = {cell_name(sl, st, lr, aux, sd) for sd in seeds for sl, st, lr, aux in settings()}
    return {f"{n}{ext}" for n in names for ext in (".pt", ".json")} | {"report.json"}


def verify(root: Path, *, device: str = "cpu", smoke: bool = False) -> dict[str, Any]:
    """Every artifact against the manifest and the expected inventory; report mode, sources,
    registration, budgets, batch, eval sizes and split; per cell identity, spec, budget,
    checkpoint digest and guarded reload; re-evaluation of the saved checkpoint on the recorded
    device (eval, D diagnostics, CPU readout and status must match the saved cell); and a
    training-prefix replay compared with the digest recorded at that step during the run; the
    loaded weights must equal the final-state digest the run recorded (smoke: also the full
    replay). Missing files or an unexpected manifest inventory fail closed with an exception
    (no outcome; unlisted files on disk are not checked);
    cells that exist but are invalid or fail replay make the arm INCOMPLETE."""
    det = setup(device)
    root = Path(root)
    files = json.loads((root / "manifest.json").read_text())
    report = json.loads((root / "report.json").read_text())
    seeds = (SMOKE_SEED,) if smoke else FIT_SEEDS
    steps_of = {10000: 6, 40000: 12} if smoke else {u: u for u in UPDATES}
    bsz = s.SMOKE_BATCH_SIZE if smoke else ec7.BATCH_SIZE
    n_eval, n_v2 = (s.SMOKE_N_EVAL, s.SMOKE_N_V2_CTRL) if smoke else (s.N_EVAL_FULL,
                                                                        s.N_V2_CTRL_FULL)
    if set(files) != expected_inventory(seeds):
        raise ValueError("unexpected inventory")
    for name, h in files.items():
        if _sha(root / name) != h:
            raise ValueError(f"hash mismatch {name}")
    expect = {"mode": "smoke" if smoke else "formal", "smoke": smoke, "device": device,
              "seeds": list(seeds), "steps_of": {str(k): v for k, v in steps_of.items()},
              "batch_size": bsz, "n_eval": n_eval, "n_v2_ctrl": n_v2,
              "eval_split": s.EVAL_SPLIT, "source_sha256": source_hashes(),
              "registration_sha256": _sha(REGISTRATION), "determinism": det}
    for k, v in expect.items():
        if report.get(k) != v:
            raise ValueError(f"report field {k} mismatch")
    entries = _entries()
    replay_ok: dict[str, bool] = {}
    status: dict[str, dict[str, Any]] = {}
    for sd in seeds:
        panel = readout_panel(sd)
        for slot, st, lr, aux in settings():
            name = cell_name(slot, st, lr, aux, sd)
            doc = json.loads((root / f"{name}.json").read_text())
            e = entries[slot]
            tm = doc["train_meta"]
            exp_tm = {"arm": e["arm"], "arch_id": e["arch_id"], "lr": float(lr), "seed": sd,
                      "steps": steps_of[st], "batch_size": bsz, "aux": aux,
                      "aux_weight": AUX_WEIGHT if aux == "d0" else 0.0,
                      "warmup": (ec7.WARMUP_STEPS_FULL if steps_of[st] >= ec7.TRAIN_STEPS_FULL
                                 else min(ec7.WARMUP_STEPS_FULL, max(1, steps_of[st] // 50))),
                      "prefix_steps": min(REPLAY_STEPS, steps_of[st])}
            if ((doc["slot"], doc["seed"], doc["updates"], doc["lr"], doc["aux"], doc["spec"])
                    != (slot, sd, st, lr, aux, e["spec"])
                    or any(tm.get(k) != v for k, v in exp_tm.items())
                    or doc["ckpt_sha256"] != files[f"{name}.pt"]):
                raise ValueError(f"{name}: cell identity, budget or digest mismatch")
            if doc["status"] != fit_status(tm, doc.get("eval"), doc.get("d_diagnostics")) \
                    or report["status"].get(name) != doc["status"]:
                raise ValueError(f"{name}: status does not follow from the saved evaluation")
            saved = s._load_and_check_ckpt_i035s(
                root / f"{name}.pt", e["arm"], e["arch_id"], e["spec"], device, init_seed=sd,
                expect_nonfinite_params=bool(tm["nonfinite_params"]))
            ok = state_digest(saved) == tm.get("final_state_digest")
            if ok and doc["status"]["valid"]:
                res = evaluate_cell(saved, e, sd, panel, device=device, n_eval=n_eval,
                                    n_v2=n_v2)
                ok = all(json.loads(_dump(res[k])) == doc[k] for k in res)
            _, rm = train_arm(e, lr=lr, seed=sd, steps=exp_tm["steps"], aux=aux, device=device,
                              batch_size=bsz,
                              stop_after=None if smoke else exp_tm["prefix_steps"])
            ok = ok and tm["prefix_digest"] is not None and rm["prefix_digest"] == tm[
                "prefix_digest"]
            if smoke:  # full schedule replayed: the final state must equal the saved weights
                ok = ok and rm["final_state_digest"] == tm["final_state_digest"]
            replay_ok[name] = bool(ok)
            status[name] = doc["status"]
    return {"mode": expect["mode"], "replay_ok": replay_ok,
            "outcome": grid_outcome(status, seeds, replay_ok)}


def project(device: str = "cpu", steps: int = 200) -> dict[str, Any]:
    """Time `steps` updates per arm (aux none and d0) and one evaluation, projection seed only.
    Setup, I/O and verification are extra."""
    det = setup(device)
    entries = _entries()
    out: dict[str, Any] = {"seed": PROJECT_SEED, "device": device, "determinism": det, "arms": {}}
    total_min = 0.0
    panel = readout_panel(PROJECT_SEED)
    for slot in ARMS:
        row = {}
        for aux in AUX:
            _, meta = train_arm(entries[slot], lr=1e-3, seed=PROJECT_SEED, steps=steps, aux=aux,
                                device=device)
            row[aux] = meta["ms_per_step"]
        model, _ = train_arm(entries[slot], lr=1e-3, seed=PROJECT_SEED, steps=2, aux="none",
                             device=device)
        t0 = perf_counter()
        evaluate_cell(model, entries[slot], PROJECT_SEED, panel, device=device,
                      n_eval=s.N_EVAL_FULL, n_v2=s.N_V2_CTRL_FULL)
        row["eval_s"] = perf_counter() - t0
        per_seed_updates = sum(UPDATES) * len(LRS)  # per aux
        mins = sum(per_seed_updates * row[a] for a in AUX) / 1000 / 60 * len(FIT_SEEDS)
        mins += row["eval_s"] * len(UPDATES) * len(LRS) * len(AUX) * len(FIT_SEEDS) / 60
        row["projected_min"] = mins
        total_min += mins
        out["arms"][slot] = row
    out["projected_total_min"] = total_min
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("run", "verify", "project"))
    ap.add_argument("--root", type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--exposure-log", type=Path)
    a = ap.parse_args()
    if a.command == "project":
        print(json.dumps(project(a.device)))
    elif a.command == "run":
        r = run(a.root, device=a.device, smoke=a.smoke, exposure_log=a.exposure_log)
        print(json.dumps({"cells": len(r["status"])}))
    else:
        v = verify(a.root, device=a.device, smoke=a.smoke)
        print(json.dumps({"mode": v["mode"], "outcome": v["outcome"],
                          "replay_ok": sum(v["replay_ok"].values())}))


if __name__ == "__main__":
    main()
