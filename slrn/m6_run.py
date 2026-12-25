"""One sealed M6 task, dimension, curvature magnitude and seed."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from data.m6 import brackets, flat
from data.m6_tree import N, trees
from slrn.c3_fit import learning_rate, optimizer, update
from slrn.iterations_run import ROOT, configure
from slrn.lanes_run import protocol
from slrn.m6 import ARMS, DIMS, Core
from slrn.m6_eval import contrasts, costs, evaluate, stats
from slrn.track_b_run import load, sha, state, sync, write

TASKS = ("bracket", "flat", "lca", "ancestor")
FILES = (
    "data/m6.py",
    "data/m6_tree.py",
    "data/dihedral.py",
    "data/c3.py",
    "slrn/c3_fit.py",
    "slrn/c3.py",
    "slrn/lanes_run.py",
    "slrn/iterations_run.py",
    "slrn/track_b_run.py",
    "slrn/m6.py",
    "slrn/m6_eval.py",
    "slrn/m6_run.py",
)


def plan_for(task, law, rep, dim, c, device, full):
    smoke = rep is None
    if task not in TASKS or dim not in DIMS or c not in (0.1, 1.0, 10.0):
        raise ValueError("configuration")
    if task in ("lca", "ancestor"):
        if law is not None:
            raise ValueError("no group on trees")
        tokens, classes = N + 1, N if task == "lca" else 2
        seed = 861100 if smoke else 861200 + rep * 100
    else:
        if law not in ("D4", "S3"):
            raise ValueError("require D4 or S3")
        p = protocol("smoke" if smoke else "screen", law, rep)
        tokens, classes = (6 if task == "flat" else 8), p["classes"]
        seed = p["seed"] + (0 if task == "flat" else 12000)
    if (rep is not None and rep not in (1, 2)) or device not in ("cpu", "cuda"):
        raise ValueError("seed/device")
    arms = [k for k in ARMS if k != "mixed" or dim >= 8]
    if full:
        arms.append("EUfull")
    return {
        "task": task,
        "law": law,
        "rep": rep,
        "dim": dim,
        "c": c,
        "device": device,
        "full": full,
        "tokens": tokens,
        "classes": classes,
        "seed": seed,
        "arms": arms,
        "smoke": smoke,
        "source": {f: sha(ROOT / f) for f in FILES},
        "exploratory": True,
    }


def streams(p):
    if p["task"] == "flat":
        return flat("smoke" if p["smoke"] else "screen", p["law"], p["rep"])
    if p["task"] == "bracket":
        return brackets(p["law"], p["seed"], p["smoke"])
    return trees(p["task"], p["seed"], p["smoke"])


def fingerprint(batches):
    h = hashlib.sha256()
    for x, y in batches:
        h.update(np.array(x.shape, dtype="<i8").tobytes())
        h.update(x.tobytes())
        h.update(y.astype("<i8").tobytes())
    return h.hexdigest()


def fit(p, arm, train, out):
    device = p["device"]
    model = Core(arm, p["dim"], p["tokens"], p["classes"], p["seed"], p["c"]).to(device)
    opt = optimizer(model)
    history = []
    sync(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for i, b in enumerate(train):
        x, y = (torch.as_tensor(a, dtype=torch.long, device=device) for a in b)
        opt.param_groups[0]["lr"] = learning_rate(i, len(train))
        if i == 0:
            work = costs(model, x)
            with FlopCounterMode(display=False) as counter:
                rec = update(model, opt, x, y)
            work.update(first_train_flops=counter.get_total_flops(), first_shape=list(x.shape))
        else:
            rec = update(model, opt, x, y)
        history.append(rec)
        if not rec.isfinite().all():
            break
    sync(device)
    trace = torch.stack(history).cpu().numpy()
    weights = state(model)
    failed = not (np.isfinite(trace).all() and all(np.isfinite(v).all() for v in weights.values()))
    np.savez(out / f"{arm}.npz", history=trace, **weights)
    info = {
        "work": work,
        "steps": len(trace),
        "failed": failed,
        "scale": model.scale,
        "train_s": perf_counter() - start,
        "peak_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "max_grad": None if failed else float(trace[:, 1].max()),
        "loss": None if failed else float(trace[-1, 0]),
    }
    return model, info


def run(out, p):
    if out.resolve().is_relative_to(ROOT):
        raise ValueError("external output required")
    configure(p["device"])
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", p)
    train, panels = streams(p)
    archive = {name + "_y": b.y for name, b in panels.items()}
    report = {
        "train": fingerprint(train),
        "test": fingerprint(panels.values()),
        "steps": len(train),
        "fits": {},
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "hardware": torch.cuda.get_device_name() if p["device"] == "cuda" else "cpu",
    }
    completed = []
    for arm in p["arms"]:
        model, fit_info = fit(p, arm, train, out)
        report["fits"][arm] = fit_info
        if not fit_info["failed"]:
            completed.append(arm)
            start = perf_counter()
            fit_info["panels"] = evaluate(model, panels, archive)
            fit_info["evaluation_s"] = perf_counter() - start
        print(arm, fit_info["steps"], fit_info["failed"], flush=True)
    if p["task"] in ("lca", "ancestor"):
        for name, b in panels.items():
            ref = name.split("b")[0] + "b2"
            if not all(np.array_equal(v, w) for v, w in zip(b, panels[ref], strict=True)):
                raise ValueError("unexpected path dependence on off-path fanout")
    report["paired"] = contrasts(archive, completed, panels, p["seed"])
    np.savez_compressed(out / "results.npz", **archive)
    if p["source"] != {f: sha(ROOT / f) for f in FILES}:
        raise ValueError("source changed")
    report["files"] = {f.name: sha(f) for f in out.iterdir()}
    write(out / "report.json", report)
    print("report", sha(out / "report.json"))


def verify(out, expected):
    if sha(out / "report.json") != expected:
        raise ValueError("report hash")
    report = json.loads((out / "report.json").read_text())
    p = json.loads((out / "plan.json").read_text())
    if p != plan_for(*(p[k] for k in ("task", "law", "rep", "dim", "c", "device", "full"))):
        raise ValueError("plan")
    files = {"plan.json", "results.npz"} | {a + ".npz" for a in p["arms"]}
    if report["files"] != {f: sha(out / f) for f in files}:
        raise ValueError("file hashes")
    train, panels = streams(p)
    if report["train"] != fingerprint(train) or report["test"] != fingerprint(panels.values()):
        raise ValueError("streams")
    raw = load(out / "results.npz")
    completed = []
    for arm in p["arms"]:
        row = report["fits"][arm]
        data = load(out / f"{arm}.npz")
        if row["failed"] == all(np.isfinite(v).all() for v in data.values()):
            raise ValueError("failure status")
        if row["failed"]:
            continue
        if len(data["history"]) != row["steps"] or row["steps"] != len(train):
            raise ValueError("fit length")
        completed.append(arm)
        for name, b in panels.items():
            if not np.array_equal(b.y, raw[name + "_y"]):
                raise ValueError("labels")
            logits = [raw[f"{arm}_{name}_{bits}"] for bits in (32, 64)]
            if any(z.shape != (len(b.y), p["classes"]) for z in logits):
                raise ValueError("shape")
            score = stats(*logits, b.y)
            if any(row["panels"][name][k] != v for k, v in score.items()):
                raise ValueError("score")
    if report["paired"] != contrasts(raw, completed, panels, p["seed"]):
        raise ValueError("paired bounds")
    return p, report


def decision(report):
    # A numerical veto or missing fit means there is no evidence for expansion.
    fits = report["fits"]
    if any(fits[a]["failed"] for a in ("ball", "zero", "EU")):
        return False
    for name in ("n8d4", "n8d6"):
        for a in ("ball", "zero", "EU"):
            row = fits[a]["panels"][name]
            if (
                row["nonfinite32"]
                or row["nonfinite64"]
                or row["prediction_flips"]
                or row["pair_flips"]
            ):
                return False
    return all(
        report["paired"]["n8d6"][a]["low"] > 0 and report["paired"]["n8d4"][a]["gap"] >= 0
        for a in ("zero", "EU")
    )


def across(root, hashes):
    passed = True
    devices = set()
    for key, h in zip(("D4-1", "D4-2", "S3-1", "S3-2"), hashes, strict=True):
        p, r = verify(root / key, h)
        if (
            p["task"] != "bracket"
            or p["dim"] != 8
            or p["c"] != 1
            or p["full"]
            or f"{p['law']}-{p['rep']}" != key
        ):
            raise ValueError("primary cells only")
        devices.add(p["device"])
        result = decision(r)
        print(key, result, r["paired"].get("n8d6", {}))
        passed &= result
    if len(devices) != 1:
        raise ValueError("device mismatch")
    print("exploratory bracket advantage" if passed else "no promotion")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=(*TASKS, "verify", "across"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--law", choices=("D4", "S3"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--rep", type=int, choices=(1, 2), help="omit for disposable smoke")
    parser.add_argument("--dim", type=int, choices=DIMS, default=8)
    parser.add_argument("--c", type=float, choices=(0.1, 1.0, 10.0), default=1.0)
    parser.add_argument(
        "--full", action="store_true", help="also fit larger untied Euclidean control"
    )
    parser.add_argument("--hashes", nargs="+")
    a = parser.parse_args()
    if a.task == "across":
        across(a.out, a.hashes or [])
    elif a.task == "verify":
        if not a.hashes or len(a.hashes) != 1:
            parser.error("need one report hash")
        print("verified", verify(a.out, a.hashes[0])[0]["task"])
    else:
        run(a.out, plan_for(a.task, a.law, a.rep, a.dim, a.c, a.device, a.full))


if __name__ == "__main__":
    main()
