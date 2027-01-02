"""Option B development only. No held inputs, seed overrides or automatic continuation."""

# isort: off
from . import reset_joint as j
from .reset_cpu import fs

import fcntl
import os
import re
import time
import numpy as np
from scipy.optimize import least_squares

SEEDS = (891876, 891878, 891879, 891880)
LIMIT = 360
STARTS = ((0.0, 0.0, 0.0), (-0.65, 0.32, -0.25), (0.0, -0.32, 0.25), (0.65, 0.32, 0.25))
GRIDS = {"kernel": (1e-11, 1e-8, 1e-5, 1e-3), "retrieval": (1, 3, 7, 15)}
BASE = ("structured", "separate", "blocked", "kernel", "retrieval")
FAMILIES = (*BASE, "joint")
CHOICES = ("joint", "joint0")
CONTROLS = (*BASE, "structured0", "separate0", "blocked0", "selector")
METHODS = CHOICES + CONTROLS


def residual(p, v, u, kind):
    if kind != "blocked":
        return j.residual(p, v, u, kind)
    # Evaluate the profiled forward computation but remove its transition
    # terms from both finite differences and trust-region acceptance.
    full = j.residual(p, v, u, "joint")
    density = j.residual(p, v, u, "separate")
    fs.check(
        np.isfinite(full).all() and np.array_equal(full[: density.size], np.sqrt(0.001) * density),
        "blocked forward",
    )
    return density


def candidate(kind, i, v, u, val):
    t = time.perf_counter_ns()
    if kind in GRIDS:
        k = GRIDS[kind][i]
        model = j.direct(v, u, kind, k)
        info = {"tune": k}
    else:

        def fun(p):
            return residual(p, v, u, kind)

        sol = least_squares(
            fun,
            STARTS[i],
            bounds=(-j.BOUNDS, j.BOUNDS),
            max_nfev=100,
            ftol=1e-11,
            xtol=1e-11,
            gtol=1e-11,
        )
        fs.check(sol.status >= 0 and np.isfinite(sol.cost), "solver")
        model, op = j.freeze(sol.x.copy(), v, u)
        info = {
            "parameters": sol.x.tolist(),
            "operator": op.tolist(),
            "status": sol.status,
            "nfev": sol.nfev,
            "final_ss": 2 * float(sol.cost),
        }
        if kind == "blocked":
            z = j.residual(sol.x, v, u, "joint")
            info["forward_ss"] = float(z @ z)
    fit = time.perf_counter_ns()
    metrics = j.validation(model, val)
    fs.check(np.isfinite(metrics).all(), "validation")
    info.update(validation=metrics, fit_ns=fit - t, val_ns=time.perf_counter_ns() - fit)
    return model, info


def select(fits):
    def loss(key):
        name, i = key
        return sum(fits[name][i]["validation"])

    picks = {name: min(((name, i) for i in range(4)), key=loss) for name in FAMILIES}
    picks.update({name + "0": (name, 0) for name in FAMILIES if name not in GRIDS})
    picks["selector"] = min((picks[name] for name in BASE), key=loss)
    return picks


def fit_all(v, u, val):
    fits = {}
    models = {}
    for kind in FAMILIES:
        fits[kind] = []
        for i in range(4):
            models[kind, i], info = candidate(kind, i, v, u, val)
            fits[kind].append(info)
    for a, b in zip(fits["separate"], fits["blocked"], strict=True):
        for key in ("parameters", "operator", "validation", "final_ss", "status", "nfev"):
            fs.check(a[key] == b[key], "blocked drift")
    return models, fits, select(fits)


def compact(score):
    return {
        "solved": score["pass"],
        "order": score["order_both"],
        "hits": {
            k: {name: m["within"] for name, m in p.items()}
            for k, p in score["panels"].items()
            if k not in ("train", "val")
        },
    }


def world(seed, index, smoke):
    view, p, row = j.fixture(seed, index, smoke)
    ref = j.oracle(view, p)
    row["oracle"] = dict(operator=ref["operator"], **compact(ref["score"]))
    v, u = j.training(p)
    _, va, vv = p["val"]
    models, fits, picks = fit_all(v, u, (vv.copy(), va.copy()))
    unit = j.cpu.unit(j.ladder.flat(v[:, :-1]))
    scores = {}
    cost = {}
    for name in METHODS:
        kind, i = picks[name]
        label = f"{kind}.{i}"
        if label not in scores:
            model = models[kind, i]
            enc, dec, step = model
            # Count one complete batch of 128 free depth-64 predictions.
            _, acts, obs = p["d64"]
            t = time.perf_counter_ns()
            h = enc(obs[:, 0])
            for a in acts.transpose(1, 0, 2):
                h = step(h, a)
            dec(h)
            inference = time.perf_counter_ns() - t
            scores[label] = dict(infer_ns=inference, **compact(j.evaluate(model, view, p, unit)))
        paid = BASE if name == "selector" else (kind,)
        n = 1 if name.endswith("0") else 4
        cost[name] = scores[label]["infer_ns"] + sum(
            x["fit_ns"] + x["val_ns"] for k in paid for x in fits[k][:n]
        )
    row.update(
        fits=fits, picks={k: f"{a}.{i}" for k, (a, i) in picks.items()}, scores=scores, cost_ns=cost
    )
    return row


def decision(blocks):
    fs.check(len(blocks) == 4 and all(len(b["worlds"]) == 32 for b in blocks), "incomplete")
    rows = [w for b in blocks for w in b["worlds"]]
    fs.check(
        len({w["subseed"] for w in rows}) == 128 and all(w["oracle"]["solved"] for w in rows),
        "controls",
    )
    counts = {
        k: [sum(w["scores"][w["picks"][k]]["solved"] for w in b["worlds"]) for b in blocks]
        for k in METHODS
    }
    costs = {k: sum(w["cost_ns"][k] for w in rows) for k in METHODS}

    def rank(k):
        return -sum(counts[k]), costs[k]

    joint = min(CHOICES, key=rank)
    best = min(CONTROLS, key=rank)
    gap = sum(counts[joint]) - sum(counts[best])
    return {
        "counts": counts,
        "total_ns": costs,
        "joint": joint,
        "comparator": best,
        "extra": gap,
        "gain_pp": 100 * gap / 128,
        "disposition": "REVIEW" if 100 * gap >= 5 * 128 else "STOP",
    }


def ledger(path, seeds, draw, out):
    fs.check(path is not None and path.is_file() and len(set(seeds)) == len(seeds), "ledger")
    with path.open("r+") as log:
        fcntl.flock(log, fcntl.LOCK_EX)
        lines = list(log)
        for seed in seeds:
            rows = [line for line in lines if re.search(rf"\b{seed}\b", line)]
            fs.check(any(re.search(r"\bRESERVED\b", line) for line in rows), "no reservation")
            fs.check(not any(re.search(r"\bDRAWN\b", line) for line in rows), "already drawn")
        if draw:
            fs.check(len(seeds) == 1, "one block")
            log.seek(0, 2)
            log.write(
                f"\n- {time.strftime('%Y-%m-%d %H:%M')} {seeds[0]} DRAWN once by joint-development ({fs.sha(__file__)[:16]}) -> {out}\n"
            )
            log.flush()
            os.fsync(log.fileno())


def work(report, save, path, out):
    smoke = report["mode"] == "smoke"
    report.update(blocks=[], fold=j.fold_control(), starts=STARTS)
    for seed in report["seeds"]:
        if not smoke:
            ledger(path, [seed], True, out)
        block = {"seed": seed, "worlds": []}
        report["blocks"].append(block)
        for i in range(2 if smoke else 32):
            block["worlds"].append(world(seed, i, smoke))
        save()
        if not smoke and len(report["blocks"]) == 1:
            report["projected_s"] = 4 * max(time.process_time(), j.cpu.elapsed())
            if report["projected_s"] > LIMIT:
                report["reason"] = "first block over projected budget"
                return False
    if not smoke:
        report["decision"] = decision(report["blocks"])
    return True


def main():
    args = fs.args()
    path, out = args["exposure_log"], args["out"]
    smoke = args["smoke"]
    if not smoke:
        fs.check(len(SEEDS) == 4 and j.cpu.SMOKE not in SEEDS and j.SEED not in SEEDS, "pin")
        ledger(path, SEEDS, False, out)
    out.touch(exist_ok=False)
    report = {
        "study": "joint-development",
        "complete": False,
        "mode": "smoke" if smoke else "development",
        "seeds": [j.cpu.SMOKE] if smoke else SEEDS,
        "numpy": np.__version__,
        "torch": str(j.cpu.torch.__version__),
    }
    modules = [__file__, fs.__file__, j.__file__, j.ladder.__file__, j.ladder.maps.__file__]
    return j.cpu.run(out, report, LIMIT, modules, lambda r, s: work(r, s, path, out))


if __name__ == "__main__":
    raise SystemExit(main())
