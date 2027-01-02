"""RD-J1 Stage A. Matched CPU preflight and one reserved paired development run."""

import argparse
import base64
import hashlib
import json
import os
import resource
import signal
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import scipy
import torch

from . import frozen_study as fs
from . import rdj1a_fit as fit
from . import rdj1a_score as score
from . import rdj1a_world as world
from .frozen_study import check

FORMAL_SEED = 891846
SMOKE_SEED = 891823
LIMIT = 1800
TRIAL = 5
BUDGETS = (256, 1024)
ROOT = Path(__file__).resolve().parents[1]
J0 = "29f1c0dbb6736a5a646e3359833ace7440098819ca3fd3e78f799fe5e689e792"
PLAN = "cb1c593a23067e744238e2494c34d08ce0d220702ae6a00af23303b9914b473b"


def pins():
    p = ROOT / "docs/results/rd-j0-2027-01-01/study.json"
    check(fs.sha(p) == J0 and fs.sha(ROOT / "docs/plan/rd-j1.md") == PLAN, "J0 or design drift")
    receipt = json.loads(p.read_bytes())
    check(receipt["outcome"] == "HARNESS_PASS" and receipt["complete"], "J0 prerequisite")
    for k, v in receipt["pins"].items():
        if k.startswith("slrn."):
            check(fs.sha(ROOT / (k.replace(".", "/") + ".py")) == v, "dependency drift")
    return {
        "plan": PLAN,
        "j0": J0,
        "runner": fs.sha(__file__),
        "lock": fs.sha(ROOT / "docs/plan/rd-j1a.md"),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        **{m.__name__: fs.sha(m.__file__) for m in (world, fit, score, fs)},
    }


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def _trial(cell, rows, kind, trial, unit, validate):
    start = time.monotonic()
    m = fit.fit(rows.copy(), kind, trial)
    blob = fit.dump(m)
    restored = fit.load(blob)
    check(fit.dump(restored) == blob, "program round trip")
    sample = rows[:8, 0]
    for model in (m, restored):
        code = fit.encode(model, sample[:, :8])
        check(code.dtype == np.float32 and code.shape[1] <= 16, "state budget")
        pred = fit.decode(model, fit.step(model, code, sample[:, 8:10]))
        if model is m:
            reference = pred
        else:
            check(pred.dtype == np.float32 and np.array_equal(pred, reference), "program drift")
    built = time.monotonic() - start
    value = score.validation(cell, restored, unit) if validate else None
    elapsed = time.monotonic() - start
    check(elapsed <= TRIAL, "fit/check timeout")
    log = {
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bytes": len(blob),
        "scalars": sum(a.size for a in restored.values() if isinstance(a, np.ndarray)),
        "state_bytes": code.shape[1] * 4,
        "fit_s": built,
        "total_s": elapsed,
        "dev": score.finite(value) if validate else None,
    }
    return restored, log


def fit_trial(cell, rows, kind, trial, unit, validate=True):
    # Do not extend the outer wall deadline. The elapsed check also catches
    # a native call that returns to the interpreter after the deadline.
    before = signal.getitimer(signal.ITIMER_REAL)[0]
    if before <= TRIAL:
        return _trial(cell, rows, kind, trial, unit, validate)
    start = time.monotonic()
    signal.setitimer(signal.ITIMER_REAL, TRIAL)
    try:
        return _trial(cell, rows, kind, trial, unit, validate)
    finally:
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, before - (time.monotonic() - start)))


def selection(logs, cells):
    # A missing finite validation score has infinite loss, never drop a difficult cell.
    ranking = {}
    for kind in fit.GRID:
        for i in range(4):
            rows = [logs[k][kind][i] for k in cells]
            values = [r["dev"] if r["dev"] is not None else float("inf") for r in rows]
            ranking[kind, i] = (
                max(values),
                sum(r["fit_s"] for r in rows),
                sum(r["bytes"] for r in rows),
                kind,
                i,
            )
    winners = {kind: min(range(4), key=lambda j: ranking[kind, j]) for kind in fit.GRID}
    best = min(ranking, key=ranking.get)
    check(np.isfinite(ranking[best][0]), "no finite dev champion")
    return winners, best[0]


def verdict(champion, results):
    check(
        set(results) == {f"{i}/{law}" for i in (0, 1) for law in world.w.LAWS},
        "require two paired worlds and both laws",
    )
    return all(
        r[champion][mode]["pass"] for r in results.values() for mode in ("original", "relabel")
    )


def benchmarks(cell, m):
    x, a, _ = cell.panels["fresh/64"]
    observed = cell.renderer.render(x).astype(np.float32)
    actions = a.astype(np.float32)
    result = {}
    with np.errstate(over="ignore", invalid="ignore"):
        for n in (1, 128):
            samples = []
            for _ in range(5):
                begin = time.perf_counter()
                h = fit.encode(m, observed[:n])
                for op in actions[:n].transpose(1, 0, 2):
                    h = fit.step(m, h, op)
                decoded = fit.decode(m, h)
                samples.append(time.perf_counter() - begin)
            result[str(n)] = {
                "seconds": float(np.median(samples)),
                "finite": bool(np.isfinite(decoded).all()),
            }
    return result


def execute(r, out, private, side):
    def save():
        check(rss() <= 2 * 1024**3, "host budget")
        fs.save(side, private)
        r["sealed_sha256"] = fs.sha(side)
        fs.save(out, r)

    cells = {
        f"{idx}/{law}": cell
        for idx in (0, 1)
        for law, cell in world.generate(r["seed"], idx).items()
    }
    private["span"] = world.controls.span_controls()
    private["worlds"] = {k: c.audit for k, c in cells.items()}
    check(len({c.audit["frame"] for c in cells.values()}) == 2, "world reuse")
    r["manifest_sha256"] = hashlib.sha256(
        json.dumps(private["worlds"], sort_keys=True).encode()
    ).hexdigest()
    save()
    # Privileged ceilings never participate in tuning. No hidden score returns to a fitter.
    for budget in BUDGETS:
        b = private[str(budget)] = {
            "trials": {},
            "refits": {},
            "ceilings": {},
            "scores": {},
            "diagnostics": {},
        }
        for key, cell in cells.items():
            raw = cell.rows[: budget // 4].reshape(-1, 18)
            unit = score.scale(raw)
            checks = b["ceilings"][key] = {}
            for kind in ("exact", "inverse", "random_frame", "class"):
                t = time.monotonic()
                oracle = world.ceiling(cell, raw, kind)
                ev = (
                    score.evaluate(cell, oracle, unit)
                    if oracle is not None
                    else {"pass": False, "abstain": True}
                )
                checks[kind] = dict(ev, total_s=time.monotonic() - t)
                if kind != "class":
                    check(ev["pass"], "privileged ceiling failure")
        save()
    r["ceilings_passed"] = True
    frozen = {}
    for budget in BUDGETS:
        b = private[str(budget)]
        candidates = {}
        for key, cell in cells.items():
            rows = cell.rows[: budget // 4].astype(np.float32)
            unit = score.scale(cell.rows[: budget // 4])
            logs = b["trials"][key] = {}
            for kind in fit.GRID:
                logs[kind] = []
                for trial in range(4):
                    m, log = fit_trial(cell, rows, kind, trial, unit)
                    logs[kind].append(log)
                    candidates[key, kind, trial] = m
                    r["fits"] += 1
            save()
        winners, champion = selection(b["trials"], cells)
        b.update(winners=winners, champion=champion)
        for key, cell in cells.items():
            rows = cell.rows[: budget // 4].astype(np.float32)
            rows[:, :, 8:10] = rows[:, :, 8:10] @ world.LABEL
            refits = b["refits"][key] = {}
            for kind, trial in winners.items():
                m, refits[kind] = fit_trial(cell, rows, kind, trial, None, False)
                frozen[budget, key, kind] = (candidates[key, kind, trial], m)
                r["refits"] += 1
        save()
    check(r["fits"] == 192 and r["refits"] == 48, "matrix incomplete")
    private["programs"] = {
        f"{budget}/{key}/{kind}": [
            base64.b64encode(fit.dump(model)).decode("ascii") for model in pair
        ]
        for (budget, key, kind), pair in frozen.items()
    }
    save()
    r["frozen_sha256"] = fs.sha(side)
    fs.save(out, r)
    for budget in BUDGETS:
        b = private[str(budget)]
        for key, cell in cells.items():
            raw = cell.rows[: budget // 4]
            unit = score.scale(raw)
            rows = raw.astype(np.float32)
            scores = b["scores"][key] = {}
            for kind in fit.GRID:
                original, relabeled = frozen[budget, key, kind]
                costs = benchmarks(cell, original)
                acquisition = (
                    sum(v["total_s"] for v in b["trials"][key][kind])
                    + b["refits"][key][kind]["total_s"]
                )
                scores[kind] = {
                    "original": score.evaluate(cell, original, unit),
                    "relabel": score.evaluate(cell, relabeled, unit, True),
                    "d64": costs,
                    "acquisition_s": acquisition,
                    "amortized_s": {
                        str(q): acquisition + q * costs["1"]["seconds"] for q in (1, 4, 16, 64, 256)
                    },
                }
            # Fixed diagnostics only. No extra validation query.
            shuffled = rows.copy()
            shuffled[:, :, 8:10] = (
                np.random.default_rng(1709)
                .permutation(shuffled[:, :, 8:10].reshape(-1, 2))
                .reshape(len(rows), 4, 2)
            )
            diagnostics = b["diagnostics"][key] = {}
            for name in ("persist", "constant", "additive", "shuffled"):
                if name in ("persist", "constant"):
                    model = name
                else:
                    model = fit_trial(
                        cell,
                        rows if name == "additive" else shuffled,
                        "additive" if name == "additive" else "dmdc",
                        0,
                        None,
                        False,
                    )[0]
                diagnostics[name] = score.evaluate(cell, model, unit)
            save()
        b["sufficient"] = verdict(b["champion"], b["scores"])
    save()
    return "STOP_CLASSICAL" if private["1024"]["sufficient"] else "CONTINUE_REVIEW"


def preflight(path, signature):
    check(path is not None, "size-matched smoke required")
    s = json.loads(path.read_bytes())
    check(
        s["mode"] == "smoke"
        and s["seed"] == SMOKE_SEED
        and s["study"] == "RD-J1A"
        and s["pins"] == signature
        and s["complete"] is True
        and s["outcome"] == "SMOKE"
        and s["ceilings_passed"]
        and s["fits"] == 192
        and s["refits"] == 48
        and max(s["wall_s"], s["cpu_s"]) < LIMIT
        and s["peak_host_bytes"] <= 2 * 1024**3
        and fs.sha(Path(str(path) + ".sealed")) == s["sealed_sha256"],
        "invalid smoke",
    )
    return fs.sha(path)


def run(out, smoke=False, exposure_log=None, smoke_report=None):
    torch.set_num_threads(1)
    signature = pins()
    check(not smoke or smoke_report is None, "smoke mode")
    receipt = None if smoke else preflight(smoke_report, signature)
    side = Path(str(out) + ".sealed")
    check(not out.is_symlink() and not side.is_symlink(), "symlink output")
    check(not side.exists() and not out.exists() and out.parent.is_dir(), "need new output pair")
    start = time.monotonic()
    cpu = time.process_time()

    def timeout(*_):
        raise TimeoutError("Stage A cap")

    timers = ((signal.SIGALRM, signal.ITIMER_REAL), (signal.SIGPROF, signal.ITIMER_PROF))
    old = {sig: signal.signal(sig, timeout) for sig, _ in timers}
    r = None
    private = {}
    try:
        for _, timer in timers:
            signal.setitimer(timer, LIMIT)
        r = fs.start(
            out,
            smoke,
            exposure_log,
            study="RD-J1A",
            source=__file__,
            smoke_seed=SMOKE_SEED,
            formal_seed=FORMAL_SEED,
        )
        r.update(
            pins=signature,
            preflight_sha256=receipt,
            fits=0,
            refits=0,
            cap_seconds=LIMIT,
            trial_seconds=TRIAL,
        )
        side.touch(mode=0o600, exist_ok=False)
        outcome = execute(r, out, private, side)
        check(rss() <= 2 * 1024**3, "host budget")
        r.update(complete=True, outcome="SMOKE" if smoke else outcome)
    except BaseException as exc:
        if r is not None:
            r.update(complete=False, outcome="INCOMPLETE", error=repr(exc))
        raise
    finally:
        for sig, timer in timers:
            signal.setitimer(timer, 0)
            signal.signal(sig, old[sig])
        if r is not None:
            r.update(
                wall_s=time.monotonic() - start,
                cpu_s=time.process_time() - cpu,
                peak_host_bytes=rss(),
            )
            fs.save(out, r)
    return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--exposure-log", type=Path)
    p.add_argument("--smoke-report", type=Path)
    p.add_argument("--out", type=Path, required=True)
    print(run(**vars(p.parse_args()))["outcome"])
