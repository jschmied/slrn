"""RD-J0. CPU identifiability and falsification harness, no learned benchmark."""

import argparse
import json
import math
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
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import scipy
import torch

from . import frozen_study as fs
from . import rdj0_controls as controls
from . import rdj0_fit as fit
from . import rdj0_world as w
from .frozen_study import check

FORMAL_SEED = 891844
SMOKE_SEED = 891823
MAX_SECONDS = 900
TOL = w.TOL


def exact(law, panels, frame, r):
    answers = {}
    max_inverse = 0.0
    for name, (x, a) in panels.items():
        z = w.truth(law, x, a, frame)
        o = r.render(z)
        inv = r.inverse(o)
        max_inverse = max(
            max_inverse, float(abs(inv - z).max()), float(abs(r.inverse(r.render(x)) - x).max())
        )
        check(max_inverse < TOL and abs(r.render(inv) - o).max() < TOL, "oracle inverse")
        if name in ("zero", "inverse"):
            check(abs(z[:, -1] - x).max() < TOL, "identity")
        answers[name] = (z, o)
    a, b = (panels["ab"][1] @ frame.T).transpose(1, 0, 2)
    diff = answers["ab"][0][:, -1] - answers["ba"][0][:, -1]
    expected = np.zeros_like(diff)
    if law == "affine":
        expected[:, 0] = (b[:, 0] * a[:, 1] - a[:, 0] * b[:, 1]) / 16
        check(abs(expected[:, 0]).min() > 0.02, "weak order twin")
    check(abs(diff - expected).max() < TOL, "order truth")
    paths = {k: answers[k][1][:, -1] for k in ("ab", "ba")}
    for j in range(len(diff)):
        choices = {k: y[j] for k, y in paths.items()}
        for k, goal in choices.items():
            wanted = ["ab", "ba"] if law == "rotation" else [k]
            check(controls.witnesses(choices, goal) == wanted, "goal order")
        check(not controls.witnesses(choices, r.render(np.array([3.0, 3.0]))), "impossible goal")
    return answers, {
        "inverse_max": max_inverse,
        "order_gap_min": float(np.linalg.norm(diff, axis=1).min()),
        "goal_checks": 3 * len(diff),
        "identity": True,
        "inverse": True,
        "composition": True,
    }


def submit(rows, r, gauge):
    x, a, y = rows[:, :8], rows[:, 8:10], rows[:, 10:]
    z, u = r.inverse(x), r.inverse(y)
    programs = {}
    audit = {}
    for name, left, right in (
        ("known_inverse", z, u),
        ("random_frame", z @ gauge, u @ gauge),
        ("raw", x, y),
    ):
        p, err = fit.identify(left.copy(), a.copy(), right.copy())
        programs[name] = (p,)
        audit[name] = {"calibration_max": err}
        if name != "raw":
            check(err < TOL, "generic identifier")
    # Change action labels and scramble the rows consistently. No labels enter the fit.
    swap = np.array([[0.0, -1.0], [1.0, 0.0]])
    relabeled, _ = fit.identify(x[::-1].copy(), (a @ swap)[::-1].copy(), y[::-1].copy())
    programs["relabel"] = (relabeled, swap)
    programs["persistence"] = ()
    programs["class"], audit["class"] = fit.class_fit(rows.copy())
    audit["persistence"] = {}
    audit["relabel"] = {}
    for name, p in programs.items():
        if p is not None:
            audit[name].update(sha256=fs.digest(*p), float64_bytes=sum(c.nbytes for c in p))
    return programs, audit


def predict(name, model, o, a, r, gauge):
    if name == "persistence":
        return np.repeat(o[:, None, :], a.shape[1], axis=1)
    if name == "class":
        return fit.predict_class(model, o, a)
    if name == "relabel":
        return fit.rollout(model[0], o, a @ model[1])
    if name == "raw":
        return fit.rollout(model[0], o, a)
    change = gauge if name == "random_frame" else np.eye(2)
    z = fit.rollout(model[0], r.inverse(o) @ change, a)
    return r.render(z @ np.linalg.inv(change))


def score(programs, panels, answers, r, gauge):
    scores = {}
    ends = {}
    for key, (x, a) in panels.items():
        truth, target = answers[key]
        raw = None
        for name, model in programs.items():
            if model is None:
                scores[name] = {"status": "abstain"}
                continue
            pred = predict(name, model, r.render(x), a.copy(), r, gauge)
            check(pred.shape == target.shape and np.isfinite(pred).all(), "invalid predictions")
            if name == "raw":
                raw = pred
            if name == "relabel":
                check(
                    raw is not None and np.allclose(pred, raw, atol=TOL, rtol=TOL),
                    "label dependence",
                )
            if key in ("ab", "ba"):
                ends.setdefault(name, {})[key] = pred[:, -1]
            z = r.inverse(pred)
            metrics = {
                "observed": float(abs(pred - target).max()),
                "state": float(abs(z - truth).max()),
                "manifold": float(abs(pred - r.render(z)).max()),
            }
            check(all(math.isfinite(v) for v in metrics.values()), "nonfinite error")
            if name in ("known_inverse", "random_frame"):
                check(max(metrics.values()) < TOL, "inverse identifier rollout")
            row = scores.setdefault(name, {"status": "prediction_only", "panels": {}})
            row["panels"][key] = dict(
                **metrics,
                exact_paths=int((abs(pred - target).max((1, 2)) < TOL).sum()),
                paths=len(a),
                last_max=float(abs(pred[:, -1] - target[:, -1]).max()),
            )
    for name, predicted in ends.items():
        matches = 0
        total = 0
        correct = {k: answers[k][1][:, -1] for k in ("ab", "ba")}
        for j in range(len(correct["ab"])):
            want = {k: a[j] for k, a in correct.items()}
            got = {k: a[j] for k, a in predicted.items()}
            for goal in (*want.values(), r.render(np.array([3.0, 3.0]))):
                matches += int(controls.witnesses(got, goal) == controls.witnesses(want, goal))
                total += 1
        scores[name]["order_goals"] = {"correct_sets": matches, "total": total}
        if name in ("known_inverse", "random_frame"):
            check(matches == total, "inverse identifier goal")
    return scores


def execute(report, out):
    seed = report["seed"]
    cal, panels, renderers, frame, gauge = w.generate(seed, report["n"])
    rows = w.packets(cal, renderers, frame)
    report.update(
        splits={k: fs.digest(*v) for k, v in panels.items()},
        calibration_sha256=fs.digest(*cal),
        frames_sha256=fs.digest(frame, gauge),
        renderers={k: fs.digest(r.q, np.array([r.alpha, r.beta])) for k, r in renderers.items()},
        packets={"/".join(k): fs.digest(v) for k, v in rows.items()},
        cells={},
    )
    fs.save(out, report)
    report["span"] = controls.span_controls()
    targets = {}
    for (name, law), data in rows.items():
        r = renderers[name]
        key = name + "/" + law
        targets[key], ceiling = exact(law, panels, frame, r)
        report["cells"][key] = {
            "oracle": ceiling,
            "ambiguity": controls.ambiguity(law, r, frame),
            "leakage": controls.leakage(data, w.g1.rng(seed, 1703)),
        }
    report["controls_passed"] = True
    fs.save(out, report)
    frozen = {}
    for (name, law), data in rows.items():
        key = name + "/" + law
        frozen[key], log = submit(data, renderers[name], gauge)
        check(fs.digest(data) == report["packets"][key], "packet mutation")
        report["cells"][key]["submissions"] = log
        fs.save(out, report)
    for name, law in rows:
        key = name + "/" + law
        report["cells"][key]["scores"] = score(
            frozen[key], panels, targets[key], renderers[name], gauge
        )
        fs.save(out, report)


def pins():
    modules = (fs, controls, fit, w, w.g1, w.g1.fit, fit.g0)
    return {
        "runner": fs.sha(__file__),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": str(torch.__version__),
        **{m.__name__: fs.sha(m.__file__) for m in modules},
    }


def budget(elapsed):
    check(math.isfinite(elapsed) and elapsed > 0, "invalid preflight time")
    limit = max(60, math.ceil(8 * elapsed + 15))
    check(limit <= MAX_SECONDS, "preflight exceeds cap")
    return limit


def preflight(path):
    check(path is not None, "successful smoke required")
    r = json.loads(path.read_bytes())
    check(
        r["study"] == "RD-J0"
        and r["complete"] is True
        and r["mode"] == "smoke"
        and r["seed"] == SMOKE_SEED
        and r["outcome"] == "SMOKE"
        and r["controls_passed"] is True
        and r["n"] == 4
        and r["pins"] == pins()
        and set(r["cells"]) == {a + "/" + b for a in w.RENDERERS for b in w.LAWS}
        and all(
            cell["ambiguity"]["alias"]
            == cell["ambiguity"]["two_rules"]
            == cell["ambiguity"]["branch"]
            == "ambiguous"
            and cell["ambiguity"]["impossible"] == "inconsistent"
            and cell["ambiguity"]["wrong_consistent"]["rejected"] is True
            and len(cell["leakage"]) == 6
            and set(cell["leakage"].values()) == {"contradiction"}
            and all(
                cell["scores"][arm]["order_goals"] == {"correct_sets": 12, "total": 12}
                and set(cell["scores"][arm]["panels"]) == {"fresh", "ab", "ba", "inverse", "zero"}
                and all(v["exact_paths"] == 4 for v in cell["scores"][arm]["panels"].values())
                for arm in ("known_inverse", "random_frame")
            )
            for cell in r["cells"].values()
        )
        and r["locked_seconds"] == budget(max(r["cpu_s"], r["wall_s"])),
        "stale or failed preflight",
    )
    return r["locked_seconds"]


def run(out, smoke=False, exposure_log=None, smoke_report=None):
    torch.set_num_threads(1)
    check(not smoke or smoke_report is None, "smoke cannot consume preflight")
    limit = MAX_SECONDS if smoke else preflight(smoke_report)
    start = time.monotonic()
    cpu = time.process_time()

    def timeout(*_):
        raise TimeoutError("RD-J0 budget exhausted")

    timers = ((signal.SIGALRM, signal.ITIMER_REAL), (signal.SIGPROF, signal.ITIMER_PROF))
    old = {sig: signal.signal(sig, timeout) for sig, _ in timers}
    report = None
    try:
        for _, timer in timers:
            signal.setitimer(timer, limit)
        report = fs.start(
            out,
            smoke,
            exposure_log,
            study="RD-J0",
            source=__file__,
            smoke_seed=SMOKE_SEED,
            formal_seed=FORMAL_SEED,
        )
        report.update(
            pins=pins(),
            n=4 if smoke else 32,
            cap_seconds=limit,
            tolerance=TOL,
            preflight_sha256=None if smoke else fs.sha(smoke_report),
        )
        fs.save(out, report)
        execute(report, out)
        report.update(
            cpu_s=time.process_time() - cpu,
            wall_s=time.monotonic() - start,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * (1 if sys.platform == "darwin" else 1024),
        )
        elapsed = max(report["cpu_s"], report["wall_s"])
        check(elapsed < limit, "cap exceeded")
        report["locked_seconds"] = budget(elapsed) if smoke else limit
        report.update(complete=True, outcome="SMOKE" if smoke else "HARNESS_PASS")
        fs.save(out, report)
        return report
    except BaseException as exc:
        if report is not None:
            report.update(complete=False, outcome="ABORT", error=repr(exc))
            fs.save(out, report)
        raise
    finally:
        for sig, timer in timers:
            signal.setitimer(timer, 0)
            signal.signal(sig, old[sig])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--exposure-log", type=Path)
    p.add_argument("--smoke-report", type=Path)
    p.add_argument("--out", type=Path, required=True)
    result = run(**vars(p.parse_args()))
    print(result["outcome"], "locked seconds", result["locked_seconds"])
