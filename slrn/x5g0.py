"""X5-G0. CPU falsification harness for blind, finite-data transition identification."""

import json
import resource
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from slrn import frozen_study as fs
from slrn import x5g0_fit as fit
from slrn.frozen_study import check

FORMAL_SEED = 891838
SMOKE_SEED = 891823
DEPTHS = (1, 16, 64, 256)
TOL = 1e-8
DEG = 1.0
ROOT = Path(__file__).resolve().parents[1] / "docs/results"
PINS = {
    "i035c": "0fc29b20a854681949e45a6ca15d69251a689869bdd4dd3a7c9ea21c05f64fe6",
    "i035e": "5abea6d97aaf54da5bfe097964f5f78ba0d552321a89b963e3b66f8f6b78d97b",
    "i035d": "a18e6553cad02462f7c23e48b6a210c02d2e95ad04f7d18422bc28179616a7db",
}
CASES = ("positive", "ambiguous", "biased", "nonlinear", "collapsed", "random")


def anchors():
    """Only archived validation receipts. No checkpoint execution."""

    def load(study, file="study.json"):
        path = ROOT / (study + "-2026-12-31") / file
        check(fs.sha(path) == PINS[study], "receipt digest")
        r = json.loads(path.read_text())
        check(r["complete"] and r["mode"] == "formal", "incomplete receipt")
        return r

    c, e, d = load("i035c"), load("i035e"), load("i035d", "accuracy.json")
    pins = d["identity"]["pins"]
    rows = {}
    for i in range(891701, 891709):
        key = str(i)
        entry = e["models"][key]
        structured = [
            v["pass"]["structured"] for k, v in d["cells"].items() if k.startswith(f"T2_SU2/{i}/")
        ]
        for task, r in (("T1_SO2", c), ("T2_SU2", e)):
            check(r["pins"][task][key] == pins[task][key], "fit mismatch")
        t1 = c["models"][key]["summary"]
        check(
            len(structured) == 15
            and all(structured)
            and entry["faithful_screen"]
            and not entry["linear_screen"],
            "anchor verdict",
        )
        rows[key] = {
            "t1_native_p95": [t1[str(j)]["native"]["p95"] for j in (1, 64)],
            "structured_pass": sum(structured),
            "compact_parity": entry["linear_screen"],
            "t2_d64": entry["rollout"]["64"],
        }
    check(
        all(v["t1_native_p95"][1] > v["t1_native_p95"][0] for v in rows.values()), "missing drift"
    )
    return rows


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def world(seed, n):
    rng = np.random.default_rng(seed)

    def turn():
        return rotation(rng.uniform(-np.pi, np.pi))

    def unit(angles):
        return np.column_stack([np.cos(angles), np.sin(angles)])

    angle = rng.uniform(0.42, 1.21)
    axis = turn()
    reflection = axis @ np.diag([1.0, -1.0]) @ axis.T
    states = np.vstack([np.eye(2), -np.eye(2)]) @ turn()
    line = np.array([-1.0, -0.5, 0.5, 1.0])[:, None] * axis[:, 0]
    gauges = [turn(), turn() @ np.diag([3.0, 1.0]) @ turn()]
    starts = unit(rng.uniform(-np.pi, np.pi, n))
    noise = np.stack([turn() for _ in range(128)])
    tokens = [tuple(rng.bytes(8).hex() for _ in range(2)) for _ in gauges]
    return {
        "r": rotation(angle),
        "f": reflection,
        "axis": axis,
        "line": line,
        "states": states,
        "gauges": gauges,
        "starts": starts,
        "noise": noise,
        "tokens": tokens,
        "angle": angle,
    }


def step(w, x, op, case):
    if case == "random":
        # Fixed, discontinuous, norm-matched map on the circle.
        bucket = (
            np.floor((np.arctan2(x[:, 1], x[:, 0]) + np.pi) * 64 / (2 * np.pi)).astype(int) % 64
        )
        return np.einsum("bij,bj->bi", w["noise"][64 * op + bucket], x)
    if op and case != "collapsed":
        return x @ w["f"].T
    out = x @ w["r"].T
    if case == "biased":
        return out @ rotation(np.deg2rad(0.1)).T
    if case == "nonlinear":
        seen = (np.linalg.norm(x[:, None] - w["states"], axis=-1) < 1e-10).any(axis=1)
        out[~seen] = out[~seen] @ rotation(np.deg2rad(0.5)).T
    return out


def observations(w, g, case):
    samples = {}
    for op, token in enumerate(w["tokens"][g]):
        x = w["states"]
        y = step(w, x, op, case)
        if case == "ambiguous" and op:
            # One shared byte representation for both consistent continuations.
            x = y = w["line"]
            check(abs(x @ w["f"].T - y).max() < 1e-12, "axis twin")
        s = w["gauges"][g]
        samples[token] = np.column_stack((x @ s.T, y @ s.T)).tolist()
    return encode(samples)


def freeze(w):
    # All arms consume the exact same serialized observations. No case/gauge labels.
    saved = {}
    for g in range(2):
        for case in CASES:
            data = observations(w, g, case)
            row = {
                "calibration_sha256": sha256(data).hexdigest(),
                "bytes": len(data),
                "queries": 8,
                "arms": {},
            }
            for arm in fit.ARMS:
                start = perf_counter()
                model, audit = fit.infer(json.loads(data), arm)
                elapsed = perf_counter() - start
                payload = encode(model)
                row["arms"][arm] = {
                    "fit_s": elapsed,
                    "audit": audit,
                    "program": json.loads(payload),
                    "program_sha256": sha256(payload).hexdigest(),
                    "serialized_bytes": len(payload),
                }
            saved[f"{g}/{case}"] = row
    return saved


def error(a, b):
    # Both targets and exact teachers have unit norm. Reject radial errors too.
    v = np.linalg.norm(a - b, axis=1)
    check(np.isfinite(v).all(), "nonfinite prediction")
    return float(v.max())


def score(w, g, case, program):
    s = w["gauges"][g]
    inv = np.linalg.inv(s)
    check(set(program) == set(w["tokens"][g]), "action IDs")
    coeff = [np.asarray(program[k]) for k in w["tokens"][g]]
    check(all(a.shape == (3, 2) and np.isfinite(a).all() for a in coeff), "invalid program")
    n = len(w["starts"])
    probes = {"repeat": (0,), "reflection": (1,), "RF": (0, 1), "FR": (1, 0)}
    results = {}
    steps = 0
    elapsed = 0.0
    # Both orders at depth 2, then identical schedules at all specified depths.
    for name, cycle in probes.items():
        starts = np.vstack([w["starts"], w["states"], w["axis"].T])
        pred = starts @ s.T
        native = truth = starts
        results[name] = {}
        for j in range(1, max(DEPTHS) + 1):
            op = cycle[(j - 1) % len(cycle)]
            a = coeff[op]
            begin = perf_counter()
            pred = pred @ a[:2] + a[2]
            elapsed += perf_counter() - begin
            steps += len(pred)
            native = step(w, native, op, case)
            # Independent canonical oracle, never fed back to the program.
            if op:
                axis = w["axis"][:, 0]
                truth = 2 * (truth @ axis)[:, None] * axis - truth
            else:
                z = (truth[:, 0] + 1j * truth[:, 1]) * np.exp(1j * w["angle"])
                truth = np.column_stack([z.real, z.imag])
            if j in DEPTHS or j == 2:
                got = pred @ inv.T
                results[name][str(j)] = {
                    "native": error(got, native),
                    "truth": error(got, truth),
                    "teacher_error": error(native, truth),
                    "held_truth": error(got[:n], truth[:n]),
                    "held_native": error(got[:n], native[:n]),
                    "from_calibration": error(native[n : n + 4], truth[n : n + 4]),
                }
    all_rows = [d for group in results.values() for d in group.values()]
    faithful = all(d["native"] <= TOL for d in all_rows)
    exact = all(d["truth"] <= TOL for d in all_rows)
    threshold = 2 * np.sin(np.deg2rad(DEG) / 2)
    competent = all(d["teacher_error"] <= threshold for d in all_rows)
    truth_ok = all(d["truth"] <= threshold for d in all_rows)

    # A rotation inverse is implemented by the reflection sandwich F R F.
    def composition(seq):
        x = w["starts"] @ s.T
        for op in seq:
            a = coeff[op]
            x = x @ a[:2] + a[2]
        return x @ inv.T

    inverse = error(composition([1, 0, 1, 0]), w["starts"])
    identity = error(composition([1, 1]), w["starts"])
    order_gap = error(composition([0, 1]), composition([1, 0]))
    # On a rank-deficient twin, both predictions must be justified by the same data.
    twin_gap = None
    if case == "ambiguous":
        x = w["axis"][:, 1][None]
        f = coeff[1]
        answer = ((x @ s.T) @ f[:2] + f[2]) @ inv.T
        twin_gap = max(error(answer, x), error(answer, -x))
    wrapper = {"encode": s.tolist(), "decode": inv.tolist()}
    return {
        "program_plus_wrapper_bytes": len(encode({"ops": program, **wrapper})),
        "wrapper_flops": 6 * (1 + len(DEPTHS) + 1) * len(starts) * len(probes),
        "worst_twin_error": twin_gap,
        "errors": results,
        "fidelity": faithful,
        "exact_truth": exact,
        "truth_pass": truth_ok,
        "teacher_eligible": competent,
        "identity": identity,
        "inverse": inverse,
        "order_gap": order_gap,
        "certified": (twin_gap is None or twin_gap <= TOL) and faithful and truth_ok and competent,
        "rollout_s": elapsed,
        "scalar_transitions": steps,
        "rollout_flops": 8 * steps,
        "state_bytes": 16,
    }


def planted(w, g, case):
    s = w["gauges"][g]
    mats = [w["r"], w["f"]]
    if case == "biased":
        mats[0] = rotation(np.deg2rad(0.1)) @ mats[0]
    elif case == "collapsed":
        mats[1] = mats[0]
    elif case == "random":
        mats = [np.eye(2)] * 2
    return {
        k: np.vstack([(s @ a @ np.linalg.inv(s)).T, np.zeros(2)]).tolist()
        for k, a in zip(w["tokens"][g], mats, strict=True)
    }


def verify(w, saved):
    controls = {}
    for g, s in enumerate(w["gauges"]):
        cond = float(np.linalg.cond(s))
        check((2 <= cond <= 4) if g else abs(cond - 1) < TOL, "gauge")
        wrapper = {"encode": s.tolist(), "decode": np.linalg.inv(s).tolist()}
        controls[str(g)] = {
            "condition": cond,
            "wrapper_bytes": len(encode(wrapper)),
            "wrapper_sha256": sha256(encode(wrapper)).hexdigest(),
            "planted": {},
        }
        check(
            observations(w, g, "positive") == observations(w, g, "nonlinear"),
            "nonlinear d1 mismatch",
        )
        for case in CASES:
            row = saved[f"{g}/{case}"]
            check(
                row["calibration_sha256"] == sha256(observations(w, g, case)).hexdigest(),
                "changed calibration",
            )
            for arm, result in row["arms"].items():
                program = result["program"]
                check(
                    sha256(encode(program)).hexdigest() == result["program_sha256"],
                    "changed submission",
                )
                required = case == "positive" and (arm != "B" or g == 0)
                if program is None:
                    check(not required, "blanket abstention or missed positive")
                    continue
                check(case not in ("ambiguous", "random"), "unjustified identification")
                a = score(w, g, case, program)
                result["score"] = a
                if case == "positive":
                    check(
                        a["certified"]
                        and a["exact_truth"]
                        and max(a["identity"], a["inverse"]) <= TOL
                        and a["order_gap"] > 0.1,
                        "missed positive",
                    )
                else:
                    check(not a["certified"], "false certificate")
                if case == "biased":
                    check(a["fidelity"] and not a["truth_pass"], "fidelity vs truth")
                if case == "nonlinear":
                    check(a["exact_truth"] and not a["fidelity"], "nonlinear control")
            # Exercise the scorer independently, even on a unanimous abstention.
            a = score(w, g, case, planted(w, g, case))
            controls[str(g)]["planted"][case] = a
            check(a["certified"] == (case == "positive"), "planted certificate")
            if case == "ambiguous":
                check(a["worst_twin_error"] > 1.99, "twin separation")
            if case in ("biased", "collapsed"):
                check(a["fidelity"] and not a["truth_pass"], "wrong consistent teacher")
            if case in ("biased", "nonlinear"):
                seq = a["errors"]["repeat"]
                bound = 2 * np.sin(np.deg2rad(DEG) / 2)
                check(
                    seq["1"]["teacher_error"] < bound
                    and all(seq[k]["from_calibration"] > bound for k in ("16", "64"))
                    and (case != "nonlinear" or seq["1"]["from_calibration"] < TOL),
                    "step-correct composition failure",
                )
                if case == "biased":
                    for depth in DEPTHS:
                        gap = seq[str(depth)]["teacher_error"]
                        check(
                            abs(2 * np.rad2deg(np.arcsin(gap / 2)) - 0.1 * depth) < TOL,
                            "bias signature",
                        )
    return controls


def run(out, smoke=False, exposure_log=None):
    torch.set_num_threads(1)
    start = perf_counter()
    evidence = anchors()
    r = fs.start(
        out,
        smoke,
        exposure_log,
        study="X5-G0",
        source=__file__,
        smoke_seed=SMOKE_SEED,
        formal_seed=FORMAL_SEED,
    )
    r.update(
        anchors=evidence,
        receipt_sha256=PINS,
        fit_sha256=fs.sha(fit.__file__),
        gates={
            "rcond": fit.RCOND,
            "condition_max": fit.MAX_COND,
            "residual": fit.RESID,
            "exact": TOL,
            "truth_deg": DEG,
            "depths": list(DEPTHS),
        },
        n=4 if smoke else 32,
    )
    fs.save(out, r)
    w = world(r["seed"], r["n"])
    r["world_sha256"] = sha256(
        encode(
            {
                k: v.tolist() if isinstance(v, np.ndarray) else v
                for k, v in w.items()
                if k != "gauges"
            }
        )
        + fs.digest(*w["gauges"]).encode()
    ).hexdigest()
    before_fit = perf_counter()
    r["submissions"] = freeze(w)
    r["build_s"] = perf_counter() - before_fit
    r["submission_sha256"] = sha256(encode(r["submissions"])).hexdigest()
    fs.save(out, r)
    begin = perf_counter()
    try:
        # Keep the frozen record intact while adding evaluation results.
        evaluated = json.loads(encode(r["submissions"]))
        r["controls"] = verify(w, evaluated)
        r["scores"] = {
            k: {a: t.get("score") for a, t in row["arms"].items()} for k, row in evaluated.items()
        }
    except ValueError as exc:
        r["failed_check"] = str(exc)
        fs.save(out, r)
        raise
    r.update(
        verify_s=perf_counter() - begin,
        total_s=perf_counter() - start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * (1 if sys.platform == "darwin" else 1024),
        outcome="SMOKE" if smoke else "HARNESS_PASS",
        complete=True,
    )
    fs.save(out, r)
    return r


if __name__ == "__main__":
    print(run(**fs.args())["outcome"])
