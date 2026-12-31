"""X5-G1 gates. All comparisons use decoded paths. No selection on these data."""

from time import perf_counter

import numpy as np

from . import frozen_study as fs
from . import x5g1_fit as fit
from . import x5g1_world as w

TRUTH = {1: 0.005, 16: 0.02, 64: 0.05, 256: 0.10}
FIDELITY = 0.01
CONTROL = 0.01
CALLS = (1, 100, 10000)


def gap(pred, target, truth):
    return np.linalg.norm(pred - target, axis=-1) / np.maximum(1, np.linalg.norm(truth, axis=-1))


def errors(e, threshold):
    return {
        "p95": float(np.percentile(e, 95)),
        "worst": float(np.max(e)),
        "passed": bool(np.percentile(e, 95) <= threshold),
    }


def eligibility(world, task, teacher):
    rows = {}
    for name, (x, actions) in world.short.items():
        path = w.rollout(teacher, world.frames["orthogonal"], x, actions @ world.action.T)
        truth = w.oracle(task, x, actions)
        fs.check(
            np.allclose(truth, w.explicit(task, x, actions), rtol=0, atol=2e-12), "short oracle"
        )
        if not np.isfinite(path).all():
            rows[name] = {"nonfinite": True, "passed": False}
            continue
        for d in (1, 16):
            target = truth[:, d - 1]
            rows[f"{name}_{d}"] = errors(gap(path[:, d - 1], target, target), TRUTH[d])
    return {
        "rows": rows,
        "eligible": all(r["passed"] for r in rows.values()),
        "queries": sum(len(x) * a.shape[1] for x, a in world.short.values()),
    }


def assess(paths, native, truth):
    coverage = {k: int(np.isfinite(v).all(axis=(1, 2)).sum()) for k, v in paths.items()}
    result = {
        "coverage": coverage,
        "truth": False,
        "fidelity": False,
        "passed": False,
        "panels": {},
    }
    good = faithful = True
    for k, target in truth.items():
        path = paths[k]
        if coverage[k] != len(target) or not np.isfinite(native[k]).all():
            result["panels"][k] = {"nonfinite": True}
            good = faithful = False
            continue
        if k not in ("inside", "outside"):
            continue
        rows = {}
        for d, limit in TRUTH.items():
            idx = d - 1
            base = target[:, idx]
            t = errors(gap(path[:, idx], base, base), limit)
            f = errors(gap(path[:, idx], native[k][:, idx], base), FIDELITY)
            rows[d] = {
                "truth": t,
                "fidelity": f,
                "native_minus_truth_p95": float(
                    np.percentile(gap(native[k][:, idx], base, base), 95) - t["p95"]
                ),
                "max_prefix_norm": float(np.linalg.norm(path[:, :d], axis=-1).max()),
            }
            good &= t["passed"]
            faithful &= f["passed"]
        result["panels"][k] = rows
    if all(coverage[k] == len(truth[k]) for k in ("zero", "inverse", "ab", "ba")):

        def end(k):
            return paths[k][:, -1] - truth[k][:, -1]

        controls = {"zero": end("zero"), "inverse": end("inverse"), "order": end("ab") - end("ba")}
        result["max_control_error"] = {
            k: float(np.linalg.norm(v, axis=-1).max()) for k, v in controls.items()
        }
        good &= max(result["max_control_error"].values()) <= CONTROL
    result.update(truth=good, fidelity=faithful, passed=good and faithful)
    return result


def evaluate(world, gauge, model):
    paths = {}
    seconds = {}
    for name, (x, actions) in world.panels.items():
        start = perf_counter()
        paths[name] = w.rollout(model, world.frames[gauge], x, actions @ world.action.T)
        seconds[name] = perf_counter() - start
    return paths, seconds


def score_packet(world, gauge, teacher, truth, programs, packet):
    scores = {}
    fits = packet["fits"]
    for name, model in {"native": teacher, **programs}.items():
        if name == "direct" and "same_outcome_as" in fits[name]:
            scores[name] = {**scores["joint_affine"], "same_outcome_as": "joint_affine"}
            continue
        if name == "scratch_match" and model is not None and model is programs["scratch"]:
            scores[name] = {**scores["scratch"], "same_outcome_as": "scratch"}
            continue
        if model is None:
            scores[name] = {"passed": False, "coverage": 0, "abstained": True}
            continue
        start = perf_counter()
        paths, seconds = evaluate(world, gauge, model)
        if name == "native":
            native = paths
        row = assess(paths, native, truth)
        size = len(model.binary())
        call = (seconds["inside"] + seconds["outside"]) / 2
        build = (
            0
            if name == "native"
            else packet["calibration_s"]
            + fits["scratch" if name == "scratch_match" else name]["seconds"]
        )
        row.update(
            verify_s=perf_counter() - start,
            rollout_s=seconds,
            bytes=size,
            flops=model.flops(),
            build_s=build,
            d256_call_s=call,
            totals_s={n: build + n * call for n in CALLS},
            steps=sum(len(x) * a.shape[1] for x, a in world.panels.values()),
        )
        scores[name] = row
    c = scores["C"]
    packet["byte_matched"] = [
        k
        for k, v in scores.items()
        if k not in ("native", "C") and v.get("bytes", np.inf) <= c.get("bytes", -1)
    ]
    packet["scores"] = scores
    packet["teacher_miss"] = not scores["native"]["truth"]
    packet["qualified"] = not packet["teacher_miss"] and c["passed"]


def decision(packets):
    eligible = all(p["qualified"] for p in packets)
    cap = any(info["cap_hit"] for p in packets for info in p["fits"].values())
    competent = []
    faster = []
    cheaper = []
    for arm in (*fit.ARMS[1:], "scratch_match"):
        if all("same_outcome_as" in p["scores"][arm] for p in packets):
            continue
        if all(p["scores"][arm]["passed"] for p in packets):
            competent.append(arm)
            if eligible and all(
                p["scores"][arm]["totals_s"][n] < p["scores"]["C"]["totals_s"][n]
                for p in packets
                for n in CALLS
            ):
                faster.append(arm)
                if all(
                    p["scores"][arm][key] <= p["scores"]["C"][key]
                    for p in packets
                    for key in ("bytes", "flops")
                ):
                    cheaper.append(arm)
    if any(p["teacher_miss"] for p in packets):
        status = "STOP_DEEP_TEACHER"
    elif cap:
        status = "STOP_CAP"
    elif not eligible:
        status = "STOP_EXTRACTION"
    elif cheaper:
        status = "STOP_CHEAPER_CONTROL"
    else:
        status = "COMPARISON_OPEN"
    return {
        "status": status,
        "all_quality_gates": eligible,
        "unfinished": cap,
        "competent_controls": competent,
        "lower_time_all_horizons": faster,
        "also_no_larger_bytes_or_flops": cheaper,
        "extraction_advantage_claimed": False,
        "promotion": False,
    }


def fixtures(seed):
    # Exact variable linear shear. All products commute, negating z is the inverse.
    world = w.generate(seed, 8)
    x, z = world.calibration

    def linear(h, a):
        y = h.copy()
        y[..., 0] += 0.2 * a[..., 0] * h[..., 1]
        return y

    y = linear(x, z[:, None, :])
    r = w.rng(seed, 100)
    angle = r.uniform(-np.pi, np.pi, x.shape[:2])
    random = np.stack((np.cos(angle), np.sin(angle)), axis=-1) * np.linalg.norm(
        y, axis=2, keepdims=True
    )
    flat = x.copy()
    flat[:, :, 1] = 0
    cases = {
        "exact": (z, x, y),
        "collinear": (z, flat, linear(flat, z[:, None, :])),
        "constant": (z * 0, x, x),
        "random": (z, x, random),
        "biased": (z, x, y + np.array([0.02, 0.0])),
    }
    checks = {}
    truth = {}
    for k, (h, a) in world.panels.items():
        truth[k] = linear(h[:, None, :] + np.zeros_like(a), np.cumsum(a, axis=1))
    for k, arrays in cases.items():
        info, programs = fit.fit_arm("C", *arrays, seed)
        fs.check(not info["cap_hit"], "fixture cap")
        rank = info["selected"]
        checks[k] = {"rank": rank}
        if k in ("exact", "biased"):
            fs.check(rank is not None, "missing required fixture")
            paths = {
                key: w.rollout(programs[rank], np.eye(2), h, a)
                for key, (h, a) in world.panels.items()
            }
            native = {
                key: path
                + (0 if k == "exact" else 0.02)
                * np.arange(1, path.shape[1] + 1)[None, :, None]
                * np.array([1.0, 0.0])
                for key, path in truth.items()
            }
            verdict = assess(paths, native, truth)
            checks[k].update(truth=verdict["truth"], fidelity=verdict["fidelity"])
            fs.check(
                verdict["fidelity"] and verdict["truth"] == (k == "exact"), "false certificate"
            )
        else:
            fs.check(rank is None, "expected refusal")
    return checks
